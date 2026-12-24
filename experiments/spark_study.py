"""Measured against simulated: Qwen3-235B split over two NVIDIA DGX Spark (question R6).

    uv run python experiments/spark_study.py --no-index

The measurements are published ones (experiments/spark_measured.json). The simulation uses the
device and network figures named below and nothing of the measured speeds. In the measurement
a new request starts when one has finished; in the simulation all requests start together. So
only two kinds of figure are compared:

- one request: the time for each answer token and the wait for the first;
- several requests at once: answer tokens per second of all requests together. The measured time
  per token then also holds the reading of prompts of new requests, so it is not compared.

A tensor split costs the simulator a time that grows with the square of the answer length, so
its runs are put together from short ones, as in experiments/home_runs.py: one for the first
token, one of a few steps at the mean context for the time per token, and one at the full
context for the memory.

Without ``--check`` the study builds in about 4 minutes. ``--check`` also compares a value put
together with one whole run; that run alone takes about 5 minutes more, so this is no quick check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distributed_llm_simulation import Lowerer, SimulationConfig, Simulator  # noqa: E402
from distributed_llm_simulation.application import run_experiment  # noqa: E402
from distributed_llm_simulation.workloads import (  # noqa: E402
    TransformerConfig,
    TransformerWorkloadBuilder,
)
from experiments import many_users as U  # noqa: E402
from experiments import moe_studies as M  # noqa: E402
from experiments import real_devices  # noqa: E402, F401  (registers the device)
from experiments.run_study import write_index  # noqa: E402
from experiments.scenarios import (  # noqa: E402
    Link,
    build_hardware,
    compute_id,
    make_devices,
    pool_ids,
)
from experiments.workloads import MODELS  # noqa: E402

STUDY = "r6-measured"
MEASURED = ROOT / "experiments" / "spark_measured.json"
DEVICE = "dgx_spark_128"
MODEL = "qwen3-235b"
# The published NVFP4 file holds 64.98 GiB of weights on each of the two computers (the paper's
# table: 130.0 GiB in all). As in docs/theory/vllm_pairs.py: 4.69 bits for each weight in the
# layers, 16 bits in the embedding and output tables.
BITS = {"weight_bits": 4.69, "expert_bits": 4.69, "output_bits": 16.0}
ANSWER = 256  # mean of the published mix
PROMPT = 2670  # mean of the published mix: total work of reading, for all requests together
MEDIAN_PROMPT = 1024  # prompt of the median request, for the wait of one request
LOADS = (1, 4, 8, 16, 32, 64)
# Way of the paper: (batches on the way, name of the simulated series).
SIMULATED = {"sim_tp": ("tp2", 1), "sim_pp2": ("pp2", 2), "sim_pp1": ("pp2", 1)}
# A message of the authors' own network test: all-reduce for tensor parallelism, send and
# receive between layer parts. Delay of a small one, and the rate of a large one.
DELAY_S = {"tp2": 27e-6, "pp2": 31e-6}
RATE_BPS = 23e9
COLLECTIVE = {"tp2": "allreduce", "pp2": "sendrecv"}
# Byte for each request and message: hidden 4096 in 16 bits; between layer parts the hidden
# state and the residual.
MESSAGE_BYTES = {"tp2": 8192, "pp2": 16384}
CASES = ("main", "slower_devices", "link_low")
MID_STEPS = 8  # as in experiments/home_runs.py


def model():
    return {**MODELS[MODEL], **BITS}


def measured():
    return json.loads(MEASURED.read_text())


def timed(network, way, size):
    """Seconds the authors' test took for one message of ``size`` bytes, between the measured
    sizes by a straight line."""
    found = sorted((r["bytes"], r["avg_s"]) for r in network if r["collective"] == COLLECTIVE[way])
    for (low, a), (high, b) in zip(found, found[1:], strict=False):
        if low <= size <= high:
            return a + (b - a) * (size - low) / (high - low)
    raise ValueError(f"no measurement around {size} byte")


def link_of(way, batches, load, case, network):
    delay = DELAY_S[way]
    if case == "link_low":
        # A message of one decoding step takes as long as measured at its size; large messages
        # of reading prompts still go at the full rate.
        size = MESSAGE_BYTES[way] * load // batches
        delay = max(delay, timed(network, way, size) - size / RATE_BPS)
    return Link("spark", delay, RATE_BPS, RATE_BPS, medium="cable", policy="fifo")


def build(way, batches, load, prompt, answer, case, network, device=DEVICE):
    """(hardware, workload, placement) of one run."""
    devices = make_devices((device,) * 2, link_of(way, batches, load, case, network))
    values = model()
    config = TransformerConfig(
        **values,
        prompt_length=prompt,
        decode_steps=answer - 1,
        fuse_stages=True,
        batch=load // batches,
        microbatches=batches,
    )
    layers = config.layers
    if way == "pp2":
        split = (layers - layers // 2, layers // 2)
        devices = M.staged_launch(devices, split, (0, 0))
    else:
        # As in the home study: 2 L + 1 operators a step instead of one, which together pay
        # the start-up time of the 9 operators of a layer, as a chain does.
        devices = tuple(
            replace(
                d,
                device_class=replace(
                    d.device_class,
                    launch_s=9 * layers * d.device_class.launch_s / (2 * layers + 1),
                ),
            )
            for d in devices
        )
    if case == "slower_devices":
        devices = U.slowed(devices, U.SLOW_FACTOR)
    builder = TransformerWorkloadBuilder(config)
    pools = tuple((pool_ids(i, d)[0],) for i, d in enumerate(devices))
    if way == "pp2":
        workload, plan = builder.build(
            stages=((compute_id(0),), (compute_id(1),)), pools=pools, layers_per_stage=split
        )
    else:
        workload, plan = builder.build(
            stages=((compute_id(0), compute_id(1)),),
            pools=(tuple(p[0] for p in pools),),
            exchange="direct",
        )
    return build_hardware(STUDY, devices), workload, plan, devices


def run(way, batches, load, prompt, answer, case, network, device=DEVICE, folder=None):
    """The record of one simulator run; ``answer`` is at least 2 tokens."""
    hardware, workload, plan, devices = build(
        way, batches, load, prompt, answer, case, network, device
    )
    keywords = {} if folder else {"trace_level": "summary"}
    config = SimulationConfig(
        network_mode="fluid",
        seed=0,
        max_events=200_000_000,
        check_invariants=False,
        **keywords,
    )
    if folder:
        result = run_experiment(hardware, workload, plan, config, folder, overwrite=True)
    else:
        result = Simulator(hardware, config=config).run(Lowerer(hardware).compile(workload, plan))
    record = {"status": result.status, "way": way, "batches": batches, "load": load}
    record |= {"prompt": prompt, "answer": answer, "case": case}
    record["digests"] = {
        "hardware": hardware.digest(),
        "workload": workload.digest(),
        "placement": plan.digest(),
    }
    if result.status != "SUCCESS":
        record["failure_reason"] = result.failure_reason
        return record
    times = [
        sorted(v for k, v in r["markers"].items() if k.startswith("token_") and v)
        for r in result.requests
    ]
    record["ttft_s"] = max(t[0] for t in times)
    record["tpot_s"] = max((t[-1] - t[0]) / (len(t) - 1) for t in times)
    record["finish_s"] = max(t[-1] for t in times)
    record["peak_memory_share"] = max(
        result.metrics["peak_memory_bytes"][pool_ids(i, d)[0]] / d.device_class.usable_memory_bytes
        for i, d in enumerate(devices)
    )
    return record


def parts_of(way, prompt):
    """{part: (prompt, answer tokens)} of the runs behind one tensor setting."""
    middle = prompt + ANSWER // 2 - (MID_STEPS + 1) // 2
    return {
        "first": (prompt, 2),
        "mid": (middle, MID_STEPS + 1),
        "end": (prompt + ANSWER - 2, 2),
    }


def name_of(way, batches, load, prompt, case, part):
    return f"{way}-g{batches}-r{load}-p{prompt}-{case}-{part}"


def setting(way, batches, load, prompt, case, network, runs_dir, keep, device=DEVICE):
    """The figures of one setting and the records behind them. ``keep``: write whole runs."""
    from experiments.run_many_users import source_hash  # noqa: PLC0415

    folder = runs_dir / "studies" / STUDY
    (folder / "records").mkdir(parents=True, exist_ok=True)
    asked = parts_of(way, prompt) if way == "tp2" else {"whole": (prompt, ANSWER)}
    records = {}
    for part, (length, answer) in asked.items():
        name = name_of(way, batches, load, prompt, case, part)
        whole = folder / name if keep else None
        record = run(way, batches, load, length, answer, case, network, device, whole)
        record["run_dir"] = str(whole.relative_to(runs_dir)) if whole else None
        record["source_sha256"] = source_hash()
        (folder / "records" / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
        records[part] = record
    out = {"records": list(records.values())}
    if any(r["status"] != "SUCCESS" for r in records.values()):
        return out
    if way == "tp2":
        out["ttft_s"] = records["first"]["ttft_s"]
        out["tpot_s"] = records["mid"]["tpot_s"]
        out["finish_s"] = out["ttft_s"] + (ANSWER - 1) * out["tpot_s"]
    else:
        out |= {k: records["whole"][k] for k in ("ttft_s", "tpot_s", "finish_s")}
    out["total_tokens_per_s"] = load * ANSWER / out["finish_s"]
    out["peak_memory_share"] = max(r["peak_memory_share"] for r in records.values())
    return out


def planned():
    """(way, batches, load, prompt) of every setting."""
    for way, batches in SIMULATED.values():
        for load in LOADS:
            if load % batches == 0:
                yield way, batches, load, PROMPT
        if batches == 1:
            yield way, batches, 1, MEDIAN_PROMPT


def run_all(runs_dir, device=DEVICE):
    network = measured()["network"]
    found = {}
    for way, batches, load, prompt in planned():
        for case in CASES:
            # Whole runs to look into: one request and the most requests, main figures.
            keep = case == "main" and load in (1, 64) and prompt == PROMPT
            found[way, batches, load, prompt, case] = setting(
                way, batches, load, prompt, case, network, runs_dir, keep, device
            )
            print(way, batches, load, prompt, case, flush=True)
    return found


def check_composed(device=DEVICE):
    """One whole tensor run of one request beside the value put together."""
    network = measured()["network"]
    whole = run("tp2", 1, 1, PROMPT, ANSWER, "main", network, device)
    parts = parts_of("tp2", PROMPT)
    first = run("tp2", 1, 1, *parts["first"], "main", network, device)
    mid = run("tp2", 1, 1, *parts["mid"], "main", network, device)
    composed = first["ttft_s"] + (ANSWER - 1) * mid["tpot_s"]
    return {
        "ttft_s": first["ttft_s"] / whole["ttft_s"] - 1,
        "tpot_s": mid["tpot_s"] / whole["tpot_s"] - 1,
        "run_s": composed / whole["finish_s"] - 1,
    }


# way: (word for the split, batches the main simulated line has on their way)
WAYS = {"pp2": ("layers", 2), "tp2": ("tensor", 1)}
NAMED = {"pp2": "Some layers on each", "tp2": "Every layer on both"}
FORMULAS = ROOT / "docs" / "theory" / "vllm_pairs_simulator.txt"
FORECAST = ROOT / "docs" / "theory" / "vllm_pairs_predictions.txt"  # locked before the runs
ARTIFICIAL = (
    "All prompts of that test are pieces of one artificial text, so its requests probably share "
    "more experts of the model than those of different people would; the measured speed with "
    "many requests is then too high for real users."
)
TOTAL = "total_tokens_per_s"


def summary(values):
    values = [float(v) for v in values]
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "p50": statistics.median(values),
        "p95": None,
        "min": min(values),
        "max": max(values),
    }


def rows_of(data, way, load):
    return [r for r in data["rows"] if r["way"] == way and r["concurrency"] == load]


def measured_point(data, way, load):
    rows = rows_of(data, way, load)
    metrics = {TOTAL: summary(r["tok_thru_tps"] for r in rows)}
    if load == 1:
        metrics["tpot_s"] = summary(r["mean_itl_p50"] for r in rows)
        metrics["ttft_s"] = summary(r["ttft_p50"] for r in rows)
    return {
        "series": f"spark_{WAYS[way][0]}_measured",
        "x": {"requests": load},
        "n_runs": 0,
        "n_success": 0,
        "n_failed": 0,
        "stochastic": False,
        "basis": "published",
        "metrics": metrics,
        "runs": [],
        "note": f"Measured by the authors of the publication, not by us: the median of "
        f"{len(rows)} runs of 600 seconds each.",
    }


def run_entries(results):
    out = []
    for result in results:
        for record in result["records"]:
            entry = {
                "seed": 0,
                "run_dir": record["run_dir"],
                "status": record["status"],
                "command": "uv run python experiments/spark_study.py",
            }
            if record.get("failure_reason"):
                entry["failure_reason"] = record["failure_reason"]
            out.append(entry)
    return out


def figures(result, first, load):
    """The metrics of a point; ``first``: the run with the prompt of the median request."""
    if "total_tokens_per_s" not in result:
        return {}
    metrics = {TOTAL: summary([result[TOTAL]])}
    if load == 1:
        metrics["tpot_s"] = summary([result["tpot_s"]])
        metrics["ttft_s"] = summary([first["ttft_s"]]) if "ttft_s" in first else None
    return metrics


def simulated_point(found, way, load):
    batches = 1 if load == 1 else WAYS[way][1]

    def one(batches_, case):
        result = found[way, batches_, load, PROMPT, case]
        first = found[way, 1, 1, MEDIAN_PROMPT, case] if load == 1 else None
        used = [result, first] if first else [result]
        return figures(result, first, load), used

    # How a value is put together, if it comes from more than one run.
    parts = []
    if way == "tp2":
        parts.append(
            "The first token is from a short run, the time per token from 8 steps at the mean "
            "context, the memory from a run at the full context."
        )
    if load == 1:
        parts.append(
            "The wait for the first token is that of a 1,024-token prompt, the median request of "
            "the measurement; the other figures are those of a 2,670-token prompt, its mean."
        )
    composed = {"composed": " ".join(parts)} if parts else {}
    metrics, used = one(batches, "main")
    runs = run_entries(used)
    done = sum(run["status"] == "SUCCESS" for run in runs)
    also = []
    for case, extra in (
        ("slower_devices", {}),
        (
            "link_low",
            {
                "words": "with each message of an answer token taking as long as the authors "
                "measured at its size",
                "name": "measured message times",
            },
        ),
    ):
        values, behind = one(batches, case)
        entry = {"key": case, "metrics": values, "runs": run_entries(behind)}
        also.append(entry | extra | composed)
    point = {
        "series": f"spark_{WAYS[way][0]}_simulated",
        "x": {"requests": load},
        "n_runs": len(runs),
        "n_success": done,
        "n_failed": len(runs) - done,
        "stochastic": False,
        "metrics": metrics,
        "runs": runs,
        "also": also,
        "load": {"batch_size": load // batches, "requests_in_flight": batches},
    }
    point |= composed
    if way == "pp2" and load > 1:
        point["setting_name"] = "2 batches on the way"
        values, behind = one(1, "main")
        point["other_settings"] = [
            {"label": "1 batch on the way", "metrics": values, "runs": run_entries(behind)}
        ]
    return point


def formula_check(found):
    """Largest difference of the runs from theorist's formulas for the same settings."""
    if not FORMULAS.exists():
        return None
    text = FORMULAS.read_text().splitlines()
    lines = [line for line in text if not line.startswith("#")]
    keys = lines[0].split(",")
    worst = {"first_token": 0.0, "time_per_token": 0.0, "total": 0.0}
    count = 0
    for line in lines[1:]:
        row = dict(zip(keys, line.split(","), strict=True))
        way = "pp2" if row["split"] == "layers" else "tp2"
        case = "main" if float(row["device_slower"]) == 1 else "slower_devices"
        result = found.get((way, int(row["batches"]), int(row["requests"]), PROMPT, case))
        if not result or TOTAL not in result:
            continue
        count += 1
        for key, ours, theirs in (
            ("first_token", result["ttft_s"], float(row["first_token_s"])),
            ("time_per_token", result["tpot_s"] * 1e3, float(row["ms_per_token"])),
            ("total", result[TOTAL], float(row["total_token_s"])),
        ):
            worst[key] = max(worst[key], abs(ours / theirs - 1))
    return {"settings": count, "largest_difference": worst}


def forecast_ratios(data):
    """{(way, load): forecast / measured total speed} of theorist's locked formulas (column A,
    their main case)."""
    lines = [line for line in FORECAST.read_text().splitlines() if not line.startswith("#")]
    keys = lines[0].split(",")
    out = {}
    for line in lines[1:]:
        row = dict(zip(keys, line.split(","), strict=True))
        way = "pp2" if row["split"] == "layers" else "tp2"
        delay = 1.0 if way == "pp2" else 0.0213
        if row["device"] == "main" and float(row["delay_ms"]) == delay:
            load = int(row["requests"])
            real = statistics.median(r["tok_thru_tps"] for r in rows_of(data, way, load))
            out[way, load] = float(row["A_token_s"]) / real
    return out


def ratios(points):
    """{(split, load, metric): simulated / measured}."""
    found = {(p["series"], p["x"]["requests"]): p["metrics"] for p in points}
    out = {}
    for way, (split, _) in WAYS.items():
        for load in LOADS:
            real = found[f"spark_{split}_measured", load]
            ours = found[f"spark_{split}_simulated", load]
            for metric, value in real.items():
                if ours.get(metric):
                    out[way, load, metric] = ours[metric]["p50"] / value["p50"]
    return out


def series_entries():
    out = []
    for way, (split, batches) in WAYS.items():
        key = f"spark_{split}"
        out.append(
            {
                "key": f"{key}_measured",
                "label": f"{NAMED[way]}, measured",
                "role": "candidate",
                "devices": [DEVICE],
                "definition": "Measured by the authors of the publication on two computers of "
                "the DGX Spark design with vLLM 0.29.",
            }
        )
        out.append(
            {
                "key": f"{key}_simulated",
                "label": f"{NAMED[way]}, our simulation",
                "role": "candidate",
                "like": f"{key}_measured",
                "dashed": True,
                "devices": [DEVICE],
                "definition": "Simulated by us"
                + (
                    ", with two batches of requests on their way at once (one for one request)."
                    if batches == 2
                    else ", with all requests in one batch."
                ),
            }
        )
    return out


def page(found, data, composed_check):
    source = data["source"]
    points = [measured_point(data, way, load) for way in WAYS for load in LOADS]
    points += [simulated_point(found, way, load) for way in WAYS for load in LOADS]
    r = ratios(points)

    def span(metric, load):
        values = sorted(r[way, load, metric] for way in WAYS)
        return f"{values[0]:.2f} to {values[1]:.2f}"

    one, most = (sorted(r[way, load, TOTAL] for way in WAYS) for load in (1, LOADS[-1]))
    title = (
        "Two DGX Spark, measured and simulated: with one request our simulation is "
        f"{one[0]:.1f} to {one[1]:.1f} times too fast, with {LOADS[-1]} requests it reaches only "
        f"{most[0]:.0%} to {most[1]:.0%} of the measured speed"
    )
    # The same comparison of the total with the mean of the measured runs.
    of_mean = sorted(
        r[way, LOADS[-1], TOTAL]
        * statistics.median(x["tok_thru_tps"] for x in rows_of(data, way, LOADS[-1]))
        / statistics.fmean(x["tok_thru_tps"] for x in rows_of(data, way, LOADS[-1]))
        for way in WAYS
    )
    assert f"{of_mean[0]:.0%}" == f"{most[0]:.0%}", "the sentence speaks of the upper end only"
    runs_each = {len(rows_of(data, way, load)) for way in WAYS for load in LOADS}
    assert runs_each == {3}, "the sentence says three runs"
    ahead = forecast_ratios(data)
    early_one, early_most = (sorted(ahead[w, n] for w in WAYS) for n in (1, LOADS[-1]))
    charts = [
        {
            "id": "total",
            "title": title,
            "kind": "line",
            "metric": TOTAL,
            "x": "requests",
            "x_scale": "log",
            "reading": "Solid lines are measured, dashed lines are our simulation of the same "
            f"computers. With one request the simulation is too fast ({span(TOTAL, 1)} times "
            f"the measured total). With 64 requests it is too slow ({span(TOTAL, 64)} times). "
            "So a simulated total for many requests is not an upper bound here, and one for a "
            "single request is too hopeful. A forecast with formulas made before the runs had "
            f"the same pattern: {early_one[0]:.2f} and {early_one[1]:.2f} times the measured "
            f"total with one request, {early_most[0]:.2f} and {early_most[1]:.2f} times with 64 "
            "(its author knew the measured values of these two loads). The measured speeds are "
            f"the median of three runs; with the mean, the upper end would be {of_mean[1]:.0%} "
            f"instead of {most[1]:.0%}. " + ARTIFICIAL,
        },
        {
            "id": "one-step",
            "title": f"One request: the simulated time for each answer token is "
            f"{span('tpot_s', 1)} times the measured one",
            "kind": "line",
            "metric": "tpot_s",
            "x": "requests",
            "x_scale": "category",
            "where": {"requests": 1},
            "reading": "Lower is faster. Both ways of splitting are faster in the simulation "
            "than on the real computers, and every layer on both is faster than some layers on "
            "each in the measurement as in the simulation.",
        },
        {
            "id": "one-first",
            "title": f"One request: the simulated wait for the first token is "
            f"{span('ttft_s', 1)} times the measured one",
            "kind": "line",
            "metric": "ttft_s",
            "x": "requests",
            "x_scale": "category",
            "where": {"requests": 1},
            "reading": "The prompt has 1,024 tokens, as that of the median request in the "
            "measurement. Our reading speed comes from another program (llama.cpp) and a small "
            "model; vLLM reads prompts faster.",
        },
    ]
    fixed = [
        {"label": "Model", "value": "Qwen3-235B-A22B, 4-bit (NVFP4), 130 GiB of weights"},
        {"label": "Computers", "value": "2 of the DGX Spark design (GB10, 128 GB each)"},
        {"label": "Prompt", "value": "2,670 on average, 1,024 median", "unit": "tokens"},
        {"label": "Answer", "value": ANSWER, "unit": "tokens"},
        {
            "label": "Cable",
            "value": "200 Gbit/s; in the simulation 23 GB/s for large messages",
            "basis": "benchmark",
            "note": "The authors' own network test.",
        },
        {
            "label": "Delay of a message in the simulation",
            "value": "31 between layer parts, 27 for a sum",
            "unit": "µs",
            "basis": "benchmark",
            "note": "The authors' own network test, small messages.",
        },
    ]
    assumptions = [
        "Device speeds are worked out from the published llama.cpp speed of a DGX Spark with a "
        "7B model. Nothing was fitted to the measurement shown here.",
        "The measurement is of vLLM with a new request as soon as one has finished. In the "
        "simulation all requests start together. Only one request's times and the total speed "
        "are compared.",
        "The simulation keeps the memory of earlier tokens in 16 bits; the measured program "
        "keeps it in 8.",
        "The simulation reads each prompt in one pass; vLLM reads it in parts of 2,048 tokens "
        "that share a step with answers.",
        "The simulated model holds 129.15 GiB of weights, the measured file 130.0 GiB: our "
        "simulator stores the input table with 4.69 bits instead of 16.",
        "With 64 requests each sum of the split with every layer on both moves 512 KiB, which "
        "took 269 µs in the publication's network test and about 50 µs in the simulation's "
        "main case; the range of the points shows the longer time.",
        "The simulation spends no time in the program itself, and its requests choose experts "
        "of the model evenly.",
    ]
    limitations = [
        "We measured nothing. The measured points are those of the publication.",
        ARTIFICIAL,
        "Measured values are medians of three runs. With every layer on both computers the "
        "first run was up to 10 percent slower than the other two, so a mean would be lower: "
        "124 instead of 128 tokens/s with 64 requests.",
        "The time per token with several requests is not compared: in the measurement it holds "
        "the reading of new prompts.",
        "The comparison is of two computers in one room. It says nothing about links over the "
        "internet, or about more computers.",
        "The simulator was run once per setting with fixed figures. Its differences from the "
        "measurement are not noise.",
    ]
    provenance = {
        "command": "uv run python experiments/spark_study.py",
        "measured_from": f"{source['repository']} at {source['commit']}",
        "measured_file_sha256": hashlib.sha256(MEASURED.read_bytes()).hexdigest(),
        "source_sha256": sorted(
            {rec["source_sha256"] for result in found.values() for rec in result["records"]}
        ),
        "source_revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip(),
        "records": sum(len(result["records"]) for result in found.values()),
        "simulated_over_measured": {
            f"{WAYS[way][0]}, {load} requests, {metric}": round(value, 3)
            for (way, load, metric), value in r.items()
        },
        "formula_check": formula_check(found),
        "composed_check": composed_check,
    }
    return {
        "schema_version": 1,
        "id": STUDY,
        "title": title,
        "question": "How close is our simulation to a published measurement of two small "
        "computers sharing this model?",
        "question_ids": ["R6"],
        "status": "final",
        "synthetic_hardware": False,
        "hardware_basis": {
            "kind": "public_benchmarks",
            "note": "The device speeds are worked out from published llama.cpp benchmarks, the "
            "network figures are from the publication's network test, and the usable memory is "
            "assumed. The measured points are the publication's. We measured nothing.",
            "devices": [DEVICE],
        },
        "links": [],
        "sample_unit": "one deterministic run per simulated setting (tensor split: put together "
        "from short runs); each measured point is three runs of 600 seconds by its authors",
        "provenance": provenance,
        "variables": [{"key": "requests", "label": "Requests at once", "unit": ""}],
        "metrics": [
            {
                "key": TOTAL,
                "label": "Answer tokens per second, all requests together",
                "unit": "token/s",
                "better": "higher",
            },
            {
                "key": "tpot_s",
                "label": "Time for each answer token, one request",
                "unit": "s",
                "better": "lower",
            },
            {
                "key": "ttft_s",
                "label": "Wait for the first token, one request",
                "unit": "s",
                "better": "lower",
            },
        ],
        "series": series_entries(),
        "fixed": fixed,
        "assumptions": assumptions,
        "limitations": limitations,
        # Every field of a chart, as the other studies write them.
        "charts": [
            {"y": None, "y_scale": "linear", "where": {}, "series": None, **chart}
            for chart in charts
        ],
        "points": points,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "experiments" / "results")
    parser.add_argument("--no-index", action="store_true", help="leave index.json as it is")
    parser.add_argument("--check", action="store_true", help="also run one whole tensor run")
    args = parser.parse_args()
    runs_dir = args.runs_dir.resolve()
    check = runs_dir / "studies" / STUDY / "composed_check.json"
    found = run_all(runs_dir)
    if args.check:
        check.write_text(json.dumps(check_composed(), indent=1) + "\n")
    study = page(found, measured(), json.loads(check.read_text()) if check.exists() else None)
    target = args.results_dir / STUDY / "study.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(study, indent=1) + "\n")
    if not args.no_index:
        write_index(args.results_dir.resolve())
    print(f"{target}: {len(study['points'])} points")
    print(study["title"])


if __name__ == "__main__":
    main()
