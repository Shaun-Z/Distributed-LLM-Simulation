"""Run a study and write experiments/results/<study>/study.json.

From the repository root:

    uv run python experiments/run_study.py all --jobs 8

Full run directories go to runs/studies/<study>/<series>/<point>-seed<k>/ (ignored by git);
the small summary in experiments/results/ is what the workbench reads. A single run can be
regenerated with --only <series>/<point>-seed<k>, which leaves study.json untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distributed_llm_simulation import SimulationConfig  # noqa: E402
from distributed_llm_simulation.analysis.metrics import nearest_rank  # noqa: E402
from distributed_llm_simulation.application import run_experiment  # noqa: E402
from experiments import home_studies, moe_studies, real_studies, studies  # noqa: E402, F401
from experiments.predict import predict  # noqa: E402
from experiments.scenarios import build_hardware, network_processes, pool_ids  # noqa: E402
from experiments.workloads import (  # noqa: E402
    pipeline,
    single_device_spill,
    single_gpu_cpu,
    tensor_parallel,
    weight_bytes,
)

METRICS = ("ttft_s", "tpot_s", "decode_tokens_per_s", "longest_gap_s")
LOAD_METRICS = ("tokens_per_s", "run_tokens_per_s", "ttft_s", "tpot_s", "longest_gap_s")
# Random-network points: one request per run, plus whether it stayed within each level.
SHARES = tuple(f"within_{level['id']}" for level in studies.THRESHOLDS)
NET_METRICS = ("ttft_s", "tpot_s", "longest_gap_s", *SHARES)
# Random traces reach this far. A run still going then would see a network that no longer
# changes, so it counts as unfinished.
HORIZON_S = 3600
# Files that are usually identical across seeds and are stored once.
SHARED_FILES = (
    "workload.json",
    "workload.graph.json",
    "execution.json",
    "placement.json",
    "hardware.graph.json",
    "hardware.resolved.yaml",
)
COMPONENTS = tuple(key for key, _, _ in studies.BREAKDOWN)
PRIORITY = COMPONENTS[:-1]


def decode_breakdown(workload, hardware, execution, result, tokens, processor=False):
    """Mean seconds per decode token between the first and the last token.

    Each moment is counted once, under the first component in PRIORITY that is active on
    any device, so devices working at the same time are not added up. For one request on a
    pipeline nothing overlaps and this is the plain sum of the activity times. With
    ``processor``, work of a desktop's processor is listed apart as "processor_s".
    """
    begin, end = tokens[0], tokens[-1]
    ops = {o.id: o for o in workload.operators}
    resources = {r.id: r.capacity for r in hardware.resources}
    activities = {a.id: a for a in execution.activities}
    kernels = {k.id: k for k in hardware.kernel_profiles}
    by_slot = {n.resource_ids[0]: n for n in hardware.nodes if n.kind == "compute"}
    edges = []  # (time, +1 or -1, component)

    def add(component, start, finish):
        start, finish = max(start, begin), min(finish, end)
        if finish > start:
            edges.append((start, 1, component))
            edges.append((finish, -1, component))

    for row in result.timeline:
        if row["finish_s"] is None or row["finish_s"] <= begin or row["start_s"] >= end:
            continue
        start, finish = row["start_s"], row["finish_s"]
        ready = start + row["setup_s"]
        activity = activities[row["activity_id"]]
        if row["kind"] == "compute":
            op = ops[row["op_id"]]
            node = next(by_slot[r] for r, _ in activity.slot_demands if r in by_slot)
            kernel = next(
                kernels[k] for k in node.kernel_profile_ids if kernels[k].op_type == op.op_type
            )
            # The bandwidth this processor reads at: GPU and CPU of one host differ.
            memory = sum(s for _, s in op.read_bytes + op.write_bytes)
            if kernel.memory_rate_resource_ids:
                memory /= resources[kernel.memory_rate_resource_ids[0]]
            arithmetic = op.flops / kernel.effective_ops_per_s
            add("operator_launch_s", start, ready)
            key = "memory_read_s" if memory >= arithmetic else "arithmetic_s"
            if processor and node.device_type == "cpu":
                key = "processor_s"
            add(key, ready, finish)
        elif any(r.startswith("channel:net/") for r, _ in activity.rate_demands):
            add("network_latency_s", start, ready)
            add("network_transfer_s", ready, finish)
        elif activity.tensor_id.startswith("weights/"):  # streamed from SSD or over PCIe
            add("weight_loading_s", start, finish)
        else:  # activations and tokens staged between GPU and host memory
            add("host_copy_s", start, finish)
    order = (*PRIORITY[:2], "processor_s", *PRIORITY[2:]) if processor else PRIORITY
    total = dict.fromkeys((*order, COMPONENTS[-1]), 0.0)
    active = dict.fromkeys(order, 0)
    last = begin
    for now, step, component in sorted(edges, key=lambda e: e[0]):
        if now > last:
            total[next((c for c in order if active[c]), "other_s")] += now - last
            last = now
        active[component] += step
    total["other_s"] += end - last
    return {key: value / (len(tokens) - 1) for key, value in total.items()}


def token_times(request):
    markers = request["markers"]
    found = sorted(
        (int(k.split("_")[1]), v) for k, v in markers.items() if k.startswith("token_") and v
    )
    return [t for _, t in found]


def concurrent_metrics(requests, batch, copies):
    """Metrics of several requests in flight, each a batch of ``batch`` sequences.

    Speed and time per token are measured from the moment every request has its first
    token until the first request finishes, so neither the prompts nor the run-out of the
    last requests count. ``copies`` identical unconnected devices each do this work.
    """
    times = [token_times(r) for r in requests]
    begin = max(t[0] for t in times)
    end = min(t[-1] for t in times)
    inside = [[x for x in t if begin - 1e-9 <= x <= end + 1e-9] for t in times]
    if end <= begin or min(len(t) for t in inside) < 2:
        raise ValueError("no window in which every request is producing tokens")
    delivered = sum(batch * sum(1 for x in t if x > begin + 1e-9) for t in inside)
    total = sum(batch * len(t) for t in times)
    last = max(t[-1] for t in times)
    return {
        "tokens_per_s": copies * delivered / (end - begin),
        "run_tokens_per_s": copies * total / (last - requests[0]["arrival_s"]),
        "ttft_s": max(t[0] - r["arrival_s"] for t, r in zip(times, requests, strict=True)),
        "tpot_s": max((t[-1] - t[0]) / (len(t) - 1) for t in inside),
        "longest_gap_s": max(b - a for t in times for a, b in zip(t, t[1:], strict=False)),
    }


def within(record, level):
    """1.0 if the request finished inside every limit of this level, else 0.0."""
    return float(
        record["status"] == "SUCCESS"
        and all(record[limit["metric"]] <= limit["max"] for limit in level["limits"])
    )


def share_files(output, store):
    """Replace files equal to one already stored by a hard link to it."""
    store.mkdir(parents=True, exist_ok=True)
    for name in SHARED_FILES:
        path = output / name
        kept = store / hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            os.link(path, kept)
        except FileExistsError:
            path.unlink()
            os.link(kept, path)


def cost(task):
    """Rough relative run time: decode steps, far more when simulated operator by operator."""
    point = task[1]
    fused = point["workload"].get("fuse_stages") or (point.get("load") or {}).get("fused")
    return point["workload"]["decode_steps"] * (1 if fused else 100)


def execute(task):
    """One deterministic run of one point; returns what study.json records about it."""
    study_id, point, seed, runs_dir = task
    started = time.monotonic()
    name = f"{point['series']}/{point['point_id']}-seed{seed}"
    output = runs_dir / "studies" / study_id / name
    devices = point["devices"]
    hardware = build_hardware(point["point_id"], devices)
    load = point.get("load")
    spec = dict(point["workload"])
    if load:
        spec["batch"] = load["batch"]
        if "reserve_bytes" in load:
            spec["reserve_bytes"] = load["reserve_bytes"]
        if point["mode"] == "pipeline":
            spec.update(microbatches=load["requests"], fuse_stages=load["fused"])
    if point["mode"] == "spill":
        workload, plan = single_device_spill(devices[0], **spec)
    elif point["mode"] in ("cpu_offload", "cpu_hybrid"):
        workload, plan = single_gpu_cpu(
            devices[0], **spec, prompt_on_gpu=point["mode"] == "cpu_hybrid"
        )
    elif point["mode"] == "tp":
        workload, plan = tensor_parallel(devices, **spec)
    elif point["mode"] == "moe":
        workload, plan = moe_studies.moe_workload(
            devices, **spec, layers=point["layers"], offload=point["offload"]
        )
        hardware = moe_studies.processor_launch(hardware)
    elif point["mode"] == "moe_tensor":
        workload, plan = home_studies.tensor_workload(devices, **spec)
    else:
        workload, plan = pipeline(devices, **spec, layers=point.get("layers"))
    network = point.get("network")
    capacity, latency = (
        network_processes(devices, network, seed, HORIZON_S) if network else ((), ())
    )
    config = SimulationConfig(
        network_mode="fluid",
        seed=seed,
        max_events=20_000_000,
        check_invariants=point.get("check_invariants", False),
        capacity_processes=capacity,
        latency_processes=latency,
    )
    if output.exists():
        shutil.rmtree(output)
    result = run_experiment(hardware, workload, plan, config, output)
    status, reason = result.status, result.failure_reason
    if network and result.finish_time_s >= HORIZON_S:
        status = "OUTLASTED_TRACE" if status == "SUCCESS" else status
        reason = f"still running when the {HORIZON_S} s of random trace ended"
    record = {
        "seed": seed,
        "run_dir": output.relative_to(runs_dir).as_posix(),
        "status": status,
        "command": f"uv run python experiments/run_study.py {study_id} --only {name}",
        "weight_bytes": weight_bytes(workload),
        **dict.fromkeys(LOAD_METRICS if load else METRICS),
    }
    if status != "SUCCESS":
        record["failure_reason"] = reason
    tokens = token_times(result.requests[0])
    if load:
        # Fullest working memory of any device, as a share of what it can hold.
        record.update(
            requests_in_flight=load["requests"],
            batch_size=load["batch"],
            devices_apart=load["copies"],
            output_tokens=spec["decode_steps"] + 1,
        )
        record["peak_memory_share"] = max(
            result.metrics["peak_memory_bytes"][pool_ids(i, d)[0]]
            / d.device_class.usable_memory_bytes
            for i, d in enumerate(devices)
        )
        if status == "SUCCESS":
            record.update(concurrent_metrics(result.requests, load["batch"], load["copies"]))
    elif status == "SUCCESS":
        record["makespan_s"] = result.makespan_s
        record["ttft_s"] = tokens[0] - result.requests[0]["arrival_s"]
        record["tpot_s"] = (tokens[-1] - tokens[0]) / (len(tokens) - 1)
        record["decode_tokens_per_s"] = 1 / record["tpot_s"]
        record["longest_gap_s"] = max(b - a for a, b in zip(tokens, tokens[1:], strict=False))
        if not point.get("shares"):
            execution = execution_of(output)
            record["breakdown"] = decode_breakdown(
                workload, hardware, execution, result, tokens, processor=point["mode"] == "moe"
            )
    if point.get("shares"):
        for level in studies.THRESHOLDS:
            record[f"within_{level['id']}"] = within(record, level)
    if network:
        share_files(output, runs_dir / "studies" / study_id / ".shared")
    manifest = json.loads((output / "manifest.json").read_text())
    record["_provenance"] = {
        key: manifest[key] for key in ("source_revision", "source_sha256", "source_dirty")
    }
    if "way" in point:
        record["way"] = point["way"]
    if point.get("drop_trace"):
        # Hundreds of MB each and many of them: the figures and the command are kept, the run
        # itself is made again by that command when someone wants to open it.
        for path in output.iterdir():
            if path.name not in ("manifest.json", "summary.json", "requests.csv"):
                path.unlink()
        record["run_dir"] = None
    record["_wall_s"] = time.monotonic() - started
    return record


def execution_of(output):
    from distributed_llm_simulation.compiler.execution import ExecutionPlan

    return ExecutionPlan.model_validate_json((output / "execution.json").read_text())


def summarize(values):
    if not values:
        return {"mean": None, "p50": None, "p95": None, "min": None, "max": None, "n": 0}
    return {
        "mean": mean(values),
        "p50": nearest_rank(values, 0.5),
        # A tail quantile is only reported once there are enough runs to have a tail.
        "p95": nearest_rank(values, 0.95) if len(values) >= 60 else None,
        "min": min(values),
        "max": max(values),
        "n": len(values),
    }


def binomial_cdf(n, p):
    """P(X <= k) for k = 0..n, X binomial(n, p)."""
    total, out = 0.0, []
    for k in range(n + 1):
        total += math.exp(
            math.lgamma(n + 1)
            - math.lgamma(k + 1)
            - math.lgamma(n - k + 1)
            + k * math.log(p)
            + (n - k) * math.log1p(-p)
        )
        out.append(min(total, 1.0))
    return out


def quantile_interval(ranked, q):
    """95% interval of the q-quantile from order statistics; None where unbounded."""
    n = len(ranked)
    cdf = binomial_cdf(n, q)
    low = max((rank for rank in range(1, n + 1) if cdf[rank - 1] <= 0.025), default=None)
    high = next((rank for rank in range(1, n + 1) if cdf[rank - 1] >= 0.975), None)
    low, high = (None if r is None else ranked[r - 1] for r in (low, high))
    return {
        "statistic": f"p{round(100 * q)}",
        "level": 0.95,
        "low": None if low is None or math.isinf(low) else low,
        "high": None if high is None or math.isinf(high) else high,
        "method": "binomial order statistics",
    }


def share_interval(k, n):
    """Exact (Clopper-Pearson) 95% interval of a share k out of n."""

    def solve(above):
        low, high = 0.0, 1.0
        for _ in range(50):
            middle = (low + high) / 2
            low, high = (middle, high) if above(middle) else (low, middle)
        return (low + high) / 2

    return (
        0.0 if k == 0 else solve(lambda p: 1 - binomial_cdf(n, p)[k - 1] < 0.025),
        1.0 if k == n else solve(lambda p: binomial_cdf(n, p)[k] > 0.025),
    )


def summarize_random(metric, runs):
    """Summary over planned runs; an unfinished run ranks as slower than every other."""
    if metric in SHARES:
        met = sum(r[metric] for r in runs)
        low, high = share_interval(int(met), len(runs))
        interval = {"statistic": "mean", "level": 0.95, "low": low, "high": high}
        return {
            "n": len(runs),
            "mean": met / len(runs),
            **dict.fromkeys(("p50", "p95", "min", "max")),
            "ci": [{**interval, "method": "exact binomial"}],
        }
    values = [r[metric] for r in runs if r["status"] == "SUCCESS"]
    if not values:
        return {**summarize([]), "ci": []}
    ranked = sorted(values) + [math.inf] * (len(runs) - len(values))
    out = summarize(values)
    for name, q in (("p50", 0.5), ("p95", 0.95)):
        value = nearest_rank(ranked, q)
        out[name] = None if math.isinf(value) else value
    if len(runs) < 60:
        out["p95"] = None
    out["ci"] = [quantile_interval(ranked, 0.5), quantile_interval(ranked, 0.95)]
    if len(values) == len(runs) > 1:
        half = 1.96 * stdev(values) / math.sqrt(len(values))
        out["ci"].append(
            {
                "statistic": "mean",
                "level": 0.95,
                "low": out["mean"] - half,
                "high": out["mean"] + half,
                "method": "normal approximation",
            }
        )
    return out


def point_summary(point, runs):
    good = [r for r in runs if r["status"] == "SUCCESS"]
    breakdown = None
    if good and "breakdown" in good[0]:
        breakdown = {k: mean(r["breakdown"][k] for r in good) for k in good[0]["breakdown"]}
    return {
        "series": point["series"],
        "x": point["x"],
        "n_runs": len(runs),
        "n_success": len(good),
        "n_failed": len(runs) - len(good),
        "stochastic": point["stochastic"],
        "metrics": {m: summarize_random(m, runs) for m in NET_METRICS}
        if point["stochastic"]
        else {
            m: summarize([r[m] for r in good])
            for m in (
                LOAD_METRICS
                if point.get("load")
                else NET_METRICS
                if point.get("shares")
                else METRICS
            )
        },
        "breakdown": breakdown,
        "runs": [
            {k: v for k, v in r.items() if k not in ("breakdown", "_provenance", "_wall_s")}
            for r in runs
        ],
    }


# What a "best" point ranks the loads by.
MEASURES = (("with prompts", "run_tokens_per_s"), ("prompts excluded", "tokens_per_s"))


def best_points(derived, summaries, by=None, only=None, caps=(None,), scale=None):
    """For each scheme, output length, limit level and speed measure: the fastest tested
    load whose run is inside both limits. Zero means that none of the tested loads is.

    ``by`` names a swept variable: the search is then made separately at each of its values.
    ``only`` = (limit label, measure) keeps the other combinations out, for a study that
    did not search them. ``caps`` repeats the search among batches no larger than each one
    ("any" for no cap) and records it as ``batch_limit``. ``scale`` = {series: factor}
    stands for that many unconnected copies of the devices that were simulated.
    """
    if by:
        out = []
        for value in sorted({summary["x"][by] for summary in summaries}):
            found = best_points(
                derived,
                [s for s in summaries if s["x"][by] == value],
                only=only,
                caps=caps,
                scale=scale,
            )
            out += [{**point, "x": {by: value, **point["x"]}} for point in found]
        return out
    out = []
    every = [run for summary in summaries for run in summary["runs"]]
    lengths = sorted({run["output_tokens"] for run in every if "output_tokens" in run})
    for length, level, (measure, ranked_by), cap in itertools.product(
        lengths if derived else (), studies.THRESHOLDS, MEASURES, caps
    ):
        if only and (level["label"], measure) != only:
            continue
        for series, sources, *per_device in derived:
            tested = [
                run
                for summary in summaries
                if summary["series"] in sources
                for run in summary["runs"]
                if run.get("output_tokens") == length
            ]
            if not tested:
                continue
            runs = [
                run
                for run in tested
                if run["status"] == "SUCCESS"
                and all(run[limit["metric"]] <= limit["max"] for limit in level["limits"])
                and (cap in (None, "any") or run["batch_size"] <= int(cap))
            ]
            if factor := (scale or {}).get(series):
                runs = [
                    r
                    | {key: r[key] * factor for key in ("tokens_per_s", "run_tokens_per_s")}
                    | {"devices_apart": factor * r["devices_apart"]}
                    for r in runs
                ]
            if per_device:  # one of the unconnected devices, not all of them together
                runs = [
                    r
                    | {
                        key: r[key] / r["devices_apart"]
                        for key in ("tokens_per_s", "run_tokens_per_s")
                    }
                    for r in runs
                ]
            best = [max(runs, key=lambda r: r[ranked_by])] if runs else []
            metrics = {m: summarize([r[m] for r in best]) for m in LOAD_METRICS}
            if not best:
                metrics[ranked_by] = {**summarize([]), "mean": 0.0}
            out.append(
                {
                    "series": series,
                    "x": {
                        "limit_level": level["label"],
                        "output_tokens": length,
                        "measure": measure,
                        **({"batch_limit": cap} if cap else {}),
                    },
                    "n_runs": len(best),
                    "n_success": len(best),
                    "n_failed": 0,
                    "stochastic": False,
                    "metrics": metrics,
                    "breakdown": None,
                    "runs": best,
                }
            )
    return out


def at_place(summary, at):
    """Whether the point belongs to this place: it names no other value of any variable."""
    values = {**summary["runs"][0], **summary["x"]}
    return all(values.get(k, v) == v for k, v in at.items())


def equal_numbers(spec, summaries):
    """At most N requests on two computers together: the fastest tested load of a pair that
    shares one model, beside twice the fastest of one computer limited to half of them. Only
    the tolerable limits, which are the ones the loads were searched for.

    ``spec``: "pairs" = (pair series, series for two apart, loads of the pair, loads of one
    computer), "limits" = the values of N, "places" = conditions; "except" in a place lists
    series that were not tested there.
    """
    if not spec:
        return []
    level = next(t for t in studies.THRESHOLDS if t["label"] == "Tolerable")
    out, emitted = [], set()
    for place in spec["places"]:
        at = {k: v for k, v in place.items() if k != "except"}
        here = [s for s in summaries if at_place(s, at)]
        for (pair, apart, *sources), limit, (measure, ranked_by) in itertools.product(
            spec["pairs"], spec["limits"], MEASURES
        ):
            if pair in place.get("except", ()):
                continue
            lengths = sorted(
                {r["output_tokens"] for s in here if s["series"] in sources[0] for r in s["runs"]}
            )
            for length in lengths:
                alone = None
                # Two apart first: the pair is measured against them.
                for series, tested, copies in ((apart, sources[1], 2), (pair, sources[0], 1)):
                    runs = [
                        r
                        for s in here
                        if s["series"] in tested
                        for r in s["runs"]
                        if r.get("output_tokens") == length
                        and r["status"] == "SUCCESS"
                        and all(r[c["metric"]] <= c["max"] for c in level["limits"])
                        and copies * r["batch_size"] * r["requests_in_flight"] <= limit
                    ]
                    if (
                        not runs
                        and series == apart
                        and not any(s["series"] in tested for s in here)
                    ):
                        continue
                    best = max(runs, key=lambda r: r[ranked_by]) if runs else None
                    metrics = {m: summarize([]) for m in (*LOAD_METRICS, "requests_served")}
                    if best:
                        best = best | {
                            key: copies * best[key]
                            for key in ("tokens_per_s", "run_tokens_per_s", "devices_apart")
                        }
                        best["requests_served"] = (
                            copies * best["batch_size"] * best["requests_in_flight"]
                        )
                        if series == pair and alone:
                            best["speedup"] = best[ranked_by] / alone[ranked_by]
                        metrics = {
                            m: summarize([best[m]]) for m in (*LOAD_METRICS, "requests_served")
                        }
                        if "speedup" in best:
                            metrics["speedup"] = summarize([best["speedup"]])
                    else:
                        metrics[ranked_by] = {**summarize([]), "mean": 0.0}
                    if series == apart:
                        alone = best
                    x = {
                        "limit_level": level["label"],
                        "output_tokens": length,
                        "measure": measure,
                        "requests_limit": limit,
                        **{k: v for k, v in at.items() if k != "output_tokens"},
                    }
                    # Pairs that share one set of apart-computers state it only once.
                    once = (series, tuple(sorted((k, str(v)) for k, v in x.items())))
                    if once in emitted:
                        continue
                    emitted.add(once)
                    out.append(
                        {
                            "series": series,
                            "x": x,
                            "n_runs": 1 if best else 0,
                            "n_success": 1 if best else 0,
                            "n_failed": 0,
                            "stochastic": False,
                            "metrics": metrics,
                            "breakdown": None,
                            "runs": [best] if best else [],
                        }
                    )
    return out


def split_software(point, summary):
    """Lists the program's time per hop apart from the delay of the distance. Every waiting
    hop has both in the same proportion, so the split follows the point's link."""
    if "software_share" in point and summary["breakdown"]:
        parts = dict(summary["breakdown"])
        parts["software_s"] = parts["network_latency_s"] * point["software_share"]
        parts["network_latency_s"] -= parts["software_s"]
        summary["breakdown"] = parts


def faster_of(groups, summaries):
    """One series for the faster of several ways: at every condition, the point of ``sources``
    with the shortest time per token, listed under ``series``."""
    out = []
    for series, sources in groups:
        found = {}
        for summary in summaries:
            tpot = summary["metrics"]["tpot_s"]["mean"]
            if summary["series"] not in sources or tpot is None:
                continue
            key = tuple(sorted(summary["x"].items()))
            if key not in found or tpot < found[key]["metrics"]["tpot_s"]["mean"]:
                found[key] = summary
        out += [summary | {"series": series} for summary in found.values()]
    return out


def add_calculated(values, points):
    """Columns that are calculated, not simulated, beside the simulated points they correct.
    ``values`` = {(series, output tokens, requests limit): {metric: value}} at the main
    conditions; no chart of the simulated speeds draws them."""
    for point in points:
        x = point["x"]
        key = (point["series"], x.get("output_tokens"), x.get("requests_limit"))
        if key in values and x.get("measure") == "with prompts" and point["n_runs"]:
            if all(x.get(k, v) == v for k, v in values["at"].items()):
                for metric, value in values[key].items():
                    point["metrics"][metric] = {**summarize([value]), "n": 0}


def times_at(summaries, at):
    return {
        s["series"]: s["metrics"]["tpot_s"]["mean"]
        for s in summaries
        if all(s["x"].get(k, v) == v for k, v in at.items())
        and s["metrics"]["tpot_s"]["mean"] is not None
    }


def sort_by_time(series, summaries, at, then=((), {})):
    """Bar charts list their series in the study's order: fastest first at ``at``. ``then`` =
    (series of a second bar chart, its conditions): those of them that have no point at
    ``at`` go before the first of that chart's series that is slower under its conditions."""
    placed, later = times_at(summaries, at), times_at(summaries, then[1])
    out = sorted((e for e in series if e["key"] in placed), key=lambda e: placed[e["key"]])
    rest = [e for e in series if e["key"] not in placed]
    for entry in sorted(rest, key=lambda e: later.get(e["key"], math.inf)):
        value = later.get(entry["key"], math.inf)
        slower = (
            i
            for i, e in enumerate(out)
            if e["key"] in then[0] and later.get(e["key"], math.inf) > value
        )
        out.insert(next(slower, len(out)), entry)
    return out


def predictions(points, summaries):
    """Theory values next to each simulated point, with the relative gap printed."""
    out = []
    for point, got in zip(points, summaries, strict=True):
        if point["stochastic"]:
            continue
        for metric, value in predict(point).items():
            measured = got["metrics"][metric]["mean"]
            if measured is not None:
                print(
                    f"{point['series']} {point['x']} {metric}: simulated {measured:.6f}, "
                    f"predicted {value:.6f}, gap {100 * (measured / value - 1):+.3f}%"
                )
            out.append(
                {
                    "series": point["series"],
                    "metric": metric,
                    "x": point["x"],
                    "value": value,
                    "source": "theorist",
                    "label": "Ideal: both link directions at once"
                    if point["mode"] == "tp"
                    else "Analytical prediction",
                    "formula_ref": "docs/theory/home_links.py"
                    if "home" in point
                    else "docs/theory/moe.py"
                    if point["mode"] == "moe"
                    else "docs/theory/predictions.py",
                }
            )
    return out


def spread(entries, repeat):
    """Draw the entries of the series in ``repeat`` at every value of its variable: they
    were simulated once because the variable cannot change them."""
    if not repeat:
        return entries
    out = []
    for entry in entries:
        if entry["series"] not in repeat["series"]:
            out.append(entry)
            continue
        out += [
            entry | {"x": {**entry["x"], repeat["variable"]: value}} for value in repeat["values"]
        ]
    return out


# The parts of a token's time that slower devices would not change.
NETWORK_PARTS = ("network_latency_s", "software_s", "network_transfer_s")


def add_calculated_time(point, summary):
    """The calculated figure beside a simulated time per token: all of it but the network
    multiplied by the point's ``device_time_factor``."""
    factor = point.get("device_time_factor")
    if not factor:
        return
    tpot, parts = summary["metrics"]["tpot_s"]["mean"], summary["breakdown"]
    values = []
    if tpot is not None and parts:
        network = sum(parts.get(key, 0.0) for key in NETWORK_PARTS)
        values = [tpot + (factor - 1) * (tpot - network)]
    # n = 0: no run stands behind the number itself.
    summary["metrics"]["tpot_calculated_s"] = {**summarize(values), "n": 0}


def build_study(study_id, meta, points, tasks, records):
    """Assemble study.json from the run records; status follows the source tree's state."""
    by_point = {p["point_id"]: [] for p in points}
    hashes, dirty = set(), False
    reused, fresh = [], []
    for task, record in zip(tasks, records, strict=True):
        by_point[task[1]["point_id"]].append(record)
        if record.pop("_was_reused", False):
            reused.append(record.pop("_reused"))
            continue
        fresh.append(record)
        hashes.add(record["_provenance"]["source_sha256"])
        dirty = dirty or record["_provenance"]["source_dirty"] is not False
    if len(hashes) != 1:
        # Someone edited the package mid-study; such a study can only be a trial.
        dirty = True
        print(f"warning: {study_id}: source files changed while the study was running")
    summaries = [point_summary(p, by_point[p["point_id"]]) for p in points]
    for point, summary in zip(points, summaries, strict=True):
        split_software(point, summary)
        add_calculated_time(point, summary)
    meta = dict(meta)
    if regroup := meta.pop("regroup", None):
        for point, summary in zip(points, summaries, strict=True):
            regroup(point, summary)
    random_runs = [s for s in summaries if s["stochastic"]]
    if random_runs:
        unfinished = sum(s["n_failed"] for s in random_runs)
        planned = sum(s["n_runs"] for s in random_runs)
        print(f"{study_id}: {unfinished} of {planned} random runs did not finish")
        meta["fixed"] = [
            *meta["fixed"],
            {"label": "Random runs that did not finish", "value": f"{unfinished} of {planned}"},
        ]
    retitle = meta.pop("retitle", None)
    wanted = meta.pop("derived", ())
    by, only = meta.pop("derived_by", None), meta.pop("derived_only", None)
    caps, scale = meta.pop("derived_caps", (None,)), meta.pop("derived_scale", None)
    equal = equal_numbers(meta.pop("derived_equal", None), summaries)
    if places := meta.pop("derived_at", None):
        derived = []
        for place in places:
            at = {k: v for k, v in place.items() if k != "except"}
            found = best_points(
                [w for w in wanted if w[0] not in place.get("except", ())],
                [s for s in summaries if at_place(s, at)],
                only=only,
                caps=caps,
                scale=scale,
            )
            derived += [point | {"x": {**at, **point["x"]}} for point in found]
    else:
        derived = best_points(wanted, summaries, by, only, caps, scale)
    repeat = meta.pop("repeat", None)
    if calculated := meta.pop("derived_calculated", None):
        add_calculated(calculated, equal)
    faster = faster_of(meta.pop("derived_faster", ()), summaries)
    then = meta.pop("sort_series_then", ((), {}))
    if at := meta.pop("sort_series_at", None):
        every = spread(summaries + faster, repeat)
        meta["series"] = sort_by_time(meta["series"], every, at, then)
    shown = spread(summaries, repeat) + derived + equal + spread(faster, repeat)
    if retitle:  # titles that state a result, with the numbers taken from the points
        retitle(meta["charts"], shown)
    # A study named as a trial stays one, however clean the code was.
    trial = study_id.endswith("-pilot")
    return {
        "schema_version": 1,
        "id": study_id,
        "status": "pilot" if dirty or trial else "final",
        "status_note": "Trial run on uncommitted code; to be rerun on a committed version."
        if dirty
        else "A trial with one set of computers and three links."
        if trial
        else None,
        **meta,
        "provenance": {
            "command": f"uv run python experiments/run_study.py {study_id}",
            **(fresh or records)[0]["_provenance"],
            "source_dirty": dirty,
            **({"runs_reused": reuse_note(reused)} if reused else {}),
        },
        "points": shown,
        "predictions": spread(predictions(points, summaries), repeat),
    }


def reuse_note(reused):
    """What provenance says about runs taken from the saved study of another page."""
    first = reused[0]
    return {
        "count": len(reused),
        "from_study": first["study"],
        "source_revision": first["source_revision"],
        "source_sha256": first["source_sha256"],
        "because": first["because"],
    }


def reusable(path, tasks, because):
    """Runs of the saved study.json at ``path`` that a task of this study asks for under the
    same name: series, point and seed. Their simulation is the same and takes hours."""
    study = json.loads(path.read_text())
    saved = {}
    for point in study["points"]:
        for run in point["runs"]:
            saved.setdefault(run["command"].split("--only ")[1], (run, point["breakdown"]))
    keys = ("source_revision", "source_sha256", "source_dirty")
    provenance = {key: study["provenance"][key] for key in keys}
    note = {
        "study": study["id"],
        "source_revision": provenance["source_revision"],
        "source_sha256": provenance["source_sha256"],
        "because": because,
    }
    found = {}
    for index, (_, point, seed, _) in enumerate(tasks):
        name = f"{point['series']}/{point['point_id']}-seed{seed}"
        if name in saved:
            run, breakdown = saved[name]
            found[index] = (
                run
                | {"_provenance": provenance, "_reused": note, "_was_reused": True}
                | ({"breakdown": breakdown} if breakdown else {})
            )
    return found


def recorded(study, tasks):
    """The run records of an existing study.json, to summarize them again without running."""
    runs = {}
    # Simulated points come before the derived ones, so the first entry of a run is its own.
    for point in study["points"]:
        for run in point["runs"]:
            name = run["command"].split("--only ")[1]
            runs.setdefault(name, (run, point["breakdown"]))
    keys = ("source_revision", "source_sha256", "source_dirty")
    provenance = {key: study["provenance"][key] for key in keys}
    records = []
    for _, point, seed, _ in tasks:
        run, breakdown = runs[f"{point['series']}/{point['point_id']}-seed{seed}"]
        if breakdown and "software_s" in breakdown:  # split again when summarized
            breakdown = dict(breakdown)
            breakdown["network_latency_s"] += breakdown.pop("software_s")
        records.append(
            run | {"_provenance": provenance} | ({"breakdown": breakdown} if breakdown else {})
        )
    return records


def revision():
    """The committed version of the tree, with a mark if anything differs from it."""

    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

    changed = git("status", "--porcelain", "--", "experiments/*.py", "experiments/*.json", "src")
    return git("rev-parse", "HEAD"), bool(changed)


def run_dirs(value):
    """Every run_dir string in a result file."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "run_dir" and isinstance(item, str):
                yield item
            else:
                yield from run_dirs(item)
    elif isinstance(value, list):
        for item in value:
            yield from run_dirs(item)


def without_run_dirs(value):
    if isinstance(value, dict):
        return {
            k: None if k == "run_dir" and isinstance(v, str) else without_run_dirs(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [without_run_dirs(v) for v in value]
    return value


def drop_runs(names, results, why):
    """Sets every run_dir of these studies to null and says so in provenance; figures and
    commands stay. Refuses if another result file refers to one of their folders. The folders
    themselves are not touched: delete them afterwards."""
    others = [
        p
        for p in (*results.glob("*/study.json"), results / "devices.json")
        if p.parent.name not in names
    ]
    used = {d for p in others for d in run_dirs(json.loads(p.read_text()))}
    for name in names:
        target = results / name / "study.json"
        study = json.loads(target.read_text())
        mine = set(run_dirs(study))
        if clash := mine & used:
            raise SystemExit(f"{name}: other result files refer to {sorted(clash)[:3]}")
        count = sum(1 for _ in run_dirs(study))
        study = without_run_dirs(study)
        study["provenance"]["runs_dropped"] = {
            "runs": count,
            "kept_whole": 0,
            "why": why,
            "command": f"uv run python experiments/run_study.py {name} --drop-runs --why <the reason>",
        }
        target.write_text(json.dumps(study, indent=1) + "\n")
        print(f"{name}: {count} run folders dropped")


def write_index(results):
    available = {p.parent.name: json.loads(p.read_text()) for p in results.glob("*/study.json")}
    # A trial study beside the others does not make their answers trials.
    status = (
        "final"
        if all(s["status"] == "final" for n, s in available.items() if not n.endswith("-pilot"))
        else "pilot"
    )
    index = studies.index(set(available), status)
    charts = {name: {c["id"] for c in s["charts"]} for name, s in available.items()}
    missing = [
        (e["study"], e["chart"])
        for q in index["questions"]
        for e in q["evidence"]
        if e["chart"] not in charts[e["study"]]
    ]
    if missing:
        raise ValueError(f"the index names charts that do not exist: {missing}")
    (results / "index.json").write_text(json.dumps(index, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="+", choices=[*sorted(studies.STUDIES), "all"])
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--only", help="<series>/<point>-seed<k>: regenerate just that run")
    parser.add_argument(
        "--reaggregate",
        action="store_true",
        help="rebuild study.json from the runs it already lists, with the current definitions",
    )
    parser.add_argument(
        "--reuse-from",
        type=Path,
        help="a saved study.json whose runs of the same name are taken instead of simulated",
    )
    parser.add_argument("--reuse-because", help="the reason, written to provenance")
    parser.add_argument(
        "--drop-runs",
        action="store_true",
        help="set every run_dir of these studies to null (not deleting the folders); needs --why",
    )
    parser.add_argument("--why", help="the reason, written to provenance by --drop-runs")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "experiments" / "results")
    args = parser.parse_args()
    names = list(studies.STUDIES) if "all" in args.study else args.study
    runs_dir, results = args.runs_dir.resolve(), args.results_dir.resolve()
    if args.drop_runs:
        if not args.why:
            parser.error("--drop-runs needs --why")
        drop_runs(names, results.resolve(), args.why)
        return
    built = {name: studies.STUDIES[name]() for name in names}
    tasks = {
        name: [(name, p, seed, runs_dir) for p in points for seed in p["seeds"]]
        for name, (_, points) in built.items()
    }
    if args.only:
        # Asked for by name, so it is kept whole.
        for group in tasks.values():
            for t in group:
                t[1].pop("drop_trace", None)
        if len(names) != 1:
            parser.error("--only needs exactly one study")
        chosen = [
            t
            for t in tasks[names[0]]
            if f"{t[1]['series']}/{t[1]['point_id']}-seed{t[2]}" == args.only
        ]
        if not chosen:
            parser.error("no run has that name")
        tasks = {names[0]: chosen}
    if args.reaggregate:
        aggregated, changed = revision()
        for name in names:
            target = results / name / "study.json"
            old = json.loads(target.read_text())
            study = build_study(name, *built[name], tasks[name], recorded(old, tasks[name]))
            study["provenance"] |= {
                "command": old["provenance"]["command"],
                "aggregation_command": f"uv run python experiments/run_study.py {name} "
                "--reaggregate",
                "aggregation_revision": aggregated,
                "aggregation_dirty": changed,
                # notes about how runs were taken or trimmed are not recomputed here
                **{
                    k: old["provenance"][k]
                    for k in ("runs_reused", "traces_dropped")
                    if k in old["provenance"]
                },
            }
            if changed:
                study |= {
                    "status": "pilot",
                    "status_note": "Summarized again by uncommitted code.",
                }
            target.write_text(json.dumps(study, indent=1) + "\n")
            print(target)
        write_index(results)
        return
    records, crashed = {}, set()
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        order = [(name, i, task) for name, group in tasks.items() for i, task in enumerate(group)]
        if args.reuse_from:
            if not args.reuse_because:
                sys.exit("--reuse-from needs --reuse-because")
            for name, group in tasks.items():
                for i, record in reusable(
                    args.reuse_from.resolve(), group, args.reuse_because
                ).items():
                    records[name, i] = record
            order = [entry for entry in order if (entry[0], entry[1]) not in records]
            print(f"{len(records)} runs taken from {args.reuse_from}", flush=True)
        # Longest first, so that no long run is left to start when the others are done.
        order.sort(key=lambda entry: -cost(entry[2]))
        futures = {pool.submit(execute, task): (name, i) for name, i, task in order}
        for done, future in enumerate(as_completed(futures), 1):
            name, i = futures[future]
            try:
                record = records[name, i] = future.result()
            except Exception as error:  # a crash is a bug, not a simulated failure
                crashed.add(name)
                print(f"CRASH {name} {tasks[name][i][1]['point_id']}: {error!r}", flush=True)
                continue
            print(
                f"[{done}/{len(futures)} {time.monotonic() - started:.0f}s] {tasks[name][i][1]['point_id']} "
                f"{record['status']} ttft={record['ttft_s']} tpot={record['tpot_s']} "
                f"took {record['_wall_s']:.0f}s",
                flush=True,
            )
    if args.only:
        return
    # Written only after every run has finished, so results do not dirty the tree mid-run.
    finished = {
        name: build_study(
            name, *built[name], tasks[name], [records[name, i] for i in range(len(tasks[name]))]
        )
        for name in names
        if name not in crashed
    }
    for name, study in finished.items():
        target = results / name / "study.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(study, indent=1) + "\n")
        print(target)
    write_index(results)
    if crashed:
        sys.exit(f"not written because a run crashed: {sorted(crashed)}")


if __name__ == "__main__":
    main()
