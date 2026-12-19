"""Run a study and write experiments/results/<study>/study.json.

From the repository root:

    uv run python experiments/run_study.py all --jobs 8

Full run directories go to runs/studies/<study>/<series>/<point>-seed<k>/ (ignored by git);
the small summary in experiments/results/ is what the workbench reads. A single run can be
regenerated with --only <series>/<point>-seed<k>, which leaves study.json untouched.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distributed_llm_simulation import SimulationConfig  # noqa: E402
from distributed_llm_simulation.analysis.metrics import nearest_rank  # noqa: E402
from distributed_llm_simulation.application import run_experiment  # noqa: E402
from experiments import studies  # noqa: E402
from experiments.predict import predict  # noqa: E402
from experiments.scenarios import build_hardware  # noqa: E402
from experiments.workloads import (  # noqa: E402
    pipeline,
    single_device_spill,
    single_gpu_cpu,
    tensor_parallel,
    weight_bytes,
)

METRICS = ("ttft_s", "tpot_s", "decode_tokens_per_s", "longest_gap_s")
COMPONENTS = tuple(key for key, _, _ in studies.BREAKDOWN)
PRIORITY = COMPONENTS[:-1]


def decode_breakdown(workload, hardware, execution, result, tokens):
    """Mean seconds per decode token between the first and the last token.

    Each moment is counted once, under the first component in PRIORITY that is active on
    any device, so devices working at the same time are not added up. For one request on a
    pipeline nothing overlaps and this is the plain sum of the activity times.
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
            add(key, ready, finish)
        elif any(r.startswith("channel:net/") for r, _ in activity.rate_demands):
            add("network_latency_s", start, ready)
            add("network_transfer_s", ready, finish)
        else:  # weights streamed from SSD or across PCIe, and staging copies on a GPU host
            add("weight_loading_s", start, finish)
    total = dict.fromkeys(COMPONENTS, 0.0)
    active = dict.fromkeys(PRIORITY, 0)
    last = begin
    for now, step, component in sorted(edges, key=lambda e: e[0]):
        if now > last:
            total[next((c for c in PRIORITY if active[c]), "other_s")] += now - last
            last = now
        active[component] += step
    total["other_s"] += end - last
    return {key: value / (len(tokens) - 1) for key, value in total.items()}


def execute(task):
    """One deterministic run of one point; returns what study.json records about it."""
    study_id, point, seed, runs_dir = task
    started = time.monotonic()
    name = f"{point['series']}/{point['point_id']}-seed{seed}"
    output = runs_dir / "studies" / study_id / name
    devices = point["devices"]
    hardware = build_hardware(point["point_id"], devices)
    spec = point["workload"]
    if point["mode"] == "spill":
        workload, plan = single_device_spill(devices[0], **spec)
    elif point["mode"] in ("cpu_offload", "cpu_hybrid"):
        workload, plan = single_gpu_cpu(
            devices[0], **spec, prompt_on_gpu=point["mode"] == "cpu_hybrid"
        )
    elif point["mode"] == "tp":
        workload, plan = tensor_parallel(devices, **spec)
    else:
        workload, plan = pipeline(devices, **spec, layers=point.get("layers"))
    config = SimulationConfig(
        network_mode="fluid",
        seed=seed,
        max_events=20_000_000,
        check_invariants=point.get("check_invariants", False),
    )
    if output.exists():
        shutil.rmtree(output)
    result = run_experiment(hardware, workload, plan, config, output)
    record = {
        "seed": seed,
        "run_dir": output.relative_to(runs_dir).as_posix(),
        "status": result.status,
        "command": f"uv run python experiments/run_study.py {study_id} --only {name}",
        "weight_bytes": weight_bytes(workload),
        **dict.fromkeys(METRICS),
    }
    if result.status != "SUCCESS":
        record["failure_reason"] = result.failure_reason
    markers = result.requests[0]["markers"]
    tokens = sorted(
        (int(k.split("_")[1]), v) for k, v in markers.items() if k.startswith("token_") and v
    )
    tokens = [t for _, t in tokens]
    if result.status == "SUCCESS":
        record["ttft_s"] = tokens[0] - result.requests[0]["arrival_s"]
        record["tpot_s"] = (tokens[-1] - tokens[0]) / (len(tokens) - 1)
        record["decode_tokens_per_s"] = 1 / record["tpot_s"]
        record["longest_gap_s"] = max(b - a for a, b in zip(tokens, tokens[1:], strict=False))
        execution = execution_of(output)
        record["breakdown"] = decode_breakdown(workload, hardware, execution, result, tokens)
    manifest = json.loads((output / "manifest.json").read_text())
    record["_provenance"] = {
        key: manifest[key] for key in ("source_revision", "source_sha256", "source_dirty")
    }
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


def point_summary(point, runs):
    good = [r for r in runs if r["status"] == "SUCCESS"]
    breakdown = None
    if good:
        breakdown = {k: mean(r["breakdown"][k] for r in good) for k in COMPONENTS}
    return {
        "series": point["series"],
        "x": point["x"],
        "n_runs": len(runs),
        "n_success": len(good),
        "n_failed": len(runs) - len(good),
        "stochastic": point["stochastic"],
        "metrics": {m: summarize([r[m] for r in good]) for m in METRICS},
        "breakdown": breakdown,
        "runs": [
            {k: v for k, v in r.items() if k not in ("breakdown", "_provenance", "_wall_s")}
            for r in runs
        ],
    }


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
                    "label": "Analytical prediction",
                    "formula_ref": "docs/theory/predictions.py",
                }
            )
    return out


def build_study(study_id, meta, points, tasks, records):
    """Assemble study.json from the run records; status follows the source tree's state."""
    by_point = {p["point_id"]: [] for p in points}
    hashes, dirty = set(), False
    for task, record in zip(tasks, records, strict=True):
        by_point[task[1]["point_id"]].append(record)
        hashes.add(record["_provenance"]["source_sha256"])
        dirty = dirty or record["_provenance"]["source_dirty"] is not False
    if len(hashes) != 1:
        # Someone edited the package mid-study; such a study can only be a trial.
        dirty = True
        print(f"warning: {study_id}: source files changed while the study was running")
    summaries = [point_summary(p, by_point[p["point_id"]]) for p in points]
    return {
        "schema_version": 1,
        "id": study_id,
        "status": "pilot" if dirty else "final",
        "status_note": "Trial run on uncommitted code; to be rerun on a committed version."
        if dirty
        else None,
        **meta,
        "provenance": {
            "command": f"uv run python experiments/run_study.py {study_id}",
            **records[0]["_provenance"],
            "source_dirty": dirty,
        },
        "points": summaries,
        "predictions": predictions(points, summaries),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="+", choices=[*sorted(studies.STUDIES), "all"])
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--only", help="<series>/<point>-seed<k>: regenerate just that run")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "experiments" / "results")
    args = parser.parse_args()
    names = list(studies.STUDIES) if "all" in args.study else args.study
    runs_dir, results = args.runs_dir.resolve(), args.results_dir.resolve()
    built = {name: studies.STUDIES[name]() for name in names}
    tasks = {
        name: [(name, p, seed, runs_dir) for p in points for seed in p["seeds"]]
        for name, (_, points) in built.items()
    }
    if args.only:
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
    records, crashed = {}, set()
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(execute, task): (name, i)
            for name, group in tasks.items()
            for i, task in enumerate(group)
        }
        for done, future in enumerate(as_completed(futures), 1):
            name, i = futures[future]
            try:
                record = records[name, i] = future.result()
            except Exception as error:  # a crash is a bug, not a simulated failure
                crashed.add(name)
                print(f"CRASH {name} {tasks[name][i][1]['point_id']}: {error!r}", flush=True)
                continue
            print(
                f"[{done}/{len(futures)} {time.monotonic() - started:.0f}s] {record['run_dir']} "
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
    available = {p.parent.name: json.loads(p.read_text()) for p in results.glob("*/study.json")}
    status = "final" if all(s["status"] == "final" for s in available.values()) else "pilot"
    index = studies.index(set(available), status)
    (results / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    if crashed:
        sys.exit(f"not written because a run crashed: {sorted(crashed)}")


if __name__ == "__main__":
    main()
