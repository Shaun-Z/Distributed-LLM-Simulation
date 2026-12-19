"""Measure one 70B-class pipeline run: wall time per phase, graph size and peak memory.

uv run python examples/benchmark_scale.py --stages 4 --prompt 128 --decode 4
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from distributed_llm_simulation import Lowerer, SimulationConfig, Simulator  # noqa: E402
from distributed_llm_simulation.workloads import llm_metrics  # noqa: E402
from experiments.scenarios import NETWORK_TIERS, build_hardware, make_devices  # noqa: E402
from experiments.workloads import pipeline  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", type=int, default=4)
    parser.add_argument("--prompt", type=int, default=128)
    parser.add_argument("--decode", type=int, default=32)
    parser.add_argument("--requests", type=int, default=1)
    parser.add_argument("--trace-level", default="summary")
    parser.add_argument("--no-invariants", action="store_true")
    args = parser.parse_args()
    devices = make_devices(("mini",) * args.stages, NETWORK_TIERS["metro"])
    clock = [time.perf_counter()]
    hardware = build_hardware("benchmark", devices)
    workload, plan = pipeline(
        devices,
        model="70b",
        prompt_length=args.prompt,
        decode_steps=args.decode,
        microbatches=args.requests,
    )
    clock.append(time.perf_counter())
    execution = Lowerer(hardware).compile(workload, plan)
    clock.append(time.perf_counter())
    config = SimulationConfig(
        network_mode="fluid",
        trace_level=args.trace_level,
        check_invariants=not args.no_invariants,
        max_events=10**8,
    )
    result = Simulator(hardware, config=config).run(execution)
    clock.append(time.perf_counter())
    rows = llm_metrics(result)["requests"]
    phases = [round(b - a, 3) for a, b in zip(clock, clock[1:], strict=False)]
    print(
        json.dumps(
            {
                **vars(args),
                "status": result.status,
                "activities": len(execution.activities),
                "input_edges": sum(len(a.input_replica_ids) for a in execution.activities),
                **dict(zip(("build_s", "lower_s", "run_s"), phases, strict=True)),
                "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
                "ttft_s": max(r["ttft_s"] for r in rows),
                "tpot_s": max((r["tpot_s"] for r in rows if r["tpot_s"]), default=None),
            }
        )
    )


if __name__ == "__main__":
    main()
