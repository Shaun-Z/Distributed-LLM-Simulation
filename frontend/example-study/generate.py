"""Generate example study files for developing and testing the results page.

NOT RESEARCH RESULTS. The runs are real simulations, but of a two-layer toy decoder on
two synthetic hosts, with limits picked so that every state of the page appears. Only
example-tradeoff has no runs at all: a formula makes up its values. Nothing here is loaded unless the server is pointed at it. From the repository root:

    uv run python frontend/example-study/generate.py --output /tmp/heterosim-example
    HETEROSIM_STUDIES_DIR=/tmp/heterosim-example/results \
      uv run --extra web heterosim ui --runs-dir /tmp/heterosim-example/runs --port 8772
"""

from __future__ import annotations

import argparse
from math import ceil, comb
from pathlib import Path

from distributed_llm_simulation import (
    Lowerer,
    SimulationConfig,
    Simulator,
    load_hardware,
)
from distributed_llm_simulation.analysis.metrics import interval_union, nearest_rank
from distributed_llm_simulation.io import write_json, write_results
from distributed_llm_simulation.models.network import markov_capacity
from distributed_llm_simulation.spec import HardwareSpec
from distributed_llm_simulation.workloads import (
    TransformerConfig,
    TransformerWorkloadBuilder,
    llm_metrics,
)

NOTE = (
    "Example only: a two-layer toy decoder on made-up hardware. "
    "These numbers say nothing about real devices or about the research question."
)
PLACEMENTS = {
    "pipeline": {"stages": (("gpu0",), ("gpu1",)), "pools": (("hbm0",), ("hbm1",))},
    "tensor": {"stages": (("gpu0", "gpu1"),), "pools": (("hbm0", "hbm1"),)},
    "single": {"stages": (("gpu0",),), "pools": (("hbm0",),)},
    "slow": {"stages": (("gpu0",),), "pools": (("hbm0",),)},
}
SERIES = [
    ("pipeline", "Pipeline over 2 hosts", "candidate", "Each host runs half of the layers."),
    ("tensor", "Tensor parallel over 2 hosts", "candidate", "Both hosts share every layer."),
    ("single", "One host alone", "baseline", "The whole toy model on one host."),
    (
        "slow",
        "One slow host alone",
        "baseline",
        "The same host, but every operator takes 30 times longer to start.",
    ),
]
VARIABLES = {
    "latency_us": ("One-way latency", "µs", "Fixed delay added to every transfer between hosts."),
    "bandwidth_gbit": ("Link bandwidth", "Gbit/s", "Peak rate of the link between hosts."),
}
COMPONENTS = [
    ("compute_s", "Compute and memory reads", "At least one operator is running."),
    ("latency_s", "Network latency", "No operator runs; a transfer waits for its fixed delay."),
    ("transfer_s", "Network transfer", "No operator runs; bytes are moving."),
    ("other_s", "Other", "Time not covered by the parts above."),
]
METRICS = [
    ("ttft_s", "TTFT", "From request arrival to the first delivered token."),
    ("tpot_s", "TPOT", "Mean gap between later tokens; the first token is excluded."),
]


def simulate(series, x, seed, *, fluctuating=False, max_sim_time=1e30):
    hardware = load_hardware("profiles/hardware/two_hosts.yaml").model_dump()
    bandwidth = x.get("bandwidth_gbit", 100) * 1e9 / 8
    for channel in hardware["channels"]:
        if channel["kind"] == "network":
            channel["latency_s"] = x.get("latency_us", 10) * 1e-6
            channel["payload_Bps"] = bandwidth
    for resource in hardware["resources"]:
        if resource["id"].startswith("wan_"):
            resource["capacity"] = bandwidth
    if series == "slow":
        for kernel in hardware["kernel_profiles"]:
            kernel["launch_s"] *= 30
    hardware = HardwareSpec.model_validate(hardware)
    processes = ()
    if fluctuating:
        processes = tuple(
            markov_capacity(
                rid,
                seed=seed,
                horizon_s=0.05,
                capacities=(bandwidth, bandwidth / 20, 0),
                transition_rates=((0, 400, 200), (900, 0, 100), (900, 100, 0)),
            )
            for rid in ("wan_01", "wan_10")
        )
    config = SimulationConfig(
        network_mode="fluid",
        seed=seed,
        capacity_processes=processes,
        max_sim_time=max_sim_time,
    )
    builder = TransformerWorkloadBuilder(TransformerConfig(decode_steps=4))
    workload, placement = builder.build(**PLACEMENTS[series])
    execution = Lowerer(hardware).compile(workload, placement)
    result = Simulator(hardware, config=config).run(execution)
    inputs = {"hardware": hardware, "workload": workload, "placement": placement}
    return result, {**inputs, "config": config, "execution": execution}


def decompose(result):
    """Split the decode interval into exclusive parts, per token after the first."""
    markers = sorted(v for k, v in result.requests[0]["markers"].items() if "token_" in k)
    low, high = markers[0], markers[-1]
    compute, moving, waiting = [], [], []
    for row in result.timeline:
        start, finish = row["start_s"], row["finish_s"]
        if row["kind"] == "transfer":
            waiting.append((start, start + row["setup_s"]))
            moving.append((start + row["setup_s"], finish))
        else:
            compute.append((start, finish))

    def covered(*groups):
        clipped = [(max(a, low), min(b, high)) for g in groups for a, b in g]
        return interval_union([(a, b) for a, b in clipped if b > a])

    steps = len(markers) - 1
    c, cw, all_ = covered(compute), covered(compute, waiting), covered(compute, waiting, moving)
    parts = {"compute_s": c, "latency_s": cw - c, "transfer_s": all_ - cw}
    parts["other_s"] = high - low - all_
    return {key: value / steps for key, value in parts.items()}


def p95_summary(values, unfinished):
    """p95 and its 95% order-statistic interval; runs that did not finish rank as slowest."""
    ranked = sorted(values) + [None] * unfinished
    n = len(ranked)
    if n < 60:
        return None, None
    # The chance that the true p95 lies below the value of each rank.
    below = [
        sum(comb(n, i) * 0.95**i * 0.05 ** (n - i) for i in range(rank)) for rank in range(1, n + 1)
    ]
    low = max(rank for rank in range(1, n + 1) if below[rank - 1] <= 0.025)
    high = next((rank for rank in range(1, n + 1) if below[rank - 1] >= 0.975), None)
    interval = {
        "statistic": "p95",
        "level": 0.95,
        "low": ranked[low - 1],
        "high": ranked[high - 1] if high else None,
        "method": "order statistics",
    }
    return ranked[ceil(0.95 * n) - 1], [interval]


class Generator:
    def __init__(self, output, only):
        self.output, self.only = output, only

    def point(self, study, series, x, seeds=(0,), stochastic=False, **options):
        runs, breakdown = [], None
        tag = "-".join(f"{k.split('_')[0]}{v}" for k, v in x.items()) or "fixed"
        for seed in seeds:
            relative = f"studies/{study}/{series}/{tag}-seed{seed}"
            run = {"seed": seed, "run_dir": relative}
            run["command"] = (
                "uv run python frontend/example-study/generate.py "
                f"--output {self.output} --only {relative}"
            )
            if self.only and self.only != relative:
                continue
            result, inputs = simulate(series, x, seed, **options)
            directory = self.output / "runs" / relative
            write_results(result, directory, **inputs, overwrite=bool(self.only))
            run["status"] = result.status
            measured = {"ttft_s": None, "tpot_s": None}
            if result.status == "SUCCESS":
                llm = llm_metrics(result)
                write_json(directory / "llm_metrics.json", llm)
                measured = {key: llm["requests"][0][key] for key in measured}
                breakdown = decompose(result)
            else:
                run["failure_reason"] = result.failure_reason or "Stopped at the time limit."
            runs.append({**run, **measured})
        good = [r for r in runs if r["status"] == "SUCCESS"]
        metrics = {}
        for key, _, _ in METRICS:
            values = [r[key] for r in good]
            p95, interval = p95_summary(values, len(runs) - len(good))
            metrics[key] = {
                "n": len(values),
                "mean": sum(values) / len(values) if values else None,
                "p50": nearest_rank(values, 0.5),
                "p95": p95,
                "min": min(values, default=None),
                "max": max(values, default=None),
                "ci": interval if stochastic else None,
            }
        return {
            "series": series,
            "x": x,
            "n_runs": len(runs),
            "n_success": len(good),
            "n_failed": len(runs) - len(good),
            "stochastic": stochastic,
            "metrics": metrics,
            "breakdown": breakdown if len(runs) == 1 else None,
            "runs": runs,
        }

    def study(
        self,
        sid,
        *,
        title,
        question,
        question_ids,
        variables,
        charts,
        points,
        replace=None,
        **extra,
    ):
        keys = {p["series"] for p in points}
        write_json(
            self.output / "results" / sid / "study.json",
            {
                "schema_version": 1,
                "id": sid,
                "title": title,
                "question": question,
                "question_ids": question_ids,
                "status": "example",
                "status_note": NOTE,
                "synthetic_hardware": True,
                "synthetic_note": NOTE,
                "sample_unit": "independent runs, one request each",
                "provenance": {
                    "command": f"{__doc__.split('    ')[1].strip()}",
                },
                "variables": [
                    dict(
                        zip(("key", "label", "unit", "definition"), (k, *VARIABLES[k]), strict=True)
                    )
                    for k in variables
                ],
                "metrics": [
                    {"key": k, "label": label, "unit": "s", "better": "lower", "definition": d}
                    for k, label, d in METRICS
                ],
                "series": [
                    {"key": k, "label": label, "role": role, "definition": d}
                    | ({"baseline_id": "B1"} if role == "baseline" else {})
                    for k, label, role, d in SERIES
                    if k in keys
                ],
                "thresholds": [
                    {
                        "id": f"example-{name}",
                        "label": f"Example limit {name.upper()}",
                        "limits": [
                            {"metric": "ttft_s", "max": ttft},
                            {"metric": "tpot_s", "max": tpot},
                        ],
                    }
                    for name, ttft, tpot in (("a", 0.5e-3, 0.5e-3), ("b", 4e-3, 2e-3))
                ],
                "threshold_statistic": "p95",
                "fixed": [
                    {"label": "Model", "value": "2-layer toy decoder, 64 hidden units"},
                    {"label": "Prompt", "value": 8, "unit": "tokens"},
                    {"label": "Generated", "value": 5, "unit": "tokens"},
                ],
                "assumptions": ["Toy model and toy hardware, chosen to finish quickly."],
                "limitations": ["Example data. No conclusion can be drawn from it."],
                "charts": charts,
                "breakdown_components": [
                    {"key": k, "label": label, "definition": d} for k, label, d in COMPONENTS
                ],
                "breakdown_of": "p50",
                "points": points,
                "predictions": [],
                **extra,
                **(replace or {}),
            },
        )


def tradeoff():
    """Parts of a study with one metric against another. Made up by a formula, nothing is run."""
    note = "Example only: these values come from a made-up formula, not from a simulation."
    names = {
        "user_tokens_per_s": ("Speed per user", "token/s", "higher", "Tokens per second of the slowest request."),
        "tokens_per_s": ("Total speed", "token/s", "higher", "Tokens per second of all requests together."),
        "usd_per_million_tokens": ("Electricity per million answer tokens", "USD", "lower", "At a made-up price and power."),
        "ttft_s": ("Time to first token", "s", "lower", "Wait before the first token."),
    }  # fmt: skip
    metrics = [
        {
            "key": key + end,
            "label": label + more,
            "unit": unit,
            "better": better,
            "definition": "Made up: the same with every device 1.5 times slower." if end else d,
        }
        for end, more in (("", ""), ("_slow", ", slower devices"))
        for key, (label, unit, better, d) in names.items()
    ]

    def setting(delay, size, batches, slower):
        step = (7.5e-3 + 1.6e-3 * size) * slower
        around = 8 * (step + (delay + 7) / 1e3)
        waiting, computing = batches * size / around, size / step
        total = 0.98 * min(waiting, computing)
        limit = "contexts" if batches * size >= 96 else "delay"
        values = {
            "user_tokens_per_s": total / (batches * size),
            "tokens_per_s": total,
            "usd_per_million_tokens": 8 * (120 + 330 * total / computing) / total / 3.6 * 0.17,
            "ttft_s": 2 * slower + batches * size / 20,
        }
        return values, "computing" if computing < waiting else limit

    def summaries(values):
        return {
            k: {"n": 1, "mean": v, "p50": v, "p95": None, "min": v, "max": v}
            for k, v in values.items()
        }

    points = []
    for delay in (0.2, 10, 30, 100):
        for size in (1, 2, 4, 8):
            for batches in (1, 2, 4, 8, 12, 16, 24):
                fits = size * batches <= 100
                if size * batches > 160:
                    continue
                point = {
                    "series": "split",
                    "x": {
                        "one_way_latency_ms": delay,
                        "concurrent_requests": size * batches,
                        "batch_size": size,
                    },
                    "n_runs": 1,
                    "n_success": int(fits),
                    "n_failed": int(not fits),
                    "stochastic": False,
                }
                if fits:
                    values, limit = setting(delay, size, batches, 1)
                    slow, slow_limit = setting(delay, size, batches, 1.5)
                    slow = {key + "_slow": value for key, value in slow.items()}
                    load = {"batch_size": size, "requests_in_flight": batches}
                    run = {"status": "SUCCESS", **load}
                    point |= {
                        "metrics": summaries(values | slow),
                        "runs": [run | values],
                        "slow_runs": [run | slow],
                        "limited_by": limit,
                        "limited_by_slow": slow_limit,
                    }
                else:
                    reason = "Example: the contexts do not fit into memory."
                    run = {"status": "FAILED", "failure_reason": reason}
                    point |= {"metrics": {}, "runs": [run], "slow_runs": [run]}
                points.append(point)
    for size, batches in ((1, 16), (2, 24), (4, 24)):
        values, limit = setting(200, size, batches, 1)
        slow = setting(200, size, batches, 1.5)[0]
        values |= {key + "_slow": value for key, value in slow.items()}
        points.append(
            {
                "series": "formula",
                "x": {
                    "one_way_latency_ms": 200,
                    "concurrent_requests": size * batches,
                    "batch_size": size,
                },
                "n_runs": 0,
                "n_success": 0,
                "n_failed": 0,
                "stochastic": False,
                "basis": "calculated",
                "metrics": {key: {"n": 0, "p50": value} for key, value in values.items()},
                "runs": [],
                "limited_by": limit,
            }
        )
    published = ((2.2, 0.21, 256), (4, 0.24, 128), (7, 0.31, 64), (11, 0.45, 32), (16, 0.8, 16))
    points += [
        {
            "series": "center",
            "x": {"concurrent_requests": requests},
            "n_runs": 0,
            "n_success": 0,
            "n_failed": 0,
            "stochastic": False,
            "basis": "published",
            "metrics": {
                key: {"n": 0, "p50": value}
                for key, value in (("user_tokens_per_s", speed), ("usd_per_million_tokens", cost))
            },
            "runs": [],
        }
        for speed, cost, requests in published
    ]
    shape = {
        "kind": "tradeoff",
        "x": "user_tokens_per_s",
        "curves": "one_way_latency_ms",
        "x_scale": "log",
        "y_scale": "log",
    }
    reading = "Each point is one tested number and grouping of requests."

    def slow(metric):
        return {"x": "user_tokens_per_s_slow", "metric": metric + "_slow"}

    return {
        "status_note": note,
        "synthetic_note": note,
        "sample_unit": "one made-up value for each setting",
        "metrics": metrics,
        "variables": [
            {"key": "one_way_latency_ms", "label": "One-way delay", "unit": "ms"},
            {"key": "concurrent_requests", "label": "Requests at once", "unit": ""},
            {"key": "batch_size", "label": "Requests per batch", "unit": ""},
        ],
        "series": [
            {
                "key": "split",
                "label": "8 desktops sharing",
                "role": "candidate",
                "definition": "Made up: eight equal computers, each with an eighth of the model.",
            },
            {
                "key": "formula",
                "label": "8 desktops sharing, calculated",
                "role": "candidate",
                "definition": "Made up: stands for settings too large to simulate.",
            },
            {
                "key": "center",
                "label": "Data center, graphics cards only",
                "role": "reference",
                "definition": "Made up. Electricity of the graphics cards alone, without the rest "
                "of the server and the building. The speed is that of the median request, while "
                "the sharing computers are judged by their slowest one; neither was converted.",
            },
        ],
        "thresholds": [
            {
                "id": name.lower(),
                "label": name,
                "limits": [{"metric": "user_tokens_per_s", "min": v}],
            }
            for name, v in (("Interactive", 5), ("Tolerable", 1))
        ],
        "fixed": [],
        "limiters": [
            {"key": key, "label": label, "definition": definition}
            for key, label, definition in (
                ("computing", "Computing", "The busiest computer works at least 90% of the time."),
                ("upload", "Upload", "The busiest upload is in use at least 90% of the time."),
                ("contexts", "Memory for contexts", "No more requests fit into memory."),
                ("delay", "Delay", "None of the others: the computers wait for each other."),
            )
        ],
        "limiters_basis": "simulation",
        "breakdown_components": [],
        "breakdown_of": None,
        "points": points,
        "charts": [
            shape
            | {
                "id": "total",
                "title": "Example: more requests raise the total speed, but each user waits longer",
                "reading": reading,
                "metric": "tokens_per_s",
                "slow": slow("tokens_per_s"),
                "series": ["split", "formula"],
            },
            shape
            | {
                "id": "cost",
                "title": "Example: sharing needs more electricity per token than a data center",
                "reading": reading,
                "metric": "usd_per_million_tokens",
                "slow": slow("usd_per_million_tokens"),
                "reference_lines": [
                    {
                        "y": 0.6,
                        "label": "Cheapest API price (hardware and profit included)",
                        "note": "Made up. A price pays for hardware, staff and profit as well; the "
                        "curves are electricity only.",
                    }
                ],
            },
        ],
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", help="regenerate one run directory and leave the rest alone")
    args = parser.parse_args()
    if not args.only and args.output.exists() and any(args.output.iterdir()):
        parser.error("choose a new output directory")
    g = Generator(args.output, args.only)

    latencies = (10, 50, 200, 1000)
    latency = [
        g.point("example-latency", s, {"latency_us": value})
        for s in ("pipeline", "tensor")
        for value in latencies
    ] + [g.point("example-latency", s, {}) for s in ("single", "slow")]
    grid = [
        g.point("example-map", "pipeline", {"latency_us": value, "bandwidth_gbit": rate})
        for value in latencies
        for rate in (0.01, 0.1, 1)
    ]
    unstable = [
        g.point(
            "example-unstable",
            "pipeline",
            {"latency_us": value},
            seeds=range(count),
            stochastic=True,
            fluctuating=True,
            max_sim_time=limit,
        )
        for value, count, limit in (
            (10, 100, 1e30),
            (50, 8, 1e30),
            (100, 100, 5e-3),
            (200, 200, 9e-3),
            (1000, 4, 4e-3),
        )
    ] + [g.point("example-unstable", s, {}) for s in ("single", "slow")]
    if args.only:
        return

    for path in ("example-latency", "example-map", "example-unstable", "example-tradeoff"):
        (args.output / "results" / path).mkdir(parents=True)
    start = latency[0]["metrics"]["tpot_s"]["p50"]
    g.study(
        "example-latency",
        title="Example: latency sweep",
        question="Example: how does latency between hosts change token time?",
        question_ids=["Q1", "Q2", "Q3"],
        variables=["latency_us"],
        points=latency,
        charts=[
            {
                "id": "tpot",
                "title": "Example: token time grows with latency, and tensor parallel suffers most",
                "reading": "Lower is faster. The flat line is one host, which has no network.",
                "kind": "line",
                "metric": "tpot_s",
                "x": "latency_us",
                "series": None,
                "x_scale": "log",
                "y_scale": "log",
            },
            {
                "id": "parts",
                "title": "Example: above 200 µs almost all of a token is network latency",
                "reading": "Each bar is the time of one token, split by what it was spent on.",
                "kind": "breakdown",
                "x": "latency_us",
                "series": ["pipeline", "single"],
            },
        ],
        predictions=[
            {
                "series": "pipeline",
                "metric": "tpot_s",
                "x": {"latency_us": value},
                "value": start + 2 * (value - 10) * 1e-6,
                "label": "Token time at 10 µs plus two extra one-way delays",
                "source": "example arithmetic",
            }
            for value in latencies
        ],
    )
    g.study(
        "example-map",
        title="Example: latency and bandwidth map",
        question="Example: which networks stay within the limits?",
        question_ids=["Q1"],
        variables=["latency_us", "bandwidth_gbit"],
        points=grid,
        charts=[
            {
                "id": "map",
                "title": "Example: latency matters more than bandwidth",
                "reading": "Each cell is one network. The number is TPOT.",
                "kind": "heatmap",
                "metric": "tpot_s",
                "x": "latency_us",
                "y": "bandwidth_gbit",
            }
        ],
    )
    g.study(
        "example-unstable",
        title="Example: fluctuating link",
        question="Example: what does an unstable link do to the slowest runs?",
        question_ids=["Q5"],
        variables=["latency_us"],
        points=unstable,
        charts=[
            {
                "id": "tail",
                "title": "Example: outages stretch the slowest runs far beyond the median",
                "reading": "Every run sees a different random sequence of slowdowns and outages.",
                "kind": "line",
                "metric": "tpot_s",
                "x": "latency_us",
                "x_scale": "log",
                "y_scale": "log",
            }
        ],
    )
    g.study(
        "example-tradeoff",
        title="Example: many requests at once",
        question="Example: what does a higher total speed cost each user?",
        question_ids=["Q6"],
        **{"variables": [], "points": [], "charts": []},
        replace=tradeoff(),
    )
    question = {"assumptions": ["Toy model."], "limitations": ["Example data."]}
    write_json(
        args.output / "results" / "index.json",
        {
            "schema_version": 1,
            "status": "example",
            "question": "Example: is it worth splitting a toy decoder over two hosts?",
            "answer": "Example answer: no. The toy model fits on one host, which is always faster.",
            "outcome": "unfavourable",
            "synthetic_note": NOTE,
            "questions": [
                {
                    "id": "Q1",
                    "label": "Usability",
                    "question": "Example: which networks stay within the limits?",
                    "answer": "Example answer: limit A holds up to 200 µs one-way latency on fast links.",
                    "outcome": "mixed",
                    "confidence": "medium",
                    "confidence_note": "Example note: one deterministic run per point.",
                    "explanations": [
                        {
                            "text": "Example explanation: each token crosses the link twice, "
                            "so it waits for the one-way latency twice.",
                            "basis": "simulation",
                        },
                        {
                            "text": "Example calculation: a host that leaves costs one repeated "
                            "first token.",
                            "basis": "calculation",
                        },
                    ],
                    "evidence": [
                        {"study": "example-latency", "chart": "tpot", "main": True},
                        {"study": "example-map", "chart": "map", "main": True},
                    ],
                    **question,
                },
                {
                    "id": "Q3",
                    "label": "Bottleneck",
                    "question": "Example: where does the time of one token go?",
                    "answer": "Example answer: into network latency, once it exceeds 200 µs.",
                    "outcome": "unfavourable",
                    "confidence": "high",
                    "confidence_note": "Example note: the parts add up to the measured TPOT.",
                    "evidence": [{"study": "example-latency", "chart": "parts"}],
                    **question,
                },
                {
                    "id": "Q4",
                    "label": "Sharing",
                    "question": "Example: a question without an answer yet.",
                    "answer": None,
                },
                {
                    "id": "Q5",
                    "label": "Instability",
                    "question": "Example: what does an unstable link do to the slowest runs?",
                    "answer": "Example answer: it makes them several times slower.",
                    "outcome": "unfavourable",
                    "confidence": "low",
                    "confidence_note": "Example note: two of the points have too few runs.",
                    "evidence": [{"study": "example-unstable", "chart": "tail"}],
                    **question,
                },
                {
                    "id": "Q6",
                    "label": "Many users",
                    "question": "Example: what does a higher total speed cost each user?",
                    "answer": "Example answer: more than half of the speed that one user alone has.",
                    "outcome": "mixed",
                    "confidence": "none",
                    "confidence_note": "Example note: made up by a formula.",
                    "evidence": [
                        {"study": "example-tradeoff", "chart": "total", "main": True},
                        {"study": "example-tradeoff", "chart": "cost", "main": True},
                    ],
                    **question,
                },
            ],
            "glossary": [
                {
                    "term": "TTFT",
                    "name": "Time to first token",
                    "definition": "How long the user waits before the first token appears.",
                },
                {
                    "term": "TPOT",
                    "name": "Time per output token",
                    "definition": "Average gap between later tokens. 0.2 s means 5 tokens per second.",
                },
                {
                    "term": "p95",
                    "name": "95th percentile",
                    "definition": "95 of 100 runs are at least this fast.",
                },
            ],
        },
    )
    print(args.output / "results")


if __name__ == "__main__":
    main()
