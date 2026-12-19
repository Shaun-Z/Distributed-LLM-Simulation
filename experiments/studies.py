"""Study definitions: which points to run, and how the workbench should describe them.

A study function returns (metadata copied into study.json, list of points). Every chart
varies one thing around the same reference: four small devices, 30 ms one-way delay,
100 / 300 Mbit/s up / down links, a 256-token prompt and one request at a time.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from experiments.scenarios import (
    DEVICE_CLASSES,
    GB,
    MBIT,
    NETWORK_TIERS,
    Device,
    Link,
    make_devices,
)
from experiments.workloads import MODELS, SPILL_RESERVE_BYTES, layer_weight_bytes

PROMPT = 256
DECODE_STEPS = 8
# Tensor parallelism expands into far more messages; runs are deterministic and the time
# per token barely depends on how many tokens are timed.
TP_DECODE_STEPS = 1
LATENCY_MS = 30
UPLINK_MBIT = 100
DOWNLINK_MBIT = 300
WORKLOAD = {"model": "70b", "prompt_length": PROMPT, "decode_steps": DECODE_STEPS}


def wan(latency_ms=LATENCY_MS, uplink_mbit=UPLINK_MBIT):
    return Link("sweep", latency_ms / 1000, uplink_mbit * MBIT, DOWNLINK_MBIT * MBIT)


def cluster(count, link=None, **overrides):
    """``count`` small devices, optionally with changed device-class fields."""
    devices = make_devices(("mini",) * count, link or wan())
    if overrides:
        changed = replace(DEVICE_CLASSES["mini"], **overrides)
        devices = tuple(Device(changed, d.link, d.site) for d in devices)
    return devices


def point(series, point_id, x, devices, mode="pipeline", workload=None, **extra):
    return {
        "series": series,
        "point_id": point_id,
        "x": x,
        "mode": mode,
        "devices": devices,
        "workload": workload or WORKLOAD,
        "seeds": (0,),
        "stochastic": False,
        **extra,
    }


def single(series="single_spill", point_id="single", x=None, devices=None, workload=None):
    """One small device keeping what fits and streaming the rest (baseline B1)."""
    return point(series, point_id, x or {}, devices or cluster(1), "spill", workload)


def desktop(**overrides):
    devices = make_devices(("gpu_desktop",), wan())
    if overrides:
        changed = replace(DEVICE_CLASSES["gpu_desktop"], **overrides)
        devices = tuple(Device(changed, d.link, d.site) for d in devices)
    return devices


def single_gpu(point_id="gpu", x=None, workload=None):
    return point("single_gpu", point_id, x or {}, desktop(), "spill", workload)


def desktop_baselines(tag="", x=None, workload=None, devices=None):
    """The three ways one desktop can run a model larger than its GPU memory."""
    devices = devices or desktop()
    return [
        point("single_gpu", f"gpu{tag}", x or {}, devices, "spill", workload),
        point("single_gpu_cpu", f"gpu-cpu{tag}", x or {}, devices, "cpu_offload", workload),
        point("single_gpu_hybrid", f"hybrid{tag}", x or {}, devices, "cpu_hybrid", workload),
    ]


DESKTOP = ["single_gpu", "single_gpu_cpu", "single_gpu_hybrid"]


# -------------------------------------------------------------------------------------
# Descriptions shown in the workbench
# -------------------------------------------------------------------------------------

THRESHOLDS = [
    {
        "id": "interactive",
        "label": "Interactive",
        "limits": [{"metric": "ttft_s", "max": 10}, {"metric": "tpot_s", "max": 0.2}],
    },
    {
        "id": "tolerable",
        "label": "Tolerable",
        "limits": [{"metric": "ttft_s", "max": 30}, {"metric": "tpot_s", "max": 1.0}],
    },
]

METRICS = [
    {
        "key": "ttft_s",
        "label": "Time to first token",
        "unit": "s",
        "better": "lower",
        "definition": "From request arrival until the first token is back at the first device.",
    },
    {
        "key": "tpot_s",
        "label": "Time per output token",
        "unit": "s",
        "better": "lower",
        "definition": "Mean interval between tokens after the first one, including the return "
        "of each token to the first device.",
    },
    {
        "key": "decode_tokens_per_s",
        "label": "Decode speed",
        "unit": "token/s",
        "better": "higher",
        "definition": "1 / time per output token, for a single request.",
    },
    {
        "key": "longest_gap_s",
        "label": "Longest wait between tokens",
        "unit": "s",
        "better": "lower",
        "definition": "Largest interval between two consecutive tokens of the request.",
    },
]

BREAKDOWN = [
    ("memory_read_s", "Memory read", "Some device is in an operator limited by memory bandwidth."),
    ("arithmetic_s", "Arithmetic", "Some device is in an operator limited by its compute rate."),
    ("operator_launch_s", "Operator start-up", "Fixed 5 microsecond overhead per operator."),
    ("weight_loading_s", "Weight streaming", "Reading weights that do not fit in the device."),
    ("network_transfer_s", "Network transfer", "Bytes moving while no device is computing."),
    ("network_latency_s", "Network delay", "Only waiting for data to cross the distance."),
    ("other_s", "Other", "Nothing in the simulation is active."),
]

# key: (short label, role, baseline id, definition)
SERIES = {
    "pipeline_2": (
        "2 small devices, pipeline",
        "candidate",
        None,
        "Layers split in order over 2 devices; each token visits both.",
    ),
    "pipeline_4": (
        "4 small devices, pipeline",
        "candidate",
        None,
        "Layers split in order over 4 devices; each token visits all of them.",
    ),
    "pipeline_8": (
        "8 small devices, pipeline",
        "candidate",
        None,
        "Layers split in order over 8 devices; each token visits all of them.",
    ),
    "tp_2": (
        "2 small, tensor parallel",
        "candidate",
        None,
        "Both devices compute part of every layer and exchange results.",
    ),
    "tp_4": (
        "4 small, tensor parallel",
        "candidate",
        None,
        "All 4 devices compute part of every layer and exchange results.",
    ),
    "mixed": (
        "Desktop + 2 small + laptop",
        "candidate",
        None,
        "One desktop GPU, two small devices and one weaker laptop in a pipeline.",
    ),
    "gpu_2": (
        "2 desktops, pipeline",
        "candidate",
        None,
        "Two desktop GPUs in different places, 40 layers each, all in GPU memory.",
    ),
    "gpu_4": (
        "4 desktops, pipeline",
        "candidate",
        None,
        "Four desktop GPUs in different places, 20 layers each, all in GPU memory.",
    ),
    "gpu_small": (
        "1 desktop + 1 small, pipeline",
        "candidate",
        None,
        "The desktop holds as many layers as fit in its GPU memory (45 of 80); one small "
        "device in another place holds the other 35.",
    ),
    "lan_gpu_2": (
        "2 desktops on one LAN",
        "control",
        "B2",
        "The 2 desktop pipeline on one gigabit local network.",
    ),
    "lan_gpu_4": (
        "4 desktops on one LAN",
        "control",
        "B2",
        "The 4 desktop pipeline on one gigabit local network.",
    ),
    "lan_gpu_small": (
        "Desktop + small, one LAN",
        "control",
        "B2",
        "The desktop and small device pipeline on one gigabit local network.",
    ),
    "lan_2": (
        "2 small on one LAN",
        "control",
        "B2",
        "The 2 device pipeline on one gigabit local network.",
    ),
    "lan_4": (
        "4 small on one LAN",
        "control",
        "B2",
        "The 4 device pipeline on one gigabit local network.",
    ),
    "lan_8": (
        "8 small on one LAN",
        "control",
        "B2",
        "The 8 device pipeline on one gigabit local network.",
    ),
    "lan_tp_2": (
        "2 small, tensor par., LAN",
        "control",
        "B2",
        "Tensor parallelism over 2 devices on one gigabit local network.",
    ),
    "lan_tp_4": (
        "4 small, tensor par., LAN",
        "control",
        "B2",
        "Tensor parallelism over 4 devices on one gigabit local network.",
    ),
    "single_spill": (
        "1 small device, SSD overflow",
        "baseline",
        "B1",
        "One small device re-reads from SSD the weights that do not fit.",
    ),
    "single_gpu": (
        "1 desktop, streams to GPU",
        "baseline",
        "B1-stream",
        "One desktop copies the weights that do not fit from host memory to "
        "the GPU every time they are used.",
    ),
    "single_gpu_cpu": (
        "1 desktop, CPU runs overflow",
        "baseline",
        "B1-cpu",
        "One desktop keeps the layers that do not fit in host memory and computes them on the CPU.",
    ),
    "single_gpu_hybrid": (
        "1 desktop, GPU prompt + CPU",
        "baseline",
        "B1-hybrid",
        "Like CPU overflow, but the prompt is processed on the GPU by streaming the weights.",
    ),
    "small_model": (
        "1 small device, 8B model",
        "reference",
        "B3",
        "A smaller model that fits in one device; answer quality differs.",
    ),
}

VARIABLES = {
    "one_way_latency_ms": (
        "One-way delay between devices",
        "ms",
        "Propagation delay applied to every transfer between two devices.",
    ),
    "memory_GBps": (
        "Memory bandwidth of each small device",
        "GB/s",
        "Rate at which a device reads weights and KV cache.",
    ),
    "uplink_Mbit": ("Uplink of each device", "Mbit/s", "Sending rate of each device's link."),
    "prompt_tokens": ("Prompt length", "token", "Number of input tokens of the request."),
    "layer_split": (
        "How layers are divided",
        "",
        "even: 20 each. by_speed: in proportion to memory bandwidth, within each device's "
        "memory. fill_fastest: fastest devices first. two_fastest: only the desktop and one "
        "small device.",
    ),
    "usable_memory_GB": (
        "Memory available on the single device",
        "GB",
        "Memory that can hold weights, KV cache and activations.",
    ),
    "ssd_GBps": ("SSD read speed", "GB/s", "Sequential read rate used to stream weights."),
    "cpu_TFLOPs": (
        "CPU speed of the desktop",
        "TFLOP/s",
        "Effective rate of the matrix products run on the CPU.",
    ),
}

# Stated wherever a result is shown: every conclusion is about a group that is already set up.
WARM_START = (
    "Each device already stores its share of the weights; the time to download them is not "
    "part of the time to first token."
)

ASSUMPTIONS = [
    WARM_START,
    "Hardware is synthetic. Small device: 100 GB/s unified memory, 5 TFLOP/s effective "
    "compute, 24 GB usable memory, 3 GB/s SSD. Desktop: 24 GB GPU memory at 400 GB/s, "
    "30 TFLOP/s, 56 GB host memory at 50 GB/s, 1 TFLOP/s CPU, 20 GB/s PCIe.",
    "70B-class model: 80 layers, 38.5 GB of weights (4.5 bits per element), 16-bit "
    "activations and KV cache.",
    "The reference prompt is 256 tokens. At 512 tokens the four small devices need more than "
    "10 s for the first token on compute alone, so the interactive verdict depends on this "
    "choice.",
    "The network is a fluid end-to-end model: a fixed one-way delay per hop plus bytes "
    "divided by access-link bandwidth.",
]

LIMITATIONS = [
    "No packet loss, TCP behaviour, jitter in delay, device failure or software overhead of a "
    "real serving stack.",
    "No batching, speculative decoding or other serving optimisation.",
    "The output vocabulary layer, sampling and de-quantization cost nothing; memory reading "
    "and arithmetic of an operator are assumed to overlap perfectly.",
    "A single device that streams weights does not prefetch them while computing. With "
    "perfect prefetch it would be at most about 7% (SSD) or 12% (desktop GPU) faster per "
    "token, which changes none of the usability verdicts shown here.",
    "Says nothing about real hardware until device rates are measured.",
]

CHART = {"y": None, "where": {}, "series": None, "x_scale": "linear", "y_scale": "linear"}


def line(cid, title, reading, metric, x, series=None, **extra):
    return {
        **CHART,
        "id": cid,
        "title": title,
        "reading": reading,
        "kind": "line",
        "metric": metric,
        "x": x,
        "series": series,
        **extra,
    }


def bars(cid, title, x, series):
    return {
        **CHART,
        "id": cid,
        "title": title,
        "reading": "Each bar adds up to the time per token of that scenario.",
        "kind": "breakdown",
        "x": x,
        "series": series,
    }


def fact(label, value, unit=""):
    return {"label": label, "value": value, "unit": unit}


FIXED = {
    "model": fact("Model", "70B-class, 38.5 GB weights"),
    "prompt": fact("Prompt length", PROMPT, "token"),
    "decode": fact("Output tokens timed", DECODE_STEPS, "token"),
    "tp_decode": fact("Output tokens timed", TP_DECODE_STEPS, "token"),
    "requests": fact("Requests at a time", 1),
    "memory": fact("Small device memory bandwidth", 100, "GB/s"),
    "latency": fact("One-way delay", LATENCY_MS, "ms"),
    "uplink": fact("Uplink / downlink", f"{UPLINK_MBIT} / {DOWNLINK_MBIT}", "Mbit/s"),
}

TOKEN_LIMITS = "Lower is better. Interactive needs at most 0.2 s, tolerable at most 1 s."
FIRST_LIMITS = "Lower is better. Interactive needs at most 10 s, tolerable at most 30 s."


def describe(title, question, question_ids, points, charts, fixed, *, limitations=()):
    used = [key for key in SERIES if any(p["series"] == key for p in points)]
    variables = list(dict.fromkeys(k for p in points for k in p["x"]))
    meta = {
        "title": title,
        "question": question,
        "question_ids": question_ids,
        "synthetic_hardware": True,
        "synthetic_note": "All device and network figures are assumed, not measured.",
        "sample_unit": "independent runs, one request each",
        "variables": [
            dict(zip(("key", "label", "unit", "definition"), (k, *VARIABLES[k]), strict=True))
            for k in variables
        ],
        "metrics": METRICS,
        "series": [
            dict(
                zip(
                    ("key", "label", "role", "baseline_id", "definition"),
                    (k, *SERIES[k]),
                    strict=True,
                )
            )
            for k in used
        ],
        "thresholds": THRESHOLDS,
        "threshold_statistic": "p95",
        "fixed": [FIXED[name] for name in fixed],
        "assumptions": ASSUMPTIONS,
        "limitations": [*LIMITATIONS, *limitations],
        "breakdown_components": [
            {"key": k, "label": label, "definition": d} for k, label, d in BREAKDOWN
        ],
        "breakdown_of": "mean",
        "charts": charts,
    }
    return meta, points


# -------------------------------------------------------------------------------------
# Q1: when is it usable?
# -------------------------------------------------------------------------------------


def q1_latency():
    points = []
    for count in (2, 4, 8):
        points += [
            point(
                f"pipeline_{count}",
                f"s{count}-delay{ms}ms",
                {"one_way_latency_ms": ms},
                cluster(count, wan(ms)),
                # One run keeps the engine's per-step invariant checks switched on.
                check_invariants=(count, ms) == (4, 30),
            )
            for ms in (0.2, 5, 30, 60, 100, 200)
        ]
        points.append(
            point(f"lan_{count}", f"s{count}-lan", {}, cluster(count, NETWORK_TIERS["lan"]))
        )
    points += [single(), *desktop_baselines()]
    four = ["pipeline_4", "lan_4", "single_spill", *DESKTOP]
    counts = ["pipeline_2", "pipeline_4", "pipeline_8"]
    x = "one_way_latency_ms"
    return describe(
        "Distance and number of devices",
        "How do the delay between devices and the number of devices change the waiting time "
        "and the speed, compared with working on one machine?",
        ["Q1", "Q2", "Q3"],
        points,
        [
            line(
                "token-time",
                "Time per token: four devices against one machine",
                TOKEN_LIMITS,
                "tpot_s",
                x,
                four,
                y_scale="log",
            ),
            line(
                "first-token",
                "Time to first token: four devices against one machine",
                FIRST_LIMITS,
                "ttft_s",
                x,
                four,
            ),
            line(
                "token-time-by-count",
                "Time per token by number of devices",
                TOKEN_LIMITS,
                "tpot_s",
                x,
                counts,
            ),
            line(
                "first-token-by-count",
                "Time to first token by number of devices",
                FIRST_LIMITS,
                "ttft_s",
                x,
                counts,
            ),
            bars(
                "token-breakdown",
                "Where each token spends its time, four devices",
                x,
                ["pipeline_4"],
            ),
        ],
        ["model", "prompt", "decode", "requests", "memory", "uplink"],
    )


def q1_memory_bandwidth():
    points = []
    for rate in (60, 100, 200, 400):
        x = {"memory_GBps": rate}
        points.append(point("pipeline_4", f"m{rate}", x, cluster(4, memory_Bps=rate * 1e9)))
        points.append(
            single(point_id=f"single-m{rate}", x=x, devices=cluster(1, memory_Bps=rate * 1e9))
        )
    return describe(
        "Memory speed of each device",
        "How fast must each device read memory before the answer arrives at a usable speed?",
        ["Q1", "Q3"],
        points,
        [
            line(
                "token-time",
                "Time per token against device memory bandwidth",
                TOKEN_LIMITS,
                "tpot_s",
                "memory_GBps",
                y_scale="log",
            ),
            bars(
                "token-breakdown",
                "Where the time goes as memory gets faster",
                "memory_GBps",
                ["pipeline_4"],
            ),
        ],
        ["model", "prompt", "decode", "requests", "latency", "uplink"],
    )


def q1_uplink():
    points = [
        point("pipeline_4", f"up{rate}", {"uplink_Mbit": rate}, cluster(4, wan(uplink_mbit=rate)))
        for rate in (10, 50, 100, 1000)
    ]
    points += [single(), *desktop_baselines()]
    return describe(
        "Uplink bandwidth",
        "How much uplink bandwidth does each device need?",
        ["Q1", "Q3"],
        points,
        [
            line(
                "first-token",
                "Time to first token against uplink bandwidth",
                FIRST_LIMITS,
                "ttft_s",
                "uplink_Mbit",
                x_scale="log",
            ),
            line(
                "token-time",
                "Time per token against uplink bandwidth",
                TOKEN_LIMITS,
                "tpot_s",
                "uplink_Mbit",
                x_scale="log",
                y_scale="log",
            ),
        ],
        ["model", "prompt", "decode", "requests", "memory", "latency"],
    )


def q1_prompt():
    points = []
    for length in (64, 256, 512, 1024):
        workload = {**WORKLOAD, "prompt_length": length}
        x = {"prompt_tokens": length}
        points += [
            point("pipeline_4", f"p{length}", x, cluster(4), workload=workload),
            point(
                "lan_4",
                f"lan-p{length}",
                x,
                cluster(4, NETWORK_TIERS["lan"]),
                workload=workload,
            ),
            single(point_id=f"single-p{length}", x=x, workload=workload),
            *desktop_baselines(f"-p{length}", x, workload),
        ]
    return describe(
        "Prompt length",
        "How long a prompt can the devices take before the first token is too slow?",
        ["Q1"],
        points,
        [
            line(
                "first-token",
                "Time to first token against prompt length",
                FIRST_LIMITS,
                "ttft_s",
                "prompt_tokens",
                x_scale="log",
                y_scale="log",
            ),
        ],
        ["model", "decode", "requests", "memory", "latency", "uplink"],
    )


def mixed_splits():
    """Four ways to divide 80 layers over a desktop GPU, two small devices and a laptop."""
    devices = make_devices(("gpu_desktop", "mini", "mini", "laptop"), wan())
    per_layer = layer_weight_bytes("70b")
    room = [
        (d.device_class.usable_memory_bytes - SPILL_RESERVE_BYTES) // per_layer for d in devices
    ]
    layers = MODELS["70b"]["layers"]
    speed = [d.device_class.memory_Bps for d in devices]
    fastest_first = sorted(range(len(devices)), key=lambda i: -speed[i])
    # In proportion to memory bandwidth; what a device cannot hold moves to the others.
    by_speed, open_devices, remaining = [0] * len(devices), list(range(len(devices))), layers
    while True:
        total = sum(speed[i] for i in open_devices)
        full = [i for i in open_devices if remaining * speed[i] / total > room[i]]
        if not full:
            break
        for i in full:
            by_speed[i] = room[i]
            remaining -= room[i]
            open_devices.remove(i)
    for i in open_devices:
        by_speed[i] = int(remaining * speed[i] / total)
    for i in sorted(open_devices, key=lambda i: -speed[i])[: layers - sum(by_speed)]:
        by_speed[i] += 1
    fill, left = [1] * len(devices), layers - len(devices)
    for i in fastest_first:
        take = min(left, room[i] - 1)
        fill[i] += take
        left -= take
    two = (min(room[0], layers - 1), layers - min(room[0], layers - 1))
    splits = {
        "even": (devices, (20, 20, 20, 20)),
        "by_speed": (devices, tuple(by_speed)),
        "fill_fastest": (devices, tuple(fill)),
        "two_fastest": (devices[:2], two),
    }
    for name, (_, split) in splits.items():
        if sum(split) != layers or any(n > room[i] or n < 1 for i, n in enumerate(split)):
            raise ValueError(f"layer split {name} does not fit its devices: {split}")
    return splits


def q1_mixed():
    points = [
        point("mixed", name, {"layer_split": name}, devices, layers=split)
        for name, (devices, split) in mixed_splits().items()
    ]
    points += [
        point("pipeline_4", "four-small", {}, cluster(4)),
        single(),
        *desktop_baselines(),
    ]
    return describe(
        "Unequal devices",
        "When the devices differ, how should the layers be divided?",
        ["Q1"],
        points,
        [
            line(
                "token-time",
                "Time per token by layer split",
                TOKEN_LIMITS,
                "tpot_s",
                "layer_split",
                x_scale="category",
            ),
            line(
                "first-token",
                "Time to first token by layer split",
                FIRST_LIMITS,
                "ttft_s",
                "layer_split",
                x_scale="category",
            ),
            bars(
                "token-breakdown",
                "Where each token spends its time with unequal devices",
                "layer_split",
                ["mixed"],
            ),
        ],
        ["model", "prompt", "decode", "requests", "latency", "uplink"],
    )


def desktop_group(kind, link):
    """Devices and layer split (None: equal shares) of one group that contains a desktop."""
    if kind == "gpu_small":
        spec = DEVICE_CLASSES["gpu_desktop"]
        on_desktop = int(
            (spec.usable_memory_bytes - SPILL_RESERVE_BYTES) // layer_weight_bytes("70b")
        )
        return make_devices(("gpu_desktop", "mini"), link), (
            on_desktop,
            MODELS["70b"]["layers"] - on_desktop,
        )
    return make_devices(("gpu_desktop",) * int(kind[-1]), link), None


def q1_desktop_groups():
    points = []
    for kind in ("gpu_2", "gpu_4", "gpu_small"):
        for ms in (0.2, 5, 30, 60, 100, 200):
            devices, layers = desktop_group(kind, wan(ms))
            x = {"one_way_latency_ms": ms}
            points.append(point(kind, f"{kind}-delay{ms}ms", x, devices, layers=layers))
        devices, layers = desktop_group(kind, NETWORK_TIERS["lan"])
        points.append(point(f"lan_{kind}", f"{kind}-lan", {}, devices, layers=layers))
    points += desktop_baselines()
    shown = ["gpu_2", "gpu_4", "gpu_small", *DESKTOP]
    x = "one_way_latency_ms"
    return describe(
        "Groups that include a desktop GPU",
        "If members own desktop GPUs, does working together beat one desktop on its own?",
        ["Q1", "Q2"],
        points,
        [
            line(
                "token-time",
                "Time per token: groups with a desktop against one desktop",
                TOKEN_LIMITS,
                "tpot_s",
                x,
                shown,
                y_scale="log",
            ),
            line(
                "first-token",
                "Time to first token: groups with a desktop against one desktop",
                FIRST_LIMITS,
                "ttft_s",
                x,
                shown,
            ),
            bars(
                "token-breakdown",
                "Where each token spends its time, two desktops",
                x,
                ["gpu_2"],
            ),
        ],
        ["model", "prompt", "decode", "requests", "uplink"],
        limitations=[
            "The desktops of a group compute on their GPUs only, and every member must "
            "already hold its share of the weights.",
        ],
    )


# -------------------------------------------------------------------------------------
# Q2: is it better than one machine?
# -------------------------------------------------------------------------------------


def q2_single_memory():
    points = [
        single(
            point_id=f"mem{size}",
            x={"usable_memory_GB": size},
            devices=cluster(1, usable_memory_bytes=size * GB),
        )
        for size in (16, 24, 32, 48)
    ]
    points += [
        point("pipeline_4", "four-small", {}, cluster(4)),
        *desktop_baselines(),
        single("small_model", "small-8b", workload={**WORKLOAD, "model": "8b"}),
    ]
    return describe(
        "When one device is big enough",
        "Does collaboration still help once a single device can hold the whole model?",
        ["Q2"],
        points,
        [
            line(
                "token-time",
                "Time per token against the memory of a single device",
                TOKEN_LIMITS,
                "tpot_s",
                "usable_memory_GB",
                y_scale="log",
            ),
            line(
                "first-token",
                "Time to first token against the memory of a single device",
                FIRST_LIMITS,
                "ttft_s",
                "usable_memory_GB",
                y_scale="log",
            ),
        ],
        ["model", "prompt", "decode", "requests", "memory", "latency", "uplink"],
        limitations=["The 8B model is a different model; its answer quality is not comparable."],
    )


def q2_single_ssd():
    points = [
        single(point_id=f"ssd{rate}", x={"ssd_GBps": rate}, devices=cluster(1, ssd_Bps=rate * 1e9))
        for rate in (1, 3, 6)
    ]
    points += [point("pipeline_4", "four-small", {}, cluster(4)), *desktop_baselines()]
    return describe(
        "How fast the single device reads its SSD",
        "Does the advantage over one device survive a faster SSD?",
        ["Q2"],
        points,
        [
            line(
                "token-time",
                "Time per token against SSD read speed",
                TOKEN_LIMITS,
                "tpot_s",
                "ssd_GBps",
                y_scale="log",
            ),
        ],
        ["model", "prompt", "decode", "requests", "memory", "latency", "uplink"],
    )


def q2_cpu_offload():
    points = []
    for rate in (0.5, 1, 2):
        x = {"cpu_TFLOPs": rate}
        devices = desktop(cpu_flops=rate * 1e12)
        points += desktop_baselines(f"-cpu{rate}", x, devices=devices)[1:]
    points += [point("pipeline_4", "four-small", {}, cluster(4)), single_gpu()]
    return describe(
        "A desktop that lets its CPU run the overflow",
        "How much does the desktop baseline depend on the speed of its CPU?",
        ["Q2"],
        points,
        [
            line(
                "token-time",
                "Time per token against CPU speed of the single desktop",
                TOKEN_LIMITS,
                "tpot_s",
                "cpu_TFLOPs",
                y_scale="log",
            ),
            line(
                "first-token",
                "Time to first token against CPU speed of the single desktop",
                FIRST_LIMITS,
                "ttft_s",
                "cpu_TFLOPs",
                y_scale="log",
            ),
        ],
        ["model", "prompt", "decode", "requests", "latency", "uplink"],
    )


def q2_break_even():
    points = [
        point("pipeline_4", f"delay{ms}ms", {"one_way_latency_ms": ms}, cluster(4, wan(ms)))
        for ms in (30, 100, 200, 1000, 2000)
    ]
    points += [single(), *desktop_baselines()]
    return describe(
        "How far apart can the devices be?",
        "At what delay do four devices stop beating one machine?",
        ["Q2"],
        points,
        [
            line(
                "token-time",
                "Time per token against delay, with the single-machine levels",
                TOKEN_LIMITS,
                "tpot_s",
                "one_way_latency_ms",
                x_scale="log",
                y_scale="log",
            ),
        ],
        ["model", "prompt", "decode", "requests", "memory", "uplink"],
    )


# -------------------------------------------------------------------------------------
# Q3: what is the bottleneck, and does the way of splitting matter?
# -------------------------------------------------------------------------------------


def q3_tensor_parallel():
    points = []
    workload = {**WORKLOAD, "decode_steps": TP_DECODE_STEPS}
    for count in (2, 4):
        for ms in (0.2, 1, 5, 30, 100):
            x = {"one_way_latency_ms": ms}
            devices = cluster(count, wan(ms))
            points.append(
                point(f"tp_{count}", f"tp{count}-delay{ms}ms", x, devices, "tp", workload)
            )
            points.append(
                point(f"pipeline_{count}", f"pp{count}-delay{ms}ms", x, devices, workload=workload)
            )
        lan = cluster(count, NETWORK_TIERS["lan"])
        points.append(point(f"lan_tp_{count}", f"tp{count}-lan", {}, lan, "tp", workload))
        points.append(point(f"lan_{count}", f"pp{count}-lan", {}, lan, workload=workload))
    return describe(
        "Splitting layers or splitting the work inside each layer",
        "Can devices that are far apart work on the same layer at the same time?",
        ["Q3"],
        points,
        [
            line(
                "token-time",
                "Time per token: two ways of splitting the model",
                TOKEN_LIMITS,
                "tpot_s",
                "one_way_latency_ms",
                x_scale="log",
                y_scale="log",
            ),
            bars(
                "token-breakdown",
                "Where each token spends its time with tensor parallelism",
                "one_way_latency_ms",
                ["tp_4"],
            ),
        ],
        ["model", "prompt", "tp_decode", "requests", "memory", "uplink"],
        limitations=[
            "First-token times with tensor parallelism depend on how messages of different "
            "ring steps happen to share links. They run up to 90% above the closed-form "
            "estimate and are not monotone in delay; do not compare them point by point.",
        ],
    )


STUDIES = {
    "q1-latency": q1_latency,
    "q1-memory-bandwidth": q1_memory_bandwidth,
    "q1-uplink": q1_uplink,
    "q1-prompt": q1_prompt,
    "q1-mixed": q1_mixed,
    "q1-desktop-groups": q1_desktop_groups,
    "q2-single-memory": q2_single_memory,
    "q2-single-ssd": q2_single_ssd,
    "q2-cpu-offload": q2_cpu_offload,
    "q2-break-even": q2_break_even,
    "q3-tensor-parallel": q3_tensor_parallel,
}


ANSWERS = Path(__file__).with_name("answers.json")


def index(available, status):
    """Answers per research question.

    They stay open until written in experiments/answers.json: top-level "answer" and
    "outcome", and under "questions" one object per id with any of "answer", "outcome",
    "confidence", "confidence_note", "assumptions" and "limitations".
    """
    questions = [
        ("Q1", "Usability", "When does collaborative inference reach a usable speed?"),
        ("Q2", "Net benefit", "When is it better than one small device working alone?"),
        ("Q3", "Bottleneck", "Where does the time for each token go?"),
        ("Q4", "Sharing", "How far does total throughput grow with concurrent requests?"),
        ("Q5", "Instability", "How much do network swings and departing devices cost?"),
    ]
    charts = {
        "Q1": [
            ("q1-latency", "token-time"),
            ("q1-latency", "first-token"),
            ("q1-memory-bandwidth", "token-time"),
            ("q1-prompt", "first-token"),
            ("q1-uplink", "first-token"),
            ("q1-mixed", "token-time"),
            ("q1-desktop-groups", "token-time"),
        ],
        "Q2": [
            ("q1-desktop-groups", "token-time"),
            ("q1-desktop-groups", "first-token"),
            ("q2-single-memory", "token-time"),
            ("q2-break-even", "token-time"),
            ("q2-single-ssd", "token-time"),
            ("q2-cpu-offload", "token-time"),
            ("q2-cpu-offload", "first-token"),
        ],
        "Q3": [("q1-latency", "token-breakdown"), ("q3-tensor-parallel", "token-time")],
    }
    result = {
        "schema_version": 1,
        "status": status,
        "question": "Is it worth building collaborative inference of a large model across "
        "small devices in different places?",
        "answer": None,
        "outcome": "open",
        "synthetic_note": "All device and network figures are assumed, not measured. " + WARM_START,
        "questions": [
            {
                "id": qid,
                "label": label,
                "question": text,
                "answer": None,
                "outcome": "open",
                "confidence": "none",
                "confidence_note": "Results have not been reviewed yet."
                if qid in charts
                else "Not run yet.",
                "evidence": [
                    {"study": study, "chart": chart}
                    for study, chart in charts.get(qid, [])
                    if study in available
                ],
                "assumptions": [WARM_START],
                "limitations": [],
            }
            for qid, label, text in questions
        ],
        "glossary": [
            {
                "term": "TTFT",
                "name": "Time to first token",
                "definition": "Waiting time before the answer starts.",
            },
            {
                "term": "TPOT",
                "name": "Time per output token",
                "definition": "Time between tokens once the answer has started.",
            },
            {
                "term": "Pipeline parallelism",
                "name": "Layers split across devices",
                "definition": "Each device holds a block of layers and passes activations on.",
            },
            {
                "term": "Tensor parallelism",
                "name": "Work inside each layer split across devices",
                "definition": "All devices compute part of every layer and exchange results "
                "twice per layer.",
            },
        ],
    }
    if ANSWERS.is_file():
        written = json.loads(ANSWERS.read_text())
        result.update({k: written[k] for k in ("answer", "outcome") if k in written})
        for question in result["questions"]:
            question.update(written.get("questions", {}).get(question["id"], {}))
    return result
