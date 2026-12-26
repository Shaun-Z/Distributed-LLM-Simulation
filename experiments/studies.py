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
# Enough tokens for a steady stretch in which every concurrent request is producing.
LOAD_DECODE_STEPS = 64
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
    ("host_copy_s", "GPU-host copies", "Moving activations and tokens between GPU and host."),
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
        "A pipeline over some or all of a desktop GPU, two small devices and a laptop.",
    ),
    "gpu_2": (
        "2 desktops, pipeline",
        "candidate",
        None,
        "Two desktop GPUs in different places, 40 layers each, all in GPU memory.",
    ),
    "gpu_2_30ms": (
        "2 desktops, 30 ms apart",
        "candidate",
        None,
        "The 2 desktop pipeline with 30 ms one-way delay: all layers in GPU memory.",
    ),
    "gpu_2_100ms": (
        "2 desktops, 100 ms apart",
        "candidate",
        None,
        "The 2 desktop pipeline with 100 ms one-way delay: all layers in GPU memory.",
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
        "The desktop holds 45 of 80 layers, what fits in its GPU memory with 2 GB kept free; "
        "one small device in another place holds the other 35.",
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
    "share_small_match": (
        "4 small share, batch each",
        "candidate",
        None,
        "The 4 device pipeline keeps as many batches in flight as there are devices, each the "
        "size one device would take on its own.",
    ),
    "share_gpu_match": (
        "2 desktops share, batch each",
        "candidate",
        None,
        "The 2 desktop pipeline keeps two batches in flight, each the size one desktop would "
        "take on its own.",
    ),
    "copies_gpu_stream": (
        "2 × 1 desktop, streaming",
        "baseline",
        "B1-copies",
        "Two desktops that each work alone and stream the overflowing weights to the GPU. "
        "With 2 GB kept free a batch of 16 does not fit at 65 output tokens; larger batches keep "
        "more free (up to 3.65 GB) and re-read more weights.",
    ),
    "share_8b_batch": (
        "4 small share 8B, one batch",
        "candidate",
        None,
        "The 8B model is split over 4 devices and serves all requests as one batch.",
    ),
    "share_8b_mixed": (
        "4 small share 8B, several batches at once",
        "candidate",
        None,
        "The split 8B model with several batches in flight.",
    ),
    "share_8b_check": (
        "8B shared, by operator",
        "control",
        None,
        "Check of one shared load simulated operator by operator.",
    ),
    "copies_8b_check": (
        "8B alone, by operator",
        "control",
        None,
        "Check of one lone-device load simulated operator by operator.",
    ),
    "share_small_batch": (
        "4 small share, one batch",
        "candidate",
        None,
        "The 4 device pipeline serves all requests as one batch.",
    ),
    "share_small_sep": (
        "4 small share, separate",
        "candidate",
        None,
        "The 4 device pipeline keeps every request separate and in flight together.",
    ),
    "share_small_mixed": (
        "4 small share, several batches at once",
        "candidate",
        None,
        "The 4 device pipeline keeps several batches in flight together.",
    ),
    "copies_small": (
        "4 × 1 small, no sharing",
        "baseline",
        "B1-copies",
        "Four small devices that each hold the model alone, spill to SSD and serve a quarter "
        "of the requests as one batch.",
    ),
    "share_gpu_batch": (
        "2 desktops share, one batch",
        "candidate",
        None,
        "The 2 desktop pipeline serves all requests as one batch.",
    ),
    "share_gpu_sep": (
        "2 desktops share, separate",
        "candidate",
        None,
        "The 2 desktop pipeline keeps every request separate and in flight together.",
    ),
    "share_gpu_mixed": (
        "2 desktops share, several batches at once",
        "candidate",
        None,
        "The 2 desktop pipeline keeps several batches in flight together.",
    ),
    "copies_gpu": (
        "2 × 1 desktop, no sharing",
        "baseline",
        "B1-copies",
        "Two desktops that each work alone (GPU prompt, CPU for the overflow) and serve half "
        "of the requests as one batch.",
    ),
    "share_8b": (
        "4 small share 8B, batch each",
        "candidate",
        None,
        "The 8B model is split over 4 devices, with 4 batches in flight of the size one device "
        "would take on its own.",
    ),
    "copies_8b": (
        "4 × 1 small, own 8B each",
        "baseline",
        "B3-copies",
        "Each of the 4 devices holds the whole 8B model and serves a quarter of the requests.",
    ),
    "best_share_small": (
        "4 small sharing",
        "candidate",
        None,
        "Best tested load of the shared 4 device pipeline.",
    ),
    "best_copies_small": (
        "4 small, each alone",
        "baseline",
        "B1-copies",
        "Best tested load of four devices working alone.",
    ),
    "best_share_gpu": (
        "2 desktops sharing",
        "candidate",
        None,
        "Best tested load of the shared 2 desktop pipeline.",
    ),
    "best_copies_gpu": (
        "2 desktops, each alone",
        "baseline",
        "B1-copies",
        "Best tested load of two desktops working alone.",
    ),
    "best_one_desktop": (
        "1 desktop alone",
        "baseline",
        "B1",
        "Best tested load of a single desktop working alone.",
    ),
    "best_share_8b": (
        "4 small share one 8B",
        "candidate",
        None,
        "Best tested load of the split 8B model.",
    ),
    "best_copies_8b": (
        "4 × own 8B each",
        "baseline",
        "B3-copies",
        "Best tested load of four devices with their own copy.",
    ),
    "net_small": (
        "4 small, unstable network",
        "candidate",
        None,
        "The 4 device pipeline over the fluctuating network.",
    ),
    "net_gpu": (
        "2 desktops, unstable network",
        "candidate",
        None,
        "The 2 desktop pipeline over the fluctuating network.",
    ),
    "avg_small": (
        "4 small, steady average",
        "control",
        None,
        "The 4 device pipeline on a steady network with the same long-run average.",
    ),
    "avg_gpu": (
        "2 desktops, steady average",
        "control",
        None,
        "The 2 desktop pipeline on a steady network with the same long-run average.",
    ),
    "alone_gpu": (
        "1 desktop on its own",
        "baseline",
        "B1-hybrid",
        "One desktop, GPU prompt and CPU for the overflow. It does not use the network.",
    ),
    "single_spill": (
        "1 small device alone",
        "baseline",
        "B1",
        "One small device on its own. Weights that do not fit in its memory are re-read from SSD "
        "for every token; with enough memory nothing is read from SSD.",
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
        "One desktop keeps the layers that do not fit in GPU memory in host memory and "
        "computes them on the CPU.",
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

LOAD_METRICS = [
    {
        "key": "tokens_per_s",
        "label": "Total speed, answer tokens only, while all requests are answered",
        "unit": "token/s",
        "better": "higher",
        "definition": "Tokens of answers delivered per second to all requests together, "
        "measured only while every request is being answered. The time to read the prompts, "
        "and the start and end, are left out.",
    },
    {
        "key": "ttft_s",
        "label": "Longest wait for a first token",
        "unit": "s",
        "better": "lower",
        "definition": "Wait of the request that receives its first token last.",
    },
    {
        "key": "tpot_s",
        "label": "Time per token of one request",
        "unit": "s",
        "better": "lower",
        "definition": "Mean interval between tokens of the slowest request while every "
        "request is being answered.",
    },
    {
        "key": "run_tokens_per_s",
        "label": "Total speed, answer tokens only, prompt time counted",
        "unit": "token/s",
        "better": "higher",
        "definition": "Tokens of all answers, divided by the time from the arrival of the "
        "requests to the last token. Reading the prompts takes time but its tokens are not "
        "counted. Start and end, when some devices are idle, count too, which is slightly "
        "unfavourable to sharing.",
    },
    {
        "key": "longest_gap_s",
        "label": "Longest wait between tokens",
        "unit": "s",
        "better": "lower",
        "definition": "Largest interval between two consecutive tokens of any request.",
    },
]

LOAD_ASSUMPTIONS = [
    "All requests arrive at the same instant, each with a 256-token prompt, and each "
    "receives 65 tokens (256 where stated). No further requests arrive. Devices serve work "
    "first come, first served.",
    '"One batch" computes all requests in lockstep, including all prompts together, so '
    'everyone waits for the whole batch. "Separate requests" processes prompts one after '
    "another and reads the weights once per request and token.",
    "Devices that do not share split the requests equally. Their figures are derived: one "
    "device is simulated with its share and its speed is multiplied by the number of devices.",
]

LOAD_LIMITATIONS = [
    "No stream of new arrivals and no dynamic batching; the KV cache is kept until the end.",
    "Only the listed numbers of requests are tested; the best load within the limits may lie "
    "between them.",
    "Time per token is measured once every request has its first token. While other prompts "
    "are being processed, earlier requests stall; the longest wait between tokens shows it.",
    "A device working alone was only given one batch at a time; several batches in flight on "
    "a lone device were not tested.",
]

NET_METRIC_INFO = [
    {
        "key": f"within_{level['id']}",
        "label": f"Share of requests within {level['label'].lower()} limits",
        "unit": "share",
        "better": "higher",
        "definition": "Requests that finished and met both limits of this level, out of all "
        "planned runs.",
    }
    for level in THRESHOLDS
] + [
    {
        **metric,
        "definition": f"{metric['definition']} Over random runs, mean, minimum and maximum cover "
        "finished runs only; median and p95 rank unfinished runs as the slowest.",
    }
    for metric in METRICS
    if metric["key"] != "decode_tokens_per_s"
]

BEST_READING = "Higher is better. None means no tested load is within both limits."

VARIABLES = {
    "output_tokens": ("Output tokens per request", "token", "Length of each answer."),
    "measure": (
        "Time the speed is measured over",
        "",
        "Both speeds count the tokens of the answers only, never those of the prompts. "
        "with prompts: the time runs from the arrival of the requests to the last token, so "
        "reading the prompts is included. prompts excluded: only the time while every "
        "request is being answered.",
    ),
    "outage_s": ("Mean length of a disconnection", "s", "Includes the time to reconnect."),
    "between_s": (
        "Mean time between disconnections of one device",
        "s",
        "Time connected from the end of one to the start of the next.",
    ),
    "condition": ("What changes over time", "", "One kind of fluctuation at a time."),
    "concurrent_requests": (
        "Requests in progress at once",
        "",
        "Number of requests that arrive together.",
    ),
    "batch_size": ("Requests per batch", "", "Requests computed in lockstep."),
    "limit_level": ("Limits that each request must meet", "", "See the usability limits."),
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
        "equally: 20 layers each. by speed: in proportion to memory bandwidth, within each "
        "device's memory. fill the fastest: one layer each, then the fastest devices are "
        "filled. two devices only: the other two are left out (desktop and one small device "
        "remain), so the gain also comes from fewer network hops.",
    ),
    "host_memory_GBps": (
        "Main-memory bandwidth of the single desktop",
        "GB/s",
        "Rate at which its processor reads the layers that do not fit on the graphics card.",
    ),
    "pcie_GBps": (
        "PCIe speed of each desktop",
        "GB/s",
        "Rate of copies between main memory and the graphics card. A desktop on its own that "
        "streams re-reads the layers that do not fit on the card over it.",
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
    "The reference prompt is 256 tokens. The time to first token grows with the prompt: at "
    "1024 tokens four small devices 30 ms apart exceed the tolerable limit of 30 s.",
    "A device that cannot hold the whole model keeps 2 GB of its memory free of weights (KV "
    "cache, activations, weights being streamed in). This also sets the 45 / 35 layer split "
    "of the desktop with a small device.",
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
    "A smaller memory reserve than 2 GB would make lone devices that stream or offload, and "
    "the desktop with a small device, up to about 9% faster per token; no usability verdict "
    "would change.",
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
    "decode": fact("Intervals between output tokens timed", DECODE_STEPS),
    "tp_decode": fact("Intervals between output tokens timed", TP_DECODE_STEPS),
    "requests": fact("Requests at a time", 1),
    "load_decode": fact("Output tokens per request", "65, or 256 where stated", "token"),
    "small_model": fact("Model", "8B-class, 4.5 bits per element"),
    "memory": fact("Small device memory bandwidth", 100, "GB/s"),
    "latency": fact("One-way delay", LATENCY_MS, "ms"),
    "uplink": fact("Uplink / downlink", f"{UPLINK_MBIT} / {DOWNLINK_MBIT}", "Mbit/s"),
    "downlink": fact("Downlink of each device", DOWNLINK_MBIT, "Mbit/s"),
    "model_and_small": fact("Model", "70B-class, 38.5 GB weights (the 8B reference aside)"),
}

# The page adds the limits themselves, which the reader can change.
TOKEN_LIMITS = "Lower is better."
FIRST_LIMITS = "Lower is better."


# Series that stand for the same devices as a series of another study share its color.
SAME_DEVICES = {
    **{f"lan_{n}": f"pipeline_{n}" for n in (2, 4, 8)},
    **{f"lan_{kind}": kind for kind in ("gpu_2", "gpu_4", "gpu_small", "tp_2", "tp_4")},
    "single_gpu": "single_gpu_hybrid",
    "single_gpu_cpu": "single_gpu_hybrid",
    "gpu_2_30ms": "gpu_2",
    "gpu_2_100ms": "gpu_2",
    "avg_small": "pipeline_4",
    "avg_gpu": "gpu_2",
    "best_one_desktop": "single_gpu_hybrid",
    **dict.fromkeys(
        ("share_small_match", "share_small_mixed", "share_8b", "share_8b_mixed", "best_share_8b"),
        "pipeline_4",
    ),
    **dict.fromkeys(("share_gpu_match", "share_gpu_mixed"), "gpu_2"),
    **dict.fromkeys(("copies_8b", "best_copies_small", "best_copies_8b"), "copies_small"),
    "best_copies_gpu": "copies_gpu",
    "best_share_small": "pipeline_4",
    "net_small": "pipeline_4",
    "best_share_gpu": "gpu_2",
    "net_gpu": "gpu_2",
    "alone_gpu": "single_gpu_hybrid",
}


# A series whose headline comparison is not the study's primary baseline: two shared desktops
# are held against two desktops working alone.
COMPARE_WITH = {"best_share_gpu": "best_copies_gpu"}


DASHED = set()  # series drawn dashed, to differ from another one of the same color


def series_entry(key):
    entry = dict(
        zip(("key", "label", "role", "baseline_id", "definition"), (key, *SERIES[key]), strict=True)
    )
    if key in SAME_DEVICES:
        entry["like"] = SAME_DEVICES[key]
    if key in COMPARE_WITH:
        entry["compare_with"] = COMPARE_WITH[key]
    if key in DASHED:
        entry["dashed"] = True
    return entry


def variable_entry(key):
    return dict(zip(("key", "label", "unit", "definition"), (key, *VARIABLES[key]), strict=True))


def describe(
    title,
    question,
    question_ids,
    points,
    charts,
    fixed,
    *,
    limitations=(),
    assumptions=(),
    metrics=None,
    sample_unit="one deterministic run per point (seed 0, fixed link speeds)",
):
    used = [key for key in SERIES if any(p["series"] == key for p in points)]
    variables = list(dict.fromkeys(k for p in points for k in p["x"]))
    meta = {
        "title": title,
        "question": question,
        "question_ids": question_ids,
        "synthetic_hardware": True,
        "synthetic_note": "All device and network figures are assumed, not measured.",
        "sample_unit": sample_unit,
        "variables": [variable_entry(k) for k in variables],
        "metrics": metrics or METRICS,
        "series": [series_entry(k) for k in used],
        "thresholds": THRESHOLDS,
        "threshold_statistic": "p95",
        "fixed": [FIXED[name] for name in fixed],
        "assumptions": [*ASSUMPTIONS, *assumptions],
        "limitations": [*LIMITATIONS, *limitations],
        "breakdown_components": [
            {"key": k, "label": label, "definition": d} for k, label, d in BREAKDOWN
        ],
        "breakdown_of": "mean",
        "charts": charts,
    }
    # In rising order of precedence: the last one present wins.
    for key in ("single_spill", "single_gpu_hybrid", "alone_gpu"):
        if key in used:
            meta["primary_baseline"] = key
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
            # 300 and 400 ms are beyond any usual distance; they bracket the delay at which
            # two devices leave the tolerable limit.
            for ms in (0.2, 5, 30, 60, 100, 200, 300, 400)
        ]
        points.append(
            point(f"lan_{count}", f"s{count}-lan", {}, cluster(count, NETWORK_TIERS["lan"]))
        )
    points += [single(), *desktop_baselines()]
    four = ["pipeline_4", "lan_4", "single_spill", *DESKTOP]
    counts = ["pipeline_2", "pipeline_4", "pipeline_8"]
    with_lan = [f"{lan}{count}" for count in (2, 4, 8) for lan in ("pipeline_", "lan_")]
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
            line(
                "token-time-lan",
                "Time per token: small devices across regions and on one local network",
                TOKEN_LIMITS,
                "tpot_s",
                x,
                with_lan,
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
        ["model", "prompt", "decode", "requests", "memory", "latency", "downlink"],
        limitations=[
            "The downlink stays at 300 Mbit/s, so an uplink faster than that changes nothing."
        ],
    )


def q1_prompt():
    points = []
    for length in (64, 256, 512, 1024):
        workload = {**WORKLOAD, "prompt_length": length}
        x = {"prompt_tokens": length}
        points += [
            point("pipeline_2", f"two-p{length}", x, cluster(2), workload=workload),
            point("pipeline_4", f"p{length}", x, cluster(4), workload=workload),
            point(
                "lan_4",
                f"lan-p{length}",
                x,
                cluster(4, NETWORK_TIERS["lan"]),
                workload=workload,
            ),
            point(
                "gpu_2",
                f"gpu2-p{length}",
                x,
                desktop_group("gpu_2", wan())[0],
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
    words = {
        "even": "equally",
        "by_speed": "by speed",
        "fill_fastest": "fill the fastest",
        "two_fastest": "two devices only",
    }
    points = [
        point("mixed", name, {"layer_split": words[name]}, devices, layers=split)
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
                "Time per token by how layers are divided (one option uses only two devices)",
                "Lower is better. The horizontal lines do not depend on the split: 4 small "
                "devices as a pipeline (0.51 s), and one desktop streaming to its card (0.93 s) "
                "or using its processor (0.40 s, two lines that coincide). One small device "
                "alone is not drawn: it takes 5.9 s per token.",
                "tpot_s",
                "layer_split",
                ["pipeline_4", "mixed", *DESKTOP],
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
        assumptions=[
            "Laptop: 12 GB usable memory at 60 GB/s, 2 TFLOP/s effective compute, 2 GB/s SSD."
        ],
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
    shown = ["gpu_2", "gpu_4", "gpu_small", "lan_gpu_2", *DESKTOP]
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
            line(
                "token-time-lan",
                "Time per token: groups with a desktop across regions and on one local network",
                TOKEN_LIMITS,
                "tpot_s",
                x,
                [
                    f"{lan}{kind}"
                    for kind in ("gpu_2", "gpu_4", "gpu_small")
                    for lan in ("", "lan_")
                ],
                y_scale="log",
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
        ["model_and_small", "prompt", "decode", "requests", "memory", "latency", "uplink"],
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


def q2_host_memory():
    points = []
    for rate in (50, 80, 100, 150):
        x = {"host_memory_GBps": rate}
        devices = desktop(host_memory_Bps=rate * 1e9)
        points += desktop_baselines(f"-ram{rate}", x, devices=devices)[2:]
    # Both desktops keep every layer in GPU memory, so their main memory plays no part.
    for ms in (30, 100):
        devices, _ = desktop_group("gpu_2", wan(ms))
        points.append(point(f"gpu_2_{ms}ms", f"two-desktops-{ms}ms", {}, devices))
    shown = ["gpu_2_30ms", "gpu_2_100ms", "single_gpu_hybrid"]
    x = "host_memory_GBps"
    return describe(
        "Faster main memory in the single desktop",
        "Do two desktops working together stay ahead if one desktop reads its main memory "
        "faster than assumed?",
        ["Q2"],
        points,
        [
            line(
                "token-time",
                "Would faster main memory let one desktop catch up with two? Time per token",
                TOKEN_LIMITS,
                "tpot_s",
                x,
                shown,
            ),
            line(
                "first-token",
                "Would faster main memory let one desktop catch up with two? First token",
                FIRST_LIMITS
                + " The single desktop reads the prompt on its graphics card and sends the "
                "other layers' weights over PCIe at 20 GB/s, so main memory changes nothing.",
                "ttft_s",
                x,
                shown,
            ),
        ],
        ["model", "prompt", "decode", "requests", "uplink"],
        limitations=[
            "Copies over PCIe are not charged against main-memory bandwidth.",
        ],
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
# Q4: how far does total speed grow with several requests?
# -------------------------------------------------------------------------------------

LOAD_WORKLOAD = {**WORKLOAD, "decode_steps": LOAD_DECODE_STEPS}
# A longer answer (256 tokens), for the one question of how answer length matters.
LONG_WORKLOAD = {**WORKLOAD, "decode_steps": 255}
SMALL_WORKLOAD = {**LOAD_WORKLOAD, "model": "8b"}
# (sequences per batch, batches in flight) combinations scanned beyond the two pure cases.
MIXED_LOADS = [(b, g) for b in (2, 4, 8, 16) for g in (2, 4, 8, 16) if b * g <= 32]
# Loads that the theorist's search names as optimal and the grid above would miss.
THEORY_LOADS = {
    "small": [(1, 9), (1, 10)],
    "gpu": [(3, 3), (3, 4), (9, 4), (11, 3)],
    "8b": [(3, 12), (7, 16)],
}
# The same search for 256 output tokens: (sequences per batch, batches in flight).
LONG_LOADS = {
    "small": [(1, 10), (2, 3), (2, 4)],
    "gpu": [(3, 3), (3, 4), (4, 2), (9, 4), (10, 3), (11, 3)],
}
# Larger batches of a lone streaming desktop, around the best one for each answer length:
# (batch, bytes kept free; None for the usual 2 GB). A batch that does not fit next to the
# weights with 2 GB free keeps more free and re-reads more. The theorist's search names
# 15 and 24 at 65 tokens and 10 and 18 at 256; the neighbours bracket them in simulation.
LONE_STREAM = [(15, None), (22, 2_740_000_000), (24, 2_960_000_000), (26, 3_190_000_000)]
LONG_LONE_STREAM = [(10, None), (16, 2_980_000_000), (18, 3_290_000_000), (20, 3_650_000_000)]
# The same for the CPU way.
LONE_CPU, LONG_LONE_CPU = [15], [11, 12, 13]


def loaded(
    series,
    point_id,
    x,
    devices,
    batch,
    requests=1,
    *,
    mode="pipeline",
    workload=LOAD_WORKLOAD,
    fused=True,
    copies=1,
    reserve_bytes=None,
):
    """A point with several sequences in progress: ``requests`` batches of ``batch``."""
    x = {**x, "output_tokens": workload["decode_steps"] + 1}
    load = {"batch": batch, "requests": requests, "fused": fused, "copies": copies}
    if reserve_bytes:
        load["reserve_bytes"] = reserve_bytes
    return point(series, point_id, x, devices, mode, workload, load=load)


def copies(series, tag, count, total, device, mode, workload=LOAD_WORKLOAD):
    """``count`` unconnected devices that split ``total`` requests; one is simulated."""
    used = min(total, count)
    return loaded(
        series,
        f"{tag}-r{total}",
        {"concurrent_requests": total},
        device,
        total // used,
        mode=mode,
        fused=False,
        copies=used,
        workload=workload,
    )


def loads_map(cid, name, series):
    """Every tested mix of batch size and requests of one shared arrangement."""
    return {
        **CHART,
        "id": cid,
        "title": f"Every tested mix of batch size and requests, {name}",
        "reading": "Each cell is the total speed with prompt time counted at 65 output tokens; its "
        "color shows which limits the load meets.",
        "kind": "heatmap",
        "metric": "run_tokens_per_s",
        "x": "batch_size",
        "y": "concurrent_requests",
        "series": [series],
        "where": {"output_tokens": LOAD_DECODE_STEPS + 1},
    }


def q4_batching():
    totals = (1, 2, 4, 8, 16, 32)
    groups = {
        "small": (cluster(4), cluster(1), 4, "spill"),
        "gpu": (desktop_group("gpu_2", wan())[0], desktop(), 2, "cpu_hybrid"),
    }
    points = []
    for tag, (shared, alone, count, mode) in groups.items():
        for total in totals:
            x = {"concurrent_requests": total}
            used = min(total, count)
            points += [
                loaded(f"share_{tag}_match", f"{tag}-match{total}", x, shared, total // used, used),
                loaded(f"share_{tag}_batch", f"{tag}-batch{total}", x, shared, total),
                loaded(f"share_{tag}_sep", f"{tag}-separate{total}", x, shared, 1, total),
                copies(f"copies_{tag}", f"{tag}-copies", count, total, alone, mode),
            ]
        points += [
            loaded(
                f"share_{tag}_mixed",
                f"{tag}-b{batch}x{requests}",
                {"concurrent_requests": batch * requests, "batch_size": batch},
                shared,
                batch,
                requests,
            )
            for batch, requests in MIXED_LOADS + THEORY_LOADS[tag]
        ]
    # A desktop alone can also stream the overflow to its GPU; which way is faster depends
    # on the batch, so both count for the best load of a lone desktop.
    points += [
        copies("copies_gpu_stream", "gpu-stream", 2, total, desktop(), "spill") for total in totals
    ]
    points.append(copies("copies_gpu", "gpu-copies", 2, 28, desktop(), "cpu_hybrid"))
    points += [
        copies("copies_gpu", "gpu-copies", 2, 2 * b, desktop(), "cpu_hybrid") for b in LONE_CPU
    ]
    points += [
        loaded(
            "copies_gpu_stream",
            f"gpu-stream-r{2 * batch}",
            {"concurrent_requests": 2 * batch},
            desktop(),
            batch,
            mode="spill",
            fused=False,
            copies=2,
            reserve_bytes=reserve,
        )
        for batch, reserve in LONE_STREAM
    ]
    # Longer answers: the loads the search names, and the lone devices again.
    for tag, (shared, *_) in groups.items():
        points += [
            loaded(
                f"share_{tag}_mixed",
                f"{tag}-long-b{batch}x{requests}",
                {"concurrent_requests": batch * requests, "batch_size": batch},
                shared,
                batch,
                requests,
                workload=LONG_WORKLOAD,
            )
            for batch, requests in LONG_LOADS[tag]
        ]
    for series, batch, options in (
        *(
            ("copies_gpu_stream", batch, {"mode": "spill", "reserve_bytes": reserve})
            for batch, reserve in LONG_LONE_STREAM
        ),
        *(("copies_gpu", batch, {"mode": "cpu_hybrid"}) for batch in LONG_LONE_CPU),
    ):
        points.append(
            loaded(
                series,
                f"{series}-long-b{batch}",
                {"concurrent_requests": 2 * batch},
                desktop(),
                batch,
                fused=False,
                copies=2,
                workload=LONG_WORKLOAD,
                **options,
            )
        )
    points.append(
        copies("copies_small", "small-long", 4, 4, cluster(1), "spill", workload=LONG_WORKLOAD)
    )
    x = "concurrent_requests"
    short = {"output_tokens": LOAD_DECODE_STEPS + 1}
    bests = [
        "best_share_small",
        "best_copies_small",
        "best_one_desktop",
        "best_share_gpu",
        "best_copies_gpu",
    ]
    ranked = {**short, "measure": "with prompts"}
    charts = [
        line(
            "best",
            "Highest total speed within the limits, 65 output tokens",
            BEST_READING,
            "run_tokens_per_s",
            "limit_level",
            bests,
            where=ranked,
            x_scale="category",
        ),
        *(
            line(
                f"best-length{suffix}",
                f"Highest total speed by answer length, {level.lower()} limits",
                BEST_READING,
                "run_tokens_per_s",
                "output_tokens",
                bests,
                where={"limit_level": level, "measure": "with prompts"},
                x_scale="category",
            )
            for suffix, level in (("", "Tolerable"), ("-interactive", "Interactive"))
        ),
        line(
            "best-stall",
            "Longest wait between tokens at the best loads, 65 output tokens",
            "Lower is better. A request can stall while other prompts are processed.",
            "longest_gap_s",
            "limit_level",
            bests,
            where=ranked,
            x_scale="category",
        ),
        line(
            "best-steady",
            "Highest speed while all requests are being answered (prompt time left out)",
            BEST_READING,
            "tokens_per_s",
            "limit_level",
            bests,
            where={**short, "measure": "prompts excluded"},
            x_scale="category",
        ),
    ]
    for tag, name in (("small", "4 small devices"), ("gpu", "2 desktops")):
        shown = [f"share_{tag}_{kind}" for kind in ("match", "batch", "sep")] + [f"copies_{tag}"]
        streaming = ["copies_gpu_stream"] if tag == "gpu" else []
        shown += streaming
        charts += [
            loads_map(f"loads-{tag}", name, f"share_{tag}_mixed"),
            line(
                f"speed-long-{tag}",
                f"Total speed with prompt time counted, 256 output tokens, {name}",
                "Higher is better.",
                "run_tokens_per_s",
                x,
                [f"share_{tag}_mixed", f"copies_{tag}", *streaming],
                where={"output_tokens": LONG_WORKLOAD["decode_steps"] + 1},
                x_scale="log",
                y_scale="log",
            ),
            line(
                f"speed-{tag}",
                f"Total speed with prompt time counted, against requests, {name}",
                "Higher is better.",
                "run_tokens_per_s",
                x,
                shown,
                where=short,
                x_scale="log",
                y_scale="log",
            ),
            line(
                f"wait-{tag}",
                f"Longest wait for a first token, {name}",
                FIRST_LIMITS,
                "ttft_s",
                x,
                shown,
                where=short,
                x_scale="log",
                y_scale="log",
            ),
            line(
                f"token-{tag}",
                f"Time per token of one request, {name}",
                TOKEN_LIMITS,
                "tpot_s",
                x,
                shown,
                where=short,
                x_scale="log",
                y_scale="log",
            ),
        ]
    meta, points = describe(
        "Several requests at once",
        "Does sharing give more total speed than the same devices working separately?",
        ["Q4"],
        points,
        charts,
        ["model", "prompt", "load_decode", "memory", "latency", "uplink"],
        assumptions=[
            *LOAD_ASSUMPTIONS,
            "Shared pipelines run all layers of a device as one operator; a single device that "
            "streams weights is simulated operator by operator, which bills up to about 3% "
            "more device time.",
        ],
        limitations=LOAD_LIMITATIONS,
        metrics=LOAD_METRICS,
    )
    meta["derived"] = [
        *(
            (f"best_share_{tag}", [f"share_{tag}_{k}" for k in ("match", "batch", "sep", "mixed")])
            for tag in groups
        ),
        ("best_copies_small", ["copies_small"]),
        ("best_copies_gpu", ["copies_gpu", "copies_gpu_stream"]),
        ("best_one_desktop", ["copies_gpu", "copies_gpu_stream"], "per device"),
    ]
    add_derived_series(meta)
    meta["primary_baseline"] = "best_one_desktop"
    return meta, points


def q4_small_model():
    def pipeline_8b(series, point_id, total, batch, requests, devices, **options):
        x = {"concurrent_requests": total}
        if series == "share_8b_mixed":
            x["batch_size"] = batch
        return loaded(
            series,
            point_id,
            x,
            devices,
            batch,
            requests,
            workload=SMALL_WORKLOAD,
            **options,
        )

    def copies_8b(total, series="copies_8b", tag="copies", fused=True):
        used = min(total, 4)
        return pipeline_8b(
            series, f"{tag}-r{total}", total, total // used, 1, cluster(1), fused=fused, copies=used
        )

    points = []
    for total in (1, 4, 8, 16, 32, 64):
        used = min(total, 4)
        points += [
            pipeline_8b("share_8b", f"share-r{total}", total, total // used, used, cluster(4)),
            pipeline_8b("share_8b_batch", f"share-batch{total}", total, total, 1, cluster(4)),
            copies_8b(total),
        ]
    # Larger loads of lone devices, where the theorist's search finds their best.
    points += [copies_8b(total) for total in (52, 128)]
    points += [
        pipeline_8b("share_8b_mixed", f"share-b{batch}x{n}", batch * n, batch, n, cluster(4))
        for batch, n in THEORY_LOADS["8b"]
    ]
    # The same loads operator by operator: one operator per stage bills too little
    # device time for large batches of this model.
    points += [
        pipeline_8b("share_8b_check", "share-check16", 16, 16, 1, cluster(4), fused=False),
        copies_8b(64, "copies_8b_check", "check", fused=False),
    ]
    x = "concurrent_requests"
    shown = ["share_8b", "share_8b_batch", "copies_8b"]
    charts = [
        line(
            "best",
            "8B model: highest total speed within the limits",
            BEST_READING,
            "run_tokens_per_s",
            "limit_level",
            ["best_share_8b", "best_copies_8b"],
            where={"measure": "with prompts"},
            x_scale="category",
        ),
        line(
            "best-steady",
            "8B model: highest speed while all requests are being answered (prompt time left out)",
            BEST_READING,
            "tokens_per_s",
            "limit_level",
            ["best_share_8b", "best_copies_8b"],
            where={"measure": "prompts excluded"},
            x_scale="category",
        ),
    ]
    charts.append(loads_map("loads-8b", "8B model on 4 small devices", "share_8b_mixed"))
    charts += [
        line(
            cid,
            title,
            reading,
            metric,
            x,
            shown if cid == "wait" else [*shown, "share_8b_check", "copies_8b_check"],
            x_scale="log",
            y_scale="log",
        )
        for cid, title, reading, metric in (
            ("speed", "8B model: total speed with prompt time counted", "Higher is better.",
             "run_tokens_per_s"),
            ("wait", "8B model: longest wait for a first token", FIRST_LIMITS, "ttft_s"),
            ("token", "8B model: time per token of one request", TOKEN_LIMITS, "tpot_s"),
        )
    ]  # fmt: skip
    meta, points = describe(
        "A model that already fits in one device",
        "If every device can hold the model, is it worth splitting it across devices?",
        ["Q4"],
        points,
        charts,
        ["small_model", "prompt", "load_decode", "memory", "latency", "uplink"],
        assumptions=[
            *LOAD_ASSUMPTIONS,
            "All layers of a device run as one operator. For batches of 16 this bills up to "
            "about 12% less device time than operator by operator; the check series show the "
            "difference for the same loads.",
        ],
        limitations=LOAD_LIMITATIONS,
        metrics=LOAD_METRICS,
    )
    meta["derived"] = [
        ("best_share_8b", ["share_8b", "share_8b_batch", "share_8b_mixed"]),
        ("best_copies_8b", ["copies_8b"]),
    ]
    add_derived_series(meta)
    meta["primary_baseline"] = "best_copies_8b"
    return meta, points


# Lone streaming desktop at other PCIe speeds: the batch the theorist's search names at
# each (output tokens, GB/s); its two neighbours are run as well.
BUS_BEST = {
    (65, 20): 24, (65, 25): 24, (65, 32): 24, (65, 50): 25,
    (256, 20): 18, (256, 25): 24, (256, 32): 24, (256, 50): 25,
}  # fmt: skip
# Bytes kept free for each of those batches: the theorist's memory formula (the largest
# streamed tensor plus KV cache and activations), rounded up to 10 MB.
BUS_RESERVE = {
    65: {23: 2.85, 24: 2.96, 25: 3.07, 26: 3.19},
    256: {17: 3.12, 18: 3.29, 19: 3.45, 23: 4.12, 24: 4.29, 25: 4.46, 26: 4.63},
}


def q4_bus_speed():
    points = []
    for rate in (20, 25, 32, 50):
        x = {"pcie_GBps": rate}
        alone = desktop(pcie_Bps=rate * 1e9)
        pair = tuple(
            Device(replace(d.device_class, pcie_Bps=rate * 1e9), d.link, d.site)
            for d in desktop_group("gpu_2", wan())[0]
        )
        for tokens, workload in ((65, LOAD_WORKLOAD), (256, LONG_WORKLOAD)):
            # The theorist's best shared load is the same at every PCIe speed tested.
            points.append(
                loaded(
                    "share_gpu_mixed",
                    f"share-pcie{rate}-n{tokens}",
                    {**x, "concurrent_requests": 36, "batch_size": 9},
                    pair,
                    9,
                    4,
                    workload=workload,
                )
            )
            best = BUS_BEST[tokens, rate]
            lone = [
                ("copies_gpu_stream", "spill", batch, int(BUS_RESERVE[tokens][batch] * GB))
                for batch in (best - 1, best, best + 1)
            ]
            lone.append(("copies_gpu", "cpu_hybrid", 15, None))
            # One request each, to see whether a lone desktop can be interactive at all.
            if tokens == 65:
                lone += [
                    ("copies_gpu_stream", "spill", 1, None),
                    ("copies_gpu", "cpu_hybrid", 1, None),
                ]
            points += [
                loaded(
                    series,
                    f"{series}-pcie{rate}-n{tokens}-b{batch}",
                    {**x, "concurrent_requests": 2 * batch},
                    alone,
                    batch,
                    mode=mode,
                    fused=False,
                    copies=2,
                    workload=workload,
                    reserve_bytes=reserve,
                )
                for series, mode, batch, reserve in lone
            ]
    shown = ["best_share_gpu", "best_copies_gpu"]
    meta, points = describe(
        "Faster PCIe in the desktops",
        "Does the gain from sharing survive if each desktop moves data between main memory "
        "and its graphics card faster?",
        ["Q4"],
        points,
        [
            line(
                f"total-{tokens}",
                f"Does sharing still pay with faster PCIe? Total speed, {tokens} output tokens",
                "Higher is better. Best tested load of each that meets the tolerable limits; "
                "the time to read the prompts is counted.",
                "run_tokens_per_s",
                "pcie_GBps",
                shown,
                where={
                    "output_tokens": tokens,
                    "limit_level": "Tolerable",
                    "measure": "with prompts",
                },
            )
            for tokens in (65, 256)
        ],
        ["model", "prompt", "load_decode", "latency", "uplink"],
        assumptions=LOAD_ASSUMPTIONS,
        limitations=[
            *LOAD_LIMITATIONS,
            "Copies over PCIe are not charged against main-memory bandwidth (50 GB/s), so no "
            "bus faster than that is tested.",
        ],
        metrics=LOAD_METRICS,
    )
    meta["derived"] = [
        ("best_share_gpu", ["share_gpu_mixed"]),
        ("best_copies_gpu", ["copies_gpu", "copies_gpu_stream"]),
    ]
    # One "best" per PCIe speed; only the tolerable total speed was searched for.
    meta["derived_by"] = "pcie_GBps"
    meta["derived_only"] = ("Tolerable", "with prompts")
    add_derived_series(meta)
    meta["primary_baseline"] = "best_copies_gpu"
    return meta, points


def add_derived_series(meta):
    """Declare the series and the category variable of the "best within limits" points."""
    meta["series"] += [series_entry(key) for key, *_ in meta["derived"]]
    declared = {variable["key"] for variable in meta["variables"]}
    meta["variables"] += [
        variable_entry(key)
        for key in ("limit_level", "measure", "output_tokens")
        if key not in declared
    ]


# -------------------------------------------------------------------------------------
# Q5: how much do an unstable network and disconnections cost?
# -------------------------------------------------------------------------------------

SEEDS = tuple(range(300))
NET_WORKLOAD = {**LOAD_WORKLOAD, "fuse_stages": True}
DELAY_SWING = {"kind": "jitter", "normal_s": 20, "event_s": 2}
BANDWIDTH_SWING = {"kind": "swing", "normal_s": 60, "event_s": 10, "low_Bps": 10 * MBIT}
# (mean length of a disconnection, mean time connected between two) in seconds.
OUTAGES = [(1, 120), (5, 120), (20, 120), (5, 30), (5, 600)]


def net_devices(tag, latency_ms=LATENCY_MS, uplink=UPLINK_MBIT, downlink=DOWNLINK_MBIT):
    link = Link("sweep", latency_ms / 1000, uplink * MBIT, downlink * MBIT)
    return cluster(4, link) if tag == "small" else desktop_group("gpu_2", link)[0]


def net_point(series, point_id, x, devices, network=None):
    """One condition: 300 random runs, or a single run when nothing is random."""
    return point(
        series,
        point_id,
        x,
        devices,
        workload=NET_WORKLOAD,
        shares=True,
        **({"network": network, "seeds": SEEDS, "stochastic": True} if network else {}),
    )


def alone():
    return point("alone_gpu", "alone", {}, desktop(), "cpu_hybrid", LOAD_WORKLOAD, shares=True)


def net_charts(x, shown, where=None, suffix="", **extra):
    where = where or {}
    by = {
        "outage_s": "by length of a disconnection",
        "between_s": "by time between disconnections",
        "condition": "by kind of swing",
    }[x]
    return [
        line(
            f"{cid}{suffix}",
            f"{title}, {by}",
            reading,
            metric,
            x,
            shown,
            where=where,
            **extra,
        )
        for cid, title, reading, metric in (
            (
                "within",
                "Share of requests within the tolerable limits",
                "Higher is better. A request counts only if it meets both limits.",
                "within_tolerable",
            ),
            (
                "within-interactive",
                "Share of requests within the interactive limits",
                "Higher is better. A request counts only if it meets both limits.",
                "within_interactive",
            ),
            ("gap", "Longest wait between tokens", "Lower is better.", "longest_gap_s"),
            ("token", "Time per token", TOKEN_LIMITS, "tpot_s"),
            ("first", "Time to first token", FIRST_LIMITS, "ttft_s"),
        )
    ]


def download_facts():
    total = 38.5e9
    return [
        fact(
            f"First join of {n} devices: download of one share",
            f"{total / n / 1e9:.1f} GB; {total / n / (100 * MBIT) / 60:.0f} min at 100 Mbit/s, "
            f"{total / n / (300 * MBIT) / 60:.1f} min at 300 Mbit/s",
        )
        for n in (2, 4, 8)
    ]


NET_ASSUMPTIONS = [
    "Each random point is 300 runs with seeds 0 to 299, one request per run with a 256-token "
    "prompt and 65 output tokens. Arrangements sharing a device see the same trace for it "
    "under the same seed.",
    "Events start and end at random with exponential durations; each run begins in a state "
    "drawn from the long-run shares. Devices and links are independent of each other.",
    "The steady control has the same long-run average as the fluctuating network, without the "
    "fluctuation. It therefore departs from the fixed values listed: extra delay is added to "
    "the 30 ms, or the link speed is lowered. For disconnections the average bandwidth between "
    "two devices is the same: a transfer needs both ends online, so both link speeds are "
    "multiplied by the square of the share of time one device is connected.",
    "All layers of a device run as one operator, which bills 1 to 3% less device time than "
    "operator by operator. The lone desktop is simulated operator by operator.",
]

NET_LIMITATIONS = [
    "Synthetic fluctuation: none of the rates of events was measured on a real network.",
    "No common cause takes several devices offline together.",
    "A device that leaves for good is not simulated; transfers only pause and resume, "
    "keeping what was already sent and without any cost of reconnecting.",
]


def q5_disconnect():
    points = []
    for tag in ("small", "gpu"):
        for outage, between in OUTAGES:
            x = {"outage_s": outage, "between_s": between}
            name = f"{tag}-off{outage}s-every{between}s"
            share = between / (between + outage)
            network = {"kind": "outage", "normal_s": between, "event_s": outage}
            points += [
                net_point(f"net_{tag}", name, x, net_devices(tag), network),
                net_point(
                    f"avg_{tag}",
                    f"{name}-steady",
                    x,
                    net_devices(
                        tag,
                        uplink=UPLINK_MBIT * share**2,
                        downlink=DOWNLINK_MBIT * share**2,
                    ),
                ),
            ]
    points.append(alone())
    shown = ["net_small", "net_gpu", "avg_small", "avg_gpu", "alone_gpu"]
    meta, points = describe(
        "Devices that drop offline for a moment",
        "What happens to a request when a device's connection is lost for a while?",
        ["Q5"],
        points,
        [
            *net_charts("outage_s", shown, {"between_s": 120}),
            *net_charts("between_s", shown, {"outage_s": 5}, "-by-interval", x_scale="log"),
        ],
        ["model", "prompt", "load_decode", "latency", "uplink"],
        assumptions=[
            *NET_ASSUMPTIONS,
            "A disconnection takes a device's whole link (up and down) offline; its length "
            "includes the time to reconnect. The device keeps computing what it already has.",
            "First-join download time = weights of one share / download speed, for 38.5 GB "
            "of weights; it is derived, not simulated, and not part of any time shown here.",
        ],
        limitations=NET_LIMITATIONS,
        metrics=NET_METRIC_INFO,
        sample_unit="300 runs with different random traces per fluctuating point",
    )
    meta["fixed"] += download_facts()
    return meta, points


def q5_swings():
    conditions = [
        ("delay +50 ms", {**DELAY_SWING, "extra_s": 0.05}),
        ("delay +200 ms", {**DELAY_SWING, "extra_s": 0.2}),
        ("uplink falls to 10 Mbit/s", BANDWIDTH_SWING),
    ]
    points = []
    for tag in ("small", "gpu"):
        for n, (label, network) in enumerate(conditions):
            x = {"condition": label}
            share = network["event_s"] / (network["event_s"] + network["normal_s"])
            if network["kind"] == "jitter":
                steady = net_devices(tag, latency_ms=LATENCY_MS + 1000 * share * network["extra_s"])
            else:
                average = UPLINK_MBIT * (1 - share) + network["low_Bps"] / MBIT * share
                steady = net_devices(tag, uplink=average)
            points += [
                net_point(f"net_{tag}", f"{tag}-swing{n}", x, net_devices(tag), network),
                net_point(f"avg_{tag}", f"{tag}-swing{n}-steady", x, steady),
            ]
    points.append(alone())
    shown = ["net_small", "net_gpu", "avg_small", "avg_gpu", "alone_gpu"]
    return describe(
        "Delay and bandwidth that change over time",
        "What happens to a request when the network is sometimes slow?",
        ["Q5"],
        points,
        net_charts("condition", shown, x_scale="category"),
        ["model", "prompt", "load_decode", "latency", "uplink"],
        assumptions=[
            *NET_ASSUMPTIONS,
            "Extra delay: each direction of each pair is slow for 2 s on average, every 20 s; "
            "a transfer takes the delay in force when it starts. Uplink: each device falls to "
            "10 Mbit/s for 10 s on average, every 60 s.",
        ],
        limitations=NET_LIMITATIONS,
        metrics=NET_METRIC_INFO,
        sample_unit="300 runs with different random traces per fluctuating point",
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
            "In the simulated ring exchange the two directions of each link take turns, so "
            "tensor parallelism is pessimistic here: the prompt step takes up to about twice "
            "as long as the ideal with both directions busy at once (shown as predictions), "
            "and a token at 0.2 ms delay up to 30% longer. The usability verdicts are the "
            "same under both. First-token times are not monotone in delay.",
            "The bars count each moment once: while a device computes and data also moves, "
            "it counts as computing, so the links are busier than their share suggests.",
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
    "q2-host-memory": q2_host_memory,
    "q2-break-even": q2_break_even,
    "q3-tensor-parallel": q3_tensor_parallel,
    "q4-batching": q4_batching,
    "q4-small-model": q4_small_model,
    "q4-bus-speed": q4_bus_speed,
    "q5-disconnect": q5_disconnect,
    "q5-swings": q5_swings,
}


ANSWERS = Path(__file__).with_name("answers.json")


# What the two kinds of machine in the answers are, stated near the top of the page.
DEVICE_WORDS = (
    "A small device has 24 GB of usable memory read at 100 GB/s; a desktop has a graphics card "
    "with 24 GB of memory at 400 GB/s and 56 GB of host memory at 50 GB/s, joined by PCIe (the "
    "link between main memory and graphics card) at 20 GB/s."
)


def index(available, status):
    """Answers per research question.

    They stay open until written in experiments/answers.json: top-level "answer" and
    "outcome", and under "questions" one object per id with any of "answer", "outcome",
    "confidence", "confidence_note", "assumptions" and "limitations".
    """
    real = "Real hardware, from published benchmarks"
    assumed = "Sensitivity analysis, assumed devices"
    questions = [
        (
            "R7",
            "Homes help each other",
            "If homes answer each other's requests, how many homes and how much use does it "
            "take to be as good as an API?",
        ),
        (
            "R6",
            "In one home",
            "How much does the link between the computers change what sharing a model can do?",
        ),
        (
            "R5",
            "Against a data center",
            "With many requests at once, can computers in different places match a data center "
            "in speed and electricity?",
        ),
        (
            "R4",
            "Mixture of experts",
            "Does sharing pay off when each token reads only part of the weights?",
        ),
        (
            "R1",
            "One request",
            "On hardware you can buy, how long does one request take when "
            "several machines share a 70B model?",
        ),
        (
            "R2",
            "Many requests",
            "On hardware you can buy, how many tokens per second can each "
            "set of machines deliver in total?",
        ),
        ("R3", "Larger models", "Are several machines worth it for a model none of them can hold?"),
        ("Q1", "Usability", "When does collaborative inference reach a usable speed?"),
        ("Q2", "Net benefit", "When is it better than one machine working alone?"),
        ("Q3", "Bottleneck", "Where does the time for each token go?"),
        ("Q4", "Sharing", "How far does total throughput grow with concurrent requests?"),
        ("Q5", "Instability", "How much do network swings and departing devices cost?"),
    ]
    charts = {
        "R7": [
            # Homes that pass whole requests on: a simulation, request by request.
            # All problems of real homes together, and which of them costs most.
            *(("r7-homes", c) for c in ("all-problems", "which-problem")),
            *(("r7-homes", c) for c in ("limit", "cost", "habits", "finding", "reachable")),
            *(("r7-homes", c) for c in ("at-once", "fast")),
            # The same simulation next to a small program that was run.
            ("r7-homes", "program"),
            # One answer, whole in another home against split over homes: a calculation.
            ("r6-homes-share", "delay"),
        ],
        "R6": [
            *(
                ("r6-home", c)
                for c in (
                    "speed-one",
                    "speed-many",
                    "cost-3y",
                    "electricity",
                    "cost-5y",
                    "first",
                    "total",
                    "links-price",
                    "time",
                    "map",
                    "speed-several",
                )
            ),
            # A published measurement of two small computers beside our simulation of them.
            ("r6-measured", "total"),
            ("r6-measured", "one-step"),
            ("r6-measured", "one-first"),
        ],
        "R1": [
            ("r1-one-request", c)
            for c in (
                "all-at-30",
                "token-desktop",
                "token-small",
                "first-small",
                "first-desktop",
                "lone-desktop",
                "tensor-parallel",
            )
        ]
        + [("r1-host-memory", "token"), ("r1-host-memory", "first")]
        + [
            ("r1-long-prompt", f"{metric}-{who}")
            for who in ("small", "desktop")
            for metric in ("first", "token")
        ],
        "R2": [
            ("r2-many-requests", f"{chart}-{output}")
            for output in (65, 256)
            for chart in ("speedup", "total-all")
        ]
        + [
            ("r2-many-requests", f"{chart}-{output}")
            for output in (65, 256)
            for chart in ("equal", "served")
        ]
        + [("r2-many-requests", "speedup-host-memory")]
        + [
            ("r2-wide-states", f"{chart}-{output}{where}")
            for output in (65, 256)
            for where in ("", "-room")
            for chart in ("gain",)
        ]
        + [
            ("r2-many-requests", f"{chart}{limits}")
            for limits in ("", "-interactive")
            for chart in (
                "total-small-65",
                "total-desktop-65",
                "total-small-256",
                "total-desktop-256",
                "delay",
            )
        ]
        + [("r2-many-requests", f"host-memory-{cap}") for cap in ("any", "8")]
        + [
            ("r2-bus-speed", f"{chart}-{output}")
            for output in (65, 256)
            for chart in ("total", "speedup")
        ],
        "R3": [("r1-larger-model", "token"), ("r1-larger-model", "first")],
        "R5": [("r5-many-users", f"{what}-prompts") for what in ("cost", "hardware", "wait")]
        + [
            ("r5-wide-states", f"{what}{slow}")
            for what in ("user-speed", "first-token", "total-speed", "cost")
            for slow in ("",)
        ]
        + [("r5-many-users", f"cost-{where}") for where in ("far", "room")]
        + [
            ("r5-many-users", f"{what}-{of}")
            for of in ("4090", "strix", "m5pro", "5090")
            for what in ("cost", "total", "hardware")
        ]
        + [
            ("r5-many-users", f"{what}-{of}")
            for of in ("computers", "context", "upload")
            for what in ("cost", "total")
        ],
        "R4": [
            (f"r4-moe-{model}", chart)
            for model in ("gpt-oss", "qwen3")
            for chart in (
                "all-at-30",
                "token-small",
                "token-desktop",
                "same-room",
                "first-small",
                "first-desktop",
            )
        ]
        + [
            ("r4-moe-gpt-oss", "software"),
            ("r4-moe-gpt-oss", "raised-limit"),
            ("r4-moe-qwen3", "software"),
            ("r4-moe-deepseek", "all-at-30"),
        ],
        "Q1": [
            ("q1-latency", "token-time-by-count"),
            ("q1-latency", "token-time"),
            ("q1-latency", "first-token"),
            ("q1-memory-bandwidth", "token-time"),
            ("q1-prompt", "first-token"),
            ("q1-uplink", "first-token"),
            ("q1-mixed", "token-time"),
            ("q1-desktop-groups", "token-time"),
            ("q1-latency", "first-token-by-count"),
            ("q1-latency", "token-time-lan"),
            ("q1-desktop-groups", "token-time-lan"),
            ("q1-memory-bandwidth", "token-breakdown"),
            ("q1-uplink", "token-time"),
            ("q1-mixed", "first-token"),
            ("q1-mixed", "token-breakdown"),
        ],
        "Q2": [
            ("q1-desktop-groups", "token-time"),
            ("q2-host-memory", "token-time"),
            ("q1-desktop-groups", "first-token"),
            ("q2-host-memory", "first-token"),
            ("q2-single-memory", "token-time"),
            ("q2-break-even", "token-time"),
            ("q2-single-ssd", "token-time"),
            ("q2-cpu-offload", "token-time"),
            ("q2-cpu-offload", "first-token"),
            ("q2-single-memory", "first-token"),
        ],
        "Q3": [
            ("q1-latency", "token-breakdown"),
            ("q3-tensor-parallel", "token-time"),
            ("q3-tensor-parallel", "token-breakdown"),
            ("q1-desktop-groups", "token-breakdown"),
        ],
        "Q4": [
            ("q4-batching", "best-length"),
            ("q4-bus-speed", "total-65"),
            ("q4-bus-speed", "total-256"),
            ("q4-batching", "best"),
            ("q4-batching", "best-length-interactive"),
            ("q4-batching", "best-stall"),
            ("q4-batching", "best-steady"),
            ("q4-batching", "speed-gpu"),
            ("q4-batching", "speed-small"),
            ("q4-small-model", "best"),
            ("q4-small-model", "speed"),
            *(
                ("q4-batching", f"{chart}-{tag}")
                for tag in ("gpu", "small")
                for chart in ("loads", "speed-long", "wait", "token")
            ),
            *(("q4-small-model", c) for c in ("best-steady", "loads-8b", "wait", "token")),
        ],
        "Q5": [
            ("q5-disconnect", "within"),
            ("q5-disconnect", "within-interactive"),
            # Only the interactive limits separate the kinds of swing.
            ("q5-swings", "within-interactive"),
            ("q5-swings", "within"),
            ("q5-disconnect", "gap"),
            ("q5-disconnect", "within-by-interval"),
            *(("q5-swings", c) for c in ("gap", "token", "first")),
            *(("q5-disconnect", c) for c in ("token", "first")),
            *(
                ("q5-disconnect", f"{c}-by-interval")
                for c in ("within-interactive", "gap", "token", "first")
            ),
        ],
    }
    # The charts per question that carry the answer, two to four; the rest start folded.
    main = {
        ("R1", "r1-one-request", "all-at-30"),
        ("R2", "r2-many-requests", "speedup-65"),
        ("R2", "r2-many-requests", "total-all-65"),
        ("R3", "r1-larger-model", "token"),
        ("R4", "r4-moe-gpt-oss", "all-at-30"),
        ("R4", "r4-moe-qwen3", "all-at-30"),
        ("R5", "r5-many-users", "cost-prompts"),
        ("R5", "r5-many-users", "hardware-prompts"),
        *(("R7", "r7-homes", c) for c in ("all-problems", "which-problem", "limit", "cost")),
        ("R6", "r6-home", "speed-one"),
        ("R6", "r6-home", "speed-many"),
        ("R6", "r6-home", "cost-3y"),
        # The only comparison of this model with real computers.
        ("R6", "r6-measured", "total"),
        ("Q1", "q1-latency", "token-time-by-count"),
        ("Q2", "q1-desktop-groups", "token-time"),
        ("Q3", "q1-latency", "token-breakdown"),
        ("Q4", "q4-batching", "best-length"),
        ("Q5", "q5-disconnect", "within"),
    }
    result = {
        "schema_version": 1,
        "status": status,
        "question": "Is it worth building collaborative inference of a large model across "
        "small devices in different places?",
        "answer": None,
        "outcome": "open",
        "synthetic_note": "In the sensitivity analysis (Q1 to Q5) all device and network "
        "figures are assumed, not measured. " + DEVICE_WORDS + " " + WARM_START,
        "questions": [
            {
                "id": qid,
                "label": label,
                "question": text,
                # A group puts a heading over its first question and the ones after it.
                **({"group": real} if qid == "R7" else {}),
                **({"group": assumed} if qid == "Q1" else {}),
                "answer": None,
                "outcome": "open",
                "confidence": "none",
                "confidence_note": "Results have not been reviewed yet."
                if qid in charts
                else "Not run yet.",
                "evidence": [
                    {"study": study, "chart": chart, "main": (qid, study, chart) in main}
                    for study, chart in charts.get(qid, [])
                    if study in available
                ],
                "assumptions": [WARM_START] if qid.startswith("Q") else [],
                "limitations": [],
            }
            for qid, label, text in questions
        ],
        "glossary": [
            {
                "term": "Busiest hour",
                "questions": ["R7"],
                "name": "The hour of the day with the most requests",
                "definition": "Requests do not come evenly over the day. A group of homes is "
                "called large enough for a load only if it still does well in this hour.",
            },
            {
                "term": "Answered well enough",
                "questions": ["R7"],
                "name": "First token within 30 s, then at least 5 tokens/s",
                "definition": "A request that finds no home and leaves does not count as "
                "answered well enough.",
            },
            {
                "term": "Request-level simulation",
                "questions": ["R7"],
                "name": "Requests and homes are simulated, not the inside of a computer",
                "definition": "Each home is one server. How long it takes to read a prompt and "
                "to make a token, for the number of requests it has, comes from runs of this "
                "project's simulator.",
            },
            {
                "term": "Small device",
                "questions": ["Q1", "Q2", "Q3", "Q4", "Q5"],
                "name": "24 GB at 100 GB/s",
                "definition": "24 GB of usable memory read at 100 GB/s, 5 TFLOP/s of effective "
                "compute and a 3 GB/s SSD. Assumed, like a small unified-memory computer.",
            },
            {
                "term": "Desktop",
                "questions": ["Q1", "Q2", "Q3", "Q4", "Q5"],
                "name": "Graphics card plus host memory",
                "definition": "A graphics card with 24 GB at 400 GB/s and 30 TFLOP/s, 56 GB of "
                "host memory at 50 GB/s, a PCIe link between the two at 20 GB/s and a "
                "1 TFLOP/s processor. Assumed figures.",
            },
            {
                "term": "PCIe",
                "name": "Link between main memory and graphics card",
                "definition": "Data passes over it between the computer's main memory and the "
                "graphics card's own memory. A desktop that streams the layers that do not fit "
                "on the card copies them over it for every token; if its processor runs those "
                "layers instead, it is used mainly for the prompt.",
            },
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
                "name": "Each computer runs some of the layers",
                "definition": "Each holds a block of the model's layers and passes its result on "
                "to the next.",
            },
            {
                "term": "Tensor parallelism",
                "name": "All computers work on every layer",
                "definition": "Each computes a part of every layer, and they add up their results "
                "twice per layer.",
            },
            {
                "term": "MLX",
                "name": "A program that runs language models",
                "definition": "Apple's program for Macs. With some layers on each computer it "
                "works on one batch at a time: all requests move forward together, so the "
                "computers take turns.",
            },
            {
                "term": "llama.cpp",
                "name": "A program that runs language models",
                "definition": "Runs on Macs, on Strix Halo computers and on desktops with "
                "graphics cards. With some layers on each computer it works on one batch at a "
                "time, so the computers take turns.",
            },
            {
                "term": "vLLM",
                "name": "A program that runs language models",
                "definition": "Made for graphics cards; it also runs on DGX Spark and Strix Halo "
                "computers. With some layers on each computer it can work on several batches at "
                "once, so that the computers do not wait for each other.",
            },
            {
                "term": "DGX Spark",
                "name": "A small computer from NVIDIA",
                "definition": "Its processor and graphics unit share 128 GB of memory.",
            },
            {
                "term": "Strix Halo",
                "name": "Small computers with an AMD chip",
                "definition": "Their processor and graphics unit share up to 128 GB of memory.",
            },
        ],
    }
    if ANSWERS.is_file():
        written = json.loads(ANSWERS.read_text())
        result.update({k: written[k] for k in ("answer", "outcome") if k in written})
        for question in result["questions"]:
            question.update(written.get("questions", {}).get(question["id"], {}))
    return result
