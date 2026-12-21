"""Studies on real products, with speeds worked out from published benchmarks.

Importing this module registers them next to the sensitivity studies of ``studies``. The
device figures and their sources are in experiments/hardware_sources.json; the loads of the
many-requests study come from experiments/real_loads.py.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from pathlib import Path

from experiments import real_devices, studies
from experiments.real_loads import BUS_GBPS, HOST_GBPS, HOST_GBPS_MAIN, TOTALS
from experiments.scenarios import MBIT, Device, Link, make_devices
from experiments.workloads import layer_weight_bytes

calibration = real_devices.C
LOADS = Path(__file__).with_name("real_loads.json")
PROMPT = 256
# One request: 9 output tokens. Nothing is random, so eight intervals give the time per token.
WORKLOAD = {"model": "70b", "prompt_length": PROMPT, "decode_steps": 8}
LOAD_WORKLOAD = {"model": "70b", "prompt_length": PROMPT, "decode_steps": 64}
LONG_PROMPT = 1024
TP_WORKLOAD = {**WORKLOAD, "decode_steps": 4}
SOFTWARE_MS = 7
SAME_ROOM_MS = 0.2
WIDTHS = (16, 32)  # bits per number of the intermediate results that cross the network
DELAYS_MS = (SAME_ROOM_MS, 5, 30, 100)
UPLINK_MBIT, DOWNLINK_MBIT, ROOM_MBIT = 100, 300, 1000

GROUPS = {
    "4m4": ("mac_m4_16", 4, "4 × Mac mini M4 16 GB"),
    "3nx": ("orin_nx_16", 3, "3 × Jetson Orin NX 16 GB"),
    "2m6": ("mac_m6_32", 2, "2 × Mac mini M6 32 GB"),
    "2x3090": ("rtx3090", 2, "2 × RTX 3090 desktops"),
    "2x4090": ("rtx4090", 2, "2 × RTX 4090 desktops"),
    "2x5090": ("rtx5090", 2, "2 × RTX 5090 desktops"),
}
LARGE = {
    "m5pro": ("mac_m5pro_64", "1 × Mac mini M5 Pro 64 GB"),
    "agx": ("agx_orin_64", "1 × Jetson AGX Orin 64 GB"),
    "strix": ("strix_128", "1 × Strix Halo 128 GB"),
}
CARDS = {"3090": "rtx3090", "4090": "rtx4090", "5090": "rtx5090"}
SMALL_GROUPS = ("4m4", "3nx", "2m6")
# For a model that no single machine here holds: (device, count, name).
LARGER_GROUPS = {
    "4m5pro": ("mac_m5pro_64", 4, "4 × Mac mini M5 Pro 64 GB"),
    "5m5pro": ("mac_m5pro_64", 5, "5 × Mac mini M5 Pro 64 GB"),
    "2strix": ("strix_128", 2, "2 × Strix Halo 128 GB"),
}
PAIRS = ("2x3090", "2x4090", "2x5090")
# What a desktop's processor was assumed to do before a public run was found.
ASSUMED_HOST = json.loads(Path(__file__).with_name("hardware_sources.json").read_text())[
    "discrete_host_assumed_before"
]
TP_GROUPS = ("4m4", "2x4090")
CALCULATED = Path(__file__).resolve().parents[1] / "docs/theory/real_predictions_limits.txt"
ROOM_NOTE = (
    " The first point is the same room: 1 Gbit/s both ways instead of 100 up and 300 down, "
    "so its difference from the others is not delay alone."
)
LAUNCH_COMPONENT = (
    "Fixed overhead for every operator a device starts: 2.3 to 17 microseconds, by device."
)
DELAY_COMPONENT = (
    "Only waiting for data to cross the distance; the time the program takes for every hop "
    "is listed apart."
)
SOFTWARE_COMPONENT = {
    "key": "software_s",
    "label": "Software per hop",
    "definition": f"{SOFTWARE_MS} ms that the program adds to every hop between computers, "
    "taken from one published cluster run.",
}


def _series():
    rows = {}
    for tag, (_, count, name) in GROUPS.items():
        rows[f"share_{tag}"] = (
            f"{name} sharing",
            "candidate",
            None,
            f"{count} machines, each holding a share of the layers (pipeline parallelism).",
        )
        rows[f"load_{tag}"] = (
            f"{name} sharing, every tested load",
            "control",
            None,
            "All loads that were simulated; the best ones are picked from these.",
        )
        rows[f"best_{tag}"] = (
            f"{name} sharing",
            "candidate",
            None,
            "Fastest tested load within the limits, the machines sharing the model.",
        )
    for tag in TP_GROUPS:
        name = GROUPS[tag][2]
        rows[f"tp_{tag}"] = (
            f"{name}, tensor parallel",
            "candidate",
            None,
            "Every machine computes a slice of every layer and they exchange results twice "
            f"per layer, with {SOFTWARE_MS} ms of software added to every exchange.",
        )
        rows[f"tp_ideal_{tag}"] = (
            f"{name}, tensor parallel, no software delay",
            "reference",
            None,
            "The same without any software time per exchange: a best case that no current "
            "program over a network is known to reach.",
        )
    for tag, (_, name) in LARGE.items():
        rows[f"alone_{tag}"] = (
            f"{name} alone",
            "baseline",
            None,
            "One machine with enough memory for the whole model.",
        )
        rows[f"load_{tag}"] = (f"{name}, every tested load", "control", None, "All tested loads.")
        rows[f"best_{tag}"] = (
            f"{name} alone",
            "baseline",
            None,
            "Fastest tested load within the limits.",
        )
    for tag in CARDS:
        name = f"RTX {tag}"
        rows[f"cpu_{tag}"] = (
            f"1 × {name} desktop, the rest on its processor",
            "baseline",
            None,
            "The layers that do not fit on the card run on the desktop's processor, the usual "
            "partial offload of local inference programs.",
        )
        rows[f"reread_{tag}"] = (
            f"1 × {name} desktop, the rest re-read over PCIe",
            "baseline",
            None,
            "The layers that do not fit on the card stay in main memory and are copied to it "
            "again for every token.",
        )
        rows[f"load_{tag}"] = (
            f"1 × {name} desktop, every tested load",
            "control",
            None,
            "All tested loads, re-reading over PCIe.",
        )
        rows[f"best_{tag}"] = (
            f"1 × {name} desktop alone",
            "baseline",
            None,
            "Fastest tested load within the limits, by whichever way is faster: re-reading "
            "over PCIe or running the rest on the processor.",
        )
        rows[f"load_cpu_{tag}"] = (
            f"1 × {name} desktop, the rest on its processor, every tested load",
            "control",
            None,
            "All tested loads with the processor running the layers that do not fit.",
        )
        rows[f"apart_2x{tag}"] = (
            f"2 × {name} desktops, each on its own",
            "baseline",
            None,
            "Two desktops that split the requests and share nothing: twice the figure of one.",
        )
    for tag in CARDS:
        name = f"RTX {tag}"
        rows[f"one_{tag}"] = (
            f"1 × {name} desktop alone",
            "baseline",
            None,
            "One desktop, by whichever is faster here: running the layers that do not fit on "
            "its processor, or re-reading them over PCIe for every token.",
        )
        rows[f"cpu_assumed_{tag}"] = (
            f"1 × {name} desktop, the slower processor assumed before",
            "reference",
            None,
            f"{ASSUMED_HOST['memory_GBps']} GB/s and {ASSUMED_HOST['cpu_TFLOPs']:g} TFLOP/s, "
            "what this study assumed before a public run was found.",
        )
        rows[f"eq_2x{tag}"] = (
            f"2 × {name} desktops sharing",
            "candidate",
            None,
            "Fastest tested load within the limits and with at most this many requests on the "
            "two computers, the two sharing the model.",
        )
        rows[f"eq_apart_{tag}"] = (
            f"2 × {name} desktops, each on its own",
            "baseline",
            None,
            "Each computer takes half of the requests and uses the faster of re-reading and "
            "its processor. Twice the figure of one.",
        )
    for tag in CARDS:
        for bits in WIDTHS:
            two = f"Two RTX {tag}, {bits} bits"
            rows[f"load_2x{tag}_w{bits}"] = (
                f"{two}, every tested load",
                "control",
                None,
                f"All tested loads of two RTX {tag} desktops sharing the model with {bits} bits "
                "per number between them.",
            )
            rows[f"eq_2x{tag}_w{bits}"] = (
                two,
                "candidate",
                None,
                f"Two RTX {tag} desktops sharing the model, each holding half of the layers. "
                "The intermediate results that one computer hands to the next are sent with "
                f"{bits} bits per number. Fastest tested load within the limits and with at "
                "most this many requests on the two computers.",
            )
    for tag, (_, count, name) in LARGER_GROUPS.items():
        rows[f"larger_{tag}"] = (
            f"{name} sharing",
            "candidate",
            None,
            f"{count} machines, each holding a share of the layers of the 405B model.",
        )
    return rows


studies.SERIES.update(_series())
studies.DASHED.update(f"eq_2x{tag}_w32" for tag in CARDS)
studies.SAME_DEVICES.update(
    {f"tp_ideal_{tag}": f"tp_{tag}" for tag in TP_GROUPS}
    | {f"apart_2x{tag}": f"best_{tag}" for tag in CARDS}
    | {f"cpu_assumed_{tag}": f"cpu_{tag}" for tag in CARDS}
    | {f"eq_apart_{tag}": f"eq_2x{tag}" for tag in CARDS}
    | {f"one_{tag}": f"cpu_{tag}" for tag in CARDS}
)
# Two shared desktops are held against the same desktops working alone, not against a Mac.
studies.COMPARE_WITH.update(
    {f"eq_2x{tag}": f"eq_apart_{tag}" for tag in CARDS}
    | {f"share_2x{tag}": f"one_{tag}" for tag in CARDS}
    | {f"best_2x{tag}": f"apart_2x{tag}" for tag in CARDS}
)
studies.COMPARE_WITH.update(
    {f"eq_2x{tag}_w{bits}": f"eq_apart_{tag}" for tag in CARDS for bits in WIDTHS}
)
studies.SAME_DEVICES.update(
    {f"eq_2x{tag}_w{bits}": f"eq_2x{tag}" for tag in CARDS for bits in WIDTHS}
)
# The line where sharing gains nothing, drawn across every chart of a gain.
EQUALLY_FAST = [
    {
        "y": 1,
        "label": "Equally fast",
        "above": "sharing is faster",
        "below": "two on their own are faster",
    }
]
FASTER = [(f"one_{tag}", (f"cpu_{tag}", f"reread_{tag}")) for tag in CARDS]
FASTER_NOTE = (
    " A desktop alone: layers that do not fit on the card run on its processor or are re-read "
    "over PCIe, whichever is faster."
)
# How the ranking without a limit on requests differs from the comparisons with one.
UNLIMITED = {
    65: ". For example, two RTX 4090 on their own take 158 requests at once here and total 131 "
    "token/s, against 125 for the sharing pair with 75, although sharing is ahead at every "
    "equal limit from 2 to 128 requests.",
    256: ".",
}
NX_NOTE = (
    "No usable public benchmark of the Jetson Orin NX 16 GB was found: a Jetson Orin Nano 8 GB "
    "in its 25 W mode, running Qwen3 8B, stands in for it. Scaling an AGX Orin down by its "
    "specification instead would give 0.61 s per token for three of them at 30 ms, not 0.81 s."
)
studies.VARIABLES.update(
    {
        "hidden_bits": (
            "Bits per number of the intermediate results",
            "bit",
            "The intermediate results (hidden states) that one computer hands to the next are "
            "sent with this many bits per number: 16 in the main case, 32 as llama.cpp sends them.",
        ),
        "host_memory_GBps": (
            "Main-memory speed of the desktop",
            "GB/s",
            "Speed at which its processor reads model weights; copies over PCIe cannot be "
            f"faster. {HOST_GBPS_MAIN} GB/s is worked out from one public run; the other values "
            "show how much it matters.",
        ),
        "batch_limit": (
            "Largest batch allowed",
            "",
            "Each scheme picks its own fastest load among batches no larger than this.",
        ),
        "requests_limit": (
            "Most requests on the two computers",
            "",
            "At most this many requests are in progress on the two computers together. Each "
            "set-up picks its own fastest load within that, so the numbers actually served can "
            "differ.",
        ),
    }
)


def link(one_way_ms, software_ms=SOFTWARE_MS):
    """The network between two machines; software time per hop is part of the delay."""
    up, down = (
        (ROOM_MBIT, ROOM_MBIT) if one_way_ms == SAME_ROOM_MS else (UPLINK_MBIT, DOWNLINK_MBIT)
    )
    return Link("real", (one_way_ms + software_ms) / 1000, up * MBIT, down * MBIT)


def group(tag, one_way_ms, software_ms=SOFTWARE_MS):
    key, count, _ = GROUPS[tag]
    return make_devices((key,) * count, link(one_way_ms, software_ms))


def staged(devices):
    """(devices, layers of each) for stage-level operators.

    A stage is then one operator, but the program on the real machine still starts nine per
    layer, so that one launch is charged for all of them (predictions.md, section 15.1).
    """
    share, extra = divmod(80, len(devices))
    layers = tuple(share + (i < extra) for i in range(len(devices)))
    changed = tuple(
        Device(replace(d.device_class, launch_s=9 * n * d.device_class.launch_s), d.link, d.site)
        for d, n in zip(devices, layers, strict=True)
    )
    return changed, layers


EQUAL_METRICS = [
    *studies.LOAD_METRICS,
    {
        "key": "requests_served",
        "label": "Requests in progress on the two computers",
        "unit": "",
        "better": "higher",
        "definition": "Requests actually served at once at the chosen load.",
    },
    {
        "key": "speedup",
        "label": "Sharing against two on their own",
        "unit": "×",
        "better": "higher",
        "definition": "Total speed of the sharing pair divided by that of the same two "
        "computers on their own. Above 1, sharing delivers more.",
    },
]


def lone(key, host_memory_GBps=None, cpu_TFLOPs=None):
    devices = make_devices((key,), link(30))
    if host_memory_GBps or cpu_TFLOPs:
        changed = real_devices.device_class(
            key, host_memory_GBps=host_memory_GBps, cpu_TFLOPs=cpu_TFLOPs
        )
        devices = tuple(Device(changed, d.link, d.site) for d in devices)
    return devices


def basis(devices):
    return {
        "kind": "public_benchmarks",
        "note": "Device speeds are worked out from published llama.cpp benchmarks. The network "
        "and the usable memory are assumed. None of it was measured by us.",
        "devices": sorted(set(devices)),
    }


def fact(label, value, unit="", basis_="assumed", note=None, sources=()):
    entry = {"label": label, "value": value, "unit": unit, "basis": basis_}
    if note:
        entry["note"] = note
    if sources:
        entry["sources"] = list(sources)
    return entry


FIXED = [
    fact("Model", "70B class, 80 layers, 38.5 GB of weights (4.5 bits per element)"),
    fact("Prompt", PROMPT, "tokens"),
    fact(
        "Link of each machine",
        "100 up, 300 down",
        "Mbit/s",
        "assumed",
        "Median fixed broadband in the United States, Ookla, November 2026: 326.84 Mbit/s down "
        "and 86.45 up. Our 300 down is near it; our 100 up is about 16 percent above it, which "
        "is somewhat in favour of sharing.",
        ("ookla-us",),
    ),
    fact("In the same room", "1 Gbit/s both ways, 0.2 ms one way"),
    fact(
        "Software time added to every hop",
        SOFTWARE_MS,
        "ms",
        "benchmark",
        "Two measurements on the same published llama.cpp cluster of four computers, with other "
        "software and links: 6.7 ms per hop with Vulkan over 2.5 Gbit/s Ethernet, 5.5 ms with "
        "ROCm over 5 Gbit/s. 7 ms is rounded "
        "up from the slower one, from a wired network in one place, and stands for everything "
        "that is not counted otherwise.",
        ("cluster",),
    ),
]

ASSUMPTIONS = [
    "Device speeds are effective figures worked out from published benchmarks of 7B and 8B "
    "models. "
    "Two checks against published 70B generation speeds differ. The method, calculated with "
    "formulas and not simulated, on 25 results it had not used, mostly of other hardware, was "
    "off by 9 percent on average and by 53 percent at worst. The simulator, run for 9 published "
    "results that no device figure was worked out from (three of them among the 25), was off by "
    "12 percent on average and by 54 percent at worst; the table of published measurements "
    "lists them.",
    "Usable memory: a Mac leaves 4 GiB (16 GB model) or 8 GiB to macOS with its graphics "
    "memory limit raised; a Jetson runs without a desktop; a desktop has 64 GB installed.",
    "A desktop's processor reaches 1.54 TFLOP/s and reads main memory at 64 GB/s: worked out "
    "from one public run of a Core Ultra 9 285K on a small model. The page does not name the "
    "memory kit.",
    "A lone desktop fills its graphics card with as many layers as fit. The sensitivity "
    "studies (Q1 to Q5) keep 2 GB free instead, so their lone-desktop figures are not directly "
    "comparable with these.",
    "The network is a fluid end-to-end model: a fixed one-way delay per hop plus bytes divided "
    "by access-link bandwidth, with a fixed software time per hop.",
    "Hidden states are sent with 16 bits per number, straight from one computer to the next. "
    "Petals sends 16 bits by default. llama.cpp sends 32 bits, which doubles the upload time, "
    "and passes everything between two helpers through the main computer; that is not "
    "simulated.",
]

LIMITATIONS = [
    "No real system was run by us. Published benchmarks come from different program versions.",
    "The simulator is optimistic about large batches: on two machines with published batched "
    "figures its time per step was 7 to 66 percent too short. Totals for many requests are "
    "upper bounds, more so the larger the batch.",
    "No price, power, failures or machines joining and leaving.",
    "Models that read only part of their weights for each token (mixture of experts) are not "
    "part of this study, and sharing one comes out differently: see question R4.",
]


def _meta(title, question, question_ids, points, charts, devices, *, metrics=None, extra=()):
    meta, points = studies.describe(
        title, question, question_ids, points, charts, (), metrics=metrics
    )
    meta.update(
        synthetic_hardware=False,
        hardware_basis=basis(devices),
        fixed=[*FIXED, *extra],
        assumptions=ASSUMPTIONS,
        limitations=LIMITATIONS,
    )
    changed = {"operator_launch_s": LAUNCH_COMPONENT, "network_latency_s": DELAY_COMPONENT}
    parts = []
    for part in meta["breakdown_components"]:
        parts.append(
            part | ({"definition": changed[part["key"]]} if part["key"] in changed else {})
        )
        if part["key"] == "network_latency_s":
            parts.append(SOFTWARE_COMPONENT)
    meta["breakdown_components"] = parts
    for point in points:
        software = 0 if point["series"].startswith("tp_ideal") else SOFTWARE_MS / 1000
        point["software_share"] = software / point["devices"][0].link.one_way_latency_s
    meta.pop("synthetic_note", None)
    return meta, points


def card_reserve(tag, mode, prompt=PROMPT):
    """Memory a lone desktop keeps free of weights for one request, as theorist assumes: the
    processor way fills the card with as many layers as fit, the re-reading way keeps room
    for the largest tensor being streamed plus its working memory."""
    model, output = calibration.STUDY, WORKLOAD["decode_steps"] + 1
    if mode == "spill":
        need = max(model.weight_tensor_bytes().values()) + calibration.P.working_bytes(
            model, model.layers, prompt_length=prompt, decode_steps=output - 1, batch=1
        )
        return math.ceil(need / 1e7) * 10_000_000
    name = f"RTX {tag} desktop"
    device = calibration.device(name)
    for kept in range(model.layers, 0, -1):
        if calibration.P.lone_round(
            model, device, calibration.HOST, calibration.bus(name), kept, 0,
            prompt_length=prompt, output_tokens=65, batch=1,
        )["fits"]:  # fmt: skip
            break
    usable = make_devices((CARDS[tag],), link(30))[0].device_class.usable_memory_bytes
    return int(usable - kept * layer_weight_bytes("70b"))


def one_request():
    points = []
    for tag, (key, _) in LARGE.items():
        points.append(studies.point(f"alone_{tag}", tag, {}, lone(key), workload=WORKLOAD))
    for tag, key in CARDS.items():
        for series, mode in (("cpu", "cpu_hybrid"), ("reread", "spill")):
            workload = {**WORKLOAD, "reserve_bytes": card_reserve(tag, mode)}
            points.append(
                studies.point(f"{series}_{tag}", f"{series}-{tag}", {}, lone(key), mode, workload)
            )
    for tag in GROUPS:
        for ms in DELAYS_MS:
            points.append(
                studies.point(
                    f"share_{tag}",
                    f"{tag}-{ms}ms",
                    {"one_way_latency_ms": ms},
                    group(tag, ms),
                    workload=WORKLOAD,
                )
            )
    for tag in TP_GROUPS:
        for series, software in (("tp", SOFTWARE_MS), ("tp_ideal", 0)):
            points.append(
                studies.point(
                    f"{series}_{tag}",
                    f"{series}-{tag}",
                    {"one_way_latency_ms": SAME_ROOM_MS},
                    group(tag, SAME_ROOM_MS, software),
                    "tp",
                    TP_WORKLOAD,
                )
            )
    small = [f"share_{t}" for t in SMALL_GROUPS] + [f"alone_{t}" for t in LARGE]
    large = (
        [f"share_{t}" for t in PAIRS] + [f"one_{t}" for t in CARDS] + ["alone_m5pro", "alone_strix"]
    )
    x = "one_way_latency_ms"
    every = [*[f"share_{t}" for t in PAIRS], *[f"one_{t}" for t in CARDS],
             *[f"alone_{t}" for t in LARGE], *[f"share_{t}" for t in SMALL_GROUPS]]  # fmt: skip
    charts = [
        {
            **studies.bars(
                "all-at-30", "Time per token at 30 ms: every set-up side by side", x, every
            ),
            "reading": "Shorter is better; fastest at the top. Two machines or more are 30 ms "
            "apart; a machine alone does not use the network." + FASTER_NOTE,
            "where": {x: 30},
        },
        studies.line(
            "token-small",
            "Time per token: small machines sharing, or one bigger machine",
            "Lower is better. A single machine has no network, so its line is flat." + ROOM_NOTE,
            "tpot_s",
            x,
            small,
        ),
        studies.line(
            "token-desktop",
            "Time per token: two desktops sharing, or one machine alone",
            "Lower is better." + FASTER_NOTE + ROOM_NOTE,
            "tpot_s",
            x,
            large,
        ),
        studies.line(
            "first-small",
            "Time to first token: small machines or one bigger machine",
            "Lower is better." + ROOM_NOTE,
            "ttft_s",
            x,
            small,
        ),
        studies.line(
            "first-desktop",
            "Time to first token: two desktops or one machine",
            "Lower is better." + FASTER_NOTE + ROOM_NOTE,
            "ttft_s",
            x,
            large,
        ),
        {
            **studies.bars(
                "lone-desktop",
                "One desktop: the rest on the processor, or re-read over PCIe",
                x,
                [f"{s}_{t}" for t in CARDS for s in ("cpu", "reread")],
            ),
            "where": {x: 30},
        },
        {
            **studies.bars(
                "tensor-parallel",
                "Splitting every layer across machines in one room",
                x,
                [
                    *[f"{s}_{t}" for t in TP_GROUPS for s in ("tp", "tp_ideal", "share")],
                    "alone_m5pro",
                ],
            ),
            "reading": "Shorter is better. Tensor parallel exchanges results twice per layer, "
            "so the software time of every exchange adds up; sharing by layers (pipeline) "
            "crosses the network once per machine and token.",
            "where": {x: SAME_ROOM_MS},
        },
    ]
    meta, points = _meta(
        "One request on real hardware",
        "On hardware you can buy, how long does one request take when several machines share a "
        "70B model, compared with one machine?",
        ["R1"],
        points,
        charts,
        [k for k, _, _ in GROUPS.values()] + [k for k, _ in LARGE.values()],
    )
    # Run once, drawn at every delay: a machine alone does not use the network.
    meta["repeat"] = {
        "variable": x,
        "values": list(DELAYS_MS),
        "series": [s for s in {p["series"] for p in points} if not s.startswith(("share", "tp"))]
        + [name for name, _ in FASTER],
    }
    meta["derived_faster"] = FASTER
    meta["series"] += [studies.series_entry(name) for name, _ in FASTER]
    meta["sort_series_at"] = {x: 30}
    meta["sort_series_then"] = (
        next(c for c in charts if c["id"] == "tensor-parallel")["series"],
        {x: SAME_ROOM_MS},
    )
    meta["assumptions"] = [*meta["assumptions"], NX_NOTE]
    meta["primary_baseline"] = "alone_m5pro"
    return meta, points


def host_memory():
    points = [
        studies.point(
            f"cpu_{tag}",
            f"cpu-{tag}-{rate}",
            {"host_memory_GBps": rate},
            lone(key, rate),
            "cpu_hybrid",
            {**WORKLOAD, "reserve_bytes": card_reserve(tag, "cpu_hybrid")},
        )
        for tag, key in CARDS.items()
        for rate in HOST_GBPS
    ]
    points += [
        studies.point(
            f"reread_{tag}",
            f"reread-{tag}-{rate}",
            {"host_memory_GBps": rate},
            lone(key, rate),
            "spill",
            {**WORKLOAD, "reserve_bytes": card_reserve(tag, "spill")},
        )
        for tag, key in CARDS.items()
        for rate in HOST_GBPS
    ]
    slow = ASSUMED_HOST["memory_GBps"]
    points += [
        studies.point(
            f"cpu_assumed_{tag}",
            f"cpu-assumed-{tag}",
            {"host_memory_GBps": slow},
            lone(key, slow, ASSUMED_HOST["cpu_TFLOPs"]),
            "cpu_hybrid",
            {**WORKLOAD, "reserve_bytes": card_reserve(tag, "cpu_hybrid")},
        )
        for tag, key in CARDS.items()
    ]
    x = "host_memory_GBps"
    series = [f"{s}_{t}" for s in ("one", "cpu_assumed") for t in CARDS]
    reading = (
        " Each desktop uses the faster of its two ways at every speed: the processor runs the "
        "layers that do not fit, or they are re-read over PCIe. The second wins only for the "
        "RTX 5090 at 50 GB/s, by less than 1 percent: there its bus is faster than the main "
        "memory, which limits the copy. The single points are the slower processor assumed "
        "before, processor way only."
    )
    charts = [
        studies.line(
            "token",
            "Time per token of one desktop against its main-memory speed",
            "Lower is better." + reading,
            "tpot_s",
            x,
            series,
        ),
        studies.line(
            "first", "Time to first token against main-memory speed",
            "Lower is better." + reading, "ttft_s", x, series,
        ),
    ]  # fmt: skip
    meta, points = _meta(
        "A lone desktop and its main-memory speed",
        "How much does a desktop's main-memory speed change what it does alone?",
        ["R1"],
        points,
        charts,
        list(CARDS.values()),
    )
    meta["derived_faster"] = FASTER
    meta["series"] += [studies.series_entry(name) for name, _ in FASTER]
    meta["primary_baseline"] = "one_4090"
    return meta, points


def many_requests():
    points, seen = [], set()
    for entry in json.loads(LOADS.read_text()):
        if entry.get("study") == "bus":
            continue
        kind, tag = entry["kind"], entry["setup"]
        output, ms = entry["output_tokens"], entry["one_way_latency_ms"]
        host = entry.get("host_memory_GBps")
        workload = {**LOAD_WORKLOAD, "decode_steps": output - 1}
        for batch, batches, kept_free in entry["loads"]:
            name = f"{kind}-{tag}-{ms}ms-o{output}-b{batch}-g{batches}"
            name += f"-h{host}" if host else ""
            if name in seen:
                continue
            seen.add(name)
            layers, series, extra = None, f"load_{tag}", {}
            if kind == "share":
                (devices, layers), mode, fused = staged(group(tag, ms)), "pipeline", True
                way = "pipeline across the machines"
            elif kind == "large":
                (devices, layers), mode, fused = staged(lone(LARGE[tag][0])), "pipeline", True
                way = "one machine holding the whole model"
            elif kind == "reread":
                devices, mode, fused = lone(CARDS[tag]), "spill", False
                way = "re-reading over PCIe"
            else:
                devices, mode, fused = lone(CARDS[tag], host), "cpu_hybrid", False
                series, way = f"load_cpu_{tag}", "the rest on the processor"
                extra = {"host_memory_GBps": host}
            made = studies.loaded(
                series,
                name,
                {
                    "one_way_latency_ms": ms,
                    "batch_size": batch,
                    "concurrent_requests": batch * batches,
                    **extra,
                },
                devices,
                batch,
                batches,
                mode=mode,
                fused=fused,
                workload=workload,
                reserve_bytes=kept_free,
            )
            made["way"] = way
            if mode in ("spill", "cpu_hybrid"):
                made["drop_trace"] = True
            points.append(made | ({"layers": layers} if layers else {}))
    small = [f"best_{t}" for t in SMALL_GROUPS] + [f"best_{t}" for t in LARGE]
    desktop = (
        [f"best_{t}" for t in PAIRS]
        + [f"apart_2x{t}" for t in CARDS]
        + [f"best_{t}" for t in CARDS]
        + ["best_m5pro"]
    )
    charts = equal_charts()
    for output in (65, 256):
        charts.append(
            {
                **studies.line(
                    f"total-all-{output}",
                    "Total speed at 30 ms with no limit on requests: every set-up side by side, "
                    f"{output} output tokens",
                    "Longer is better. The number of requests is not limited here, so each "
                    "set-up takes its own fastest load and serves a different number. The order "
                    "can therefore differ from the charts of how many times faster sharing is, "
                    "which give both sides the same limit on requests"
                    + UNLIMITED[output]
                    + " Two machines or more are 30 ms apart. Limits: first token within 30 s, 1 s "
                    "per token. A sharing pair holds several batches at once and a lone desktop "
                    "one. Larger batches are less trustworthy." + FASTER_NOTE,
                    "run_tokens_per_s",
                    "output_tokens",
                    list(dict.fromkeys(small + desktop)),
                ),
                "kind": "ranking",
                "where": {
                    "limit_level": "Tolerable",
                    "output_tokens": output,
                    "measure": "with prompts",
                    "batch_limit": "any",
                    "one_way_latency_ms": 30,
                    "host_memory_GBps": HOST_GBPS_MAIN,
                },
            }
        )
    for level, short in (("Tolerable", ""), ("Interactive", "-interactive")):
        limits = "first token within 30 s, 1 s per token"
        if level == "Interactive":
            limits = "first token within 10 s, 0.2 s per token"
        for output in (65, 256):
            for name, shown, title in (
                ("small", small, "small machines or one bigger machine"),
                ("desktop", desktop, "desktops sharing, apart or alone"),
            ):
                charts.append(
                    {
                        **studies.line(
                            f"total-{name}-{output}{short}",
                            f"Total speed, {title}, {output} output tokens ({level.lower()})",
                            f"Higher is better. Limits: {limits}. Zero: no tested load meets "
                            "them. Larger batches are less trustworthy."
                            + (BATCH_LIMIT_NOTE if name == "desktop" else ""),
                            "run_tokens_per_s",
                            "batch_limit",
                            shown,
                        ),
                        "where": {
                            "limit_level": level,
                            "output_tokens": output,
                            "measure": "with prompts",
                            "one_way_latency_ms": 30,
                            "host_memory_GBps": HOST_GBPS_MAIN,
                        },
                    }
                )
        charts.append(
            {
                **studies.line(
                    f"delay{short}",
                    f"Total speed of the sharing groups against distance ({level.lower()})",
                    "Higher is better. 65 output tokens, each group at its own best batch.",
                    "run_tokens_per_s",
                    "one_way_latency_ms",
                    [f"best_{t}" for t in GROUPS],
                ),
                "where": {
                    "limit_level": level,
                    "output_tokens": 65,
                    "measure": "with prompts",
                    "batch_limit": "any",
                    "host_memory_GBps": HOST_GBPS_MAIN,
                },
            }
        )
    for cap, among in (("any", "each at its own best batch"), ("8", "batches of at most 8")):
        charts.append(
            {
                **studies.line(
                    f"host-memory-{cap}",
                    f"Total speed against a desktop's main-memory speed, {among}",
                    "Higher is better. 65 output tokens, tolerable limits. "
                    f"{HOST_GBPS_MAIN} GB/s is the figure used everywhere else." + BATCH_LIMIT_NOTE,
                    "run_tokens_per_s",
                    "host_memory_GBps",
                    [f"best_{t}" for t in ("2x3090", "2x4090", "3090", "4090", "m5pro")]
                    + ["apart_2x3090", "apart_2x4090"],
                ),
                "where": {
                    "limit_level": "Tolerable",
                    "output_tokens": 65,
                    "measure": "with prompts",
                    "batch_limit": cap,
                    "one_way_latency_ms": 30,
                },
            }
        )
    meta, points = _meta(
        "Many requests on real hardware",
        "How many tokens per second in total can each set of machines deliver within the "
        "limits of each request?",
        ["R2"],
        points,
        charts,
        [k for k, _, _ in GROUPS.values()] + [k for k, _ in LARGE.values()] + list(CARDS.values()),
        metrics=EQUAL_METRICS,
    )
    meta["series"] += [
        studies.series_entry(s)
        for s in [f"best_{t}" for t in [*GROUPS, *LARGE, *CARDS]]
        + [f"{s}{t}" for t in CARDS for s in ("apart_2x", "eq_2x", "eq_apart_")]
    ]
    meta["variables"] += [
        studies.variable_entry(k)
        for k in ("limit_level", "measure", "batch_limit", "requests_limit")
    ]

    def sources(tag):
        return (f"load_{tag}", f"load_cpu_{tag}") if tag in CARDS else (f"load_{tag}",)

    meta["derived"] = [(f"best_{t}", sources(t)) for t in [*GROUPS, *LARGE, *CARDS]] + [
        (f"apart_2x{t}", sources(t)) for t in CARDS
    ]
    # A point belongs to every one of these that it does not contradict: a load that does
    # not use a desktop's main memory is the same at each of its speeds.
    # Away from the main speed the processor way was run at 65 output tokens only, and not
    # for the RTX 5090.
    main_place = {"one_way_latency_ms": 30, "host_memory_GBps": HOST_GBPS_MAIN}
    others = [
        {"one_way_latency_ms": 30, "host_memory_GBps": rate, "output_tokens": 65}
        for rate in HOST_GBPS
        if rate != HOST_GBPS_MAIN
    ]
    meta["derived_at"] = [
        main_place,
        *[place | {"except": ("best_5090", "apart_2x5090")} for place in others],
        {"one_way_latency_ms": 100, "host_memory_GBps": HOST_GBPS_MAIN},
    ]
    meta["metrics"] = [*meta["metrics"], *CALCULATED_METRICS]
    meta["derived_calculated"] = calculated_speedups()
    meta["derived_equal"] = {
        "pairs": [(f"eq_2x{t}", f"eq_apart_{t}", sources(f"2x{t}"), sources(t)) for t in CARDS],
        "limits": TOTALS,
        "places": [main_place, *[place | {"except": ("eq_2x5090",)} for place in others]],
    }
    meta["derived_caps"] = ("any", "16", "8")
    meta["derived_scale"] = {f"apart_2x{t}": 2 for t in CARDS}
    meta["assumptions"] = [
        *meta["assumptions"],
        "All requests arrive at once and no more follow. A group's loads were chosen around "
        "an analytical prediction of its best one, so a best is the best of the tested loads.",
        "A desktop on its own serves one batch at a time, by whichever way is faster: "
        "re-reading over PCIe or running the rest on its processor.",
        "Two on their own are one simulated desktop with half of the requests, doubled.",
        "The total speed counts the tokens of the answers only, over a time that includes "
        "reading the prompts.",
        NX_NOTE.split(" Scaling", 1)[0],
    ]
    meta["primary_baseline"] = "best_m5pro"
    return meta, points


def wide_titles(charts, points):
    """Titles of the charts of r2-wide-states that state the result of the two pairs of two
    RTX 4090, with every number taken from the points."""
    found = {}
    for point in points:
        x = point["x"]
        if point["series"].startswith("eq_") and x.get("measure") == "with prompts":
            found[
                point["series"], x["output_tokens"], x["one_way_latency_ms"], x["requests_limit"]
            ] = {
                key: point["metrics"][key]["mean"]
                for key in ("speedup", "run_tokens_per_s", "requests_served")
                if key in point["metrics"]
            }

    def figure(series, output, ms, limit, key):
        return found[series, output, ms, limit][key]

    def gains(bits, output, ms, limits):
        return [figure(f"eq_2x4090_w{bits}", output, ms, n, "speedup") for n in limits]

    for chart in charts:
        kind, *rest = chart["id"].split("-")
        output, room = int(rest[0]), len(rest) > 1
        ms = WIDE_ROOM_MS if room else 30
        few = [n for n in TOTALS if n <= 64]
        slim = f"{output}-token answers" + (", in one room" if room else ", 30 ms apart")
        if kind == "gain" and not room:
            g16, g32 = gains(16, output, ms, few), gains(32, output, ms, few)
            text = (
                f"With 32 bits two RTX 4090 gain {min(g32):.1f} to {max(g32):.1f} times instead "
                f"of {min(g16):.1f} to {max(g16):.1f}"
            )
            if g32[-1] < 1:
                text += f", and nothing at {few[-1]} requests"
            chart["title"] = f"{text} ({slim}, at most {few[-1]} requests)"
        elif kind == "gain":
            g16, g32 = gains(16, output, ms, TOTALS), gains(32, output, ms, TOTALS)
            lost = [1 - b / a for a, b in zip(g16, g32, strict=True)]
            chart["title"] = (
                f"In one room 32 bits cost two RTX 4090 only {min(lost):.1%} to {max(lost):.1%} "
                f"of their gain ({slim})"
            )
        elif kind == "total":
            n = few[-1]
            t16, t32 = (
                figure(f"eq_2x4090_w{b}", output, ms, n, "run_tokens_per_s") for b in (16, 32)
            )
            alone = figure("eq_apart_4090", output, ms, n, "run_tokens_per_s")
            chart["title"] = (
                f"At most {n} requests two RTX 4090 sharing deliver {t16:.0f} tokens/s with 16 "
                f"bits and {t32:.0f} with 32; on their own {alone:.0f} ({slim})"
            )
        elif kind == "served":
            n = TOTALS[-1]
            s16, s32 = (
                figure(f"eq_2x4090_w{b}", output, ms, n, "requests_served") for b in (16, 32)
            )
            chart["title"] = (
                f"Among the tested loads, two RTX 4090 serve {s32:.0f} requests at once with 32 "
                f"bits when {n} are allowed, {s16:.0f} with 16 bits ({slim})"
            )


WIDE_LOADS = Path(__file__).with_name("wide_states_loads.json")
WIDE_ROOM_MS = SAME_ROOM_MS
WIDE_COMMAND = "uv run python experiments/run_wide_states.py"


def wide_states():
    """R2 again with the intermediate results sent with 16 and with 32 bits per number: how the
    gain of two sharing desktops over the same two on their own changes. The loads are those
    that the search of experiments/run_wide_states.py found, and their neighbours."""
    points, seen = [], set()
    found = json.loads(WIDE_LOADS.read_text())
    for pair, delays in found.items():
        tag = pair.removeprefix("2x")
        for ms_text, outputs in delays.items():
            ms = float(ms_text) if "." in ms_text else int(ms_text)
            for output_text, widths in outputs.items():
                output = int(output_text)
                for bits_text, loads in widths.items():
                    bits = int(bits_text)
                    workload = {**LOAD_WORKLOAD, "decode_steps": output - 1}
                    if bits != 16:
                        workload["hidden_bits"] = bits
                    for batch, batches in loads:
                        devices, layers = staged(group(pair, ms))
                        made = studies.loaded(
                            f"load_2x{tag}_w{bits}",
                            f"share-{pair}-{ms}ms-o{output}-b{batch}-g{batches}-w{bits}",
                            {
                                "one_way_latency_ms": ms,
                                "batch_size": batch,
                                "concurrent_requests": batch * batches,
                                "hidden_bits": bits,
                            },
                            devices,
                            batch,
                            batches,
                            mode="pipeline",
                            fused=True,
                            workload=workload,
                        )
                        made["layers"] = layers
                        made["way"] = "pipeline across the machines"
                        points.append(made)
    # Two desktops on their own send nothing between them, so they are the same at every
    # delay and every width: the loads of the saved R2 study, under the same names so that its runs
    # can be taken instead of simulated again (run_study.py --reuse-from), with no delay named,
    # belong to every place.
    for entry in json.loads(LOADS.read_text()):
        kind, tag = entry["kind"], entry["setup"]
        host = entry.get("host_memory_GBps")
        if (
            kind not in ("reread", "cpu")
            or entry.get("study") == "bus"
            or host not in (None, HOST_GBPS_MAIN)
        ):
            continue
        output = entry["output_tokens"]
        for batch, batches, kept_free in entry["loads"]:
            name = f"{kind}-{tag}-30ms-o{output}-b{batch}-g{batches}"
            name += f"-h{host}" if host else ""
            if name in seen:
                continue
            seen.add(name)
            if kind == "reread":
                devices, mode, series, extra = lone(CARDS[tag]), "spill", f"load_{tag}", {}
            else:
                devices, mode = lone(CARDS[tag], host), "cpu_hybrid"
                series, extra = f"load_cpu_{tag}", {"host_memory_GBps": host}
            made = studies.loaded(
                series,
                name,
                {"batch_size": batch, "concurrent_requests": batch * batches, **extra},
                devices,
                batch,
                batches,
                mode=mode,
                fused=False,
                workload={**LOAD_WORKLOAD, "decode_steps": output - 1},
                reserve_bytes=kept_free,
            )
            made["way"] = (
                "re-reading over PCIe" if kind == "reread" else "the rest on the processor"
            )
            made["drop_trace"] = True
            points.append(made)
    where = {
        "limit_level": "Tolerable",
        "measure": "with prompts",
        "host_memory_GBps": HOST_GBPS_MAIN,
    }
    shared = lambda tags: [f"eq_2x{t}_w{b}" for t in tags for b in WIDTHS]  # noqa: E731
    both = ("3090", "4090", "5090")
    charts = []
    for output in (65, 256):
        for place, tags, short, how in (
            (30, both, "", "30 ms apart"),
            (WIDE_ROOM_MS, ("4090",), "-room", "in one room"),
        ):
            for cid, key, title, reading, series, more in (
                (
                    "gain",
                    "speedup",
                    "Two desktops sharing against the same two on their own",
                    "Above the line sharing delivers more. At most this many requests on the two "
                    "computers together; each set-up picks its fastest load within that.",
                    shared(tags),
                    {"reference_lines": EQUALLY_FAST},
                ),
                (
                    "total",
                    "run_tokens_per_s",
                    "Total speed of two desktops sharing, and on their own",
                    "Higher is better. At most this many requests on the two computers together.",
                    shared(tags) + [f"eq_apart_{t}" for t in tags],
                    {},
                ),
                (
                    "served",
                    "requests_served",
                    "Requests actually served at once",
                    "What each set-up chose within the limit.",
                    shared(tags) + [f"eq_apart_{t}" for t in tags],
                    {},
                ),
            ):
                if short and cid == "served":
                    continue
                charts.append(
                    {
                        **studies.line(
                            f"{cid}-{output}{short}",
                            f"{title}, {output} output tokens, {how}",
                            reading,
                            key,
                            "requests_limit",
                            series,
                            x_scale="log",
                        ),
                        "where": {**where, "output_tokens": output, "one_way_latency_ms": place},
                        **more,
                    }
                )
    meta, points = _meta(
        "Many requests, intermediate results sent with 16 or 32 bits",
        "Does it change how much two desktops gain from sharing a model if the intermediate "
        "results that one computer hands to the next are sent with 32 bits instead of 16?",
        ["R2"],
        points,
        charts,
        [k for k in (GROUPS["2x3090"][0], GROUPS["2x4090"][0], GROUPS["2x5090"][0])],
        metrics=EQUAL_METRICS,
        extra=(
            fact(
                "Intermediate results (hidden states)",
                "16 bits per number in the main case, 32 bits in the second",
                "",
                "assumed",
                "The numbers that one computer hands to the next: one vector of 8192 numbers "
                "for every token of every request. Petals sends 16 bits by default; llama.cpp "
                "sends 32 bits, which doubles the upload time. Only the bytes of these transfers "
                "differ between the two cases; weights, cache, kernels and network are the same.",
            ),
        ),
    )
    meta["series"] += [
        studies.series_entry(s)
        for s in [f"eq_2x{t}_w{b}" for t in both for b in WIDTHS] + [f"eq_apart_{t}" for t in both]
    ]
    meta["variables"] += [
        studies.variable_entry(k)
        for k in ("limit_level", "measure", "requests_limit")
        if k not in {v["key"] for v in meta["variables"]}
    ]

    def lone_sources(tag):
        return (f"load_{tag}", f"load_cpu_{tag}")

    main_place = {"one_way_latency_ms": 30, "host_memory_GBps": HOST_GBPS_MAIN}
    room_place = {"one_way_latency_ms": WIDE_ROOM_MS, "host_memory_GBps": HOST_GBPS_MAIN}
    meta["derived_equal"] = {
        "pairs": [
            (f"eq_2x{t}_w{b}", f"eq_apart_{t}", (f"load_2x{t}_w{b}",), lone_sources(t))
            for t in both
            for b in WIDTHS
        ],
        "limits": TOTALS,
        "places": [main_place, room_place],
    }
    meta["assumptions"] = [
        *meta["assumptions"],
        "All requests arrive at once and no more follow, with a 256-token prompt. A best load "
        "is the best of the loads tested: those found by a search over batch sizes and numbers "
        f"of batches ({WIDE_COMMAND} r2), and their neighbours.",
        "Two on their own are one simulated desktop with half of the requests, doubled, exactly "
        "as in the study of many requests. They send nothing between them, so their figures do "
        "not depend on the width.",
        "In one room the link is 1 Gbit/s both ways and 0.2 ms; elsewhere 100 up, 300 down and "
        "30 ms one way. Only the RTX 4090 pair was run in one room.",
        "With 32 bits the copy between graphics card and main memory on both sides is doubled "
        "too; the memory held stays that of 16 bits.",
    ]
    meta["limitations"] = [
        *meta["limitations"],
        "No run at 100 ms and none for the interactive limits: those are at 16 bits in the "
        "study of many requests.",
    ]
    meta["primary_baseline"] = None
    meta["retitle"] = wide_titles
    return meta, points


def long_prompt():
    points = []
    x = "prompt_tokens"
    for prompt in (PROMPT, LONG_PROMPT):
        workload = {**WORKLOAD, "prompt_length": prompt}
        for tag, (key, _) in LARGE.items():
            points.append(
                studies.point(
                    f"alone_{tag}", f"{tag}-p{prompt}", {x: prompt}, lone(key), workload=workload
                )
            )
        for tag, key in CARDS.items():
            for series, mode in (("cpu", "cpu_hybrid"), ("reread", "spill")):
                kept = card_reserve(tag, mode, prompt)
                points.append(
                    studies.point(
                        f"{series}_{tag}",
                        f"{series}-{tag}-p{prompt}",
                        {x: prompt},
                        lone(key),
                        mode,
                        {**workload, "reserve_bytes": kept},
                    )
                )
        for tag in GROUPS:
            points.append(
                studies.point(
                    f"share_{tag}",
                    f"{tag}-p{prompt}",
                    {x: prompt},
                    group(tag, 30),
                    workload=workload,
                )
            )
    small = [f"share_{t}" for t in SMALL_GROUPS] + [f"alone_{t}" for t in LARGE]
    large = [f"share_{t}" for t in PAIRS] + [f"one_{t}" for t in CARDS] + ["alone_m5pro"]
    charts = [
        studies.line(
            f"{metric}-{name}",
            f"{title} against prompt length, {who}",
            "Lower is better. 30 ms one way." + (FASTER_NOTE if name == "desktop" else ""),
            key,
            x,
            shown,
        )
        for metric, key, title in (
            ("first", "ttft_s", "Time to first token"),
            ("token", "tpot_s", "Time per token"),
        )
        for name, shown, who in (
            ("small", small, "small machines or one bigger machine"),
            ("desktop", large, "desktops"),
        )
    ]
    meta, points = _meta(
        "A longer prompt",
        "Does a 1024-token prompt change which set-up is faster for one request?",
        ["R1"],
        points,
        charts,
        [k for k, _, _ in GROUPS.values()] + [k for k, _ in LARGE.values()],
    )
    meta["fixed"] = [f for f in meta["fixed"] if f["label"] != "Prompt"]
    meta["assumptions"] = [*meta["assumptions"], NX_NOTE]
    meta["derived_faster"] = FASTER
    meta["series"] += [studies.series_entry(name) for name, _ in FASTER]
    meta["primary_baseline"] = "alone_m5pro"
    return meta, points


def larger_model():
    points = []
    x = "one_way_latency_ms"
    workload = {**WORKLOAD, "model": "405b"}
    for tag, (key, count, _) in LARGER_GROUPS.items():
        for ms in DELAYS_MS:
            devices = make_devices((key,) * count, link(ms))
            share, extra = divmod(126, count)
            made = studies.point(
                f"larger_{tag}", f"{tag}-{ms}ms", {x: ms}, devices, workload=workload
            )
            made["layers"] = tuple(share + (i < extra) for i in range(count))
            points.append(made)
    series = [f"larger_{t}" for t in LARGER_GROUPS]
    charts = [
        studies.line(
            "token",
            "Time per token of a 405B model shared between machines",
            "Lower is better. None of these machines can hold the model alone." + ROOM_NOTE,
            "tpot_s",
            x,
            series,
        ),
        studies.line(
            "first", "Time to first token", "Lower is better." + ROOM_NOTE, "ttft_s", x, series
        ),
    ]
    meta, points = _meta(
        "A model that no single machine holds",
        "Are several machines worth it for a model none of them can hold?",
        ["R3"],
        points,
        charts,
        [k for k, _, _ in LARGER_GROUPS.values()],
    )
    meta["fixed"] = [
        fact("Model", "405B class, 126 layers, 226 GB of weights (4.5 bits per element)"),
        *meta["fixed"][1:],
    ]
    meta["limitations"] = [
        *meta["limitations"],
        "Published results for this size are slower than the simulation: four Framework "
        "Desktops reach 0.70 token/s where 0.86 is predicted, one M3 Ultra 1.96 where 2.57 "
        "is. Read these times as optimistic by 20 to 30 percent.",
        "Published model files of this size at this quantization (Q4_K_M) are 243 to 246 GB, 8 "
        "to 9 percent more than the 226 GB assumed here, so there is that much more to read: a "
        "further optimism.",
        "Their prompts were read far more slowly than simulated: 4.0 to 4.6 token/s on the four "
        "Framework Desktops against 16.5, and 13.7 on the M3 Ultra against 24.5. Read the time "
        "to first token here as a lower bound.",
    ]
    # None of the set-ups is a baseline: no single machine holds this model.
    meta.pop("primary_baseline", None)
    return meta, points


# Per card: factor at 4 and at 8 requests at once, then the example's lone and shared speeds
# and gain (RTX 4090 pair, 65 output tokens, at most 16 requests; limited_load in
# docs/theory/calibration.py, factors in predictions.md, section 15.7).
SLOWED = {
    "3090": ("1.7", "2.6", "11.7", "59.1", "2.52"),
    "3060": ("1.8", "2.9", "11.5", "57.3", "2.48"),
}
CALCULATED_METRICS = [
    {
        "key": f"speedup_slowed_{card}",
        "label": f"Sharing gain with big batches slowed as on an RTX {card} (calculated)",
        "unit": "×",
        "better": "higher",
        "definition": "Calculated with formulas, not simulated. A published llama.cpp "
        "benchmark of a small model (Phi-4 mini) shows that a step of several requests takes "
        "longer than the simulator assumes, so every step after the prompt is lengthened by "
        f"its factors. On an RTX {card}: {at_4} times for 4 requests at once, {at_8} times "
        "for 8. On the desktop processor (Core Ultra 9 285K): 1.7 and 2.2. Using them for "
        "the 70B model is an assumption. Re-reading over PCIe and the network are not "
        "lengthened. The gain can rise because a desktop on its own runs larger batches than "
        "a sharing pair and so loses more. Example, two RTX 4090, 65 output tokens, at most "
        f"16 requests: the two on their own fall from 24.2 to {alone} token/s each and now "
        "serve 14 requests (batches of 7); the pair falls only from 70.7 to "
        f"{pair} with 16 (four batches of 4). So the gain goes from 1.46 to {gain}.",
    }
    for card, (at_4, at_8, alone, pair, gain) in SLOWED.items()
]


def calculated_speedups():
    """The theorist's table: {(series, output tokens, limit): {metric: gain}}."""
    out = {"at": {"one_way_latency_ms": 30, "host_memory_GBps": HOST_GBPS_MAIN}}
    card = output = None
    for line in CALCULATED.read_text().splitlines():
        if found := re.match(r"\s+RTX (\d{4}) desktop, (\d+) out", line):
            card, output = found[1], int(found[2])
        elif card and (found := re.match(r"\s+at most (\d+) requests: (.*?)\|\|", line)):
            cells = [float(c.split()[0]) for c in found[2].split("|")]
            out[f"eq_2x{card}", output, int(found[1])] = {
                "speedup_slowed_3090": cells[1],
                "speedup_slowed_3060": cells[2],
            }
    return out


def bus_speed():
    points, seen = [], set()
    x = "pcie_GBps"
    for entry in json.loads(LOADS.read_text()):
        if entry.get("study") != "bus":
            continue
        kind, tag, output = entry["kind"], entry["setup"], entry["output_tokens"]
        rate = entry[x]
        workload = {**LOAD_WORKLOAD, "decode_steps": output - 1}

        def with_bus(devices, rate=rate):
            return tuple(
                Device(replace(d.device_class, pcie_Bps=rate * 1e9), d.link, d.site)
                for d in devices
            )

        for batch, batches, kept_free in entry["loads"]:
            name = f"{kind}-{tag}-o{output}-b{batch}-g{batches}-pcie{rate}"
            if name in seen:
                continue
            seen.add(name)
            if kind == "share":
                devices, layers = staged(with_bus(group(tag, 30)))
                mode, fused, series = "pipeline", True, f"load_{tag}"
            else:
                devices = with_bus(lone(CARDS[tag]))
                mode, fused, layers = ("spill" if kind == "reread" else "cpu_hybrid"), False, None
                series = f"load_{tag}" if kind == "reread" else f"load_cpu_{tag}"
            made = studies.loaded(
                series,
                name,
                {x: rate, "batch_size": batch, "concurrent_requests": batch * batches},
                devices,
                batch,
                batches,
                mode=mode,
                fused=fused,
                workload=workload,
                reserve_bytes=kept_free,
            )
            if mode != "pipeline":
                made["drop_trace"] = True
            points.append(made | ({"layers": layers} if layers else {}))
    limits = sorted({e["total_requests"] for e in json.loads(LOADS.read_text())
                     if e.get("study") == "bus"})  # fmt: skip
    charts = [
        {
            **studies.line(
                f"{metric}-{output}",
                f"{title}, {output} output tokens",
                reading,
                key,
                x,
                ["eq_2x4090", "eq_apart_4090"] if key == "run_tokens_per_s" else ["eq_2x4090"],
            ),
            "where": {"output_tokens": output, "requests_limit": max(limits),
                      "measure": "with prompts"},
            "x_scale": "category",
            "reference_lines": EQUALLY_FAST if key == "speedup" else [],
        }
        for output in (65, 256)
        for metric, key, title, reading in (
            ("total", "run_tokens_per_s", "Total speed against PCIe speed",
             "Higher is better. Each set-up at its best load for that speed."),
            ("speedup", "speedup", "Sharing against two on their own, by PCIe speed",
             "Each set-up at its best load for that speed."),
        )
    ]  # fmt: skip
    meta, points = _meta(
        "A faster PCIe link",
        "Does it matter whether the desktop's PCIe link moves 24 or 26 GB/s?",
        ["R2"],
        points,
        charts,
        ["rtx4090"],
        metrics=EQUAL_METRICS,
    )
    meta["series"] += [studies.series_entry(s) for s in ("eq_2x4090", "eq_apart_4090")]
    meta["variables"] += [
        studies.variable_entry(k)
        for k in ("limit_level", "measure", "requests_limit", "output_tokens")
        if k not in [v["key"] for v in meta["variables"]]
    ]
    meta["derived_equal"] = {
        "pairs": [("eq_2x4090", "eq_apart_4090", ("load_2x4090",),
                   ("load_4090", "load_cpu_4090"))],
        "limits": limits,
        "places": [{x: rate} for rate in BUS_GBPS],
    }  # fmt: skip
    meta["primary_baseline"] = "eq_apart_4090"
    return meta, points


def equal_charts():
    """Sharing against two on their own with the same limit on requests: the main comparison."""
    x, charts = "requests_limit", []
    shared = [f"eq_2x{t}" for t in CARDS]
    every = [f"{s}{t}" for t in CARDS for s in ("eq_2x", "eq_apart_")]
    where = {
        "limit_level": "Tolerable",
        "measure": "with prompts",
        "one_way_latency_ms": 30,
        "host_memory_GBps": HOST_GBPS_MAIN,
    }
    limit = (
        "At most this many requests on the two computers together; each set-up picks its "
        "fastest load within that, so they may serve different numbers."
    )
    for output in (65, 256):
        for cid, key, title, reading, series in (
            (
                "speedup",
                "speedup",
                "Two desktops sharing against the same two on their own",
                limit,
                shared,
            ),
            (
                "equal",
                "run_tokens_per_s",
                "Total speed of two desktops, sharing or on their own",
                "Higher is better. " + limit,
                every,
            ),
            (
                "served",
                "requests_served",
                "Requests actually served at once",
                "What each set-up chose within the limit.",
                every,
            ),
        ):
            charts.append(
                {
                    **studies.line(
                        f"{cid}-{output}",
                        f"{title}, {output} output tokens",
                        reading,
                        key,
                        x,
                        series,
                        x_scale="log",
                    ),
                    "where": {**where, "output_tokens": output},
                    "reference_lines": EQUALLY_FAST if cid == "speedup" else [],
                }
            )
    charts.append(
        {
            **studies.line(
                "speedup-host-memory",
                "Sharing against two on their own, by a desktop's main-memory speed",
                "At most 8 requests on the two computers, 65 output tokens.",
                "speedup",
                "host_memory_GBps",
                ["eq_2x3090", "eq_2x4090"],
            ),
            "where": {
                "limit_level": "Tolerable",
                "measure": "with prompts",
                "one_way_latency_ms": 30,
                "output_tokens": 65,
                "requests_limit": 8,
            },
            "reference_lines": EQUALLY_FAST,
        }
    )
    return charts


BATCH_LIMIT_NOTE = (
    " A sharing pair holds several batches at once and a lone desktop one, so a batch limit "
    "favours sharing. The charts with a limit on requests give both sides the same limit, but "
    "the numbers actually served can differ: see the charts of requests served."
)

STUDIES = {
    "r1-one-request": one_request,
    "r1-long-prompt": long_prompt,
    "r1-larger-model": larger_model,
    "r2-bus-speed": bus_speed,
    "r1-host-memory": host_memory,
    "r2-many-requests": many_requests,
    "r2-wide-states": wide_states,
}
studies.STUDIES.update(STUDIES)
