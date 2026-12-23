"""R6: computers in one home. The pilot of the study of the links between them.

    uv run python experiments/run_study.py r6-pilot

Four Mac mini M5 Pro 64 GB share Qwen3-235B and answer one request, over 1 Gbit/s Ethernet,
10 Gbit/s Ethernet and Thunderbolt 5. Each link is used three ways: a chain of layer blocks
with llama.cpp's software delay, the same chain with MLX's delay, and a tensor split (every
layer divided over the four) with MLX's delay. llama.cpp has no direct memory access on
macOS, so it uses Thunderbolt 5 as a network. Two more runs hold the graphics unit while the
software works. The links come from experiments/link_sources.json; the analytical values and
the maps over any delay and rate from docs/theory/home_links.py.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

from distributed_llm_simulation.workloads.transformer import (
    TransformerConfig,
    TransformerWorkloadBuilder,
)
from experiments import moe_studies, studies
from experiments import real_studies as R
from experiments.scenarios import (
    LINK_SOURCES,
    compute_id,
    make_devices,
    named_link,
    pool_ids,
)
from experiments.workloads import MODELS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "theory"))

import home_links as theory  # noqa: E402

MODEL, TAG, COUNT = "qwen3-235b", "m5pro", 4
# With one request nothing is random and every token costs about the same: 8 further tokens
# give the time per token, and a tensor split of 64 would fill gigabytes of trace.
PROMPT, STEPS = moe_studies.PROMPT, 8
CONTEXT = PROMPT + STEPS // 2
X = "link"

# series: (program, how the model is split, the graphics unit waits for the software)
WAYS = {
    "layers_llamacpp": ("llama.cpp", "layers", False),
    "layers_mlx": ("mlx", "layers", False),
    "tensor_mlx": ("mlx", "tensor", False),
    "tensor_mlx_waits": ("mlx", "tensor", True),
}
# The links of each series. tb5_rdma is direct memory access over the Thunderbolt 5 cable,
# tb5_tcp the same cable as a network.
LINKS = {
    "layers_llamacpp": ("eth1", "eth10", "tb5_tcp"),
    "layers_mlx": ("eth1", "eth10", "tb5_rdma"),
    "tensor_mlx": ("eth1", "eth10", "tb5_rdma"),
    "tensor_mlx_waits": ("eth10", "tb5_rdma"),
}
ORDER = ("eth1", "eth10", "tb5_tcp", "tb5_rdma")
# A ring run of the tensor split writes about 600 MB: only the figures are kept of these.
KEPT_TENSOR = ("tensor_mlx", "tb5_rdma")

SERIES = {
    "layers_llamacpp": (
        "Chain of layer blocks, llama.cpp",
        "baseline",
        None,
        "Each of the four computers holds a quarter of the layers and passes the result on; "
        "the software delay is llama.cpp's on Macs, 3 ms for each message.",
    ),
    "layers_mlx": (
        "Chain of layer blocks, MLX",
        "candidate",
        None,
        "The same chain with the delay measured for one MLX message, 0.02 to 0.2 ms with the wire.",
    ),
    "tensor_mlx": (
        "Tensor split, MLX",
        "candidate",
        None,
        "All four computers compute a quarter of every layer at the same time and add their "
        "results up twice in each layer: all to all where a cable joins every pair with direct "
        "memory access, around a ring where the link is used as a network.",
    ),
    "tensor_mlx_waits": (
        "Tensor split, MLX, graphics unit waits",
        "control",
        None,
        "As the tensor split, but the graphics unit of the sender and of the receiver is held "
        "during the program's part of the delay.",
    ),
}
COMPONENTS = [
    {
        "key": "compute_s",
        "label": "Computing",
        "definition": "Some computer is reading weights, calculating or starting an operator.",
    },
    {
        "key": "link_s",
        "label": "Link",
        "definition": "Only waiting for the wire: its delay and the bytes on it.",
    },
    {
        "key": "software_s",
        "label": "Software",
        "definition": "Only waiting for the time the program adds to each message.",
    },
    {
        "key": "link_software_s",
        "label": "The link and the program together",
        "definition": "Only waiting for messages of MLX, whose delay was measured with the "
        "program and the wire in one figure.",
    },
]

ASSUMPTIONS = [
    "Device speeds are effective figures from published llama.cpp benchmarks; MLX is given the "
    "same speeds.",
    "Delays and rates are the main values of experiments/link_sources.json; none was measured "
    "by us. One wire delay of 0.15 ms is used for every Ethernet speed and for Thunderbolt "
    "used as a network: half of a ping round trip on an idle link, which includes waking a "
    "sleeping processor. Under steady traffic it is probably lower, down to 0.04 ms.",
    "MLX over a network was measured on 10 Gbit/s Ethernet only (210.9 us a message); on the "
    "other network links it is assumed to add the same 61 us to the wire delay.",
    "Messages on one port or cable go one after the other. The link is the computers' own: no "
    "other traffic.",
    "Every computer starts each of the 9 operators of a layer of its own when it computes a "
    "part of it, so a tensor split pays the same start-up time as a chain.",
]
LIMITATIONS = [
    "One request: nothing is batched or queued, and nothing is random.",
    "A pilot with one set of computers and three links, not the study.",
    "No failures, no computers joining or leaving, no heat or power limits.",
]


def link_names():
    catalogue = json.loads(LINK_SOURCES.read_text())
    return {e["id"]: e["short_name"] for e in catalogue["links"]}


def devices_for(way, link_id, layers, offload):
    program, split, waits = WAYS[way]
    link = named_link(link_id, program, "Macs", graphics_waits=waits)
    name = moe_studies.MACHINES[TAG][0]
    if split == "layers":
        return moe_studies.staged_launch(make_devices((name,) * COUNT, link), layers, offload)
    # One stage of COUNT computers: 2 L + 1 operators a step instead of one, which together
    # bill the start-up time of the 9 operators of a layer, as the chain does.
    count = MODELS[MODEL]["layers"]
    return tuple(
        replace(
            d,
            device_class=replace(
                d.device_class, launch_s=9 * count * d.device_class.launch_s / (2 * count + 1)
            ),
        )
        for d in make_devices((name,) * COUNT, link)
    )


def tensor_workload(devices, *, model, prompt_length, decode_steps, fuse_stages, exchange):
    config = TransformerConfig(
        **MODELS[model],
        prompt_length=prompt_length,
        decode_steps=decode_steps,
        fuse_stages=fuse_stages,
    )
    workload, plan = TransformerWorkloadBuilder(config).build(
        stages=(tuple(compute_id(i) for i in range(len(devices))),),
        pools=(tuple(pool_ids(i, d)[0] for i, d in enumerate(devices)),),
        exchange=exchange,
    )
    held = dict.fromkeys(range(len(devices)), 0)
    for tensor in workload.tensors:
        if tensor.id.startswith("weights/stage0/rank"):
            held[int(tensor.id.rsplit("rank", 1)[1])] += tensor.storage_bytes
    room = devices[0].device_class.usable_memory_bytes
    if max(held.values()) >= room:
        raise ValueError(f"the weights of one computer, {max(held.values())}, exceed {room}")
    return workload, plan


def points():
    layers, offload, _ = moe_studies.placement(MODEL, TAG, COUNT)
    names = link_names()
    out = []
    for way, (_, split, _) in WAYS.items():
        for link_id in LINKS[way]:
            workload = {
                "model": MODEL,
                "prompt_length": PROMPT,
                "decode_steps": STEPS,
                "fuse_stages": True,
            }
            if split == "tensor":
                workload["exchange"] = "direct" if link_id == "tb5_rdma" else "ring"
            point = studies.point(
                way,
                f"{way}-{link_id}",
                {X: names[link_id]},
                devices_for(way, link_id, layers, offload),
                "moe" if split == "layers" else "moe_tensor",
                workload,
                home={"way": way, "link": link_id},
            )
            if split == "layers":
                point.update(layers=layers, offload=offload)
            elif (way, link_id) != KEPT_TENSOR:
                point["drop_trace"] = True
            out.append(point)
    return out


def predict(point):
    """theorist's formulas for the point; {} where there is none."""
    way, link_id = point["home"]["way"], point["home"]["link"]
    program, split, waits = WAYS[way]
    if waits or link_id not in theory.CASES:
        return {}
    link = theory.CASES[link_id]["main"]
    name = theory.U.PRO
    model, device = theory.QWEN, theory.M.device(name)
    if split == "tensor":
        first = theory.tensor(model, device, COUNT, link, seq=PROMPT, context=PROMPT)[0]
        token = theory.tensor(model, device, COUNT, link, context=CONTEXT)[0]
    else:
        added = theory.llama_extra(name) if program == "llama.cpp" else 0.0
        first = theory.chain(model, device, COUNT, link, seq=PROMPT, context=PROMPT, added=added)[0]
        token = theory.chain(model, device, COUNT, link, context=CONTEXT, added=added)[0]
    return {"ttft_s": first, "tpot_s": token, "user_tokens_per_s": 1 / token}


def regroup(point, summary):
    """The speed under the name the limits use, and the parts of a token's time for R6."""
    # One request: what its user receives is the decode speed.
    summary["metrics"]["user_tokens_per_s"] = summary["metrics"]["decode_tokens_per_s"]
    parts = summary["breakdown"]
    if not parts:
        return
    program, _, waits = WAYS[point["home"]["way"]]
    link = point["devices"][0].link
    delay, transfer = parts.pop("network_latency_s"), parts.pop("network_transfer_s")
    # With a waiting graphics unit the software is paid in copy steps, not in the delay.
    held = parts.pop("host_copy_s") if waits else 0.0
    compute = sum(parts.values())
    if program == "mlx":
        out = {"compute_s": compute, "link_software_s": delay + transfer + held}
    else:
        share = 0.0 if waits else link.software_delay_s / link.one_way_latency_s
        out = {
            "compute_s": compute,
            "link_s": transfer + delay * (1 - share),
            "software_s": delay * share + held,
        }
    summary["breakdown"] = out


SPEED = {
    "key": "user_tokens_per_s",
    "label": "Speed per user",
    "unit": "token/s",
    "better": "higher",
    "definition": "1 / time per output token, for a single request.",
}
THRESHOLDS = [
    {"id": key, "label": label, "limits": [{"metric": SPEED["key"], "min": least}]}
    for key, label, least in (
        ("at-least-5", "Conversation speed", 5),
        ("at-least-1", "Lowest usable speed", 1),
    )
]


def add_maps(charts, shown):
    """theorist's maps of the two splits over any delay and rate, calculated, not simulated."""
    (chart,) = [c for c in charts if c["kind"] == "map"]
    chart["maps"] = [
        theory.map_data(theory.QWEN, name, count, users)
        for name, count in theory.GROUPS
        for users in (1, theory.USERS)
    ]


def pilot():
    for key, entry in SERIES.items():
        studies.SERIES[key] = entry
    studies.VARIABLES[X] = (
        "Link between the computers",
        "",
        "One link of experiments/link_sources.json, the same between all four computers.",
    )
    made = points()
    names = link_names()
    main = ["layers_llamacpp", "layers_mlx", "tensor_mlx"]
    charts = [
        studies.line(
            "speed",
            "Tokens per second by link",
            "Higher is better. 5 tokens/s is the speed of a conversation, 1 the lowest usable.",
            SPEED["key"],
            X,
            main,
            x_scale="category",
        ),
        studies.line(
            "first",
            "Time to first token by link",
            "Lower is better. The prompt has 256 tokens.",
            "ttft_s",
            X,
            main,
            x_scale="category",
        ),
        *(
            {
                **studies.bars(
                    f"time-{link_id}", f"Where a token's time goes: {names[link_id]}", X, main
                ),
                "where": {X: names[link_id]},
            }
            for link_id in ORDER
        ),
        studies.line(
            "waits",
            "Does it matter if the graphics unit waits for the software?",
            "Tensor split with the graphics unit free, and held while the program copies.",
            SPEED["key"],
            X,
            ["tensor_mlx", "tensor_mlx_waits"],
            x_scale="category",
        ),
        {
            **studies.CHART,
            "id": "map",
            "kind": "map",
            "title": "Which way to share is faster, by delay and data rate",
            "reading": "Calculated with a formula, not simulated.",
            "x": "",
            "series": ["layers_mlx", "tensor_mlx"],
        },
    ]
    meta, made = studies.describe(
        "R6 pilot: four Mac mini M5 Pro in one home",
        "How much does the link between the computers change what sharing a model can do?",
        ["R6"],
        made,
        charts,
        (),
        metrics=[*studies.METRICS, SPEED],
    )
    for entry in meta["series"]:
        if entry["key"] == "layers_llamacpp":
            entry["like"] = "layers_mlx"
    meta.update(
        synthetic_hardware=False,
        hardware_basis=R.basis([moe_studies.MACHINES[TAG][0]]),
        links=list(ORDER),
        thresholds=THRESHOLDS,
        breakdown_components=COMPONENTS,
        assumptions=ASSUMPTIONS,
        limitations=LIMITATIONS,
        regroup=regroup,
        retitle=add_maps,
        fixed=[
            R.fact("Computers", "4 Mac mini M5 Pro 64 GB"),
            R.fact("Model", "Qwen3-235B-A22B, 4-bit (Q4_K_M)"),
            R.fact("Prompt", PROMPT, "tokens"),
            R.fact("Output", STEPS + 1, "tokens"),
            R.fact("Requests at a time", 1),
        ],
        primary_baseline="layers_llamacpp",
    )
    del meta["synthetic_note"]
    return meta, made


STUDIES = {"r6-pilot": pilot}
studies.STUDIES.update(STUDIES)
