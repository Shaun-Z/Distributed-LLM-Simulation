"""R4: sharing a mixture-of-experts model, of which each token reads only a part.

Same devices, network and software time per hop as the studies of ``real_studies``; one
request with a 256-token prompt. Model dimensions are those of the published config.json
files and the stored bits per tensor type those of the headers of the published GGUF files
(experiments/hardware_sources.json, "moe_checks"). Placements and group sizes follow
docs/theory/moe.py, whose predictions were written before the first run.
"""

from __future__ import annotations

from dataclasses import replace

from distributed_llm_simulation.spec import HardwareSpec, WorkloadSpec
from distributed_llm_simulation.workloads import TransformerConfig, TransformerWorkloadBuilder
from experiments import real_studies as R
from experiments import studies
from experiments.scenarios import DEVICE_CLASSES, Device, compute_id, make_devices, pool_ids
from experiments.workloads import MODELS

GIB = 2**30
PROMPT, STEPS = 256, 64
X = "one_way_latency_ms"
FAST_SOFTWARE_MS = 3
# The processor of a desktop starts one graph part in about 5 microseconds, and llama.cpp
# hands it two per offloaded layer (docs/theory/moe.py).
PROCESSOR_LAUNCH_S = 5e-6
SPARE_BYTES = GIB  # what every machine of a group keeps free
# The calculated figure beside every simulated time per token: all of it but the network and
# its software multiplied by the factor of the slowest published results of that kind
# (docs/theory/predictions.md, section 16; moe.py --both).
MAIN_MEMORY_FACTOR = 1.7  # experts in main memory: two published desktops, 1.47 to 1.69
OTHER_FACTOR = 1.5  # every other set-up: an RTX 5090 with the model on its card
CALCULATED = "tpot_calculated_s"
CALCULATED_METRIC = {
    "key": CALCULATED,
    "label": "Time per output token with slow devices (calculated)",
    "unit": "s",
    "better": "lower",
    "definition": "Not simulated: the simulated time per token with everything except the "
    f"network and its software multiplied by {MAIN_MEMORY_FACTOR} on a desktop with experts "
    f"in main memory and by {OTHER_FACTOR} on every other set-up. {MAIN_MEMORY_FACTOR} is the "
    "slowest published desktop with experts in main memory, "
    f"{OTHER_FACTOR} the slowest published graphics card holding the whole model. Published "
    "Macs (0.97 to 1.23 times the calculation, one run 1.56) and Strix Halo (1.07 to 1.08) were "
    "mostly nearer, so for them this figure is more severe than nearly every published run. "
    "Why published runs are slower is not established.",
}
MARK_NOTE = (
    " The mark on each bar, and the value in brackets, is the calculated time per token with "
    "devices as slow as in published results; take one set-up as faster than another only if "
    "both the bars and the marks say so."
)

_OSS = {
    "layers": 36,
    "hidden": 2880,
    "heads": 64,
    "head_dim": 64,
    "kv_heads": 8,
    "intermediate": 2880,
    "experts": 128,
    "experts_per_token": 4,
    "expert_intermediate": 2880,
    "weight_bits": 8.5,
    "expert_bits": 4.26,
    "vocab": 201088,
    "output_bits": 8.5,
}
_QWEN = {
    "layers": 94,
    "hidden": 4096,
    "heads": 64,
    "head_dim": 128,
    "kv_heads": 4,
    "intermediate": 1536,
    "experts": 128,
    "experts_per_token": 8,
    "expert_intermediate": 1536,
    "weight_bits": 4.53,
    "expert_bits": 4.84,
    "vocab": 151936,
    "output_bits": 6.56,
}
# The simulator cannot express DeepSeek's compressed attention. APPROX: 128 heads of 96 with
# 4 key-value heads store 3 percent less attention weight; its cache is 1536 bytes per token
# and layer instead of 1152 and its attention arithmetic about 40 percent too low.
_DEEPSEEK = {
    "layers": 61,
    "hidden": 7168,
    "heads": 128,
    "head_dim": 96,
    "kv_heads": 4,
    "intermediate": 18432,
    "experts": 256,
    "experts_per_token": 8,
    "expert_intermediate": 2048,
    "shared_experts": 1,
    "dense_layers": 3,
    "weight_bits": 4.61,
    "expert_bits": 4.82,
    "vocab": 129280,
    "output_bits": 6.56,
}
_F16 = {"weight_bits": 16.0, "output_bits": 16.0}  # files named F16; experts stay 4-bit
MODELS.update(
    {
        "gpt-oss-120b": _OSS,
        "gpt-oss-20b": {**_OSS, "layers": 24, "experts": 32},
        # The Q4_K_M files store gpt-oss attention with fewer bits.
        "gpt-oss-120b-q4km": {**_OSS, "weight_bits": 5.15},
        "gpt-oss-20b-q4km": {**_OSS, "layers": 24, "experts": 32, "weight_bits": 5.15},
        "gpt-oss-120b-f16": {**_OSS, **_F16},
        "gpt-oss-20b-f16": {**_OSS, "layers": 24, "experts": 32, **_F16},
        "qwen3-235b": _QWEN,
        "qwen3-235b-q8": {**_QWEN, "weight_bits": 8.5, "expert_bits": 8.5, "output_bits": 8.5},
        "deepseek-r1": _DEEPSEEK,
    }
)

# Machines of the groups and of the lone set-ups: tag -> (device class, name).
MACHINES = {
    "m4": ("mac_m4_16", "Mac mini M4 16 GB"),
    "nx": ("orin_nx_16", "Jetson Orin NX 16 GB"),
    "m6": ("mac_m6_32", "Mac mini M6 32 GB"),
    "m5pro": ("mac_m5pro_64", "Mac mini M5 Pro 64 GB"),
    "agx": ("agx_orin_64", "Jetson AGX Orin 64 GB"),
    "strix": ("strix_128", "Strix Halo 128 GB"),
    "3090": ("rtx3090", "RTX 3090 desktop"),
    "4090": ("rtx4090", "RTX 4090 desktop"),
    "5090": ("rtx5090", "RTX 5090 desktop"),
    "m5ultra": ("m5ultra", "Mac Studio M5 Ultra 512 GB"),
    "m3ultra": ("m3ultra", "Mac Studio M3 Ultra 512 GB"),
    "m5pro60": ("mac_m5pro_64_60g", "Mac mini M5 Pro 64 GB"),
    "3090m": ("rtx3090_192", "RTX 3090 desktop with 192 GB of main memory"),
    "4090m": ("rtx4090_192", "RTX 4090 desktop with 192 GB of main memory"),
    "5090m": ("rtx5090_192", "RTX 5090 desktop with 192 GB of main memory"),
    "3090s": ("rtx3090_192_slow", "RTX 3090 desktop with 192 GB of main memory"),
    "4090s": ("rtx4090_192_slow", "RTX 4090 desktop with 192 GB of main memory"),
    "5090s": ("rtx5090_192_slow", "RTX 5090 desktop with 192 GB of main memory"),
}
# A desktop with more main memory bought for it, at the same speed: ASSUMED, as theorist does.
LARGE_MEMORY_BYTES = 184 * GIB  # usable of 192 GB installed
LARGE_MEMORY_TAGS = ("3090m", "4090m", "5090m")
# The same with four memory modules run at the lower speed their processor maker states for
# them, 3600 instead of 5600 MT/s (hardware_sources.json, "amd-9950x-memory").
SLOW_MEMORY_BPS = 64e9 * 3600 / 5600
SLOW_MEMORY_TAGS = ("3090s", "4090s", "5090s")
MORE_MEMORY_TAGS = (*LARGE_MEMORY_TAGS, *SLOW_MEMORY_TAGS)
for _tag in LARGE_MEMORY_TAGS:
    _name = MACHINES[_tag][0]
    DEVICE_CLASSES[_name] = replace(
        DEVICE_CLASSES[_name.removesuffix("_192")],
        name=_name,
        host_memory_bytes=LARGE_MEMORY_BYTES,
    )
for _tag in SLOW_MEMORY_TAGS:
    _name = MACHINES[_tag][0]
    DEVICE_CLASSES[_name] = replace(
        DEVICE_CLASSES[_name.removesuffix("_slow")],
        name=_name,
        host_memory_Bps=SLOW_MEMORY_BPS,
        # A copy to or from the card cannot be faster than the memory it reads.
        pcie_Bps=min(DEVICE_CLASSES[_name.removesuffix("_slow")].pcie_Bps, SLOW_MEMORY_BPS),
    )
# The device of the source table each of the added classes stands for.
SOURCE_KEYS = {"m5pro60": "mac_m5pro_64"} | {t: f"rtx{t[:4]}" for t in MORE_MEMORY_TAGS}
DEVICE_CLASSES["mac_m5pro_64_60g"] = replace(
    DEVICE_CLASSES["mac_m5pro_64"], name="mac_m5pro_64_60g", usable_memory_bytes=60 * GIB
)
# The same names as docs/theory/moe.py uses, for its predictions.
THEORY_NAMES = {"m5pro60": "Mac mini M5 Pro 64 GB, 60 GiB usable"} | {
    t: f"RTX {t[:4]} desktop" for t in MORE_MEMORY_TAGS
}
CARD_TAGS = ("3090", "4090", "5090", *MORE_MEMORY_TAGS)


def even_split(layers, count):
    """The builder's default division: stage of a layer = layer * stages // layers."""
    out = [0] * count
    for layer in range(layers):
        out[layer * count // layers] += 1
    return tuple(out)


def placement(model, tag, count):
    """Layers of each machine, and of those the ones whose experts are in main memory, for a
    model divided over ``count`` machines. Returns (layers, offloaded, bytes free on the
    tightest memory); the last is negative if the set-up does not hold the model, and then
    says by how much its fullest machine is short."""
    config = TransformerConfig(**MODELS[model], fuse_stages=True)
    device = DEVICE_CLASSES[MACHINES[tag][0]]
    sizes = config.weight_bytes()
    pool = config.experts * sizes["expert"]
    layers = even_split(config.layers, count)
    offload, free, start = [], [], 0
    for stage, n in enumerate(layers):
        own = range(start, start + n)
        start += n
        stored = sum(
            sizes["attention"]
            + (
                sizes["dense"]
                if i < config.dense_layers
                else pool + config.shared_experts * sizes["shared"]
            )
            for i in own
        )
        stored += sizes["output"] if stage == count - 1 else 0
        table = sizes["embedding"] if stage == 0 else 0
        # Key-value cache of one request and the activations in use.
        working = n * 2 * config.kv_width * 2 * (PROMPT + STEPS)
        working += (2 * PROMPT + STEPS) * config.hidden * 2
        room = device.usable_memory_bytes - working - stored
        moved = 0
        if not device.host_memory_bytes:
            room -= table
        elif room < 0:
            moved = -(room // pool)  # whole layers' experts go to main memory
            main = device.host_memory_bytes - table - moved * pool
            if moved <= sum(i >= config.dense_layers for i in own) and main >= 0:
                room = min(room + moved * pool, main)
            else:
                moved, room = 0, room + device.host_memory_bytes - table
        else:
            room = min(room, device.host_memory_bytes - table)
        offload.append(moved)
        free.append(room)
    return layers, tuple(offload), min(free)


def staged_launch(devices, layers, offload):
    """The machines with the start-up time of stage-level operators: the program starts nine
    operators per layer, two of them on the processor for each offloaded layer. A stage with
    m offloaded layers is m + 1 operators on the card, which share the rest."""
    return tuple(
        Device(
            replace(d.device_class, launch_s=(9 * n - 2 * m) * d.device_class.launch_s / (m + 1)),
            d.link,
            d.site,
        )
        for d, n, m in zip(devices, layers, offload, strict=True)
    )


def devices_for(tag, count, link, layers, offload):
    """The machines of a set-up of this study."""
    return staged_launch(make_devices((MACHINES[tag][0],) * count, link), layers, offload)


def moe_workload(devices, *, model, prompt_length, decode_steps, fuse_stages, layers, offload):
    """Pipeline of fused stages; the experts of ``offload[i]`` layers of stage i stay in main
    memory and are computed by the processor, and the input embedding of a desktop too."""
    config = TransformerConfig(
        **MODELS[model],
        prompt_length=prompt_length,
        decode_steps=decode_steps,
        fuse_stages=fuse_stages,
    )
    workload, plan = TransformerWorkloadBuilder(config).build(
        stages=tuple((compute_id(i),) for i in range(len(devices))),
        pools=tuple((pool_ids(i, d)[0],) for i, d in enumerate(devices)),
        layers_per_stage=layers,
        expert_offload=tuple(
            (f"d{i}/cpu", f"d{i}/ram", n) if n else None for i, n in enumerate(offload)
        ),
    )
    return embedding_in_main_memory(workload, config, devices), plan


def embedding_in_main_memory(workload, config, devices):
    """A desktop keeps the input embedding in main memory, not on its graphics card."""
    if not devices[0].device_class.host_memory_bytes:
        return workload
    size = config.weight_bytes()["embedding"]
    tensors = []
    for tensor in workload.tensors:
        if tensor.id == "weights/stage0":
            tensors.append(
                tensor.model_copy(
                    update={
                        "id": "weights/embedding",
                        "storage_bytes": size,
                        "initial_pool_ids": (pool_ids(0, devices[0])[1],),
                        "consumer_ids": (),
                    }
                )
            )
            tensor = tensor.model_copy(update={"storage_bytes": tensor.storage_bytes - size})
        tensors.append(tensor)
    workload = WorkloadSpec.model_validate(
        {**workload.model_dump(), "tensors": [t.model_dump() for t in tensors]}
    )
    return workload


def processor_launch(hardware):
    """The scenario builder gives a desktop's processor the start-up time of its card."""
    profiles = []
    for kernel in hardware.kernel_profiles:
        if "/cpu/" in kernel.id and kernel.launch_s:
            kernel = kernel.model_copy(update={"launch_s": 2 * PROCESSOR_LAUNCH_S})
        profiles.append(kernel)
    return HardwareSpec.model_validate(
        {**hardware.model_dump(), "kernel_profiles": [k.model_dump() for k in profiles]}
    )


def setup(series, point_id, x, model, tag, count, one_way_ms, software_ms=R.SOFTWARE_MS):
    layers, offload, free = placement(model, tag, count)
    spare_needed = 0 if tag in CARD_TAGS or count == 1 else SPARE_BYTES
    if free < spare_needed:
        raise ValueError(f"{count} x {tag} does not hold {model}: {free / GIB:.2f} GiB free")
    link = R.link(one_way_ms, software_ms)
    point = studies.point(
        series,
        point_id,
        x,
        devices_for(tag, count, link, layers, offload),
        "moe",
        {"model": model, "prompt_length": PROMPT, "decode_steps": STEPS, "fuse_stages": True},
    )
    point.update(
        layers=layers,
        offload=offload,
        device_time_factor=MAIN_MEMORY_FACTOR if sum(offload) else OTHER_FACTOR,
        theory={
            "name": THEORY_NAMES.get(tag, MACHINES[tag][1]),
            "count": count,
            "delay_ms": one_way_ms,
            "software": software_ms / 1000,
        }
        | ({"main_bytes": LARGE_MEMORY_BYTES} if tag in MORE_MEMORY_TAGS else {})
        | ({"main_Bps": SLOW_MEMORY_BPS} if tag in SLOW_MEMORY_TAGS else {}),
    )
    return point


# --------------------------------------------------------------------------------------
# The three studies
# --------------------------------------------------------------------------------------

# Smallest groups that hold the model with 1 GiB to spare (desktops: that hold it at all).
GROUPS = {
    "gpt-oss-120b": (
        ("m4", 6), ("nx", 6), ("m6", 3), ("m5pro", 2), ("agx", 2), ("strix", 2),
        ("3090", 2), ("4090", 2), ("3090", 3), ("4090", 3), ("5090", 2),
    ),
    "qwen3-235b": (
        ("nx", 11), ("m6", 6), ("m5pro", 3), ("agx", 3), ("strix", 2),
        ("3090", 2), ("4090", 2), ("5090", 2), ("3090", 6), ("4090", 6), ("5090", 5),
    ),
    "deepseek-r1": (
        ("m5pro", 8), ("agx", 7), ("strix", 4), ("3090", 6), ("4090", 6), ("5090", 5),
    ),
}  # fmt: skip
LONE = {
    "gpt-oss-120b": ("agx", "strix", "3090", "4090", "5090", "m5ultra", "m3ultra"),
    "qwen3-235b": (*MORE_MEMORY_TAGS, "m5ultra", "m3ultra"),
    "deepseek-r1": ("m5ultra", "m3ultra"),
}
# Groups also run in one room with the shorter software time.
FAST_GROUPS = {
    "gpt-oss-120b": GROUPS["gpt-oss-120b"],
    "qwen3-235b": GROUPS["qwen3-235b"],
    "deepseek-r1": (("m5pro", 8),),
}
NAMES = {
    "gpt-oss-120b": "gpt-oss-120b",
    "qwen3-235b": "Qwen3-235B-A22B",
    "deepseek-r1": "DeepSeek-R1",
}
# Against published speeds of single machines, from docs/theory/moe_predictions.txt.
ASSUMPTIONS = [
    "Device speeds are effective figures fitted to published benchmarks of 7B and 8B dense "
    "models, none of them to a mixture-of-experts model. Published speeds of such models on "
    "one machine take 0.97 to 1.5 times as long per token as this calculation (one run of "
    "DeepSeek-V3.1 1.6 times), and 1.47 to 1.7 times on a desktop that keeps experts in main "
    "memory; the table of published measurements lists the simulated runs beside them. Each "
    "time per token therefore has a second, calculated figure.",
    R.ASSUMPTIONS[1],
    R.ASSUMPTIONS[2],
    R.ASSUMPTIONS[4],
    R.ASSUMPTIONS[5],
    "Tokens choose experts uniformly and independently. On average over independent requests "
    "this overstates the reading, and a single step can read more than assumed. One generated "
    "token is not affected.",
    "One operator per machine and token step, charged the start-up time of the nine operators "
    "per layer that the program starts.",
]
LIMITATIONS = [
    R.LIMITATIONS[0],
    "Only one request at a time. Several requests in a batch use more distinct experts per "
    "step, so each step reads more.",
    "Only sharing by layers is simulated. Splitting every layer across machines, which "
    "published Thunderbolt results show can gain speed with more machines, is not modelled "
    "for these models.",
    "A desktop computes offloaded experts on its processor for the prompt too. Real programs "
    "can move a long prompt's experts to the card, so its time to first token here is likely "
    "too long.",
    "Groups of 20 or more machines were not simulated: every token crosses the network once "
    "per machine, so n machines need at least n × (delay + 7 ms) per token. At 30 ms more "
    "than 27 machines, and at 100 ms more than 9, exceed 1 s for that reason alone.",
    "No price, power, failures or machines joining and leaving.",
]
DEEPSEEK_NOTE = (
    "DeepSeek is approximated: ordinary attention sized to read about the same weights (128 "
    "heads of 96, 4 key-value heads). Its key-value cache is then about a third too large and "
    "its attention arithmetic about 40 percent too low. Read these figures as indicative only."
)
PROCESSOR_COMPONENT = {
    "key": "processor_s",
    "label": "Experts on the processor",
    "definition": "A desktop's processor reads from main memory and computes the experts that "
    "do not fit on the graphics card.",
}


def _label(model, tag, count):
    name = MACHINES[tag][1]
    if tag in MORE_MEMORY_TAGS:  # short, for the charts; the definition says the rest
        speed = SLOW_MEMORY_BPS if tag in SLOW_MEMORY_TAGS else 64e9
        source = " (AMD's four-module rate)" if tag in SLOW_MEMORY_TAGS else ""
        return f"{THEORY_NAMES[tag]} alone, 192 GB at {speed / 1e9:.0f} GB/s{source}"
    if count == 1:
        if tag == "m5pro60":
            return f"{name} alone, memory limit raised to 60 GiB"
        note = {
            "m5ultra": " alone (one large machine)",
            "m3ultra": " alone (no longer sold)",
        }.get(tag, " alone")
        moved = sum(placement(model, tag, 1)[1])
        return f"{name}{note}" + (", experts partly in main memory" if moved else "")
    moved = sum(placement(model, tag, count)[1])
    plural = name.replace("desktop", "desktops")
    return f"{count} × {plural} sharing" + (", experts partly in main memory" if moved else "")


def _series(model, key, tag, count, software_ms=R.SOFTWARE_MS):
    layers, offload, free = placement(model, tag, count)
    label = _label(model, tag, count)
    if count == 1:
        role = {"m5pro60": "reference"}.get(tag, "baseline")
        text = f"One machine holding the whole model, {free / GIB:.1f} GiB free."
        if tag in SLOW_MEMORY_TAGS:
            role = "control"
            text += (
                " As the desktop with 192 GB, with main memory at "
                f"{SLOW_MEMORY_BPS / 1e9:.0f} GB/s instead of 64: scaled by AMD's official "
                "speeds for four and two memory modules on its Ryzen 9 9950X (3600 and 5600 "
                "MT/s). The desktop here has an Intel processor, for which no official figure "
                "was found. Published desktops of this kind were also slower than calculated, "
                "so the mark may count the same shortfall twice."
            )
    else:
        role = "candidate"
        text = (
            f"{count} machines, each holding a share of the layers (pipeline parallelism), "
            f"{free / GIB:.1f} GiB free on the fullest."
        )
    if sum(offload):
        text += (
            f" The experts of {max(offload)} of up to {max(layers)} layers of a machine are in "
            "its main memory and computed by its processor."
        )
    if software_ms != R.SOFTWARE_MS:
        role = "control"
        label += f", {software_ms} ms software per hop"
        text += f" As above with {software_ms} ms of software time per hop instead of 7 ms."
    studies.SERIES[key] = (label, role, None, text)


def _short(model, tag, count):
    """How far ``count`` machines are from holding the model."""
    free = placement(model, tag, count)[2]
    name = MACHINES[tag][1]
    who = f"one {name}" if count == 1 else f"{count} × {name}"
    if tag in CARD_TAGS:
        who += " (64 GB of main memory)"
    needed = 0 if tag in CARD_TAGS or count == 1 else SPARE_BYTES
    if free < 0:
        return f"{who} {-free / GIB:.1f} GiB short"
    if free < needed:
        return f"{who} {free / GIB:.1f} GiB free, under the 1 GiB kept"
    return None


def _size_facts(model):
    config = TransformerConfig(**MODELS[model], fuse_stages=True)
    sizes = config.weight_bytes()
    pool = config.experts * sizes["expert"]
    layers = config.layers * sizes["attention"] + config.dense_layers * sizes["dense"]
    layers += (config.layers - config.dense_layers) * (
        pool + config.shared_experts * sizes["shared"]
    )
    total = (layers + sizes["embedding"] + sizes["output"]) / GIB
    facts = [
        R.fact(
            "Model",
            f"{NAMES[model]}, {config.layers} layers, {total:.1f} GiB of weights",
            note=f"{config.experts_per_token} of {config.experts} experts per layer for each "
            f"token; experts stored with {config.expert_bits} bits per element, attention with "
            f"{config.weight_bits}, output layer with {config.output_bits}.",
        )
    ]
    lone = [t for t in ("m5pro", "agx", "strix", "5090") if t not in LONE[model]]
    groups = [(tag, count - 1) for tag, count in GROUPS[model] if count > 1]
    short = [s for s in (_short(model, t, 1) for t in lone) if s]
    short += [s for s in (_short(model, t, n) for t, n in groups if n > 1) if s]
    facts.append(R.fact("Do not hold it", "; ".join(dict.fromkeys(short))))
    return facts


def _memory_fact():
    return R.fact(
        "Desktop with more main memory",
        "192 GB installed, 184 GiB usable, at the same 64 GB/s; also shown at "
        f"{SLOW_MEMORY_BPS / 1e9:.0f} GB/s",
        basis_="assumed",
        note="192 GB takes four memory modules, which often run slower than two: AMD states "
        "DDR5-5600 for two and DDR5-3600 for four on its Ryzen 9 9950X (the desktop here has "
        "an Intel processor). Whether a lone desktop or a group is faster depends on this speed.",
        sources=("amd-9950x-memory",),
    )


def _study(model, title, question, extra_assumptions=()):
    tag_of_series = {}
    points = []
    for tag in (*LONE[model], *(["m5pro60"] if model == "gpt-oss-120b" else [])):
        key = f"moe_{model}_one_{tag}"
        _series(model, key, tag, 1)
        tag_of_series[tag, 1] = key
        points.append(setup(key, f"one-{tag}", {}, model, tag, 1, 30))
    fast = []
    for tag, count in GROUPS[model]:
        key = f"moe_{model}_{count}x{tag}"
        _series(model, key, tag, count)
        tag_of_series[tag, count] = key
        for ms in R.DELAYS_MS:
            points.append(setup(key, f"{count}x{tag}-{ms}ms", {X: ms}, model, tag, count, ms))
        if (tag, count) in FAST_GROUPS[model]:
            quick = f"{key}_{FAST_SOFTWARE_MS}ms"
            _series(model, quick, tag, count, FAST_SOFTWARE_MS)
            fast += [key, quick]
            points.append(
                setup(
                    quick,
                    f"{count}x{tag}-{R.SAME_ROOM_MS}ms-software{FAST_SOFTWARE_MS}",
                    {X: R.SAME_ROOM_MS},
                    model,
                    tag,
                    count,
                    R.SAME_ROOM_MS,
                    FAST_SOFTWARE_MS,
                )
            )
    groups = [tag_of_series[g] for g in GROUPS[model]]
    ranked = [tag_of_series[tag, 1] for tag in LONE[model]]
    cards = [tag_of_series[g] for g in GROUPS[model] if g[0] in CARD_TAGS]
    small = [k for k in groups if k not in cards]
    lone_cards = [tag_of_series[t, 1] for t in LONE[model] if t in CARD_TAGS]
    lone_small = [k for k in ranked if k not in lone_cards]
    # The slower-memory controls are bars only: the line charts have enough lines.
    slow = {tag_of_series[t, 1] for t in LONE[model] if t in SLOW_MEMORY_TAGS}
    lone_cards = [k for k in lone_cards if k not in slow]
    sharing = (
        "Lower is better. A machine alone does not use the network, so its line is flat. The "
        "lines are simulated; published machines were up to 1.7 times slower (see the marks in "
        "the bar charts)."
    )
    # A group of desktops, or of machines that are also shown alone, is compared with one of them.
    for (tag, count), key in tag_of_series.items():
        alone = next((t for t in (tag, f"{tag}m") if t in LONE[model]), None)
        if count > 1 and alone:
            for series in (key, f"{key}_{FAST_SOFTWARE_MS}ms"):
                if series in studies.SERIES:
                    studies.COMPARE_WITH[series] = tag_of_series[alone, 1]
    charts = [
        {
            **studies.bars(
                "all-at-30",
                "Time per token at 30 ms, every set-up side by side",
                X,
                [*groups, *ranked],
            ),
            "reading": "Shorter is better; fastest simulated at the top. Machines that share "
            "are 30 ms apart; a machine alone does not use the network." + MARK_NOTE,
            "mark": CALCULATED,
            "where": {X: 30},
        },
        studies.line(
            "token-small",
            "Time per token, small machines sharing or one machine",
            sharing + R.ROOM_NOTE,
            "tpot_s",
            X,
            [*small, *lone_small],
        ),
        studies.line(
            "token-desktop",
            "Time per token, desktops sharing or one machine",
            sharing + R.ROOM_NOTE,
            "tpot_s",
            X,
            [*cards, *lone_cards, tag_of_series["m5ultra", 1]],
        ),
        studies.line(
            "first-small",
            "Time to first token, small machines sharing or one machine",
            "Lower is better." + R.ROOM_NOTE,
            "ttft_s",
            X,
            [*small, *lone_small],
        ),
        studies.line(
            "first-desktop",
            "Time to first token, desktops sharing or one machine",
            "Lower is better." + R.ROOM_NOTE,
            "ttft_s",
            X,
            [*cards, *lone_cards, tag_of_series["m5ultra", 1]],
        ),
        {
            **studies.bars(
                "same-room",
                "Time per token in one room",
                X,
                [*groups, *ranked],
            ),
            "reading": "Shorter is better. In one room a group and one machine are often "
            "closer than the error of this calculation." + MARK_NOTE,
            "mark": CALCULATED,
            "sort": "value",  # the series are declared in their order at 30 ms
            "where": {X: R.SAME_ROOM_MS},
        },
    ]
    if fast:
        charts.append(
            {
                **studies.bars(
                    "software",
                    f"One room with {FAST_SOFTWARE_MS} ms of software per hop instead of 7 ms",
                    X,
                    [*fast, *ranked],
                ),
                "reading": "Shorter is better. 7 ms per hop is what one published cluster "
                "took; other published clusters suggest 2 to 5 ms. Each group is shown with "
                "both." + MARK_NOTE,
                "mark": CALCULATED,
                "sort": "value",
                "where": {X: R.SAME_ROOM_MS},
            }
        )
    if model == "gpt-oss-120b":
        charts.append(
            {
                **studies.bars(
                    "raised-limit",
                    "A Mac mini M5 Pro alone, with its memory limit raised",
                    X,
                    [
                        tag_of_series["m5pro60", 1],
                        tag_of_series["m5pro", 2],
                        tag_of_series["agx", 1],
                    ],
                ),
                "reading": "Not part of the ranking of every set-up: under the memory rule "
                f"used here macOS keeps 8 GiB of the 64, and {NAMES[model]} then does not fit "
                "one M5 Pro. With the limit raised to 60 GiB it holds the model with about "
                "1 GiB to spare." + MARK_NOTE,
                "mark": CALCULATED,
                "where": {X: R.SAME_ROOM_MS},
            }
        )
    # A page lists the charts of several studies together: each title names its model.
    name = NAMES[model] + (" (approximated)" if model == "deepseek-r1" else "")
    for chart in charts:
        heading = chart["title"]
        chart["title"] = f"{name}: {heading[0].lower()}{heading[1:]}"
    keys = [SOURCE_KEYS.get(t) or MACHINES[t][0] for t, _ in tag_of_series]
    meta, points = R._meta(title, question, ["R4"], points, charts, keys)
    for point in points:
        point["software_share"] = (
            point["theory"]["software"] / point["devices"][0].link.one_way_latency_s
        )
    meta["fixed"] = [
        *_size_facts(model),
        *([_memory_fact()] if set(MORE_MEMORY_TAGS) & set(LONE[model]) else []),
        R.fact("Prompt", PROMPT, "tokens"),
        *meta["fixed"][2:],
        R.fact("Output", STEPS + 1, "tokens"),
    ]
    meta["assumptions"] = [*extra_assumptions, *ASSUMPTIONS]
    meta["limitations"] = LIMITATIONS
    parts = []
    for part in meta["breakdown_components"]:
        if part["key"] == "software_s":
            part = part | {
                "definition": "Time that the program adds to every hop between computers, on top "
                "of the delay of the distance. The usual value comes from one published cluster "
                "run; set-ups with another value name it."
            }
        parts.append(part)
        if part["key"] == "arithmetic_s":
            parts.append(PROCESSOR_COMPONENT)
    meta["breakdown_components"] = parts
    meta["metrics"] = [*meta["metrics"], CALCULATED_METRIC]
    meta["repeat"] = {
        "variable": X,
        "values": list(R.DELAYS_MS),
        "series": [p["series"] for p in points if not p["x"]],
    }
    if fast:  # places the series that exist only in one room among the others of that chart
        meta["sort_series_then"] = ([*fast, *ranked], {X: R.SAME_ROOM_MS})
    meta["sort_series_at"] = {X: 30}
    meta["primary_baseline"] = tag_of_series["strix" if model == "gpt-oss-120b" else "m5ultra", 1]
    return meta, points


def gpt_oss():
    return _study(
        "gpt-oss-120b",
        "A model that reads a small part of itself for each token: gpt-oss-120b",
        "Does sharing pay off when each token reads only part of the weights?",
    )


def qwen3():
    return _study(
        "qwen3-235b",
        "A mixture-of-experts model too large for small machines alone: Qwen3-235B",
        "Is sharing worth it for a mixture-of-experts model that no small machine holds?",
    )


def deepseek():
    meta, points = _study(
        "deepseek-r1",
        "DeepSeek-R1, approximated",
        "What would sharing a model of 376 GiB of this kind look like?",
        [DEEPSEEK_NOTE],
    )
    return meta, points


STUDIES = {"r4-moe-gpt-oss": gpt_oss, "r4-moe-qwen3": qwen3, "r4-moe-deepseek": deepseek}
studies.STUDIES.update(STUDIES)
