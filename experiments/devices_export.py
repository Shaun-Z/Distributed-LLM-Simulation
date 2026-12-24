"""Write experiments/results/devices.json: the real devices and the checks against them.

The device figures come from the same definitions the studies use. Each check is one
published measurement beside a run of the simulator for the same setup.

    uv run python experiments/devices_export.py              # run every check and write
    uv run python experiments/devices_export.py --only NAME  # run one check again
    uv run python experiments/devices_export.py --reuse      # run only what has no saved run
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from distributed_llm_simulation import SimulationConfig  # noqa: E402
from distributed_llm_simulation.application import run_experiment  # noqa: E402
from experiments import moe_studies  # noqa: E402
from experiments import real_devices as R  # noqa: E402
from experiments.run_study import token_times  # noqa: E402
from experiments.scenarios import (  # noqa: E402
    MBIT,
    Device,
    DeviceClass,
    Link,
    build_hardware,
)
from experiments.workloads import MODELS, pipeline  # noqa: E402

C = R.C
RESULTS = ROOT / "experiments" / "results"
GIB = R.GIB
_70B_Q4KM = "Llama 3 70B, Q4_K_M"
_7B_Q40 = "Llama 2 7B, Q4_0"

MODELS.update(
    {
        "7b-f16": {**MODELS["7b"], "weight_bits": 16.0},
        "8b-f16": {**MODELS["8b"], "weight_bits": 16.0},
        "qwen3-8b-q4km": {**C.NANO_8B, "weight_bits": 4.80},
        "qwen2.5-7b-q8": {**C.QWEN2_7B, "weight_bits": 8.5},
        "405b-q4km": {**C.LLAMA3_405B, "weight_bits": C.Q4_K_M_405B},
    }
)

# Machines used only to check the method, calibrated like the others (predictions.md 15).
CHECK_ONLY = {
    "m1max": "Apple M1 Max (used only for checks)",
    "m1max_8b": "Apple M1 Max, figures from its 8B results (used only for checks)",
    "m1ultra": "Apple M1 Ultra (used only for checks)",
    "dgx": "NVIDIA DGX Spark (used only for checks)",
    "m2ultra": "Apple M2 Ultra (used only for checks)",
    "m2ultra_7b": "Apple M2 Ultra, figures from its 7B results (used only for checks)",
}
# 76 GPU cores, llama.cpp discussion 4167: tg128 of 7B Q4_0 and F16, pp512 of Q4_0.
M2ULTRA_7B = (94.27, 41.02, 1238.48)


M1MAX_8B = next(r for r in C.SIZES if r[0] == "M1 Max 32-Core GPU 64GB")


def fitted_from(key):
    """Which published run the figures of a check-only machine come from."""
    if key == "m2ultra_7b":
        rate, f16, pp = M2ULTRA_7B
        return "llamacpp-apple", (
            f"Worked out from Llama 2 7B as for the other Macs: {rate} token/s (Q4_0) and {f16} "
            f"token/s (F16) generating, {pp} token/s on a 512-token prompt."
        )
    if key == "m1max_8b":
        _, rate, pp, f16, _, _ = M1MAX_8B
        return "gpu-repo", (
            f"Worked out from Llama 3 8B on the same set-up: {rate} token/s (Q4_K_M) and "
            f"{f16} token/s (F16) generating, {pp} token/s on the prompt."
        )
    if key in ("dgx", "m2ultra"):
        prompt, totals = C.BATCHED["DGX Spark" if key == "dgx" else "M2 Ultra"]
        return "llama-benches", (
            f"Worked out from Qwen2.5 Coder 7B Q8_0 with one sequence: {totals[0]} s for 32 "
            f"tokens after a 4096-token prompt that took {prompt} s."
        )
    label = {"m1max": "M1 Max", "m1ultra": "M1 Ultra"}[key]
    _, rate, f16, pp, _ = next(r for r in C.APPLE_70B if r[0] == label)
    return "llamacpp-apple", (
        f"Worked out from Llama 2 7B: {rate} token/s (Q4_0) and {f16} token/s (F16) "
        f"generating, {pp} token/s on a 512-token prompt."
    )


def fitted(key):
    """Device class of a check-only machine."""
    if key == "m2ultra_7b":
        rate, f16, pp = M2ULTRA_7B
        small = C.model(C.LLAMA2_7B, C.Q4_0)
        d = C.fit([(small, rate), (C.model(C.LLAMA2_7B, C.F16), f16)], (small, pp))
        flops, memory, launch = d.flops, d.mem_Bps, d.launch_s
    elif key == "m1max_8b":
        _, rate, pp, f16, _, _ = M1MAX_8B
        q = C.model(C.LLAMA3_8B, C.Q4_K_M_8B)
        d = C.fit([(q, rate), (C.model(C.LLAMA3_8B, C.F16), f16)], (q, pp))
        flops, memory, launch = d.flops, d.mem_Bps, d.launch_s
    elif key in ("dgx", "m2ultra"):
        name = "DGX Spark" if key == "dgx" else "M2 Ultra"
        m = C.model(C.QWEN2_7B, C.Q8_0)
        prompt, totals = C.BATCHED[name]
        memory = C.decode_bytes(m, 32, 4096) / (totals[0] / 32)

        def prompt_time(flops):
            d = C.P.Dev(flops, memory)
            return C.prompt_s(m, d, 2048, 2048) + C.prompt_s(m, d, 2048, 4096)

        flops, launch = C.bisect(1e10, 1e18, lambda x: prompt_time(x) > prompt), 0.0
    else:
        label = {"m1max": "M1 Max", "m1ultra": "M1 Ultra"}[key]
        _, rate, f16, pp, _ = next(r for r in C.APPLE_70B if r[0] == label)
        m = C.model(C.LLAMA2_7B, C.Q4_0)
        d = C.fit([(m, rate), (C.model(C.LLAMA2_7B, C.F16), f16)], (m, pp))
        flops, memory, launch = d.flops, d.mem_Bps, d.launch_s
    return DeviceClass(
        key, int(480 * GIB), round(memory), round(flops), 3e9, launch, published=True
    )


def device_class(key):
    return fitted(key) if key in CHECK_ONLY else R.REAL_DEVICE_CLASSES[key]


def case(name, devices, model, *, prompt, steps, read, rows, link=None, batch=1, layers=None):
    """One simulated run; ``read`` says which number each of ``rows`` takes from it."""
    # A prompt speed means nothing without the length it was timed over.
    how = f"Simulated with a prompt of {prompt} tokens: {prompt} divided by the time to the first "
    rows = [
        entry | {"note": " ".join(filter(None, [how + "token.", entry["note"]]))}
        if entry["metric"] == PROMPT_SPEED
        else entry
        for entry in rows
    ]
    return {
        "name": name,
        "devices": devices,
        "model": model,
        "prompt": prompt,
        "steps": steps,
        "read": read,
        "rows": rows,
        "link": link or (0.0, 1000 * MBIT),
        "batch": batch,
        "layers": layers,
    }


def row(devices, setup, model, metric, unit, measured, sources, *, used=False, note=None):
    return {
        "devices": devices,
        "setup": setup,
        "model": model,
        "metric": metric,
        "unit": unit,
        "measured": measured,
        "used_for_calibration": used,
        "sources": sources,
        "note": note,
    }


DECODE, PROMPT_SPEED = "Decode speed", "Prompt speed"


# Published speeds of mixture-of-experts models and of their dense controls, taken from the
# rows of hardware_sources.json ("moe_checks"). A row is simulated if the simulator can
# represent it: llama.cpp or MLX sharing by layers, on a device with figures here, over a
# network whose kind is stated.
MOE_DEVICES = {
    "Mac Studio M3 Ultra": "m3ultra",
    "Mac Studio M2 Ultra": "m2ultra_7b",
    "Mac Studio M5 Ultra": "m5ultra",
    "RTX 3090 desktop": "rtx3090",
    "RTX 4090 desktop": "rtx4090",
    "RTX 5090 desktop": "rtx5090",
    "Framework Desktop": "strix_128",
}
MOE_MODELS = {
    ("gpt-oss-120b", "MXFP4"): "gpt-oss-120b",
    ("gpt-oss-120b", "Q4_K_M"): "gpt-oss-120b-q4km",
    ("gpt-oss-120b", "F16"): "gpt-oss-120b-f16",
    ("gpt-oss-20b", "MXFP4"): "gpt-oss-20b",
    ("gpt-oss-20b", "Q4_K_M"): "gpt-oss-20b-q4km",
    ("gpt-oss-20b", "F16"): "gpt-oss-20b-f16",
    ("Qwen3-235B-A22B", "Q4_K_M"): "qwen3-235b",
    ("Qwen3-235B-A22B", "4-bit"): "qwen3-235b",
    ("Qwen3-235B-A22B", "Q8_0"): "qwen3-235b-q8",
    ("DeepSeek-R1", "Q4_K_M"): "deepseek-r1",
    ("DeepSeek-V3.1", "Q4_K_M"): "deepseek-r1",
    ("Llama 70B (dense)", "Q4_K_M"): "70b-q4km",
    ("Llama 3.3 70B (dense)", "4-bit"): "70b-q4km",
}
MOE_NETWORKS = {"2.5 Gbit/s Ethernet switch": 2500, "Thunderbolt 5, TCP": 80000}  # Mbit/s
MOE_SOURCES = {  # key: (title, what kind of page it is)
    "ai-benchmarks-42": ("geerlingguy/ai-benchmarks, Mac Studio M3 Ultra (issue 42)", "one tester"),
    "ai-benchmarks-21": ("geerlingguy/ai-benchmarks, Framework Desktop (issue 21)", "one tester"),
    "beowulf-mac-17": (
        "geerlingguy/beowulf-ai-cluster, Mac Studio cluster (issue 17)",
        "one tester's runs on a cluster and on one of its machines",
    ),
    "beowulf-strix-2": (
        "geerlingguy/beowulf-ai-cluster, Framework cluster (issue 2)",
        "one tester",
    ),
    "llamacpp-gptoss": (
        "Running gpt-oss with llama.cpp (discussion 15396)",
        "a guide by llama.cpp's author, with users' results in the comments",
    ),
    "exo-day2": ("exo blog, a cluster of eight Mac mini M4 Pro", "the program maker's blog"),
    "balpars": ("One model on two machines, a blog post", "one user's blog post"),
    "vsesmart-m5ultra": (
        "vsesmart.cz review of the Mac Studio M5 Ultra",
        "one review on a Czech news site",
    ),
    "tristanbes-m5ultra": (
        "tristanbes, llama.cpp on the Mac Studio M5 Ultra",
        "one user's published data set",
    ),
    "zenn-4090": (
        "Kota Iizuka, gpt-oss-120b on an RTX 4090 desktop (in Japanese)",
        "one user's blog post",
    ),
}


# Published beside the mixture-of-experts results, on the same machines.
DENSE_GROUP = "Ordinary 70B models from the mixture-of-experts sources"


def moe_skipped(found):
    """Why a published run of "moe_checks" is not simulated, or None if it is."""
    if found["software"].startswith("exo"):
        return "exo"
    if not any(found["hardware"].startswith(name) for name in MOE_DEVICES):
        return "device"
    if (found["model"], found["quantization"]) not in MOE_MODELS:
        return "model"
    if found["machines"] > 1 and found["network"] not in MOE_NETWORKS:
        return "network"
    return None


MOE_SKIP_REASONS = {
    "exo": "run with exo, another program, whose way of dividing a model is not simulated",
    "model": "of DeepSeek-R1 in a file of about 2 bits, whose tensor sizes were not collected",
    "network": "over a network of unstated speed",
    "device": "with a graphics card and a model that are not described here",
}


def moe_skip_note():
    runs = R.load_sources()["moe_checks"]["measurements"]
    reasons = [moe_skipped(found) for found in runs]
    listed = "; ".join(
        f"{reasons.count(key)} {text}" for key, text in MOE_SKIP_REASONS.items() if key in reasons
    )
    prompts = sum(
        reason is None and bool(found["prompt_tok_s"]) and moe_offload(found) > 0
        for found, reason in zip(runs, reasons, strict=True)
    )
    return (
        f"Of the {len(runs)} published runs collected for the mixture-of-experts study, with "
        "such models or with ordinary 70B models published beside them, "
        f"{len(runs) - reasons.count(None)} are not among the rows: {listed}. "
        f"The prompt speeds of {prompts} runs with experts in main memory are left out too: the "
        "program can then move a long prompt's experts to the card, which is not simulated. One "
        "run gives up to two measurements, of generation and of the prompt."
    )


def moe_offload(found):
    """Layers whose experts a published run kept in main memory."""
    moved = re.search(r"(\d+) of \d+ layers' experts in main memory", found.get("note") or "")
    return int(moved.group(1)) if moved else 0


def moe_cases():
    data = R.load_sources()["moe_checks"]
    names = {key: entry["name"] for key, entry in R.load_sources()["devices"].items()}
    names |= {"m2ultra_7b": "Apple M2 Ultra 192 GB"}
    out = []
    for found in data["measurements"]:
        device = next((v for k, v in MOE_DEVICES.items() if found["hardware"].startswith(k)), None)
        model = MOE_MODELS.get((found["model"], found["quantization"]))
        count, network = found["machines"], found["network"]
        if moe_skipped(found):
            continue
        dense = model.startswith("70b")
        offload = moe_offload(found)
        software = found["software"].replace(", build not stated", "")
        setup = f"{count} × {names[device]}, {software}"
        if count > 1:
            setup += f" over {network.split(',')[0].removesuffix(' switch')}"
        if offload:
            setup += f", experts of {offload} layers in main memory"
        notes = [found.get("note")]
        if offload and found["source"] == "llamacpp-gptoss":
            notes.append(
                "The five runs of this machine raised the batch setting (ubatch) along with "
                "the layers in main memory; only those with 25 and 26 layers share one."
            )
        if found["model"].startswith("DeepSeek"):
            notes.append(moe_studies.DEEPSEEK_NOTE)
        if found["model"] == "DeepSeek-V3.1":
            notes.append("DeepSeek-V3.1 is simulated as DeepSeek-R1: the same dimensions.")
        if found["software"] == "MLX":
            notes.append("Simulated with device figures from llama.cpp.")
            if found["model"] == "Qwen3-235B-A22B":
                notes.append(
                    "The published run used an MLX 4-bit file that took 133 GB of memory; the "
                    "simulation reads the Q4_K_M file of 142 GB. With the smaller file the "
                    "simulated speed would be somewhat higher."
                )
        if device == "m5ultra":
            notes.append("Measured on the 256 GB version with the same chip.")
        if count > 1:
            notes.append("7 ms of software time per hop, as in the studies.")
            if network.startswith("Thunderbolt"):
                notes.append("The link is taken at its nominal 80 Gbit/s.")
        note = " ".join(dict.fromkeys(n for n in notes if n)) or None
        slug = re.sub(
            r"[^a-z0-9]+", "-", f"{found['source']} {device} {found['model']}".lower()
        ).strip("-")
        slug = f"moe-{slug}-{count}x" + (f"-moved{offload}" if offload else "")
        label = f"{found['model'].removesuffix(' (dense)')}, {found['quantization']}"
        kinds = [("decode", DECODE, found["decode_tok_s"], 1, 63)]
        # A card takes over offloaded experts for a prompt, which is not modelled.
        if found["prompt_tok_s"] and not offload:
            length = found["prompt_tokens"]
            kinds.append(("prompt", PROMPT_SPEED, found["prompt_tok_s"], length, 0))
        for kind, metric, measured, prompt, steps in kinds:
            task = case(
                f"{slug}-{kind}",
                (device,) * count,
                model,
                prompt=prompt,
                steps=steps,
                read=kind,
                rows=[
                    row(
                        [device],
                        setup,
                        label,
                        metric,
                        "token/s",
                        measured,
                        [found["source"]],
                        note=note,
                    )
                ],
                link=(0.007, MOE_NETWORKS[network] * MBIT) if count > 1 else None,
            )
            # Listed apart from the checks of the other studies, ordinary models on their own.
            group = DENSE_GROUP if dense else "Mixture of experts"
            task["rows"] = [entry | {"group": group} for entry in task["rows"]]
            if not dense:
                task |= {"offload": (offload,) * count if count == 1 else (0,) * count}
            out.append(task)
    return out


def cases():
    table = R.load_sources()["devices"]
    out = []
    for key, entry in table.items():
        if "benchmark" not in entry:
            continue
        name = entry["name"]
        bench, src = entry["benchmark"], [entry["benchmark"]["source"]]
        out.append(
            case(
                f"{key}-7b-decode",
                (key,),
                "7b",
                prompt=1,
                steps=127,
                read="decode",
                rows=[
                    row(
                        [key],
                        f"1 × {name}, llama.cpp",
                        _7B_Q40,
                        DECODE,
                        "token/s",
                        bench["tg128"],
                        src,
                        used=True,
                    )
                ],
            )  # fmt: skip
        )
        out.append(
            case(
                f"{key}-7b-prompt",
                (key,),
                "7b",
                prompt=512,
                steps=0,
                read="prompt",
                rows=[
                    row(
                        [key],
                        f"1 × {name}, llama.cpp",
                        _7B_Q40,
                        PROMPT_SPEED,
                        "token/s",
                        bench["pp512"],
                        src,
                        used=True,
                    )
                ],
            )  # fmt: skip
        )
        other = entry.get("benchmark_other_formats", {}).get("F16")
        if other and "tg128" in other:
            out.append(
                case(
                    f"{key}-7b-f16-decode",
                    (key,),
                    "7b-f16",
                    prompt=1,
                    steps=127,
                    read="decode",
                    rows=[
                        row(
                            [key],
                            f"1 × {name}, llama.cpp",
                            "Llama 2 7B, F16",
                            DECODE,
                            "token/s",
                            other["tg128"],
                            src,
                            used=True,
                        )
                    ],
                )  # fmt: skip
            )
        elif other:
            out.append(
                case(
                    f"{key}-8b-f16-decode",
                    (key,),
                    "8b-f16",
                    prompt=1,
                    steps=511,
                    read="decode",
                    rows=[
                        row(
                            [key],
                            f"1 × {name}, llama.cpp",
                            "Llama 3 8B, F16",
                            DECODE,
                            "token/s",
                            other["tg512"],
                            [other["source"]],
                            used=True,
                        )
                    ],
                )  # fmt: skip
            )
    nano = table["orin_nx_16"]["stand_in"]
    for metric, read, prompt, steps, value in (
        (DECODE, "decode", 1, 127, nano["tg128"]),
        (PROMPT_SPEED, "prompt", 512, 0, nano["pp512"]),
    ):
        out.append(
            case(
                f"orin-nano-{read}",
                ("orin_nx_16",),
                "qwen3-8b-q4km",
                prompt=prompt,
                steps=steps,
                read=read,
                rows=[
                    row(
                        ["orin_nx_16"],
                        "1 × Jetson Orin Nano 8 GB (stands for the Orin NX)",
                        "Qwen3 8B, Q4_K_M",
                        metric,
                        "token/s",
                        value,
                        [nano["source"]],
                        used=True,
                    )
                ],
            )  # fmt: skip
        )

    # Not used to work out any device figure.
    strix = "1 × Strix Halo 128 GB"
    out.append(
        case(
            "strix-70b-decode",
            ("strix_128",),
            "70b-q4km",
            prompt=1,
            steps=63,
            read="decode",
            rows=[
                row(
                    ["strix_128"],
                    f"{strix}, llama.cpp Vulkan",
                    _70B_Q4KM,
                    DECODE,
                    "token/s",
                    5.0,
                    ["framework-strix"],
                ),
                row(
                    ["strix_128"],
                    f"{strix}, llama.cpp HIP",
                    _70B_Q4KM,
                    DECODE,
                    "token/s",
                    4.5,
                    ["framework-strix"],
                ),
                row(
                    ["strix_128"],
                    f"{strix}, llama.cpp Vulkan, another tester",
                    _70B_Q4KM,
                    DECODE,
                    "token/s",
                    5.01,
                    ["cluster"],
                ),
            ],
        )  # fmt: skip
    )
    out.append(
        case(
            "strix-70b-prompt",
            ("strix_128",),
            "70b-q4km",
            prompt=512,
            steps=0,
            read="prompt",
            rows=[
                row(
                    ["strix_128"],
                    f"{strix}, llama.cpp HIP",
                    _70B_Q4KM,
                    PROMPT_SPEED,
                    "token/s",
                    94.7,
                    ["framework-strix"],
                ),
                row(
                    ["strix_128"],
                    f"{strix}, llama.cpp Vulkan",
                    _70B_Q4KM,
                    PROMPT_SPEED,
                    "token/s",
                    26.4,
                    ["framework-strix"],
                    note="Far below the same tester's HIP run on the same machine; "
                    "the cause is not known.",
                ),
                row(
                    ["strix_128"],
                    f"{strix}, llama.cpp Vulkan, another tester",
                    _70B_Q4KM,
                    PROMPT_SPEED,
                    "token/s",
                    36.44,
                    ["cluster"],
                ),
                row(
                    ["strix_128"],
                    f"{strix}, llama.cpp ROCm, another tester",
                    _70B_Q4KM,
                    PROMPT_SPEED,
                    "token/s",
                    23.13,
                    ["cluster"],
                ),
            ],
        )  # fmt: skip
    )
    pcie = (1e-5, 24e9)
    for key, rate in (("rtx4090", 19.22), ("rtx3090", 16.57)):
        out.append(
            case(
                f"two-{key}-70b",
                (key, key),
                "70b-q4km",
                prompt=1,
                steps=127,
                read="decode",
                link=pcie,
                rows=[
                    row(
                        [key],
                        f"2 × {table[key]['name'].split('an ')[-1]} in one computer",
                        _70B_Q4KM,
                        DECODE,
                        "token/s",
                        rate,
                        ["gpu-repo"],
                        note="Measured over 512 tokens, simulated over 127.",
                    )
                ],
            )  # fmt: skip
        )
    for key, label, rate in (
        ("m1max", "M1 Max", 7.25),
        ("m1ultra", "M1 Ultra", 9.84),
        ("m3ultra", "M3 Ultra", 14.08),
    ):
        out.append(
            case(
                f"{key}-70b",
                (key,),
                "70b-q4km",
                prompt=1,
                steps=63,
                read="decode",
                rows=[
                    row(
                        [key],
                        f"1 × Apple {label}, ollama",
                        "70B, format not stated",
                        DECODE,
                        "token/s",
                        rate,
                        ["ollama-bench"],
                    )
                ],
            )  # fmt: skip
        )
    out.append(
        case(
            "m1max_8b-70b",
            ("m1max_8b",),
            "70b-q4km",
            prompt=1,
            steps=63,
            read="decode",
            rows=[
                row(
                    ["m1max_8b"],
                    "1 × Apple M1 Max 64 GB, llama.cpp",
                    _70B_Q4KM,
                    DECODE,
                    "token/s",
                    M1MAX_8B[4],
                    ["gpu-repo"],
                    note="Measured over 512 tokens, simulated over 63. With the figures worked "
                    "out from 7B results instead (the M1 Max row with ollama), the simulation "
                    "would be about 1.7 times too fast. Another tester measured 7.25 token/s "
                    "on the same chip.",
                )
            ],
        )  # fmt: skip
    )
    out.append(
        case(
            "m3ultra-405b",
            ("m3ultra",),
            "405b-q4km",
            prompt=1,
            steps=31,
            read="decode",
            rows=[
                row(
                    ["m3ultra"],
                    "1 × Apple M3 Ultra 512 GB, llama.cpp",
                    "Hermes 3 405B, Q4_K_M",
                    DECODE,
                    "token/s",
                    1.96,
                    ["ai-benchmarks-42"],
                )
            ],
        )  # fmt: skip
    )
    out.append(
        case(
            "m3ultra-405b-prompt",
            ("m3ultra",),
            "405b-q4km",
            prompt=512,
            steps=0,
            read="prompt",
            rows=[
                row(
                    ["m3ultra"],
                    "1 × Apple M3 Ultra 512 GB, llama.cpp",
                    "Hermes 3 405B, Q4_K_M",
                    PROMPT_SPEED,
                    "token/s",
                    13.74,
                    ["ai-benchmarks-42"],
                )
            ],
        )  # fmt: skip
    )
    # Four Framework Desktops over 2.5 Gbit/s; 7 ms of software per hop, as in the studies.
    cluster_link = (0.007, 2500 * MBIT)
    four = ("strix_128",) * 4
    out.append(
        case(
            "cluster-70b",
            four,
            "70b-q4km",
            prompt=1,
            steps=63,
            read="decode",
            link=cluster_link,
            rows=[
                row(
                    ["strix_128"],
                    "4 × Framework Desktop over 2.5 Gbit/s, llama.cpp",
                    _70B_Q4KM,
                    DECODE,
                    "token/s",
                    4.42,
                    ["cluster"],
                    used=True,
                    note="The 7 ms of software per hop were worked out from this cluster.",
                )
            ],
        )  # fmt: skip
    )
    out.append(
        case(
            "cluster-405b",
            four,
            "405b-q4km",
            prompt=1,
            steps=31,
            read="decode",
            link=cluster_link,
            rows=[
                row(
                    ["strix_128"],
                    "4 × Framework Desktop over 2.5 Gbit/s, llama.cpp",
                    "Llama 3.1 405B, Q4_K_M",
                    DECODE,
                    "token/s",
                    0.70,
                    ["cluster"],
                )
            ],
        )  # fmt: skip
    )
    for name, gbit, measured in (
        ("cluster-405b-prompt", 2.5, 3.99),
        ("cluster5g-405b-prompt", 5, 4.62),
    ):
        out.append(
            case(
                name,
                four,
                "405b-q4km",
                prompt=512,
                steps=0,
                read="prompt",
                link=(0.007, gbit * 1000 * MBIT),
                rows=[
                    row(
                        ["strix_128"],
                        f"4 × Framework Desktop over {gbit} Gbit/s, llama.cpp",
                        "Llama 3.1 405B, Q4_K_M",
                        PROMPT_SPEED,
                        "token/s",
                        measured,
                        ["cluster"],
                    )
                ],
            )  # fmt: skip
        )
    for key, label in (("dgx", "DGX Spark"), ("m2ultra", "M2 Ultra")):
        _, totals = C.BATCHED[label]
        for i, total in enumerate(totals):
            batch = 2**i
            out.append(
                case(
                    f"{key}-batch{batch}",
                    (key,),
                    "qwen2.5-7b-q8",
                    prompt=4096,
                    steps=32,
                    read="step",
                    batch=batch,
                    rows=[
                        row(
                            [key],
                            f"1 × {label}, {batch} sequence{'s' if batch > 1 else ''} at once",
                            "Qwen2.5 Coder 7B, Q8_0",
                            "Time per step",
                            "s",
                            round(total / 32, 6),
                            ["llama-benches"],
                            used=batch == 1,
                        )
                    ],
                )  # fmt: skip
            )
    # Petals: only what the delay adds to each step can be compared, the computers differ.
    for servers, fast, slow in ((3, 1.66, 1.23), (12, 1.24, 0.57)):
        layers = (1,) + tuple(31 // servers + (i < 31 % servers) for i in range(servers))
        note = (
            f"Extra time per step when the round trip grows from under 5 ms to 100 ms, "
            f"{servers} servers. The paper does not say how activations are forwarded; here "
            "they go straight from server to server, one hop more than there are servers."
        )
        both = dict(
            devices=("mac_m4_16",) * (servers + 1), model="7b", prompt=1, steps=8,
            read="extra", layers=layers,
        )  # fmt: skip
        out.append(
            {
                **case(
                    f"petals-{servers}",
                    rows=[
                        row(
                            [],
                            f"Petals, {servers} servers",
                            "BLOOM-176B",
                            "Extra time per step",
                            "s",
                            round(1 / slow - 1 / fast, 3),
                            ["petals"],
                            note=note,
                        )
                    ],
                    **both,
                ),
                "link": (0.001, 100 * MBIT),
                "slow_link": (0.05, 100 * MBIT),
            }  # fmt: skip
        )
    return out + moe_cases()


def simulate(task, output, link, reuse=False):
    """Token times and arrival of the run; with ``reuse``, from the saved run if it is of
    exactly these inputs."""
    latency, rate = link
    # A check is about speed. The published run fitted in the memory of its own machine,
    # which may be larger than what the studies assume usable, so no limit is applied here.
    devices = tuple(
        Device(
            replace(device_class(key), usable_memory_bytes=480 * GIB),
            Link("check", latency, rate, rate),
            i,
        )
        for i, key in enumerate(task["devices"])
    )
    layers = task["layers"]
    if layers is None and len(devices) > 1:
        total = MODELS[task["model"]]["layers"]
        share, extra = divmod(total, len(devices))
        layers = tuple(share + (i < extra) for i in range(len(devices)))
    if "offload" in task:  # mixture of experts: one operator per machine and step
        layers = moe_studies.even_split(MODELS[task["model"]]["layers"], len(devices))
        devices = moe_studies.staged_launch(devices, layers, task["offload"])
        # As for the card: the published machine held what it ran, so no limit is applied.
        devices = tuple(
            replace(d, device_class=replace(d.device_class, host_memory_bytes=480 * GIB))
            if d.device_class.host_memory_bytes
            else d
            for d in devices
        )
        workload, plan = moe_studies.moe_workload(
            devices,
            model=task["model"],
            prompt_length=task["prompt"],
            decode_steps=task["steps"],
            fuse_stages=True,
            layers=layers,
            offload=task["offload"],
        )
        hardware = moe_studies.processor_launch(build_hardware(task["name"], devices))
    else:
        workload, plan = pipeline(
            devices,
            model=task["model"],
            prompt_length=task["prompt"],
            decode_steps=task["steps"],
            batch=task["batch"],
            layers=layers,
        )
        hardware = build_hardware(task["name"], devices)
    config = SimulationConfig(network_mode="fluid", seed=0, max_events=20_000_000)
    if reuse and (found := saved(output, hardware, workload, plan, config)):
        return found
    result = run_experiment(hardware, workload, plan, config, output, overwrite=True)
    if result.status != "SUCCESS":
        raise RuntimeError(f"{task['name']}: {result.status} {result.failure_reason}")
    return token_times(result.requests[0]), result.requests[0]["arrival_s"]


def saved(output, hardware, workload, plan, config):
    """(token times, arrival) of a finished run of exactly these inputs, else None. It does
    not look at the simulator's code: use it only if that has not changed."""
    try:
        manifest = json.loads((output / "manifest.json").read_text())
        status = json.loads((output / "summary.json").read_text())["status"]
        with (output / "requests.csv").open() as lines:
            request = next(csv.DictReader(lines))
    except (FileNotFoundError, StopIteration):
        return None
    inputs = {"hardware": hardware, "workload": workload, "placement": plan, "config": config}
    if status != "SUCCESS" or any(
        manifest["hashes"][key] != value.digest() for key, value in inputs.items()
    ):
        return None
    request["markers"] = json.loads(request["markers"])
    return token_times(request), float(request["arrival_s"])


def execute(job):
    task, runs_dir, reuse = job
    output = runs_dir / "checks" / task["name"]
    times, arrival = simulate(task, output, task["link"], reuse)
    step = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else None
    if task["read"] == "prompt":
        value = task["prompt"] / (times[0] - arrival)
    elif task["read"] == "decode":
        value = 1 / step
    elif task["read"] == "step":
        value = step
    else:
        other = runs_dir / "checks" / f"{task['name']}-slow"
        slow, _ = simulate(task, other, task["slow_link"], reuse)
        value = (slow[-1] - slow[0]) / (len(slow) - 1) - step
        shutil.rmtree(other)  # only the value is used; no page points to this run
    return task["name"], value


def figure(value, unit, basis, *, sources=(), note=None, nominal=None):
    out = {"value": round(value, 6), "unit": unit, "basis": basis}
    if sources:
        out["sources"] = list(sources)
    if note:
        out["note"] = note
    if nominal:
        out["nominal"] = nominal
    return out


BASIS = {
    "measured": "benchmark",
    "community": "benchmark",
    "derived": "benchmark",
    "spec": "specification",
}


def sourced(entry, unit):
    """A figure of the source table with its basis and, if it has one, its source."""
    return figure(
        entry["value"],
        unit,
        BASIS.get(entry["basis"], "assumed"),
        sources=[entry["source"]] if "source" in entry else [],
        note=entry.get("note"),
    )


def usable(entry):
    return sourced(entry["usable_GiB"], "GiB")


def speeds(key, entry, table):
    """(memory bandwidth, compute, start-up per operation) as shown, with their origins."""
    c = R.REAL_DEVICE_CLASSES[key]
    spec = entry.get("spec_memory_GBps")
    nominal = spec["value"] if spec else None
    spec_src = [spec["source"]] if spec else []
    stand = entry.get("stand_in")
    if stand:
        src, basis = [stand["source"], *spec_src], "assumed"
        memory_note = compute_note = stand["note"]
    else:
        bench = entry["benchmark"]
        src, basis = [bench["source"], *spec_src], "benchmark"
        memory_note = f"From {bench['tg128']} token/s decode, Llama 2 7B Q4_0. {bench['note']}"
        compute_note = f"From {bench['pp512']} token/s on a 512-token prompt."
        measured = entry.get("measured_memory_GBps")
        if measured:  # the bandwidth was measured itself, not worked out from token speed
            src = [measured["source"], *spec_src]
            memory_note = measured["note"]
        other = entry.get("benchmark_other_formats", {}).get("F16")
        if other:
            rate = other.get("tg128", other.get("tg512"))
            memory_note += (
                f" Together with {rate} token/s for {other.get('model', 'the F16 file')}."
            )
            if "source" in other:
                src.append(other["source"])
    src = list(dict.fromkeys(src))
    memory = figure(
        c.memory_Bps / 1e9, "GB/s", basis, sources=src, note=memory_note, nominal=nominal
    )
    compute = figure(c.flops / 1e12, "TFLOP/s", basis, sources=src, note=compute_note)
    two_files = "benchmark_other_formats" in entry
    if two_files:
        start = figure(
            c.launch_s, "s", "benchmark", sources=src,
            note="Separated from the memory speed with a second file size of the same model.",
        )  # fmt: skip
    elif key == "strix_128":
        start = figure(
            c.launch_s, "s", "benchmark", sources=[bench["source"]],
            note="What remains of the measured decode time at the measured memory bandwidth.",
        )  # fmt: skip
    else:
        start = figure(
            c.launch_s, "s", "assumed",
            note=entry.get("launch_us", {}).get(
                "note",
                "Taken from the RTX 4090." if key == "rtx5090" else "As on the AGX Orin.",
            ),
        )  # fmt: skip
    return memory, compute, start


SHORT_RUN_NOTE = (
    "Simulated over 63 generated tokens (llama-bench's tg128, where that was used, measures 128)."
)


def checks_note(checks):
    """How the rows relate to the accuracy figures that the study texts quote."""
    formula = [abs(r[2]) for r in C.size_errors()]
    unused = [
        c
        for c in checks
        if "70B" in c["model"] and c["metric"] == DECODE and not c["used_for_calibration"]
    ]
    # The dense controls of the mixture-of-experts study are not part of that account.
    rows = [c for c in unused if not c["run_dir"].startswith("checks/moe-")]
    simulated = [abs(c["simulated"] / c["measured"] - 1) for c in rows]
    shared = sum("gpu-repo" in c["sources"] for c in rows)

    def figures(errors):
        mean = 100 * sum(errors) / len(errors)
        return (
            f"off by {mean:.0f} percent on average and by {100 * max(errors):.0f} percent at worst"
        )

    return (
        "The texts on this page also quote a second check: the same method, calculated with "
        f"formulas and not simulated, on {len(formula)} published 70B results that it had not "
        f"used, was {figures(formula)}. The rows here were simulated. Of them, leaving out the "
        f"{len(unused) - len(rows)} decode speeds listed as ordinary 70B models from the "
        f"mixture-of-experts sources, the {len(rows)} 70B decode speeds that were not used for "
        "any device figure were "
        f"{figures(simulated)}; {shared} of these are also among those {len(formula)}. "
        + moe_skip_note()
    )


# The desktops that the mixture-of-experts study also runs with more main memory.
LARGE_MEMORY_KEYS = tuple(moe_studies.SOURCE_KEYS[t] for t in moe_studies.LARGE_MEMORY_TAGS)


def large_memory_parts(host):
    """The main memory of those desktops as that study runs it: not a second product."""
    speed = moe_studies.SLOW_MEMORY_BPS / 1e9
    return [
        {
            "label": "Main memory with 192 GB installed (mixture-of-experts study only)",
            "memory": figure(
                moe_studies.LARGE_MEMORY_BYTES / 2**30,
                "GiB",
                "assumed",
                note="192 GB installed is assumed: no published run of such a desktop is used.",
            ),
            "bandwidth": figure(
                host["memory_GBps"]["value"],
                "GB/s",
                "assumed",
                note="Assumed to be as fast as with 64 GB, though it takes four memory modules.",
            ),
        },
        {
            "label": "The same at the four-module rate (mixture-of-experts study only)",
            "bandwidth": figure(
                round(speed, 1),
                "GB/s",
                "assumed",
                sources=["amd-9950x-memory"],
                note="The speed above times 3600/5600, AMD's stated rates for four and two "
                "memory modules on its Ryzen 9 9950X. The desktop here has an Intel processor. "
                "Copies over PCIe are then held to this speed too.",
            ),
        },
    ]


def price_note(key, r5):
    """What the file says of prices, without the sentence on a graphics card for the computers
    that have none."""
    sentences = r5["purchase_usd"]["note"].split(". ")[1:]  # the first repeats the label
    if key not in ("rtx4090", "rtx5090"):
        sentences = [t for t in sentences if "graphics card" not in t]
    return ". ".join(sentences)


def r5_figures(key, r5):
    """Power and price of a computer of the study of many requests, where it has them."""
    power, price = r5["device_power_assumed"].get(key), r5["purchase_usd"].get(key)
    if power is None or price is None:
        return []
    readings = sorted({r["source"] for r in r5["device_power"] if r["device"] == key})
    out = [
        {
            "label": label,
            **figure(power[field], "W", "assumed", sources=readings, note=power["why"]),
        }
        for label, field in (
            ("Power while computing, as assumed", "busy_W"),
            ("Power while computing, low assumption", "low_W"),
            ("Power while computing, high assumption", "high_W"),
            ("Power while waiting (idle)", "idle_W"),
        )
    ]
    out.append(
        {
            "label": "Price of one computer",
            **figure(
                price["value"],
                "USD",
                "assumed",
                sources=[price["source"]],
                note=f"{price['why']}. {price_note(key, r5)}",
            ),
        }
    )
    return out


def devices_table():
    data = R.load_sources()
    table, host = data["devices"], data["discrete_host"]
    out = []
    for key, entry in table.items():
        memory, compute, start = speeds(key, entry, table)
        part = {"memory": usable(entry), "bandwidth": memory, "compute": compute}
        other = [{"label": "Start-up of each operation", **start}]
        other += r5_figures(key, data["r5_sources"])
        if entry["kind"] == "discrete":
            pcie = entry["pcie_GBps"]
            parts = [
                {"label": "Graphics card", **part},
                {
                    "label": "Main memory and processor",
                    "memory": sourced(host["usable_memory_GiB"], "GiB"),
                    "bandwidth": sourced(host["memory_GBps"], "GB/s"),
                    "compute": sourced(host["cpu_TFLOPs"], "TFLOP/s"),
                },
            ]  # fmt: skip
            if key in LARGE_MEMORY_KEYS:
                parts += large_memory_parts(host)
            other.append(
                {"label": "PCIe", **figure(pcie["value"], "GB/s", BASIS.get(pcie["basis"], "assumed"),
                                           sources=[pcie["source"]], note=pcie["note"])}
            )  # fmt: skip
        else:
            parts = [{"label": "Unified memory", **part}]
        out.append({"key": key, "name": entry["name"], "parts": parts, "other": other})
    for key, name in CHECK_ONLY.items():
        c = fitted(key)
        source, note = fitted_from(key)
        out.append(
            {
                "key": key,
                "name": name,
                "parts": [
                    {
                        "label": "Unified memory",
                        "bandwidth": figure(
                            c.memory_Bps / 1e9, "GB/s", "benchmark", sources=[source], note=note
                        ),
                        "compute": figure(
                            c.flops / 1e12, "TFLOP/s", "benchmark", sources=[source], note=note
                        ),
                    }
                ],
                "other": [],
            }  # fmt: skip
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", nargs="+", help="run these checks again, without rewriting devices.json"
    )
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument(
        "--table-only",
        action="store_true",
        help="rewrite the devices and sources of devices.json and keep its checks, for a new "
        "device or source",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="take a saved run of the same inputs instead of running it; only if the "
        "simulator's code has not changed since",
    )
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    runs_dir = args.runs_dir.resolve()
    if args.table_only:
        kept = json.loads((args.results_dir / "devices.json").read_text())
        write(args.results_dir, kept["checks"], kept["checks_note"])
        return
    todo = [t for t in cases() if not args.only or t["name"] in args.only]
    if not todo:
        parser.error("no check has that name")
    values, failed = {}, []
    # Longest first, so that no long run is left to start when the others are done.
    order = sorted(todo, key=lambda t: -MODELS[t["model"]]["layers"] * (t["steps"] + 1))
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = {pool.submit(execute, (t, runs_dir, args.reuse)): t["name"] for t in order}
        for future in as_completed(futures):
            try:
                name, value = future.result()
            except Exception as error:  # report at once; the others still run
                failed.append(futures[future])
                print(f"FAILED {futures[future]}: {error}", flush=True)
                continue
            values[name] = value
            print(f"[{len(values)}/{len(todo)}] {name} {value:.4f}", flush=True)
    if failed:
        sys.exit(f"devices.json not written; failed checks: {sorted(failed)}")
    checks = []
    for task in todo:
        if task["read"] == "decode" and task["steps"] == 63:
            for entry in task["rows"]:
                if "simulated over" not in (entry["note"] or "").lower():
                    entry["note"] = f"{entry['note'] or ''} {SHORT_RUN_NOTE}".strip()
        for entry in task["rows"]:
            value = values[task["name"]]
            print(
                f"  {entry['setup']} | {entry['model']} | {entry['metric']}: measured "
                f"{entry['measured']} simulated {value:.4f} "
                f"({value / entry['measured'] - 1:+.1%})"
                + ("  [calibration]" if entry["used_for_calibration"] else "")
            )
            checks.append(
                entry
                | {
                    "simulated": round(value, 6),
                    "run_dir": f"checks/{task['name']}",
                    "command": "uv run python experiments/devices_export.py --only " + task["name"],
                }
            )
    if args.only:
        return
    write(args.results_dir, checks, checks_note(checks))


def write(results_dir, checks, note):
    data = R.load_sources()
    urls = data["moe_checks"]["sources"]
    listed = {entry["url"]: key for key, entry in data["sources"].items()}
    same = {key: listed[url] for key, url in urls.items() if url in listed}
    for entry in checks:
        entry["sources"] = list(dict.fromkeys(same.get(key, key) for key in entry["sources"]))
    cited = {key for entry in checks for key in entry["sources"]}
    sources = data["sources"] | {
        key: {"title": MOE_SOURCES[key][0], "url": url, "note": MOE_SOURCES[key][1]}
        for key, url in urls.items()
        if key in cited and key not in data["sources"]
    }
    r5 = data["r5_sources"]  # prices, power and data centers: cited by the R5 study
    sources |= r5["sources"] | r5["purchase_sources"]
    read = dict.fromkeys((data["accessed"], data["moe_checks"]["accessed"], r5["accessed"]))
    out = {
        "schema_version": 1,
        "accessed": " and ".join(read),
        "sources": sources,
        "devices": devices_table(),
        "checks": checks,
        "checks_note": note,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "devices.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(results_dir / "devices.json")


if __name__ == "__main__":
    main()
