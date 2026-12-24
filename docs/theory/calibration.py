"""Effective speeds of real devices, derived from published llama.cpp benchmarks.

Standard library only. The billing rule is the simulator's (see predictions.py): one operator
costs launch + max(FLOP / throughput, bytes / memory speed). A benchmark of one model gives
two numbers, prompt tokens/s (pp512) and generated tokens/s (tg128); with a second file of the
same model whose weights are larger (F16 or Q8_0) the three unknowns can be separated:

    launch_s    time per operator that does not depend on the bytes (nine operators a layer)
    memory_Bps  effective memory speed
    flops       effective arithmetic rate while a prompt is processed

    uv run python docs/theory/calibration.py            # table and held-out tests
"""

from __future__ import annotations

import functools
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import predictions as P  # noqa: E402

GB = 1e9
OPS = 9  # operators per layer

APPLE = "https://github.com/ggml-org/llama.cpp/discussions/4167"
CUDA = "https://github.com/ggml-org/llama.cpp/discussions/15013"
GPUS = "https://github.com/XiongjieDai/GPU-Benchmarks-on-LLM-Inference"
STRIX = "https://community.frame.work/t/72521"
CLUSTER = "https://github.com/geerlingguy/ai-benchmarks/issues/21"
# Row "Qwen3 8B Q4_K_M": 355.5 tok/s pp512, 12.64 tok/s tg128, Orin Nano 8 GB, 25 W mode.
NANO = "https://turingpi.com/jetson-orin-nano-8gb-llm-benchmark/"
OLLAMA = "https://github.com/geerlingguy/ai-benchmarks"

LLAMA2_7B = dict(layers=32, hidden=4096, heads=32, kv_heads=32, intermediate=11008)
LLAMA3_8B = dict(layers=32, hidden=4096, heads=32, kv_heads=8, intermediate=14336)
LLAMA3_70B = dict(layers=80, hidden=8192, heads=64, kv_heads=8, intermediate=28672)
LLAMA3_405B = dict(layers=126, hidden=16384, heads=128, kv_heads=8, intermediate=53248)

# Bits per weight of the layers. Q4_0 and Q8_0 store 32 weights in 18 and 34 bytes. Q4_K_M
# mixes formats: the value makes the layers equal the published file (4.58 GiB for 8B,
# 39.59 GiB for 70B) less the embedding table and the output matrix.
Q4_0, Q8_0, F16 = 4.5, 8.5, 16.0
Q4_K_M_8B, Q4_K_M_70B, Q4_K_M_405B = 4.88, 4.82, 4.78


def model(shape, bits):
    return P.Model(**shape, weight_bits=bits)


def decode_s(m, dev, tokens=128, start=0):
    """Mean time per generated token of llama-bench's tg test (empty context at the start)."""
    times = [sum(P.layer_time(m, dev, 1, start + k)[:2]) for k in range(1, tokens + 1)]
    return m.layers * sum(times) / tokens


def prompt_s(m, dev, tokens=512, context=None):
    return m.layers * sum(P.layer_time(m, dev, tokens, context or tokens)[:2])


def bisect(low, high, too_low):
    for _ in range(200):
        mid = math.sqrt(low * high)
        low, high = (mid, high) if too_low(mid) else (low, mid)
    return math.sqrt(low * high)


def decode_bytes(m, tokens=128, start=0):
    """Mean bytes read and written per generated token."""
    ops = (P.layer_ops(m, 1, start + k) for k in range(1, tokens + 1))
    return m.layers * sum(nbytes for layer in ops for _, _, nbytes in layer) / tokens


def fit(points, pp=None, *, launch_s=None, memory_Bps=None):
    """Device that reproduces the benchmarks under the simulator's billing.

    ``points`` = [(model, generated tokens/s)], one or two of them; ``pp`` = (model, prompt
    tokens/s at 512). With one point either ``launch_s`` or ``memory_Bps`` must be given.
    PROVED while every operator of a generated token is limited by memory (true for every
    device here): the time is then launches * launch_s + bytes / memory_Bps, linear in both.
    """
    (m1, r1), *rest = points
    b1, n1 = decode_bytes(m1), m1.layers * OPS
    if rest:
        (m2, r2) = rest[0]
        b2, n2 = decode_bytes(m2), m2.layers * OPS
        memory_Bps = (n1 * b2 - n2 * b1) / (n1 / r2 - n2 / r1)
        launch_s = (1 / r1 - b1 / memory_Bps) / n1
        if launch_s < 0:
            raise ValueError("the larger file is slower than its size explains")
    elif memory_Bps is not None:
        launch_s = max(0.0, (1 / r1 - b1 / memory_Bps) / n1)
    else:
        memory_Bps = b1 / (1 / r1 - n1 * launch_s)
    flops = 1e18
    if pp:
        m, rate = pp
        flops = bisect(
            1e10, 1e18, lambda x: prompt_s(m, P.Dev(x, memory_Bps, launch_s)) > 512 / rate
        )
    return P.Dev(flops, memory_Bps, launch_s)


# --------------------------------------------------------------------------------------
# Published figures
# --------------------------------------------------------------------------------------

# GPUS, tg512 and pp512: (set-up, 8B Q4_K_M tg, pp, 8B F16 tg, 70B Q4_K_M tg, pp). Read on
# 2026-12-19. "* n" means n cards in one computer with the layers divided among them.
SIZES = (
    ("3090 24GB * 2", 111.67, 3336.37, 47.72, 16.57, 357.32),
    ("4090 24GB * 2", 124.65, 7003.51, 53.64, 19.22, 839.43),
    ("3090 24GB * 4", 108.66, 3742.66, 47.07, 17.07, 300.79),
    ("4090 24GB * 4", 120.32, 6748.96, 53.1, 19.8, 834.74),
    ("3090 24GB * 6", 104.17, 3359.99, 46.23, 17.09, 456.95),
    ("4090 24GB * 8", 118.09, 6172.06, 52.51, 18.94, 812.95),
    ("RTX A6000 48GB", 105.39, 3780.55, 40.71, 14.71, 482.19),
    ("RTX 6000 Ada 48GB", 133.44, 5791.74, 52.32, 18.52, 565.98),
    ("A40 48GB", 91.27, 3324.98, 34.26, 11.6, 209.38),
    ("L40S 48GB", 115.55, 6035.24, 43.69, 15.46, 673.63),
    ("RTX 4000 Ada 20GB * 4", 56.64, 2413.07, 20.65, 7.36, 282.28),
    ("A100 PCIe 80GB", 140.62, 5981.04, 54.84, 22.31, 744.12),
    ("A100 SXM 80GB", 135.04, 5947.64, 53.49, 24.61, 817.58),
    ("H100 PCIe 80GB", 145.55, 8125.45, 68.03, 25.03, 1012.73),
    ("RTX 5000 Ada 32GB * 4", 84.07, 4671.34, 32.1, 11.51, 502.37),
    ("RTX A6000 48GB * 4", 96.48, 3712.99, 39.34, 14.44, 496.08),
    ("RTX 6000 Ada 48GB * 4", 121.21, 6640.86, 50.61, 18.13, 656.61),
    ("A40 48GB * 4", 85.91, 3321.27, 33.6, 11.99, 236.86),
    ("L40S 48GB * 4", 107.53, 6125.69, 42.7, 15.12, 591.05),
    ("A100 PCIe 80GB * 4", 119.28, 6076.58, 51.63, 22.91, 771.28),
    ("A100 SXM 80GB * 4", 99.73, 4850.88, 45.53, 19.87, 468.86),
    ("H100 PCIe 80GB * 4", 123.08, 8054.58, 64.0, 26.4, 1048.29),
    ("M1 Max 32-Core GPU 64GB", 35.73, 408.23, 18.75, 4.34, 34.96),
    ("M2 Ultra 76-Core GPU 192GB", 78.81, 994.04, 36.9, 12.48, 118.79),
    ("M3 Max 40-Core GPU 64GB", 48.97, 693.32, 22.04, 7.65, 70.19),
)
# An M1 Max with 64 GB needs two thirds of its memory for this 70B file; the same chip is
# published at 7.25 token/s in OLLAMA. Left out of the summary, not out of the table.
LEFT_OUT = "M1 Max 32-Core GPU 64GB"

# Llama 2 7B: tg128 and pp512 of Q4_0, tg128 of a larger file (shape, bits, tokens, rate).
APPLE_F16 = (LLAMA2_7B, F16, 128)
GPU_F16 = (LLAMA3_8B, F16, 512)
NANO_8B = dict(layers=36, hidden=4096, heads=32, kv_heads=8, intermediate=12288)  # Qwen3 8B
GIB = 2**30
DEVICES = {
    # name: (tg128, pp512, second point or assumption, usable GiB, bus bytes/s)
    "Mac mini M4 16 GB": (24.11, 221.29, (APPLE_F16, 7.43), 12, None),
    "Mac mini M6 32 GB": (35.74, 988.93, (APPLE_F16, 11.59), 24, None),
    "Mac mini M5 Pro 64 GB": (67.59, 1340.44, (APPLE_F16, 21.39), 56, None),
    "Jetson AGX Orin 64 GB": (35.88, 1171.96, dict(launch_s=17e-6), 60, None),
    "Strix Halo 128 GB": (46.5, 998.0, dict(memory_Bps=215e9), 110, None),
    "RTX 3090 desktop": (161.89, 5560.06, (GPU_F16, 47.40), 23.5, 24e9),
    "RTX 4090 desktop": (188.96, 14770.63, (GPU_F16, 54.84), 23.5, 24e9),
    "RTX 5090 desktop": (300.40, 14970.15, "RTX 4090 desktop", 31.5, 56.3e9),
    # Added on 2026-12-23 for the comparison with measurements (section 19.10). 95 GiB: what the
    # measurement gave vLLM, 80 percent of 128 GB (102.4 GB).
    "DGX Spark 128 GB": (56.74, 3661.37, "RTX 4090 desktop", 95, None),
}
LATER = ("DGX Spark 128 GB",)  # not in the tables locked before
HOST = P.Dev(1e12, 60e9, 5e-6, 56 * GIB)  # assumed: processor and main memory of a desktop


def device(name):
    if name == "Jetson Orin NX 16 GB":  # assumed equal to an Orin Nano: Qwen3 8B, see NANO
        m = model(NANO_8B, 4.80)
        d = fit([(m, 12.6)], (m, 355.0), launch_s=17e-6)
        return P.Dev(d.flops, d.mem_Bps, d.launch_s, 14 * GIB, name)
    rate, pp, extra, usable, _ = DEVICES[name]
    m = model(LLAMA2_7B, Q4_0)
    points, known = [(m, rate)], {}
    if isinstance(extra, tuple):
        (shape, bits, tokens), other = extra
        larger = model(shape, bits)
        # the published rate is a mean over ``tokens`` contexts; bring it to 128
        shift = decode_bytes(larger, tokens) / decode_bytes(larger)
        points.append((larger, other * (shift if tokens != 128 else 1)))
    elif isinstance(extra, str):
        known = dict(launch_s=device(extra).launch_s)
    else:
        known = extra
    d = fit(points, (m, pp), **known)
    return P.Dev(d.flops, d.mem_Bps, d.launch_s, usable * GIB, name)


# --------------------------------------------------------------------------------------
# Held-out tests
# --------------------------------------------------------------------------------------

# 70B Q4_K_M, generated tokens/s and prompt tokens/s at 512, not used in any fit.
HELD_OUT = (
    ("RTX 4090 desktop", "two cards in one computer", 19.22, None, GPUS),
    ("RTX 3090 desktop", "two cards in one computer", 16.57, None, GPUS),
    ("Strix Halo 128 GB", "alone, Vulkan", 5.0, None, STRIX),
    ("Strix Halo 128 GB", "alone, HIP", 4.5, 94.7, STRIX),
    ("Strix Halo 128 GB", "alone, Vulkan, another tester", 5.01, None, CLUSTER),
)
APPLE_70B = (  # tg128 of 7B Q4_0, F16, pp512; published 70B with ollama (format not stated)
    ("M1 Max", 61.19, 23.03, 530.06, 7.25),
    ("M1 Ultra", 83.73, 37.01, 1030.04, 9.84),
    ("M3 Ultra", 92.14, 39.78, 1471.24, 14.08),
)
# Batched decoding of Qwen2.5 Coder 7B Q8_0 after 4096 prompt tokens, seconds for 32 tokens
# with 1, 2, 4, 8, 16 and 32 sequences; github.com/ggml-org/llama.cpp, benches/.
BATCHED = {
    "DGX Spark": (1.831, (1.125, 1.253, 1.380, 1.617, 2.081, 2.814)),
    "M2 Ultra": (2.730, (0.431, 0.524, 0.662, 1.158, 1.901, 2.325)),
}
QWEN2_7B = dict(layers=28, hidden=3584, heads=28, kv_heads=4, intermediate=18944)


# Batched decoding of Phi-4 mini Q4_K_M (2.31 GiB) with 1, 2, 4 ... 128 sequences: prompt
# token/s, then seconds for 128 tokens after a 128-token prompt. Read on 2026-12-19.
BATCHES = "https://github.com/ggml-org/llama.cpp/discussions/18030"
PHI4_MINI = model(
    dict(layers=32, hidden=3072, heads=24, kv_heads=8, intermediate=8192), 6.16
)  # fmt: skip  # the whole file as layers: its embedding is read for every token as the output matrix
PARALLEL = {
    "RTX 3090": (7058, (0.545, 0.721, 0.980, 1.517, 1.073, 1.344, 2.085, 4.124)),
    "RTX 3060": (3580, (1.185, 1.479, 2.237, 3.714, 3.036, 4.520, 7.852, 15.595)),
    "desktop processor (285K)": (230, (4.986, 7.682, 8.738, 11.863, 17.28, 27.726, 55.208, 110.682)),
}  # fmt: skip


# The same tests with 256 sequences. Only the tables of desktop() use them.
PARALLEL_256 = {"RTX 3090": 9.583, "RTX 3060": 36.385, "desktop processor (285K)": 226.738}


def parallel_factors(name, largest=128):
    """(device fitted to one sequence, published / predicted time per step of every batch)."""
    rate, seconds = PARALLEL[name]
    if largest == 256:
        seconds = (*seconds, PARALLEL_256[name])
    memory = decode_bytes(PHI4_MINI, 128, 128) / (seconds[0] / 128)
    flops = bisect(
        1e10, 1e18, lambda x: prompt_s(PHI4_MINI, P.Dev(x, memory)) > 512 / rate
    )  # fmt: skip
    d = P.Dev(flops, memory)
    return d, [
        t / 128 / (PHI4_MINI.layers * sum(P.layer_time(PHI4_MINI, d, 1, 192, batch=2**i)[:2]))
        for i, t in enumerate(seconds)
    ]


def batch_slowdown(batch, name="RTX 3090", largest=128):
    """How much longer than the simulator says a step of ``batch`` sequences takes, from the
    measurement of ``name`` (None: the simulator itself); linear in log(batch), constant beyond
    ``largest``. It is a ratio of whole step times, so ``P.slower`` applies it to all the time
    the processor spends: arithmetic, its own memory and the fixed cost per operator. Re-reading
    over the bus and the network stay as they are. A transfer of one small
    model's ratio to the 70B model and to other cards: APPROX."""
    if name is None:
        return 1.0
    factors = _factors(name, largest)
    x = min(math.log2(batch), len(factors) - 1)
    i = min(int(x), len(factors) - 2)
    return factors[i] + (x - i) * (factors[i + 1] - factors[i])


@functools.cache
def _factors(name, largest):
    return parallel_factors(name, largest)[1]


def size_errors():
    """Predicted / published 70B rates from two 8B files, and from one file alone."""
    q, f, big = (
        model(LLAMA3_8B, Q4_K_M_8B), model(LLAMA3_8B, F16), model(LLAMA3_70B, Q4_K_M_70B),
    )  # fmt: skip
    shift = decode_bytes(f) / decode_bytes(f, 512)
    rows = []
    for name, rate, pp, rate_f, rate70, pp70 in SIZES:
        two = fit([(q, rate), (f, rate_f)], (q, pp))
        one = fit([(q, rate)], (q, pp), launch_s=0.0)
        rows.append((
            name, two, 1 / decode_s(big, two, 512) / rate70 - 1,
            1 / decode_s(big, one, 512) / rate70 - 1, 512 / prompt_s(big, two) / pp70 - 1,
        ))  # fmt: skip
    assert 0.9 < shift < 1
    return rows


def batched_errors(name):
    """Predicted / published time per step of a batch, after fitting the single sequence."""
    m = model(QWEN2_7B, Q8_0)
    prompt, totals = BATCHED[name]
    memory = decode_bytes(m, 32, 4096) / (totals[0] / 32)

    def prompt_time(flops):
        d = P.Dev(flops, memory)
        return prompt_s(m, d, 2048, 2048) + prompt_s(m, d, 2048, 4096)

    d = P.Dev(bisect(1e10, 1e18, lambda x: prompt_time(x) > prompt), memory)
    return [
        m.layers * sum(P.layer_time(m, d, 1, 4112, batch=2**i)[:2]) / (total / 32) - 1
        for i, total in enumerate(totals)
    ]


# --------------------------------------------------------------------------------------
# Predictions for the study
# --------------------------------------------------------------------------------------

STUDY = model(LLAMA3_70B, 4.5)  # the study's "70b"
SOFTWARE_S = 0.007  # per hop between computers, from CLUSTER: 5.5 to 6.7 ms
UP, DOWN = 12.5e6, 37.5e6  # 100 and 300 Mbit/s
GROUPS = (
    ("Mac mini M4 16 GB", 4), ("Jetson Orin NX 16 GB", 3), ("Mac mini M6 32 GB", 2),
    ("RTX 3090 desktop", 2), ("RTX 4090 desktop", 2), ("RTX 5090 desktop", 2),
)  # fmt: skip
LARGE = ("Mac mini M5 Pro 64 GB", "Jetson AGX Orin 64 GB", "Strix Halo 128 GB")
CARDS = ("RTX 3090 desktop", "RTX 4090 desktop", "RTX 5090 desktop")


def bus(name, host_Bps=math.inf):
    """The link between main memory and the card; a copy cannot outrun the memory it reads."""
    return ((5e-6, min(DEVICES[name][4], host_Bps)),)


def fused(dev, layers):
    """The device for stage-level operators: one launch has to cover nine per layer."""
    return P.Dev(dev.flops, dev.mem_Bps, OPS * layers * dev.launch_s, dev.mem_bytes, dev.name)


def sharing(name, count, delay_s, stage_level=False):
    d = device(name)
    devs = [fused(d, n) if stage_level else d for n in P.even_split(STUDY.layers, count)]
    hop = ((delay_s + SOFTWARE_S, min(UP, DOWN)),)
    if name in CARDS:
        hop = bus(name) + hop + bus(name)
    return devs, [hop] * count


def one_request(devs, hops, steps=64, m=STUDY):
    r = P.pipeline_request(m, devs, hops, prompt_length=256, decode_steps=steps)
    return r["ttft_s"], r["tpot_s"]


def card_alone(name, host=HOST):
    """(layers on the card, first token, time per token) with the processor running the rest,
    and (first token, time per token) with the rest re-read over the bus."""
    d, link = device(name), bus(name, host.mem_Bps)
    for kept in range(STUDY.layers, 0, -1):
        r = P.lone_round(STUDY, d, host, link, kept, 0, prompt_length=256,
                         output_tokens=65, batch=1)  # fmt: skip
        if r["fits"]:
            break
    again = P.spill_best_total(STUDY, d, link, d.mem_bytes, prompt_length=256,
                               output_tokens=65, ttft_max_s=1e9, tpot_max_s=1e9, max_batch=1)  # fmt: skip
    return (kept, r["ttft_s"], r["tpot_s"]), again[2:4]


def best_load(job):
    """Largest total token/s with the prompts included: (rate, batch, batches, TTFT, TPOT)."""
    kind, name, count, out, level = job
    ttft, tpot = P.THRESHOLDS[level]
    args = dict(prompt_length=256, output_tokens=out, ttft_max_s=ttft, tpot_max_s=tpot)
    if kind == "reread":
        r = P.spill_best_total(STUDY, device(name), bus(name), device(name).mem_bytes,
                               max_batch=160, **args)  # fmt: skip
        return r and (r[0], r[1], 1, r[2], r[3])
    if kind == "share":
        devs, hops = sharing(name, count, 0.03, stage_level=True)
        r = P.best_total(STUDY, devs, hops, max_groups=24, **args)
    else:
        devs = [fused(device(name), STUDY.layers)]
        r = P.best_total(STUDY, devs, [], max_batch=160, max_groups=2, **args)
    return r and (
        r["run_tokens_per_s"], r["batch"], r["groups"], r["ttft_last_s"], r["tpot_s"],
    )  # fmt: skip


# --------------------------------------------------------------------------------------
# Added after the first table was committed, still before any simulator run
# --------------------------------------------------------------------------------------

LARGER = model(LLAMA3_405B, 4.5)  # more than any single device here can hold
LARGER_GROUPS = (
    ("Mac mini M5 Pro 64 GB", 4), ("Mac mini M5 Pro 64 GB", 5), ("Strix Halo 128 GB", 2),
)  # fmt: skip


def larger_group(name, count, delay_s, rate_Bps=UP, steps=8):
    """(first token s, time per token s, free bytes on the fullest device) for LARGER."""
    d = device(name)
    hops = [((delay_s + SOFTWARE_S, rate_Bps),)] * count
    sizes = dict(prompt_length=256, decode_steps=steps, batch=1)
    free = min(
        d.mem_bytes - n * LARGER.layer_weight_bytes()
        - P.working_bytes(LARGER, n, first_stage=i == 0, **sizes)
        for i, n in enumerate(P.even_split(LARGER.layers, count))
    )  # fmt: skip
    return *one_request([d] * count, hops, steps, LARGER), free


def limited_load(job, host_flops=HOST.flops, host_slow=None, largest=128):
    """Largest total token/s of one way to serve many requests within the tolerable limits:
    (rate, batch, batches, first token, steady time per token), or None.

    ``cap``: most sequences in one batch; ``total``: most sequences on one computer alone, so
    a group of two may hold twice as many in all its batches. ``slow``: None bills the steps
    as the simulator does, a name in PARALLEL slows them as measured on that processor.
    ``kind``: "share" (two computers), "reread", "host" (the processor runs some layers) and
    "mixed" (the same with two batches, which the simulator's default scheduler cannot do).
    ``host_slow``: the entry of PARALLEL for the processor, if not ``slow``;
    ``largest``: see ``batch_slowdown``."""
    kind, name, out, cap, total, slow, host_Bps, bus_Bps = job
    ttft, tpot = P.THRESHOLDS["tolerable"]
    args = dict(prompt_length=256, output_tokens=out, ttft_max_s=ttft, tpot_max_s=tpot,
                slow=functools.partial(batch_slowdown, name=slow, largest=largest))  # fmt: skip
    d, cap = device(name), min(cap, total)
    link = ((5e-6, bus_Bps),) if bus_Bps else bus(name, host_Bps)
    host = P.Dev(host_flops, host_Bps, HOST.launch_s, HOST.mem_bytes)
    if kind == "share":
        devs, hops = sharing(name, 2, 0.03, stage_level=True)
        # every pair with batch * batches <= 2 * total lies in one of these boxes
        boxes = {(min(cap, 2 * total // g), g) for g in range(1, 25) if g <= 2 * total}
        best = None
        for batch in {b for b, _ in boxes}:
            groups = max(g for b, g in boxes if b == batch)
            r = P.best_total(STUDY, devs, hops, max_batch=batch, max_groups=groups, **args)
            if r and (best is None or r["run_tokens_per_s"] > best["run_tokens_per_s"]):
                best = r
        return best and (best["run_tokens_per_s"], best["batch"], best["groups"],
                         best["ttft_last_s"], best["tpot_s"])  # fmt: skip
    if kind == "reread":
        r = P.spill_best_total(STUDY, d, link, d.mem_bytes, max_batch=cap, **args)
        return r and (r[0], r[1], 1, r[2], r[3])
    groups = 2 if kind == "mixed" else 1
    if slow and host_slow:
        args["slow_cpu"] = functools.partial(batch_slowdown, name=host_slow, largest=largest)
    if total < groups:
        return None
    r = P.lone_best(
        STUDY, d, host, link, groups=groups, max_batch=min(cap, total // groups, 40), **args
    )
    return r and (r[0], r[3], groups, r[4], r[5])


def processor_rate():
    """A lone desktop whose processor computes as fast as the one measured in PARALLEL."""
    d = parallel_factors("desktop processor (285K)")[0]
    print("\nthe same ratio, batch at most 8, against the better of re-reading and a processor of"
          f"\n1 TFLOP/s and 60 GB/s (used) | {d.flops / 1e12:.2f} TFLOP/s and {d.mem_Bps / 1e9:.0f} GB/s"
          " (Core Ultra 9 285K, derived)")  # fmt: skip
    for slow in (None, "RTX 3090"):
        for n in CARDS[:2]:
            for out in (65, 256):
                key = (n, out, 8, 160, slow)
                shared = limited_load(("share", *key, 60e9, None))[0] / 2
                again = limited_load(("reread", *key, 60e9, None))[0]
                cells = []
                for flops, speed in ((HOST.flops, HOST.mem_Bps), (d.flops, d.mem_Bps)):
                    r = limited_load(("host", *key, speed, None), flops)
                    cells.append(f"{shared / max(again, r[0]):.2f}")
                print(f"    {n}, {out} out, {'slowed' if slow else 'simulator'}: "
                      + " | ".join(cells))  # fmt: skip


def revised_single():
    """Answers to the source review, all for one request of 70b."""
    import statistics

    print("\nreview of the sources: one request, 70b, prompt 256, 64 decode steps")
    errors = [row[2] for row in size_errors()]
    print(f"  70B from 8B files, all {len(errors)} set-ups: mean absolute"
          f" {statistics.mean(map(abs, errors)):.1%}, median {statistics.median(errors):+.1%},"
          f" {min(errors):+.1%} to {max(errors):+.1%}")  # fmt: skip
    print("  a desktop alone, its processor running the overflow, against two sharing at 30 ms:")
    mac = one_request([device(LARGE[0])], [])[1]
    for name in CARDS:
        shared = one_request(*sharing(name, 2, 0.03))[1]
        base = one_request(*sharing(name, 2, -SOFTWARE_S))[1]
        again, cells = card_alone(name)[1][1], []
        for speed in (50, 60, 80, 90, 100):
            host = P.Dev(HOST.flops, speed * 1e9, HOST.launch_s, HOST.mem_bytes)
            alone, best = card_alone(name, host)[0][2], min(b for *_, b in card_alone(name, host))
            cells.append(f"{speed} GB/s {alone:.4f} s, {best / shared:.2f} times,"
                         f" equal at {500 * (best - base) - 7:.0f} ms")  # fmt: skip
        print(f"    {name} ({shared:.4f} s sharing, {mac / shared:.2f} times a {LARGE[0]};"
              f" re-reading {again:.4f} s): " + "; ".join(cells))  # fmt: skip

    agx, nx = device("Jetson AGX Orin 64 GB"), device("Jetson Orin NX 16 GB")
    # half the memory speed; 1024 cores at 918 MHz against 2048 at 1300 MHz
    scaled = P.Dev(agx.flops * 0.353, agx.mem_Bps / 2, agx.launch_s, nx.mem_bytes, nx.name)
    print("  3 x Orin NX 16 GB sharing at 5, 30, 100 ms, first token / time per token:")
    for label, d in (("as an Orin Nano in its 25 W mode (used)", nx),
                     ("as a scaled AGX Orin", scaled)):  # fmt: skip
        cells = []
        for ms in (5, 30, 100):
            hops = [((ms / 1e3 + SOFTWARE_S, UP),)] * 3
            a, b = one_request([d] * 3, hops)
            cells.append(f"{a:.2f} / {b:.4f}")
        print(f"    {label}, {d.mem_Bps / 1e9:.1f} GB/s, {d.flops / 1e12:.1f} TFLOP/s: "
              + ", ".join(cells))  # fmt: skip

    print("  same room, 0.2 ms, 1 Gbit/s, first token / time per token:")
    for name, count in GROUPS:
        hop = ((0.0002 + SOFTWARE_S, 125e6),)
        hop = bus(name) + hop + bus(name) if name in CARDS else hop
        a, b = one_request([device(name)] * count, [hop] * count)
        print(f"    {count} x {name}: {a:.2f} / {b:.4f}")

    print("  Macs at their default limit for the graphics processor (about 2/3 of the memory up"
          " to 32 GB, 3/4 above): GB left on the fullest device")  # fmt: skip
    for name, limit, m, count, batch, groups in (
        ("Mac mini M4 16 GB", 16 * 2 / 3, STUDY, 4, 1, 1),
        ("Mac mini M4 16 GB", 16 * 2 / 3, STUDY, 4, 1, 6),
        ("Mac mini M6 32 GB", 32 * 2 / 3, STUDY, 2, 1, 1),
        ("Mac mini M6 32 GB", 32 * 2 / 3, STUDY, 2, 5, 3),
        ("Mac mini M6 32 GB", 32 * 2 / 3, STUDY, 2, 7, 2),
        ("Mac mini M5 Pro 64 GB", 48, STUDY, 1, 15, 1),
        ("Mac mini M5 Pro 64 GB", 48, LARGER, 4, 1, 1),
        ("Mac mini M5 Pro 64 GB", 48, LARGER, 5, 1, 1),
    ):
        left = min(
            limit * GIB - n * m.layer_weight_bytes()
            - P.working_bytes(m, n, prompt_length=256, decode_steps=255 if batch * groups > 1 else 64,
                              batch=batch, groups=groups, first_stage=i == 0, fused=groups > 1)
            for i, n in enumerate(P.even_split(m.layers, count))
        )  # fmt: skip
        size = "405B" if m is LARGER else "70b"
        print(
            f"    {count} x {name} ({limit:.1f} GiB), {size}, {batch} x {groups}: {left / 1e9:+.2f}"
        )


def added():
    from concurrent.futures import ProcessPoolExecutor

    print("Additions to real_predictions.txt (docs/theory/predictions.md, section 15.6 and 15.7).")
    print("Written on 2026-12-19, after that table and before any simulator run of either.\n")
    m = LARGER
    print(f"a model no single device holds: 405B, 126 layers, hidden 16384, 4.5 bit,"
          f" {m.layers * m.layer_weight_bytes() / 1e9:.1f} GB of layers")  # fmt: skip
    print("  one request, prompt 256, 8 decode steps, 100 Mbit/s up, 7 ms of software per hop:"
          " first token s / time per token s")  # fmt: skip
    for name, count in LARGER_GROUPS:
        cells = []
        for label, delay, rate in (("same room", 0.0002, 125e6), ("5 ms", 0.005, UP),
                                   ("30 ms", 0.03, UP), ("100 ms", 0.1, UP)):  # fmt: skip
            a, b, _ = larger_group(name, count, delay, rate)
            cells.append(f"{label} {a:.2f} / {b:.4f}")
        base = larger_group(name, count, -SOFTWARE_S)[1]
        free = larger_group(name, count, 0.03)[2]
        print(f"  {count} x {name}: " + ", ".join(cells))
        limit = 1e3 * (1 - base) / count - 7
        print(f"    1 s per token is {f'reached at {limit:.0f} ms one way' if limit > 0 else 'never met'};"
              f" the fullest device has {free / 1e9:.1f} GB left")  # fmt: skip
    q = model(LLAMA3_405B, Q4_K_M_405B)
    strix = [device("Strix Halo 128 GB")] * 4
    hops = [((SOFTWARE_S, 2.5e9 / 8),)] * 4
    rate = 1 / P.pipeline_request(q, strix, hops, prompt_length=1, decode_steps=128)["tpot_s"]
    prompt = 512 / P.pipeline_request(q, strix, hops, prompt_length=512, decode_steps=0)["ttft_s"]
    print(f"  held out, 4 x Framework Desktop in one room: {rate:.2f} against 0.70 token/s"
          f" ({rate / 0.70 - 1:+.0%}); prompt {prompt:.1f} against 3.99 to 4.62 token/s")  # fmt: skip
    _, tg, f16, pp, _ = APPLE_70B[2]
    small = model(LLAMA2_7B, Q4_0)
    d = fit([(small, tg), (model(LLAMA2_7B, F16), f16)], (small, pp))
    rate = 1 / decode_s(q, d)
    print(f"  held out, M3 Ultra 512 GB alone: {rate:.2f} against 1.96 token/s ({rate / 1.96 - 1:+.0%})")  # fmt: skip

    revised_single()
    print("\ntime per step of a batch, published over predicted: 1, 2, 4, 8, 16, 32, 64, 128")
    for name in PARALLEL:
        d, factors = parallel_factors(name)
        print(f"  {name} ({d.mem_Bps / 1e9:.0f} GB/s, {d.flops / 1e12:.1f} TFLOP/s): "
              + ", ".join(f"{x:.2f}" for x in factors))  # fmt: skip

    print("\nprompt of the 70B model on a Strix Halo, predicted 96.7 token/s: published 94.7 (HIP,"
          " one tester), 34.2 to 36.4 (Vulkan) and 23.1 (ROCm, another tester)")  # fmt: skip

    no = 160  # no limit: the largest batch searched
    limits = [(8, no, "batch at most 8"), (16, no, "batch at most 16"), (no, no, "no limit")]
    limits += [(no, n, f"at most {2 * n} requests on both") for n in (1, 4, 8, 16, 32, 64)]
    kinds, slows = ("share", "reread", "host", "mixed"), (None, "RTX 3090", "RTX 3060")
    jobs = [(k, n, out, cap, total, slow, 60e9, None) for slow in slows for n in CARDS for out in (65, 256)
            for cap, total, _ in limits for k in kinds]  # fmt: skip
    speeds = (50e9, 60e9, 80e9, 90e9)
    jobs += [(k, n, out, cap, no, slow, host, None) for slow in slows[:2] for n in CARDS
             for out in (65, 256) for cap in (8, 16) for k in ("host", "mixed")
             for host in speeds if host != 60e9]  # fmt: skip
    jobs += [("reread", n, out, cap, no, slow, 60e9, 26e9) for slow in slows[:2]
             for n in CARDS[:2] for out in (65, 256) for cap in (8, 16, no)]  # fmt: skip
    with ProcessPoolExecutor(8) as pool:
        found = dict(zip(jobs, pool.map(limited_load, jobs), strict=True))

    def show(r):
        return f"{r[0]:.1f} ({r[1]} x {r[2]}, {r[3]:.1f} s, {r[4]:.3f} s)" if r else "none"

    print("\ntwo desktops sharing 70b against the same two alone, 30 ms, prompt 256, tolerable:")
    print("  total token/s of two sharing | of ONE alone re-reading | alone with the processor"
          " running some layers |\n  alone with two such batches (batch x batches, first token,"
          " time per token) | sharing over two alone,\n  by re-reading, by the better of the"
          " first two ways, by the best of three")  # fmt: skip
    for slow in slows:
        print("\n  " + (f"steps after the prompt slowed as measured on an {slow}" if slow
                        else "as the simulator bills them"))  # fmt: skip
        for n in CARDS:
            for out in (65, 256):
                print(f"   {n}, {out} out")
                for cap, total, label in limits:
                    share, *alone = (found[k, n, out, cap, total, slow, 60e9, None] for k in kinds)
                    rates = [r[0] if r else 0.0 for r in alone]
                    ratios = [share[0] / 2 / max(rates[:i]) for i in (1, 2, 3)]
                    print(f"    {label}: " + " | ".join(map(show, (share, *alone))) + " | "
                          + ", ".join(f"{x:.2f}" for x in ratios))  # fmt: skip

    print("\nthe same ratio when the lone desktop's main memory runs at 50 | 60 | 80 | 90 GB/s:"
          "\n  against the better of re-reading and the processor, against the best of three ways")  # fmt: skip
    for slow in slows[:2]:
        print(f"  {'slowed as on an ' + slow if slow else 'as the simulator bills'}")
        for n in CARDS:
            for out in (65, 256):
                for cap in (8, 16):
                    key = (n, out, cap, no, slow)
                    shared = found["share", *key, 60e9, None][0] / 2
                    again = found["reread", *key, 60e9, None][0]
                    cells = []
                    for host in speeds:
                        one, two = (found[k, *key, host, None] for k in ("host", "mixed"))
                        best = max(again, one[0] if one else 0.0)
                        cells.append(f"{shared / best:.2f}, "
                                     f"{shared / max(best, two[0] if two else 0.0):.2f}")  # fmt: skip
                    print(f"    {n}, {out} out, batch at most {cap}: " + " | ".join(cells))
    print("\nthe same ratio against re-reading when the bus runs at 26 instead of 24 GB/s")
    for slow in slows[:2]:
        for n in CARDS[:2]:
            for out in (65, 256):
                cells = []
                for cap, label in ((8, "8"), (16, "16"), (no, "no limit")):
                    shared = found["share", n, out, cap, no, slow, 60e9, None][0] / 2
                    one = found["reread", n, out, cap, no, slow, 60e9, 26e9]
                    cells.append(f"{label}: {shared / one[0]:.2f} (alone {one[1]} x 1)")
                print(f"    {n}, {out} out, {'slowed' if slow else 'simulator'}, batch at most "
                      + "; ".join(cells))  # fmt: skip
    processor_rate()


# The study's desktop from now on: a Core Ultra 9 285K, derived from PARALLEL and rounded.
DESKTOP = P.Dev(1.54e12, 64e9, 5e-6, 56 * GIB)


def desktop():
    """One request, and equal numbers of requests, with DESKTOP instead of HOST."""
    from concurrent.futures import ProcessPoolExecutor

    print(
        "Lone desktops with the processor of a Core Ultra 9 285K: 1.54 TFLOP/s, main memory 64 GB/s"
    )
    print("(derived from a published benchmark; docs/theory/predictions.md, section 15.8).")
    print("Written on 2026-12-20, without having seen a simulator result with this processor. Adds"
          "\nlimits on the batch, the requests served and batch 256 to real_predictions_desktop.txt.\n")  # fmt: skip
    print("one request, 70b, prompt 256, 64 decode steps: first token s / time per token s of one"
          "\ndesktop alone, two sharing at 30 ms, how many times as fast, delay at which they are equal")  # fmt: skip
    for name in CARDS:
        first, shared = one_request(*sharing(name, 2, 0.03))
        base = one_request(*sharing(name, 2, -SOFTWARE_S))[1]
        print(f"  {name}: sharing {first:.2f} / {shared:.4f}")
        for speed in (50, 64, 80, 90):
            host = P.Dev(DESKTOP.flops, speed * 1e9, DESKTOP.launch_s, DESKTOP.mem_bytes)
            (kept, a, b), again = card_alone(name, host)
            way = f"{80 - kept} layers on the processor"
            if again[1] < b:
                (a, b), way = again, "re-reading"
            print(f"    main memory {speed} GB/s: alone {a:.2f} / {b:.4f} ({way}), {b / shared:.2f}"
                  f" times, equal at {500 * (b - base) - 7:.0f} ms")  # fmt: skip

    print("\ntime per step of a batch, published over predicted: 1, 2, 4, 8, 16, 32, 64, 128, 256")
    for name in PARALLEL:
        print(f"  {name}: " + ", ".join(f"{x:.2f}" for x in parallel_factors(name, 256)[1]))

    no = 160
    limits = [(no, n, f"at most {2 * n} requests") for n in (1, 4, 8, 16, 32, 64)]
    limits += [(no, no, "no limit"), (8, no, "batch at most 8"), (16, no, "batch at most 16")]
    kinds, slows = ("share", "reread", "host", "mixed"), (None, "RTX 3090", "RTX 3060")
    jobs = [(k, n, out, cap, total, slow, DESKTOP.mem_Bps, None) for n in CARDS for out in (65, 256)
            for cap, total, _ in limits for slow in slows for k in kinds]  # fmt: skip
    load = functools.partial(limited_load, host_flops=DESKTOP.flops, largest=256,
                             host_slow="desktop processor (285K)")  # fmt: skip
    with ProcessPoolExecutor(8) as pool:
        found = dict(zip(jobs, pool.map(load, jobs), strict=True))

    def show(r):
        return f"{r[0]:.1f} ({r[1]} x {r[2]}, {r[3]:.1f} s, {r[4]:.3f} s)"

    print("\nmany requests, 30 ms, prompt 256, tolerable limits: total token/s of two desktops sharing"
          "\nover the same two alone. Each alone takes the faster of re-reading and letting the"
          "\nprocessor run some layers. Round brackets: if it could also run two batches at once, which"
          "\nthe simulator's default scheduler cannot do. Square brackets: requests actually served at"
          "\nonce by two sharing : by the two alone together")  # fmt: skip
    print("  simulator | all time of the card and the processor after the prompt lengthened as"
          " measured on an\n  RTX 3090 | on an RTX 3060 (the processor as measured on the 285K itself)"
          " || loads in the simulator:\n  total token/s of two sharing, of one alone")  # fmt: skip
    for n in CARDS:
        for out in (65, 256):
            print(f"  {n}, {out} out")
            for cap, total, label in limits:
                cells, loads = [], ""
                for slow in slows:
                    key = (n, out, cap, total, slow, DESKTOP.mem_Bps, None)
                    share, again, host, mixed = (found[k, *key] for k in kinds)
                    best = max((again, host), key=lambda r: r[0])
                    both = max(best[0], mixed[0] if mixed else 0.0)
                    cells.append(f"{share[0] / 2 / best[0]:.2f} ({share[0] / 2 / both:.2f})"
                                 f" [{share[1] * share[2]}:{2 * best[1]}]")  # fmt: skip
                    if slow is None:
                        way = "re-reading" if best is again else "processor"
                        loads = f"{show(share)}, {show(best)} {way}"
                print(f"    {label}: " + " | ".join(cells) + " || " + loads)


def main():
    import statistics
    from concurrent.futures import ProcessPoolExecutor

    print("Real devices from published benchmarks (docs/theory/predictions.md, section 15).")
    print("Written on 2026-12-19 without having seen any simulator result of these devices.\n")
    print("effective speeds (Llama 2 7B, Q4_0 plus a larger file where published)")
    for name in (*(x for x in DEVICES if x not in LATER), "Jetson Orin NX 16 GB"):
        d = device(name)
        print(f"  {name}: memory {d.mem_Bps / 1e9:.1f} GB/s, {1e6 * d.launch_s:.1f} us per operator,"
              f" {d.flops / 1e12:.1f} TFLOP/s")  # fmt: skip

    print("\nheld out: 70B Q4_K_M predicted from 8B files of the same source (error)")
    rows = size_errors()
    for name, d, two, one, pp in rows:
        print(f"  {name}: token/s {two:+.1%} (one file only {one:+.1%}), prompt {pp:+.1%};"
              f" memory {d.mem_Bps / 1e9:.0f} GB/s, {1e6 * d.launch_s:.1f} us")  # fmt: skip
    kept = [r for r in rows if r[0] != LEFT_OUT]
    for label, i in (("two files", 2), ("one file", 3), ("prompt", 4)):
        e = [r[i] for r in kept]
        print(f"  {label}, {len(e)} set-ups: mean absolute {statistics.mean(map(abs, e)):.1%},"
              f" median {statistics.median(e):+.1%}, {min(e):+.1%} to {max(e):+.1%}")  # fmt: skip
    big = model(LLAMA3_70B, Q4_K_M_70B)
    print("\nheld out: 70B Q4_K_M predicted from the devices above")
    for name, setup, rate, pp, _ in HELD_OUT:
        d = device(name)
        got = 1 / decode_s(big, d)
        text = f"  {name}, {setup}: {got:.2f} against {rate} token/s ({got / rate - 1:+.1%})"
        if pp:
            p = 512 / prompt_s(big, d)
            text += f"; prompt {p:.1f} against {pp} ({p / pp - 1:+.1%})"
        print(text)
    for name, rate, larger, pp, rate70 in APPLE_70B:
        m = model(LLAMA2_7B, Q4_0)
        d = fit([(m, rate), (model(LLAMA2_7B, F16), larger)], (m, pp))
        got = 1 / decode_s(big, d)
        print(f"  {name}, alone: {got:.2f} against {rate70} ({got / rate70 - 1:+.1%})")
    print("\nheld out: time per step of a batch of 1, 2, 4, 8, 16, 32 (error)")
    for name in BATCHED:
        print(f"  {name}: " + ", ".join(f"{e:+.0%}" for e in batched_errors(name)))

    print("\none request, 70b, prompt 256, 64 decode steps: first token s / time per token s")
    print(f"  {1e3 * SOFTWARE_S:.0f} ms of software are added to every hop between computers")
    for name in LARGE:
        a, b = one_request([device(name)], [])
        print(f"  {name} alone: {a:.2f} / {b:.4f}")
    for name in CARDS:
        (n, a, b), (c, e) = card_alone(name)
        print(f"  {name} alone: {a:.2f} / {b:.4f} with {80 - n} layers on the processor;"
              f" {c:.2f} / {e:.4f} re-reading")  # fmt: skip
    for name, count in GROUPS:
        cells = []
        for ms in (5, 30, 100):
            a, b = one_request(*sharing(name, count, ms / 1e3))
            cells.append(f"{ms} ms {a:.2f} / {b:.4f}")
        print(f"  {count} x {name} sharing: " + ", ".join(cells))
    mac = one_request([device(LARGE[0])], [])[1]
    for name in CARDS:
        base = one_request(*sharing(name, 2, -SOFTWARE_S))[1]
        alone = min(card_alone(name)[0][2], card_alone(name)[1][1])
        print(f"  2 x {name} are faster than one alone below {500 * (alone - base) - 7:.0f} ms one way,"
              f" than a {LARGE[0]} below {500 * (mac - base) - 7:.0f} ms")  # fmt: skip

    print("\nmany requests, 30 ms, prompt 256: total token/s with the prompts included"
          " (batch x batches, first token, time per token)")  # fmt: skip
    jobs = [
        (kind, name, count, out, level)
        for level in ("tolerable", "interactive")
        for out in (65, 256)
        for kind, name, count in (
            *(("share", n, c) for n, c in GROUPS), *(("alone", n, 1) for n in LARGE),
            *(("reread", n, 1) for n in CARDS),
        )
    ]  # fmt: skip
    with ProcessPoolExecutor(8) as pool:
        found = dict(zip(jobs, pool.map(best_load, jobs), strict=True))
    for (kind, name, count, out, level), r in found.items():
        label = f"{count} x {name} sharing" if kind == "share" else f"{name} alone"
        text = "none" if not r else f"{r[0]:.1f} ({r[1]} x {r[2]}, {r[3]:.1f} s, {r[4]:.3f} s)"
        print(f"  {level}, {out} out, {label}: {text}")
        if kind == "reread" and r and (pair := found["share", name, 2, out, level]):
            print(f"    two sharing over two alone: {pair[0] / 2 / r[0]:.2f}")


if __name__ == "__main__":
    if "--desktop" in sys.argv:
        desktop()
    elif "--added" in sys.argv:
        added()
    else:
        main()
