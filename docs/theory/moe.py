"""Mixture-of-experts (MoE) models on the devices of calibration.py: predictions made before
any simulator run, and the same formulas against published speeds (predictions.md, section 16).

Standard library only. Billing as in the simulator's stage-level operators: one operator per
stage lasting 9 x layers x launch_s + max(FLOP / throughput, bytes / memory speed). What is new:
a step reads all weights that are not experts, but only the distinct experts its tokens chose.

    uv run python docs/theory/moe.py > docs/theory/moe_predictions.txt
    uv run python docs/theory/moe.py --check    # self-checks only
    uv run python docs/theory/moe.py --both     # comparisons with corrected device times
    uv run python docs/theory/moe.py --offload  # published runs with experts in main memory
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import calibration as C  # noqa: E402
import predictions as P  # noqa: E402

GIB = 2**30
ACT = 2  # bytes per activation and KV element


@dataclass(frozen=True)
class MoE:
    """``bits`` per stored expert element, ``other_bits`` for everything else in the layers."""

    layers: int
    hidden: int
    heads: int
    head_dim: int
    kv_heads: int
    experts: int
    used: int  # experts per token
    width: int  # of one expert
    bits: float
    other_bits: float
    shared: int = 0  # experts that every token uses
    dense_layers: int = 0  # leading layers with an ordinary MLP
    dense_width: int = 0
    vocab: int = 0  # output layer: read in full for every token, on the last machine
    output_bits: float = 0.0

    @property
    def query_width(self):
        return self.heads * self.head_dim

    @property
    def kv_width(self):
        return self.kv_heads * self.head_dim

    @property
    def expert_bytes(self):
        return 3 * self.hidden * self.width * self.bits / 8

    def attention_elements(self):
        return 2 * self.hidden * (self.query_width + self.kv_width)

    def fixed_bytes(self, layer):
        """Weights of a layer that every step reads whatever its tokens choose."""
        n = self.attention_elements()
        if layer < self.dense_layers:
            return (n + 3 * self.hidden * self.dense_width) * self.other_bits / 8
        return (n + 3 * self.shared * self.hidden * self.width) * self.other_bits / 8

    @property
    def output_bytes(self):
        return self.hidden * self.vocab * self.output_bits / 8

    @property
    def embedding_bytes(self):
        """Input table on the first machine: stored, hardly read. A desktop keeps it in main
        memory, as llama.cpp does."""
        return self.hidden * self.vocab * self.other_bits / 8

    def total_bytes(self):
        return (
            sum(self.stored_bytes(i) for i in range(self.layers))
            + self.output_bytes
            + self.embedding_bytes
        )

    def stored_bytes(self, layer):
        pool = 0 if layer < self.dense_layers else self.experts * self.expert_bytes
        return self.fixed_bytes(layer) + pool


def distinct(experts, used, tokens):
    """Expected distinct experts of ``tokens`` tokens that choose uniformly and independently.

    PROVED upper bound on the mean for every popularity p_i with sum p_i = used: the mean is
    sum_i 1 - (1 - p_i)^n, and 1 - (1 - p)^n is concave in p (Jensen). It also holds on average
    over batches of independent requests from one population, each with its own topic, if the
    tokens of a request are independent and identically distributed given its topic. It does
    NOT hold for a given batch of unlike requests or tokens: there the bound is
    min(experts, n * used), less than e / (e - 1) = 1.58 times this value (predictions.md, 16.5)."""
    return experts * (1 - (1 - used / experts) ** tokens)


def layer_work(m: MoE, layer, seq, context, batch=1):
    """(FLOP outside experts, bytes outside experts, FLOP of chosen experts, their bytes)."""
    h, n, qkv = m.hidden, seq * batch, m.query_width + 2 * m.kv_width
    flops = n * (13 * h + 2 * m.attention_elements()) + 4 * n * context * m.query_width
    nbytes = m.fixed_bytes(layer) + 2 * batch * context * m.kv_width * ACT
    nbytes += n * ACT * (13 * h + 2 * m.query_width + 2 * qkv + 2 * m.kv_width)
    if layer < m.dense_layers:
        f = m.dense_width
        return flops + 6 * n * h * f, nbytes + 2 * n * ACT * (h + f), 0.0, 0.0
    flops += 6 * n * h * m.shared * m.width
    nbytes += 2 * n * ACT * m.shared * (h + m.width)
    chosen = distinct(m.experts, m.used, n) * m.expert_bytes
    return (
        flops, nbytes, 6 * n * h * m.used * m.width, chosen + 2 * n * ACT * m.used * (h + m.width),
    )  # fmt: skip


def stage(m, dev, layers, *, seq, context, batch=1):
    """(fixed cost, arithmetic, memory) in seconds of one device's layers; its time is the
    first plus the larger of the other two."""
    work = [layer_work(m, i, seq, context, batch) for i in layers]
    last = output(m, batch) if m.layers - 1 in layers else (0, 0)
    return (
        C.OPS * len(layers) * dev.launch_s,
        (sum(w[0] + w[2] for w in work) + last[0]) / dev.flops,
        (sum(w[1] + w[3] for w in work) + last[1]) / dev.mem_Bps,
    )


def output(m, batch=1):
    """(FLOP, bytes) of the output layer: one vector of scores per sequence and step."""
    return 2 * batch * m.hidden * m.vocab, m.output_bytes


def seconds(parts):
    return parts[0] + max(parts[1:])


# --------------------------------------------------------------------------------------
# Models. Dimensions: config.json of openai/gpt-oss-120b, openai/gpt-oss-20b,
# Qwen/Qwen3-235B-A22B, deepseek-ai/DeepSeek-V3. Bits: the tensor types in the headers of
# ggml-org/gpt-oss-120b-GGUF (MXFP4 experts, Q8_0 for the rest) and of the Q4_K_M files of
# unsloth/Qwen3-235B-A22B-GGUF and unsloth/DeepSeek-R1-GGUF (Hugging Face, read 2026-12-20).
# --------------------------------------------------------------------------------------

OSS_120 = MoE(36, 2880, 64, 64, 8, 128, 4, 2880, 4.26, 8.5, vocab=201088, output_bits=8.5)
OSS_20 = replace(OSS_120, layers=24, experts=32)
QWEN_235 = MoE(94, 4096, 64, 128, 4, 128, 8, 1536, 4.84, 4.53, vocab=151936, output_bits=6.56)
# DeepSeek compresses its KV, which the simulator cannot express. APPROX: 128 heads of 96 with 4
# KV heads store 3 percent less attention weight (check below); the KV is 1536 bytes per token
# and layer instead of 1152, and attention arithmetic is 40 percent too low.
DEEPSEEK = MoE(61, 7168, 128, 96, 4, 256, 8, 2048, 4.82, 4.61, 1, 3, 18432, 129280, 6.56)
MODELS = {"gpt-oss-120b": OSS_120, "Qwen3-235B-A22B": QWEN_235, "DeepSeek-V3/R1": DEEPSEEK}
FILES = {"gpt-oss-120b": 59.03, "Qwen3-235B-A22B": 132.39, "DeepSeek-V3/R1": 376.65}  # GiB

# --------------------------------------------------------------------------------------
# One request
# --------------------------------------------------------------------------------------

PROMPT, STEPS = 256, 64
DELAYS = (0.2, 5, 30, 100)
DESKTOP = C.DESKTOP


def hop(delay_ms, card=None, software=C.SOFTWARE_S):
    rate = 125e6 if delay_ms == 0.2 else C.UP
    link = ((delay_ms / 1e3 + software, rate),)
    return C.bus(card) + link + C.bus(card) if card else link


def split(m, count):
    """Layer numbers of each device, as evenly as the simulator divides them."""
    out, start = [], 0
    for n in P.even_split(m.layers, count):
        out.append(range(start, start + n))
        start += n
    return out


def working(m, layers):
    """KV of one request and the activations in use."""
    kv = len(layers) * 2 * m.kv_width * ACT * (PROMPT + STEPS)
    return kv + 2 * PROMPT * m.hidden * ACT + STEPS * m.hidden * ACT


def place(m, name, layers, main_bytes=None):
    """How one machine holds these layers: (layers whose experts are in main memory, bytes free
    in the tightest memory), or None. Only a desktop has a second memory for experts."""
    d, left = device(name), DESKTOP.mem_bytes if main_bytes is None else main_bytes
    table = m.embedding_bytes if 0 in layers else 0
    room = d.mem_bytes - working(m, layers) - sum(m.stored_bytes(i) for i in layers)
    room -= m.output_bytes if m.layers - 1 in layers else 0
    if name not in C.CARDS:
        return (0, room - table) if room >= table else None
    left -= table
    if room >= 0:
        return 0, room
    pool, moe = m.experts * m.expert_bytes, sum(i >= m.dense_layers for i in layers)
    moved = math.ceil(-room / pool)
    left -= moved * pool
    return (moved, min(room + moved * pool, left)) if moved <= moe and left >= 0 else None


def machine_s(m, name, layers, moved, *, seq, context, batch=1):
    """Time of one machine and its parts {launch, memory, arithmetic, main memory, processor}.

    ``moved`` layers keep their experts in main memory, where the processor computes them
    (llama.cpp --n-cpu-moe); the hidden state crosses the bus twice for each."""
    d = device(name)
    if not moved:
        fixed, arithmetic, memory = stage(m, d, layers, seq=seq, context=context, batch=batch)
        part = "memory" if memory >= arithmetic else "arithmetic"
        return {"launch": fixed, part: max(arithmetic, memory)}
    work = [layer_work(m, i, seq, context, batch) for i in layers]
    away, here = work[-moved:], work[:-moved]  # the first layers may be dense
    last = output(m, batch) if m.layers - 1 in layers else (0, 0)
    parts = {
        "launch": (C.OPS * len(layers) - 2 * moved) * d.launch_s + 2 * moved * DESKTOP.launch_s,
        "bus": 2 * moved * sum(P.hop_time(seq * batch * m.hidden * ACT, C.bus(name))),
    }

    def add(dev, flops, nbytes, names):
        arithmetic, memory = flops / dev.flops, nbytes / dev.mem_Bps
        key = names[0] if memory >= arithmetic else names[1]
        parts[key] = parts.get(key, 0.0) + max(arithmetic, memory)

    for w in away:
        add(d, w[0], w[1], ("memory", "arithmetic"))
        add(DESKTOP, w[2], w[3], ("main memory", "processor"))
    add(d, sum(w[0] + w[2] for w in here) + last[0], sum(w[1] + w[3] for w in here) + last[1],
        ("memory", "arithmetic"))  # fmt: skip
    return parts


def request(m, name, count, delay_ms=0.0, slow=1.0, main_bytes=None, software=C.SOFTWARE_S):
    """(first token, time per token, parts of the latter), or None if it does not fit.
    ``slow`` multiplies all time that is not network: the gap to published MoE speeds."""
    stages = split(m, count)
    placed = [place(m, name, s, main_bytes) for s in stages]
    if None in placed:
        return None
    card = name if name in C.CARDS else None

    def step(seq, context):
        parts = {}
        for layers, (moved, _) in zip(stages, placed, strict=True):
            for k, v in machine_s(m, name, layers, moved, seq=seq, context=context).items():
                parts[k] = parts.get(k, 0.0) + slow * v
        if count > 1:
            for i in range(count):
                nbytes = seq * m.hidden * ACT if i < count - 1 else P.TOKEN_BYTES
                latency, transfer = P.hop_time(nbytes, hop(delay_ms, card, software))
                parts["network"] = parts.get("network", 0.0) + latency + transfer
        return parts

    first = sum(step(PROMPT, PROMPT).values())
    parts = step(1, PROMPT + STEPS // 2)
    return first, sum(parts.values()), parts


def smallest(m, name, most=12):
    for n in range(1, most + 1):
        placed = [place(m, name, s) for s in split(m, n)]
        if None in placed:
            continue
        # a desktop fills its card on purpose; only the others need the spare memory
        if name in C.CARDS or min(p[1] for p in placed) >= SPARE:
            return n
    return None


# --------------------------------------------------------------------------------------
# Published speeds; nothing here was used for a device figure
# --------------------------------------------------------------------------------------

ISSUE_42 = "https://github.com/geerlingguy/ai-benchmarks/issues/42#issuecomment-3624042296"
ISSUE_21 = "https://github.com/geerlingguy/ai-benchmarks/issues/21"  # comments 3164570956, ...1477
GUIDE = "https://github.com/ggml-org/llama.cpp/discussions/15396"  # gpt-oss-20b/120b; prompt 2048
MACS = "https://github.com/geerlingguy/beowulf-ai-cluster/issues/17"  # one, two, four M3 Ultra
EXO = "https://blog.exolabs.net/day-2"  # eight Mac mini M4 Pro 64 GB, network not stated


def apple(rate, f16, pp):
    small, large = C.model(C.LLAMA2_7B, C.Q4_0), C.model(C.LLAMA2_7B, C.F16)
    return C.fit([(small, rate), (large, f16)], (small, pp))


ULTRA = apple(92.14, 39.78, 1471.24)  # M3 Ultra, 80 cores; C.APPLE
M5_ULTRA = apple(179.10, 73.60, 4944.66)  # 80 cores, 256 GB; discussion 4167
M2_ULTRA = apple(94.27, 41.02, 1238.48)  # 76 cores; C.APPLE
M4_PRO = apple(50.74, 17.18, 439.78)  # 20 cores; C.APPLE


def published():
    """(set-up, model, device, computers, generated token/s, prompt token/s, prompt length)"""
    strix = C.device("Strix Halo 128 GB")
    f16 = dict(other_bits=16.0, output_bits=16.0)  # files named F16; experts still MXFP4
    q4 = dict(other_bits=5.15)  # attention of the Q4_K_M file of gpt-oss
    q8 = dict(bits=8.5, other_bits=8.5, output_bits=8.5)
    q2 = dict(bits=2.70, other_bits=2.70, output_bits=2.70)  # mean of the file
    big, small = replace(OSS_120, **f16), replace(OSS_20, **f16)
    return [
        ("M3 Ultra", "gpt-oss-20b", replace(OSS_20, **q4), ULTRA, 1, 115.29, 2463.80, 512),
        ("M3 Ultra", "gpt-oss-120b", replace(OSS_120, **q4), ULTRA, 1, 78.41, 1286.04, 512),
        ("M3 Ultra", "Qwen3-235B-A22B", QWEN_235, ULTRA, 1, 26.39, 349.43, 512),
        ("M3 Ultra", "DeepSeek-R1 Q4", DEEPSEEK, ULTRA, 1, 19.89, 165.61, 512),
        ("M2 Ultra", "gpt-oss-20b", OSS_20, M2_ULTRA, 1, 116.08, 2191.13, 2048),
        ("M2 Ultra", "gpt-oss-120b", OSS_120, M2_ULTRA, 1, 79.68, 1244.57, 2048),
        # I had seen these three speeds before calculating (section 16.4)
        # 20b: https://huggingface.co/datasets/tristanbes/m5-ultra-llm-bench , prompt and depth
        # 512. The other two: https://vsesmart.cz/novinky/mac-studio-m5-ultra-test-qwen3-235b/ ,
        # 128 tokens generated from an empty context.
        ("M5 Ultra", "gpt-oss-20b", OSS_20, M5_ULTRA, 1, 201.8, None, 512),
        ("M5 Ultra, build not stated", "gpt-oss-120b", OSS_120, M5_ULTRA, 1, 142.0, None, 512),
        ("M5 Ultra, MLX", "Qwen3-235B-A22B", QWEN_235, M5_ULTRA, 1, 46.0, None, 512),
        ("RTX 3090", "gpt-oss-20b", OSS_20, C.device("RTX 3090 desktop"), 1, 161.77, 5170.56, 2048),
        ("RTX 4090", "gpt-oss-20b", OSS_20, C.device("RTX 4090 desktop"), 1, 221.95, 8022.33, 2048),
        ("RTX 5090", "gpt-oss-20b", OSS_20, C.device("RTX 5090 desktop"), 1, 282.51, 9848.38, 2048),
        ("M3 Ultra, another run", "Qwen3-235B Q8", replace(QWEN_235, **q8), ULTRA, 1, 20.44, 361.36, 512),
        ("Strix Halo, Vulkan", "gpt-oss-20b", small, strix, 1, 45.01, 564.23, 512),
        ("Strix Halo, Vulkan", "gpt-oss-120b", big, strix, 1, 33.12, 216.93, 512),
        ("4 x Strix Halo, RPC", "gpt-oss-120b", big, strix, 4, 24.09, 199.38, 512),
        ("4 x Strix Halo, RPC", "DeepSeek-R1 Q2", replace(DEEPSEEK, **q2), strix, 4, 8.25, 26.86, 512),
    ]  # fmt: skip


# One RTX 3090, Core Ultra 7 265K, DDR5-5200: layers with experts in main memory -> token/s
MOVED = {24: 27.53, 25: 26.90, 26: 26.18, 28: 24.37, 32: 20.26}


# token/s of the same model on one machine and on several with the layers divided among them
MORE_MACHINES = {
    "Llama 3B (dense), M3 Ultra, 2.5 Gbit/s Ethernet": {1: 171.16, 2: 93.40, 4: 58.29},
    "Llama 70B (dense), M3 Ultra, 2.5 Gbit/s Ethernet": {1: 14.41, 2: 13.68, 4: 12.00},
    "DeepSeek-R1 Q4, M3 Ultra, 2.5 Gbit/s Ethernet": {1: 20.21, 2: 17.49, 4: 15.53},
    "Qwen3-235B Q8, M3 Ultra, Thunderbolt 5 (TCP)": {1: 20.44, 2: 17.22, 4: 15.20},
    "DeepSeek-V3.1 Q4, M3 Ultra, Thunderbolt 5 (TCP)": {1: 14.82, 2: 15.97, 4: 14.62},
    "gpt-oss-120b, Strix Halo, Ethernet": {1: 33.12, 4: 24.09},
}


def against_published():
    print("published speeds, not used for any device figure: predicted / published token/s;"
          "\n\"device time x\" is what all the time outside the network would have to be"
          " multiplied by")  # fmt: skip
    for setup, label, m, dev, count, tg, pp, length in published():
        one = stage(m, dev, range(m.layers), seq=1, context=64)
        many = stage(m, dev, range(m.layers), seq=length, context=length)
        wire = count * C.SOFTWARE_S if count > 1 else 0.0
        a, b = seconds(one) + wire, seconds(many) + wire
        print(f"  {setup}, {label}: generation {1 / a:.1f} / {tg} = {1 / a / tg:.2f}, device time x"
              f" {(1 / tg - wire) / seconds(one):.2f}, missing per layer"
              f" {(1 / tg - a) / m.layers * 1e6:+.0f} us" + (f"; prompt {length / b:.0f} / {pp:.0f}"
              f" = {length / b / pp:.2f}" if pp else ""))  # fmt: skip
    name, rows = "RTX 3090 desktop", []
    for moved, tg in MOVED.items():
        parts = machine_s(OSS_120, name, range(36), moved, seq=1, context=64)
        total = sum(parts.values())
        rows.append((moved, 1 / tg))
        rest = total - parts["main memory"]
        print(f"  RTX 3090, gpt-oss-120b, experts of {moved} layers in main memory:"
              f" {1 / total:.1f} / {tg} = {1 / total / tg:.2f}; time of the experts there x"
              f" {(1 / tg - rest) / parts['main memory']:.2f}")  # fmt: skip
    n, mx, my = len(rows), sum(x for x, _ in rows) / len(rows), sum(y for _, y in rows) / len(rows)
    slope = sum((x - mx) * (y - my) for x, y in rows) / sum((x - mx) ** 2 for x, _ in rows)
    model = parts["main memory"] / moved
    print(f"    each further layer adds {slope * 1e3:.2f} ms, predicted {model * 1e3:.2f} ms"
          f" (least squares over {n} points)")  # fmt: skip
    print("  what each crossing between machines costs, n machines having n crossings (the study"
          f" charges {C.SOFTWARE_S * 1e3:.0f} ms plus delay):")  # fmt: skip
    for label, rates in MORE_MACHINES.items():
        print(f"    {label}: " + ", ".join(
            f"{n} machines {(1 / x - 1 / rates[1]) / n * 1e3:+.1f} ms"
            for n, x in rates.items() if n > 1))  # fmt: skip
    print("  8 x Mac mini M4 Pro (network not stated), time per token s:")
    dense = C.model(C.LLAMA3_70B, 4.5)
    device = sum(P.layer_time(dense, M4_PRO, 1, 300)[:2]) * 80
    extra = 1 / 3.89 - device
    print(f"    70B: {1 / 3.89:.3f} published, {device:.3f} on the devices, so {extra / 8 * 1e3:.1f}"
          " ms for each of 8 crossings")  # fmt: skip
    m = replace(DEEPSEEK, bits=4.5, other_bits=4.5, output_bits=4.5)
    device = seconds(stage(m, M4_PRO, range(61), seq=1, context=300))
    print(f"    DeepSeek V3: {1 / 5.37:.3f} published; {device:.3f} on the devices; with the same"
          f" crossings {device + extra:.3f}, {(device + extra) * 5.37:.2f} of the published time")  # fmt: skip


# --------------------------------------------------------------------------------------
# Batches
# --------------------------------------------------------------------------------------


def batches():
    print("\nexperts read per layer by one step, uniform choice (an upper bound), and bytes read"
          "\nper generated token over those of a dense model with the same stored weights")  # fmt: skip
    cells_gain = {}
    for label, m in MODELS.items():
        stored = m.total_bytes() - m.embedding_bytes
        fixed = sum(m.fixed_bytes(i) for i in range(m.layers)) + m.output_bytes
        cells = []
        for n in (1, 4, 16, 64):
            used = distinct(m.experts, m.used, n)
            read = fixed + (m.layers - m.dense_layers) * used * m.expert_bytes
            cells.append(f"{n}: {used:.1f} of {m.experts}, {read / stored:.1%}")
            gain = cells_gain.setdefault(label, [])
            gain.append(f"{n}: {stored / read:.1f}")
        print(f"  {label}: " + "; ".join(cells))
    print("  how many times less a step reads than that dense model: "
          + "; ".join(f"{k} {', '.join(v)}" for k, v in cells_gain.items()))  # fmt: skip
    two = 2 * (0.03 + C.SOFTWARE_S)
    strix, m = C.device("Strix Halo 128 GB"), QWEN_235
    dense_s = (m.total_bytes() - m.embedding_bytes) / strix.mem_Bps + 9 * m.layers * strix.launch_s
    print(f"  a dense model as large as Qwen3-235B-A22B on 2 x Strix Halo at 30 ms: {dense_s + two:.2f}"
          " s per token")  # fmt: skip
    print("  the same with popularity proportional to 1 / rank^s, 128 experts, 4 per token")
    for s in (0.0, 0.5, 1.0):
        p = popularity(128, 4, s)
        print(f"    s = {s}: " + ", ".join(
            f"{n}: {sum(1 - (1 - x) ** n for x in p):.1f}" for n in (1, 4, 16, 64)))  # fmt: skip


def popularity(experts, used, s):
    """Chance per token of every expert, proportional to 1 / rank^s, at most 1, summing to
    ``used``."""
    weight = [(i + 1) ** -s for i in range(experts)]
    low, high = 0.0, 1e9
    for _ in range(200):
        mid = (low + high) / 2
        low, high = (mid, high) if sum(min(1, mid * w) for w in weight) < used else (low, mid)
    return [min(1, high * w) for w in weight]


# --------------------------------------------------------------------------------------
# Tables and checks
# --------------------------------------------------------------------------------------

GROUP_NAMES = (
    "Mac mini M4 16 GB", "Jetson Orin NX 16 GB", "Mac mini M6 32 GB", "Mac mini M5 Pro 64 GB",
    "Jetson AGX Orin 64 GB", "Strix Halo 128 GB", *C.CARDS,
)  # fmt: skip
RAISED = "Mac mini M5 Pro 64 GB, 60 GiB usable"  # instead of 56: a raised Metal limit
# Large machines, not small devices. M3 Ultra is no longer sold.
BIG_MACS = {"Mac Studio M5 Ultra 512 GB": M5_ULTRA, "Mac Studio M3 Ultra 512 GB": ULTRA}
SINGLE = (*C.LARGE, RAISED, *C.CARDS, *BIG_MACS)
SPARE = GIB  # what a group must have left on its fullest machine


def device(name):
    if name in BIG_MACS:
        return replace(BIG_MACS[name], mem_bytes=480 * GIB, name=name)
    if name == RAISED:
        return replace(C.device("Mac mini M5 Pro 64 GB"), mem_bytes=60 * GIB, name=name)
    return C.device(name)


# "device time x" of the published single machines: smallest and largest, for a model held in
# one memory and for a desktop with experts in main memory (there of the whole time per token).
# Fixed with the committed table; a second desktop found later gives 1.69, so --both uses 1.7.
SLOW, SLOW_MOVED = (0.97, 1.50), (1.47, 1.61)


def cards_only(m, name, most=6):
    """Fewest desktops whose cards hold the model without main memory."""
    for n in range(1, most + 1):
        placed = [place(m, name, s) for s in split(m, n)]
        if None not in placed and not any(p[0] for p in placed):
            return n
    return None


def slowdowns(m, name, count):
    return SLOW_MOVED if any(place(m, name, s)[0] for s in split(m, count)) else SLOW


def tables():
    for label, m in MODELS.items():
        stored = m.total_bytes()
        print(f"\n{label}: {stored / GIB:.1f} GiB stored, one request, prompt {PROMPT},"
              f" {STEPS} steps\n  first token s / time per token s (token/s); in brackets the time"
              f" per token if the devices\n  need {SLOW[0]} to {SLOW[1]} times as long, the range of"
              f" the published results, or {SLOW_MOVED[0]} to {SLOW_MOVED[1]} times with experts"
              " in main memory")  # fmt: skip
        for name in SINGLE:
            r = request(m, name, 1)
            if not r:
                print(f"  {name} alone: does not fit")
                continue
            moved, free = place(m, name, range(m.layers))
            way = f", experts of {moved} layers in main memory" if moved else ""
            print(f"  {name} alone{way} ({free / GIB:.1f} GiB free): {cell(m, name, 1, 0)};"
                  f" {describe(r[2])}")  # fmt: skip
        groups = []
        for name in GROUP_NAMES:
            least = smallest(m, name)
            counts = {least} if name not in C.CARDS else {least, cards_only(m, name)}
            if least == 1:
                counts = counts - {1} | {2}
            groups += [(name, n) for n in sorted(counts - {None})]
        for name, n in groups:
            placed = [place(m, name, s) for s in split(m, n)]
            moved, free = sum(p[0] for p in placed), min(p[1] for p in placed)
            way = f", experts of {moved} layers in main memory" if moved else ""
            print(f"  {n} x {name}{way} ({free / GIB:.1f} GiB free)")
            for d in DELAYS:
                print(f"    {d:5} ms: {cell(m, name, n, d)}; {describe(request(m, name, n, d)[2])}")
            base = request(m, name, n, 0.2)[1] - n * 0.0002
            worst = slowdowns(m, name, n)[1]
            slow = request(m, name, n, 0.2, worst)[1] - n * 0.0002
            print(f"    0.2 s per token up to {limit(0.2, base, n)} ms"
                  f" (if x {worst}: {limit(0.2, slow, n)}), 1 s up to {limit(1, base, n)} ms")  # fmt: skip
            a, b, _ = request(m, name, n, 0.2, software=0.003)
            print(f"    0.2 ms with 3 ms of software time per crossing: {a:.2f} / {b:.4f}")


def alternatives():
    """Single machines outside R1 to R3: the same desktops with more main memory, assumed."""
    print(
        "\na lone desktop with 192 GB of main memory (184 GiB usable) at the same 64 GB/s, ASSUMED"
    )
    for label in ("gpt-oss-120b", "Qwen3-235B-A22B"):
        for name in C.CARDS:
            a, b, parts = request(MODELS[label], name, 1, main_bytes=184 * GIB)
            low, high = (f * b for f in SLOW_MOVED)
            print(
                f"  {label}, {name}: {a:.2f} / {b:.4f} [{low:.3f} to {high:.3f}]; {describe(parts)}"
            )
    print("\nsharing gpt-oss-120b against one machine: one-way delay (ms) at which they are equally"
          " fast (negative: one machine\n  is always faster), with 7 ms / 3 ms of software time per"
          " crossing; after the bar the same with all device times\n  as much longer as in the"
          " slowest published result")  # fmt: skip
    m, groups = OSS_120, {"Mac mini M6 32 GB": 3, "Mac mini M5 Pro 64 GB": 2}
    groups |= {"Strix Halo 128 GB": 2, "Jetson AGX Orin 64 GB": 2}
    groups |= {name: cards_only(m, name) for name in C.CARDS}
    pairs = [*groups.items(), *((name, 2) for name in C.CARDS if groups[name] > 2)]
    for name, count in pairs:
        for other in SINGLE:
            if not request(m, other, 1) or other == "Mac Studio M3 Ultra 512 GB":
                continue
            cells = []
            for k in (0, 1):
                alone = request(m, other, 1, 0, slowdowns(m, other, 1)[1] if k else 1.0)[1]
                late = slowdowns(m, name, count)[1] if k else 1.0
                base = request(m, name, count, 0.2, late, software=0)[1]
                d = (alone - base) / count * 1e3 + 0.2
                cells.append(f"{d - 7:.1f} / {d - 3:.1f}")
            print(f"  {count} x {name} against one {other}: {' | '.join(cells)}")


def limit(target, base, hops):
    d = (target - base) / hops * 1e3
    return f"{d:.0f}" if d > 0 else "no"


def cell(m, name, count, delay):
    first, each, _ = request(m, name, count, delay)
    low, high = (request(m, name, count, delay, s)[1] for s in slowdowns(m, name, count))
    return f"{first:.2f} / {each:.4f} ({1 / each:.1f}) [{low:.3f} to {high:.3f}]"


def describe(parts):
    total = sum(parts.values())
    return ", ".join(
        f"{k} {v / total:.0%}" for k, v in sorted(parts.items(), key=lambda p: -p[1])
        if v >= 0.005 * total
    )  # fmt: skip


def check():
    """Limits, sizes, the exact DeepSeek attention and a dense model as the case k = E."""
    for label, m in MODELS.items():
        stored = m.total_bytes() / GIB
        assert 0 <= FILES[label] - stored < 0.03 * FILES[label], (label, stored)
        assert math.isclose(distinct(m.experts, m.used, 1), m.used)
        assert distinct(m.experts, m.used, 10**6) == m.experts
    exact = 7168 * 1536 + 1536 * 128 * 192 + 7168 * 576 + 512 * 128 * 256 + 128 * 128 * 7168
    assert 0.95 < DEEPSEEK.attention_elements() / exact < 1
    # one expert that every token uses is the dense model of predictions.py
    dense = P.Model(**C.LLAMA3_70B, weight_bits=4.5)
    same = MoE(80, 8192, 64, 128, 8, 1, 1, 28672, 4.5, 4.5)
    for seq, context in ((1, 300), (256, 256)):
        flops, nbytes = P.stage_work(dense, 80, seq=seq, context=context)
        work = [layer_work(same, i, seq, context) for i in range(80)]
        assert math.isclose(sum(w[0] + w[2] for w in work), flops)
        assert math.isclose(sum(w[1] + w[3] for w in work), nbytes)
    # the expected number of distinct experts, and that skew only lowers it
    rng, n = random.Random(1), 16
    for s in (0.0, 1.0):
        p = popularity(128, 4, s)
        mean = (
            sum(sum(any(rng.random() < x for _ in range(n)) for x in p) for _ in range(300)) / 300
        )
        assert abs(mean - sum(1 - (1 - x) ** n for x in p)) < 1
        assert sum(1 - (1 - x) ** n for x in p) <= distinct(128, 4, n) + 1e-9
    print("self-checks passed\n")


def offload():
    """Time per layer whose experts are in main memory, worked out from published runs that kept
    their other settings equal. Written after the predictions; the table of 16.4 is unchanged.

    The batch settings of MOVED change with the number of layers, so its slope is unreliable."""
    m, small, name = OSS_120, OSS_20, "RTX 4090 desktop"
    f16 = dict(other_bits=16.0, output_bits=16.0)
    pool = layer_work(m, 0, 1, 64)[3]

    def card(dev, m, moved, slow=1.0):
        """Seconds per token on the card with ``moved`` expert layers elsewhere."""
        work = [layer_work(m, i, 1, 64) for i in range(m.layers)]
        nbytes = sum(w[1] for w in work) + sum(w[3] for w in work[moved:]) + output(m)[1]
        return slow * ((9 * m.layers - 2 * moved) * dev.launch_s + nbytes / dev.mem_Bps)

    def span(label, values):
        print(f"  {label}: {min(values) * 1e3:.2f} to {max(values) * 1e3:.2f} ms")

    print(f"time per layer with its experts ({pool / 1e6:.1f} MB) in main memory; predicted"
          f" {(pool / DESKTOP.mem_Bps + 2 * DESKTOP.launch_s) * 1e3:.2f} ms")  # fmt: skip
    span("RTX 3090, Core Ultra 7 265K, DDR5-5200, whole gap put on these layers or after the card"
         " factor 1.42",
         [(1 / v - card(C.device("RTX 3090 desktop"), m, k, f)) / k
          for k, v in MOVED.items() for f in (1, 1.42)])  # fmt: skip
    # https://zenn.dev/kota_iizuka/articles/d5dbb66008305a : RTX 4090, Core i5-13400F, memory not
    # stated; processor only, all 36 layers, 28 layers
    only, runs, dev = 1 / 9.41, {36: 17.77, 28: 21.96}, C.device(name)
    span("RTX 4090, Core i5-13400F, 28 and 36 layers",
         [(1 / v - card(dev, m, k, f)) / k for k, v in runs.items() for f in (1, 1.5)])  # fmt: skip
    more = [
        1 / runs[36] - 1 / runs[28] - card(dev, m, 36, f) + card(dev, m, 28, f) for f in (1, 1.5)
    ]
    span("  the same from the difference of the two runs", [x / 8 for x in more])
    total = sum(w[1] + w[3] for w in (layer_work(m, i, 1, 64) for i in range(36))) + output(m)[1]
    speeds = [total / (only - 36 * C.OPS * x) for x in (0, 20e-6)]
    print("  the same machine without its card reads all weights at"
          f" {speeds[0] / 1e9:.1f} to {speeds[1] / 1e9:.1f} GB/s")  # fmt: skip
    span("  at that speed the experts of a layer need", [pool / x for x in speeds])
    for k, v in runs.items():
        t = sum(machine_s(m, name, range(36), k, seq=1, context=64).values())
        print(f"  {k} layers: predicted {1 / t:.1f}, published {v}, ratio {1 / t / v:.2f}")
    # comment by the owner of an RTX 4060 laptop in GUIDE: Core i7-14700HX, DDR5-5200; the card
    # is not calibrated, so a wide range of speeds; 20b and 120b files with the same settings
    values = []
    for bits, (a, ta), (b, tb) in (({}, (14, 42.32), (34, 18.85)), (f16, (17, 32.73), (35, 17.41))):
        for bps in (150e9, 256e9):
            for launch in (5e-6, 20e-6):
                dev = replace(C.device(name), mem_Bps=bps, launch_s=launch)
                x = 1 / tb - card(dev, replace(m, **bits), b)
                x -= 1 / ta - card(dev, replace(small, **bits), a)
                values.append(x / (b - a))
    span("RTX 4060 laptop, Core i7-14700HX, DDR5-5200, from the difference of two models", values)
    fast, slow = DESKTOP.mem_Bps, pool / 1.3e-3
    print("what would separate the causes on the RTX 3090 machine, processor only:"
          f" {1 / (total / fast + 324 * 5e-6):.1f} token/s if main memory gives 64 GB/s,"
          f" {1 / (total / slow + 324 * 5e-6):.1f} if it gives {slow / 1e9:.0f}")  # fmt: skip


def both():
    """Section 16.3 and 16.5 after the review: every gpt-oss comparison with the simulated and
    with the corrected device times, and batches whose requests are unlike one another."""
    m, after = OSS_120, {True: 1.7, False: 1.5}  # 1.7: second published desktop, --offload

    def slowest(name, count):
        return after[any(place(m, name, s)[0] for s in split(m, count))]

    alone = {x: [request(m, x, 1, 0, f)[1] for f in (1, slowest(x, 1))] for x in SINGLE
             if request(m, x, 1)}  # fmt: skip
    print("gpt-oss-120b alone, time per token s, simulated and corrected")
    for x, (a, b) in alone.items():
        print(f"  {x}: {a:.4f}, {b:.4f}")
    groups = [(x, 2) for x in GROUP_NAMES[3:]] + [("Mac mini M6 32 GB", 3)]
    groups += [("RTX 3090 desktop", 3), ("RTX 4090 desktop", 3)]
    print("groups: time at 0.2, 5, 30 ms simulated and corrected; then per single machine the"
          "\n  one-way delay (ms) at which both are equally fast, simulated and corrected")  # fmt: skip
    for software in (0.007, 0.003):
        print(f"  {software * 1e3:.0f} ms of software time per crossing")
        for g, n in groups:
            f = slowest(g, n)
            t = {
                d: [request(m, g, n, d, x, software=software)[1] for x in (1, f)]
                for d in (0.2, 5, 30)
            }
            print(
                f"    {n} x {g}: "
                + "; ".join(f"{d} ms {a:.4f}, {b:.4f}" for d, (a, b) in t.items())
            )
            print("      " + "; ".join(
                f"{x.removesuffix(' desktop')} {(p - t[0.2][0]) / n * 1e3 + 0.2:.1f}, {(q - t[0.2][1]) / n * 1e3 + 0.2:.1f}"
                for x, (p, q) in alone.items()))  # fmt: skip
    # the largest number of distinct experts whatever the tokens have in common, and a batch
    # whose requests come in equal numbers from 8 topics, 90 % of choices within an own eighth
    print("experts per layer and bytes per step: formula; 8 topics in equal numbers; largest"
          " possible\n(bytes as a multiple of the formula)")  # fmt: skip
    for label, m in MODELS.items():
        e, k = m.experts, m.used
        fixed = sum(m.fixed_bytes(i) for i in range(m.layers)) + m.output_bytes
        pool = (m.layers - m.dense_layers) * m.expert_bytes
        own = min(1, 0.9 * k / (e / 8))
        other = (k - own * e / 8) / (e * 7 / 8)
        for n in (4, 16, 64):
            same = distinct(e, k, n)
            topics = min(n, 8)  # with 4 requests only 4 of the topics occur
            mine = (
                topics / 8 * e * (1 - (1 - own) ** (n / topics) * (1 - other) ** (n - n / topics))
            )
            mixed = mine + (1 - topics / 8) * e * (1 - (1 - other) ** n)
            most = min(e, n * k)
            print(f"  {label}, {n}: {same:.1f}; {mixed:.1f}, x"
                  f" {(fixed + pool * mixed) / (fixed + pool * same):.3f}; {most}, x"
                  f" {(fixed + pool * most) / (fixed + pool * same):.3f}")  # fmt: skip
            assert most / same < math.e / (math.e - 1)


if __name__ == "__main__":
    check()
    if "--both" in sys.argv:
        both()
        sys.exit()
    if "--offload" in sys.argv:
        offload()
        sys.exit()
    if "--check" not in sys.argv:
        against_published()
        tables()
        alternatives()
        batches()
