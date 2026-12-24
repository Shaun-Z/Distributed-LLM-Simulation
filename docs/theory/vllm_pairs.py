"""vLLM with some layers on each computer (PP) or every layer on both (TP): predictions for two
DGX Spark, the published measurement, and what it means for R6; predictions.md, 19.10.

    uv run python docs/theory/vllm_pairs.py --blind    # locked before the comparison
    uv run python docs/theory/vllm_pairs.py --against  # that table beside the measurement
    uv run python docs/theory/vllm_pairs.py --compare  # delay, loss, and the replay's test
    uv run python docs/theory/vllm_pairs.py --text     # experts shared by real conversations
    uv run python docs/theory/vllm_pairs.py --loss     # from two to eight computers
    uv run python docs/theory/vllm_pairs.py --rtx      # eight RTX desktops
    uv run python docs/theory/vllm_pairs.py --why      # the same, one assumption changed at a time
    uv run python docs/theory/vllm_pairs.py --memory   # which loads fit on the cards
    uv run python docs/theory/vllm_pairs.py --json FILE  # the same for the page
    uv run python docs/theory/vllm_pairs.py --simulator  # what the simulator should give
    uv run python docs/theory/vllm_pairs.py --check
"""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT)]

import calibration as C  # noqa: E402
import home_links as H  # noqa: E402
import many_users as U  # noqa: E402
import moe as M  # noqa: E402
import one_batch as B  # noqa: E402
import predictions as P  # noqa: E402

# Weights of nvidia/Qwen3-235B-A22B-Instruct-2507-NVFP4: 4 bits and one scale byte for 16 of
# them; output layer in 16 bits; KV cache in 8 bits (hf_quant_config.json, read 2026-12-23).
NVFP4 = replace(M.QWEN_235, bits=4.5, other_bits=4.5, output_bits=16.0)
KV_BYTES = 1
# The requests of the measurement (configs/experiment.yaml): prompt, answer, weight.
BUCKETS = ((128, 128, 2), (1024, 256, 2), (4096, 256, 2), (8192, 512, 1))
LOADS = (1, 4, 8, 16, 32, 64)
BUDGET = 8192  # tokens a step may read: vLLM's default for a server with 70 GiB or more
CABLE = 0.94 * 200e9 / 8  # 200 Gbit/s, 94 percent of the label as in link_sources.json


def spark_device():
    """DGX Spark from llama.cpp's published speeds, as every device here (calibration.py): Llama 2
    7B Q4_0, 56.74 generated and 3661.37 prompt token/s (C.CUDA). The start of an operator as on
    the RTX 4090, the rule used for the RTX 5090: a second file gives a value below zero."""
    return C.device("DGX Spark 128 GB")


# --------------------------------------------------------------------------------------
# Time of one step that mixes answers and parts of prompts
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Machine:
    """``m`` on ``p`` computers. ``slow``: factors on the billed time of answers and prompts.
    ``delay``: seconds of a message between two computers with all software; ``rate`` bytes/s;
    ``wide`` 2: vLLM sends two 16-bit tensors between computers (hidden state and residual)."""

    m: M.MoE
    dev: P.Dev
    p: int
    delay: float
    rate: float = CABLE
    split: str = "layers"
    slow: tuple = (1.0, 1.0)
    wide: int = 2
    kv: int = KV_BYTES
    bus: float = math.inf
    fitted: tuple | None = None  # (s per token of context read, s per prompt token), whole model
    reach: float | None = None  # experts among which a batch chooses in effect; None: all

    def stages(self):
        return M.split(self.m, self.p if self.split == "layers" else 1)

    def work(self, tokens, products, contexts, outputs):
        """Billed seconds of every stage for ``tokens`` tokens; ``products``: sum of tokens x
        context, ``contexts``: sum of the contexts read, ``outputs``: tokens sampled."""
        m, found = self.m, []
        chosen = M.distinct(self.reach or m.experts, m.used, tokens) * m.expert_bytes
        share = self.p if self.split == "tensor" else 1
        for starts, f, r in coefficients(m, self.dev, len(self.stages()), self.kv):
            flops = f[0] * tokens + f[1] * products + f[2] * outputs
            read = r[0] + r[1] * tokens + r[2] * contexts + r[3] * chosen
            found.append(starts + max(flops / self.dev.flops, read / self.dev.mem_Bps) / share)
        return found

    def step(self, answers, context, parts=()):
        """Seconds of every stage: ``answers`` requests make a token each, with ``context`` tokens
        in all, and ``parts`` of prompts are read, each (tokens, tokens before it, last)."""
        if self.fitted:
            n, k = (
                sum(x[0] for x in parts),
                len(self.stages()) * (self.p if self.split == "tensor" else 1),
            )
            more = (self.fitted[0] * (context + sum(x[1] for x in parts)) + self.fitted[1] * n) / k
            total = [self.slow[0] * t + more for t in self.work(max(1, answers), 0, 0, answers)]
            return self.exchanged(total, answers + n)
        total = [0.0] * len(self.stages())
        if answers:
            base = self.work(answers, context, context, answers)
            total = [self.slow[0] * x for x in base]
        if parts:
            n = sum(x[0] for x in parts)
            before = sum(x[1] for x in parts)
            products = context + sum(x[0] * (x[1] + x[0]) for x in parts)
            whole = self.work(answers + n, products, context + before,
                              answers + sum(x[2] for x in parts))  # fmt: skip
            less = base if answers else total
            total = [t + self.slow[1] * (x - y) for t, x, y in zip(total, whole, less, strict=True)]
        return self.exchanged(total, answers + sum(x[0] for x in parts))

    def exchanged(self, total, tokens):
        if self.split == "tensor" and self.p > 1:  # two sums in every layer, sent directly
            size = tokens * self.m.hidden * M.ACT
            total[0] += 2 * self.m.layers * (self.delay + size / self.rate)
        return total

    def sent(self, tokens):
        size = self.wide * tokens * self.m.hidden * M.ACT
        return size / self.rate, 2 * size / self.bus


@cache
def coefficients(m, dev, stages, kv):
    """What the billing of moe.layer_work charges a stage: seconds of its operator starts; FLOP
    per token, per token x context and per sampled token; bytes read always, per token, per token
    of context, and how many layers have experts."""
    out = []
    for layers in M.split(m, stages):
        flops = read = fixed = 0.0
        for i in layers:
            two, one = (M.layer_work(m, i, n, 0) for n in (2, 1))
            pool = [
                M.distinct(m.experts, m.used, n) * m.expert_bytes * (i >= m.dense_layers)
                for n in (2, 1)
            ]
            per = two[1] + two[3] - pool[0] - (one[1] + one[3] - pool[1])
            flops += one[0] + one[2]
            read += per
            fixed += one[1] + one[3] - pool[1] - per
        last = m.layers - 1 in layers
        out.append((
            len(layers) * C.OPS * dev.launch_s,
            (flops, 4 * m.query_width * len(layers), last * 2 * m.hidden * m.vocab),
            (fixed + last * m.output_bytes, read, 2 * m.kv_width * kv * len(layers),
             sum(i >= m.dense_layers for i in layers)),
        ))  # fmt: skip
    return out


# --------------------------------------------------------------------------------------
# A: the method of R6. Equal groups, one per computer, that never disturb each other.
# --------------------------------------------------------------------------------------


def mean_request():
    """(answer tokens, context of a mean step) of the measurement."""
    w = sum(b[2] for b in BUCKETS)
    out = sum(b[1] * b[2] for b in BUCKETS)
    return out / w, sum(n * b * (a + b / 2) for a, b, n in BUCKETS) / out


def ideal(x: Machine, c):
    """(ms between tokens, total token/s) with ``c`` requests always there."""
    answer, context = mean_request()
    g = min(c, len(x.stages()))
    b, hops = c / g, x.p if x.split == "layers" and x.p > 1 else 0
    w = sum(k[2] for k in BUCKETS)

    def trip(n, times):
        return sum(times) + hops * x.delay + max(0, hops - 1) * sum(x.sent(n))

    step = x.step(b, b * context)
    read = [[n / w * t for t in x.step(0, 0, prompt_parts(a))] for a, _, n in BUCKETS]
    read = [sum(k) for k in zip(*read, strict=True)]
    asked = sum(a * n for a, _, n in BUCKETS) / w
    life = max(
        answer * trip(b, step) + b * trip(asked, read),
        max(answer * g * s + c * r for s, r in zip(step, read, strict=True)),
    )
    return (life - trip(asked, read)) / answer * 1e3, c * answer / life


def prompt_parts(n, budget=BUDGET):
    return [(n, 0, 1)] if n <= budget else [(budget, 0, 0), (n - budget, budget, 1)]


# --------------------------------------------------------------------------------------
# B: replay of vLLM's scheduler
# --------------------------------------------------------------------------------------


@dataclass
class Request:
    prompt: int
    answer: int
    begin: float
    read: int = 0
    asked: int = 0  # answer tokens scheduled
    eligible: int = 0
    ready: float = 0.0  # when its newest token is back on the first computer
    busy: int = 0  # scheduled steps that did not come back (only answers)
    times: list = field(default_factory=list)


def replay(
    x: Machine, requests, c, *, later=True, budget=BUDGET, queue=None, stagger=None, busy=None
):
    """Requests in vLLM's order: the running ones first, then waiting ones, up to ``budget``
    tokens a step. ``later`` (asynchronous scheduling, 0.29): one step more than computers on its way,
    and a request takes part again as many steps later as there are computers. Otherwise (0.19):
    as many steps as computers, a request waits until its token is back. ``c`` requests at most
    are there; the next one arrives when one is done. ``busy`` collects the computing seconds.
    Release 0.35.0 limits the prompt tokens of a step, but never below 4096 (PPMicrobatchCap,
    pp_microbatch_min_tokens): no effect with the budget of 2048 used here for real runs."""
    p = len(x.stages())
    queue = queue or (p + 1 if later else p)
    stagger = stagger or p
    todo, running, waiting, done, flying = deque(requests), [], deque(), [], deque()
    free, port = [0.0] * p, [0.0] * p
    now, count = 0.0, 0

    def arrive():
        while todo and len(running) + len(waiting) < c:
            r = todo.popleft()
            r.begin = now
            waiting.append(r)

    arrive()
    while running or waiting or flying:
        batch, parts, context, start = [], [], 0, now
        if len(flying) < queue:
            count += 1
            left = budget
            for r in running:
                if not left:
                    break
                if r.read < r.prompt:
                    n = min(left, r.prompt - r.read)
                    parts.append((n, r.read, int(r.read + n == r.prompt)))
                    r.read += n
                    left -= n
                    if r.read == r.prompt:
                        r.asked, r.eligible, r.busy = 1, count + stagger, 1
                        batch.append(r)
                elif r.asked < r.answer and count >= r.eligible and (later or not r.busy):
                    context += r.prompt + r.asked
                    start = max(start, r.ready)
                    r.asked += 1
                    r.busy += 1
                    r.eligible = count + stagger
                    left -= 1
                    batch.append(r)
            answers = budget - left - sum(k[0] for k in parts)
            while waiting and left:
                r = waiting.popleft()
                running.append(r)
                n = min(left, r.prompt)
                parts.append((n, 0, int(n == r.prompt)))
                r.read, left = n, left - n
                if r.read == r.prompt:
                    r.asked, r.eligible, r.busy = 1, count + stagger, 1
                    batch.append(r)
            if left < budget:
                sent, copied = x.sent(budget - left)
                t = start
                for i, s in enumerate(x.step(answers, context, parts)):
                    t = free[i] = max(t, free[i]) + s
                    if busy is not None:
                        busy.append(s)
                    if i < p - 1:
                        port[i] = max(t + copied / 2, port[i]) + sent
                        t = port[i] + x.delay + copied / 2
                t += x.delay if p > 1 else 0.0
                for r in batch:
                    r.ready = t
                flying.append((t, batch))
                if len(flying) < queue:
                    continue
        if not flying:  # everybody waits for a later step; vLLM's loop then just asks again
            continue
        end, batch = flying.popleft()
        now = max(now, end)
        for r in batch:
            r.busy -= 1
            r.times.append(now)
            if len(r.times) == r.answer:
                running.remove(r)
                done.append(r)
        arrive()
    return done


def mixed(n, seed):
    """``n`` requests of the measurement: every seven hold the four kinds in their shares."""
    rng, out = random.Random(seed), []
    while len(out) < n:
        seven = [(a, b) for a, b, k in BUCKETS for _ in range(k)]
        rng.shuffle(seven)
        out += seven
    return [Request(a, b, 0.0) for a, b in out[:n]]


def measured_way(done, c):
    """(median over requests of the mean ms between tokens, total token/s, median s to the first
    token) between the end of the first ``c`` requests and the last arrival."""
    first = sorted(done, key=lambda r: r.begin)
    begin, end = max(r.times[-1] for r in first[:c]), first[-1].begin
    inside = [r for r in done if begin <= r.begin and r.times[-1] <= first[-1].times[-1]]
    n = sum(begin < t <= end for r in done for t in r.times)
    return (
        statistics.median((r.times[-1] - r.times[0]) / (len(r.times) - 1) for r in inside) * 1e3,
        n / (end - begin),
        statistics.median(r.times[0] - r.begin for r in inside),
    )


def full_load(done, c):
    """The same, and the median ms between two tokens, over every request that begins after the
    first ``c`` are done and while ``c`` others are still to come (measured_way above prefers
    short answers when there are few requests)."""
    first = sorted(done, key=lambda r: r.begin)
    begin, end = max(r.times[-1] for r in first[:c]), first[-c].begin
    inside = [r for r in done if begin <= r.begin <= end]
    n = sum(begin < t <= end for r in done for t in r.times)
    return (
        statistics.median((r.times[-1] - r.times[0]) / (len(r.times) - 1) for r in inside) * 1e3,
        n / (end - begin),
        statistics.median(r.times[0] - r.begin for r in inside),
        statistics.median(b - a for r in inside for a, b in zip(r.times, r.times[1:], strict=False))
        * 1e3,
    )


def steady(job):
    """Mean of three seeds."""
    x, c, key = job
    got = [measured_way(replay(x, mixed(max(42, 6 * c), s), c, **key), c) for s in range(3)]
    return tuple(statistics.mean(k) for k in zip(*got, strict=True))


# --------------------------------------------------------------------------------------
# Step 1: the locked prediction
# --------------------------------------------------------------------------------------

SLOWER = (1.5, 3.8)  # as for the RTX cards of R6: slowest published run over billed
PP_DELAY = (0.001, 0.007)  # per message, the range assumed in R6 until now
TP_DELAY = (21.3e-6, 100e-6)  # card_rdma with an assumed program; its high value


def blind():
    dev = spark_device()
    print("# Locked prediction for Qwen3-235B-A22B NVFP4 on two DGX Spark with vLLM 0.29, made")
    print("# before the measured values were opened, except four that were named in the task: one")
    print("# request PP=2 91.5 ms, TP=2 60.2 ms; 64 requests PP=2 106.6 token/s, TP=2 124.1.")
    print("# Also named: medians for the delay (0.3 ms per message) and the overlap loss (0.8).")
    print(f"# Device: {dev.flops / 1e12:.2f} TFLOP/s, {dev.mem_Bps / 1e9:.1f} GB/s,"
          f" {dev.launch_s * 1e6:.1f} us per operator start; nothing fitted to vLLM.")  # fmt: skip
    print(f"# ms: mean time between tokens. A: method of R6. B: replay of vLLM's scheduler. slow: "
          f"times {SLOWER[0]} for answers and {SLOWER[1]} for prompts")  # fmt: skip
    print("split,requests,delay_ms,device,A_ms,A_token_s,B_ms,B_token_s,B_first_token_s")
    rows = []
    for split, delays in (("layers", PP_DELAY), ("tensor", TP_DELAY)):
        for d in delays:
            for slow in ((1.0, 1.0), SLOWER):
                x = Machine(NVFP4, dev, 2, d, split=split, slow=slow)
                rows += [(x, c, {}) for c in LOADS]
    with ProcessPoolExecutor(16) as pool:
        got = list(pool.map(steady, rows))
    for (x, c, _), b in zip(rows, got, strict=True):
        a = ideal(x, c)
        print(",".join([x.split, str(c), f"{x.delay * 1e3:.3g}", "slow" if x.slow[0] > 1 else "main",
                        *(f"{v:.4g}" for v in (*a, *b))]))  # fmt: skip


# --------------------------------------------------------------------------------------
# Step 2: the measurement, and whether the replay finds the loss of overlapping batches
# --------------------------------------------------------------------------------------

DATA = Path(__file__).with_name("vllm_pairs_measured.json")
REPO = "https://github.com/kevinhbhimani/dgx-spark-llm-serving-benchmark"
COMMIT = "808c89c06cc6801da704f3057f3eb6662282826e"
FILES = {
    "tcp": "baselines/pmbs26-tcp/index.csv",
    "rdma": "results/RDMA-Betelgeuse-Suite-benchmark-2026-10-30-001/results/index.csv",
}


def extract(tcp, rdma):
    """Means over the repeats of the columns used here, from the two index files."""
    rows = {}
    for net, path in (("tcp", tcp), ("rdma", rdma)):
        with open(path) as f:
            for x in csv.DictReader(f):
                if x["mode"] == "closed":
                    key = net, x["model"].split("/")[1], x["config_label"], int(x["concurrency"])
                    rows.setdefault(key, []).append(x)
    names = {"mean_itl_p50": ("itl_ms", 1e3), "itl_p50": ("gap_ms", 1e3), "tok_thru_tps": ("token_s", 1), "ttft_p50": (
        "first_token_s", 1), "requests_waiting_mean": ("waiting", 1), "mean_power_w": ("gpu_W", 1)}  # fmt: skip
    out = []
    for (net, model, way, c), xs in sorted(rows.items()):
        row = {"network": net, "model": model, "way": way, "requests": c, "repeats": len(xs)}
        for k, (name, unit) in names.items():
            row[name] = float(f"{statistics.mean(float(x[k]) for x in xs) * unit:.5g}")
        out.append(row)
    head = {"source": REPO, "commit": COMMIT, "licence": "MIT", "files": FILES, "paper": "arXiv 2611.20289",
            "note": "Means over the repeats. itl_ms: median over requests of their mean time between"
            " tokens. token_s: answer tokens of all requests. gpu_W: graphics processors only.",
            "command": "uv run python docs/theory/vllm_pairs.py --extract TCP_INDEX RDMA_INDEX"}  # fmt: skip
    lines = ",\n".join("  " + json.dumps(r) for r in out)
    DATA.write_text(json.dumps(head, indent=1)[:-2] + ',\n "rows": [\n' + lines + "\n ]\n}\n")


def measured():
    rows = json.loads(DATA.read_text())["rows"]
    return {(r["network"], r["model"], r["way"], r["requests"]): r for r in rows}


def dense(layers, hidden, heads, kv_heads, width, vocab, bits):
    return M.MoE(layers, hidden, heads, 128, kv_heads, 1, 0, 1, bits, bits, 0, layers, width, vocab, 16.0)  # fmt: skip


LLAMA_8 = (32, 4096, 32, 8, 14336, 128256)
QWEN_30 = M.MoE(48, 2048, 32, 128, 4, 128, 8, 768, 16, 16, vocab=151936, output_bits=16)
MODELS = {  # (model, bytes per number of the KV cache); NVFP4 4.5 bits as above
    "Llama-3.1-8B-Instruct": (dense(*LLAMA_8, 16), 2),
    "Llama-3.1-8B-Instruct-FP8": (dense(*LLAMA_8, 8), 1),
    "Llama-3.1-8B-Instruct-NVFP4": (dense(*LLAMA_8, 4.5), 1),
    "Qwen3-8B": (dense(36, 4096, 32, 8, 12288, 151936, 16), 2),
    "Qwen3-32B": (dense(64, 5120, 64, 8, 25600, 151936, 16), 2),
    "Llama-3.3-70B-Instruct-NVFP4": (dense(80, 8192, 64, 8, 28672, 128256, 4.5), 1),
    "Qwen3-30B-A3B": (QWEN_30, 2),
    "gpt-oss-120b": (replace(M.OSS_120, other_bits=16, output_bits=16), 2),
    "Qwen3-235B-A22B-Instruct-2507-NVFP4": (NVFP4, 1),
}
REAL_BUDGET = 2048  # the paper, section IV: the computer does not report its memory to vLLM


def one_load(job):
    x, c, r, later = job
    a = full_load(replay(x, mixed(max(28, 6 * c), 0), c, later=later, budget=REAL_BUDGET), c)
    return [
        math.log(p / r[k])
        for p, k in zip(a, ("itl_ms", "token_s", "first_token_s", "gap_ms"), strict=True)
    ]


def errors(x, rows, later, each=map):
    """Logarithms of predicted over measured, for every load: time between tokens (mean of a
    request, median over requests), total, first token, median gap between two tokens."""
    return [v for e in each(one_load, [(x, c, r, later) for c, r in rows]) for v in e]


def usable(net, name, way):
    """Loads up to 64 where every request really ran."""
    return [(c, r) for (n, m, w, c), r in measured().items()
            if (n, m, w) == (net, name, way) and c <= 64 and r["waiting"] < 0.05 * c + 1]  # fmt: skip


def solve(a, b):
    """Least squares by the normal equations: the x that brings a x closest to b."""
    n = len(a[0])
    rows = [[sum(r[i] * r[j] for r in a) + (i == j) * 1e-6 for j in range(n)]
            + [sum(r[i] * y for r, y in zip(a, b, strict=True))] for i in range(n)]  # fmt: skip
    for i in range(n):
        k = max(range(i, n), key=lambda q: abs(rows[q][i]))
        rows[i], rows[k] = rows[k], rows[i]
        rows[i] = [v / rows[i][i] for v in rows[i]]
        for q in range(n):
            if q != i:
                rows[q] = [v - rows[q][i] * w for v, w in zip(rows[q], rows[i], strict=True)]
    return [r[-1] for r in rows]


def with_logs(x, at):
    slow, context, prompt = map(math.exp, at[:3])
    x = replace(x, slow=(slow, 1.0), fitted=(context * 1e-6, prompt * 1e-3))
    if len(at) == 4:  # experts
        x = replace(x, reach=x.m.used + (x.m.experts - x.m.used) * min(1.0, math.exp(at[3])))
    return x


def fitted(x, rows, later, each=map):
    """``x`` with the measured quantities that fit ``rows`` best: the factor on the billed time of
    a step without context, us per token of context, ms per prompt token and, with experts, how
    many a batch reaches (Gauss-Newton on the logarithms, numerical slopes; a weak pull, 0.05
    per e-fold, to the billed values keeps what the data do not fix from running away)."""
    whole = coefficients(x.m, x.dev, 1, x.kv)[0]
    home = [
        0.0,
        math.log(whole[2][2] / x.dev.mem_Bps * 1e6),
        math.log(whole[1][0] / x.dev.flops * 1e3),
    ]
    home += [-0.5] if x.m.used else []
    at, h, pull, seen = list(home), 0.05, 0.05, []
    for _ in range(8):
        tries = [at] + [[k + h * (i == j) for j, k in enumerate(at)] for i in range(len(at))]
        jobs = [(with_logs(x, t), c, r, later) for t in tries for c, r in rows]
        got = [v for e in each(one_load, jobs) for v in e]
        n = len(got) // len(tries)
        e, *slopes = (got[i * n : (i + 1) * n] for i in range(len(tries)))
        seen.append(
            (
                sum(v * v for v in e)
                + sum((pull * (a - b)) ** 2 for a, b in zip(at, home, strict=True)),
                at,
            )
        )
        a = [[(q[i] - e[i]) / h for q in slopes] for i in range(n)]
        a += [[pull * (i == j) for j in range(len(at))] for i in range(len(at))]
        move = solve(a, [-v for v in e] + [pull * (b - k) for k, b in zip(at, home, strict=True)])
        at = [k + max(-0.7, min(0.7, d)) for k, d in zip(at, move, strict=True)]
        if len(at) == 4:
            at[3] = min(0.0, at[3])
        if max(map(abs, move)) < 0.01:
            break
    return with_logs(x, min(seen)[1])


def test_loss(job):
    """Fit one computer, take the delay from one request, predict PP=2 at every other load."""
    net, name = job
    m, kv = MODELS[name]
    data, later = measured(), net == "rdma"  # 0.19 has no asynchronous scheduling with PP
    one, pair = usable(net, name, "single"), usable(net, name, "pp2")
    x = fitted(Machine(m, spark_device(), 1, 0.0, kv=kv), one, later)
    fit = [math.exp(v) for v in errors(x, one, later)[1::4]]
    y = replace(x, p=2)
    first = one_load((y, 1, pair[0][1], later))[0]
    extra = max(0.0, pair[0][1]["itl_ms"] * (1 - math.exp(first)) / 2e3)
    y, rows = replace(y, delay=extra), []
    for (c, r), v in zip(pair, errors(y, pair, later)[1::4], strict=True):
        half = data.get((net, name, "single", c // 2))
        share = r["token_s"] / 2 / half["token_s"] if half and c > 1 else None
        rows.append((c, math.exp(v), share))
    delay = (pair[0][1]["itl_ms"] - one[0][1]["itl_ms"]) / 2
    return {"network": net, "model": name, "slow": x.slow[0], "context_us": x.fitted[0] * 1e6,
            "prompt_ms": x.fitted[1] * 1e3, "experts": x.reach, "fit": (min(fit), max(fit)),
            "delay_ms": delay, "rows": rows}  # fmt: skip


LIMITED = "NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"  # its container runs 4 requests at once (paper)


def ran(net, name, way, c):
    """The row, if its requests really ran at the same time."""
    r = measured().get((net, name, way, c))
    return r if r and name != LIMITED and r["waiting"] < 0.05 * c + 1 else None


def delays():
    """ms per message for every model with both ways: half of what one request loses with PP=2."""
    d, out = measured(), {}
    for net in FILES:
        out[net] = sorted(
            (d[net, m, "pp2", 1]["itl_ms"] - r["itl_ms"]) / 2
            for (n, m, way, c), r in d.items()
            if (n, way, c) == (net, "single", 1) and (net, m, "pp2", 1) in d and m != LIMITED
        )
    return out


def shares():
    """Total of PP=2 over that of two computers with half the requests each, every model; only
    where all requests ran."""
    out = {}
    for net, m, way, c in measured():
        r, half = ran(net, m, way, c), ran(net, m, "single", c // 2)
        if way == "pp2" and c > 1 and r and half:
            out.setdefault((net, c), []).append(r["token_s"] / 2 / half["token_s"])
    return out


def exchanges():
    """us that each of the two sums of a layer takes with TP=2 and one request, if the computing
    halves exactly (an upper value: the start of an operator does not halve)."""
    d, out = measured(), []
    for (net, m, way, c), r in d.items():
        if way == "tp2" and c == 1 and m in MODELS:
            alone = d.get((net, m, "single", 1))
            whole = alone["itl_ms"] if alone else d[net, m, "pp2", 1]["itl_ms"] - 0.6
            out.append((net, m, (r["itl_ms"] - whole / 2) / 2 / MODELS[m][0].layers * 1e3))
    return out


def compare():
    for net, x in delays().items():
        print(
            f"{net}: ms per message, median {statistics.median(x):.2f}, all",
            *(f"{v:.2f}" for v in x),
        )
    for net, m, us in exchanges():
        print(f"{net} {m}: TP=2, one request: {us:.0f} us per sum")
    for (net, c), x in sorted(shares().items()):
        print(f"{net}, {c} requests: PP=2 over two computers alone, median {statistics.median(x):.2f},"
              f" {min(x):.2f} to {max(x):.2f}, {len(x)} models")  # fmt: skip
    jobs = [(n, m) for n in FILES for m in MODELS if usable(n, m, "single") and usable(n, m, "pp2")]
    with ProcessPoolExecutor(16) as pool:
        got = list(pool.map(test_loss, jobs))
    print(
        "\nOne computer fitted, PP=2 predicted: total over measured (measured share of two alone)"
    )
    for x in got:
        experts = f", {x['experts']:.0f} experts in effect" if x["experts"] else ""
        print(
            f"{x['network']} {x['model']}: step x {x['slow']:.2f}, {x['context_us']:.2f} us per context,"
            f" {x['prompt_ms']:.3f} ms per prompt token{experts}; fit {x['fit'][0]:.2f} to {x['fit'][1]:.2f}"
        )
        print(
            "   "
            + "  ".join(f"{c}: {v:.2f}" + (f" ({s:.2f})" if s else "") for c, v, s in x["rows"])
        )
    wrong = sorted(v for x in got for c, v, _ in x["rows"] if c > 1)
    print(
        f"PP=2 with 2 to 64 requests: median {statistics.median(wrong):.2f}, {wrong[0]:.2f} to {wrong[-1]:.2f}"
    )


def against():
    """The locked table beside the measurement."""
    d = measured()
    print("Locked before the comparison, main device values; predicted over measured")
    print("split,requests,measured_ms,measured_token_s,A_ms,A_token_s,B_ms,B_token_s")
    for line in Path(__file__).with_name("vllm_pairs_predictions.txt").read_text().splitlines():
        x = line.split(",")
        if x[0] in ("layers", "tensor") and x[2] in ("1", "0.0213") and x[3] == "main":
            r = d["rdma", BIG, "pp2" if x[0] == "layers" else "tp2", int(x[1])]
            cells = [
                float(v) / r[k] for v, k in zip(x[4:8], ("itl_ms", "token_s") * 2, strict=True)
            ]
            print(
                f"{x[0]},{x[1]},{r['itl_ms']:.4g},{r['token_s']:.4g},"
                + ",".join(f"{v:.2f}" for v in cells)
            )


# --------------------------------------------------------------------------------------
# Step 3: eight RTX desktops
# --------------------------------------------------------------------------------------

BIG = "Qwen3-235B-A22B-Instruct-2507-NVFP4"
DELAYS_TCP = (1.3e-3, 1.7e-3, 3.9e-3)  # low, median, high of eight models over TCP (compare)
# gpt-oss-20b with vLLM, one computer: (context: ms per token with 1, 8 and 16 requests; s to the first
# token with one). github.com/chenboju/llm-serving-benchmark, commit ff45c47a, MIT, files
# rtx4090-wsl2/analysis/output/dataset-cell-summary-rtx4090.csv and
# dgx-spark-cuda/analysis/dataset-cell-summary.csv, suite "rag"
SAME = {
    "RTX 4090": {1091: (5.12, 10.9, 14.3, 0.0877), 4163: (5.25, 14.5, 23.6, 0.2738)},
    "DGX Spark": {1091: (23.7, 42.8, 49.3, 0.2600), 4163: (24.3, 54.4, 74.1, 0.7964)},
}


def machine_ratios():
    """How much faster an RTX 4090 is than a DGX Spark with the same program and model:
    (steps with 1, 8, 16 requests, context, prompts)."""
    a, b = SAME["DGX Spark"], SAME["RTX 4090"]
    steps = [x / y for x, y in zip(a[1091][:3], b[1091][:3], strict=True)]
    context = (a[4163][2] - a[1091][2]) / (b[4163][2] - b[1091][2])
    prompts = (a[4163][3] - a[1091][3]) / (b[4163][3] - b[1091][3])
    return steps, context, prompts


def big_model(each=map):
    """Qwen3-235B as measured with PP=2 on two DGX Spark, delay 0.3 ms (compare)."""
    x = Machine(NVFP4, spark_device(), 2, 0.3e-3, kv=KV_BYTES)
    return fitted(x, usable("rdma", BIG, "pp2"), True, each)


# (steps, context, prompts) of an RTX 5090 over an RTX 4090: llama.cpp, gpt-oss-20b 1.27 and 1.23
# with one request (moe.published), memory speed 1.74 (calibration.DEVICES); main: between them.
NEWER = {"low": (1.27, 1.27, 1.0), "main": (1.49, 1.49, 1.23), "high": (1.74, 1.74, 1.74)}
# SAME is a comparison without 4-bit arithmetic on either machine: vLLM runs gpt-oss with Marlin
# (paper, table VIII). Qwen3-235B did use it on the DGX Spark, and the RTX 4090 has none, so its
# ratio for prompts is lower by the measured gain of an NVFP4 file over the 16-bit file there (the
# two files also differ in the size of weights and cache, not only in the arithmetic): 1.9 for the
# time to the first token of Qwen3-Next-80B (native_gain), 2.9 for each prompt token of
# Llama-3.1-8B (compare: 0.252 and 0.087 ms); high: no difference. The RTX 5090 has it: only the
# low case, a file that does not use it, loses the gain.
NATIVE_MOST = 0.252 / 0.087
# Time to read the KV cache, 16 bits over 8: twice the bytes; measured per token of context for
# Llama-3.1-8B in 16 and in 8 bits: 0.78 and 0.32 us (RDMA), 0.75 and 0.29 (TCP) (compare).
WIDER = {"low": 0.75 / 0.29, "main": 0.78 / 0.32, "high": 1.0}


def native_gain():
    """Time to the first token, 16-bit file over NVFP4 file, PP=2, one request."""
    d, name = measured(), "Qwen3-Next-80B-A3B-Instruct"
    return (
        d["rdma", name, "pp2", 1]["first_token_s"]
        / d["rdma", name + "-NVFP4", "pp2", 1]["first_token_s"]
    )


def arithmetic(name, case):
    """(gain of the NVFP4 file that the card does not have, factor on the time to read context). The
    page's file for the RTX 4090 (GPTQ, 116 GiB) is taken to lack the scales of an 8-bit cache."""
    gain = {"low": NATIVE_MOST, "main": native_gain(), "high": 1.0}[case]
    if name == U.R4090:
        return gain, WIDER[case]
    return (native_gain(), WIDER["low"]) if case == "low" else (1.0, 1.0)


EXTRA = {"low": 1.20, "main": 1.0, "high": 1.0}  # the replay's largest error for PP=2 (compare)


# Experts in effect. All prompts of the measurement are pieces of one artificial text, so its
# requests share experts more than those of different people. Main: gpt-oss-120b with real
# conversations (real_text), the same share of 128. Low: every request chooses evenly.
REACH = {"low": 128, "main": 64, "high": None}  # None: as measured with the artificial text
# gpt-oss-120b, vLLM, one DGX Spark, ShareGPT with 128 answer tokens, prompts of 270 at the
# median: requests: (ms between tokens, total token/s); source as for SAME
TALKS = {1: (31.8, 29.5), 2: (35.2, 49.9), 4: (52.0, 68.7), 8: (69.0, 102.1), 16: (101.1, 140.3),
         32: (146.4, 195.3), 64: (206.9, 280.9)}  # fmt: skip


def real_text(reach):
    """Predicted over measured (time between tokens, total) of TALKS, the other quantities as
    fitted to the artificial text on the same computer."""
    m, kv = MODELS["gpt-oss-120b"]
    x = fitted(
        Machine(m, spark_device(), 1, 0.0, kv=kv), usable("rdma", "gpt-oss-120b", "single"), True
    )
    x, out = replace(x, reach=reach or x.reach), {}
    for c, (ms, total) in TALKS.items():
        got = full_load(
            replay(
                x, [Request(270, 128, 0.0) for _ in range(max(28, 6 * c))], c, budget=REAL_BUDGET
            ),
            c,
        )
        out[c] = got[0] / ms, got[1] / total
    return x.reach, out


def eight(big, name, link, case, count=8, *, lost=None, wider=None):
    """Eight desktops: the measured step of the DGX Spark over the measured ratio of the machines.
    ``lost`` and ``wider`` replace the two factors of ``arithmetic``."""
    steps, context, prompts = machine_ratios()
    i = ("low", "main", "high").index(case)
    faster = [sorted(steps)[i], context, prompts]
    if name == U.R5090:
        faster = [x * y for x, y in zip(faster, NEWER[case], strict=True)]
    usual = arithmetic(name, case)
    lost, wider = lost or usual[0], wider or usual[1]
    faster = [faster[0], faster[1] / wider, faster[2] / lost]
    k = EXTRA[case]
    wire = H.LINK_ROWS[link]["wire_delay_s"][{"low": "high", "main": "main", "high": "low"}[case]]
    return replace(
        big, p=count, delay=DELAYS_TCP[2 - i if case != "main" else 1] + wire, rate=H.LINKS[link].rate,
        slow=(k * big.slow[0] / faster[0], 1.0), bus=U.BUS[name],
        reach=REACH[case] or big.reach,
        fitted=(k * big.fitted[0] / faster[1], k * big.fitted[1] / faster[2]),
    )  # fmt: skip


def together(x, n, name, **key):
    """R6's run: ``n`` requests of 1000 and 500 tokens, all there at the start."""
    busy = []
    done = replay(
        x,
        [Request(H.ASKED, H.ANSWER, 0.0) for _ in range(n)],
        n,
        budget=REAL_BUDGET,
        busy=busy,
        **key,
    )
    end = max(r.times[-1] for r in done)
    speeds = sorted((H.ANSWER - 1) / (r.times[-1] - r.times[0]) for r in done)
    tokens = n * H.ANSWER
    return {
        "user": speeds[0], "user_median": statistics.median(speeds), "total": tokens / end,
        "first_s": max(r.times[0] for r in done), "first_median_s": statistics.median(r.times[0] for r in done),
        "computing_share": sum(busy) / end / x.p,
        "electricity_usd": H.electricity_usd(name, x.p, sum(busy), end, tokens),
    }  # fmt: skip


# On the RTX 4090, 56 fits even if vLLM needs 5.2 GiB for itself, 143 only if it needs less than
# about 2.3 GiB; both from release 0.35.0 on (show_memory). 312 is above vLLM's default of 256 requests at once.
RTX = ((U.R4090, (36, 56, 143)), (U.R5090, (36, 312)))


def rtx_run(job):
    big, name, link, n, case = job
    x = eight(big, name, link, case)
    out = together(x, n, name, later=case != "low")
    if case == "main":  # a bound that does not depend on the scheduler: one batch at a time
        alone = together(x, n, name, queue=1, stagger=1, later=False)
        out |= {"one_batch": alone["user"], "one_batch_first_s": alone["first_s"]}
    return out


def why_job(job):
    x, n, name, key = job
    return together(x, n, name, **key)


def show_why():
    """The main case for the RTX 4090 with one assumption changed at a time."""
    usd = next(v for (who, k), v in B.bought().items()
               if who.startswith(f"8 x {U.R4090}") and k == H.NAMES["eth10"])  # fmt: skip
    gain = native_gain()
    with ProcessPoolExecutor(24) as pool:
        big = big_model(pool.map)
        cases = [("main", {}, {})]
        cases += [(f"prompts x {machine_ratios()[2] / k:.2f}", {"lost": k}, {})
                  for k in (1.0, 1.45, gain, NATIVE_MOST)]  # fmt: skip
        cases += [("8-bit cache", {"wider": 1.0}, {}), ("cache x 2.6", {"wider": WIDER["low"]}, {})]
        cases += [("as before #1300", {"lost": 1.0, "wider": 1.0}, {})]
        one = {"queue": 1, "stagger": 1, "later": False}
        cases += [("one batch", {}, one), ("one batch, prompts x 2.88", {"lost": 1.0}, one)]
        loads = dict(RTX)[U.R4090]
        jobs = [(eight(big, U.R4090, "eth10", "main", **k), n, U.R4090, key)
                for n in loads for _, k, key in cases]  # fmt: skip
        got = list(pool.map(why_job, jobs))
    print("8 x RTX 4090, 10 Gbit/s, main case")
    print("requests,changed,slowest_user,last_first_s,run_total,cost_3y_usd")
    for (n, name), x in zip([(n, c[0]) for n in loads for c in cases], got, strict=True):
        print(f"{n},{name},{x['user']:.3g},{x['first_s']:.3g},{x['total']:.4g},"
              f"{B.costs(x, usd)['cost_3y_usd']:.3g}")  # fmt: skip


# Memory of the fullest card. vLLM gives 11 layers to the first and the last of eight computers and
# 12 to the others. Of the two tables of 16-bit numbers, the first computer keeps one and the last
# the other from release 0.35.0 on; before it every computer keeps both (qwen3_moe.py in v0.29.0,
# v0.30.0, v0.34.0 and v0.35.0; measured: 66.09 GiB with PP=2 and 64.98 with TP=2).
FILES_GIB = {"GPTQ": 116.0, "NVFP4": 130.0}  # whole files
SEEN = {U.R4090: 23.64, U.R5090: 31.36}  # GiB that the driver reports to a program on Linux
# Part of the card that vLLM uses by default: 0.92 up to v0.33.0, 1.0 from v0.34.0 on, where it
# measures what is free (config/cache.py, enable_extensible_kv_cache). 0.92 is kept for both,
# because other programs run on a desktop.
SHARE = 0.92
# GiB for vLLM itself. Low: RTX 4090 with vLLM 0.23, two computers, no compiled graphs, 2 requests
# at once: 0.94 x 24 - 13.46 (weights) - 7.64 (left for the cache), forums.developer.nvidia.com
# /t/375602. High: the reviewer's value for a DGX Spark, whose shared memory counts more: with the
# same program and model 3.5 GiB more than an RTX 5090 (the same forum, /t/353523).
OWN = (1.5, 5.2)
FITS = ((U.R4090, "GPTQ", 16, (36, 56, 143)), (U.R4090, "GPTQ", 8, (36, 56, 143)),
        (U.R4090, "NVFP4", 8, (36, 56, 143)), (U.R5090, "NVFP4", 8, (36, 312)),
        (U.R5090, "NVFP4", 16, (36, 312)))  # fmt: skip


def room(name, file, bits, n, old, share=SHARE):
    """GiB that vLLM may need for itself if ``n`` requests are to fit; ``old``: before 0.35.0."""
    table = 151936 * 4096 * 2 / 2**30
    layer = (FILES_GIB[file] - 2 * table) / 94
    held = 12 * layer + 2 * table if old else max(12 * layer, 11 * layer + table)
    each = 12 * 2 * M.QWEN_235.kv_width * bits / 8 * (H.ASKED + H.ANSWER) / 2**30
    return share * SEEN[name] - held - n * each


def show_memory():
    print(
        "# GiB that vLLM may need for itself; below zero: does not fit. The default of 0.34.0 and"
    )
    print("# later uses the whole card")
    print("card,file,cache_bits,requests,to_0.33,0.34,from_0.35,from_0.35_whole_card")
    for name, file, bits, loads in FITS:
        for n in loads:
            x = [room(name, file, bits, n, *k)
                 for k in ((True,), (True, 1.0), (False,), (False, 1.0))]  # fmt: skip
            print(f"{name},{file},{bits},{n}," + ",".join(f"{v:.2f}" for v in x))


def rtx():
    prices = B.bought()
    with ProcessPoolExecutor(24) as pool:
        big = big_model(pool.map)
        jobs = [(big, name, link, n, case) for name, loads in RTX for link in ("eth1", "eth10")
                for n in loads for case in ("low", "main", "high")]  # fmt: skip
        got = list(pool.map(rtx_run, jobs))
    rows = []
    for (_, name, link, n, case), x in zip(jobs, got, strict=True):
        (usd,) = [
            v
            for (who, k), v in prices.items()
            if who.startswith(f"8 x {name}") and k == H.NAMES[link]
        ]
        rows.append(
            {
                "computers": f"8 x {name}",
                "link": link,
                "requests": n,
                "case": case,
                **B.costs(x, usd),
            }
        )
    return big, rows


def loss_job(job):
    """Total over that of ``p`` computers that each held the whole model for 1/p of the requests."""
    big, p, each, stream, delay = job
    x = eight(big, U.R4090, "eth10", "main", p)
    x = x if delay else replace(x, delay=0.0, rate=math.inf, bus=math.inf)
    one = replace(x, p=1)
    if stream:
        a, b = (full_load(replay(k, mixed(6 * c, 0), c, budget=REAL_BUDGET), c)[1]
                for k, c in ((x, p * each), (one, each)))  # fmt: skip
    else:
        a, b = (together(k, c, U.R4090)["total"] for k, c in ((x, p * each), (one, each)))
    return a / b / p


def show_loss():
    print(
        "Qwen3-235B on RTX 4090 (main), 10 Gbit/s: share of what the computers would give if each held"
    )
    print("the whole model and served its part of the requests; replay")
    print("computers,requests per computer,requests come,with delay,without")
    with ProcessPoolExecutor(24) as pool:
        big = big_model(pool.map)
        cases = [(p, n, s) for p in (2, 4, 8) for n in (4, 16) for s in (True, False)]
        got = list(pool.map(loss_job, [(big, *k, d) for k in cases for d in (True, False)]))
    for (p, n, s), a, b in zip(cases, got[::2], got[1::2], strict=True):
        print(f"{p},{n},{'one after another' if s else 'together'},{a:.2f},{b:.2f}")


def show_text():
    print("gpt-oss-120b with real conversations, replay over measured: ms between tokens, token/s")
    with ProcessPoolExecutor(5) as pool:
        for reach, out in pool.map(real_text, (128, 90, 64, 45, None)):
            print(
                f"  {reach:.0f} experts:",
                " ".join(f"{c}: {a:.2f} {b:.2f};" for c, (a, b) in out.items()),
            )


def show_rtx():
    big, rows = rtx()
    print(
        f"# Qwen3-235B measured: step x {big.slow[0]:.3f}, {big.fitted[0] * 1e6:.3f} us per context,"
        f" {big.fitted[1] * 1e3:.3f} ms per prompt token, {big.reach:.1f} experts in effect"
    )
    print("# ratios RTX 4090 over DGX Spark: steps", *(f"{x:.2f}" for x in machine_ratios()[0]),
          "context {:.2f} prompts {:.2f}; without 4-bit arithmetic divided by {:.2f} or {:.2f}".format(
              *machine_ratios()[1:], native_gain(), NATIVE_MOST))  # fmt: skip
    print("computers,link,requests,case,slowest_user,median_user,run_total,last_first_s,median_first_s,"
          "computing_share,electricity_usd,cost_3y_usd,cost_5y_usd,one_batch_user,one_batch_first_s")  # fmt: skip
    for r in rows:
        keys = ("user", "user_median", "total", "first_s", "first_median_s", "computing_share",
                "electricity_usd", "cost_3y_usd", "cost_5y_usd", "one_batch",
                "one_batch_first_s")  # fmt: skip
        print(",".join([r["computers"], r["link"], str(r["requests"]), r["case"],
                        *(f"{r[k]:.4g}" if k in r else "" for k in keys)]))  # fmt: skip


# --------------------------------------------------------------------------------------
# What the simulator should give for two DGX Spark (experiments/spark_study.py)
# --------------------------------------------------------------------------------------

# The two halves are 64.98 GiB each, 139.5 GB in all (configs/models.yaml: 139.2 GB): 4.69 bits in
# the layers, 16 in both tables. The locked prediction above took 4.5 bits, 4 percent less.
FILE = replace(M.QWEN_235, bits=4.69, other_bits=4.69, output_bits=16.0)
ASKED, MADE = 2670, 256  # mean of the measurement
SEND, SUM, RATE = 31e-6, 27e-6, 23e9  # the paper's microbenchmarks: 8 KiB; very large messages


def simulated(way, n, groups, slow):
    """(last first token s, ms per further token of the slowest request, total token/s) of ``n``
    requests that are all there at the start, every prompt in one pass, 16-bit cache."""
    dev = spark_device()
    if way == "tensor":
        link = H.Link(SUM, RATE, exchange="direct")
        first = H.tensor(FILE, dev, 2, link, seq=ASKED, context=ASKED, batch=n, slow=slow)[0]
        steps = [
            H.tensor(FILE, dev, 2, link, context=ASKED + k, batch=n, slow=slow)[0]
            for k in range(1, MADE)
        ]
        times = [[first, first + sum(steps)]]
    else:
        s = object.__new__(U.Split)  # Split without a name in the table of devices
        s.name, s.count, s.m, s.slow, s.dev = "DGX Spark", 2, FILE, (slow, slow), dev
        s.stages, s.known, s.act = M.split(FILE, 2), {}, FILE.hidden * M.ACT
        times = s.burst(U.Net(SEND, RATE, 0.0), n // groups, groups, ASKED, MADE, in_turn=True)
    end = max(t[-1] for t in times)
    return (
        max(t[0] for t in times),
        max(t[-1] - t[0] for t in times) / (MADE - 1) * 1e3,
        n * MADE / end,
    )


def show_simulated():
    print(
        "# Two DGX Spark, Qwen3-235B: what the simulator should give, written before its runs but"
    )
    print(
        "# AFTER the measurement was opened; nothing here was fitted to it. 4.69 bits in the layers,"
    )
    print(
        f"# 16 in the tables; {ASKED} prompt and {MADE} answer tokens, all at the start, each prompt in"
    )
    print(
        f"# one pass; {SEND * 1e6:.0f} us per message, {SUM * 1e6:.0f} us per sum (one round), {RATE / 1e9:.0f} GB/s."
    )
    print("split,requests,batches,device_slower,first_token_s,ms_per_token,total_token_s")
    for slow in (1.0, 1.5):
        for way, n, g in (
            [("layers", 1, 1)]
            + [("layers", n, g) for n in LOADS[1:] for g in (1, 2)]
            + [("tensor", n, 1) for n in LOADS]
        ):
            print(
                f"{way},{n},{g},{slow}," + ",".join(f"{v:.4g}" for v in simulated(way, n, g, slow))
            )


def data():
    big, rows = rtx()
    return {
        "basis": "calculated", "command": "uv run python docs/theory/vllm_pairs.py --json FILE",
        "source": REPO, "commit": COMMIT, "requests": "1000 prompt and 500 answer tokens, all at the start",
        "note": "user: slowest user, tokens/s. first_s: last first token. one_batch, one_batch_first_s: the"
        " same two with one batch at a time. main: experts shared as in real conversations; low and high: all"
        " ranges together. Eight RTX desktops with vLLM were never measured. RTX 4090: 16-bit cache (high: 8"
        " bits), no 4-bit arithmetic for prompts; RTX 5090: 8-bit cache (low: 16 bits).",
        "memory": {
            "RTX 4090": "From vLLM 0.35.0 on: 36 and 56 requests fit even if vLLM needs 5.2 GiB for itself; 143"
            " fit only if it needs less than about 2.3 GiB (4.8 with an 8-bit cache). One published log shows"
            " about 1.5 GiB without compiled graphs. Before 0.35.0 every computer keeps both word tables, 2.3"
            " GiB more: 36 and 56 fit if vLLM needs less than about 3.7 and 3.0 GiB; 143 do not fit (with an"
            " 8-bit cache if it needs less than about 2.5).",
            "RTX 5090": "From vLLM 0.35.0 on: 312 fit with an 8-bit cache; with 16 bits only if vLLM needs less"
            " than about 1.8 GiB. Before 0.35.0: with an 8-bit cache if it needs less than about 4.9 GiB, with"
            " 16 bits not. 312 is above vLLM's default of 256 requests at once, so max_num_seqs has to be raised.",
            "assumption": "vLLM uses 92 percent of the card, its default up to 0.33.0. From 0.34.0 on the default"
            " is the whole card, which adds about 1.9 (RTX 4090) or 2.5 GiB (RTX 5090), less what other programs use.",
        },
        "rows": rows,
    }  # fmt: skip


def check():
    dev = spark_device()
    m = replace(NVFP4)
    x = Machine(m, dev, 2, 0.0, math.inf, kv=2)
    for seq, batch, context in ((1, 1, 500), (1, 32, 3000), (1000, 1, 1000)):
        n = seq * batch
        for a, s in zip(x.work(n, n * context, batch * context, batch), M.split(m, 2), strict=True):
            b = M.seconds(M.stage(m, dev, s, seq=seq, context=context, batch=batch))
            assert math.isclose(a, b, rel_tol=1e-9), (a, b)
    # one computer, one request: the replay is the sum of its steps
    one = Machine(m, dev, 1, 0.0)
    r = replay(one, [Request(1000, 50, 0.0)], 1)[0]
    want = one.step(0, 0, [(1000, 0, 1)])[0] + sum(one.step(1, 1000 + k)[0] for k in range(1, 50))
    assert math.isclose(r.times[-1], want, rel_tol=1e-9), (r.times[-1], want)
    # no delay, two equal halves: long prompts enter one by one and the computers overlap well;
    # short ones all enter one step, stay one batch, and the computers take turns
    wide = Machine(replace(m, output_bits=0.0), dev, 2, 0.0, math.inf)
    for prompt, low, high in ((2048, 0.8, 1.0), (1, 0.5, 0.65)):
        one, two = (
            max(
                r.times[-1]
                for r in replay(k, [Request(prompt, 200, 0.0) for _ in range(c)], c, budget=2048)
            )
            for k, c in ((replace(wide, p=1), 4), (wide, 8))
        )
        assert low < one / two < high, (prompt, one / two)
    # more delay, a slower link or slower devices never help
    base = Machine(m, dev, 8, 0.002, 1e9)
    runs = [together(k, 36, U.R4090)["total"] for k in (
        base, replace(base, delay=0.007), replace(base, rate=1e8), replace(base, slow=(1.5, 1.0)))]  # fmt: skip
    assert runs[0] == max(runs)
    assert abs(FILE.total_bytes() + 11.31 / 8 * m.hidden * m.vocab - 139.5e9) < 0.7e9  # input table
    one = simulated("layers", 1, 1, 1.0)
    want = H.chain(FILE, dev, 2, H.Link(SEND, RATE), context=ASKED + MADE // 2)[0] * 1e3
    assert math.isclose(one[1], want, rel_tol=0.001), (one, want)
    # memory: the statements of data(), and the reviewer's values for the older releases
    for name, bits, n, old, new in (("4090", 16, 36, 3.7, 6.0), ("4090", 16, 56, 3.0, 5.3),
                                    ("4090", 16, 143, 0.0, 2.3), ("4090", 8, 143, 2.5, 4.8),
                                    ("5090", 8, 312, 4.9, 7.2), ("5090", 16, 312, -0.5, 1.8)):  # fmt: skip
        file = "GPTQ" if name == "4090" else "NVFP4"
        for want, before in ((old, True), (new, False)):
            got = room(U.R4090 if name == "4090" else U.R5090, file, bits, n, before)
            assert abs(got - want) < 0.06, (name, bits, n, got, want)
    table = Path(__file__).with_name("vllm_pairs_measured.json")
    assert len(json.loads(table.read_text())["rows"]) == len(measured())
    print("checks passed")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    elif "--extract" in sys.argv:
        extract(*sys.argv[2:4])
    elif "--compare" in sys.argv:
        compare()
    elif "--against" in sys.argv:
        against()
    elif "--simulator" in sys.argv:
        show_simulated()
    elif "--loss" in sys.argv:
        show_loss()
    elif "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(data(), indent=1) + "\n")
    elif "--text" in sys.argv:
        show_text()
    elif "--why" in sys.argv:
        show_why()
    elif "--memory" in sys.argv:
        show_memory()
    elif "--rtx" in sys.argv:
        show_rtx()
    elif "--blind" in sys.argv:
        blind()
