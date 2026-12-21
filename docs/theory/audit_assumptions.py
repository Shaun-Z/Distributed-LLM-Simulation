"""How far three assumptions move the main results of R1, R2, R4 and R5 (predictions.md,
section 18): hidden states sent with 16 bits, a cache of 16 bits, and experts chosen evenly and
independently. Replays with the formulas of many_users.py, not simulator runs.

    uv run python docs/theory/audit_assumptions.py    # about a minute on six processes
"""

from __future__ import annotations

import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import many_users as T  # noqa: E402
import moe as M  # noqa: E402

LLAMA_70B = M.MoE(80, 8192, 64, 128, 8, 1, 1, 0, 4.5, 4.5, dense_layers=80, dense_width=28672)
LLAMA_70B_FILE = replace(LLAMA_70B, other_bits=4.82, vocab=128256, output_bits=6.5625)
EVEN, LAYER_WORK = M.distinct, M.layer_work


@cache
def by_rank(experts, used):
    """Probability of each expert if popularity falls as 1 / rank, at most 1 each."""
    low, high = 0.0, 1e6
    for _ in range(200):
        c = (low + high) / 2
        total = sum(min(1, c / i) for i in range(1, experts + 1))
        low, high = (c, high) if total < used else (low, c)
    return [min(1, low / i) for i in range(1, experts + 1)]


CHOICES = {
    "even": EVEN,
    "never the same expert": lambda e, k, n: min(e, n * k),
    "popularity 1/rank": lambda e, k, n: sum(1 - (1 - p) ** n for p in by_rank(e, k)),
    "all choose the same": lambda e, k, n: k if n < 100 else e,  # prompts still use all
}


def assume(sent=1, kept=1, choice="even"):
    """Bits of hidden states and cache over 16, and how tokens choose experts."""

    def work(m, layer, seq, context, batch=1):
        a, b, c, d = LAYER_WORK(m, layer, seq, context, batch)
        return a, b + (kept - 1) * 2 * batch * context * m.kv_width * M.ACT, c, d

    M.layer_work, M.distinct = work, CHOICES[choice]
    return sent


def split(name, count, sent, m=T.QWEN, slow=(1.0, 1.0)):
    s = T.Split(name, count, m=m, slow=slow)
    s.act *= sent
    return s


def r5(label, name, count, delay, g, b, in_turn=False, **assumed):
    """A run with 1000 prompt and 500 output tokens; electricity by computing time and always
    at load power."""
    sent, out = assume(**assumed), []
    idle, load, n = T.IDLE[name], T.WATTS[name], g * b * 500
    for slow in ((1.0, 1.0), T.SLOW[name]):
        s = split(name, count, sent, slow=slow)
        bus = T.BUS.get(name) if in_turn else None
        t = s.burst(T.net(delay), b, g, 1000, 500, in_turn=in_turn, bus=bus)
        end = max(x[-1] for x in t)
        busy = sum(s.step(1000, 1000, b)) + sum(sum(s.step(1, 1000 + k, b)) for k in range(1, 500))
        joules = count * idle * end + (load - idle) * g * busy, count * load * end
        usd = "/".join(f"{x / n / 3.6 * T.KWH_USD:.3f}" for x in joules)
        user = min(499 / (x[-1] - x[0]) for x in t)
        out.append(
            f"{n / end:.1f} token/s, first {max(x[0] for x in t):.1f} s, user {user:.2f}, {usd} USD"
        )
    return f"R5 {count} x {name} {delay} ms {g}x{b}, {label}: {out[0]} | slow {out[1]}"


def r4(label, **assumed):
    s = split(T.STRIX, 2, assume(**assumed))
    return f"R4 2 x {T.STRIX} 30 ms, {label}: {s.round_s(T.net(30), 1, 288):.4f} s per token"


def r1(label, m, **assumed):
    s = split(T.PRO, 1, assume(**assumed), m=m)
    return f"R1 1 x {T.PRO}, {label}: {sum(s.step(1, 288, 1)):.4f} s per token"


def r2(label, output, sent=1, m=LLAMA_70B):
    """Highest total of at most 64 requests that fit, first token within 30 s, a token within 1 s."""
    s, link, best = split(T.R4090, 2, assume(sent), m=m), T.net(30), (0,)
    most = min(64, s.contexts(256 + output, 256))
    for b in range(2, 33):
        for g in range(2, min(13, most // b + 1)):
            if b * g < most / 3 or s.round_s(link, b, 300) > 1:
                continue
            if 0.7 * s.first_token(link, b, g, 256) > 30:
                continue
            t = s.burst(link, b, g, 256, output)
            first = max(x[0] for x in t)
            if first <= 30 and max((x[-1] - x[0]) / (output - 1) for x in t) <= 1:
                best = max(best, (g * b * output / max(x[-1] for x in t), g, b, first))
    if not best[0]:
        return f"R2 {label}: nothing within the limits"
    return (
        f"R2 2 x {T.R4090} 30 ms, {output} output tokens, {label}: {best[0]:.0f} token/s "
        f"at {best[1]}x{best[2]}, first {best[3]:.1f} s"
    )


def jobs():
    mini = (T.PRO, 4, 30, 9, 4)
    yield r5, ("as simulated", *mini), {}
    yield r5, ("states 32 bits", *mini), dict(sent=2)
    yield r5, ("states 32 bits, uploads in turn", *mini, True), dict(sent=2)
    yield r5, ("cache 8 bits", *mini), dict(kept=0.5)
    yield r5, ("cache 32 bits", *mini), dict(kept=2)
    for choice in list(CHOICES)[1:]:
        yield r5, (choice, *mini), dict(choice=choice)
    for name, g, b in ((T.R4090, 11, 13), (T.R5090, 12, 26)):
        yield r5, ("as simulated", name, 8, 0.2, g, b, True), {}
        yield r5, ("states 32 bits", name, 8, 0.2, g, b, True), dict(sent=2)
    yield r4, ("as simulated",), {}
    yield r4, ("states 32 bits",), dict(sent=2)
    yield r4, ("cache 8 bits",), dict(kept=0.5)
    yield r1, ("as simulated", LLAMA_70B), {}
    yield r1, ("Q4_K_M file and output layer", LLAMA_70B_FILE), {}
    yield r1, ("cache 8 bits", LLAMA_70B), dict(kept=0.5)
    for output in (65, 256):
        yield r2, ("as simulated", output), {}
        yield r2, ("states 32 bits", output), dict(sent=2)
        yield r2, ("Q4_K_M file and output layer", output), dict(m=LLAMA_70B_FILE)


def main():
    assert math.isclose(sum(by_rank(128, 8)), 8, rel_tol=1e-9)
    assert math.isclose(EVEN(128, 8, 1), 8) and CHOICES["popularity 1/rank"](128, 8, 1) < 8 + 1e-6
    with ProcessPoolExecutor(6, max_tasks_per_child=1) as pool:
        for x in [pool.submit(f, *a, **k) for f, a, k in jobs()]:
            print(x.result(), flush=True)


if __name__ == "__main__":
    main()
