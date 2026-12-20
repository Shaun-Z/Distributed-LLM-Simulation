"""Many requests at once on a mixture-of-experts model split over several computers
(predictions.md, section 17). Billing as in moe.py; nothing here was fitted to a run.

    uv run python docs/theory/many_users.py            # analysis
    uv run python docs/theory/many_users.py --points   # predictions for the simulator
    uv run python docs/theory/many_users.py --mixed    # the same for runs with prompts
    uv run python docs/theory/many_users.py --cost     # electricity of those runs, two ways
    uv run python docs/theory/many_users.py --cheapest # loads with the lowest electricity cost
    uv run python docs/theory/many_users.py --long     # runs too long to simulate, as CSV
    uv run python docs/theory/many_users.py --first-token  # waiting time against total speed
    uv run python docs/theory/many_users.py --added    # runs added after the first results
    uv run python docs/theory/many_users.py --bus      # what copies to the cards add to it
    uv run python docs/theory/many_users.py --check    # self-checks only

``--tail 8`` before ``--points`` gives the same points for runs of 8 tokens instead of 24.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import calibration as C  # noqa: E402
import moe as M  # noqa: E402
import predictions as P  # noqa: E402

QWEN = M.QWEN_235
R4090, R5090, STRIX = "RTX 4090 desktop", "RTX 5090 desktop", "Strix Halo 128 GB"
PRO = "Mac mini M5 Pro 64 GB"
GROUPS = ((R4090, 8), (R5090, 8), (STRIX, 4), (PRO, 4))
BUS = {R4090: 24e9, R5090: 56.3e9}  # pcie_Bps of the experimenter's devices
QWEN_BYTES = sum(QWEN.stored_bytes(i) for i in range(QWEN.layers)) + QWEN.output_bytes
# Device time of the slowest published run over predicted: generation, prompt (moe.py).
SLOW = {R4090: (1.5, 3.8), R5090: (1.5, 3.8), STRIX: (1.5, 6.9), PRO: (1.5, 1.7)}


class Net(NamedTuple):
    delay: float  # one way, s
    rate: float = C.UP  # upload of one computer, bytes/s
    software: float = C.SOFTWARE_S


def net(delay_ms, rate=None):
    """The study's links: 1 Gbit/s in one room (0.2 ms), else 100 Mbit/s upload."""
    return Net(delay_ms / 1e3, rate or (125e6 if delay_ms == 0.2 else C.UP))


class Split:
    """``count`` equal computers, each holding a run of layers of ``m``."""

    def __init__(self, name, count, m=QWEN, slow=(1.0, 1.0)):
        self.name, self.count, self.m, self.slow = name, count, m, slow
        self.dev, self.stages = M.device(name), M.split(m, count)
        self.known = {}
        self.act = m.hidden * M.ACT  # bytes per token between two computers

    def step(self, tokens, context, sequences):
        """Seconds of each computer for one operator: ``tokens`` per sequence."""
        key = tokens, context, sequences
        if key not in self.known:
            self.known[key] = self._step(*key)
        return self.known[key]

    def _step(self, tokens, context, sequences):
        f = self.slow[tokens > 4]  # the prompt factor for prompts, not for a checked draft
        return tuple(
            f
            * M.seconds(M.stage(self.m, self.dev, s, seq=tokens, context=context, batch=sequences))
            for s in self.stages
        )

    def contexts(self, length, prompt):
        """Requests whose context of ``length`` tokens fits everywhere, plus the activations of
        their prompt and of every later step, which the simulator keeps on the first computer."""
        best = math.inf
        for i, s in enumerate(self.stages):
            moved, room = M.place(self.m, self.name, s) or (1, 0)
            if moved:  # experts in main memory: not covered here
                return 0
            room += M.working(self.m, s)
            kv = len(s) * 2 * self.m.kv_width * M.ACT * length
            best = min(best, room // (kv + (prompt * self.act if i == 0 else 0)))
        return max(0, int(best))

    def round_s(self, link, b, context, tokens=1):
        """One token (or one pass of ``tokens``) of a batch of ``b`` with nothing in its way."""
        hops = (self.count - 1) * b * tokens * self.act / link.rate
        return sum(self.step(tokens, context, b)) + self.count * (link.delay + link.software) + hops

    def period(self, link, b, groups, context, tokens=1):
        """(seconds between two passes of one group, what sets it)."""
        n = groups * b * tokens * self.act / link.rate
        limits = {
            "delay": self.round_s(link, b, context, tokens),
            "computing": groups * max(self.step(tokens, context, b)),
            "upload": n if self.count > 1 else 0.0,
        }
        why = max(limits, key=limits.get)
        return limits[why], why

    def settings(self, link, most, context, tokens=1, gain=1.0):
        """Every (token/s per user, total token/s, batch, groups, limit) with at most ``most``
        requests; equal groups."""
        out = []
        for b in range(1, most + 1):
            for g in range(1, most // b + 1):
                t, why = self.period(link, b, g, context, tokens)
                out.append((gain / t, gain * g * b / t, b, g, why))
                if why != "delay":
                    break  # more groups only slow every user
        return out

    def power(self, link, b, groups, context, idle, busy):
        """Mean watts of the group if a computer draws ``busy`` while its operator runs."""
        t, _ = self.period(link, b, groups, context)
        return sum(idle + (busy - idle) * groups * c / t for c in self.step(1, context, b))

    def burst(self, link, b, groups, p, m, start=0, in_turn=False, bus=None):
        """Replay of the simulator's run: all requests present at time 0. ``start`` tokens of
        context are already stored. Transfers ready at the same time share an upload equally, or
        with ``in_turn`` the first ready is sent first. ``bus`` (bytes/s, only with
        ``in_turn``) adds the copy off and onto the graphics card, as a delay: a short message
        can pass a long one there. The locked tables leave it out. Returns burst_pipeline's
        times."""
        assert in_turn or bus is None
        last, hop = self.count - 1, link.delay + link.software

        def size(tokens, h):
            return b * (P.TOKEN_BYTES if h == last else self.act * tokens)

        def step(tokens, context):
            stages, hops = self.step(tokens, context, b), [hop] * self.count
            if in_turn:  # an upload is one more place that serves one at a time
                sent = [size(tokens, h) / link.rate for h in range(self.count)]
                stages = [x for pair in zip(stages, sent, strict=True) for x in pair]
                copy = [size(tokens, h) / bus if bus else 0.0 for h in range(self.count)]
                hops = [x for c in copy for x in (c, hop + c)]
            return P.StepTime(0, 0, 0, 0, 0, stages, hops)

        def shared(k, h):
            return hop, size(p if k == 0 else 1, h), link.rate

        return P.burst_pipeline(
            step(p, start + p),
            lambda k: step(1, start + p + k),
            groups,
            m - 1,
            None if in_turn else shared,
        )

    def first_token(self, link, b, groups, p):
        """APPROXIMATION: seconds until the last of ``groups`` present at time 0 has its first
        token: one prompt alone, then one more per round of the slowest computer or upload."""
        pre, sent = self.step(p, p, b), b * p * self.act / link.rate
        alone = sum(pre) + self.count * (link.delay + link.software) + (self.count - 1) * sent
        return alone + (groups - 1) * max(*pre, sent)

    def job(self, link, b, groups, p, m):
        """APPROXIMATION: total token/s of a run with prompts first, then ``m`` tokens each."""
        t, _ = self.period(link, b, groups, p + m // 2)
        return groups * b * m / (self.first_token(link, b, groups, p) + (m - 1) * t)

    def with_prompts(self, link, b, groups, p, m):
        """PROVED upper limit on output token/s, whatever the order of service, when a finished
        group is replaced at once: (token/s, limit)."""
        pre, dec = self.step(p, p, b), self.step(1, p + m // 2, b)
        alone = self.first_token(link, b, 1, p) + (m - 1) * self.round_s(link, b, p + m // 2)
        limits = {
            "delay": groups * b * m / alone,
            "computing": b * m / max(x + (m - 1) * y for x, y in zip(pre, dec, strict=True)),
            "upload": link.rate * m / ((p + m - 1) * self.act),
        }
        why = min(limits, key=limits.get)
        return limits[why], why

    def best_job(self, link, n, p, m):
        """(token/s, batch, groups) of the best ``job`` with at most ``n`` requests."""
        tried = {(max(1, n // g), g) for g in range(1, n + 1)}
        return max((self.job(link, b, g, p, m), b, g) for b, g in tried)


def boundary(settings):
    """The settings that no other one beats in both speeds, fastest user first."""
    out, best = [], 0.0
    for s in sorted(settings, key=lambda s: (-s[0], -s[1])):
        if s[1] > best * (1 + 1e-9):
            out.append(s)
            best = s[1]
    return out


def steady(times, b):
    """Token/s per user and in total as the study measures them (run_study.concurrent_metrics):
    while every request is producing tokens. The slowest request gives the speed per user."""
    begin, end = max(t[0] for t in times), min(t[-1] for t in times)
    inside = [[x for x in t if begin - 1e-9 <= x <= end + 1e-9] for t in times]
    if end <= begin or min(map(len, inside)) < 2:
        return math.nan, math.nan
    total = sum(b * sum(x > begin + 1e-9 for x in t) for t in inside) / (end - begin)
    return 1 / max((t[-1] - t[0]) / (len(t) - 1) for t in inside), total


def nearest(line, speed):
    """The setting of the boundary with the highest total at ``speed`` or more per user."""
    return max((x for x in line if x[0] >= speed), key=lambda x: x[1], default=None)


def longest_chain(s, link, context):
    """APPROXIMATION (b = 1, equal parts): computers at which the total per computer peaks when
    contexts and delay bind."""
    load = QWEN_BYTES / s.dev.mem_bytes
    hop = link.delay + link.software + s.act / link.rate
    return load * (1 + math.sqrt(1 + sum(s.step(1, context, 1)) / (load * hop)))


def one_best(s, link, n, context):
    """PROVED: one-way delay (s) above which all ``n`` requests singly are best in both speeds:
    neither the slowest computer nor the upload is then busy for a whole round."""
    c, sent = s.step(1, context, 1), s.act / link.rate
    round_s = max(n * max(c), n * sent)
    return (round_s - sum(c) - (s.count - 1) * sent) / s.count - link.software


L = 2048  # a run starts with L - TAIL stored tokens and makes TAIL more
TAIL = int(sys.argv[sys.argv.index("--tail") + 1]) if "--tail" in sys.argv else 24
HEADER = "computers,delay_ms,upload_mbit,context,groups,batch"
RATES = {0.2: 1000}


def both(name, count, delay, mbit, length, groups, b, slow=(1.0, 1.0)):
    """Replay of one point: (token/s per user, total) as the study measures them."""
    s = Split(name, count, slow=slow)
    link = net(delay, mbit * 125e3)
    if groups * b > s.contexts(length, TAIL):
        return None
    return steady(s.burst(link, b, groups, 1, TAIL, length - TAIL), b)


def cases():
    """(name, computers, delay, Mbit/s, context, with points off the boundary)."""
    for name, count in GROUPS:
        for d in (0.2, 10, 30, 100):
            yield name, count, d, RATES.get(d, 100), L, name in (R4090, STRIX) and d in (0.2, 30)
    for count in (7, 10, 12):
        yield R4090, count, 30, 100, L, False
    for length in (512, 8192):
        yield R4090, 8, 30, 100, length, False
    for mbit in (20, 1000):
        yield R4090, 8, 30, mbit, L, False


def chosen(s, link, length, full=False):
    """About six settings spread along the boundary, with the best ones at 5 and 1 token/s per
    user, and settings off it."""
    n = s.contexts(length, TAIL)
    line = boundary(s.settings(link, n, length))
    high, low = math.log(line[0][0]), math.log(line[-1][0])
    wanted = [math.exp(high + (low - high) * k / 5) for k in range(6)]
    near = [min(line, key=lambda x: abs(math.log(x[0] / u))) for u in wanted]
    near += [x for x in (nearest(line, 5), nearest(line, 1)) if x]
    out = {}
    for x in [line[-1], *near]:
        if all(b != x[2] or abs(g - x[3]) > 0.04 * g for g, b in out):
            out[x[3], x[2]] = "boundary"
    _, _, b, g, _ = line[-1]
    if 2 * b <= n:
        out.setdefault((max(1, n // (2 * b)), 2 * b), "larger groups")
    if full:
        out.setdefault((max(1, g // 2), b), "half the groups")
        out.setdefault((min(n, 2 * line[0][3]), 1), "too many single requests")
        out[g, math.ceil(1.1 * n / g) + 1] = "does not fit"
    return out


def points():
    print(f"# Locked predictions, Qwen3-235B-A22B. Every request starts with context - {TAIL}")
    print(f"# stored tokens, then gets {TAIL} tokens (prompt_length 1). Token/s per user and in")
    print("# total while every request is producing tokens; then the same with device time")
    print("# multiplied by the factor of the slowest published result. limit: formula.")
    print(HEADER + ",user,total,user_slow,total_slow,limit,why")
    for name, count, d, mbit, length, full in cases():
        s, link = Split(name, count), net(d, mbit * 125e3)
        for (g, b), why in chosen(s, link, length, full).items():
            x = both(name, count, d, mbit, length, g, b)
            y = both(name, count, d, mbit, length, g, b, SLOW[name])
            values = [f"{v:.4g}" for v in x + y] if x else ["fails"] * 4
            limit = s.period(link, b, g, length)[1] if x else "memory"
            key = f"{count} x {name},{d},{mbit},{length},{g},{b}"
            print(",".join([key, *values, limit, why]))
    print("\n# Runs with prompts, all present at time 0, uploads shared equally: first token of")
    print("# the last request (s) and total token/s of the whole run")
    print(HEADER + ",prompt,output,last_first_token_s,run_total")
    for name, count, d, g, b in PROMPT_RUNS:
        s, link = Split(name, count), net(d)
        t = s.burst(link, b, g, 1024, TAIL)
        last = max(x[0] for x in t)
        total = g * b * TAIL / max(x[-1] for x in t)
        rate = RATES.get(d, 100)
        key = f"{count} x {name},{d},{rate},{1024 + TAIL},{g},{b},1024,{TAIL}"
        print(f"{key},{last:.4g},{total:.4g}")


PROMPT_RUNS = (
    (R4090, 8, 0.2, 15, 8),
    (R4090, 8, 30, 8, 1),
    (R4090, 8, 30, 64, 1),
    (STRIX, 4, 30, 5, 16),
)
# experiments/hardware_sources.json, r5_sources: watts of a computer under load (assumed there),
# USD per kWh, and USD per million input and output tokens at the cheapest price found.
WATTS = {R4090: 500, R5090: 650, STRIX: 150, PRO: 90}
IDLE = {R4090: 70, R5090: 80, STRIX: 12.5, PRO: 6}
KWH_USD = 0.194
PRICE = (0.072, 0.44)


def electricity(total, watts):
    """kWh per million tokens at ``total`` token/s: J per token over 3.6."""
    return watts / total / 3.6


def first_token_boundary():
    """APPROXIMATION (job, first_token): requests of 1000 prompt and 500 output tokens, all
    arriving together, one transfer at a time on each upload. The highest total token/s whose
    last first token comes within a limit; the total that pays for the electricity beside it."""
    limits = (10, 30, 60, 120, 300, math.inf)
    income = (1000 * PRICE[0] + 500 * PRICE[1]) / 500
    print("last first token within", limits, "s: total token/s (groups x batch, token/s per user)")
    for name, count in GROUPS:
        need = electricity(1, count * WATTS[name]) * KWH_USD / income
        print(f"{count} x {name}, electricity equals the cheapest API price at {need:.0f} token/s")
        for slow in ((1.0, 1.0), SLOW[name]):
            s = Split(name, count, slow=slow)
            n = s.contexts(1500, 1500)
            tried = [(b, g) for b in range(1, n + 1) for g in range(1, n // b + 1)]
            tried = [(b, g) for b, g in tried if g <= 64 or g % 8 == 0 or g == n // b]
            for d in (0.2, 30, 100):
                cells = []
                for limit in limits:
                    fits = [x for x in tried if s.first_token(net(d), *x, 1000) <= limit]
                    if not fits:
                        cells.append("-")
                        continue
                    b, g = max(fits, key=lambda x: s.job(net(d), *x, 1000, 500))
                    user = 1 / s.period(net(d), b, g, 1250)[0]
                    total = s.job(net(d), b, g, 1000, 500)
                    cells.append(f"{total:.0f} ({g} x {b}, {user:.1f})")
                print(f"  factors {slow}, {d} ms: {'; '.join(cells)}")


# (name, computers, delay ms, groups, batch, where): 1000 prompt and 500 output tokens
MIXED = (
    (PRO, 4, 30, 9, 2, "best with a first token within 30 s"),
    (PRO, 4, 30, 9, 4, "best within 60 s"),
    (PRO, 4, 30, 5, 55, "highest total, memory full"),
    (PRO, 4, 30, 18, 1, "off: 18 requests singly"),
    (PRO, 4, 30, 3, 6, "off: 18 requests in large groups"),
    (PRO, 4, 0.2, 6, 3, "best within 30 s"),
    (PRO, 4, 100, 22, 1, "best within 30 s"),
    (STRIX, 4, 30, 6, 1, "best within 60 s"),
    (STRIX, 4, 30, 9, 4, "best within 300 s"),
    (STRIX, 4, 30, 12, 79, "highest total, memory full"),
    (STRIX, 4, 30, 36, 1, "off: 36 requests singly"),
    (R4090, 8, 30, 38, 1, "best within 30 s"),
    (R4090, 8, 30, 80, 1, "best within 60 s"),
    (R4090, 8, 30, 48, 3, "highest total, memory full"),
    (R4090, 8, 30, 12, 12, "off: 144 requests in large groups"),
    (R4090, 8, 0.2, 11, 13, "highest total, memory full"),
    (R5090, 8, 30, 80, 1, "best within 60 s"),
    (R5090, 8, 30, 53, 6, "highest total, memory full"),
    (R5090, 8, 0.2, 12, 26, "highest total, memory full"),
)

ADDED = ((PRO, 4, 10, 9, 4, "chosen by lead after the first results"),)


def mixed():
    """Whole runs with prompts, uploads in turn or shared."""
    print("# Locked predictions for runs with prompts, Qwen3-235B-A22B, written 2026-12-20 after")
    print("# many_users_predictions.txt and before any run with prompts. 1000 prompt and 500")
    print("# output tokens, all requests present at time 0, nothing stored, 100 Mbit/s (1000 at")
    print("# 0.2 ms). uploads: in_turn = the first transfer ready is sent first and the delay does")
    print("# not hold the link; shared = equal shares. Device time is multiplied by two factors,")
    print("# one for generation and one for the prompt. run_total: output token/s of the whole")
    print("# run. user: slowest request, token/s after its first token, pauses included.")
    print("# best and highest: by the formula job() with the larger factors.")
    prompt_rows(MIXED, (True, False))


def prompt_rows(settings, ways):
    """The table of runs with prompts; ``ways``: uploads in turn (True), shared (False)."""
    print(
        "computers,delay_ms,groups,batch,generation_factor,prompt_factor,uploads,"
        "run_total,last_first_token_s,user,why"
    )
    for name, count, d, g, b, why in settings:
        for factors in ((1.0, 1.0), SLOW[name]):
            s = Split(name, count, slow=factors)
            for in_turn in ways:
                t = s.burst(net(d), b, g, 1000, 500, in_turn=in_turn)
                total = g * b * 500 / max(x[-1] for x in t)
                first = max(x[0] for x in t)
                user = min(499 / (x[-1] - x[0]) for x in t)
                print(
                    f"{count} x {name},{d},{g},{b},{factors[0]},{factors[1]},"
                    f"{'in_turn' if in_turn else 'shared'},{total:.4g},{first:.4g},{user:.4g},{why}",
                    flush=True,
                )


def added():
    """The runs asked for after the first results."""
    print("# Predictions for runs with prompts that were added after the first results, written")
    print("# 2026-12-20 before these runs. Model, units and columns as in")
    print("# many_users_prompt_predictions.txt; that file is unchanged.")
    prompt_rows(ADDED, (False,))


def with_bus():
    """Last first token of the RTX runs in one room, without and with the copies over the bus.
    Written after the formal runs, to explain them; 11 x 12 was not simulated when written."""
    print("computers,delay_ms,groups,batch,factors,bus,run_total,last_first_token_s,user")
    for name, g, b in ((R4090, 11, 13), (R4090, 11, 12), (R5090, 12, 26)):
        for factors in ((1.0, 1.0), SLOW[name]):
            s = Split(name, 8, slow=factors)
            for bus in (None, BUS[name]):
                t = s.burst(net(0.2), b, g, 1000, 500, in_turn=True, bus=bus)
                total = g * b * 500 / max(x[-1] for x in t)
                first = max(x[0] for x in t)
                user = min(499 / (x[-1] - x[0]) for x in t)
                print(
                    f"8 x {name},0.2,{g},{b},{factors[0]}/{factors[1]},{bus or 'none'},"
                    f"{total:.5g},{first:.4g},{user:.4g}",
                    flush=True,
                )


def money():
    """Electricity of the runs of ``mixed``, USD per million output tokens, two ways: load power
    all the time, and idle power with load power only while a computer computes. Then the sum of
    a generation run and one prompt pass of one request, as experiments/many_users_study.py
    combines them, over the second figure."""
    income = (1000 * PRICE[0] + 500 * PRICE[1]) / 500
    print(f"cheapest API price {income:.3f}, electricity {KWH_USD} USD/kWh")
    print("setting, factors, uploads: always at load power, by time computing, combined/that - 1")
    for name, count, d, g, b, _ in MIXED:
        idle, load, tokens = IDLE[name], WATTS[name], g * b * 500
        for factors in ((1.0, 1.0), SLOW[name]):
            s = Split(name, count, slow=factors)
            busy = sum(s.step(1000, 1000, b))
            busy += sum(sum(s.step(1, 1000 + k, b)) for k in range(1, 500))
            t, _ = s.period(net(d), b, g, 1250)
            joules = count * idle * t + (load - idle) * g * sum(s.step(1, 1250, b))
            joules = joules / (g * b) + load * sum(s.step(1000, 1000, 1)) / 500
            for in_turn in (True, False):
                times = s.burst(net(d), b, g, 1000, 500, in_turn=in_turn)
                end = max(x[-1] for x in times)
                whole = (count * idle * end + (load - idle) * g * busy) / tokens
                cost = [x / 3.6 * KWH_USD for x in (count * load * end / tokens, whole)]
                print(
                    f"  {count} x {name} {d} ms {g} x {b}, {factors}, "
                    f"{'in turn' if in_turn else 'shared'}: {cost[0]:.3f} {cost[1]:.3f} "
                    f"{joules / whole - 1:+.0%}"
                )


LOAD_RANGE = {R4090: (420, 550), R5090: (500, 750)}  # low and high watts under load, assumed
# (name, groups, batch, output tokens): runs at 30 ms that are too long to simulate, and short
# ones in the same regime that the simulator can check
LONG = (
    *((R4090, g, b, 500) for g, b in ((38, 1), (80, 1), (48, 3))),
    *((R5090, g, b, 500) for g, b in ((80, 1), (53, 6))),
    (R4090, 48, 3, 25),
    (R4090, 48, 3, 50),
    (R5090, 53, 6, 25),
)


def long_runs():
    """CSV of calculated whole runs with prompts of 1000 tokens, uploads in turn, 30 ms. Costs
    are USD per million output tokens; see ``money`` for the two ways to count power."""
    print(
        "computers,delay_ms,groups,batch,prompt,output,generation_factor,prompt_factor,uploads,"
        "run_total,last_first_token_s,user,usd,usd_extra,usd_low,usd_high,usd_always"
    )
    count = 8
    for name, g, b, m in LONG:
        for factors in ((1.0, 1.0), SLOW[name]):
            s = Split(name, count, slow=factors)
            times = s.burst(net(30), b, g, 1000, m, in_turn=True)
            end, tokens = max(x[-1] for x in times), g * b * m
            busy = sum(s.step(1000, 1000, b))
            busy = g * (busy + sum(sum(s.step(1, 1000 + k, b)) for k in range(1, m)))
            idle, load, (low, high) = IDLE[name], WATTS[name], LOAD_RANGE[name]
            joules = [count * idle * end + (w - idle) * busy for w in (load, low, high)]
            joules.insert(1, (load - idle) * busy)
            joules.append(count * load * end)
            user = min((m - 1) / (x[-1] - x[0]) for x in times)
            values = [tokens / end, max(x[0] for x in times), user]
            values += [j / tokens / 3.6 * KWH_USD for j in joules]
            cells = ",".join(f"{v:.4g}" for v in values)
            print(
                f"{count} x {name},30,{g},{b},1000,{m},{factors[0]},{factors[1]},in_turn,{cells}",
                flush=True,
            )


def cheapest():
    """APPROXIMATION (job): the load with the lowest electricity cost at 30 ms, requests of 1000
    prompt and 500 output tokens, for the two ways of ``money`` to count power."""
    link, p, m = net(30), 1000, 500
    print("USD per million output tokens: load (groups x batch), by time computing / always at")
    print("load power, last first token (s), token/s per user while generating")
    for name, count in GROUPS:
        for factors in ((1.0, 1.0), SLOW[name]):
            s = Split(name, count, slow=factors)
            n = s.contexts(p + m, p + m)
            rows = []
            for b in range(1, n + 1):
                busy = sum(s.step(p, p, b)) + (m - 1) * sum(s.step(1, p + m // 2, b))
                for g in range(1, n // b + 1):
                    if g > 40 and g % 4 and g != n // b:
                        continue
                    total = s.job(link, b, g, p, m)
                    used = count * IDLE[name] / total
                    used += (WATTS[name] - IDLE[name]) * busy / (b * m)
                    first = s.first_token(link, b, g, p)
                    user = 1 / s.period(link, b, g, p + m // 2)[0]
                    cost = [x / 3.6 * KWH_USD for x in (used, count * WATTS[name] / total)]
                    rows.append((*cost, g, b, first, user))
            for limit in (math.inf, 300, 60):
                fits = [r for r in rows if r[4] <= limit]
                for way, label in ((0, "computing"), (1, "always")):
                    if fits:
                        x = min(fits, key=lambda r: r[way])
                        print(
                            f"  {count} x {name} {factors}, first token within {limit} s, "
                            f"lowest {label}: {x[2]} x {x[3]}, {x[0]:.3f} / {x[1]:.3f}, "
                            f"{x[4]:.0f} s, {x[5]:.2f}"
                        )


def analysis():
    print("Best total token/s at 5, 2 and 1 token/s per user (generation only), and as published")
    for name, count in GROUPS:
        s, slow = Split(name, count), Split(name, count, slow=SLOW[name])
        n = s.contexts(L, TAIL)
        line = net(30)
        print(
            f"{count} x {name}: {n} requests fit; one best setting from "
            f"{one_best(s, line, n, L) * 1e3:.0f} ms; total per computer peaks at "
            f"{longest_chain(s, line, L):.1f} computers (30 ms)"
        )
        for d in (0.2, 10, 30, 100):
            cells = []
            for x in (s, slow):
                edge = boundary(x.settings(net(d), n, L))
                best = [nearest(edge, u) for u in (5, 2, 1)] + [edge[-1]]
                cells.append(" ".join(f"{v[1]:5.0f}" if v else "    -" for v in best))
            print(f"  {d:5} ms {cells[0]}  | {cells[1]}   (last: without a limit)")
    print("\nDrafts of 4 tokens, 2.3 to 3.2 kept: token/s per user and total at the highest total")
    for name, count in GROUPS:
        s = Split(name, count)
        n = s.contexts(L, TAIL)
        for d in (0.2, 30, 100):
            rows = [s.settings(net(d), n, L)]
            rows += [s.settings(net(d), n, L, 4, gain) for gain in (2.3, 3.2)]
            ends = [boundary(r)[-1] for r in rows]
            cells = [f"{e[0]:.1f}/{e[1]:.0f} ({e[4]})" for e in ends]
            print(f"  {count} x {name} {d} ms: {'  '.join(cells)}")
    print("\nRequests of 1000 prompt and 500 output tokens, every computer at full power:")
    print("output token/s; kWh per million output tokens; electricity over what the same request")
    print("costs at the cheapest API price. low: device time as slow as published, prompts first,")
    print("transfers in turn. high: proved limit with the calculated device time.")
    income = (1000 * PRICE[0] + 500 * PRICE[1]) / 500  # USD per million output tokens
    for name, count in GROUPS:
        watts = count * WATTS[name]
        for d in (0.2, 10, 30, 100):
            s, slow = Split(name, count), Split(name, count, slow=SLOW[name])
            n = s.contexts(1500, 1500)
            x, b, g = slow.best_job(net(d), n, 1000, 500)
            groups = range(1, n + 1)
            y, why = max(s.with_prompts(net(d), max(1, n // k), k, 1000, 500) for k in groups)
            cells = [
                f"{v:4.0f} {e:5.2f} {e * KWH_USD / income:4.2f}"
                for v, e in ((v, electricity(v, watts)) for v in (x, y))
            ]
            first = slow.first_token(net(d), b, g, 1000)
            user = 1 / slow.period(net(d), b, g, 1250)[0]
            print(
                f"  {count} x {name} {d} ms: low {cells[0]} ({g} x {b}, {user:.1f} per user, "
                f"last first token {first:.0f} s)  high {cells[1]} ({why})"
            )


# llama.cpp on a DGX Spark, seconds for 32 tokens of each of 1, 2, 4, 8, 16, 32 requests
# (benches/dgx-spark/dgx-spark.md, llama-batched-bench, build 11fb327bf), by context.
SPARK = {
    ("gpt-oss-120b", 512): (0.560, 0.874, 1.299, 1.608, 2.117, 2.898),
    ("gpt-oss-120b", 8192): (0.613, 0.981, 1.511, 2.034, 3.021, 4.537),
    ("gpt-oss-20b", 512): (0.399, 0.583, 0.820, 0.942, 1.173, 1.503),
    ("Qwen3-Coder-30B-A3B", 512): (0.548, 0.910, 1.302, 1.669, 2.212, 2.955),
    ("Qwen3-Coder-30B-A3B", 8192): (0.678, 1.149, 1.785, 2.629, 4.099, 6.696),
}


# vLLM on an RTX 4090, gpt-oss-20b, median ms between tokens by requests in a batch and context
# (github.com/chenboju/llm-serving-benchmark, dataset-cell-summary-rtx4090.csv; 16 is the most
# that ran together there, also when more requests waited).
CARD = {
    350: {1: 5.0, 2: 6.5, 4: 8.4, 8: 10.6, 16: 13.5},
    1219: {1: 5.1, 8: 10.9, 16: 14.3},
    4290: {1: 5.2, 8: 14.5, 16: 23.6},
    8390: {1: 5.4, 8: 22.3, 16: 40.0},
    16580: {1: 5.8, 8: 41.5, 16: 81.8},
}


def card():
    """Published over predicted time of a batched step, {(context, batch): ratio}."""
    m, dev = M.OSS_20, M.device(R4090)
    return {
        (c, b): t / 1e3 / M.seconds(M.stage(m, dev, range(m.layers), seq=1, context=c, batch=b))
        for c, row in CARD.items()
        for b, t in row.items()
    }


def spark():
    """Published over predicted time of a batched step. The device was set with the dense
    Qwen2.5-Coder-7B Q8_0 of the same page alone (1 request; prompt of 2048)."""
    dense = M.MoE(28, 3584, 28, 128, 4, 1, 1, 18944, 8.5, 8.5, vocab=152064, output_bits=8.5)
    coder = M.MoE(48, 2048, 32, 128, 4, 128, 8, 768, 8.5, 8.5, vocab=151936, output_bits=8.5)
    works = [M.layer_work(dense, i, 1, 528) for i in range(28)]
    launch = 5e-6
    read = sum(w[1] + w[3] for w in works) + dense.output_bytes
    memory = read / (1.1 / 32 - 9 * 28 * launch)
    prompt = [M.layer_work(dense, i, 2048, 1024) for i in range(28)]
    flops = sum(w[0] + w[2] for w in prompt) / (2048 / 2250.28)
    dev = SimpleNamespace(flops=flops, mem_Bps=memory, launch_s=launch)
    models = {"gpt-oss-120b": M.OSS_120, "gpt-oss-20b": M.OSS_20, "Qwen3-Coder-30B-A3B": coder}
    out = {}
    for (name, context), row in SPARK.items():
        m = models[name]
        for b, total in zip((1, 2, 4, 8, 16, 32), row, strict=True):
            work = M.stage(m, dev, range(m.layers), seq=1, context=context + 16, batch=b)
            out[name, context, b] = total / 32 / M.seconds(work)
    return out


def check():
    worst = 0.0
    for name, count in GROUPS:
        s = Split(name, count)
        n = s.contexts(L, TAIL)
        for d in (0.2, 10, 30, 100):
            settings = s.settings(net(d), n, L)
            line = boundary(settings)
            for x in [line[0], line[len(line) // 2], line[-1], settings[len(settings) // 3]]:
                got = steady(s.burst(net(d), x[2], x[3], 1, TAIL, L - TAIL), x[2])
                worst = max(worst, abs(got[0] / x[0] - 1), abs(got[1] / x[1] - 1))
            # beyond one_best a single setting remains, before it several
            assert (len(line) == 1) == (d / 1e3 >= one_best(s, net(d), n, L)), (name, d)
            # a larger total needs less electricity per token unless the groups get smaller
            for lo, hi in zip(line, line[1:], strict=False):
                a, c = (s.power(net(d), x[2], x[3], L, 0.1, 1) / x[1] for x in (lo, hi))
                assert hi[2] < lo[2] or c <= a * (1 + 1e-9), (name, d, lo, hi)
    print(f"formula against replay, {TAIL} tokens, largest difference {worst:.2%}")
    assert worst < 0.04
    # a slow upload: more requests than it carries only slow every user
    s, slow_link = Split(R5090, 8), net(100, 2.5e6)
    n = s.contexts(L, TAIL)
    assert one_best(s, slow_link, n, L) > slow_link.delay
    assert s.period(slow_link, 1, 272, L)[0] < 0.9 * s.period(slow_link, 1, n, L)[0]
    s = Split(R4090, 8)
    fast = Net(0, math.inf, 0)  # free network: the sum of the computers, no upload limit
    assert math.isclose(s.round_s(fast, 4, L), sum(s.step(1, L, 4)))
    assert math.isclose(s.period(net(30), 1, 1, L)[0], s.round_s(net(30), 1, L))
    ratios = spark()
    few = [v for (_, _, b), v in ratios.items() if b <= 4]
    many = [v for (_, _, b), v in ratios.items() if b >= 8]
    print(f"DGX Spark, published/predicted time: up to 4 requests {min(few):.2f} to {max(few):.2f}")
    print(f"  8 to 32 requests {min(many):.2f} to {max(many):.2f}")
    for low, high in ((0, 2000), (4000, 5000), (8000, 20000)):
        r = [v for (c, _), v in card().items() if low < c < high]
        print(f"RTX 4090 with vLLM, contexts {low} to {high}: {min(r):.2f} to {max(r):.2f}")
    print("all checks passed")


def main():
    if "--check" in sys.argv:
        check()
    elif "--cheapest" in sys.argv:
        cheapest()
    elif "--long" in sys.argv:
        long_runs()
    elif "--cost" in sys.argv:
        money()
    elif "--mixed" in sys.argv:
        mixed()
    elif "--added" in sys.argv:
        added()
    elif "--bus" in sys.argv:
        with_bus()
    elif "--first-token" in sys.argv:
        first_token_boundary()
    elif "--points" in sys.argv:
        points()
    else:
        analysis()


if __name__ == "__main__":
    main()
