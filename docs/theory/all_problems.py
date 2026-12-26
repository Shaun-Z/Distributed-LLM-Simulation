"""All problems of real homes together (question R7); predictions.md, 19.13. A simulation of my own
of the busiest hour, written from the definitions, not the simulator of the study.

    uv run python docs/theory/all_problems.py --check     # known limits, published points of R7
    uv run python docs/theory/all_problems.py --levels-A  # the predictions: all together, with an
        # extra helper that is always on; --levels-B with homes as helpers, --lower the loads from
        # which it is cheaper than an API, --away and --severe one problem changed, --only one
        # problem alone, --others, --added...
    uv run python docs/theory/all_problems.py --compare   # with the saved runs; also --pooled
"""

from __future__ import annotations

import heapq
import json
import math
import os
import random
import re
import sys
import time
from bisect import bisect_left
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_ROWS = json.loads((ROOT / "experiments" / "home_times.json").read_text())["rows"]
_TRACES = json.loads((ROOT / "experiments" / "request_traces.json").read_text())
LENGTHS = _TRACES["sample_of_prompt_and_answer_tokens"]
CURVE = [24 * x for x in _TRACES["share_of_day_by_hour"]]
PEAK = max(CURVE)
ASK, TRIES, AGAIN_S, MEMORY_S = 3, 2, 2.0, 60.0
FIRST_S, RATE, FAST = 30.0, 5.0, 16.0
OWN_PER_DAY, MOST = 30, 128
WORKERS, MOST_LOAD = 8, 50  # this computer is shared
WARM_S = 1800.0
LOAD_S = {"mac_tb5": 11.8, "mac_eth": 11.8, "strix2": 23.6}
WATT = {
    "mac_tb5": (90, 6, 4),
    "mac_eth": (90, 6, 4),
    "strix2": (150, 12.5, 2),
}  # busy, idle, number
USD_PER_KWH = 0.194
API = {"flex": (0.072, 0.44), "standard": (0.09, 0.55)}  # USD per million tokens read, written

# Every key of a case and its value without the problem.
USUAL = {
    "homes": 10, "on": 0.8, "on_hours": 4.0,
    "owner": None,  # (share of the time, hours, speed factor, share of uses without new requests)
    "speed": 1.0, "kinds": (("mac_tb5", False),), "rule": None, "caps": (24,),
    "prompt": 1.0, "answer": 1.0, "burst": None,  # (share of the time, factor, minutes)
    "open": None,  # homes that can be reached; None: one more helper that is always on
    "pass_s": 0.0, "notice_s": 0.0, "trip_s": 0.06, "cut": 0.0, "fails": 0.0,
    "ask": ASK, "kept": None,  # (share of requests, part of the prompt that they still read)
}  # fmt: skip


def line(points, x):
    xs = [p[0] for p in points]
    i = min(max(bisect_left(xs, x), 1), len(xs) - 1)
    (x0, y0), (x1, y1) = points[i - 1], points[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


@cache
def times(kind, slow, prompt_factor):
    """Seconds of a step by the number of requests, computing seconds of it, seconds of the
    prompt of each request of the sample, computing seconds of it."""
    rows = [r for r in _ROWS if r["home"] == kind and r["slow"] == slow]
    out = []
    for key in ("seconds", "busy_s"):
        step = sorted((r["batch"], r[key]) for r in rows
                      if (r["what"], r["tokens"]) == ("step", 1250))  # fmt: skip
        read = [(0, 0.0)] + sorted((r["tokens"], r[key]) for r in rows
                                   if (r["what"], r["batch"]) == ("prompt", 1))  # fmt: skip
        out.append([0.0] + [line(step, n) for n in range(1, MOST + 1)])
        out.append([line(read, round(p * prompt_factor)) for p, _ in LENGTHS])
    return out[0], out[2], out[1], out[3]


def simulate(case, load, seed, hours, peak=PEAK):
    """Counts of ``hours`` hours that are all as busy as ``peak`` times the mean hour."""
    c = USUAL | case
    unknown = set(c) - set(USUAL)
    if unknown:
        raise ValueError(f"unknown: {unknown}")
    n, a = c["homes"], c["on"]
    rng = random.Random(f"{seed}")
    end = WARM_S + hours * 3600
    tables = [times(*c["kinds"][i % len(c["kinds"])], c["prompt"]) for i in range(n)]
    less = tables
    if c["kept"]:
        part = c["prompt"] * c["kept"][1]
        less = [times(*c["kinds"][i % len(c["kinds"])], part) for i in range(n)]
    caps = [c["caps"][i % len(c["caps"])] for i in range(n)]
    answers = [max(1, round(x * c["answer"])) for _, x in LENGTHS]
    up = [rng.random() < a for _ in range(n)]
    ready, held, period = up[:], [False] * n, [0] * n
    active, waiting, read_end = [[] for _ in range(n)], [deque() for _ in range(n)], [None] * n
    steps, at, version, reads = [0.0] * n, [0.0] * n, [0] * n, [0] * n
    recent = [0.0] * n  # share of about the last minute spent reading
    slow, closed, used = [1 / c["speed"]] * n, [False] * n, [False] * n
    out = dict.fromkeys(("asked", "good", "fast", "left", "again", "passed", "tokens",
                         "passed_tokens"), 0)  # fmt: skip
    out |= {"busy_j": 0.0, "on_s": 0.0, "used_s": 0.0, "burst_s": 0.0}
    seen_at = WARM_S
    events, number = [], 0
    burst, bursting = c["burst"], False
    usual = n * load * peak / 3600
    low = 1 / (burst[0] * burst[1] + 1 - burst[0]) if burst else 1.0
    rate = usual
    k_open = c["open"]

    def push(when, kind, what=None, mark=0):
        nonlocal number
        number += 1
        heapq.heappush(events, (when, number, kind, what, mark))

    def busy(i, now, joules):
        if WARM_S <= now <= end:
            hot, idle, _ = WATT[c["kinds"][i % len(c["kinds"])][0]]
            out["busy_j"] += joules * (hot - idle)

    def advance(i, now):
        gone = now - at[i]
        kept = math.exp(-gone / MEMORY_S)
        recent[i] = recent[i] * kept + (read_end[i] is not None) * (1 - kept)
        if read_end[i] is None and active[i]:
            b = len(active[i])
            done = gone / (tables[i][0][b] * slow[i])
            steps[i] += done
            busy(i, now, done * tables[i][1][b])
        at[i] = now

    def plan(i, now):
        version[i] += 1
        if read_end[i] is None and active[i]:
            left = max(0.0, active[i][0][0] - steps[i])
            push(now + left * tables[i][0][len(active[i])] * slow[i], "done", i, version[i])

    def read(i, now):
        reads[i] += 1
        read_end[i] = None
        if waiting[i]:
            r = waiting[i][0]
            seconds = (less if r["short"] else tables)[i][2][r["n"]] * slow[i]
            read_end[i] = now + seconds
            push(read_end[i], "read", i, reads[i])

    def room(i, now):
        if not ready[i] or closed[i]:
            return False
        held_now = len(active[i]) + len(waiting[i])
        if c["rule"] is None:
            return held_now < caps[i]
        if held_now == 0:
            return True
        if held_now >= MOST:
            return False
        kept = math.exp(-(now - at[i]) / MEMORY_S)
        share = recent[i] * kept + (read_end[i] is not None) * (1 - kept)
        return (1 - share) / (tables[i][0][held_now + 1] * slow[i]) >= c["rule"]

    def give(r, i, now):
        advance(i, now)
        r["home"] = i
        waiting[i].append(r)
        busy(i, now, (less if r["short"] else tables)[i][3][r["n"]])
        if read_end[i] is None:
            read(i, now)
        plan(i, now)

    def way():
        return k_open is None or k_open >= n or any(up[:k_open])

    def finish(r, now, done):
        if not WARM_S <= r["from"] < end:
            return
        out["asked"] += 1
        if not done:
            out["left"] += 1
            return
        own, i = r["own"], r["home"]
        passed = i != own and (
            k_open is None or not (i < k_open or (own is not None and own < k_open))
        )
        first = r["first"] - r["from"] + (i != own) * c["trip_s"] + passed * c["pass_s"]
        tokens = answers[r["n"]]
        speed = (tokens - 1) / (now - r["first"]) if tokens > 1 else math.inf
        out["good"] += first <= FIRST_S and speed >= RATE
        out["fast"] += first <= FIRST_S and speed >= FAST
        out["tokens"] += tokens
        out["again"] += r["again"] > 0
        out["passed"] += passed
        out["passed_tokens"] += passed * tokens

    def seek(r, now):
        own = r["own"]
        if r["again"] and not way() and (own is None or not up[own]):
            finish(r, now, False)
            return
        if own is not None and room(own, now):
            give(r, own, now)
            return
        among = [i for i in range(n) if i != own]
        push(now + c["trip_s"], "answer", r, rng.sample(among, min(c["ask"], len(among))))

    def lose(i, now, those):
        for r in sorted(those, key=lambda r: r["from"]):
            r["again"] += 1
            push(now + c["notice_s"], "seek", r)

    def stop(i, now):
        advance(i, now)
        lost = [r for _, _, r in active[i]] + list(waiting[i])
        active[i], read_end[i] = [], None
        waiting[i].clear()
        version[i] += 1
        reads[i] += 1
        period[i] += 1
        up[i] = ready[i] = False
        if k_open is not None and i < k_open and not way():
            for j in range(n):
                those = [r for _, _, r in active[j] if r["own"] != j]
                those += [r for r in waiting[j] if r["own"] != j]
                if not those:
                    continue
                advance(j, now)
                head = bool(waiting[j]) and waiting[j][0]["own"] != j
                active[j] = [x for x in active[j] if x[2]["own"] == j]
                heapq.heapify(active[j])
                waiting[j] = deque(r for r in waiting[j] if r["own"] == j)
                if head:
                    read(j, now)
                plan(j, now)
                lost += those
        lose(i, now, lost)

    def start(i, now):
        up[i], at[i], recent[i] = True, now, 0.0
        period[i] += 1
        push(now + LOAD_S[c["kinds"][i % len(c["kinds"])][0]], "ready", i, period[i])

    wanted = up[:]
    for i in range(n):
        if a < 1:
            mean = c["on_hours"] * 3600 * (1 if up[i] else (1 - a) / a)
            push(rng.expovariate(1 / mean), "switch", i)
        if c["owner"] and c["owner"][0]:
            share, long, factor, no_new = c["owner"]
            used[i] = rng.random() < share
            if used[i]:
                slow[i], closed[i] = 1 / c["speed"] / factor, rng.random() < no_new
            mean = long * 3600 * (1 if used[i] else (1 - share) / share)
            push(rng.expovariate(1 / mean), "owner", i)
    if burst:
        bursting = rng.random() < burst[0]
        rate = usual * low * (burst[1] if bursting else 1)
        mean = burst[2] * 60 * (1 if bursting else (1 - burst[0]) / burst[0])
        push(rng.expovariate(1 / mean), "burst")
    if c["cut"]:
        push(WARM_S, "cut")
    fastest = usual * low * burst[1] if burst else usual
    push(rng.expovariate(fastest), "new")
    push(WARM_S, "look")
    while events:
        now, _, kind, what, mark = heapq.heappop(events)
        if now > WARM_S:
            gone = min(now, end) - seen_at
            if gone > 0:
                out["on_s"] += gone * sum(up)
                out["used_s"] += gone * sum(used)
                out["burst_s"] += gone * bursting
                seen_at = min(now, end)
        if kind == "new":
            if now >= end:
                continue
            push(now + rng.expovariate(fastest), "new")
            if rng.random() * fastest > rate:
                continue
            own = rng.randrange(n) if rng.random() < OWN_PER_DAY / (24 * load) else None
            r = {"from": now, "n": rng.randrange(len(LENGTHS)), "own": own, "first": None}
            r |= {"again": 0, "asks": 0, "home": None}
            r["short"] = bool(c["kept"]) and rng.random() < c["kept"][0]
            seek(r, now)
        elif kind == "seek":
            seek(what, now)
        elif kind == "answer":
            r, own = what, what["own"]
            some = [i for i in mark if room(i, now)] if way() else []
            if c["fails"]:
                some = [i for i in some if rng.random() >= c["fails"]]
            if own is not None and room(own, now):
                give(r, own, now)
            elif some:
                least = min(len(active[i]) + len(waiting[i]) for i in some)
                give(r, rng.choice([i for i in some if len(active[i]) + len(waiting[i]) == least]),
                     now)  # fmt: skip
            else:
                r["asks"] += 1
                if (r["asks"] >= TRIES and not r["again"]) or now > end + 7200:
                    finish(r, now, False)
                else:
                    push(now + AGAIN_S, "seek", r)
        elif kind == "read" and mark == reads[what]:
            i = what
            advance(i, now)
            r = waiting[i].popleft()
            r["first"] = r["first"] or now
            number += 1
            heapq.heappush(active[i], (steps[i] + answers[r["n"]] - 1, number, r))
            read(i, now)
            plan(i, now)
        elif kind == "done" and mark == version[what]:
            i = what
            advance(i, now)
            steps[i] = max(steps[i], active[i][0][0])
            while active[i] and active[i][0][0] <= steps[i] + 1e-9:
                finish(heapq.heappop(active[i])[2], now, True)
            plan(i, now)
        elif kind == "switch":
            i = what
            if now > end:
                continue
            wanted[i] = not wanted[i]
            mean = c["on_hours"] * 3600 * (1 if wanted[i] else (1 - a) / a)
            push(now + rng.expovariate(1 / mean), "switch", i)
            if wanted[i] and not up[i] and not held[i]:
                start(i, now)
            elif up[i] and not wanted[i]:
                stop(i, now)
        elif kind == "ready" and mark == period[what]:
            ready[what] = True
        elif kind == "owner":
            i = what
            if now > end:
                continue
            share, long, factor, no_new = c["owner"]
            advance(i, now)
            old, used[i] = slow[i], not used[i]
            slow[i] = 1 / c["speed"] / (factor if used[i] else 1)
            closed[i] = used[i] and rng.random() < no_new
            if read_end[i] is not None:
                reads[i] += 1
                read_end[i] = now + (read_end[i] - now) * slow[i] / old
                push(read_end[i], "read", i, reads[i])
            plan(i, now)
            mean = long * 3600 * (1 if used[i] else (1 - share) / share)
            push(now + rng.expovariate(1 / mean), "owner", i)
        elif kind == "burst":
            if now > end:
                continue
            bursting = not bursting
            rate = usual * low * (burst[1] if bursting else 1)
            mean = burst[2] * 60 * (1 if bursting else (1 - burst[0]) / burst[0])
            push(now + rng.expovariate(1 / mean), "burst")
        elif kind == "cut":
            for i in rng.sample(range(n), round(c["cut"] * n)):
                held[i] = True
                if up[i]:
                    stop(i, now)
    return out


def fitted(ys, xs):
    """Mean of ys and its half width, corrected for columns of xs whose expected value is 0."""
    n, k = len(ys), len(xs[0]) if xs else 0
    ym = sum(ys) / n
    use = [j for j in range(k) if len({x[j] for x in xs}) > 1]
    if n < 4 * (len(use) + 2):
        use = []
    means = [sum(x[j] for x in xs) / n for j in use]
    a = [[sum((x[j] - mj) * (x[i] - mi) for x in xs) for i, mi in zip(use, means, strict=True)]
         + [sum((x[j] - mj) * (y - ym) for x, y in zip(xs, ys, strict=True))]
         for j, mj in zip(use, means, strict=True)]  # fmt: skip
    m = len(use)
    for p in range(m):
        top = max(range(p, m), key=lambda q: abs(a[q][p]))
        a[p], a[top] = a[top], a[p]
        for q in range(m):
            if q != p and a[p][p]:
                f = a[q][p] / a[p][p]
                a[q] = [u - f * v for u, v in zip(a[q], a[p], strict=True)]
    b = [a[p][m] / a[p][p] if a[p][p] else 0.0 for p in range(m)]
    fixed = [y - sum(bj * x[j] for bj, j in zip(b, use, strict=True))
             for x, y in zip(xs, ys, strict=True)]  # fmt: skip
    mean = sum(fixed) / n
    spread = math.sqrt(sum((y - mean) ** 2 for y in fixed) / max(1, n - 1 - m) / n)
    return mean, 1.96 * spread


def summary(case, parts, hours):
    c = USUAL | case
    seconds = hours * 3600
    owner = c["owner"][0] if c["owner"] else 0.0
    burst = c["burst"][0] if c["burst"] else 0.0
    xs = [(p["on_s"] / seconds / c["homes"] - c["on"], p["used_s"] / seconds / c["homes"] - owner,
           p["burst_s"] / seconds - burst) for p in parts]  # fmt: skip
    if c["cut"]:
        xs = [() for _ in parts]
    parts, xs = zip(*[(p, x) for p, x in zip(parts, xs, strict=True) if p["asked"]], strict=True)
    out = {}
    for key in ("good", "fast", "left", "again", "passed"):
        out[key], out[key + "_pm"] = fitted([p[key] / p["asked"] for p in parts], xs)
    tokens = sum(p["tokens"] for p in parts)
    out["usd"] = sum(p["busy_j"] for p in parts) / 3.6e6 * USD_PER_KWH / tokens * 1e6
    out["asked"] = sum(p["asked"] for p in parts)
    return out


def _one(job):
    return simulate(*job)


def run(jobs, seeds=96, hours=2, peak=PEAK):
    """{key: summary} of ``jobs`` {key: (case, load)}; the same seeds for each."""
    todo = [
        (case, load, seed, hours, peak) for case, load in jobs.values() for seed in range(seeds)
    ]
    order = sorted(range(len(todo)), key=lambda j: -todo[j][1])
    while os.getloadavg()[0] > MOST_LOAD:
        time.sleep(10)
    with ProcessPoolExecutor(WORKERS) as pool:
        done = dict(zip(order, pool.map(_one, [todo[j] for j in order], chunksize=2), strict=True))
    return {key: summary(case, [done[i * seeds + s] for s in range(seeds)], hours)
            for i, (key, (case, _)) in enumerate(jobs.items())}  # fmt: skip


def show(rows):
    for key, x in rows.items():
        print(f"{key}: good {100 * x['good']:.1f} ±{100 * x['good_pm']:.1f}  fast "
              f"{100 * x['fast']:.1f}  left {100 * x['left']:.1f}  again {100 * x['again']:.2f}  "
              f"passed {100 * x['passed']:.0f}  added {x['usd']:.3f} USD/M", flush=True)  # fmt: skip


# --------------------------------------------------------------------------------------
# The four levels, fixed on 2026-12-25 (messages 1779 and the one after it)
# --------------------------------------------------------------------------------------

FASTER, SLOWER, STRIX = ("mac_tb5", False), ("mac_tb5", True), ("strix2", False)
LEVELS = ("mild", "usual", "harder evening", "severe")
_USE = {"owner": (0.25, 2, 0.8, 0.2)}
_BURST = {"burst": (0.1, 2, 5)}
_MIXED = {"kinds": (FASTER,) * 7 + (SLOWER,) * 3}
_PASS = {"pass_s": 0.36, "notice_s": 6.0}
PROBLEMS = {  # one entry for each level; "on" is the share in the six busiest hours
    "homes off": ({"on": 0.89}, {"on": 0.74}, {"on": 0.60}, {"on": 0.45, "on_hours": 2.0}),
    "off together": ({}, {}, {}, {"cut": 0.3}),
    "owner's use": ({"owner": (0.1, 2, 0.9, 0.0)}, _USE, _USE, {"owner": (0.5, 2, 0.5, 1 / 3)}),
    "heat": ({}, {"speed": 0.93}, {"speed": 0.93}, {"speed": 0.83}),
    "slower homes": ({}, _MIXED, _MIXED,
                     {"kinds": (FASTER,) * 5 + (SLOWER,) * 3 + (STRIX,) * 2}),
    "longer prompts": ({}, {"prompt": 2.0}, {"prompt": 2.0}, {"prompt": 4.0}),
    "longer answers": ({}, {}, {"answer": 1.5}, {"answer": 2.0}),
    "bursts": ({}, _BURST, _BURST, {"burst": (0.1, 4, 5)}),
    "delay and loss noticed late": (_PASS, _PASS, _PASS,
                                    {"pass_s": 2.0, "notice_s": 30.0, "trip_s": 0.2}),
}  # fmt: skip
HELPERS = (5, 3, 3, 1)  # version B; version A has one more computer that is always on
OTHER_HOURS_ON = (0.89, 0.74, 0.74, 0.47)


def together(level, without=(), **other):
    out = {"rule": 6.0}
    for key, those in PROBLEMS.items():
        if key not in without:
            out |= those[level]
    return out | other


def added_usd(load, points):
    """Added USD per million tokens over the day, from {rate of the hour: added USD}."""
    cost = [(max(f * load, points[0][0]), f) for f in CURVE]
    return sum(f * line(points, x) for x, f in cost) / sum(CURVE)


def idle_usd(case, on, load, helper_w=0.0):
    """USD per million written tokens for the idle power of the homes while they are on, and of a
    helper computer that is always on, shared by the homes."""
    c = USUAL | case
    kinds = [c["kinds"][i % len(c["kinds"])][0] for i in range(c["homes"])]
    watts = sum(WATT[k][1] * WATT[k][2] for k in kinds) / len(kinds)
    tokens = load * c["answer"] * sum(a for _, a in LENGTHS) / len(LENGTHS)
    return (watts * on + helper_w / c["homes"]) / 1000 * USD_PER_KWH / tokens * 1e6


def api_usd(case, tier="flex"):
    c = USUAL | case
    read, written = (sum(x) for x in zip(*LENGTHS, strict=True))
    price = API[tier]
    return price[1] + price[0] * read * c["prompt"] / (written * c["answer"])


def upper(points, key="good", need=0.95):
    """Highest load with ``need`` or more, on straight lines between the loads that were run."""
    loads = sorted(points)
    if points[loads[0]][key] < need:
        return f"below {loads[0]}"
    for x0, x1 in zip(loads, loads[1:], strict=False):
        y0, y1 = points[x0][key], points[x1][key]
        if y1 < need:
            return f"{x0 + (x1 - x0) * (y0 - need) / (y0 - y1):.0f}"
    return f"above {loads[-1]}"


def limits(cases, loads, seeds, hours=2):
    """Prints the shares at ``loads`` {name: loads} and the upper limits of ``cases``."""
    done = run({(k, x): (c, x) for k, c in cases.items() for x in loads[k]}, seeds, hours)
    for k in cases:
        at = {x: done[k, x] for x in loads[k]}
        cells = "  ".join(f"{x}: {100 * v['good']:.1f} ±{100 * v['good_pm']:.1f} "
                          f"({100 * v['fast']:.0f})" for x, v in at.items())  # fmt: skip
        print(f"{k} | {cells} | limit {upper(at)}, at 16 token/s {upper(at, 'fast')}", flush=True)


LOADS = ((155, 310, 380, 430), (30, 60, 90, 130), (15, 30, 60, 90), (1, 3, 10, 20))


def levels(version):
    cases, loads = {}, {}
    for i, name in enumerate(LEVELS):
        cases[name] = together(i, open=None if version == "A" else HELPERS[i])
        loads[name] = LOADS[i]
    limits({k: cases[k] for k in LEVELS[:3]}, loads, 192)
    limits({k: cases[k] for k in LEVELS[3:]}, loads, 384, 1)


def lower(helper_w=0.0):
    """Loads from which the electricity costs less than an API."""
    for i, name in enumerate(LEVELS):
        case = together(i) | {"cut": 0.0}
        on = (18 * OTHER_HOURS_ON[i] + 6 * case["on"]) / 24
        rates = (2, 10, 30, 60, 120, 300)
        done = run({x: (case, x) for x in rates}, 48, 2, 1.0)
        points = [(x, done[x]["usd"]) for x in rates]
        found = []
        for tier in API:
            price = api_usd(case, tier)
            x = 1.0
            while added_usd(x, points) + idle_usd(case, on, x, helper_w) > price and x < 400:
                x *= 1.01
            found.append(f"{tier} {price:.2f} USD/M from {x:.0f}")
        print(f"{name} | added {added_usd(30, points):.2f} USD/M at 30 | {'; '.join(found)}")


def one_by_one(part):
    """From the usual level with version A: one problem taken away, or one set to severe."""
    cases = {"usual": together(1)}
    if part == "away":
        cases |= {f"without {k}": together(1, (k,)) for k in PROBLEMS if PROBLEMS[k][1]}
    else:
        cases |= {f"{k} severe": together(1, **PROBLEMS[k][3]) for k in PROBLEMS}
        cases |= {f"helpers: {k} of 10": together(1, open=k) for k in (3, 1)}
    limits(cases, dict.fromkeys(cases, (30, 90, 130, 200)), 96, 1 if part != "away" else 2)


def only():
    """R7 with one problem at the usual level (off together: 30%)."""
    base = {"rule": 6.0}
    cases = {"R7 with the rule": base}
    cases |= {f"only {k}": base | (PROBLEMS[k][1] or PROBLEMS[k][3]) for k in PROBLEMS
              if k != "longer answers"}  # fmt: skip
    cases |= {"only answers x1.5": base | {"answer": 1.5}, "only 3 of 10 help": base | {"open": 3}}
    cases |= {"every home at 0.83 of the speed": base | {"speed": 0.83}}
    cases |= {"all small problems": base | {"on": 0.79, "fails": 0.1} | _PASS}
    limits(cases, dict.fromkeys(cases, (155, 310)), 64)


def others():
    """Usual level: fixed limits of requests at once; all small problems."""
    fixed = together(1, rule=None, caps=(24,) * 7 + (16,) * 3)
    small = together(1, on=0.73, fails=0.1)
    cases = {"usual, at most 24 or 16": fixed, "usual and all small problems": small}
    limits(cases, dict.fromkeys(cases, (30, 60, 90, 130)), 192)


def added(part):
    """Cases of the final design that the first file does not have (message 1784)."""
    if part in ("A", "B"):  # severe with one problem taken away (message 1789)
        cases = {f"{part}, severe without {k}": together(3, (k,), open=None if part == "A" else 1)
                 for k in PROBLEMS}  # fmt: skip
        limits(cases, dict.fromkeys(cases, (1, 5, 10, 20)), 128, 1)
        return
    if part == "on":
        limits({"usual, always on": together(1, on=1.0)}, {"usual, always on": (90, 130, 170)}, 96)
        lower(10.0)
        return
    if part == "homes":  # thirty homes, the kinds in the same shares
        cases, loads = {}, {}
        some = ((310, 400, 470), (90, 130, 170), (60, 90, 120), (3, 10))
        for i, name in enumerate(LEVELS):
            case = together(i, homes=30)
            case |= {"kinds": tuple(k for k in case.get("kinds", (FASTER,) * 10) for _ in "123")}
            cases |= {f"30, {name}, A": case, f"30, {name}, B": case | {"open": 3 * HELPERS[i]}}
            loads |= dict.fromkeys((f"30, {name}, A", f"30, {name}, B"), some[i])
        limits({k: cases[k] for k in list(cases)[:6]}, loads, 24)
        limits({k: cases[k] for k in list(cases)[6:]}, loads, 48, 1)
        return
    cases = {
        "on 89%": together(1, on=0.89),
        "ask 6 homes": together(1, ask=6),
        "earlier text kept": together(1, kept=(5 / 7, 0.35)),
        "all homes slower": together(1, kinds=(SLOWER,)),
        "all homes Strix Halo": together(1, kinds=(STRIX,)),
        "off together 50%": together(1, cut=0.5),
    }
    loads = {"on 89%": (90, 130, 170), "ask 6 homes": (60, 90, 130)}
    loads |= {"earlier text kept": (90, 130, 170, 220), "all homes slower": (30, 60, 90)}
    loads |= {"all homes Strix Halo": (1, 5, 10, 20), "off together 50%": (5, 15, 30, 90)}
    limits({k: cases[k] for k in list(cases)[:5]}, loads, 96)
    limits({"off together 50%": cases["off together 50%"]}, loads, 192, 1)


# --------------------------------------------------------------------------------------
# After the runs of the study were saved
# --------------------------------------------------------------------------------------

_KEYS = dict(zip(PROBLEMS, ("off", "together", "owner", "heat", "slower", "prompts", "answers",
                            "bursts", "late"), strict=True))  # fmt: skip
_NAMES = dict(zip(LEVELS, ("mild", "usual", "harder", "severe"), strict=True))
_OTHERS = {
    "R7 with the rule": "r7", "only answers x1.5": "only-answers",
    "only 3 of 10 help": "only-helpers", "every home at 0.83 of the speed": "only-heat-most",
    "all small problems": "small-r7", "usual, at most 24 or 16": "usual-fixed-limit",
    "usual and all small problems": "small-usual", "on 89%": "on-89", "ask 6 homes": "ask-6",
    "earlier text kept": "same-home", "all homes slower": "all-slower-mac",
    "all homes Strix Halo": "all-strix", "off together 50%": "severe-together50",
    "usual, always on": "usual-always-on", "helpers: 3 of 10": "severe-helpers3",
    "helpers: 1 of 10": "severe-helpers1",
}  # fmt: skip


def name_in_study(part, name):
    if name in _OTHERS:
        return _OTHERS[name]
    if part in ("levels-A", "levels-B"):
        return _NAMES[name] + ("-extra" if part[-1] == "A" else "-homes")
    if part == "added30":
        _, level, version = name.split(", ")
        return f"homes30-{_NAMES[level]}-{'extra' if version == 'A' else 'homes'}"
    if part in ("added-A", "added-B"):
        version = "extra" if part[-1] == "A" else "homes"
        return f"severe-{version}-without-{_KEYS[name.split(' without ')[1]]}"
    if name.startswith("without "):
        return "without-" + _KEYS[name[8:]]
    if name.startswith("only "):
        return "only-" + _KEYS[name[5:]]
    return "usual" if name == "usual" else "severe-" + _KEYS[name.removesuffix(" severe")]


def compare():
    """The two locked files against experiments/homes_all/*.json, at the loads both have."""
    cases, rows, both_have = {}, [], []
    for part in ("levels", "single", "added", "remedies", "groups"):
        path = ROOT / "experiments" / "homes_all" / f"{part}.json"
        cases |= json.loads(path.read_text())["cases"]
    for file in ("all_problems_predictions.txt", "all_problems_added.txt"):
        part = ""
        for text in (Path(__file__).parent / file).read_text().splitlines():
            if text.startswith("--"):
                part = text[2:].strip()
            elif "| limit" in text:
                name, cells = (x.strip() for x in text.split(" | ")[:2])
                case = cases[name_in_study(part, name)]
                found = case["loads"]
                mine, fast = re.search(r"limit (.*), at 16 token/s (.*)", text).groups()
                theirs, ends = case["upper_good"]["load"], case["upper_good"]["interval95"]
                row = (part, name, mine, theirs, ends, fast, case["upper_fast"]["load"])
                if row not in both_have:
                    both_have.append(row)
                for load, good, pm, _ in re.findall(r"(\d+): ([\d.]+) ±([\d.]+) \((\d+)\)", cells):
                    if load in found:
                        low, high = (100 * x for x in found[load]["good_interval95"])
                        gap = float(good) - 100 * found[load]["good"]
                        both = math.hypot(float(pm), (high - low) / 2, 0.06)
                        rows.append((abs(gap) / both, part, name, load, good, gap))
    gaps = sorted(abs(x[-1]) for x in rows)
    print(f"{len(rows)} shares; median gap {gaps[len(gaps) // 2]:.1f} points, 90% within "
          f"{gaps[int(0.9 * len(gaps))]:.1f}, mean with sign {sum(x[-1] for x in rows) / len(rows):.2f}")  # fmt: skip
    print("larger than both uncertainties:", sum(x[0] > 1 for x in rows))
    for size, part, name, load, good, gap in sorted(rows, reverse=True):
        if size > 1:
            print(f"  {part}, {name} at {load}: predicted {good}, {gap:+.1f}")
    print("upper limits: predicted / study [95%], in brackets at 16 token/s")
    for part, name, mine, theirs, ends, fast, fast_study in both_have:
        print(f"  {part}, {name}: {mine} / {theirs} {ends} ({fast} / {fast_study})")
    gaps = [(float(x[2]) / x[3] - 1, *x[:2]) for x in both_have if x[2][0].isdigit() and x[3]]
    print(f"{len(gaps)} limits with a number on both sides, "
          f"{sum(abs(x[0]) <= 0.15 for x in gaps)} within 15%, largest {max(gaps, key=lambda x: abs(x[0]))}")  # fmt: skip


def pooled():
    """My predictions are means over runs; the study counts all requests together."""
    severe = together(1, burst=(0.1, 4, 5))
    jobs = {"bursts severe": (severe, 130, 2, 128), "usual": (together(1), 130, 2, 128)}
    jobs |= {"mild": (together(0), 430, 2, 128), "severe": (together(3), 10, 1, 384)}
    with ProcessPoolExecutor(WORKERS) as pool:
        for key, (case, load, hours, seeds) in jobs.items():
            todo = [(case, load, 5000 + seed, hours) for seed in range(seeds)]
            parts = list(pool.map(_one, todo, chunksize=4))
            good = sum(x["good"] for x in parts) / sum(x["asked"] for x in parts)
            print(f"{key} at {load}: mean over runs {100 * summary(case, parts, hours)['good']:.1f}, "
                  f"all requests together {100 * good:.1f}")  # fmt: skip


def check():
    """Published points of R7 (all with a fixed 24 or 16), and limits that are known."""
    show(run({
        "310, R7 96.7 (ask 3, twice)": ({}, 310),
        "155, R7 99.7": ({}, 155),
        "200 slower, central list 92.9": ({"kinds": (("mac_tb5", True),), "caps": (16,)}, 200),
        "310, 50% on, central list 60.9": ({"on": 0.5}, 310),
        "310, 30% off together, central list 73.2": ({"cut": 0.3}, 310),
        "310, 3 open, 96.0 to 96.9": ({"open": 3}, 310),
        "100, always on, must be about 100": ({"on": 1.0}, 100),
    }, seeds=64))  # fmt: skip


if __name__ == "__main__":
    parts = {"--check": check, "--levels-A": lambda: levels("A"), "--levels-B": lambda: levels("B")}
    parts |= {"--lower": lower, "--away": lambda: one_by_one("away"), "--only": only}
    parts |= {"--severe": lambda: one_by_one("severe"), "--others": others}
    parts |= {"--added": lambda: added(""), "--added-30": lambda: added("homes")}
    parts |= {f"--added-{k}": lambda k=k: added(k) for k in ("A", "B", "on")}
    parts |= {"--compare": compare, "--pooled": pooled}
    if len(sys.argv) != 2 or sys.argv[1] not in parts:
        raise SystemExit(f"one of {', '.join(parts)}")
    parts[sys.argv[1]]()
