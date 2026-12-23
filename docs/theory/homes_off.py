"""Homes that switch off: whole requests passed between homes against one model split over four
homes; predictions.md, 19.8. A calculation, not a simulator run.

    uv run python docs/theory/homes_off.py              # the tables
    uv run python docs/theory/homes_off.py --json FILE  # the same for the page
    uv run python docs/theory/homes_off.py --check      # against a small simulation, about a minute
"""

from __future__ import annotations

import bisect
import heapq
import json
import math
import os
import random
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import home_links as H  # noqa: E402
import whole_requests as W  # noqa: E402

GIVE_UP_S, MISSED = 22.0, 0.05  # a request leaves after this wait; at most this share may leave
LATER_S, OWN = W.LATER_S, W.OWN
HOMES, HOURS = (3, 10, 30), (1, 4, 12)
# Share of the time a home is on. 0.62 and 0.81: means published for volunteers' computers.
ON = (0.5, 0.62, 0.8, 0.95, 1.0)
SPEEDS = (1.0, H.SLOW)
DELAY_MS, GROUP = 30, 4
SOURCES = {
    "on 0.81 of the time (330,000 volunteers' computers)": "https://arxiv.org/pdf/cs/0602061",
    "available 0.62 of the time, mean stretch 20 h, median 8 h (112,268 volunteers' computers)":
        "https://mescal.imag.fr/membres/derrick.kondo/pubs/kondo_grid08.pdf",
}  # fmt: skip
# Share of homes on during the 6 hours in which all outside users ask, and in the other 18.
EVENINGS = {
    "always on": (1.0, 1.0),
    "on in the evening, off at night": (0.95, 0.75),
    "no daily pattern": (0.8, 0.8),
    "20% fewer in these hours, as published for Europe at night": (0.67, 0.84),
    "off when outside users ask": (0.35, 0.95),
}


def binomial(n, a):
    return [math.comb(n, k) * a**k * (1 - a) ** (n - k) for k in range(n + 1)]


# --------------------------------------------------------------------------------------
# Homes stay on for hours and answer in seconds, so the queue is taken as settled for the number
# k of homes that are on (APPROXIMATION); k is binomial (exact for independent homes, whatever
# the lengths of the stretches). For fixed k: Poisson requests, exponential lengths, requests
# leave after GIVE_UP_S without a home (M/M/k+D, exact).
# --------------------------------------------------------------------------------------


def queue(k, load, mean_s):
    """(nobody waits, density of the wait at 0, its decay, share that leaves)."""
    if k == 0:
        return 0.0, 0.0, 0.0, 1.0
    p, idle = 1.0, 1.0
    for j in range(1, k):
        p *= load / j
        idle += p
    start, decay = load / mean_s * p, (k - load) / mean_s
    x = decay * GIVE_UP_S
    waits = start * (GIVE_UP_S if abs(x) < 1e-9 else -math.expm1(-x) / decay)
    leaves = start * math.exp(-x) * mean_s / k
    total = idle + waits + leaves
    return idle / total, start / total, decay, leaves / total


def integral(rate, upto):
    """Of exp(-rate v) and of v exp(-rate v) from 0 to ``upto``."""
    if abs(rate * upto) < 1e-6:
        return upto, upto * upto / 2
    e = math.exp(-rate * upto)
    return (1 - e) / rate, (1 - e * (1 + rate * upto)) / rate**2


def service(homes, on, users, mean_s, one, own, hours=None):
    """What outside users get: ``one`` and ``own`` are the shares of a home's time that one
    outside user and the home's own people (only while it is on) ask for."""
    if hours:  # answers that start again take longer: 1/(1/S - 1/m) on average
        mean_s = 1 / (1 / mean_s - 1 / (3600 * hours))
    left = wait = 0.0
    parts = []
    for k, w in enumerate(binomial(homes, on)):
        if w > 0:
            idle, start, decay, leaves = queue(k, one * users + own * k, mean_s)
            left += w * leaves
            wait += w * start * integral(decay, GIVE_UP_S)[1]
            parts.append((w * idle, w * start, decay))
    served = 1 - left

    def later(t):  # share of the served whose whole answer comes later than t
        out = 0.0
        for idle, start, decay in parts:
            v = min(t, GIVE_UP_S)
            out += (idle + start * integral(decay - 1 / mean_s, v)[0]) * math.exp(-t / mean_s)
            out += start * (integral(decay, GIVE_UP_S)[0] - integral(decay, v)[0])
        return out / served

    low, high = 0.0, 40 * mean_s
    for _ in range(50 if served > 0 else 0):
        mid = (low + high) / 2
        low, high = (mid, high) if later(mid) > 0.05 else (low, mid)
    return {"missed": left, "wait_s": wait / served if served > 0 else None, "p95_s": high}


def users(homes, on, mean_s, one=OWN, own=OWN):
    """Most outside users with at most MISSED leaving and a mean wait of at most LATER_S."""

    def fine(n):
        s = service(homes, on, n, mean_s, one, own)
        return s["missed"] <= MISSED and s["wait_s"] <= LATER_S

    if not fine(1):
        return 0
    low, high = 1, 2
    while fine(high):
        low, high = high, 2 * high
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (mid, high) if fine(mid) else (low, mid)
    return low


def least_on(homes, wanted, mean_s):
    """Smallest share of the time on with which ``homes`` serve ``wanted`` outside users."""
    low, high = 0.0, 1.0
    for _ in range(20):
        mid = (low + high) / 2
        low, high = (low, mid) if users(homes, mid, mean_s) >= wanted else (mid, high)
    return high


# --------------------------------------------------------------------------------------
# If nobody leaves, requests pile up while too few homes are on, and the lengths of the stretches
# count. Number of homes on and number of requests form a Markov chain, solved exactly for
# exponential stretches; only the share above GIVE_UP_S takes the homes on as fixed meanwhile.
# --------------------------------------------------------------------------------------


def mul(a, b):
    columns = list(zip(*b, strict=True))
    return [[math.sumprod(r, c) for c in columns] for r in a]


def mix(a, b, sign=1):
    return [[x + sign * y for x, y in zip(r, q, strict=True)] for r, q in zip(a, b, strict=True)]


def diagonal(v):
    return [[x if i == j else 0.0 for j in range(len(v))] for i, x in enumerate(v)]


def inverse(a):
    n = len(a)
    rows = [[*r, *e] for r, e in zip(a, diagonal([1.0] * n), strict=True)]
    for i in range(n):
        p = max(range(i, n), key=lambda q: abs(rows[q][i]))
        rows[i], rows[p] = rows[p], rows[i]
        rows[i] = [x / rows[i][i] for x in rows[i]]
        for q in range(n):
            if q != i and (f := rows[q][i]):
                rows[q] = [x - f * y for x, y in zip(rows[q], rows[i], strict=True)]
    return [r[n:] for r in rows]


def patient(homes, on, users, mean_s, one, own, hours):
    """(share that waits longer than GIVE_UP_S, mean wait) if every request stays in line."""
    ks, stretch = range(homes + 1), 3600 * hours
    asks = [(one * users + own * k) / mean_s for k in ks]
    mean_s = 1 / (1 / mean_s - 1 / stretch)  # answers that start again, as in service()
    average = math.sumprod(binomial(homes, on), asks)
    if average >= homes * on / mean_s:
        return 1.0, math.inf  # more work than the homes can do on average
    moves = diagonal([0.0] * (homes + 1))
    for k in ks:
        if k < homes:
            moves[k][k + 1] = (homes - k) * on / (1 - on) / stretch
        if k:
            moves[k][k - 1] = k / stretch
        moves[k][k] = -sum(moves[k])
    up, full = diagonal(asks), diagonal([k / mean_s for k in ks])
    unit = diagonal([1.0] * (homes + 1))
    # First passage one level down by logarithmic reduction, then the ratio of successive levels.
    inner = inverse(mix(mix(up, full), moves, -1))
    high, low = mul(inner, up), mul(inner, full)
    ratio, goes = high, low
    for _ in range(60):
        both = inverse(mix(mix(unit, mul(high, low), -1), mul(low, high), -1))
        high, low = mul(both, mul(high, high)), mul(both, mul(low, low))
        goes, ratio = mix(goes, mul(ratio, low)), mul(ratio, high)
        if max(abs(1 - sum(r)) for r in goes) < 1e-11:
            break
    step = mul(up, inverse(mix(mix(mix(up, full), moves, -1), mul(up, goes), -1)))
    steps, after = {homes + 1: step}, full
    for j in range(homes, 0, -1):
        down = diagonal([min(j, k) / mean_s for k in ks])
        back = mix(moves, mul(steps[j + 1], after))
        steps[j], after = mul(up, inverse(mix(mix(up, down), back, -1))), down
    first = [list(r) for r in zip(*mix(mix(moves, up, -1), mul(steps[1], after)), strict=True)]
    first[-1] = [1.0] * (homes + 1)
    level = [r[-1] for r in inverse(first)]
    total = line = late = 0.0
    done = [k * GIVE_UP_S / mean_s for k in ks]  # answers finished meanwhile
    term, chance = [math.exp(-d) for d in done], [0.0] * (homes + 1)
    last = homes + int(homes * GIVE_UP_S / mean_s * 3 + 60)
    for j in range(last + 1):
        for k in ks:  # j - k are in line before a new request
            if j >= k:
                chance[k] += term[k]
                term[k] *= done[k] / (j - k + 1)
        total += sum(level)
        line += sum(x * max(j - k, 0) for k, x in enumerate(level))
        late += math.sumprod(level, chance)
        level = mul([level], steps[min(j + 1, homes + 1)])[0]
    rest = inverse(mix(unit, step, -1))  # all higher levels at once
    far = mul([level], rest)[0]
    total, late = total + sum(far), late + sum(far)
    line += sum(x * (last + 1 - k) for k, x in enumerate(far))
    line += sum(mul(mul([far], step), rest)[0])
    return late / total, line / total / average


def patient_users(homes, on, hours, mean_s, one=OWN, own=OWN):
    def fine(n):
        late, wait = patient(homes, on, n, mean_s, one, own, hours)
        return late <= MISSED and wait <= LATER_S

    return bisect.bisect_left(range(1, 20 * homes), True, key=lambda n: not fine(n))


# --------------------------------------------------------------------------------------
# Answers that start again. A home that is on goes off at the mean rate 1/m (exact); the chance
# below takes exponential stretches.
# --------------------------------------------------------------------------------------


def again_whole(mean_s, hours):
    """Answers of random (exponential) length in one home."""
    x = mean_s / (3600 * hours)
    return x / (1 + x)


def again_split(answer_s, hours, homes=GROUP):
    return -math.expm1(-homes * answer_s / (3600 * hours))


def shift_whole(mean_s, hours):
    """Seconds added to the slowest 5 percent of the answers, first order in S/m."""
    return (2 * (math.exp(-1.5) - math.exp(-3)) - 3 * math.exp(-3)) / 0.05 * mean_s**2 / (
        3600 * hours
    )  # fmt: skip


def shift_split(answer_s, hours, homes=GROUP):
    """The same for the split model, if another home takes over at once (at most one restart)."""
    rate = homes / (3600 * hours)
    kept = math.exp(-rate * answer_s) + 0.05
    return -math.log(kept) / rate if kept < 1 else 0.0


def some_group(homes, on):
    """Share of the time in which at least four of ``homes`` are on, if any four may form a group."""
    return sum(binomial(homes, on)[GROUP:])


def least_homes(works):
    return next(c for c in range(1, 200) if works(c) >= 1 - MISSED)


# --------------------------------------------------------------------------------------


def data():
    out = {"basis": "calculated", "command": "uv run python docs/theory/homes_off.py --json FILE",
           "sources": SOURCES, "give_up_s": GIVE_UP_S, "most_missed": MISSED, "delay_ms": DELAY_MS,
           "speeds": []}  # fmt: skip
    cells = [(c, a, m) for c in HOMES for a in ON[:-1] for m in HOURS]
    pool = ProcessPoolExecutor(min(24, (os.cpu_count() or 2) // 2))
    for slow in SPEEDS:
        s, t = W.answer_s("mac", slow), W.split_s(DELAY_MS, slow)
        light = W.DAILY / W.PEAK_H * s / 3600
        peak = OWN * 24 / W.PEAK_H
        rows = []
        for c in HOMES:
            for a in ON:
                n = users(c, a, s)
                rows.append({"homes": c, "on": a, "users": n, "no_home_on": (1 - a) ** c,
                             **service(c, a, max(n, 1), s, OWN, OWN)})  # fmt: skip
        full = {c: users(c, 1.0, s) for c in HOMES}
        out["speeds"].append({
            "slow": slow, "answer_s": s, "split_s": t,
            "whole": rows,
            "again": [{"hours": m, "whole": again_whole(s, m), "split": again_split(t, m),
                       "whole_p95_added_s": shift_whole(s, m),
                       "split_p95_added_s": shift_split(t, m)} for m in HOURS],
            "patient": [{"homes": c, "on": a, "hours": m, "users": n}
                        for (c, a, m), n in zip(cells, pool.map(
                            patient_users, *zip(*cells, strict=True), [s] * len(cells)),
                            strict=True)],
            "split": [{"on": a, "works": a**GROUP, "some_group_of_10": some_group(10, a),
                       "some_group_of_40": some_group(40, a)} for a in ON],
            "evening": [{"pattern": k, "on_then": e, "on_else": o, "homes": c,
                         "users": users(c, e, s, light, peak),
                         "users_homes_spread": users(c, e, s, light, OWN)}
                        for k, (e, o) in EVENINGS.items() for c in HOMES],
            "limits": {
                "least_homes": [{"on": a, "whole": least_homes(lambda c, a=a: 1 - (1 - a) ** c),
                                 "split_any_four": least_homes(lambda c, a=a: some_group(c, a))}
                                for a in ON],
                "least_on": [{"homes": c, "one_user": least_on(c, 1, s),
                              "half_of_always_on": least_on(c, full[c] / 2, s)} for c in HOMES],
                "least_on_split": (1 - MISSED) ** (1 / GROUP)},
        })  # fmt: skip
    pool.shutdown()
    return out


def show(d):
    for x in d["speeds"]:
        print(f"\n== devices {x['slow']} times slower: answer {x['answer_s']:.2f} s in one home,"
              f" {x['split_s']:.1f} s split over four homes {d['delay_ms']} ms apart")  # fmt: skip
        print(
            "1. outside users who ask like a household; left without a home; mean wait; slowest 5%"
        )
        for r in x["whole"]:
            if r["wait_s"] is not None:
                print(f"  {r['homes']:2d} homes on {r['on']:4.0%}: {r['users']:4d}; {r['missed']:.1%};"
                      f" {r['wait_s']:.1f} s; {r['p95_s']:.0f} s; no home on {r['no_home_on']:.2%}")  # fmt: skip
        print("1b. the same if nobody leaves: homes on for 1 / 4 / 12 h at a time")
        for c in HOMES:
            print(f"  {c:2d} homes: " + "; ".join(
                f"on {a:.0%} " + " / ".join(str(r["users"]) for r in x["patient"]
                                            if r["homes"] == c and r["on"] == a)
                for a in ON[:-1]))  # fmt: skip
        print("2. answers that start again, whole / split; seconds added to the slowest 5%")
        for r in x["again"]:
            print(f"  on for {r['hours']:2d} h: {r['whole']:.3%} / {r['split']:.2%};"
                  f" {r['whole_p95_added_s']:.2f} / {r['split_p95_added_s']:.0f} s")  # fmt: skip
        for r in x["split"]:
            print(f"  on {r['on']:4.0%}: the four homes work {r['works']:.1%}; any four of 10 homes"
                  f" {r['some_group_of_10']:.1%}, of 40 {r['some_group_of_40']:.1%}")  # fmt: skip
        print(
            "3. outside users with 30 requests a day, all within 6 hours: homes ask then too / spread"
        )
        for r in x["evening"]:
            print(f"  {r['pattern']} ({r['on_then']:.0%}, else {r['on_else']:.0%}), {r['homes']:2d}"
                  f" homes: {r['users']} / {r['users_homes_spread']}")  # fmt: skip
        m = x["limits"]
        print("4. homes needed to find one in 95%: " + ", ".join(
            f"on {r['on']:.0%} {r['whole']} (split, any four: {r['split_any_four']})"
            for r in m["least_homes"]))  # fmt: skip
        print("  least time on for one user / half the users of always on: " + ", ".join(
            f"{r['homes']} homes {r['one_user']:.0%} / {r['half_of_always_on']:.0%}"
            for r in m["least_on"]) + f"; a fixed group of four {m['least_on_split']:.1%}")  # fmt: skip


# --------------------------------------------------------------------------------------
# Independent check: requests and homes one by one, no formula above
# --------------------------------------------------------------------------------------


def simulate(homes, on, n, mean_s, one, own, hours, total_h, seed, leave=True, weibull=False):
    """(requests, left or waited longer than GIVE_UP_S, waits, start again, seconds of the slowest
    5 percent), outside users only, except starts again, which count every served request."""
    rng, end = random.Random(seed), total_h * 3600
    m_on, m_off = hours * 3600, hours * 3600 * (1 - on) / on
    shape = 0.393  # published fit of the stretches
    scale = m_on / math.gamma(1 + 1 / shape)

    def stretch(is_on):
        if is_on:
            return rng.weibullvariate(scale, shape) if weibull else rng.expovariate(1 / m_on)
        return rng.expovariate(1 / m_off)

    up = [rng.random() < on for _ in range(homes)]
    serving, turn = [None] * homes, [0] * homes
    events = [(stretch(up[i]), 1, i, 0) for i in range(homes)] if on < 1 else []
    heapq.heapify(events)
    free, line = [i for i in range(homes) if up[i]], deque()
    asked = missed = served = again = 0
    waited, times = 0.0, []

    def rate():
        return (one * n + own * sum(up)) / mean_s

    def begin(now):
        nonlocal missed, waited
        while free and line:
            r = line.popleft()  # [arrival, length, outside, started before]
            if not r[3]:
                late = now - r[0] > GIVE_UP_S
                missed += late and r[2]
                if late and leave:
                    continue
                r[3] = 1
                waited += (now - r[0]) * r[2]
            i = free.pop()
            serving[i] = r
            heapq.heappush(events, (now + r[1], 0, i, turn[i]))

    lam = rate()
    arrival = rng.expovariate(lam)
    while True:
        if events and events[0][0] < arrival:
            now, kind, i, t = heapq.heappop(events)
            if now > end:
                break
            if kind:
                up[i] = not up[i]
                heapq.heappush(events, (now + stretch(up[i]), 1, i, 0))
                if up[i]:
                    free.append(i)
                else:
                    turn[i] += 1
                    if serving[i]:
                        again += 1
                        line.appendleft(serving[i])
                        serving[i] = None
                    else:
                        free.remove(i)
                lam = rate()
                arrival = now + rng.expovariate(lam)
            elif t == turn[i]:
                served += 1
                if serving[i][2]:
                    times.append(now - serving[i][0])
                serving[i] = None
                turn[i] += 1
                free.append(i)
            else:
                continue
        else:
            now = arrival
            if now > end:
                break
            arrival = now + rng.expovariate(lam)
            outside = rng.random() * lam * mean_s < one * n
            asked += outside
            line.append([now, rng.expovariate(1 / mean_s), outside, 0])
        begin(now)
    times.sort()
    return missed / asked, waited / len(times), again / served, times[int(0.95 * len(times))]


def simulate_split(on, answer_s, hours, total_h, seed):
    """(share of time all four are on, answers interrupted, slowest 5 percent when another home
    takes over at once) for answers that follow one another."""
    rng = random.Random(seed)
    changes = []
    for _ in range(GROUP):
        t, state = 0.0, rng.random() < on
        while t < total_h:
            d = rng.expovariate(1 / (hours if state else hours * (1 - on) / on))
            changes += [(t, 1), (min(t + d, total_h), -1)] if state else []
            t, state = t + d, not state
    changes.sort()
    works = begun = lost = up = 0
    for (t, step), (after, _) in pairwise([*changes, (total_h, 0)]):
        up += step
        if up == GROUP and after > t:
            works += after - t
            whole = int((after - t) * 3600 / answer_s)
            begun, lost = begun + whole + 1, lost + 1
    times = []
    for _ in range(100_000):
        spent = 0.0
        while (x := rng.expovariate(GROUP / (3600 * hours))) < answer_s:
            spent += x
        times.append(spent + answer_s)
    return works / total_h, lost / begun, sorted(times)[95_000]


def check():
    s, late = W.answer_s("mac"), W.answer_s("mac", H.SLOW)
    light = W.DAILY / W.PEAK_H * s / 3600
    cases = [  # homes, on, answer, one user, own, hours on, simulated hours for each seed
        (10, 1.0, s, OWN, OWN, 1, 300), (3, 0.8, s, OWN, OWN, 1, 1500),
        (10, 0.5, s, OWN, OWN, 1, 1500), (10, 0.8, s, OWN, OWN, 1, 800),
        (10, 0.95, s, OWN, OWN, 1, 800), (30, 0.8, s, OWN, OWN, 1, 300),
        (10, 0.8, s, OWN, OWN, 4, 1000), (10, 0.8, late, OWN, OWN, 1, 1000),
        (10, 0.35, s, light, 4 * OWN, 1, 1500), (10, 0.8, s, light, 4 * OWN, 1, 800),
    ]  # fmt: skip
    seeds = range(1, 7)
    with ProcessPoolExecutor(min(24, (os.cpu_count() or 2) // 2)) as pool:

        def run(c, a, n, x, one, own, m, total, **more):
            return [pool.submit(simulate, c, a, n, x, one, own, m, total, q, **more) for q in seeds]

        jobs = [(z, n, run(*z[:2], n, *z[2:])) for z in cases for n in [users(*z[:5])]]
        n = users(10, 0.8, s)
        uneven = run(10, 0.8, n, s, OWN, OWN, 1, 800, weibull=True)
        stay = [
            (z, n, run(*z[:2], n, s, OWN, OWN, *z[2:], leave=False))
            for z in ((10, 0.8, 1, 1200), (10, 0.8, 4, 2000), (3, 0.95, 4, 5000),
                      (30, 0.8, 1, 400), (10, 0.95, 4, 2000), (10, 0.5, 1, 2000))
            for n in [patient_users(*z[:3], s)]
        ]  # fmt: skip
        split = [(a, m, pool.submit(simulate_split, a, W.split_s(DELAY_MS), m, 200_000 * m, 1))
                 for a in (0.5, 0.8, 0.95) for m in HOURS]  # fmt: skip

        def mean(found):
            got = list(zip(*(f.result() for f in found), strict=True))
            error = [math.sqrt(sum((v - sum(g) / len(g)) ** 2 for v in g) / len(g) / (len(g) - 1))
                     for g in got]  # fmt: skip
            return [sum(g) / len(g) for g in got], error

        print("calculated > simulated: left; mean wait s; start again; slowest 5% s")
        bad = []
        for (c, a, x, one, own, m, _), n, found in jobs:
            got, error = mean(found)
            f = service(c, a, n, x, one, own, m if a < 1 else None)
            again = again_whole(x, m) if a < 1 else 0.0
            print(f" {c} homes on {a:.0%} for {m} h, {n} users: {f['missed']:.2%} > {got[0]:.2%}"
                  f" (±{error[0]:.2%}); {f['wait_s']:.2f} > {got[1]:.2f}; {again:.3%} >"
                  f" {got[2]:.3%}; {f['p95_s']:.1f} > {got[3]:.1f}")  # fmt: skip
            if (
                abs(got[0] - f["missed"]) > 0.005 + 3 * error[0]
                or abs(got[3] / f["p95_s"] - 1) > 0.05
            ):
                bad.append((c, a, m))
        got, error = mean(uneven)
        print(f" 10 homes on 80%, {users(10, 0.8, s)} users, stretches as uneven as published: {got[0]:.2%}"
              f" (±{error[0]:.2%}); {got[1]:.2f}; {got[2]:.3%}; {got[3]:.1f}")  # fmt: skip
        print("nobody leaves: longer than 22 s; mean wait s")
        for (c, a, m, _), n, found in stay:
            got, error = mean(found)
            late, wait = patient(c, a, n, s, OWN, OWN, m)
            print(f" {c} homes on {a:.0%} for {m} h, {n} users: {late:.2%} > {got[0]:.2%}"
                  f" (±{error[0]:.2%}); {wait:.2f} > {got[1]:.2f} (±{error[1]:.2f})")  # fmt: skip
            if abs(got[0] - late) > 0.005 + 3 * error[0]:
                bad.append(("stay", c, a, m))
        t = W.split_s(DELAY_MS)
        for a, m, found in split:
            works, lost, slowest = found.result()
            print(f" split over four homes on {a:.0%} for {m} h: works {a**GROUP:.2%} > {works:.2%};"
                  f" interrupted {again_split(t, m):.2%} > {lost:.2%};"
                  f" slowest 5% {t + shift_split(t, m):.0f} > {slowest:.0f} s")  # fmt: skip
            if abs(works - a**GROUP) > 0.01 or abs(lost / again_split(t, m) - 1) > 0.05:
                bad.append(("split", a, m))
    assert not bad, bad
    print("checks passed")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    elif "--json" in sys.argv:
        text = json.dumps(data(), indent=1) + "\n"
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(text)
    else:
        show(data())
