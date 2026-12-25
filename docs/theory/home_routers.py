"""Homes behind routers that cannot all connect to each other (question R7); predictions.md, 19.12.
A calculation and a small simulation of my own, not the simulator of the study.

    uv run python docs/theory/home_routers.py           # the predictions, 6 minutes or more
    uv run python docs/theory/home_routers.py --bytes   # only what a helper has to pass on
    uv run python docs/theory/home_routers.py --helpers # all data through a helper, added later
    uv run python docs/theory/home_routers.py --owners  # own home first, and people without a home
    uv run python docs/theory/home_routers.py --mixed   # both kinds of people in one run
    uv run python docs/theory/home_routers.py --check   # limits that are known
"""

from __future__ import annotations

import heapq
import json
import math
import os
import random
import sys
import time
from bisect import bisect_left
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_ROWS = [
    r
    for r in json.loads((ROOT / "experiments" / "home_times.json").read_text())["rows"]
    if r["home"] == "mac_tb5" and not r["slow"]
]
_TRACES = json.loads((ROOT / "experiments" / "request_traces.json").read_text())
LENGTHS = _TRACES["sample_of_prompt_and_answer_tokens"]
PEAK = 24 * max(_TRACES["share_of_day_by_hour"])  # busiest hour / mean hour
ON, HOURS_ON, MOST = 0.8, 4.0, 24
ASK, TRIES, AGAIN_S, TRIP_S, LOAD_S = 3, 2, 2.0, 0.06, 11.8
FIRST_S, RATE = 30.0, 5.0
WORKERS, MOST_LOAD = 8, 50  # this computer is shared


def line(points, x):
    xs = [p[0] for p in points]
    i = min(max(bisect_left(xs, x), 1), len(xs) - 1)
    (x0, y0), (x1, y1) = points[i - 1], points[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


_STEP = sorted(
    (r["batch"], r["seconds"]) for r in _ROWS if (r["what"], r["tokens"]) == ("step", 1250)
)
_PROMPT = [(0, 0.0)] + sorted(
    (r["tokens"], r["seconds"]) for r in _ROWS if (r["what"], r["batch"]) == ("prompt", 1)
)
STEP = [0.0] + [line(_STEP, n) for n in range(1, MOST + 1)]
PROMPT = [line(_PROMPT, p) for p, _ in LENGTHS]


# --------------------------------------------------------------------------------------
# Who can connect. Three kinds of home, and the same three kinds of users:
#   o  open: reachable from outside       n  ordinary: same outside port for every destination
#   h  hard: a new port for each destination, or not to be reached for another reason
# Direct: every pair with an open one, and two ordinary ones. PROVEN to follow from this rule only.
# --------------------------------------------------------------------------------------


def direct(a, b):
    return "o" in (a, b) or (a, b) == ("n", "n")


def pairs(o, h):
    """Share of pairs that connect directly, for shares ``o`` and ``h`` of open and hard homes."""
    return 1 - h * h - 2 * h * (1 - o - h)


def quiet_miss(kinds, users, helpers=False, asks=ASK, tries=TRIES, on=ON):
    """Share of requests that find nobody when all homes have room: the part that no smaller load
    takes away. Exact for homes that are on independently of each other; both rounds see the same
    homes on, as they are 2 s apart."""
    out, n = 0.0, len(kinds)
    for user, share in users.items():
        if not share:
            continue
        reach = [k for k in kinds if direct(user, k)]
        m = len(reach)
        for j in range(m + 1):  # of these, on
            w = math.comb(m, j) * on**j * (1 - on) ** (m - j)
            out += share * w * (math.comb(n - j, asks) / math.comb(n, asks)) ** tries
    if helpers:  # as before while no open home is on; with one, every home can be reached
        opens, others = kinds.count("o"), n - kinds.count("o")
        with_one = none = 0.0
        for i, j in product(range(opens + 1), range(others + 1)):
            w = math.comb(opens, i) * math.comb(others, j) * on ** (i + j)
            w *= (1 - on) ** (n - i - j)
            if i:
                with_one += w * (math.comb(n - i - j, asks) / math.comb(n, asks)) ** tries
            else:
                for user, share in users.items():
                    can = j if user == "o" else (0 if user == "h" else None)
                    if can is None:
                        hard = kinds.count("h")
                        for x in range(max(0, j - hard), min(j, others - hard) + 1):
                            v = math.comb(others - hard, x) * math.comb(hard, j - x)
                            v /= math.comb(others, j)
                            miss = (math.comb(n - x, asks) / math.comb(n, asks)) ** tries
                            none += share * w * v * miss
                    else:
                        miss = (math.comb(n - can, asks) / math.comb(n, asks)) ** tries
                        none += share * w * miss
        return with_one + none
    return out


def quiet_miss_pairs(p, n=10, asks=ASK, tries=TRIES, on=ON):
    """The same if every pair connects with chance ``p``, whatever the others do."""
    q = on * p
    return sum(
        math.comb(n, j)
        * q**j
        * (1 - q) ** (n - j)
        * (math.comb(n - j, asks) / math.comb(n, asks)) ** tries
        for j in range(n + 1)
    )


def ceiling(o, h, on=ON):
    """Requests per hour and home, mean of the day, that no way of asking can exceed without
    helpers (PROVEN for many homes, from averages): hard users can only go to open homes, users
    that are not open only to homes that are not hard for them. Work of a request: its prompt and
    its share of the steps of a full home."""
    prompt = sum(PROMPT) / len(PROMPT)
    steps = sum(a - 1 for _, a in LENGTHS) / len(LENGTHS)
    full = 3600 * MOST / (MOST * prompt + steps * STEP[MOST]) * on / PEAK
    out = [full]
    if h:
        out.append(full * o / h)
    return min(out), full


# --------------------------------------------------------------------------------------
# My own simulation, request by request, at the rate of the busiest hour all the time
# --------------------------------------------------------------------------------------


def simulate(case, seed, hours):
    """``case``: kinds of the homes ("onnnnnnnhh"), requests per hour and home (mean of a day),
    ``way``: "direct", "helper" or "pairs" (each pair of a request and a home with chance p),
    ``knows``: asks only homes that it can reach. ``who``: "owner" (each request belongs to one of
    the homes, which answers it if it is on and has room; else 3 of the others are asked) or
    "visitor" (no home); neither can be reached from outside, so every home but the own one needs
    a helper that is on. Returns counts."""
    kinds, load, way = case["kinds"], case["load"], case["way"]
    knows, p, always = case.get("knows", False), case.get("p", 1.0), case.get("always", False)
    who = case.get("who")
    n = len(kinds)
    rng = random.Random(f"{seed}")
    share = [kinds.count(k) / n for k in "onh"]
    reach = {k: [direct(k, x) for x in kinds] for k in "onh"}
    opens = [i for i in range(n) if kinds[i] == "o"]
    up = [rng.random() < ON for _ in range(n)]
    ready = up[:]
    period = [0] * n
    active, prompts, reading = [[] for _ in range(n)], [deque() for _ in range(n)], [None] * n
    steps, at, version = [0.0] * n, [0.0] * n, [0] * n
    events, number = [], 0
    end, warm = (hours + 0.5) * 3600, 1800.0
    rate = n * load * PEAK / 3600
    out = {k: [0, 0, 0] for k in "onh"}  # asked, found nobody, answered well enough
    relayed = 0
    seen = [0, 0.0, 0.0]  # new requests, with an open home on, share of homes on

    def push(time, kind, what, mark=0):
        nonlocal number
        number += 1
        heapq.heappush(events, (time, number, kind, what, mark))

    def advance(i, now):
        if reading[i] is None and active[i]:
            steps[i] += (now - at[i]) / STEP[len(active[i])]
        at[i] = now

    def plan(i, now):
        version[i] += 1
        if reading[i] is not None:
            push(reading[i][5], "read", i, version[i])
        elif active[i]:
            push(
                now + max(0.0, active[i][0][0] - steps[i]) * STEP[len(active[i])],
                "done",
                i,
                version[i],
            )

    def read(i, now):
        reading[i] = prompts[i].popleft() if prompts[i] else None
        if reading[i] is not None:
            reading[i][5] = now + PROMPT[reading[i][1]]

    def can(r, i):
        if r[6] is not None:
            return r[6][i]
        if way == "helper" and (always or any(up[j] for j in opens)):
            return True
        return i == r[9] if who else reach[r[2]][i]

    def room(i):
        return ready[i] and len(active[i]) + len(prompts[i]) + (reading[i] is not None) < MOST

    def seek(r, now):
        nonlocal relayed
        those = [i for i in range(n) if can(r, i)] if knows else range(n)
        if who and r[9] is not None:
            those = [r[9]] if room(r[9]) else [i for i in those if i != r[9]]
        some = rng.sample(those, min(ASK, len(those)))
        some = [i for i in some if can(r, i) and room(i)]
        if some:
            i = min(some, key=lambda i: (len(active[i]) + len(prompts[i]), rng.random()))
            if who:  # nothing passes a helper if one of the two homes is open
                away = i != r[9] and kinds[i] != "o" and (r[9] is None or kinds[r[9]] != "o")
            else:
                away = r[6] is None and not reach[r[2]][i]
            relayed += r[0] >= warm and away
            advance(i, now)
            prompts[i].append(r)
            if reading[i] is None:
                read(i, now)
                plan(i, now)
        else:
            r[3] += 1
            if (r[3] >= TRIES and not r[7]) or now - r[8] > 600:
                if r[0] >= warm:
                    out[r[2]][1] += not r[7]
            else:
                push(now + AGAIN_S, "seek", r)

    for i in range(n):
        push(rng.expovariate(1 / (HOURS_ON * 3600 * (1 if up[i] else (1 - ON) / ON))), "switch", i)
    push(rng.expovariate(rate), "new", None)
    while events:
        now, _, kind, what, mark = heapq.heappop(events)
        if kind == "new":
            if now > end:
                continue
            push(now + rng.expovariate(rate), "new", None)
            user = rng.choices("onh", share)[0]
            some = [rng.random() < p for _ in range(n)] if way == "pairs" else None
            # arrival, index of lengths, kind, rounds, first token, end of prompt, homes, restarts,
            # since, own home
            own = rng.randrange(n) if who == "owner" else None
            user = ("h" if own is None else kinds[own]) if who else user
            if who == "mix":  # each home asks 30 times a day, the rest are people without a home
                own = rng.randrange(n) if rng.random() < 30 / (24 * load) else None
                user = "h" if own is None else "n"
            r = [now, rng.randrange(len(LENGTHS)), user, 0, None, 0.0, some, 0, now, own]
            if now >= warm:
                out[user][0] += 1
                seen[0] += 1
                seen[1] += any(up[i] for i in opens)
                seen[2] += sum(up) / n
            seek(r, now + TRIP_S)
        elif kind == "seek":
            seek(what, now)
        elif kind == "read" and mark == version[what]:
            i, r = what, reading[what]
            advance(i, now)
            at[i] = now
            r[4] = r[4] or now
            number += 1
            heapq.heappush(active[i], (steps[i] + LENGTHS[r[1]][1] - 1, number, r))
            read(i, now)
            plan(i, now)
        elif kind == "done" and mark == version[what]:
            i = what
            advance(i, now)
            while active[i] and active[i][0][0] <= steps[i] + 1e-6:
                r = heapq.heappop(active[i])[2]
                fine = r[4] + TRIP_S - r[0] <= FIRST_S
                fine &= LENGTHS[r[1]][1] - 1 >= RATE * (now - r[4]) - 1e-9
                if r[0] >= warm:
                    out[r[2]][2] += fine
            plan(i, now)
        elif kind == "switch":
            i = what
            if now > end:
                continue
            advance(i, now)
            up[i] = not up[i]
            period[i] += 1
            mean = HOURS_ON * 3600 * (1 if up[i] else (1 - ON) / ON)
            push(now + rng.expovariate(1 / mean), "switch", i)
            if up[i]:
                push(now + LOAD_S, "ready", i, period[i])
                continue
            ready[i] = False
            version[i] += 1
            back = [r for _, _, r in active[i]] + list(prompts[i])
            back += [reading[i]] if reading[i] is not None else []
            active[i], reading[i] = [], None
            prompts[i].clear()
            for r in sorted(back, key=lambda r: r[0]):
                r[7], r[8] = r[7] + 1, now
                seek(r, now)
        elif kind == "ready" and mark == period[what]:
            ready[what], at[what] = True, now
    return out, relayed, (seen[1] / seen[0], seen[2] / seen[0])


def solve(xs, ys):
    """Least squares of ys on two columns, both with mean taken off; a column that never varies is
    left out."""
    aa, bb, ab = (sum(x[i] * x[j] for x in xs) for i, j in ((0, 0), (1, 1), (0, 1)))
    ay, by = (sum(x[i] * y for x, y in zip(xs, ys, strict=True)) for i in (0, 1))
    if aa < 1e-12 or aa * bb - ab * ab < 1e-9 * aa * bb:
        return 0.0, by / bb if bb else 0.0
    d = aa * bb - ab * ab
    return (bb * ay - ab * by) / d, (aa * by - ab * ay) / d


def summary(parts, opens, only="onh"):
    """(share good, 95% half width over runs, share that found nobody, share good per kind,
    share relayed) of several runs. The share good is corrected for how much of the time homes
    happened to be on, as the expected shares are known (control variates)."""
    asked = [sum(v[0] for v in map(out.get, only)) for out, _, _ in parts]
    good = [sum(v[2] for v in map(out.get, only)) for out, _, _ in parts]
    left = sum(v[1] for out, _, _ in parts for v in map(out.get, only))
    each = [g / a for g, a in zip(good, asked, strict=True)]
    known = (1 - (1 - ON) ** opens, ON)
    n = len(parts)
    middle = [sum(p[2][i] for p in parts) / n for i in (0, 1)]
    plain = sum(each) / n
    slopes = solve(
        [[p[2][i] - middle[i] for i in (0, 1)] for p in parts], [y - plain for y in each]
    )
    fixed = [
        y - sum(b * (p[2][i] - known[i]) for i, b in enumerate(slopes))
        for y, p in zip(each, parts, strict=True)
    ]
    mean = sum(fixed) / n
    spread = math.sqrt(sum((y - mean) ** 2 for y in fixed) / max(1, n - 3) / n)
    kinds = {}
    for k in "onh":
        a = sum(out[k][0] for out, _, _ in parts)
        kinds[k] = sum(out[k][2] for out, _, _ in parts) / a if a else None
    return mean, 1.96 * spread, left / sum(asked), kinds, sum(r for _, r, _ in parts) / sum(asked)


def _one(job):
    return simulate(*job)


def run(cases, seeds=16, hours=16, only="onh"):
    """{key: summary} of ``cases`` {key: case}; the same seeds for every case."""
    jobs = [(case, seed, hours) for case in cases.values() for seed in range(seeds)]
    while os.getloadavg()[0] > MOST_LOAD:
        time.sleep(10)
    with ProcessPoolExecutor(WORKERS) as pool:
        done = list(pool.map(_one, jobs, chunksize=2))
    return {
        k: summary(done[i * seeds : (i + 1) * seeds], case["kinds"].count("o"), only)
        for i, (k, case) in enumerate(cases.items())
    }


# --------------------------------------------------------------------------------------
# What a helper passes on (my estimate, not a measurement)
# --------------------------------------------------------------------------------------


def packet_bytes():
    """Bytes on the line for one piece of an answer, and for its confirmation, through a tunnel."""
    piece = {
        "id": "chatcmpl-" + "0" * 32, "object": "chat.completion.chunk", "created": 1790000000,
        "model": "qwen3-235b", "choices": [{"index": 0, "delta": {"content": " token"},
                                            "logprobs": None, "finish_reason": None}],
    }  # fmt: skip
    text = len(b"data: " + json.dumps(piece, separators=(",", ":")).encode() + b"\n\n")
    inner = text + 6 + 22 + 32 + 40  # HTTP chunk, TLS record, TCP with time stamps, IPv6
    outer = 32 + 15 + 8 + 40  # WireGuard message and at most this padding, UDP, IPv6
    return text, inner + outer, 72 + outer


def bytes_of_request(prompt=1000, answer=None, questions=ASK):
    """(towards the answering home, back to the user) in bytes; every piece in a packet of its own
    and every packet confirmed, which is the dearest case."""
    answer = answer or sum(a for _, a in LENGTHS) / len(LENGTHS)
    _, down, ack = packet_bytes()
    body = 5 * prompt + 500  # 5 bytes a token, assumed for English, and the rest of the request
    packets = math.ceil(body / 1200)
    setup = 4000  # a new encrypted connection each way, assumed
    there = body + packets * 200 + answer * ack + setup + questions * 1500
    back = answer * down + packets * ack + setup + questions * 1500
    return there, back


def show_bytes():
    text, down, ack = packet_bytes()
    print(f"one piece: {text} bytes of text, {down} on the line, its confirmation {ack}")
    mean = sum(a for _, a in LENGTHS) / len(LENGTHS)
    for name, answer in (("mean answer", mean), ("2000 tokens", 2000)):
        there, back = bytes_of_request(answer=answer)
        print(f"{name} ({answer:.0f} tokens): {there / 1e3:.0f} kB there, {back / 1e3:.0f} kB back")
    total = sum(bytes_of_request())
    print(
        "A helper receives and sends each byte once. If ALL requests of one home pass through it:"
    )
    for load in (180, 310):
        mean_rate = load * total * 8 / 3600 / 1e6
        print(
            f"  {load} requests/h: mean {mean_rate:.2f} Mbit/s up and down, busiest hour "
            f"{PEAK * mean_rate:.2f}, {load * 24 * 30 * total / 1e9:.0f} GB a month each way"
        )
    top = MOST / STEP[MOST] * (down + ack) * 8 / 1e6
    print(f"  a home with {MOST} requests, all writing: {top:.2f} Mbit/s")
    print("Homes that one helper can serve completely with half of its upload rate:")
    for up in (5, 10, 20, 37.6, 57.5):
        print(f"  {up:5.1f} Mbit/s up: {up / 2 / top:5.1f} at the worst moment, "
              f"{up / 2 / (PEAK * 310 * total * 8 / 3600 / 1e6):5.1f} in the busiest hour at 310/h")  # fmt: skip


# --------------------------------------------------------------------------------------


def group(o, h, n=10):
    return "o" * o + "n" * (n - o - h) + "h" * h


def shares(kinds):
    return {k: kinds.count(k) / len(kinds) for k in "onh"}


def limit(points, need=0.95):
    """Load at which the share falls below ``need``, on a straight line between two loads."""
    last = None
    for load, good in sorted(points.items()):
        if good < need:
            if last is None:
                return f"below {load}"
            return f"{last[0] + (load - last[0]) * (last[1] - need) / (last[1] - good):.0f}"
        last = (load, good)
    return f"above {last[0]}"


LOADS = (30, 180, 240, 310, 380)


def main():
    show_bytes()
    print("\nLight load: share that finds nobody although homes have room (formula)")
    print("open hard  pairs  direct  helpers | same share of pairs, but by pure chance")
    for o, h in ((1, 0), (1, 1), (1, 2), (1, 3), (1, 5), (2, 2), (3, 2), (4, 2), (3, 5), (0, 2)):
        kinds = group(o, h)
        p = pairs(o / 10, h / 10)
        print(f"{o:4d} {h:4d} {p:6.2f} {quiet_miss(kinds, shares(kinds)):7.1%} "
              f"{quiet_miss(kinds, shares(kinds), True):7.1%}  | {quiet_miss_pairs(p):7.1%}")  # fmt: skip
    print(
        "\nMany homes: most requests per hour and home without helpers, whatever the way of asking"
    )
    for o, h in product((0.05, 0.1, 0.2, 0.3), (0.1, 0.2, 0.3)):
        print(f"  open {o:.0%}, hard {h:.0%}: {ceiling(o, h)[0]:.0f} of {ceiling(o, h)[1]:.0f}")

    cases = {}
    for load in LOADS:
        cases["all connect", load] = {"kinds": group(1, 0), "load": load, "way": "direct"}
        for p in (0.8, 0.7, 0.6, 0.5):
            cases[f"by chance, p={p}", load] = {
                "kinds": group(1, 0),
                "load": load,
                "way": "pairs",
                "p": p,
            }
        for o, h in ((1, 1), (1, 2), (1, 3), (2, 2), (3, 2), (3, 5)):
            kinds = group(o, h)
            for way, knows in (("direct", False), ("direct", True), ("helper", False)):
                key = f"{o} open {h} hard, {way}{', knows' if knows else ''}"
                cases[key, load] = {"kinds": kinds, "load": load, "way": way, "knows": knows}
        cases["1 open 2 hard, helper always on", load] = {
            "kinds": group(1, 2), "load": load, "way": "helper", "always": True}  # fmt: skip
    found = run(cases)
    print(
        "\nTen homes, busiest hour: share answered well enough at that many requests per hour and"
    )
    print("home (mean of the day); my simulation. Last: load at which it falls below 95%")
    print(f"{'':36s}" + "".join(f"{load:>8d}" for load in LOADS) + "   limit")
    for name in dict.fromkeys(k for k, _ in cases):
        row = {load: found[name, load][0] for load in LOADS}
        print(f"{name:36s}" + "".join(f"{v:8.1%}" for v in row.values()) + f"   {limit(row)}")
    print("95% half width over 16 runs of 16 hours, largest of the row, in points:")
    for name in dict.fromkeys(k for k, _ in cases):
        print(f"{name:36s} {100 * max(found[name, load][1] for load in LOADS):.1f}")
    print("\nAt 180 requests per hour and home, by kind of user, and share passed on by a helper")
    for (name, load), v in found.items():
        if load == 180 and "open" in name:
            each = "  ".join(f"{k} {x:6.1%}" for k, x in v[3].items() if x is not None)
            print(f"{name:36s} {each}   passed on {v[4]:.0%}")


# --------------------------------------------------------------------------------------
# No direct connection at all: two homes that are not open always need an open one that is on
# (Yggstack). Written after that program had been chosen.
# --------------------------------------------------------------------------------------

UPLOADS = (10, 20, 37.6, 57.5)


def tunnel_bytes():
    """(piece, confirmation) on the line of a helper. Assumed: 100 bytes for the header and the
    encryption of the network, then TLS and TCP over IPv6; every piece in a packet of its own."""
    text = packet_bytes()[0]
    around = 100 + 22 + 72
    return text + 6 + 72 + around, 72 + around


def helper_rate(homes, load, opens, busiest=True):
    """Mbit/s that all helpers together send. Every request is passed on to another home, the
    dearest case; it needs a helper if neither home is open."""
    piece, ack = tunnel_bytes()
    answer = sum(a for _, a in LENGTHS) / len(LENGTHS)
    each = answer * (piece + ack) + 5 * 1000 + 500 + 5 * 300 + 2 * 4000 + 2 * ASK * 1500
    share = (homes - opens) * (homes - opens - 1) / (homes * (homes - 1))
    return homes * load * share * each * 8 / 3600 / 1e6 * (PEAK if busiest else 1), share


def worst_moment(homes, opens):
    """Mbit/s if all homes are on, full, and write all the time."""
    share = (homes - opens) * (homes - opens - 1) / (homes * (homes - 1))
    return homes * share * MOST / STEP[MOST] * sum(tunnel_bytes()) * 8 / 1e6


def at_least(k, n, share):
    return sum(math.comb(n, j) * share**j * (1 - share) ** (n - j) for j in range(k, n + 1))


def one_connection(loss, trip_s, segment=1440):
    """Mbit/s of one TCP connection that loses packets at random (Mathis et al. 1997, APPROXIMATE:
    segment / trip x sqrt(3 / (2 loss)))."""
    return segment * 8 / trip_s * math.sqrt(1.5 / loss) / 1e6


def helpers():
    piece, ack = tunnel_bytes()
    print(f"one piece of an answer {piece} bytes on the line, its confirmation {ack} (assumed)")
    print(
        "\nSent by all helpers together, Mbit/s; one open home; every request goes to another home"
    )
    print("homes   180/h busiest   310/h busiest   worst moment")
    for n in (3, 10, 30, 100):
        slow, fast = helper_rate(n, 180, 1)[0], helper_rate(n, 310, 1)[0]
        print(f"{n:5d} {slow:15.1f} {fast:15.1f} {worst_moment(n, 1):14.1f}")
    print("\nHelpers that must be on at the same time if each gives half of its upload rate:")
    print("at 310/h in the busiest hour / at the worst moment")
    print("homes" + "".join(f"{u:>9.1f} up" for u in UPLOADS))
    for n in (3, 10, 30, 100):
        cells = [
            f"{math.ceil(helper_rate(n, 310, 1)[0] / (u / 2))} / "
            f"{math.ceil(worst_moment(n, 1) / (u / 2))}"
            for u in UPLOADS
        ]
        print(f"{n:5d}" + "".join(f"{c:>12s}" for c in cells))
    print("\nShare of the time without any helper on (homes independent), and its mean length")
    print("open homes" + "".join(f"{k:>9d}" for k in range(1, 7)))
    for on in (0.62, 0.8, 0.81):
        print(f"on {on:.0%}    " + "".join(f"{(1 - on) ** k:9.2%}" for k in range(1, 7)))
    off_min = 60 * HOURS_ON * (1 - ON) / ON
    print("minutes   " + "".join(f"{off_min / k:9.0f}" for k in range(1, 7)) + "   (on 80%)")
    print("\nChance that a group has at least 1 / at least 3 open homes")
    for share in (0.08, 0.2, 0.4):
        cells = "   ".join(
            f"{n}: {at_least(1, n, share):.0%} / {at_least(3, n, share):.0%}"
            for n in (3, 10, 30, 100)
        )
        print(f"open {share:.0%}   {cells}")
    cases = {
        (k, load): {"kinds": group(k, 10 - k), "load": load, "way": "helper"}
        for k in (1, 2, 3, 4)
        for load in (30, 180, 310)
    }
    found = run(cases)
    print("\nTen homes, all others need a helper: share found nobody at light load (formula), and")
    print("answered well enough in the busiest hour at 30, 180, 310 requests per hour (simulation)")
    for k in (1, 2, 3, 4):
        kinds = group(k, 10 - k)
        cells = "".join(f"{found[k, load][0]:8.1%}" for load in (30, 180, 310))
        print(f"{k} open  {quiet_miss(kinds, shares(kinds), True):6.1%} {cells}   "
              f"half width up to {100 * max(found[k, x][1] for x in (30, 180, 310)):.1f} points, "
              f"passed on {found[k, 180][4]:.0%}")  # fmt: skip
    print("\nAdded until the first token by the way over a helper, if each part takes as long as")
    print("the direct way: 4 one-way trips more (question, reply, request, first piece), and 2 for")
    print("every connection that has to be opened first")
    for way in (0.02, 0.06, 0.1):
        print(
            f"  {way * 1e3:.0f} ms one way: {4 * way:.2f} s, with two new connections {8 * way:.2f} s"
        )
    need = MOST / STEP[MOST] * piece * 8 / 1e6
    print("\nOne TCP connection between a home and its helper with 1% loss, against the "
          f"{need:.2f} Mbit/s that a full home writes")  # fmt: skip
    for way in (0.02, 0.06, 0.1):
        print(f"  {way * 1e3:.0f} ms one way: about {one_connection(0.01, 2 * way):.2f} Mbit/s")


# --------------------------------------------------------------------------------------
# People with a home of their own, which answers first, and people without
# --------------------------------------------------------------------------------------


def nobody(k, who, n=10, on=ON, always=False):
    """(share of requests that find nobody at light load, the same for an owner whose home is not
    open). Exact for homes that go on and off independently; both rounds see the same homes."""

    def none_of(opens, others, helper):
        out, m = 0.0, opens + others
        for i, j in product(range(opens + 1), range(others + 1)):
            w = math.comb(opens, i) * math.comb(others, j) * on ** (i + j) * (1 - on) ** (m - i - j)
            miss = (math.comb(m - i - j, ASK) / math.comb(m, ASK)) ** TRIES
            out += w * (miss if helper or i else 1.0)
        return out

    if who == "visitor":
        value = none_of(k, n - k, always)
        return value, value
    closed = (1 - on) * none_of(k, n - k - 1, always)
    opened = (1 - on) * none_of(k - 1, n - k, always) if k else 0.0
    return (k * opened + (n - k) * closed) / n, closed


def owners():
    kinds = ((1, False), (2, False), (3, False), (0, True))
    loads = (30, 180, 310)
    cases = {
        (who, k, load): {
            "kinds": group(k, 10 - k), "load": load, "way": "helper", "who": who, "always": always,
        }
        for who in ("owner", "visitor") for k, always in kinds for load in loads
    }  # fmt: skip
    found = run(cases)
    print("Ten homes, on 80% of the time, off independently of each other. Every home but the own")
    print(
        "one needs a helper that is on. Light load: share that finds nobody (formula). Then share"
    )
    print("answered well enough in the busiest hour at 30, 180, 310 requests per hour and home")
    for who, text in (("owner", "own home first"), ("visitor", "people without a home")):
        print(f"\n{text}")
        for k, always in kinds:
            name = "one more, always on" if always else f"{k} of the ten homes"
            value, closed = nobody(k, who, always=always)
            cells = "".join(f"{found[who, k, x][0]:8.1%}" for x in loads)
            wide = max(found[who, k, x][1] for x in loads)
            print(f"helper: {name:20s} {value:6.1%} {cells}   half width up to {100 * wide:.1f} "
                  f"points, through a helper {found[who, k, 180][4]:.0%}"
                  + (f"; owners of the other homes {closed:.1%}" if who == "owner" and k else ""))  # fmt: skip
    print("\nFormula for homes on 62%: helpers 1, 2, 3, always")
    for who in ("owner", "visitor"):
        print(
            f"{who:8s}" + "".join(f"{nobody(k, who, on=0.62, always=a)[0]:8.1%}" for k, a in kinds)
        )
    print("\nNo helper on: share of the time if helpers go off independently, and the most it can")
    print("be however they go off together (PROVEN: not above the time one of them is off)")
    for on in (0.62, 0.8):
        low = " ".join(f"{(1 - on) ** k:6.1%}" for k in (1, 2, 3))
        print(f"on {on:.0%}: 1, 2, 3 helpers {low}; bound {1 - on:.0%} for any number")
    day = _TRACES["share_of_day_by_hour"]
    night = sum(day[h % 24] for h in range(23, 31))
    print(
        f"\nAll helpers off from 23 to 7 every day: {night:.1%} of the day's requests are asked then"
    )
    print(f"  people without a home: all of these fail; owners: {(1 - ON) * night:.1%} if their own "
          f"home is off 20% of that time, {night:.1%} if it is off then too")  # fmt: skip
    for hours, order in ((4.8, sorted(day)), (4.8, sorted(day, reverse=True))):
        whole = int(hours)
        part = sum(order[:whole]) + (hours - whole) * order[whole]
        print(f"  off {hours} h a day (20%), in the hours with the "
              f"{'fewest' if order[0] < 0.01 else 'most'} requests: {part:.1%}")  # fmt: skip


def check():
    kinds = group(1, 2)
    assert abs(pairs(0.1, 0.2) - 0.68) < 1e-12
    plain = {"o": 1.0, "n": 0.0, "h": 0.0}
    nobody = quiet_miss("o" * 10, plain)
    assert abs(nobody - quiet_miss("o" * 10, plain, True)) < 1e-12
    light = {
        "direct": {"kinds": kinds, "load": 5, "way": "direct"},
        "helper": {"kinds": kinds, "load": 5, "way": "helper"},
        "chance": {"kinds": "o" * 10, "load": 5, "way": "pairs", "p": 0.5},
    }
    found = run(light, 48, 100)
    want = {
        "direct": quiet_miss(kinds, shares(kinds)),
        "helper": quiet_miss(kinds, shares(kinds), True),
    }
    for key, value in want.items():
        print(f"light load, {key}: formula {value:.2%}, simulation {found[key][2]:.2%}")
        assert abs(value - found[key][2]) < 0.012
    print(f"light load, by chance, p=0.5: formula {quiet_miss_pairs(0.5):.2%}, "
          f"simulation {found['chance'][2]:.2%}")  # fmt: skip


def mixed():
    """The mix of R7: each home asks 30 times a day itself, everything else comes from people
    without a home. Written after experimenter had asked how the owners' runs were defined."""
    kinds, loads = ((1, False), (2, False), (3, False), (0, True)), (30, 180, 310)
    cases = {
        (k, load): {"kinds": group(k, 10 - k), "load": load, "way": "helper", "who": "mix", "always": a}
        for k, a in kinds for load in loads
    }  # fmt: skip
    print(
        "One run with both, busiest hour: share answered well enough at 30, 180, 310 requests per"
    )
    print("hour and home, and the largest half width of the row in points")
    for only, text in (("n", "owners, own home first"), ("h", "people without a home")):
        found = run(cases, only=only)
        for k, always in kinds:
            cells = "".join(f"{found[k, x][0]:8.1%}" for x in loads)
            name = "one more, always on" if always else f"{k} of the ten homes"
            print(f"{text:24s} helper: {name:20s} {cells}   "
                  f"{100 * max(found[k, x][1] for x in loads):.1f}")  # fmt: skip


def check_owners():
    """Own home first, and people without a home, at light load; about 20 s."""
    cases = {
        (who, k): {"kinds": group(k, 10 - k), "load": 5, "way": "helper", "who": who, "always": not k}
        for who in ("owner", "visitor") for k in (0, 1, 2)
    }  # fmt: skip
    found = run(cases, 48, 100)
    for (who, k), v in found.items():
        value = nobody(k, who, always=not k)[0]
        print(f"light load, {who}, {k} open: formula {value:.2%}, simulation {v[2]:.2%}, "
              f"not good {1 - v[0]:.2%}")  # fmt: skip
        assert abs(value - v[2]) < 0.012


if __name__ == "__main__":
    {
        "--bytes": show_bytes,
        "--helpers": helpers,
        "": main,
        "--owners": owners,
        "--mixed": mixed,
        "--check": check,
        "--check-owners": check_owners,
    }[sys.argv[1] if sys.argv[1:] else ""]()
