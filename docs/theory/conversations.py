"""Conversations whose text is kept in the home that answered them (question R7). A small
simulation of my own of the busiest hour, like all_problems.py. The cases of decision 1885; the predictions
are in conversations_predictions.txt.

    uv run python docs/theory/conversations.py --check 96      # against all_problems.py
    uv run python docs/theory/conversations.py --lock 96 same  # also any, texts, more
    uv run python docs/theory/conversations.py --costs 32      # from which load cheaper
    uv run python docs/theory/conversations.py --published 96  # published levels corrected
    uv run python docs/theory/conversations.py --starts 1 six  # begins by hour, also chat

conversations.json is made by conversations_sample.py from two public records.
"""

from __future__ import annotations

import heapq
import json
import math
import os
import random
import sys
import time
from bisect import bisect_right
from collections import OrderedDict, deque
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import accumulate
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import all_problems as A  # noqa: E402

TALKS = json.loads((Path(__file__).parent / "conversations.json").read_text())
KV_BYTES = 2 * 94 * 4 * 128 * 2  # Qwen3-235B: layers, key/value heads, size, 16 bits
WEIGHTS = 33.68  # GiB on each of four Mac mini, with embedding and output in full
ROOM = {gib: int((gib - WEIGHTS) * 2**30 * 4 / KV_BYTES) for gib in (56, 48)}  # tokens in a home
WINDOW = 4  # exchanges that the service of the chat record sends again
OWN = A.OWN_PER_DAY
USUAL = {
    "talks": "chat",  # chat, six (6 turns on average), long (Mooncake), single (of R7)
    "pause": 1.0,  # factor on every pause
    "window": None,  # send only this many exchanges again
    "longer": 1.0,  # factor on every question
    "next": "same",  # any, same, everywhere
    "room": ROOM[56],
    "whole": True,  # an empty home takes a request that is longer than its room
    "alone": 0.0,  # token/s that an empty home must reach to take a request; 0: takes any
    "thinking": 0,  # tokens written before each answer that are not sent again (then answers: False)
    "answers": True,  # False: the last answer is read again, only the question's text is kept
}


# Kind of home -> factor on the extra writing time for each token, by requests at once.
BY_COUNT = {}


@cache
def reading(kind, slow):
    """For seconds and for computing seconds: (c, a, b, points) of c + a x + b x^2, from 500
    tokens on, exact at every length of home_times.json; straight lines below."""
    out = []
    for key in ("seconds", "busy_s"):
        rows = [r for r in A._ROWS if (r["home"], r["slow"]) == (kind, slow)]
        at = {r["tokens"]: r[key] for r in rows if (r["what"], r["batch"]) == ("prompt", 1)}
        s1, s2 = (at[4000] - at[2000]) / 2000, (at[8000] - at[4000]) / 4000
        b = (s2 - s1) / 6000
        a = s1 - 6000 * b
        one = next(r[key] for r in rows if (r["what"], r["batch"]) == ("step", 1))
        many = 16 if any(r["batch"] == 16 for r in rows) else 4  # one computer holds few
        step = {r["tokens"]: r[key] for r in rows if (r["what"], r["batch"]) == ("step", many)}
        more = (step[3000] - step[500]) / 2500 / many  # one step, for each token of all contexts
        points = [(1, one), (125, at[125]), (500, at[500])]
        out.append((at[4000] - 4000 * a - 16e6 * b, a, b, points, more))
    return out


def read_time(fit, kept, new):
    """Time to read ``new`` tokens after ``kept`` that need not be read again."""
    c, a, b, points, _ = fit
    alone = A.line(points, new) if new < 500 else max(points[-1][1], c + a * new + b * new * new)
    return max(alone, c + a * new + b * new * (kept + new))


@cache
def source(talks, longer, answer=1.0, pause=1.0):
    if talks == "single":
        return [[[None, round(p * 2 * longer), round(a * answer)]] for p, a in A.LENGTHS]
    some = TALKS["chat" if talks == "six" else talks]
    if talks == "six":  # without single questions and a third of the pairs
        some = [c for i, c in enumerate(some) if len(c) > 2 or (len(c) == 2 and i % 3)]
    return [
        [[w and w * pause, max(1, round(u * longer)), max(1, round(a * answer))] for w, u, a in c]
        for c in some
    ]


def simulate(level, load, seed, hours=2):
    c = A.USUAL | {k: v for k, v in level.items() if k not in USUAL}
    t = USUAL | {k: v for k, v in level.items() if k in USUAL}
    n, on, rule, space = c["homes"], c["on"], t["next"], t["room"]
    rng = random.Random(f"{seed}")
    end = A.WARM_S + hours * 3600
    kinds = [c["kinds"][i % len(c["kinds"])] for i in range(n)]
    steps_of = [A.times(*k, 1.0) for k in kinds]
    fits = [reading(*k) for k in kinds]
    more_of = [BY_COUNT.get(k[0], [1.0] * (A.MOST + 1)) for k in kinds]
    talks = source(t["talks"], t["longer"], c["answer"], t["pause"])
    mean_turns = sum(map(len, talks)) / len(talks)
    up = [rng.random() < on for _ in range(n)]
    ready, period = up[:], [0] * n
    active, waiting, read_end = [[] for _ in range(n)], [deque() for _ in range(n)], [None] * n
    steps, at, version, reads = [0.0] * n, [0.0] * n, [0] * n, [0] * n
    context, held = [0] * n, [0] * n  # tokens of the active, and reserved for all taken
    recent, slow = [0.0] * n, [1 / c["speed"]] * n
    closed, used = [False] * n, [False] * n
    kept = [OrderedDict() for _ in range(n)]  # conversation -> tokens, oldest use first
    stored = [0] * n
    out = dict.fromkeys(("asked", "good", "fast", "left", "again", "passed", "tokens", "prompt",
                         "read", "next", "stayed", "off", "full", "dropped", "slow_first"), 0)  # fmt: skip
    out |= {"busy_j": 0.0, "on_s": 0.0, "used_s": 0.0, "burst_s": 0.0, "stored": 0.0, "looks": 0}
    seen_at = A.WARM_S
    events, number = [], 0
    usual = n * load * A.PEAK / 3600 / mean_turns  # new conversations a second
    burst, bursting = c["burst"], False
    low = 1 / (burst[0] * burst[1] + 1 - burst[0]) if burst else 1.0

    def push(when, kind, what=None, mark=0):
        nonlocal number
        number += 1
        heapq.heappush(events, (when, number, kind, what, mark))

    def step_s(i, key=0):
        b = len(active[i])
        table = steps_of[i][0 if key == 0 else 1][b]
        return table + more_of[i][b] * fits[i][key][4] * (context[i] - 1250 * b)

    def busy(i, now, joules):
        if A.WARM_S <= now <= end:
            hot, idle, _ = A.WATT[kinds[i][0]]
            out["busy_j"] += joules * (hot - idle)

    def advance(i, now):
        gone = now - at[i]
        fade = math.exp(-gone / A.MEMORY_S)
        recent[i] = recent[i] * fade + (read_end[i] is not None) * (1 - fade)
        if read_end[i] is None and active[i]:
            done = gone / (step_s(i) * slow[i])
            steps[i] += done
            busy(i, now, done * step_s(i, 1))
        at[i] = now

    def plan(i, now):
        version[i] += 1
        if read_end[i] is None and active[i]:
            left = max(0.0, active[i][0][0] - steps[i])
            push(now + left * step_s(i) * slow[i], "done", i, version[i])

    def read(i, now):
        reads[i] += 1
        read_end[i] = None
        if waiting[i]:
            r = waiting[i][0]
            read_end[i] = now + read_time(fits[i][0], r["kept"], r["new"]) * slow[i]
            push(read_end[i], "read", i, reads[i])

    def room(i, now, r):
        if not ready[i] or closed[i]:
            return False
        many = len(active[i]) + len(waiting[i])
        if not t["whole"] and r["prompt"] + r["answer"] > space:
            return False
        if many == 0:  # an empty home takes any length, or a long text would never be read
            return 1 / (steps_of[i][0][1] * slow[i]) >= t["alone"]
        if many >= A.MOST or held[i] + r["prompt"] + r["answer"] > space:
            return False
        fade = math.exp(-(now - at[i]) / A.MEMORY_S)
        share = recent[i] * fade + (read_end[i] is not None) * (1 - fade)
        one = steps_of[i][0][many + 1] + more_of[i][many + 1] * fits[i][0][4] * (
            context[i] + sum(x["prompt"] for x in waiting[i]) + r["prompt"] - 1250 * (many + 1)
        )
        return (1 - share) / (one * slow[i]) >= c["rule"]

    def drop(i, tokens):
        """Forgets the conversations not used for longest until all fits."""
        while kept[i] and held[i] + stored[i] + tokens > space:
            stored[i] -= kept[i].popitem(last=False)[1]
            out["dropped"] += 1

    def give(r, i, now):
        advance(i, now)
        talk = r["talk"]
        have = r["earlier"] if rule == "everywhere" else kept[i].pop(talk["id"], 0)
        if rule == "same" and have:
            stored[i] -= have
            have = min(have, r["earlier"])
        r |= {"home": i, "kept": have, "new": r["prompt"] - have}
        held[i] += r["prompt"] + r["answer"]
        drop(i, 0)
        waiting[i].append(r)
        busy(i, now, read_time(fits[i][1], r["kept"], r["new"]))
        if A.WARM_S <= r["from"] < end:
            out["prompt"] += r["prompt"]
            out["read"] += r["new"]
            out["stayed"] += talk["turn"] > 0 and have > 0
        if read_end[i] is None:
            read(i, now)
        plan(i, now)

    def finish(r, now, done):
        i, talk = r["home"], r["talk"]
        if done:
            held[i] -= r["prompt"] + r["answer"]
            if (
                rule == "same"
                and t["talks"] != "single"
                and (t["window"] is None or talk["turn"] < t["window"])
            ):
                size = r["prompt"] + (r["answer"] if t["answers"] else 0)
                drop(i, size)
                if held[i] + size <= space:
                    kept[i][talk["id"]] = size
                    stored[i] += size
                talk["home"] = i
        talk["turn"] += 1
        if talk["turn"] < len(talk["rows"]):
            when = now + talk["rows"][talk["turn"]][0]
            if when < end:
                push(when, "turn", talk)
        if not A.WARM_S <= r["from"] < end:
            return
        out["asked"] += 1
        if not done:
            out["left"] += 1
            return
        first = r["first"] - r["from"] + (i != r["own"]) * (c["trip_s"] + c["pass_s"])
        speed = (r["answer"] - 1) / (now - r["first"]) if r["answer"] > 1 else math.inf
        out["good"] += first <= A.FIRST_S and speed >= A.RATE
        out["fast"] += first <= A.FIRST_S and speed >= A.FAST
        out["slow_first"] += first > A.FIRST_S
        out["tokens"] += r["answer"]
        out["again"] += r["again"] > 0

    def ask(talk, now):
        turn = talk["turn"]
        _, new, answer = talk["rows"][turn]
        before = [u + a for _, u, a in talk["rows"][:turn]]
        size = t["window"]
        earlier = sum(before if size is None else before[-size:])
        r = {"from": now, "talk": talk, "own": talk["own"], "first": None, "again": 0, "asks": 0}
        r |= {"home": None, "prompt": earlier + new, "answer": answer + t["thinking"]}
        # A window that has dropped the first exchange starts with other text: nothing is reused.
        r["earlier"] = earlier if size is None or turn <= size else 0
        if turn and A.WARM_S <= now < end:
            out["next"] += 1
        seek(r, now)

    def seek(r, now):
        i, own = r["talk"]["home"], r["own"]
        if rule == "same" and i is not None and r["earlier"]:
            if up[i] and r["talk"]["id"] in kept[i]:
                if room(i, now, r):
                    give(r, i, now)
                    return
                if not r["asks"] and not r["again"] and A.WARM_S <= r["from"] < end:
                    out["full"] += 1
            elif not up[i] and not r["asks"] and not r["again"] and A.WARM_S <= r["from"] < end:
                out["off"] += 1
        if own is not None and room(own, now, r):
            give(r, own, now)
            return
        among = [i for i in range(n) if i != own]
        push(now + c["trip_s"], "answer", r, rng.sample(among, min(c["ask"], len(among))))

    def stop(i, now):
        advance(i, now)
        lost = [r for _, _, r in active[i]] + list(waiting[i])
        active[i], read_end[i], context[i], held[i], stored[i] = [], None, 0, 0, 0
        waiting[i].clear()
        kept[i].clear()
        version[i] += 1
        reads[i] += 1
        period[i] += 1
        up[i] = ready[i] = False
        for r in sorted(lost, key=lambda r: r["from"]):
            r["again"] += 1
            push(now + c["notice_s"], "seek", r)

    def new_talk(rows, turn=0, home=None):
        nonlocal number
        number += 1
        own = rng.randrange(n) if rng.random() < OWN / (24 * load) else None
        return {"id": number, "rows": rows, "turn": turn, "home": home, "own": own}

    # Conversations that began earlier: a pause of w seconds is met with a chance that goes with w.
    pauses = [(rows, k, rows[k][0] + 40) for rows in talks for k in range(1, len(rows))]
    if pauses:
        sums = list(accumulate(w for _, _, w in pauses))
        for _ in range(_poisson(rng, usual * sums[-1] / len(talks))):
            rows, turn, long = pauses[bisect_right(sums, rng.random() * sums[-1])]
            gone = rng.random() * long
            homes = [i for i in range(n) if up[i]]
            stays = homes and rng.random() < math.exp(-gone / 3600 / c["on_hours"])
            home = rng.choice(homes) if stays else None
            talk = new_talk(rows, turn, home)
            push(long - gone, "turn", talk)
            if home is not None and rule == "same":
                kept[home][talk["id"]] = (gone, sum(u + a for _, u, a in rows[:turn]))
        for i in range(n):
            some = sorted(kept[i].items(), key=lambda x: -x[1][0])
            kept[i] = OrderedDict((k, size) for k, (_, size) in some)
            stored[i] = sum(kept[i].values())
            drop(i, 0)
    out["dropped"] = 0

    wanted = up[:]
    for i in range(n):
        if on < 1:
            mean = c["on_hours"] * 3600 * (1 if up[i] else (1 - on) / on)
            push(rng.expovariate(1 / mean), "switch", i)
        if c["owner"] and c["owner"][0]:
            share, long, factor, no_new = c["owner"]
            used[i] = rng.random() < share
            if used[i]:
                slow[i], closed[i] = 1 / c["speed"] / factor, rng.random() < no_new
            mean = long * 3600 * (1 if used[i] else (1 - share) / share)
            push(rng.expovariate(1 / mean), "owner", i)
    rate = usual
    if burst:
        bursting = rng.random() < burst[0]
        rate = usual * low * (burst[1] if bursting else 1)
        mean = burst[2] * 60 * (1 if bursting else (1 - burst[0]) / burst[0])
        push(rng.expovariate(1 / mean), "burst")
    fastest = usual * low * burst[1] if burst else usual
    push(rng.expovariate(fastest), "new")
    for k in range(1, int(hours * 12) + 1):
        push(A.WARM_S + 300 * k - 1, "look")
    while events:
        now, _, kind, what, mark = heapq.heappop(events)
        if now > A.WARM_S:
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
            if rng.random() * fastest <= rate:
                ask(new_talk(talks[rng.randrange(len(talks))]), now)
        elif kind == "turn":
            ask(what, now)
        elif kind == "seek":
            seek(what, now)
        elif kind == "look":
            out["looks"] += sum(up)
            out["stored"] += sum(stored)
        elif kind == "answer":
            r, own = what, what["own"]
            some = [i for i in mark if room(i, now, r)]
            if own is not None and room(own, now, r):
                give(r, own, now)
            elif some:
                least = min(len(active[i]) + len(waiting[i]) for i in some)
                give(r, rng.choice([i for i in some if len(active[i]) + len(waiting[i]) == least]),
                     now)  # fmt: skip
            else:
                r["asks"] += 1
                if (r["asks"] >= A.TRIES and not r["again"]) or now > end + 7200:
                    finish(r, now, False)
                else:
                    push(now + A.AGAIN_S, "seek", r)
        elif kind == "read" and mark == reads[what]:
            i = what
            advance(i, now)
            r = waiting[i].popleft()
            r["first"] = r["first"] or now
            number += 1
            heapq.heappush(active[i], (steps[i] + r["answer"] - 1, number, r))
            context[i] += r["prompt"] + r["answer"] // 2
            read(i, now)
            plan(i, now)
        elif kind == "done" and mark == version[what]:
            i = what
            advance(i, now)
            steps[i] = max(steps[i], active[i][0][0])
            while active[i] and active[i][0][0] <= steps[i] + 1e-9:
                r = heapq.heappop(active[i])[2]
                context[i] -= r["prompt"] + r["answer"] // 2
                finish(r, now, True)
            plan(i, now)
        elif kind == "switch":
            i = what
            if now > end:
                continue
            wanted[i] = not wanted[i]
            mean = c["on_hours"] * 3600 * (1 if wanted[i] else (1 - on) / on)
            push(now + rng.expovariate(1 / mean), "switch", i)
            if wanted[i]:
                up[i], at[i], recent[i] = True, now, 0.0
                period[i] += 1
                push(now + A.LOAD_S[kinds[i][0]], "ready", i, period[i])
            elif up[i]:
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
    return out


def _poisson(rng, mean):
    count, sum_ = 0, rng.expovariate(1)
    while sum_ < mean:
        count, sum_ = count + 1, sum_ + rng.expovariate(1)
    return count


def usual_level(level=1, **other):
    """The usual level of all_problems.py, version A, without its factor on the prompts."""
    return A.together(level, ("longer prompts",)) | other


def _one(job):
    return simulate(*job)


def run(jobs, seeds=48, hours=2):
    todo = [(case, load, seed, hours) for case, load in jobs.values() for seed in range(seeds)]
    order = sorted(range(len(todo)), key=lambda j: -todo[j][1])
    while os.getloadavg()[0] > A.MOST_LOAD:
        time.sleep(10)
    with ProcessPoolExecutor(A.WORKERS) as pool:
        done = dict(zip(order, pool.map(_one, [todo[j] for j in order], chunksize=2), strict=True))
    out = {}
    for i, (key, (case, load)) in enumerate(jobs.items()):
        parts = [done[i * seeds + s] for s in range(seeds)]
        none = not sum(p["tokens"] for p in parts)  # every home declined every request
        parts[0]["tokens"] += none
        x = A.summary({k: v for k, v in case.items() if k not in USUAL}, parts, hours)
        x["usd"] = math.inf if none else x["usd"]
        # All requests of all runs together, corrected as in the summary only for the interval.
        total = {k: sum(p[k] for p in parts) for k in parts[0]}
        x |= {k: total[k] / total["asked"] for k in ("good", "fast", "left")}
        x |= {"asks": total["asked"] / seeds / hours / 10 / A.PEAK / load,
              "prompt": total["prompt"] / total["asked"], "read": total["read"] / total["asked"],
              "next": total["next"] / total["asked"],
              "stored": total["stored"] / max(1, total["looks"]),
              "slow_first": total["slow_first"] / total["asked"]}  # fmt: skip
        x |= {k: total[k] / max(1, total["next"]) for k in ("stayed", "off", "full")}
        out[key] = x
    return out


# --------------------------------------------------------------------------------------
# The cases of the decision 1885
# --------------------------------------------------------------------------------------

MAIN = {"longer": 2.3, "answer": 1.35}  # longer chats: 3,300 tokens read, 360 written
SIX = {"talks": "six", "longer": 1.8, "answer": 1.35, "pause": 0.38}  # 6 turns, 47 s
ON_OTHER_HOURS = (0.8, 0.74, 0.74)


def level(i, **other):
    """None, usual, fewer on in busy hours. The texts come from the record alone, so the levels
    lose their own factors on prompts and answers."""
    if i == 0:
        return {"rule": 6.0, "on": 0.8} | other
    return A.together(i, ("longer prompts", "longer answers")) | other


def cases_of(part):
    """Each case with the loads near which its limits at 5 and 16 token/s are looked for."""
    names = ("none", "usual", "fewer on")
    if part == "any":  # 95% is reached hardly or not: shares at fixed loads
        out = {f"{names[i]}, any": level(i, next="any", **MAIN) for i in range(3)}
        out["six turns, usual, any"] = level(1, next="any", **SIX)
        return {k: (c, None) for k, c in out.items()}
    if part == "same":
        near = ((190, 115), (110, 37), (78, 26))
        return {f"{names[i]}, same": (level(i, next="same", **MAIN), near[i]) for i in range(3)}
    if part == "texts":
        return {
            "six turns, usual, same": (level(1, next="same", **SIX), (110, 40)),
            "chat record, usual, any": (level(1, next="any"), (65, 27)),
            "chat record, usual, same": (level(1, next="same"), (195, 65)),
            "four exchanges, usual, any": (level(1, next="any", window=WINDOW, **MAIN), (100, 40)),
        }
    return {
        "kept in every home, usual": (level(1, next="everywhere", **MAIN), (240, 60)),
        "room for 1000000, usual, same": (level(1, next="same", room=10**6, **MAIN), (120, 40)),
        "room for 319481, usual, same": (level(1, next="same", room=ROOM[48], **MAIN), (110, 40)),
        "room for 150000, usual, same": (level(1, next="same", room=150_000, **MAIN), (90, 33)),
        "room for 40000, usual, same": (level(1, next="same", room=40_000, **MAIN), (45, 25)),
    }


def lock(seeds, part):
    """Both limits of each case, between loads 12% apart, or the shares at fixed loads."""
    cases = cases_of(part)
    if len(sys.argv) > 4:  # only the cases with this in their name
        cases = {k: c for k, c in cases.items() if sys.argv[4] in k}
    if part == "any":
        loads = {k: (3, 6, 12, 20, 30, 45) for k in cases}
    else:
        first = {(k, round(x * f, 1)): (c, round(x * f, 1))
                 for k, (c, near) in cases.items() for x in near
                 for f in (0.5, 0.65, 0.8, 1.0, 1.25, 1.5)}  # fmt: skip
        done, loads = run(first, max(24, seeds // 4)), {}
        for k in cases:
            at = {x: done[kk, x] for kk, x in sorted(first, key=lambda t: t[1]) if kk == k}
            found = [A.upper(at, key).split()[-1] for key in ("good", "fast")]
            loads[k] = sorted(
                {round(float(x) * f, 1) for x in found for f in (0.78, 0.88, 1, 1.13, 1.3)}
            )
    done = run({(k, x): (cases[k][0], x) for k in cases for x in loads[k]}, seeds)
    for k in cases:
        at, text = {x: done[k, x] for x in loads[k]}, []
        for key, name in (("good", 5), ("fast", 16)):
            ends = [A.upper({x: {key: min(1, v[key] + e * v[key + "_pm"])}
                             for x, v in at.items()}, key) for e in (-1, 1)]  # fmt: skip
            text.append(f"at {name} token/s to {A.upper(at, key)} [{ends[0]}, {ends[1]}]")
        print(f"{k}: " + ", ".join(text))
        for x, v in at.items():
            print(f"    {x:g}: good {100 * v['good']:.1f} ±{100 * v['good_pm']:.1f}, at 16 "
                  f"{100 * v['fast']:.1f}, late {100 * v['slow_first']:.1f}, read {v['read']:.0f} "
                  f"of {v['prompt']:.0f}, later turns: stayed {100 * v['stayed']:.0f}%, home off "
                  f"{100 * v['off']:.0f}%, full {100 * v['full']:.1f}%", flush=True)  # fmt: skip


def costs(seeds):
    """From which load each case costs less than the API: no discount, then 0.2 of the price of
    input for all repeated text."""
    for part in ("any", "same", "texts"):
        for i, (name, (case, _)) in enumerate(cases_of(part).items()):
            texts = source(
                case.get("talks", "chat"), case.get("longer", 1.0), case.get("answer", 1.0)
            )
            rows = [x for c in texts for x in _sent(c, case.get("window"))]
            sent, again, wrote = (sum(x) for x in zip(*rows, strict=True))
            done = run({x: (case, x) for x in (2, 8, 20, 50, 120)}, seeds)
            points = [(x * A.PEAK, v["usd"]) for x, v in done.items()]
            other = ON_OTHER_HOURS[i if part != "texts" and i < 3 else 1]
            watts = 24 * (18 * other + 6 * case["on"]) / 24 + 1  # and a tenth of the helper
            idle = watts / 1000 * A.USD_PER_KWH / (wrote / len(rows)) * 1e6
            out = []
            for tier in A.API:
                for tokens in (sent, sent - 0.8 * again):
                    api = A.API[tier][1] + A.API[tier][0] * tokens / wrote
                    load = next(x / 4 for x in range(4, 4000)
                                if idle / (x / 4) + A.added_usd(x / 4, points) < api)  # fmt: skip
                    out.append(f"{api:.2f} USD/M from {load:.0f}")
            print(f"{name}: flex {out[0]}, with the discount {out[1]}; standard {out[2]}, {out[3]}",
                  flush=True)  # fmt: skip


def _corrected(kind, slow, factor):
    """A.times with the reading times of the engine also above 8,000 tokens."""
    out = [list(x) for x in _TIMES(kind, slow, factor)]
    for where, fit in zip((2, 3), reading(kind, slow), strict=True):
        for j, (p, _) in enumerate(A.LENGTHS):
            n = round(p * factor)
            if n > 8000:
                out[where][j] = fit[0] + fit[1] * n + fit[2] * n * n
    return tuple(out)


_TIMES = A.times


def published(seeds):
    """The published levels with the straight line above 8,000 tokens and with the engine's
    times, by the simulation of all_problems.py and the same seeds."""
    small = {"on": 0.73, "fails": 0.1}
    cases = {  # case, share on over the day, added load, published limits at 5 and 16 token/s
        "none": ({"rule": 6.0}, 0.8, 1.0, (346, 160)),
        "mild": (A.together(0), 0.89, 1.0, (412, 213)),
        "usual": (A.together(1), 0.74, 1.0, (99, 40)),
        "usual and small problems": (A.together(1) | small, 0.73, 1.01, (86, 31)),
    }
    loads = {k: tuple(round(x * f) for x in c[3] for f in (0.8, 0.9, 1.0, 1.1, 1.2))
             for k, c in cases.items()}  # fmt: skip
    days = (2, 10, 30, 60, 120)
    for name, times in (("straight line", _TIMES), ("engine", cache(_corrected))):
        A.times = times
        done = A.run({(k, x): (c[0], x * c[2]) for k, c in cases.items() for x in loads[k]}, seeds)
        cost = A.run({(k, x): (c[0], x) for k, c in cases.items() for x in days}, 24, 2, 1.0)
        for k, (case, on, more, _) in cases.items():
            at = {x: done[k, x] for x in sorted(loads[k])}
            points, found = [(x, cost[k, x]["usd"]) for x in days], []
            for tier in A.API:
                x = 1.0
                while (
                    A.added_usd(x * more, points) + A.idle_usd(case, on, x, 10.0)
                    > A.api_usd(case, tier)
                    and x < 400
                ):
                    x *= 1.003
                found.append(f"{x:.1f}")
            print(f"{k}, {name}: 5 token/s to {A.upper(at)}, 16 to {A.upper(at, 'fast')}, "
                  f"cheaper from {found[0]} (flex), {found[1]} (standard)", flush=True)  # fmt: skip


def starts(talks="chat", steps=5000):
    """Share of the conversations that begin in each hour, so that the questions, with their
    pauses, follow the recorded curve of requests (Richardson-Lucy)."""
    curve, after, count = [x / 24 for x in A.CURVE], [0.0] * 24, 0
    pause = SIX["pause"] if talks == "six" else 1.0
    for rows in source(talks, 1.0, 1.0, pause):
        gone = 0.0
        for wait, _, _ in rows:
            gone += 0 if wait is None else wait + 30
            hour, part = divmod(gone % 86400 / 3600, 1)
            after[int(hour)] += 1 - part
            after[(int(hour) + 1) % 24] += part
            count += 1
    after = [x / count for x in after]
    s = curve[:]
    for _ in range(steps):
        now = [sum(after[k] * s[(h - k) % 24] for k in range(24)) for h in range(24)]
        s = [s[h] * sum(after[k] * curve[(h + k) % 24] / now[(h + k) % 24] for k in range(24))
             for h in range(24)]  # fmt: skip
        s = [x / sum(s) for x in s]
    now = [sum(after[k] * s[(h - k) % 24] for k in range(24)) for h in range(24)]
    print("starts", [round(x, 5) for x in s])
    print("requests", [round(x, 5) for x in now], "wanted", [round(x, 5) for x in curve])


def check(seeds):
    """Single questions twice as long, with the straight line above 8,000 tokens as in the study:
    the same shares as all_problems.py."""
    global read_time
    exact, loads = read_time, (80, 100, 120)

    def straight(fit, kept, new):
        if new <= 8000:
            return exact(fit, kept, new)
        ends = [exact(fit, 0, n) for n in (4000, 8000)]
        return ends[1] + (ends[1] - ends[0]) / 4000 * (new - 8000)

    theirs = A.run({x: (A.together(1), x) for x in loads}, seeds)
    read_time = straight
    ours = run({x: (usual_level(talks="single", next="any"), x) for x in loads}, seeds)
    read_time = exact
    for x in loads:
        print(
            f"{x}: all_problems.py {100 * theirs[x]['good']:.1f}, here {100 * ours[x]['good']:.1f}"
        )


def _sent(rows, window):
    """(tokens sent, of them the same as before, tokens written) for each turn."""
    before = []
    for _, u, a in rows:
        some = before if window is None else before[-window:]
        same = sum(some) if len(some) == len(before) else 0
        yield sum(some) + u, same, a
        before.append(u + a)


def clumps(minutes=5):
    """Variance over mean of the number of questions in ``minutes``, without any bursts."""
    rng, length = random.Random(1), 400 * 3600
    talks, counts = source("chat", 1.0), [0] * int(length / 60 / minutes)
    now = -40 * 3600.0
    while now < length:
        now += rng.expovariate(1 / 60)
        when = now
        for wait, _, _ in rng.choice(talks):
            when += (wait or -30) + 30
            if 0 <= when < length:
                counts[int(when / 60 / minutes)] += 1
    mean = sum(counts) / len(counts)
    print(f"{sum((x - mean) ** 2 for x in counts) / len(counts) / mean:.2f} at {mean:.0f}")


if __name__ == "__main__":
    many = int(sys.argv[2]) if len(sys.argv) > 2 else 48
    {
        "--check": check,
        "--lock": lambda n: lock(n, sys.argv[3]),
        "--costs": costs,
        "--published": published,
        "--starts": lambda _: starts(*sys.argv[3:]),
        "--clumps": lambda _: clumps(),
    }[sys.argv[1]](many)
