"""Homes that each hold the whole model and pass whole requests to each other, several requests at
once in a home (question R7); predictions.md, 19.11. A calculation, not a simulator run.

    uv run python docs/theory/many_homes.py              # the predictions
    uv run python docs/theory/many_homes.py --day        # one day with a published curve, added later
    uv run python docs/theory/many_homes.py --corrected  # after the comparison with the pilot
    uv run python docs/theory/many_homes.py --check      # against a small simulation of my own
"""

from __future__ import annotations

import heapq
import json
import math
import os
import random
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import homes_off as O  # noqa: E402
import whole_requests as W  # noqa: E402

GIVE_UP_S, FAIL = 22.0, 0.05
GOOD, FAST = 5.0, 16.0  # token/s for one user
MOST = 24  # requests at once in a home
PASS_S = 0.0  # one round trip between homes: 0.06 s; the pilot leaves it out
TOKENS = 500  # mean answer
HOURS_ON = 4.0
ASKS = W.OWN / 12.73  # requests per second of one user, or of the people of one home that is on
LOADS = (100, 300, 500, 600, 700, 800)


TIMES = Path(__file__).resolve().parents[2] / "experiments" / "home_times.json"  # engine runs


@cache
def times(slow):
    """({requests: s for one token of each}, s for one prompt) of four Mac mini, Thunderbolt 5."""
    rows = [x for x in json.loads(TIMES.read_text())["rows"]
            if x["home"] == "mac_tb5" and x["slow"] == (slow > 1)]  # fmt: skip
    steps = {x["batch"]: x["seconds"] for x in rows if (x["what"], x["tokens"]) == ("step", 1250)}
    (prompt,) = [x["seconds"] for x in rows
                 if (x["what"], x["tokens"], x["batch"]) == ("prompt", W.PROMPT, 1)]  # fmt: skip
    return steps, prompt


@cache
def step_s(n, slow=1.0):
    """Between the measured numbers of requests on a straight line."""
    steps = times(slow)[0]
    low, high = max(b for b in steps if b <= n), min(b for b in steps if b >= n)
    if low == high:
        return steps[n]
    return steps[low] + (steps[high] - steps[low]) * (n - low) / (high - low)


def prompt_s(slow=1.0):
    return times(slow)[1]


# --------------------------------------------------------------------------------------
# One home
# --------------------------------------------------------------------------------------


def most_rate(n, slow=1.0):
    """Requests per second that a home finishes with ``n`` always there (each prompt read holds up
    the others): n / (n P + G t(n)). Exact for the mean, by Little's law."""
    return n / (n * prompt_s(slow) + (TOKENS - 0.5) * step_s(n, slow))


def full_speed(n, slow=1.0):
    """Mean token/s of a user in such a home."""
    return (1 - most_rate(n, slow) * prompt_s(slow)) / step_s(n, slow)


@cache
def too_slow(n, rate, speed, slow=1.0):
    """Share of answers slower than ``speed`` with ``n`` requests in the home and new prompts at
    ``rate``. Work w = (L-1) t(n), interrupted m times for P seconds: the chance of m is that of a
    delay busy period, rate w (rate (w + m P))^(m-1) e^(-rate (w + m P)) / m! (exact for Poisson
    prompts and fixed n; averaged over exponential answer lengths L)."""
    t, p, late = step_s(n, slow), prompt_s(slow), 0.0
    if t >= 1 / speed:
        return 1.0
    parts = 60
    for i in range(parts):  # equal shares of the answers, taken in their middle
        steps = max(0, math.ceil(-TOKENS * math.log(1 - (i + 0.5) / parts)) - 1)
        if not steps:
            continue
        w = steps * t
        room = int((steps / speed - w) / p + 1e-9)
        term = 0.0
        for m in range(room + 1):
            x = rate * (w + m * p)
            if x > 0:
                term += math.exp(
                    math.log(rate * w) + (m - 1) * math.log(x) - x - math.lgamma(m + 1)
                )
            else:
                term += float(m == 0)
        late += max(0.0, 1 - term) / parts
    return late


# --------------------------------------------------------------------------------------
# k homes on, requests go to the home with the fewest. APPROXIMATION: the homes always differ by
# at most one request, only their number counts, and the queue is settled for the k at hand.
# --------------------------------------------------------------------------------------


def settled(k, rate, most=MOST, slow=1.0):
    """With ``rate`` requests per second in all: what an arriving request meets."""
    if k == 0:
        return {"left": 1.0, "slow": 0.0, "slow16": 0.0, "wait": 0.0, "n": 0.0, "late": 0.0}
    p = prompt_s(slow)
    best = k * most_rate(most, slow)
    each = min(rate, best) / k
    pace = 1 - each * p

    def leaves(j):
        n, more = divmod(j, k)
        a = (k - more) * n / step_s(n, slow) if n else 0.0
        b = more * (n + 1) / step_s(n + 1, slow) if more else 0.0
        return (a + b) * pace / (TOKENS - 0.5 + pace * p / step_s(max(1, n), slow))

    chance, total = 1.0, [1.0]
    for j in range(1, k * most):
        chance *= rate / leaves(j)
        total.append(chance)
        if chance > 1e200:
            total = [x / chance for x in total]
            chance = 1.0
    # all places taken: as many leave as the homes finish, a request waits at most GIVE_UP_S
    full = total[-1] * rate  # rate of entering "full", per unit of the weights above
    decay = best - rate
    waits, moment = O.integral(decay, GIVE_UP_S) if abs(decay) > 1e-12 else (GIVE_UP_S, 242.0)
    line, gone = full * waits, full * math.exp(-decay * GIVE_UP_S) / best
    norm = sum(total) + line + gone
    chance0 = min(1.0, total[0] / norm)
    left = gone / norm
    served = 1 - left
    out = {"left": left, "wait": full * moment / norm / served + PASS_S + p}
    # in the home: other prompts first (M/D/1), and half a step if tokens are being made
    typical = max(1, round(sum(j * c for j, c in enumerate(total)) / sum(total) / k))
    out["wait"] += each * p * p / 2 / pace + pace / 2 * step_s(typical, slow) * (1 - chance0)
    for key, speed in (("slow", GOOD), ("slow16", FAST)):
        x = sum(c * too_slow(j // k + 1, round(each, 4), speed, slow) for j, c in enumerate(total))
        out[key] = (x + line * too_slow(most, round(each, 4), speed, slow)) / norm
    out["n"] = (sum(j * c for j, c in enumerate(total)) / k + (line + gone) * most) / norm
    out["late"] = 0.0
    return out


def failed(homes, on, users, most=MOST, slow=1.0, factor=1.0, own=1.0, outside=True):
    """Averages over the number of homes that are on; every value per request of the outside users
    (their number does not depend on the homes that are on), or of all."""
    sums, sent = {}, 0.0
    for k, w in enumerate(O.binomial(homes, on)):
        rate = factor * ASKS * (users + own * k)
        if w < 1e-9 or rate <= 0:
            continue
        # requests of a home that switches off are done twice in part: more load, first order
        x = settled(k, rate, most, slow)
        stay = x["n"] * k / rate if k else 0.0
        again = stay / (3600 * HOURS_ON) if on < 1 else 0.0
        if k and again:
            x = settled(k, rate * (1 + again / 2), most, slow)
        served = 1 - x["left"]
        x["again"] = again * served
        x["bad5"] = x["left"] + x["slow"]
        x["bad16"] = x["left"] + x["slow16"]
        share = w if outside else w * rate
        for key, v in x.items():
            sums[key] = sums.get(key, 0.0) + share * v * (served if key == "wait" else 1)
        sent += share
    out = {key: v / sent for key, v in sums.items()}
    out["wait"] /= 1 - out["left"]
    return out


def most_users(homes, on, key="bad5", most=MOST, slow=1.0, factor=1.0):
    def fine(n):
        return failed(homes, on, n, most, slow, factor)[key] <= FAIL

    if not fine(1):
        return 0
    low, high = 1, 2
    while fine(high):
        low, high = high, 2 * high
    while high - low > max(1, low // 200):
        mid = (low + high) // 2
        low, high = (mid, high) if fine(mid) else (low, mid)
    return low


# --------------------------------------------------------------------------------------
# Many homes: only averages count (fluid limit). A bound: fewer homes are never better.
# --------------------------------------------------------------------------------------


def together_off(homes_on, users, part, most=MOST, slow=1.0):
    """``part`` of the ``homes_on`` homes goes off at the same moment and stays off. Returns the
    requests cut off, those that find no place at once, seconds until the line is gone (None: it
    never goes) and the share of new requests that leaves while the homes stay off."""
    rate = ASKS * (users + homes_on)
    after = ASKS * (users + homes_on * (1 - part))
    n = settled(homes_on, rate, most, slow)["n"]
    kept = homes_on * (1 - part)
    cut, free = part * homes_on * n, kept * (most - n)
    can = kept * most_rate(most, slow)
    line = max(0.0, cut - free)
    lost = max(0.0, 1 - can / after) if after else 0.0
    clear = line / (can - after) if can > after else None
    return {"cut": cut, "line": line, "clear_s": clear if line else 0.0, "lost": lost,
            "wait_s": line / can if can else None}  # fmt: skip


def limit_off(homes_on, users, most=MOST, slow=1.0):
    """Largest part that may go off together without new requests leaving for good, and with FAIL."""

    def lost(q):
        return max(0.0, 1 - homes_on * (1 - q) * most_rate(most, slow) / ASKS
                   / (users + homes_on * (1 - q)))  # fmt: skip

    out = []
    for allowed in (0.0, FAIL):
        low, high = 0.0, 1.0
        for _ in range(40):
            mid = (low + high) / 2
            low, high = (mid, high) if lost(mid) <= allowed else (low, mid)
        out.append(low)
    return out


# --------------------------------------------------------------------------------------
# No center: ask d homes at random
# --------------------------------------------------------------------------------------


def miss(d, on, busy, homes=None):
    """Chance that none of ``d`` different homes is on and has a place. ``busy``: share of the homes
    that are on and full. Without ``homes`` every home answers independently (very many homes)."""
    free = on * (1 - busy)
    if homes is None:
        return (1 - free) ** d
    out = 0.0
    for k, w in enumerate(O.binomial(homes, free)):
        if homes - k >= d:
            out += w * math.comb(homes - k, d) / math.comb(homes, d)
    return out


def least_asked(on, busy, tries=1, homes=None):
    """Smallest d for which at most FAIL find nobody within ``tries`` rounds."""
    for d in range(1, homes + 1 if homes else 10_000):
        if miss(d, on, busy, homes) ** tries <= FAIL:
            return d
    return None


def random_calls(on, load, d):
    """One request at a time, very many homes, no waiting line: (share of the homes that are on
    that is busy, share of requests that find nobody). b = load (1 - miss) in a steady state."""
    low, high = 0.0, 1.0
    for _ in range(60):
        b = (low + high) / 2
        low, high = (b, high) if load * (1 - miss(d, on, b)) > b else (low, b)
    return low, miss(d, on, low)


@cache
def called(on, users, d, rounds=11, most=MOST, slow=1.0):
    """Several requests at once in each of very many homes (mean field), ``users`` for each home.
    A request asks d homes at random, takes the one with the fewest requests, and asks d new ones
    if none is on with a place, up to ``rounds`` times. share[i]: homes that are on with i
    requests; each home sees arrivals that depend on the shares, repeated until they agree."""
    rate = ASKS * (users / on + 1)  # for each home that is on
    g, p = TOKENS - 0.5, prompt_s(slow)
    share, found = [1.0] + [0.0] * most, 1.0
    for turn in range(3000):
        above = [sum(share[i:]) for i in range(most + 2)]
        none = 1 - on + on * above[most]
        found = 1 - none ** (d * rounds)
        calls = rate * found / (1 - none**d)  # with those that ask again
        pace = max(0.02, 1 - rate * found * p)
        weights = [1.0]
        for i in range(most):
            x, y = 1 - on + on * above[i], 1 - on + on * above[i + 1]
            to = calls * sum(x**j * y ** (d - 1 - j) for j in range(d))  # (x^d - y^d) / (x - y)
            back = (i + 1) * pace / (g * step_s(i + 1, slow) + pace * p)
            weights.append(weights[-1] * to / back)
        total = sum(weights)
        new = [w / total for w in weights]
        moved = sum(abs(x - y) for x, y in zip(new, share, strict=True))
        share = [x + 0.05 * (y - x) for x, y in zip(share, new, strict=True)]
        if moved < 1e-6 and turn:
            break
    above = [(1 - on + on * sum(share[i:])) ** d for i in range(most + 1)]
    out = {"left": 1 - found, "full": share[most], "share": share}
    for key, speed in (("slow", GOOD), ("slow16", FAST)):
        out[key] = found * sum(
            (above[i] - above[i + 1]) * too_slow(i + 1, round(rate * found, 3), speed, slow)
            for i in range(most) if above[i] - above[i + 1] > 1e-7
        ) / (above[0] - above[most])  # fmt: skip
    out["bad5"], out["bad16"] = out["left"] + out["slow"], out["left"] + out["slow16"]
    return out


def most_called(on, d, rounds=11, key="bad5", most=MOST):
    """Largest number of users for each home, one home among very many."""
    low, high = 0.0, 90.0
    for _ in range(12):
        mid = (low + high) / 2
        low, high = (mid, high) if called(on, mid, d, rounds, most)[key] <= FAIL else (low, mid)
    return low


def old_list(age_s, rate, places):
    """List of free places that is renewed every ``age_s`` seconds; requests take one at random and
    try the next if it is gone. Further tries of a request on average: low if places taken become
    free at once, high if none does until the list is renewed (None: the list is used up)."""
    x = rate * age_s / places
    if x == 0:
        return 0.0, 0.0
    return x / 2 / (1 + x), (-math.log(1 - x) / x - 1 if x < 1 else None)


# --------------------------------------------------------------------------------------
# One day, and time zones
# --------------------------------------------------------------------------------------

COSINE = tuple(1 + 0.6 * math.cos(2 * math.pi * (h - 20) / 24) for h in range(24))  # assumed


# Conversation requests of BurstGPT (arXiv 2401.17644), local time, mean over 231 days, as sent by
# experimenter (message 1350; experiments/request_traces.py). All days, weekends included.
BURST = (0.565, 0.342, 0.205, 0.116, 0.063, 0.050, 0.048, 0.074, 0.246, 1.241, 1.978, 1.868,
         0.778, 1.077, 1.865, 2.272, 2.415, 1.856, 1.054, 1.152, 1.340, 1.310, 1.166, 0.918)  # fmt: skip


def day(homes, on, users, factors, key="bad5", most=MOST):
    """(share of all requests of the day, share in the worst hour)."""
    each = [failed(homes, on, users, most, factor=f)[key] for f in factors]
    return sum(f * x for f, x in zip(factors, each, strict=True)) / sum(factors), max(each)


def spread(factors, zones):
    """Hourly factors of the sum over ``zones`` (hours of shift, equal shares)."""
    return tuple(sum(factors[(h + z) % 24] for z in zones) / len(zones) for h in range(24))


def zone_gain(factors, zones):
    """Users served in the worst hour, spread over one zone; the limit of very many homes."""
    return max(factors) / max(spread(factors, zones))


# --------------------------------------------------------------------------------------
# Independent check: requests one by one
# --------------------------------------------------------------------------------------


def simulate(
    homes, on, users, most, hours, seed, slow=1.0, off=None, fixed=False, asks=0, factors=None
):
    """Shares and means over all requests. ``off``: (hour, part, hours) switches that part of the
    homes off together. ``asks``: a request asks so many homes at random, again every 2 s.
    ``factors``: 24 values that the rate of every hour is multiplied with."""
    rng, end = random.Random(seed), hours * 3600
    p, steps = prompt_s(slow), [0.0] + [step_s(n, slow) for n in range(1, most + 1)]
    m_on, m_off = HOURS_ON * 3600, HOURS_ON * 3600 * (1 - on) / on
    up = [rng.random() < on for _ in range(homes)]
    active = [[] for _ in range(homes)]  # heaps of (token count at the end, request)
    prompts = [deque() for _ in range(homes)]
    count, turn = [0] * homes, [0] * homes
    made, since = [0] * homes, [0.0] * homes
    doing = [None] * homes  # "prompt", "tokens" or nothing
    reading = [None] * homes
    events, line = [], deque()
    if on < 1:
        for i in range(homes):
            heapq.heappush(events, (rng.expovariate(1 / (m_on if up[i] else m_off)), 1, i, 0))
    s = dict.fromkeys(("sent", "left", "slow", "slow16", "again", "wait", "good"), 0)
    waits, area, area_on, last = [], 0.0, 0.0, 0.0

    def go(i, now):  # what the home does next
        turn[i] += 1
        since[i] = now
        if prompts[i]:
            doing[i], reading[i] = "prompt", prompts[i].popleft()
            heapq.heappush(events, (now + p, 0, i, turn[i]))
        elif active[i]:
            doing[i] = "tokens"
            wait = (active[i][0][0] - made[i]) * steps[len(active[i])]
            heapq.heappush(events, (now + wait, 0, i, turn[i]))
        else:
            doing[i] = None

    def put(i, r, now):
        count[i] += 1
        prompts[i].append(r)
        if doing[i] is None:
            go(i, now)
        elif doing[i] == "tokens":  # joins after the step that is running
            t = steps[len(active[i])]
            done = math.ceil((now - since[i]) / t - 1e-9)
            made[i] += done
            turn[i] += 1
            doing[i] = "join"
            heapq.heappush(events, (max(now, since[i] + done * t), 0, i, turn[i]))

    def place(now):
        if asks:
            return
        while line:
            r = line[0]
            if r[2] is None and now - r[0] > GIVE_UP_S:
                line.popleft()
                s["left"] += 1
                continue
            best = [i for i in range(homes) if up[i] and count[i] < most]
            if not best:
                return
            low = min(count[i] for i in best)
            line.popleft()
            if r[2] is None:
                r[2] = -1.0
            put(rng.choice([i for i in best if count[i] == low]), r, now)

    def call(r, now):
        some = [i for i in rng.sample(range(homes), asks) if up[i] and count[i] < most]
        if some:
            low = min(count[i] for i in some)
            r[2] = -1.0 if r[2] is None else r[2]
            put(rng.choice([i for i in some if count[i] == low]), r, now)
        elif r[2] is None and now + 2 - r[0] > GIVE_UP_S:
            s["left"] += 1
        else:
            heapq.heappush(events, (now + 2, 3, rng.random(), r))

    def finish(r, now):
        waits.append(r[2] - r[0] + PASS_S)
        spent = now - r[2]
        s["slow"] += (r[1] - 1) < GOOD * spent
        s["slow16"] += (r[1] - 1) < FAST * spent

    def switch(i, state, now):
        up[i] = state
        if not state:
            turn[i] += 1
            back = [r for _, _, r in active[i]] + list(prompts[i])
            back += [reading[i]] if doing[i] == "prompt" else []
            s["again"] += len(back)
            line.extendleft(sorted(back, key=lambda r: -r[0]))
            active[i], count[i], doing[i] = [], 0, None
            prompts[i].clear()

    def rate():
        return ASKS * (users + sum(up)) * (max(factors) if factors else 1.0)

    number, arrival = 0, rng.expovariate(rate())
    if off:
        heapq.heappush(events, (off[0] * 3600, 2, 0, 0))
    log = []
    while True:
        new = not events or arrival < events[0][0]
        now, kind, i, t = (arrival, 9, 0, 0) if new else heapq.heappop(events)
        if now > end:
            break
        area += sum(count) * (now - last)
        area_on += sum(up) * (now - last)
        last = now
        if kind == 9:
            arrival = now + rng.expovariate(rate())
            if factors and rng.random() * max(factors) > factors[int(now / 3600) % 24]:
                continue
            length = TOKENS if fixed else math.ceil(rng.expovariate(1 / TOKENS))
            s["sent"] += 1
            line.append([now, length, None])
        elif kind == 3:
            call(t, now)
        elif kind == 1:
            switch(i, not up[i], now)
            heapq.heappush(events, (now + rng.expovariate(1 / (m_on if up[i] else m_off)), 1, i, 0))
        elif kind == 2:
            part = round(off[1] * homes)
            for q in range(part):
                switch(q, not up[q], now)
            if not up[0]:
                heapq.heappush(events, (now + off[2] * 3600, 2, 0, 0))
        elif t == turn[i]:
            if doing[i] == "prompt":
                r = reading[i]
                r[2] = now if r[2] < 0 else r[2]
                if r[1] == 1:
                    count[i] -= 1
                    finish(r, now)
                else:
                    number += 1
                    heapq.heappush(active[i], (made[i] + r[1] - 1, number, r))
            else:
                if doing[i] == "tokens":
                    made[i] = active[i][0][0]
                while active[i] and active[i][0][0] <= made[i]:
                    count[i] -= 1
                    finish(heapq.heappop(active[i])[2], now)
            go(i, now)
        else:
            continue
        while asks and line:
            call(line.popleft(), now)
        place(now)
        if off:
            log.append((now, len(line)))
    waits.sort()
    n = s["sent"]
    out = {k: s[k] / n for k in ("left", "slow", "slow16", "again")}
    out["wait"], out["wait95"] = sum(waits) / len(waits), waits[int(0.95 * len(waits))]
    out["late"] = sum(w > 30 for w in waits) / n
    out["n"] = area / area_on
    if off:
        after = [t for t, q in log if t > off[0] * 3600 + 1 and q == 0]
        out["clear_s"] = after[0] - off[0] * 3600 if after else math.inf
    return out


def simulate_calls(homes, on, load, d, n, seed):
    """Homes that answer one request at a time, d homes asked at random once, no waiting."""
    rng, now, until = random.Random(seed), 0.0, [0.0] * homes
    up = [i < round(on * homes) for i in range(homes)]
    rng.shuffle(up)
    missed = asked = 0
    for q in range(n):
        now += rng.expovariate(load * sum(up))
        free = [i for i in rng.sample(range(homes), d) if up[i] and until[i] <= now]
        if q > n // 5:
            asked += 1
            missed += not free
        if free:
            until[rng.choice(free)] = now + rng.expovariate(1.0)
    return missed / asked


def simulate_list(age_s, rate, homes, busy, n, seed):
    """Every home has one place; the list of free homes is renewed every ``age_s`` seconds; a
    request takes free-listed homes at random until one is really free. Mean number of further
    tries, and the share that finds none. Answers take a mean of homes x busy / rate seconds."""
    rng, now, until, renewed, listed = random.Random(seed), 0.0, [0.0] * homes, -1e9, []
    tries = none = 0
    for _ in range(n):
        now += rng.expovariate(rate)
        if now - renewed > age_s:
            renewed = now - (now - max(renewed, 0.0)) % age_s
            listed = [i for i in range(homes) if until[i] <= renewed]
        order = rng.sample(listed, len(listed))
        for q, i in enumerate(order):
            if until[i] <= now:
                tries += q
                until[i] = now + rng.expovariate(rate / homes / busy)
                break
        else:
            none += 1
    return tries / n, none / n


def run(job):
    args, key = job
    return simulate(*args, **key)


def check():
    cases = [(10, 1.0, 600), (10, 0.8, 300), (10, 0.8, 500), (10, 0.8, 700), (30, 0.8, 1500)]
    seeds = range(6)
    jobs = [((c, a, n, MOST, 25 if c > 10 else 80, s), {}) for c, a, n in cases for s in seeds]
    jobs += [((10, 1.0, 500, MOST, 3.0, s), {"off": (1, 0.5, 1)}) for s in seeds]
    with ProcessPoolExecutor(min(32, (os.cpu_count() or 2) // 2)) as pool:
        got = list(pool.map(run, jobs))
    print("calculated > simulated (standard error)")
    for q, (c, a, n) in enumerate(cases):
        x, some, cells = failed(c, a, n), got[q * len(seeds) :][: len(seeds)], []
        for key in ("left", "slow", "slow16", "again", "n", "wait"):
            v = [g[key] for g in some]
            mean = sum(v) / len(v)
            error = math.sqrt(sum((y - mean) ** 2 for y in v) / len(v) / (len(v) - 1))
            cells.append(f"{key} {x[key]:.4f} > {mean:.4f} ({error:.4f})")
            if key == "left":
                assert abs(x[key] - mean) < 0.01 + 3 * error, (c, a, n, x[key], mean)
        print(f" {c} homes on {a:.0%}, {n} users: " + "; ".join(cells))
    calls = [
        ((100, 0.8, 100 * u, MOST, 12, s), {"asks": d})
        for u, d in ((30, 1), (45, 2))
        for s in seeds
    ]
    with ProcessPoolExecutor(12) as pool:
        asked = list(pool.map(run, calls))
    for q, (u, d) in enumerate(((30, 1), (45, 2))):
        x, some = called(0.8, u, d), asked[q * len(seeds) :][: len(seeds)]
        print(f" 100 homes on 80%, {u} users each, {d} asked: " + "; ".join(
            f"{key} {x[key]:.4f} > {sum(g[key] for g in some) / len(some):.4f}"
            for key in ("left", "slow", "slow16")))  # fmt: skip
    lost = sum(g["left"] for g in got[-len(seeds) :]) / len(seeds) * 3.0
    print(f" half of ten homes off for an hour, 500 users: {together_off(10, 500, 0.5)['lost']:.3f} of"
          f" the requests of this hour leave > {lost:.3f}")  # fmt: skip
    assert abs(lost - together_off(10, 500, 0.5)["lost"]) < 0.04
    for on, load, d, homes in ((0.8, 0.5, 1, 200), (0.8, 0.7, 4, 200), (0.62, 0.6, 5, 200)):
        a, b = random_calls(on, load, d)[1], simulate_calls(homes, on, load, d, 40_000, 1)
        print(f" {d} homes asked, on {on:.0%}, load {load}: nobody found {a:.3f} > {b:.3f}")
        assert abs(a - b) < 0.015
    for age in (1, 5, 30):
        (a, b), x = old_list(age, 1.0, 40), simulate_list(age, 1.0, 80, 0.5, 40_000, 1)[0]
        print(f" list {age} s old: further tries {a:.3f} to {b:.3f} > {x:.3f}")
        assert a - 0.005 < x < b + 0.005
    print("checks passed")


# --------------------------------------------------------------------------------------


def cells(x):
    return (f"{x['left']:.1%} left, {x['slow']:.1%} below 5, {x['slow16']:.1%} below 16 token/s,"
            f" wait {x['wait']:.1f} s, {x['again']:.2%} again, {x['n']:.1f} in a home")  # fmt: skip


def job(args):
    return globals()[args[0]](*args[1], **args[2])


def show():
    s = 12.73
    print("Predictions for R7, written before any result of the request-level simulation was seen.")
    print("Inputs agreed with experimenter (messages 1340 and 1344); times from home_times.json.")
    print(f"Prompt {prompt_s():.3f} s; ms for one token of each of n: "
          + ", ".join(f"{n}: {step_s(n) * 1e3:.1f}" for n in (1, 2, 4, 5, 8, 16, 24, 32, 64, 96)))  # fmt: skip
    print(
        f"One user asks {ASKS * 3600:.2f} times an hour. Shares are of the requests of outside users."
    )
    print("Errors to expect, from my own small simulation (--check): share that left within 1 point"
          " or 3 standard errors; slower than 5 token/s: too high, up to 1.7 times, when the homes"
          " are nearly full; slower than 16: too high by up to 10 points between 1% and 50%.")  # fmt: skip
    print("\n== THE PILOT ==")
    print("A. one request at a time, 80% on, answers exponential with mean 12.73 s")
    for n in (100, 130, 160):
        a = O.service(10, 0.8, n, s, W.OWN, W.OWN, HOURS_ON)
        print(f"  {n} users: {a['missed']:.2%} left, mean wait {a['wait_s']:.2f} s, slowest 5% of the"
              f" answers {a['p95_s']:.0f} s, {O.again_whole(s, HOURS_ON):.3%} again")  # fmt: skip
    print(
        "C. as A, 95% on in the 6 hours, 30 requests of each user in them, homes ask 4 times as much"
    )
    for n in (300, 372, 450):
        a = O.service(10, 0.95, n, s, W.DAILY / W.PEAK_H * s / 3600, 4 * W.OWN, HOURS_ON)
        print(f"  {n} users: {a['missed']:.2%} left, mean wait {a['wait_s']:.2f} s")
    print("B. several at once, 80% on; formula, then my own simulation of 32 x 60 h (standard error;"
          " all requests)")  # fmt: skip
    pilot = [(most, n) for most in (96, 24) for n in (130, 260, 520)]
    seeds = range(100, 132)
    with ProcessPoolExecutor(32) as pool:
        own = list(
            pool.map(run, [((10, 0.8, n, most, 60, q), {}) for most, n in pilot for q in seeds])
        )
    for i, (most, n) in enumerate(pilot):
        x, some = failed(10, 0.8, n, most), own[i * 32 : (i + 1) * 32]
        print(f"  at most {most} at once, {n} users: good {1 - x['bad5']:.1%}, 16 token/s"
              f" {1 - x['bad16']:.1%}; {cells(x)}")  # fmt: skip
        line = []
        for name, value in (("good", lambda g: 1 - g["left"] - g["slow"]),
                            ("16 token/s", lambda g: 1 - g["left"] - g["slow16"]),
                            ("left", lambda g: g["left"]), ("again", lambda g: g["again"])):  # fmt: skip
            v = [value(g) for g in some]
            mean = sum(v) / 32
            error = math.sqrt(sum((y - mean) ** 2 for y in v) / 32 / 31)
            line.append(f"{name} {mean:.2%} ({error:.2%})")
        print("      my simulation: " + "; ".join(line))
    print("\n== BEYOND THE PILOT ==")
    print("\nOne home, always n requests: requests/s, users like a household, mean token/s of each")
    for n in (1, 2, 4, 5, 8, 16, 24, 31, 32, 64, 96):
        print(f"  {n:2d}: {most_rate(n):.3f}, {most_rate(n) / ASKS:.0f}, {full_speed(n):.1f}")
    lists = [("failed", (10, on, n), {}) for on in (0.8, 1.0) for n in LOADS]
    limits = [("most_users", (c, on, key), {"most": most}) for c in (3, 10, 30, 100)
              for on in (1.0, 0.8, 0.62) for key, most in (("bad5", 24), ("bad16", 24), ("bad16", 5))]  # fmt: skip
    calls = [("most_called", (on, d), {"rounds": r}) for on in (0.8, 0.62) for r in (1, 11)
             for d in (1, 2, 3, 5, 10)]  # fmt: skip
    days = [("day", (10, 0.8, n, COSINE), {}) for n in LOADS]
    with ProcessPoolExecutor(min(32, (os.cpu_count() or 2) // 2)) as pool:
        got = iter(list(pool.map(job, lists + limits + calls + days)))
    print(f"\nB. ten homes, at most {MOST} at once")
    for _, (_, on, n), _ in lists:
        print(f"  on {on:.0%}, {n} users: {cells(next(got))}")
    print("\nMost users with at most 5% failing: good enough / 16 token/s, at most 24 at once /"
          " 16 token/s, at most 5 at once")  # fmt: skip
    for c in (3, 10, 30, 100):
        print(f"  {c:3d} homes: " + "; ".join(
            f"on {on:.0%} {next(got)} / {next(got)} / {next(got)}" for on in (1.0, 0.8, 0.62)))  # fmt: skip
    print("\nTogether off, ten homes that were all on: part off, requests cut off, share that leaves"
          " until the homes return, line at once")  # fmt: skip
    for n in (300, 500):
        for q in (0.1, 0.3, 0.5, 0.8):
            x = together_off(10, n, q)
            print(
                f"  {n} users, {q:.0%}: {x['cut']:.0f} cut, {x['lost']:.0%} leaves, line {x['line']:.0f}"
            )
        print(
            "  {} users: nobody leaves up to {:.0%} off, 5% leave at {:.0%}".format(
                n, *limit_off(10, n)
            )
        )
    print("\nNo center: smallest number of homes to ask for at most 5% failures (one try / a second"
          " try 2 s later)")  # fmt: skip
    for on in (0.95, 0.8, 0.62, 0.5):
        print(f"  on {on:.0%}, of these full: " + ", ".join(
            f"{b:.0%} {least_asked(on, b)} / {least_asked(on, b, 2)}" for b in (0, 0.25, 0.5, 0.75, 0.9)))  # fmt: skip
    print("  users for each home, very many homes, good enough, asking 1, 2, 3, 5, 10 homes")
    for on in (0.8, 0.62):
        for r in (1, 11):
            print(
                f"  on {on:.0%}, {r:2d} rounds: " + ", ".join(f"{next(got):.0f}" for _ in range(5))
            )
    print("\nOld list, further tries of a request (60 ms each), 10 free places per request/s:")
    print("  " + ", ".join("{} s: {:.2f} to {}".format(
        age, *(f"{x:.2f}" if i else x for i, x in enumerate(old_list(age, 1.0, 40)) if x is not None))
        for age in (1, 5, 10, 30)))  # fmt: skip
    print("\nD. one day, several at once, ASSUMED cosine from 0.4 to 1.6 of the mean: failing (left or below 5 token/s)"
          " over the day / in the worst hour")  # fmt: skip
    for n in LOADS:
        print("  {} users: {:.1%} / {:.1%}".format(n, *next(got)))
    print("  gain in users at the peak from time zones, very many homes: " + ", ".join(
        f"{name} {zone_gain(COSINE, z):.2f}" for name, z in (
            ("4 zones next to each other", (0, 1, 2, 3)), ("0, 6 and 9 h", (0, 6, 9)),
            ("0 and 12 h", (0, 12)), ("0, 8 and 16 h", (0, 8, 16)))))  # fmt: skip


def show_day():
    print(
        "Added predictions for R7, also written before any result of the request-level simulation was"
    )
    print(
        "seen: inputs of messages 1349 and 1350. Shares are of the requests of outside users. Ten"
    )
    print("homes, on 80% of the time in every hour. Errors as in many_homes_predictions.txt.")
    print(
        "\nC. one day with the published curve (BurstGPT), all in one time zone, at most 24 at once"
    )
    print("users: failing (left or below 5 token/s) over the day / in the worst hour; left over the day;"
          " below 16 token/s or left over the day; my own simulation of 32 x 4 days, all requests")  # fmt: skip
    many = [
        ("day", (10, 0.8, n, BURST, key), {}) for n in LOADS for key in ("bad5", "left", "bad16")
    ]
    own = [((10, 0.8, n, MOST, 96, 500 + q), {"factors": BURST}) for n in LOADS for q in range(32)]
    high = [("failed", (10, 0.8, n, most), {}) for most in (96, 24) for n in (1500, 2500)]
    with ProcessPoolExecutor(32) as pool:
        a, b, c = pool.map(job, many), pool.map(run, own, chunksize=2), pool.map(job, high)
        a, b, c = list(a), list(b), list(c)
        limits = []
        for hour in (0, 1):
            low, top = 1, 1200
            while top - low > 2:
                tries = [low + (top - low) * i // 17 for i in range(1, 17)]
                x = list(pool.map(job, [("day", (10, 0.8, n, BURST), {}) for n in tries]))
                good = [n for n, v in zip(tries, x, strict=True) if v[hour] <= FAIL]
                bad = [n for n, v in zip(tries, x, strict=True) if v[hour] > FAIL]
                low, top = max(good, default=low), min(bad, default=top)
            limits.append(low)
    for i, n in enumerate(LOADS):
        some = b[32 * i : 32 * (i + 1)]
        line = []
        for f in (
            lambda g: g["left"] + g["slow"],
            lambda g: g["left"],
            lambda g: g["left"] + g["slow16"],
        ):
            v = [f(g) for g in some]
            mean = sum(v) / 32
            line.append(f"{mean:.1%} ({math.sqrt(sum((y - mean) ** 2 for y in v) / 32 / 31):.1%})")
        x, y, z = a[3 * i : 3 * i + 3]
        print(
            f"  {n}: {x[0]:.1%} / {x[1]:.1%}; {y[0]:.1%}; {z[0]:.1%}; simulation {'; '.join(line)}"
        )
    print(f"  most users with 5% failing over the day {limits[0]}, in the worst hour {limits[1]}")
    print("  gain in users at the peak from time zones, very many homes: " + ", ".join(
        f"{name} {zone_gain(BURST, z):.2f}" for name, z in (
            ("4 zones next to each other", (0, 1, 2, 3)), ("0, 6 and 9 h", (0, 6, 9)),
            ("0 and 12 h", (0, 12)), ("0, 8 and 16 h", (0, 8, 16)), ("all 24", range(24)))))  # fmt: skip
    print("\nB. more users, constant requests")
    for (_, (_, _, n, most), _), x in zip(high, c, strict=True):
        print(f"  at most {most} at once, {n} users: good {1 - x['bad5']:.1%}; {cells(x)}")
    print("  most that ten homes can take, all on: " + ", ".join(
        f"{n} at once {10 * most_rate(n) / ASKS - 10:.0f} users" for n in (24, 96)))  # fmt: skip


# --------------------------------------------------------------------------------------
# After the comparison with the pilot: homes that are always full. The locked files above stay.
# --------------------------------------------------------------------------------------


def full_home(n, speed=GOOD, slow=1.0, hours=HOURS_ON):
    """(share of the answers that start again, share of the others slower than ``speed``) in a home
    that always has ``n`` requests. A new prompt comes only when one of the other n-1 answers is
    done, and that only while tokens are made: the prompts met by an answer of L tokens are Poisson
    with mean (n-1)(L-1)/G. The locked formula took prompts at random moments (too_slow)."""
    t, p, late, parts = step_s(n, slow), prompt_s(slow), 0.0, 400
    for i in range(parts):
        steps = max(0, math.ceil(-TOKENS * math.log(1 - (i + 0.5) / parts)) - 1)
        room = math.floor((steps / speed - steps * t) / p + 1e-9)
        mean = (n - 1) * steps / (TOKENS - 0.5)
        if steps and room < 0:
            late += 1 / parts
        elif steps:
            late += (1 - sum(math.exp(m * math.log(mean) - mean - math.lgamma(m + 1))
                             for m in range(room + 1))) / parts  # fmt: skip
    return n / most_rate(n, slow) / (3600 * hours), late


def show_corrected():
    print("Homes that are always full, shares of the answered requests: start again / of the others,"
          " below 5 token/s / both; written AFTER the pilot was seen, nothing fitted to it")  # fmt: skip
    for n in (5, 16, 24, 28, 32, 96):
        again, late = full_home(n)
        print(f"  {n:2d} at once: {again:.2%} / {late:.2%} / {again + (1 - again) * late:.2%}")


if __name__ == "__main__":
    if "--corrected" in sys.argv:
        show_corrected()
    elif "--day" in sys.argv:
        show_day()
    elif "--check" in sys.argv:
        check()
    else:
        show()
