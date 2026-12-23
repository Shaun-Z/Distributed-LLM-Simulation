"""Whole requests shared between homes that each hold the whole model, against one model split
over the homes; predictions.md, 19.6. A calculation, not a simulator run.

    uv run python docs/theory/whole_requests.py              # the tables
    uv run python docs/theory/whole_requests.py --json FILE  # the same for the page
    uv run python docs/theory/whole_requests.py --check      # against small simulations
"""

from __future__ import annotations

import heapq
import json
import math
import random
import sys
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import home_links as H  # noqa: E402
import many_users as U  # noqa: E402
import moe as M  # noqa: E402

PROMPT, ANSWER = 1000, 500  # tokens; the answer is a mean where requests arrive at random
CONTEXT = PROMPT + ANSWER // 2
DELAYS_MS, HOMES, BUSY = (10, 30, 100), (1, 3, 10, 30), (0.05, 0.2, 0.4, 0.6)
API_USD, UPLOAD = 0.584, 12.5e6  # per million output tokens; bytes/s
CABLE_USD = 69
# (what a home has, computers, how it runs the model, link inside, price of one computer)
SETUPS = {
    "mac": (U.PRO, 4, "tensor", "tb5_rdma", 2699),
    "strix": (U.STRIX, 2, "chain, llama.cpp", "usb4_tcp", 3449),
}


def factor(name, tokens, slow):
    """``slow`` for generation; slower devices need still longer for a prompt, as in R5 and R6."""
    return U.SLOW[name][1] if tokens > 1 and slow > 1 else slow


@cache
def home_s(setup, tokens, context, people, slow=1.0):
    """Seconds of one step of a home for ``people`` requests in one batch."""
    name, p, way, link, _ = SETUPS[setup]
    key = dict(seq=tokens, context=context, batch=people, slow=factor(name, tokens, slow))
    if way == "tensor":
        return H.tensor(H.QWEN, M.device(name), p, H.LINKS[link], **key)[0]
    return H.chain(H.QWEN, M.device(name), p, H.LINKS[link], added=H.llama_extra(name), **key)[0]


def answer_s(setup, slow=1.0):
    return home_s(setup, PROMPT, PROMPT, 1, slow) + (ANSWER - 1) * home_s(
        setup, 1, CONTEXT, 1, slow
    )


def split_s(delay_ms, slow=1.0, homes=4, name=U.PRO):
    """The answer time with one computer of the group in each home and the model split over them,
    by a program as good as MLX."""
    link, dev = H.Link(delay_ms / 1e3 + H.PROGRAM, UPLOAD), M.device(name)
    late = factor(name, PROMPT, slow)
    first = H.chain(H.QWEN, dev, homes, link, seq=PROMPT, context=PROMPT, slow=late)[0]
    return first + (ANSWER - 1) * H.chain(H.QWEN, dev, homes, link, context=CONTEXT, slow=slow)[0]


# --------------------------------------------------------------------------------------
# Waiting. Requests arrive at random moments (Poisson) with random lengths (exponential) and
# go to any free home; a home answers one request at a time: M/M/c.
# --------------------------------------------------------------------------------------


def wait(homes, busy, mean_s):
    """(chance to wait, mean wait, wait that 95 of 100 requests do not exceed)."""
    load, b = homes * busy, 1.0
    for k in range(1, homes + 1):
        b = load * b / (k + load * b)
    chance = b / (1 - busy * (1 - b))
    scale = mean_s / (homes * (1 - busy))
    return chance, chance * scale, max(0.0, scale * math.log(chance / 0.05))


# --------------------------------------------------------------------------------------
# Homes that answer several requests at once (one batch). A new prompt stops the others while
# it is read. APPROXIMATION: only the number of requests counts, not how far each one is.
# --------------------------------------------------------------------------------------


def cycle_s(setup, people, slow=1.0):
    """Seconds one request takes while ``people`` are being served all the time."""
    prompt = home_s(setup, PROMPT, PROMPT, 1, slow)
    return people * prompt + (ANSWER - 1) * home_s(setup, 1, CONTEXT, people, slow)


def most_people(setup, slow=1.0):
    """Largest batch that still gives each 5 token/s while no prompt is read."""
    n = 1
    while n < 256 and home_s(setup, 1, CONTEXT, n + 1, slow) <= 0.2:
        n += 1
    return n


def batched_s(setup, homes, busy, slow=1.0):
    """Mean answer time when requests go to the home with the fewest; ``busy`` measures the same
    arrivals as above, so that both can be compared."""
    arrivals, most = homes * busy / answer_s(setup, slow), most_people(setup, slow)

    def rate(n):
        return n / cycle_s(setup, n, slow) if n else 0.0

    chance, total, weighted, j = 1.0, 1.0, 0.0, 0
    while chance > 1e-12 * total or j < 2 * homes:
        j += 1
        n, more = divmod(min(j, homes * most), homes)
        chance *= arrivals / ((homes - more) * rate(n) + more * rate(n + 1))
        total += chance
        weighted += j * chance
    return weighted / total / arrivals


OWN, LATER_S = 0.05, 5.0


def guests(setup, homes, slow=1.0, together=False):
    """Outside users that ``homes`` can serve while each home's own people keep it busy for OWN
    of the time and answers come on average at most LATER_S later than from a free home. An
    outside user asks as much as one household. Everyone waits in the same queue."""
    alone = answer_s(setup, slow)

    def later(busy):
        if together:
            return batched_s(setup, homes, busy, slow) - alone
        return wait(homes, busy, alone)[1] if busy < 1 else math.inf

    low, high = 0.0, 1.0
    if together:  # the most that full batches can do, on the same scale
        n = most_people(setup, slow)
        high = 0.999 * alone * n / cycle_s(setup, n, slow)
    for _ in range(40):
        mid = (low + high) / 2
        low, high = (mid, high) if later(mid) <= LATER_S else (low, mid)
    return max(0, math.floor((low - OWN) * homes / OWN)), low


PEAK_H, DAILY = 6, 30


def peak_guests(setup, homes, slow=1.0):
    """The same with one request at a time in each home, if all outside requests of a day come
    within PEAK_H hours: users who ask as much per day as a household, with the homes' own use
    spread over the day or in the same hours, and users with DAILY requests a day."""
    room = guests(setup, homes, slow)[1] * homes  # homes busy at the largest allowed wait
    outside, more = room - OWN * homes, 24 / PEAK_H
    one = DAILY / PEAK_H * answer_s(setup, slow) / 3600
    return {
        "homes": homes, "slow": slow, "hours": PEAK_H,
        "users": max(0, math.floor(outside / (OWN * more))),
        "users_if_homes_peak_too": max(0, math.floor((room - OWN * more * homes) / (OWN * more))),
        "requests_per_day": OWN * 86400 / answer_s(setup, slow),
        "light_user_requests_per_day": DAILY, "light_users": max(0, math.floor(outside / one)),
    }  # fmt: skip


def money(setup, slow=1.0):
    """[(people served together all the time, output token/s, electricity in USD per million
    output tokens, years until the computers have earned their price against the API)]. Every
    computer draws its full power all the time."""
    name, p, _, _, price = SETUPS[setup]
    out = []
    for n in (1, 4, 16, 36, 64):
        rate = n * ANSWER / cycle_s(setup, n, slow)
        usd = U.electricity(rate, p * U.WATTS[name]) * U.KWH_USD
        saved = (API_USD - usd) * rate * 3.156e7 / 1e6
        out.append((n, rate, usd, p * price / saved if saved > 0 else None))
    return out


# --------------------------------------------------------------------------------------


def data():
    out = {"basis": "calculated", "command": "uv run python docs/theory/whole_requests.py --json FILE",
           "prompt_tokens": PROMPT, "answer_tokens": ANSWER,
           "electricity_basis": "Upper limit: every computer draws its full power all the time."
           " The home study (R6) counts idle power while a computer waits, so its figures for the"
           " same computers are lower, for example 0.095 USD instead of 0.116 for 36 requests on"
           " four Mac mini.",
           "setups": {}}  # fmt: skip
    for key, (name, p, way, link, price) in SETUPS.items():
        cables = p * (p - 1) // 2 * CABLE_USD if link == "tb5_rdma" else 0
        a, b = answer_s(key), answer_s(key, H.SLOW)
        out["setups"][key] = {
            "computers": p, "machine": name, "way": way, "link": link,
            "model_gib": round(M.QWEN_235.total_bytes() / M.GIB, 1),
            "context_gib_per_request": round(
                M.QWEN_235.layers * 2 * M.QWEN_235.kv_width * 2 * (PROMPT + ANSWER) / M.GIB, 2),
            "price_usd": p * price + cables, "cables_usd": cables,
            "answer_s": [a, b],
            "answer_from_another_home_s": {d: [a + 2e-3 * d, b + 2e-3 * d] for d in DELAYS_MS},
            "tokens_per_s": [1 / home_s(key, 1, CONTEXT, 1), 1 / home_s(key, 1, CONTEXT, 1, H.SLOW)],
            "most_people": [most_people(key), most_people(key, H.SLOW)],
            "guests": [
                {"homes": c, "slow": f, "together": t, "users": x[0], "busy": x[1]}
                for c in HOMES for f in (1.0, H.SLOW) for t in (False, True)
                for x in [guests(key, c, f, t)]
            ],
            "guests_in_peak_hours": [peak_guests(key, 10, f) for f in (1.0, H.SLOW)],
            "requests_per_hour_of_one_user": OWN * 3600 / a,
            "money": [
                dict(zip(("people", "tokens_per_s", "electricity_usd", "years"), x, strict=True),
                     slow=f)
                for f in (1.0, H.SLOW) for x in money(key, f)
            ],
            "wait_s": [
                {"homes": c, "busy": u, "chance": w[0], "mean": w[1], "p95": w[2]}
                for c in HOMES for u in BUSY for w in [wait(c, u, a)]
            ],
            "batched_answer_s": [
                {"homes": c, "busy": u, "one_at_a_time": a + wait(c, u, a)[1],
                 "together": batched_s(key, c, u)}
                for c in HOMES for u in BUSY
            ],
        }  # fmt: skip
    out["split_over_4_homes_s"] = {d: [split_s(d), split_s(d, H.SLOW)] for d in DELAYS_MS}
    return out


def show(d):
    print(f"{PROMPT} prompt tokens, {ANSWER} answer tokens. Seconds; in brackets with devices"
          f" {H.SLOW} times slower")  # fmt: skip
    print("model split over four homes, one Mac mini M5 Pro in each: " + ", ".join(
        f"{k} ms: {a:.0f} ({b:.0f})" for k, (a, b) in d["split_over_4_homes_s"].items()))  # fmt: skip
    for s in d["setups"].values():
        print(f"\n{s['computers']} x {s['machine']} in every home, {s['way']}, {s['link']}:"
              f" {s['price_usd']} USD; model {s['model_gib']} GiB and {s['context_gib_per_request']}"
              f" GiB for each request; {s['tokens_per_s'][0]:.1f} ({s['tokens_per_s'][1]:.1f}) token/s"
              f"\n own home {s['answer_s'][0]:.1f} ({s['answer_s'][1]:.1f}); from another home "
              + ", ".join(f"{k} ms: {a:.2f}" for k, (a, _) in s["answer_from_another_home_s"].items()))  # fmt: skip
        print(" electricity, USD per million output tokens (API 0.584), and years to earn the price: "
              + ", ".join(f"{x['people']} people{' slow' if x['slow'] > 1 else ''} {x['electricity_usd']:.2f}"
                          f" {x['years'] or math.inf:.0f}" for x in s["money"]))  # fmt: skip
        print(f" outside users, each asking {s['requests_per_hour_of_one_user']:.0f} times an hour like a"
              " household, for answers at most 5 s later on average, one at a time / together: "
              + ", ".join(f"{x['homes']} homes{' slow' if x['slow'] > 1 else ''} {x['users']}"
                          f"{' together' if x['together'] else ''}" for x in s["guests"]))  # fmt: skip
        for x in s["guests_in_peak_hours"]:
            print(f"  10 homes, all outside requests within {PEAK_H} hours{' slow' if x['slow'] > 1 else ''}:"
                  f" {x['users']} users with {x['requests_per_day']:.0f} requests a day,"
                  f" {x['users_if_homes_peak_too']} if the homes ask in these hours too;"
                  f" {x['light_users']} users with {DAILY} a day")  # fmt: skip
        print(" wait for a free home, one request at a time: mean / 95 of 100 below")
        for c in HOMES:
            print(f"  {c:2d} homes: " + ", ".join(
                f"{w['busy']:.0%}: {w['mean']:.2f} / {w['p95']:.1f}"
                for w in s["wait_s"] if w["homes"] == c))  # fmt: skip
        print(f" mean answer time, one at a time > up to {s['most_people'][0]} together")
        for c in HOMES:
            print(f"  {c:2d} homes: " + ", ".join(
                f"{w['busy']:.0%}: {w['one_at_a_time']:.1f} > {w['together']:.1f}"
                for w in s["batched_answer_s"] if w["homes"] == c))  # fmt: skip
        cells = {(w["homes"], w["busy"]): w for w in s["batched_answer_s"]}
        print("  gain of 10 homes over one that remains with batches: " + ", ".join(
            "{:.0%}: {:.1f} s of {:.1f} s".format(u, *(
                cells[1, u][k] - cells[10, u][k] for k in ("together", "one_at_a_time")))
            for u in BUSY))  # fmt: skip


# --------------------------------------------------------------------------------------
# Independent checks: requests one by one, with other random numbers and no formula above
# --------------------------------------------------------------------------------------


def simulate_queue(homes, busy, mean_s, fixed, n=400_000, seed=1):
    """(mean, 95 percent) wait of ``n`` requests in order of arrival."""
    rng, now, waits, free = random.Random(seed), 0.0, [], [0.0] * homes
    for _ in range(n):
        now += rng.expovariate(homes * busy / mean_s)
        start = max(now, heapq.heappop(free))
        heapq.heappush(free, start + (mean_s if fixed else rng.expovariate(1 / mean_s)))
        waits.append(start - now)
    return sum(waits) / n, sorted(waits)[int(0.95 * n)]


def simulate_batch(setup, busy, n=4000, seed=1):
    """Mean answer time of one home, token by token, with answers of random length."""
    rng, most = random.Random(seed), most_people(setup)
    now, at, arrivals = 0.0, 0.0, []
    for _ in range(n):
        at += rng.expovariate(busy / answer_s(setup))
        arrivals.append((at, 1 + int(rng.expovariate(1 / (ANSWER - 0.5)))))
    k, active, total = 0, [], 0.0
    while k < n or active:
        if not active and arrivals[k][0] > now:
            now = arrivals[k][0]
        if k < n and arrivals[k][0] <= now and len(active) < most:
            now += home_s(setup, PROMPT, PROMPT, 1)  # the prompt gives the first token
            active.append([arrivals[k][1] - 1, arrivals[k][0]])
            k += 1
        else:
            now += home_s(setup, 1, CONTEXT, len(active))
            for x in active:
                x[0] -= 1
        total += sum(now - x[1] for x in active if x[0] <= 0)
        active = [x for x in active if x[0] > 0]
    return total / n


def check():
    for homes, busy in ((1, 0.4), (3, 0.4), (10, 0.6)):
        _, mean, p95 = wait(homes, busy, 1.0)
        got = simulate_queue(homes, busy, 1.0, False)
        fixed = simulate_queue(homes, busy, 1.0, True)
        print(f"{homes} homes, {busy:.0%} busy, in answer times: mean {mean:.4f}, simulated"
              f" {got[0]:.4f}; 95 of 100 {p95:.3f}, {got[1]:.3f}; all answers equally long:"
              f" {fixed[0]:.4f}, {fixed[1]:.3f}")  # fmt: skip
        assert abs(got[0] - mean) < 0.05 * mean + 1e-3 and abs(got[1] - p95) < 0.06 * p95 + 1e-3
        assert fixed[0] < mean
    users, busy = guests("mac", 10)
    got = simulate_queue(10, busy, answer_s("mac"), False)[0]
    print(f"10 homes, {users} outside users: mean wait {LATER_S} s, simulated {got:.2f} s")
    assert abs(got - LATER_S) < 0.5
    for setup in SETUPS:
        for busy in (0.2, 0.6):
            a, b = batched_s(setup, 1, busy), simulate_batch(setup, busy)
            print(f"batches, {setup}, {busy:.0%}: mean answer {a:.2f} s, simulated {b:.2f} s")
            assert abs(a - b) < 0.1 * b
    print("checks passed")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    elif "--json" in sys.argv:
        text = json.dumps(data(), indent=1) + "\n"
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(text)
    else:
        show(data())
