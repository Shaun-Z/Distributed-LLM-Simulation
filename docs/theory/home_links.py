"""Computers in one home: one description for every kind of link, and the time per token of a
model split into runs of layers (chain) or with every layer divided (tensor split);
predictions.md, section 19. Standard library only, billing as in moe.py.

    uv run python docs/theory/home_links.py              # analysis: every link, both splits
    uv run python docs/theory/home_links.py --published  # the formulas against published speeds
    uv run python docs/theory/home_links.py --pilot      # locked table for the first runs
    uv run python docs/theory/home_links.py --map FILE   # delay x rate maps, as JSON
    uv run python docs/theory/home_links.py --homes      # whole requests shared between homes
    uv run python docs/theory/home_links.py --check      # self-checks only
"""

from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import calibration as C  # noqa: E402
import many_users as U  # noqa: E402
import moe as M  # noqa: E402

QWEN = M.QWEN_235
# Llama 3 70B in 4.82 bits, written as a mixture-of-experts model without experts
LLAMA = M.MoE(80, 8192, 64, 128, 8, 1, 0, 1, C.Q4_K_M_70B, C.Q4_K_M_70B, 0, 80, 28672, 128256, 6.56)
WHOLE_BYTES = 64 * 1024  # MLX's direct exchange sends parts from here on, for 3 and more


@dataclass(frozen=True)
class Link:
    """Every kind of link. ``delay``: seconds one way for a small message between two programs,
    with everything their library adds. ``rate``: bytes/s that one computer sends (port), that
    one cable carries each way (cable) or that all share (air)."""

    delay: float
    rate: float
    medium: str = "port"  # port on a switch, own cable per pair, or air
    full: bool = True  # False: both directions share ``rate``
    exchange: str = "best"  # how a tensor split adds up: ring, direct, or the faster of the two


# --------------------------------------------------------------------------------------
# Time of the devices
# --------------------------------------------------------------------------------------


@cache
def tensor_device(m, dev, p, *, seq, context, batch=1, exchange="ring", repeated=1.0):
    """Seconds of one of ``p`` equal computers that divide every layer. Two operators a layer
    and one at the end; the 9 starts of a layer stay on every computer. ``repeated`` corrects
    that: this multiple of them is repeated, the rest is divided. One computer is not changed."""
    h, n = m.hidden, seq * batch
    q, kv = m.query_width / p, m.kv_width / min(p, m.kv_heads)
    act, bits = 2 * n * M.ACT, m.other_bits / 8  # bytes read and written per element
    size = n * h * M.ACT
    if p == 1:
        got = 0.0
    elif exchange == "direct" and (p == 2 or size < WHOLE_BYTES):
        got = (p - 1) * size
    else:
        got = (p - 1) * size / p
    weights = 2 * h * (q + kv)
    attention = (
        n * (5 * h + 2 * weights) + 4 * n * context * q,
        weights * bits + act * (2 * h + q + q + 2 * kv + kv) + 2 * batch * context * kv * M.ACT,
    )
    between = (6 * n * h + got / 2, 2.5 * act * h + got)
    residual = (2 * n * h + got / 2, 2 * act * h + got)

    def mlp(copies, width, stored):
        width /= p
        return 6 * copies * n * h * width, stored / p + copies * act * (h + width)

    def time(*parts):
        return max(sum(x[0] for x in parts) / dev.flops, sum(x[1] for x in parts) / dev.mem_Bps)

    starts = m.layers * C.OPS * dev.launch_s * (1 + (repeated - 1) * (1 - 1 / p))
    total = starts + time(residual, M.output(m, batch))
    dense = mlp(1, m.dense_width, 3 * h * m.dense_width * bits)
    shared = mlp(m.shared, m.width, 3 * m.shared * h * m.width * bits)
    chosen = M.distinct(m.experts, m.used, n) * m.expert_bytes
    routed = mlp(m.used, m.width, chosen)
    for layer in range(m.layers):
        total += time(attention, residual) if layer else time(attention)
        total += time(between, dense) if layer < m.dense_layers else time(between, shared, routed)
    return total


# --------------------------------------------------------------------------------------
# Time of the link
# --------------------------------------------------------------------------------------


def exchange_s(link, p, size, how):
    """(delay, transfer) of adding up a vector of ``size`` bytes held by each of ``p``."""
    if p == 1:
        return 0.0, 0.0
    both = 1 if link.full else 2
    if how == "ring":  # each sends size / p to the next, 2 (p - 1) times
        rounds, sent = 2 * (p - 1), size / p
        # on cables a direction is used once, except between two computers
        busy = {"port": both, "cable": both if p == 2 else 1, "air": p}[link.medium]
    else:  # each sends to every other at the same time
        rounds, sent = (1, size) if p == 2 or size < WHOLE_BYTES else (2, size / p)
        busy = {"port": both * (p - 1), "cable": both, "air": p * (p - 1)}[link.medium]
    return rounds * link.delay, rounds * busy * sent / link.rate


def tensor(m, dev, p, link, *, seq=1, context, batch=1, slow=1.0, repeated=1.0):
    """(seconds of a step, device, delay, transfer) with every layer divided."""
    size, found = seq * batch * m.hidden * M.ACT, []
    for how in ("direct", "ring") if link.exchange == "best" else (link.exchange,):
        work = slow * tensor_device(
            m, dev, p, seq=seq, context=context, batch=batch, exchange=how, repeated=repeated
        )
        delay, sent = (2 * m.layers * x for x in exchange_s(link, p, size, how))
        found.append((work + delay + sent, work, delay, sent))
    return min(found)


@cache
def stage_s(m, dev, p, seq, context, batch):
    """Seconds of each computer of a chain."""
    return tuple(M.seconds(M.stage(m, dev, s, seq=seq, context=context, batch=batch))
                 for s in M.split(m, p))  # fmt: skip


def chain(m, dev, p, link, *, seq=1, context, batch=1, groups=1, slow=1.0, added=0.0):
    """(seconds between two steps of a group, device, delay, transfer) with runs of layers.
    ``added``: what a program adds to every message beside the delay of the link.
    The parts are those of one group alone; more groups can make the first value larger."""
    stages = [slow * x for x in stage_s(m, dev, p, seq, context, batch)]
    if p == 1:
        return groups * stages[0], stages[0], 0.0, 0.0
    delay = p * (link.delay + added)
    one = seq * batch * m.hidden * M.ACT / link.rate
    alone = sum(stages) + delay + (p - 1) * one
    # A computer in the middle also receives; in the air every hop uses the same budget.
    used = {"air": p - 1}.get(link.medium, 1 if link.full or p == 2 else 2)
    if link.medium == "cable":
        used = 1
    return max(alone, groups * max(stages), groups * used * one), sum(stages), delay, (p - 1) * one


# Real links: payload rates, not the label. Sources and basis: predictions.md, 19.2.
# --------------------------------------------------------------------------------------

GBIT, US = 125e6, 1e-6
CATALOGUE = json.loads(
    (Path(__file__).resolve().parents[2] / "experiments/link_sources.json").read_text()
)
# What the program that runs both splits adds to the wire delay of a network connection: MLX
# measured 210.9 us with it (arXiv 2609.18066, table 4), and the catalogue has 150 us without.
PROGRAM = 210.9 * US - 150 * US
LLAMA_CPP = {U.PRO: 3e-3}  # per message; other machines 7 ms (C.SOFTWARE_S)


def link_of(entry, case="main"):
    """Link of a catalogue entry; ``case`` "worst" or "best" takes the ends of its ranges."""
    delay = entry["wire_delay_s"][{"main": "main", "worst": "high", "best": "low"}[case]]
    rate = entry["rate_send_Bps"][{"main": "main", "worst": "low", "best": "high"}[case]]
    direct = entry["id"].endswith("_rdma")
    return Link(
        delay + (0 if direct else PROGRAM), rate, entry["medium"], entry["duplex"] == "full",
        "direct" if direct else "ring",
    )  # fmt: skip


NAMES = {x["id"]: x["short_name"] for x in CATALOGUE["links"]}
CASES = {x["id"]: {c: link_of(x, c) for c in ("main", "worst", "best")} for x in CATALOGUE["links"]}
# The program's own part and a slow sum of large vectors (5.6 Gbit/s for 64 MiB on four
# computers, 8.4 as a ring) were seen in published speeds, not on the cable alone.
CASES["tb5_rdma"]["worst"] = Link(99 * US, 8.4 * GBIT, "cable")
# Not in the catalogue: 100 Gbit/s cards in two Strix Halo (kyuz0's setup guide, 5.3).
CASES["card_rdma"] = {"main": Link(5.23 * US, 50.64 * GBIT, exchange="direct")}
NAMES["card_rdma"] = "100 Gbit/s cards, RDMA"
LINKS = {k: v["main"] for k, v in CASES.items()}
MOST = {x["id"]: x["most_computers"] or 16 for x in CATALOGUE["links"]}
ETHERNET = ("internet", "eth1", "eth2_5", "eth10")
HAS = {
    U.PRO: ("internet", "wifi7", "eth1", "eth2_5", "usb3_10", "eth10", "tb5_tcp", "tb5_rdma"),
    U.STRIX: ("internet", "wifi6", "usb2", "eth1", "eth2_5", "eth10", "usb4_tcp", "usb4_rdma",
              "card_rdma"),
    U.R4090: ("internet", "eth1", "eth2_5", "eth10", "eth25", "card_rdma"),
    U.R5090: ("internet", "eth1", "eth2_5", "eth10", "eth25", "card_rdma"),
}  # fmt: skip


def usable(name, p):
    studied = {x["id"]: x["usable"] for x in CATALOGUE["links"]}
    return [k for k in HAS[name] if p <= MOST.get(k, 16) and studied.get(k, True)]


PILOT = ("eth1", "eth10", "tb5_rdma")
GROUPS = ((U.PRO, 4), (U.STRIX, 2), (U.STRIX, 4), (U.R4090, 8), (U.R5090, 8))
PROMPT, STEPS = M.PROMPT, M.STEPS
CONTEXT = PROMPT + STEPS // 2
USERS, LONG = 36, 1250  # many requests at once, each with a context of LONG tokens
SLOW = 1.5  # device time of the slowest published run over the billed one (moe.py)
REPEATED = (0.4, 1.0, 1.2)  # of the 9 starts: from two M4 Pro (exo, MLX) and four M3 Ultra


def many_chain(m, dev, p, link, *, slow=1.0, added=0.0):
    """(seconds per token of each user, groups) of USERS requests, best number of groups."""
    return min(
        (chain(m, dev, p, link, context=LONG, batch=USERS // g, groups=g, slow=slow,
               added=added)[0], g)
        for g in range(1, USERS + 1) if USERS % g == 0
    )  # fmt: skip


def results(m, name, p, link, *, slow=1.0, repeated=1.0):
    """Token/s of each user, one request and then USERS: {way: (one, many)}, and the seconds to
    the first token of PROMPT tokens."""
    dev, key = M.device(name), dict(slow=slow, context=CONTEXT)
    out = {}
    for way, added in (("chain", 0.0), ("chain, llama.cpp", LLAMA_CPP.get(name, C.SOFTWARE_S))):
        out[way] = (
            1 / chain(m, dev, p, link, added=added, **key)[0],
            1 / many_chain(m, dev, p, link, slow=slow, added=added)[0],
            chain(m, dev, p, link, seq=PROMPT, context=PROMPT, slow=slow, added=added)[0],
        )
    key["repeated"] = repeated
    out["tensor split"] = (
        1 / tensor(m, dev, p, link, **key)[0],
        1 / tensor(m, dev, p, link, **{**key, "context": LONG}, batch=USERS)[0],
        tensor(m, dev, p, link, **{**key, "context": PROMPT}, seq=PROMPT)[0],
    )
    return out


def table():
    for label, m, groups in (("Qwen3-235B-A22B", QWEN, GROUPS), ("Llama 3 70B", LLAMA, GROUPS[:3])):
        for name, p in groups:
            dev = M.device(name)
            one = M.seconds(M.stage(m, dev, range(m.layers), seq=1, context=CONTEXT))
            part = tensor_device(m, dev, p, seq=1, context=CONTEXT)
            print(f"\n{label}, {p} x {name}: devices need {one * 1e3:.1f} ms per token in a chain,"
                  f" {part * 1e3:.1f} ms divided")  # fmt: skip
            print(f"  token/s of each user: one request, {USERS} requests; first token, s; in"
                  " brackets with devices 1.5 times slower")  # fmt: skip
            for title in usable(name, p):
                a = results(m, name, p, LINKS[title])
                b = results(m, name, p, LINKS[title], slow=SLOW)
                print(f"  {NAMES[title]:23s}" + " | ".join(
                    f"{way} {x[0]:5.1f} ({y[0]:5.1f}) {x[1]:5.2f} ({y[1]:5.2f}) {x[2]:6.2f}"
                    for (way, x), y in zip(a.items(), b.values(), strict=True)))  # fmt: skip


def pilot():
    m, name, p = QWEN, U.PRO, 4
    print("# Locked predictions of the pilot: Qwen3-235B-A22B on 4 x Mac mini M5 Pro 64 GB, one")
    print(f"# request, {PROMPT} prompt and {STEPS} further tokens. as_run: the simulator with the")
    print(
        "# listed delay (s) and rate (byte/s). low and high: the ends of the link's published range,"
    )
    print(f"# devices as billed or {SLOW} times slower, {REPEATED[0]} to {REPEATED[2]} times the")
    print("# operator starts repeated; for llama.cpp 4.6 to 2 ms per message.")
    print("link,delay_s,rate_Bps,exchange,way,first_token_s,time_per_token_s,token_s,low,high,"
          "device_s,delay_part_s,transfer_part_s")  # fmt: skip
    dev = M.device(name)
    for title in PILOT:
        link, worst, best = CASES[title].values()
        for way, added in (("chain", (0, 0, 0)), ("chain llama.cpp", (3e-3, 4.6e-3, 2e-3))):
            t = [chain(m, dev, p, x, context=CONTEXT, slow=s, added=a)
                 for x, s, a in zip((link, worst, best), (1, SLOW, 1), added, strict=True)]  # fmt: skip
            first = chain(m, dev, p, link, seq=PROMPT, context=PROMPT, added=added[0])[0]
            row(title, link, way, first, t)
        t = [tensor(m, dev, p, x, context=CONTEXT, slow=s, repeated=r) for x, s, r in
             ((link, 1, 1), (worst, SLOW, REPEATED[2]), (best, 1, REPEATED[0]))]  # fmt: skip
        first = tensor(m, dev, p, link, seq=PROMPT, context=PROMPT)[0]
        row(title, link, "tensor split", first, t)
        if link.exchange == "ring":  # what a program with one round for each sum would reach
            one = replace(link, exchange="direct")
            t = [tensor(m, dev, p, one, context=CONTEXT)] * 3
            first = tensor(m, dev, p, one, seq=PROMPT, context=PROMPT)[0]
            row(title, one, "tensor split in one round (no known program)", first, t)


def row(title, link, way, first, t):
    how = link.exchange if way.startswith("tensor") else ""
    cells = [first, t[0][0], *(1 / x[0] for x in t), *t[0][1:]]
    print(",".join([title, f"{link.delay:.4g}", f"{link.rate:.4g}", how, way,
                    *(f"{x:.4g}" for x in cells)]))  # fmt: skip


# --------------------------------------------------------------------------------------
# Published speeds
# --------------------------------------------------------------------------------------

EIGHT = dict(bits=8.5, other_bits=8.5, output_bits=8.5)
TB5 = LINKS["tb5_rdma"]
# 3 of 4 layers have linear attention without a growing cache: a quarter of the context counts.
QWEN_35B = M.MoE(40, 2048, 16, 256, 2, 256, 8, 512, 8.5, 8.5, 1, vocab=248320, output_bits=8.5)
M4_PAIR = {  # arXiv 2609.19169, table 4: MLX 1 and 2, exo 1 and 2, llama.cpp 1 and 2 (chain)
    512: (49.3, 63.3, 66.8, 87.0, 40.0, 32.4),
    4096: (48.0, 62.7, 63.9, 85.1, 39.0, 31.2),
    16384: (43.7, 57.7, 57.0, 78.3, 35.7, 29.9),
}


def published():
    m, dev = replace(QWEN, **EIGHT), M.ULTRA
    print("Qwen3-235B, 8 bits, M3 Ultra, exo, Thunderbolt 5 with direct memory access; nothing"
          " fitted; ms per token, predicted / published")  # fmt: skip
    for p, rate in ((1, 19.5), (2, 26.2), (4, 31.9)):
        t, work, delay, sent = tensor(m, dev, p, TB5, context=64)
        line = f"  {p}: {t * 1e3:.1f} / {1e3 / rate:.1f} = {t * rate:.2f}; device {work * 1e3:.1f}"
        line += f", delay {delay * 1e3:.1f}, transfer {sent * 1e3:.1f}"
        if p > 1:
            ends = [(1 / rate - x) / (2 * m.layers) * 1e6 for x in (work, 1 / 19.5 / p)]
            line += f"; per exchange {ends[0]:.0f} us, {ends[1]:.0f} us if nothing is repeated"
        print(line)
    print("Qwen3.5-35B-A3B, 8 bits, two M4 Pro, same link: times the speed of one, predicted with"
          " 1.2, 1 and 0.4 times the starts repeated / published MLX, exo")  # fmt: skip
    m, dev = QWEN_35B, M.M4_PRO
    fixed = m.output_bytes / dev.mem_Bps
    for length, x in M4_PAIR.items():
        one = tensor(m, dev, 1, TB5, context=length // 4)[0]
        two = [tensor(m, dev, 2, TB5, context=length // 4, repeated=r) for r in REPEATED[::-1]]
        away = sum(two[1][2:])
        starts = [(2 * (1 / b - away) - 1 / a - fixed) / (m.layers * C.OPS * dev.launch_s)
                  for a, b in (x[:2], x[2:4])]  # fmt: skip
        print(f"  {length}: " + ", ".join(f"{one / t[0]:.2f}" for t in two)
              + f" / {x[1] / x[0]:.2f}, {x[3] / x[2]:.2f}; one computer {1 / one:.1f} / {x[0]},"
              f" {x[2]} token/s; starts repeated {starts[0]:.2f}, {starts[1]:.2f} times;"
              f" llama.cpp chain {(1 / x[5] - 1 / x[4]) / 2 * 1e3:.1f} ms per message")  # fmt: skip
    print("llama.cpp chain over TCP, ms per message on 2 and 4 computers")
    for label, rates in M.MORE_MACHINES.items():
        hops = [f"{(1 / x - 1 / rates[1]) / n * 1e3:.1f}" for n, x in rates.items() if n > 1]
        print(f"  {label}: {', '.join(hops)}")


# --------------------------------------------------------------------------------------
# Maps: delay x rate, both splits run by the same program
# --------------------------------------------------------------------------------------


def log_grid(low, high, n):
    return [low * (high / low) ** (i / (n - 1)) for i in range(n)]


def bisect_rate(ok, low=1e5, high=1e12):
    """Smallest rate for which the monotone ``ok`` holds, or None."""
    if not ok(high):
        return None
    if ok(low):
        return low
    for _ in range(50):
        mid = math.sqrt(low * high)
        low, high = (low, mid) if ok(mid) else (mid, high)
    return high


def polylines(xs, rates, top):
    """Runs of neighbouring points inside the map."""
    lines, run = [], []
    for x, r in zip(xs, rates, strict=True):
        if r is None or not 1.25e6 <= r <= top:
            lines, run = lines + ([run] if len(run) > 1 else []), []
        else:
            run.append([float(f"{x:.4g}"), float(f"{r:.4g}")])
    return lines + ([run] if len(run) > 1 else [])


def map_data(m, name, p, users):
    """One map in the format agreed with the page. ``layers`` is the chain, ``tensor`` the
    tensor split, on a switch and with the faster of ring and direct exchange."""
    dev, top = M.device(name), 100 * GBIT

    def layers(link):
        if users == 1:
            return chain(m, dev, p, link, context=CONTEXT)[0]
        return many_chain(m, dev, p, link)[0]

    # The devices' part of a tensor split does not depend on the link: calculate it once.
    key = dict(context=CONTEXT) if users == 1 else dict(context=LONG, batch=users)
    work = {how: tensor_device(m, dev, p, seq=1, exchange=how, **key) for how in ("ring", "direct")}

    def divided(link):
        ways = work if link.exchange == "best" else (link.exchange,)
        size = users * m.hidden * M.ACT
        return min(work[how] + 2 * m.layers * sum(exchange_s(link, p, size, how)) for how in ways)

    ways = {"layers": layers, "tensor": divided}
    xs, ys = log_grid(1e-6, 0.1, 60), log_grid(1.25e6, top, 40)
    out = {
        "devices": f"{p} x {name}", "users": users,
        "grid": {"x": [float(f"{x:.4g}") for x in xs], "y": [float(f"{y:.4g}") for y in ys]},
        "basis": "calculated",
        "command": "uv run python docs/theory/home_links.py --map FILE",
        "assumptions": "Both ways to share are run by the same program, whose delay is part of the"
        " horizontal axis. Computers on a switch. Device speeds as billed by the simulator."
        + (f" {users} people at once, {LONG} tokens of context each, no prompts." if users > 1
           else f" One request, {CONTEXT} tokens of context."),
    }  # fmt: skip
    for key_, f in ways.items():
        out["grid"][key_] = [[float(f"{1 / f(Link(x, y)):.3g}") for x in xs] for y in ys]
    fine = log_grid(1e-6, 0.1, 121)

    def boundary(ok):
        low, high = 1e-6, 0.1
        near = []
        if ok(Link(low, top)) and not ok(Link(high, top)):
            for _ in range(50):  # the delay at which even the fastest link is not enough
                mid = math.sqrt(low * high)
                low, high = (mid, high) if ok(Link(mid, top)) else (low, mid)
            near = [low * (1 - 2**-k) for k in range(4, 24)] + [low]
        at = sorted({*fine, *near})
        return polylines(
            at, [bisect_rate(lambda r, x=x: ok(Link(x, r)), 1e5, top) for x in at], top
        )

    lines = {}
    for title, speed in (("conversation", 5), ("lowest_usable", 1)):
        lines[title] = boundary(lambda k, u=speed: min(f(k) for f in ways.values()) <= 1 / u)
    lines["split_change"] = boundary(lambda k: divided(k) <= layers(k))
    for key_, f in ways.items():
        lines[f"{key_}_faster_below_5_percent"] = boundary(
            lambda k, f=f: f(k) <= 1.05 * f(replace(k, rate=math.inf))
        )
    out["boundaries"] = [{"key": k, "points": v} for k, v in lines.items()]
    out["boundaries"][0]["threshold"], out["boundaries"][1]["threshold"] = 5, 1
    points = []
    for title in usable(name, p):
        link = LINKS[title]
        a, b = 1 / layers(link), 1 / divided(link)
        drawn = replace(link, medium="port", full=True, exchange="best")
        points.append({
            "link": title, "x": link.delay, "y": link.rate,
            "layers": round(a, 2), "tensor": round(b, 2),
            # the colour under the point says something else than its own speeds
            "wrong_colour": (b > a) != (divided(drawn) < layers(drawn))
            or (max(a, b) >= 5) != (min(divided(drawn), layers(drawn)) <= 0.2),
        })  # fmt: skip
    out["points"] = points
    return out


def maps(path):
    jobs = [(QWEN, name, p, n) for name, p in GROUPS for n in (1, USERS)]
    with ProcessPoolExecutor(8) as pool:
        data = list(pool.map(map_data, *zip(*jobs, strict=True)))
    Path(path).write_text(json.dumps(data, separators=(",", ":")) + "\n")
    for d in data:
        print(d["devices"], d["users"], "people")
        for b in d["boundaries"]:
            ends = [f"{x[0]:.3g} s {x[1] / GBIT:.3g} Gbit/s"
                    for line in b["points"] for x in (line[0], line[-1])]  # fmt: skip
            print(f"  {b['key']}: {', '.join(ends) or 'outside the map'}")
        print("  wrong colour:", [x["link"] for x in d["points"] if x["wrong_colour"]])


# --------------------------------------------------------------------------------------
# Whole requests shared between homes that each hold the whole model
# --------------------------------------------------------------------------------------


def erlang_wait(servers, load):
    """Chance that a request waits, M/M/c."""
    if load >= servers:
        return 1.0
    b = 1.0
    for k in range(1, servers + 1):
        b = load * b / (k + load * b)
    return b / (1 - load / servers * (1 - b))


def homes():
    m, name, p, prompt, answer, trip = QWEN, U.PRO, 4, 1000, 500, 0.06
    price, usd = 0.584, 2699
    dev, context = M.device(name), prompt + answer // 2
    print(f"{p} x {name} in each home hold all of Qwen3-235B; {prompt} tokens in, {answer} out;"
          f" internet {trip / 2 * 1e3:.0f} ms one way")  # fmt: skip
    link = LINKS["tb5_rdma"]
    wired, far = LINKS["eth10"], LINKS["internet"]
    for title, f, k in (("at home, tensor split", tensor, link), ("at home, chain", chain, wired),
                        ("chain across four homes", chain, far)):  # fmt: skip
        first = f(m, dev, p, k, seq=prompt, context=prompt)[0]
        step = f(m, dev, p, k, context=context)[0]
        whole = first + (answer - 1) * step
        slow = [
            f(m, dev, p, k, context=c, seq=q, slow=SLOW)[0]
            for c, q in ((prompt, prompt), (context, 1))
        ]
        slow = f"; devices 1.5 times slower {1 / slow[1]:.1f} token/s, {slow[0] + (answer - 1) * slow[1]:.1f} s"
        more = f"; asked from another home {whole + trip:.2f} s" if k is not far else ""
        print(f"  {title}: first token {first:.2f} s, {1 / step:.1f} token/s, answer {whole:.1f} s"
              f"{more}{slow}")  # fmt: skip
        if f is tensor:
            busy = whole
    print(" one home, tensor split: people served at once, token/s of each and in total, kWh per"
          " million tokens, electricity USD, years until the computers have saved their price")  # fmt: skip
    for n, slow in [(n, x) for x in (1.0, SLOW) for n in (1, 2, 4, 8, 16, 36, 64)]:
        step = tensor(m, dev, p, link, context=context, batch=n, slow=slow)[0]
        first = tensor(m, dev, p, link, seq=prompt, context=prompt, batch=n, slow=slow)[0]
        rate = n * answer / (first + (answer - 1) * step)
        kwh = U.electricity(rate, p * U.WATTS[name])
        cost = kwh * U.KWH_USD
        years = p * usd / ((price - cost) * rate * 3.156e7 / 1e6) if cost < price else math.inf
        print(
            f"  {n:3d}, devices x {slow}: {1 / step:5.1f} {rate:6.1f} {kwh:5.2f} {cost:5.3f} {years:6.1f}"
        )
    print(f" waiting for a free home, one request at a time ({busy:.1f} s each), random arrivals:")
    for c in (1, 2, 5, 10, 20):
        cells = []
        for u in (0.05, 0.3, 0.6, 0.8):
            pw = erlang_wait(c, c * u)
            cells.append(f"busy {u:.0%}: {pw:7.2%} wait, mean {pw * busy / (c * (1 - u)):6.2f} s")
        print(f"  {c:2d} homes: " + "; ".join(cells))


# --------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------


def check():
    free = Link(0.0, math.inf)

    for name, p in GROUPS:
        dev = M.device(name)
        for m in (QWEN, LLAMA, M.DEEPSEEK):
            for seq, batch in ((1, 1), (1, 36), (256, 1)):
                key = dict(seq=seq, context=300, batch=batch)
                whole = M.seconds(M.stage(m, dev, range(m.layers), **key))
                one = tensor_device(m, dev, 1, **key)
                # one operator for all layers takes the larger sum, many the sum of larger ones
                assert whole * (1 - 1e-9) <= one <= whole * 1.25, (name, m, key, one / whole)
                assert math.isclose(chain(m, dev, p, free, **key)[0], whole, rel_tol=0.02)
                t, work, delay, sent = tensor(m, dev, p, free, **key)
                assert delay == sent == 0 and one / p < work < one
                assert tensor(m, dev, 1, TB5, **key)[2:] == (0, 0)
    a = 8192
    slow = Link(1.0, 1.0)
    for p in (2, 3, 4):
        ring, direct = exchange_s(slow, p, a, "ring"), exchange_s(slow, p, a, "direct")
        assert ring == (2 * (p - 1), 2 * (p - 1) * a / p) and direct == (1, (p - 1) * a)
        # a switch: parts sent directly carry the same bytes as a ring, in two rounds
        big = p * WHOLE_BYTES
        if p > 2:
            assert math.isclose(
                exchange_s(slow, p, big, "direct")[1], exchange_s(slow, p, big, "ring")[1]
            )
        air = replace(slow, medium="air")
        assert exchange_s(air, p, a, "ring")[1] == p * ring[1]
    print("checks passed")


if __name__ == "__main__":
    if "--pilot" not in sys.argv:
        check()
    if "--check" in sys.argv:
        pass
    elif "--published" in sys.argv:
        published()
    elif "--map" in sys.argv:
        maps(sys.argv[sys.argv.index("--map") + 1])
    elif "--homes" in sys.argv:
        homes()
    elif "--pilot" in sys.argv:
        pilot()
    else:
        table()
