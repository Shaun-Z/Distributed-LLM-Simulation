"""Computers in one home: one description for every kind of link, and the time per token of a
model split into runs of layers (chain) or with every layer divided (tensor split);
predictions.md, section 19. Standard library only, billing as in moe.py.

    uv run python docs/theory/home_links.py              # analysis: every link, both splits
    uv run python docs/theory/home_links.py --published  # the formulas against published speeds
    uv run python docs/theory/home_links.py --pilot      # locked table for the first runs
    uv run python docs/theory/home_links.py --map FILE   # delay x rate maps, as JSON
    uv run python docs/theory/home_links.py --full       # the full set, many requests too
    uv run python docs/theory/home_links.py --extra      # what the full set lacked or got wrong
    uv run python docs/theory/home_links.py --corrected  # Wi-Fi rows, corrected after the runs
    uv run python docs/theory/home_links.py --groups     # 36 requests in fewer, larger groups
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


def exchange_s(link, p, size, how, overlap=False):
    """(delay, transfer) of adding up a vector of ``size`` bytes held by each of ``p``.
    ``overlap``: in the air, a computer starts its next round while others still send, so the
    delay is hidden behind their messages. The locked tables were made without it."""
    if p == 1:
        return 0.0, 0.0
    both = 1 if link.full else 2
    if how == "ring":  # each sends size / p to the next, 2 (p - 1) times
        rounds, sent = 2 * (p - 1), size / p
        # on cables a direction is used once, except between two computers
        busy = {"port": both, "cable": both if p == 2 else 1, "air": p}[link.medium]
        if overlap and link.medium == "air":
            one = sent / link.rate
            return rounds * link.delay, rounds * (max(p * one, one + link.delay) - link.delay)
    else:  # each sends to every other at the same time
        rounds, sent = (1, size) if p == 2 or size < WHOLE_BYTES else (2, size / p)
        busy = {"port": both * (p - 1), "cable": both, "air": p * (p - 1)}[link.medium]
    return rounds * link.delay, rounds * busy * sent / link.rate


def tensor(m, dev, p, link, *, seq=1, context, batch=1, slow=1.0, repeated=1.0, overlap=False):
    """(seconds of a step, device, delay, transfer) with every layer divided."""
    size, found = seq * batch * m.hidden * M.ACT, []
    for how in ("direct", "ring") if link.exchange == "best" else (link.exchange,):
        work = slow * tensor_device(
            m, dev, p, seq=seq, context=context, batch=batch, exchange=how, repeated=repeated
        )
        delay, sent = (2 * m.layers * x for x in exchange_s(link, p, size, how, overlap))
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
LINK_ROWS = {x["id"]: x for x in CATALOGUE["links"]}


def software(program, title, machines=None):
    """The catalogue's delay of a program on a link: (values, wire included), or None."""
    for x in CATALOGUE["software_delay"]:
        if x["program"] == program and title in x["links"] and machines in (None, x["machines"]):
            return x["software_delay_s"], x["includes_wire_delay"]
    return None


# What MLX adds to the wire delay of a network connection: 210.9 us measured with it
# (arXiv 2609.18066, table 4) less the 150 us of the wire.
PROGRAM = software("mlx", "eth10")[0]["main"]
LLAMA_ROWS = {k: software("llama.cpp", "eth1", k)[0] for k in ("Macs", "other")}
LLAMA_CPP = {U.PRO: LLAMA_ROWS["Macs"]["main"]}  # per message; other machines C.SOFTWARE_S


def llama_extra(name, case="main"):
    """Seconds that a message of llama.cpp takes longer than one of MLX over the same network:
    its own delay replaces MLX's part, which the links here contain."""
    row = LLAMA_ROWS["Macs" if name in LLAMA_CPP else "other"]
    return row[{"main": "main", "worst": "high", "best": "low"}[case]] - PROGRAM


def link_of(entry, case="main"):
    """Link of a catalogue entry with the delay of a program that can do both splits; ``case``
    "worst" or "best" takes the ends of the ranges. Direct memory access: MLX's measured
    figure, wire included, or the wire and an assumed program ("what_if") where MLX does not
    run. TCP: the wire, with its range, and MLX's part. MLX's part has no range there: the wire
    alone, 40 us, would be far below what was measured even if that was a round trip."""
    delay_key, rate_key = {
        "main": ("main", "main"),
        "worst": ("high", "low"),
        "best": ("low", "high"),
    }[case]
    wire, direct = entry["wire_delay_s"][delay_key], entry["id"].endswith("_rdma")
    if direct:
        values, included = software("mlx", entry["id"]) or software("what_if", entry["id"])
        delay = values[delay_key] + (0 if included else wire)
    else:
        delay = wire + PROGRAM
    return Link(delay, entry["rate_send_Bps"][rate_key], entry["medium"], entry["duplex"] == "full",
                "direct" if direct else "ring")  # fmt: skip


NAMES = {k: x["short_name"] for k, x in LINK_ROWS.items()}
CASES = {k: {c: link_of(x, c) for c in ("main", "worst", "best")} for k, x in LINK_ROWS.items()}
LINKS = {k: v["main"] for k, v in CASES.items()}
MOST = {k: x["most_computers"] or 16 for k, x in LINK_ROWS.items()}
ETHERNET = ("internet", "eth1", "eth2_5", "eth10")
HAS = {
    U.PRO: ("internet", "wifi7", "eth1", "eth2_5", "usb3_10", "eth10", "tb5_tcp", "tb5_rdma"),
    U.STRIX: ("internet", "wifi6", "usb2", "eth1", "eth2_5", "eth10", "usb4_tcp", "usb4_rdma",
              "card_rdma"),
    U.R4090: ("internet", "eth1", "eth2_5", "eth10", "eth25", "card_rdma"),
    U.R5090: ("internet", "eth1", "eth2_5", "eth10", "eth25", "card_rdma"),
}  # fmt: skip


def usable(name, p):
    return [k for k in HAS[name] if p <= MOST[k] and LINK_ROWS[k]["usable"]]


# Where the delay of MLX comes from: measured on Macs for two links; on the other Ethernet
# speeds the same wire; everything else, and every other machine, is assumed.
BASIS = {"tb5_rdma": "measured", "eth10": "measured", "eth1": "derived", "eth2_5": "derived"}


PILOT, PILOT_STEPS = ("eth1", "eth10", "tb5_tcp", "tb5_rdma"), 8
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
    ways = {"chain": 0.0}
    if link.exchange == "ring":  # llama.cpp has no direct memory access here
        ways["chain, llama.cpp"] = llama_extra(name)
    for way, added in ways.items():
        out[way] = (
            1 / chain(m, dev, p, link, added=added, **key)[0],
            1 / many_chain(m, dev, p, link, slow=slow, added=added)[0],
            chain(m, dev, p, link, seq=PROMPT, context=PROMPT, slow=slow, added=added)[0],
        )
    key.update(repeated=repeated, overlap=True)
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
                print(f"  {NAMES[title]:39s}" + " | ".join(
                    f"{way} {x[0]:5.1f} ({y[0]:5.1f}) {x[1]:5.2f} ({y[1]:5.2f}) {x[2]:6.2f}"
                    for (way, x), y in zip(a.items(), b.values(), strict=True)))  # fmt: skip


def pilot():
    m, name, p, context = QWEN, U.PRO, 4, PROMPT + PILOT_STEPS // 2
    print("# Locked predictions of the pilot: Qwen3-235B-A22B on 4 x Mac mini M5 Pro 64 GB, one")
    print(
        f"# request, {PROMPT} prompt and {PILOT_STEPS} further tokens. as_run: the simulator with the"
    )
    print(
        "# listed delay (s) and rate (byte/s). low and high: the ends of the link's published range,"
    )
    print(f"# devices as billed or {SLOW} times slower, {REPEATED[0]} to {REPEATED[2]} times the")
    print(
        "# operator starts repeated; for llama.cpp 4.6 to 2 ms per message, and no direct memory access."
    )
    print("link,delay_s,rate_Bps,exchange,way,first_token_s,time_per_token_s,token_s,low,high,"
          "device_s,delay_part_s,transfer_part_s")  # fmt: skip
    dev = M.device(name)
    for title in PILOT:
        link, worst, best = CASES[title].values()
        ways = {"chain": (0, 0, 0)}
        if link.exchange == "ring":
            ways["chain llama.cpp"] = [llama_extra(name, c) for c in CASES[title]]
        for way, added in ways.items():
            t = [chain(m, dev, p, x, context=context, slow=s, added=a)
                 for x, s, a in zip((link, worst, best), (1, SLOW, 1), added, strict=True)]  # fmt: skip
            first = chain(m, dev, p, link, seq=PROMPT, context=PROMPT, added=added[0])[0]
            row(title, link, way, first, t)
        t = [tensor(m, dev, p, x, context=context, slow=s, repeated=r) for x, s, r in
             ((link, 1, 1), (worst, SLOW, REPEATED[2]), (best, 1, REPEATED[0]))]  # fmt: skip
        first = tensor(m, dev, p, link, seq=PROMPT, context=PROMPT)[0]
        row(title, link, "tensor split", first, t)
        if link.exchange == "ring":  # what a program with one round for each sum would reach
            one = replace(link, exchange="direct")
            t = [tensor(m, dev, p, one, context=context)] * 3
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


NOTES = {
    True: "The two measured delays come from two Mac Studio M3 Ultra, not from Mac minis. The"
    " source does not say whether they are one way or a round trip.",
    False: "The left part of the map shows what a faster program would make possible. No message"
    " delay that short, with software included, has been measured on these computers.",
}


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
        return min(
            work[how] + 2 * m.layers * sum(exchange_s(link, p, size, how, True)) for how in ways
        )

    ways = {"layers": layers, "tensor": divided}
    xs, ys = log_grid(1e-6, 0.1, 60), log_grid(1.25e6, top, 40)
    out = {
        "devices": f"{p} x {name}", "users": users,
        "grid": {"x": [float(f"{x:.4g}") for x in xs], "y": [float(f"{y:.4g}") for y in ys]},
        "basis": "calculated",
        "command": "uv run python docs/theory/home_links.py --map FILE",
        "assumptions": "Both ways to share are run by the same program, whose delay is part of the"
        " horizontal axis. Areas and lines: every computer has one port on"
        " a switch. The marked USB4 and Thunderbolt links use a cable for each pair, Wi-Fi one"
        " shared channel; their own figures take that into account. Device speeds as billed by the simulator."
        + (f" {users} people at once, {LONG} tokens of context each, no prompts." if users > 1
           else f" One request, {CONTEXT} tokens of context."),
    }  # fmt: skip
    for key_, f in ways.items():
        out["grid"][key_] = [[float(f"{1 / f(Link(x, y)):.3g}") for x in xs] for y in ys]
    fine = log_grid(1e-6, 0.1, 121)

    def boundary(ok, envelope=False):
        low, high = 1e-6, 0.1
        near = []
        if ok(Link(low, top)) and not ok(Link(high, top)):
            for _ in range(50):  # the delay at which even the fastest link is not enough
                mid = math.sqrt(low * high)
                low, high = (mid, high) if ok(Link(mid, top)) else (low, mid)
            near = [low * (1 - 2**-k) for k in range(4, 24)] + [low]
        at = sorted({*fine, *near})
        rates = [bisect_rate(lambda r, x=x: ok(Link(x, r)), 1e5, top) for x in at]
        if envelope:
            # Requests come in whole groups, so the best grouping jumps with the delay and the
            # line with it. Draw the rate that is enough here and at every longer delay.
            for i in range(len(at) - 2, -1, -1):
                if rates[i] is not None:
                    rates[i] = None if rates[i + 1] is None else max(rates[i], rates[i + 1])
        return polylines(at, rates, top)

    lines = {}
    for title, speed in (("conversation", 5), ("lowest_usable", 1)):
        lines[title] = boundary(lambda k, u=speed: min(f(k) for f in ways.values()) <= 1 / u)
    lines["split_change"] = boundary(lambda k: divided(k) <= layers(k))
    for key_, f in ways.items():
        lines[f"{key_}_faster_below_5_percent"] = boundary(
            lambda k, f=f: f(k) <= 1.05 * f(replace(k, rate=math.inf)), envelope=True
        )
    out["boundaries"] = [{"key": k, "points": v} for k, v in lines.items()]
    out["boundaries"][0]["threshold"], out["boundaries"][1]["threshold"] = 5, 1
    out["note"] = NOTES[name == U.PRO]
    points = []
    for title in usable(name, p):
        link = LINKS[title]
        a, b = 1 / layers(link), 1 / divided(link)
        drawn = replace(link, medium="port", full=True, exchange="best")
        points.append({
            "link": title, "x": link.delay, "x_basis": BASIS.get(title, "assumed") if name == U.PRO else "assumed", "y": link.rate,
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
# The full set: whole runs of many requests with prompts, as in R5
# --------------------------------------------------------------------------------------

ASKED, ANSWER = 1000, 500  # prompt and output tokens of each of many requests
# (computers, group, links of the main case, links of the "what if" tensor split, largest load
# of R5 as groups x batch)
FULL = (
    (
        U.PRO,
        4,
        ("internet", "wifi7", "eth1", "eth2_5", "eth10", "tb5_tcp", "tb5_rdma"),
        (),
        (5, 55),
    ),
    (U.STRIX, 2, ("usb4_tcp",), ("usb4_tcp", "usb4_rdma", "card_rdma"), (5, 55)),
    (
        U.STRIX,
        4,
        ("internet", "wifi6", "eth1", "eth2_5", "eth10"),
        ("eth10", "card_rdma"),
        (12, 79),
    ),
    (U.R4090, 8, ("internet", "eth1", "eth2_5", "eth10"), ("eth10", "card_rdma"), (11, 13)),
    (U.R5090, 8, ("internet", "eth1", "eth2_5", "eth10"), ("eth10", "card_rdma"), (12, 26)),
)


def chain_run(name, p, link, added, groups, batch, slow):
    """(output token/s of the run, last first token, slowest user) of requests that are all
    there at the start, one message after the other on every port."""
    s = U.Split(name, p, slow=slow)
    if groups * batch > s.contexts(ASKED + ANSWER, ASKED):
        return None
    way = U.Net(link.delay, link.rate, added)
    t = s.burst(way, batch, groups, ASKED, ANSWER, in_turn=True, bus=U.BUS.get(name))
    user = min((len(x) - 1) / (x[-1] - x[0]) for x in t)
    return groups * batch * ANSWER / max(x[-1] for x in t), max(x[0] for x in t), user


def tensor_run(name, p, link, people, slow, **key):
    """The same for a tensor split with all requests in one batch."""
    m, dev = QWEN, M.device(name)
    first = tensor(m, dev, p, link, seq=ASKED, context=ASKED, batch=people, slow=slow[1], **key)[0]
    rest = (ANSWER - 1) * tensor(m, dev, p, link, context=LONG, batch=people, slow=slow[0], **key)[
        0
    ]
    return people * ANSWER / (first + rest), first, (ANSWER - 1) / rest


def small_group(name, p, link, added, slow, *, seq, context):
    """Seconds of one step of a chain of desktops whose cards are too small: some layers keep
    their experts in main memory, where the processor computes them (moe.machine_s)."""
    m, total = QWEN, p * (link.delay + added)
    for i, layers in enumerate(M.split(m, p)):
        moved, _ = M.place(m, name, layers)
        total += slow * sum(M.machine_s(m, name, layers, moved, seq=seq, context=context).values())
        if i < p - 1:  # from card to main memory, link, and onto the next card
            size = seq * m.hidden * M.ACT
            total += size / link.rate + 2 * size / U.BUS[name]
    return total


def full():
    print("# Predictions for the full set, Qwen3-235B-A22B, all links main values. one: one")
    print(f"# request, {PROMPT} prompt tokens, {STEPS} steps. many: {ASKED} prompt and {ANSWER}")
    print("# output tokens each, all there at the start; groups x batch. Devices as billed, then")
    print("# with the slower factors of R5 for generation and prompt. chain: delay as MLX;")
    print("# chain llama.cpp: 3 ms on Macs and 7 elsewhere on top of the wire. what if: a program")
    print("# with MLX's delay, which does not exist for these computers; for RTX without the time")
    print("# to bring each sum from the card to main memory and back, so an upper limit.")
    print("computers,link,way,load,token_s,first_token_s,run_total,"
          "token_s_slow,first_token_s_slow,run_total_slow")  # fmt: skip
    with ProcessPoolExecutor(len(FULL) + 1) as pool:
        rows = [*pool.map(group_rows, range(len(FULL))), pool.submit(small_rows).result()]
    print("\n".join(x for part in rows for x in part))


def tensor_fits(name, p, people):
    """Whether every computer of a tensor split can hold its part of the weights, the cache of
    ``people`` at the end of their answers and the activations of their prompts. A computer
    beyond the number of KV heads holds a copy of the cache of another."""
    m = QWEN
    weights = sum(m.stored_bytes(i) for i in range(m.layers)) + m.output_bytes
    weights = weights / p + (0 if name in C.CARDS else m.embedding_bytes)
    cache = 2 * m.layers * m.kv_width / min(p, m.kv_heads) * M.ACT * (ASKED + ANSWER)
    return weights + people * (cache + ASKED * m.hidden * M.ACT) <= M.device(name).mem_bytes


def extra():
    print("# Added to the predictions for the full set, after the pilot and before any run of the")
    print("# full set. Columns as there.")
    print("# 1. Two Strix Halo at 30 ms, which that table lacks.")
    print("# 2. Eight RTX desktops, every layer divided: the loads 1 x 143 and 1 x 312 of that")
    print("# table do not fit. Qwen3-235B has 4 KV heads, so eight computers hold the cache twice.")
    print(
        "# Here is the largest load that fits. The simulator refuses this split (eight computers,"
    )
    print("# 4 KV heads), so all its rows for RTX desktops are calculated only.")
    name, p, k, slow = U.STRIX, 2, "internet", U.SLOW[U.STRIX]
    cells = []
    for a, b in ((1, 1), slow):
        key = dict(added=llama_extra(name))
        x = chain(QWEN, M.device(name), p, LINKS[k], context=CONTEXT, slow=a, **key)[0]
        y = chain(QWEN, M.device(name), p, LINKS[k], seq=PROMPT, context=PROMPT, slow=b, **key)[0]
        cells.append((1 / x, y, math.nan))
    print(line(name, p, k, "chain llama.cpp", "1 x 1", cells))
    for g, b in ((9, 4), (5, 55)):
        runs = [chain_run(name, p, LINKS[k], llama_extra(name), g, b, f) for f in ((1, 1), slow)]
        cells = [(x[2], x[1], x[0]) for x in runs]
        print(line(name, p, k, "chain llama.cpp", f"{g} x {b}", cells))
    for name in (U.R4090, U.R5090):
        n = max(n for n in range(1, 400) if tensor_fits(name, 8, n))
        for k in ("eth10", "card_rdma"):
            runs = [tensor_run(name, 8, LINKS[k], n, f) for f in ((1, 1), U.SLOW[name])]
            cells = [(x[2], x[1], x[0]) for x in runs]
            print(line(name, 8, k, "what if tensor split", f"1 x {n}", cells))


def corrected():
    print("# Rows of the predictions for the full set that were wrong, corrected after the first")
    print("# runs showed it (first token 12.6 s instead of 16.8 s). Columns as there. Every layer")
    print("# divided, ring over Wi-Fi: the locked rows let all computers finish a round before the")
    print("# next one starts. In a ring a computer only waits for its neighbor, so the delay is")
    print("# hidden behind the messages of the others. Approximation, up to 1.7% too slow.")
    name, p, k = U.PRO, 4, "wifi7"
    for n in (1, 36, 275):
        cells = []
        for f in ((1, 1), U.SLOW[name]):
            if n == 1:
                key = dict(m=QWEN, dev=M.device(name), p=p, link=LINKS[k], overlap=True)
                x = tensor(context=CONTEXT, slow=f[0], **key)[0]
                y = tensor(seq=PROMPT, context=PROMPT, slow=f[1], **key)[0]
                cells.append((1 / x, y, math.nan))
            else:
                x = tensor_run(name, p, LINKS[k], n, f, overlap=True)
                cells.append((x[2], x[1], x[0]))
        print(line(name, p, k, "tensor split", f"1 x {n}", cells))


def electricity_usd(name, p, busy, seconds, tokens):
    """USD per million tokens as in R5: idle power all the time, load power while computing.
    ``busy``: computing seconds, summed over the computers."""
    joules = p * U.IDLE[name] * seconds + (U.WATTS[name] - U.IDLE[name]) * busy
    return joules / tokens / 3.6 * U.KWH_USD


def group_row(job):
    name, p, k, way, g, b = job
    dev, cells, n = M.device(name), [], g * b
    for f in ((1, 1), U.SLOW[name]):
        if way == "tensor split":
            total, first, user = tensor_run(name, p, LINKS[k], n, f, overlap=True)
            steps = [tensor_device(QWEN, dev, p, seq=q, context=c, batch=n, exchange=how)
                     for how in [LINKS[k].exchange] for q, c in ((ASKED, ASKED), (1, LONG))]  # fmt: skip
            busy = p * (f[1] * steps[0] + (ANSWER - 1) * f[0] * steps[1])
        else:
            added = llama_extra(name) if way == "chain llama.cpp" else 0.0
            total, first, user = chain_run(name, p, LINKS[k], added, g, b, f)
            steps = [sum(stage_s(QWEN, dev, p, q, c, b)) for q, c in ((ASKED, ASKED), (1, LONG))]
            busy = g * (f[1] * steps[0] + (ANSWER - 1) * f[0] * steps[1])
        tokens = n * ANSWER
        cells.append((user, first, total, electricity_usd(name, p, busy, tokens / total, tokens)))
    return line(name, p, k, way, f"{g} x {b}", cells)


def groups():
    print("# 36 requests at once with other groups x batch than 9 x 4 of the full set, which was")
    print(
        "# chosen for 30 ms. Written after the first runs of the full set and before any run with"
    )
    print("# these groups. Prompt, answer, columns and slower devices as there, and after each")
    print("# run_total the electricity in USD per million answer tokens, method of R5. The rows")
    print("# with 9 x 4 and the tensor split are for comparison.")
    jobs = []
    for name, p, links, shapes in (
        (U.PRO, 4, ("eth1", "eth2_5", "eth10", "tb5_tcp", "tb5_rdma"), ((9, 4), (6, 6), (4, 9))),
        (U.STRIX, 2, ("usb4_tcp",), ((9, 4), (4, 9), (2, 18))),
        (U.STRIX, 4, ("eth1", "eth2_5", "eth10"), ((9, 4), (6, 6), (4, 9))),
    ):
        for k in links:
            way = "chain llama.cpp" if LINKS[k].exchange == "ring" else "chain"
            jobs += [(name, p, k, way, g, b) for g, b in shapes]
    jobs.append((U.PRO, 4, "tb5_rdma", "tensor split", 1, 36))
    with ProcessPoolExecutor(8) as pool:
        print("\n".join(pool.map(group_row, jobs)))


def small_rows():
    out = []
    for name in (U.R4090, U.R5090):
        for k in ETHERNET:
            cells = []
            for a, b in ((1, 1), U.SLOW[name]):
                key = dict(p=4, link=LINKS[k], added=llama_extra(name))
                x = small_group(name, slow=a, seq=1, context=CONTEXT, **key)
                y = small_group(name, slow=b, seq=PROMPT, context=PROMPT, **key)
                cells.append((1 / x, y, math.nan))
            out.append(line(name, 4, k, "chain llama.cpp, experts in main memory", "1 x 1", cells))
    return out


def group_rows(index):
    out = []
    for name, p, links, what_if, largest in FULL[index : index + 1]:
        slow = U.SLOW[name]
        dev = M.device(name)
        for k in links:
            ways = [("chain llama.cpp", llama_extra(name))] if LINKS[k].exchange == "ring" else []
            ways += [("chain", 0.0)] if name == U.PRO else []
            for way, added in ways:
                cells = []
                for a, b in ((1, 1), slow):
                    x = chain(QWEN, dev, p, LINKS[k], context=CONTEXT, added=added, slow=a)[0]
                    y = chain(
                        QWEN, dev, p, LINKS[k], seq=PROMPT, context=PROMPT, added=added, slow=b
                    )
                    cells.append((1 / x, y[0], math.nan))
                out.append(line(name, p, k, way, "1 x 1", cells))
                for g, b in ((9, 4), largest):
                    runs = [chain_run(name, p, LINKS[k], added, g, b, f) for f in ((1, 1), slow)]
                    if None in runs:
                        out.append(line(name, p, k, way, f"{g} x {b} does not fit", []))
                        continue
                    out.append(
                        line(name, p, k, way, f"{g} x {b}", [(x[2], x[1], x[0]) for x in runs])
                    )
        for k in links if name == U.PRO else what_if:
            way = "tensor split" if name == U.PRO else "what if tensor split"
            cells = []
            for a, b in ((1, 1), slow):
                x = tensor(QWEN, dev, p, LINKS[k], context=CONTEXT, slow=a)[0]
                y = tensor(QWEN, dev, p, LINKS[k], seq=PROMPT, context=PROMPT, slow=b)[0]
                cells.append((1 / x, y, math.nan))
            out.append(line(name, p, k, way, "1 x 1", cells))
            for n in (36, largest[0] * largest[1]):
                runs = [tensor_run(name, p, LINKS[k], n, f) for f in ((1, 1), slow)]
                out.append(line(name, p, k, way, f"1 x {n}", [(x[2], x[1], x[0]) for x in runs]))
    return out


def line(name, p, link, way, load, cells):
    values = ["" if math.isnan(x) else f"{x:.4g}" for c in cells for x in c]
    return ",".join([f"{p} x {name}", link, way.replace(",", ";"), load, *values])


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
    # every other load of the full set fits
    for name, p, _, _, (g, b) in FULL:
        assert tensor_fits(name, p, 36) and tensor_fits(name, p, g * b) == (name not in C.CARDS)
    print("checks passed")


if __name__ == "__main__":
    if not {"--pilot", "--full", "--extra", "--corrected", "--groups"} & set(sys.argv):
        check()
    if "--check" in sys.argv:
        pass
    elif "--published" in sys.argv:
        published()
    elif "--map" in sys.argv:
        maps(sys.argv[sys.argv.index("--map") + 1])
    elif "--full" in sys.argv:
        full()
    elif "--groups" in sys.argv:
        groups()
    elif "--corrected" in sys.argv:
        corrected()
    elif "--extra" in sys.argv:
        extra()
    elif "--pilot" in sys.argv:
        pilot()
    else:
        table()
