"""Question R8: homes that run gpt-oss-120b, single requests and conversations. The simulation is
that of conversations.py; this file hands it other step times, memory, power and prices.

    uv run python docs/theory/lighter.py --numbers       # kept text, room, reading and writing
    uv run python docs/theory/lighter.py --speeds        # calculated against published speeds
    uv run python docs/theory/lighter.py --costs 16      # from which load cheaper than the API
    uv run python docs/theory/lighter.py --limits 24     # loads up to which 95% are served
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import all_problems as A  # noqa: E402
import conversations as V  # noqa: E402

ROWS = json.loads((A.ROOT / "experiments" / "lighter_times.json").read_text())["rows"]
ROWS += [r for r in A._ROWS if r["home"] == "mac_tb5"]  # Qwen3-235B, four M5 Pro
GIB = 2**30
# https://huggingface.co/openai/gpt-oss-120b/raw/main/config.json : 36 layers, 8 key/value heads
# of 64, 16 bits; every second layer keeps only the last 128 tokens.
KV_ALL = 36 * 2 * 8 * 64 * 2  # bytes per token if all layers keep everything, as in the engine
KV_HALF, KV_WINDOW = KV_ALL // 2, KV_ALL // 2 * 128  # per token, and once per conversation
# kind of home: (computers, GiB of memory usable on each, W busy, W idle)
HOMES = {
    "oss_mac2": (2, 56, 90, 6),
    "oss_mac4": (4, 56, 90, 6),
    "oss_m6_3": (3, 24, 50, 4),
    "oss_m6_4": (4, 24, 50, 4),
    "mac_tb5": (4, 56, 90, 6),
    "alone": (1, 60, 90, 6),
}
API = {"flex": (0.0296, 0.136), "standard": (0.037, 0.17)}  # USD per million tokens
CACHED = 0.019  # listed price of input that the provider still has


def weights(kind):
    """GiB on the fullest computer without any request (from a run with a prompt of 125 tokens,
    whose own memory is less than 0.02 GiB)."""
    if kind.startswith("alone"):  # its times were run with more memory than it has (message 1930)
        return 58.96  # from the first runs with 60 GiB
    row = next(r for r in ROWS if (r["home"], r["slow"], r["what"], r["batch"], r["tokens"])
               == (kind, False, "prompt", 1, 125))  # fmt: skip
    return row["peak_memory_share"] * HOMES[kind][1]


def room(kind, usable=None, kv=KV_ALL):
    """Tokens of kept text and of requests in progress that a home holds."""
    count, normal, *_ = HOMES[kind]
    return int(((usable or normal) - weights(kind)) * count * GIB / kv)


def hand_over(fast=16.0):
    A._ROWS, A.API, A.FAST = ROWS, API, fast
    A.WATT = {k: (busy, idle, n) for k, (n, _, busy, idle) in HOMES.items()}
    A.LOAD_S = {k: 11.8 * weights(k) / V.WEIGHTS for k in HOMES}  # as long for each GiB
    A.times.cache_clear()
    V.reading.cache_clear()


def numbers():
    print(f"kept text: {KV_ALL} bytes per token in all layers (engine); {KV_HALF} per token and"
          f" {KV_WINDOW} once per conversation with the window")  # fmt: skip
    for kind, (count, usable, *_) in HOMES.items():
        for gib in {56: (56, 48, 40, 36), 24: (24, 28)}[usable]:
            left = gib - weights(kind)
            cells = [f"{room(kind, gib, kv):,}" for kv in (KV_ALL, KV_HALF)] if left > 0 else ["-"]
            print(f"  {kind}: {weights(kind):.2f} GiB of weights on each of {count}, {gib} usable:"
                  f" room {' / '.join(cells)} tokens")  # fmt: skip
    for kind in HOMES:
        for slow in (False, True):
            fits = V.reading(kind, slow)
            for name, key, (c, a, b, points, e) in zip(
                ("seconds", "computing"), ("seconds", "busy_s"), fits, strict=True
            ):
                at = {r["tokens"]: r[key] for r in ROWS if (r["home"], r["slow"], r["what"],
                      r["batch"]) == (kind, slow, "prompt", 1)}  # fmt: skip
                worst = max(abs(1 - V.read_time((c, a, b, points, e), 0, n) / s)
                            for n, s in at.items())  # fmt: skip
                print(f"  {kind} {'slower' if slow else 'faster'} {name}: c {c:.5f} a {a:.4e}"
                      f" b {b:.4e} e {e:.4e} points {[(n, round(s, 5)) for n, s in points]};"
                      f" largest error at any length {100 * worst:.2f}%")  # fmt: skip


def homes_of(kind, level=1, slower=1.0, talk=None, target=5, **other):
    """A level of R7 with these homes. ``talk``: None for single requests, else the settings of
    conversations.py; ``slower``: factor on all times of the computers; ``target``: token/s that
    a home expects to give before it takes one more request, with the margin 1.2 of the study."""
    kind = kind if slower == 1 else changed(kind, slower, slower)  # with its electricity
    kinds = ((kind, False),) * 7 + ((kind, True),) * 3 if level else ((kind, False),)
    case = V.level(level) if talk else (A.together(level) if level else {"rule": 6.0, "on": 0.8})
    case = {k: v for k, v in case.items() if k != "prompt"} | {"kinds": kinds}
    case |= {"rule": 1.2 * target, "room": room(kind)}
    if talk:
        return case | talk | other
    return case | {"talks": "single", "next": "any", "longer": 1.0 if level else 0.5} | other


# How many times longer a step takes than calculated, by requests at once: the published runs of
# --speeds, from 16 requests on from one page about another model on an older computer.
SHAPES = {
    # The main speeds of decision 1916: straight lines between these, the last one above 64.
    "likely": {1: 1.35, 8: 1.35, 16: 1.6, 32: 2.0, 64: 2.9, 128: 2.9},
    "not above 1.6": {1: 1.35, 8: 1.35, 16: 1.6, 128: 1.6},
    # Decision after message 1919: published single requests are 1.08 to 1.19 times slower.
    "likely Qwen": {1: 1.15, 8: 1.15, 16: 1.35, 32: 1.7, 64: 2.5, 128: 2.5},
    "to 5.4": {1: 1.35, 8: 1.35, 16: 1.6, 32: 2.0, 64: 2.9, 128: 5.4},
}


def changed(kind, write, read):
    """A kind of home whose steps take ``write`` times as long (or as in SHAPES) and prompts
    ``read`` times."""
    name = f"{kind}, steps x {write}, prompts x {read}"
    if name not in HOMES:
        HOMES[name] = HOMES[kind]
        for r in [r for r in ROWS if r["home"] == kind]:
            f = A.line(sorted(SHAPES[write].items()), r["batch"]) if write in SHAPES else write
            f = read if r["what"] == "prompt" else f
            ROWS.append(r | {"home": name, "seconds": r["seconds"] * f, "busy_s": r["busy_s"] * f})
    return name


def limits(cases, near, seeds, target, need=("good", "fast")):
    """Loads up to which 95% get their first word in 30 s and ``target`` token/s."""
    hand_over(float(target))
    first = {(k, round(x * f, 1)): (c, round(x * f, 1)) for k, c in cases.items()
             for x in (near[k],) for f in (0.12, 0.25, 0.4, 0.6, 0.8, 1, 1.3, 1.7)}  # fmt: skip
    done = V.run(first, seeds, 1)
    for k in cases:
        at = {x: done[k, x] for kk, x in sorted(first, key=lambda t: t[1]) if kk == k}
        cells = " ".join(f"{x:g}: {100 * v['fast']:.1f}" for x, v in at.items())
        print(f"{target} token/s | {k} | up to {A.upper(at, 'fast')} | {cells} | late"
              f" {100 * at[max(at)]['slow_first']:.0f} at the end", flush=True)  # fmt: skip


SAME, ANY = V.MAIN | {"next": "same"}, V.MAIN | {"next": "any"}


def costs(seeds, kinds=HOMES, slower=1.0, target=5):
    """From which load (requests an hour for each home, mean of the day) the electricity costs
    less than the standard price of the API: without its lower price for repeated text, and with
    that price for all repeated text."""
    texts = {}
    for name, talk in (("single", None), ("conversations", V.MAIN)):
        rows = [x for c in V.source(*(("single", 1.0) if not talk else
                ("chat", talk["longer"], talk["answer"]))) for x in V._sent(c, None)]  # fmt: skip
        texts[name] = [sum(x) / len(rows) for x in zip(*rows, strict=True)]
    loads = (5, 20, 60, 150, 300)
    cases = {}
    for kind in kinds:
        for name, talk in (("single", None), ("any home", ANY), ("same home", SAME)):
            cases[kind, name] = homes_of(kind, 1, slower, talk, target)
    hand_over(A.FAST)
    done = V.run({(k, x): (c, x) for k, c in cases.items() for x in loads}, seeds, 1)
    for (kind, name), _ in cases.items():
        sent, again, wrote = texts["single" if name == "single" else "conversations"]
        watts = HOMES[kind][0] * HOMES[kind][3] * 0.74 + 1
        idle = watts / 1000 * A.USD_PER_KWH / wrote * 1e6
        points = [(x * A.PEAK, done[(kind, name), x]["usd"]) for x in loads]
        full, part = API["standard"][1], API["standard"][0]
        cells = []
        for api in (full + part * sent / wrote,
                    full + (part * (sent - again) + CACHED * again) / wrote):  # fmt: skip
            load = next((x / 2 for x in range(2, 2000)
                         if idle / (x / 2) + A.added_usd(x / 2, points) < api), None)  # fmt: skip
            cells.append(f"{api:.3f} USD/M from {load and round(load)}")
        print(f"{kind}, {name}: read {sent:.0f} (again {again:.0f}), wrote {wrote:.0f}; idle"
              f" {idle:.1f}/load, added {', '.join(f'{x:g}: {u:.3f}' for x, u in points)};"
              f" {' | with 0.019: '.join(cells)}", flush=True)  # fmt: skip


def published():
    """Calculated by the formulas of moe.py, which the engine follows, over published token/s of
    one computer, by requests at once."""
    import calibration as C
    import moe as M

    pro = C.device("Mac mini M5 Pro 64 GB")
    top = M.apple(119.92, 37.11, 3219.99)  # M5 Max, 40 cores; C.APPLE
    old = M.apple(65.95, 24.65, 671.31)  # M2 Max, 38 cores; C.APPLE
    # Qwen3.6-35B-A3B, 5 bits; its layers with linear attention are taken as normal ones (APPROX)
    mixed = M.MoE(40, 2048, 16, 256, 2, 256, 8, 512, 5.5, 5.5, 1, vocab=248320, output_bits=6.5)
    page = "https://omlx.ai/benchmarks/performance/"
    for name, model, device, context, rates, source in (
        ("gpt-oss-20b, M5 Pro 64 GB", M.OSS_20, pro, 1100, {1: 72.7, 2: 106.6, 4: 128.4},
         page + "rvn43mim"),
        ("gpt-oss-20b, M5 Pro 24 GB", M.OSS_20, pro, 1100, {1: 80.8, 2: 109.4}, page + "8gs1hokm"),
        ("gpt-oss-120b, M5 Max", M.OSS_120, top, 1100, {1: 84.7, 2: 119.5, 4: 154.2},
         "https://omlx.ai/benchmarks/dvl1gurs"),
        ("gpt-oss-120b, M5 Max, newer software", M.OSS_120, top, 1100,
         {1: 85.9, 2: 126.3, 4: 170.6}, page + "di5d9pub"),
        ("gpt-oss-120b, M2 Ultra", M.OSS_120, M.M2_ULTRA, 100, {1: 79.48, 2: 112.08, 4: 147.27},
         "https://github.com/ggml-org/llama.cpp/discussions/15396"),
        ("Qwen3.6-35B-A3B, M2 Max", mixed, old, 300, {1: 90.6, 2: 123, 4: 174, 8: 243, 16: 287,
         32: 317, 64: 324, 128: 298}, "https://runsilica.com/"),
    ):  # fmt: skip
        cells = []
        for b, rate in rates.items():
            t = M.seconds(M.stage(model, device, range(model.layers), seq=1, context=context,
                                  batch=b))  # fmt: skip
            cells.append(f"{b}: {b / t:.0f}/{rate:.0f} = {b / t / rate:.2f}")
        print(f"{name}: {', '.join(cells)}  {source}")
    for name, model, device, rates in (
        ("gpt-oss-20b, M5 Pro", M.OSS_20, pro, {4000: (2578, 2615)}),
        ("gpt-oss-120b, M5 Max", M.OSS_120, top, {4000: (1618, 3794), 8000: (1658,), 16000: (1538,),
         32000: (1213,)}),
    ):  # fmt: skip
        for n, some in rates.items():
            parts = M.stage(model, device, range(model.layers), seq=n, context=n)
            mine = n / M.seconds(parts) / 1.7
            print(f"{name}, prompt of {n}: {mine:.0f} with the factor 1.7, published {some}")


# --------------------------------------------------------------------------------------
# The case list of experimenter's message 1918, with the speeds and the rule of decision 1916
# --------------------------------------------------------------------------------------

GROUPS = {  # name: (kind of home, room in tokens, highest load looked at)
    "A": ("oss_mac2", 289_583, 420),
    "B": ("oss_mac4", 1_421_283, 1000),
    "C": ("oss_m6_3", 181_440, 160),
    "A36": ("oss_mac2", 173_074, 420),
    "Awin": ("oss_mac2", 579_166, 420),
    "Qwen": ("mac_tb5", V.ROOM[56], 220),
    "D": ("alone", 15_207, 120),
}
LEVELS = ("none", "usual", "fewer")
SPEEDS = {"engine": 1.0, "likely": "likely", "1.6": 1.6, "2.2": 2.2}


QWEN_API = (0.09, 0.018, 0.55)  # standard; repeated input at 0.2 of the price (assumed)


def listed(speed, target):
    """{name: case} of one speed of the computers and one limit."""
    out = {}

    def add(group, what, level, decline=False):
        kind, space, _ = GROUPS[group]
        talk = {"same": SAME, "any": ANY, "single": None}[what]
        if speed != "engine":
            slower = SPEEDS[speed]
            if group == "Qwen":
                slower = "likely Qwen"
            kind = changed(kind, slower, slower if isinstance(slower, float) else 1.0)
        case = homes_of(kind, level, 1.0, talk, target, room=space)
        name = f"{group} {what} {LEVELS[level]}{' declines' if decline else ''}"
        out[name] = case | ({"alone": target} if decline else {})

    if speed == "2.2":
        add("A", "same", 1)
        add("B", "same", 1)
    else:
        for group in "ABC":
            for what in ("same", "any"):
                for level in range(3):
                    add(group, what, level)
            add(group, "single", 1)
        if speed != "likely":
            add("A36", "same", 1)
        if speed == "engine":
            add("Awin", "same", 1)
    if speed in ("engine", "likely") and target < 50:
        add("Qwen", "same", 1)
    if speed == "likely":  # 360 tokens of reasoning before each answer, not sent again
        for group in "AB":
            add(group, "same", 1)
            out[f"{group} same usual reasoning"] = out[f"{group} same usual"] | {
                "thinking": 360, "answers": False}  # fmt: skip
    if target == 50:
        for group in "AB":
            for what in ("same", "single") if speed != "2.2" else ("same",):
                add(group, what, 1, True)
            if speed == "likely":
                out[f"{group} same usual reasoning declines"] = out[
                    f"{group} same usual reasoning"
                ] | {"alone": target}
    return out


def lower(name, case, points):
    """Load from which electricity costs less than the API: with the listed price of repeated
    text, and without it. ``points``: (requests in the hour, added USD per million tokens)."""
    talk = case.get("talks") != "single"
    texts = V.source("chat", **V.MAIN) if talk else V.source("single", case["longer"])
    rows = [x for c in texts for x in V._sent(c, None)]
    sent, again, wrote = (sum(x) / len(rows) for x in zip(*rows, strict=True))
    wrote += case.get("thinking", 0)
    count, _, _, idle = HOMES[case["kinds"][0][0]]
    on = (18 * V.ON_OTHER_HOURS[LEVELS.index(name.split()[2])] + 6 * case["on"]) / 24
    idle = (count * idle * on + 1) / 1000 * A.USD_PER_KWH / wrote * 1e6
    price, less, full = (API["standard"][0], CACHED, API["standard"][1])
    if name.startswith("Qwen"):
        price, less, full = QWEN_API
    out = []
    for api in (full + (price * (sent - again) + less * again) / wrote,
                full + price * sent / wrote):  # fmt: skip
        out.append(next((f"{x / 2:g}" for x in range(4, 2400)
                         if idle / (x / 2) + A.added_usd(x / 2, points) < api), "never"))  # fmt: skip
    return out


def added(target):
    """Cases of message 1923 that were not locked before, and the main ones again. Here the extra
    writing time for each token is multiplied by the factor at the present number of requests."""
    out = {}
    for name in ("A36 same usual", "Awin same usual", "A same usual", "B same usual"):
        group = name.split()[0]
        kind, space, _ = GROUPS[group]
        kind = changed(kind, "likely", 1.0)
        out[name] = homes_of(kind, 1, 1.0, SAME, target, room=space)
        if group in "AB":
            out[f"{name} reasoning"] = out[name] | {"thinking": 360, "answers": False}
    if target == 50:
        out |= {f"{k} declines": c | {"alone": target} for k, c in out.items()}
        for group in "AB":
            kind, space, _ = GROUPS[group]
            for what, talk, level in (("same", SAME, 2), ("any", ANY, 1), ("any", ANY, 2)):
                out[f"{group} {what} {LEVELS[level]} declines"] = homes_of(
                    changed(kind, "likely", 1.0), level, 1.0, talk, target, room=space, alone=target
                )
    points = sorted(SHAPES["likely"].items())
    V.BY_COUNT |= {changed(k, "likely", 1.0): [A.line(points, max(1, n)) / 1.6
                   for n in range(A.MOST + 1)] for k in ("oss_mac2", "oss_mac4")}  # fmt: skip
    return out


def one_computer(target):
    """D: one M5 Pro 64 GB that holds the whole model and little text; longer requests are refused."""
    kind, space, _ = GROUPS["D"]
    kind, out = changed(kind, "likely", 1.0), {}
    for what, talk in (("same", SAME), ("single", None)):
        for alone in (0, target) if target == 50 else (0,):
            out[f"D {what} usual{' declines' if alone else ''}"] = homes_of(
                kind, 1, 1.0, talk, target, room=space, whole=False, alone=alone)  # fmt: skip
    points = sorted(SHAPES["likely"].items())
    V.BY_COUNT[kind] = [A.line(points, max(1, n)) / 1.35 for n in range(A.MOST + 1)]
    return out


def lock(speed, target, seeds):
    cases = (added(target) if speed == "added" else one_computer(target) if speed == "D"
             else listed(speed, target))  # fmt: skip
    if speed == "1.6" and target == 50:
        print("(at 50 token/s with 1.6: see the shares at the lowest loads)")
    hand_over(float(target))
    top = {k: GROUPS[k.split()[0]][2] / (1 if target == 5 else 1.4 if target == 16 else 3)
           for k in cases}  # fmt: skip
    first = {(k, round(top[k] * f, 1)): (c, round(top[k] * f, 1)) for k, c in cases.items()
             for f in (0.02, 0.05, 0.1, 0.18, 0.3, 0.45, 0.65, 1.0)}  # fmt: skip
    done = V.run(first, 16, 1)
    second = {}
    for k, c in cases.items():
        at = {x: done[k, x] for kk, x in sorted(first, key=lambda t: t[1]) if kk == k}
        near = float(A.upper(at, "fast").split()[-1])
        for x in {round(near * f, 1) for f in (0.5, 0.65, 0.8, 0.9, 1.0, 1.12, 1.3, 1.6)}:
            second[k, x] = (c, x)
    more = V.run(second, seeds, 1)
    for k, c in cases.items():
        points = [(x * A.PEAK, v["usd"]) for (kk, x), v in done.items() if kk == k]
        at = {x: more[k, x] for kk, x in sorted(second, key=lambda t: t[1]) if kk == k}
        ends = [A.upper({x: {"fast": min(1, v["fast"] + e * v["fast_pm"])} for x, v in at.items()},
                        "fast") for e in (-1, 1)]  # fmt: skip
        few = ", ".join(f"{x:g}: {100 * v['fast']:.0f}" for (kk, x), v in done.items() if kk == k)
        cached, plain = lower(k, c, points)
        print(f"{speed} | {target} | {k} | up to {A.upper(at, 'fast')} [{ends[0]}, {ends[1]}] |"
              f" cheaper from {cached} (without cached price {plain}) | %"
              f" served by load {few}", flush=True)  # fmt: skip


# Cases whose share stays near 95% over a wide range of loads, with a load near the limit.
FLAT = {
    ("engine", 16): {"A any fewer": 35, "B any fewer": 140, "A same fewer": 115},
    ("likely", 16): {"A any fewer": 28, "B any fewer": 95, "A same fewer": 85},
    ("1.6", 16): {"A any usual": 20, "B any fewer": 40},
    ("engine", 5): {"A any fewer": 55, "B any fewer": 220, "A same fewer": 160,
                    "B same fewer": 450},
    ("likely", 5): {"A any fewer": 50, "B any fewer": 160, "B same fewer": 300},
    ("1.6", 5): {"A any usual": 40, "A any fewer": 18, "B any fewer": 80},
    ("D", 16): {"D same usual": 40},
    ("D", 5): {"D same usual": 60},
    ("engine", 50): {"B same fewer": 130},
    ("likely", 50): {"B same usual declines": 65, "B single usual declines": 72,
                     "B same usual": 50, "A same usual declines": 5},
}  # fmt: skip


def again(speed, target, seeds):
    """The limit of the FLAT cases from more runs at more loads."""
    cases = one_computer(target) if speed == "D" else listed(speed, target)
    near = FLAT[speed, target]
    hand_over(float(target))
    jobs = {(k, round(x * f, 1)): (cases[k], round(x * f, 1)) for k, x in near.items()
            for f in ((0.03, 0.06, 0.12, 0.25) if speed == "D" else ())
            + (0.3, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5)}  # fmt: skip
    done = V.run(jobs, seeds, 1)
    for k in near:
        at = {x: done[kk, x] for kk, x in jobs if kk == k}
        ends = [A.upper({x: {"fast": min(1, v["fast"] + e * v["fast_pm"])} for x, v in at.items()},
                        "fast") for e in (-1, 1)]  # fmt: skip
        cells = ", ".join(f"{x:g}: {100 * v['fast']:.1f}" for x, v in at.items())
        print(f"{speed} | {target} | {k} | up to {A.upper(at, 'fast')} [{ends[0]}, {ends[1]}] |"
              f" % served by load {cells}", flush=True)  # fmt: skip


if __name__ == "__main__":
    hand_over()
    if "--look" in sys.argv:  # first look, few seeds
        seeds, target = int(sys.argv[-2]), int(sys.argv[-1])
        kinds = {"engine": "oss_mac4", "all x 1.6": "oss_mac4", "steps x 1.35":
                 changed("oss_mac4", 1.35, 1.0), "likely":
                 changed("oss_mac4", "likely", 1.0)}  # fmt: skip
        cases, near = {}, {}
        for name, kind in kinds.items():
            for talk, what in ((None, "single"), (ANY, "any"), (SAME, "same")):
                key = f"{name}, {what}"
                cases[key] = homes_of(kind, 1, 1.6 if "1.6" in name else 1.0, talk, target)
                near[key] = {5: 600, 16: 400, 50: 160}[target]
        limits(cases, near, seeds, target)
    if "--decline" in sys.argv:  # homes that cannot give 50 token/s alone take no request
        kinds = {"engine": ("oss_mac4", 1), "all x 1.2": ("oss_mac4", 1.2),
                 "all x 1.35": ("oss_mac4", 1.35), "all x 1.6": ("oss_mac4", 1.6),
                 "likely": (changed("oss_mac4", "likely", 1.0), 1)}  # fmt: skip
        cases = {f"{name}, {what}, {'declines' if alone else 'takes'}":
                 homes_of(kind, 1, f, talk, 50, alone=alone) for name, (kind, f) in kinds.items()
                 for talk, what in ((None, "single"), (SAME, "same")) for alone in (0, 50)}  # fmt: skip
        limits(cases, dict.fromkeys(cases, 150), int(sys.argv[-1]), 50)
    if "--lock" in sys.argv:  # --lock engine 16 24
        lock(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    if "--again" in sys.argv:
        again(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    if "--thinking" in sys.argv:  # 360 more tokens before each answer
        target = int(sys.argv[-1])
        cases = {f"likely, same, thinking {n}": homes_of(changed("oss_mac4", "likely", 1.0), 1, 1.0,
                 SAME, target, alone=target, thinking=n, answers=not n) for n in (0, 360)}  # fmt: skip
        near = dict.fromkeys(cases, {5: 450, 16: 330, 50: 100}[target])
        limits(cases, near, int(sys.argv[-2]), target)
    if "--large" in sys.argv:  # does it matter what is assumed for many requests at once?
        for target in (5, 16):
            cases = {f"{kind}, {shape}, {what}": homes_of(changed(kind, shape, 1.0), 1, 1.0, talk,
                     target) for kind in ("oss_mac4", "oss_mac2", "oss_m6_3") for shape in SHAPES
                     for talk, what in ((None, "single"), (SAME, "same"))}  # fmt: skip
            near = {k: (400 if "mac4" in k else 250 if "mac2" in k else 60) * (0.7 if target == 16
                    else 1) for k in cases}  # fmt: skip
            limits(cases, near, int(sys.argv[-1]), target)
    if "--speeds" in sys.argv:
        published()
    if "--costs" in sys.argv:
        costs(int(sys.argv[2]))
        for slower in (1.0, 1.35, 1.6):
            print(f"rule for 50 token/s, all times x {slower}")
            costs(int(sys.argv[2]), ("oss_mac4",), slower, 50)
    if "--numbers" in sys.argv:
        numbers()
