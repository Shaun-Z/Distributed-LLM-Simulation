"""Formal results of the real devices against the predictions (predictions.md, section 15.9).

Reads experiments/results/r1-*/study.json and, for many requests, r2-*/study.json and the loads
in experiments/real_loads.json. For r1 the predictions are the functions that wrote the
committed tables: one request of 70b with 64 decode steps, or of the 405B model with 8.

    uv run python docs/theory/compare_real.py            # one request
    uv run python docs/theory/compare_real.py --loads    # many requests
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import calibration as C  # noqa: E402
import predictions as P  # noqa: E402

RESULTS = HERE.parents[1] / "experiments" / "results"
CARDS = {"3090": "RTX 3090 desktop", "4090": "RTX 4090 desktop", "5090": "RTX 5090 desktop"}
GROUPS = {
    "share_4m4": ("Mac mini M4 16 GB", 4), "share_3nx": ("Jetson Orin NX 16 GB", 3),
    "share_2m6": ("Mac mini M6 32 GB", 2),
    **{f"share_2x{card}": (name, 2) for card, name in CARDS.items()},
}  # fmt: skip
LARGE = dict(zip(("alone_m5pro", "alone_agx", "alone_strix"), C.LARGE, strict=True))
LARGER = {
    "larger_4m5pro": ("Mac mini M5 Pro 64 GB", 4), "larger_5m5pro": ("Mac mini M5 Pro 64 GB", 5),
    "larger_2strix": ("Strix Halo 128 GB", 2),
}  # fmt: skip
RINGS = {
    "tp_4m4": ("Mac mini M4 16 GB", 4, C.SOFTWARE_S), "tp_ideal_4m4": ("Mac mini M4 16 GB", 4, 0.0),
    "tp_2x4090": ("RTX 4090 desktop", 2, C.SOFTWARE_S),
    "tp_ideal_2x4090": ("RTX 4090 desktop", 2, 0.0),
}  # fmt: skip


def points(study):
    """(series, x, first token, time per token, breakdown) of every distinct point."""
    seen = set()
    for p in json.loads((RESULTS / study / "study.json").read_text())["points"]:
        x, m = next(iter(p["x"].values())), p["metrics"]
        values = m["ttft_s"]["mean"], m["tpot_s"]["mean"]
        if p["series"].startswith("one_"):  # the faster of two other series
            continue
        if (p["series"], values) not in seen:  # a lone machine is repeated for every delay
            seen.add((p["series"], values))
            yield p["series"], x, *values, p["breakdown"]


def lone(name, speed, flops, steps=64, launch_s=None):
    """A desktop whose processor runs the overflow; ``launch_s`` of the processor."""
    host = P.Dev(flops, speed * 1e9, C.HOST.launch_s if launch_s is None else launch_s)
    kept = C.card_alone(name)[0][0]
    r = P.lone_round(C.STUDY, C.device(name), host, C.bus(name, host.mem_Bps), kept, 0, prompt_length=256,
                     output_tokens=steps + 1, batch=1)  # fmt: skip
    return r["ttft_s"], r["tpot_s"]


def predicted(series, x):
    if series in LARGE:
        return C.one_request([C.device(LARGE[series])], [])
    if series in GROUPS:
        name, count = GROUPS[series]
        if x != 0.2:
            return C.one_request(*C.sharing(name, count, x / 1e3))
        hop = ((0.0002 + C.SOFTWARE_S, 125e6),)
        hop = C.bus(name) + hop + C.bus(name) if name in C.CARDS else hop
        return C.one_request([C.device(name)] * count, [hop] * count)
    if series in LARGER:
        return C.larger_group(*LARGER[series], x / 1e3, 125e6 if x == 0.2 else C.UP)[:2]
    name = CARDS[series[-4:]]
    speed = 64 if x == 0.2 else x
    if series.startswith("reread"):
        return C.card_alone(name, P.Dev(C.DESKTOP.flops, speed * 1e9, C.DESKTOP.launch_s))[1]
    return lone(name, speed, C.HOST.flops if "assumed" in series else C.DESKTOP.flops)


def many():
    """Every simulated load of r2-* against the formula, then the best load of each search."""
    listed = {}  # (card, output, batch, main memory or None) -> bytes kept free of weights
    for e in json.loads((HERE.parents[1] / "experiments" / "real_loads.json").read_text()):
        for batch, _, free in e["loads"]:
            if e["kind"] in ("reread", "cpu"):
                key = e["setup"], e["output_tokens"], batch, e.get("host_memory_GBps")
                listed[key] = free
    single = {"m5pro": "Mac mini M5 Pro 64 GB", "agx": "Jetson AGX Orin 64 GB",
              "strix": "Strix Halo 128 GB"}  # fmt: skip

    def formula(series, x):
        out, batch = x["output_tokens"], x["batch_size"]
        groups, pcie = x["concurrent_requests"] // batch, x.get("pcie_GBps")
        tag = series.removeprefix("load_")
        sizes = dict(prompt_length=256, batch=batch)
        if f"share_{tag}" in GROUPS or tag in single:
            if tag in single:
                devs, hops = [C.fused(C.device(single[tag]), C.STUDY.layers)], []
            else:
                name, count = GROUPS[f"share_{tag}"]
                devs, hops = C.sharing(name, count, x["one_way_latency_ms"] / 1e3
                                       if "one_way_latency_ms" in x else 0.03, stage_level=True)  # fmt: skip
            r = P.batched_point(C.STUDY, devs, hops, decode_steps=out - 1, groups=groups, **sizes)
            return r["ttft_last_s"], r["run_tokens_per_s"], r["fits"]
        memory = x.get("host_memory_GBps", 64)
        name = CARDS[tag[-4:]]
        card = C.device(name)
        link = ((5e-6, pcie * 1e9),) if pcie else C.bus(name, memory * 1e9)
        if tag.startswith("cpu_"):
            free = listed[tag[-4:], out, batch, memory]
            kept = round((card.mem_bytes - free) / C.STUDY.layer_weight_bytes())
            host = P.Dev(C.DESKTOP.flops, memory * 1e9, C.HOST.launch_s)
            r = P.lone_round(C.STUDY, card, host, link, kept, 0, output_tokens=out, **sizes)
            return r["ttft_s"], r["run_tokens_per_s"], r["fits"]
        r = P.spill_best_total(
            C.STUDY,
            card,
            link,
            card.mem_bytes,
            prompt_length=256,
            output_tokens=out,
            ttft_max_s=1e9,
            tpot_max_s=1e9,
            max_batch=batch,
            reserve_bytes=listed[tag, out, batch, None],
        )  # the fastest batch up to this one; checked below to be this one
        return (r[2], r[0], True) if r and r[1] == batch else (math.nan, math.nan, False)

    for study in ("r2-many-requests", "r2-bus-speed"):
        data = json.loads((RESULTS / study / "study.json").read_text())
        gaps, blocked, odd = {}, [], []
        for p in data["points"]:
            x, series = p["x"], p["series"]
            if not series.startswith("load_"):
                continue
            ttft, rate, fits = formula(series, x)
            ran = p["n_failed"] == 0
            if ran != fits:
                odd.append((series, x, "simulator " + ("ran" if ran else "blocked")))
            if not ran:
                blocked.append((series, x["batch_size"], x["concurrent_requests"]))
                continue
            m = p["metrics"]
            got = m["ttft_s"]["mean"], m["run_tokens_per_s"]["mean"]
            kind = "processor" if "_cpu_" in series else (
                "re-reading" if series[5:] in CARDS else "group or one machine")  # fmt: skip
            for what, a, b in (("first token", ttft, got[0]), ("total token/s", rate, got[1])):
                gaps.setdefault((kind, what), []).append((a / b - 1, series, x))
        print(f"{study}: {sum(map(len, gaps.values())) // 2} loads ran, {len(blocked)} blocked;"
              f" runs and fits disagree in {len(odd)}")  # fmt: skip
        for row in odd:
            print("   ", *row)
        for key, rows in gaps.items():
            worst = max(rows, key=lambda g: abs(g[0]) if g[0] == g[0] else 9)
            print(
                f"  {key[0]}, {key[1]}: {len(rows)}, at most {worst[0]:+.2%} ({worst[1]} {worst[2]})"
            )


def best_loads():
    """The best simulated load of every search against the one named before the runs."""
    entries = json.loads((HERE.parents[1] / "experiments" / "real_loads.json").read_text())
    named = {}  # (setup, output, delay, level, cap) -> [(batch, batches, token/s, way)]
    for e in entries:
        if "study" not in e and e.get("host_memory_GBps", 64) == 64:
            for label, best in e["predicted_best (batch, batches, token/s)"].items():
                level, cap = label.split(", batch at most ")
                key = e["setup"], e["output_tokens"], e["one_way_latency_ms"], level, cap
                named.setdefault(key, []).append(best and (*best, e["kind"]))
    data = json.loads((RESULTS / "r2-many-requests" / "study.json").read_text())
    same, differ = 0, []
    for p in data["points"]:
        x = p["x"]
        if not p["series"].startswith("best_") or x["measure"] != "with prompts":
            continue
        if x["host_memory_GBps"] != 64:
            continue
        key = (p["series"][5:], x["output_tokens"], x["one_way_latency_ms"],
               x["limit_level"].lower(), x["batch_limit"])  # fmt: skip
        told = max((b for b in named[key] if b), key=lambda b: b[2], default=None)
        rate = p["metrics"]["run_tokens_per_s"]["mean"]
        run = p["runs"][0] if rate else None
        got = run and (run["batch_size"], run["requests_in_flight"])
        if (told and tuple(told[:2])) == got:
            same += 1
        else:
            differ.append((key, "named", told, "found", got, rate))
    print(
        f"\nbest loads, each set-up, 30 and 100 ms, both limits: {same} as named, {len(differ)} not"
    )
    for row in differ:
        print("   ", *row)


def why():
    """Where sharing gains and loses at 64 requests: simulated times, calculated copies."""
    data = json.loads((RESULTS / "r2-many-requests" / "study.json").read_text())
    print("\nat most 64 requests on two desktops, simulated: prompts of all requests, then one token"
          "\nfor each of them; copies from main memory are calculated")  # fmt: skip
    for tag in CARDS:
        for out in (65, 256):
            rows = {}
            for p in data["points"]:
                x = p["x"]
                if (p["series"] in (f"eq_2x{tag}", f"eq_apart_{tag}") and x["requests_limit"] == 64
                        and x["output_tokens"] == out and x["measure"] == "with prompts"
                        and x["host_memory_GBps"] == 64):  # fmt: skip
                    m = {k: v["mean"] for k, v in p["metrics"].items()}
                    rows[p["series"][3:5]] = (m, p["runs"][0]["batch_size"])
            (pair, _), (alone, batch) = rows["2x"], rows["ap"]
            card, M = C.device(CARDS[tag]), C.STUDY
            kept = card.mem_bytes - max(M.weight_tensor_bytes().values()) - P.working_bytes(
                M, M.layers, prompt_length=256, decode_steps=out - 1, batch=batch
            )  # fmt: skip
            copied = M.layers * M.layer_weight_bytes() - P.spill_plan(M, kept)[0]
            copy_s = copied / C.bus(CARDS[tag], 64e9)[0][1]
            print(f"  RTX {tag}, {out} out: sharing {pair['ttft_s']:.1f} s, {pair['tpot_s']:.3f} s;"
                  f" alone {alone['ttft_s']:.1f} s, {alone['tpot_s']:.3f} s, of which copying"
                  f" {copied / 1e9:.1f} GB {copy_s:.3f} s ({copy_s / alone['tpot_s']:.0%});"
                  f" {pair['speedup']:.2f} times")  # fmt: skip


def main():
    gaps = []
    for study in ("r1-one-request", "r1-larger-model", "r1-host-memory"):
        for series, x, ttft, tpot, _ in points(study):
            if series not in RINGS:
                a, b = predicted(series, x)
                gaps += [(a / ttft - 1, series, x, "first token"),
                         (b / tpot - 1, series, x, "time per token")]  # fmt: skip
    gaps.sort(key=lambda g: -abs(g[0]))
    print(f"{len(gaps)} numbers; largest gaps, prediction over simulation:")
    for gap, series, x, what in gaps[:6]:
        print(f"  {gap:+.2%}  {series} at {x}: {what}")
    rest = [g for g in gaps if not g[1].startswith("cpu")]
    print(f"  without the desktops whose processor runs layers: at most {abs(rest[0][0]):.2%}")

    print("\nthose desktops, time per token: the table | 8 decode steps as in the runs | and the"
          " processor\nstarting an operator as fast as the card, as the runs have it")  # fmt: skip
    for study in ("r1-one-request", "r1-host-memory"):
        for series, x, _, tpot, _ in points(study):
            if series.startswith("cpu"):
                name, speed = CARDS[series[-4:]], 64 if x == 0.2 else x
                flops = C.HOST.flops if "assumed" in series else C.DESKTOP.flops
                tries = (lone(name, speed, flops), lone(name, speed, flops, 8),
                         lone(name, speed, flops, 8, C.device(name).launch_s))  # fmt: skip
                print(f"  {name}, {speed} GB/s: {tpot:.5f} s; "
                      + " | ".join(f"{t[1] / tpot - 1:+.3%}" for t in tries))  # fmt: skip

    print("\ntensor parallel in one room, first token: the formula lets both directions of a link"
          "\nwork at once, which makes its transfer term a lower bound")  # fmt: skip
    for series, _, ttft, tpot, _ in points("r1-one-request"):
        if series in RINGS:
            name, count, software = RINGS[series]
            hop = ((0.0002 + software, 125e6),)
            hop = C.bus(name) + hop + C.bus(name) if name in C.CARDS else hop
            args = C.STUDY, C.device(name), hop, count
            pre = P.tp_step(*args, seq=256, context=256)
            step = P.tp_step(*args, seq=1, context=260).total_s
            extra = ttft - pre.total_s
            print(f"  {series}: {ttft:.2f} s against {pre.total_s:.2f} ({ttft / pre.total_s - 1:+.0%});"
                  f" the gap is {extra / pre.transfer_s:.2f} of the {pre.transfer_s:.2f} s of transfers;"
                  f" time per token {step / tpot - 1:+.2%}")  # fmt: skip

    print("\nwhere the time per token goes at 30 ms (simulation)")
    for series, x, _, tpot, parts in points("r1-one-request"):
        if series in LARGE or (series in GROUPS and x == 30):
            shown = {
                "reading memory": parts["memory_read_s"],
                "distance": parts["network_latency_s"],
                "software per hop": parts["software_s"],
                "sending bytes": parts["network_transfer_s"],
                "starting operators": parts["operator_launch_s"],
            }
            print(f"  {series}: {tpot:.4f} s = " + ", ".join(
                f"{k} {v:.4f} ({v / tpot:.1%})" for k, v in shown.items() if v))  # fmt: skip


if __name__ == "__main__":
    if "--loads" in sys.argv:
        many()
        best_loads()
        why()
    else:
        main()
