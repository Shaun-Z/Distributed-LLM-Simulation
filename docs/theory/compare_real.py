"""Formal results of the real devices against the predictions (predictions.md, section 15.9).

Reads experiments/results/r1-*/study.json. The predictions are the functions that wrote the
committed tables: one request of 70b with 64 decode steps, or of the 405B model with 8.

    uv run python docs/theory/compare_real.py
"""

from __future__ import annotations

import json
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
    main()
