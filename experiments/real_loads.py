"""Which loads to simulate for the real devices: the theorist's predicted best and neighbours.

For every setup, answer length, pair of service limits and batch cap, the predictor
(docs/theory/predictions.py with the calibration of docs/theory/calibration.py) names the
load with the highest total speed. That load and its neighbours are what the study runs, so
a "best" in the results is the best of the tested loads, not of all loads.

    uv run python experiments/real_loads.py        # writes experiments/real_loads.json
"""

from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "docs" / "theory"))

import calibration as C  # noqa: E402
import predictions as P  # noqa: E402

TARGET = HERE / "real_loads.json"
PROMPT = 256
OUTPUTS = (65, 256)
CAPS = (None, 16, 8)
GROUPS = {
    "4m4": ("Mac mini M4 16 GB", 4),
    "3nx": ("Jetson Orin NX 16 GB", 3),
    "2m6": ("Mac mini M6 32 GB", 2),
    "2x3090": ("RTX 3090 desktop", 2),
    "2x4090": ("RTX 4090 desktop", 2),
    "2x5090": ("RTX 5090 desktop", 2),
}
LARGE = {
    "m5pro": "Mac mini M5 Pro 64 GB",
    "agx": "Jetson AGX Orin 64 GB",
    "strix": "Strix Halo 128 GB",
}
CARDS = {"3090": "RTX 3090 desktop", "4090": "RTX 4090 desktop", "5090": "RTX 5090 desktop"}
DELAYS_MS = (30, 100)
# A desktop's processor, from experiments/hardware_sources.json; the other memory speeds show
# how much it matters. The sweep is run at 65 output tokens only.
_SOURCES = json.loads((HERE / "hardware_sources.json").read_text())["discrete_host"]
HOST_GBPS_MAIN = _SOURCES["memory_GBps"]["value"]
HOST_FLOPS = _SOURCES["cpu_TFLOPs"]["value"] * 1e12
HOST_GBPS = (50, HOST_GBPS_MAIN, 80, 90)
# Requests in progress on two computers together, for the comparison at equal numbers.
TOTALS = (2, 8, 16, 32, 64, 128)
EQUAL_CARDS = ("3090", "4090", "5090")
# A faster PCIe link, tried for the RTX 4090; 256 requests is beyond any best load.
BUS_GBPS, BUS_TOTALS = (24, 26), (8, 32, 128, 256)


def around(value):
    """The next batch sizes to try: one step, or a tenth for large batches."""
    step = max(1, round(value / 10)) if value >= 20 else 1
    return (value - step, value + step)


def neighbours(batch, groups, cap):
    found = {(batch, groups)}
    found |= {(b, groups) for b in around(batch) if b >= 1 and (not cap or b <= cap)}
    found |= {(batch, g) for g in (groups - 1, groups + 1) if g >= 1}
    return found


def reserve(batch, output):
    """Memory a re-reading desktop keeps free of weights at this batch, up to 10 MB."""
    m = C.STUDY
    need = max(m.weight_tensor_bytes().values()) + P.working_bytes(
        m, m.layers, prompt_length=PROMPT, decode_steps=output - 1, batch=batch
    )
    return math.ceil(need / 1e7) * 10_000_000


def bus_hop(key, bus_GBps=None):
    return ((5e-6, bus_GBps * 1e9),) if bus_GBps else C.bus(CARDS[key])


def cpu_rounds(key, output, host_GBps, bus_GBps=None):
    """{batch: (layers on the card, prediction)} of a lone desktop whose processor runs the
    rest, with as many layers on the card as fit at that batch."""
    device = C.device(CARDS[key])
    host = P.Dev(HOST_FLOPS, host_GBps * 1e9, C.HOST.launch_s, C.HOST.mem_bytes)
    rounds, kept = {}, C.STUDY.layers
    for batch in range(1, 65):
        for layers in range(kept, 0, -1):
            found = P.lone_round(
                C.STUDY, device, host, bus_hop(key, bus_GBps), layers, 0, prompt_length=PROMPT,
                output_tokens=output, batch=batch,
            )  # fmt: skip
            if found["fits"]:
                rounds[batch], kept = (layers, found), layers
                break
        else:
            break
    return rounds


def cpu_best(rounds, level, cap):
    """(batch, token/s) of the fastest batch of at most ``cap`` inside the limits, or None."""
    ttft, tpot = P.THRESHOLDS[level]
    inside = {
        b: r["run_tokens_per_s"]
        for b, (_, r) in rounds.items()
        if r["ttft_s"] <= ttft and r["tpot_s"] <= tpot and (not cap or b <= cap)
    }
    if not inside:
        return None
    top = max(inside, key=inside.get)
    return top, inside[top]


def search_cpu(job):
    """Loads of the processor way: the best batch under each pair of limits and batch cap."""
    kind, key, output, host_GBps = job
    rounds = cpu_rounds(key, output, host_GBps)
    loads, optima = {}, {}
    for level in ("tolerable", "interactive"):
        for cap in CAPS:
            # The predictor is exact for one batch, so the neighbours of its best are not
            # run: each of these runs takes minutes. Where no batch is inside the limits
            # the re-reading loads already show it.
            found = cpu_best(rounds, level, cap)
            if found:
                loads[found[0]] = rounds[found[0]][0]
            optima[f"{level}, batch at most {cap or 'any'}"] = found and (found[0], 1, found[1])
    return job, sorted(loads.items()), optima


def equal_loads(job):
    """Loads that serve at most ``total`` requests on two computers: a sharing pair, and one of
    two computers alone with half of them, by re-reading or by its processor. Only the
    tolerable limits."""
    key, output, total, bus_GBps, host_speeds = job
    half = total // 2
    found = {"share": set(), "reread": set(), "cpu": {}}
    optima = {}
    args = (CARDS[key], output, 160, half, None, HOST_GBPS_MAIN * 1e9, bus_GBps and bus_GBps * 1e9)
    shared = C.limited_load(("share", *args), HOST_FLOPS)
    if shared:
        batch, groups = shared[1], shared[2]
        optima["share"] = (batch, groups, shared[0])
        found["share"] = {
            (b, g) for b, g in neighbours(batch, groups, None) if b >= 1 and b * g <= total
        }
    again = C.limited_load(("reread", *args), HOST_FLOPS)
    if again:
        optima["reread"] = (again[1], 1, again[0])
        # At the cap the fastest batch of a re-reading desktop is the cap itself.
        found["reread"] = {again[1]}
        if again[1] < half:
            found["reread"] |= {b for b in around(again[1]) if 1 <= b <= half}
    for host_GBps in host_speeds:
        rounds = cpu_rounds(key, output, host_GBps, bus_GBps)
        best = cpu_best(rounds, "tolerable", half)
        if best:
            found["cpu"][host_GBps] = (best[0], rounds[best[0]][0])
            optima[f"cpu at {host_GBps} GB/s"] = (best[0], 1, best[1])
    return job, found, optima


def search(job):
    kind, key, output, delay_ms = job
    loads, optima = set(), {}
    for level in ("tolerable", "interactive"):
        ttft, tpot = P.THRESHOLDS[level]
        args = dict(prompt_length=PROMPT, output_tokens=output, ttft_max_s=ttft, tpot_max_s=tpot)
        for cap in CAPS:
            if kind == "share":
                devs, hops = C.sharing(*GROUPS[key], delay_ms / 1e3, stage_level=True)
                found = P.best_total(
                    C.STUDY, devs, hops, max_groups=24, max_batch=cap or 64, **args
                )
            elif kind == "large":
                devs = [C.fused(C.device(LARGE[key]), C.STUDY.layers)]
                found = P.best_total(C.STUDY, devs, [], max_batch=cap or 160, max_groups=4, **args)
            else:
                device = C.device(CARDS[key])
                found = P.spill_best_total(
                    C.STUDY, device, C.bus(CARDS[key]), device.mem_bytes,
                    max_batch=cap or 320, **args,
                )  # fmt: skip
            if not found:
                best = None
                loads.add((1, 1))
            elif kind == "reread":
                best = (found[1], 1, found[0])
                # Under a cap the fastest batch of a re-reading desktop is the cap itself.
                loads |= (
                    {(b, 1) for b, _ in neighbours(found[1], 1, cap)}
                    if not cap
                    else {(found[1], 1)}
                )
            else:
                best = (found["batch"], found["groups"], found["run_tokens_per_s"])
                loads |= neighbours(found["batch"], found["groups"], cap)
            optima[f"{level}, batch at most {cap or 'any'}"] = best
    return job, sorted(loads), optima


def card_layers_bytes(key, layers):
    return int(C.device(CARDS[key]).mem_bytes - layers * C.STUDY.layer_weight_bytes())


def entry(kind, key, output, delay_ms, loads, optima, **extra):
    return {
        "kind": kind,
        "setup": key,
        "output_tokens": output,
        "one_way_latency_ms": delay_ms,
        **extra,
        "loads": loads,
        "predicted_best (batch, batches, token/s)": optima,
    }


def main():
    jobs = [("share", k, o, d) for k in GROUPS for o in OUTPUTS for d in DELAYS_MS]
    jobs += [("large", k, o, 30) for k in LARGE for o in OUTPUTS]
    jobs += [("reread", k, o, 30) for k in CARDS for o in OUTPUTS]
    cpu_jobs = [
        ("cpu", k, o, rate)
        for k in CARDS
        for o in OUTPUTS
        for rate in HOST_GBPS
        if rate == HOST_GBPS_MAIN or (o == OUTPUTS[0] and k != "5090")
    ]
    equal_jobs = [
        (
            k, o, n, None,
            HOST_GBPS if o == OUTPUTS[0] and k != "5090" else (HOST_GBPS_MAIN,),
        )
        for k in EQUAL_CARDS
        for o in OUTPUTS
        for n in TOTALS
    ]  # fmt: skip
    bus_jobs = [
        ("4090", o, n, rate, (HOST_GBPS_MAIN,))
        for o in OUTPUTS
        for n in BUS_TOTALS
        for rate in BUS_GBPS
    ]
    out = []
    with ProcessPoolExecutor(8) as pool:
        for (kind, key, output, delay_ms), loads, optima in pool.map(search, jobs):
            out.append(
                entry(
                    kind, key, output, delay_ms,
                    [
                        [b, g, reserve(b, output) if kind == "reread" else None]
                        for b, g in loads
                        if kind != "reread" or g == 1
                    ],
                    optima,
                )
            )  # fmt: skip
        for (_, key, output, rate), loads, optima in pool.map(search_cpu, cpu_jobs):
            listed = [[b, 1, card_layers_bytes(key, kept)] for b, kept in loads]
            out.append(entry("cpu", key, output, 30, listed, optima, host_memory_GBps=rate))
        for study, jobs_ in (("equal", equal_jobs), ("bus", bus_jobs)):
            for (key, output, total, bus_GBps, _), found, optima in pool.map(equal_loads, jobs_):
                extra = {"total_requests": total, "study": study}
                if bus_GBps:
                    extra["pcie_GBps"] = bus_GBps
                shared = [[b, g, None] for b, g in sorted(found["share"])]
                again = [[b, 1, reserve(b, output)] for b in sorted(found["reread"])]
                out.append(entry("share", f"2x{key}", output, 30, shared, optima, **extra))
                out.append(entry("reread", key, output, 30, again, optima, **extra))
                for rate, (batch, kept) in found["cpu"].items():
                    listed = [[batch, 1, card_layers_bytes(key, kept)]]
                    out.append(
                        entry(
                            "cpu", key, output, 30, listed, optima, host_memory_GBps=rate, **extra
                        )
                    )
    TARGET.write_text(json.dumps(out, indent=1) + "\n")
    print(TARGET, sum(len(e["loads"]) for e in out), "listed loads")


if __name__ == "__main__":
    main()
