"""One batch on its way at a time: every computer holds some of the layers, all requests make one
step together, and the next step starts when the last computer is done; predictions.md, 19.9.
Devices, links and billing as in home_links.py; prices as in R6.

    uv run python docs/theory/one_batch.py              # the locked table
    uv run python docs/theory/one_batch.py --json FILE  # the same for the page
    uv run python docs/theory/one_batch.py --prompts    # corrected waits for the first token
    uv run python docs/theory/one_batch.py --pairs      # two desktops, as in R2
    uv run python docs/theory/one_batch.py --q4         # the two desktops of Q4
    uv run python docs/theory/one_batch.py --check      # against the replay and limits
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT)]

import calibration as C  # noqa: E402
import home_links as H  # noqa: E402
import many_users as U  # noqa: E402
import moe as M  # noqa: E402
import predictions as P  # noqa: E402

from experiments.scenarios import MBIT, Link, make_devices  # noqa: E402
from experiments.workloads import MODELS  # noqa: E402

PROMPT, ANSWER, CONTEXT = H.ASKED, H.ANSWER, H.LONG
PART = 512  # llama.cpp works through prompts in parts of so many tokens (n_ubatch)
YEARS = (3, 5)
# (computers, count, links, (groups, batch) of R6 for 36 requests and for its highest load)
CASES = (
    (U.PRO, 4, ("internet", "eth1", "eth10"), (4, 9), (5, 55)),
    (U.STRIX, 2, ("internet", "usb4_tcp"), (2, 18), (5, 55)),
    (U.STRIX, 4, ("internet", "eth1", "eth10"), (6, 6), (12, 79)),
    (U.R4090, 8, ("internet", "eth1", "eth10"), (9, 4), (11, 13)),
    (U.R5090, 8, ("internet", "eth1", "eth10"), (9, 4), (12, 26)),
)


def step(name, p, link, n, *, seq=1, context=CONTEXT, slow=1.0, added=0.0, wide=1):
    """(seconds, computing seconds) of one pass of ``seq`` tokens of ``n`` requests through all
    ``p`` computers: every computer in turn, a delay for each of p messages, and p - 1 transfers
    of the intermediate results (``wide``: 1 for 16 bits per number, 2 for 32)."""
    work = slow * sum(H.stage_s(H.QWEN, M.device(name), p, seq, context, n))
    size = wide * seq * n * H.QWEN.hidden * M.ACT
    bus = 2 * size / U.BUS[name] if name in U.BUS else 0.0  # off and onto the cards
    return work + p * (link.delay + added) + (p - 1) * (size / link.rate + bus), work


def prompts(name, p, link, n, way, **key):
    """(seconds until all ``n`` prompts are read, computing seconds). ``whole``: all in one pass,
    as the simulator does with one group. ``parts``: PART tokens at a time, each part through
    all computers before the next one starts. ``fours``: four parts follow each other closely,
    then the program waits for them: WRONG for computers joined by llama.cpp's RPC, kept
    because the first table has it. ``last``: the correction. The main computer passes every
    result on itself and waits for it, so a part can only start while the last computer works
    on the part before; after 2048 tokens (n_batch) it waits for that one too. ``overlap``: all
    parts follow each other closely, a lower limit."""
    if way == "whole":
        return step(name, p, link, n, seq=PROMPT, context=PROMPT, **key)
    parts = math.ceil(n * PROMPT / PART)
    key = dict(seq=PART, context=PROMPT // 2, **key)
    one, work = step(name, p, link, 1, **key)
    if way == "parts":
        return parts * one, parts * work
    waits = math.ceil(parts / 4) if way in ("fours", "last") else 1
    stages = H.stage_s(H.QWEN, M.device(name), p, PART, PROMPT // 2, 1)
    if way == "last":
        behind = key["slow"] * stages[-1]
        return parts * one - (parts - waits) * min(behind, one - behind), parts * work
    slowest = key["slow"] * max(stages)
    sent = key.get("wide", 1) * PART * H.QWEN.hidden * M.ACT / link.rate
    waits = math.ceil(parts / 4) if way == "fours" else 1
    return waits * one + (parts - waits) * max(slowest, sent), parts * work


def run(name, p, link, n, slow=(1.0, 1.0), way="whole", added=None, wide=1):
    """The run of ``n`` requests: seconds per step, token/s of each user, total token/s of the
    run, seconds to the last first token, USD of electricity per million answer tokens."""
    added = H.llama_extra(name) if added is None else added
    first, reading = prompts(name, p, link, n, way, slow=slow[1], added=added, wide=wide)
    one, work = step(name, p, link, n, slow=slow[0], added=added, wide=wide)
    seconds, tokens = first + (ANSWER - 1) * one, n * ANSWER
    busy = reading + (ANSWER - 1) * work  # one computer at a time: the others idle
    return {
        "step_s": one, "user": 1 / one, "total": tokens / seconds, "first_s": first,
        "electricity_usd": H.electricity_usd(name, p, busy, seconds, tokens),
        "computing_share": work / one,
    }  # fmt: skip


def several(name, p, k, g, b, slow):
    """The same for ``g`` groups of ``b`` on their way at once, as in R6 (home_links.py)."""
    link, added = H.LINKS[k], H.llama_extra(name)
    total, first, user = H.chain_run(name, p, link, added, g, b, slow)
    seconds, tokens = g * b * ANSWER / total, g * b * ANSWER
    dev = M.device(name)
    busy = g * (slow[1] * sum(H.stage_s(H.QWEN, dev, p, PROMPT, PROMPT, b))
                + (ANSWER - 1) * slow[0] * sum(H.stage_s(H.QWEN, dev, p, 1, CONTEXT, b)))  # fmt: skip
    return {"user": user, "total": total, "first_s": first,
            "electricity_usd": H.electricity_usd(name, p, busy, seconds, tokens)}  # fmt: skip


def bought():
    """USD for computers and links of R6: {(computers, link): price}."""
    found = {}
    study = json.loads((ROOT / "experiments/results/r6-home/study.json").read_text())
    for x in study["points"]:
        if x["series"].startswith("layers_llamacpp") and "mean" in x["metrics"].get(
            "hardware_usd", {}
        ):
            place = x["x"]["computers"], x["x"]["link"]
            found[place] = x["metrics"]["hardware_usd"]["mean"]
    return found


def costs(values, usd):
    for y in YEARS:
        hardware = usd * 1e6 / (values["total"] * y * 365.25 * 86400)
        values[f"cost_{y}y_usd"] = hardware + values["electricity_usd"]
    return values


def data():
    study = json.loads((ROOT / "experiments/results/r6-home/study.json").read_text())
    known = {x["x"]["computers"] for x in study["points"]}
    prices, rows = bought(), []
    for name, p, links, some, most in CASES:
        (place,) = [x for x in known if x.startswith(f"{p} x {name}")]
        for k in links:
            title = "Internet, 30 ms" if k == "internet" else H.NAMES[k]
            usd = prices[place, title]
            far = (9, 4) if k == "internet" and p > 2 else some  # the groups of R5 at 30 ms
            for g, b in (far, most):
                for slow in ((1.0, 1.0), U.SLOW[name]):
                    n = g * b
                    row = {"computers": place, "link": k, "requests": n, "slower": slow != (1, 1),
                           "one_batch": costs(run(name, p, H.LINKS[k], n, slow), usd),
                           "groups": f"{g} x {b}",
                           "several": costs(several(name, p, k, g, b, slow), usd)}  # fmt: skip
                    for way in ("parts", "fours", "last", "overlap"):
                        x = run(name, p, H.LINKS[k], n, slow, way)
                        row[f"first_s_{way}"] = x["first_s"]
                        row[f"total_{way}"] = x["total"]
                        if way == "last":
                            row |= {
                                f"cost_{y}y_last": costs(x, usd)[f"cost_{y}y_usd"] for y in YEARS
                            }
                    row["user_32_bits"] = run(name, p, H.LINKS[k], n, slow, wide=2)["user"]
                    rows.append(row)
    return {"basis": "calculated", "rows": rows,
            "command": "uv run python docs/theory/one_batch.py --json FILE"}  # fmt: skip


def show(d):
    print("# Predictions, Qwen3-235B-A22B, llama.cpp's delay, 1000 prompt and 500 answer tokens,")
    print("# all requests present at the start. One batch on its way at a time; behind the bar the")
    print("# same requests as several groups on their way at once, as R6 has them. first_s: all")
    print(
        "# prompts in one pass / in parts of 512 tokens one by one / four parts overlapping, then a"
    )
    print("# pause (as llama.cpp's source reads) / all parts overlapping.")
    print("computers,link,requests,slower,step_s,user_token_s,run_total,first_s,first_s_parts,"
          "first_s_fours,first_s_overlap,computing_share,electricity_usd,cost_3y_usd,cost_5y_usd,user_32_bits,|,"
          "groups,user_token_s,run_total,first_s,electricity_usd,cost_3y_usd,cost_5y_usd")  # fmt: skip
    for r in d["rows"]:
        a, b = r["one_batch"], r["several"]
        cells = [a["step_s"], a["user"], a["total"], a["first_s"], r["first_s_parts"],
                 r["first_s_fours"], r["first_s_overlap"], a["computing_share"], a["electricity_usd"],
                 a["cost_3y_usd"], a["cost_5y_usd"], r["user_32_bits"]]  # fmt: skip
        more = [b["user"], b["total"], b["first_s"], b["electricity_usd"], b["cost_3y_usd"],
                b["cost_5y_usd"]]  # fmt: skip
        print(",".join([r["computers"], r["link"], str(r["requests"]), "yes" if r["slower"] else "no",
                        *(f"{x:.4g}" for x in cells), "|", r["groups"],
                        *(f"{x:.4g}" for x in more)]))  # fmt: skip


def show_prompts(d):
    print(
        "# Corrects first_s_fours of one_batch_predictions.txt, which let four parts of the prompts"
    )
    print(
        "# overlap. Between computers joined by llama.cpp's RPC (commit 7013832) the main computer"
    )
    print(
        "# passes on every result itself and waits for it, so only the last computer can still work"
    )
    print(
        "# on one part while another starts. first_s, run_total and the costs with that; found by"
    )
    print("# experimenter on 2026-12-23, after the first table. Speed per user does not change.")
    print("computers,link,requests,slower,first_s,run_total,cost_3y_usd,cost_5y_usd,|,"
          "first_s one by one,first_s one pass,first_s_fours (wrong)")  # fmt: skip
    for r in d["rows"]:
        cells = [r["first_s_last"], r["total_last"], *(r[f"cost_{y}y_last"] for y in YEARS)]
        more = [r["first_s_parts"], r["one_batch"]["first_s"], r["first_s_fours"]]
        print(",".join([r["computers"], r["link"], str(r["requests"]), "yes" if r["slower"] else "no",
                        *(f"{x:.4g}" for x in cells), "|", *(f"{x:.4g}" for x in more)]))  # fmt: skip


def pairs(job):
    """Two RTX desktops 30 ms apart as in R2 (70B model, 256 prompt tokens, first token within
    30 s, 1 s per token): (total token/s, requests) of the best single batch of at most ``most``."""
    name, answer, most, wide = job
    devs, hops = C.sharing(name, 2, 0.03, stage_level=True)
    if wide == 2:  # twice the bytes on the way: half the rate
        hops = [tuple((d, r / 2) for d, r in hop) for hop in hops]
    x = P.best_total(C.STUDY, devs, hops, prompt_length=256, output_tokens=answer, ttft_max_s=30,
                     tpot_max_s=1, max_batch=most, max_groups=1)  # fmt: skip
    return x["run_tokens_per_s"], x["batch"]


def show_pairs():
    """Against the same two desktops on their own, as simulated for R2."""
    alone = {}
    study = json.loads((ROOT / "experiments/results/r2-many-requests/study.json").read_text())
    for x in study["points"]:
        k = x["x"]
        if x["series"].startswith("eq_") and k["limit_level"] == "Tolerable" and (
            k["measure"] == "with prompts" and k["host_memory_GBps"] == 64
        ):  # fmt: skip
            key = x["series"], k["output_tokens"], k["requests_limit"]
            alone[key] = x["metrics"]["run_tokens_per_s"]["mean"]
    print("# R2: two desktops sharing with one batch on its way, over the same two on their own;")
    print("# column R2: as R2 has it, with several batches on their way (16 bits)")
    print("computers,answer,at most,16 bits,32 bits,R2,requests in the batch (16 bits),token/s")
    for card in ("3090", "4090", "5090"):
        for answer in (65, 256):
            for most in (2, 8, 16, 32, 64, 128):
                own = alone.get((f"eq_apart_{card}", answer, most))
                if not own:
                    continue
                a, b = (pairs((f"RTX {card} desktop", answer, most, w)) for w in (1, 2))
                was = alone[f"eq_2x{card}", answer, most] / own
                print(f"2 x RTX {card},{answer},{most},{a[0] / own:.2f},{b[0] / own:.2f},{was:.2f},"
                      f"{a[1]},{a[0]:.4g}")  # fmt: skip


def q4(answer, wide=1, groups=1, software=0.0):
    """The best load of Q4's two desktops 30 ms apart (70B model, 256 prompt tokens, tolerable
    limits), with the devices of that study, not the calibrated RTX 4090 of R2. That study adds no
    ``software`` time to a message."""
    m, link = P.Model(**MODELS["70b"]), Link("wan", 0.03, 100 * MBIT, 300 * MBIT)
    devs, hops, _ = P.from_scenario(make_devices(("gpu_desktop",) * 2, link))
    pcie = hops[0][0]  # not on the network: neither wider nor slower through the program
    hops = [tuple(x if x == pcie else (x[0] + software, x[1] / wide) for x in h) for h in hops]
    first, per_token = P.THRESHOLDS["tolerable"]
    return P.best_total(m, devs, hops, prompt_length=256, output_tokens=answer,
                        ttft_max_s=first, tpot_max_s=per_token, max_groups=groups)  # fmt: skip


def q4_study():
    """Total token/s simulated for Q4 within the tolerable limits: {(series, answer): value}."""
    study = json.loads((ROOT / "experiments/results/q4-batching/study.json").read_text())
    return {
        (x["series"], x["x"]["output_tokens"]): x["metrics"]["run_tokens_per_s"]["mean"]
        for x in study["points"]
        if x["x"].get("limit_level") == "Tolerable" and x["x"].get("measure") == "with prompts"
    }


def show_q4():
    known = q4_study()
    print(
        "# Q4: its two desktops sharing with one batch on its way, over the same two on their own"
    )
    print("# The first row of each answer length has the settings of that study.")
    print("answer,setting,times as fast,batch,token/s,last first token s,s per token,alone token/s")
    ways = (("one batch", {}), ("one batch, 32 bits", dict(wide=2)),
            ("one batch, 7 ms of software per message", dict(software=C.SOFTWARE_S)),
            ("one batch, 32 bits and 7 ms", dict(wide=2, software=C.SOFTWARE_S)),
            ("several batches, as Q4 has it", dict(groups=8)))  # fmt: skip
    for answer in (65, 256):
        own = known["best_copies_gpu", answer]
        for name, more in ways:
            x = q4(answer, **more)
            print(f"{answer},{name.replace(',', ';')},{x['run_tokens_per_s'] / own:.2f},"
                  f"{x['batch']} x {x['groups']},{x['run_tokens_per_s']:.4g},{x['ttft_last_s']:.4g},"
                  f"{x['run_tpot_max_s']:.4g},{own:.4g}")  # fmt: skip


def check():
    worst = 0.0
    for name, p, links, some, most in CASES:
        for k in links:
            for g, b in (some, most):
                for slow in ((1.0, 1.0), U.SLOW[name]):
                    x = run(name, p, H.LINKS[k], g * b, slow)
                    y = several(name, p, k, 1, g * b, slow)  # message by message, growing context
                    for key in ("user", "total", "first_s", "electricity_usd"):
                        worst = max(worst, abs(x[key] / y[key] - 1))
    print(f"closed formula against the replay with one group: at most {worst:.2%} apart")
    assert worst < 0.01
    free = H.Link(0.0, math.inf)
    x = run(U.PRO, 4, free, 36, added=0.0)
    assert math.isclose(x["computing_share"], 1.0)  # no link: always exactly one computes
    n = 36
    pair = [run(U.R4090, 8, H.LINKS["eth10"], m)["step_s"] for m in (1, n)]
    assert pair[1] < n * pair[0]  # a batch is never slower than one after the other
    known = q4_study()  # the same search with several batches gives the study's own best loads
    for answer in (65, 256):
        x = q4(answer, groups=8)["run_tokens_per_s"]
        assert math.isclose(x, known["best_share_gpu", answer], rel_tol=0.001), (answer, x)
    print("checks passed")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    elif "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(data(), indent=1) + "\n")
    elif "--prompts" in sys.argv:
        show_prompts(data())
    elif "--pairs" in sys.argv:
        show_pairs()
    elif "--q4" in sys.argv:
        show_q4()
    else:
        show(data())
