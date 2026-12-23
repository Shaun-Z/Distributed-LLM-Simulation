"""What a chain of computers gives with the batches that existing programs keep on their way.

R6 lets a chain keep as many batches on their way as its loads have (up to 12). Read from their
sources in December 2026:

- llama.cpp's server, mlx-lm and exo decode all requests as one batch, one step at a time;
- vLLM gives a pipeline of N computers N batches, because one request is decoded at most every
  Nth scheduling step (vllm/v1/core/sched/async_scheduler.py).

This runs both; home_full_study.py takes its figures from these records, which go to
runs/studies/r6-batches.

    uv run python experiments/batches_in_flight.py round            # where a batch's round goes
    uv run python experiments/batches_in_flight.py single --jobs 6  # one batch of 36, and prompts
    uv run python experiments/batches_in_flight.py parts --jobs 6   # one pass of the prompts
    uv run python experiments/batches_in_flight.py steps --jobs 6   # time per token, one batch
    uv run python experiments/batches_in_flight.py vllm --jobs 6    # one batch per computer
    uv run python experiments/batches_in_flight.py pieces --jobs 6  # vLLM's pieces of prompts
    uv run python experiments/batches_in_flight.py table
    uv run python experiments/batches_in_flight.py check            # some runs again

``stamp`` adds source and command to records made before this script wrote them.
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distributed_llm_simulation import Lowerer, Simulator  # noqa: E402
from distributed_llm_simulation.workloads import TransformerConfig  # noqa: E402
from experiments import home_full_study as page  # noqa: E402
from experiments import home_runs as H  # noqa: E402
from experiments import many_users as U  # noqa: E402
from experiments import moe_studies as M  # noqa: E402
from experiments import run_home  # noqa: E402
from experiments.scenarios import named_link  # noqa: E402

FOLDER = ROOT / "runs" / "studies" / "r6-batches"
RECORDS = ROOT / "runs" / "studies" / "r6-home" / "records"
MANY = 36
# The highest load of each group on the page, as (batches, requests in each).
HIGHEST = {
    "4090x8": (11, 13),
    "5090x8": (12, 26),
    "strix2": (5, 55),
    "strix4": (12, 79),
    "m5pro": (5, 55),
}
# The ways that run many requests on a chain, with every link the page shows them over.
CASES = tuple(
    (group, program, link)
    for group, program, links in (
        ("4090x8", "llama.cpp", "eth1 eth2_5 eth10 internet"),
        ("5090x8", "llama.cpp", "eth1 eth2_5 eth10 internet"),
        ("strix2", "llama.cpp", "usb4_tcp internet"),
        ("strix4", "llama.cpp", "eth1 eth2_5 eth10 wifi6 internet"),
        ("m5pro", "llama.cpp", "eth1 eth2_5 eth10 tb5_tcp wifi7 internet"),
        ("m5pro", "mlx", "eth1 eth2_5 eth10 tb5_tcp tb5_rdma wifi7 internet"),
    )
    for link in links.split()
)
# What vLLM adds to a message is not published. A range is assumed, from 1 ms to llama.cpp's
# 7 ms; neither end is better founded as a figure for vLLM.
VLLM_DELAY_MS, VLLM_HIGH_MS = 1, 7
VLLM_LINKS = ("eth1", "eth2_5", "eth10", "internet")  # the links of the page for RTX desktops
# Requests in each of vLLM's batches, one batch per computer: 32 and 40 bracket 36; 144 and 312
# are the nearest to the highest loads of the page (143 and 312).
VLLM_BATCHES = {"4090x8": (4, 5, 18), "5090x8": (4, 5, 39)}
# How each program cuts the prompts, as (requests, prompt tokens of each) in one pass through
# the chain: llama.cpp in sub-batches of 512 tokens (n_ubatch); mlx-lm's server up to 8 prompts
# of up to 2048 tokens each. One pass goes through all computers before the next one starts
# (llama.cpp over its network backend can let at most one computer work beside one other).
PART = {"llama.cpp": (1, 512), "mlx": (8, 1000)}
FIT = (36, 72)  # requests of the one-batch prompt runs from which longer prompts are worked out
ROUND_STEPS, SKIPPED = 60, 20  # steps of the short runs of ``round``


def whole_setting(group, link, groups, batch, slow, program="llama.cpp", kind="whole"):
    return H.setting(group, link, program, "layers", kind, groups=groups, batch=batch, slow=slow)


def vllm_link(delay_ms):
    """llama.cpp's link with another delay added by the program."""

    def link_of(s):
        link = named_link(s["link"], "llama.cpp", "other", s["case"])
        software = delay_ms / 1000
        return replace(
            link,
            one_way_latency_s=link.one_way_latency_s - link.software_delay_s + software,
            software_delay_s=software,
        )

    return link_of


@contextlib.contextmanager
def delayed(vllm_ms):
    """Runs built inside have vLLM's delay; with None they are left as they are."""
    own = H.link_of
    if vllm_ms is not None:
        H.link_of = vllm_link(vllm_ms)
    try:
        yield
    finally:
        H.link_of = own


def name_of(s, vllm_ms=None):
    return H.name_of(s) + ("" if vllm_ms is None else f"-vllm{vllm_ms}ms")


def stage_of(s, vllm_ms):
    """The stage of this script that makes a record."""
    if vllm_ms is not None:
        return "vllm"
    return "parts" if (s["batch"], s["prompt"]) == PART[s["program"]] else "single"


def provenance(stage):
    return {
        "source_revision": run_home.revision()[0],
        "source_sha256": run_home.source_hash(),
        "command": f"uv run python experiments/batches_in_flight.py {stage}",
        "seed": 0,
        "run_dir": None,
    }


def digests(s, vllm_ms):
    with delayed(vllm_ms):
        hardware, workload, plan, _, _ = H.build(s)
    return {
        "hardware": hardware.digest(),
        "workload": workload.digest(),
        "placement": plan.digest(),
    }


def simulate(job):
    """One run, skipped when its record exists. ``job``: (setting, vLLM's delay or None)."""
    s, vllm_ms = job
    target = FOLDER / f"{name_of(s, vllm_ms)}.json"
    if not target.exists():
        with delayed(vllm_ms):
            record = H.simulate(s)
        record |= {"vllm_delay_ms": vllm_ms} | provenance(stage_of(s, vllm_ms))
        target.write_text(json.dumps(record, indent=1) + "\n")
    record = json.loads(target.read_text())
    print(target.stem, record["status"], f"{record['simulation_elapsed_s']:.0f} s", flush=True)
    return record


def stamp_one(path):
    """Whether source and command were added to one record, after building its inputs again
    and finding the same digests."""
    record = json.loads(path.read_text())
    if "source_sha256" in record:
        return False
    s, vllm_ms = record["setting"], record["vllm_delay_ms"]
    if digests(s, vllm_ms) != record["digests"]:
        raise RuntimeError(f"{path.name}: built with other inputs than now; run it again")
    record |= provenance(stage_of(s, vllm_ms))
    path.write_text(json.dumps(record, indent=1) + "\n")
    return True


def stamp(jobs):
    """For records made before this script wrote source and command into them."""
    paths = sorted(p for p in FOLDER.glob("*.json") if p.name != "steps.json")
    with ProcessPoolExecutor(jobs) as pool:
        added = sum(pool.map(stamp_one, paths))
    print(f"{added} records stamped, all with the digests of today's inputs")


def check():
    """Runs a sample of the records again and compares every figure."""
    kinds = {}
    for path in sorted(FOLDER.glob("*.json")):
        if path.name != "steps.json":
            record = json.loads(path.read_text())
            s = record["setting"]
            kind = (stage_of(s, record["vllm_delay_ms"]), s["kind"], s["group"])
            kinds.setdefault(kind, record)
    skip = ("simulation_elapsed_s", "vllm_delay_ms", *provenance("check"))
    different = 0
    for kind, record in kinds.items():
        with delayed(record["vllm_delay_ms"]):
            again = H.simulate(record["setting"])
        figures = {k: v for k, v in record.items() if k not in skip}
        same = figures == {k: v for k, v in again.items() if k not in skip}
        different += not same
        print(*kind, "same" if same else "DIFFERENT", flush=True)
    print(f"{len(kinds)} records run again, {different} different")


def single_jobs():
    """One batch of 36 requests as a whole answer, and the prompt runs of one batch."""
    out = []
    for group, program, link in CASES:
        for slow in (False, True):
            out.append((whole_setting(group, link, 1, MANY, slow, program), None))
            for requests in FIT:
                s = whole_setting(group, link, 1, requests, slow, program, "prompt")
                out.append((s, None))
    return out


def vllm_jobs():
    """As many batches as computers, at both ends of the range assumed for vLLM's delay, with
    main and slower devices: over 10 Gbit/s first, then the other links."""
    links = sorted(VLLM_LINKS, key=lambda link: link != "eth10")
    return [
        (whole_setting(group, link, 8, batch, slow), delay)
        for link in links
        for group, batches in VLLM_BATCHES.items()
        for delay in (VLLM_HIGH_MS, VLLM_DELAY_MS)
        for batch in batches
        for slow in (False, True)
    ]


PIECE = 2  # requests of 1000 prompt tokens: about the 2048 tokens of one of vLLM's pieces


def piece_jobs():
    """One pass of one piece, for the rough size of an effect that the runs leave out."""
    return [
        (whole_setting(group, "eth10", 1, PIECE, slow, kind="prompt"), delay)
        for group in VLLM_BATCHES
        for delay in (VLLM_DELAY_MS, VLLM_HIGH_MS)
        for slow in (False, True)
    ]


def in_pieces(group, requests, slow, delay):
    """(longest wait, record of one pass) if vLLM read the prompts in pieces of 2048 tokens that
    follow one another as closely as the slowest computer or link allows. A rough figure."""
    record = record_of(whole_setting(group, "eth10", 1, PIECE, slow, kind="prompt"), delay)
    one, busy = record["ttft_s"], record["busy_s"]
    hop = (one - sum(busy)) / (len(busy) - 1)
    pieces = math.ceil(requests / PIECE)
    return one + (pieces - 1) * max(*busy, hop), record


def step_time(job):
    """Seconds per generated token when all requests are one batch. The context of the middle
    of an answer is stored instead of read: a program reads many prompts in parts."""
    group, program, link, batch, slow = job
    s = whole_setting(group, link, 1, batch, slow, program) | {"tail": 9, "prompt": 16}
    hardware, workload, plan, devices, delays = H.build(s)
    tag, count, _ = H.GROUPS[group]
    layers = M.placement(H.MODEL, tag, count)[0]
    config = TransformerConfig(
        **H.MODELS[H.MODEL],
        prompt_length=s["prompt"],
        decode_steps=s["tail"] - 1,
        fuse_stages=True,
        batch=batch,
        microbatches=1,
    )
    stored = H.mid_prompt(H.ANSWER) - s["prompt"]
    workload = U.add_stored_context(workload, config, layers, devices, stored)
    execution = Lowerer(hardware).compile(workload, plan)
    result = Simulator(hardware, config=H.config(s, delays, False)).run(execution)
    out = {"group": group, "program": program, "link": link, "batch": batch, "slow": slow}
    if result.status != "SUCCESS":
        return out | {"failure_reason": result.failure_reason}
    out |= provenance("steps") | {
        "digests": {
            "hardware": hardware.digest(),
            "workload": workload.digest(),
            "placement": plan.digest(),
        }
    }
    times = H.token_times(result)[0]
    busy = H.busy_seconds(result, plan, count, times[0], times[-1])
    steps = len(times) - 1
    return out | {
        "step_s": (times[-1] - times[0]) / steps,
        "busy_s_per_step": [b / steps for b in busy],
    }


def step_jobs():
    return [
        (group, program, link, batch, slow)
        for group, program, link in CASES
        for batch in (MANY, math.prod(HIGHEST[group]))
        for slow in (False, True)
    ]


def round_of(group, link, groups, batch, slow):
    """Where the time of one batch's round goes, in a short run with a full timeline."""
    s = whole_setting(group, link, groups, batch, slow)
    s |= {"tail": ROUND_STEPS + 1, "prompt": H.mid_prompt(H.ANSWER)}
    hardware, workload, plan, devices, delays = H.build(s)
    execution = Lowerer(hardware).compile(workload, plan)
    result = Simulator(hardware, config=H.config(s, delays, False)).run(execution)
    count = len(devices)
    computes, arrivals = defaultdict(list), defaultdict(list)
    for row in result.timeline:
        if row["kind"] == "compute":
            request, _, stage, _ = row["op_id"].split("/")
            computes[request].append((row["start_s"], row["finish_s"], int(stage[5:])))
        else:
            arrivals[row["request_id"]].append(row["finish_s"])
    begin = max(sorted(v)[SKIPPED * count][0] for v in computes.values())
    end = min(sorted(v)[(ROUND_STEPS - 5) * count][0] for v in computes.values())
    parts = defaultdict(float)
    starts = []
    busy = [0.0] * count
    for request, ops in computes.items():
        ops.sort()
        arrived = sorted(arrivals[request])
        previous, firsts = None, []
        for start, finish, stage in ops:
            busy[stage] += max(0.0, min(finish, end) - max(start, begin))
            if previous is not None and begin <= start <= end:
                last = arrived[bisect.bisect_right(arrived, start + 1e-12) - 1]
                parts["computing"] += finish - start
                parts["messages"] += last - previous
                parts["queued"] += start - last
                if stage == 0:
                    firsts.append(start)
            previous = finish
        starts += [b - a for a, b in zip(firsts, firsts[1:], strict=False)]
    total = sum(starts) / len(starts)
    steps = sum(parts.values())
    share = {k: v / steps for k, v in parts.items()}
    return (
        f"{group} {link:5} {groups}x{batch}{' slow' if slow else ''}: round "
        f"{1000 * total:.1f} ms = "
        + " + ".join(f"{k} {1000 * total * v:.1f}" for k, v in share.items())
        + "; busy "
        + " ".join(f"{b / (end - begin):.2f}" for b in busy)
    )


def record_of(s, vllm_ms=None):
    name = name_of(s, vllm_ms)
    folder = FOLDER if (FOLDER / f"{name}.json").exists() else RECORDS
    path = folder / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def row_of(group, link, groups, batch):
    return {
        "group": group,
        "link": link,
        "split": "layers",
        "program": "llama.cpp",
        "groups": groups,
        "batch": batch,
    }


def part_setting(group, program, link, slow):
    requests, tokens = PART[program]
    s = whole_setting(group, link, 1, requests, slow, program, "prompt")
    return s | {"prompt": tokens}


def part_jobs():
    return [(part_setting(*case, slow), None) for case in CASES for slow in (False, True)]


def one_pass(group, program, link, requests, slow):
    """(longest wait, busy seconds of each computer) of all prompts in one pass, from a line
    through the two one-batch prompt runs. No program reads them so; theory's ``first_s``."""
    low, high = (record_of(whole_setting(group, link, 1, n, slow, program, "prompt")) for n in FIT)
    share = (requests - FIT[0]) / (FIT[1] - FIT[0])

    def line(a, b):
        return a + share * (b - a)

    busy = [line(a, b) for a, b in zip(low["busy_s"], high["busy_s"], strict=True)]
    return line(low["ttft_s"], high["ttft_s"]), busy


def passes(group, program, link, requests, slow):
    """(record of one pass, number of passes) when the program reads the prompts in parts."""
    record = record_of(part_setting(group, program, link, slow))
    per_part, tokens = PART[program]
    prompt = whole_setting(group, link, 1, requests, slow, program)["prompt"]
    return record, math.ceil(requests * prompt / (per_part * tokens))


def in_parts(group, program, link, requests, slow):
    """The same as ``one_pass`` when the program reads the prompts in parts.

    llama.cpp over RPC: the main computer passes every result on itself and waits for it, so
    only the last computer can still work on one part while the next one starts, and after
    every four parts (n_batch over n_ubatch) the program waits for all of them. theorist's
    rule (docs/theory/one_batch.py, ``last``). mlx-lm's server, with its defaults: 8 prompts of
    1000 tokens are one pass, and the next 8 start only after a generation step of those before,
    which needs all computers, so no two passes overlap.
    """
    record, parts = passes(group, program, link, requests, slow)
    one, last = record["ttft_s"], record["busy_s"][-1]
    wait = parts * one
    if program == "llama.cpp":
        wait -= (parts - math.ceil(parts / 4)) * min(last, one - last)
    return wait, [parts * b for b in record["busy_s"]]


def one_batch(group, program, link, requests, slow, steps, prompts=in_parts):
    """(the page's figures, "simulated" or "calculated") of ``requests`` requests answered in
    one batch: from the whole run where there is one, else put together from the prompts and
    the time per step. In both, the wait and the computing of the prompts are those that
    ``prompts`` gives."""
    record = record_of(whole_setting(group, link, 1, requests, slow, program))
    ttft, busy = prompts(group, program, link, requests, slow)
    if record and record["status"] == "SUCCESS":
        old_ttft, old_busy = one_pass(group, program, link, requests, slow)
        run_s = record["run_s"] + ttft - old_ttft
        record = record | {
            "ttft_s": ttft,
            "run_s": run_s,
            "busy_s": [a + c - b for a, b, c in zip(record["busy_s"], old_busy, busy, strict=True)],
            "run_tokens_per_s": record["run_tokens_per_s"] * record["run_s"] / run_s,
        }
        return page.figures(row_of(group, link, 1, requests), [record])[0], "simulated"
    step = steps[group, program, link, requests, slow]
    seconds = ttft + (H.ANSWER - 1) * step["step_s"]
    busy = [a + (H.ANSWER - 1) * b for a, b in zip(busy, step["busy_s_per_step"], strict=True)]
    row = row_of(group, link, 1, requests)
    values = page.energy(
        row, busy, seconds, requests * H.ANSWER, "usd_per_million_tokens_whole_run"
    )
    values |= page.money(row, requests * H.ANSWER / seconds)
    values |= {
        "user_tokens_per_s": 1 / step["step_s"],
        "ttft_s": ttft,
        "run_tokens_per_s": requests * H.ANSWER / seconds,
    }
    return page.with_hardware(values), "calculated"


def line(label, v):
    return (
        f"    {label:38} {v['user_tokens_per_s']:5.2f} tok/s/user, longest wait "
        f"{v['ttft_s']:7.1f} s, 3 y {v['usd_per_million_tokens_total_3y']:6.2f}, 5 y "
        f"{v['usd_per_million_tokens_total_5y']:6.2f}, electricity "
        f"{v['usd_per_million_tokens_whole_run']:5.3f} USD per million"
    )


def table():
    found = json.loads((FOLDER / "steps.json").read_text())
    steps = {(r["group"], r["program"], r["link"], r["batch"], r["slow"]): r for r in found}
    for group, program, link in CASES:
        for slow in (False, True):
            print(f"{group} {program} {link} {'slower devices' if slow else 'main'}")
            for requests in (MANY, math.prod(HIGHEST[group])):
                values, how = one_batch(group, program, link, requests, slow, steps)
                print(line(f"{requests} requests, one batch, {how}", values))
                alone, _ = one_batch(group, program, link, requests, slow, steps, one_pass)
                print(f"      (prompts in one pass: longest wait {alone['ttft_s']:.1f} s)")
    for group, batches in VLLM_BATCHES.items():
        for link in VLLM_LINKS:
            for delay in (VLLM_DELAY_MS, VLLM_HIGH_MS):
                for slow in (False, True):
                    for batch in batches:
                        record = record_of(whole_setting(group, link, 8, batch, slow), delay)
                        if not record:
                            continue
                        label = (
                            f"{group} {link} vLLM {delay} ms {8 * batch}{' slow' if slow else ''}"
                        )
                        if record["status"] != "SUCCESS":
                            print(f"    {label}: {record['status']}")
                            continue
                        values = page.figures(row_of(group, link, 8, batch), [record])[0]
                        print(line(label, values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = ("round", "single", "parts", "steps", "vllm", "pieces", "table", "stamp", "check")
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    if args.stage in ("table", "check"):
        return {"table": table, "check": check}[args.stage]()
    if args.stage == "stamp":
        return stamp(args.jobs)
    with ProcessPoolExecutor(args.jobs) as pool:
        if args.stage == "round":
            jobs = [("4090x8", link, 11, 13, False) for link in ("eth1", "eth2_5", "eth10")]
            jobs += [("4090x8", "eth10", 11, 13, True), ("5090x8", "eth10", 12, 26, False)]
            for text in pool.map(round_of, *zip(*jobs, strict=True)):
                print(text)
        elif args.stage == "steps":
            found = list(pool.map(step_time, step_jobs()))
            (FOLDER / "steps.json").write_text(json.dumps(found, indent=1) + "\n")
            for r in found:
                text = r.get("failure_reason")
                if "step_s" in r:
                    text = f"{1000 * r['step_s']:6.1f} ms per token, {1 / r['step_s']:.2f} tok/s"
                print(
                    f"{r['group']} {r['program']} {r['link']} batch {r['batch']}"
                    f"{' slow' if r['slow'] else ''}: {text}"
                )
        else:
            makers = {"single": single_jobs, "parts": part_jobs, "vllm": vllm_jobs}
            jobs = (makers | {"pieces": piece_jobs})[args.stage]()
            # The longest runs first.
            list(pool.map(simulate, sorted(jobs, key=lambda j: -j[0]["groups"])))


if __name__ == "__main__":
    main()
