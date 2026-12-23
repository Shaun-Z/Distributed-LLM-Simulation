"""R6, the full set: one simulated run of computers in one home.

A setting names the computers, the link between them, the program whose delays the link has,
how the model is split (a chain of layer blocks, or every layer divided), the load and the
kind of run:

- ``one``: one request, 256 prompt tokens.
- ``whole``: many requests from their prompts to their last answer token.
- ``prompt`` and ``mid``: the two runs that a whole answer of a tensor split is composed
  from. ``prompt`` reads the 1000 prompt tokens of the batch; ``mid`` takes a few steps at the
  context length half way through the answers. A whole tensor-split run of 500 tokens over a
  switch would take hours and more memory than the machine has.
- ``fit``: one step at the longest context, to see that the model and all contexts fit.

``run_home.py`` chooses the settings and runs them.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace

from distributed_llm_simulation import HardwareSpec, Lowerer, SimulationConfig, Simulator
from distributed_llm_simulation.application import run_experiment
from distributed_llm_simulation.workloads import TransformerConfig, TransformerWorkloadBuilder
from experiments import many_users as U
from experiments import moe_studies as M
from experiments.run_study import decode_breakdown
from experiments.scenarios import (
    build_hardware,
    compute_id,
    make_devices,
    named_link,
    pool_ids,
    random_delays,
)
from experiments.workloads import MODELS

MODEL = "qwen3-235b"
# group: (machine tag of moe_studies, computers, label)
GROUPS = {
    "m5pro": ("m5pro", 4, "4 x Mac mini M5 Pro 64 GB"),
    "strix2": ("strix", 2, "2 x Strix Halo 128 GB"),
    "strix4": ("strix", 4, "4 x Strix Halo 128 GB"),
    "4090x4": ("4090", 4, "4 x RTX 4090 desktop"),
    "5090x4": ("5090", 4, "4 x RTX 5090 desktop"),
    "4090x8": ("4090", 8, "8 x RTX 4090 desktop"),
    "5090x8": ("5090", 8, "8 x RTX 5090 desktop"),
}
ONE_PROMPT = 256
# Output tokens of one request: a chain as in the locked table; a tensor split 8 further
# tokens, which changes the time per token by less than 1% and nothing is random.
ONE_TAIL = {"layers": 65, "tensor": 9}
PROMPT, ANSWER, CHECK_ANSWER = 1000, 500, 64  # many requests
MID_STEPS = 8  # steps after the prompt of a ``mid`` run; theorist's choice
DIRECT = ("tb5_rdma", "usb4_rdma", "card_rdma")  # a tensor split adds up all to all
# How many times as long as calculated published runs took to read a prompt (as in R5).
PROMPT_FACTORS = {"4090": 3.8, "5090": 3.8, "strix": 6.9, "m5pro": 1.7}
HORIZON_S, GRID_S = 300.0, 0.001  # of the random delays of Wi-Fi


def mid_prompt(answer):
    """Prompt length of a ``mid`` run whose steps have the mean context of an answer."""
    return PROMPT + answer // 2 - (MID_STEPS + 1) // 2


def setting(group, link, program, split, kind, *, groups=1, batch=1, answer=ANSWER, **extra):
    """The full description of one run; ``extra``: slow, case, seed."""
    prompt, tail = {
        "one": (ONE_PROMPT, ONE_TAIL[split]),
        "whole": (PROMPT, answer),
        "prompt": (PROMPT, 2),
        "mid": (mid_prompt(answer), MID_STEPS + 1),
        "fit": (PROMPT + ANSWER - 1, 2),
    }[kind]
    out = {
        "group": group,
        "link": link,
        "program": program,
        "split": split,
        "kind": kind,
        "groups": groups,
        "batch": batch,
        "prompt": prompt,
        "tail": tail,
        "slow": False,
        "case": "main",
        "seed": None,  # a number: the delay of the link is random, from this seed
    }
    return out | extra


def name_of(s):
    parts = [
        s["group"],
        s["program"].replace(".", ""),
        s["split"],
        s["link"],
        f"g{s['groups']}b{s['batch']}",
        s["kind"],
        f"p{s['prompt']}t{s['tail']}",
    ]
    if s["slow"]:
        parts.append("slow")
    if s["case"] != "main":
        parts.append(s["case"])
    if s["seed"] is not None:
        parts.append(f"seed{s['seed']}")
    return "-".join(parts)


def link_of(s):
    machines = "Macs" if GROUPS[s["group"]][0] == "m5pro" else "other"
    return named_link(s["link"], s["program"], machines, s["case"])


def slower_host(device):
    """A computer that computes experts in main memory: its processor, its main memory and the
    bus between them and the card are slowed as well, as in theorist's table."""
    c = device.device_class
    return replace(
        device,
        device_class=replace(
            c,
            host_memory_Bps=c.host_memory_Bps / U.SLOW_FACTOR,
            cpu_flops=c.cpu_flops / U.SLOW_FACTOR,
            pcie_Bps=c.pcie_Bps / U.SLOW_FACTOR,
        ),
    )


def slower_processor_start(hardware, offload):
    """Operators of a slowed processor take longer to start, too."""
    slowed = {f"d{i}/cpu/" for i, n in enumerate(offload) if n}
    profiles = [
        k.model_copy(update={"launch_s": k.launch_s * U.SLOW_FACTOR})
        if any(k.id.startswith(x) for x in slowed)
        else k
        for k in hardware.kernel_profiles
    ]
    return HardwareSpec.model_validate(
        {**hardware.model_dump(), "kernel_profiles": [k.model_dump() for k in profiles]}
    )


def build(s):
    """(hardware, workload, placement, devices, latency processes) of a setting."""
    tag, count, _ = GROUPS[s["group"]]
    name = M.MACHINES[tag][0]
    devices = make_devices((name,) * count, link_of(s))
    offload = (0,) * count
    if s["split"] == "layers":
        layers, offload, _ = M.placement(MODEL, tag, count)
        devices = M.staged_launch(devices, layers, offload)
    else:
        # One stage of count computers: 2 L + 1 operators a step instead of one, which
        # together bill the start-up time of the 9 operators of a layer, as a chain does.
        total = MODELS[MODEL]["layers"]
        devices = tuple(
            replace(
                d,
                device_class=replace(
                    d.device_class,
                    launch_s=9 * total * d.device_class.launch_s / (2 * total + 1),
                ),
            )
            for d in devices
        )
    if s["slow"]:
        devices = U.slowed(devices, U.SLOW_FACTOR)
        devices = tuple(slower_host(d) if n else d for d, n in zip(devices, offload, strict=True))
    config = TransformerConfig(
        **MODELS[MODEL],
        prompt_length=s["prompt"],
        decode_steps=s["tail"] - 1,
        fuse_stages=True,
        batch=s["batch"],
        microbatches=s["groups"],
    )
    builder = TransformerWorkloadBuilder(config)
    pools = tuple((pool_ids(i, d)[0],) for i, d in enumerate(devices))
    if s["split"] == "layers":
        workload, plan = builder.build(
            stages=tuple((compute_id(i),) for i in range(count)),
            pools=pools,
            layers_per_stage=layers,
            expert_offload=tuple(
                (f"d{i}/cpu", f"d{i}/ram", n) if n else None for i, n in enumerate(offload)
            ),
        )
        workload = M.embedding_in_main_memory(workload, config, devices)
    else:
        workload, plan = builder.build(
            stages=(tuple(compute_id(i) for i in range(count)),),
            pools=(tuple(p[0] for p in pools),),
            exchange="direct" if s["link"] in DIRECT else "ring",
        )
    if s["slow"]:
        workload = U.slower_prompt(workload, PROMPT_FACTORS[tag] / U.SLOW_FACTOR)
    random = s["seed"] is not None
    hardware = build_hardware("r6", devices, random_delay=random)
    if devices[0].device_class.host_memory_bytes:
        hardware = M.processor_launch(hardware)
        if s["slow"]:
            hardware = slower_processor_start(hardware, offload)
    delays = random_delays(devices, s["seed"], HORIZON_S, GRID_S) if random else ()
    return hardware, workload, plan, devices, delays


def config(s, delays, trace):
    keywords = {} if trace else {"trace_level": "summary"}
    return SimulationConfig(
        network_mode="fluid",
        seed=s["seed"] or 0,
        max_events=200_000_000,
        check_invariants=False,
        latency_processes=delays,
        **keywords,
    )


def busy_seconds(result, plan, count, begin, end):
    """Seconds of [begin, end] in which each computer computes, on any of its processors."""
    where = dict(plan.op_compute)
    found = [[] for _ in range(count)]
    for row in result.timeline:
        if row["kind"] == "compute" and row["finish_s"] is not None:
            computer = int(where[row["op_id"]].split("/")[0].removeprefix("d"))
            found[computer].append((row["start_s"], row["finish_s"]))
    return [U.covered(intervals, begin, end) for intervals in found]


def token_times(result):
    """The times of the tokens of each group of requests."""
    return [
        sorted(v for k, v in r["markers"].items() if k.startswith("token_") and v)
        for r in result.requests
    ]


def parts_of_token(s, hardware, workload, execution, result, tokens, devices):
    """Where the time of a token goes, under the names the page shows."""
    parts = decode_breakdown(workload, hardware, execution, result, tokens, processor=True)
    link = devices[0].link
    delay, transfer = parts.pop("network_latency_s", 0.0), parts.pop("network_transfer_s", 0.0)
    compute = sum(parts.values())
    if s["program"] != "llama.cpp":
        return {"compute_s": compute, "link_software_s": delay + transfer}
    share = link.software_delay_s / link.one_way_latency_s
    return {
        "compute_s": compute,
        "link_s": transfer + delay * (1 - share),
        "software_s": delay * share,
    }


def measure(s, hardware, workload, plan, devices, execution, result):
    """The figures of a successful run, by its kind."""
    count, batch, kind = len(devices), s["batch"], s["kind"]
    out = {
        "peak_memory_share": max(
            result.metrics["peak_memory_bytes"][pool_ids(i, d)[0]]
            / d.device_class.usable_memory_bytes
            for i, d in enumerate(devices)
        ),
        "finish_s": result.finish_time_s,
    }
    times = token_times(result)
    first, last = max(t[0] for t in times), max(t[-1] for t in times)
    if kind == "one":
        (tokens,) = times
        out["ttft_s"] = tokens[0]
        out["tpot_s"] = (tokens[-1] - tokens[0]) / (len(tokens) - 1)
        busy = busy_seconds(result, plan, count, tokens[0], tokens[-1])
        out["busy_share"] = [b / (tokens[-1] - tokens[0]) for b in busy]
        out["breakdown"] = parts_of_token(s, hardware, workload, execution, result, tokens, devices)
    elif kind == "whole":
        out["ttft_s"] = first
        out["user_tokens_per_s"] = min((len(t) - 1) / (t[-1] - t[0]) for t in times)
        out["run_tokens_per_s"] = sum(batch * len(t) for t in times) / last
        out["run_s"] = last
        out["busy_s"] = busy_seconds(result, plan, count, 0, last)
        # While every request is producing tokens: electricity of generating alone.
        end = min(t[-1] for t in times)
        inside = [[x for x in t if first - 1e-9 <= x <= end + 1e-9] for t in times]
        if end > first and min(len(t) for t in inside) > 1:
            out["tokens_per_s"] = sum(batch * (len(t) - 1) / (t[-1] - t[0]) for t in inside)
            busy = busy_seconds(result, plan, count, first, end)
            out["busy_share"] = [b / (end - first) for b in busy]
    elif kind == "prompt":
        out["ttft_s"] = first
        out["busy_s"] = busy_seconds(result, plan, count, 0, first)
    elif kind == "mid":
        (tokens,) = times
        step = (tokens[-1] - tokens[0]) / (len(tokens) - 1)
        out["tpot_s"] = step
        busy = busy_seconds(result, plan, count, tokens[0], tokens[-1])
        out["busy_s_per_step"] = [b / (len(tokens) - 1) for b in busy]
        out["busy_share"] = [b / (tokens[-1] - tokens[0]) for b in busy]
    return out


def simulate(s, folder=None):
    """The record of one run. With ``folder`` the run is written whole there."""
    started = time.monotonic()
    hardware, workload, plan, devices, delays = build(s)
    execution = Lowerer(hardware).compile(workload, plan)
    if folder is None:
        result = Simulator(hardware, config=config(s, delays, False)).run(execution)
    else:
        result = run_experiment(
            hardware, workload, plan, config(s, delays, True), folder, overwrite=True
        )
    record = {"setting": s, "status": result.status}
    if result.status == "SUCCESS" and delays and result.finish_time_s >= HORIZON_S:
        record["status"] = "OUTLASTED_TRACE"
    if record["status"] == "SUCCESS":
        record |= measure(s, hardware, workload, plan, devices, execution, result)
        if not all(math.isfinite(record[k]) for k in ("finish_s", "peak_memory_share")):
            raise ValueError(f"{name_of(s)}: a figure is not finite")
    else:
        record["failure_reason"] = result.failure_reason
    record["digests"] = {
        "hardware": hardware.digest(),
        "workload": workload.digest(),
        "placement": plan.digest(),
    }
    record["simulation_elapsed_s"] = time.monotonic() - started
    return record
