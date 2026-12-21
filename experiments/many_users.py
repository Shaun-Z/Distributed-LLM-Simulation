"""R5: many requests at once on a mixture-of-experts model split over computers in a chain.

One run is one setting: a set of computers, a network, a context length, and ``groups``
batches of ``batch`` requests each. All are generating: every request starts with
``context - TAIL`` tokens of its context already stored and gets ``TAIL`` more. The rates
are read while every request is producing tokens (run_study.concurrent_metrics).

The builder has no stored context, so it is added to the built workload: one tensor per
group and computer that holds the earlier cache, and on every operator the bytes and
arithmetic that attention spends on it, by the builder's own formulas.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

from distributed_llm_simulation import Lowerer, SimulationConfig, Simulator
from distributed_llm_simulation.spec import HardwareSpec, WorkloadSpec
from distributed_llm_simulation.workloads import TransformerConfig, TransformerWorkloadBuilder
from experiments import moe_studies as M
from experiments import real_studies as R
from experiments.run_study import concurrent_metrics
from experiments.scenarios import (
    DEVICE_CLASSES,
    MBIT,
    Device,
    Link,
    build_hardware,
    compute_id,
    make_devices,
    pool_ids,
)
from experiments.workloads import wide_hidden_states

SOURCES = json.loads(Path(__file__).with_name("hardware_sources.json").read_text())["r5_sources"]
MODEL = "qwen3-235b"
TAIL = 8  # tokens each request gets in a run of generation alone (checked against 64)
SLOW_UPLOAD_TAIL = 24  # where the upload binds, the steady state comes more slowly
SOFTWARE_MS = R.SOFTWARE_MS
SLOW_FACTOR = 1.5  # device time, as published runs were slower than calculated (moe.py)
FULL = 0.9  # a computer or an upload link busier than this limits the speed
PRICES_USD_PER_KWH = {
    name: entry["value"] for name, entry in SOURCES["electricity_usd_per_kWh"].items()
}
# name in the theorist's files -> (machine tag of moe_studies, computers, noun): the fewest
# that hold the model (Strix Halo and the Mac minis: four).
SETS = {
    "RTX 4090 desktop": ("4090", 8, "RTX 4090 desktops"),
    "RTX 5090 desktop": ("5090", 8, "RTX 5090 desktops"),
    "Strix Halo 128 GB": ("strix", 4, "Strix Halo 128 GB computers"),
    "Mac mini M5 Pro 64 GB": ("m5pro", 4, "Mac minis M5 Pro 64 GB"),
}
BY_TAG = {tag: (count, noun) for tag, count, noun in SETS.values()}
CONTEXT = 2048  # the reference context length
# machine tag of moe_studies -> key of the device in the sources
DEVICES = {"4090": "rtx4090", "5090": "rtx5090", "strix": "strix_128", "m5pro": "mac_m5pro_64"}


def network(delay_ms, upload_mbit):
    """Download stays 300 Mbit/s (1000 in one room), but never below the upload."""
    down = R.ROOM_MBIT if delay_ms == R.SAME_ROOM_MS else R.DOWNLINK_MBIT
    return Link(
        "real",
        (delay_ms + SOFTWARE_MS) / 1000,
        upload_mbit * MBIT,
        max(down, upload_mbit) * MBIT,
    )


def usual_upload(delay_ms):
    return R.ROOM_MBIT if delay_ms == R.SAME_ROOM_MS else R.UPLINK_MBIT


def tail_of(upload_mbit):
    return SLOW_UPLOAD_TAIL if upload_mbit < R.UPLINK_MBIT else TAIL


def slowed(devices, factor):
    """Every operator of these devices takes ``factor`` times as long."""
    out = []
    for d in devices:
        c = d.device_class
        changed = replace(
            c,
            memory_Bps=c.memory_Bps / factor,
            flops=c.flops / factor,
            launch_s=c.launch_s * factor,
        )
        out.append(Device(changed, d.link, d.site))
    return tuple(out)


def split(setting):
    """(devices, layers of each) of a setting's chain of computers."""
    tag, count = setting["machines"], setting["computers"]
    layers = M.even_split(TransformerConfig(**M.MODELS[MODEL], fuse_stages=True).layers, count)
    link = network(setting["delay_ms"], setting["upload_mbit"])
    devices = M.staged_launch(
        make_devices((M.MACHINES[tag][0],) * count, link), layers, (0,) * count
    )
    if setting.get("slow"):
        devices = slowed(devices, SLOW_FACTOR)
    return devices, layers


def contexts_that_fit(tag, count, context):
    """Requests with ``context`` tokens of cache that the fullest computer can hold beside
    its share of the weights. APPROX: leaves out the activations."""
    config = TransformerConfig(**M.MODELS[MODEL], fuse_stages=True)
    layers = M.even_split(config.layers, count)
    sizes = config.weight_bytes()
    device = DEVICE_CLASSES[M.MACHINES[tag][0]]
    usable = device.usable_memory_bytes
    best, start = None, 0
    for stage, n in enumerate(layers):
        stored = 0
        for layer in range(start, start + n):
            stored += sizes["attention"] + (
                sizes["dense"]
                if layer < config.dense_layers
                else config.experts * sizes["expert"] + config.shared_experts * sizes["shared"]
            )
        start += n
        # A desktop keeps the embedding in main memory.
        stored += sizes["embedding"] if stage == 0 and not device.host_memory_bytes else 0
        stored += sizes["output"] if stage == count - 1 else 0
        cache = n * 2 * config.kv_width * config.element_bytes * context
        fit = max(0, int((usable - stored) // cache))
        best = fit if best is None else min(best, fit)
    return best


def add_stored_context(workload, config, layers, devices, stored):
    """The workload with ``stored`` earlier tokens of cache behind every sequence."""
    if not stored:
        return workload
    batch, element = config.batch, config.element_bytes
    added = {}
    operators = []
    for op in workload.operators:
        group, _, stage_name, _ = op.id.split("/")
        stage = int(stage_name.removeprefix("stage"))
        n = layers[stage]
        cache = 2 * batch * stored * config.kv_width * element  # bytes of one layer
        memory = pool_ids(stage, devices[stage])[0]
        tensor = f"{group}/stored/stage{stage}"
        added.setdefault((tensor, memory, n * cache), []).append(op.id)
        operators.append(
            op.model_copy(
                update={
                    "inputs": (*op.inputs, tensor),
                    "flops": op.flops + 4 * n * batch * stored * config.heads_width,
                    "read_bytes": tuple((pool, size + n * cache) for pool, size in op.read_bytes),
                }
            )
        )
    tensors = [t.model_dump() for t in workload.tensors]
    for (tensor, memory, size), consumers in added.items():
        tensors.append(
            {
                "id": tensor,
                "dtype": config.dtype,
                "storage_bytes": size,
                "initial_pool_ids": (memory,),
                "consumer_ids": tuple(consumers),
                "persistent": True,
            }
        )
    return WorkloadSpec.model_validate(
        {
            **workload.model_dump(),
            "tensors": tensors,
            "operators": [op.model_dump() for op in operators],
        }
    )


def build(setting):
    """(hardware, workload, placement, devices) of one setting."""
    devices, layers = split(setting)
    context, prompt = setting["context"], setting.get("prompt")
    tail = setting.get("tail", TAIL)
    config = TransformerConfig(
        **M.MODELS[MODEL],
        prompt_length=prompt or 1,
        decode_steps=tail - 1,
        fuse_stages=True,
        batch=setting["batch"],
        microbatches=setting["groups"],
    )
    workload, plan = TransformerWorkloadBuilder(config).build(
        stages=tuple((compute_id(i),) for i in range(len(devices))),
        pools=tuple((pool_ids(i, d)[0],) for i, d in enumerate(devices)),
        layers_per_stage=layers,
    )
    # A run with a prompt reads it for real and starts with nothing stored.
    stored = 0 if prompt else context - tail
    workload = add_stored_context(workload, config, layers, devices, stored)
    workload = M.embedding_in_main_memory(workload, config, devices)
    workload = wide_hidden_states(workload, setting.get("hidden_bits", 16))
    if prompt and setting.get("slow"):
        workload = slower_prompt(workload, setting["prompt_factor"] / SLOW_FACTOR)
    hardware = build_hardware("r5", devices)
    if setting.get("uploads") == "in_turn":
        hardware = one_transfer_at_a_time(hardware)
    return hardware, workload, plan, devices


def slower_prompt(workload, ratio):
    """The prompt pass takes ``ratio`` times longer still: published prompt reading was further
    from the calculation than generation was."""
    operators = [
        op.model_copy(
            update={
                "flops": round(op.flops * ratio),
                "read_bytes": tuple((p, round(n * ratio)) for p, n in op.read_bytes),
                "write_bytes": tuple((p, round(n * ratio)) for p, n in op.write_bytes),
            }
        )
        if "/step0/" in op.id
        else op
        for op in workload.operators
    ]
    return WorkloadSpec.model_validate(
        {**workload.model_dump(), "operators": [op.model_dump() for op in operators]}
    )


def one_transfer_at_a_time(hardware):
    """Each computer sends one transfer after the other instead of all at equal shares."""
    resources = [
        r.model_copy(update={"policy": "fifo"}) if r.id.endswith("/up") else r
        for r in hardware.resources
    ]
    return HardwareSpec.model_validate(
        {**hardware.model_dump(), "resources": [r.model_dump() for r in resources]}
    )


def variants(setting):
    """The setting as run on the calibrated devices and as slow as published."""
    normal = {k: v for k, v in setting.items() if k != "prompt_factor"}
    return [normal, setting | {"slow": True}]


def covered(intervals, begin, end):
    """Seconds of [begin, end] inside any of the intervals."""
    total, reached = 0.0, begin
    for start, finish in sorted(intervals):
        start, finish = max(start, reached), min(finish, end)
        if finish > start:
            total += finish - start
            reached = finish
    return total


def busy_shares(result, execution, plan, count, begin, end):
    """(share of the window each computer computes, share each upload carries bytes)."""
    where = dict(plan.op_compute)
    computing = {compute_id(i): [] for i in range(count)}
    sending = {f"d{i}/up": [] for i in range(count)}
    uplinks = {}
    for activity in execution.activities:
        if activity.kind == "transfer":
            uplinks[activity.id] = [r for r, _ in activity.rate_demands if r in sending]
    for row in result.timeline:
        if row["finish_s"] is None:
            continue
        if row["kind"] == "compute":
            computing[where[row["op_id"]]].append((row["start_s"], row["finish_s"]))
        else:
            # Bytes move after the latency; the latency does not occupy the link.
            for uplink in uplinks.get(row["activity_id"], ()):
                sending[uplink].append((row["start_s"] + row["setup_s"], row["finish_s"]))
    window = end - begin
    return (
        [covered(v, begin, end) / window for v in computing.values()],
        [covered(v, begin, end) / window for v in sending.values()],
    )


def electricity(setting, busy_s, seconds, tokens):
    """kWh per million of ``tokens``: every computer draws its idle power for ``seconds`` and,
    while it computes (``busy_s`` of each), up to its power under load. Returns that figure, the
    extra over idle alone, the figure at the low and high assumption of the load power, and the
    upper limit with every computer at its load power for all of ``seconds``."""
    power = SOURCES["device_power_assumed"][DEVICES[setting["machines"]]]
    idle = power["idle_W"]

    def kwh(busy_W, standing):
        joules = sum(standing * seconds + (busy_W - idle) * b for b in busy_s)
        return joules / tokens / 3.6

    return {
        "": kwh(power["busy_W"], idle),
        "_extra": kwh(power["busy_W"], 0),
        "_low": kwh(power["low_W"], idle),
        "_high": kwh(power["high_W"], idle),
        "_always": len(busy_s) * power["busy_W"] * seconds / tokens / 3.6,
    }


def costs(kwh, name="usd_per_million_tokens"):
    """Money and energy metrics from the figures of ``electricity``."""
    price = PRICES_USD_PER_KWH["residential"]
    out = {name.replace("usd", "kwh") + k: v for k, v in kwh.items() if k in ("", "_extra")}
    out |= {name + k: v * price for k, v in kwh.items()}
    out[name + "_industrial"] = kwh[""] * PRICES_USD_PER_KWH["industrial"]
    return out


def measure(setting, result, execution, plan):
    """The metrics of a successful run of generation from stored contexts."""
    b, count = setting["batch"], setting["computers"]
    speeds = concurrent_metrics(result.requests, b, 1)
    times = [
        sorted(v for k, v in r["markers"].items() if k.startswith("token_") and v)
        for r in result.requests
    ]
    begin, end = max(t[0] for t in times), min(t[-1] for t in times)
    inside = [[x for x in t if begin - 1e-9 <= x <= end + 1e-9] for t in times]
    # Each batch at its own pace: counting tokens inside the window would leave out the
    # part of a round at its end (up to 8 percent with few tokens).
    total = sum(b * (len(t) - 1) / (t[-1] - t[0]) for t in inside)
    computing, sending = busy_shares(result, execution, plan, count, begin, end)
    out = {
        "user_tokens_per_s": 1 / speeds["tpot_s"],
        "tokens_per_s": total,
        "tpot_s": speeds["tpot_s"],
        "busiest_computer_share": max(computing),
        "busiest_upload_share": max(sending),
    }
    return out | costs(electricity(setting, computing, 1, total))


def measure_prompt(setting, result, execution, plan):
    """The metrics of a whole run: all requests arrive at once, read their prompts and get
    their answers."""
    b, count = setting["batch"], setting["computers"]
    times = [
        sorted(v for k, v in r["markers"].items() if k.startswith("token_") and v)
        for r in result.requests
    ]
    seconds = max(t[-1] for t in times)
    tokens = sum(b * len(t) for t in times)
    computing, sending = busy_shares(result, execution, plan, count, 0, seconds)
    out = {
        "user_tokens_per_s": min((len(t) - 1) / (t[-1] - t[0]) for t in times),
        "run_tokens_per_s": tokens / seconds,
        "ttft_s": max(t[0] for t in times),
        "busiest_computer_share": max(computing),
        "busiest_upload_share": max(sending),
    }
    busy_s = [share * seconds for share in computing]
    kwh = electricity(setting, busy_s, seconds, tokens)
    return out | costs(kwh, "usd_per_million_tokens_whole_run")


def prompt_electricity(tag, count, prompt):
    """kWh per million prompt tokens: the computing of one prompt pass of a batch at full
    power, one request alone. A calculation from the workload's arithmetic, not a run. In larger
    batches a token costs a little less (0.3% with 55 Strix Halo requests, 5% with RTX 4090)."""
    setting = {
        "machines": tag,
        "computers": count,
        "delay_ms": 30,
        "upload_mbit": R.UPLINK_MBIT,
        "groups": 1,
        "batch": 1,
        "context": prompt,
        "prompt": prompt,
        "tail": 1,
    }
    hardware, workload, plan, _ = build(setting)
    result = Simulator(hardware, config=config()).run(Lowerer(hardware).compile(workload, plan))
    seconds = sum(
        row["finish_s"] - row["start_s"] for row in result.timeline if row["kind"] == "compute"
    )
    power = SOURCES["device_power_assumed"][DEVICES[tag]]
    return seconds * power["busy_W"] / prompt / 3.6


def limited_by(setting, record):
    if record["busiest_computer_share"] >= FULL:
        return "computing"
    if record["busiest_upload_share"] >= FULL:
        return "upload"
    fit = contexts_that_fit(setting["machines"], setting["computers"], setting["context"])
    return "contexts" if setting["groups"] * setting["batch"] >= 0.95 * fit else "delay"


def config():
    return SimulationConfig(
        network_mode="fluid", seed=0, max_events=50_000_000, check_invariants=False
    )


def simulate(setting):
    """One deterministic run, without writing the trace: (record, result)."""
    started = time.monotonic()
    hardware, workload, plan, devices = build(setting)
    execution = Lowerer(hardware).compile(workload, plan)
    result = Simulator(hardware, config=config()).run(execution)
    record = {"status": result.status}
    record["peak_memory_share"] = max(
        result.metrics["peak_memory_bytes"][pool_ids(i, d)[0]] / d.device_class.usable_memory_bytes
        for i, d in enumerate(devices)
    )
    if result.status == "SUCCESS":
        figures = measure_prompt if setting.get("prompt") else measure
        record |= figures(setting, result, execution, plan)
        record["limited_by"] = limited_by(setting, record)
    else:
        record["failure_reason"] = result.failure_reason
    record["digests"] = {
        "hardware": hardware.digest(),
        "workload": workload.digest(),
        "placement": plan.digest(),
    }
    record["simulation_elapsed_s"] = time.monotonic() - started
    return record


def name_of(setting):
    """A file name that says the whole setting."""
    parts = [
        f"{setting['computers']}x{setting['machines']}",
        f"d{setting['delay_ms']:g}",
        f"u{setting['upload_mbit']:g}",
        f"c{setting['context']}",
        f"g{setting['groups']}",
        f"b{setting['batch']}",
        f"t{setting['tail']}",
    ]
    if setting.get("prompt"):
        parts.append(f"p{setting['prompt']}-{setting['uploads'].replace('_', '')}")
    if setting.get("hidden_bits", 16) != 16:
        parts.append(f"w{setting['hidden_bits']}")
    if setting.get("slow"):
        parts.append("slow")
    return "-".join(parts)
