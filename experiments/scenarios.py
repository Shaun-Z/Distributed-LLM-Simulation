"""Synthetic multi-region clusters of small devices for the collaborative-inference study.

Every number here is an assumed order of magnitude, not a measurement. Run from the
repository root; the same arguments always produce byte-identical files:

    uv run python experiments/scenarios.py --output runs/profiles --seed 0

A cluster is a list of devices, each with its own memory, compute, SSD and access link.
The network is a full mesh of end-to-end channels. A channel's latency is the one-way
delay between the two sites, and every transfer also draws on the sender's uplink and
the receiver's downlink, which are shared by all of that device's transfers.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist

import yaml

from distributed_llm_simulation.models.network import (
    LatencyProcess,
    independent_rng,
    markov_capacity,
    markov_latency,
)
from distributed_llm_simulation.spec import HardwareSpec

GB = 10**9
MBIT = 125_000  # bytes per second


@dataclass(frozen=True)
class DeviceClass:
    name: str
    usable_memory_bytes: int  # memory that can hold the model, KV and activations
    memory_Bps: float
    flops: float  # effective dense matrix throughput, not the datasheet peak
    ssd_Bps: float  # sequential read
    launch_s: float  # fixed overhead of starting one operator
    host_memory_bytes: int = 0  # 0 means unified memory: there is no separate host pool
    host_memory_Bps: float = 0.0
    pcie_Bps: float = 0.0
    cpu_flops: float = 0.0  # effective CPU throughput on a host with a separate memory pool
    published: bool = False  # speeds worked out from published benchmarks of a real product


DEVICE_CLASSES = {
    # A unified-memory mini PC or laptop with 32 GB installed, about 8 GB kept by the OS
    # and applications. 100 GB/s is the figure the study brief asks for; 5 TFLOP/s is
    # an integrated GPU of that class on 16-bit matrix products.
    "mini": DeviceClass("mini", 24 * GB, 100e9, 5e12, 3e9, 5e-6),
    # A weaker laptop, used only to make clusters heterogeneous.
    "laptop": DeviceClass("laptop", 12 * GB, 60e9, 2e12, 2e9, 5e-6),
    # A desktop with one 24 GB discrete GPU of about 400 GB/s and 64 GB of host memory
    # (56 GB usable, dual-channel DDR5 at 50 GB/s). Its CPU is taken as 1 TFLOP/s effective:
    # an 8 to 16 core desktop with 256 or 512 bit vector units; swept from 0.5 to 2.
    "gpu_desktop": DeviceClass(
        "gpu_desktop", 24 * GB, 400e9, 30e12, 3e9, 5e-6, 56 * GB, 50e9, 20e9, 1e12
    ),
}


@dataclass(frozen=True)
class Link:
    """How one computer is connected, described by the same parameters for every kind of link.

    ``one_way_latency_s`` is what one transfer pays on top of its bytes: ``wire_delay_s``, a
    small message going one way, plus ``software_delay_s``, what the program adds. The rates
    are payload bytes per second that one computer sends and receives. ``duplex`` "shared"
    makes both directions share the send rate. ``medium`` says what transfers compete for: a
    switch "port" per computer, a "cable" per pair of computers, or the "air", one send rate
    for all. ``policy`` "fifo" sends one message after the other, "shared" all at once. With
    ``graphics_waits`` the software delay holds the graphics unit of the sender and of the
    receiver, half each; without it, it is only delay. ``delay_spread`` makes the wire delay
    random when the hardware is built with ``random_delay`` and run with ``random_delays``.
    ``copies`` is recorded only: a desktop card's transfers cross main memory in the lowering,
    and in unified memory the copy is part of the software delay.
    """

    name: str
    one_way_latency_s: float
    rate_send_Bps: float
    rate_receive_Bps: float
    software_delay_s: float = 0.0
    duplex: str = "full"
    medium: str = "port"
    copies: str = "staged"
    delay_spread: tuple | None = None  # (median_s, p99_s) of the wire delay
    most_computers: int | None = None
    policy: str = "shared"
    graphics_waits: bool = False

    def __post_init__(self):
        if self.duplex not in ("full", "shared") or self.medium not in ("port", "cable", "air"):
            raise ValueError(f"{self.name}: unknown duplex or medium")
        if not 0 <= self.software_delay_s <= self.one_way_latency_s:
            raise ValueError(f"{self.name}: the software delay is part of the total delay")

    @property
    def wire_delay_s(self):
        return self.one_way_latency_s - self.software_delay_s


LINK_SOURCES = Path(__file__).with_name("link_sources.json")


def named_link(link_id, program="llama.cpp", machines="Macs", case="main", graphics_waits=False):
    """The link of the catalogue (link_sources.json) as one program uses it.

    ``case`` "best" takes the low delays and high rates, "worst" the opposite. A program whose
    delay was measured with the wire included keeps the measured figure on the link it was
    measured on, and on another link only the wire delay is exchanged. Every such link sends
    one message after the other.
    """
    catalogue = json.loads(LINK_SOURCES.read_text())
    links = {entry["id"]: entry for entry in catalogue["links"]}
    entry = links[link_id]
    if not entry["usable"]:
        raise ValueError(f"{link_id}: {entry.get('note', 'not usable')}")
    delay_key, rate_key = {
        "best": ("low", "high"),
        "main": ("main", "main"),
        "worst": ("high", "low"),
    }[case]
    matches = [
        row
        for row in catalogue["software_delay"]
        if row["program"] == program and link_id in row["links"] and row["machines"] == machines
    ]
    if len(matches) != 1:
        raise ValueError(f"no software delay for {program} over {link_id} on {machines}")
    software = matches[0]["software_delay_s"][delay_key]
    if matches[0]["includes_wire_delay"]:
        measured_on = links[matches[0]["measured_on"]]
        software = max(0.0, software - measured_on["wire_delay_s"]["main"])
    wire = entry["wire_delay_s"][delay_key]
    spread = entry["delay_spread"]
    return Link(
        link_id,
        wire + software,
        entry["rate_send_Bps"][rate_key],
        entry["rate_receive_Bps"][rate_key],
        software_delay_s=software,
        duplex=entry["duplex"],
        medium=entry["medium"],
        copies=entry["copies"],
        delay_spread=(wire, wire * spread["p99_s"] / spread["median_s"]) if spread else None,
        most_computers=entry["most_computers"],
        policy="fifo",
        graphics_waits=graphics_waits,
    )


def random_delays(devices, seed, horizon_s, grid_s=0.001):
    """Latency processes for the random wire delay of the links that have one.

    Each pair and direction draws its own value for every ``grid_s``, from a log-normal law
    with the link's median and 99th percentile; a message takes the value of the moment it
    starts. For hardware built with ``random_delay``, where the channel holds the software
    delay only.
    """
    processes = []
    for i, a in enumerate(devices):
        for j, b in enumerate(devices):
            link = max(a.link, b.link, key=lambda x: x.one_way_latency_s)
            if i == j or not link.delay_spread:
                continue
            channel = f"net/{i}-{j}"
            median, p99 = link.delay_spread
            sigma = math.log(p99 / median) / NormalDist().inv_cdf(0.99)
            rng = independent_rng(seed, f"delay:{channel}")
            points = tuple(
                (k * grid_s, median * math.exp(sigma * rng.gauss(0, 1)))
                for k in range(math.ceil(horizon_s / grid_s))
            )
            processes.append(LatencyProcess(channel_id=channel, points=points, seed=seed))
    return tuple(processes)


NETWORK_TIERS = {
    "lan": Link("lan", 0.0002, 1000 * MBIT, 1000 * MBIT),  # wired gigabit
    "metro": Link("metro", 0.005, 100 * MBIT, 500 * MBIT),  # same city, home fibre
    "international": Link("international", 0.03, 100 * MBIT, 300 * MBIT),
    "intercontinental": Link("intercontinental", 0.1, 50 * MBIT, 200 * MBIT),
}

# Operator families emitted by the transformer builder.
OP_TYPES = ("norm", "gemm", "attention", "elementwise", "reduce", "sync")


@dataclass(frozen=True)
class Device:
    device_class: DeviceClass
    link: Link
    site: int


def make_devices(classes, link, *, seed=0, jitter=0.0):
    """One device per class name, each at its own site, all on the same network tier.

    ``jitter`` scales each device's compute and memory bandwidth by an independent factor
    in [1 - jitter, 1 + jitter] drawn from ``seed``; 0 keeps the class values exactly.
    """
    rng = random.Random(f"devices:{seed}")
    devices = []
    for site, name in enumerate(classes):
        base = DEVICE_CLASSES[name]
        if jitter:
            scale = 1 + jitter * (2 * rng.random() - 1)
            base = DeviceClass(
                **{
                    **asdict(base),
                    "flops": round(base.flops * scale),
                    "memory_Bps": round(base.memory_Bps * scale),
                }
            )
        devices.append(Device(base, link, site))
    return tuple(devices)


def two_state(stream, seed, mean_normal_s, mean_event_s):
    """Transition rates of a normal / event chain and a start drawn from its long-run shares."""
    rates = ((0, 1 / mean_normal_s), (1 / mean_event_s, 0))
    share = mean_event_s / (mean_normal_s + mean_event_s)
    return rates, int(independent_rng(seed, f"initial:{stream}").random() < share)


def network_processes(devices, spec, seed, horizon_s):
    """(capacity processes, latency processes) of one random network over ``devices``.

    ``spec["kind"]``: "outage" takes a device's whole access link (up and down) offline;
    "swing" lowers its uplink to ``low_Bps``; "jitter" adds ``extra_s`` to the delay of a
    channel. Events last ``event_s`` on average and are ``normal_s`` apart on average,
    both exponential. Every device or channel draws from its own stream named after it, so
    two arrangements that share a device see the same trace for it under the same seed.
    """
    capacity, latency = [], []
    if spec["kind"] != "jitter" and any(d.link.medium != "port" for d in devices):
        raise ValueError("outage and swing act on a computer's own port; this link has none")
    if spec["kind"] == "jitter":
        for i in range(len(devices)):
            for j in range(len(devices)):
                if i == j:
                    continue
                channel = f"net/{i}-{j}"
                rates, start = two_state(channel, seed, spec["normal_s"], spec["event_s"])
                latency.append(
                    markov_latency(
                        channel,
                        seed=seed,
                        horizon_s=horizon_s,
                        extra_latencies_s=(0, spec["extra_s"]),
                        transition_rates=rates,
                        initial_state=start,
                    )
                )
        return (), tuple(latency)
    for i, device in enumerate(devices):
        up, down = f"d{i}/up", f"d{i}/down"
        rates, start = two_state(up, seed, spec["normal_s"], spec["event_s"])
        low = 0 if spec["kind"] == "outage" else spec["low_Bps"]
        trace = markov_capacity(
            up,
            seed=seed,
            horizon_s=horizon_s,
            capacities=(device.link.rate_send_Bps, low),
            transition_rates=rates,
            initial_state=start,
        )
        capacity.append(trace)
        if spec["kind"] == "outage":
            downlink = device.link.rate_receive_Bps
            points = tuple((t, downlink if rate else 0) for t, rate in trace.points)
            capacity.append(trace.model_copy(update={"resource_id": down, "points": points}))
    return tuple(capacity), ()


def pool_ids(index, device):
    """(pool the compute unit works from, host pool used on the network, SSD pool)."""
    prefix = f"d{index}"
    if device.device_class.host_memory_bytes:
        return f"{prefix}/vram", f"{prefix}/ram", f"{prefix}/ssd"
    return f"{prefix}/mem", f"{prefix}/mem", f"{prefix}/ssd"


def compute_id(index):
    return f"d{index}/gpu"


def build_hardware(name, devices, *, dtype="bf16", latency_s=None, random_delay=False):
    """``latency_s(i, j)`` overrides the per-pair one-way delay; default is the slower tier.

    ``random_delay`` leaves the random wire delay of a link out of its channels, for a run
    that adds it with ``random_delays``.
    """
    resources, nodes, channels, routes, kernels = [], [], [], [], []

    policies = {d.link.policy for d in devices}
    if len(policies) > 1:
        raise ValueError("all links of one set of computers send in the same order")
    order = policies.pop()

    def resource(rid, kind, unit, capacity, policy="shared"):
        resources.append(
            {"id": rid, "kind": kind, "unit": unit, "capacity": capacity, "policy": policy}
        )

    def channel(cid, src, dst, operation, rate, demands, latency=0.0, kind="copy"):
        channels.append(
            {
                "id": cid,
                "src": src,
                "dst": dst,
                "kind": kind,
                "allowed_operations": (operation,),
                "payload_Bps": float(rate),
                "latency_s": latency,
                "resource_demands": tuple((rid, 1.0) for rid in demands),
            }
        )

    def copy_route(cid, *args, slots=(), **kwargs):
        channel(cid, *args, **kwargs)
        routes.append(
            {"id": cid, "channel_ids": (cid,), "operation": "copy", "slot_demands": slots}
        )

    def memory(node, host, capacity, tier):
        resource(f"{node}_capacity", "storage", "byte", capacity, "exclusive")
        nodes.append(
            {
                "id": node,
                "kind": "memory",
                "host_id": host,
                "physical_pool_id": node,
                "capacity_resource_id": f"{node}_capacity",
                "address_domain": node,
                "tier": tier,
                "alignment_bytes": 64,
            }
        )

    for device in devices:
        most = device.link.most_computers
        if most is not None and len(devices) > most:
            raise ValueError(f"{device.link.name} connects at most {most} computers")
    on_air = [d.link.rate_send_Bps for d in devices if d.link.medium == "air"]
    if on_air:
        resource("air", "rate", "byte/s", min(on_air), order)

    for i, device in enumerate(devices):
        c, host = device.device_class, f"d{i}"
        work, net, ssd = pool_ids(i, device)
        gpu = compute_id(i)
        discrete = bool(c.host_memory_bytes)
        resource(f"{host}/slot", "slots", "count", 1, "exclusive")
        resource(f"{host}/mem_bw", "rate", "byte/s", c.memory_Bps)
        resource(f"{host}/ssd_bw", "rate", "byte/s", c.ssd_Bps)
        resource(f"{host}/up", "rate", "byte/s", device.link.rate_send_Bps, order)
        if device.link.duplex == "full":
            resource(f"{host}/down", "rate", "byte/s", device.link.rate_receive_Bps, order)
        memory(work, host, c.usable_memory_bytes, "VRAM" if discrete else "UMA")
        if device.link.graphics_waits:
            if discrete:
                raise ValueError("graphics_waits is written for unified memory only")
            buffer = f"{host}/buf"
            memory(buffer, host, c.usable_memory_bytes, "UMA")
            for cid, src, dst in ((f"{host}/out", work, buffer), (f"{host}/in", buffer, work)):
                copy_route(
                    cid,
                    src,
                    dst,
                    "copy",
                    c.memory_Bps,
                    (f"{host}/mem_bw",),
                    latency=device.link.software_delay_s / 2,
                    slots=((f"{host}/slot", 1),),
                )
        if discrete:
            memory(net, host, c.host_memory_bytes, "RAM")
            resource(f"{host}/h2d", "rate", "byte/s", c.pcie_Bps)
            resource(f"{host}/d2h", "rate", "byte/s", c.pcie_Bps)
            copy_route(f"{host}/h2d", net, work, "copy", c.pcie_Bps, (f"{host}/h2d",), latency=5e-6)
            copy_route(f"{host}/d2h", work, net, "copy", c.pcie_Bps, (f"{host}/d2h",), latency=5e-6)
        memory(ssd, host, 2000 * GB, "SSD")
        # Reading weights from disk; latency is one NVMe request.
        copy_route(
            f"{host}/ssd_read", ssd, net, "copy", c.ssd_Bps, (f"{host}/ssd_bw",), latency=1e-4
        )
        processors = [("gpu", gpu, work, f"{host}/mem_bw", c.memory_Bps, c.flops, f"{host}/slot")]
        if discrete and c.cpu_flops:
            resource(f"{host}/cpu_slot", "slots", "count", 1, "exclusive")
            resource(f"{host}/host_mem_bw", "rate", "byte/s", c.host_memory_Bps)
            processors.append(
                (
                    "cpu",
                    f"{host}/cpu",
                    net,
                    f"{host}/host_mem_bw",
                    c.host_memory_Bps,
                    c.cpu_flops,
                    f"{host}/cpu_slot",
                )
            )
        for device_type, node, pool, bandwidth, rate, flops, slot in processors:
            prefix = host if device_type == "gpu" else f"{host}/cpu"
            ids = []
            for op_type in OP_TYPES:
                kid = f"{prefix}/{op_type}"
                kernel = {
                    "id": kid,
                    "op_type": op_type,
                    "input_dtype": dtype,
                    "accumulate_dtype": "fp32",
                    "output_dtype": dtype,
                    "model": "analytical_roofline",
                    "effective_ops_per_s": float(flops),
                    "slot_resource_id": slot,
                    "memory_rate_resource_ids": (bandwidth,),
                    "launch_s": c.launch_s,
                }
                if op_type == "sync":
                    kernel |= {
                        "model": "calibrated_duration",
                        "duration_s": 0.0,
                        "memory_rate_resource_ids": (),
                        "launch_s": 0.0,
                    }
                kernels.append(kernel)
                ids.append(kid)
            nodes.append(
                {
                    "id": node,
                    "kind": "compute",
                    "host_id": host,
                    "device_type": device_type,
                    "resource_ids": (slot,),
                    "accessible_pool_ids": (pool,),
                    "kernel_profile_ids": tuple(ids),
                }
            )
            for direction, src, dst, operation in (
                ("load", pool, node, "local_load"),
                ("store", node, pool, "local_store"),
            ):
                channel(
                    f"{prefix}/{direction}",
                    src,
                    dst,
                    operation,
                    rate,
                    (bandwidth,),
                    kind="memory_access",
                )

    # Network transfers use only the access links, never the memory-bandwidth budget: the
    # engine gives a running kernel exclusive use of that budget, which would stall them.
    for i, a in enumerate(devices):
        for j, b in enumerate(devices):
            if i == j:
                continue
            slower = max(a.link, b.link, key=lambda x: x.one_way_latency_s)
            latency = latency_s(i, j) if latency_s else slower.one_way_latency_s
            if random_delay and slower.delay_spread:
                latency = slower.software_delay_s
            if slower.graphics_waits:
                latency -= slower.software_delay_s  # paid in the two copy steps
            receive = b.link.rate_send_Bps if b.link.duplex == "shared" else b.link.rate_receive_Bps
            rate = min(a.link.rate_send_Bps, receive)
            if a.link.medium == b.link.medium == "cable":
                # one cable per pair; a shared one carries both directions
                both = "shared" in (a.link.duplex, b.link.duplex)
                cable = f"cable/{min(i, j)}-{max(i, j)}" if both else f"cable/{i}-{j}"
                if not (both and i > j):
                    resource(cable, "rate", "byte/s", rate, order)
                demands = (cable,)
            else:
                demands = (
                    f"d{i}/up",
                    f"d{j}/up" if b.link.duplex == "shared" else f"d{j}/down",
                )
                if "air" in (a.link.medium, b.link.medium):
                    demands += ("air",)
            copy_route(
                f"net/{i}-{j}",
                f"d{i}/buf" if a.link.graphics_waits else pool_ids(i, a)[1],
                f"d{j}/buf" if b.link.graphics_waits else pool_ids(j, b)[1],
                "copy",
                rate,
                demands,
                latency=latency,
                kind="network",
            )
    return HardwareSpec.model_validate(
        {
            "name": name,
            "synthetic": not all(d.device_class.published for d in devices),
            "resources": resources,
            "nodes": nodes,
            "channels": channels,
            "routes": routes,
            "kernel_profiles": kernels,
        }
    )


def catalogue(seed):
    """Named example clusters written by the command line."""
    out = {}
    for tier, link in NETWORK_TIERS.items():
        for n in (2, 4, 8):
            out[f"mini{n}-{tier}"] = make_devices(("mini",) * n, link, seed=seed)
        out[f"mixed4-{tier}"] = make_devices(
            ("gpu_desktop", "mini", "mini", "laptop"), link, seed=seed
        )
    out["mini1"] = make_devices(("mini",), NETWORK_TIERS["lan"], seed=seed)
    out["gpu_desktop1"] = make_devices(("gpu_desktop",), NETWORK_TIERS["lan"], seed=seed)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/profiles")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jitter", type=float, default=0.0)
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    named = catalogue(args.seed)
    for name, devices in named.items():
        if args.jitter:
            devices = make_devices(
                [d.device_class.name for d in devices],
                devices[0].link,
                seed=args.seed,
                jitter=args.jitter,
            )
        hardware = build_hardware(name, devices)
        (root / f"{name}.yaml").write_text(
            yaml.safe_dump(hardware.model_dump(mode="json"), sort_keys=False)
        )
    print(f"{len(named)} synthetic profiles written to {root}")


if __name__ == "__main__":
    main()
