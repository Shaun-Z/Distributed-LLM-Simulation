"""Hand-checkable times on every kind of link between computers, all at 100 byte/s."""

import pytest

from distributed_llm_simulation import Lowerer, SimulationConfig, Simulator
from distributed_llm_simulation.models.network import LatencyProcess
from distributed_llm_simulation.spec import HardwareSpec
from distributed_llm_simulation.workloads.synthetic import DAGBuilder

PAIRS = [(i, j) for i in range(4) for j in range(4) if i != j]


def link(src, dst, demands=(), latency=0, rate=100, slot=None):
    return dict(src=src, dst=dst, demands=demands, latency=latency, rate=rate, slot=slot)


def computers(count, links, rates=(), buffers=()):
    """``count`` computers with memory m<i>; ``rates`` maps a resource to its byte/s."""
    resources = [
        dict(id=rid, kind="rate", unit="byte/s", capacity=rate) for rid, rate in dict(rates).items()
    ]
    nodes, kernels, channels, routes = [], [], [], []
    for pool in [f"m{i}" for i in range(count)] + list(buffers):
        resources.append(dict(id=f"{pool}/cap", kind="storage", unit="byte", capacity=10**6))
        nodes.append(
            dict(id=pool, kind="memory", physical_pool_id=pool, capacity_resource_id=f"{pool}/cap")
        )
    for i in range(count):
        resources.append(dict(id=f"slot{i}", kind="slots", unit="count", capacity=1))
        kernels.append(
            dict(
                id=f"k{i}",
                op_type="gemm",
                input_dtype="fp32",
                accumulate_dtype="fp32",
                output_dtype="fp32",
                model="calibrated_duration",
                duration_s=0,
                slot_resource_id=f"slot{i}",
            )
        )
        nodes.append(
            dict(
                id=f"g{i}",
                kind="compute",
                device_type="gpu",
                resource_ids=[f"slot{i}"],
                accessible_pool_ids=[f"m{i}"],
                kernel_profile_ids=[f"k{i}"],
            )
        )
    for x in links:
        cid = f"{x['src']}-{x['dst']}"
        channels.append(
            dict(
                id=cid,
                src=x["src"],
                dst=x["dst"],
                kind="link",
                allowed_operations=["copy"],
                payload_Bps=x["rate"],
                latency_s=x["latency"],
                resource_demands=x["demands"],
            )
        )
        slots = [[x["slot"], 1]] if x["slot"] else []
        routes.append(dict(id=cid, channel_ids=[cid], slot_demands=slots))
    return HardwareSpec.model_validate(
        dict(
            name="links",
            resources=resources,
            nodes=nodes,
            channels=channels,
            routes=routes,
            kernel_profiles=kernels,
        )
    )


def arrivals(hardware, messages, busy=None, **config):
    """When each (from, to) message of 100 bytes has arrived; ``busy`` computer works 1 s."""
    b = DAGBuilder("messages")
    if busy is not None:
        b.tensor("own", 1)
        b.op("own", [], ["own"], f"g{busy}", duration_s=1)
    for n, (src, dst) in enumerate(messages):
        b.tensor(f"message{n}", 100, pools=(f"m{src}",))
        b.tensor(f"done{n}", 1)
        b.op(f"receive{n}", [f"message{n}"], [f"done{n}"], f"g{dst}", duration_s=0)
    execution = Lowerer(hardware).compile(*b.build())
    result = Simulator(hardware, config=SimulationConfig(network_mode="fluid", **config)).run(
        execution
    )
    assert result.status == "SUCCESS"
    ends = {r["op_id"]: r["finish_s"] for r in result.timeline}
    return [ends[f"receive{n}"] for n in range(len(messages))]


def mesh(demands):
    return [link(f"m{i}", f"m{j}", demands(i, j)) for i, j in PAIRS]


BOTH_WAYS, TWO_PAIRS, TO_ALL = [(0, 1), (1, 0)], [(0, 1), (2, 3)], [(0, 1), (0, 2), (0, 3)]
PORTS = {f"{way}{i}": 100 for way in ("up", "down") for i in range(4)}


@pytest.mark.parametrize(
    "rates,demands,messages,expected",
    [
        # A port of its own for each computer, both directions at once.
        (PORTS, lambda i, j: ((f"up{i}", 1), (f"down{j}", 1)), BOTH_WAYS, [1, 1]),
        (PORTS, lambda i, j: ((f"up{i}", 1), (f"down{j}", 1)), TO_ALL, [3, 3, 3]),
        # Both directions of a port share one budget.
        ({f"p{i}": 100 for i in range(4)}, lambda i, j: ((f"p{i}", 1), (f"p{j}", 1)), BOTH_WAYS, [2, 2]),
        # Air: everybody shares one budget, twice for each message through an access point.
        ({"air": 100}, lambda i, j: (("air", 1),), TWO_PAIRS, [2, 2]),
        ({"air": 100}, lambda i, j: (("air", 2),), [(0, 1)], [2]),
        # A cable for each pair, then with a controller for all cables of one computer.
        ({}, lambda i, j: (), TO_ALL, [1, 1, 1]),
        ({f"c{i}": 200 for i in range(4)}, lambda i, j: ((f"c{i}", 1),), TO_ALL, [1.5] * 3),
    ],
)  # fmt: skip
def test_what_shares_a_budget(rates, demands, messages, expected):
    assert arrivals(computers(4, mesh(demands), rates), messages) == pytest.approx(expected)


def test_missing_cable_is_forwarded_after_the_whole_message():
    chain = [link("m0", "m1"), link("m1", "m2")]
    assert arrivals(computers(3, chain), [(0, 2)]) == pytest.approx([2])


@pytest.mark.parametrize(
    "busy,holds,expected", [(None, True, 3.95), (0, False, 3.95), (0, True, 4.95)]
)
def test_software_time_can_wait_for_the_graphics_unit(busy, holds, expected):
    # Copy 0.5 + 0.1 s, wire 2 + 1 s, copy 0.25 + 0.1 s. The sender's own work takes 1 s
    # and delays the message only if copying needs the graphics unit.
    steps = [
        link("m0", "b0", latency=0.5, rate=1000, slot="slot0" if holds else None),
        link("b0", "b1", latency=2),
        link("b1", "m1", latency=0.25, rate=1000, slot="slot1" if holds else None),
    ]
    hardware = computers(2, steps, buffers=("b0", "b1"))
    assert arrivals(hardware, [(0, 1)], busy=busy) == pytest.approx([expected])


def test_each_message_reads_its_own_delay():
    hardware = computers(3, [link("m0", "m1"), link("m1", "m2")])
    # The second hop starts at 1.3 s, when its channel's extra delay is 0.7 s.
    delays = tuple(
        LatencyProcess(channel_id=cid, points=((0, 0.3), (1, 0.7), (2, 0)))
        for cid in ("m0-m1", "m1-m2")
    )
    assert arrivals(hardware, [(0, 2)], latency_processes=delays) == pytest.approx([1.3 + 1.7])
