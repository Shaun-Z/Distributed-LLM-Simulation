"""Hand-checkable links that send one transfer at a time without being held by the delay."""

import pytest
from test_engine import ends, flow, network, run_flows
from test_transformer_wan import BACKWARD_S, FORWARD_S, FREE, two_devices

from distributed_llm_simulation import Lowerer, SimulationConfig, Simulator
from distributed_llm_simulation.models.network import CapacityProcess, LatencyProcess
from distributed_llm_simulation.spec import HardwareSpec, ResourceSpec
from distributed_llm_simulation.spec.base import SpecError
from distributed_llm_simulation.workloads import (
    TransformerConfig,
    TransformerWorkloadBuilder,
    llm_metrics,
)


def link(rid="bw", policy="fifo"):
    return ResourceSpec(id=rid, kind="rate", unit="byte/s", capacity=100, policy=policy)


def run(flows, policy="fifo", **kwargs):
    """Flows over one link of 100 byte/s."""
    return run_flows(flows, hardware=network(resources=[link(policy=policy)]), **kwargs)


def delayed(aid, size, delay, release=0, demands=(("bw", 1),)):
    return flow(aid, size, release, demands).model_copy(update={"setup_s": delay})


def trace(*points):
    return (CapacityProcess(resource_id="bw", points=points),)


@pytest.mark.parametrize(
    "sizes,in_line,sharing",
    [
        ((100, 100), (1, 2), (2, 2)),
        ((300, 100), (3, 4), (4, 2)),  # the small one does not overtake
        ((100, 200, 300), (1, 3, 6), (3, 5, 6)),
    ],
)
def test_transfers_go_one_after_the_other_and_the_link_does_the_same_work(sizes, in_line, sharing):
    flows = [flow(str(i), size) for i, size in enumerate(sizes)]
    fifo, shared = run(flows), run(flows, "shared")
    assert tuple(ends(fifo).values()) == pytest.approx(in_line)
    assert tuple(ends(shared).values()) == pytest.approx(sharing)
    for result in (fifo, shared):
        assert result.makespan_s == pytest.approx(sum(sizes) / 100)
        assert result.resources[0]["service_integral"] == pytest.approx(sum(sizes))
        assert result.metrics["bytes_transferred"] == sum(sizes)


def test_delays_overlap_and_do_not_hold_the_link():
    flows = [delayed(str(i), 100, 5) for i in range(3)]
    assert list(ends(run(flows)).values()) == pytest.approx([6, 7, 8])
    held = run(flows, "shared", mode="exclusive")  # here the delay occupies the link
    assert list(ends(held).values()) == pytest.approx([6, 12, 18])


def test_equal_delays_give_the_times_of_sending_first_and_travelling_afterwards():
    flows = [delayed("a", 300, 5), delayed("b", 100, 5, 1), delayed("c", 100, 5, 7)]
    # The link sends a over 0-3, b over 3-4 and c over 7-8. Each arrives 5 s later.
    assert ends(run(flows)) == pytest.approx({"a": 8, "b": 9, "c": 13})


def test_order_is_end_of_delay_then_start_then_plan():
    # Listed first but ready last.
    assert ends(run([flow("late", 100, 1), flow("early", 300)])) == {"late": 4, "early": 3}
    # a is ready first, but b leaves its delay first and is not interrupted at t=3.
    assert ends(run([delayed("a", 100, 3), delayed("b", 500, 0, 1)])) == {"a": 7, "b": 6}
    # Both delays end at t=2: the earlier start goes first, against plan order.
    assert ends(run([delayed("a", 100, 1, 1), delayed("b", 100, 2)])) == {"a": 4, "b": 3}


def test_varying_delay_is_read_at_the_start_and_sets_the_place_in_line():
    # As for every latency trace, the channel's own rate is named "channel:<id>".
    up = [link("channel:up")]
    flows = [flow("a", 100, 0, (("channel:up", 1),)), flow("b", 300, 1, (("channel:up", 1),))]
    late = LatencyProcess(channel_id="up", points=((0, 2), (0.5, 0)))
    result = run_flows(flows, hardware=network(resources=up), latency_processes=(late,))
    assert ends(result) == {"a": 5, "b": 4}


def test_changing_bandwidth_applies_to_the_one_that_sends():
    flows = [flow("a", 100), flow("b", 100)]
    assert ends(run(flows, processes=trace((0, 100), (1, 50)))) == {"a": 1, "b": 3}
    # Down from 0.5 s to 2.5 s: a keeps its place and its 50 bytes.
    down = trace((0, 100), (0.5, 0), (2.5, 100))
    assert ends(run(flows, processes=down)) == {"a": 3, "b": 4}


def test_link_down_at_the_start_keeps_the_order_of_arrival():
    # Both arrive while the link is down until t=2; the plan lists the later one first.
    flows = [flow("late", 100, 1), flow("early", 100, 0.5)]
    result = run(flows, processes=trace((0, 0), (2, 100)))
    assert ends(result) == {"late": 4, "early": 3}


def test_link_that_stays_down_is_reported():
    result = run([flow("a", 100), flow("b", 100)], processes=trace((0, 100), (0.5, 0)))
    assert (result.status, result.failure_reason) == ("NO_PROGRESS", "PERMANENT_ZERO_CAPACITY")
    assert [r["served_work"] for r in result.timeline] == [50, 0]


def test_only_the_links_that_ask_for_it_form_a_line():
    flows = [
        flow("a", 100, demands=(("up0", 1), ("down", 1))),
        flow("b", 100, demands=(("up1", 1), ("down", 1))),
        flow("c", 100, demands=(("up1", 1),)),
    ]
    both = [link("up0"), link("up1"), link("down", "shared")]
    # a and b share the download at 50 byte/s. c waits for b.
    assert ends(run_flows(flows, hardware=network(resources=both))) == {"a": 2, "b": 2, "c": 3}


def test_a_transfer_waits_until_it_is_first_in_every_line():
    flows = [
        flow("x", 200, demands=(("x", 1),)),
        flow("xy", 100, demands=(("x", 1), ("y", 1))),
        flow("y", 100, demands=(("y", 1),)),
    ]
    # y could send at once but stands behind xy, which waits for x.
    result = run_flows(flows, hardware=network(resources=[link("x"), link("y")]))
    assert ends(result) == {"x": 2, "xy": 3, "y": 4}


def test_first_in_line_keeps_its_place_while_something_else_slows_it():
    links = [link("up"), link("down", "shared")]
    slow = (CapacityProcess(resource_id="down", points=((0, 25),)),)
    flows = [
        flow("first", 100, demands=(("up", 1), ("down", 1))),
        flow("second", 100, demands=(("up", 1),)),
    ]
    # first gets 25 byte/s from the download. The other 75 byte/s of the upload stay idle.
    result = run_flows(flows, hardware=network(resources=links), processes=slow)
    assert ends(result) == {"first": 4, "second": 5}
    # The same if its own maximum rate is the limit.
    capped = [flow("first", 100).model_copy(update={"max_rate": 25}), flow("second", 100)]
    assert ends(run(capped)) == {"first": 4, "second": 5}
    # If the download never comes back, second does not start although its link is free.
    gone = (CapacityProcess(resource_id="down", points=((0, 0),)),)
    result = run_flows(flows, hardware=network(resources=links), processes=gone)
    assert (result.status, result.failure_reason) == ("NO_PROGRESS", "PERMANENT_ZERO_CAPACITY")
    assert [r["served_work"] for r in result.timeline] == [0, 0]


def test_unsupported_uses_are_rejected():
    with pytest.raises(SpecError, match="network_mode fluid"):
        run([flow("a", 100)], mode="exclusive")
    with pytest.raises(ValueError, match="INVALID_POLICY"):
        ResourceSpec(id="s", kind="slots", unit="count", capacity=1, policy="fifo")


def test_second_computer_starts_earlier_when_prompts_are_sent_in_turn():
    # Two prompts of 1024 B leave gpu0 at t=0 at 1000 B/s. gpu1 needs 1.6 s for each.
    def first_tokens(policy):
        spec = two_devices(ops_per_s=(FREE, 848_000)).model_dump()
        spec["resources"] = [
            *spec["resources"],
            dict(id="up0", kind="rate", unit="byte/s", capacity=1000, policy=policy),
        ]
        for channel in spec["channels"]:
            if channel["id"] == "wan01":
                channel["resource_demands"] = (("up0", 1.0),)
        hardware = HardwareSpec.model_validate(spec)
        config = TransformerConfig(layers=4, decode_steps=0, microbatches=2, fuse_stages=True)
        workload, plan = TransformerWorkloadBuilder(config).build(
            stages=(("gpu0",), ("gpu1",)), pools=(("mem0",), ("mem1",))
        )
        result = Simulator(hardware, config=SimulationConfig(network_mode="fluid")).run(
            Lowerer(hardware).compile(workload, plan)
        )
        return [r["ttft_s"] for r in llm_metrics(result)["requests"]]

    back = BACKWARD_S + 0.004
    arrive = FORWARD_S + 1.024
    assert first_tokens("fifo") == pytest.approx([arrive + 1.6 + back, arrive + 2 * 1.6 + back])
    both = FORWARD_S + 2.048
    assert first_tokens("shared") == pytest.approx([both + 1.6 + back, both + 2 * 1.6 + back])
