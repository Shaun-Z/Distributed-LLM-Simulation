"""Hand-checkable semantics of time-varying channel latency."""

import json

import pytest

from distributed_llm_simulation import SimulationConfig, Simulator, load_hardware
from distributed_llm_simulation.application import run_experiment
from distributed_llm_simulation.cli import main
from distributed_llm_simulation.compiler.execution import ActivitySpec, ExecutionPlan
from distributed_llm_simulation.models.network import (
    CapacityProcess,
    LatencyProcess,
    markov_capacity,
    markov_latency,
)
from distributed_llm_simulation.spec import HardwareSpec, ResourceSpec
from distributed_llm_simulation.workloads import (
    DAGBuilder,
    TransformerConfig,
    TransformerWorkloadBuilder,
)

RATES = ((0, 5), (20, 0))


def transfers(*flows, points=None, channels=("a",), mode="fluid", **config):
    """Run (start time, bytes) flows over channels of 1000 byte/s and 0.1 s latency each."""
    hardware = HardwareSpec(
        name="links",
        resources=tuple(
            ResourceSpec(id=f"channel:{c}", kind="rate", unit="byte/s", capacity=1000)
            for c in channels
        ),
        nodes=(),
    )
    plan = ExecutionPlan(
        activities=tuple(
            ActivitySpec(
                id=f"f{i}",
                kind="transfer",
                total_work=size,
                work_unit="byte",
                rate_demands=tuple((f"channel:{c}", 1) for c in channels),
                release_s=start,
                setup_s=0.1 * len(channels),
            )
            for i, (start, size) in enumerate(flows)
        )
    )
    processes = tuple(LatencyProcess(channel_id=c, points=p) for c, p in (points or {}).items())
    config = SimulationConfig(network_mode=mode, latency_processes=processes, **config)
    return Simulator(hardware, config=config).run(plan)


def ends(result):
    return [row["finish_s"] for row in result.timeline]


def test_value_is_read_once_when_the_transfer_starts():
    # Starts at 0 with 1 s extra: 1 + 0.1 + 0.1 s of bytes. The drop at 0.5 is ignored.
    result = transfers((0, 100), points={"a": ((0, 1), (0.5, 0))})
    assert ends(result) == pytest.approx([1.2])
    assert result.timeline[0]["setup_s"] == pytest.approx(1.1)
    started = next(r for r in result.trace if r["event_type"] == "ACTIVITY_STARTED")
    assert started["extra_latency_s"] == 1
    # A change at the very instant of the start already applies.
    assert ends(transfers((0.5, 100), points={"a": ((0, 1), (0.5, 0))})) == pytest.approx([0.7])


def test_later_transfer_can_overtake_unless_the_link_is_exclusive():
    flows = ((0, 100), (0.2, 100))
    points = {"a": ((0, 1), (0.1, 0))}
    assert ends(transfers(*flows, points=points)) == pytest.approx([1.2, 0.4])
    # Exclusive mode holds the link through the first transfer's whole delay.
    assert ends(transfers(*flows, points=points, mode="exclusive")) == pytest.approx([1.2, 1.4])


def test_extra_delays_add_up_along_a_route():
    points = {"a": ((0, 0.25),), "b": ((0, 0.5),)}
    assert ends(transfers((0, 100), points=points, channels=("a", "b"))) == pytest.approx([1.05])


def test_latency_and_capacity_traces_combine():
    # 0.1 + 0.3 s of delay, then 600 B at 1000 B/s until t=1, then 100 B/s for 400 B.
    capacity = CapacityProcess(resource_id="channel:a", points=((0, 1000), (1, 100)))
    result = transfers((0, 1000), points={"a": ((0, 0.3),)}, capacity_processes=(capacity,))
    assert ends(result) == pytest.approx([5.0])


def test_latency_trace_with_zero_capacity_and_recovery():
    capacity = CapacityProcess(resource_id="channel:a", points=((0, 1000), (0.5, 0), (1, 1000)))
    result = transfers(
        (0, 400),
        (0.6, 400),
        points={"a": ((0, 0.2), (0.4, 5))},
        capacity_processes=(capacity,),
    )
    # The first sends 200 B between 0.3 and 0.5 s, then the last 200 B after 1 s.
    # The second starts during the outage with 5.1 s of setup, then sends for 0.4 s.
    assert result.status == "SUCCESS"
    assert ends(result) == pytest.approx([1.2, 6.1])


def test_route_selection_uses_declared_latency(tmp_path):
    data = load_hardware("profiles/hardware/two_hosts.yaml").model_dump()
    fast = next(channel for channel in data["channels"] if channel["id"] == "hbm_01")
    fast.update(latency_s=0.05, payload_Bps=1000)
    data["channels"] += ({**fast, "id": "slow", "latency_s": 0.1},)
    route = next(route for route in data["routes"] if route["id"] == "hbm_01")
    data["routes"] = (route, {**route, "id": "slow", "channel_ids": ("slow",)})
    hardware = HardwareSpec.model_validate(data)

    builder = DAGBuilder("latency routing")
    source = builder.tensor("source", 400, pools=("hbm0",))
    target = builder.tensor("target", 4)
    builder.op("consume", [source], [target], "gpu1", duration_s=0)
    workload, placement = builder.build()
    latency = LatencyProcess(channel_id="hbm_01", points=((0, 10),))
    config = SimulationConfig(network_mode="fluid", latency_processes=(latency,))
    result = run_experiment(hardware, workload, placement, config, tmp_path)

    assert result.status == "SUCCESS"
    (transfer,) = [row for row in result.timeline if row["kind"] == "transfer"]
    start = next(
        row
        for row in result.trace
        if row["event_type"] == "ACTIVITY_STARTED" and row["activity_id"] == transfer["activity_id"]
    )
    assert "channel:hbm_01" in start["resource_ids"]
    assert transfer["finish_s"] == pytest.approx(10.45)


def test_zero_trace_changes_no_result():
    flows = ((0, 100), (0.05, 300), (0.2, 50))
    plain, zero = transfers(*flows), transfers(*flows, points={"a": ((0, 0), (0.1, 0))})
    assert zero.timeline == plain.timeline
    assert zero.resources == plain.resources
    assert (plain.metrics["model_level"], zero.metrics["model_level"]) == ("B", "C")


def test_unused_latency_keeps_configuration_hash_and_file_format():
    config = SimulationConfig(network_mode="fluid")
    assert "latency_processes" not in config.model_dump(mode="json")
    # Recorded before latency traces existed.
    assert config.digest() == "3793b113231983de649f3cc4c79214c96f4e434cc0703c861d0d72e17cb1fd2d"


def test_invalid_processes_are_rejected():
    for points in ({"missing": ((0, 1),)}, {"a": ((1, 1),)}, {"a": ((0, 1), (0, 2))}):
        with pytest.raises(ValueError, match="INVALID_TRACE"):
            transfers((0, 1), points=points)
    with pytest.raises(ValueError):
        LatencyProcess(channel_id="a", points=((0, -0.1),))
    twice = (LatencyProcess(channel_id="a", points=((0, 1),)),) * 2
    with pytest.raises(ValueError, match="DUPLICATE_PROCESS"):
        Simulator(
            HardwareSpec(
                name="link",
                resources=(ResourceSpec(id="channel:a", kind="rate", unit="byte/s", capacity=1),),
                nodes=(),
            ),
            config=SimulationConfig(latency_processes=twice),
        ).run(ExecutionPlan(activities=()))


def test_markov_latency_is_reproducible_and_independent():
    chain = {"horizon_s": 100, "transition_rates": RATES}
    first, again, other = (
        markov_latency(c, seed=7, extra_latencies_s=(0, 0.05), **chain) for c in ("a", "a", "b")
    )
    assert first == again and first.points != other.points
    assert {v for _, v in first.points} == {0, 0.05}
    # A capacity process of the same name and seed must not share its random numbers.
    capacity = markov_capacity("a", seed=7, capacities=(1, 2), **chain)
    assert first.points[1][0] != capacity.points[1][0]


def test_saved_run_replays_and_records_the_environment(tmp_path, capsys):
    hardware = load_hardware("profiles/hardware/two_hosts.yaml")
    workload, plan = TransformerWorkloadBuilder(TransformerConfig(microbatches=2)).build(
        stages=(("gpu0",), ("gpu1",)), pools=(("hbm0",), ("hbm1",))
    )
    latency = markov_latency(
        "hbm_01",
        seed=1,
        horizon_s=1e-3,
        extra_latencies_s=(0, 1e-4),
        transition_rates=((0, 2e4), (2e4, 0)),
    )
    config = SimulationConfig(network_mode="fluid", latency_processes=(latency,))
    result = run_experiment(hardware, workload, plan, config, tmp_path)
    assert result.metrics["model_level"] == "D"
    assert main(["replay", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["replay_matches"]
    rows = [
        json.loads(line) for line in (tmp_path / "environment_trace.jsonl").read_text().splitlines()
    ]
    assert [(r["sim_time"], r["extra_latency_s"]) for r in rows] == list(latency.points)
    assert not (tmp_path / "bounds.json").exists()
