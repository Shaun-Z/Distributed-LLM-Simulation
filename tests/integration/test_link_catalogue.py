"""The links inside a home (experiments/link_sources.json) and the hardware built from them."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from distributed_llm_simulation import Lowerer, SimulationConfig, Simulator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.scenarios import (
    LINK_SOURCES,
    Link,
    build_hardware,
    make_devices,
    named_link,
    random_delays,
)
from experiments.workloads import pipeline

CATALOGUE = json.loads(LINK_SOURCES.read_text())
USABLE = {entry["id"]: entry for entry in CATALOGUE["links"] if entry["usable"]}
PAIRS = [
    (link_id, row["program"], row["machines"])
    for row in CATALOGUE["software_delay"]
    for link_id in row["links"]
    if link_id in USABLE
]


def routes(link, count=2):
    hardware = build_hardware("h", make_devices(("mini",) * count, link))
    channels = {c.id: c for c in hardware.channels if c.kind == "network"}
    capacity = {r.id: r.capacity for r in hardware.resources}
    return channels, capacity


def demands(channel):
    return {rid for rid, _ in channel.resource_demands}


def test_every_value_has_a_basis_and_known_sources():
    for entry in CATALOGUE["links"]:
        for key in ("wire_delay_s", "rate_send_Bps", "rate_receive_Bps"):
            value = entry[key]
            assert value["low"] <= value["main"] <= value["high"]
            assert value["basis"] in CATALOGUE["basis_meanings"]
            assert set(value["sources"]) <= set(CATALOGUE["sources"])
    for row in CATALOGUE["software_delay"]:
        assert set(row["software_delay_s"]["sources"]) <= set(CATALOGUE["sources"])


@pytest.mark.parametrize(("link_id", "program", "machines"), PAIRS)
def test_every_listed_link_builds_hardware(link_id, program, machines):
    for case in ("best", "main", "worst"):
        link = named_link(link_id, program, machines, case)
        channels, capacity = routes(link)
        assert channels["net/0-1"].latency_s == link.one_way_latency_s
        assert channels["net/0-1"].payload_Bps <= link.rate_send_Bps
        assert demands(channels["net/0-1"]) <= set(capacity)


def test_a_measured_figure_that_includes_the_wire_is_not_added_twice():
    assert named_link("tb5_rdma", "mlx").one_way_latency_s == pytest.approx(21.3e-6)
    assert named_link("eth10", "mlx").one_way_latency_s == pytest.approx(210.9e-6)


@pytest.mark.parametrize(("link_id", "program", "machines"), PAIRS)
def test_the_total_delay_counts_the_wire_once(link_id, program, machines):
    (row,) = [
        row
        for row in CATALOGUE["software_delay"]
        if (row["program"], row["machines"]) == (program, machines) and link_id in row["links"]
    ]
    for case, key in (("best", "low"), ("main", "main"), ("worst", "high")):
        figure = row["software_delay_s"][key]
        wire = USABLE[link_id]["wire_delay_s"][key]
        expected = figure if row["includes_wire_delay"] else wire + figure
        total = named_link(link_id, program, machines, case).one_way_latency_s
        assert total == pytest.approx(expected)


def test_what_transfers_compete_for():
    cable, _ = routes(named_link("tb5_tcp"), 3)
    assert demands(cable["net/0-1"]) == {"cable/0-1"}
    assert demands(cable["net/0-2"]) == {"cable/0-2"}
    air, capacity = routes(named_link("wifi7"), 3)
    assert "air" in demands(air["net/0-1"]) and "air" in demands(air["net/2-0"])
    assert capacity["air"] == named_link("wifi7").rate_send_Bps
    half, capacity = routes(named_link("usb2"))
    assert demands(half["net/0-1"]) == demands(half["net/1-0"]) == {"d0/up", "d1/up"}
    assert "d0/down" not in capacity


def test_more_computers_than_the_ports_allow_is_an_error():
    with pytest.raises(ValueError, match="at most 4"):
        routes(named_link("tb5_tcp"), 5)


def test_a_link_without_a_figure_is_an_error():
    with pytest.raises(ValueError, match="no software delay"):
        named_link("eth10", "vllm")
    with pytest.raises(ValueError, match="Not usable"):
        named_link("usb3_bridge")


def test_software_delay_is_part_of_the_total():
    link = Link("x", 0.037, 1.0, 1.0, software_delay_s=0.007)
    assert link.wire_delay_s == pytest.approx(0.03)
    with pytest.raises(ValueError, match="part of the total"):
        replace(link, software_delay_s=0.05)


def simulate(link, count=3, random=False):
    """A small pipeline of three stages over ``link``; returns the result of the run."""
    devices = make_devices(("mini",) * count, link)
    hardware = build_hardware("h", devices, random_delay=random)
    workload, plan = pipeline(
        devices, model="7b", prompt_length=8, decode_steps=4, fuse_stages=True
    )
    processes = random_delays(devices, 7, 5.0) if random else ()
    config = SimulationConfig(network_mode="fluid", latency_processes=processes)
    result = Simulator(hardware, config=config).run(Lowerer(hardware).compile(workload, plan))
    assert result.status == "SUCCESS", result.failure_reason
    return result


@pytest.mark.parametrize("link_id", sorted(USABLE))
def test_a_run_finishes_over_every_link(link_id):
    program = "mlx" if link_id == "tb5_rdma" else "llama.cpp"
    machines = "other" if link_id == "usb4_rdma" else "Macs"
    try:
        link = named_link(link_id, program, machines)
    except ValueError as error:
        pytest.skip(str(error))
    assert simulate(link).finish_time_s > 0


def test_a_waiting_graphics_unit_costs_time_only_where_it_has_other_work():
    free = named_link("eth1", "llama.cpp")
    held = named_link("eth1", "llama.cpp", graphics_waits=True)
    assert simulate(held).finish_time_s == pytest.approx(simulate(free).finish_time_s, rel=0.05)


def test_random_delays_are_the_same_for_the_same_seed_and_move_the_run():
    link = named_link("wifi6", "llama.cpp")
    devices = make_devices(("mini",) * 2, link)
    assert random_delays(devices, 3, 0.1) == random_delays(devices, 3, 0.1)
    assert random_delays(devices, 3, 0.1) != random_delays(devices, 4, 0.1)
    hardware = build_hardware("h", devices, random_delay=True)
    channel = next(c for c in hardware.channels if c.id == "net/0-1")
    assert channel.latency_s == pytest.approx(link.software_delay_s)
    assert simulate(link, random=True).finish_time_s != simulate(link).finish_time_s
