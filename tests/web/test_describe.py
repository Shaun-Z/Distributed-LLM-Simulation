import json
import math
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from distributed_llm_simulation import SimulationConfig, load_hardware
from distributed_llm_simulation.application import run_experiment
from distributed_llm_simulation.web.app import create_app
from distributed_llm_simulation.web.describe import (
    data_moved,
    down_times,
    resources_of,
    sequence_load,
    setup_facts,
    time_split,
    token_summary,
)
from distributed_llm_simulation.workloads import TransformerConfig, TransformerWorkloadBuilder

RUN_DIR = "studies/latency/pipeline/seed0"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("workbench")
    hardware = load_hardware("profiles/hardware/two_hosts.yaml")
    workload, placement = TransformerWorkloadBuilder(TransformerConfig(decode_steps=3)).build(
        stages=(("gpu0",), ("gpu1",)), pools=(("hbm0",), ("hbm1",))
    )
    config = SimulationConfig(network_mode="fluid", seed=7)
    run_experiment(hardware, workload, placement, config, root / "runs" / RUN_DIR)
    run = {"seed": 7, "run_dir": RUN_DIR, "status": "SUCCESS", "command": "uv run example"}
    study = {
        "schema_version": 1,
        "id": "latency",
        "title": "Latency",
        "question": "?",
        "status": "example",
        "synthetic_hardware": True,
        "variables": [{"key": "latency_ms", "label": "Latency", "unit": "ms"}],
        "metrics": [],
        "series": [{"key": "pipeline", "label": "Pipeline", "role": "candidate"}],
        "thresholds": [],
        "charts": [],
        "points": [
            {
                "series": "pipeline",
                "x": {"latency_ms": 20},
                "n_runs": 1,
                "n_success": 1,
                "n_failed": 0,
                "stochastic": False,
                "metrics": {},
                "runs": [run],
            }
        ],
    }
    (root / "results/latency").mkdir(parents=True)
    (root / "results/latency/study.json").write_text(json.dumps(study))
    with TestClient(create_app(root / "runs", studies_dir=root / "results")) as found:
        yield found


def test_a_run_knows_its_study_and_token_times(client):
    (row,) = client.get("/api/runs").json()
    assert row["study"]["title"] == "Latency" and row["study"]["series"] == "Pipeline"
    assert row["study"]["where"] == [{"label": "Latency", "value": 20, "unit": "ms"}]
    assert row["synthetic_hardware"] is True
    detail = client.get("/api/runs/" + row["id"]).json()
    request = detail["llm_metrics"]["requests"][0]
    assert row["tokens"]["tpot_s"] == {"n": 1, "p50": request["tpot_s"], "max": request["tpot_s"]}
    assert detail["study"] == row["study"]


def test_setup_describes_only_what_was_used(client):
    (row,) = client.get("/api/runs").json()
    setup = {f["label"]: f["value"] for f in client.get("/api/runs/" + row["id"]).json()["setup"]}
    # The profile has two CPUs as well, but the placement uses the GPUs only.
    assert setup["Devices used"] == "2 GPU on 2 hosts"
    assert setup["Memory bandwidth of each device"] == [600e9, 600e9]
    assert setup["Requests"] == 1 and setup["Seed"] == 7 and setup["Scheduler"] == "fifo"
    assert setup["Tokens generated per request"] == [4, 4]
    model = TransformerConfig(decode_steps=3)
    assert setup["Prompt tokens per request"] == [model.prompt_length] * 2
    assert setup["Model weights"] > 0
    assert "Weights kept in main memory for the processor" not in setup


@pytest.mark.parametrize("batch, prompt", [(1, 64), (3, 64), (1, 100)])
def test_the_prompt_length_does_not_depend_on_the_batch(batch, prompt):
    config = TransformerConfig(decode_steps=1, batch=batch, prompt_length=prompt)
    workload, _ = TransformerWorkloadBuilder(config).build(stages=(("gpu0",),), pools=(("hbm0",),))
    weights, prompts = sequence_load(workload.model_dump(mode="json")["tensors"])
    assert prompts == [prompt, prompt] and weights > 0
    # Without a second step nothing tells the size of one token.
    config = replace(config, decode_steps=0)
    workload, _ = TransformerWorkloadBuilder(config).build(stages=(("gpu0",),), pools=(("hbm0",),))
    assert sequence_load(workload.model_dump(mode="json")["tensors"])[1] is None


@pytest.mark.parametrize(
    "processes, expected",
    [
        ({}, "constant"),
        ({"capacity_processes": [{}]}, "varying bandwidth"),
        ({"latency_processes": [{}]}, "varying delay"),
        ({"capacity_processes": [{}], "latency_processes": [{}]}, "varying bandwidth and delay"),
    ],
)
def test_a_changing_delay_is_not_called_constant(processes, expected):
    hardware = load_hardware("profiles/hardware/two_hosts.yaml")
    markers = [["token_0", "t0"], ["token_1", "t1"], ["batch_8", "t0"]]
    workload = {
        "name": "w",
        "operators": [],
        "requests": [{"id": "r", "arrival_s": 0, "markers": markers}],
    }
    placement = {"op_compute": [["a", "gpu0"], ["b", "gpu1"]]}
    facts = setup_facts(hardware, workload, placement, processes)
    found = {f["label"]: f["value"] for f in facts}
    assert found["Network over time"] == expected
    assert found["Tokens generated per request"] == [2, 2]
    # One batch to the engine, eight requests to its users.
    assert found["Requests per batch"] == [8, 8] and found["Requests"] == 8


def test_the_part_of_the_model_on_the_processor_is_named():
    hardware = load_hardware("profiles/hardware/two_hosts.yaml")
    cpu = next(n.id for n in hardware.nodes if n.device_type == "cpu")
    sizes = {"weights/a": 5, "weights/b": 7}
    read = {0: 6, 1: 2}
    workload = {
        "name": "w",
        "operators": [
            {
                "id": f"r/step{step}/{name}",
                "flops": 0,
                "inputs": ["x", f"weights/{name}"],
                "read_bytes": [["m", size]],
            }
            for step, size in read.items()
            for name in "ab"
        ],
        "tensors": [{"id": name, "storage_bytes": size} for name, size in sizes.items()],
        "requests": [{"id": "r", "arrival_s": 0}],
    }
    stored = "Weights kept in main memory for the processor"
    moved = "Read by the processor for the second token"

    def found(b):
        on = {"a": "gpu0", "b": b}
        placed = [[o["id"], on[o["id"][-1]]] for o in workload["operators"]]
        facts = setup_facts(hardware, workload, {"op_compute": placed}, {})
        return {f["label"]: f["value"] for f in facts}

    assert found(cpu)["Model weights"] == 12
    # Stored once for both steps; only the second step reads for a single token.
    assert found(cpu)[stored] == 7 and found(cpu)[moved] == 2
    assert not {stored, moved} & set(found("gpu0"))
    # A step of a batch reads for several tokens.
    workload["requests"][0]["markers"] = [["batch_8", "r"]]
    assert found(cpu)[stored] == 7 and moved not in found(cpu)


def test_the_faster_side_of_a_link_is_not_left_out():
    hardware = load_hardware("profiles/hardware/two_hosts.yaml")
    workload = {"name": "w", "operators": [], "requests": [{"id": "r", "arrival_s": 0}]}
    placement = {"op_compute": [["a", "gpu0"], ["b", "gpu1"]]}

    def speeds(profile):
        facts = setup_facts(profile, workload, placement, {})
        return {f["label"]: f["value"] for f in facts if f["unit"] == "bit/s"}

    assert list(speeds(hardware)) == ["Slowest part of a link between hosts"]
    rate = next(r for r in hardware.resources if r.kind == "rate")
    sides = [
        rate.model_copy(update={"id": "a/up", "capacity": 12.5e6}),
        rate.model_copy(update={"id": "a/down", "capacity": 37.5e6}),
    ]
    channels = [
        c.model_copy(update={"resource_demands": (("a/up", 1.0), ("a/down", 1.0))})
        if c.kind == "network"
        else c
        for c in hardware.channels
    ]
    sided = hardware.model_copy(
        update={"resources": (*hardware.resources, *sides), "channels": tuple(channels)}
    )
    assert speeds(sided) == {
        "Slowest part of a link between hosts": [1e8, 1e8],
        "Upload speed of a host": [1e8, 1e8],
        "Download speed of a host": [3e8, 3e8],
    }


@pytest.mark.parametrize(
    "fifo, expected",
    [
        ((), "share the bandwidth"),
        (
            ("a/up", "b/up"),
            "one transfer at a time on the upload links; others share the bandwidth",
        ),
        (("a/up",), "one transfer at a time on 1 link; others share the bandwidth"),
        (("c/up",), "share the bandwidth"),  # No transfer of the run can use this one.
    ],
)
def test_links_that_send_one_transfer_at_a_time_are_named(fifo, expected):
    hardware = load_hardware("profiles/hardware/two_hosts.yaml")
    rate = next(r for r in hardware.resources if r.kind == "rate" and r.unit == "byte/s")
    sides = [
        rate.model_copy(update={"id": name, "policy": "fifo" if name in fifo else "shared"})
        for name in ("a/up", "b/up", "c/up", "a/down", "b/down")
    ]
    hosts = {n.id: n.host_id for n in hardware.nodes}
    first = hosts["gpu0"]
    channels = []
    for c in hardware.channels:
        if c.kind == "network":
            src, dst = ("a", "b") if hosts[c.src] == first else ("b", "a")
            c = c.model_copy(
                update={"resource_demands": ((f"{src}/up", 1.0), (f"{dst}/down", 1.0))}
            )
        channels.append(c)
    sided = hardware.model_copy(
        update={"resources": (*hardware.resources, *sides), "channels": tuple(channels)}
    )
    workload = {"name": "w", "operators": [], "requests": [{"id": "r", "arrival_s": 0}]}
    placement = {"op_compute": [["a", "gpu0"], ["b", "gpu1"]]}

    def said(mode):
        facts = setup_facts(sided, workload, placement, {"network_mode": mode})
        return next(f["value"] for f in facts if f["label"] == "Links used by several transfers")

    assert said("fluid") == expected
    assert said("exclusive") == "one transfer at a time"


def test_time_split_adds_up_to_the_token_time(client):
    (row,) = client.get("/api/runs").json()
    detail = client.get("/api/runs/" + row["id"]).json()
    split = detail["time_split"]
    assert split["scope"] == "token"
    assert math.isclose(split["seconds"], row["tokens"]["tpot_s"]["p50"])
    assert math.isclose(sum(p["seconds"] for p in split["parts"]), split["seconds"])


def test_time_split_counts_each_moment_once():
    timeline = [
        {"kind": "compute", "start_s": 0, "finish_s": 2, "setup_s": 0},
        # Its delay overlaps the computation and ends at 3; its bytes move until 5.
        {"kind": "transfer", "start_s": 1, "finish_s": 5, "setup_s": 2},
        {"kind": "compute", "start_s": 6, "finish_s": 7, "setup_s": 0},
    ]
    split = time_split(timeline, [{"arrival_s": "0.0"}], None)
    assert split["scope"] == "run" and split["seconds"] == 7
    assert {p["key"]: p["seconds"] for p in split["parts"]} == {
        "computing": 3,
        "moving": 2,
        "delay": 1,
        "idle": 1,
    }


def test_time_split_tells_a_dropped_link_from_moving_data():
    timeline = [
        {"activity_id": "a", "kind": "compute", "start_s": 0, "finish_s": 1, "setup_s": 0},
        # Ready at 2. Its link is down from 1.5 to 4 and again from 6 to 7.
        {"activity_id": "b", "kind": "transfer", "start_s": 1, "finish_s": 8, "setup_s": 1},
        # Another link moves bytes during a part of the second drop.
        {"activity_id": "c", "kind": "transfer", "start_s": 6.5, "finish_s": 7, "setup_s": 0},
    ]
    changes = [
        {"resource_id": name, "sim_time": time, "capacity": capacity}
        for name, time, capacity in [
            ("up", 0, 5), ("up", 1.5, 0), ("up", 4, 5), ("up", 6, 0), ("up", 6, 0), ("up", 7, 5),
            ("other", 0, 5), ("other", 9, 0),
        ]
    ]  # fmt: skip
    down = down_times(changes)
    assert down == {"up": [(1.5, 4), (6, 7)], "other": [(9, math.inf)]}
    needs = resources_of(
        [
            {"id": "b", "rate_demands": [["up", 1.0]]},
            {"id": "c", "exclusive_resources": ["other"], "service_work": [["other", 3]]},
        ]
    )
    requests = [{"arrival_s": "0"}]
    split = time_split(timeline, requests, None, down, needs)
    parts = {p["key"]: p["seconds"] for p in split["parts"]}
    assert parts == {"computing": 1, "moving": 3.5, "down": 2.5, "delay": 1, "idle": 0}
    # Without the links of each transfer the label has to say both.
    (both,) = [p for p in time_split(timeline, requests, None, down)["parts"] if p["key"] in ("moving", "down")]  # fmt: skip # noqa: E501
    assert both["seconds"] == 6 and "link that is down" in both["label"]
    # Nothing new is shown for a run whose links never drop.
    assert "down" not in {
        p["key"] for p in time_split(timeline, requests, None, {}, needs)["parts"]
    }


def test_the_median_of_an_even_number_lies_between_the_middle_values():
    waits = [13.6, 29.6, 18.9, 24.2]
    found = token_summary({"requests": [{"ttft_s": s, "delivered_tokens": 1} for s in waits]})
    assert found["ttft_s"] == {"n": 4, "p50": pytest.approx(21.55), "max": 29.6}


def test_missing_data_stays_missing():
    assert token_summary(None) is None and token_summary({"requests": []}) is None
    partial = token_summary({"requests": [{"ttft_s": 1.0, "tpot_s": None, "delivered_tokens": 1}]})
    assert partial["tpot_s"] == {"n": 0, "p50": None, "max": None}
    assert time_split(None, [], None) is None
    running = [{"kind": "compute", "start_s": 0, "finish_s": None, "setup_s": 0}]
    assert time_split(running, [{"arrival_s": "0"}], None) is None


def test_moved_data_is_split_by_host_only_if_it_adds_up():
    hardware = load_hardware("profiles/hardware/two_hosts.yaml")
    hosts = {n.id: n.host_id for n in hardware.nodes}
    inside = next(c.id for c in hardware.channels if hosts[c.src] == hosts[c.dst])
    between = next(c.id for c in hardware.channels if hosts[c.src] != hosts[c.dst])
    rows = [
        {"resource_id": "channel:" + inside, "service_integral": "30.0"},
        {"resource_id": "channel:" + between, "service_integral": "12.0"},
        # The same bytes again, counted at a shared resource.
        {"resource_id": "gpu0/mem", "service_integral": "42.0"},
    ]
    assert data_moved(hardware, rows, 42) == {"between_hosts": 12.0, "inside_hosts": 30.0}
    assert data_moved(hardware, rows, 36) is None
    assert data_moved(hardware, rows, None) is None


def test_a_run_tells_network_data_from_local_copies(client):
    (row,) = client.get("/api/runs").json()
    detail = client.get("/api/runs/" + row["id"]).json()
    moved = detail["data_moved"]
    assert moved["between_hosts"] > 0
    total = detail["summary"]["metrics"]["bytes_transferred"]
    assert sum(moved.values()) == pytest.approx(total)
