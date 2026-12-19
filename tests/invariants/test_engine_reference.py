"""Bit-exact regression check: compiled plans and results must match recorded hashes.

A mismatch means that engine or compiler semantics changed. Performance work must never
need a new recording. After a reviewed semantic change, record the hashes again with:

    uv run python tests/invariants/test_engine_reference.py
"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from distributed_llm_simulation import Lowerer, SimulationConfig, Simulator, load_hardware
from distributed_llm_simulation.analysis.critical_path import explain_critical_path
from distributed_llm_simulation.models.network import CapacityProcess, LatencyProcess
from distributed_llm_simulation.spec import HardwareSpec
from distributed_llm_simulation.workloads import (
    SyntheticWorkload,
    TransformerConfig,
    TransformerWorkloadBuilder,
    image_pipeline,
)

REFERENCE = Path(__file__).with_name("engine_reference.json")
TWO_STAGES = {"stages": (("gpu0",), ("gpu1",)), "pools": (("hbm0",), ("hbm1",))}
TWO_RANKS = {"stages": (("gpu0", "gpu1"),), "pools": (("hbm0", "hbm1"),)}


def hardware(name, **capacities):
    spec = load_hardware(f"profiles/hardware/{name}.yaml").model_dump()
    for resource in spec["resources"]:
        resource["capacity"] = capacities.pop(resource["id"], resource["capacity"])
    assert not capacities
    return HardwareSpec.model_validate(spec)


def transformer(placement, arrivals=(0.0, 0.0, 0.0), offload_pool=None, **shape):
    config = TransformerConfig(**{"decode_steps": 2, "microbatches": len(arrivals), **shape})
    workload, plan = TransformerWorkloadBuilder(config).build(
        **placement, offload_pool=offload_pool
    )
    requests = [
        {**r.model_dump(), "arrival_s": t} for r, t in zip(workload.requests, arrivals, strict=True)
    ]
    return type(workload).model_validate({**workload.model_dump(), "requests": requests}), plan


def wan(*points):
    """The same capacity trace in both directions of the two-host link."""
    return {
        "capacity_processes": tuple(
            CapacityProcess(resource_id=rid, points=points) for rid in ("wan_01", "wan_10")
        )
    }


# Byte/s over time. The runs below last from about 0.5 ms to 1.5 ms.
DEGRADED = wan((0, 12.5e9), (1e-4, 2e7), (4e-4, 1e8), (7e-4, 12.5e9))
OUTAGE = wan((0, 12.5e9), (1.5e-4, 0), (2e-3, 5e7), (3e-3, 0), (5e-3, 12.5e9))
LOST = wan((0, 12.5e9), (1.5e-4, 0))


def scenarios():
    two = hardware("two_hosts")
    one = hardware("discrete_workloads")
    oracle = hardware("pipeline_oracle")
    staggered = (0.0, 1e-4, 1.7e-4)
    for mode in ("exclusive", "fluid"):
        for scheduler in ("fifo", "critical_rank", "memory_aware"):
            config = {"network_mode": mode, "scheduler": scheduler}
            for label, placement in (("pipeline", TWO_STAGES), ("tensor", TWO_RANKS)):
                yield f"{label}-{mode}-{scheduler}", two, transformer(placement), config
    fluid = {"network_mode": "fluid"}
    for label, placement in (("pipeline", TWO_STAGES), ("tensor", TWO_RANKS)):
        work = transformer(placement, staggered)
        yield f"{label}-staggered", two, work, fluid
        yield f"{label}-degraded-link", two, work, fluid | DEGRADED
        yield f"{label}-outage-recovers", two, work, fluid | OUTAGE
        yield f"{label}-outage-recovers-exclusive", two, work, OUTAGE
        yield f"{label}-outage-permanent", two, work, fluid | LOST
    fused = transformer(TWO_STAGES, staggered, fuse_stages=True, layers=4, batch=2)
    yield "fused-degraded-link", two, fused, fluid | DEGRADED
    yield "fused-outage-recovers", two, fused, fluid | OUTAGE
    yield "fused-no-invariants", two, fused, fluid | {"check_invariants": False}
    late = tuple(
        LatencyProcess(channel_id=c, points=((0, 0), (1.5e-4, 2e-4), (6e-4, 5e-5)))
        for c in ("hbm_01", "hbm_10")
    )
    yield "fused-varying-latency", two, fused, fluid | DEGRADED | {"latency_processes": late}
    yield "offload-reload", one, transformer({}, staggered, offload_pool="ram0"), fluid
    # The first device holds 81920 B of weights; 95 KB leave too little for activations and KV.
    for label, size in (("initially", 80_000), ("later", 95_000)):
        small = hardware("two_hosts", **{"h0/hbm_capacity": size})
        yield f"memory-blocked-{label}", small, transformer(TWO_STAGES), fluid
    for size in (4_000_000, 9_000_000, 17_000_000):
        small = hardware("pipeline_oracle", **{"hbm_capacity": size})
        work = SyntheticWorkload.pipeline(requests=4, arrivals=[0, 0, 0.001, 0.02])
        yield f"activation-pool-{size}", small, work, {}
    yield "instantaneous", oracle, SyntheticWorkload.pipeline(requests=3, duration_a=0), {}
    yield "truncated", two, transformer(TWO_STAGES), {"max_events": 60}
    yield "image", one, image_pipeline(images=3), fluid
    yield "matmul", one, SyntheticWorkload.tiled_matmul(), {}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def observe(spec, work, config):
    execution = Lowerer(spec).compile(*work)
    result = Simulator(spec, config=SimulationConfig(**config)).run(execution)
    values = asdict(result)
    del values["assumptions"]  # prose, not behavior
    return {
        "status": result.failure_reason or result.status,
        "execution": execution.digest(),
        "result": digest(values),
        "critical_path": digest(explain_critical_path(execution, result)),
    }


SCENARIOS = {name: rest for name, *rest in scenarios()}


@pytest.mark.parametrize("name", SCENARIOS)
def test_matches_reference(name):
    assert observe(*SCENARIOS[name]) == json.loads(REFERENCE.read_text())[name]


def test_reference_has_no_stale_scenario():
    assert set(json.loads(REFERENCE.read_text())) == set(SCENARIOS)


if __name__ == "__main__":
    rows = {name: observe(*rest) for name, rest in SCENARIOS.items()}
    REFERENCE.write_text(json.dumps(rows, indent=1) + "\n")
