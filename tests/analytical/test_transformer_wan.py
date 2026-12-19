"""Hand-checkable costs of pipeline stages that span several devices."""

import json
import math
from collections import defaultdict

import pytest

from distributed_llm_simulation import Lowerer, SimulationConfig, Simulator
from distributed_llm_simulation.application import run_experiment
from distributed_llm_simulation.spec import HardwareSpec
from distributed_llm_simulation.spec.base import SpecError
from distributed_llm_simulation.workloads import (
    TransformerConfig,
    TransformerWorkloadBuilder,
    llm_metrics,
)

FREE = 1e30  # rate that makes a cost vanish
FORWARD_S, BACKWARD_S, LINK_BPS = 0.1, 0.2, 1000
STAGES, POOLS = (("gpu0",), ("gpu1",)), (("mem0",), ("mem1",))


def two_devices(ops_per_s=(FREE, FREE), memory_Bps=FREE, launch_s=0, link_Bps=LINK_BPS):
    resources, nodes, channels, kernels = [], [], [], []
    for i, ops in enumerate(ops_per_s):
        resources += [
            dict(id=f"slot{i}", kind="slots", unit="count", capacity=1),
            dict(id=f"cap{i}", kind="storage", unit="byte", capacity=10**12),
            dict(id=f"bw{i}", kind="rate", unit="byte/s", capacity=memory_Bps),
        ]
        ids = []
        for op_type in ("gemm", "attention", "norm", "elementwise", "reduce", "sync"):
            ids.append(f"k{i}/{op_type}")
            kernels.append(
                dict(
                    id=ids[-1],
                    op_type=op_type,
                    input_dtype="bf16",
                    accumulate_dtype="fp32",
                    output_dtype="bf16",
                    model="analytical_roofline",
                    effective_ops_per_s=ops,
                    slot_resource_id=f"slot{i}",
                    memory_rate_resource_ids=[f"bw{i}"],
                    launch_s=launch_s if op_type != "sync" else 0,
                )
            )
        nodes += [
            dict(
                id=f"gpu{i}",
                kind="compute",
                device_type="gpu",
                accessible_pool_ids=[f"mem{i}"],
                kernel_profile_ids=ids,
            ),
            dict(
                id=f"mem{i}",
                kind="memory",
                physical_pool_id=f"mem{i}",
                capacity_resource_id=f"cap{i}",
            ),
        ]
        for op, src, dst in (("local_load", "mem", "gpu"), ("local_store", "gpu", "mem")):
            channels.append(
                dict(
                    id=f"{op}{i}",
                    src=f"{src}{i}",
                    dst=f"{dst}{i}",
                    kind="memory_access",
                    allowed_operations=[op],
                    payload_Bps=memory_Bps,
                    resource_demands=[[f"bw{i}", 1]],
                )
            )
    for src, dst, latency in ((0, 1, FORWARD_S), (1, 0, BACKWARD_S)):
        channels.append(
            dict(
                id=f"wan{src}{dst}",
                src=f"mem{src}",
                dst=f"mem{dst}",
                kind="wan",
                allowed_operations=["copy"],
                payload_Bps=link_Bps,
                latency_s=latency,
            )
        )
    return HardwareSpec.model_validate(
        dict(
            name="synthetic_two_devices",
            resources=resources,
            nodes=nodes,
            channels=channels,
            routes=[dict(id=f"r{c}", channel_ids=[f"wan{c}"]) for c in ("01", "10")],
            kernel_profiles=kernels,
        )
    )


def simulate(hardware, config, **build):
    workload, plan = TransformerWorkloadBuilder(config).build(
        **{"stages": STAGES, "pools": POOLS, **build}
    )
    execution = Lowerer(hardware).compile(workload, plan)
    result = Simulator(hardware, config=SimulationConfig(network_mode="fluid")).run(execution)
    assert result.status == "SUCCESS"
    return workload, result, llm_metrics(result)["requests"][0]


# Prompt activations: 8 tokens * 64 hidden * 2 B = 1024 B; decode activations: 128 B.
PREFILL_NETWORK_S = (FORWARD_S + 1.024) + (BACKWARD_S + 0.004)
DECODE_NETWORK_S = (FORWARD_S + 0.128) + (BACKWARD_S + 0.004)


def test_every_token_pays_the_return_trip_to_the_entry_stage():
    _, result, row = simulate(two_devices(), TransformerConfig(decode_steps=2))
    assert row["ttft_s"] == pytest.approx(PREFILL_NETWORK_S)  # 1.328 s
    assert row["itl_s"] == pytest.approx([DECODE_NETWORK_S] * 2)  # 0.432 s
    assert result.makespan_s == pytest.approx(1.328 + 2 * 0.432)
    assert result.metrics["bytes_transferred"] == 1024 + 2 * 128 + 3 * 4


def test_every_token_return_carries_its_request():
    _, result, _ = simulate(two_devices(), TransformerConfig(decode_steps=2, microbatches=2))
    returns = {
        r["tensor_id"]: r["request_id"]
        for r in result.timeline
        if r["kind"] == "transfer" and "/token" in r["tensor_id"]
    }
    assert returns == {f"request{q}/token{i}": f"request{q}" for q in range(2) for i in range(3)}


def test_single_stage_has_no_network_cost():
    _, result, row = simulate(
        two_devices(), TransformerConfig(), stages=(("gpu0",),), pools=(("mem0",),)
    )
    assert result.metrics["bytes_transferred"] == 0
    assert row["ttft_s"] == pytest.approx(0, abs=1e-12)


def test_tensor_parallel_decode_input_waits_for_the_previous_token():
    _, result, row = simulate(
        two_devices(),
        TransformerConfig(layers=1, decode_steps=1),
        stages=(("gpu0", "gpu1"),),
        pools=(("mem0", "mem1"),),
    )
    moves = {
        r["tensor_id"]: r["start_s"]
        for r in result.timeline
        if r["kind"] == "transfer" and r["tensor_id"] in ("request0/token0", "request0/step1/input")
    }
    # Rank 0 emits the token at TTFT; rank 1 gets only its id and embeds it locally.
    assert moves == {"request0/token0": pytest.approx(row["ttft_s"])}


@pytest.mark.parametrize(
    "split,prefill_s", [(None, 2 * 0.8 + 2 * 1.6), ((3, 1), 3 * 0.8 + 1.6), ((1, 3), 0.8 + 3 * 1.6)]
)
def test_uneven_layers_follow_device_speed(split, prefill_s):
    # One prefill layer is 8 * (82752 + 4 * 8 * 64) = 678400 FLOP:
    # 0.8 s on device 0 and 1.6 s on device 1.
    hardware = two_devices(ops_per_s=(848_000, 424_000))
    workload, _, row = simulate(
        hardware, TransformerConfig(layers=4, decode_steps=0), layers_per_stage=split
    )
    assert row["ttft_s"] == pytest.approx(prefill_s + PREFILL_NETWORK_S)
    homes = [
        t.initial_pool_ids[0]
        for t in workload.tensors
        if t.id.startswith("weights/") and "qkv" in t.id
    ]
    first = 2 if split is None else split[0]
    assert homes == ["mem0"] * first + ["mem1"] * (4 - first)


@pytest.mark.parametrize("split", [(4,), (4, 0), (3, 2), (-1, 5), (2.0, 2.0)])
def test_invalid_layer_split_is_rejected(split):
    with pytest.raises(SpecError, match="layers_per_stage"):
        TransformerWorkloadBuilder(TransformerConfig(layers=4)).build(
            stages=STAGES, pools=POOLS, layers_per_stage=split
        )


def test_weight_bits_change_weight_bytes_and_read_time_only():
    # 40960 weights per layer: 81920 B at 16 bit, 20480 B at 4 bit. The 61440 B
    # difference takes exactly 1 s per layer at this memory bandwidth.
    hardware = two_devices(memory_Bps=61_440)
    runs = {
        bits: simulate(hardware, TransformerConfig(decode_steps=1, weight_bits=bits))
        for bits in (None, 16, 4, 4.5)
    }

    def stored(bits, weights):
        return sum(
            t.storage_bytes for t in runs[bits][0].tensors if t.id.startswith("weights/") is weights
        )

    assert [stored(b, True) for b in runs] == [2 * n for n in (81920, 81920, 20480, 23040)]
    assert len({stored(b, False) for b in runs}) == 1
    assert runs[None][1].makespan_s == runs[16][1].makespan_s
    assert runs[16][2]["ttft_s"] - runs[4][2]["ttft_s"] == pytest.approx(2)
    assert runs[16][2]["tpot_s"] - runs[4][2]["tpot_s"] == pytest.approx(2)
    assert runs[16][1].metrics["bytes_transferred"] == runs[4][1].metrics["bytes_transferred"]
    for pool in ("mem0", "mem1"):
        peaks = [runs[b][1].metrics["peak_memory_bytes"][pool] for b in (16, 4)]
        assert peaks[0] - peaks[1] == 61_440


@pytest.mark.parametrize("bits", [0, -4, 65, math.nan, True, "4"])
def test_invalid_weight_bits_are_rejected(bits):
    with pytest.raises(SpecError, match="weight_bits"):
        TransformerWorkloadBuilder(TransformerConfig(weight_bits=bits)).build()


@pytest.mark.parametrize(
    "shape",
    [
        {},
        {"batch": 3},
        {"gated_mlp": False, "kv_heads": 2, "weight_bits": 4.5},
        {"dtype": "fp32", "prompt_length": 5, "intermediate": 100},
    ],
)
def test_fused_stage_charges_the_same_work_as_its_split_operators(shape):
    def totals(fuse):
        config = TransformerConfig(
            layers=3, decode_steps=2, microbatches=2, fuse_stages=fuse, **shape
        )
        workload, plan = TransformerWorkloadBuilder(config).build(
            stages=STAGES, pools=POOLS, layers_per_stage=(2, 1)
        )
        device, work = dict(plan.op_compute), defaultdict(lambda: [0, 0, 0])
        for op in workload.operators:
            if "/emit" not in op.id:
                row = work[op.request_id, op.id.split("/")[1], device[op.id]]
                row[0] += op.flops
                row[1] += sum(size for _, size in op.read_bytes)
                row[2] += sum(size for _, size in op.write_bytes)
        stored = defaultdict(int)
        for t in workload.tensors:
            if t.persistent:
                stored[t.id.startswith("weights/")] += t.storage_bytes
        return len(workload.operators), dict(work), dict(stored)

    split, fused = totals(False), totals(True)
    assert fused[1:] == split[1:]
    assert fused[0] == 2 * 3 * 2  # requests * steps * stages


def test_fused_single_request_matches_split_operators_within_one_percent():
    # 70B-class shape on two synthetic unified-memory devices.
    hardware = two_devices((5e12, 5e12), memory_Bps=100e9, launch_s=5e-6, link_Bps=12.5e6)
    split, fused = (
        simulate(
            hardware,
            TransformerConfig(
                layers=80,
                hidden=8192,
                heads=64,
                kv_heads=8,
                intermediate=28672,
                prompt_length=128,
                decode_steps=1,
                weight_bits=4.5,
                fuse_stages=fuse,
            ),
        )[2]
        for fuse in (False, True)
    )
    for metric in ("ttft_s", "tpot_s"):
        assert 0.99 * split[metric] < fused[metric] <= split[metric]


def test_fused_stages_overlap_like_a_textbook_pipeline():
    # Four equal layers of 0.8 s, two per device: every stage takes 1.6 s.
    hardware = two_devices(ops_per_s=(848_000, 848_000))
    config = TransformerConfig(layers=4, decode_steps=0, microbatches=2, fuse_stages=True)
    _, result, _ = simulate(hardware, config)
    # Both requests arrive at t=0. The second one waits for one stage, not for two.
    assert [r["ttft_s"] for r in llm_metrics(result)["requests"]] == pytest.approx(
        [2 * 1.6 + PREFILL_NETWORK_S, 3 * 1.6 + PREFILL_NETWORK_S]
    )
    spans = defaultdict(list)
    for row in result.timeline:
        if row["kind"] == "compute" and row["op_id"].endswith("/forward"):
            spans[row["op_id"].split("/")[2]].append((row["start_s"], row["finish_s"]))
    for stage in ("stage0", "stage1"):
        first, second = sorted(spans[stage])
        assert first[1] <= second[0]
        assert [b - a for a, b in (first, second)] == pytest.approx([1.6, 1.6])


@pytest.mark.parametrize("fuse", [False, True])
def test_static_batch_reads_weights_once_per_step(fuse):
    # Two layers hold 163840 B of weights. At a memory bandwidth of 163840 B/s they cost
    # 1 s per step for any batch; only activations, KV and the token ids scale with it.
    hardware = two_devices(memory_Bps=163_840)
    one = {"stages": STAGES[:1], "pools": POOLS[:1]}
    tpot = {
        batch: simulate(
            hardware, TransformerConfig(batch=batch, decode_steps=1, fuse_stages=fuse), **one
        )[2]["tpot_s"]
        for batch in (1, 2, 4)
    }
    per_sequence = tpot[2] - tpot[1]
    assert tpot[4] - tpot[1] == pytest.approx(3 * per_sequence)
    assert tpot[1] - per_sequence == pytest.approx(1)


@pytest.mark.parametrize("fuse", [False, True])
def test_token_counts_cover_the_whole_batch(fuse, tmp_path):
    # 7 steps of 4 sequences each: 28 tokens, while times stay per step.
    hardware = two_devices()
    config = TransformerConfig(batch=4, decode_steps=6, fuse_stages=fuse)
    workload, plan = TransformerWorkloadBuilder(config).build(stages=STAGES, pools=POOLS)
    result = run_experiment(
        hardware, workload, plan, SimulationConfig(network_mode="fluid"), tmp_path
    )
    metrics = json.loads((tmp_path / "llm_metrics.json").read_text())
    (row,) = metrics["requests"]
    assert (row["batch_size"], row["delivered_tokens"], len(row["itl_s"])) == (4, 28, 6)
    assert metrics["output_tokens_per_s"] == pytest.approx(28 / result.makespan_s)
    # Activations and token ids are four times larger: 4096 B, 512 B and 16 B.
    assert row["ttft_s"] == pytest.approx(0.3 + 4.096 + 0.016)
    assert row["tpot_s"] == pytest.approx(0.3 + 0.512 + 0.016)


@pytest.mark.parametrize(
    "config,build",
    [
        ({"fuse_stages": 1}, {}),
        ({"fuse_stages": True}, {"offload_pool": "mem1"}),
        (
            {"fuse_stages": True},
            {"stages": (("gpu0", "gpu1"),), "pools": (("mem0", "mem1"),)},
        ),
    ],
)
def test_unsupported_fusion_is_rejected(config, build):
    with pytest.raises(SpecError, match="fuse_stages"):
        TransformerWorkloadBuilder(TransformerConfig(**config)).build(**build)
