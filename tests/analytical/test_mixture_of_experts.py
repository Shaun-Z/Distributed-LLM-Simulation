"""Hand-checkable costs of mixture-of-experts layers, wide heads and the output layer."""

import math
from collections import defaultdict

import pytest
from test_transformer_wan import FREE, POOLS, STAGES, simulate, two_devices

from distributed_llm_simulation.spec.base import SpecError
from distributed_llm_simulation.workloads import TransformerConfig, TransformerWorkloadBuilder

ONE = {"stages": STAGES[:1], "pools": POOLS[:1]}
# 8 experts of width 32, 2 per token, one shared, after one dense layer (width 128).
# At the 16 bits of bf16, per layer: attention 4 * 64 * 64 * 2 = 32768 B, dense MLP
# 3 * 64 * 128 * 2 = 49152 B, one expert 3 * 64 * 32 * 2 = 12288 B.
ATTENTION, DENSE, EXPERT = 32_768, 49_152, 12_288
MOE = dict(
    layers=3,
    experts=8,
    experts_per_token=2,
    expert_intermediate=32,
    shared_experts=1,
    dense_layers=1,
    fuse_stages=True,
)


def build(config, **kwargs):
    workload, _ = TransformerWorkloadBuilder(config).build(**{**ONE, **kwargs})
    return {t.id: t for t in workload.tensors}, {o.id: o for o in workload.operators}


def read(op):
    return sum(size for _, size in op.read_bytes)


def activations(tokens, context, layers, inner):
    """Non-weight bytes read by ``layers`` layers whose MLPs read ``inner`` elements per token."""
    # Per token 8h + a + (a + 2v) = 12 * 64 outside the MLP; the KV cache holds 2v = 128.
    return 2 * (layers * (tokens * 12 * 64 + context * 128) + tokens * inner)


def test_all_experts_are_stored_but_only_the_used_ones_are_read():
    tensors, ops = build(TransformerConfig(**MOE, decode_steps=1))
    stored = 3 * ATTENTION + DENSE + 2 * (1 + 8) * EXPERT
    assert tensors["weights/stage0"].storage_bytes == stored == 368_640
    # MLP inputs: dense 64 + 128, then (2 + 1) experts * (64 + 32) in each of two layers.
    inner = 192 + 2 * 3 * 96
    decode = read(ops["request0/step1/stage0/forward"]) - activations(1, 9, 3, inner)
    assert decode == 3 * ATTENTION + DENSE + 2 * (1 + 2) * EXPERT == 221_184
    # The 8 prompt tokens use 8 * (1 - 0.75^8) = 7.199 of the 8 experts together.
    prompt = read(ops["request0/step0/stage0/forward"]) - activations(8, 8, 3, inner)
    used = 8 * (1 - 0.75**8)
    assert used == pytest.approx(7.1991, abs=1e-4)
    assert prompt == 3 * ATTENTION + DENSE + 2 * EXPERT + 2 * round(used * EXPERT)


def test_arithmetic_counts_the_experts_of_each_token():
    _, ops = build(TransformerConfig(**MOE, decode_steps=1))
    # Per token and layer outside the MLP: 13h + 2h(4h) + 4 * context * h.
    attention = 13 * 64 + 8 * 64 * 64 + 4 * 9 * 64
    mlps = 6 * 64 * 128 + 2 * 3 * 6 * 64 * 32
    assert ops["request0/step1/stage0/forward"].flops == 3 * attention + mlps == 230_592


@pytest.mark.parametrize("gated,bits", [(True, None), (False, 4.5)])
def test_one_expert_that_every_token_uses_is_a_dense_layer(gated, bits):
    shape = dict(fuse_stages=True, decode_steps=2, batch=3, gated_mlp=gated, weight_bits=bits)
    dense = TransformerWorkloadBuilder(TransformerConfig(intermediate=96, **shape)).build(
        stages=STAGES, pools=POOLS
    )
    moe = TransformerWorkloadBuilder(
        TransformerConfig(experts=1, experts_per_token=1, expert_intermediate=96, **shape)
    ).build(stages=STAGES, pools=POOLS)
    assert moe == dense


def test_expected_number_of_distinct_experts():
    few = TransformerConfig(**MOE)
    assert few.distinct_experts(1) == pytest.approx(2)
    assert few.distinct_experts(2) == pytest.approx(3.5)  # 2 + 2 * 6/8
    assert few.distinct_experts(10**6) == 8
    every = TransformerConfig(**{**MOE, "experts_per_token": 8})
    assert [every.distinct_experts(n) for n in (1, 5)] == [8, 8]
    assert TransformerConfig().distinct_experts(5) == 0


def test_batch_and_sequence_tokens_share_the_experts_read():
    tensors, ops = build(TransformerConfig(**MOE, batch=2, decode_steps=1))
    inner = 192 + 2 * 3 * 96
    got = read(ops["request0/step1/stage0/forward"]) - 2 * activations(1, 9, 3, inner)
    assert got == 3 * ATTENTION + DENSE + 2 * EXPERT + 2 * 3.5 * EXPERT


def test_expert_bits_change_only_the_routed_experts():
    same, _ = build(TransformerConfig(**MOE, weight_bits=8))
    apart, ops = build(TransformerConfig(**MOE, weight_bits=8, expert_bits=4))
    # Two layers of 8 experts go from 8 to 4 bits: 6144 B to 3072 B each.
    saved = same["weights/stage0"].storage_bytes - apart["weights/stage0"].storage_bytes
    assert saved == 2 * 8 * 3072
    inner = 192 + 2 * 3 * 96
    weights = read(ops["request0/step1/stage0/forward"]) - activations(1, 9, 3, inner)
    assert weights == (3 * ATTENTION + DENSE + 2 * EXPERT) / 2 + 2 * 2 * 3072


def test_layers_before_the_split_are_dense():
    config = TransformerConfig(**{**MOE, "layers": 4, "dense_layers": 3})
    tensors, _ = build(config, stages=STAGES, pools=POOLS, layers_per_stage=(2, 2))
    assert tensors["weights/stage0"].storage_bytes == 2 * (ATTENTION + DENSE)
    assert tensors["weights/stage1"].storage_bytes == 2 * ATTENTION + DENSE + 9 * EXPERT


def offloaded(layers):
    return {**ONE, "expert_offload": (("gpu1", "mem1", layers),)}


@pytest.mark.parametrize("layers", [1, 2])
def test_offload_moves_the_routed_experts_and_keeps_the_total_work(layers):
    config = TransformerConfig(**MOE, decode_steps=2, batch=2)
    tensors, ops = build(config)
    split_tensors, split_ops = build(config, **offloaded(layers))

    def totals(operators):
        out = defaultdict(int)
        for op in operators.values():
            step = op.id.split("/")[1]
            out[step, "flops"] += op.flops
            for field in ("read_bytes", "write_bytes"):
                out[step, field] += sum(size for _, size in getattr(op, field))
        return out

    assert totals(split_ops) == totals(ops)
    experts = [t for i, t in split_tensors.items() if i.startswith("weights/stage0/experts")]
    assert [(t.storage_bytes, t.initial_pool_ids) for t in experts] == [
        (8 * EXPERT, ("mem1",))
    ] * layers
    assert (
        split_tensors["weights/stage0"].storage_bytes + sum(t.storage_bytes for t in experts)
        == tensors["weights/stage0"].storage_bytes
    )
    moved = [o for i, o in split_ops.items() if "/step1/" in i and "/experts" in i]
    assert [o.read_bytes[0][0] for o in moved] == ["mem1"] * layers
    # Two sequences: 3.5 distinct experts, and 2 * 2 copies of 64 + 32 activations of 2 B.
    assert [read(o) for o in moved] == [3.5 * EXPERT + 768] * layers
    assert [o.flops for o in moved] == [2 * 2 * 6 * 64 * 32] * layers


def test_offloaded_experts_take_turns_with_the_card():
    # Only arithmetic and the link cost time. One token, two expert layers on gpu1.
    attention = 13 * 64 + 8 * 64 * 64 + 4 * 8 * 64  # per layer, with a context of 8
    config = TransformerConfig(**MOE, decode_steps=0, prompt_length=8)
    hardware = two_devices(ops_per_s=(1e5, 1e4), memory_Bps=FREE)
    _, result, row = simulate(hardware, config, **offloaded(2))
    card = 8 * (3 * attention + 6 * 64 * 128 + 2 * 6 * 64 * 32) / 1e5
    experts = 8 * 2 * (2 * 6 * 64 * 32) / 1e4
    # 1024 B of activations go over and back for each layer at 1000 B/s, 0.1 s and 0.2 s.
    crossings = 2 * ((0.1 + 1.024) + (0.2 + 1.024))
    assert result.metrics["bytes_transferred"] == 4 * 1024
    assert row["ttft_s"] == pytest.approx(card + experts + crossings)
    order = [r["op_id"].split("/")[-1] for r in result.timeline if r["kind"] == "compute"]
    assert order == ["attention0", "experts0", "attention1", "experts1", "forward"]


@pytest.mark.parametrize("fuse", [False, True])
def test_heads_may_be_wider_than_the_hidden_size(fuse):
    config = TransformerConfig(
        layers=1, head_dim=32, kv_heads=2, decode_steps=1, fuse_stages=fuse
    )  # a = 4 * 32 = 128, v = 2 * 32 = 64 at h = 64
    tensors, ops = build(config)
    weights = sum(t.storage_bytes for i, t in tensors.items() if i.startswith("weights/"))
    assert weights == 2 * (64 * (128 + 2 * 64) + 128 * 64) + DENSE
    kv = [t for i, t in tensors.items() if "kv_append" in i and "step1" in i]
    assert sum(t.storage_bytes for t in kv) == 2 * 2 * 64
    step = [o for i, o in ops.items() if "/step1/" in i]
    assert sum(o.flops for o in step) == (
        13 * 64 + 2 * 64 * 256 + 2 * 64 * 128 + 4 * 9 * 128 + 6 * 64 * 128
    )
    reads = 8 * 64 + 128 + 256 + (64 + 128) + 2 * 9 * 64
    assert sum(read(o) for o in step) == weights + 2 * reads
    writes = 5 * 64 + 128 + 256 + 2 * 64 + (64 + 128)
    assert sum(size for o in step for _, size in o.write_bytes) == 2 * writes


def test_explicit_default_head_width_changes_nothing():
    for fuse in (False, True):
        runs = [
            TransformerWorkloadBuilder(TransformerConfig(head_dim=d, fuse_stages=fuse)).build()
            for d in (None, 16)
        ]
        assert runs[0] == runs[1]


@pytest.mark.parametrize(
    "change,match",
    [
        ({"fuse_stages": False}, "fuse_stages=True"),
        ({"experts_per_token": 0}, "experts"),
        ({"experts_per_token": 9}, "experts"),
        ({"expert_intermediate": 0}, "experts"),
        ({"dense_layers": 3}, "experts"),
        ({"shared_experts": -1}, "experts"),
        ({"experts": 0}, "experts"),
        ({"experts": True}, "experts"),
        ({"expert_bits": math.nan}, "expert_bits"),
        ({"head_dim": 0}, "head_dim"),
    ],
)
def test_invalid_expert_settings_are_rejected(change, match):
    with pytest.raises(SpecError, match=match):
        build(TransformerConfig(**{**MOE, **change}))


@pytest.mark.parametrize(
    "offload",
    [(), (None, None), (("gpu1", "mem1", 3),), (("gpu1", "mem1", 0),), (("gpu1", 2),), (("", "mem1", 1),)],
)  # fmt: skip
def test_invalid_expert_offload_is_rejected(offload):
    with pytest.raises(SpecError, match="expert_offload"):
        build(TransformerConfig(**MOE), expert_offload=offload)


def test_dense_models_have_no_experts_to_offload():
    for fuse in (False, True):
        with pytest.raises(SpecError, match="expert_offload"):
            build(TransformerConfig(fuse_stages=fuse), **offloaded(1))


@pytest.mark.parametrize("stages", [1, 2])
@pytest.mark.parametrize("batch", [1, 3])
def test_output_layer_is_read_once_per_step_on_the_last_stage(stages, batch):
    # 64 * 1000 elements: 64000 B at 8 bits and 48000 B at 6 bits.
    shape = dict(fuse_stages=True, decode_steps=1, batch=batch, weight_bits=8)
    where = dict(stages=STAGES[:stages], pools=POOLS[:stages])
    plain, plain_ops = build(TransformerConfig(**shape), **where)
    tensors, ops = build(TransformerConfig(**shape, vocab=1000, output_bits=6), **where)
    added = [0] * stages
    added[0] += 64_000  # the input embedding is stored at weight_bits, never read
    added[-1] += 48_000
    for stage, size in enumerate(added):
        name = f"weights/stage{stage}"
        assert tensors[name].storage_bytes - plain[name].storage_bytes == size
    for name, op in ops.items():
        last = int(name.split("/stage")[1][0]) == stages - 1
        before = plain_ops[name]
        # The 8-token prompt computes scores for its last position only, like a decode step.
        assert read(op) - read(before) == last * (48_000 + batch * 64 * 2)
        assert op.flops - before.flops == last * batch * 2 * 64 * 1000
        assert op.write_bytes[0][1] - before.write_bytes[0][1] == last * batch * 1000 * 2


def test_output_layer_stays_with_the_stage_when_its_experts_are_offloaded():
    config = TransformerConfig(**MOE, vocab=1000, decode_steps=1)
    _, plain = build(TransformerConfig(**MOE, decode_steps=1), **offloaded(2))
    _, ops = build(config, **offloaded(2))
    extra = {i.split("/", 1)[1]: read(o) - read(plain[i]) for i, o in ops.items()}
    assert {i for i, size in extra.items() if size} == {
        f"step{step}/stage0/forward" for step in (0, 1)
    }


def test_published_size_and_active_weights_of_gpt_oss_120b():
    # Tensor table of the ggml-org MXFP4 file: experts 4.26 bits, the rest 8.5, 59.03 GiB in
    # all. The model card gives 117 billion weights, of which 5.1 billion are active.
    shape = dict(
        layers=36,
        hidden=2880,
        heads=64,
        head_dim=64,
        kv_heads=8,
        experts=128,
        experts_per_token=4,
        expert_intermediate=2880,
        vocab=201_088,
        fuse_stages=True,
        prompt_length=1,
        decode_steps=0,
    )
    tensors, _ = build(TransformerConfig(**shape, weight_bits=8.5, expert_bits=4.26))
    assert tensors["weights/stage0"].storage_bytes / 2**30 == pytest.approx(59.03, rel=0.005)
    tensors, ops = build(TransformerConfig(**shape, weight_bits=8))  # one byte per weight
    assert tensors["weights/stage0"].storage_bytes == pytest.approx(117e9, rel=0.005)
    (op,) = ops.values()
    assert read(op) == pytest.approx(5.1e9, rel=0.01)


@pytest.mark.parametrize(
    "change,match",
    [
        ({"vocab": 100}, "vocab"),
        ({"vocab": -1, "fuse_stages": True}, "vocab"),
        ({"output_bits": 8, "fuse_stages": True}, "vocab"),
        ({"vocab": 100, "output_bits": 0, "fuse_stages": True}, "output_bits"),
    ],
)
def test_invalid_output_layer_settings_are_rejected(change, match):
    with pytest.raises(SpecError, match=match):
        build(TransformerConfig(**change))
