"""Hand-checkable costs of layers divided over several devices, two operators per layer."""

from collections import defaultdict

import pytest
from test_mixture_of_experts import ATTENTION, DENSE, EXPERT, MOE
from test_transformer_wan import FREE, simulate, two_devices

from distributed_llm_simulation import Lowerer
from distributed_llm_simulation.compiler.collectives import DIRECT_PARTS_BYTES
from distributed_llm_simulation.spec.base import SpecError
from distributed_llm_simulation.workloads import TransformerConfig, TransformerWorkloadBuilder

PAIR = {"stages": (("gpu0", "gpu1"),), "pools": (("mem0", "mem1"),)}


def ranks(p):
    return {
        "stages": (tuple(f"gpu{i}" for i in range(p)),),
        "pools": (tuple(f"mem{i}" for i in range(p)),),
    }


def build(config, **kwargs):
    workload, _ = TransformerWorkloadBuilder(config).build(**kwargs)
    return workload


def totals(workload, step, rank=""):
    """(arithmetic, bytes read, bytes written) of one step, of one rank if given."""
    ops = [
        o for o in workload.operators if o.id.startswith(f"request0/step{step}/") and rank in o.id
    ]
    return (
        sum(o.flops for o in ops),
        sum(n for o in ops for _, n in o.read_bytes),
        sum(n for o in ops for _, n in o.write_bytes),
    )


@pytest.mark.parametrize("p", [2, 4])
@pytest.mark.parametrize("exchange", ["ring", "direct"])
def test_ranks_divide_the_matrices_and_repeat_the_rest(p, exchange):
    config = TransformerConfig(**MOE, decode_steps=1, vocab=1000)
    one = build(config, **ranks(1))
    split = build(config, **ranks(p), exchange=exchange)
    flops, read, written = totals(split, 1, "/rank0/")
    # One token, three layers of 64 elements, context 9. Every rank does the norms and
    # residuals (13h) and the output layer; matrices, 4 * context * h of attention, and
    # MLPs (dense 128, then 3 experts of 32 in two layers) are divided.
    divided = 3 * (8 * 64 * 64 + 4 * 9 * 64) + 6 * 64 * (128 + 2 * 3 * 32)
    # Six sums: the other ranks' whole vectors, or in a ring the share 1/p of each.
    parts = p - 1 if exchange == "direct" else (p - 1) / p
    assert flops == divided / p + 3 * 13 * 64 + 2 * 64 * 1000 + 6 * parts * 64
    # Weights 1/p; of the activations the h of every part's input is read whole.
    used = 3 * ATTENTION + DENSE + 2 * (1 + 2) * EXPERT
    inner = 3 * (4 * 64) + 128 + 2 * 3 * 32
    whole = 3 * 8 * 64 + 7 * 64
    output = 64 * 1000 * 2 + 64 * 2
    assert read == (used + 2 * inner + 3 * 9 * 256) / p + 2 * whole + output + 6 * parts * 128
    # With one device the same formula gives the undivided operator.
    f1, r1, _ = totals(one, 1)
    assert f1 == divided + 3 * 13 * 64 + 2 * 64 * 1000
    assert r1 == used + 2 * inner + 3 * 9 * 256 + 2 * whole + output


def test_every_rank_stores_its_share_and_whole_vocabulary_matrices():
    config = TransformerConfig(**MOE, decode_steps=1, vocab=1000)
    tensors = {t.id: t for t in build(config, **ranks(4)).tensors}
    stored = 3 * ATTENTION + DENSE + 2 * (1 + 8) * EXPERT
    for r in range(4):
        weights = tensors[f"weights/stage0/rank{r}"]
        assert weights.storage_bytes == stored / 4 + 2 * 128_000
        assert weights.initial_pool_ids == (f"mem{r}",)
        # 2 * 64 values per token and layer, 2 bytes each, three layers, 8 prompt tokens.
        assert tensors[f"request0/step0/stage0/rank{r}/kv_append"].storage_bytes == 1536
        assert tensors[f"request0/step1/stage0/rank{r}/kv_append"].storage_bytes == 192


# Two layers make four sums. The two directions are 0.1 s and 0.2 s long, at 1000 byte/s.
# The slower rank sets the pace, so two rounds take 0.3 s and the bytes of both.
@pytest.mark.parametrize("policy", ["shared", "fifo"])
@pytest.mark.parametrize(
    "exchange,rounds,share",
    [("direct", 4, 1), ("ring", 8, 0.5)],
)
def test_time_of_the_sums_between_two_devices(exchange, rounds, share, policy):
    hardware = two_devices()
    if policy == "fifo":
        dump = hardware.model_dump()
        for c in dump["channels"]:
            if c["kind"] == "wan":
                rid = f"line_{c['id']}"
                c["resource_demands"] = ((rid, 1),)
                dump["resources"] += (
                    dict(id=rid, kind="rate", unit="byte/s", capacity=1000, policy="fifo"),
                )
        hardware = type(hardware).model_validate(dump)
    config = TransformerConfig(fuse_stages=True, decode_steps=2)
    _, result, row = simulate(hardware, config, **PAIR, exchange=exchange)
    # 1024 bytes for the prompt's vectors, 128 for a token's. No token id is sent.
    assert row["ttft_s"] == pytest.approx(rounds * (0.15 + 1.024 * share))
    assert row["itl_s"] == pytest.approx([rounds * (0.15 + 0.128 * share)] * 2)
    assert result.metrics["bytes_transferred"] == 2 * rounds * share * (1024 + 2 * 128)


def test_split_operators_take_their_share_of_the_time():
    hardware = two_devices(ops_per_s=(1000, 1000), link_Bps=FREE)
    config = TransformerConfig(**MOE, decode_steps=1)
    workload, _, row = simulate(hardware, config, **PAIR, exchange="direct")
    # 230592 for the whole step with one device, of which 3 * 13 * 64 is not divided.
    alone = 230_592
    each = (alone - 2496) / 2 + 2496 + 6 * 64
    assert totals(workload, 1, "/rank1/")[0] == each == 116_928
    assert row["itl_s"] == pytest.approx([each / 1000 + 6 * 0.15])


def test_direct_exchange_of_four_ranks_sends_parts_of_large_vectors():
    # 128 bytes per token: 511 prompt tokens stay just below 64 KiB, 512 reach it.
    assert DIRECT_PARTS_BYTES == 512 * 128
    for prompt, size in ((511, 511 * 128), (512, 512 * 128 / 4)):
        config = TransformerConfig(fuse_stages=True, decode_steps=0, prompt_length=prompt, layers=1)
        workload = build(config, **ranks(4), exchange="direct")
        sent = defaultdict(int)
        where = {o.id: o.id.split("/rank")[1][0] for o in workload.operators if "/rank" in o.id}
        where |= {o.id: o.id.split("/")[-2] for o in workload.operators if "_sum/" in o.id}
        for t in workload.tensors:
            if t.producer_id and "_sum" in t.id:
                assert t.storage_bytes == size
                for consumer in t.consumer_ids:
                    if where[consumer] != where[t.producer_id]:
                        sent[where[t.producer_id], where[consumer]] += t.storage_bytes
        # Two sums, each one whole vector or two parts of a quarter to every other rank.
        assert len(sent) == 12
        assert set(sent.values()) == {2 * size if prompt < 512 else 4 * size}


def test_batches_and_requests_divide_too():
    config = TransformerConfig(**MOE, decode_steps=2, batch=3, microbatches=2)
    _, result, row = simulate(two_devices(), config, **PAIR, exchange="direct")
    assert (row["batch_size"], row["delivered_tokens"]) == (3, 9)
    # 2 requests, 6 sums, both directions, 3 sequences of 8 + 1 + 1 tokens of 128 bytes.
    assert result.metrics["bytes_transferred"] == 2 * 6 * 2 * 3 * 10 * 128


def test_divided_stages_can_follow_each_other():
    config = TransformerConfig(fuse_stages=True, decode_steps=1, layers=4)
    both = {"stages": (("gpu0", "gpu1"),) * 2, "pools": (("mem0", "mem1"),) * 2}
    # Two stages on the same devices: the same sums and no transfer between the stages.
    one = simulate(two_devices(), config, **PAIR)[1:]
    two = simulate(two_devices(), config, **both)[1:]
    assert two[1]["itl_s"] == pytest.approx(one[1]["itl_s"])
    assert two[0].metrics["bytes_transferred"] == one[0].metrics["bytes_transferred"]


def test_one_device_ignores_the_exchange():
    config = TransformerConfig(**MOE)
    assert build(config, **ranks(1), exchange="direct") == build(config, **ranks(1))


@pytest.mark.parametrize(
    "change,where,match",
    [
        ({}, ranks(3), "shards"),  # four heads
        ({"heads": 6, "head_dim": 16, "kv_heads": 6, "intermediate": 126}, ranks(3), "shards"),
        ({}, {**PAIR, "exchange": "tree"}, "exchange"),
        ({"experts": 0}, {**PAIR, "exchange": "direct"}, "exchange"),
        ({}, {**PAIR, "expert_offload": (("gpu1", "mem1", 1),)}, "expert_offload"),
    ],
)
def test_impossible_splits_are_rejected(change, where, match):
    config = (
        TransformerConfig(**{**MOE, **change})
        if change != {"experts": 0}
        else (
            TransformerConfig()  # operators of their own only know the ring
        )
    )
    with pytest.raises(SpecError, match=match):
        build(config, **where)


def test_compiles_the_same_every_time():
    config = TransformerConfig(**MOE)
    hardware = two_devices()
    plans = [TransformerWorkloadBuilder(config).build(**PAIR) for _ in range(2)]
    digests = {Lowerer(hardware).compile(*plan).digest() for plan in plans}
    assert len(digests) == 1
