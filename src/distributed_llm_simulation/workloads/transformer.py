"""Finite decoder-only transformer expansion, isolated from the generic runtime.

This is a synthetic, unfused ordinary/GQA attention model, not a real model loader.
KV is append-only, and all decode steps depend on the previous output token.

A token counts as delivered once it reaches the entry pool (first stage, rank 0),
where the prompt also starts. It travels there over the declared hardware routes.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from functools import partial

from ..compiler.collectives import (
    exchange_outputs,
    exchange_received_bytes,
    exchange_sums,
    ring_all_reduce,
)
from ..spec import RequestSpec
from ..spec.base import require
from .synthetic import DAGBuilder


def _costed_op(
    builder,
    prefix,
    device,
    pool,
    dtype,
    request,
    name,
    inputs,
    size,
    flops,
    family="gemm",
    extra_outputs=(),
    triggers=(),
):
    tid = builder.tensor(f"{prefix}/{name}", size, dtype=dtype)
    read = sum(builder.tensors[t].storage_bytes for t in dict.fromkeys(inputs))
    written = size + sum(builder.tensors[t].storage_bytes for t in extra_outputs)
    # Triggers are data dependencies (and may need a transfer) with no modelled read cost.
    builder.op(
        f"{prefix}/{name}",
        [*inputs, *triggers],
        [tid, *extra_outputs],
        device,
        op_type=family,
        dtype=dtype,
        flops=flops,
        read_bytes=((pool, read),),
        write_bytes=((pool, written),),
        request_id=request,
    )
    return tid


def _total(*parts):
    """Sum of ``parts``: (count, (arithmetic, bytes read, bytes written)) each."""
    return tuple(sum(n * cost[i] for n, cost in parts) for i in range(3))


def _layer_costs(c, tokens, context, ranks=1):
    """(arithmetic, bytes read with weights, bytes written) of the parts of one layer.

    ``ranks`` devices divide the attention heads and every matrix of the MLPs. Each of them
    does the norms and residuals, the whole vectors between the parts and the output layer
    in full.
    """
    h, batch = c.hidden, c.batch
    width = tokens * c.element_bytes
    heads_width, kv_width = c.heads_width // ranks, c.kv_width // ranks
    qkv = heads_width + 2 * kv_width
    sizes = c.weight_bytes()

    def stored(size):
        return math.ceil(size / ranks) if ranks > 1 else size

    def mlp(inner, copies, weight_bytes):
        """``copies`` MLPs applied to every token."""
        inner //= ranks
        moved = copies * width * (h + inner)
        arithmetic = copies * tokens * (6 if c.gated_mlp else 4) * h * inner
        return arithmetic, stored(weight_bytes) + moved, moved

    used = round(c.distinct_experts(tokens) * sizes["expert"])
    return {
        # First norm, projections, attention over the cache, output projection.
        "attention": (
            tokens * (5 * h + 2 * h * (qkv + heads_width)) + 4 * tokens * context * heads_width,
            stored(sizes["attention"])
            + width * (2 * h + heads_width + qkv)
            + 2 * batch * context * kv_width * c.element_bytes,
            width * (2 * h + heads_width + qkv + 2 * kv_width),
        ),
        # First residual and second norm.
        "between": (6 * tokens * h, 3 * width * h, 2 * width * h),
        # Last residual, with two additions.
        "residual": (2 * tokens * h, 3 * width * h, width * h),
        "dense": mlp(c.intermediate, 1, sizes["dense"]),
        "shared": mlp(c.expert_intermediate, c.shared_experts, c.shared_experts * sizes["shared"]),
        "routed": mlp(c.expert_intermediate, c.experts_per_token, used),
        # One vector in and one score per vocabulary entry out, for each sequence.
        "output": (
            2 * batch * h * c.vocab,
            sizes["output"] + (batch * h * c.element_bytes if c.vocab else 0),
            batch * c.vocab * c.element_bytes,
        ),
    }


def _fused_stage(
    b, c, prefix, device, pool, request, layers, seq, element, x, weights, kv, after, token
):
    """One operator for a stage's layers, with the summed work and bytes of the split form.

    Its duration is one launch plus max(total work / rate, total bytes / bandwidth).
    The memory held by activations inside the stage is not modelled. The last stage
    outputs the token directly: a separate operator would queue behind other requests.
    It also runs the output layer, for the last position of each sequence only.

    Layers whose experts live on another device come first, as two operators each: all
    other work of the layer here, then the experts there. The remaining layers follow as
    the one operator. Layer order does not change the work of a step.
    """
    h, batch = c.hidden, c.batch
    kv_width = c.kv_width
    tokens = batch * seq
    width = tokens * element
    context = c.prompt_length + len(kv)  # every step appends one block
    cost = _layer_costs(c, tokens, context)
    attention = _total((1, cost["attention"]), (1, cost["between"]), (1, cost["residual"]))
    dense, shared, routed = cost["dense"], cost["shared"], cost["routed"]
    output_layer = cost["output"]

    def forward(name, where, memory, parts, inputs, outputs):
        """One operator with the summed cost of ``parts``."""
        flops, read, written = _total(*parts)
        b.op(
            f"{prefix}/{name}",
            inputs,
            outputs,
            where,
            dtype=c.dtype,
            flops=flops,
            read_bytes=((memory, read),),
            write_bytes=((memory, written),),
            request_id=request,
        )

    away = len(weights.experts)
    for i, tensor in enumerate(weights.experts):
        sent = b.tensor(f"{prefix}/attention{i}/output", width * h, dtype=c.dtype)
        forward(
            f"attention{i}",
            device,
            pool,
            ((1, attention), (1, shared)),
            [x, weights.resident, *kv, *after],
            [sent],
        )
        x, after = b.tensor(f"{prefix}/experts{i}/output", width * h, dtype=c.dtype), ()
        forward(
            f"experts{i}",
            weights.expert_device,
            weights.expert_pool,
            ((1, routed),),
            [sent, tensor],
            [x],
        )
    block = b.tensor(
        f"{prefix}/kv_append", 2 * width * kv_width * layers, dtype=c.dtype, persistent=True
    )
    out = token or b.tensor(f"{prefix}/output", width * h, dtype=c.dtype)
    here = weights.moe_layers - away
    forward(
        "forward",
        device,
        pool,
        (
            (layers - away, attention),
            (layers - weights.moe_layers, dense),
            (here, shared),
            (here, routed),
            (1 if token else 0, output_layer),
        ),
        [x, weights.resident, *kv, *after],
        [out, block],
    )
    kv.append(block)
    return out


def _split_stage(
    b, c, prefix, devices, pools, request, dense, seq, current, weights, kv, after, tokens, exchange
):
    """A stage whose every layer is divided over ``devices``: two operators and two sums.

    ``dense`` says for each layer whether it has an ordinary MLP, ``kv`` holds each rank's
    cache blocks, and ``tokens`` is each rank's token of the last stage, or None. The first
    operator of a layer ends with the attention's output projection, the second with the
    MLP's. The sum of the ranks' results follows each. Its additions are charged to the
    operator that uses it, without a start of their own.
    """
    p, h, count = len(devices), c.hidden, c.batch * seq
    size = count * h * c.element_bytes
    cost = _layer_costs(c, count, c.prompt_length + len(kv[0]), p)
    received = exchange_received_bytes(p, size, exchange)
    added = (received // c.element_bytes, received, 0)

    def forward(rank, name, parts, inputs, outputs):
        flops, read, written = _total(*parts)
        b.op(
            f"{prefix}/rank{rank}/{name}",
            inputs,
            outputs,
            devices[rank],
            dtype=c.dtype,
            flops=flops,
            read_bytes=((pools[rank], read),),
            write_bytes=((pools[rank], written),),
            request_id=request,
        )

    def summed(name, operators):
        """Run each rank's operator, then add up their results on every rank."""
        parts = exchange_outputs(b, f"{prefix}/{name}_sum", p, size, exchange, dtype=c.dtype)
        for rank, (work, inputs, more) in enumerate(operators):
            forward(rank, name, work, inputs, [*parts[rank], *more])
        return exchange_sums(
            b,
            f"{prefix}/{name}_sum",
            parts,
            devices,
            pools,
            size,
            exchange,
            dtype=c.dtype,
            request_id=request,
        )

    blocks = [
        b.tensor(
            f"{prefix}/rank{rank}/kv_append",
            2 * count * (c.kv_width // p) * c.element_bytes * len(dense),
            dtype=c.dtype,
            persistent=True,
        )
        for rank in range(p)
    ]
    # What each rank reads: the stage's input, later the parts of the last sum.
    held = [[x] for x in current]
    for layer, is_dense in enumerate(dense):
        first = layer == 0
        work = [(1, cost["attention"])]
        if not first:
            work += [(1, cost["residual"]), (1, added)]
        held = summed(
            f"attention{layer}",
            [
                (
                    work,
                    # The cache of the whole stage is one block per step, made by its first
                    # operator; the later ones follow it anyway.
                    [*held[r], weights[r], *([*kv[r], *after[r]] if first else ())],
                    [blocks[r]] if first else [],
                )
                for r in range(p)
            ],
        )
        parts = [(1, cost["dense"])] if is_dense else [(1, cost["shared"]), (1, cost["routed"])]
        held = summed(
            f"mlp{layer}",
            [
                ([(1, cost["between"]), (1, added), *parts], [*held[r], weights[r]], [])
                for r in range(p)
            ],
        )
    outputs = []
    for rank in range(p):
        kv[rank].append(blocks[rank])
        out = (
            tokens[rank] if tokens else b.tensor(f"{prefix}/rank{rank}/output", size, dtype=c.dtype)
        )
        parts = [(1, cost["residual"]), (1, added), (1 if tokens else 0, cost["output"])]
        forward(rank, "output", parts, [*held[rank], weights[rank]], [out])
        outputs.append(out)
    return tuple(outputs)


@dataclass(frozen=True)
class _StageWeights:
    """Weight tensors of a fused stage; ``experts`` has one per layer offloaded to
    ``expert_device``, and everything else is in ``resident``."""

    resident: str
    moe_layers: int = 0
    experts: tuple[str, ...] = ()
    expert_device: str = ""
    expert_pool: str = ""


@dataclass(frozen=True)
class TransformerConfig:
    layers: int = 2
    hidden: int = 64
    heads: int = 4
    kv_heads: int = 4
    intermediate: int = 128
    prompt_length: int = 8
    decode_steps: int = 2
    batch: int = 1
    microbatches: int = 1
    dtype: str = "bf16"
    gated_mlp: bool = True
    # Stored bits per weight element; None keeps the dtype width. Fractions cover
    # quantization metadata (for example 4.5). Arithmetic still runs in dtype.
    weight_bits: float | None = None
    # One operator per request, step and pipeline stage instead of nine per layer, so a
    # device finishes a request's whole layer range before it serves another request. With
    # several devices per stage: two operators per layer and device, with a sum after each.
    fuse_stages: bool = False
    # Width of one attention head; None means hidden / heads.
    head_dim: int | None = None
    # Mixture of experts: each token uses experts_per_token of the experts in a layer, and
    # every shared expert. Zero experts is a dense model. Needs fuse_stages.
    experts: int = 0
    experts_per_token: int = 0
    expert_intermediate: int = 0
    shared_experts: int = 0
    dense_layers: int = 0  # leading layers with an ordinary MLP of width intermediate
    # Stored bits of the non-shared experts; None means the same as the other weights.
    expert_bits: float | None = None
    # Vocabulary entries; zero leaves out both matrices of hidden * vocab elements. The
    # output layer is read in full by every step. The input embedding is only stored, at
    # weight_bits. Needs fuse_stages.
    vocab: int = 0
    # Stored bits of the output layer; None means the same as the other weights.
    output_bits: float | None = None

    @property
    def heads_width(self):
        return self.hidden if self.head_dim is None else self.heads * self.head_dim

    @property
    def kv_width(self):
        return self.kv_heads * (self.heads_width // self.heads)

    def distinct_experts(self, tokens):
        """Expected number of a layer's experts that ``tokens`` tokens use together.

        Assumes that every token picks its experts uniformly and independently.
        """
        if not self.experts:
            return 0
        return self.experts * (1 - (1 - self.experts_per_token / self.experts) ** tokens)

    def weight_counts(self):
        """Weight elements of one layer's matrices, with the dense MLP."""
        h, f = self.hidden, self.intermediate
        return {
            "qkv": h * (self.heads_width + 2 * self.kv_width),
            "out": self.heads_width * h,
            "up": h * f * (2 if self.gated_mlp else 1),
            "down": f * h,
        }

    def stored_bytes(self, elements, bits=None):
        bits = self.weight_bits if bits is None else bits
        return math.ceil(elements * (8 * self.element_bytes if bits is None else bits) / 8)

    @property
    def element_bytes(self):
        return 4 if self.dtype == "fp32" else 2

    def weight_bytes(self):
        """Stored bytes of one layer's attention, dense MLP, one shared and one other expert,
        and of the model's input embedding and output layer."""
        counts = self.weight_counts()
        up = self.hidden * self.expert_intermediate * (2 if self.gated_mlp else 1)
        down = self.hidden * self.expert_intermediate
        return {
            "attention": self.stored_bytes(counts["qkv"]) + self.stored_bytes(counts["out"]),
            "dense": self.stored_bytes(counts["up"]) + self.stored_bytes(counts["down"]),
            "shared": self.stored_bytes(up) + self.stored_bytes(down),
            "expert": self.stored_bytes(up, self.expert_bits)
            + self.stored_bytes(down, self.expert_bits),
            "embedding": self.stored_bytes(self.hidden * self.vocab),
            "output": self.stored_bytes(self.hidden * self.vocab, self.output_bits),
        }

    def validate(self, tp):
        values = (
            self.layers,
            self.hidden,
            self.heads,
            self.kv_heads,
            self.intermediate,
            self.prompt_length,
            self.batch,
            self.microbatches,
        )
        require(
            all(type(v) is int and v > 0 for v in values)
            and type(self.decode_steps) is int
            and self.decode_steps >= 0,
            "INVALID_TRANSFORMER",
            "dimensions",
            "positive integer dimensions and nonnegative decode_steps required",
        )
        require(
            self.head_dim is None or type(self.head_dim) is int and self.head_dim > 0,
            "INVALID_TRANSFORMER",
            "head_dim",
            "must be None or a positive integer",
        )
        require(
            (self.head_dim is not None or self.hidden % self.heads == 0)
            and self.heads % self.kv_heads == 0
            and self.heads % tp == 0
            and self.kv_heads % tp == 0
            and self.intermediate % tp == 0
            and self.expert_intermediate % tp == 0,
            "INVALID_TRANSFORMER",
            "shards",
            "head/hidden/intermediate dimensions must divide rank counts",
        )
        require(self.dtype in ("fp32", "bf16", "fp16"), "INVALID_DTYPE", "transformer", self.dtype)
        for name in ("weight_bits", "expert_bits", "output_bits"):
            bits = getattr(self, name)
            require(
                bits is None or type(bits) in (int, float) and 0 < bits <= 64,
                "INVALID_TRANSFORMER",
                name,
                "must be None or a number in (0, 64]",
            )
        require(
            type(self.fuse_stages) is bool,
            "INVALID_TRANSFORMER",
            "fuse_stages",
            "must be a boolean",
        )
        counts = (
            self.experts,
            self.experts_per_token,
            self.expert_intermediate,
            self.shared_experts,
            self.dense_layers,
        )
        require(
            all(type(v) is int and v >= 0 for v in counts)
            and (
                0 < self.experts_per_token <= self.experts
                and self.expert_intermediate > 0
                and self.dense_layers < self.layers
                if self.experts
                else not any(counts) and self.expert_bits is None
            ),
            "INVALID_TRANSFORMER",
            "experts",
            "needs 0 < experts_per_token <= experts, a positive expert_intermediate and "
            "dense_layers < layers; without experts the other expert fields must be unset",
        )
        require(
            not self.experts or self.fuse_stages,
            "INVALID_TRANSFORMER",
            "experts",
            "mixture-of-experts models need fuse_stages=True",
        )
        require(
            type(self.vocab) is int
            and self.vocab >= 0
            and (self.fuse_stages if self.vocab else self.output_bits is None),
            "INVALID_TRANSFORMER",
            "vocab",
            "must be a nonnegative integer and needs fuse_stages=True; output_bits needs vocab",
        )


class TransformerWorkloadBuilder:
    def __init__(self, config=None):
        self.config = config or TransformerConfig()

    def build(
        self,
        *,
        stages=(("gpu0",),),
        pools=(("hbm0",),),
        offload_pool=None,
        arrival_s=0,
        layers_per_stage=None,
        expert_offload=None,
        exchange="ring",
    ):
        """Expand the model; layers_per_stage gives each stage's contiguous layer count.

        ``expert_offload`` has one entry per stage: None, or (device, pool, n) to store and
        run the non-shared experts of n of the stage's layers there. The rest of those
        layers stays on the stage's own device.

        ``exchange`` is how the devices of one stage add up their results: "ring", or
        "direct" for a link between each two of them (see ``exchange_outputs``).
        """
        c = self.config
        require(
            bool(stages) and len(stages) == len(pools) and bool(stages[0]),
            "INVALID_PLACEMENT",
            "stages",
            "nonempty stages and pools required",
        )
        tp = len(stages[0])
        require(
            all(len(s) == len(p) == tp for s, p in zip(stages, pools, strict=False)),
            "INVALID_PLACEMENT",
            "stages",
            "uniform TP degree required",
        )
        c.validate(tp)
        require(
            exchange == "ring" or exchange == "direct" and c.fuse_stages,
            "INVALID_PLACEMENT",
            "exchange",
            "must be ring, or direct with fuse_stages=True",
        )
        require(
            tp == 1 or expert_offload is None,
            "INVALID_PLACEMENT",
            "expert_offload",
            "needs one device per stage",
        )
        require(
            len(stages) <= c.layers, "INVALID_PLACEMENT", "stages", "more PP stages than layers"
        )
        if layers_per_stage is None:
            stage_of = [layer * len(stages) // c.layers for layer in range(c.layers)]
        else:
            require(
                len(layers_per_stage) == len(stages)
                and all(type(n) is int and n > 0 for n in layers_per_stage)
                and sum(layers_per_stage) == c.layers,
                "INVALID_PLACEMENT",
                "layers_per_stage",
                "one positive layer count per stage, summing to layers, required",
            )
            stage_of = [stage for stage, n in enumerate(layers_per_stage) for _ in range(n)]
        require(
            not (c.fuse_stages and offload_pool),
            "INVALID_TRANSFORMER",
            "fuse_stages",
            "per-layer weight reloads need separate operators",
        )
        b = DAGBuilder("transformer_decoder")
        element = c.element_bytes
        h, f, batch = c.hidden, c.intermediate, c.batch
        heads_width, kv_width = c.heads_width, c.kv_width
        weights, reload = {}, []
        stage_layers = [stage_of.count(stage) for stage in range(len(stages))]

        dense_layers = c.dense_layers if c.experts else c.layers
        moe_layers = [
            sum(stage_of[layer] == stage for layer in range(dense_layers, c.layers))
            for stage in range(len(stages))
        ]
        offloads = (None,) * len(stages) if expert_offload is None else tuple(expert_offload)
        require(
            len(offloads) == len(stages)
            and all(
                entry is None
                or len(entry) == 3
                and all(type(name) is str and name for name in entry[:2])
                and type(entry[2]) is int
                and 0 < entry[2] <= moe
                for entry, moe in zip(offloads, moe_layers, strict=True)
            ),
            "INVALID_PLACEMENT",
            "expert_offload",
            "one entry per stage, None or (device, pool, n) with n at most the stage's "
            "mixture-of-experts layers, required",
        )
        weight_bytes = {name: c.stored_bytes(n // tp) for name, n in c.weight_counts().items()}
        # Non-request weights are shared across microbatches and token steps.
        if c.fuse_stages:
            for stage, layers in enumerate(stage_layers):
                sizes, moe = c.weight_bytes(), moe_layers[stage]
                where, home, away = offloads[stage] or ("", "", 0)
                routed = c.experts * sizes["expert"]
                if tp > 1:
                    # Every rank keeps the embedding and the output layer whole.
                    divided = (
                        layers * sizes["attention"]
                        + (layers - moe) * sizes["dense"]
                        + moe * (c.shared_experts * sizes["shared"] + routed)
                    )
                    whole = (sizes["embedding"] if stage == 0 else 0) + (
                        sizes["output"] if stage == len(stages) - 1 else 0
                    )
                    weights[stage] = tuple(
                        b.tensor(
                            f"weights/stage{stage}/rank{rank}",
                            math.ceil(divided / tp) + whole,
                            dtype=c.dtype,
                            pools=(pool,),
                            persistent=True,
                        )
                        for rank, pool in enumerate(pools[stage])
                    )
                    continue
                resident = b.tensor(
                    f"weights/stage{stage}",
                    layers * sizes["attention"]
                    + (layers - moe) * sizes["dense"]
                    + moe * c.shared_experts * sizes["shared"]
                    + (moe - away) * routed
                    + (sizes["embedding"] if stage == 0 else 0)
                    + (sizes["output"] if stage == len(stages) - 1 else 0),
                    dtype=c.dtype,
                    pools=pools[stage],
                    persistent=True,
                )
                experts = tuple(
                    b.tensor(
                        f"weights/stage{stage}/experts{i}",
                        routed,
                        dtype=c.dtype,
                        pools=(home,),
                        persistent=True,
                    )
                    for i in range(away)
                )
                weights[stage] = _StageWeights(resident, moe, experts, where, home)
        for layer in range(0 if c.fuse_stages else c.layers):
            stage = stage_of[layer]
            for rank in range(tp):
                for name, size in weight_bytes.items():
                    tid = b.tensor(
                        f"weights/{layer}/{rank}/{name}",
                        size,
                        dtype=c.dtype,
                        pools=(offload_pool or pools[stage][rank],),
                        persistent=True,
                    )
                    weights[layer, rank, name] = tid
                    if offload_pool:
                        reload.append(tid)
        requests = []
        for micro in range(c.microbatches):
            q = f"request{micro}"
            kv_blocks = defaultdict(list)
            token_outputs = []
            ranks_tokens = ()  # each rank's own copy of the last token, in split stages
            for step in range(c.decode_steps + 1):
                seq = c.prompt_length if step == 0 else 1
                context = c.prompt_length + step
                input_size = batch * seq * h * element
                # Prompt activations start at the entry rank. A decode step instead
                # receives the previous token id and embeds it locally at zero cost. In a
                # fused split stage every rank embeds the prompt too and picks each token
                # itself from the same scores, so neither is sent between ranks.
                x = b.tensor(
                    f"{q}/step{step}/input",
                    input_size,
                    dtype=c.dtype,
                    pools=pools[0] if step or c.fuse_stages else pools[0][:1],
                )
                current = (x,) * tp
                # One 4-byte id per sequence of the batch.
                new_token = partial(b.tensor, f"{q}/token{step}", 4 * batch, dtype=c.dtype)
                for stage in range(len(stages) if c.fuse_stages and tp > 1 else 0):
                    last = stage == len(stages) - 1
                    own = [new_token()] if last else []
                    own += [
                        b.tensor(f"{q}/token{step}/rank{r}", 4 * batch, dtype=c.dtype)
                        for r in range(1, tp if last else 0)
                    ]
                    current = _split_stage(
                        b,
                        c,
                        f"{q}/step{step}/stage{stage}",
                        stages[stage],
                        pools[stage],
                        q,
                        [i < dense_layers for i, s in enumerate(stage_of) if s == stage],
                        seq,
                        current,
                        weights[stage],
                        [kv_blocks[stage, r] for r in range(tp)],
                        [ranks_tokens[r : r + 1] if stage == 0 else () for r in range(tp)],
                        own,
                        exchange,
                    )
                    ranks_tokens = own or ranks_tokens
                for stage in range(len(stages) if c.fuse_stages and tp == 1 else 0):
                    current = (
                        _fused_stage(
                            b,
                            c,
                            f"{q}/step{step}/stage{stage}",
                            stages[stage][0],
                            pools[stage][0],
                            q,
                            stage_layers[stage],
                            seq,
                            element,
                            current[0],
                            weights[stage],
                            kv_blocks[stage],
                            token_outputs[-1:] if stage == 0 else (),
                            new_token() if stage == len(stages) - 1 else None,
                        ),
                    )
                for layer in range(0 if c.fuse_stages else c.layers):
                    stage = stage_of[layer]
                    devices, memory = stages[stage], pools[stage]
                    prefix = f"{q}/step{step}/layer{layer}"
                    partials = []
                    for rank in range(tp):
                        op = partial(
                            _costed_op,
                            b,
                            f"{prefix}/rank{rank}",
                            devices[rank],
                            memory[rank],
                            c.dtype,
                            q,
                        )

                        norm = op(
                            "norm1",
                            [current[rank]],
                            input_size,
                            5 * batch * seq * h,
                            "norm",
                            triggers=token_outputs[-1:] if layer == 0 else (),
                        )
                        block_size = 2 * batch * seq * kv_width // tp * element
                        block = b.tensor(
                            f"{prefix}/rank{rank}/kv_append",
                            block_size,
                            dtype=c.dtype,
                            persistent=True,
                        )
                        qkv = op(
                            "qkv",
                            [norm, weights[layer, rank, "qkv"]],
                            batch * seq * (heads_width + 2 * kv_width) // tp * element,
                            2 * batch * seq * h * (heads_width + 2 * kv_width) // tp,
                            extra_outputs=(block,),
                        )
                        kv_blocks[layer, rank].append(block)
                        attention = op(
                            "attention",
                            [qkv, *kv_blocks[layer, rank]],
                            batch * seq * heads_width * element // tp,
                            4 * batch * seq * context * heads_width // tp,
                            "attention",
                        )
                        projected = op(
                            "projection",
                            [attention, weights[layer, rank, "out"]],
                            input_size,
                            2 * batch * seq * h * heads_width // tp,
                        )
                        partials.append(projected)
                    reduced = ring_all_reduce(
                        b,
                        f"{prefix}/attention_ar",
                        partials,
                        devices,
                        memory,
                        input_size,
                        dtype=c.dtype,
                        request_id=q,
                    )
                    mlp = []
                    for rank in range(tp):
                        prefix_rank = f"{prefix}/rank{rank}"

                        local = partial(
                            _costed_op, b, prefix_rank, devices[rank], memory[rank], c.dtype, q
                        )

                        residual = local(
                            "residual1",
                            [current[rank], reduced[rank]],
                            input_size,
                            batch * seq * h,
                            "elementwise",
                        )
                        norm = local("norm2", [residual], input_size, 5 * batch * seq * h, "norm")
                        up = local(
                            "mlp_up",
                            [norm, weights[layer, rank, "up"]],
                            batch * seq * f // tp * element,
                            (4 if c.gated_mlp else 2) * batch * seq * h * f // tp,
                            "gemm",
                        )
                        down = local(
                            "mlp_down",
                            [up, weights[layer, rank, "down"]],
                            input_size,
                            2 * batch * seq * h * f // tp,
                            "gemm",
                        )
                        mlp.append(down)
                    reduced_mlp = ring_all_reduce(
                        b,
                        f"{prefix}/mlp_ar",
                        mlp,
                        devices,
                        memory,
                        input_size,
                        dtype=c.dtype,
                        request_id=q,
                    )
                    current_out = []
                    for rank in range(tp):
                        tid = b.tensor(f"{prefix}/rank{rank}/output", input_size, dtype=c.dtype)
                        b.op(
                            f"{prefix}/rank{rank}/residual2",
                            [reduced[rank], reduced_mlp[rank], current[rank]],
                            [tid],
                            devices[rank],
                            op_type="elementwise",
                            dtype=c.dtype,
                            flops=2 * batch * seq * h,
                            read_bytes=((memory[rank], 3 * input_size),),
                            write_bytes=((memory[rank], input_size),),
                            request_id=q,
                        )
                        current_out.append(tid)
                    current = tuple(current_out)
                if c.fuse_stages:
                    token = current[0]
                else:
                    token = new_token()
                    b.op(
                        f"{q}/emit{step}",
                        [current[0]],
                        [token],
                        stages[-1][0],
                        op_type="sync",
                        dtype=c.dtype,
                        duration_s=0,
                        request_id=q,
                    )
                token_outputs.append(token)
            markers = tuple((f"token_{i}", tid) for i, tid in enumerate(token_outputs))
            if batch > 1:
                # Every step delivers one token per sequence; results must say how many.
                markers += ((f"batch_{batch}", token_outputs[0]),)
            requests.append(
                RequestSpec(
                    id=q,
                    arrival_s=arrival_s,
                    output_tensor_ids=tuple(token_outputs),
                    markers=markers,
                )
            )
        workload, plan = b.build(
            requests,
            final_output_pools=[(t, pools[0][0]) for r in requests for t in r.output_tensor_ids],
        )
        if reload:
            plan = plan.model_copy(update={"reload_tensor_ids": tuple(reload)})
        return workload, plan


def llm_metrics(result):
    """Times are per decode step; token counts and throughput cover the whole batch."""
    requests = []
    for req in result.requests:
        markers = sorted(
            (
                (int(k.split("_")[1]), v)
                for k, v in req["markers"].items()
                if k.startswith("token_")
            ),
            key=lambda x: x[0],
        )
        times = [t for _, t in markers if t is not None]
        batch = next((int(k[6:]) for k in req["markers"] if k.startswith("batch_")), 1)
        requests.append(
            {
                "request_id": req["request_id"],
                "ttft_s": times[0] - req["arrival_s"] if times else None,
                "itl_s": [b - a for a, b in zip(times, times[1:], strict=False)],
                "tpot_s": (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else None,
                "batch_size": batch,
                "delivered_tokens": batch * len(times),
            }
        )
    tokens = sum(r["delivered_tokens"] for r in requests)
    return {
        "requests": requests,
        "output_tokens_per_s": tokens / result.makespan_s if result.makespan_s else None,
        "kv_policy": "append-only immutable blocks retained through run; no paging/prefix sharing",
    }
