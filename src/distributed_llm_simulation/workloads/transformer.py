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

from ..compiler.collectives import ring_all_reduce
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


def _fused_stage(
    b, c, prefix, device, pool, request, layers, seq, element, x, weights, kv, after, token
):
    """One operator for a stage's layers, with the summed work and bytes of the split form.

    Its duration is one launch plus max(total work / rate, total bytes / bandwidth).
    The memory held by activations inside the stage is not modelled. The last stage
    outputs the token directly: a separate operator would queue behind other requests.
    """
    h, f, batch = c.hidden, c.intermediate, c.batch
    kv_width = c.kv_heads * (h // c.heads)
    width = batch * seq * element
    context = c.prompt_length + len(kv)  # every step appends one block
    block = b.tensor(
        f"{prefix}/kv_append", 2 * width * kv_width * layers, dtype=c.dtype, persistent=True
    )
    out = token or b.tensor(f"{prefix}/output", width * h, dtype=c.dtype)
    qkv = h + 2 * kv_width
    flops = batch * seq * (13 * h + 2 * h * (qkv + h) + (6 if c.gated_mlp else 4) * h * f)
    flops += 4 * batch * seq * context * h
    cached = 2 * batch * context * kv_width * element
    b.op(
        f"{prefix}/forward",
        [x, weights, *kv, *after],
        [out, block],
        device,
        dtype=c.dtype,
        flops=layers * flops,
        read_bytes=(
            (
                pool,
                b.tensors[weights].storage_bytes + layers * (width * (10 * h + qkv + f) + cached),
            ),
        ),
        write_bytes=((pool, layers * width * (7 * h + qkv + 2 * kv_width + f)),),
        request_id=request,
    )
    kv.append(block)
    return out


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
    # device finishes a request's whole layer range before it serves another request.
    fuse_stages: bool = False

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
            self.hidden % self.heads == 0
            and self.heads % self.kv_heads == 0
            and self.heads % tp == 0
            and self.kv_heads % tp == 0
            and self.intermediate % tp == 0,
            "INVALID_TRANSFORMER",
            "shards",
            "head/hidden/intermediate dimensions must divide rank counts",
        )
        require(self.dtype in ("fp32", "bf16", "fp16"), "INVALID_DTYPE", "transformer", self.dtype)
        require(
            self.weight_bits is None
            or type(self.weight_bits) in (int, float)
            and 0 < self.weight_bits <= 64,
            "INVALID_TRANSFORMER",
            "weight_bits",
            "must be None or a number in (0, 64]",
        )
        require(
            type(self.fuse_stages) is bool and not (self.fuse_stages and tp > 1),
            "INVALID_TRANSFORMER",
            "fuse_stages",
            "must be a boolean, and needs one device per stage",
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
    ):
        """Expand the model; layers_per_stage gives each stage's contiguous layer count."""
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
        element = 4 if c.dtype == "fp32" else 2
        weight_bits = 8 * element if c.weight_bits is None else c.weight_bits
        h, f, batch = c.hidden, c.intermediate, c.batch
        kv_width = c.kv_heads * (h // c.heads)
        weights, reload = {}, []
        stage_layers = [stage_of.count(stage) for stage in range(len(stages))]

        counts = {
            "qkv": h * (h + 2 * kv_width) // tp,
            "out": h * h // tp,
            "up": h * f * (2 if c.gated_mlp else 1) // tp,
            "down": f * h // tp,
        }
        weight_bytes = {name: math.ceil(n * weight_bits / 8) for name, n in counts.items()}
        # Non-request weights are shared across microbatches and token steps.
        if c.fuse_stages:
            for stage, layers in enumerate(stage_layers):
                weights[stage] = b.tensor(
                    f"weights/stage{stage}",
                    layers * sum(weight_bytes.values()),
                    dtype=c.dtype,
                    pools=pools[stage],
                    persistent=True,
                )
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
            for step in range(c.decode_steps + 1):
                seq = c.prompt_length if step == 0 else 1
                context = c.prompt_length + step
                input_size = batch * seq * h * element
                # Prompt activations start at the entry rank. A decode step instead
                # receives the previous token id and embeds it locally at zero cost.
                x = b.tensor(
                    f"{q}/step{step}/input",
                    input_size,
                    dtype=c.dtype,
                    pools=pools[0] if step else pools[0][:1],
                )
                current = (x,) * tp
                # One 4-byte id per sequence of the batch.
                new_token = partial(b.tensor, f"{q}/token{step}", 4 * batch, dtype=c.dtype)
                for stage in range(len(stages) if c.fuse_stages else 0):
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
                            batch * seq * (h + 2 * kv_width) // tp * element,
                            2 * batch * seq * h * (h + 2 * kv_width) // tp,
                            extra_outputs=(block,),
                        )
                        kv_blocks[layer, rank].append(block)
                        attention = op(
                            "attention",
                            [qkv, *kv_blocks[layer, rank]],
                            input_size // tp,
                            4 * batch * seq * context * h // tp,
                            "attention",
                        )
                        projected = op(
                            "projection",
                            [attention, weights[layer, rank, "out"]],
                            input_size,
                            2 * batch * seq * h * h // tp,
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
