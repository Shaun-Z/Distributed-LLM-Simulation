"""Reference workloads and placements of the collaborative-inference study."""

from __future__ import annotations

from distributed_llm_simulation.spec import PlacementPlan, WorkloadSpec
from distributed_llm_simulation.workloads import TransformerConfig, TransformerWorkloadBuilder
from experiments.scenarios import GB, compute_id, pool_ids

# 70B-class decoder: about 68.5e9 weight elements. 4.5 bits per element stands for a
# 4-bit quantization plus its scaling metadata, about 38.5 GB of weights.
MODELS = {
    "70b": {
        "layers": 80,
        "hidden": 8192,
        "heads": 64,
        "kv_heads": 8,
        "intermediate": 28672,
        "weight_bits": 4.5,
    },
    "8b": {
        "layers": 32,
        "hidden": 4096,
        "heads": 32,
        "kv_heads": 8,
        "intermediate": 14336,
        "weight_bits": 4.5,
    },
    # The model of the public llama.cpp benchmarks, used to calibrate and check devices.
    "7b": {
        "layers": 32,
        "hidden": 4096,
        "heads": 32,
        "kv_heads": 32,
        "intermediate": 11008,
        "weight_bits": 4.5,
    },
    # A 405B-class model that no single device here can hold.
    "405b": {
        "layers": 126,
        "hidden": 16384,
        "heads": 128,
        "kv_heads": 8,
        "intermediate": 53248,
        "weight_bits": 4.5,
    },
    # The 70B model as published in the Q4_K_M mix of formats (39.59 GiB file), the one the
    # public 70B measurements use.
    "70b-q4km": {
        "layers": 80,
        "hidden": 8192,
        "heads": 64,
        "kv_heads": 8,
        "intermediate": 28672,
        "weight_bits": 4.82,
    },
}

# Memory kept free of weights on a device that cannot hold the whole model, for KV,
# activations and the weight block currently being streamed in.
SPILL_RESERVE_BYTES = 2 * GB


def wide_hidden_states(workload, bits):
    """The same workload, but hidden states are transferred with ``bits`` per element.

    The models here keep activations in 16 bits; llama.cpp computes in 32 by default and
    sends them that wide. Every leg of a transfer between computers carries the wider
    format: where it goes from the graphics card to main memory and back to the other card,
    the copies over PCIe on both sides are doubled as well as the network. Only the bytes of
    a transfer change (a tensor's ``wire_bytes``):
    the memory held, the kernels, the KV cache and the weights stay as they are. Hidden
    states are the inputs and outputs of the stages; the 4-byte token ids stay as they are.
    """
    if bits == 16:
        return workload
    tensors = tuple(
        t.model_copy(update={"wire_bytes": t.storage_bytes * bits // 16})
        if t.id.endswith(("/input", "/output")) and t.dtype == "bf16"
        else t
        for t in workload.tensors
    )
    return workload.model_copy(update={"tensors": tensors})


def pipeline(
    devices,
    *,
    model,
    prompt_length,
    decode_steps,
    microbatches=1,
    layers=None,
    batch=1,
    fuse_stages=False,
    hidden_bits=16,
):
    """Contiguous layer ranges on consecutive devices; device 0 holds the client's prompt.

    ``batch`` sequences move in lockstep as one request; ``microbatches`` independent
    requests are in flight at the same time. ``fuse_stages`` makes all layers of one
    stage a single operator, so a device finishes them before it serves another request.
    """
    config = TransformerConfig(
        **MODELS[model],
        prompt_length=prompt_length,
        decode_steps=decode_steps,
        microbatches=microbatches,
        batch=batch,
        fuse_stages=fuse_stages,
    )
    workload, plan = TransformerWorkloadBuilder(config).build(
        stages=tuple((compute_id(i),) for i in range(len(devices))),
        pools=tuple((pool_ids(i, d)[0],) for i, d in enumerate(devices)),
        layers_per_stage=layers,
    )
    return wide_hidden_states(workload, hidden_bits), plan


def tensor_parallel(devices, *, model, prompt_length, decode_steps):
    """Every device computes a slice of every layer and exchanges results twice per layer."""
    config = TransformerConfig(
        **MODELS[model], prompt_length=prompt_length, decode_steps=decode_steps
    )
    return TransformerWorkloadBuilder(config).build(
        stages=(tuple(compute_id(i) for i in range(len(devices))),),
        pools=(tuple(pool_ids(i, d)[0] for i, d in enumerate(devices)),),
    )


def single_gpu_cpu(
    device,
    *,
    model,
    prompt_length,
    decode_steps,
    prompt_on_gpu=False,
    batch=1,
    reserve_bytes=SPILL_RESERVE_BYTES,
):
    """A desktop alone: the layers that do not fit in GPU memory are run by its CPU.

    This is the usual partial offload of local inference tools. With ``prompt_on_gpu`` the
    prompt step also runs those layers on the GPU, streaming their weights over PCIe, and
    only the token-by-token steps use the CPU.
    """
    host = compute_id(0).split("/")[0]
    vram, ram, _ = pool_ids(0, device)
    cpu = f"{host}/cpu"
    budget = device.device_class.usable_memory_bytes - reserve_bytes
    on_gpu = min(budget // layer_weight_bytes(model), MODELS[model]["layers"] - 1)
    config = TransformerConfig(
        **MODELS[model], prompt_length=prompt_length, decode_steps=decode_steps, batch=batch
    )
    workload, plan = TransformerWorkloadBuilder(config).build(
        stages=((compute_id(0),), (cpu,)),
        pools=((vram,), (ram,)),
        layers_per_stage=(on_gpu, MODELS[model]["layers"] - on_gpu),
    )
    if not prompt_on_gpu:
        return workload, plan

    def moved(oid):
        return oid.startswith("request0/step0/")

    placement = dict(plan.op_compute)
    operators = []
    for op in workload.operators:
        if moved(op.id) and placement[op.id] == cpu:
            placement[op.id] = compute_id(0)
            op = op.model_copy(
                update={
                    field: tuple((vram, size) for _, size in getattr(op, field))
                    for field in ("read_bytes", "write_bytes")
                }
            )
        operators.append(op)
    workload = WorkloadSpec.model_validate(
        {**workload.model_dump(), "operators": [o.model_dump() for o in operators]}
    )
    # Weights that live in host memory are dropped from the GPU again after each use.
    streamed = tuple(
        t.id for t in workload.tensors if t.id.startswith("weights/") and ram in t.initial_pool_ids
    )
    plan = PlacementPlan.model_validate(
        {
            **plan.model_dump(),
            "op_compute": tuple(placement.items()),
            "reload_tensor_ids": streamed,
        }
    )
    return workload, plan


def layer_weight_bytes(model):
    """Weight bytes of one layer."""
    workload, _ = TransformerWorkloadBuilder(
        TransformerConfig(**{**MODELS[model], "layers": 1}, prompt_length=1, decode_steps=0)
    ).build()
    return weight_bytes(workload)


def single_device_spill(
    device,
    *,
    model,
    prompt_length,
    decode_steps,
    batch=1,
    reserve_bytes=SPILL_RESERVE_BYTES,
):
    """Baseline B1: one device, keeping what fits and re-reading the rest every token.

    Weights stay resident in layer order until the memory budget is used. The overflow
    lives in host memory on a discrete GPU (read over PCIe) and on SSD otherwise, and is
    streamed in again every time a layer runs. There is no prefetching.
    """
    workload, plan = pipeline(
        (device,),
        model=model,
        prompt_length=prompt_length,
        decode_steps=decode_steps,
        batch=batch,
    )
    work, net, ssd = pool_ids(0, device)
    home = net if device.device_class.host_memory_bytes else ssd
    budget = device.device_class.usable_memory_bytes - reserve_bytes
    used, spilled = 0, []
    tensors = []
    for tensor in workload.tensors:
        if tensor.id.startswith("weights/"):
            if used + tensor.storage_bytes <= budget:
                used += tensor.storage_bytes
            else:
                spilled.append(tensor.id)
                tensor = tensor.model_copy(update={"initial_pool_ids": (home,)})
        tensors.append(tensor)
    workload = WorkloadSpec.model_validate(
        {**workload.model_dump(), "tensors": [t.model_dump() for t in tensors]}
    )
    plan = PlacementPlan.model_validate({**plan.model_dump(), "reload_tensor_ids": tuple(spilled)})
    return workload, plan


def weight_bytes(workload):
    return sum(t.storage_bytes for t in workload.tensors if t.id.startswith("weights/"))
