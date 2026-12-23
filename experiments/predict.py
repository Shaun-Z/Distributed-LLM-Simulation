"""Overlay the theorist's predictions (docs/theory/predictions.py) on study points.

The predictor mirrors the simulator's billing rules, so agreement shows that the scenario
was configured as intended, not that the model matches real hardware.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "theory"))

import moe as moe_theory  # noqa: E402
import predictions as theory  # noqa: E402

from experiments.workloads import MODELS, SPILL_RESERVE_BYTES  # noqa: E402

# The models of moe_studies under the names of docs/theory/moe.py.
MOE_NAMES = {
    "gpt-oss-120b": "gpt-oss-120b",
    "qwen3-235b": "Qwen3-235B-A22B",
    "deepseek-r1": "DeepSeek-V3/R1",
}


def predict(point):
    """{"ttft_s", "tpot_s"} for one point with a fixed network and a single request."""
    if "home" in point:
        from experiments import home_studies

        return home_studies.predict(point)
    if point["mode"] == "moe":
        arguments = dict(point["theory"])
        # The theory has one speed of a desktop's main memory; a point may state another.
        usual, usual_bus = moe_theory.DESKTOP, moe_theory.C.bus
        if speed := arguments.pop("main_Bps", None):
            moe_theory.DESKTOP = type(usual)(usual.flops, speed, usual.launch_s, usual.mem_bytes)
            # Copies to the card cannot outrun that memory either.
            moe_theory.C.bus = lambda name: usual_bus(name, speed)
        try:
            first, per_token, _ = moe_theory.request(
                moe_theory.MODELS[MOE_NAMES[point["workload"]["model"]]], **arguments
            )
        finally:
            moe_theory.DESKTOP, moe_theory.C.bus = usual, usual_bus
        return {"ttft_s": first, "tpot_s": per_token}
    if point["workload"].get("fuse_stages"):
        return {}  # single requests on stage-level operators are compared as concurrent loads
    model = theory.Model(**MODELS[point["workload"]["model"]])
    prompt, steps = point["workload"]["prompt_length"], point["workload"]["decode_steps"]
    devices, hops, reloads = theory.from_scenario(point["devices"])
    reserve = point["workload"].get("reserve_bytes", SPILL_RESERVE_BYTES)
    if load := point.get("load"):
        if point["mode"] != "pipeline" or not load["fused"]:
            return {}  # no closed form for these loads
        at = theory.batched_point(
            model,
            devices,
            hops,
            prompt_length=prompt,
            decode_steps=steps,
            batch=load["batch"],
            groups=load["requests"],
        )
        found = {
            "ttft_s": at["ttft_last_s"],
            "tpot_s": at["tpot_s"],
            "tokens_per_s": load["copies"] * at["tokens_per_s"],
        }
        if "run_tokens_per_s" in at:  # replayed request by request, not a steady-state formula
            found["run_tokens_per_s"] = load["copies"] * at["run_tokens_per_s"]
        return found
    if point["mode"] == "pipeline":
        request = theory.pipeline_request(
            model,
            devices,
            hops,
            prompt_length=prompt,
            decode_steps=steps,
            split=point.get("layers"),
        )
        return {"ttft_s": request["ttft_s"], "tpot_s": request["tpot_s"]}
    if point["mode"] == "cpu_offload":
        device = point["devices"][0].device_class
        cpu = theory.Dev(device.cpu_flops, device.host_memory_Bps, device.launch_s)
        budget = devices[0].mem_bytes - reserve
        on_gpu = min(int(budget // model.layer_weight_bytes()), model.layers - 1)
        pcie = ((5e-6, device.pcie_Bps),)
        request = theory.pipeline_request(
            model,
            [devices[0], cpu],
            [pcie, pcie],
            prompt_length=prompt,
            decode_steps=steps,
            split=(on_gpu, model.layers - on_gpu),
        )
        return {"ttft_s": request["ttft_s"], "tpot_s": request["tpot_s"]}
    if point["mode"] == "cpu_hybrid":
        device = point["devices"][0].device_class
        cpu = theory.Dev(device.cpu_flops, device.host_memory_Bps, device.launch_s)
        budget = devices[0].mem_bytes - reserve
        on_gpu = min(int(budget // model.layer_weight_bytes()), model.layers - 1)
        # Approximate: the theorist leaves out the hand-over of the first token.
        request = theory.gpu_cpu_offload(
            model,
            devices[0],
            cpu,
            device.pcie_Bps,
            on_gpu,
            prompt_length=prompt,
            decode_steps=steps,
            hybrid=True,
        )
        return {"ttft_s": request["ttft_s"], "tpot_s": request["tpot_s"]}
    if point["mode"] == "tp":

        def ring(seq, context):
            return theory.tp_step(
                model, devices[0], hops[0], len(devices), seq=seq, context=context
            ).total_s

        decode = [ring(1, prompt + k) for k in range(1, steps + 1)]
        return {"ttft_s": ring(prompt, prompt), "tpot_s": sum(decode) / len(decode)}
    budget = devices[0].mem_bytes - reserve

    def step(seq, context):
        return theory.spill_step(model, devices[0], reloads[0], budget, seq=seq, context=context)[
            0
        ].total_s

    decode = [step(1, prompt + k) for k in range(1, steps + 1)]
    return {"ttft_s": step(prompt, prompt), "tpot_s": sum(decode) / len(decode)}
