"""Overlay the theorist's predictions (docs/theory/predictions.py) on study points.

The predictor mirrors the simulator's billing rules, so agreement shows that the scenario
was configured as intended, not that the model matches real hardware.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "theory"))

import predictions as theory  # noqa: E402

from experiments.workloads import MODELS, SPILL_RESERVE_BYTES  # noqa: E402


def predict(point):
    """{"ttft_s", "tpot_s"} for one point with a fixed network and a single request."""
    model = theory.Model(**MODELS[point["workload"]["model"]])
    prompt, steps = point["workload"]["prompt_length"], point["workload"]["decode_steps"]
    devices, hops, reloads = theory.from_scenario(point["devices"])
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
        budget = devices[0].mem_bytes - SPILL_RESERVE_BYTES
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
        return {}  # no closed form was written for the mixed GPU and CPU placement
    if point["mode"] == "tp":

        def ring(seq, context):
            return theory.tp_step(
                model, devices[0], hops[0], len(devices), seq=seq, context=context
            ).total_s

        decode = [ring(1, prompt + k) for k in range(1, steps + 1)]
        return {"ttft_s": ring(prompt, prompt), "tpot_s": sum(decode) / len(decode)}
    budget = devices[0].mem_bytes - SPILL_RESERVE_BYTES

    def step(seq, context):
        return theory.spill_step(model, devices[0], reloads[0], budget, seq=seq, context=context)[
            0
        ].total_s

    decode = [step(1, prompt + k) for k in range(1, steps + 1)]
    return {"ttft_s": step(prompt, prompt), "tpot_s": sum(decode) / len(decode)}
