"""Device classes calibrated from public benchmarks (experiments/hardware_sources.json).

The classes are added to ``DEVICE_CLASSES`` under new keys; the synthetic ones are not
touched. Memory speed, arithmetic rate and the fixed cost per operator are back-derived by
``docs/theory/calibration.py`` from llama.cpp benchmark results, so they are effective
figures under the simulator's billing, not datasheet peaks.

    uv run python experiments/real_devices.py          # table of the classes
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs" / "theory"))

import calibration as C  # noqa: E402

from experiments.scenarios import DEVICE_CLASSES, DeviceClass  # noqa: E402

SOURCES = ROOT / "experiments" / "hardware_sources.json"
GIB = 2**30
# The calibration is theorist's (docs/theory/calibration.py, predictions.md section 15);
# this maps the keys of the source table to its names.
NAMES = {
    "mac_m4_16": "Mac mini M4 16 GB",
    "mac_m6_32": "Mac mini M6 32 GB",
    "mac_m5pro_64": "Mac mini M5 Pro 64 GB",
    "agx_orin_64": "Jetson AGX Orin 64 GB",
    "orin_nx_16": "Jetson Orin NX 16 GB",
    "strix_128": "Strix Halo 128 GB",
    "rtx3090": "RTX 3090 desktop",
    "rtx4090": "RTX 4090 desktop",
    "rtx5090": "RTX 5090 desktop",
    "dgx_spark_128": "DGX Spark 128 GB",
}


def load_sources():
    return json.loads(SOURCES.read_text())


def two_formats(entry):
    """A device fitted to 7B Q4_0 and F16, for the two Mac Studios, which the calibration of
    docs/theory has no entry for; the same fit as its Apple machines."""
    bench = entry["benchmark"]
    small = C.model(C.LLAMA2_7B, C.Q4_0)
    large = C.model(C.LLAMA2_7B, C.F16)
    f16 = entry["benchmark_other_formats"]["F16"]["tg128"]
    return C.fit([(small, bench["tg128"]), (large, f16)], (small, bench["pp512"]))


def check_inputs(key, table):
    """Every figure and assumption of the calibration must be the one recorded with its
    source; nothing is skipped silently."""
    entry = table["devices"][key]
    if entry.get("fit") == "two_formats":
        return  # fitted to the recorded figures themselves
    name = NAMES[key]
    stand = entry.get("stand_in")
    if stand:  # calibrated on another module's benchmark, written out in calibration.py
        model = C.model(C.NANO_8B, 4.80)
        launch = table["devices"]["agx_orin_64"]["launch_us"]["value"] * 1e-6
        ours = C.fit([(model, stand["tg128"])], (model, stand["pp512"]), launch_s=launch)
        theirs = C.device(name)
        recorded = (ours.flops, ours.mem_Bps, entry["usable_GiB"]["value"] * GIB)
        used = (theirs.flops, theirs.mem_Bps, theirs.mem_bytes)
    else:
        rate, pp, extra, usable, bus = C.DEVICES[name]
        bench, other = entry["benchmark"], entry.get("benchmark_other_formats", {})
        recorded = [bench["tg128"], bench["pp512"], entry["usable_GiB"]["value"]]
        used = [rate, pp, usable]
        if isinstance(extra, tuple):
            f16 = other["F16"]
            recorded.append(f16.get("tg128", f16.get("tg512")))
            used.append(extra[1])
        elif isinstance(extra, str):
            recorded.append(entry["launch_us"]["value"])
            used.append(round(C.device(extra).launch_s * 1e6, 1))
        elif "launch_s" in extra:
            recorded.append(entry["launch_us"]["value"])
            used.append(round(extra["launch_s"] * 1e6, 1))
        else:
            recorded.append(entry["measured_memory_GBps"]["value"] * 1e9)
            used.append(extra["memory_Bps"])
        if "pcie_GBps" in entry:
            recorded.append(entry["pcie_GBps"]["value"] * 1e9)
            used.append(bus)
    if list(recorded) != list(used):
        raise ValueError(f"{key}: source table {recorded} and calibration {used} differ")


def device_class(key, table=None, host_memory_GBps=None, cpu_TFLOPs=None):
    """The simulator's class for one product; the last two override a desktop's processor."""
    table = table or load_sources()
    entry = table["devices"][key]
    check_inputs(key, table)
    common, host = table["common"], table["discrete_host"]
    fitted = entry.get("fit") == "two_formats"
    device = two_formats(entry) if fitted else C.device(NAMES[key])
    fields = {
        "name": key,
        "published": True,
        "usable_memory_bytes": int(entry["usable_GiB"]["value"] * GIB),
        "memory_Bps": round(device.mem_Bps),
        "flops": round(device.flops),
        "ssd_Bps": common["ssd_GBps"]["value"] * 1e9,
        "launch_s": device.launch_s,
    }
    if entry["kind"] == "discrete":
        host_Bps = (host_memory_GBps or host["memory_GBps"]["value"]) * 1e9
        fields |= {
            "host_memory_bytes": int(host["usable_memory_GiB"]["value"] * GIB),
            "host_memory_Bps": host_Bps,
            # A copy over the bus cannot outrun the main memory it reads from. Only the
            # RTX 5090's link, against a slow memory, is faster than that.
            "pcie_Bps": min(entry["pcie_GBps"]["value"] * 1e9, host_Bps),
            "cpu_flops": (cpu_TFLOPs or host["cpu_TFLOPs"]["value"]) * 1e12,
        }
    return DeviceClass(**fields)


REAL_DEVICE_CLASSES = {key: device_class(key) for key in load_sources()["devices"]}
DEVICE_CLASSES.update(REAL_DEVICE_CLASSES)


def main():
    table = load_sources()["devices"]
    print(
        f"{'device':14s} {'usable GiB':>10s} {'mem GB/s':>9s} {'spec':>6s} {'TFLOP/s':>8s} {'us/op':>6s}"
    )
    for key, c in REAL_DEVICE_CLASSES.items():
        spec = table[key].get("spec_memory_GBps", {}).get("value", "")
        print(
            f"{key:14s} {c.usable_memory_bytes / GIB:10.1f} {c.memory_Bps / 1e9:9.1f} "
            f"{spec!s:>6s} {c.flops / 1e12:8.2f} {c.launch_s * 1e6:6.1f}"
        )


if __name__ == "__main__":
    main()
