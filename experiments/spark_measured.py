"""Published vLLM measurements of Qwen3-235B split over two NVIDIA DGX Spark, as far as the
workbench compares with them: experiments/spark_measured.json.

    uv run python experiments/spark_measured.py               # downloads, then writes
    uv run python experiments/spark_measured.py --from DIR    # from files downloaded before

The files are those of one commit of the authors' repository, checked by their SHA-256, and
only rows are copied from them. Nothing here is simulated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
OUTPUT = HERE / "spark_measured.json"
COMMIT = "808c89c06cc6801da704f3057f3eb6662282826e"
REPOSITORY = "https://github.com/kevinhbhimani/dgx-spark-llm-serving-benchmark"
RAW = (
    "https://raw.githubusercontent.com/kevinhbhimani/dgx-spark-llm-serving-benchmark/"
    f"{COMMIT}/results/RDMA-Betelgeuse-Suite-benchmark-2026-10-30-001/results/"
)
# Name here: (name in the repository, SHA-256).
FILES = {
    "index.csv": (
        "index.csv",
        "d55b62e14121944d49160de2f2e7965c860076b025e54cab133ce3f8655896ff",
    ),
    "interconnect.csv": (
        "interconnect_extra_8abf1d6bb5e429ddd7b97108560c530ef89c08279dd3867692761f7beb41d0cb"
        "_20261030-210717.csv",
        "fb78c7bc9d702f88a5170f92e00630411e587213622aced921ce470a96e70ffd",
    ),
}
MODEL = "qwen3-235b-a22b-nvfp4"
# The same for every row of the model; written once.
COMMON = (
    "model",
    "model_revision",
    "vllm_version",
    "vllm_image",
    "kv_cache_dtype",
    "max_model_len",
    "gpu_memory_utilization",
)
WHOLE = ("concurrency", "repeat_id", "requests_completed", "requests_failed")
NUMBERS = (
    "measure_s",
    "avg_input_tokens",
    "avg_requested_output_tokens",
    "total_output_tokens",
    "tok_thru_tps",
    "ttft_p50",
    "ttft_p99",
    "itl_p50",
    "mean_itl_p50",
    "e2e_p50",
    "requests_running_mean",
    "worker_weight_gb",
    "worker_kv_cache_gb",
    "mean_power_w_head",
    "mean_power_w_worker",
)
# The two ways of the paper, by the name its index gives them.
WAYS = {"tp2": "every layer on both", "pp2": "some layers on each"}


def download(folder):
    for name, (there, _) in FILES.items():
        request = urllib.request.Request(RAW + there, headers={"User-Agent": "research-client"})
        with urllib.request.urlopen(request, timeout=120) as response:
            (folder / name).write_bytes(response.read())


def rows_of(folder, name):
    path = folder / name
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != FILES[name][1]:
        raise ValueError(f"{path} is not the file of commit {COMMIT}: SHA-256 {found}")
    csv.field_size_limit(10**8)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def build(folder):
    found = [r for r in rows_of(folder, "index.csv") if r["model_label"] == MODEL]
    found.sort(key=lambda r: (r["config_label"], int(r["concurrency"]), int(r["repeat_id"])))
    common = {key: found[0][key] for key in COMMON}
    for row in found:
        differ = [key for key in COMMON if row[key] != common[key]]
        if differ:
            raise ValueError(f"rows of {MODEL} differ in {differ}")
    measured = [
        {
            "way": row["config_label"],
            **{key: int(row[key]) for key in WHOLE},
            **{key: float(row[key]) for key in NUMBERS},
            "run_tag": row["run_tag"],
            "summary_sha256": row["summary_sha256"],
        }
        for row in found
    ]
    network = [
        {
            "collective": row["collective"],
            "bytes": int(row["bytes"]),
            "avg_s": float(row["avg_s"]),
            "min_s": float(row["min_s"]),
        }
        for row in rows_of(folder, "interconnect.csv")
    ]
    return {
        "schema_version": 1,
        "command": "uv run python experiments/spark_measured.py",
        "source": {
            "paper": "https://arxiv.org/abs/2611.20289",
            "title": "Benchmarking LLM Inference on Desktop-Scale NVIDIA Grace Blackwell Clusters",
            "repository": REPOSITORY,
            "commit": COMMIT,
            "licence": "MIT, Copyright (c) 2026 Kevin Bhimani",
            "files": {
                name: {"url": RAW + there, "sha256": sha} for name, (there, sha) in FILES.items()
            },
        },
        "setup": {
            "computers": "2 x ASUS Ascent GX10 (NVIDIA DGX Spark design, GB10, 128 GB each)",
            "network": "200 Gbit/s Ethernet with direct memory access (RoCE v2), no switch",
            "requests": "A fixed number at once; a new one starts when one finishes. Prompt and "
            "answer lengths in tokens (128, 128), (1024, 256), (4096, 256) and (8192, 512) "
            "with weights 1, 1, 1 and 0.5. Prompts are read in pieces of 2048 tokens.",
            "repeats": "Three launches of the server, each with a window of at least 600 s.",
            "ways": WAYS,
            **common,
        },
        "rows": measured,
        "network": network,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="folder", type=Path, help="folder with the files")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.folder:
        data = build(args.folder)
    else:
        with tempfile.TemporaryDirectory() as made:
            download(Path(made))
            data = build(Path(made))
    args.output.write_text(json.dumps(data, indent=1) + "\n")
    print(f"{args.output}: {len(data['rows'])} rows, {len(data['network'])} network timings")


if __name__ == "__main__":
    main()
