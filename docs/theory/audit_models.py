"""Check of the model parameters against the published files, not with our own formulas
(predictions.md, section 18). Billed bytes, KV, hidden states and arithmetic of one token are
worked out from each config.json and from the tensor lists in the GGUF headers, and compared
with what the simulator's workload builder produces.

    uv run python docs/theory/audit_models.py DIRECTORY    # downloads about 170 MB of headers

The downloaded files are only parsed. Nothing here imports predictions.py or moe.py.
"""

from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

HUB = "https://huggingface.co"
# our name -> (repository of config.json, repository of the file, pattern of its path)
MODELS = {
    "gpt-oss-120b": ("openai/gpt-oss-120b", "ggml-org/gpt-oss-120b-GGUF", "^gpt-oss-120b-MXFP4"),
    "gpt-oss-20b": ("openai/gpt-oss-20b", "ggml-org/gpt-oss-20b-GGUF", "^gpt-oss-20b-MXFP4"),
    "qwen3-235b": ("Qwen/Qwen3-235B-A22B", "unsloth/Qwen3-235B-A22B-GGUF", "^Q4_K_M/"),
    "deepseek-r1": ("deepseek-ai/DeepSeek-R1", "unsloth/DeepSeek-R1-GGUF", "-Q4_K_M/"),
    "70b": (
        "unsloth/Meta-Llama-3.1-70B",
        "bartowski/Meta-Llama-3.1-70B-Instruct-GGUF",
        "Q4_K_M.gguf",
    ),
    "8b": (
        "unsloth/Meta-Llama-3.1-8B",
        "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        "Q4_K_M.gguf",
    ),
}
SAME_FILE = {"70b": ("70b", "70b-q4km")}
# GGUF type -> (elements, bytes) of a block
BLOCKS = {0: (1, 4), 1: (1, 2), 2: (32, 18), 8: (32, 34), 12: (256, 144), 13: (256, 176)}
BLOCKS |= {14: (256, 210), 30: (1, 2), 39: (32, 17)}
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?"}
SCALARS |= {10: "Q", 11: "q", 12: "d"}
PROMPT = 256


def get(url, path, last=None):
    if not path.exists():
        part = ["-r", f"0-{last}"] if last else []
        subprocess.run(["curl", "-fsSL", "-m", "300", *part, "-o", str(path), url], check=True)
    return path.read_bytes()


class Reader:
    def __init__(self, data):
        self.data, self.at = data, 0

    def read(self, kind):
        value = struct.unpack_from("<" + kind, self.data, self.at)[0]
        self.at += struct.calcsize("<" + kind)
        return value

    def text(self):
        n = self.read("Q")
        self.at += n
        return self.data[self.at - n : self.at].decode("utf8", "replace")

    def skip(self, kind):
        if kind == 8:
            self.text()
        elif kind == 9:
            inner, n = self.read("I"), self.read("Q")
            if inner in SCALARS:
                self.at += n * struct.calcsize("<" + SCALARS[inner])
            else:
                for _ in range(n):
                    self.skip(inner)
        else:
            self.read(SCALARS[kind])


def tensors(data):
    """[(name, elements, bytes)] of the tensors that a GGUF header lists."""
    r = Reader(data)
    assert data[:4] == b"GGUF"
    r.at = 8
    count, keys = r.read("Q"), r.read("Q")
    for _ in range(keys):
        r.text()
        r.skip(r.read("I"))
    out = []
    for _ in range(count):
        name, elements = r.text(), 1
        for _ in range(r.read("I")):
            elements *= r.read("Q")
        block, size = BLOCKS[r.read("I")]
        r.read("Q")
        out.append((name, elements, elements // block * size))
    return out


def published(name, directory):
    """One token of a request alone, from the published files only."""
    config, repo, pattern = MODELS[name]
    c = json.loads(get(f"{HUB}/{config}/raw/main/config.json", directory / f"{name}.json"))
    listing = f"{HUB}/api/models/{repo}/tree/main?recursive=true"
    files = json.loads(get(listing, directory / f"{name}.files.json"))
    wanted = [x for x in files if x["path"].endswith(".gguf") and re.search(pattern, x["path"])]
    listed = []
    for i, x in enumerate(sorted(wanted, key=lambda x: x["path"])):
        last = min(x["size"], (24 if i == 0 else 2) * 2**20) - 1  # the first holds the vocabulary
        url = f"{HUB}/{repo}/resolve/main/{x['path']}"
        listed += tensors(get(url, directory / f"{name}.{i}.bin", last))
    layers, hidden, heads = c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"]
    pool = c.get("num_local_experts") or c.get("num_experts") or c.get("n_routed_experts")
    share = c["num_experts_per_tok"] / pool if pool else 0
    experts = [(e, b) for n, e, b in listed if "_exps" in n]
    others = [(e, b) for n, e, b in listed if "_exps" not in n and n != "token_embd.weight"]
    if "kv_lora_rank" in c:  # compressed attention: what llama.cpp keeps per token and layer
        cache = c["kv_lora_rank"] + c["qk_rope_head_dim"]
        widths = heads * (c["qk_nope_head_dim"] + c["qk_rope_head_dim"] + c["v_head_dim"])
    else:
        width = c.get("head_dim") or hidden // heads
        cache, widths = 2 * c["num_key_value_heads"] * width, 2 * heads * width
    return {
        "file": sum(b for *_, b in listed),
        "read": sum(b for _, b in others) + share * sum(b for _, b in experts),
        "matrix_flop": 2 * (sum(e for e, _ in others) + share * sum(e for e, _ in experts)),
        "context_flop": 2 * widths * layers,  # for every earlier token
        "kv": 2 * cache * layers,  # 16 bits
        "hidden_state": 2 * hidden,
    }


def simulated(name):
    """The same from the simulator's workload, split over two machines."""
    from distributed_llm_simulation.workloads import TransformerConfig, TransformerWorkloadBuilder
    from experiments import moe_studies

    config = TransformerConfig(
        **moe_studies.MODELS[name], fuse_stages=True, prompt_length=PROMPT, decode_steps=1
    )
    workload, _ = TransformerWorkloadBuilder(config).build(
        stages=(("a",), ("b",)), pools=(("memory a",), ("memory b",))
    )
    step = [x for x in workload.operators if "/step1/" in x.id]
    made = [t for t in workload.tensors if "/step1/" in t.id]
    return {
        "file": sum(t.storage_bytes for t in workload.tensors if t.id.startswith("weights")),
        "read": sum(n for x in step for _, n in x.read_bytes),
        "flop": sum(x.flops for x in step),
        "kv": sum(t.storage_bytes for t in made if "kv_append" in t.id),
        "hidden_state": sum(t.storage_bytes for t in made if t.id.endswith("stage0/output")),
    }


def main():
    directory = Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        want = published(model, directory)
        context = PROMPT + 1
        want["read"] += context * want["kv"]
        want["flop"] = want["matrix_flop"] + context * want["context_flop"]
        for name in SAME_FILE.get(model, (model,)):
            print(f"{name}: ours, published, difference")
            for key, got in simulated(name).items():
                print(f"  {key:12} {got:16,.0f} {want[key]:16,.0f} {got / want[key] - 1:+.1%}")


if __name__ == "__main__":
    main()
