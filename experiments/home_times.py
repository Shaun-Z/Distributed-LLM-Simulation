"""The times that the request-level simulation of homes (R7) is fed with, from engine runs.

    uv run python experiments/home_times.py            # writes experiments/home_times.json

For each kind of home: the time of one token step by the number of requests in progress (a
short run at the context half way through an answer), and the time to read one prompt by its
length. Every value is one run of the simulator, set up exactly as in the study r6-home
(experiments/home_runs.py); nothing is random.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import home_runs as H  # noqa: E402
from experiments.run_home import idle_processors, revision, source_hash  # noqa: E402

TARGET = ROOT / "experiments" / "home_times.json"
# kind of home: (computers, link between them, program, split)
HOMES = {
    "mac_tb5": ("m5pro", "tb5_rdma", "mlx", "tensor"),
    "mac_eth": ("m5pro", "eth1", "mlx", "layers"),
    "strix2": ("strix2", "usb4_tcp", "llama.cpp", "layers"),
}
BATCHES = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128)
CONTEXT = 1250  # half way through an answer of 500 tokens after a prompt of 1000
CONTEXTS = (500, 3000)  # to see how much the context matters, at CHECK_BATCH
CHECK_BATCH = 16
PROMPTS = (125, 500, 1000, 2000, 4000, 8000)
PROMPT_BATCH = 4  # to see whether prompts read together take as long as one after another


def jobs():
    for home, base in HOMES.items():
        for slow in (False, True):
            for batch in BATCHES:
                yield home, slow, "step", batch, CONTEXT, base
            for context in CONTEXTS:
                yield home, slow, "step", CHECK_BATCH, context, base
            for length in PROMPTS:
                yield home, slow, "prompt", 1, length, base
            yield home, slow, "prompt", PROMPT_BATCH, H.PROMPT, base


def one(job):
    home, slow, what, batch, tokens, base = job
    if what == "step":
        kind, prompt = "mid", tokens - (H.MID_STEPS + 1) // 2
    else:
        kind, prompt = "prompt", tokens
    setting = H.setting(*base, kind, batch=batch, slow=slow, prompt=prompt)
    record = H.simulate(setting)
    if record["status"] != "SUCCESS":
        raise ValueError(f"{H.name_of(setting)}: {record['status']}")
    return {
        "home": home,
        "slow": slow,
        "what": what,
        "batch": batch,
        "tokens": tokens,  # context of a step, or length of each prompt
        "seconds": record["tpot_s" if what == "step" else "ttft_s"],
        # Computing seconds of all computers of the home together, for electricity.
        "busy_s": sum(record["busy_s_per_step" if what == "step" else "busy_s"]),
        "peak_memory_share": record["peak_memory_share"],
        "setting": setting,
        "digests": record["digests"],
    }


def main():
    head, dirty = revision()
    todo = list(jobs())
    workers = max(2, min(16, int(idle_processors() // 2)))
    print(f"{len(todo)} runs, {workers} side by side", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(one, todo))
    TARGET.write_text(
        json.dumps(
            {
                "command": "uv run python experiments/home_times.py",
                "source_revision": head,
                "source_dirty": dirty,
                "source_sha256": source_hash(),
                "homes": {
                    home: dict(zip(("computers", "link", "program", "split"), base, strict=True))
                    for home, base in HOMES.items()
                },
                "rows": rows,
            },
            indent=1,
        )
        + "\n"
    )
    print(TARGET)


if __name__ == "__main__":
    main()
