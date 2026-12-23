"""Run the full set of R6, computers in one home.

    uv run python experiments/run_home.py --stage 1
    uv run python experiments/run_home.py --stage 2
    uv run python experiments/run_home.py --only <name>    # one run again, written whole

Records go to runs/studies/r6-home/records/<name>.json; a record made by the same code is
kept. The settings follow the rows of theorist's tables
(docs/theory/home_links_*_predictions.txt; corrected rows replace the locked ones) and these
rules:

- One request: every row. Network cards only for four Strix Halo (one request).
- Many requests, chain: for each group and load the 30 ms reference, the home link with the
  lowest and the one with the highest predicted total, and a third one in between where
  those two differ by more than 2% in any predicted figure. A link chosen for one of the two
  programs of a Mac is simulated for both.
- Many requests, tensor split: 10 Gbit/s, Thunderbolt 5 as a network and every link with
  direct memory access; on the Macs also 1 Gbit/s at 36 requests.
- Every split of eight computers is a calculation only: the simulator refuses it.
- A chain with 36 requests inside a home also runs in fewer, larger groups (GROUPED), as a
  chain of 9 groups is a good choice only when the computers are far apart. The eight-computer
  chains and the largest loads keep their groups.

Stage 1 is one request everywhere, the Mac minis with many requests, both ends of
Thunderbolt 5 with direct memory access, and the checks of the composed runs. Stage 2 is the
other groups with many requests, the random delays of Wi-Fi and the "what if" rows at the
low and high delay.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import home_runs as H  # noqa: E402

STUDY = "r6-home"
TABLES = (
    "home_links_full_predictions.txt",
    "home_links_extra_predictions.txt",  # rows that were missing
    "home_links_corrected_predictions.txt",  # rows that were wrong
)
GROUPS_TABLE = "home_links_groups_predictions.txt"
GROUPED = {"m5pro": (4, 9), "strix2": (2, 18), "strix4": (4, 9)}  # groups x batch
KEYS = {label: key for key, (_, _, label) in H.GROUPS.items()}
WAYS = {  # way of theorist's tables -> (program, split)
    "chain llama.cpp": ("llama.cpp", "layers"),
    "chain llama.cpp; experts in main memory": ("llama.cpp", "layers"),
    "chain": ("mlx", "layers"),
    "tensor split": ("mlx", "tensor"),
    "what if tensor split": ("what_if", "tensor"),
}
FIGURES = ("token_s", "first_token_s", "run_total")
# The home links from the slowest to the fastest by build; it decides between equal totals.
BUILD = (
    "wifi6", "wifi7", "eth1", "eth2_5", "eth10", "usb4_tcp", "tb5_tcp", "usb4_rdma",
    "tb5_rdma", "card_rdma",
)  # fmt: skip
MIDDLE = ("eth1", "eth2_5")  # the link added between the slowest and the fastest
SEEDS = range(1, 11)  # of the random delays of Wi-Fi
WIFI = ("wifi6", "wifi7")
FREE_GB = 40  # stop below this much free disk
MAC_MOST = 275  # the highest load of four Mac mini with every layer divided
# Rows of the full table that theorist's added file withdraws: those loads do not fit.
WITHDRAWN = {("4090x8", "tensor", 143), ("5090x8", "tensor", 312)}


def table(name, columns):
    """The rows of one of theorist's tables, with group, program, split and load."""
    lines = (ROOT / "docs" / "theory" / name).read_text().splitlines()
    lines = [x for x in lines if x and not x.startswith(("#", "computers,"))]
    for row in csv.DictReader(lines, columns):
        program, split = WAYS[row["way"]]
        groups, _, batch = row["load"].partition(" x ")
        if not batch.isdigit():
            continue  # a load that does not fit
        if (KEYS[row["computers"]], split, int(batch)) in WITHDRAWN:
            continue
        yield {
            "group": KEYS[row["computers"]],
            "link": row["link"],
            "program": program,
            "split": split,
            "groups": int(groups),
            "batch": int(batch),
            **{k: float(row[k]) if row[k] else None for k in columns[4:]},
        }


def shape(row):
    return (row["group"], row["link"], row["program"], row["split"], row["groups"], row["batch"])


def locked_rows():
    """The rows of theorist's tables; a later table replaces a row of an earlier one."""
    columns = ("computers", "link", "way", "load", *FIGURES, "slow_t", "slow_f", "slow_r")
    return list({shape(row): row for name in TABLES for row in table(name, columns)}.values())


def grouped_rows():
    """theorist's rows for 36 requests in the larger groups of GROUPED."""
    columns = (
        "computers",
        "link",
        "way",
        "load",
        *FIGURES,
        "usd",
        "slow_t",
        "slow_f",
        "slow_r",
        "slow_usd",
    )
    return [
        row
        for row in table(GROUPS_TABLE, columns)
        if row["split"] == "layers" and GROUPED[row["group"]] == (row["groups"], row["batch"])
    ]


def regrouped(row):
    """The same chain in the larger groups, where this study runs both."""
    chain = row["split"] == "layers" and row["groups"] * row["batch"] == 36
    if not chain or row["group"] not in GROUPED or row["link"] == "internet":
        return None
    groups, batch = GROUPED[row["group"]]
    return row | {"groups": groups, "batch": batch}


def calculated_only(row):
    """Rows that no run stands behind: eight computers cannot divide every layer here, and
    network cards were kept to one request of four Strix Halo."""
    one = row["groups"] * row["batch"] == 1
    if row["split"] == "tensor" and H.GROUPS[row["group"]][1] == 8:
        return True
    return row["link"] == "card_rdma" and not (row["group"] == "strix4" and one)


def simulated_rows(rows):
    """The rows that are also simulated, by the rules in the module's text."""
    out, chains, wanted = [], {}, {}
    for row in rows:
        if calculated_only(row):
            continue
        requests = row["groups"] * row["batch"]
        if requests == 1:
            out.append(row)
        elif row["split"] == "layers":
            key = (row["group"], row["program"], row["groups"], row["batch"])
            chains.setdefault(key, []).append(row)
        elif row["link"] in ("eth10", "tb5_tcp", "usb4_tcp", *H.DIRECT) or (
            row["group"] == "m5pro" and row["link"] == "eth1" and requests == 36
        ):
            out.append(row)
    for (group, _, *load), found in chains.items():
        home = sorted(
            (r for r in found if r["link"] != "internet"),
            key=lambda r: (r["run_total"], BUILD.index(r["link"])),
        )
        # Totals within 0.1% of the end count as equal.
        low, high = home[0]["run_total"] * 1.001, home[-1]["run_total"] * 0.999
        slowest = min(
            (r for r in home if r["run_total"] <= low), key=lambda r: BUILD.index(r["link"])
        )
        fastest = max(
            (r for r in home if r["run_total"] >= high), key=lambda r: BUILD.index(r["link"])
        )
        chosen = [r for r in found if r["link"] == "internet"] + [slowest]
        if fastest is not slowest:
            chosen.append(fastest)
        if any(abs(slowest[k] / fastest[k] - 1) > 0.02 for k in FIGURES):
            between = [r for r in home if r["link"] in MIDDLE and r not in (slowest, fastest)]
            chosen += between[:1]
        wanted.setdefault((group, *load), set()).update(r["link"] for r in chosen)
    # Both programs of a computer are simulated on the same links.
    for (group, _, *load), found in chains.items():
        out += [r for r in found if r["link"] in wanted[group, *load]]
    return out


def runs_of(row, **extra):
    """The settings that give the figures of one row."""
    requests = row["groups"] * row["batch"]
    base = (row["group"], row["link"], row["program"], row["split"])
    load = {"groups": row["groups"], "batch": row["batch"]} | extra
    if requests == 1:
        return [H.setting(*base, "one", **load)]
    if row["split"] == "layers":
        return [H.setting(*base, "whole", **load)]
    return [H.setting(*base, kind, **load) for kind in ("prompt", "mid")]


def stage_of(row):
    return 1 if row["group"] == "m5pro" or row["groups"] * row["batch"] == 1 else 2


def settings(stage):
    """Every setting of a stage."""
    rows = simulated_rows(locked_rows())
    out = []
    for row in rows:
        if stage_of(row) == stage:
            for each in filter(None, (row, regrouped(row))):
                out += runs_of(each) + runs_of(each, slow=True)
    if stage == 1:
        for row in rows:
            if (row["group"], row["split"], row["link"]) == ("m5pro", "tensor", "tb5_rdma"):
                for case in ("best", "worst"):
                    out += runs_of(row, case=case) + runs_of(row, case=case, slow=True)
        # The composed figures against whole runs of the same length.
        for link in ("tb5_rdma", "eth10"):
            base = ("m5pro", link, "mlx", "tensor")
            out += [
                H.setting(*base, kind, batch=36, answer=H.CHECK_ANSWER)
                for kind in ("whole", "prompt", "mid")
            ]
        # The model and all contexts at the end of the answers, ring and direct.
        for batch in (36, 275):
            for link in ("tb5_rdma", "eth10"):
                out.append(H.setting("m5pro", link, "mlx", "tensor", "fit", batch=batch))
    else:
        # The highest load of the Macs as one whole run: a check of the composed values at that
        # batch. With 500 answer tokens it would take many hours, as each step of a long batched
        # run costs more than the one before.
        out.append(
            H.setting(
                "m5pro",
                "tb5_rdma",
                "mlx",
                "tensor",
                "whole",
                batch=MAC_MOST,
                answer=H.CHECK_ANSWER,
            )
        )
        # Its time per token half way through 64 answer tokens; the prompt run is the one of
        # the full length, under the same name.
        out.append(
            H.setting(
                "m5pro",
                "tb5_rdma",
                "mlx",
                "tensor",
                "mid",
                batch=MAC_MOST,
                answer=H.CHECK_ANSWER,
            )
        )
        for row in rows:
            one = row["groups"] * row["batch"] == 1
            if row["program"] == "what_if":
                for case in ("best", "worst"):
                    out += runs_of(row, case=case)
            if one and row["link"] in WIFI:
                out += [x for seed in SEEDS for x in runs_of(row, seed=seed)]
        for row in rows:
            key = (row["group"], row["link"])
            if row["split"] == "tensor" and stage_of(row) == 2 and key[1] == "eth10":
                out.append(H.setting(*key, row["program"], "tensor", "fit", batch=row["batch"]))
        for row in rows:
            if row["split"] == "tensor" and stage_of(row) == 2 and row["link"] == "usb4_rdma":
                out.append(
                    H.setting(
                        row["group"],
                        "usb4_rdma",
                        "what_if",
                        "tensor",
                        "fit",
                        batch=row["batch"],
                    )
                )
    return list({H.name_of(s): s for s in out}.values())


def kept_whole(s):
    """Runs written with all their files for the pages: one request as billed, chains and the
    tensor split over direct memory access (a ring writes hundreds of MB)."""
    plain = s["kind"] == "one" and not s["slow"] and s["case"] == "main" and s["seed"] is None
    return plain and (s["split"] == "layers" or s["link"] in H.DIRECT)


def source_hash():
    """Of everything that decides what a run does."""
    package = ROOT / "src" / "distributed_llm_simulation"
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(str(path.relative_to(package)).encode())
        digest.update(path.read_bytes())
    names = (
        "home_runs.py",
        "many_users.py",
        "moe_studies.py",
        "real_studies.py",
        "run_study.py",
        "scenarios.py",
        "workloads.py",
        "link_sources.json",
        "hardware_sources.json",
    )
    for name in names:
        digest.update((ROOT / "experiments" / name).read_bytes())
    return digest.hexdigest()


def revision():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

    changed = git("status", "--porcelain", "--", "experiments/*.py", "experiments/*.json", "src")
    return git("rev-parse", "HEAD"), bool(changed)


def command(name):
    return f"uv run python experiments/run_home.py --only {name}"


def one(task):
    """The record of one run, from its file if the same code made it."""
    s, runs_dir, provenance = task
    name = H.name_of(s)
    study = runs_dir / "studies" / STUDY
    target = study / "records" / f"{name}.json"
    if target.exists():
        record = json.loads(target.read_text())
        if record["source_sha256"] == provenance["source_sha256"]:
            return record
    free = shutil.disk_usage(runs_dir).free / 1e9
    if free < FREE_GB:
        raise RuntimeError(f"only {free:.0f} GB free: stopping")
    whole = kept_whole(s)
    record = H.simulate(s, study / "full" / name if whole else None)
    record |= provenance | {
        "seed": s["seed"] or 0,
        "run_dir": f"studies/{STUDY}/full/{name}" if whole else None,
        "command": command(name),
    }
    target.write_text(json.dumps(record, indent=1) + "\n")
    return record


def idle_processors():
    """Processors that stood idle over two seconds."""

    def read():
        values = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
        return values[3] + values[4], sum(values)

    idle, total = read()
    time.sleep(2)
    idle2, total2 = read()
    return os.cpu_count() * (idle2 - idle) / max(total2 - total, 1)


def cost(s):
    """Rough relative run time, to start the long runs first."""
    steps = s["tail"] * s["groups"]
    ring = s["split"] == "tensor" and s["link"] not in H.DIRECT
    return steps * H.GROUPS[s["group"]][1] * (40 if ring else 6 if s["split"] == "tensor" else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=(1, 2))
    parser.add_argument("--only", help="one run by its name, written whole")
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    runs_dir = args.runs_dir.resolve()
    head, dirty = revision()
    provenance = {"source_revision": head, "source_dirty": dirty, "source_sha256": source_hash()}
    if args.only:
        found = {H.name_of(s): s for stage in (1, 2) for s in settings(stage)}
        if args.only not in found:
            sys.exit(f"no run of this study is called {args.only}")
        record = H.simulate(found[args.only], runs_dir / "studies" / STUDY / "full" / args.only)
        print(json.dumps(record, indent=1))
        return
    if not args.stage:
        parser.error("--stage or --only")
    todo = sorted(settings(args.stage), key=lambda s: -cost(s))
    (runs_dir / "studies" / STUDY / "records").mkdir(parents=True, exist_ok=True)
    # Leave the machine to others: at most half of the processors that stand idle.
    jobs = max(2, min(args.jobs, int(idle_processors() // 2)))
    print(f"stage {args.stage}: {len(todo)} runs, {jobs} side by side, {provenance}", flush=True)
    started, failed = time.monotonic(), []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(one, (s, runs_dir, provenance)): H.name_of(s) for s in todo}
        for done, future in enumerate(as_completed(futures), 1):
            name = futures[future]
            try:
                record = future.result()
            except Exception as error:  # reported at the end; the other runs go on
                failed.append((name, repr(error)))
                print(f"[{done}/{len(todo)}] ERROR {name}: {error!r}", flush=True)
                continue
            print(
                f"[{done}/{len(todo)} {time.monotonic() - started:.0f}s] {record['status']} "
                f"{name} {record['simulation_elapsed_s']:.0f}s",
                flush=True,
            )
    if failed:
        sys.exit(f"{len(failed)} runs raised an error: {[n for n, _ in failed]}")


if __name__ == "__main__":
    main()
