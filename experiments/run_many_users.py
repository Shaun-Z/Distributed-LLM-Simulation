"""Runs R5 and writes experiments/results/r5-many-users/study.json.

    uv run python experiments/run_many_users.py --pilot --jobs 6 \
        --runs-dir runs/r5-pilot/runs --results-dir runs/r5-pilot/results
    uv run python experiments/run_many_users.py --stage generation --jobs 6
    uv run python experiments/run_many_users.py --stage apple --reuse --jobs 6
    uv run python experiments/run_many_users.py --stage rtx --reuse --jobs 6

The settings are the rows of the theorist's locked predictions: runs of generation from
stored contexts (docs/theory/many_users_predictions.txt) and runs with prompts
(many_users_prompt_predictions.txt), each simulated with the devices as calibrated and as slow
as published runs. Runs with prompts chosen after the first results are in
many_users_prompt_added.txt. A trace is large, so a run keeps its figures and the digests of its inputs.
The settings named as best within a speed per user, and some runs with prompts, are also
written out whole; some of those are replayed. ``--reuse`` keeps figures already made by the
same source code. Each stage also holds the ones before it, so the page can be written after
each.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distributed_llm_simulation import Lowerer  # noqa: E402
from distributed_llm_simulation.application import run_experiment  # noqa: E402
from experiments import many_users as U  # noqa: E402
from experiments.run_study import revision, write_index  # noqa: E402

STUDY = "r5-many-users"
THEORY = ROOT / "docs" / "theory"
GENERATION = THEORY / "many_users_predictions.txt"
PROMPTS = THEORY / "many_users_prompt_predictions.txt"
# Runs with prompts chosen after the first results, predicted before they were simulated.
LATER = THEORY / "many_users_prompt_added.txt"
# theorist's figures for the RTX runs that take hours each, and for short runs that check them
CALCULATED = THEORY / "many_users_rtx_calculated.txt"
# RTX runs with prompts are simulated up to this many batches: with more, one takes hours.
FEW_GROUPS = 12
COMMAND = "uv run python experiments/run_many_users.py"
REPLAYED = 3
LONG = 64  # tokens of the runs that check the window of U.TAIL tokens
LIMITS = (5, 1)  # token/s per user whose best settings keep their full files
PILOT_SETS = (("4090", 8), ("strix", 4))
PILOT_DELAYS = (0.2, 30)
PILOT_WHOLE = 3  # runs written whole in a trial run
# Runs of U.TAIL tokens made again with LONG: (machines, computers, delay_ms, groups, batch).
WINDOW = (
    ("4090", 8, 0.2, 14, 10),
    ("4090", 8, 30, 35, 4),
    ("strix", 4, 0.2, 2, 404),
    ("strix", 4, 30, 3, 270),
    ("strix", 4, 100, 3, 230),
    ("m5pro", 4, 100, 4, 58),
    ("5090", 8, 10, 17, 18),  # where 8 tokens are furthest from the locked table
)
WINDOW_FINAL = (("4090", 8, 100, 71, 2),)  # takes a quarter of an hour by itself
# Runs with prompts whose files are written whole: (machines, groups, batch).
FULL_PROMPTS = (("m5pro", 9, 2), ("m5pro", 9, 4))


def table(path):
    """The rows of the first table of a predictions file."""
    lines = path.read_text().split("\n\n")[0].splitlines()
    return list(csv.DictReader(line for line in lines if line and not line.startswith("#")))


def later_rows():
    """The runs chosen after the first results, marked so that the page can say so."""
    return [(setting | {"later": True}, predicted) for setting, predicted in prompt_rows(LATER)]


def chain(computers):
    count, name = computers.split(" x ")
    return {"machines": U.SETS[name][0], "computers": int(count)}


def number(text):
    return None if text == "fails" else float(text)


def generation_rows(path=GENERATION):
    """(setting, predicted figures) of the runs from stored contexts."""
    rows = []
    for row in table(path):
        upload = float(row["upload_mbit"])
        setting = chain(row["computers"]) | {
            "delay_ms": float(row["delay_ms"]),
            "upload_mbit": upload,
            "context": int(row["context"]),
            "groups": int(row["groups"]),
            "batch": int(row["batch"]),
            "tail": U.tail_of(upload),
        }
        requests = setting["groups"] * setting["batch"]
        predicted = {}
        for suffix in ("", "_slow"):
            user = number(row["user" + suffix])
            if user is not None:
                predicted["user_tokens_per_s" + suffix] = user
                # The file's total counts the tokens of a 24-token window; all requests at
                # the speed of one is what the runs measure.
                predicted["tokens_per_s" + suffix] = user * requests
        rows.append((setting, predicted))
    return rows


def prompt_rows(path=PROMPTS):
    """(setting, predicted figures) of the runs with prompts, one per setting and way of
    sharing an upload."""
    found = {}
    for row in table(path):
        setting = chain(row["computers"]) | {
            "delay_ms": float(row["delay_ms"]),
            "upload_mbit": U.usual_upload(float(row["delay_ms"])),
            "context": 1500,
            "prompt": 1000,
            "groups": int(row["groups"]),
            "batch": int(row["batch"]),
            "tail": 500,
            "uploads": row["uploads"],
        }
        entry = found.setdefault(json.dumps(setting, sort_keys=True), (setting, {}))
        slow = float(row["generation_factor"]) != 1.0
        if slow:
            entry[0]["prompt_factor"] = float(row["prompt_factor"])
        suffix = "_slow" if slow else ""
        entry[1].update(
            {
                "run_tokens_per_s" + suffix: float(row["run_total"]),
                "ttft_s" + suffix: float(row["last_first_token_s"]),
                "user_tokens_per_s" + suffix: float(row["user"]),
            }
        )
    return list(found.values())


def calculated_rows(path=CALCULATED):
    """(points, checks) of theorist's calculation, each a list of (setting, figures): points
    are shown on the page as calculated, checks are short runs that are also simulated."""
    if not path.exists():
        return [], []
    found = {}
    for row in table(path):
        delay = float(row["delay_ms"])
        setting = chain(row["computers"]) | {
            "delay_ms": delay,
            "upload_mbit": U.usual_upload(delay),
            "context": int(row["prompt"]) + 500,
            "prompt": int(row["prompt"]),
            "groups": int(row["groups"]),
            "batch": int(row["batch"]),
            "tail": int(row["output"]),
            "uploads": row["uploads"],
        }
        entry = found.setdefault(json.dumps(setting, sort_keys=True), (setting, {}))
        slow = float(row["generation_factor"]) != 1.0
        if slow:
            entry[0]["prompt_factor"] = float(row["prompt_factor"])
        suffix = "_slow" if slow else ""
        figures = {
            "run_tokens_per_s": row["run_total"],
            "ttft_s": row["last_first_token_s"],
            "user_tokens_per_s": row["user"],
        }
        for end, column in (("", "usd"), ("_extra", "usd_extra"), ("_low", "usd_low")):
            figures["usd_per_million_tokens_whole_run" + end] = row[column]
        for end in ("_high", "_always"):
            figures["usd_per_million_tokens_whole_run" + end] = row["usd" + end]
        entry[1].update({key + suffix: float(value) for key, value in figures.items()})
    rows = list(found.values())
    return [r for r in rows if r[0]["tail"] == 500], [r for r in rows if r[0]["tail"] < 500]


def compare_checks(checks, records):
    """Simulation against calculation in the short runs: {run: {figure: difference}}."""
    out = {}
    for setting, figures in checks:
        for variant, suffix in zip(U.variants(setting), ("", "_slow"), strict=True):
            record = records[U.name_of(variant)]
            out[U.name_of(variant)] = {
                key: record[key] / figures[key + suffix] - 1
                for key in (
                    "run_tokens_per_s",
                    "ttft_s",
                    "user_tokens_per_s",
                    "usd_per_million_tokens_whole_run",
                )
            }
    return out


def chosen_prompts(rows, stage):
    """The runs with prompts of a stage: Mac mini and Strix Halo with shared uploads (with
    one transfer at a time their figures differ by at most 1.1%), then the RTX desktops with
    one transfer at a time, those with few batches."""
    apple = [(s, p) for s, p in rows if s["machines"] in ("m5pro", "strix")]
    apple = [(s, p) for s, p in apple if s["uploads"] == "shared"]
    rtx = [(s, p) for s, p in rows if s["machines"] in ("4090", "5090")]
    rtx = [(s, p) for s, p in rtx if s["uploads"] == "in_turn" and s["groups"] <= FEW_GROUPS]
    return {"generation": [], "apple": apple, "rtx": apple + rtx}[stage]


def pilot(rows):
    """Eight RTX 4090 and four Strix Halo at 0.2 and 30 ms, the reference context and upload."""
    return [
        (s, p)
        for s, p in rows
        if (s["machines"], s["computers"]) in PILOT_SETS
        and s["delay_ms"] in PILOT_DELAYS
        and s["context"] == U.CONTEXT
        and s["upload_mbit"] == U.usual_upload(s["delay_ms"])
    ]


def window_settings(rows, pilot_only):
    wanted = WINDOW if pilot_only else WINDOW + WINDOW_FINAL
    keys = ("machines", "computers", "delay_ms", "groups", "batch")
    found = [
        s
        for s, _ in rows
        if s["context"] == U.CONTEXT
        and s["upload_mbit"] == U.usual_upload(s["delay_ms"])
        and tuple(s[k] for k in keys) in wanted
    ]
    if len(found) != len(wanted):
        raise RuntimeError("a setting of the window check is not among the predictions")
    return found


def mix_settings(rows):
    """For each run with prompts, the run of generation alone that the combined cost uses: the
    same batches with the context at its mean, half way through the answer."""
    out = []
    for setting, _ in rows:
        if "prompt" in setting:
            alone = {k: v for k, v in setting.items() if k not in ("prompt", "prompt_factor")}
            alone |= {"context": setting["context"] - setting["tail"] // 2, "tail": U.TAIL}
            out.append((setting, alone))
    return out


def source_hash():
    package = ROOT / "src" / "distributed_llm_simulation"
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(str(path.relative_to(package)).encode())
        digest.update(path.read_bytes())
    for name in ("many_users.py", "moe_studies.py", "scenarios.py", "hardware_sources.json"):
        digest.update((ROOT / "experiments" / name).read_bytes())
    return digest.hexdigest()


def one(task):
    """The record of one run, from its file if the same code made it."""
    setting, folder, code, reuse = task
    target = folder / "records" / f"{U.name_of(setting)}.json"
    if reuse and target.exists():
        record = json.loads(target.read_text())
        if record["source_sha256"] == code:
            return record
    record = U.simulate(setting)
    record |= {"setting": setting, "source_sha256": code, "seed": 0}
    target.write_text(json.dumps(record, indent=1) + "\n")
    return record


def made(pool, settings, folder, code, reuse):
    """{name: record} of these settings, the longest first."""
    order = sorted(settings, key=lambda s: -s["computers"] * s["groups"] ** 2 * s["tail"])
    started, records = time.monotonic(), {}
    futures = {pool.submit(one, (s, folder, code, reuse)): U.name_of(s) for s in order}
    for done, future in enumerate(as_completed(futures), 1):
        records[futures[future]] = future.result()
        if done % 10 == 0 or done == len(futures):
            print(f"{done}/{len(futures)} runs, {time.monotonic() - started:.0f} s", flush=True)
    return records


def write_whole(task):
    """Writes one run with all its files and checks that it ends the same way. With ``reuse``
    the files of an earlier session stay if the same code wrote them."""
    record, folder, reuse = task
    setting = record["setting"]
    name = U.name_of(setting)
    output = folder / "full" / name
    mark = folder / "full" / f"{name}.code"  # written last: which code made the files
    if reuse and mark.exists() and mark.read_text() == record["source_sha256"]:
        return name, f"studies/{STUDY}/full/{name}"
    hardware, workload, plan, _ = U.build(setting)
    result = run_experiment(hardware, workload, plan, U.config(), output, overwrite=True)
    if result.status != record["status"]:
        raise RuntimeError(f"{name}: a second run ends differently")
    mark.write_text(record["source_sha256"])
    print("written whole:", name, flush=True)
    return name, f"studies/{STUDY}/full/{name}"


def shown_first(rows, records):
    """Names of the runs a reader opens first: for each reference set of computers, delay and
    limit per user the highest total, and the runs with prompts that carry the answer. The
    other series are written out by their recorded settings when wanted."""
    best = {}
    for setting, _ in rows:
        reference = (
            setting["computers"] == U.BY_TAG[setting["machines"]][0]
            and setting["context"] == U.CONTEXT
            and setting["upload_mbit"] == U.usual_upload(setting["delay_ms"])
        )
        if "prompt" in setting or not reference:
            continue
        for variant in U.variants(setting):
            record = records[U.name_of(variant)]
            if record["status"] != "SUCCESS":
                continue
            place = variant["machines"], variant["delay_ms"], variant.get("slow")
            for limit in LIMITS:
                if record["user_tokens_per_s"] >= limit:
                    held = best.get((place, limit))
                    if not held or record["tokens_per_s"] > held[0]:
                        best[place, limit] = (record["tokens_per_s"], U.name_of(variant))
    names = {name for _, name in best.values()}
    for setting, _ in rows:
        key = setting["machines"], setting["groups"], setting["batch"]
        if "prompt" in setting and key in FULL_PROMPTS:
            names |= {U.name_of(v) for v in U.variants(setting)}
    return names


def only(name, runs_dir):
    """One run by its name, written whole, with its figures."""
    rows = generation_rows() + prompt_rows() + later_rows()
    settings = [s for s, _ in rows] + [alone for _, alone in mix_settings(rows)]
    settings += [s | {"tail": LONG} for s in window_settings(generation_rows(), False)]
    found = {U.name_of(v): v for s in settings for v in U.variants(s)}
    if name not in found:
        sys.exit(f"no run of this study is called {name}")
    setting = found[name]
    hardware, workload, plan, _ = U.build(setting)
    output = runs_dir / "studies" / STUDY / "full" / name
    result = run_experiment(hardware, workload, plan, U.config(), output, overwrite=True)
    figures = {}
    if result.status == "SUCCESS":
        measure = U.measure_prompt if "prompt" in setting else U.measure
        figures = measure(setting, result, Lowerer(hardware).compile(workload, plan), plan)
    print(json.dumps({"status": result.status, "run": str(output)} | figures, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--pilot", action="store_true", help="two sets at two delays only")
    parser.add_argument("--reuse", action="store_true", help="keep runs made by the same code")
    parser.add_argument(
        "--stage",
        choices=("generation", "apple", "rtx"),
        default="rtx",
        help="how far to go: generation alone, then prompts on Mac and Strix, then on RTX",
    )
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "experiments" / "results")
    parser.add_argument("--only", help="write one run whole, by its name, and stop")
    args = parser.parse_args()
    if args.only:
        return only(args.only, args.runs_dir.resolve())
    every = generation_rows()
    prompts = chosen_prompts(prompt_rows(), "apple" if args.pilot else args.stage)
    if not args.pilot:
        prompts += chosen_prompts(later_rows(), args.stage)
    if args.pilot:  # and the two runs with prompts that the answer rests on most
        first = [
            (s, p) for s, p in prompts if (s["machines"], s["groups"], s["batch"]) in FULL_PROMPTS
        ]
        rows = pilot(every) + first
    else:
        rows = every + prompts
    window = window_settings(every, args.pilot)
    mixes = mix_settings(rows)
    folder = args.runs_dir.resolve() / "studies" / STUDY
    (folder / "records").mkdir(parents=True, exist_ok=True)
    code = source_hash()
    settings = [v for setting, _ in rows for v in U.variants(setting)]
    settings += window + [s | {"tail": LONG} for s in window]
    settings += [v for _, alone in mixes for v in U.variants(alone)]
    calculated, checks = calculated_rows() if args.stage == "rtx" and not args.pilot else ([], [])
    settings += [v for s, _ in checks for v in U.variants(s)]
    settings = list({U.name_of(s): s for s in settings}.values())
    started = time.monotonic()
    with ProcessPoolExecutor(args.jobs) as pool:
        records = made(pool, settings, folder, code, args.reuse)
        checked = []
        for short in window:
            record, long = records[U.name_of(short)], records[U.name_of(short | {"tail": LONG})]
            checked.append(
                {
                    "setting": U.name_of(short),
                    "total": record["tokens_per_s"] / long["tokens_per_s"] - 1,
                    "user": record["user_tokens_per_s"] / long["user_tokens_per_s"] - 1,
                }
            )
        print("window check:", json.dumps(checked), flush=True)
        names = shown_first(rows, records)
        if args.pilot:
            names = sorted(names, key=lambda n: records[n]["simulation_elapsed_s"])[:PILOT_WHOLE]
        whole = dict(
            pool.map(write_whole, [(records[n], folder, args.reuse) for n in sorted(names)])
        )
    print(f"{len(whole)} runs written whole, {time.monotonic() - started:.0f} s", flush=True)
    for name, run_dir in whole.items():
        records[name]["run_dir"] = run_dir
    quickest = sorted(whole, key=lambda n: records[n]["simulation_elapsed_s"])[:REPLAYED]
    for name in quickest:
        subprocess.run(
            ["uv", "run", "heterosim", "replay", str(folder / "full" / name)],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
    print("replayed:", ", ".join(quickest), flush=True)
    from experiments import many_users_study  # noqa: PLC0415

    commit, changed = revision()
    command = COMMAND + (" --pilot" if args.pilot else f" --stage {args.stage}")
    compared = compare_checks(checks, records)
    print("calculation checks:", json.dumps(compared), flush=True)
    study = many_users_study.build(
        rows,
        records,
        calculated=calculated,
        compared=compared,
        window=checked,
        mixes=mixes,
        status="pilot" if args.pilot or changed else "final",
        provenance={
            "command": command,
            "source_revision": commit,
            "source_sha256": code,
            "source_dirty": changed,
            "replayed": quickest,
            "window_check": checked,
        },
    )
    from experiments import generating_limits  # noqa: PLC0415

    # What limits the runs with prompts is judged over their generating stretch.
    measured = generating_limits.records_for([study], args.runs_dir.resolve(), args.jobs)
    generating_limits.apply(study, measured)
    target = args.results_dir.resolve() / STUDY / "study.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(study, indent=1) + "\n")
    write_index(args.results_dir.resolve())
    print(target)


if __name__ == "__main__":
    main()
