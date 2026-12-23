"""What limits the runs with prompts, judged while all requests are generating.

    uv run python experiments/generating_limits.py --jobs 6
    uv run python experiments/generating_limits.py --jobs 6 --measure-only --only NAME...

A run with prompts first reads them and then generates. The charts give the speed of a user
while generating, so the limit is judged over the same stretch: from the last first token to
the first answer that is complete, with the rule and the 90% of many_users.limited_by. The
records of R5 hold shares of the whole run only, so every run with prompts on the pages of R5
is simulated again; its speeds, waits, costs, shares and input digests must equal the
published ones, or nothing is written. Records go to runs/studies/r5-many-users/generating.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distributed_llm_simulation import Lowerer, Simulator  # noqa: E402
from experiments import many_users as U  # noqa: E402
from experiments.many_users_study import LIMITERS, STRETCH  # noqa: E402

STUDIES = ("r5-many-users", "r5-wide-states")
COMMAND = "uv run python experiments/generating_limits.py"
SHARES = ("generating_computer_share", "generating_upload_share")
# The limit the pages name "Waiting" has the identifier "delay": it is what
# many_users.limited_by returns, what every run record of R5 holds and what each point
# refers to. Changing many_users.py would make all those records stale. The name on the
# pages is not "Delay" because the rule tests no cause: it says that nothing is full.

# Reading prompts is said to take a large part of a run from this share on.
LARGE = 0.25
SENTENCE = (
    f"What limits a setting is judged {STRETCH}, after the last first token and before the "
    "first answer ends."
)
# The words of an earlier version, which a page judged then still holds.
EARLIER = (
    f"What limits a setting is judged {STRETCH}, the stretch whose speed the horizontal axis gives."
)


def folder(runs_dir):
    return runs_dir / "studies" / "r5-many-users" / "generating"


def code_hash():
    from experiments.run_many_users import source_hash  # noqa: PLC0415

    # Of this file only the measurement: the texts for the pages do not change a record.
    return hashlib.sha256((source_hash() + inspect.getsource(measure)).encode()).hexdigest()


def measure(setting):
    """The figures of one run with prompts and the busy shares of its generating stretch."""
    started = time.monotonic()
    hardware, workload, plan, _ = U.build(setting)
    execution = Lowerer(hardware).compile(workload, plan)
    result = Simulator(hardware, config=U.config()).run(execution)
    record = {
        "status": result.status,
        "digests": {
            "hardware": hardware.digest(),
            "workload": workload.digest(),
            "placement": plan.digest(),
        },
    }
    if result.status != "SUCCESS":
        return record
    record["measured"] = U.measure_prompt(setting, result, execution, plan)
    times = [
        sorted(v for k, v in r["markers"].items() if k.startswith("token_") and v)
        for r in result.requests
    ]
    begin, end = max(t[0] for t in times), min(t[-1] for t in times)
    record["before_all_generate_s"] = begin
    record["run_s"] = max(t[-1] for t in times)
    record["generating_s"] = max(0.0, end - begin)
    if end > begin:
        computing, sending = U.busy_shares(
            result, execution, plan, setting["computers"], begin, end
        )
        record |= dict(zip(SHARES, (max(computing), max(sending)), strict=True))
    record["simulation_elapsed_s"] = time.monotonic() - started
    return record


def one(task):
    setting, runs_dir, code = task
    target = folder(runs_dir) / f"{U.name_of(setting)}.json"
    if target.exists():
        record = json.loads(target.read_text())
        if record["source_sha256"] == code:
            return record
    record = measure(setting) | {"setting": setting, "source_sha256": code, "seed": 0}
    target.write_text(json.dumps(record, indent=1) + "\n")
    return record


def prompt_runs(study):
    """(point, list name, suffix of its figures, run) of every simulated run with prompts."""
    for point in study["points"]:
        for listed, suffix in (("runs", ""), ("slow_runs", "_slow")):
            for run in point.get(listed) or []:
                if run.get("setting", {}).get("prompt") and run["status"] == "SUCCESS":
                    yield point, listed, suffix, run


def records_for(studies, runs_dir, jobs, only=()):
    """{name: record} of the runs with prompts of these pages, the longest first."""
    settings = {}
    for study in studies:
        for _, _, _, run in prompt_runs(study):
            settings[U.name_of(run["setting"])] = run["setting"]
    if only:
        settings = {name: settings[name] for name in only}
    folder(runs_dir).mkdir(parents=True, exist_ok=True)
    code = code_hash()
    order = sorted(settings.values(), key=lambda s: -s["computers"] * s["groups"] ** 2 * s["tail"])
    records, started = {}, time.monotonic()
    with ProcessPoolExecutor(jobs) as pool:
        futures = {pool.submit(one, (s, runs_dir, code)): U.name_of(s) for s in order}
        for done, future in enumerate(as_completed(futures), 1):
            name, record = futures[future], future.result()
            records[name] = record
            shares = " ".join(f"{record[k]:.3f}" for k in SHARES if k in record)
            print(
                f"{done}/{len(futures)} {name}: {limit_of(record)} {shares} "
                f"({time.monotonic() - started:.0f} s)",
                flush=True,
            )
    return records


def limit_of(record):
    """many_users.limited_by on the shares of the generating stretch; None without one."""
    if SHARES[0] not in record:
        return None
    shares = {
        "busiest_computer_share": record[SHARES[0]],
        "busiest_upload_share": record[SHARES[1]],
    }
    return U.limited_by(record["setting"], shares)


def differences(study, records):
    """Every published figure that the second simulation does not give again."""
    out = []
    for _, _, suffix, run in prompt_runs(study):
        name = U.name_of(run["setting"])
        record = records[name]
        if record["status"] != run["status"] or record["digests"] != run["digests"]:
            out.append(f"{name}: status or inputs differ")
            continue
        compared = 0
        for key, value in record["measured"].items():
            published = run.get(key + suffix, run.get(key))
            if published is None:
                continue
            compared += 1
            if not math.isclose(value, published, rel_tol=1e-9, abs_tol=1e-12):
                out.append(f"{name}: {key} {published} on the page, {value} now")
        if compared < 4:
            out.append(f"{name}: only {compared} figures could be compared")
    return out


def reading_of_prompts(study, chart, records):
    """The sentences a chart with runs with prompts gets about its limits, or None."""
    shares = {"": [], "_slow": []}
    for point, _, suffix, run in prompt_runs(study):
        x = chart["slow"]["x"] if suffix else chart["x"]
        y = chart["slow"]["metric"] if suffix else chart["metric"]
        if (
            point["series"] in chart["series"]
            and all(point["x"].get(k) == v for k, v in chart.get("where", {}).items())
            and x in point["metrics"]
            and y in point["metrics"]
        ):
            record = records[U.name_of(run["setting"])]
            shares[suffix].append(record["before_all_generate_s"] / record["run_s"])
    if not shares[""]:
        return None
    text = SENTENCE
    most, slow = max(shares[""]), max(shares["_slow"] or shares[""])
    if max(most, slow) >= LARGE:
        text += (
            " Runs with prompts begin with reading them: the last request gets its first token "
            f"only after up to {most:.0%} of the run, and up to {slow:.0%} with slower devices. "
            "Users wait during this time, but the limit named here does not speak of it."
        )
    return text


def apply(study, records):
    """Puts the limits of the generating stretch into a page; returns what changed."""
    wrong = differences(study, records)
    if wrong:
        raise RuntimeError("the second simulation differs from the page:\n" + "\n".join(wrong))
    changed = []
    for point, listed, suffix, run in prompt_runs(study):
        record = records[U.name_of(run["setting"])]
        for key in SHARES:
            if key in record:
                run[key] = record[key]
        key = "limited_by" + suffix
        new, old = limit_of(record), point.get(key)
        if old is not None and new != old:
            changed.append((study["id"], point["series"], run["setting"], listed, old, new))
        point[key] = new
    names = {key: (label, definition) for key, label, definition in LIMITERS}
    for limiter in study["limiters"]:
        limiter["label"], limiter["definition"] = names[limiter["key"]]
    for chart in study["charts"]:
        if chart["kind"] != "tradeoff":
            continue
        text = reading_of_prompts(study, chart, records)
        if text:
            base = chart["reading"].replace(EARLIER, SENTENCE).split(" " + SENTENCE)[0]
            chart["reading"] = f"{base} {text}"
    study["provenance"]["limits_of_runs_with_prompts"] = COMMAND
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "experiments" / "results")
    parser.add_argument("--only", nargs="*", default=(), help="names of runs to measure")
    parser.add_argument("--measure-only", action="store_true", help="leave the pages as they are")
    args = parser.parse_args()
    paths = [args.results_dir.resolve() / name / "study.json" for name in STUDIES]
    studies = [json.loads(path.read_text()) for path in paths]
    records = records_for(studies, args.runs_dir.resolve(), args.jobs, args.only)
    if args.measure_only:
        return
    changes = [apply(study, records) for study in studies]  # nothing is written if one fails
    for path, study, changed in zip(paths, studies, changes, strict=True):
        path.write_text(json.dumps(study, indent=1) + "\n")
        print(f"{path}: {len(changed)} limit names changed")
        for _, series, setting, listed, old, new in changed:
            print(f"  {series} {U.name_of(setting)} {listed}: {old} -> {new}")


if __name__ == "__main__":
    main()
