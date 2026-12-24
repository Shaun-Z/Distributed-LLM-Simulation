"""Runs of the request-level simulation of homes (R7): many seeds side by side.

    uv run python experiments/homes_runs.py pilot              # the cases theorist predicted
    uv run python experiments/homes_runs.py theory             # three more that theorist asked for
    uv run python experiments/homes_runs.py one CASE SEED      # one run of the study, again

Each run is one seed of one setting. Its totals, not its requests, are written to
runs/studies/r7-homes/records-<code>/<name>-seed<k>.json with the setting and the hash of the
simulation and its inputs; a record of the same code and setting is kept, and records of other
code stay where they are. A summary of each setting goes to runs/studies/r7-homes/<part>.json.
"one" takes the setting from experiments/homes_cases.json (written by experiments/homes_full.py)
and says whether the saved record comes out the same; without one of the same code, it compares
with those of earlier code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import homes_sim as S  # noqa: E402
from experiments.run_home import idle_processors, revision  # noqa: E402

STUDY = "r7-homes"
CASES = ROOT / "experiments" / "homes_cases.json"
# What decides the totals of a run. These files must not change while runs are made.
CODE = ("homes_sim.py", "home_times.json", "request_traces.json")
# Power of one computer under load and idle, and the price of household electricity; both assumed
# or read in experiments/hardware_sources.json. Used for figures of saved runs only.
SOURCES = json.loads((ROOT / "experiments" / "hardware_sources.json").read_text())["r5_sources"]
USD_PER_KWH = SOURCES["electricity_usd_per_kWh"]["residential"]["value"]
DEVICES = {"mac_tb5": "mac_m5pro_64", "mac_eth": "mac_m5pro_64", "strix2": "strix_128"}
RESAMPLES = 4000  # of the bootstrap for the interval of a mean


def file_hashes():
    return {
        name: hashlib.sha256((ROOT / "experiments" / name).read_bytes()).hexdigest()
        # the last three decide which cases are run and how figures are worked out of them
        for name in (*CODE, "hardware_sources.json", "homes_runs.py", "homes_full.py")
    }


def code_hash():
    digest = hashlib.sha256()
    for name in CODE:
        digest.update((ROOT / "experiments" / name).read_bytes())
    return digest.hexdigest()


def records_folder(runs_dir, sha):
    return runs_dir / "studies" / STUDY / f"records-{sha[:8]}"


def one(task):
    """The record of one run, from its file if the same code made it."""
    name, seed, setting, home, folder, sha = task
    target = folder / f"{name}-seed{seed}.json"
    wanted = json.loads(json.dumps({"setting": asdict(setting), "home": home, "sha256": sha}))
    if target.exists():
        record = json.loads(target.read_text())
        if {k: record[k] for k in wanted} == wanted:
            return record
    started = time.monotonic()
    totals = S.run_one(setting, seed, home)
    record = wanted | {"name": name, "seed": seed, "totals": totals}
    record["elapsed_s"] = round(time.monotonic() - started, 2)
    target.write_text(json.dumps(record) + "\n")
    return record


def setting_from(saved):
    """A Setting from its saved form, where tuples have become lists."""
    return S.Setting(**{k: tuple(v) if isinstance(v, list) else v for k, v in saved.items()})


def mean_ci(values):
    """Mean over runs and its 95% interval, by resampling the runs (bootstrap, fixed seed), so
    that the interval of a share stays between 0 and 1."""
    n = len(values)
    mean = math.fsum(values) / n
    if min(values) == max(values):
        return mean, mean, mean
    rng = random.Random(0)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(RESAMPLES))
    return mean, means[round(0.025 * RESAMPLES)], means[round(0.975 * RESAMPLES) - 1]


def busiest_hour(setting):
    """The hour of the shared clock with the most requests, or None where all hours are alike."""
    shape = setting["day_shape"]
    if not shape:
        return None
    return max(range(24), key=lambda h: sum(shape[(h + z) % 24] for z in setting["zones"]))


def electricity(record):
    """USD per million answer tokens: what answering adds to idle computers, and the same with
    the idle power of all computers of the homes while they are on."""
    totals, kind = record["totals"], record["home"]["kind"]
    if not totals["answer_tokens"]:
        return None, None
    power = SOURCES["device_power_assumed"][DEVICES[kind]]
    added = (power["busy_W"] - power["idle_W"]) * totals["busy_s"]  # busy_s: of all computers
    idle = power["idle_W"] * S.COMPUTERS[kind] * totals["on_s"]  # on_s: of homes
    per_million = USD_PER_KWH / 3.6e6 / totals["answer_tokens"] * 1e6
    return added * per_million, (added + idle) * per_million


def figures(record):
    """The figures of one run; shares are of all requests, or of the outside users'."""
    totals, out = record["totals"], {}
    for who in ("", "outside_"):
        asked, served = max(totals[f"{who}asked"], 1), max(totals[f"{who}served"], 1)
        for kind in ("good", "fast", "left", "late", "slow", "not_fast"):
            out[f"{who}{kind}"] = totals[f"{who}{kind}"] / asked
        out[f"{who}restarted"] = totals[f"{who}restarted"] / served
        out[f"{who}wait_mean_s"] = totals[f"{who}wait_s"] / served
        out[f"{who}first_token_mean_s"] = totals[f"{who}first_token_sum_s"] / served
    hours = [row for row in totals["by_hour"] if row[0]]
    peak = busiest_hour(record["setting"])
    for i, kind in ((1, "good"), (2, "fast")):
        out[f"busiest_hour_{kind}"] = (
            out[kind]
            if peak is None
            else totals["by_hour"][peak][i] / max(totals["by_hour"][peak][0], 1)
        )
    out |= {
        "worst_hour_good": min(row[1] / row[0] for row in hours),
        "worst_hour_fast": min(row[2] / row[0] for row in hours),
        "wait_p50_s": totals["first_token_p50_s"],
        "wait_p95_s": totals["first_token_p95_s"],
        "answer_p95_s": totals["answer_p95_s"],
        "rate_p50": totals["rate_p50"],
        "rate_p5": totals["rate_p5"],
        "requests_in_an_on_home": totals["load_s"] / max(totals["on_s"], 1e-9),
    }
    out["usd_per_million_added"], out["usd_per_million_with_idle"] = electricity(record)
    return out


def workers_for(jobs):
    """As many processes as asked, but no more than half of the idle processors or, on a busy
    machine, eight."""
    return max(1, min(jobs, 32, max(8, int(idle_processors() // 2))))


def run(part, cases, seeds, runs_dir, jobs=16):
    """``cases``: name -> (setting, home). Returns and writes the summary of each case."""
    sha = code_hash()
    folder = records_folder(runs_dir, sha)
    folder.mkdir(parents=True, exist_ok=True)
    tasks = [
        (name, seed, setting, home, folder, sha)
        for name, (setting, home) in cases.items()
        for seed in seeds
    ]
    with ProcessPoolExecutor(workers_for(jobs)) as pool:
        records = list(pool.map(one, tasks, chunksize=1))
    found = {}
    for record in records:
        found.setdefault(record["name"], []).append(record)
    head, dirty = revision()
    out = {
        "command": f"uv run python experiments/homes_runs.py {part}",
        "source_revision": head,
        "source_dirty": dirty,
        "code_sha256": sha,
        "files_sha256": file_hashes(),
        "seeds": list(seeds),
        "cases": {},
    }
    for name, those in found.items():
        each = [figures(r) for r in those]
        summary = {}
        for key in each[0]:
            values = [x[key] for x in each if x[key] is not None]
            mean, low, high = mean_ci(values) if values else (None, None, None)
            summary[key] = {"mean": mean, "low95": low, "high95": high}
        hourly = {}
        for who in ("", "outside_"):
            sums = [[sum(r["totals"][f"{who}by_hour"][h][i] for r in those) for i in range(6)]
                    for h in range(24)]  # fmt: skip
            for i, kind in enumerate(("good", "fast", "left", "slow", "not_fast"), 1):
                hourly[f"{who}{kind}_by_hour"] = [
                    round(row[i] / row[0], 4) if row[0] else None for row in sums
                ]
        out["cases"][name] = {
            "setting": those[0]["setting"],
            "home": those[0]["home"],
            **summary,
            "runs_below_95_percent_good": sum(x["busiest_hour_good"] < 0.95 for x in each),
            **hourly,
            "requests_per_run": round(statistics.fmean(r["totals"]["asked"] for r in those)),
        }
    (folder.parent / f"{part}.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def pilot():
    """The cases that theorist predicted (docs/theory/many_homes_predictions.txt and
    many_homes_day_predictions.txt)."""
    mac = {"kind": "mac_tb5", "slow": False}
    day = json.loads(S.TRACES.read_text())["share_of_day_by_hour"]
    day = tuple(x / sum(day) for x in day)
    engine = {"lengths": "exponential"}
    cases = {}
    for n in (100, 130, 160):
        # The formulas of 19.6 and 19.8 take the whole answer time as exponential.
        cases[f"A-formula-n{n}"] = (S.Setting(outsiders=n), mac)
    cases["A-n130"] = (S.Setting(**engine), mac)
    for n in (300, 372, 450):  # requests of outside users and homes within 6 h of the day
        cases[f"W-n{n}"] = (
            S.Setting(outsiders=n, outside_per_day=30, window=(0.95, 0.75), days=30),
            mac,
        )
    for n in (100, 130, 260, 300, 500, 520, 600, 700, 800, 1500, 2500):
        # Overload settles at once, and 2,500 users are two million requests a day.
        days = 4 if n < 1000 else 1
        cases[f"B24-n{n}"] = (S.Setting(outsiders=n, cap=24, days=days, **engine), mac)
    for n in (130, 260, 520, 1500, 2500):
        days = 4 if n < 1000 else 1
        cases[f"B96-n{n}"] = (S.Setting(outsiders=n, cap=96, days=days, **engine), mac)
    for n in (100, 180, 200, 220, 300, 500, 600, 700, 800):
        cases[f"C-n{n}"] = (
            S.Setting(outsiders=n, cap=24, day_shape=day, days=4, **engine),
            mac,
        )
    return cases


def saved_records(name, seed, runs_dir):
    """The saved records of a run: that of this code, else those of other code (an option added
    to the simulation, off by default, changes its hash but not what it gives)."""
    here = records_folder(runs_dir, code_hash()) / f"{name}-seed{seed}.json"
    if here.exists():
        return [here]
    return sorted(here.parents[1].glob(f"records-*/{here.name}"))


def again(name, seed, runs_dir):
    """One run of the study anew, and whether each saved record of it says the same."""
    case = json.loads(CASES.read_text())[name]
    totals = S.run_one(setting_from(case["setting"]), seed, case["home"])
    print(json.dumps({k: v for k, v in totals.items() if not k.endswith("by_hour")}))
    found = saved_records(name, seed, runs_dir)
    for saved in found:
        same = json.loads(saved.read_text())["totals"] == json.loads(json.dumps(totals))
        print(f"the saved record {saved} is {'the same' if same else 'DIFFERENT'}")
    if not found:
        print(f"no saved record of {name} with seed {seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("pilot", "theory", "one"))
    parser.add_argument("case", nargs="?")
    parser.add_argument("seed", nargs="?", type=int)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if args.part == "one":
        if args.case is None or args.seed is None:
            parser.error("one needs a case and a seed")
        again(args.case, args.seed, args.runs_dir.resolve())
        return
    cases = pilot()
    if args.part == "theory":
        cases = {name: cases[name] for name in ("C-n180", "C-n200", "C-n220")}
    out = run(args.part, cases, range(1, args.seeds + 1), args.runs_dir.resolve(), args.jobs)
    for name, case in out["cases"].items():
        line = "  ".join(
            f"{k} {case[k]['mean']:.4f}"
            for k in ("good", "busiest_hour_good", "outside_left", "outside_slow")
        )
        print(f"{name:10} {case['requests_per_run']:8}  {line}")


if __name__ == "__main__":
    main()
