"""How many homes reachable from outside does R7 need?

    nice -n 10 uv run python experiments/homes_helpers.py            # experiments/homes_program/helpers.json

R7 assumes that every home reaches every other. Behind home routers this is often not so: two
homes that are not reachable from outside then send everything through a third home that is, a
helper. Here ten homes (four Mac mini M5 Pro over Thunderbolt 5 each) have the habits of
experiments/homes_full.py, and k of them are reachable. See ``reachable`` in
experiments/homes_sim.py for the rules.

Two kinds of people: those without computers (each request is for three homes drawn among all
ten and is asked once more after 2 s) and owners (each request belongs to one of the ten homes,
also while that home is off; the own home is asked first, then three of the other nine; the same
once more after 2 s). A request whose home goes off keeps asking every 2 s, as in R7; with no way
left (no helper on, and for an owner the own home off) it fails. Three groups of runs:

- "mix": the published load of R7, both kinds in one run (each home asks 30 times a day itself,
  everything else comes from people without computers); this is what the question is about.
- "without" and "owners": the same load from one kind of people only.

One record for each run goes to runs/studies/r7-homes/records-<code>/helpers-*.json. Intervals are
95% intervals of the mean of the runs, by resampling the runs (4000 resamples, fixed seed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import homes_full as F  # noqa: E402
from experiments import homes_runs as R  # noqa: E402
from experiments.run_home import revision  # noqa: E402

OUT = ROOT / "experiments" / "homes_program" / "helpers.json"
LOADS = (30, 180, 310)  # requests an hour and home, on average over the day
MOST_LOAD = 50.0  # of the machine: above it, no new runs are started
NIGHT = (23, 1.0, 8.0)  # every helper off from 23:00 for 8 hours, each day

HELPERS = {
    "k1": {"reachable": 1},
    "k2": {"reachable": 2},
    "k3": {"reachable": 3},
    # One more helper, always on, that answers nothing; none of the ten is reachable. What it
    # gives is what ten reachable homes give, as passing through adds no time.
    "extra": {"reachable": 0, "relay": True},
    "one-always": {"reachable": 1, "reachable_on": 1.0},  # one of the ten, always on
    "k3-on62": {"reachable": 3, "on": 0.62},  # all ten homes on 62% of the time
    # The same with everybody reaching everybody: what 62% costs without any limit of reach.
    "extra-on62": {"reachable": 0, "relay": True, "on": 0.62},
    "k3-night23": {"reachable": 3, "together": NIGHT, "together_reachable": True},
}
# Runs of each case. More where the time without a helper is longer, as that is what differs most
# from run to run, and more without computers, where nothing else is left then.
_MANY = {"k1": 640, "k2": 192, "k3": 64, "extra": 32, "one-always": 32, "k3-on62": 192,
         "extra-on62": 64, "k3-night23": 64}  # fmt: skip
RUNS = {
    # More runs where the busiest hour of the published mix comes out close to the needed 95%.
    "mix": _MANY | {"k2": 640, "k3": 256, "extra": 128},
    "without": _MANY,
    "owners": {"k1": 192, "k2": 96, "k3": 64, "extra": 32, "one-always": 32, "k3-on62": 96,
               "extra-on62": 64, "k3-night23": 64},
}  # fmt: skip


def settings(people, load, changes):
    """(setting, home): the published ten homes, with the published load."""
    if people == "mix":
        changes = {"own_first": True} | changes
    elif people == "owners":
        changes = {"outsiders": 0, "home_per_day": 24 * load, "own_first": True} | changes
    else:
        outsiders = round(10 * 24 * load / F.OWN_A_DAY)
        changes = {"outsiders": outsiders, "home_per_day": 0.0} | changes
    return F.group(load, 10, find="random", ask=3, tries=2, **changes)


def shares(totals, peak, who):
    """Shares of one run, of everybody, of people "without" computers, or of "owners"."""

    def count(kind):
        every, outside = totals[kind], totals[f"outside_{kind}"]
        return {"all": every, "without": outside, "owners": every - outside}[who]

    every, outside = totals["by_hour"][peak], totals["outside_by_hour"][peak]
    asked, good = {
        "all": every[:2],
        "without": outside[:2],
        "owners": [every[0] - outside[0], every[1] - outside[1]],
    }[who]
    return {
        "good": count("good") / count("asked"),
        "busiest_hour_good": good / asked,
        "found_nobody": count("left") / count("asked"),
        "slow": count("slow") / count("asked"),
    }


def figures(record, peak):
    """Shares of one run; for the mix, also of each kind of people."""
    totals, setting = record["totals"], record["setting"]
    asked = totals["asked"]
    out = shares(totals, peak, "all") | {
        "relayed": totals["relayed"] / asked,
        "cut_off": totals["cut"] / asked,
        "time_without_a_helper": totals["no_helper_s"] / (setting["days"] * 86400),
    }
    if setting["home_per_day"] and setting["outsiders"]:
        for who in ("without", "owners"):
            out |= {f"{who}_{key}": value for key, value in shares(totals, peak, who).items()}
    if setting["home_per_day"] and setting["reachable"]:
        own = totals["helper_owner_asked"]
        owners = asked - totals["outside_asked"]
        rest = totals["left"] - totals["outside_left"] - totals["helper_owner_left"]
        out["found_nobody_helper_owners"] = totals["helper_owner_left"] / own
        out["found_nobody_other_owners"] = rest / (owners - own)
    return out


def summary(records):
    setting = records[0]["setting"]
    peak = R.busiest_hour(setting)
    each = [figures(r, peak) for r in records]
    out = {
        "setting": setting,
        "home": records[0]["home"],
        "seeds": [records[0]["seed"], records[-1]["seed"]],
        "runs": len(records),
    }
    for key in each[0]:
        mean, low, high = R.mean_ci([x[key] for x in each])
        out[key] = {"mean": mean, "low95": low, "high95": high}
    hours = [[sum(r["totals"]["by_hour"][h][i] for r in records) for i in (0, 1)]
             for h in range(24)]  # fmt: skip
    out["good_by_hour"] = [round(good / asked, 4) for asked, good in hours]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--most-runs", type=int, help="of each case, for a quick trial")
    args = parser.parse_args()
    if not 1 <= args.jobs <= 16:
        parser.error("between 1 and 16 processes")
    sha, hashes = R.code_hash(), R.file_hashes()
    folder = R.records_folder(args.runs_dir.resolve(), sha)
    folder.mkdir(parents=True, exist_ok=True)
    tasks, counts = [], {}
    for people, runs_of in RUNS.items():
        for load in LOADS:
            for key, changes in HELPERS.items():
                name = f"helpers-{people}-{key}-R{load}"
                setting, home = settings(people, load, changes)
                counts[name] = min(runs_of[key], args.most_runs or runs_of[key])
                tasks += [
                    (name, seed, setting, home, folder, sha)
                    for seed in range(F.FIRST_SEED, F.FIRST_SEED + counts[name])
                ]
    # The short runs first, so that a first view of most cases is there early.
    tasks.sort(key=lambda t: t[2].homes * t[2].home_per_day + t[2].outsiders * t[2].outside_per_day)
    found = {name: [] for name in counts}
    started, chunk = time.monotonic(), 4 * args.jobs
    with ProcessPoolExecutor(args.jobs) as pool:
        for first in range(0, len(tasks), chunk):
            while os.getloadavg()[0] > MOST_LOAD:
                print(f"load {os.getloadavg()[0]:.0f}: waiting", flush=True)
                time.sleep(120)
            for record in pool.map(R.one, tasks[first : first + chunk], chunksize=1):
                found[record["name"]].append(record)
            done = min(first + chunk, len(tasks))
            if (done // chunk) % 10 == 0 or done == len(tasks):
                print(f"{done}/{len(tasks)} runs, {time.monotonic() - started:.0f} s", flush=True)
    if R.code_hash() != sha or R.file_hashes() != hashes:
        raise SystemExit("a script or an input of the runs changed while they were made")
    head, dirty = revision()
    out = {
        "command": "uv run python experiments/homes_helpers.py",
        "source_revision": head,
        "source_dirty": dirty,
        "code_sha256": sha,
        "files_sha256": hashes
        | {Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "homes": 10,
        "home": "four Mac mini M5 Pro over Thunderbolt 5 (times from engine runs, synthetic)",
        "interval": "95%, resampling the runs, 4000 resamples",
        "good": "first token within 30 s and then at least 5 tokens/s",
        "busiest_hour": R.busiest_hour(found[next(iter(found))][0]["setting"]),
        "cases": {name: summary(found[name]) for name in counts},
    }
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    for name, case in out["cases"].items():
        parts = []
        for key in ("good", "busiest_hour_good", "found_nobody", "relayed"):
            x = case[key]
            half = (x["high95"] - x["low95"]) / 2
            parts.append(f"{key} {100 * x['mean']:5.1f} ±{100 * half:3.1f}")
        no_helper = 100 * case["time_without_a_helper"]["mean"]
        print(f"{name:30} {case['runs']:4}  no helper {no_helper:5.2f}%  " + "  ".join(parts))


if __name__ == "__main__":
    main()
