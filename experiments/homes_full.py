"""The runs of the study "r7-homes": groups of homes under many loads, habits and settings.

    nice -n 10 uv run python experiments/homes_full.py --jobs 24
    uv run python experiments/homes_study.py          # then the study file

Load is given as requests an hour for each home, on average over the day. A home sends 30 of its
requests a day itself (one person who asks 30 times a day); the rest come from people without
computers, who ask 30 times a day too. For each group of homes and each kind of equipment, loads
are added until the highest load at which 95% of the requests of the busiest hour are answered
well enough, and the lowest at which they are not, are 15% or less apart.

Writes experiments/homes_cases.json (every case, so that one run can be made again),
runs/studies/r7-homes/full.json (which case is which point, and the limits) and one record for
each run below runs/studies/r7-homes/.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import homes_runs as R  # noqa: E402
from experiments import homes_sim as S  # noqa: E402
from experiments.run_home import revision  # noqa: E402

NEEDED = 0.95
CLOSE = 1.15  # the two loads around the limit are this close, or closer
STOP_BELOW_GB = 40
OWN_A_DAY = 30  # requests a day of one person, and so of each household itself
# Seeds that no trial run used: the margin of the rule and the caps were chosen on seeds 1 to 32.
FIRST_SEED = 1001

_traces = json.loads(S.TRACES.read_text())
BURST = tuple(x / sum(_traces["share_of_day_by_hour"]) for x in _traces["share_of_day_by_hour"])
_flat = _traces["flatter_day"]["share_of_day_by_hour"]
FLAT = tuple(x / sum(_flat) for x in _flat)

# key: (kind of home, slower devices, requests a home answers at once, first loads tried)
EQUIPMENT = {
    "mac_tb5": ("mac_tb5", False, 24, (10, 30, 100, 200, 350, 500, 700)),  # see MATCHING too
    "mac_tb5_slow": ("mac_tb5", True, 16, (10, 30, 100, 200, 300, 450)),
    "mac_eth": ("mac_eth", False, 6, (10, 30, 60, 100, 160)),
    "mac_eth_slow": ("mac_eth", True, 4, (10, 30, 50, 80, 120)),
    "strix": ("strix2", False, 3, (2, 5, 10, 20, 40, 80)),
    "strix_slow": ("strix2", True, 2, (2, 5, 10, 20)),
}
HOMES = (3, 10, 30, 100)
# Chart 5: loads next to those where the electricity of ten homes, idle power included, crosses
# an API price. Chosen by hand from the loads of the searches, so that the page need not guess
# over a wide gap.
COST_LOADS = {
    "mac_tb5": (28, 40, 50),
    "mac_tb5_slow": (45, 50, 110),
    "mac_eth": (22, 25, 35),
    "mac_eth_slow": (32,),
}
# Ten homes at the loads of the 180, 200 and 220 outside users of theorist's daily-curve cases.
MATCHING = (270, 300, 330)
RULES = {"rule6": 6.0, "rule19": 19.0}  # tokens/s: a margin above 5 and above 16


def seeds_of(homes):
    return 20 if homes >= 100 else 32


def days_of(homes, load):
    """Simulated days: about two million requests a run, between these bounds."""
    low = 2 if homes >= 30 else 4
    return min(8, max(low, round(2e6 / (homes * 24 * load))))


def group(load, homes=10, equipment="mac_tb5", cap=None, **changes):
    """(setting, home) of a group of homes that pass requests on."""
    kind, slow, usual_cap, _ = EQUIPMENT[equipment]
    a_day = 24 * load
    setting = S.Setting(
        **{
            "homes": homes,
            "cap": cap or usual_cap,
            "lengths": "trace",
            "outsiders": max(0, round(homes * (a_day / OWN_A_DAY - 1))),
            "outside_per_day": OWN_A_DAY,
            "home_per_day": min(OWN_A_DAY, a_day),
            "own_asks_when_off": True,
            "loading": True,
            "day_shape": BURST,
            "days": days_of(homes, load),
        }
        | changes
    )
    return setting, {"kind": kind, "slow": slow}


def alone(load, on, equipment="mac_tb5"):
    """(setting, home) of one home that answers only its own requests."""
    kind, slow, cap, _ = EQUIPMENT[equipment]
    setting = S.Setting(
        homes=1,
        cap=cap,
        lengths="trace",
        on=on,
        outsiders=0,
        home_per_day=24 * load,
        own_asks_when_off=True,
        find="alone",
        loading=True,
        day_shape=BURST,
        days=8,
    )
    return setting, {"kind": kind, "slow": slow}


class Runs:
    """Runs cases, keeps which were run with how many seeds, and gives their figures."""

    def __init__(self, runs_dir, jobs):
        self.sha = R.code_hash()
        self.folder = R.records_folder(runs_dir, self.sha)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.jobs = jobs
        self.cases = {}  # name -> (setting, home)
        self.seeds = {}  # name -> seeds run so far
        self.figures = {}  # name -> {seed: figures}

    def make(self, wanted):
        """``wanted``: name -> ((setting, home), number of seeds)."""
        tasks = []
        for name, ((setting, home), seeds) in wanted.items():
            if name in self.cases and self.cases[name] != (setting, home):
                raise ValueError(f"two settings are called {name}")
            self.cases[name] = (setting, home)
            have = self.seeds.get(name, 0)
            tasks += [
                (name, k, setting, home, self.folder, self.sha)
                for k in range(FIRST_SEED + have, FIRST_SEED + seeds)
            ]
            self.seeds[name] = max(have, seeds)
        if not tasks:
            return
        if shutil.disk_usage(ROOT).free < STOP_BELOW_GB * 1e9:
            raise SystemExit(f"less than {STOP_BELOW_GB} GB of disk are free; stopping")
        # The long runs first.
        tasks.sort(
            key=lambda t: -(t[2].homes * t[2].home_per_day + t[2].outsiders * 30) * t[2].days
        )
        started = time.monotonic()
        with ProcessPoolExecutor(self.jobs) as pool:
            for record in pool.map(R.one, tasks, chunksize=1):
                self.figures.setdefault(record["name"], {})[record["seed"]] = R.figures(record)
        print(
            f"{len(tasks)} runs of {len(wanted)} cases in {time.monotonic() - started:.0f} s",
            flush=True,
        )

    def verdict(self, name, metric):
        _, low, high = R.mean_ci([f[metric] for f in self.figures[name].values()])
        return "yes" if low >= NEEDED else "no" if high < NEEDED else "cannot be told"


def round2(x):
    """Two significant digits."""
    if x < 10:
        return max(1, round(x))
    step = 10 ** (int(math.log10(x)) - 1)
    return int(round(x / step) * step)


def bisect_load(low, high, tested):
    middle = round2(math.sqrt(low * high))
    if middle in tested:
        middle = round((low + high) / 2)
    return None if middle in tested or not low < middle < high else middle


class Search:
    """The loads of one group around the highest one that meets the needed share."""

    def __init__(self, key, make_case, first, homes, metric="busiest_hour_good", name=None):
        self.key, self.make_case, self.homes, self.metric = key, make_case, homes, metric
        self.todo = {load: seeds_of(homes) for load in first}
        self.loads = {}  # load -> case name
        self.name = name or (lambda load: f"{key}-R{load}")
        self.done = False

    def wanted(self):
        out = {}
        for load, seeds in self.todo.items():
            self.loads[load] = self.name(load)
            out[self.loads[load]] = (self.make_case(load), seeds)
        return out

    def limit(self, runs):
        """(highest load that meets, lowest load above it that does not), either may be None."""
        verdicts = {x: runs.verdict(n, self.metric) for x, n in self.loads.items()}
        yes = [x for x, v in verdicts.items() if v == "yes"]
        top = max(yes, default=None)
        above = [x for x, v in verdicts.items() if v == "no" and (top is None or x > top)]
        return top, min(above, default=None)

    def next(self, runs):
        self.todo = {}
        top, bottom = self.limit(runs)
        fewest = seeds_of(self.homes)
        if top is None:
            if min(self.loads) > 2:
                self.todo = {round2(min(self.loads) / 2): fewest}
        elif bottom is None:
            if max(self.loads) < 5000:
                self.todo = {round2(max(self.loads) * 1.4): fewest}
        else:
            between = sorted(x for x in self.loads if top < x < bottom)
            # Where the interval holds 95%, twice the runs.
            self.todo = {x: 2 * fewest for x in between if runs.seeds[self.loads[x]] < 2 * fewest}
            if bottom / top > CLOSE:
                points = [top, *between, bottom]
                low, high = max(
                    zip(points[:-1], points[1:], strict=True), key=lambda p: p[1] / p[0]
                )
                if high / low > 1.07 and (middle := bisect_load(low, high, self.loads)):
                    self.todo[middle] = fewest
        self.done = not self.todo


def search(runs, searches):
    """Runs all searches side by side until none asks for more."""
    while open_ones := [s for s in searches if not s.done]:
        wanted = {}
        for one in open_ones:
            wanted |= one.wanted()
        runs.make(wanted)
        for one in open_ones:
            one.next(runs)


def limits_searches():
    """Chart 1: for each number of homes and kind of equipment."""
    found = {}
    for homes in HOMES:
        found[f"mac_tb5-h{homes}"] = Search(
            f"mac_tb5-h{homes}",
            lambda load, homes=homes: group(load, homes),
            EQUIPMENT["mac_tb5"][3] + (MATCHING if homes == 10 else ()),
            homes,
        )
    for equipment, (*_, first) in EQUIPMENT.items():
        if equipment != "mac_tb5":
            found[f"{equipment}-h10"] = Search(
                f"{equipment}-h10",
                lambda load, equipment=equipment: group(load, 10, equipment),
                first,
                10,
            )
    found["mac_tb5-h10-flat"] = Search(
        "mac_tb5-h10-flat",
        lambda load: group(load, 10, day_shape=FLAT),
        (100, 300, 500, 700, 1000),
        10,
    )
    found["alone-always"] = Search(
        "alone-always", lambda load: alone(load, 1.0), (10, 30, 100, 200, 350, 500, 700), 1
    )
    return found


def scenarios():
    """Chart 3: the same group, with other habits."""
    busiest = sorted(range(24), key=lambda h: -BURST[h])[:6]
    return {
        "base": {},
        "on95": {"on": 0.95},
        "on65": {"on": 0.65},
        "on50": {"on": 0.5},
        "zones3": {"zones": (0, 1, 2, 3)},
        "zones8": {"zones": (0, 8, 16)},
        "cut30": {"together": (max(range(24), key=BURST.__getitem__), 0.3, 1.0)},
        "cut50": {"together": (max(range(24), key=BURST.__getitem__), 0.5, 1.0)},
        "evening35": {"on_shape": tuple(0.35 if h in busiest else 0.95 for h in range(24))},
        "load60": {},
    }


METHODS = {
    "central": {},
    "own_first": {"own_first": True},
    "old_list": {"find": "stale"},
    "ask1_once": {"find": "random", "ask": 1, "tries": 1},
    "ask1_twice": {"find": "random", "ask": 1, "tries": 2},
    "ask1_until": {"find": "random", "ask": 1},
    "ask3_once": {"find": "random", "ask": 3, "tries": 1},
    "ask3_twice": {"find": "random", "ask": 3, "tries": 2},
    "ask3_until": {"find": "random", "ask": 3},
}
CAPS = {"cap1": 1, "cap5": 5, "cap8": 8, "cap16": 16, "cap24": 24, "cap48": 48, "cap96": 96}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=24)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if not 1 <= args.jobs <= 32:
        parser.error("between 1 and 32 processes")
    runs_dir = args.runs_dir.resolve()
    runs = Runs(runs_dir, args.jobs)
    hashes = R.file_hashes()  # of the files as they were loaded

    first = limits_searches()
    search(runs, list(first.values()))
    # A home alone that is on 80% of the time cannot reach 95%: three loads are enough.
    alone80 = {load: f"alone-80-R{load}" for load in (30, 100, 300)}
    runs.make({name: (alone(load, 0.8), 32) for load, name in alone80.items()})
    limit = {key: one.limit(runs)[0] for key, one in first.items()}
    print("highest loads that meet 95%:", limit, flush=True)

    cost, wanted = {}, {}
    for equipment, loads in COST_LOADS.items():
        for load in loads:
            name = f"{equipment}-h10-R{load}"
            cost.setdefault(equipment, {})[load] = name
            wanted[name] = (group(load, equipment=equipment), seeds_of(10))
    runs.make(wanted)

    # Chart 2: limits per home, at loads around the limit of ten homes; and the limit for the
    # speed of a data center with five at once.
    base = limit["mac_tb5-h10"]
    around = [round2(base * share) for share in (0.5, 0.8, 1.0, 1.3)]
    caps, wanted = {}, {}
    for key, cap in CAPS.items():
        for load in around:
            name = f"mac_tb5-h10-R{load}" if cap == 24 else f"{key}-R{load}"
            caps.setdefault(key, {})[load] = name
            wanted[name] = (group(load, cap=cap), 32)
    for key, rate in RULES.items():
        for load in around:
            name = f"{key}-R{load}"
            caps.setdefault(key, {})[load] = name
            wanted[name] = (group(load, rule_rate=rate), 32)
    runs.make(wanted)
    fast = Search(
        "cap5",
        lambda load: group(load, cap=5),
        (10, 30, 60, 100, 160),
        10,
        metric="busiest_hour_fast",
    )
    # Loads that chart 2 has already run keep their runs.
    search(runs, [fast])

    # Charts 3 and 4: at half the limit and at the limit of each group.
    habits, finding, wanted = {}, {}, {}
    for homes in (10, 30, 100):
        top = limit[f"mac_tb5-h{homes}"]
        if top is None:
            print(f"no limit found for {homes} homes: its habits and searches are not run")
            continue
        for share, load in (("half", round2(top / 2)), ("limit", top)):
            plain = f"mac_tb5-h{homes}-R{load}"
            if homes in (10, 30):
                for key, changes in scenarios().items():
                    name = plain if key == "base" else f"{key}-h{homes}-R{load}"
                    setting, home = group(load, homes, **changes)
                    if key == "load60":
                        home = home | {"load_s": 60.0}
                    habits.setdefault(homes, {}).setdefault(share, {})[key] = (load, name)
                    wanted[name] = ((setting, home), seeds_of(homes))
            if homes in (10, 100):
                for key, changes in METHODS.items():
                    name = plain if key == "central" else f"{key}-h{homes}-R{load}"
                    finding.setdefault(homes, {}).setdefault(share, {})[key] = (load, name)
                    wanted[name] = (group(load, homes, **changes), seeds_of(homes))
    runs.make(wanted)

    head, dirty = revision()
    out = {
        "command": "uv run python experiments/homes_full.py",
        "source_revision": head,
        "source_dirty": dirty,
        "code_sha256": runs.sha,
        "files_sha256": hashes,
        "first_seed": FIRST_SEED,
        "limits": {
            key: {
                "loads": one.loads,
                "metric": one.metric,
                "yes": one.limit(runs)[0],
                "no": one.limit(runs)[1],
            }
            for key, one in {**first, "cap5-fast": fast}.items()
        },
        "alone80": alone80,
        "cost": cost,
        "caps": caps,
        "habits": habits,
        "finding": finding,
        "seeds": runs.seeds,
    }
    if R.code_hash() != runs.sha or R.file_hashes() != hashes:
        raise SystemExit("a script or an input of the runs changed while they were made")
    cases = {
        name: {"setting": asdict(setting), "home": home}
        for name, (setting, home) in sorted(runs.cases.items())
    }
    lines = ",\n".join(f"{json.dumps(name)}: {json.dumps(case)}" for name, case in cases.items())
    R.CASES.write_text("{\n" + lines + "\n}\n")
    target = runs_dir / "studies" / R.STUDY / "full.json"
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(target, len(cases), "cases,", sum(runs.seeds.values()), "runs")


if __name__ == "__main__":
    main()
