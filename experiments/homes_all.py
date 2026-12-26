"""R7 with the problems of real homes together: how much use does a group of homes still carry?

    nice -n 10 uv run python experiments/homes_all.py --list          # the cases, nothing is run
    uv run python experiments/homes_all.py --replay PART CASE LOAD SEED  # one run again
    nice -n 10 uv run python experiments/homes_all.py --replay-all   # one of every case and load
    nice -n 10 uv run python experiments/homes_all.py PART ...  # levels single added remedies groups small

Ten homes of four Mac mini M5 Pro. A request of a household goes to its own home if that has
room, else to three of the other homes drawn at random, and to three again 2 s later. A home
takes a further request only while it can then still write 6 tokens/s. Lengths of requests and
the hours of the day are those of the public BurstGPT trace; each household asks 30 times a day
and the rest of the load comes from people without computers. Four levels of problems (LEVELS),
fixed before the runs; theorist gave the numbers, most values being assumptions. Each level runs
with one extra small computer that is always on and passes data on ("extra"), and with some of
the homes as the only ones that can ("homes").

Figures of a case, at each load (requests an hour for each home, mean over the day):
"good": share of the requests of the busiest hour of the day answered with the first token within
30 s and then 5 tokens/s or more; "fast": the same with 16 tokens/s, the speed of a data center;
both of the counts of all runs added. Its upper limit is the highest load with 95% or more (a
lower load below 95% is reported and run four times as often), its lower limit the lowest load
at which electricity, with the idle power of all computers of the homes while they are on and of
the extra computer, costs no more for each token delivered than the cheapest API price for the
same lengths of requests. The lower limit is only looked for up to the load at which 90% are
still good: beyond it, a low price would come from the requests that are left out. Intervals are 95% intervals by resampling the runs (the same runs at
all loads of a case). The same seeds give the same requests and switching to every case.

One record for each run goes to runs/studies/r7-homes/records-<code>/all-*.json; the figures of
each part to experiments/homes_all/<part>.json. These keep the checksum of the code that made
their records. --replay and --replay-all make runs again with the code of today and compare them
with those records; --replay-all writes what it found to experiments/homes_all/replay.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import homes_full as F  # noqa: E402
from experiments import homes_runs as R  # noqa: E402
from experiments import homes_sim as S  # noqa: E402
from experiments.run_home import revision  # noqa: E402

OUT = ROOT / "experiments" / "homes_all"
MOST_LOAD = 50.0  # of the machine: above it, no new runs are started
NEEDED = F.NEEDED
CLOSE = F.CLOSE  # the two loads around a limit are this close, or closer
SEARCH_FLOOR = 0.90  # no lower limit is looked for beyond the load with fewer good answers
MORE_RUNS = 4  # times the runs of a load below an upper limit that is below it itself
PRICE_NOTE = (
    "The API price has no discount for text that the provider has kept from an earlier turn: "
    "its price page for this model shows none (read 2026-12-26)."
)
RESAMPLES = 2000
EXTRA_W = 10.0  # the extra computer, always on; assumed, the upper end of 5 to 10 W
TOKEN_BYTES = 680  # on the line for each token passed on, as measured with prototype/homes
PARTS = ("levels", "single", "added", "remedies", "groups", "small")
DAYS = 8
TRACE = json.loads(S.TRACES.read_text())
SAMPLE = TRACE["sample_of_prompt_and_answer_tokens"]
PEAK_HOUR = max(range(24), key=lambda h: TRACE["share_of_day_by_hour"][h])  # 16:00
# The six busiest hours of the trace are in the daytime, not in the evening.
BUSY_HOURS = sorted(sorted(range(24), key=lambda h: -TRACE["share_of_day_by_hour"][h])[:6])
PRICES = json.loads((ROOT / "experiments" / "hardware_sources.json").read_text())

FAST_MAC = ("mac_tb5", False, 24)  # the last number counts only where the rule is off
SLOW_MAC = ("mac_tb5", True, 16)
STRIX = ("strix2", False, 3)
MIXED = (FAST_MAC,) * 7 + (SLOW_MAC,) * 3


def busy_share(busy, other):
    return tuple(busy if h in BUSY_HOURS else other for h in range(24))


# For each level, the changes of each problem. A problem that a level does not have is left out.
_USUAL = {
    "off": {"on": 0.74, "on_hours": 4.0},
    "owner": {"owner": (0.25, 2.0, 0.8, 0.2)},
    "heat": {"speed": 0.93},
    "slower": {"kinds": MIXED},
    "prompts": {"prompt_x": 2.0},
    "bursts": {"bursts": (0.1, 2.0, 5.0)},
    "late": {"pass_s": 0.36, "notice_s": 6.0},
}
LEVELS = {
    "mild": {
        "off": {"on": 0.89, "on_hours": 4.0},
        "owner": {"owner": (0.1, 2.0, 0.9, 0.0)},
        "late": {"pass_s": 0.36, "notice_s": 6.0},
    },
    "usual": _USUAL,
    "harder": _USUAL
    | {
        "off": {"on": 0.74, "on_shape": busy_share(0.60, 0.74), "on_hours": 4.0},
        "answers": {"answer_x": 1.5},
    },
    "severe": {
        "off": {"on": 0.47, "on_shape": busy_share(0.45, 0.47), "on_hours": 2.0},
        "together": {"together": (PEAK_HOUR, 0.3, 1.0)},
        "owner": {"owner": (0.5, 2.0, 0.5, 1 / 3)},
        "heat": {"speed": 0.83},
        "slower": {"kinds": (FAST_MAC,) * 5 + (SLOW_MAC,) * 3 + (STRIX,) * 2},
        "prompts": {"prompt_x": 4.0},
        "answers": {"answer_x": 2.0},
        "bursts": {"bursts": (0.1, 4.0, 5.0)},
        "late": {"pass_s": 2.0, "notice_s": 30.0, "rtt_s": 0.2},
    },
}
HELPER_HOMES = {"mild": 5, "usual": 3, "harder": 3, "severe": 1}  # of ten
PROBLEM_NAMES = {
    "off": "computers are not always on",
    "together": "homes drop out together in the busiest hour",
    "owner": "owners use their computers",
    "heat": "computers slow down when hot",
    "slower": "some homes have slower computers",
    "prompts": "longer requests",
    "answers": "longer answers",
    "bursts": "requests come in bursts",
    "late": "passing data on takes time and a lost home is noticed late",
    "helpers": "only some homes can pass data on",
}
BASE = {"find": "random", "ask": 3, "tries": 2, "own_first": True, "rule_rate": 6.0, "rtt_s": 0.06}
EXTRA = {"reachable": 0, "relay": True}  # one small computer, always on, passes data on

GRIDS = {
    "mild": (30, 45, 90, 180, 310, 380, 430, 500),
    "usual": (10, 30, 45, 60, 90, 130, 155, 180),
    "harder": (5, 10, 30, 45, 60, 90, 130),
    "severe": (1, 3, 5, 10, 20, 45),
}
ONE_GRID = (30, 90, 130, 200)


def case(changes, homes=10, grid=ONE_GRID, seeds=16, label="", group="", **more):
    """A case: changes to the group of BASE, the loads first run and the number of runs."""
    return {
        "changes": BASE | changes,
        "homes": homes,
        "grid": tuple(grid),
        "seeds": seeds,
        "label": label,
        "group": group,
    } | more


def merged(problems):
    out = {}
    for change in problems.values():
        out |= change
    return out


def level(name, version="extra", without=(), replace=None, homes=10):
    problems = {k: v for k, v in LEVELS[name].items() if k not in without}
    problems |= replace or {}
    if homes != 10 and "slower" in problems:
        # The same mix, fast homes first, so that the helpers stay of the same kind.
        kinds = problems["slower"]["kinds"]
        problems["slower"] = {"kinds": tuple(k for k in kinds for _ in range(homes // 10))}
    helpers = EXTRA
    if version == "homes":
        helpers = {"reachable": HELPER_HOMES[name] * homes // 10}
    return helpers | merged(problems)


def cases(part):
    out = {}
    if part == "levels":
        for name in LEVELS:
            for version in ("extra", "homes"):
                out[f"{name}-{version}"] = case(
                    level(name, version), grid=GRIDS[name], seeds=32, label=name, group=version
                )
    elif part == "single":
        usual = level("usual")
        out["usual"] = case(usual, seeds=32, label="usual")
        for problem in LEVELS["usual"]:
            out[f"without-{problem}"] = case(
                level("usual", without=(problem,)), seeds=32, label=problem
            )
        for problem, change in LEVELS["severe"].items():
            out[f"severe-{problem}"] = case(
                level("usual", replace={problem: change}), seeds=32, label=problem
            )
        for count in (3, 1):
            out[f"severe-helpers{count}"] = case(
                usual | {"reachable": count, "relay": False}, seeds=32, label="helpers"
            )
        # One problem alone, on top of R7 (homes on 80% of the time).
        r7 = EXTRA | {"on": 0.8}
        only = {k: LEVELS["usual"].get(k) or LEVELS["severe"].get(k) for k in PROBLEM_NAMES}
        only["answers"] = LEVELS["harder"]["answers"]
        only["helpers"] = {"reachable": 3, "relay": False}
        only["heat-most"] = LEVELS["severe"]["heat"]
        out["r7"] = case(r7, grid=(155, 310, 380), seeds=32, label="r7")
        for problem, change in only.items():
            out[f"only-{problem}"] = case(r7 | change, grid=(90, 155, 310), label=problem)
        # The problems left out of the levels as too small, switched on together.
        small = {"on": 0.79, "pass_s": 0.36, "notice_s": 6.0, "fail_ask": 0.1}
        out["small-r7"] = case(r7 | small, grid=(155, 310), seeds=32, label="small", load_x=1.01)
        out["small-usual"] = case(
            usual | {"on": 0.73, "fail_ask": 0.1}, grid=(90, 110, 130), label="small", load_x=1.01
        )
        out["usual-fixed-limit"] = case(usual | {"rule_rate": None}, label="fixed")
    elif part == "small":
        # The usual level with the problems left out of the levels as too small, with as many
        # runs as the level itself, so that the two can stand beside each other.
        for version in ("extra", "homes"):
            out[f"usual-small-{version}"] = case(
                level("usual", version) | {"on": 0.73, "fail_ask": 0.1},
                grid=(90, 110, 130),
                seeds=32,
                label="small",
                group=version,
                load_x=1.01,
            )
    elif part == "added":  # not in theorist's first prediction
        half = {"together": (PEAK_HOUR, 0.5, 1.0)}
        out["severe-together50"] = case(
            level("usual", replace={"together": half}), seeds=32, label="together"
        )
        # "without-off" leaves the computers on 80% of the time, as in R7; here always.
        out["usual-always-on"] = case(level("usual") | {"on": 1.0}, seeds=32, label="off")
        # Which single problem, taken away, brings the severe level back to 95%?
        for version in ("extra", "homes"):
            for problem in LEVELS["severe"]:
                out[f"severe-{version}-without-{problem}"] = case(
                    level("severe", version, without=(problem,)),
                    grid=(1, 10),
                    label=problem,
                    group=version,
                )
    elif part == "remedies":
        usual = level("usual")
        more = level("usual", homes=30)
        out["more-homes"] = case(more, homes=30, seeds=32, label="30 homes")
        out["on-89"] = case(usual | {"on": 0.89}, seeds=32, label="computers on 89% of the time")
        out["ask-6"] = case(usual | {"ask": 6}, seeds=32, label="ask six homes, not three")
        out["same-home"] = case(
            usual, seeds=32, label="earlier text not read again", followups=True
        )
    elif part == "groups":
        for name in LEVELS:
            for version in ("extra", "homes"):
                out[f"homes30-{name}-{version}"] = case(
                    level(name, version, homes=30),
                    homes=30,
                    grid=GRIDS[name],
                    label=name,
                    group=version,
                )
        usual = level("usual")
        out["all-slower-mac"] = case(
            usual | {"kinds": (SLOW_MAC,)},
            grid=(10, 30, 60, 90),
            seeds=32,
            label="slower Mac mini",
        )
        out["all-strix"] = case(
            usual | {"kinds": (STRIX,)}, grid=(1, 3, 10, 30), seeds=32, label="Strix Halo"
        )
    else:
        raise ValueError(part)
    return out


@cache
def sample_of(prompt_x, answer_x, followups):
    """The lengths that requests are drawn from: those of the trace, times the factors.

    ``followups``: the next turn of a conversation goes to the same home, which still has the
    earlier text. Five of seven requests (3.5 turns a conversation) then read 0.35 of their
    prompt. Both numbers are assumptions, and that home is taken to have room.
    """
    out = [(max(1, round(p * prompt_x)), max(1, round(a * answer_x))) for p, a in SAMPLE]
    if followups:
        out = [(p if i % 7 < 2 else max(1, round(0.35 * p)), a) for i, (p, a) in enumerate(out)]
    return out


def made(entry, load):
    """(setting, home, factors on the lengths, followups) of a case at one load."""
    changes = dict(entry["changes"])
    factors = (changes.pop("prompt_x", 1.0), changes.pop("answer_x", 1.0))
    setting, home = F.group(
        load * entry.get("load_x", 1.0), homes=entry["homes"], days=DAYS, **changes
    )
    return setting, home, factors, entry.get("followups", False)


def record_path(folder, setting, home, factors, followups, seed):
    text = json.dumps([asdict(setting), home, factors, followups], sort_keys=True)
    return folder / f"all-{hashlib.sha256(text.encode()).hexdigest()[:16]}-seed{seed}.json"


def one(task):
    """One run, from its record if there is one."""
    (setting, home, factors, followups), seed, folder, sha = task
    path = record_path(folder, setting, home, factors, followups, seed)
    if path.exists():
        return json.loads(path.read_text())
    while os.getloadavg()[0] > MOST_LOAD:
        time.sleep(30)
    totals = S.simulate(
        setting, seed, S.Home(home["kind"], home["slow"]), sample_of(*factors, followups)
    )
    record = {
        "setting": asdict(setting),
        "home": home,
        "length_factors": factors,
        "followups": followups,
        "seed": seed,
        "code_sha256": sha,
        "totals": totals,
    }
    record = json.loads(json.dumps(record))
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(record))
    temporary.replace(path)
    return record


def anew(task):
    """One run with the code of today, and the file of the record it has to agree with."""
    case, load, seed, folder = task
    setting, home, factors, followups = made(case, load)
    path = record_path(folder, setting, home, factors, followups, seed)
    while os.getloadavg()[0] > MOST_LOAD:
        time.sleep(30)
    totals = S.simulate(
        setting, seed, S.Home(home["kind"], home["slow"]), sample_of(*factors, followups)
    )
    return path, json.loads(json.dumps(totals))


def same_as_saved(path, totals):
    return path.exists() and json.loads(path.read_text())["totals"] == totals


def recorded_folder(runs_dir, out, part):
    """The records that the figures of a part came from. They keep the checksum of the code
    that made them; a later change that leaves all results as they were does not move them."""
    saved = json.loads((out / f"{part}.json").read_text())
    return R.records_folder(runs_dir, saved["code_sha256"])


def replay(runs_dir, out, part, name, load, seed):
    """Makes one run again and compares it with its record."""
    folder = recorded_folder(runs_dir, out, part)
    path, totals = anew((cases(part)[name], load, seed, folder))
    print(json.dumps({k: v for k, v in totals.items() if not k.endswith("by_hour")}))
    if not path.exists():
        print("no saved record of this run")
        return
    print(
        f"the saved record {path} is {'the same' if same_as_saved(path, totals) else 'DIFFERENT'}"
    )


def replay_all(runs_dir, out, jobs):
    """One run (the first seed) of every case and load of the saved parts, made again."""
    tasks, names, recorded = [], [], set()
    for part in PARTS:
        saved = json.loads((out / f"{part}.json").read_text())
        recorded.add(saved["code_sha256"])
        folder = recorded_folder(runs_dir, out, part)
        known = cases(part)
        for name, figures_of in saved["cases"].items():
            for load in figures_of["loads"]:
                tasks.append((known[name], int(load), F.FIRST_SEED, folder))
                names.append(f"{part} {name} {load}")
    with ProcessPoolExecutor(jobs) as pool:
        different = [
            label
            for label, (path, totals) in zip(names, pool.map(anew, tasks), strict=True)
            if not same_as_saved(path, totals)
        ]
    found = {
        "command": "uv run python experiments/homes_all.py --replay-all",
        "records_code_sha256": sorted(recorded),
        "replayed_code_sha256": R.code_hash(),
        "replayed_homes_sim_sha256": hashlib.sha256(Path(S.__file__).read_bytes()).hexdigest(),
        "seed": F.FIRST_SEED,
        "cases_and_loads": len(tasks),
        "different": different,
    }
    (out / "replay.json").write_text(json.dumps(found, indent=1) + "\n")
    print(f"{len(tasks)} cases and loads made again, {len(different)} different")


def joules(record):
    """(what answering adds, the same with idle power) of one run, in joules."""
    totals = record["totals"]
    kinds = totals.get("by_kind") or {record["home"]["kind"]: totals}
    added = idle = 0.0
    for kind, used in kinds.items():
        power = R.SOURCES["device_power_assumed"][R.DEVICES[kind]]
        added += (power["busy_W"] - power["idle_W"]) * used["busy_s"]
        idle += power["idle_W"] * S.COMPUTERS[kind] * used["on_s"]
    return added, added + idle


def api_prices(factors):
    """USD per million answer tokens, with the prompts that come with them."""
    ratio = TRACE["prompt_tokens"]["mean"] * factors[0]
    ratio /= TRACE["answer_tokens"]["mean"] * factors[1]
    out = {}
    for tier in ("flex", "standard"):
        [entry] = [
            e
            for e in PRICES["r5_sources"]["api_prices"]
            if (e["model"], e["provider"]) == ("qwen3-235b", "DeepInfra")
            and e["tier"].startswith(tier)
        ]
        out[tier] = entry["output_usd_per_M"] + entry["input_usd_per_M"] * ratio
    return out


def per_run(record, copies=1.0):
    """What the figures of one load are added up from. ``copies``: requests run for each one that
    a user asks, where a check runs some twice; only one of the two answers is delivered."""
    totals = record["totals"]
    hours = totals["by_hour"]
    added, with_idle = joules(record)
    homes_only = with_idle
    if record["setting"]["relay"]:
        with_idle += EXTRA_W * record["setting"]["days"] * S.DAY
    passed = totals.get("passed_tokens_by_hour")  # counted only where passing takes time
    return {
        "asked": hours[PEAK_HOUR][0],
        "good": hours[PEAK_HOUR][1],
        "fast": hours[PEAK_HOUR][2],
        "asked_day": totals["asked"],
        "good_day": totals["good"],
        "fast_day": totals["fast"],
        "left_day": totals["left"],
        "added_j": added,
        "with_idle_j": with_idle,
        "homes_idle_j": homes_only,
        "tokens": totals["answer_tokens"] / copies,
        "passed": None if passed is None else passed[PEAK_HOUR],
        "hours": [row[:3] for row in hours],
    }


def pooled(runs, key, of):
    return sum(r[key] for r in runs) / max(sum(r[of] for r in runs), 1)


def usd(runs, key):
    tokens = max(sum(r["tokens"] for r in runs), 1)
    return sum(r[key] for r in runs) / 3.6e6 * R.USD_PER_KWH / tokens * 1e6


def crossing(loads, values, upper):
    """The load of a limit, on straight lines between two loads; ``values`` of 0 or more pass.

    ``upper``: between the highest load that passes and the next one (in the load); else between
    the lowest that passes and the one before (in one over the load). Returns (load, None), or
    (None, "all fail") if no load passes, or (None, "all pass") if there is no load beyond.
    """
    passing = [i for i, value in enumerate(values) if value >= 0]
    if not passing:
        return None, "all fail"
    i = passing[-1] if upper else passing[0]
    j = i + 1 if upper else i - 1
    if not 0 <= j < len(loads):
        return None, "all pass"
    share = values[i] / (values[i] - values[j])
    a, b = (loads[i], loads[j]) if upper else (1 / loads[i], 1 / loads[j])
    x = a + share * (b - a)
    return (x if upper else 1 / x), None


def margins(table, loads, factors, key, picked=None):
    """(loads, how far each is on the passing side of a limit). For a lower limit the loads end
    at the highest one with ``SEARCH_FLOOR`` of good answers."""
    runs = [table[x] if picked is None else [table[x][i] for i in picked] for x in loads]
    if key.startswith("upper"):
        return loads, [pooled(of, key[6:], "asked") - NEEDED for of in runs]
    served = [i for i, of in enumerate(runs) if pooled(of, "good", "asked") >= SEARCH_FLOOR]
    count = served[-1] + 1 if served else 0
    price = api_prices(factors)[key[6:]]
    return loads[:count], [price - usd(of, "with_idle_j") for of in runs[:count]]


KEYS = ("upper_good", "upper_fast", "lower_flex", "lower_standard")


def limits(table, factors):
    loads = sorted(table)
    return {
        key: crossing(*margins(table, loads, factors, key), key.startswith("upper")) for key in KEYS
    }


def wanted_loads(table, factors):
    """Loads to run next so that every limit lies between two loads close to each other."""
    loads = sorted(table)
    wanted = set()

    def between(low, high):
        if high / low > CLOSE and high - low > 1:
            wanted.add(round((low * high) ** 0.5))

    for key in KEYS:
        upper = key.startswith("upper")
        used, values = margins(table, loads, factors, key)
        passing = [i for i, value in enumerate(values) if value >= 0]
        if not passing:
            if upper and loads[0] > 1:
                wanted.add(max(1, loads[0] // 2))
            elif not upper and used:
                if len(used) < len(loads):  # towards the load with too few good answers
                    between(used[-1], loads[len(used)])
                elif loads[-1] < 800:
                    wanted.add(loads[-1] * 2)
            continue
        i = passing[-1] if upper else passing[0]
        if upper and i == len(loads) - 1:
            if loads[-1] < 800:
                wanted.add(loads[-1] * 2)
        elif upper:
            between(loads[i], loads[i + 1])
        elif i:
            between(loads[i - 1], loads[i])
        elif loads[0] > 1:
            wanted.add(max(1, loads[0] // 2))
    return wanted - set(loads)


def dips(table):
    """Loads below an upper limit that are below 95% themselves: key -> loads."""
    loads = sorted(table)
    out = {}
    for key in ("upper_good", "upper_fast"):
        _, values = margins(table, loads, None, key)
        passing = [i for i, value in enumerate(values) if value >= 0]
        if passing:
            found = [x for x, v in zip(loads[: passing[-1]], values, strict=False) if v < 0]
            if found:
                out[key] = found
    return out


def interval(table, factors, key, seeds):
    """95% interval of a limit: the runs are resampled, the same at all loads. A resample with
    no passing load counts as 0 for an upper and as infinity for a lower limit, and the reverse
    where all loads pass; None stands for infinity."""
    rng = random.Random(f"interval:{key}")
    loads = sorted(table)
    upper = key.startswith("upper")
    found = []
    for _ in range(RESAMPLES):
        picked = rng.choices(range(seeds), k=seeds)
        x, end = crossing(*margins(table, loads, factors, key, picked), upper)
        if x is None:
            x = 0.0 if (end == "all fail") == upper else float("inf")
        found.append(x)
    found.sort()
    ends = (found[round(0.025 * RESAMPLES)], found[round(0.975 * RESAMPLES) - 1])
    return [None if v == float("inf") else round(v, 1) for v in ends]


class Runs:
    def __init__(self, runs_dir, jobs):
        self.sha = R.code_hash()
        self.folder = R.records_folder(runs_dir, self.sha)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.pool = ProcessPoolExecutor(jobs)

    def at(self, entry, load, seeds=None):
        setting = made(entry, load)
        tasks = [
            (setting, seed, self.folder, self.sha)
            for seed in range(F.FIRST_SEED, F.FIRST_SEED + (seeds or entry["seeds"]))
        ]
        copies = entry.get("load_x", 1.0)
        return [per_run(record, copies) for record in self.pool.map(one, tasks)]

    def case(self, entry):
        factors = made(entry, entry["grid"][0])[2]
        with ThreadPoolExecutor(len(entry["grid"])) as threads:
            results = threads.map(lambda x: self.at(entry, x), entry["grid"])
            table = dict(zip(entry["grid"], results, strict=True))
        while more := wanted_loads(table, factors):
            for load in sorted(more):
                table[load] = self.at(entry, load)
        return table, factors

    def checked_dips(self, entry, table):
        """For each load below an upper limit that is below 95%: its share with more runs."""
        out = {}
        for key, loads in dips(table).items():
            out[key] = {}
            for load in loads:
                runs = self.at(entry, load, MORE_RUNS * entry["seeds"])
                out[key][str(load)] = {
                    "share": pooled(table[load], key[6:], "asked"),
                    "runs": entry["seeds"],
                    "share_more_runs": pooled(runs, key[6:], "asked"),
                    "more_runs": len(runs),
                    "interval95": share_interval(runs, key[6:]),
                }
        return out


def share_interval(runs, key):
    rng = random.Random(f"share:{key}")
    means = sorted(pooled(rng.choices(runs, k=len(runs)), key, "asked") for _ in range(RESAMPLES))
    return [means[round(0.025 * RESAMPLES)], means[round(0.975 * RESAMPLES) - 1]]


def passing_computers(changes):
    """Computers that pass data on in the busiest hour: those that are on, on average."""
    if changes.get("relay"):
        return 1.0
    on = changes["on_shape"][PEAK_HOUR] if "on_shape" in changes else changes.get("on", 0.8)
    together = changes.get("together")
    if together and together[0] == PEAK_HOUR:
        on *= 1 - together[1]
    return changes["reachable"] * on


def figures(entry, table, factors):
    out = {key: entry[key] for key in ("label", "group", "homes", "seeds")}
    out["changes"] = entry["changes"]
    out["load_x"] = entry.get("load_x", 1.0)
    out["followups"] = entry.get("followups", False)
    if out["followups"]:
        out["price_note"] = PRICE_NOTE
    out["length_factors"] = factors
    out["api_usd_per_million"] = {k: round(v, 3) for k, v in api_prices(factors).items()}
    for key, (x, end) in limits(table, factors).items():
        if end == "all fail" and key.startswith("lower"):
            end = "not cheaper before it fails"
        out[key] = {
            "load": None if x is None else round(x, 1),
            "no_crossing": end,
            "interval95": interval(table, factors, key, entry["seeds"]),
        }
    out["loads"] = {}
    for load in sorted(table):
        runs = table[load]
        shares = [
            sum(r["hours"][h][1] for r in runs) / max(sum(r["hours"][h][0] for r in runs), 1)
            for h in range(24)
        ]
        row = {
            "good": pooled(runs, "good", "asked"),
            "fast": pooled(runs, "fast", "asked"),
            "good_day": pooled(runs, "good_day", "asked_day"),
            "fast_day": pooled(runs, "fast_day", "asked_day"),
            "left_day": pooled(runs, "left_day", "asked_day"),
            "worst_hour": min(shares),
            "worst_hour_at": shares.index(min(shares)),
            "usd_added": usd(runs, "added_j"),
            "usd_with_idle": usd(runs, "with_idle_j"),
            "usd_with_idle_homes_only": usd(runs, "homes_idle_j"),
            "asked_busiest": sum(r["asked"] for r in runs),
            # Tokens a second in the busiest hour through each computer that passes data on;
            # None where they were not counted.
            "passed_tokens_s": None,
            "passed_mbit_s": None,
        }
        if all(r["passed"] is not None for r in runs):
            tokens = sum(r["passed"] for r in runs) / (len(runs) * DAYS * 3600)
            row["passed_tokens_s"] = tokens / passing_computers(entry["changes"])
            row["passed_mbit_s"] = row["passed_tokens_s"] * TOKEN_BYTES * 8 / 1e6
        for key in ("good", "fast"):
            row[f"{key}_interval95"] = share_interval(runs, key)
        out["loads"][str(load)] = row
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="*", help=" ".join(PARTS))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--replay", nargs=4, metavar=("PART", "CASE", "LOAD", "SEED"))
    parser.add_argument("--replay-all", action="store_true", help="writes replay.json")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--seeds", type=int, help="fewer runs, for a trial of the program")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.list:
        for part in PARTS:
            for name, entry in cases(part).items():
                print(part, name, entry["homes"], entry["seeds"], entry["grid"], entry["changes"])
        return
    if args.replay:
        part, name, load, seed = args.replay
        replay(args.runs_dir.resolve(), args.out, part, name, int(load), int(seed))
        return
    if args.replay_all:
        replay_all(args.runs_dir.resolve(), args.out, min(args.jobs, 8))
        return
    if unknown := set(args.parts) - set(PARTS):
        parser.error(f"unknown parts: {sorted(unknown)}")
    head, dirty = revision()
    runs = Runs(args.runs_dir, min(args.jobs, 8))
    args.out.mkdir(parents=True, exist_ok=True)
    for part in args.parts:
        found = {}
        for name, entry in cases(part).items():
            if args.seeds:
                entry["seeds"] = args.seeds
            start = time.time()
            table, factors = runs.case(entry)
            found[name] = figures(entry, table, factors)
            found[name]["below_95_under_an_upper_limit"] = runs.checked_dips(entry, table)
            for key, loads in found[name]["below_95_under_an_upper_limit"].items():
                for load, dip in loads.items():
                    print(f"{name}: DIP {key} at {load}: {dip}", flush=True)
            limit = {
                key: found[name][key]["load"] or found[name][key]["no_crossing"] for key in KEYS
            }
            print(f"{name}: {limit} | {len(table)} loads, {time.time() - start:.0f} s", flush=True)
            (args.out / f"{part}.json").write_text(
                json.dumps(
                    {
                        "command": f"uv run python experiments/homes_all.py {part}",
                        "source_revision": head,
                        "source_dirty": dirty,
                        "code_sha256": runs.sha,
                        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        "first_seed": F.FIRST_SEED,
                        "busiest_hour": PEAK_HOUR,
                        "six_busiest_hours": BUSY_HOURS,
                        "problems": PROBLEM_NAMES,
                        "cases": found,
                    },
                    indent=1,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
