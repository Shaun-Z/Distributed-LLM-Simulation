"""What homes_sim.py expects of the program that passes requests between homes (R7), for one fixed
list of requests that both read.

    uv run python experiments/homes_predict.py lists      # experiments/homes_program/run-*.json
    uv run python experiments/homes_predict.py predict    # .../predictions-2.json
    uv run python experiments/homes_predict.py remedy     # .../predictions-4.json: D, changed
    uv run python experiments/homes_predict.py first      # are the saved ones still the same?

The list takes the place of the random stream of arrivals of homes_sim.py. Only the choice of
the homes that are asked stays random; the range of a figure is over seeds of that choice. All
times are in the time of the simulation: a program that runs faster must divide every time,
delays between homes included, by the same factor.

"predict" follows the messages of the program (homes_sim.Setting.one_way_s and .frozen).
predictions.json is the first prediction, made before that: a home had a request at once, a
home that went off was noticed at once, and the three homes came back after a day. "first"
computes it again and compares.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import homes_sim as S  # noqa: E402

FOLDER = ROOT / "experiments" / "homes_program"
HOMES, ASK, TRIES, RETRY_S, RTT_S = 10, 3, 2, 2.0, 0.06
KIND = "mac_tb5"
COUNT_FROM, END = 120.0, 600.0  # s: requests that arrive between these are counted
SEEDS = 200
# name: (requests an hour for each home, most requests at once in a home, homes that go off, when)
RUNS = {
    "A": (1000, 8, [], None),
    "B": (500, 8, [], None),
    "C": (800, 8, [2, 5, 8], 300.0),
    "S": (1270, 24, [], None),  # stress: can a program carry this many answers at once?
    "D": (800, 8, [2, 5, 8], 300.0),  # as C, but the homes say nothing, as after a power cut
}
# How long a home that said nothing is not asked again, in the runs of the changed program.
LEAVE_OUT_S = 30.0
RULE = [
    "A home is left out after it did not reply to the question for room within 1 s, or after it "
    "was silent for 6 s while a request was with it. One that says it has no room, or whose "
    "connection fails at once, is not left out.",
    "Left out: not drawn among the homes asked for 30 s from the last moment it was given up, "
    "or until it replies again. A round already under way still waits for it.",
    "One list for the entry program, shared by all its requests.",
    "With fewer than three others to draw, the three are filled up with homes that are left "
    "out, drawn at random.",
]
LIST_OF = {"D": "C"}  # the same requests
FROZEN = {"D": (1.0, 6.0)}  # longest wait for "have you room"; silence until a home is given up
# The longest a request is kept, in the time of the simulation, as in prototype/homes/measure.py.
# The prediction file gives the longest time any request took.
LIMIT_S = 1800.0
# Also predicted: every step of every answer this much longer, as a program with slow timers.
SLOWER_STEPS = (1.02, 1.05)
LIST_SEED = 7
DIFFERENCES = [
    "The stand-in model server finishes a step before it reads a new prompt; here the reading "
    "starts at once. Up to one step (about 0.1 s) for a request.",
    "A frozen home is given up 6 s after it froze; the program counts from its last sign of "
    "life, which may be up to 2 s earlier.",
    "The time the programs and this computer need is nought here.",
]


def make_run(name):
    """The file of a run: Poisson arrivals of users without computers, lengths from the trace."""
    load, cap, off, off_at = RUNS[name]
    rng = random.Random(f"{LIST_SEED}:{LIST_OF.get(name, name)}")
    sample = json.loads(S.TRACES.read_text())["sample_of_prompt_and_answer_tokens"]
    requests, now = [], 0.0
    while True:
        now += rng.expovariate(HOMES * load / 3600)
        if now >= END:
            break
        prompt, answer = sample[rng.randrange(len(sample))]
        requests.append(
            {
                "id": len(requests),
                "t": round(now, 3),
                "home": None,  # a user without computers: it enters through no home
                "prompt": prompt,
                "answer": answer,
            }
        )
    return {
        "setting": {
            "run": name,
            "homes": HOMES,
            "computers_of_a_home": KIND,
            "at_most_at_once": cap,
            "homes_asked": ASK,
            "tries": TRIES,
            "retry_s": RETRY_S,
            "give_up_s": 22.0,
            "one_way_delay_s": RTT_S / 2,
            "requests_an_hour_for_each_home": load,
            "counted_from_s": COUNT_FROM,
            "arrivals_end_s": END,
        }
        | ({"off_means": "freeze"} if name in FROZEN else {}),
        "requests": requests,
        "off": [{"t": off_at, "home": home} for home in off],
    }


def run_path(name):
    return FOLDER / f"run-{name}.json"


def written(run):
    """A run file with one request on a line."""
    lines = ",\n".join(json.dumps(r) for r in run["requests"])
    head = json.dumps(run["setting"])
    return f'{{"setting": {head},\n"off": {json.dumps(run["off"])},\n"requests": [\n{lines}\n]}}\n'


def read_run(name):
    return json.loads(run_path(name).read_text())


class _Arrivals:
    """Stands in for the random stream of one source of requests: gives those of the list."""

    def __init__(self, requests, drawn_ids):
        self.requests, self.next, self.drawn, self.now = requests, 0, 0, 0.0
        self.drawn_ids = drawn_ids  # in the order of the requests made

    def expovariate(self, _rate):
        if self.next == len(self.requests):
            return math.inf
        then = self.requests[self.next]["t"]
        gap, self.now = then - self.now, then
        self.next += 1
        return gap

    def random(self):
        return 0.0  # every arrival is taken by the thinning

    def randrange(self, _n):
        self.drawn += 1
        self.drawn_ids.append(self.requests[self.drawn - 1]["id"])
        return self.drawn_ids[-1]


class _Fixed:
    """Stands in for the stream that picks the homes that go off together."""

    def __init__(self, homes):
        self.homes = homes

    def sample(self, _population, k):
        assert k == len(self.homes)
        return list(self.homes)


@contextlib.contextmanager
def _fed(seed, requests, off):
    """homes_sim with the list as its arrivals; yields the requests that it makes and, in the
    same order, their numbers in the list."""
    made, numbers = [], []

    class Kept(S.Request):
        __slots__ = ()

        def __init__(self, *args):
            super().__init__(*args)
            made.append(self)

    def stream(key):
        if key == f"{seed}:outside:0":
            return _Arrivals(requests, numbers)
        if key.startswith(f"{seed}:together:"):
            return _Fixed(off)
        return random.Random(key)

    real = S.random, S.Request
    S.random, S.Request = types.SimpleNamespace(Random=stream), Kept
    try:
        yield made, numbers
    finally:
        S.random, S.Request = real


def simulate(name, seed, requests=None, slower_steps=1.0, first=False, leave_out=None):
    """One record for each request of run ``name``, with the choice of homes of ``seed``.
    ``first``: as in the first prediction, without the messages of the program.
    ``leave_out``: seconds for which a home that said nothing is not asked."""
    load, cap, off, off_at = RUNS[name]
    requests = read_run(name)["requests"] if requests is None else requests
    day = S.DAY
    setting = S.Setting(
        homes=HOMES,
        cap=cap,
        lengths="trace",
        on=1.0,
        outsiders=1,  # one source for all requests; its rate is not used
        outside_per_day=1.0,
        home_per_day=0.0,
        find="random",
        ask=ASK,
        retry_s=RETRY_S,
        tries=TRIES,
        rtt_s=RTT_S,
        one_way_s=0.0 if first else RTT_S / 2,
        frozen=None if first else FROZEN.get(name),
        leave_out_s=leave_out,
        loading=True,
        # They stay off: for longer than anything is looked at.
        together=(off_at / 3600, len(off) / HOMES, 24.0 if first else 1e6) if off else None,
        warmup_days=COUNT_FROM / day,
        days=(END - COUNT_FROM) / day,
    )
    home = S.Home(KIND)
    home.step_s = [slower_steps * x for x in home.step_s]
    sample = [(r["prompt"], r["answer"]) for r in requests]
    with _fed(seed, requests, off) as (made, numbers):
        S.simulate(setting, seed, home, sample)
    assert sorted(numbers) == list(range(len(requests))) and len(made) == len(numbers)
    records = []
    for number, x in zip(numbers, made, strict=True):
        source = requests[number]
        assert abs(source["t"] - x.arrival) < 1e-6
        done = x.state == "done"
        away = setting.one_way_s or setting.rtt_s  # every home is away from a user without one
        # The program gives a request up after a time limit.
        done = done and (first or x.finish + away - x.arrival <= LIMIT_S)
        # Sending the request to the home that has room is not waiting for a home.
        sending = setting.one_way_s * (x.restarts + 1)
        records.append(
            {
                "id": source["id"],
                "t": source["t"],
                "answer": x.answer,
                "left": not done,
                "taken_by": x.home if done else None,
                "first_token_s": x.first + away if done else None,
                "last_token_s": x.finish + away if done else None,
                "waited_s": x.queued - sending if done else None,
                # rounds of asking: each one without a home, and each one that got one
                "asks": x.asks + (x.restarts + 1 if done else 0),
                "asks_in_vain": x.asks,
                "restarts": x.restarts,
            }
        )
    return sorted(records, key=lambda r: r["id"])


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else None


def figures(records, begin=COUNT_FROM, end=END):
    """The figures of one run from one record for each request, of those arriving in
    [begin, end). The same function reads the records of the program."""
    counted = [r for r in records if begin <= r["t"] < end]
    done = [r for r in counted if not r["left"]]
    first = [r["first_token_s"] - r["t"] for r in done]
    rate = [
        (r["answer"] - 1) / (r["last_token_s"] - r["first_token_s"])
        if r["answer"] > 1
        else math.inf
        for r in done
    ]
    good = sum(f <= S.FIRST_S and v >= S.RATE for f, v in zip(first, rate, strict=True))
    fast = sum(f <= S.FIRST_S and v >= S.FAST for f, v in zip(first, rate, strict=True))
    finite = [v for v in rate if math.isfinite(v)]
    n = len(counted)
    return {
        "requests": n,
        "good_share": good / n,
        "fast_share": fast / n,
        "left_share": (n - len(done)) / n,
        "restarted_share": sum(r["restarts"] > 0 for r in counted) / n,
        "asks_mean": sum(r["asks"] for r in counted) / n,
        "found_no_room_share": sum(r["asks_in_vain"] > 0 for r in counted) / n,
        "waited_mean_s": sum(r["waited_s"] for r in done) / len(done),
        "first_token_mean_s": sum(first) / len(first),
        "first_token_p50_s": quantile(first, 0.5),
        "first_token_p95_s": quantile(first, 0.95),
        "tokens_per_s_p50": quantile(finite, 0.5),
        "tokens_per_s_p5": quantile(finite, 0.05),
        "answer_done_p50_s": quantile([r["last_token_s"] - r["t"] for r in done], 0.5),
        "answer_done_p95_s": quantile([r["last_token_s"] - r["t"] for r in done], 0.95),
    }


def spread(rows):
    """Over seeds of the choice of homes: the mean and the range that holds 95% of the runs."""
    return {
        key: {
            "mean": sum(row[key] for row in rows) / len(rows),
            "low": quantile([row[key] for row in rows], 0.025),
            "high": quantile([row[key] for row in rows], 0.975),
        }
        for key in rows[0]
    }


def over_seeds(name, requests, parts, longest=None, **changes):
    # changes: slower_steps, first, leave_out (see simulate)
    each = [simulate(name, seed, requests, **changes) for seed in range(1, SEEDS + 1)]
    if longest is not None:
        longest.append(
            max(r["last_token_s"] - r["t"] for records in each for r in records if not r["left"])
        )
    return {
        part: spread([figures(records, *window) for records in each])
        for part, window in parts.items()
    }


def parts_of(name):
    _, _, off, off_at = RUNS[name]
    parts = {"all": (COUNT_FROM, END)}
    if off:
        parts |= {"before": (COUNT_FROM, off_at), "after": (off_at, END)}
    return parts


def one_prediction(task):
    """The figures of one run, with steps ``factor`` times as long."""
    name, factor, leave_out = task
    run = read_run(name)
    parts = parts_of(name) if factor == 1.0 else {"all": parts_of(name)["all"]}
    longest = []
    found = over_seeds(
        name, run["requests"], parts, longest, slower_steps=factor, leave_out=leave_out
    )
    return found, longest[0]


def predict(jobs, names=tuple(RUNS), leave_out=None, command="predict"):
    tasks = [(name, factor, leave_out) for name in names for factor in (1.0, *SLOWER_STEPS)]
    with ProcessPoolExecutor(jobs) as pool:
        found = dict(zip(tasks, pool.map(one_prediction, tasks, chunksize=1), strict=True))
    out = {
        "command": f"uv run python experiments/homes_predict.py {command}",
        "files_sha256": {
            name: hashlib.sha256((ROOT / "experiments" / name).read_bytes()).hexdigest()
            for name in (
                "homes_predict.py",
                "homes_sim.py",
                "home_times.json",
                *(f"homes_program/run-{name}.json" for name in names),
            )
        },
        "seeds_of_the_choice_of_homes": [1, SEEDS],
        "how_the_program_differs_from_this": DIFFERENCES,
        "longest_time_of_a_request_s": max(longest for _, longest in found.values()),
        "runs": {},
    }
    if leave_out is not None:
        out["remedy"] = {"leave_out_s": leave_out, "rule": RULE}
    for name in names:
        run = read_run(name)
        out["runs"][name] = {
            "setting": run["setting"],
            "off": run["off"],
            "figures": found[name, 1.0, leave_out][0],
            "if_steps_take_longer": {
                str(factor): found[name, factor, leave_out][0]["all"] for factor in SLOWER_STEPS
            },
        }
    return out


def first_again():
    """Computes each saved prediction again and says for each run whether it is the same."""
    for saved in sorted(FOLDER.glob("predictions*.json")):
        prediction = json.loads(saved.read_text())
        leave_out = prediction.get("remedy", {}).get("leave_out_s")
        for name, was in prediction["runs"].items():
            now = over_seeds(
                name,
                read_run(name)["requests"],
                parts_of(name),
                first=saved.name == "predictions.json",
                leave_out=leave_out,
            )
            print(saved.name, name, "the same" if now == was["figures"] else "DIFFERENT")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("lists", "predict", "remedy", "first"))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    FOLDER.mkdir(exist_ok=True)
    if args.part == "lists":
        for name in RUNS:
            run = make_run(name)
            run_path(name).write_text(written(run))
            found = run["requests"]
            print(
                run_path(name),
                len(found),
                "requests; largest prompt",
                max(r["prompt"] for r in found),
                "largest answer",
                max(r["answer"] for r in found),
            )
        return
    if args.part == "first":
        first_again()
        return
    if args.part == "remedy":  # list D with the program that leaves silent homes out
        out = predict(args.jobs, ("D",), LEAVE_OUT_S, "remedy")
        target = FOLDER / "predictions-4.json"
    else:
        out = predict(args.jobs)
        target = FOLDER / "predictions-2.json"
    target.write_text(json.dumps(out, indent=1) + "\n")
    for name, run in out["runs"].items():
        for part, found in run["figures"].items():
            shown = "  ".join(
                f"{key} {found[key]['mean']:.3f} [{found[key]['low']:.3f}, {found[key]['high']:.3f}]"
                for key in ("good_share", "left_share", "found_no_room_share", "restarted_share")
            )
            print(f"{name} {part:6} {shown}")
    print(target)


if __name__ == "__main__":
    main()
