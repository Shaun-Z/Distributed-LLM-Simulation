"""The chart of the study r7-homes that puts the real program next to the prediction.

homes_study.py adds it. It reads homes_program/measured.json (homes_compare.py) and the saved
predictions, and computes the simulated runs of each list again (same code and seeds, checked
against the saved means).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import homes_compare as C  # noqa: E402
from experiments import homes_full as F  # noqa: E402
from experiments import homes_predict as P  # noqa: E402

KEY = "not_good"
METRIC = {
    "key": KEY,
    "label": "Not answered well",
    "unit": "share",
    "better": "lower",
    "definition": "Share of the requests arriving from 120 to 600 s that found no home, or whose "
    "first token did not come within 30 s, or whose answer then came at under 5 tokens/s.",
}
# in the order of the rows: name of the run -> what happens in it
LISTS = {
    "B": "500 requests an hour",
    "A": "1,000 requests an hour",
    "S": "1,270 an hour, up to 24 at once",
    "C": "800 an hour, three shut down",
    "C2": "800 an hour, three shut down, again",
    "D": "800 an hour, three freeze",
    "D2": "800 an hour, three freeze, left out",
}
MEASURED = (
    "One run of each list on one computer: ten small programs that pass requests between homes, "
    "at the real speed. A stand-in took the place of the model, with the reading and writing "
    "times that the simulation uses."
)

# The program as it was for every run but D2, and for D2; it has no switch for the difference.
PROGRAM = "Ran with the program of commit 9f3fb79, which asks a silent home like any other."
CHANGED = (
    "Ran with the changed program (home.py 0a5d3263), which does not ask a silent home again "
    "for 30 s."
)
# "like" only takes the colour of another series, so that the other series keep theirs.
SERIES = [
    {
        "key": "program_predicted",
        "label": "Predicted beforehand (simulation)",
        "role": "candidate",
        "like": "cap24",
    },
    {
        "key": "program_run",
        "label": "Real program (one run)",
        "role": "candidate",
        "measured": MEASURED,
        "like": "cap5",
    },
]
FILES = (
    "homes_program_chart.py",
    "homes_compare.py",
    "homes_predict.py",
    "homes_sim.py",
    "homes_program/measured.json",
    "homes_program/chance.json",
    "homes_program/predictions-2.json",
    "homes_program/predictions-4.json",
)


def simulated(name, was):
    """(seed, share not answered well) of every simulated run behind the prediction ``was``."""
    listed, leave_out = C.what(name)
    requests = P.read_run(listed)["requests"]
    runs = []
    for seed in range(1, P.SEEDS + 1):
        records = P.simulate(listed, seed, requests, leave_out=leave_out)
        runs.append((seed, 1 - P.figures(records)["good_share"]))
    mean = sum(value for _, value in runs) / len(runs)
    assert abs(mean - (1 - was["figures"]["all"]["good_share"]["mean"])) < 1e-12, name
    return runs


def points():
    """The points of the chart, how many runs of the program lie in their range, and of how many."""
    measured = json.loads((P.FOLDER / "measured.json").read_text())["runs"]
    predicted = C.predictions()
    out, inside, cache = [], 0, {}
    for name, label in LISTS.items():
        if name not in measured:
            continue
        was = predicted[name]
        if C.what(name) not in cache:
            cache[C.what(name)] = simulated(name, was)
        runs = cache[C.what(name)]
        x = {"part": "program", "list": label}
        share = was["figures"]["all"]["good_share"]
        low, high, mean = 1 - share["high"], 1 - share["low"], 1 - share["mean"]
        values = [value for _, value in runs]
        out.append(
            {
                "series": "program_predicted",
                "x": x,
                "n_runs": len(runs),
                "n_success": len(runs),
                "n_failed": 0,
                "stochastic": True,
                "metrics": {
                    KEY: {
                        "n": len(runs),
                        "mean": mean,
                        "min": min(values),
                        "max": max(values),
                        "ci": [
                            {
                                "statistic": "runs",
                                "level": 0.95,
                                "low": low,
                                "high": high,
                                "method": "percentiles of the simulated runs",
                            }
                        ],
                    }
                },
                "runs": [
                    {
                        "seed": seed,
                        "status": "SUCCESS",
                        "command": "uv run python experiments/homes_predict.py first",
                        KEY: value,
                    }
                    for seed, value in runs
                ],
                "note": "Simulated runs of this list; they differ only in which homes are asked. "
                + (
                    "Saved beforehand in predictions-4.json: silent homes left out for 30 s."
                    if name == "D2"
                    else "Saved beforehand in predictions-2.json: silent homes are asked like any other."
                ),
            }
        )
        found = measured[name]["figures"]["all"]
        value = 1 - found["good_share"]["measured"]
        inside += low - 1e-9 <= value <= high + 1e-9
        listed = C.what(name)[0]
        out.append(
            {
                "series": "program_run",
                "x": x,
                "n_runs": 1,
                "n_success": 1,
                "n_failed": 0,
                "stochastic": False,
                "metrics": {KEY: {"n": 1, "mean": value}},
                "runs": [
                    {
                        "status": "SUCCESS",
                        "command": "uv run python prototype/homes/measure.py run "
                        f"experiments/homes_program/run-{listed}.json FOLDER",
                        KEY: value,
                    }
                ],
                "note": f"One run; {found['requests']['measured']:,.0f} requests counted. "
                + (CHANGED if name == "D2" else PROGRAM),
            }
        )
    return out, inside, len(out) // 2


def chart(limit):
    """(points, chart), as the other parts of the study. ``limit``: the highest load that ten
    homes meet over a day, which this chart's loads go beyond."""
    found, inside, runs = points()
    busiest = F.round2(limit * 24 * max(F.BURST))
    bad = [p["metrics"][KEY]["mean"] for p in found if p["series"] == "program_run"]
    own = json.loads((P.FOLDER / "chance.json").read_text())["own_time_of_the_program"]
    times = [run["request_s"] for run in own.values()]
    reading = (
        "Lower is better. Each row is ten minutes of requests to ten homes of four Mac mini each; "
        "requests an hour are for each home, and a home takes at most 8 at once unless the row "
        "says otherwise. The limit of about "
        f"{limit} given elsewhere is a day’s average, with about {busiest} an hour in its busiest "
        "hour and some homes off; here the rate stays the same and all ten are on unless a row "
        "stops three, so higher loads work. In the program’s runs "
        f"{100 * min(bad):.1f} to {max(bad):.1%} are not answered well, the same as the "
        f"{100 * (1 - max(bad)):.0f} to {1 - min(bad):.0%} answered well enough in the text above. "
        "Every prediction was saved before its run. This tests the program and "
        "its way of finding homes, not the speed of real computers. Only this share is drawn: "
        f"the program also needs {min(times):.2f} to {max(times):.2f} s of its own for a "
        "request, which the simulation does not count."
    )
    if any(point["x"]["list"] == LISTS["D2"] for point in found):
        reading += (
            " “Left out”: a home that kept silent is not asked again for 30 s. Here one program "
            "sends all requests and notes it once; real homes would each have to find out, and "
            "gain less."
        )
    title = (
        f"In all {runs} test runs the real program stays within the predicted range"
        if inside == runs
        else f"In {inside} of {runs} test runs the real program stays within the predicted range"
    )
    return found, {
        "id": "program",
        "title": title,
        "reading": reading,
        "kind": "line",
        "metric": KEY,
        "x": "list",
        "x_scale": "category",
        "y": None,
        "y_scale": "linear",
        "where": {"part": "program"},
        "series": [series["key"] for series in SERIES],
        "reference_lines": [],
    }
