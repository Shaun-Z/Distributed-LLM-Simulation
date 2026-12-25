"""The chart of the study r7-homes on how many homes must be reachable from outside.

homes_study.py adds it. It reads homes_program/helpers.json (homes_helpers.py) and the record of
every run behind the cases drawn, and checks that the runs give the saved means.

    uv run python experiments/homes_helpers_chart.py CASE SEED    # one of those runs again
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import homes_full as F  # noqa: E402
from experiments import homes_helpers as H  # noqa: E402
from experiments import homes_runs as R  # noqa: E402
from experiments import homes_sim as S  # noqa: E402

NEEDED = F.NEEDED
PART = "helpers"
LOADS = (310, 180)  # the first is shown at first: the highest load that ten homes meet
# name of the case in helpers.json -> the words of its place on the axis
REACH = {"k1": "1 of 10", "k2": "2 of 10", "k3": "3 of 10", "extra": "None, extra one"}
WHO = {"owners": "reach_owners", "without": "reach_without"}
# "like" only takes the colour of another series, so that the other series keep theirs.
SERIES = [
    {
        "key": "reach_owners",
        "label": "Households with computers",
        "role": "candidate",
        "like": "cap5",
    },
    {
        "key": "reach_without",
        "label": "People without computers",
        "role": "candidate",
        "like": "cap24",
    },
]
VARIABLE = {"key": "reach", "label": "Homes that can be reached from outside"}
FILES = ("homes_helpers_chart.py", "homes_helpers.py", "homes_program/helpers.json")
ASSUMPTION = (
    "In the chart of homes that can be reached from outside there is no central list: a request "
    "asks 3 homes drawn at random, and 3 more 2 s later; a household tries its own home first and "
    "then 3 of the other nine. Two homes that are not reachable send everything through a "
    "reachable home that is on, which takes no time and no computing. While none is on, nobody "
    "reaches a home other than their own. When the last one goes off, answers on their way to "
    "another home stop; they start again at the user's own home if it is on, else they count as "
    "not answered."
)


def saved():
    return json.loads(H.OUT.read_text())


def shares_of_runs(data, name, runs_dir):
    """For each kind of people: metric -> [(seed, share)], checked against the saved means."""
    case = data["cases"][name]
    folder = R.records_folder(runs_dir, data["code_sha256"])
    first, last = case["seeds"]
    peak = R.busiest_hour(case["setting"])
    found = {who: {"good_busiest": [], "good": [], "left": []} for who in WHO}
    for seed in range(first, last + 1):
        record = json.loads((folder / f"{name}-seed{seed}.json").read_text())
        assert record["setting"] == case["setting"], name
        for who in WHO:
            share = H.shares(record["totals"], peak, who)
            for key, source in (
                ("good_busiest", "busiest_hour_good"),
                ("good", "good"),
                ("left", "found_nobody"),
            ):
                found[who][key].append((seed, share[source]))
    for who in WHO:
        mean, low, high = R.mean_ci([v for _, v in found[who]["good_busiest"]])
        was = case[f"{who}_busiest_hour_good"]
        assert (mean, low, high) == (was["mean"], was["low95"], was["high95"]), (name, who)
    return found


def interval(values):
    mean, low, high = R.mean_ci(values)
    return {
        "n": len(values),
        "mean": mean,
        "min": min(values),
        "max": max(values),
        "ci": [
            {
                "statistic": "mean",
                "level": 0.95,
                "low": low,
                "high": high,
                "method": "bootstrap over independent runs",
            }
        ],
    }


def verdict(summary):
    low, high = summary["low95"], summary["high95"]
    return "yes" if low >= NEEDED else "no" if high < NEEDED else "cannot be told"


def points(data, runs_dir):
    out = []
    for load in LOADS:
        for key, word in REACH.items():
            name = f"helpers-mix-{key}-R{load}"
            case = data["cases"][name]
            found = shares_of_runs(data, name, runs_dir)
            days = case["setting"]["days"]
            for who, series in WHO.items():
                runs = [
                    {
                        "seed": seed,
                        "status": "SUCCESS",
                        "command": "uv run python experiments/homes_helpers_chart.py "
                        f"{name} {seed}",
                    }
                    | {metric: values[i][1] for metric, values in found[who].items()}
                    for i, (seed, _) in enumerate(found[who]["good_busiest"])
                ]
                out.append(
                    {
                        "series": series,
                        "x": {"part": PART, "load": load, "reach": word},
                        "n_runs": len(runs),
                        "n_success": len(runs),
                        "n_failed": 0,
                        "stochastic": True,
                        "metrics": {
                            metric: interval([v for _, v in values])
                            for metric, values in found[who].items()
                        },
                        "runs": runs,
                        "note": f"{days} simulated days per run after half a day of warming up; "
                        "both kinds of people in the same run. 95% in the busiest hour: "
                        f"{verdict(case[f'{who}_busiest_hour_good'])}.",
                    }
                )
    return out


def words(data, load):
    """Title and reading of one load; what they say is checked against the figures."""
    cases = data["cases"]

    def share(key, who="without", what="busiest_hour_good"):
        return cases[f"helpers-mix-{key}-R{load}"][f"{who}_{what}" if who else what]["mean"]

    def ruled(key, who):
        return verdict(cases[f"helpers-mix-{key}-R{load}"][f"{who}_busiest_hour_good"])

    assert all(ruled("k1", who) == "no" for who in WHO)
    assert all(ruled(key, who) == "yes" for key in ("k3", "extra") for who in WHO)
    assert ruled("k2", "owners") == "yes"
    low_on, low_on_all = share("k3-on62", None), share("extra-on62", None)
    night, night_peak = share("k3-night23", None, "good"), share("k3-night23", None)
    assert low_on < NEEDED and night < NEEDED <= night_peak
    if ruled("k2", "without") == "yes":
        assert share("k2") - NEEDED < 0.01 and low_on_all >= NEEDED  # "just", "no longer"
        title = f"At {load} requests an hour, 2 of 10 homes reachable from outside are just enough"
        two = f"With 2 of 10, people without computers are just above the line ({share('k2'):.1%})."
        low = (
            "If homes are on only 62% of the time, 3 of 10 are no longer enough: in the busiest "
            f"hour {low_on:.0%} of the requests of both groups together are answered well enough, "
            f"but {low_on_all:.1%} with the extra small computer."
        )
    else:
        assert low_on_all < NEEDED  # "not even"
        title = (
            f"At {load} requests an hour, 3 of 10 homes must be reachable from outside, or one "
            "extra small computer that is always on"
        )
        two = (
            f"With 2 of 10, people without computers stay below the line ({share('k2'):.1%}); "
            f"households with computers are above it ({share('k2', 'owners'):.1%}), because their "
            "own home can answer them."
        )
        low = (
            "If homes are on only 62% of the time, not even the extra small computer is enough: in the "
            f"busiest hour {low_on_all:.0%} of the requests of both groups together are answered "
            f"well enough with it, and {low_on:.0%} with 3 of 10."
        )
    reading = (
        "Higher is better. “Reachable from outside” means that other computers on the internet "
        "can open a connection to the home, which most home routers prevent unless a port is "
        "opened. A reachable home passes on the others’ data while it is on; homes are on 80% of "
        "the time. “None, extra one”: no home is reachable, only one extra small computer that is always on. "
        f"{two} If the 3 reachable homes of "
        "“3 of 10” all go off from 23:00 to 07:00, the busiest hour is as before, but only "
        f"{night:.0%} of the whole day’s requests are answered well enough. {low}"
    )
    return title, reading


def chart(runs_dir):
    """(points, chart), as the other parts of the study."""
    data = saved()
    choices = []
    for load in LOADS:
        title, reading = words(data, load)
        choices.append(
            {
                "where": {"part": PART, "load": load},
                "title": title,
                "reading": reading,
                "series": list(WHO.values()),
            }
        )
    return points(data, runs_dir), {
        "id": "reachable",
        "title": choices[0]["title"],
        "reading": choices[0]["reading"],
        "kind": "line",
        "metric": "good_busiest",
        "x": VARIABLE["key"],
        "x_scale": "category",
        "y": None,
        "y_scale": "linear",
        "where": choices[0]["where"],
        "choose": choices,
        "series": list(WHO.values()),
        "reference_lines": [{"y": NEEDED, "label": "Needed share"}],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("seed", type=int)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    data = saved()
    case = data["cases"][args.case]
    totals = S.run_one(R.setting_from(case["setting"]), args.seed, case["home"])
    print(json.dumps({k: v for k, v in totals.items() if not k.endswith("by_hour")}))
    folder = R.records_folder(args.runs_dir.resolve(), data["code_sha256"])
    path = folder / f"{args.case}-seed{args.seed}.json"
    if not path.exists():
        print("no saved record of this run")
        return
    same = json.loads(path.read_text())["totals"] == json.loads(json.dumps(totals))
    print(f"the saved record {path} is {'the same' if same else 'DIFFERENT'}")


if __name__ == "__main__":
    main()
