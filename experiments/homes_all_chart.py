"""The two charts of the study r7-homes on all problems of real homes together.

homes_study.py adds them. It reads experiments/homes_all/*.json (homes_all.py); the runs behind a
limit are the ones at the load next to it that still passes, and one of them can be made again
with the command given for it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import homes_all as H  # noqa: E402
from experiments import homes_runs as R  # noqa: E402

DATA = ROOT / "experiments" / "homes_all"
PEOPLE_PER_LOAD = 24 / 30  # people of a home for each request an hour, at 30 questions a day

SMALL = "Usual, small problems too (on 73%)"
METRIC = {
    "key": "load_limit",
    "label": "Load of each home, average over the day",
    "unit": "requests/h",
    "better": "higher",
    "definition": "A limit of the load of a group of homes, in requests an hour for each home. "
    "It is found from simulated runs with the same 32 random seeds at every load tried; "
    "the runs listed with a point are those at the load next to the limit that still passes. "
    "'Answers at 5 tokens/s or more up to': the highest load at which 95% of the requests of the "
    "busiest hour get their first word within 30 s and then 5 tokens/s or more. 'As fast as a "
    "data center up to': the same with 16 tokens/s. 'Cheaper than the API from': the lowest load "
    "at which electricity, with the idle power of the computers while the homes are on, costs no "
    "more for each token than the cheapest API price for requests of the same length. Ten homes "
    "at 30 questions a day: people served are 8 times this figure.",
}
# The order of the places on the axis of the first chart: key of the case, words.
LEVELS = (
    ("r7", "None of these problems (on 80%)"),
    ("mild", "Mild (on 89%)"),
    ("usual", "Usual (on 74%)"),
    ("usual-small", SMALL),
    ("harder", "Fewer on in busy hours (60% then)"),
    ("severe", "Severe (on 47%)"),
)
LIMITS = (
    ("all_good", "upper_good", "Answers at 5 tokens/s or more up to", "candidate", "cap5"),
    ("all_fast", "upper_fast", "As fast as a data center up to", "candidate", "cap24"),
    ("all_cheap", "lower_flex", "Cheaper than the cheapest API from", "reference", None),
)
PASS_ON = {  # who passes data between homes behind home routers: words on the button, in text
    "extra": ("One extra computer", "one small extra computer that is always on"),
    "homes": ("Some of the homes", "some of the homes themselves"),
}
CHANGES = (
    ("all_without", "Taken away from the usual level", "candidate", None),
    ("all_severe", "At its severe level", "candidate", None),
)
# problem -> words on the axis, the case in which it is taken away from the usual level (None:
# the usual level does not have it), and the one at its severe level.
PROBLEMS = (
    ("One home passes data on", None, ("single", "severe-helpers1")),
    ("Computers off", ("added", "usual-always-on"), ("single", "severe-off")),
    ("Longer requests", ("single", "without-prompts"), ("single", "severe-prompts")),
    ("Owners use them", ("single", "without-owner"), ("single", "severe-owner")),
    ("Homes off together", None, ("single", "severe-together")),
    ("Bursts", ("single", "without-bursts"), ("single", "severe-bursts")),
    ("Slower computers", ("single", "without-slower"), ("single", "severe-slower")),
    ("Longer answers", None, ("single", "severe-answers")),
    ("Heat", ("single", "without-heat"), ("single", "severe-heat")),
    ("Delays", ("single", "without-late"), ("single", "severe-late")),
)
# What "severe" means for each problem, said with its value.
SEVERE = {
    "Computers off": "computers on 47% of the time, 45% in the busy hours, 2 h at a time",
    "One home passes data on": "only 1 home of 10 passing data on and no extra computer",
    "Longer requests": "requests 4 times as long as in the public trace",
    "Owners use them": "owners using them half of the time, at half the speed and a third "
    "of these times taking no requests",
    "Homes off together": "3 homes of 10 off together for an hour in the busiest hour",
    "Bursts": "bursts of 4 times the rate in 10% of the time",
    "Slower computers": "5 of 10 homes with slower computers",
    "Longer answers": "answers twice as long",
    "Heat": "heat leaving 83% of the speed",
    "Delays": "2 s for passing data on, 30 s to notice a lost home and 200 ms between homes",
}
# What the row with the small problems adds, said with each of its figures.
SMALL_PROBLEMS = (
    "1 time in 10 a home asked for a place does not answer, computers are on 73% instead of "
    "74% of the time, and 1% more requests check answers"
)
SERIES = [
    {"key": key, "label": label, "role": role} | ({"like": like} if like else {})
    for key, _, label, role, like in LIMITS
] + [{"key": k, "label": label, "role": role} for k, label, role, _ in CHANGES]
VARIABLES = [
    {"key": "level", "label": "How bad the problems are"},
    {"key": "pass_on", "label": "Who passes data between homes behind home routers"},
    {"key": "problem", "label": "Problem", "order": [words for words, *_ in PROBLEMS[:3]]},
]
ASSUMPTIONS = (
    "In the two charts of all problems together there is no central list: a household asks its "
    "own home first, then 3 homes drawn at random, and 3 more 2 s later. A home takes one more "
    "request only while it can then still write 6 tokens/s. It can know this from measuring its "
    "own speed; it is taken to notice at once when its owner slows it down, and its speed is that "
    "of requests with 1,250 tokens of text.",
    "The four levels of problems were fixed before the runs. Most of their values are our "
    "assumptions. Usual: computers on 74% of the time; owners use them 25% of the time, which "
    "leaves 80% of the speed; heat leaves 93%; 3 of 10 homes have slower computers; requests are "
    "twice as long as in the public trace; bursts of twice the rate in 10% of the time. Severe: "
    "computers on 47% of the time (45% in the busy hours), for 2 h at a time and not 4; in use "
    "half of the time at half the speed; heat leaves 83%; requests four times and answers twice "
    "as long; bursts of four times the rate; 5 of 10 homes slower; 3 in 10 homes off together "
    "for an hour in the busiest hour; passing data on takes 2 s.",
    "The busiest hour is 16:00, and 'fewer on in busy hours' has 60% of the computers on from "
    "10:00 to 12:00 and from 14:00 to 18:00: the busy hours of the public trace are in the "
    "daytime.",
    "The four computers of a home are switched on and off together.",
    "The price of the API is the cheapest one found for this model, for requests and answers of "
    "the same length, without a discount for text the provider kept. Electricity is counted with "
    "the idle power of the computers while their home is on; the small extra computer is taken "
    "to draw 10 W.",
    "A data center is compared by speed (16 tokens/s) and by price only: we have no figure for "
    "the share of requests it answers.",
)
LIMITATIONS = (
    "Wrong answers are not simulated. Calculated instead: if nobody checks and 1 home of 10 "
    "cheats, 10 to 30% of the answers are wrong, more than the 5% allowed at any load, so a "
    "share of the answers has to be checked. Checking 1% of the answers costs 0.5 to 1% more "
    "work.",
)
# The problems left out of the levels; limitations() adds what they cost together.
LEFT_OUT = (
    "Left out of the four levels as each too small: power cuts, the failure of a home's internet "
    "provider, the upload of a home, updates of the program, wrong results by accident, cheating "
    "that is caught, and connections that fail to open (up to 1 in 10)."
)
AT = 90  # a load run for the usual level with and without them


def limitations(cases):
    bursts = json.loads((ROOT / "experiments" / "request_bursts.json").read_text())
    busy = bursts["busiest_hour_of_a_day_over_nearby_days"]["p90"]
    usual, small = cases["single", "usual"], cases["small", "usual-small-extra"]
    assert usual["seeds"] == small["seeds"]
    points = 100 * (usual["loads"][str(AT)]["good"] - small["loads"][str(AT)]["good"])
    helped = 100 * (
        cases["levels", "usual-homes"]["loads"][str(AT)]["good"]
        - cases["small", "usual-small-homes"]["loads"][str(AT)]["good"]
    )
    assert 0.5 < points < 3 and 0.5 < helped < 4
    together = (
        f"{LEFT_OUT} Run together, with 1 in 100 computers on less and 1% more requests, they "
        f"cost the usual level {points:.1f} points of answers that are good enough at {AT} "
        f"requests an hour with one extra computer, and lower its limit from "
        f"{cases.upper('single', 'usual'):.0f} to "
        f"{cases.upper('small', 'usual-small-extra'):.0f} ({helped:.1f} points, and from "
        f"{cases.upper('levels', 'usual-homes'):.0f} to "
        f"{cases.upper('small', 'usual-small-homes'):.0f}, when some of the homes pass data on). "
        f"Only the row '{SMALL}' has them."
    )
    days = (
        "Days busier than the days around them are not in the limits. In the public trace the "
        f"busiest hour of 1 day in 10 has {busy:.2f} times as many requests or more: on such a "
        f"day a group keeps up only to about {1 / busy:.0%} of the limits shown (calculated, not "
        "simulated)."
    )
    return LIMITATIONS + (together, days)


def saved(part):
    return json.loads((DATA / f"{part}.json").read_text())


def passing_load(case, key):
    """The load next to a limit at which the case still passes; the lowest run where none does."""
    limit = case[key]
    loads = sorted(map(int, case["loads"]))
    assert limit["load"] is not None, limit
    if key.startswith("lower"):
        return min(x for x in loads if x >= limit["load"] - 0.05)
    return max(x for x in loads if x <= limit["load"] + 0.05)


# What the page shows where there is no point (at most 24 characters, the width on a phone).
NONE_GOOD, NONE_FAST = "no load is good enough", "no load is fast enough"
NEVER_CHEAPER, NOT_USUAL = "never cheaper", "not in the usual level"


def gap(series, x, words, reason, reached=None, applies=True):
    """``reached``: the highest share of good (or fast) answers at any load run, where no load
    is good enough. ``applies``: False where there is nothing to look for."""
    assert len(words) <= 24, words
    found = {"series": series, "x": x, "why": "impossible", "words": words, "reason": reason}
    if reached is not None:
        assert reached < H.NEEDED
        found |= {"reached": round(reached, 4), "needed": H.NEEDED}
    return found if applies else found | {"applies": False}


def no_limit(series, x, case, key):
    """In words where a case has no such load."""
    limit = case[key]
    assert limit["load"] is None, limit
    if key.startswith("lower"):
        assert limit["no_crossing"] == "not cheaper before it fails", limit
        best = max(row["good"] for row in case["loads"].values())
        if best < H.SEARCH_FLOOR:
            return gap(
                series,
                x,
                NONE_GOOD,
                f"No load reaches even {H.SEARCH_FLOOR:.0%} answered well enough (at best "
                f"{best:.1%}), so no load cheaper than the API is shown.",
                best,
            )
        return gap(
            series,
            x,
            NEVER_CHEAPER,
            "Never cheaper than the API while it still works: at every load with at least 90% "
            "of the requests answered well enough, electricity costs more than the API.",
        )
    assert limit["no_crossing"] == "all fail", limit
    fast = key == "upper_fast"
    low, next_ = sorted(map(int, case["loads"]))[:2]
    share, more = (case["loads"][str(n)]["fast" if fast else "good"] for n in (low, next_))
    assert max(share, more) < H.NEEDED, (share, more)
    word = "request" if low == 1 else "requests"
    speed = "at 16 tokens/s" if fast else "well enough"
    return gap(
        series,
        x,
        NONE_FAST if fast else NONE_GOOD,
        f"Even at {low} {word} an hour for each home only {share:.1%} are answered {speed} "
        f"in the busiest hour, and at {next_} only {more:.1%}; 95% are needed.",
        max(row["fast" if fast else "good"] for row in case["loads"].values()),
    )


def run_shares(where, load, seeds, runs_dir):
    """The share of each run at a load, from its record."""
    part, name = where
    folder = R.records_folder(runs_dir, saved(part)["code_sha256"])
    setting, home, factors, followups = H.made(H.cases(part)[name], load)
    shares = []
    for seed in seeds:
        path = H.record_path(folder, setting, home, factors, followups, seed)
        hour = json.loads(path.read_text())["totals"]["by_hour"][H.PEAK_HOUR]
        shares.append((hour[1] / hour[0], hour[2] / hour[0]))
    return shares


def point(series, x, where, case, key, seed0, note, runs_dir):
    """One limit as a point."""
    part, name = where
    limit = case[key]
    value = limit["load"]
    assert value is not None, (name, key)
    load = passing_load(case, key)
    runs = [
        {
            "seed": seed,
            "status": "SUCCESS",
            "command": f"uv run python experiments/homes_all.py --replay {part} {name} "
            f"{load} {seed}",
        }
        for seed in range(seed0, seed0 + case["seeds"])
    ]
    if key.startswith("upper"):
        shares = run_shares(where, load, [run["seed"] for run in runs], runs_dir)
        column = "fast_busiest" if key == "upper_fast" else "good_busiest"
        for run, (good, fast) in zip(runs, shares, strict=True):
            run[column] = fast if key == "upper_fast" else good
        # The same share, added up over the runs, as the figures of the case.
        pooled = case["loads"][str(load)]["fast" if key == "upper_fast" else "good"]
        assert abs(sum(r[column] for r in runs) / len(runs) - pooled) < 0.01, (where, load)
    low, high = limit["interval95"]
    summary = {
        "n": len(runs),
        "mean": value,
        "ci": [
            {
                "statistic": "mean",
                "level": 0.95,
                "low": low,
                "high": high,
                "method": "bootstrap over independent runs, the same at every load",
            }
        ],
    }
    return {
        "series": series,
        "x": x,
        "n_runs": len(runs),
        "n_success": len(runs),
        "n_failed": 0,
        "stochastic": True,
        "metrics": {"load_limit": summary},
        "runs": runs,
        "note": note,
    }


class Cases:
    def __init__(self):
        self.parts = {p: saved(p) for p in ("levels", "single", "added", "remedies", "small")}

    def __getitem__(self, where):
        part, name = where
        return self.parts[part]["cases"][name]

    def upper(self, part, name, key="upper_good"):
        return self[part, name][key]["load"] or 0.0


def share_note(case, key, load):
    share = case["loads"][str(load)]["fast" if key == "upper_fast" else "good"]
    speed = "answered at 16 tokens/s" if key == "upper_fast" else "answered well enough"
    word = "request" if load == 1 else "requests"
    return f"At {load} {word} an hour: {share:.1%} {speed} in the busiest hour."


def level_at(level, pass_on):
    """The part and case of one place of the first chart."""
    if level == "r7":
        return "single", "r7"
    if level == "usual-small":
        return "small", f"usual-small-{pass_on}"
    return "levels", f"{level}-{pass_on}"


def level_points(cases, runs_dir):
    """(points, gaps) of the first chart."""
    seed0 = cases.parts["levels"]["first_seed"]
    points, gaps = [], []
    for pass_on in PASS_ON:
        for level, words in LEVELS:
            where = level_at(level, pass_on)
            case = cases[where]
            for series, key, *_ in LIMITS:
                x = {"part": "all-levels", "pass_on": PASS_ON[pass_on][0], "level": words}
                if case[key]["load"] is None:
                    gaps.append(no_limit(series, x, case, key))
                    continue
                note = share_note(case, key, passing_load(case, key))
                if level == "usual-small":
                    note = f"Small problems: {SMALL_PROBLEMS}. {note}"
                points.append(point(series, x, where, case, key, seed0, note, runs_dir))
    return points, gaps


def problem_points(cases, runs_dir):
    """(points, gaps) of the second chart."""
    seed0 = cases.parts["single"]["first_seed"]
    points, gaps = [], []
    for words, without, severe in PROBLEMS:
        x = {"part": "all-problems", "problem": words}
        for series, where in (("all_without", without), ("all_severe", severe)):
            if where is None:
                gaps.append(
                    gap(
                        series,
                        x,
                        NOT_USUAL,
                        "The usual level does not have this problem, so there is nothing to "
                        "take away.",
                        applies=False,
                    )
                )
                continue
            case = cases[where]
            meant = f"Severe: {SEVERE[words]}. " if series == "all_severe" else ""
            if case["upper_good"]["load"] is None:
                none = no_limit(series, x, case, "upper_good")
                if meant:
                    none["reason"] = f"With {SEVERE[words]}, " + none["reason"].replace(
                        "Even at", "even at", 1
                    )
                gaps.append(none)
                continue
            note = meant + "All other problems at their usual level. "
            note += share_note(case, "upper_good", passing_load(case, "upper_good"))
            points.append(point(series, x, where, case, "upper_good", seed0, note, runs_dir))
    return points, gaps


def people(load):
    """Ten homes' people at 30 questions a day, rounded to two figures."""
    return int(float(f"{10 * PEOPLE_PER_LOAD * load:.2g}"))


def level_words(cases):
    """Title and reading of the first chart for each way of passing data on."""
    r7 = cases.upper("single", "r7")
    choices = []
    for pass_on, (button, _) in PASS_ON.items():
        upper = {k: cases.upper(*level_at(k, pass_on)) for k, _ in LEVELS[1:]}
        assert upper["severe"] == 0 < upper["usual-small"] <= upper["usual"] < r7 < upper["mild"]
        usual, small = (cases[level_at(k, pass_on)] for k in ("usual", "usual-small"))
        cheap, fast = usual["lower_flex"]["load"], usual["upper_fast"]["load"]
        small_cheap, small_fast = small["lower_flex"]["load"], small["upper_fast"]["load"]
        assert cheap < fast and small_cheap < upper["usual-small"]
        # What the reading says of the shares of time on, of Mild and of the lower limit.
        on = {
            k: cases[level_at(k, pass_on)]["changes"].get("on")
            for k in ("r7", "mild", "usual", "usual-small", "severe")
        }
        assert on == {"r7": 0.8, "mild": 0.89, "usual": 0.74, "usual-small": 0.73, "severe": 0.47}
        api = [cases[level_at(k, pass_on)]["api_usd_per_million"]["flex"] for k in ("r7", "usual")]
        assert 1.3 < api[1] / api[0] < 1.4
        # The title and the reading say the range of the usual level and, apart, the small ones.
        assert people(small_cheap) == people(cheap)
        title = (
            "Ten homes with the usual problems answer well and cheaper than an API for about "
            f"{people(cheap):,} to {people(upper['usual']):,} people; with small problems too, "
            f"up to {people(upper['usual-small']):,}"
        )
        if small_fast < small_cheap:
            with_small = "nowhere"
        else:  # a range narrower than the limits are known
            assert small_fast < 1.15 * small_cheap
            with_small = "almost nowhere"
        same = " The first row has the extra computer in both views." if pass_on == "homes" else ""
        reading = (
            "The bar shows the loads at which ten homes answer well enough and cost less than "
            "the API; without a bar, no load does both. The triangle is the highest load as fast "
            f"as a data center: at the usual level both fit only from {cheap:.0f} to {fast:.0f}, "
            f"with the small problems {with_small}. Small problems: {SMALL_PROBLEMS}. In "
            "brackets is how much of the time a home is on; Mild carries more than the first row "
            "because its homes are on more. In the two 'Usual' rows the bar starts lower because requests are twice as long: the API then "
            "charges a third more for each answer, and a home's electricity rises far less. "
            "Load is in requests an hour for each home; 8 times that is the people ten homes "
            f"serve at 30 questions a day.{same}"
        )
        choices.append(
            {
                "where": {"part": "all-levels", "pass_on": button},
                "title": title,
                "reading": reading,
            }
        )
    return choices


def problem_words(cases):
    usual = cases.upper("single", "usual")
    dots = {cases[w]["seeds"] for _, *two in PROBLEMS for w in two if w}
    dots |= {cases["remedies", k]["seeds"] for k in ("same-home", "on-89", "more-homes")}
    dots.add(cases["single", "usual"]["seeds"])
    assert dots == {32}, dots  # the line, every dot and every remedy named below
    without = {w: cases.upper(*at) for w, at, _ in PROBLEMS if at}
    severe = {w: cases.upper(*at) for w, _, at in PROBLEMS}
    first = ("Computers off", "Longer requests")
    assert min(without[w] for w in first) > 1.2 * max(
        v for w, v in without.items() if w not in first
    )
    assert list(severe.values()) == sorted(severe.values())  # the order on the axis
    none = severe["Computers off"] == severe["One home passes data on"] == 0
    assert none and severe["Longer requests"] > 0
    # Both reach no load; the one that comes less close to 95% stands first.
    share = {
        w: max(row["good"] for row in cases[at]["loads"].values())
        for w, _, at in PROBLEMS
        if not severe[w]
    }
    assert list(share.values()) == sorted(share.values())
    helped = {k: cases.upper("remedies", k) for k in ("same-home", "on-89", "more-homes")}
    assert usual < min(helped.values())
    title = "At the usual level, computers that are off and longer requests cost the most"
    reading = (
        "Further right is better; the worst problem at its severe level comes first. The line "
        f"is the usual level with all its problems but the small ones: {usual:.0f}. 'Taken away': "
        "the usual level without this one problem (for 'Computers off', homes are then always "
        "on). 'Severe': this problem at its worst, the others as usual. The effects do not add "
        "up. Load is in requests an hour for each home; 8 times that is the people ten homes "
        "serve. Data goes through one extra computer, except in 'One home passes data on'. "
        f"What helps it: computers on 89% of the time "
        f"({helped['on-89']:.0f}), 30 homes instead of ten ({helped['more-homes']:.0f} for "
        "each), or a conversation that stays at one home (at best "
        f"{helped['same-home']:.0f}; an optimistic bound)."
    )
    return title, reading, usual


def charts(runs_dir):
    """((points, chart) of the two charts, gaps)."""
    cases = Cases()
    first, gaps = level_points(cases, runs_dir)
    choices = level_words(cases)
    first_chart = {
        "id": "all-problems",
        "title": choices[0]["title"],
        "reading": choices[0]["reading"],
        "kind": "line",
        "metric": "load_limit",
        "x": "level",
        "x_scale": "category",
        "y_scale": "linear",
        "where": choices[0]["where"],
        "choose": choices,
        "series": [key for key, *_ in LIMITS],
        "range": {
            "start": "all_cheap",
            "end": "all_good",
            "label": "Good enough and cheaper than the API",
        },
    }
    title, reading, usual = problem_words(cases)
    problems, unnamed = problem_points(cases, runs_dir)
    second_chart = {
        "id": "which-problem",
        "title": title,
        "reading": reading,
        "kind": "line",
        "metric": "load_limit",
        "x": "problem",
        "x_scale": "category",
        "y_scale": "linear",
        "where": {"part": "all-problems"},
        "series": [key for key, *_ in CHANGES],
        "reference_lines": [{"y": usual, "label": "Usual level"}],
    }
    return [(first, first_chart), (problems, second_chart)], gaps + unnamed


FILES = ("homes_all_chart.py", "homes_all.py", "homes_sim.py") + tuple(
    f"homes_all/{part}.json"
    for part in ("levels", "single", "added", "remedies", "groups", "small", "replay")
)
