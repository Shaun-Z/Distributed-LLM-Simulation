"""The study "r7-homes" from the runs of experiments/homes_full.py.

    uv run python experiments/homes_study.py    # experiments/results/r7-homes/study.json

Reads runs/studies/r7-homes/full.json and the record of every run. Every figure is the mean over
independent runs, with a 95% interval from resampling the runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import homes_all_chart as A  # noqa: E402
from experiments import homes_full as F  # noqa: E402
from experiments import homes_helpers_chart as H  # noqa: E402
from experiments import homes_program_chart as G  # noqa: E402
from experiments import homes_runs as R  # noqa: E402
from experiments import homes_sim as S  # noqa: E402

NEEDED = F.NEEDED
_sources = json.loads((ROOT / "experiments" / "hardware_sources.json").read_text())["r5_sources"]
_traces = json.loads(S.TRACES.read_text())
PROMPT_TOKENS = _traces["prompt_tokens"]["mean"]  # of the requests that the runs draw from
ANSWER_TOKENS = _traces["answer_tokens"]["mean"]


def api_price(tier):
    """USD per million answer tokens of the price list, with the prompts that come with them."""
    [entry] = [
        e
        for e in _sources["api_prices"]
        if (e["model"], e["provider"]) == ("qwen3-235b", "DeepInfra") and e["tier"].startswith(tier)
    ]
    per_answer_token = PROMPT_TOKENS / ANSWER_TOKENS
    return round(entry["output_usd_per_M"] + entry["input_usd_per_M"] * per_answer_token, 2)


# (USD per million answer tokens, label, sources)
API = (
    (
        api_price("flex"),
        "Cheapest API price (flex class: may wait up to 10 minutes or be refused), includes "
        "hardware and profit",
        ["deepinfra-qwen", "deepinfra-tiers"],
    ),
    (api_price("standard"), "Standard API price, includes hardware and profit", ["deepinfra-qwen"]),
)
WHY_HIGHER = (
    "The same price list as in R6; it is higher per answer token here because the answers are "
    "shorter."
)
METRICS = {
    "good_busiest": (
        "Answered well enough in the busiest hour",
        "share",
        "higher",
        "Share of the requests of the busiest hour of the day whose first token comes within "
        "30 s and whose answer then comes at 5 tokens/s or more. A request that finds no home "
        "leaves and counts against it: after 22 s, or earlier where the tries to find a home "
        "are limited. To find the limits, more loads were run than the first chart draws.",
    ),
    "good": (
        "Answered well enough over the whole day",
        "share",
        "higher",
        "Share of all requests of the day whose first token comes within 30 s and whose answer "
        "then comes at 5 tokens/s or more. A request that finds no home counts against it.",
    ),
    "fast_busiest": (
        "Answered as fast as by a data center, in the busiest hour",
        "share",
        "higher",
        "Share of the requests of the busiest hour of the day whose first token comes within "
        "30 s and whose answer then comes at 16 tokens/s or more. A request that finds no home "
        "counts against it.",
    ),
    "left": (
        "Requests that found no home",
        "share",
        "lower",
        "Share of all requests that left without a home: after 22 s, or earlier where the tries "
        "to find one are limited.",
    ),
    "usd_added": (
        "Electricity that answering adds, per million answer tokens",
        "USD",
        "lower",
        "Power under load less idle power (90 W and 6 W for a Mac mini, 150 W and 12.5 W for a "
        "Strix Halo, assumed), for the time the computers compute, at 0.194 USD per kWh. "
        "Hardware is not included.",
    ),
    "usd_with_idle": (
        "Electricity with idle power, per million answer tokens",
        "USD",
        "lower",
        "The same plus the idle power of all computers of the homes for all the time they are "
        "on, as if they were kept on only for sharing. Hardware is not included.",
    ),
    "usd": (
        "Electricity per million answer tokens",
        "USD",
        "lower",
        "Electricity only, at 0.194 USD per kWh, for reading the prompts and writing the answers. "
        "Lines with the idle power count the idle power of the computers for all the time they "
        "are on. Hardware is not included: this is about computers that people already own. "
        "Where a line crosses a price between two loads that were run, the load named is taken "
        "as linear in one over the load.",
    ),
}
# The page writes the value of a point as it is, so the values are the words.
EQUIPMENT = {
    "mac_tb5": "Mac mini, Thunderbolt",
    "mac_tb5_slow": "Mac mini, Thunderbolt, slower",
    "mac_eth": "Mac mini, Ethernet",
    "mac_eth_slow": "Mac mini, Ethernet, slower",
    "strix": "Strix Halo",
    "strix_slow": "Strix Halo, slower",
}
# One more setting of chart 1: the same ten homes under two daily curves.
CURVES = "Mac mini, Thunderbolt, two daily curves"
EQUIPMENT_LONG = {
    "mac_tb5": "Four Mac mini M5 Pro over Thunderbolt 5",
    "mac_tb5_slow": "Four Mac mini M5 Pro over Thunderbolt 5, slower devices",
    "mac_eth": "Four Mac mini M5 Pro over 1 Gbit/s Ethernet",
    "mac_eth_slow": "Four Mac mini M5 Pro over 1 Gbit/s Ethernet, slower devices",
    "strix": "Two Strix Halo",
    "strix_slow": "Two Strix Halo, slower devices",
}
HABITS = {
    "base": "80% of homes on, as assumed elsewhere",
    "on95": "95% of homes on",
    "on65": "65% of homes on",
    "on50": "50% of homes on",
    "zones3": "Homes in 4 time zones, 1 hour apart",
    "zones8": "Homes in 3 time zones, 8 hours apart",
    "cut30": "30% of homes go off together in the busiest hour",
    "cut50": "Half of homes go off together in the busiest hour",
    "evening35": "Only 35% of homes on in the six busiest hours",
    "load60": "A home needs 60 s to load the model",
}
METHODS = {
    "central": "A central list of free homes",
    "own_first": "Central list, own home asked first",
    "old_list": "A list 5 s old, all go to the emptiest home",
    "ask1_once": "Ask 1 home at random, once",
    "ask1_twice": "Ask 1 home, then 1 more 2 s later",
    "ask1_until": "Ask 1 home every 2 s, for 22 s",
    "ask3_once": "Ask 3 homes at random, once",
    "ask3_twice": "Ask 3 homes, then 3 more 2 s later",
    "ask3_until": "Ask 3 homes every 2 s, for 22 s",
}
CAP_LABELS = {
    "cap1": "One at a time",
    "cap5": "At most 5",
    "cap8": "At most 8",
    "cap16": "At most 16",
    "cap24": "At most 24",
    "cap48": "At most 48",
    "cap96": "At most 96",
    "rule6": "Rule: expects 6 tokens/s or more",
    "rule19": "Rule: expects 19 tokens/s or more",
}
AT_ONCE = ("cap1", "cap5", "cap16", "cap24", "rule6")  # the lines of chart 2
# series of chart 1: (search that found its loads, label, role)
LIMIT_SERIES = {
    "alone_on": ("alone-always", "One home alone, always on", "baseline"),
    "alone_80": (None, "One home alone, on 80% of the time", "baseline"),
    "h3": ("mac_tb5-h3", "3 homes together", "candidate"),
    "h10": ("mac_tb5-h10", "10 homes together", "candidate"),
    "h30": ("mac_tb5-h30", "30 homes together", "candidate"),
    "h100": ("mac_tb5-h100", "100 homes together", "candidate"),
    "h10_flat": ("mac_tb5-h10-flat", "10 homes, flatter daily curve", "control"),
}


class Records:
    def __init__(self, runs_dir, full):
        self.folder = R.records_folder(runs_dir, full["code_sha256"])
        self.seeds, self.first_seed = full["seeds"], full["first_seed"]
        self.cache = {}

    def __call__(self, name):
        """[(seed, figures, record)] of every run of a case."""
        if name not in self.cache:
            found = []
            for seed in range(self.first_seed, self.first_seed + self.seeds[name]):
                record = json.loads((self.folder / f"{name}-seed{seed}.json").read_text())
                figures = R.figures(record)
                figures["good_busiest"] = figures["busiest_hour_good"]
                figures["fast_busiest"] = figures["busiest_hour_fast"]
                figures["usd_added"] = figures["usd_per_million_added"]
                figures["usd_with_idle"] = figures["usd_per_million_with_idle"]
                found.append((seed, figures, record))
            self.cache[name] = found
        return self.cache[name]

    def mean(self, name, key):
        values = [figures[key] for _, figures, _ in self(name)]
        return sum(values) / len(values)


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
    low, high = summary["ci"][0]["low"], summary["ci"][0]["high"]
    return "yes" if low >= NEEDED else "no" if high < NEEDED else "cannot be told"


ALL = ("good_busiest", "good", "fast_busiest", "left", "usd_added", "usd_with_idle")


def point(records, series, x, name, rename=None):
    """One setting on a chart. ``rename``: metric of the point -> figure of a run."""
    rename = rename or {k: k for k in ALL}
    found = records(name)
    runs, values = [], {k: [] for k in rename}
    for seed, figures, _ in found:
        entry = {
            "seed": seed,
            "status": "SUCCESS",
            "command": f"uv run python experiments/homes_runs.py one {name} {seed}",
        }
        for key, source in rename.items():
            if figures[source] is not None:
                entry[key] = figures[source]
                values[key].append(figures[source])
        runs.append(entry)
    metrics = {k: interval(v) for k, v in values.items() if len(v) == len(found)}
    setting = found[0][2]["setting"]
    asked = sum(r["totals"]["asked"] for _, _, r in found) / len(found)
    at_once = (
        "a home takes requests by the rule"
        if setting["rule_rate"]
        else f"at most {setting['cap']} at once in a home"
    )
    note = (
        f"{setting['days']} simulated days per run after half a day of warming up, about "
        f"{asked:,.0f} requests; {at_once}."
    )
    if "good_busiest" in metrics:
        note += f" 95% in the busiest hour: {verdict(metrics['good_busiest'])}."
    return {
        "series": series,
        "x": x,
        "n_runs": len(runs),
        "n_success": len(runs),
        "n_failed": 0,
        "stochastic": True,
        "metrics": metrics,
        "runs": runs,
        "note": note,
    }


def people(load):
    """People who ask 30 times a day, for each home, at ``load`` requests an hour."""
    return F.round2(load * 24 / F.OWN_A_DAY)


def between(limit):
    """The limit in words, from the highest load that meets 95% and the lowest that does not."""
    top, bottom = limit["yes"], limit["no"]
    if top is None:
        return "no load tried meets it"
    if bottom is None:
        return f"above {top:,} requests an hour"
    return (
        f"between {top:,} and {bottom:,} requests an hour ({people(top):,} to "
        f"{people(bottom):,} people for each home)"
    )


def pct(share):
    """A share in a sentence; nearly all is not all."""
    return f"{share:.1%}" if share >= 0.99 else f"{share:.0%}"


def chart(cid, title, reading, metric, x, series, **more):
    return {
        "id": cid,
        "title": title,
        "reading": reading,
        "kind": "line",
        "metric": metric,
        "x": x,
        "x_scale": "linear",
        "y": None,
        "y_scale": "linear",
        "where": {},
        "series": series,
        "reference_lines": [],
    } | more


def cost_loads(full, equipment):
    """load -> case, of every load of ten homes that was run for this equipment."""
    found = full["limits"][f"{equipment}-h10"]["loads"] | full["cost"].get(equipment, {})
    return {int(load): name for load, name in found.items()}


def starts_at(records, loads, top, key, price):
    """The load from which electricity costs ``price`` or less, up to the highest load ``top``
    that meets 95%: (load, whether it is the lowest load tried); None if there is none. The cost
    is a part that each answer adds and the idle power shared among the answers, so between two
    loads tried it is taken as linear in one over the load."""
    if top is None:
        return None
    before = None
    for load in sorted(x for x in loads if x <= top):
        cost = records.mean(loads[load], key)
        if cost <= price:
            if before is None:
                return load, True
            share = (before[1] - price) / (before[1] - cost)
            inverse = 1 / before[0] + share * (1 / load - 1 / before[0])
            return F.round2(1 / inverse), False
        before = (load, cost)
    return None


def span(limit):
    """A limit in short: the highest load tried that meets 95% and the lowest that does not."""
    top, bottom = limit["yes"], limit["no"]
    if top is None:
        return "none"
    return f"{top:,} to {bottom:,}" if bottom else f"above {top:,}"


def main_words(records, full):
    """What chart 1 says of four Mac mini over Thunderbolt."""
    limits = full["limits"]
    ten = limits["mac_tb5-h10"]["yes"]
    alone = limits["alone-always"]["yes"]

    def per_on(homes):
        """How much more than an always-on home a group takes for each home that is on."""
        return limits[f"mac_tb5-h{homes}"]["yes"] / 0.8 / alone - 1

    # The sentences below say this; 0.15 is about the accuracy of the limits.
    assert max(limits[f"mac_tb5-h{n}"]["yes"] for n in F.HOMES) <= alone
    assert per_on(3) < -0.3 and per_on(100) > 0.15

    return (
        f"Higher is better. {ten:,} requests an hour are about {people(ten):,} people per home "
        "who ask 30 times a day. No group passed a higher load per home than a home alone that "
        f"is always on ({alone:,}), so owners gain little. Per home switched on, 3 homes take "
        f"about {int(-100 * per_on(3))}% less and 100 homes {per_on(100):.0%} more. The gain is "
        "for people without such computers, and for owners while their own home is off."
    )


def equipment_words(records, full, equipment):
    """What chart 1 says of ten homes with other equipment."""
    limit = full["limits"][f"{equipment}-h10"]
    if limit["yes"] is not None:
        return (
            f"Higher is better. 95% of the busiest hour are answered well enough {between(limit)}."
        )
    kind, slow, _, _ = F.EQUIPMENT[equipment]
    lowest = str(min(map(int, limit["loads"])))
    best = records.mean(limit["loads"][lowest], "good_busiest")
    reading = S.Home(kind, slow).prompt_s(PROMPT_TOKENS)
    return (
        f"Higher is better. Even at {lowest} requests an hour only {best:.0%} are answered well "
        f"enough: reading a prompt of average length takes {reading:.0f} s here, so too many "
        "first tokens come after 30 s."
    )


def limit_title(full, equipment):
    top = full["limits"][f"{equipment}-h10"]["yes"]
    head = (
        "Ten homes never reach 95%"
        if top is None
        else f"Ten homes can take about {top:,} requests an hour each"
    )
    return f"{head}: {EQUIPMENT_LONG[equipment]}"


def curve_words(full):
    usual, flat = full["limits"]["mac_tb5-h10"], full["limits"]["mac_tb5-h10-flat"]
    return (
        f"A flatter day: ten homes can take about {flat['yes']:,} requests an hour each, not "
        f"{usual['yes']:,}",
        "Higher is better. The main curve of the day has its busiest hour at 2.4 times the "
        "average, the flatter one at 1.3 times. How far the homes can be used depends much on "
        "when people ask.",
    )


# The first setting of chart 1 draws few loads, so that its lines can be told apart on a phone:
# the two around the limit of a line and a few common ones. The others are kept under another
# value of "part", which no chart selects.
COMMON_LOADS = {"alone_on": (100, 300, 500)}
OTHER_LOADS = "load limit, other loads tried"


def drawn_loads(full, key, limit_key):
    """The loads of one line that the first setting of chart 1 draws."""
    if limit_key is None:
        return {int(x) for x in full["alone80"]}
    limit = full["limits"][limit_key]
    run = {int(x) for x in limit["loads"]}
    around = {limit["yes"], limit["no"]} - {None}
    common = COMMON_LOADS.get(key, (100, 200, 300, 500))
    return around | {x for x in common if x in run and all(abs(x - y) >= 40 for y in around)}


def limit_charts(records, full):
    """Chart 1: the share against the load."""
    limits, points = full["limits"], []
    for key, (limit_key, _, _) in LIMIT_SERIES.items():
        names = full["alone80"] if limit_key is None else limits[limit_key]["loads"]
        drawn = set() if key == "h10_flat" else drawn_loads(full, key, limit_key)
        for load, name in names.items():
            part = "load limit" if int(load) in drawn else OTHER_LOADS
            x = {"part": part, "load": int(load), "equipment": EQUIPMENT["mac_tb5"]}
            points.append(point(records, key, x, name))
    for equipment, word in EQUIPMENT.items():
        if equipment != "mac_tb5":
            for load, name in limits[f"{equipment}-h10"]["loads"].items():
                x = {"part": "load limit", "load": int(load), "equipment": word}
                points.append(point(records, "h10", x, name))
    for key, limit_key in (("h10", "mac_tb5-h10"), ("h10_flat", "mac_tb5-h10-flat")):
        for load, name in limits[limit_key]["loads"].items():
            x = {"part": "load limit", "load": int(load), "equipment": CURVES}
            points.append(point(records, key, x, name))
    main_reading = main_words(records, full)
    choices = [
        {
            "where": {"part": "load limit", "equipment": word},
            "title": limit_title(full, equipment),
            "reading": main_reading
            if equipment == "mac_tb5"
            else equipment_words(records, full, equipment),
            "series": [k for k in LIMIT_SERIES if k != "h10_flat"]
            if equipment == "mac_tb5"
            else ["h10"],
        }
        for equipment, word in EQUIPMENT.items()
    ]
    title, reading = curve_words(full)
    choices.insert(
        1,
        {
            "where": {"part": "load limit", "equipment": CURVES},
            "title": title,
            "reading": reading,
            "series": ["h10", "h10_flat"],
        },
    )
    return points, chart(
        "limit",
        choices[0]["title"],
        main_reading,
        "good_busiest",
        "load",
        None,
        where=choices[0]["where"],
        choose=choices,
        reference_lines=[{"y": NEEDED, "label": "Needed share"}],
    )


def cap_chart(records, full):
    """Chart 2: how many requests a home answers at once."""
    points = [
        point(records, key, {"part": "requests at once", "load": int(load)}, name)
        for key, names in full["caps"].items()
        for load, name in names.items()
    ]
    # The loads of chart 2 are 0.5, 0.8, 1 and 1.3 times the limit found for ten homes.
    loads = sorted(int(x) for x in full["caps"]["cap24"])
    at_limit = loads[2]

    def of(key, load):
        return records.mean(full["caps"][key][str(load)], "good_busiest")

    one = of("cap1", at_limit)
    many = [of(k, at_limit) for k in ("cap16", "cap24", "rule6")]
    assert one < 0.8 and min(many) >= NEEDED  # what the title says
    gain = 100 * (of("rule6", at_limit) - of("cap16", at_limit))
    assert abs(gain) < 1  # too little to change the other charts for
    assert of("cap16", at_limit) > of("cap24", at_limit)  # said under "assumptions"
    reading = (
        f"Higher is better. At {at_limit:,} requests an hour per home, the limit of ten homes, "
        f"one at a time gives {one:.0%}, 16 or more at once about {min(many):.0%}. With the "
        "rule, a home takes one more request only if the speed it expects with it is at "
        f"least 6 tokens/s; it is only {gain:.1f} points better than at most 16, so the other charts "
        "keep a fixed number."
    )
    return points, chart(
        "at-once",
        "Ten homes: a home has to answer many requests at once, not one at a time",
        reading,
        "good_busiest",
        "load",
        list(AT_ONCE),
        where={"part": "requests at once"},
        reference_lines=[{"y": NEEDED, "label": "Needed share"}],
    )


def fast_chart(records, full):
    """The same group, judged by the speed of a data center: 16 tokens/s."""
    search, caps = full["limits"]["cap5-fast"], full["caps"]
    names = {"cap5": {**search["loads"], **caps["cap5"]}}
    names |= {key: caps[key] for key in ("cap24", "rule19")}
    points = [
        point(records, key, {"part": "fast", "load": int(load)}, name)
        for key, loads in names.items()
        for load, name in loads.items()
    ]
    above = str(sorted(int(x) for x in caps["cap5"])[1])  # a load that all three were run at

    def of(key, load=above):
        return records.mean(names[key][load], "fast_busiest")

    assert of("cap24") < of("cap5") < of("rule19") < NEEDED  # what the reading says
    missed = of("cap5", str(search["no"]))
    reading = (
        "Higher is better. With at most 5 at once, 95% of the busiest hour get 16 tokens/s up "
        f"to {search['yes']:,} requests an hour per home; {search['no']:,} misses narrowly "
        f"({missed:.1%}). The rule takes a request only if the speed it expects with it is at "
        f"least 19 tokens/s: {of('rule19'):.0%} at {int(above):,}, against {of('cap5'):.0%} with "
        "at most 5 (the rule's limit was not searched)."
    )
    return points, chart(
        "fast",
        f"As fast as a data center: about {search['yes']:,} requests an hour for each of ten "
        "homes, with at most 5 at once",
        reading,
        "fast_busiest",
        "load",
        list(names),
        where={"part": "fast"},
        reference_lines=[{"y": NEEDED, "label": "Needed share"}],
    )


def pairs(records, groups, variable, words, part, say):
    """Charts 3 and 4: the same settings at half the limit and at the limit of each group.
    ``say``: the title and the reading, from the mean share of a setting at either load."""
    points, choices = [], []
    for homes, shares in groups.items():
        loads = {}
        for share, cases in shares.items():
            for key, (load, name) in cases.items():
                x = {"part": part, variable: words[key], "homes": int(homes)}
                points.append(point(records, f"at_{share}", x, name))
                loads[share] = load

        def of(key, share="limit", shares=shares):
            return records.mean(shares[share][key][1], "good_busiest")

        title, reading = say(of, loads)
        choices.append(
            {
                "where": {"part": part, "homes": int(homes)},
                "title": f"{homes} homes: {title}",
                "reading": reading,
                "series": ["at_half", "at_limit"],
            }
        )
    return points, chart(
        part.replace(" ", "-"),
        choices[0]["title"],
        choices[0]["reading"],
        "good_busiest",
        variable,
        ["at_half", "at_limit"],
        x_scale="category",
        where=choices[0]["where"],
        choose=choices,
        reference_lines=[{"y": NEEDED, "label": "Needed share"}],
    )


def habits_words(of, loads):
    # What the title and the second sentence say.
    assert of("base") >= NEEDED > of("evening35") + 0.3
    assert abs(of("cut50") - of("evening35")) < 0.1
    return (
        "what hurts is homes off in the busiest hours",
        f"Higher is better. At the limit of {loads['limit']:,} requests an hour for each home, "
        f"80% on gives {pct(of('base'))}, only 35% on in the busy hours {pct(of('evening35'))}, "
        f"and still {pct(of('evening35', 'half'))} at half that load.",
    )


def finding_words(of, loads):
    """Whether asking a few homes does as well as the central list."""
    central, few, once = of("central"), of("ask3_twice"), of("ask3_once")
    assert central - few < 0.015 and few >= NEEDED  # what the titles say
    reading = (
        f"Higher is better. At the limit of {loads['limit']:,} requests an hour for each home, a "
        f"request that asks 3 homes, and 3 more if none has room, gives {few:.1%}, a central list "
        f"{central:.1%}. "
    )
    if central - few < 0.005:
        title = "each request can ask 3 homes instead of using a central list"
    else:
        points = round(100 * (central - few))
        title = f"asking 3 homes twice loses about {points} point to a central list"
        # Said below of the one try; its interval reaches both sides of the line.
        assert abs(once - NEEDED) < 0.01
        reading += f"The second try matters: one try gives {once:.1%}, too close to 95% to tell. "
    return title, reading + f"Asking 1 home once gives {of('ask1_once'):.1%}."


def price_note():
    """What the two lines stand for."""
    return (
        f"DeepInfra, for the model in 8 bits (our runs use the 4-bit file). Price per million "
        f"answer tokens, with the prompts that come with them: {PROMPT_TOKENS:,.0f} prompt and "
        f"{ANSWER_TOKENS:,.0f} answer tokens per request on average, as simulated. {WHY_HIGHER} "
        "A price covers hardware, electricity and margin; the points are electricity only, for "
        "reading the prompts and for writing the answers."
    )


def cost_chart(records, full):
    """Chart 5: what an answer costs in electricity."""
    points, choices = [], []
    cheaper = API[0][0]
    for equipment, word in EQUIPMENT.items():
        limit = full["limits"][f"{equipment}-h10"]
        loads = cost_loads(full, equipment)
        for load, name in loads.items():
            for kind in ("usd_added", "usd_with_idle"):
                x = {"part": "cost", "load": int(load), "equipment": word}
                points.append(point(records, kind, x, name, rename={"usd": kind}))
        top = limit["yes"]
        added = starts_at(records, loads, top, "usd_added", cheaper)
        idle = starts_at(records, loads, top, "usd_with_idle", cheaper)
        dearer = starts_at(records, loads, top, "usd_with_idle", API[1][0])
        if top is None:
            result = "no load tried is good enough"
            reading = "Lower is better. No load tried answers 95% of the busiest hour well enough."
        else:
            assert added is not None and added[1]  # "at every load tried" below
            if idle is None:
                result = (
                    "with the idle power, never cheaper than the cheapest API while good enough"
                )
            elif idle[1]:
                result = (
                    "cheaper than the cheapest API at every load tried, even with the idle power"
                )
            else:
                result = (
                    f"cheaper than the cheapest API from about {idle[0]:,} requests an hour, even with "
                    "the idle power"
                )
            reading = (
                "Lower is better. Counting only what answering adds, it costs less than both "
                "prices at every load tried."
            )
            if dearer is not None and not dearer[1]:
                reading += (
                    " With the idle power it is below the dearer price from about "
                    f"{dearer[0]:,} requests an hour."
                )
            reading += f" Above about {top:,} the homes are no longer good enough."
        shown = ["usd_added", "usd_with_idle"]
        if equipment == "mac_tb5":
            for load, name in full["limits"]["alone-always"]["loads"].items():
                x = {"part": "cost", "load": int(load), "equipment": word}
                points.append(point(records, "usd_alone", x, name, rename={"usd": "usd_with_idle"}))
            shown.append("usd_alone")
        choices.append(
            {
                "where": {"part": "cost", "equipment": word},
                "title": f"{EQUIPMENT_LONG[equipment]}, ten homes: {result}",
                "reading": reading,
                "series": shown,
            }
        )
    note = price_note()
    return points, chart(
        "cost",
        choices[0]["title"],
        choices[0]["reading"],
        "usd",
        "load",
        ["usd_added", "usd_with_idle", "usd_alone"],
        x_scale="log",
        where=choices[0]["where"],
        choose=choices,
        reference_lines=[
            {"y": price, "label": label, "note": note, "sources": sources}
            for price, label, sources in API
        ],
    )


def series_entry(key, label, role="candidate"):
    return {"key": key, "label": label, "role": role}


def build(runs_dir):
    full = json.loads((runs_dir / "studies" / R.STUDY / "full.json").read_text())
    records = Records(runs_dir, full)
    parts = [
        limit_charts(records, full),
        cap_chart(records, full),
        fast_chart(records, full),
        pairs(
            records,
            full["habits"],
            "habit",
            HABITS,
            "habits",
            habits_words,
        ),
        pairs(
            records,
            full["finding"],
            "method",
            METHODS,
            "finding",
            finding_words,
        ),
        H.chart(runs_dir),
        G.chart(full["limits"]["mac_tb5-h10"]["yes"]),
        cost_chart(records, full),
    ]
    together, gaps = A.charts(runs_dir)
    # The headline of the earlier chart stands beside the new one: say first what it leaves out.
    [first] = [c for _, c in parts if c["id"] == "limit"]
    left_out = "Here homes are on 80% of the time and have no other problem."
    for choice in first["choose"]:
        choice["reading"] = f"{left_out} {choice['reading']}"
    # Why the same homes get another figure in the first chart of all problems.
    ten = first["choose"][0]
    limit = full["limits"]["mac_tb5-h10"]
    low, high = limit["yes"], limit["no"]
    shares = [records.mean(limit["loads"][str(n)], "good_busiest") for n in (low, high)]
    for n in sorted(n for n in map(int, limit["loads"]) if low < n < high):
        share = records.mean(limit["loads"][str(n)], "good_busiest")
        if share < NEEDED:
            high, shares[1] = n, share
            break
        low, shares[0] = n, share
    crossing = low + (high - low) * (shares[0] - NEEDED) / (shares[0] - shares[1])
    other = A.Cases().upper("single", "r7")
    assert limit["yes"] < crossing < other
    ten["reading"] += (
        f" The first chart gives {other:.0f} for such homes, not {limit['yes']}: it reads the "
        f"limit where the share crosses 95% (here about {crossing:.0f}), not at the highest load "
        "tried that is surely above it. Its homes also ask and take requests by other rules, "
        "which gives the rest."
    )
    first["reading"] = ten["reading"]
    # Read alone, the titles of the earlier charts would pass for what the homes can do.
    for part in ("limit", "fast", "reachable"):
        [earlier] = [c for _, c in parts if c["id"] == part]
        for entry in [earlier, *(earlier.get("choose") or [])]:
            entry["title"] = (
                f"Without the other problems, {entry['title'][0].lower()}" + (entry["title"][1:])
            )
    parts = together + parts
    series = [series_entry(k, label, role) for k, (_, label, role) in LIMIT_SERIES.items()]
    series += [series_entry(k, CAP_LABELS[k]) for k in full["caps"]]
    series.append(series_entry("at_half", "At half the limit"))
    series.append(series_entry("at_limit", "At the limit"))
    series.append(series_entry("usd_added", "Only what answering adds"))
    series.append(series_entry("usd_with_idle", "With the idle power"))
    series.append(series_entry("usd_alone", "One home alone, always on, with idle", "control"))
    series += G.SERIES + H.SERIES + A.SERIES
    return {
        "schema_version": 1,
        "id": "r7-homes",
        "status": "final",
        "title": "Homes that pass whole requests to each other",
        "question": "How many homes, and how much use, does it take to be as good as an API?",
        "question_ids": ["R7"],
        "synthetic_hardware": False,
        "hardware_basis": {
            "kind": "public_benchmarks",
            "note": "Device speeds are worked out from published llama.cpp benchmarks and "
            "specifications. Usable memory, the delay of the links, power under load and the "
            "speed of loading the model are assumed. None of it was measured by us.",
            "devices": ["mac_m5pro_64", "strix_128"],
        },
        "sample_unit": "independent simulated runs of 2 to 8 days, each with its own requests "
        "and its own switching on and off (a point says how many days); in the chart of the real "
        "program, 200 runs of ten minutes with the same requests, next to one run of the program",
        "simulation": {
            "name": "Request-level simulation",
            "note": "Each home is simulated as one server, request by request. Its times to read "
            "a prompt and to write a token, by the number of requests in progress, come from runs "
            "of this project's engine. Homes switching off, waiting and finding a home are "
            "simulated too.",
        },
        "provenance": {
            "command": "uv run python experiments/homes_full.py && "
            "uv run python experiments/homes_study.py",
            "code_sha256": full["code_sha256"],
            "files_sha256": full["files_sha256"]
            | {
                name: hashlib.sha256((ROOT / "experiments" / name).read_bytes()).hexdigest()
                for name in ("homes_study.py", "homes_cases.json")
            },
            "home_times": "experiments/home_times.json was made with the engine at commit "
            "96c7d79; the source checksum in it differs from today's. Of the sources only the web "
            "service differs from that commit, and three of its runs made again give the same "
            "times.",
            "reachable_homes": {
                "command": "uv run python experiments/homes_helpers.py",
                "code_sha256": H.saved()["code_sha256"],
                "files_sha256": {
                    name: hashlib.sha256((ROOT / "experiments" / name).read_bytes()).hexdigest()
                    for name in H.FILES
                },
            },
            "all_problems": {
                "command": "uv run python experiments/homes_all.py levels single added "
                "remedies groups small",
                # of the code that made the records of "levels"; "replay" says what later code
                # gives for them.
                "code_sha256": A.saved("levels")["code_sha256"],
                "replay": A.saved("replay"),
                # The other parts were run again or later with the newer code. Where one of them
                # reads a record of the earlier code, the file is a copy; "replay" covers these.
                "code_sha256_other_parts": {
                    part: A.saved(part)["code_sha256"]
                    for part in ("single", "added", "remedies", "groups", "small")
                },
                "files_sha256": {
                    name: hashlib.sha256((ROOT / "experiments" / name).read_bytes()).hexdigest()
                    for name in A.FILES
                },
            },
            "program_comparison": {
                "command": "uv run python experiments/homes_compare.py FOLDER_WITH_THE_RUNS",
                "files_sha256": {
                    name: hashlib.sha256((ROOT / "experiments" / name).read_bytes()).hexdigest()
                    for name in G.FILES
                },
            },
            "first_seed": full["first_seed"],
            "source_revision": full["source_revision"],
            "source_dirty": full["source_dirty"],
        },
        "variables": [
            {"key": "part", "label": "Part of the study"},
            {"key": "load", "label": "Requests an hour for each home, average over the day"},
            {"key": "equipment", "label": "Computers of a home"},
            {"key": "homes", "label": "Number of homes"},
            {"key": "habit", "label": "Habit of the homes"},
            {"key": "method", "label": "How a free home is found"},
            {"key": "list", "label": "What happens in the run"},
            H.VARIABLE,
            *A.VARIABLES,
        ],
        "metrics": [
            {"key": k, "label": label, "unit": unit, "better": better, "definition": text}
            for k, (label, unit, better, text) in METRICS.items()
        ]
        + [G.METRIC, A.METRIC],
        "series": series,
        "primary_baseline": "alone_on",
        "thresholds": [],
        "threshold_statistic": "p95",
        "fixed": [
            {"label": "Model", "value": "Qwen3-235B-A22B, 4-bit; every home holds all of it"},
            {
                "label": "Homes switch off",
                "value": "each on its own, on 80% of the time (other shares where a chart says "
                "so), 4 h at a time on average; in the chart of the real program all are on, except "
                "the three that a row names",
            },
            {
                "label": "Requests",
                "value": "lengths and hours of the day from a public trace (BurstGPT), 231 days, "
                "weekends included; one setting uses a flatter day; in the chart of the real program "
                "a fixed rate, with lengths from the same trace",
            },
            {"label": "A person", "value": "asks 30 times a day"},
            {
                "label": "A request gives up",
                "value": "after 22 s, or earlier where the number of tries is limited",
            },
        ],
        "assumptions": [
            "Each home is one server. Every request in progress there gets one token in each "
            "step; reading a new prompt stops the answers of that home while it lasts.",
            "The time of a step depends only on the number of requests in progress. It is taken "
            "from engine runs with 1,250 tokens of context; 500 or 3,000 tokens changed it by "
            "about 5%. Times to read prompts longer than 8,000 tokens are extrapolated.",
            "Requests arrive independently of each other, at random moments (a Poisson process), "
            "at a rate that follows the hour of the day; each draws its prompt and answer length "
            "from the trace, independently of the others. In the chart of the real program the "
            "rate is fixed and all requests come from people without computers.",
            "A home alone that is 'always on' is simulated as on all the time.",
            "The curve of the hours is the average over all days of a public GPT service on "
            "Azure with over 3,000 users. It is not a record of people at home.",
            "In a group each household sends 30 requests a day itself, also while its own "
            "computers are off, and all other requests come from people without computers. A "
            "home alone sends all of its requests itself. A request answered by another home "
            "takes 60 ms longer. Where a home is found without a central list, or from an old "
            "list, each round of asking takes another 60 ms.",
            "The flatter curve used as a check is the average hour of the day, in UTC, of one "
            "week of conversation requests of Microsoft's services (Azure LLM inference trace "
            "2024, CC BY 4.0, arXiv 2408.00741). Its busiest hour has 1.3 times the average, "
            "against 2.4 for the main curve.",
            "The rule for requests at once: a home takes one more only while the speed it "
            "expects with it (from its step times, less the share of about the last minute spent "
            "reading prompts) is at least 6 (or 19) tokens/s. These margins over 5 and 16 were "
            "chosen on trial runs.",
            "A home takes at most 24 requests at once over Thunderbolt 5, 6 over Ethernet and 3 "
            "with two Strix Halo (16, 4 and 2 with slower devices). At the limit of ten homes, "
            "16 at once did a little better than 24 over Thunderbolt 5, so the limits found with "
            "24 may be a little low.",
            "A home that comes back reads the model for about 12 s (Mac mini) or 24 s (Strix "
            "Halo) before it answers; the 3 GB/s behind this is assumed.",
            "A home that switches off loses what it is writing; the answer starts again "
            "elsewhere and does not give up any more.",
            H.ASSUMPTION,
            *A.ASSUMPTIONS,
        ],
        "limitations": [
            "No figure here was measured with a model on real home computers. We found no program "
            "by others that does this; our own small one, which passes requests between ten "
            "homes, was run on one computer with a stand-in that answers with the times of the "
            "simulation instead of a model.",
            "A limit is a step: the highest load tried that meets 95% and the lowest that does "
            "not, about 8 to 16% apart, judged by a 95% interval from resampling the runs. Some "
            "loads lie very close to the line: with another usual interval (Student's t), 3 homes "
            "at 220 requests an hour, and 16 tokens/s with at most 5 at once at 200, could not be "
            "told either way.",
            "Requests that come in bursts are simulated only in the charts of all problems "
            "together; conversations are not.",
            "Privacy is not covered: the home that answers can read the request.",
            "Not simulated: memory limits for long requests, permanent failures, homes that join "
            "or leave for good (apart from the three that stay off in the chart of the real "
            "program), payment or fairness between homes, and the batching scheduler of a real "
            "program.",
            "Outside the charts of all problems together, the connection between homes is taken "
            "to be set up. A passed request takes 60 ms "
            "longer, and without a central list each round of asking takes 60 ms. How homes "
            "behind home routers reach each other is simulated only as far as the chart of homes "
            "that can be reached from outside says: passing data through a home costs no time "
            "or computing there, and another reachable home takes over at once. Neither quite "
            "held in our test with simulated home routers: at 60 ms between homes, passing "
            "through added 0.36 s before the first text, and when the reachable home in use "
            "was lost, some answers stood still for 6 s and were then started again. Nothing was "
            "measured between real homes.",
            "Hardware cost is not included.",
            *A.limitations(A.Cases()),
        ],
        "charts": [c for _, c in parts],
        "gaps": gaps,
        "links": [],
        "points": [p for points, _ in parts for p in points],
        "predictions": [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/results/r7-homes")
    args = parser.parse_args()
    study = build(args.runs_dir.resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "study.json"
    target.write_text(json.dumps(study, separators=(",", ":")) + "\n")
    print(target, f"{target.stat().st_size / 1e6:.2f} MB, {len(study['points'])} points")


if __name__ == "__main__":
    main()
