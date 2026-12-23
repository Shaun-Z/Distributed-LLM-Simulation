"""The study "r6-homes-share": homes that each hold the whole model and pass whole requests to
one another, against one model split over the homes.

    uv run python experiments/homes_share_study.py

A calculation, not a simulator run: the numbers come from theorist's
docs/theory/whole_requests.json (made by docs/theory/whole_requests.py, predictions.md 19.6),
except speeds of one request, taken from the home study results/r6-home/study.json so that both
studies show the same, and, by the functions of whole_requests.py, the users who ask 30 times a
day where the homes' own requests peak too and the waits. It otherwise only arranges the
values for the page. It writes
results/r6-homes-share/study.json and, unless --no-index, results/index.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs" / "theory"))

import whole_requests as formulas  # noqa: E402

from experiments import real_studies  # noqa: E402
from experiments.run_study import summarize, write_index  # noqa: E402

STUDY = "r6-homes-share"
SOURCE = ROOT / "docs" / "theory" / "whole_requests.json"
OFF_SOURCE = ROOT / "docs" / "theory" / "homes_off.json"  # homes that switch off
HOME_STUDY = ROOT / "experiments" / "results" / "r6-home" / "study.json"
HOMES = 10
OWN_SHARE, LATER_S = 0.05, 5  # as whole_requests.py: own use of a home, accepted mean wait
ON_HOURS = 4  # how long a home stays on at a time, in the line where nobody leaves
BY_TIME_ON = "outside users by time switched on"
NOT_COUNTED = (
    "Not counted: the home that answers can read the request, computers can be switched off "
    "during an answer, and a free home has to be found first."
)

SERIES = {
    # key: (label, role, devices, definition)
    "whole_mac": (
        "Each home has 4 Mac mini and answers whole requests",
        "candidate",
        ["mac_m5pro_64"],
        "Every home holds the whole model on four Mac mini M5 Pro 64 GB that all work on every "
        "layer over Thunderbolt 5 with direct memory access. A request goes to a free home, "
        "which answers all of it.",
    ),
    "split_mac": (
        "4 Mac mini in 4 homes, the model split between them",
        "baseline",
        ["mac_m5pro_64"],
        "The same four computers, one in each home, each holding its share of the layers, "
        "with 100 Mbit/s upload. Every token passes through all four homes. The program is "
        "assumed to add no more delay than MLX does; with llama.cpp an answer would take "
        "about 6 s longer. Across the homes each runs some of the layers, the better way "
        "there; all of them working on every layer would take many times longer.",
    ),
    "whole_strix": (
        "Each home has 2 Strix Halo and answers whole requests",
        "candidate",
        ["strix_128"],
        "Every home holds the whole model on two Strix Halo 128 GB, each running half of the "
        "layers with llama.cpp over USB4.",
    ),
    "whole_leave": (
        "A request that finds no free home goes elsewhere after 22 s",
        "candidate",
        ["mac_m5pro_64"],
        "Homes with 4 Mac mini that answer whole requests and switch off now and then. A "
        "request that is not taken up within 22 s is sent somewhere else, for example to an "
        "API.",
    ),
    "whole_stay": (
        "Everybody waits until a home is free (homes on for 4 h at a time)",
        "control",
        ["mac_m5pro_64"],
        "The same homes, on for 4 hours at a time on average, when every request waits until a "
        "home is free.",
    ),
}
WAYS_OF_ASKING = ("Spread over the day", "All within 6 hours", "30 a day, within 6 hours")


def point(series, x, key, value, slow, **more):
    """A calculated point, with its value for devices 1.5 times as slow."""
    return {
        "series": series,
        "x": x,
        "n_runs": 0,
        "n_success": 0,
        "n_failed": 0,
        "stochastic": False,
        "basis": "calculated",
        "metrics": {key: summarize_one(value)},
        "runs": [],
        "also": [
            {
                "key": "slower_devices",
                "basis": "calculated",
                "metrics": {key: summarize_one(slow)},
                "runs": [],
            }
        ],
        **more,
    }


def summarize_one(value):
    return {**summarize([value]), "n": 0}


def answer_points(data):
    points = []
    for delay in (10, 30, 100):
        x = {"shows": "one answer", "delay": delay}
        for series, setup in (("whole_mac", "mac"), ("whole_strix", "strix")):
            main, slow = data["setups"][setup]["answer_from_another_home_s"][str(delay)]
            points.append(point(series, x, "answer_s", main, slow))
        main, slow = data["split_over_4_homes_s"][str(delay)]
        points.append(point("split_mac", x, "answer_s", main, slow))
    return points


def light_users_and_wait(setup, slow, expected):
    """(users who ask DAILY times a day if the homes' own requests come in the peak hours too,
    wait in seconds that 95 of 100 requests do not exceed) by theorist's functions; their
    value with the own requests spread over the day has to be the one in the file."""
    alone = formulas.answer_s(setup, slow)
    busy = formulas.guests(setup, HOMES, slow)[1]
    one = formulas.DAILY / formulas.PEAK_H * alone / 3600

    def users(own_homes_busy):
        return max(0, math.floor((busy * HOMES - own_homes_busy) / one))

    assert users(formulas.OWN * HOMES) == expected, (setup, slow, users(formulas.OWN * HOMES))
    peak = formulas.OWN * 24 / formulas.PEAK_H * HOMES
    return users(peak), formulas.wait(HOMES, busy, alone)[2]


def guest_points(data):
    """Outside users of HOMES homes, for each way of asking."""
    points = []
    for series, setup in (("whole_mac", "mac"), ("whole_strix", "strix")):
        found = data["setups"][setup]
        spread = {
            (g["slow"] > 1, g["together"]): g["users"]
            for g in found["guests"]
            if g["homes"] == HOMES
        }
        peak = {p["slow"] > 1: p for p in found["guests_in_peak_hours"] if p["homes"] == HOMES}
        asks = f"each asks {peak[False]['requests_per_day']:.0f} a day"
        light = f"each asks {peak[False]['light_user_requests_per_day']} a day"
        others = (
            # (main, slower devices, what each asks, (label, main, slower) of another case)
            (
                spread[False, False],
                spread[True, False],
                asks,
                ("homes answer several requests at once", spread[False, True], spread[True, True]),
            ),
            (
                peak[False]["users"],
                peak[True]["users"],
                asks,
                (
                    "the homes' own requests come in these hours too",
                    peak[False]["users_if_homes_peak_too"],
                    peak[True]["users_if_homes_peak_too"],
                ),
            ),
            (
                peak[False]["light_users"],
                peak[True]["light_users"],
                light,
                (
                    "the homes' own requests come in these hours too",
                    *(
                        light_users_and_wait(setup, slow, peak[slow > 1]["light_users"])[0]
                        for slow in (1.0, formulas.H.SLOW)
                    ),
                ),
            ),
        )
        for way, (main, slow, name, other) in zip(WAYS_OF_ASKING, others, strict=True):
            # "As much as one home" is another user for each kind of home, so only the Mac
            # mini show those; the two kinds stand side by side with 30 requests a day.
            if setup == "strix" and way != WAYS_OF_ASKING[-1]:
                continue
            x = {"shows": "outside users", "asking": way}
            made = point(series, x, "outside_users", main, slow, setting_name=name)
            if other:
                label, value, _ = other
                made["other_settings"] = [
                    {
                        "label": label,
                        "basis": "calculated",
                        "metrics": {"outside_users": summarize_one(value)},
                        "runs": [],
                    }
                ]
            points.append(made)
    return points


def time_on_points(off, data):
    """Outside users of HOMES homes by the share of the time a home is on. ``off``: theorist's
    homes_off.json. With every home always on and nobody leaving, nothing switches off: the
    value is that of whole_requests.json."""
    main, slow = off["speeds"]
    assert (main["slow"], slow["slow"]) == (1.0, formulas.H.SLOW)

    def leaving(found):
        return {x["on"]: x["users"] for x in found["whole"] if x["homes"] == HOMES}

    def staying(found):
        by_on = {
            x["on"]: x["users"]
            for x in found["patient"]
            if (x["homes"], x["hours"]) == (HOMES, ON_HOURS)
        }
        (always,) = [
            g["users"]
            for g in data["setups"]["mac"]["guests"]
            if (g["homes"], g["together"], g["slow"] > 1) == (HOMES, False, found["slow"] > 1)
        ]
        return by_on | {1.0: always}

    points = []
    for series, read in (("whole_leave", leaving), ("whole_stay", staying)):
        ours, others = read(main), read(slow)
        for on, users in sorted(ours.items()):
            x = {"shows": BY_TIME_ON, "on": round(100 * on)}
            points.append(point(series, x, "outside_users", users, others[on]))
    return points


def time_on_chart(off, points):
    at = {
        (p["series"], p["x"]["on"]): p["metrics"]["outside_users"]["p50"]
        for p in points
        if p["x"]["shows"] == BY_TIME_ON
    }
    # Of each line of the chart: how much lower its numbers are with slower devices, at most.
    lower = {
        series: max(
            p["metrics"]["outside_users"]["p50"] - p["also"][0]["metrics"]["outside_users"]["p50"]
            for p in points
            if p["x"]["shows"] == BY_TIME_ON and p["series"] == series
        )
        for series in ("whole_leave", "whole_stay")
    }
    main = off["speeds"][0]
    split = {x["on"]: x for x in main["split"]}[0.8]
    worst, always = (
        next(x["users"] for x in main["evening"] if x["homes"] == HOMES and x["pattern"] == pattern)
        for pattern in ("off when outside users ask", "always on")
    )
    return {
        "id": "time-on",
        "kind": "line",
        "title": f"Ten homes that are switched on 80% of the time serve "
        f"{at['whole_leave', 80]:.0f} outside users instead of {at['whole_leave', 100]:.0f}",
        "reading": "Higher is better. Each home has 4 Mac mini; an outside user asks as much "
        "as one home does. The title is for requests that go elsewhere if no home is free "
        f"after {off['give_up_s']:.0f} s. If everybody waits instead, homes on 80% of the time "
        f"serve {at['whole_stay', 80]:.0f} instead of {at['whole_stay', 100]:.0f}. A home that "
        "switches off drops its answer, which starts again in another home. At most "
        f"{off['most_missed']:.0%} of the requests may find no home within "
        f"{off['give_up_s']:.0f} s, whether they then leave or keep waiting, and the mean wait "
        f"is at most {LATER_S} s. With slower devices the numbers are up to "
        f"{lower['whole_leave']:.0f} lower where requests go elsewhere, and up to "
        f"{lower['whole_stay']:.0f} lower where everybody waits. "
        "A fixed group of four homes that split the model works "
        f"{split['works']:.0%} of the time when each home is on 80% of it; if any four of the "
        "ten could form a group, one would nearly always exist "
        f"({split['some_group_of_10']:.1%}). In the worst daily pattern calculated, homes on "
        "35% of the time when outside users ask and 95% otherwise, ten homes serve "
        f"{worst} users with 30 requests a day each, instead of {always} with homes that are "
        "always on. The shares of time on are based on measurements of volunteers' computers "
        "from 2006 to 2008, not of computers like these. A calculation: homes switch off "
        "independently of one another, a free home is known at once, and loading the model "
        "after switching on is not counted.",
        "metric": "outside_users",
        "x": "on",
        "x_scale": "linear",
        "y": None,
        "y_scale": "linear",
        "where": {"shows": BY_TIME_ON},
        "series": ["whole_leave", "whole_stay"],
    }


def values(points, series, key):
    return [
        p["metrics"][key]["p50"] for p in points if p["series"] == series and key in p["metrics"]
    ]


def speed_range(home_study):
    """Slowest and fastest speed of one request on the four Mac mini of this calculation, as
    the home study has it: with slower devices and at the ends of the link's published
    figures."""
    (point,) = [
        p
        for p in home_study["points"]
        if p["series"] == "tensor_mlx"
        and p["x"]["computers"].endswith("Mac mini M5 Pro 64 GB")
        and p["x"]["requests"] == "One request"
        and p["x"]["link"] == "Thunderbolt 5, direct memory access"
    ]
    speeds = [one["metrics"]["user_tokens_per_s"]["p50"] for one in (point, *point["also"])]
    return min(speeds), max(speeds)


def speeds_with_layers(home_study):
    """Tokens/s of one request with some layers on each computer and llama.cpp, the way the
    Strix Halo homes run: (four Mac mini, two Strix Halo), as the home study has them."""

    def speed(series, computers, link):
        (point,) = [
            p
            for p in home_study["points"]
            if p["series"] == series
            and p["x"]["computers"].endswith(computers)
            and p["x"]["requests"] == "One request"
            and p["x"]["link"] == link
        ]
        return point["metrics"]["user_tokens_per_s"]["p50"]

    return (
        speed("layers_llamacpp", "Mac mini M5 Pro 64 GB", "Thunderbolt 5, as a network"),
        speed("layers_llamacpp_pc", "Strix Halo 128 GB", "USB4 / Thunderbolt 4, as a network"),
    )


def held_on_four_gib():
    """What four computers that all work on every layer hold together: each keeps the input
    table and the output layer whole."""
    model = formulas.M.QWEN_235
    return (model.total_bytes() + 3 * (model.output_bytes + model.embedding_bytes)) / 2**30


def charts(data, off, points, speeds, same_way):
    mac, strix = data["setups"]["mac"], data["setups"]["strix"]
    whole = values(points, "whole_mac", "answer_s")
    split = values(points, "split_mac", "answer_s")
    other = values(points, "whole_strix", "answer_s")
    at = {
        (p["series"], p["x"]["asking"]): p["metrics"]["outside_users"]["p50"]
        for p in points
        if "asking" in p["x"]
    }
    spread, hours, light = WAYS_OF_ASKING
    peaking = {
        (p["series"], p["x"]["asking"]): o["metrics"]["outside_users"]["p50"]
        for p in points
        if "asking" in p["x"]
        for o in p.get("other_settings", [])
        if o["label"].endswith("in these hours too")
    }
    waits = {
        setup: light_users_and_wait(
            setup, 1.0, data["setups"][setup]["guests_in_peak_hours"][0]["light_users"]
        )[1]
        for setup in ("mac", "strix")
    }
    own = {"mac": data["setups"]["mac"]["guests_in_peak_hours"][0]["requests_per_day"]}
    return [
        {
            "id": "delay",
            "kind": "line",
            "title": f"A request sent whole to another home takes {min(whole):.0f} s for its "
            f"answer at any of these delays; split over four homes, the same answer takes "
            f"{min(split):.0f} to {max(split):.0f} s",
            "reading": f"Lower is better. One request with {data['prompt_tokens']} prompt tokens "
            f"and {data['answer_tokens']} answer tokens, no other request waiting. A whole "
            "request pays the delay once on the way out and once on the way back; the split "
            "model pays it four times for every token. The figures of the Mac mini "
            "rest on one published delay of their Thunderbolt cable: with slower devices "
            "and at the ends of the link's published figures, one request runs at "
            f"{speeds[0]:.1f} to {speeds[1]:.1f} tokens/s. Homes with two Strix Halo take "
            f"{min(other):.0f} s, mostly because of how they share the model: each of the two "
            "runs half of the layers with llama.cpp, while the four Mac mini all work on every "
            "layer with MLX. Shared as on the Strix Halo, the model would run at "
            f"{same_way[0]:.1f} tokens/s on the four Mac mini, against {same_way[1]:.1f} on two "
            "Strix Halo. No split over homes was worked out for the Strix Halo.",
            "metric": "answer_s",
            "x": "delay",
            "x_scale": "category",
            "y": None,
            "y_scale": "linear",
            "where": {"shows": "one answer"},
            "series": ["whole_mac", "split_mac", "whole_strix"],
        },
        {
            "id": "guests",
            "kind": "line",
            "title": f"Ten homes with 4 Mac mini each could also serve "
            f"{at['whole_mac', spread]:.0f} outside users who each ask as much as one home does "
            f"({own['mac']:.0f} requests a day), but only "
            f"{at['whole_mac', hours]:.0f} if all of them ask within 6 hours",
            "reading": "Higher is better. Each home's own requests keep its computers busy "
            f"{OWN_SHARE:.0%} of the time, and an outside request waits on average at most "
            f"{LATER_S} s longer than at a free home. A user who asks as much as one home sends "
            f"{own['mac']:.0f} requests a day. Every home must hold the whole model, on 4 Mac "
            f"mini M5 Pro 64 GB ({mac['price_usd']:,} USD with cables): {mac['model_gib']:.0f} "
            f"GiB of model ({held_on_four_gib():.1f} GiB as the four computers hold it, each "
            f"with the input table and the output layer whole), and {mac['context_gib_per_request']} GiB more for each request. Someone with "
            "one small computer cannot take part. The number for requests within 6 hours "
            "assumes that the homes' own requests are spread evenly over the day; it is "
            f"{peaking['whole_mac', hours]:.0f} if they all come in those hours too. At these "
            f"numbers about 5 in 100 requests wait longer than {waits['mac']:.0f} s. "
            + NOT_COUNTED,
            "metric": "outside_users",
            "x": "asking",
            "x_scale": "category",
            "y": None,
            "y_scale": "linear",
            "where": {"shows": "outside users"},
            "series": ["whole_mac"],
        },
        {
            "id": "guests-kinds",
            "kind": "line",
            "title": f"With users who ask 30 times a day, all within 6 hours, ten homes with 4 "
            f"Mac mini each serve {at['whole_mac', light]:.0f}, or "
            f"{peaking['whole_mac', light]:.0f} if the homes' own requests come in those hours "
            f"too; ten with 2 Strix Halo serve {at['whole_strix', light]:.0f}, or "
            f"{peaking['whole_strix', light]:.0f}",
            "reading": "Higher is better. Both kinds of home serve the same kind of user here. "
            f"Each home must own 4 Mac mini ({mac['price_usd']:,} USD) or 2 Strix Halo 128 GB "
            f"({strix['price_usd']:,} USD). The first number for each kind of home assumes that "
            "the homes' own requests are spread evenly over the day. At these numbers about 5 "
            f"in 100 requests wait longer than {waits['mac']:.0f} s with Mac mini homes and "
            f"{waits['strix']:.0f} s with Strix Halo homes. Own use, accepted wait and what "
            "is not counted are as in the chart of the Mac mini.",
            "metric": "outside_users",
            "x": "asking",
            "x_scale": "category",
            "y": None,
            "y_scale": "linear",
            "where": {"shows": "outside users", "asking": light},
            "series": ["whole_mac", "whole_strix"],
        },
        time_on_chart(off, points),
    ]


# The same way of sharing in the home study, whose color a series takes.
LIKE = {
    "whole_mac": "tensor_mlx",
    "split_mac": "layers_mlx",
    "whole_strix": "layers_llamacpp_pc",
    "whole_leave": "tensor_mlx",
    "whole_stay": "tensor_mlx",
}


def series_entries():
    return [
        {
            "key": key,
            "label": text,
            "role": role,
            "baseline_id": None,
            "devices": devices,
            "definition": definition,
            "like": LIKE[key],
        }
        | (
            {
                "assumed": "No program with a published delay this short was found that splits a "
                "model over homes this way."
            }
            if key == "split_mac"
            else {}
        )
        for key, (text, role, devices, definition) in SERIES.items()
    ]


def build(data, off, speeds, same_way, provenance):
    points = answer_points(data) + guest_points(data) + time_on_points(off, data)
    mac = data["setups"]["mac"]
    fact = real_studies.fact
    return {
        "schema_version": 1,
        "id": STUDY,
        "status": "final",
        "status_note": "A calculation; no simulator runs stand behind these values.",
        "title": "Whole requests passed between homes",
        "question": "Is it better to send a whole request to another home than to split the "
        "model over the homes?",
        "question_ids": ["R6"],
        "synthetic_hardware": False,
        "hardware_basis": real_studies.basis(["mac_m5pro_64", "strix_128"]),
        "sample_unit": "calculated values",
        "provenance": provenance,
        "variables": [
            {"key": "shows", "label": "What is shown", "unit": ""},
            {"key": "delay", "label": "Delay between homes, one way", "unit": "ms"},
            {"key": "asking", "label": "How outside users ask", "unit": ""},
            {"key": "on", "label": "Time that a home is switched on", "unit": "%"},
        ],
        "metrics": [
            {
                "key": "answer_s",
                "label": "Time for one answer",
                "unit": "s",
                "better": "lower",
                "definition": "From sending the request to the last answer token, with no other "
                "request waiting.",
            },
            {
                "key": "outside_users",
                "label": "Outside users that ten homes can serve",
                "unit": "users",
                "better": "higher",
                "definition": f"Users beyond the homes' own people whose requests are answered "
                f"with a mean wait at most {LATER_S} s longer than at a free home.",
            },
        ],
        "series": series_entries(),
        "primary_baseline": "split_mac",
        "thresholds": [],
        "threshold_statistic": "p95",
        "fixed": [
            fact("Model", "Qwen3-235B-A22B, 4-bit (Q4_K_M)"),
            fact("Prompt", data["prompt_tokens"], "tokens"),
            fact("Answer (mean where requests arrive at random)", data["answer_tokens"], "tokens"),
            fact("Upload of each home", "100", "Mbit/s"),
            fact("Homes in the chart of outside users", HOMES),
            fact("Own use of each home", f"{OWN_SHARE:.0%} of the time busy"),
            fact("Accepted extra mean wait", LATER_S, "s"),
            fact("Memory of each home's computers", "256", "GB"),
            fact(
                "Model in memory",
                mac["model_gib"],
                "GiB",
                note=f"Four Mac mini hold {held_on_four_gib():.1f} GiB together: each keeps the "
                "input table and the output layer whole.",
            ),
            fact("Each request in memory", mac["context_gib_per_request"], "GiB"),
        ],
        "assumptions": [
            "Requests arrive at random moments and their answers have random lengths; a free "
            "home is always found at once (queueing formulas, checked against small simulations).",
            "A home answers one request at a time unless said otherwise. With several at once, "
            "only their number counts, not how far each one is (an approximation, within 2 "
            "percent of a token-by-token simulation of one home).",
            "The connection between homes is already set up, and tokens are sent without waiting "
            "for each to be acknowledged.",
            "The device speeds are those of the home study: worked out from published "
            "benchmarks, and for slower devices everything that computes is 1.5 times as slow.",
        ],
        "limitations": [
            "The home that answers sees the prompt and writes the answer; no way to keep them "
            "private was looked at.",
            "Homes that fail are not calculated, and homes that switch off only in the chart of "
            "the time they are on. Neither is the time to find a free home, or how the owners "
            "would be paid.",
            "Nothing was run, and no program was tried that passes requests between homes in this "
            "study's sense.",
        ],
        "charts": charts(data, off, points, speeds, same_way),
        "gaps": [],
        "links": [],
        "points": points,
        "predictions": [],
    }


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "experiments/results")
    parser.add_argument("--no-index", action="store_true")
    args = parser.parse_args()
    text = SOURCE.read_bytes()
    provenance = {
        "command": "uv run python docs/theory/whole_requests.py --json "
        "docs/theory/whole_requests.json, then uv run python experiments/homes_share_study.py",
        "source_file": str(SOURCE.relative_to(ROOT)),
        "source_file_sha256": hashlib.sha256(text).hexdigest(),
        "speeds_of_one_request_file": str(HOME_STUDY.relative_to(ROOT)),
        "also_computed_with": "docs/theory/whole_requests.py",
        "homes_that_switch_off_file": str(OFF_SOURCE.relative_to(ROOT)),
        "homes_that_switch_off_file_sha256": hashlib.sha256(OFF_SOURCE.read_bytes()).hexdigest(),
    }
    # The commit that holds the file as it is, if one does.
    if not git("status", "--porcelain", "--", str(SOURCE)):
        provenance["source_revision"] = git("log", "-1", "--format=%H", "--", str(SOURCE))
    home_study = json.loads(HOME_STUDY.read_text())
    speeds, same_way = speed_range(home_study), speeds_with_layers(home_study)
    off = json.loads(OFF_SOURCE.read_text())
    study = build(json.loads(text), off, speeds, same_way, provenance)
    target = args.results_dir / STUDY / "study.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(study, indent=1) + "\n")
    if not args.no_index:
        write_index(args.results_dir.resolve())
    print(f"{target}: {len(study['points'])} points")


if __name__ == "__main__":
    main()
