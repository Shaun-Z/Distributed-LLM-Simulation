"""The study "r6-homes-share": how long one answer takes if the request goes whole to another
home, against one model split over the homes.

    uv run python experiments/homes_share_study.py

A calculation, not a simulator run: the numbers come from theorist's
docs/theory/whole_requests.json (made by docs/theory/whole_requests.py, predictions.md 19.6),
except speeds of one request, taken from the home study results/r6-home/study.json so that both
studies show the same. It only arranges the values for the page. How many users homes that pass
requests on can serve is in the study r7-homes. It writes
results/r6-homes-share/study.json and, unless --no-index, results/index.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import real_studies  # noqa: E402
from experiments.run_study import summarize, write_index  # noqa: E402

STUDY = "r6-homes-share"
SOURCE = ROOT / "docs" / "theory" / "whole_requests.json"
HOME_STUDY = ROOT / "experiments" / "results" / "r6-home" / "study.json"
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
}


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


def charts(data, points, speeds, same_way):
    whole = values(points, "whole_mac", "answer_s")
    split = values(points, "split_mac", "answer_s")
    other = values(points, "whole_strix", "answer_s")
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
    ]


# The same way of sharing in the home study, whose color a series takes.
LIKE = {
    "whole_mac": "tensor_mlx",
    "split_mac": "layers_mlx",
    "whole_strix": "layers_llamacpp_pc",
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


def build(data, speeds, same_way, provenance):
    points = answer_points(data)
    fact = real_studies.fact
    return {
        "schema_version": 1,
        "id": STUDY,
        "status": "final",
        "status_note": "A calculation; no simulator runs stand behind these values.",
        "title": "A whole request passed to another home",
        "question": "Is it better to send a whole request to another home than to split the "
        "model over the homes?",
        "question_ids": ["R7"],
        "synthetic_hardware": False,
        "hardware_basis": real_studies.basis(["mac_m5pro_64", "strix_128"]),
        "sample_unit": "calculated values",
        "provenance": provenance,
        "variables": [
            {"key": "shows", "label": "What is shown", "unit": ""},
            {"key": "delay", "label": "Delay between homes, one way", "unit": "ms"},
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
        ],
        "series": series_entries(),
        "primary_baseline": "split_mac",
        "thresholds": [],
        "threshold_statistic": "p95",
        "fixed": [
            fact("Model", "Qwen3-235B-A22B, 4-bit (Q4_K_M)"),
            fact("Prompt", data["prompt_tokens"], "tokens"),
            fact("Answer", data["answer_tokens"], "tokens"),
            fact("Upload of each home", "100", "Mbit/s"),
        ],
        "assumptions": [
            "The connection between homes is already set up, and tokens are sent without waiting "
            "for each to be acknowledged.",
            "The device speeds are those of the home study: worked out from published "
            "benchmarks, and for slower devices everything that computes is 1.5 times as slow.",
        ],
        "limitations": [
            "The home that answers sees the prompt and writes the answer; no way to keep them "
            "private was looked at.",
            "Nothing was run, and no program was tried that passes requests between homes in this "
            "study's sense.",
        ],
        "charts": charts(data, points, speeds, same_way),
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
    }
    # The commit that holds the file as it is, if one does.
    if not git("status", "--porcelain", "--", str(SOURCE)):
        provenance["source_revision"] = git("log", "-1", "--format=%H", "--", str(SOURCE))
    home_study = json.loads(HOME_STUDY.read_text())
    speeds, same_way = speed_range(home_study), speeds_with_layers(home_study)
    study = build(json.loads(text), speeds, same_way, provenance)
    target = args.results_dir / STUDY / "study.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(study, indent=1) + "\n")
    if not args.no_index:
        write_index(args.results_dir.resolve())
    print(f"{target}: {len(study['points'])} points")


if __name__ == "__main__":
    main()
