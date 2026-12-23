"""Says under charts of R2, Q4 and R5 that rest on several batches that today's programs do not
run them.

    uv run python experiments/note_several_batches.py

The sentence stands where a reader meets such a chart first: under the charts of a question
that are shown at once, and under the first one under "More evidence" (the lists of
experiments/studies.py), not under the rest. A chart rests on several batches if a point that
it draws comes from a run, or a recorded load, with two or more batches in progress at once.
Only readings change; no figure does. A study that is built again loses the sentence, so run
this after its builder.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import studies  # noqa: E402

QUESTIONS = ("R2", "Q4", "R5")
SENTENCE = (
    "These runs keep several batches on their way at the same time. llama.cpp and MLX run one "
    "batch at a time, so they do not reach these figures; vLLM is built for it, but we did not "
    "try it."
)
# The words of an earlier version, which a study noted then still holds.
EARLIER = SENTENCE.replace("it, but we did not try it.", "it but was not tried.")
COMMAND = "uv run python experiments/note_several_batches.py"


def wanted(results):
    """{study: charts} that are shown at once, and the first further one, of each question."""
    available = {path.parent.name for path in results.glob("*/study.json")}
    out = {}
    for question in studies.index(available, "final")["questions"]:
        if question["id"] not in QUESTIONS:
            continue
        further = [entry for entry in question["evidence"] if not entry["main"]]
        shown = [entry for entry in question["evidence"] if entry["main"]] + further[:1]
        for entry in shown:
            out.setdefault(entry["study"], []).append(entry["chart"])
    return out


def most_batches(study, chart, choice):
    """The most batches in progress at once behind the points of one chart, or of one choice."""
    where = {**chart.get("where", {}), **choice.get("where", {})}
    series = choice.get("series") or chart.get("series")
    most = 0
    for point in study["points"]:
        if series and point["series"] not in series:
            continue
        if any(point["x"].get(key) != value for key, value in where.items()):
            continue
        for run in point["runs"] or [point.get("load") or {}]:
            most = max(most, run.get("requests_in_flight") or 0)
    return most


def with_sentence(reading):
    reading = reading.replace(EARLIER, SENTENCE)
    return reading if SENTENCE in reading else f"{reading} {SENTENCE}".strip()


def note(study, charts):
    """Adds the sentence under those of ``charts`` that rest on several batches; their ids."""
    found = []
    for chart in study["charts"]:
        if chart["id"] not in charts:
            continue
        choices = chart.get("choose")
        if not choices:
            if most_batches(study, chart, {}) > 1:
                chart["reading"] = with_sentence(chart.get("reading", ""))
                found.append(chart["id"])
            continue
        for choice in choices:
            if choice.get("missing") or most_batches(study, chart, choice) < 2:
                continue
            choice["reading"] = with_sentence(choice.get("reading") or chart.get("reading", ""))
            if chart["id"] not in found:
                found.append(chart["id"])
    study["provenance"]["note_on_batches"] = COMMAND
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "experiments" / "results")
    args = parser.parse_args()
    for name, charts in wanted(args.results_dir).items():
        path = args.results_dir / name / "study.json"
        study = json.loads(path.read_text())
        found = note(study, charts)
        if found:
            path.write_text(json.dumps(study, indent=1) + "\n")
        print(f"{name}: {', '.join(found) or 'none'} of the listed {', '.join(charts)}")


if __name__ == "__main__":
    main()
