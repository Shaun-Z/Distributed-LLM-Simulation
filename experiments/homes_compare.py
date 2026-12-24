"""What the program that passes requests between homes did, next to what was predicted.

    uv run python experiments/homes_compare.py FOLDER     # holds A/, B/, C/, D/, S/, C2/, D2/

Each of these folders is one run of `prototype/homes/measure.py run`, with requests.jsonl and
summary.json; C2 is list C a second time, D2 list D with the program that leaves homes that said
nothing out for a while (predictions-4.json; the others are in predictions-2.json). The figures are worked out by the same function as the prediction
(homes_predict.figures). One run of the program is one choice of the homes that were asked, so a
figure is to be seen next to the range that held 95% of the predicted choices; with this many
figures a few lie outside it by chance.

Writes experiments/homes_program/measured.json and, for each run, measured-<name>.jsonl with the
fields that the figures come from and the homes that were
asked and sent to.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import homes_predict as P  # noqa: E402

KEPT = ("id", "t", "answer", "left", "taken_by", "first_token_s", "last_token_s", "waited_s",
        "asks", "asks_in_vain", "restarts", "outcome")  # fmt: skip
# Counts that the program's own summary gives. All but the first must be nought for a run to stand.
CHECKS = (
    "restarted",
    "restarted without a home going off",
    "answers with a sign of life over 50 % late",
    "requests answered twice at once",
)
UNKNOWN = {"left": True, "restarts": 0, "asks": 0, "asks_in_vain": 0}
# name of a run that is not the name of its list of requests
LIST_OF_RUN = {"C2": "C", "D2": "D"}


def sent_to(row):
    """For each round, the homes the request was sent to, in order; the last one may have
    taken it."""
    tries = row.get("tries", [])
    out = [[int(name) for name, _ in t["refused"]] for t in tries]
    for answer in row.get("answers", []) if tries else []:
        k = max(i for i, t in enumerate(tries) if t["told"] <= answer["sent"] + 1e-3)
        out[k].append(int(answer["home"]))
    return out


def records(rows):
    """One record for each request; one without a record at the entry counts as not answered.
    "asked" and "sent_to": for each round, the homes that were asked and sent to."""
    return [
        {k: (UNKNOWN | row).get(k) for k in KEPT}
        | {"asked": [[int(n) for n in t["asked"]] for t in row.get("tries", [])]}
        | {"sent_to": sent_to(row)}
        for row in rows
    ]


def cut_short(found):
    """Requests said to be done of which not every token came."""
    return sum(
        not r["left"] and sum(a["chunks"] for a in r["answers"][-1:]) != r["answer"] for r in found
    )


def next_to(measured, predicted):
    """For each figure: what was measured, what was predicted, and whether it is in the range."""
    out = {}
    for key, value in measured.items():
        was = predicted[key]
        out[key] = {
            "measured": value,
            "predicted": was["mean"],
            "low": was["low"],
            "high": was["high"],
            "inside": was["low"] - 1e-9 <= value <= was["high"] + 1e-9,
        }
    return out


def reply_ages(rows, off, at):
    """Median and 95th percentile of the time from a question to the last reply, in ms, for
    rounds that asked a home that had gone off and for the others."""
    ages = {"asked no home that was off": [], "asked a home that was off": []}
    for row in rows:
        for t in row.get("tries", []):
            gone = t["t"] >= (at or 0) and off & {int(n) for n in t["asked"]}
            ages[f"asked {'a' if gone else 'no'} home that was off"].append(t["told"] - t["t"])
    return {
        key: {"rounds": len(v), "p50_ms": round(1000 * P.quantile(v, 0.5), 1),
              "p95_ms": round(1000 * P.quantile(v, 0.95), 1)}
        for key, v in ages.items() if v
    }  # fmt: skip


def what(name):
    """The list of requests of a run, and for how long silent homes were left out."""
    return LIST_OF_RUN.get(name, name), P.LEAVE_OUT_S if name == "D2" else None


def predictions():
    """What was predicted for each run."""
    out = json.loads((P.FOLDER / "predictions-2.json").read_text())["runs"]
    out["C2"] = out["C"]
    changed = P.FOLDER / "predictions-4.json"
    if changed.exists():
        out["D2"] = json.loads(changed.read_text())["runs"]["D"]
    return out


def compare(folder, predicted_of, into):
    out = {}
    for name, predicted in predicted_of.items():
        listed, _ = what(name)
        run = folder / name
        if not (run / "summary.json").exists():
            continue
        raw = (run / "requests.jsonl").read_text()
        rows = [json.loads(line) for line in raw.splitlines()]
        summary = json.loads((run / "summary.json").read_text())
        found = records(rows)
        assert [r["id"] for r in found] == [r["id"] for r in P.read_run(listed)["requests"]]
        out[name] = {
            "requests_jsonl_sha256": hashlib.sha256(raw.encode()).hexdigest(),
            "speed": summary["speed"],
            "off": summary["off"],
            "checks": {key: summary[key] for key in CHECKS}
            | {
                "places not given back": summary["places not given back"],
                "without a record at the entry": sum("left" not in row for row in rows),
                "done but cut short": cut_short([row for row in rows if "left" in row]),
            },
            "each token, made too late by": summary["each token, made too late by"],
            "processor_seconds": sum(summary["processor_seconds"].values()),
            "from_question_to_last_reply": reply_ages(
                rows, {event["home"] for event in predicted["off"]}, P.RUNS[listed][3]
            ),
            "figures": {
                part: next_to(P.figures(found, *window), predicted["figures"][part])
                for part, window in P.parts_of(listed).items()
            },
        }
        lines = "".join(json.dumps(r) + "\n" for r in found)
        (into / f"measured-{name}.jsonl").write_text(lines)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    out = {
        "command": f"uv run python experiments/homes_compare.py {args.folder}",
        "prediction_sha256": {
            saved.name: hashlib.sha256(saved.read_bytes()).hexdigest()
            for saved in sorted(P.FOLDER.glob("predictions-[24].json"))
        },
        "runs": compare(args.folder.resolve(), predictions(), P.FOLDER),
    }
    (P.FOLDER / "measured.json").write_text(json.dumps(out, indent=1) + "\n")
    for name, run in out["runs"].items():
        print(name, run["checks"])
        for part, found in run["figures"].items():
            for key, f in found.items():
                mark = "" if f["inside"] else "  <- outside"
                print(
                    f"  {part:6} {key:22} {f['measured']:9.3f}  predicted {f['predicted']:9.3f}"
                    f" [{f['low']:.3f}, {f['high']:.3f}]{mark}"
                )


if __name__ == "__main__":
    main()
