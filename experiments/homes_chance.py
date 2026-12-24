"""Are the measured figures that lie outside the predicted ranges more than chance, and does the
luck of which homes were asked explain them? The prediction itself is not changed.

    uv run python experiments/homes_chance.py chance     # homes_program/chance.json
    uv run python experiments/homes_chance.py replay     # homes_program/replay.json

"chance": many figures are compared and each run was made once. Many runs of the simulation show
how often its own figures lie that far out. A figure's p is the share of simulated values at
least as far to one side, doubled. The p "for all figures" is the share of simulated experiments
(one run of each list) in which at least one of all the figures is as extreme as this one, so
that looking at many figures at once is allowed for (Westfall and Young, smallest p).

"replay": the simulation asks, for each request and round, the homes that the program asked
(from measured-<run>.jsonl); in the second replay it also sends the request to the homes in the
order the program did, where these have room in the simulation. What is still different then
does not come from which homes were asked or taken.

Reads homes_program/measured.json and measured-<run>.jsonl (written by homes_compare.py).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import types
from bisect import bisect_left, bisect_right
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import homes_compare as C  # noqa: E402
from experiments import homes_predict as P  # noqa: E402
from experiments import homes_sim as S  # noqa: E402

DRAWS = 4000  # runs of the simulation for each list
BLOCK = 100  # of them in one task
REPLAYS = 200
NOISE = 1e-9


def measured():
    return json.loads((P.FOLDER / "measured.json").read_text())["runs"]


def draws(task):
    """The figures of the runs with the seeds of one block."""
    name, first = task
    listed, leave_out = C.what(name)
    requests = P.read_run(listed)["requests"]
    out = []
    for seed in range(first, first + BLOCK):
        records = P.simulate(listed, seed, requests, leave_out=leave_out)
        parts = P.parts_of(listed)
        out.append({part: P.figures(records, *window) for part, window in parts.items()})
    return name, out


def two_sided(sorted_values, x, extra):
    """The share of values at least as far out as x, doubled; ``extra`` is 1 for a value that
    is not one of them."""
    above = len(sorted_values) - bisect_left(sorted_values, x - NOISE)
    below = bisect_right(sorted_values, x + NOISE)
    return min(1.0, 2 * (min(above, below) + extra) / (len(sorted_values) + extra))


def own_time(found):
    """For each run, the time of its own that the program needed, which the simulation takes as
    nought: for a request, how much later its first token came than in the replay (median of all
    requests); for a round of asking, how much later than 60 ms the last reply came (median)."""
    replayed = json.loads((P.FOLDER / "replay.json").read_text())["runs"]
    out = {}
    for name, run in found.items():
        reply = run["from_question_to_last_reply"]["asked no home that was off"]["p50_ms"]
        out[name] = {
            "request_s": replayed[name]["first_token_of_each_request"]["all"]["later_s_p5_p50_p95"][
                1
            ],
            "round_s": round(reply / 1000 - P.RTT_S, 4),
        }
    return out


def without(own, key, value, asks):
    """A measured figure with the program's own time taken off; rates and shares carry none."""
    if key.startswith(("first_token", "answer_done")):
        return value - own["request_s"]
    if key == "waited_mean_s":
        return value - own["round_s"] * asks
    return value


def chance(jobs):
    found = measured()
    own = own_time(found)
    # Seeds that the prediction did not use.
    tasks = [(name, P.SEEDS + 1 + i) for name in found for i in range(0, DRAWS, BLOCK)]
    each = {name: [] for name in found}
    with ProcessPoolExecutor(jobs) as pool:
        for name, rows in pool.map(draws, tasks):
            each[name] += rows
    order = random.Random(0)
    smallest = [1.0] * DRAWS  # of each simulated experiment
    outside = [0] * DRAWS
    figures, fixed, count_outside, count_outside_without = [], [], 0, 0
    for name, run in found.items():
        # The program drew anew for each list; so do the simulated experiments.
        shuffled = list(range(DRAWS))
        order.shuffle(shuffled)
        for part, those in run["figures"].items():
            for key, f in those.items():
                values = [each[name][i][part][key] for i in shuffled]
                ranked = sorted(values)
                label = {"run": name, "part": part, "figure": key, "measured": f["measured"],
                         "predicted": f["predicted"], "low": f["low"], "high": f["high"]}  # fmt: skip
                if ranked[-1] - ranked[0] < 0.001 * max(abs(ranked[0]), 1):
                    # The simulation gives one value: the choice of homes plays no part.
                    if key != "requests" and not f["inside"]:
                        fixed.append(label)
                    continue
                p = two_sided(ranked, f["measured"], 1)
                off = without(own[name], key, f["measured"], those["asks_mean"]["measured"])
                figures.append(
                    label
                    | {"p": p, "without_own_time": off, "p_without": two_sided(ranked, off, 1)}
                )
                low, high = P.quantile(ranked, 0.025), P.quantile(ranked, 0.975)
                count_outside += not low - NOISE <= f["measured"] <= high + NOISE
                count_outside_without += not low - NOISE <= off <= high + NOISE
                for draw, x in enumerate(values):
                    smallest[draw] = min(smallest[draw], two_sided(ranked, x, 0))
                    outside[draw] += not low - NOISE <= x <= high + NOISE
    smallest.sort()
    for f in figures:
        for suffix, key in (("", "p"), ("_without", "p_without")):
            f["p_for_all_figures" + suffix] = (bisect_right(smallest, f[key] + NOISE) + 1) / (
                DRAWS + 1
            )
    ordered = sorted(outside)
    return {
        "command": "uv run python experiments/homes_chance.py chance",
        "simulated_runs_of_each_list": DRAWS,
        "figures_compared": len(figures),
        "outside_their_range": {
            "measured": count_outside,
            "simulated_mean": sum(outside) / DRAWS,
            "simulated_95th_percentile": ordered[int(0.95 * DRAWS)],
            "share_of_simulated_with_as_many": sum(x >= count_outside for x in outside) / DRAWS,
        },
        "own_time_of_the_program": own,
        "outside_their_range_without_that_time": {
            "measured": count_outside_without,
            "share_of_simulated_with_as_many": sum(x >= count_outside_without for x in outside)
            / DRAWS,
        },
        "figures_the_simulation_holds_fixed_that_differ": fixed,
        "figures": sorted(figures, key=lambda f: f["p"]),
    }


def replaying(same_order):
    """homes_sim, but each round asks the homes that ``module.ASKED`` names for the request
    that arrived at that time with those lengths."""
    source = Path(S.__file__).read_text()
    old = "asked = choice.sample(others, min(s.ask, len(others)))"
    assert source.count(old) == 1
    new = "asked = ask_again(request, choice.sample(others, min(s.ask, len(others))))"
    source = source.replace(old, new)
    old = "order_of = [i for _, _, i in sorted((load, choice.random(), i) for load, i in room)]"
    assert source.count(old) == 1
    source = source.replace(old, old + "\n            order_of = order_again(request, order_of)")
    module = types.ModuleType("homes_sim_replay")
    module.__file__ = S.__file__
    sys.modules[module.__name__] = module  # dataclass looks its module up
    exec(compile(source, S.__file__, "exec"), module.__dict__)
    module.ASKED, module.SENT, module.rounds, module.beyond = {}, {}, {}, 0

    def ask_again(request, drawn):
        key = (round(request.arrival, 3), request.prompt, request.answer)
        done = module.rounds.get(key, 0)
        module.rounds[key] = done + 1
        those = module.ASKED[key]
        if done < len(those):
            return those[done]
        module.beyond += 1  # a round that the program did not make
        return drawn

    def order_again(request, by_load):
        key = (round(request.arrival, 3), request.prompt, request.answer)
        done = module.rounds[key] - 1
        those = module.SENT[key]
        if not same_order or done >= len(those):
            return by_load
        first = [i for i in those[done] if i in by_load]
        return first + [i for i in by_load if i not in first]

    module.ask_again, module.order_again = ask_again, order_again
    return module


def replay_one(task):
    name, same_order, seed = task
    listed, leave_out = C.what(name)
    requests = P.read_run(listed)["requests"]
    rows = (P.FOLDER / f"measured-{name}.jsonl").read_text().splitlines()
    kept = {row["id"]: row for row in map(json.loads, rows)}
    module = replaying(same_order)
    keys = [(r["t"], r["prompt"], r["answer"]) for r in requests]
    module.ASKED = {k: kept[r["id"]]["asked"] for k, r in zip(keys, requests, strict=True)}
    module.SENT = {k: kept[r["id"]]["sent_to"] for k, r in zip(keys, requests, strict=True)}
    assert len(module.ASKED) == len(requests)
    real, P.S = P.S, module
    try:
        records = P.simulate(listed, seed, requests, leave_out=leave_out)
    finally:
        P.S = real
    rounds = sum(module.rounds.values())
    found = {part: P.figures(records, *window) for part, window in P.parts_of(listed).items()}
    # to the first token, and from there to the last one
    first = {
        r["id"]: (r["first_token_s"] - r["t"], r["last_token_s"] - r["first_token_s"])
        for r in records
        if not r["left"]
    }
    return (name, same_order), found, module.beyond / rounds, first


def request_by_request(name, replays):
    """For the requests of each part: how much later the first token came in the program than in
    the median replay (with the homes it asked and sent to), and how many came later than in
    every replay. A single run lies far above the median more often than far below it, so
    "a_replay_instead" gives the same counts with each of the first 50 replays in the place of
    the program."""
    rows = (P.FOLDER / f"measured-{name}.jsonl").read_text().splitlines()
    out = {}
    for part, (begin, end) in P.parts_of(C.what(name)[0]).items():
        later, beyond, longer = [], 0, []
        instead = [[0, 0] for _ in range(50)]  # over 1 s later, over 1 s earlier
        for row in map(json.loads, rows):
            those = [first[row["id"]][0] for first in replays if row["id"] in first]
            if row["left"] or not those or not begin <= row["t"] < end:
                continue
            measured_s = row["first_token_s"] - row["t"]
            middle = P.quantile(those, 0.5)
            later.append(measured_s - middle)
            for counts, replay_ in zip(instead, replays, strict=False):
                if row["id"] in replay_:
                    counts[0] += replay_[row["id"]][0] - middle > 1
                    counts[1] += replay_[row["id"]][0] - middle < -1
            span = P.quantile([first[row["id"]][1] for first in replays if row["id"] in first], 0.5)
            if row["answer"] >= 50:
                longer.append(100 * ((row["last_token_s"] - row["first_token_s"]) / span - 1))
            beyond += measured_s > max(those) + 0.3
        out[part] = {
            "requests": len(later),
            "later_s_p5_p50_p95": [round(P.quantile(later, q), 3) for q in (0.05, 0.5, 0.95)],
            "share_within_0_2_s": sum(abs(x) <= 0.2 for x in later) / len(later),
            # answers of 50 tokens or more
            "first_to_last_token_longer_percent_p10_p50_p90": [
                round(P.quantile(longer, q), 3) for q in (0.1, 0.5, 0.9)
            ],
            "over_1_s_later": sum(x > 1 for x in later),
            "over_1_s_earlier": sum(x < -1 for x in later),
            "later_than_every_replay_by_0_3_s": beyond,
            "a_replay_instead": {
                key: [min(c[i] for c in instead), max(c[i] for c in instead)]
                for i, key in enumerate(("over_1_s_later", "over_1_s_earlier"))
            },
        }
    return out


def replay(jobs):
    found = measured()
    tasks = [(name, order, seed) for name in found for order in (False, True)
             for seed in range(1, REPLAYS + 1)]  # fmt: skip
    each = {}
    with ProcessPoolExecutor(jobs) as pool:
        for key, figures, beyond, first in pool.map(replay_one, tasks, chunksize=4):
            each.setdefault(key, []).append((figures, beyond, first))
    out = {
        "command": "uv run python experiments/homes_chance.py replay",
        "seeds": [1, REPLAYS],
        "runs": {},
    }
    for name, run in found.items():
        parts = {
            part: {
                key: {"measured": f["measured"], "predicted": f["predicted"]}
                for key, f in those.items()
            }  # fmt: skip
            for part, those in run["figures"].items()
        }
        missed = {}
        for order, label in ((False, "same_asked"), (True, "same_asked_and_sent_to")):
            runs = each[name, order]
            missed[label] = sum(b for _, b, _ in runs) / REPLAYS
            for part, those in parts.items():
                spread = P.spread([figures[part] for figures, _, _ in runs])
                for key, f in those.items():
                    f[label] = spread[key]
        out["runs"][name] = {
            "share_of_rounds_the_program_did_not_make": missed,
            "first_token_of_each_request": request_by_request(
                name, [first for _, _, first in each[name, True]]
            ),
            "figures": parts,
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("chance", "replay"))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    out = (chance if args.part == "chance" else replay)(args.jobs)
    (P.FOLDER / f"{args.part}.json").write_text(json.dumps(out, indent=1) + "\n")
    if args.part == "chance":
        print("figures", out["figures_compared"], "outside", out["outside_their_range"])
        print("own time", out["own_time_of_the_program"])
        print("outside without it", out["outside_their_range_without_that_time"])
        for f in sorted(out["figures"], key=lambda f: f["p_without"])[:8]:
            print(
                f"  without: {f['run']} {f['part']:6} {f['figure']:22} {f['without_own_time']:8.3f}"
                f" predicted {f['predicted']:8.3f} p {f['p_without']:.4f}"
                f" all {f['p_for_all_figures_without']:.3f}"
            )
        for f in out["figures_the_simulation_holds_fixed_that_differ"]:
            print("fixed in the simulation:", f["run"], f["figure"], f["measured"], f["predicted"])
        for f in out["figures"][:20]:
            print(
                f"{f['run']} {f['part']:6} {f['figure']:22} {f['measured']:8.3f}"
                f" predicted {f['predicted']:8.3f} p {f['p']:.4f} all {f['p_for_all_figures']:.3f}"
            )
        return
    for name, run in out["runs"].items():
        print(
            name, "rounds not made by the program", run["share_of_rounds_the_program_did_not_make"]
        )
        for part, found in run["first_token_of_each_request"].items():
            print("  each request", part, found)
        for part, those in run["figures"].items():
            for key in ("found_no_room_share", "waited_mean_s", "left_share", "good_share",
                        "first_token_p50_s", "first_token_p95_s"):  # fmt: skip
                f = those[key]
                replayed = "  ".join(
                    f"{x['mean']:7.3f} [{x['low']:.3f}, {x['high']:.3f}]"
                    for x in (f["same_asked"], f["same_asked_and_sent_to"])
                )
                print(
                    f"  {part:6} {key:20} measured {f['measured']:7.3f} predicted"
                    f" {f['predicted']:7.3f} replayed {replayed}"
                )


if __name__ == "__main__":
    main()
