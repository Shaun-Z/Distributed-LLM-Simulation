"""The prediction for the program that passes requests between homes
(experiments/homes_predict.py)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments import homes_chance as H  # noqa: E402
from experiments import homes_compare as C  # noqa: E402
from experiments import homes_predict as P  # noqa: E402
from experiments import homes_sim as S  # noqa: E402


def short(name="A", requests=300):
    return P.make_run(name)["requests"][:requests]


def test_the_simulation_answers_exactly_the_list():
    requests = short()
    records = P.simulate("A", 1, requests)
    assert [(r["id"], r["t"], r["answer"]) for r in records] == [
        (r["id"], r["t"], r["answer"]) for r in requests
    ]


def test_the_simulation_is_left_as_it_was():
    P.simulate("A", 1, short(requests=20))
    assert S.Request.__name__ == "Request"
    assert S.random.__name__ == "random"


def test_one_free_home_gives_the_times_of_its_computers():
    one = [{"id": 0, "t": 200.0, "home": None, "prompt": 1000, "answer": 101}]
    (record,) = P.simulate("B", 1, one)
    home = S.Home(P.KIND)
    # asking takes one round trip, sending the request one way and the answer one way back:
    # then reading and one step for each further token
    first = 200.0 + P.RTT_S + home.prompt_s(1000) + P.RTT_S / 2 + P.RTT_S / 2
    assert abs(record["first_token_s"] - first) < 1e-6
    assert abs(record["last_token_s"] - first - 100 * home.step_s[1]) < 1e-6
    assert record["asks"] == 1 and record["asks_in_vain"] == 0


def test_a_home_that_goes_off_takes_no_more_requests():
    records = P.simulate("C", 1, P.make_run("C")["requests"])
    off, at = P.RUNS["C"][2], P.RUNS["C"][3]
    assert all(r["taken_by"] not in off for r in records if not r["left"] and r["t"] >= at)
    assert any(r["restarts"] for r in records)


def test_a_place_that_is_gone_is_refused():
    two = [{"id": i, "t": 200.0, "home": None, "prompt": 1000, "answer": 1000} for i in range(2)]
    setting = dict(homes=1, cap=1, lengths="trace", on=1.0, outsiders=1, outside_per_day=1.0,
                   home_per_day=0.0, find="random", ask=3, tries=2, one_way_s=0.03,
                   warmup_days=0.0, days=300 / S.DAY)  # fmt: skip
    with P._fed(1, two, []) as (made, _):
        S.simulate(S.Setting(**setting), 1, S.Home(P.KIND), [(1000, 1000), (1000, 1000)])
    taken, refused = sorted(made, key=lambda r: r.state != "done")
    assert taken.state == "done" and refused.state == "left" and refused.asks == 2


def test_frozen_homes_cost_time_and_are_given_up_later():
    requests = P.make_run("D")["requests"]
    assert requests == P.make_run("C")["requests"]
    frozen, killed = P.simulate("D", 1, requests), P.simulate("C", 1, requests)
    off, at = P.RUNS["D"][2], P.RUNS["D"][3]
    assert all(r["taken_by"] not in off for r in frozen if not r["left"] and r["t"] >= at)

    def waited(records):
        found = [r["waited_s"] for r in records if not r["left"] and r["t"] >= at]
        return sum(found) / len(found)

    assert waited(frozen) > waited(killed) + 0.4


def test_records_of_the_program_are_compared_with_the_prediction(tmp_path):
    # the simulation's own records, written as the program writes them
    rows = [
        r | {"outcome": "left" if r["left"] else "done", "answers": [{"chunks": r["answer"]}]}
        for r in P.simulate("C", 1)
    ]
    rows[-1] = {k: rows[-1][k] for k in ("id", "t", "answer")} | {"outcome": "no answer: 500"}
    (tmp_path / "C").mkdir()
    (tmp_path / "C" / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = dict.fromkeys(C.CHECKS, 0) | {
        "speed": 1.0,
        "off": [],
        "places not given back": {},
        "each token, made too late by": {},
        "processor_seconds": {"0": 1.5},
    }
    (tmp_path / "C" / "summary.json").write_text(json.dumps(summary))
    run = C.compare(tmp_path, C.predictions(), tmp_path)["C"]
    assert run["checks"]["without a record at the entry"] == 1
    assert run["checks"]["done but cut short"] == 0
    assert set(run["figures"]) == {"all", "before", "after"}
    assert run["figures"]["all"]["good_share"]["inside"]
    assert (tmp_path / "measured-C.jsonl").read_text().count("\n") == len(rows)


def test_the_homes_a_request_was_sent_to_come_from_its_record():
    row = {
        "tries": [
            {"told": 1.0, "refused": [["4", "full"]]},
            {"told": 3.1, "refused": [["7", "lost"]]},
        ],
        "answers": [{"sent": 3.1, "home": "2"}],
    }
    assert C.sent_to(row) == [[4], [7, 2]]


def test_the_replay_asks_the_homes_it_is_given():
    requests = [{"id": 0, "t": 200.0, "home": None, "prompt": 1000, "answer": 101}]
    module = H.replaying(True)
    module.ASKED = {(200.0, 1000, 101): [[3, 6, 9]]}
    module.SENT = {(200.0, 1000, 101): [[9]]}
    real, P.S = P.S, module
    try:
        (record,) = P.simulate("B", 1, requests)
    finally:
        P.S = real
    assert record["taken_by"] == 9 and record["asks"] == 1


def test_a_value_far_out_has_a_small_p():
    values = list(range(1000))
    assert H.two_sided(values, 500, 1) > 0.9
    assert H.two_sided(values, 2000, 1) < 0.01


def test_a_silent_home_that_is_left_out_is_asked_less():
    requests = P.make_run("D")["requests"]
    as_before = P.simulate("D", 1, requests)
    left_out = P.simulate("D", 1, requests, leave_out=30.0)

    def waited(records):
        found = [r["waited_s"] for r in records if not r["left"] and r["t"] >= 300]
        return sum(found) / len(found)

    assert waited(left_out) < waited(as_before) - 0.4
    # before any home goes off nothing differs
    assert [r for r in left_out if r["t"] < 200] == [r for r in as_before if r["t"] < 200]
