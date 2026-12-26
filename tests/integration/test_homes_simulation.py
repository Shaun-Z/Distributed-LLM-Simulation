"""The request-level simulation of homes that pass requests on (experiments/homes_sim.py)."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments import homes_sim as S  # noqa: E402

MAC = {"kind": "mac_tb5", "slow": False}
DAY_CURVE = tuple((1 + math.sin(h / 24 * 2 * math.pi)) / 24 for h in range(24))


def few(**changes):
    """A small busy group with much switching, for half a day."""
    values = {
        "homes": 3,
        "cap": 4,
        "lengths": "exponential",
        "outsiders": 40,
        "outside_per_day": 600.0,
        "home_per_day": 600.0,
        "own_asks_when_off": True,
        "on": 0.3,
        "on_hours": 0.5,
        "days": 0.3,
        "warmup_days": 0.0,
        "loading": True,
    }
    return S.Setting(**(values | changes))


@pytest.mark.parametrize(
    "shape", [{"on_shape": (0.62,) * 24}, {"window": (0.62, 0.62)}], ids=["hours", "window"]
)
def test_a_share_that_never_changes_is_the_same_as_no_pattern(shape):
    plain = S.run_one(few(on=0.62), 1, MAC)
    patterned = S.run_one(few(on=0.62, **shape), 1, MAC)
    if "window" in shape:  # a window also moves the requests, so only the switching is alike
        assert patterned["on_s"] == plain["on_s"]
    else:
        assert patterned == plain


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"find": "stale"},
        {"find": "random", "tries": 2},
        {"own_first": True, "on_shape": (0.0,) * 6 + (0.9,) * 18},
        {"together": (3, 1.0, 1.0), "zones": (0, 8, 16), "day_shape": DAY_CURVE},
        {"cap": 1, "rule_rate": 6.0},
    ],
    ids=["central", "old-list", "no-center", "nights-off", "common-cut", "rule"],
)
def test_every_request_is_answered_or_leaves(changes):
    """A run ends and raises if a request is left over or counted twice; asking other homes in
    another way does not change who asks."""
    totals = S.run_one(few(**changes), 3, MAC)
    assert totals["asked"] == totals["served"] + totals["left"] > 0
    assert totals["asked"] == sum(row[0] for row in totals["by_hour"])
    assert totals["outside_asked"] == sum(row[0] for row in totals["outside_by_hour"])
    same_requests = S.run_one(few(day_shape=changes.get("day_shape")), 3, MAC)
    if "zones" not in changes:
        assert totals["asked"] == same_requests["asked"]


def test_all_homes_off_at_the_end_does_not_hang():
    setting = S.Setting(
        homes=1, cap=1, outsiders=50, find="stale", on=0.5, days=0.05, warmup_days=0.0
    )
    totals = S.simulate(setting, 3)
    assert totals["asked"] == totals["served"] + totals["left"]


def test_a_home_alone_has_no_outside_users():
    with pytest.raises(ValueError, match="alone"):
        S.simulate(S.Setting(find="alone"), 1)


def test_a_common_cut_holds_every_chosen_home_off():
    totals = S.run_one(few(on=1.0, days=1.0, together=(3, 1.0, 2.0)), 1, MAC)
    assert totals["on_s"] == pytest.approx(3 * (86400 - 7200))


def test_the_time_to_load_the_model_can_be_set():
    assert S.Home("mac_tb5").load_s == pytest.approx(11.8, abs=0.1)
    assert S.Home("mac_tb5", load_s=60).load_s == 60


def test_one_request_at_a_time_agrees_with_the_queueing_formula():
    """Homes always on, one request each, Poisson arrivals, exponential answers, and leaving
    after 22 s in the queue: M/M/c+D, whose share of requests that leave is known."""
    homes, service_s, rate, patience_s = 5, 10.0, 0.45, 22.0
    mu, offered = 1 / service_s, rate * service_s
    delta = homes * mu - rate
    weights = [offered**n / math.factorial(n) for n in range(homes)]
    queued = rate * weights[-1] * (1 - math.exp(-delta * patience_s)) / delta
    too_long = rate * weights[-1] * math.exp(-delta * patience_s) / (homes * mu)
    expected = too_long / (sum(weights) + queued + too_long)
    setting = S.Setting(
        homes=homes,
        service_s=service_s,
        on=1.0,
        outsiders=1,
        outside_per_day=rate * 86400,
        home_per_day=0.0,
        give_up_s=patience_s,
        days=3,
    )
    totals = S.simulate(setting, 1)
    assert totals["left"] / totals["asked"] == pytest.approx(expected, rel=0.1)


HELPER_FIGURES = ("cut", "no_helper_s", "relayed", "helper_owner_asked", "helper_owner_left")


def test_every_home_reachable_is_the_same_as_no_limit():
    """Households that try their own home first aside, who then draw among the other homes."""
    changes = {"find": "random", "tries": 2, "home_per_day": 0.0}
    plain = S.run_one(few(**changes), 5, MAC)
    limited = S.run_one(few(**changes, reachable=3), 5, MAC)
    assert plain == {k: v for k, v in limited.items() if k not in HELPER_FIGURES}
    assert limited["cut"] == limited["relayed"] == 0


def test_an_extra_helper_that_is_always_on_changes_only_what_passes_through():
    changes = {"find": "random", "tries": 2, "own_first": True}
    every = S.run_one(few(**changes, reachable=3), 5, MAC)
    extra = S.run_one(few(**changes, reachable=0, relay=True), 5, MAC)
    assert {k: v for k, v in every.items() if k not in HELPER_FIGURES} == {
        k: v for k, v in extra.items() if k not in HELPER_FIGURES
    }
    assert extra["no_helper_s"] == extra["cut"] == 0
    assert every["relayed"] == 0 < extra["relayed"] < extra["served"]


def test_without_a_helper_only_households_are_answered_and_by_their_own_home():
    totals = S.run_one(few(find="random", tries=2, own_first=True, reachable=0), 5, MAC)
    assert totals["outside_served"] == 0 < totals["outside_asked"] == totals["outside_left"]
    assert 0 < totals["served"] < totals["asked"] - totals["outside_asked"]
    assert totals["no_helper_s"] == pytest.approx(0.3 * 86400)


def test_a_helper_that_goes_off_ends_the_answers_it_carries():
    setting = few(
        find="random",
        tries=2,
        own_first=True,
        reachable=1,
        on=1.0,
        together=(1, 1.0, 2.0),
        together_reachable=True,
        days=1.0,
    )
    totals = S.run_one(setting, 5, MAC)
    assert totals["no_helper_s"] == pytest.approx(7200)
    assert totals["on_s"] == pytest.approx(3 * 86400 - 7200)  # only the helper goes off
    assert totals["cut"] > 0
    asked, good, _, left = totals["outside_by_hour"][1][:4]
    assert good == 0 and left == asked > 0
    assert totals["asked"] == totals["served"] + totals["left"]


@pytest.mark.parametrize("on", [0.3, 0.8])
def test_the_time_without_a_helper_follows_the_time_the_helpers_are_on(on):
    setting = few(find="random", tries=2, reachable=2, reachable_on=on, days=20.0, outsiders=2)
    totals = S.run_one(setting, 5, MAC)
    assert totals["no_helper_s"] / (20 * 86400) == pytest.approx((1 - on) ** 2, abs=0.03)


@pytest.mark.parametrize(
    "changes",
    [{"reachable": 1}, {"reachable": 4, "find": "random"}, {"reachable_on": 1.0, "find": "random"}],
    ids=["center", "too-many", "no-reachable"],
)
def test_a_limit_on_who_is_reachable_needs_homes_asked_at_random(changes):
    with pytest.raises(ValueError, match="reachable"):
        S.run_one(few(**changes), 1, MAC)


def asking(**changes):
    """``few`` with homes asked at random and an extra computer that passes everything on."""
    return few(**({"find": "random", "tries": 2, "reachable": 0, "relay": True} | changes))


def test_options_that_change_nothing_give_the_same_run():
    plain = S.run_one(asking(), 5, MAC)
    same = S.run_one(asking(owner=(0.0, 1.0, 0.5, 1.0), speed=1.0), 5, MAC)
    assert same == plain
    one_kind = S.run_one(asking(kinds=(("mac_tb5", False, 4),)), 5, MAC)
    by_kind = one_kind.pop("by_kind")["mac_tb5"]
    assert one_kind == plain
    assert by_kind["busy_s"] == pytest.approx(plain["busy_s"])
    assert by_kind["on_s"] == pytest.approx(plain["on_s"])


def test_an_owner_who_uses_the_computers_slows_the_answers():
    plain = S.run_one(asking(on=1.0), 5, MAC)
    used = S.run_one(asking(on=1.0, owner=(0.5, 0.5, 0.5, 0.0)), 5, MAC)
    closed = S.run_one(asking(on=1.0, owner=(0.5, 0.5, 1.0, 1.0)), 5, MAC)
    for totals in (used, closed):
        assert totals["asked"] == plain["asked"] == totals["served"] + totals["left"]
        assert totals["good"] < plain["good"]
    assert used["rate_p50"] < plain["rate_p50"]


def test_a_lost_home_noticed_late_delays_the_restarted_answers():
    soon = S.run_one(asking(), 5, MAC)
    late = S.run_one(asking(notice_s=60.0), 5, MAC)
    assert soon["restarted"] > 0
    assert late["asked"] == late["served"] + late["left"]
    assert late["answer_p95_s"] > soon["answer_p95_s"]


def test_bursts_bunch_the_requests_and_keep_their_mean_rate():
    setting = {"days": 20.0, "outsiders": 4, "on": 1.0}
    plain = S.run_one(asking(**setting), 5, MAC)
    bunched = S.run_one(asking(**setting, bursts=(0.1, 4.0, 5.0)), 5, MAC)
    assert bunched["asked"] == pytest.approx(plain["asked"], rel=0.05)


def test_lost_replies_leave_fewer_answered():
    plain = S.run_one(asking(), 5, MAC)
    lossy = S.run_one(asking(fail_ask=0.9), 5, MAC)
    assert lossy["asked"] == plain["asked"]
    assert lossy["left"] > plain["left"]


@pytest.mark.parametrize(
    ("option", "message"),
    [
        ({"notice_s": -1.0}, "0 or more"),
        ({"pass_s": -1.0}, "0 or more"),
        ({"lengths": "formula", "speed": 0.5}, "lengths of requests"),
        ({"lengths": "formula", "owner": (0.5, 1.0, 0.5, 0.0)}, "lengths of requests"),
    ],
)
def test_the_further_options_refuse_what_they_cannot_do(option, message):
    with pytest.raises(ValueError, match=message):
        S.run_one(asking(**option), 1, MAC)


def test_the_own_home_needs_no_reply_that_could_be_lost():
    own = ALONE | {"own_first": False}
    plain = S.run_one(few(**own), 5, MAC)
    lossy = S.run_one(few(**own, fail_ask=0.9), 5, MAC)
    assert plain["asked"] > 0
    assert lossy["left"] == plain["left"]


def test_passing_on_counts_the_tokens_and_takes_its_time():
    plain = S.run_one(asking(), 5, MAC)
    slow = S.run_one(asking(pass_s=10.0), 5, MAC)
    passed = sum(slow.pop("passed_tokens_by_hour"))
    assert 0 < passed <= slow["answer_tokens"]
    assert slow["first_token_p50_s"] == pytest.approx(plain["first_token_p50_s"] + 10.0, abs=1.0)


@pytest.mark.parametrize("option", [{"notice_s": 1.0}, {"speed": 0.5}, {"fail_ask": 0.1}])
def test_the_further_options_need_homes_asked_at_random(option):
    with pytest.raises(ValueError, match="random"):
        S.run_one(few(**option), 1, MAC)


# One home that is always on and is seldom asked twice at once: each answer is written alone, at
# the engine's time for one request.
ALONE = {
    "find": "random",
    "own_first": True,
    "homes": 1,
    "on": 1.0,
    "lengths": "fixed",
    "outsiders": 0,
    "home_per_day": 40.0,
    "days": 5.0,
}


def one_answer_rate(kind, factor=1.0):
    """Tokens a second of an answer written alone: one step of one request is one token."""
    return factor / S.Home(kind).step_s[1]


def test_the_speed_of_a_home_alone_is_what_the_engine_times_say():
    def rate(**changes):
        return S.run_one(few(**(ALONE | changes)), 5, MAC)["rate_p50"]

    assert rate() == pytest.approx(one_answer_rate("mac_tb5"))
    assert rate(speed=0.5) == pytest.approx(one_answer_rate("mac_tb5", 0.5))
    # An owner who (all but) always uses the computers, at 0.8 of the speed, and heat on top.
    always = (1 - 1e-9, 1e6, 0.8, 0.0)
    assert rate(owner=always) == pytest.approx(one_answer_rate("mac_tb5", 0.8))
    assert rate(owner=always, speed=0.5) == pytest.approx(one_answer_rate("mac_tb5", 0.4))
    assert rate(kinds=(("strix2", False, 3),)) == pytest.approx(one_answer_rate("strix2"))


def test_an_owner_who_lets_no_request_in_leaves_none_answered():
    totals = S.run_one(few(**(ALONE | {"owner": (1 - 1e-9, 1e6, 1.0, 1.0)})), 5, MAC)
    assert totals["served"] == 0 < totals["asked"] == totals["left"]


def test_slower_homes_in_a_group_answer_fewer_requests_fast():
    plain = S.run_one(asking(on=1.0), 5, MAC)
    mixed = S.run_one(asking(on=1.0, kinds=(("mac_tb5", False, 4), ("strix2", False, 3))), 5, MAC)
    assert mixed["asked"] == plain["asked"]
    assert mixed["fast"] < plain["fast"]
    assert set(mixed["by_kind"]) == {"mac_tb5", "strix2"}


def test_bursts_leave_more_requests_without_a_home():
    setting = {"days": 10.0, "on": 1.0, "cap": 2, "outsiders": 4, "give_up_s": 5.0}
    plain = S.run_one(asking(**setting), 5, MAC)
    bunched = S.run_one(asking(**setting, bursts=(0.05, 10.0, 10.0)), 5, MAC)
    assert bunched["left"] / bunched["asked"] > plain["left"] / plain["asked"]


def test_the_lengths_the_prices_and_the_limits_of_the_runner():
    from experiments import homes_all as A

    for (p, a), (long_p, long_a) in zip(A.SAMPLE, A.sample_of(2.0, 1.5, False), strict=True):
        assert (long_p, long_a) == (2 * p, max(1, round(1.5 * a)))
    again = A.sample_of(1.0, 1.0, True)
    assert again[:7] == [
        *map(tuple, A.SAMPLE[:2]),
        *((max(1, round(0.35 * p)), a) for p, a in A.SAMPLE[2:7]),
    ]
    # USD per million answer tokens of the price list, as on the page of R7, and for prompts
    # twice as long.
    assert A.api_prices((1.0, 1.0))["flex"] == pytest.approx(0.68, abs=0.005)
    assert A.api_prices((2.0, 1.0))["flex"] == pytest.approx(0.92, abs=0.005)
    # Straight lines: in the load for an upper limit, in one over the load for a lower one.
    assert A.crossing([10, 20, 30], [0.04, 0.02, -0.02], True) == (25.0, None)
    assert A.crossing([10, 20], [-1.0, 1.0], False)[0] == pytest.approx(1 / (0.5 / 10 + 0.5 / 20))
    assert A.crossing([10, 20], [-0.1, -0.2], True) == (None, "all fail")
    assert A.crossing([10, 20], [0.1, 0.2], True) == (None, "all pass")


def test_a_limit_is_the_highest_load_that_passes_or_the_lowest():
    from experiments import homes_all as A

    loads = [10, 30, 45, 60, 90, 130]
    # A load below that fails does not end the upper limit.
    values = [0.005, -0.002, 0.004, 0.003, 0.001, -0.05]
    assert A.crossing(loads, values, True)[0] == pytest.approx(90 + 40 * 0.001 / 0.051)
    assert A.crossing(loads[:5], [-0.001, 0.005, 0.003, -0.02, -0.05], True)[0] == pytest.approx(
        45 + 15 * 0.003 / 0.023
    )
    # A lower limit starts at the lowest load that passes.
    found = A.crossing([10, 20, 40, 80], [-1.0, 1.0, -0.5, 2.0], False)[0]
    assert found == pytest.approx(1 / (1 / 20 + 0.5 * (1 / 10 - 1 / 20)))

    def table(rows):
        """load -> one run of 100 requests: (answered well enough, joules of 1,000 tokens)."""
        return {
            x: [{"asked": 100, "good": g, "fast": g, "tokens": 1000, "with_idle_j": j}]
            for x, (g, j) in rows.items()
        }

    cheap, dear = 100.0, 1e6
    # Cheaper only where fewer than 90 of 100 are answered well enough: no lower limit.
    late = table({10: (99, dear), 20: (92, dear), 40: (60, cheap)})
    assert A.limits(late, (1.0, 1.0))["lower_flex"] == (None, "all fail")
    assert A.limits(table({10: (99, dear), 20: (92, cheap)}), (1.0, 1.0))["lower_flex"][0] < 20
    assert A.dips(table({10: (99, cheap), 20: (94, cheap), 40: (96, cheap)})) == {
        "upper_good": [20],
        "upper_fast": [20],
    }


def test_thirty_homes_keep_the_kinds_of_the_helpers():
    from experiments import homes_all as A

    ten = A.level("usual", "homes")
    thirty = A.level("usual", "homes", homes=30)
    assert (ten["reachable"], thirty["reachable"]) == (3, 9)
    assert set(thirty["kinds"][:9]) == set(ten["kinds"][:3]) == {A.FAST_MAC}
    assert sorted(thirty["kinds"]) == sorted(ten["kinds"] * 3)


def test_the_computers_that_pass_data_on_are_those_that_are_on():
    from experiments import homes_all as A

    assert A.passing_computers(A.level("usual")) == 1
    assert A.passing_computers(A.level("usual", "homes")) == pytest.approx(3 * 0.74)
    assert A.passing_computers(A.level("harder", "homes")) == pytest.approx(3 * 0.60)
    assert A.passing_computers(A.level("severe", "homes")) == pytest.approx(0.45 * 0.7)
