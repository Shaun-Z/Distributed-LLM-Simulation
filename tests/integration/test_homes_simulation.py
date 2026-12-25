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
