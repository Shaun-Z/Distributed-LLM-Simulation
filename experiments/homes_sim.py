"""A simulation, request by request, of homes that each hold the whole model and pass whole
requests to one another (R7).

It is not the engine: a home is one server whose times come from engine runs
(experiments/home_times.json, made by experiments/home_times.py). Requests in progress in a
home all gain one token in each step, a step takes as long as the engine found for that many
requests, and reading a new prompt stops the steps of its home. Nothing inside a home is
simulated, and the internet only as a round trip for a request answered elsewhere.

With ``reachable`` set, only some homes can be reached from outside (the others sit behind a home
router) and these are also the helpers: two homes that are not reachable send everything through
one that is. A person without computers is not reachable either, so while no helper is on they
reach no home, and a household reaches only its own. ``relay`` adds one more helper that is always
on and answers nothing. Passing through a helper adds no time here unless ``pass_s`` says so.

Further problems of real homes are options of ``Setting``, all off by default: an owner who
uses the computers at the same time (``owner``), groups with different computers (``kinds``),
requests that come in bursts (``bursts``) and a home whose loss is noticed late (``notice_s``).

Requests arrive until the end of the counted days. After that, homes keep switching as before
until the last request has been answered or has left, so that none is dropped from the counts.
Time on and computing are counted only within the counted days.
"""

from __future__ import annotations

import heapq
import json
import math
import random
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
from pathlib import Path

TIMES = Path(__file__).resolve().parent / "home_times.json"
TRACES = Path(__file__).resolve().parent / "request_traces.json"
FIRST_S, RATE, FAST = 30.0, 5.0, 16.0  # good: first token within FIRST_S, then RATE tokens/s
DAY = 86400.0
READ_MEMORY_S = 60.0  # how long back a home looks at the time it spent reading prompts
MODEL_GIB, SSD_GBPS = 132, 3.0  # read again by each computer when a home comes back
COMPUTERS = {"mac_tb5": 4, "mac_eth": 4, "strix2": 2}


def interpolate(points, x):
    """Linear between measured points; beyond the last, with its last slope."""
    xs = [p[0] for p in points]
    i = min(max(bisect_left(xs, x), 1), len(xs) - 1)
    (x0, y0), (x1, y1) = points[i - 1], points[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


class Home:
    """The times of one kind of home."""

    def __init__(self, kind, slow=False, times=None, load_s=None):
        data = times or json.loads(TIMES.read_text())
        rows = [r for r in data["rows"] if r["home"] == kind and r["slow"] == slow]
        step = {r["batch"]: r for r in rows if r["what"] == "step" and r["tokens"] == 1250}
        prompt = {r["tokens"]: r for r in rows if r["what"] == "prompt" and r["batch"] == 1}
        self.kind, self.slow = kind, slow
        self.most_measured = max(step)
        self._step = [(b, step[b]["seconds"]) for b in sorted(step)]
        self._busy = [(b, step[b]["busy_s"]) for b in sorted(step)]
        self._prompt = [(0, 0.0), *((n, prompt[n]["seconds"]) for n in sorted(prompt))]
        self._prompt_busy = [(0, 0.0), *((n, prompt[n]["busy_s"]) for n in sorted(prompt))]
        self.step_s = [0.0] + [interpolate(self._step, b) for b in range(1, self.most_measured + 1)]
        self.busy_s = [0.0] + [interpolate(self._busy, b) for b in range(1, self.most_measured + 1)]
        # Reading the model again; the SSD_GBPS behind the usual figure is assumed.
        self.load_s = MODEL_GIB * 2**30 / (COMPUTERS[kind] * SSD_GBPS * 1e9)
        if load_s is not None:
            self.load_s = load_s

    def prompt_s(self, tokens):
        return interpolate(self._prompt, tokens)

    def prompt_busy_s(self, tokens):
        return interpolate(self._prompt_busy, tokens)

    def most_at(self, rate=RATE):
        """Most requests in progress at which a step still gives ``rate`` tokens/s."""
        found = [b for b in range(1, self.most_measured + 1) if self.step_s[b] <= 1 / rate]
        return max(found, default=1)


@dataclass(frozen=True)
class Setting:
    homes: int = 10
    cap: int = 1  # requests a home answers at once
    # None, or a speed in tokens/s that replaces ``cap`` by a rule: a home takes one more request
    # only while the speed it expects with it, less the recent time spent reading, is this or more.
    rule_rate: float | None = None
    # "formula": no prompt and a service time drawn at random; else the lengths of requests:
    # "fixed" (1000 and 500), "exponential" (1000 and a random answer), "trace" (a sample).
    lengths: str = "formula"
    service_s: float = 12.73  # mean, for "formula"
    on: float = 0.8  # share of the time a home is on
    on_hours: float = 4.0  # how long it stays on at a time
    outsiders: int = 130  # users without computers
    # Requests per day of each outside user and of each household.
    outside_per_day: float = 0.05 * DAY / 12.73
    home_per_day: float = 0.05 * DAY / 12.73
    own_asks_when_off: bool = False  # whether a household still asks while its computers are off
    give_up_s: float = 22.0
    rtt_s: float = 0.06  # added to a request answered by another home
    find: str = "central"  # "central", "stale", "random" or "alone"
    stale_s: float = 5.0  # age of the list
    ask: int = 3  # homes asked at a time without a center
    retry_s: float = 2.0
    # None, or how many times homes are asked without a center before a new request leaves.
    tries: int | None = None
    own_first: bool = False
    loading: bool = False  # whether a home that comes back loads the model first
    # None, or two shares of the homes on: in the window of the day and outside it. Requests of
    # outside users and households then all fall in the window.
    window: tuple | None = None
    window_h: float = 6.0
    day_shape: tuple | None = None  # share of a day's requests in each hour
    on_shape: tuple | None = None  # share of homes on in each hour
    zones: tuple = (0,)  # hours by which the days of the homes are shifted, taken in turn
    # None, or (hour of day, share of homes, hours off): homes that go off together each day,
    # whether they were on or not; afterwards each is on or off as it would have been.
    together: tuple | None = None
    days: float = 10.0
    warmup_days: float = 0.5
    # The messages of the program of a home (prototype/homes), for "random" only and for users
    # without computers. 0: a home is chosen and has the request at once. Else the one-way delay:
    # a home says whether it has room when the question reaches it, the request gets there one
    # way after all replies are in, and is refused if the place is gone; then the next home that
    # had room is tried. Homes that lost an answer are not asked again for it.
    one_way_s: float = 0.0
    # With one_way_s. None: a home that goes off breaks its connections, which is seen one way
    # later. Else (longest wait for a reply, time until a silent home counts as gone): a home that
    # goes off says nothing, as after a power cut.
    frozen: tuple | None = None
    # With frozen. None: every home is drawn each time. Else: a home that did not reply in time,
    # or was silent for too long with a request, is drawn only if too few others are left, for
    # this long from the last moment it was given up, or until it replies again. All requests
    # share this, as they enter through one program.
    leave_out_s: float | None = None
    # None: every home reaches every other. Else how many homes (the first ones) can be reached
    # from outside; they are the helpers, ordinary homes that answer too. For "random" only, and
    # without one_way_s. A user and a home reach each other if the home is the user's own or at
    # least one helper is on. With ``own_first`` the three homes are then drawn among the others.
    # When the last helper goes off, answers on their way to another home's
    # user stop; they start again only at the user's own home if it is on, else they count as not
    # answered.
    reachable: int | None = None
    reachable_on: float | None = None  # share of the time the helpers are on; None: ``on``
    together_reachable: bool = False  # ``together`` takes its share of the helpers only
    relay: bool = False  # one more helper, always on, that answers nothing
    # The options below are for "random" only, apart from ``bursts``.
    # Seconds until an answer that was lost, with its home or with the last helper, is asked for
    # again; until then it stands still. Without ``one_way_s``, which has its own times.
    notice_s: float = 0.0
    pass_s: float = 0.0  # seconds added for an answer that passes through a helper
    # None, or (share of the time, mean hours at a time, speed factor, share of the uses in
    # which the home takes no new requests): the owner of a home uses its computers at these
    # times, each home on its own. Reading and writing then run at the factor times the usual
    # speed; a home that takes no new requests only finishes what it has.
    owner: tuple | None = None
    speed: float = 1.0  # factor on the speed of every home, for heat or a memory that is shared
    # None, or (kind of home, slower devices, requests at once) taken in turn over the homes,
    # in place of the one kind and ``cap``.
    kinds: tuple | None = None
    # None, or (share of the time, factor, mean minutes): bursts, common to all homes, in which
    # requests come at the factor times the rate outside them. The mean rate stays as set.
    bursts: tuple | None = None
    # Share of the answers of an asked home that get lost, for "random": the home is then as
    # if it had not answered. The own home is not asked over a connection.
    fail_ask: float = 0.0


class Request:
    __slots__ = (
        "arrival", "owner", "prompt", "answer", "work", "since", "first", "finish", "state",
        "home", "restarts", "counted", "tried", "zone", "queued", "asks",
    )  # fmt: skip

    def __init__(self, arrival, owner, prompt, answer, work, counted):
        self.arrival, self.owner, self.prompt, self.answer = arrival, owner, prompt, answer
        self.work, self.counted = work, counted  # steps after the first token; in the window
        self.since, self.first, self.finish = arrival, None, None
        self.state, self.home, self.restarts = "waiting", None, 0
        self.tried, self.zone, self.queued, self.asks = set(), 0, 0.0, 0


class Server:
    __slots__ = (
        "i", "on", "ready", "steps", "at", "active", "reading", "read_end", "version", "zone",
        "own_line", "period", "turn", "on_from", "shown", "read_share", "wanted", "held",
        "times", "cap", "slow", "closed", "in_use", "busy_s", "on_s",
    )  # fmt: skip

    def __init__(self, i, zone):
        self.i, self.zone = i, zone
        self.on = self.ready = True
        # What the home would do by itself, and how many common cuts hold it off.
        self.wanted, self.held = True, 0
        self.steps = self.at = 0.0  # token steps done, and when they were last counted
        self.active, self.reading = [], deque()  # heap of (step target, order, request)
        self.read_end = None
        # Marks of the events still meant: the next answer, the reading and loading, the switch.
        self.version = self.period = self.turn = 0
        self.on_from = self.read_share = 0.0
        self.own_line = deque()
        self.shown = deque()  # (time, has room, requests): what an old list still shows
        self.times, self.cap = None, 1  # the engine times of its computers; requests at once
        self.slow = 1.0  # the factor on its times
        # Whether the owner uses the computers, and whether the home then takes no new requests.
        self.in_use = self.closed = False
        self.busy_s = self.on_s = 0.0  # computing and counted time on, by home for ``kinds``

    @property
    def load(self):
        return len(self.active) + len(self.reading)


def simulate(setting: Setting, seed: int, home: Home | None = None, sample=None):
    """Totals of one run. ``sample``: pairs of prompt and answer tokens, for "trace"."""
    s = setting
    if s.find == "alone" and s.outsiders > 0 and s.outside_per_day > 0:
        raise ValueError("alone: a user without computers has no home to ask; set outsiders=0")
    if s.one_way_s and (s.find != "random" or s.home_per_day > 0):
        raise ValueError("one_way_s: only for homes asked at random by users without computers")
    if s.frozen and not s.one_way_s:
        raise ValueError("frozen homes need one_way_s")
    if s.leave_out_s is not None and not s.frozen:
        raise ValueError("leave_out_s: only homes that say nothing are left out")
    if s.reachable is not None:
        if s.find != "random" or s.one_way_s:
            raise ValueError("reachable: only for homes asked at random, without one_way_s")
        if not 0 <= s.reachable <= s.homes:
            raise ValueError("reachable: between 0 and the number of homes")
    elif s.reachable_on is not None or s.together_reachable or s.relay:
        raise ValueError("reachable_on, together_reachable and relay need reachable")
    further = s.notice_s or s.pass_s or s.owner or s.kinds or s.speed != 1.0 or s.fail_ask
    if further and (s.find != "random" or s.one_way_s):
        raise ValueError("notice_s, pass_s, owner, kinds, speed, fail_ask: only for 'random'")
    if s.notice_s < 0 or s.pass_s < 0:
        raise ValueError("notice_s, pass_s: 0 or more")
    # A service time drawn at random has no speed for these two to change.
    if s.lengths == "formula" and (s.speed != 1.0 or s.owner):
        raise ValueError("speed, owner: need the lengths of requests")
    if not 0 <= s.fail_ask < 1:
        raise ValueError("fail_ask: in [0, 1)")
    if not 0 < s.speed <= 1:
        raise ValueError("speed: in (0, 1]")
    if s.pass_s and s.reachable is None:
        raise ValueError("pass_s needs reachable")
    if s.owner:
        share, hours, factor, no_new = s.owner
        if not (0 <= share < 1 and hours > 0 and 0 < factor <= 1 and 0 <= no_new <= 1):
            raise ValueError("owner: share below 1, hours above 0, factor in (0, 1], share")
    left_out = {}  # home -> until when it is not drawn
    end_counted = (s.warmup_days + s.days) * DAY
    start_counted = s.warmup_days * DAY
    order = 0
    events = []  # (time, order, kind, what, version)

    def push(time, kind, what, version=0):
        nonlocal order
        order += 1
        heapq.heappush(events, (time, order, kind, what, version))

    # One random stream per source, so that two ways of finding a home see the same requests
    # and the same switching.
    def stream(*name):
        return random.Random(f"{seed}:{':'.join(map(str, name))}")

    choice = stream("choice")
    lost_answers = stream("fail")
    now = 0.0
    servers = [Server(i, s.zones[i % len(s.zones)]) for i in range(s.homes)]
    switching = [stream("switch", i) for i in range(s.homes)]
    line = deque()  # requests that wait for any home, in the order of the central list
    # Of every request, and again of the outside users' only: asked, left without an answer,
    # answered after more than FIRST_S, answered below RATE and below FAST tokens/s, and the
    # two verdicts.
    kinds = ("asked", "left", "late", "slow", "not_fast", "good", "fast")
    totals = {f"{who}{kind}": 0 for who in ("", "outside_") for kind in kinds}
    totals |= {"answer_tokens": 0, "busy_s": 0.0, "on_s": 0.0, "load_s": 0.0}
    open_requests = 0  # asked and neither answered nor left
    for who in ("", "outside_"):
        # Of the answered: how many, how many started again, and sums of the seconds waited
        # for a home and waited for the first token.
        totals |= {f"{who}served": 0, f"{who}restarted": 0, f"{who}wait_s": 0.0}
        totals[f"{who}first_token_sum_s"] = 0.0
    ttfts, rates, answers = [], [], []  # answers: seconds from asking to the last token
    # By the hour of the clock that all homes share: asked, good, fast, left, slow, not fast.
    by_hour = [[0] * 6 for _ in range(24)]
    outside_by_hour = [[0] * 6 for _ in range(24)]

    def hour_of(time, zone=0):
        return int(((time / 3600) + zone) % 24)

    def in_window(time, zone=0):
        return ((time / 3600) + zone) % 24 < s.window_h

    def on_share(time, server):
        if s.reachable_on is not None and server.i < s.reachable:
            return s.reachable_on
        if s.window:
            return s.window[0] if in_window(time, server.zone) else s.window[1]
        if s.on_shape:
            return s.on_shape[hour_of(time, server.zone)]
        return s.on

    def stretch(server, time):
        """Seconds until the home would switch again, for the share of this time of day."""
        share = on_share(time, server)
        if share >= 1:
            return math.inf if server.wanted else 1.0
        if share <= 0:
            return 1.0 if server.wanted else math.inf
        mean_on = s.on_hours * 3600
        mean = mean_on if server.wanted else mean_on * (1 - share) / share
        return switching[server.i].expovariate(1 / mean)

    # Bursts of requests: from and until, in order, up to the end of the counted days.
    burst_from, burst_until = [], []
    in_burst = out_of_burst = 1.0
    if s.bursts:
        share, factor, minutes = s.bursts
        if not (0 < share < 1 and factor >= 1 and minutes > 0):
            raise ValueError("bursts: share in (0, 1), factor of 1 or more, minutes above 0")
        out_of_burst = 1 / (share * factor + 1 - share)
        in_burst = factor * out_of_burst
        rng, time = stream("burst"), 0.0
        busy = rng.random() < share
        while time < end_counted:
            mean = minutes * 60 if busy else minutes * 60 * (1 - share) / share
            length = rng.expovariate(1 / mean)
            if busy:
                burst_from.append(time)
                burst_until.append(time + length)
            time, busy = time + length, not busy

    def rate_at(time, per_day, zone):
        rate = usual_rate(time, per_day, zone)
        if not s.bursts:
            return rate
        i = bisect_left(burst_until, time)
        return rate * (in_burst if i < len(burst_from) and burst_from[i] <= time else out_of_burst)

    def usual_rate(time, per_day, zone):
        if s.window:
            return per_day / (s.window_h * 3600) if in_window(time, zone) else 0.0
        if s.day_shape:
            return per_day * s.day_shape[hour_of(time, zone)] / 3600
        return per_day / DAY

    def peak_rate(per_day):
        if s.window:
            peak = per_day / (s.window_h * 3600)
        elif s.day_shape:
            peak = per_day * max(s.day_shape) / 3600
        else:
            peak = per_day / DAY
        return peak * in_burst if s.bursts else peak

    def draw(rng):
        """(prompt tokens, answer tokens, steps after the first token)."""
        if s.lengths == "formula":
            return 0, 0, rng.expovariate(1 / s.service_s)
        if s.lengths == "trace":
            prompt, answer = sample[rng.randrange(len(sample))]
        else:
            prompt = 1000
            answer = 500 if s.lengths == "fixed" else max(1, math.ceil(rng.expovariate(1 / 500)))
        return prompt, answer, float(answer - 1)

    # Sources of requests: the households, then the outside users as one stream for each zone.
    sources = []
    if s.home_per_day > 0:
        sources += [(i, s.home_per_day, servers[i].zone, stream("home", i)) for i in range(s.homes)]
    if s.outsiders > 0:
        for z, zone in enumerate(s.zones):
            here = len(range(z, s.outsiders, len(s.zones)))
            if here:
                sources.append((None, s.outside_per_day * here, zone, stream("outside", z)))

    def next_arrival(k, time):
        owner, per_day, zone, rng = sources[k]
        peak = peak_rate(per_day)
        while True:  # thinning gives the rate of each time of day
            time += rng.expovariate(peak)
            if time >= end_counted:
                return
            if rng.random() * peak <= rate_at(time, per_day, zone):
                push(time, "arrival", k)
                return

    home = home or (None if s.lengths == "formula" else Home("mac_tb5"))
    if s.kinds:
        if s.lengths == "formula":
            raise ValueError("kinds need the lengths of requests")
        made = {(kind, slow): Home(kind, slow) for kind, slow, _ in s.kinds}
    for server in servers:
        server.times, server.cap = home, s.cap
        if s.kinds:
            kind, slow, server.cap = s.kinds[server.i % len(s.kinds)]
            server.times = made[kind, slow]
    for server in servers:
        server.slow = 1 / s.speed
    using = []
    if s.owner:
        using = [stream("owner", i) for i in range(s.homes)]
        share, hours, factor, no_new = s.owner
        for server in servers if share > 0 else ():
            rng = using[server.i]
            server.in_use = rng.random() < share
            if server.in_use:
                server.slow = 1 / s.speed / factor
                server.closed = rng.random() < no_new
            mean = hours * 3600 if server.in_use else hours * 3600 * (1 - share) / share
            push(rng.expovariate(1 / mean), "owner", server)

    for k in range(len(sources)):
        next_arrival(k, 0.0)
    for server in servers:
        server.wanted = switching[server.i].random() < on_share(0.0, server)
        server.on = server.ready = server.wanted
        if math.isfinite(first := stretch(server, 0.0)):
            push(first, "switch", server, 0)
        if s.find == "stale":
            server.shown.append((-math.inf, server.ready, 0))
    # With ``reachable``: counted answers stopped as the last helper went off; the counted time
    # without a helper, and since when there is none; answers that pass through a helper, as
    # neither the asking side nor the answering home is one; and the requests of the households
    # that are helpers. Without it, the totals have no such figures.
    no_helper_from = None
    if s.reachable is not None:
        totals |= {"cut": 0, "no_helper_s": 0.0, "relayed": 0}
        if s.pass_s:  # tokens that helpers passed on, by the hour the request was asked
            totals["passed_tokens_by_hour"] = [0] * 24
        totals |= {"helper_owner_asked": 0, "helper_owner_left": 0}
        limited = not s.relay and s.reachable < s.homes
        if limited and not any(x.on for x in servers[: s.reachable]):
            no_helper_from = 0.0
    # The hours of a home's day at which the share of homes on changes.
    changes = ()
    if s.window:
        changes = (0.0, s.window_h) if s.window[0] != s.window[1] else ()
    elif s.on_shape:
        changes = tuple(h for h in range(24) if s.on_shape[h] != s.on_shape[h - 1])
    for zone in set(s.zones):
        for hour in changes:
            push(((hour - zone) % 24) * 3600 or DAY, "edge", zone)
    if s.together:
        push(s.together[0] * 3600, "together", None)
    busy_at = {}  # computing seconds at the start and at the end of the counted days
    home_busy_at = {}  # with ``kinds``, the same of each home

    def step_s(server, b):
        return 1.0 if s.lengths == "formula" else server.times.step_s[b] * server.slow

    def read_s(server, request):
        if s.lengths == "formula":
            return 0.0
        return server.times.prompt_s(request.prompt) * server.slow

    def counted(begin, end):
        return max(0.0, min(end, end_counted) - max(begin, start_counted))

    def count_steps(server, now):
        """Brings the steps of a home up to ``now``; before its requests change."""
        server.read_share = read_share(server, now)
        totals["load_s"] += server.load * counted(server.at, now)
        if server.read_end is None and server.active:
            b = len(server.active)
            done = (now - server.at) / step_s(server, b)
            server.steps += done
            if s.lengths != "formula":
                totals["busy_s"] += done * server.times.busy_s[b]
                server.busy_s += done * server.times.busy_s[b]
        server.at = now

    def read_share(server, now):
        """Share of the recent time in which the home was reading prompts."""
        kept = math.exp(-(now - server.at) / READ_MEMORY_S)
        return server.read_share * kept + (server.read_end is not None) * (1 - kept)

    def show(server, now):
        """Notes what a list made now would say of a home."""
        if s.find == "stale":
            server.shown.append((now, free(server), server.load))

    def seen(server, then):
        """(has room, requests) of a home as they were at ``then``."""
        while len(server.shown) > 1 and server.shown[1][0] <= then:
            server.shown.popleft()
        time_, room, load = server.shown[0]
        return room, load

    def plan(server, now):
        """When the next answer of a home will be complete."""
        server.version += 1
        if server.read_end is None and server.active:
            left = max(0.0, server.active[0][0] - server.steps)
            seconds = left * step_s(server, len(server.active))
            push(now + seconds, "complete", server, server.version)

    def joins(server, request, now):
        """The prompt has been read: the request takes part in the steps from now on."""
        nonlocal order
        if request.first is None:
            request.first = now
        order += 1
        heapq.heappush(server.active, (server.steps + request.work, order, request))

    def read_next(server, now):
        while server.reading:
            seconds = read_s(server, server.reading[0])
            if seconds > 0:
                server.read_end = now + seconds
                push(server.read_end, "read", server, server.period)
                return
            joins(server, server.reading.popleft(), now)
        server.read_end = None

    def give(server, request, now):
        """A home takes a request."""
        count_steps(server, now)
        request.state, request.home = "running", server.i
        request.queued += now - request.since
        server.reading.append(request)
        if s.lengths != "formula" and request.counted:
            totals["busy_s"] += server.times.prompt_busy_s(request.prompt)
            server.busy_s += server.times.prompt_busy_s(request.prompt)
        if server.read_end is None:
            read_next(server, now)
        plan(server, now)
        show(server, now)

    def free(server):
        if not server.ready:
            return False
        if server.closed:
            return False
        if s.rule_rate is None:
            return server.load < server.cap
        if server.load == 0:  # an empty home always takes a request
            return True
        if server.load >= server.times.most_measured:
            return False
        return (1 - read_share(server, now)) / step_s(server, server.load + 1) >= s.rule_rate

    def fill(server, now):
        """A home with room takes what waits for it: its own requests first if so set."""
        while free(server):
            waiting = None
            for queue in (server.own_line, line):
                while queue and queue[0].state != "waiting":
                    queue.popleft()
                if queue:
                    waiting = queue.popleft()
                    break
            if waiting is None:
                return
            give(server, waiting, now)

    def least_loaded(candidates):
        lowest = min(x.load for x in candidates)
        return choice.choice([x for x in candidates if x.load == lowest])

    def emptiest():
        """The homes with room that hold the fewest requests."""
        if s.rule_rate is not None:
            candidates = [x for x in servers if free(x)]
            if not candidates:
                return candidates
            lowest = min(x.load for x in candidates)
            return [x for x in candidates if x.load == lowest]
        found, lowest = [], s.cap  # the same in one pass, which matters with many homes
        for x in servers:
            if x.ready:
                load = len(x.active) + len(x.reading)
                if load < lowest:
                    found, lowest = [x], load
                elif load == lowest and found:
                    found.append(x)
        return found

    def connected():
        """Whether every user reaches every home: none needs a helper, or one is on."""
        if s.reachable is None or s.relay or s.reachable == s.homes:
            return True
        return any(x.on for x in servers[: s.reachable])

    def has_way(request):
        """Whether any home that is on can be reached from where the request comes."""
        return connected() or (request.owner is not None and servers[request.owner].on)

    def cut(server, now):
        """Takes from a home the answers to others: no helper is left to carry them."""
        gone = [r for _, _, r in server.active if r.owner != server.i]
        gone += [r for r in server.reading if r.owner != server.i]
        if not gone:
            return gone
        count_steps(server, now)
        head_goes = bool(server.reading) and server.reading[0].owner != server.i
        server.active = [entry for entry in server.active if entry[2].owner == server.i]
        heapq.heapify(server.active)
        server.reading = deque(r for r in server.reading if r.owner == server.i)
        if head_goes:
            server.period += 1  # the end of that reading is off
            server.read_end = None
            read_next(server, now)
        plan(server, now)
        show(server, now)
        return gone

    def seek(request, now):
        """One attempt to find a home for a waiting request."""
        own = servers[request.owner] if request.owner is not None else None
        # An answer that had begun fails if there is no way left to start it again.
        if request.restarts and not has_way(request):
            request.state = "left"
            outcome(request, now)
            return
        if s.find == "alone":
            if free(own):
                give(own, request, now)
            else:
                own.own_line.append(request)
            return
        if own is not None and s.own_first:
            if free(own):
                give(own, request, now)
                return
        if s.find == "central":
            candidates = emptiest()
            if candidates:
                give(choice.choice(candidates), request, now)
            elif own is not None and s.own_first:
                own.own_line.append(request)
                line.appendleft(request)
            else:
                line.append(request)
        elif s.find == "stale":
            # The homes with room on the list, those with the fewest requests first.
            shown = [(seen(x, now - s.stale_s), x.i) for x in servers if x.i not in request.tried]
            names = [(load, choice.random(), i) for (room, load), i in shown if room]
            if names:
                i = min(names)[2]
                request.tried.add(i)
                push(now + s.rtt_s, "answer", (request, [i]))
            else:
                request.tried = set()
                push(now + s.retry_s, "retry", request)
        elif s.one_way_s:
            others = [i for i in range(s.homes) if i not in request.tried]
            if not others:
                request.state = "left"
                outcome(request, now)
                return
            quiet = [i for i in others if left_out.get(i, now) > now]
            others = [i for i in others if i not in quiet]
            asked = choice.sample(others, min(s.ask, len(others)))
            asked += choice.sample(quiet, min(s.ask - len(asked), len(quiet)))
            room = []  # what the homes say when the question gets there
            push(now + s.one_way_s, "asked", (asked, room))
            silent = [i for i in asked if not servers[i].on] if s.frozen else []
            wait = s.frozen[0] if silent else 2 * s.one_way_s
            push(now + wait, "replies", (request, room, silent))
        else:  # no center: ask a few homes chosen at random
            among = range(s.homes)
            if own is not None and s.own_first and s.reachable is not None:
                among = [i for i in among if i != own.i]
            asked = choice.sample(among, min(s.ask, len(among)))
            push(now + s.rtt_s, "answer", (request, asked))

    def no_home(request, now):
        """A round of asking that ended without a home."""
        request.asks += 1
        if s.tries and request.asks >= s.tries and not request.restarts:
            request.state = "left"
            outcome(request, now)
        else:
            push(now + s.retry_s, "retry", request)

    def stop(server, now):
        """A home goes off: what it was answering starts again elsewhere."""
        count_steps(server, now)
        lost = [r for _, _, r in server.active] + list(server.reading)
        server.active, server.reading = [], deque()
        server.read_end = None
        server.version += 1
        server.period += 1
        server.on = server.ready = False
        totals["on_s"] += counted(server.on_from, now)
        server.on_s += counted(server.on_from, now)
        # They wait again, the oldest first and before all others.
        lost.sort(key=lambda r: r.arrival)
        show(server, now)
        if s.reachable is not None and server.i < s.reachable and not connected():
            nonlocal no_helper_from
            no_helper_from = now
            for other in servers:
                carried = cut(other, now)
                totals["cut"] += sum(r.counted for r in carried)
                lost += carried
            lost.sort(key=lambda r: r.arrival)
        if s.one_way_s or s.notice_s:  # who sent them notices it later
            later = (s.frozen[1] if s.frozen else s.one_way_s) if s.one_way_s else s.notice_s
            for request in lost:
                request.state = "lost"
                push(now + later, "noticed", (request, server.i))
            return
        # An answer that had begun is not given up: the limit counts until the first start.
        for request in lost:
            request.restarts += 1
            request.state, request.since = "waiting", now
        if s.find == "central":
            line.extendleft(reversed(lost))
            for other in servers:
                fill(other, now)
        elif s.find == "alone":
            server.own_line.extendleft(reversed(lost))
        else:
            for request in lost:
                request.tried = set()
                seek(request, now)

    def start(server, now):
        nonlocal no_helper_from
        if no_helper_from is not None and server.i < s.reachable:
            totals["no_helper_s"] += counted(no_helper_from, now)
            no_helper_from = None
        server.on, server.at, server.on_from = True, now, now
        server.period += 1
        if s.loading and s.lengths != "formula":
            server.ready = False
            push(now + server.times.load_s, "ready", server, server.period)
        else:
            server.ready = True
            fill(server, now)
        show(server, now)

    def apply(server, now):
        """Switches a home to what it would do by itself, unless a common cut holds it off."""
        on = server.wanted and not server.held
        if on and not server.on:
            start(server, now)
        elif server.on and not on:
            stop(server, now)

    def outcome(request, now):
        """Counts a request that is done: answered in full, or given up."""
        nonlocal open_requests
        open_requests -= 1
        if not request.counted:
            return
        outside = request.owner is None
        if s.reachable is not None:
            helper_owner = not outside and request.owner < s.reachable
            totals["helper_owner_asked"] += helper_owner
            totals["helper_owner_left"] += helper_owner and request.finish is None
            if request.finish is not None and request.home != request.owner:
                totals["relayed"] += not helper_owner and request.home >= s.reachable
        hour = hour_of(request.arrival)
        whose = ("", "outside_") if outside else ("",)
        flags = {"asked": True}
        if request.finish is None:
            flags["left"] = True
        else:
            away = s.one_way_s or (s.rtt_s if request.home != request.owner else 0.0)
            if s.pass_s and request.home != request.owner:
                # Neither the asking side nor the answering home is a helper.
                asks = request.owner is None or request.owner >= s.reachable
                if asks and request.home >= s.reachable:
                    away += s.pass_s
                    totals["passed_tokens_by_hour"][hour] += request.answer
            wait = request.first + away - request.arrival
            if s.lengths == "formula" or request.answer < 2:
                rate = math.inf
            else:  # the time lost by starting again is part of it
                rate = (request.answer - 1) / (request.finish - request.first)
            ttfts.append(wait)
            rates.append(rate)
            flags |= {"late": wait > FIRST_S, "slow": rate < RATE, "not_fast": rate < FAST}
            flags |= {
                "good": wait <= FIRST_S and rate >= RATE,
                "fast": wait <= FIRST_S and rate >= FAST,
            }
            answers.append(request.finish + away - request.arrival)
            for who in whose:
                totals[f"{who}served"] += 1
                totals[f"{who}restarted"] += request.restarts > 0
                totals[f"{who}wait_s"] += request.queued
                totals[f"{who}first_token_sum_s"] += wait
            totals["answer_tokens"] += request.answer
        for kind, is_so in flags.items():
            for who in whose:
                totals[f"{who}{kind}"] += is_so
        for table in (by_hour, outside_by_hour) if outside else (by_hour,):
            for i, kind in enumerate(("asked", "good", "fast", "left", "slow", "not_fast")):
                table[hour][i] += flags.get(kind, False)

    while events:
        now, _, kind, what, version = heapq.heappop(events)
        for edge in (start_counted, end_counted):
            if edge not in busy_at and now >= edge:
                for server in servers:
                    count_steps(server, edge)
                busy_at[edge] = totals["busy_s"]
                home_busy_at[edge] = [server.busy_s for server in servers]
        if now >= end_counted and not open_requests:
            break
        if now >= end_counted + 30 * DAY:
            raise RuntimeError(f"{open_requests} requests are still open 30 days after the end")
        if kind == "arrival":
            owner, _, _, rng = sources[what]
            prompt, answer, work = draw(rng)
            next_arrival(what, now)
            if owner is not None and not s.own_asks_when_off and not servers[owner].on:
                continue
            request = Request(now, owner, prompt, answer, work, now >= start_counted)
            request.zone = sources[what][2]
            open_requests += 1
            push(now + s.give_up_s, "give_up", request, 0)
            seek(request, now)
        elif kind == "complete":
            server = what
            if version != server.version:
                continue
            count_steps(server, now)
            server.steps = max(server.steps, server.active[0][0])
            while server.active and server.active[0][0] <= server.steps + 1e-9:
                _, _, request = heapq.heappop(server.active)
                request.state, request.finish = "done", now
                outcome(request, now)
            plan(server, now)
            show(server, now)
            fill(server, now)
        elif kind == "read":
            server = what
            if version != server.period or server.read_end is None or now < server.read_end:
                continue
            count_steps(server, now)
            joins(server, server.reading.popleft(), now)
            read_next(server, now)
            plan(server, now)
        elif kind == "give_up":
            request = what
            if request.state == "waiting" and request.restarts == version:
                request.state = "left"
                outcome(request, now)
        elif kind == "answer":
            request, asked = what
            if request.state != "waiting":
                continue
            own = servers[request.owner] if request.owner is not None else None
            candidates = [servers[i] for i in asked if free(servers[i])]
            if s.fail_ask:
                # A number is drawn for every home; the sender's own home needs no message.
                candidates = [
                    x
                    for x in candidates
                    if lost_answers.random() >= s.fail_ask or x.i == request.owner
                ]
            if s.reachable is not None and not connected():
                candidates = [x for x in candidates if x.i == request.owner]
            if own is not None and s.own_first and free(own):
                give(own, request, now)
            elif candidates:
                give(least_loaded(candidates), request, now)
            elif s.find == "stale":
                seek(request, now)
            else:
                no_home(request, now)
        elif kind == "asked":
            asked, room = what
            for i in asked:
                if servers[i].on:
                    left_out.pop(i, None)
            room += [(servers[i].load, i) for i in asked if free(servers[i])]
        elif kind == "replies":
            request, room, silent = what
            if s.leave_out_s is not None:
                for i in silent:
                    left_out[i] = now + s.leave_out_s
            if request.state != "waiting":
                continue
            order_of = [i for _, _, i in sorted((load, choice.random(), i) for load, i in room)]
            if order_of:
                push(now + s.one_way_s, "there", (request, order_of))
            else:
                no_home(request, now)
        elif kind == "there":
            request, homes_with_room = what
            if request.state != "waiting":
                continue
            server, rest = servers[homes_with_room[0]], homes_with_room[1:]
            if free(server):
                give(server, request, now)
                continue
            # Refused, or no sign of life: the sender learns it, then tries the next one.
            silent = s.frozen and not server.on
            back = s.frozen[1] - s.one_way_s if silent else s.one_way_s
            if silent and s.leave_out_s is not None:
                until = now + back + s.leave_out_s
                left_out[server.i] = max(until, left_out.get(server.i, until))
            if rest:
                push(now + back + s.one_way_s, "there", (request, rest))
            else:
                no_home(request, now + back)
        elif kind == "noticed":
            request, lost_by = what
            request.restarts += 1
            request.state, request.since = "waiting", now
            request.tried.add(lost_by)
            if s.leave_out_s is not None:
                left_out[lost_by] = now + s.leave_out_s
            seek(request, now)
        elif kind == "owner":
            server = what
            share, hours, factor, no_new = s.owner
            count_steps(server, now)
            server.in_use = not server.in_use
            old, server.slow = server.slow, 1 / s.speed / (factor if server.in_use else 1.0)
            server.closed = server.in_use and using[server.i].random() < no_new
            if server.read_end is not None and server.slow != old:
                server.read_end = now + (server.read_end - now) * server.slow / old
                push(server.read_end, "read", server, server.period)
            plan(server, now)
            if not server.closed:
                fill(server, now)
            mean = hours * 3600 if server.in_use else hours * 3600 * (1 - share) / share
            push(now + using[server.i].expovariate(1 / mean), "owner", server)
        elif kind == "retry":
            if what.state == "waiting":
                seek(what, now)
        elif kind == "switch":
            server = what
            if version != server.turn:
                continue
            server.wanted = not server.wanted
            apply(server, now)
            if math.isfinite(following := stretch(server, now)):
                push(now + following, "switch", server, server.turn)
        elif kind == "edge":
            # Only as many homes switch as the change of the share needs, so that the share
            # holds from now on; the others keep their state.
            for server in servers:
                if server.zone != what:
                    continue
                old, new = on_share(now - 1, server), on_share(now + 1, server)
                if new > old and not server.wanted:
                    server.wanted = switching[server.i].random() < (new - old) / (1 - old)
                elif new < old and server.wanted:
                    server.wanted = switching[server.i].random() >= (old - new) / old
                server.turn += 1  # the switch planned with the old share is off
                apply(server, now)
                if math.isfinite(following := stretch(server, now + 1)):
                    push(now + following, "switch", server, server.turn)
            push(now + DAY, "edge", what)
        elif kind == "together":
            _, share, hours = s.together
            of = s.reachable if s.together_reachable else s.homes
            hit = stream("together", int(now // DAY)).sample(range(of), round(share * of))
            for i in hit:
                servers[i].held += 1
                apply(servers[i], now)
            push(now + hours * 3600, "release", hit)
            push(now + DAY, "together", None)
        elif kind == "release":
            for i in what:
                servers[i].held -= 1
                apply(servers[i], now)
        elif kind == "ready":
            server = what
            if version == server.period and server.on:
                server.ready = True
                fill(server, now)
                show(server, now)

    if open_requests:
        raise RuntimeError(f"{open_requests} requests were neither answered nor left")
    if no_helper_from is not None:
        totals["no_helper_s"] += counted(no_helper_from, math.inf)
    for server in servers:
        if server.on:
            totals["on_s"] += counted(server.on_from, math.inf)
            server.on_s += counted(server.on_from, math.inf)
        if end_counted not in busy_at:
            count_steps(server, end_counted)
    totals["busy_s"] = busy_at.get(end_counted, totals["busy_s"]) - busy_at.get(start_counted, 0.0)
    if s.kinds:  # computing and time on by kind of home, for the electricity
        by_kind = totals["by_kind"] = {}
        for server in servers:
            entry = by_kind.setdefault(server.times.kind, {"busy_s": 0.0, "on_s": 0.0})
            entry["on_s"] += server.on_s
            first, last = home_busy_at.get(start_counted), home_busy_at.get(end_counted)
            entry["busy_s"] += (last[server.i] if last else server.busy_s) - (
                first[server.i] if first else 0.0
            )
    ttfts.sort()
    rates.sort()
    answers.sort()

    def quantile(values, q):
        return values[min(len(values) - 1, int(q * len(values)))] if values else None

    totals |= {
        "first_token_p50_s": quantile(ttfts, 0.5),
        "first_token_p95_s": quantile(ttfts, 0.95),
        # A request of one answer token has no speed: it counts as fast enough.
        "rate_p5": quantile([r for r in rates if math.isfinite(r)], 0.05),
        "rate_p50": quantile([r for r in rates if math.isfinite(r)], 0.5),
        "answer_p95_s": quantile(answers, 0.95),
        "by_hour": by_hour,
        "outside_by_hour": outside_by_hour,
    }
    return totals


def run_one(setting: Setting, seed: int, kind: dict):
    """Totals of one run; ``kind``: {"kind", "slow"} of the homes, and "load_s" if it is not
    the usual one."""
    sample = times = None
    if setting.lengths == "trace":
        sample = json.loads(TRACES.read_text())["sample_of_prompt_and_answer_tokens"]
    if setting.lengths != "formula":
        times = Home(kind["kind"], kind["slow"], load_s=kind.get("load_s"))
    return simulate(setting, seed, times, sample)
