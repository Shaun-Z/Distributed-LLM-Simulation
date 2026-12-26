"""Homes behind simulated routers, connected by Yggstack. One run each, about a minute at most.

    trial.py pairs                    which homes reach each other; Nebula beside it
    trial.py members                  newcomers, strangers, lost helpers, no reachable home
    trial.py start one|both           seconds until two homes find each other, 8 separate groups
    trial.py queue                    12 connections at the same moment
    trial.py homes WAY DELAY LOSS     times of the homes program (../homes/home.py)
    trial.py cut WAY WHAT             an interruption during an answer
    trial.py crowd                    a home with 24 answers goes off; all look for a new home

WAY: "helper" (both homes behind "new" routers, a third one passes the data on) or "direct" (the
second home lets connections in). DELAY: one way between two homes, in ms. LOSS: in percent.
WHAT: restart-first, restart-second, move-first, move-second, helper-lost.
Options: --links FOLDER (see links.py), --default-wait (Yggstack's own wait between attempts).
Prints one JSON object. It holds no text of a request, no name and no secret.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "two_computers"))
import first  # noqa: E402
import links  # noqa: E402
import network  # noqa: E402
import second  # noqa: E402

FIRST, SECOND, HELPER, HELPER_2 = 11, 12, 21, 22
OFFERED = 18700  # port of a homes program in the Yggstack network
SOCKS_PORT = 1080
MARK = "a-text-to-look-for"

# Answers every connection.
ANSWER = """
import socket, threading
s = socket.create_server(("0.0.0.0", 8000))
def one(c):
    c.settimeout(3)
    try:
        c.recv(99); c.sendall(b"ok")
    except OSError:
        pass
    c.close()
while True:
    threading.Thread(target=one, args=(s.accept()[0],)).start()
"""
# Asks until there is an answer or the time is over; prints the seconds, or None.
ASK = """
import socket, sys, time
begin = time.monotonic()
while time.monotonic() - begin < float(sys.argv[3]):
    try:
        c = socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=2)
        c.settimeout(2)
        c.sendall(sys.argv[4].encode())
        if c.recv(9) == b"ok":
            print(round(time.monotonic() - begin, 2))
            break
        c.close()
    except OSError:
        pass
    time.sleep(0.05)
else:
    print(None)
"""


def python(code):
    return ["python3", "-I", "-c", code]


# One question a second until any reply. Needed: if only one home asks, the two sometimes do not
# find each other for a long time (trial.py start one).
KNOCK = """
import socket, sys, time
while True:
    try:
        c = socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=5)
        c.sendall(b"GET / HTTP/1.0\\r\\n\\r\\n")
        if c.recv(9):
            break
    except OSError:
        pass
    time.sleep(1)
"""
# Connections at the same moment, through a forwarded port or the SOCKS proxy; seconds of each.
QUEUE = """
import socket, sys, threading, time
way, address = sys.argv[1:3]
took = []
def one():
    begin = time.monotonic()
    c = socket.create_connection(("127.0.0.1", 9000 if way == "port" else 1080))
    c.settimeout(30)
    if way == "socks":
        c.sendall(bytes([5, 1, 0])); c.recv(2)
        to = socket.inet_pton(socket.AF_INET6, address) + (8000).to_bytes(2, "big")
        c.sendall(bytes([5, 1, 0, 4]) + to); c.recv(99)
    c.sendall(b"?")
    assert c.recv(9) == b"ok"
    took.append(round(time.monotonic() - begin, 2))
all_of_them = [threading.Thread(target=one) for _ in range(12)]
for t in all_of_them: t.start()
for t in all_of_them: t.join()
print(sorted(took))
"""


def seconds_until_answer(home, port, limit_s, address="127.0.0.1", text="?"):
    asking = home.start(
        [*python(ASK), address, port, limit_s, text], stdout=subprocess.PIPE, text=True
    )
    told = asking.communicate()[0].strip()
    return None if told == "None" else float(told)


def pairs(args, folder):
    """All combinations of kinds; one helper; 20 ms between homes."""
    helper = network.Home(HELPER, "open")
    homes = [network.Home(30 + 2 * n + i, k) for n, k in enumerate(network.KINDS) for i in range(2)]
    internet = network.Internet([helper, *homes], delay_ms=20)
    everyone = [helper, *homes]
    ygg = {h.k: links.Yggstack(args.links, folder, h, [helper]) for h in everyone}
    neb = {h.k: links.Nebula(args.links, folder, h, [helper]) for h in everyone}
    neb[HELPER].start()
    ygg[HELPER].start()
    for h in homes:
        h.start(python(ANSWER))
        reaches = [(9000 + o.k, ygg[o.k], 8000) for o in homes if o is not h]
        ygg[h.k].start([(8000, 8000)], reaches)
        neb[h.k].start()
    time.sleep(3)
    out = []
    for n, a in enumerate(network.KINDS):
        for m, b in enumerate(network.KINDS[n:], start=n):
            one, other = homes[2 * n], homes[2 * m + 1]
            row = {"homes": [a, b]}
            ways = (("Yggstack", 9000 + other.k, "127.0.0.1"), ("Nebula", 8000, neb[other.k]))
            for name, port, at in ways:
                at = getattr(at, "address", at)
                took = seconds_until_answer(one, port, 8, at)
                before = helper.received()
                for _ in range(3):
                    seconds_until_answer(one, port, 3, at)
                # Three questions are more than 1500 bytes; signs of life of the links are less.
                through = helper.received() - before
                way = "none" if took is None else "helper" if through > 1500 else "direct"
                row[name] = {"first answer, s": took, "way": way, "bytes at the helper": through}
            out.append(row)
    return {"pairs": out, "internet": internet.end()}


def members(args, folder):
    """Who gets in, and what happens without a helper."""
    helper, helper_2 = (network.Home(k, "open") for k in (HELPER, HELPER_2))
    known, home, stranger = (network.Home(k, "new") for k in (31, 32, 33))
    lone, lone_2 = (network.Home(k, "same") for k in (34, 35))
    everyone = [helper, helper_2, known, home, stranger, lone, lone_2]
    internet = network.Internet(everyone, delay_ms=20, look_for=MARK)
    out, count = {}, iter(range(100))

    def ygg(h, helpers, uses_tls=True, **settings):
        place = Path(folder) / f"m{next(count)}"
        place.mkdir()
        member = links.Yggstack(args.links, place, h, helpers)
        member.settings |= settings
        if not uses_tls:  # so that only the encryption between the two ends is left
            for key in ("Listen", "Peers"):
                member.settings[key] = [
                    x.replace("tls:", "tcp:").replace(":4242", ":4243")
                    for x in member.settings[key]
                ]
        member._save()
        return member

    def end(*all_members):
        for member in all_members:
            member.stop()

    home.start(python(ANSWER))
    lone_2.start(python(ANSWER))
    time.sleep(0.5)

    # The two homes know different helpers; the helpers know each other.
    h1, h2 = ygg(helper, []), ygg(helper_2, [helper])
    b, a = ygg(home, [helper_2]), ygg(known, [helper])
    for m in (h1, h2):
        m.start()
    b.start([(8000, 8000)])
    a.start([], [(9000, b, 8000)])
    out["newcomer knows one helper, the other home knows another: first answer, s"] = (
        seconds_until_answer(known, 9000, 10)
    )
    h1.stop()
    out["its only known helper is lost: answer within 10 s"] = seconds_until_answer(known, 9000, 10)
    end(a, b, h2)

    # Both know both helpers.
    h1, h2 = ygg(helper, []), ygg(helper_2, [helper])
    b, a = ygg(home, [helper, helper_2]), ygg(known, [helper, helper_2])
    for m in (h1, h2):
        m.start()
    b.start([(8000, 8000)])
    a.start([], [(9000, b, 8000)])
    seconds_until_answer(known, 9000, 10)
    h1.stop()
    out["both know two helpers, one is lost: answer after, s"] = seconds_until_answer(
        known, 9000, 20
    )
    end(a, b, h2)

    # The helper lets only known homes connect. A second helper without a list knows it.
    h1, h2 = ygg(helper, []), ygg(helper_2, [helper])
    b, a, s = ygg(home, [helper]), ygg(known, [helper]), ygg(stranger, [helper])
    h1.allow([a, b, h2])
    for m in (h1, h2):
        m.start()
    b.start([(8000, 8000)])
    a.start([], [(9000, b, 8000)])
    s.start([], [(9000, b, 8000)])
    out["helper with a list: known home, first answer, s"] = seconds_until_answer(known, 9000, 10)
    out["helper with a list: stranger, answer within 8 s"] = seconds_until_answer(stranger, 9000, 8)
    s.stop()
    s2 = ygg(stranger, [helper_2])
    s2.start([], [(9000, b, 8000)])
    out["stranger through a second helper without a list: first answer, s"] = seconds_until_answer(
        stranger, 9000, 8
    )
    end(s2, a, b, h2, h1)

    # The homes have a group password; the helpers do not and need not know it.
    word = {"GroupPassword": "made for this test only"}
    h1 = ygg(helper, [])
    b, a, s = ygg(home, [helper], **word), ygg(known, [helper], **word), ygg(stranger, [helper])
    h1.start()
    b.start([(8000, 8000)])
    a.start([], [(9000, b, 8000)])
    s.start([], [(9000, b, 8000)])
    out["group password: known home, first answer, s"] = seconds_until_answer(known, 9000, 10)
    out["group password: stranger, answer within 8 s"] = seconds_until_answer(stranger, 9000, 8)
    end(s, a, b, h1)

    # Nobody can be reached from outside: each is told the other's outside address.
    a, b = ygg(lone, []), ygg(lone_2, [])
    a.settings["Peers"] = [f"tls://{lone_2.outside}:4242?maxbackoff=5s"]
    b.settings["Peers"] = [f"tls://{lone.outside}:4242?maxbackoff=5s"]
    for m in (a, b):
        m.settings["Listen"] = ["tls://0.0.0.0:4242"]
        m._save()
    b.start([(8000, 8000)])
    a.start([], [(9000, b, 8000)])
    out["no home reachable from outside: answer within 15 s"] = seconds_until_answer(lone, 9000, 15)
    end(a, b)

    # What a helper is given: without TLS on the way to it, only the end-to-end encryption is left.
    h1 = ygg(helper, [], uses_tls=False)
    b, a = ygg(home, [helper], uses_tls=False), ygg(known, [helper], uses_tls=False)
    h1.start()
    b.start([(8000, 8000)])
    a.start([], [(9000, b, 8000)])
    out["marked text sent through a helper, no TLS: first answer, s"] = seconds_until_answer(
        known, 9000, 10, text=MARK
    )
    end(a, b)
    helper.start(python(ANSWER))
    time.sleep(0.5)
    seconds_until_answer(known, 8000, 5, helper.address, MARK)  # as a check, without Yggstack
    out["internet"] = internet.end()
    out["expected packets with the text"] = "1 from the check without Yggstack, 0 from Yggstack"
    return out


def start(args, folder):
    """Eight groups of a helper and two homes behind "new" routers, 60 ms, new keys for each."""
    groups = [
        [network.Home(100 + n, "open"), network.Home(30 + 2 * n, "new"), network.Home(31 + 2 * n, "new")]
        for n in range(8)
    ]  # fmt: skip
    internet = network.Internet([h for group in groups for h in group], 60)
    asking = []
    for helper, a, b in groups:
        h, one, two = (
            links.Yggstack(args.links, folder, x, [] if x is helper else [helper])
            for x in (helper, a, b)
        )
        h.start()
        for home, me, other in ((a, one, two), (b, two, one)):
            home.start(python(ANSWER))
            me.start([(8000, 8000)], [(9000, other, 8000)])
        asking.append((a, b))
    time.sleep(1)
    with ThreadPoolExecutor(16) as pool:
        first_side = [pool.submit(seconds_until_answer, a, 9000, 40) for a, _ in asking]
        if args.who == "both":
            for _, b in asking:
                pool.submit(seconds_until_answer, b, 9000, 40)
        took = [x.result() for x in first_side]
    return {"seconds until the first answer (none within 40 s: null)": took,
            "internet": internet.end()}  # fmt: skip


def queue(args, folder):
    helper, a, b = (network.Home(k, x) for k, x in ((21, "open"), (11, "new"), (12, "new")))
    internet = network.Internet([helper, a, b], 60)
    h, one, two = (
        links.Yggstack(args.links, folder, x, [] if x is helper else [helper])
        for x in (helper, a, b)
    )
    b.start(python(ANSWER))
    h.start()
    two.start([(8000, 8000)], [(9000, one, 8000)])
    one.start([], [(9000, two, 8000)], socks=1080)
    b.start([*python(KNOCK), 9000])
    if seconds_until_answer(a, 9000, 40) is None:
        raise RuntimeError("no connection")
    out = {}
    for way in ("port", "socks"):
        told = a.start([*python(QUEUE), way, two.address], stdout=subprocess.PIPE, text=True)
        out[f"12 at once, {way}, s"] = json.loads(told.communicate()[0])
    return out | {"internet": internet.end()}


def through_socks(config, others):
    """The settings of the first home with the addresses of the others in Yggstack's network."""
    homes = [
        h | {"url": f"http://[{others[h['name']].address}]:{OFFERED}"} for h in config["homes"]
    ]
    return config | {"homes": homes, "socks_port": SOCKS_PORT}


class TwoHomes:
    """The homes program in two homes: the user and first.py in the first one."""

    def __init__(self, args, folder, delay_ms, loss):
        self.args, self.folder = args, Path(folder)
        direct = args.way == "direct"
        self.a = network.Home(FIRST, "new")
        self.b = network.Home(SECOND, "open" if direct else "new")
        helpers = [] if direct else [network.Home(HELPER, "open")]
        if args.command == "cut" and args.what == "helper-lost":
            helpers.append(network.Home(HELPER_2, "open"))
        self.internet = network.Internet([self.a, self.b, *helpers], delay_ms, loss, args.seed)
        known = [self.b] if direct else helpers
        wait = "" if args.default_wait else "?maxbackoff=5s"
        self.helpers = [links.Yggstack(args.links, folder, h, helpers[:n], wait)
                        for n, h in enumerate(helpers)]  # fmt: skip
        one, two = (links.Yggstack(args.links, folder, h, known, wait) for h in (self.a, self.b))
        for helper in self.helpers:
            helper.start()
        two.start([(OFFERED, second.SECOND_PORT)], [(second.FIRST_PORT, one, OFFERED)])
        one.start(
            [(OFFERED, second.FIRST_PORT)], [(second.SECOND_PORT, two, OFFERED)], socks=SOCKS_PORT
        )
        self.links = [one, two]
        self.b.start([*python(KNOCK), second.FIRST_PORT])
        self.test = self.folder / "test"
        first.prepare(self.test)
        there = self.test / "homes-two"
        # A setting of home.py; second.py has no option for it.
        text = (there / "second.py").read_text()
        line = '        "most_at_once": 1,\n'
        assert text.count(line) == 1
        changed = text.replace(line, f'{line}        "ask_s": {args.ask_s},\n')
        (there / "second.py").write_text(changed)
        usual = second.settings

        def settings(*given, **more):
            config = usual(*given, **more) | {"ask_s": args.ask_s}
            return config if args.port else through_socks(config, {"second": two})

        second.settings = settings
        self.program = self.b.start(
            [sys.executable, "-I", "-B", there / "second.py"],
            stdout=open(self.folder / "second.txt", "wb"),  # noqa: SIM115
            stderr=subprocess.STDOUT,
        )

    def join_first(self):
        """From now on this process is in the first home."""
        with open(f"/run/netns/{self.a.space}") as space:
            os.setns(space.fileno(), os.CLONE_NEWNET)


def homes(args, folder):
    two = TwoHomes(args, folder, args.delay, args.loss)
    outside = open("/proc/thread-self/ns/net")  # noqa: SIM115
    two.join_first()
    test = first.Test(two.test)

    async def work():
        await first.connected(test, 30)
        return await asyncio.wait_for(first.measure(test, args.count), 100)

    with test.home:
        result = asyncio.run(work())
    os.setns(outside.fileno(), os.CLONE_NEWNET)
    return {"result": result, "internet": two.internet.end()}


# Prints each change of the number of requests that the home on this computer answers.
WATCH = """
import json, sys, time, urllib.request
key = open(sys.argv[1]).read().strip()
last = None
while True:
    ask = urllib.request.Request("http://127.0.0.1:18702/homes/room", headers={"authorization": "Bearer " + key})
    try:
        load = json.load(urllib.request.urlopen(ask, timeout=2))["load"]
    except OSError:
        load = None
    if load != last:
        print(json.dumps([time.monotonic(), load]), flush=True)
        last = load
    time.sleep(0.03)
"""  # noqa: E501


def cut(args, folder):
    """The second home answers; then something happens. The answer has 1000 pieces, 24 s."""
    two = TwoHomes(args, folder, args.delay, args.loss)
    seen_there = open(two.folder / "watch.txt", "w+")  # noqa: SIM115
    two.b.start([*python(WATCH), two.test / "homes-two" / "homes.secret"], stdout=seen_there)
    happened = {}

    def happen():
        happened["at"] = time.monotonic()
        what, _, which = args.what.partition("-")
        home = {"first": two.a, "second": two.b}.get(which)
        if what == "move":
            home.new_address()
        elif what == "restart":
            home.router_off()
            time.sleep(3)
            home.router_on()
        else:  # the helper that carries the answer
            before = [h.home.received() for h in two.helpers]
            time.sleep(0.5)
            grown = [h.home.received() - n for h, n in zip(two.helpers, before, strict=True)]
            happened.update(at=time.monotonic(), helpers=sorted(grown))
            two.helpers[grown.index(max(grown))].stop()

    async def play(test):
        await first.connected(test, 30)
        async with test.asker() as asker, test.user("first") as user:

            def on_piece(pieces):
                if len(pieces) == 100:
                    happened["task"] = asyncio.get_running_loop().run_in_executor(None, happen)
                return False

            async with test.busy(asker, "first"):
                answer = asyncio.create_task(first.ask(user, "Say something long.", 1000, on_piece))
                await test.load_is(asker, "second", 1)
            result = await answer
            await happened["task"]
            await asyncio.sleep(1)
            return result, test.record(result["number"])

    # The router commands must run outside the first home, so its program gets a thread of its own
    # process only: the event loop runs in the first home, the executor thread stays outside.
    outside = open("/proc/thread-self/ns/net")  # noqa: SIM115
    keep = happen

    def happen():  # noqa: F811
        os.setns(outside.fileno(), os.CLONE_NEWNET)
        keep()

    two.join_first()
    test = first.Test(two.test)
    with test.home:
        result, record = asyncio.run(play(test))
    os.setns(outside.fileno(), os.CLONE_NEWNET)
    at, pieces = happened["at"], result["pieces"]
    gaps = [(b[0] - a[0], n) for n, (a, b) in enumerate(zip(pieces, pieces[1:], strict=False))]
    longest, n = max(gaps)
    notice = [t for t, _, text in pieces if text == first.program.NOTICE]
    seen_there.seek(0)
    states = [json.loads(line) for line in seen_there]
    free = [t for t, load in states if t > at and load == 0]
    return {
        "user sees nothing, longest, s": round(longest, 2),
        "it begins after the event, s": round(pieces[n][0] - at, 2),
        "all pieces, without the notice": len(pieces) - len(notice),
        "completed": result["done"] and not result["errors"],
        "started again": record["restarts"],
        "notice after the event, s": [round(t - at, 2) for t in notice],
        "answered by": [[a["home"], a["end"]] for a in record["answers"]],
        "whole answer took, s": round(pieces[-1][0] - result["sent"], 1),
        "second home computes until, s after the event": round(free[0] - at, 2) if free else None,
        "second home's last state": states[-1][1],
        "bytes in 0.5 s at the helper left and the helper lost": happened.get("helpers"),
        "internet": two.internet.end(),
    }


def crowd(args, folder):
    """The users' home, one that answers all 24, and two more that start with room later."""
    others = {"second": second.SECOND_PORT, "third": 18703, "fourth": 18704}
    users, many = network.Home(FIRST, "new"), 24
    rest = {name: network.Home(SECOND + n, "new") for n, name in enumerate(others)}
    helper = network.Home(HELPER, "open")
    internet = network.Internet([helper, users, *rest.values()], args.delay, args.loss, args.seed)
    h = links.Yggstack(args.links, folder, helper)
    one = links.Yggstack(args.links, folder, users, [helper])
    ygg = {name: links.Yggstack(args.links, folder, x, [helper]) for name, x in rest.items()}
    h.start()
    for name, home in rest.items():
        ygg[name].start([(OFFERED, second.SECOND_PORT)], [(second.FIRST_PORT, one, OFFERED)])
        home.start([*python(KNOCK), second.FIRST_PORT])
    one.start(
        [(OFFERED, second.FIRST_PORT)],
        [(port, ygg[name], OFFERED) for name, port in others.items()],
        socks=SOCKS_PORT,
    )
    test_folder = Path(folder) / "test"
    first.prepare(test_folder)
    there = test_folder / "homes-two"
    for name, old, new in (
        ("second.py", '"most_at_once": 1,', f'"most_at_once": {many}, "most_for_one": {many},'),
        ("steady.py", "STEP_S = 0.020, 0.024", "STEP_S = 0.020, 0.127"),  # as a full home
    ):
        text = (there / name).read_text()
        assert text.count(old) == 1
        (there / name).write_text(text.replace(old, new))
    for name in rest:
        shutil.copytree(there, Path(folder) / name)
        (Path(folder) / name / "homes.secret").write_text(secrets.token_hex(32))

    def start_home(name):
        rest[name].start(
            [sys.executable, "-I", "-B", Path(folder) / name / "second.py"],
            stdout=open(Path(folder) / f"{name}.txt", "wb"),  # noqa: SIM115
            stderr=subprocess.STDOUT,
        )

    start_home("second")
    usual = second.settings

    def settings(*given, **more):
        homes = [
            {
                "name": n,
                "url": f"http://127.0.0.1:{port}",
                "secret_file": str(Path(folder) / n / "homes.secret"),
            }
            for n, port in others.items()
        ]
        config = usual(*given, **more) | {"homes": homes, "ask_s": args.ask_s}
        return config if args.port else through_socks(config, ygg)

    second.settings = settings
    outside = open("/proc/thread-self/ns/net")  # noqa: SIM115

    def from_outside(work, *given):
        def there():
            os.setns(outside.fileno(), os.CLONE_NEWNET)
            return work(*given)

        return asyncio.get_running_loop().run_in_executor(None, there)

    async def play(test):
        test.ports |= others
        await first.connected(test, 30)
        new_text, ended = {}, {}
        async with test.asker() as asker, test.user("first") as user, test.busy(asker, "first"):

            async def one_user(n):
                await asyncio.sleep(n * 4 * args.delay / 1000 * 1.5)

                def on_piece(pieces):
                    if len(pieces) > 1 and pieces[-2][2] == first.program.NOTICE:
                        new_text[n] = pieces[-1][0]
                        return True  # this user has seen enough
                    return False

                try:
                    result = await first.ask(user, "Say something long.", 2000, on_piece)
                    ended[n] = result["status"]
                except first.httpx.HTTPError as failure:
                    ended[n] = type(failure).__name__

            asking = [asyncio.create_task(one_user(n)) for n in range(many)]
            await test.until(
                "24 answers in the second home",
                lambda: is_load(test, asker, many),
                60,
            )
            for name in ("third", "fourth"):
                await from_outside(start_home, name)

            # Ask in the homes themselves, so that no connection from here to them is open yet.
            for name in ("third", "fourth"):
                path = Path(folder) / f"{name}.txt"
                while "READY" not in path.read_text():
                    await asyncio.sleep(0.1)
            await from_outside(rest["second"].router_off)
            at = time.monotonic()
            await asyncio.wait(asking, timeout=40)
            for task in asking:
                task.cancel()
            await asyncio.gather(*asking, return_exceptions=True)
            return at, new_text, ended

    async def is_load(test, asker, load):
        now = await test.room(asker, "second")
        return now is not None and now["load"] == load

    with open(f"/run/netns/{users.space}") as space:
        os.setns(space.fileno(), os.CLONE_NEWNET)
    test = first.Test(test_folder)
    with test.home:
        at, new_text, ended = asyncio.run(play(test))
    os.setns(outside.fileno(), os.CLONE_NEWNET)
    took = sorted(round(t - at, 2) for t in new_text.values())
    return {
        "new text after the event, s, of 24 users": took,
        "without new text within 40 s": many - len(took),
        "ended otherwise": {n: e for n, e in ended.items() if n not in new_text},
        "internet": internet.end(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("pairs", "members", "start", "queue", "homes", "cut", "crowd"):
        sub = commands.add_parser(name)
        sub.add_argument("--links", type=Path, required=True)
        sub.add_argument("--default-wait", action="store_true")
        sub.add_argument("--seed", type=int, default=1)
    commands.choices["start"].add_argument("who", choices=("one", "both"))
    for name in ("homes", "cut"):
        commands.choices[name].add_argument("way", choices=("helper", "direct"))
    for name in ("homes", "cut", "crowd"):
        text = "ask_s of home.py: longest wait for the question whether a home has room"
        commands.choices[name].add_argument("--ask-s", type=float, default=2, help=text)
        text = "ask through a forwarded port, not through Yggstack's SOCKS port"
        commands.choices[name].add_argument("--port", action="store_true", help=text)
    sub = commands.choices["homes"]
    sub.add_argument("delay", type=float)
    sub.add_argument("loss", type=float)
    sub.add_argument("--count", type=int, default=12)
    sub = commands.choices["cut"]
    events = "restart-first restart-second move-first move-second helper-lost".split()
    sub.add_argument("what", choices=events)
    for name in ("cut", "crowd"):
        commands.choices[name].add_argument("--delay", type=float, default=60)
        commands.choices[name].add_argument("--loss", type=float, default=0)
    args = parser.parse_args()
    args.links = args.links.resolve()

    def inside():
        os.umask(0o077)
        given = {k: v for k, v in vars(args).items() if k != "links"}
        out = given | {"load before": float(os.environ["LOAD"])}
        with tempfile.TemporaryDirectory(prefix="home-routers-") as folder:
            try:
                out |= globals()[args.command](args, folder)
            except Exception as failure:
                logs = [p.read_text()[-300:] for p in Path(folder).glob("*/log.txt")]
                out["failed"] = f"{type(failure).__name__}: {failure}"
                print("\n".join(logs), file=sys.stderr)
        out["load after"] = round(os.getloadavg()[0], 1)
        print(json.dumps(out), flush=True)

    network.closed_network(inside)


if __name__ == "__main__":
    main()
