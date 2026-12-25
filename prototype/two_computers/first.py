"""The test between two computers, seen from the first one (the server). See README.md.

    python prototype/two_computers/first.py prepare FOLDER   # makes FOLDER/homes-two
    python prototype/two_computers/first.py check FOLDER     # is the other computer there?
    python prototype/two_computers/first.py test FOLDER      # times, a long answer, a full home
    python prototype/two_computers/first.py cut FOLDER       # the connection is cut meanwhile
    python prototype/two_computers/first.py model FOLDER LLAMA_SERVER MODEL.gguf

The results are FOLDER/result-*.json. They hold times and outcomes only: no text, no names or
addresses. All times are differences on the clock of one computer, so the two clocks may differ.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import secrets
import shutil
import signal
import statistics
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
PROGRAM = HERE.parent / "homes" / "home.py"
sys.path[:0] = [str(HERE), str(PROGRAM.parent)]
import home as program  # noqa: E402
import second  # noqa: E402

FILES = ("second.py", "steady.py", "start.sh", "limited.sh", "requirements.txt")
ALIVE_S = 2.0


def prepare(folder):
    folder.mkdir(mode=0o700)  # fails if it exists
    there = folder / "homes-two"
    there.mkdir(mode=0o700)
    for name in FILES:
        shutil.copyfile(HERE / name, there / name)
    shutil.copyfile(PROGRAM, there / "home.py")
    for name in ("homes.secret", "user.secret"):
        path = there / name
        path.touch(mode=0o600)
        path.write_text(secrets.token_hex(32) + "\n")
    print(f"ready: {there}")


def spread(values):
    """Median, 95 % value and largest of times in seconds, in ms."""
    values = sorted(values)
    return {
        "median_ms": round(1000 * statistics.median(values), 2),
        "p95_ms": round(1000 * values[min(len(values) - 1, int(0.95 * len(values)))], 2),
        "most_ms": round(1000 * values[-1], 2),
        "count": len(values),
    }


class Test:
    """The home of this computer, and users of both homes."""

    def __init__(self, folder, command=None):
        there = folder / "homes-two"
        here = folder / "here"
        here.mkdir(mode=0o700, exist_ok=True)
        for name in ("log.txt", "records.jsonl"):
            (here / name).unlink(missing_ok=True)
        key = here / "user.secret"
        if not key.exists():
            key.touch(mode=0o600)
            key.write_text(secrets.token_hex(32) + "\n")
        port = second.any_port()
        command = command(port) if command else [sys.executable, str(HERE / "steady.py"), str(port)]
        config = second.settings(
            "first",
            second.FIRST_PORT,
            "second",
            second.SECOND_PORT,
            port,
            records=str(here / "records.jsonl"),
            alive_s=ALIVE_S,
        )
        given = {
            "HOMES_SECRET_FILE": str(there / "homes.secret"),
            "HOMES_USER_KEY_FILE": str(key),
        }
        if not second.is_free(second.FIRST_PORT):
            sys.exit(f"port {second.FIRST_PORT} is in use on this computer")
        self.home = second.Home(here, PROGRAM, config, command, given)
        self.keys = {"first": key.read_text().strip()}
        self.keys["second"] = (there / "user.secret").read_text().strip()
        self.ports = {"first": second.FIRST_PORT, "second": second.SECOND_PORT}

    def user(self, name):
        """A user of this home, or of the other one (through the SSH connection)."""
        return httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{self.ports[name]}",
            headers={"authorization": f"Bearer {self.keys[name]}"},
            timeout=httpx.Timeout(60, connect=5),
            trust_env=False,
        )

    def asker(self):
        """For questions about room, as one home asks another."""
        return httpx.AsyncClient(
            headers={"authorization": f"Bearer {self.home.secret}"}, timeout=5, trust_env=False
        )

    def record(self, number):
        path = self.home.folder / "records.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        return next((r for r in rows if r["id"] == number and r["kind"] == "user"), None)

    async def room(self, asker, name):
        try:
            reply = await asker.get(f"http://127.0.0.1:{self.ports[name]}/homes/room")
            return reply.json() if reply.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return None

    async def until(self, what, check, limit_s=15.0):
        end = time.monotonic() + limit_s
        while not (found := await check()):
            if time.monotonic() > end:
                raise RuntimeError(f"{what}: not within {limit_s:g} s")
            await asyncio.sleep(0.05)
        return found

    async def load_is(self, asker, name, load):
        async def check():
            now = await self.room(asker, name)
            return now is not None and now["load"] == load

        await self.until(f"{load} requests in the {name} home", check)

    @contextlib.asynccontextmanager
    async def busy(self, asker, name):
        """A home that is full, because another user has a long answer there."""
        await self.load_is(asker, name, 0)
        async with self.user(name) as user:
            other = asyncio.create_task(ask(user, "Tell a very long story.", 20_000))
            try:
                await self.load_is(asker, name, 1)
                yield
            finally:
                other.cancel()
                await asyncio.gather(other, return_exceptions=True)


async def ask(client, text, tokens, on_piece=None):
    """One streamed request. ``pieces``: (time seen here, seconds since the request came to the
    model server by the clock there, text)."""
    data = {"messages": [{"role": "user", "content": text}], "max_tokens": tokens}
    result = {"pieces": [], "done": False, "alive": 0, "errors": 0}
    result["sent"] = time.monotonic()
    data |= {"stream": True, "temperature": 0}
    async with client.stream("POST", "/v1/chat/completions", json=data) as reply:
        result |= {"status": reply.status_code, "number": reply.headers.get("x-homes-request")}
        async for line in reply.aiter_lines():
            if line == "data: [DONE]":
                result["done"] = True
            elif line.startswith(":"):
                result["alive"] += 1
            elif line.startswith("data: "):
                chunk = json.loads(line[6:])
                result["errors"] += "error" in chunk
                for choice in chunk.get("choices") or ():
                    if piece := (choice.get("delta") or {}).get("content"):
                        result["pieces"].append((time.monotonic(), chunk.get("after"), piece))
                        if on_piece and on_piece(result["pieces"]):
                            return result
    return result


def first_text(result):
    """Seconds from sending to the first text, without the part inside the model server."""
    seen, after, _ = result["pieces"][0]
    return seen - result["sent"] - (after or 0)


def stream_of(result):
    """Whether a stream came evenly."""
    pieces = result["pieces"]
    gaps = [b[0] - a[0] for a, b in zip(pieces, pieces[1:], strict=False)]
    out = {"pieces": len(pieces), "ended properly": result["done"], "between two": spread(gaps)}
    out["pauses over 0.2 s"] = sum(g > 0.2 for g in gaps)
    if pieces[0][1] is not None:
        # Both clocks run equally fast; what differs is where they start. So only the delay
        # beyond that of the fastest piece can be told.
        late = [seen - after for seen, after, _ in pieces]
        out["later than the fastest piece"] = spread(x - min(late) for x in late)
    return out


async def questions(test, asker, name, count):
    """The time of a question and its answer: the round trip and a little work of the program."""
    took = []
    for _ in range(count):
        start = time.monotonic()
        if await test.room(asker, name) is None:
            raise RuntimeError(f"the {name} home does not answer")
        took.append(time.monotonic() - start)
    return took


async def measure(test, count):
    out = {"times": {}, "long answer": {}, "own home full": {}}
    async with test.asker() as asker, test.user("first") as here, test.user("second") as there:
        users = {"first": here, "second": there}
        await questions(test, asker, "first", 3)
        await questions(test, asker, "second", 3)
        near, far = [], []
        rows = {"answered here": [], "first to second": [], "second to first": []}

        async def one(way, user):
            result = await ask(user, "Say something short.", 10)
            if result["status"] != 200 or not result["done"]:
                raise RuntimeError(f"{way}: a request failed (status {result['status']})")
            rows[way].append(result)
            near.extend(await questions(test, asker, "first", 1))
            far.extend(await questions(test, asker, "second", 1))

        for _ in range(count + 1):
            await one("answered here", here)
        for name, way in (("first", "first to second"), ("second", "second to first")):
            async with test.busy(asker, name):
                for _ in range(count + 1):
                    await one(way, users[name])
                result = await ask(users[name], "Say something long.", 400)
                out["long answer"][way] = stream_of(result)
        trip = statistics.median(far) - statistics.median(near)
        out["round trip between the computers"] = {
            "question and answer, other computer": spread(far),
            "question and answer, this computer": spread(near),
            "difference of the medians, ms": round(1000 * trip, 2),
        }
        # How often a message crosses the network until the first text is here. A user of the
        # second home sits here in this test, which adds a round trip.
        for way, trips in (("answered here", 0), ("first to second", 2), ("second to first", 3)):
            took = [first_text(r) for r in rows[way][1:]]
            out["times"][way] = {
                "until the first text, without the model server": spread(took),
                "round trips in it": trips,
                "without these round trips, median ms": round(
                    1000 * (statistics.median(took) - trips * trip), 2
                ),
                "first request, ms": round(1000 * first_text(rows[way][0]), 1),
            }
        await asyncio.sleep(0.5)
        for way in ("answered here", "first to second"):
            took = [test.record(r["number"]) for r in rows[way]]
            out["own home full"][way] = {
                name: sum(r["answers"][-1]["home"] == name for r in took)
                for name in ("first", "second")
            }
    return out


async def cut(test, wait_s):
    """A long answer comes from the second computer; somebody cuts the connection."""
    async with test.asker() as asker, test.user("first") as user:
        seen = {}

        def on_piece(pieces):
            if "notice" not in seen:
                if pieces[-1][2] == program.NOTICE:
                    seen["notice"] = len(pieces) - 1
            else:
                return len(pieces) > seen["notice"] + 50  # enough of the new answer
            return False

        async with test.busy(asker, "first"):
            answer = asyncio.create_task(ask(user, "Say something long.", 20_000, on_piece))
            await test.load_is(asker, "second", 1)
        print(
            "An answer is coming from the second computer now.\n"
            f"Please CUT THE CONNECTION now (waiting for {wait_s / 60:.0f} minutes at most).",
            flush=True,
        )
        try:
            result = await asyncio.wait_for(answer, wait_s)
        except TimeoutError:
            raise RuntimeError("the connection was not cut") from None
        if "notice" not in seen:
            raise RuntimeError("the answer ended before the connection was cut")
        cut_at = time.monotonic()
        pieces, n = result["pieces"], seen["notice"]
        await asyncio.sleep(0.5)
        record = test.record(result["number"])
        out = {
            "pieces before": n,
            "from the last text until it was noticed, s": round(pieces[n][0] - pieces[n - 1][0], 3),
            "from the last text until new text, s": round(pieces[n + 1][0] - pieces[n - 1][0], 3),
            "answered by": [[a["home"], a["end"]] for a in record["answers"]],
            "started again": record["restarts"],
        }
        print(json.dumps(out, indent=1), flush=True)
        print("Noticed. If you open the connection again, I look whether it works.", flush=True)

        async def back():
            return await test.room(asker, "second")

        try:
            await test.until("the connection", back, wait_s)
        except RuntimeError:
            return out | {"connected again": False}
        out |= {"connected again": True, "again after, s": round(time.monotonic() - cut_at, 1)}
        # The first home leaves a silent one out for 30 s, but with no other home it asks it.
        await test.load_is(asker, "second", 0)
        async with test.busy(asker, "first"):
            result = await ask(user, "Say something short.", 10)
        await asyncio.sleep(0.5)
        record = test.record(result["number"])
        out["passed on again"] = result["done"] and record["answers"][-1]["home"] == "second"
        return out


async def with_model(test):
    """Real answers in both directions; the times are those of these computers and this model."""
    out = {}
    async with test.asker() as asker, test.user("first") as here, test.user("second") as there:
        for name, user in (("first", here), ("second", there)):
            async with test.busy(asker, name):
                result = await ask(user, "Name three rivers in Europe.", 60)
            if not result["pieces"]:
                raise RuntimeError(f"no answer (status {result['status']})")
            other = "second" if name == "first" else "first"
            out[f"{name} home full, answered by the {other}"] = {
                "first text, s": round(result["pieces"][0][0] - result["sent"], 3),
                **stream_of(result),
            }
    return out


async def connected(test, limit_s):
    async with test.asker() as asker:

        async def there():
            return await test.room(asker, "second")

        now = await there()
        if now is None:
            print("Waiting for the second computer ...", flush=True)
            now = await test.until("the second computer", there, limit_s)
        if now["model"] != second.MODEL_NAME:
            raise RuntimeError("this is another program")
        print("The second computer is there.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "check", "test", "cut", "model"):
        commands.add_parser(name).add_argument("folder", type=Path)
    commands.choices["test"].add_argument("--count", type=int, default=60)
    commands.choices["cut"].add_argument("--name", default="cut", help="result-NAME.json")
    commands.choices["model"].add_argument("server")
    commands.choices["model"].add_argument("model")
    for name in ("check", "test", "cut", "model"):
        commands.choices[name].add_argument("--wait", type=float, default=600, help="seconds")
    args = parser.parse_args()
    folder = args.folder.resolve()
    if args.command == "prepare":
        return prepare(folder)
    command = None
    if args.command == "model":

        def command(port):
            return second.llama(args.server, args.model, port)

    # Stopped early, it still stops its home and model server.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGHUP, signal.default_int_handler)
    test = Test(folder, command)
    name = args.name if args.command == "cut" else args.command
    try:
        with test.home:
            asyncio.run(connected(test, args.wait))
            if args.command == "check":
                return None
            if args.command == "test":
                out = asyncio.run(measure(test, args.count))
            elif args.command == "cut":
                out = asyncio.run(cut(test, args.wait))
            else:
                out = asyncio.run(with_model(test))
    except (RuntimeError, httpx.HTTPError) as failure:
        sys.exit(f"stopped: {failure or type(failure).__name__}")
    except KeyboardInterrupt:
        sys.exit("stopped early")
    text = json.dumps(out, indent=1)
    (folder / f"result-{name}.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
