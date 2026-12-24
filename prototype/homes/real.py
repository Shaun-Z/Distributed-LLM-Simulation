"""Three homes with a real model on this computer: does the program work with llama.cpp?

    python prototype/homes/real.py LLAMA_SERVER MODEL.gguf FOLDER

FOLDER gets result.json (times and outcomes, no text of prompts or answers; this file is
experiments/homes_program/real-model.json), texts.json with the answers, records and logs.
Shows a streamed answer, a request that is passed on, and homes that go off in the middle of an
answer, and measures what the program adds. Each model server gets 4 processor threads and no
graphics card. The speed of the answers says nothing about real homes.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import home as program  # noqa: E402
from group import Group  # noqa: E402
from measure import quiet_cpus, spread  # noqa: E402

DELAY_MS = 30.0
NOTES = [
    "'outside the answering program and its model server': from sending to the first text, without"
    " the time between the arrival at the answering program and its first text. For 'passed on' it"
    " contains the simulated internet.",
    "The difference of the medians is not a good measure of the program when the times of the"
    " model server itself vary much; compare 'first text'.",
    "'first text s' of 'home is killed' and 'home is silent' is that of the first attempt;"
    " 'longest gap s' is the longest pause that the user saw. The line about the home that went"
    " off counts as one piece.",
]


class RealGroup(Group):
    def __init__(self, server, model, cpus, *args, **settings):
        super().__init__(*args, **settings)
        self.server, self.model, self.cpus = server, model, cpus

    def start_server(self, name):
        # 4 threads, wherever there is room: tied to 4 fixed processor threads they would all wait
        # whenever another program takes one of these. Without --poll 0 they wait by computing.
        cpus = ",".join(map(str, self.cpus))
        command = ["taskset", "-c", cpus, self.server, "-m", self.model, "--offline"]
        command += ["--poll", "0", "--poll-batch", "0"]
        command += ["--host", "127.0.0.1", "--port", str(self.server_port[name])]
        command += ["--threads", "4", "--threads-batch", "4", "--threads-http", "4"]
        command += ["--parallel", "2", "--ctx-size", "8192", "--device", "none"]
        with open(self.folder / f"server-{name}.log", "ab") as out:
            self.processes[f"server-{name}"] = subprocess.Popen(
                command,
                stdout=out,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                # No graphics card, and none of the settings of this shell.
                env={"PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": "", "HOME": str(self.folder)},
            )

    def wait_loaded(self, limit_s=60):
        end = time.monotonic() + limit_s
        for name in self.names:
            url = f"http://127.0.0.1:{self.server_port[name]}/health"
            while True:
                try:
                    if httpx.get(url, trust_env=False).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                if time.monotonic() > end:
                    raise RuntimeError(f"the model server of {name} did not start")
                time.sleep(0.1)


async def ask(client, question, tokens, on_text=None):
    """One streamed request: the text and the time of each piece from the sending on."""
    data = {
        "model": "any",
        "messages": [{"role": "user", "content": question}],
        "max_tokens": tokens,
        "temperature": 0,
        "stream": True,
    }
    start, pieces, done = time.monotonic(), [], False
    result = {"status": None, "number": None, "sent": time.time()}
    async with client.stream("POST", "/v1/chat/completions", json=data) as reply:
        result |= {"status": reply.status_code, "number": reply.headers.get("x-homes-request")}
        async for line in reply.aiter_lines():
            if line == "data: [DONE]":
                done = True
            elif line.startswith("data: "):
                chunk = json.loads(line[6:])
                for choice in chunk.get("choices") or ():
                    if text := (choice.get("delta") or {}).get("content"):
                        pieces.append((time.monotonic() - start, text))
                        if on_text:
                            on_text(len(pieces))
    return result | {"done": done, "pieces": pieces, "text": "".join(t for _, t in pieces)}


async def wait_for(what, check, limit_s=10):
    """The first true value of ``check``, or an error that says what was missing."""
    end = time.monotonic() + limit_s
    while not (found := check()):
        if time.monotonic() > end:
            raise RuntimeError(f"{what}: not within {limit_s} s")
        await asyncio.sleep(0.02)
    return found


async def shown(result, group, home):
    """What a user saw, next to the program's record of it."""
    number = result["number"]
    # The record is written just after the answer has ended.
    record = await wait_for(
        f"the record of request {number} in {home}.jsonl",
        lambda: next((r for r in group.records(home) if r["id"] == number), None),
    )
    times = [t for t, _ in result["pieces"]]
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    return {
        "status": result["status"],
        "ended properly": result["done"],
        "pieces": len(times),
        "first text s": round(times[0], 3) if times else None,
        "last text s": round(times[-1], 3) if times else None,
        "longest gap s": round(max(gaps), 3) if gaps else None,
        "outcome": record["outcome"],
        "answered by": [[a["home"], a["end"]] for a in record["answers"]],
        "asked": [t["asked"] for t in record["tries"]],
        "line about the home that went off": program.NOTICE in result["text"],
        "text": result["text"],
    }


async def show(group):
    """The three things a user should see."""
    story = "Write a long story about a lighthouse keeper and a whale."
    out = {}
    async with group.user("a") as a, group.user("entry") as entry:
        out["streamed by the own home"] = await shown(
            await ask(a, "Name three rivers in Europe and say one thing about each.", 80),
            group,
            "a",
        )
        # The own home answers one request at a time here; the second one is passed on.
        first = asyncio.create_task(ask(a, story, 200))
        await wait_for("home a at work", lambda: first.done() or group.room("a")["load"])
        second = await ask(a, "What is the capital of Portugal? Answer in one sentence.", 40)
        out["own home busy"] = await shown(await first, group, "a")
        out["passed on"] = await shown(second, group, "a")

        for how, number in (("killed", signal.SIGKILL), ("silent", signal.SIGSTOP)):
            hit = {}
            gone = [] if how == "killed" else out["home is killed"]["went off"]
            on = [n for n in group.names if n not in gone]

            def off(count, hit=hit, number=number, on=on):
                if count == 30 and not hit:
                    name = next((n for n in on if group.room(n)["load"]), None)
                    if name is None:
                        raise RuntimeError("no home is answering")
                    group.signal(name, number)
                    hit["home"] = name

            result = await shown(await ask(entry, story, 120, off), group, "entry")
            out[f"home is {how}"] = result | {"went off": [hit["home"]]}
    return out


async def cost(group, count):
    """The time to the first text on three ways, in turn, one request at a time."""
    key = {"authorization": "Bearer none"}
    # The home "a" is also the model server that is asked directly.
    server = f"http://127.0.0.1:{group.server_port['a']}"
    order = random.Random(1)
    first, gap, numbers = {}, {}, {}
    async with (
        httpx.AsyncClient(base_url=server, headers=key, timeout=60, trust_env=False) as direct,
        group.user("a") as own,
        group.user("entry") as passed,
    ):
        ways = {"directly": direct, "own home": own, "passed on": passed}
        for n in range(count + 1):
            for way in order.sample(list(ways), 3):
                # Another beginning each time, so that no prompt is kept from an earlier request.
                question = f"{order.randrange(10**9)}: count from one to thirty in words."
                got = await ask(ways[way], question, 24)
                assert got["status"] == 200 and got["done"], got
                if n:  # the first round opens the connections
                    times = [t for t, _ in got["pieces"]]
                    first.setdefault(way, []).append(times[0])
                    numbers.setdefault(way, []).append((got["number"], times[0]))
                    gap.setdefault(way, []).append((times[-1] - times[0]) / (len(times) - 1))
    await asyncio.sleep(1)  # until all records are written
    there = {r["id"]: r for n in group.names for r in group.records(n) if r["kind"] == "home"}
    users = {r["id"]: r for n in ("a", "entry") for r in group.records(n) if r["kind"] == "user"}

    def outside(way):
        """What is left of the time to the first text without the part at the model server."""
        for number, took in numbers[way]:
            (answer,) = users[number]["answers"]
            got = there[number]["got"] if number in there else answer["sent"]
            yield took - ((there.get(number) or answer)["first"] - got)

    return {
        "outside the answering program and its model server": {
            w: spread(outside(w)) for w in ("own home", "passed on")
        },
        "first text": {w: spread(v) for w, v in first.items()},
        "time for each piece": {w: spread(v) for w, v in gap.items()},
        "added until the first text, ms (difference of the medians)": {
            w: round(1000 * (statistics.median(first[w]) - statistics.median(first["directly"])), 1)
            for w in ("own home", "passed on")
        },
        "of which internet for passed on, ms": 4 * DELAY_MS,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server")
    parser.add_argument("model")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--server-archive", help="the file the server came in, for its checksum")
    parser.add_argument("--server-address", help="where it came from")
    parser.add_argument("--model-address", help="where the model came from")
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, quiet_cpus(4))  # the programs of the homes, the relay and this one
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    args.folder.mkdir(parents=True)
    names = ["a", "b", "c"]
    settings = dict(entry=True, delay_ms=DELAY_MS, most_at_once=1)
    with RealGroup(args.server, args.model, cpus, args.folder, names, **settings) as group:
        group.wait_loaded()
        load = [os.getloadavg()[0]]
        out = {"cost": asyncio.run(cost(group, args.count)), "shown": asyncio.run(show(group))}
        load.append(os.getloadavg()[0])
    texts = {name: case.pop("text") for name, case in out["shown"].items()}
    (args.folder / "texts.json").write_text(json.dumps(texts, indent=1))
    result = {
        "what": "Three homes with a real model on one computer. Shows that the program works and"
        " what time it adds; the speed of the answers says nothing about real homes.",
        "written_by": f"prototype/homes/real.py --count {args.count}",
        "date": time.strftime("%Y-%m-%d"),
        "program_sha256": {
            f: sha256(Path(__file__).parent / f)
            for f in ("home.py", "group.py", "relay.py", "measure.py", "real.py")
        },
        "model_server": {
            "version": version(args.server),
            "address": args.server_address,
            "sha256_of_the_archive": args.server_archive and sha256(args.server_archive),
        },
        "model": {"address": args.model_address, "sha256": sha256(args.model)},
        "setting": {
            "homes": len(names),
            "at_most_at_once": settings["most_at_once"],
            "threads_for_each_model_server": 4,
            "one_way_delay_ms": DELAY_MS,
            "requests_on_each_way": args.count,
            "load_average_before_and_after": [round(x) for x in load],
            "processor_threads_of_the_computer": os.cpu_count(),
        },
        "notes": NOTES,
        **out,
    }
    (args.folder / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def version(server):
    said = subprocess.run([server, "--version"], capture_output=True, text=True, timeout=30)
    return next(x for x in (said.stdout + said.stderr).splitlines() if x.startswith("version"))


if __name__ == "__main__":
    main()
