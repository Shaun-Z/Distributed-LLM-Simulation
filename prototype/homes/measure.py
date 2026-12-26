"""Measures the program of a home with stand-in model servers on this computer.

    python prototype/homes/measure.py delay FOLDER            # what the program itself adds
    python prototype/homes/measure.py run LIST.json FOLDER    # a list of requests, in real time

``run`` writes requests.jsonl (one line for each request, times in seconds from the start) and
summary.json. The homes that the list switches off are killed together with their model server.
``--speed 4`` makes every time of the setting, delays included, four times shorter.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import signal
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from group import Group  # noqa: E402


def quiet_cpus(count):
    """The processor threads that were least busy in the last second."""

    def busy():
        rows = [x.split() for x in Path("/proc/stat").read_text().splitlines()]
        rows = [r for r in rows if r[0][:3] == "cpu" and r[0] != "cpu"]
        return {int(r[0][3:]): sum(map(int, r[1:4])) for r in rows}

    before = busy()
    time.sleep(1)
    after = busy()
    allowed = os.sched_getaffinity(0)
    return sorted(allowed, key=lambda c: after[c] - before[c])[:count]


def spread(values, digits=2):
    """Median, 95 % value and largest of times in seconds, in ms."""
    values = sorted(values)
    if not values:
        return None

    def at(share):
        return round(1000 * values[min(len(values) - 1, int(share * len(values)))], digits)

    return {"median_ms": at(0.5), "p95_ms": at(0.95), "most_ms": at(1), "count": len(values)}


async def send(client, prompt, answer):
    """One request; the time it was sent, its number, and for each token (seen, made, late)."""
    data = {
        "messages": [{"role": "user", "content": "w " * prompt}],
        "max_tokens": answer,
        "stream": True,
    }
    result = {"sent": time.time(), "number": None, "status": None, "tokens": [], "done": False}
    try:
        async with client.stream("POST", "/v1/chat/completions", json=data) as reply:
            result["status"] = reply.status_code
            result["number"] = reply.headers.get("x-homes-request")
            async for line in reply.aiter_lines():
                if line == "data: [DONE]":
                    result["done"] = True
                elif line.startswith("data: "):
                    chunk = json.loads(line[6:])
                    if "made" in chunk:
                        result["tokens"].append((time.time(), chunk["made"], chunk["late"]))
    except httpx.HTTPError as failure:
        result["status"] = type(failure).__name__
    return result


# --------------------------------------------------------------------------------------


async def one_by_one(client, count, answer):
    results = [await send(client, 10, answer) for _ in range(count + 1)]
    return results[0], results[1:]  # the first one opens the connections


def delay(folder, count=60, answer=10):
    """Requests one after another, on three ways to the same stand-in."""
    table = {}
    for delay_ms in (0.0, 30.0):
        place = folder / f"relay-{delay_ms:g}ms"
        place.mkdir(parents=True)
        with Group(place, ["a"], entry=True, delay_ms=delay_ms) as g:

            async def ways(g=g):
                key = {"authorization": "Bearer none"}
                server = f"http://127.0.0.1:{g.server_port['a']}"
                got = {}
                async with (
                    httpx.AsyncClient(base_url=server, headers=key, trust_env=False) as direct,
                    g.user("a") as own,
                    g.user("entry") as passed,
                ):
                    got["straight to the model server"] = await one_by_one(direct, count, answer)
                    got["through the own home"] = await one_by_one(own, count, answer)
                    got["passed on to another home"] = await one_by_one(passed, count, answer)
                return got

            got = asyncio.run(ways())
            there = {r["id"]: r["got"] for r in g.records("a") if r["kind"] == "home"}
            for way, (opening, results) in got.items():
                assert all(r["done"] and len(r["tokens"]) == answer for r in results)
                row = {
                    "to first token": spread(r["tokens"][0][0] - r["sent"] for r in results),
                    "to first token, first request": round(
                        1000 * (opening["tokens"][0][0] - opening["sent"]), 1
                    ),
                    "each token, from made to seen": spread(
                        seen - made for r in results for seen, made, _ in r["tokens"]
                    ),
                }
                if way.startswith("passed"):
                    row["from the user until the other home has it"] = spread(
                        there[r["number"]] - r["sent"] for r in results
                    )
                table[f"{way}, {delay_ms:g} ms each way between homes"] = row
    (folder / "delay.json").write_text(json.dumps(table, indent=1))
    return table


# --------------------------------------------------------------------------------------


def run(path, folder, speed=1.0):
    plan = json.loads(Path(path).read_text())
    setting, requests = plan["setting"], plan["requests"]
    folder.mkdir(parents=True)
    names = [str(n) for n in range(setting["homes"])]
    settings = {
        "own_first": False,
        "most_at_once": setting["at_most_at_once"],
        "most_for_one": setting["at_most_at_once"],  # one program asks for all users here
        "ask": setting["homes_asked"],
        "rounds": setting["tries"],
        "retry_s": setting["retry_s"] / speed,
        "give_up_s": setting["give_up_s"] / speed,
        "ask_s": 1.0 / speed,
        "alive_s": 2.0 / speed,
        "silence_s": 6.0 / speed,
        "leave_out_s": 30.0 / speed,
        "health_s": 2.0 / speed,
        "answer_s": 1800.0 / speed,  # LIMIT_S of experiments/homes_predict.py
        # High enough not to matter here:
        "first_token_s": 600.0,
        "next_token_s": 600.0,
        "most_open": 5000,
        "most_answer_tokens": max(r["answer"] for r in requests),
        "most_body_bytes": 2 * max(r["prompt"] for r in requests) + 1000,
    }
    freeze = setting.get("off_means") == "freeze"  # as after a power cut: silent, not closed
    switched = []
    delay_ms = 1000 * setting["one_way_delay_s"] / speed
    with Group(folder, names, entry=True, delay_ms=delay_ms, speed=speed, **settings) as g:

        async def play():
            async with g.user("entry") as entry:
                start = time.time() + 1

                async def one(request):
                    await asyncio.sleep(start + request["t"] / speed - time.time())
                    home = request["home"]
                    if home is None:
                        return await send(entry, request["prompt"], request["answer"])
                    async with g.user(str(home)) as user:
                        return await send(user, request["prompt"], request["answer"])

                async def off(event):
                    await asyncio.sleep(start + event["t"] / speed - time.time())
                    how = signal.SIGSTOP if freeze else signal.SIGKILL
                    g.signal(str(event["home"]), how)
                    switched.append({"home": event["home"], "t": (time.time() - start) * speed})

                work = [one(r) for r in requests] + [off(e) for e in plan["off"]]
                return start, (await asyncio.gather(*work))[: len(requests)]

        start, seen = asyncio.run(play())
        time.sleep(1)
        loads = {n: g.room(n)["load"] for n in names if int(n) not in {e["home"] for e in switched}}
        loads = {n: load for n, load in loads.items() if load}
        cpu = processor_seconds(g)
    users = {r["id"]: r for n in g.programs for r in g.records(n) if r["kind"] == "user"}
    homes = {(r["id"], n): r for n in names for r in g.records(n) if r["kind"] == "home"}

    def since(t):
        return None if t is None else round((t - start) * speed, 4)

    rows = []
    for request, result in zip(requests, seen, strict=True):
        row = {**request, "arrived": None, "outcome": f"no answer: {result['status']}"}
        if record := users.get(result["number"]):
            answers = [
                {
                    "home": a["home"],
                    "sent": since(a["sent"]),
                    # Unknown (null) for a home that was killed: accepted is one way later.
                    "got": since(homes.get((record["id"], a["home"]), {}).get("got")),
                    "accepted": since(a.get("accepted")),
                    "lost": since(a.get("lost")),
                    "first": since(a["first"]),
                    "last": since(a["last"]),
                    "chunks": a["chunks"],
                    "silence": a.get("silence"),  # longest, in real seconds
                    "end": a["end"],
                }
                for a in record["answers"]
            ]
            row |= {
                "arrived": since(record["t"]),
                "outcome": record["outcome"],
                "restarts": record["restarts"],
                "tries": [
                    {**t, "t": since(t["t"]), "told": since(t["told"])} for t in record["tries"]
                ],
                "answers": answers,
            } | as_predicted(answers, since(record["t"]), record)
        rows.append(row | {"end": since(result["tokens"][-1][0]) if result["tokens"] else None})
    with open(folder / "requests.jsonl", "w") as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)
    tokens = [t for r in seen for t in r["tokens"]]
    outcomes = [r["outcome"] for r in rows]
    went = {str(e["home"]): e["t"] for e in switched}
    answers = [a for r in rows for a in r.get("answers", ())]
    lost = [a for a in answers if a["end"].startswith("lost")]
    alive_s = 2.0 / speed
    summary = {
        "list": str(path),
        "speed": speed,
        "off": switched,
        "outcomes": {o: outcomes.count(o) for o in sorted(set(outcomes))},
        "restarted": sum(1 for r in rows if r.get("restarts")),
        # Both must be 0, or the speed is too high for this computer:
        "restarted without a home going off": sum(1 for a in lost if a["home"] not in went),
        "answers with a sign of life over 50 % late": sum(
            1 for a in answers if (a["silence"] or 0) > 1.5 * alive_s
        ),
        # Real milliseconds; the way through the relay (delay_ms / speed) is part of the first.
        "one_way_delay_ms": delay_ms,
        "each token, from made to seen": spread(seen - made for seen, made, _ in tokens),
        "each token, made too late by": spread(late for _, _, late in tokens),
        "places not given back": loads,
        "requests answered twice at once": twice(homes),
        "processor_seconds": cpu,
        "seconds": round(time.time() - start, 1),
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def twice(homes):
    """How many requests two homes, both on, were answering at the same time."""
    spans = {}
    for (number, _), r in homes.items():
        spans.setdefault(number, []).append((r["got"], r["last"] or r["got"]))
    return sum(
        any(b[0] < a[1] for a, b in itertools.pairwise(sorted(times))) for times in spans.values()
    )


def as_predicted(answers, arrived, record):
    """The names that experiments/homes_predict.py uses for the same things."""
    done = record["outcome"] == "done"
    waited, since = 0.0, arrived
    for a in answers:  # until the reply that got it a place
        waited += a["sent"] - since
        since = a["lost"]
    firsts = [a["first"] for a in answers if a["first"] is not None]
    in_vain = len(record["tries"]) - len(answers)
    return {
        "left": not done,
        "taken_by": int(answers[-1]["home"]) if done else None,
        "first_token_s": firsts[0] if done else None,
        "last_token_s": answers[-1]["last"] if done else None,
        "waited_s": round(waited, 4) if done else None,
        "asks": len(record["tries"]),
        "asks_in_vain": in_vain,
    }


def processor_seconds(group):
    """What each program used so far; killed ones are missing."""
    used = {}
    for name, process in group.processes.items():
        if process.poll() is None:
            fields = Path(f"/proc/{process.pid}/stat").read_text().rsplit(")", 1)[1].split()
            used[name] = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    return used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("delay").add_argument("folder", type=Path)
    playing = commands.add_parser("run")
    playing.add_argument("list", type=Path)
    playing.add_argument("folder", type=Path)
    playing.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()
    os.sched_setaffinity(0, quiet_cpus(16))
    if args.command == "delay":
        result = delay(args.folder)
    else:
        result = run(args.list, args.folder, args.speed)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
