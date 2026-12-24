"""A model server without a model: the OpenAI chat interface with the times of a home.

The times are those of the simulation (experiments/home_times.json, read by
experiments/homes_sim.Home): prompts are read one at a time, while one is read no answer
advances, and otherwise every request gets one token in a step that is as long as the number
of requests makes it. A prompt has as many tokens as words, an answer as many as max_tokens.

    python prototype/homes/standin.py PORT [--kind mac_tb5] [--speed 1]
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import time
from collections import deque
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.homes_sim import Home  # noqa: E402


class Engine:
    def __init__(self, times, speed=1.0):
        self.times, self.speed = times, speed
        self.reading, self.active = deque(), []
        self.wake = asyncio.Event()

    async def run(self):
        clock = asyncio.get_running_loop().time
        at = clock()
        while True:
            self.active = [r for r in self.active if r["left"] > 0 and not r["gone"]]
            while self.reading and self.reading[0]["gone"]:
                self.reading.popleft()
            if not self.reading and not self.active:
                self.wake.clear()
                await self.wake.wait()
                at = clock()
                continue
            # ``at`` adds up the wanted times, so that late wake-ups do not add up.
            if self.reading:
                served = [self.reading.popleft()]
                at += self.times.prompt_s(served[0]["prompt"]) / self.speed
                self.active += served
            else:
                served = list(self.active)
                at += self.times.step_s[len(served)] / self.speed
            await asyncio.sleep(max(0, at - clock()))
            for request in served:
                request["left"] -= 1
                request["out"].put_nowait((time.time(), clock() - at))


def make_app(times, speed=1.0):
    engine = Engine(times, speed)

    async def lifespan(app):
        task = asyncio.create_task(engine.run())
        yield
        task.cancel()

    app = FastAPI(lifespan=contextlib.asynccontextmanager(lifespan))

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": "stand-in", "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        words = sum(len(m["content"].split()) for m in body["messages"])
        job = {"prompt": words, "left": body["max_tokens"], "out": asyncio.Queue(), "gone": False}
        engine.reading.append(job)
        engine.wake.set()

        async def tokens():
            try:
                for n in range(body["max_tokens"]):
                    made, late = await job["out"].get()
                    last = n + 1 == body["max_tokens"]
                    # "made" is when the token existed, "late" how much too late by the times
                    # above: measure.py reads the delay of the program and of this one from them.
                    chunk = {
                        "object": "chat.completion.chunk",
                        "made": made,
                        "late": late,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": f"w{n} "},
                                "finish_reason": "length" if last else None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                job["gone"] = True

        return StreamingResponse(tokens(), media_type="text/event-stream")

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("--kind", default="mac_tb5")
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()
    uvicorn.run(
        make_app(Home(args.kind), args.speed),
        host="127.0.0.1",
        port=args.port,
        log_level="warning",
        access_log=False,
        timeout_keep_alive=620,
    )


if __name__ == "__main__":
    main()
