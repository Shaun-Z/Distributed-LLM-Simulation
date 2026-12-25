"""A model server without a model: 20 ms to read, then a word every 24 ms.

Like ../homes/standin.py, but it needs nothing else from the repository.

    python steady.py PORT
"""

from __future__ import annotations

import asyncio
import json
import sys
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

READ_S, STEP_S = 0.020, 0.024
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": "steady", "object": "model"}]}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    start = time.monotonic()
    count = (await request.json())["max_tokens"]

    async def words():
        for n in range(count):
            await asyncio.sleep(max(0, start + READ_S + n * STEP_S - time.monotonic()))
            choice = {"index": 0, "delta": {"content": f"w{n} "}, "finish_reason": None}
            if n + 1 == count:
                choice["finish_reason"] = "length"
            # "after": seconds since the request came, on this computer's clock only.
            chunk = {"after": time.monotonic() - start, "choices": [choice]}
            yield f"data: {json.dumps(chunk)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(words(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
