"""The program of prototype/homes with real processes, stand-in model servers and a relay."""

from __future__ import annotations

import asyncio
import contextlib
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
PROGRAM = Path(__file__).resolve().parents[2] / "prototype" / "homes"
sys.path.insert(0, str(PROGRAM))
import home as H  # noqa: E402
from group import Group  # noqa: E402

FAST = {
    "ask_s": 0.5,
    "retry_s": 0.3,
    "give_up_s": 5,
    "alive_s": 0.3,
    "silence_s": 1.0,
    "health_s": 0.2,
}


def body(answer=20, text="secretword " * 10, **more):
    messages = [{"role": "user", "content": text}]
    return {"messages": messages, "max_tokens": answer, "stream": True, **more}


async def ask(client, data, on_text=None):
    """(status, shown text, whether the stream ended properly, errors)."""
    text, done, errors = "", False, []
    async with client.stream("POST", "/v1/chat/completions", json=data) as reply:
        if reply.status_code != 200:
            await reply.aread()
            return reply.status_code, reply.text, False, []
        async for line in reply.aiter_lines():
            if line == "data: [DONE]":
                done = True
            elif line.startswith("data: "):
                chunk = json.loads(line[6:])
                if "error" in chunk:
                    errors.append(chunk["error"]["message"])
                    continue
                text += chunk["choices"][0]["delta"].get("content") or ""
                if on_text:
                    on_text(text)
        return 200, text, done, errors


def words(count):
    return "".join(f"w{n} " for n in range(count))


async def room(group, name):
    return await asyncio.to_thread(group.room, name)


def records(group, name, count, limit_s=10):
    """The records of a home, once there are ``count``: they are written after the answer ends."""
    end = time.monotonic() + limit_s
    while len(got := group.records(name)) < count and time.monotonic() < end:
        time.sleep(0.02)
    assert len(got) == count
    return got


async def until(check, limit_s=5):
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        if await check():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("did not happen in time")


def test_own_home_first_then_another_and_no_text_in_records(tmp_path):
    with Group(tmp_path, ["a", "b"], speed=20, most_at_once=1, **FAST) as g:

        async def go():
            async with g.user("a") as user:
                both = await asyncio.gather(ask(user, body(400)), later(user))
                whole = await user.post("/v1/chat/completions", json=body(7) | {"stream": False})
            return both, whole

        async def later(user):
            await asyncio.sleep(0.15)
            return await ask(user, body(30))

        (first, second), whole = asyncio.run(go())
        assert first == (200, words(400), True, [])
        assert second == (200, words(30), True, [])
        assert whole.json()["choices"][0]["message"]["content"] == words(7)
        mine = [r for r in records(g, "a", 3) if r["kind"] == "user"]
        assert sorted(r["answers"][0]["home"] for r in mine) == ["a", "a", "b"]
        assert all(r["outcome"] == "done" and r["restarts"] == 0 for r in mine)
        passed = next(r for r in mine if r["answers"][0]["home"] == "b")
        (there,) = records(g, "b", 1)
        assert there["id"] == passed["id"] and there["kind"] == "home" and there["chunks"] == 30
        for name in ("a", "b"):
            assert asyncio.run(room(g, name)) == {"room": True, "load": 0, "model": "group-model"}
        written = "".join(
            p.read_text() for p in tmp_path.iterdir() if p.suffix in (".jsonl", ".log")
        )
        for secret in ("secretword", "w1 ", *g.secrets.values(), g.user_key):
            assert secret not in written
        assert (tmp_path / "a.jsonl").stat().st_mode & 0o077 == 0


def test_gives_up_when_all_are_full_and_never_passes_a_request_on_twice(tmp_path):
    with Group(tmp_path, ["a", "b", "c"], entry=True, speed=20, most_at_once=1, **FAST) as g:

        async def go():
            async with g.user("entry") as user:
                long = [asyncio.create_task(ask(user, body(3000))) for _ in range(3)]

                async def all_full():
                    return not any([(await room(g, n))["room"] for n in "abc"])

                await until(all_full)
                start = time.monotonic()
                answer = await ask(user, body(5))
                took = time.monotonic() - start
                for task in long:
                    task.cancel()
                await asyncio.gather(*long, return_exceptions=True)

                async def all_free():
                    return all([(await room(g, n))["load"] == 0 for n in "abc"])

                await until(all_free)  # users who go away give their places back
            return answer, took

        answer, took = asyncio.run(go())
        assert answer[0] == 503 and 0.3 <= took < 4
        found = records(g, "entry", 4)
        left = [r for r in found if r["outcome"] == "left"]
        assert len(left) == 1 and len(left[0]["tries"]) == 2
        assert all(sorted(t["asked"]) == ["a", "b", "c"] for t in left[0]["tries"])
        assert [r["outcome"] for r in found].count("user gone") == 3
        # No home sent anything on: none of them has a record of a user.
        assert all(r["kind"] == "home" for n in "abc" for r in g.records(n))


@pytest.mark.parametrize("how", ["killed", "frozen"])
@pytest.mark.parametrize("strict", [False, True])
def test_home_goes_off_in_the_middle_of_an_answer(tmp_path, how, strict):
    with Group(tmp_path, ["a", "b"], entry=True, speed=4, most_at_once=2, **FAST) as g:
        hit = {}

        def on_text(text):
            if len(text.split()) >= 10 and not hit:
                name = next(n for n in "ab" if g.room(n)["load"])
                hit.update(name=name, t=time.time())
                g.signal(name, signal.SIGKILL if how == "killed" else signal.SIGSTOP)

        async def go():
            async with g.user("entry") as user:
                more = {"response_format": {"type": "json_object"}} if strict else {}
                return await ask(user, body(60, **more), on_text)

        status, text, done, errors = asyncio.run(go())
        (record,) = records(g, "entry", 1)
        assert status == 200 and record["restarts"] == 1
        if strict:
            assert not done and errors and record["outcome"] == "broken off"
            return
        before, after = text.split(H.NOTICE)
        assert done and not errors and record["outcome"] == "done"
        assert after == words(60) and words(60).startswith(before)
        assert [a["home"] for a in record["answers"]][0] == hit["name"]
        assert record["answers"][1]["home"] != hit["name"]
        noticed = record["answers"][1]["sent"] - hit["t"]
        # Killed: the broken connection says it. Frozen: silence for silence_s does.
        assert noticed < 0.9 if how == "killed" else 0.7 < noticed < 3


def test_wrong_secret_bad_requests_and_limits(tmp_path):
    limits = {"most_body_bytes": 5000, "most_answer_tokens": 12}
    with Group(tmp_path, ["a"], speed=50, **limits, **FAST) as g:

        async def go():
            async with g.user("a") as user, g.user("a", key=g.secret("a")) as home:
                number = {"x-homes-request": "0" * 32}
                got = {
                    "user key at a home's door": await user.post("/homes/answer", json=body()),
                    "home secret at the users' door": await home.post(
                        "/v1/chat/completions", json=body()
                    ),
                    "no key": await home.get("/homes/room", headers={"authorization": ""}),
                    "too large": await user.post(
                        "/v1/chat/completions", json=body(text="x" * 6000)
                    ),
                    "too large, home": await home.post(
                        "/homes/answer", json=body(text="x" * 6000), headers=number
                    ),
                    "no json": await user.post("/v1/chat/completions", content=b"{"),
                    "image": await user.post(
                        "/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
                    ),
                    "NaN": await user.post(
                        "/v1/chat/completions",
                        content=b'{"messages":[{"role":"user","content":"x"}],"top_p":NaN}',
                    ),
                    "no tokens": await user.post(
                        "/v1/chat/completions", json=body() | {"max_tokens": 0}
                    ),
                    "docs": await user.get("/docs"),
                }
                codes = {k: r.status_code for k, r in got.items()}
                return codes, await ask(user, body(500)), await room(g, "a")

        codes, answer, now = asyncio.run(go())
        assert codes == {
            "user key at a home's door": 401,
            "home secret at the users' door": 401,
            "no key": 401,
            "too large": 413,
            "too large, home": 413,
            "no json": 400,
            "image": 400,
            "NaN": 400,
            "no tokens": 400,
            "docs": 404,
        }
        assert answer == (200, words(12), True, [])  # no answer is longer than the limit
        assert now["load"] == 0


B = {"name": "b", "secret_file": "b", "url": "http://127.0.0.1:80"}


def test_settings_that_are_refused(tmp_path):
    good = {"name": "a", "port": 1, "model": "m"}
    for bad in (
        {"listen": "0.0.0.0"},
        {"listen": "localhost"},
        {"homes": [B | {"url": "https://192.0.2.1:443"}]},
        {"homes": [B | {"url": "http://192.0.2.1:80"}]},
        {"homes": [B | {"name": "a"}]},
        {"homes": [B | {"secret": "in a file that others may read"}]},
        {"homes": [{"name": "b", "url": "http://127.0.0.1:80"}]},  # no secret
        {"homes": [B | {"secret_file": ""}]},
        {"homes": [B | {"url": ""}]},
        {"homes": [B | {"url": "http://x:y@127.0.0.1:80"}]},
        {"homes": [B | {"url": "http://127.0.0.1:80/path"}]},
        {"homes": [B | {"url": "http://127.0.0.1:80?x"}]},
        {"homes": [B, B | {"name": "c"}]},  # the secret of one would go to the other
        {"homes": [B, B | {"name": "c", "url": "http://127.0.0.1/"}]},
        {"homes": [B | {"url": "http://127.0.0.1:1"}]},  # this home itself
        {"homes": [B], "model_server": B["url"]},
        {"homes": [B | {"url": "http://[200::1]:80"}]},  # only with socks_port
        {"homes": [B], "socks_port": 1080},
        {"homes": [B | {"url": "http://[2001:db8::1]:80"}], "socks_port": 1080},
        {"homes": [B | {"url": "http://example.org:80"}], "socks_port": 1080},
        {"socks_port": "192.0.2.1:1080"},  # not on this computer
        {"socks_port": "1080"},
        {"socks_port": 0},
        {"socks_port": 70000},
        {"socks_port": True},
        {"socks_port": 1},  # that of this home
        {"port": 0},
        {"most_for_one": 0},
        {"homes": [B | {"url": "http://127.0.0.1:0"}]},
        {"homes": [B | {"url": "http://127.0.0.1:99999"}]},
        {"homes": [B | {"url": "http://[200::1%eth0]:80"}], "socks_port": 1080},
        {"listen": "::1", "homes": [B | {"url": "http://[::1]:1"}]},
        {"homes": [B | {"url": "http://192.0.2.1:80"}], "socks_port": 1080},
        {"model_server": "http://example.org"},
        {"silence_s": 1},
        {"secret": "x"},
    ):
        path = tmp_path / "c.json"
        path.write_text(json.dumps(good | bad))
        path.chmod(0o600)
        with pytest.raises(H.ConfigError):
            H.Config.load(path)
    for right in (
        {"homes": [B, {"name": "c", "secret_file": "/x/c"}]},  # c may ask, is not asked
        {"homes": [B | {"url": "http://[200::1]:80"}], "socks_port": 1080},
        {"homes": [B], "listen": "::1"},
    ):
        path.write_text(json.dumps(good | right))
        homes = H.Config.load(path).homes
        assert homes[0]["secret_file"] == str(tmp_path / "b") and len(homes) == len(right["homes"])
    assert homes[-1]["name"] == "b"
    path.write_text(json.dumps(good))
    path.chmod(0o664)  # others could change where the secret is sent
    with pytest.raises(H.ConfigError):
        H.Config.load(path)
    path.chmod(0o644)
    config = H.Config.load(path)
    assert config.listen == "127.0.0.1"
    x, y, z = "x" * 16, "y" * 16, "z" * 16
    for same in (({"b": x}, x), ({"b": x, "c": x}, y), ({"b": x}, y, x), ({"b": x}, y, y)):
        with pytest.raises(H.ConfigError):
            H.Home(config, *same)
    H.Home(config, {"b": x, "c": y}, z)
    file = tmp_path / "secret"
    file.write_text("y" * 20 + "\n")
    file.chmod(0o644)
    with pytest.raises(H.ConfigError):
        H.read_secret(file)
    file.chmod(0o600)
    assert H.read_secret(file) == "y" * 20
    (tmp_path / "link").symlink_to(file)
    with pytest.raises(OSError):
        H.read_secret(tmp_path / "link")
    for wrong in (
        b"short",
        b"y" * 10_001,
        b"visible y y y y y y",
        b"visible\0" * 3,
        b"visible\xff" * 3,
    ):
        file.write_bytes(wrong)
        with pytest.raises(H.ConfigError) as failure:
            H.read_secret(file)
        assert "visible" not in str(failure.value) and "\\x" not in str(failure.value)


def test_a_secret_in_the_environment_is_refused_and_not_shown(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"name": "a", "port": 1, "model": "m"}))
    path.chmod(0o600)
    for name in ("HOMES_SECRET", "HOMES_USER_KEY", "HOMES_SERVER_KEY"):
        done = subprocess.run(
            [sys.executable, PROGRAM / "home.py", path],
            env={name: "visible-visible-visible"},
            capture_output=True,
            text=True,
        )
        assert done.returncode == 1 and name in done.stderr and "visible" not in done.stderr


def test_own_model_server_fails_and_a_frozen_home_stops_its_work(tmp_path):
    with Group(tmp_path, ["a", "b"], speed=4, most_at_once=2, **FAST) as g:

        async def go():
            async with g.user("a") as user:
                # The own model server goes off while it answers; home b takes over.
                killed = []

                def kill(text):
                    if len(text.split()) == 10 and not killed:
                        killed.append(g.processes["server-a"].kill())

                first = await ask(user, body(40), kill)

                # Home b freezes. No home is left, and the user gets a clear error. When b wakes
                # up, it sees that the connection was closed and stops.
                def freeze(text):
                    if len(text.split()) == 10:
                        g.processes["b"].send_signal(signal.SIGSTOP)

                second = await ask(user, body(3000), freeze)
                g.processes["b"].send_signal(signal.SIGCONT)

                async def stopped():
                    return (await room(g, "b"))["load"] == 0

                await until(stopped)
                return first, second

        first, second = asyncio.run(go())
        assert first[0] == 200 and first[1].endswith(H.NOTICE + words(40)) and first[2]
        assert second[0] == 200 and not second[2]
        assert second[3] == ["the answer could not be completed"]
        one, two = records(g, "a", 2)
        assert [a["home"] for a in one["answers"]] == ["a", "b"]
        assert [a["home"] for a in two["answers"]] == ["b"] and two["outcome"] == "time limit"
        assert [r["end"] for r in records(g, "b", 2)] == ["done", "stopped"]


def test_a_reader_who_stops_reading_does_not_keep_a_place(tmp_path):
    with Group(tmp_path, ["a"], speed=200, **{**FAST, "answer_s": 2}) as g:

        async def go():
            reader, writer = await asyncio.open_connection("127.0.0.1", g.port["a"], limit=1000)
            data = json.dumps(body(4000)).encode()
            writer.write(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: a\r\n"
                + f"Authorization: Bearer {g.user_key}\r\n".encode()
                + f"Content-Length: {len(data)}\r\n\r\n".encode()
                + data
            )

            async def taken():
                return (await room(g, "a"))["load"] == 1

            async def free():
                return (await room(g, "a"))["load"] == 0

            await until(taken)
            await until(free, 6)
            writer.close()

        asyncio.run(go())


def test_a_model_server_that_hangs_is_given_up(tmp_path):
    hang = {"first_token_s": 1.0, "next_token_s": 0.5}
    with Group(tmp_path, ["a", "b"], speed=4, **FAST, **hang) as g:

        async def go():
            async with g.user("a") as user:

                def freeze(text):
                    if len(text.split()) == 10 and "a" not in frozen:
                        frozen.append("a")
                        g.processes["server-a"].send_signal(signal.SIGSTOP)

                frozen = []
                return await ask(user, body(40), freeze)

        status, text, done, _ = asyncio.run(go())
        assert status == 200 and done and text.endswith(H.NOTICE + words(40))
        (record,) = records(g, "a", 1)
        assert record["answers"][0]["end"] == "lost: model server silent"
        assert g.room("a")["load"] == 0


# ---- one program, with other homes and a model server that the test plays ----------------


class Played:
    """A home whose other homes "x", "y", "z" and model server are functions of the test."""

    def __init__(self, play, server=None, **settings):
        others = tuple({"name": n, "url": f"http://127.0.0.1:{i}"} for i, n in enumerate("xyz", 1))
        others += ({"name": "s"},)  # may ask, is not asked
        settings = {"model_server": "http://127.0.0.1:9", "retry_s": 0.01, **settings}
        config = H.Config(name="a", port=8, model="m", homes=others, **settings)
        self.home = H.Home(config, {n: n * 16 for n in "xyzs"}, "u" * 16)
        self.app = H.make_app(self.home)
        self.seen = []

        async def there(request):
            if request.url.port == 9:
                return await server(request) if server else httpx.Response(200, json={})
            name = "xyz"[request.url.port - 1]
            self.seen.append((name, request.url.path, dict(request.headers)))
            return await play(name, request)

        self.net = httpx.MockTransport(there)

    async def __aenter__(self):
        self.home.homes = httpx.AsyncClient(transport=self.net)
        self.home.server = httpx.AsyncClient(transport=self.net)
        return self

    async def __aexit__(self, *_):
        await self.home.homes.aclose()
        await self.home.server.aclose()

    async def call(self, path, data, key, receive_after=None, fail_send=False, number="0" * 32):
        """Runs the app on one request by hand; the user leaves right after the body if asked."""
        sent, body_sent = [], False
        headers = {"authorization": f"Bearer {key}", "x-homes-request": number}

        async def receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": json.dumps(data).encode()}
            await asyncio.sleep(3600 if receive_after is None else receive_after)
            return {"type": "http.disconnect"}

        async def send(message):
            if fail_send:
                raise OSError
            sent.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
        }
        await self.app(scope, receive, send)
        return sent

    async def user(self, **more):
        sent = await self.call("/v1/chat/completions", body(5, **more), "u" * 16)
        content = b"".join(m.get("body", b"") for m in sent[1:])
        return sent[0]["status"], content.decode()


async def pieces(content):
    yield content


def free(load=0):
    told = json.dumps({"room": True, "load": load, "model": "m"}).encode()
    return httpx.Response(200, content=pieces(told))


def stream(*payloads):
    return httpx.Response(200, content=pieces(b"".join(b"data: " + p + b"\n\n" for p in payloads)))


GOOD = b'{"choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":"stop"}]}'


@pytest.mark.parametrize("fail_send", [True, False])
@pytest.mark.parametrize("side", ["user", "home"])
def test_a_reader_gone_before_the_first_text_gives_the_place_back(side, fail_send):
    async def go():
        async def play(name, request):
            return free() if request.method == "GET" else stream(GOOD, b"[DONE]")

        async def server(request):
            return stream(GOOD, b"[DONE]")

        async with Played(play, server) as p:
            p.home.ready = side == "home"
            path, key = ("/v1/chat/completions", "u") if side == "user" else ("/homes/answer", "s")
            with contextlib.suppress(OSError):
                await p.call(path, body(5), key * 16, receive_after=0, fail_send=fail_send)
            assert (p.home.load, p.home.open, p.home.working) == (0, 0, set())

    asyncio.run(go())


def test_one_home_at_a_time_and_never_the_same_home_twice():
    working = 0

    async def play(name, request):
        nonlocal working
        if request.method == "GET":
            return free("xyz".index(name))
        working += 1
        assert working == 1  # the next home gets it only after a clear no
        await asyncio.sleep(0.02)
        working -= 1
        if name == "x":
            return httpx.Response(429)
        if name == "y":  # it may have the request, although nobody will know
            raise httpx.ReadTimeout("", request=request)
        return httpx.Response(429)

    async def go():
        async with Played(play) as p:
            status, _ = await p.user()
            return status, p.seen

    status, seen = asyncio.run(go())
    given = [name for name, path, _ in seen if path == "/homes/answer"]
    assert status == 503 and given == ["x", "y", "z", "x", "z"]  # y only once; two rounds
    # Each home sees the secret of its own pair and no other one.
    assert all(h["authorization"] == "Bearer " + name * 16 for name, _, h in seen)
    assert all("u" * 16 not in str(h) for _, _, h in seen)


@pytest.mark.parametrize(
    "bad",
    [
        [b"[DONE]"],
        [b'{"choices":[{"delta":{"role":"assistant"}}]}', b"[DONE]"],
        [b"[" * 100_000],
        [b'{"choices":[{"delta":{"content":5}}]}', b"[DONE]"],
        [b'{"choices":[{"delta":{"tool_calls":["x"]}}]}', b"[DONE]"],
        [b'{"choices":[],"usage":3}', b"[DONE]"],
        [GOOD] * 300,  # more than most_answer_bytes
    ],
)
@pytest.mark.parametrize("streamed", [True, False])
def test_a_home_with_a_wrong_answer_counts_as_lost(bad, streamed):
    async def play(name, request):
        if request.method == "GET":
            return free("xyz".index(name))
        return stream(*bad) if name == "x" else stream(GOOD, b"[DONE]")

    async def go():
        async with Played(play, most_answer_bytes=10_000) as p:
            answer = await p.user(stream=streamed)
            return answer, p.home.load, p.home.open

    (status, text), load, opened = asyncio.run(go())
    assert status == 200 and "hello" in text and (load, opened) == (0, 0)
    if streamed:
        assert text.endswith("data: [DONE]\n\n")


def test_an_answer_that_ends_properly_without_text_is_an_answer():
    async def play(name, request):
        end = b'{"choices":[{"delta":{},"finish_reason":"stop"}]}'
        return free() if request.method == "GET" else stream(end, b"[DONE]")

    async def go():
        async with Played(play) as p:
            await p.user()
            return [path for _, path, _ in p.seen].count("/homes/answer")

    assert asyncio.run(go()) == 1


def test_a_silent_home_is_left_out_for_a_while():
    """With x silent, asking 2 of 3: only the first question to x waits, until its time is over."""
    silent = {"x"}

    async def play(name, request):
        if name in silent:
            await asyncio.sleep(3600)
        return free() if request.method == "GET" else stream(GOOD, b"[DONE]")

    async def go():
        async with Played(play, ask=2, ask_s=0.1, leave_out_s=1.0) as p:

            async def asked():
                before = len(p.seen)
                start = time.monotonic()
                await p.home.find({}, "0" * 32, {"tries": []}, start + 9, set(), False)
                names = {n for n, path, _ in p.seen[before:] if path == "/homes/room"}
                return names, time.monotonic() - start

            await p.home._ask("x")
            until = p.home.silent["x"]
            for _ in range(10):  # by chance alone x would be missing with (1/3)^10
                names, took = await asked()
                assert names == {"y", "z"} and took < 0.1
            assert time.monotonic() < until

            # Too few others: it is asked all the same.
            silent.add("y")
            await p.home._ask("y")
            names, took = await asked()
            assert "z" in names and len(names) == 2 and took >= 0.1

            # When the time is over it is asked again, and one that answers is no longer left out.
            silent.clear()
            await asyncio.sleep(1.1)
            assert sorted(p.home._draw(["x", "y"])) == ["x", "y"]
            p.home._leave_out("x")
            assert await p.home._ask("x") == 0 and "x" not in p.home.silent

    asyncio.run(go())


def test_a_home_that_says_no_or_is_off_is_not_left_out():
    async def play(name, request):
        if name == "x":
            raise httpx.ConnectError("", request=request)
        return httpx.Response(200, content=pieces(b'{"room":false,"load":1,"model":"m"}'))

    async def go():
        async with Played(play) as p:
            assert (await p.user())[0] == 503 and p.home.silent == {}

    asyncio.run(go())


def test_a_home_refuses_a_number_that_it_is_working_on():
    async def go():
        go_on = asyncio.Event()

        async def server(request):
            await go_on.wait()
            return stream(GOOD, b"[DONE]")

        async with Played(None, server, most_at_once=3) as p:
            p.home.ready = True
            first = asyncio.create_task(p.call("/homes/answer", body(5), "s" * 16))
            await asyncio.sleep(0.05)
            second = await p.call("/homes/answer", body(5), "s" * 16)
            other = asyncio.create_task(p.call("/homes/answer", body(5), "s" * 16, number="1" * 32))
            await asyncio.sleep(0.05)
            load = p.home.load
            go_on.set()
            return second[0]["status"], load, (await first)[0]["status"], (await other), p.home.load

    second, load, first, _, after = asyncio.run(go())
    assert (second, load, first, after) == (409, 2, 200, 0)


def test_a_huge_reply_about_room_is_not_read():
    read = 0

    async def endless():
        nonlocal read
        while True:
            read += 1000
            yield b" " * 1000

    async def play(name, request):
        return httpx.Response(200, content=endless())

    async def go():
        async with Played(play) as p:
            return await asyncio.gather(*map(p.home._ask, "xyz"))

    assert asyncio.run(go()) == [None] * 3 and read < 20_000


def test_records_of_others_are_not_written_to(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text("")
    path.chmod(0o644)

    async def go():
        config = H.Config(name="a", port=8, model="m", records=str(path))
        async with H.Home(config, {}, "u" * 16).running():
            pass

    with pytest.raises(H.ConfigError):
        asyncio.run(go())
    path.chmod(0o600)
    asyncio.run(go())


# ---- who is asking -----------------------------------------------------------------------


def test_a_home_is_known_by_its_secret_and_can_be_shut_out(tmp_path):
    """c calls itself b. Then a and b take c off their lists; nothing else changes."""
    with Group(tmp_path, ["a", "b", "c"], speed=20, most_at_once=1, **FAST) as g:
        number = {"x-homes-request": "0" * 32}

        async def ask_as(key, path="/homes/room", headers=()):
            async with g.user("a", key=key) as home:
                if path == "/homes/room":
                    return await home.get(path)
                return await home.post(path, json=body(3), headers=dict(headers))

        async def refusals():
            keys = {
                "wrong": "w" * 32,
                "of another pair": g.secret("b", "c"),
                "of the users": g.user_key,
                "of c": g.secret("a", "c"),
            }
            replies = {k: await ask_as(v) for k, v in keys.items()}
            async with g.user("a") as user:
                replies["none"] = await user.get("/homes/room", headers={"authorization": ""})
            posts = [await ask_as(v, "/homes/answer", number) for v in keys.values()]
            return {k: (r.status_code, r.text) for k, r in replies.items()}, posts

        async def as_b():
            return await ask_as(g.secret("a", "c"), "/homes/answer", number | {"x-homes-name": "b"})

        assert asyncio.run(as_b()).status_code == 200
        (record,) = records(g, "a", 1)
        assert record["asker"] == "c"

        for name in ("a", "b"):  # c off the lists, and only that
            path = tmp_path / f"{name}.json"
            config = json.loads(path.read_text())
            config["homes"] = [h for h in config["homes"] if h["name"] != "c"]
            path.write_text(json.dumps(config))
            g.processes[name].kill()
            g.processes[name].wait()
            home_env = {"HOMES_USER_KEY_FILE": str(tmp_path / "user.key")}
            g._start(name, ["home.py", str(path)], home_env)
            g.wait_ready(name)

        told, posts = asyncio.run(refusals())
        assert set(told.values()) == {(401, told["none"][1])}  # all the same
        assert {(r.status_code, r.text) for r in posts} == {told["none"]}

        async def go():
            async with g.user("a") as of_a, g.user("c") as of_c:
                long = asyncio.create_task(ask(of_a, body(400)))
                long_c = asyncio.create_task(ask(of_c, body(3000)))
                await asyncio.sleep(0.15)
                passed = await ask(of_a, body(5))  # a and b still help each other
                alone = await ask(of_c, body(5))
                long_c.cancel()
                await asyncio.gather(long_c, return_exceptions=True)
                return passed, alone, await long

        passed, alone, long = asyncio.run(go())
        assert passed == (200, words(5), True, []) and alone[0] == 503
        assert long == (200, words(400), True, [])
        assert [r["asker"] for r in records(g, "b", 1)] == ["a"]
        logs = "".join(p.read_text() for p in tmp_path.iterdir() if p.suffix in (".jsonl", ".log"))
        assert (tmp_path / "c.log").read_text().count("does not accept the secret") == 2
        assert not [x for x in (*g.secrets.values(), g.user_key, "w" * 32) if x in logs]


def test_one_home_cannot_take_all_places():
    """x sends 10 requests at the same moment to a home with 4 places; then y sends 3."""

    async def go():
        go_on = asyncio.Event()

        async def server(request):
            await go_on.wait()
            return stream(GOOD, b"[DONE]")

        async with Played(None, server, most_at_once=4) as p:
            p.home.ready = True

            def send(name, count, first):
                calls = (
                    p.call("/homes/answer", body(5), name * 16, number=f"{first + n:032x}")
                    for n in range(count)
                )
                return [asyncio.create_task(call) for call in calls]

            async def statuses(calls):
                return sorted([(await call)[0]["status"] for call in calls])

            of_x = send("x", 10, 0)
            await asyncio.sleep(0.05)
            held = p.home.load
            rooms = [p.home.has_room_for(n) for n in "xy"]
            of_y = send("y", 3, 100)
            await asyncio.sleep(0.05)
            full = p.home.load
            go_on.set()
            told = await statuses(of_x), await statuses(of_y)
            return held, rooms, full, told, p.home.load, p.home.has_room_for("x")

    held, rooms, full, told, after, again = asyncio.run(go())
    assert (held, rooms, full) == (3, [False, True], 4)  # one place was left, and y got it
    assert told == ([200] * 3 + [429] * 7, [200] + [429] * 2)
    assert (after, again) == (0, True)


@pytest.mark.parametrize("how", ["reader gone", "connection lost", "server fails", "bad request"])
def test_a_place_of_the_limit_is_given_back(how):
    async def go():
        async def server(request):
            if how == "server fails":
                raise httpx.ReadError("", request=request)
            return stream(GOOD, b"[DONE]")

        async with Played(None, server, most_at_once=2) as p:
            p.home.ready = True
            data = {} if how == "bad request" else body(5)
            gone = {"receive_after": 0} if how == "reader gone" else {}
            for _ in range(3):  # the limit is 1, so a place that is kept would show
                assert p.home.has_room_for("x")
                with contextlib.suppress(OSError):
                    lost = how == "connection lost"
                    await p.call("/homes/answer", data, "x" * 16, fail_send=lost, **gone)
                assert (p.home.load, p.home.working) == (0, set())

    asyncio.run(go())


def test_the_limit_for_one_home():
    def limit(**settings):
        home = H.Home(H.Config(name="a", port=8, model="m", **settings), {"x": "x" * 16}, "u")
        home.ready = True
        while home.has_room_for("x"):
            home.load += 1
            home.working.add(("x", str(home.load)))
        return home.load

    assert [limit(most_at_once=n) for n in (1, 2, 3, 8)] == [1, 1, 2, 7]
    assert [limit(most_at_once=4, most_for_one=n) for n in (1, 4, 9)] == [1, 4, 4]


def test_a_home_whose_limit_is_reached_is_like_a_full_one(tmp_path):
    """Two homes with 2 places each: one asker gets one of each, and then finds no room."""
    with Group(tmp_path, ["b", "c"], entry=True, speed=20, most_at_once=2, **FAST) as g:

        async def go():
            async with g.user("entry") as user:
                long = [asyncio.create_task(ask(user, body(3000))) for _ in range(2)]

                async def one_each():
                    return [(await room(g, n))["load"] for n in "bc"] == [1, 1]

                await until(one_each)
                still = [(await room(g, n))["room"] for n in "bc"]  # for another asker
                third = await ask(user, body(5))
                for task in long:
                    task.cancel()
                await asyncio.gather(*long, return_exceptions=True)
                return still, third

        still, third = asyncio.run(go())
        assert still == [True, True] and third[0] == 503
        left = next(r for r in records(g, "entry", 3) if r["outcome"] == "left")
        assert all(t["room"] == {} for t in left["tries"])


def test_a_member_cannot_block_the_number_of_another():
    async def go():
        go_on = asyncio.Event()

        async def server(request):
            await go_on.wait()
            return stream(GOOD, b"[DONE]")

        async with Played(None, server, most_at_once=3) as p:
            p.home.ready = True
            calls = [asyncio.create_task(p.call("/homes/answer", body(5), n * 16)) for n in "xy"]
            await asyncio.sleep(0.05)
            working = set(p.home.working)
            go_on.set()
            return working, [(await c)[0]["status"] for c in calls], p.home.load

    assert asyncio.run(go()) == ({("x", "0" * 32), ("y", "0" * 32)}, [200, 200], 0)


# ---- through a SOCKS port, as of Yggstack --------------------------------------------------


@pytest.mark.parametrize(
    "how",
    [
        "works",
        "refuses",
        "never answers",
        "never connects",
        "ends",
        "is not SOCKS",
        "cuts",
        "breaks",
    ],
)
def test_a_request_through_a_socks_port(how):
    asked, here = [], set()

    async def gone():
        return not here

    async def serve(reader, writer):
        here.add(writer)
        with contextlib.suppress(OSError, asyncio.IncompleteReadError):
            await play(reader, writer)
        here.discard(writer)
        writer.close()

    async def play(reader, writer):
        """A SOCKS port behind which every address is the same home, with room."""
        if how == "ends":
            return
        await reader.readexactly(3)
        if how == "never answers":
            await reader.read()  # until the other side has enough
            return
        if how == "is not SOCKS":
            writer.write(b"HTTP/1.1 400 Bad Request\r\n\r\n")
            await reader.read()
            return
        writer.write(b"\5\0")
        asked.append(await reader.readexactly(22))  # version, connect, 0, IPv6, address, port
        reply = {
            "never connects": b"",
            "refuses": b"\5\5\0\1" + bytes(6),
            "breaks": b"\5\0\0\7" + bytes(6),  # no such kind of address
            "cuts": b"\5\0\0\1\0",
        }.get(how, b"\5\0\0\1" + bytes(6))
        writer.write(reply)
        if how == "cuts":
            writer.write_eof()
        if how != "works":
            await reader.read()
            return
        while head := await reader.readuntil(b"\r\n\r\n"):
            content = b'{"room":true,"load":0,"model":"m"}'
            if head.startswith(b"POST"):
                size = int(head.lower().split(b"content-length: ")[1].split(b"\r\n")[0])
                await reader.readexactly(size)
                content = b"data: " + GOOD + b"\n\ndata: [DONE]\n\n"
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(content))
            writer.write(content)

    async def go():
        async with await asyncio.start_server(serve, "127.0.0.1", 0) as socks:
            port = socks.sockets[0].getsockname()[1]
            others = ({"name": "x", "url": "http://[200::7]:18700"},)
            settings = {"homes": others, "socks_port": port, "ask_s": 0.3, "retry_s": 0.05}
            home = H.Home(H.Config(name="a", port=8, model="m", **settings), {"x": "x" * 16}, "u")
            async with home.running():
                start = time.monotonic()
                there = await home._ask("x")
                try:
                    await home._open_there("x", {}, "0" * 32)
                    then = "open"
                except (H.Full, H.Lost) as failure:
                    then = type(failure).__name__
                took = time.monotonic() - start
                if how != "works":  # nothing of the attempts is kept
                    await until(gone, 1)
                return there, then, took, "x" in home.silent

    there, then, took, left_out = asyncio.run(go())
    # "Full": the home never got the request, so it may be asked again.
    assert (there, then) == ((0, "open") if how == "works" else (None, "Full"))
    assert left_out == how.startswith("never") and took < 1
    if asked:
        assert asked[0][4:20] == bytes([2] + [0] * 14 + [7]) and asked[0][20:] == b"\x49\x0c"
