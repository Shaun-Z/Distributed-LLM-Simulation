"""One home of a group that answers each other's requests without a center.

Stands in front of a model server with the OpenAI chat interface and offers the same interface
to the home's own users. A request that finds no room goes to another home. Start one for each
home:  python prototype/homes/home.py CONFIG.json   (see README.md)
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import ipaddress
import json
import logging
import os
import random
import re
import stat
import sys
import time
import uuid
from dataclasses import dataclass, fields
from urllib.parse import urlsplit

import httpcore
import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

log = logging.getLogger("homes")
ALIVE = b": alive\n\n"
DONE = b"data: [DONE]\n\n"
NOTICE = "\n\n[The home that was answering went off. The answer starts again.]\n\n"
# What a user may set. Anything else is dropped, so that no home passes on commands that only
# one kind of model server knows.
PASSED_ON = (
    "messages", "max_tokens", "temperature", "top_p", "stop", "seed", "stream_options",
    "response_format", "tools", "tool_choice", "presence_penalty", "frequency_penalty",
)  # fmt: skip
MESSAGE_FIELDS = ("role", "content", "name", "tool_calls", "tool_call_id")
ONLY_HERE = "without encryption this version works on this computer only (127.0.0.1)"
YGGDRASIL = ipaddress.ip_network("200::/7")  # addresses that are made from the key of a home
LINE_BYTES = 1_000_000  # longest line taken from another server


class ConfigError(Exception):
    pass


class Lost(Exception):
    """The home that was answering is gone, or its model server is."""


class Silent(Lost):
    """The home said nothing for too long, as after a power cut."""


class Full(Exception):
    """The home has no room any more."""


class NoHome(Exception):
    """No home had room in all rounds."""


class Refused(Exception):
    """The request itself is wrong; another home would say the same."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


@dataclass(frozen=True)
class Config:
    name: str
    port: int
    model: str  # the name under which the group offers its model
    # The others: {"name": ..., "secret_file": ..., "url": ...}. The secret belongs to this pair of
    # homes only. One without "url" may ask here but is never asked.
    homes: tuple = ()
    socks_port: int | None = None  # Yggstack's on this computer; "url" is then in its network
    listen: str = "127.0.0.1"
    model_server: str | None = None  # None: only passes requests on
    server_model: str | None = None  # the model's name there, if it is another one
    most_at_once: int = 1  # requests this home answers at the same time
    # How many of them may come from one other home. None: all but one, and at least one.
    most_for_one: int | None = None
    own_first: bool = True  # False: the own home is drawn like any other
    ask: int = 3
    rounds: int = 2
    retry_s: float = 2.0
    give_up_s: float = 22.0
    ask_s: float = 2.0  # longest wait for "do you have room"; a frozen home costs all of it
    alive_s: float = 2.0  # a home that is answering is never silent for longer
    silence_s: float = 6.0  # after this a silent home counts as gone
    leave_out_s: float = 30.0  # a home that was silent is not asked for so long
    health_s: float = 2.0
    # Reading long prompts is silent too, also those of other requests before this one.
    first_token_s: float = 180.0  # longest wait for the first token of the model server
    next_token_s: float = 60.0  # longest silence of the model server after it
    answer_s: float = 600.0  # longest time for one answer, and for one request in all
    body_s: float = 10.0
    most_body_bytes: int = 1_000_000
    most_answer_tokens: int = 4096
    most_answer_bytes: int = 20_000_000  # as it comes from a server, with everything around it
    most_record_bytes: int = 100_000_000  # nothing more is written to a longer file
    most_open: int = 100  # requests of the own users at the same time
    records: str | None = None

    @classmethod
    def load(cls, path):
        # Who can change the list of homes can have the secrets and the requests sent to them.
        with os.fdopen(private_file(path, os.O_RDONLY, may_read=True)) as file:
            data = json.load(file)
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ConfigError(f"unknown settings: {', '.join(sorted(unknown))}")
        config = cls(**{**data, "homes": tuple(data.get("homes", ()))})
        config.check()
        for home in config.homes:  # from the folder of the configuration, wherever this runs
            home["secret_file"] = os.path.join(os.path.dirname(path), home["secret_file"])
        return config

    def check(self):
        if not _loopback(self.listen):
            raise ConfigError(f"cannot listen on {self.listen}: {ONLY_HERE}")
        for name in ("port", "socks_port"):  # numbers, so always ports of this computer
            value = getattr(self, name)
            if value is None and name == "socks_port":
                continue
            if type(value) is not int or not 1 <= value <= 65535:
                raise ConfigError(f"{name} must be a number from 1 to 65535")
        for h in self.homes:
            if not isinstance(h, dict) or set(h) - {"url"} != {"name", "secret_file"}:
                raise ConfigError("a home has a name, a secret_file, and a url if it can be asked")
            if not all(isinstance(value, str) and value for value in h.values()):
                raise ConfigError("name, secret_file and url of a home must be texts")
        names = [self.name, *(h["name"] for h in self.homes)]
        if len(set(names)) != len(names):
            raise ConfigError("every home needs a name of its own")
        # A secret must not go to another home, so no address may stand for two.
        host = f"[{self.listen}]" if ":" in self.listen else self.listen
        used = {_address(f"http://{host}:{self.port}")}
        if self.model_server:
            used.add(_address(self.model_server))
        if self.socks_port in {port for _, port in used}:
            raise ConfigError("socks_port is the port of another program")
        for h in self.homes:
            if "url" in h:
                if urlsplit(h["url"]).path.strip("/"):
                    raise ConfigError(f"the url of {h['name']} must be an address and a port only")
                address = _address(h["url"], in_yggdrasil=self.socks_port is not None)
                if address in used:
                    raise ConfigError(f"the address of {h['name']} is used twice")
                used.add(address)
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name.endswith("_s") and not 0 < value < float("inf"):
                raise ConfigError(f"{f.name} must be positive")
            if f.name in ("ask", "rounds", "most_at_once", "most_open") and value < 1:
                raise ConfigError(f"{f.name} must be at least 1")
        if self.most_for_one is not None and self.most_for_one < 1:
            raise ConfigError("most_for_one must be at least 1")
        if self.silence_s < 2 * self.alive_s:
            raise ConfigError("silence_s must be at least twice alive_s")


def _address(url, in_yggdrasil=False):
    """(address, port) of a server on this computer, or of a home in the Yggdrasil network."""
    parts = urlsplit(url)
    if parts.scheme != "http" or "@" in parts.netloc or not parts.hostname:
        raise ConfigError(f"not a usable address: {parts.scheme}://{parts.hostname}")
    if parts.query or parts.fragment:
        raise ConfigError(f"not a usable address: {parts.scheme}://{parts.hostname}")
    if not in_yggdrasil and not _loopback(parts.hostname):
        raise ConfigError(f"cannot use {parts.hostname}: {ONLY_HERE}")
    try:
        port = 80 if parts.port is None else parts.port
    except ValueError:
        port = 0
    if not port:
        raise ConfigError(f"the port of {parts.hostname} must be from 1 to 65535")
    try:
        address = ipaddress.ip_address(parts.hostname)
    except ValueError:
        address = None
    if in_yggdrasil and (address is None or "%" in parts.hostname or address not in YGGDRASIL):
        raise ConfigError(f"{parts.hostname} is not an address of Yggstack")
    return getattr(address, "ipv4_mapped", None) or address, port


def _loopback(host):
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:  # a name could lead anywhere
        return False


def private_file(path, flags, may_read=False):
    """Opens a file that only its owner can change (and, without ``may_read``, read)."""
    number = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o600)
    about = os.fstat(number)
    others = stat.S_IWGRP | stat.S_IWOTH if may_read else stat.S_IRWXG | stat.S_IRWXO
    if not stat.S_ISREG(about.st_mode) or about.st_uid != os.getuid() or about.st_mode & others:
        os.close(number)
        what = "changed" if may_read else "read or changed"
        raise ConfigError(f"{path} must be a file of yours that nobody else can have {what}")
    return number


def read_secret(path, least=16):
    """The secret in a file. A message about it never holds a part of it."""
    with os.fdopen(private_file(path, os.O_RDONLY), "rb") as file:
        secret = file.read(10_001).strip()
    if not least <= len(secret) <= 10_000 or not all(33 <= c <= 126 for c in secret):
        raise ConfigError(f"{path} must hold {least} or more plain characters without spaces")
    return secret.decode()


# --------------------------------------------------------------------------------------
# Yggstack's SOCKS port
# --------------------------------------------------------------------------------------


class SocksBackend(httpcore.AnyIOBackend):
    """Opens connections to Yggdrasil addresses through a SOCKS port of this computer.

    That of httpx has no time limit for the opening and keeps what it could not open.
    """

    def __init__(self, port):
        self.port = port

    async def connect_tcp(self, host, port, timeout=None, **more):
        stream = await super().connect_tcp("127.0.0.1", self.port, timeout, **more)

        async def take(count):
            held = b""
            while len(held) < count:
                if not (piece := await stream.read(count - len(held))):
                    raise httpcore.ConnectError("the SOCKS port closed the connection")
                held += piece
            return held

        try:
            async with asyncio.timeout(timeout):
                # RFC 1928: version 5, no password; then "connect" to an IPv6 address.
                await stream.write(b"\5\1\0")
                if await take(2) == b"\5\0":
                    address = ipaddress.IPv6Address(host).packed + port.to_bytes(2, "big")
                    await stream.write(b"\5\1\0\4" + address)
                    version, reply, _, kind = await take(4)
                    if (version, reply) == (5, 0) and kind in (1, 4):
                        await take(6 if kind == 1 else 18)  # an address that says nothing here
                        return stream
            raise httpcore.ConnectError("the SOCKS port opened no connection")
        except BaseException as failure:
            await stream.aclose()
            if isinstance(failure, TimeoutError):
                raise httpcore.ConnectTimeout from None
            if isinstance(failure, httpcore.NetworkError):
                raise httpcore.ConnectError from None
            raise


class ThroughSocks(httpx.AsyncHTTPTransport):
    def __init__(self, port, limits):
        super().__init__()
        self._pool = httpcore.AsyncConnectionPool(
            max_connections=limits.max_connections,
            keepalive_expiry=limits.keepalive_expiry,
            network_backend=SocksBackend(port),
        )


# --------------------------------------------------------------------------------------
# Streams
# --------------------------------------------------------------------------------------


async def events(response, most_bytes):
    """The payloads of the ``data:`` lines of a stream; None for a sign of life."""
    held, total = b"", 0
    async for piece in response.aiter_raw():
        total += len(piece)
        if total > most_bytes:
            raise Lost("answer too long")
        *lines, held = (held + piece).split(b"\n")
        if len(held) > LINE_BYTES:
            raise Lost("line too long")
        for line in lines:
            line = line.rstrip(b"\r")
            if line.startswith(b"data:"):
                yield line[5:].strip()
            elif line.startswith(b":"):
                yield None


async def with_signs_of_life(source, every, until):
    """The items of ``source``, and None whenever it is silent for ``every`` seconds."""
    pending = None
    try:
        while True:
            pending = pending or asyncio.ensure_future(anext(source, StopAsyncIteration))
            left = until - time.monotonic()
            if left <= 0:
                raise Lost("time limit")
            done, _ = await asyncio.wait({pending}, timeout=min(every, left))
            if not done:
                yield None
                continue
            item, pending = pending.result(), None
            if item is StopAsyncIteration:
                return
            yield item
    finally:
        if pending:
            pending.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await pending
        await source.aclose()


def has_text(chunk):
    """Whether a chunk of an answer shows the user something."""
    for choice in chunk.get("choices") or ():
        delta = choice.get("delta") or {}
        if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
            return True
    return False


def _ends(chunk):
    return any(choice.get("finish_reason") for choice in chunk["choices"])


def line(data):
    return b"data: " + json.dumps(data, separators=(",", ":")).encode() + b"\n\n"


def error(status, message, headers=None):
    return JSONResponse({"error": {"message": message, "code": status}}, status, headers)


# --------------------------------------------------------------------------------------
# The program of one home
# --------------------------------------------------------------------------------------


class Home:
    def __init__(self, config, secrets, user_key, server_key=None, rng=None):
        """``secrets``: name of another home: the secret of this pair of homes."""
        known = [*secrets.values(), user_key, *([server_key] if server_key else [])]
        if len(set(known)) != len(known):
            raise ConfigError("every home, the users and the model server need different secrets")
        self.c = config
        self._secrets, self._user_key, self._server_key = secrets, user_key, server_key
        self.rng = rng or random.SystemRandom()
        self.load = 0  # requests this home is answering
        self.working = set()  # (home, number) of the requests from other homes among them
        self.open = 0  # requests of its own users
        self.ready = False  # whether the model server answers
        self.others = {h["name"]: h["url"].rstrip("/") for h in config.homes if "url" in h}
        self.silent = {}  # home: until when it is left out
        self.refused_by = set()  # homes that do not accept the secret, already in the log
        self.records = None

    @contextlib.asynccontextmanager
    async def running(self, app=None):
        c = self.c
        # Connections stay open, so that a later request needs no new handshake.
        limits = httpx.Limits(max_connections=None, keepalive_expiry=600)
        common = dict(limits=limits, trust_env=False, follow_redirects=False)
        through = ThroughSocks(c.socks_port, limits) if c.socks_port is not None else None
        wait = httpx.Timeout(c.silence_s, connect=c.ask_s)
        server_wait = httpx.Timeout(c.answer_s, connect=c.ask_s)
        if c.records:
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
            self.records = os.fdopen(private_file(c.records, flags), "a")
        async with (
            httpx.AsyncClient(
                timeout=wait, headers=self._bearer(None), transport=through, **common
            ) as homes,
            httpx.AsyncClient(
                timeout=server_wait, headers=self._bearer(self._server_key), **common
            ) as server,
        ):
            self.homes, self.server = homes, server
            watch = asyncio.create_task(self._watch()) if c.model_server else None
            try:
                yield
            finally:
                if watch:
                    watch.cancel()
                if self.records:
                    self.records.close()

    @staticmethod
    def _bearer(key):
        return {"accept-encoding": "identity"} | ({"authorization": f"Bearer {key}"} if key else {})

    async def _watch(self):
        """Keeps ``ready`` true while the model server answers."""
        while True:
            try:
                async with (
                    asyncio.timeout(2),
                    self.server.stream("GET", f"{self.c.model_server}/v1/models") as reply,
                ):
                    ready = reply.status_code == 200
            except (httpx.HTTPError, TimeoutError):
                ready = False
            if ready != self.ready:
                log.info("model server %s", "ready" if ready else "not ready")
            self.ready = ready
            await asyncio.sleep(self.c.health_s)

    def has_room(self):
        return self.ready and self.load < self.c.most_at_once

    def has_room_for(self, asker):
        """Room for one more request of another home, which cannot tell why there is none."""
        most = self.c.most_for_one or max(1, self.c.most_at_once - 1)
        return self.has_room() and sum(name == asker for name, _ in self.working) < most

    def write(self, record):
        if self.records and self.records.tell() < self.c.most_record_bytes:
            self.records.write(json.dumps(record, separators=(",", ":")) + "\n")
            self.records.flush()

    # ---- answering here -------------------------------------------------------------

    def take_place(self):
        """Counts one more request at once; the caller gives the place back."""
        if not self.has_room():
            raise Full
        self.load += 1

    async def _from_server(self, body):
        """The stream of the own model server."""
        body = {**body, "model": self.c.server_model or self.c.model, "stream": True}
        try:
            async with self.server.stream(
                "POST", f"{self.c.model_server}/v1/chat/completions", json=body
            ) as reply:
                if 400 <= reply.status_code < 500 and reply.status_code not in (401, 403, 429):
                    raise Refused(400, "the model server refused the request")
                if reply.status_code != 200:
                    raise Lost(f"model server: status {reply.status_code}")
                async for event in events(reply, self.c.most_answer_bytes):
                    yield event
                    if event == b"[DONE]":
                        return
        except httpx.HTTPError as failure:
            if isinstance(failure, httpx.ConnectError):
                self.ready = False
            raise Lost(type(failure).__name__) from None
        raise Lost("model server stopped early")

    async def answer_here(self, body, record):
        """The answer of the own model server, with signs of life. The place is taken."""
        c = self.c
        heard = time.monotonic()
        record |= {"got": time.time(), "first": None, "last": None, "chunks": 0, "end": "stopped"}
        source = with_signs_of_life(
            self._from_server(body), self.c.alive_s, time.monotonic() + self.c.answer_s
        )
        try:
            async for event in source:
                if event is None:
                    longest = c.first_token_s if record["first"] is None else c.next_token_s
                    if time.monotonic() - heard > longest:
                        self.ready = False
                        raise Lost("model server silent")
                elif event != b"[DONE]":
                    heard = time.monotonic()
                    record["chunks"] += 1
                    record["last"] = time.time()
                    if record["first"] is None:
                        with contextlib.suppress(ValueError, AttributeError):
                            if has_text(json.loads(event)):
                                record["first"] = record["last"]
                yield event
            record["end"] = "done"
        except (Lost, Refused) as failure:
            record["end"] = "refused" if isinstance(failure, Refused) else "lost"
            raise
        finally:
            await source.aclose()

    async def answer_for_home(self, body, record):
        """What another home gets: the lines of the model server and signs of life.

        The caller gives the place back: this may be closed before it has started.
        """
        try:
            answer = self.answer_here(body, record)
            async with contextlib.aclosing(answer):
                async for event in answer:
                    yield ALIVE if event is None else b"data: " + event + b"\n\n"
        except Refused as refused:
            yield line({"homes_refused": refused.status})
        except Lost:
            return  # an end without [DONE] says it
        except Exception as failure:  # its text could hold a part of the answer
            log.error("request %s failed: %s", record["id"], type(failure).__name__)

    # ---- finding a home -------------------------------------------------------------

    def who_asks(self, authorization):
        """The home that this secret belongs to, or None. A name it gives itself has no effect."""
        found = None
        for name, secret in self._secrets.items():  # always all, so that the time tells nothing
            if hmac.compare_digest(authorization, f"Bearer {secret}".encode()):
                found = name
        return found

    async def _ask(self, name):
        """(requests in progress) of a home with room, or None."""
        try:
            told = b""
            async with (
                asyncio.timeout(self.c.ask_s),
                self.homes.stream(
                    "GET",
                    f"{self.others[name]}/homes/room",
                    headers=self._bearer(self._secrets[name]),
                ) as reply,
            ):
                if reply.status_code == 401 and name not in self.refused_by:
                    self.refused_by.add(name)
                    log.warning("%s does not accept the secret of this pair of homes", name)
                async for piece in reply.aiter_raw():
                    told += piece
                    if len(told) > 1000 or reply.status_code != 200:
                        return None
            self.silent.pop(name, None)
            told = json.loads(told)
            if told.get("room") is True and told.get("model") == self.c.model:
                return max(0, int(told["load"]))
        except (TimeoutError, httpx.TimeoutException):
            self._leave_out(name)
        except (httpx.HTTPError, ValueError, LookupError, TypeError, AttributeError):
            pass
        return None

    def _leave_out(self, name):
        self.silent[name] = time.monotonic() + self.c.leave_out_s

    def _draw(self, names):
        """The homes to ask next: those that were silent lately only if there are too few others."""
        now = time.monotonic()
        silent = [n for n in names if self.silent.get(n, 0) > now]
        others = [n for n in names if n not in silent]
        asked = self.rng.sample(others, min(self.c.ask, len(others)))
        return asked + self.rng.sample(silent, min(self.c.ask - len(asked), len(silent)))

    async def _open_there(self, name, body, number):
        """The open stream of another home."""
        request = self.homes.build_request(
            "POST",
            f"{self.others[name]}/homes/answer",
            json=body,
            headers=self._bearer(self._secrets[name]) | {"x-homes-request": number},
        )
        try:
            reply = await self.homes.send(request, stream=True)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            raise Full from None  # it never got the request
        except httpx.TimeoutException:
            self._leave_out(name)
            raise Silent("no answer") from None
        except httpx.HTTPError as failure:
            raise Lost(type(failure).__name__) from None
        if reply.status_code != 200:
            await reply.aclose()
            if reply.status_code == 429:
                raise Full
            if reply.status_code in (400, 413):
                raise Refused(400, "the other home refused the request")
            raise Lost(f"status {reply.status_code}")
        return reply

    async def _from_home(self, reply, attempt):
        heard = time.monotonic()
        try:
            async for event in events(reply, self.c.most_answer_bytes):
                now = time.monotonic()
                attempt["silence"] = max(attempt["silence"], now - heard)
                heard = now
                yield event
                if event == b"[DONE]":
                    return
        except httpx.TimeoutException:
            self._leave_out(attempt["home"])
            raise Silent("silent") from None
        except httpx.HTTPError as failure:
            raise Lost(type(failure).__name__) from None
        finally:
            await reply.aclose()
        raise Lost("ended early")

    async def _start(self, name, body, number, attempt):
        """The stream of one home, the own one included."""
        attempt |= {"home": name, "sent": time.time(), "first": None, "last": None, "chunks": 0}
        if name != self.c.name:
            reply = await self._open_there(name, body, number)
            attempt |= {"accepted": time.time(), "silence": 0.0}  # the longest
            return with_signs_of_life(
                self._from_home(reply, attempt), self.c.alive_s, time.monotonic() + self.c.answer_s
            )
        self.take_place()

        async def own():
            own_record = {}
            try:
                async with contextlib.aclosing(self.answer_here(body, own_record)) as answer:
                    async for event in answer:
                        yield event
            finally:
                self.load -= 1

        return own()

    async def find(self, body, number, record, until, failed, again):
        """(stream, its record) of the first home that takes the request.

        ``until`` is when a new request gives up. ``failed``: homes that may have
        had the request; they do not get it a second time. ``again``: an answer was lost; such a
        request keeps asking until its time limit.
        """
        c = self.c
        rounds = 0
        while True:
            if c.own_first and c.name not in failed and self.has_room():
                attempt = {}
                with contextlib.suppress(Full):
                    return await self._start(c.name, body, number, attempt), attempt
            own_drawn = [c.name] if c.model_server and not c.own_first else []
            names = [n for n in (*self.others, *own_drawn) if n not in failed]
            if not names:
                raise NoHome
            asked = self._draw(names)
            tried = {"t": time.time(), "asked": asked, "room": {}, "refused": []}
            record["tries"].append(tried)
            away = [n for n in asked if n != c.name]
            replies = dict(zip(away, await asyncio.gather(*map(self._ask, away)), strict=True))
            if c.name in asked and self.has_room():
                replies[c.name] = self.load
            tried["room"] = {n: load for n, load in replies.items() if load is not None}
            tried["told"] = time.time()
            order = [(load, self.rng.random(), n) for n, load in tried["room"].items()]
            for _, _, name in sorted(order):
                attempt = {}
                try:
                    return await self._start(name, body, number, attempt), attempt
                except (Full, Lost) as failure:
                    full = isinstance(failure, Full)
                    tried["refused"].append([name, "full" if full else "lost"])
                    if not full:
                        failed.add(name)
            rounds += 1
            if (rounds >= c.rounds and not again) or time.monotonic() + c.retry_s >= until:
                raise NoHome
            await asyncio.sleep(c.retry_s)

    # ---- a request of the own users ----------------------------------------------------

    async def answer_user(self, body, number, record):
        """Yields ("chunk", dict), ("again", text shown before) and None as a sign of life.

        Raises NoHome, Refused, or Lost if the time limit is reached.
        """
        c = self.c
        start = time.monotonic()
        limit = start + c.answer_s
        failed, again = set(), False
        while True:
            if time.monotonic() >= limit:
                raise NoHome
            until = limit if again else min(limit, start + c.give_up_s)
            stream, attempt = await self.find(body, number, record, until, failed, again)
            record["answers"].append(attempt)
            attempt["end"] = "stopped"
            whole = False  # a text, or a proper end of an answer without one
            try:
                async with contextlib.aclosing(stream):
                    async for event in stream:
                        if time.monotonic() > limit:
                            attempt["end"] = "time limit"
                            raise NoHome
                        if event is None:
                            yield None
                            continue
                        if event == b"[DONE]":
                            if not whole:
                                raise Lost("empty answer")
                            attempt["end"] = "done"
                            return
                        chunk = _parsed(event)
                        attempt["chunks"] += 1
                        attempt["last"] = time.time()
                        whole = whole or has_text(chunk) or _ends(chunk)
                        if attempt["first"] is None and has_text(chunk):
                            attempt["first"] = attempt["last"]
                        yield "chunk", chunk
                raise Lost("ended early")
            except Lost as failure:
                attempt["end"] = f"lost: {failure}"
                attempt["lost"] = time.time()
                failed.add(attempt["home"])
                again = True
                record["restarts"] += 1
                yield "again", attempt["first"] is not None


def _parsed(event):
    """A chunk of an answer, from a server that is not trusted to send a correct one."""
    try:
        chunk = json.loads(event)
    except (ValueError, RecursionError):
        raise Lost("not JSON") from None
    if isinstance(chunk, dict) and "homes_refused" in chunk:
        raise Refused(400, "the model server refused the request")
    if not _is_chunk(chunk):
        raise Lost("not a chunk")
    return chunk


def _is_chunk(chunk):
    """Whether the parts that this program reads have the types they should have."""

    def text(where, *keys):
        return all(isinstance(where.get(key), str | None) for key in keys)

    if not isinstance(chunk, dict) or "error" in chunk:
        return False
    if not isinstance(chunk.get("choices"), list) or not isinstance(
        chunk.get("usage"), dict | None
    ):
        return False
    for choice in chunk["choices"]:
        if not isinstance(choice, dict) or not text(choice, "finish_reason"):
            return False
        delta = choice.get("delta") or {}
        if not isinstance(delta, dict) or not text(delta, "content", "reasoning_content"):
            return False
        calls = delta.get("tool_calls") or []
        if not isinstance(calls, list):
            return False
        for call in calls:
            if not isinstance(call, dict) or not text(call, "id"):
                return False
            function = call.get("function") or {}
            if not isinstance(function, dict) or not text(function, "name", "arguments"):
                return False
            if type(call.get("index", 0)) is not int:
                return False
    return True


def check_body(data, config):
    """The request as it may be passed on, or Refused."""
    if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
        raise Refused(400, "messages is missing")
    if not data["messages"] or data.get("n") not in (None, 1):
        raise Refused(400, "one answer to at least one message is supported")
    for message in data["messages"]:
        content = message.get("content") if isinstance(message, dict) else 0
        parts = content if isinstance(content, list) else []
        if not isinstance(content, str | list | None) or any(
            # An image given as an address would make the answering home fetch it.
            not isinstance(p, dict) or p.get("type") != "text"
            for p in parts
        ):
            raise Refused(400, "only text messages are supported")
    body = {k: data[k] for k in PASSED_ON if data.get(k) is not None}
    body["messages"] = [{k: m[k] for k in MESSAGE_FIELDS if k in m} for m in data["messages"]]
    try:  # NaN and broken characters cannot be sent on
        json.dumps(body, allow_nan=False, ensure_ascii=False).encode()
    except (ValueError, RecursionError):
        raise Refused(400, "the request is not proper JSON") from None
    wanted = data.get("max_tokens")
    wanted = data.get("max_completion_tokens") if wanted is None else wanted
    wanted = config.most_answer_tokens if wanted is None else wanted
    if type(wanted) is not int or wanted < 1:
        raise Refused(400, "max_tokens must be a positive integer")
    body["max_tokens"] = min(wanted, config.most_answer_tokens)
    return body


def make_app(home):
    c = home.c

    async def read_body(request):
        held = bytearray()
        try:
            async with asyncio.timeout(c.body_s):
                async for piece in request.stream():
                    held += piece
                    if len(held) > c.most_body_bytes:
                        raise Refused(413, "the request is too large")
        except TimeoutError:
            raise Refused(408, "the request took too long to arrive") from None
        try:
            return json.loads(held)
        except (ValueError, RecursionError):
            raise Refused(400, "the request is not JSON") from None

    def given(request):
        return request.headers.get("authorization", "").encode("latin-1", "replace")

    def is_user(request):
        return hmac.compare_digest(given(request), f"Bearer {home._user_key}".encode())

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=home.running)

    @app.get("/homes/room")
    async def room(request: Request):
        asker = home.who_asks(given(request))
        if not asker:
            return error(401, "not allowed")
        return {"room": home.has_room_for(asker), "load": home.load, "model": c.model}

    @app.post("/homes/answer")
    async def answer(request: Request):
        asker = home.who_asks(given(request))
        if not asker:
            return error(401, "not allowed")
        number = request.headers.get("x-homes-request", "")
        if not re.fullmatch("[0-9a-f]{32}", number):
            return error(400, "request number missing")
        if (asker, number) in home.working:
            return error(409, "this request is being answered already")
        if not home.has_room_for(asker):
            return error(429, "no room")
        home.load += 1  # held while the rest of the request arrives
        home.working.add((asker, number))
        record = {"id": number, "kind": "home", "home": c.name, "asker": asker}

        async def release():
            home.load -= 1
            home.working.discard((asker, number))
            home.write(record)

        try:
            body = check_body(await read_body(request), c)
        except BaseException as failure:
            await release()
            if isinstance(failure, Refused):
                return error(failure.status, failure.message)
            raise
        return Stream(home.answer_for_home(body, record), c.answer_s + c.silence_s, release)

    @app.get("/v1/models")
    async def models(request: Request):
        if not is_user(request):
            return error(401, "not allowed")
        return {"object": "list", "data": [{"id": c.model, "object": "model", "owned_by": "homes"}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        if not is_user(request):
            return error(401, "not allowed")
        if home.open >= c.most_open:
            return error(429, "too many open requests")
        home.open += 1
        number = uuid.uuid4().hex
        record = {"id": number, "kind": "user", "home": c.name, "t": time.time()}
        record |= {"outcome": "user gone", "restarts": 0, "tries": [], "answers": []}
        numbered = {"x-homes-request": number}
        source = None

        def finish():
            home.open -= 1
            home.write(record | {"end": time.time()})

        try:
            data = await read_body(request)
            body = check_body(data, c)
            strict = bool(body.get("tools") or body.get("response_format"))
            source = home.answer_user(body, number, record)
            if data.get("stream") is not True:
                reply = await _until_gone(_whole(source, number, c.model), request)
                record["outcome"] = "done" if reply else "user gone"
                finish()
                return JSONResponse(reply, headers=numbered) if reply else error(499, "user gone")
            first = await _until_gone(anext(source), request)
        except BaseException as failure:
            if source:
                await source.aclose()
            if isinstance(failure, NoHome):
                record["outcome"] = "left"
            elif isinstance(failure, Refused):
                record["outcome"] = "refused"
            elif isinstance(failure, Exception):
                record["outcome"] = "failed"
            finish()
            if isinstance(failure, NoHome):
                return error(503, "no home has room, please try again later", numbered)
            if isinstance(failure, Refused):
                return error(failure.status, failure.message, numbered)
            if isinstance(failure, Exception):
                log.error("request %s failed: %s", number, type(failure).__name__)
                return error(500, "the answer could not be completed", numbered)
            raise

        async def lines():
            item = first
            shown = False
            try:
                while True:
                    if item is None:
                        yield ALIVE
                    elif item[0] == "again":
                        if item[1] or shown:
                            if strict:  # a notice would break the format
                                record["outcome"] = "broken off"
                                yield line({"error": {"message": "the answering home went off"}})
                                return
                            if item[1]:
                                yield line(_chunk(number, c.model, NOTICE))
                    else:
                        shown = shown or has_text(item[1])
                        yield line({**item[1], "id": number, "model": c.model})
                    item = await anext(source)
            except StopAsyncIteration:
                record["outcome"] = "done"
                yield DONE
            except (NoHome, Refused) as failure:
                record["outcome"] = "refused" if isinstance(failure, Refused) else "time limit"
                yield line({"error": {"message": "the answer could not be completed"}})
            except Exception as failure:  # its text could hold a part of the answer
                log.error("request %s failed: %s", number, type(failure).__name__)
                record["outcome"] = "failed"
                yield line({"error": {"message": "the answer could not be completed"}})

        async def release():
            try:
                await source.aclose()
            finally:
                finish()

        return Stream(lines(), c.answer_s + c.silence_s, release, numbered)

    return app


class Stream(StreamingResponse):
    """A stream that ends its source as soon as the reader is gone, also while waiting.

    ``release`` is called once at the end, also if the source was never started: such a
    source would not run a clean-up of its own.
    """

    def __init__(self, source, limit_s, release, headers=None):
        super().__init__(source, media_type="text/event-stream", headers=headers)
        self.source, self.limit_s, self.release = source, limit_s, release

    async def __call__(self, scope, receive, send):
        async def gone():
            while (await receive())["type"] != "http.disconnect":
                pass

        sending = asyncio.ensure_future(self.stream_response(send))
        leaving = asyncio.ensure_future(gone())
        try:
            # The limit also holds for a reader who stays but stops reading.
            await asyncio.wait(
                {sending, leaving}, timeout=self.limit_s, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            for task in (sending, leaving):
                task.cancel()
            try:
                results = await asyncio.gather(sending, leaving, return_exceptions=True)
                await self.source.aclose()
            finally:
                await self.release()
        failure = results[0]
        if isinstance(failure, Exception) and not isinstance(failure, OSError):
            raise failure


async def _until_gone(work, request):
    """The result of ``work``, or cancellation of it when the user goes away."""
    working = asyncio.ensure_future(work)
    try:
        while not (await asyncio.wait({working}, timeout=0.5))[0]:
            if await request.is_disconnected():
                working.cancel()
        return await working
    except asyncio.CancelledError:
        working.cancel()
        raise


def _chunk(number, model, text):
    return {
        "id": number,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
    }


async def _whole(source, number, model):
    """The complete answer for a user who did not ask for a stream."""
    message, calls, finish, usage = {"role": "assistant", "content": ""}, {}, None, None
    async for item in source:
        if item is None:
            continue
        kind, chunk = item
        if kind == "again":  # nothing was shown yet, so simply start over
            message, calls, finish = {"role": "assistant", "content": ""}, {}, None
            continue
        usage = chunk.get("usage") or usage
        for choice in chunk["choices"][:1]:
            delta = choice.get("delta") or {}
            for key in ("content", "reasoning_content"):
                if isinstance(delta.get(key), str):
                    message[key] = message.get(key, "") + delta[key]
            for part in delta.get("tool_calls") or ():
                call = calls.setdefault(
                    part.get("index", 0),
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                call["id"] = part.get("id") or call["id"]
                for key in ("name", "arguments"):
                    call["function"][key] += (part.get("function") or {}).get(key) or ""
            finish = choice.get("finish_reason") or finish
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
    return {
        "id": number,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": usage,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        for name in ("HOMES_SECRET", "HOMES_USER_KEY", "HOMES_SERVER_KEY"):
            if name in os.environ:
                raise ConfigError(f"{name} is not used any more: secrets are read from files only")
        config = Config.load(args.config)
        server_key = os.environ.get("HOMES_SERVER_KEY_FILE")
        home = Home(
            config,
            {h["name"]: read_secret(h["secret_file"]) for h in config.homes},
            read_secret(os.environ["HOMES_USER_KEY_FILE"]),
            read_secret(server_key, least=1) if server_key else None,
        )
    except (ConfigError, OSError, ValueError, TypeError) as failure:
        sys.exit(f"home: {failure}")
    except KeyError as failure:
        sys.exit(f"home: {failure} is missing")
    uvicorn.run(
        make_app(home),
        host=config.listen,
        port=config.port,
        access_log=False,
        log_level="warning",
        server_header=False,
        timeout_keep_alive=620,
        timeout_graceful_shutdown=5,
    )


if __name__ == "__main__":
    main()
