"""Starts a group of homes on this computer, each with a stand-in model server.

Used by the tests and by measure.py. Between two programs there is a relay with a delay.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent


def free_ports(count):
    """Ports below those that the system gives to outgoing connections, which would otherwise
    sometimes take one before a program of the group listens on it."""
    found = []
    for port in random.sample(range(12_000, 32_000), 1000):
        with contextlib.suppress(OSError), socket.create_server(("127.0.0.1", port)):
            found.append(port)
        if len(found) == count:
            return found
    raise RuntimeError("no free ports")


class Group:
    """``names`` are homes with a model server; ``entry`` adds a program without one."""

    def __init__(self, folder, names, *, entry=False, delay_ms=0.0, speed=1.0, **settings):
        self.folder, self.names = Path(folder), list(names)
        self.programs = [*names, *(["entry"] if entry else [])]
        self.delay_ms, self.speed, self.settings = delay_ms, speed, settings
        self.user_key = self._secret_file("user.key")
        self.secrets = {}
        self.processes = {}
        ports = free_ports(len(self.programs) + 2 * len(self.names))
        self.port = dict(zip(self.programs, ports, strict=False))
        rest = ports[len(self.programs) :]
        self.relay_port = dict(zip(self.names, rest, strict=False))
        self.server_port = dict(zip(self.names, rest[len(self.names) :], strict=True))

    def __enter__(self):
        try:
            for name in self.names:
                self.start_server(name)
            pairs = [f"{self.relay_port[n]}:{self.port[n]}" for n in self.names]
            self._start("relay", ["relay.py", str(self.delay_ms), *pairs])
            for name in self.programs:
                self.start_home(name)
            for name in self.programs:
                self.wait_ready(name)
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *_):
        self.stop()

    def _secret_file(self, file):
        path = self.folder / file
        path.touch(mode=0o600)
        path.write_text(secret := secrets.token_hex(16))
        return secret

    def secret(self, name, other="watch"):
        """That of a pair of homes. "watch" is not a home: this class asks as it."""
        pair = "-".join(sorted((name, other)))
        if pair not in self.secrets:
            self.secrets[pair] = self._secret_file(f"{pair}.secret")
        return self.secrets[pair]

    def _start(self, key, arguments, env=None):
        with open(self.folder / f"{key}.log", "ab") as out:
            self.processes[key] = subprocess.Popen(
                [sys.executable, str(HERE / arguments[0]), *arguments[1:]],
                stdout=out,
                stderr=subprocess.STDOUT,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1", **(env or {})},
            )

    def start_server(self, name):
        port = str(self.server_port[name])
        self._start(f"server-{name}", ["standin.py", port, "--speed", str(self.speed)])

    def start_home(self, name):
        others = []
        for other in [*self.programs, "watch"]:
            if other != name:
                self.secret(name, other)
                file = "-".join(sorted((name, other))) + ".secret"
                others.append({"name": other, "secret_file": file})
                if other in self.names:  # the rest may ask but is not asked
                    others[-1]["url"] = f"http://127.0.0.1:{self.relay_port[other]}"
        config = {
            "name": name,
            "port": self.port[name],
            "model": "group-model",
            "homes": others,
            "records": str(self.folder / f"{name}.jsonl"),
            **self.settings,
        }
        if name in self.server_port:
            config |= {
                "model_server": f"http://127.0.0.1:{self.server_port[name]}",
                "server_model": "stand-in",
            }
        path = self.folder / f"{name}.json"
        path.write_text(json.dumps(config))
        path.chmod(0o600)
        env = {"HOMES_USER_KEY_FILE": str(self.folder / "user.key")}
        self._start(name, ["home.py", str(path)], env)

    def wait_ready(self, name, limit_s=30):
        end = time.monotonic() + limit_s
        while time.monotonic() < end:
            if self.processes[name].poll() is not None:
                break
            with contextlib.suppress(httpx.HTTPError):
                if self.room(name)["room"] or name not in self.server_port:
                    return
            time.sleep(0.05)
        raise RuntimeError(f"{name} did not start: {(self.folder / f'{name}.log').read_text()}")

    def user(self, name, key=None, **more):
        """A client of a user of this home."""
        return httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{self.port[name]}",
            headers={"authorization": f"Bearer {key or self.user_key}"},
            timeout=httpx.Timeout(900, connect=10),
            limits=httpx.Limits(max_connections=None),
            trust_env=False,
            **more,
        )

    def signal(self, name, number):
        """To the program and the model server of a home, as if the whole home did it."""
        for key in (name, f"server-{name}"):
            if key in self.processes:
                self.processes[key].send_signal(number)

    def room(self, name):
        reply = httpx.get(
            f"http://127.0.0.1:{self.port[name]}/homes/room",
            headers={"authorization": f"Bearer {self.secret(name)}"},
            trust_env=False,
        )
        return reply.json()

    def records(self, name):
        path = self.folder / f"{name}.jsonl"
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    def stop(self):
        for process in self.processes.values():
            if process.poll() is None:
                process.kill()  # also ends one that is stopped by SIGSTOP
        for process in self.processes.values():
            process.wait()
