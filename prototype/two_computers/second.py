"""The home on the second computer. Started by start.sh; Ctrl-C stops everything it started.

Runs home.py and a model server, both reachable from this computer only (127.0.0.1). The first
computer reaches them through an SSH connection. Nothing is recorded here.

    sh start.sh            # a stand-in instead of a model
    sh start.sh --model    # llama.cpp and a small model, downloaded into this folder and checked
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
FIRST_PORT, SECOND_PORT = 18701, 18702  # the same numbers on both computers
MODEL_NAME = "two-computers"
MODEL = (
    "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/"
    "9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
)
LLAMA = "https://github.com/ggml-org/llama.cpp/releases/download/b13368/llama-b13368-bin-"
LLAMA_FOR = {
    ("Darwin", "arm64"): (
        "macos-arm64.tar.gz",
        "615d610946ca893197d29d6fe4fced29db4a65aafc06c6883617902cdf8b066c",
    ),
    ("Linux", "x86_64"): (
        "ubuntu-x64.tar.gz",
        "20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83",
    ),
    ("Linux", "aarch64"): (
        "ubuntu-arm64.tar.gz",
        "d8d87879ea308f4f3e6bfcd2ed2b913e39da20d1da890958607be6aa51494580",
    ),
}


def say(text):
    with contextlib.suppress(OSError):  # the window may be gone
        print(text, flush=True)


def is_free(port):
    try:
        with socket.create_server(("127.0.0.1", port)):
            return True
    except OSError:
        return False


def any_port():
    with socket.create_server(("127.0.0.1", 0)) as s:
        return s.getsockname()[1]


def settings(name, port, other, other_port, server_port, secret_file, **more):
    """The configuration of one of the two homes."""
    return {
        "name": name,
        "port": port,
        "model": MODEL_NAME,
        "model_server": f"http://127.0.0.1:{server_port}",
        "homes": [
            {
                "name": other,
                "url": f"http://127.0.0.1:{other_port}",
                "secret_file": str(secret_file),
            }
        ],
        "most_at_once": 1,
        # Long answers, so that there is time to cut the connection.
        "most_answer_tokens": 30_000,
        "answer_s": 1800,
        **more,
    }


def llama(server, model, port):
    """The command for a llama.cpp server that uses 4 processor threads and nothing else."""
    command = [str(server), "-m", str(model), "--offline", "--host", "127.0.0.1"]
    command += ["--port", str(port), "--threads", "4", "--threads-batch", "4", "--poll", "0"]
    command += ["--parallel", "1", "--ctx-size", "4096", "--device", "none"]
    return command


class Home:
    """home.py with its model server, in ``folder``; stopped together."""

    def __init__(self, folder, program, config, server_command, secrets):
        self.folder, self.config, self.processes = Path(folder), config, []
        self.secret = Path(config["homes"][0]["secret_file"]).read_text().strip()
        path = self.folder / "config.json"
        path.write_text(json.dumps(config))
        path.chmod(0o600)
        # Nothing of the settings of this shell reaches the programs.
        self.env = {"PATH": "/usr/bin:/bin", "HOME": str(self.folder)}
        self.commands = [
            (server_command, self.env),
            ([sys.executable, "-I", str(program), str(path)], self.env | secrets),
        ]

    def __enter__(self):
        try:
            for command, env in self.commands:
                with open(self.folder / "log.txt", "ab") as out:
                    self.processes.append(
                        subprocess.Popen(
                            command, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=out
                        )
                    )
            end = time.monotonic() + 60
            while not (self.room(self.config["port"]) or {}).get("room"):
                self.check()
                if time.monotonic() > end:
                    raise RuntimeError(f"no answer; see {self.folder / 'log.txt'}")
                time.sleep(0.1)
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *_):
        self.stop()

    def check(self):
        if any(p.poll() is not None for p in self.processes):
            raise RuntimeError(f"a program ended; see {self.folder / 'log.txt'}")

    def room(self, port):
        """What a home says about its room, or None if it does not answer."""
        with contextlib.suppress(httpx.HTTPError, ValueError):
            reply = httpx.get(
                f"http://127.0.0.1:{port}/homes/room",
                headers={"authorization": f"Bearer {self.secret}"},
                timeout=3,
                trust_env=False,
            )
            return reply.json() if reply.status_code == 200 else None

    def stop(self):
        for p in self.processes:
            if p.poll() is None:
                p.kill()
        for p in self.processes:
            p.wait()


def fetch(address, digest, path):
    """Downloads a file, unless it is there, and refuses it if the checksum is wrong."""
    if path.exists():
        return
    part = path.with_suffix(".part")
    found, got = hashlib.sha256(), 0
    with (
        httpx.stream("GET", address, follow_redirects=True, timeout=60) as reply,
        open(part, "wb") as out,
    ):
        reply.raise_for_status()
        for piece in reply.iter_bytes():
            got += len(piece)
            if got > 1e9:
                break
            found.update(piece)
            out.write(piece)
    if found.hexdigest() != digest:
        part.unlink()
        raise RuntimeError("the download has a wrong checksum and was deleted")
    part.rename(path)


def fetch_llama():
    kind = platform.system(), platform.machine()
    if kind not in LLAMA_FOR:
        raise RuntimeError(f"no llama.cpp for {' '.join(kind)}; please start without --model")
    if shutil.disk_usage(HERE).free < 2e9:
        raise RuntimeError("less than 2 GB free on the disk; please start without --model")
    say("Getting llama.cpp and the model (about 0.5 GB) ...")
    ending, digest = LLAMA_FOR[kind]
    archive, model = HERE / "llama.tar.gz", HERE / "model.gguf"
    fetch(LLAMA + ending, digest, archive)
    fetch(*MODEL, model)
    with tarfile.open(archive) as tar:
        tar.extractall(HERE / "llama", filter="data")
    return next((HERE / "llama").rglob("llama-server")), model


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", action="store_true", help="llama.cpp and a small model")
    args = parser.parse_args()

    def end(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, end)
    signal.signal(signal.SIGTERM, end)
    signal.signal(signal.SIGHUP, end)  # the window was closed
    try:
        if not is_free(SECOND_PORT):
            sys.exit(
                f"Port {SECOND_PORT} is in use on this computer. Is this program running already? "
                "Please stop it first."
            )
        port = any_port()
        if args.model:
            command = llama(*fetch_llama(), port)
        else:
            command = [sys.executable, "-I", str(HERE / "steady.py"), str(port)]
        secret = HERE / "homes.secret"
        config = settings("second", SECOND_PORT, "first", FIRST_PORT, port, secret)
        secrets = {"HOMES_USER_KEY_FILE": str(HERE / "user.secret")}
        with Home(HERE, HERE / "home.py", config, command, secrets) as home:
            say("READY.")
            say("Ctrl-C stops this home.")
            connected = False
            while True:
                home.check()
                # SSH listens on this port while it is connected.
                now = not is_free(FIRST_PORT)
                if now != connected:
                    say("CONNECTED." if now else "NOT CONNECTED any more.")
                connected = now
                time.sleep(3)
    except KeyboardInterrupt:
        say("\nStopped. Nothing of it is running any more.")
    except (RuntimeError, OSError, httpx.HTTPError) as failure:
        sys.exit(f"Stopped: {failure}")


if __name__ == "__main__":
    os.umask(0o077)
    main()
