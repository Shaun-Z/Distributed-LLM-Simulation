"""Runs the whole test with a second server and cleans up. Started on the first one.

    python prototype/two_computers/conduct.py SECOND OUT [--llama LLAMA_SERVER MODEL.gguf]

SECOND is a login that works without a password; no password is ever asked for or used. The second
server gets one new folder in /tmp, which is deleted at the end, also after an error. Everything
there runs on 4 processor threads (limited.sh) and listens on 127.0.0.1 only. Only processes that
this script started are stopped, by their number. It stops at once if look.sh says so.

OUT gets the results: times and outcomes only.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SSH = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10"]
SSH += ["-o", "ControlMaster=no", "-o", "ControlPath=none", "-o", "ForwardAgent=no"]
SSH += ["-o", "ForwardX11=no", "-o", "ExitOnForwardFailure=yes"]
FORWARDS = ["-L", "18702:127.0.0.1:18702", "-R", "18701:127.0.0.1:18701"]

# Reads only. Processes are found by their folder and program file, not by their name.
LEFT = r"""
for x in /tmp/homes-two-*; do [ -O "$x" ] && echo "folder:$x"; done
for p in /proc/[0-9]*; do
    case "$(readlink $p/cwd 2>/dev/null) $(readlink $p/exe 2>/dev/null)" in
        */tmp/homes-two-*) echo "process:${p#/proc/}" ;;
    esac
done
ss -ltn | grep -oE '[^ ]*:1870[12] '
echo end
"""


def say(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


class Program:
    """A process of ours whose output is read line by line."""

    def __init__(self, command, name):
        self.name, self.lines, self.seen = name, queue.Queue(), []
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            self.lines.put(line.decode(errors="replace").strip())
        self.lines.put(None)

    def wait_for(self, text, limit_s):
        """The first line that starts with ``text``."""
        end = time.monotonic() + limit_s
        while True:
            try:
                line = self.lines.get(timeout=max(0, end - time.monotonic()))
            except queue.Empty:
                raise RuntimeError(f"{self.name}: no '{text}' within {limit_s} s") from None
            if line is None:
                raise RuntimeError(f"{self.name} ended: {' | '.join(self.seen[-5:])}")
            self.seen.append(line)
            if line.startswith(text):
                return line

    def finish(self, limit_s):
        with contextlib.suppress(RuntimeError):
            self.wait_for("(never)", limit_s)
        code = self.process.wait(timeout=5)
        if code:
            raise RuntimeError(f"{self.name} failed: {' | '.join(self.seen[-5:])}")

    def stop(self, number=signal.SIGTERM):
        if self.process.poll() is None:
            self.process.send_signal(number)
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


class Conductor:
    def __init__(self, second, out, ssh_options):
        self.second, self.out = second, out
        self.ssh = ["ssh", *SSH, *ssh_options]
        self.scp = ["scp", "-q", "-rp", *SSH, *ssh_options]
        self.work = Path(tempfile.mkdtemp(prefix="homes-test-"))
        self.test = self.work / "test"
        self.there = None  # the folder on the second server
        self.running = []

    def remote(self, command, **more):
        return subprocess.run(
            [*self.ssh, self.second, command], capture_output=True, text=True, timeout=60, **more
        )

    def look(self):
        with open(HERE / "look.sh") as script:
            said = self.remote("sh -s", stdin=script)
        lines = said.stdout.strip().splitlines()
        say("the second server: " + "; ".join(lines or ["no answer", said.stderr.strip()]))
        if said.returncode or not lines or lines[-1] != "OK":
            raise RuntimeError("not started")

    def copy(self):
        subprocess.run([sys.executable, HERE / "first.py", "prepare", self.test], check=True)
        said = self.remote("mktemp -d /tmp/homes-two-XXXXXXXXXX")
        name = said.stdout.strip()
        if not re.fullmatch(r"/tmp/homes-two-[A-Za-z0-9]{10}", name):
            raise RuntimeError(f"no folder there: {said.stderr.strip()}")
        self.there = name
        subprocess.run(
            [*self.scp, self.test / "homes-two", f"{self.second}:{name}/"], check=True, timeout=60
        )
        say("copied to a new folder in /tmp there")

    def start(self, program):
        self.running.append(program)
        return program

    def end(self, program, number=signal.SIGTERM):
        program.stop(number)
        self.running.remove(program)

    def home_there(self, *more):
        """The second home. With a terminal: when this ssh ends, the programs there end too."""
        command = (
            f'exec sh {self.there}/homes-two/limited.sh "$HOME/.local/bin/uv" {" ".join(more)}'
        )
        home = self.start(Program([*self.ssh, "-tt", self.second, command], "the home there"))
        say(home.wait_for("processor threads", 30))
        home.wait_for("READY", 600)
        return home

    def connection(self):
        # "cat" does nothing and ends with this ssh. With -N instead, SSH holds small packets back.
        # The echo says that the connection is open: ssh ends if a forward is refused.
        connection = self.start(
            Program([*self.ssh, *FORWARDS, self.second, "echo open; exec cat"], "the connection")
        )
        connection.wait_for("open", 30)
        return connection

    def home_here(self):
        """The second home on this computer, without SSH, for comparison."""
        folder = self.work / "local"
        if not folder.exists():
            shutil.copytree(self.test / "homes-two", folder)
        home = self.start(Program([sys.executable, "-I", folder / "second.py"], "the home here"))
        home.wait_for("READY", 60)
        return home

    def first(self, *arguments):
        command = [sys.executable, HERE / "first.py", arguments[0], self.test, *arguments[1:]]
        return self.start(Program([*map(str, command), "--wait", "30"], f"first.py {arguments[0]}"))

    def keep(self, name, as_name):
        shutil.copyfile(self.test / f"result-{name}.json", self.out / f"{as_name}.json")

    def measure(self, as_name, count):
        test = self.first("test", "--count", count)
        test.finish(240)
        self.running.remove(test)
        self.keep("test", as_name)
        result = json.loads((self.out / f"{as_name}.json").read_text())
        key = "until the first text, without the model server"
        say(f"{as_name}: " + str({w: v[key]["median_ms"] for w, v in result["times"].items()}))

    def cut(self, as_name, connection, freeze):
        test = self.first("cut")
        test.wait_for("Please CUT", 60)
        time.sleep(2)
        if freeze:  # as in a power cut: silent, but not closed
            connection.process.send_signal(signal.SIGSTOP)
        else:
            self.end(connection)
        test.wait_for("Noticed", 30)
        if freeze:
            self.end(connection, signal.SIGKILL)
        time.sleep(1)
        connection = self.connection()
        test.finish(60)
        self.running.remove(test)
        self.keep("cut", as_name)
        result = json.loads((self.out / f"{as_name}.json").read_text())
        say(f"{as_name}: " + str({k: v for k, v in result.items() if k != "answered by"}))
        return connection

    def run(self, rounds, count, model):
        self.look()
        self.copy()
        home = self.home_there()
        for n in range(1, rounds + 1):
            here = self.home_here()
            self.measure(f"test-one-computer-{n}", count)
            self.end(here)
            connection = self.connection()
            self.measure(f"test-two-computers-{n}", count)
            self.end(connection)
        connection = self.connection()
        for n in range(1, rounds + 1):
            connection = self.cut(f"cut-ended-{n}", connection, False)
        for n in range(1, rounds + 1):
            connection = self.cut(f"cut-silent-{n}", connection, True)
        if model:
            self.end(home)
            home = self.home_there("--model")
            test = self.first("model", *model)
            test.finish(120)
            self.running.remove(test)
            self.keep("model", "model")
            say("model: done")

    def left_there(self):
        """Our folder, processes that run in it or from it, and our ports, on the second server."""
        said = self.remote(LEFT)
        lines = said.stdout.split()
        if said.returncode or lines[-1:] != ["end"]:
            raise RuntimeError(f"the second server could not be checked: {said.stderr.strip()}")
        return lines[:-1]

    def clean(self):
        """Stops what runs, deletes the folders, and shows that nothing is left."""
        for program in reversed(self.running[:]):
            program.stop()
        if self.there:
            end = time.monotonic() + 20
            while busy := [x for x in self.left_there() if not x.startswith("folder:")]:
                if time.monotonic() > end:
                    # Shown, not stopped: the folder stays, and somebody has to look.
                    raise RuntimeError(f"still there, the folder is not deleted: {busy}")
                time.sleep(1)
            self.remote(f"rm -r {self.there}")
            say(f"left on the second server: {self.left_there() or 'nothing'}")
        # steady.py names our folder only in its environment (HOME), the others in their command.
        mark = f"{self.work}/".encode()
        busy = set()
        for path in Path("/proc").glob("[0-9]*"):
            for name in ("cmdline", "environ"):
                with contextlib.suppress(OSError):  # it ended, or is another user's
                    if mark in (path / name).read_bytes():
                        busy.add(path.name)
        if busy:
            raise RuntimeError(f"still running here, {self.work} is not deleted: {sorted(busy)}")
        shutil.rmtree(self.work)
        say("left on this server: nothing")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("second")
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--llama", nargs=2, metavar=("LLAMA_SERVER", "MODEL"))
    parser.add_argument("--ssh-config", help="for a rehearsal")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    os.umask(0o077)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    options = ["-F", args.ssh_config] if args.ssh_config else []
    conductor = Conductor(args.second, args.out, options)
    try:
        conductor.run(args.rounds, args.count, args.llama)
        say("finished")
    except (RuntimeError, OSError, subprocess.SubprocessError) as failure:
        say(f"stopped: {failure}")
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        say("stopped early")
        raise SystemExit(1) from None
    finally:
        # A second signal does not interrupt the clean-up.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        conductor.clean()


if __name__ == "__main__":
    main()
