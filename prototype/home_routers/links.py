"""The programs that connect the homes, used as they are: Yggstack, and Nebula for comparison.

python prototype/home_routers/links.py FOLDER     # gets both, checks them (about 30 MB)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

YGGSTACK = (
    "https://github.com/yggdrasil-network/yggstack/releases/download/1.0.7/"
    "yggstack-linux-amd64-static",
    "148bcd928b70ad383e08081f341d7cb1e54d4c5dc444804b79d794a30d7c6555",
)
NEBULA = (
    "https://github.com/slackhq/nebula/releases/download/v1.12.0/nebula-linux-amd64.tar.gz",
    "44bf6ae565cf7e5391ca49e8c5f9e3b825755c385eacf79a1f0d28a0b7d3fe51",
)
PORT = 4242


def fetch(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (address, digest) in {"yggstack": YGGSTACK, "nebula.tar.gz": NEBULA}.items():
        ask = urllib.request.Request(address, headers={"User-Agent": "curl"})
        with urllib.request.urlopen(ask, timeout=60) as reply:
            data = reply.read(50_000_000)
        if hashlib.sha256(data).hexdigest() != digest:
            sys.exit(f"Stopped: {name} has a wrong checksum.")
        (folder / name).write_bytes(data)
    (folder / "yggstack").chmod(0o700)
    with tarfile.open(folder / "nebula.tar.gz") as tar:
        tar.extractall(folder, filter="data")


def tool(command, folder):
    env = {"PATH": "/usr/bin:/bin:/usr/sbin", "HOME": str(folder)}
    done = subprocess.run(
        list(map(str, command)), cwd=folder, env=env, capture_output=True, text=True, check=True
    )
    return done.stdout


class Yggstack:
    """Joins ports on 127.0.0.1 of different homes. Members are known by their keys.

    ``helpers`` are homes that let connections in; the others connect to them at the start.
    """

    def __init__(self, programs, folder, home, helpers=(), backoff="?maxbackoff=5s"):
        self.program, self.home, self.process = Path(programs) / "yggstack", home, None
        self.folder = Path(folder) / f"ygg{home.k}"
        self.folder.mkdir()
        self.settings = json.loads(tool([self.program, "-genconf", "-json"], self.folder)) | {
            "Listen": [f"tls://0.0.0.0:{PORT}"] if home.kind == "open" else [],
            "Peers": [f"tls://{h.address}:{PORT}{backoff}" for h in helpers if h.k != home.k],
            "MulticastInterfaces": [],
            "AdminListen": "none",
            "IfName": "none",
            "NodeInfoPrivacy": True,
        }
        self._save()
        self.address, self.key = (
            tool([self.program, "-useconffile", "c.json", what], self.folder).strip()
            for what in ("-address", "-publickey")
        )

    def _save(self):
        path = self.folder / "c.json"
        path.touch(mode=0o600)
        path.write_text(json.dumps(self.settings))

    def allow(self, others):
        """Only these members may connect to this home as their helper."""
        self.settings["AllowedPublicKeys"] = [o.key for o in others]
        self._save()

    def start(self, offers=(), reaches=(), socks=None):
        """offers: (port in the network, port here); reaches: (port here, member, its port)."""
        command = [self.program, "-useconffile", "c.json"]
        for port, here in offers:
            command += ["-remote-tcp", f"{port}:127.0.0.1:{here}"]
        for here, other, port in reaches:
            command += ["-local-tcp", f"127.0.0.1:{here}:[{other.address}]:{port}"]
        if socks:
            command += ["-socks", f"127.0.0.1:{socks}"]
        with open(self.folder / "log.txt", "ab") as log:
            self.process = self.home.start(
                command,
                cwd=self.folder,
                env={"PATH": "/usr/bin:/bin:/usr/sbin", "HOME": str(self.folder)},
                stdout=log,
                stderr=log,
            )

    def stop(self):
        self.process.kill()
        self.process.wait()

    def log(self):
        return (self.folder / "log.txt").read_text()


class Nebula:
    """Puts the homes into a network 10.77.0.0/24 of their own, directly if it can."""

    def __init__(self, programs, folder, home, helpers):
        self.program, self.home, self.address = Path(programs), home, f"10.77.0.{home.k}"
        self.folder = Path(folder)
        if not (self.folder / "ca.key").exists():
            tool([self.program / "nebula-cert", "ca", "-name", "homes"], self.folder)
        sign = ["sign", "-name", home.space, "-networks", f"{self.address}/24"]
        tool([self.program / "nebula-cert", *sign], self.folder)
        helps, others = home in helpers, [f"10.77.0.{h.k}" for h in helpers if h is not home]
        settings = {
            "pki": {"ca": "ca.crt", "cert": f"{home.space}.crt", "key": f"{home.space}.key"},
            "static_host_map": {f"10.77.0.{h.k}": [f"{h.address}:{PORT}"] for h in helpers},
            "lighthouse": {"am_lighthouse": helps, "hosts": [] if helps else others},
            "listen": {"host": "0.0.0.0", "port": PORT},
            # Without this, it uses the helper at first even where a direct way is possible.
            "punchy": {"punch": True, "respond": True, "delay": "1ms", "respond_delay": "200ms"},
            "relay": {"am_relay": helps, "use_relays": True, "relays": [] if helps else others},
            "tun": {"dev": "neb", "mtu": 1300},
            "firewall": {
                "outbound": [{"port": "any", "proto": "any", "host": "any"}],
                "inbound": [{"port": 8000, "proto": "tcp", "host": "any"}],
            },
        }
        (self.folder / f"{home.space}.json").write_text(json.dumps(settings))

    def start(self):
        with open(self.folder / f"{self.home.space}.log", "ab") as log:
            self.process = self.home.start(
                [self.program / "nebula", "-config", f"{self.home.space}.json"],
                cwd=self.folder,
                env={"PATH": "/usr/bin:/bin", "HOME": str(self.folder), "GOMAXPROCS": "2"},
                stdout=log,
                stderr=log,
            )


if __name__ == "__main__":
    os.umask(0o077)
    fetch(Path(sys.argv[1]))
