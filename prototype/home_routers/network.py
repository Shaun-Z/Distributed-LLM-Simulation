"""Homes behind simulated home routers, with an "internet" between them, on one Linux computer.

    python prototype/home_routers/network.py          # which routers can connect directly
    python prototype/home_routers/network.py delay    # is the simulated delay what it should be

Needs no root: everything is in a closed network of its own (Linux namespaces) that has no way out
and disappears with the program. It uses only kernel modules that are already loaded, and stops
otherwise, because loading one would affect the whole computer.

Kinds of home (KINDS), as seen by the other homes:
    same      the router keeps one outside port for every destination
    new       the router takes a new outside port for each destination
    two       two routers in a row (addresses shared by the provider), both "same"
    two-new   two routers in a row, the provider's is "new"
    open      connections from outside are let in: a public address, as with IPv6. It also stands
              for a port that was opened in the router; address translation is then left out.
All routers let in only answers from the address and port that the home has written to.
"""

from __future__ import annotations

import ast
import fcntl
import itertools
import json
import os
import platform
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KINDS = ("same", "new", "two", "two-new", "open")
MODULES = ("tun", "veth", "nf_tables", "nf_nat", "nft_chain_nat", "nft_masq", "nft_ct")
BUSY = 50  # wait while the load is higher
THREADS = 4
PORT = 4242  # of the program that connects the homes


def run(command, **more):
    done = subprocess.run(command, shell=True, capture_output=True, text=True, **more)
    if done.returncode:
        raise RuntimeError(f"{command}\n{done.stderr}")
    return done.stdout


def check_modules():
    """Stops if the kernel would have to load a module."""
    there = {line.split()[0] for line in Path("/proc/modules").read_text().splitlines()}
    builtin = Path(f"/lib/modules/{platform.release()}/modules.builtin").read_text()
    there |= {Path(line).stem.replace("-", "_") for line in builtin.splitlines()}
    if missing := [m for m in MODULES if m not in there]:
        sys.exit(
            f"Stopped: the kernel module {', '.join(missing)} is not loaded. Using it would load "
            "it for the whole computer; that needs the agreement of the person in charge."
        )


def wait_until_calm(limit_s=600):
    """Waits for a load of at most BUSY, then keeps to the THREADS that are least busy."""
    end = time.monotonic() + limit_s
    while (load := os.getloadavg()[0]) > BUSY:
        if time.monotonic() > end:
            sys.exit(f"Stopped: the load is still {load:.0f}.")
        time.sleep(5)

    def used():
        lines = Path("/proc/stat").read_text().splitlines()
        rows = [x.split() for x in lines if x.startswith("cpu") and x[3] != " "]
        return {int(r[0][3:]): sum(map(int, r[1:4] + r[6:8])) for r in rows}

    before = used()
    time.sleep(0.5)
    now = {k: v - before.get(k, v) for k, v in used().items() if k in os.sched_getaffinity(0)}
    os.sched_setaffinity(0, sorted(now, key=now.get)[:THREADS])
    return round(load, 1)


def closed_network(main):
    """Runs ``main`` in a network and process list of its own; all its programs end with it."""
    if os.environ.get("CLOSED_NETWORK") != "yes":
        check_modules()
        load = wait_until_calm()
        command = ["unshare", "-r", "-n", "-m", "-p", "-f", "--kill-child", "--mount-proc"]
        command += [sys.executable, "-B", *sys.argv]
        sys.exit(
            subprocess.run(
                command, env=os.environ | {"CLOSED_NETWORK": "yes", "LOAD": str(load)}
            ).returncode
        )
    run("mount -t tmpfs none /run; mkdir /run/netns; ip link set lo up")
    run("sysctl -qw net.ipv4.ip_forward=1")
    main()


def cable(outer, name, outer_address, inner, inner_name, inner_address):
    """Connects two network spaces; the inner one sends everything else through the outer one."""
    run("ip link add half0 type veth peer name half1")
    ends = ((outer, "half0", name, outer_address), (inner, "half1", inner_name, inner_address))
    for space, half, new_name, address in ends:
        at = f"ip -n {space}" if space else "ip"
        if space:
            run(f"ip link set {half} netns {space}")
        run(f"{at} link set {half} name {new_name}; {at} addr add {address}/24 dev {new_name}")
        run(f"{at} link set {new_name} up")
    run(f"ip -n {inner} route add default via {outer_address}")


def space(name):
    run(f"ip netns add {name}; ip -n {name} link set lo up")
    run(f"ip netns exec {name} sysctl -qw net.ipv4.ip_forward=1")


def translate(router, how):
    """Address translation as in a home router; nothing unasked comes in."""
    rules = f"""
table ip nat {{
  chain c_out {{
    type nat hook postrouting priority 100;
    oifname "wan" masquerade {how}
  }}
}}
table inet filter {{
  chain c_forward {{
    type filter hook forward priority 0; policy drop;
    ct state established,related accept
    iifname "lan" accept
  }}
  chain c_input {{
    type filter hook input priority 0; policy accept;
    iifname "wan" ct state new drop
  }}
}}"""
    run(f"ip netns exec {router} nft -f -", input=rules)


class Home:
    """Home number ``k`` (1 to 250) of a kind; programs run in the network space ``self.space``."""

    def __init__(self, k, kind):
        assert kind in KINDS
        self.k, self.kind, self.space, self.router = k, kind, f"h{k}", f"r{k}"
        self.outermost = f"p{k}" if kind.startswith("two") else self.router
        self.outside, self.address = f"198.51.{k}.2", f"192.168.{k}.2"
        for name in {self.space, self.router, self.outermost}:
            space(name)
        self.card = self._card()
        if self.outermost != self.router:
            cable(self.outermost, "lan", f"100.64.{k}.1", self.router, "wan", f"100.64.{k}.2")
            translate(self.outermost, "fully-random" if kind == "two-new" else "")
        if kind == "open":
            self.address = f"203.0.{k}.2"
        else:
            translate(self.router, "fully-random" if kind == "new" else "")
        cable(self.router, "lan", self.address[:-1] + "1", self.space, "eth", self.address)

    def _card(self):
        """The outside card of the outermost router; its cable ends in internet.py."""
        with open("/proc/thread-self/ns/net") as here:
            with open(f"/run/netns/{self.outermost}") as there:
                os.setns(there.fileno(), os.CLONE_NEWNET)
            try:
                card = os.open("/dev/net/tun", os.O_RDWR | os.O_NONBLOCK)
                # TUNSETIFF with IFF_TUN | IFF_NO_PI
                fcntl.ioctl(card, 0x400454CA, struct.pack("16sH22x", b"wan", 0x1001))
            finally:
                os.setns(here.fileno(), os.CLONE_NEWNET)
        at = f"ip -n {self.outermost}"
        run(f"{at} addr add {self.outside}/24 dev wan; {at} link set wan up")
        run(f"{at} route add default dev wan")
        return card

    def start(self, command, **more):
        more = {"stdin": subprocess.DEVNULL} | more
        return subprocess.Popen(["ip", "netns", "exec", self.space, *map(str, command)], **more)

    def received(self):
        """Bytes that have arrived in this home."""
        path = "/sys/class/net/eth/statistics/rx_bytes"
        return int(run(f"ip netns exec {self.space} cat {path}"))

    def new_address(self):
        """The provider gives this home another outside address."""
        if self.kind == "open":
            new = f"203.0.{self.k}.77"
            at = f"ip -n {self.space}"
            run(f"{at} addr add {new}/24 dev eth; {at} addr del {self.address}/24 dev eth")
            run(f"{at} route replace default via 203.0.{self.k}.1")
            self.address = new
            return
        at = f"ip -n {self.outermost}"
        new = f"198.51.{self.k}.77" if self.outside.endswith(".2") else f"198.51.{self.k}.2"
        run(f"{at} addr add {new}/24 dev wan; {at} addr del {self.outside}/24 dev wan")
        run(f"{at} route replace default dev wan")
        self.outside = new

    def router_off(self):
        run(f"ip -n {self.router} link set wan down")

    def router_on(self):
        """The router has forgotten its connections, as after a restart."""
        way = f"via 100.64.{self.k}.1" if self.outermost != self.router else "dev wan"
        run(f"ip -n {self.router} link set wan up")
        run(f"ip -n {self.router} route replace default {way}")


class Internet:
    """Connects the homes. ``delay_ms`` is one way from home to home."""

    def __init__(self, homes, delay_ms=0.0, loss_percent=0.0, seed=1, look_for=""):
        given = {"delay_ms": delay_ms, "loss_percent": loss_percent, "seed": seed}
        given["look_for"] = look_for
        given["homes"] = {h.k: h.card for h in homes}
        self.process = subprocess.Popen(
            [sys.executable, "-I", str(HERE / "internet.py"), json.dumps(given)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            pass_fds=[h.card for h in homes],
        )

    def end(self):
        """What it did, with "counts" false if packets were too late for the run to count."""
        told = self.process.communicate("", timeout=20)[0]
        out = json.loads(told)
        late = out.get("later than set, ms")
        if out["set delay, ms"] and late:
            out["counts"] = late["p95"] <= out["set delay, ms"] / 10
        return out


# Tells the sender which address and port it has outside.
MIRROR = """
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("0.0.0.0", 4242))
while True:
    data, who = s.recvfrom(999)
    s.sendto(repr(who).encode(), who)
"""
# Asks two mirrors, gets the outside address of the other home, and then both send to each other.
MEET = """
import ast, socket, sys, time
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("0.0.0.0", 4242))
s.settimeout(5)
seen = []
for mirror in sys.argv[1:]:
    s.sendto(b"?", (mirror, 4242))
    seen.append(ast.literal_eval(s.recvfrom(999)[0].decode()))
print(seen, flush=True)
other = ast.literal_eval(sys.stdin.readline())
s.settimeout(0.05)
end, got = time.time() + 3, 0
while time.time() < end:
    s.sendto(b"hello", other)
    try:
        data, who = s.recvfrom(999)
        if data == b"hello":
            got, other = got + 1, who
    except OSError:
        pass
print(got > 3, flush=True)
"""


def pairs():
    """Which pairs connect directly, without any help except for learning their addresses."""
    mirrors = [Home(k, "open") for k in (1, 2)]
    numbers = itertools.count(10)
    all_pairs = [
        (kinds, [Home(next(numbers), kind) for kind in kinds])
        for kinds in itertools.combinations_with_replacement(KINDS, 2)
    ]
    internet = Internet(mirrors + [home for _, both in all_pairs for home in both])
    for home in mirrors:
        home.start(["python3", "-I", "-c", MIRROR])
    time.sleep(0.5)
    command = ["python3", "-I", "-c", MEET, *(m.address for m in mirrors)]
    pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "text": True}
    running = [(kinds, [h.start(command, **pipes) for h in both]) for kinds, both in all_pairs]
    results = []
    for kinds, both in running:
        seen = [ast.literal_eval(p.stdout.readline()) for p in both]
        for p, other in zip(both, reversed(seen), strict=True):
            p.stdin.write(repr(other[-1]) + "\n")
            p.stdin.flush()
        kept = [s[0][1] == s[1][1] for s in seen]
        results.append({"homes": kinds, "same outside port": kept})
    for result, (_, both) in zip(results, running, strict=True):
        result["direct"] = all([p.stdout.readline().strip() == "True" for p in both])
        print(json.dumps(result), flush=True)
    internet.end()


# Sends 500 packets a second to an echo and prints the times until they are back, in ms.
ECHO = """
import socket, sys, threading, time
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("0.0.0.0", 4242))
if len(sys.argv) == 1:
    while True:
        s.sendto(*s.recvfrom(99))
back = []
def read():
    while True:
        sent = float(s.recvfrom(99)[0])
        back.append((time.monotonic() - sent) * 1000)
threading.Thread(target=read, daemon=True).start()
begin = time.monotonic()
for n in range(4000):
    time.sleep(max(0, begin + n / 500 - time.monotonic()))
    s.sendto(repr(time.monotonic()).encode(), (sys.argv[1], 4242))
time.sleep(1)
print(sorted(back))
"""


def delay():
    """The set delay and loss, and what two homes measure."""
    for n, (delay_ms, loss) in enumerate(((0, 0), (20, 0), (60, 1), (120, 1), (60, 5))):
        homes = [Home(10 + 2 * n + i, "open") for i in range(2)]
        internet = Internet(homes, delay_ms, loss, seed=n)
        homes[1].start(["python3", "-I", "-c", ECHO])
        time.sleep(0.5)
        asking = homes[0].start(
            ["python3", "-I", "-c", ECHO, homes[1].address], stdout=subprocess.PIPE, text=True
        )
        back = ast.literal_eval(asking.communicate()[0])
        out = {
            "set, there and back, ms": 2 * delay_ms,
            "measured, median ms": round(back[len(back) // 2], 2),
            "measured, p95 ms": round(back[int(len(back) * 0.95)], 2),
            "lost, % of 4000 there and back": round(100 - len(back) / 40, 2),
            "load": os.getloadavg()[0],
        }
        print(json.dumps(out | {"internet": internet.end()}), flush=True)


if __name__ == "__main__":
    closed_network(delay if sys.argv[1:] == ["delay"] else pairs)
