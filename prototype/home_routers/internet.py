"""The "internet" between the simulated home routers: passes packets on, late and with losses.

Started by network.py, which hands over one open tun device for each home. A tun device is a
network card whose cable ends in a program. Packets for 198.51.K.x and 203.0.K.x go to home K,
others are dropped. Each packet is kept for the same time, so their order stays the same.

Arguments: a JSON object {"delay_ms", "loss_percent", "seed", "look_for",
"homes": {K: file descriptor}}.
When its input is closed, it prints how late the packets were beyond the set delay, and ends.
"""

from __future__ import annotations

import collections
import json
import os
import random
import select
import sys
import time


def main():
    given = json.loads(sys.argv[1])
    delay, loss = given["delay_ms"] / 1000, given["loss_percent"] / 100
    chance = random.Random(given["seed"])
    cards = {int(k): fd for k, fd in given["homes"].items()}
    waiting = collections.deque()  # (due, card, packet); the delay is the same, so it is sorted
    late, lost, unknown, refused, found = [], 0, 0, 0, 0
    look_for = given["look_for"].encode()
    clock = time.monotonic
    while True:
        limit = max(0.0, waiting[0][0] - clock()) if waiting else None
        ready, _, _ = select.select([0, *cards.values()], [], [], limit)
        now = clock()
        for card in ready:
            if card == 0:
                if not os.read(0, 100):
                    late.sort()
                    share = lambda q: round(late[int(q * (len(late) - 1))] * 1000, 3)  # noqa: E731
                    out = {"set delay, ms": given["delay_ms"], "set loss, %": given["loss_percent"]}
                    out |= {"passed on": len(late), "lost on purpose": lost}
                    out |= {"to nowhere": unknown, "router off": refused}
                    if look_for:
                        out["packets with the text looked for"] = found
                    if late:
                        out["later than set, ms"] = {
                            "median": share(0.5),
                            "p95": share(0.95),
                            "p99": share(0.99),
                            "most": share(1),
                        }
                    print(json.dumps(out), flush=True)
                    return
                continue
            packet = os.read(card, 2000)
            if packet[0] >> 4 != 4:
                continue  # IPv6 housekeeping of the kernel
            found += bool(look_for) and look_for in packet
            to = cards.get(packet[18])
            if to is None or packet[16:18] not in (b"\xc6\x33", b"\xcb\x00"):
                unknown += 1
            elif chance.random() < loss:
                lost += 1
            else:
                waiting.append((now + delay, to, packet))
        while waiting and waiting[0][0] <= clock():
            due, to, packet = waiting.popleft()
            try:
                os.write(to, packet)
                late.append(clock() - due)
            except OSError:
                refused += 1


if __name__ == "__main__":
    main()
