"""Message-by-message replay of the sums of a tensor split, independent of the simulator's code;
predictions.md, 19.3 and 19.5. It explains the first tokens that home_links.py missed.

    uv run python docs/theory/exchange_replay.py
"""

from __future__ import annotations

import heapq
import itertools
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import home_links as H  # noqa: E402


def replay(p, how, air, delay, one, work, sums, rounds, *, share=False, spread=0.0, seed=1):
    """Seconds until ``p`` computers have done ``sums`` times: compute ``work``, then add up in
    ``rounds``. A message waits its delay, then needs ``one`` seconds of a free link. First come
    first served on the air or on the sender's and the receiver's port; ``share``: messages in
    the air at the same time divide it equally. ``spread``: random part of the delay."""
    rng, count, events = random.Random(seed), itertools.count(), []
    lines, left, got, came = defaultdict(list), {}, defaultdict(int), {}
    at, end, now = [None] * p, 0.0, 0.0  # at: round in which a computer waits for messages
    needed = 1 if how == "ring" else p - 1

    def later(t, *what):
        heapq.heappush(events, (t, next(count), *what))

    def resources(m):
        return ("air",) if air else (f"out {m[0]}", f"in {m[1]}")

    def sending():
        if share:
            return dict.fromkeys(left, len(left))
        return {m: 1 for m in left if all(lines[x][0] == m for x in resources(m))}

    def finish(i):
        if at[i] is not None and got[i, at[i]] == needed:
            step, at[i] = at[i] + 1, None
            later(now + (0 if step % rounds else work), "begin", i, step)

    for i in range(p):
        later(work, "begin", i, 0)
    while events or left:
        active = sending()
        done = min((now + left[m] * n for m, n in active.items()), default=float("inf"))
        t = min(done, events[0][0] if events else float("inf"))
        for m, n in active.items():
            left[m] -= (t - now) / n
        now = t
        for m in [m for m in active if left[m] <= 1e-12]:
            del left[m]
            for x in resources(m):
                lines[x].remove(m)
            got[m[1], m[2]] += 1
            finish(m[1])
        while events and events[0][0] <= now + 1e-13:
            _, _, kind, *a = heapq.heappop(events)
            if kind == "send":
                m = tuple(a)
                left[m] = one
                came[m] = round(now, 12)  # equal times: by round, sender, receiver
                for x in resources(m):
                    lines[x].append(m)
                    lines[x].sort(key=lambda k: (came[k], k[2], *k))
            elif a[1] == sums * rounds:
                end = max(end, now)
            else:
                i, step = a
                at[i] = step
                to = [(i + 1) % p] if how == "ring" else [j for j in range(p) if j != i]
                for j in to:
                    wait = delay * (rng.lognormvariate(0, spread) if spread else 1)
                    later(now + wait, "send", i, j, step)
                finish(i)
    return end


def first_token(name, p, title, *, slow=1.0, **how):
    """(replay, formula, formula with overlap) for a prompt of PROMPT tokens."""
    m, dev, link = H.QWEN, H.M.device(name), H.LINKS[title]
    key = dict(seq=H.PROMPT, context=H.PROMPT, slow=slow)
    plain, work, *_ = H.tensor(m, dev, p, link, **key)
    ring, sums = link.exchange == "ring", 2 * m.layers
    one = H.PROMPT * m.hidden * H.M.ACT / p / link.rate
    got = replay(p, link.exchange, link.medium == "air", link.delay, one, work / sums, sums,
                 2 * (p - 1) if ring else 2, **how)  # fmt: skip
    return got, plain, H.tensor(m, dev, p, link, overlap=True, **key)[0]


def main():
    mac, strix = (H.U.PRO, 4), (H.U.STRIX, 4)
    cases = (
        ("Ethernet 1 Gbit/s (check of the replay)", mac, "eth1", {}, 5.463),
        ("Wi-Fi 7", mac, "wifi7", {}, 12.614),
        ("Wi-Fi 7, slower devices", mac, "wifi7", {"slow": 1.7}, 12.616),
        ("Wi-Fi 7, air shared, equal delays", mac, "wifi7", {"share": True}, None),
        ("Wi-Fi 7, air shared, delays spread by 5%", mac, "wifi7",
         {"share": True, "spread": 0.05}, None),
        ("100 Gbit/s cards", strix, "card_rdma", {}, 0.396),
    )  # fmt: skip
    print("First token of one request, every layer divided over four computers, s")
    for label, group, title, key, run in cases:
        got, plain, better = first_token(*group, title, **key)
        print(f"  {label}: replay {got:.3f}, locked formula {plain:.3f}, corrected {better:.3f}"
              + (f", simulator {run}" if run else ""))  # fmt: skip
        assert run is None or abs(got / run - 1) < 0.01, label


if __name__ == "__main__":
    main()
