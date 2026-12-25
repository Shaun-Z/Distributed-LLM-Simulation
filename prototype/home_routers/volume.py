"""Bytes that pass through the helper for answers of known length.

    volume.py ANSWERS PIECES --links FOLDER      # ANSWERS at the same time, one piece every 24 ms

Also the speed of each answer, for other delays, losses and speeds of writing (see --help).

The homes program runs unchanged; in the answering home it is set to take ANSWERS at once.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import network
import trial
from trial import first


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("answers", type=int)
    parser.add_argument("pieces", type=int)
    parser.add_argument("--links", type=Path, required=True)
    parser.add_argument("--delay", type=float, default=60, help="one way between homes, ms")
    parser.add_argument("--loss", type=float, default=0, help="percent")
    parser.add_argument("--step", type=float, default=24, help="between two pieces, ms")
    parser.add_argument("--apart", type=float, default=0.7, help="between two requests, s")
    parser.add_argument("--ask-s", type=float, default=3, help="as in trial.py")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.links = args.links.resolve()
    vars(args).update(way="helper", command="volume", default_wait=False)
    # Set in the file that is copied for the second home only.
    source = (first.HERE / "second.py").read_text()
    assert source.count('"most_at_once": 1,') == 1
    changed = source.replace('"most_at_once": 1,', f'"most_at_once": {args.answers},')
    if ask_s := args.ask_s:
        changed = changed.replace('"most_at_once":', f'"ask_s": {ask_s}, "most_at_once":')
        usual = trial.second.settings
        trial.second.settings = lambda *a, **more: usual(*a, **more) | {"ask_s": ask_s}
        args.ask_s = None  # trial.py need not set it again

    def prepare(folder, prepared=first.prepare):
        prepared(folder)
        (folder / "homes-two" / "second.py").write_text(changed)
        steady = folder / "homes-two" / "steady.py"
        text = steady.read_text()
        assert text.count("STEP_S = 0.020, 0.024") == 1
        steady.write_text(text.replace("0.020, 0.024", f"0.020, {args.step / 1000}"))

    first.prepare = prepare

    def inside():
        os.umask(0o077)
        with tempfile.TemporaryDirectory(prefix="home-routers-") as folder:
            two = trial.TwoHomes(args, folder, args.delay, args.loss)

            def counts():
                names = "rx_bytes rx_packets tx_bytes tx_packets".split()
                path = "/sys/class/net/wan/statistics/"
                told = network.run(
                    f"ip netns exec r{trial.HELPER} cat " + " ".join(path + n for n in names)
                )
                return dict(zip(names, map(int, told.split()), strict=True))

            outside = open("/proc/thread-self/ns/net")  # noqa: SIM115

            def from_outside(work):
                def there():
                    os.setns(outside.fileno(), os.CLONE_NEWNET)
                    return work()

                return asyncio.get_running_loop().run_in_executor(None, there)

            async def asked(user, n):
                await asyncio.sleep(n * args.apart)  # Yggstack opens connections one after another
                return await first.ask(user, "Say something long.", args.pieces)

            async def play(test):
                await first.connected(test, 30)
                async with (
                    test.asker() as asker,
                    test.user("first") as user,
                    test.busy(asker, "first"),
                ):
                    a = await from_outside(counts)
                    start = time.monotonic()
                    asks = [asked(user, n) for n in range(args.answers)]
                    results = await asyncio.gather(*asks)
                    took = time.monotonic() - start
                    b = await from_outside(counts)
                    await asyncio.sleep(took)
                    c = await from_outside(counts)
                ends = [
                    (
                        r["status"],
                        len(r["pieces"]),
                        [
                            (x["home"], x["end"])
                            for x in (test.record(r["number"]) or {}).get("answers", [])
                        ],
                    )
                    for r in results
                ]
                good = (200, args.pieces, [("second", "done")])
                odd = [e for e in ends if e != good]
                each = []
                for result in (x for x in results if len(x["pieces"]) > 1):
                    at = [piece[0] for piece in result["pieces"]]
                    gaps = [y - x for x, y in zip(at, at[1:], strict=False)]
                    each.append(
                        {
                            "until the first piece, s": round(at[0] - result["sent"], 2),
                            "first to last piece, s": round(at[-1] - at[0], 2),
                            "pauses over 0.5 s": sum(g > 0.5 for g in gaps),
                            "pauses over 2 s": sum(g > 2 for g in gaps),
                            "longest, s": round(max(gaps), 2),
                        }
                    )
                return took, a, b, c, odd, each

            two.join_first()
            test = first.Test(two.test)
            with test.home:
                took, a, b, c, odd, each = asyncio.run(play(test))
            os.setns(outside.fileno(), os.CLONE_NEWNET)
            during = {k: b[k] - a[k] for k in a}
            idle = {k: c[k] - b[k] for k in a}
            total = args.answers * args.pieces
            out = {
                "answers at once": args.answers,
                "pieces each": args.pieces,
                "between two pieces, ms": args.step,
                "ask_s": ask_s or "usual",
                "without delays, first to last piece, s": (args.pieces - 1) * args.step / 1000,
                "each answer": each,
                "not in one go from the second home": odd,
                "took, s": round(took, 1),
                "helper, during the answers": during,
                "helper, as long without answers": idle,
                "into the helper per piece, bytes": round(
                    (during["rx_bytes"] - idle["rx_bytes"]) / total, 1
                ),
                "out of the helper per piece, bytes": round(
                    (during["tx_bytes"] - idle["tx_bytes"]) / total, 1
                ),
                "packets into the helper per piece": round(
                    (during["rx_packets"] - idle["rx_packets"]) / total, 2
                ),
                "load before": float(os.environ["LOAD"]),
                "internet": two.internet.end(),
            }
        print(json.dumps(out), flush=True)

    network.closed_network(inside)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
