# Homes behind home routers

Can homes that sit behind ordinary home routers answer each other's requests? This folder has a
simulated network with home routers, and runs the homes program (`../homes/home.py`, unchanged) in
it. The homes are connected by existing software: Yggstack 1.0.7, and Nebula 1.12.0 to compare.

    python links.py L                        # gets both programs, checks their sha256
    python network.py                        # which pairs of routers can connect directly
    python network.py delay                  # is the simulated delay right
    python trial.py pairs --links L          # and members, start, queue, homes, cut, crowd
    python volume.py 24 1000 --links L       # bytes through the helper

Run with the Python of the repository, on Linux with `unshare`, `ip` and `nft`. No root is needed.
Everything is in a closed network without a way out, and ends with the program. The scripts use
only kernel modules that are already loaded and stop otherwise. They wait while the load is above
50 and use 4 processor threads.

## What is simulated

- Kinds of routers: see `network.py`. They are Linux rules, not real home routers.
- "open" is a home with a public address. It also stands for a port opened in a router.
- The internet is one small program (`internet.py`): the same delay for every pair of homes, and
  independent losses. No limit on speed, no varying delay.
- Each result says how late packets were beyond the set delay; `"counts": false` means too late.

## Good to know about Yggstack 1.0.7

- `GroupPassword` in its settings is ignored, without a message. Only `AllowedPublicKeys` of the
  helpers keeps strangers out, and every helper needs it.
- A forwarded port opens connections one after another, one round trip each.
- Sometimes two homes did not find each other when only one of them asked. The scripts let both
  ask at the start. The cause is not known.

## Which value for `ask_s`

Use `"ask_s": 3` in the settings of every home in a group that uses a helper. It is the longest
wait for the question whether a home has room; the default of home.py stays 1 s. Over a helper a
new connection takes one round trip in Yggstack's queue and the question another one: 0.48 s at
60 ms between homes, 0.96 s at 120 ms. When a home with 24 answers went off at 60 ms, 0 to 6 of 24
users had new text within 40 s with 1 s, and all 24 within 14 to 29 s with 3 s (three runs each).
At 120 ms 3 s are not enough either: 10 of 24. The price: a frozen home costs 3 s instead of 1 s.

## For later, not built

- One question for all: requests that ask the same home at the same moment share one question
  (a few lines in home.py). The requests themselves would still open one connection each.
- Yggstack's SOCKS way in opens connections side by side. It needs about ten lines in home.py
  (a proxy setting, and the group's addresses allowed) and the package `socksio`.
- Where between 1 % and 5 % loss a full home stops working; more than two homes at 5 %.
- Why two homes sometimes do not find each other when only one asks.
- Real home routers.

Results: `experiments/homes_program/home_routers/`.
