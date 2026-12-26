# Homes behind home routers

Can homes that sit behind ordinary home routers answer each other's requests? This folder has a
simulated network with home routers, and runs the homes program (`../homes/home.py`) in
it. The homes are connected by existing software: Yggstack 1.0.7, and Nebula 1.12.0 to compare.

    python links.py L                        # gets both programs, checks their sha256
    python network.py                        # which pairs of routers can connect directly
    python network.py delay                  # is the simulated delay right
    python trial.py pairs --links L          # and members, start, queue, homes, cut, crowd
    python volume.py 24 1000 --links L       # bytes through the helper
    python setup_trial.py F install          # follows ../homes/SETUP.zh.md; then: F run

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
- A forwarded port opens connections one after another, one round trip each. Its SOCKS port opens
  them side by side.
- Sometimes two homes did not find each other when only one of them asked. The scripts let both
  ask at the start. The cause is not known.

## Forwarded ports or the SOCKS port

Use Yggstack's SOCKS port (`socks_port` of home.py) and `ask_s` 2 s, the default. When a home with
24 answers goes off, 24 users look for a new home at the same moment. Time until the last of them
has new text, everything over a helper, three runs each:

| between homes | forwarded ports, `ask_s` 3 s | SOCKS port, `ask_s` 2 s |
|---|---|---|
| 60 ms | 14.2 s, 14.4 s, 29.0 s | 7.3 s, 7.0 s, 8.4 s |
| 120 ms | 10 of 24, 10 of 24, 10 of 24 within 40 s | 8.1 s, 8.0 s, 8.7 s |
| 60 ms, 1 % loss | not measured | 7.4 s, 8.1 s, 7.9 s |

With forwarded ports each question and each request waits in the queue of its port. The scripts
use the SOCKS port; `--port` uses forwarded ports as before.

## For later, not built

- Where between 1 % and 5 % loss a full home stops working; more than two homes at 5 %.
- Why two homes sometimes do not find each other when only one asks.
- Real home routers.

The results in `home_routers/` were made with the programs of commit 648b16c, with forwarded ports.
`volume.py` works only with that commit; it was not changed for the SOCKS port and for the limit for
each home (`most_for_one`).

Results: `experiments/homes_program/home_routers/`, and for the SOCKS port
`experiments/homes_program/before_real_homes/`.
