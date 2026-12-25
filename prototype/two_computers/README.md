# The homes program on two real computers

Two Linux servers. `first.py` runs here, `second.py` on the second one. Both homes listen on
127.0.0.1 only; one SSH login from here carries both directions, encrypted. The second server
gets one folder and nothing outside it.

SECOND is a login that works with a key. The server needs `uv` in `~/.local/bin`, 16 GB of free
memory and 20 GB free in /tmp. All steps, with the clean-up:

    python prototype/two_computers/conduct.py SECOND OUT --llama LLAMA_SERVER MODEL.gguf

It takes about 12 minutes, writes the results to OUT, and

1. looks at the second server with `look.sh`, which changes nothing, and stops if it is busy;
2. makes one new folder there, `mktemp -d /tmp/homes-two-XXXXXXXXXX`, readable by us only;
3. starts the home there with `limited.sh`: everything runs on the 4 processor threads that are
   least busy, without a graphics card, with our folder as home directory, so that Python, cache
   and settings stay in it;
4. compares two computers with one (`first.py test`), ends the connection (`first.py cut`), freezes
   it as a power cut would, and asks a real model once (`first.py model`);
5. stops its own processes by number, deletes the folder, and lists what is left of ours there.
   If something still runs, it says so and leaves the folder.

`--model` downloads 0.5 GB into the folder and takes 0.7 GB of disk and of memory.

The saved results were made with the programs of commit 40764a1. Since then home.py has a secret
for each pair of homes. `first.py test` was repeated with it, with both homes on one computer.

## Good to know

- Not `ssh -N` for the connection: without a command the SSH server holds small packets back, and
  every request that is passed on takes about 40 ms longer. `cat` does nothing and ends with SSH.
- Only times and outcomes are kept, here. The clocks may differ: every time is a difference on one
  clock, and `steady.py` sends along how long it took itself.
- Other users of either server can reach the two ports but need a secret. While SSH is not
  connected, one of them could listen on 18702 here or 18701 there and catch the secret of the two homes. They are
  made for one test and open nothing else.
- `start.sh` alone needs Python 3.11.4 or newer, or `uv` on the PATH. It should also work on a Mac
  with an Apple processor; this has not been tried.
