# Homes that answer each other's requests

A prototype to test an idea, not a service. Each home runs `home.py` in front of its own model
server (llama.cpp, MLX, vLLM: anything with the OpenAI chat interface). Users talk to their own
home as they would to the model server. If it is full, the request goes to another home. There is
no center.

**The home that answers can read the request and the answer, and could change the answer.**
Encryption between homes would not help against this. The model server may also keep prompts in
its own logs.

## Start

    export HOMES_USER_KEY_FILE=~/homes-user-key  # the API key of this home's own users
    uv run --extra web python prototype/homes/home.py prototype/homes/example.json

Secrets are read from files only, and each file must be readable by you only (`chmod 600`). They
need at least 16 characters and must all differ. The configuration must not be changeable by
others (`chmod 644`), because it says where the secrets are sent. If the model server needs a key,
put it in a file and its path in `HOMES_SERVER_KEY_FILE`. All settings are in the class `Config`.

## For people who do not program

[SETUP.zh.md](SETUP.zh.md) is a page in Chinese for two or three homes, with `homes.sh` and
`homes.py`, which make the keys and settings below. This makes the file to send to them:

    tar -czf homes.tar.gz -C prototype/homes homes.sh homes.py home.py SETUP.zh.md \
        -C ../two_computers second.py requirements.txt

`../home_routers/setup_trial.py` follows the page with three homes in a simulated network.

## A secret for each pair of homes

Every two homes share a secret that no third one knows. It tells the home that is asked who is
asking; a name that a home gives itself has no effect. Each home lists the others in `homes`, with
a `secret_file` for each (a relative path starts at the configuration). A home listed without
`url` may ask here but is never asked.

To add a home N:

1. N and each other home make a secret for the two of them (`openssl rand -hex 32`) and hand it
   over in a way they trust, for example in person. Both save it with mode 600.
2. N gives its Yggstack address and key to the others, and gets their addresses and those of the
   homes that pass data on. Each home adds N to `homes`; N lists them.
3. The homes that pass data on for the group add N's key to Yggstack's `AllowedPublicKeys` and
   start Yggstack again.
4. All start `home.py` again. Answers that are being given there start again at another home.

To remove a home:

1. Each other home deletes its entry in `homes` and the secret file, and starts `home.py` again.
   Until then the removed home can still ask that one home. No other secret changes.
2. The homes that pass data on delete its key from `AllowedPublicKeys` and start Yggstack again.
3. With forwarded ports instead of `socks_port`: delete the port of the removed home before
   giving it to another one, or the new secret goes to the removed home.

A secret is sent with every question. If the address of B in the settings of A is wrong and leads
to M, then M has the secret of A and B, and can pretend to be one to the other until they make a
new one. An address of Yggstack is made from the key of the home, so only a mistake in the own
settings can cause this. The administrator of a computer can read the secrets of that home.

## Between houses

With `"socks_port": 1080` the program reaches the others through Yggstack, started with
`-socks 127.0.0.1:1080`, and the urls are Yggstack addresses: `"http://[200:...]:18700"`. Yggstack
encrypts from home to home; homes that only pass data on cannot read it. For the way in, each home
starts it with `-remote-tcp 18700:127.0.0.1:8801`. See `../home_routers`.

Yggstack's SOCKS port has no password. Every program on this computer, also of its other users,
can use it to reach any address in the Yggstack network as if it were this home. There it finds
the port 18700 of the other homes, which refuses it without a secret, and whatever else they offer
in that network. So use a computer that only you use. While Yggstack is not running, another
program could listen on this port and would get the secrets that home.py sends.

## What it does

- A home answers at most `most_at_once` requests. When it is full it asks 3 random homes and takes
  the one with the fewest requests; if none has room it asks 3 again after 2 s, then says 503.
- Of these places, one other home may have at most `most_for_one` at once: by default all but
  one, and at least one. For the home that asks, it looks like a full home. The cost: if only one
  home of a group asks, one place in every other home stays empty. With a single place, one home
  can still take it.
- A request that came from another home is never passed on again.
- If the answering home disappears, the request starts again at another home. If text was already
  shown, the user sees a line that says so, and then a complete new answer. With tools or a fixed
  format the answer ends with an error instead, because the line would break the format.
- Every request leaves one line in `records`: times, homes asked, who answered, outcome. No text.
- It has no encryption of its own. So it listens on 127.0.0.1 only, and other homes must be there
  too or, with `socks_port`, in the encrypted network of Yggstack.
- If the model server of the own home fails, or says nothing for `first_token_s` or
  `next_token_s`, the request goes to another home too.
- Limits: size and arrival time of a request, length and time of an answer, open requests.

## Measure

    python prototype/homes/measure.py delay FOLDER
    python prototype/homes/measure.py run experiments/homes_program/run-A.json FOLDER

`run` lets the entry use all places of every home (`most_for_one`), as in the published runs,
because one program asks for all users there. Both use `standin.py`, a model server without a
model that takes the times of `experiments/home_times.json`, and `relay.py`, which delays every
connection between two homes.
Tests: `uv run pytest tests/integration/test_homes_program.py`.

With a real model on the processor, three homes and at most 4 threads each:

    python prototype/homes/real.py LLAMA_SERVER MODEL.gguf FOLDER

Tried on 2026-12-24 with llama.cpp v1.2.0 (build b13368, llama-b13368-bin-ubuntu-x64.tar.gz) and
Qwen2.5-0.5B-Instruct (qwen2.5-0.5b-instruct-q4_k_m.gguf from Qwen's page on Hugging Face).

## Before real homes

- Limits for each user. One user can take all places of the own home and, in other homes, all
  places that this home may have there.
- Checks whether a home runs the model it claims and answers honestly.
- Finding homes (the list is a file), accounts, payment.
- Other programs of the same user on this computer can read the secrets.
- Limits on open connections and wrong secrets: another program on this computer can use up the
  connections.
- Records are no longer written once their file has reached `most_record_bytes`.

## Also open

- A home with the same model could continue the text that is already shown instead of starting
  again, if its model server can.
- A home that freezes, or loses power without closing its connections, is noticed only after 6 s
  of silence. The first who ask it wait 2 s (`ask_s`; it was 1 s until 2026-12-25); then it is
  left out for 30 s (`leave_out_s`). Each home learns this by itself.
