# Homes that answer each other's requests

A prototype to test an idea, not a service. Each home runs `home.py` in front of its own model
server (llama.cpp, MLX, vLLM: anything with the OpenAI chat interface). Users talk to their own
home as they would to the model server. If it is full, the request goes to another home. There is
no center.

**The home that answers can read the request and the answer, and could change the answer.**
Encryption between homes would not help against this. The model server may also keep prompts in
its own logs.

## Start

    export HOMES_SECRET_FILE=~/homes-secret      # the same in all homes, asked between homes
    export HOMES_USER_KEY_FILE=~/homes-user-key  # the API key of this home's own users
    uv run --extra web python prototype/homes/home.py prototype/homes/example.json

Both need at least 16 characters, must differ, and their files must be readable by you only
(`chmod 600`). The configuration must not be changeable by others (`chmod 644`), because it says
where the secret is sent. `HOMES_SECRET` and `HOMES_USER_KEY` work too; the command line does not. If the
model server needs a key, put it in `HOMES_SERVER_KEY`. All settings are in the class `Config`.

## What it does

- A home answers at most `most_at_once` requests. When it is full it asks 3 random homes and takes
  the one with the fewest requests; if none has room it asks 3 again after 2 s, then says 503.
- A request that came from another home is never passed on again.
- If the answering home disappears, the request starts again at another home. If text was already
  shown, the user sees a line that says so, and then a complete new answer. With tools or a fixed
  format the answer ends with an error instead, because the line would break the format.
- Every request leaves one line in `records`: times, homes asked, who answered, outcome. No text.
- It works on this computer only: any address other than 127.0.0.1 stops it, because there is no
  encryption yet.
- If the model server of the own home fails, or says nothing for `first_token_s` or
  `next_token_s`, the request goes to another home too.
- Limits: size and arrival time of a request, length and time of an answer, open requests.

## Measure

    python prototype/homes/measure.py delay FOLDER
    python prototype/homes/measure.py run experiments/homes_program/run-A.json FOLDER

These use `standin.py`, a model server without a model that takes the times of
`experiments/home_times.json`, and `relay.py`, which delays every connection between two homes.
Tests: `uv run pytest tests/integration/test_homes_program.py`.

With a real model on the processor, three homes and at most 4 threads each:

    python prototype/homes/real.py LLAMA_SERVER MODEL.gguf FOLDER

Tried on 2026-12-24 with llama.cpp v1.2.0 (build b13368, llama-b13368-bin-ubuntu-x64.tar.gz) and
Qwen2.5-0.5B-Instruct (qwen2.5-0.5b-instruct-q4_k_m.gguf from Qwen's page on Hugging Face).

## Before real homes

- Encryption between homes (TLS with certificates that belong to a home).
- A secret for each home instead of one for the group, which can be withdrawn. Today homes cannot
  be told apart, and one that leaves keeps the secret until all others change it.
- Limits for each home and each user. Today one of them can take all places.
- Checks whether a home runs the model it claims and answers honestly.
- Finding homes (the list is a file), reaching a home behind a router, accounts, payment.
- Other programs of the same user on this computer can read the secrets.
- Limits on open connections and wrong secrets: another program on this computer can use up the
  connections.
- Records are no longer written once their file has reached `most_record_bytes`.

## Also open

- A home with the same model could continue the text that is already shown instead of starting
  again, if its model server can.
- A home that freezes, or loses power without closing its connections, is noticed only after 6 s
  of silence. The first who ask it wait 1 s; then it is left out for 30 s (`leave_out_s`). Each
  home learns this by itself.
