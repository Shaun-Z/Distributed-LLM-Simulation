"""python3 -I sample.py b3.csv moon.jsonl out.json"""

import collections
import csv
import hashlib
import json
import sys

S = collections.defaultdict(list)
for r in csv.DictReader(open(sys.argv[1], newline="")):
    if r["Log Type"] == "Conversation log":
        S[r["Session ID"]].append(
            (
                float(r["Timestamp"]),
                float(r["Elapsed time"] or 0),
                int(r["Request tokens"]),
                int(r["Response tokens"]),
            )
        )
chat, split, later = [], 0, 0
for v in S.values():
    v.sort()
    cur = []
    end = 0
    for t, e, p, a in v:
        u = p - sum(x[1] + x[2] for x in cur[-4:])
        later += bool(cur)
        if u < 1 and cur:
            split += 1  # the user or the service removed earlier text: the rest is left out
            break
        cur.append([None if not cur else round(max(0, t - end)), max(1, u), a])
        end = t + e
    chat.append(cur)
R = [json.loads(x) for x in open(sys.argv[2])]
last, conv, where, long = {}, {}, {}, []
for i, r in enumerate(R):
    j, k = None, 0
    for x in r["hash_ids"][1:]:
        if x not in last:
            break
        j, k = last[x], k + 1
    new = None if j is None else r["input_length"] - R[j]["input_length"] - R[j]["output_length"]
    if j is not None and k + 1 >= R[j]["input_length"] // 512 and new > -512 and where[j][-1] == j:
        where[i] = where[j]
        where[i].append(i)
        conv[id(where[i])].append(
            [
                round(max(1, (r["timestamp"] - R[j]["timestamp"]) / 1000 - 10)),
                max(1, new),
                r["output_length"],
            ]
        )
    else:
        where[i] = [i]
        conv[id(where[i])] = [[None, r["input_length"], r["output_length"]]]
        long.append(where[i])
    for x in r["hash_ids"]:
        last[x] = i
long = [conv[id(w)] for w in long]


def work(c):
    n = tot = 0
    for _, u, a in c:
        n += u
        tot += n
        n += a
    return (len(c), tot)


def stats(cs):
    n = sum(map(len, cs))
    w = sum(work(c)[1] for c in cs)
    u = sum(x[1] for c in cs for x in c)
    return {
        "conversations": len(cs),
        "turns_mean": round(n / len(cs), 3),
        "prompt_mean": round(w / n),
        "new_text_mean": round(u / n),
        "answer_mean": round(sum(x[2] for c in cs for x in c) / n, 1),
        "single_turn_share_of_requests": round(sum(len(c) == 1 for c in cs) / n, 3),
    }


out = {
    "what": "Conversations of two public records, one row for each turn: [seconds between the end of the last answer and the question (null: first turn), new tokens of the question, tokens of the answer]. Every 20th (chat) and every 3rd (long) conversation in the order of (turns, tokens read if nothing is kept).",
    "chat_source": "BurstGPT_without_fails_3.csv, release v2.0, CC BY 4.0, https://github.com/HPMLL/BurstGPT",
    "chat_sha256": hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest(),
    "long_source": "Mooncake FAST25 conversation_trace.jsonl, Apache 2.0, https://github.com/kvcache-ai/Mooncake",
    "long_sha256": hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest(),
}
for name, cs, step in (("chat", chat, 20), ("long", long, 3)):
    cs.sort(key=work)
    some = cs[step // 2 :: step]
    out[name + "_all"], out[name + "_sample"], out[name] = stats(cs), stats(some), some
    print(name, stats(cs), stats(some))
print("splits", split, later)
json.dump(out, open(sys.argv[3], "w"), separators=(",", ":"))
