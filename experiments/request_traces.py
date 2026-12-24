"""Request lengths and the daily pattern of use, from a public trace of a real GPT service.

    python3 -I experiments/request_traces.py        # writes experiments/request_traces.json

The trace is BurstGPT (Wang et al., KDD 2025, arXiv 2401.17644, CC BY 4.0): requests of a
regional GPT service with over 3,000 users, on Azure, with the time of day in local time.
Only the conversation requests of the three files without failed requests are used. The files
are read from their publisher as a stream and not kept; only counts and a random sample of
lengths are written. Standard library only.

A second daily pattern, flatter, is read for a check: the conversation requests of one week of
Microsoft's production services (Azure LLM inference trace 2024, CC BY 4.0), whose times are
in UTC, so that users of all time zones are in it. Only its requests by hour are kept.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import statistics
import urllib.request
from collections import Counter
from pathlib import Path

TARGET = Path(__file__).resolve().parent / "request_traces.json"
RELEASE = "https://github.com/HPMLL/BurstGPT/releases/download/v2.0/"
FILES = tuple(f"BurstGPT_without_fails_{i}.csv" for i in (1, 2, 3))
SAMPLE, SEED = 4000, 20261224
AZURE = (
    "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/"
    "AzureLLMInferenceTrace_conv_1week.csv"
)


class Hashed(io.RawIOBase):
    """A stream that hashes what passes through it."""

    def __init__(self, raw):
        self.raw, self.digest = raw, hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buffer):
        data = self.raw.read(len(buffer))
        buffer[: len(data)] = data
        self.digest.update(data)
        return len(data)


def opened(url):
    """(digest holder, text) of one file."""
    request = urllib.request.Request(url, headers={"User-Agent": "research-client"})
    hashed = Hashed(urllib.request.urlopen(request, timeout=120))  # noqa: S310
    return hashed, io.TextIOWrapper(io.BufferedReader(hashed), encoding="utf-8", newline="")


def rows(name):
    """(digest holder, dict rows) of one file."""
    hashed, text = opened(RELEASE + name)
    return hashed, csv.DictReader(text)


def azure():
    """Requests by hour (UTC) of the week of the second trace, over its whole days."""
    hashed, text = opened(AZURE)
    heading = next(text).strip()
    if not heading.startswith("TIMESTAMP,"):
        raise ValueError(f"unexpected columns: {heading}")
    hours, total = Counter(), 0
    for line in text:  # "2024-05-12 00:00:00.001163+00:00,1452,3"
        hours[line[:10], int(line[11:13])] += 1
        total += 1
    days = sorted({day for day, _ in hours})
    whole = [d for d in days if all(hours[d, h] for h in range(24))]
    per_hour = [sum(hours[d, h] for d in whole) for h in range(24)]
    return {
        "file": AZURE.rsplit("/", 1)[1],
        "source": "https://github.com/Azure/AzurePublicDataset",
        "license": "CC BY 4.0",
        "paper": "https://arxiv.org/abs/2408.00741",
        "sha256": hashed.digest.hexdigest(),
        "requests": total,
        "days": len(days),
        "whole_days": len(whole),
        "share_of_day_by_hour": [round(x / sum(per_hour), 5) for x in per_hour],
    }


def main():
    rng = random.Random(SEED)
    files, sample, seen = [], [], 0
    hours, days = Counter(), {}
    for name in FILES:
        hashed, found = rows(name)
        total = kept = 0
        # Each file counts its days from its own first day.
        for row in found:
            total += 1
            if row["Log Type"] != "Conversation log":
                continue
            asked, answered = int(row["Request tokens"]), int(row["Response tokens"])
            if asked <= 0 or answered <= 0:
                continue
            kept += 1
            at = float(row["Timestamp"])
            day, hour = int(at // 86400), int(at % 86400 // 3600)
            hours[name, day, hour] += 1
            days.setdefault(name, set()).add(day)
            seen += 1
            if len(sample) < SAMPLE:
                sample.append((asked, answered))
            elif (i := rng.randrange(seen)) < SAMPLE:
                sample[i] = (asked, answered)
        files.append(
            {
                "file": name,
                "sha256": hashed.digest.hexdigest(),
                "requests": total,
                "conversation_requests": kept,
                "days_with_conversations": len(days.get(name, ())),
            }
        )
    every_day = [(name, day) for name, found in days.items() for day in found]
    per_hour = []
    for hour in range(24):
        counts = [hours[name, day, hour] for name, day in every_day]
        per_hour.append(statistics.fmean(counts))
    total = sum(per_hour)

    def quantiles(values):
        ordered = sorted(values)
        return {
            "mean": round(statistics.fmean(ordered), 1),
            **{f"p{q}": ordered[min(len(ordered) - 1, len(ordered) * q // 100)]
               for q in (10, 50, 90, 95, 99)},
            "most": ordered[-1],
        }  # fmt: skip

    TARGET.write_text(
        json.dumps(
            {
                "command": "python3 -I experiments/request_traces.py",
                "source": "https://github.com/HPMLL/BurstGPT/releases/tag/v2.0",
                "paper": "https://arxiv.org/abs/2401.17644",
                "license": "CC BY 4.0",
                "files": files,
                "share_of_day_by_hour": [round(x / total, 5) for x in per_hour],
                "prompt_tokens": quantiles([a for a, _ in sample]),
                "answer_tokens": quantiles([b for _, b in sample]),
                "sample_seed": SEED,
                "sample_of_prompt_and_answer_tokens": sample,
                "flatter_day": azure(),
            }
        )
        + "\n"
    )
    print(TARGET, json.dumps(files, indent=1))


if __name__ == "__main__":
    main()
