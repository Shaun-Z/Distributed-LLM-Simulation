"""How much busier single days are, and how bunched requests are, in the BurstGPT trace.

    uv run python -I experiments/request_bursts.py        # writes experiments/request_bursts.json

The same files and requests as experiments/request_traces.py (conversation requests of the three
files without failed requests), read as a stream and not kept. Standard library only. These
figures are compared with the levels of experiments/homes_all.py; they do not set them.

Days: the service grew and shrank over the months, so each day is divided by the mean of the
days of its file within two weeks of it. Bunching: within each clock hour of one day that is one
of the six busiest hours of the day and has 30 requests or more.
"""

from __future__ import annotations

import csv
import io
import json
import statistics
import urllib.request
from collections import defaultdict
from pathlib import Path

TARGET = Path(__file__).resolve().parent / "request_bursts.json"
RELEASE = "https://github.com/HPMLL/BurstGPT/releases/download/v2.0/"
FILES = tuple(f"BurstGPT_without_fails_{i}.csv" for i in (1, 2, 3))
BUSY_HOURS, FEWEST, NEAR_DAYS = (10, 11, 14, 15, 16, 17), 30, 14


def times(name):
    """Seconds of each conversation request of one file."""
    request = urllib.request.Request(RELEASE + name, headers={"User-Agent": "research-client"})
    raw = urllib.request.urlopen(request, timeout=120)  # noqa: S310
    for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", newline="")):
        if row["Log Type"] == "Conversation log" and int(row["Request tokens"]) > 0:
            if int(row["Response tokens"]) > 0:
                yield float(row["Timestamp"])


def quantiles(values):
    ordered = sorted(values)
    at = lambda q: round(ordered[min(len(ordered) - 1, len(ordered) * q // 100)], 3)  # noqa: E731
    return {"n": len(ordered), "p10": at(10), "p50": at(50), "p90": at(90), "p99": at(99)}


def main():
    day_factor, busiest_factor = [], []
    gap_cv, spread, most_five = [], [], []
    for name in FILES:
        hours = defaultdict(list)  # (day, hour) -> times
        for at in times(name):
            hours[int(at // 86400), int(at % 86400 // 3600)].append(at)
        days = sorted({day for day, _ in hours})
        total = {d: sum(len(hours.get((d, h), ())) for h in range(24)) for d in days}
        peak = {d: max(len(hours.get((d, h), ())) for h in range(24)) for d in days}
        for d in days:
            near = [x for x in days if abs(x - d) <= NEAR_DAYS]
            day_factor.append(total[d] / statistics.fmean(total[x] for x in near))
            busiest_factor.append(peak[d] / statistics.fmean(peak[x] for x in near))
        for (_, hour), found in hours.items():
            if hour not in BUSY_HOURS or len(found) < FEWEST:
                continue
            found.sort()
            gaps = [b - a for a, b in zip(found, found[1:], strict=False)]
            gap_cv.append(statistics.pstdev(gaps) / statistics.fmean(gaps))
            fives = [0] * 12
            for at in found:
                fives[int(at % 3600 // 300)] += 1
            mean = len(found) / 12
            spread.append(statistics.pvariance(fives) / mean)
            most_five.append(max(fives) / mean)
    TARGET.write_text(
        json.dumps(
            {
                "command": "uv run python -I experiments/request_bursts.py",
                "source": "https://github.com/HPMLL/BurstGPT/releases/tag/v2.0",
                "license": "CC BY 4.0",
                "day_requests_over_nearby_days": quantiles(day_factor),
                "busiest_hour_of_a_day_over_nearby_days": quantiles(busiest_factor),
                "busy_hours": BUSY_HOURS,
                "gap_between_requests_cv": quantiles(gap_cv),
                "five_minute_counts_variance_over_mean": quantiles(spread),
                "largest_five_minutes_over_the_hours_mean": quantiles(most_five),
            },
            indent=1,
        )
        + "\n"
    )
    print(TARGET.read_text())


if __name__ == "__main__":
    main()
