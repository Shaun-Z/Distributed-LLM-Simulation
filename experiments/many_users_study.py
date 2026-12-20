"""study.json of R5 from the run records of run_many_users.py."""

from __future__ import annotations

from experiments import many_users as U
from experiments.run_study import summarize

STUDY = "r5-many-users"
SOURCES = U.SOURCES
MODEL = "Qwen3-235B-A22B"
ANSWER, PROMPT = 500, 1000  # tokens of the request that prices and prompts are counted for
# How many times as long as calculated published runs took to read a prompt.
PROMPT_FACTORS = {"4090": 3.8, "5090": 3.8, "strix": 6.9, "m5pro": 1.7}
PRICES = [p for p in SOURCES["api_prices"] if p["model"] == "qwen3-235b"][:2]
OVERHEAD = SOURCES["data_center_overhead"]
# The best measured data-center setting: the model in 8 bits on 2 x B200.
CENTER = ("qwen3-235b-fp8", "B200", 2)
CENTERS = (
    ("center_cards", "Data center, graphics cards only", 1.0),
    ("center_facility", "Data center, whole facility (estimated)", OVERHEAD["factor"]["central"]),
)
ENDS = {
    "": "",
    "_extra": ", only the extra over idle",
    "_low": ", low power figures",
    "_high": ", high power figures",
    "_always": ", load power all the time (upper limit)",
}

SPEEDS = {
    "user_tokens_per_s": (
        "Speed per user",
        "token/s",
        "higher",
        "Tokens per second that the slowest request receives after its first token.",
    ),
    "tokens_per_s": (
        "Total speed",
        "token/s",
        "higher",
        "Answer tokens per second of all requests together while every request is producing "
        "tokens: each batch at its own pace, added up. Reading prompts is not part of these "
        "runs.",
    ),
    "run_tokens_per_s": (
        "Total speed of a whole run, prompts included",
        "token/s",
        "higher",
        "All answer tokens divided by the time from the arrival of all requests, prompts and "
        "all, to the last token.",
    ),
    "ttft_s": (
        "Longest wait for a first token",
        "s",
        "lower",
        "All requests arrive at once; the wait of the one that is answered last.",
    ),
}
MONEY = {
    "usd_per_million_tokens_with_prompts": (
        "Electricity cost per million answer tokens, prompts included (combined)",
        "USD",
        "lower",
        "Calculated from two parts: the electricity of generating, from the run, plus that of "
        f"reading {PROMPT // ANSWER} prompt tokens per answer token, from the arithmetic of one "
        "prompt pass. It leaves out the wait while prompts are sent, when all computers draw "
        "their idle power; for RTX desktops away from one room that wait is long, so the figure "
        "is not given there. Electricity only: no hardware, no network, no work of anybody.",
    ),
    "usd_per_million_tokens": (
        "Electricity cost per million answer tokens, generation only",
        "USD",
        "lower",
        "From the run: each computer draws its idle power and, for the share of the time it "
        "computes, up to its power under load. Prompts are not counted.",
    ),
    "usd_per_million_tokens_whole_run": (
        "Electricity cost per million answer tokens, whole run with prompts",
        "USD",
        "lower",
        "From a run in which every request reads its prompt and gets its answer: electricity "
        "of all computers from arrival to the last token, divided by the answer tokens.",
    ),
}
ENERGY = {
    "kwh_per_million_tokens": (
        "Electricity per million answer tokens, generation only",
        "kWh",
        "lower",
        "Power of the computers from published readings and assumptions, not measured by us.",
    ),
    "kwh_per_million_tokens_whole_run": (
        "Electricity per million answer tokens, whole run with prompts",
        "kWh",
        "lower",
        "The energy of the run behind the cost of the whole run.",
    ),
}


def metric(key, label, unit, better, definition):
    return {"key": key, "label": label, "unit": unit, "better": better, "definition": definition}


def metrics():
    price = U.PRICES_USD_PER_KWH
    entries = dict(SPEEDS)
    for key, (label, unit, better, definition) in MONEY.items():
        for end, more in ENDS.items():
            text = f"{definition} At {price['residential']} USD per kWh."
            entries[key + end] = (label + more, unit, better, text)
    for key, (label, unit, better, definition) in ENERGY.items():
        for end in ("", "_extra"):
            entries[key + end] = (label + ENDS[end], unit, better, definition)
    entries["usd_per_million_tokens_industrial"] = (
        "Electricity cost per million answer tokens, generation only, industrial price",
        "USD",
        "lower",
        f"At {price['industrial']} USD per kWh, an assumed industrial price.",
    )
    out = [metric(key, *entry) for key, entry in entries.items()]
    out += [
        metric(
            key + "_slow",
            label + ", slower devices",
            unit,
            better,
            f"The same run with devices as slow as published runs: every step {U.SLOW_FACTOR} "
            "times as long, and in runs with prompts the prompt step 3.8 times (RTX), 6.9 times "
            "(Strix Halo) or 1.7 times (Mac mini).",
        )
        for key, (label, unit, better, _) in entries.items()
    ]
    out.append(
        metric(
            "hardware_usd",
            "Price of the computers",
            "USD",
            "lower",
            "What buying all computers of the chain costs, from published prices. Nothing if "
            "they are already owned. Not part of any other figure.",
        )
    )
    return out


def series_of(setting):
    """Which series a setting belongs to: the reference, or the one thing that differs."""
    tag, count = setting["machines"], setting["computers"]
    if setting.get("prompt"):
        return f"prompt_{count}x{tag}"
    if count != U.BY_TAG[tag][0]:
        return f"count_{tag}"
    if setting["context"] != U.CONTEXT:
        return f"context_{count}x{tag}"
    if setting["upload_mbit"] != U.usual_upload(setting["delay_ms"]):
        return f"upload_{count}x{tag}"
    return f"split_{count}x{tag}"


def series_info(key):
    kind, what = key.split("_", 1)
    if kind == "count":
        label = f"{U.BY_TAG[what][1]}, other numbers"
        definition = "The same computers, fewer or more of them in the chain."
    else:
        count, tag = what.split("x", 1)
        noun = f"{count} {U.BY_TAG[tag][1]}"
        label, definition = {
            "split": (noun, f"{noun} in a chain, each holding its share of the layers."),
            "context": (f"{noun}, other context lengths", "As the reference, other context."),
            "upload": (f"{noun}, other upload speeds", "As the reference, other upload speed."),
            "prompt": (
                f"{noun}, with prompts",
                f"Every request reads {PROMPT} prompt tokens and gets {ANSWER}; all arrive at once.",
            ),
        }[kind]
    return {
        "key": key,
        "label": label,
        "role": "candidate",
        "baseline_id": None,
        "definition": definition,
    }


def coordinate(setting):
    out = {
        "one_way_latency_ms": setting["delay_ms"],
        "concurrent_requests": setting["groups"] * setting["batch"],
        "batch_size": setting["batch"],
        "groups": setting["groups"],
        "computers": setting["computers"],
        "context_tokens": setting["context"],
        "upload_mbps": setting["upload_mbit"],
    }
    if setting.get("prompt"):
        out["uploads"] = setting["uploads"].replace("_", " ")
    return out


def waits_for_prompts(setting):
    """RTX desktops in different places: they stand idle for long while prompts are sent, so
    adding the prompt pass to a generation run would give a cost far too low."""
    return setting["machines"] in ("4090", "5090") and setting["delay_ms"] != U.R.SAME_ROOM_MS


def values_of(record, prompt_kwh, every=False):
    """The metrics of one successful record; ``prompt_kwh`` is that of its computers per
    million prompt tokens at the power under load. ``every`` also combines where the page
    does not, to say how far off that would be."""
    known = set(SPEEDS) | {k + end for k in (*MONEY, *ENERGY) for end in ENDS}
    known.add("usd_per_million_tokens_industrial")
    out = {k: v for k, v in record.items() if k in known}
    if "usd_per_million_tokens" in record and (every or not waits_for_prompts(record["setting"])):
        power = SOURCES["device_power_assumed"][U.DEVICES[record["setting"]["machines"]]]
        price = U.PRICES_USD_PER_KWH["residential"]
        for end in ("", "_extra", "_low", "_high"):
            # The prompt pass under the same power assumption as the generation.
            watts = {"_low": power["low_W"], "_high": power["high_W"]}.get(end, power["busy_W"])
            if end == "_extra":
                watts = power["busy_W"] - power["idle_W"]
            read = PROMPT / ANSWER * prompt_kwh * watts / power["busy_W"]
            out["usd_per_million_tokens_with_prompts" + end] = (
                record["usd_per_million_tokens" + end] + read * price
            )
    return out


def run_entry(record, values, suffix):
    setting = record["setting"]
    entry = {
        "seed": 0,
        "run_dir": record.get("run_dir"),
        "status": record["status"],
        "command": f"{U.__name__}.simulate, setting {U.name_of(setting)}",
        "setting": setting,
        "batch_size": setting["batch"],
        "requests_in_flight": setting["groups"],
        "peak_memory_share": record["peak_memory_share"],
        "digests": record["digests"],
    }
    if record["status"] != "SUCCESS":
        return entry | {"failure_reason": record["failure_reason"]}
    for key in ("busiest_computer_share", "busiest_upload_share"):
        entry[key] = record[key]
    return entry | {k + suffix: v for k, v in values.items()}


def point(setting, normal, slow, prompt_kwh):
    price = SOURCES["purchase_usd"][U.DEVICES[setting["machines"]]]["value"]
    success = normal["status"] == "SUCCESS"
    values = values_of(normal, prompt_kwh[""]) if success else {}
    slow_values = values_of(slow, prompt_kwh["_slow"]) if slow["status"] == "SUCCESS" else {}
    summary = {}
    if success:
        summary = {k: summarize([v]) for k, v in values.items()}
        summary |= {k + "_slow": summarize([v]) for k, v in slow_values.items()}
        summary["hardware_usd"] = summarize([setting["computers"] * price])
    out = {
        "series": series_of(setting),
        "x": coordinate(setting),
        "n_runs": 1,
        "n_success": int(success),
        "n_failed": int(not success),
        "stochastic": False,
        "metrics": summary,
        "breakdown": None,
        "runs": [run_entry(normal, values, "")],
        "slow_runs": [run_entry(slow, slow_values, "_slow")],
    }
    if success:
        out["limited_by"] = normal["limited_by"]
        if slow["status"] == "SUCCESS":
            out["limited_by_slow"] = slow["limited_by"]
    return out


def published_points():
    model, gpu, gpus = CENTER
    rows = [
        r
        for r in SOURCES["data_center"]
        if (r["model"], r.get("gpu"), r.get("gpus")) == (model, gpu, gpus)
        and "J_per_output_token" in r
    ]
    out = []
    for key, _, factor in CENTERS:
        for row in sorted(rows, key=lambda r: r["requests_at_once"]):
            kwh = row["J_per_output_token"] * factor / 3.6
            usd = kwh * U.PRICES_USD_PER_KWH["residential"]
            figures = {
                "user_tokens_per_s": 1000 / row["median_time_between_tokens_ms"],
                "kwh_per_million_tokens": kwh,
                "usd_per_million_tokens": usd,
                # Its energy per answer token already includes reading its prompts.
                "usd_per_million_tokens_with_prompts": usd,
                "usd_per_million_tokens_industrial": kwh * U.PRICES_USD_PER_KWH["industrial"],
            }
            out.append(
                {
                    "series": key,
                    "x": {"concurrent_requests": row["requests_at_once"]},
                    "n_runs": 0,
                    "n_success": 0,
                    "n_failed": 0,
                    "stochastic": False,
                    "basis": "published",
                    "metrics": {k: {"n": 0, "p50": v} for k, v in figures.items()},
                    "runs": [],
                }
            )
    return out


def center_series():
    measured = (
        "Published, measured by ML.ENERGY: Qwen3-235B in 8 bits on 2 B200 cards with vLLM, chat "
        "requests. Energy of the graphics cards only, per answer token, reading the prompts "
        "included. The speed per user is that of the median request."
    )
    estimated = (
        f"Not measured: the energy of the cards times {OVERHEAD['factor']['central']} (from "
        f"{OVERHEAD['factor']['low']} to {OVERHEAD['factor']['high']}) for the rest of the "
        "server and the cooling of the building, from the maximum power of an NVIDIA server "
        "and published power usage effectiveness. Speed per user of the median request."
    )
    return [
        {"key": key, "label": label, "role": "reference", "baseline_id": None, "definition": text}
        for (key, label, _), text in zip(CENTERS, (measured, estimated), strict=True)
    ]


def price_lines():
    """What a provider charges for an answer of ANSWER tokens to a prompt of PROMPT."""
    out = []
    for price, name in zip(PRICES, ("Cheapest API price", "Standard API price"), strict=True):
        per_answer = price["output_usd_per_M"] + PROMPT / ANSWER * price["input_usd_per_M"]
        note = (
            f"{price['provider']}, {price['output_usd_per_M']} USD per million answer tokens and "
            f"{price['input_usd_per_M']} per million prompt tokens. A price covers hardware and "
            "margin; the points are electricity alone, so lying below it is not the same as "
            "being as efficient as a data center."
        )
        sources = [price["source"]]
        if "conditions" in price:
            note += f" This is its cheaper service class. {price['conditions']}"
            sources.append(price["conditions_source"])
        out.append(
            {
                "y": round(per_answer, 3),
                "label": name,
                "note": note,
                "sources": sorted(set(sources)),
            }
        )
    return out


def chart(chart_id, title, horizontal, vertical, curves, series, where, **more):
    out = {
        "id": chart_id,
        "title": title,
        "reading": "Each point is one number of requests and their grouping into batches. The "
        "line joins the tested settings that no other one beats in both figures.",
        "kind": "tradeoff",
        "x": horizontal,
        "metric": vertical,
        "slow": {"x": horizontal + "_slow", "metric": vertical + "_slow"},
        "series": series,
        "where": where,
        "x_scale": "log",
        "y_scale": "log",
        **more,
    }
    if curves:
        out["curves"] = curves
    return out


def charts(present, in_turn):
    """The charts that have something to show."""
    out = []
    centers = [key for key, *_ in CENTERS]
    both = (
        ("total", "tokens_per_s", "faster for each user means less in total"),
        ("cost", "usd_per_million_tokens_with_prompts", "faster answers cost more electricity"),
    )

    def add(name, title, curves, series, where):
        series = [s for s in series if s in present]
        if not series:
            return
        rtx = series[0].endswith(("4090", "5090"))
        varied = curves != "one_way_latency_ms"
        for short, vertical, lesson in both:
            cost = short == "cost"
            head = title
            extra = {"reference_lines": price_lines()} if cost else {}
            against = series + (centers if cost else [])
            if cost and rtx and varied:  # these are all at 30 ms: no combined figure
                vertical, against, extra = "usd_per_million_tokens", series, {}
                lesson = "electricity for generating only, prompts not counted"
            elif cost and rtx:
                head = f"{title} in one room"
            made = chart(
                f"{short}-{name}",
                f"{head}: {lesson}",
                "user_tokens_per_s",
                vertical,
                curves,
                against,
                where,
                **extra,
            )
            if cost and rtx and not varied:
                made["reading"] += (
                    " Only the same room is shown: farther apart, RTX desktops also wait while "
                    "prompts are sent, which this combined figure leaves out. Runs with real "
                    "prompts have their own chart."
                )
            out.append(made)

    reference = {"context_tokens": U.CONTEXT}
    for tag, (count, noun) in U.BY_TAG.items():
        series = [f"split_{count}x{tag}"]
        add(tag, f"{count} {noun}", "one_way_latency_ms", series, reference)
    at_30 = {"one_way_latency_ms": 30}
    split = "split_8x4090"
    title = "8 RTX 4090 desktops, 30 ms"
    if "count_4090" in present:
        series = [split, "count_4090"]
        add("computers", "RTX 4090 desktops, 30 ms", "computers", series, at_30 | reference)
    if "context_8x4090" in present:
        add("context", title, "context_tokens", [split, "context_8x4090"], at_30)
    if "upload_8x4090" in present:
        add("upload", title, "upload_mbps", [split, "upload_8x4090"], at_30 | reference)
    prompts = sorted(s for s in present if s.startswith("prompt_"))
    sent = {"uploads": "in turn"} if in_turn else {}
    if prompts:
        out.append(
            chart(
                "cost-prompts",
                "With real prompts: faster answers cost more electricity",
                "user_tokens_per_s",
                "usd_per_million_tokens_whole_run",
                None,
                prompts,
                sent,
                reference_lines=price_lines(),
            )
        )
        out.append(
            chart(
                "wait-prompts",
                "With real prompts: a higher total means a longer wait for the first token",
                "run_tokens_per_s",
                "ttft_s",
                None,
                prompts,
                sent,
            )
        )
    return out


def predictions(rows):
    return [
        {
            "series": series_of(setting),
            "metric": key,
            "x": coordinate(setting),
            "value": value,
            "source": "theorist",
            "label": "Analytical prediction",
            "formula_ref": "docs/theory/many_users.py",
        }
        for setting, predicted in rows
        for key, value in predicted.items()
    ]


def facts():
    out = [
        {
            "label": "Model",
            "value": f"{MODEL}, 4-bit, about 142 GB of weights",
            "basis": "assumed",
            "note": "Data centers run it with 8 or 16 bits, so answers may differ in quality.",
        },
        {
            "label": "Time the software adds per hop",
            "value": U.SOFTWARE_MS,
            "unit": "ms",
            "basis": "assumed",
        },
        {
            "label": "Links",
            "value": "upload 100, download 300 Mbit/s; 1000 both ways in one room (0.2 ms)",
            "basis": "assumed",
        },
        {
            "label": "Price of electricity",
            "value": U.PRICES_USD_PER_KWH["residential"],
            "unit": "USD/kWh",
            "basis": "specification",
            "note": "U.S. city average for households, November 2026.",
            "sources": ["bls-electricity"],
        },
    ]
    for tag, (count, noun) in U.BY_TAG.items():
        key = U.DEVICES[tag]
        power = SOURCES["device_power_assumed"][key]
        price = SOURCES["purchase_usd"][key]
        life = SOURCES["purchase_usd"]["life_years"]
        yearly = count * price["value"] / life
        out.append(
            {
                "label": f"Power of one of the {noun}: under load (low to high), idle",
                "value": f"{power['busy_W']} ({power['low_W']} to {power['high_W']}), "
                f"{power['idle_W']}",
                "unit": "W",
                "basis": "assumed",
                "note": power["why"],
                "sources": sorted(
                    {r["source"] for r in SOURCES["device_power"] if r["device"] == key}
                ),
            }
        )
        out.append(
            {
                "label": f"Price of {count} {noun}",
                "value": count * price["value"],
                "unit": "USD",
                "basis": "assumed",
                "note": f"{price['why']}. Spread over {life} years: {yearly:.0f} USD a year.",
                "sources": [price["source"]],
            }
        )
    return out


ASSUMPTIONS = [
    "Device speeds are effective figures fitted to published benchmarks of dense models on one "
    "request. No published batched speed of a mixture-of-experts model was found for the Strix "
    "Halo or the Mac mini, so their figures at large batches are the least supported.",
    "Every token picks its experts evenly and independently; a batch reads each expert it uses "
    "once per step.",
    "Fixed batches: the requests of a batch advance together and none joins or leaves. In runs "
    "of generation every request already holds its context.",
    "Network is a fluid model with fixed bandwidth; no packets, no losses, no other traffic. "
    "Transfers over one upload at the same time share it equally unless stated otherwise.",
]
LIMITATIONS = [
    "No real system was run by us.",
    "Power of the computers rests on few published readings; for the RTX desktops and the Mac "
    "mini no reading under a language model at the wall was found.",
    "Data-center figures are one published measurement of another program on its own requests.",
    "Activations are sent with 16 bits; with fewer bits the upload limit would be higher.",
]
LIMITERS = [
    ("computing", "Computing", f"Some computer computes at least {U.FULL:.0%} of the time."),
    ("upload", "Upload speed", f"Some upload link carries data at least {U.FULL:.0%} of the time."),
    (
        "contexts",
        "Memory for contexts",
        "About as many requests as memory holds, and neither computing nor upload is full.",
    ),
    ("delay", "Delay", "Nothing is full: more requests or larger batches would raise the total."),
]


def mix_check(mixes, records, prompt_kwh):
    """How far the combined cost is from that of runs that read prompts and answer them:
    {run: (difference, whether the page leaves the combined figure out there)}."""
    out = {}
    for setting, alone in mixes:
        pairs = zip(U.variants(setting), U.variants(alone), ("", "_slow"), strict=True)
        for whole, part, suffix in pairs:
            run, generation = records[U.name_of(whole)], records[U.name_of(part)]
            if run["status"] != "SUCCESS" or generation["status"] != "SUCCESS":
                continue
            kwh = prompt_kwh[prompt_key(setting)][suffix]
            combined = values_of(generation, kwh, every=True)["usd_per_million_tokens_with_prompts"]
            difference = combined / run["usd_per_million_tokens_whole_run"] - 1
            out[U.name_of(whole)] = difference, waits_for_prompts(part)
    return out


def prompt_key(setting):
    return setting["machines"], setting["computers"]


def build(rows, records, *, window, mixes, status, provenance):
    prompt_kwh = {}
    for setting, _ in rows:
        key = prompt_key(setting)
        if key not in prompt_kwh:
            kwh = U.prompt_electricity(*key, PROMPT)
            # Slower devices read the prompt longer at the same power.
            prompt_kwh[key] = {"": kwh, "_slow": kwh * PROMPT_FACTORS[key[0]]}
    points = []
    for setting, _ in rows:
        normal, slow = (records[U.name_of(v)] for v in U.variants(setting))
        kwh = prompt_kwh[prompt_key(setting)]
        points.append(point(setting, normal, slow, kwh))
    present = {p["series"] for p in points}
    fixed = facts()
    combined = mix_check(mixes, records, prompt_kwh)
    if combined:
        provenance = provenance | {"combined_check": {k: v for k, (v, _) in combined.items()}}
        for label, left_out in (("where it is shown", False), ("where it is left out", True)):
            found = [v for v, out in combined.values() if out is left_out]
            if found:
                fixed.append(
                    {
                        "label": f"Combined cost against runs with real prompts, {label}",
                        "value": f"{min(found):+.1%} to {max(found):+.1%}",
                        "basis": "benchmark",
                        "note": "The combined figure minus that of the whole run, in "
                        f"{len(found)} runs.",
                    }
                )
    if window:
        worst = {k: max(abs(c[k]) for c in window) for k in ("total", "user")}
        fixed.append(
            {
                "label": "Short runs against long ones",
                "value": f"total within {worst['total']:.1%}, per user within {worst['user']:.1%}",
                "basis": "benchmark",
                "note": f"Runs of {U.TAIL} generated tokens against the same with 64, in "
                f"{len(window)} settings.",
            }
        )
    return {
        "schema_version": 1,
        "id": STUDY,
        "status": status,
        "status_note": "Trial run to find faults; not a result." if status == "pilot" else None,
        "title": "Many requests at once: computers in a chain against a data center",
        "question": "With many requests at once, can computers in different places match a data "
        "center in speed and electricity?",
        "question_ids": ["R5"],
        "synthetic_hardware": False,
        "sample_unit": "one deterministic run per setting",
        "variables": [
            {"key": "one_way_latency_ms", "label": "One-way delay", "unit": "ms"},
            {"key": "concurrent_requests", "label": "Requests at once", "unit": ""},
            {"key": "batch_size", "label": "Requests per batch", "unit": ""},
            {"key": "groups", "label": "Batches in the chain", "unit": ""},
            {"key": "computers", "label": "Computers in the chain", "unit": ""},
            {"key": "context_tokens", "label": "Context length", "unit": "token"},
            {"key": "upload_mbps", "label": "Upload speed", "unit": "Mbit/s"},
            {"key": "uploads", "label": "Transfers over one upload", "unit": ""},
        ],
        "metrics": metrics(),
        "series": [series_info(key) for key in sorted(present)] + center_series(),
        "primary_baseline": None,
        "thresholds": [
            {
                "id": "interactive",
                "label": "Conversation: 5 token/s per user",
                "limits": [{"metric": "user_tokens_per_s", "min": 5}],
            },
            {
                "id": "tolerable",
                "label": "Tolerable: 1 token/s per user",
                "limits": [{"metric": "user_tokens_per_s", "min": 1}],
            },
        ],
        "fixed": fixed,
        "assumptions": ASSUMPTIONS,
        "limitations": LIMITATIONS,
        "charts": charts(present, any(p["x"].get("uploads") == "in turn" for p in points)),
        "breakdown_components": [],
        "limiters": [{"key": k, "label": v, "definition": d} for k, v, d in LIMITERS],
        "limiters_basis": "simulation",
        "hardware_basis": {
            "kind": "public_benchmarks",
            "note": "Device speeds are worked out from published llama.cpp benchmarks. Power, "
            "network and usable memory are partly assumed. None of it was measured by us.",
            "devices": sorted(U.DEVICES.values()),
        },
        "provenance": provenance,
        "points": points + published_points(),
        "predictions": predictions(rows),
    }
