"""study.json of R5 from the run records of run_many_users.py."""

from __future__ import annotations

from experiments import many_users as U
from experiments import real_devices
from experiments.run_study import summarize

STUDY = "r5-many-users"
SOURCES = U.SOURCES
MODEL = "Qwen3-235B-A22B"
ANSWER, PROMPT = 500, 1000  # tokens of the request that prices and prompts are counted for
APART_MS = 30  # one-way delay of the charts that compare sets of computers in different places
FAR_MS = 100  # the longest one-way delay, shown in a chart of its own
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
        "Tokens per second that the slowest request receives after its first token. In runs "
        "with real prompts this includes the pauses while the prompts of others are sent and "
        "read, so it is not a steady pace.",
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
        "Electricity cost per million answer tokens, prompts included",
        "USD",
        "lower",
        "For a run with real prompts, from the whole run. For a run of generation alone, "
        "calculated from two parts: the electricity of generating, plus that of reading "
        f"{PROMPT // ANSWER} prompt tokens per answer token, from the arithmetic of one prompt "
        "pass. The calculation leaves out the wait while prompts are sent, so it is given only "
        "where whole runs agree with it within 3%. Electricity only: no hardware, no network, "
        "no work of anybody.",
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
            "The same run with the devices' part of every step multiplied by "
            f"{U.SLOW_FACTOR}: by that much the predicted generation time was too short against "
            "a published run on an RTX 5090 with gpt-oss-20b (the network's part is not "
            "multiplied). In runs with prompts the prompt step is multiplied the same way, by 3.8 "
            "on the RTX desktops (the prediction for an RTX 4090 was that much too short; 3.06 on "
            "an RTX 5090), 6.9 on Strix Halo (four of them, DeepSeek-R1) and 1.7 on the Mac mini "
            "(taken from a published Mac Studio M3 Ultra with DeepSeek, not from a Mac mini). "
            "A what-if for slower devices, not a bound on the error.",
        )
        for key, (label, unit, better, _) in entries.items()
    ]
    for years in YEARS:
        for suffix, more in (("", ""), ("_slow", ", slower devices")):
            text = (
                f"The price of the computers divided by the answer tokens of {years} years "
                "day and night at the total speed of this run. For runs of generation alone "
                "that speed leaves out reading prompts, so the true cost is higher. Not "
                "part of the electricity cost."
            )
            if suffix:
                text = (
                    "The same cost for the run with the devices' part of every step multiplied "
                    f"by {U.SLOW_FACTOR}, and in runs with prompts the prompt step by 3.8 (RTX), "
                    "6.9 (Strix Halo) or 1.7 (Mac mini): the amounts by which predictions were too "
                    "short against published results. The total speed is that of the slower run, "
                    "so the cost is higher."
                )
            out.append(
                metric(
                    f"hardware_usd_per_million_tokens_{years}y{suffix}",
                    f"Hardware cost per million answer tokens, bought for {years} years{more}",
                    "USD",
                    "lower",
                    text,
                )
            )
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


def calculated_point(setting, figures):
    """A point of theorist's calculation, not simulated: it has no run."""
    summary = {}
    for suffix in ("", "_slow"):
        for key, value in figures.items():
            if key.endswith("_slow") == bool(suffix):
                name = key.removesuffix("_slow")
                summary[key] = value
                if name.startswith("usd_per_million_tokens_whole_run"):
                    end = name.removeprefix("usd_per_million_tokens_whole_run")
                    summary["usd_per_million_tokens_with_prompts" + end + suffix] = value
        cost = hardware_cost(setting, figures["run_tokens_per_s" + suffix])
        summary |= {key + suffix: value for key, value in cost.items()}
    price = SOURCES["purchase_usd"][U.DEVICES[setting["machines"]]]["value"]
    summary["hardware_usd"] = setting["computers"] * price
    return {
        "series": "calc_" + f"{setting['computers']}x{setting['machines']}",
        "x": coordinate(setting),
        "n_runs": 0,
        "n_success": 0,
        "n_failed": 0,
        "stochastic": False,
        "basis": "calculated",
        "metrics": {key: {"n": 0, "p50": value} for key, value in summary.items()},
        "runs": [],
    }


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


def supported(combined):
    """For each set of computers, the delays at which the combined cost is shown and a whole
    run of that delay agrees with it: {machine tag: [ms]}."""
    out = {}
    for _, setting, _ in combined.values():
        if combines(setting, combined):
            out.setdefault(setting["machines"], set()).add(setting["delay_ms"])
    return {tag: sorted(delays) for tag, delays in out.items()}


def support_text(tag, support):
    """What the combined cost of a set of computers rests on."""
    delays = support.get(tag)
    if not delays:
        return (
            "Their electricity with prompts is not given: no whole run yet shows that adding "
            "the prompt by calculation is close enough."
        )
    listed = ", ".join(f"{d:g}" for d in delays)
    rest = (
        "farther apart it is not given"
        if tag in ("4090", "5090")
        else "at other delays this is assumed from those"
    )
    return (
        "Their electricity with prompts is combined by calculation, not run: whole runs agree "
        f"with it within {AGREEMENT:.0%} at {listed} ms one-way delay; {rest}."
    )


def checked_text(compared):
    """How far the replay has been compared with the simulator."""
    if not compared:
        return ""
    worst = max(abs(d) for run in compared.values() for d in run.values())
    return (
        f"In {len(compared)} short simulated runs of the same batches it agrees with the "
        f"simulator within {worst:.1%}. "
    )


LIMIT_NAMES = {5: "Conversation speed", 1: "Lowest usable speed"}


def split_name(tag, support):
    """What is added to the generation run of a set of computers, in the series name."""
    delays = support.get(tag)
    if not delays:
        return "without prompts"
    if set(delays) == {U.R.SAME_ROOM_MS}:
        return "prompts added by calculation in one room only"
    return "prompts added by calculation"


def series_info(key, support, checked=""):
    kind, what = key.split("_", 1)
    if kind == "count":
        label = f"{U.BY_TAG[what][1]}, other numbers"
        definition = "The same computers, fewer or more of them in the chain."
    else:
        count, tag = what.split("x", 1)
        noun = f"{count} {U.BY_TAG[tag][1]}"
        label, definition = {
            "calc": (
                f"{noun}, calculated",
                "An analytical replay of the run (docs/theory/many_users.py), for settings that "
                "take hours each to simulate: every request reads its prompt, and transfers over "
                f"one upload go one after the other. {checked}Never enough alone to say that a "
                "cost is below a price.",
            ),
            "split": (
                f"{noun}, generation run, {split_name(tag, support)}",
                f"{noun} in a chain, each holding its share of the layers; runs of generation "
                f"alone. {support_text(tag, support)}",
            ),
            "context": (f"{noun}, other context lengths", "As the reference, other context."),
            "upload": (f"{noun}, other upload speeds", "As the reference, other upload speed."),
            "prompt": (
                f"{noun}, runs with real prompts",
                f"Every request reads {PROMPT} prompt tokens and gets {ANSWER}; all arrive at "
                "once. Speeds and electricity of the whole run. Transfers over one upload "
                + ("go one after the other." if tag in ("4090", "5090") else "share it equally."),
            ),
        }[kind]
    out = {
        "key": key,
        "label": label,
        "role": "candidate",
        "baseline_id": None,
        "definition": definition,
    }
    if kind == "calc":  # the same computers as the runs with real prompts: the same color
        out["like"] = f"prompt_{what}"
    tag = what if kind == "count" else what.split("x", 1)[1]
    out["devices"] = [U.DEVICES[tag]]
    return out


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


# The combined figure is given only where whole runs agree with it this closely.
AGREEMENT = 0.03
YEARS = (3, 5)  # lives that the price of the computers is spread over


def rtx_apart(setting):
    """RTX desktops in different places stand idle for long while prompts are sent."""
    return setting["machines"] in ("4090", "5090") and setting["delay_ms"] != U.R.SAME_ROOM_MS


def combines(setting, evidence):
    """Whether the combined cost may be shown: ``evidence`` is that of mix_check."""
    tag, delay = setting["machines"], setting["delay_ms"]
    if rtx_apart(setting):
        return False
    here = [d for d, s, _ in evidence.values() if (s["machines"], s["delay_ms"]) == (tag, delay)]
    if not here and tag not in ("4090", "5090"):  # Mac and Strix agree at every delay tried
        here = [d for d, s, _ in evidence.values() if s["machines"] == tag]
    return bool(here) and max(map(abs, here)) <= AGREEMENT


def hardware_cost(setting, total):
    """What buying the computers adds per million answer tokens, used day and night."""
    price = SOURCES["purchase_usd"][U.DEVICES[setting["machines"]]]["value"]
    seconds = 365.25 * 86400
    return {
        f"hardware_usd_per_million_tokens_{years}y": setting["computers"]
        * price
        * 1e6
        / (total * years * seconds)
        for years in YEARS
    }


def values_of(record, prompt_kwh, combine):
    """The metrics of one successful record; ``prompt_kwh`` is that of its computers per
    million prompt tokens at the power under load, ``combine`` whether to add it to a run of
    generation."""
    setting = record["setting"]
    known = set(SPEEDS) | {k + end for k in (*MONEY, *ENERGY) for end in ENDS}
    known.add("usd_per_million_tokens_industrial")
    out = {k: v for k, v in record.items() if k in known}
    out |= hardware_cost(setting, record.get("tokens_per_s") or record["run_tokens_per_s"])
    if setting.get("prompt"):
        for end in ENDS:
            out["usd_per_million_tokens_with_prompts" + end] = record[
                "usd_per_million_tokens_whole_run" + end
            ]
    elif combine:
        power = SOURCES["device_power_assumed"][U.DEVICES[setting["machines"]]]
        price = U.PRICES_USD_PER_KWH["residential"]
        for end in ENDS:
            # The prompt pass under the same power assumption as the generation. With every
            # computer always at load power, all of them draw it while one reads.
            watts = {"_low": power["low_W"], "_high": power["high_W"]}.get(end, power["busy_W"])
            if end == "_extra":
                watts = power["busy_W"] - power["idle_W"]
            if end == "_always":
                watts = power["busy_W"] * setting["computers"]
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
        "command": f"uv run python experiments/run_many_users.py --only {U.name_of(setting)}",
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


def point(setting, normal, slow, prompt_kwh, combine):
    price = SOURCES["purchase_usd"][U.DEVICES[setting["machines"]]]["value"]
    success = normal["status"] == "SUCCESS"
    values = values_of(normal, prompt_kwh[""], combine) if success else {}
    slow_values = {}
    if slow["status"] == "SUCCESS":
        slow_values = values_of(slow, prompt_kwh["_slow"], combine)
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
                # What the source measured beside an answer token: see center_series.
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


def center_range():
    """The published energy per answer token of the curve, and of the other settings."""
    model, gpu, gpus = CENTER
    rows = [
        r
        for r in SOURCES["data_center"]
        if str(r.get("model", "")).startswith("qwen3") and "J_per_output_token" in r
    ]
    curve = sorted(
        (r for r in rows if (r["model"], r["gpu"], r["gpus"]) == (model, gpu, gpus)),
        key=lambda r: r["requests_at_once"],
    )
    first, last = curve[0], curve[-1]
    lowest = min(rows, key=lambda r: r["J_per_output_token"])
    same = [r for r in rows if r["model"] == model and r["requests_at_once"] >= 256]
    return (
        f"The curve runs from {first['requests_at_once']} requests at once "
        f"({first['J_per_output_token']:.2f} J per answer token) to "
        f"{last['requests_at_once']} ({last['J_per_output_token']:.2f} J). From 256 requests on, "
        f"the published 8-bit settings take {min(r['J_per_output_token'] for r in same):.2f} to "
        f"{max(r['J_per_output_token'] for r in same):.2f} J; the lowest published setting of "
        f"the model, in 16 bits on {lowest['gpus']} {lowest['gpu']} with "
        f"{lowest['requests_at_once']} requests, takes {lowest['J_per_output_token']:.2f} J. "
    )


def center_series():
    measured = (
        "Published, measured by ML.ENERGY: Qwen3-235B in 8 bits on 2 B200 cards with vLLM, "
        "conversations from LM Arena with answers of about 870 tokens. Energy of the graphics "
        "cards in a steady period divided by the answer tokens of that period. Prompts read "
        "during that period are counted; the first burst of prompts is not. Our figures count a "
        "whole run from the first prompt. Speed per user of the median request. Our runs "
        "use the 4-bit file of the model, not this one. " + center_range()
    )
    estimated = (
        f"Not measured: the energy of the cards times {OVERHEAD['factor']['central']} (from "
        f"{OVERHEAD['factor']['low']} to {OVERHEAD['factor']['high']}) for the rest of the "
        "server and the cooling of the building, from the maximum power of an NVIDIA server "
        "and published power usage effectiveness. Same requests and reservations as the "
        "cards-only curve."
    )
    return [
        {"key": key, "label": label, "role": "reference", "baseline_id": None, "definition": text}
        for (key, label, _), text in zip(CENTERS, (measured, estimated), strict=True)
    ]


def price_lines(hardware=False):
    """What a provider charges for an answer of ANSWER tokens to a prompt of PROMPT."""
    out = []
    for price, name in zip(PRICES, ("Cheapest API price", "Standard API price"), strict=True):
        per_answer = price["output_usd_per_M"] + PROMPT / ANSWER * price["input_usd_per_M"]
        if "conditions" in price:
            name += " (flex class: may wait up to 10 minutes or be refused)"
        note = (
            f"{price['provider']}, {price['output_usd_per_M']} USD per million answer tokens and "
            f"{price['input_usd_per_M']} per million prompt tokens, for the model in 8 bits (FP8); "
            "our runs use the 4-bit file. "
        )
        note += (
            "A price covers hardware, electricity and margin; the points are the price of the "
            "computers alone, so lying below it does not mean that the whole cost is below."
            if hardware
            else "A price covers hardware and margin; the points are electricity alone, so lying "
            "below it is not the same as being as efficient as a data center."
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
        "reading": "Each point is one number of requests and their grouping into batches.",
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


def upload_effect(records):
    """The most that 1000 instead of 100 Mbit/s changes the speed per user at 30 ms, over the
    groupings of 8 RTX 4090 run with both; None if none was."""
    found = {}
    for record in records.values():
        s = record["setting"]
        key = (s["machines"], s["computers"], s["delay_ms"], s["context"], s["tail"])
        if key == ("4090", 8, 30, U.CONTEXT, U.TAIL) and record["status"] == "SUCCESS":
            if not s.get("slow") and not s.get("prompt"):
                found.setdefault((s["groups"], s["batch"]), {})[s["upload_mbit"]] = record
    ratios = [
        abs(v[1000]["user_tokens_per_s"] / v[100]["user_tokens_per_s"] - 1)
        for v in found.values()
        if 100 in v and 1000 in v
    ]
    return max(ratios, default=None)


def upload_text(tag, effect, room=True):
    """What is said of the upload: the sentence on the 0.2 ms curve only where it is drawn."""
    if not room:
        return " All curves have 100 Mbit/s upload."
    text = " The 0.2 ms curve also has a 1000 Mbit/s upload, the others 100 Mbit/s."
    if tag == "4090" and effect is not None:
        return text + (
            f" At 30 ms, 1000 instead of 100 Mbit/s changes the speed per user by at most "
            f"{effect:.0%}, so the gaps between the curves are mostly the delay."
        )
    return text + " The two were not run apart for these computers."


# Titles that state what the points show; they were written from the results.
COST_TITLES = {
    "m5pro": ", assumed power: electricity can stay below the API price, also between regions",
    "strix": ": faster answers cost more electricity; whether it stays below the API price "
    "cannot be told",
    "4090": ": electricity is surely below the API price only in one room, at 1 token/s or "
    "more per user",
    "5090": ": electricity is surely below the API price only in one room, at 1 token/s or "
    "more per user",
}
TRADE = "faster for each user means less in total"
BOUND_BY_DELAY = (
    f"in one room and at 10 ms, {TRADE}; at 30 and 100 ms the delay sets each user's speed"
)
TOTAL_TITLES = {"m5pro": TRADE, "strix": TRADE, "4090": BOUND_BY_DELAY, "5090": BOUND_BY_DELAY}
# The same for the charts of 8 RTX 4090 at 30 ms with one other thing changed.
VARIED_TITLES = {
    "computers": "more computers give more in total and less speed for each user",
    "context": "shorter conversations leave room for more requests and more in total",
    "upload": "more than 100 Mbit/s of upload hardly matters for generating, less costs speed",
}


def charts(present, support, effect, placed, costed):
    """The charts that have something to show; ``placed`` holds (series, delay) of the points."""
    out = []
    centers = [key for key, *_ in CENTERS]
    owned = (
        " Only electricity is counted: for computers that are bought for this, add the hardware."
    )
    apart = (
        " Farther apart than one room, RTX points come only from runs with real prompts: these "
        "desktops also wait while prompts are sent."
    )

    def hardware(name, title, series, curves, where):
        out.append(
            chart(
                f"hardware-{name}",
                title,
                "user_tokens_per_s",
                "hardware_usd_per_million_tokens_3y",
                curves,
                series,
                where,
                reference_lines=price_lines(hardware=True),
            )
        )
        out[-1]["reading"] += (
            " The price of the computers spread over 3 years of use day and night; electricity "
            "comes on top."
        )
        if any(s.startswith("split_") for s in series):
            out[-1]["reading"] += (
                " Points of runs of generation alone leave out reading prompts and are too low."
            )

    for tag, (count, noun) in U.BY_TAG.items():
        kinds = ("split", "prompt", "calc")
        series = [s for s in (f"{k}_{count}x{tag}" for k in kinds) if s in present]
        if not series:
            continue
        title, delays = f"{count} {noun}", "one_way_latency_ms"
        total = [s for s in series if s.startswith("split")]
        curves = upload_text(tag, effect)
        room_cost = any((s, U.R.SAME_ROOM_MS) in costed for s in series)
        curves_cost = upload_text(tag, effect, room=room_cost)
        if total:
            out.append(
                chart(
                    f"total-{tag}",
                    f"{title}: {TOTAL_TITLES[tag]}",
                    "user_tokens_per_s",
                    "tokens_per_s",
                    delays,
                    total,
                    {},
                )
            )
            out[-1]["reading"] += (
                " More requests at once raise the total speed, and each user waits longer "
                f"between tokens.{curves}"
            )
        out.append(
            chart(
                f"cost-{tag}",
                f"{title}{COST_TITLES[tag]}",
                "user_tokens_per_s",
                "usd_per_million_tokens_with_prompts",
                delays,
                series + centers,
                {},
                reference_lines=price_lines(),
            )
        )
        out[-1]["reading"] += f" {support_text(tag, support)}{owned}"
        out[-1]["reading"] += (apart if tag in ("4090", "5090") else "") + curves_cost
        if tag == "strix":
            out[-1]["reading"] += " Electricity figures exist only for the runs at 30 ms."
        if tag == "m5pro":
            out[-1]["reading"] += (
                " The combined points and the runs with real prompts agree for the same "
                "setting; the lowest combined points are other settings, with batches of up to "
                "116 requests where no run with real prompts has more than 55."
            )
        hardware(
            tag,
            f"{title}: hardware bought for this costs less per token only with many requests "
            "at once",
            # Runs of generation alone leave out the prompts, which would make this cost too low.
            [s for s in series if not s.startswith("split_")],
            delays,
            {},
        )
    # What else was varied: all RTX 4090 at 30 ms.
    split, at_30 = "split_8x4090", {"one_way_latency_ms": 30}
    reference = {"context_tokens": U.CONTEXT}
    for name, series, curves, where in (
        ("computers", "count_4090", "computers", at_30 | reference),
        ("context", "context_8x4090", "context_tokens", at_30),
        ("upload", "upload_8x4090", "upload_mbps", at_30 | reference),
    ):
        things = {
            "computers": "numbers of computers",
            "context": "context lengths",
            "upload": "upload speeds",
        }
        if series not in present:
            continue
        for short, vertical, lesson in (
            ("total", "tokens_per_s", VARIED_TITLES[name]),
            ("cost", "usd_per_million_tokens", "electricity for generating only, no prompts"),
        ):
            out.append(
                chart(
                    f"{short}-{name}",
                    f"RTX 4090 desktops, 30 ms, other {things[name]}: {lesson}",
                    "user_tokens_per_s",
                    vertical,
                    curves,
                    [split, series],
                    where,
                )
            )
            out[-1]["reading"] += (
                f" 8 RTX 4090 desktops at 30 ms, with only the {things[name]} changed."
            )
            if name == "upload":
                out[-1]["reading"] += (
                    " At 20 Mbit/s the upload is the limit, and it is shared equally by "
                    "transfers that are ready at the same time. Faster computers hand over their "
                    "transfers in bunches, which leaves the upload idle part of the time, so "
                    "slower devices happen to give each user a little more: 71 batches of 2 give "
                    "1.79 token/s per user on calibrated devices and 2.01 on slower ones with a "
                    "window of 24 tokens (simulated), 1.88 and 2.03 with 48 (calculated); the "
                    "gap is smaller in longer runs but stays (calculated). If each upload sent "
                    "one transfer after the other, both would reach the same 2.15 token/s (calculated)."
                )

    # One chart must not join settings of different distances, so these hold one delay.
    def at(delay):
        return sorted(s for s, d in placed if d == delay and s.startswith(("prompt_", "calc_")))

    whole = (
        " Each request here reads its prompt and gets its whole answer; the speed per user is "
        "that of the slowest."
    )
    other = " The data-center curves are published measurements of other requests: see their "
    other += "definitions."
    prompts = at(APART_MS)
    if prompts:
        apart_by = {"one_way_latency_ms": APART_MS}
        distance = f" The computers are {APART_MS} ms apart (one way), with 100 Mbit/s upload."
        out.append(
            chart(
                "cost-prompts",
                f"With real prompts, {APART_MS} ms apart: electricity can cost less than the API "
                "price, but each user gets far fewer tokens per second than in a data center",
                "user_tokens_per_s",
                "usd_per_million_tokens_with_prompts",
                None,
                prompts + centers,
                apart_by,
                reference_lines=price_lines(),
            )
        )
        out[-1]["reading"] += (
            f"{whole}{distance} The Mac minis and Strix Halo computers let transfers over one "
            "upload share it; the RTX groups send them one after the other, which is faster "
            f"for them in the simulation.{other}{owned}"
        )
        hardware(
            "prompts",
            f"With real prompts, {APART_MS} ms apart: computers bought for this cost more than "
            "the cheapest API price in every setting tried",
            prompts,
            None,
            apart_by,
        )
        out.append(
            chart(
                "wait-prompts",
                f"With real prompts, {APART_MS} ms apart: a higher total means a longer wait "
                "for the first token",
                "run_tokens_per_s",
                "ttft_s",
                None,
                prompts,
                apart_by,
            )
        )
        out[-1]["reading"] += (
            " All requests arrive at once; more of them raise the total speed, and the one "
            f"answered last waits longer for its first token.{distance}"
        )
    # The other distances, one chart each so that no line joins two of them.
    for name, delay, title, distance in (
        (
            "far",
            FAR_MS,
            f"With real prompts, {FAR_MS} ms apart: four Mac minis cost less in electricity "
            "than the standard API price, not certainly less than the cheapest",
            f" The computers are {FAR_MS} ms apart (one way), with 100 Mbit/s upload. Only the "
            "Mac minis were run whole at this distance.",
        ),
        (
            "room",
            U.R.SAME_ROOM_MS,
            "With real prompts, all computers in one room: the best case, not computers in "
            "different places",
            f" The computers are {U.R.SAME_ROOM_MS} ms apart with 1000 Mbit/s: the best case "
            "for a chain, not computers in different places.",
        ),
    ):
        series = at(delay)
        if not series:
            continue
        out.append(
            chart(
                f"cost-{name}",
                title,
                "user_tokens_per_s",
                "usd_per_million_tokens_with_prompts",
                None,
                series + centers,
                {"one_way_latency_ms": delay},
                reference_lines=price_lines(),
            )
        )
        out[-1]["reading"] += f"{whole}{distance}{other}{owned}"
    return out


def later_facts(rows):
    """One line for each run that was chosen after the first results had been seen."""
    return [
        {
            "label": "Run chosen after the first results",
            "value": f"{setting['computers']} {U.BY_TAG[setting['machines']][1]}, "
            f"{setting['delay_ms']:g} ms apart, {setting['groups']} batches of "
            f"{setting['batch']} requests",
            "note": "We added it after seeing the results, because no run with real prompts "
            "existed at this delay.",
        }
        for setting, _ in rows
        if setting.get("later")
    ]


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
            "note": real_devices.load_sources()["software_hop_ms"]["note"],
            "sources": ["cluster"],
        },
        {
            "label": "Links",
            "value": "upload 100, download 300 Mbit/s; 1000 both ways in one room (0.2 ms)",
            "basis": "assumed",
            "note": "Median fixed broadband in the United States, Ookla, November 2026: 326.84 "
            "Mbit/s down and 86.45 up. Our 300 down is near it; our 100 up is about 16 percent "
            "above it, which is somewhat in favour of sharing.",
            "sources": ["ookla-us"],
        },
        {
            "label": "Price of electricity",
            "value": U.PRICES_USD_PER_KWH["residential"],
            "unit": "USD/kWh",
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
    "The comparison with a data center shows only the rough size of the difference: its figures come from other "
    "requests, the model in 8 bits against our 4, the middle user against our slowest user, "
    "and a building estimated from maximum powers.",
    "The electricity results compare with API prices that include hardware. They hold only for "
    "computers that are already owned: see the charts of hardware cost.",
    "No real system was run by us.",
    "Power of the computers rests on few published readings: one Mac mini M5 Pro read by its "
    "own telemetry (about 63 W, one request at a time), one Framework Desktop at the plug "
    "(about 120 W), one RTX 5090 card alone (385 W on average) and a workstation with two "
    "RTX 5090 read at the plug; no reading of a whole desktop with one such card, as assumed "
    "here, was found.",
    "Data-center figures are one published measurement of another program on its own requests.",
    "Hidden states are sent with 16 bits per number, straight from one computer to the next. "
    "Petals sends 16 bits by default. llama.cpp sends 32 bits, which doubles the upload time, "
    "and passes everything between two helpers through the main computer; that is not "
    "simulated.",
]
# What limits a setting is judged over this stretch; see experiments/generating_limits.py,
# which also says why the one named "Waiting" has the identifier "delay".
STRETCH = "while all requests are generating answer tokens"
LIMITERS = [
    (
        "computing",
        "Computing",
        f"Some computer computes at least {U.FULL:.0%} of the time {STRETCH}.",
    ),
    (
        "upload",
        "Upload speed",
        f"Some upload link carries data at least {U.FULL:.0%} of the time {STRETCH}.",
    ),
    (
        "contexts",
        "Memory for contexts",
        "About as many requests as memory holds, and neither computing nor upload is full "
        f"{STRETCH}.",
    ),
    (
        "delay",
        "Waiting",
        f"Nothing is full {STRETCH}: the computers wait part of the time, for messages on the "
        "way or for each other. More requests or larger batches would raise the total.",
    ),
]


def generation_agreement(rows, records):
    """The largest difference between simulated and calculated speed of generation for the RTX
    desktops at 30 ms: what the long part of the calculated points rests on."""
    out = []
    for setting, predicted in rows:
        if "prompt" in setting or setting["machines"] not in ("4090", "5090"):
            continue
        if (setting["delay_ms"], setting["context"], setting["upload_mbit"]) != (
            30,
            U.CONTEXT,
            100,
        ):
            continue
        for variant, suffix in zip(U.variants(setting), ("", "_slow"), strict=True):
            record = records[U.name_of(variant)]
            for key in ("user_tokens_per_s", "tokens_per_s"):
                if record["status"] == "SUCCESS" and key + suffix in predicted:
                    out.append(abs(record[key] / predicted[key + suffix] - 1))
    return max(out, default=None)


WORDS = {
    "below": "below {}",
    "above": "above {}",
    "cannot tell": "not certain for {}",
    "speed not reached": "no tested setting reaches this speed",
    "no cost figure": "not run with real prompts, so no electricity figure",
}


def verdict_words(cheapest, standard):
    """What the two verdicts of a delay say, as one phrase."""
    if cheapest == standard:
        both = {"below": "both prices", "above": "both prices", "cannot tell": "either price"}
        return WORDS[cheapest].format(both.get(cheapest, ""))
    return ", ".join(
        WORDS[verdict].format(f"the {name} price")
        for name, verdict in (("cheapest", cheapest), ("standard", standard))
    )


def verdict_facts(found):
    """The verdicts as lines of the page: one for each set of computers and speed per user."""
    lines = {}
    for v in found:
        key = v["computers"], v["user_tokens_per_s_at_least"]
        price = "cheapest" if v["price"].startswith("Cheapest") else "standard"
        delay = lines.setdefault(key, {}).setdefault(v["one_way_latency_ms"], {})
        delay[price] = v["verdict"]
    out = []
    for (computers, limit), delays in lines.items():
        count, tag = computers.split("x", 1)
        out.append(
            {
                "label": f"Below the API price? {count} {U.BY_TAG[tag][1]}, "
                f"{LIMIT_NAMES[limit]} (at least {limit} token/s per user)",
                "value": "; ".join(
                    f"{delay:g} ms: {verdict_words(d['cheapest'], d['standard'])}"
                    for delay, d in sorted(delays.items())
                ),
                "note": 'Electricity alone against the price. "below": a whole run with real '
                "prompts keeps the speed and is below the price with three figures, each for "
                "calibrated and for slower devices: power as assumed while computing, the "
                "high power figure while computing, and load power all the time. "
                '"not certain": only some of these, or only a combined or calculated figure. '
                "The cheapest price is a class in which a request may wait up to 10 minutes or "
                "be refused.",
            }
        )
    return out


def mix_check(mixes, records, prompt_kwh):
    """How far the combined cost is from that of runs that read prompts and answer them:
    {run: (difference, its setting, difference of the upper limit)}."""
    out = {}
    for setting, alone in mixes:
        pairs = zip(U.variants(setting), U.variants(alone), ("", "_slow"), strict=True)
        for whole, part, suffix in pairs:
            run, generation = records[U.name_of(whole)], records[U.name_of(part)]
            if run["status"] != "SUCCESS" or generation["status"] != "SUCCESS":
                continue
            kwh = prompt_kwh[prompt_key(setting)][suffix]
            values = values_of(generation, kwh, True)
            out[U.name_of(whole)] = (
                values["usd_per_million_tokens_with_prompts"]
                / run["usd_per_million_tokens_whole_run"]
                - 1,
                part,
                values["usd_per_million_tokens_with_prompts_always"]
                / run["usd_per_million_tokens_whole_run_always"]
                - 1,
            )
    return out


def prompt_key(setting):
    return setting["machines"], setting["computers"]


def verdicts(points):
    """For each set of computers, delay, speed per user and API price: is some setting below
    the price in electricity? "below" needs a whole simulated run with real prompts that keeps
    the speed and stays below with all three figures (main, high power while computing, load
    power all the time), on calibrated and on slower devices. "cannot tell": some figure of some
    point is below, but not all of that, or only a combined or calculated point says so."""
    cases = tuple((end, slow) for end in ("", "_high", "_always") for slow in ("", "_slow"))
    groups = {}
    for p in points:
        kind, what = p["series"].split("_", 1)
        if kind in ("split", "prompt", "calc"):
            groups.setdefault((what, p["x"]["one_way_latency_ms"]), []).append((kind, p))
    out = []
    for (computers, delay), members in sorted(groups.items()):
        for limit in (5, 1):
            for line in price_lines():
                any_below = surely = reached = costed = False
                for kind, p in members:
                    m = p["metrics"]
                    held = []
                    for end, slow in cases:
                        cost = m.get("usd_per_million_tokens_with_prompts" + end + slow)
                        speed = m.get("user_tokens_per_s" + slow)
                        fast = bool(speed) and speed["p50"] >= limit
                        reached = reached or fast
                        costed = costed or bool(cost)
                        held.append(fast and bool(cost) and cost["p50"] < line["y"])
                    any_below = any_below or any(held)
                    surely = surely or (kind == "prompt" and all(held))
                if surely:
                    verdict = "below"
                elif any_below:
                    verdict = "cannot tell"
                elif not reached:
                    verdict = "speed not reached"
                else:
                    verdict = "above" if costed else "no cost figure"
                out.append(
                    {
                        "computers": computers,
                        "one_way_latency_ms": delay,
                        "user_tokens_per_s_at_least": limit,
                        "price": line["label"],
                        "usd_per_million_answer_tokens": line["y"],
                        "verdict": verdict,
                    }
                )
    return out


def build(rows, records, *, window, mixes, status, provenance, calculated=(), compared=None):
    prompt_kwh = {}
    for setting, _ in rows:
        key = prompt_key(setting)
        if key not in prompt_kwh:
            kwh = U.prompt_electricity(*key, PROMPT)
            # Slower devices read the prompt longer at the same power.
            prompt_kwh[key] = {"": kwh, "_slow": kwh * PROMPT_FACTORS[key[0]]}
    combined = mix_check(mixes, records, prompt_kwh)
    points = []
    for setting, _ in rows:
        normal, slow = (records[U.name_of(v)] for v in U.variants(setting))
        kwh = prompt_kwh[prompt_key(setting)]
        points.append(point(setting, normal, slow, kwh, combines(setting, combined)))
    points += [calculated_point(setting, figures) for setting, figures in calculated]
    present = {p["series"] for p in points}
    fixed = facts()
    if compared:
        provenance = provenance | {"calculation_checks": compared}
        worst = max(abs(d) for run in compared.values() for d in run.values())
        fixed.append(
            {
                "label": "Calculated points against short simulated runs",
                "value": f"total, waits, speed and electricity within {worst:.1%}",
                "note": f"{len(compared)} runs of the same batches with 25 or 50 answer "
                "tokens instead of 500, transfers one after the other. They test mostly the "
                "reading of prompts; the long generation after it rests on the runs of "
                "generation at 30 ms, which agree with the calculation within "
                f"{generation_agreement(rows, records):.1%}.",
            }
        )
    fixed += later_facts(rows)
    found = verdicts(points)
    provenance = provenance | {"verdicts": found}
    fixed += verdict_facts(found)
    if combined:
        provenance["combined_check"] = {k: [v, high] for k, (v, _, high) in combined.items()}
        for label, shown in (("where it is shown", True), ("where it is left out", False)):
            found = [d for d, s, _ in combined.values() if combines(s, combined) is shown]
            if found:
                fixed.append(
                    {
                        "label": f"Combined cost against runs with real prompts, {label}",
                        "value": f"{min(found):+.1%} to {max(found):+.1%}",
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
            {
                "key": "computers",
                "label": "Computers in the chain",
                "unit": "",
                "phrase": "{value} computers in the chain",
            },
            {"key": "context_tokens", "label": "Context length", "unit": "token"},
            {"key": "upload_mbps", "label": "Upload speed", "unit": "Mbit/s"},
            {
                "key": "uploads",
                "label": "Transfers over one upload",
                "unit": "",
                "phrase": "{value}",
                "values": {
                    "shared": "transfers over one upload share it",
                    "in turn": "transfers over one upload are sent one after the other",
                },
            },
        ],
        "metrics": metrics(),
        "series": [
            series_info(key, supported(combined), checked_text(compared)) for key in sorted(present)
        ]
        + center_series(),
        "primary_baseline": None,
        "thresholds": [
            {
                "id": "at-least-5",
                "label": LIMIT_NAMES[5],
                "limits": [{"metric": "user_tokens_per_s", "min": 5}],
            },
            {
                "id": "at-least-1",
                "label": LIMIT_NAMES[1],
                "limits": [{"metric": "user_tokens_per_s", "min": 1}],
            },
        ],
        "fixed": fixed,
        "assumptions": ASSUMPTIONS,
        "limitations": LIMITATIONS,
        "charts": charts(
            present,
            supported(combined),
            upload_effect(records),
            {(p["series"], p["x"]["one_way_latency_ms"]) for p in points},
            {
                (p["series"], p["x"]["one_way_latency_ms"])
                for p in points
                if "usd_per_million_tokens_with_prompts" in p["metrics"]
            },
        ),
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
