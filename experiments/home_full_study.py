"""study.json of R6, computers in one home, from the run records of run_home.py.

    uv run python experiments/home_full_study.py

Every row of theorist's locked tables is a point. A row that was simulated takes its values
from the run records; the others, and simulated rows whose runs are still to come, take the
formula's values and are marked as calculated.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import home_runs as H  # noqa: E402
from experiments import home_studies as pilot  # noqa: E402
from experiments import many_users as U  # noqa: E402
from experiments import many_users_study as five  # noqa: E402
from experiments import real_studies, run_home  # noqa: E402
from experiments.run_study import summarize, write_index  # noqa: E402
from experiments.scenarios import LINK_SOURCES  # noqa: E402

theory = pilot.theory  # docs/theory/home_links.py
STUDY = run_home.STUDY
MAC = "m5pro"
ONE, MANY, MOST = "One request", "36 requests at once", "Highest load"
LOADS = (ONE, MANY, MOST)
# The links as the page lists them: the reference, then the home links by build.
LINK_ORDER = ("internet", *run_home.BUILD)
CATALOGUE = json.loads(LINK_SOURCES.read_text())
NAMES = {entry["id"]: entry["short_name"] for entry in CATALOGUE["links"]}
NAMES["internet"] = "Internet, 30 ms"

# The other values of a point: (key, case of the link, slower devices). "low" is the slow end
# of the published range of a link: the longest delay and the lowest rate.
OTHERS = (
    ("slower_devices", "main", True),
    ("link_low", "worst", False),
    ("link_high", "best", False),
    ("link_low_slower", "worst", True),
)
COMPOSED = (
    "Put together from two runs: one reads the 1000 prompt tokens of all requests, the other "
    "times a token at a context of 1250, half way through the answers."
)

SERIES = {
    # key: (label, role, devices, definition)
    "layers_mlx": (
        "Each computer runs some of the layers, MLX",
        "baseline",
        ["mac_m5pro_64"],
        "Each computer holds its share of the layers and passes the result on. The delay of "
        "a message is what was measured for MLX. Also called pipeline parallelism.",
    ),
    "layers_llamacpp": (
        "Each computer runs some of the layers, llama.cpp",
        "candidate",
        ["mac_m5pro_64"],
        "Each computer holds its share of the layers and passes the result on, with "
        "llama.cpp's software delay on Macs, 3 ms for each message.",
    ),
    "layers_llamacpp_pc": (
        "Each computer runs some of the layers, llama.cpp",
        "baseline",
        ["strix_128", "rtx4090", "rtx5090"],
        "Each computer holds its share of the layers and passes the result on, with "
        "llama.cpp's software delay, 7 ms for each message. Also called pipeline parallelism.",
    ),
    "tensor_mlx": (
        "All computers work on every layer, MLX",
        "candidate",
        ["mac_m5pro_64"],
        "Every computer computes its part of every layer at the same time, and they add their "
        "results up twice in each layer. Also called tensor parallelism.",
    ),
    "tensor_what_if": (
        "All computers work on every layer, a program like MLX",
        "candidate",
        ["strix_128", "rtx4090", "rtx5090"],
        "Every computer computes its part of every layer at the same time, and they add their "
        "results up twice in each layer. Also called tensor parallelism.",
    ),
}
ASSUMED = (
    "No program with a published delay this short was found for these computers: one is "
    "assumed that adds the delays measured for MLX on Macs."
)
PROGRAM_SERIES = {
    ("m5pro", "mlx", "layers"): "layers_mlx",
    ("m5pro", "llama.cpp", "layers"): "layers_llamacpp",
    ("m5pro", "mlx", "tensor"): "tensor_mlx",
}


def found_by_run(text, value, note=None):
    """A fact that our runs gave: it has no published or assumed origin."""
    return {"label": text, "value": value, "unit": "", **({"note": note} if note else {})}


def series_of(row):
    found = PROGRAM_SERIES.get((row["group"], row["program"], row["split"]))
    if found:
        return found
    return "layers_llamacpp_pc" if row["split"] == "layers" else "tensor_what_if"


def load_of(row):
    requests = row["groups"] * row["batch"]
    return ONE if requests == 1 else MANY if requests == 36 else MOST


def label(group):
    return H.GROUPS[group][2]


def where(row):
    return {"computers": label(row["group"]), "requests": load_of(row), "link": NAMES[row["link"]]}


def price_of_computers(group):
    tag, count, _ = H.GROUPS[group]
    return count * U.SOURCES["purchase_usd"][U.DEVICES[tag]]["value"]


def with_hardware(values):
    """Adds electricity and the price of computers and links together, to set against a price
    of the API, which pays for both."""
    power = values.get("usd_per_million_tokens_whole_run")
    if power is None:
        return values
    return values | {
        f"usd_per_million_tokens_total_{years}y": power
        + values[f"hardware_usd_per_million_tokens_{years}y"]
        for years in five.YEARS
    }


def price_of_links(group, link, split):
    """Cables, network cards and switch of one home, beyond what the computers come with."""
    if link in ("internet", "wifi6", "wifi7"):
        return 0.0  # no new hardware; a router is taken to be there
    tag, count, _ = H.GROUPS[group]
    prices = CATALOGUE["prices"]

    def price(name):
        return prices[name]["main"]

    if link in ("eth1", "eth2_5", "eth10"):
        machine = {"m5pro": "mac_m5pro_64", "strix": "strix_128"}.get(tag, "rtx3090")
        (ports,) = [m["ports"] for m in CATALOGUE["machines"] if m["id"] == machine]
        extra = next((p["extra_usd_per_computer"] for p in ports if p["link"] == link), 0)
        if count == 2:
            return count * extra + price("cable_ethernet_usd")
        speed = {"eth1": "1g", "eth2_5": "2_5g", "eth10": "10g"}[link]
        return count * (extra + price("cable_ethernet_usd")) + price(f"switch_{speed}_8port_usd")
    if link == "card_rdma":
        cards = count * price("card_100g_pcie_usd")
        if count == 2:
            return cards + price("cable_100g_direct_usd")
        switch = price(f"switch_100g_{4 if count <= 4 else 8}port_usd")
        return cards + switch + count * price("cable_100g_direct_usd")
    # A cable from computer to computer: every pair for direct memory access, else a chain,
    # or a ring for the tensor split.
    if link in H.DIRECT:
        cables = count * (count - 1) // 2
    else:
        cables = count - 1 if split == "layers" or count == 2 else count
    cable = "thunderbolt5_cable_1m_usd" if link.startswith("tb5") else "cable_usb4_usd"
    return cables * price(cable)


def money(row, total):
    """What the computers and links cost, alone and per million answer tokens."""
    links = price_of_links(row["group"], row["link"], row["split"])
    bought = price_of_computers(row["group"]) + links
    out = {"link_usd": links, "hardware_usd": bought}
    for years in five.YEARS:
        seconds = years * 365.25 * 86400
        out[f"hardware_usd_per_million_tokens_{years}y"] = bought * 1e6 / (total * seconds)
    return out


def energy(row, busy_s, seconds, tokens, name):
    tag = H.GROUPS[row["group"]][0]
    found = U.costs(U.electricity({"machines": tag}, busy_s, seconds, tokens), name)
    # Three power figures and the extra over idle; no industrial price and no upper limit.
    return {k: v for k, v in found.items() if not k.endswith(("_industrial", "_always"))}


def figures(row, records):
    """(values, breakdown, composed sentence) of the successful runs of one row."""
    requests = row["groups"] * row["batch"]
    if len(records) == 2:  # the two runs of a whole answer of a tensor split
        prompt, mid = records
        first, step = prompt["ttft_s"], mid["tpot_s"]
        rest = H.ANSWER - 1
        total = first + rest * step
        busy = [a + rest * b for a, b in zip(prompt["busy_s"], mid["busy_s_per_step"], strict=True)]
        values = {
            "ttft_s": first,
            "user_tokens_per_s": 1 / step,
            "run_tokens_per_s": requests * H.ANSWER / total,
        }
        values |= energy(row, busy, total, requests * H.ANSWER, "usd_per_million_tokens_whole_run")
        values |= energy(row, mid["busy_s_per_step"], step, requests, "usd_per_million_tokens")
        values |= money(row, values["run_tokens_per_s"])
        return with_hardware(values), None, COMPOSED
    (record,) = records
    if requests == 1:
        step = record["tpot_s"]
        values = {"ttft_s": record["ttft_s"], "tpot_s": step, "user_tokens_per_s": 1 / step}
        busy = [share * step for share in record["busy_share"]]
        values |= energy(row, busy, step, 1, "usd_per_million_tokens")
        total = values["user_tokens_per_s"]
        return values | money(row, total), record["breakdown"], None
    values = {k: record[k] for k in ("ttft_s", "user_tokens_per_s", "run_tokens_per_s")}
    values |= energy(
        row,
        record["busy_s"],
        record["run_s"],
        requests * H.ANSWER,
        "usd_per_million_tokens_whole_run",
    )
    if "tokens_per_s" in record:
        values |= energy(
            row, record["busy_share"], 1, record["tokens_per_s"], "usd_per_million_tokens"
        )
    return with_hardware(values | money(row, values["run_tokens_per_s"])), None, None


def theory_name(tag):
    return {
        "m5pro": theory.U.PRO,
        "strix": theory.U.STRIX,
        "4090": theory.U.R4090,
        "5090": theory.U.R5090,
    }[tag]


def uncounted_sync(group, link, split):
    """Eight RTX desktops over their cards: a time is missing that nobody measured."""
    return split == "tensor" and link == "card_rdma" and H.GROUPS[group][0] in ("4090", "5090")


UPPER_LIMIT = (
    "An upper limit for speed, and a lower limit for times and costs: no measurement was "
    "found of the time an RTX desktop needs to synchronize its graphics card and main memory "
    "for every sum, and it is not counted."
)


def calculated_power(row, total, slow):
    """Electricity of many requests that no run stands behind, at the total speed ``total``, by
    theorist's method (home_links.py --groups), which is that of R5."""
    tag, count, _ = H.GROUPS[row["group"]]
    name = theory_name(tag)
    generation, prompts = theory.U.SLOW[name] if slow else (1, 1)
    device, groups, batch = theory.M.device(name), row["groups"], row["batch"]
    shapes = ((theory.ASKED, theory.ASKED), (1, theory.LONG))  # reading, then one token more
    if row["split"] == "tensor":
        how, working = theory.LINKS[row["link"]].exchange, count
        first, step = (
            theory.tensor_device(
                theory.QWEN, device, count, seq=q, context=c, batch=batch, exchange=how
            )
            for q, c in shapes
        )
    else:
        working = groups  # each batch keeps one computer busy at a time
        first, step = (
            sum(theory.stage_s(theory.QWEN, device, count, q, c, batch)) for q, c in shapes
        )
    busy = working * (prompts * first + (theory.ANSWER - 1) * generation * step)
    tokens = groups * batch * theory.ANSWER
    return theory.electricity_usd(name, count, busy, tokens / total, tokens)


def calculated(row, suffix=""):
    """The formula's values of one row; ``suffix`` "slow" for slower devices."""
    token, first, total = (
        (row["slow_t"], row["slow_f"], row["slow_r"])
        if suffix
        else (row["token_s"], row["first_token_s"], row["run_total"])
    )
    out = {"user_tokens_per_s": token, "ttft_s": first}
    if total:
        out["run_tokens_per_s"] = total
    out |= money(row, total or token)
    power = row.get("slow_usd" if suffix else "usd")
    if power is None and total and row["groups"] * row["batch"] > 1:
        power = calculated_power(row, total, bool(suffix))
    if power is not None:
        out["usd_per_million_tokens_whole_run"] = power
    return with_hardware(out)


def formula(row):
    """theorist's formula for a chain that has no row in their tables, with its electricity."""
    tag, count, _ = H.GROUPS[row["group"]]
    name = {"m5pro": theory.U.PRO, "strix": theory.U.STRIX}[tag]
    added = theory.llama_extra(name) if row["program"] == "llama.cpp" else 0.0
    device, groups, batch = theory.M.device(name), row["groups"], row["batch"]
    link, tokens = theory.LINKS[row["link"]], groups * batch * theory.ANSWER
    out = {}
    for factors, prefix in (((1, 1), ""), (theory.U.SLOW[name], "slow_")):
        total, first, user = theory.chain_run(name, count, link, added, groups, batch, factors)
        prompt, step = (
            sum(theory.stage_s(theory.QWEN, device, count, seq, context, batch))
            for seq, context in ((theory.ASKED, theory.ASKED), (1, theory.LONG))
        )
        busy = groups * (factors[1] * prompt + (theory.ANSWER - 1) * factors[0] * step)
        power = theory.electricity_usd(name, count, busy, tokens / total, tokens)
        keys = (
            ("slow_t", "slow_f", "slow_r") if prefix else ("token_s", "first_token_s", "run_total")
        )
        out |= dict(zip(keys, (user, first, total), strict=True)) | {prefix + "usd": power}
    return out


def calculated_metrics(values):
    return {k: {"n": 0, "p50": v} for k, v in values.items() if v is not None}


def run_entry(record, values):
    setting = record["setting"]
    entry = {
        "seed": record["seed"],
        "run_dir": record["run_dir"],
        "status": record["status"],
        "command": record["command"],
        "setting": setting,
        "batch_size": setting["batch"],
        "requests_in_flight": setting["groups"],
        "digests": record["digests"],
    }
    if record["status"] != "SUCCESS":
        return entry | {"failure_reason": record["failure_reason"]}
    entry["peak_memory_share"] = record["peak_memory_share"]
    return entry | values


def simulated(row, records):
    """The parts of a point or of one of its other values that come from runs."""
    success = all(r["status"] == "SUCCESS" for r in records)
    values, breakdown, composed = figures(row, records) if success else ({}, None, None)
    out = {
        "metrics": {k: summarize([v]) for k, v in values.items()},
        "runs": [run_entry(r, values if len(records) == 1 else {}) for r in records],
    }
    if composed:
        out["composed"] = composed
    return out, breakdown, success


class Records:
    def __init__(self, folder):
        found = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
        self.found = {H.name_of(r["setting"]): r for r in found}
        self.used, self.missing = {}, []
        self.planned = {H.name_of(s) for stage in (1, 2) for s in run_home.settings(stage)}

    def get(self, settings):
        """The records of the settings, or None if one is still to come."""
        names = [H.name_of(s) for s in settings]
        absent = [n for n in names if n not in self.found]
        if absent:
            self.missing += absent
            return None
        self.used |= {n: self.found[n] for n in names}
        return [self.found[n] for n in names]


def also_of(row, records, in_runs):
    """The values with slower devices and at the ends of the range of the link."""
    out = []
    ends = (row["group"], row["split"], row["link"]) == (MAC, "tensor", "tb5_rdma")
    ends = ends or row["program"] == "what_if"
    for key, case, slow in OTHERS:
        found = None
        if in_runs and (case == "main" or ends):
            extra = ({"case": case} if case != "main" else {}) | ({"slow": True} if slow else {})
            settings = run_home.runs_of(row, **extra)
            if all(H.name_of(x) in records.planned for x in settings):
                found = records.get(settings)
        if found:
            out.append({"key": key, **simulated(row, found)[0]})
        elif key == "slower_devices" and row["slow_t"] is not None:
            metrics = calculated_metrics(calculated(row, "slow"))
            out.append({"key": key, "basis": "calculated", "metrics": metrics, "runs": []})
    return out


def random_delay_note(row, records):
    """Median over the seeds of one request over Wi-Fi with a changing delay."""
    found = [records.get(run_home.runs_of(row, seed=seed)) for seed in run_home.SEEDS]
    if not all(found):
        return None, []
    runs = [r for (r,) in found]
    done = [r for r in runs if r["status"] == "SUCCESS"]
    failed = len(runs) - len(done)
    text = f"With the delay of Wi-Fi changing at random, {len(runs)} seeds"
    if failed:
        text += f", {failed} of which did not finish"
    if done:
        speed = statistics.median(1 / r["tpot_s"] for r in done)
        first = statistics.median(r["ttft_s"] for r in done)
        text += (
            f": median {speed:.2f} tokens/s and first token after {first:.2f} s. "
            "So few seeds give a median, not a tail."
        )
    return text, runs


def grouping(row):
    """The page's words for how requests are grouped."""
    batches = "batch" if row["groups"] == 1 else "batches"
    return f"{row['groups']} {batches} of {row['batch']} requests"


def speed_of(row, records, in_runs):
    """Speed per user of a row: what its run gave, else the formula's."""
    found = records.get(run_home.runs_of(row)) if in_runs else None
    if found and all(r["status"] == "SUCCESS" for r in found):
        return found[0]["user_tokens_per_s"]
    return row["token_s"]


def shapes_of(row, tables):
    """The row and, for a chain with 36 requests inside a home, the same in larger groups."""
    other = run_home.regrouped(row)
    if other is None:
        return [row]
    found = tables.get(run_home.shape(other))
    other |= found | {"predicted": True} if found else formula(other) | {"predicted": False}
    return [row, other]


def values_of(row, records, in_runs):
    """(the parts of a point that hold its values, its breakdown) from runs or the formula."""
    found = records.get(run_home.runs_of(row)) if in_runs else None
    note = None
    if found:
        part, breakdown, success = simulated(row, found)
        if success or len(found) == 1:
            done = sum(r["status"] == "SUCCESS" for r in found)
            counts = {"n_runs": len(found), "n_success": done, "n_failed": len(found) - done}
            return counts | part, breakdown
        reason = next(r["failure_reason"] for r in found if r["status"] != "SUCCESS")
        note = f"A short run of this load stopped ({reason}), so the value is calculated."
    part = {
        "n_runs": 0,
        "n_success": 0,
        "n_failed": 0,
        "basis": "calculated",
        "metrics": calculated_metrics(calculated(row)),
        "runs": [],
    }
    return part | ({"note": note} if note else {}), None


def predictions_of(key, x, row, metrics):
    columns = (
        ("user_tokens_per_s", "token_s"),
        ("ttft_s", "first_token_s"),
        ("run_tokens_per_s", "run_total"),
    )
    return [
        {
            "series": key,
            "metric": metric,
            "x": x,
            "value": row[column],
            "source": "theorist",
            "label": "Analytical prediction",
            "formula_ref": "docs/theory/home_links.py",
        }
        for metric, column in columns
        if row[column] is not None and metric in metrics
    ]


def make_points(rows, records):
    run = {id(r) for r in run_home.simulated_rows(rows)}
    tables = {run_home.shape(r): r for r in run_home.grouped_rows()}
    points, predictions = [], []
    for row in sorted(rows, key=lambda r: LINK_ORDER.index(r["link"])):
        key, x, in_runs = series_of(row), where(row), id(row) in run
        shapes = shapes_of(row, tables)
        # The bar shows the grouping that is faster for each user; all values are of it.
        if len(shapes) > 1:
            shapes.sort(key=lambda r: -speed_of(r, records, in_runs))
        best = shapes[0]
        part, breakdown = values_of(best, records, in_runs)
        point = {"series": key, "x": x, "stochastic": False, "breakdown": breakdown, **part}
        point["also"] = also_of(best, records, in_runs)
        point["_load"] = (best["groups"], best["batch"])  # for the readings; not written
        chain = best["split"] == "layers" and load_of(best) == MANY
        if chain and best["group"] in run_home.GROUPED:
            point["setting_name"] = grouping(best)
        elif "basis" in point:  # a run states its own load
            point["load"] = {"batch_size": best["batch"], "requests_in_flight": best["groups"]}
        notes = [point["note"]] if "note" in point else []
        if len(shapes) > 1:
            other, _ = values_of(shapes[1], records, in_runs)
            keep = ("metrics", "runs", "basis", "composed")
            point["other_settings"] = [
                {"label": grouping(shapes[1])} | {k: other[k] for k in keep if k in other}
            ]
        if "basis" not in point and point["n_failed"] == 0:
            if best.get("predicted", True):
                predictions += predictions_of(key, x, best, point["metrics"])
            else:
                notes.append("No prediction was made for this grouping before the run.")
        if load_of(row) == ONE and row["link"] in run_home.WIFI and in_runs:
            note, _ = random_delay_note(row, records)
            notes += [note] if note else []
        card = (row["group"], row["link"], row["split"]) == ("strix4", "card_rdma", "tensor")
        if card and load_of(row) == ONE and "basis" not in point:
            notes.append(
                "The simulator sends the messages of this exchange in a poor order: a network "
                "card that moves several at once would probably need about "
                f"{row['first_token_s']:.2f} s for the first token, not "
                f"{point['metrics']['ttft_s']['p50']:.2f} s."
            )
        if uncounted_sync(row["group"], row["link"], row["split"]):
            notes.append(UPPER_LIMIT)
        if notes:
            point["note"] = " ".join(notes)
        points.append(point)
    return points, predictions


def memory_at_end(row):
    """Share of one computer's memory that weights and stored keys and values take at the
    longest context, as the simulator sizes them."""
    setting = H.setting(
        row["group"], row["link"], row["program"], "tensor", "fit", batch=row["batch"]
    )
    _, workload, _, devices, _ = H.build(setting)
    held = ("weights/stage0/rank0", "request0/step0/stage0/rank0/kv_append")
    total = sum(t.storage_bytes for t in workload.tensors if t.id in held)
    return total / devices[0].device_class.usable_memory_bytes


def fit_notes(rows, records):
    """Whether the model and all contexts of a tensor split fit, for each load."""
    run = run_home.simulated_rows(rows)
    seen = {}
    for row in run:
        if row["split"] == "tensor" and load_of(row) != ONE:
            found = records.get(run_home.runs_of(row))
            if found and found[0]["status"] == "SUCCESS":
                seen.setdefault((row["group"], row["batch"]), (row, found[0]))
    facts = []
    for (group, batch), (row, prompt) in seen.items():
        reading, end = prompt["peak_memory_share"], memory_at_end(row)
        note = (
            "Reading the prompts was simulated. The share at the longest answers is the "
            "weights and the stored keys and values as the simulator sizes them"
        )
        whole = H.setting(group, row["link"], row["program"], "tensor", "whole", batch=batch)
        found = records.get([whole]) if H.name_of(whole) in records.planned else None
        if found and found[0]["status"] == "SUCCESS":
            note += "; the whole answers were also simulated and fit."
        elif found:
            note += f"; the run of the whole answers stopped: {found[0]['failure_reason']}."
        else:
            note += "; the long answers themselves were not simulated."
        verdict = "fits" if max(reading, end) <= 1 else "does not fit"
        facts.append(
            found_by_run(
                f"Memory with every layer on all computers, {label(group)}, {batch} requests",
                f"{verdict}: {reading:.0%} while the prompts are read, {end:.0%} at the longest "
                "answers",
                note,
            )
        )
    return facts


def composed_check(records):
    """The composed figures against whole runs of the same length."""
    out = {}
    checks = (
        ("tb5_rdma", 36, H.CHECK_ANSWER),
        ("eth10", 36, H.CHECK_ANSWER),
        ("tb5_rdma", run_home.MAC_MOST, H.CHECK_ANSWER),
    )
    for link, batch, answer in checks:
        base = (MAC, link, "mlx", "tensor")
        kinds = [
            H.setting(*base, kind, batch=batch, answer=answer)
            for kind in ("whole", "prompt", "mid")
        ]
        if H.name_of(kinds[0]) not in records.planned:
            continue
        found = records.get(kinds)
        if not found or any(r["status"] != "SUCCESS" for r in found):
            continue
        whole, prompt, mid = found
        total = prompt["ttft_s"] + (answer - 1) * mid["tpot_s"]
        out[f"{NAMES[link]}, {batch} requests of {answer} answer tokens"] = {
            "run_s": total / whole["run_s"] - 1,
            "user_tokens_per_s": 1 / mid["tpot_s"] / whole["user_tokens_per_s"] - 1,
            "ttft_s": prompt["ttft_s"] / whole["ttft_s"] - 1,
        }
    return out


def gaps_of(points):
    """Why a combination that a chart shows has no point."""
    present = {(p["series"], tuple(p["x"].values())) for p in points}
    links, series = {}, {}
    for p in points:
        key = (p["x"]["computers"], p["x"]["requests"])
        links.setdefault(key, set()).add(p["x"]["link"])
        series.setdefault(key, set()).add(p["series"])
    direct = {NAMES[link] for link in H.DIRECT}
    out = []
    for key, names in links.items():
        for name in sorted(names, key=list(NAMES.values()).index):
            for one in sorted(series[key]):
                if (one, (*key, name)) in present:
                    continue
                why, reason = "not_run", "Not worked out for these computers on this link."
                if "llamacpp" in one and name in direct:
                    if one == "layers_llamacpp":
                        why = "impossible"
                        reason = "llama.cpp cannot use direct memory access on macOS."
                    else:
                        reason = (
                            "Not studied: no delay of llama.cpp with direct memory access "
                            "has been measured."
                        )
                x = {"computers": key[0], "requests": key[1], "link": name}
                out.append({"series": one, "x": x, "why": why, "reason": reason})
    return out


def metric(key, text, unit, better, definition):
    return {"key": key, "label": text, "unit": unit, "better": better, "definition": definition}


def metrics(points):
    used = {k for p in points for k in p["metrics"]}
    used |= {
        k
        for p in points
        for a in (*p.get("also", []), *p.get("other_settings", []))
        for k in a["metrics"]
    }
    theirs = {m["key"]: m for m in five.metrics()}
    out = [
        metric(
            "user_tokens_per_s",
            "Speed per user",
            "token/s",
            "higher",
            "Tokens per second that the slowest request receives after its first token.",
        ),
        theirs["ttft_s"],
        metric(
            "tpot_s",
            "Time per token",
            "s",
            "lower",
            "Mean time between two tokens of one request.",
        ),
        theirs["run_tokens_per_s"],
        metric(
            "link_usd",
            "Price of cables, cards and switch",
            "USD",
            "lower",
            "What joining the computers costs beyond what they come with: cables, network "
            "cards and a switch, from shop prices and some assumed ones. A Wi-Fi router and "
            "the internet connection are taken to be there.",
        ),
        metric(
            "hardware_usd",
            "Price of computers and links",
            "USD",
            "lower",
            "What buying all computers and what joins them costs. Nothing for computers that "
            "are already owned.",
        ),
    ]
    out += [
        metric(
            f"hardware_usd_per_million_tokens_{years}y",
            f"Hardware cost per million answer tokens, bought for {years} years",
            "USD",
            "lower",
            f"The price of computers and links divided by the answer tokens of {years} years "
            "day and night at the total speed, prompts included (for one request at a time: at "
            "its speed per user, prompts left out). Not part of the electricity cost.",
        )
        for years in five.YEARS
    ]
    out += [
        metric(
            f"usd_per_million_tokens_total_{years}y",
            f"Electricity and hardware per million answer tokens, bought for {years} years",
            "USD",
            "lower",
            f"The electricity of the whole run plus the price of computers and links, used day "
            f"and night for {years} years. No rooms, work or network costs, and no profit.",
        )
        for years in five.YEARS
    ]
    out += [theirs[k] for k in theirs if k.startswith(("usd_per_", "kwh_per_"))]
    return [m for m in out if m["key"] in used]


KEY_SPEED = "user_tokens_per_s"
# Titles say what the values of one setting show; they are built from the points, so that a
# statement cannot outlive the runs behind it. "Home links" leave out the 30 ms reference.
WAY = {"layers": "some layers on each computer", "tensor": "every layer on all computers"}
LIMIT = 5  # tokens/s per user of a conversation


def family(series):
    return "layers" if series.startswith("layers") else "tensor"


def short_name(group):
    for cut in (" 64 GB", " 128 GB", " desktop"):
        group = group.replace(cut, "")
    return group.replace(" x ", " × ")


def over(link):
    link = link.replace(", direct memory access", " with direct memory access")
    return "over " + link.replace(", as a network", " used as a network")


def number(value):
    return f"{value:.0f}" if value >= 100 else f"{value:.1f}" if value >= 10 else f"{value:.2f}"


def span(values):
    low, high = number(min(values)), number(max(values))
    return low if low == high else f"{low} to {high}"


def here(points, combination, series, key):
    """{(series, link): point} of one setting over the home links, where ``key`` is given."""
    return {
        (p["series"], p["x"]["link"]): p
        for p in points
        if p["series"] in series
        and (p["x"]["computers"], p["x"]["requests"]) == combination
        and p["x"]["link"] != NAMES["internet"]
        and p["metrics"].get(key)
    }


def value(point, key):
    return point["metrics"][key]["p50"]


def of_family(found, name, key):
    return {k: value(p, key) for k, p in found.items() if family(k[0]) == name}


def lead_of(combination):
    group, load = combination
    load = {ONE: "one request", MANY: "36 requests", MOST: "highest load"}[load]
    return f"{short_name(group)}, {load}: "


def below(point, key, limit):
    """The other values of a point, by key, that fall short of ``limit``."""
    return {
        a["key"]
        for a in point.get("also", [])
        if a["metrics"].get(key) and a["metrics"][key]["p50"] < limit
    }


def best_of(found, name, key):
    """(value, link) of the lowest value of one way of sharing over the home links."""
    values = of_family(found, name, key)
    return min(((v, link) for (_, link), v in values.items()), default=None)


def two_cheapest(found, key):
    """[(value, way, link)] of each way of sharing that has a value, the cheaper first."""
    best = {name: best_of(found, name, key) for name in WAY}
    return sorted((v[0], name, v[1]) for name, v in best.items() if v)


def against_api(value_of):
    cheap, standard = cheapest_api()
    for price, name in ((cheap, "lower"), (standard, "higher")):
        if abs(value_of / price - 1) < 0.02:
            return f"about the same as the {name} API price"
    if value_of < cheap:
        return "below both API prices"
    return "between the two API prices" if value_of <= standard else "above both API prices"


def doubts(series, point):
    """What a title has to add if it gives a figure without naming the way it rests on."""
    words = ["assumed program"] if series == "tensor_what_if" else []
    words += ["calculated"] if point.get("basis") == "calculated" else []
    return f" ({', '.join(words)})" if words else ""


def layers_with_quick_program(combination, links):
    """(tokens/s, link) of one request with some layers on each computer, had it the same
    assumed quick program as the other way: the best of the links, by formula."""
    (group,) = [g for g in H.GROUPS if label(g) == combination[0]]
    tag, count, _ = H.GROUPS[group]
    device = theory.M.device(theory_name(tag))
    ids = {name: key for key, name in NAMES.items()}

    def speed(link):
        model, joined = theory.QWEN, theory.LINKS[ids[link]]
        return 1 / theory.chain(model, device, count, joined, context=theory.CONTEXT)[0]

    return max((speed(link), link) for link in sorted(links))


def group_of(combination):
    (group,) = [g for g in H.GROUPS if label(g) == combination[0]]
    return group


def link_id(name):
    return {short: key for key, short in NAMES.items()}[name]


def internet_sentence(points, combination):
    """Where one request passes the limit of a conversation even over the internet, that this
    does not hold for many."""

    def best(load):
        speeds = [
            p["metrics"]["user_tokens_per_s"]["p50"]
            for p in points
            if (p["x"]["computers"], p["x"]["requests"]) == (combination[0], load)
            and p["x"]["link"] == NAMES["internet"]
            and p["metrics"].get("user_tokens_per_s")
        ]
        return max(speeds, default=None)

    one, many = best(ONE), best(MANY)
    if one is None or one < LIMIT:
        return []
    said = f"Over the internet at 30 ms, {number(one)} tokens/s holds for one request only"
    if many is None:
        return [f"{said}; more requests at once were not studied for these computers."]
    return [f"{said}: with 36 requests it is {number(many)}."]


def today(found):
    """The points of programs that exist."""
    return {k: p for k, p in found.items() if k[0] != "tensor_what_if"}


def over_links(links):
    """ "over home Ethernet", or the speeds of the Ethernet links that are meant."""
    if not all(link.startswith("Ethernet ") for link in links):
        return "over cables"
    speeds = sorted({float(link.split()[1]) for link in links})
    if len(speeds) == 3:
        return "over home Ethernet"
    return f"over {' and '.join(f'{s:g}' for s in speeds)} Gbit/s Ethernet"


def one_request_title(points, combination, found):
    """The fastest way and its speed; what it is compared with stands in the reading."""
    chain, tensor = of_family(found, "layers", KEY_SPEED), of_family(found, "tensor", KEY_SPEED)
    cables = {}
    for (one, link), v in chain.items():
        if "Wi-Fi" not in link:
            cables.setdefault(one, []).append(v)
    names = {"layers_mlx": "with MLX", "layers_llamacpp": "with llama.cpp"}
    ordered = sorted(cables.items(), key=lambda item: -max(item[1]))
    spans = ", ".join(
        f"{span(v)} tokens/s" + (f" {names[one]}" if len(cables) > 1 else "") for one, v in ordered
    )
    barely = all(max(v) <= 1.05 * min(v) for v in cables.values())
    over_cables = f"Over cables, with {WAY['layers']}: {spans}."
    if barely:
        over_cables = f"A faster cable barely matters with {WAY['layers']}: {spans} over cables."
    details = [over_cables]
    fastest = max(tensor.items(), key=lambda item: item[1], default=None)
    if not fastest or fastest[1] < 1.2 * max(chain.values()):
        title = f"a faster cable barely matters with {WAY['layers']}"
        if not barely:
            title = f"{spans} with {WAY['layers']}"
        if fastest:
            word = "slower on every home link" if fastest[1] <= 0.8 * max(chain.values()) else ""
            title += f"; {WAY['tensor']} is {word or 'about as fast at best'}"
        return title, details + internet_sentence(points, combination)
    (one, link), best = fastest
    ratio = best / max(chain.values())
    upper = uncounted_sync(group_of(combination), link_id(link), "tensor")
    most = "at most " if upper else ""
    what_if = one == "tensor_what_if"
    title = f"{most}{number(best)} tokens/s with {WAY['tensor']} {over(link)}"
    said = f"That is {most}{ratio:.1f} times as fast as the best with {WAY['layers']}"
    wired = [v for values in cables.values() for v in values]
    if what_if and min(wired) >= LIMIT:
        calculated_only = " (calculated)" if found[one, link].get("basis") else ""
        title = (
            f"{span(wired)} tokens/s over cables with llama.cpp as it is today; "
            f"{most}{number(best)} with an assumed quick program and {WAY['tensor']}"
            f"{calculated_only}"
        )
        said = (
            f"With the assumed quick program, {WAY['tensor']} {over(link)} would be "
            f"{most}{ratio:.1f} times as fast as the best with {WAY['layers']}"
        )
    elif what_if:
        title = f"with an assumed quick program, {title}"
    details.insert(0, said + (" with llama.cpp as it is today." if what_if else "."))
    if what_if:
        quick, its = layers_with_quick_program(combination, {x for _, x in found})
        details.insert(
            1,
            f"With the same assumed quick program, {WAY['layers']} would make {number(quick)} "
            f"tokens/s {over(its)} (calculated), and {WAY['tensor']} would be {most}"
            f"{best / quick:.1f} times as fast, not {ratio:.1f}: the rest of that is the program.",
        )
    slow = sum(v < 0.9 * max(chain.values()) for v in tensor.values())
    if slow:
        details.append(
            f"With {WAY['tensor']}, {slow} of {len(tensor)} home links "
            f"{'is' if slow == 1 else 'are'} slower than the best with {WAY['layers']}."
        )
    return title, details + internet_sentence(points, combination)


def speed_title(points, combination, series):
    key = KEY_SPEED
    found = here(points, combination, series, key)
    if combination[1] == ONE:
        title, details = one_request_title(points, combination, found)
        return lead_of(combination) + title, " ".join(details)
    every = of_family(found, "layers", key) | of_family(found, "tensor", key)
    (one, link), best = max(every.items(), key=lambda item: item[1])
    passing = {k: v for k, v in every.items() if v >= LIMIT}
    point = found[one, link]
    wait = f"first token after up to {number(value(point, 'ttft_s'))} s"
    upper = uncounted_sync(group_of(combination), link_id(link), family(one))
    most = "at most " if upper else ""
    fastest = f"{WAY[family(one)]} {over(link)}"
    others = [
        ("with slower devices", "slower_devices"),
        ("at the slow end of the link", "link_low"),
    ]
    waits = [
        f"{number(a['metrics']['ttft_s']['p50'])} s {words}"
        for words, k in others
        for a in point.get("also", [])
        if a["key"] == k and a["metrics"].get("ttft_s")
    ]
    also = f" ({', '.join(waits)})" if waits else ""
    detail = [
        f"With the fastest way here, {fastest}, the last first token comes after "
        f"{number(value(point, 'ttft_s'))} s{also}."
    ]
    exists = {k: v for k, v in passing.items() if k[0] != "tensor_what_if"}
    if one == "tensor_what_if" and exists:
        longest = max(value(found[k], "ttft_s") for k in exists)
        slow = [slower(found[k], key) for k in exists]
        under = ""
        if any(v is not None and v < LIMIT for v in slow):
            under = f", {span([v for v in slow if v is not None])} with slower devices"
        title = (
            f"{span(exists.values())} tokens/s per user {over_links([x for _, x in exists])} "
            f"with llama.cpp as it is today{under}; first token after up to {number(longest)} s"
        )
        detail = [
            f"With an assumed quick program, {fastest} would give {most}{number(best)} tokens/s "
            f"per user, the last first token after {number(value(point, 'ttft_s'))} s{also}."
        ]
        detail += [
            f"With llama.cpp {over(x)} it is just under {LIMIT}, {v:.3f} tokens/s."
            if v >= 0.99 * LIMIT
            else f"With llama.cpp {over(x)} it is {number(v)} tokens/s."
            for (s, x), v in every.items()
            if s != "tensor_what_if" and v < LIMIT
        ]
        return lead_of(combination) + title, " ".join(detail)
    if not passing:
        said = f"no home link gives {LIMIT} tokens/s per user; the best is {most}{number(best)}"
        if best >= 0.99 * LIMIT:
            said = f"about {LIMIT} tokens/s per user at best"
            detail.append(f"The best is {number(best)} tokens/s.")
        title = f"{said}, {wait}{doubts(one, point)}"
    elif len(passing) == 1:
        slow = slower(point, key)
        under = ""
        if slow is not None and slow < LIMIT:
            under = f", {number(slow)} with slower devices"
        title = f"{most}{number(best)} tokens/s per user with {fastest}{under}; {wait}"
        short = below(point, key, LIMIT)
        named = {"slower_devices": "with slower devices", "link_low": "at the slow end of the link"}
        failing = [words for k, words in named.items() if k in short]
        said = f"No other home link passes {LIMIT} tokens/s per user"
        if failing:
            said += f", and this one does not {' or '.join(failing)}"
        detail.append(said + ".")
    else:
        after = "" if upper else " at best"
        title = f"{most}{number(best)} tokens/s per user{after}, {wait}{doubts(one, point)}"
        if len({family(s) for s, _ in passing}) == 1:
            said = f"{WAY[family(one)]} passes {LIMIT} tokens/s per user over {len(passing)} home links"
        else:
            said = f"both ways pass {LIMIT} tokens/s per user over some home links"
        short = [below(found[k], key, LIMIT) for k in passing]
        if any("slower_devices" in s for s in short):
            said += ", but not all of them with slower devices"
        detail.append(said[0].upper() + said[1:] + ".")
    return lead_of(combination) + title, " ".join(detail)


def first_title(points, combination, series):
    key = "ttft_s"
    found = here(points, combination, series, key)
    chain, tensor = of_family(found, "layers", key), of_family(found, "tensor", key)
    if not chain or not tensor:
        values = [*chain.values(), *tensor.values()]
        return lead_of(combination) + f"the first token comes after {span(values)} s", ""
    # Each link of the split against the chain on the same link. Where a link has no chain to
    # compare with, all of them go against the best chain, and the title says so.
    on_link = {x: min(v for (_, y), v in chain.items() if y == x) for _, x in chain}
    best = min(chain, key=chain.get)[1]
    same = all(link in on_link for _, link in tensor)
    against = {link: on_link[link if same else best] for _, link in tensor}
    than = "" if same else f" than the best with {WAY['layers']} ({over(best)})"
    sooner = [link for (_, link), v in tensor.items() if v < 0.9 * against[link]]
    later = [link for (_, link), v in tensor.items() if v > 1.1 * against[link]]
    # The same chain in the grouping that the bars do not show, where it is sooner.
    soonest = {
        (one, link): min(
            (
                (o["metrics"][key]["p50"], o["label"])
                for o in [{**p, "label": None}, *p.get("other_settings", [])]
            ),
            key=lambda pair: pair[0],
        )
        for (one, link), p in found.items()
        if family(one) == "layers"
    }
    grouped, other_grouping = min(soonest.values(), key=lambda pair: pair[0])
    turns = sooner and other_grouping and min(tensor.values()) >= grouped
    (one, link), least = min((chain | tensor).items(), key=lambda item: item[1])
    guess = " (assumed program)" if any(s == "tensor_what_if" for s, _ in tensor) else ""
    if turns:
        text = (
            f"which way gives the first token sooner depends on how the requests are grouped{guess}"
        )
    elif 0.9 <= min(tensor.values()) / min(chain.values()) <= 1.1:
        text = f"first token after about the same time either way, {number(least)} s at best{guess}"
    else:
        text = f"first token after {number(least)} s at best, with {WAY[family(one)]} {over(link)}"
    if turns:
        detail = [
            "With the grouping of the bars, which gives each user more speed, the soonest first "
            f"token comes after {number(min(tensor.values()))} s with {WAY['tensor']} and "
            f"{number(min(chain.values()))} s with {WAY['layers']}. With {WAY['layers']} as "
            f"{other_grouping} instead, it comes after {number(grouped)} s, sooner than with "
            f"{WAY['tensor']}."
        ]
    else:
        detail = [
            f"Soonest first token: {number(min(tensor.values()))} s with {WAY['tensor']}, "
            f"{number(min(chain.values()))} s with {WAY['layers']}."
        ]
        if sooner and len(sooner) == len(tensor):
            detail.append(f"{WAY['tensor'].capitalize()} is sooner{than} on every home link.")
        elif sooner:
            where = (
                " and ".join(over(x) for x in sooner)
                if len(sooner) <= 2
                else f"over {len(sooner)} of its {len(tensor)} home links"
            )
            detail.append(f"{WAY['tensor'].capitalize()} is sooner{than} only {where}.")
    if later:
        many = "every" if len(later) == len(tensor) else f"{len(later)} of {len(tensor)}"
        links = "home link" if many == "every" else "home links"
        detail.append(
            f"Over {many} {links}, {WAY['tensor']} waits longer{than if not sooner else ''}."
        )
    return lead_of(combination) + text, " ".join(detail)


def total_title(points, combination, series):
    key = "run_tokens_per_s"
    found = here(points, combination, series, key)
    values = {k: value(p, key) for k, p in found.items()}
    (one, link), best = max(values.items(), key=lambda item: item[1])
    title = f"up to {number(best)} tokens/s in total, with {WAY[family(one)]}" + doubts(
        one, found[one, link]
    )
    detail = f"Highest: {WAY[family(one)]} {over(link)}."
    other = [v for (s, _), v in values.items() if family(s) != family(one)]
    if other:
        detail += f" The other way reaches {number(max(other))} tokens/s."
    return lead_of(combination) + title, detail


def cheapest_api():
    return five.price_lines()[0]["y"], five.price_lines()[1]["y"]


def today_first(found, key):
    """The points a title speaks of, those of programs that exist wherever there are any, and
    (value, link, point) of an assumed program where that would be cheaper."""
    exists = today(found)
    (series, link), point = min(found.items(), key=lambda item: value(item[1], key))
    if series != "tensor_what_if" or not exists:
        return found, None
    return exists, (value(point, key), link, point)


def beside_assumed(found):
    """Whether the points of one setting hold an assumed program besides today's."""
    return len(today(found)) < len(found)


def electricity_title(points, combination, series):
    key = "usd_per_million_tokens_whole_run"
    found = here(points, combination, series, key)
    chain = [p for k, p in found.items() if family(k[0]) == "layers"]
    tensor = {k: value(p, key) for k, p in found.items() if family(k[0]) == "tensor"}
    if not chain or not tensor:
        values = [value(p, key) for p in found.values()]
        return lead_of(combination) + f"{span(values)} USD per million answer tokens", ""
    exists, assumed = today_first(found, key)
    (best, where), lowest = min(
        ((k, value(p, key)) for k, p in exists.items()), key=lambda item: item[1]
    )
    named = f"electricity {lowest:.3f} USD per million answer tokens"
    if assumed:
        least, link, point = assumed
        saved = 1 - least / lowest
        less = "about as much" if saved <= 0.1 else f"{saved:.0%} less"
        detail = (
            f"Best way of today: {WAY[family(best)]} {over(where)}. With an assumed quick "
            f"program, {WAY['tensor']} {over(link)} would need {least:.3f} USD, "
            f"{less} than that."
        )
        text = f"{named} with llama.cpp as it is today{doubts(best, exists[best, where])}"
        return lead_of(combination) + text, detail
    fastest = max(chain, key=lambda p: value(p, "user_tokens_per_s"))
    (one, link), least = min(tensor.items(), key=lambda item: item[1])
    change = least / value(fastest, key) - 1
    if change >= 1:
        how = f"{change + 1:.1f} times the electricity of"
    elif abs(change) <= 0.1:
        how = "about as much electricity as"
    else:
        how = f"{abs(change):.0%} {'less' if change < 0 else 'more'} electricity than"
    title = f"{named} at best, with {WAY[family(best)]}{doubts(best, found[best, where])}"
    detail = (
        f"At best, {WAY['tensor']} needs {how} the fastest way with {WAY['layers']}: "
        f"{least:.3f} USD {over(link)} against "
        f"{value(fastest, key):.3f} USD."
    )
    return lead_of(combination) + title, detail


def requests_of(point):
    groups, batch = point["_load"]
    return groups * batch


def slower(point, key):
    """``key`` of a point with slower devices, or None."""
    for other in point.get("also", []):
        if other["key"] == "slower_devices" and other["metrics"].get(key):
            return other["metrics"][key]["p50"]
    return None


def cost_case(point, key):
    """ "0.52 USD, below both API prices; with slower devices 0.76 USD, ..."."""
    text = f"{value(point, key):.2f} USD, {against_api(value(point, key))}"
    slow = slower(point, key)
    if slow is not None:
        text += f"; with slower devices {slow:.2f} USD, {against_api(slow)}"
    return text


def cheapest_way(found, key):
    """(value, way, link, series, point) of the cheapest, and how many times as much the other
    way costs at best."""
    ways = two_cheapest(found, key)
    least, name, link = ways[0]
    one, point = next(
        (s, p)
        for (s, x), p in found.items()
        if family(s) == name and x == link and value(p, key) == least
    )
    return (least, name, link, one, point), ways[1][0] / least if len(ways) > 1 else None


def slower_beside_api(point, key):
    """What a title adds where slower devices put a figure on another side of the API prices."""
    slow = slower(point, key)
    if slow is None or against_api(slow) == against_api(value(point, key)):
        return ""
    return f", {slow:.2f} with slower devices"


def other_load_sentence(points, combination, key):
    """What the same setting costs with the other number of requests at once."""
    found = here(points, combination, list(SERIES), key)
    if not found:
        return None
    exists, assumed = today_first(found, key)
    point = min(exists.values(), key=lambda p: value(p, key))
    speed = number(value(point, "user_tokens_per_s"))
    if not assumed:
        return (
            f"With {requests_of(point)} requests at once, where each user gets {speed} "
            f"tokens/s: {cost_case(point, key)}."
        )
    quick = assumed[2]
    as_well = (
        "" if requests_of(quick) == requests_of(point) else f" and {requests_of(quick)} requests"
    )
    return (
        f"With {requests_of(point)} requests at once, llama.cpp as it is today gives each user "
        f"{speed} tokens/s: {cost_case(point, key)}. With an assumed quick program{as_well}"
        f"{doubts('', quick)}, each user would get {number(value(quick, 'user_tokens_per_s'))} "
        f"tokens/s: {cost_case(quick, key)}."
    )


def cost_title(years):
    key = f"usd_per_million_tokens_total_{years}y"

    def title(points, combination, series):
        group, load = combination
        every = here(points, combination, series, key)
        found, assumed = today_first(every, key)
        (least, name, link, one, point), ratio = cheapest_way(found, key)
        named = {ONE: "one request", MANY: "36 requests", MOST: "highest load"}[load]
        lead = f"{short_name(group)}, {named}, used for {years} years: {least:.2f} USD per million "
        if beside_assumed(every):
            text = (
                f"{lead}answer tokens with llama.cpp as it is today{doubts(one, point)}, "
                f"{against_api(least)}{slower_beside_api(point, key)}"
            )
            detail = [f"Best way of today: {WAY[name]} {over(link)}."]
            if assumed:
                detail.append(
                    f"With an assumed quick program, {WAY['tensor']} {over(assumed[1])} would "
                    f"cost {assumed[0]:.2f} USD, {against_api(assumed[0])}."
                )
        else:
            text = f"{lead}answer tokens at best{doubts(one, point)}, {against_api(least)}"
            detail = [f"Best way: {WAY[name]} {over(link)}."]
        if ratio:
            much = "about as much" if ratio < 1.05 else f"{ratio:.1f} times as much"
            detail.append(f"The other way costs {much} at best.")
        slow = slower(point, key)
        if slow is not None:
            detail.append(f"With slower devices: {slow:.2f} USD, {against_api(slow)}.")
        # What the figure depends on besides the link: the years of use and the load.
        for other in five.YEARS:
            if other == years:
                continue
            its = f"usd_per_million_tokens_total_{other}y"
            every = here(points, combination, list(SERIES), its)
            if every:
                best = min(today_first(every, its)[0].values(), key=lambda p: value(p, its))
                detail.append(f"With {other} years of use: {cost_case(best, its)}.")
        busier = other_load_sentence(points, (group, MANY if load == MOST else MOST), key)
        if busier:
            detail.append(busier)
        detail.append(
            "All figures assume that the computers are used day and night with that many "
            "requests at once."
        )
        return text, " ".join(detail)

    return title


def hardware_title(points, combination, series):
    key = "hardware_usd_per_million_tokens_3y"
    every = here(points, combination, series, key)
    found, assumed = today_first(every, key)
    (least, name, link, one, point), ratio = cheapest_way(found, key)
    start = f"computers and links alone cost {least:.2f} USD per million answer tokens"
    if beside_assumed(every):
        title = (
            f"{start} with llama.cpp as it is today{doubts(one, point)}, {against_api(least)}"
            f"{slower_beside_api(point, key)}"
        )
        detail = f"Best way of today: {WAY[name]} {over(link)}."
        if assumed:
            detail += (
                f" With an assumed quick program, {WAY['tensor']} {over(assumed[1])} would cost "
                f"{assumed[0]:.2f} USD, {against_api(assumed[0])}."
            )
    else:
        title = f"{start} at best{doubts(one, point)}, {against_api(least)}"
        detail = f"Best way: {WAY[name]} {over(link)}."
    if ratio:
        much = "about as much" if ratio < 1.05 else f"{ratio:.1f} times as much"
        detail += f" The other way costs {much} at best."
    return lead_of(combination) + title, detail


def links_title(points, combination, series):
    values = [value(p, "link_usd") for p in here(points, combination, series, "link_usd").values()]
    (group,) = [g for g in H.GROUPS if label(g) == combination[0]]
    share = max(values) / price_of_computers(group)
    return (
        f"{short_name(combination[0])}: joining the computers costs up to {max(values):.0f} USD, "
        f"{share:.0%} of their price"
    )


def time_title(points, combination, series):
    found = here(points, combination, series, "tpot_s")
    verdicts, shown = [], []

    def computing(point):
        return 100 * point["breakdown"]["compute_s"] / sum(point["breakdown"].values())

    for name in WAY:
        shares = [
            computing(p) for k, p in found.items() if family(k[0]) == name and p.get("breakdown")
        ]
        if not shares:
            continue
        low, high = f"{min(shares):.0f}", f"{max(shares):.0f}"
        shown.append(f"{low if low == high else f'{low} to {high}'}% with {WAY[name]}")
        if min(shares) >= 50:
            verdicts.append(f"most of a token's time is computing with {WAY[name]}")
        elif max(shares) < 50:
            verdicts.append(f"most of a token's time is not computing with {WAY[name]}")
        else:
            verdicts.append(f"with {WAY[name]} it depends on the link")
    # The title speaks of the home links; the chart also shows the internet, so its share is told.
    programs = {"layers_mlx": " (MLX)", "layers_llamacpp": " (llama.cpp)"}
    away = [
        f"{computing(p):.0f}% with {WAY[family(p['series'])]}{programs.get(p['series'], '')}"
        for p in points
        if (p["x"]["computers"], p["x"]["requests"]) == combination
        and p["x"]["link"] == NAMES["internet"]
        and p["series"] in series
        and p.get("breakdown")
    ]
    detail = f"Share of each token's time spent computing over home links: {', '.join(shown)}."
    if away:
        detail += f" Over the internet at 30 ms, which is not a home link: {'; '.join(away)}."
    return lead_of(combination) + "over home links, " + "; ".join(verdicts), detail


def combinations(points, loads, groups=tuple(H.GROUPS), first=None):
    """(computers, requests) with their series; an empty list where nothing was studied."""
    out = {}
    for group in groups:
        for load in loads:
            key = (label(group), load)
            found = {
                p["series"] for p in points if (p["x"]["computers"], p["x"]["requests"]) == key
            }
            out[key] = [s for s in SERIES if s in found]
    return out


ONLY_ONE = (
    "Not studied: four RTX desktops hold part of this model in main memory, and only one "
    "request at a time was worked out for them."
)


def grouping_sentence(points, combination):
    """How the requests of one setting are grouped, for each way of sharing."""
    found = [p for p in points if (p["x"]["computers"], p["x"]["requests"]) == combination]
    parts = []
    for name in WAY:
        loads = {}
        for p in found:
            if family(p["series"]) == name:
                groups, batch = p["_load"]
                text = grouping({"groups": groups, "batch": batch})
                loads.setdefault(p["x"]["link"] == NAMES["internet"], {})[text] = None
        home = " or ".join(loads.get(False, {}))
        if not home:
            continue
        away = " or ".join(loads.get(True, {}))
        if away and away != home:
            home += f" ({away} over the internet)"
        parts.append(f"{WAY[name]}, as {home}")
    return f" How the requests run: with {'; with '.join(parts)}." if parts else ""


def reading_of(points, combination, key, reading):
    """The chart's reading, with what only this setting needs to be told."""
    found = [p for p in points if (p["x"]["computers"], p["x"]["requests"]) == combination]
    if key.startswith("usd_per") and any(key not in p["metrics"] for p in found):
        reading += " Some points that are only calculated have no figure here."
    if key == "usd_per_million_tokens_whole_run" and combination == (label(MAC), MANY):
        reading += (
            " With every layer on all computers, one batch reads the weights once per step for "
            "all 36 requests; with some layers on each computer, several batches are needed to "
            "keep all computers busy, and the weights are read once for each batch."
        )
    split = any(family(p["series"]) == "tensor" for p in found)
    if split and key == KEY_SPEED and combination[1] == ONE:
        if combination[0] == label(MAC):
            reading += " The delay over Thunderbolt 5 used as a network is assumed."
    elif key not in ("link_usd", "tpot_s") and any(p["series"] == "tensor_what_if" for p in found):
        reading += (
            f" The way with {WAY['tensor']} is given the assumed quick program, the other "
            "way llama.cpp as it is today, so a part of the difference between them is the "
            "program."
        )
    missing = any(p.get("note", "").endswith(UPPER_LIMIT) for p in found)
    if missing and key not in ("link_usd", "tpot_s"):
        reading += (
            f" With {WAY['tensor']} over the 100 Gbit/s cards, speeds are upper limits and "
            "times and costs lower limits: the time to synchronize graphics card and main "
            "memory for every sum was not found and is not counted."
        )
    # The charts of cost name the batches beside their bars and have much else to say.
    if combination[1] != ONE and not key.startswith("usd_per_million_tokens_total"):
        reading += grouping_sentence(points, combination)
    return reading


def marked(title, points, combination, series):
    """Says in a title which way it names rests on a calculation alone or on a program that
    does not exist."""
    calculated_only = {}
    for p in points:
        if (p["x"]["computers"], p["x"]["requests"]) == combination:
            phrase = f"{WAY[family(p['series'])]} {over(p['x']['link'])}"
            calculated_only[phrase] = calculated_only.get(phrase, True) and (
                p.get("basis") == "calculated"
            )
    for phrase, only in calculated_only.items():
        if only:
            title = title.replace(phrase, f"{phrase} (calculated)")
    if "tensor_what_if" in series and "assumed" not in title:
        title = title.replace(WAY["tensor"], f"{WAY['tensor']} (assumed program)", 1)
    return title


def chart(cid, kind, title, key, points, combos, reading, say, **more):
    """A chart with one setting, or with several that the reader switches between."""
    out = {
        "id": cid,
        "kind": kind,
        "title": title,
        "reading": reading,
        "x": "link",
        "x_scale": "category",
        "y": None,
        "y_scale": "linear",
        "where": {},
        "series": None,
        **more,
    }
    if kind != "breakdown":
        out["metric"] = key
    choices = []
    for (group, load), series in combos.items():
        choice = {"where": {"computers": group, "requests": load}}
        if series:
            said = lead_of((group, load)) + "no figure, these values are only calculated", ""
            if here(points, (group, load), series, key):
                said = say(points, (group, load), series)
            # One sentence with the result as the title, the details under it.
            verdict, detail = said if isinstance(said, tuple) else (said, "")
            under = reading_of(points, (group, load), key, reading)
            if detail:
                under += " " + marked(detail, points, (group, load), series)
            choice |= {
                "title": marked(verdict, points, (group, load), series),
                "reading": under,
                "series": series,
            }
        else:
            choice["missing"] = ONLY_ONE
        choices.append(choice)
    if len(choices) == 1:
        (only,) = choices
        out |= {k: only[k] for k in ("where", "title", "reading", "series")}
    else:
        out["choose"] = choices
    return out


def data_center_lines():
    model, gpu, gpus = five.CENTER
    times = [
        r["median_time_between_tokens_ms"]
        for r in U.SOURCES["data_center"]
        if (r["model"], r.get("gpu"), r.get("gpus")) == (model, gpu, gpus)
        and "median_time_between_tokens_ms" in r
        and "J_per_output_token" in r
    ]
    note = (
        "Published median time between tokens of this model on 2 x B200 with many users, "
        "turned into tokens per second. Not simulated."
    )
    return [
        {"y": round(1000 / t), "label": f"Data center, {which} measured load", "note": note}
        for t, which in ((max(times), "highest"), (min(times), "lowest"))
    ]


def with_margin(lines):
    """Names the reference lines so that nobody takes a price for a cost."""
    for line in lines:
        line["label"] += ", includes hardware and profit"
    return lines


def total_price_lines():
    lines = with_margin(five.price_lines())
    for line in lines:
        line["note"] = line["note"].split(" A price covers")[0] + (
            " A price covers hardware, electricity and margin; the points are electricity and "
            "the price of computers and links, without rooms, work or profit."
        )
    return lines


def charts(points):
    every = combinations(points, LOADS)
    many = combinations(points, (MANY, MOST))
    ones = combinations(points, (ONE,))
    higher = "Higher is better."
    center = data_center_lines()

    def line(cid, title, key, combos, reading, say, lines=None):
        more = {"reference_lines": lines} if lines else {}
        return chart(cid, "line", title, key, points, combos, reading, say, **more)

    out = [
        line(
            "speed-one",
            "One request: speed by link",
            "user_tokens_per_s",
            ones,
            higher,
            speed_title,
        ),
        line(
            "speed-many",
            "Many requests at once: speed per user by link",
            "user_tokens_per_s",
            many,
            higher,
            speed_title,
            center,
        ),
        line(
            "electricity",
            "Electricity per million answer tokens by link",
            "usd_per_million_tokens_whole_run",
            many,
            "Lower is better. Electricity only, prompts included. It is not to be set against "
            "a price of the API, which also pays for hardware and profit: see the charts of "
            "electricity and hardware.",
            electricity_title,
        ),
        *(
            line(
                f"cost-{years}y",
                f"Electricity and hardware per million answer tokens, {years} years of use",
                f"usd_per_million_tokens_total_{years}y",
                many,
                f"Lower is better. Electricity plus computers and links used day and night for "
                f"{years} years.",
                cost_title(years),
                total_price_lines(),
            )
            for years in five.YEARS
        ),
        line(
            "first",
            "Longest wait for a first token by link",
            "ttft_s",
            every,
            "Lower is better. In the titles, one way counts as sooner or later only where the "
            "difference is more than 10 percent; closer than that is about the same.",
            first_title,
        ),
        line(
            "total",
            "Total speed of many requests by link",
            "run_tokens_per_s",
            many,
            "Higher is better. From the arrival of all prompts to the last token.",
            total_title,
        ),
        line(
            "hardware",
            "Hardware cost per million answer tokens by link",
            "hardware_usd_per_million_tokens_3y",
            many,
            "Lower is better. Computers and links bought for 3 years, used day and night.",
            hardware_title,
            with_margin(five.price_lines(True)),
        ),
        line(
            "links-price",
            "What the cables, cards and switch cost",
            "link_usd",
            ones,
            "Lower is better. Beyond what the computers come with.",
            links_title,
        ),
        chart(
            "time",
            "breakdown",
            "Where a token's time goes, by link",
            "tpot_s",
            points,
            {k: v for k, v in ones.items() if v},
            "One request.",
            time_title,
        ),
    ]
    out.append(
        {
            "id": "map",
            "kind": "map",
            "title": "Which way to share is faster, by delay and data rate",
            "reading": "Calculated with a formula, not simulated.",
            "x": "",
            "y": None,
            "x_scale": "linear",
            "y_scale": "linear",
            "where": {},
            "series": ["layers_mlx", "tensor_mlx"],
        }
    )
    pilot.add_maps(out, None)
    return out


def series_entries(points):
    used = {p["series"] for p in points}
    out = []
    for key, (text, role, devices, definition) in SERIES.items():
        if key not in used:
            continue
        entry = {
            "key": key,
            "label": text,
            "role": role,
            "baseline_id": None,
            "devices": devices,
            "definition": definition,
        }
        if key.startswith("layers_llamacpp"):
            entry["like"] = "layers_mlx"
        if key == "tensor_what_if":
            entry |= {"like": "tensor_mlx", "assumed": ASSUMED}
        out.append(entry)
    return out


ASSUMPTIONS = [
    *pilot.ASSUMPTIONS,
    "Many requests all arrive at once, each with 1000 prompt tokens and 500 answer tokens.",
    "Electricity: each computer draws its idle power and, while it computes, up to its power "
    "under load. Switches, network cards and routers are not counted.",
    "Slower devices: every part of a computer that computes is 1.5 times as slow (graphics "
    "card and, where experts are computed there, processor and main memory), and reading a "
    "prompt takes as many times longer as published runs took than calculated: "
    f"{theory.U.SLOW[theory.U.PRO][1]} times on a Mac mini, "
    f"{theory.U.SLOW[theory.U.R4090][1]} times on RTX desktops and "
    f"{theory.U.SLOW[theory.U.STRIX][1]} times on Strix Halo. The factor for RTX desktops was "
    "measured with the model on the card only; using it where experts stay in main memory is "
    "assumed.",
    "With 275 requests a Mac mini holds 90 to 94 percent of the 56 GiB assumed to be usable. "
    "macOS gives the graphics unit about 48 GiB by default, so this limit has to be raised.",
    "Assumed prices, not checked on a shop page: Ethernet, USB4 and 100 Gbit/s cables, the "
    "switches of 1 and 2.5 Gbit/s and the 100 Gbit/s switch with 8 ports.",
    "The prices of the computers are marked as assumed on the devices page. The 2,699 USD of "
    "a Mac mini is Apple's store price as another page reports it, read from search "
    "summaries.",
    "The API prices and the data-center figures are for the model in 8 bits; our runs use "
    "the 4-bit file.",
    "With 36 requests and some layers on each computer, the computers of a home run them "
    "either as 9 batches of 4 or in fewer, larger batches, whichever is faster for each user; "
    "the bar names it.",
]
LIMITATIONS = [
    "No failures, no computers joining or leaving, no heat or power limits, no other traffic "
    "on the links.",
    "The delays of a link are constant, except in the runs with Wi-Fi at random.",
    "Eight computers that all work on every layer are calculated only: the simulator cannot "
    "divide 4 sets of keys and values over eight.",
    "Loads are fixed: all requests arrive at once, none joins a running batch.",
    "MLX is given llama.cpp's speeds on each computer; none was measured with MLX. The "
    "comparison of the two ways rests on MLX delays measured on other Macs.",
    "The largest loads keep their grouping: by the formula other groups change the speed by 3 "
    "to 5% and the electricity by about 10% on the Macs.",
    "Eight RTX desktops keep 9 groups of 4 with 36 requests: by the formula 18 groups of 2 "
    "would give eight RTX 4090 over 10 Gbit/s about 11.4 instead of 9.4 tokens/s per user, "
    "with 11% more electricity.",
]


def model_size():
    """The size of the model, and why the page of a run can show more."""
    model, gib = theory.QWEN, 2**30
    kept = 3 * (model.output_bytes + model.embedding_bytes)  # by the other three of four
    return (
        f"{model.total_bytes() / gib:.1f} GiB; a run with every layer on 4 computers shows "
        f"{(model.total_bytes() + kept) / gib:.2f} GiB, because each keeps the input table and "
        "the output layer whole"
    )


def build(records, provenance, status, note=None):
    rows = run_home.locked_rows()
    points, predictions = make_points(rows, records)
    facts = [
        real_studies.fact("Model", "Qwen3-235B-A22B, 4-bit (Q4_K_M)"),
        real_studies.fact("Size of the model", model_size()),
        real_studies.fact("One request: prompt", H.ONE_PROMPT, "tokens"),
        real_studies.fact("Many requests: prompt and answer", "1000 and 500", "tokens"),
        real_studies.fact("Price of electricity", U.PRICES_USD_PER_KWH["residential"], "USD/kWh"),
        *fit_notes(rows, records),
    ]
    compared = composed_check(records)
    if compared:
        worst = max(abs(v) for c in compared.values() for v in c.values())
        facts.append(
            found_by_run(
                "Values put together from two runs against whole runs",
                f"within {max(worst, 0.001):.1%}",
                f"Compared with {len(compared)} whole runs, {'; '.join(compared)}: time of the "
                "run, speed per user and wait for the first token.",
            )
        )
    planned = [s for stage in (1, 2) for s in run_home.settings(stage)]
    done = [records.found[H.name_of(s)] for s in planned if H.name_of(s) in records.found]
    checks = [r for r in done if r["setting"]["kind"] == "fit"]
    given = [r for r in done if r["setting"]["kind"] != "fit"]
    unfinished = sum(r["status"] != "SUCCESS" for r in given)
    blocked = sum(r["status"] != "SUCCESS" for r in checks)
    facts.append(
        found_by_run(
            "Runs that did not finish",
            f"{unfinished} of {len(given)}",
            f"Not counted: {len(checks)} trial steps on the memory, which read a 1499-token "
            f"prompt at once, as no setting does; {blocked} of them did not fit.",
        )
    )
    groups = [H.GROUPS[g][0] for g in H.GROUPS]
    out = {
        "schema_version": 1,
        "id": STUDY,
        "status": status,
        "status_note": note,
        "title": "Computers in one home: how much the link between them matters",
        "question": "How much does the link between the computers change what sharing a model "
        "can do?",
        "question_ids": ["R6"],
        "synthetic_hardware": False,
        "sample_unit": "one deterministic run per setting, or two for a value put together",
        "variables": [
            {"key": "computers", "label": "Computers", "unit": ""},
            {"key": "requests", "label": "Requests at once", "unit": ""},
            {
                "key": "link",
                "label": "Link between the computers",
                "unit": "",
                "definition": "One link of experiments/link_sources.json, the same between "
                "all computers.",
            },
        ],
        "metrics": metrics(points),
        "series": series_entries(points),
        "primary_baseline": "layers_mlx",
        "thresholds": pilot.THRESHOLDS,
        "threshold_statistic": "p95",
        "fixed": facts,
        "assumptions": ASSUMPTIONS,
        "limitations": LIMITATIONS,
        "breakdown_components": pilot.COMPONENTS,
        "breakdown_of": "mean",
        "charts": charts(points),
        "gaps": gaps_of(points),
        "links": [link for link in LINK_ORDER if any(r["link"] == link for r in rows)],
        "hardware_basis": real_studies.basis([H.M.MACHINES[t][0] for t in groups]),
        "provenance": provenance | ({"composed_check": compared} if compared else {}),
        "points": points,
        "predictions": predictions,
    }
    for point in points:
        del point["_load"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=run_home.ROOT / "runs")
    parser.add_argument("--results-dir", type=Path, default=run_home.ROOT / "experiments/results")
    args = parser.parse_args()
    records = Records(args.runs_dir / "studies" / STUDY / "records")
    planned = [s for stage in (1, 2) for s in run_home.settings(stage)]
    done = [records.found[H.name_of(s)] for s in planned if H.name_of(s) in records.found]
    if not done:
        raise SystemExit("no records yet: run experiments/run_home.py first")
    hashes = sorted({r["source_sha256"] for r in done})
    dirty = len(hashes) != 1 or any(r["source_dirty"] for r in done)
    waiting = len(planned) - len(done)
    status, note = "final", None
    if waiting or dirty:
        status = "pilot"
        note = (
            f"{waiting} runs are still to come; their points are calculated."
            if waiting
            else "Made from code that was not committed."
        )
    provenance = {
        "command": "uv run python experiments/run_home.py --stage 1, then --stage 2, then "
        "uv run python experiments/home_full_study.py",
        "source_revision": sorted({r["source_revision"] for r in done})[0],
        "source_sha256": hashes[0],
        "source_dirty": dirty,
        "records": len(done),
    }
    study = build(records, provenance, status, note)
    target = args.results_dir / STUDY / "study.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(study, indent=1) + "\n")
    write_index(args.results_dir.resolve())
    print(f"{target}: {len(study['points'])} points, {len(study['gaps'])} gaps, {status}")
    print("composed against whole:", study["provenance"].get("composed_check"))


if __name__ == "__main__":
    main()
