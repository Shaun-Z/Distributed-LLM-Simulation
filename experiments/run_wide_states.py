"""Runs with hidden states sent in 32 bits instead of 16 (R2 and R5).

The models keep activations in 16 bits, so every hidden state that crosses the network is 16
bits per element; llama.cpp computes in 32 bits by default and sends them that wide. These
runs change that one thing (the bytes of each transfer between the stages, see
``experiments.workloads.wide_hidden_states``) and nothing else: weights, KV cache, kernels,
devices and network stay as they are. Everything goes to runs/studies/wide-states.

    uv run python experiments/run_wide_states.py r5 --jobs 8
    uv run python experiments/run_wide_states.py r2 --jobs 16 --pair 2x4090 --output 256
    uv run python experiments/run_wide_states.py table      # 16 against 32 bits, from the records

``r5`` repeats the runs of R5 that the answer rests on with hidden_bits 32; the settings come
from the records of runs/studies/r5-many-users. ``r2`` searches the load of a pair of desktops
again at each limit on the number of requests, for 16 and for 32 bits, on the same grid of
batch sizes and numbers of batches, so that neither side has the better search. ``loads``
writes the best loads and their neighbours to experiments/wide_states_loads.json, which
experiments/run_study.py r2-wide-states simulates for the page. ``r5page`` writes the small page
results/r5-wide-states/study.json from the saved records; ``check`` compares the page of R2
with r2-many-requests and with the search table.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distributed_llm_simulation import Lowerer, Simulator  # noqa: E402
from distributed_llm_simulation.application import run_experiment  # noqa: E402
from experiments import many_users as U  # noqa: E402
from experiments import real_studies as RS  # noqa: E402
from experiments import studies  # noqa: E402
from experiments.run_many_users import source_hash  # noqa: E402
from experiments.run_study import execute  # noqa: E402
from experiments.scenarios import pool_ids  # noqa: E402

STUDY = "wide-states"
R5_STUDY = "r5-many-users"
# The runs of R5 behind the answer: Mac mini at 30 ms, and desktops in one room.
R5_RUNS = (
    "4xm5pro-d30-u100-c1500-g9-b4-t500-p1000-shared",
    "4xm5pro-d30-u100-c1500-g5-b55-t500-p1000-shared",
    "8x4090-d0.2-u1000-c1500-g11-b13-t500-p1000-inturn",
    "8x5090-d0.2-u1000-c1500-g12-b26-t500-p1000-inturn",
)
WHOLE = ("4xm5pro-d30-u100-c1500-g9-b4-t500-p1000-shared",)  # also written with all files
COMMAND = "uv run python experiments/run_wide_states.py"
LIMITS = (2, 8, 16, 32, 64, 128)  # most requests on the two computers together, as in R2
BATCHES = (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 32)
GROUPS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16)


def folder(runs_dir):
    return runs_dir / "studies" / STUDY


def simulate_r5(task):
    """One run of R5 with the hidden states widened: the record, and the whole run if wanted."""
    setting, runs_dir, whole = task
    name = U.name_of(setting)
    started = time.monotonic()
    hardware, workload, plan, devices = U.build(setting)
    execution = Lowerer(hardware).compile(workload, plan)
    if whole:
        output = folder(runs_dir) / "full" / name
        result = run_experiment(hardware, workload, plan, U.config(), output, overwrite=True)
    else:
        result = Simulator(hardware, config=U.config()).run(execution)
    record = {"status": result.status}
    record["peak_memory_share"] = max(
        result.metrics["peak_memory_bytes"][pool_ids(i, d)[0]] / d.device_class.usable_memory_bytes
        for i, d in enumerate(devices)
    )
    if result.status == "SUCCESS":
        record |= U.measure_prompt(setting, result, execution, plan)
        record["limited_by"] = U.limited_by(setting, record)
    else:
        record["failure_reason"] = result.failure_reason
    record["digests"] = {
        "hardware": hardware.digest(),
        "workload": workload.digest(),
        "placement": plan.digest(),
    }
    record["simulation_elapsed_s"] = time.monotonic() - started
    record |= {"setting": setting, "source_sha256": source_hash(), "seed": 0}
    if whole:
        record["run_dir"] = f"studies/{STUDY}/full/{name}"
    target = folder(runs_dir) / "records" / f"{name}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=1) + "\n")
    return name, record


def r5(args):
    runs_dir = args.runs_dir.resolve()
    settings = []
    for name in R5_RUNS:
        for slow in ("", "-slow"):  # the devices as calibrated, and as slow as published
            records = runs_dir / "studies" / R5_STUDY / "records"
            old = json.loads((records / f"{name}{slow}.json").read_text())
            if (folder(runs_dir) / "records" / f"{name}-w32{slow}.json").exists():
                continue  # made before; remove the file to make it again
            whole = name in WHOLE
            settings.append((old["setting"] | {"hidden_bits": 32}, runs_dir, whole))
    settings.sort(key=lambda t: -t[0]["computers"] * t[0]["groups"] ** 2 * t[0]["tail"])
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(simulate_r5, t) for t in settings]
        for future in as_completed(futures):
            name, record = future.result()
            print(
                f"{name}: {record['status']} user {record.get('user_tokens_per_s', 0):.3f} "
                f"first {record.get('ttft_s', 0):.1f} s total {record.get('run_tokens_per_s', 0):.2f}"
                f" USD {record.get('usd_per_million_tokens_whole_run', 0):.3f}",
                flush=True,
            )


def r2_point(tag, delay_ms, output, batch, groups, bits):
    """One load of a pair of desktops sharing the model, as the points of R2 are made."""
    devices, layers = RS.staged(RS.group(tag, delay_ms))
    workload = {**RS.LOAD_WORKLOAD, "decode_steps": output - 1}
    if bits != 16:
        workload["hidden_bits"] = bits
    name = f"share-{tag}-{delay_ms:g}ms-o{output}-b{batch}-g{groups}-w{bits}"
    made = studies.loaded(
        f"load_{tag}",
        name,
        {
            "one_way_latency_ms": delay_ms,
            "batch_size": batch,
            "concurrent_requests": batch * groups,
        },
        devices,
        batch,
        groups,
        mode="pipeline",
        fused=True,
        workload=workload,
    )
    made["layers"] = layers
    made["way"] = "pipeline across the machines"
    made["drop_trace"] = True  # the figures and the command stay; --only makes it whole
    return made


def r2_run(task):
    point, runs_dir = task
    try:
        return execute((STUDY, point, 0, runs_dir))
    except ValueError as error:
        # Short answers at a large load: the first request is done before the last one has its
        # first token, so no speed is defined. Such a load is not inside any limit.
        load = point["load"]
        return {
            "status": "NO_WINDOW",
            "failure_reason": str(error),
            "batch_size": load["batch"],
            "requests_in_flight": load["requests"],
            "output_tokens": point["workload"]["decode_steps"] + 1,
            "_wall_s": 0.0,
        }


TOLERABLE = next(t for t in studies.THRESHOLDS if t["id"] == "tolerable")
COARSE_BATCH = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16)
COARSE_GROUPS = (1, 2, 3, 4, 5, 6, 8, 10)
COARSE_MOST = 96  # requests in the first grid; larger loads only where a best lies near them


def inside(record):
    """Whether a run is successful and inside the tolerable limits."""
    return record["status"] == "SUCCESS" and all(
        record[limit["metric"]] <= limit["max"] for limit in TOLERABLE["limits"]
    )


def search_folder(runs_dir):
    return folder(runs_dir) / "records"


def neighbours(batch, groups):
    """The loads next to this one: one step in either number, or two for large batches."""
    step = 2 if batch >= 20 else 1
    return {
        (b, g)
        for b in (batch - step, batch, batch + step)
        for g in (groups - 1, groups, groups + 1)
        if b >= 1 and g >= 1 and (b, g) != (batch, groups)
    }


def search(args):
    """The fastest load inside the tolerable limits under each limit on requests, found on a
    grid and then around the best of each limit, for each width of the hidden states."""
    runs_dir = args.runs_dir.resolve()
    records = search_folder(runs_dir)
    records.mkdir(parents=True, exist_ok=True)
    found = {}  # (bits, batch, groups) -> record

    def point_name(bits, b, g):
        return f"share-{args.pair}-{args.delay:g}ms-o{args.output}-b{b}-g{g}-w{bits}"

    def run(loads):
        todo = []
        for bits, b, g in sorted(loads - set(found)):
            target = records / f"{point_name(bits, b, g)}.json"
            if target.exists():
                found[bits, b, g] = json.loads(target.read_text())
            else:
                todo.append((bits, b, g))
        todo.sort(key=lambda t: -t[1] * t[2])
        with ProcessPoolExecutor(args.jobs) as pool:
            futures = {
                pool.submit(
                    r2_run,
                    (r2_point(args.pair, args.delay, args.output, b, g, bits), runs_dir),
                ): (bits, b, g)
                for bits, b, g in todo
            }
            for future in as_completed(futures):
                key = futures[future]
                record = future.result()
                found[key] = record
                (records / f"{point_name(*key[:1], *key[1:])}.json").write_text(
                    json.dumps(record, indent=1) + "\n"
                )
                print(
                    f"{point_name(*key)}: {record['status']} total "
                    f"{record.get('run_tokens_per_s') or 0:.1f} first {record.get('ttft_s') or 0:.1f}"
                    f" took {record['_wall_s']:.0f} s",
                    flush=True,
                )

    first = {
        (bits, b, g)
        for bits in args.bits
        for b in COARSE_BATCH
        for g in COARSE_GROUPS
        if b * g <= COARSE_MOST
    }
    run(first)
    for _ in range(30):  # around the best of each limit, until nothing new is near a best
        more = set()
        for bits in args.bits:
            for limit in LIMITS:
                good = [
                    (r["run_tokens_per_s"], b, g)
                    for (w, b, g), r in found.items()
                    if w == bits and b * g <= limit and inside(r)
                ]
                for _, b, g in sorted(good, reverse=True)[:2]:
                    more |= {
                        (bits, nb, ng)
                        for nb, ng in neighbours(b, g)
                        if nb * ng <= max(limit, 1) or nb * ng <= COARSE_MOST
                    }
        more -= set(found)
        if not more:
            break
        run(more)


def best_loads(runs_dir, pair, delay, output, bits):
    """{limit: record} of the fastest tolerable load among those simulated, per limit."""
    out = {}
    for path in search_folder(runs_dir).glob(f"share-{pair}-{delay:g}ms-o{output}-b*-w{bits}.json"):
        record = json.loads(path.read_text())
        if not inside(record):
            continue
        requests = record["batch_size"] * record["requests_in_flight"]
        for limit in LIMITS:
            if requests <= limit and (
                limit not in out or record["run_tokens_per_s"] > out[limit]["run_tokens_per_s"]
            ):
                out[limit] = record
    return out


FIXED_PLACE = {
    "limit_level": "Tolerable",
    "measure": "with prompts",
    "one_way_latency_ms": 30,
    "host_memory_GBps": RS.HOST_GBPS_MAIN,
}


def lone_totals(page):
    """{(card, output tokens, limit on requests): total speed} of two lone desktops in the
    saved R2 study, at the limits and the main-memory speed of the main case. Two points with
    the same key are an error: a setting must not be left out of the filter."""
    out = {}
    for point in page["points"]:
        x = point["x"]
        if not point["series"].startswith("eq_apart_") or "requests_limit" not in x:
            continue
        if any(x.get(k) != v for k, v in FIXED_PLACE.items()) or not point["runs"]:
            continue
        key = (point["series"].removeprefix("eq_apart_"), x["output_tokens"], x["requests_limit"])
        if key in out:
            raise ValueError(f"two points of the lone desktops have the key {key}")
        out[key] = point["runs"][0]["run_tokens_per_s"]
    return out


def table(args):
    """16 against 32 bits: the fastest load under each limit, and the gain over two lone
    desktops (their best loads are those of the saved R2 study)."""
    runs_dir = args.runs_dir.resolve()
    page = json.loads((ROOT / "experiments/results/r2-many-requests/study.json").read_text())
    alone = lone_totals(page)
    rows = []
    for pair, delay, output in sorted(
        {_parse(p) for p in search_folder(runs_dir).glob("share-*.json")}
    ):
        card = pair.removeprefix("2x")
        by = {bits: best_loads(runs_dir, pair, delay, output, bits) for bits in (16, 32)}
        for limit in LIMITS:
            row = {"pair": pair, "delay_ms": delay, "output": output, "limit": limit}
            for bits in (16, 32):
                r = by[bits].get(limit)
                row[f"w{bits}"] = (
                    None
                    if r is None
                    else {
                        "total": r["run_tokens_per_s"],
                        "load": f"{r['batch_size']}x{r['requests_in_flight']}",
                        "first": r["ttft_s"],
                        "tpot": r["tpot_s"],
                        "served": r["batch_size"] * r["requests_in_flight"],
                    }
                )
            lone = alone.get((card, output, limit))
            row["alone"] = lone
            for bits in (16, 32):
                w = row[f"w{bits}"]
                row[f"gain{bits}"] = w["total"] / lone if w and lone else None
            rows.append(row)
    (folder(runs_dir) / "table.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(
        "pair delay out limit | 16 bits: total load first | 32 bits: total load first | alone | gain16 gain32"
    )
    for r in rows:

        def cell(w):
            return "-" if not w else f"{w['total']:.1f} {w['load']} {w['first']:.1f}"

        gains = " ".join("-" if r[k] is None else f"{r[k]:.2f}" for k in ("gain16", "gain32"))
        alone = "-" if r["alone"] is None else f"{r['alone']:.1f}"
        print(
            f"{r['pair']} {r['delay_ms']:g} {r['output']} {r['limit']:>3} | {cell(r['w16'])} | "
            f"{cell(r['w32'])} | {alone} | {gains}"
        )


LOADS = Path(__file__).with_name("wide_states_loads.json")


def loads(args):
    """Writes experiments/wide_states_loads.json: for each pair, delay, answer length and width,
    the fastest load under each limit on requests found by the search, and the loads next to it.
    The study r2-wide-states simulates exactly these, so its best loads are those of the search."""
    runs_dir = args.runs_dir.resolve()
    out = {}
    for pair, delay, output in sorted(
        {_parse(p) for p in search_folder(runs_dir).glob("share-*.json")}
    ):
        for bits in (16, 32):
            chosen = set()
            for best in best_loads(runs_dir, pair, delay, output, bits).values():
                b, g = best["batch_size"], best["requests_in_flight"]
                chosen |= {(b, g), *neighbours(b, g)}
            out.setdefault(f"{pair}", {}).setdefault(f"{delay:g}", {}).setdefault(str(output), {})[
                str(bits)
            ] = sorted(chosen)
    LOADS.write_text(json.dumps(out, indent=1) + "\n")
    print(
        LOADS,
        sum(
            len(v) for a in out.values() for b in a.values() for c in b.values() for v in c.values()
        ),
    )


def whole(args):
    """The best load under at most 64 requests of every pair, delay, answer length and width,
    made again with all its files; its figures must equal those saved by the search."""
    runs_dir = args.runs_dir.resolve()
    tasks, names = [], []
    for pair, delay, output in sorted(
        {_parse(p) for p in search_folder(runs_dir).glob("share-*.json")}
    ):
        for bits in (16, 32):
            best = best_loads(runs_dir, pair, delay, output, bits).get(64)
            if best:
                point = r2_point(
                    pair, delay, output, best["batch_size"], best["requests_in_flight"], bits
                )
                point.pop("drop_trace")
                tasks.append((point, runs_dir))
                names.append(best)
    with ProcessPoolExecutor(args.jobs) as pool:
        for saved, again in zip(names, pool.map(r2_run, tasks), strict=True):
            keys = ("run_tokens_per_s", "ttft_s", "tpot_s", "tokens_per_s")
            equal = all(saved[k] == again[k] for k in keys)
            print(again["run_dir"], "same figures as the search:", equal, flush=True)


def r5_table(args):
    """R5 at 16 and at 32 bits: slowest user, last first token, total speed, electricity for
    the three power figures (as assumed while computing, high while computing, load power
    all the time), in USD per million answer tokens."""
    runs_dir = args.runs_dir.resolve()
    columns = (
        ("user_tokens_per_s", "user token/s", "{:.2f}"),
        ("ttft_s", "last first token s", "{:.1f}"),
        ("run_tokens_per_s", "total token/s", "{:.1f}"),
        ("usd_per_million_tokens_whole_run", "USD main", "{:.3f}"),
        ("usd_per_million_tokens_whole_run_high", "USD high", "{:.3f}"),
        ("usd_per_million_tokens_whole_run_always", "USD always", "{:.3f}"),
    )
    print("run | " + " | ".join(c[1] for c in columns))
    rows = []
    for name in R5_RUNS:
        for slow in ("", "-slow"):
            old = json.loads(
                (runs_dir / "studies" / R5_STUDY / "records" / f"{name}{slow}.json").read_text()
            )
            new = json.loads((folder(runs_dir) / "records" / f"{name}-w32{slow}.json").read_text())
            for bits, record in ((16, old), (32, new)):
                row = {"run": f"{name}{slow}", "bits": bits}
                row |= {key: record[key] for key, _, _ in columns}
                rows.append(row)
                print(
                    f"{name}{slow} {bits} bits | "
                    + " | ".join(fmt.format(record[key]) for key, _, fmt in columns)
                )
    (folder(runs_dir) / "table-r5.json").write_text(json.dumps(rows, indent=1) + "\n")


R5_PAGE = "r5-wide-states"
R5_CHARTS = (
    ("user-speed", "user_tokens_per_s", "Speed per user (the slowest request)"),
    ("first-token", "ttft_s", "Longest wait for a first token"),
    ("total-speed", "run_tokens_per_s", "Total speed of the whole run, prompts included"),
    ("cost", "usd_per_million_tokens_with_prompts", "Electricity per million answer tokens"),
)


def r5_series(setting):
    _, noun = U.BY_TAG[setting["machines"]]
    where = "in one room" if setting["delay_ms"] < 1 else f"{setting['delay_ms']:g} ms apart"
    requests = setting["groups"] * setting["batch"]
    return (
        f"{setting['computers']}x{setting['machines']}-{requests}",
        f"{setting['computers']} {noun}, {requests} requests, {where}",
    )


def r5_page(args):
    """Writes results/r5-wide-states/study.json: the runs of R5 that answer its question, at 16
    and at 32 bits per number of the intermediate results, side by side."""
    from experiments import many_users_study as MS  # noqa: PLC0415
    from experiments.run_study import revision  # noqa: PLC0415

    runs_dir = args.runs_dir.resolve()
    records = runs_dir / "studies" / R5_STUDY / "records"
    points, series, used = [], {}, []
    for name in R5_RUNS:
        old = json.loads((records / f"{name}.json").read_text())
        key, label = r5_series(old["setting"])
        series[key] = (label, old["setting"]["machines"])
        for bits in (16, 32):
            where, tail = (records, "") if bits == 16 else (folder(runs_dir) / "records", "-w32")
            normal, slow = (
                json.loads((where / f"{name}{tail}{variant}.json").read_text())
                for variant in ("", "-slow")
            )
            made = MS.point(normal["setting"], normal, slow, {"": 0.0, "_slow": 0.0}, False)
            made["series"], made["x"] = key, {"hidden_bits": f"{bits} bits"}
            if bits == 32:
                for run in (*made["runs"], *made["slow_runs"]):
                    run["command"] = f"{COMMAND} r5"
            points.append(made)
            used += [f"{name}{tail}", f"{name}{tail}-slow"]
    metrics = {m["key"]: m for m in MS.metrics()}
    lines = {
        "user-speed": [
            {"y": 5, "label": MS.LIMIT_NAMES[5], "note": "A speed that follows a conversation."},
            {"y": 1, "label": MS.LIMIT_NAMES[1], "note": "The lowest speed that is usable."},
        ],
        "cost": MS.price_lines(),
    }
    prices = [line["y"] for line in lines["cost"]]

    def change(metric):
        """{series: (value at 16 bits, value at 32 bits)} of one metric."""
        got = {}
        for made in points:
            got.setdefault(made["series"], {})[made["x"]["hidden_bits"]] = made["metrics"][metric][
                "mean"
            ]
        return {k: (v["16 bits"], v["32 bits"]) for k, v in got.items()}

    def headline(cid, metric, slow):
        """What the 32-bit bars show, with every number taken from the points."""
        pairs = change(metric)
        low, high = (
            min(b / a for a, b in pairs.values()),
            max(b / a for a, b in pairs.values()),
        )
        more, less = lambda r: (r - 1) * 100, lambda r: (1 - r) * 100  # noqa: E731
        if cid == "user-speed":
            lo, hi = sorted((less(low), less(high)))
            text = f"With 32 bits the slowest user gets {lo:.0f} to {hi:.0f} percent less speed"
            if all(a >= 5 > b for a, b in [pairs[k] for k in pairs if "5090" in k]):
                a, b = next(pairs[k] for k in pairs if "5090" in k)
                text += f"; eight RTX 5090 fall from {a:.1f} to {b:.1f} tokens/s, below conversation speed"
        elif cid == "first-token":
            a, b = pairs[next(iter(pairs))]
            text = (
                f"With 32 bits the last first token comes {low:.1f} to {high:.1f} times later; "
                f"four Mac mini with 36 requests wait {b:.0f} s instead of {a:.0f} s"
            )
        elif cid == "total-speed":
            lo, hi = sorted((less(low), less(high)))
            text = f"With 32 bits the total speed is {lo:.0f} to {hi:.0f} percent lower"
        else:
            lo, hi = sorted((more(low), more(high)))
            text = f"With 32 bits electricity costs {lo:.0f} to {hi:.0f} percent more"
            if all(max(v) < min(prices) for v in pairs.values()):
                text += ", still below both API prices"
        return text + (", slower devices" if slow else "")

    charts = []
    for cid, metric, title in R5_CHARTS:
        for slow in ("", "-slower-devices"):
            chart = studies.line(
                cid + slow,
                headline(cid, metric + ("_slow" if slow else ""), slow),
                "Each bar is one run of the same requests, with the numbers that one computer "
                "hands to the next sent with 16 bits (the main case) or with 32 bits (as "
                f"llama.cpp sends them). Nothing else differs between the two bars of a set-up. "
                f"{title}." + (" Devices as slow as published runs." if slow else ""),
                metric + ("_slow" if slow else ""),
                "hidden_bits",
                list(series),
                x_scale="category",
            )
            # The page draws the two speed limits of this metric by itself.
            if cid in lines and not (cid == "user-speed" and not slow):
                chart["reference_lines"] = lines[cid]
            charts.append(chart)
    source_revision, dirty = revision()
    study = {
        "schema_version": 1,
        "id": R5_PAGE,
        "status": "pilot" if dirty else "final",
        "status_note": "Trial run on uncommitted code; to be rerun on a committed version."
        if dirty
        else None,
        "title": "Many requests at once: intermediate results with 16 or 32 bits",
        "question": "Does it matter for speed and electricity if the intermediate results that "
        "one computer hands to the next are sent with 32 bits instead of 16?",
        "question_ids": ["R5"],
        "synthetic_hardware": False,
        "sample_unit": "one deterministic run per setting",
        "variables": [
            {
                "key": "hidden_bits",
                "label": "Bits per number of the intermediate results",
                "unit": "",
            }
        ],
        "metrics": list(metrics.values()),
        "series": [
            {
                "key": key,
                "label": label,
                "role": "candidate",
                "baseline_id": None,
                "definition": "The same run as on the page of many requests, at 16 bits; "
                "the 32-bit end is the same run with only the bytes of the transfers between "
                "computers doubled.",
                "devices": [U.DEVICES[tag]],
            }
            for key, (label, tag) in series.items()
        ],
        "primary_baseline": None,
        "thresholds": [
            {
                "id": "at-least-5",
                "label": MS.LIMIT_NAMES[5],
                "limits": [{"metric": "user_tokens_per_s", "min": 5}],
            },
            {
                "id": "at-least-1",
                "label": MS.LIMIT_NAMES[1],
                "limits": [{"metric": "user_tokens_per_s", "min": 1}],
            },
        ],
        "fixed": [
            {
                "label": "Intermediate results (hidden states)",
                "value": "16 bits per number in the main case, 32 bits in the second",
                "note": "Petals sends 16 bits by default. llama.cpp sends 32 bits, which "
                "doubles the upload time, and passes everything between two helpers through the "
                "main computer; that is not simulated. Only the bytes of the transfers differ, here "
                "the three network links between the computers; weights, cache, kernels, memory "
                "and network speeds are the same. The loads are those that were best at 16 "
                "bits.",
            },
            {
                "label": "Requests",
                "value": f"{MS.PROMPT} prompt tokens, {MS.ANSWER} answer tokens, all at once",
            },
        ],
        "assumptions": MS.ASSUMPTIONS,
        "limitations": [
            "All other settings of this page and of the page of many requests are at 16 bits.",
            "Four runs, each with a load that was best at 16 bits; at 32 bits another load can "
            "be better, so the 32-bit end is not the best that 32 bits can do.",
            *MS.LIMITATIONS,
        ],
        "charts": charts,
        "breakdown_components": [],
        "limiters": [{"key": k, "label": v, "definition": d} for k, v, d in MS.LIMITERS],
        "limiters_basis": "simulation",
        "hardware_basis": {
            "kind": "public_benchmarks",
            "note": "Device speeds are worked out from published llama.cpp benchmarks. Power, "
            "network and usable memory are partly assumed. None of it was measured by us.",
            "devices": sorted({U.DEVICES[t] for _, t in series.values()}),
        },
        "provenance": {
            "command": f"{COMMAND} r5 && {COMMAND} r5page",
            "source_revision": source_revision,
            "source_sha256": source_hash(),
            "source_dirty": dirty,
            "runs": used,
            "runs_of_16_bits": f"runs/studies/{R5_STUDY}/records, from experiments/run_many_users.py",
            "runs_of_32_bits": f"runs/studies/{STUDY}/records, from {COMMAND} r5",
        },
        "points": points,
        "predictions": [],
    }
    from experiments import generating_limits  # noqa: PLC0415

    measured = generating_limits.records_for([study], args.runs_dir.resolve(), args.jobs)
    generating_limits.apply(study, measured)
    target = args.results_dir.resolve() / R5_PAGE
    target.mkdir(parents=True, exist_ok=True)
    (target / "study.json").write_text(json.dumps(study, indent=1) + "\n")
    print("wrote", target / "study.json", len(points), "points")


def check(args):
    """The 16-bit figures of results/r2-wide-states against those of r2-many-requests (the same
    fastest loads and the same gains), and every figure of both widths against the search table
    that was made without the study machinery. Prints the largest difference; fails above 1e-9."""
    results = args.results_dir.resolve()
    new = json.loads((results / "r2-wide-states" / "study.json").read_text())
    old = json.loads((args.compare_dir.resolve() / "r2-many-requests" / "study.json").read_text())

    def key(point):
        x = point["x"]
        return (x["output_tokens"], x["requests_limit"], x["measure"], x.get("one_way_latency_ms"))

    worst, count, missing = 0.0, 0, []
    for card in ("3090", "4090", "5090"):
        before = {
            key(p): p
            for p in old["points"]
            if p["series"] == f"eq_2x{card}" and p["x"].get("host_memory_GBps") == 64
        }
        for p in new["points"]:
            if (
                p["series"] != f"eq_2x{card}_w16"
                or p["x"]["measure"] != "with prompts"
                or p["x"]["one_way_latency_ms"] != 30
            ):
                continue
            other = before.get(key(p))
            if other is None:
                missing.append(("not in r2-many-requests", card, key(p)))
                continue
            for metric in ("speedup", "run_tokens_per_s", "requests_served"):
                a, b = p["metrics"][metric]["mean"], other["metrics"][metric]["mean"]
                worst = max(worst, abs(a - b) / abs(b))
                count += 1
    print(
        f"16 bits against r2-many-requests: {count} figures, largest relative difference {worst:.2e}"
    )
    for row in missing:
        print(" ", *row)
    table = json.loads((folder(args.runs_dir.resolve()) / "table.json").read_text())
    worst_table, found = 0.0, 0
    for row in table:
        card = row["pair"].removeprefix("2x")
        for bits in (16, 32):
            for p in new["points"]:
                x = p["x"]
                if (
                    p["series"] == f"eq_2x{card}_w{bits}"
                    and x["output_tokens"] == row["output"]
                    and x["requests_limit"] == row["limit"]
                    and x["measure"] == "with prompts"
                    and x.get("one_way_latency_ms") == row["delay_ms"]
                ):
                    a, b = p["metrics"]["run_tokens_per_s"]["mean"], row[f"w{bits}"]["total"]
                    worst_table = max(worst_table, abs(a - b) / b)
                    g = p["metrics"]["speedup"]["mean"]
                    worst_table = max(worst_table, abs(g - row[f"gain{bits}"]) / g)
                    found += 1
    print(
        f"both widths against the search table: {found} rows, largest difference {worst_table:.2e}"
    )
    if worst > 1e-9 or worst_table > 1e-9 or found != 2 * len(table) or missing:
        raise SystemExit("the figures differ")


def trim(args):
    """Keeps the whole run only for the loads that a chart point refers to, the best ones of
    some limit; of every other load of results/r2-wide-states the folder is deleted, run_dir
    is set to null and the figures and the command stay in study.json, as for the lone
    desktops of r2-many-requests (about 38 GB become a few). Nothing is simulated."""
    target = args.results_dir.resolve() / "r2-wide-states" / "study.json"
    runs_dir = args.runs_dir.resolve()
    study = json.loads(target.read_text())
    best = {
        run["run_dir"]
        for point in study["points"]
        if point["series"].startswith("eq_")
        for run in point["runs"]
        if run["run_dir"]
    }
    dropped = 0
    for point in study["points"]:
        for run in point["runs"]:
            folder_name = run["run_dir"]
            if folder_name and folder_name not in best:
                shutil.rmtree(runs_dir / folder_name, ignore_errors=True)
                run["run_dir"] = None
                dropped += 1
    study["provenance"]["traces_dropped"] = {
        "runs": dropped,
        "kept_whole": len(best),
        "why": "A run is kept whole if it is the best load of some limit, the only ones that "
        "a chart point refers to; the figures and the command of the others stay here.",
        "command": f"{COMMAND} trim",
    }
    target.write_text(json.dumps(study, indent=1) + "\n")
    print(f"{dropped} runs dropped, {len(best)} kept whole")


def _parse(path):
    """(pair, delay in ms, output tokens) of a record's file name."""
    parts = path.stem.split("-")
    return parts[1], float(parts[2].removesuffix("ms")), int(parts[3].removeprefix("o"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("r5", "r2", "table", "r5table", "whole", "loads", "r5page", "check", "trim"),
    )
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--pair", default="2x4090", choices=("2x3090", "2x4090", "2x5090"))
    parser.add_argument("--delay", type=float, default=30.0, help="one way, ms")
    parser.add_argument("--output", type=int, default=256, choices=(65, 256))
    parser.add_argument("--bits", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "experiments" / "results")
    parser.add_argument("--compare-dir", type=Path, default=ROOT / "experiments" / "results")
    args = parser.parse_args()
    {
        "r5": r5,
        "r2": search,
        "table": table,
        "r5table": r5_table,
        "whole": whole,
        "loads": loads,
        "r5page": r5_page,
        "check": check,
        "trim": trim,
    }[args.stage](args)


if __name__ == "__main__":
    main()
