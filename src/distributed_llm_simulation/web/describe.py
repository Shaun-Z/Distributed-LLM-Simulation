"""Readable facts about one stored run, all read from its artifacts."""

from __future__ import annotations

from collections import Counter
from math import inf, isclose
from statistics import median

from ..analysis.metrics import interval_union


def token_summary(llm):
    """Token times over all requests. Medians and maxima, because requests are often few.

    The median is the usual one, between the two middle values of an even number. The core
    takes the lower of them, which looks wrong beside the few values it comes from.
    """
    requests = (llm or {}).get("requests")
    if not requests:
        return None
    found = {
        "requests": len(requests),
        "batch_size": max(r.get("batch_size") or 1 for r in requests),
        "delivered_tokens": sum(r.get("delivered_tokens") or 0 for r in requests),
        "output_tokens_per_s": llm.get("output_tokens_per_s"),
    }
    for key in ("ttft_s", "tpot_s"):
        values = [r[key] for r in requests if r.get(key) is not None]
        found[key] = {
            "n": len(values),
            "p50": median(values) if values else None,
            "max": max(values, default=None),
        }
    return found


def spread(values):
    """The lowest and highest value, or None when there is nothing to describe."""
    values = [v for v in values if v is not None]
    return [min(values), max(values)] if values else None


def sequence_load(tensors):
    """Weights of the model and prompt length, as the Transformer builder names them.

    The first step reads the whole prompt and the second one token, for the same batch, so
    the sizes of their inputs give the prompt length without knowing the model.
    """
    sizes = {t["id"]: t["storage_bytes"] for t in tensors}
    weights = sum(size for name, size in sizes.items() if name.startswith("weights/"))
    prompts = []
    for name, size in sizes.items():
        one = sizes.get(name.replace("/step0/", "/step1/"))
        if name.endswith("/step0/input") and one and size % one == 0:
            prompts.append(size // one)
    return weights or None, spread(prompts)


def setup_facts(hardware, workload, placement, config):
    """What was simulated, as labelled values that can be compared between runs.

    A value is text, a number with a unit, or a range given as [lowest, highest]. Only the
    hardware is a parsed spec: the others are plain JSON, because validating the workload of
    a large model takes longer than everything else here.
    """
    nodes = {n.id: n for n in hardware.nodes}
    kernels = {k.id: k for k in hardware.kernel_profiles}
    rates = {r.id: r.capacity for r in hardware.resources if r.kind == "rate"}
    sizes = {r.id: r.capacity for r in hardware.resources if r.kind == "storage"}
    used = sorted({device for _, device in placement["op_compute"]})
    hosts = {nodes[d].host_id for d in used if d in nodes}
    kinds = Counter(nodes[d].device_type or "device" for d in used if d in nodes)
    pools = {n.physical_pool_id or n.id: n for n in hardware.nodes if n.kind == "memory"}
    near = {p for d in used if d in nodes for p in nodes[d].accessible_pool_ids}
    bandwidth, memory = [], []
    for device in used:
        profiles = [kernels[k] for k in nodes[device].kernel_profile_ids if k in kernels]
        found = {r for k in profiles for r in k.memory_rate_resource_ids}
        bandwidth += [rates[r] for r in found if r in rates]
    for pool in near:
        node = pools.get(pool) or nodes.get(pool)
        if node is not None:
            memory.append(sizes.get(node.capacity_resource_id))
    # A channel is limited by its own rate and by every shared resource it passes through.
    between = [
        c
        for c in hardware.channels
        if c.kind == "network"
        and nodes[c.src].host_id != nodes[c.dst].host_id
        and {nodes[c.src].host_id, nodes[c.dst].host_id} <= hosts
    ]
    links = [
        (c.latency_s, 8 * min([c.payload_Bps, *(rates.get(r, inf) for r, _ in c.resource_demands)]))
        for c in between
    ]

    def side(name):
        # Profiles with an upload and a download side name their resources "<host>/up".
        return {r for c in between for r, _ in c.resource_demands if r.endswith("/" + name)}

    def direction(name):
        return spread([8 * rates[r] for r in side(name) if r in rates])

    def taking_turns():
        # Some links can send one transfer after the other while the rest divide their rate.
        fifo = {r.id for r in hardware.resources if r.policy == "fifo"}
        queued = {
            r
            for c in hardware.channels
            if {nodes[c.src].host_id, nodes[c.dst].host_id} <= hosts
            for r, _ in c.resource_demands
            if r in fifo
        }
        if config.get("network_mode") != "fluid":
            return "one transfer at a time"
        if not queued:
            return "share the bandwidth"
        named = {
            "the upload links": side("up"),
            "the download links": side("down"),
            "the upload and download links": side("up") | side("down"),
        }
        count = f"{len(queued)} link{'s' * (len(queued) != 1)}"
        where = next((name for name, links in named.items() if links == queued), count)
        return f"one transfer at a time on {where}; others share the bandwidth"

    devices = " + ".join(f"{n} {kind.upper()}" for kind, n in sorted(kinds.items()))
    facts = [
        ("Hardware profile", hardware.name, None),
        ("Devices used", f"{devices} on {len(hosts)} host{'s' * (len(hosts) != 1)}", None),
        ("Memory next to each device", spread(memory), "memory byte"),
        ("Memory bandwidth of each device", spread(bandwidth), "byte/s"),
    ]
    if links:
        changing = [
            name
            for name, key in (("bandwidth", "capacity_processes"), ("delay", "latency_processes"))
            if config.get(key)
        ]
        facts += [
            # Profiles add the software time of a transfer to the delay of the network.
            (
                "Fixed delay between hosts, network and software",
                spread([delay for delay, _ in links]),
                "s",
            ),
            (
                "Slowest part of a link between hosts",
                spread([rate for _, rate in links]),
                "bit/s",
            ),
            ("Upload speed of a host", direction("up"), "bit/s"),
            ("Download speed of a host", direction("down"), "bit/s"),
            (
                "Network over time",
                f"varying {' and '.join(changing)}" if changing else "constant",
                None,
            ),
        ]
    arrivals = [r["arrival_s"] for r in workload["requests"]]
    # A batch is one request to the engine, marked by name only. Every step delivers one token
    # for each sequence in it, and each of those is what a user calls a request.
    batches = [
        next((int(n[6:]) for n, _ in r.get("markers", ()) if n.startswith("batch_")), 1)
        for r in workload["requests"]
    ]
    facts += [
        ("Workload", workload["name"].replace("_", " "), None),
        ("Requests", sum(batches), ""),
    ]
    if len(arrivals) > 1:
        facts.append(("Requests arrive over", max(arrivals) - min(arrivals), "s"))
    tokens = [
        sum(name.startswith("token_") for name, _ in request.get("markers", ()))
        for request in workload["requests"]
    ]
    weights, prompts = sequence_load(workload.get("tensors", ()))
    if weights:
        facts.append(("Model weights", weights, "memory byte"))
        # Where a desktop's processor computes the part that does not fit on the graphics card.
        on = dict(placement["op_compute"])
        own = [
            o
            for o in workload["operators"]
            if getattr(nodes.get(on.get(o["id"])), "device_type", None) == "cpu"
        ]
        kept = {name for o in own for name in o["inputs"] if name.startswith("weights/")}
        if kept and len(kinds) > 1:
            size = sum(t["storage_bytes"] for t in workload["tensors"] if t["id"] in kept)
            facts.append(("Weights kept in main memory for the processor", size, "memory byte"))
            # Of a mixture of experts it reads only a few. The first step reads the prompt.
            second = [b for o in own if "/step1/" in o["id"] for _, b in o.get("read_bytes", ())]
            if second and batches == [1]:
                facts.append(
                    ("Read by the processor for the second token", sum(second), "memory byte")
                )
    if prompts:
        facts.append(("Prompt tokens per request", prompts, ""))
    if any(tokens):
        facts.append(("Tokens generated per request", spread(tokens), ""))
        facts.append(("Requests per batch", spread(batches), ""))
    facts += [
        ("Arithmetic in the workload", sum(o["flops"] for o in workload["operators"]), "FLOP"),
        ("Links used by several transfers", taking_turns(), None),
        ("Scheduler", config.get("scheduler"), None),
        ("Seed", config.get("seed"), ""),
    ]
    return [{"label": a, "value": b, "unit": c} for a, b, c in facts if b is not None]


def data_moved(hardware, resources, total):
    """Split the bytes a run moved into those between hosts and those inside one.

    The bytes of each channel are in the resource table. None unless they add up to the
    stored total, which they do not if some data passed through several channels.
    """
    hosts = {n.id: n.host_id for n in hardware.nodes}
    inside = {f"channel:{c.id}": hosts[c.src] == hosts[c.dst] for c in hardware.channels}
    moved = {True: 0.0, False: 0.0}
    for row in resources:
        if row["resource_id"] in inside:
            moved[inside[row["resource_id"]]] += float(row["service_integral"])
    if total is None or not isclose(sum(moved.values()), total, rel_tol=1e-6, abs_tol=0.5):
        return None
    return {"between_hosts": moved[False], "inside_hosts": moved[True]}


def down_times(changes):
    """When each resource had no capacity, from the recorded changes: {id: [(start, end)]}."""
    found, since = {}, {}
    for row in sorted(changes, key=lambda r: r["sim_time"]):
        name, time = row["resource_id"], row["sim_time"]
        if row["capacity"] <= 0:
            since.setdefault(name, time)
        elif name in since:
            found.setdefault(name, []).append((since.pop(name), time))
    for name, time in since.items():
        found.setdefault(name, []).append((time, inf))
    return found


def resources_of(activities):
    """The resources that each activity needs for its bytes to move."""
    return {
        a["id"]: {
            *a.get("exclusive_resources", ()),
            *(name for name, _ in a.get("rate_demands", ())),
            *(name for name, _ in a.get("service_work", ())),
        }
        for a in activities
    }


def apart(start, finish, gaps):
    """An interval without the gaps, and the gaps inside it, each as intervals."""
    kept, cut = [], []
    for a, b in sorted(gaps):
        a, b = max(a, start), min(b, finish)
        if b <= a:
            continue
        kept.append((start, a))
        cut.append((a, b))
        start = b
    return [*kept, (start, finish)], cut


SPLIT = (
    ("computing", "Computing", "At least one device is running an operator."),
    ("moving", "Moving data", "No device computes; bytes are moving over some link."),
    (
        "down",
        "Waiting for a link that is down",
        "No device computes and no bytes move, because a link has no bandwidth at that time.",
    ),
    (
        "delay",
        "Waiting for a fixed delay",
        "No device computes and no bytes move; data is on its way.",
    ),
    ("idle", "Nothing running", "No activity at all, for example before the next arrival."),
)


# For a run with dropped links whose files do not say which transfer used which link.
UNSEPARATED = (
    "Moving data or waiting for a link that is down",
    "No device computes; a transfer is under way, which includes the time it stands still "
    "because a link has no bandwidth. The stored files do not tell the two apart.",
)


def time_split(timeline, requests, llm, down=None, needs=None):
    """Split elapsed time into parts that do not overlap and add up to the whole.

    With one request the interesting interval is the one between its first and last token;
    otherwise it is the whole run. `down` holds the times at which a resource had no capacity
    and `needs` the resources of each transfer.
    """
    down = down or {}
    rows = [r for r in timeline or [] if r.get("start_s") is not None]
    if not rows or any(r.get("finish_s") is None for r in rows):
        return None
    tokens = (llm or {}).get("requests") or []
    single = len(tokens) == 1 and len(tokens[0].get("itl_s") or []) > 0
    arrivals = [float(r["arrival_s"]) for r in requests if r.get("arrival_s") not in (None, "")]
    if not arrivals:
        return None
    low, high, count = min(arrivals), max(r["finish_s"] for r in rows), 1
    if single:
        low += tokens[0]["ttft_s"]
        count = len(tokens[0]["itl_s"])
        high = low + sum(tokens[0]["itl_s"])
    groups = {"computing": [], "moving": [], "down": [], "delay": []}
    for row in rows:
        start, finish = row["start_s"], row["finish_s"]
        if row["kind"] == "transfer":
            ready = start + (row.get("setup_s") or 0)
            groups["delay"].append((start, ready))
            names = (needs or {}).get(row.get("activity_id"), ())
            moving, still = apart(ready, finish, [g for n in names for g in down.get(n, ())])
            groups["moving"] += moving
            groups["down"] += still
        else:
            groups["computing"].append((start, finish))
    covered, seen, parts = [], 0.0, []
    for key, label, definition in SPLIT:
        if key == "down" and (not down or needs is None):
            continue
        if key == "moving" and down and needs is None:
            label, definition = UNSEPARATED
        if key in groups:
            covered += [
                (max(a, low), min(b, high)) for a, b in groups[key] if min(b, high) > max(a, low)
            ]
            total = interval_union(covered)
        else:
            total = high - low
        parts.append(
            {
                "key": key,
                "label": label,
                "definition": definition,
                "seconds": max(0.0, total - seen) / count,
            }
        )
        seen = total
    return {
        "scope": "token" if single else "run",
        "seconds": (high - low) / count,
        "intervals": count,
        "parts": parts,
    }
