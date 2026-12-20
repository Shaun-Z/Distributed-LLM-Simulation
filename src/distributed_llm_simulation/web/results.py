"""Artifact-only readers. Existing experiments remain untouched."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path

from pydantic import ValidationError

from ..spec import HardwareSpec
from ..spec.schema import parse_spec
from .describe import (
    data_moved,
    down_times,
    resources_of,
    setup_facts,
    time_split,
    token_summary,
)
from .drafts import SECTIONS, Draft

FILES = {
    "hardware.resolved.yaml",
    "hardware.json",
    "workload.json",
    "placement.json",
    "config.json",
    "execution.json",
    "manifest.json",
    "summary.json",
    "resources.csv",
    "requests.csv",
    "timeline.csv",
    "timeline.json",
    "trace.jsonl",
    "environment_trace.jsonl",
    "critical_path.json",
    "bounds.json",
    "llm_metrics.json",
    "failure_snapshot.json",
    "hardware.graph.json",
    "workload.graph.json",
    "invalid.json",
}


# Any of these makes a folder a run.
MARKERS = {"summary.json", "invalid.json", "manifest.json"}
# What the list of runs is made of.
LISTED = (
    "summary.json",
    "manifest.json",
    "config.json",
    "workload.json",
    "invalid.json",
    "llm_metrics.json",
)
DESCRIBED = (
    "hardware.resolved.yaml",
    "hardware.json",
    "workload.json",
    "placement.json",
    "config.json",
)


def read_json(directory, name, default=None):
    path = directory / name
    return json.loads(path.read_text()) if path.is_file() else default


def read_csv(directory, name):
    path = directory / name
    if not path.is_file():
        return []
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def run_id(relative):
    return hashlib.sha256(str(relative).encode()).hexdigest()[:24]


def stamps(files):
    """Identify file contents without reading them."""
    found = []
    for file in files:
        try:
            stat = file.stat()
        except OSError:
            continue
        found.append((file.name, stat.st_mtime_ns, stat.st_size))
    return tuple(found)


def artifact_folders(root):
    """Every run folder with its artifacts, skipping what disappears during the walk."""
    waiting = [root]
    while waiting:
        folder = waiting.pop()
        try:
            with os.scandir(folder) as entries:
                found = list(entries)
        except OSError:
            continue
        waiting += [
            folder / e.name for e in found if e.name != ".ui" and e.is_dir(follow_symlinks=False)
        ]
        artifacts = {e.name: e for e in found if e.name in FILES}
        if MARKERS.intersection(artifacts):
            yield folder, artifacts


class TooLarge(Exception):
    """A view that a browser could not hold."""


# Size of the stored workload and execution plan. Runs up to it open within about 20 seconds.
LARGEST_GRAPHS = 100e6


def shortened(execution, keep=5):
    """The execution plan with long lists cut, and how many entries each one lost.

    A step that writes a cache lists thousands of replicas and predecessors, which make up
    nearly all of the file.
    """
    activities, used = [], set()
    for activity in execution["activities"]:
        lists = {k: v for k, v in activity.items() if isinstance(v, list) and len(v) > keep}
        row = activity | {k: v[:keep] for k, v in lists.items()}
        if lists:
            row["left_out"] = {k: len(v) - keep for k, v in lists.items()}
        used.update(row.get("input_replica_ids", ()), row.get("output_replica_ids", ()))
        activities.append(row)
    return {
        "activities": activities,
        "replicas": [r for r in execution.get("replicas", ()) if r["id"] in used],
    }


def workload_name(directory):
    """Read the name alone: a 70B workload takes megabytes and the list needs every run."""
    path = directory / "workload.json"
    if not path.is_file():
        return "Unknown workload"
    with path.open() as file:
        # The exporter sorts keys and indents by two, so only the top level matches.
        for line in file:
            if line.startswith('  "name": '):
                return json.loads(line.split(":", 1)[1].strip().rstrip(","))
    return read_json(directory, "workload.json").get("name", "Unknown workload")


def stored_spec(directory, name, model):
    """Exported specs are resolved JSON; as YAML a 70B workload takes half a minute."""
    path = directory / f"{name}.json"
    if name == "hardware" and (directory / "hardware.resolved.yaml").is_file():
        path = directory / "hardware.resolved.yaml"
    text = path.read_text()
    if path.suffix == ".json":
        try:
            return model.model_validate(json.loads(text))
        except ValueError:
            pass  # Hand-written files may use units, which the full parser resolves.
    return parse_spec(text, model)


class RunStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.paths = {}
        self.rows = {}
        self.series_cache = {}
        self.descriptions = {}

    def contained(self, directory):
        return all(
            p.resolve().is_relative_to(self.root)
            for p in (directory / name for name in FILES)
            if p.exists()
        )

    def row(self, rid, directory, resolved):
        base = {
            "id": rid,
            "directory": str(directory.relative_to(self.root)),
            "modified_at": directory.stat().st_mtime,
        }
        try:
            summary = read_json(resolved, "summary.json", {})
            manifest = read_json(resolved, "manifest.json", {})
            config = read_json(resolved, "config.json", {})
            invalid = read_json(resolved, "invalid.json", {})
            return {
                **base,
                "label": base["directory"],
                "workload": workload_name(resolved),
                "status": summary.get("status", invalid.get("status", "INCOMPLETE")),
                "makespan_s": summary.get("makespan_s"),
                "metrics": summary.get("metrics", {}),
                "model_level": manifest.get("model_level"),
                "scheduler": config.get("scheduler"),
                "network_mode": config.get("network_mode"),
                "synthetic_hardware": manifest.get("synthetic_hardware"),
                "tokens": token_summary(read_json(resolved, "llm_metrics.json")),
            }
        except (ValueError, OSError):
            return {
                **base,
                "label": directory.name,
                "workload": "Unreadable artifacts",
                "status": "INCOMPLETE",
                "metrics": {},
            }

    def scan(self):
        resolved_paths = {}
        output = []
        # One walk, which skips what disappears meanwhile: experiments may be writing runs.
        for directory, artifacts in artifact_folders(self.root):
            # Folders are never reached through links, but single artifacts may be links.
            if any(
                entry.is_symlink() and not Path(entry).resolve().is_relative_to(self.root)
                for entry in artifacts.values()
            ):
                continue
            resolved = directory
            rid = run_id(directory.relative_to(self.root))
            resolved_paths[rid] = resolved
            stamp = stamps(artifacts[name] for name in LISTED if name in artifacts)
            if rid not in self.rows or self.rows[rid][0] != stamp:
                try:
                    self.rows[rid] = (stamp, self.row(rid, directory, resolved))
                except FileNotFoundError:  # Removed since the walk found it.
                    resolved_paths.pop(rid)
                    continue
            output.append(self.rows[rid][1])
        self.paths = resolved_paths
        self.rows = {rid: self.rows[rid] for rid in resolved_paths}
        return sorted(output, key=lambda row: row["modified_at"], reverse=True)

    def locate(self, relative):
        """Return the ID of a run stored at this relative path, or None if it is not here."""
        if not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
            return None
        directory = self.root / relative
        if not any((directory / name).is_file() for name in MARKERS):
            return None
        return run_id(Path(relative))

    def directory(self, rid):
        # Scanning reads every run, so it is only repeated for an ID not seen before.
        known = self.paths.get(rid)
        if known is None or not known.is_dir() or not self.contained(known):
            self.scan()
        if rid not in self.paths:
            raise KeyError("Unknown run")
        directory = self.paths[rid]
        if not directory.is_relative_to(self.root):
            raise KeyError("Unknown run")
        return directory

    def artifact(self, rid, name):
        if name not in FILES:
            raise KeyError("Unknown artifact")
        path = self.directory(rid) / name
        if not path.is_file() or not path.resolve().is_relative_to(self.root):
            raise KeyError("Artifact is not available")
        return path

    def draft(self, rid):
        d = self.directory(rid)
        hardware = d / "hardware.resolved.yaml"
        if not hardware.is_file():
            hardware = d / "hardware.json"
        texts = {
            key: (d / f"{key}.json").read_text() for key in ("workload", "placement", "config")
        }
        try:
            return Draft(label=f"Copy of {d.name}", hardware=hardware.read_text(), **texts)
        except ValidationError as error:
            if any(e["type"] != "string_too_long" for e in error.errors()):
                raise
            raise TooLarge(
                "The configuration of this run is too large to edit here. "
                "Its files can be downloaded under Configuration."
            ) from error

    def detail(self, rid):
        d = self.directory(rid)
        llm = read_json(d, "llm_metrics.json")
        return {
            "id": rid,
            "directory": str(d.relative_to(self.root)),
            "summary": read_json(d, "summary.json", {}),
            "manifest": read_json(d, "manifest.json", {}),
            "critical_path": read_json(d, "critical_path.json"),
            "bounds": read_json(d, "bounds.json"),
            "llm_metrics": llm,
            "tokens": token_summary(llm),
            "failure": read_json(d, "failure_snapshot.json"),
            "invalid": read_json(d, "invalid.json"),
            "resources": read_csv(d, "resources.csv"),
            "requests": read_csv(d, "requests.csv"),
            "artifacts": sorted(name for name in FILES if (d / name).is_file()),
            **self.description(rid, d, llm),
        }

    def description(self, rid, d, llm):
        """What was simulated and where the time went; None where artifacts do not say."""
        stamp = stamps(
            d / name
            for name in (
                *DESCRIBED,
                "llm_metrics.json",
                "timeline.json",
                "requests.csv",
                "resources.csv",
                "summary.json",
                "environment_trace.jsonl",
                "execution.json",
            )
        )
        if rid not in self.descriptions or self.descriptions[rid][0] != stamp:
            hardware = moved = None
            try:
                hardware = stored_spec(d, "hardware", SECTIONS["hardware"])
                others = (read_json(d, n + ".json") for n in ("workload", "placement", "config"))
                setup = setup_facts(hardware, *others)
            except (ValueError, TypeError, OSError, KeyError):
                setup = None
            try:
                down, needs = self.outages(d)
                split = time_split(
                    read_json(d, "timeline.json"), read_csv(d, "requests.csv"), llm, down, needs
                )
            except (ValueError, TypeError, KeyError):
                split = None
            try:
                total = read_json(d, "summary.json", {})["metrics"]["bytes_transferred"]
                if hardware is not None:
                    moved = data_moved(hardware, read_csv(d, "resources.csv"), total)
            except (ValueError, TypeError, KeyError):
                pass
            self.descriptions[rid] = (
                stamp,
                {"setup": setup, "time_split": split, "data_moved": moved},
            )
        return self.descriptions[rid][1]

    @staticmethod
    def outages(d):
        """When resources had no capacity, and what each activity needs; None if not stored."""
        trace = d / "environment_trace.jsonl"
        if not trace.is_file():
            return {}, None
        with trace.open() as lines:
            down = down_times(json.loads(line) for line in lines if line.strip())
        # The execution of a large model is slow to read, and only a dropped link needs it.
        execution = read_json(d, "execution.json") if down else None
        return down, resources_of(execution["activities"]) if execution else None

    def specs(self, rid, brief=False):
        """The resolved inputs of a run and its execution plan.

        The brief form leaves out operators and tensors and shortens the execution plan. It
        is what the timeline and the resource curves need, also for a run whose graphs are
        too large for a browser.
        """
        d = self.directory(rid)
        if not brief:
            size = sum(
                (d / name).stat().st_size
                for name in ("workload.json", "execution.json")
                if (d / name).is_file()
            )
            if size > LARGEST_GRAPHS:
                raise TooLarge(
                    f"The graphs of this run are too large for a browser ({size / 1e6:.0f} MB). "
                    "Its other views work, and its files can be downloaded under Configuration."
                )
        found = {
            name: stored_spec(d, name, model).model_dump(mode="json")
            for name, model in SECTIONS.items()
            if not (brief and name == "workload")
        }
        execution = read_json(d, "execution.json")
        if brief:
            if not (d / "workload.json").is_file():
                raise FileNotFoundError("workload.json")
            # The plan repeats the requests, which saves reading hundreds of megabytes.
            requests = (execution or {}).get("requests")
            if requests is None:
                requests = read_json(d, "workload.json")["requests"]
            found["workload"] = {
                "name": workload_name(d),
                "requests": [{k: r.get(k) for k in ("id", "arrival_s")} for r in requests],
                "operators": [],
                "tensors": [],
            }
            execution = execution and shortened(execution)
        return found | {"execution": execution}

    def timeline(self, rid, start=None, end=None, request=None, search=""):
        d = self.directory(rid)
        rows = read_json(d, "timeline.json")
        if rows is None:
            rows = read_csv(d, "timeline.csv")
            for row in rows:
                for key in ("start_s", "finish_s", "setup_s"):
                    row[key] = float(row[key]) if row.get(key) else None
        return [
            r
            for r in rows
            if (start is None or r.get("finish_s") is None or r["finish_s"] >= start)
            and (end is None or r.get("start_s") is None or r["start_s"] <= end)
            and (not request or r.get("request_id") == request)
            and search.lower() in json.dumps(r).lower()
        ]

    def trace(self, rid, offset=0, limit=200, event_type=None, activity=None, start=None, end=None):
        path = self.artifact(rid, "trace.jsonl")
        rows, total = [], 0
        with path.open() as file:
            for line in file:
                if not line.strip():
                    continue
                row = json.loads(line)
                if (
                    event_type
                    and row["event_type"] != event_type
                    or activity
                    and row.get("activity_id") != activity
                ):
                    continue
                if (
                    start is not None
                    and row["sim_time"] < start
                    or end is not None
                    and row["sim_time"] > end
                ):
                    continue
                if offset <= total < offset + limit:
                    rows.append(row)
                total += 1
        return {"rows": rows, "total": total, "offset": offset, "limit": limit}

    def series(self, rid, start=None, end=None, max_points=2000):
        d = self.directory(rid)
        names = (
            "trace.jsonl",
            "execution.json",
            "config.json",
            "hardware.resolved.yaml",
            "hardware.json",
        )
        stamp = stamps(d / name for name in names)
        if rid not in self.series_cache or self.series_cache[rid][0] != stamp:
            if len(self.series_cache) >= 8:
                self.series_cache.pop(next(iter(self.series_cache)))
            self.series_cache[rid] = (stamp, reconstruct_series(d))
        data = self.series_cache[rid][1]
        output = {**data, "series": [], "downsampled": False}
        for item in data["series"]:
            points = window_points(item["points"], start, end)
            sampled = envelope(points, max_points)
            output["downsampled"] |= len(sampled) < len(points)
            output["series"].append({**item, "points": sampled})
        return output


def window_points(points, start, end):
    if start is None and end is None:
        return points
    selected = [
        p for p in points if (start is None or p[0] >= start) and (end is None or p[0] <= end)
    ]
    before = [p for p in points if start is not None and p[0] < start]
    if before:
        selected.insert(0, [start, before[-1][1]])
    return selected


def envelope(points, maximum):
    """Thin a step curve: per time slice its first, lowest, highest and last point.

    Slices are equal in time, not in number of points. A curve that keeps its value for long
    then always starts from the value it really has, and is inexact only within one slice.
    """
    if len(points) <= maximum:
        return points
    slices = max(1, maximum // 4)
    start, span = points[0][0], points[-1][0] - points[0][0]
    result, chunk, current = [], [], 0
    for point in [*points, None]:
        index = None if point is None else int((point[0] - start) / (span or 1) * slices)
        # The end of the curve belongs to the last slice.
        index = index if index is None else min(index, slices - 1)
        if index != current:
            order = range(len(chunk))
            keep = {
                0,
                len(chunk) - 1,
                min(order, key=lambda j: chunk[j][1]),
                max(order, key=lambda j: chunk[j][1]),
            }
            result.extend(chunk[j] for j in sorted(keep))
            chunk, current = [], index
        chunk.append(point)
    return result


def reconstruct_series(directory):
    hardware_path = directory / "hardware.resolved.yaml"
    if not hardware_path.is_file():
        hardware_path = directory / "hardware.json"
    if not hardware_path.is_file():
        return {
            "series": [],
            "memory_available": False,
            "rates_available": False,
            "reason": "Hardware specification is missing.",
        }
    hardware = parse_spec(hardware_path.read_text(), HardwareSpec)
    resources = {r.id: r for r in hardware.resources}
    config = read_json(directory, "config.json", {})
    execution = read_json(directory, "execution.json", {})
    summary = read_json(directory, "summary.json", {})
    activities = {a["id"]: a for a in execution.get("activities", [])}
    pools = {
        hardware.pool(n.id): resources[n.capacity_resource_id].capacity
        for n in hardware.nodes
        if n.kind == "memory"
    }
    points = {("memory", pool): [[0, 0]] for pool in pools}
    allocations, used = {}, defaultdict(int)
    # Per resource, the rate each running activity draws from it.
    drawn, demands = defaultdict(dict), defaultdict(dict)
    for aid, a in activities.items():
        work = dict(a.get("rate_demands", []))
        for rid, amount in a.get("service_work", []):
            if a["total_work"]:
                work[rid] = work.get(rid, 0) + amount / a["total_work"]
        demands[aid] = work
    rate_resources = {r.id: r.capacity for r in hardware.resources if r.kind == "rate"}
    rate_resources.update(
        {
            r["id"]: r["capacity"]
            for r in execution.get("extra_resources", [])
            if r["kind"] == "rate"
        }
    )
    for rid, capacity in rate_resources.items():
        points["service", rid] = [[0, 0]]
        points["capacity", rid] = [[0, capacity]]
    for process in config.get("capacity_processes", []):
        points["capacity", process["resource_id"]] = [list(p) for p in process["points"]]
    allocation_seen, rate_seen = False, False
    trace = directory / "trace.jsonl"
    if trace.is_file():
        with trace.open() as file:
            for line in file:
                if not line.strip():
                    continue
                event = json.loads(line)
                time, kind = event["sim_time"], event["event_type"]
                if kind in ("ALLOCATED", "FREED"):
                    allocation_seen = True
                    pool, aid = event["pool_id"], event["allocation_id"]
                    if kind == "ALLOCATED":
                        if aid not in allocations:
                            allocations[aid] = (pool, event["allocation_bytes"])
                            used[pool] += event["allocation_bytes"]
                    elif aid in allocations:
                        owner, size = allocations.pop(aid)
                        used[owner] -= size
                    points.setdefault(("memory", pool), [[0, 0]]).append([time, used[pool]])
                aid = event.get("activity_id")
                if kind == "RATE_CHANGED":
                    rate_seen = True
                    rate = event["rate"]
                elif kind == "ACTIVITY_FINISHED":
                    rate = 0
                else:
                    continue
                for rid, demand in demands[aid].items():
                    if rate:
                        drawn[rid][aid] = rate * demand
                    else:
                        drawn[rid].pop(aid, None)
                    total = math.fsum(drawn[rid].values())
                    points.setdefault(("service", rid), [[0, 0]]).append([time, total])
    finish = summary.get("finish_time_s", 0)
    level = config.get("trace_level", "resource_changes")
    memory_available = level != "summary" and (allocation_seen or not pools)
    rates_available = level in ("resource_changes", "debug") and rate_seen and bool(activities)
    output = []
    for (kind, rid), values in points.items():
        if (
            kind == "memory"
            and not memory_available
            or kind in ("service", "capacity")
            and not rates_available
        ):
            continue
        if values[-1][0] < finish:
            values.append([finish, values[-1][1]])
        values = [p for p in values if p[0] <= finish]
        output.append(
            {
                "kind": kind,
                "id": rid,
                "unit": "byte"
                if kind == "memory"
                else resources[rid].unit
                if rid in resources
                else "byte/s",
                "capacity": pools.get(rid) if kind == "memory" else None,
                "points": values,
            }
        )
    return {
        "series": output,
        "memory_available": memory_available,
        "rates_available": rates_available,
        "reason": None
        if memory_available and rates_available
        else "The saved trace does not contain all events required for these curves.",
    }
