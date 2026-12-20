from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import model_serializer

from ..models.network import CapacityProcess, LatencyProcess
from ..spec.base import Count, NonNegative, Spec


class SimulationConfig(Spec):
    network_mode: Literal["exclusive", "fluid"] = "exclusive"
    scheduler: Literal["fifo", "critical_rank", "memory_aware"] = "fifo"
    seed: int = 0
    activity_order: tuple[str, ...] = ()
    capacity_processes: tuple[CapacityProcess, ...] = ()
    latency_processes: tuple[LatencyProcess, ...] = ()
    max_sim_time: NonNegative = 1e9
    max_events: Count = 1000000
    max_same_time_transitions: Count = 100000
    check_invariants: bool = True
    trace_level: Literal["summary", "activities", "resource_changes", "debug"] = "resource_changes"

    @model_serializer(mode="wrap")
    def omit_unused_latency(self, handler):
        """Keep the hash and saved form of configurations that predate latency traces."""
        data = handler(self)
        if not self.latency_processes:
            data.pop("latency_processes", None)
        return data


@dataclass
class ActivityState:
    remaining_work: float
    state: str = "WAITING"
    rate: float = 0
    generation: int = 0
    ready_s: float | None = None
    start_s: float | None = None
    active_s: float | None = None  # end of the startup phase
    end_s: float | None = None
    served: float = 0
    extra_latency_s: float = 0


@dataclass(frozen=True)
class RunResult:
    status: str
    makespan_s: float | None
    finish_time_s: float
    metrics: dict
    resources: tuple[dict, ...]
    requests: tuple[dict, ...]
    trace: tuple[dict, ...]
    timeline: tuple[dict, ...]
    failure_reason: str | None = None
    failure_snapshot: dict | None = None
    assumptions: tuple[str, ...] = ()
