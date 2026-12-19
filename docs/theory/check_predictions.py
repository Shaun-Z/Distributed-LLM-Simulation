"""Numerical self-checks of docs/theory/predictions.py. Run from the repository root:

    uv run python docs/theory/check_predictions.py

Part A checks formulas against limits, brute force and Monte Carlo of the abstract model.
Part B checks that the formulas describe the engine's semantics, on toy configurations
that are deliberately different from the study's scenarios (tiny model, made-up devices),
so the study's own results stay an independent test of the frozen pilot table.
"""

from __future__ import annotations

import heapq
import itertools
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import predictions as P  # noqa: E402

FAILED = []


def check(name, got, want, rel=1e-9, abs_tol=1e-12):
    ok = math.isclose(got, want, rel_tol=rel, abs_tol=abs_tol)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: got {got:.6g}, want {want:.6g} (rel {rel:g})")
    if not ok:
        FAILED.append(name)


# --------------------------------------------------------------------------------------
# Part A: formulas against limits, brute force and Monte Carlo
# --------------------------------------------------------------------------------------

M70 = P.Model(80, 8192, 64, 8, 28672, weight_bits=4.5)
MINI = P.Dev(5e12, 100e9, 5e-6)


def part_a_closed_forms():
    print("\nA1. Closed forms and limits")
    n = 600
    step = P.pipeline_step(M70, [MINI], [], seq=1, context=n)
    a, kw, e, f = M70.activation_bytes(), M70.kv_width, M70.act_bytes, M70.intermediate
    act = 19 * a + 6 * kw * e + 2 * f * e + 2 * n * kw * e
    closed = 9 * 80 * MINI.launch_s + (M70.total_weight_bytes() + 80 * act) / MINI.mem_Bps
    check("decode closed form 9*L*l + (W + L*act)/M", step.total_s, closed)
    check("all decode operators memory bound on mini", step.memory_bound_s, step.compute_s)
    hop = ((0.0, math.inf),)
    four = P.pipeline_step(M70, [MINI] * 4, [hop] * 4, seq=1, context=n)
    check("free network: 4 stages equal 1 stage", four.total_s, step.total_s)
    hop = ((0.05, 6.25e6),)
    four = P.pipeline_step(M70, [MINI] * 4, [hop] * 4, seq=1, context=n)
    want = step.total_s + 4 * 0.05 + 3 * a / 6.25e6 + 4 / 6.25e6
    check("hops add S*d + (S-1)*a/B + 4/B", four.total_s, want)
    check("tp p=1 equals single device", P.tp_step(M70, MINI, hop, 1, seq=1, context=n).total_s,
          step.total_s)  # fmt: skip
    check("tp sync rounds p=2", P.tp_sync_rounds(M70, 2), 320)
    d_star = P.tp_break_even_latency(M70, MINI, 2, context=n)
    hop = ((d_star, math.inf),)
    check(
        "tp break-even latency is a root",
        P.tp_step(M70, MINI, hop, 2, seq=1, context=n).total_s,
        P.pipeline_step(M70, [MINI] * 2, [hop] * 2, seq=1, context=n).total_s,
    )
    floor = P.weight_read_floor(M70, [MINI] * 4)
    check("weight-read floor W/M", floor, M70.total_weight_bytes() / 100e9)
    assert floor < four.total_s


def cyclic_queue(stage_s, hop_s, n, tokens=400, visit_fifo=True, ops=20, first=False):
    """Independent toy simulation of N requests circulating through single-server stages.

    visit_fifo=True serves a whole stage visit at a time. False splits each visit into
    ``ops`` equal operators and always starts the operator that became ready first, like
    the engine's FIFO scheduler.
    """
    stages = len(stage_s)
    finish = [[] for _ in range(n)]
    events, seq = [], itertools.count()
    free = [True] * stages
    waiting = [[] for _ in range(stages)]  # heap of (ready time, tie, request, ops left)

    def start(s, now):
        if free[s] and waiting[s]:
            _, _, r, left = heapq.heappop(waiting[s])
            free[s] = False
            part = stage_s[s] if visit_fifo else stage_s[s] / ops
            heapq.heappush(events, (now + part, next(seq), "done", s, r, left - 1))

    for r in range(n):
        heapq.heappush(waiting[0], (0.0, next(seq), r, 1 if visit_fifo else ops))
    start(0, 0.0)
    while events and min(len(f) for f in finish) < tokens:
        now, _, kind, s, r, left = heapq.heappop(events)
        if kind == "done":
            free[s] = True
            if left:
                heapq.heappush(waiting[s], (now, next(seq), r, left))
            else:
                heapq.heappush(
                    events, (now + hop_s[s], next(seq), "arrive", (s + 1) % stages, r, 0)
                )
                if s == stages - 1:
                    finish[r].append(now + hop_s[s])
            start(s, now)
        else:
            heapq.heappush(waiting[s], (now, next(seq), r, 1 if visit_fifo else ops))
            start(s, now)
    if first:
        return statistics.mean(f[0] for f in finish)
    tail = [f[len(f) // 2 :] for f in finish]
    return statistics.mean((t[-1] - t[0]) / (len(t) - 1) for t in tail)


def part_a_queue():
    print("\nA2. Many requests: closed cyclic pipeline (toy queue simulation)")
    stage_s, hop_s = (0.10, 0.07, 0.13, 0.09), (0.05, 0.02, 0.08, 0.03)
    for n in (1, 2, 4, 5, 8, 16):
        want = P.closed_pipeline(stage_s, hop_s, n)["tpot_s"]
        check(f"visit-FIFO TPOT, N={n}", cyclic_queue(stage_s, hop_s, n), want, rel=1e-6)
    for n in (2, 4, 8):
        # Operator interleaving: the first token of a simultaneous start is clumped, the
        # long run is not (the group drifts apart by about one operator per stage visit).
        upper = P.clumped_pipeline(stage_s, hop_s, n)["tpot_s"]
        want = P.closed_pipeline(stage_s, hop_s, n)["tpot_s"]
        got = cyclic_queue(stage_s, hop_s, n, visit_fifo=False, first=True)
        inside = 0.8 * upper <= got <= upper * (1 + 1e-9)
        print(f"{'PASS' if inside else 'FAIL'}  operator-interleaved, first token, N={n}: "
              f"{got:.4g} within [0.8, 1] x clumped {upper:.4g} (steady {want:.4g})")  # fmt: skip
        if not inside:
            FAILED.append(f"clumped first token N={n}")
        got = cyclic_queue(stage_s, hop_s, n, tokens=2000, visit_fifo=False)
        check(f"operator-interleaved, long run, N={n}", got, want, rel=0.03)
    print("\nA3. Layer splits against brute force")
    rng = random.Random(1)
    for trial in range(30):
        stages, layers = rng.randint(2, 4), rng.randint(6, 12)
        c = [rng.uniform(0.5, 3) for _ in range(stages)]
        caps = [rng.randint(2, layers) for _ in range(stages)]
        best_x, best_l = math.inf, math.inf
        for split in itertools.product(range(layers + 1), repeat=stages):
            if sum(split) == layers and all(n <= cap for n, cap in zip(split, caps, strict=True)):
                best_x = min(best_x, max(n * x for n, x in zip(split, c, strict=True)))
                if min(split) >= 1:
                    best_l = min(best_l, sum(n * x for n, x in zip(split, c, strict=True)))
        split, tau = P.throughput_split(c, caps, layers)
        if split is None:
            assert best_x == math.inf
            continue
        assert sum(split) == layers
        assert all(0 <= n <= cap for n, cap in zip(split, caps, strict=True))
        if not math.isclose(tau, best_x, rel_tol=1e-12):
            FAILED.append(f"throughput_split trial {trial}")
        lat = P.latency_split(c, caps, layers)
        if lat is None:
            assert best_l == math.inf
            continue
        got = sum(n * x for n, x in zip(lat, c, strict=True))
        if not math.isclose(got, best_l, rel_tol=1e-12):
            FAILED.append(f"latency_split trial {trial}")
    print("PASS  throughput_split and latency_split match brute force on 30 random cases"
          if not any("split" in f for f in FAILED) else "FAIL  split optimisers")  # fmt: skip


def part_a_markov():
    print("\nA4. Markov-modulated link")
    rate, lam, mu, nbytes = 1e6, 0.4, 1.5, 3e6
    rng = random.Random(7)
    samples = []
    for _ in range(40000):
        link = P.MarkovLink((rate, 0.0), ((0, lam), (mu, 0)), rng)
        samples.append(link.finish(0.0, nbytes))
    mean, var = P.onoff_transfer_moments(nbytes, rate, lam, mu)
    check("on/off transfer mean vs Monte Carlo", statistics.mean(samples), mean, rel=0.01)
    check("on/off transfer variance vs Monte Carlo", statistics.variance(samples), var, rel=0.05)
    ode = P.markov_transfer_mean(nbytes, (rate, 0.0), ((0, lam), (mu, 0)), 0)
    check("general CTMC mean (ODE) vs on/off closed form", ode, mean, rel=1e-6)
    stat_mean, _ = P.onoff_transfer_moments(nbytes, rate, lam, mu, "stationary")
    pi = P.stationary(((0, lam), (mu, 0)))
    check("stationary start", P.markov_transfer_mean(nbytes, (rate, 0.0), ((0, lam), (mu, 0)), pi),
          stat_mean, rel=1e-6)  # fmt: skip
    caps = (1e6, 2e5, 0.0)
    rates = ((0, 0.8, 0.1), (1.0, 0, 0.3), (0.7, 0.2, 0))
    samples = []
    for _ in range(40000):
        samples.append(P.MarkovLink(caps, rates, rng).finish(0.0, nbytes))
    check("3-state CTMC mean (ODE) vs Monte Carlo", P.markov_transfer_mean(nbytes, caps, rates, 0),
          statistics.mean(samples), rel=0.01)  # fmt: skip
    # Limits: slow switching -> time at the initial rate; fast switching -> mean capacity.
    # (With a zero-capacity state this limit fails: rare, very long outages keep the mean
    # above a / c(initial) however slow the switching. The limit needs positive capacities.)
    up = (1e6, 2e5, 5e4)
    slow = P.markov_transfer_mean(nbytes, up, [[x * 1e-6 for x in r] for r in rates], 1)
    check("frozen-link limit a / c(initial), no outage state", slow, nbytes / up[1], rel=1e-4)
    fast_rates = [[x * 1e3 for x in r] for r in rates]
    pi = P.stationary(fast_rates)
    mean_cap = sum(p * c for p, c in zip(pi, caps, strict=True))
    fast = P.markov_transfer_mean(nbytes, caps, fast_rates, 0)
    check("fast-switching limit a / mean capacity", fast, nbytes / mean_cap, rel=5e-3)

    print("\nA5. TPOT of a pipeline with on/off links (abstract Monte Carlo)")
    stage_s, d, a = (0.1, 0.1, 0.1, 0.1), 0.03, 16384
    for label, lam, mu in (("long outages", 0.02, 0.2), ("short outages", 0.5, 20.0)):
        hops = [(d, a, (rate, 0.0), ((0, lam), (mu, 0)))] * 4
        runs = P.simulate_markov_pipeline(stage_s, hops, tokens=64, reps=4000, seed=3)
        t0 = sum(stage_s) + 4 * (d + a / rate)
        links = [(a / rate, lam, mu)] * 4
        tpots = sorted(statistics.mean(r) for r in runs)
        check(f"{label}: mean TPOT", statistics.mean(tpots), P.onoff_tpot_mean(t0, links), rel=0.03)
        check(f"{label}: p95 TPOT over requests", tpots[int(0.95 * len(tpots)) - 1],
              P.onoff_tpot_quantile(t0, links, 64, 0.95), rel=0.10)  # fmt: skip
        itl = sorted(x for r in runs for x in r)
        check(f"{label}: p99 inter-token time", itl[int(0.99 * len(itl)) - 1],
              P.onoff_itl_quantile(t0, links, 0.99), rel=0.10)  # fmt: skip
        # Stationary start, a prefill step, and the longest gap of each request.
        pre_stage, pre_bytes = (0.9, 0.9, 0.9, 0.9), [256 * a, 256 * a, 256 * a, 4]
        full = P.simulate_markov_request(stage_s, hops, 64, 6000, 9, "stationary",
                                         prefill=(pre_stage, pre_bytes))  # fmt: skip
        ttft0 = sum(pre_stage) + 4 * d + sum(pre_bytes) / rate
        want = P.onoff_ttft_mean(ttft0, [(b / rate, lam, mu) for b in pre_bytes])
        check(f"{label}: mean TTFT, stationary start", statistics.mean(t for t, _ in full),
              want, rel=0.02)  # fmt: skip
        gaps = sorted(max(itl) for _, itl in full)
        clean = sum(max(r) < t0 + 1e-9 for r in runs) / len(runs)
        check(f"{label}: P(request never stalls)", clean, P.onoff_p_no_stall(t0, links, 64),
              rel=0.15, abs_tol=0.002)  # fmt: skip
        check(f"{label}: mean longest gap", statistics.mean(gaps),
              P.onoff_longest_gap_mean(t0, links, 64), rel=0.10)  # fmt: skip
        check(f"{label}: p95 longest gap", gaps[int(0.95 * len(gaps)) - 1],
              P.onoff_longest_gap_quantile(t0, links, 64, 0.95), rel=0.10)  # fmt: skip
    one = [(d, a, (rate, 0.0), ((0, 0.3), (2.0, 0)))] + [(d, a, (rate,), ((0,),))] * 3
    runs = P.simulate_markov_pipeline(stage_s, one, tokens=200, reps=4000, seed=5)
    got = statistics.mean(x for r in runs for x in r[20:])
    want = P.onoff_tpot_mean(sum(stage_s) + 4 * (d + a / rate), [(a / rate, 0.3, 2.0)])
    check("single fluctuating hop: exact mean", got, want, rel=0.01)


def part_a_churn():
    print("\nA6. Device departure")
    ttft, tpot, tokens, hazard, rec = 15.0, 0.5, 200, 8 / 1800, 20.0
    want = P.churn_completion(ttft, tpot, tokens, 8, 1 / 1800, rec, 1.0)
    got = P.simulate_churn(ttft, tpot, tokens, hazard, rec, ttft, 60000, 11)
    check("expected completion time vs Monte Carlo", got, want["expected_s"], rel=0.01)
    none = P.churn_completion(ttft, tpot, tokens, 8, 0.0, rec)
    check("no departures: goodput ratio 1", none["goodput_ratio"], 1.0)


# --------------------------------------------------------------------------------------
# Part B: the engine itself, on toy configurations
# --------------------------------------------------------------------------------------


def part_b():
    from distributed_llm_simulation import Lowerer, SimulationConfig, Simulator
    from distributed_llm_simulation.models.network import CapacityProcess
    from distributed_llm_simulation.spec import PlacementPlan, WorkloadSpec
    from distributed_llm_simulation.workloads import (
        TransformerConfig,
        TransformerWorkloadBuilder,
        llm_metrics,
    )
    from experiments.scenarios import (
        Device,
        DeviceClass,
        Link,
        build_hardware,
        compute_id,
        pool_ids,
    )

    toy = dict(layers=6, hidden=64, heads=4, kv_heads=2, intermediate=128, weight_bits=4.5)
    model = P.Model(**toy)
    uma = DeviceClass("toy_uma", 10**7, 2e6, 3e7, 4e4, 5e-6)
    slow = DeviceClass("toy_slow", 10**7, 1.2e6, 9e6, 4e4, 7e-6)
    gpu = DeviceClass("toy_gpu", 10**7, 8e6, 2e8, 4e4, 5e-6, 10**7, 1e6, 5e5)
    link = Link("toy", 0.03, 2e4, 5e4)

    def run(
        devices, config, *, scheduler=None, processes=(), split=None, tp=False, mutate=None,
        policy="fifo",
    ):  # fmt: skip
        hardware = build_hardware("toy", devices)
        ids = range(len(devices))
        stages = (
            (tuple(compute_id(i) for i in ids),) if tp else tuple((compute_id(i),) for i in ids)
        )
        pools = (
            (tuple(pool_ids(i, d)[0] for i, d in enumerate(devices)),)
            if tp
            else tuple((pool_ids(i, d)[0],) for i, d in enumerate(devices))
        )
        workload, plan = TransformerWorkloadBuilder(config).build(
            stages=stages, pools=pools, layers_per_stage=split
        )
        if mutate:
            workload, plan = mutate(workload, plan)
        execution = Lowerer(hardware).compile(workload, plan)
        sim = SimulationConfig(
            network_mode="fluid",
            scheduler=policy,
            capacity_processes=processes,
            trace_level="summary",
            check_invariants=False,
        )
        chosen = scheduler(execution) if scheduler else None
        result = Simulator(hardware, scheduler=chosen, config=sim).run(execution)
        assert result.status == "SUCCESS", result.failure_reason
        return result, llm_metrics(result)

    print("\nB1. Engine, one request, pipeline of 3 unequal devices (toy)")
    devices = (Device(gpu, link, 0), Device(uma, link, 1), Device(slow, link, 2))
    devs, hops, _ = P.from_scenario(devices)
    for split in (None, (3, 2, 1)):
        _, metrics = run(
            devices, TransformerConfig(**toy, prompt_length=24, decode_steps=5), split=split
        )
        row = metrics["requests"][0]
        want = P.pipeline_request(model, devs, hops, prompt_length=24, decode_steps=5, split=split)
        check(f"TTFT split={split}", row["ttft_s"], want["ttft_s"])
        check(f"TPOT split={split}", row["tpot_s"], want["tpot_s"])
        check(f"last ITL split={split}", row["itl_s"][-1], want["itl_s"][-1])

    print("\nB2. Engine, tensor parallelism on equal devices (toy)")
    fast = Link("toy_fast", 0.03, 2e8, 5e8)
    for label, tp_link, lo, hi in (("latency-dominated", fast, 0.9999, 1.0001),
                                   ("bandwidth-dominated", link, 0.95, 1.45)):  # fmt: skip
        for p, layers in ((2, 6), (3, 6), (4, 4)):
            tp_toy = dict(toy, layers=layers, heads=12, kv_heads=12, hidden=96, intermediate=144)
            tp_model = P.Model(**tp_toy)
            devices = tuple(Device(uma, tp_link, i) for i in range(p))
            devs, hops, _ = P.from_scenario(devices)
            config = TransformerConfig(**tp_toy, prompt_length=12, decode_steps=3)
            _, metrics = run(devices, config, tp=True)
            row = metrics["requests"][0]
            pre = P.tp_step(tp_model, devs[0], hops[0], p, seq=12, context=12).total_s
            dec = statistics.mean(
                P.tp_step(tp_model, devs[0], hops[0], p, seq=1, context=12 + k).total_s
                for k in (1, 2, 3)
            )
            for name, got, want in (("TTFT", row["ttft_s"], pre), ("TPOT", row["tpot_s"], dec)):
                ok = lo * want <= got <= hi * want
                print(f"{'PASS' if ok else 'FAIL'}  TP p={p} {label} {name}: engine {got:.6g}, "
                      f"formula {want:.6g}, allowed ratio [{lo}, {hi}]")  # fmt: skip
                if not ok:
                    FAILED.append(f"TP p={p} {label} {name}")

    print("\nB3. Engine, single device re-reading spilled weights (toy)")
    for cls in (uma, gpu):
        device = Device(cls, link, 0)
        budget = 0.55 * model.total_weight_bytes()

        def spill(workload, plan, device=device, budget=budget):
            work, net, ssd = pool_ids(0, device)
            home = net if device.device_class.host_memory_bytes else ssd
            used, spilled, tensors = 0, [], []
            for tensor in workload.tensors:
                if tensor.id.startswith("weights/"):
                    if used + tensor.storage_bytes <= budget:
                        used += tensor.storage_bytes
                    else:
                        spilled.append(tensor.id)
                        tensor = tensor.model_copy(update={"initial_pool_ids": (home,)})
                tensors.append(tensor)
            workload = WorkloadSpec.model_validate(
                {**workload.model_dump(), "tensors": [t.model_dump() for t in tensors]}
            )
            plan = PlacementPlan.model_validate(
                {**plan.model_dump(), "reload_tensor_ids": tuple(spilled)}
            )
            return workload, plan

        _, metrics = run(
            (device,), TransformerConfig(**toy, prompt_length=24, decode_steps=4), mutate=spill
        )
        row = metrics["requests"][0]
        devs, _, reloads = P.from_scenario((device,))
        pre, _ = P.spill_step(model, devs[0], reloads[0], budget, seq=24, context=24)
        dec = [
            P.spill_step(model, devs[0], reloads[0], budget, seq=1, context=24 + k)[0].total_s
            for k in (1, 2, 3, 4)
        ]
        check(f"spill {cls.name} TTFT", row["ttft_s"], pre.total_s)
        check(f"spill {cls.name} TPOT", row["tpot_s"], sum(dec) / 4)

    print("\nB4. Engine, several requests in flight (toy, 4 equal devices)")

    class VisitFIFO:
        """Serve one request's whole stage visit before another's: order operators by the
        time their (request, step, device) visit first became ready. The zero-time emit
        belongs to the last stage's visit; left out, it queues behind the next request."""

        def __init__(self, execution):
            self.first, self.keys = {}, {}
            for a in execution.activities:
                if a.kind != "compute" or not a.op_id:
                    continue
                part = a.op_id.split("/")[1]
                step = part.replace("emit", "step") if part.startswith(("step", "emit")) else None
                if step:
                    self.keys[a.id] = (a.request_id, step, tuple(sorted(dict(a.slot_demands))))

        def propose(self, snapshot):
            order = []
            for c in snapshot.candidates:
                key = self.keys.get(c.id)
                if key is None:
                    order.append((c.ready_s, "", c.id))
                    continue
                first = self.first.setdefault(key, (c.ready_s, c.id))
                order.append((first[0], first[1], c.id))
            return tuple(aid for *_, aid in sorted(order))

    near = Link("toy_near", 0.004, 2e5, 5e5)  # stage time dominates, as in the study
    devices = tuple(Device(uma, near, i) for i in range(4))
    devs, hops, _ = P.from_scenario(devices)
    small = dict(toy, layers=4)
    small_model = P.Model(**small)
    steps = 14
    early = P.pipeline_step(small_model, devs, hops, seq=1, context=7)
    late = P.pipeline_step(small_model, devs, hops, seq=1, context=6 + steps - 3)
    print(f"      fill point N* = {late.total_s / max(late.stage_s):.1f}")
    for n in (1, 2, 4, 6, 8):
        config = TransformerConfig(**small, prompt_length=6, decode_steps=steps, microbatches=n)
        closed = P.closed_pipeline(late.stage_s, late.hop_s, n)["tpot_s"]
        _, metrics = run(devices, config, scheduler=VisitFIFO)
        tail = statistics.mean(statistics.mean(r["itl_s"][-6:]) for r in metrics["requests"])
        check(f"N={n} visit FIFO: last inter-token times", tail, closed, rel=0.02)
        _, metrics = run(devices, config)
        first = statistics.mean(r["itl_s"][0] for r in metrics["requests"])
        tail = statistics.mean(statistics.mean(r["itl_s"][-6:]) for r in metrics["requests"])
        check(f"N={n} engine FIFO: last inter-token times", tail, closed, rel=0.03)
        if n in (2, 4):
            _, metrics = run(devices, config, policy="critical_rank")
            tail = statistics.mean(statistics.mean(r["itl_s"][-6:]) for r in metrics["requests"])
            clumped = P.clumped_pipeline(late.stage_s, late.hop_s, n)["tpot_s"]
            check(f"N={n} engine critical_rank: last inter-token times (group)", tail, clumped,
                  rel=0.02)  # fmt: skip
        lo = P.closed_pipeline(early.stage_s, early.hop_s, n)["tpot_s"]
        hi = P.clumped_pipeline(early.stage_s, early.hop_s, n)["tpot_s"]
        inside = 0.98 * lo <= first <= 1.02 * hi
        print(f"{'PASS' if inside else 'FAIL'}  N={n} engine FIFO: first inter-token time "
              f"{first:.4g} within [steady {lo:.4g}, clumped {hi:.4g}]")  # fmt: skip
        if not inside:
            FAILED.append(f"engine FIFO first token N={n}")

    print("\nB5. Engine, link outage semantics (toy, 2 devices, deterministic trace)")
    devices = tuple(Device(uma, link, i) for i in range(2))
    devs, hops, _ = P.from_scenario(devices)
    config = TransformerConfig(**toy, prompt_length=6, decode_steps=3)
    base, base_metrics = run(devices, config)
    ttft = base_metrics["requests"][0]["ttft_s"]
    itl = base_metrics["requests"][0]["itl_s"][0]
    # Uplink of device 0 is down from just after TTFT for 5 s: the next forward hop waits.
    outage = CapacityProcess(
        resource_id="d0/up", points=((0.0, 2e4), (ttft + 1e-6, 0.0), (ttft + 5.0, 2e4))
    )
    _, metrics = run(devices, config, processes=(outage,))
    row = metrics["requests"][0]
    stage0 = P.pipeline_step(model, devs, hops, seq=1, context=7).stage_s[0]
    # The transfer starts after stage 0, pays its latency during the outage, then waits.
    check("outage delays exactly until capacity returns", row["itl_s"][0],
          5.0 + (itl - stage0 - hops[0][0][0]), rel=1e-6)  # fmt: skip
    check("TTFT unaffected", row["ttft_s"], ttft)


def main():
    part_a_closed_forms()
    part_a_queue()
    part_a_markov()
    part_a_churn()
    if "--no-engine" not in sys.argv:
        part_b()
    print(f"\n{len(FAILED)} failed" + (": " + "; ".join(FAILED) if FAILED else ""))
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
