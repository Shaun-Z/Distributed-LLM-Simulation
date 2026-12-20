"""Numerical self-checks of docs/theory/predictions.py. Run from the repository root:

    uv run python docs/theory/check_predictions.py

Part A checks formulas against limits, brute force and Monte Carlo of the abstract model.
Part B checks that the formulas describe the engine's semantics, on toy configurations
that are deliberately different from the study's scenarios (tiny model, made-up devices),
so the study's own results stay an independent test of the frozen pilot table.

Not part of the checks, because they are slow: one full-length engine round of the lone
desktop's mixed method (section 14), with the layers kept and re-read, the batch size, the
number of batches, the output tokens and optionally the bus speed in GB/s:

    uv run python docs/theory/check_predictions.py --mixed 44 14 11 2 65
    uv run python docs/theory/check_predictions.py --mixed 42 15 11 2 256

The first takes about 4 minutes, the second more than an hour and about 4.5 GB of memory.
"""

from __future__ import annotations

import heapq
import itertools
import math
import random
import statistics
import sys
from dataclasses import replace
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


def part_a_supplement():
    print("\nA8. Exact break-even, CPU overflow, departures with a growing context")
    gpu, cpu = P.Dev(30e12, 400e9, 5e-6), P.Dev(1e12, 50e9, 5e-6)
    base = P.gpu_cpu_offload(M70, gpu, cpu, 20e9, 45, prompt_length=256, decode_steps=8)
    for count in (2, 4):
        zero = P.pipeline_request(
            M70, [gpu] * count, [((0.0, 12.5e6),)] * count, prompt_length=256, decode_steps=8
        )
        for metric in ("tpot_s", "ttft_s"):
            d = P.break_even_latency_exact(base[metric], zero[metric], count)
            at = P.pipeline_request(
                M70, [gpu] * count, [((d, 12.5e6),)] * count, prompt_length=256, decode_steps=8
            )
            check(f"x{count}: at the break-even latency {metric} equals the baseline", at[metric],
                  base[metric])  # fmt: skip
    a, b = P.cpu_prefill_coefficients(M70, gpu, 50e9, 5e-6, 20e9, 45, 256)
    for rate in (0.5e12, 4e12):
        got = P.gpu_cpu_offload(
            M70, gpu, P.Dev(rate, 50e9, 5e-6), 20e9, 45, prompt_length=256, decode_steps=1
        )["ttft_s"]
        check(f"CPU {rate / 1e12} TFLOP/s: TTFT = A + B / F", a + b / rate, got, rel=1e-3)
    args = (15.0, 0.5, 200, 8, 1 / 1800, 20.0)
    flat = P.churn_completion(*args)
    check("departures: growth vanishes for a very long prompt",
          P.churn_completion(*args, prompt_length=10**9)["expected_s"], flat["expected_s"],
          rel=1e-6)  # fmt: skip
    grown = P.churn_completion(*args, prompt_length=200)
    slower = grown["expected_s"] > flat["expected_s"]
    check("departures: a growing context only adds time", float(slower), 1.0)
    # Second-order form used before the review: t * exp(L (y + t / 2)) per token.
    hazard, y, t = 8 / 1800, 20.0 + 15.0, 0.5
    exact = math.exp(hazard * y) * math.expm1(hazard * t) / hazard
    check("departures: old per-token form agrees to second order", t * math.exp(hazard * (y + t / 2)),
          exact, rel=1e-6)  # fmt: skip


def part_a_totals():
    print("\nA10. Speed with the prompts included, and splitting over unequal devices")
    gpu = P.Dev(30e12, 400e9, 5e-6, 24e9)
    for label, devs, loads in (
        ("4 minis", [MINI] * 4, ((2, 4), (1, 9), (4, 1))),
        ("2 gpu_desktops", [gpu] * 2, ((9, 4), (3, 4), (11, 3))),
    ):
        hops = [((0.03, 12.5e6),)] * len(devs)
        worst = 0.0
        for batch, groups in loads:
            for out in (32, 65, 256):
                r = P.batched_point(M70, devs, hops, prompt_length=256, decode_steps=out - 1,
                                    batch=batch, groups=groups)  # fmt: skip
                approx = P.total_tokens_per_s(batch, groups, r["ttft_last_s"], r["tpot_s"], out)
                worst = max(worst, abs(approx / r["run_tokens_per_s"] - 1))
        check(f"{label}: closed form of the total speed vs replay (max relative error)", worst,
              0.0, abs_tol=0.015)  # fmt: skip
    shared, alone = (9, 4, 29.6, 0.2), (15, 1, 18.6, 0.93)
    check("advantage tends to the ratio of steady speeds",
          P.sharing_advantage(shared, alone, 2, 10**9),
          P.sharing_advantage(shared, alone, 2, math.inf), rel=1e-6)  # fmt: skip
    rng, worst = random.Random(21), 0.0
    for _ in range(2000):
        stages, layers = rng.randint(2, 5), rng.randint(6, 40)
        devs = [
            P.Dev(10 ** rng.uniform(11, 14), 10 ** rng.uniform(10, 12), 10 ** rng.uniform(-6, -2))
            for _ in range(stages)
        ]
        cuts = sorted(rng.sample(range(1, layers), stages - 1))
        split = [b - a for a, b in itertools.pairwise([0, *cuts, layers])]
        model = P.Model(layers, 4096, 32, 8, 14336, weight_bits=4.5)
        batch = rng.choice((1, 4, 16, 64))
        step = P.fused_step(model, devs, [((0.0, 1e15),)] * stages, seq=1, context=300,
                            split=split, batch=batch)  # fmt: skip
        copies = sum(1 / P.fused_step(model, [d], [], seq=1, context=300, batch=batch).total_s
                     for d in devs)  # fmt: skip
        worst = max(worst, 1 / max(step.stage_s) / copies)
    check("unequal devices: split never above one copy each, 2000 random draws",
          float(worst <= 1 + 1e-12), 1.0)  # fmt: skip
    m8 = P.Model(32, 4096, 32, 8, 14336, weight_bits=4.5)
    step = P.fused_step(m8, [gpu, MINI], [((2e-4, 12.5e6),)] * 2, seq=1, context=272, split=(31, 1))
    split_tpot = P.closed_pipeline(step.stage_s, step.hop_s, 2)["tpot_s"]
    slow_copy = P.fused_step(m8, [MINI], [], seq=1, context=272).total_s
    check("unequal devices: a split can beat the slower copy's time per token",
          float(split_tpot < slow_copy), 1.0)  # fmt: skip


def part_a_lone_desktop():
    print("\nA11. Lone desktop with a faster bus or faster main memory")
    gpu, cpu = P.Dev(30e12, 400e9, 5e-6, 24e9), P.Dev(1e12, 50e9, 5e-6)
    bus = ((5e-6, 20e9),)
    args = dict(prompt_length=256, output_tokens=65, batch=7)
    one = P.lone_round(M70, gpu, cpu, bus, 45, 0, **args)
    two = P.hybrid_round(M70, gpu, cpu, bus, 45, **args)
    for key in ("ttft_s", "tpot_s", "run_tokens_per_s"):
        check(f"no layer re-read: equals hybrid_round, {key}", one[key], two[key])
    for out, shared in ((65, 55.36), (256, 114.46)):
        limits = dict(prompt_length=256, output_tokens=out, ttft_max_s=30, tpot_max_s=1)
        near = P.spill_best_total(M70, gpu, ((5e-6, 100e9),), 24e9, **limits)
        _, spilled, _ = P.spill_plan(M70, 24e9 - near[4])
        closed = P.bus_break_even(shared, 2, near[1], out, spilled, near[2] - spilled / 100e9,
                                  near[3] - spilled / 100e9)  # fmt: skip
        at = P.spill_best_total(M70, gpu, ((5e-6, closed),), 24e9, **limits)
        check(f"{out} tokens: at the closed-form bus speed two alone equal sharing", 2 * at[0],
              shared, rel=0.01)  # fmt: skip


def part_a_calibration():
    print("\nA12. Real devices calibrated from published benchmarks")
    import calibration as C

    small, large = C.model(C.LLAMA2_7B, C.Q4_0), C.model(C.LLAMA2_7B, C.F16)
    for name, larger in (("Mac mini M4 16 GB", 7.43), ("Mac mini M6 32 GB", 11.59),
                         ("Mac mini M5 Pro 64 GB", 21.39)):  # fmt: skip
        d = C.device(name)
        rate, prompt = C.DEVICES[name][:2]
        check(f"{name}: 7B Q4_0 token/s", 1 / C.decode_s(small, d), rate, rel=1e-6)
        check(f"{name}: 7B F16 token/s", 1 / C.decode_s(large, d), larger, rel=1e-6)
        check(f"{name}: 7B Q4_0 prompt token/s", 512 / C.prompt_s(small, d), prompt, rel=1e-6)
    d = C.device("RTX 4090 desktop")
    check("RTX 4090: 8B F16 token/s over 512 tokens",
          1 / C.decode_s(C.model(C.LLAMA3_8B, C.F16), d, 512), 54.84, rel=1e-4)  # fmt: skip

    m = C.LARGER
    check("405B: bytes of the layers (126 layers, 4.5 bit)", m.layers * m.layer_weight_bytes(),
          126 * 16384 * (16384 + 2048 + 16384 + 3 * 53248) * 4.5 / 8, rel=1e-4)  # fmt: skip
    for name, count in C.LARGER_GROUPS:
        times = [C.larger_group(name, count, d)[1] for d in (0.005, 0.1)]
        check(f"405B on {count} x {name}: time per token grows by {count} one-way delays",
              times[1] - times[0], count * 0.095, rel=1e-6)  # fmt: skip
        check(f"405B on {count} x {name}: it fits", float(C.larger_group(name, count, 0.03)[2] > 0), 1.0)  # fmt: skip
        room = C.device(name).mem_bytes
        check(f"405B on {name}: one device cannot hold it",
              float(m.layers * m.layer_weight_bytes() > room), 1.0)  # fmt: skip
    _, factors = C.parallel_factors("RTX 3090")
    check("batch correction: 1 for one sequence", C.batch_slowdown(1), 1.0, rel=1e-3)
    check("batch correction: the measured value at 16", C.batch_slowdown(16), factors[4])
    # a step of 32 sequences published at 1.344 s / 128
    d = C.parallel_factors("RTX 3090")[0]
    step = C.PHI4_MINI.layers * sum(
        P.layer_time(C.PHI4_MINI, P.slower(d, C.batch_slowdown(32)), 1, 192, batch=32)[:2]
    )
    check("batch correction: reproduces the published step of 32 sequences", step, 1.344 / 128)
    factor = C.batch_slowdown(256, largest=256)
    step = C.PHI4_MINI.layers * sum(
        P.layer_time(C.PHI4_MINI, P.slower(d, factor), 1, 192, batch=256)[:2]
    )
    check("batch correction: reproduces the published step of 256 sequences", step, 9.583 / 128)
    # the new options at their neutral value give the committed predictions
    job = ("RTX 4090 desktop", 65, 160, 160, None, 60e9, None)
    check("two RTX 4090 sharing, as in the committed table", C.limited_load(("share", *job))[0],
          125.1, rel=5e-4)  # fmt: skip
    check("one RTX 4090 re-reading, as in the committed table", C.limited_load(("reread", *job))[0],
          65.6, rel=1e-3)  # fmt: skip
    measured = C.parallel_factors("desktop processor (285K)")[0]
    check("desktop processor: arithmetic rate derived from the benchmark", C.DESKTOP.flops,
          measured.flops, rel=0.01)  # fmt: skip
    check("desktop processor: main memory derived from the benchmark", C.DESKTOP.mem_Bps,
          measured.mem_Bps, rel=0.01)  # fmt: skip
    gpu, link = C.device("RTX 4090 desktop"), C.bus("RTX 4090 desktop")
    sizes = dict(prompt_length=256, output_tokens=65, batch=8, replay=False)
    steps = [
        P.lone_round(C.STUDY, gpu, C.DESKTOP, link, 50, 0, slow=a, slow_cpu=b, **sizes)["tpot_s"]
        for a, b in ((1.0, None), (2.0, 1.0), (1.0, 2.0), (2.0, None))
    ]
    check("slowing the card and the processor adds up", steps[1] + steps[2] - steps[0], steps[3])


def part_a_instability():
    print("\nA9. Random delay, disconnections, and the workbench's label")
    gpu = P.Dev(30e12, 400e9, 5e-6)
    hop = ((0.03, 12.5e6),)
    count, steps = 2, 32
    devs, hops = [gpu] * count, [hop] * count
    readings, times = P.jitter_readings(M70, devs, hops, prompt_length=256, decode_steps=steps)
    ttft0, t0 = times[0], (times[-1] - times[0]) / steps
    limits = (ttft0 + 0.25, t0 + 0.04)
    for extra, normal, event in ((0.2, 20.0, 2.0), (0.05, 3.0, 1.0)):
        exact = P.jitter_exact(readings, times, count, extra, normal, event, *limits)
        runs = P.simulate_unstable(
            M70, devs, hops, prompt_length=256, decode_steps=steps, kind="jitter",
            normal_s=normal, event_s=event, extra_s=extra, reps=12000, seed=5,
        )  # fmt: skip
        tag = f"delay +{extra} s, {event:g} s every {normal:g} s"
        check(f"{tag}: exact share within limits vs Monte Carlo", exact["pass"],
              P.pass_fraction(runs, *limits)["fraction"], rel=0, abs_tol=0.015)  # fmt: skip
        check(f"{tag}: exact mean TPOT vs Monte Carlo", exact["tpot_mean_s"],
              statistics.mean(r[1] for r in runs), rel=0.005)  # fmt: skip
        share = event / (normal + event)
        check(f"{tag}: exact mean TTFT = ttft0 + hops * share * extra", exact["ttft_mean_s"],
              ttft0 + count * share * extra)  # fmt: skip
        below = exact["tpot_mean_s"] < P.jitter_tpot_mean(t0, count, extra, normal, event)
        check(f"{tag}: mean TPOT below the time-average value", float(below), 1.0)
    slow = P.jitter_exact(readings, times, count, 0.2, 2e6, 2e5, *limits)["pass"]
    check("events far longer than a request: the frozen limit", slow,
          P.jitter_pass_limit(ttft0, t0, count, 0.2, 2e6, 2e5, *limits), rel=1e-4)  # fmt: skip
    fast = P.jitter_exact(readings, times, count, 0.01, 2e-4, 2e-5)["tpot_mean_s"]
    check("events far shorter than a token: mean TPOT is the time average", fast,
          P.jitter_tpot_mean(t0, count, 0.01, 2e-4, 2e-5), rel=1e-4)  # fmt: skip
    check("no extra delay: always within limits that the steady values meet",
          P.jitter_exact(readings, times, count, 0.0, 20, 2, *limits)["pass"], 1.0)  # fmt: skip
    check("no extra delay: never within limits that the steady values miss",
          P.jitter_exact(readings, times, count, 0.0, 20, 2, ttft0 - 0.1, t0 + 1)["pass"], 0.0)  # fmt: skip

    def idealised(devices, normal, event, work, slack, start, reps=40000):
        """Brute force: work advances only while every device is online."""
        rng, within = random.Random(1), 0
        share = event / (normal + event)
        for _ in range(reps):
            state = [start == "stationary" and rng.random() < share for _ in range(devices)]
            done = lost = 0.0
            while True:
                rates = [1 / event if off else 1 / normal for off in state]
                step = rng.expovariate(sum(rates))
                if any(state):
                    lost += step
                    if lost > slack:
                        break
                elif done + step >= work:
                    within += 1
                    break
                else:
                    done += step
                pick, i = rng.random() * sum(rates), 0
                while pick > rates[i]:
                    pick -= rates[i]
                    i += 1
                state[i] = not state[i]
        return within / reps

    for args in ((4, 30.0, 5.0, 8.17, 21.8), (2, 120.0, 20.0, 10.1, 2.7), (3, 2.0, 1.0, 5.0, 6.0)):
        for start in ("stationary", "online"):
            check(f"lost time {args}, start {start}: chain vs brute force",
                  P.stall_cdf(*args, start), idealised(*args, start), rel=0, abs_tol=0.008)  # fmt: skip
    check("one device, start online: chain equals the compound Poisson closed form",
          P.stall_cdf(1, 50.0, 4.0, 30.0, 6.0, "online"),
          P._compound_poisson_cdf(30.0 / 50.0, 4.0, 6.0), rel=1e-9)  # fmt: skip
    check("rare disconnections: the two modes of the formula agree",
          P.outage_pass_probability(1.6, 0.16, 2, 5000.0, 5.0, 64, 10, 0.2),
          P.outage_pass_probability(1.6, 0.16, 2, 5000.0, 5.0, 64, 10, 0.2, mode="single"),
          rel=1e-4)  # fmt: skip
    check("no slack: nothing passes", P.stall_cdf(2, 30.0, 5.0, 3.0, -0.1), 0.0)
    check("unlimited slack: everything passes", P.stall_cdf(2, 30.0, 5.0, 3.0, 5000.0), 1.0,
          rel=1e-9)  # fmt: skip
    # Stopping at once whenever anybody is offline can only delay the first token, so the
    # chain is a lower bound of the share with TTFT inside its limit.
    minis, wan = [MINI] * 4, [hop] * 4
    runs = P.simulate_unstable(
        M70, minis, wan, prompt_length=256, decode_steps=8, kind="outage", normal_s=30.0,
        event_s=5.0, reps=6000, seed=2, uplink_Bps=12.5e6, downlink_Bps=12.5e6, fused=True,
    )  # fmt: skip
    base = P.unstable_request(M70, minis, wan, prompt_length=256, decode_steps=8, fused=True)[0]
    for limit in (base + 2, base + 10, base + 25):
        got = sum(1 for r in runs if r[0] <= limit) / len(runs)
        bound = P.stall_cdf(4, 30.0, 5.0, base, limit - base)
        check(f"disconnections: chain is a lower bound for TTFT <= {limit:.1f} s",
              float(bound <= got + 0.012), 1.0)  # fmt: skip
    odds = P.verdict_odds(0.97, 100)
    check("label: 100 of 100 runs are needed for Meets at 100 runs", odds["meets_from"], 100)
    odds = P.verdict_odds(0.97, 300)
    check("label: Meets from 293 of 300", odds["meets_from"], 293)
    check("label: Misses up to 276 of 300", odds["misses_up_to"], 276)
    check("label: the three chances add up to 1",
          odds["meets"] + odds["misses"] + odds["cannot_tell"], 1.0)  # fmt: skip
    table = (Path(__file__).resolve().parent / "instability_predictions.txt").read_text()
    from experiments.scenarios import MBIT, Link, make_devices

    link = Link("wan", 0.03, 100 * MBIT, 300 * MBIT)
    devs, hops, _ = P.from_scenario(make_devices(("gpu_desktop",) * 2, link))
    readings, times = P.jitter_readings(
        M70, devs, hops, prompt_length=256, decode_steps=64, fused=True
    )
    value = P.jitter_exact(readings, times, 2, 0.2, 20, 2, 10, 0.2)["pass"]
    row = table.split("[point gpu-swing1]")[1].splitlines()[1]
    check("table row gpu-swing1: exact value as stored", float(f"exact {value:.3f}" in row), 1.0)
    ttft0, t0 = times[0], (times[-1] - times[0]) / 64
    value = P.outage_pass_probability(ttft0, t0, 2, 120, 5, 64, 10, 0.2)
    row = table.split("[point gpu-off5s-every120s]")[1].splitlines()[1]
    check("table row gpu-off5s-every120s: chain value as stored",
          float(f"chain {value:.3f}" in row), 1.0)  # fmt: skip


# --------------------------------------------------------------------------------------
# Part B: the engine itself, on toy configurations
# --------------------------------------------------------------------------------------


def part_a_batches():
    print("\nA7. Static batches on stage-level operators")
    rng = random.Random(11)
    hop = ((0.03, 12.5e6),)
    m8 = P.Model(32, 4096, 32, 8, 14336, weight_bits=4.5)
    worst = 0.0
    for batch in (1, 3, 8, 20, 64):
        for seq, ctx in ((1, 300), (256, 256)):
            fused = P.fused_step(M70, [MINI] * 4, [hop] * 4, seq=seq, context=ctx, batch=batch)
            split = P.pipeline_step(M70, [MINI] * 4, [hop] * 4, seq=seq, context=ctx, batch=batch)
            worst = max(worst, fused.total_s / split.total_s)
    check("stage-level step never longer than per-operator (max ratio <= 1)", min(worst, 1), worst)
    for dev, model in ((MINI, M70), (P.Dev(30e12, 400e9, 5e-6), M70), (MINI, m8)):
        bx = P.batch_crossover(model, dev, 300)
        flops, nbytes = P.stage_work(model, 7, seq=1, context=300)
        w = 7 * model.layer_weight_bytes()
        check(
            f"at b_x = {bx:.2f} arithmetic equals memory",
            bx * flops / dev.flops,
            (w + bx * (nbytes - w)) / dev.mem_Bps,
        )
    big = P.fused_step(M70, [MINI] * 4, [hop] * 4, seq=1, context=300, batch=4096)
    check("large batch reaches the arithmetic limit", 4096 / max(big.stage_s),
          P.batched_ceiling(M70, [MINI] * 4, 300), rel=1e-4)  # fmt: skip
    # The reviewer's counter-example: two stages, prompt 3 s and decode 1 s per stage.
    pre = P.StepTime(0, 6, 0, 0, 0, (3.0, 3.0), (0.0, 0.0))
    dec = P.StepTime(0, 2, 0, 0, 0, (1.0, 1.0), (0.0, 0.0))
    times = P.burst_pipeline(pre, dec, 2, 6)
    for k, want in enumerate((6.0, 10.0, 12.0)):
        check(f"two-stage start-up example: token {k} of the first request", times[0][k], want)
    window = P.burst_window(times, 2.0)
    check("  and one leading gap is outside the steady window", window["drop_leading"], 1)
    low = fast = 0
    for _ in range(300):  # unequal stages: only the bounds hold, the approach can be slow
        stages = rng.randint(1, 6)
        groups = rng.randint(1, 12)
        pre_c = [rng.uniform(0.5, 3.0) for _ in range(stages)]
        dec_c = [rng.uniform(0.05, 0.3) for _ in range(stages)]
        hops_s = [rng.uniform(0.0, 0.4) for _ in range(stages)] if stages > 1 else []
        pre = P.StepTime(0, 0, 0, 0, 0, tuple(pre_c), tuple(hops_s))
        dec = P.StepTime(0, 0, 0, 0, 0, tuple(dec_c), tuple(hops_s))
        times = P.burst_pipeline(pre, dec, groups, 60)
        low += max(row[0] for row in times) < P.burst_ttft(pre, groups)[-1] * (1 - 1e-12)
        t0 = sum(dec_c) + sum(hops_s)
        gaps = [b - a for row in times for a, b in itertools.pairwise(row)]
        fast += min(gaps) < t0 * (1 - 1e-9)
        fast += groups * 60 / max(row[-1] for row in times) > 1 / max(dec_c) * (1 + 1e-9)
    check("replay TTFT of the slowest batch never below the closed form (violations)", low, 0)
    check("no gap below one idle round trip, no run above 1 / C_max (violations)", fast, 0)
    late = drop = 0
    for _ in range(600):  # equal stages, as in the study's multi-request runs
        stages = rng.randint(1, 8)
        groups = rng.randint(1, 16)
        pre_c, dec_c = rng.uniform(0.3, 30.0), rng.uniform(0.02, 1.0)
        near, back = rng.uniform(0.0, 0.5), rng.uniform(0.0, 0.5)
        far = near + rng.uniform(0.0, 0.9) * pre_c
        pre_h = (far,) * (stages - 1) + (back,) if stages > 1 else ()
        dec_h = (near,) * (stages - 1) + (back,) if stages > 1 else ()
        pre = P.StepTime(0, 0, 0, 0, 0, (pre_c,) * stages, pre_h)
        dec = P.StepTime(0, 0, 0, 0, 0, (dec_c,) * stages, dec_h)
        times = P.burst_pipeline(pre, dec, groups, 80)
        ss = P.closed_pipeline(dec.stage_s, dec.hop_s, groups)["tpot_s"]
        window = P.burst_window(times, ss, rel=1e-6)
        limit = min(groups - 1, 8)
        drop += window["drop_leading"] > limit or window["drop_trailing"] > limit
        late += window["start_s"] > max(row[0] for row in times) + 1.5 * ss
        late += window["steady_gaps"] < 80 - 2 * limit
    check("equal stages: at most min(N - 1, 8) gaps to drop at either end (violations)", drop, 0)
    check("equal stages: steady within 1.5 cycles of the last first token (violations)", late, 0)
    worse = 0
    for _ in range(400):
        count = rng.randint(2, 8)
        batch = rng.randint(1, 64)
        groups = count * rng.randint(1, 6)
        dev = P.Dev(rng.uniform(1e12, 4e13), rng.uniform(4e10, 5e11), 5e-6)
        link = ((rng.uniform(0, 0.2), rng.uniform(1e6, 1e9)),)
        args = dict(prompt_length=64, decode_steps=8, batch=batch, groups=groups)
        split = P.batched_point(m8, [dev] * count, [link] * count, replay=False, **args)
        rep = P.replicas_point(m8, dev, devices=count, **args)
        worse += split["tokens_per_s"] > rep["tokens_per_s"] * (1 + 1e-12)
        worse += split["tpot_s"] < rep["tpot_s"] * (1 - 1e-12)
        worse += split["ttft_last_s"] < rep["ttft_last_s"] * (1 - 1e-12) and count >= groups
    check("splitting a model that fits never beats replicas (violations in 400 draws)", worse, 0)
    caps = [45] * 6
    for hop_s in (0.001, 0.03, 0.2):
        _, subset, _ = P.best_subset(M70, [MINI] * 6, hop_s, caps, context=300)
        check(f"equal devices, hop {hop_s} s: best count is the fewest that fit", len(subset), 2)
    fast = P.Dev(30e12, 400e9, 5e-6)
    _, subset, split = P.best_subset(M70, [MINI, MINI, fast, fast], 0.03, [45] * 4, context=300)
    check("mixed pool: the two fast devices are chosen", sum(subset), 5)
    # A fast device with little memory is worth an extra hop only when the hop is cheap.
    small = [80, 80, 10, 10]
    tpot_near, near, _ = P.best_subset(M70, [MINI, MINI, fast, fast], 0.001, small, context=300)
    tpot_far, far, _ = P.best_subset(M70, [MINI, MINI, fast, fast], 0.2, small, context=300)
    check("small fast devices join when hops are cheap (devices used)", len(near), 3)
    check("  and stay out when hops are dear (devices used)", len(far), 1)


class PassAtATime:
    """A processor finishes one batch's pass over its layers before another's."""

    def __init__(self, execution):
        self.key, self.left, self.seen = {}, {}, set()
        self.current, self.first = {}, {}
        for a in execution.activities:
            part = a.op_id.split("/")[1] if a.kind == "compute" and a.op_id else ""
            if part.startswith(("step", "emit")) and dict(a.slot_demands):
                where = tuple(sorted(dict(a.slot_demands)))
                key = (a.request_id, part.replace("emit", "step"), where)
                self.key[a.id] = key
                self.left.setdefault(key, set()).add(a.id)

    def propose(self, snapshot):
        ids = {c.id for c in snapshot.candidates}
        for aid in self.seen - ids:
            self.left[self.key[aid]].discard(aid)
        self.seen &= ids
        order, waiting = [], {}
        for c in snapshot.candidates:
            key = self.key.get(c.id)
            if key is None:
                order.append((c.ready_s, c.id))
                continue
            self.seen.add(c.id)
            self.first.setdefault(key, (c.ready_s, c.id))
            waiting.setdefault(key[2], {}).setdefault(key, []).append((c.ready_s, c.id))
        for where, passes in waiting.items():
            current = self.current.get(where)
            if current is None or not self.left[current]:
                current = min(passes, key=self.first.get)
                self.current[where] = current
            order += passes.get(current, [])
        return tuple(aid for _, aid in sorted(order))


def mixed_round(device, resident, streamed, batch, groups, steps, prompt=256):
    """The engine's round of the 70b model on a lone desktop that keeps ``resident`` layers on
    its GPU, re-reads ``streamed`` more for every token and runs the rest on its CPU. Returns
    the result and the peak GPU memory in bytes; a round that does not fit has no metrics."""
    from distributed_llm_simulation import Lowerer, SimulationConfig, Simulator
    from distributed_llm_simulation.spec import PlacementPlan, WorkloadSpec
    from distributed_llm_simulation.workloads import TransformerConfig, TransformerWorkloadBuilder
    from experiments.scenarios import build_hardware, compute_id, pool_ids

    sim = SimulationConfig(
        network_mode="fluid", trace_level="summary", check_invariants=False,
        max_events=40_000_000,
    )  # fmt: skip
    host_cpu = f"{compute_id(0).split('/')[0]}/cpu"
    vram, ram, _ = pool_ids(0, device)
    config = TransformerConfig(
        80, 8192, 64, 8, 28672, weight_bits=4.5, prompt_length=prompt, decode_steps=steps,
        batch=batch, microbatches=groups,
    )  # fmt: skip
    on_gpu = resident + streamed
    workload, plan = TransformerWorkloadBuilder(config).build(
        stages=((compute_id(0),), (host_cpu,)), pools=((vram,), (ram,)),
        layers_per_stage=(on_gpu, 80 - on_gpu),
    )  # fmt: skip
    where, operators, tensors, reread = dict(plan.op_compute), [], [], []
    for op in workload.operators:
        if "/step0/" in op.id and where[op.id] == host_cpu:
            where[op.id] = compute_id(0)
            moved = {
                f: tuple((vram, n) for _, n in getattr(op, f))
                for f in ("read_bytes", "write_bytes")
            }
            op = op.model_copy(update=moved)
        operators.append(op.model_dump())
    for t in workload.tensors:
        if t.id.startswith("weights/") and int(t.id.split("/")[1]) >= resident:
            t = t.model_copy(update={"initial_pool_ids": (ram,)})
            reread.append(t.id)
        tensors.append(t.model_dump())
    workload = WorkloadSpec.model_validate(
        {**workload.model_dump(), "operators": operators, "tensors": tensors}
    )
    plan = PlacementPlan.model_validate(
        {**plan.model_dump(), "op_compute": tuple(where.items()),
         "reload_tensor_ids": tuple(reread)}
    )  # fmt: skip
    host = build_hardware("desktop", (device,))
    execution = Lowerer(host).compile(workload, plan)
    result = Simulator(host, scheduler=PassAtATime(execution), config=sim).run(execution)
    return result, result.metrics["peak_memory_bytes"][vram]


def mixed_readings(result, sequences, steps):
    """Total token/s, slowest first token, and the steady gap between tokens of a round."""
    from distributed_llm_simulation.workloads import llm_metrics

    rows = llm_metrics(result)["requests"]
    last = max(r["ttft_s"] + sum(r["itl_s"]) for r in rows)
    gaps = [gap for r in rows for gap in r["itl_s"]]
    return (sequences * (steps + 1) / last, max(r["ttft_s"] for r in rows),
            statistics.median(gaps), rows[0]["itl_s"][-1])  # fmt: skip


def full_length_mixed(resident, streamed, batch, groups, output_tokens, pcie_GBps=20.0):
    """Print one full-length engine round of the mixed method next to the formula."""
    from experiments.scenarios import MBIT, Link, make_devices

    device = make_devices(("gpu_desktop",), Link("wan", 0.03, 100 * MBIT, 300 * MBIT))[0]
    kind = replace(device.device_class, pcie_Bps=pcie_GBps * 1e9)
    gpu = P.Dev(kind.flops, kind.memory_Bps, kind.launch_s, kind.usable_memory_bytes)
    cpu = P.Dev(kind.cpu_flops, kind.host_memory_Bps, kind.launch_s)
    want = P.lone_round(
        M70, gpu, cpu, ((5e-6, kind.pcie_Bps),), resident, streamed, prompt_length=256,
        output_tokens=output_tokens, batch=batch, groups=groups,
    )  # fmt: skip
    print(f"{resident} layers kept, {streamed} re-read, {80 - resident - streamed} on the CPU, "
          f"{groups} x batch {batch}, {output_tokens} output tokens, bus {pcie_GBps:g} GB/s")  # fmt: skip
    print(f"formula: {want['run_tokens_per_s']:.4f} token/s, TTFT {want['ttft_s']:.4f} s, "
          f"TPOT {want['tpot_s']:.5f} s, GPU memory {want['need_bytes'] / 1e9:.4f} GB, "
          f"{'fits' if want['fits'] else 'does not fit'}", flush=True)  # fmt: skip
    result, peak = mixed_round(
        replace(device, device_class=kind), resident, streamed, batch, groups, output_tokens - 1
    )
    if result.status != "SUCCESS":
        print(f"engine:  {result.status}, {result.failure_reason}, GPU memory {peak / 1e9:.4f} GB")
        return
    rate, ttft, gap, _ = mixed_readings(result, batch * groups, output_tokens - 1)
    print(f"engine:  {rate:.4f} token/s, TTFT {ttft:.4f} s, median gap {gap:.5f} s, "
          f"GPU memory {peak / 1e9:.4f} GB")  # fmt: skip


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
        network_processes,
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
        policy="fifo", latency=(),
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
            latency_processes=latency,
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

    print("\nB6. Engine, stage-level operators with batches and several requests (toy)")
    big = dict(toy, layers=8)
    big_model = P.Model(**big)
    close = Link("toy_close", 0.004, 2e5, 5e5)
    thin = Link("toy_thin", 0.05, 2e4, 5e4)  # prompt transfers outlast a stage and overlap
    for label, classes, wire, split in (
        ("4 equal", (uma,) * 4, close, None),
        ("4 equal, thin link", (uma,) * 4, thin, None),
        ("3 unequal", (uma, slow, uma), close, (4, 1, 3)),
        ("1 device", (uma,), close, None),
    ):
        devices = tuple(Device(c, wire, i) for i, c in enumerate(classes))
        devs, hops, _ = P.from_scenario(devices)
        worst = 0.0
        for batch, groups, steps, prompt in ((3, 1, 6, 12), (2, 3, 10, 12), (4, 5, 12, 6),
                                             (2, 12, 10, 6)):  # fmt: skip
            config = TransformerConfig(
                **big, prompt_length=prompt, decode_steps=steps, microbatches=groups,
                batch=batch, fuse_stages=True,
            )  # fmt: skip
            _, metrics = run(devices, config, split=split)
            want = P.burst_request(
                big_model, devs, hops, prompt_length=prompt, decode_steps=steps, batch=batch,
                groups=groups, split=split,
            )  # fmt: skip
            for row in metrics["requests"]:
                got = list(itertools.accumulate([row["ttft_s"], *row["itl_s"]]))
                ref = want[int(row["request_id"][7:])]
                worst = max(worst, *(abs(g - w) / w for g, w in zip(got, ref, strict=True)))
        check(f"{label}: every token time equals the replay (max relative error)", worst, 0.0,
              abs_tol=1e-9)  # fmt: skip
    devices = tuple(Device(uma, close, i) for i in range(4))
    devs, hops, _ = P.from_scenario(devices)
    config = TransformerConfig(**big, prompt_length=6, decode_steps=40, microbatches=6, batch=2,
                               fuse_stages=True)  # fmt: skip
    _, metrics = run(devices, config)
    point = P.batched_point(big_model, devs, hops, prompt_length=6, decode_steps=40, batch=2,
                            groups=6)  # fmt: skip
    mid = statistics.mean(statistics.median(r["itl_s"]) for r in metrics["requests"])
    check("median inter-token gap of a 40-step run is the steady TPOT", mid, point["tpot_s"],
          rel=0.01)  # fmt: skip
    print("\nB7. Engine, per-operator granularity with a batch (toy)")
    devices = (Device(gpu, link, 0), Device(uma, link, 1), Device(slow, link, 2))
    devs, hops, _ = P.from_scenario(devices)
    _, metrics = run(devices, TransformerConfig(**toy, prompt_length=24, decode_steps=5, batch=3))
    row = metrics["requests"][0]
    want = P.pipeline_request(model, devs, hops, prompt_length=24, decode_steps=5, batch=3)
    check("batch 3 TTFT", row["ttft_s"], want["ttft_s"])
    check("batch 3 TPOT (token return carries 4 bytes per sequence)", row["tpot_s"],
          want["tpot_s"])  # fmt: skip
    device = Device(uma, link, 0)
    budget = 0.55 * model.total_weight_bytes()
    _, metrics = run(
        (device,), TransformerConfig(**toy, prompt_length=24, decode_steps=4, batch=3),
        mutate=lambda w, p: spill(w, p, device, budget),
    )  # fmt: skip
    row = metrics["requests"][0]
    devs, _, reloads = P.from_scenario((device,))
    pre, _ = P.spill_step(model, devs[0], reloads[0], budget, seq=24, context=24, batch=3)
    dec = [
        P.spill_step(model, devs[0], reloads[0], budget, seq=1, context=24 + k, batch=3)[0].total_s
        for k in (1, 2, 3, 4)
    ]
    check("batch 3 re-reading from SSD: TTFT", row["ttft_s"], pre.total_s)
    check("batch 3 re-reading from SSD: TPOT", row["tpot_s"], sum(dec) / 4)

    print("\nB8. Engine, the study's random delay, disconnection and uplink events (toy)")
    events = (
        {"kind": "jitter", "normal_s": 1.5, "event_s": 0.8, "extra_s": 0.2},
        {"kind": "outage", "normal_s": 3.0, "event_s": 0.7},
        {"kind": "swing", "normal_s": 2.0, "event_s": 1.0, "low_Bps": 2e3},
    )
    for classes in ((uma,) * 3, (gpu, uma)):
        devices = tuple(Device(c, link, i) for i, c in enumerate(classes))
        devs, hops, _ = P.from_scenario(devices)
        count = len(devices)
        for fused in (False, True):
            config = TransformerConfig(**toy, prompt_length=12, decode_steps=20, fuse_stages=fused)
            for spec in events:
                worst = 0.0
                for seed in range(4):
                    capacity, delays = network_processes(devices, spec, seed, 4000.0)
                    _, metrics = run(devices, config, processes=capacity, latency=delays)
                    row = metrics["requests"][0]
                    got = list(itertools.accumulate([row["ttft_s"], *row["itl_s"]]))
                    extra = {
                        h: P.PointsTrace(
                            next(
                                d.points
                                for d in delays
                                if d.channel_id == f"net/{h}-{(h + 1) % count}"
                            )
                        )
                        for h in range(count)
                        if delays
                    }
                    up, down = {}, {}
                    for process in capacity:
                        index, side = process.resource_id[1:].split("/")
                        (up if side == "up" else down)[int(index)] = P.PointsTrace(process.points)
                    want = P.unstable_request(
                        model, devs, hops, prompt_length=12, decode_steps=20, fused=fused,
                        extra=extra, up=up, down=down,
                    )  # fmt: skip
                    worst = max(worst, *(abs(g - w) / w for g, w in zip(got, want, strict=True)))
                name = f"{count} devices ({classes[0].name}), {'stage' if fused else 'operator'}"
                check(f"{name} level, {spec['kind']}: token times equal the replay "
                      "(max relative error)", worst, 0.0, abs_tol=1e-9)  # fmt: skip

    print(
        "\nB10. Engine, desktop with the prompt on its GPU and 35 layers on its CPU (70b, batch 3)"
    )
    from experiments.scenarios import MBIT, make_devices
    from experiments.workloads import single_gpu_cpu

    desktop = make_devices(("gpu_desktop",), Link("wan", 0.03, 100 * MBIT, 300 * MBIT))[0]
    kind = desktop.device_class
    hardware = build_hardware("desktop", (desktop,))
    workload, plan = single_gpu_cpu(
        desktop, model="70b", prompt_length=256, decode_steps=5, prompt_on_gpu=True, batch=3
    )
    sim = SimulationConfig(network_mode="fluid", trace_level="summary", check_invariants=False)
    result = Simulator(hardware, config=sim).run(Lowerer(hardware).compile(workload, plan))
    row = llm_metrics(result)["requests"][0]
    gpu_dev = P.Dev(kind.flops, kind.memory_Bps, kind.launch_s, kind.usable_memory_bytes)
    cpu_dev = P.Dev(kind.cpu_flops, kind.host_memory_Bps, kind.launch_s)
    want = P.hybrid_round(M70, gpu_dev, cpu_dev, ((5e-6, kind.pcie_Bps),), 45, prompt_length=256,
                          output_tokens=6, batch=3)  # fmt: skip
    check("time to first token (hand-over left out)", row["ttft_s"], want["ttft_s"], rel=3e-4)
    total = row["ttft_s"] + sum(row["itl_s"])
    check("speed of the round", 3 * 6 / total, want["run_tokens_per_s"], rel=3e-4)
    check("GPU peak memory, bytes", result.metrics["peak_memory_bytes"][pool_ids(0, desktop)[0]],
          want["need_bytes"])  # fmt: skip

    print("\nB11. Engine, peak memory of a desktop re-reading its overflow (70b)")
    from experiments.workloads import single_device_spill

    for batch, prompt, steps in ((3, 256, 12), (4, 64, 64)):
        workload, plan = single_device_spill(
            desktop, model="70b", prompt_length=prompt, decode_steps=steps, batch=batch,
            reserve_bytes=4 * 10**9,
        )  # fmt: skip
        result = Simulator(hardware, config=sim).run(Lowerer(hardware).compile(workload, plan))
        _, need = P.spill_fits(M70, 24 * 10**9, 20 * 10**9, prompt_length=prompt,
                               decode_steps=steps, batch=batch)  # fmt: skip
        check(f"batch {batch}, prompt {prompt}, {steps} steps: peak bytes",
              result.metrics["peak_memory_bytes"][pool_ids(0, desktop)[0]], need, rel=0, abs_tol=0.5)  # fmt: skip

    print("\nB12. Engine, lone desktop: 14 layers re-read, 22 on the CPU (70b), other speeds")
    mix = (44, 14)

    for pcie, ram_rate, batch, groups, (kept, again) in (
        (20e9, 50e9, 11, 2, mix), (50e9, 100e9, 3, 1, mix), (20e9, 100e9, 1, 1, (49, 0)),
    ):  # fmt: skip
        changed = replace(kind, pcie_Bps=pcie, host_memory_Bps=ram_rate)
        result, peak = mixed_round(
            replace(desktop, device_class=changed), kept, again, batch, groups, 5
        )
        rate, _, _, gap = mixed_readings(result, batch * groups, 5)
        want = P.lone_round(
            M70, gpu_dev, P.Dev(kind.cpu_flops, ram_rate, kind.launch_s), ((5e-6, pcie),),
            kept, again, prompt_length=256, output_tokens=6, batch=batch, groups=groups,
        )  # fmt: skip
        name = f"bus {pcie / 1e9:.0f}, memory {ram_rate / 1e9:.0f}, {groups} x batch {batch}"
        check(f"{name}: speed of the round", rate, want["run_tokens_per_s"], rel=1e-3)
        check(f"{name}: time per token", gap, want["tpot_s"], rel=1e-3)
        check(f"{name}: GPU peak memory", peak, want["need_bytes"], rel=1e-3)

    for groups, again in ((1, 18), (2, 18), (1, 0)):
        _, peak = mixed_round(desktop, 40, again, 8, groups, 64, prompt=32)
        need = [
            P.lone_round(
                M70, gpu_dev, cpu_dev, ((5e-6, kind.pcie_Bps),), 40, again, prompt_length=32,
                output_tokens=65, batch=8, groups=groups, frees_prompt_kv=freed,
            )["need_bytes"]
            for freed in (False, True)
        ]  # fmt: skip
        name = f"40 layers kept, {again} re-read, {groups} x batch 8, 64 steps"
        check(f"{name}: GPU peak memory with the prompt's KV kept", peak, need[0], rel=2e-5)
        # without re-reading the prompt is the peak, so freeing that KV changes nothing
        check(f"{name}: freeing that KV would save memory", float(peak > 1.0001 * need[1]),
              float(again > 0))  # fmt: skip

    print("\nB9. Engine, peak memory against working_bytes (toy)")
    close = Link("toy_close", 0.004, 2e5, 5e5)
    single, several = 0.0, 0.0
    for count, fused in ((1, False), (1, True), (3, False), (3, True)):
        devices = tuple(Device(uma, close, i) for i in range(count))
        shares = P.even_split(toy["layers"], count)
        for batch, groups, prompt, steps in ((1, 1, 24, 4), (3, 1, 24, 4), (3, 1, 8, 40),
                                             (2, 3, 24, 6)):  # fmt: skip
            config = TransformerConfig(
                **toy, prompt_length=prompt, decode_steps=steps, batch=batch,
                microbatches=groups, fuse_stages=fused,
            )  # fmt: skip
            result, _ = run(devices, config)
            peaks = result.metrics["peak_memory_bytes"]
            for i, device in enumerate(devices):
                need = shares[i] * model.layer_weight_bytes() + P.working_bytes(
                    model, shares[i], prompt_length=prompt, decode_steps=steps, batch=batch,
                    groups=groups, fused=fused, first_stage=i == 0,
                )  # fmt: skip
                ratio = peaks[pool_ids(i, device)[0]] / need
                if groups == 1:
                    single = max(single, abs(ratio - 1))
                else:
                    several = max(several, ratio)
    check("one batch: engine peak within 12% of weights + working_bytes", float(single < 0.12),
          1.0)  # fmt: skip
    check("several batches: engine peak never above the estimate", float(several <= 1.0), 1.0)


def main():
    if "--mixed" in sys.argv:
        full_length_mixed(*(int(x) for x in sys.argv[2:7]), *(float(x) for x in sys.argv[7:8]))
        return 0
    part_a_closed_forms()
    part_a_queue()
    part_a_markov()
    part_a_churn()
    part_a_batches()
    part_a_supplement()
    part_a_totals()
    part_a_lone_desktop()
    part_a_calibration()
    part_a_instability()
    if "--no-engine" not in sys.argv:
        part_b()
    print(f"\n{len(FAILED)} failed" + (": " + "; ".join(FAILED) if FAILED else ""))
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
