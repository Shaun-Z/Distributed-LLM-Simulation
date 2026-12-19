"""Computable form of the predictions in docs/theory/predictions.md.

Standard library only. Every function mirrors how the simulator bills time
(``models/compute.py``: launch + max(FLOP / throughput, bytes / memory rate) per
operator; ``compiler/lowering.py``: latency then bytes / rate per transfer) for the
operator list of ``workloads/transformer.py`` as of the token-return revision.
Nothing here reads simulation output.

    uv run python docs/theory/predictions.py            # frozen table for the pilot
    uv run python docs/theory/check_predictions.py      # numerical self-checks

Status tags used in docstrings: PROVED (within the declared model), APPROX
(heuristic approximation), CONJECTURE.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

# --------------------------------------------------------------------------------------
# Model, devices, hops
# --------------------------------------------------------------------------------------

WEIGHT_NAMES = ("qkv", "out", "up", "down")
TOKEN_BYTES = 4


@dataclass(frozen=True)
class Model:
    """Mirror of TransformerConfig. ``act_bytes`` is 2 for bf16/fp16 and 4 for fp32."""

    layers: int
    hidden: int
    heads: int
    kv_heads: int
    intermediate: int
    weight_bits: float = 16
    act_bytes: int = 2
    gated_mlp: bool = True

    @property
    def kv_width(self):
        return self.kv_heads * (self.hidden // self.heads)

    def weight_elements(self, tp=1):
        """Per layer and rank, in the builder's tensor order qkv, out, up, down."""
        h, f, kw = self.hidden, self.intermediate, self.kv_width
        return {
            "qkv": h * (h + 2 * kw) // tp,
            "out": h * h // tp,
            "up": h * f * (2 if self.gated_mlp else 1) // tp,
            "down": f * h // tp,
        }

    def weight_tensor_bytes(self, tp=1):
        return {k: math.ceil(v * self.weight_bits / 8) for k, v in self.weight_elements(tp).items()}

    def layer_weight_bytes(self, tp=1):
        return sum(self.weight_tensor_bytes(tp).values())

    def total_weight_bytes(self):
        return self.layers * self.layer_weight_bytes()

    def activation_bytes(self, seq=1, batch=1):
        """Bytes that cross one pipeline boundary per step (symbol a, or n_p * a)."""
        return batch * seq * self.hidden * self.act_bytes

    def kv_bytes_per_token(self):
        return self.layers * 2 * self.kv_width * self.act_bytes


@dataclass(frozen=True)
class Dev:
    """One compute device. ``launch_s`` is node launch_s + kernel launch_s per operator."""

    flops: float
    mem_Bps: float
    launch_s: float = 0.0
    mem_bytes: float = math.inf
    name: str = ""


# A hop is a tuple of store-and-forward segments (latency_s, rate_Bps): one segment per
# declared route on the path. UMA device to UMA device is a single segment.
def hop_time(nbytes, hop):
    latency = sum(seg[0] for seg in hop)
    transfer = sum(nbytes / seg[1] for seg in hop)
    return latency, transfer


def layer_ops(m: Model, seq, context, tp=1, batch=1):
    """(name, flops, read+write bytes) of the nine per-rank operators of one layer."""
    h, f, kw, e = m.hidden, m.intermediate, m.kv_width, m.act_bytes
    w = m.weight_tensor_bytes(tp)
    a = batch * seq * h * e
    qkv_out = batch * seq * (h + 2 * kw) // tp * e
    block = 2 * batch * seq * kw // tp * e
    kv_read = 2 * batch * context * kw // tp * e
    up_out = batch * seq * f // tp * e
    return [
        ("norm1", 5 * batch * seq * h, 2 * a),
        ("qkv", 2 * batch * seq * h * (h + 2 * kw) // tp, a + w["qkv"] + qkv_out + block),
        ("attention", 4 * batch * seq * context * h // tp, qkv_out + kv_read + a // tp),
        ("projection", 2 * batch * seq * h * h // tp, a // tp + w["out"] + a),
        ("residual1", batch * seq * h, 3 * a),
        ("norm2", 5 * batch * seq * h, 2 * a),
        (
            "mlp_up",
            (4 if m.gated_mlp else 2) * batch * seq * h * f // tp,
            a + w["up"] + up_out,
        ),
        ("mlp_down", 2 * batch * seq * h * f // tp, up_out + w["down"] + a),
        ("residual2", 2 * batch * seq * h, 4 * a),
    ]


def layer_time(m: Model, dev: Dev, seq, context, tp=1, batch=1):
    """PROVED (it is the simulator's own billing rule): returns (launch_s, body_s, memory_bound_s).

    ``memory_bound_s`` is the part of ``body_s`` spent in operators whose memory term
    exceeds their arithmetic term.
    """
    launch = body = membound = 0.0
    for _, flops, nbytes in layer_ops(m, seq, context, tp, batch):
        arithmetic, memory = flops / dev.flops, nbytes / dev.mem_Bps
        launch += dev.launch_s
        body += max(arithmetic, memory)
        if memory >= arithmetic:
            membound += memory
    return launch, body, membound


def even_split(layers, stages):
    """The builder's default: stage_of(layer) = layer * stages // layers."""
    counts = [0] * stages
    for layer in range(layers):
        counts[layer * stages // layers] += 1
    return tuple(counts)


# --------------------------------------------------------------------------------------
# 1. Pipeline parallelism, one request
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StepTime:
    launch_s: float
    compute_s: float  # operator bodies: max(arithmetic, memory) summed
    memory_bound_s: float  # part of compute_s that is memory-bandwidth bound
    latency_s: float
    transfer_s: float
    stage_s: tuple[float, ...]  # launch + compute per stage
    hop_s: tuple[float, ...]  # latency + transfer per hop, return hop last

    @property
    def total_s(self):
        return self.launch_s + self.compute_s + self.latency_s + self.transfer_s


def pipeline_step(m, devs, hops, *, seq, context, split=None, batch=1):
    """PROVED for one request in an otherwise idle system with constant capacities.

    ``devs``: one Dev per stage in pipeline order. ``hops``: len(devs) hops; hops[i] goes
    from stage i to stage i+1 and the last one returns the 4-byte token from the last
    stage to the first (ignored when there is a single stage). ``seq`` is the prompt
    length for prefill and 1 for decode; ``context`` = prompt_length + step.
    """
    stages = len(devs)
    split = split or even_split(m.layers, stages)
    assert len(split) == stages and sum(split) == m.layers
    launch = compute = membound = latency = transfer = 0.0
    stage_s, hop_s = [], []
    for dev, n in zip(devs, split, strict=True):
        ls, bs, ms = layer_time(m, dev, seq, context, batch=batch)
        launch, compute, membound = launch + n * ls, compute + n * bs, membound + n * ms
        stage_s.append(n * (ls + bs))
    if stages > 1:
        for i, hop in enumerate(hops):
            nbytes = m.activation_bytes(seq, batch) if i < stages - 1 else TOKEN_BYTES
            lat, tr = hop_time(nbytes, hop)
            latency, transfer = latency + lat, transfer + tr
            hop_s.append(lat + tr)
    return StepTime(launch, compute, membound, latency, transfer, tuple(stage_s), tuple(hop_s))


def pipeline_request(m, devs, hops, *, prompt_length, decode_steps, split=None, batch=1):
    """TTFT, per-step ITL and TPOT as ``llm_metrics`` defines them (token back at stage 0)."""
    prefill = pipeline_step(
        m, devs, hops, seq=prompt_length, context=prompt_length, split=split, batch=batch
    )
    steps = [
        pipeline_step(m, devs, hops, seq=1, context=prompt_length + k, split=split, batch=batch)
        for k in range(1, decode_steps + 1)
    ]
    itl = [s.total_s for s in steps]
    return {
        "ttft_s": prefill.total_s,
        "itl_s": itl,
        "tpot_s": sum(itl) / len(itl) if itl else None,
        "prefill": prefill,
        "decode_mid": steps[len(steps) // 2] if steps else None,
    }


def max_latency_for_rate(tokens_per_s, compute_s, hops_count, per_hop_transfer_s=0.0):
    """PROVED: largest equal one-way latency d with compute + hops*(d + transfer) <= 1/rate.

    Negative means the rate is unreachable at any latency and any bandwidth.
    """
    return (1 / tokens_per_s - compute_s) / hops_count - per_hop_transfer_s


def min_devices(m: Model, usable_bytes, reserve_bytes=0.0):
    """Fewest equal devices whose memory holds the weights (layer granularity)."""
    per_device = math.floor((usable_bytes - reserve_bytes) / m.layer_weight_bytes())
    return math.ceil(m.layers / per_device) if per_device > 0 else math.inf


# --------------------------------------------------------------------------------------
# 2. Zero-network ceiling
# --------------------------------------------------------------------------------------


def weight_read_floor(m: Model, devs, split=None):
    """PROVED lower bound on single-request TPOT of any pipeline split: sum_s W_s / M_s.

    Each weight tensor is read once per token by one operator of duration >= bytes / M,
    and one token's operators form a chain. Network, launch and arithmetic only add.
    """
    split = split or even_split(m.layers, len(devs))
    return sum(n * m.layer_weight_bytes() / d.mem_Bps for d, n in zip(devs, split, strict=True))


def memory_bound_crossover(m: Model, dev: Dev):
    """Sequence (or batch) length n_b above which the big matrix products turn compute bound.

    Decode (seq 1) is memory bound when n_b > 1; prefill of n_p tokens is compute bound
    when n_p > n_b. n_b = F * weight_bytes_per_element / (2 * M).
    """
    return dev.flops * (m.weight_bits / 8) / (2 * dev.mem_Bps)


# --------------------------------------------------------------------------------------
# 3. Tensor parallelism (one stage, p ranks on a ring)
# --------------------------------------------------------------------------------------


def tp_sync_rounds(m: Model, p):
    """PROVED count of sequential cross-device rounds on the critical path of one step.

    Two ring all-reduces per layer, each 2(p-1) rounds. Handing the token id (or the
    prompt) from rank 0 to the other ranks is a further round, but it overlaps rank 0's
    work and does not lengthen the step. A pipeline of S devices has S rounds.
    """
    return 0 if p == 1 else 4 * m.layers * (p - 1)


def tp_step(m, dev, hop, p, *, seq, context, batch=1):
    """Step time of p equal ranks on a ring with equal hops. Returns a StepTime.

    Latency and compute terms: matched the engine to 1e-4 on toy cases with p = 2, 3, 4
    when chunk/bandwidth << latency. Transfer term: APPROX and a lower estimate. Ranks
    run staggered, so two messages of one rank can share its uplink; in toy cases where
    transfers dominated, the engine was 5-40% slower than this.
    """
    if p == 1:
        return pipeline_step(m, [dev], [], seq=seq, context=context, batch=batch)
    a = m.activation_bytes(seq, batch)
    e = m.act_bytes
    chunk = math.ceil(a / (p * e)) * e
    ls, bs, ms = layer_time(m, dev, seq, context, tp=p, batch=batch)
    # Local work of one ring all-reduce on one rank: split, p-1 reductions, pack.
    split = pack = 2 * a / dev.mem_Bps
    reduce = max((chunk / e) / dev.flops, 3 * chunk / dev.mem_Bps)
    ar_launch = (p + 1) * dev.launch_s
    ar_body = split + (p - 1) * reduce + pack
    lat, tr = hop_time(chunk, hop)
    rounds = tp_sync_rounds(m, p)
    layers = m.layers
    return StepTime(
        launch_s=layers * (ls + 2 * ar_launch),
        compute_s=layers * (bs + 2 * ar_body),
        memory_bound_s=layers * (ms + 2 * ar_body),
        latency_s=rounds * lat,
        transfer_s=rounds * tr,
        stage_s=(layers * (ls + bs + 2 * (ar_launch + ar_body)),),
        hop_s=(lat + tr,) * rounds,
    )


def tp_break_even_latency(m, dev, p, *, context, bytes_per_s=math.inf):
    """APPROX: one-way latency below which p-rank TP beats a p-stage pipeline (decode).

    Solves TPOT_TP(d) = TPOT_PP(d) for equal devices and equal links; both are affine in d.
    """

    def pair(d):
        hop = ((d, bytes_per_s),)
        tp = tp_step(m, dev, hop, p, seq=1, context=context).total_s
        pp = pipeline_step(m, [dev] * p, [hop] * p, seq=1, context=context).total_s
        return tp, pp

    tp0, pp0 = pair(0.0)
    tp1, pp1 = pair(1.0)
    slope = (tp1 - tp0) - (pp1 - pp0)
    return (pp0 - tp0) / slope


# --------------------------------------------------------------------------------------
# 4. Single device with spilled weights (baseline B1)
# --------------------------------------------------------------------------------------


def spill_plan(m: Model, budget_bytes):
    """First-fit in the builder's tensor order, as experiments/workloads.py does.

    Returns (resident_bytes, spilled_bytes, spilled_tensor_count).
    """
    used = spilled = count = 0
    sizes = m.weight_tensor_bytes()
    for _ in range(m.layers):
        for name in WEIGHT_NAMES:
            if used + sizes[name] <= budget_bytes:
                used += sizes[name]
            else:
                spilled += sizes[name]
                count += 1
    return used, spilled, count


def spill_step(m, dev, reload_hop, budget_bytes, *, seq, context, batch=1):
    """PROVED for the simulator's reload rule: every spilled tensor is re-read before each
    use, never overlapping compute. Returns (StepTime, reload_s) with reload_s included in
    latency_s + transfer_s.
    """
    base = pipeline_step(m, [dev], [], seq=seq, context=context, batch=batch)
    _, spilled, count = spill_plan(m, budget_bytes)
    lat, tr = hop_time(spilled, reload_hop)
    lat *= count
    step = StepTime(
        base.launch_s, base.compute_s, base.memory_bound_s, lat, tr, base.stage_s, (lat + tr,)
    )
    return step, lat + tr


def break_even_latency_vs_spill(spill_total_s, pipeline_compute_s, hops_count, per_hop_transfer_s):
    """PROVED: equal one-way latency below which the pipeline's step beats the spill step."""
    return (spill_total_s - pipeline_compute_s) / hops_count - per_hop_transfer_s


# --------------------------------------------------------------------------------------
# 5. Many requests in flight
# --------------------------------------------------------------------------------------


def closed_pipeline(stage_s, hop_s, n):
    """PROVED for deterministic stages that serve one whole stage visit at a time (FIFO per
    visit) with hops as pure delays; steady state of N requests circulating.

    Returns tokens/s, per-request TPOT and the fill point N* = T0 / C_max.
    """
    t0, cmax = sum(stage_s) + sum(hop_s), max(stage_s)
    return {
        "tokens_per_s": min(n / t0, 1 / cmax),
        "tpot_s": max(t0, n * cmax),
        "fill_requests": t0 / cmax,
        "ceiling_tokens_per_s": 1 / cmax,
    }


def clumped_pipeline(stage_s, hop_s, n):
    """N requests that move through the pipeline as one group: every stage visit takes N
    times longer and pipelining gives nothing.

    APPROX (within 1% of the engine on toy cases) for scheduler="critical_rank": it always
    starts the request with the most work left, which keeps all requests level, so the
    group never separates. For scheduler="fifo" this is only the upper end of the start-up
    transient after a simultaneous start; the group drifts apart by roughly one operator
    per stage visit and the long run is ``closed_pipeline``.
    """
    cycle = n * sum(stage_s) + sum(hop_s)
    return {"tokens_per_s": n / cycle, "tpot_s": cycle}


def throughput_split(layer_s, cap_layers=None, layers=None):
    """PROVED optimum of max-throughput layer split: minimise max_s L_s * c_s.

    ``layer_s[s]`` is device s's time per layer for one decode step, ``cap_layers[s]`` its
    memory limit in layers. Returns (split, bottleneck_s) or (None, inf) if nothing fits.
    A zero in the split means that device is too slow to be worth a stage: leave it out.
    """
    stages = len(layer_s)
    caps = [layers] * stages if cap_layers is None else [min(layers, c) for c in cap_layers]
    if sum(caps) < layers:
        return None, math.inf
    candidates = sorted({k * c for c in layer_s for k in range(1, layers + 1)})
    lo, hi = 0, len(candidates) - 1

    def fits(tau):
        return (
            sum(min(cap, math.floor(tau / c + 1e-12)) for c, cap in zip(layer_s, caps, strict=True))
            >= layers
        )

    while lo < hi:
        mid = (lo + hi) // 2
        if fits(candidates[mid]):
            hi = mid
        else:
            lo = mid + 1
    tau = candidates[lo]
    split = [min(cap, math.floor(tau / c + 1e-12)) for c, cap in zip(layer_s, caps, strict=True)]
    extra = sum(split) - layers
    # Remove surplus layers from the slowest devices first; the bottleneck cannot rise.
    for s in sorted(range(stages), key=lambda s: -layer_s[s]):
        take = min(extra, split[s])
        split[s] -= take
        extra -= take
    return tuple(split), max(n * c for n, c in zip(split, layer_s, strict=True))


def latency_split(layer_s, cap_layers, layers):
    """PROVED optimum of sum_s L_s * c_s when every listed device is used at least once and
    hop costs do not depend on the split: fill devices from fastest to slowest.
    """
    split = [1] * len(layer_s)
    left = layers - len(layer_s)
    for s in sorted(range(len(layer_s)), key=lambda s: layer_s[s]):
        take = min(left, cap_layers[s] - 1)
        split[s] += take
        left -= take
    return tuple(split) if left == 0 else None


# --------------------------------------------------------------------------------------
# 6a. Markov-modulated link
# --------------------------------------------------------------------------------------


def onoff_transfer_moments(nbytes, rate_Bps, lam, mu, start="on"):
    """PROVED (two-state link: capacity rate_Bps, leaves at hazard lam, off returns at mu).

    Transfer time = nbytes/rate + sum of Poisson(lam * nbytes/rate) off periods Exp(mu),
    plus one residual off period if it starts off. start: "on", "off" or "stationary".
    Returns (mean_s, variance_s2), excluding the fixed latency.
    """
    x = nbytes / rate_Bps
    mean, var = x * (1 + lam / mu), 2 * lam * x / mu**2
    p_off = {"on": 0.0, "off": 1.0, "stationary": lam / (lam + mu)}[start]
    mean += p_off / mu
    var += p_off * 2 / mu**2 - (p_off / mu) ** 2
    return mean, var


def p_off_after_gap(gap_s, lam, mu):
    """PROVED: P(link off at time gap | on at 0) = pi_off * (1 - exp(-(lam+mu) * gap))."""
    return lam / (lam + mu) * -math.expm1(-(lam + mu) * gap_s)


def onoff_stall_probabilities(t0_s, links):
    """Probability q_h that a token finds hop h off when it gets there.

    ``links``: one (bytes_over_rate_s, lam, mu) per hop whose capacity fluctuates; t0_s is
    the inter-token time without outages. The hop was on when the previous token crossed
    it, one cycle earlier, so q_h = pi_off,h * (1 - E exp(-(lam_h + mu_h) * gap)).
    PROVED for a single fluctuating hop (the gap is then t0_s - bytes_over_rate_s).
    APPROX for several: the gap also contains the other hops' stalls, taken independent.
    """
    q = [0.0] * len(links)
    for _ in range(500):
        new = []
        for h, (x, lam, mu) in enumerate(links):
            theta = lam + mu
            survive = math.exp(-theta * (t0_s - x))
            for k, (_, _, mu_k) in enumerate(links):
                if k != h:
                    survive *= 1 - q[k] * theta / (mu_k + theta)
            new.append(lam / theta * (1 - survive))
        if max(abs(u - v) for u, v in zip(new, q, strict=True)) < 1e-15:
            break
        q = new
    return q


def onoff_tpot_mean(t0_s, links):
    """Mean inter-token time of one request: t0 + sum_h (q_h + lam_h * x_h) / mu_h.

    Same status as ``onoff_stall_probabilities``; lam_h * x_h counts outages that begin
    while the hop's own bytes are flowing.
    """
    q = onoff_stall_probabilities(t0_s, links)
    return t0_s + sum((qh + lam * x) / mu for qh, (x, lam, mu) in zip(q, links, strict=True))


def onoff_tpot_quantile(t0_s, links, tokens, quantile):
    """APPROX: quantile over requests of TPOT (mean of ``tokens`` inter-token times).

    Stalls are a Poisson number (mean tokens * sum_h (q_h + lam_h * x_h)) of Exp(mu)
    waits. Uses the smallest mu when links differ, which overstates the tail.
    """
    q = onoff_stall_probabilities(t0_s, links)
    mu = min(link[2] for link in links)
    hits = tokens * sum(qh + lam * x for qh, (x, lam, _) in zip(q, links, strict=True))

    def cdf(delay):
        # P(sum of K Exp(mu) <= delay), K ~ Poisson(hits)
        total, pk, kmax = 0.0, math.exp(-hits), int(hits + 12 * math.sqrt(hits + 1) + 30)
        term, partial = 1.0, 0.0  # partial = sum_{j<k} (mu*delay)^j / j!
        for k in range(kmax + 1):
            total += pk * (1 - math.exp(-mu * delay) * partial if k else 1.0)
            partial += term
            term *= mu * delay / (k + 1)
            pk *= hits / (k + 1)
        return total

    if cdf(0.0) >= quantile:
        return t0_s
    lo, hi = 0.0, 1.0 / mu
    while cdf(hi) < quantile:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < quantile else (lo, mid)
    return t0_s + hi / tokens


def onoff_itl_quantile(t0_s, links, quantile):
    """APPROX (union bound, tight when sum q_h is small): quantile of one inter-token time."""
    q = onoff_stall_probabilities(t0_s, links)
    qs = [(qh, mu) for qh, (_, _, mu) in zip(q, links, strict=True)]

    def tail(wait):
        return sum(qh * math.exp(-mu * wait) for qh, mu in qs)

    if tail(0.0) <= 1 - quantile:
        return t0_s
    lo, hi = 0.0, 1.0
    while tail(hi) > 1 - quantile:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tail(mid) > 1 - quantile else (lo, mid)
    return t0_s + hi


def onoff_ttft_mean(ttft0_s, links):
    """PROVED for independent two-state links that start in their stationary distribution.

    ``links``: one (prefill_bytes_over_rate_s, lam, mu) per hop, the token-return hop
    included. The request has not used hop h before, so it finds it off with probability
    pi_off,h and then waits Exp(mu_h); outages that begin during the transfer add
    lam_h * x_h / mu_h. With links that all start on (initial_state=0) the mean lies
    between ttft0_s and this value.
    """
    return ttft0_s + sum((lam / (lam + mu) + lam * x) / mu for x, lam, mu in links)


def _stall_free(t0_s, links, tokens, wait):
    """P(no single stall of a request exceeds ``wait``), stalls taken independent."""
    q = onoff_stall_probabilities(t0_s, links)
    result = 1.0
    for qh, (x, lam, mu) in zip(q, links, strict=True):
        result *= (1 - min(1.0, qh + lam * x) * math.exp(-mu * wait)) ** tokens
    return result


def onoff_p_no_stall(t0_s, links, tokens):
    """Probability that a request of ``tokens`` decode steps never waits for an outage.

    PROVED given every hop was on when the previous step crossed it: while nothing has
    stalled the gap between crossings is exactly t0 - x_h, so each crossing succeeds with
    probability (1 - P(off | on, gap)) * exp(-lam_h * x_h). The first decode step after a
    long prefill sees a longer gap, which makes the true value slightly lower.
    """
    result = 1.0
    for x, lam, mu in links:
        result *= ((1 - p_off_after_gap(t0_s - x, lam, mu)) * math.exp(-lam * x)) ** tokens
    return result


def onoff_longest_gap_quantile(t0_s, links, tokens, quantile):
    """APPROX: quantile over requests of the longest inter-token time of a request.

    Longest gap = t0 + longest single stall. Two stalls inside the same token are counted
    separately, so this is slightly low when stalls are frequent.
    """
    if onoff_p_no_stall(t0_s, links, tokens) >= quantile:
        return t0_s
    lo, hi = 0.0, 1.0
    while _stall_free(t0_s, links, tokens, hi) < quantile:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _stall_free(t0_s, links, tokens, mid) < quantile else (lo, mid)
    return t0_s + hi


def onoff_longest_gap_mean(t0_s, links, tokens):
    """APPROX: mean over requests of the longest inter-token time (same model as above)."""
    slowest = min(mu for _, _, mu in links)
    upper = 40 / slowest + math.log(tokens * len(links) + 1) / slowest
    steps = 4000
    dx = upper / steps
    area = sum(1 - _stall_free(t0_s, links, tokens, (i + 0.5) * dx) for i in range(steps)) * dx
    return t0_s + area


def markov_transfer_mean(nbytes, capacities, rates, initial):
    """PROVED: mean time for a fluid transfer of nbytes over a finite CTMC capacity process.

    ``capacities[i]`` in byte/s (zero allowed), ``rates[i][j]`` transition hazards as in
    ``models.network.markov_capacity``, ``initial`` a state index or a probability list.
    Solves c_i dm_i/dx = 1 + sum_j rates[i][j] (m_j - m_i), m(0) = 0 on positive states
    (zero-capacity states are eliminated algebraically), with classical RK4.
    """
    n = len(capacities)
    pos = [i for i in range(n) if capacities[i] > 0]
    zero = [i for i in range(n) if capacities[i] == 0]

    def zero_values(m):
        # Solve (exit_i) m_i - sum_{j in zero} r_ij m_j = 1 + sum_{j in pos} r_ij m_j.
        if not zero:
            return {}
        k = len(zero)
        a = [[0.0] * (k + 1) for _ in range(k)]
        for r, i in enumerate(zero):
            out = sum(rates[i][j] for j in range(n) if j != i)
            if out == 0:
                raise ValueError("absorbing zero-capacity state: transfer may never finish")
            for c, j in enumerate(zero):
                a[r][c] = (out if i == j else 0.0) - (rates[i][j] if i != j else 0.0)
            a[r][k] = 1 + sum(rates[i][j] * m[j] for j in pos)
        for c in range(k):  # Gauss-Jordan with partial pivoting
            pivot = max(range(c, k), key=lambda r: abs(a[r][c]))
            a[c], a[pivot] = a[pivot], a[c]
            for r in range(k):
                if r != c:
                    factor = a[r][c] / a[c][c]
                    a[r] = [x - factor * y for x, y in zip(a[r], a[c], strict=True)]
        return {i: a[r][k] / a[r][r] for r, i in enumerate(zero)}

    def derivative(m):
        full = dict(m) | zero_values(m)
        return {
            i: (1 + sum(rates[i][j] * (full[j] - full[i]) for j in range(n) if j != i))
            / capacities[i]
            for i in pos
        }

    if not pos:
        raise ValueError("no state with positive capacity")
    fastest = max(sum(rates[i][j] for j in range(n) if j != i) / capacities[i] for i in pos)
    steps = max(200, math.ceil(4 * fastest * nbytes))
    dx = nbytes / steps
    m = dict.fromkeys(pos, 0.0)
    for _ in range(steps):
        k1 = derivative(m)
        k2 = derivative({i: m[i] + dx / 2 * k1[i] for i in pos})
        k3 = derivative({i: m[i] + dx / 2 * k2[i] for i in pos})
        k4 = derivative({i: m[i] + dx * k3[i] for i in pos})
        m = {i: m[i] + dx / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in pos}
    full = dict(m) | zero_values(m)
    if isinstance(initial, int):
        return full[initial]
    return sum(p * full[i] for i, p in enumerate(initial))


def stationary(rates):
    """Stationary distribution of a small irreducible CTMC (power iteration, uniformised)."""
    n = len(rates)
    out = [sum(rates[i][j] for j in range(n) if j != i) for i in range(n)]
    scale = max(out) * 1.05 or 1.0
    pi = [1 / n] * n
    for _ in range(200000):
        new = [
            pi[j] * (1 - out[j] / scale)
            + sum(pi[i] * rates[i][j] / scale for i in range(n) if i != j)
            for j in range(n)
        ]
        if max(abs(x - y) for x, y in zip(new, pi, strict=True)) < 1e-15:
            return new
        pi = new
    return pi


class MarkovLink:
    """Lazily sampled CTMC capacity path, same law as ``markov_capacity`` (other RNG stream)."""

    def __init__(self, capacities, rates, rng, initial_state=0):
        self.capacities, self.rates, self.rng = capacities, rates, rng
        self.times, self.states = [0.0], [initial_state]

    def _extend(self):
        state = self.states[-1]
        row = [0 if j == state else r for j, r in enumerate(self.rates[state])]
        total = sum(row)
        if not total:
            self.times.append(math.inf)
            self.states.append(state)
            return
        t = self.times[-1] + self.rng.expovariate(total)
        draw, acc = self.rng.random() * total, 0.0
        for j, r in enumerate(row):
            acc += r
            if draw < acc:
                state = j
                break
        self.times.append(t)
        self.states.append(state)

    def finish(self, start_s, nbytes):
        """Time at which a transfer that becomes active at start_s has moved nbytes."""
        while self.times[-1] <= start_s:
            self._extend()
        index = max(i for i, t in enumerate(self.times) if t <= start_s)
        now, left = start_s, float(nbytes)
        while True:
            if index + 1 >= len(self.times):
                self._extend()
            end, cap = self.times[index + 1], self.capacities[self.states[index]]
            if cap and left <= cap * (end - now):
                return now + left / cap
            if end == math.inf:
                return math.inf
            left -= cap * (end - now)
            now, index = end, index + 1


def simulate_markov_request(stage_s, hops, tokens, reps, seed, initial_state=0, prefill=None):
    """Monte Carlo of the *abstract* model (not the engine): one request per repetition.

    ``hops``: per hop (latency_s, bytes, capacities, rates). Latency elapses first, then the
    bytes flow at the link's current capacity, as in the engine. ``initial_state`` is a
    state index or "stationary" (each link draws its own). ``prefill`` is an optional
    (stage_s, bytes_per_hop) for a first step. Returns [(ttft_s or None, [itl_s, ...])].
    """
    out = []
    for rep in range(reps):
        rng = random.Random(f"{seed}:{rep}")
        links = []
        for _, _, caps, rates in hops:
            state = initial_state
            if initial_state == "stationary":
                state = rng.choices(range(len(caps)), weights=stationary(rates))[0]
            links.append(MarkovLink(caps, rates, rng, state))

        def step(now, stages, sizes, links=links):
            for s, stage in enumerate(stages):
                now += stage
                if s < len(hops):
                    now = links[s].finish(now + hops[s][0], sizes[s])
            return now

        now, ttft = 0.0, None
        if prefill:
            now = ttft = step(0.0, prefill[0], prefill[1])
        itl = []
        for _ in range(tokens):
            start, now = now, step(now, stage_s, [h[1] for h in hops])
            itl.append(now - start)
        out.append((ttft, itl))
    return out


def simulate_markov_pipeline(stage_s, hops, tokens, reps, seed, initial_state=0):
    """Inter-token times only; see ``simulate_markov_request``."""
    runs = simulate_markov_request(stage_s, hops, tokens, reps, seed, initial_state)
    return [itl for _, itl in runs]


# --------------------------------------------------------------------------------------
# 6b. Device departure (not in the simulator)
# --------------------------------------------------------------------------------------


def p_uninterrupted(devices, leave_rate, duration_s):
    """PROVED under independent exponential sessions: no device of the chain leaves."""
    return math.exp(-devices * leave_rate * duration_s)


def restart_time(length_s, hazard):
    """PROVED: mean time to finish ``length_s`` of work that restarts at each Poisson failure."""
    return length_s if hazard == 0 else math.expm1(hazard * length_s) / hazard


def churn_completion(ttft_s, tpot_s, tokens, devices, leave_rate, recovery_s, rebuild_fraction=1.0):
    """PROVED under assumptions C1-C5 of the notes: expected completion time of a request.

    A departure costs r = recovery_s + rebuild_fraction * ttft_s + tpot_s / 2 of work that
    itself restarts if another device leaves. Generated tokens are kept.
    Returns expected seconds, goodput ratio and P(no interruption).
    """
    hazard = devices * leave_rate
    r = recovery_s + rebuild_fraction * ttft_s + tpot_s / 2
    clean = ttft_s + tokens * tpot_s
    if hazard == 0:
        return {"expected_s": clean, "goodput_ratio": 1.0, "p_uninterrupted": 1.0, "stall_s": r}
    p_fail = -math.expm1(-hazard * ttft_s)
    prefill = p_fail / hazard + p_fail * restart_time(recovery_s + ttft_s, hazard)
    decode = tokens * tpot_s * math.exp(hazard * r)
    expected = prefill + decode
    return {
        "expected_s": expected,
        "goodput_ratio": clean / expected,
        "p_uninterrupted": math.exp(-hazard * clean),
        "stall_s": r,
    }


def simulate_churn(ttft_s, tpot_s, tokens, hazard, recovery_s, rebuild_s, reps, seed):
    """Monte Carlo of C1-C5 used to check ``churn_completion`` (rebuild_s excludes recovery)."""
    rng = random.Random(seed)
    total = 0.0
    for _ in range(reps):
        now, fail = 0.0, rng.expovariate(hazard)

        def run(length, now, fail, penalty):
            # Finish `length` uninterrupted; each failure costs the elapsed part plus a
            # restart of penalty + length.
            need = length
            while now + need > fail:
                now, fail = fail, fail + rng.expovariate(hazard)
                need = penalty + length
            return now + need, fail

        now, fail = run(ttft_s, now, fail, recovery_s)
        for _ in range(tokens):
            while now + tpot_s > fail:  # token in flight is lost, then rebuild, then redo
                now, fail = fail, fail + rng.expovariate(hazard)
                now, fail = run(recovery_s + rebuild_s, now, fail, 0.0)
            now += tpot_s
        total += now
    return total / reps


# --------------------------------------------------------------------------------------
# Labelled bounds (same record as analysis.bounds.Bound)
# --------------------------------------------------------------------------------------


def tpot_bounds(m, devs, hops, split=None):
    """Lower bounds on single-request decode TPOT of a pipeline, as analysis.bounds.Bound."""
    from distributed_llm_simulation.analysis.bounds import Bound

    common = (
        "Synthetic roofline cost model: each operator lasts at least bytes/memory rate.",
        "One request; fixed contiguous layer split; KV stays on the device that made it.",
        "Every decode step ends with the token returning to the first stage.",
    )
    split = split or even_split(m.layers, len(devs))
    read = weight_read_floor(m, devs, split)
    latency = sum(seg[0] for hop in hops for seg in hop) if len(devs) > 1 else 0.0
    decisions = (f"layers_per_stage={tuple(split)}", f"stages={len(devs)}")
    return [
        Bound("tpot_weight_read", read, "conditional lower bound", common, decisions),
        Bound(
            "tpot_ring_latency",
            latency,
            "conditional lower bound",
            common + ("Fixed per-hop latency; holds for any bandwidth and any device speed.",),
            decisions,
        ),
        Bound(
            "tpot_read_plus_latency", read + latency, "conditional lower bound", common, decisions
        ),
    ]


# --------------------------------------------------------------------------------------
# Adapter to experiments/scenarios.py and the frozen pilot table
# --------------------------------------------------------------------------------------


def from_scenario(devices, latency_s=None):
    """Map experiments.scenarios Device objects to (devs, hops, reload_hops).

    hops[i] goes from device i to device (i+1) mod S, following the routes that
    ``build_hardware`` declares (PCIe staging segments on discrete-GPU hosts).
    """
    devs, hops, reloads = [], [], []
    count = len(devices)
    for i, d in enumerate(devices):
        c = d.device_class
        devs.append(Dev(c.flops, c.memory_Bps, c.launch_s, c.usable_memory_bytes, c.name))
        nxt = devices[(i + 1) % count]
        j = (i + 1) % count
        latency = (
            latency_s(i, j)
            if latency_s
            else max(d.link.one_way_latency_s, nxt.link.one_way_latency_s)
        )
        hop = []
        if c.host_memory_bytes:
            hop.append((5e-6, c.pcie_Bps))
        hop.append((latency, min(d.link.uplink_Bps, nxt.link.downlink_Bps)))
        if nxt.device_class.host_memory_bytes:
            hop.append((5e-6, nxt.device_class.pcie_Bps))
        hops.append(tuple(hop))
        reloads.append(((5e-6, c.pcie_Bps),) if c.host_memory_bytes else ((1e-4, c.ssd_Bps),))
    return devs, hops, reloads


def pilot_table(prompt=256, steps=8):
    import sys
    from dataclasses import replace
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.scenarios import DEVICE_CLASSES, GB, NETWORK_TIERS, make_devices
    from experiments.workloads import MODELS, SPILL_RESERVE_BYTES

    m = Model(**MODELS["70b"])
    ctx = prompt + max(1, steps // 2)
    rows = []
    print(f"prompt {prompt} tokens, {steps} decode steps, one request unless stated")
    print(f"model 70b: weights {m.total_weight_bytes() / GB:.2f} GB, a = {m.activation_bytes()} B")
    for name in ("mini", "gpu_desktop", "laptop"):
        c = DEVICE_CLASSES[name]
        dev = Dev(c.flops, c.memory_Bps, c.launch_s)
        floor = weight_read_floor(m, [dev])
        print(
            f"{name}: W/M = {floor:.4f} s -> at most {1 / floor:.2f} token/s with a free network;"
            f" n_b = {memory_bound_crossover(m, dev):.1f};"
            f" min devices = {min_devices(m, c.usable_memory_bytes, SPILL_RESERVE_BYTES)}"
        )
    from experiments.scenarios import MBIT, Device, Link

    def wan(latency_ms, uplink_mbit=100, downlink_mbit=300):
        return Link("wan", latency_ms / 1000, uplink_mbit * MBIT, downlink_mbit * MBIT)

    print("\nreference network (100 / 300 Mbit/s up / down), mini devices: TTFT_s / TPOT_s")
    for n in (2, 4, 8):
        cells = []
        for ms in (5, 30, 60, 100):
            devs, hops, _ = from_scenario(make_devices(("mini",) * n, wan(ms)))
            r = pipeline_request(m, devs, hops, prompt_length=prompt, decode_steps=steps)
            cells.append(f"{ms} ms: {r['ttft_s']:.3f} / {r['tpot_s']:.4f}")
        print(f"  mini x{n}: " + ", ".join(cells))
    print("prompt length at the reference point (4 mini, 30 ms): TTFT_s / TPOT_s")
    devs, hops, _ = from_scenario(make_devices(("mini",) * 4, wan(30)))
    cells = []
    for n_p in (64, 256, 512, 1024):
        r = pipeline_request(m, devs, hops, prompt_length=n_p, decode_steps=steps)
        cells.append(f"{n_p}: {r['ttft_s']:.3f} / {r['tpot_s']:.4f}")
    print("  " + ", ".join(cells))
    print("single device, usable memory sweep (B1c): TTFT_s / TPOT_s (spilled GB)")
    for cls in ("mini", "gpu_desktop"):
        cells = []
        for gb in (16, 24, 32, 48):
            base = DEVICE_CLASSES[cls]
            device = Device(replace(base, usable_memory_bytes=gb * GB), wan(30), 0)
            (dev,), _, (reload,) = from_scenario((device,))
            budget = dev.mem_bytes - SPILL_RESERVE_BYTES
            pre, _ = spill_step(m, dev, reload, budget, seq=prompt, context=prompt)
            dec, _ = spill_step(m, dev, reload, budget, seq=1, context=ctx)
            spilled = spill_plan(m, budget)[1] / GB
            cells.append(f"{gb} GB: {pre.total_s:.3f} / {dec.total_s:.4f} ({spilled:.1f})")
        print(f"  {cls}: " + ", ".join(cells))
    header = "\nscenario            TTFT_s  TPOT_s  tok/s | compute  latency transfer (decode, s)"
    print(header)
    for cls, counts in (("mini", (2, 4, 8)), ("gpu_desktop", (2, 4))):
        for n in counts:
            for tier, link in NETWORK_TIERS.items():
                devs, hops, _ = from_scenario(make_devices((cls,) * n, link))
                r = pipeline_request(m, devs, hops, prompt_length=prompt, decode_steps=steps)
                d = r["decode_mid"]
                rows.append((f"{cls}{n}-{tier}", r["ttft_s"], r["tpot_s"]))
                print(
                    f"{cls + str(n) + '-' + tier:<19}{r['ttft_s']:7.3f} {r['tpot_s']:7.4f} "
                    f"{1 / r['tpot_s']:6.2f} | {d.launch_s + d.compute_s:7.4f} "
                    f"{d.latency_s:7.4f} {d.transfer_s:8.5f}"
                )
    for cls in ("mini", "gpu_desktop"):
        devs, _, reloads = from_scenario(make_devices((cls,), NETWORK_TIERS["lan"]))
        budget = devs[0].mem_bytes - SPILL_RESERVE_BYTES
        pre, _ = spill_step(m, devs[0], reloads[0], budget, seq=prompt, context=prompt)
        dec, reload_s = spill_step(m, devs[0], reloads[0], budget, seq=1, context=ctx)
        _, spilled, count = spill_plan(m, budget)
        print(
            f"{cls}1-spill (B1)   {pre.total_s:7.3f} {dec.total_s:7.4f} {1 / dec.total_s:6.2f} |"
            f" spilled {spilled / GB:.2f} GB in {count} tensors, reload {reload_s:.3f} s/token"
        )
        rows.append((f"{cls}1-spill", pre.total_s, dec.total_s))
    print("\nlargest equal one-way latency (ms) for 5 and 1 token/s; negative = unreachable")
    for cls, counts in (("mini", (2, 4, 8)), ("gpu_desktop", (2, 4, 8))):
        c = DEVICE_CLASSES[cls]
        dev = Dev(c.flops, c.memory_Bps, c.launch_s)
        step = pipeline_step(m, [dev], [], seq=1, context=ctx)
        for n in counts:
            a5, a1 = (1e3 * max_latency_for_rate(r, step.total_s, n) for r in (5, 1))
            print(f"  {cls} x{n}: 5 token/s <= {a5:8.1f} ms   1 token/s <= {a1:8.1f} ms")
    print("\ntensor parallelism, decode at mid context (TPOT_s; break-even latency vs pipeline)")
    c = DEVICE_CLASSES["mini"]
    dev = Dev(c.flops, c.memory_Bps, c.launch_s)
    for p in (2, 4):
        cells = []
        for tier, link in NETWORK_TIERS.items():
            hop = ((link.one_way_latency_s, min(link.uplink_Bps, link.downlink_Bps)),)
            cells.append(f"{tier} {tp_step(m, dev, hop, p, seq=1, context=ctx).total_s:.3f}")
        stars = [
            1e3 * tp_break_even_latency(m, dev, p, context=ctx, bytes_per_s=rate)
            for rate in (math.inf, 125e6, 12.5e6)
        ]
        print(
            f"  mini TP p={p}: rounds/token {tp_sync_rounds(m, p)}; "
            + ", ".join(cells)
            + "; break-even latency at infinite / 1 Gbit / 100 Mbit: "
            + " / ".join(f"{x:.3f} ms" for x in stars)
            + " (negative: TP never wins)"
        )
    print("\nbreak-even one-way latency vs single-device spill (decode), equal devices")
    for cls in ("mini", "gpu_desktop"):
        devs, _, reloads = from_scenario(make_devices((cls,), NETWORK_TIERS["lan"]))
        budget = devs[0].mem_bytes - SPILL_RESERVE_BYTES
        dec, _ = spill_step(m, devs[0], reloads[0], budget, seq=1, context=ctx)
        base = pipeline_step(m, [devs[0]], [], seq=1, context=ctx).total_s
        cells = [
            f"S={n}: {1e3 * break_even_latency_vs_spill(dec.total_s, base, n, 16384 / 12.5e6):.0f} ms"
            for n in (2, 4, 8)
        ]
        print(f"  {cls}: " + ", ".join(cells))
    print("\nmany requests, visit-FIFO steady state (decode at mid context)")
    for tier, link in NETWORK_TIERS.items():
        devs, hops, _ = from_scenario(make_devices(("mini",) * 4, link))
        step = pipeline_step(m, devs, hops, seq=1, context=ctx)
        row = [closed_pipeline(step.stage_s, step.hop_s, n) for n in (1, 2, 4, 8, 16)]
        print(
            f"  mini4-{tier}: fill N* = {row[0]['fill_requests']:.1f}, ceiling "
            f"{row[0]['ceiling_tokens_per_s']:.2f} token/s; token/s at N=1,2,4,8,16: "
            + ", ".join(f"{r['tokens_per_s']:.2f}" for r in row)
            + "; TPOT_s: " + ", ".join(f"{r['tpot_s']:.2f}" for r in row)
        )  # fmt: skip
    mixed = make_devices(("gpu_desktop", "mini", "mini", "laptop"), NETWORK_TIERS["metro"])
    devs, hops, _ = from_scenario(mixed)
    per_layer = [sum(layer_time(m, d, 1, ctx)[:2]) for d in devs]
    caps = [math.floor((d.mem_bytes - SPILL_RESERVE_BYTES) / m.layer_weight_bytes()) for d in devs]
    best, tau = throughput_split(per_layer, caps, m.layers)
    even = even_split(m.layers, 4)
    even_tau = max(n * x for n, x in zip(even, per_layer, strict=True))
    fast = latency_split(per_layer, caps, m.layers)
    print(f"  mixed4-metro (gpu_desktop, mini, mini, laptop): memory caps {caps} layers")
    print(
        f"    throughput-optimal split {best}: ceiling {1 / tau:.2f} token/s "
        f"(even split would give {1 / even_tau:.2f}); single-request-optimal split {fast}: "
        f"compute {sum(n * x for n, x in zip(fast, per_layer, strict=True)):.3f} s vs "
        f"{sum(n * x for n, x in zip(best, per_layer, strict=True)):.3f} s"
    )
    print("\nillustrative instability numbers (parameters are examples, not the study's)")
    devs, hops, _ = from_scenario(make_devices(("mini",) * 4, NETWORK_TIERS["international"]))
    step = pipeline_step(m, devs, hops, seq=1, context=ctx)
    x = 16384 / 12.5e6
    pre = pipeline_step(m, devs, hops, seq=prompt, context=prompt)
    pre_x = [prompt * 16384 / 12.5e6] * 3 + [4 / 12.5e6]
    for label, up_s, down_s in (
        ("outage 2 s every 60 s", 60, 2),
        ("outage 10 s every 600 s", 600, 10),
    ):
        links = [(x, 1 / up_s, 1 / down_s)] * 4
        t0 = step.total_s
        ttft = onoff_ttft_mean(pre.total_s, [(v, 1 / up_s, 1 / down_s) for v in pre_x])
        print(
            f"  mini4-international, each hop {label}, stationary start, 64-token requests:\n"
            f"    TTFT mean {ttft:.3f} s (no outage {pre.total_s:.3f});"
            f" TPOT mean {onoff_tpot_mean(t0, links):.3f} s (no outage {t0:.3f}),"
            f" p95 over requests {onoff_tpot_quantile(t0, links, 64, 0.95):.3f} s\n"
            f"    inter-token p99 {onoff_itl_quantile(t0, links, 0.99):.2f} s;"
            f" longest gap of a request: mean {onoff_longest_gap_mean(t0, links, 64):.2f} s,"
            f" p95 {onoff_longest_gap_quantile(t0, links, 64, 0.95):.2f} s;"
            f" P(request never stalls) {onoff_p_no_stall(t0, links, 64):.3f}"
        )
    req = pipeline_request(m, devs, hops, prompt_length=prompt, decode_steps=64)
    for session_min in (10, 60, 600):
        for frac, tag in ((1.0, "full re-prefill"), (0.25, "one stage re-prefill")):
            out = churn_completion(
                req["ttft_s"], req["tpot_s"], 256, 4, 1 / (60 * session_min), 10.0, frac
            )
            print(
                f"  4 devices, mean session {session_min} min, 256 tokens, {tag}: "
                f"P(no interruption) {out['p_uninterrupted']:.3f}, goodput ratio "
                f"{out['goodput_ratio']:.3f}, stall per departure {out['stall_s']:.1f} s"
            )
    return rows


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description="Print the prediction table for the study.")
    cli.add_argument("--prompt", type=int, default=256)
    cli.add_argument("--steps", type=int, default=8)
    args = cli.parse_args()
    pilot_table(args.prompt, args.steps)
