#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under Apache 2.0 license as described in the file LICENSE.
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/Llaminar/ml-research
"""Track 103. Exact integer checks and synthetic, capture-calibrated wave replay.

Results on stdout are deterministic. A separate CPU timing diagnostic goes to stderr.
"""
from fractions import Fraction
from itertools import accumulate, product
import json
from math import ceil
from pathlib import Path
from random import Random
from statistics import median
import sys
from time import process_time_ns
from typing import NamedTuple

DOCS = Path(__file__).resolve().parent / "docs"
L, S, K, E, TOP, WINDOW = 48, 16, 4, 512, 10, 16
SEED, Q, PAIRS, TICK = 30103, 1 << 16, 6, 4  # interference tick in microseconds


class Plan(NamedTuple):
    w: int
    v: int
    i: int = 0
    ops: int = 1


IDLE = Plan(0, 0, 0, 0)


def totals(wave):
    return Plan(*(sum(column) for column in zip(*wave))) if wave else IDLE


def exact(menus, slots=S, limit=None):
    """Bellman rows and predecessor indices. Index zero in every menu is idle."""
    stride = 1 if limit is None else limit + 1
    size = (slots + 1) * stride
    prev = [0] * size
    history = []
    for menu in menus:
        assert menu[0] == IDLE
        row = prev.copy()
        arg = [0] * size
        for k, (w, v, i, _) in enumerate(menu[1:], 1):
            if limit is None:
                for s in range(w, slots + 1):
                    score = prev[s - w] + v
                    if score > row[s]:
                        row[s], arg[s] = score, k
            else:
                delta = w * stride + i
                for offset in range(w * stride, size, stride):
                    for idx in range(offset + i, offset + stride):
                        score = prev[idx - delta] + v
                        if score > row[idx]:
                            row[idx], arg[idx] = score, k
        prev = row
        history.append(arg)
    idx = size - 1
    chosen = []
    for menu, arg in zip(reversed(menus), reversed(history)):
        p = menu[arg[idx]]
        chosen.append(p)
        idx -= p.w * stride + (0 if limit is None else p.i)
    wave = chosen[::-1]
    out = totals(wave)
    assert out.v == prev[-1] and out.w <= slots and (limit is None or out.i <= limit)
    return wave


def priced(menus, slots, limit, a, b):
    """A separable maximizer and a weak-duality certificate, with exact arithmetic."""
    assert min(a, b) >= 0

    def reduced(p):
        return p.v - a * p.w - b * p.i

    wave = [max(m, key=reduced) for m in menus]
    return wave, a * slots + b * limit + sum(map(reduced, wave))


def dual_schedule(menus, slots, limit):
    """Bounded search for useful integer prices. Certify or solve the primal exactly."""
    vmax = max((p.v for m in menus for p in m), default=0)
    # At each interference price, bisect the nonincreasing slot demand.
    best = None
    max_b = max(((p.v+p.i-1)//p.i for m in menus for p in m if p.i), default=0)
    for b in range(max_b + 1):
        lo, hi = 0, vmax
        while lo <= hi:
            a = (lo + hi) // 2
            wave, upper = priced(menus, slots, limit, a, b)
            t = totals(wave)
            key = (upper, a, b)
            if best is None or key < best:
                best = key
            if t.w <= slots and t.i <= limit and t.v == upper:
                return wave, key
            if t.w > slots:
                lo = a + 1
            else:
                hi = a - 1
    wave = exact(menus, slots, limit)
    assert totals(wave).v <= best[0]
    return wave, best


def raw(menus, slots=S, cap=4):
    """Choose the largest remaining eligible complete plan, taking one per layer."""
    ranked = sorted(((l, p) for l, m in enumerate(menus) for p in m[1:] if p.ops <= cap),
                    key=lambda entry: -entry[1].v)
    result = [IDLE] * len(menus)
    for l, p in ranked:
        if result[l] == IDLE and p.w <= slots and p.v > 0:
            slots -= p.w
            result[l] = p
    return result


def marginal(menus, slots=S):
    """Take the best exposed next prefix by marginal value per additional slot."""
    indices = [0] * len(menus)
    while slots:
        ready = []
        for l, (m, j) in enumerate(zip(menus, indices)):
            if j + 1 == len(m):
                continue
            dw, dv = m[j + 1].w - m[j].w, m[j + 1].v - m[j].v
            if dw <= slots:
                ready.append((Fraction(dv, dw), -l, dw))
        if not ready:
            break
        _, neg_l, dw = max(ready)
        slots -= dw
        indices[-neg_l] += 1
    return [m[j] for m, j in zip(menus, indices)]


def prefixes(gains):
    return [IDLE] + [Plan(k, v, 0, k) for k, v in enumerate(accumulate(gains), 1)]


def verify():
    """Small exhaustive oracles for both DPs, exchange, pricing and tail claims."""
    def value(menus, s, i=None):
        return totals(exact(menus, s, i)).v

    assert value([], 5) == 0 and value([[IDLE, Plan(0, 4)]], 0) == 4
    wide = [[IDLE, p] for p in (Plan(4, 10), Plan(2, 8), Plan(2, 8))]
    assert totals(raw(wide, 4)).v == 10 and value(wide, 4) == 16
    density = [[IDLE, Plan(2, 7)], [IDLE, Plan(3, 10)]]
    assert totals(marginal(density, 3)).v == 7 and value(density, 3) == 10
    tie = [prefixes([0, 10]), prefixes([4])]
    assert totals(marginal(tie, 2)).v == 4 and value(tie, 2) == 10
    for n in range(2, 17):
        v = 10_000
        ms = [[IDLE, Plan(2*n, v+1)]] + [[IDLE, Plan(2, v)]] * n
        assert totals(raw(ms, 2*n)).v == v+1 and value(ms, 2*n) == n*v
        for cap in range(n):
            cold = [prefixes([3])] * n
            assert value([prefixes([9]*n)] + cold, n) - value(
                [prefixes([9]*cap)] + cold, n) == (n-cap)*6
    rng = Random(SEED)
    for _ in range(40):
        gains = [sorted((rng.randrange(13) for _ in range(rng.randrange(6))), reverse=True)
                 for _ in range(4)]
        menus = [prefixes(g) for g in gains]
        ranked = sorted(sum(gains, []), reverse=True)
        for s in range(len(ranked) + 2):
            sub = [x for x in ranked if rng.randrange(2)][:s]
            assert sum(sub) <= sum(ranked[:s]) == value(menus, s) == totals(marginal(menus, s)).v
        ms = [[IDLE] + [Plan(rng.randrange(1, 5), rng.randrange(15), rng.randrange(6))
                        for _ in range(2)] for _ in range(4)]
        feasible = [totals(x) for x in product(*ms)]
        assert value(ms, 0) == 0
        for s in range(6):
            opt = value(ms, s)
            assert opt == max(t.v for t in feasible if t.w <= s)
            assert opt == max(p.v + value(ms[1:], s-p.w) for p in ms[0] if p.w <= s)
            assert opt <= value(ms, s+1)
            assert value(ms[:2], s//2) + value(ms[2:], s-s//2) <= opt
            assert opt <= value(ms[:2], s) + value(ms[2:], s)
            for i in range(6):
                out = exact(ms, s, i)
                assert len(out) == len(ms) and all(p in m for p, m in zip(out, ms))
                v = totals(out).v
                assert v == max(t.v for t in feasible if t.w <= s and t.i <= i)
                assert v <= min(value(ms, s+1, i), value(ms, s, i+1))
        out, (bound, _, _) = dual_schedule(ms, 4, 5)
        assert totals(out).v == value(ms, 4, 5) <= bound
        for a, b in product([0, Fraction(3, 2), 5], repeat=2):
            z, dual = priced(ms, 4, 5, a, b)
            t = totals(z)
            assert all(p in m for p, m in zip(z, ms))
            assert sum(p.v-a*p.w-b*p.i for p in z) == t.v-a*t.w-b*t.i
            assert value(ms, 4, 5) <= dual == t.v + a*(4-t.w) + b*(5-t.i)
            assert t.v == value(ms, t.w, t.i) == priced(ms, t.w, t.i, a, b)[1]
            # Complementary slackness includes unused zero-priced resources.
            s, i = t.w + (a == 0), t.i + (b == 0)
            assert value(ms, s, i) == t.v == priced(ms, s, i, a, b)[1]
    switch = [[IDLE, Plan(1, 8, 4), Plan(1, 6, 1)]]
    assert (value(switch, 1, 4), value(switch, 1, 1)) == (8, 6)
    gap = [[IDLE, Plan(2, 2)]]
    assert value(gap, 1, 0) == 0 < dual_schedule(gap, 1, 0)[1][0] == 1
    for i in [0, 5, 10**9]:
        assert totals(exact([[IDLE, Plan(1, 1, i+1)]], 1)).i > i
        base = [rng.randrange(100) for _ in range(201)]
        wave = [t + rng.randint(0, i) for t in base]
        assert all(w <= t+i for t, w in zip(base, wave)) and p99(wave) <= p99(base) + i
    assert L * (S+1) * 5 == 4080


def p99(seq):
    return sorted(seq)[ceil(99*len(seq)/100)-1]


def capture():
    live = json.loads((DOCS / "qfn_live_numerical_profile_q4kxl.json").read_text(encoding="utf8"))
    oos = json.loads((DOCS / "qfn_batch20_outofsample_validation.json").read_text(encoding="utf8"))
    arch = live["architecture"]
    assert (arch["n_layers"], arch["moe_routed_experts"], arch["moe_top_k"]) == (L, E, TOP)
    router = live["package_b_moe_router_experts_lmhead"]["router_decode"]
    gini = [layer["gini"] for layer in router["per_layer"]]
    assert len(gini) == L
    data = oos["track63b_cross_prompt_residency_and_rescues"]["by_C"]["50"]
    rescue = data["rescue_b3_k4_u_hodec"]
    n = rescue["actual_swaps_48L"]
    # Rounded microseconds per payload from the PCIe scenario totals.
    gen4, gen3 = [round(1000*rescue[f"pcie{g}_ms_async"]/n) for g in (4, 3)]
    return data, gini, gen4, gen3, rescue["pcie_mb_total"]/n


def scenarios(gen4, gen3):
    rng = Random(SEED)
    mixed, shift, ties = [], [], []
    for l in range(L):
        # A prefix of up to four mixed-width transactions.
        w = v = 0
        menu = [IDLE]
        for k in range(1, 5):
            width = rng.randint(1, 4)
            w += width
            v += rng.randint(8, 32)
            menu.append(Plan(w, v, w, k))
        mixed.append(menu)
        hot = {0: 99, 1: 55, 46: 14, 47: 8}
        rate = hot.get(l, 1)
        shift.append([IDLE] + [Plan(k, rate*k, k, k) for k in (1, 2, 4, 8)])
        width = 2 + l % 2
        if l % 3:
            ties.append([IDLE] + [Plan(k, 0 if k < width else 15*width+l % 7, k, k)
                                  for k in range(1, width+1)])
        else:
            ties.append([IDLE, Plan(1, 8+l % 5, 1)])
    assert sum(shift[l][-1].v for l in hot)*5 == 4*sum(m[-1].v for m in shift)
    yield "mixed", mixed, S
    yield "shift80", shift, S
    yield "cohorts", ties, S
    for rig, dma in (("CUDA/CPU", gen4), ("ROCm/CPU", gen3)):
        menus = []
        for l in range(L):
            cpu = l % 3 != 0
            cost = ceil(0.08*dma/TICK) if cpu else 1
            rate = (23 if cpu else 10) + l % 7
            menus.append([IDLE] + [Plan(k, k*rate-k*(k-1), k*cost, k) for k in range(1, 5)])
        yield rig, menus, 24


def single_wave(gen4, gen3):
    print("\n1. Single wave | value/exposure (4 us ticks) | S=16")
    print("case       cap    raw2    raw4    next    MCKP   exact2D  dualUB   a,b")
    for name, menus, limit in scenarios(gen4, gen3):
        assert len(menus) == L and sum((S+1)*len(m) for m in menus) <= 4080
        wave, (bound, a, b) = dual_schedule(menus, S, limit)
        methods = [raw(menus, cap=2), raw(menus), marginal(menus), exact(menus), wave]
        results = [totals(x) for x in methods]
        assert all(t.w <= S and t.v <= results[3].v for t in results)
        assert results[-1].i <= limit and results[-1].v == totals(exact(menus, S, limit)).v
        assert all(t.v <= results[-1].v for t in results if t.i <= limit)
        print(f"{name:9} {limit:4}", *(f"{t.v:4}/{t.i:2}" for t in results),
              f"{bound:7}   {a},{b}")
    mixed = next(scenarios(gen4, gen3))[1]
    samples = []
    for _ in range(9):
        start = process_time_ns()
        for _ in range(100):
            exact(mixed)
        samples.append((process_time_ns()-start)/100_000)
    print(f"Python CPU median {median(samples):.1f} us/wave (9 x 100, traceback included). "
          "See companion note for the separately timed C++ kernel.", file=sys.stderr, flush=True)


# Each window contains 16 top-10 draws per layer. Only the first six pairs
# can change residence. The remaining experts contribute equal work to all runs.
SHIFT, BURST, RETURN, END = 24, 88, 116, 176
N = L*PAIRS


def routing(data, gini):
    """Synthetic top-50 sets at the captured prefill overlap, with decode hit rates."""
    rng = Random(SEED + 1)
    jacc = data["jacc_p5pf_hopf"]
    common = round(L*100*jacc/(1+jacc))
    overlap = common/(100*L-common)
    assert abs(overlap-jacc) < 0.001
    layers = []
    for l in range(L):
        ids = rng.sample(range(E), E)
        shared = common//L + (l < common % L)
        prose, code = ids[:50], ids[50:100-shared] + ids[50-shared:50]
        assert len(set(prose) & set(code)) == shared and len(code) == 50
        pairs = list(zip(prose[:PAIRS], code[:PAIRS]))
        sources = []
        for hot, key in [(prose, "insample_p5_dec"), (code, "insample_ho_dec")]:
            hot_set = set(hot)
            prob = data[key] + 0.8*(gini[l] - sum(gini)/L)
            assert 0 < prob < 1
            sources.append((hot, [e for e in ids if e not in hot_set], prob))
        layers.append((pairs, sources))
    trace = []
    for t in range(END):
        is_code = SHIFT <= t < RETURN and not BURST <= t < BURST+3
        window = []
        for pairs, sources in layers:
            hot, tail, prob = sources[is_code]
            counts = [0]*E
            for _ in range(WINDOW):
                h = sum(rng.random() < prob for _ in range(TOP))
                for expert in rng.sample(hot, h) + rng.sample(tail, TOP-h):
                    counts[expert] += 1
            assert sum(counts) == TOP*WINDOW and max(counts) <= WINDOW
            window.extend((counts[p], counts[c]) for p, c in pairs)
        trace.append(window)
    return trace, overlap


class Cost(NamedTuple):
    dma: int       # microseconds for the paired job
    ticks: int     # exposed disruption
    gain: int      # microseconds saved per incremental hit


def hardware(gen4, gen3, mb, mixed):
    """Bandwidth proxies from docs/qfn_mtp_branching_strategy.md, measured rates row."""
    cuda, rocm, cpu = 873.8, 876.8, (102.73+110.00)/2
    # A balanced full read is a time scale, not a timing of the hybrid deployment.
    aggregate = 2*cuda + (4*rocm if mixed else 2*cpu)
    window_us = round(WINDOW*L*TOP*mb*1000/aggregate)
    local_gain = round(mb*1000/cuda)
    cpu_gain = round(mb*1000*(1/cpu-1/cuda))
    costs = []
    for j in range(N):
        cross = (j*7 + j//PAIRS) % 5 != 0
        if cross and mixed:
            dma, fraction, gain = gen4+gen3, 0.04, local_gain
        elif cross:
            dma, fraction, gain = 2*gen4, 0.08, cpu_gain
        else:
            dma, fraction, gain = gen4, 0.03, local_gain
        costs.append(Cost(dma, ceil(dma*fraction/TICK), gain))
    return costs, window_us


def update(obs, smooth, cusum, delta, costs, unified):
    """Use completed counts only. Credits retain their fixed prose/code orientation."""
    resets = 0
    for l in range(L):
        jobs = range(l*PAIRS, (l+1)*PAIRS)
        reset = False
        if unified:
            error = sum(abs(x*Q-y) for j in jobs for x, y in zip(obs[j], smooth[j]))
            cusum[l] = max(0, cusum[l]+error-12*Q)
            if cusum[l] >= 20*Q:
                cusum[l] = 0
                reset = True
                resets += 1
        for j in jobs:
            p, c = obs[j]
            if unified:
                fee = costs[j].ticks*TICK
                delta[j] = min(fee, max(-fee, delta[j] + (c-p)*costs[j].gain))
                assert -fee <= delta[j] <= fee
                smooth[j] = tuple(x*Q if reset else (3*old+x*Q)//4
                                  for old, x in zip(smooth[j], obs[j]))
            else:
                smooth[j] = tuple((3*old+x+2)//4 for old, x in zip(smooth[j], obs[j]))
    return resets


def schedule(obs, smooth, delta, owner, costs, window_us, unified, limit):
    """Build feasible prefix plans, then dispatch chosen paired jobs on four lanes."""
    menus, order, rates = [], [], {}
    # At most seven other jobs ahead. The earliest free stream has no more
    # than their total work divided by K. This makes lag pricing separable.
    wait = ceil((S//2-1)*max(c.dma for c in costs)/K)
    for l in range(L):
        candidates = []
        for j in range(l*PAIRS, (l+1)*PAIRS):
            sign = 1-2*owner[j]
            diff = sign*(smooth[j][1]-smooth[j][0])
            if diff <= 0:
                continue
            dma, ticks, gain = costs[j]
            fee = TICK*ticks
            if unified:
                if sign*delta[j] != fee:
                    continue
                # Q16 estimated gain per window, amortized over 16 future windows.
                g = diff*gain
                score = (g*(16*window_us-wait-dma))//(window_us*Q) - fee
            else:
                g = sign*(obs[j][1]-obs[j][0])*gain
                score = 16*g - dma - fee
            if score > 0:
                candidates.append((score, j))
                rates[j] = Fraction(g, dma)
        candidates.sort(key=lambda x: -x[0])
        order.append([j for _, j in candidates])
        menu = [IDLE]
        v = i = 0
        for k, (score, j) in enumerate(candidates, 1):
            v += score
            i += costs[j].ticks
            # At most five plans including idle. Large prefixes can replace a cap.
            if k in (1, 2, 4, len(candidates)):
                menu.append(Plan(2*k, v, i, k))
        menus.append(menu)
    wave = exact(menus, S, limit) if unified else raw(menus, S, 4)
    jobs = [j for ids, p in zip(order, wave) for j in ids[:p.ops]]
    assert len(jobs)*2 == totals(wave).w <= S
    assert sum(costs[j].ticks for j in jobs) == totals(wave).i
    if unified:
        jobs.sort(key=lambda j: -rates[j])
    streams, done = [0]*K, {}
    for j in jobs:
        k = min(range(K), key=streams.__getitem__)
        streams[k] += costs[j].dma
        done[j] = streams[k]
        assert done[j] <= min(wait+costs[j].dma, window_us)
    return done


class Result(NamedTuple):
    saved_us: float
    swaps: int
    tail_us: int
    recovery: int | None


def recovery(placed):
    """First window boundary with at least 80 percent of pairs in code state."""
    return next((t-SHIFT for t in range(SHIFT, BURST) if placed[t]*5 >= 4*N), None)


def online(trace, costs, window_us, unified, limit):
    owner = [0]*N
    delta = [-c.ticks*TICK for c in costs]
    cusum = [0]*L
    smooth = [(0, 0)]*N
    pending = {}
    spikes, placed = [], []
    numerator = swaps = resets = 0
    for t, obs in enumerate(trace):
        # Decisions made after window t-1 arrive partway through t. Charge
        # exposure once, and integrate the two residence intervals exactly.
        fee = sum(costs[j].ticks*TICK for j in pending)
        spikes.append(fee)
        swaps += len(pending)
        numerator -= fee*window_us
        for j, (p, c) in enumerate(obs):
            duration = owner[j]*window_us
            if j in pending:
                duration += (1-2*owner[j])*(window_us-pending[j])
                owner[j] ^= 1
            assert 0 <= duration <= window_us
            numerator += duration*(c-p)*costs[j].gain
        placed.append(sum(owner))
        resets += update(obs, smooth, cusum, delta, costs, unified)
        if t+1 < len(trace):
            pending = schedule(obs, smooth, delta, owner, costs, window_us, unified, limit)
    if unified:
        assert resets > 0
        assert limit is None or max(spikes) <= limit*TICK
    return Result(numerator/window_us, swaps, p99(spikes), recovery(placed))


def clairvoyant(trace, costs):
    """Independent two-state hindsight DPs with real fees, free simultaneity and zero lag."""
    spikes, placed = [0]*len(trace), [0]*len(trace)
    saved = swaps = 0
    for j, cost in enumerate(costs):
        fee = cost.ticks*TICK
        # Before the trace only the prose endpoint is resident.
        prev = [0, -fee]
        parents = []
        for obs in trace:
            p, c = obs[j]
            back = [int(prev[1]-fee > prev[0]), int(prev[1] >= prev[0]-fee)]
            parents.append(back)
            prev = [max(prev[0], prev[1]-fee), max(prev[1], prev[0]-fee)+(c-p)*cost.gain]
        state = int(prev[1] > prev[0])
        saved += prev[state]
        check = 0
        for t in reversed(range(len(trace))):
            placed[t] += state
            p, c = trace[t][j]
            check += state*(c-p)*cost.gain
            before = parents[t][state] if t else 0
            if state != before:
                swaps += 1
                spikes[t] += fee
                check -= fee
            state = before
        assert check == max(prev)
    return Result(saved, swaps, p99(spikes), recovery(placed))


def unified_trace(data, gini, gen4, gen3, mb):
    trace, overlap = routing(data, gini)
    print(f"\n2. Synthetic {END} x {WINDOW} tokens | 48L, 512 experts, top-10, K=4 | "
          f"hot-set J={overlap:.5f}")
    print(f"Archive Gen4/Gen3 {gen4}/{gen3} us per payload | shift {SHIFT}, "
          f"burst {BURST}..{BURST+2}, return {RETURN}")
    print("rig          policy       saved_ms    swaps   p99_us  recover   upper%")
    for mixed, name, limit in [(False, "2CUDA/2CPU", 36), (True, "2CUDA/4ROCm", 24)]:
        costs, window_us = hardware(gen4, gen3, mb, mixed)
        oracle = clairvoyant(trace, costs)
        baseline = online(trace, costs, window_us, False, limit)
        slots_only = online(trace, costs, window_us, True, None)
        unified = online(trace, costs, window_us, True, limit)
        assert max(baseline.saved_us, slots_only.saved_us, unified.saved_us) <= oracle.saved_us
        for label, r in [("baseline", baseline), ("slots-only", slots_only),
                         ("unified", unified), ("hindsight", oracle)]:
            speed = "--" if r.recovery is None else str(r.recovery)
            print(f"{name:12} {label:10} {r.saved_us/1000:10.3f} {r.swaps:8} "
                  f"{r.tail_us:8} {speed:>8} {100*r.saved_us/oracle.saved_us:7.2f}")
        print(f"  modeled window {window_us} us, unified exposure cap {limit*TICK} us")


def main():
    verify()
    data, gini, gen4, gen3, mb = capture()
    print("Track 103 | exhaustive small-instance and theorem checks passed")
    single_wave(gen4, gen3)
    unified_trace(data, gini, gen4, gen3, mb)


if __name__ == "__main__":
    main()
