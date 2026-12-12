#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under Apache 2.0 license as described in the file LICENSE.
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/Llaminar/ml-research
"""Batch 29, Track 97. Exact placement checks and deterministic overlay simulations."""

from collections import Counter
from fractions import Fraction as F
import json
from math import fsum
from pathlib import Path
from random import Random

CAPTURE = Path(__file__).resolve().parent / "docs/qfn_batch20_outofsample_validation.json"
E, K, UNIT = 512, 10, 1_000_000  # one mass unit is one part per million of routed slots
SEED = 29097

# docs/qfn_mtp_branching_strategy.md:62, measured GB/s. Inverse rates are time proxies.
CUDA, ROCM, CPU = 2 * F("873.8"), 4 * F("876.8"), F("102.73") + F("110.00")
# docs/qfn_empirical_trained_qfn_mi50_audit.md:413-423. Whole M=1 times in µs,
# used for relative service slopes only. Neither measurement isolates the MoE.
GPU_TIMES = {"IQ1_S": (7262, 7845), "IQ1_M": (7404, 7939)}


def capped_zipf(s):
    weights = [rank ** -s for rank in range(1, E + 1)]
    for n in range(K):
        scale = (1 - n / K) / fsum(weights[n:])
        if scale * weights[n] <= 1 / K:
            return [1 / K] * n + [scale * w for w in weights[n:]]
    raise AssertionError("no unsaturated ranks")


def fitted_histogram(quota, hit):
    """Fit one captured hit, then round within each side of the cut to preserve it."""
    lo, hi = 0.0, 4.0
    for _ in range(55):
        s = (lo + hi) / 2
        p = capped_zipf(s)
        if fsum(p[:quota]) < hit / UNIT:
            lo = s
        else:
            hi = s
    assert abs(fsum(p[:quota]) * UNIT - hit) < 1e-6

    def rounded(values, total):
        counts = [int(x * UNIT) for x in values]
        order = sorted(range(len(values)), key=lambda i: counts[i] - values[i] * UNIT)
        for i in order[:total - sum(counts)]:
            counts[i] += 1
        return counts

    mass = rounded(p[:quota], hit) + rounded(p[quota:], UNIT - hit)
    assert sum(mass) == UNIT and sum(mass[:quota]) == hit
    assert mass == sorted(mass, reverse=True) and mass[0] <= UNIT // K
    return s, mass


def placement(mass, quota, a, b, t):
    """Prove global discrete optimality by reaching the best integer relaxation."""
    assert a > 0 and b > 0 and t >= 0 and 0 < quota <= E // 2
    low, high = sum(mass[-quota:]), sum(mass[:quota])
    # Same fixed-count cost differences as the two-tier planner, ties by rank.
    chosen = sorted(range(E), key=lambda i: ((a - b) * mass[i], i))[:quota]
    baseline = sum(mass[i] for i in chosen)
    assert baseline == (high if a <= b else low)

    def peak(h):
        return max(a * h / UNIT, b * (UNIT - h) / UNIT + t)

    star = min(F(1), (b + t) / (a + b))
    optimum = max(t, a * (b + t) / (a + b))
    assert peak(star * UNIT) == optimum
    if high > star * UNIT:
        assert peak(high) / optimum == high / (star * UNIT) > 1
    # Monotone on either side. Clamp both adjacent integers to the quota interval.
    floor = int(star * UNIT)
    best = min((max(low, min(high, h)) for h in (floor, floor + 1)), key=peak)
    # Each disjoint exchange replaces rank i by its cold mirror. A subset-sum
    # bitset constructs a witness. Hitting the lower bound certifies it even
    # against all other swaps, including exchanges outside these pairs.
    deltas = [mass[i] - mass[-1 - i] for i in range(quota)]
    reachable = [1]
    for delta in deltas:
        reachable.append(reachable[-1] | (reachable[-1] << delta))
    gap = high - best
    assert (reachable[-1] >> gap) & 1, (quota, high, best, gap)
    owners = set(range(quota))
    for i in reversed(range(quota)):
        if not (reachable[i] >> gap) & 1:
            owners.remove(i)
            owners.add(E - 1 - i)
            gap -= deltas[i]
    assert gap == 0 and len(owners) == quota and sum(mass[i] for i in owners) == best
    assert optimum <= peak(best) <= peak(baseline)
    if a < b and high > best:
        assert a * high + b * (UNIT - high) < a * best + b * (UNIT - best)
    return star, best, len(owners - set(chosen)), peak(baseline) / peak(best)


def tier_sweep():
    data = json.loads(CAPTURE.read_text(encoding="utf-8"), parse_float=F)
    curves = data["track63b_cross_prompt_residency_and_rescues"]["by_C"]
    phase, oracle = "phase_ho_pf_to_dec", "insample_ho_dec"
    assert curves["128"][phase] == F("0.734207")
    assert curves["192"][phase] == F("0.828495")
    print("Captured held-out C / prefill→decode / in-sample decode")
    for c, row in sorted(curves.items(), key=lambda pair: int(pair[0])):
        assert 0 < row[phase] <= row[oracle] <= 1
        print(f"{c:>3}  {float(row[phase]):.6f}  {float(row[oracle]):.6f}")

    print("CUDA2/ROCm4 model   C    Zipf    Hmax     H*       Hchosen   swaps   gain")
    gains = []
    fixtures = [(phase, 128), (phase, 192), (oracle, 50), (oracle, 64),
                ("insample_p5_dec", 64)]
    for field, quota in fixtures:
        hit = curves[str(quota)][field]
        s, mass = fitted_histogram(quota, int(hit * UNIT))
        for name, (a, b) in GPU_TIMES.items():
            for t in (F(0), F(a, 50), F(11, 20) * (a + b) - b):
                star, best, swaps, ratio = placement(mass, quota, F(a), F(b), t)
                assert a < b and 0 < swaps <= quota and best < hit * UNIT
                assert abs(best / UNIT - float(star)) < 1 / UNIT
                if t > F(a, 50):
                    assert best == star * UNIT == 550_000
                gains.append(ratio)
                if name == "IQ1_S" and t != F(a, 50):
                    print(f"{name} τ/a={float(t/a):.3f} {quota:3}  {s:.4f}  {float(hit):.6f}"
                          f"  {float(star):.6f}  {best/UNIT:.6f}   {swaps:3}   {float(ratio):.4f}×")
    assert F("1.30") < min(gains) < F("1.35") and F("1.75") < max(gains) < F("1.80")
    print(f"{len(gains)} GPU cases: {float(min(gains)):.4f}–{float(max(gains)):.4f}×")

    # Memory-only controls. Four full-rate MI50s reverse the additive ranking.
    for quota in (128, 192):
        _, mass = fitted_histogram(quota, int(curves[str(quota)][phase] * UNIT))
        for label, fast, other in (("CUDA2/ROCm4", CUDA, ROCM), ("CUDA2/CPU2", CUDA, CPU),
                                    ("ROCm2/CPU2", ROCM / 2, CPU)):
            a, b = 1 / fast, 1 / other
            star, best, swaps, ratio = placement(mass, quota, a, b, F(0))
            if a < b:
                assert star * UNIT > sum(mass[:quota]) == best and swaps == 0 and ratio == 1
            else:
                assert best > sum(mass[-quota:]) and swaps > 0 and ratio > 1
            print(f"DRAM {label} C={quota} H*={float(star):.6f} best={best/UNIT:.6f}"
                  f" gain={float(ratio):.4f}×")
        for t in (F(1), F(3, 2)):
            assert placement(mass, quota, F(1), F(2), t) == (1, sum(mass[:quota]), 0, 1)


def find_moe_overlay_placement_cycle(current, desired, excluded, participants, first_start=0):
    """findMoEOverlayPlacementCycle (MoEOverlayCycleSearch.h:53–106) plus per-root counts."""
    experts = len(current)
    visited = [False] * participants
    sources = [0] * participants
    next_edges = [0] * participants
    cycle = [0] * participants
    visits = 0
    by_root = []
    for first in range(first_start, experts):
        if excluded[first] or current[first] == desired[first]:
            continue
        start, target = current[first], desired[first]
        cycle[0] = first
        for p in range(participants):
            visited[p] = False
        visited[start] = visited[target] = True
        depth = 1
        sources[depth] = target
        next_edges[depth] = 0
        by_root.append(0)
        while True:
            descended = False
            source = sources[depth]
            for expert in range(next_edges[depth], experts):
                visits += 1
                by_root[-1] += 1
                assert by_root[-1] <= (participants - 1) * experts
                next_edges[depth] = expert + 1
                if (excluded[expert] or expert == first or current[expert] != source
                        or current[expert] == desired[expert]):
                    continue
                destination = desired[expert]
                cycle[depth] = expert
                if destination == start:
                    return cycle[:depth + 1], visits, by_root
                if not visited[destination] and depth + 1 < participants:
                    visited[destination] = True
                    depth += 1
                    sources[depth] = destination
                    next_edges[depth] = 0
                    descended = True
                    break
            if descended:
                continue
            if depth == 1:
                break
            depth -= 1  # do not clear visited
    return [], visits, by_root


def decompose(current, desired, participants):
    assert Counter(current) == Counter(desired)
    excluded = [False] * len(current)
    remaining = {i for i, v in enumerate(current) if v != desired[i]}
    cycles, visits = [], 0
    while True:
        cycle, count, roots = find_moe_overlay_placement_cycle(
            current, desired, excluded, participants)
        if not cycle:
            assert not remaining and not roots and count == 0
            break
        assert roots == [count] and cycle[0] == min(remaining)
        assert count <= (participants - 1) * len(current)
        assert 2 <= len(cycle) <= participants
        assert len({current[i] for i in cycle}) == len(cycle)
        for i, j in zip(cycle, cycle[1:] + cycle[:1]):
            assert desired[i] == current[j] and not excluded[i]
            remaining.remove(i)
            excluded[i] = True
        cycles.append(cycle)
        visits += count
    replay = current.copy()
    for cycle in cycles:
        for i in cycle:
            replay[i] = desired[i]
        assert Counter(replay) == Counter(current)
    assert replay == desired
    return cycles, visits


def apply_swaps(load, moves):
    result = load.copy()
    for s, d, cut, add in moves:
        result[s] -= cut
        result[d] += add
    return result


def economy_seeds(load, moves, tiers, prices):
    """One layer, unit projection, zero floor, no other phase change or residency veto."""
    tier = [i for i, (s, d, _, _) in enumerate(moves) if tiers[s] != tiers[d]]
    reserved = apply_swaps(load, [moves[i] for i in tier])
    # Planning.cpp:1104–1123 uses the entire tier baseline for participant moves.
    eligible = []
    for i, move in enumerate(moves):
        base = load if i in tier else reserved
        gain = max(base) - max(apply_swaps(base, [move]))
        if gain > prices[i]:
            eligible.append(i)
    dependent = []
    for i in eligible:
        if i in tier or all(j in eligible for j in tier):
            continue
        cohort = tier + [i]
        gain = max(load) - max(apply_swaps(load, [moves[j] for j in cohort]))
        if gain > sum(prices[j] for j in cohort):
            dependent.append(cohort)
    return eligible, dependent


def tied_stragglers():
    # Each row exchanges distinct hot/cold expert IDs. The synthetic times are ns.
    # M, C and S are individual MI50s, RTX 3090s and scalar CPU sockets.
    fixtures = [
        ("MMMMCC", [10000, 10000, 2000, 3000, 4000, 4000],
         [(0, 2, 3000, 3000), (1, 3, 3000, 3000)]),
        ("MMMMCC", [10000, 10000, 10000, 10000, 1000, 1000],
         [(i, 4 + i % 2, 2500, 2500) for i in range(4)]),
        ("MMMMCC", [10000, 10000, 10000, 1000, 2000, 2000],
         [(0, 4, 2500, 2500), (1, 3, 2500, 2500), (2, 3, 2500, 2500)]),
        ("SSCC", [10000, 10000, 1000, 1500], [(0, 2, 4000, 4000), (1, 3, 4000, 4000)]),
        ("SSMM", [10000, 10000, 2000, 2500], [(0, 2, 3500, 3500), (1, 3, 3500, 3500)]),
    ]
    for tiers, load, moves in fixtures:
        current = [p for s, d, _, _ in moves for p in (s, d)]
        desired = [p for s, d, _, _ in moves for p in (d, s)]
        cycles, _ = decompose(current, desired, len(load))
        assert cycles == [[2 * i, 2 * i + 1] for i in range(len(moves))]
        peak = max(load)
        tied = {p for p, v in enumerate(load) if v == peak}
        assert {move[0] for move in moves} == tied and len(moves) == len(tied) < len(load)
        prices = [300] * len(moves)
        isolated = [peak - max(apply_swaps(load, [move])) for move in moves]
        eligible, dependent = economy_seeds(load, moves, tiers, prices)
        assert isolated == [0] * len(moves) and not eligible and not dependent

        # Use the potential for proposal search. Only the whole cohort pays for migration.
        trial = load.copy()
        drops = []
        for move in moves:
            s, d, cut, add = move
            assert cut == add > 0 and trial[s] == peak and trial[d] < peak - cut
            after = apply_swaps(trial, [move])
            drop = sum(v * v for v in trial) - sum(v * v for v in after)
            assert drop == 2 * cut * (peak - trial[d] - cut) > 0
            assert max(after) == peak or len(drops) == len(tied) - 1
            drops.append(drop)
            trial = after
        assert trial == apply_swaps(load, moves)
        gain = peak - max(trial)
        assert gain > sum(prices) and F(1, 4) <= F(gain, peak) <= F(2, 5)
        print(f"{tiers} ties={len(tied)} eligible={len(eligible)} dependent={len(dependent)}"
              f" peak={peak}→{max(trial)} (-{gain/peak:.0%}) first Φ₂ drop={drops[0]:,}")

    # One tier prerequisite leaves a unique straggler. Here the existing search works.
    control = [(0, 4, 3000, 3000), (1, 2, 3000, 3000)]
    assert economy_seeds([10000, 10000, 2000, 3000, 4000, 4000],
                         control, "MMMMCC", [300, 300]) == ([1], [[0, 1]])


def pack_waves(jobs):
    """First fit on resource sets. Each job specifies duration and occupied lanes."""
    waves = []
    for price, lanes in jobs:
        assert price > 0 and lanes
        for occupied, prices in waves:
            if occupied.isdisjoint(lanes):
                occupied.update(lanes)
                prices.append(price)
                break
        else:
            waves.append((set(lanes), [price]))
    for _, prices in waves:
        assert max(prices) <= sum(prices) <= len(prices) * max(prices)
    return sum(max(prices) for _, prices in waves), len(waves)


def cycle_trials():
    # Attain the bound for P=2. Then exhaust a bad root with parallel edges.
    search = find_moe_overlay_placement_cycle
    assert search([0, 1, 0, 1], [1, 1, 0, 0], [False] * 4, 2) == ([0, 3], 4, [4])
    cur, dst = [0, 1, 1, 2, 3, 4], [1, 2, 2, 1, 4, 3]
    assert search(cur, dst, [False] * 6, 5) == ([1, 3], 16, [12, 4])
    assert search(cur, dst, [False] * 6, 5, 4) == ([4, 5], 6, [6])
    # A shared bridge prevents concurrency despite disjoint participant sets.
    independent = [(100, {0, 1}), (100, {2, 3}), (100, {4, 5})]
    wave, _ = pack_waves(independent)
    shared, _ = pack_waves([(price, lanes | {"bridge"}) for price, lanes in independent])
    assert wave == 100 and shared == 300 and wave < 160 <= shared

    rng = Random(SEED)
    roots = visits = waves = serial = parallel = wins = 0
    for trial in range(500):
        p = rng.randint(2, 12)
        n = E if trial % 50 == 0 else rng.randint(p, 96)
        current = list(range(p)) + [rng.randrange(p) for _ in range(n - p)]
        rng.shuffle(current)
        desired = current.copy()
        while desired == current:
            rng.shuffle(desired)
        cycles, work = decompose(current, desired, p)
        roots += len(cycles)
        visits += work
        # Dedicated point-to-point links. Reciprocal edges share a measured pair
        # price in the source. Longer uncalibrated cycles sum directed prices.
        costs = {(u, v): rng.randint(20, 200) for u in range(p) for v in range(u + 1, p)}
        jobs = []
        for cycle in cycles:
            prices = [costs[tuple(sorted((current[i], desired[i])))] for i in cycle]
            price = max(prices) if len(cycle) == 2 else sum(prices)
            jobs.append((price, {current[i] for i in cycle}))
        total = sum(price for price, _ in jobs)
        packed, count = pack_waves(jobs)
        assert 0 < packed <= total and count <= len(jobs)
        wins += packed < total
        serial += total
        parallel += packed
        waves += count
    assert 0 < wins < 500 and parallel < serial
    print(f"500 deltas: {roots} cycles, {visits} inspections, {waves} waves,"
          f" {wins} strictly faster, {serial}→{parallel} ns ({serial/parallel:.4f}×)")
    print("Independent price 100 < gain 160 ≤ serial price 300 ns")


def phase_check():
    before, after = (1_000_010, 5, 10), (10, 6, 10)
    weights, caps, move = (31, 1, 4), (0, 1, 0), 20_000

    def request(times):
        return sum(w * t for w, t in zip(weights, times))

    def allowed(times, tolerance, cost):
        return (all(t - b <= cap for t, b, cap in zip(times, before, tolerance))
                and request(before) - request(times) > cost)

    pareto = all(a <= b for a, b in zip(after, before))
    gross = request(before) - request(after)
    assert not pareto and not allowed(after, (0, 0, 0), move)
    assert allowed(after, caps, move) and gross - move == 30_979_999
    assert not allowed((10, 7, 10), caps, move) and not allowed(after, caps, gross)
    for ratio in (1, 1000, 10**9):
        old = (ratio * request(after) + 1, 5, 10)
        assert after[1] > old[1] and request(old) > ratio * request(after)
    print(f"Pareto={pareto}, capped={allowed(after, caps, move)}, net={gross-move:,} ns")


if __name__ == "__main__":
    tier_sweep()
    tied_stragglers()
    cycle_trials()
    phase_check()
