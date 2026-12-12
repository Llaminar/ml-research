#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under Apache 2.0 license as described in the file LICENSE.
# SPDX-License-Identifier: Apache-2.0
"""Batch 30, Track 100. Exact scenario replay for asynchronous TieredOverlay.

All input times and signed values are in ns. Only the printed summaries round.
The transfer grid samples the specified path ranges, without hardware sampling.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations_with_replacement, permutations, product
from math import ceil, factorial

HORIZON, SLOTS, STREAMS = 256, 16, 4
U64 = (1 << 64) - 1
U128 = (1 << 128) - 1
# Microseconds by route. Each listed duration has equal weight in its rig.
PEER = (150, 250, 400)
STAGED = (800, 1250, 1800, 2500)
CPU = (1500, 2400, 3200, 4000)
RIGS = {
    "2CUDA/2CPU": PEER + CPU,
    "2CUDA/4ROCm": PEER + STAGED,
    "2ROCm/2CPU": (250, 400, 1250, 2500) + CPU,
}
PERCENT = (5, 10, 15, 20, 25, 30)
CADENCE = (5_000_000, 10_000_000, 25_000_000, 40_000_000)
GAINS = (250, 500, 1000, 2500, 5000, 10_000, 20_000)


def lag(t, p):
    """Quotient and remainder avoid overflow in t + p - 1."""
    assert p > 0
    q, r = divmod(t, p)
    return q + (r != 0)


def legacy(g, h, t, i):
    return g * h - (t + i)


def asynchronous(g, h, t, p, i):
    return g * max(0, h - lag(t, p)) - i


def continuous(g, h, t, p, i):
    return g * max(0, h - F(t, p)) - i


def check_price(g, h, t, p, i):
    n, u = lag(t, p), F(t, p)
    old = legacy(g, h, t, i)
    new = asynchronous(g, h, t, p, i)
    cont = continuous(g, h, t, p, i)
    assert n == ceil(u) and (n <= h) == (t <= h * p)
    assert new - old == t - g * min(n, h)
    assert new <= cont <= new + g
    assert (new > 0) == (g * max(0, h - n) > i)
    # Minimal lag certificate, with no division in the certificate itself.
    assert (new > 0) == (n <= h and t <= n * p and i + g * n < g * h)
    if h <= 8:
        assert (new > 0) == any(t <= j * p and i + g * j < g * h for j in range(h + 1))
    if g:
        assert (new > 0) == (h > n + F(i, g))
        assert (old > 0) == (h > F(t + i, g))
        assert (new > 0 > old) == (g * n < g * h - i and g * h < t + i)
    if n >= h:
        assert new == -i <= 0
    rate = F(g, p)
    if t <= h * p:
        assert cont - old == t * (1 - rate)
        assert t - g * (u + 1) <= new - old <= t - g * u
        if t:
            assert (cont > old) == (g < p)
            assert (cont < old) == (g > p)
        for mu in (0, F(1, 10), 1 - rate):
            cost = i + (rate + mu) * t
            assert g * h - cost == cont - mu * t
            if t:
                assert (cost == i + t) == (mu == 1 - rate)
    for f, base in ((asynchronous, new), (continuous, cont)):
        assert f(g + 1, h, t, p, i) >= base
        assert f(g, h + 1, t, p, i) >= base
        assert f(g, h, t + 1, p, i) <= base
        assert f(g, h, t, p + 1, i) >= base
        assert f(g, h, t, p, i + 1) == base - 1
    return old, new


def project(window_gain, useful, count):
    """Match checked 128-bit intermediates and 64-bit public evidence."""
    assert 0 <= window_gain <= U128 and 0 <= useful <= U64 and 0 < count <= U64
    q, r = divmod(window_gain, count)
    assert r * useful <= U128
    if q * useful > U128:
        raise OverflowError
    gain = q * useful + (r * useful) // count
    if gain > U64:
        raise OverflowError
    return gain


def check_arithmetic():
    for args in product(range(6), range(7), range(10), range(1, 6), (0, 1, 4, 19)):
        check_price(*args)
    assert check_price(2500, 256, 800_000, 25_000_000, 120_000) == (-280_000, 517_500)
    assert check_price(2, 4, 1, 10, 6) == (1, 0) and lag(1, 10) == lag(2, 10)
    assert lag(U64, U64 - 1) == 2 and U64 + (U64 - 1) - 1 > U64
    # Integer projection differs from accepting a positive fraction of a ns.
    assert project(3, 1, 2) == 1 and F(3, 2) > 1
    edges = (0, 1, 2, 7, U64 - 1, U64)
    cases = overflows = 0
    for gain, h, t, p, count in product(edges + (U64 + 1, U128), edges, edges,
                                       edges[1:], edges[1:]):
        n = lag(t, p)
        useful = max(0, h - n)
        exact = gain * useful // count
        assert n == ceil(F(t, p)) <= U64
        try:
            assert project(gain, useful, count) == exact
        except OverflowError:
            assert exact > U64
            overflows += 1
        for i, margin in product(edges, repeat=2):
            net = max(0, exact - i)
            assert (net > margin) == (gain * useful >= (i + margin + 1) * count)
            cases += 1
    assert overflows and project(U64 + 1, U64 - 1, U64) == U64 - 1
    print(f"Checked {cases:,} window decisions and caught {overflows:,} out-of-range projections")


def price_grid():
    print("\nH=256         trials   wins   missed/wins    rate  forgone ms   false accepts")
    all_rows = []
    for name, times in RIGS.items():
        trials = wins = misses = saved = false_accepts = 0
        for us, ratio, p, g in product(times, PERCENT, CADENCE, GAINS):
            t = us * 1000
            old, new = check_price(g, HORIZON, t, p, t * ratio // 100)
            assert lag(t, p) == 1
            trials += 1
            wins += new > 0
            if old <= 0 < new:
                misses += 1
                saved += new
            false_accepts += old > 0 >= new
        assert 0 < misses < wins and false_accepts == 0
        all_rows.append((name, trials, wins, misses, saved, false_accepts))
    all_rows.append(("Total", *(sum(row[j] for row in all_rows) for j in range(1, 6))))
    for name, trials, wins, misses, saved, false_accepts in all_rows:
        print(f"{name:12} {trials:4} {wins:7} {misses:5}/{wins:<5} "
              f"{100 * misses / wins:7.3f}% {saved / 1e6:11.4f} {false_accepts:7}")

    print("\nExpiry stress (ns)                g      P         T       I  lag    legacy     async")
    for name, g, p, t, i in (
        ("fast prefill", 18_000, 10_000, 4_000_000, 200_000),
        ("short cadence", 7_000, 5_000, 1_500_000, 150_000),
        ("rounding boundary", 9_999, 10_000, 2_550_001, 5_000),
    ):
        old, new = check_price(g, HORIZON, t, p, i)
        assert lag(t, p) >= HORIZON and old > 0 >= new == -i
        if name == "fast prefill":
            assert (old, new) == (408_000, -200_000)
        print(f"{name:28} {g:6} {p:6} {t:9} {i:7} {lag(t, p):4} {old:9} {new:9}")


def saturating(a, b):
    return U64 if b > U64 - a else a + b


def telemetry():
    edges = (0, 1, 2, U64 // 2, U64 - 2, U64 - 1, U64)
    for a, b, c in product(edges, repeat=3):
        s = saturating(a, b)
        assert s == min(U64, a + b) and (s == a + b) == (a + b <= U64)
        assert s <= saturating(max(a, c), max(b, c))
        assert saturating(s, c) == saturating(a, saturating(b, c)) == min(U64, a + b + c)
    for lengths in product(range(5), repeat=3):
        assert len(set().union(*(range(n) for n in lengths))) == max(lengths)
    p, g = 5_000_000, 2500
    print("\nCovered intervals (us)   d     h    tr    wall     sum  lag W/S  excess cost ns (cont/token)")
    # Each interval is [start,end) in microseconds. Include full and partial overlap.
    for label, intervals in (
        ("same bucket", ((0, 800), (0, 600), (0, 400))),
        ("crossing", ((0, 3200), (1000, 3400), (2300, 4000))),
        ("serial", ((0, 800), (800, 1300), (1300, 2000))),
    ):
        ticks = set().union(*(range(a, b) for a, b in intervals))
        assert ticks == set(range(max(ticks) + 1))
        d, h, tr = (b - a for a, b in intervals)
        wall, total = len(ticks), d + h + tr
        assert max(d, h, tr) <= wall <= total
        w, s = 1000 * wall, 1000 * total
        diff = continuous(g, HORIZON, w, p, 0) - continuous(g, HORIZON, s, p, 0)
        penalty = asynchronous(g, HORIZON, w, p, 0) - asynchronous(g, HORIZON, s, p, 0)
        n, m = lag(w, p), lag(s, p)
        assert diff == F(g * (s - w), p) and (diff > 0) == (w < s)
        assert (n < m) == (n * p < s) and penalty == g * (m - n)
        for horizon in (0, 1, HORIZON):
            drop = asynchronous(g, horizon, w, p, 0) - asynchronous(g, horizon, s, p, 0)
            assert (drop > 0) == (n < horizon and n * p < s)
        print(f"{label:21} {d:4} {h:5} {tr:5} {wall:7} {total:7} "
              f"{n:4}/{m:<5} {str(diff):8} {penalty:5}")


@dataclass(frozen=True)
class Job:
    layer: int
    time: int
    gain: int
    interference: int = 0


def smith(job):
    return -F(job.gain, job.time), job.layer


def ratio_before(g1, t1, g2, t2):
    """Compare wide window gains without forming a 192-bit product."""
    q1, r1 = divmod(g1, t1)
    q2, r2 = divmod(g2, t2)
    assert max(r1 * t2, r2 * t1) <= U128
    return q1 > q2 if q1 != q2 else r1 * t2 > r2 * t1


def projected(job):
    net = legacy(job.gain, HORIZON, job.time, job.interference)
    return -max(0, net), -job.gain, job.layer


def completions(jobs):
    clock = 0
    for job in jobs:
        clock += job.time
        yield job, clock


def loss(jobs):
    """Scaled by P to keep continuous loss exact and integral."""
    return sum(j.gain * c for j, c in completions(jobs))


def own(jobs):
    return sum(j.gain * j.time for j in jobs)


def floor_loss(jobs):
    return own(jobs) + sum(min(a.time * b.gain, b.time * a.gain)
                           for i, a in enumerate(jobs) for b in jobs[i + 1:])


def token_loss(jobs, p):
    return sum(j.gain * lag(c, p) for j, c in completions(jobs))


def dispatch(jobs, k):
    lanes = [[] for _ in range(k)]
    clocks = [0] * k
    for j in jobs:
        i = min(range(k), key=clocks.__getitem__)
        lanes[i].append(j)
        clocks[i] += j.time
    return lanes


def check_lane(jobs, p):
    l = loss(jobs)
    assert l == own(jobs) + sum(a.time * b.gain for i, a in enumerate(jobs)
                                for b in jobs[i + 1:])
    assert floor_loss(jobs) == loss(sorted(jobs, key=smith)) <= l
    assert sum(j.time for j in jobs) <= HORIZON * p
    gross = sum(j.gain * HORIZON - j.interference for j in jobs)
    assert gross - F(l, p) == sum(continuous(j.gain, HORIZON, c, p, j.interference)
                                  for j, c in completions(jobs))
    assert gross - token_loss(jobs, p) == sum(asynchronous(j.gain, HORIZON, c, p, j.interference)
                                              for j, c in completions(jobs))
    for i, (a, b) in enumerate(zip(jobs, jobs[1:])):
        swapped = [*jobs[:i], b, a, *jobs[i + 2:]]
        delta = loss(swapped) - l
        assert delta == a.gain * b.time - b.gain * a.time
        assert (smith(a)[0] > smith(b)[0]) == (delta < 0)
        if delta < 0:
            assert gross - F(loss(swapped), p) > gross - F(l, p)


def check_schedule(jobs, k, p):
    lanes = dispatch(jobs, k)
    l = sum(map(loss, lanes))
    discrete = sum(token_loss(lane, p) for lane in lanes)
    assert sorted((j for lane in lanes for j in lane), key=smith) == sorted(jobs, key=smith)
    assert floor_loss(jobs) <= k * l <= loss(jobs) + (k - 1) * own(jobs)
    if k > 1 and loss(jobs) > own(jobs):
        assert l < loss(jobs)
    for lane in lanes:
        check_lane(lane, p)
    return l, discrete


def exhaustive(jobs):
    """Every permutation, split at all triples of cuts, including empty lanes."""
    m = len(jobs)
    cuts = tuple(combinations_with_replacement(range(m + 1), STREAMS - 1))
    serial_opt = loss(sorted(jobs, key=smith))
    parallel_opt = serial_opt
    smith_partition_opt = serial_opt
    greedy = sum(map(loss, dispatch(sorted(jobs, key=smith), STREAMS)))
    # Memoize lane costs by ordered indices. A bitmask identifies its unordered set.
    costs = {}
    floors = {}
    for size in range(m + 1):
        for ids in permutations(range(m), size):
            lane = [jobs[i] for i in ids]
            mask = sum(1 << i for i in ids)
            if mask not in floors:
                floors[mask] = loss(sorted(lane, key=smith))
                assert floors[mask] == floor_loss(lane)
            costs[ids] = loss(lane), floors[mask]
            assert costs[ids][0] >= costs[ids][1]
    for order in permutations(range(m)):
        assert costs[order][0] >= serial_opt
        for a, b, c in cuts:
            x, y = costs[order[:a]], costs[order[a:b]]
            z, w = costs[order[b:c]], costs[order[c:]]
            score, bound = (x[i] + y[i] + z[i] + w[i] for i in (0, 1))
            assert serial_opt <= STREAMS * bound <= STREAMS * score
            parallel_opt = min(parallel_opt, score)
            smith_partition_opt = min(smith_partition_opt, bound)
    assert parallel_opt == smith_partition_opt <= greedy
    return factorial(m), factorial(m) * len(cuts), serial_opt, parallel_opt, greedy


def make_wave(times, offset):
    # Three disjoint 16-slot waves cover layer IDs 0..47 exactly once per rig.
    jobs = []
    for layer in range(offset, 48, 3):
        us = times[(5 * layer + layer // 7) % len(times)]
        ratio = PERCENT[(layer * 5 + layer // 3) % len(PERCENT)]
        g = 5_000 + (13 * layer + layer // 4) % 31 * 500
        jobs.append(Job(layer, us * 1000, g, us * 10 * ratio))
    assert len(jobs) == SLOTS
    assert all(asynchronous(j.gain, HORIZON, j.time, CADENCE[0], j.interference) > 0
               for j in jobs)
    return jobs


def waves():
    gains = (0, 1, U64, U128 - 1, U128)
    times = (1, 3, U64 - 1, U64)
    for g1, t1, g2, t2 in product(gains, times, gains, times):
        assert ratio_before(g1, t1, g2, t2) == (g1 * t2 > g2 * t1)
    # Both layer and descending gain order have exact regret 17 in scaled units.
    a, b = Job(0, 10, 3), Job(47, 1, 2)
    assert a.layer < b.layer and a.gain > b.gain and smith(b) < smith(a)
    assert loss([a, b]) - loss([b, a]) == 17
    assert token_loss([Job(0, 10, 30), Job(47, 1, 20)], 10) == 70
    assert token_loss([Job(47, 1, 20), Job(0, 10, 30)], 10) == 80
    # At P=10 both first jobs fit one token, but the second completion costs two.
    a, b = Job(0, 4, 3), Job(1, 9, 5)
    assert smith(a) < smith(b) and loss([a, b]) < loss([b, a])
    assert token_loss([a, b], 10) == 13 > token_loss([b, a], 10) == 11

    p = CADENCE[0]
    sample = make_wave(RIGS["2CUDA/2CPU"], 0)
    print("\nExhaustive search, continuous loss in ns")
    print("m   orders    4-lane schedules     1-opt     4-opt    4-list   list gap")
    for m in range(1, 8):
        n, count, one, four, greedy = exhaustive(sample[:m])
        assert check_schedule(sorted(sample[:m], key=smith), 4, p)[0] == greedy
        if m == 7:
            assert count == 604_800 and greedy - four == 395 * p
        print(f"{m} {n:8} {count:17} {one / p:12.1f} {four / p:9.1f} "
              f"{greedy / p:9.1f} {(greedy - four) / p:9.1f}")

    print("\nThree 16-slot waves per rig, sum of losses in us, P=5 ms")
    print("rig           K    layer    gain     net   Smith   layer gap   net gap    token layer/net/Smith")
    orders = (lambda j: j.layer, lambda j: (-j.gain, j.layer), projected, smith)
    for name, times in RIGS.items():
        for k in (1, STREAMS):
            costs, tokens = [], []
            for key in orders:
                scores = [check_schedule(sorted(make_wave(times, off), key=key), k, p)
                          for off in range(3)]
                costs.append(sum(pair[0] for pair in scores))
                tokens.append(sum(pair[1] for pair in scores))
            layer, raw, net, wspt = costs
            assert wspt < min(layer, raw, net)
            print(f"{name:13} {k}", *(f"{v / p / 1000:7.3f}" for v in costs),
                  f"{(layer - wspt) / p / 1000:10.3f} {(net - wspt) / p / 1000:9.3f}",
                  "  " + "/".join(f"{tokens[j] / 1000:.1f}" for j in (0, 2, 3)))


if __name__ == "__main__":
    check_arithmetic()
    price_grid()
    waves()
    telemetry()
