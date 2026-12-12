#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under Apache 2.0 license as described in the file LICENSE.
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/Llaminar/ml-research
"""Batch 29, Track 98. Integer replay of barriers, label fan-out and ownership moves."""

import json
from bisect import bisect_right
from collections import Counter
from fractions import Fraction
from itertools import accumulate, combinations, product
from math import fsum
from pathlib import Path
from random import Random
from typing import NamedTuple

SEED = 290098
EXPERTS, TOP_K, HOT = 512, 10, 128
TRAIN, TEST = 8192, 4096
DOCS = Path(__file__).resolve().parent / "docs"


def loads(counts, owner, participants):
    result = [0] * participants
    for e, count in enumerate(counts):
        result[owner[e]] += count
    return result


def marginals(rows, size):
    counts = [0] * size
    for row in rows:
        for e in row:
            counts[e] += 1
    return counts


def improves(before, after, gain):
    hi, lo = max(before), min(before)
    new_hi, new_lo = max(after), min(after)
    if not lo:
        return new_lo > 0 or new_hi < hi
    if not new_lo or not hi:
        return False
    if not gain:
        return new_hi * lo < hi * new_lo
    return new_hi * lo * 1000 <= hi * new_lo * max(0, 1000 - gain)


def best_dynamic_ownership_swap(counts, owner, participants, threshold=0, gain=0):
    """Shared selector with sufficient evidence, valid inputs and free transfer slots."""
    v = loads(counts, owner, participants)
    hi, lo = max(v), min(v)
    p, q = v.index(hi), v.index(lo)
    if not hi or p == q or hi * 1000 < lo * threshold:
        return None
    best = None
    for a, x in enumerate(counts):
        if owner[a] != p:
            continue
        for b, y in enumerate(counts):
            if owner[b] != q or x <= y:
                continue
            u = v.copy()
            u[p], u[q] = hi - x + y, lo - y + x
            if improves(v, u, gain):
                key = (max(u), -min(u), u[p] < u[q], a, b)
                if best is None or key < best:
                    best = key
    return None if best is None else best[-2:]


class Score(NamedTuple):
    barrier: int
    fanout: int
    energy: int

    def cost(self, price):
        return self.barrier + price * self.fanout


def replay(rows, owner, participants, width=1):
    """A token is a tuple of expert IDs. Grouping changes only the compute barrier."""
    assert len(rows) % width == 0
    barrier = fanout = energy = 0
    work = [0] * participants
    for index, row in enumerate(rows, 1):
        mask = 0
        for e in row:
            p = owner[e]
            work[p] += 1
            mask |= 1 << p
        fanout += mask.bit_count()
        if index % width == 0:
            peak = max(work)
            squares = sum(x * x for x in work)
            assert peak * peak <= squares <= peak * sum(work)
            barrier += peak
            energy += squares
            work = [0] * participants
    return Score(barrier, fanout, energy)


def check_cliques():
    for p in range(2, 9):
        for k in range(1, p + 1):
            rows = [tuple(range(t * k, (t + 1) * k)) for t in range(p)]
            cluster = [e // k for e in range(p * k)]
            anti = [(e // k + e % k) % p for e in range(p * k)]
            counts = marginals(rows, p * k)
            for owner in (cluster, anti):
                assert [owner.count(i) for i in range(p)] == [k] * p
                assert loads(counts, owner, p) == [k] * p
                assert best_dynamic_ownership_swap(counts, owner, p) is None
            a, b = replay(rows, anti, p), replay(rows, cluster, p)
            assert (a.barrier, a.fanout, b.barrier, b.fanout) == (p, p * k, p * k, p)
            for d in (0, Fraction(1, 2), 1, 2):
                assert b.cost(d) - a.cost(d) == p * (k - 1) * (1 - d)
            if p == k and p in (2, 4):
                print(f"{p}×{'CPU' if p == 2 else 'MI50'}: imbalance=1.000 swaps=0 "
                      f"barrier={b.barrier}→{a.barrier} ({k}×) fanout={b.fanout}→{a.fanout}")


def check_cycles():
    # Positive controls for the strict, positive-floor and empty-minimum branches.
    assert best_dynamic_ownership_swap([5, 4, 3, 2], [0, 0, 1, 1], 2, 1300, 50) == (0, 2)
    assert improves([0, 5], [2, 3], 0) and not improves([5, 5], [5, 5], 0)
    for p in (3, 4):
        counts = [4, 4, 3, 3, 1, 4, 3, 3][:2 * p]
        owner = [i // 2 for i in range(len(counts))]
        old = loads(counts, owner, p)
        heavy, light = old.index(max(old)), old.index(min(old))
        assert (heavy, light) == (0, 2)
        tested = eligible = 0
        for a, b in product(range(len(owner)), repeat=2):
            if owner[a] != heavy or owner[b] != light:
                continue
            tested += 1
            eligible += counts[a] > counts[b]
            swap = owner.copy()
            swap[a], swap[b] = swap[b], swap[a]
            u = loads(counts, swap, p)
            assert (max(u), min(u)) == (max(old), min(old))
            assert not improves(old, u, 0)
        assert (tested, eligible) == (4, 2)
        assert best_dynamic_ownership_swap(counts, owner, p) is None
        cycle = owner.copy()
        cycle[0], cycle[2], cycle[4] = 1, 2, 0
        assert Counter(owner) == Counter(cycle)
        new = loads(counts, cycle, p)
        assert new == [5, 7, 7, 6][:p]
        assert max(new) < max(old) and max(new) - min(new) < max(old) - min(old)
        assert improves(old, new, 0) and improves(old, new, 50)
        # A different neighborhood can exchange owners 0 and 1 directly.
        other = owner.copy()
        other[0], other[2] = 1, 0
        assert improves(old, loads(counts, other, p), 0)
        print(f"P={p}: {tested} endpoint pairs, {eligible} heavy>light, 0 improving; "
              f"cycle {old}→{new}, spread 3→2, ratio 8/5→7/5")


def corouting(rows, size):
    """Outer products on sparse histograms, retaining the diagonal."""
    matrix = [Counter() for _ in range(size)]
    for row in rows:
        entries = Counter(row).items()
        for a, x in entries:
            for b, y in entries:
                matrix[a][b] += x * y
    return matrix


def pair_energy(matrix, owner):
    diagonal = sum(row[a] for a, row in enumerate(matrix))
    internal = sum(weight for a, row in enumerate(matrix) for b, weight in row.items()
                   if a != b and owner[a] == owner[b])
    return diagonal + internal


def swap_delta(matrix, owner, a, b):
    p, q = owner[a], owner[b]
    assert p != q

    def incident(x, dest, exclude):
        return sum(w for e, w in matrix[x].items() if e != exclude and owner[e] == dest)

    return 2 * (incident(a, q, b) + incident(b, p, a)
                - incident(a, p, a) - incident(b, q, b))


def check_moments():
    rng = Random(SEED)
    signs = set()
    for _ in range(500):
        p = rng.randint(2, 6)
        size = p * rng.randint(2, 7)
        owner = [e % p for e in range(size)]
        rng.shuffle(owner)
        # Repeats and empty transactions exercise nonbinary counts and idle barriers.
        rows = [tuple(rng.choices(range(size), k=rng.randrange(19)))
                for _ in range(rng.randint(1, 32))]
        matrix = corouting(rows, size)
        assert all(matrix[b][a] == w for a, row in enumerate(matrix) for b, w in row.items())
        a = rng.randrange(size)
        b = rng.choice([e for e in range(size) if owner[e] != owner[a]])
        before = replay(rows, owner, p).energy
        assert before == pair_energy(matrix, owner)
        delta = swap_delta(matrix, owner, a, b)
        owner[a], owner[b] = owner[b], owner[a]
        after = replay(rows, owner, p).energy
        assert after == pair_energy(matrix, owner) and after - before == delta
        signs.add((delta > 0) - (delta < 0))
    assert signs == {-1, 0, 1}
    print("500 random cross-owner exchanges: 1,000 identities, 500 signed deltas, 0 discrepancies")


def check_limits():
    # The same grouped counts can hide two different per-token dispatch costs.
    owner = [0, 0, 1, 1]
    x, y = [(0, 1), (2, 3)], [(0, 2), (1, 3)]
    assert marginals(x, 4) == marginals(y, 4)
    assert replay(x, owner, 2, 2) == Score(2, 2, 8)
    assert replay(y, owner, 2, 2) == Score(2, 4, 8)

    # With six slots per owner, an energy improvement can increase a top-10 peak.
    def filled(active):
        return active + [p for p in range(4) for _ in range(6 - active.count(p))]

    row = [tuple(range(10))]
    before = replay(row, filled([0] * 5 + [1] * 5), 4)
    after = replay(row, filled([0] * 6 + [1, 1, 2, 3]), 4)
    assert after.energy < before.energy and after.barrier > before.barrier

    # The endpoint tie does not rule out a cheaper intermediate placement.
    rows = [tuple(range(4 * t, 4 * t + 4)) for t in range(4)]
    split = [(t + j // 2) % 4 for t in range(4) for j in range(4)]
    assert all(split.count(p) == 4 for p in range(4))
    assert replay(rows, split, 4).cost(1) == 16 < 4 * (4 + 1)


def zipf_inclusion():
    """Cap inclusion at one and redistribute the remaining mass proportionally."""
    weights = [r ** -0.90 for r in range(1, EXPERTS + 1)]
    for n, w in enumerate(weights):
        scale = (TOP_K - n) / fsum(weights[n:])
        if w * scale <= 1:
            mass = [1.0] * n + [scale * x for x in weights[n:]]
            assert abs(fsum(mass) - TOP_K) < 1e-12
            return mass
    raise AssertionError("infeasible top-k")


def synthetic_routes():
    """Systematic PPS sampling. Domains share an ordering, nearby tokens share an offset bin."""
    profile = json.loads((DOCS / "qfn_live_numerical_profile_q4kxl.json").read_text())
    held = json.loads((DOCS / "qfn_batch20_outofsample_validation.json").read_text())
    arch = profile["architecture"]
    assert (arch["moe_routed_experts"], arch["moe_top_k"]) == (EXPERTS, TOP_K)
    skew = profile["package_b_moe_router_experts_lmhead"]["router_decode"]["expert_skew"]
    hit = held["track63b_cross_prompt_residency_and_rescues"]["by_C"][str(HOT)]["phase_ho_pf_to_dec"]
    mass = zipf_inclusion()
    prior = fsum(mass[:HOT]) / TOP_K
    assert abs(prior - hit) < 0.01
    print(f"Capture: decode Gini={skew['gini']['mean']}, held-out H(128)={hit:.6f}; "
          f"capped Zipf s=.90 prior={prior:.6f}")

    rng = Random(SEED + 1)

    def domain():
        order = list(range(EXPERTS))
        rng.shuffle(order)
        cdf = list(accumulate(mass[e] for e in order))
        cdf[-1] = float(TOP_K)
        return order, cdf

    domains = [domain() for _ in range(4)]
    rows = []
    for _ in range((TRAIN + TEST) // 32):
        base = rng.choice(domains)
        bin_id = rng.randrange(32)
        for _ in range(32):
            if rng.random() < 0.8:
                order, cdf = base
                offset = (bin_id + rng.random()) / 32
            else:
                order, cdf = domain()
                offset = rng.random()
            row = tuple(order[bisect_right(cdf, offset + j)] for j in range(TOP_K))
            assert len(set(row)) == TOP_K
            rows.append(row)
    assert len(rows) == TRAIN + TEST
    realized = sum(marginals(rows[TRAIN:], EXPERTS)[:HOT]) / (TEST * TOP_K)
    assert abs(realized - prior) < 0.03
    print(f"Synthetic: {TRAIN} train, {TEST} held out, H(128)={realized:.6f}")
    return rows


def lpt(counts, p):
    """Longest processing time first, respecting identical expert-slot quotas."""
    owner = [-1] * len(counts)
    used, work = [0] * p, [0] * p
    for e in sorted(range(len(counts)), key=counts.__getitem__, reverse=True):
        q = min((i for i in range(p) if used[i] < len(counts) // p), key=work.__getitem__)
        owner[e] = q
        work[q] += counts[e]
        used[q] += 1
    return owner


def local_search(rows, start, p, cluster):
    """Same proposed pairs for each objective. Accept only strict training improvements."""
    owner = start.copy()
    size = len(owner)
    rng = Random(SEED + size + p)
    initial = replay(rows, owner, p)
    if cluster:
        # One bit per token, independent of grouping. A destination disappears only
        # if its last incident expert leaves and the incoming expert is absent.
        masks = [0] * size
        for t, row in enumerate(rows):
            for e in row:
                masks[e] |= 1 << t

        def coverage():
            seen, several = [0] * p, [0] * p
            for e, i in enumerate(owner):
                several[i] |= seen[i] & masks[e]
                seen[i] |= masks[e]
            return seen, [x ^ y for x, y in zip(seen, several)]

        present, single = coverage()
        objective = initial.fanout
    else:
        matrix = corouting(rows, size)
        # Cache off-diagonal incident weights by current owner.
        weight = [[0] * p for _ in owner]
        for e, row in enumerate(matrix):
            for j, w in row.items():
                if e != j:
                    weight[e][owner[j]] += w
        objective = initial.energy

    for _ in range(50_000):
        a, b = rng.randrange(size), rng.randrange(size)
        i, j = owner[a], owner[b]
        if i == j:
            continue
        if cluster:
            ma, mb = masks[a], masks[b]
            added = (ma & ~present[j]).bit_count() + (mb & ~present[i]).bit_count()
            lost = (ma & single[i] & ~mb).bit_count() + (mb & single[j] & ~ma).bit_count()
            delta = added - lost
        else:
            delta = 2 * (weight[a][j] + weight[b][i] - weight[a][i] - weight[b][j]
                         - 2 * matrix[a][b])
        if delta >= 0:
            continue
        owner[a], owner[b] = j, i
        objective += delta
        if cluster:
            present, single = coverage()
        else:
            for e, src, dst in ((a, i, j), (b, j, i)):
                for neighbor, w in matrix[e].items():
                    if e != neighbor:
                        weight[neighbor][src] -= w
                        weight[neighbor][dst] += w

    final = replay(rows, owner, p)
    assert Counter(owner) == Counter(start)
    assert objective == (final.fanout if cluster else final.energy)
    assert objective < (initial.fanout if cluster else initial.energy)
    return owner


def crossover(scores, width):
    """Evaluate exact affine costs and identify every change of winner for d/c >= 0."""
    a, b = scores["anti"], scores["cluster"]
    assert a.barrier < b.barrier and a.fanout > b.fanout
    flip = Fraction(b.barrier - a.barrier, a.fanout - b.fanout)
    assert a.cost(flip) == b.cost(flip)
    assert a.cost(flip / 2) < b.cost(flip / 2) and a.cost(2 * flip) > b.cost(2 * flip)
    print(f"  M={width} anti/cluster tie at {flip} ({float(flip):.5f})")
    crossings = {Fraction(0)}
    for x, y in combinations(scores.values(), 2):
        if x.fanout != y.fanout:
            r = Fraction(y.barrier - x.barrier, x.fanout - y.fanout)
            if r > 0:
                crossings.add(r)
    for r in sorted(crossings):
        costs = {name: score.cost(r) for name, score in scores.items()}
        winners = [name for name, cost in costs.items() if cost == min(costs.values())]
        if not r or len(winners) > 1:
            print(f"    best at r={r}: {' = '.join(winners)}")
    print("    d/c     ID      LPT     anti  cluster   (cost/token)")
    for r in sorted({0, Fraction(1, 2), 1, 2, 4, 8, 16, flip}):
        costs = [s.cost(r) for s in scores.values()]
        print(f"  {float(r):6.3f} " + " ".join(f"{float(c / TEST):7.4f}" for c in costs))


def benchmark(rows, hot, p):
    tier = [tuple(e - hot for e in row if e >= hot) for row in rows]
    size = EXPERTS - hot
    train, test = tier[:TRAIN], tier[TRAIN:]
    counts = marginals(train, size)
    start = lpt(counts, p)
    placements = {
        "ID": [e // (size // p) for e in range(size)],
        "LPT": start,
        "anti": local_search(train, start, p, False),
        "cluster": local_search(train, start, p, True),
    }
    print(f"\n{p}×{'MI50' if p == 4 else 'CPU'}, {size} placed experts, "
          f"{size // p} slots each, held-out totals")
    print("  layout   barrier1   barrier8   fanout   energy1")
    results = {1: {}, 8: {}}
    for name, owner in placements.items():
        assert all(owner.count(i) == size // p for i in range(p))
        one = results[1][name] = replay(test, owner, p)
        eight = results[8][name] = replay(test, owner, p, 8)
        assert one.fanout == eight.fanout and eight.barrier <= one.barrier
        print(f"  {name:8} {one.barrier:8} {eight.barrier:10} {one.fanout:8} {one.energy:9}")
    for width, scores in results.items():
        assert scores["anti"].barrier < min(scores["ID"].barrier, scores["LPT"].barrier)
        assert scores["cluster"].fanout < min(scores["ID"].fanout, scores["LPT"].fanout)
        crossover(scores, width)


def main():
    check_cliques()
    check_cycles()
    check_moments()
    check_limits()
    rows = synthetic_routes()
    for hot in (HOT, 0):
        for p in (4, 2):
            benchmark(rows, hot, p)


if __name__ == "__main__":
    main()
