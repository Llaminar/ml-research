#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under Apache 2.0 license as described in the file LICENSE.
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/Llaminar/ml-research
"""Batch 28, Track 92. Exact small tensors and regular-polygon calibration."""

from fractions import Fraction
from itertools import combinations, product
from math import comb, cos, dist, factorial, isclose, pi, prod, sin
from random import Random

SEED = 920028


def rank(matrix):
    """Row echelon reduction over Q. Never use a floating-point pivot test."""
    rows = [list(map(Fraction, row)) for row in matrix]
    r = 0
    for col in range(len(rows[0])):
        pivot = next((i for i in range(r, len(rows)) if rows[i][col]), None)
        if pivot is None:
            continue
        rows[r], rows[pivot] = rows[pivot], rows[r]
        for i in range(r + 1, len(rows)):
            if rows[i][col]:
                scale = rows[i][col] / rows[r][col]
                for j in range(col, len(rows[i])):
                    rows[i][j] -= scale * rows[r][j]
        r += 1
    return r


def check_four_cycle():
    for length, a, n, c in ((1, 3, 2, 1), (2, 2, 2, 2), (2, 3, 4, 2)):
        q, k = product(range(length), range(a)), product(range(n), range(a))
        v, z = product(range(n), range(c)), product(range(length), range(c))
        rows, cols = list(product(q, v)), list(product(k, z))
        order = length * a * n * c
        assert len(rows) == len(cols) == order
        matrix = [[0] * order for _ in rows]
        for i, j, t, b in product(range(length), range(n), range(a), range(c)):
            matrix[rows.index(((i, t), (j, b)))][cols.index(((j, t), (i, b)))] += 1
        for row, ((i, t), (j, b)) in zip(matrix, rows):
            assert row == [int(t == u and j == h and b == w and i == l)
                           for (h, u), (l, w) in cols]
            assert sum(row) == 1
        assert all(sum(col) == 1 for col in zip(*matrix))
        assert rank(matrix) == order
        print(f"PASS  QV | KZ permutation, L,a,N,c = {length},{a},{n},{c}, rank {order}")


def flops(length, a, n, c):
    f1 = length * n * (2 * a - 1) + length * c * (2 * n - 1)
    f2 = a * c * (2 * n - 1) + length * c * (2 * a - 1)
    return f1, f2


def check_flops():
    for n in (*range(1, 513), 8192, 131072, 262144):
        length, d = 12 * n, 256
        f1, f2 = flops(length, d, n, d)
        assert (f2 < f1) == (d * d * (n + length) < length * n * (2 * d)) == (n >= 139)
        if n in (138, 139, 131072):
            print(f"PASS  prefill N={n}, F1={f1:,}, F2={f2:,}")
        f1, f2 = flops(12, d, n, d)
        assert f1 < f2
        assert 24 * n < d * (n + 12)
        if n in (138, 139, 131072):
            print(f"PASS  decode  N={n}, F1={f1:,}, F2={f2:,}")
    for d in range(1, 257):
        n = 12 * d + 1
        assert (d * (n + 12) < 24 * n) == (d < 24)


def check_features(rng):
    cases = 0
    for a, p in product(range(1, 6), range(6)):
        q, k = ([rng.randint(-3, 3) for _ in range(a)] for _ in range(2))
        gamma = [g for g in product(range(p + 1), repeat=a) if sum(g) == p]
        assert len(gamma) == comb(a + p - 1, p)
        lifted = sum(factorial(p) // prod(map(factorial, g)) *
                     prod((x * y) ** t for x, y, t in zip(q, k, g)) for g in gamma)
        assert lifted == sum(x * y for x, y in zip(q, k)) ** p
        cases += 1
    r2 = comb(257, 2)
    total = 1 + 256 + r2
    scalars = total * 257
    mib = Fraction(4 * scalars, 2**20)
    assert r2 == 32896 and total == comb(258, 2) == 33153
    assert scalars == 8520321 and round(mib, 1) == Fraction(65, 2)
    print(f"PASS  {cases} feature counts and lifts, r2={r2:,}, R2={total:,}, "
          f"{scalars:,} FP32 scalars, {float(mib):.6f} MiB")


def check_retrieval():
    requests, sites = (0, 2, 0, 0), (1, 2, 1, 3)
    n, c = 3, 2
    matrix = [[int(key == j and t == b) for j, b in product(range(n), range(c))]
              for key, t in product(requests, range(c))]
    assert rank(matrix) == c * len(set(requests)) == 4
    groups = [{s for j, s in zip(requests, sites) if j == key} for key in range(n)]
    legs = [(j, s) for j, group in enumerate(groups) for s in sorted(group)]
    alphabet = range(2**c)  # One bit per lane.
    ones = 0
    for values in product(alphabet, repeat=n):
        for word in product(alphabet, repeat=len(legs)):
            table = dict(zip(legs, word))
            entry = all(table[j, s] == values[j] for j, s in zip(requests, sites))
            diagonal = prod(all(table[j, s] == values[j] for s in group)
                            for j, group in enumerate(groups) if group)
            assert entry == diagonal
            ones += entry
    assert ones == len(alphabet)**n
    print("PASS  retrieval rank 4, 4,096 table entries, 64 ones, one unused record")


def cw_support(k, d):
    """Vacuum 0, star 1, colors 2 through d - 1."""
    tensors = []
    for i in range(k):
        tensors.append(tuple(int(t == i) for t in range(k)))
    for i, j in combinations(range(k), 2):
        for color in range(2, d):
            tensors.append(tuple(color if t in (i, j) else 0 for t in range(k)))
    assert len(set(tensors)) == len(tensors) == k + comb(k, 2) * (d - 2)
    return tensors


def cut_rank(support, mask):
    """Compress away only identically zero rows and columns before elimination."""
    entries = []
    rows, cols = {}, {}
    for t in support:
        x = tuple(v for i, v in enumerate(t) if mask & (1 << i))
        y = tuple(v for i, v in enumerate(t) if not mask & (1 << i))
        entries.append((rows.setdefault(x, len(rows)), cols.setdefault(y, len(cols))))
    matrix = [[0] * len(cols) for _ in rows]
    for i, j in entries:
        matrix[i][j] += 1
    return rank(matrix)


def check_all_cuts():
    dims = (3, 4, 5, 7)
    count = 0
    for k in range(3, 7):
        masks = range(1, 1 << (k - 1))  # Keep the last site on the right.
        assert len(masks) == 2**(k - 1) - 1
        for d in dims:
            cw = cw_support(k, d)
            diagonal = [(j,) * k for j in range(d)]
            for mask in masks:
                assert cut_rank(cw, mask) == cut_rank(diagonal, mask) == d
                count += 1
        print(f"PASS  k={k}, all {len(masks)} cuts, rank d for U and D at d={dims}")
    assert count == 224


def tree_cost(points):
    """Prim's algorithm on the complete Euclidean graph of the terminals."""
    remaining = set(range(1, len(points)))
    nearest = [dist(points[0], p) for p in points]
    cost = 0.0
    while remaining:
        i = min(remaining, key=nearest.__getitem__)
        cost += nearest[i]
        remaining.remove(i)
        for j in remaining:
            nearest[j] = min(nearest[j], dist(points[i], points[j]))
    return cost


def check_geometry():
    for g in (3, 4, 5, 6, 7, 8, 12, 24, 48, 96):
        rim = [(cos(2 * pi * i / g), sin(2 * pi * i / g)) for i in range(g)]
        points = [(0.0, 0.0)] + rim
        s = sin(pi / g)
        width = sum(dist(rim[i - 1], rim[i]) for i in range(g)) / 2
        diameter = max(dist(x, y) for x, y in combinations(points, 2))
        ratio = width / diameter
        expected = g * sin(pi / (2 * g)) if g % 2 else g * s / 2
        assert isclose(width, g * s) and isclose(ratio, expected)
        assert 1 <= ratio <= pi / 2
        prices = [1 - s] + [s] * g
        for i, j in combinations(range(g + 1), 2):
            assert prices[i] + prices[j] <= dist(points[i], points[j]) + 1e-12
        dual = sum(prices)
        assert isclose(dual, 1 + (g - 1) * s) and dual > width
        tree = tree_cost(points)
        if g >= 6:
            assert isclose(tree, 1 + 2 * (g - 1) * s)
        if g == 12:
            assert tuple(round(v, 6) for v in (width, ratio, dual, tree)) == (
                3.105829, 1.552914, 3.847009, 6.694019)
            print(f"PASS  G=12, width {width:.9f}, ratio {ratio:.9f}, "
                  f"dual {dual:.9f}, tree {tree:.9f}")
    sizes = [12 * 2**i for i in range(16)]
    ratios = [g * sin(pi / g) / 2 for g in sizes]
    assert all(x < y < pi / 2 for x, y in zip(ratios, ratios[1:]))
    assert pi / 2 - ratios[-1] < 2e-11
    print(f"PASS  G={sizes[-1]:,}, ratio {ratios[-1]:.12f}, pi/2 {pi/2:.12f}")


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions.")
    check_four_cycle()
    check_flops()
    check_features(Random(SEED))
    check_retrieval()
    check_all_cuts()
    check_geometry()
    print("PASS  all Track 92 Module A checks")


if __name__ == "__main__":
    main()
