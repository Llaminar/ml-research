#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Batch 28, Track 94. Softmax KV derivatives, rank certificates and local decoding."""

from fractions import Fraction as Q
from itertools import combinations, product
from math import exp, fsum, sqrt
from random import Random

SEED = 940028
CASES = ((2, 2, 1, 6), (3, 2, 2, 12), (8, 3, 4, 56), (11, 5, 3, 88),
         (12, 4, 4, 96), (13, 7, 6, 169), (20, 2, 3, 100))


def dot(u, v):
    return sum(x * y for x, y in zip(u, v, strict=True))


def row(u, keys, values):
    """All kernels take the effective query u = q / sqrt(a)."""
    scores = [dot(u, k) for k in keys]
    top = max(scores)
    weights = [exp(s - top) for s in scores]
    p = [w / fsum(weights) for w in weights]
    return p, [dot(p, lane) for lane in zip(*values)]


def evaluate(queries, keys, values, n):
    """Row-major outputs and Jacobian. Columns are remote keys, then values."""
    outputs, matrix = [], []
    for u in queries:
        p, out = row(u, keys, values)
        outputs.extend(out)
        for i, oi in enumerate(out):
            dk = [p[j] * (values[j][i] - oi) * ur for j in range(n) for ur in u]
            dv = [p[j] * (r == i) for j in range(n) for r in range(len(out))]
            matrix.append(dk + dv)
    return outputs, matrix


def finite_differences(rng):
    n, a, c = 5, 4, 3

    def vectors(count, width):
        return [[rng.uniform(-2, 2) for _ in range(width)] for _ in range(count)]

    queries = [[z / sqrt(a) for z in q] for q in vectors(7, a)]
    keys, values = vectors(n + 2, a), vectors(n + 2, c)
    _, jac = evaluate(queries, keys, values, n)
    step = 1e-5
    errors = []
    for data, width, start in ((keys, a, 0), (values, c, n * a)):
        worst = 0.0
        for j, r in product(range(n), range(width)):
            original = data[j][r]
            data[j][r] = original + step
            plus = [y for u in queries for y in row(u, keys, values)[1]]
            data[j][r] = original - step
            minus = [y for u in queries for y in row(u, keys, values)[1]]
            data[j][r] = original
            col = start + j * width + r
            for p, m, ref in zip(plus, minus, jac, strict=True):
                worst = max(worst, abs((p - m) / (2 * step) - ref[col]))
        assert worst < 1e-7
        errors.append(worst)
    print("Max central-difference error  K %.3g  V %.3g" % tuple(errors))


def construct(n, a, c, scale):
    """Rational circle chart, one zero anchor per group and a tilted probe frame."""
    t = (n + c - 1) // c

    def circle(x):
        x = Q(x)
        return [(1 - x*x) / (1 + x*x), 2*x / (1 + x*x)] + [0] * (a - 2)

    centers = [circle(h + 1) for h in range(t)]
    keys = [circle(j // c + 1 + Q(j + 1, scale**2)) for j in range(n)]
    assert len(set(map(tuple, keys + centers))) == n + t
    values = [[int(j % c == i) for i in range(c)] for j in range(n)]
    queries = [[scale**6 * x for x in k] for k in keys]
    for h, z in enumerate(centers):
        for r in range(a):
            u = z.copy()
            if r != 1:
                u[r] += Q(1, 10 * t**4)
            assert dot(u, z) > 0
            assert all(dot(u, z) > dot(u, k) for l, k in enumerate(centers) if l != h)
            queries.append([scale * x for x in u])
    return queries, keys + centers, values + [[0] * c for _ in centers]


# For rational logits, clear all softmax denominators. Each minor is a Laurent
# polynomial in exp(1/L), L the common logit denominator. A nonzero modular
# evaluation proves the polynomial nonzero. exp(1/L) is transcendental since
# its L-th power is e. This test needs no real-valued pivot threshold.
PRIME = 1_000_000_007
ORDER = (PRIME - 1) // 2


def residue(x, modulus):
    return x.numerator * pow(x.denominator, -1, modulus) % modulus


def modular_jacobian(queries, keys, values, n):
    """Evaluate exp(s) at 4^(s mod ORDER) and multiply each row by Z^2."""
    p = PRIME
    assert pow(4, ORDER, p) == 1
    result = []
    for u in queries:
        weights = [pow(4, residue(dot(u, k), ORDER), p) for k in keys]
        total = sum(weights) % p
        assert total
        direction = [residue(x, p) for x in u]
        for i, lane in enumerate(zip(*values)):
            numerator = dot(weights, lane) % p
            dk = [weights[j] * (total * lane[j] - numerator) * ur % p
                  for j in range(n) for ur in direction]
            dv = [weights[j] * total % p if r == i else 0
                  for j in range(n) for r in range(len(values[0]))]
            result.append(dk + dv)
    return result


def pivot_rank(matrix):
    """Exact row-pivoted elimination over F_p, with no rounding or tolerance."""
    p = PRIME
    rank = 0
    for col in range(len(matrix[0])):
        pivot = next((i for i in range(rank, len(matrix)) if matrix[i][col]), None)
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        lead = matrix[rank]
        inv = pow(lead[col], -1, p)
        for i in range(rank + 1, len(matrix)):
            row_i = matrix[i]
            factor = row_i[col] * inv % p
            if factor:
                for j in range(col, len(lead)):
                    row_i[j] = (row_i[j] - factor * lead[j]) % p
        rank += 1
    return rank


def rank_checks():
    for n, a, c, expected in CASES:
        queries, keys, values = construct(n, a, c, 10)
        assert len(queries) == n + a * ((n + c - 1) // c)
        matrix = modular_jacobian(queries, keys, values, n)
        rank = pivot_rank(matrix)
        assert rank == expected == n * (a + c) == len(matrix[0])
        print(f"(n,a,c) = {n:2d},{a},{c}  rank {rank:3d}/{expected}")


def distance(x, y):
    return max(abs(a - b) for a, b in zip(x, y, strict=True))


def inverse_inf_norm(matrix):
    """Floating-point Gauss-Jordan for the small square grid fixture only."""
    n = len(matrix)
    assert all(len(row_i) == n for row_i in matrix)
    aug = [row_i + [float(i == j) for j in range(n)] for i, row_i in enumerate(matrix)]
    for j in range(n):
        pivot = max(range(j, n), key=lambda i: abs(aug[i][j]))
        aug[pivot], aug[j] = aug[j], aug[pivot]
        lead = aug[j][j]
        assert lead
        aug[j] = [x / lead for x in aug[j]]
        for i in range(n):
            if i != j:
                aug[i] = [x - aug[i][j] * y for x, y in zip(aug[i], aug[j])]
    return max(fsum(map(abs, row_i[n:])) for row_i in aug)


def grid_recovery(rng):
    n, a, c, bits = 2, 2, 2, 1
    queries, keys, values = ([[float(x) for x in v] for v in rows]
                             for rows in construct(n, a, c, 3))
    _, jac = evaluate(queries, keys, values, n)
    sigma = 1 / inverse_inf_norm(jac)
    # With initial values in [0,1], a radius r gives ||delta p||_1 <= 2 U r
    # and ||delta O||_inf <= (2 U + 1)r. The two Jacobian blocks together
    # then move by at most 4 U (U + 1)r in the induced infinity norm.
    U = max(fsum(map(abs, u)) for u in queries)
    radius = sigma / (10 * U * (U + 1))
    h = radius / 2**bits
    outputs = {}
    variation = 0.0
    for word in product(range(2**bits), repeat=n * (a + c)):
        assert max(word) * h < radius
        k, v = [x.copy() for x in keys], [x.copy() for x in values]
        for j in range(n):
            for r in range(a):
                k[j][r] += h * word[j*a + r]
            for r in range(c):
                v[j][r] += h * word[n*a + j*c + r]
        outputs[word], actual = evaluate(queries, k, v, n)
        variation = max(variation, max(fsum(abs(x - y) for x, y in zip(u, w))
                                       for u, w in zip(jac, actual)))
    assert variation < 4 * U * (U + 1) * radius < sigma / 2
    empirical = min(distance(outputs[x], outputs[y]) / (h * distance(x, y))
                    for x, y in combinations(outputs, 2))
    assert empirical >= sigma / 2 > 0
    threshold = sigma / 2 * h / 2
    for word, out in outputs.items():
        noisy = [y + rng.uniform(-0.99, 0.99) * threshold for y in out]
        assert distance(noisy, out) < threshold
        assert min(outputs, key=lambda x: distance(noisy, outputs[x])) == word
    print(f"Grid  h {h:.5g}  empirical lambda {empirical:.7g}  sigma/2 {sigma/2:.7g}  "
          f"max sampled drift {variation:.3g}  error < {threshold:.3g}  "
          f"{len(outputs)}/{len(outputs)} recovered")


def stable_reduction(rng):
    """Check the max, mass and numerator merge against a direct softmax."""
    for _ in range(12):
        u = [rng.uniform(-1, 1) for _ in range(4)]
        keys = [[rng.uniform(-20, 20) for _ in u] for _ in range(48)]
        values = [[rng.uniform(-1, 1) for _ in range(3)] for _ in keys]
        parts = []
        for s in range(4):
            scores = [dot(u, k) for k in keys[s::4]]
            m = max(scores)
            w = [exp(x - m) for x in scores]
            parts.append((m, fsum(w), [dot(w, lane) for lane in zip(*values[s::4])]))
        top = max(m for m, _, _ in parts)
        mass = fsum(exp(m - top) * z for m, z, _ in parts)
        out = [fsum(exp(m - top) * v[i] for m, _, v in parts) / mass for i in range(3)]
        assert distance(out, row(u, keys, values)[1]) < 1e-12


def qfn():
    p, g, a, c = 4, 12, 256, 256
    print("      N  anchors  probes    full CP B  causal CP B  pass-Q B")
    lower = (p - 1) * g * c
    stable = (p - 1) * g * (a + c + 2)
    payload = (p - 1) * g * (2*a + 4*(c+2))
    assert (lower, stable, payload) == (9216, 18504, 55584)
    assert stable / lower == 2.0078125 and (c + 2) / c == 1.0078125
    for N, mib in zip((4096, 16384, 65536, 262144), (12, 48, 192, 768), strict=True):
        b = N // p
        assert p * b == N
        for i in range(p):
            n = i * b
            t = (n + c - 1) // c
            probes = n + a*t
            assert t <= b and probes <= g * (b - t)
        assert probes <= g * b
        full = 2 * (p - 1) * N * (a + c)
        causal = 2 * sum(i*b*(a+c) for i in range(p))
        assert full == 2 * causal == mib * 2**20
        print(f"{N:7,d}  {t:7d}  {probes:6d}  {full:11,d}  {causal:11,d}  {payload:8,d}")


if __name__ == "__main__":
    rng = Random(SEED)
    finite_differences(rng)
    rank_checks()
    grid_recovery(rng)
    stable_reduction(rng)
    qfn()
