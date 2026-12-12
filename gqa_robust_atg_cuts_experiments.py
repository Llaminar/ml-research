#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Batch 28, Track 93. Shared-label costs, numerical retrieval and finite tables."""

from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from math import ceil, exp, fsum, isclose, log, log1p, log2, sqrt
from random import Random
from struct import unpack

SEED = 930028
WIDTH, N = 256, 1 << 18
LEVELS = 1 << 16
EXTRA = Fraction("0.00001525")


def check_costs(rng):
    expected = (1.442695762e-6, 1.442767180e-4, 0.0144995697, 0.0588936891, 0.4150374993)
    print("Relative error    normalized bit loss")
    for eps, ref in zip((0.001, 0.01, 0.1, 0.2, 0.5), expected, strict=True):
        loss = log2(1 / (1 - eps**2))
        assert isclose(loss, ref, rel_tol=1e-9)
        assert isclose(loss, -log1p(-eps**2) / log(2), abs_tol=3e-16)
        assert ceil(4096 - loss) == 4096
        print(f"{eps:14g}    {loss:.11g}")
    assert log2(100 / 99) < 1 / 60 and log2(4 / 3) < 1 / 2
    assert Fraction(2**2048, 2**4096) == Fraction(1, 2**2048)

    trials = 0
    for d in (1, 3, 16, 65, 256):
        for r in range(1, d + 1):
            kept = set(rng.sample(range(d), r))
            x = [int(j in kept) for j in range(d)]
            energy = sum(a * a for a in x)
            residual = Fraction(sum((1 - a) ** 2 for a in x), d)
            cosine_sq = Fraction(sum(x) ** 2, d * energy)
            assert 1 - residual == cosine_sq == Fraction(r, d)
            assert isclose(log2(d) - log2(1 / cosine_sq), log2(r), abs_tol=2e-15)
            trials += 1
    print(f"Diagonal equality in {trials} truncations. Integer channel floor 4096 bits.")


def energy(a, b):
    return sum((x - y) ** 2 for u, v in zip(a, b, strict=True)
               for x, y in zip(u, v, strict=True))


def rank(matrix):
    """Independent exact Gaussian elimination, with no singular-value tolerance."""
    a = [list(map(Fraction, row)) for row in matrix]
    r = 0
    for col in range(len(a)):
        pivot = next((i for i in range(r, len(a)) if a[i][col]), None)
        if pivot is None:
            continue
        a[r], a[pivot] = a[pivot], a[r]
        for i in range(r + 1, len(a)):
            if a[i][col]:
                scale = a[i][col] / a[r][col]
                a[i] = [x - scale * y for x, y in zip(a[i], a[r], strict=True)]
        r += 1
    return r


def check_rank_bound(a, b, eye, eta, k):
    """Check (3) and (4) over rationals, isolating the radical before squaring."""
    n = len(a)
    assert rank(b) == k
    assert energy(b, eye) >= n - k
    delta_sq = Fraction(energy(b, a), n)
    gap = Fraction(n - k, n) - delta_sq - 2 * eta**2
    assert gap <= 0 or gap**2 <= 8 * eta**2 * delta_sq
    bound = n * (1 - (sqrt(delta_sq) + sqrt(2) * eta) ** 2)
    assert k + 1e-12 >= bound
    return bound


def retrieval_svd(n, eta, rng):
    """An XOR convolution gives exact softmax rows with a known Walsh SVD."""
    indices = range(n)
    eye = [[int(i == j) for j in indices] for i in indices]
    w = [0] + [rng.randrange(1, 20) for _ in range(n - 1)]
    p = [1 - eta] + [eta * x / sum(w) for x in w[1:]]
    a = [[p[i ^ j] for j in indices] for i in indices]
    assert all(sum(row) == 1 and 1 - row[i] == eta for i, row in enumerate(a))
    assert energy(a, eye) <= 2 * n * eta**2
    if n == 2:
        assert energy(a, eye) == 2 * n * eta**2
    for i, row in enumerate(a):
        logits = [log(x) for x in row]
        weights = [exp(t - logits[i]) for t in logits]
        assert all(isclose(x / fsum(weights), y, rel_tol=1e-14)
                   for x, y in zip(weights, row, strict=True))
        margin = logits[i] - max(t for j, t in enumerate(logits) if j != i)
        tail = (n - 1) * exp(-margin)
        assert eta <= tail / (1 + tail) + 1e-15 <= tail + 1e-15

    # H/sqrt(n) is orthogonal. All eigenvalues are positive, so this is an SVD.
    h = [[(-1) ** ((i & j).bit_count()) for j in indices] for i in indices]
    assert all(sum(u[x] * v[x] for x in indices) == n * (i == j)
               for i, u in enumerate(h) for j, v in enumerate(h))
    sigma = [sum(p[x] * u[x] for x in indices) for u in h]
    order = sorted(indices, key=sigma.__getitem__, reverse=True)
    assert min(sigma) > 0 and max(sigma) == 1
    proj = [[Fraction(0) for _ in indices] for _ in indices]
    b = [row.copy() for row in proj]
    for k in range(n + 1):
        if k:
            s = order[k - 1]
            for i in indices:
                for j in indices:
                    term = Fraction(h[s][i] * h[s][j], n)
                    proj[i][j] += term
                    b[i][j] += sigma[s] * term
        assert rank(proj) == k and energy(proj, eye) == n - k
        assert energy(b, a) == sum(sigma[s] ** 2 for s in order[k:])
        bound = check_rank_bound(a, b, eye, eta, k)
        if n == 16 and k == 12:
            print(f"Retrieval n={n} eta={float(eta):g} rank={k} bound={bound:.6f}")
    assert b == a and proj == eye
    for _ in range(4):
        # Perturb each entry of I independently and check the rank by elimination.
        noisy = [[eye[i][j] + Fraction(rng.randint(-3, 3), 16 * n)
                  for j in indices] for i in indices]
        check_rank_bound(a, noisy, eye, eta, n)
    return n + 1


def check_tables():
    """Use normal binary16 numbers in [1,2), where the ULP is exactly 2^-10."""
    def half(code):
        return unpack(">e", code.to_bytes(2, "big"))[0]

    base = [half(0x3C00 + i) for i in range(128)]
    small = [x if i % 4 else half(0x3C01 + i) for i, x in enumerate(base)]
    large = [x if i % 4 else -65504.0 for i, x in enumerate(base)]
    alphabet = set(base + small + large)

    def table(values):
        return [[int(x == y) for y in alphabet] for x in values]

    target = table(base)
    norm_sq = sum(x * x for row in target for x in row)
    for values in (small, large):
        delta = Fraction(sum(x != y for x, y in zip(base, values, strict=True)), len(base))
        error_sq = Fraction(energy(target, table(values)), norm_sq)
        peak = max(abs(x - y) for x, y in zip(base, values, strict=True))
        assert delta == Fraction(1, 4) and error_sq == 2 * delta
        assert (peak == 2**-10 if values is small else peak > 65000)
        print(f"Table mismatch={delta} relative squared error={error_sq} peak={peak:g}")


def codebook():
    """18 independent degree-at-most-two truth tables on eight binary inputs."""
    x = [sum(1 << j for j in range(WIDTH) if j & (1 << i)) for i in range(8)]
    pairs = [(i, (i + 1) % 8) for i in range(8)] + [(0, 4)]
    generators = [(1 << WIDTH) - 1, *x, *(x[i] & x[j] for i, j in pairs)]
    words = [0]
    for g in generators:
        words += [u ^ g for u in words]
    # words[i] XOR words[j] = words[i XOR j] by this linear construction.
    # Testing all nonzero messages covers every pair and certifies injectivity.
    assert len(words) == N and words[0] == 0
    distances = Counter(u.bit_count() for u in words[1:])
    assert sum(distances.values()) == N - 1 and min(distances) == 64
    assert all((4 * WIDTH - 4 * (WIDTH - 2 * d)) / 16 >= 32 for d in distances)

    def vector(u):
        return [2 if u & (1 << i) else -2 for i in range(WIDTH)]

    # Check a tight pair directly, with neither word zero.
    diff = next(i for i, u in enumerate(words) if u.bit_count() == 64)
    q, k = vector(words[-1]), vector(words[(N - 1) ^ diff])
    assert sum(a * a for a in q) == 32**2
    assert sum(a * (a - b) for a, b in zip(q, k, strict=True)) / 16 == 32
    return distances


def check_qfn(distances):
    """Evaluate the full softmax from the common distance histogram of every row."""
    with localcontext() as ctx:
        ctx.prec = 60
        tail = sum(count * (-Decimal(d) / 2).exp() for d, count in distances.items())
        envelope = (N - 1) * Decimal(-32).exp()
        assert 0 < tail < envelope < Decimal("3.32e-9")
        # Preferred value +1 and every other value -1 attain the worst error.
        y = (1 - tail) / (1 + tail)
        error = 1 - y
        assert abs(error - 2 * tail / (1 + tail)) < Decimal("1e-58")
        assert 0 < error < 2 * envelope < Decimal("6.64e-9")
        print(f"QFN N={N} dimension={WIDTH} min distance={min(distances)} margin=32")
        print(f"Nearest competitors={distances[64]} worst output error={error:.10e}")
        print(f"Margin-only output bound={2 * envelope:.10e}")

    # Certify a slightly larger radius with exact rationals, then check both
    # ends of that interval for every symbol, including the two endpoints.
    bias = Fraction("6.64e-9")
    assert 2 * (N - 1) / Fraction("2.71828") ** 32 < bias
    radius = bias + EXTRA
    assert radius < Fraction(1, LEVELS - 1)
    for i in range(LEVELS):
        y = Fraction(2 * i, LEVELS - 1) - 1
        for x in (y - radius, y + radius):
            assert round((x + 1) * (LEVELS - 1) / 2) == i
    print(f"Decoded {LEVELS} symbols in both directions with extra error {float(EXTRA):g}.")


def check_partition(distances):
    """Count equal logits together and retain even the gap at spread 128."""
    code_logits = Counter({64: 1})
    code_logits.update({64 - d // 2: count for d, count in distances.items()})
    assert all(d % 2 == 0 for d in distances)
    rows = ({-64: 1, 64: 1}, {64: 1, 32: N - 1}, {-64: N}, {64: N}, code_logits)
    with localcontext() as ctx:
        ctx.prec = 85
        for counts in rows:
            m = sum(counts.values())
            peak = Decimal(max(counts))
            spread = peak - min(counts)
            partition = sum(n * Decimal(t).exp() for t, n in counts.items()).ln()
            gap = partition - peak
            lower = (1 + (-spread).exp()).ln()
            assert peak < partition and gap + Decimal("1e-80") >= lower > 0
            if not spread:
                assert abs(gap - Decimal(m).ln()) < Decimal("1e-80")
            if m == 2:
                assert abs(gap - lower) < Decimal("1e-80")
            print(f"Co-located m={m} max={peak} spread={spread} partition gap={gap:.10e}")


def main():
    rng = Random(SEED)
    check_costs(rng)
    trials = sum(retrieval_svd(n, eta, rng) for n in (2, 4, 8, 16)
                 for eta in (Fraction(1, 100), Fraction(1, 8)))
    print(f"Passed {trials} exact SVD truncations and 32 random perturbations.")
    check_tables()
    distances = codebook()
    check_qfn(distances)
    check_partition(distances)


if __name__ == "__main__":
    main()
