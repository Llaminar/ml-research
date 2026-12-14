#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under Apache 2.0 license as described in the file LICENSE.
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/Llaminar/ml-research
"""Deterministic checks for ATGReversibleShearStability. Requires Python 3.10+."""

from fractions import Fraction as Q
from itertools import permutations
from math import exp, fsum, hypot, isclose, isqrt, log, log1p, log2, prod, sqrt, tanh
from random import Random


def le(x, y):
    # No absolute floor, including in the binary64 round-trip checks.
    if not (x <= y or isclose(x, y, rel_tol=4e-13, abs_tol=0.0)):
        raise AssertionError((x, ">", y))


def close(x, y, atol=0.0):
    if not isclose(x, y, rel_tol=4e-13, abs_tol=atol):
        raise AssertionError((x, "!=", y))


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def mv(a, x):
    return [dot(row, x) for row in a]


def transpose(a):
    return list(zip(*a, strict=True))


def mm(a, b):
    cols = transpose(b)
    return [[dot(row, col) for col in cols] for row in a]


def det(a):
    """Leibniz formula, used on small rational matrices only."""
    def term(p):
        inversions = sum(p[i] > p[j] for j in range(len(p)) for i in range(j))
        return (-1) ** inversions * prod(a[i][j] for i, j in enumerate(p))

    return sum(term(p) for p in permutations(range(len(a))))


def schur(a):
    def rows(m):
        return max(sum(map(abs, row)) for row in m)

    return sqrt(rows(a) * rows(transpose(a)))


def five_point(f, h=0.0005):
    return (8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h)


def algebra():
    # Noncommuting branch matrices force the order of the two transposes.
    a, b = [[2, -1], [3, 1]], [[-1, 4], [2, 0]]
    ident = [[int(i == j) for j in range(4)] for i in range(4)]

    def block(side, step):
        mat = [row[:] for row in ident]
        for i in range(2):
            for j in range(2):
                mat[2 * side + i][2 * (1 - side) + j] = step * (a, b)[side][i][j]
        return mat

    step = Q(-2, 7)
    left, right = (block(j, step) for j in range(2))
    forward, backward = mm(right, left), mm(block(0, -step), block(1, -step))
    for mat, inv in [(left, block(0, -step)), (right, block(1, -step)), (forward, backward)]:
        assert det(mat) == 1 and mm(mat, inv) == mm(inv, mat) == ident
    z, w = [1, 3, -2, 1], [-3, 2, 1, 4]
    p = [s + step * t for s, t in zip(w[:2], mv(transpose(b), w[2:]), strict=True)]
    q = [s + step * t for s, t in zip(w[2:], mv(transpose(a), p), strict=True)]
    assert dot(w, mv(forward, z)) == dot(p + q, z)
    assert mv(transpose(forward), w) == p + q

    # Differentiate a nonlinear layer by an independent directional stencil.
    alpha = 1 / 6

    def layer(x):
        u = [xi + alpha * y for xi, y in zip(x[:2], mv(a, x[2:]), strict=True)]
        v = [xi + alpha * tanh(y) for xi, y in zip(x[2:], mv(b, u), strict=True)]
        return u + v

    x = [.25, -.5, .75, .125]
    u = layer(x)[:2]
    du = [s + alpha * t for s, t in zip(z[:2], mv(a, z[2:]), strict=True)]
    dv = [s + alpha * (1 - tanh(t) ** 2) * r
          for s, t, r in zip(z[2:], mv(b, u), mv(b, du), strict=True)]
    numeric = five_point(lambda h: dot(w, layer([x[i] + h * z[i] for i in range(4)])), 1e-4)
    close(numeric, dot(w, du + dv), 1e-9)


def depth():
    c = 0.6
    last = 0.0
    for length in (1, 4, 16, 64, 256, 1024, 4096):
        steps = [c * (1 + i % 5) / (5 * length) for i in range(2 * length)]
        gain = prod(1 + s for s in steps)
        le(gain, exp(fsum(steps)))
        le(gain, exp(2 * c))
        le(gain ** 2, exp(4 * c))
        root = (1 + c / sqrt(length)) ** (2 * length)
        le(1 + 2 * c * sqrt(length), root)
        assert root > last
        last = root
        le(2 * length * log1p(c / sqrt(length)), 2 * length * log1p(c))
        le((1 + c / length) ** (2 * length), exp(2 * c))
        k = isqrt(length)
        assert len(set(range(0, length, k)) | {length}) == k + 1
    assert last > 1e30
    # Saturate the affine recursion, including a nonzero handoff error.
    factors = [Q(3, 2), Q(4, 3), Q(9, 8), Q(5, 4)]
    radii = [Q(i, 1000) for i in (5, 1, 3, 2)]
    e = terminal = Q(1, 100)
    for a, r in reversed(list(zip(factors, radii, strict=True))):
        e = a * e + r
    assert e == prod(factors) * terminal + sum(r * prod(factors[:i])
                                               for i, r in enumerate(radii))
    # Constant branch and aligned rounding saturate both one-step bounds.
    x, step, noise, incoming = Q(2), Q(1, 7), Q(1, 101), Q(1, 29)
    cached = x + step * 3 + noise
    recovered = cached + incoming - step * 3 + noise
    assert recovered - x == incoming + 2 * noise
    # Constant branches and aligned residuals saturate the scalar recurrence.
    trajectory = [x]
    for _ in range(10):
        trajectory.append(trajectory[-1] + step * 3 + noise)
    replay = trajectory[-1]
    for i in reversed(range(10)):
        replay = replay - step * 3 + noise
        assert replay - trajectory[i] == 2 * (10-i) * noise
    assert replay - x == 4 * 5 * noise
    print(f"Depth 4096     inverse-sqrt product {last:.3e}    1/L cap {exp(2*c):.6f}")


def scan(v, gain, rho):
    out, s = [], 0.0
    for x in v:
        s = gain * x + rho * s
        out.append(s)
    return out


def scan_checks(v, gain, rho):
    sequential = scan(v, gain, rho)
    n = len(v)
    z, stride, power = [gain * x for x in v], 1, rho
    while stride < n:
        z = [a + (power * z[t-stride] if t >= stride else 0.0) for t, a in enumerate(z)]
        stride *= 2
        power *= power
    for k in range(n + 1):
        le(hypot(*([0.0] * k + v[:n-k])), hypot(*v))
    for t, y in enumerate(sequential):
        close(y, fsum(gain * rho**k * v[t-k] for k in range(t+1)), 3e-15)
        close(y, z[t], 3e-15)
    cap = abs(gain) / (1 - abs(rho))
    le(hypot(*sequential), cap * hypot(*v))
    if rho == 0:
        close(hypot(*sequential), cap * hypot(*v))
    return cap


def gather(x, route, gates):
    return [0.0 if i is None else g * x[i] for i, g in zip(route, gates, strict=True)]


def gather_checks(v, route, gates):
    weights, counts = [0.0] * len(v), [0] * len(v)
    for i, g in zip(route, gates, strict=True):
        if i is not None:
            weights[i] += g * g
            counts[i] += 1
    y = gather(v, route, gates)
    energy = dot(y, y)
    close(energy, dot(weights, [x*x for x in v]))
    peak = max(weights)
    le(energy, peak * dot(v, v))
    le(peak, max(gates) ** 2 * max(counts))
    j = weights.index(peak)
    witness = gather([float(i == j) for i in range(len(v))], route, gates)
    close(dot(witness, witness), peak)
    return sqrt(peak)


def lanes(rng):
    def vec(n):
        return [rng.uniform(-1, 1) for _ in range(n)]

    for n in (1, 7, 32, 64):
        for rho in (-.96, -.31, 0., .75, .99):
            scan_checks(vec(n), -.73, rho)
        close(gather_checks(vec(n), [None]*n, [.7]*n), 0)
        close(gather_checks(vec(n), [0]*n, [.5]*n), .5 * sqrt(n))
    for rows, cols in ((1, 8), (7, 3), (5, 5)):
        a = [vec(cols) for _ in range(rows)]
        v = vec(cols)
        le(hypot(*mv(a, v)), schur(a) * hypot(*v))
        ones = [[1]*cols for _ in range(rows)]
        close(hypot(*mv(ones, [1]*cols)), schur(ones) * sqrt(cols))

    # Hold routes and gates fixed between the two inputs to each learned branch.
    n = 37
    for _ in range(24):
        route = [None if t % 5 == 0 else rng.randrange(t) for t in range(n)]
        gates = [1 / (1 + exp(-s)) for s in vec(n)]
        gain, rho = rng.uniform(-.5, .5), rng.uniform(-.9, .9)
        m, g = [vec(3) for _ in range(3)], [vec(3) for _ in range(3)]
        x, y = [vec(n) for _ in range(3)], [vec(n) for _ in range(3)]
        caps = [scan_checks(x[0], gain, rho), gather_checks(x[1], route, gates), 1.]
        kf = schur([[abs(row[j]) * caps[j] for j in range(3)] for row in m])

        def branch(z):
            mixed = scan(z[0], gain, rho), gather(z[1], route, gates), z[2]
            return [s for col in transpose(mixed) for s in mv(m, col)]

        def activated(z):
            return [tanh(s) for col in transpose(z) for s in mv(g, col)]

        def distance(a, b):
            return hypot(*(u-v for u, v in zip(a, b, strict=True)))

        dx = distance(sum(x, []), sum(y, []))
        le(distance(branch(x), branch(y)), kf * dx)
        le(distance(activated(x), activated(y)), schur(g) * dx)
    print("Dynamic lanes  24 fixed-control pairs    scan, gather and Schur witnesses passed")


# The round-trip fixture uses F(v) = theta*v and G(u) = theta*u^2/2.
# Both are rational on binary64 inputs, including their derivatives. Each
# recorded residual is the difference from the exact update on those operands.
RADIUS = 2


def phi(j, z):
    return z if j == 0 else z*z/2


def dphi(j, z):
    return 1 if j == 0 else z


def shear(x, i, theta, step):
    j = i % 2
    y = list(x)
    y[j] += step * (theta * phi(j, x[1-j]))
    return tuple(y)


def difference(x, y):
    return hypot(*(Q(a) - Q(b) for a, b in zip(x, y, strict=True)))


def exact_stack():
    theta = [Q(a, 10) for a in (1, -3, 2, 1, -4, 2, -2, -3)]
    x, y = (Q(3, 4), Q(1, 4)), (Q(-1, 4), Q(1))

    def run(u, v, sign):
        bound = difference(u, v)
        for i in (range(8) if sign == 1 else reversed(range(8))):
            st = Q(sign, 4)
            assert max(map(abs, u + v)) <= RADIUS
            a = 1 + abs(st * theta[i]) * (1 if i % 2 == 0 else RADIUS)
            before = difference(u, v)
            u1, v1 = shear(u, i, theta[i], st), shear(v, i, theta[i], st)
            assert shear(u1, i, theta[i], -st) == u
            le(difference(u1, v1), float(a) * before)
            bound *= float(a)
            u, v = u1, v1
        le(difference(u, v), bound)
        return u, v

    for direction in (-1, 1):
        assert run(*run(x, y, direction), -direction) == (x, y)


def rounded_step(x, i, theta, length, sign):
    y = shear(x, i, theta, sign / length)
    assert max(map(abs, x + y)) <= RADIUS
    exact = shear(tuple(map(Q, x)), i, Q(theta), Q(sign, length))
    j = i % 2
    assert y[1-j] == x[1-j]
    return y, float(abs(Q(y[j]) - exact[j]))


def roundtrip(theta, x, spacing):
    n = len(theta)
    length = n // 2
    assert n == 2 * length and 0 < spacing <= length
    caps = [abs(t) * (RADIUS if i % 2 else 1) for i, t in enumerate(theta)]
    a = [1 + k / length for k in caps]
    eta = max(caps)
    le(prod(a), exp(2 * eta))
    cache, rp = [x], []
    for i, t in enumerate(theta):
        y, r = rounded_step(cache[-1], i, t, length, 1)
        cache.append(y)
        rp.append(r)

    anchors = sorted(set(range(0, length, spacing)) | {length})
    assert len(anchors) == length // spacing + 1 + int(length % spacing != 0)
    recovered = [None] * (n + 1)
    rm = [0.0] * n
    peak = envelope = 0.0
    for lo, hi in zip(anchors[:-1], anchors[1:], strict=True):
        start, end = 2 * lo, 2 * hi
        assert end - start <= 2 * spacing
        # Reload the endpoint, even when replay from the next segment drifted.
        recovered[end] = cache[end]
        component = [0.0, 0.0]
        scalar = 0.0
        for i in reversed(range(start, end)):
            j = i % 2
            y = recovered[i+1]
            recovered[i], rm[i] = rounded_step(y, i, theta[i], length, -1)
            error = difference(recovered[i], cache[i])
            le(error, a[i] * difference(y, cache[i+1]) + rp[i] + rm[i])
            scalar = a[i] * scalar + rp[i] + rm[i]
            le(error, scalar)
            # Independently expand (4) using strict prefix weights.
            prefix, terms = 1.0, []
            for k in range(i, end):
                terms.append((rp[k] + rm[k]) * prefix)
                prefix *= a[k]
            close(scalar, fsum(terms))
            r = max(rp[i], rm[i])
            updated = abs(recovered[i][j] - cache[i][j])
            le(updated, abs(y[j] - cache[i+1][j])
               + caps[i]/length * abs(y[1-j] - cache[i+1][1-j]) + 2*r)
            component[j] += caps[i]/length * component[1-j] + 2*r
            le(updated, component[j])
            le(error, hypot(*component))
            if i % 2 == 0:
                peak = max(peak, error)
                envelope = max(envelope, hypot(*component))
        radius = max(rp[start:end] + rm[start:end])
        le(scalar, (end-start) * 2 * radius * prod(a[start:end]))
        le(scalar, 4 * spacing * radius * exp(2 * eta * spacing / length))
    uniform = 4 * spacing * max(rp + rm) * exp(2 * eta * spacing / length)
    le(peak, uniform)
    le(peak, envelope)
    return cache, recovered, peak, envelope, uniform


def drift(rng):
    for length in (1, 7, 23, 64, 101):
        theta = [rng.uniform(-.45, .45) for _ in range(2 * length)]
        x = (.011, -.88)
        for spacing in sorted({1, isqrt(length), length}):
            cache, recovered, peak, envelope, uniform = roundtrip(theta, x, spacing)
            if length == 101 and spacing > 1:
                print(f"L={length}, K={spacing:<3}   max drift {peak:.3e}    "
                      f"two-stream {envelope:.3e}    uniform {uniform:.3e}")
        if length == 23:
            assert peak > 0
            vjp(theta, cache, recovered, False)
            vjp(theta, cache, recovered, True)


def vjp(theta, cache, recovered, noisy):
    """Exact reference arithmetic on floating trajectories, with optional local noise."""
    n = len(theta)
    length = n // 2
    step = Q(1, length)
    a = [1 + abs(t) * (RADIUS if i % 2 else 1) / length for i, t in enumerate(theta)]
    gain = prod(a)
    state_error = [difference(x, y) for x, y in zip(cache, recovered, strict=True)]
    worst = max(state_error)
    x = y = (Q(3, 5), Q(-4, 5))
    terminal = x
    u = hypot(*terminal)
    d = 0.0
    parameters, gaps, bounds = [None] * n, [], []
    c = 2
    for i in reversed(range(n)):
        j, t = i % 2, Q(theta[i])
        z, zr = Q(cache[i][1-j]), Q(recovered[i][1-j])
        assert max(abs(z), abs(zr)) <= RADIUS
        rx = Q((-1)**i, 2**53) if noisy else Q(0)
        rt = Q((-1)**(i//2), 2**54) if noisy else Q(0)
        ui = u * prod(a[i+1:])
        le(hypot(*x), ui)
        le(difference(y, x), d)
        b = RADIUS / length if j == 0 else RADIUS**2 / (2*length)
        h = 0.0 if j == 0 else abs(float(t)) / length
        tau = (1 if j == 0 else RADIUS) / length
        le(max(b, h, tau), c / length)

        # Evaluate both transposed Jacobians before changing either incoming adjoint.
        parameters[i] = step * phi(j, z) * x[j]
        replay_grad = step * phi(j, zr) * y[j] + rt
        gap = float(abs(replay_grad - parameters[i]))
        p = b * d + tau * state_error[i] * ui + float(abs(rt))
        le(gap, p)
        gaps.append(gap)
        bounds.append(p)

        def pullback(w, point, noise):
            out = list(w)
            out[1-j] += step * t * dphi(j, point) * w[j] + noise
            return tuple(out)

        x, y = pullback(x, z, 0), pullback(y, zr, rx)
        d = a[i] * d + h * state_error[i] * ui + float(abs(rx))
        le(difference(y, x), d)
        if not noisy:
            le(d, n * (c / length * worst * u * gain) * gain)
            le(d, 2 * c * u * gain**2 * worst)

    gradient_error, eg = hypot(*gaps), hypot(*bounds)
    assert gradient_error > 0
    le(gradient_error, eg)
    if not noisy:
        le(eg, sqrt(2 / length) * c * u * (2*c*gain**2 + gain) * worst)
        # Independent five-point parameter check of the scalar terminal loss.
        for index, analytic in enumerate(parameters):
            def objective(change):
                state = cache[0]
                for idx, weight in enumerate(theta):
                    state = shear(state, idx, weight + (change if idx == index else 0), 1/length)
                return dot(state, terminal)

            close(float(analytic), five_point(objective), 3e-12)
    print(f"VJP noise={str(noisy):<5} gap {gradient_error:.3e}    certificate {eg:.3e}")


def tight_pullbacks():
    # Positive scalar maps align all three summands in each triangle inequality.
    x, y = Q(3), Q(3)
    d, noise = Q(0), Q(1, 37)
    gaps, budgets = [], []
    for i in reversed(range(6)):
        a, b, e = Q(3, 2), Q(2, 3), Q(i+1, 100)
        h, t = Q(2), Q(1, 3)
        gaps.append(b*y + noise - (b-t*e)*x)
        budgets.append(b*d + t*e*x + noise)
        d = a*d + h*e*x + noise
        x, y = (a-h*e)*x, a*y + noise
        assert y - x == d
    assert dot(gaps, gaps) == dot(budgets, budgets) > 0


def rank(columns):
    """Exact elimination on the probe columns (rank is invariant under transpose)."""
    rows = [list(map(Q, column)) for column in columns]
    pivots = 0
    for j in range(len(rows[0])):
        i = next((k for k in range(pivots, len(rows)) if rows[k][j]), None)
        if i is None:
            continue
        rows[pivots], rows[i] = rows[i], rows[pivots]
        pivot = rows[pivots]
        for k in range(pivots+1, len(rows)):
            factor = rows[k][j] / pivot[j]
            rows[k] = [s - factor*t for s, t in zip(rows[k], pivot, strict=True)]
        pivots += 1
    return pivots


def probe_certificate(columns, delta_sq, width):
    """Test the two-site instance using log rank and exact squared cosines."""
    r = len(columns)
    x = [Q(z) for col in columns for z in col]
    y = [int(i == j) for j in range(r) for i in range(r)]
    assert dot(y, y) == r
    err_sq = sum((a-b)**2 for a, b in zip(x, y, strict=True))
    assert err_sq <= r * delta_sq < r
    cosine_sq = dot(x, y)**2 / (dot(x, x) * r)
    assert 0 < 1 - delta_sq <= cosine_sq <= 1
    kept = rank(columns)
    # This equivalent form of the correlation premise avoids loss of bits near 1.
    assert r * cosine_sq <= kept
    deficit = width * (log2(r) - log2(kept))
    correlation = -width * log1p(-float(1 - cosine_sq)) / log(2)
    budget = -width * log1p(-float(delta_sq)) / log(2)
    le(deficit, correlation)
    le(correlation, budget)
    return cosine_sq, deficit, budget


def probes(rng):
    r, length = 8, 17
    # One fixed nonlinear map on four independent pairs. Each run starts at e_j.
    weights = [[rng.uniform(-.45, .45) for _ in range(2*length)] for _ in range(r//2)]
    columns, envelopes = [], []
    for j in range(r):
        out, bounds = [], []
        for i, theta in enumerate(weights):
            initial = (float(2*i == j), float(2*i+1 == j))
            _, replay, _, envelope, _ = roundtrip(theta, initial, length)
            out.extend(replay[0])
            bounds.append(envelope)
        columns.append(out)
        envelopes.append(hypot(*bounds))
    delta_sq = sum(Q(e)**2 for e in envelopes) / r
    cosine_sq, deficit, budget = probe_certificate(columns, delta_sq, 1)
    assert cosine_sq < 1 and deficit == 0
    print(f"Basis I_{r}      1 - cosine^2 {float(1-cosine_sq):.3e}    budget {budget:.3e} bits")

    # A2381–2389 sharpness family, including the zero-error endpoint.
    for kept in range(1, r+1):
        truncated = [[int(i == j < kept) for i in range(r)] for j in range(r)]
        for width in (1, 2, 3):
            gamma2, actual, bound = probe_certificate(truncated, Q(r-kept, r), width)
            assert gamma2 == Q(kept, r)
            close(actual, bound)
    # The extremal direction need not be a diagonal truncation.
    gamma2, _, _ = probe_certificate([[Q(4, 5), Q(2, 5)], [Q(2, 5), Q(4, 5)]],
                                      Q(1, 5), 1)
    assert gamma2 == Q(4, 5)


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    algebra()
    exact_stack()
    depth()
    lanes(Random(109))
    tight_pullbacks()
    drift(Random(10932))
    probes(Random(32109))
    print("All reversible shear checks passed.")


if __name__ == "__main__":
    main()

