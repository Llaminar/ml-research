"""Deterministic Track 19–21 verification on Python 3.10+.

Rational witnesses and integer ledgers use exact comparisons. Rotations,
transcendental bounds and seeded Gaussian measurements use binary64.
"""
import math
import random
import struct
from collections import deque
from fractions import Fraction as F
from itertools import combinations, product


def title(i, name):
    print(f"\n{i}. {name}")


def ceildiv(n, d):
    return (n+d-1)//d


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def squared(x, y):
    return sum((a-b)**2 for a, b in zip(x, y, strict=True))


def close(x, y):
    assert math.isclose(x, y, rel_tol=2e-12, abs_tol=2e-12), (x, y)


def average(weights, vectors):
    total = sum(weights)
    return tuple(dot(weights, col)/total for col in zip(*vectors, strict=True))


def rational_row(groups):
    # Each entry is (multiplicity, exp(scaled score), scalar value).
    return F(sum(n*w*v for n, w, v in groups), sum(n*w for n, w, v in groups))


def duplicate_witnesses():
    for varied in (False, True):
        for counts in ((1, 2, 9), (4, 4, 4), (13, 2, 1)):
            dense, merged = [], []
            for g, n in enumerate(counts):
                w = F(g+1, g+2)
                values = [F(g-i if varied else g, g+1) for i in range(n)]
                dense.extend((1, w, v) for v in values)
                merged.append((n, w, sum(values)/n))
            assert rational_row(dense) == rational_row(merged)
            if len(set(counts)) == 1:
                assert rational_row(dense) == rational_row([(1, w, v) for _, w, v in merged])

    n, groups = 16384, 1024
    errors = []
    for bg in (0, -1):
        full = rational_row([(1, 1, 1), (n-1, 1, bg)])
        naive = rational_row([(1, 1, 1), (1, 1, bg)])
        errors.append(naive-full)
    assert errors == [F(8191, 16384), F(8191, 8192)]
    # At d=4 a bias placed inside the scale gives exp(log(4)/2).
    misplaced = [rational_row([(1, 1, 1), (1, m, 0)]) for m in (4, math.isqrt(4))]
    assert misplaced == [F(1, 5), F(1, 3)]
    binary32 = struct.Struct('<f')

    def f32(x):
        return binary32.unpack(binary32.pack(x))[0]

    def foreground(logits):
        weights = [f32(math.exp(f32(s-max(logits)))) for s in logits]
        return f32(weights[0]/f32(sum(weights)))

    s = f32(2**24)
    biased = f32(s+f32(math.log(2)))
    fp = foreground([s, s, s]), foreground([s, biased])
    assert biased == s and fp == (f32(F(1, 3)), .5)
    pairs = n*n, n*groups, groups*groups
    assert pairs == (268435456, 16777216, 1048576)
    assert (pairs[0]//pairs[1], pairs[0]//pairs[2]) == (16, 256)
    print(f"  Exact duplicate and identical-key centroids. Unweighted errors {errors[0]}, {errors[1]}.")
    print(f"  Misplaced bias {misplaced[0]} -> {misplaced[1]}. FP32 bias absorption at 2^24 gives {fp[0]:.4f} -> {fp[1]:.4f}.")
    print(f"  QK pairs {pairs[0]:,} dense, {pairs[1]:,} K/V only (16x), {pairs[2]:,} Q+K+V (256x).")
    return n, groups


def sharp_centroids():
    # exp(gamma)=t. The harmonic inequality and its two endpoint
    # equalities are rational, as is the centered two-token attention.
    for t in (F(5, 4), F(2), F(7, 3), F(8)):
        a, b = 1/t, t
        harmonic = 2*a*b/(a+b)
        coefficient = (b-a)/(b+a)
        for j in range(17):
            w = a+(b-a)*j/16
            assert abs(w-harmonic) <= coefficient*w
            assert (abs(w-harmonic) == coefficient*w) == (j in (0, 16))
        error = rational_row([(1, a, -1), (1, b, 1)])
        assert error == coefficient
        ratio = error/coefficient
        close(float(coefficient), math.tanh(math.log(t)))
        # Both terms active. For mass multiplier H=cosh(gamma), compare
        # z <= D*(sqrt(H)-1)/(sqrt(H)+1) by squaring nonnegative sides.
        h = (a+b)/2
        for radius, diameter, odds in product((F(1, 8), F(1)), (1, 3, 9), (F(1, 4), F(1), F(3))):
            y = rational_row([(1, odds*a, diameter-radius), (1, odds*b, diameter+radius), (2, 1, 0)])
            merged = rational_row([(2, odds, diameter), (2, 1, 0)])
            z = abs(y-merged)-radius*coefficient
            if z > 0:
                assert z <= diameter and (diameter+z)**2 <= h*(diameter-z)**2
    # exp(+/-gamma) = 4 +/- sqrt(15), a reciprocal pair of mean 4.
    # Unit centroid diameter, zero value radii, baseline mass odds 1/2.
    h = 4
    assert h*h-15 == 1
    mass_error = rational_row([(1, h, 1), (1, 2, 0)])-rational_row([(1, 1, 1), (1, 2, 0)])
    assert mass_error == F(math.isqrt(h)-1, math.isqrt(h)+1) == F(1, 3)
    close(float(mass_error), math.tanh(math.log(h)/4))
    for gamma in (.01, .25, 1., 4.):
        odds = 1/math.sqrt(math.cosh(gamma))
        m = odds*(math.exp(-gamma)+math.exp(gamma))/2
        close(m/(1+m)-odds/(1+odds), math.tanh(math.log(math.cosh(gamma))/4))

    rng = random.Random(19)
    violations = 0
    for _ in range(1000):
        q = [rng.uniform(-1, 1) for _ in range(3)]
        masses, true_masses, centers, conditional = [], [], [], []
        gammas, radii, within, log_ratios = [], [], [], []
        dense_values, dense_weights = [], []
        for _ in range(rng.randint(2, 5)):
            n = rng.randint(1, 6)
            keys = [tuple(rng.uniform(-1, 1) for _ in q) for _ in range(n)]
            values = [tuple(rng.uniform(-2, 2) for _ in range(2)) for _ in range(n)]
            kc, vc = average([1]*n, keys), average([1]*n, values)
            gamma = math.hypot(*q)*max(math.dist(k, kc) for k in keys)
            rv = max(math.dist(v, vc) for v in values)
            scores = [dot(q, k) for k in keys]
            weights = [math.exp(s) for s in scores]
            base, mass = n*math.exp(dot(q, kc)), sum(weights)
            rho = math.log(mass/base)
            assert -2e-14 <= rho <= math.log(math.cosh(gamma))+2e-14
            vtrue = average(weights, values)
            bound = rv*math.tanh((max(scores)-min(scores))/2)
            assert math.dist(vc, vtrue) <= bound+2e-12
            masses.append(base)
            true_masses.append(mass)
            centers.append(vc)
            conditional.append(vtrue)
            gammas.append(gamma)
            radii.append(rv)
            within.append(bound)
            log_ratios.append(rho)
            dense_values.extend(values)
            dense_weights.extend(weights)
        y = average(dense_weights, dense_values)
        close(math.dist(y, average(true_masses, conditional)), 0)
        merged = average(masses, centers)
        diameter = max(math.dist(x, yc) for x, yc in combinations(centers, 2))
        weighted = (dot(true_masses, within)/sum(true_masses)
                    + diameter*math.tanh((max(log_ratios)-min(log_ratios))/4))
        gamma = max(gammas)
        uniform = diameter*math.tanh(math.log(math.cosh(gamma))/4)+max(radii)*math.tanh(gamma)
        assert math.dist(y, merged) <= weighted+2e-12 and weighted <= uniform+2e-12
        assert uniform <= diameter*gamma**2/8+max(radii)*gamma+2e-12
        hs = [math.cosh(g) for g in gammas]
        mid = average([m*(1+h)/2 for m, h in zip(masses, hs)], centers)
        certificate = sum(m*((h-1)*math.dist(v, mid)/2+r*math.sinh(g))
                          for m, h, v, r, g in zip(masses, hs, centers, radii, gammas))/sum(masses)
        violations += math.dist(y, mid) > certificate+2e-12
    assert violations == 0
    print(f"  Harmonic two-token attainment {float(ratio):.12f}. Between-group attainment {mass_error}.")
    print(f"  Weighted, uniform and secant-midpoint certificates passed 1,000 vector trials with {violations} violations.")


def visual_merging():
    title(1, "Certified +ln(m) visual token merging and centroid bounds (19A)")
    ledger = duplicate_witnesses()
    sharp_centroids()
    # Place the full zero-valued cluster at its first or last occurrence.
    tokens = [(1, 1, 0), (1, 1, 1), (1, 1, 0)]
    true = rational_row(tokens[:2])
    early = rational_row([(2, 1, 0), tokens[1]])
    late = rational_row([tokens[1]])
    visible = true, early, late
    assert visible == (F(1, 2), F(1, 3), F(1))
    print(f"  Causal row 2 gives {visible[0]}. Premature first/last placement gives {visible[1]} / {visible[2]}.")
    return ledger


def rotate(pair, phase):
    x, y = pair
    c, s = math.cos(phase), math.sin(phase)
    return (c*x-s*y, s*x+c*y)


def video_reuse():
    # Tangent half-angle coordinates give rational rotations. Verify the
    # norm identity exactly, including an arbitrary initial rotation.
    def rational_rotate(pair, u):
        c, s = (1-u*u)/(1+u*u), 2*u/(1+u*u)
        x, y = pair
        return c*x-s*y, s*x+c*y

    pairs = [(F(3, 2), F(-1, 4)), (F(2), F(-1)), (F(1), F(3))]
    for us in product((F(0), F(1, 3), F(-2)), repeat=3):
        old = [rational_rotate(p, F(j+1, 3)) for j, p in enumerate(pairs)]
        new = [rational_rotate(p, u) for p, u in zip(old, us)]
        drift2 = sum(squared(x, y) for x, y in zip(old, new))
        assert drift2 == 4*sum(u*u/(1+u*u)*dot(p, p) for u, p in zip(us, pairs))
    rng = random.Random(1902)
    for temporal in ((), (0,), (0, 2)):
        for _ in range(100):
            pairs = [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(5)]
            q = [(rng.random(), rng.random()) for _ in pairs]
            phases = [rng.uniform(-5, 5) for _ in pairs]
            dt = rng.randrange(-8, 9)
            shifts = [dt*2**(-j/3) if j in temporal else 0 for j in range(len(q))]
            old = [rotate(p, a) for p, a in zip(pairs, phases)]
            new = [rotate(p, a+b) for p, a, b in zip(pairs, phases, shifts)]
            close(sum(math.dist(x, y)**2 for x, y in zip(old, new)),
                  4*sum(math.sin(shifts[j]/2)**2*dot(pairs[j], pairs[j]) for j in temporal))
            fixed = [j for j in range(len(q)) if j not in temporal]
            assert all(old[j] == new[j] for j in fixed)
            invariant = sum(dot(q[j], old[j]) for j in fixed)
            full_scores, time_scores = [], []
            for frame in (old, new):
                full_scores.append(sum(dot(x, y) for x, y in zip(q, frame)))
                time_scores.append(sum(dot(q[j], frame[j]) for j in temporal))
                close(invariant+time_scores[-1], full_scores[-1])
            mass = math.exp(invariant)*sum(map(math.exp, time_scores))
            value = (1, 2)
            dense_y = average([*map(math.exp, full_scores), 1], [value, value, (0, 0)])
            close(math.dist(dense_y, average([mass, 1], [value, (0, 0)])), 0)
    unit = (1, 0)
    reversals = [dot(unit, rotate(unit, t)) for t in (3, math.pi)]
    assert round(reversals[0], 5) == -.98999
    close(reversals[1], -1)
    print(f"  Squared rotary drift and split QK agree on 300 layouts. Unit-key dots {reversals[0]:.5f}, {reversals[1]:.1f}.")

    def products(frames, axes, nope):
        temporal, height, width = axes
        d = 2*sum(axes)+nope
        invariant = 2*(height+width)+nope
        full, split = frames*d, invariant+frames*2*temporal
        saving = F(full-split, full)
        assert saving == F(frames-1, frames)*F(invariant, d)
        return full, split, saving

    configs = [('Qwen2-VL', (16, 24, 24), 0), ('Qwen3-VL', (24, 20, 20), 0), ('QFN', (11, 11, 10), 192)]
    for (name, axes, nope), expected, pct in zip(configs, (608, 848, 586), ('70.3125', '58.59375', '85.693359375')):
        full, split, saving = products(16, axes, nope)
        assert split == expected and 100*saving == F(pct)
        print(f"  {name} at F=16 uses {full:,} -> {split} products, saving {pct}% at fixed spatial IDs.")
    assert products(65, axes, nope)[2] == F(9, 10) and products(64, axes, nope)[2] < F(9, 10)

    q = (1, -1/math.tan(.5))
    keys = [rotate(unit, t) for t in (0, 1)]
    scores = [dot(q, k) for k in keys]
    close(scores[0], 1)
    close(scores[1], -1)
    mass = sum(math.exp(s) for s in scores)
    collapsed = 2*math.exp(dot(q, average([1, 1], keys)))
    close(mass, 2*math.cosh(1))
    close(collapsed, 2)
    print(f"  Phasor averaging changes mass from {mass:.5f} to {collapsed:.1f}, attention from {mass/(1+mass):.5f} to {collapsed/(1+collapsed):.5f}.")

    # Consecutive text IDs flank one local (0,0,0) patch per frame group.
    ids, cursor = [], 0
    for local_patch in [(0, 0, 0)]*2:
        cursor += 2  # time and vision-start text positions
        pos = tuple(cursor+j for j in local_patch)
        ids.append(pos)
        cursor = max(pos)+2  # advance past patch and vision-end
    omega = 5000000**(-2/128)
    drift = math.dist(*(rotate(unit, p[1]*omega) for p in ids))
    assert ids == [(2, 2, 2), (6, 6, 6)] and round(drift, 6) == 1.999999
    payload = 2*256*2
    assert (16*payload, payload) == (16384, 1024)
    print(f"  Frame IDs {ids}, height drift {drift:.6f}. QFN saves 90% at F=65.")
    print(f"  Shared pre-RoPE FP16 K/V payload {16*payload:,} -> {payload:,} B before occurrence metadata.")
    return full, split, payload


def tile_schedule(tiles, a, b):
    # Keep the original occurrence's true ready time on a cache hit.
    ready, finish, terms = {}, 0, []
    for i, tile in enumerate(tiles):
        if tile not in ready:
            ready[tile] = (len(ready)+1)*a
        finish = max(finish, ready[tile])+b
        terms.append(len(ready)*a+(len(tiles)-i)*b)
    assert finish == max(terms)
    return finish


def video_and_pipeline():
    title(2, "M-RoPE video reuse and Vision–LLM overlap (19B–C)")
    ledger = video_reuse()
    for t in range(1, 8):
        for a, b in ((1, 5), (5, 1), (3, 3), (F(3, 2), F(2, 3))):
            dense = tile_schedule(range(t), a, b)
            assert dense == a+b+(t-1)*max(a, b)
            for tiles in product('AB', repeat=t):
                assert tile_schedule(tiles, a, b) <= dense
    for tiles, a, b, want in [('AABB', 5, 1, 12), ('ABAB', 5, 1, 13), ('AABB', 1, 5, 21)]:
        dense, cached = tile_schedule(range(4), a, b), tile_schedule(tiles, a, b)
        assert (dense, cached) == (21, want)
        print(f"  {tiles} with stage times ({a},{b}) finishes in {dense} -> {cached}.")
    masks = [(1, 1), (1, 0)]
    pixels = (0, 2)
    encoded = { (pixels, m): F(dot(pixels, m), sum(m)) for m in masks }
    assert list(encoded.values()) == [1, 0]
    print("  Identical pixels with different masks give encoder values 1 and 0.")
    return ledger


def stream_k():
    for s in range(1, 17):
        for m in range(1, 3*s+1):
            w = ceildiv(m, s)
            r = m%s
            for k in range(1, 18):
                cuts = [j*m*k//s for j in range(s+1)]
                lengths = [hi-lo for lo, hi in zip(cuts, cuts[1:])]
                sk = max(lengths)
                dp = ceildiv(m, s)*k
                assert sum(lengths) == m*k and sk-min(lengths) <= 1
                assert sk == ceildiv(m*k, s) and dp-sk == ((s*w-m)*k)//s
                assert (dp > sk) == (r != 0 and k >= ceildiv(s, s-r))
                interior = {x for x in cuts if x%k}
                splits = {x//k for x in interior}
                # Each nonempty worker interval touches these whole or
                # partial tiles. Every partial beyond the first needs a merge.
                partials = sum((hi-1)//k-lo//k+1 for lo, hi in zip(cuts, cuts[1:]) if hi > lo)
                assert partials-m == len(interior)
                if (s, m, k) == (8, 1, 8):
                    assert (len(splits), partials-m) == (1, 7)
                assert len(splits) <= min(m, s-1)
                if m == s-1 and k == s:
                    assert len(splits) == m
                if not r or k == 1:
                    assert not splits and dp == sk
                for p in range(1, min(k, 5)+1):
                    u, v = ceildiv(m*p, s), ceildiv(k, p)
                    assert s*u*v-m*k == (s*u-m*p)*v+m*(p*v-k)
    first = [2*k-ceildiv(7*k, 4) for k in (3, 4)]
    assert first == [0, 1]
    print("  At S=4, M=7, K=3 ties and K=4 saves one step. Split tiles <= min(M,S-1).")
    for name, s, want in [('H100', 132, F(133, 264)), ('RTX 3090', 82, F(83, 164)), ('MI50', 60, F(61, 120))]:
        def efficiency(m):
            return F(m, s*ceildiv(m, s))
        assert min(map(efficiency, range(1, s+1))) == F(1, s)
        assert min(map(efficiency, range(s, 6*s+1))) == efficiency(s+1) == want
        print(f"  {name} worst DP efficiency for M >= S is {want} = {float(want):.2%}.")
    # Two length-3 tiles, split in two. Exhibit a feasible schedule and
    # certify its optimality by total work over three workers.
    workers = ((2,), (2,), (1, 1))
    unpadded = max(map(sum, workers))
    padded = ceildiv(2*2, 3)*ceildiv(3, 2)
    assert sum(map(sum, workers)) == 6 and unpadded == ceildiv(6, 3) == 2 and padded == 4
    dp, sk = ceildiv(3, 2)*4, ceildiv(3*4, 2)
    assert [dp-(sk+c) for c in (1, 2, 3)] == [1, 0, -1]
    print(f"  Unpadded/padded Split-K {unpadded}/{padded} steps. Fixup costs 1/2/3 give win/tie/loss.")


def buffer_starts(d, latency, compute, n):
    ready = [latency]*d
    finish, starts = 0, []
    for i in range(n):
        start = max(finish, ready[i%d])
        starts.append(start)
        finish = start+compute
        ready[i%d] = finish+latency
    return starts


def microarchitecture():
    title(3, "Stream-K waves and circular-buffer occupancy (20A–B)")
    stream_k()
    for latency, compute in product(range(12), range(1, 8)):
        threshold = 1+ceildiv(latency, compute)
        for d in range(1, max(8, threshold)+2):
            starts = buffer_starts(d, latency, compute, 3*d+1)
            stall = max(0, latency-(d-1)*compute)
            assert starts == [latency+i*compute+(i//d)*stall for i in range(len(starts))]
            mean = F(starts[-1]-starts[0], len(starts)-1)
            assert mean == max(compute, F(latency+compute, d))
            assert (mean == compute) == (d >= threshold)
    starts = buffer_starts(2, 10, 2, 7)
    mean = F(starts[6]-starts[0], 6)
    assert starts[:6] == [10, 12, 22, 24, 34, 36] and mean == 6
    print(f"  Buffer starts {starts[:6]}, mean {mean} cycles/tile. Zero stalls at d >= 1+ceil(L/c).")
    capacity, base, stage, limit, latency, compute = 100, 0, 16, 2, 9, 4
    independent, shared, residents = [], [], []
    for d in range(1, 1+capacity//stage):
        ctas = min(limit, capacity//(base+d*stage))
        for j in range(1, limit+2):
            assert (ctas >= j) == (j <= limit and j*(base+d*stage) <= capacity)
        period = max(compute, F(latency+compute, d))
        residents.append(ctas)
        independent.append(F(ctas, period))
        shared.append(min(F(1, compute), F(ctas*d, latency+compute)))
    assert residents[2:4] == [2, 1] and independent[2:4] == [F(6, 13), F(1, 4)]
    assert independent.count(max(independent)) == 1 and max(independent) == independent[2]
    assert shared[2:4] == [F(1, 4)]*2
    print(f"  Depth 3 -> 4 gives 2 -> 1 resident CTAs, independent rates {independent[2]} -> {independent[3]}, shared MMA {shared[2]} = {shared[3]}.")
    return capacity*1024, (base+3*stage)*1024, residents[2]


def solve(matrix, rhs):
    """Exact Gauss–Jordan elimination with one or more right-hand columns."""
    n = len(matrix)
    rows = [list(map(F, a+b)) for a, b in zip(matrix, rhs, strict=True)]
    for j in range(n):
        p = next(i for i in range(j, n) if rows[i][j])
        rows[j], rows[p] = rows[p], rows[j]
        rows[j] = [x/rows[j][j] for x in rows[j]]
        for i in range(n):
            if i != j and rows[i][j]:
                c = rows[i][j]
                rows[i] = [x-c*y for x, y in zip(rows[i], rows[j])]
    return [row[n:] for row in rows]


def lattice_moments():
    # Reflect the second half of each D4 sector about 1/2. Integrate
    # a^p u^q with u=a on the first half and a=1-u on the second.
    def integral(p, q):
        def monomial(k):
            return F(1, 2**(k+1)*(k+1))
        return monomial(p+q)+sum((-1)**j*math.comb(p, j)*monomial(j+q) for j in range(p+1))
    v = 64*integral(0, 3)
    moment = 64*(integral(2, 3)+integral(0, 5))
    assert (v, moment) == (2, F(13, 15))
    d4_coeff = moment/(4*v)
    assert d4_coeff == F(13, 120)  # G = coeff/sqrt(V)

    # Uniform simplex moment from barycentric second moments:
    # E|X|^2 = (trace(Gram) + sum(Gram))/((d+1)(d+2)), vertex 0 omitted.
    def mean_square(gram):
        d = len(gram)
        return (sum(gram[i][i] for i in range(d))+sum(map(sum, gram)))/((d+1)*(d+2))
    a2_ms = mean_square([[F(1, 3), F(1, 6)], [F(1, 6), F(1, 3)]])
    assert a2_ms == F(5, 36)  # six origin triangles, hexagon area sqrt(3)/2

    # E8 fundamental alcove vertices are the fundamental weights divided
    # by the highest-root marks. The dual weights have inverse Cartan Gram.
    edges = {(0, 2), (2, 3), (1, 3), (3, 4), (4, 5), (5, 6), (6, 7)}
    cartan = [[2 if i == j else -int((min(i, j), max(i, j)) in edges)
               for j in range(8)] for i in range(8)]
    marks = [2, 3, 4, 6, 5, 4, 3, 2]
    assert [dot(row, marks) for row in cartan] == [0]*7+[1]
    identity = [[int(i == j) for j in range(8)] for i in range(8)]
    inverse = solve(cartan, identity)
    assert [[dot(row, col) for col in zip(*inverse)] for row in cartan] == identity
    e8_ms = mean_square([[inverse[i][j]/(marks[i]*marks[j]) for j in range(8)] for i in range(8)])
    assert e8_ms == F(929, 1620)
    e8 = e8_ms/8  # covolume one
    assert e8 == F(929, 12960)
    gains = [100*(1-12*g) for g in (a2_ms/math.sqrt(3), d4_coeff/math.sqrt(2), e8)]
    bits = math.log2(1/(12*e8))/2
    assert [round(float(g), 5) for g in gains] == [3.77496, 8.07612, 13.98148]
    assert round(bits, 5) == .10864
    print(f"  D4 24-cell V={v}, I={moment}. Normalized moments A2=5/(36 sqrt(3)), D4=13/(120 sqrt(2)), E8={e8}.")
    print(f"  Cubic MSE reductions A2 {gains[0]:.5f}%, D4 {gains[1]:.5f}%, E8 {float(gains[2]):.5f}%. E8 {bits:.5f} bits/dim.")


def dn_nearest(x):
    y = [round(t) for t in x]
    if sum(y)%2:
        i = max(range(len(x)), key=lambda j: abs(x[j]-y[j]))
        y[i] += 1 if x[i] >= y[i] else -1
    return y


def e8_nearest(x):
    a = dn_nearest(x)
    b = [t+.5 for t in dn_nearest([s-.5 for s in x])]
    return min((a, b), key=lambda y: squared(x, y))


def exhaustive_distance(x, shifts):
    # Zero is feasible. Enumerate all parity-valid coset points inside
    # that radius, pruning a partial coordinate sum only above the best.
    best = dot(x, x)
    for shift in shifts:
        def visit(i, parity, dist):
            nonlocal best
            if i == len(x):
                if parity == 0:
                    best = min(best, dist)
                return
            center = x[i]-shift
            r = math.sqrt(best-dist)
            for t in range(math.ceil(center-r), math.floor(center+r)+1):
                total = dist+(center-t)**2
                if total <= best:
                    visit(i+1, (parity+t)%2, total)
        visit(0, 0, 0)
    return best


def decoder_checks():
    rng = random.Random(2003)
    for dim, shifts, decoder in [(4, (0,), dn_nearest), (8, (0, .5), e8_nearest)]:
        points = [[0]*dim, [.5]*dim, [1]+[0]*(dim-1), [.25]*dim]
        points.extend([rng.randint(-12, 12)/8 for _ in range(dim)] for _ in range(80))
        for x in points:
            y = decoder(x)
            shift = y[0]%1
            assert shift in shifts and all(t%1 == shift for t in y)
            assert sum(t-shift for t in y)%2 == 0
            assert squared(x, y) == exhaustive_distance(x, shifts)
    print("  D4 and E8 nearest-point distances agree with exhaustive search on 168 dyadic inputs, including ties.")


def finite_gaussian():
    """Paired held-out Gaussian distortion at exactly two bits per coordinate."""
    # A translated 4x Voronoi cell selects one D4 point per 4D4 coset.
    center = (1/8, 2/8, 3/8, 4/8)
    book = []
    for point in product(range(-4, 5), repeat=4):
        if sum(point)%2:
            continue
        delta = tuple(x-c for x, c in zip(point, center))
        radii = sorted(map(abs, delta))
        if sum(radii[-2:]) <= 4:
            book.append(delta)
    assert len(book) == 4**4

    def shaped_d4(x):
        a, b, c, d = x
        return min((a-i)**2+(b-j)**2+(c-k)**2+(d-l)**2 for i, j, k, l in book)

    def box_cost(x, widths, offset):
        # Centered half-open intervals contain exactly 'width' integers
        # per coset. Repair odd parity at the least feasible incremental cost.
        cost, repair, parity = 0., math.inf, 0
        for v, w in zip(x, widths):
            low = math.ceil(-w/2-offset)
            high = low+w-1
            t = v-offset
            n = min(high, max(low, round(t)))
            residual = t-n
            cost += residual*residual
            parity += n
            if n < high:
                repair = min(repair, 1-2*residual)
            if n > low:
                repair = min(repair, 1+2*residual)
        return cost+(repair if parity%2 else 0)

    def scalar(x):
        return sum((v-min(1.5, max(-1.5, round(v+.5)-.5)))**2 for v in x)

    for dim in (4, 8):
        rng = random.Random(2020+dim)
        def sample(n):
            return [tuple(rng.gauss(0, 1) for _ in range(dim)) for _ in range(n)]
        train, test = sample(512), sample(2048)
        if dim == 4:
            widths = (4, 4, 4, 8)
            assert math.prod(widths)//2 == len(book)
            regular, elongated = shaped_d4, lambda x: box_cost(x, widths, .5)
        else:
            cube, widths = (4,)*8, (2, 4, 4, 4, 4, 4, 4, 8)
            assert math.prod(cube) == math.prod(widths) == 4**8
            # Each box has half even parity per coset and two D8 cosets.
            def e8_box(x, shape):
                return min(box_cost(x, shape, -.25), box_cost(x, shape, .25))
            regular, elongated = lambda x: e8_box(x, cube), lambda x: e8_box(x, widths)

        def distortion(data, decoder, scale):
            total = sum(decoder(tuple(v/scale for v in x)) for x in data)
            return total*scale**2/(dim*len(data))
        errors = []
        for decoder in (scalar, regular, elongated):
            scale = min((s/20 for s in range(12, 29, 2)), key=lambda s: distortion(train, decoder, s))
            errors.append(distortion(test, decoder, scale))
        gain, loss = 1-errors[1]/errors[0], errors[2]/errors[0]-1
        assert .02 < gain < .35 and loss > .03
        lattice = 'D4' if dim == 4 else 'E8'
        print(f"  {lattice} at 2 bits/dim on {len(test):,} held-out Gaussian vectors. "
              f"Shaped MSE {gain:.2%} lower than scalar, elongated {loss:.2%} higher.")


def lut_ledger():
    costs = {}
    for b, g in product(range(1, 5), (2, 3, 4)):
        alphabet = tuple(range(1-2**b, 2**b, 2))
        activations = tuple(range(2, g+2))
        table = {p:dot(p, activations) for p in product(alphabet, repeat=g) if p[0] > 0}
        entries = 2**(g*b-1)
        assert len(table) == entries
        for p in product(alphabet, repeat=g):
            value = table[p] if p[0] > 0 else -table[tuple(-v for v in p)]
            assert value == dot(p, activations)
        first = entries//(g-1)+1
        assert entries+first-1 >= (first-1)*g and entries+first < first*g
        costs[b, g] = first, 2*entries
    assert [costs[key] for key in ((2, 4), (4, 4), (4, 2))] == [(43, 256), (10923, 65536), (129, 256)]
    extra = (costs[2, 4][1]//2)//(4-2)+1
    assert extra == 65 and 128+2*(extra-1) == 4*(extra-1) and 128+2*extra < 4*extra
    assert costs[1, 4][1]//2 == 8
    for (b, g) in ((2, 4), (4, 4), (4, 2)):
        first, size = costs[b, g]
        print(f"  LUT b={b}, g={g} first wins at {first:,} rows and uses {size:,} B.")
    print(f"  Charging the add separately takes {extra} rows for b=2, g=4. T-MAC g=4 uses 8 sign representatives, 16 B.")
    return costs


def lattice_and_lut():
    title(4, "Lattice distortion and LUT-GEMM break-evens (20C–D)")
    lattice_moments()
    decoder_checks()
    finite_gaussian()
    return lut_ledger()


def truth_bit(table, depth, word):
    # Bit 0 is the first token. Truth-table blocks have lengths 1,2,4,...
    mask = (1<<depth)-1
    return (table >> (mask+(word&mask))) & 1


def serial_word(table, k):
    word = 0
    for j in range(k):
        word |= truth_bit(table, j, word)<<j
    return word


def verified_prefix(table, k, guess):
    for j in range(k):
        if ((guess>>j)&1) != truth_bit(table, j, guess):
            return j
    return k


def jacobi_boolean():
    k = 4
    prefix = [k]+[(x&-x).bit_length()-1 for x in range(1, 1<<k)]
    arrivals = [0]*(k+1)
    # Precompute each position's simultaneous output on every old word.
    columns = []
    for j in range(k):
        mask = (1<<j)-1
        columns.append([tuple(((bits>>(old&mask))&1)<<j for old in range(1<<k))
                        for bits in range(1<<(1<<j))])
    for table in range(1<<15):
        target = serial_word(table, k)
        a, b, c, d = (col[(table>>((1<<j)-1)) % len(col)] for j, col in enumerate(columns))
        step = [i|j|l|m for i, j, l, m in zip(a, b, c, d)]
        assert step[target] == target
        for old, new in enumerate(step):
            assert prefix[new^target] >= min(k, 1+prefix[old^target])
            word = old
            passes = 0
            while word != target and passes < k:
                word = step[word]
                passes += 1
            assert word == target
            arrivals[passes] += 1
    assert arrivals == [32768, 131072, 196608, 131072, 32768] and sum(arrivals) == 524288
    word, lengths = (1<<8)-1, []
    for s in range(9):
        assert word == ((1<<(8-s))-1)<<s
        lengths.append((word&-word).bit_length()-1 if word else 8)
        word = (word<<1)&255
    assert lengths == list(range(9))
    print(f"  All {sum(arrivals):,} map/start pairs. First-arrival counts at passes 0..4 are {arrivals}.")
    print(f"  Eight-token copy-chain prefix lengths {lengths}.")

    pools = 0
    for table in range(128):
        target = serial_word(table, 3)
        verified = [verified_prefix(table, 3, w) for w in range(8)]
        # Independent oracle compares token sequences directly against AR.
        ref = [next((j for j in range(3) if (w^target)&(1<<j)), 3) for w in range(8)]
        assert verified == ref
        if table == 0:
            point_prefix2 = [min(n, 2) for n in verified[:4]]
        for pool in combinations(range(8), 3):
            chosen = max(pool, key=verified.__getitem__)
            n = verified[chosen]
            assert n == max(ref[w] for w in pool)
            if n < 3:
                assert truth_bit(table, n, chosen) == (target>>n)&1
            pools += 1
    assert pools == 7168
    print(f"  Longest verified n-gram equals the serial LCP across {pools:,} pools.")
    return point_prefix2, prefix


def frozen_gumbels():
    rng = random.Random(21)
    k, vocab = 4, 3
    mismatches = 0
    for _ in range(2000):
        noise = [[-math.log(-math.log(max(2.0**-53, rng.random()))) for _ in range(vocab)] for _ in range(k)]
        def choose(prefix):
            state = 0
            for t in prefix:
                state = (2*state+t+1)%vocab
            # Logits of positive weights (1,2,3) permuted by the prefix.
            j = len(prefix)
            return max(range(vocab), key=lambda x: math.log(1+(state+x)%vocab)+noise[j][x])
        serial = []
        for j in range(k):
            serial.append(choose(serial))
        window = [rng.randrange(vocab) for _ in range(k)]
        for s in range(1, k+1):
            window = [choose(window[:j]) for j in range(k)]
            assert window[:s] == serial[:s]
        mismatches += window != serial
    assert mismatches == 0
    print(f"  Frozen position-wise Gumbels gave {mismatches} pathwise mismatches in 2,000 arrays.")


def fresh_laws(copy):
    first = [F(3, 4), F(1, 4)]
    def conditional(a, b):
        return copy if a == b else 1-copy
    pairs = list(product(range(2), repeat=2))
    ar = [first[a]*conditional(a, b) for a, b in pairs]
    trans = [[first[a]*conditional(old_a, b) for a, b in pairs] for old_a, _ in pairs]
    assert all(sum(row) == 1 for row in trans)
    fresh = [dot(trans[0], col) for col in zip(*trans)]
    return ar, trans, fresh


def law_text(row):
    return '('+', '.join(map(str, row))+')'


def jacobi_and_sampling():
    title(5, "Jacobi fixation, lookahead pools and fresh noise (21A)")
    lengths = jacobi_boolean()
    frozen_gumbels()
    ar, trans, fresh = fresh_laws(F(1))
    capped = [sum(trans[0][i]*(int(y == 0) if i == 0 else trans[i][y]) for i in range(4))
              for y in range(4)]
    assert ar == [F(3, 4), 0, 0, F(1, 4)] and fresh == [F(n, 16) for n in (9, 3, 3, 1)]
    assert capped == [F(n, 16) for n in (12, 3, 0, 1)]
    # Stop on consecutive equal windows. Remove self-loops from the
    # transient kernel and solve all four absorption laws independently.
    matrix = [[F(1) if i == j else -trans[i][j] for j in range(4)] for i in range(4)]
    rhs = [[trans[i][i]*int(i == j) for j in range(4)] for i in range(4)]
    absorb = solve(matrix, rhs)
    assert all(sum(row) == 1 for row in absorb)
    assert absorb[0] == [F(147, 151), 0, 0, F(4, 151)]
    print(f"  State order 00,01,10,11. AR {law_text(ar)}, fresh pass 2 {law_text(fresh)}.")
    print(f"  Capped stop {law_text(capped)}, uncapped first repeat {law_text(absorb[0])}.")
    ar, _, fresh = fresh_laws(F(3, 4))
    assert ar == [F(n, 16) for n in (9, 3, 1, 3)] and fresh == [F(n, 32) for n in (15, 9, 5, 3)]
    print(f"  With positive conditionals, AR gives {law_text(ar)}, fresh pass 2 gives {law_text(fresh)}.")
    return lengths


def seq_residual(p, drafts):
    r, accepted = list(p), []
    for q in drafts:
        reach = sum(r)
        offers = [reach*v for v in q]
        a = [min(x, y) for x, y in zip(r, offers)]
        new = [max(0, x-y) for x, y in zip(r, offers)]
        assert all(u+v == x for u, v, x in zip(a, new, r))
        accepted.append(a)
        r = new
    assert [v+sum(col) for v, col in zip(r, zip(*accepted))] == list(p)
    return accepted, r


def branch_law(p, drafts, tuples):
    # Enumerate the verifier's conditional accept/reject decisions given
    # the actual draft tuple. Each test is supplied its nominal marginal.
    out = [F(0)]*len(p)
    matched = F(0)
    for tokens, mass in tuples:
        target = list(p)
        for token, q in zip(tokens, drafts, strict=True):
            if not mass:
                break
            take = min(F(1), target[token]/q[token])
            out[token] += mass*take
            matched += mass*take
            mass *= 1-take
            if mass:
                rem = [max(0, a-b) for a, b in zip(target, q)]
                target = [v/sum(rem) for v in rem]
        for i in range(len(p)):
            out[i] += mass*target[i]
    assert sum(out) == 1
    return out, matched


def iid_coverage(p, q, m):
    r, h = list(p), F(0)
    for _ in range(m):
        h += sum(r)
        r = [max(0, x-h*y) for x, y in zip(p, q)]
    return r


def draft_capacities(drafts):
    # Integer weights. Tuple nodes with identical incident tokens can
    # share a sink edge because membership is constant on each such class.
    n = len(drafts[0])
    caps = [0]*(1<<n)
    for t in product(range(n), repeat=len(drafts)):
        mass = math.prod(q[x] for q, x in zip(drafts, t))
        mask = 0
        for x in t:
            mask |= 1<<x
        caps[mask] += mass
    assert sum(caps) == math.prod(map(sum, drafts))
    return caps


def membership_flow(p, caps):
    n, rows, cols = len(p), sum(p), sum(caps)
    total = math.lcm(rows, cols)
    sink = 1+n+len(caps)
    graph = [[] for _ in range(sink+1)]
    cap = [[0]*(sink+1) for _ in graph]
    def edge(i, j, c):
        if c:
            graph[i].append(j)
            graph[j].append(i)
            cap[i][j] = c
    for j, x in enumerate(p):
        edge(0, 1+j, x*(total//rows))
    for mask, v in enumerate(caps):
        if v:
            node = 1+n+mask
            edge(node, sink, v*(total//cols))
            for j in range(n):
                if mask&(1<<j):
                    edge(1+j, node, total+1)
    flow = 0
    while True:
        parent = [-1]*len(graph)
        parent[0] = 0
        queue = deque([0])
        while queue and parent[sink] < 0:
            i = queue.popleft()
            for j in graph[i]:
                if cap[i][j] and parent[j] < 0:
                    parent[j] = i
                    queue.append(j)
        if parent[sink] < 0:
            return F(flow, total)
        amount, j = total, sink
        while j:
            i = parent[j]
            amount, j = min(amount, cap[i][j]), i
        flow += amount
        j = sink
        while j:
            i = parent[j]
            cap[i][j] -= amount
            cap[j][i] += amount
            j = i


def subset_optimum(p, drafts):
    # Enumerate complement cuts H. A tuple lies wholly in H with
    # probability prod_j q_j(H); that mass can match at most p(H).
    n, den_p, den_q = len(p), sum(p), math.prod(map(sum, drafts))
    def counts(law, mask):
        return sum(v for j, v in enumerate(law) if mask&(1<<j))
    worst = max(den_p*math.prod(counts(q, h) for q in drafts)-den_q*counts(p, h)
                for h in range(1<<n))
    return 1-F(worst, den_p*den_q)


def singleton_bound(p, drafts):
    return sum(min(F(x, sum(p)), 1-math.prod(1-F(q[i], sum(q)) for q in drafts))
               for i, x in enumerate(p))


def probabilities(counts):
    return tuple(F(x, sum(counts)) for x in counts)


def rational_grids():
    # Reuse only the tuple-side capacities across distinct target laws.
    checked = []
    for den, m, iid in [(3, 2, False), (2, 3, False)]+[(4, m, True) for m in range(1, 5)]:
        laws = [(i, j, den-i-j) for i in range(den+1) for j in range(den+1-i)]
        probs = {v:probabilities(v) for v in laws}
        combinations_q = ((q,)*m for q in laws) if iid else product(laws, repeat=m)
        cases = strict = loose = 0
        for drafts in combinations_q:
            caps = draft_capacities(drafts)
            qs = [probs[q] for q in drafts]
            for p in laws:
                ot = membership_flow(p, caps)
                assert ot == subset_optimum(p, drafts)
                _, r = seq_residual(probs[p], qs)
                seq = 1-sum(r)
                upper = singleton_bound(p, drafts)
                assert seq <= ot <= upper
                if iid:
                    assert r == iid_coverage(probs[p], qs[0], m)
                cases += 1
                strict += seq < ot
                loose += ot < upper
        checked.append((cases, strict, loose))
    hetero = tuple(map(sum, zip(*checked[:2])))
    iid_cases = sum(x[0] for x in checked[2:])
    assert hetero == (2296, 417, 102) and iid_cases == 900
    print(f"  Integer max flow equals the minimum subset cut on {hetero[0]:,} heterogeneous and {iid_cases} i.i.d. grid cases.")
    print(f"  On the heterogeneous grid, OT exceeds sequential in {hetero[1]} cases and the singleton bound exceeds OT in {hetero[2]}.")


def transport_witnesses():
    p, q = probabilities((2, 1, 1)), probabilities((1, 0, 3))
    for second in (q, p, probabilities((1, 2, 0))):
        independent = [((i, j), x*y) for i, x in enumerate(q) for j, y in enumerate(second) if x*y]
        exact, match = branch_law(p, [q, second], independent)
        _, r = seq_residual(p, [q, second])
        assert tuple(exact) == p and match == 1-sum(r)
    correlated = [((i, i), x) for i, x in enumerate(q) if x]
    wrong, _ = branch_law(p, [q, q], correlated)
    assert wrong == [F(5, 12), F(1, 3), F(1, 4)] and tuple(wrong) != p
    print(f"  Sequential residuals reconstruct p. Repeated correlated draft gives {law_text(wrong)}.")

    p, q = (1, 1), (1, 3)
    single, seq = (1-sum(seq_residual(probabilities(p), [probabilities(q)]*m)[1]) for m in (1, 2))
    ot2, ot3 = (membership_flow(p, draft_capacities([q]*m)) for m in (2, 3))
    assert (single, seq, ot2, ot3) == (F(12, 16), F(13, 16), F(15, 16), 1)
    # Exact arithmetic in Q(sqrt(17)), represented by pairs u+v sqrt(17).
    def mul(x, y):
        a, b = x
        c, d = y
        return a*c+17*b*d, a*d+b*c
    rho = F(7, 8), F(1, 8)
    norm = rho[0]**2-17*rho[1]**2
    beta = F(1, 4)+rho[0]/(2*norm), -rho[1]/(2*norm)
    # 1 < rho < 2 follows from 4 < sqrt(17) < 5. Only token 1
    # can be rejected. All misses fall back to token 0.
    assert 4**2 < 17 < 5**2
    reject = 1-beta[0], -beta[1]
    miss = mul(reject, reject)
    kseq = mul(rho, beta)
    assert kseq == (1-miss[0], -miss[1]) == (F(23, 32), F(1, 32))
    # Each reached test accepts 0 with mass 1/4. Add all-rejected
    # fallback mass and recover exactly the required marginal on 0.
    assert ((1+reject[0])/4+miss[0], reject[1]/4+miss[1]) == (F(1, 2), 0)
    assert single < seq and 32*seq-23 == 3 and 32*ot2-23 == 7 and 3**2 < 17 < 7**2
    approx = float(kseq[0])+float(kseq[1])*math.sqrt(17)
    assert round(approx, 6) == .847597
    print("  Binary single < SpecInfer < K-SEQ < OT gives 12/16 < 13/16 < (23+sqrt(17))/32 < 15/16.")
    print(f"  K-SEQ rounds to {approx:.6f}. OT reaches {ot3} at M=3.")

    # Realize the binary plan and condition on the verifier's block length.
    joint = {}
    for a, b in product(range(2), repeat=2):
        mass = F(q[a]*q[b], sum(q)**2)
        p_zero = F(1, 9) if (a, b) == (1, 1) else F(1)
        for y, prob in enumerate((p_zero, 1-p_zero)):
            key = (y, 1+int(y in (a, b)))
            joint[key] = joint.get(key, 0)+mass*prob
    marg = [sum(v for (y, t), v in joint.items() if y == i) for i in (0, 1)]
    miss_mass = sum(v for (_, t), v in joint.items() if t == 1)
    given = joint[0, 1]/miss_mass
    assert marg == [F(1, 2)]*2 and 1-miss_mass == ot2 and given == 1
    print(f"  P(Y1=0 | tau=1) = {given}, marginal {marg[0]}.")
    p, q = (2, 2, 1), (1, 1, 2)
    single, seq = (1-sum(seq_residual(probabilities(p), [probabilities(q)]*m)[1]) for m in (1, 2))
    ot = membership_flow(p, draft_capacities([q, q]))
    upper = singleton_bound(p, [q, q])
    assert (single, seq, ot, upper) == (F(7, 10), F(17, 20), F(19, 20), 1)
    print(f"  Three-token acceptance is {single} for single, {seq} for SpecInfer, {ot} for OT. Singleton bound {upper}.")


def chain_mean(a, depth):
    return sum(a**j for j in range(depth+1))


def two_paths(a, depth):
    return 1+sum(1-(1-a**j)**2 for j in range(1, depth+1))


def root6(function):
    lo, hi = F(0), F(1)
    assert function(lo) < 0 < function(hi)
    for _ in range(40):
        mid = (lo+hi)/2
        if function(mid) < 0:
            lo = mid
        else:
            hi = mid
    # Exact interval certificate for all six printed decimal places.
    assert round(lo, 6) == round(hi, 6)
    return f"{float((lo+hi)/2):.6f}"


def layout_checks():
    for d, want_path, want_perfect in [(1, '0.500000', '0.618034'), (2, '0.657298', '0.741271'), (4, '0.789161', '0.843002')]:
        for i in range(9):
            a = F(i, 8)
            paths, chain = two_paths(a, d), chain_mean(a, 2*d)
            difference = (chain_mean(a, d)-1)*(1-(1+2*a)*a**d)
            assert (1+a)*(paths-chain) == difference
            # Independent exhaustive distribution of correct-prefix lengths
            # of complete paths, including mistakes after the first miss.
            lengths = [F(0)]*(d+1)
            for guesses in product((0, 1), repeat=d):
                successes = sum(guesses)
                run = next((j for j, x in enumerate(guesses) if not x), d)
                lengths[run] += a**successes*(1-a)**(d-successes)
            assert sum(lengths) == 1
            assert paths == sum((1+max(i, j))*u*v for i, u in enumerate(lengths)
                                for j, v in enumerate(lengths))
        path = root6(lambda a: (1+2*a)*a**d-1)
        perfect = root6(lambda a: chain_mean(a, 2*d)-(d+1))
        assert (path, perfect) == (want_path, want_perfect)
        print(f"  B={2*d} gives two-path crossover {path}, perfect distinct-child depth bound {perfect}.")
    # Same single-draft overlap with the target and draft roles exchanged.
    fair, point = (F(1, 2), F(1, 2)), (F(1), F(0))
    a = sum(map(min, point, fair))
    assert a == sum(map(min, fair, point)) == F(1, 2)
    diverse, identical, chain = two_paths(a, 2), chain_mean(a, 2), chain_mean(a, 4)
    assert (diverse, chain, identical) == (F(35, 16), F(31, 16), F(7, 4))
    assert diverse > chain > identical
    print(f"  At alpha1={a} and B=4, independent paths {diverse} > chain {chain}, identical paths {identical} < chain {chain}.")
    return diverse, chain, identical


def multi_draft():
    title(6, "Multi-draft residuals, optimal transport and row allocation (21B–C)")
    transport_witnesses()
    rational_grids()
    return layout_checks()


def summary(visual, video, sram, lut, lengths, layouts):
    title(7, "End-to-end Tracks 19–21 summary cross-check")
    tokens, groups = visual
    dense, split, payload = video
    frames, remainder = divmod(tokens, groups)
    assert not remainder and frames == 16
    width = payload//(2*2)  # FP16 key and value
    assert groups*dense == tokens*width and groups*split == groups*(width+(frames-1)*22)
    assert (tokens*payload, groups*payload) == (16777216, 1048576)
    print(f"  Sharing {groups:,} groups of {frames} equal pre-RoPE payloads takes {tokens*payload:,} -> {groups*payload:,} B.")
    print(f"  Fixed spatial IDs take {groups*dense:,} -> {groups*split:,} QFN coordinate products per query.")
    capacity, stage_bytes, ctas = sram
    small, large = lut[2, 4][1], lut[4, 4][1]
    assert ctas*(stage_bytes+small) <= capacity < stage_bytes+large
    print(f"  At depth 3, two CTAs with one 256 B table each use {ctas*(stage_bytes+small):,} of {capacity:,} B.")
    print(f"  One CTA with the 4-bit group-four table needs {stage_bytes+large:,} B.")
    # Price actual verified prefixes at B=4 under each target/draft law.
    # Low-order bits are earliest. A constant target uses causal table 0.
    prefix2, prefix4 = lengths
    path_rows = [1+max(u, v) for u, v in product(prefix2, repeat=2)]
    chain_rows = [1+n for n in prefix4]
    same_rows = []
    for y in range(4):
        # Fair target realized as fixed position-wise choices. Both paths
        # offer 00, so checking the same path twice gives its own LCP.
        table = (y&1) | (6 if y&2 else 0)
        assert serial_word(table, 2) == y
        same_rows.append(1+verified_prefix(table, 2, 0))
    measured = tuple(F(sum(v), len(v)) for v in (path_rows, chain_rows, same_rows))
    assert measured == layouts
    print(f"  Exhaustive lookahead reproduces the four-row layout means {measured[0]}, {measured[1]}, {measured[2]}.")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN visual attention, microarchitecture and parallel decoding | synthetic witnesses | logical costs")
    visual = visual_merging()
    video = video_and_pipeline()
    sram = microarchitecture()
    lut = lattice_and_lut()
    lengths = jacobi_and_sampling()
    layouts = multi_draft()
    summary(visual, video, sram, lut, lengths, layouts)
    print("\nPASS  All seven sections verified.")


if __name__ == "__main__":
    main()
