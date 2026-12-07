"""Deterministic CPU verification of QFN Batch 16, Tracks 44–46. Python 3.10+.

Track 44 uses the rotated periodic Track 41 fixture in its orthonormal frame.
Its geometry and dense attention use binary64. Replay counts and the full-width
FLOP ledger are integers. Decode horizons use the report's fixed cost inputs.
Track 45 uses rational certificates for frequency cutoffs and spectral tails.
Track 46 uses rational exponentials on finite grids and a periodic two-axis
gapped spectrum. Repeated tile contents share geometry. Every prefix is tested.
"""

import math
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product


D, K, HEADS = 256, 16, 12
LENGTHS = (256, 1024, 4096, 16384)
TOL = F(1, 1000)


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def power2(x):
    x = F(x)
    assert x.denominator == 1
    return F(2)**x.numerator


def hyperbolic(exp_radius):
    """cosh and sinh from exp(radius), exact for rational endpoint weights."""
    return (exp_radius + 1/exp_radius)/2, (exp_radius - 1/exp_radius)/2


# Track 44. Types 2j and 2j+1 are +e_j and -e_j in the rank-16 frame.
# Type 32 is orthogonal to the frame. Its residual direction is that of head 0.
def needle_prefill(n):
    needle = 2*K
    length = math.log(n-1)
    tokens = [needle if i == 513 else i % (2*K) for i in range(n)]
    p = [tuple((1 if (j+h) % 3 else -1)/1024 for j in range(K)) for h in range(HEADS)]
    normals = [tuple((1 if (j+h) % 5 else -1)/4 for j in range(K)) for h in range(HEADS)]
    logits = [tuple((1 if i % 2 == 0 else -1)*q[i//2] for i in range(needle))
              + (length*dot(r, normals[0]),) for q, r in zip(p, normals)]
    values = [(1 if i % 2 == 0 else -1)/40 for i in range(needle+1)]
    weights = [[math.exp(z) for z in row] for row in logits]
    cache = {}

    def summary(counts):
        signature = tuple(sorted(counts.items()))
        if signature in cache:
            return cache[signature]
        size = sum(counts.values())
        mu = [(counts[2*j]-counts[2*j+1])/size for j in range(K)]
        rem = length*counts[needle]/size
        radius = max(abs((length if i == needle else 0)-rem) for i in counts)
        deviations = [[(int(i//2 == j)*(1 if i % 2 == 0 else -1))-mu[j]
                       for j in range(K)] for i in counts]
        ball = max(math.sqrt(dot(x, x)) for x in deviations)
        box = [max(map(abs, col)) for col in zip(*deviations)]
        mean = sum(c*values[i] for i, c in counts.items())/size
        spread = max(abs(values[i]-mean) for i in counts)
        ok, estimates = True, []
        for q, row in zip(p, logits):
            center = sum(c*row[i] for i, c in counts.items())/size
            support = max(abs(row[i]-center) for i in counts)
            guard = min(math.sqrt(dot(q, q))*ball, dot(tuple(map(abs, q)), box)) + radius
            assert support <= guard + 1e-13

            def budget(r):
                return math.sinh(r/2)**2/20 + spread*math.sinh(r)

            # The full Track 41 guard lies between exact support and the split
            # upper bound. Agreement proves its decision even at a two-ID tie.
            gate = budget(guard) <= 1e-3 - 1e-10
            assert gate == (budget(support) <= 1e-3 - 1e-10)
            ok &= gate
            mass = size*math.exp(center)*(1+math.sinh(guard/2)**2)
            estimates.append((mass, mass*mean))
        cache[signature] = ok, estimates
        return ok, estimates

    nodes = [None]
    flagged = []
    memberships = visits = exact_visits = replays = replay_pairs = peeled_replays = 0
    dense_z, dense_a = [0.0]*HEADS, [0.0]*HEADS
    for end, token in enumerate(tokens, 1):
        size = end & -end
        start = end-size
        counts = Counter(tokens[start:end])
        unpeeled, estimates = summary(counts)
        core_ok = unpeeled
        mean_residual = length*counts[needle]/size

        def residual_score(i):
            return abs((length if i == needle else 0)-mean_residual)

        take = max(map(residual_score, counts)) > 1
        if take:
            # Rank IDs by measured score, breaking ties toward the later ID.
            out = max(range(start, end), key=lambda j: (residual_score(tokens[j]), j))
            kind = tokens[out]
            counts[kind] -= 1
            if not counts[kind]:
                del counts[kind]
            assert out == 513 and sum(counts.values()) == size-1
            core_ok, core = summary(counts)
            estimates = [(z+w[kind], a+w[kind]*values[kind])
                         for (z, a), w in zip(core, weights)]
            flagged.append(size)
        nodes.append((unpeeled, core_ok, take, estimates))
        memberships += size
        stop = end
        old_ok = new_ok = True
        zhat, ahat = [0.0]*HEADS, [0.0]*HEADS
        while stop:
            old, new, exact, block = nodes[stop]
            old_ok &= old
            new_ok &= new
            visits += HEADS
            exact_visits += HEADS*exact
            for h, (z, a) in enumerate(block):
                zhat[h] += z
                ahat[h] += a
            stop -= stop & -stop
        assert old_ok == (end <= 513)
        replays += not old_ok
        replay_pairs += HEADS*end*(not old_ok)
        peeled_replays += not new_ok
        for h, w in enumerate(weights):
            dense_z[h] += w[token]
            dense_a[h] += w[token]*values[token]
            assert abs(ahat[h]/zhat[h] - dense_a[h]/dense_z[h]) < 1e-3

    depth = n.bit_length()-1
    assert (memberships, visits) == (n+n*depth//2, HEADS*(1+n*depth//2))
    assert exact_visits == HEADS*replays
    build = n*(4*D*K+D) + memberships*(16*D+8*K+32)
    prep = HEADS*n*(4*D*K+6*D+3*K+10)
    base = build + prep + visits*(8*D+6*K+256)
    replay = replay_pairs*(4*D+35) + HEADS*replays*(2*D+3)
    rebuild = sum(4*D*b + (b-1)*(16*D+8*K+32) for b in flagged)
    dense = HEADS*n*(2*D+3) + HEADS*n*(n+1)//2*(4*D+35)
    return (replays, peeled_replays, len(flagged), sum(b-1 for b in flagged),
            dense, base+replay, base+rebuild+exact_visits*(4*D+36))


def peel_checks():
    expected = (
        (511, 0, 9, 1525, 6675486720, 5408467640, 426147824),
        (3583, 0, 11, 7667, 106653769728, 106756821688, 1867726512),
        (15871, 0, 13, 32241, 1705844244480, 1711833772728, 8040258928),
    )
    print("      N   replay old → new   nodes   core IDs     peeled FLOPs   dense/peel   old/peel")
    for n, want, ratios in zip(LENGTHS[1:], expected, ((1566, 1269), (5710, 5716), (21216, 21291))):
        result = needle_prefill(n)
        assert result == want
        old, new, flags, ids, dense, unpeeled, peeled = result
        d, u = F(dense, peeled), F(unpeeled, peeled)
        assert (round(100*d), round(100*u)) == ratios
        print(f"  {n:5,}   {old:7,} → {new:<3}   {flags:4}   {ids:8,}   {peeled:14,}   "
              f"{float(d):8.2f}×   {float(u):7.2f}×")

    keys = (0, 0, 3)
    old = F(sum(keys), len(keys))
    core = keys[:2]
    assert old == 1 and sum(k-old for k in core) == -2
    # Monotonicity makes each exp(k) strictly smaller than exp(old).
    assert all(k < old for k in core)
    center = F(sum(core), len(core))
    assert center == 0 and all(k == center for k in core)
    for m in range(5):
        dim = m+1
        # Rescale the unit query and all orthogonal needles reciprocally.
        keys = [(0,)*dim]*dim + [tuple(4*int(i == j) for i in range(dim)) for j in range(dim)]
        for size in range(m+1):
            for peeled in combinations(range(2*dim), size):
                logits = [dot((1,)*dim, k) for i, k in enumerate(keys) if i not in peeled]
                center = F(sum(logits), len(logits))
                assert set(logits) == {0, 4} and max(abs(z-center) for z in logits) >= 2
    # Lower bound (cosh(2)-1)/2 by its first two positive series terms.
    assert (F(2**2, 2) + F(2**4, 24))/2 > 1
    print("  Stale (0,0,3) floor 2e > 2. Every peel of ≤ m IDs leaves radius ≥ 2 (m=0..4).")


def dipole_checks():
    keys = ((1, 2), (-1, 1), (2, -1), (-2, -2))
    fit = [2*x for x, _ in keys]  # Q=(1,0), W=2
    mixed = [sum(k[0]*k[j] for k in keys) for j in range(2)]
    for base, u, residual in product((F(65, 64), F(17, 16)), ((0, 0), (0, 1), (1, -1)),
                                     ((0,)*4, (1, -2, 0, 1))):
        # t_j = s_j log(base). Compare constant and log coefficients separately.
        s = [dot(u, k) for k in keys]
        rho = max(map(abs, s))  # radius in units of log(base)
        weights = [base**i for i in s]
        values = [3+g+e for g, e in zip(fit, residual)]
        correction = 2*dot(mixed, u)
        assert sum(fit) == sum(residual) == sum(s) == 0
        assert correction == dot(s, fit)
        centered = dot(weights, [v-3 for v in values])
        fitted_tail = dot([w-1 for w in weights], fit)
        residual_tail = dot([w-1 for w in weights], residual)
        assert (centered, 0) == (fitted_tail+residual_tail, correction-dot(s, fit))
        # Rigorous endpoints for log(b) from the positive atanh series.
        y = (base-1)/(base+1)
        lo = 2*(y+y**3/3)
        hi = lo + 2*y**5/(5*(1-y*y))
        _, sinh = hyperbolic(base**rho)
        for log_b in (lo, hi):  # both sides of the absolute-value bound are affine
            rem = base**rho - 1 - rho*log_b
            assert 0 <= rem <= base**rho*(rho*log_b)**2/2
            assert all(0 <= w-1-i*log_b <= rem for i, w in zip(s, weights))
            bound = len(s)*(max(map(abs, fit))*rem/2 + max(map(abs, residual))*sinh)
            assert abs(centered-correction*log_b) <= bound
            if rho:
                assert rem/2 < sinh

    x, v = (-1, 0, 1), (F(1, 4), F(-1, 2), F(1, 4))
    slope = dot(x, v)/dot(x, x)
    assert sum(v) == slope == 0
    # At u=log(65/64) all terms of both local gates are rational.
    cosh, sinh = hyperbolic(F(65, 64))
    mass_error = (max(v)-min(v))*(cosh-1)/2
    mono = mass_error + max(map(abs, v))*sinh
    dip = mass_error + max(abs(y-slope*t) for t, y in zip(x, v))*sinh
    assert mono == dip > TOL and dot([F(65, 64)**i for i in x], v) == (cosh-1)/2
    print("  Dipole WMu verified. Per-token fitted and residual budgets use (exp(r)−1−r)/2 and sinh(r).")
    print("  Orthogonal values have zero slope and 0% replay savings.")


def carry_checks():
    for n in (0, 1, 7, 255, 1000, 4095, 4096, 16384, 65536):
        roots = [1 << j for j in reversed(range(n.bit_length())) if (n >> j) & 1]
        merges = 0
        for horizon in range(129):
            t = n+horizon
            if horizon:
                block, carries = 1, 0
                while roots and roots[-1] == block:
                    block += roots.pop()
                    carries += 1
                roots.append(block)
                assert carries == (t & -t).bit_length()-1
                merges += carries
                assert merges < horizon+t.bit_length()-1
            assert sum(roots) == t and len(roots) == t.bit_count()
            assert merges == horizon+n.bit_count()-t.bit_count()
            if n in (4096, 16384, 65536) and horizon == 32:
                assert merges == 31

    horizons = []
    for build, dense, step in ((19204, 3202, 310), (83392, 12405, 318),
                               (334053, 51070, 322), (85688, 12078, 296)):
        first = build//(dense-step)+1
        assert (first-1)*(dense-step) <= build < first*(dense-step)
        horizons.append(first)
    assert horizons == [7, 7, 7, 8]
    print("  Carries = T + popcount(N) − popcount(N+T). Cold crossover 7/7/7 tokens")
    print("  at 4K/16K/65K and 8 tokens for the historical 16K cost model.")


# Track 45. Logits in units of log(2) turn exp(dot) into a rational weight.
def split_checks():
    q = tuple((3*i % 7)-3 for i in range(D))
    keys = [tuple((i*j % 5)-2 for i in range(D)) for j in range(1, 5)]
    a = [power2(dot(q[64:], k[64:])) for k in keys]
    b = [power2(dot(q[:64], k[:64])) for k in keys]
    w = [power2(dot(q, k)) for k in keys]
    assert len(q[64:]) == 192 and len(q[:64]) == 64
    assert w == [x*y for x, y in zip(a, b)] and sum(w) != sum(a)*sum(b)
    e, f = F(3, 5), F(5, 13)
    low, high = (1-e)*(1-f), (1+e)*(1+f)
    v = (-3, 2, 7, 1)
    truth = dot(w, v)/sum(w)
    for signs in product(product((-1, 1), repeat=2), repeat=len(keys)):
        approx = []
        for x, y, exact, (s, t) in zip(a, b, w, signs):
            estimate = (x*(1+s*e))*(y*(1+t*f))
            err = abs(estimate/exact-1)
            assert err <= e+f+e*f and (err == e+f+e*f) == (s == t == 1)
            approx.append(estimate)
        err = abs(dot(approx, v)/sum(approx)-truth)/(max(v)-min(v))
        # err ≤ (sqrt(high)-sqrt(low))/(sqrt(high)+sqrt(low)).
        assert err < 1 and low*(1+err)**2 <= high*(1-err)**2
    assert high/low == 9
    tau = F(3-1, 3+1)
    assert high/(3*low+high)-F(1, 4) == tau  # two-key attainment
    print("  NoPE-192 × RoPE-64 | sharp relative error ε₁+ε₂+ε₁ε₂, normalized bound attained at τ=1/2.")


def band_checks():
    eta = F(1, 10)
    # eta ≤ 2 asin(eta/2) ≤ eta/(1-(eta/2)^2), by integrating the derivative.
    alpha_lo, alpha_hi = eta, eta/(1-(eta/2)**2)
    # On the failing side the first sampled angle above alpha is at most
    # alpha+1 < pi (step ≤ 1). Thus an actual token also exceeds eta.
    assert alpha_hi+1 < 3
    print("  Quasi-static pairs at η=0.10       L=64     L=512    L=4096")
    for base, expected in ((10**4, [12, 4, 0]), (10**7, [20, 16, 12])):
        counts = []
        for length in (64, 512, 4096):
            half = F(length-1, 2)
            passed = []
            for t in range(32):
                phase32 = half**32 / base**t
                slow = phase32 <= alpha_lo**32
                assert slow or phase32 > alpha_hi**32
                # Enumerate the sampled positions independently of the interval cutoff.
                step = base**(-t/32)
                h = float(half)
                sampled = max(abs(2*math.sin((j-h)*step/2)) for j in range(length))
                assert (sampled <= .10) == slow
                passed.append(slow)
            assert passed == sorted(passed)
            counts.append(sum(passed))
        assert counts == expected
        print(f"  {base:>10,}                       {counts[0]:4}      {counts[1]:4}      {counts[2]:4}")
    for t in range(24):
        # Positive frequencies agree iff their 32nd powers agree.
        assert 10**32 * F(10000)**(-t-8) == F(10000)**(-t)
    print("  Base 10⁴ alias | 10 ω[t+8] = ω[t] for all 24 index pairs.")


def cmul(a, b):
    x, y = a
    u, v = b
    return (x*u-y*v, x*v+y*u)


def determinant(matrix):
    rows = [list(map(F, row)) for row in matrix]
    det = 1
    for i in range(len(rows)):
        j = next((j for j in range(i, len(rows)) if rows[j][i]), None)
        if j is None:
            return 0
        if i != j:
            rows[i], rows[j] = rows[j], rows[i]
            det = -det
        pivot = rows[i]
        det *= pivot[i]
        for j in range(i+1, len(rows)):
            factor = rows[j][i]/pivot[i]
            rows[j] = [a-factor*b for a, b in zip(rows[j], pivot)]
    return det


def rotary_checks():
    # Gaussian rationals on the unit circle give exact rotations at every lag.
    unit = (F(3, 5), F(4, 5))
    phase = [(1, 0)]
    for _ in range(32):
        phase.append(cmul(phase[-1], unit))

    def rotation(i):
        x, y = phase[abs(i)]
        return (x, -y if i < 0 else y)

    for i, j, center in product(range(8), range(8), (0, 3, 7)):
        q, k = (i+1, 2-i), (3-j, j+2)
        assert dot(cmul(rotation(i), q), cmul(rotation(j), k)) == dot(
            cmul(rotation(i-center), q), cmul(rotation(j-center), k))

    payload = [(i % 3-1, i % 5-2) for i in range(17)]
    for harmonic in (1, 2):
        state = (0, 0)
        for i, (x, y) in enumerate(payload):
            a, b = cmul(rotation(harmonic), state)
            state = (a+x, b+y)
            terms = [cmul(rotation(harmonic*(i-j)), payload[j]) for j in range(i+1)]
            assert state == tuple(map(sum, zip(*terms)))

    for m in (1, 2):
        # Shift signed powers by M to obtain a Vandermonde matrix. Its
        # determinant modulus squared is the product of squared chord lengths.
        nodes = phase[:2*m+1]
        det2 = math.prod((a-c)**2+(b-d)**2 for (a, b), (c, d) in combinations(nodes, 2))
        assert all(dot(z, z) == 1 for z in nodes) and det2 > 0
        # In the real basis 1, cos(kθ), sin(kθ), each pair of conjugate
        # columns changes the squared determinant by a factor of 1/4.
        basis = [[1] + [v for k in range(1, m+1) for v in rotation(i*k)]
                 for i in range(len(nodes))]
        assert determinant(basis)**2 == det2/4**m
        modes = list(product(range(-m, m+1), repeat=3))
        # Positive first series term of every I_|k|(1/2) certifies a nonzero
        # Fourier diagonal. The threefold tensor of the evaluation basis is invertible.
        for mode in modes:
            assert math.prod(F(1, 4)**abs(k)/math.factorial(abs(k)) for k in mode) > 0
        assert len(modes) == (2*m+1)**3 == (27 if m == 1 else 125)
    assert [3**j for j in (20, 28, 32)] == [3486784401, 22876792454961, 1853020188851841]
    print("  Demodulation and complex oscillator agree exactly with direct sums.")
    print("  Independent 3-torus ranks 27 and 125 at M=1 and 2. At M=1, 20 fast pairs need 3²⁰ modes.")


def feature_checks():
    # Mixed difference cancels every additive approximation. The centered
    # additive interpolant attains the resulting quarter-cross-term error.
    left, right = (F(1), F(3, 2), F(2)), (F(1), F(2), F(4))
    mx, my = (left[0]+left[-1])/2, (right[0]+right[-1])/2
    cross = left[-1]*right[-1]-left[-1]-right[-1]+1
    errors = []
    for x, y in product(left, right):
        assert x*y-x-y+1 == (x-1)*(y-1)
        approx = my*x+mx*y-mx*my
        assert x*y-approx == (x-mx)*(y-my)
        errors.append(x*y-approx)
    assert max(map(abs, errors)) == cross/4 == F(3, 4)
    assert errors[0]-errors[2]-errors[6]+errors[8] == cross

    # Two orthonormal directions in 16 dimensions. Expand (1+q·k)^8 in
    # their shared monomial basis and contract against a value as well as mass.
    U = [(F(3, 5), F(4, 5)), (F(-4, 5), F(3, 5))]
    basis = [U[0]+(0,)*14, (0,)*14+U[1]]
    keys = [tuple((i*j+2*j) % 7-3 for i in range(16)) for j in range(1, 8)]
    degree = 8
    powers = [(i, j) for i in range(degree+1) for j in range(degree+1-i)]
    projected = [(dot(basis[0], k), dot(basis[1], k)) for k in keys]
    for a, b in ((2, -1), (3, 0), (-1, 3)):
        q = [a*x+b*y for x, y in zip(*basis)]
        assert [dot(q, k) for k in keys] == [a*x+b*y for x, y in projected]
        coeff = [math.comb(degree, i)*math.comb(degree-i, j)*a**i*b**j for i, j in powers]
        for values in ((1,)*len(keys), tuple(range(-3, 4))):
            state = [sum(v*x**i*y**j for (x, y), v in zip(projected, values)) for i, j in powers]
            assert dot(coeff, state) == sum(v*(1+dot(q, k))**degree for k, v in zip(keys, values))

    full, span, direction = (math.comb(s+p, p) for s, p in ((16, 8), (2, 8), (1, 16)))
    stride = 4*(D+1)
    assert (full, span, direction) == (735471, len(powers), 17) and span == 45
    assert F(full, span) == F(163438, 10)
    assert (stride*full, stride*span, stride*direction) == (756064188, 46260, 17476)
    assert [kib*1024//(direction*stride) for kib in (48, 64)] == [2, 3]
    print("  Additive obstruction | corner difference 3, optimal uniform error 3/4.")
    print(f"  Rank-2 span | {full:,} → {span} features ({full/span:,.1f}×), "
          f"{full*stride:,} → {span*stride:,} B.")
    print("  Directional | 17 features, 17,476 B. RTX 3090 48 KiB SMEM fits 2 copies, 64 KiB LDS fits 3.")


def cube_floor(r, B):
    # The two-point kernel has eigenvalues exp(a) ± exp(-a), a=B/r.
    # Bound their ratio tanh(a) using a positive Taylor sum and geometric tail.
    x = F(2*B, r)
    assert 0 < x <= 1
    low = sum(x**i/math.factorial(i) for i in range(12))
    high = low + x**12/math.factorial(12)/(1-x/13)
    lo, hi = ((p-1)/(p+1) for p in (low, high))

    def required(term_ratio, total_ratio):
        # Discard the smallest singular values until the Frobenius budget is spent.
        budget = TOL**2*(1+total_ratio**2)**r
        discarded = 0
        for j in reversed(range(r+1)):
            energy = term_ratio**(2*j)
            mult = math.comb(r, j)
            count = min(mult, budget//energy)
            discarded += count
            budget -= count*energy
            if count < mult:
                break
        return 2**r-discarded

    optimistic, pessimistic = required(lo, hi), required(hi, lo)
    assert optimistic == pessimistic
    return optimistic


def rank_checks():
    print("  Hypercube rank floor (relative error 10⁻³)     B=1      B=2      B=3      B=4")
    for r, want in ((8, [145, 219, 251, 255]), (16, [687, 5566, 14257, 26240])):
        ranks = [cube_floor(r, B) for B in range(1, 5)]
        assert ranks == want
        print(f"    r={r:<2}                                    " + "".join(f"{n:9,}" for n in ranks))
    for n in (2, 5, 8):
        # Rank-one logits i*j*log(base), with a rational exponential matrix.
        base = F(257, 256)
        nodes = [base**j for j in range(n)]
        rows = [[base**(i*j) for j in range(n)] for i in range(n)]
        assert determinant(rows) == math.prod(b-a for a, b in combinations(nodes, 2)) > 0
    print("  Rank-one logits give full exponential Vandermonde rank at n=2, 5, 8.")


# Track 46. The report's rational grid, including repeated keys and g=0.
def tile_census():
    cases = 0
    for keys in product((-1, 0, 1), repeat=3):
        beta = [power2(k) for k in keys]
        W = sum(beta)
        b = dot(beta, keys)/W
        for values in product((-1, 1), repeat=3):
            c = dot(beta, values)/W
            centered = [v-c for v in values]
            assert dot(beta, centered) == 0
            for h in (-b.denominator, 0, b.denominator):
                delta = [h*(k-b) for k in keys]
                assert dot(beta, delta) == 0
                alpha = power2(h*b)
                w = [power2((1+h)*k) for k in keys]
                assert w == [alpha*y*power2(t) for y, t in zip(beta, delta)]
                cosh, sinh = hyperbolic(power2(max(map(abs, delta))))
                floor = alpha*W
                assert floor <= sum(w) <= floor*cosh
                assert abs(dot(w, centered)) <= floor*max(map(abs, centered))*sinh
                cases += 1
    gain = (hyperbolic(power2(16))[0]-1)/(hyperbolic(power2(1))[0]-1)
    assert cases == 648 and gain == F(4294836225, 32768) > 256
    print(f"  {cases} rational Gibbs cases. At g=ln 2 the 16-fold secant gain is {gain} > 256.")


def drift_census():
    cases = 0
    for n in range(2, 5):
        for x in product(range(-2, 3), repeat=n):
            if sum(x):
                continue
            # Residuals are x_j log(2). tau=tanh(eta) for the tight tilt ratio.
            g = max(map(abs, x))
            cosh, sinh = hyperbolic(power2(g))
            ex = [power2(j) for j in x]
            for beta in product((1, 2, 4), repeat=n):
                low, high = min(beta), max(beta)
                tau = F(high-low, high+low)
                W = sum(beta)
                assert abs(F(dot(beta, x), W)) <= g*tau
                mean_exp = dot(beta, ex)/W
                # Raise the Jensen lower endpoint to an integer power.
                assert mean_exp**tau.denominator >= power2(-g*tau.numerator)
                assert mean_exp <= cosh+tau*sinh
                cases += 1
    keys = (-1, 1)
    beta = [power2(k) for k in keys]
    W = sum(beta)
    b = dot(beta, keys)/W
    assert sum(keys) == 0 and dot(beta, [-k for k in keys]) == F(-3, 2)
    assert sum(power2(0*k) for k in keys) == 2 < W == F(5, 2)
    assert b == F(3, 5) and dot(beta, [k-b for k in keys]) == 0
    assert cases == 7443
    print(f"  {cases:,} arithmetic-anchor drift enclosures. Arithmetic-center floor 5/2 > 2. Gibbs b=3/5.")


def harmonic_checks():
    rectangles = 0
    for n in range(2, 10):
        sets = [group for size in range(1, n) for group in combinations(range(n), size)]
        triangle = sum(F(1, i-j) for i in range(n) for j in range(i))
        assert triangle == n*(sum(F(1, i) for i in range(1, n+1))-1)
        for rows in sets:
            for cols in sets:
                if rows[0] <= cols[-1]:
                    continue
                gaps = [i-j for i in rows for j in reversed(cols)]
                compact = [p+q+1 for p in range(len(rows)) for q in range(len(cols))]
                assert all(g >= d for g, d in zip(gaps, compact))
                assert sum(F(1, d) for d in compact) <= len(rows)+len(cols)
                rectangles += 1
    assert rectangles == 3084
    for depth in range(1, 10):
        n = 2**depth
        weight = sum(F(n-lag, lag) for lag in range(1, n))
        assert weight == n*sum(F(1, j) for j in range(2, n+1))
        # Each dyadic shell of the harmonic sum contributes between 1/2 and 1.
        assert n*depth//2 <= weight <= n*depth
    print("  3,084 rectangles, weight ≤ a+b. Full triangle N(H_N−1), between N log₂N/2 and N log₂N.")


def isotropy_checks():
    for size in (2, 4, 12):
        anchor = (F(1, size),)*size
        for i in range(size):
            dx = [int(i == j)-a for j, a in enumerate(anchor)]
            assert dot(dx, dx) == 1-F(1, size)
    # Exact isotropic distribution on the signed coordinate axes in R².
    # Disjoint quadruples are independent. A mixed difference > 4t rules
    # out every choice of centers at radius t.
    sphere = ((-1, 0), (0, -1), (1, 0), (0, 1))
    assert all(dot(u, u) == 1 for u in sphere)
    assert tuple(map(sum, zip(*sphere))) == (0, 0)
    assert [[sum(u[i]*u[j] for u in sphere) for j in range(2)]
            for i in range(2)] == [[2, 0], [0, 2]]
    for size in (2, 3, 4):
        energy = far = 0
        lam = F(3, 4)
        for group in product(sphere, repeat=size):
            center = tuple(F(sum(col), size) for col in zip(*group))
            energy += dot(center, center)
            far += all(sum((x-a)**2 for x, a in zip(u, center)) >= (1-lam)**2 for u in group)
        total = len(sphere)**size
        assert energy/total == F(1, size)
        assert F(far, total) >= 1-1/(size*lam**2)
    t = F(1, 4)
    a, b = (F(1, 3), F(-1, 4)), (F(1, 6), F(1, 4))

    def residual(u, k):
        return sum((x-y)*(z-w) for x, y, z, w in zip(u, a, k, b))

    bad = 0
    for u, v, k, l in product(sphere, repeat=4):
        mixed = sum((x-y)*(z-w) for x, y, z, w in zip(u, v, k, l))
        terms = residual(u, k), residual(u, l), residual(v, k), residual(v, l)
        assert mixed == terms[0]-terms[1]-terms[2]+terms[3]
        assert abs(mixed) <= 4*max(map(abs, terms))
        bad += abs(mixed) > 4*t
    p = F(bad, len(sphere)**4)
    assert p == F(13, 32)
    print(f"  Isotropic mixed difference | Pr(|Δ|>4t)={p} at t=1/4. Pr(tile admits g≤t) ≤ (1−p)^s for s disjoint tests.")


# Four key types (s, t/64), embedded in 256 dimensions. Their covariance
# eigenvalues are 1 and 1/4096. One value coordinate varies in units of 1/80.
# A head (a,h) denotes (a log(2), 64 h log(R)). Every table entry is rational.
KEYS = ((1, 1), (-1, 1), (1, -1), (-1, -1))
VALUE = (2, -1, -2, 1)
R = F(4097, 4096)
VALUE_SCALE = 80
SPREAD = max(VALUE)-min(VALUE)


def kernel(a, h, s, t):
    e = F(h*t)
    assert e.denominator == 1
    return power2(a*s)*R**e.numerator


def tile_probe(counts, heads, anchor, weights):
    types = [j for j, count in enumerate(counts) if count]
    size = sum(counts)
    beta = [count*kernel(*anchor, *key) for count, key in zip(counts, KEYS)]
    W = sum(beta)
    b = tuple(dot(beta, axis)/W for axis in zip(*KEYS))
    c = dot(beta, VALUE)/W
    spread = max(abs(VALUE[j]-c) for j in types)
    mean_key = tuple(F(dot(counts, axis), size) for axis in zip(*KEYS))
    mean_value = F(dot(counts, VALUE), size)
    old_spread = max(abs(VALUE[j]-mean_value) for j in types)

    floors, exact = [], []
    exp_g = 1
    key_only_ok = True
    for (a, h), w in zip(heads, weights):
        dx, dy = a-anchor[0], h-anchor[1]
        floor = kernel(dx, dy, *b)*W
        floors.append(floor)
        z = dot(counts, w)
        num = sum(counts[j]*w[j]*VALUE[j] for j in types)
        exact.append((z, num))
        residual = [kernel(dx, dy, KEYS[j][0]-b[0], KEYS[j][1]-b[1]) for j in types]
        assert all(w[j]*counts[j] == floor*beta[j]/W*e for j, e in zip(types, residual))
        # Max support equals the coordinate-box guard on this Cartesian grid.
        exp_g = max(exp_g, max(residual), 1/min(residual))
        old_center = kernel(a, h, *mean_key)
        old_radius = max(max(w[j]/old_center, old_center/w[j]) for j in types)
        cosh, sinh = hyperbolic(old_radius)
        key_only_ok &= SPREAD*(cosh-1)/2+old_spread*sinh <= VALUE_SCALE*TOL

    cosh, sinh = hyperbolic(F(exp_g))
    accepted = SPREAD*(cosh-1)/2+spread*sinh <= VALUE_SCALE*TOL
    block = []
    for floor, (z, num) in zip(floors, exact):
        assert floor <= z <= floor*cosh and abs(num-c*z) <= floor*spread*sinh
        midpoint = floor*(1+cosh)/2
        block.append((midpoint, midpoint*c) if accepted else (z, num))
    return accepted, key_only_ok, block


def fixed_prefix_moments(n, anchor):
    """Stream twice the Gibbs mass, both key moments (tail in 64ths), and value moment."""
    terms = []
    for (s, t), v in zip(KEYS, VALUE):
        w = 2*kernel(*anchor, s, t)
        assert w.denominator == 1
        terms.append(tuple(w.numerator*x for x in (1, s, t, v)))
    moments = (0, 0, 0, 0)
    for i in range(n):
        moments = tuple(a+b for a, b in zip(moments, terms[i % 4]))
        yield moments


def whitney_prefill(n, clustered):
    heads = [(1 if clustered or h > 0 else -1, h) for h in range(-6, 7) if h]
    anchor = tuple(F(sum(column), HEADS) for column in zip(*heads))
    weights = [[kernel(*q, *k) for k in KEYS] for q in heads]
    depths = range(n.bit_length()-1)
    tiles = [(j, 1 << s) for s in depths for j in range(0, n, 2 << s)]
    summaries = {}

    def probe(start, size):
        signature = start % 4, size
        if signature not in summaries:
            turns, tail = divmod(size, 4)
            counts = [turns + int((k-start) % 4 < tail) for k in range(4)]
            summaries[signature] = tile_probe(counts, heads, anchor, weights)
        return summaries[signature]

    # One common denominator lets ordinary integer addition pool the exact
    # diagonal and every midpoint (or replay) contribution on every row.
    for start, side in tiles:
        probe(start, side)
    scale = math.lcm(*(w.denominator for row in weights for w in row))
    for _, _, block in summaries.values():
        scale = math.lcm(scale, *(x.denominator for pair in block for x in pair))

    def pack(block):
        assert all(scale % x.denominator == 0 for pair in block for x in pair)
        return tuple(x.numerator*(scale//x.denominator) for pair in block for x in pair)

    diagonal = [pack([(w[j], w[j]*VALUE[j]) for w in weights]) for j in range(4)]
    packed = {key: pack(block) for key, (_, _, block) in summaries.items()}
    rows = [diagonal[i % 4] for i in range(n)]
    rejected = side_work = area = rejected_area = 0
    for start, side in tiles:
        ok, _, _ = probe(start, side)
        block = packed[start % 4, side]
        side_work += side
        area += side*side
        rejected += not ok
        rejected_area += (not ok)*side*side
        for i in range(start+side, start+2*side):
            rows[i] = tuple(a+b for a, b in zip(rows[i], block))

    assert len(tiles) == n-1 and side_work == n*(n.bit_length()-1)//2
    assert area == n*(n-1)//2
    assert (rejected, rejected_area) == ((0, 0) if clustered else (n//2-1, area-n//2))

    dense = (0,)*(2*HEADS)
    prefix_ok = [True]
    if clustered:
        stream = fixed_prefix_moments(n, anchor)
        assert anchor == (1, 0)
        # The translated key-tail radius is ≤ 2/64. All twelve queries pay
        # at most 12 log(R), and the value radius is ≤ SPREAD.
        fixed_bound = SPREAD*hyperbolic(R**(2*max(abs(h) for _, h in heads)))[1]
        assert fixed_bound < VALUE_SCALE*TOL

    inexact = updates = 0
    for end, row in enumerate(rows, 1):
        kind = (end-1) % 4
        dense = tuple(a+b for a, b in zip(dense, diagonal[kind]))
        side = end & -end
        old_ok = probe(end-side, side)[1]
        prefix_ok.append(prefix_ok[end-side] and old_ok)
        if clustered:
            updates += 1
            W, key_s, key_t, value_sum = next(stream)
            # Independent closed form from the four multiplicities at this
            # position. The two doubled tilt weights are 4 and 1.
            turns, tail = divmod(end, 4)
            beta = [(turns+(j < tail))*(4 if s == 1 else 1) for j, (s, _) in enumerate(KEYS)]
            assert W == sum(beta) and value_sum == dot(beta, VALUE)
            assert (key_s, key_t) == tuple(dot(beta, axis) for axis in zip(*KEYS))
            assert W > 0 and max(abs(key_s), abs(key_t)) <= W
        for h in range(0, 2*HEADS, 2):
            z, num = dense[h:h+2]
            est_z, est_num = row[h:h+2]
            diff = abs(num*est_z-est_num*z)
            assert 1000*diff <= VALUE_SCALE*z*est_z
            inexact += diff != 0
            if clustered:
                assert (abs(num*W-value_sum*z)*fixed_bound.denominator
                        <= W*z*fixed_bound.numerator)
            else:
                assert (est_z, est_num) == (z, num)
    assert (inexact > 0) == clustered
    assert updates == (n if clustered else 0)
    tree_replays = prefix_ok.count(False)
    assert tree_replays == n-1
    return side_work, rejected, rejected_area, tree_replays, updates


def whitney_checks():
    print("  Rational gapped prefill, 12 heads | clustered siblings and separated-sibling control")
    print("      N     tiles   side work   T41 rows replayed   rejected   prefix updates   control rejects / area")
    for n in LENGTHS:
        work, rejects, _, tree_rows, updates = whitney_prefill(n, True)
        _, control, area, _, _ = whitney_prefill(n, False)
        print(f"  {n:5,}   {n-1:7,}   {work:9,}   {tree_rows:17,}   {rejects:8}   "
              f"{updates:14,}   {control:7,} / {area:,}")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN verification | Batch 16")
    print("\nTrack 44. Outlier peeling, value dipoles and streaming trees")
    peel_checks()
    dipole_checks()
    carry_checks()
    print("PASS  Track 44")
    print("\nTrack 45. RoPE band splitting and exponential kernels")
    split_checks()
    band_checks()
    rotary_checks()
    feature_checks()
    rank_checks()
    print("PASS  Track 45")
    print("\nTrack 46. Gibbs-centered bilinear Whitney FMM")
    tile_census()
    drift_census()
    harmonic_checks()
    isotropy_checks()
    whitney_checks()
    print("PASS  Track 46")


if __name__ == "__main__":
    main()
