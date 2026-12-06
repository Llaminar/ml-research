#!/usr/bin/env python3
"""QFN/QSA Round 1 numerical witnesses. Run with Python 3.10+.

Each index key represents four tokens. Scores sum four positive-part dots.
Smaller original IDs win ties. Quantized experiments use integer arithmetic
and outward square roots. Other numerical audits identify their tolerances.
Byte and FLOP ledgers model logical work on synthetic rows, not GPU timing.
No inputs, external packages, persistent caches, or output files are needed.
"""

import heapq
import math
import operator
import struct
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from functools import lru_cache
from itertools import accumulate, combinations, product
from random import Random


D, TOP = 128, 512


def dot(x, y):
    return sum(map(operator.mul, x, y))


def norm(x):
    return math.sqrt(dot(x, x))


def scale(x, s):
    return [v*s for v in x]


def unit(x):
    return scale(x, 1/norm(x))


def gaussian(rng, d):
    return unit([rng.gauss(0, 1) for _ in range(d)])


def combine(x, y, a, b):
    return [a*u+b*v for u, v in zip(x, y)]


def relu_score(dots):
    return sum(max(0, v) for v in dots)


def top_ids(scores, ids=None):
    if ids is None:
        ids = range(len(scores))
    return heapq.nlargest(TOP, ids, key=lambda i: (scores[i], -i))


def refine_intervals(scores, lower, upper, gold):
    """Fetch the ambiguous keys and check the complete ordered original IDs."""
    tl, th = (sorted(v, reverse=True)[TOP-1] for v in (lower, upper))
    inside = [i for i, l in enumerate(lower) if l > th]
    amb = [i for i, (l, h) in enumerate(zip(lower, upper)) if l <= th and h >= tl]
    winners = inside+top_ids(scores, amb)[:TOP-len(inside)]
    assert sorted(winners, key=lambda i: (-scores[i], i)) == gold
    return len(amb)


def ceil_root(x):
    s = math.isqrt(x)
    return s + (s*s < x)


def walsh(x):
    """Unnormalized symmetric Walsh transform. W^2 = d I."""
    y = list(x)
    width = 1
    while width < len(y):
        for start in range(0, len(y), 2*width):
            for j in range(start, start+width):
                a, b = y[j], y[j+width]
                y[j], y[j+width] = a+b, a-b
        width *= 2
    return y


def signed(x, signs):
    return list(map(operator.mul, x, signs))


def subset_sums(x):
    a, b, c, d = x
    ab, ac, bc, ad, bd, cd = a+b, a+c, b+c, a+d, b+d, c+d
    abc = ab+c
    return a, b, ab, c, ac, bc, abc, d, ad, bd, ab+d, cd, ac+d, bc+d, abc+d


class BoxBall:
    """Support of a symmetric uniform box intersected with a residual ball."""

    def __init__(self, query):
        self.coeff = sorted((abs(x) for x in query if x), reverse=True)
        self.prefix = list(accumulate(self.coeff, initial=0))
        self.energy = list(accumulate((c*c for c in self.coeff), initial=0))

    def upper(self, radius2, cap):
        # At the optimum z_i=min(cap, lambda*c_i). Find the saturated prefix.
        n = len(self.coeff)
        if radius2 >= n*cap*cap:
            return cap*self.prefix[n]
        low, high = 0, n
        while low < high:
            k = (low+high)//2
            remaining = radius2-k*cap*cap
            if remaining*self.coeff[k]**2 <= cap*cap*(self.energy[n]-self.energy[k]):
                high = k
            else:
                low = k+1
        return cap*self.prefix[low] + ceil_root(
            (radius2-low*cap*cap)*(self.energy[n]-self.energy[low]))


def hadamard_theorems():
    tied = [1]*(TOP+2)+[0]
    gold = list(range(TOP))
    assert top_ids(tied) == gold
    assert refine_intervals(tied, tied, tied, gold) == TOP+2
    d = 8
    k = [3, -1, 4, 0, -2, 1, 5, -3]
    rng = Random(4401)
    q = [rng.choices(range(-6, 7), k=d) for _ in range(4)]
    base = [walsh([int(j == i) for j in range(d)]) for i in range(d)]
    assert all(dot(x, y) == d*(i == j) for i, x in enumerate(base)
               for j, y in enumerate(base))
    moments = [0]*d
    for signs in product((-1, 1), repeat=d):
        # Integer identities for U = W D_sign / sqrt(d), including normalization.
        columns = [scale(col, s) for col, s in zip(base, signs)]
        assert all(dot(x, y) == d*(i == j) for i, x in enumerate(columns)
                   for j, y in enumerate(columns))
        transformed = walsh(signed(k, signs))
        assert signed(walsh(transformed), signs) == scale(k, d)
        dots = [dot(walsh(signed(h, signs)), transformed) for h in q]
        assert dots == [d*dot(h, k) for h in q]
        assert relu_score(dots) == d*relu_score(dot(h, k) for h in q)
        for i, x in enumerate(transformed):
            moments[i] += x**4
    fourth = F(3*dot(k, k)**2-2*sum(x**4 for x in k), d*d)
    assert all(F(m, 256*d*d) == fourth for m in moments)

    # d=16 has rational normalized Walsh entries. The bisector e+f attains
    # min(peak_raw,peak_HD)^2 / ||k||^2 = (1+1/sqrt(d))/2.
    signs = rng.choices((-1, 1), k=16)
    signs[0] = 1
    bisector = signs[:]
    bisector[0] += 4
    for x in [bisector] + [rng.choices(range(-8, 9), k=16) for _ in range(64)]:
        z = walsh(signed(x, signs))
        peak2 = min(max(map(abs, x))**2, F(max(map(abs, z))**2, 16))
        assert peak2 <= F(5, 8)*dot(x, x)
        if x == bisector:
            assert peak2 == F(5, 8)*dot(x, x)
    assert max(map(abs, walsh(signed(signs, signs)))) == 16  # crest 1 -> 4

    # For a sphere in a closed orthant, a strictly negative signed objective
    # selects its least-negative coordinate. The closed ball may use the origin.
    # Represent each attaining direction by an integer ray and compare squares.
    for s in product((-1, 1), repeat=3):
        for h in product((-3, 0, 4), repeat=3):
            v = signed(h, s)
            pos = [max(0, x) for x in v]
            neg = [max(0, -x) for x in v]
            assert dot(pos, pos)+dot(neg, neg) == dot(v, v)
            for obj in (v, scale(v, -1)):
                ray = [max(0, x) for x in obj]
                energy = dot(ray, ray)
                assert dot(obj, ray) == energy   # ball witness, including zero
                if not energy:
                    ray[obj.index(max(obj))] = 1
                value = dot(obj, ray)
                if energy:
                    assert value > 0 and value**2 == energy*dot(ray, ray)
                else:
                    assert value == max(obj)
                for x in product(range(3), repeat=3):
                    if not any(x):
                        continue
                    y = dot(obj, x)
                    if energy:
                        assert y <= 0 or y*y <= energy*dot(x, x)
                    else:
                        assert y <= 0 and y*y >= max(obj)**2*dot(x, x)

    # Units of 1/4. Equality in the water-filling KKT equations gives (1,3/4).
    optimum = (F(1), F(3, 4))
    assert dot(optimum, optimum) == F(25, 16)
    assert tuple(min(1, F(3, 4)*c) for c in (3, 1)) == optimum
    assert dot((3, 1), optimum) == F(BoxBall((3, 1)).upper(25, 4), 4) == F(15, 4)
    assert F(15, 4)**2 < F(25*10, 16) < 4**2
    for _ in range(256):
        coeff = sorted(rng.choices(range(9), k=12), reverse=True)
        cap = rng.randrange(1, 8)
        r2 = rng.randrange(13*cap*cap)
        # Independent KKT scan, including the zero-objective and slack cases.
        remaining, q2, saturated = r2, dot(coeff, coeff), 0
        for c in coeff:
            if remaining*c*c <= cap*cap*q2:
                break
            remaining -= cap*cap
            q2 -= c*c
            saturated += cap*c
        assert BoxBall(coeff).upper(r2, cap) == saturated+ceil_root(remaining*q2)
    return '256 sign matrices, 8 exact fourth moments, two-basis equality, orthant extrema and water-fill 15/4.'


def orbit_dots(heads, key):
    # Key j = character_j * key. All 128 dots are one Walsh transform per head.
    return zip(*(walsh(signed(h, key)) for h in heads))


def quant_geometry(crest, blocks):
    """Independent snapped spherical directions and their Walsh sign orbits.

    Modulation permutes HD coordinates by XOR. Thus peak, residual energy and
    query water-fill profiles are shared within an orbit, while each original
    key has its own four dots, threshold comparison, and original ID.
    """
    rng = Random(4402)
    signs = Random(4401).choices((-1, 1), k=D)
    q = [[round(2048*x) for x in gaussian(rng, D)] for _ in range(4)]
    hq = [walsh(signed(h, signs)) for h in q]
    profiles = [[BoxBall(h) for h in row] for row in (q, hq)]
    sums = [[], []]
    for row, dest in zip((q, hq), sums):
        dest.extend(dot(u, u) for u in zip(*(subset_sums(col) for col in zip(*row))))
    scores, sign_support2 = [], [[], []]
    # To refute pruning even with the best possible cutoff, it suffices to
    # exhibit one subset with large support. Use the sum of all four heads.
    sign_objectives = []
    for heads in (q, hq):
        u = list(map(sum, zip(*heads)))
        sign_objectives.append(([x*abs(x) for x in u], dot(u, u)))
    hd_objective = walsh(sign_objectives[1][0])
    norm_cap = 4102  # norm 4096 before coordinate rounding, plus sqrt(128)/2
    # Proxy centers and certified score uppers for both midpoint methods.
    midpoint = {(basis, bit): ([], [], []) for basis in (0, 1) for bit in (4, 8)}
    nearest3 = [([], []), ([], [])]
    crest_totals = [0., 0.]
    all_magnitudes = set()
    for group in range(blocks//D):
        background = gaussian(rng, D)
        if crest:
            spike = rng.randrange(D)
            while True:
                background[spike] = 0.
                background = scale(unit(background), math.sqrt(1-crest**2/D))
                if max(map(abs, background)) <= crest/math.sqrt(D):
                    break
                background = gaussian(rng, D)
            background[spike] = rng.choice((-1, 1))*crest/math.sqrt(D)
        raw = [round(4096*x) for x in background]
        rot = walsh(signed(raw, signs))
        signature = tuple(map(abs, raw))
        assert signature not in all_magnitudes
        all_magnitudes.add(signature)
        # Nonzero coordinates at binary basis indices distinguish all characters.
        assert all(any(raw[j] and (j & mask).bit_count() % 2 for j in range(D))
                   for mask in range(1, D))
        norm2 = dot(raw, raw)
        assert dot(rot, rot) == D*norm2
        truth = [relu_score(row) for row in orbit_dots(q, raw)]
        scores.extend(truth)
        audit_id = group % D
        explicit = [(-v if (i & audit_id).bit_count() % 2 else v) for i, v in enumerate(raw)]
        assert [rot[i ^ audit_id] for i in range(D)] == walsh(signed(explicit, signs))
        assert truth[audit_id]*D == relu_score(dot(h, [rot[i ^ audit_id] for i in range(D)]) for h in hq)

        # For each original ID, 2*||positive(s*u)||^2 = ||u||^2 +
        # sum_i s_i u_i |u_i|. Modulation in raw space and XOR permutation
        # in HD space give all sign correlations with two Walsh convolutions.
        assert norm2 <= norm_cap**2
        raw_sign = [1 if x >= 0 else -1 for x in raw]
        hd_sign = [1 if x >= 0 else -1 for x in rot]
        raw_corr = walsh(signed(sign_objectives[0][0], raw_sign))
        hd_corr = walsh(signed(hd_objective, walsh(hd_sign)))
        # Store twice the squared support in raw score units multiplied by d.
        for j in range(D):
            sign_support2[0].append(D*norm_cap**2*(sign_objectives[0][1]+raw_corr[j]))
            assert hd_corr[j] % D == 0
            sign_support2[1].append(norm_cap**2*(sign_objectives[1][1]+hd_corr[j]//D))
        for basis, key in enumerate((raw, rot)):
            factor = D if basis else 1
            peak = max(map(abs, key))
            actual_crest = peak*math.sqrt(D/(norm2*factor))
            crest_totals[basis] += actual_crest
            if crest and not basis:
                assert abs(crest-actual_crest) < .012
            for bit in (3, 4, 8):
                if bit == 3:
                    # Round 1a's nearest signed INT3 and two-sided interval selector.
                    den = 3
                    proxy = [peak*((den*abs(x)*2+peak)//(2*peak))*(1 if x >= 0 else -1) for x in key]
                else:
                    # Signed magnitude bins including the right endpoint of the last bin.
                    den = 1 << bit
                    bins = den//2
                    proxy = [peak*(2*min(bins-1, bins*abs(x)//peak)+1)*(1 if x >= 0 else -1) for x in key]
                residual = [den*x-p for x, p in zip(key, proxy)]
                energy = dot(residual, residual)
                # Store an upward binary32 squared radius and an exact peak.
                # Rounding to 24 significant bits is integer-exact here.
                ulp = 1 << max(0, energy.bit_length()-24)
                r2 = -(-energy//ulp)*ulp
                assert energy <= r2 == f32(r2) and peak == f32(peak)
                if bit != 3:
                    assert max(map(abs, residual)) <= peak
                # W D_sigma is unnormalized, so the raw-domain representation
                # of a transformed proxy dot carries an extra factor d.
                back = signed(walsh(proxy), signs) if basis else proxy
                centers = orbit_dots(q, back)
                if bit == 3:
                    widths = [ceil_root(r2*e) for e in sums[basis]]
                    lows, highs = nearest3[basis]
                    for exact, center in zip(truth, centers):
                        cs = subset_sums(center)
                        lo = max(0, max(map(operator.sub, cs, widths)))
                        hi = max(0, max(map(operator.add, cs, widths)))
                        assert lo <= den*factor*exact <= hi
                        lows.append(lo)
                        highs.append(hi)
                else:
                    mid, sphere_upper, water_upper = midpoint[basis, bit]
                    ps = profiles[basis]
                    l2 = [ceil_root(r2*p.energy[-1]) for p in ps]
                    wf = [p.upper(r2, peak) for p in ps]
                    assert all(w <= r for w, r in zip(wf, l2))
                    for exact, center in zip(truth, centers):
                        ball = relu_score(map(operator.add, center, l2))
                        water = relu_score(map(operator.add, center, wf))
                        assert den*factor*exact <= water <= ball
                        mid.append(relu_score(center))
                        sphere_upper.append(ball)
                        water_upper.append(water)

    gold = top_ids(scores)
    cutoff = scores[gold[-1]]
    for supports in sign_support2:
        # This subset alone reaches the oracle cutoff in every orthant. The
        # exact four-head support (maximum over all subsets) can only be larger.
        sign_ids = [i for i, s2 in enumerate(supports) if s2 >= 2*D*cutoff**2]
        assert len(sign_ids) == blocks and top_ids(scores, sign_ids) == gold
    metrics = []
    for (basis, bit), (mid, upper, water) in midpoint.items():
        seeds = top_ids(mid)
        threshold = min(scores[i] for i in seeds)*(1 << bit)*(D if basis else 1)
        prunes = []
        for bounds in (upper, water):
            ids = [i for i, x in enumerate(bounds) if x >= threshold]
            assert top_ids(scores, ids) == gold
            prunes.append(blocks-len(ids))
        assert prunes[0] <= prunes[1]
        metrics.append(tuple(prunes))
    losses = []
    for lower, upper in nearest3:
        ambiguous = refine_intervals(scores, lower, upper, gold)
        traffic = blocks*(48+8)+512*ambiguous
        assert traffic > 512*blocks
        losses.append(traffic/(512*blocks))
    raw4, raw8, hd4, hd8 = metrics
    if crest >= 6:
        assert crest_totals[1] < crest_totals[0]
        assert hd4[1] > raw4[1]
    assert raw8[1] > raw4[1] and hd8[1] > hd4[1]
    assert hd4[1] > hd4[0]  # strict benefit of intersecting on these fixtures
    # Each remaining key (including the seeds, once) costs 512 native bytes.
    def traffic_ratio(bit, pruned):
        return (D*bit//8+8)/512 + (blocks-pruned)/blocks
    assert max(traffic_ratio(8, p[1]) for p in (raw8, hd8)) < 1
    if crest >= 6:
        assert traffic_ratio(4, hd4[1]) < 1
    return (f'  {"crest "+str(crest) if crest else "sphere":>8} B={blocks:5d} '
            f'crest raw/HD={crest_totals[0]*D/blocks:.2f}/{crest_totals[1]*D/blocks:.2f} '
            f'INT8 raw/HD={raw8[1]}/{hd8[1]} INT4 raw={raw4[0]}/{raw4[1]} HD={hd4[0]}/{hd4[1]} '
            f'sign raw/HD=0/0 INT3 bytes/dense={losses[0]:.3f}/{losses[1]:.3f}')


def half_mass(n, a, b, t):
    return min(t-n*a, n*b-t, (n//2)*(b-a))


def tile_witness(n, a, b, t, radius):
    # Starting from all-a weights, fill +D entries, then the optional zero,
    # then -D entries. Reversing the deviations attains the other endpoint.
    offsets = [radius]*(n//2) + [0]*(n % 2) + [-radius]*(n//2)
    spare = t-n*a
    weights = []
    for _ in offsets:
        extra = min(spare, b-a)
        weights.append(a+extra)
        spare -= extra
    assert sum(weights) == t and min(weights) >= a and max(weights) <= b
    assert sum(offsets) == 0 and dot(weights, offsets) == radius*half_mass(n, a, b, t)
    return weights, offsets


def minimax(n, a, b, z, length, radius):
    masses = sorted({n*a, n*a+(n//2)*(b-a), n*b-(n//2)*(b-a), n*b})
    # Closed-box interval of all collinear outputs, with retained value at 0.
    upper, lower = [], []
    for t in masses:
        w, v = tile_witness(n, a, b, t, radius)
        r = F(radius*half_mass(n, a, b, t), z+t)
        center = length*F(t, z+t)
        assert F(dot(w, [length+x for x in v]), z+t) == center+r
        assert F(dot(w, [length-x for x in v]), z+t) == center-r
        upper.append(center+r)
        lower.append(center-r)
    A, B = max(upper), -min(lower)
    lam = (A-B)/(2*length) if length else F(0)
    error = (A+B)/2
    assert A-length*lam == length*lam+B == error
    if length:
        assert F(masses[0], z+masses[0]) <= lam <= F(masses[-1], z+masses[-1])
    return masses, lam, error


def tile_theorems():
    rng = Random(7709)
    realized = 0
    for n in range(1, 10):
        p = n//2
        # Every vertex of [-1,1]^n intersect sum(v)=0 has p ones, p minus
        # ones, and possibly one zero. List every labelled vertex.
        vertices = []
        for pos in combinations(range(n), p):
            remaining = sorted(set(range(n))-set(pos))
            for neg in combinations(remaining, p):
                vertices.append(tuple(int(i in pos)-int(i in neg) for i in range(n)))
        # A fixed-mass weight-box vertex has at most one interior coordinate.
        # Simultaneous permutation permits sorting that vertex. Check every
        # quarter-step mass on [n,3n], including both sides of every kink.
        a, b, radius = 4, 12, 3
        for t in range(n*a, n*b+1):
            weights, _ = tile_witness(n, a, b, t, radius)
            w = sorted(weights)
            extreme = max(dot(w, v) for v in vertices)
            assert min(dot(w, v) for v in vertices) == -extreme
            assert extreme == half_mass(n, a, b, t)
        # Between adjacent endpoint sums the sliced weight-box vertices move
        # affinely. Enumerate one interpolant per segment with rational weights.
        for k in range(n):
            t = n*a + (k+F(2, 7))*(b-a)
            w, _ = tile_witness(n, a, b, t, radius)
            wi = [int(7*x) for x in w]
            assert max(dot(wi, v) for v in vertices) == 7*half_mass(n, a, b, t)

        z, length = n+2, 7
        masses, lam, error = minimax(n, a, b, z, length, radius)
        assert len(masses) == (2 if n == 1 else 3 if n % 2 == 0 else 4)
        # Independent dense mass/estimator grids. Each fixed-estimator maximum
        # is at a kink even when its absolute-value cusp is inside a segment.
        for trial_lam in (F(0), F(2, 5), lam, F(4, 5), F(1)):
            def cost(t):
                return (radius*half_mass(n, a, b, t)+length*abs(t-trial_lam*(z+t)))/(z+t)
            endpoint = max(cost(F(t)) for t in masses)
            grid = (F(n*a)+F(j, 96)*n*(b-a) for j in range(97))
            assert all(cost(t) <= endpoint for t in grid)
            assert endpoint >= error
            if trial_lam == lam:
                assert endpoint == error
        # Inspect the whole lambda grid against actual attainable outputs,
        # independently of the A,B calculation. The objective is L-Lipschitz.
        extremes = []
        for t in masses:
            w, v = tile_witness(n, a, b, t, radius)
            for orientation in (-1, 1):
                extremes.append(F(dot(w, [length+orientation*u for u in v]), z+t))
        def sampled_cost(lam_test):
            return max(abs(x-length*lam_test) for x in extremes)
        dense_best = min(sampled_cost(F(j, 256)) for j in range(257))
        assert sampled_cost(lam) == error <= dense_best <= error+F(length, 512)
        # Exhaust the independent ternary weight grid too. Linear objectives
        # pair the largest p weights with +1 and the smallest p with -1.
        by_mass = {}
        for w in product((a, (a+b)//2, b), repeat=n):
            ordered = sorted(w)
            extreme = sum(ordered[n-p:])-sum(ordered[:p])
            t = sum(w)
            by_mass[t] = max(by_mass.get(t, 0), extreme)
        assert all(v == half_mass(n, a, b, t) for t, v in by_mass.items())
        # Feasible vector realizations with genuinely unknown masses and
        # zero-mean 2D deviations. The exact endpoint rows above attain E*.
        for _ in range(1200):
            w = [rng.uniform(a, b) for _ in range(n)]
            x = [rng.uniform(-1, 1) for _ in range(n)]
            y = [rng.uniform(-1, 1) for _ in range(n)]
            cx, cy = sum(x)/n, sum(y)/n
            offsets = [(u-cx, v-cy) for u, v in zip(x, y)]
            gain = radius/max((math.hypot(*v) for v in offsets), default=0) if n > 1 else 0
            t = sum(w)
            dx, dy = (gain*dot(w, col) for col in zip(*offsets))
            assert math.hypot(dx, dy) <= radius*half_mass(n, a, b, t)+1e-11
            actual = math.hypot((length*t+dx)/(z+t)-length*float(lam), dy/(z+t))
            assert actual <= float(error)+1e-12
            realized += 1
    assert realized == 10800
    assert minimax(5, 2, 2, 4, 0, 3)[2] == 0
    assert minimax(3, 0, 2, 1, 0, 1)[2] == F(2, 3)
    assert minimax(4, 2, 2, 3, 4, 0)[2] == 0
    masses, lam, error = minimax(4, F(99, 100), F(101, 100), 4, 10, 1)
    omit = F(sum((9, 9, 11, 11)), 4+4)
    assert len(masses) == 3 and omit == 5 and error < F(26, 1000) and omit/error > 190
    emit5 = max((half_mass(4, F(99, 100), F(101, 100), t)+abs(10*t-5*(4+t)))/(4+t)
                for t in masses)
    assert error <= emit5 < F(26, 1000)
    return (f'n=1..9, {realized} vector realizations. Quartet lambda={float(lam):.8f}, '
            f'error={float(error):.8f}, witness omission={float(omit):.1f} ({float(omit/error):.1f}x).')


def weighted_mean(w, values):
    total = math.fsum(w)
    return tuple(math.fsum(map(operator.mul, w, col))/total for col in zip(*values))


def compensation():
    hot = 256
    gap = .35
    shift = math.log(.1*hot/(8*32*math.cosh(gap)))
    summaries, weights, values = [], [hot], [(0., 0.)]
    for j in range(8):
        logits = [shift+(-1)**k*gap for k in range(32)]
        v = [(1., (-1)**j*.25+.04*(-1)**k) for k in range(32)]
        w = list(map(math.exp, logits))
        center = weighted_mean([1]*32, v)
        pred = 32*math.exp(math.fsum(logits)/32)
        radius = max(math.dist(center, x) for x in v)
        real = math.fsum(w)
        assert pred <= real <= pred*math.cosh(gap)+1e-14
        summaries.append((pred, center, radius))
        weights.extend(w)
        values.extend(v)
    t = math.fsum(weights[1:])
    assert math.isclose(t/hot, .1, abs_tol=1e-14)
    exact = weighted_mean(weights, values)
    pred, centers, _ = zip(*summaries)
    comp = weighted_mean((hot, *pred), ((0, 0), *centers))
    c = math.cosh(gap)
    cert = sum(p*(c*r+(c-1)*math.dist(m, comp)) for p, m, r in summaries)/(hot+sum(pred))
    actual, omit = math.dist(exact, comp), math.hypot(*exact)
    assert round(actual, 5) == .00499 and round(cert, 5) == .00870 and round(omit, 4) == .0909
    assert actual <= cert < .01 < omit
    # Adverse centroid control from R1c: exact weighted mean zero.
    assert 2*F(-1, 4)+F(1, 2)*1 == 0
    centroid, estimated_mass = (F(-1, 4)+1)/2, F(1, 10)/((2+F(1, 2))/2)
    assert centroid*estimated_mass/(1+estimated_mass) == F(1, 36)
    return f'  Eight cold tiles, T/Z_R=0.10, error={actual:.8f}, online cosh bound={cert:.8f}, omission={omit:.8f}.'


def omission_test(z, eps, lo, hi, ds):
    return sum(max(l*(d-eps), h*(d-eps)) for l, h, d in zip(lo, hi, ds)) <= eps*z


def omission_theorem():
    # A mixed-sign (d-eps) witness exercises both endpoint choices.
    z, ds, lo, hi = 4, (2, 0), (1, 1), (4, 3)
    eps = F(9, 10)
    assert omission_test(z, eps, lo, hi, ds)
    assert F(dot(hi, ds), z+sum(lo)) > eps
    for ds in product((0, 1, 3), repeat=3):
        lo, hi = (0, 1, 2), (3, 2, 5)
        # Aligned scalar deviations +d_i attain these actual output errors.
        worst = max(F(dot(w, ds), z+sum(w)) for w in product(*zip(lo, hi)))
        for eps in (F(0), worst-F(1, 1000), worst, worst+F(1, 1000)):
            if eps >= 0:
                assert omission_test(z, eps, lo, hi, ds) == (worst <= eps)


def gram(rows):
    out = []
    for row in rows:
        for u in out:
            row = combine(row, u, 1, -dot(row, u))
        out.append(unit(row))
    return out


def f32(x):
    return struct.unpack('=f', struct.pack('=f', x))[0]


def gqa_fixture(gaps, owner):
    # R1a's 2,048 selected tokens, two KV owners and 12 heads per owner.
    # The 256-dimensional unit queries absorb the main attention scale.
    rng = Random(5511+owner)
    n = 2048
    ids = list(range(4, n))
    Random(5510).shuffle(ids)
    assigned, start = [], 0
    for count in (32, 64, 96, 128, 96, 96)*4:
        assigned.append({ids[j % len(ids)] for j in range(start, start+count)})
        start += count
    assert set.union(*assigned) == set(ids)
    first = gram([gaussian(rng, 64) for _ in range(12)])
    second = gram([gaussian(rng, 192) for _ in range(12)])
    heads = [scale(a, .5)+scale(b, math.sqrt(.75)) for a, b in zip(first, second)]
    targets, anchor = [], sum(gaps)/2
    for hot in assigned[12*owner:12*owner+12]:
        target = [anchor-rng.uniform(*gaps) for _ in range(n)]
        for i in sorted(hot):
            target[i] = anchor-rng.uniform(.25, 2.75)
        target[:4] = [anchor-.1*i for i in range(4)]
        targets.append(target)
    center = scale(gaussian(rng, 256), 2)
    cols = list(zip(*heads))
    keys, proxies, radii, values, distances = [], [], [], [], []
    for row in zip(*targets):
        noise = scale(gaussian(rng, 256), rng.uniform(3, 8))
        coeff = [t-dot(h, noise) for t, h in zip(row, heads)]
        k = [x+dot(c, coeff) for x, c in zip(noise, cols)]
        step = f32(max(map(abs, k))/7)
        proxy = [step*round(x/step) for x in k]
        keys.append(k)
        proxies.append(proxy)
        radii.append(math.dist(k, proxy)+1e-10)
        value = combine(center, gaussian(rng, 256), 1, rng.uniform(.55, 1.45))
        values.append(value)
        distances.append(math.dist(value, center)+1e-10)
    return heads, keys, proxies, radii, values, distances, center, targets


def gqa(gaps, owner):
    heads, keys, proxies, radii, values, ds, center, targets = gqa_fixture(gaps, owner)
    n = len(keys)
    cols = list(zip(*values))
    tolerances = (.01, .001, .0001, .00001)
    omissions = {eps: [] for eps in tolerances}
    max_errors = dict.fromkeys(tolerances, 0.)
    max_bounds = max_errors.copy()
    for h, target in zip(heads, targets):
        exact = [dot(h, k) for k in keys]
        assert all(abs(x-y) < 1e-10 for x, y in zip(exact, target))
        mid = [dot(h, k) for k in proxies]
        assert all(abs(x-y) <= r for x, y, r in zip(exact, mid, radii))
        anchor = max(mid)
        weights = [math.exp(x-anchor) for x in exact]
        upper = [math.exp(x+r-anchor) for x, r in zip(mid, radii)]
        order = sorted(range(n), key=upper.__getitem__, reverse=True)
        total_weight = math.fsum(weights)
        y = [dot(weights, col)/total_weight for col in cols]
        mass, numer = [0.]*(n+1), [0.]*(n+1)
        for j in reversed(range(n)):
            i = order[j]
            mass[j] = mass[j+1]+upper[i]
            numer[j] = numer[j+1]+upper[i]*ds[i]
        # Every d_t > eps, hence the sharp division-free budget uses all U_t.
        # For an admitted suffix its worst ratio also occurs at U (cert < min d).
        assert min(ds) > max(tolerances)
        acc, z, target_index = [0.]*256, 0., 0
        for pos, i in enumerate(order, 1):
            w = weights[i]
            z += w
            acc = [a+w*v for a, v in zip(acc, values[i])]
            if pos % 8:
                continue
            retained = scale(acc, 1/z)
            delta = math.dist(retained, center)
            num = numer[pos]+mass[pos]*delta
            while target_index < len(tolerances):
                eps = tolerances[target_index]
                if num-eps*mass[pos] > eps*z:
                    break
                cert = num/(z+mass[pos])
                actual = math.dist(y, retained)
                assert actual <= cert <= eps
                max_errors[eps] = max(max_errors[eps], actual)
                max_bounds[eps] = max(max_bounds[eps], cert)
                omissions[eps].append(set(order[pos:]))
                target_index += 1
            if target_index == len(tolerances):
                break
        assert target_index == len(tolerances)
    stats = []
    universe = set(range(n))
    for eps in tolerances:
        masks = omissions[eps]
        assert len(masks) == 12
        shared = set.intersection(*masks)
        loads = set.union(*(universe-m for m in masks))
        assert shared == universe-loads
        pv = sum(map(len, masks))/(12*n)
        shared_skip = len(shared)/n
        assert shared_skip <= pv
        stats.append((pv, shared_skip, max_errors[eps], max_bounds[eps]))
    return stats


def exp_theorems():
    # Rational points on the unit circle let us check square-root constants
    # and both nondegenerate attaining rows with exact arithmetic.
    for slope in (F(1, 25), F(1, 5), F(1, 2), F(4, 5), F(9, 10)):
        eta = 2*slope/(1+slope**2)
        root = (1-slope**2)/(1+slope**2)
        a, b = 1-eta, 1+eta
        assert root > 0 and root**2 == a*b
        def shift(t):
            return b*t/(a*(1-t)+b*t)-t
        sd_coeff = eta/root
        diam_coeff = eta/(1+root)
        t = a/(a+b)
        assert shift(t) > 0 and shift(t)**2 == sd_coeff**2*t*(1-t)
        t = (root-a)/(b-a)
        assert shift(t) == diam_coeff
        if slope == F(1, 2):
            assert eta == F(4, 5) and t == F(1, 4)
            assert shift(t) == F(1, 2) > eta/(1+eta) == F(4, 9)
        for j in range(129):
            t = F(j, 128)
            diff = shift(t)
            assert diff <= diam_coeff
            assert diff*diff <= sd_coeff**2*t*(1-t)
            assert diff <= eta/a*2*t*(1-t)
        # MAD sharpness is a supremum. This is the exact shortfall for a
        # binary row of rare mass t. At t=0 both error and MAD are zero.
        prev = 0
        for k in range(1, 18):
            t = F(1, 10**k)
            ratio = shift(t)/(2*t*(1-t))
            assert ratio == eta/(a+2*eta*t)
            assert eta/a-ratio == 2*eta**2*t/(a*(a+2*eta*t))
            assert prev < ratio < eta/a
            prev = ratio
        assert eta/a-prev < F(1, 10**10)

    rng = Random(865436)
    w = [1, 2, 6, 5, 7, 4, 3]
    p = scale(w, 1/sum(w))
    values = [tuple(rng.uniform(-1, 1) for _ in range(3)) for _ in w]
    y = weighted_mean(w, values)
    dev = [math.dist(v, y) for v in values]
    diameter = max(math.dist(v, u) for v in values for u in values)
    eta = .8
    limit = min(eta/(1-eta)*dot(p, dev),
                eta/math.sqrt(1-eta**2)*math.sqrt(dot(p, [d*d for d in dev])),
                eta/(1+math.sqrt(1-eta**2))*diameter)
    def error(delta):
        return math.dist(weighted_mean([v*(1+d) for v, d in zip(p, delta)], values), y)
    # Varying one multiplier traces a segment between endpoint outputs.
    # Convexity of the norm gives a vertex maximizer, one coordinate at a
    # time. Cross-check all 128 squared errors with exact rational row data.
    weights_q = [F(z, sum(w)) for z in w]
    cols_q = [[F(x) for x in col] for col in zip(*values)]
    means_q = [dot(weights_q, col) for col in cols_q]
    eta_q = F(4, 5)
    max2, count = F(0), 0
    for choices in product((-1, 1), repeat=7):
        ids = [i for i, sign in enumerate(choices) if sign > 0]
        mass = sum(weights_q[i] for i in ids)
        tilted = [p_i*(1+sign*eta_q) for p_i, sign in zip(weights_q, choices)]
        denom = 1-eta_q+2*eta_q*mass
        assert sum(tilted) == denom
        displacement = [dot(tilted, col)/denom-y_j for col, y_j in zip(cols_q, means_q)]
        subset = [2*eta_q*sum(weights_q[i]*(col[i]-y_j) for i in ids)/denom
                  for col, y_j in zip(cols_q, means_q)]
        assert displacement == subset
        squared = dot(subset, subset)
        observed = error([sign*eta for sign in choices])
        assert abs(observed-math.sqrt(squared)) < 2e-15 and observed <= limit
        max2 = max(max2, squared)
        count += 1
    maximum = math.sqrt(max2)
    assert count == 128 and abs(maximum-.595611729480405) < 2e-15
    for _ in range(5000):
        assert error([rng.uniform(-eta, eta) for _ in w]) <= maximum
    return f'  Sharp MAD limit, attained SD and diameter. At eta=0.8, 1/2 > 4/9. Fixed-row 128-vertex max={maximum:.12f}.'


# Exact binary32 Horner coefficients from the Round 1c FA4 fractional exp2 core.
CUBIC = tuple(map(F, ('1', '0.695146143436431884765625', '0.227564394474029541015625',
                     '0.077119089663028717041015625')))


def cubic_certificate():
    # Integer enclosures for every 2^(i/n). The linear-interpolation remainder
    # for g=P(x)*2^(-x)-1 is <= sup|g''|/(8*n^2). On [0,1], |g''|<7.
    c0, c1, c2, c3 = CUBIC
    assert all(c > 0 for c in CUBIC) and sum(CUBIC) < 2
    assert c1+2*c2+3*c3 < 2 and 2*c2+6*c3 < 1
    depth, units = 13, 1 << 90
    n = 1 << depth
    root_lo = root_hi = 2*units
    for _ in range(depth):
        root_lo = math.isqrt(root_lo*units)
        root_hi = ceil_root(root_hi*units)
    lo = hi = units
    worst = F(0)
    for i in range(n+1):
        x = F(i, n)
        scaled = (c0+x*(c1+x*(c2+x*c3)))*units
        worst = max(worst, abs(scaled/lo-1), abs(scaled/hi-1))
        lo, hi = lo*root_lo//units, -(-hi*root_hi//units)
    real_eta = worst+F(7, 8*n*n)
    # All intermediates positive and normal. Three RN FMAs on represented
    # x contribute at most (1+2^-24)^3, by positivity of the Horner terms.
    fp_eta = (1+real_eta)*(1+F(1, 2**24))**3-1
    ceiling = F(8786, 10**8)
    assert 0 < real_eta < fp_eta <= ceiling
    return ceiling


def cubic_weight(x):
    e = math.floor(x)
    frac = F(x-e)
    val = CUBIC[-1]
    for c in reversed(CUBIC[:-1]):
        exact = c+frac*val
        power = exact.numerator.bit_length()-exact.denominator.bit_length()
        if F(2)**power > exact:
            power -= 1
        assert -126 <= power <= 127
        ulp = F(2)**(power-23)
        val = round(exact/ulp)*ulp  # a single exact nearest-even FMA
    return math.ldexp(float(val), e)


def flash_rows():
    eta = float(cubic_certificate())
    for gap in (0, 8, 16):
        logits = [0.] + [-gap-((i*13) % 31+.25)/32 for i in range(1, 32)]
        w = [2.**x for x in logits]
        wh = list(map(cubic_weight, logits))
        assert max(abs(h/x-1) for h, x in zip(wh, w)) <= eta
        values = [(math.cos(i), math.sin(i)) for i in range(32)]
        p = scale(w, 1/math.fsum(w))
        y = weighted_mean(w, values)
        error = math.dist(weighted_mean(wh, values), y)
        d = [math.dist(v, y) for v in values]
        mad = eta/(1-eta)*dot(p, d)
        sd = eta/math.sqrt(1-eta**2)*math.sqrt(dot(p, [x*x for x in d]))
        standard = 2*eta/(1-eta)*max(math.hypot(*v) for v in values)
        assert error <= min(mad, sd) <= max(mad, sd) <= standard
    assert round(standard/sd, 1) == 75.6 and round(standard/mad) == 2509
    return (f'  FA4 cubic fractional exp2 with 3 RN-FMAs, eta <= {eta:.8f}. '
            f'Sharp row tightening SD={standard/sd:.1f}x MAD={standard/mad:,.0f}x.')


def shell_support(a, b, n, c, s, r_min, r_max):
    """a is the axial dot, b the perpendicular norm, n the query norm."""
    g = n if a >= n*c else a*c+b*s
    return g*(r_max if g >= 0 else r_min)


def cap_theorems():
    # Rational Pythagorean directions keep all algebra and witnesses exact.
    queries = [(0, 0, 0), (0, 5, 5), (5, 0, 5), (-5, 0, 5)]
    for i in range(1, 12):
        for j in range(1, i):
            queries.extend((sign*(i*i-j*j), 2*i*j, i*i+j*j) for sign in (-1, 1))
    for c, s in ((F(4, 5), F(3, 5)), (F(3, 5), F(4, 5)), (F(12, 13), F(5, 13))):
        for a, b, n in queries:
            assert a*a+b*b == n*n
            for r_min, r_max in ((0, 1), (1, 1), (F(7, 8), F(9, 8)), (0, 0)):
                bound = shell_support(a, b, n, c, s, r_min, r_max)
                axis, tangent = (F(a, n), F(b, n)) if n and a >= n*c else (c, s)
                r = r_max if a*axis+b*tangent >= 0 else r_min
                assert axis >= c and axis**2+tangent**2 == 1
                assert r*(a*axis+b*tangent) == bound
                # Independent admissible rays via rational tan(beta/2).
                for j in range(9):
                    t = F(j, 8)*s/(1+c)
                    x, y = (1-t*t)/(1+t*t), 2*t/(1+t*t)
                    assert x >= c and x*x+y*y == 1
                    assert max(rr*(a*x+b*y) for rr in (r_min, r_max)) <= bound
            surface = shell_support(a, b, n, c, s, 1, 1)
            ball = a*c+n*s
            # On the rim the ball gap is s*(n-b). On the interior branch
            # a>=n*c implies gap >= n*(c^2+s-1) = n*s*(1-s)>0 for n>0.
            assert (surface == ball) == (a == 0)
            assert (surface < ball) == (a != 0)
            assert (surface <= 0) == (a <= -n*s)
            assert (ball <= 0) == (a <= -n*s/c)
    # For a unit query the ball threshold is attainable at 45 degrees only
    # at the antipode. For wider acute caps it is outside [-1,1].
    assert F(3, 5)/F(4, 5) < 1 and F(4, 5)/F(3, 5) > 1
    # At 45 degrees both rim scores, multiplied by sqrt(2), reduce to
    # a+b (cap) and a+n (ball). At the antipode only the latter equals 0.
    assert -4+3 < 0 < -4+5 and -5+5 == 0
    wide_c, wide_s = F(3, 5), F(4, 5)
    assert shell_support(-4, 3, 5, wide_c, wide_s, 1, 1) == 0 < -4*wide_c+5*wide_s
    c, s = math.sqrt(3)/2, .5
    assert shell_support(-1, 0, 1, c, s, 0, 1) == 0 > -c+s
    assert shell_support(-1, 0, 1, c, s, 1, 1) == -c
    return 'Shell extrema attained. The fixed-radius ball gap is strict off the equator. The solid cone contains the origin.'


def angular_search():
    rng = Random(2222)
    dim, groups, per_group = D, 256, 64
    axes = [gaussian(rng, dim) for _ in range(groups)]
    keys, centers, shells = [], [], []
    for axis in axes:
        directions, radii = [], []
        for _ in range(per_group):
            noise = gaussian(rng, dim)
            tangent = unit(combine(noise, axis, 1, -dot(noise, axis)))
            angle = rng.uniform(.016, .055)
            v = combine(axis, tangent, math.cos(angle), math.sin(angle))
            key = scale(v, rng.uniform(.985, 1.015))
            r = norm(key)
            directions.append(scale(key, 1/r))
            radii.append(r)
            keys.append(key)
        # Preassigned planted angular clusters; fit the shell to the keys.
        center = unit([sum(x) for x in zip(*directions)])
        c = min(dot(center, v) for v in directions)-1e-13
        centers.append(center)
        shells.append((c, math.sqrt(1-c*c), min(radii)-1e-13, max(radii)+1e-13))
    assert len(keys) == 16384 and len(centers) == 256
    visits = {16: [], 32: [], 64: []}
    for topic in (0, 1):
        q = [unit(combine(axes[topic], gaussian(rng, dim), 1, .35)) for _ in range(4)]
        us = list(zip(*(subset_sums(col) for col in zip(*q))))
        lengths = list(map(norm, us))
        def score(i):
            return relu_score(dot(h, keys[i]) for h in q)
        dense = [score(i) for i in range(len(keys))]
        bounds, balls = [], []
        for g, (axis, (c, s, r_lo, r_hi)) in enumerate(zip(centers, shells)):
            cap = ball = 0.
            for u, n in zip(us, lengths):
                a = dot(axis, u)
                b = math.sqrt(max(0., n*n-a*a))
                cap = max(cap, shell_support(a, b, n, c, s, r_lo, r_hi))
                ball = max(ball, r_hi*(a*c+n*s))
            assert max(dense[g*per_group:(g+1)*per_group]) <= cap+1e-11 <= ball+2e-11
            bounds.append(cap+1e-11)
            balls.append(ball+1e-11)
        for count, results in visits.items():
            members = (g*per_group+j for g in range(groups) for j in range(count))
            gold = top_ids(dense, members)
            trial = []
            for limits in (bounds, balls):
                heap = []
                seen = 0
                for g in sorted(range(groups), key=limits.__getitem__, reverse=True):
                    if len(heap) == TOP and limits[g] < heap[0][0]:
                        break
                    for i in range(g*per_group, g*per_group+count):
                        item = (score(i), -i)
                        seen += 1
                        if len(heap) < TOP:
                            heapq.heappush(heap, item)
                        elif item > heap[0]:
                            heapq.heapreplace(heap, item)
                assert [-v for _, v in sorted(heap, reverse=True)] == gold
                trial.append(seen)
            results.append(trial)
    # A finite-size visit comparison on these topic queries.
    cap_rates = [sum(v[0] for v in trials)/(2*count*groups) for count, trials in visits.items()]
    assert cap_rates[0] > cap_rates[1] > cap_rates[2]
    final = visits[64]
    assert all(v[0] < .15*len(keys) for v in final)
    return (f'  256 angular clusters at 4096/8192/16384 keys, mean cap visits '
            f'{cap_rates[0]:.2%}/{cap_rates[1]:.2%}/{cap_rates[2]:.2%}. '
            f'Final cap/ball counts {final[0][0]}/{final[0][1]} and {final[1][0]}/{final[1][1]}.')


FREQ = tuple(10**(-7*j/32) for j in range(32))


@lru_cache(maxsize=8192)
def angles(pos):
    return [(math.cos(pos*f), math.sin(pos*f)) for f in FREQ]


def rope(x, pos):
    out = x[:]
    for j, (c, s) in enumerate(angles(pos)):
        a, b = x[2*j:2*j+2]
        out[2*j], out[2*j+1] = c*a-s*b, s*a+c*b
    return out


def rank16_basis(rows):
    # R1a's four deflated power iterations per column, with its FLOP ledger.
    cols = list(zip(*rows))
    cov = [[0.]*D for _ in cols]
    for i in range(D):
        for j in range(i+1):
            cov[i][j] = cov[j][i] = dot(cols[i], cols[j])
    cost = (D*(D+1)//2)*2*len(rows)
    rng, basis = Random(33), []
    for _ in range(16):
        v = gaussian(rng, D)
        cost += 3*D+1
        for _ in range(4):
            v = [dot(c, v) for c in cov]
            cost += 2*D*D
            for u in basis:
                v = combine(v, u, 1, -dot(v, u))
                cost += 4*D
            v = unit(v)
            cost += 3*D+1
        for u in basis:
            v = combine(v, u, 1, -dot(v, u))
            cost += 4*D
        basis.append(unit(v))
        cost += 3*D+1
    assert all(abs(dot(u, v)-(i == j)) < 2e-12 for i, u in enumerate(basis) for j, v in enumerate(basis))
    return basis, cost


def rank16_refutation():
    rng = Random(1101)
    n, blocks, rank = 64, 2048, 16
    keys = [rope(gaussian(rng, D), 4*i) for i in range(blocks)]
    topics = gram([[x*(.018 if j < 40 else 1) for j, x in enumerate(gaussian(rng, D))]
                   for _ in range(rank)])
    cols = list(zip(*topics))
    rows = []
    for i in range(n):
        q = []
        for _ in range(4):
            weights = gaussian(rng, rank)
            mixture = [dot(weights, c) for c in cols]
            x = unit(combine(mixture, gaussian(rng, D), math.sqrt(1-.037), math.sqrt(.037)))
            q.append(rope(x, 2000+i))
        rows.append(q)
    flat = [h for row in rows for h in row]
    basis, build = rank16_basis(flat)
    basis_cols = list(zip(*basis))
    def project(x):
        return [dot(x, b) for b in basis]
    zk = [project(k) for k in keys]
    rk = [math.sqrt(max(0., dot(k, k)-dot(z, z)))+6e-7*norm(k) for k, z in zip(keys, zk)]
    zq = [[project(h) for h in row] for row in rows]
    energy = sum(dot(h, h)-dot(z, z) for row, pr in zip(rows, zq) for h, z in zip(row, pr))/(4*n)
    assert round(100*energy, 4) == 3.0566
    # Rebuild the bank and test a narrow bracket of residual energy percentages.
    # Projected dots stay fixed. At desired fraction e, rescale q_perp by t.
    percents = (.24763804, .24763806)
    ts = [math.sqrt(p*(1-energy)/((100-p)*energy)) for p in percents]
    counts = [0, 0]
    for row, proj in zip(rows, zq):
        rem = [[x-dot(z, c) for x, c in zip(h, basis_cols)] for h, z in zip(row, proj)]
        radii = [norm(u)+1e-10 for u in zip(*(subset_sums(col) for col in zip(*rem)))]
        limits = [([], [], []) for _ in ts]
        for k, z, rad in zip(keys, zk, rk):
            heads = [dot(h, z) for h in proj]
            true_heads = [dot(h, k) for h in row]
            centers = subset_sums(heads)
            widths = scale(radii, rad)
            for t, (lo, hi, exact) in zip(ts, limits):
                ws = scale(widths, t)
                lo.append(max(0, max(map(operator.sub, centers, ws)))-1e-10)
                hi.append(max(0, max(map(operator.add, centers, ws)))+1e-10)
                exact.append(relu_score(p+t*(v-p) for p, v in zip(heads, true_heads)))
        for j, (lo, hi, exact) in enumerate(limits):
            assert all(l <= x <= h for l, h, x in zip(lo, hi, exact))
            counts[j] += refine_intervals(exact, lo, hi, top_ids(exact))
    fixed = (build+blocks*(2*D*rank+2*D+2*rank+5)+4*n*(4*D*rank+D)
             +n*(11*D+15*(2*D+2))+n*blocks*(8*rank+11+15*3+2))
    dense = 2*n*blocks*4*D
    assert counts == [89564, 89565]
    assert fixed+counts[0]*8*D < dense <= fixed+counts[1]*8*D
    assert 100*energy > 12*percents[1]
    return (f'M1 rank-16 prefill breaks even in [{percents[0]:.8f}, {percents[1]:.8f}]% residual energy. '
            f'{counts[0]:,}/{counts[1]:,} ambiguous, original {100*energy:.4f}% loses.')


def drift_refutation():
    # R1a's matched fast energy, 8 fast RoPE pairs, 48 drifting 16-key pages.
    rng = Random(3311)
    energies = (.25, .50)
    totals = [[0.]*3 for _ in energies]
    for page in range(48):
        start = 64*page
        mid = start+30
        bf, bs = gaussian(rng, 16), gaussian(rng, 112)
        fast, slow, at_mid = [], [], []
        for j in range(16):
            raw = unit(combine(bf, gaussian(rng, 16), 1, .55))+unit(combine(bs, gaussian(rng, 112), 1, .55))
            post = rope(raw, start+4*j)
            fast.append(post[:16])
            slow.append(post[16:])
            at_mid.append(rope(raw, mid)[16:])
        cf, cs, cm = ([sum(x)/16 for x in zip(*coords)] for coords in (fast, slow, at_mid))
        distances = [(math.dist(v, cf)**2, math.dist(w, cs)**2) for v, w in zip(fast, slow)]
        rs = math.sqrt(max(s for _, s in distances))
        rm = max(math.dist(v, cm) for v in at_mid)
        moving = [rope([0.]*16+cm, start+4*j-mid)[16:] for j in range(16)]
        pair_r = [max(math.hypot(v[2*j], v[2*j+1]) for v in fast) for j in range(8)]
        q = [rope(gaussian(rng, 16)+gaussian(rng, 112), 64*48+page) for _ in range(4)]
        us = list(zip(*(subset_sums(col) for col in zip(*q))))
        for e, total in zip(energies, totals):
            r = math.sqrt(max(e*f+(1-e)*s for f, s in distances))
            full = band = midpoint = 0.
            for u in us:
                uf, uslow = u[:16], u[16:]
                f, s = dot(uf, cf), dot(uslow, cs)
                cap = sum(math.hypot(uf[2*j], uf[2*j+1])*v for j, v in enumerate(pair_r))
                full = max(full, e*f+(1-e)*s+r*math.sqrt(e*dot(uf, uf)+(1-e)*dot(uslow, uslow)))
                band = max(band, e*cap+(1-e)*(s+norm(uslow)*rs))
                midpoint = max(midpoint, e*cap+(1-e)*(max(dot(uslow, x) for x in moving)+norm(uslow)*rm))
            actual = max(relu_score(e*dot(h[:16], f)+(1-e)*dot(h[16:], s) for h in q)
                         for f, s in zip(fast, slow))
            assert actual <= min(full, band, midpoint)+1e-10
            for j, x in enumerate((full, band, midpoint)):
                total[j] += x
    ratios = [(b/f, m/f) for f, b, m in totals]
    assert [[round(x, 4) for x in row] for row in ratios] == [[1.0536, 1.0568], [1.1177, 1.1195]]
    return (f'M3 content-drift split/full and midpoint/full at 25% fast energy '
            f'{ratios[0][0]:.4f}/{ratios[0][1]:.4f}, at 50% {ratios[1][0]:.4f}/{ratios[1][1]:.4f}.')


def main():
    if not __debug__:
        raise SystemExit('Run without -O so the verification assertions execute.')
    # Independent banks and KV owners run in parallel. Only the parent emits
    # output, in fixed experiment order. Every future is consumed before PASS.
    crests = (0, 2.5, 4, 6, 8, 10)
    with ProcessPoolExecutor(max_workers=6) as pool:
        m1 = pool.submit(rank16_refutation)
        quant = {c: pool.submit(quant_geometry, c, 65536) for c in (0, 8, 10, 6)}
        heads = {(gaps, owner): pool.submit(gqa, gaps, owner)
                 for gaps in ((5, 30), (20, 30)) for owner in range(2)}
        for c in (2.5, 4):
            quant[c] = pool.submit(quant_geometry, c, 65536)
        search = pool.submit(angular_search)
        drift = pool.submit(drift_refutation)
        print('QSAMoonshotHadamardQuant')
        print(hadamard_theorems())
        print('Each 262,144-token bank has 512 base directions times 128 distinct Walsh sign modulations.')
        print('Prunes use 512 exactly scored proxy seeds. INT8 uses water-fill. INT4 pairs give midpoint L2 / water-fill.')
        print('Sign-only uses the oracle cutoff. INT3 raw/HD bytes use the two-sided nearest-code selector and 8 bytes of metadata.')
        for c in crests:
            print(quant[c].result())
        print('QSAMoonshotMinimaxTile')
        print(tile_theorems())
        print(compensation())
        print('QSAMoonshotSoftmaxBounds')
        omission_theorem()
        print('Division-free omission agrees with every tested endpoint box, including the naive-ratio counterexample.')
        for gaps in ((5, 30), (20, 30)):
            owners = [heads[gaps, owner].result() for owner in range(2)]
            for j, eps in enumerate((.01, .001, .0001, .00001)):
                pv, shared, errors, certs = zip(*(owner[j] for owner in owners))
                pv_mean, shared_mean = sum(pv)/2, sum(shared)/2
                assert max(errors) <= max(certs) <= eps and shared_mean < pv_mean
                if eps == .00001:
                    if gaps == (5, 30):
                        assert .53 <= pv_mean < .54
                    else:
                        assert .95 <= pv_mean < .96
                print(f'  GQA 12:1 gaps={gaps[0]}..{gaps[1]} eps={eps:g} PV skipped={pv_mean:.2%} '
                      f'shared V skipped={shared_mean:.2%} max error/bound={max(errors):.3g}/{max(certs):.3g}')
        print(exp_theorems())
        print(flash_rows())
        print('QSAMoonshotSphericalCap')
        print(cap_theorems())
        print(search.result())
        print('Refutation witnesses')
        print(m1.result())
        print(drift.result())
    print('PASS - all theorem, counterexample, enclosure and top-512 ID checks passed.')


if __name__ == '__main__':
    main()
