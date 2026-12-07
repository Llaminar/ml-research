"""Deterministic QFN Tracks 38–40 verification. Python 3.10+, standard library only.

Dyadic scores, finite probability laws, and matrix certificates use exact arithmetic.
Positive rational series enclose the Bessel coefficients and certify degree selection.
The unit-circle attention and rotated shift experiments use binary64.
"""
import cmath
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product


HEADS = range(12)
LENGTHS = (1024, 4096, 65536, 262144)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def float_dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def matvec(matrix, v):
    return [dot(row, v) for row in matrix]


def matmul(a, b):
    columns = list(zip(*b, strict=True))
    return [[dot(row, col) for col in columns] for row in a]


def rank(matrix):
    """Forward elimination over the rationals, including skipped pivot columns."""
    rows = [list(map(Fraction, row)) for row in matrix]
    pivot = 0
    for j in range(len(rows[0])):
        i = next((i for i in range(pivot, len(rows)) if rows[i][j]), None)
        if i is None:
            continue
        rows[pivot], rows[i] = rows[i], rows[pivot]
        for row in rows[pivot + 1:]:
            if row[j]:
                factor = row[j] / rows[pivot][j]
                for k in range(j, len(row)):
                    row[k] -= factor * rows[pivot][k]
        pivot += 1
    return pivot


# Track 38. Integer scores are in units of ln(2), weights in units of 1/64,
# and scalar values in units of 1/4. Repeated one-hot keys have identical logits.
def class_scores(owner, head, pattern):
    scores = [-(2, 4, 6)[(c + owner) % 3] for c in range(16)]
    if pattern in ("identical", "mixed"):
        scores[0] = 0
    if pattern == "mixed":
        scores[1 + head] = -1
    if pattern == "disjoint":
        scores[1 + head] = 0
    if pattern == "flat":
        scores = [0] * 16
    # A common shift preserves weights and exercises a distinct maximum per sibling.
    return [s + 2 * head - owner for s in scores]


def taylor4(x):
    return sum(x**k / math.factorial(k) for k in range(5))


def tropical_row(scores, counts, values, expanded):
    maximum = max(s for s, n in zip(scores, counts) if n)
    heavy = [s >= maximum - 1 for s in scores]
    weights = [1 << (6 + s - maximum) for s in scores]
    assert heavy == [w >= 32 for w in weights]
    masses = [n * w for n, w in zip(counts, weights)]
    h = sum(n for n, keep in zip(counts, heavy) if keep)
    t = sum(counts) - h
    a = sum(m for m, keep in zip(masses, heavy) if keep)
    z = sum(masses)
    b = z - a
    assert a >= 64 + (h - 1) * 32 and a <= z <= a + 32 * t
    assert b < 32 * t if t else b == 0
    numerator = dot(masses, values)
    heavy_num = sum(m * v for m, v, keep in zip(masses, values, heavy) if keep)
    y = Fraction(numerator, 4 * z)
    y_heavy = Fraction(heavy_num, 4 * a)
    y_tail = Fraction(numerator - heavy_num, 4 * b) if b else 0
    omitted = abs(y - y_heavy)
    diameter = Fraction(max(values) - min(values), 4)
    assert omitted == Fraction(b, z) * abs(y_tail - y_heavy) <= diameter * b / z
    # Assign opposite endpoints to the two sets to attain the omission bound.
    assert Fraction(dot(masses, [0 if keep else 1 for keep in heavy]), z) == Fraction(b, z)
    if expanded is not None:
        assert sum(weights[c] for c in expanded) == z
        weighted_values = [w * v for w, v in zip(weights, values)]
        assert sum(weighted_values[c] for c in expanded) == numerator

    constant = [m if keep else n for m, n, keep in zip(masses, counts, heavy)]
    constant_err = abs(y - Fraction(dot(constant, values), 4 * sum(constant)))
    assert constant_err <= diameter * (z - sum(constant)) / z <= diameter * Fraction(31*b, 32*z)

    # e^(-W) = 1/64 and W - tau = 5 ln(2). Use the same weight units as above.
    log2 = math.log(2)
    rho = 1 - taylor4(5 * log2) / 32
    proxy = []
    for s, n, w, keep in zip(scores, counts, weights, heavy):
        p = w if keep else taylor4((6 + s - maximum) * log2)
        assert 0 <= w - p <= rho * w
        proxy.append(n * p)
    p_mass = math.fsum(proxy)
    proxy_err = abs(float(y) - float_dot(proxy, values) / (4 * p_mass))
    residual = float(diameter) * (z - p_mass) / z
    assert proxy_err <= residual + 2e-15 and residual <= float(diameter * b / z) * rho + 2e-15
    return heavy, (omitted, constant_err, proxy_err)


def shared_reads(masks, counts, pattern):
    incidence = [sum(column) for column in zip(*masks, strict=True)]
    union = sum(n for n, degree in zip(counts, incidence) if degree)
    edges = sum(dot(mask, counts) for mask in masks)
    assert edges == dot(counts, incidence) and union <= edges <= 12 * union
    assert (edges == 12 * union) == all(mask == masks[0] for mask in masks)
    n = sum(counts)
    expected = {"identical": (1, 12), "mixed": (13, 24),
                "disjoint": (12, 12), "flat": (n, 12 * n)}
    assert (union, edges) == expected[pattern]
    # Read cost 16, evaluation cost 1. Check routing overhead at the strict crossover.
    boundary = 16 * (edges - union) - (12 * union - edges)
    for overhead in {0, max(0, boundary - 1), max(0, boundary), max(0, boundary + 1)}:
        assert (16 * union + 12 * union + overhead < 17 * edges) == (overhead < boundary)
    return Fraction(edges, union)


def apsp_ratio(n):
    """Certify both rounding endpoints by raising positive rationals to power 50000."""
    with localcontext() as ctx:
        ctx.prec = 50
        ratio = Decimal(n) ** (Decimal(49971) / 50000) / 256
        millionths = round(ratio * 10**6)
    lo, hi = (Fraction((2 * millionths + sign) * 256, 2 * 10**6) for sign in (-1, 1))
    power = n**49971
    assert lo.numerator**50000 < power * lo.denominator**50000
    assert power * hi.denominator**50000 < hi.numerator**50000
    return f"{ratio:.6f}"


def tropical_sweep():
    print("       N  head-rows    omit max   const upper   degree-4 max   cut rank    3sum-apsp ratio")
    expected_omit = ("1.238497", "1.247103", "1.249819", "1.249955")
    expected_ratio = ("3.983951", "15.922997", "254.358589", "1016.616615")
    reuse = {}
    for index, length in enumerate(LENGTHS):
        peaks = [0, 0, 0]
        rows = 0
        repeat_count = (length - 13 + 2) // 3
        classes = bytes(range(13)) + (bytes((13, 14, 15)) * repeat_count)[:length-13]
        for n in (13, length // 4, length // 2, length):
            cycles, extra = divmod(n - 13, 3)
            counts = [1] * 13 + [cycles + (j < extra) for j in range(3)]
            assert counts == [classes.count(c, 0, n) for c in range(16)]
            for owner, pattern in product(range(2), ("identical", "mixed", "disjoint", "flat")):
                values = [(5 * c + 7 * owner) % 9 - 4 for c in range(16)]
                masks = []
                for head in HEADS:
                    expand = n == length and pattern == "mixed" and head in (0, 11)
                    mask, errors = tropical_row(class_scores(owner, head, pattern), counts,
                                                values, classes if expand else None)
                    masks.append(mask)
                    peaks = list(map(max, peaks, errors))
                    rows += 1
                reuse[pattern] = shared_reads(masks, counts, pattern)
        assert rows == 384 and f"{float(peaks[0]):.6f}" == expected_omit[index]
        assert peaks[1] == Fraction(13557, 22952) and f"{peaks[2]:.6f}" == "0.044733"
        const_upper = Decimal(math.ceil(peaks[1] * 10**6)).scaleb(-6)
        assert const_upper == Decimal("0.590668")
        ratio = apsp_ratio(length)
        assert ratio == expected_ratio[index]
        # Distinct residues certify distinct integer Vandermonde nodes 256^t.
        nodes = set()
        node = 1
        for _ in range(length // 2):
            nodes.add(node)
            node = node * 256 % 998244353
        assert len(nodes) == length // 2
        print(f"  {length:6} {rows:10} {float(peaks[0]):11.6f} {const_upper:13.6f}"
              f" {peaks[2]:14.6f} {len(nodes):10} {ratio:>18}")
    assert 256**49971 < 256**50000 < 257**49971
    print("  Constant maximum 13557/22952, rounded upward in the table.")
    print("  KV reads (incidences/union)  " + ", ".join(f"{s} {v}x" for s, v in reuse.items()))
    print("  3sum-apsp crossover  256^49971 < 256^50000 < 257^49971")


def swap_and_cut():
    bits = list(product((0, 1), repeat=2))
    singlet = (0, 1, -1, 0)
    for i, j in product(range(4), repeat=2):
        projector = Fraction(singlet[i] * singlet[j], 2)
        assert int(bits[i] == bits[j][::-1]) == (i == j) - 2 * projector

    r = Fraction(1, 16)
    cut = []
    for t in range(7):
        past = [r ** ((t - j)**2) for j in range(7)]
        z = sum(past) + 8 * sum(past[:t + 1])  # Future keys through query t are visible.
        row = [w / z for w in past]
        node = r ** (-2 * t)
        assert row == [r**(t*t) / z * r**(j*j) * node**j for j in range(7)]
        assert 2 * row[t] - sum(row) >= Fraction(13, 153)
        cut.append(row)
    assert rank(cut) == 7
    for signs in product((-1, 1), repeat=7):
        assert min(map(abs, matvec(cut, signs))) >= Fraction(13, 153)
    print("  SWAP 16/16 entries, causal Vandermonde rank 7/7, margin >= 13/153 on 128 signs")


# Track 39. Positive series give rational enclosures even for cancellations at t = 1.
def series_interval(first, ratio, terms):
    """Consecutive term ratios decrease. Bound the omitted tail geometrically."""
    total = 0
    term = first
    for j in range(terms):
        total += term
        term *= ratio(j)
    last_ratio = ratio(terms)
    assert 0 <= last_ratio < 1
    return total, total + term / (1 - last_ratio)


def bessel_table(width):
    half = width / 2
    intervals = []
    for m in range(17):
        first = half**m / math.factorial(m)
        lo, hi = series_interval(first, lambda j: half**2 / ((j+1) * (j+m+1)), 48)
        scale = 2 if m else 1
        intervals.append((scale * lo, scale * hi))
    exp_lo, exp_hi = series_interval(Fraction(1), lambda j: width / (j+1), 100)
    # delta_p = e^B - sum_{m<=p} coeff[m], attained at t=1. For s=delta_p e^B,
    # s/(1+sqrt(1-s^2)) <= eps iff s <= 2 eps/(1+eps^2), on 0 <= s < 1.
    eps = Fraction(1, 10000)
    cutoff = 2 * eps / (1 + eps**2)
    sum_lo = sum_hi = 0
    tails, qualifies = [], []
    for lo, hi in intervals:
        sum_lo += lo
        sum_hi += hi
        tail_lo, tail_hi = exp_lo - sum_hi, exp_hi - sum_lo
        assert 0 < tail_lo <= tail_hi and tail_hi - tail_lo < Fraction(1, 10**80)
        assert tail_hi * exp_hi <= cutoff or tail_lo * exp_lo > cutoff
        qualifies.append(tail_hi * exp_hi <= cutoff)
        tails.append(float(tail_hi))
    return [(lo + hi) / 2 for lo, hi in intervals], tails, qualifies.index(True)


def clenshaw(coeff, x):
    b1 = b2 = 0.0
    for c in coeff[:0:-1]:
        b1, b2 = c + 2 * x * b1 - b2, b1
    return coeff[0] + x * b1 - b2


def cheb_monomials(coeff):
    """Expand sum c_m T_m(x) via T_(m+1) = 2x T_m - T_(m-1)."""
    poly = [0] * len(coeff)
    poly[0] = coeff[0]
    prev, cur = [1], [0, 1]
    for c in coeff[1:]:
        for j, a in enumerate(cur):
            poly[j] += c * a
        nxt = [0] + [2 * a for a in cur]
        for j, a in enumerate(prev):
            nxt[j] -= a
        prev, cur = cur, nxt
    return poly


def horner(coeff, x):
    acc = 0
    for c in reversed(coeff):
        acc = acc * x + c
    return acc


def monomials(point, degree):
    x, y = point
    return [x**j * y**(m-j) for m in range(degree+1) for j in range(m+1)]


def feature_coeff(poly):
    return [c * math.comb(m, j) for m, c in enumerate(poly) for j in range(m+1)]


def prefix_states(keys, values, degree):
    size = math.comb(degree + 2, 2)
    numer, mass = [0] * size, [0] * size
    for key, value in zip(keys, values, strict=True):
        for j, feature in enumerate(monomials(key, degree)):
            numer[j] += feature * value
            mass[j] += feature
        yield numer, mass


def fraction_prefix():
    c = Fraction(3, 7)
    poly = [2, Fraction(-1, 3), Fraction(1, 2), 0, Fraction(1, 5)]
    shifted = [sum(poly[m] * math.comb(m, j) * (-c)**(m-j) for m in range(j, 5))
               for j in range(5)]
    coeff = feature_coeff(shifted)
    keys = [(Fraction(i-4, 7), Fraction(i % 5 - 2, 3)) for i in HEADS]
    values = [Fraction(i % 7 - 3, 5) for i in HEADS]
    pairs = 0
    for i, (numer, mass) in enumerate(prefix_states(keys, values, 4)):
        for h in HEADS:
            q = (Fraction(h-6, 5), Fraction(i+h-9, 11))
            psi = [a * b for a, b in zip(coeff, monomials(q, 4))]
            weights = [horner(poly, dot(q, k) - c) for k in keys[:i+1]]
            assert (dot(psi, numer), dot(psi, mass)) == (dot(weights, values[:i+1]), sum(weights))
            pairs += 1
    assert pairs == 144
    print("  Shifted Fraction polynomial  144/144 prefix numerator and mass pairs equal")


def circle_sweep(width, degree, coeff, delta):
    angles = [math.tau * ((17 * i) % 40) / 40 for i in range(40)]
    keys = [(math.cos(a), math.sin(a)) for a in angles]
    values = [((7 * j) % 19 - 9) / 9 for j in range(40)]
    coeff = coeff[:degree+1]
    features = list(map(float, feature_coeff(cheb_monomials(coeff))))
    cheb = list(map(float, coeff))
    taylor = [width**m / math.factorial(m) for m in range(degree+1)]
    s = delta * math.exp(width)
    cheb_err = taylor_err = prefix_err = 0.0
    min_weight = math.inf
    for i, (numer, mass) in enumerate(prefix_states(keys, values, degree)):
        visible = values[:i+1]
        for h in HEADS:
            angle = angles[i] + math.tau * h / 12
            query = (math.cos(angle), math.sin(angle))
            dots = [dot(query, k) for k in keys[:i+1]]
            exact = [math.exp(width * x) for x in dots]
            weights = [clenshaw(cheb, x) for x in dots]
            approx = [horner(taylor, x) for x in dots]
            target = float_dot(exact, visible) / math.fsum(exact)
            assert math.fsum(weights) != 0 and min(approx) > 0
            dense = float_dot(weights, visible) / math.fsum(weights)
            psi = [a * b for a, b in zip(features, monomials(query, degree))]
            prefix = float_dot(psi, numer) / float_dot(psi, mass)
            min_weight = min(min_weight, min(weights))
            prefix_err = max(prefix_err, abs(prefix - dense))
            cheb_err = max(cheb_err, abs(dense - target))
            taylor_err = max(taylor_err, abs(float_dot(approx, visible) / math.fsum(approx) - target))
            # Thirty-two ulps of the endpoint scale cover binary64 evaluation at |x| ~ 1.
            slack = 32 * math.ulp(math.exp(width))
            assert all(abs(a-b) <= delta + slack for a, b in zip(weights, exact))
    assert prefix_err < 1e-14, (width, degree, prefix_err)
    if s < 1:
        assert min_weight > 0 and cheb_err <= 2 * s / (1 + math.sqrt(1-s*s)) + 3e-15
    return cheb_err, taylor_err, prefix_err, min_weight


def chebyshev_sweep():
    print("    B   p    uniform tail    Cheb output err   Taylor output err")
    # Rounded dense-output measurements from the survey's 40-token fixture.
    reference = {
        (0.5, 4): (6.238e-6, 7.790e-5), (1, 8): (4.799e-9, 6.419e-7),
        (2, 8): (2.373e-6, 1.782e-4), (3, 4): (0.04247, 0.12225),
        (4, 4): (0.17492, 0.28142), (4, 8): (0.002160, 0.01831),
        (4, 12): (1.090e-6, 2.877e-4), (4, 16): (4.767e-10, 1.344e-6),
    }
    degrees, negative = [], []
    max_gap = 0.0
    for i in range(1, 9):
        width = Fraction(i, 2)
        coeff, tails, first = bessel_table(width)
        degrees.append(first)
        if width not in (0.5, 1, 2, 3, 4):
            continue
        for p in (4, 8, 12, 16):
            err, terr, gap, minimum = circle_sweep(float(width), p, coeff, tails[p])
            if (width, p) in reference:
                ref_cheb, ref_taylor = reference[width, p]
                assert math.isclose(err, ref_cheb, rel_tol=5e-4)
                assert math.isclose(terr, ref_taylor, rel_tol=5e-4)
            max_gap = max(max_gap, gap)
            if p == 4 and width in (3, 4):
                negative.append(minimum)
            print(f"  {float(width):3.1f} {p:3} {tails[p]:15.3e} {err:18.3e} {terr:18.3e}")
    assert degrees == [4, 5, 7, 8, 9, 10, 11, 13]
    assert [f"{v:.5g}" for v in negative] == ["-0.062119", "-0.75412"]
    print(f"  Dense Clenshaw vs shared prefix  max output difference {max_gap:.2e} < 1e-14")
    print(f"  Minimum p=4 weights  B=3 {negative[0]:.6f}, B=4 {negative[1]:.5f}")
    print("  B              0.5  1.0  1.5  2.0  2.5  3.0  3.5  4.0")
    print("  p for 1e-4 D " + "".join(f"{p:5}" for p in degrees))


def rank_witnesses():
    ranks = []
    for n in (4, 8, 16, 32):
        a = [[Fraction(n * (i == j) - 1, n - 1) for j in range(n)] for i in range(n)]
        trace = sum(row[i] for i, row in enumerate(a))
        energy = sum(dot(row, row) for row in a)
        r = rank(a)
        assert trace**2 == r * energy and r == n - 1
        ranks.append(r)
    print("  Trace^2 = rank * Frobenius^2  N=4,8,16,32  ranks " + ",".join(map(str, ranks)))
    for n in (4, 16, 64):
        h = [[(-1)**((i & j).bit_count()) for j in range(n)] for i in range(n)]
        pairs = range(0, (n-1).bit_length(), 2)
        v = [(-1)**sum(((j >> bit) & 3) == 3 for bit in pairs) for j in range(n)]
        hv = matvec(h, v)
        assert all(x*x == n for x in hv)
        # Keep n*A integral, where A = H(I-vv'/n). Scale back the error and Gram matrix.
        scaled = [[n * h[i][j] - hv[i] * v[j] for j in range(n)] for i in range(n)]
        errors = [n * h[i][j] - scaled[i][j] for i, j in product(range(n), repeat=2)]
        gram = matmul(list(zip(*scaled)), scaled)
        assert all(gram[i][j] == n**2 * (n*(i == j) - v[i]*v[j])
                   for i, j in product(range(n), repeat=2))
        assert rank(scaled) == n-1 and set(map(abs, errors)) == {math.isqrt(n)}
        assert Fraction(dot(errors, errors), n*n) == n
    print("  Sylvester-Hadamard  N=4,16,64  ranks 3,15,63  max entry errors 1/2,1/4,1/8")


def convolution_and_shift():
    # Independent evaluations of the causal lag sum and zero-padded linear convolution.
    h, v = (2, -1, 3, 1, -2), (3, 0, -2, 5, 1)
    conv = [0] * (len(h) + len(v) - 1)
    for i, x in enumerate(h):
        for j, y in enumerate(v):
            conv[i+j] += x * y
    assert conv[:len(v)] == [dot(h[:i+1][::-1], v[:i+1]) for i in range(len(v))]
    size = 16
    roots = [cmath.exp(-1j * math.tau * j / size) for j in range(size)]

    def dft(samples, k):
        return sum(x * roots[j*k % size] for j, x in enumerate(samples))

    spectrum = [dft(h, k) * dft(v, k) for k in range(size)]
    assert all(abs(dft(spectrum, -i) / size - x) < 1e-13
               for i, x in enumerate(conv + [0] * (size - len(conv))))
    print("  DFT  16-point zero-padded convolution agrees with all 9 integer coefficients")

    radii = []
    for n in (2, 4, 8, 16):
        modes = [math.pi * k / (n+1) for k in range(1, n+1)]
        radius = math.cos(modes[0])
        for theta in (0, math.pi/5, math.pi/2, math.pi):
            phase = cmath.exp(1j * theta)
            for k, angle in enumerate(modes):
                x = [phase**j * math.sin((j+1)*angle) * math.sqrt(2/(n+1)) for j in range(n)]
                jx = [0] + x[:-1]   # Causal shift and its adjoint.
                adjoint = x[1:] + [0]
                eigen = math.cos(angle)
                assert abs(sum(abs(a)**2 for a in x) - 1) < 3e-15
                assert all(abs((phase*a + phase.conjugate()*b)/2 - eigen*c) < 1e-14
                           for a, b, c in zip(jx, adjoint, x))
                assert eigen <= radius
                if k == 0:
                    assert abs(abs(dot([a.conjugate() for a in x], jx)) - radius) < 2e-15
        radii.append(radius)
    print("  Shift w(J)=cos(pi/(n+1))  n=2,4,8,16  " + "  ".join(f"{x:.6f}" for x in radii))


# Track 40. Fractions keep row overlap, sink mass, and rollout coefficients exact.
def oscillation(v):
    return max(v) - min(v)


def tv(p, q):
    return sum(abs(a-b) for a, b in zip(p, q, strict=True)) * Fraction(1, 2)


def tau(matrix):
    assert all(min(row) >= 0 and sum(row) == 1 for row in matrix)
    return max(tv(p, q) for p, q in product(matrix, repeat=2))


def contraction():
    kernel = [[Fraction(x, 8) for x in row] for row in ((5, 2, 1), (1, 3, 4), (2, 4, 2))]
    coefficient = tau(kernel)
    for v in product((-1, 0, 1), repeat=3):
        span = oscillation(v)
        assert oscillation(matvec(kernel, v)) <= coefficient * span
        for p, q in product(kernel, repeat=2):
            d = [a-b for a, b in zip(p, q)]
            bound = tv(p, q) * span
            gap = dot(d, v)
            slack = [max(x, 0)*(max(v)-y) + max(-x, 0)*(y-min(v)) for x, y in zip(d, v)]
            assert min(slack) >= 0 and bound - gap == sum(slack)
            assert gap == dot(d, [x+17 for x in v]) and abs(gap) <= bound
            assert (gap == bound) == all(s == 0 for s in slack)
            assert tv(p, q) == 1 - sum(map(min, p, q))
    p, q = kernel[:2]
    witness = [int(a > b) for a, b in zip(p, q)]
    assert oscillation(matvec(kernel, witness)) == coefficient * oscillation(witness) == Fraction(1, 2)
    print(f"  Dobrushin tau_1={coefficient} attained on {tuple(witness)}, 27 value vectors checked")
    return kernel


def mix(alpha, sink, content):
    return alpha * sink + (1-alpha) * content


def sink_sweep():
    print("  alpha   output error   error gain   linear query radius   radius gain")
    eps = Fraction(1, 100)
    # Content values (0,1), true weights (1,3), shared weights (3,1).
    u, w, sink = Fraction(3, 4), Fraction(1, 4), Fraction(2, 7)
    baseline = abs(u - w)
    for alpha, gain in zip(map(Fraction, ("0", "1/2", "4/5", "9/10")), (1, 2, 5, 10)):
        error = abs(mix(alpha, sink, u) - mix(alpha, sink, w))
        assert error == (1-alpha) * baseline and baseline / error == gain
        # Unit key radius and value diameter. tanh(g/2) <= g/2 gives an admissible
        # query radius linear in 1/(1-alpha) for a fixed output error budget.
        radius = 2 * eps / (1-alpha)
        assert (1-alpha) * radius / 2 == eps and radius / (2*eps) == gain
        assert (1-alpha) * math.tanh(radius / 2) <= eps
        # The separate, nonlinear unit-norm secant cutoff in sink_secant_cutoff.
        secant = math.asinh(float(eps / (1-alpha)))
        assert (1-alpha) * math.sinh(secant - 1e-10) < eps < (1-alpha) * math.sinh(secant + 1e-10)
        print(f"  {float(alpha):5.1f} {str(error):>14} {gain:11}x {str(radius):>20} {gain:12}x")


def sibling_certificate():
    # Logits are integer multiples of ln(base). Their exponentials and the
    # tanh envelope are rational, even with a different sink mass in each head.
    base = Fraction(17, 16)
    center = (4, -2)
    offsets = ((1, 0), (-1, 0), (0, 1), (0, -1), (0, 0))
    keys = [(center[0]+x, center[1]+y) for x, y in offsets]
    values = (0, 3, 1, -1, 2)
    representative = (1, -1)
    queries = list(product(range(-1, 3), range(-1, 2)))
    deltas = [(x-representative[0], y-representative[1]) for x, y in queries]
    # g = 3 ln(base) bounds ||q-q_rep|| * max ||k-center|| for the whole group.
    assert len(set(queries)) == 12 and max(dot(d, d) for d in deltas) <= 3**2
    assert max(dot(k, k) for k in offsets) == 1
    tanh_half_g = (base**3 - 1) / (base**3 + 1)
    lo = Fraction(4, 5)
    bound = (1-lo) * oscillation(values) * tanh_half_g
    rep_scores = matvec(keys, representative)
    rep_weights = [base**s for s in rep_scores]
    shared = dot(rep_weights, values) / sum(rep_weights)
    errors = []
    for h, q, d in zip(HEADS, queries, deltas, strict=True):
        scores = matvec(keys, q)
        shift = dot(d, center)
        assert max(abs(s-r-shift) for s, r in zip(scores, rep_scores)) <= 3
        weights = [base**s for s in scores]
        actual = dot(weights, values) / sum(weights)
        alpha, sink = lo + Fraction(h, 100), Fraction(5-h, 7)
        error = abs(mix(alpha, sink, actual) - mix(alpha, sink, shared))
        assert error == (1-alpha) * abs(actual-shared) <= (1-alpha) * oscillation(values) * tanh_half_g
        assert error <= bound
        errors.append(error)
    assert min(errors) == 0 < max(errors)
    print(f"  Shared query  12/12 siblings, max error {float(max(errors)):.6f}"
          f" <= (1-alpha_min) D tanh(g/2) = {float(bound):.6f}")


def residual(beta, matrix):
    return [[(1-beta)*(i == j) + beta*p for j, p in enumerate(row)] for i, row in enumerate(matrix)]


def rollout(kernel):
    causal = [[1, 0, 0], [Fraction(1, 4), Fraction(3, 4), 0],
              [Fraction(1, 2), Fraction(1, 8), Fraction(3, 8)]]
    layers = ((kernel, Fraction(1, 2)), (causal, Fraction(2, 3)), (kernel, Fraction(3, 4)))
    combined = [[int(i == j) for j in range(3)] for i in range(3)]
    lifted = measured = 1
    for matrix, beta in layers:
        layer = residual(beta, matrix)
        limit = (1-beta) + beta*tau(matrix)
        assert tau(layer) <= limit
        if matrix == causal:  # Absorbing first row and a different minimum-mass row.
            assert tau(layer) == limit
        lifted *= limit
        measured *= tau(layer)
        combined = matmul(layer, combined)
        assert tau(combined) <= measured <= lifted
    v = (1, 0, -1)
    signal = v
    for matrix, beta in layers:
        signal = matvec(residual(beta, matrix), signal)
    assert signal == matvec(combined, v) and oscillation(signal) <= lifted * oscillation(v)

    sink, swap = [[1, 0], [1, 0]], [[0, 1], [1, 0]]
    assert rank(sink) == 1 and tau(sink) == 0
    for beta in (0, Fraction(1, 4), Fraction(1, 2), 1):
        layer = residual(beta, sink)
        assert tau(layer) == 1-beta and matvec(layer, [0, 1]) == [0, 1-beta]
    raw_skip = [[(i == j) + p for j, p in enumerate(row)] for i, row in enumerate(sink)]
    assert matvec(raw_skip, [0, 1]) == [0, 1]
    assert tau(swap) == 1 and tau(residual(Fraction(1, 2), swap)) == 0
    print(f"  Rollout tau_1={tau(combined)} <= product[(1-beta)+beta*tau_1(P)]={lifted}")
    print("  Rank-1 sink tau_1=0, skip tau_1=1-beta, half-identity plus half-swap tau_1=0")


def qjl_counterexamples():
    basis = (1, 0)
    factors = []
    for row in product((-1, 1), repeat=2):
        bit = 1 if dot(row, basis) >= 0 else -1
        factors.append(dot(row, basis) * bit)
    factor = Fraction(sum(factors), len(factors))
    assert factor == 1 and factors == [1] * 4 and math.pi > 2
    print("  arXiv:2607.09683  d=2 Rademacher basis mean sqrt(pi/2) > 1 (all four sign rows)")

    # Even with an unbiased residual estimate, the printed leading term counts it twice.
    z, zhat = (1, 0), (0, 0)
    for q in (basis, (0, 1)):
        target = dot(q, z)
        residual_mean = dot(q, [a-b for a, b in zip(z, zhat)])
        printed = target + residual_mean
        assert printed == 2*target - dot(q, zhat) and (printed == target) == (residual_mean == 0)
        assert dot(q, zhat) + residual_mean == target
        if q == basis:
            assert (printed, target) == (2, 1)
    print("  Printed SQ-QJL mean  2<q,z> - <q,zhat> = 2, target 1, bias +1")

    target = (1, -2, 3)
    norm2 = dot(target, target)
    previous = 0
    for t in (1, 2, 10, 100, 1000):
        antipode = [-t*x for x in target]
        assert dot(target, antipode) == -t*norm2 and dot(antipode, antipode) == t*t*norm2
        diff = [a-b for a, b in zip(target, antipode)]
        r = Fraction(dot(diff, diff), norm2)
        squared = 4 + (r / (1+r))**2  # Cosine is exactly -1 on this ray.
        assert r == (1+t)**2 and previous < squared < 5
        if t == 1:
            assert squared == Fraction(4*29, 25) > 2
        # The gap to 5 tends to zero as t grows, with an explicit rational upper bound.
        assert 5-squared == (1+2*r)/(1+r)**2 <= 2/(1+r)
        previous = squared
    print("  d_2(T,-T) = 2 sqrt(29)/5 > sqrt(2), d_2(T,-tT) tends to sqrt(5)")


def sign_screen():
    # Each key stores one bit for the sign of its residual's first coordinate.
    # Only the sketch, coarse keys and a common unit residual radius enter screening.
    coarse = [(1, 0)] * 4 + [(-1, 0)] * 5
    errors = [(1, 0), (0, -1), (0, 1), (1, 0), (-1, 0), (-1, 0), (-1, 0), (-1, 0), (1, 0)]
    bits = [int(x >= 0) for x, y in errors]
    queries = list(product(range(4, 8), (-1, 0, 1)))
    values = [1, 0, 1, 0, -1, -1, -1, -1, 0]
    assert max(dot(e, e) for e in errors) == 1 and len(set(bits)) == 2
    bounds = []
    for q in queries:
        norm2 = dot(q, q)
        norm_upper = math.isqrt(norm2 - 1) + 1
        row = []
        for key, bit in zip(coarse, bits, strict=True):
            score = dot(q, key)
            # q_x > 0. In the favorable half-space only q_y can hurt this bound.
            lo = score - (abs(q[1]) if bit else norm_upper)
            hi = score + (norm_upper if bit else abs(q[1]))
            row.append((lo, hi))
            assert score + norm_upper >= 0  # Norm alone cannot screen at threshold zero.
        bounds.append(row)
    drop = [j for j in range(len(bits)) if max(row[j][1] for row in bounds) < 0]
    keep = [j for j in range(len(bits)) if j not in drop]
    assert drop == [4, 5, 6, 7] and len(keep) == 5
    # Audit against dense, unsketched logits in ln(2) units after the group decision.
    keys = [(a+x, b+y) for (a, b), (x, y) in zip(coarse, errors)]
    base = Fraction(2)
    worst_bound = 0
    for q, row in zip(queries, bounds):
        scores = matvec(keys, q)
        assert all(lo <= s <= hi for s, (lo, hi) in zip(scores, row))
        weights = [base**s for s in scores]
        kept_mass = sum(weights[j] for j in keep)
        floor = sum(base**row[j][0] for j in keep)
        cap = sum(base**row[j][1] for j in drop)
        assert 0 < floor <= kept_mass and sum(weights[j] for j in drop) <= cap
        dense = dot(weights, values) / sum(weights)
        screened = sum(weights[j]*values[j] for j in keep) / kept_mass
        bound = oscillation(values) * cap / (floor+cap)
        assert 0 < abs(dense-screened) <= bound < Fraction(1, 32)
        worst_bound = max(worst_bound, bound)
    print(f"  1-bit shared sign screen  4/9 keys discarded for 12/12 heads, error bound {worst_bound}")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN grouped-query attention verification | two KV owners, twelve siblings per owner")
    print("\nTrack 38. Tropical softmax, shared reads and tensor cuts")
    tropical_sweep()
    swap_and_cut()
    print("PASS  Track 38")
    print("\nTrack 39. Chebyshev features, rank and DFT")
    chebyshev_sweep()
    fraction_prefix()
    rank_witnesses()
    convolution_and_shift()
    print("PASS  Track 39")
    print("\nTrack 40. Dobrushin contraction, attention sinks and QJL")
    kernel = contraction()
    sink_sweep()
    sibling_certificate()
    rollout(kernel)
    qjl_counterexamples()
    sign_screen()
    print("PASS  Track 40")
    print("\nPASS  Tracks 38, 39 and 40 verified.")


if __name__ == "__main__":
    main()
