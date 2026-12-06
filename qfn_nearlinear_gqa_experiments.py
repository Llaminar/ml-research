#!/usr/bin/env python3
"""Deterministic synthetic checks for three near-linear GQA modules.

One KV owner serves twelve query heads. The decode verifier folds identical
tokens by multiplicity. FLOPs describe the expanded QFN scalar arithmetic
schedule, including its cold build. They are independent of interpreter work.
BF16 means direct nearest/even rounding of real softmax on the stored inputs.
"""

import math
import random
import statistics
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import lru_cache
from itertools import accumulate
from operator import mul


HEADS, DIM = 12, 256
GRID = 1 << 16                 # Integer key and value coordinates.
UNIT = 1 << 76                 # Outward exponential enclosures.
MODES = (1e-3, 1e-4, "BF16")


def dot(a, b):
    return sum(map(mul, a, b))


def ov_and_purity():
    rng = random.Random(310)
    n, bits = 64, 16
    # The keys below are in units of log(8n). Integer dot products let
    # us evaluate the entire dense softmax exactly on the resulting grid.
    base = 8*n
    powers = [base**(bits-j) for j in range(bits+1)]
    rows = [[], []]
    for trial in range(24):
        db = [rng.getrandbits(bits) for _ in range(n)]
        qs = [rng.getrandbits(bits) for _ in range(n)]
        if trial % 4 == 1:
            db, qs = [b | 1 for b in db], [a | 1 for a in qs]
        elif trial % 4 == 2:
            db, qs = [1]*(n-1) + [2], [1, 3]*(n//2)
        elif trial % 4 == 3:
            db = [1 << (j % bits) for j in range(n)]
            qs = [65535 ^ (1 << (j % bits)) if j % 3 else 65535 for j in range(n)]
        keys = [tuple(-((b >> j) & 1) for j in range(bits))+(0,) for b in db]
        keys += [(0,)*(bits+1)] + [(0,)*bits+(-1,)]*n
        values = [1]*n+[0]*(n+1)
        for i, a in enumerate(qs):
            overlaps = [(a & b).bit_count() for b in db]
            mass = sum(powers[j] for j in overlaps)
            query = tuple((a >> j) & 1 for j in range(bits))+(1,)
            w = [powers[-dot(query, k)] for k in keys[:n+1+i+1]]
            y = F(dot(w, values[:len(w)]), sum(w))
            witness = 0 in overlaps
            assert y == F(mass, mass + powers[0] + (i+1)*powers[1])
            for noisy in (y-F(1, 10), y+F(1, 10)):
                assert (noisy > F(3, 10)) == witness and noisy != F(3, 10)
            rows[witness].append(y)
    gap = F(8, 17) - F(1, 8)
    assert max(rows[0]) <= F(1, 8) and min(rows[1]) >= F(8, 17)
    assert gap == F(47, 136) and gap - 2*F(1, 10) == F(99, 680) > 0
    assert sum(map(len, rows)) == 24*n
    print("GQANearLinearBarriersAndLattice")
    print(f"OV   no/witness rows {len(rows[0])}/{len(rows[1])}   "
          f"max no {float(max(rows[0])):.6f}   min yes {float(min(rows[1])):.6f}   "
          f"limits 1/8, 8/17   gap {gap}   gap after +/-0.1 {gap-F(1, 5)}")

    n = 4096
    print(f"ShorResearch purity barrier, N={n}")
    print("row            purity     k90 lower   k90 actual   top64 mass   abs error")
    for name, peak in (("sharp", F(5, 8)), ("medium", F(7, 50)), ("diffuse", F(1, n))):
        weights = [peak.numerator*(n-1)] + [peak.denominator-peak.numerator]*(n-1)
        total, squares = sum(weights), dot(weights, weights)
        purity = F(squares, total**2)
        k90 = None
        for k, mass in enumerate(accumulate(weights), 1):
            assert mass*mass <= k*squares
            if 10*mass >= 9*total and k90 is None:
                k90 = k
        lower = math.ceil(F(9, 10)**2/purity)
        assert k90 >= lower
        mass = F(sum(weights[:64]), total)
        dense = F(dot(weights, [1]*64 + [-1]*(n-64)), total)
        err = abs(1-dense)
        assert err == 2*(1-mass)
        if name == "diffuse":
            assert purity == F(1, n) and mass == F(1, 64) and err == F(63, 32)
        print(f"{name:12} {float(purity):8.6f} {lower:12} {k90:12} "
              f"{float(mass):12.6f} {float(err):11.5f}")


def poly_mul(a, b):
    result = [0]*(len(a)+len(b)-1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            result[i+j] += x*y
    return result


class ProductTree:
    """Low coefficient first. Each subtree vanishes at its own query nodes."""

    def __init__(self, x, start, end):
        self.start, self.end = start, end
        self.inverses = {}
        if end-start == 1:
            self.product = [-x[start], 1]
        else:
            mid = (start+end)//2
            self.left = ProductTree(x, start, mid)
            self.right = ProductTree(x, mid, end)
            self.product = poly_mul(self.left.product, self.right.product)

    def remainder(self, f):
        degree = len(self.product)-1
        k = len(f)-degree
        if k <= 0:
            return f
        if k not in self.inverses:
            # Truncated Newton inverse of the reversed monic divisor.
            rev, g = self.product[::-1], [1]
            while len(g) < k:
                m = min(2*len(g), k)
                correction = [-t for t in poly_mul(rev[:m], g)[:m]]
                correction[0] += 2
                g = poly_mul(g, correction)[:m]
                g.extend([0]*(m-len(g)))
            self.inverses[k] = g
        q = poly_mul(f[::-1][:k], self.inverses[k])[:k][::-1]
        multiple = poly_mul(q, self.product)
        return [f[i]-multiple[i] for i in range(degree)]


def lattice_prefill(x, v):
    n = len(x)
    mass, num = [0]*n, [0]*n
    origin = [1]*n
    steps = [[t] for t in x]
    for row in steps:
        for _ in range(1, n.bit_length()-1):
            row.append(row[-1]*row[-1])

    def distribute(f, node, out):
        rem = node.remainder(f)
        if node.end-node.start == 1:
            out[node.start] += origin[node.start]*rem[0]
        else:
            distribute(rem, node.left, out)
            distribute(rem, node.right, out)

    def sweep(node):
        l, r = node.start, node.end
        if r-l == 1:
            mass[l] += origin[l]
            num[l] += origin[l]*v[l]
            return
        mid = node.right.start
        sweep(node.left)
        distribute([1]*(mid-l), node.right, mass)
        distribute(v[l:mid], node.right, num)
        for i in range(mid, r):
            origin[i] *= steps[i][(mid-l).bit_length()-1]
        sweep(node.right)

    sweep(ProductTree(x, 0, n))
    return mass, num


def horner_prefixes(x, v):
    mass, num = [], []
    for i, t in enumerate(x):
        z = a = 0
        for value in reversed(v[:i+1]):
            z, a = z*t+1, a*t+value
        mass.append(z)
        num.append(a)
    return mass, num


def lattice():
    print("N6     N   rank   Xmax  zero-error prefixes   FP64 bad Z   multipoint error   Horner error")
    for n in (64, 128):
        rng = random.Random(633+n)
        v = [F(rng.randrange(-100, 101), rng.randrange(1, 12)) for _ in range(n)]
        # Choose mu=b, k_j=(j+1)b and exp(u_i.b)=X_i.
        x = [1+F(i+1, n) for i in range(n)]
        det = math.prod(x[j]-x[i] for j in range(n) for i in range(j))
        assert det == F(math.prod(math.factorial(j) for j in range(n)), n**(n*(n-1)//2)) > 0
        assert x[-1] == 2
        z, a = horner_prefixes(x, v)
        zp, ap = lattice_prefill(x, v)
        assert (zp, ap) == (z, a) and min(z) > 0
        exact = sum(p/b == h/t for p, b, h, t in zip(ap, zp, a, z))
        assert exact == n
        for i, t in enumerate(x):
            weights = [t**j for j in range(1, i+2)]
            assert sum(weights) == t*zp[i] and dot(weights, v[:i+1]) == t*ap[i]
        truth = [float(p/q) for p, q in zip(a, z)]
        xf, vf = list(map(float, x)), list(map(float, v))
        def compare(evaluate):
            masses, nums = evaluate(xf, vf)
            bad = sum(b <= 0 or not math.isfinite(b) for b in masses)
            err = max(abs(p/b-y) if b else math.inf for p, b, y in zip(nums, masses, truth))
            return bad, err
        bad, err = compare(lattice_prefill)
        stable_bad, stable = compare(horner_prefixes)
        assert stable_bad == 0 and stable < 1e-12
        if n == 128:
            assert bad > 0 and err > 1
        print(f"N6 {n:5} {n:6} {x[-1]!s:>6} {exact:12}/{n:<3} {bad:12} {err:18.3g} {stable:14.2g}")


def secant_checks():
    rng = random.Random(8301)
    # Logits (m+e_j)*log(2), sum(e_j)=0. Mass, cosh, sinh and all
    # errors are rational, including the sharp and degenerate endpoints.
    blocks = [([0]*7, [1]*7), ([-3, 3]*8, [-2, 2]*8),
              ([-1]*63+[63], [1]*63+[-1]), ([0], [-7])]
    for _ in range(96):
        n = rng.randrange(2, 66)
        walk = [rng.randrange(-8, 9) for _ in range(n)]
        blocks.append(([x-walk[i-1] for i, x in enumerate(walk)], [rng.randrange(-32, 33) for _ in walk]))
    for exponents, values in blocks:
        n = len(values)
        assert sum(exponents) == 0
        a, c = F(2)**rng.randrange(-6, 7), F(sum(values), n)
        r = F(2)**max(map(abs, exponents))
        ch, sh = (r+1/r)/2, (r-1/r)/2
        weights = [a*F(2)**e for e in exponents]
        z, low, high = sum(weights), n*a, n*a*ch
        half = n*a*(ch-1)/2
        radius = max(abs(v-c) for v in values)
        residual = sum(w*(v-c) for w, v in zip(weights, values))
        assert low <= z <= high and abs(z-(low+high)/2) <= half
        assert abs(residual) <= n*a*radius*sh
        if exponents == [-3, 3]*8:
            assert z == high and abs(z-(low+high)/2) == half and abs(residual) == n*a*radius*sh
    print("\nGQACertifiedSecantMultipole")
    print(f"Secant mass, midpoint and centered-value bounds passed exactly on {len(blocks)} blocks.")


def bf16_ratio(num, den):
    """Exact rational to BF16, with subnormals and nearest/even ties."""
    assert den > 0
    sign = 0x8000 if num < 0 else 0
    num = abs(num)
    if not num:
        return sign
    e = num.bit_length()-den.bit_length()
    if num << max(0, -e) < den << max(0, e):
        e -= 1
    unit = max(-133, e-7)
    divisor = den << max(0, unit)
    q, r = divmod(num << max(0, -unit), divisor)
    q += 2*r > divisor or (2*r == divisor and q % 2)
    if q == 256:
        q, e = 128, e+1
    if e > 127:
        return sign | 0x7f80
    return sign | (q if e < -126 else ((e+127) << 7)+q-128)


def bf16(x):
    return bf16_ratio(*x.as_integer_ratio())


def bf_cell(y, error):
    return (bf16(math.nextafter(y-error, -math.inf)) ==
            bf16(math.nextafter(y+error, math.inf)))


def crossover():
    assert bf16_ratio(257, 256) == 0x3f80 and bf16_ratio(-259, 256) == 0xbf82
    assert bf16_ratio(1, 1 << 134) == 0 and bf16_ratio(3, 1 << 134) == 2
    c, radius = 0.75, 1/256
    distance = 1/512
    for sign in (-1, 1):
        boundary = c+sign*distance
        assert bf16(boundary) == bf16(c) != bf16(math.nextafter(boundary, c+sign))
    print("Antipodal Rcrit     eps=1e-3     eps=1e-4     BF16 (1/512)")
    for norm in (1, 2):
        radii = []
        for eps in (1e-3, 1e-4, distance):
            r = math.asinh(eps/radius)/norm
            assert math.isclose(radius*math.sinh(norm*r), eps, rel_tol=5e-16)
            for scale in (0.99, 1.01):
                # The actual centered numerator of the antipodal block
                # attains its bound. Normalize by the Jensen mass lower bound.
                w0, w1 = math.exp(-norm*r*scale), math.exp(norm*r*scale)
                certificate = abs(w1*radius-w0*radius)/2
                assert (certificate <= eps) == (scale < 1)
                if eps == distance:
                    assert bf_cell(c, certificate) == (scale < 1)
            # Antipodal values c +/- D, keys +/- R. The mass term cancels.
            w = math.exp(norm*r)
            y = (w*(c+radius)+(c-radius)/w)/(w+1/w)
            assert abs(y-c) <= eps
            radii.append(r)
        print(f"norm {norm:2}        " + "   ".join(f"{r:12.8f}" for r in radii))


@lru_cache(maxsize=None)
def exp_grid(t):
    """Rigorous integer endpoints for UNIT*exp(t/(16*GRID))."""
    with localcontext() as ctx:
        ctx.prec = 60
        x = Decimal(t)/Decimal(16*GRID)  # Exact dyadic argument on this domain.
        w = x.exp()                      # Decimal exp is correctly rounded.
        a, b = w.next_minus().as_integer_ratio()
        c, d = w.next_plus().as_integer_ratio()
        return a*UNIT//b, -(-c*UNIT//d)


COEFF = tuple(1/math.factorial(i) for i in range(15))


def exp35(x):
    assert abs(x) <= 32
    t = x/64
    y = COEFF[-1]
    for j in range(13, -1, -1):
        y = y*t+COEFF[j]
    for _ in range(6):
        y *= y
    return y


@dataclass
class Summary:
    n: int
    key: tuple
    value: tuple
    box: tuple
    deviation: tuple
    radius: int


def summarize(atoms, ids, count):
    # All atoms in this block have equal multiplicity. The fixtures have
    # exactly representable centroids and ball radii, verified on construction.
    m = len(ids)
    keys, values = zip(*(atoms[i] for i in ids))
    def stats(rows):
        center, deviation = [], []
        for col in zip(*rows):
            mean, rem = divmod(sum(col), m)
            assert rem == 0
            center.append(mean)
            deviation.append(max(abs(x-mean) for x in col))
        return tuple(center), tuple(deviation)
    mu, box = stats(keys)
    c, dev = stats(values)
    r2 = max(sum((x-y)**2 for x, y in zip(k, mu)) for k in keys)
    r = math.isqrt(r2)
    assert r*r == r2 and m*count > 0
    return Summary(m*count, mu, c, box, dev, r)


def decode_fixture(n, isotropic):
    rng = random.Random(961)
    atoms, groups = [], []
    if isotropic:
        # Uniform +/- Walsh rows have zero mean and covariance step^2 I.
        step = 1280
        for i in range(DIM):
            signs = tuple((-1)**((i & j).bit_count() % 2) for j in range(DIM))
            for s in (-1, 1):
                atoms.append((tuple(s*step*t for t in signs),
                              tuple(3*GRID//4+s*4096*t for t in signs)))
        # Products of distinct Walsh columns are nonconstant Walsh columns.
        assert all(sum(atoms[2*i][0][0]*atoms[2*i][0][j] for i in range(DIM))
                   == (DIM*step**2 if j == 0 else 0) for j in range(DIM))
        groups = [tuple(range(len(atoms)))]*32
    else:
        for _ in range(32):
            key = [rng.randrange(-4096, 4097) for _ in range(DIM)]
            value = [rng.randrange(32768, 61441) for _ in range(DIM)]
            dk = [rng.choice((-8, 8)) for _ in key]
            dv = [rng.choice((-128, 128)) for _ in value]
            groups.append((len(atoms), len(atoms)+1))
            for s in (-1, 1):
                atoms.append((tuple(x+s*t for x, t in zip(key, dk)),
                              tuple(x+s*t for x, t in zip(value, dv))))
    # The terminal causal prefix consists of 32 disjoint dyadic blocks.
    assert n % (32*len(groups[0])) == 0
    copies = n//(32*len(groups[0]))
    counts, cache, forest = Counter(), {}, []
    for ids in groups:
        counts.update(dict.fromkeys(ids, copies))
        if ids not in cache:
            cache[ids] = summarize(atoms, ids, copies)
        forest.append(cache[ids])
    assert sum(s.n for s in forest) == sum(counts.values()) == n
    assert list(counts) == list(range(len(atoms)))
    assert all(0 < min(v) <= max(v) < GRID for _, v in atoms)
    return atoms, tuple(counts.values()), forest


def scan(atoms, counts, columns, q, lanes):
    """Unpruned dense softmax, optionally accumulating only selected lanes."""
    weights = [m*exp35(dot(q, k)/(16*GRID)) for (k, _), m in zip(atoms, counts)]
    inv = 1/math.fsum(weights)
    return {j: math.fsum(map(mul, weights, columns[j]))*inv/GRID for j in lanes}


def dense_interval(atoms, counts, columns, q):
    # Positive values allow the same upper slack for each numerator. This
    # independent integer oracle never uses a tree estimate or its error pad.
    weights = [exp_grid(dot(q, k)) for k, _ in atoms]
    low = [m*l for m, (l, _) in zip(counts, weights)]
    zl, zh = sum(low), sum(m*h for m, (_, h) in zip(counts, weights))
    slack = (zh-zl)*GRID
    lower, upper, bits = [], [], []
    for col in columns:
        a = dot(low, col)
        lo, hi = F(a, zh*GRID), F(a+slack, zl*GRID)
        left, right = bf16_ratio(lo.numerator, lo.denominator), bf16_ratio(hi.numerator, hi.denominator)
        assert 0 < lo <= hi < 1 and left == right
        lower.append(lo)
        upper.append(hi)
        bits.append(left)
    return lower, upper, bits


def dense_pad(n):
    return 1e-11+16*(2**-53)*n


def monopole_row(forest, q):
    """Midpoint mass and a coordinatewise normalized error certificate."""
    assert dot(q, q) == 256  # u=q/16 has unit norm.
    terms, proof = [], []
    abs_q = tuple(map(abs, q))
    for s in forest:
        logit = dot(q, s.key)
        reach = min(16*s.radius, dot(abs_q, s.box))
        rho = reach/(16*GRID)+1e-10
        assert s.radius/GRID <= 3  # All blocks take the ordinary monopole path.
        a, ep, em = exp35(logit/(16*GRID)), exp35(rho), exp35(-rho)
        ch, sh = (ep+em)*0.5, (ep-em)*0.5
        base = s.n*a
        ez = base*(0.5*(max(0., ch-1)+3e-12*ch)+3e-11*(ch+1))
        er = (2*(s.n//2))*a*(sh+3e-12*ch)*(1+2e-11)
        terms.append((s, 0.5*base*(1+ch), base*(1-2e-11), ez, er))
        # Independent outward bounds in units of 1/UNIT. Jensen gives L.
        # The secant gives H and the centered-value residual factor T.
        l = s.n*exp_grid(logit)[0]
        hi_plus = exp_grid(logit+reach)[1]
        lo_minus, hi_minus = exp_grid(logit-reach)
        h = (s.n*(hi_plus+hi_minus)+1)//2
        t = (s.n*(hi_plus-lo_minus)+1)//2
        mid = (l+h)//2
        proof.append((s, mid, h-mid, t, l))

    mass = sum(z for _, z, _, _, _ in terms)
    low = sum(l for _, _, l, _, _ in terms)
    exact_low = sum(l for _, _, _, _, l in proof)
    exact_mid = sum(m for _, m, _, _, _ in proof)
    inv = 1/mass
    pad = (dense_pad(sum(s.n for s in forest))+2e-10)*(1+mass/low)
    mult = (1+1e-9)/low
    out, errors = [], []
    for j in range(DIM):
        y = sum(z*(s.value[j]/GRID) for s, z, _, _, _ in terms)*inv
        err = sum(abs(s.value[j]/GRID-y)*ez + s.deviation[j]/GRID*er
                  for s, _, _, ez, er in terms)*mult+pad
        # Certify the reported FP64 radius about this particular FP64 y.
        # Bound |sum(A-yZ)|, including rounding of the estimated center.
        p, b = y.as_integer_ratio()
        center_sum = sum(s.value[j]*m for s, m, _, _, _ in proof)
        budget = abs(b*center_sum-p*GRID*exact_mid)
        budget += sum(abs(b*s.value[j]-p*GRID)*e + b*s.deviation[j]*t
                      for s, _, e, t, _ in proof)
        f, g = err.as_integer_ratio()
        assert budget*g <= f*b*GRID*exact_low
        out.append(y)
        errors.append(err)
    return out, errors


@dataclass(frozen=True)
class Flops:
    dense: int
    build: int
    query: int

    @property
    def ratio(self):
        return self.dense/(self.build+self.query)


def qfn_flops(n, blocks, mode, replay, tiles):
    """Expanded cold QFN schedule. FMA=2, exp=35, sqrt/div=1.

    Four-lane horizontal sums cost three additions. Indexing, comparisons,
    bit conversions and the independent verification oracles cost zero FLOPs.
    A replay computes all key logits and the requested union of value tiles.
    """
    d = DIM
    assert 0 <= replay <= HEADS and 0 <= tiles <= d//4
    dense_dot = 2*d-1
    full_dot = 2*d+3            # Zero-initialized vector accumulator + reduction.
    prep, normalize = d+2, d+1
    token = dense_dot+35+1      # Score, exponential, mass accumulation.
    dense = HEADS*(prep+n*(token+2*d)+normalize)
    build = n*(2*d+4*d+3) + blocks*(1+2*d+1)  # Two sums, radii, means, sqrt.
    # Per visited node: opening test, center and box dots, padded secant
    # scalars, two mass adds, value axpy, and five error operations per lane.
    scalars = 2+3*35+1+4+3+5+3+1+5
    visit = 1+2*full_dot+scalars+2+2*d+5*d
    head = prep+full_dot+1 + blocks*visit + normalize+7+2*d
    query = HEADS*(head+(2*d if mode == "BF16" else 0))
    assert dense == HEADS*(2*d+3+n*(4*d+35))
    assert build == n*(6*d+3)+blocks*(2*d+2)
    assert head == 6*d+14+blocks*(11*d+138)
    if replay:
        assert tiles and (mode == "BF16" or tiles == d//4)
        query += 2 + replay*(n*(token+8*tiles)+normalize+(2*d if mode == "BF16" else 0))
    else:
        assert tiles == 0
    return Flops(dense, build, query)


def decode(n, isotropic):
    atoms, counts, forest = decode_fixture(n, isotropic)
    columns = tuple(zip(*(v for _, v in atoms)))
    rng = random.Random(583)
    queries = [tuple(rng.choice((-1, 1)) for _ in range(DIM)) for _ in range(HEADS)]
    assert len(set(queries)) == HEADS
    data = []
    for q in queries:
        ref = scan(atoms, counts, columns, q, range(DIM))
        lo, hi, bits = dense_interval(atoms, counts, columns, q)
        y, errors = monopole_row(forest, q)
        data.append((q, ref, lo, hi, bits, y, errors))
    for mode in MODES:
        failed, tiles = [], set()
        for h, (_, _, _, _, _, y, errors) in enumerate(data):
            if mode == "BF16":
                bad = {j//4 for j in range(DIM) if not bf_cell(y[j], errors[j])}
            else:
                bad = set(range(DIM//4)) if max(errors) > mode else set()
            if bad:
                failed.append(h)
                tiles.update(bad)
        cost = qfn_flops(n, len(forest), mode, len(failed), len(tiles))
        maxerr, different, certified = 0., 0, 0
        for h, (q, ref, lo, hi, bits, estimate, bounds) in enumerate(data):
            y, errors = estimate.copy(), bounds.copy()
            if h in failed:
                lanes = [j for j in range(DIM) if j//4 in tiles]
                for j, v in scan(atoms, counts, columns, q, lanes).items():
                    y[j], errors[j] = v, dense_pad(n)
            for j, (v, err) in enumerate(zip(y, errors)):
                assert F(v)-F(err) <= lo[j] <= hi[j] <= F(v)+F(err)
                maxerr = max(maxerr, abs(v-ref[j]))
                if mode == "BF16":
                    certified += bf_cell(v, err)
                    different += (bf16(v) ^ bf16(ref[j])).bit_count()
                    assert bf16(v) == bits[j]
                else:
                    assert err <= mode and abs(v-ref[j]) <= mode
        if mode == "BF16":
            assert different == 0 and certified == HEADS*DIM == 3072
        if isotropic:
            # Even the loosest target is exceeded by the centered-value term.
            assert forest[0].radius/GRID > math.asinh(1e-3/(min(forest[0].deviation)/GRID))
            assert len(failed) == 12 and maxerr == 0 and cost.ratio < 1
        else:
            assert cost.ratio > 1 and (mode == "BF16" or not failed)
            if mode == "BF16":
                assert 0 < len(failed) < HEADS and 0 < len(tiles) < DIM//4
        cells = f"{different}/{certified}" if mode == "BF16" else "-"
        print(f"{'isotropic' if isotropic else 'tight':10} {n:6} {str(mode):>7} {cost.dense:11} "
              f"{cost.build:10} {cost.query:11} {cost.ratio:6.2f} {len(failed):6} "
              f"{maxerr:10.2g} {cells:>11}")


def decode_experiments():
    print(f"Cold expanded FLOPs, {HEADS} heads, d={DIM}, ratio = dense / (build + query)")
    print("geometry        N  target       dense      build       query  ratio replay   max diff  bit diffs/certified coords")
    decode(4096, False)
    decode(16384, False)
    decode(16384, True)
    # Accounting replay of the reference's 65,536-token QFN tight-control
    # trace: 32 visited nodes/head, six BF16 rescans, eight four-lane tiles.
    print("QFN 65536 accounting replay, 32 blocks/head, BF16 rescans 6 heads over 8 value tiles")
    for mode in MODES:
        bf = mode == "BF16"
        cost = qfn_flops(65536, 32, mode, 6 if bf else 0, 8 if bf else 0)
        assert cost == Flops(832837668, 100876352, 241418672 if bf else 1152936)
        total = cost.build+cost.query
        assert total == (342295024 if bf else 102029288)
        assert cost.ratio > (2.43 if bf else 8.16)
        print(f"  {str(mode):>6}   {cost.dense} / ({cost.build} + {cost.query}) = "
              f"{cost.dense} / {total} = {cost.ratio:.4f}x")


class TimeBlock:
    """Chronological bisection within an optionally key-clustered time block."""

    def __init__(self, rows, ids):
        self.ids = ids
        n = len(ids)
        x, k, v = zip(*(rows[i] for i in ids))
        self.mu = math.fsum(x)/n, math.fsum(k)/n
        self.box = max(abs(a-self.mu[0]) for a in x), max(abs(b-self.mu[1]) for b in k)
        self.c = math.fsum(v)/n
        self.dev = max(abs(t-self.c) for t in v)
        self.kids = () if n <= 32 else (TimeBlock(rows, ids[:n//2]), TimeBlock(rows, ids[n//2:]))


def prefix_cover(rows, end, cluster):
    start, roots, routed = 0, [], 0
    while start < end:
        width = min(1024, 1 << ((end-start).bit_length()-1))
        assert start % width == 0
        ids = range(start, start+width)
        if cluster:
            buckets = {}
            for i in ids:
                label = round(rows[i][0]*4)
                buckets.setdefault(label, []).append(i)
            roots.extend(TimeBlock(rows, group) for group in buckets.values())
            routed += 1
        else:
            roots.append(TimeBlock(rows, ids))
        start += width
    assert sorted(i for b in roots for i in b.ids) == list(range(end))
    return roots, routed


def query_cover(rows, cover, q, eps):
    roots, visits = cover
    den, num, scanned = 0., 0., []

    def visit(b):
        nonlocal den, num, visits
        visits += 1
        n = len(b.ids)
        rho = q*b.box[0]+b.box[1]
        # |c_B-yhat| <= 2 since every value lies in [-1,1]. Requiring
        # each block's share <= eps*n*a suffices after pooling blocks.
        ez = math.sinh(rho/2)**2
        if 2*ez+b.dev*math.sinh(rho) <= eps-1e-12 and n > 1:
            z = n*math.exp(q*b.mu[0]+b.mu[1])*(1+ez)
            den += z
            num += z*b.c
        elif b.kids:
            for child in b.kids:
                visit(child)
        else:
            for i in b.ids:
                x, k, v = rows[i]
                w = math.exp(q*x+k)
                den += w
                num += w*v
                scanned.append(i)

    for root in roots:
        visit(root)
    return num/den, visits, scanned


def shuffled_and_needle():
    rng = random.Random(716)
    n, eps = 4096, 1e-4
    labels = list(range(-4, 4))*(n//8)
    rng.shuffle(labels)
    rows = [(label/4+rng.randrange(-4, 5)/32768, 0.,
             (-1)**label*0.5+rng.randrange(-8, 9)/8192) for label in labels]
    spike = 2117
    print("Shuffled causal prefixes       visits time/cluster     scans time/cluster   needle hits/visible")
    for planted in (False, True):
        if planted:
            x, _, _ = rows[spike]
            rows[spike] = x, math.log(n-1), -1.
        visits, scans, hits, visible = [0, 0], [0, 0], [0, 0], 0
        for end in (1051, 2759, n):
            covers = [prefix_cover(rows, end, hybrid) for hybrid in (False, True)]
            for h in range(HEADS):
                q = (26+h)/32
                weights = [math.exp(q*x+k) for x, k, _ in rows[:end]]
                z = math.fsum(weights)
                dense = math.fsum(w*r[2] for w, r in zip(weights, rows))/z
                present = planted and spike < end
                if present:
                    visible += 1
                    assert weights[spike]/z > 0.15
                for i, cover in enumerate(covers):
                    y, count, scored = query_cover(rows, cover, q, eps)
                    visits[i] += count
                    scans[i] += len(scored)
                    assert abs(y-dense) <= eps and all(j < end for j in scored)
                    if present:
                        hits[i] += spike in scored
        assert 3*visits[1] < visits[0] and 8*scans[1] < scans[0]
        assert hits == [visible, visible]
        if planted:
            assert visible == 2*HEADS and scans[1] > 0
        capture = f"{hits[1]}/{visible}" if planted else "-"
        print(f"{'with needle' if planted else 'background':24} {visits[0]:8}/{visits[1]:<8} "
              f"{scans[0]:12}/{scans[1]:<8} {capture:>15}")

    n = 262144
    logit = math.log(n-1)
    var = (n-1)*(logit/n)**2
    mean = logit/n
    assert math.isclose(var, ((n-1)*mean**2+(logit-mean)**2)/n, rel_tol=2e-15)
    dense, centroid = F(n-1, 2*(n-1)), F(1, n)
    err = dense-centroid
    assert err == F(131071, n) and F(499, 1000) < err
    assert logit-mean > 1 and (1-centroid)*math.sinh(logit-mean) > 0.499
    assert round(var, 6) == 0.000594 and round(float(err), 6) == 0.499996
    print(f"Variance-only needle N={n}   variance {var:.6f}   mass {dense}   centroid error {float(err):.6f}")


def landmark_row(groups):
    """(multiplicity, weight, implemented weight, value) for a single query."""
    z = sum(m*w for m, w, _, _ in groups)
    zh = sum(m*u for m, _, u, _ in groups)
    y = F(sum(m*w*v for m, w, _, v in groups), z)
    yh = F(sum(m*u*v for m, _, u, v in groups), zh)
    e = sum(m*abs(w-u) for m, w, u, _ in groups)
    bound = None
    if zh > e:
        vmax = max(abs(v) for _, _, _, v in groups)
        bound = (vmax+abs(yh))*e/(zh-e)
        assert abs(y-yh) <= bound
    return y, yh, e, bound


def corrected_landmark(groups, heavy):
    # Start with the landmark numerator and mass. Add signed residuals for
    # the selected token groups, and audit against the implemented weights.
    num = sum(m*u*v for m, _, u, v in groups)
    mass = sum(m*u for m, _, u, _ in groups)
    for i in heavy:
        m, w, u, v = groups[i]
        num += m*(w-u)*v
        mass += m*(w-u)
    implemented = [(m, w, w if i in heavy else u, v) for i, (m, w, u, v) in enumerate(groups)]
    result = landmark_row(implemented)
    assert F(num, mass) == result[1]
    return result


def landmarks():
    n = 262144
    # For K(q,k)=exp(q.k), landmark 0 has unit cross-weights and Gram [1].
    # Correcting the single heavy key replaces its unit weight by n-1.
    mixture = [(1, n-1, 1, 1), (n-1, 1, 1, -1)]
    dense, pure, _, _ = corrected_landmark(mixture, ())
    ref, hybrid, e, bound = corrected_landmark(mixture, (0,))
    top, _, _, _ = landmark_row([mixture[0], (63, 1, 1, -1)])
    assert dense == ref == hybrid == e == bound == 0
    assert pure == F(2-n, n) and round(float(pure), 5) == -0.99999
    assert top == F(262080, 262206) and round(float(top), 5) == 0.99952
    print("\nGQALandmarkNystromAndSharedProposal")
    print("N1          tokens      dense       top64       rank1   corrected")
    print(f"separation {n:7} {float(dense):10.1f} {float(top):11.5f} {float(pure):11.5f} {float(hybrid):11.1f}")

    m = 1024
    def narrow(tail):
        return corrected_landmark([(1, 3*m, tail, 0), (m, 1, tail, -1), (m, 2, tail, 1)], (0,))
    y, yh, e, bound = narrow(1)
    assert y-yh == F(1, 6) and yh == 0 and e == m and bound == F(1, 4)
    assert narrow(F(3, 2)) == (y, yh, e, F(1, 5))
    # The zero-landmark RKHS power residual also bounds this tail's L1 error.
    power = m*math.sqrt(math.expm1(1)*math.expm1(math.log(2)**2))
    assert e <= power < 5*m and abs(y-yh) <= power/(5*m-power)
    rng = random.Random(8403)
    for _ in range(40):
        groups = []
        for _ in range(16):
            weight = rng.randrange(8, 50)
            groups.append((rng.randrange(1, 5), weight, weight+rng.randrange(-4, 5), rng.randrange(-9, 10)))
        assert corrected_landmark(groups, (3, 5))[3] is not None
    assert landmark_row([(1, 4, 1, 1)])[3] is None
    print(f"N1 narrow tail, weight ratio 2   dense {y}   corrected {yh}   L1 residual {e}   certificate {bound}")


def rotary(v, pos):
    out = []
    for j in range(0, len(v), 2):
        t = pos*10000**(-j/len(v))
        c, s = math.cos(t), math.sin(t)
        a, b = v[j:j+2]
        out.extend((a*c-b*s, a*s+b*c))
    return out


def softmax_mean(logits, values):
    peak = max(logits)
    w = [math.exp(t-peak) for t in logits]
    return math.fsum(map(mul, w, values))/math.fsum(w)


def rope():
    rng = random.Random(309)
    for _ in range(128):
        n = rng.randrange(2, 65)
        z = [rng.uniform(-6, 6) for _ in range(n)]
        v = [rng.uniform(-3, 5) for _ in z]
        delt = [rng.uniform(-1.5, 1.5) for _ in z]
        gamma = max(map(abs, delt))
        yp = softmax_mean([a+b for a, b in zip(z, delt)], v)
        assert abs(yp-softmax_mean(z, v)) <= (max(v)-min(v))*math.tanh(gamma/2)

    # Odds r -> 1/r arise by perturbing the two logits by +/-log(r).
    # tanh(log(r)/2)=(r-1)/(r+1), so the slack is exactly rational.
    for r in (F(101, 100), F(3, 2), F(3), F(16)):
        y = (r*(-2)+5)/(r+1)
        yp = (-2+r*5)/(r+1)
        bound = 7*(r-1)/(r+1)
        assert yp-y == bound and math.isclose(float(bound), 7*math.tanh(math.log(r)/2), rel_tol=2e-15)

    norm = math.hypot
    for _ in range(32):
        q, k = ([rng.uniform(-1, 1) for _ in range(64)] for _ in range(2))
        qt, kt = ([round(t*4)/4 for t in row] for row in (q, k))
        i, j = rng.randrange(256, 4096), rng.randrange(256)
        real = dot(rotary(q, i), rotary(k, j))/16
        approx = dot(rotary(qt, i), rotary(kt, j))/16
        assert abs(real-dot(rotary(q, i-j), k)/16) < 2e-13
        assert math.isclose(norm(*rotary(q, i)), norm(*q), rel_tol=3e-15)
        radius = (math.dist(q, qt)*norm(*k)+norm(*qt)*math.dist(k, kt))/16
        assert abs(real-approx) <= radius

    # Exact orthogonal rational rotation, attained two-term template bound.
    a, b = F(3, 5), F(4, 5)
    assert a*a+b*b == 1
    rotated = lambda x: (a*x, b*x)
    delta = (dot(rotated(3), rotated(5))-dot(rotated(2), rotated(4)))/16
    assert delta == F(abs(3-2)*5+2*abs(5-4), 16)

    # Joint 64-RoPE / 192-NoPE sharpness with both perturbations active.
    for gamma in (0.0001, 0.1, 1., 4.):
        qr, qn = [4.]+[0.]*63, [4.]+[0.]*191
        z, zt = [], []
        for j, sign in enumerate((-1, 1)):
            kr = [sign*0.4*gamma*t for t in rotary(qr, 1-j)]
            tn = [-sign*2*gamma]+[0.]*191
            kn = [tn[0]+sign*4*0.6*gamma]+tn[1:]
            z.append((dot(rotary(qr, 1), rotary(kr, j))+dot(qn, kn))/16)
            zt.append(dot(qn, tn)/16)
        actual = abs(softmax_mean(z, (-1, 1))-softmax_mean(zt, (-1, 1)))
        assert math.isclose(actual, 2*math.tanh(gamma/2), abs_tol=2e-15)
    print("N3   128 perturbed rows   32 rotary template pairs   two-point rational slack 0")


def shared_proposal():
    # Twelve sibling heads prefer different keys within each block. Integer
    # weights are softmax weights at logits log(w), allowing exact law checks.
    base = [b for b in (1, 2, 8, 3) for _ in range(HEADS)]
    n = len(base)
    w = [[b*(5 if j % HEADS == h else 1) for j, b in enumerate(base)] for h in range(HEADS)]
    masses = list(map(sum, w))
    p = [[F(x, mass) for x in row] for row, mass in zip(w, masses)]
    a = [sum(x*x for x in column) for column in zip(*p)]
    pi = [F(b, sum(base)) for b in base]
    # Each column is a scaled permutation. Equality in Cauchy-Schwarz
    # requires sqrt(a_j/pi_j) proportional to sqrt(pi_j).
    assert sum(pi) == 1 and all(x > 0 for x in pi)
    optimum = sum(a_j/t for a_j, t in zip(a, pi))
    assert all(c == optimum*t*t for c, t in zip(a, pi))
    assert math.isclose(math.fsum(math.sqrt(c) for c in a)**2, float(optimum))

    def collisions(proposal):
        return sum(sum(x*x/t for x, t in zip(row, proposal)) for row in p)

    uniform = collisions([F(1, n)]*n)
    singles = [collisions(row) for row in p]
    assert collisions(pi) == optimum < min([uniform]+singles)
    assert min(singles) == max(singles)
    # Block envelopes U_hj=5*base_j and mass lower bounds Z_h are valid
    # here. Their quadratic upper objective has the same shared minimizer.
    envelope = [5*b for b in base]
    upper = [sum(F(u, mass)**2 for mass in masses) for u in envelope]
    assert all(c <= b for c, b in zip(a, upper))
    assert len({c/(t*t) for c, t in zip(upper, pi)}) == 1
    print("N4 summed collision factors       uniform   any single head   shared optimum")
    print(f"   {HEADS} heads, {n} tokens          {float(uniform):9.4f} {float(singles[0]):17.4f} {float(optimum):16.4f}")

    cdf = list(accumulate(base))
    rng = random.Random(5391)
    values = [1 if (j % 7) < 3 else -1 for j in range(n)]
    early, final = [], []
    samples = 16384
    for row, probs in zip(w, p):
        acc_prob = F(sum(row), sum(envelope))
        accepted = [t*F(x, u)/acc_prob for t, x, u in zip(pi, row, envelope)]
        truth = dot(probs, values)
        assert accepted == probs and dot(accepted, values) == truth
        count = total = 0
        while count < samples:
            j = bisect_right(cdf, rng.randrange(cdf[-1]))
            if rng.randrange(envelope[j]) < row[j]:
                total += values[j]
                count += 1
                if count == 128:
                    early.append(abs(total/count-float(truth)))
        err = abs(total/samples-float(truth))
        final.append(err)
        assert err < 5*math.sqrt((1-float(truth)**2)/samples)
    assert sum(t*t for t in final) < sum(t*t for t in early)
    for s in (1, 8, 64, 128):
        mse = F(sum(math.comb(s, k)*(2*k-s)**2 for k in range(s+1)), 2**s*s*s)
        assert mse == F(1, s)
    assert F(1, 10**8) == F(1, 10000)**2
    print(f"   Rejection mean, max error {max(early):.5f} at 128 draws, {max(final):.5f} at {samples}. "
          "Balanced flat-row MSE = 1/S.")


def chebyshev_coefficients(width, degree):
    # Truncated Chebyshev series for exp(z) over [-width,0]. Transform
    # T_j(1+z/a) to monomials, retaining one sketch per positive degree.
    a = width/2
    coeff = [0.]*(degree+1)
    prev, t = [0.], [1.]
    for j in range(degree+1):
        term = (a/2)**j/math.factorial(j)
        bessel = term
        for m in range(1, 45):
            term *= a*a/(4*m*(m+j))
            bessel += term
        scale = math.exp(-a)*bessel*(2 if j else 1)
        for k, v in enumerate(t):
            coeff[k] += scale*v
        nxt = [0.]*(len(t)+1)
        for k, v in enumerate(t):
            nxt[k] += 2*v
            nxt[k+1] += 2*v/a
        for k, v in enumerate(prev):
            nxt[k] -= v
        prev, t = t, nxt if j else [1., 1/a]
    return coeff


def maclaurin():
    width, degree, samples = 8, 13, 128
    coeff = chebyshev_coefficients(width, degree)
    grid_error = 0.
    for j in range(1001):
        z = -width*j/1000
        value = sum(c*z**k for k, c in enumerate(coeff))
        grid_error = max(grid_error, abs(value/math.exp(z)-1))
    assert 0 < grid_error < 3.2e-5
    print(f"N5   W={width}   p={degree}   S={samples}/degree   scalar grid max relative error {grid_error:.2g}")
    print(" L    median abs error    nonpositive Z / 100    degree-13 variance")
    variances = []
    for scale in (1, 2):
        # x=L*e1, k=+/-L*e2 with respective values +/-1: true y=0.
        # A product of independent Rademacher signs is a fair sign. Both
        # keys share each feature with parity (-1)^k, giving Z=2*even.
        axis_q, axis_k = [scale, 0]+[0]*(DIM-2), [0, scale]+[0]*(DIM-2)
        assert dot(axis_q, axis_k) == 0 and softmax_mean((0, 0), (1, -1)) == 0
        probe = random.Random(731)
        product = 1
        for _ in range(degree):
            projection = [probe.choice((-1, 1)) for _ in range(DIM)]
            product *= dot(projection, axis_q)*dot(projection, axis_k)
        assert product**2 == scale**(4*degree)
        errors, last_samples, nonpositive = [], [], 0
        for seed in range(100):
            rng = random.Random(seed)
            even, odd = coeff[0], 0.
            for k in range(1, degree+1):
                signs = 2*rng.getrandbits(samples).bit_count()-samples
                term = coeff[k]*scale**(2*k)*signs/samples
                if k % 2:
                    odd += term
                else:
                    even += term
            last_samples.append(term)
            nonpositive += even <= 0
            assert even != 0
            errors.append(abs(odd/even))
        variance = coeff[-1]**2*scale**(4*degree)/samples
        variances.append(variance)
        assert 0.7 < statistics.variance(last_samples)/variance < 1.3
        median = statistics.median(errors)
        if scale == 1:
            assert 0.04 < median < 0.08 and nonpositive == 0
        else:
            assert 0.64 < median < 0.66 and nonpositive == 18
        print(f"{scale:2} {median:19.4f} {nonpositive:17}/100 {variance:22.3g}")
    assert variances[1] == 2**52*variances[0]
    print("     Degree-13 variance multiplier 2^52")


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    ov_and_purity()
    lattice()
    secant_checks()
    crossover()
    decode_experiments()
    shuffled_and_needle()
    landmarks()
    rope()
    shared_proposal()
    maclaurin()
    print("\nAll verification checks passed.")


if __name__ == "__main__":
    main()
