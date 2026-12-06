#!/usr/bin/env python3
"""Deterministic QFN MoE, SwiGLU and HyperConnection verification on Python 3.10+.

Synthetic operands exercise the numerical decisions. Projection ledgers use
TP1 geometry and two logical FLOPs per MAC. Tile padding counts issued lanes.
Run with assertions enabled.
"""
import math
import random
import struct
from bisect import bisect_left
from fractions import Fraction as F
from functools import lru_cache
from itertools import accumulate
from operator import mul


H, FF, E, K, L = 2560, 640, 512, 10, 48
BR, BOT, VOCAB, BLOCK = 4, 320, 248320, 32
TRUNK, MIXERS = BR*H, 2*L+1
PLE_OPS = 2*H*(TRUNK+H)


def title(number, name):
    print(f"\n{number}. {name}")


def dot(a, b):
    assert len(a) == len(b)
    return sum(map(mul, a, b))


def mv(w, x):
    return [dot(row, x) for row in w]


def norm(x):
    return math.sqrt(dot(x, x))


def sigmoid(z):
    e = math.exp(-abs(z))
    return (1 if z >= 0 else e)/(1+e)


def silu(z):
    return z*sigmoid(z)


def slope(z):
    p = sigmoid(z)
    return p+z*p*sigmoid(-z)


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def word(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


def from_word(i):
    return struct.unpack('<f', struct.pack('<I', i))[0]


def words(row):
    return struct.pack(f'<{len(row)}f', *row)


def top(scores, k=K):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]


def exp_bounds(x, n=48):
    """Rational enclosure of exp(x) by a positive series and a geometric tail."""
    x = F(x)
    assert 0 <= x < n+2
    term = total = F(1)
    for j in range(1, n+1):
        term *= x/j
        total += term
    return total, total + term*x/(n+1)/(1-x/(n+2))


def silu_bounds():
    title(1, "SiLU extrema and the TEAL/CATS magnitude threshold (F1)")
    # t/(1+exp(t)) peaks at t=1+w, where w*exp(1+w)=1.
    wl, wh = F(278464542, 10**9), F(278464544, 10**9)
    assert wl*exp_bounds(1+wl)[1] < 1 < wh*exp_bounds(1+wh)[0]
    assert -wh > F(-278465, 10**6)
    w = float((wl+wh)/2)
    assert abs(silu(-1-w)+w) < 1e-9 and abs(slope(-1-w)) < 1e-9

    # s'' has the sign of 2-z*tanh(z/2). On z>0 the product increases,
    # and the root satisfies (a-2)*exp(a)=a+2. At the root s'=1/2+a/4.
    al, ah = F(239935727, 10**8), F(239935729, 10**8)
    assert (al-2)*exp_bounds(al)[1] < al+2
    assert (ah-2)*exp_bounds(ah)[0] > ah+2
    lip_hi = F(1, 2)+ah/4
    assert lip_hi < F(11, 10)
    a = float((al+ah)/2)
    peak = .5+a/4
    assert abs(a*math.tanh(a/2)-2) < 1e-8 and abs(slope(a)-peak) < 2e-9
    z = F(12, 5)
    el, eh = exp_bounds(z)
    # s'(z)=e^z/(1+e^z)+z*e^z/(1+e^z)^2.
    assert el/(1+el)+z*el/(1+eh)**2 > 1+1/(4*exp_bounds(1)[0])
    # |s(z)| <= |z| since 0 <= p <= 1. At -t, p <= exp(-t) gives
    # |p-t*p*(1-p)| <= p*(1+t) <= (1+t)*exp(-t).
    for i in range(8193):
        t = i/128
        assert abs(silu(-t)) <= t*math.exp(-t) and abs(silu(t)) <= t
        assert abs(slope(-t)) <= (1+t)*math.exp(-t)
        assert abs(slope(-t)+slope(t)-1) < 1e-15
        assert max(abs(slope(t)), abs(slope(-t))) <= lip_hi
    g, x, alpha, up, down = 2**-10, 1, 1, 2**20, 2**20
    error = alpha*down*silu(g)*(up*x)
    assert 0 < g/2 < silu(g) < g < .01 and error > 2**29
    assert error == abs(alpha)*abs(down)*abs(silu(g))*abs(up)*abs(x)
    print(f"  Minimum {-w:.9f}, Lipschitz peak {peak:.9f} < 1.1")
    print("  Verified |s(z)| <= |z| and |s'(-t)| <= (1+t) exp(-t) for t >= 0")
    print(f"  s'(2.4)={slope(2.4):.9f} > 1+1/(4e)={1+1/(4*math.e):.9f}")
    print(f"  Gate {silu(g):.9f} < 0.01, omitted output {error:,.3f} > 2^29")
    return al, ah


def gauge():
    # Lift each common nonlinear evaluation to a rational. All subsequent
    # operations are exact, including the inverse non-dyadic diagonal.
    g = [(2, 1), (-3, 2), (1, -1), (0, 3)]
    u = [(3, -1), (1, 2), (-2, 4), (4, 1)]
    a = [(2, 3, -1, 5), (-3, 1, 2, 0)]
    perm = (2, 0, 3, 1)
    diag = (F(-3, 5), F(7), F(1, 4), F(-2))
    gp = [g[j] for j in perm]
    up = [[d*v for v in u[j]] for j, d in zip(perm, diag)]
    ap = [[row[j]/d for j, d in zip(perm, diag)] for row in a]

    def evaluate(gates, ups, downs, x):
        gs = [F(silu(v)) for v in mv(gates, x)]
        y = mv(downs, list(map(mul, gs, mv(ups, x))))
        # Squared Euclidean per-neuron charges avoid all square roots.
        charges = [s*s*dot(x, x)*dot(row, row)*dot(col, col)
                   for s, row, col in zip(gs, ups, zip(*downs), strict=True)]
        return y, charges

    for x in ((1, 2), (-2, 1), (0, 0), (2, -3)):
        y, charges = evaluate(g, u, a, x)
        yp, cp = evaluate(gp, up, ap, x)
        assert yp == y and cp == [charges[j] for j in perm]

    # Mixing gate and up in an orthogonal Hadamard basis and undoing the
    # basis on down spreads disjoint supports into a nonzero product.
    h = [[F((-1)**((i & j).bit_count()), 2) for j in range(4)] for i in range(4)]
    e0, e1 = (1, 0, 0, 0), (0, 1, 0, 0)
    base = list(map(mul, map(silu, e0), e1))
    mixed = mv(h, list(map(mul, map(silu, mv(h, e0)), mv(h, e1))))
    assert base == [0]*4 and mixed == [0, silu(.5), 0, 0] and mixed[1] > 0
    # T(e_j)=s(1)E_jj spans the diagonal algebra. A normalizer conjugates
    # its rank-one idempotents to rank-one diagonal idempotents, necessarily
    # coordinate projectors. Thus its nonzero columns occupy distinct axes.
    # Check that action on every generator for R=DP and for the mixing basis.
    for j in range(4):
        i = perm.index(j)
        col = [diag[k] if perm[k] == j else 0 for k in range(4)]
        row = [1/diag[k] if perm[k] == j else 0 for k in range(4)]
        assert [[a*b for b in row] for a in col] == [
            [int(k == l == i) for l in range(4)] for k in range(4)]
        assert h[0][j]*h[j][1] != 0  # Off-diagonal of H E_jj H.
    print(f"  Signed diagonal and permutation preserve output and charges, "
          f"Hadamard witness 0 -> {mixed[1]:.6f}")


# Integer charges have unit 2^-40. Round a certified upper bound outward
# before adding, so the block-prefix budget comparison is exact.
UNIT, BUDGET = 2**40, 2**40//10000


@lru_cache(maxsize=None)
def charge(preactivation, amplitude):
    amplitude = F(amplitude)
    z = F(preactivation)*amplitude
    lo, hi = exp_bounds(abs(z), 80)
    p_hi = hi/(1+hi) if z >= 0 else 1/(1+lo)
    return math.ceil(UNIT*abs(z)*p_hi*amplitude)


def block_fixture(width, expert, moving):
    # Eight input axes. Tokens activate one axis, so the gate/up GEMVs are
    # column reads. Down has two signed output coordinates per neuron.
    gates, ups, downs = [], [], []
    for j in range(width):
        lane = (j+expert) % 8
        gates.append(tuple(-24 if (lane+(t if moving else 0)) % 8 < 5 else 2
                           for t in range(8)))
        ups.append(tuple((-1)**((3*j+t+expert) % 7 < 3) for t in range(8)))
        downs.append(((-1)**(j % 5 < 2), (-1)**((j+expert) % 7 < 4)))
    return gates, ups, downs


def block_pass(weights, axis, amplitude):
    gates, ups, downs = weights
    prices = [charge(row[axis], amplitude) for row in gates]
    costs = [sum(prices[j:j+BLOCK]) for j in range(0, len(prices), BLOCK)]
    skip, spent = set(), 0
    for b in sorted(range(len(costs)), key=costs.__getitem__):
        if spent+costs[b] > BUDGET:
            break
        spent += costs[b]
        skip.add(b)
    # Evaluate only live up rows and down columns on the sparse replay.
    def project(omitted):
        out = [[], []]
        for j, g in enumerate(gates):
            if j//BLOCK in omitted:
                continue
            hidden = silu(g[axis]*amplitude)*(ups[j][axis]*amplitude)
            for col, d in zip(out, downs[j]):
                col.append(d*hidden)
        return tuple(map(math.fsum, out))
    dense, sparse = project(()), project(skip)
    error = max(abs(a-b) for a, b in zip(dense, sparse))
    assert error <= spent/UNIT <= BUDGET/UNIT
    return len(skip), dense, sparse


def packing():
    title(2, "SwiGLU gauges and offline K32 packing (F1b)")
    gauge()
    for name, width, experts in (("QFN", FF, K), ("Dense", 14336, 1)):
        total = width//BLOCK*experts
        for moving in (False, True):
            counts = [[0, 0] for _ in range(2)]
            for e in range(experts):
                weights = block_fixture(width, e, moving)
                # Calibrate once on all eight axes at unit amplitude. Held-out
                # tokens have different amplitudes and use the frozen layout.
                scores = [sum(charge(g, 1) for g in row) for row in weights[0]]
                order = sorted(range(width), key=scores.__getitem__)
                packed = tuple([matrix[j] for j in order] for matrix in weights)
                for t, (axis, amp) in enumerate(((1, 15/16), (4, 17/16))):
                    raw, ref, _ = block_pass(weights, axis, amp)
                    grouped, check, sparse = block_pass(packed, axis, amp)
                    assert ref == check
                    if grouped:
                        assert ref != sparse
                    counts[t][0] += raw
                    counts[t][1] += grouped
            expected = 0 if moving else experts*((width*5//8)//BLOCK)
            assert counts == [[0, expected], [0, expected]]
            assert moving or 2*expected > total
            print(f"  {name:5} {'moving    ' if moving else 'persistent'} "
                  f"scattered / packed skips {counts[0][0]} / {expected} of {total} K32 "
                  "(both held-out tokens)")


def expert(g, u, a, x):
    return mv(a, [silu(v)*w for v, w in zip(mv(g, x), mv(u, x), strict=True)])


def whole_experts():
    title(3, "Early whole-expert bounds, renormalization and INT4 cutoff (F2)")
    # Both rows of each matrix are orthogonal with equal length. Its
    # Euclidean operator norm is therefore exactly the length of one row.
    g, u, a = ((3, 4), (-4, 3)), ((1, -2), (2, 1)), ((2, 1), (-1, 2))
    for m in (g, u, a):
        assert dot(*m) == 0 and dot(m[0], m[0]) == dot(m[1], m[1])
    op = math.prod(norm(m[0]) for m in (a, g, u))
    rows = sum(norm(d)*norm(v)*norm(w) for d, v, w in zip(zip(*a), g, u))
    assert math.isclose(op, 25) and math.isclose(rows, 50)
    for x in ((1, 2), (0, 0), (3, -4), (-1, 0)):
        for alpha in (1/16, 1/2, 1):
            err = alpha*norm(expert(g, u, a, x))
            assert err <= alpha*min(op, rows)*dot(x, x)
    # Nonzero routed experts with small down columns. Charge the entire
    # dropped set before touching its projections, keeping slot weights fixed.
    x, budget = (1, 2), 1e-5
    weights = [1/8]*6+[1/16]*4
    scales = [1]*8+[2**-24]*2
    assert sum(weights) == 1
    prices = [w*s*min(op, rows)*dot(x, x) for w, s in zip(weights, scales)]
    spent, omit = 0., []
    for i in sorted(range(K), key=prices.__getitem__):
        if spent+prices[i] > budget:
            break
        spent += prices[i]
        omit.append(i)
    def routed(ids):
        out = [0., 0.]
        for i in ids:
            down = [[scales[i]*v for v in row] for row in a]
            y = expert(g, u, down, x)
            out = [v+weights[i]*w for v, w in zip(out, y)]
        return out
    dense, pruned = routed(range(K)), routed(i for i in range(K) if i not in omit)
    assert omit == [8, 9] and 0 < math.dist(dense, pruned) <= spent <= budget
    print(f"  Omitted {len(omit)}/{K} routed experts, "
          f"measured error {math.dist(dense, pruned):.3e} <= charge {spent:.3e}")
    for gate_row, expected in (((-8, -2), -12), ((-8, -5), -18)):
        z = dot(gate_row, x)
        beta = sigmoid(z)
        bounds = [beta*c*dot(x, x) for c in (op, rows)]
        # The decision uses only the scalar gate, input norm and offline weights.
        skip = min(bounds) <= budget
        shared = [0, 0] if skip else [beta*v for v in expert(g, u, a, x)]
        actual = norm([v-beta*w for v, w in zip(shared, expert(g, u, a, x))])
        assert z == expected and skip == (z == -18) == (max(bounds) <= budget)
        assert (actual > 0) == skip and actual <= min(bounds)
    print(f"  Shared gate z=-18 skips, error {actual:.3e}, "
          f"operator / neuron-sum bounds {bounds[0]:.3e} / {bounds[1]:.3e}")

    q, kept = F(1, 4), (3, 0)
    c = q/(1-q)
    for removed, expected in (((0, 1), (1, 2)), ((1, 0), (1, 0)),
                              ((F(1, 2), 0), (F(1, 4), F(1, 4)))):
        ref = [a+b for a, b in zip(kept, removed)]
        plain = [v-y for v, y in zip(kept, ref)]
        ren = [v/(1-q)-y for v, y in zip(kept, ref)]
        before, after = dot(plain, plain), dot(ren, ren)
        assert (before, after) == expected
        assert after-before == c*c*dot(kept, kept)-2*c*dot(kept, removed)
    assert kept[0]/(1-q) == 1/q == 4
    print("  q=1/4 squared errors, orthogonal 1 -> 2, equal outputs 1 -> 0")
    size = FF*H
    proxy, dense = size//2+4*(size//BLOCK), 3*4*size
    cutoff = F(proxy, dense)
    assert cutoff == F(5, 96)
    for p in (F(1, 20), cutoff, F(1, 16)):
        assert (proxy+(1-p)*dense < dense) == (p > cutoff)
    print(f"  INT4 codes + FP32 scales, traffic improves at p > {cutoff} "
          f"({100*float(cutoff):.4f}%)")


def fp32_prob(values, pairwise=False):
    if pairwise:
        level = values
        while len(level) > 1:
            level = [f32(a+b) for a, b in zip(level[::2], level[1::2])]+(
                level[-1:] if len(level) % 2 else [])
        total = level[0]
    else:
        total = 0.
        for x in values:
            total = f32(total+x)
    return [f32(x/total) for x in values]


def fp32_router(logits):
    shift = max(logits)
    def exponential(i):
        return f32(math.exp(f32(logits[i]-shift)))
    probs = fp32_prob([exponential(i) for i in range(len(logits))])
    legacy, direct = top(probs), top(logits)
    return ((legacy, fp32_prob([probs[i] for i in legacy])),
            (direct, fp32_prob([exponential(i) for i in direct])))


def hadamard(x):
    n = len(x)
    assert n == 64
    y, width = list(x), 1
    while width < n:
        for j in range(0, n, 2*width):
            for i in range(j, j+width):
                a, b = y[i], y[i+width]
                y[i], y[i+width] = a+b, a-b
        width *= 2
    return [v/8 for v in y]


def screening():
    # A 64-coordinate router restriction. Store the original weights in
    # input coordinates. The dyadic Hadamard transform, dots and squared
    # residual comparisons in this fixture are exactly representable.
    rng = random.Random(315)
    x = hadamard([1]+[0]*63)
    tx = hadamard(x)
    weights, proxies = [], []
    for i in range(E):
        first = 1 if i % 3 else 4.625
        if i in (0, 9, 10):
            first = 5
        if 1 <= i <= 8:
            first = 6.5
        if i == 30:
            first = 6.25
        noise = [rng.choice((-1, 1))/64 for _ in range(62)]
        transformed = [first, 7]+([0]*62 if i == 0 else noise)
        row = hadamard(transformed)
        weights.append(row)
        tw = hadamard(row)
        assert tw == transformed
        tiers = []
        for step, limit in ((1, 7), (1/16, 127)):
            codes = [round(t/step) for t in tw]
            assert all(-limit <= v <= limit for v in codes)
            residual = [w-step*v for w, v in zip(tw, codes)]
            tiers.append((step, codes, dot(residual, residual)))
        proxies.append(tiers)

    seeds = list(range(1, K+1))
    exact = {i: dot(weights[i], x) for i in seeds}
    threshold = min(exact.values())
    live = list(range(E))
    xnorm2 = dot(x, x)
    rejected = []
    for tier in (0, 1):
        survivors = []
        for i in live:
            step, codes, error2 = proxies[i][tier]
            center, radius2 = step*dot(codes, tx), error2*xnorm2
            if i in exact:
                continue
            gap = threshold-center
            if gap > 0 and gap*gap > radius2:
                rejected.append(i)
            else:
                survivors.append(i)
        assert 0 in survivors and 0 < len(survivors) < len(live)
        live = survivors
    exact.update((i, dot(weights[i], x)) for i in live)
    selected = sorted(exact, key=lambda i: (-exact[i], i))[:K]
    dense = mv(weights, x)
    for z, tiers in zip(dense, proxies):
        assert all((z-step*dot(codes, tx))**2 <= error2*xnorm2
                   for step, codes, error2 in tiers)
    assert selected == top(dense) == [*range(1, 9), 30, 0]
    assert all(dense[i] < threshold for i in rejected)
    assert len(exact)+len(rejected) == E
    print(f"  Hadamard INT4/INT8 screen excludes {len(rejected)}/{E}, "
          f"refines {len(exact)} including seeds, exact top ten")

    # AVx needs rD + Nr MACs before exact refinement of J original rows.
    for n, j in ((E, len(exact)), (VOCAB, K)):
        cutoff = F((n-j)*H, H+n)
        limit = math.ceil(cutoff)-1
        for r in (0, 16, limit, limit+1):
            work = 2*(r*H+n*r+j*H)
            assert (work < 2*n*H) == (r < cutoff) == (r <= limit)
        print(f"  SVD N={n:,}, J={j}, largest profitable rank {limit:,}")


def router():
    title(4, "Top ten before softmax and binary32 routing (F3)")
    rng = random.Random(512)
    # Real logits m*log(2) give exact rational exponentials after shifting.
    for exponents in ([0]*E, [rng.randrange(-18, 12) for _ in range(E)]):
        shift = max(exponents)
        mass = [F(2)**(v-shift) for v in exponents]
        total = sum(mass)
        probs = [p/total for p in mass]
        ids = top(exponents)
        assert top(probs) == ids
        gathered = [probs[i] for i in ids]
        renorm = [p/sum(gathered) for p in gathered]
        selected_sum = sum(mass[i] for i in ids)
        assert renorm == [mass[i]/selected_sum for i in ids]
    saved = E-K
    assert (saved, L*saved, F(saved, E)) == (502, 24096, F(251, 256))
    print(f"  Real top ten saves {saved}/{E} exponentials ({100*saved/E:.6f}%), "
          f"{L*saved:,} per token over {L} layers")

    # Enclose both exponentials inside the actual RN-even FP32 cells.
    for t in (7, 8):
        el, eh = exp_bounds(t)
        bits = word(math.exp(-t))
        center = F(from_word(bits))
        assert (center+F(from_word(bits-1)))/2 < 1/eh <= 1/el < (center+F(from_word(bits+1)))/2
    (li, lw), (di, dw) = fp32_router([0]+[-7]*9+[-8]*502)
    a, b = word(lw[0]), word(dw[0])
    assert li == di == list(range(K))
    assert (a, b, b-a) == (0x3f7dea82, 0x3f7dea8f, 13)
    (li, _), (di, _) = fp32_router([1]*9+[0, from_word(1)]+[-3]*501)
    assert di == [*range(9), 10] and li == list(range(K))
    print(f"  Left-fold FP32 winner {a:#010x} / {b:#010x}, {b-a} ULP, "
          f"rounded-tie last ID raw {di[-1]}, probability {li[-1]}")

    # Common shifted exponential words and fixed IDs. In the relative-error
    # regime the common stored full denominator cancels. Comparing the two
    # divisions and depth-d sums bounds the ratio by R below. Adjacent words
    # above the smaller v are spaced at least u*v apart.
    u = F(1, 2**24)
    for depth, limit in ((9, 23), (4, 13)):
        ratio = ((1+u)/(1-u))**(depth+2)
        assert math.ceil((ratio-1)/u) == limit
        for _ in range(32):
            # All divisions are normal and both paths use the same IDs.
            exps = sorted([f32(math.exp(-rng.random()*20)) for _ in range(E-1)]+[1.],
                          reverse=True)
            legacy = fp32_prob(fp32_prob(exps)[:K], depth == 4)
            direct = fp32_prob(exps[:K], depth == 4)
            assert max(abs(word(v)-word(w)) for v, w in zip(legacy, direct)) <= limit
    print("  Relative-error ULP bounds, depth 9 <= 23, depth 4 <= 13")
    screening()


def issued(n, buckets):
    full, tail = divmod(n, buckets[-1])
    return full*buckets[-1]+(buckets[bisect_left(buckets, tail)] if tail else 0)


def routes(kind, batch, rng):
    counts = [0]*E
    if isinstance(kind, float):
        cumulative = list(accumulate(i**-kind for i in range(1, E+1)))
    for t in range(batch):
        if kind == "balanced":
            ids = [(t+j) % E for j in range(K)]
        elif kind == "uniform":
            ids = rng.sample(range(E), K)
        else:
            # Rejection of already-drawn IDs samples Zipf without replacement.
            ids = []
            while len(ids) < K:
                i = bisect_left(cumulative, rng.random()*cumulative[-1])
                if i not in ids:
                    ids.append(i)
        assert len(set(ids)) == K
        for i in ids:
            counts[i] += 1
    assert sum(counts) == K*batch and max(counts) <= batch
    return counts


def tile_padding():
    batch = 512
    policies = [(64,), (16, 32, 64), (8, 16, 32, 64), (4, 8, 16, 32, 64),
                (1, 2, 4, 8, 16, 32, 64)]
    peaks = []
    for buckets in policies:
        # Only the first occupied tail in each bucket can maximize its ratio.
        # Adding full largest tiles forms a weighted average with one.
        peak = max(F(b, prev+1) for prev, b in zip((0,)+buckets, buckets))
        assert max(F(issued(n, buckets), n) for n in range(1, batch+1)) == peak
        peaks.append(peak)
    assert peaks == [64, 16, 8, 4, F(64, 33)] and peaks[-1] < 2
    print(f"  Sharp tail ratios for smallest buckets (64,16,8,4,1) = "
          f"{', '.join(map(str, peaks))}")
    rng = random.Random(472)
    zipf_peaks = []
    for kind in ("balanced", "uniform", .8, 1., 1.2, 1.5):
        counts = routes(kind, batch, rng)
        active, useful = sum(v > 0 for v in counts), sum(counts)
        totals = [sum(issued(n, policy) for n in counts) for policy in policies]
        # Independently tally each tail class by its two boundaries.
        full = sum(n//64*64 for n in counts)
        for policy, total in zip(policies, totals):
            tails = sum(b*sum(prev < n % 64 <= b for n in counts)
                        for prev, b in zip((0,)+policy, policy))
            assert total == full+tails
        assert totals == sorted(totals, reverse=True)
        assert all(useful <= p <= peak*useful for p, peak in zip(totals, peaks))
        assert useful <= totals[0] <= useful+active*(64-1)
        if kind == "balanced":
            assert counts == [10]*E
            assert totals == [32768, 8192, 8192, 8192, 8192]
            ratio, dead = F(totals[0], useful), 1-F(useful, totals[0])
            assert useful == 5120 and ratio == F(32, 5) and dead == F(27, 32)
            cost = 6*H*FF
            assert (totals[0]*cost, useful*cost) == (322122547200, 50331648000)
            print(f"  T64 balanced {totals[0]:,}/{useful:,} rows, "
                  f"{float(ratio):.1f}x, {100*float(dead):.3f}% dead, "
                  f"{totals[0]*cost/1e9:.2f} / {useful*cost/1e9:.2f} GFLOP")
        label = kind if isinstance(kind, str) else f"Zipf {kind:.1f}"
        if isinstance(kind, float):
            zipf_peaks.append(max(counts))
        print(f"  {label:8} {active:3} active, issued rows " +
              " ".join(f"{p:6,}" for p in totals))
    assert all(a < b for a, b in zip(zipf_peaks, zipf_peaks[1:]))


@lru_cache(maxsize=None)
def silu_enclosure(z):
    """Bound SiLU and the absolute derivative at one rational argument."""
    el, eh = exp_bounds(abs(z), 24)
    if z >= 0:
        pl, ph = el/(1+el), eh/(1+eh)
    else:
        pl, ph = 1/(1+eh), 1/(1+el)
    sl, sh = sorted((z*pl, z*ph))
    dl, dh = sorted((z*pl*(1-ph), z*ph*(1-pl)))
    return sl, sh, max(abs(pl+dl), abs(ph+dh))


def p4(critical):
    # X=CQ+E for the first two coordinate axes. Bound the two projected
    # residuals independently, then carry the product radius through down.
    rng = random.Random(418)
    g, u = [[[rng.randrange(-8, 9)/8 for _ in range(4)] for _ in range(12)]
            for _ in range(2)]
    down = [[rng.randrange(-8, 9)/8 for _ in range(12)] for _ in range(5)]
    for _ in range(96):
        x = [rng.randrange(-16, 17)/8 for _ in range(2)]
        e = [0, 0]+[rng.choice((-1, 1))/64 for _ in range(2)]
        x0 = x+[0, 0]
        full = [v+w for v, w in zip(x0, e)]
        base, exact, bounds = [], [], []
        for gate, up in zip(g, u):
            z, v, a, b = map(F, (dot(gate, x0), dot(up, x0), dot(gate, e), dot(up, e)))
            assert (z+a, v+b) == (dot(gate, full), dot(up, full))
            s, t = F(silu(float(z))), F(silu(float(z+a)))
            h0, h = s*v, t*(v+b)
            assert h-h0 == (t-s)*(v+b)+s*b
            # Check the Euclidean P4 row certificate squared. Explicit
            # componentwise reconstruction residuals also give dyadic radii.
            assert a*a <= dot(e, e)*dot(gate, gate) and b*b <= dot(e, e)*dot(up, up)
            A, B = (F(sum(abs(i*j) for i, j in zip(row, e))) for row in (gate, up))
            assert abs(a) <= A and abs(b) <= B
            lo, hi = z-A, z+A
            al, ah = critical
            local = max(silu_enclosure(p)[2] for p in (lo, hi))
            if lo <= ah and al <= hi or lo <= -al and -ah <= hi:
                local = max(local, F(1, 2)+ah/4)
            sl, sh, _ = silu_enclosure(z)
            smax = max(abs(sl), abs(sh))
            radius = local*A*(abs(v)+B)+smax*B
            assert local < F(11, 10) and abs(h-h0) <= radius
            # Enclose the true transcendental product difference independently
            # using the identity. An unchanged gate has exactly zero difference.
            tl, th, _ = silu_enclosure(z+a)
            change = max(abs(tl-sh), abs(th-sl)) if a else 0
            assert change*abs(v+b)+smax*abs(b) <= radius
            base.append(float(h0))
            exact.append(float(h))
            bounds.append(float(radius))
        # Independently compress the down input by omitting its final lane.
        coarse = base[:-1]+[0]
        for row in down:
            err = abs(dot(row, exact)-dot(row, coarse))
            assert err <= dot(list(map(abs, row)), bounds)+abs(row[-1]*base[-1])

    # Count the actual GEMM/GEMV/dot schedule. Each basis row takes a norm
    # dot and two products against the preceding rows for Gram-Schmidt.
    batch, rank = 512, 8
    cases = (
        ("Shared gate/up", H, 2*FF, 2, False, 3355443200, 118251520),
        ("Shared down, post-SiLU", FF, H, 504, True, 1677721600, 1688289280),
        ("Shared down, planted", FF, H, 0, False, 1677721600, 57753600),
        ("Router", H, E, 2, False, 1342177280, 72663040),
        ("HC down", TRUNK, BOT, 0, False, 3355443200, 224133120),
        ("HC up, one bank", BOT, TRUNK, 0, False, 3355443200, 141598720))
    print("  SwiGLU componentwise P4 bound passed, B=512 dense / P4 dot FLOPs")
    for name, d, m, promoted, fallback, dense_ref, p4_ref in cases:
        prep = sum(2*d+4*i*d for i in range(rank))+4*batch*d*rank
        dense = 2*batch*d*m
        projected = 2*((rank+promoted)*d*m+(batch-promoted)*rank*m)
        work = prep+(dense if fallback else projected)
        assert fallback == (prep+projected >= dense)
        assert (dense, work) == (dense_ref, p4_ref)
        print(f"  {name:22} {dense:13,} / {work:13,}")


def tiling(critical):
    title(5, "Prefill tile-padding minimax and SwiGLU P4 perturbation (F4)")
    tile_padding()
    p4(critical)


def q8(block):
    """K32 FP32-scale fixture with nearest/even codes and rounded decode."""
    assert len(block) == BLOCK
    scale = f32(max(map(abs, block))/127)
    codes = [max(-127, min(127, round(f32(v/scale)))) if scale else 0 for v in block]
    return scale, codes, [f32(scale*v) for v in codes]


def two_term(latent):
    assert len(latent) % BLOCK == 0
    primary, residual = [], []
    for j in range(0, len(latent), BLOCK):
        block = latent[j:j+BLOCK]
        _, _, p = q8(block)
        _, _, r = q8([f32(v-w) for v, w in zip(block, p)])
        primary.extend(p)
        residual.extend(r)
    return primary, residual


def rms(row):
    scale = math.sqrt(dot(row, row)/len(row)+1e-6)
    return [f32(v/scale) for v in row]


def mix(gates, branches, rounded):
    """Same branch order on both paths, including signed branch products."""
    width = len(gates)//BR
    assert len(branches) == len(gates) == BR*width
    out = []
    for i in range(width):
        value = 0.
        for j in range(i, len(gates), width):
            term = branches[j]*gates[j]
            value = f32(value+f32(term)) if rounded else value+term
        out.append(f32(value/BR) if rounded else value/BR)
    return out


def hyperconnections():
    title(6, "TwoTermQ8 HC sensitivity and binary32 saturation (F5)")
    # With fixed normalized branches the coordinate derivative is n*sigma'/4.
    # At zero the sigmoid derivative attains 1/4, making 1/16 sharp.
    assert F(1, BR)*F(1, 2)*(1-F(1, 2)) == F(1, 16)
    h = 2**-10
    assert .06249999 < (sigmoid(h)-sigmoid(-h))/(2*h*BR) < 1/16

    # RN-even cell around one is asymmetric. Its endpoints are exact dyadics.
    one = word(1)
    lo, hi = (from_word(one-1)+1)/2, (1+from_word(one+1))/2
    assert (lo, hi) == (1-2**-25, 1+2**-24)
    assert word(math.nextafter(lo, 0)) == one-1 and word(math.nextafter(hi, 2)) == one+1
    for code in (word(.5), one, one+1, word(2), word(17.25)):
        v = from_word(code)
        left, right = (from_word(code-1)+v)/2, (v+from_word(code+1))/2
        # An odd word loses the midpoint tie at either end of its cell.
        if code % 2:
            assert (word(left), word(right)) == (code-1, code+1)
            left, right = math.nextafter(left, v), math.nextafter(right, v)
        assert word(left) == word(right) == code
        assert all(word(left+(right-left)*j/64) == code for j in range(65))
    # sigma(z) >= lo iff exp(z) >= lo/(1-lo). Monotonicity proves the
    # statement for the entire positive ray under correctly rounded sigmoid.
    assert exp_bounds(18)[0] > F(lo)/(1-F(lo)) == 2**25-1
    assert word(sigmoid(17)) == one-1
    assert all(word(sigmoid(z)) == one for z in (18, 19, 32, 256, 1024))
    print(f"  FP32 sigmoid(18)={one:#010x}, rounding-cell endpoints and ties verified")

    rng = random.Random(684)
    width = 16
    branches = [v for _ in range(BR) for v in rms([rng.uniform(-2, 2) for _ in range(width)])]
    down = [[rng.randrange(-8, 9)/8 for _ in branches] for _ in range(BOT)]
    latent = [f32(silu(z/4)) for z in mv(down, branches)]
    primary, resid = two_term(latent)
    assert any(primary) and any(resid)
    pivot = primary.index(max(primary))
    mags = [max(map(abs, resid[j:j+BLOCK])) for j in range(0, BOT, BLOCK)]
    base = [[rng.randrange(-4, 5)/64 for _ in primary] for _ in branches]
    for saturated in (False, True):
        up = [row[:] for row in base]
        if saturated:
            for row in up:
                row[pivot] += math.ceil(22/primary[pivot])
        center, delta = mv(up, primary), mv(up, resid)
        # The block maxima are from the decoded second bank which the full
        # path consumes. Small dyadic weights keep these binary64 dots exact.
        rho = [sum(m*sum(map(abs, row[j:j+BLOCK]))
                   for j, m in zip(range(0, BOT, BLOCK), mags)) for row in up]
        assert all(abs(d) <= r for d, r in zip(delta, rho))
        full = [a+b for a, b in zip(center, delta)]
        ref = mix(list(map(sigmoid, full)), branches, False)
        coarse = mix(list(map(sigmoid, center)), branches, False)
        # Nearest point to zero maximizes sigma' over the whole interval.
        closest = [max(0, abs(z)-r) for z, r in zip(center, rho)]
        deriv = [sigmoid(t)*sigmoid(-t) for t in closest]
        for i, (v, w) in enumerate(zip(ref, coarse)):
            ids = range(i, len(branches), width)
            global_bound = sum(abs(branches[j]*delta[j]) for j in ids)/16
            local = sum(abs(branches[j]*delta[j])*deriv[j] for j in ids)/BR
            certified = sum(abs(branches[j])*rho[j]*deriv[j] for j in ids)/BR
            assert abs(v-w) <= local <= global_bound and local <= certified
            if saturated:
                assert 0 < certified < sum(abs(branches[j])*rho[j] for j in ids)/16*1e-6

        # Each bank dot is rounded once, then the two words are added. RN
        # is monotone at every step. Propagate both endpoints through signed
        # products and the ordered binary32 branch reduction.
        z0 = list(map(f32, center))
        zfull = [f32(z+f32(d)) for z, d in zip(z0, delta)]
        lows = [f32(z-f32(r)) for z, r in zip(z0, rho)]
        highs = [f32(z+f32(r)) for z, r in zip(z0, rho)]
        assert all(l <= z <= h for l, z, h in zip(lows, zfull, highs))
        passes = min(lows) >= 18
        assert passes == saturated
        def gates(logits):
            return [f32(sigmoid(z)) for z in logits]
        gl, gh = gates(lows), gates(highs)
        ml = mix([l if n >= 0 else h for l, h, n in zip(gl, gh, branches)], branches, True)
        mh = mix([h if n >= 0 else l for l, h, n in zip(gl, gh, branches)], branches, True)
        actual = mix(gates(zfull), branches, True)
        candidate = mix(gates(z0), branches, True)
        assert all(l <= v <= h for l, v, h in zip(ml, actual, mh))
        if passes:
            assert all(word(v) == one for v in gl+gh)
            assert words(ml) == words(mh) == words(candidate) == words(actual)
        else:
            assert words(candidate) != words(actual)
        print(f"  Four-branch {'saturated' if saturated else 'ordinary'} HC, "
              f"real max error {max(abs(v-w) for v, w in zip(ref, coarse)):.3e}, "
              f"FP32 saturation screen {'passes' if passes else 'refines'}")

    block_ops, col_ops = 2*BLOCK*TRUNK, 2*2*TRUNK
    ceiling = block_ops*(BOT//BLOCK)*MIXERS
    assert (block_ops, ceiling, col_ops) == (655360, 635699200, 40960)
    # Construct a K32 from FP32 words, derive amax, scale, code and decode.
    block = [8.5330810546875, from_word(0x3f349b0e)]+[0.]*30
    scale, codes, decoded = q8(block)
    res = abs(f32(block[1]-decoded[1]))
    assert codes[:2] == [127, 10] and res == 0.03359484672546387
    assert scale/2 == 0.033594805747270584 < res
    print(f"  Residual {res} > half-step {scale/2}")
    print(f"  Correction {block_ops:,} FLOPs/K32, {ceiling:,}/token over "
          f"{MIXERS} mixers, {col_ops:,}/double-zero column")


def linear32(w, x):
    out = []
    for row in w:
        acc = 0.
        for a, b in zip(row, x, strict=True):
            acc = f32(acc+f32(a*b))
        out.append(acc)
    return out


def softmax32(z):
    peak = max(z)
    return fp32_prob([f32(math.exp(f32(v-peak))) for v in z])


def final_layer():
    # Narrow causal replay. Keep four branches, independent cache projections,
    # real index selection, ten routed experts, the shared gate and terminal HC.
    rng, width, count = random.Random(147), 8, 12
    trunk = BR*width
    def matrix(m, n):
        return [[rng.randrange(-6, 7)/16 for _ in range(n)] for _ in range(m)]
    def hc_weights():
        return matrix(BLOCK, trunk), matrix(trunk, BLOCK), matrix(BR, trunk)
    att_hc, ffn_hc, end_hc = (hc_weights() for _ in range(3))
    wk, wv, wi = matrix(4, width), matrix(width, width), matrix(3, width)
    wq, wgate, wiq = matrix(4, width), matrix(width, width), matrix(3, width)
    wo, router_w, shared_w = matrix(width, width), matrix(16, width), matrix(1, width)
    bank = [(matrix(6, width), matrix(6, width), matrix(width, 6)) for _ in range(17)]
    head = matrix(48, width)
    rows = [matrix(1, trunk)[0] for _ in range(count)]
    def hc_read(x, w):
        n = [v for j in range(0, trunk, width) for v in rms(x[j:j+width])]
        bottleneck = [f32(silu(v/4)) for v in linear32(w[0], n)]
        p, r = two_term(bottleneck)
        z = [f32(a+b) for a, b in zip(linear32(w[1], p), linear32(w[1], r))]
        return mix([f32(sigmoid(v)) for v in z], n, True), n

    def replay(mode):
        cache = ([], [], [])
        logits, changed = [], {}
        for t, row in enumerate(rows):
            inp, n = hc_read(row, att_hc)
            early = t < count-1
            for name, entries, w in zip(("K", "V", "k_idx"), cache, (wk, wv, wi)):
                value = linear32(w, inp)
                if early and mode == name:
                    value = [f32(-v) for v in value]
                entries.append(value)
            if early and mode == "omit":
                continue
            def stage(name, values):
                if early and mode == "perturb":
                    changed[name] = changed.get(name, 0)+1
                    perturbed = [f32(v+.125) for v in values]
                    assert all(a != b for a, b in zip(values, perturbed))
                    return perturbed
                return values
            def write(name, residual, normalized, block, weights):
                inj = stage(name+" injection", linear32(weights[2], normalized))
                gains = [f32(2*sigmoid(v/4)) for v in inj]
                return stage(name+" write", [f32(v+f32(gains[j//width]*block[j % width]))
                                             for j, v in enumerate(residual)])

            keys, values, index = cache
            iq = stage("index query", linear32(wiq, inp))
            # Pool complete four-row index blocks. Attend the best complete
            # block and the unpooled causal tail, as well as the current row.
            pools = [list(range(j, j+4)) for j in range(0, t-2, 4)]
            visible = list(range(4*len(pools), t+1))
            if pools:
                scores = [dot(iq, [sum(index[i][c] for i in pool)/4 for c in range(3)])
                          for pool in pools]
                visible = pools[top(scores, 1)[0]]+visible
            if t not in visible:
                visible.append(t)
            q = stage("Q", linear32(wq, inp))
            gates = stage("attention gate", linear32(wgate, inp))
            prob = softmax32([dot(q, keys[i])/2 for i in visible])
            ctx = stage("attention", [f32(dot(prob, [values[i][c] for i in visible]))
                                      for c in range(width)])
            gated = stage("gated context", [f32(v*sigmoid(s)) for v, s in zip(ctx, gates)])
            out = stage("O", linear32(wo, gated))
            mid = write("attention HC", row, n, out, att_hc)
            x, n = hc_read(mid, ffn_hc)
            x = stage("FFN HC read", x)
            scores = stage("router", linear32(router_w, x))
            probs = softmax32(scores)
            ids = top(probs)
            weights = fp32_prob([probs[i] for i in ids])
            shared = sigmoid(stage("shared gate", linear32(shared_w, x))[0])
            def run_expert(i):
                g, u, a = bank[i]
                return linear32(a, [f32(silu(s)*v) for s, v in
                                    zip(linear32(g, x), linear32(u, x))])
            ys = [stage("routed expert", run_expert(i)) for i in ids]
            sy = stage("shared expert", run_expert(-1))
            y = stage("MoE fold", [f32(dot(weights, col)+shared*v)
                                   for col, v in zip(zip(*ys), sy)])
            end = write("FFN HC", mid, n, y, ffn_hc)
            readout = stage("terminal HC", hc_read(end, end_hc)[0])
            logits.append(stage("LM head", linear32(head, rms(readout))))
        return logits, cache, changed

    baseline, ref, _ = replay("dense")
    assert len(baseline) == count and any(baseline[-1])
    assert all(len({words(row) for row in entries}) == count for entries in ref)
    for mode in ("perturb", "omit"):
        logits, cache, changes = replay(mode)
        if mode == "perturb":
            stages = {"index query", "Q", "attention gate", "attention", "gated context",
                      "O", "attention HC injection", "attention HC write", "FFN HC read",
                      "router", "shared gate", "routed expert", "shared expert",
                      "MoE fold", "FFN HC injection", "FFN HC write", "terminal HC", "LM head"}
            assert changes == {s: (count-1)*(K if s == "routed expert" else 1) for s in stages}
            assert len(logits) == count
            assert all(words(a) != words(b) for a, b in zip(logits[:-1], baseline[:-1]))
        else:
            assert len(logits) == 1
        assert words(logits[-1]) == words(baseline[-1])
        assert all([words(row) for row in rows_a] == [words(row) for row in rows_b]
                   for rows_a, rows_b in zip(cache, ref, strict=True))
    # Positive controls cross the cache boundary. The final query really can
    # observe an earlier key, value, or index-key change in this fixture.
    for name in ("K", "V", "k_idx"):
        logits, _, _ = replay(name)
        assert words(logits[-1]) != words(baseline[-1])
    print(f"  {count} causal rows, perturb or omit {count-1} suffixes, "
          "final logits and all K/V/k_idx words match (max diff 0.0)")


EOS = 248044


def ple_keys(tokens, history=(EOS, EOS)):
    # Synthetic table metadata. Each of the eight heads for a given order
    # takes the common suffix XOR modulo its own vocabulary, then adds its
    # table offset. A preceding EOS invalidates the older trigram member.
    keys = []
    a, b = history
    for token in tokens:
        bigram = token*1777 ^ b*3701
        trigram = bigram ^ (EOS if b == EOS else a)*10789
        keys.append(tuple(i*2053+(bigram if i < 8 else trigram) % (2011+2*i)
                          for i in range(16)))
        a, b = b, token
    return keys, (a, b)


def ple_dedup():
    # Full 16x160 gather and [4H,H], [H,H] projections. Sparse two-tap
    # rows make the full-shape replay cheap. All products and sums are small
    # integers exactly representable in binary32, including negative entries.
    @lru_cache(maxsize=None)
    def table_row(i):
        rng = random.Random(i)
        return tuple(rng.randrange(-8, 9) for _ in range(160))

    def project(key):
        assert len(key) == 16
        x = [v for i in key for v in table_row(i)]
        assert len(x) == H
        k = [gain*v+w for gain, shift in ((1, 1), (-2, 3), (3, 5), (-1, 11))
             for v, w in zip(x, x[shift:]+x[:shift])]
        v = [2*a-b for a, b in zip(x, x[7:]+x[:7])]
        return words(k), words(v)

    rng = random.Random(613)
    fixtures = (("passage", [20, 11, 40, 9, 32, 41, 21, 8]*16, 10),
                ("EOS resets", [19, 18, EOS, 17, 15, EOS, 18, 15]*16, 10),
                ("distinct", rng.sample(range(11000), 128), 128))
    for label, tokens, expected in fixtures:
        keys, final = ple_keys(tokens)
        for split in (1, 3, 69, 127):
            first, prev = ple_keys(tokens[:split])
            rest, end = ple_keys(tokens[split:], prev)
            assert first+rest == keys and end == final
        cache = {}
        for key in keys:
            if key not in cache:
                cache[key] = project(key)
        assert len(cache) == expected
        # Compare both entire projected word arrays after scattering to each
        # original token position, including the dense path's repeated work.
        assert all(cache[key] == project(key) for key in keys)
        b, unique = len(keys), len(cache)
        dense, compact = b*PLE_OPS, unique*PLE_OPS
        saved = dense-compact
        assert PLE_OPS == 65536000 and saved == 65536000*(b-unique)
        if unique == 10:
            assert (dense, compact, saved) == (8388608000, 655360000, 7733248000)
            assert F(dense, compact) == F(64, 5)
        print(f"  PLE {label:10} {b} -> {unique} tuples, {dense/compact:.1f}x, "
              f"{saved:,} projection FLOPs saved, max diff 0.0")
    k1, k2 = (ple_keys([7], (a, 20))[0][0] for a in (1, 2))
    assert k1[:8] == k2[:8] and k1[8:] != k2[8:] and project(k1) != project(k2)
    assert ple_keys([7], (1, EOS)) == ple_keys([7], (2, EOS))


def final_ledgers():
    router_cost, triplet = 2*H*E, 6*H*FF
    moe = router_cost+(K+1)*triplet+2*H
    hc_read = 2*TRUNK*BOT + 2*(2*BOT*TRUNK)
    inject = 2*BR*TRUNK
    suffix = moe+(hc_read+inject)+hc_read
    q_gate_o = 3*2*H*(24*256)
    basic = suffix+q_gate_o
    # Two mixers each perform one final addition per TwoTermQ8 output.
    with_adds = basic+2*TRUNK
    expanded = with_adds+inject+2*H*(4*128)
    head = 2*H*VOCAB
    assert (moe, hc_read, inject, q_gate_o) == (110760960, 19660800, 81920, 94371840)
    assert (suffix, basic, with_adds, expanded) == (150164480, 244536320, 244556800, 247260160)
    assert head == 1271398400
    print(f"  Dead FLOPs/earlier row, Llaminar suffix {suffix:,}, with Q/gate/O {basic:,}")
    print(f"  Including TwoTerm adds {with_adds:,}, expanded {expanded:,}, "
          f"all-row LM head adds {head:,}")


def causal():
    title(7, "Final-layer causal non-interference and layer-1 PLE reuse (F6)")
    final_layer()
    final_ledgers()
    ple_dedup()


def audit():
    title(8, "Llaminar b175b9e5 TP1 audited ledgers")
    counts = (1, 2, 4, 8, 10, 12, 16, 17)
    unused = tuple(issued(n, (16,))-n for n in counts)
    assert unused == (15, 14, 12, 8, 6, 4, 0, 15)
    # Phase 4c emits by population bucket, then ascending expert ID. Decode
    # its TM16 descriptors and count unused positions independently per expert.
    pops = counts+(0, 32, 33, 3, 5, 13)
    by_expert = [[] for _ in pops]
    descriptors = []
    for low, high in ((32, 512), (16, 31), (12, 15), (8, 11),
                      (5, 7), (3, 4), (2, 2), (1, 1)):
        for i, n in enumerate(pops):
            if low <= n <= high:
                descriptors.extend(start << 16 | i for start in range(0, n, 16))
    for desc in descriptors:
        by_expert[desc & 65535].extend(range(desc >> 16, (desc >> 16)+16))
    for n, lanes in zip(pops, by_expert):
        assert lanes[:n] == list(range(n)) and len(lanes)-n == (-n) % 16
    assert FF//BLOCK == 20  # TP1 down uses TM16. TM24 requires five K32s.
    print(f"  Phase 4c TM16 counts {counts}, unused {unused}")

    scratch = 2*K*FF*4
    assert (scratch, scratch*512) == (51200, 26214400)
    print(f"  GFX9 fused gate/up dead FP32 scratch {scratch:,} x 512 = {scratch*512:,} B")
    for capacity, live in ((1, 1), (128, 87), (512, 511), (512, 128)):
        padded = 2*capacity*H*TRUNK+2*capacity*H*H
        useful = 2*live*H*(TRUNK+H)
        assert padded-useful == 65536000*(capacity-live)
    print(f"  Padded PLE excess {PLE_OPS:,} x (C-N) FLOPs")
    fp32_bytes, q8_bytes = VOCAB*H*4, VOCAB*(H//BLOCK)*(BLOCK+2)
    over = fp32_bytes-q8_bytes
    assert (fp32_bytes, q8_bytes, over) == (2542796800, 675430400, 1867366400)
    print(f"  LMHeadStage FP32 / Q8_0 {fp32_bytes:,} / {q8_bytes:,} B, "
          f"overcount {over:,} B")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN MoE, SwiGLU and HC verification | synthetic operands | TP1 logical FLOPs and bytes")
    print(f"  H={H}, F={FF}, top {K}/{E}, {L} layers, HC {BR} branches x {H}, "
          f"bottleneck {BOT}, K32")
    critical = silu_bounds()
    packing()
    whole_experts()
    router()
    tiling(critical)
    hyperconnections()
    causal()
    audit()
    print("\nPASS  All eight sections verified.")


if __name__ == "__main__":
    main()
