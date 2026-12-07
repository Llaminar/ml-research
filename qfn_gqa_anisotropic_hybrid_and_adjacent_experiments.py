"""Deterministic CPU verification of QFN Tracks 41, 42 and 43. Python 3.10+.

Track 41 uses a periodic width-256 fixture with a known rank-16 frame. Every
Fenwick interval is built and every prefix is visited. Repeated node contents
share the same geometry calculation. Values have one varying coordinate.
Stationary queries give an independent dense prefix sum for every sibling.
FLOPs charge the full-width algorithms.
Track 42 counts one attention layer at Llaminar b175b9e5. Byte counts describe
explicit reuse schedules. Fractions and scaled integers handle exact checks.
Transcendental kernel experiments use binary64 on bounded fixtures.
"""

import math
import random
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def norm(x):
    return math.sqrt(dot(x, x))


def enclosure_census():
    grid = list(product(range(-2, 3), repeat=2))
    counts = Counter()
    violations = 0
    for a, b in combinations_with_replacement(grid, 2):
        # The four keys are ±a, ±b. Absolute supports need only a and b.
        ball_sq = max(dot(x, x) for x in (a, b))
        widths = [max(abs(a[i]), abs(b[i])) for i in range(2)]
        along = max(abs(3*x + 4*y) for x, y in (a, b))
        across = max(abs(4*x - 3*y) for x, y in (a, b))
        for u in grid:
            if u == (0, 0):
                continue
            x, y = u
            # Both frame coordinates have denominator 5. Compare at scale 25².
            raw = abs(3*x + 4*y)*along + abs(4*x - 3*y)*across
            ball = 625 * dot(u, u) * ball_sq
            box = 25 * (abs(x)*widths[0] + abs(y)*widths[1])
            support = 25 * max(abs(dot(u, a)), abs(dot(u, b)))
            violations += support**2 > min(ball, box**2, raw**2)
            counts[(raw**2 > ball) - (raw**2 < ball)] += 1
    assert (sum(counts.values()), counts[-1], counts[0], counts[1], violations) == (
        7800, 4648, 480, 2672, 0)
    print(f"  {sum(counts.values()):,} enclosures | {counts[-1]:,} tighter | "
          f"{counts[0]} tied | {counts[1]:,} raw-split wider | {violations} violations")


def geometry_witnesses():
    axes = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    u = (1, 1)
    raw = sum(abs(u[i]) * max(abs(x[i]) for x in axes) for i in range(2))
    ball_sq = dot(u, u) * max(dot(x, x) for x in axes)
    assert max(abs(dot(u, x)) for x in axes) == 1
    assert (raw, ball_sq, F(raw**2, ball_sq)) == (2, 2, 2)

    d, k = 256, 16
    u = (F(1, 16),) * d
    key = (F(1, 4),) * k + (0,) * (d-k)
    assert dot(u, u) == dot(key, key) == 1
    assert dot(u[:k], u[:k]) == F(1, 16) and dot(u, key) == F(1, 4)
    # cosh(4r)-1 = 8(cosh(r)-1)(cosh(r)+1)cosh(r)^2. At r=ln(2)
    # the entire ratio is rational. For any r>0 its last two factors exceed 2 and 1.
    c = (F(2) + F(1, 2)) / 2
    gain = ((F(16) + F(1, 16))/2 - 1) / (c - 1)
    assert gain == 8*(c+1)*c*c == F(225, 8) and gain > 16

    for dim in range(1, 9):
        vertices = [tuple(F(sign, 2) if j == i else 0 for j in range(dim))
                    for i in range(dim) for sign in (-1, 1)]
        assert all(max(map(abs, x)) <= 1 for x in vertices)  # Convex primal.
        centers = list(product((-1, 1), repeat=dim))
        corners = [tuple(2*t for t in c) for c in centers]
        assert all(max(dot(c, x) for x in vertices) == 1 for c in corners)
        assert all(max(abs(x-y) for x, y in zip(a, b)) == 4
                   for a, b in combinations(corners, 2))
        # Products of [-2,0] and [0,2] cover the entire polar cube.
        assert all(all(abs(t - s) <= 1 for t, s in zip(c, center))
                   for c, center in zip(corners, centers))
        assert len(set(centers)) == 2**dim

    # Rotate each of k disjoint coordinate pairs by the rational 3-4-5 frame.
    rows = [{2*j: F(3, 5), 2*j+1: F(4, 5)} for j in range(k)]
    energies = []
    for i in range(d):
        residual = {i: 1}
        for row in rows:
            for j, value in row.items():
                residual[j] = residual.get(j, 0) - row.get(i, 0)*value
        energies.append(sum(v*v for v in residual.values()))
    assert sum(energies) == d-k and max(energies) >= F(d-k, d)
    print(f"  separate_maxima_gap | raw 2 / ball √2 = √2. Fourfold radius reduction gives secant gain {gain} > 16.")
    print(f"  Primal/polar unit covers 1 / 2^d (d=1..8). Basis residual energy {sum(energies)} = 256 - 16.")


# Track 41. Each of 16 planes has tangent (3,4)/5 and normal (-4,3)/5.
# The remaining 224 ambient coordinates are zero on every key.
D, K, HEADS = 256, 16, 12
LENGTHS = (256, 1024, 4096, 16384)
TOL = 1e-3


def ambient(parallel, residual):
    return tuple(t for p, r in zip(parallel, residual)
                 for t in ((3*p - 4*r)/5, (4*p + 3*r)/5))


@dataclass(frozen=True)
class Query:
    active: tuple
    parallel: tuple
    length: float
    projected_length: float
    residual_length: float


def queries(isotropic):
    rng = random.Random(4100)
    result = []
    for h in range(HEADS):
        if isotropic:
            # Independent normalized Rademacher coordinates have E[uuᵀ]=I/256.
            u = tuple((2*rng.getrandbits(1)-1)/16 for _ in range(D))
            assert dot(u, u) == 1
            active = u[:2*K]
            p = tuple((3*x + 4*y)/5 for x, y in zip(active[::2], active[1::2]))
            rlen = math.sqrt(1-dot(p, p))
            length = 1
        else:
            p = tuple((1 if (j+h) % 3 else -1)/1024 for j in range(K))
            r = tuple((1 if (j+h) % 5 else -1)/4 for j in range(K))
            active = ambient(p, r)
            length, rlen = norm(active), norm(r)
        result.append(Query(active, p, length, norm(p), rlen))
    return result


@dataclass(frozen=True)
class Geometry:
    center: tuple
    widths: tuple
    radius: float


def geometry(points, counts):
    total = sum(counts)
    center = tuple(sum(c*z for c, z in zip(counts, col))/total for col in zip(*points))
    deviations = [tuple(x-m for x, m in zip(point, center)) for point in points]
    return Geometry(center, tuple(max(map(abs, col)) for col in zip(*deviations)),
                    max(map(norm, deviations)))


@dataclass(frozen=True)
class Node:
    size: int
    ball_ok: bool
    split_ok: bool
    estimates: tuple


def fenwick_nodes(n, isotropic=False, needle=None):
    heads = queries(isotropic)
    points = []
    for i in range(2*K):
        sign = 1 if i % 2 == 0 else -1
        p = tuple(sign * int(j == i//2) for j in range(K))
        r = (0,) * K
        points.append((ambient(p, r), p, r, sign/40))
    if needle is not None:
        # A discarded direction with a large terminal logit for sibling zero.
        r = tuple(math.log(n-1)*(1 if j % 5 else -1)/4 for j in range(K))
        points.append((ambient((0,)*K, r), (0,)*K, r, 1/40))

    def summarize(signature):
        ids, counts = zip(*signature)
        size = sum(counts)
        keys, projected, residual, values = zip(*(points[i] for i in ids))
        full, sketch = geometry(keys, counts), geometry(projected, counts)
        rem = geometry(residual, counts)
        mean = dot(counts, values) / size
        spread = max(abs(v-mean) for v in values)
        ball_ok = split_ok = True
        estimates = []
        for q in heads:
            ball = min(q.length*full.radius, dot(tuple(map(abs, q.active)), full.widths))
            raw = min(q.projected_length*sketch.radius,
                      dot(tuple(map(abs, q.parallel)), sketch.widths)) + q.residual_length*rem.radius
            guarded = min(ball, raw)
            center_logit = dot(q.active, full.center)
            logits = [dot(q.active, key) for key in keys]
            assert all(abs(s-center_logit) <= guarded+1e-13 for s in logits)
            # Local error per unit Jensen mass. S=1/20 globally.
            ball_budget = math.sinh(ball/2)**2 / 20 + spread*math.sinh(ball)
            split_budget = math.sinh(guarded/2)**2 / 20 + spread*math.sinh(guarded)
            ball_ok &= ball_budget <= TOL - 1e-10
            split_ok &= split_budget <= TOL - 1e-10
            midpoint = size*math.exp(center_logit)*(1+math.sinh(guarded/2)**2)
            estimates.append((midpoint, midpoint*mean))
            # Independent dense node sums check the quantities pooled by the gate.
            weights = [c*math.exp(s-center_logit) for c, s in zip(counts, logits)]
            mass = sum(weights)
            assert size-1e-10*size <= mass <= size*(math.cosh(guarded)+1e-10)
            centered_value = dot(weights, tuple(v-mean for v in values))
            assert abs(centered_value) <= size*(spread*math.sinh(guarded)+1e-12)
        return Node(size, ball_ok, split_ok, tuple(estimates))

    dense = []
    for key, _, _, value in points:
        weights = [math.exp(dot(q.active, key)) for q in heads]
        dense.append(tuple((w, w*value) for w in weights))
    ids = [2*K if t == needle else t % (2*K) for t in range(n)]
    nodes = [None]
    cache = {}
    for end in range(1, n+1):
        start = end - (end & -end)
        signature = tuple(sorted(Counter(ids[start:end]).items()))
        if signature not in cache:
            cache[signature] = summarize(signature)
        nodes.append(cache[signature])
    return nodes, [dense[i] for i in ids]


@dataclass
class Prefill:
    memberships: int = 0
    visits: int = 0
    ball_rows: int = 0
    ball_pairs: int = 0
    split_rows: int = 0
    split_pairs: int = 0


def prefill(index):
    """Test the entire initial cover, then replay the whole row if any sibling failed."""
    nodes, tokens = index
    counts = Prefill()
    dense_mass, dense_value = [0.0]*HEADS, [0.0]*HEADS
    for end in range(1, len(nodes)):
        for h, (z, a) in enumerate(tokens[end-1]):
            dense_mass[h] += z
            dense_value[h] += a
        counts.memberships += nodes[end].size
        stop = end
        ball_ok = split_ok = True
        mass, value = [0.0]*HEADS, [0.0]*HEADS
        while stop:
            node = nodes[stop]
            assert node.size == (stop & -stop)
            counts.visits += HEADS
            ball_ok &= node.ball_ok
            split_ok &= node.split_ok
            for h, (z, a) in enumerate(node.estimates):
                mass[h] += z
                value[h] += a
            stop -= node.size
        if not ball_ok:
            counts.ball_rows += 1
            counts.ball_pairs += HEADS*end
        if split_ok:
            for h in range(HEADS):
                assert abs(value[h]/mass[h] - dense_value[h]/dense_mass[h]) <= TOL
        else:
            counts.split_rows += 1
            counts.split_pairs += HEADS*end
        yield end, counts, split_ok


def tree_flops(n, memberships, visits, rank, replay_pairs, replay_rows):
    # Survey's conservative full-probe schedule. rank=0 prices the ambient
    # ball+box path with the same non-sketch charges. Replay is a dense scan.
    build = n*(4*D*rank+D) + memberships*(16*D+8*rank+32)
    prep = HEADS*n*(4*D*rank+6*D+3*rank+10)
    probe = visits*(8*D+6*rank+256)
    replay = replay_pairs*(4*D+35) + HEADS*replay_rows*(2*D+3)
    return build + prep + probe + replay


def prefill_checks():
    expected = {256: F(1092772, 245979), 1024: F(52152240, 3215521),
                4096: F(833232576, 13919201), 16384: F(4442302720, 19969099)}
    print("  Fenwick prefill, width 256, rank 16, 12 siblings (FLOP model)")
    print("      N     dense head pairs   head visits  replay ball/split       dense FLOPs          ball+box          guarded")
    ratios = []
    for n, c, _ in prefill(fenwick_nodes(max(LENGTHS))):
        if n not in expected:
            continue
        levels = n.bit_length()-1
        pairs = HEADS*n*(n+1)//2
        assert c.memberships == n + n*levels//2 and c.visits == HEADS*(1+n*levels//2)
        assert (c.ball_rows, c.ball_pairs) == (n-1, pairs-HEADS)
        assert c.split_rows == c.split_pairs == 0
        dense = HEADS*n*(2*D+3) + pairs*(4*D+35)
        ball = tree_flops(n, c.memberships, c.visits, 0, c.ball_pairs, c.ball_rows)
        split = tree_flops(n, c.memberships, c.visits, K, c.split_pairs, c.split_rows)
        ratio = F(dense, split)
        assert ratio == expected[n] and split < dense < ball
        ratios.append((n, F(dense, ball), ratio))
        print(f"  {n:5}  {pairs:19,}  {c.visits:12,}  {c.ball_rows:9,}/{c.split_rows:<5}  "
              f"{dense:16,}  {ball:16,}  {split:15,}")
    print("      N      dense/ball+box           dense/guarded")
    for n, ball, split in ratios:
        print(f"  {n:5}  {str(ball):>22}  {str(split):>22}  ({float(split):.2f}x)")
    for label, isotropic, needle, first in (("isotropic queries", True, None, 2),
                                            ("residual needle at token 513", False, 513, 514)):
        replays = [end for end, _, passed in prefill(fenwick_nodes(1024, isotropic, needle))
                   if not passed]
        assert replays == list(range(first, 1025))
        print(f"  {label} | {len(replays):,}/1,024 rows replayed (first visible length {first}).")


# Track 42. Exact rounding from rationals avoids an intermediate FP32 rounding.
def bf16_word(x):
    sign = 0x8000 if x < 0 else 0
    x = abs(F(x))
    if not x:
        return 0
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if x < F(2)**exponent:
        exponent -= 1
    exponent = max(-126, exponent)
    significand = round(x / F(2)**(exponent-7))  # Exact nearest integer, ties to even.
    magnitude = min(0x7f80, ((exponent+126) << 7) + significand)
    return sign | magnitude


def bf16_level(magnitude):
    # Extend the finite centers by 2^128 to obtain the overflow midpoint.
    exponent, mantissa = divmod(magnitude, 128)
    if not exponent:
        return mantissa * F(2)**-133
    return (128+mantissa) * F(2)**(exponent-134)


def inside_bf16_cell(y, error):
    assert error >= 0
    magnitude = bf16_word(y) & 0x7fff
    if magnitude == 0x7f80:
        return False
    center = bf16_level(magnitude)
    lo = (center + bf16_level(magnitude-1))/2 if magnitude else F(0)
    hi = (center + bf16_level(magnitude+1))/2
    # Reflection handles negative words. Requiring strict sign for zero
    # prevents a certificate from crossing the +0/-0 word boundary.
    return lo < abs(y)-error and abs(y)+error < hi


def rounding_checks():
    for word in (0, 1, 2, 0x7e, 0x7f, 0x80, 0x3eff, 0x3f7f, 0x3f80, 0x3f81, 0x7f7f):
        a, b = bf16_level(word), bf16_level(word+1)
        mid, quarter = (a+b)/2, (b-a)/4
        for sign in (-1, 1):
            sign_bit = 0x8000 if sign == -1 else 0
            assert bf16_word(sign*(mid-quarter)) == sign_bit | word
            assert bf16_word(sign*(mid+quarter)) == sign_bit | (word+1)
            assert bf16_word(sign*mid) == sign_bit | (word + word % 2)
            assert inside_bf16_cell(sign*(mid-quarter), quarter/2)
            assert not inside_bf16_cell(sign*(mid-quarter), quarter)
            assert not inside_bf16_cell(sign*mid, 0)
    assert not inside_bf16_cell(0, 0)
    assert bf16_word(F(-1, 2**136)) == 0x8000


def hybrid_checks():
    rng = random.Random(42042)
    cases = within_tol = certified_words = empty = 0
    nonexact_word_accepts = boundary_crossings = 0
    for n in (2, 3, 8, 31):
        for trial in range(100):
            # Twelve sibling nominations can overlap one another, the sink,
            # and the visible local window. Each correction is applied once.
            tier0 = {0, *range(max(0, n-trial % 4), n)}
            distinct = (0, 1, 4, 12, 2)[trial % 5]
            nominees = [{(h % distinct + trial) % n} if distinct else set() for h in range(12)]
            tier1 = set.union(*nominees) - tier0
            exact = tier0 | tier1
            tail = sorted(set(range(n)) - exact)
            assert all(group <= exact for group in nominees)
            assert not tier0 & tier1 and len(tier0)+len(tier1)+len(tail) == n
            empty += not tail
            w = [F(rng.randint(1, 48), rng.randint(1, 8)) for _ in range(n)]
            w[0] *= 1 + trial % 11
            v = [F(rng.randint(-32, 32), 32) for _ in range(n)]
            precision = 64*512 if trial % 4 == 0 else 64
            delta = F(6, precision)
            p = [x*(1 + F(rng.randint(-6, 6), precision)) for x in w]
            assert all(abs(x-t) <= delta*x for x, t in zip(w, p))
            z, a = sum(w), dot(w, v)
            z0, z1 = sum(w[j] for j in tier0), sum(w[j] for j in tier1)
            zt, pt = sum((w[j] for j in tail), F(0)), sum((p[j] for j in tail), F(0))
            zh = sum(p) + sum(w[j]-p[j] for j in exact)
            ah = dot(p, v) + sum((w[j]-p[j])*v[j] for j in exact)
            assert zh == z0+z1+pt and z == z0+z1+zt
            at = sum(w[j]*v[j] for j in tail)
            ah_tail = sum(p[j]*v[j] for j in tail)
            assert a-ah == at-ah_tail
            y, yh = a/z, ah/zh
            residual = sum((w[j]-p[j])*(v[j]-yh) for j in tail)
            assert y-yh == (at-ah_tail-yh*(zt-pt))/z == residual/z

            width = max((abs(v[j]-yh) for j in tail), default=0)
            lo, hi = pt/(1+delta), pt/(1-delta)
            assert 0 <= lo <= zt <= hi and z0+z1+lo > 0
            budget = delta*width
            eta = budget*hi/(z0+z1+lo)
            assert abs(residual) <= budget*zt
            assert abs(y-yh) <= budget*zt/z <= budget*(1-z0/z)
            assert z0/(z0+z1+hi) <= z0/z and abs(y-yh) <= eta
            tol = F(1, 64)
            accept, word_ok = eta <= tol, inside_bf16_cell(yh, eta)
            out = yh if accept else y
            out_word = bf16_word(yh) if word_ok else bf16_word(y)
            assert abs(y-out) <= tol and out_word == bf16_word(y)
            nonexact_word_accepts += word_ok and y != yh
            boundary_crossings += bf16_word(yh) != bf16_word(y)
            within_tol += accept
            certified_words += word_ok
            cases += 1
    assert cases == 400 and 0 < empty < cases
    assert 0 < within_tol < cases and 0 < certified_words < cases
    assert nonexact_word_accepts > 0 and boundary_crossings > 0

    # Symmetric ±1 tail and a zero-valued exact sink attain beta*delta.
    delta = F(6, 64)
    for beta in (F(0), F(1, 16), F(1, 2), F(1)):
        truth = (1-beta, beta/2, beta/2)
        estimate = (1-beta, beta*(1+delta)/2, beta*(1-delta)/2)
        values = (0, 1, -1)
        assert sum(truth) == sum(estimate) == 1
        assert abs(dot(truth, values)-dot(estimate, values)) == beta*delta
    assert F(1, 1+1)-F(1, 1+3) == F(1, 4)  # Same tail mean, different mass.
    rounding_checks()
    print(f"  {cases}/{cases} rational four-tier H-GQA identities and certificates. "
          f"Sink damping reaches βδ (δ={delta}).")
    print("  Gate                 accepted  dense fallback    silent failures")
    print(f"  Absolute 1/64        {within_tol:8}  {cases-within_tol:14}    0")
    print(f"  Strict BF16 cell     {certified_words:8}  {cases-certified_words:14}    0")


def selected(v):
    pools, partial = divmod(v, 4)
    return 4*min(pools, 512) + partial


def features(rank, degree):
    return math.comb(rank+degree, degree)


def hardware_checks():
    assert all(selected(v) == v for v in range(2052))
    cliff = tuple(selected(v) for v in (2051, 2052, 262144))
    assert cliff == (2051, 2048, 2048)
    state_bytes = 4*(256+1)
    caps = tuple(cap//state_bytes for cap in (65536, 49152))
    assert state_bytes == 1028 and caps == (63, 47)
    print("  b175b9e5 QSA | 2051 → 2051 | 2052 → 2048 | 262144 → 2048")
    print("  FP32 owner state | MI50/XTX LDS 65536 // 1028 = 63 | RTX 3090 SMEM 49152 // 1028 = 47")
    print("  Rank  degree  features    bytes    MI50/XTX    RTX 3090")
    for r, p, expected in ((8, 2, 45), (5, 3, 56), (9, 2, 55)):
        size = features(r, p)
        fits = tuple(size <= c for c in caps)
        assert size == expected and fits == (True, r == 8)
        print(f"  {r:4}  {p:6}  {size:8}  {state_bytes*size:7,}    "
              f"{'fits' if fits[0] else 'over':>8}    {'fits' if fits[1] else 'over':>8}")


def ledger_checks():
    # One layer, two KV owners, 12 sibling readouts each, two FLOPs/FMA.
    # Anchors are the audited row sums and hybrid schedules in the Track 42 tables.
    anchors = {
        4096: (6295552, 1570816, 24279, 3453062144, 4412885712),
        16384: (31479808, 33025024, 114329, 13849103360, 18541601328),
        65536: (132216832, 536329216, 523867, 55433268224, 77502839184),
        262144: (535164928, 8589343744, 2358813, 221769927680, 323105624304),
    }
    heads, owners, d, dv = 24, 2, 256, 256
    pair_flops = heads*2*(d+dv)
    token_bytes = owners*2*(d+dv)  # FP16 K+V, one fetch per owner per row.
    index_flops, panel_bytes = 2*4*128, 4*128
    assert (heads//owners, pair_flops, token_bytes) == (12, 24576, 2048)
    rows = []
    pairs = sparse = pools = exact = blocks = 0
    for v in range(1, max(anchors)+1):
        pairs += v
        sparse += selected(v)
        if v >= 2052:
            pools += v//4
        exact += min(32, v)
        blocks += max(0, v-32).bit_count()
        if v in anchors:
            poly = 2*(owners+heads)*(dv+1)*features(1, 3)*v + heads*(1024+2*(1+3))*exact
            tree = pair_flops*exact + heads*2*(d+8+1+3*dv)*blocks
            assert (sparse, pools, blocks, poly, tree) == anchors[v]
            assert pairs == v*(v+1)//2 and exact == 32*v-496
            rows.append((v, pairs, sparse, pools, exact, blocks, poly, tree))

    print("  Prefill contraction FLOPs (index dots per replica, exact-32 hybrid schedule)")
    print("       N             dense               QSA         QSA index       polynomial             tree")
    for n, full, sparse, pools, exact, blocks, poly, tree in rows:
        print(f"  {n:6}  {pair_flops*full:16,}  {pair_flops*sparse:16,}  {index_flops*pools:16,}"
              f"  {poly:15,}  {tree:15,}")
    print("  Prefill payload bytes (sibling reuse, one index replica, two owners)")
    print("       N           dense KV        16-row tile             QSA KV        pool panels       exact-32 KV")
    for n, full, sparse, pools, exact, blocks, poly, tree in rows:
        tiles = n//16
        tiled = token_bytes*16*tiles*(tiles+1)//2
        assert tiled == token_bytes*sum(range(16, n+1, 16))
        assert token_bytes*exact == 2048*(32*n-496)
        print(f"  {n:6}  {token_bytes*full:17,}  {tiled:17,}  {token_bytes*sparse:17,}"
              f"  {panel_bytes*pools:17,}  {token_bytes*exact:16,}")
    print("  Terminal decode FLOPs and payload bytes")
    print("       N      dense FLOPs      QSA FLOPs    index FLOPs      dense KV       QSA KV   pool panels")
    for n in anchors:
        kept, ranked = selected(n), n//4
        assert kept == 2048 and token_bytes*kept == 4*2**20
        print(f"  {n:6}  {n*pair_flops:15,}  {kept*pair_flops:13,}  {ranked*index_flops:13,}"
              f"  {n*token_bytes:12,}  {kept*token_bytes:11,}  {ranked*panel_bytes:12,}")

    # Weights (2,1,2) correspond to logits (ln 2,0,ln 2).
    weights = (2, 1, 2)
    assert weights[1]**2 < weights[0]*weights[2]
    print("  OpenAI Result 139 | logits (ln 2, 0, ln 2) violate midpoint log-concavity (1 < 4).")


# Track 43. A row's covered suffix grows leftward as the sibling size doubles.
def whitney_checks():
    print("  Whitney partition of the strict causal triangle")
    print("   L      N    rectangles   strict pairs    rank-8 work    geometric work")
    for levels in (4, 6, 8, 10, 12):
        n = 2**levels
        frontier = list(range(n))
        blocks = pairs = constant = integer_decay = 0
        decaying = F(0)
        for s in range(levels):
            side = 1 << s
            scale_count = 0
            for left in range(0, n, 2*side):
                mid, right = left+side, left+2*side
                for query in range(mid, right):
                    # [left,mid) ends precisely where this row's prior cover starts.
                    assert mid <= query and frontier[query] == mid
                    frontier[query] = left
                scale_count += 1
                pairs += (right-mid)*(mid-left)
            assert scale_count == 2**(levels-1-s)
            blocks += scale_count
            sides = scale_count*2*side
            constant += sides*8
            decaying += sides*F(8, 2**s)  # Lean work uses real-valued rank budgets.
            integer_decay += sides*(8 >> s)
        assert not any(frontier)
        assert blocks == n-1 and pairs == n*(n-1)//2
        assert constant == 8*n*levels and decaying == 16*(n-1) < 16*n
        assert integer_decay == 15*n  # Actual integer ranks 8,4,2,1,0,...
        print(f"  {levels:2}  {n:5,}  {blocks:12,}  {pairs:13,}  {constant:13,}  {int(decaying):16,}")
    print("  Constant rank costs 8 N log2(N). Geometric budgets cost 16(N-1), or 15N for integer ranks.")


def spherical_rules(d):
    axes = [(1/(2*d), tuple(sign*math.sqrt(d) if j == i else 0 for j in range(d)))
            for i in range(d) for sign in (-1, 1)]
    shift = math.sqrt(2/(d+2))
    orbit = []
    for i in range(d):
        radii = [math.sqrt(1+((d-1) if j == i else -1)*shift) for j in range(d)]
        for signs in product((-1, 1), repeat=d):
            orbit.append((1/(d*2**d), tuple(s*r for s, r in zip(signs, radii))))
    return axes, orbit


def signed_pairs():
    # The 24 signed pair directions in d=4 form another spherical 5-design.
    rule = []
    for i, j in combinations(range(4), 2):
        for a, b in product((-1, 1), repeat=2):
            point = [0]*4
            point[i], point[j] = a*math.sqrt(2), b*math.sqrt(2)
            rule.append((1/24, tuple(point)))
    return rule


def radial_lift(rule, d):
    scale = math.sqrt((d+2)/d)
    return [(2/(d+2), (0,)*d)] + [
        (w*d/(d+2), tuple(scale*x for x in point)) for w, point in rule]


def moment_checks(rule, d, degree, lifted=False):
    # Check a full monomial basis. On one sphere E[x_i^4]=3a,
    # E[x_i² x_j²]=a. The central atom and larger shell restore a=1.
    a = 1 if lifted else d/(d+2)
    for w, point in rule:
        assert w > 0
        radius_sq = d+2 if lifted and any(point) else (0 if lifted else d)
        assert math.isclose(dot(point, point), radius_sq, abs_tol=1e-13)
    for p in range(degree+1):
        for indices in combinations_with_replacement(range(d), p):
            powers = Counter(indices)
            target = 0
            if all(m % 2 == 0 for m in powers.values()):
                target = a*(3 if len(powers) == 1 else 1) if p == 4 else 1
            measured = math.fsum(w*math.prod(point[j] for j in indices) for w, point in rule)
            assert math.isclose(measured, target, rel_tol=0, abs_tol=2e-13)


def feature(point, x):
    return math.exp(dot(point, x) - dot(x, x)/2)


def quadrature_attention(rule, q, keys, values):
    mass, numerator = [], []
    for w, direction in rule:
        readout = w*feature(direction, q)
        column = [feature(direction, key) for key in keys]
        mass.append(readout*sum(column))
        numerator.append(readout*dot(column, values))
    z = math.fsum(mass)
    assert z > 0
    return z, math.fsum(numerator)/z


def kernel_certificate(rule, p, q, k):
    x = tuple(a+b for a, b in zip(q, k))
    h = dot(x, x)/2
    front = math.exp(-(dot(q, q)+dot(k, k))/2)
    scores = [(w, dot(v, x)) for w, v in rule]
    bound = max(abs(s) for _, s in scores)
    cosh_poly = sum(bound**(2*j)/math.factorial(2*j) for j in range(p+1))
    exp_poly = sum(h**j/math.factorial(j) for j in range(p+1))
    error = front*max(math.cosh(bound)-cosh_poly, math.exp(h)-exp_poly)
    approx = front*math.fsum(w*math.exp(s) for w, s in scores)
    assert abs(approx-math.exp(dot(q, k))) <= error+1e-13
    return approx


def random_maclaurin_mass(rng, q, keys, count):
    # P(degree=m)=2^(-m-1). Independent Rademacher dots estimate (q·k)^m.
    # Importance weighting by 1/(P(m)m!) targets exp(q·k).
    total = 0
    for _ in range(count):
        degree = 0
        while rng.getrandbits(1):
            degree += 1
        signs = [tuple(2*rng.getrandbits(1)-1 for _ in q) for _ in range(degree)]
        query_product = math.prod(dot(s, q) for s in signs)
        key_sum = sum(math.prod(dot(s, k) for s in signs) for k in keys)
        total += 2**(degree+1)/math.factorial(degree)*query_product*key_sum
    return total/count


def positive_attention_checks():
    d = 4
    axes, orbit = spherical_rules(d)
    pairs = signed_pairs()
    rules = (axes, radial_lift(pairs, d), radial_lift(orbit, d))
    moment_checks(axes, d, 3)
    for shell, lifted in zip((pairs, orbit), rules[1:]):
        moment_checks(shell, d, 5)
        moment_checks(lifted, d, 5, lifted=True)
    rng = random.Random(4305)
    negatives = [0]*4
    for row in range(100):
        q = tuple(rng.choice((-1, 1))*rng.uniform(0.5, 1.0) for _ in range(d))
        keys = [tuple(-v + rng.uniform(-0.5, 0.5) for v in q) for _ in range(9)]
        values = [rng.uniform(-1, 1) for _ in keys]
        for i, rule in enumerate(rules):
            weights = [kernel_certificate(rule, 1 if i == 0 else 2, q, k) for k in keys]
            assert min(weights) > 0
            z, y = quadrature_attention(rule, q, keys, values)
            assert math.isclose(z, sum(weights), rel_tol=1e-13)
            assert math.isclose(y, dot(weights, values)/sum(weights), abs_tol=1e-13)
            assert min(values) <= y <= max(values)
            # Re-evaluate the same quadrature in a different order.
            pivot = 1 + row % (len(rule)-1)
            assert (z, y) == quadrature_attention(rule[pivot:]+rule[:pivot], q, keys, values)
            negatives[i] += z < 0
        rm = random_maclaurin_mass(random.Random(43000+row), q, keys, 8)
        negatives[3] += rm < 0
    assert negatives[:3] == [0, 0, 0] and 0 < negatives[3] < 100
    print("  Kernel attention (100 distinct rows)         negative denominators")
    for name, count in zip(("Signed axes (3-design)", "Signed pairs + radial shell (5-design)",
                            "Signed orbit + radial shell (5-design)", "Random Maclaurin (8 features)"), negatives):
        print(f"  {name:43}  {count:3}/100")
    print("  All three quadratures have zero trial variance in mass and normalized output.")


def transport_checks():
    ratios, secant_gains = [], []
    for gap in (2, 3, 4):
        modes = [-gap, gap]
        offsets = (F(-1, 128), F(1, 128), F(-1, 256), F(1, 256))
        keys = [modes[j//2]+dx for j, dx in enumerate(offsets)]
        centers = [F(-1, 2), F(3, 4)]
        values = [centers[j//2]+dx/8 for j, dx in enumerate(offsets)]
        # The coupling assigns 1/4 to each point's nearest atom and fills
        # both required 1/2 marginals. It attains the pointwise cost lower bound.
        coupling = [[F(int(i//2 == j), 4) for j in range(2)] for i in range(4)]
        assert all(sum(row) == F(1, 4) for row in coupling)
        assert all(sum(col) == F(1, 2) for col in zip(*coupling))
        w1 = sum(coupling[i][j]*abs(x-c) for i, x in enumerate(keys) for j, c in enumerate(modes))
        assert w1 == sum(min(abs(x-c) for c in modes) for x in keys)/4 == F(3, 512)
        mean = sum(keys)/4
        diameter = 2*max(abs(x-mean) for x in keys)
        assert diameter/w1 > 20
        ratios.append(diameter/w1)
        value_cost = sum(coupling[i][j]*abs(values[i]-centers[j])
                         for i in range(4) for j in range(2))
        for q in (-1, 1):
            weights = [math.exp(q*x)/4 for x in keys]
            atoms = [math.exp(q*c)/2 for c in modes]
            z, zh = sum(weights), sum(atoms)
            a, ah = dot(weights, values), dot(atoms, centers)
            ceiling = math.exp(max(q*x for x in keys+modes))
            e_mass = ceiling*abs(q)*float(w1)
            e_value = ceiling*value_cost + max(map(abs, centers))*e_mass
            assert abs(z-zh) <= e_mass < zh and abs(a-ah) <= e_value
            assert abs(a/z-ah/zh) <= (e_value+abs(ah/zh)*e_mass)/(zh-e_mass)
            # Compare mass half-widths in the same units as the transport bound.
            rho = float(abs(q)*diameter/2)
            secant_width = math.exp(q*mean)*(math.cosh(rho)-1)/2
            assert secant_width/e_mass > 20
            secant_gains.append(secant_width/e_mass)
    print(f"  Bimodal 2-atom W1 = 3/512 | minimum ball diameter/W1 = {min(ratios)}x")
    print(f"  Minimum centroid secant / transport mass half-width ratio ≈ {min(secant_gains):.2f}x.")


def coset_distance(x, shift):
    """Squared distance to D8 + shift, in units of 1/64 (input units 1/8)."""
    z = [(t-shift+4)//8 for t in x]
    diffs = [t-shift-8*i for t, i in zip(x, z)]
    if sum(z) % 2:
        j = max(range(8), key=lambda i: abs(diffs[i]))
        z[j] += 1 if diffs[j] >= 0 else -1
    assert sum(z) % 2 == 0
    distance = sum((t-shift-8*i)**2 for t, i in zip(x, z))

    # Independently minimize over even/odd partial sums. For each coordinate
    # floor and floor+1 include a nearest representative of either parity.
    even, odd = 0, math.inf
    for t in x:
        floor = (t-shift)//8
        a, b = ((t-shift-8*i)**2 for i in (floor, floor+1))
        if floor % 2:
            a, b = b, a
        even, odd = min(even+a, odd+b), min(even+b, odd+a)
    assert distance == even
    return distance


def lattice_checks():
    # For any real point let t_i be the absolute nearest-integer errors.
    # The half-integer errors are 1/2-t_i. One of these families has sum ≤ 2.
    # In that coset sum(t_i²) ≤ 2 max(t_i), and the largest-coordinate
    # parity repair adds at most 1-2 max(t_i). Hence its squared radius is ≤ 1.
    for chamber in combinations_with_replacement(range(5), 8):
        for shift in (0, 8):
            x = [(-1)**i*t for i, t in enumerate(chamber)]
            x[0] += shift
            costs = [coset_distance(x, offset) for offset in (0, 4)]
            families = (chamber, tuple(4-t for t in chamber))
            for cost, errors in zip(costs, families):
                squared = dot(errors, errors)
                assert cost <= squared + 64 - 16*max(errors)
                if sum(errors) <= 16:
                    assert squared <= 16*max(errors) and cost <= 64
            assert min(costs) <= 64
            assert dot(chamber, chamber) <= 8*4**2  # Coordinate rounding for Z^8.
    e8_hole, cubic_hole = (8,)+(0,)*7, (4,)*8
    e8_sq = F(min(coset_distance(e8_hole, shift) for shift in (0, 4)), 64)
    cubic_sq = F(sum(min(t % 8, 8-t % 8)**2 for t in cubic_hole), 64)
    assert (e8_sq, cubic_sq) == (1, 2)
    # In the positive series for cosh(rho)-1, term j scales by 2^j,
    # giving equality at j=1 and strict gain from j=2 onward for every rho>0.
    assert (cubic_sq/e8_sq, (cubic_sq/e8_sq)**2) == (2, 4)
    ratio = (math.cosh(math.sqrt(cubic_sq))-1)/(math.cosh(math.sqrt(e8_sq))-1)
    assert ratio > 2
    print(f"  Voronoi radii E8 = 1, Z^8 = √2 | cubic/E8 secant excess {ratio:.4f}x at unit scale (>2x).")


def tensor_checks():
    # A 3×3×3 tensor with one nonzero k=(i+j) mod 3 per fiber.
    # Its unfolding Gram matrices are diagonal in these coordinates, so
    # sorting their diagonals gives exact singular spaces without an eigensolver.
    amplitudes = ((9, 6, 4), (7, 5, 2), (4, 3, 1))
    indices = tuple(product(range(3), repeat=3))
    source = tuple(amplitudes[i][j] if k == (i+j) % 3 else 0 for i, j, k in indices)

    def top_two(tensor, mode):
        slices = [[x for ijk, x in zip(indices, tensor) if ijk[mode] == i] for i in range(3)]
        assert all(dot(a, b) == 0 for a, b in combinations(slices, 2))
        energies = [dot(a, a) for a in slices]
        order = sorted(range(3), key=energies.__getitem__, reverse=True)
        assert energies[order[1]] > energies[order[2]]
        return order[:2], energies[order[2]]

    def rotate_last(tensor):
        # Return to ambient coordinates with a nontrivial orthogonal factor.
        out = []
        for start in range(0, len(tensor), 3):
            a, b, c = tensor[start:start+3]
            out.extend((F(3*a-4*b, 5), F(4*a+3*b, 5), c))
        return tuple(out)

    losses = []
    for tt in (True, False):
        current = source
        residuals, discarded = [], []
        # TT-SVD takes the leading left subspace of the first unfolding,
        # then the leading right subspace of the remaining (r1*d2)-by-d3 core.
        # HOSVD chooses each mode's subspace from the original unfolding.
        for mode in ((0, 2) if tt else (0, 1, 2)):
            keep, tail_energy = top_two(current if tt else source, mode)
            reduced = tuple(v if ijk[mode] in keep else 0 for ijk, v in zip(indices, current))
            residuals.append(rotate_last(tuple(a-b for a, b in zip(current, reduced))))
            discarded.append(tail_energy)
            current = reduced
        delta = tuple(a-b for a, b in zip(rotate_last(source), rotate_last(current)))
        stage_energy = [dot(r, r) for r in residuals]
        assert tuple(map(sum, zip(*residuals))) == delta
        assert all(dot(a, b) == 0 for a, b in combinations(residuals, 2))
        assert all(0 < e <= budget for e, budget in zip(stage_energy, discarded))
        assert dot(delta, delta) == sum(stage_energy) <= sum(discarded)
        if tt:
            assert stage_energy == discarded
        losses.append(tuple(stage_energy))
    assert losses == [(26, 41), (26, 20, 25)]
    print("  Orthogonal RSS | TT-SVD error² = 26+41 = 67 | HOSVD error² = 26+20+25 = 71")


def rudin_shapiro_checks():
    p, q = [1], [1]
    for k in range(9):
        n = 2**k
        assert len(p) == len(q) == n and all(abs(x) == 1 for x in p+q)
        # These integer autocorrelations are ALL Laurent coefficients of
        # |P(z)|²+|Q(z)|² on |z|=1 (negative lags mirror the positive ones).
        for lag in range(n):
            coefficient = sum(p[i]*p[i+lag]+q[i]*q[i+lag] for i in range(n-lag))
            assert coefficient == (2*n if lag == 0 else 0)
        assert dot(p, p) == n  # Mean-square normalization of P.
        if k % 2:
            assert sum(p)**2 == 2*n  # Sharp at z=1 for odd k.
        p, q = p+q, p+[-x for x in q]
    print("  Rudin–Shapiro k=0..8 | ±1 coefficients | all unit-circle crest factors ≤ √2")


def rational_rank(matrix):
    rows = [list(map(F, row)) for row in matrix]
    rank = 0
    for j in range(len(rows[0])):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][j]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for i in range(rank+1, len(rows)):
            factor = rows[i][j]/rows[rank][j]
            rows[i] = [a-factor*b for a, b in zip(rows[i], rows[rank])]
        rank += 1
    return rank


def channel_checks():
    for n in (2, 3, 4, 8, 16):
        channel = [tuple(int(i == j) for j in range(n)) for i in range(n)]
        assert all(sum(row) == max(row) == 1 for row in channel)  # H(Y|X)=0.
        assert all(sum(abs(x-y) for x, y in zip(a, b)) == 2 for a, b in combinations(channel, 2))
        # I(X;Y)=H(X). Gibbs' inequality gives H(X) ≤ ln N. For p_i=c_i/T,
        # exponentiating T*H gives T^T / product(c_i^c_i), an exact rational.
        output = [sum(column)*F(1, n) for column in zip(*channel)]
        assert output == [F(1, n)]*n
        # For every input law p, I ≤ sum_i p_i KL(row_i || uniform).
        # Every occupied cell has likelihood ratio N, so the upper bound is
        # ln N. The uniform input attains it because its output is uniform.
        for row in channel:
            assert {mass/q for mass, q in zip(row, output) if mass} == {n}
        for counts in ([1]*n, [2]*n, [n]+[0]*(n-1), list(range(n)), [2+j%3 for j in range(n)]):
            total = sum(counts)
            exp_entropy = F(total**total, math.prod(c**c for c in counts if c))
            assert exp_entropy <= n**total
            assert (exp_entropy == n**total) == (len(set(counts)) == 1)
        # A full-rank near-needle, and a singular simplex Gram attaining the
        # perturbed-identity bound n / (1+(n-1)epsilon²) exactly.
        for simplex in (False, True):
            epsilon = F(1, n-1 if simplex else n+1)
            if simplex:
                matrix = [[1 if i == j else -epsilon for j in range(n)] for i in range(n)]
            else:
                matrix = [[channel[i][j] + epsilon*int(j == (i+1) % n)
                           for j in range(n)] for i in range(n)]
            assert all(matrix[i][i] == 1 for i in range(n))
            assert max(abs(matrix[i][j]) for i in range(n) for j in range(n) if i != j) == epsilon
            rank = rational_rank(matrix)
            lower = n/(1+(n-1)*epsilon**2)
            assert rank >= lower
            if simplex:
                assert rank == lower == n-1
            else:
                assert all(sum(abs(x-y) for x, y in zip(a, b)) < 1 for a, b in zip(matrix, channel))
                assert rank == n
    print("  Needle capacity = ln N (uniform input), distinct-row TV = 1.")
    print("  Perturbed identity | rank ≥ N/(1+(N-1)ε²), attained at N-1 for the simplex Gram.")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN verification | deterministic causal GQA")
    print("\nTrack 41. Anisotropic covering and sketch")
    enclosure_census()
    geometry_witnesses()
    prefill_checks()
    print("PASS  Track 41")
    print("\nTrack 42. Hybrid near-linear GQA and Llaminar")
    hybrid_checks()
    hardware_checks()
    ledger_checks()
    print("PASS  Track 42")
    print("\nTrack 43. Adjacent field transfers")
    whitney_checks()
    positive_attention_checks()
    transport_checks()
    lattice_checks()
    tensor_checks()
    rudin_shapiro_checks()
    channel_checks()
    print("PASS  Track 43")


if __name__ == "__main__":
    main()
