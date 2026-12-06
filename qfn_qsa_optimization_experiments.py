#!/usr/bin/env python3
"""Deterministic QFN sparse-index experiments. Run with Python 3.10+.

The two QSA audits and the October learned-pruning study supply the published
constants. Geometry, scores and selection masks below are generated locally.
The HBM model prices fused selection on prepared operands in a mature history.
All score comparisons and interval decisions use dyadic or integer arithmetic.
"""

from array import array
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import permutations, product
from math import cos, exp, isfinite, isqrt, sin, sqrt
from random import Random
from statistics import median
from struct import Struct
from sys import byteorder


D, H, K = 128, 4, 512
GRID = 2048
LENGTHS = (32768, 65536, 131072, 262144)
FLOAT, UINT = Struct('<f'), Struct('<I')


def f32(x):
    return FLOAT.unpack(FLOAT.pack(x))[0]


def bits(x):
    return UINT.unpack(FLOAT.pack(x))[0]


SCALE = f32(0.08838834764831844055)
C, C_DEN = SCALE.as_integer_ratio()


def ceil_div(a, b):
    return -(-a // b)


def ceil_root(n):
    r = isqrt(n)
    return r + (r*r != n)


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def norm2(x):
    return dot(x, x)


def dist2(x, y):
    return sum((a-b)**2 for a, b in zip(x, y))


def cold(n):
    def floors(v):
        q, r = divmod(v, 4)
        return q*(2*q-1+r)
    p = floors(n) - floors(min(n, 2051))
    return p, n*(n+1)//2 - 4*(p - K*max(0, n-2051))


def verify_scaling():
    published = ((133684224, 65058816), (536329216, 132216832),
                 (2146925568, 266532864), (8589343744, 535164928))
    # Independent running sums. Include all four possible chunk origins on
    # both sides of the identity/ranking boundary, including empty chunks.
    for origin in (*range(4), *range(2048, 2052)):
        p0, a0 = cold(origin)
        p = a = 0
        for length in range(2061):
            v = origin + length
            if length:
                p += v//4 if v//4 > K else 0
                a += min(v//4, K)*4 + v%4
            assert cold(v) == (p0+p, a0+a)

    marginal, cumulative = {}, {}
    p = a = 0
    for v in range(1, LENGTHS[-1]+1):
        pools = v//4 if v//4 > K else 0
        tokens = min(v//4, K)*4 + v%4
        p += pools
        a += tokens
        for h in (6, 12, 24):
            if h not in marginal and pools > h*tokens:
                marginal[h] = v
            if h not in cumulative and p > h*a:
                cumulative[h] = v
        if v in LENGTHS:
            assert (p, a) == cold(v) == published[LENGTHS.index(v)]
    assert marginal == {6: 49156, 12: 98308, 24: 196612}
    assert cumulative == {6: 97387, 12: 195746}
    print("Cold prefill per sparse layer and indexer replica")
    print("  tokens          ranked pairs      selected pairs")
    for n, (p, a) in zip(LENGTHS, published):
        print(f"{n:8,d}  {p:20,d}  {a:18,d}")
    print("[OK] First strict marginal Q6/Q12/Q24 = 49,156 / 98,308 / 196,612")
    print("[OK] First strict cumulative Q6/Q12 = 97,387 / 195,746")


def verify_barriers():
    rng = Random(310)
    def ov(a, b):
        q = (1, *(-x for x in a))
        k = (1, *b)
        assert max(0, dot(q, k)) == int(dot(a, b) == 0)
    for d in range(7):
        words = list(product((0, 1), repeat=d))
        for a, b in product(words, repeat=2):
            ov(a, b)
    for _ in range(1600):
        d = rng.randrange(1, D)
        a = tuple(rng.getrandbits(1) for _ in range(d))
        b = tuple(rng.getrandbits(1) for _ in range(d))
        ov(a, b)
        ov(a, tuple(y*(1-x) for x, y in zip(a, b)))

    # exp(i*j/n**2) uses integer row index i. exp is strictly increasing,
    # so every factor exp(j/n**2)-exp(i/n**2) for j>i is positive.
    # Also compute the determinant independently by pivoted elimination.
    with localcontext() as ctx:
        ctx.prec = 110
        for n in range(1, 13):
            m = [[(Decimal(i*j)/(n*n)).exp() for j in range(n)] for i in range(n)]
            nodes = [(Decimal(i)/(n*n)).exp() for i in range(n)]
            formula = Decimal(1)
            for j in range(n):
                for i in range(j):
                    gap = nodes[j] - nodes[i]
                    assert gap > 0
                    formula *= gap
            det = Decimal(1)
            for j in range(n):
                k = max(range(j, n), key=lambda i: abs(m[i][j]))
                if k != j:
                    m[k], m[j] = m[j], m[k]
                    det = -det
                pivot = m[j][j]
                det *= pivot
                for i in range(j+1, n):
                    t = m[i][j]/pivot
                    for l in range(j+1, n):
                        m[i][l] -= t*m[j][l]
            assert det > 0 and abs(det/formula-1) < Decimal('1e-75')
    print("[OK] Boolean OV reduction through d=127; positive Vandermonde determinants through N=12")


def round24(n):
    """Round a signed fixed-point integer to binary32 precision, ties to even.

    All operands here are normal or zero. The common binary point stays fixed
    through a dot. One integer round of a*b+acc is a fused multiply-add.
    """
    return round_shift(n, abs(n).bit_length()-24)


def round_shift(n, shift):
    if shift <= 0:
        return n
    q, r = divmod(n, 1 << shift)
    half = 1 << (shift-1)
    return (q + (r > half or (r == half and q % 2))) << shift


def fma32(a, b, c):
    """One round after the exact product and addition of finite binary32s."""
    an, ad = a.as_integer_ratio()
    bn, bd = b.as_integer_ratio()
    cn, cd = c.as_integer_ratio()
    den = max(ad*bd, cd)
    num = an*bn*(den//(ad*bd)) + cn*(den//cd)
    shift = max(abs(num).bit_length()-24, den.bit_length()-1-149)
    return round_shift(num, shift)/den


def native(heads, key):
    total = 0
    for q in heads:
        lanes = [0]*32
        for base in range(0, D, 32):
            lanes = [round24(a + q[base+i]*key[base+i]) for i, a in enumerate(lanes)]
        for stride in (16, 8, 4, 2, 1):
            lanes = [round24(lanes[i]+lanes[i+stride]) for i in range(stride)]
        total = round24(total + max(0, lanes[0]))
    return round24(C*total)


def tie_fixture():
    # Constructed analogue of layer 47 observation 30. Two prepared binary32
    # keys, common key unit 2^-42; query unit 1. The second lane-0 FMA loses
    # the perturbation before scaling. The exact gap is dyadic, near 0.9 ULP.
    unit = 1 << 42
    x = int(f32(81.77436828613281)*unit)
    d = int(f32(4.3120617388e-7/(2*SCALE))*unit)
    q, low, high = [0]*D, [0]*D, [0]*D
    q[0] = q[32] = 1
    low[0] = high[0] = x
    low[32], high[32] = -d, d
    heads = [q, [0]*D, [0]*D, [0]*D]
    exact = [Fraction(dot(q, key)*C, unit*C_DEN) for key in (low, high)]
    values = [native(heads, key)/(unit*C_DEN) for key in (low, high)]
    gap = (exact[1]-exact[0]) * 2**21
    assert round(float(gap), 4) == 0.9043
    assert bits(values[0]) == bits(values[1]) == 0x40e74af7
    assert bits(float(exact[0])) < bits(float(exact[1]))
    return heads, low, high, values[0], gap


def order_word(score, ident):
    return ((0 if score == 0 else bits(score)) << 32) | (0xffffffff ^ ident)


def bounded(words, k, block, slack):
    """Scan/filter by block; compact at K+slack and flush the last partial bank."""
    if len(words) <= k:
        return list(words), 0, 0
    bank, cutoff, count, work = [], -1, 0, 0
    for start in range(0, len(words), block):
        bank.extend(w for w in words[start:start+block] if w > cutoff)
        assert len(bank) < k+slack+block
        if len(bank) >= k+slack or (start+block >= len(words) and len(bank) > k):
            count += 1
            work += len(bank)
            bank.sort(reverse=True)
            del bank[k:]
            cutoff = bank[-1]
    envelope = 1 + ceil_div(max(0, len(words)-k-slack), slack)
    assert 1 <= count <= envelope and work <= len(words)+k*(count-1)
    return bank, count, work


def verify_select(tie):
    rng = Random(1024)
    assert order_word(-0.0, 3) == order_word(0.0, 3)
    for trial in range(2214):
        if trial < 2200:
            n = rng.randrange(1, 110)
            k = rng.randint(1, min(K, n))
        else:
            n, k = 9217+trial%7, K
        kind = trial % 7
        if kind == 0:
            scores = list(range(n))
        elif kind == 1:
            scores = list(reversed(range(n)))
        elif kind == 2:
            scores = [-0.0, 0.0]*(n//2) + [0.0]*(n%2)
        elif kind == 3:
            scores = [rng.randrange(3) for _ in range(n)]
        elif kind == 4:
            scores = [tie]*n
        else:
            scores = [f32(rng.random()) for _ in range(n)]
        ids = rng.sample(range(100000), n)
        expected = sorted(sorted(range(n), key=lambda i: (-scores[i], ids[i]))[:k],
                          key=ids.__getitem__)
        words = [order_word(s, i) for s, i in zip(scores, ids)]
        brute = sorted(words, reverse=True)[:k]
        assert sorted(0xffffffff ^ (w & 0xffffffff) for w in brute) == [ids[i] for i in expected]
        slack = rng.choice((4, 8, 16))
        block = rng.choice((slack//2, slack, slack*2))
        if k == K:
            block, slack = rng.choice(((256, 512), (512, 512), (1024, 1024)))
        for count in (1, 2, 4, 8, 16):
            shards = [[] for _ in range(count)]
            for w in words:
                shards[rng.randrange(count)].append(w)
            merged = [w for shard in shards for w in bounded(shard, k, block, slack)[0]]
            winners = bounded(merged, k, block, slack)[0]
            assert sorted(0xffffffff ^ (w & 0xffffffff) for w in winners) == [ids[i] for i in expected]
    print("\nSelector source reads (bytes); c and keys are measured on increasing rows")
    print("  tokens   B1024/row   Wide/row       B1024/cold          Wide/cold    c     keys")
    for n in LENGTHS:
        b, (p, _) = n//4, cold(n)
        words = [order_word(i, i) for i in range(b)]
        for block, slack in ((256, 512), (512, 512), (1024, 1024)):
            best, c, work = bounded(words, K, block, slack)
            assert sorted(best) == words[-K:]
            assert c <= 1 + ceil_div(b-K-slack, slack) and work == b+K*(c-1)
        print(f"{n:8,d}  {4*b:10,d} {132*b:10,d}  {4*p:15,d} {132*p:18,d}  {c:3} {work:8,d}")
    assert (c, work) == (63, 97280)
    print("[OK] 2,214 rows x 5 arbitrary shard partitions; global-ID tie order")
    print("Published 64K tokens, microseconds (bounded / Installed)")
    # Integer nanoseconds transcribed from the timing table of the DeepInfer
    # audit. Hardware reference rows have different measured scopes.
    events = (("MI50 full indexer", "M1 B1024", 272937, 600075),
              ("MI50 full indexer", "M512 B512", 17351150, 22146600),
              ("RTX 3090 selector", "M1 B1024 descending", 36648, 80334),
              ("RTX 3090 selector", "M1 B1024 ascending", 121087, 80319))
    assert [b < wide for _, _, b, wide in events] == [True, True, True, False]
    for scope, case, b, wide in events:
        print(f"  {scope:17}  {case:20} {b/1000:10,.3f} / {wide/1000:10,.3f}")


def sphere(rng):
    x = [rng.gauss(0, 1) for _ in range(D)]
    length = sqrt(norm2(x))
    return [a/length for a in x]


FREQ = [f32(10**(-7*j/32)) for j in range(32)]


def prepared(raw, position, length):
    """Split-half RoPE on 64 coordinates, then snap to a binary32 dyadic grid."""
    gain = length/sqrt(norm2(raw))
    x = [a*gain for a in raw]
    for j, freq in enumerate(FREQ):
        phase = f32(position*freq)
        c, s = cos(phase), sin(phase)
        a, b = x[j], x[32+j]
        x[j], x[32+j] = a*c-b*s, b*c+a*s
    return tuple(round(a*GRID) for a in x)


def geometry(size, rows):
    rng = Random(1947)
    topic = sphere(rng)
    keys, queries, relevant = [], [], set()
    for i in range(size):
        if i % 16 == 0:
            center = sphere(rng)
            # Related pages share a semantic direction in the nonrotary half.
            strength = rng.choice((0.0, 0.0, 0.12, 0.24))
        if strength == .24:
            relevant.add(i)
        noise = sphere(rng)
        raw = [a + .72*b + strength*t for a, b, t in zip(center, noise, topic)]
        keys.append(prepared(raw, 4*i, rng.uniform(.981, 1.019)))
    anchors = [sphere(rng) for _ in range(H)]
    for i in range(rows):
        heads = []
        for h in range(H):
            noise = sphere(rng)
            raw = [a + .63*b + .6*t for a, b, t in zip(anchors[h], noise, topic)]
            heads.append(prepared(raw, 4*size+i, 1))
        queries.append(heads)
    return keys, queries, relevant


def packed_columns(vectors):
    """Pack independent integer dots in base 2^32 for fast stdlib batching."""
    offset = 32768
    assert all(-offset <= v < offset for row in vectors for v in row)
    def pack_col(col):
        a = array('I', col)
        assert a.itemsize == 4
        if byteorder != 'little':
            a.byteswap()
        return int.from_bytes(a.tobytes(), 'little')
    cols = [pack_col([v+offset for v in col]) for col in zip(*vectors)]
    ones = pack_col([1]*len(vectors))
    return cols, ones, len(vectors)


def batch_dot(q, packed):
    cols, ones, n = packed
    # The offset cancels algebraically. Final base-2^32 digits are nonnegative
    # and independent whenever |dot| < 2^31, even for signed coefficients.
    bias = 1 << 31
    assert sum(map(abs, q))*32768 < bias
    z = dot(q, cols) + (bias-32768*sum(q))*ones
    a = array('I')
    a.frombytes(z.to_bytes(4*n, 'little'))
    if byteorder != 'little':
        a.byteswap()
    return [v-bias for v in a]


def quantize(key):
    # Symmetric signed INT8 with a per-key power-of-two scale in grid units.
    # Round ties to even using integers. The signed high nibble is refined
    # by the low nibble; the coarse center is the midpoint rounded up by 1/2.
    peak = max(map(abs, key))
    step = 1 << (max(0, peak-1)//127).bit_length()
    def code(x):
        q, r = divmod(x, step)
        return q + (2*r > step or (2*r == step and q % 2))
    codes = [code(x) for x in key]
    assert all(-127 <= v <= 127 for v in codes)
    high = [v//16 for v in codes]  # signed high nibble
    low = [v & 15 for v in codes]
    assert all(-8 <= h <= 7 for h in high)
    fine = [step*(16*h+l) for h, l in zip(high, low)]
    assert fine == [step*v for v in codes]
    coarse = [step*(16*h+8) for h in high]
    return fine, dist2(key, fine), coarse, dist2(key, coarse)


def subsets(heads):
    vectors = [[0]*len(heads[0])]
    for q in heads:
        vectors += [[a+b for a, b in zip(v, q)] for v in vectors]
    return vectors


HEAD_IDS = [tuple(h for h in range(H) if m >> h & 1) for m in range(16)]
ALLOWED = {(on, off): [m for m in range(16) if m & on == on and not m & off]
           for on in range(16) for off in range(16) if not on & off}


class Enclosure:
    """Integer endpoints in the native score's common fixed-point units."""
    def __init__(self, heads, key_norm_ceiling):
        self.squares = [norm2(v) for v in subsets(heads)]
        self.head_sq = [self.squares[1 << h] for h in range(H)]
        # gamma_14 = 14/(2^24-14). Cauchy-Schwarz bounds sum |q_j k_j|
        # without loading k; depths are 4 FMAs + 5 shuffles + 4 adds + scale.
        raw = key_norm_ceiling * sum(map(ceil_root, self.head_sq))
        self.margin = ceil_div(14*raw, (1 << 24)-14)

    def interval(self, dots, r2, divisor=1):
        # The center and radius are multiplied by divisor (16 for centroids).
        on = off = 0
        for h, (d, q2) in enumerate(zip(dots, self.head_sq)):
            if d*d >= q2*r2:
                if d >= 0:
                    on |= 1 << h
                else:
                    off |= 1 << h
        lo = hi = 0
        for m in ALLOWED[on, off]:
            center = sum(dots[h] for h in HEAD_IDS[m])
            width = ceil_root(self.squares[m]*r2)
            lo = max(lo, center-width)
            hi = max(hi, center+width)
        # Empty subset gives the unconditional zero lower bound. All
        # operations through the final endpoints are integer/outward.
        return max(0, lo//divisor-self.margin)*C, (ceil_div(hi, divisor)+self.margin)*C


def population(ids, copies, missing):
    """Each group has copies logical IDs, less one for clipped causal fringe."""
    return len(ids)*copies - sum(i in ids for i in missing)


def kth(ids, value, rank, copies, missing):
    order = sorted(ids, key=value, reverse=True)
    j = (rank-1)//copies
    if missing:
        before = j*copies - sum(i in missing for i in order[:j])
        while before + copies - (order[j] in missing) < rank:
            before += copies - (order[j] in missing)
            j += 1
    return value(order[j])


def expand_ids(ids, copies, missing):
    # Physical and logical order are both page-major, then copy, then lane.
    if copies == 1:
        return list(ids)
    return [i//16*16*copies + j*16 + i%16 for i in ids
            for j in range(copies-(i in missing))]


def split(bounds, ids, k, copies=1, missing=()):
    if k == 0:
        return set(), set(ids), set()
    if k == population(ids, copies, missing):
        return set(ids), set(), set()
    lower = kth(ids, lambda i: bounds[i][0], k, copies, missing)
    upper = kth(ids, lambda i: bounds[i][1], k+1, copies, missing)
    outside = {i for i in ids if bounds[i][1] < lower}
    inside = {i for i in ids if bounds[i][0] > upper}
    assert inside.isdisjoint(outside)
    return inside, outside, set(ids)-inside-outside


def resolve(bounds, ids, k, scores, expected, prior=None, copies=1, missing=()):
    a, b, unresolved = prior if prior is not None else (set(), set(), ids)
    slots = k-population(a, copies, missing)
    yes, no, amb = split(bounds, unresolved, slots, copies, missing)
    yes |= a
    no |= b
    # Only ambiguous scores enter selection. Strict endpoint comparisons
    # deliberately leave ties for the native score and original logical ID.
    winners = expand_ids(yes, copies, missing)
    slots = k-len(winners)
    assert 0 <= slots <= population(amb, copies, missing)
    if slots:
        t = kth(amb, scores.__getitem__, slots, copies, missing)
        winners.extend(expand_ids((i for i in amb if scores[i] > t), copies, missing))
        ties = expand_ids((i for i in amb if scores[i] == t), copies, missing)
        winners.extend(sorted(ties)[:k-len(winners)])
    assert sorted(winners) == expected
    return yes, no, amb


def verify_cutoff(fixture):
    heads, low, high, tied, gap = fixture
    bank = {24896: low, 30858: high}
    # Place the pair at ranks 512/513. Include exact repeated scores on both
    # sides and nonconsecutive IDs, so a compacted array index cannot break ties.
    for i in range(K-1):
        bank[i] = [2*x for x in low]
    for i in range(17):
        bank[40000+i] = [0]*D
    enc = Enclosure(heads, ceil_root(max(map(norm2, bank.values()))))
    scores, fine, coarse = {}, {}, {}
    for i, key in bank.items():
        scores[i] = native(heads, key)
        f, rf, c, rc = quantize(key)
        fine[i] = enc.interval([dot(q, f) for q in heads], rf)
        coarse[i] = enc.interval([dot(q, c) for q in heads], rc)
        assert all(l <= scores[i] <= u for l, u in (fine[i], coarse[i]))
    ids = set(bank)
    expected = sorted(sorted(ids, key=lambda i: (-scores[i], i))[:K])
    assert 24896 in expected and 30858 not in expected
    # The selector sees the actual two native score words in every shard layout.
    rng = Random(9043)
    for n in (1, 2, 4, 8, 16):
        shards = [[] for _ in range(n)]
        for i in bank:
            shards[rng.randrange(n)].append(order_word(scores[i]/(C_DEN*2**42), i))
        candidates = [w for shard in shards for w in bounded(shard, K, 256, 512)[0]]
        best = bounded(candidates, K, 1024, 1024)[0]
        assert sorted(0xffffffff ^ (w & 0xffffffff) for w in best) == expected
    # Exercise the page-ball path with the same tied boundary.
    page_bounds = {}
    ordered = sorted(ids)
    for j in range(0, len(ordered), 16):
        page = ordered[j:j+16]
        center = list(map(sum, zip(*(bank[i] for i in page))))
        r2 = max(dist2([len(page)*v for v in bank[i]], center) for i in page)
        interval = enc.interval([dot(q, center) for q in heads], r2, len(page))
        for i in page:
            assert interval[0] <= scores[i] <= interval[1]
            page_bounds[i] = interval
    first = resolve(coarse, ids, K, scores, expected)
    for partition in (resolve(page_bounds, ids, K, scores, expected),
                      resolve(fine, ids, K, scores, expected),
                      resolve(fine, ids, K, scores, expected, first)):
        assert {24896, 30858} <= partition[2]
    print(f"[OK] Constructed cutoff gap {float(gap):.7f} ULP; both 0x{bits(tied):08x}, winner 24,896")


def verify_dense_rounding():
    # A second dense cohort uses full binary32 mantissas and the literal FMA
    # tree for *every* score. Both operands are integers times 2^-27; even a
    # one-unit dot or residual is well above the binary32 subnormal range.
    rng = Random(14730)
    def vector():
        return [rng.randrange(-2**24, 2**24) for _ in range(D)]
    keys = [vector() for _ in range(640)]
    proxies = [quantize(k) for k in keys]
    r = ceil_root(max(map(norm2, keys)))
    changed = 0
    for _ in range(4):
        heads = [vector() for _ in range(H)]
        enc = Enclosure(heads, r)
        scores, fine, coarse = [], [], []
        for key, (f, rf, c, rc) in zip(keys, proxies):
            score = native(heads, key)
            real = sum(max(0, dot(h, key)) for h in heads)*C
            changed += score != round24(real)
            assert abs(score-real) <= C*enc.margin
            scores.append(score)
            for proxy, residual, dest in ((f, rf, fine), (c, rc, coarse)):
                bounds = enc.interval([dot(h, proxy) for h in heads], upper24(residual))
                assert bounds[0] <= score <= bounds[1]
                dest.append(bounds)
        ids = range(len(keys))
        expected = sorted(sorted(ids, key=lambda i: (-scores[i], i))[:K])
        resolve(fine, ids, K, scores, expected)
        resolve(fine, ids, K, scores, expected, split(coarse, ids, K))
    assert changed > 0
    print(f"[OK] Full-mantissa stress: {changed:,}/2,560 scores differ from rounding only at the end")


def upper24(n):
    """Outward binary32 encoding of a nonnegative fixed-point squared norm."""
    step = 1 << max(0, n.bit_length()-24)
    return ceil_div(n, step)*step


class TileTraffic:
    def __init__(self):
        self.ins = self.outs = self.amb = 0
        self.low_plane, self.original = set(), set()
        self.low_last, self.original_last = set(), set()

    def add(self, partition, low_plane, copies, missing):
        yes, no, amb = partition
        self.ins += population(yes, copies, missing)
        self.outs += population(no, copies, missing)
        self.amb += population(amb, copies, missing)
        self.low_plane.update(low_plane)
        self.original.update(amb)
        self.low_last.update(low_plane-missing)
        self.original_last.update(amb-missing)

    def bytes(self, arm, count, copies):
        # Every group has copies-1 complete pages. Its last copy is loaded
        # only if some row requested this ID and could see that last copy.
        fine = (copies-1)*len(self.low_plane) + len(self.low_last)
        original = (copies-1)*len(self.original) + len(self.original_last)
        if arm == 'ball16':
            summary = count//16 * (D*4+4)
        elif arm == 'int8':
            summary = count*(D+8)       # scale and exact squared residual norm
        else:
            summary = count*(D//2+8) + fine*(D//2+4)
            assert self.original <= self.low_plane and original <= fine
        return summary + original*D*4


def verify_traffic_accounting():
    # Independently enumerate physical loads, including the last page shared
    # by rows with different valid lengths. Exercise both levels of mask union.
    rng = Random(516)
    size, copies = 48, 4
    for m in (1, 16, 32, 64):
        tally = TileTraffic()
        low, original = set(), set()
        for row in range(m):
            missing = set(range(size-ceil_div(m-1-row, 4), size))
            fine = set(rng.sample(range(size), 20))
            exact = set(rng.sample(sorted(fine), 5))
            other = set(range(size))-exact
            tally.add((set(), other, exact), fine, copies, missing)
            for ident in range(size*copies-len(missing)):
                page, offset = divmod(ident, copies*16)
                group = 16*page + offset%16
                if group in fine:
                    low.add(ident)
                if group in exact:
                    original.add(ident)
        b = size*copies
        assert tally.bytes('int4+8', b, copies) == 72*b + 68*len(low) + 512*len(original)
        assert tally.bytes('int8', b, copies) == 136*b + 512*len(original)
        assert tally.bytes('ball16', b, copies) == 516*(b//16) + 512*len(original)


def format_bytes(n):
    # All allocations are whole 4-byte words, amortized across at most 64
    # rows. Four decimal places suffice for an exact decimal representation.
    label = f"{float(n):,.4f}".rstrip('0').rstrip('.')
    assert Fraction(label.replace(',', '')) == n
    return label


def page_metadata(keys):
    centers, squares, ratios = [], [], []
    for i in range(0, len(keys), 16):
        page = keys[i:i+16]
        center = tuple(map(sum, zip(*page)))  # exact dyadic mean times 16
        r2 = max(dist2([16*v for v in key], center) for key in page)
        ratios.append(sqrt(r2)/16/median(sqrt(norm2(key)) for key in page))
        # Store the squared radius upwards in one normal binary32 word.
        squares.append(upper24(r2))
        centers.append(center)
    return packed_columns(centers), squares, median(ratios)


def verify_screen():
    size, rows = 2048, 64
    keys, queries, relevant = geometry(size, rows)
    norms = [sqrt(norm2(k)) for k in keys]
    ratio = max(norms)/median(norms)
    maxnorm = ceil_root(max(map(norm2, keys)))
    drift = median(sqrt(dist2(a, b)/norm2(a)) for old, new in zip(queries, queries[1:])
                   for a, b in zip(old, new))
    bank = packed_columns(keys)
    f, rf, c, rc = zip(*(quantize(key) for key in keys))
    assert all(round24(r) == r for r in (*rf, *rc))  # metadata fits a binary32
    fine, coarse = packed_columns(f), packed_columns(c)
    pages, rp, radius = page_metadata(keys)
    assert 1.01 <= ratio <= 1.04 and .97 <= median(norms)/GRID <= 1.03
    assert .65 <= radius <= .72 and .65 <= drift <= .72
    arms, tiles = ('ball16', 'int8', 'int4+8'), (1, 16, 32, 64)
    traffic = {(n, m, arm): TileTraffic() for n in LENGTHS for m in tiles for arm in arms}
    winners, gaps, shortlist_gaps = [], [], []
    ids = range(size)
    for row, heads in enumerate(queries):
        enc = Enclosure(heads, maxnorm)
        # A bound on the absolute sum also bounds every partial FMA/shuffle
        # integer. This permits exact batched evaluation of the literal tree on
        # this grid. Exercise the literal implementation separately on every row.
        assert maxnorm*ceil_root(max(enc.head_sq)) < 2**24
        exact_dots = zip(*(batch_dot(q, bank) for q in heads))
        totals = [sum(max(0, d) for d in ds) for ds in exact_dots]
        assert max(totals) <= 2**24  # all positive partial head sums fit
        scores = [round24(C*t) for t in totals]
        for i in range(row, size, 197):
            assert scores[i] == native(heads, keys[i])
        ranked = sorted(ids, key=lambda i: (-scores[i], i))
        winners.append(set(ranked[:K]))
        cutoff = scores[ranked[K-1]]
        gaps.append((cutoff-scores[ranked[K]])/cutoff)
        shortlist_gaps.append((cutoff-scores[ranked[767]])/cutoff)

        def intervals(packed, squares, divisor=1):
            streams = [batch_dot(q, packed) for q in heads]
            return [enc.interval(ds, r, divisor) for ds, r in zip(zip(*streams), squares)]
        ball = [interval for interval in intervals(pages, rp, 16) for _ in range(16)]
        bounds8 = intervals(fine, rf)
        bounds4 = intervals(coarse, rc)
        for bounds in (ball, bounds8, bounds4):
            assert all(lo <= s <= hi for (lo, hi), s in zip(bounds, scores))
        for n in (4*size, *LENGTHS):
            copies = n//(4*size)
            # The calibration bank is fixed. Long-context model repeats each
            # complete page, then masks 0..16 last pools for the actual causal
            # row. All 512 returned IDs are checked against an expanded scan.
            hidden = 0 if copies == 1 else ceil_div(rows-1-row, 4)
            missing = set(range(size-hidden, size))
            if copies == 1:
                expected = sorted(ranked[:K])
            else:
                expanded = [s for i in range(0, size, 16) for _ in range(copies)
                            for s in scores[i:i+16]]
                visible = n//4-hidden
                assert visible == (n-rows+1+row)//4
                full_rank = sorted(range(visible), key=expanded.__getitem__, reverse=True)
                expected = sorted(full_rank[:K])
            ball_part = resolve(ball, ids, K, scores, expected, copies=copies, missing=missing)
            one = resolve(bounds8, ids, K, scores, expected, copies=copies, missing=missing)
            first = split(bounds4, ids, K, copies, missing)
            # The one-tier dot cache is also the refinement oracle. The two-tier
            # algorithm requests only ambiguous high-plane IDs from this cache.
            tighter = {i: (max(bounds4[i][0], bounds8[i][0]),
                           min(bounds4[i][1], bounds8[i][1])) for i in first[2]}
            two = resolve(tighter, ids, K, scores, expected, first, copies, missing)
            if copies == 1:
                continue
            # Even the optimistic final native cutoff cannot rescue these balls.
            oracle_cut = expanded[full_rank[K-1]]
            assert sum(hi < oracle_cut for _, hi in ball) <= .001*size
            for m in tiles:
                if row >= rows-m:
                    for arm, part, need in zip(arms, (ball_part, one, two), (set(), set(), first[2])):
                        traffic[n, m, arm].add(part, need, copies, missing)
    overlap = median(len(a & b)/K for a, b in zip(winners, winners[1:]))
    enrichment = median(len(row & relevant)/K for row in winners)/(len(relevant)/size)
    assert enrichment > 1.1
    assert .70 <= overlap <= .80 and 0 < median(gaps) < .01
    assert 0 < median(shortlist_gaps) < .8
    print("\nSynthetic prepared operands, 64 distinct rows x 2,048 pools x 4 heads x 128")
    print(f"  max/median key norm {ratio:.4f}   median R16/||k|| {radius:.4f}"
          f"   drift/||q|| {drift:.4f}   adjacent top-512 overlap {overlap:.2%}")
    print(f"  planted-topic enrichment {enrichment:.2f}x; median relative margins: rank 512 to 513 {median(gaps):.4%}, to 768 {median(shortlist_gaps):.2%}")
    print(f"[OK] 100.000% top-512 ordered-ID parity: {rows} rows x 5 histories x 3 arms")
    print("Modeled HBM bytes/query for the scoring and selection stage, causal tiles ending at N.")
    print("Long histories repeat 16-block pages. Each tile fetches each needed logical key/plane once.")
    print("FP32 512 B/key, INT8 136 B/key, INT4 72 + 68 B on refinement, ball 516 B/page.")
    print("Total includes 2,048 query bytes and emitted INT32 token IDs/count. Scratch stays on chip.")
    print("x = tiled exhaustive / screened total bytes at equal bandwidth.")
    print("  tokens   M    FP32 total  method     DefOut%   DefIn%   Ambig%       key bytes       total bytes      x")
    for n in LENGTHS:
        mult = (n//4)//size
        assert size*mult == n//4 and K % mult == 0
        for m in tiles:
            dense = (n//4)*D*4//m
            visible = range(n-m+1, n+1)
            pairs = sum(v//4 for v in visible)
            common = H*D*4 + Fraction(sum(4*(4*K + v%4 + 1) for v in visible), m)
            for arm in arms:
                t = traffic[n, m, arm]
                assert t.ins+t.outs+t.amb == pairs
                if arm == 'ball16':
                    assert t.outs/pairs < .001
                else:
                    assert t.ins and t.outs and t.amb
                b = Fraction(t.bytes(arm, n//4, mult), m)
                pct = 100/pairs
                total = common+b
                print(f"{n:8,d} {m:3} {format_bytes(dense+common):>13}  {arm:7} {pct*t.outs:9.3f}"
                      f" {pct*t.ins:8.3f} {pct*t.amb:8.3f} {format_bytes(b):>15}"
                      f" {format_bytes(total):>17} {float((dense+common)/total):6.3f}")
    return queries, winners


def verify_masked_tiles():
    rng = Random(723)
    def rejects(uppers, taus):
        return max(u-t for u, t in zip(uppers, taus)) < 0, max(uppers) < min(taus)
    assert rejects((7, 2), (8, 3)) == (True, False)
    assert rejects((8, 2), (8, 3)) == (False, False)
    strict = masked = full = 0
    for m in (16, 32, 64):
        for trial in range(20):
            k = 7
            counts = [(256+trial%4+i+1)//4 for i in range(m)]
            caps = [rng.choice((12, 100, 100, 100)) for _ in range(ceil_div(counts[-1], 3))]
            scores = [[rng.randrange(caps[b//3]) + 15*i for b in range(n)] for i, n in enumerate(counts)]
            seeds = [rng.sample(range(n), 24) for n in counts]
            taus = [sorted((s[b] for b in seed), reverse=True)[k-1] for s, seed in zip(scores, seeds)]
            rank = [sorted(range(n), key=lambda b: (-s[b], b))[:k] for s, n in zip(scores, counts)]
            assert len(set(map(frozenset, rank))) == m
            live = [set(seed) for seed in seeds]
            for start in range(0, counts[-1], 3):
                group, upper = [], []
                for i, s in enumerate(scores):
                    tile = s[start:start+3]  # already clipped to this row's causal prefix
                    if tile:
                        group.append(i)
                        upper.append(max(tile)+rng.randrange(4))
                if not group:
                    continue
                row_test, worst_test = rejects(upper, [taus[i] for i in group])
                assert not worst_test or row_test
                strict += row_test and not worst_test
                full += row_test and not worst_test and len(group) == m
                active = []
                for u, i in zip(upper, group):
                    ids = range(start, min(start+3, counts[i]))
                    if u < taus[i]:
                        assert set(ids).isdisjoint(rank[i])
                    else:
                        live[i].update(ids)
                        active.append(i)
                assert row_test == (not active)
                masked += 0 < len(active) < len(group)
            for i, candidates in enumerate(live):
                assert max(candidates) < counts[i]
                assert sorted(candidates, key=lambda b: (-scores[i][b], b))[:k] == rank[i]
    assert strict >= full > 0 and masked > 0
    print(f"\n[OK] Causal tiles: {strict} extra whole-node rejects, {masked} partially pruned row masks")


MATCHES = [tuple(sum(1 << perm[h] for h in HEAD_IDS[m]) for m in range(16))
           for perm in permutations(range(H))]
BOX = 1 << 18


def zonotope(old, new):
    """Feasible directed Hausdorff upper in integer squared units / BOX^2.

    For each current vertex, project towards the anchor zonotope. Any feasible
    box point bounds its distance. Keep the best of all 24 matchings as a start.
    Coordinate minimizers are rounded onto a dyadic grid and clamped. Compute
    final residuals in coordinates exactly; termination needs no KKT tolerance.
    """
    anchor, current = subsets(old), subsets(new)
    gram = [[dot(a, b) for b in old] for a in old]
    corners = [[dist2(u, v) for v in anchor] for u in current]
    matched = min(MATCHES, key=lambda p: max(corners[m][j] for m, j in enumerate(p)))
    d16_sq = max(corners[m][m] for m in range(16))
    worst = 0
    for m, target in enumerate(current):
        corner = matched[m]
        if corners[m][0] < corners[m][corner]:
            corner = 0
        x = [BOX*(corner >> h & 1) for h in range(H)]
        rhs = [BOX*dot(target, a) for a in old]
        for _ in range(16):
            previous = x.copy()
            for h, g in enumerate(gram):
                if g[h]:
                    num = rhs[h] - dot(g, x) + g[h]*x[h]
                    x[h] = min(BOX, max(0, (2*num+g[h])//(2*g[h])))
            if previous == x:
                break
        assert all(0 <= a <= BOX for a in x)
        residual = sum((BOX*y-dot(x, col))**2 for y, col in zip(target, zip(*old)))
        assert residual <= corners[m][corner]*BOX**2
        worst = max(worst, residual)
    d1 = sum(sqrt(corners[1 << h][1 << h]) for h in range(H))
    assert 0 <= worst <= d16_sq*BOX**2 and sqrt(d16_sq) <= d1
    return worst, d16_sq


def verify_zonotopes(queries):
    rng = Random(2416)
    anchor = queries[0]
    for perm in permutations(range(H)):
        z, d16 = zonotope(anchor, [anchor[h] for h in perm])
        assert z == 0 and (d16 == 0) == (perm == tuple(range(H)))
    zero = [[0]*8 for _ in range(H)]
    for trial in range(36):
        old = [[rng.randrange(-10, 11) for _ in range(8)] for _ in range(H)]
        new = [[rng.randrange(-10, 11) for _ in range(8)] for _ in range(H)]
        if trial % 8 == 0:
            old = zero
        elif trial % 8 == 1:
            new = zero
        elif trial % 8 == 2:
            old[1] = old[0]
        z, d16 = zonotope(old, new)
        if old == zero or new == zero:
            assert z == (d16*BOX**2 if old == zero else 0)
        for _ in range(32):
            key = [rng.randrange(-15, 16) for _ in range(8)]
            increase = sum(max(0, dot(q, key)) for q in new) - sum(max(0, dot(q, key)) for q in old)
            assert max(0, increase)**2 * BOX**2 <= z*norm2(key)
    ratios = []
    for i in range(0, len(queries)-1, 4):
        z, d16 = zonotope(queries[i], queries[i+1])
        ratios.append(sqrt(z/d16)/BOX)
    assert median(ratios) < .99
    print(f"[OK] All 23 nonidentity head permutations give Delta_zono=0 < Delta16;"
          f" median drifted Delta_zono/Delta16 {median(ratios):.4f}")


def verify_union(winners):
    rng = Random(1684)
    # Four token payloads per block. Integer base-two logits give exact real
    # softmax via dyadic weights; a second exp/dot path tests ordered FP folds.
    kv = [tuple((rng.randrange(-4, 5), rng.randrange(-31, 32)) for _ in range(4))
          for _ in range(max(set.union(*winners))+1)]
    def visit(state, query, block):
        for k, v in block:
            weight = 1 << (query*k+12)
            state[0] += weight
            state[1] += weight*v
            weight = exp(query*k/7)
            state[2] += weight
            state[3] += weight*v
    print("\nSelected KV block loads on the synthetic top-512 rows")
    print("   M   separate   union    ratio   median adjacent overlap")
    for m in (4, 8, 16):
        rows = winners[:m]
        memberships = {}
        queries = [1+i%3 for i in range(m)]
        serial = []
        for i, row in enumerate(rows):
            state = [0, 0, 0., 0.]
            for b in sorted(row):
                visit(state, queries[i], kv[b])
                memberships.setdefault(b, []).append(i)
            serial.append(state)
        shared = [[0, 0, 0., 0.] for _ in rows]
        orders = [[] for _ in rows]
        loads = 0
        for b in sorted(memberships):
            block = kv[b]
            loads += 1
            for i in memberships[b]:
                orders[i].append(b)
                visit(shared[i], queries[i], block)
        for i, (a, b) in enumerate(zip(serial, shared)):
            assert orders[i] == sorted(rows[i])
            assert a == b and Fraction(a[1], a[0]) == Fraction(b[1], b[0])
            assert (a[3]/a[2]).hex() == (b[3]/b[2]).hex()
        separate = sum(map(len, rows))
        overlap = median(len(a & b)/K for a, b in zip(rows, rows[1:]))
        assert .66 <= overlap <= .84 and loads == len(set.union(*rows)) < separate
        print(f"{m:4} {separate:10,d} {loads:7,d} {separate/loads:8.3f}x {overlap:17.2%}")


def rescale_scales(old, tile, den, optimized, evaluate):
    new = max(old, tile)
    if optimized and isfinite(tile):
        if isfinite(old):
            guard = 1. if den else 0.
            if old == tile:
                return guard, 1.
            if old < tile:
                return (evaluate(old-new) if den else 0.), 1.
            return guard, evaluate(tile-new)
        if old == -float('inf') and not den:
            return 0., 1.
    return (evaluate(old-new) if den else 0.), evaluate(tile-new)


def online(tiles, parts, optimized):
    calls = 0
    def evaluate(x):
        nonlocal calls
        calls += 1
        return f32(exp(x))
    states = []
    for p in range(parts):
        old, den, val = -float('inf'), 0., 0.
        for tile, mass, weighted in tiles[p::parts]:
            a, b = rescale_scales(old, tile, den, optimized, evaluate)
            old = max(old, tile)
            den = fma32(den, a, f32(mass*b))
            val = fma32(val, a, f32(weighted*b))
            states.append((bits(old), bits(den), bits(val), bits(a), bits(b)))
    return states, calls


def verify_rescale():
    rng = Random(832)
    a, b = 1+2**-23, 1-2**-23
    assert fma32(a, b, -1) == -2**-46 and f32(f32(a*b)-1) == 0
    finite_and_extreme = (-float('inf'), -128., -0., 0., 127., float('inf'))
    for old, tile, den in product(finite_and_extreme, finite_and_extreme, (0., 1.)):
        def evaluate(x):
            return f32(exp(x))
        ref = rescale_scales(old, tile, den, False, evaluate)
        opt = rescale_scales(old, tile, den, True, evaluate)
        assert tuple(map(bits, ref)) == tuple(map(bits, opt))
    n = 2051
    cases = [list(range(n)), list(reversed(range(n))), [0]*n, [(-1)**i*(i%29) for i in range(n)]]
    cases.extend([rng.randrange(-50, 51) for _ in range(n)] for _ in range(32))
    maxima = {8: [], 33: []}
    for logits in cases:
        tiles = []
        for i in range(0, n, 64):
            row = logits[i:i+64]
            peak = max(row)
            weights = [exp(x-peak) for x in row]
            tiles.append((peak, f32(sum(weights)), f32(sum((j%9-4)*w for j, w in enumerate(weights)))))
        for p in maxima:
            control, c = online(tiles, p, False)
            candidate, t = online(tiles, p, True)
            assert control == candidate and len(control) == 33
            assert c == (58 if p == 8 else 33) and t <= (25 if p == 8 else 0)
            maxima[p].append(t)
    assert (min(maxima[8]), max(maxima[8]), max(maxima[33])) == (0, 25, 0)
    print("[OK] Online rescale, 2,051 logits: P8 58 -> 0..25 exps; P33 33 -> 0; all partials identical")


def verify_omission():
    # Equal-sized tiles, in this order. The -40 branch suppresses both the
    # mass and numerator of the second tile, even though its V coordinate is 1.
    def fa2(tiles):
        maximum, mass, value = -float('inf'), 0., 0.
        for logit, v, count in tiles:
            if logit < maximum-40:
                continue
            new = max(maximum, logit)
            a, b = exp(maximum-new), count*exp(logit-new)
            mass, value = mass*a+b, value*a+b*v
            maximum = new
        return value/mass
    with localcontext() as ctx:
        ctx.prec = 80
        e = Decimal(-41).exp()
        exact = e/(1+e)
        assert Decimal('1.56e-18') < exact < Decimal('1.57e-18')
        assert f32(exact) >= 2**-126 and fa2(((0, 0, 64), (-41, 1, 64))) == 0.
        assert fa2(((0, 0, 64), (-40, 1, 64))) > 0.
        print(f"[OK] FA2 -40 cutoff: real {exact:.9E}, cutoff output 0.0")
    rng = Random(4140)
    tight = 0
    for trial in range(4096):
        # Integer logits in base 2 give exact masses. All weights share the
        # same anchor, which cancels in the bound. Range/upper mass cover only
        # the omitted tokens. Include constant values and tight endpoint cases.
        kept = [(1 << rng.randrange(16), rng.randrange(-60, 61)) for _ in range(rng.randint(1, 10))]
        n = rng.randint(1, 10)
        omitted = [(1 << rng.randrange(12), rng.randrange(-60, 61)) for _ in range(n)]
        if trial % 4 == 0:
            omitted = [omitted[0]]*n
        zr = sum(w for w, _ in kept)
        t = sum(w for w, _ in omitted)
        th = n*max(w for w, _ in omitted)
        yr = Fraction(sum(w*v for w, v in kept), zr)
        y = Fraction(sum(w*v for w, v in kept+omitted), zr+t)
        lo, hi = min(v for _, v in omitted), max(v for _, v in omitted)
        bound = Fraction(th, zr+th)*max(abs(lo-yr), abs(hi-yr))
        error = abs(y-yr)
        assert t <= th and error <= bound
        if trial % 4 == 0:
            assert error == bound
        tight += error == bound and bound > 0
    assert tight >= 1000
    print(f"[OK] Value-centered certificate: 4,096 exact rational trials, {tight:,} nonzero attained bounds")


def main():
    if not __debug__:
        raise SystemExit("Run without -O to execute all numerical checks.")
    verify_scaling()
    verify_barriers()
    fixture = tie_fixture()
    verify_select(fixture[3])
    verify_cutoff(fixture)
    verify_dense_rounding()
    verify_traffic_accounting()
    queries, winners = verify_screen()
    verify_masked_tiles()
    verify_zonotopes(queries)
    verify_union(winners)
    verify_rescale()
    verify_omission()
    print("[OK] All QFN QSA checks passed.")


if __name__ == '__main__':
    main()
