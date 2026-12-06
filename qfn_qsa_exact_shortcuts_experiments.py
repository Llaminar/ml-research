#!/usr/bin/env python3
"""Deterministic QFN/QSA numerical witnesses. Run with Python 3.10+.

Floating-point programs specify their reduction order. exp32 is checked against
a Decimal enclosure. Byte and FMA counts are logical work on synthetic inputs.
The real-arithmetic checks compare integer coefficients of exponential sums.
"""

import heapq
import math
import operator
import struct
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from random import Random
from typing import NamedTuple


F32, U32 = struct.Struct(">f"), struct.Struct(">I")
F16, U16 = struct.Struct(">e"), struct.Struct(">H")
LN2 = math.log(2)
REGIMES = {"Sharp": (15, 35), "Medium": (10, 25), "Diffuse": (5, 15)}
FORMATS = ("SingleQ8", "BF16", "FP16")
TILES, TILE, WIDTH, TOP = 32, 64, 256, 512
VECTOR32 = struct.Struct(f">{WIDTH}f")


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def round_vector(xs):
    """One independent struct binary32 conversion per output coordinate."""
    return VECTOR32.unpack(VECTOR32.pack(*xs))


def bits(x):
    return U32.unpack(F32.pack(x))[0]


def frombits(word):
    return F32.unpack(U32.pack(word))[0]


def adjacent(x, up):
    if x == 0:
        return frombits(1 if up else 0x80000001)
    return frombits(bits(x) + (1 if (x > 0) == up else -1))


@lru_cache(maxsize=None)
def exp32(x):
    """Certify the rounded exp for each distinct finite fixture argument."""
    if x == 0:
        return 1.0
    candidate = f32(math.exp(x))
    with localcontext() as ctx:
        ctx.prec = 64
        exact = Decimal.from_float(x).exp()
        lower = (adjacent(candidate, False) + candidate) / 2
        upper = (adjacent(candidate, True) + candidate) / 2
        assert Decimal.from_float(lower) < exact.next_minus()
        assert exact.next_plus() < Decimal.from_float(upper)
    return candidate


def half(x, ftz=False):
    y = F16.unpack(F16.pack(x))[0]
    return math.copysign(0.0, y) if ftz and abs(y) < 2**-14 else y


def sum32(xs):
    result = 0.0
    for x in xs:
        result = f32(result + x)
    return result


def tree32(xs):
    values = list(xs)
    assert values and len(values) & (len(values)-1) == 0
    while len(values) > 1:
        mid = len(values) // 2
        values = [f32(a + b) for a, b in zip(values[:mid], values[mid:])]
    return values[0]


def dot(a, b):
    return sum(map(operator.mul, a, b))


def pct(count, total):
    return 100 * count / total


def bitdiff(a, b):
    assert len(a) == len(b)
    return sum((x ^ y).bit_count() for x, y in zip(a, b))


def words(xs):
    return tuple(map(bits, xs))


# QSAExactDeadWorkAndSchedule
def dead_work():
    print("\n1  Dead index-Q work and redundant loads")
    limit = 4 * TOP + 3
    assert limit == 2051 and (limit + 1) // 4 == TOP + 1
    logical_ids = list(range(limit))
    per_head = shared = implicit = 0
    for visible in range(1, limit + 1):
        pools, tail = divmod(visible, 4)
        emitted = [4*i + j for i in range(min(TOP, pools)) for j in range(4)]
        emitted.extend(range(4*pools, 4*pools + tail))
        assert emitted == logical_ids[:visible]
        # The per-head and shared validators consume the same int32 list.
        shared += 4 * len(emitted)
        per_head += 24 * 4 * len(emitted)
    assert (per_head, shared, implicit) == (202_015_296, 8_417_304, 0)
    assert per_head == 24 * shared
    dead_rows = lambda p, m: min(m, max(0, limit - p))
    for p in (0, 2047, 2048, 2049, 2050, 2051, 2052):
        for m in (1, 2, 3, 4, 64, 512):
            assert dead_rows(p, m) == sum((p+i+1)//4 <= TOP for i in range(m))
    assert dead_rows(2048, 64) == 3
    rows, heads, dim = limit, 4, 128
    projection = rows * 2 * 2560 * heads * dim
    traffic = rows * heads * dim * 4 * 3  # Raw write/read and prepared write.
    # Squares, reduction adds, two coordinate multiplies, 32 rotary pairs.
    prep = rows * heads * (dim + dim-1 + 2*dim + 32*6)
    assert (projection, traffic, prep) == (5_376_573_440, 12_601_344, 5_767_412)
    stated_flops = 5_376_901_120
    assert stated_flops - projection == 327_680 and stated_flops % rows != 0
    print(f"  v <= {limit}: {projection:,} FLOPs  {traffic:,} bytes  {prep:,} prep ops"
          f"  |  p=2048, M=64: R={dead_rows(2048, 64)}")
    print(f"  Identity-list validation bytes   {per_head:,} -> {shared:,} -> {implicit}")
    n = TILES * TILE
    padded = sum((t+1)*TILE**2 for t in range(TILES))
    useful = n*(n+1)//2
    dead = padded - useful
    assert (padded, useful, dead) == (2_162_688, 2_098_176, 64_512)
    assert dead == TILES*TILE*(TILE-1)//2 and round(pct(dead, padded), 2) == 2.98
    print(f"  Causal QK pairs   {padded:,} -> {useful:,}  ({dead:,}, {pct(dead,padded):.2f}%)")

    c = f32(1/math.sqrt(128))
    small, large = map(frombits, (0x3fb504f7, 0x3fb504f8))
    assert bits(c) == 0x3db504f3 and small < large
    scaled = [f32(s*c) for s in (small, large)]
    assert words(scaled) == (0x3e000003,)*2
    winner = lambda scores: max(range(len(scores)), key=lambda i: (scores[i], -i))
    assert (winner([small, large]), winner(scaled)) == (1, 0)
    before = sum32(f32(f32(1/3)*v) for v in (1, 0, 4))
    after = f32(sum32((1, 0, 4))/3)
    assert sum(Fraction(v, 3) for v in (1, 0, 4)) == Fraction(1+0+4, 3)
    assert words((before, after)) == (0x3fd55556, 0x3fd55555)
    assert before == adjacent(after, True)
    print(f"  Index scale {bits(c):08x}: {bits(small):08x}/{bits(large):08x} ->"
          f" {bits(scaled[0]):08x}, winner 1 -> 0")
    print(f"  CPU divide by Z   weighted {bits(before):08x}   deferred {bits(after):08x}")


def sharded_topk():
    rng = Random(1001)
    queries = [[rng.randrange(-8, 9) for _ in range(128)] for _ in range(4)]
    keys = [[rng.randrange(-8, 9) for _ in range(128)] for _ in range(47)]
    pool = [keys[i % len(keys)] for i in range(4096)]
    c = f32(1/math.sqrt(128))
    # Operand grid 1/64. All dot products and ordered ReLU sums are exact
    # in FP32 by 4*128*8**2 < 2**24, including cancellation.
    assert 4*128*8**2 < 2**24

    def score(i):
        return f32(sum(max(0, dot(q, pool[i])) for q in queries) * 2**-12 * c)

    serial = sorted(((score(i), i) for i in range(len(pool))), key=lambda p: (-p[0], p[1]))
    assert serial[TOP-1][0] == serial[TOP][0] > 0  # Tie spans the cutoff.
    gold = [(i, bits(s)) for s, i in serial[:TOP]]

    def shard(indices):
        return heapq.nlargest(TOP, ((score(i), -i) for i in indices))

    print("  M=1, 4096 pools, top-512     workers    differing IDs / score bits")
    for workers in (1, 2, 4, 8, 16):
        with ThreadPoolExecutor(max_workers=workers) as team:
            partial = team.map(shard, [range(w, len(pool), workers) for w in range(workers)])
            merged = heapq.nlargest(TOP, (pair for block in partial for pair in block))
        got = [(-j, bits(s)) for s, j in merged]
        ids = sum(i != j for (i, _), (j, _) in zip(got, gold))
        delta = sum((a ^ b).bit_count() for (_, a), (_, b) in zip(got, gold))
        assert got == gold and ids == delta == 0
        print(f"                               {workers:7}    {ids:13} / {delta}")


def cooperative_gqa():
    """One group of 12 heads, 2048 FP16 K/V pairs, 256 lanes per plane.

    Q and K lie on small dyadic grids, so every dot is exact. The signed
    power-of-two values make each PV product exact. Pack/unpack rounds all
    256 additions to FP32 after each token in both execution orders.
    """
    rng = Random(1002)
    plane = struct.Struct(f">{WIDTH}e")
    k_grid = [i/8 for i in range(-8, 9)]
    bank = []
    for _ in range(2048):
        k = plane.pack(*rng.choices(k_grid, k=WIDTH))
        v = plane.pack(*rng.choices((-.5, .25, -1., 1.), k=WIDTH))
        bank.append(k+v)
    qs = [[rng.randrange(-8, 9)/64 for _ in range(WIDTH)] for _ in range(12)]

    def load(record):
        return plane.unpack_from(record), plane.unpack_from(record, plane.size)

    def step(st, q, kv):
        k, v = kv
        w = exp32(dot(q, k))
        den, num = st
        return f32(den+w), round_vector([a+w*b for a, b in zip(num, v)])

    def output(st):
        den, num = st
        return VECTOR32.pack(*(x/den for x in num))

    serial = []
    reread = once = 0
    for q in qs:
        state = (0., [0.]*WIDTH)
        for record in bank:
            reread += len(record)
            state = step(state, q, load(record))
        serial.append(output(state))
    states = [(0., [0.]*WIDTH) for _ in qs]
    for record in bank:
        once += len(record)
        kv = load(record)
        states = [step(st, q, kv) for st, q in zip(states, qs)]
    folded = list(map(output, states))
    delta = sum(bitdiff(a, b) for a, b in zip(serial, folded))
    assert (reread, once) == (24 << 20, 2 << 20) and reread == 12*once
    assert len(set(serial)) == 12 and delta == 0 and folded == serial
    print(f"  GQA logical KV bytes   {reread:,} -> {once:,} (12x)  |  {delta} differing bits")


def cold_row(rng, name):
    """One hot sink, 30 cold maxima and one hot local tile on a 1/64 grid."""
    a, b = REGIMES[name]
    maxima = [0] + [-round(64*rng.uniform(a, b)) for _ in range(30)]
    maxima.append(-round(64*rng.uniform(.1, 2.)))
    tiles = []
    for m in maxima:
        logits = [(m-round(64*min(12., rng.expovariate(.72))))/64 for _ in range(TILE)]
        logits[rng.randrange(TILE)] = m/64
        tiles.append(logits)
    assert len(tiles) == TILES and all(len(tile) == TILE for tile in tiles)
    return tiles


# QSAExactIEEEUnderflowAndAbsorption
def ieee_boundaries():
    print("\n2  Running-anchor FP16 weights and FP32 denominator")
    t = 2**-25
    above = adjacent(t, True)
    assert above == t + 2**-48 and bits(above) == bits(t)+1
    assert F16.pack(t) == bytes(2) and F16.pack(above) == b"\x00\x01"
    assert half(above) == 2**-24 and bits(f32(2**-150)) == 0 and bits(2**-149) == 1
    for exponent, scale in ((25, 1.), (18, 2**-7)):
        cut = -exponent*LN2
        nearest = f32(cut)
        lo, hi = sorted((nearest, adjacent(nearest, nearest < cut)))
        assert lo < cut < hi
        assert [F16.pack(f32(scale*exp32(x))) for x in (lo, hi)] == [bytes(2), b"\x00\x01"]
        print(f"  Scale {scale:<9g} boundary logits {lo:.9f}, {hi:.9f} -> 0000, 0001")
    ftie = 2**-14 - 2**-25
    assert half(ftie, True) == 2**-14 and half(adjacent(ftie, False), True) == 0.
    assert f32(-9.71) < math.log(ftie) < f32(-9.7042) < -14*LN2
    ftz = [F16.pack(half(exp32(f32(x)), True)) for x in (-9.7042, -9.71)]
    assert ftz == [b"\x04\x00", bytes(2)] and F16.pack(half(-2**-24, True)) == b"\x80\x00"
    print(f"  Post-round FTZ   -9.7042 -> {ftz[0].hex()}   -9.71 -> {ftz[1].hex()}")

    rng = Random(101)
    huge = f32(1e30)
    peaks = (f32(-31*LN2), f32(-21.5))
    # At the mathematical boundary exp(-31 ln 2) is exactly 2^-31.
    at_boundary = [2**-31]*TILE
    assert sum32(at_boundary) == tree32(at_boundary) == 2**-25
    assert words((half(at_boundary[0]), f32(1.+sum32(at_boundary)))) == words((0., 1.))
    assert all(TILE*exp32(g) < 2**-24 for g in peaks)
    pv_errors = state_errors = 0
    for i in range(4096):
        peak = peaks[i % 2]
        gaps = [peak]*TILE
        if i % 8 >= 2:
            gaps = [f32(peak-rng.randrange(0, 1537)/64) for _ in gaps]
            gaps[i % TILE] = peak
        weights = list(map(exp32, gaps))
        probs = list(map(half, weights))
        value_pattern = rng.getrandbits(TILE) if i % 3 == 0 else (0 if i % 3 == 1 else -1)
        numerator = sum32(p*(huge if value_pattern >> j & 1 else -huge) for j, p in enumerate(probs))
        pv_errors += sum(bits(p) != 0 for p in probs)
        for mass in (sum32(weights), tree32(weights)):
            den = f32(1. + mass)
            assert 0 < mass < 2**-24
            state_errors += words((numerator, den, f32(numerator/den))) != words((0., 1., 0.))
    assert pv_errors == state_errors == 0
    print(f"  4096 adversarial 64-token tiles at -31 ln 2 / -21.5   {pv_errors+state_errors} mismatches")

    print("  ROCm local max     old Z         full y       skipped word    full word")
    for gap, z, expected in ((-22., 1., 0x2f995a46), (-41., 64., 0x1ee6a405)):
        # z hot unit weights with V=0, then a singleton cold tile with V=1.
        local_p = half(exp32(f32(gap-gap)))
        alpha = exp32(gap)
        den = f32(z + alpha)
        full = f32(f32(local_p*alpha)/den)
        skipped = f32(0./z)
        assert local_p == 1. and den == z and half(alpha) == 0.
        assert bits(skipped) == 0 and bits(full) == expected and 2**-126 <= full < 1.
        print(f"  {gap:14.0f} {z:9.0f} {full:14.6g}       {bits(skipped):08x}     {bits(full):08x}")


def running_rows():
    rng = Random(1101)
    cuts = (-40., -21.5, -17.33, -9.71)
    expected = {"Sharp": [0, 238, 307, 360], "Medium": [0, 71, 190, 360],
                "Diffuse": [0, 0, 0, 196]}
    print("  2048-token rows    tiles     -40 full     -21.5 full     -17.33 PV      -9.71 FTZ PV")
    for name in REGIMES:
        counts = [0]*4
        for _ in range(12):
            row = cold_row(rng, name)
            values = Random(rng.getrandbits(64))
            # All schedules start at the hot sink, so the running anchor stays zero.
            full = [(0., 0.) for _ in range(2)]
            trial = [(0., 0.) for _ in cuts]
            for t, tile in enumerate(row):
                assert (max(tile) == 0) if t == 0 else (max(tile) < 0)
                values_t = values.choices((-1., .25, -.5, 1.), k=TILE)
                ws = list(map(exp32, tile))
                mass = tree32(ws)
                pv = [sum32(half(w, ftz)*v for w, v in zip(ws, values_t)) for ftz in (False, True)]
                full = [(f32(z+mass), f32(o+v)) for (z, o), v in zip(full, pv)]
                for j, cut in enumerate(cuts):
                    z, o = trial[j]
                    skip = t != 0 and max(tile) < cut
                    counts[j] += skip
                    if skip:
                        assert z >= 1. and bits(pv[int(j == 3)]) == 0
                    if not (skip and j < 2):
                        z = f32(z + mass)
                    if not skip:
                        o = f32(o + pv[int(j == 3)])
                    trial[j] = z, o
                    assert words(trial[j]) == words(full[int(j == 3)])
            for j, (z, o) in enumerate(trial):
                ref_z, ref_o = full[int(j == 3)]
                assert bits(f32(o/z)) == bits(f32(ref_o/ref_z))
        total = 12*TILES
        assert counts == expected[name]
        assert 0 == counts[0] <= counts[1] <= counts[2] <= counts[3] < total
        print(f"  {name:13} {total:8}" + "".join(f"   {n:3} {pct(n,total):5.1f}%" for n in counts))
    print("  Full skips bypass PV and Z. PV skips still accumulate Z. All replay states matched.")


# QSAExactQuantizedRoundingSkip
def sigmoid(g):
    return f32(1./f32(1.+exp32(-g)))


def word16(fmt, x):
    if fmt == "FP16":
        return U16.unpack(F16.pack(x))[0]
    assert fmt == "BF16"
    w = bits(x)
    return (w + 0x7fff + ((w >> 16) & 1)) >> 16


def qcode(x, scale):
    return min(127, max(-127, round(f32(x/scale)))) if scale else 0


def payload(fmt, xs):
    if fmt == "SingleQ8":
        scale = f32(max(map(abs, xs))/127)
        return F32.pack(scale) + bytes(qcode(x, scale) & 255 for x in xs)
    return b"".join(U16.pack(word16(fmt, x)) for x in xs)


def same_cells(fmt, lo, hi):
    """All gated coordinates range independently over the closed FP32 box."""
    if fmt != "SingleQ8":
        return all(word16(fmt, a) == word16(fmt, b) for a, b in zip(lo, hi))
    min_peak = max(0. if a <= 0 <= b else min(abs(a), abs(b)) for a, b in zip(lo, hi))
    max_peak = max(max(abs(a), abs(b)) for a, b in zip(lo, hi))
    s = f32(min_peak/127)
    if bits(s) != bits(f32(max_peak/127)):
        return False
    if s == 0:
        return max_peak == 0
    return all(qcode(a, s) == qcode(b, s) for a, b in zip(lo, hi))


WEIGHT_UNIT = 1 << 96


@lru_cache(maxsize=None)
def weight_floor(z):
    """Enclose the ideal exp(z) between consecutive multiples of 2^-96."""
    if z == 0:
        return WEIGHT_UNIT
    with localcontext() as ctx:
        ctx.prec = 64
        w = Decimal.from_float(z).exp()
        lo = (w.next_minus()*WEIGHT_UNIT).next_minus()
        hi = (w.next_plus()*WEIGHT_UNIT).next_plus()
        n = int(lo)
        assert 0 <= n <= lo <= hi < n+1
        return n


class TileSummary(NamedTuple):
    mass: float
    pv: list[float]
    weight_units: int
    value_units: list[int]


def summarize_tile(logits, seed):
    """Local-max half PV and FP32 mass, plus an ideal dyadic enclosure."""
    rng = Random(seed)
    top = max(logits)
    w = [exp32(f32(z-top)) for z in logits]
    scale = exp32(top)
    num = [0.]*WIDTH
    weight_units = list(map(weight_floor, logits))
    value_units = [0]*WIDTH
    for weight, units in zip(w, weight_units):
        p = half(weight)/128
        # V = signed integer / 128. Its product with a half fits in FP32.
        vals = [v-128 for v in rng.randbytes(WIDTH)]
        num = round_vector([a + p*v for a, v in zip(num, vals)])
        value_units = [a+units*v for a, v in zip(value_units, vals)]
    return TileSummary(f32(tree32(w)*scale), [f32(a*scale) for a in num],
                       sum(weight_units), value_units)


def replay(tiles, omitted):
    den, num = 0., [0.]*WIDTH
    for t in range(TILES):
        if t not in omitted:
            tile = tiles[t]
            den = f32(den+tile.mass)
            num = round_vector(map(operator.add, num, tile.pv))
    return [f32(a/den) for a in num]


def real_box(tiles, omitted, caps=None):
    """Outward enclosure of RN32(real softmax), using |V| <= 1.

    Each retained token contributes at most one weight unit of uncertainty.
    With caps, include the joint omitted mass. Without caps, evaluate just
    the retained row. The factor 128 decodes the integer value coordinates.
    """
    z = 0
    err = TILE*(TILES-len(omitted))
    num = [0]*WIDTH
    for t in range(TILES):
        if t in omitted:
            if caps is not None:
                err += caps[t]
        else:
            tile = tiles[t]
            z += tile.weight_units
            num = [a+b for a, b in zip(num, tile.value_units)]
    dl, dh = 128*z, 128*(z+err)
    radius = 128*err
    assert dl > 0
    lo, hi = [], []
    for a in num:
        l, h = a-radius, a+radius
        lo.append(f32(math.nextafter(l/(dh if l >= 0 else dl), -math.inf)))
        hi.append(f32(math.nextafter(h/(dl if h >= 0 else dh), math.inf)))
    return lo, hi


def output_box(tiles, caps, omitted):
    """Enclose every subset of the omitted tiles in chronological FP32 order.

    Local weights and |V| are <= 1. The tree mass and each signed dot are
    bounded by 64 before multiplying by the positive tile scale. RN is
    monotone at each addition, division and gate multiplication.
    """
    dl = dh = 0.
    lo, hi = [0.]*WIDTH, [0.]*WIDTH
    for t, cap in enumerate(caps):
        if t in omitted:
            dh = f32(dh+cap)
            lo = round_vector([a-cap for a in lo])
            hi = round_vector([a+cap for a in hi])
        else:
            tile = tiles[t]
            dl, dh = f32(dl+tile.mass), f32(dh+tile.mass)
            lo = round_vector(map(operator.add, lo, tile.pv))
            hi = round_vector(map(operator.add, hi, tile.pv))
    assert 0 < dl <= dh
    return ([f32(a/(dh if a >= 0 else dl)) for a in lo],
            [f32(b/(dl if b >= 0 else dh)) for b in hi])


def quantized_rows():
    print("\n3  Joint rounding-cell certificates after the FP32 sigmoid gate")
    print("  Each skipped tile must pass both ideal-softmax and native FP16-PV/FP32 enclosures.")
    assert payload("SingleQ8", [-1., 0., 1.]) == F32.pack(f32(1/127)) + bytes((129, 0, 127))
    a, b = [1., 0.], [adjacent(1., True), 0.]
    pa, pb = payload("SingleQ8", a), payload("SingleQ8", b)
    assert pa[4:] == pb[4:] and pa[:4] != pb[:4] and not same_cells("SingleQ8", a, b)
    gate = sigmoid(f32(math.log(3)))
    assert bits(gate) == 0x3f400001 and sigmoid(40.) == 1.
    for fmt, midpoint in (("SingleQ8", 1.5), ("BF16", 1.+2**-8), ("FP16", 1.+2**-11)):
        # A second channel with gate 1 fixes the Q8 scale at exactly 1.
        lo, hi = [adjacent(midpoint, False), 127.], [adjacent(midpoint, True), 127.]
        assert not same_cells(fmt, lo, hi)
        assert same_cells(fmt, [f32(lo[0]*gate), lo[1]], [f32(hi[0]*gate), hi[1]])
    for fmt, step in (("BF16", 2**-9), ("FP16", 2**-12)):
        assert word16(fmt, 1.) == word16(fmt, 1.+1.5*step) != word16(fmt, 1.+3*step)
        assert not same_cells(fmt, [-0.], [0.])
    print("  Regime    format     skipped/all tiles     single/joint replays   differing/checked bits")
    rng = Random(606)
    expected_skips = {"Sharp": (63, 74, 62), "Medium": (22, 31, 26), "Diffuse": (0, 0, 0)}
    total_bits = 0
    for name in REGIMES:
        totals = {fmt: [0, 0, 0, 0] for fmt in FORMATS}
        rows = 3
        for _ in range(rows):
            zs = cold_row(rng, name)
            gs = [f32(rng.uniform(-5., 5.)) for _ in range(WIDTH)]
            gates = list(map(sigmoid, gs))
            assert all(0. < g < 1. for g in gates)
            seeds = [rng.getrandbits(64) for _ in zs]
            caps = [f32(TILE*exp32(max(z))) for z in zs]
            real_caps = [TILE*(weight_floor(max(z))+1) for z in zs]
            cold = sorted(range(1, TILES-1), key=lambda t: max(zs[t]), reverse=True)
            tiles = {}

            def gated(xs):
                return [f32(y*g) for y, g in zip(xs, gates)]

            def materialize(t):
                if t not in tiles:
                    tiles[t] = summarize_tile(zs[t], seeds[t])

            @lru_cache(maxsize=None)
            def bounds(count):
                missing = frozenset(cold[count:])
                for t in range(TILES):
                    if t not in missing:
                        materialize(t)
                boxes = output_box(tiles, caps, missing), real_box(tiles, missing, real_caps)
                return [(gated(lo), gated(hi)) for lo, hi in boxes]

            def certifies(fmt, count):
                return all(same_cells(fmt, lo, hi) for lo, hi in bounds(count))

            def outputs(data, missing):
                real_lo, real_hi = real_box(data, missing)
                assert words(real_lo) == words(real_hi)
                return gated(replay(data, missing)), gated(real_lo)

            chosen = {}
            for fmt in FORMATS:
                # Retaining another known tile can only narrow this enclosure.
                left, right = 0, len(cold)
                while left < right:
                    mid = (left+right)//2
                    if certifies(fmt, mid):
                        right = mid
                    else:
                        left = mid+1
                assert certifies(fmt, left)
                assert left == 0 or not certifies(fmt, left-1)
                chosen[fmt] = frozenset(cold[left:])
            # Independent full shadow. Caps and gates alone described omitted data
            # in each certificate, even if another format evaluated those tiles.
            truth = [summarize_tile(z, seed) for z, seed in zip(zs, seeds)]
            reference = outputs(truth, ())
            singles = {}
            for fmt, omitted in chosen.items():
                gold = [payload(fmt, xs) for xs in reference]
                size = WIDTH+4 if fmt == "SingleQ8" else 2*WIDTH
                assert all(len(p) == size for p in gold)
                joint = outputs(tiles, omitted)
                for (lo, hi), xs, ys in zip(bounds(len(cold)-len(omitted)), joint, reference):
                    assert all(l <= x <= h and l <= y <= h for l, h, x, y in zip(lo, hi, xs, ys))
                ct = totals[fmt]
                ct[0] += len(omitted)
                ct[1] += 1
                for t in sorted(omitted):
                    if t not in singles:
                        singles[t] = outputs(truth, (t,))
                for result in [joint] + [singles[t] for t in sorted(omitted)]:
                    for xs, expected in zip(result, gold):
                        got = payload(fmt, xs)
                        ct[2] += bitdiff(got, expected)
                        ct[3] += 8*len(got)
                        assert got == expected
            bounds.cache_clear()
        assert tuple(totals[fmt][0] for fmt in FORMATS) == expected_skips[name]
        for fmt, (skips, joints, delta, checked) in totals.items():
            assert joints == rows and delta == 0 and skips <= rows*(TILES-2)
            assert checked == 2*(skips+joints)*8*(WIDTH+4 if fmt == "SingleQ8" else 2*WIDTH)
            total_bits += checked
            print(f"  {name:8}  {fmt:8}   {skips:2}/{rows*TILES} ({pct(skips,rows*TILES):6.2f}%)"
                  f"          {skips:2}/{joints}              {delta}/{checked:,}")
    assert total_bits == 2_119_552
    print(f"  Complete payloads, including SingleQ8 scale words: 0/{total_bits:,} differing bits")


# QSAExactLazyRescaleAndPrefixShare
def polynomial(pairs):
    """Exact mass and numerator coefficients by integer logit (units 1/32)."""
    result = {}
    for key, vec in pairs:
        if key not in result:
            result[key] = [0]*(1+len(vec))
        coeff = result[key]
        coeff[0] += 1
        for j, v in enumerate(vec, 1):
            coeff[j] += v
    return result


def shift_add(dest, src, shift):
    for k, coeff in src.items():
        power = k+shift
        if power in dest:
            dest[power] = [a+b for a, b in zip(dest[power], coeff)]
        else:
            dest[power] = coeff.copy()


def lazy_anchors():
    print("\n4  Lazy-anchor rescaling, ordered sharing, Cascade and key fibres")
    print("  Order        slack     rescales / T-1    FP64 max |error|   FP32 words vs ascending")
    rng = Random(202)
    d = 12
    row = []
    for t in range(TILES):
        top = 40*t + rng.randrange(-4, 5)
        keys = [top] + [top-rng.randrange(256) for _ in range(TILE-1)]
        row.append([(k, rng.choices((-2, -1, 1, 2), k=d)) for k in keys])
    tops = [max(k for k, v in tile) for tile in row]
    maximum = max(tops)
    flat = [p for tile in row for p in tile]
    exact = polynomial((k-maximum, v) for k, v in flat)
    weights = [math.exp((k-maximum)/32) for k, _ in flat]
    denom = math.fsum(weights)
    ref = [math.fsum(w*v[j] for w, (_, v) in zip(weights, flat))/denom for j in range(d)]

    def evaluate(order, tau, unconditional=False):
        anchor = tops[order[0]]
        poly = {}
        den32, den64 = 0., 0.
        num32, num64 = [0.]*d, [0.]*d
        count = 0
        for step, t in enumerate(order):
            top = tops[t]
            if step and (unconditional or (top-anchor)/32 > tau):
                new = max(top, anchor)
                shifted = {}
                shift_add(shifted, poly, anchor-new)
                poly = shifted
                arg = (anchor-new)/32
                a, b = exp32(arg), math.exp(arg)
                den32, den64 = f32(den32*a), den64*b
                num32, num64 = [f32(x*a) for x in num32], [y*b for y in num64]
                anchor = new
                count += 1
            shift_add(poly, polynomial((k-anchor, v) for k, v in row[t]), 0)
            for k, v in row[t]:
                arg = (k-anchor)/32
                w, w64 = exp32(arg), math.exp(arg)
                den32, den64 = f32(den32+w), den64+w64
                num32 = [f32(a+w*b) for a, b in zip(num32, v)]
                num64 = [a+w64*b for a, b in zip(num64, v)]
        aligned = {}
        shift_add(aligned, poly, anchor-maximum)
        assert aligned == exact
        out = words(f32(x/den32) for x in num32)
        err = max(abs(x/den64-gold) for x, gold in zip(num64, ref))
        assert err < 5e-14
        return out, count, err

    asc = list(range(TILES))
    first = [0, TILES-1, *range(1, TILES-1)]
    baseline, eager, _ = evaluate(asc, 0., True)
    assert eager == TILES-1
    for label, order in (("ascending", asc), ("sink+local", first)):
        for name, tau in (("8 ln 2", 8*LN2), ("8", 8.)):
            out, count, err = evaluate(order, tau)
            delta = sum(a != b for a, b in zip(out, baseline))
            expected = (6 if name == "8 ln 2" else 4) if order == asc else 1
            assert count == expected < eager and 0 < delta <= d
            print(f"  {label:10}  {name:6}      {count:2} / {eager}           {err:9.2e}         {delta:2}/{d}")

    # Test equality in the actual recurrence, including cancellation in PV.
    ties = [[(0, [1, -1]), (-32, [-1, 2])], [(0, [-2, 1]), (-64, [2, -2])]]
    def tie_program(elide):
        z, num, m = 0., [0., 0.], None
        trace = []
        calls = 0
        for tile in ties:
            new = max(k for k, v in tile)
            if m is not None and not (elide and new == m):
                s = exp32((m-new)/32)
                z, num = f32(s*z), [f32(s*x) for x in num]
                calls += 1
            m = new
            for k, vec in tile:
                w = exp32((k-m)/32)
                z, num = f32(z+w), [f32(a+w*b) for a, b in zip(num, vec)]
            trace.extend(words((z, *num, *(f32(x/z) for x in num))))
        return trace, calls
    before, n = tie_program(False)
    after, kept = tie_program(True)
    assert before == after and (n, kept) == (1, 0)
    print("  Equal-max rescale elision   1 -> 0 calls, 0 differing state/output bits")


def kv_record(rng):
    return (tuple(rng.randrange(-8, 8) for _ in range(8)),
            tuple(rng.choice((-2, -1, 1, 2)) for _ in range(4)))


def online_step(state, k, vec):
    if state is None:
        return k, 1., list(map(float, vec))
    m, z, num = state
    new = max(m, k)
    alpha, w = exp32((m-new)/32), exp32((k-new)/32)
    return (new, f32(f32(z*alpha)+w),
            [f32(f32(a*alpha)+w*b) for a, b in zip(num, vec)])


def scan_kv(query, rows, state=None):
    for key, vec in rows:
        state = online_step(state, dot(query, key), vec)
    return state


def normalized(state):
    _, z, num = state
    return words(f32(x/z) for x in num)


def cascade(left, right):
    m = max(left[0], right[0])
    a, b = exp32((left[0]-m)/32), exp32((right[0]-m)/32)
    return (m, f32(f32(left[1]*a)+f32(right[1]*b)),
            [f32(f32(x*a)+f32(y*b)) for x, y in zip(left[2], right[2])])


def prefix_sharing():
    rng = Random(404)
    n = 160
    fractions = (50, 65, 75, 85, 90, 95)
    ordered_diff = cascade_diff = checked = 0
    print("  Shared-prefix logical KV load reduction (%)")
    print("  Branches   " + "".join(f"{f:8}%" for f in fractions))
    for batch in (2, 4, 8, 16, 32):
        rates = []
        for frac in fractions:
            p = n*frac//100
            prefix = [kv_record(rng) for _ in range(p)]
            qs = [kv_record(rng)[0] for _ in range(batch)]
            assert len(set(qs)) == batch
            states = [None]*batch
            loads = 0
            for key, vec in prefix:
                loads += 1
                states = [online_step(st, dot(q, key), vec) for q, st in zip(qs, states)]
            for q, left in zip(qs, states):
                tail = [kv_record(rng) for _ in range(n-p)]
                whole = prefix+tail
                ref = scan_kv(q, whole)
                got = scan_kv(q, tail, left)
                loads += len(tail)
                assert got[0] == ref[0] and words((got[1], *got[2])) == words((ref[1], *ref[2]))
                gold = normalized(ref)
                ordered_diff += sum(a != b for a, b in zip(gold, normalized(got)))

                # Each term is exp((k-anchor)/32) times an integer vector.
                pairs = [(dot(q, key), v) for key, v in whole]
                right = scan_kv(q, tail)
                merged = {}
                for block, anchor in ((pairs[:p], left[0]), (pairs[p:], right[0])):
                    poly = polynomial((k-anchor, v) for k, v in block)
                    shift_add(merged, poly, anchor-ref[0])
                assert merged == polynomial((k-ref[0], v) for k, v in pairs)
                split = normalized(cascade(left, right))
                cascade_diff += sum(a != b for a, b in zip(split, gold))
                checked += len(gold)
            assert loads == p+batch*(n-p)
            saved = batch*n-loads
            assert saved == (batch-1)*p
            rates.append(pct(saved, batch*n))
        print(f"  {batch:8}   " + "".join(f"{v:9.3f}" for v in rates))
        if batch == 2:
            assert rates[0] == 25.
        if batch == 32:
            assert rates[-1] == 92.03125
    assert ordered_diff == 0 < cascade_diff < checked
    print(f"  Ordered prefix {ordered_diff}/{checked} differing FP32 words. Cascade:"
          f" exact real coefficients, {cascade_diff}/{checked} differing FP32 words.")


def key_fibres():
    rng = Random(405)
    print("  Full decoded keys      distinct/N    QK/exp savings     differing FP32 words")
    for repeated in (True, False):
        templates = [kv_record(rng)[0] for _ in range(40)]
        keys = [templates[i % 40] for i in range(160)] if repeated else [kv_record(rng)[0] for _ in range(160)]
        vals = [kv_record(rng)[1] for _ in keys]
        distinct = len(set(keys))
        assert distinct == (40 if repeated else 160)
        diff = checked = 0
        for _ in range(8):
            q = kv_record(rng)[0]

            def fold(reuse):
                dots, weights = {}, {}
                qk_calls = exp_calls = 0
                scores = []
                for k in keys:
                    if not reuse or k not in dots:
                        dots[k] = dot(q, k)
                        qk_calls += 1
                    scores.append(dots[k])
                anchor = max(scores)
                z, num = 0., [0.]*4
                for k, s, v in zip(keys, scores, vals):
                    if not reuse or k not in weights:
                        weights[k] = exp32((s-anchor)/32)
                        exp_calls += 1
                    w = weights[k]
                    z = f32(z+w)
                    num = [f32(a+w*b) for a, b in zip(num, v)]
                return (words((z, *num, *(f32(x/z) for x in num))), qk_calls, exp_calls)

            ref, dots, exps = fold(False)
            got, cached_dots, cached_exps = fold(True)
            assert dots == exps == len(keys) and cached_dots == cached_exps == distinct
            diff += sum(a != b for a, b in zip(ref, got))
            checked += len(ref)
        savings = pct(len(keys)-distinct, len(keys))
        assert diff == 0 and savings == (75. if repeated else 0.)
        label = "repeated 4-bit" if repeated else "independent 4-bit"
        print(f"  {label:20}   {distinct:3}/160         {savings:4.0f}%                  {diff}/{checked}")


def unit_vector(rng):
    x = [rng.gauss(0., 1.) for _ in range(128)]
    norm = math.sqrt(dot(x, x))
    return [v/norm for v in x]


def rotary_grid(x, pos, scale=1.):
    norm = math.sqrt(dot(x, x))
    x = x.copy()
    for j in range(32):
        angle = pos*10**(-7*j/32)
        c, s = math.cos(angle), math.sin(angle)
        a, b = x[j], x[j+32]
        x[j], x[j+32] = c*a-s*b, s*a+c*b
    return [round(v*scale*1024/norm) for v in x]


def early_exit():
    print("\n5  Four-head and query-sorted slab early exit (seeded top-512)")
    print("  Keys         head exits      saved head dots    slab dot FMAs saved    norm FMAs    net FMA change")
    rng = Random(303)
    n, seed, d = 3072, 1024, 128
    for family in ("spherical", "clustered"):
        topic = unit_vector(rng)
        queries = []
        for scale in (1.18, 1.05, .95, .82):
            x = unit_vector(rng)
            if family == "clustered":
                x = [a+.55*b for a, b in zip(x, topic)]
            queries.append(rotary_grid(x, 4*n, scale))
        queries.sort(key=lambda q: -dot(q, q))
        # Largest possible remaining sum of positive dots is bounded by
        # ||k|| times the largest subset-sum norm of the remaining queries.
        suffix_sq = []
        for start in range(4):
            norms = []
            for mask in range(1 << (4-start)):
                u = [sum(queries[start+h][j] for h in range(4-start) if mask & (1 << h))
                     for j in range(d)]
                norms.append(dot(u, u))
            suffix_sq.append(max(norms))
        orders = [sorted(range(d), key=lambda j: -abs(q[j])) for q in queries]
        slabs = [[order[j:j+32] for j in range(0, d, 32)] for order in orders]
        tailq = [[sum(q[j]**2 for j in order[e:]) for e in (32, 64, 96)]
                 for q, order in zip(queries, orders)]
        heaps = [[], []]
        scores = []
        head_exits = saved_heads = saved_fma = norm_work = 0
        slab_dot_work = seed*4*d
        max_key_sq = 0
        for i in range(n):
            x = unit_vector(rng)
            if family == "clustered":
                if i % 16 == 0:
                    center = unit_vector(rng)
                    strength = rng.choice((0., .15, .35, .65))
                x = [.72*a+b+strength*c for a, b, c in zip(x, center, topic)]
            k = rotary_grid(x, 4*i)
            kn = dot(k, k)
            max_key_sq = max(max_key_sq, kn)
            gold = sum(max(0, dot(q, k)) for q in queries)
            scores.append((gold, -i))
            for method, winners in enumerate(heaps):
                rejected = False
                if i < seed:
                    score = gold
                elif method == 0:
                    score = 0
                    for h, q in enumerate(queries):
                        score += max(0, dot(q, k))
                        if h < 3 and score+math.isqrt(kn*suffix_sq[h+1]) < winners[0][0]:
                            head_exits += 1
                            saved_heads += 3-h
                            rejected = True
                            break
                else:
                    partial, remaining, live = [0]*4, [kn]*4, list(range(4))
                    for step in range(4):
                        left = d-32*(step+1)
                        active = []
                        joint = 0
                        for h in live:
                            block = slabs[h][step]
                            partial[h] += sum(queries[h][j]*k[j] for j in block)
                            slab_dot_work += len(block)
                            if left:
                                remaining[h] -= sum(k[j]*k[j] for j in block)
                                norm_work += len(block)
                                upper = partial[h]+math.isqrt(remaining[h]*tailq[h][step])
                                if upper <= 0:
                                    saved_fma += left
                                    partial[h] = 0
                                else:
                                    active.append(h)
                                    joint += upper
                        if left and joint < winners[0][0]:
                            saved_fma += left*len(active)
                            rejected = True
                            break
                        live = active
                    score = sum(max(0, v) for v in partial)
                if rejected:
                    assert gold < winners[0][0]
                    continue
                assert score == gold
                item = score, -i
                if len(winners) < TOP:
                    heapq.heappush(winners, item)
                elif item > winners[0]:
                    heapq.heapreplace(winners, item)
        # Absolute product sums also bound every reordered partial sum. The
        # 1/1024 grid and this cap give exact FP32 dots and head-score sums.
        assert sum(math.isqrt(dot(q, q)*max_key_sq)+1 for q in queries) < 2**24
        expected = heapq.nlargest(TOP, scores)
        assert all(sorted(h, reverse=True) == expected for h in heaps)
        assert head_exits*100 < n-seed and saved_heads*100 < 4*n
        base = n*4*d
        assert slab_dot_work+saved_fma == base
        extra = norm_work-saved_fma
        assert 0 < saved_fma < norm_work and extra > 0
        # Full-key norms are granted to both methods. Only the incremental,
        # query-ordered slab energies are charged against the saved dot FMAs.
        print(f"  {family:10}  {head_exits:3}/{n-seed}       {saved_heads:4}/{4*n} ({pct(saved_heads,4*n):4.2f}%)"
              f"       {saved_fma:7,}         {norm_work:7,}    +{pct(extra,base):5.2f}%")


def main():
    if not __debug__:
        raise SystemExit("Run without -O so that all verification assertions execute.")
    dead_work()
    sharded_topk()
    cooperative_gqa()
    ieee_boundaries()
    running_rows()
    quantized_rows()
    lazy_anchors()
    prefix_sharing()
    key_fibres()
    early_exit()
    print("\nPASS  All numerical witnesses, counterexamples and replay assertions passed.")


if __name__ == "__main__":
    main()
