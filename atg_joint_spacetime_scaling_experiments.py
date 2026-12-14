#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under Apache 2.0 license as described in the file LICENSE.
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/Llaminar/ml-research
"""Exact, deterministic checks for ATGJointSpacetimeScaling. Python 3.10+."""

from dataclasses import dataclass, replace
from fractions import Fraction as Q
from itertools import product

DENSE = ("gd", "material", "stream", "checkpoint")
MODES = (*DENSE, "leg")
TARGETS = (100, 1000, 10000)
WIDTHS = ((768, 12, 16, 24), (2048, 24, 32, 32), (4096, 48, 32, 64), (8192, 80, 64, 64))
LENGTHS = (4096, 32768, 131072, 1048576)


def check_geometry() -> None:
    for n in range(257):
        assert sum(2 * n - 1 - 2 * i for i in range(n)) == n**2
        assert sum(2 * (n - i) for i in range(n)) == n * (n + 1)
        assert sum(range(n)) == n * (n - 1) // 2
        assert sum(min(i, n - i) for i in range(n)) == n**2 // 4
    edges = span = 0
    for p in range(1, 15):
        n = 2**p
        edges += n - 1
        span = 2 * span + n - 1
        # Generate actual directed edges and execute the prefix sum on each stage.
        values = list(range(1, n + 1))
        levels = [(2, 2**j) for j in range(p)] + [(3, 2**j) for j in reversed(range(p - 1))]
        assert len(levels) == 2 * p - 1
        count = distance = 0
        for start, stride in levels:
            last = -1
            for dst in range(start * stride - 1, n, 2 * stride):
                src = dst - stride
                assert last < src < dst
                last = dst
                values[dst] += values[src]
                count += 1
                distance += dst - src
        assert values == [i * (i + 1) // 2 for i in range(1, n + 1)]
        assert count == edges == 2 * n - 2 - p
        assert distance == span == n * (p - 1) + 1
        assert span == (n - 1) * (p - 1) + p
        if p >= 2:
            assert span - (n - 1) == n * (p - 2) + 2 > 0


def block(k: int) -> tuple[int, int]:
    return (2 * k**3 + 2 * k**2 + 3,
            k**2 * (2 * k + 4) + k + k * (k + 1) // 2 + (k - 1) * k * (k + 1) // 3)


def check_blocks() -> None:
    for k in range(1, 81):
        solve, refresh = block(k)
        # Two triangular solves with k right-hand sides, followed by normalization.
        assert solve == 2 * k * sum(2 * i + 1 for i in range(k)) + 2 * k**2 + 3
        chol = sum(2 * j + 1 for i in range(k) for j in range(i + 1))
        assert refresh == (2 * k + 4) * k**2 + k + chol
        assert k**3 <= solve <= 7 * k**3 and refresh <= 12 * k**3


@dataclass(frozen=True)
class Shape:
    n: int
    d: int
    depth: int
    a: int
    b: int
    hits: int
    heads: int
    ff: int
    batch: int = 1
    vocab: int = 32768
    chunk: int = 128
    buckets: int = 128


def grid(n: int, d: int, depth: int, a: int, b: int) -> Shape:
    return Shape(n, d, depth, a, b, n - min(32768, n // 2), d // 64, 4 * d)


@dataclass(frozen=True)
class Ledger:
    parts: tuple[int, int, int, int, int]  # forward, replay, reverse, head, normal update
    refresh: int
    params: int
    state: int
    cache: int
    peak: int
    fold: int

    @property
    def cost(self) -> int:
        return sum(self.parts)

    def run(self, steps: int, tau: int = 4) -> int:
        assert steps >= 0 and tau > 0
        return steps * self.cost + ((steps + tau - 1) // tau) * self.refresh


def ledger(x: Shape, mode: str) -> Ledger:
    n, d, depth, a, b = x.n, x.d, x.depth, x.a, x.b
    m, v, f, heads = n * x.batch, x.vocab, x.ff, x.heads
    p, t, h = n.bit_length() - 1, m * d, d // 2
    assert mode in MODES and n == 2**p and d == 2 * a * b and d % heads == 0
    assert 0 <= x.hits <= m and min(depth, m, x.chunk, a, b) > 0
    chunks = 1 + (m - 1) // x.chunk
    lm = (6 * m + chunks) * v * d + m * (6 * v + 10 + 9 * d) + 2
    head_live = 3 * t + m + min(m, x.chunk) * v
    extra = refresh = factors = 0
    if mode in DENSE:
        streamed = mode in ("stream", "checkpoint")
        edges = x.batch * heads * n * (n + 1) // 2
        dk = d // heads
        weights = 2 * d * (2 * d + f)
        params = depth * (weights + heads * x.buckets) + 2 * v * d
        forward = m * (2 * weights + 8 * d + 8 + f + heads) + edges * (4 * dk + 6)
        backward = m * (4 * weights + 14 * d + 2 + 3 * f) + edges * (8 * dk + 6)
        if streamed:
            backward += edges * (2 * dk + 5)
        replay = forward if mode == "checkpoint" else 0
        tape = 6 * t + m * (f + 2) + (2 * m * heads if streamed else edges)
        scratch = max(2 * t + m * f, 4 * t + (1 + streamed) * n - m * (f + 1))
        if replay:
            cache = max(depth * t + head_live, (depth - 1) * t + tape + max(scratch, 3 * t))
            fold = depth**2 * t
        else:
            cache = depth * tape + max(scratch, head_live)
            fold = depth**2 * tape
    else:
        c = h // 2
        s = h - c
        hits, plan, table = (x.hits, m, v) if c else (0, 0, 0)
        links = x.batch * (2 * n - 2 - p)
        weights = d * (a + b)
        params = depth * (weights + 2 * s + 2 * table) + 2 * v * d
        forward = m * (2 * weights + 5 * h) + s * (p + 2 + m + 2 * links) + hits * (4 + c)
        replay = forward
        backward = (m * (4 * weights + 5 * h) + s * (2 * links + 6 * m - 2 * x.batch + 3)
                    + hits * (4 * c + 5))
        cache = plan + max(table, head_live, 4 * t + p * s + plan)
        fold = t
        factors = 2 * depth * weights
        extra, refresh = (2 * depth * (a * u + b * w) for u, w in zip(block(b), block(a)))
    state = 0 if mode == "gd" else 2 * params + factors
    update = 2 * params if mode == "gd" else 15 * params + 8 + extra
    parts = depth * forward, depth * replay, depth * backward, lm, update
    return Ledger(parts, refresh, params, state, cache, 2 * (params + m) + state + cache, fold)


def check_schedules(x: Shape) -> tuple[Ledger, ...]:
    rows = tuple(ledger(x, mode) for mode in MODES)
    gd, adam, stream, ck, leg = rows
    n, d, depth = x.n, x.d, x.depth
    m = n * x.batch
    edges = m * x.heads * (n + 1) // 2
    assert all(min(r.cost, r.peak, r.fold) > 0 for r in rows)
    assert leg.refresh > 0 and all(r.refresh == 0 for r in rows[:-1])
    assert gd.params == adam.params == stream.params == ck.params
    assert gd.state == 0 and adam.state == stream.state == ck.state == 2 * adam.params
    assert adam.cost - gd.cost == 13 * gd.params + 8
    assert adam.peak - gd.peak == 2 * gd.params
    assert stream.cost - adam.cost == depth * edges * (2 * (d // x.heads) + 5)
    assert ck.cost == stream.cost + stream.parts[0]
    if x.ff >= 2 * d and edges >= 2 * m * x.heads:
        assert stream.peak <= adam.peak
    base = m * (6 * d + x.ff + 2)
    assert gd.fold == adam.fold == depth**2 * (base + edges)
    assert stream.fold == depth**2 * (base + 2 * m * x.heads)
    assert ck.fold == depth**2 * leg.fold and leg.fold == m * d
    empty = ledger(replace(x, hits=0), "leg")
    assert leg.cost - empty.cost == (depth * x.hits * (13 + 6 * (d // 4)) if d >= 4 else 0)
    assert (leg.peak, leg.fold, leg.refresh) == (empty.peak, empty.fold, empty.refresh)
    return rows


def check_small_ledgers() -> None:
    x = Shape(64, 16, 4, 2, 4, 36, 2, 32, vocab=16, chunk=16, buckets=4)
    gd, adam, _, _, leg = check_schedules(x)
    # Instrumented toy counts from the report, including the non-refresh step at K = 33.
    assert gd.parts == (1724416, 0, 3344384, 115330, 17472)
    assert (gd.cost, gd.params, gd.cache, gd.peak, gd.fold) == (5201602, 8736, 54016, 71616, 199680)
    assert (adam.cost, adam.state, adam.peak) == (5315178, 17472, 89088)
    assert leg.parts == (65536, 65536, 121568, 115330, 19320)
    assert (leg.params, leg.state, leg.cache, leg.peak, leg.fold) == (1056, 2880, 4248, 9368, 1024)
    assert (leg.refresh, leg.run(1), leg.run(4)) == (4864, 392154, 4 * 388506)
    assert ledger(replace(x, hits=33), "leg").cost == 386846
    for p, batch, chunk in product(range(1, 8), (1, 3), (1, 7, 128)):
        y = replace(x, n=2**p, hits=2**p - 1, batch=batch, chunk=chunk)
        for row in check_schedules(y):
            for tau in (1, 3, 4, 7):
                total = 0
                for step in range(3 * tau + 1):
                    assert total == row.run(step, tau)
                    if step % tau == 0:
                        assert total == (step // tau) * (tau * row.cost + row.refresh)
                    total += row.cost + (step % tau == 0) * row.refresh
    check_schedules(Shape(8, 2, 1, 1, 1, 4, 1, 8))


# Exact fixtures from the independent Chord v2 ledger, indexed by (N, d).
# Chord (normal, refresh, peak), then (cost, peak) in DENSE order.
REFERENCE = {
    (4096, 768): ((633482660426, 19571712, 220350464),
        (3651612946434, 1875292160), (3653371648010, 2145861632),
        (3814069491722, 938786816), (4826870831114, 626188288)),
    (4096, 2048): ((1760334566410, 249151488, 595712000),
        (36375787380738, 11192377344), (36393236963338, 13876928512),
        (37250292129802, 7439196160), (48836650868746, 5696536576)),
    (4096, 4096): ((3939339717642, 2434203648, 1267101696),
        (260954133274626, 53795233792), (261083255840778, 73660243968),
        (264511476506634, 47909314560), (350439328489482, 40787525632)),
    (4096, 8192): ((9411407089674, 12906004480, 2807341056),
        (1657153334714370, 242891235328), (1657997849698314, 372816617472),
        (1669425251917834, 286980186112), (2219734213238794, 263039500288)),
    (32768, 768): ((5062343024202, 19571712, 307499840),
        (81974682816514, 80754085888), (81976441518090, 81024655360),
        (92258907011082, 3722321920), (118084500273162, 1221533696)),
    (32768, 2048): ((14066636829706, 249151488, 830709248),
        (572393764421634, 431524413440), (572411214004234, 434208964608),
        (627251029966858, 21929852928), (814465540128778, 7988576256)),
    (32768, 4096): ((31469870623754, 2434203648, 1736981504),
        (3213119040061442, 1734415810560), (3213248162627594, 1754280820736),
        (3432607426478090, 105164374016), (4498124803342346, 48190062592)),
    (32768, 8192): ((75149216673802, 12906004480, 3746985984),
        (17008400629825538, 5844015579136), (17009245144809482, 5973940961280),
        (17740442690977802, 476886138880), (23403229584883722, 285360652288)),
    (131072, 768): ((20247465301578, 19571712, 609883328),
        (1051514009587714, 1249917571072), (1051515768289290, 1250188140544),
        (1216031450740746, 13265870848), (1562394613004298, 3262717952)),
    (131072, 2048): ((56262099710986, 249151488, 1636409856),
        (6148852817526786, 6665846325248), (6148870267109386, 6668530876416),
        (7026287240183818, 71612104704), (9071469489979402, 15846998016)),
    (131072, 4096): ((125869948054538, 2434203648, 3347989504),
        (28289559819190274, 26669277511680), (28289688941756426, 26689142521856),
        (31799356834054154, 301467435008), (41246723178102794, 73570189312)),
    (131072, 8192): ((300568244154378, 12906004480, 6968608768),
        (119490356923072514, 88956983836672), (119491201438056458, 89086909218816),
        (131190094412382218, 1127992262656), (171125564776644618, 361890316288)),
    (1048576, 768): ((161977411152458, 19571712, 3432126208),
        (62442111571628034, 79266679132160), (62442113330329610, 79266949701632),
        (72971046719076362, 102338994176), (93890490945255434, 22313771008)),
    (1048576, 2048): ((450097742705674, 249151488, 9156274176),
        (337350811155890178, 422743885676544), (337350828605472778, 422746570227712),
        (393505140012122122, 535313121280), (506658805626863626, 89192267776)),
    (1048576, 4096): ((1006982533065738, 2434203648, 18384048128),
        (1378956369128587266, 1690958792753152), (1378956498251153418, 1690978657763328),
        (1603573743877750794, 2133629337600), (2066321505095647242, 310451372032)),
    (1048576, 8192): ((2404629660463114, 12906004480, 37037056000),
        (4798055378007359490, 5636558485454848), (4798056222522343434, 5636688410836992),
        (5546780374611001354, 7204982751232), (7156826905743458314, 1076167180288)),
}

# Numbers of milestones passed by GD, material, stream, checkpoint in grid order.
# The second row of scenarios uses the report's hypothetical loss-only step factors.
EQUAL = "0000 0000 0000 0110 0000 0000 1100 1110 0000 1100 1100 1110 1100 1100 2210 2210".split()
SENSITIVITY = "0000 0000 0000 0110 0000 1100 1100 2110 1100 1100 2100 2210 2200 2200 2210 3210".split()

# Published link ratios in hundredths, for 8, 64 and 512 shards respectively.
SEQ = [(1399, 1574, 1596), (1400, 1575, 1597), (1867, 2100, 2129), (12800, 13006, 13187)]
COMPLETE = [
    (346, 348, 349), (1024, 1040, 1041), (2956, 3033, 3042), (7548, 7821, 7852),
    (701, 733, 736), (1206, 1285, 1295), (1998, 2167, 2188), (3320, 3637, 3676),
    (1310, 1412, 1424), (1676, 1837, 1856), (2057, 2280, 2307), (2574, 2866, 2902),
    (8825, 8922, 9006), (10572, 10710, 10830), (11788, 11958, 12105), (12623, 12812, 12977),
]
FOLD_TENTHS = [
    (60495, 14449, 1440), (241971, 57786, 5760), (967871, 231131, 23040), (2688516, 642016, 64000),
    (383055, 14449, 1440), (1532211, 57786, 5760), (6128831, 231131, 23040), (17024516, 642016, 64000),
    (1488975, 14449, 1440), (5955891, 57786, 5760), (23823551, 231131, 23040), (66176516, 642016, 64000),
    (11810895, 14449, 1440), (47243571, 57786, 5760), (188974271, 231131, 23040), (524928516, 642016, 64000),
]


def followers(n: int, cycle: int, cut: int) -> int:
    return max(0, min(n, cut + cycle - 1) - max(cycle, cut))


def check_followers() -> None:
    for n in range(4, 65):
        for cycle in range(2, n // 2 + 1):
            last: dict[int, int] = {}
            pairs = []
            for t in range(n):
                token = t % cycle
                if token in last and last[token] + 1 < t:
                    pairs.append((last[token] + 1, t))
                last[token] = t
            assert len(pairs) == n - cycle
            for cut in range(1, n):
                assert followers(n, cycle, cut) == sum(src < cut <= dst for src, dst in pairs)


def communication(x: Shape, shards: int, pd: int, pa: int) -> tuple[Q, Q]:
    n, d, depth = x.n, x.d, x.depth
    assert n % shards == d % 4 == 0 and shards > 1
    w = n // shards
    cuts = range(w, n, w)
    cycle = min(x.vocab, n // 2)
    req = sum(1 + followers(n, cycle, j) for j in cuts)
    dense = 6 * d * depth * sum(cuts)
    chord = 3 * depth * (d // 4) * req
    setup = 4 * w * sum(range(shards))
    assert 2 * sum(cuts) == n * (shards - 1)
    assert setup == 2 * n * (shards - 1)
    assert dense * req == 4 * n * (shards - 1) * chord
    if cycle <= w:
        assert req == (shards - 1) * cycle and Q(dense, chord) == Q(4 * n, cycle)
    full_d = dense + 2 * (shards - 1) * pd
    full_a = chord + setup + 2 * (shards - 1) * pa
    assert full_d == (shards - 1) * (3 * d * depth * n + 2 * pd)
    assert full_a == 3 * depth * (d // 4) * req + 2 * (shards - 1) * (n + pa)
    return Q(dense, chord), Q(full_d, full_a)


def train_ratio(cd: Q, ca: Q, td: int | None, ta: int | None) -> Q | None:
    if not td or not ta:
        return None
    return cd / ca * Q(td, ta)


def check_hitting_times() -> None:
    for cd, ca, md, ma in product((1, 3, 9), repeat=4):
        for td, ta in product((None, 0, 1, 4, 9), repeat=2):
            ratio = train_ratio(Q(cd), Q(ca), td, ta)
            if not td or not ta:
                assert ratio is None
                continue
            assert ratio is not None
            for z in (0, 1, 2, 3, Q(3, 4), Q(5, 2)):
                passes = z * ma <= md and z * ca * ta <= cd * td
                assert (z <= min(Q(md, ma), ratio)) == passes
                if isinstance(z, int):
                    assert (z <= min(md // ma, cd * td // (ca * ta))) == passes
            for cap in range(td):
                lower = Q(cd * (cap + 1), ca * ta)
                assert Q(cd * cap, ca * ta) < lower <= ratio
                assert (lower == ratio) == (td == cap + 1)
    for rho, error in product((Q(0), Q(1, 2), Q(9, 10)), (Q(0), Q(1, 8))):
        floor = error / (1 - rho)
        r = Q(5)
        for t in range(32):
            assert r == floor + rho**t * (5 - floor)
            r = rho * r + error


def check_hardware(cd: int, ca: Q, td: int, ta: int, z: int) -> None:
    gain = cd / ca * Q(td, ta)
    threshold = z / gain
    vd = Q(117)
    for factor in (Q(99, 100), Q(1), Q(101, 100)):
        va = vd * threshold * factor
        wall = (td * cd / vd) / (ta * ca / va)
        assert wall == (va / vd) * gain
        assert (wall >= z) == (va / vd >= threshold) == (factor >= 1)
    ud = Q(1, 7)
    allowance = Q(td, ta) * (cd / vd + ud) / z
    ua = allowance + Q(1, 100)
    for kernel in (Q(1, 1000), Q(1), Q(10**40)):
        assert Q(td, ta) * (cd / vd + ud) / (ca / kernel + ua) < z


def check_production() -> None:
    for i, (n, (d, depth, a, b)) in enumerate(product(LENGTHS, WIDTHS)):
        x = grid(n, d, depth, a, b)
        *dense, leg = check_schedules(x)
        assert ((leg.cost, leg.refresh, leg.peak), *((r.cost, r.peak) for r in dense)) == REFERENCE[n, d]
        assert tuple(round(10 * Q(r.fold, leg.fold)) for r in dense[1:]) == FOLD_TENTHS[i]
        for j, shards in enumerate((8, 64, 512)):
            seq, full = communication(x, shards, dense[0].params, leg.params)
            assert (round(100 * seq), round(100 * full)) == (SEQ[i // 4][j], COMPLETE[i][j])
            if n == 2**20 and shards == 8:
                assert seq == 128
        work = [Q(4 * r.cost, leg.run(4)) for r in dense]
        space = [Q(r.peak, leg.peak) for r in dense]
        for factors, expected in [((1, 1, 1, 1), EQUAL), ((6, 4, 4, 4), SENSITIVITY)]:
            for j, (r, factor) in enumerate(zip(dense, factors)):
                passed = 0
                for z in TARGETS:
                    exact = 4 * r.cost * factor >= z * leg.run(4) and r.peak >= z * leg.peak
                    assert exact == (min(work[j] * factor, space[j]) >= z)
                    passed += exact
                    check_hardware(r.cost, Q(leg.run(4), 4), factor, 1, z)
                assert passed == int(expected[i][j])
        assert space[3] < 100
        if (n, d) == (4096, 8192):
            assert 100 <= min(work[2], space[2])
            assert 93695 < 1000 * space[3] < 93705
            assert round(10**6 * work[2]) == 177322382 and round(1000 * 100 / work[2]) == 564
        if n == 2**20 and d >= 4096:
            assert min(work[1], space[1]) >= 1000 and min(work[2], space[2]) >= 100
            if d == 4096:
                assert work[3] >= 2051 and 1688 < 100 * space[3] < 1689
            else:
                assert work[2] >= 2300 and work[3] >= 2976 and 29055 < 1000 * space[3] < 29060
                assert [round(10**6 * c) for c in work[2:]] == [2306705695, 2976265918]
                assert [round(10**6 / c) for c in work[2:]] == [434, 336]
        for sigma in (2, 4, 8):
            for k in (a, b, d):
                intensity = Q(2 * n * k**2, sigma * (2 * n * k + k**2))
                assert intensity < Q(k, sigma)


def exponents(nu: Q, ell: Q) -> tuple[Q, ...]:
    dense_step = ell + max(nu + 2, 2 * nu + 1)
    material_peak = ell + max(2, 2 * nu + 1)
    stream_peak = ell + max(2, nu + 1)
    leg_step = ell + max(nu + Q(3, 2), 2)
    leg_peak = max(ell + Q(3, 2), nu + 1)
    return tuple(map(Q, (dense_step, material_peak, stream_peak, leg_step, leg_peak)))


def check_exponents() -> None:
    for i, j in product(range(1, 26), range(16)):
        nu, ell = Q(i, 8), Q(j, 8)
        dc, mm, ms, ac, am = exponents(nu, ell)
        # Compute degrees separately from layer projections, scores, solves,
        # parameters, terminal head, live tapes and checkpoint boundaries.
        tokens, scores = nu + 1, 2 * nu + 1
        dense_bank, leg_bank = ell + 2, ell + Q(3, 2)
        assert dc == max(tokens, dense_bank, ell + nu + 2, ell + scores)
        assert ac == max(tokens, leg_bank, ell + nu + Q(3, 2), ell + 4 * Q(1, 2))
        assert mm == max(tokens, dense_bank, ell + max(tokens, scores))
        assert ms == max(dense_bank, ell + tokens, tokens)
        assert am == max(leg_bank, tokens)
        assert dc > ac and mm > am
        assert (ms > am) == (nu < 1 or ell > 0)
    dc, _, ms, ac, am = exponents(Q(1), Q(1, 2))
    assert dc - ac == ms - am == Q(1, 2)


def check_band(value: int, lead: int, d: int, exponent: Q, period: int = 1) -> None:
    assert lead <= 128 * value and value <= 3_000_000 * lead
    power = 2 * exponent
    assert power.denominator == 1
    target = period**2 * d**power.numerator
    assert lead**2 <= target <= 8 * lead**2
    assert target <= 131072 * value**2 and value**2 <= 3_000_000**2 * target


def check_scaling() -> None:
    for k, u, v in product((3, 4, 7, 12, 21), range(7), range(5)):
        # u and v are the doubled indices. Rounding down the binary exponent
        # preserves the inclusive factor-two bounds after squaring.
        a, d = 2**k, 2**(2 * k + 1)
        n, depth = 2**((2 * k + 1) * u // 2), 2**((2 * k + 1) * v // 2)
        assert d == 2 * a**2 and d % 64 == 0
        assert n**2 <= d**u <= 2 * n**2 and depth**2 <= d**v <= 2 * depth**2
        dc, mm, ms, ac, am = exponents(Q(u, 2), Q(v, 2))
        x = grid(n, d, depth, a, a)
        for hits in {0, x.hits, n}:
            *dense, leg = check_schedules(replace(x, hits=hits))
            for j, row in enumerate(dense):
                check_band(row.cost, depth * max(n * d**2, n**2 * d), d, dc)
                tape = n**2 * d if j < 2 else n * d
                check_band(row.peak, depth * max(d**2, tape), d, mm if j < 2 else ms)
                if n >= d and j >= 2:
                    assert row.peak <= 3_000_000 * depth * leg.peak
            check_band(leg.peak, max(depth * d * a, n * d), d, am)
            for tau in (1, 4, 13):
                check_band(leg.run(tau, tau), tau * depth * max(n * d * a, d**2), d, ac, tau)
                if n == d and depth == a:
                    for row in dense:
                        assert a * leg.run(tau, tau) <= 384_000_000 * tau * row.cost
                        assert a * leg.peak <= 384_000_000 * row.peak
    for z in TARGETS:
        k = (384_000_000 * z).bit_length()
        a, d = 2**k, 2**(2 * k + 1)
        assert a >= 384_000_000 * z
        *dense, leg = check_schedules(grid(d, d, a, a, a))
        for row in dense:
            assert z * leg.run(4) <= row.run(4) and z * leg.peak <= row.peak


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    check_geometry()
    check_blocks()
    check_small_ledgers()
    check_followers()
    check_hitting_times()
    check_production()
    check_exponents()
    check_scaling()
    print("Verified folds, cuts, dyadic scans, LegOpt blocks and finite runs.")
    print("Verified 80 production ledgers, 48 chain budgets and joint GPU thresholds.")
    print("Verified exponent bounds and simultaneous 100x, 1000x and 10000x witnesses.")


if __name__ == "__main__":
    main()
