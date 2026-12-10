#!/usr/bin/env python3
"""Track 74. Deterministic score-word, traffic and launch checks for seeded decode."""

from dataclasses import dataclass
import heapq
import json
import math
from pathlib import Path
import random
import struct

ROOT = Path(__file__).resolve().parent
K = 512
F32 = struct.Struct("<f")
U32 = struct.Struct("<I")
NATIVE = struct.Struct("<128f")
Q8 = struct.Struct("<128bff")
assert (NATIVE.size, Q8.size) == (512, 136)


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def bits(x):
    return U32.unpack(F32.pack(x))[0]


def from_bits(x):
    return F32.unpack(U32.pack(x))[0]


CDF_FIELDS = ("min", "p10", "p50", "p90", "p99", "s_1", "s_64", "s_512", "s_513")
BAND_FIELDS = ("def_out_pct", "def_in_pct", "ambig_pct", "mean_band_halfwidth", "t_L", "t_H")
LAG_FIELDS = ("jaccard_mean", "jaccard_p50", "overlap_frac_mean")
# Independent audit pins. Lag entries are ordered 1, 2, 4.
PINS = {
    "L3": ((.2005, 2.1693, 3.7135, 5.8987, 8.5509, 11.0843, 8.1169, 5.6127, 5.6121),
           (82.76, 9.28, 7.96, .18506, 5.4286, 5.8097),
           ((.5513, .5706, .7054), (.4585, .4556, .6204), (.391, .3563, .5503))),
    "L23": ((1.376, 3.0216, 4.4421, 6.6832, 9.0529, 13.8452, 8.7051, 6.4415, 6.4415),
            (79.52, 7.20, 13.28, .26162, 6.1209, 6.7467),
            ((.483, .517, .6339), (.4425, .466, .5984), (.3755, .3754, .5328))),
    "L43": ((0., 1.4849, 3.5686, 5.9434, 8.2746, 12.2709, 7.827, 5.7029, 5.7026),
            (79.59, 7.30, 13.11, .26857, 5.3992, 6.0065),
            ((.4335, .4463, .5796), (.3913, .397, .5428), (.3388, .3204, .4897))),
}


def profile():
    with (ROOT / "data/qfn_empirical_activation_profile.json").open(encoding="utf-8") as src:
        data = json.load(src)
    assert data["model"]["indexer"]["top_k_pools"] == K
    result = {}
    for layer, (cdf_pin, band_pin, lag_pin) in PINS.items():
        src = data["layers"][layer]["indexer"]
        cdf = src["score_cdf"]["16k_I4096"]
        band = src["per_pool_int8_int4_exact_screening_16k"]["int8_exact_screen"]
        lags = src["adjacent_query_top512_overlap_16k"]["pairwise_by_lag"]
        assert tuple(cdf[f] for f in CDF_FIELDS) == cdf_pin
        assert tuple(band[f] for f in BAND_FIELDS) == band_pin
        assert tuple(tuple(lags[str(j)][f] for f in LAG_FIELDS) for j in (1, 2, 4)) == lag_pin
        assert {int(j) for j in lags if int(j) <= 4} == {1, 2, 4}
        result[layer] = cdf, band["mean_band_halfwidth"], lags["1"]["overlap_frac_mean"]
    return result


SCALE = f32(1 / math.sqrt(128))
QUERY = f32(1 / (4 * SCALE))


def score_coordinate(x):
    """Four identical 1-sparse heads, ReLU, ordered FP32 head sum and native scale."""
    head = max(0., f32(QUERY * x))
    return f32(SCALE * f32(f32((head + head) + head) + head))


def anchors(cdf, size):
    # Extend the empirical 16K CDF in quantile space. Pool count changes, K stays 512.
    return [(round((r - 1) * (size - 1) / 4095), cdf[field])
            for r, field in ((1, "s_1"), (41, "p99"), (64, "s_64"), (410, "p90"),
                             (512, "s_512"), (513, "s_513"), (2049, "p50"),
                             (3687, "p10"), (4096, "min"))]


def calibrated_rows(cdf, size, overlap, rng):
    knots = anchors(cdf, size)
    values = [f32(a + (b-a)*(i-left)/(right-left))
              for (left, a), (right, b) in zip(knots, knots[1:])
              for i in range(left, right)] + [f32(knots[-1][1])]
    order = list(range(size))
    rng.shuffle(order)
    rows = []
    lost = K - round(K * overlap)
    for row in range(17):
        if row:
            # Concentrate 3/4 of the entrant ranks in the next 512. The audit does
            # not measure where departed winners land. The rest probe the long tail.
            near = 3 * lost // 4
            outside = rng.sample(range(K, 2*K), near) + rng.sample(range(2*K, size), lost-near)
            for i, j in zip(rng.sample(range(K), lost), outside):
                order[i], order[j] = order[j], order[i]
            for a, b in ((0, K), (K, 2*K), (2*K, size)):
                chunk = order[a:b]
                rng.shuffle(chunk)
                order[a:b] = chunk
        # Canonical ordering of a rounded tie at the measured 512/513 boundary.
        if values[K-1] == values[K] and order[K-1] > order[K]:
            order[K-1], order[K] = order[K], order[K-1]
        coords = [0.] * size
        for i, p in enumerate(order):
            coords[p] = values[i]
        rows.append(coords)
    return rows


class Bank:
    """Packed 512-byte FP32 and 136-byte symmetric Q8 records for a common key bank."""

    def __init__(self, rows, half):
        self.keys = []
        self.records = []
        for coords in zip(*rows):
            peak = max(8., max(coords))
            step = f32(peak / 127)
            codes = [round(x/step) for x in coords]
            errors = [x - f32(step*c) for x, c in zip(coords, codes)]
            pad_count = 127 - len(coords)
            # Axes orthogonal to all queries let us calibrate the norm certificate.
            left = half**2 - math.fsum(e*e for e in errors) - (peak-f32(127*step))**2
            assert left >= 0
            pad = f32(math.sqrt(left/pad_count))
            assert pad < step / 2
            sq = math.fsum([*(e*e for e in errors), pad_count*pad**2, (peak-f32(127*step))**2])
            # Advance a positive binary32 word to enclose sqrt including rounding.
            radius = from_bits(bits(math.sqrt(sq)) + 1)
            assert radius**2 >= sq
            self.keys.append(NATIVE.pack(*coords, *([pad]*pad_count), peak))
            self.records.append(Q8.pack(*codes, *([0]*pad_count), 127, step, radius))
        self.size = len(self.keys)

    def record(self, p):
        return Q8.unpack(self.records[p])

    @staticmethod
    def score(key, row):
        return score_coordinate(F32.unpack_from(key, 4*row)[0])

    @staticmethod
    def interval(record, row):
        center = f32(record[row] * record[-2])
        return score_coordinate(f32(center-record[-1])), score_coordinate(f32(center+record[-1]))


def order(pair):
    score, p = pair
    return -score, p  # Python compares both zeros equally. Keep the raw score payload.


def top(pairs, k):
    return sorted(pairs, key=order)[:k]


def exhaustive(bank, row, k):
    """Independent reference: numerical order from finite sign-magnitude words."""
    def integer_rank(pair):
        word = bits(pair[0])
        magnitude = word & 0x7fffffff
        assert magnitude < 0x7f800000
        return (magnitude if word >> 31 else -magnitude), pair[1]

    pairs = [(bank.score(key, row), p) for p, key in enumerate(bank.keys)]
    return sorted(pairs, key=integer_rank)[:k]


def parity(got, ref):
    ids = [p for _, p in got]
    wanted = [p for _, p in ref]
    assert ids == wanted and len(set(ids)) == len(ids)
    assert [bits(s) for s, _ in got] == [bits(s) for s, _ in ref]
    assert sorted(ids) == sorted(wanted)


def hist_cut(counts, k):
    total = 0
    for i in reversed(range(len(counts))):
        total += counts[i]
        if total >= k:
            return i
    raise AssertionError("fewer than K valid pools")


def phase2a(bank, row, k, bins=1024):
    """Screen to packed bins, histogram, refine exact passes, select in native order."""
    delta = 32 / bins
    packed = []
    for p in range(bank.size):
        lo, hi = bank.interval(bank.record(p), row)
        l, h = math.floor(lo/delta), math.ceil(hi/delta)
        assert 0 <= l <= h < bins
        packed.append((l << 16) | h)
    lower, upper = [0]*bins, [0]*bins
    for x in packed:
        lower[x >> 16] += 1
        upper[x & 65535] += 1
    low, high = hist_cut(lower, k), hist_cut(upper, k)
    fixed, pending = [], []
    for p, x in enumerate(packed):
        if x >> 16 > high:
            fixed.append((bank.score(bank.keys[p], row), p))
        elif (x & 65535) >= low:
            pending.append((bank.score(bank.keys[p], row), p))
    # This benchmark returns words, so guaranteed-in IDs also need native scores.
    assert len(fixed) <= k
    return top(fixed + top(pending, k-len(fixed)), k), len(fixed)+len(pending)


def replay(bank, row, k):
    """Independent two passes. First find a boundary with O(K) state, then collect."""
    boundary = heapq.nsmallest(k, (order((bank.score(b, row), p))
                                   for p, b in enumerate(bank.keys)))[-1]
    out = []
    for p, b in enumerate(bank.keys):
        pair = bank.score(b, row), p
        if order(pair) <= boundary:
            out.append(pair)
    assert len(out) == k
    return sorted(out, key=order)


@dataclass
class Stream:
    output: list
    passes: list
    fallback: list
    q8_loads: int
    seed_reads: int
    peaks: list
    initial: list


def stream(bank, rows, seed_ids, k, cap, *, raise_cut=False):
    """Pool-major scan, shared seed and Q8 loads, fixed-capacity per-row append."""
    seeds = set(seed_ids)
    assert k > 0 and len(seeds) >= k and all(0 <= p < bank.size for p in seeds)
    assert cap >= 0
    seeds_by_row = [[] for _ in rows]
    for p in sorted(seeds):
        key = bank.keys[p]
        for j, row in enumerate(rows):
            seeds_by_row[j].append((bank.score(key, row), p))
    initial_winners = [top(xs, k) for xs in seeds_by_row]
    cuts = [w[-1] for w in initial_winners]
    initial = cuts.copy()
    heaps = [[(s, -p) for s, p in w] for w in initial_winners]
    for heap in heaps:
        heapq.heapify(heap)
    buffers = [[] for _ in rows]
    counts = [0]*len(rows)
    q8_loads = 0
    for p in range(bank.size):
        if p in seeds:
            continue
        rec = bank.record(p)
        q8_loads += 1
        for j, row in enumerate(rows):
            _, hi = bank.interval(rec, row)
            if order((hi, p)) > order(cuts[j]):
                continue
            pair = bank.score(bank.keys[p], row), p
            counts[j] += 1
            if counts[j] <= cap:
                buffers[j].append(pair)
            if raise_cut:
                heapq.heappushpop(heaps[j], (pair[0], -p))
                s, neg_id = heaps[j][0]
                assert order((s, -neg_id)) <= order(cuts[j])
                cuts[j] = s, -neg_id
    fallback = [c > cap for c in counts]
    output = [replay(bank, row, k) if fallback[j] else top(initial_winners[j] + buffers[j], k)
              for j, row in enumerate(rows)]
    return Stream(output, counts, fallback, q8_loads, len(seeds), list(map(len, buffers)), initial)


class FixtureBank:
    """Scalar native-word fixtures with explicit, independently supplied bounds."""

    def __init__(self, scores, uppers=None):
        self.keys = [f32(s) for s in scores]
        self.size = len(scores)
        self.uppers = self.keys if uppers is None else uppers

    def record(self, p):
        return self.keys[p], self.uppers[p]

    @staticmethod
    def score(record, row):
        return record

    @staticmethod
    def interval(record, row):
        return record


def fixtures():
    for sign in (1., -1.):
        # The smaller ID is streamed. The larger ID is rejected on an equal upper bound.
        zeros = FixtureBank([math.copysign(0., sign), 0., -0.])
        z = stream(zeros, [0], [1], 1, 1)
        parity(z.output[0], exhaustive(zeros, 0, 1))
        parity(phase2a(zeros, 0, 1)[0], z.output[0])
        assert z.passes == [1] and bits(z.output[0][0][0]) == bits(zeros.keys[0])

    # A raw negative zero crosses the full top-512 boundary unchanged.
    zeros = FixtureBank([8.]*(K-1) + [-0., 0., 0.])
    zseed = [*range(K-1), K]
    zfull = exhaustive(zeros, 0, K)
    assert zfull[-1][1] == K-1 and bits(zfull[-1][0]) == 0x80000000
    parity(stream(zeros, [0], zseed, K, 1).output[0], zfull)
    parity(phase2a(zeros, 0, K)[0], zfull)

    # Two native operations separated by a rounding boundary, as in the historical analogue.
    base = f32(81.77436828613281)
    d = f32(4.3120617388e-7 / (2*SCALE))
    low, high = f32(SCALE*f32(base-d)), f32(SCALE*f32(base+d))
    assert round((2*d*SCALE)*2**21, 4) == .9043
    assert bits(low) == bits(high) == 0x40e74af7
    scores = [0.] * 30859
    scores[:K-1] = [9.]*(K-1)
    scores[24896], scores[30858] = low, high
    bank = FixtureBank(scores)
    seed = [*range(K-1), 30858]
    full = exhaustive(bank, 0, K)
    assert full[-1] == (low, 24896)
    for got in (phase2a(bank, 0, K)[0], stream(bank, [0], seed, K, 1).output[0]):
        parity(got, full)

    # The seed-only minimum can sit at the very last rank for any nonzero number dropped.
    I = 4096
    for o in (0, 1, 297, K-1, K):
        d = K-o
        ranks = set(range(o)).union(range(I-d, I))
        assert len(ranks) == K and len(ranks.intersection(range(K))) == o
        assert max(ranks)+1 == (I if d else K)

    shift = FixtureBank([0.]*K + [1.]*(I-K-1) + [2.])
    seed = range(K)
    full = exhaustive(shift, 0, K)
    assert set(seed).isdisjoint(p for _, p in full)
    for cap in (0, K, I-K-1, I-K):
        s = stream(shift, [0], seed, K, cap)
        parity(s.output[0], full)
        assert s.passes == [I-K] and s.initial == [(0., K-1)]
        assert s.peaks == [min(cap, I-K)] and s.fallback == [cap < I-K]
    parity(phase2a(shift, 0, K)[0], full)
    truncated = top([(shift.keys[p], p) for p in range(2*K)], K)
    assert (2., I-1) in full and (2., I-1) not in truncated

    # One MTP row fits exactly while a sibling overflows on the same Q8 stream.
    class OppositeRows(FixtureBank):
        def record(self, p):
            return self.keys[p]

        @staticmethod
        def score(record, row):
            return record[row]

        @staticmethod
        def interval(record, row):
            return record[row], record[row]

    mixed = OppositeRows(scores[:2*K])
    mixed.keys = [(2., 0.) if p < K else (1., float(p)) for p in range(2*K)]
    batch = stream(mixed, [0, 1], range(K), K, K-1)
    assert batch.fallback == [False, True] and batch.passes == [0, K]
    for row in (0, 1):
        parity(batch.output[row], exhaustive(mixed, row, K))
    # Distinct witnessed lower bounds would be safe. A single optimistic center is not.
    bad = FixtureBank([1., 2.])
    wrong_seed_cut = (3., 0)
    emitted = [(bad.keys[p], p) for p in [1] if order((bad.uppers[p], p)) <= order(wrong_seed_cut)]
    assert top([(bad.keys[0], 0)] + emitted, 1) == [(1., 0)]
    assert exhaustive(bad, 0, 1) == [(2., 1)]
    parity(stream(bad, [0], [0], 1, 1).output[0], [(2., 1)])
    print("Shift 4096: 3584/3584 pass, cap=512 replays, cap=3584 fits; native-word fixtures PASS")


def inspect_case(layer, size, data):
    cdf, half, overlap = data
    coords = calibrated_rows(cdf, size, overlap, random.Random(740000 + int(layer[1:])*100 + size))
    bank = Bank(coords, half)
    references = []
    for row in range(17):
        ranked = exhaustive(bank, row, size)
        ref = ranked[:2*K]
        references.append(ref)
        for p in range(size):
            lo, hi = bank.interval(bank.record(p), row)
            assert lo <= bank.score(bank.keys[p], row) <= hi
        for r, value in anchors(cdf, size):
            assert abs(ranked[r][0] - value) < .00001
        if row:
            a, b = [{p for _, p in x[:K]} for x in (references[row-1], ref)]
            assert abs(len(a & b) - round(overlap*K)) <= 1

    phase = []
    for row in range(1, 17):
        got, count = phase2a(bank, row, K)
        parity(got, references[row][:K])
        phase.append(count)
        if row == 1:
            parity(phase2a(bank, row, K, bins=2048)[0], references[row][:K])

    prev = [p for _, p in references[0]]
    baseline = references[1][:K]
    ranks = {p: i for i, (_, p) in enumerate(exhaustive(bank, 1, size), 1)}
    comparisons = []
    for seed_size in (K, 2*K):
        seed = prev[:seed_size]
        s = stream(bank, [1], seed, K, size)
        parity(s.output[0], baseline)
        live = stream(bank, [1], seed, K, size, raise_cut=True)
        parity(live.output[0], baseline)
        assert live.passes[0] <= s.passes[0]
        rest = set(range(size)).difference(seed)
        cut, true_cut = order(s.initial[0]), order(baseline[-1])
        bounds = [order((bank.interval(bank.record(p), 1)[1], p)) for p in rest]
        exact = sum(x <= true_cut for x in bounds)
        excess = sum(true_cut < x <= cut for x in bounds)
        assert s.passes[0] == exact + excess
        comparisons.append((ranks[s.initial[0][1]], s.passes[0], exact, live.passes[0]))
    assert comparisons[1][0] <= comparisons[0][0] and comparisons[1][1] <= comparisons[0][1]
    print(f"{layer} I={size} M=1 overlap={len(set(prev[:K]) & {p for _, p in baseline})} "
          f"fourRef={phase[0]} rank/pass/oracle/live 512={comparisons[0]} 1024={comparisons[1]}")

    # A pre-existing exact 1024 list is an input. To refresh it exactly, also screen at K=1024.
    refresh = stream(bank, [1], prev, 2*K, size, raise_cut=True)
    parity(refresh.output[0], references[1])
    for m in (1, 8, 16):
        rows = list(range(1, m+1))
        s = stream(bank, rows, prev, K, 1024, raise_cut=True)
        for j, row in enumerate(rows):
            parity(s.output[j], references[row][:K])
        assert s.q8_loads == size - 2*K and s.seed_reads == 2*K
        smaller = stream(bank, rows, prev[:K], K, 1024, raise_cut=True)
        assert smaller.q8_loads == size - K and smaller.seed_reads == K
        for j, row in enumerate(rows):
            parity(smaller.output[j], references[row][:K])
        ref_total = sum(s.passes)
        # The compacted buffer writes only successful reservations. A replay reads keys twice.
        attempt = 512*s.seed_reads + 136*s.q8_loads + 512*ref_total + 8*sum(s.peaks)
        merge_reads = 8*sum(count for count, failed in zip(s.peaks, s.fallback) if not failed)
        replay_reads = 2*512*size*sum(s.fallback)
        print(f"  M={m:2d} sharedQ8={s.q8_loads} nativeRef={ref_total} maxPass={max(s.passes)} "
              f"replays={sum(s.fallback)} attemptB={attempt} mergeB={merge_reads} replayB={replay_reads}")


def budgets():
    # A fixed pricing scenario, independent of overlap and device latency.
    # 1024 shared seed reads, 512 streamed emits/row, 1024 baseline native reads/row.
    mi = {8192: (67.86, 111.19, 135.08), 16384: (85.57, 130.81, 162.90)}
    nv = {16384: (37.1, 54.7, 71.1)}
    for I in (4096, 8192, 16384, 32768, 65536):
        for j, m in enumerate((1, 8, 16)):
            dense = 2*I*m*4
            # Declared accounting convention: read and write each full dual histogram once.
            hist_mi, hist_nv = (2*2*bins*4*m for bins in (1024, 2048))
            base = 136*I + dense + 512*1024*m
            one = 512*1024 + 136*(I-1024) + (512+8)*512*m
            merge = 8*512*m
            assert one == 136*I + 376*1024 + 520*512*m
            a = mi[I][j] if I in mi else None
            b = nv[I][j] if I in nv else None
            print(f"budget I={I} M={m} fourB(MI/NV)={base+hist_mi}/{base+hist_nv} "
                  f"oneB={one} mergeReadB={merge} denseSavedB={dense} launches12L=48/12 "
                  f"shippedUs(MI/NV)={a}/{b}")
    floor = 136*16384/800000
    assert floor == 2.78528 and 136*16384 == 2228224
    assert 30 < mi[16384][0]/floor < 31 and 13 < nv[16384][0]/floor < 14
    assert all(times[-1] < 2*times[0] for times in (mi[16384], nv[16384]))
    print(f"64K Q8 floor={floor:.5f} us; M1/floor MI={85.57/floor:.2f} RTX={37.1/floor:.2f}")


def main():
    data = profile()
    fixtures()
    for size in (4096, 16384):
        for layer, calibration in data.items():
            inspect_case(layer, size, calibration)
    budgets()
    print("PASS: all ranked IDs, chronological IDs and binary32 words match exhaustive selection")


if __name__ == "__main__":
    main()
