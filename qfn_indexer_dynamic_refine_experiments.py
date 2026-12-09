"""Track 58. Deterministic CPU selection tests calibrated to aggregate 16K statistics."""

from __future__ import annotations

import bisect
import heapq
import json
import math
import random
import struct
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import Callable

PROFILE = Path(__file__).resolve().parent / "data/qfn_empirical_activation_profile.json"
D, HEADS, K = 128, 4, 512
N = 4096
UNIT = 4096
RECORD = struct.Struct("<128bfe2x")
FP32 = struct.Struct("<f")
KIB, MIB = 1024, 1024**2


def f32(x: float) -> float:
    return FP32.unpack(FP32.pack(x))[0]


def upward(x: float) -> float:
    return math.nextafter(x, math.inf)


def downward(x: float) -> float:
    return math.nextafter(x, -math.inf)


G9 = upward(9 / (2**24 - 9))
G14 = upward(14 / (2**24 - 14))


def norm16(sum_sq: int) -> float:
    """Smallest nonnegative binary16 word enclosing sqrt(sum_sq) / UNIT."""
    guess = struct.pack("<e", math.sqrt(sum_sq) / UNIT)
    word = int.from_bytes(guess, "little")
    value = struct.unpack("<e", guess)[0]
    if (value * UNIT) ** 2 < sum_sq:
        word += 1
        value = struct.unpack("<e", word.to_bytes(2, "little"))[0]
    assert (value * UNIT) ** 2 >= sum_sq
    if word:
        previous = struct.unpack("<e", (word - 1).to_bytes(2, "little"))[0]
        assert (previous * UNIT) ** 2 < sum_sq
    return value


def encode(raw: list[int]) -> tuple[bytes, int, int]:
    """Dyadic per-key scale and exact prepublication squared residual on the input grid."""
    step = max(1, (max(map(abs, raw)) + 126) // 127)
    codes = [round(v / step) for v in raw]
    errors = [v - step * q for v, q in zip(raw, codes)]
    assert all(2 * abs(e) <= step for e in errors)
    energy = sum(e * e for e in errors)
    assert 4 * energy <= D * step**2
    assert (4 * energy == D * step**2) == all(2 * abs(e) == step for e in errors)
    record = RECORD.pack(*codes, step / UNIT, norm16(energy))
    assert len(record) == 136
    return record, energy, step


def native_head(q: tuple[float, ...], key: tuple[float, ...]) -> float:
    """Four fused adds per virtual lane and a fixed five-level FP32 reduction.

    On the admitted dyadic fixture, binary64 evaluates each pre-round FMA exactly.
    Sixteen physical lanes can each own two virtual lanes.
    """
    partial = [0.0] * 32
    for base in range(0, D, 32):
        for lane in range(32):
            i = base + lane
            partial[lane] = f32(partial[lane] + q[i] * key[i])
    for offset in (16, 8, 4, 2, 1):
        for lane in range(offset):
            partial[lane] = f32(partial[lane] + partial[lane + offset])
    return max(0.0, partial[0])


def native_score(heads: list[float], scale: float) -> float:
    total = 0.0
    for head in heads:
        total = f32(total + head)
    return f32(total * scale)


@dataclass(frozen=True)
class Band:
    lo: float
    hi: float
    head_hi: tuple[float, ...]
    guard: float


def band_from_record(record: bytes, qcode: list[tuple[int, ...]], qstep: float,
                     qnorm: float, ql1: float, scale: float, tighten: bool,
                     qerror: float = 0.0) -> Band:
    *codes, step, stored = RECORD.unpack(record)
    box = upward(math.sqrt(D)) * (step / 2)
    radius = min(stored, upward(box)) if tighten else upward(box)
    # A bound on the absolute product mass uses only the published record.
    mass = ql1 * (127.5 * step)
    margin = upward(upward(qnorm * radius) + upward(G9 * mass))
    if qerror:
        proxy_norm = upward(upward(math.sqrt(sum(k*k for k in codes))) * step)
        margin = upward(margin + upward(qerror * proxy_norm))
    centers = [qstep * step * sum(a*b for a, b in zip(q, codes)) for q in qcode]
    lo = [max(0.0, downward(v - margin)) for v in centers]
    hi = tuple(max(0.0, upward(v + margin)) for v in centers)
    guard = upward(G14 * upward(scale * upward(math.fsum(hi))))
    return Band(max(0.0, downward(downward(scale * downward(math.fsum(lo))) - guard)),
                upward(upward(scale * upward(math.fsum(hi))) + guard), hi, guard)


def calibrate(profile: dict, layer: str, seed: int):
    indexer = profile["layers"][layer]["indexer"]
    norms = indexer["norms_and_magnitudes_16k"]
    cdf = indexer["score_cdf"]["16k_I4096"]
    screening = indexer["per_pool_int8_int4_exact_screening_16k"]
    q8, q4 = screening["int8_exact_screen"], screening["int4_exact_screen"]
    assert q8["t_L"] <= cdf["s_512"] <= q8["t_H"]
    assert q8["mean_band_halfwidth"] < q4["mean_band_halfwidth"]
    assert abs(sum(q8[k] for k in ("ambig_pct", "def_in_pct", "def_out_pct")) - 100) < .015
    assert q4["ambig_pct"] == 100 and cdf["s_512"] >= cdf["s_513"]
    scale = f32(profile["model"]["indexer"]["scale"])
    rng = random.Random(seed)
    # Eight peak coordinates and four orthogonal sign patterns. These queries have an
    # exact Q8 representation, isolating the FP32-query/key-only calibration regime.
    qstep = math.ceil(UNIT * norms["q_Linf"]["p50"] / 127) / UNIT
    peak = round(norms["q_Linf"]["p50"] / qstep)
    body = round(math.sqrt((norms["q_L2"]["p50"] ** 2 / qstep**2 - 8*peak**2) / 120))
    qcode = [tuple((peak if i < 8 else body) * (-1 if (i >> h) & 1 else 1)
                   for i in range(D)) for h in (0, 1, 2)]
    # The fourth Walsh pattern changes within the same eight-coordinate blocks.
    qcode.append(tuple(a * (-1 if (i >> 1) & 1 else 1) for i, a in enumerate(qcode[0])))
    qs = [tuple(qstep * v for v in head) for head in qcode]
    norm_sq = sum(v*v for v in qs[0])
    assert all(sum(a*b for a, b in zip(qs[h], qs[j])) == (norm_sq if h == j else 0)
               for h in range(HEADS) for j in range(HEADS))
    qnorm = upward(math.sqrt(norm_sq))
    ql1 = sum(map(abs, qs[0]))
    anchors = [(0, cdf["s_1"]), (40, cdf["p99"]), (63, cdf["s_64"]),
               (409, cdf["p90"]), (511, cdf["s_512"]), (512, cdf["s_513"]),
               (2047, cdf["p50"]), (3686, cdf["p10"]), (4095, cdf["min"])]
    assert all(a >= b for (_, a), (_, b) in zip(anchors, anchors[1:]))
    targets = [a + (b-a)*(i-left)/(right-left)
               for (left, a), (right, b) in zip(anchors, anchors[1:])
               for i in range(left, right)] + [anchors[-1][1]]
    rng.shuffle(targets)
    keys, tight, wide, scores = [], [], [], []
    energies, boxes = 0, 0.0
    for target in targets:
        # Project noise off the four queries, set four projections with the target
        # positive-part sum, and match the median key norm before rounding to the grid.
        active = 1 + rng.randrange(4)
        weights = [rng.uniform(.3, 1.0) for _ in range(active)]
        dots = [target / scale * w / sum(weights) for w in weights]
        dots.extend(-rng.uniform(.2, 5.0) for _ in range(HEADS-active))
        rng.shuffle(dots)
        noise = [rng.gauss(0, 1) for _ in range(D)]
        proj = [sum(a*b for a, b in zip(q, noise)) / norm_sq for q in qs]
        orth = [x - sum(proj[h]*qs[h][i] for h in range(HEADS)) for i, x in enumerate(noise)]
        remaining = max(0.0, norms["k_L2"]["p50"]**2 - sum(x*x for x in dots)/norm_sq)
        noise_scale = math.sqrt(remaining / sum(x*x for x in orth))
        coeff = [v/norm_sq for v in dots]
        raw = [round(UNIT*(noise_scale*x + sum(coeff[h]*qs[h][i] for h in range(HEADS))))
               for i, x in enumerate(orth)]
        key = tuple(v / UNIT for v in raw)
        record, energy, step = encode(raw)
        energies += energy
        boxes += D*(step/2)**2
        args = record, qcode, qstep, qnorm, ql1, scale
        exact, box = band_from_record(*args, True), band_from_record(*args, False)
        heads = [native_head(q, key) for q in qs]
        score = native_score(heads, scale)
        assert all(head <= hi for head, hi in zip(heads, exact.head_hi))
        assert box.lo <= exact.lo <= score <= exact.hi <= box.hi
        assert abs(score - target) < .001
        keys.append(key)
        tight.append(exact)
        wide.append(box)
        scores.append(score)
    ratio = math.sqrt(boxes / energies)
    assert abs(ratio - math.sqrt(3)) < .03
    return qs, keys, tight, wide, scores, scale, q8, ratio


@dataclass
class Work:
    inside: int = 0
    ambiguous: int = 0
    suffix: int = 0
    exits: list[int] = field(default_factory=lambda: [0, 0, 0])
    dots: int = 0


def histogram(bands: list[Band], k: int, bits: int):
    """B lower edges and B upper edges. Dyadic origin/width strictly bracket every endpoint."""
    count = 1 << bits
    width = 2.0 ** math.ceil(math.log2(max(b.hi for b in bands) + 2))
    origin, delta = -1.0, width/count
    lo_hist, hi_hist = [0]*count, [0]*count
    lowers, uppers = [], []
    for b in bands:
        # Check against the actual dyadic edges. Shifting the origin could
        # lose the final bit for a value one ULP away from a bin boundary.
        l = math.floor((b.lo-origin)/delta)
        h = math.ceil((b.hi-origin)/delta)
        if origin+l*delta > b.lo:
            l -= 1
        if origin+h*delta < b.hi:
            h += 1
        assert 0 <= l < count and 1 <= h <= count
        low, high = origin+l*delta, origin+h*delta
        assert low <= b.lo < low+delta and high-delta < b.hi <= high
        lowers.append(low)
        uppers.append(high)
        lo_hist[l] += 1
        hi_hist[h-1] += 1

    def cutoff(hist, offset):
        above = 0
        for j in reversed(range(count)):
            above += hist[j]
            if above >= k:
                return origin+(j+offset)*delta
        raise AssertionError("empty K-cut")

    tlo, thi = cutoff(lo_hist, 0), cutoff(hi_hist, 1)
    l = sorted(b.lo for b in bands)[-k]
    h = sorted(b.hi for b in bands)[-k]
    assert tlo <= l <= h <= thi and thi - tlo <= h - l + 2*delta
    assert (tlo, thi) == (sorted(lowers)[-k], sorted(uppers)[-k])
    assert 2*count*4 == {9: 4096, 10: 8192, 11: 16384}[bits]
    return lowers, uppers, tlo, thi


def select(bands: list[Band], head: Callable[[int, int], float], k: int, bits: int,
           scale: float, *, dynamic=True, partial=True, priority=True):
    """Return ranked native-score/ID pairs; count every native dot including output scoring."""
    k = min(k, len(bands))
    stats = Work()
    if not k:
        return [], stats
    lower, upper, initial, high = histogram(bands, k, bits)
    live = sorted(lower)
    fixed = [i for i in range(len(bands)) if lower[i] > high]
    pending = [i for i in range(len(bands)) if lower[i] <= high and upper[i] >= initial]
    stats.inside, stats.ambiguous = len(fixed), len(pending)
    assert len(fixed) <= k
    if priority:
        pending.sort(key=lambda i: (-upper[i], i))

    # DefIn IDs are already selected. Only scored stripe output needs their native dots.
    result = [(native_score([head(i, h) for h in range(HEADS)], scale), i) for i in fixed]
    stats.dots = HEADS * len(fixed)
    refined = []
    for j, i in enumerate(pending):
        cutoff = live[-k] if dynamic else initial
        if upper[i] < cutoff:
            if priority:
                assert all(upper[p] < cutoff for p in pending[j:])
                stats.suffix += len(pending)-j
                break
            stats.suffix += 1
            continue
        prefix = []
        b = bands[i]
        for h in range(HEADS):
            prefix.append(head(i, h))
            stats.dots += 1
            if partial and h < HEADS-1:
                bound = upward(upward(scale*upward(math.fsum((*prefix, *b.head_hi[h+1:])))) + b.guard)
                if bound < cutoff:
                    stats.exits[h] += 1
                    break
        else:
            value = native_score(prefix, scale)
            assert lower[i] <= value <= upper[i]
            refined.append((value, i))
            if dynamic:
                loc = bisect.bisect_left(live, lower[i])
                assert live[loc] == lower[i]
                live.pop(loc)
                bisect.insort(live, value)
                assert live[-k] >= cutoff
    result.extend(heapq.nsmallest(k-len(fixed), refined, key=order))
    result.sort(key=order)
    assert len(result) == k
    assert stats.dots == HEADS*(len(fixed)+len(pending)-stats.suffix) - sum(
        (3-j)*n for j, n in enumerate(stats.exits))
    return result, stats


def order(pair: tuple[float, int]):
    return -pair[0], pair[1]


def words(pairs) -> bytes:
    return b"".join(struct.pack("<fI", score, i) for score, i in pairs)


def run_layer(profile, layer, seed):
    qs, keys, tight, wide, scores, scale, q8, ratio = calibrate(profile, layer, seed)
    reference = sorted(((s, i) for i, s in enumerate(scores)), key=order)[:K]
    expected = words(reference)

    def head(i, h):
        return native_head(qs[h], keys[i])

    stats = []
    for bits in (9, 10, 11):
        for bands in (wide, tight):
            result, work = select(bands, head, K, bits, scale)
            assert words(result) == expected
            stats.append(work)
    base, static = select(tight, head, K, 11, scale, dynamic=False, partial=False)
    assert words(base) == expected
    visit, _ = select(tight, head, K, 11, scale, priority=False)
    assert words(visit) == expected
    last = stats[-1]
    assert all(a.ambiguous >= b.ambiguous for a, b in zip(stats[::2], stats[1::2]))
    assert stats[1].ambiguous >= stats[3].ambiguous >= last.ambiguous
    assert last.dots <= static.dots and last.suffix > 0 and sum(last.exits) > 0
    print(f"{layer}: measured Q8 ambiguity {q8['ambig_pct']:.2f}%, halfwidth {q8['mean_band_halfwidth']}; "
          f"synthetic radius RMS ratio {ratio:.4f}; ambiguous (box/tight) "
          f"{' '.join(f'{a.ambiguous}/{b.ambiguous}' for a,b in zip(stats[::2],stats[1::2]))}; "
          f"11-bit suffix {last.suffix}, exits {last.exits}, native dots {static.dots}->{last.dots}")
    return tight, scores, head, scale


def adversarial_checks():
    # A fully ambiguous row with one winner promotes its lower bound from zero to 8.
    # Constant highs and ascending highs cannot spend that promotion on a later skip.
    for highs, priority, skipped in (([10]*8, True, 0), (list(range(3, 11)), False, 0),
                                     (list(range(3, 11)), True, 5)):
        values = [min(8, x-1) for x in highs]
        bands = [Band(0, x, (x, 0, 0, 0), 0) for x in highs]
        selected, work = select(bands, lambda i, h: values[i] if h == 0 else 0,
                                1, 11, 1, partial=False, priority=priority)
        assert work.suffix == skipped
        assert selected == sorted(((s, i) for i, s in enumerate(values)), key=order)[:1]

    # The first discrepant head can occur at any of the three tested prefixes.
    highs = [(6, 0, 0, 0), (8, 0, 0, 0), (0, 8, 0, 0), (0, 0, 8, 0)]
    bands = [Band(6 if i == 0 else 0, 9, h, 0) for i, h in enumerate(highs)]
    actual = lambda i, h: 6 if (i, h) == (0, 0) else 0
    r, w = select(bands, actual, 1, 11, 1)
    assert r == [(6, 0)] and w.exits == [1, 1, 1]

    # Equal native scores, all heads tight, K falls in the tie. Check every K including 0.
    ties = [Band(4, 4, (1, 1, 1, 1), 0)] * 9
    for k in range(11):
        r, w = select(ties, lambda _i, _h: 1, k, 9, 1)
        assert r == [(4, i) for i in range(min(k, 9))]
        assert not any(w.exits) and w.suffix == 0
    assert select([], actual, 4, 9, 1)[0] == []
    for bits in (9, 10, 11):
        # Force window [-1,3], with two point scores straddling the common edge 1.
        delta = 4 / (1 << bits)
        a, b = 1-delta/4, 1+delta/4
        pts = [Band(x, x, (x, 0, 0, 0), 0) for x in (a, b)]
        lower, upper, lo, _ = histogram(pts, 1, bits)
        assert a < b and upper[0] == lower[1] == lo == 1
        for direction in (-math.inf, math.inf):
            edge = math.nextafter(1, direction)
            histogram([Band(edge, edge, (edge, 0, 0, 0), 0)], 1, bits)
        assert select(pts, lambda i, h: (a, b)[i] if h == 0 else 0, 1, bits, 1)[0] == [(b, 1)]
    assert 2*(4/512) == 4*2*(4/2048)

    # Rounding a midpoint upward at the final native head additions can rescue the
    # smaller ID at a tie. The real sum alone would fire an incorrect strict skip.
    native = [1.0, 3 * 2**-24, 0.0, 0.0]
    exact_sum = sum(native)
    tied_cutoff = native_score(native, 1)
    assert exact_sum < tied_cutoff == 1 + 2**-22
    guard = upward(G14 * exact_sum)
    assert exact_sum + guard >= tied_cutoff
    guarded = [Band(0, upward(exact_sum+guard), tuple(native), guard),
               Band(tied_cutoff, tied_cutoff, (tied_cutoff, 0, 0, 0), 0)]
    ref, _ = select(guarded, lambda i, h: guarded[i].head_hi[h], 1, 11, 1)
    assert ref == [(tied_cutoff, 0)]

    # Identical Q8 proxy scores can straddle the cutoff with nonrepresentable queries.
    # Include the query residual times the reconstructed-key norm in the head cap.
    qcodes = [(64, *([0] * 127))] * HEADS
    q = (1.0, 1/256, *([0.0] * 126))
    keys, joint = [], []
    for sign in (-1, 1):
        raw = [4064, sign*4064, *([0] * 126)]
        key = tuple(x/UNIT for x in raw)
        record, energy, _ = encode(raw)
        assert energy == 0
        args = record, qcodes, 1/64, upward(math.sqrt(1+1/256**2)), 1+1/256, 1.0, True
        b = band_from_record(*args, qerror=1/256)
        true_head = native_head(q, key)
        assert b.lo <= 4*true_head <= b.hi and true_head <= b.head_hi[0]
        if sign > 0:
            assert band_from_record(*args).hi < 4*true_head
        keys.append(key)
        joint.append(b)
    r, _ = select(joint, lambda i, _h: native_head(q, keys[i]), 1, 11, 1)
    assert r == [(4*native_head(q, keys[1]), 1)]

    # Independent fixed-scale box corners and a second original with the same Q8 code.
    # A maximum-absolute-value fit can additionally force a zero-error coordinate.
    corner = [-3 if j % 2 else 3 for j in range(D)]
    assert sum(v*v for v in corner) == D*3**2
    assert sum(v*v for v in [0, *corner[1:]]) < D*3**2
    assert round(0/8) == round(3/8) and 0**2 != 3**2
    assert Fraction(3**3 - (-3)**3, 3*(2*3)) * D == Fraction(D*3**2, 3)
    rng = random.Random(58)
    sample = sum(sum(rng.uniform(-1, 1)**2 for _ in range(D)) for _ in range(4096))/4096
    assert abs(sample/(D/3)-1) < .005
    # sqrt(3) times RMS is the box radius. Using RMS as a per-key cap loses corners.
    assert D/3 < sum(x*x/9 for x in corner)
    assert struct.unpack("<e", struct.pack("<e", math.sqrt(2)/UNIT))[0] < norm16(2)

    for m in (1, 2, 3, 4):
        for load in (1, 4, 7):
            for cost in (0, 1, 2, 3, 4):
                assert (max(load, m+cost) < max(load, 4)) == (load < 4 and cost < 4-m)
    assert max(7, 1) == max(7, 4)
    assert len({lane < 16 and 2.5 < 3 for lane in range(16)}) == 1


def cache_checks():
    rows, d = 32, 128
    assert rows*d*4 == 16*KIB and rows*HEADS*d*4 == 64*KIB
    assert [64*KIB <= cap*KIB for cap in (16, 128, 32)] == [False, True, False]
    assert 2*rows*16384*4 == 4*MIB
    assert 2*256*16384*4 == 32*MIB and 8*493389 == 3947112
    for cap, expected in ((8, (61680, 16384, 12945)), (6, (46260, 12288, 9709)),
                          (96, (740171, 196608, 155344))):
        for width, last in zip((136, 512, 648), expected):
            budget = cap*MIB
            assert last == budget//width and last*width <= budget < (last+1)*width
    for pools, q8, fp in ((4096, .53125, 2), (16384, 2.125, 8),
                          (32768, 4.25, 16), (65536, 8.5, 32), (262144, 34, 128)):
        assert (pools*136/MIB, pools*512/MIB) == (q8, fp)
    assert 4.25 <= 6 <= 8 < 8.5
    # Same overflowing Q and hot K, different saved compute. Both schedules can win.
    for saved in (0, 2, 5):
        qmiss, materialize = 1, 1
        assert (10 < 10+qmiss+materialize-saved) == (saved < qmiss+materialize)
    print("Q tile 64 KiB (four heads); score round trip 4 MiB/32-row tile + 8 B/hit; "
          "131072/262144-token Q8 footprints 4.25/8.50 MiB, FP32 footprints 16/32 MiB")


def striped_checks(bands, scores, head, scale):
    # Repeat one calibrated row with distinct global IDs to stress ties across stripes.
    # Cache CPU dot evaluations for identical operands. Each simulated read calls select's
    # ordinary on-demand head interface and is accounted for there.
    cached = lru_cache(maxsize=N * HEADS)(head)
    for pools in (4096, 16384, 32768, 65536, 262144):
        def source(i):
            return (541*i + 97) % N

        reference = heapq.nsmallest(K, ((scores[source(i)], i) for i in range(pools)), key=order)
        for cap in (6*MIB, 8*MIB):
            width = cap//648
            count = (pools+width-1)//width
            assert (count-1)*width < pools <= count*width
            sent = 0
            runs = []
            for start in range(0, pools, width):
                end = min(pools, start+width)
                local = [bands[source(i)] for i in range(start, end)]
                assert len(local)*648 <= cap and (start//width)*width == start
                pairs, _ = select(local, lambda i, h: cached(source(start+i), h), K, 11, scale)
                runs.append([(v, start+i) for v, i in pairs])
                sent += len(pairs)*8
            assert len(runs) == count
            assert sent == 8*sum(min(K, pools-s) for s in range(0, pools, width)) <= 8*count*K
            for stripes in (runs, reversed(runs)):
                acc = []
                for stripe in stripes:
                    acc = list(islice(heapq.merge(acc, stripe, key=order), K))
                assert words(acc) == words(reference)
            if pools >= 65536:
                print(f"{4*pools} tokens, {cap//MIB} MiB joint budget: "
                      f"{count} stripes, {sent} summary bytes/row, 0 differing score/ID bits")
    # Short final stripe and resource headroom exercise the exact unpadded byte count.
    width = (8*MIB-MIB)//648
    assert width*648+MIB <= 8*MIB < (width+1)*648+MIB
    assert sum(min(K, n)*8 for n in (width, width, 1)) == 8*(2*K+1) < 8*3*K


def main():
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    model = profile["model"]["indexer"]
    assert (model["q_heads"], model["head_dim"], model["pool_size"], model["top_k_pools"]) == (
        HEADS, D, 4, K)
    adversarial_checks()
    cache_checks()
    for layer, seed in (("L3", 5803), ("L23", 5823), ("L43", 5843)):
        fixture = run_layer(profile, layer, seed)
    striped_checks(*fixture)
    print("All assertions passed.")


if __name__ == "__main__":
    main()
