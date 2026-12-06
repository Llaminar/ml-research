"""Deterministic QFN routing, sampling and serving verification on Python 3.10+.

Synthetic operands, stored binary32 weights, logical bytes and ideal rooflines.
Integer and rational oracles check boundaries. Seeded simulations check the
occupancy law. Run with assertions enabled.
"""
import math
import random
import struct
from bisect import bisect_right
from collections import Counter, OrderedDict
from fractions import Fraction as F
from itertools import accumulate, permutations, product
from operator import mul

H, FF, EXPERTS, K, LAYERS, VOCAB = 2560, 640, 512, 10, 48, 248320
PAGE = 4096
FP, WORD, HALF = map(struct.Struct, ('<f', '<I', '<e'))
LINKS = (F(1317, 100), F(25), F(50))  # decimal GB/s


def title(i, name):
    print(f"\n{i}. {name}")


def f32(x):
    try:
        return FP.unpack(FP.pack(x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def word(x):
    return WORD.unpack(FP.pack(x))[0]


def from_word(u):
    return FP.unpack(WORD.pack(u))[0]


def fold32(xs):
    total = 0.0
    for x in xs:
        total = f32(total + x)
    return total


def dot(a, b):
    assert len(a) == len(b)
    return sum(map(mul, a, b))


def top_ids(scores, k):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]


def drift_sweep():
    # x0=e1, x=e1+r*e2. Gaussian first coordinates on a dyadic grid,
    # remaining H-2 coordinates of magnitude one. All comparisons are integer.
    rng = random.Random(13)
    drifts = tuple(map(F, ('0', '1/4096', '1/1024', '.01', '.05', '.1', '.5', '1', '1024')))
    trials, scale = 64, 1024
    counts, certified = [0]*len(drifts), [0]*len(drifts)
    for _ in range(trials):
        a = [round(scale*rng.gauss(0, 1)) for _ in range(EXPERTS)]
        b = [round(scale*rng.gauss(0, 1)) for _ in a]
        norm2 = max(x*x+y*y for x, y in zip(a, b)) + (H-2)*scale**2
        ranked = top_ids(a, K+1)
        threshold = a[ranked[K-1]]
        gap = threshold-a[ranked[K]]
        previous = set()
        for j, r in enumerate(drifts):
            n, d = r.as_integer_ratio()
            band2 = 4*n*n*norm2  # (2*M*r*d)^2 in grid units
            candidates = {i for i, x in enumerate(a)
                          if x >= threshold or ((threshold-x)*d)**2 <= band2}
            truth = set(top_ids([d*x+n*y for x, y in zip(a, b)], K))
            assert truth <= candidates and previous <= candidates
            if (gap*d)**2 > band2:
                assert truth == set(ranked[:K])
                certified[j] += 1
            counts[j] += len(candidates)
            previous = candidates
    assert counts[0] == K*trials and certified[0] > 0
    assert EXPERTS-2 < counts[4]/trials <= EXPERTS and counts[-1] == trials*EXPERTS
    assert 0 < certified[1] < trials and certified[4:] == [0]*5

    # All rows have norm one. At equality the lower-ID outsider wins the tie.
    weights = [(1, 0)]*9+[(0, -1), (0, 1)]
    early = [dot(w, (10, 1)) for w in weights]
    for shift, expected in ((F(3, 4), 10), (F(1), 9), (F(5, 4), 9)):
        true = [dot(w, (10, 1-shift)) for w in weights]
        assert top_ids(early, K)[-1] == 10 and top_ids(true, K)[-1] == expected
        assert (2 > 2*shift) == (expected == 10)
    strict = equal = flips = 0
    for x0, h, w0, w1 in product(range(-3, 4), repeat=4):
        gap = abs((w1-w0)*x0)
        band = 2*max(abs(w0), abs(w1))*abs(h)
        same = (w0*x0 >= w1*x0) == (w0*(x0+h) >= w1*(x0+h))
        if gap > band:
            assert same
            strict += 1
        if gap == band:
            equal += 1
            flips += not same
    assert (strict, equal, flips) == (500, 285, 18)
    print("  Drift r         " + " ".join(f"{str(r):>7}" for r in drifts))
    print("  Mean candidates " + " ".join(f"{c/trials:7.2f}" for c in counts))
    print(f"  Candidate recall 100% across {trials*len(drifts)*K:,} true winners, "
          "top-10 flips at gap = 2*delta")


def hidden_count(size, gbps, window, latency=0):
    return max(0, (window-latency)*1000*gbps // size)


def transfer_ledger():
    q4k, q5k, q51, q80 = F(144, 256), F(176, 256), F(24, 32), F(34, 32)
    sizes = [int(H*FF*(2*gate+down)) for gate, down in ((q4k, q51), (q4k, q80), (q5k, q80))]
    v3 = 3*7168*2048
    sizes.extend((v3 + 4*(v3//128**2), 3*4096*2048*17//32))
    assert sizes == [3072000, 3584000, 3993600, 44050944, 13369344]
    expected_ns = [(233257, 122880, 61440), (272134, 143360, 71680),
                   (303235, 159744, 79872), (3344795, 1762038, 881019),
                   (1015136, 534774, 267387)]
    expected_hidden = [(1, 2, 4), (0, 1, 3), (0, 1, 3), (0, 0, 0), (0, 0, 0)]
    print("  Expert                 bytes     transfer us at 13.17 / 25 / 50 GB/s   hidden in 250 us")
    names = ('QFN Q4_K/Q5_1', 'QFN Q4_K/Q8_0', 'QFN Q5_K/Q8_0', 'DeepSeek-V3', 'V4-Flash')
    for name, size, ns, want in zip(names, sizes, expected_ns, expected_hidden, strict=True):
        times = [size/(1000*v) for v in LINKS]
        counts = tuple(hidden_count(size, v, 250) for v in LINKS)
        assert tuple(round(1000*t) for t in times) == ns and counts == want
        for t, v, n in zip(times, LINKS, counts):
            assert 1000*v*t == size and n*t <= 250 < (n+1)*t
            for misses in (0, 1, K):
                assert min(misses, n) == sum(i*t <= 250 for i in range(1, misses+1))
        print(f"  {name:16} {size:12,}     " + " / ".join(f"{float(t):8.3f}" for t in times)
              + "          " + "/".join(map(str, counts)))
    return sizes


def union_size(p, batch):
    return math.fsum(1-(1-x)**batch for x in p)


def absence_bounds(p, batch, unit):
    """Outward-rounded fixed-point exponentiation encloses (1-p)^batch."""
    lo, hi = math.floor((1-p)*unit), math.ceil((1-p)*unit)
    lower = upper = unit
    while batch:
        if batch & 1:
            lower = lower*lo//unit
            upper = -(-upper*hi//unit)
        lo, hi = lo*lo//unit, -(-hi*hi//unit)
        batch >>= 1
    return lower, upper


def zipf_occupancy():
    c = 9 / sum(F(1, i) for i in range(2, EXPERTS+1))
    exact_p = [min(F(1), c/i) for i in range(1, EXPERTS+1)]
    assert sum(exact_p) == K and exact_p[0] == 1 > exact_p[1]
    p = list(map(float, exact_p))
    ends = list(accumulate(p))
    ends[-1] = K
    batches = (1, 4, 8, 16, 64, 512)
    means = [union_size(p, b) for b in batches]
    expected = (10000000, 30285675, 51743084, 86323943, 214068374, 476970854)
    unit = 1 << 64
    for b, mean, millionths in zip(batches, means, expected):
        lower, upper = zip(*(absence_bounds(x, b, unit) for x in exact_p))
        lo, hi = EXPERTS-F(sum(upper), unit), EXPERTS-F(sum(lower), unit)
        assert round(lo*10**6) == round(hi*10**6) == round(mean*10**6) == millionths
    gains = [b*K/u for b, u in zip(batches, means)]
    assert round(gains[-1], 2) == 10.73
    exact_hit = sum(exact_p[:32])/K
    hit = float(exact_hit)
    assert round(exact_hit*10**7) == 5732464

    # Systematic sampling gives each interval its inclusion probability, with
    # exactly K distinct intervals per independent uniform. Reuse batch prefixes.
    rng, trials = random.Random(131), 256
    sums = dict.fromkeys(batches, 0)
    hot = 0
    for _ in range(trials):
        seen = set()
        for token in range(1, batches[-1]+1):
            u = rng.random()
            ids = [bisect_right(ends, j+u) for j in range(K)]
            assert len(set(ids)) == K and ids[-1] < EXPERTS
            seen.update(ids)
            hot += bisect_right(ids, 31)
            if token in sums:
                sums[token] += len(seen)
    measured = [sums[b]/trials for b in batches]
    observed_hit = hot/(trials*batches[-1]*K)
    assert all(abs(a-b) < 1 for a, b in zip(means, measured))
    assert abs(observed_hit-hit) < .001
    print("  Batch B        " + " ".join(f"{b:8}" for b in batches))
    print("  Zipf-1 U(B)    " + " ".join(f"{u:8.2f}" for u in means))
    print("  Monte Carlo    " + " ".join(f"{u:8.2f}" for u in measured))
    print(f"  Weight reuse {gains[-1]:.2f}x at B=512, static top-32 hit rate {hit:.2%} "
          f"(sample {observed_hit:.2%})")
    return means[-1]


def cache_hits(stream):
    lru = OrderedDict()
    static = dynamic = 0
    for i in stream:
        static += i < 32
        if i in lru:
            dynamic += 1
            lru.move_to_end(i)
        else:
            lru[i] = None
            if len(lru) > 32:
                lru.popitem(last=False)
    return static, dynamic


def routing():
    title(1, "Lookahead routing, async prefetch, occupancy and local EP reduction (13A)")
    drift_sweep()
    sizes = transfer_ledger()
    u512 = zipf_occupancy()
    phases = (32+32*(phase%2)+j%32 for phase in range(4) for j in range(10000))
    assert cache_hits(phases) == (0, 39872)
    assert cache_hits(32+i%33 for i in range(10000)) == (0, 0)
    vector = 4*H
    prefill, decode = 168257*vector, 24*K*vector
    assert (K*vector//vector, prefill, decode) == (10, 1722951680, 2457600)
    values = (2**24, 1, -2**24, 0)
    canonical = word(fold32(values))
    shard = word(fold32([fold32(values[::2]), fold32(values[1::2])]))
    assert (canonical, shard) == (0x00000000, 0x3f800000)
    print("  Phase shift: static 0/40,000, LRU 39,872/40,000 (99.68%). Cycle of 33: LRU 0/10,000")
    print(f"  EP {K}x on one shard, prefill {prefill:,} B, decode {decode:,} B/GPU. "
          f"Canonical 0x{canonical:08x}, shard 0x{shard:08x}")
    return sizes, u512, vector


def digits(x):
    assert abs(x) < 256**3
    sign = -1 if x < 0 else 1
    return tuple(sign*((abs(x) >> shift) & 255) for shift in (16, 8, 0))


def slice_block(rows, cols, chunk, reverse=False, triangular=False):
    """Multiply a batch of rows by columns with aligned three-digit grids."""
    inner = len(rows[0])
    assert 1 <= chunk <= 64 and all(len(v) == inner for v in (*rows, *cols))
    result = [[0]*len(cols) for _ in rows]
    starts = range(0, inner, chunk)
    for start in reversed(starts) if reverse else starts:
        # Transpose digits into three planes for each row and column of this tile.
        left = [list(zip(*map(digits, row[start:start+chunk]))) for row in rows]
        right = [list(zip(*map(digits, col[start:start+chunk]))) for col in cols]
        for s, t in product(range(3), repeat=2):
            if triangular and s+t >= 3:
                continue
            for i, a in enumerate(left):
                for j, b in enumerate(right):
                    z = fold32(map(mul, a[s], b[t]))
                    result[i][j] += int(z) << (8*(4-s-t))
    return result


def slice_gemm():
    intmax = 2**31-1
    for digit, budget in ((64, 524287), (127, 133144), (128, 131071)):
        assert intmax//digit**2 == budget and budget*digit**2 <= intmax < (budget+1)*digit**2
    for digit, total in ((255, 4161600), (511, 16711744), (512, 2**24)):
        assert fold32([digit**2]*64) == 64*digit**2 == total <= 2**24
    assert 16*1023**2 <= 2**24 and 17*1023**2 == 17790993
    assert fold32([1023**2]*17) == 17790992
    rng = random.Random(132)
    rows = [[rng.randrange(1-2**24, 2**24) for _ in range(65)] for _ in range(8)]
    cols = [[rng.randrange(1-2**24, 2**24) for _ in range(65)] for _ in range(4)]
    # Different row/column block exponents, lossless split-K subtotal merges.
    oracle = [[sum(F(x, 2**(16+i))*F(y, 2**(20-j)) for x, y in zip(a, b))
               for j, b in enumerate(cols)] for i, a in enumerate(rows)]
    comparisons = 0
    for batch, chunk, reverse in product((1, 2, 4, 8), (7, 17, 64), (False, True)):
        for first in range(0, len(rows), batch):
            tile = slice_block(rows[first:first+batch], cols, chunk, reverse)
            for i, row in enumerate(tile, first):
                for j, got in enumerate(row):
                    assert F(got, 2**(36+i-j)) == oracle[i][j]
                    comparisons += 1
    unit = 2**16
    a, b = (unit+1, -(unit+2)), (unit+1, unit)
    pairs = list(product(range(3), repeat=2))
    assert (len(pairs), sum(s+t < 3 for s, t in pairs)) == (9, 6)
    full = slice_block([a], [b], 1)[0][0]
    assert F(full, unit**2) == F(1, 2**32) and f32(full/unit**2) == 2**-32
    assert slice_block([a], [b], 2, triangular=True) == [[0]]
    small = F(f32(1e-6))
    high = (10**6).bit_length()
    low = -(small.denominator.bit_length()-1)
    assert small == F(8796093, 2**43) and (high, low) == (20, -43)
    needed = (high-low+7)//8
    for slices, expected in ((3, 0), (7, None), (8, small)):
        grid = F(2)**(high-8*slices)
        restored = [(F(x)//grid)*grid for x in (10**6, small)]
        result = dot(restored, (0, 1))
        if expected is None:
            assert result != small
        else:
            assert result == expected
    assert needed == 8 and comparisons == 768
    print("  INT32 budgets 133,144 symmetric / 131,071 signed INT8. At K=17, 10 magnitude bits lose 1")
    print(f"  Nine pairs match {comparisons} GEMM entries across batch/chunk/merge orders. "
          "Cancellation: nine pairs 2^-32, six pairs 0")
    print("  Exponent spread 1e6 / binary32(1e-6): three slices drop the small term, eight recover it")


def lattice(bits, exponent_bits, fraction_bits):
    sign = bits >> (exponent_bits+fraction_bits)
    bias_mask = (1 << exponent_bits)-1
    exponent = (bits >> fraction_bits) & bias_mask
    fraction = bits & ((1 << fraction_bits)-1)
    if exponent == bias_mask:
        return None
    units = ((1 << fraction_bits | fraction) << (exponent-1)) if exponent else fraction
    return -units if sign else units


def check_16bit(eb, fb, quantum, finite, max_units, limbs, capacity):
    values = set()
    count = 0
    for u in range(65536):
        raw = from_word(u << 16) if eb == 8 else HALF.unpack(u.to_bytes(2, 'little'))[0]
        value = lattice(u, eb, fb)
        if value is None:
            assert not math.isfinite(raw)
            continue
        assert math.ldexp(raw, -quantum) == value
        count += 1
        values.add(value)
    assert count == finite and len(values) == finite-1 and max(values) == -min(values) == max_units
    assert (2**(64*limbs-1)-1)//max_units == capacity


def round_fp32_units(total):
    """Nearest-even binary32 word of the exact integer total times 2^-149."""
    mag = abs(total)
    shift = max(0, mag.bit_length()-24)
    hi, rem = divmod(mag, 1 << shift)
    twice = 2*rem
    if twice > 1 << shift or (twice == 1 << shift and hi & 1):
        hi += 1
    if hi == 1 << 24:
        hi >>= 1
        shift += 1
    payload = min(0x7f800000, (shift << 23)+hi)
    return payload | ((total < 0) << 31)


def shuffled_sums():
    rng = random.Random(133)
    # Merge signed fixed-width packets as integers, including carry across limbs.
    for case in range(384):
        window = case % 2 == 0
        if window:
            xs = [f32(math.ldexp(rng.uniform(1, 2), rng.randrange(-24, 16)) *
                      rng.choice((-1, 1))) for _ in range(K)]
            xs[:3] = [2**16, 2**-24+2**-47, -2**16]
            q, width = -47, 16
        else:
            xs = [from_word((rng.getrandbits(1)<<31) | rng.randrange(0x7f800000)) for _ in range(K)]
            q, width = -149, 40
        units = [lattice(word(x), 8, 23) for x in xs]
        shift = q+149
        assert all((u >> shift) << shift == u for u in units)
        terms = [u >> shift for u in units]
        exact = sum(map(F, xs))
        target = round_fp32_units(sum(units))
        # Independently check nearest/even against adjacent FP32 words.
        mag = target & 0x7fffffff
        if mag < 0x7f800000:
            error = abs(abs(exact)-F(from_word(mag)))
            for neighbor in (mag-1, mag+1):
                if 0 <= neighbor < 0x7f800000:
                    other = abs(abs(exact)-F(from_word(neighbor)))
                    assert error < other or (error == other and not mag & 1)
        else:
            assert abs(exact) >= 2**128-2**103
        for ranks in (1, 2, 4, 7):
            rng.shuffle(terms)
            packets = [sum(terms[i::ranks]).to_bytes(width, 'little', signed=True) for i in range(ranks)]
            rng.shuffle(packets)
            merged = sum(int.from_bytes(packet, 'little', signed=True) for packet in packets)
            assert merged*F(2)**q == exact and round_fp32_units(merged << shift) == target
    assert round_fp32_units(0) == 0 and round_fp32_units(1) == 1
    assert round_fp32_units((2**24+1) << 125) == word(1)
    assert round_fp32_units((2**24+3) << 125) == word(1)+2
    assert round_fp32_units((2**128-2**103) << 149) == 0x7f800000


def two_sum(a, b):
    s = f32(a+b)
    v = f32(s-a)
    u = f32(s-v)
    return s, f32(f32(a-u)+f32(b-v))


def add_pair(x, y):
    s, e = two_sum(x[0], y[0])
    return two_sum(s, f32(e+f32(x[1]+y[1])))


def arithmetic():
    title(2, "Exact Ozaki slice GEMM and commutative superaccumulators (13B)")
    slice_gemm()
    half_max, bf_max = 2047 << 29, 255 << 253
    check_16bit(5, 10, -24, 63488, half_max, 1, 8392706)
    check_16bit(8, 7, -133, 65280, bf_max, 5, 289360691352306692)
    assert 8392706 >= 2**23 and (bf_max << 58).bit_length()+1 == 320
    assert (bf_max << 59).bit_length()+1 == 321
    window_max = 2**16 * 2**47
    assert (2**127-1)//window_max == 2**64-1 and (K*window_max).bit_length()+1 == 68
    shuffled_sums()
    wire = 16*H
    sparse = (3, 3, 2, 2)
    assert wire == 40960 == 4*4*H and F(K*4*H, wire) == F(5, 2)
    for r in range(1, K+1):
        assert (wire < r*4*H) == (r > 4)
    assert (len(sparse)*wire, sum(sparse)*4*H) == (163840, 102400)
    rng = random.Random(134)
    for _ in range(4096):
        a, b = (from_word((rng.getrandbits(1)<<31) | rng.randrange(0x7f000000)) for _ in range(2))
        s, e = two_sum(a, b)
        assert F(s)+F(e) == F(a)+F(b)
    a, b = -3*2**103, from_word(0x7f7fffff)
    s, e = two_sum(a, b)
    assert word(s) == 0x7f7ffffe and math.isinf(f32(s-a)) and math.isnan(e)
    x, y, z = (1, 2**-25), (-1, -2**-25), (2**-50, 0)
    assert add_pair(add_pair(x, y), z) == z and add_pair(x, add_pair(y, z)) == (0, 0)
    print("  Finite patterns: FP16 63,488, BF16 65,280. One limb covers 8,392,706 FP16 terms. "
          "BF16 needs 320 / 321 bits at 2^58 / 2^59")
    print(f"  Windowed FP32: 2^64-1 terms in two limbs, {wire:,} B, tie at r=4, 2.5x at r=10. "
          "Split (3,3,2,2): 163,840 vs 102,400 B")
    print("  384 ten-term FP32 rows survive shuffled partitions. TwoSum overflow: finite s, NaN error. "
          "Two-float trees give 2^-50 and 0")
    return wire


def ordered_key(x):
    u = word(x if x != 0 else 0.0)
    return u ^ (0xffffffff if u >> 31 else 0x80000000)


def online_softmax(rows, ranks):
    """Merge local (maximum, shifted mass) summaries before the final FP32 cast."""
    m, s = -math.inf, 0
    for ids in ranks:
        if ids:
            local = max(rows[i] for i in ids)
            mass = math.fsum(math.exp(rows[i]-local) for i in ids)
            new = max(m, local)
            s = s*math.exp(m-new) + mass*math.exp(local-new)
            m = new
    return m, s


def distributed_topk(scores, ranks, k):
    key = lambda i: (-scores[i], i)
    winners = []
    for ids in ranks:
        local = sorted(ids, key=key)[:k]
        winners = sorted(winners+local, key=key)[:k]
    return winners


def first_passing(hi, passes):
    """First true value of a monotone predicate on the inclusive range [0, hi]."""
    assert passes(hi)
    lo = 0
    while lo < hi:
        mid = (lo+hi)//2
        if passes(mid):
            hi = mid
        else:
            lo = mid+1
    return lo


def nucleus(keys, masses, ranks, goal):
    """Largest passing FP32 key, then smallest passing global tie ID.

    goal is ceil(rho * total) in integer units of the stored weights. Only
    local predicate sums and boundary counts participate in the two searches.
    """
    cutoff = probes = 0
    for bit in reversed(range(32)):
        probe = cutoff | (1 << bit)
        mass = sum(sum(masses[i] for i in ids if keys[i] >= probe) for ids in ranks)
        if mass >= goal:
            cutoff = probe
        probes += 1
    strict = sum(sum(masses[i] for i in ids if keys[i] > cutoff) for ids in ranks)
    ties = [sorted(i for i in ids if keys[i] == cutoff) for ids in ranks]
    tie_mass = next(masses[ids[0]] for ids in ties if ids)
    quota = (goal-strict+tie_mass-1)//tie_mass
    assert strict < goal and 1 <= quota <= sum(map(len, ties))
    last = first_passing(len(keys)-1, lambda j: sum(bisect_right(ids, j) for ids in ties) >= quota)
    kept = [tuple(i for i in ids if keys[i] > cutoff or (keys[i] == cutoff and i <= last))
            for ids in ranks]
    return kept, probes


def dense_nucleus(order, masses, goal):
    total, kept = 0, []
    for i in order:
        kept.append(i)
        total += masses[i]
        if total >= goal:
            return kept
    raise AssertionError("Unreachable nucleus mass")


def check_sample(kept, reference, masses, ticket):
    # Harness inspects membership. Protocol itself needs only local prefix masses
    # to preserve the dense ID-ordered inverse CDF, even for interleaved ranks.
    ids = sorted(reference)
    assert sorted(i for part in kept for i in part) == ids
    totals = [sum(masses[i] for i in part) for part in kept]
    total = sum(totals)
    threshold = ticket*total//16
    # Rank-first sampling: the owner's interval has exactly its surviving mass.
    ends = list(accumulate(totals))
    owner = bisect_right(ends, threshold)
    local_ticket = threshold-(ends[owner]-totals[owner])
    local_cdf = list(accumulate(masses[i] for i in kept[owner]))
    selected = kept[owner][bisect_right(local_cdf, local_ticket)]
    rank_order = [i for part in kept for i in part]
    rank_cdf = list(accumulate(masses[i] for i in rank_order))
    assert selected == rank_order[bisect_right(rank_cdf, threshold)]

    token = first_passing(len(masses)-1, lambda j: sum(
        sum(masses[i] for i in part if i <= j) for part in kept) > threshold)
    index = bisect_right(list(accumulate(masses[i] for i in ids)), threshold)
    assert token == ids[index]


def penalize(score, count):
    if not count:
        return score
    repeated = f32(score*1.5 if score < 0 else score/1.5)
    return f32(f32(repeated-.5)-.25*count)


def exhaustive_sampling():
    layouts = [((0, 1), (), (2, 3, 4), (5,)), ((3, 0), (4, 1), (5,), (2,))]
    rng = random.Random(14)
    partitions = topks = minps = nuclei = max_probes = 0
    for row_index, row in enumerate(product((-1, 0, 1), repeat=6)):
        order = top_ids(row, len(row))
        m = max(row)
        keys = [ordered_key(x) for x in row]
        # Fixed global shift, FP32 exponential words, exact subsequent mass sums.
        masses = [lattice(word(f32(math.exp(x-m))), 8, 23) for x in row]
        history = [row_index%6, (row_index//6)%6, row_index%6]
        counts = Counter(history)
        dense_penalty = list(row)
        for i in sorted(set(history)):
            x = row[i]
            dense_penalty[i] = f32(f32(f32(x*1.5 if x < 0 else x/1.5)-.5)-history.count(i)*.25)
        for layout in layouts:
            ranks = list(layout)
            rng.shuffle(ranks)
            partitions += 1
            local_penalty = {i: penalize(row[i], counts[i]) for ids in ranks for i in ids}
            assert [word(local_penalty[i]) for i in range(6)] == list(map(word, dense_penalty))
            greedy = max(max(((row[i], -i) for i in ids), default=(-math.inf, 0)) for ids in ranks)
            assert (-greedy[1], word(greedy[0])) == (order[0], word(row[order[0]]))
            for k in (1, 2, 4, 6):
                assert distributed_topk(row, ranks, k) == order[:k]
                topks += 1
            maximum, mass = online_softmax(row, ranks)
            dense_mass = math.fsum(math.exp(x-m) for x in row)
            assert maximum == m and word(mass) == word(dense_mass)
            assert word(maximum+math.log(mass)) == word(m+math.log(dense_mass))
            ticket = (row_index+partitions)%16
            for alpha in (0, .25, .5, .75, 1):
                cutoff = math.log(alpha) if alpha else -math.inf
                kept = [tuple(i for i in ids if row[i]-maximum >= cutoff) for ids in ranks]
                ref = [i for i in order if math.exp(row[i]-m) >= alpha]
                check_sample(kept, ref, masses, ticket)
                minps += 1
            for numer, denom in ((1, 4), (1, 2), (9, 10), (1, 1)):
                goal = (numer*sum(masses)+denom-1)//denom
                kept, probes = nucleus(keys, masses, ranks, goal)
                check_sample(kept, dense_nucleus(order, masses, goal), masses, ticket)
                max_probes = max(max_probes, probes)
                nuclei += 1
    assert (partitions, topks, minps, nuclei, max_probes) == (1458, 5832, 7290, 5832, 32)
    print(f"  {partitions:,} row/layouts, {topks:,} top-k, {minps:,} min-p, {nuclei:,} nucleus, "
          f"{max_probes} score probes. Penalties and ID-order draws match dense")


def rejection():
    laws = [tuple(F(x, 4) for x in parts) for parts in product(range(5), repeat=4) if sum(parts) == 4]
    ranks = ((2, 0), (), (1, 3))
    positive = pairs = 0
    for p, q in product(laws, repeat=2):
        accept = [qv*min(1, pv/qv) if qv else 0 for pv, qv in zip(p, q)]
        residual = [max(0, x-y) for x, y in zip(p, q)]
        local = [sum(residual[i] for i in ids) for ids in ranks]
        reject = sum(local)
        assert reject == 1-sum(accept)
        output = accept[:]
        if reject:
            positive += 1
            for ids, part in zip(ranks, local):
                if part:
                    for i in ids:
                        output[i] += reject*(part/reject)*(residual[i]/part)
        assert tuple(output) == p
        pairs += 1
    assert (pairs, positive) == (1225, 1190)
    print(f"  Rational rejection recovers the target for {pairs:,} target/draft pairs, "
          f"{positive:,} positive residuals")


def fp32_prefix(weights, denominator, rho):
    cdf = 0
    for length, w in enumerate(weights, 1):
        cdf = f32(cdf+f32(w/denominator))
        if cdf >= rho:
            return length
    raise AssertionError("Unreachable FP32 prefix")


def sampling_witnesses():
    rows = [(F(1), F(2, 5), F(2, 5)), (F(1), F(3, 5), F(1, 5))]
    assert [max(r) for r in rows] == [1, 1] and [sum(r) for r in rows] == [F(9, 5)]*2
    assert [sum(x for x in r if x >= max(r)/2) for r in rows] == [1, F(8, 5)]
    m, z, alpha = 8388608, 8388607.5, f32(.65)
    assert f32(m+math.log(alpha)) == z and z-m < math.log(alpha)
    tail = f32(math.exp(-17))
    weights = (1, tail, tail)
    separate, grouped = fold32(weights), f32(1+f32(tail+tail))
    assert (word(separate), word(grouped)) == (0x3f800000, 0x3f800001)
    assert [fp32_prefix(weights, s, 1-2**-24) for s in (separate, grouped)] == [1, 2]
    ranks = ((0, 2), (1, 3))
    kept, _ = nucleus([ordered_key(0)]*4, [1]*4, ranks, 2)
    assert [len(ids) for ids in ranks] == [2, 2] and kept == [(0,), (1,)]
    assert set(ranks[0]) != {0, 1}
    # On a flat row the count at every passing score is the entire vocabulary.
    # Prefix counts of the four interleaved ID progressions resolve the tie.
    quota = (9*VOCAB+9)//10
    last = first_passing(VOCAB-1, lambda j: sum(max(0, (j-r)//4+1) for r in range(4)) >= quota)
    assert (VOCAB, last+1) == (248320, 223488)
    top_k = 0
    cap = 40 if top_k <= 0 else min(256, top_k)
    truncated = fp32_prefix([1]*cap, f32(cap), f32(.9))
    assert truncated == 37
    # Backend writes min(k,n) reusable slots. Model the host reading all k.
    slots = [None]*3
    stale, valid = [], []
    offset = 0
    for scores in ([20, 19, 18, 17], [0]):
        local = [(scores[i], i) for i in top_ids(scores, len(slots))]
        slots[:len(local)] = local
        valid.extend((v, offset+i) for v, i in local)
        stale.extend((v, offset+i) for v, i in slots)
        offset += len(scores)
    assert (19, 5) in stale and (19, 5) not in valid and offset == 5
    assert sorted(stale, key=lambda x: (-x[0], x[1]))[2] == (19, 5)
    assert ordered_key(-0.0) == ordered_key(0.0) and ordered_key(-1) < ordered_key(0) < ordered_key(1)
    print("  Min-p surviving masses 1 / 1.6 at equal total. FP32 additive cutoff admits 8388607.5")
    print("  [0,-17,-17] denominator trees keep 1 / 2. Interleaved quota two keeps IDs 0,1")
    print(f"  Flat QFN: all ties {VOCAB:,}, canonical {quota:,}, top_k=0 fallback {truncated} of 40. "
          "Short shard leaks stale (19, ID 5)")
    return quota


def sampling():
    title(3, "Zero-AllGather distributed vocabulary sampling (14A)")
    exhaustive_sampling()
    rejection()
    quota = sampling_witnesses()
    print("  TP4 bytes: model       rows     local       complete     ring sends   greedy / accept / top-50")
    for label, vocab, expected in (('QFN', VOCAB, (248320, 993280, 2979840)),
                                   ('DeepSeek', 129280, (129280, 517120, 1551360))):
        for rows in (1, 4, 8, 16):
            local = rows*(vocab//4)*4
            complete = 4*local
            ring = 4*3*local
            records = (8*rows, 12*rows, 8*50*rows)
            assert (local, complete, ring) == tuple(x*rows for x in expected)
            assert records == tuple(rows*x for x in (8, 12, 400))
            assert F(ring, 3*records[0]) == F(complete, records[0])
            if vocab == VOCAB:
                assert (F(complete, records[0]), F(complete, records[2])) == (124160, F(12416, 5))
            print(f"            {label:10} {rows:5} {local:10,} {complete:14,} {ring:14,}   "
                  + " / ".join(f"{v:,}" for v in records))
    print("  QFN completed-row / candidate bytes: 124,160x greedy, 2,483.2x top-50")
    return quota, 4*VOCAB


def geometry(clusters, rank):
    meta = []
    for rows in clusters:
        n = len(rows)
        center = tuple(map(sum, zip(*rows)))  # n times the empirical center
        ball = parallel = perp = 0
        for row in rows:
            squares = [(n*x-c)**2 for c, x in zip(center, row)]
            u, v = sum(squares[:rank]), sum(squares[rank:])
            ball, parallel, perp = max(ball, u+v), max(parallel, u), max(perp, v)
        meta.append((center, ball, parallel, perp))
    return meta


def cluster_search(clusters, meta, h, rank, k, projected):
    # All scores are integers. floor(sqrt(a)+sqrt(b)) equals
    # isqrt(a+b+isqrt(4*a*b)), so even equality decisions are exact.
    par2, perp2 = sum(x*x for x in h[:rank]), sum(x*x for x in h[rank:])
    bounds, offset = [], 0
    for rows, (c, ball, par, perp) in zip(clusters, meta):
        width = math.isqrt(ball*(par2+perp2))
        if projected:
            a, b = par*par2, perp*perp2
            width = min(width, math.isqrt(a+b+math.isqrt(4*a*b)))
        upper = (dot(c, h)+width)//len(rows)
        bounds.append((upper, offset, rows))
        offset += len(rows)
    winners, opened = [], 0
    for upper, offset, rows in sorted(bounds, key=lambda x: (-x[0], x[1])):
        if len(winners) == k and upper < winners[-1][0]:
            break
        local = [(dot(row, h), -(offset+i)) for i, row in enumerate(rows)]
        winners = sorted(winners+local, reverse=True)[:k]
        opened += 1
    # Dense oracle and certificate audit are separate from the pruned traversal.
    scores = [dot(row, h) for rows in clusters for row in rows]
    assert winners == [(scores[i], -i) for i in top_ids(scores, k)]
    assert opened == sum(upper >= winners[-1][0] for upper, _, _ in bounds)
    for upper, offset, rows in bounds:
        assert max(scores[offset:offset+len(rows)]) <= upper
    return opened


def cluster_fixtures():
    # 63 balanced Walsh columns have zero cross-products over 64 rows. With
    # equal-size clusters centered on distinct axes, the right Gram is diagonal.
    # The first 16 diagonal entries dominate, giving a known exact SVD projector.
    rank, dim, n = 16, 63, 64
    aligned = [1]+[0]*(dim-1)
    mixed = [int(i in (0, rank)) for i in range(dim)]
    rng = random.Random(141)
    visits = []
    for noise in (3, 24, None):
        if noise is None:
            clusters = [[[round(2**20*rng.gauss(0, 1)) for _ in range(dim)]
                         for _ in range(n)] for _ in range(rank)]
        else:
            amp = [1+i%2 if i < rank else noise for i in range(dim)]
            clusters = [[[(128 if i == j else 0) +
                          amp[i]*(-1 if ((i+1)&r).bit_count()%2 else 1)
                          for i in range(dim)] for r in range(n)] for j in range(rank)]
            energy = [n*(128**2*(i < rank)+rank*a*a) for i, a in enumerate(amp)]
            assert min(energy[:rank]) > max(energy[rank:])
        meta = geometry(clusters, rank)
        for k, h in product((1, 50), (aligned, mixed)):
            ball, svd = (cluster_search(clusters, meta, h, rank, k, project)
                         for project in (False, True))
            assert svd <= ball
            if noise is None:
                assert (ball, svd) == (rank, rank)
            elif h == aligned:
                assert (ball, svd) == ((1, 1) if noise == 3 else (rank, 1))
                if k == 50:
                    visits.append((ball, svd))
    return visits


def partition_certificates():
    # In base-two logit units (T = 1/log(2)), exponentials are exact dyadics.
    opened = [F(4), F(2), F(1)]
    prefix = [F(0), *accumulate(opened)]
    a = prefix[-1]
    intervals = ((2, -2, 1), (1, -1, 0))
    lo = a+sum(n*F(2)**lower for n, lower, _ in intervals)
    hi = a+sum(n*F(2)**upper for n, _, upper in intervals)
    assert (lo, hi) == (8, 12)
    group = fixed = 0
    uniforms = [F(2*i+1, 256) for i in range(128)]
    for z in product(range(-2, 2), range(-2, 2), range(-1, 1)):
        unseen = [F(2)**v for v in z]
        total = a+sum(unseen)
        assert lo <= total <= hi
        dense_cdf = list(accumulate(opened+unseen))
        # Check every conditional draw independently of the group draw. Within
        # the opened group, scaling v by A/Z takes it into the dense CDF.
        dense_prob_cdf = [endpoint/total for endpoint in dense_cdf]
        for v in uniforms:
            conditional = bisect_right(prefix[1:], v*a)
            assert conditional == bisect_right(dense_prob_cdf, v*a/total)
        assert [(a/total)*(w/a) for w in opened] == [w/total for w in opened]
        for u in uniforms:
            group_cert = u*hi < a
            group += group_cert
            if group_cert:
                assert u < a/total
            elif u*lo >= a:
                assert u >= a/total
            # Dense refinement retains the original u. A tighter, fixed-token
            # certificate can also identify a known prefix bin without refinement.
            dense_id = bisect_right(dense_cdf, u*total)
            for j, (left, right) in enumerate(zip(prefix, prefix[1:])):
                if left <= u*lo and u*hi < right:
                    assert j == dense_id and group_cert
                    fixed += 1
    assert (group, fixed) == (2400, 1376)
    return group, fixed


def lm_head():
    title(4, "Cluster and SVD top-k pruning, isotropic obstruction and exact sampling (14B)")
    visits = cluster_fixtures()
    assert visits == [(1, 1), (16, 1)]
    delta = 1e-6
    limit = math.sqrt(2*math.log(4*VOCAB/delta))
    distance = math.sqrt(2*(H-2*math.sqrt(H*math.log(2*math.comb(VOCAB, 2)/delta))))
    fraction = F(VOCAB-512, VOCAB)
    assert (round(distance/2, 6), round(2*limit, 6)) == (31.070948, 14.865875)
    assert distance/2 > 2*limit and fraction >= F(997938, 1000000)
    row = H//32*34
    dense = VOCAB*row
    metadata = 512*(H*4+4)+513*4
    budget = dense//10
    per_cluster = (VOCAB//512)*(row+4)
    allowed_rows = (budget-1-metadata)//(row+4)
    count = (budget-1-metadata)//per_cluster
    costs = (metadata+count*per_cluster, budget, metadata+(count+1)*per_cluster)
    assert (metadata, allowed_rows, count) == (5246980, 22869, 47)
    assert costs == (67340560, 67543040, 68661700) and costs[0] < costs[1] < costs[2]
    group, fixed = partition_certificates()
    print("  Aligned top-50 clusters (ball/projected): 1/1, high noise 16/1. Isotropic: 16/16")
    print(f"  QFN ball obstruction: D_min/2={distance/2:.3f} > 2L={2*limit:.3f}, "
          f"at least {float(fraction):.4%} of rows survive (delta=1e-6)")
    print(f"  Q8_0 10% cutoff {count} clusters: {costs[0]:,} < {budget:,} < {costs[2]:,} B")
    print(f"  Partition 8 <= Z <= 12: {group:,}/4,096 opened-group exits, "
          f"{fixed:,}/4,096 fixed-CDF tokens certified")
    return row, dense


def uniform_union(batch):
    return EXPERTS*(1-F(EXPERTS-K, EXPERTS)**batch)


def rooflines():
    expert_params = LAYERS*EXPERTS*3*H*FF
    bank_rate = F(77020000000, expert_params)
    q8 = F(34, 32)
    assert expert_params == 120795955200 and round(float(bank_rate), 6) == .637604
    roofs = (('MI50', F('26.8'), 1), ('RTX 3090', 142, F('.936')), ('H100', 989, F('3.35')))
    knees = []
    for name, flops, bandwidth in roofs:
        dense = q8*flops/(2*bandwidth)
        def first_knee(rate):
            t = rate*flops/(2*bandwidth)
            hi = math.ceil(t*EXPERTS/K)
            b = first_passing(hi, lambda n: n >= 1 and n*K >= t*uniform_union(n))
            assert (b-1)*K < t*uniform_union(b-1) and b*K >= t*uniform_union(b)
            return b
        knees.append((math.ceil(dense), first_knee(q8), first_knee(bank_rate)))
        alpha = F(2*H*FF, flops*10**12)
        for c, d in product((1, 7, 14, 64, 150, 512), (1, 4, 16, 32)):
            marginal = alpha*(max(c+d, dense)-max(c, dense))
            assert marginal == alpha*max(0, d-max(0, dense-c))
            assert (marginal == 0) == (c+d <= dense)
        print(f"  {name:8} first compute-limited batch (dense / routed Q8_0 / routed bank): "
              + " / ".join(f"{v:,}" for v in knees[-1]))
    assert knees == [(15, 729, 438), (81, 4127, 2477), (157, 8031, 4819)]
    return bank_rate


def race_marginals(rates, k, panels):
    """First k independent exponential clocks, i.e. weighted draws without replacement.

    At time t, prefix[j] is a probability of exactly j earlier arrivals.
    suffix[j] is a probability of at most j later arrivals (both by row index).
    Excluding i and convolving gives P(at most k-1 other clocks have rung).
    Integrate that times the arrival density of i by 8-point Gauss-Legendre.
    """
    nodes = ((.183434642495650, .362683783378362), (.525532409916329, .313706645877887),
             (.796666477413627, .222381034453375), (.960289856497536, .101228536290376))
    result = [0.0]*len(rates)
    for lo, hi in zip(panels, panels[1:]):
        for node, weight in nodes:
            for sign in (-1, 1):
                time = (lo+hi+sign*node*(hi-lo))/2
                survival = [math.exp(-w*time) for w in rates]
                prefix = []
                mass = [1.0]+[0.0]*(k-1)
                for s in survival:
                    prefix.append(mass)
                    mass = [s*mass[0]]+[s*mass[j]+(1-s)*mass[j-1] for j in range(1, k)]
                suffix = [1.0]*k
                for i in reversed(range(len(rates))):
                    s = survival[i]
                    prob = sum(map(mul, prefix[i], reversed(suffix)))
                    result[i] += (hi-lo)/2*weight*rates[i]*s*prob
                    suffix = [s*suffix[0]]+[s*suffix[j]+(1-s)*suffix[j-1] for j in range(1, k)]
    return result


def union_deltas():
    coarse = (0, 1, 2, 4, 8, 16, 32, 64)
    fine = sorted((*coarse, *((a+b)/2 for a, b in zip(coarse, coarse[1:]))))
    # Independent rational oracle on a small successive-sampling problem.
    rates = (1, 2, 3, 4)
    ref = [F(0)]*4
    for i, j in permutations(range(4), 2):
        chance = F(rates[i], sum(rates))*F(rates[j], sum(rates)-rates[i])
        ref[i] += chance
        ref[j] += chance
    assert max(abs(x-y) for x, y in zip(ref, race_marginals(rates, 2, fine))) < 1e-12
    deltas = []
    for exponent in (0, 1, 1.2):
        if exponent:
            rates = [i**-exponent for i in range(1, EXPERTS+1)]
            p = race_marginals(rates, K, fine)
            coarse_p = race_marginals(rates, K, coarse)
            assert max(abs(x-y) for x, y in zip(p, coarse_p)) < 2e-8
            assert abs(math.fsum(p)-K) < 2e-10 and all(0 < x < 1 for x in p)
        else:
            p = [K/EXPERTS]*EXPERTS
        for c, d in product((64, 128, 256, 512), (1, 4, 8, 16, 32)):
            new = math.fsum((1-x)**c*(1-(1-x)**d) for x in p)
            assert abs(union_size(p, c+d)-union_size(p, c)-new) < 2e-12
            assert 0 < new < union_size(p, d)
            if exponent == 0:
                assert abs(new-float(uniform_union(c+d)-uniform_union(c))) < 2e-12
            if (c, d) == (512, 32):
                deltas.append(new)
    assert [round(x, 5) for x in deltas] == [.00985, 3.75223, 6.16543]
    return deltas


def serving():
    title(5, "Continuous batching rooflines and chunked prefill piggybacking (15A)")
    bank_rate = rooflines()
    deltas = union_deltas()
    print("  Dense marginal latency is zero through C+D <= t. New experts at C=512, D=32 "
          "(uniform / Zipf 1.0 / 1.2): " + " / ".join(f"{x:.5f}" for x in deltas))

    bw, compute = 4*876800000000, 4*26800000000000
    total_ops = 8568422400 + 2*H*(36*16480+12*13952+48*6144)
    expert_ops = 2*LAYERS*K*3*FF*H
    context, decoders = 262144, 16
    index_row = 12*128*4
    main_row = 12*2*2*256*2
    read = main_row*(4*min(512, context//4)+context%4)+index_row*(context//4)
    assert read == 432*2**20
    def mixed_ms(chunk):
        b = chunk+decoders
        dense = max(F(4687000000, bw), F(b*(total_ops-expert_ops), compute))
        routed = max(F(77020000000, EXPERTS*bw)*uniform_union(b), F(b*expert_ops, compute))
        return 1000*(dense+routed+F(decoders*read, bw))

    # All three terms are nondecreasing. The first failure proves the chunk cap.
    fail = first_passing(512, lambda c: mixed_ms(c) > 20)
    cap = fail-1
    passing, failing = mixed_ms(cap), mixed_ms(fail)
    assert (cap, round(passing*1000), round(failing*1000)) == (33, 19903, 20153)
    assert passing <= 20 < failing

    conv = 36*3*(16+16+48)*128*4
    gdn = conv+36*48*128**2*4
    epoch8 = conv+36*48*(128**2+512+7*1028)
    h64 = 12*2*2*(256//2+8*2)
    gqa = LAYERS*2*2*256*2
    assert (gdn, epoch8, main_row+index_row//4, h64+index_row//4) == (117669888, 46054656, 26112, 8448)
    cross = []
    for state, stride in ((gdn, main_row), (epoch8, h64)):
        def difference(length):
            capacity = state+stride*length+index_row*((length+3)//4)+4*index_row
            return capacity-gqa*length
        assert stride+index_row < gqa
        length = first_passing(5000, lambda l: difference(l) < 0)
        assert difference(length-1) >= 0 > difference(length)
        cross.append(length)
        if state == gdn:
            assert (difference(length-1), difference(length)) == (24576, -49152)
    assert cross == [1631, 513]
    print(f"  16 decoders, 20 ms TPOT: C={cap} passes at {float(passing):.3f} ms, "
          f"C={fail} fails at {float(failing):.3f} ms")
    print(f"  First hybrid capacity win vs 48-layer FP16 GQA: {cross[0]:,} tokens raw, "
          f"{cross[1]} with Epoch-8 INT8 GDN and H64 INT4 QSA")
    return bank_rate, deltas, cap


def packing():
    rows, dim, heads = 320001536, 160, 16
    stride = dim//32*18
    per_page = PAGE//stride
    assert (rows*dim, rows*stride, per_page) == (51200245760, 28800138240, 45)
    mod = 20000003
    m0, m1, m2 = (2**44+x for x in (1, 3, 7))
    def hashed(x, y, z):
        bigram = x*m0 ^ y*m1
        return bigram % mod, 8*mod+(bigram ^ z*m2) % mod
    assert [hashed(0, y, z) for z, y in ((0, 0), (0, 1), (1, 0))] == [
        (0, 160000024), (3405592, 163405616), (0, 163405620)]
    bigrams, trigrams = map(set, zip(*(hashed(0, 0, z) for z in range(46))))
    assert len(bigrams) == 1 and len(trigrams) == 46 > per_page
    period = PAGE//math.gcd(PAGE, stride)
    touches = [1+(i*stride%PAGE+stride-1)//PAGE for i in range(period)]
    straddles = (rows*stride-1)//PAGE-(rows*stride-1)//math.lcm(PAGE, stride)
    assert straddles == (rows//period)*touches.count(2)+touches[:rows%period].count(2) == 6875033
    compact = F(PAGE*heads*sum(touches), period)
    padded = PAGE*heads
    assert all((i*stride)//PAGE == ((i+1)*stride-1)//PAGE for i in range(per_page))
    storage = ((rows+per_page-1)//per_page)*PAGE
    overhead = F(storage-rows*stride, rows*stride)
    assert storage == 29127254016 and round(100*overhead, 3) == F(1136, 1000)
    assert (compact, padded, compact-padded) == (66944, 65536, 1408)
    print(f"  {rows:,} x {dim} hashed table: one fixed bigram, {len(trigrams)} trigram rows, "
          f"{per_page} whole {stride} B rows/page")
    print(f"  Cold cycle-average {int(compact):,} -> {padded:,} B/token, {int(compact-padded):,} B saved, "
          f"{float(overhead):.3%} storage overhead")
    return int(compact), padded


def popularity_packing():
    # Every permutation and every prefix cache capacity, including popularity ties.
    weights = (8, 5, 5, 3, 2, 1)
    best = list(accumulate(weights))
    for order in permutations(weights):
        pages = sorted((a+b for a, b in zip(order[::2], order[1::2])), reverse=True)
        for cached in (1, 2, 3):
            assert sum(pages[:cached]) <= best[2*cached-1]
        # Sorted packing also minimizes expected cold pages for IID batch draws.
        for batch in (1, 2, 4):
            def cold_mass(layout):
                return sum(sum(weights)**batch-(sum(weights)-p)**batch for p in layout)
            assert cold_mass(pages) >= cold_mass((13, 8, 3))

    pairings = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
    # Singleton padding changes PMI through its marginals, yet every packing
    # charges exactly one read per singleton. R15's second trace has only pairs.
    fixtures = [({(0, 1): 20, (0, 2): 30, (1, 3): 30, (2,): 50, (3,): 50},
                 180, (240, 200, 260)),
                ({(0, 1): 100, (2, 3): 1, (0, 2): 20, (1, 3): 20},
                 141, (181, 242, 282))]
    for counts, windows, expected in fixtures:
        assert sum(counts.values()) == windows
        marginal = Counter()
        for items, n in counts.items():
            for i in items:
                marginal[i] += n
        # The common factor and the logarithm preserve the ordering of PMI.
        lift = {pair: F(counts.get(pair, 0)*windows, marginal[pair[0]]*marginal[pair[1]])
                for layout in pairings for pair in layout}
        def page_reads(layout):
            page = {i: n for n, pair in enumerate(layout) for i in pair}
            return sum(n*len({page[i] for i in items}) for items, n in counts.items())
        costs = tuple(map(page_reads, pairings))
        greedy_costs = {cost for layout, cost in zip(pairings, costs)
                        if any(lift[p] == max(lift.values()) for p in layout)}
        assert costs == expected
        assert (greedy_costs, min(costs)) == (({240}, 200) if windows == 180 else ({242}, 181))
    print("  720 popularity permutations checked. Greedy PMI / optimum: "
          "240 / 200 reads (180 windows), 242 / 181 reads (141 windows)")


def ple():
    title(6, "PLE 4 KiB packing, hash obstruction, cache optimality and Layer-0 overlap (15B)")
    compact, padded = packing()
    popularity_packing()
    capacities = []
    for rate in (F(3), F(7), *LINKS[:2]):
        pages = hidden_count(PAGE, rate, window=200, latency=80)
        completion = lambda n: 80+n*PAGE/(1000*rate)
        assert completion(pages) <= 200 < completion(pages+1)
        capacities.append(pages)
        if rate == 3:
            assert completion(87) == F('198.784') and completion(88) == F(75056, 375)
    assert capacities == [87, 205, 385, 732]
    print("  Layer-0 zero-stall pages at 3 / 7 / 13.17 / 25 GB/s: 87 / 205 / 385 / 732. "
          "Page 88 at 3 GB/s finishes at 200.149 us")
    return compact, padded, capacities


def summary(route, wire, sample, head, batch, pages):
    title(7, "End-to-end Tracks 13-15 summary cross-check")
    sizes, u512, vector = route
    quota, full_logits = sample
    row, dense_head = head
    bank_rate, new, cap = batch
    compact, padded, budgets = pages
    # Native mixed expert bank vs the rounded R15 projection input.
    bank = EXPERTS*dot(sizes[:3], (43, 4, 1))
    modeled = bank_rate*LAYERS*EXPERTS*3*H*FF
    assert bank == 77017907200 and modeled == 77020000000
    assert round(F(bank, 10**9), 2) == F(modeled, 10**9)
    assert wire == 4*vector and K*vector == 102400
    single_cold = bank*K//EXPERTS
    batched_cold = bank*u512/(EXPERTS*512)
    assert single_cold == 1504256000 and round(single_cold/batched_cold, 2) == 10.73
    assert full_logits//4*row == dense_head and quota*10 == 9*(full_logits//4)
    assert dense_head == 675430400 and row == vector*34//128
    assert padded == 16*PAGE and compact-padded == 16*(90-math.gcd(90, PAGE))
    # Both consumers charge the same serial link byte budget after setup.
    for v, n in zip(LINKS[:2], budgets[2:]):
        assert n*PAGE <= 120*1000*v < (n+1)*PAGE
        assert hidden_count(sizes[0], v, 250) == (250*1000*v)//sizes[0]
    extra_mb = [float(modeled)*u/EXPERTS/10**6 for u in new]
    assert [round(x) for x in extra_mb] == [1, 564, 927] and cap+16 == 49
    print(f"  43/4/1 native formats give {bank:,} B across 48 expert banks, "
          f"rounding to {float(modeled/10**9):.2f} GB in the roofline")
    print(f"  At C=512, D=32 the rounded bank adds {extra_mb[0]:.2f} / {extra_mb[1]:.0f} / "
          f"{extra_mb[2]:.0f} MB. The 20 ms stress case admits {cap+16} mixed rows")
    print(f"  One Q8_0 head row {row:,} B, full head {dense_head:,} B, FP32 logits "
          f"{full_logits:,} B. Packed PLE {padded:,} B/token")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN MoE prefetch, distributed sampling and serving verification | synthetic operands | logical bytes")
    route = routing()
    wire = arithmetic()
    sample = sampling()
    head = lm_head()
    batch = serving()
    pages = ple()
    summary(route, wire, sample, head, batch, pages)
    print("\nPASS  All seven sections verified.")


if __name__ == "__main__":
    main()
