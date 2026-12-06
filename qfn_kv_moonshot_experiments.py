#!/usr/bin/env python3
"""Deterministic QFN KV-cache witnesses. Run with Python 3.10+.

Traffic figures count tightly packed logical operands. Each exactness test
specifies a reduction order, rounding contract and consumer representation.
The script needs no data files and performs no device or model inference.
"""

import math
import random
import struct
from functools import lru_cache
from itertools import groupby
from operator import add, mul

D, N, LAYERS, OWNERS, HEADS = 256, 262144, 12, 2, 12
TOP, POOL, TILE = 512, 4, 64
ORIGIN = N - 16
MIB, GIB = 1 << 20, 1 << 30
F32, F16, U32, U16 = (struct.Struct("<" + code) for code in "feIH")
FP16_PAIR = 2 * D * F16.size
REGIMES = ("correlated", "divergent", "diffuse")
FORMATS = ("BF16", "FP16", "SingleQ8")


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def half(x):
    return F16.unpack(F16.pack(x))[0]


def word(x):
    return U32.unpack(F32.pack(x))[0]


@lru_cache(maxsize=None)
def vector_format(n, code="f"):
    return struct.Struct(f"<{n}{code}")


def round_vector(xs):
    fmt = vector_format(len(xs))
    return fmt.unpack(fmt.pack(*xs))


def add32(xs, ys):
    fmt = vector_format(len(xs))
    return fmt.unpack(fmt.pack(*map(add, xs, ys)))


def groups(xs, size):
    return (xs[i:i + size] for i in range(0, len(xs), size))


def dot(xs, ys):
    return sum(map(mul, xs, ys))


def sigmoid(x):
    return f32(1 / (1 + math.exp(-x)))


def softmax(logits):
    peak = max(logits)
    weights = [math.exp(x - peak) for x in logits]
    den = math.fsum(weights)
    return [w / den for w in weights]


def bitdiff(a, b):
    assert len(a) == len(b)
    return (int.from_bytes(a, "little") ^ int.from_bytes(b, "little")).bit_count()


def header(title, columns):
    print(f"\n{title}\n  {columns}")


# KVMTPCrossRowUnionAndPrefill. One causal chain per target overlap.
def frontier(r):
    return ORIGIN + r + 1


def pool_rows(rho):
    rng = random.Random(4093 + round(100 * rho))
    rows = [sorted(rng.sample(range(ORIGIN // POOL), TOP))]
    keep = round(TOP * rho)
    for r in range(1, 16):
        prev = set(rows[-1])
        chosen = set(rng.sample(rows[-1], keep))
        limit, tail = divmod(frontier(r), POOL)
        if tail == 0:
            chosen.add(limit - 1)  # Include the pool just completed by this row.
        while len(chosen) < TOP:
            p = rng.randrange(limit)
            if p not in prev:
                chosen.add(p)
        assert len(chosen & prev) == keep and max(chosen) < limit
        rows.append(sorted(chosen))
    return rows


def row_events(row, r):
    for p in row:
        yield POOL * p, POOL
    end = frontier(r)
    for t in range(end - end % POOL, end):
        yield t, 1


def union_masks(rows):
    masks = {}
    for r, row in enumerate(rows):
        for event in row_events(row, r):
            masks[event] = masks.get(event, 0) | (1 << r)
    return sorted(masks.items())


def native_token(t):
    p, lane = divmod(t, POOL)
    return POOL * (((p * 37) ^ (p >> 5)) % 64) + lane


def staged_events(events, loads):
    # A causal tail can overlap a later full pool. Only fetch its token once.
    for _, records in groupby(events, key=lambda item: item[0][0] // POOL):
        staged = {}
        for (t, width), mask in records:
            for pos in range(t, t + width):
                if pos not in staged:
                    staged[pos] = native_token(pos)
            yield staged[t], width, mask
        loads.append(len(staged))


def main_bank(dense):
    rng = random.Random(6382 if dense else 917)
    if dense:
        keys = [[half(rng.gauss(0, 1)) for _ in range(D)] for _ in range(256)]
        values = [[half(rng.gauss(0, 1)) for _ in range(D)] for _ in keys]
        prototypes = range(256)
    else:
        keys = [[half(rng.uniform(-1, 1)) for _ in range(D)] for _ in range(64)]
        values = [[half(rng.gauss(0, 1)) for _ in range(2)] for _ in keys]
        prototypes = [(13 * p + 7 * j) % 64 for p in range(64) for j in range(4)]
    bank = []
    for _ in range(2 if dense else 16):
        heads = []
        for _ in range(HEADS):
            q = [f32(rng.gauss(0, 1) if dense else rng.uniform(-2, 2)) for _ in range(D)]
            logits = [f32(dot(k, q) / 16) for k in keys]
            peak = max(logits)
            weights = [f32(math.exp(f32(x - peak))) for x in logits]
            products = [(w, *round_vector([w * x for x in v])) for w, v in zip(weights, values)]
            singles = [products[i] for i in prototypes]
            pools = []
            for a, b, c, d in groups(singles, POOL):
                pools.append(add32(add32(add32(a, b), c), d))
            heads.append((singles, pools))
        bank.append(heads)
    return bank


def replay(schedule, bank, row_ids, dense):
    # Each row retains its own 64-token partition and its own normalizer.
    width = 1 + (D if dense else 2)
    zero = (0.,) * width
    partial = {r: [zero] * HEADS for r in row_ids}
    totals = {r: [zero] * HEADS for r in row_ids}
    counts = dict.fromkeys(row_ids, 0)
    for token, size, mask in schedule:
        pool = size == POOL
        idx = token // POOL if pool else token
        while mask:
            bit = mask & -mask
            r = bit.bit_length() - 1
            mask -= bit
            counts[r] += size
            part = partial[r]
            for h, planes in enumerate(bank[r]):
                part[h] = add32(part[h], planes[pool][idx])
            if counts[r] % TILE == 0:
                totals[r] = [add32(a, b) for a, b in zip(totals[r], part)]
                partial[r] = [zero] * HEADS
    outputs = []
    for r in row_ids:
        assert counts[r] == TOP * POOL + frontier(r) % POOL
        out = bytearray()
        for h, (a, b) in enumerate(zip(totals[r], partial[r])):
            den, *pv = add32(a, b)
            base = round_vector([v / den for v in pv])
            if dense:
                gated = (x * sigmoid(((j + h + r) % 15 - 7) / 4) for j, x in enumerate(base))
            else:
                # Signed powers of two expand two FP32 V lanes exactly over 256 coordinates.
                gated = (base[j % 2] * (-1 if j & 2 else 1) * 2 ** ((j // 4) % 3 - 1)
                         * sigmoid(((h + r + j) % 17 - 8) / 8) for j in range(D))
            out.extend(vector_format(D).pack(*gated))
        assert len(out) == HEADS * D * F32.size
        outputs.append(out)
    return outputs


def row_reference(row, r, bank, dense=False):
    schedule = ((native_token(t), size, 1 << r) for t, size in row_events(row, r))
    return replay(schedule, bank, [r], dense)[0]


def index_fixture(rows):
    # A planted top-512 in a 128-coordinate bank. Every row has four query
    # heads. Only its membership lane and one noise lane affect a query.
    masks = [0] * (N // POOL)
    for r, row in enumerate(rows):
        for p in row:
            masks[p] |= 1 << r
    gain = f32(1 / math.sqrt(128))
    limits = [frontier(r) // POOL for r in range(len(rows))]
    refs, sparse = [], []
    for r, limit in enumerate(limits):
        qs = [[0.] * 128 for _ in range(4)]
        for h, q in enumerate(qs):
            q[r], q[16] = 1 + h / 8, (h + 1 + r / 16) / 128
        full, fast = [], []
        for hot in range(2):
            for noise in range(16):
                key = [0.] * 128
                key[r], key[16] = hot * 4 - 1, noise - 7
                literal = shared = 0.
                for h, q in enumerate(qs):
                    literal = f32(literal + max(0., f32(dot(q, key))))
                    score = (hot * 4 - 1) * (1 + h / 8) + (noise - 7) * (h + 1 + r / 16) / 128
                    shared = f32(shared + max(0., f32(score)))
                full.append(word(literal * gain))
                fast.append(word(shared * gain))
        ref = [full[16 * ((masks[p] >> r) & 1) + (p & 15)] for p in range(limit)]
        cut = min(full[16:])
        assert cut > max(full[:16]) and [p for p, x in enumerate(ref) if x >= cut] == rows[r]
        refs.append(ref)
        sparse.append(fast)
    return masks, limits, refs, sparse


def shared_scores(m, fixture):
    masks, limits, refs, sparse = fixture
    seen = [0] * m
    flips = 0
    for p in range(limits[m - 1]):
        membership, noise = masks[p], p & 15
        for r in range(m):
            if p < limits[r]:
                actual = sparse[r][16 * ((membership >> r) & 1) + noise]
                flips += (actual ^ refs[r][p]).bit_count()
                seen[r] += 1
    assert seen == limits[:m] and flips == 0
    return flips, 32 * sum(seen)


def cross_row():
    bank = main_bank(dense=False)
    expected = ((666, 973, 1581, 2796), (614, 818, 1224, 2021),
                (589, 742, 1049, 1659), (563, 665, 867, 1271))
    header("1  MTP cross-row union and indexer reuse",
           "overlap   M   pool visits / union   main MiB before / after   FP32 output flips / bits   score flips / bits")
    for rho, unions in zip((.70, .80, .85, .90), expected):
        rows = pool_rows(rho)
        refs = [row_reference(row, r, bank) for r, row in enumerate(rows)]
        index = index_fixture(rows)
        for m, expected_union in zip((2, 4, 8, 16), unions):
            events = union_masks(rows[:m])
            for r in range(m):
                trace = [event for event, mask in events if mask & (1 << r)]
                assert trace == list(row_events(rows[r], r))
            loads = []
            out = replay(staged_events(events, loads), bank, range(m), False)
            flips = sum(bitdiff(x, y) for x, y in zip(out, refs))
            bits = sum(len(x) * 8 for x in out)
            sdiff, sbits = shared_scores(m, index)
            assert flips == 0 and bits == m * HEADS * D * 32
            u = sum(size == POOL for (_, size), _ in events)
            assert u == expected_union == len(set().union(*rows[:m]))
            visits = sum(TOP * POOL + frontier(r) % POOL for r in range(m))
            unique = {p for (t, size), _ in events for p in range(t, t + size)}
            assert sum(loads) == len(unique)
            unit = FP16_PAIR * OWNERS * LAYERS
            main = visits * unit
            # Read input IDs, write packed descriptors, read them for execution.
            descriptors = len(events) * (4 + (m + 7) // 8) * LAYERS
            union = sum(loads) * unit + 2 * descriptors + 4 * TOP * m * LAYERS
            print(f"  {rho:6.2f} {m:3} {m * TOP:10,} / {u:5,} {main/MIB:13,.2f} / {union/MIB:6,.2f}"
                  f" {flips:13} / {bits:9,} {sdiff:8} / {sbits:10,}")
            if (rho, m) == (.8, 16):
                # Two KV owners with 128 FP16 indexer lanes apiece, all layers.
                pool_bytes = OWNERS * 128 * F16.size * LAYERS
                per_row = sum(index[1]) * pool_bytes
                shared = max(index[1]) * pool_bytes
                full = m * (N // POOL) * pool_bytes
                assert (full, shared) == (6144 * MIB, 384 * MIB) and full == 16 * shared
                assert per_row == 6442229760 and main == 805896192
                assert (round(main/MIB, 2), round(union/MIB, 2)) == (768.56, 190.12)
                ratio = (main + per_row) / (union + shared)
                g6 = (2 * main + per_row) / (union + shared)
                saved = 100 * (1 - 1/ratio)
                assert (round(ratio, 2), round(saved, 2), round(g6, 2)) == (12.04, 91.69, 13.38)
                focus = (full, per_row, shared, ratio, saved, g6)
        if rho == .8:
            reverse = bitdiff(refs[0], row_reference(rows[0][::-1], 0, bank))
            assert reverse == 6147
    full, per_row, shared, ratio, saved, g6 = focus
    print(f"  M=16, 80% target (410/512 retained)   indexer MiB   {full/MIB:,.0f} full bank"
          f" / {per_row/MIB:,.3f} causal -> {shared/MIB:.0f} shared   {full/shared:.0f}x full bank")
    print(f"  Combined causal main + indexer   {ratio:.2f}x   {saved:.2f}% saved   {g6:.2f}x vs GPU G6")
    rows = pool_rows(.8)[:2]
    bank = main_bank(dense=True)
    ref = b"".join(row_reference(row, r, bank, True) for r, row in enumerate(rows))
    merged = b"".join(replay(staged_events(union_masks(rows), []), bank, range(2), True))
    flips = bitdiff(ref, merged)
    assert flips == 0 and len(ref) * 8 == 196608
    print(f"  Dense V, 2 rows x 12 heads x 256 lanes   {flips} / {len(ref)*8:,} bits differ")
    print(f"  Reversed pool order, row 0 at 80%   {reverse:,} output bits differ")


def hadamard(row):
    """Orthonormal Sylvester butterflies. H64 and H256 have dyadic scales."""
    n = len(row)
    assert n and n & (n - 1) == 0
    y = list(row)
    stride = 1
    while stride < n:
        for base in range(0, n, 2 * stride):
            for i in range(base, base + stride):
                a, b = y[i], y[i + stride]
                y[i], y[i + stride] = a + b, a - b
        stride *= 2
    scale = 1 / math.sqrt(n)
    return [x * scale for x in y]


def rope(row, position):
    out = list(row)
    for j in range(32):
        angle = position * 10000 ** (-j / 32)
        c, s = math.cos(angle), math.sin(angle)
        x, y = row[j], row[32 + j]
        out[j], out[32 + j] = c * x - s * y, s * x + c * y
    return out


def activation_signs(seed):
    """Low bits of the first 256 outputs of C++ std::mt19937_64."""
    mask = (1 << 64) - 1
    state = [seed]
    for i in range(1, 312):
        x = state[-1]
        state.append((6364136223846793005 * (x ^ (x >> 62)) + i) & mask)
    low = (1 << 31) - 1
    signs = []
    for i in range(D):
        pair = (state[i] & ~low) | (state[(i + 1) % 312] & low)
        x = state[(i + 156) % 312] ^ (pair >> 1) ^ (0xb5026f5aa96619e9 if pair & 1 else 0)
        state[i] = x
        x ^= (x >> 29) & 0x5555555555555555
        x ^= (x << 17) & 0x71d67fffeda60000
        x ^= (x << 37) & 0xfff7eee000000000
        x ^= x >> 43
        if i == 0:
            assert seed == 42 and x == 13930160852258120406
        signs.append(1 if x & 1 else -1)
    return signs


def q16_1(row):
    out = []
    for block in groups(row, 128):
        peak = max(map(abs, block))
        scale = f32(peak / 32767) if peak > 1e-10 else 0.
        inv = f32(1 / scale) if scale > 1e-10 else 0.
        for x in block:
            z = max(-32767., min(32767., f32(x * inv)))
            code = math.copysign(math.floor(abs(z) + .5), z)
            out.append(f32(code * scale))
    return out


def rotation_witness():
    q, v = [0.] * D, [0.] * D
    q[19], v[67] = 16., 4.
    signs = activation_signs(42)

    def sign(row):
        return [s * x for s, x in zip(signs, row)]

    def rotate(row):
        return hadamard(sign(row))

    def attention(keys, vals, query, inverse):
        logits = [f32(dot(query, k) / 16) for k in keys]
        p = softmax(logits)
        y = [f32(dot(p, col)) for col in zip(*vals)]
        if inverse:
            y = sign(hadamard(y))
        return logits, [f32(x * sigmoid(.75)) for x in y]

    keys, vals = [q, [-x for x in q]], [v, [-x for x in v]]
    ref_l, ref_y = attention(keys, vals, q, False)
    rk = [q16_1(rotate(k)) for k in keys]
    rv = [q16_1(rotate(vv)) for vv in vals]
    assert rk == [rotate(k) for k in keys] and rv == [rotate(vv) for vv in vals]
    trials = (attention(rk, rv, q, False), attention(rk, rv, rotate(q), True),
              attention(list(map(q16_1, keys)), list(map(q16_1, vals)), q, False))
    print("  CPU q16_1, seed 42       max logit error   max gated error     cosine")
    for label, (logits, y) in zip(("asymmetric", "symmetric", "rotation off"), trials):
        le = max(abs(a - b) for a, b in zip(ref_l, logits))
        oe = max(abs(a - b) for a, b in zip(ref_y, y))
        cos = dot(ref_y, y) / math.sqrt(dot(ref_y, ref_y) * dot(y, y))
        if label == "asymmetric":
            assert le == 17 and round(oe, 4) == 2.5874 and math.isclose(cos, .0625, abs_tol=1e-14)
        else:
            assert le == oe == 0. and cos == 1.
        print(f"  {label:20} {le:19.1f} {oe:17.4f} {cos:10.4f}")


def staging_fixture():
    # Logical slots become valid after both heads' K and V have been written.
    # Poison exposes accidental dependence on zero-fill. Compare every valid
    # read through a wrap against the independently staged FP32 append path.
    slots = 7
    stride = FP16_PAIR * OWNERS
    staged = bytearray(slots * stride)
    fused = bytearray([0xa5]) * len(staged)
    full, ring = vector_format(D), vector_format(D, "e")
    rng = random.Random(401)
    flips = bits = 0
    for t in range(2 * slots + 3):
        for h in range(OWNERS):
            k, v = (round_vector([rng.uniform(-2, 2) for _ in range(D)]) for _ in range(2))
            # Separate projection writes, reloads and post-RoPE FP32 K store.
            sk, sv = full.pack(*k), full.pack(*v)
            sk = full.pack(*rope(full.unpack(sk), t))
            reference = ring.pack(*full.unpack(sk)) + ring.pack(*full.unpack(sv))
            direct = ring.pack(*round_vector(rope(k, t))) + ring.pack(*v)
            start = (t % slots) * stride + h * FP16_PAIR
            staged[start:start + FP16_PAIR] = reference
            fused[start:start + FP16_PAIR] = direct
        visible = min(t + 1, slots) * stride
        flips += bitdiff(staged[:visible], fused[:visible])
        bits += visible * 8
    assert flips == 0 and bits == (sum(range(1, slots)) + (slots + 4) * slots) * stride * 8
    return flips, bits


def prefill():
    flips, bits = staging_fixture()
    ring = OWNERS * FP16_PAIR
    projected = 2 * OWNERS * D * F32.size
    staged = 2 * projected + OWNERS * D * F32.size + ring
    before, after = (b * N * LAYERS for b in (staged, ring))
    zero_init = N * ring * LAYERS
    workspace = N * projected
    assert (before, after, before - after, zero_init, workspace) == tuple(
        x * GIB for x in (36, 6, 30, 6, 1))
    saved = 100 * (before - after) / before
    assert round(saved, 2) == 83.33
    header("2  ROCm prefill at 262,144 tokens, 12 layers",
           "stream                     before GiB   after GiB    saved GiB")
    print(f"  projection and append    {before/GIB:10.0f} {after/GIB:11.0f} {(before-after)/GIB:12.0f}  ({saved:.2f}%)")
    print(f"  fresh ring zero-fill     {zero_init/GIB:10.0f} {0:11} {zero_init/GIB:12.0f}")
    print(f"  conversion capacity      {workspace/GIB:10.0f} {0:11} {workspace/GIB:12.0f}")
    print(f"  Staged vs fused, overwrite-before-read   {flips} / {bits:,} valid ring bits differ")
    print("  Chunk B    max same-chunk bytes     total selected bytes     ceiling (rounded)")
    total = sum(min(t // POOL, TOP) * POOL + t % POOL for t in range(1, N + 1))
    unit = ring * LAYERS
    assert total * unit == 13152213270528
    for b, rounded in zip((64, 128, 256, 512), (1.592, 3.159, 6.294, 12.564)):
        # With aligned chunks, choose local completed pools first. Every local
        # token can be selected since B <= 4*TOP; the causal tail is mandatory.
        one_chunk = sum(min(i // POOL, TOP) * POOL + i % POOL for i in range(1, b + 1))
        maximum = (N // b) * one_chunk
        assert b % POOL == N % b == 0 and maximum == N * (b + 1) // 2
        percent = 100 * maximum / total
        assert round(percent, 3) == rounded
        print(f"  {b:7} {maximum*unit:23,} {total*unit:24,} {percent:16.3f}%")
    rotation_witness()


# KVSplitHadamardAndGQAValueSkip. Pack the actual low-bit streams and
# reconstruct all banks used by attention from their serialized bytes.
def block_h(row):
    return [x for block in groups(row, 64) for x in hadamard(block)]


def plane(row, bits, rotate):
    raw = block_h(row) if rotate else row
    last = (1 << bits) - 1
    code_bytes = bits * 32 // 8
    stride = F16.size + code_bytes
    packet = bytearray()
    for block in groups(raw, 32):
        scale = half(max(map(abs, block)) / last)
        inv = .5 / scale if scale else 0.
        codes = [min(last, max(0, round(x * inv + last / 2))) for x in block]
        packed = sum(code << (bits * j) for j, code in enumerate(codes))
        packet.extend(F16.pack(scale))
        packet.extend(packed.to_bytes(code_bytes, "little"))
    decoded = []
    for offset in range(0, len(packet), stride):
        scale = F16.unpack_from(packet, offset)[0]
        codes = int.from_bytes(packet[offset + F16.size:offset + stride], "little")
        decoded.extend((2 * ((codes >> (bits * j)) & last) - last) * scale for j in range(32))
    assert len(decoded) == len(row) and len(packet) == len(row) // 32 * stride
    return (block_h(decoded) if rotate else decoded), len(packet)


def codec_bank(keys, values, symmetric):
    ks, vs = [], []
    for k, v in zip(keys, values):
        if symmetric:
            key, kb = plane(k, 4, True)
            val, vb = plane(v, 4, True)
            assert (kb, vb) == (144, 144)
        else:
            prefix, prefix_bytes = plane(k[:64], 8, False)
            suffix, suffix_bytes = plane(k[64:], 4, True)
            key, kb = prefix + suffix, prefix_bytes + suffix_bytes
            val, vb = plane(v, 3, True)
            assert (kb, vb) == (176, 112)
        ks.append(key)
        vs.append(val)
    return ks, vs


def transform_checks():
    basis = [[float(i == j) for j in range(64)] for i in range(64)]
    columns = [hadamard(e) for e in basis]
    assert all(abs(x) == 1/8 for col in columns for x in col)
    assert columns == list(map(list, zip(*columns)))
    assert all(dot(a, b) == float(i == j)
               for i, a in enumerate(columns) for j, b in enumerate(columns))

    def split(row):
        return list(row[:64]) + block_h(row[64:])

    # Equality on all basis vectors. Rotary pairs mix the two 32-lane halves.
    for i in range(D):
        e = [0.] * D
        e[i] = 1.
        for t in (1, 71):
            assert rope(split(e), t) == split(rope(e, t))
    probe = basis[0] + [0.] * 192
    assert block_h(rope(probe, 1)) != rope(block_h(probe), 1)


def compression_fixture():
    rng = random.Random(5291)
    keys, values = [], []
    for t in range(512):
        k = [rng.gauss(0, 1) for _ in range(D)]
        for j in (3, 35, 91, 149, 218):
            k[j] *= 8 if j < 64 else 11
        v = [max(-3.25, min(3.25, rng.gauss(0, 1))) for _ in range(D)]
        j = rng.randrange(D)
        crest = rng.uniform(4.01, 9.99)
        v[j] = 0.
        v[j] = rng.choice((-1, 1)) * math.sqrt(dot(v, v) * crest**2 / (D - crest**2))
        keys.append(list(map(half, rope(k, t))))
        values.append(list(map(half, v)))
    return keys, values


def matched_queries(keys):
    rng = random.Random(824)
    for j in range(12):
        q0 = [rng.gauss(0, .75) for _ in range(D)]
        t = rng.randrange(len(keys))
        direction = [0. if i in (3, 35, 91, 149, 218) else x for i, x in enumerate(keys[t])]
        intercept = [dot(q0, k) / 16 for k in keys]
        slope = [dot(direction, k) / 16 for k in keys]
        target = (.28, .90)[j % 2]
        lo, hi = 0., 4.
        for _ in range(30):
            mid = (lo + hi) / 2
            if softmax([a + mid * b for a, b in zip(intercept, slope)])[t] < target:
                lo = mid
            else:
                hi = mid
        q = [f32(a + mid * b) for a, b in zip(q0, direction)]
        gate = [sigmoid(rng.gauss(0, 1)) for _ in q]
        logits = [dot(q, k) / 16 for k in keys]
        probs = softmax(logits)
        assert abs(max(probs) - target) < 1e-6 and all(0 < g < 1 for g in gate)
        yield q, gate, logits, probs


def weighted(probs, columns, gate):
    return [dot(probs, c) * g for c, g in zip(columns, gate)]


def mse(a, b):
    return sum((x - y)**2 for x, y in zip(a, b)) / len(a)


def measure_codec(keys, values, queries, symmetric):
    ks, vs = codec_bank(keys, values, symmetric)
    cols, approx_cols = list(zip(*values)), list(zip(*vs))
    dv = max(max(map(abs, v)) for v in values)
    ev = max(abs(x - y) for v, vv in zip(values, vs) for x, y in zip(v, vv))
    diameters = [max(col) - min(col) for col in cols]
    abs_key_error = [sum(abs(x - y) for x, y in zip(col, approx))
                     for col, approx in zip(zip(*keys), zip(*ks))]
    errors, k_only, v_only, cancellation = [], [], [], []
    for q, g, logits, probs in queries:
        approx_logits = [dot(q, k) / 16 for k in ks]
        p = softmax(approx_logits)
        ref = weighted(probs, cols, g)
        out = weighted(p, approx_cols, g)
        ek = max(abs(x - y) for x, y in zip(approx_logits, logits))
        # The softmax Jacobian has infinity-to-one norm <= 2. Each gate <= 1.
        assert sum(abs(x - y) for x, y in zip(p, probs)) <= 2 * ek
        assert max(abs(x - y) for x, y in zip(out, ref)) <= 2 * ek * dv + ev
        # The diameter version uses the value interval for each coordinate.
        floor_loss = -math.expm1(-2 * ek)
        assert all(abs(x - y) <= floor_loss * diameter + ev <= 2 * ek * diameter + ev
                   for x, y, diameter in zip(out, ref, diameters))
        # Compare the observed scaled dot errors to the sum of their unsigned
        # coordinate contributions, aggregated over tokens for this query.
        unsigned = dot(list(map(abs, q)), abs_key_error) / math.sqrt(D)
        cancellation.append(sum(abs(x - y) for x, y in zip(approx_logits, logits)) / unsigned)
        errors.append(mse(out, ref))
        k_only.append(mse(weighted(p, cols, g), ref))
        v_only.append(mse(weighted(probs, approx_cols, g), ref))
    assert len(errors) == 12
    rms = tuple(math.sqrt(sum(xs) / len(xs)) for xs in
                (errors[::2], errors[1::2], errors, k_only, v_only))
    return rms, max(cancellation)


def compression():
    transform_checks()
    header("3  RoPE-64 / NoPE-192 compression and gated output RMS",
           "logical storage                    FP16 / dense matrices       packed / butterflies")
    # The Sylvester signs and butterflies are implicit at every width.
    matrix = 2 * D * D * F32.size
    assert matrix == 524288 and matrix * OWNERS * LAYERS == 12 * MIB
    packed = (D * 4 // 8 + D // 32 * F16.size) * 2
    raw_hop, hop = (N * OWNERS * b for b in (FP16_PAIR, packed))
    reduction = 100 * (1 - hop / raw_hop)
    assert packed == 288 and OWNERS * packed == 576
    assert (raw_hop, hop) == (512 * MIB, 144 * MIB)
    assert (raw_hop * LAYERS, hop * LAYERS) == (6144 * MIB, 1728 * MIB)
    assert reduction == 71.875 and round(raw_hop / hop, 3) == 3.556
    print(f"  rotation bytes / head / layer    {matrix:24,} {0:26}")
    print(f"  trunk rotation matrices (MiB)    {matrix*OWNERS*LAYERS/MIB:24.0f} {0:26}")
    print(f"  K+V bytes / head                 {FP16_PAIR:24,} {packed:26,}")
    print(f"  K+V bytes / token / layer        {OWNERS*FP16_PAIR:24,} {OWNERS*packed:26,}")
    print(f"  trunk KV (MiB)                   {raw_hop*LAYERS/MIB:24,.0f} {hop*LAYERS/MIB:26,.0f}")
    print(f"  Dense0 KV / hop (MiB)            {raw_hop/MIB:24,.0f} {hop/MIB:26,.0f}")
    print(f"  KV reduction   {reduction:.3f}%   {raw_hop/hop:.3f}x")
    print("  H64 Gram = I exactly. Identity on the RoPE prefix commutes with RoPE.")
    keys, values = compression_fixture()
    queries = list(matched_queries(keys))
    print("  Codec (288 B/head)          medium      sharp     pooled     K-only     V-only   K signed/unsigned*")
    pooled = []
    targets = ((.02120, .05123, .03920, .0112, .0373), (.03410, .10664, .07916, .0092, .0787))
    for symmetric, name, target in zip((True, False), ("symmetric H64 INT4", "split 8/4/3"), targets):
        result, residual = measure_codec(keys, values, queries, symmetric)
        assert tuple(round(x, 5 if i < 3 else 4) for i, x in enumerate(result)) == target
        assert result[4] > result[3]
        assert round(100 * residual, 2) == (8.71 if symmetric else 9.63)
        pooled.append(result[2])
        print(f"  {name:24} {result[0]:9.5f} {result[1]:10.5f} {result[2]:10.5f}"
              f" {result[3]:10.4f} {result[4]:10.4f} {residual:16.2%}")
    ratio = pooled[1] / pooled[0]
    assert round(ratio, 2) == 2.02
    print(f"  Split / symmetric pooled RMS   {ratio:.2f}x   max error <= 2*eps_K*D_V + eps_V on all 24 cases")
    print("  *Largest fraction across queries after cancellation in 256-D key dots."
          " V error enters the weighted sum directly.")


def bf16_word(x):
    w = word(x)
    return (w + 0x7fff + ((w >> 16) & 1)) >> 16


def q8_code(x, inverse):
    return max(-127, min(127, round(f32(x * inverse))))


INV127 = f32(1 / 127)


def payload(fmt, xs):
    if fmt == "BF16":
        return vector_format(D, "H").pack(*map(bf16_word, xs))
    if fmt == "FP16":
        return vector_format(D, "e").pack(*xs)
    assert fmt == "SingleQ8"
    packet = bytearray()
    for block in groups(xs, 32):
        peak = max(map(abs, block))
        inverse = f32(127 / peak) if peak else 0.
        packet.extend(F32.pack(peak * INV127))
        packet.extend(q8_code(x, inverse) & 255 for x in block)
    return packet


def certified_cell(fmt, lo, hi):
    if fmt != "SingleQ8":
        return payload(fmt, lo) == payload(fmt, hi)
    # The group maximum and hence every code's inverse vary together. Bound
    # the scale first, then both endpoints of each signed product interval.
    for left, right in zip(groups(lo, 32), groups(hi, 32)):
        amin = max(max(a, -b, 0.) for a, b in zip(left, right))
        amax = max(max(map(abs, left)), max(map(abs, right)))
        if F32.pack(amin * INV127) != F32.pack(amax * INV127):
            return False
        if amax == 0:
            continue
        if amin == 0:
            return False
        il, ih = f32(127 / amax), f32(127 / amin)
        for a, b in zip(left, right):
            if q8_code(a, ih if a < 0 else il) != q8_code(b, il if b < 0 else ih):
                return False
    return True


def tile_bank():
    rng = random.Random(131)
    tiles = []
    for _ in range(32):
        base = [rng.uniform(-1, 1) for _ in range(D)]
        vs = [[half(round(512 * (x + rng.gauss(0, .42))) / 512) for x in base] for _ in range(4)]
        center = [half(sum(col) / 4) for col in zip(*vs)]
        needed = max(abs(x - c) for row in vs for x, c in zip(row, center))
        radius = half(needed)
        if radius < needed:
            radius = F16.unpack(U16.pack(U16.unpack(F16.pack(radius))[0] + 1))[0]
        assert radius >= needed and F16.unpack(F16.pack(radius))[0] == radius
        tiles.append((vs, center, radius))
    return tiles


def tile_logits(regime, head):
    rng = random.Random(3911 + head + 100 * REGIMES.index(regime))
    if regime == "correlated":
        hot = {0, 31, 7, 14, 23}
    elif regime == "divergent":
        hot = {0, 31, 1 + 2 * head, 2 + 2 * head}
    else:
        hot = set(rng.sample(range(32), 5))
    logits = []
    for b in range(32):
        cold_rng = random.Random(1417 + b) if regime == "correlated" else rng
        if b in hot:
            gap = rng.uniform(0, 2)
        elif regime == "diffuse":
            gap = cold_rng.uniform(5, 14)
        else:
            gap = cold_rng.uniform(15, 34)
        logits.append([f32(-gap - rng.uniform(0, .9)) for _ in range(4)])
    if regime != "diffuse":
        logits[0][0] = 0.
    return logits


def half_zero(logits):
    anchor = -math.inf
    skip, coeffs = set(), []
    for b, block in enumerate(logits):
        peak = max(anchor, max(block))
        scale = f32(math.exp(f32(anchor - peak)))
        weights = [f32(math.exp(f32(x - peak))) for x in block]
        hw = list(map(half, weights))
        if not any(hw):
            skip.add(b)
        coeffs.append((scale, weights, hw))
        anchor = peak
    return skip, coeffs


def half_pv(coeffs, tiles, skip, gate):
    # Keep every denominator term even when all four FP16 PV weights vanish.
    pv, den = [0.] * D, 0.
    for b, (rescale, w, hw) in enumerate(coeffs):
        den = f32(f32(den * rescale) + f32(16 * sum(w)))
        pv = round_vector([x * rescale for x in pv])
        if b not in skip:
            for weight, row in zip(hw, tiles[b][0]):
                pv = round_vector([a + 16 * weight * v for a, v in zip(pv, row)])
    return [f32(f32(x / den) * g) for x, g in zip(pv, gate)]


def certified_plans(logits, tiles, gate):
    # Each tile contains 4 distinct tokens repeated 16 times each. Balanced
    # reduction cancels that exact power of two from numerator and denominator.
    peak = max(map(max, logits))
    weights = [[f32(math.exp(f32(x - peak))) for x in block] for block in logits]
    masses = [f32(f32(a + b) + f32(c + d)) for a, b, c, d in weights]
    level = masses
    while len(level) > 1:
        level = [f32(a + b) for a, b in zip(level[::2], level[1::2])]
    den = level[0]

    def gated(row):
        return [f32(f32(x / den) * g) for x, g in zip(row, gate)]

    def leaf(b, rows):
        a, c, d, e = (round_vector([weight * x for x in row])
                      for weight, row in zip(weights[b], rows))
        return add32(add32(a, c), add32(d, e))

    # Monotonicity survives rounding at each operation. Unknown leaves use
    # center +/- outward FP16 radius; revealed leaves use the fetched V.
    trees = []
    for side in (-1, 0, 1):
        tree = [None] * 64
        for b, (_, center, radius) in enumerate(tiles):
            endpoint = [c + side * radius for c in center]
            tree[32 + b] = leaf(b, [endpoint] * 4)
        for i in range(31, 0, -1):
            tree[i] = add32(tree[2*i], tree[2*i + 1])
        trees.append(tree)
    order = sorted(range(32), key=lambda b: masses[b] * tiles[b][2], reverse=True)
    plans = {}
    for fetched in range(33):
        lo, hi = gated(trees[0][1]), gated(trees[2][1])
        for fmt in FORMATS:
            if fmt not in plans and certified_cell(fmt, lo, hi):
                plans[fmt] = set(order[fetched:]), gated(trees[1][1]), lo, hi
        if len(plans) == len(FORMATS):
            break
        assert fetched < 32
        b = order[fetched]
        v = leaf(b, tiles[b][0])
        for tree in trees:
            i = 32 + b
            tree[i] = v
            while i > 1:
                i //= 2
                tree[i] = add32(tree[2*i], tree[2*i + 1])
    # A separate level-wise evaluator implements the physical fetch decision.
    # An empty omission set gives a full-V reference independent of the plans.
    def evaluate(omitted):
        level = [leaf(b, [center] * 4 if b in omitted else vs)
                 for b, (vs, center, _) in enumerate(tiles)]
        while len(level) > 1:
            level = [add32(a, b) for a, b in zip(level[::2], level[1::2])]
        return gated(level[0])

    full = evaluate(set())
    for _, approx, lo, hi in plans.values():
        assert all(a <= x <= b and a <= y <= b for a, b, x, y in zip(lo, hi, approx, full))
    return plans, full, evaluate


def traffic(tiles, skipped, kb, vb, summary_bytes):
    return tiles * TILE * kb + (tiles - skipped) * TILE * vb + tiles * summary_bytes


def gqa():
    assert half(2**-25) == 0 and half(2**-25 + 2**-47) == 2**-24
    assert (bf16_word(1 + 2**-8), bf16_word(1 + 3 * 2**-8)) == (0x3f80, 0x3f82)
    # Identical signed codes with different FP32 scales are distinct payloads.
    a, b = [1.] * D, [1.125] * D
    pa, pb = payload("SingleQ8", a), payload("SingleQ8", b)
    assert all(x[4:] == y[4:] and x[:4] != y[:4] for x, y in zip(groups(pa, 36), groups(pb, 36)))
    assert not certified_cell("SingleQ8", a, b)
    tiles = tile_bank()
    base = 32 * TILE * FP16_PAIR
    meta = (D + 1) * F16.size
    assert base == 2 * MIB and meta == 514
    policies = ("half-zero", *FORMATS)
    expected = (((23, 23), (24, 24), (24, 23), (21, 17)),
                ((26, 1), (28, 4), (25, 1), (24, 0)),
                ((0, 0), (0, 0), (0, 0), (0, 0)))
    header("4  GQA certified V-on-demand, 12 consumers per KV owner",
           "regime        policy       head 0 / 32   all 12 / 32     read bytes     net save")
    flips = bits = 0
    for regime, targets in zip(REGIMES, expected):
        masks = {p: [] for p in policies}
        consumers = []
        for h in range(HEADS):
            rng = random.Random(316 + h)
            gate = [sigmoid(rng.gauss(0, 1)) for _ in range(D)]
            logits = tile_logits(regime, h)
            skip, coeffs = half_zero(logits)
            masks["half-zero"].append(skip)
            full_half = half_pv(coeffs, tiles, set(), gate)
            skip_half = half_pv(coeffs, tiles, skip, gate)
            plans, full, evaluate = certified_plans(logits, tiles, gate)
            consumers.append((coeffs, gate, full_half, full, evaluate))
            for fmt in FORMATS:
                sk, approx, _, _ = plans[fmt]
                masks[fmt].append(sk)
                assert payload(fmt, full) == payload(fmt, approx)
                assert payload(fmt, full_half) == payload(fmt, skip_half)
        shared = {policy: set.intersection(*ms) for policy, ms in masks.items()}
        for coeffs, gate, full_half, full, evaluate in consumers:
            half_out = half_pv(coeffs, tiles, shared["half-zero"], gate)
            for fmt in FORMATS:
                out = evaluate(shared[fmt])
                for reference, actual in ((full, out), (full_half, half_out)):
                    x, y = payload(fmt, reference), payload(fmt, actual)
                    assert len(x) == (288 if fmt == "SingleQ8" else 512)
                    flips += bitdiff(x, y)
                    bits += 8 * len(x)
        for policy, target in zip(policies, targets):
            ms = masks[policy]
            jointly = shared[policy]
            # A physical V read is necessary if any consumer requests it.
            fetched = set.union(*(set(range(32)) - sk for sk in ms))
            assert fetched == set(range(32)) - jointly
            h0, skips = len(ms[0]), len(jointly)
            assert len(ms) == HEADS and (h0, skips) == target
            reads = traffic(32, skips, 512, 512, 0 if policy == "half-zero" else meta)
            saved = 100 * (1 - reads / base)
            print(f"  {regime:12}  {policy:10} {h0:11} {skips:13} {reads:14,} {saved:11.2f}%")
            if regime == "divergent" and policy == "BF16":
                divergent = reads
    assert flips == 0 and bits == 755712
    print(f"  Half-zero and output-cell comparisons, including SingleQ8 scales   {flips} / {bits:,} differing bits")
    spill = HEADS * 32 * TILE * F32.size * 2
    credit = base - divergent
    assert (spill, credit) == (196608, 114624)
    assert divergent + credit == base < divergent + spill
    resident, spilled = (100 * (1 - b / base) for b in (divergent, divergent + spill))
    assert (round(resident, 2), round(spilled, 2)) == (5.47, -3.91)
    # Strict positive savings require more than (metadata + spill) / tile V bytes.
    min_skips = (32 * meta + spill) // (TILE * 512) + 1
    assert min_skips == 7
    assert traffic(32, min_skips - 1, 512, 512, meta) + spill >= base
    assert traffic(32, min_skips, 512, 512, meta) + spill < base
    print(f"  Divergent BF16   break-even spill {credit:,} B   actual spill {spill:,} B"
          f"   net {resident:.2f}% -> {spilled:.2f}%   needs {min_skips} shared skips")


def dense_bank(owner):
    rng = random.Random(543 + owner)
    keys, values = [], []
    for b in range(32):
        for sub in range(4):
            k = [half(rng.gauss(0, .35)) for _ in range(D)]
            for j in range(32):
                k[96 + j] = half(8 + sub / 24 if j == b else rng.uniform(-.005, .005))
            keys.append(k)
            values.append([half(rng.gauss(0, .7)) for _ in range(D)])
    return codec_bank(keys, values, symmetric=False)


def dense_read_bytes(regime, bank):
    # 4,096 physical tiles are run-length encoded by 32 classes. The sink
    # and local classes occur once each. Every tile has 4 x 16 tokens.
    rep = [1] + [4094 // 30 + int(b < 4094 % 30) for b in range(30)] + [1]
    assert sum(rep) * TILE == N
    reads, skipped, carry = 0, 0, 0.
    for hop in range(8):
        for owner, (keys, vals) in enumerate(bank):
            masks, signal = [], 0.
            offset = (hop + owner + int(abs(carry) * 16)) % 26
            for h in range(HEADS):
                rng = random.Random(4321 + owner * 3000 + hop * 101 + h)
                if regime == "correlated":
                    hot = {0, 31, 1 + offset, 2 + offset, 3 + offset}
                elif regime == "divergent":
                    hot = {0, 31, 1 + (2 * h + offset) % 30, 1 + (2 * h + 1 + offset) % 30}
                else:
                    hot = set(rng.sample(range(32), 5))
                gaps = []
                for b in range(32):
                    if b in hot:
                        gap = rng.uniform(0, 2)
                    elif regime == "diffuse":
                        gap = rng.uniform(5, 14)
                    else:
                        gap = random.Random(771 + owner * 32 + b).uniform(16, 34)
                    gaps.append(gap)
                # Q has only 32 nonzero lanes. Re-score the decoded K bank
                # for each hop and retain the full FP32-weight denominator.
                q = [f32(-2 * gap) for gap in gaps]
                logits = [f32(dot(q, k[96:128]) / 16) for k in keys]
                skip, coeffs = half_zero(groups(logits, 4))
                masks.append(skip)
                den = numer = 0.
                for b, (scale, w, hw) in enumerate(coeffs):
                    den = den * scale + rep[b] * sum(w)
                    numer *= scale
                    if b not in skip:
                        numer += rep[b] * sum(a * vals[4*b + j][(h + hop) % D] for j, a in enumerate(hw))
                signal += sigmoid((h - 6) / 4) * numer / den
            omitted = sum(rep[b] for b in set.intersection(*masks))
            skipped += omitted
            reads += traffic(sum(rep), omitted, 176, 112, 0)
            carry = signal / HEADS
    assert reads == 8 * OWNERS * N * (176 + 112) - skipped * TILE * 112
    return reads


def dense_predictor():
    bank = [dense_bank(owner) for owner in range(OWNERS)]
    base = 8 * OWNERS * N * FP16_PAIR
    k1 = 8 * OWNERS * N * (176 + 112)
    spill = 8 * OWNERS * HEADS * N * F32.size * 2
    assert (base, k1, spill) == (4096 * MIB, 1152 * MIB, 384 * MIB)
    assert round(100 * (1 - k1 / base), 2) == 71.88
    header("Dense0 MTP predictor (blk.48), 8 sequential hops, both owners",
           "regime          FP16 MiB     K1 MiB    K1+K2 MiB     net save    with spill MiB")
    for regime, expected in zip(REGIMES, ((785.61, 80.82), (1082.87, 73.56), (1152., 71.88))):
        reads = dense_read_bytes(regime, bank)
        saved = 100 * (1 - reads / base)
        assert (round(reads/MIB, 2), round(saved, 2)) == expected
        if regime == "divergent":
            assert round((reads + spill)/MIB, 2) == 1466.87 and reads + spill > k1
        print(f"  {regime:12} {base/MIB:11,.0f} {k1/MIB:10,.0f} {reads/MIB:12,.2f}"
              f" {saved:11.2f}% {(reads+spill)/MIB:17,.2f}")
    print(f"  K1 uses split 8/4/3 and saves {100*(1-k1/base):.2f}%."
          " K2 skips only zero FP16 PV weights of the decoded codec.")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN KV-cache verification | synthetic fixtures | logical operand bytes")
    cross_row()
    prefill()
    compression()
    gqa()
    dense_predictor()
    print("\nPASS  All numerical and memory-ledger assertions passed.")


if __name__ == "__main__":
    main()
