"""Deterministic QFN Tracks 33–35 verification. Python 3.10+, standard library only.

Registers pack the first lane in the least significant byte. Scalar oracles use
logical weight order. The instruction ledgers cover the isolated schedules in the three
tracks. Whole-entry SASS receipts come from the pinned offline compiler probes.
"""
import hashlib
import random
import struct
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product


U32 = struct.Struct("<I")
U16 = struct.Struct("<H")
F32 = struct.Struct("<f")
F16 = struct.Struct("<e")
MASK = 0xffffffff
B = 0x01010101
GUARD = 0x80808080
GPUS = ("gfx906", "gfx1100", "sm_86")
SIGN_BYTES = bytes(255 * (v >> 7) for v in range(256))


def pack(values):
    return int.from_bytes(bytes(v & 255 for v in values), "little")


def byte(word, lane):
    return (word >> (8 * lane)) & 255


def signed(value, bits=8):
    sign = 1 << (bits - 1)
    return (value ^ sign) - sign


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def f32(x):
    """Encode a fixture value exactly representable in binary64."""
    return U32.unpack(F32.pack(float(x)))[0]


def value(word):
    return Fraction(F32.unpack(U32.pack(word))[0])


def half(x):
    return U16.unpack(F16.pack(float(x)))[0]


def widen(h):
    return f32(F16.unpack(U16.pack(h))[0])


def rn32(x, negative_zero=False):
    """Round an exact Fraction directly to binary32, ties to even."""
    if not x:
        return int(negative_zero) << 31
    n, d = abs(x.numerator), x.denominator
    e = n.bit_length() - d.bit_length()
    if n << max(-e, 0) < d << max(e, 0):
        e -= 1
    quantum = max(e, -126) - 23
    divisor = d << max(quantum, 0)
    q, r = divmod(n << max(-quantum, 0), divisor)
    q += 2*r > divisor or (2*r == divisor and q % 2)
    if q == 1 << 24:
        q >>= 1
        e += 1
    bits = 0x7f800000 if e > 127 else (max(e + 126, 0) << 23) + q
    return bits | (int(x < 0) << 31)


def add(a, b):
    return rn32(value(a) + value(b), a == b == 0x80000000)


def mul(a, b):
    return rn32(value(a) * value(b), bool((a ^ b) >> 31))


def dual_term(scales, dots, activation):
    left, right = (mul(s, f32(z)) for s, z in zip(scales, dots, strict=True))
    return mul(activation, add(left, right))


def center(q, c):
    return ((q + (128 - c) * B) & MASK) ^ GUARD


def guarded_offset(q, c):
    return (((q | GUARD) - c * B) & MASK) ^ GUARD


def blend(mask, high, low):
    return low ^ (mask & (high ^ low))


@lru_cache(maxsize=1024)
def amd_source(a, b):
    """Selectors 8..11 use the signs of bytes 1,3,5,7; 12 gives zero."""
    source = U32.pack(b) + U32.pack(a)
    return source + source[1::2].translate(SIGN_BYTES) + bytes(1) + b"\xff"*243


def amd_perm(a, b, selectors):
    return int.from_bytes(U32.pack(selectors).translate(amd_source(a, b)), "little")


@lru_cache(maxsize=1024)
def ptx_source(a, b):
    source = U32.pack(a) + U32.pack(b)
    return source + source.translate(SIGN_BYTES)


def prmt(a, b, selectors):
    """Generic PTX prmt.b32. __byte_perm uses the same operation with s & 0x7777."""
    t = ptx_source(a, b)
    return (t[selectors & 15] | (t[(selectors >> 4) & 15] << 8)
            | (t[(selectors >> 8) & 15] << 16) | (t[(selectors >> 12) & 15] << 24))


def scatter_oracle(m, width, shift):
    mask = (1 << width) - 1
    return pack(((m >> (width * j)) & mask) << shift for j in range(4))


# Track 33. Prepared words, integer seeds, and the matrix-fragment consumers.
def exchange(w, shift, mask):
    t = (w ^ (w >> shift)) & mask
    return (w ^ t ^ (t << shift)) & MASK


def transpose2(w):
    return exchange(exchange(w, 6, 0x00cc00cc), 12, 0x0000f0f0)


def q4_planes(payload):
    return [((w >> shift) & (15 * B)) for shift in (0, 4)
            for (w,) in U32.iter_unpack(payload)]


def q2_planes(payload, transpose=False):
    out = []
    for (w,) in U32.iter_unpack(payload):
        if transpose:
            w = transpose2(w)
        out.extend((w >> shift) & (3 * B) for shift in (0, 2, 4, 6))
    return out


def octets(words):
    return b"".join(U32.pack(w) for w in words)


def q2_selectors(m):
    pairs = (m | (m << 4)) & 0x0f0f
    return (pairs | (pairs << 2)) & 0x3333


def uniform_positions():
    count = 0
    for size in (16, 8):
        for pos, m in product(range(size), range(256)):
            payload = bytearray(size)
            payload[pos] = m
            if size == 16:
                q = bytes((payload[i % 16] >> (4 * (i // 16))) & 15 for i in range(32))
                words = q4_planes(payload)
                assert octets(words) == q                       # Q4_1, Q4_K
                assert octets(center(w, 8) for w in words) == bytes((v - 8) & 255 for v in q)
            else:
                q = bytes((payload[i // 4] >> (2 * (i % 4))) & 3 for i in range(32))
                assert octets(q2_planes(payload, transpose=True)) == q
                planes = bytes((payload[4 * (i // 16) + i % 4] >> (2 * (i // 4 % 4))) & 3
                               for i in range(32))
                assert octets(q2_planes(payload)) == planes       # Q2_K
            count += 1
    assert count == 6144

    for m in range(256):
        scatter = (m & 3) | ((m & 12) << 6) | ((m & 48) << 12) | ((m & 192) << 18)
        centered = prmt(0x020100ff, 0, q2_selectors(m))
        assert centered == center(scatter, 1)
        for j in range(4):
            assert signed(byte(centered, j)) == ((m >> (2 * j)) & 3) - 1
    for bit in range(32):
        row, within = divmod(bit, 8)
        col, b = divmod(within, 2)
        target = 8 * col + 2 * row + b
        assert transpose2(1 << bit) == 1 << target
        assert transpose2(1 << target) == 1 << bit
    print("  Q4/Q2 payloads  6,144 byte-position cases, 1,024 PRMT lanes, 32 transpose bits")


def computed_half(x):
    h = half(x)
    return 0 if h == 0x8000 else h


def prepare_q8(fmt, source):
    scale, payload, _auxiliary_sums = source
    if fmt == "Q8_K":
        scale = computed_half(value(scale))
    return [(19, scale, struct.unpack_from("<8I", payload, i)) for i in range(0, len(payload), 32)]


def uniform_preparation():
    rng = random.Random(8)
    for fmt in ("Q8_0", "Q8_1", "Q8_K"):
        scale = 0x3f801000 if fmt == "Q8_K" else 0x8000
        payload = rng.randbytes(256 if fmt == "Q8_K" else 32)
        aux = {"Q8_0": (None, None), "Q8_1": (-4096, 4064),
               "Q8_K": ((-2048,) * 16, (2032,) * 16)}[fmt]
        packets = prepare_q8(fmt, (scale, payload, aux[0]))
        assert packets == prepare_q8(fmt, (scale, payload, aux[1]))
        assert len(packets) == (8 if fmt == "Q8_K" else 1)
        for s, (physical, h, words) in enumerate(packets):
            block = payload[s * 32:(s + 1) * 32]
            assert physical == 19 and octets(words) == block
            assert h == (0x3c00 if fmt == "Q8_K" else scale)
            a = [rng.randrange(-128, 128) for _ in block]
            partials = [dot([signed(byte(w, j)) for j in range(4)], a[g*4:g*4+4])
                        for g, w in enumerate(words)]
            assert sum(partials) == dot(struct.unpack("<32b", block), a)
    assert f32(1 + Fraction(1, 2048)) == 0x3f801000
    assert widen(half(value(0x3f801000))) == 0x3f800000

    # Compare per-block half preparation with fields read from a coded stream.
    scales = [computed_half(1.5 * i) for i in range(64)]
    minima = [computed_half(-0.625 * i) for i in range(64)]
    reference_scales = [half(Fraction(3, 2) * i) for i in range(64)]
    reference_minima = [half(Fraction(-5, 8) * i) for i in range(64)]
    for width in (12, 16):
        for code in range(1 << width):
            shift = code % 8
            window = ((0xa55a << width | code) << shift) | ((1 << shift) - 1)
            decoded = (window >> shift) & ((1 << width) - 1)
            if width == 12:
                expected = reference_scales[code % 64], reference_minima[code // 64]
                assert (scales[decoded & 63], minima[decoded >> 6]) == expected
            else:
                hi, lo = divmod(code, 256)
                expected = (reference_scales[lo % 16], reference_scales[hi % 16],
                            reference_minima[lo // 16] | (reference_minima[hi // 16] << 16))
                actual = (scales[decoded & 15], scales[(decoded >> 8) & 15],
                          minima[(decoded >> 4) & 15] | (minima[decoded >> 12] << 16))
                assert actual == expected
    print("  Q8_0/Q8_1/Q8_K prepared bytes and scales, 4,096 Q4_K and 65,536 Q2_K metadata codes")


def check_seed(q, a, c, order, radius):
    remaining = sum(a)
    partial = -c * remaining
    centered_seen = 0
    assert abs(remaining) <= 4096 and abs(partial) <= radius
    for i in order:
        partial += q[i] * a[i]
        remaining -= a[i]
        centered_seen += (q[i] - c) * a[i]
        assert partial == centered_seen - c * remaining and abs(partial) <= radius
    assert partial == dot(q, a) - c * sum(a) == dot([v - c for v in q], a)
    assert abs(dot(q, a)) <= (61440 if c == 8 else 12288)
    # Extremize over all subsets, including prefixes of every other order.
    terms = [((-c)*ai, (qi-c)*ai) for qi, ai in zip(q, a)]
    assert sum(map(min, terms)) >= -radius and sum(map(max, terms)) <= radius
    return partial


def uniform_affine(q4, q2k, a):
    # The fixtures have dyadic metadata and small enough dots for the scalar
    # rational sum to be exact at every join of these publication trees.
    alpha = f32(0.5)
    for s, e in ((half(1.5), half(0.625)),                # Q4_1 copied d,m
                 (computed_half(1.5*3), computed_half(-0.625*5))):  # Q4_K
        block = mul(mul(alpha, widen(s)), f32(dot(q4, a)))
        correction = mul(mul(alpha, widen(e)), f32(sum(a)))
        scale, minimum = value(widen(s)), value(widen(e))
        ref = sum((scale*q + minimum)*ai for q, ai in zip(q4, a))
        assert add(block, correction) == rn32(ref/2)
    scales = (f32(1.5), f32(3))
    minima = (f32(-0.625), f32(-1.875))
    dots = dot(q2k[:16], a[:16]), dot(q2k[16:], a[16:])
    sums = sum(a[:16]), sum(a[16:])
    actual = add(dual_term(scales, dots, alpha), dual_term(minima, sums, alpha))
    weights = [value(scales[i//16])*q + value(minima[i//16]) for i, q in enumerate(q2k)]
    assert actual == rn32(dot(weights, a)/2)


def seeded_blocks():
    rng = random.Random(33)
    pi = [16 * (i // 16) + 4 * (i % 4) + i // 4 % 4 for i in range(32)]
    assert [pi[i] for i in pi] == list(range(32))
    for block in range(4096):
        a = [signed(v) for v in rng.randbytes(32)]
        order = list(range(32))
        rng.shuffle(order)
        sub = block % 8
        source4 = rng.randbytes(128)
        raw = source4[32*(sub//2):32*(sub//2+1)]
        q4 = [(v >> (4 * (sub % 2))) & 15 for v in raw]
        # Repack two source bytes at a time into a prepared low/high pair.
        shift = 4 * (sub % 2)
        packet4 = bytes(((v >> shift) & 15) | (((w >> shift) & 15) << 4)
                        for v, w in zip(raw[:16], raw[16:]))
        assert octets(q4_planes(packet4)) == bytes(q4)
        z4 = check_seed(q4, a, 8, order, 32768)

        source2 = rng.randbytes(64)
        q2k = [(source2[32*(sub//4) + i] >> (2*(sub%4))) & 3 for i in range(32)]
        packet2 = bytes(sum(q2k[h*16 + 4*t + j] << (2*t) for t in range(4))
                        for h in range(2) for j in range(4))
        assert octets(q2_planes(packet2)) == bytes(q2k)
        ordinary = rng.randbytes(8)
        q2 = [(ordinary[i // 4] >> (2 * (i % 4))) & 3 for i in range(32)]
        assert octets(q2_planes(ordinary, transpose=True)) == bytes(q2)
        permuted = octets(q2_planes(ordinary))
        assert permuted == bytes(q2[i] for i in pi)
        assert dot(permuted, [a[i] for i in pi]) == dot(q2, a)
        z2 = check_seed(q2, a, 1, order, 8192)
        if block % 128 == 0:
            uniform_affine(q4, q2k, a)
            for z, q, c in ((z4, q4, 8), (z2, q2, 1)):
                scale = mul(0x3f800001, widen(0x3c01))
                direct = dot([v - c for v in q], a)
                assert add(f32(3), mul(scale, f32(z))) == add(f32(3), mul(scale, f32(direct)))
    # The bound is on magnitude. +32768 requires the signed i32 accumulator.
    assert check_seed([0]*32, [-128]*32, 8, range(32), 32768) == 32768
    assert check_seed([3]*32, [-128]*32, 1, range(32), 8192) == -8192
    print("  4,096 seeded K32 blocks  all prefixes within Q4_0/Q2_0 magnitude bounds 32,768/8,192")


class Trace(list):
    """Retain the instruction that produced each 32-bit result."""
    def issue(self, name, result):
        self.append(name)
        return result & MASK


def unpack_trace(gpu, fmt, payload):
    tr = Trace()
    issue = tr.issue
    out = []
    for (w,) in U32.iter_unpack(payload):
        if fmt == "Q2_0":
            for shift, mask in ((6, 0x00cc00cc), (12, 0x0000f0f0)):
                y = issue("shr", w >> shift)
                z = issue("xor", w ^ y)
                t = issue("and", z & mask)
                u = issue("shl", t << shift)
                if gpu == "gfx906":
                    v = issue("bfi", blend(mask, y, w))
                    w = issue("xor", v ^ u)
                else:
                    w = issue("xor3", w ^ t ^ u)
        width = 4 if fmt == "Q4_K" else 2
        for shift in range(0, 8, width):
            plane = issue("shr", w >> shift) if shift else w
            out.append(issue("and", plane & (((1 << width) - 1) * B)))
    if fmt == "Q4_K":
        out = out[::2] + out[1::2]
    if gpu == "sm_86":
        tr = ["SHF" if op in ("shr", "shl") else "LOP3" for op in tr]
    return octets(out), tr


def uniform_traces():
    rng = random.Random(906)
    for gpu, transpose_cost in zip(GPUS, (38, 34, 34)):
        for fmt, size, cost in (("Q4_K", 16, 12), ("Q2_0", 8, transpose_cost), ("Q2_K", 8, 14)):
            for n in range(8*size + 1):
                p = (1 << n).to_bytes(size, "little") if n < 8*size else rng.randbytes(size)
                lanes, tr = unpack_trace(gpu, fmt, p)
                if fmt == "Q4_K":
                    expected = [(p[i%16] >> (4*(i//16))) & 15 for i in range(32)]
                elif fmt == "Q2_0":
                    expected = [(p[i//4] >> (2*(i%4))) & 3 for i in range(32)]
                else:
                    expected = [(p[4*(i//16)+i%4] >> (2*(i//4%4))) & 3 for i in range(32)]
                assert lanes == bytes(expected) and len(tr) == cost
                if fmt != "Q2_0":
                    masks, shifts = ("LOP3", "SHF") if gpu == "sm_86" else ("and", "shr")
                    assert Counter(tr) == {masks: 8, shifts: cost-8}
    print("  K32 unpack instructions (gfx906/gfx1100/sm_86)  Q4_K 12/12/12, Q2_0 38/34/34, Q2_K 14/14/14")


def fragment_checks():
    rng = random.Random(1100)
    rows = [rng.randbytes(32) for _ in range(16)]
    cols = [rng.randbytes(32) for _ in range(16)]
    for wave in (32, 64):
        copies = wave // 16
        for vectors in (rows, cols):
            for half_start in (0, 16):
                operands = [struct.unpack_from("<4I", vectors[lane % 16], half_start)
                            for lane in range(wave)]
                for idx in range(16):
                    assert operands[idx::16] == [operands[idx]] * copies
                    assert octets(operands[idx]) == vectors[idx][half_start:half_start+16]
        coords = [(copies*e + lane//16, lane%16) for lane in range(wave)
                  for e in range(16//copies)]
        assert sorted(coords) == list(product(range(16), repeat=2))
        for owner, (r, col) in enumerate(coords):
            assert divmod(owner, 16//copies) == (16*(r%copies)+col, r//copies)

    a_coords, b_coords, c_coords = [], [], []
    for lane in range(32):
        p, u = divmod(lane, 4)
        for reg, j in product(range(4), range(4)):
            row, k = p + 8*(reg%2), 16*(reg//2) + 4*u + j
            assert (4*(row%8)+k%16//4, 2*(k//16)+row//8, k%4) == (lane, reg, j)
            a_coords.append((row, k))
        for reg in range(2):
            # Direct Q4 B fragment including a zero-padded N tail.
            raw = cols[p][:16]
            word = U32.unpack_from(raw, 4*u)[0]
            frag = (word >> (4*reg)) & (15*B) if p < 6 else 0
            for j in range(4):
                k = 16*reg + 4*u + j
                b_coords.append((k, p))
                assert byte(frag, j) == ((raw[k%16] >> (4*(k//16))) & 15 if p < 6 else 0)
        for e in range(4):
            c_coords.append((p + 8*(e//2), 2*u + e%2))
    assert sorted(a_coords) == list(product(range(16), range(32)))
    assert sorted(b_coords) == list(product(range(32), range(8)))
    assert sorted(c_coords) == list(product(range(16), range(8)))
    for _ in range(12):
        a_rows = [struct.unpack("<32b", rng.randbytes(32)) for _ in rows]
        b_cols = [struct.unpack("<32b", rng.randbytes(32)) for _ in cols]
        for a, b in product(a_rows, b_cols):
            groups = [dot(a[g:g+4], b[g:g+4]) for g in range(0, 32, 4)]
            halves = dot(a[:16], b[:16]), dot(a[16:], b[16:])
            masked = dot(a, b[:16]+(0,)*16), dot(a, (0,)*16+b[16:])
            assert halves == masked == (sum(groups[:4]), sum(groups[4:]))
            assert sum(halves) == dot(a, b)
    print("  WMMA_iu8 wave32/wave64 and MMA_s8 A/B/C ownership, 12 signed tile products")


def uniform_refutations():
    scale = f32(1 + Fraction(1, 1 << 23))
    raw, correction = mul(scale, f32(13)), mul(scale, f32(8))
    fixed = mul(scale, f32(5))
    late = add(raw, correction ^ 0x80000000)
    assert (raw, correction) == (0x41500002, 0x41000001)
    assert (fixed, late) == (0x40a00001, 0x40a00002)
    assert late - fixed == 1

    assert signed((131072 * (-128) * (-128)) & MASK, 32) == -(1 << 31)
    raw_long, centered_long = 1127296 * 15 * 127, 1127296 * 7 * 127
    assert raw_long == 2147498880 and signed(raw_long, 32) == -2147468416
    assert signed(centered_long, 32) == centered_long == 1002166144
    assert signed(0 ^ 8) == 8 and signed(0 ^ 8, 4) == -8
    assert signed(255) == -1 and all(signed(q ^ 8, 4) == q-8 for q in range(16))

    scales = (f32(1), f32(2))
    mins = (half(-1), half(-3))
    assert mins[0] | (mins[1] << 16) == 0xc200bc00
    probes = []
    for h in range(2):
        sums = (1-h, h)
        for q in (0, 1):
            dots = tuple(q*s for s in sums)
            block = dual_term(scales, dots, f32(1))
            minimum = dual_term(tuple(map(widen, mins)), sums, f32(1))
            probes.append(add(block, minimum))
            if q:
                assert block == (0x3f800000, 0x40000000)[h]
    assert probes == [0xbf800000, 0, 0xc0400000, 0xbf800000]

    for a, q in product(range(-128, 128), range(16)):
        w = q - 8
        high, low = divmod(a, 16)
        assert -8 <= high <= 7 and -8 <= low-8 <= 7
        assert w*a == 16*w*high + w*low == 16*w*high + w*(low-8) + 8*w
    # Weight 1 distinguishes all 256 activations. One nibble can name only 16.
    assert len({a*1 for a in range(-128, 128)}) == 256 > 16
    assert 0 % 16 == 16 % 16 and 1*0 != 1*16
    assert signed(15, 4) == -1 != 15
    # The sm_86 integer K64 nibble instruction takes two four-bit operands.
    k64_types = tuple(product(("s4", "u4"), repeat=2))
    assert ("s4", "s4") in k64_types and ("s4", "s8") not in k64_types
    for k in (64, 128, 256):
        assert 2*(k//64) == k//32  # two digit products at double the byte K width
    print("  Post-scale 0x40a00001 vs 0x40a00002, long-dot overflow, XOR and Q2_K half-pair witnesses")
    print("  256 x 16 signed-low splits  K64 MMA needs two passes for s4 x s8 (0 and 16 collide)")


# Track 34. Prepared split bitplanes, bypass routes, and their deletion witnesses.
def paired_high(m, premask=False):
    even = m & 0x33 if premask else m
    odd = m & 0xcc if premask else m
    return ((even * 0x00010010) & 0x00300030) | ((odd * 0x00400400) & 0x30003000)


def q6_route(m, low, gpu, trace):
    if gpu == "sm_86":
        t = trace.issue("IMAD", m * 0x00401004)
        r = trace.issue("PRMT", prmt(t, m, 0x3401))
        return trace.issue("LOP3", (r & 0x30303030) | low)
    t = trace.issue("v_mul_u32_u24", m * 0x00401004)
    r = trace.issue("v_perm_b32", amd_perm(m, t, 0x03040001))
    return trace.issue("v_and_or_b32", (r & 0x30303030) | low)


def q6_cartesian(high_words, signed_lut):
    """Each bitwise OR tests 65,536 independent u32s, one for every low quartet."""
    lows = [bytes((s >> (4*j)) & 15 for s in range(65536)) for j in range(4)]
    low_bytes = bytearray(4 * 65536)
    for j, column in enumerate(lows):
        low_bytes[j::4] = column
    all_low = int.from_bytes(low_bytes, "little")
    broadcast = int.from_bytes(U32.pack(1) * 65536, "little")
    bias = (96*B) * broadcast
    guard = GUARD * broadcast
    # Independent scalar byte results indexed by lane, then that lane's high pair.
    for c in (0, 32):
        columns = [[column.translate(bytes((lo + 16*h - c) & 255 for lo in range(256)))
                    for h in range(4)] for column in lows]
        expected = bytearray(len(low_bytes))
        for m in range(256):
            for j in range(4):
                expected[j::4] = columns[j][(m >> (2*j)) & 3]
            merged = all_low | (high_words[m] * broadcast)
            oracle = int.from_bytes(expected, "little")
            if c == 0:
                assert merged == oracle
            else:
                # 63 + 96 fits each byte, even at the boundary between u32s.
                assert ((merged + bias) ^ guard) == (all_low | (signed_lut[m] * broadcast)) == oracle


def bitplane_scatter():
    for shift, magic in ((4, 0x02040810), (2, 0x00810204)):
        for m in range(16):
            copies = [m << (shift+7*i) for i in range(4)]
            merged = copies[0] | copies[1] | copies[2] | copies[3]
            assert m * magic == merged == sum(copies)
            assert (merged & (B << shift)) == scatter_oracle(m, 1, shift)

    signed_lut = [pack(16 * ((m >> (2*j)) & 3) - 32 for j in range(4)) for m in range(256)]
    high_words, bad = [], []
    rng = random.Random(34)
    for m in range(256):
        expected = scatter_oracle(m, 2, 4)
        staged = ((m * 0x1001) & 0x000f000f) * 0x410
        dilation = (m | (m << 12)) & 0x000f000f
        assert (((dilation | (dilation << 6)) & (3*B)) << 4) == expected
        assert (staged & 0x30303030) == paired_high(m) == paired_high(m, True) == expected
        register_lut = prmt(0x1000f0e0, 0, q2_selectors(m))
        assert register_lut == signed_lut[m] == center(expected, 32)
        high_words.append(q6_route(m, 0, "gfx906", Trace()))
        for gpu in GPUS:
            for low in (0, rng.getrandbits(32) & (15*B)):
                tr = Trace()
                result = q6_route(m, low, gpu, tr)
                ops = (["IMAD", "PRMT", "LOP3"] if gpu == "sm_86"
                       else ["v_mul_u32_u24", "v_perm_b32", "v_and_or_b32"])
                assert tr == ops and result == (expected | low)
                assert center(result, 32) == (signed_lut[m] | low)
        if (m * 0x00410410) & 0x30303030 != expected:
            bad.append(m)
    assert (bad[0], len(bad)) == (0x43, 96)
    assert not any((1 << n) in bad for n in range(8))
    assert ((0x43 * 0x00410410) & 0x30303030, high_words[0x43]) == (0x10001030, 0x10000030)
    q6_cartesian(high_words, signed_lut)
    print("  Q5/Q3 carry-free scatter 16 masks each, Q6_K three register ops and zero LDS reads on all targets")
    print("  Q6_K 256 high bytes x 65,536 low quartets match unsigned bypass and centered sQhLut")


def bitplane_refutations():
    # Bits 4,5,12,13 of either product depend only on the low 14 multiplier bits.
    # Every 32-bit constant has one of these residues. Thus two bytes refute them all.
    for k in range(1 << 14):
        assert ((k & 0x3030) != (scatter_oracle(1, 2, 4) & 0x3030) or
                ((255*k) & 0x3030) != (scatter_oracle(255, 2, 4) & 0x3030))
    # Deleting the final mask: any product byte that is 16 at m=1 becomes
    # 64..67 at m=4, including bits shifted in from its lower neighbour.
    assert all(((16 << 2) | incoming) != byte(scatter_oracle(4, 2, 4), 0) for incoming in range(4))
    assert all(byte(1, j) & 16 == 0 for j in range(4)) and byte(scatter_oracle(1, 2, 4), 0) == 16

    for c in (1, 4, 8, 16, 32):
        # Each possible digit has zero outgoing borrow with zero incoming borrow.
        # Exhaust adjacent pairs in both inner boundaries of a heterogeneous word.
        for x in range(128):
            assert 0 <= (x | 128) - c < 256
            for y in range(128):
                q = x | (y << 8) | ((127-x) << 16) | ((127-y) << 24)
                expected = pack((x-c, y-c, 127-x-c, 127-y-c))
                assert guarded_offset(q, c) == center(q, c) == expected
    assert (0 - 0x20202020) & MASK == 0xdfdfdfe0 != guarded_offset(0, 32) == 0xe0e0e0e0
    assert (0x00202020 - 0x20202020) & MASK == guarded_offset(0x00202020, 32) == 0xe0000000
    for c, expected in ((32, (-32, -64)), (4, (-4, -8))):
        results = []
        for pos in (0, 16):
            a = [int(i == pos) for i in range(32)]
            assert sum(a) == 1
            halves = dot([-c]*16, a[:16]), dot([-c]*16, a[16:])
            results.append(value(dual_term((f32(1), f32(2)), halves, f32(1))))
        assert tuple(results) == expected
    print("  bad_magic 96/256, no_single_mul at {0x01, 0xff}, unguarded borrow 0xdfdfdfe0")
    print("  Guarded offsets 1/4/8/16/32, dual-16 single-sum witnesses (-32,-64) and (-4,-8)")


def split_layout_and_dots():
    rng = random.Random(34)
    for fmt, width, factor, c in (("Q5_0", 5, 16, 16), ("Q5_1", 5, 16, 0),
                                  ("Q5_K", 5, 16, 0), ("Q6_K", 6, 16, 32), ("Q3_K", 3, 4, 4)):
        low_bits = 2 if width == 3 else 4
        high_bits = width - low_bits
        for case in range(32*width + 128):
            # One hot in every physical bit position, then heterogeneous packets.
            size = 4*width
            raw = ((1 << case).to_bytes(size, "little") if case < 32*width else rng.randbytes(size))
            low_payload = raw[:4*low_bits]
            high_stream = int.from_bytes(raw[4*low_bits:], "little")
            lows = (q2_planes(low_payload) if width == 3 else q4_planes(low_payload))
            words, hi = [], []
            for g, low in enumerate(lows):
                m = (high_stream >> (4*g*high_bits)) & ((1 << (4*high_bits))-1)
                if width == 6:
                    merged = q6_route(m, low, "sm_86", Trace())
                else:
                    magic = 0x00810204 if width == 3 else 0x02040810
                    merged = low | ((m*magic) & (factor*B))
                words.append(center(merged, c))
                hi.extend((m >> (high_bits*j)) & ((1 << high_bits)-1) for j in range(4))
            a = struct.unpack("<32b", rng.randbytes(32))
            low_lanes = octets(lows)
            lanes = struct.unpack("<32b", octets(words))
            scalar = []
            for i in range(32):
                pos, shift = ((4*(i//16)+i%4, 2*(i//4%4)) if width == 3 else (i%16, 4*(i//16)))
                low = (raw[pos] >> shift) & (factor-1)
                high = (raw[4*low_bits+i*high_bits//8] >> (i*high_bits%8)) & ((1 << high_bits)-1)
                scalar.append(low + factor*high - c)
            assert tuple(scalar) == lanes
            group = 16 if fmt in ("Q6_K", "Q3_K") else 32
            factored, direct = [], []
            for g in range(0, 32, group):
                s = slice(g, g+group)
                z = dot(low_lanes[s], a[s]) + factor*dot(hi[s], a[s]) - c*sum(a[s])
                factored.append(z)
                direct.append(dot(lanes[s], a[s]))
            assert factored == direct
            if case % 64 == 0:
                if group == 16:
                    scales = (widen(0x3401), widen(0xbe17))
                    assert dual_term(scales, direct, f32(1.5)) == dual_term(scales, factored, f32(1.5))
                else:
                    emin = {"Q5_0": 0, "Q5_1": 0.25, "Q5_K": -0.75}[fmt]
                    correction = mul(f32(emin), f32(sum(a)))
                    assert add(mul(f32(1.5), f32(factored[0])), correction) == add(
                        mul(f32(1.5), f32(dot(scalar, a))), correction)
    print("  Q5_0/Q5_1/Q5_K/Q6_K/Q3_K prepared bit positions and factored K32 or paired K16 dots")


# Track 35. Scalar alphabets and independent resident register banks.
IQ = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
IQ_WORDS = (0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535)
IQ_MAG = (0x4153687f, 0x0a162331, 0x26190d01, 0x71594535)
MX_WORDS = (0x03020100, 0x0c080604, 0xfdfeff00, 0xf4f8fafc)
IQ_SHA = "6bdb7feee9f1d47756a9eff86fd12bed63a8f844c62c395626ec5c29bb1f7c7b"
MX_SHA = "c86ef2ea5bd694110e56e5018943a768109836164a97db238a9556c144b10339"


def doubled_e2m1(q):
    exponent, fraction = divmod(q & 7, 2)
    magnitude = fraction if exponent == 0 else (2 + fraction) << (exponent - 1)
    return -magnitude if q & 8 else magnitude


MX = tuple(map(doubled_e2m1, range(16)))


def swar_e2m1(n):
    k = n & (7*B)
    b = n & (4*B)
    t = (n & (3*B)) & (b - (b >> 2))
    mag = k + t + ((t << 1) & t & (2*B))
    neg = (GUARD - mag) ^ GUARD
    return blend(255*((n >> 3) & B), neg, mag)


def sign_gated(magnitudes, s, low_negative):
    low = prmt(magnitudes[0], magnitudes[1], s)
    high = prmt(magnitudes[2], magnitudes[3], s ^ 0x8888)
    pos, neg = (high, low) if low_negative else (low, high)
    return ((GUARD + pos - neg) & MASK) ^ GUARD


def amd_halves(words, n):
    j = n & (7*B)
    return amd_perm(words[1], words[0], j), amd_perm(words[3], words[2], j)


def ptx_identity(words, s):
    j = s & 0x7777
    low = prmt(words[0], words[1], j)
    high = prmt(words[2], words[3], j)
    return prmt(low, high, 0x3210 | ((s >> 1) & 0x4444))


def four_nibble_words():
    for fmt, table, words, mags, digest in (
        ("IQ4_NL", IQ, IQ_WORDS, IQ_MAG, IQ_SHA),
        ("IQ4_XS", IQ, IQ_WORDS, IQ_MAG, IQ_SHA),
        ("MXFP4", MX, MX_WORDS, MX_WORDS[:2]*2, MX_SHA),
    ):
        is_iq = table is IQ
        assert octets(words) == bytes(x & 255 for x in table)
        assert octets(mags) == bytes(map(abs, table))
        stream = bytearray()
        for s in range(65536):
            codes = (s & 15, (s >> 4) & 15, (s >> 8) & 15, s >> 12)
            ref = pack(table[q] for q in codes)
            # Fill the unused nibbles with unrelated bits; every lower plane
            # appears exactly once, regardless of the upper-plane contents.
            n = pack(codes) | (pack(reversed(codes)) << 4)
            lo, hi = amd_halves(words, n)
            identity = 0x03020100 | ((n >> 1) & (4*B))
            assert amd_perm(hi, lo, identity) == ref
            mask = amd_perm(0, 0x8000, n & (8*B))
            flag = (n >> 3) & B
            assert mask == 255*flag == ((flag << 8) - flag) & MASK
            assert mask == amd_perm(MASK, 0, (n >> 1) & (4*B))
            assert blend(mask, hi, lo) == ref

            j = s & 0x7777
            lo_ptx = prmt(words[0], words[1], j)
            hi_ptx = prmt(words[2], words[3], j)
            assert prmt(lo_ptx, hi_ptx, 0x3210 | ((s >> 1) & 0x4444)) == ref
            assert blend(prmt(0, MASK, s >> 1), hi_ptx, lo_ptx) == ref
            gated = sign_gated(mags, s, is_iq)
            assert gated == ref
            if not is_iq:
                # One lookup of the two magnitude words, guarded negation and mux.
                assert amd_perm((GUARD-lo) ^ GUARD, lo, identity) == swar_e2m1(n) == ref
            stream.extend(U32.pack(gated))
        result = hashlib.sha256(stream).hexdigest()
        assert result == digest
        print(f"  {fmt}  65,536 quartets  SHA-256 {result}")


def lut_planes_and_dots():
    rng = random.Random(35)
    for fmt, table, words, mags in (("IQ4_NL", IQ, IQ_WORDS, IQ_MAG),
                                     ("IQ4_XS", IQ, IQ_WORDS, IQ_MAG),
                                     ("MXFP4", MX, MX_WORDS, MX_WORDS[:2]*2)):
        for case in range(64):
            raw = rng.randbytes(16)
            a = struct.unpack("<32b", rng.randbytes(32))
            low, high = [], []
            adjacent = []
            for (w,) in U32.iter_unpack(raw):
                x, y = (sign_gated(mags, s, table is IQ) for s in (w & 65535, w >> 16))
                lo, hi = prmt(x, y, 0x6420), prmt(x, y, 0x7531)
                for n, plane in ((w, lo), (w >> 4, hi)):
                    l, h = amd_halves(words, n)
                    assert blend(amd_perm(0, 0x8000, n & (8*B)), h, l) == plane
                low.append(lo)
                high.append(hi)
                adjacent.extend(struct.unpack("<8b", octets([x, y])))
            lanes = struct.unpack("<32b", octets(low + high))
            scalar = [table[(raw[i%16] >> (4*(i//16))) & 15] for i in range(32)]
            assert list(lanes) == scalar
            a_adjacent = [a[pos] for j in range(16) for pos in (j, j+16)]
            z = dot(adjacent, a_adjacent)
            assert z == dot(lanes, a) == dot(scalar, a)
            assert abs(z) <= (49152 if fmt == "MXFP4" else 520192)
            if fmt == "IQ4_XS":
                weight = mul(widen(0x3c01), f32(case - 32))
            elif fmt == "MXFP4":
                weight = f32(Fraction(2)**(case - 32))
            else:
                weight = widen(0x3555)
            scale = mul(f32(1.25), weight)
            assert add(f32(-1), mul(scale, f32(z))) == add(f32(-1), mul(scale, f32(dot(scalar, a))))


def amd_lut_trace(raw, words, program):
    trace = Trace()
    issue = trace.issue
    planes = [[], []]
    for (w,) in U32.iter_unpack(raw):
        for h in range(2):
            n = issue("shr", w >> 4) if h else w
            j = issue("and", n & (7*B))
            lo = issue("perm", amd_perm(words[1], words[0], j))
            hi = issue("perm", amd_perm(words[3], words[2], j))
            if program == "selector8":
                flag = issue("and", n & (8*B))
                mask = issue("perm", amd_perm(0, 0x8000, flag))
                out = issue("bfi", blend(mask, hi, lo))
            else:
                shifted = issue("shr", n >> 1)
                if program == "fused":
                    sel = issue("and_or", (shifted & (4*B)) | 0x03020100)
                else:
                    flag = issue("and", shifted & (4*B))
                    sel = issue("or", flag | 0x03020100)
                out = issue("perm", amd_perm(hi, lo, sel))
            planes[h].append(out)
    return octets(planes[0] + planes[1]), trace


def lut_trace_checks():
    raw = random.Random(35).randbytes(16)
    for table, words in ((IQ, IQ_WORDS), (MX, MX_WORDS)):
        ref = bytes(table[(b >> s) & 15] & 255 for s in (0, 4) for b in raw)
        for program, cost in (("selector8", 52), ("identity", 60), ("fused", 52)):
            decoded, trace = amd_lut_trace(raw, words, program)
            assert decoded == ref and len(trace) == cost
            if program == "selector8":
                assert Counter(trace) == {"and": 16, "shr": 4, "perm": 24, "bfi": 8}
    # Compiler API 13.0, sm_86, PTX 7.4, O3. The reported adjacent whole-entry
    # receipts include loads/stores/setup/EXIT. Each planar raw word adds two PRMTs.
    for per_quartet, adjacent, planar in ((3, 75, 83), (2, 72, 80), (2, 70, 78)):
        adjacent_trace = ["PRMT"] * (2*per_quartet)
        plane_trace = adjacent_trace + ["PRMT", "PRMT"]
        assert (len(4*adjacent_trace), len(4*plane_trace)) == ((24, 32) if per_quartet == 3 else (16, 24))
        assert adjacent + 4*(len(plane_trace) - len(adjacent_trace)) == planar
    print("  AMD selector-8/BFI 52 core ops, canonical sm_86 SASS receipts IQ4 80/83 and MXFP4 78/83")


def lut_refutations():
    # Two binary data nodes can depend on at most three distinct input words.
    # Enumerate every input choice, including reuse of the first node.
    leaves = (1, 2, 4, 8)
    for a, b in product(leaves, repeat=2):
        available = leaves + (a | b,)
        assert all((u | v).bit_count() <= 3 for u, v in product(available, repeat=2))
    # The 3-permute implementation distinguishes a change to EACH original word.
    s = 0xc840
    assert ptx_identity((0, 0, 0, 0), s) == 0
    for j in range(4):
        bank = [0]*4
        bank[j] = 1
        assert ptx_identity(bank, s) == 1 << (8*j)
    assert IQ[8] == 1 != -IQ[0] == 127 and all(MX[8+j] == -MX[j] for j in range(8))
    # Generic PRMT sign replication differs from the CUDA copy-only intrinsic.
    assert prmt(0x81, 0, 0x8888) == MASK
    assert prmt(0x81, 0, 0x8888 & 0x7777) == 0x81818181
    # The gfx906 quarter-rate issue model charges four units per full-width MUL.
    for common, count in product((0, 12, 52), (1, 4, 8)):
        assert Fraction(common+4*count, common+count) == 1 + Fraction(3*count, common+count)
    f = 0x01000000
    assert f*255 == 0xff000000 and (f & 0x00ffffff)*255 == 0

    # One scalar shfl.sync.idx reply per requesting lane per instruction.
    providers = IQ * 2
    queries = [[(lane + 3*k) % 16 for lane in range(32)] for k in range(32)]
    shuffles = [tuple(providers[src] for src in step) for step in queries]
    assert len(shuffles) == 32
    for lane in range(32):
        assert [step[lane] for step in shuffles] == [IQ[(lane+3*k)%16] for k in range(32)]
    for src in range(4):
        changed = list(providers)
        changed[(src+1)%4] += 1
        assert changed[src] == providers[src] and pack(changed[:4]) != pack(providers[:4])

    def waves(r):
        return min(10, 256 // (4 * ((r+3)//4)))

    assert [r for r in range(1, 257) if waves(r) == 4 and waves(r+4) == 3] == [61, 62, 63, 64]
    print("  Three data permutes minimal for arbitrary tables, IQ odd shortcut fails at code 8")
    print("  gfx906 quarter-rate MUL and 4-VGPR cliff at 61..64, scalar __shfl_sync uses 32 gathers")


def mx_headers():
    fp32_max = value(0x7f7fffff)
    for e, zero in product(range(256), (False, True)):
        raw = bytearray([0, 8, 128, 136]*4)
        if not zero:
            raw[e%16] |= 1 << (4*(e%2) + e%3)
        zero_block = all((b & 0x77) == 0 for b in raw)
        assert zero_block == zero == all(MX[b & 15] == MX[b >> 4] == 0 for b in raw)
        fallback = 0 if zero_block else None
        stored_half = fallback
        if 104 <= e <= 143:
            stored_half = 1 << (e-104) if e < 114 else (e-113) << 10
        native = e if 2 <= e <= 252 else fallback
        staged = None if native is None else max(0, native-1) << 7

        # The doubled E2M1 alphabet consumes 2^(e-128). Half preparation
        # requires exact representability. The native scale must be normal and
        # its largest decoded magnitude (12) must remain finite in binary32.
        scale = Fraction(2)**(e-128)
        try:
            h = half(scale)
        except OverflowError:
            h = None
        expected = h if h is not None and value(widen(h)) == scale else fallback
        assert stored_half == expected
        native_range = value(0x00800000) <= scale and 12*scale <= fp32_max
        assert native == (e if native_range else fallback)
        widened = None if staged is None else staged << 16
        assert widened == (f32(scale) if native_range else fallback)
    print("  MXFP4 E8M0  512 exponent/block-zero pairs, half and native admission and returned bits")


def xs_source_scales():
    rng = random.Random(24)
    for j in range(8):
        for lo, pair in product(range(256), range(4)):
            low = bytearray(rng.randbytes(4))
            low[j//2] = lo
            high = (rng.getrandbits(16) & ~(3 << (2*j))) | (pair << (2*j))
            fields = [((low[i//2] >> (4*(i%2))) & 15) | (((high >> (2*i)) & 3) << 4)
                      for i in range(8)]
            reference = (lo // (16**(j%2))) % 16 + 16*pair
            assert fields[j] == reference
            offset = lo % 8
            stream = sum(code << (offset+6*i) for i, code in enumerate(fields))
            stream |= (rng.getrandbits(16) << (offset+48)) | rng.getrandbits(offset)
            bitpos = offset + 6*j
            window = (stream >> (8*(bitpos//8))) & 65535
            assert (window >> (bitpos%8)) & 63 == reference
    # Sliced streams may start partway through a superblock and a byte.
    bases = (0x3555, 0xbc01, 0x0001)
    fields = [rng.randrange(64) for _ in range(24)]
    for phase, offset in product(range(8), repeat=2):
        stream = sum(code << (offset+6*i) for i, code in enumerate(fields[phase:]))
        for k in range(16):
            bitpos = offset + 6*k
            coded = (bases[(phase+k)//8], (stream >> bitpos) & 63)
            assert coded == (bases[(k+phase)//8], fields[k+phase])
    assert [raw for raw in range(65536) if not raw & 0xffc0] == list(range(64))


def xs_census():
    # A finite half is sign * m * 2^(max(E,1)-25). Multiplication by an
    # integer keeps the subnormal quantum >= 2^-24. Its odd significand must
    # fit 11 bits and the highest set bit must have exponent <= 15.
    finite = 2 * 31 * 1024
    exact = finite + 2*63      # coefficient zero; both zero bases for all other coefficients
    for magnitude in range(1, 33):
        multiplicity = 2 * (1 if magnitude == 32 else 2)  # base signs and coefficient signs
        for m in range(1, 2048):
            n = magnitude*m
            odd = n // (n & -n)
            if odd >= 2048:
                continue
            if m < 1024:       # subnormal half base, E=0 only
                exponents = 1
            else:              # floor(log2(n)) + E - 25 <= 15
                exponents = min(30, 41 - n.bit_length())
            exact += multiplicity * exponents
    changed = finite * 64 - exact
    assert (exact, changed, finite*64) == (1128420, 2934812, 4063232)

    # Cross-check the counting criterion with independent IEEE encodings on
    # each exponent, both signs, signed zero, boundary mantissas and all codes.
    for sign, e, frac in product((0, 1), range(31), (0, 1, 3, 511, 1022, 1023)):
        h = (sign << 15) | (e << 10) | frac
        base = F16.unpack(U16.pack(h))[0]
        mantissa = frac + (1024 if e else 0)
        for coeff in range(-32, 32):
            n = abs(coeff)*mantissa
            predicted = (not n or (n // (n & -n) < 2048
                                    and n.bit_length()-1 + max(1, e)-25 <= 15))
            x = base * coeff
            word = f32(x)
            assert value(word) == Fraction(base)*coeff
            if not n:
                assert word >> 31 == (sign ^ (coeff < 0))
            try:
                survives = widen(half(x)) == word
            except OverflowError:
                survives = False
            assert survives == predicted
    x = mul(widen(0x3c01), f32(35-32))
    collapsed = widen(half(value(x)))
    assert (value(x), value(collapsed)) == (Fraction(3075, 1024), Fraction(3076, 1024))
    assert (x, collapsed) == (0x40403000, 0x40404000)
    assert IQ[8] == 1 and mul(x, f32(IQ[8])) != mul(collapsed, f32(IQ[8]))
    print("  IQ4_XS source scales and binary16 census  1,128,420 exact + 2,934,812 changed = 4,063,232")
    print("  IQ4_XS unit-dot collapse witness  0x40403000 vs 0x40404000")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN codebook verification | MI50 gfx906, 7900 XTX gfx1100, RTX 3090 sm_86")
    print("\nTrack 33. Uniform and packed integer codes")
    uniform_positions()
    uniform_preparation()
    seeded_blocks()
    uniform_traces()
    fragment_checks()
    uniform_refutations()
    print("\nTrack 34. Split bitplanes")
    bitplane_scatter()
    split_layout_and_dots()
    bitplane_refutations()
    print("\nTrack 35. Nibble lookup tables")
    four_nibble_words()
    lut_planes_and_dots()
    lut_trace_checks()
    mx_headers()
    xs_source_scales()
    xs_census()
    lut_refutations()
    print("\nPASS  All 16 formats across Tracks 33, 34 and 35 verified.")


if __name__ == "__main__":
    main()
