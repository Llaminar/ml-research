"""Deterministic MI50 Track 27–29 checks. Python 3.10+, standard library only.

The finite word fixtures model the specified instruction graphs. Durations use
rational calibration inputs and describe schedule projections. The six native
IQ grids are embedded at the end as compressed little-endian bytes.
"""
import base64
import hashlib
import math
import random
import struct
import zlib
from fractions import Fraction as F
from functools import lru_cache
from itertools import accumulate, permutations, product


U32 = struct.Struct("<I")
FP32 = struct.Struct("<f")
U16 = struct.Struct("<H")
FP16 = struct.Struct("<e")
SIGN = 1 << 31
ONE = 0x3f800000
cache = lru_cache(maxsize=16384)


@cache
def value(word):
    return F(FP32.unpack(U32.pack(word))[0])


@cache
def rn(x, negative_zero=False):
    """Round an exact rational once, nearest-even, returning binary32 bits."""
    if not x:
        return SIGN if negative_zero else 0
    n, d = abs(x.numerator), x.denominator
    e = n.bit_length() - d.bit_length()
    if n << max(-e, 0) < d << max(e, 0):
        e -= 1
    unit = max(-126, e) - 23
    divisor = d << max(unit, 0)
    q, r = divmod(n << max(-unit, 0), divisor)
    q += 2*r > divisor or (2*r == divisor and q % 2)
    if q == 1 << 24:
        e += 1
        q >>= 1
    bits = 0x7f800000 if e > 127 else (max(e + 126, 0) << 23) + q
    return bits | (SIGN if x < 0 else 0)


@cache
def add(x, y):
    return rn(value(x) + value(y), x == y == SIGN)


@cache
def mul(x, y):
    return rn(value(x) * value(y), bool((x ^ y) & SIGN))


@cache
def reciprocal(x):
    return rn(1 / value(x))


def fold(words, initial=0):
    for w in words:
        initial = add(initial, w)
    return initial


def widen(h):
    return U32.unpack(FP32.pack(FP16.unpack(U16.pack(h))[0]))[0]


def narrow(word):
    return U16.unpack(FP16.pack(FP32.unpack(U32.pack(word))[0]))[0]


def ceildiv(n, d):
    return -(-n // d)


def signed(byte):
    return byte if byte < 128 else byte - 256


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


# Track 27. Compact K32 layouts, signed lane alphabets and live metadata.
LINEAR = {
    "Q4_0": (-8, 7), "Q4_1": (0, 15), "Q4_K": (0, 15),
    "Q5_0": (-16, 15), "Q5_1": (0, 31), "Q5_K": (0, 31),
    "Q6_K": (-32, 31), "Q3_K": (-4, 3), "Q2_K": (0, 3),
    "Q2_0": (-1, 2), "Q8_0": (-128, 127), "Q8_1": (-128, 127),
    "Q8_K": (-128, 127),
}
IQ4 = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
MX4 = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
NIBBLES = {"IQ4_NL": IQ4, "IQ4_XS": IQ4, "MXFP4": MX4}
# Grid name, lanes per word, high index bits per word, sign-byte offset.
GEOMETRY = {
    "IQ2_XXS": ("iq2xxs", 8, 0, 4), "IQ2_XS": ("iq2xs", 8, 1, 5),
    "IQ2_S": ("iq2s", 8, 2, 5), "IQ3_XXS": ("iq3xxs", 4, 0, 8),
    "IQ3_S": ("iq3s", 4, 1, 9), "IQ1_S": ("iq1s", 8, 3, None),
    "IQ1_M": ("iq1s", 8, 3, None),
}
PARITY = ("IQ2_XXS", "IQ2_XS", "IQ3_XXS")


def native_grids():
    grids = {}
    for name, encoded in GRID_DATA.items():
        grids[name] = zlib.decompress(base64.b32decode(encoded))
    assert sum(map(len, grids.values())) == 33792
    assert hashlib.sha256(b"".join(grids.values())).hexdigest() == GRID_DIGEST
    return grids


def parity_mask(s):
    x = s & 127
    folded = x ^ (x >> 4)
    folded ^= folded >> 2
    return x | (((folded ^ (folded >> 1)) & 1) << 7)


def lane(fmt, p, i, grids):
    if fmt in GEOMETRY:
        name, size, bits, signs = GEOMETRY[fmt]
        group, pos = divmod(i, size)
        high = int.from_bytes(p[32//size:32//size+2], "little")
        step = 4 if fmt == "IQ1_M" else bits
        index = p[group] + 256*((high >> (group*step)) & ((1 << bits)-1))
        b = grids[name][size*index + pos]
        if signs is None:
            return signed(b)
        mask = p[signs+i//8]
        if fmt in PARITY:
            mask = parity_mask(mask)
        return -b if mask & (1 << (i % 8)) else b
    nib = (p[i % 16] >> (4*(i//16))) & 15 if len(p) >= 16 else 0
    if fmt in NIBBLES:
        return NIBBLES[fmt][nib]
    if fmt.startswith("Q8"):
        return signed(p[i])
    if fmt.startswith("Q5"):
        code = nib + 16*((p[16+i//8] >> (i % 8)) & 1)
    elif fmt == "Q6_K":
        code = nib + 16*((p[16+i//4] >> (2*(i % 4))) & 3)
    elif fmt in ("Q3_K", "Q2_K"):
        code = (p[4*(i//16)+i%4] >> (2*(i//4 % 4))) & 3
        if fmt == "Q3_K":
            code += 4*((p[8+i//8] >> (i % 8)) & 1)
    elif fmt == "Q2_0":
        code = (p[i//4] >> (2*(i % 4))) & 3
    else:
        code = nib
    return code + LINEAR[fmt][0]


def packed_fields(codes, bits):
    word = sum(x << (j*bits) for j, x in enumerate(codes))
    return word.to_bytes(ceildiv(len(codes)*bits, 8), "little")


def encode_linear(fmt, lanes):
    codes = [x-LINEAR[fmt][0] for x in lanes]
    if fmt.startswith("Q8"):
        return struct.pack("<32b", *lanes)
    if fmt == "Q2_0":
        return packed_fields(codes, 2)
    if fmt in ("Q3_K", "Q2_K"):
        low = bytes(sum((codes[h+j+4*t] & 3) << (2*t) for t in range(4))
                    for h in (0, 16) for j in range(4))
        return low + (packed_fields([c >> 2 for c in codes], 1) if fmt == "Q3_K" else b"")
    low = bytes((x & 15) | ((y & 15) << 4) for x, y in zip(codes[:16], codes[16:]))
    if fmt.startswith(("Q5", "Q6")):
        return low + packed_fields([c >> 4 for c in codes], 2 if fmt == "Q6_K" else 1)
    return low


def grid_block(fmt, indices, masks):
    _, size, bits, signs = GEOMETRY[fmt]
    raw = bytes(i & 255 for i in indices)
    if bits:
        step = 4 if fmt == "IQ1_M" else bits
        raw += packed_fields([i >> 8 for i in indices], step)
    if signs is not None:
        assert signs == len(raw) and len(masks) == 4
        raw += bytes(masks)
    assert len(indices)*size == 32
    return raw


def catalog_checks(grids):
    images = {}
    for fmt, (low, high) in LINEAR.items():
        size = high-low+1
        seen = set()
        for c in range(size):
            lanes = [low + (c+13*i) % size for i in range(32)]
            raw = encode_linear(fmt, lanes)
            actual = [lane(fmt, raw, i, grids) for i in range(32)]
            assert actual == lanes
            seen.update(actual)
        assert seen == set(range(low, high+1))
        images[fmt] = seen

    for fmt, table in NIBBLES.items():
        seen = {lane(fmt, bytes([p])*16, i, grids) for p in range(256) for i in range(32)}
        assert seen == set(table)
        images[fmt] = seen
    for s in range(256):
        mask = parity_mask(s)
        assert mask == (s & 127) + 128*((s & 127).bit_count() % 2)
        assert mask.bit_count() % 2 == 0

    for fmt, (name, size, bits, signs) in GEOMETRY.items():
        grid = grids[name]
        count = 256 << bits
        assert len(grid) == count*size
        seen = set()
        for idx in range(count):
            indices = [(idx+13*j) % count for j in range(32//size)]
            for reverse in (0, 255):
                masks = [(idx ^ (29*j) ^ reverse) & 255 for j in range(4)]
                raw = grid_block(fmt, indices, masks)
                for i in range(32):
                    expected = signed(grid[size*indices[i//size]+i%size])
                    mask = masks[i//8]
                    if fmt in PARITY:
                        mask = (mask & 127) | (((mask & 127).bit_count() % 2) << 7)
                    if signs is not None and mask & (1 << (i % 8)):
                        expected = -expected
                    z = lane(fmt, raw, i, grids)
                    assert z == expected
                    seen.add(z)
        if fmt.startswith("IQ1"):
            expected_image = {-1, 0, 1}
        else:
            mags = (8, 25, 43) if fmt.startswith("IQ2") else (
                (4, 12, 20, 28, 36, 44, 52, 62) if fmt == "IQ3_XXS" else range(1, 16, 2))
            expected_image = {sign*m for sign in (-1, 1) for m in mags}
        assert seen == expected_image
        images[fmt] = seen
    assert len(images) == 23
    for alphabet in images.values():
        for z in alphabet:
            assert struct.unpack("<b", bytes([z & 255])) == (z,)
    assert {f for f, a in images.items() if min(a) >= 0} == {"Q4_1", "Q4_K", "Q5_1", "Q5_K", "Q2_K"}
    for byte in range(256):
        for g in range(8):
            q2, q6 = bytearray(8), bytearray(24)
            q2[g] = q6[16+g] = byte
            fields = tuple((byte // 4**j) % 4 for j in range(4))
            assert [lane("Q2_0", q2, 4*g+j, grids) for j in range(4)] == [x-1 for x in fields]
            assert [lane("Q6_K", q6, 4*g+j, grids) for j in range(4)] == [16*x-32 for x in fields]
    print("  All 23 signed lane alphabets verified, including 33,792 native grid bytes and 128 parity selectors.")


def slab_payload(fmt, raw, grids):
    """Block producer decodes whole planes into eight little-endian dot4 words."""
    if fmt == "IQ2_S":
        buf = []
        for g, low in enumerate(raw[:4]):
            idx = low + 256*((raw[4] >> (2*g)) & 3)
            for j, b in enumerate(grids["iq2s"][8*idx:8*idx+8]):
                buf.append(-b if raw[5+g] & (1 << j) else b)
    elif fmt == "Q2_0":
        buf = [((b >> shift) & 3)-1 for b in raw for shift in (0, 2, 4, 6)]
    else:
        buf = [b & 15 for b in raw[:16]] + [b >> 4 for b in raw[:16]]
        if fmt == "IQ4_XS":
            buf = [IQ4[c] for c in buf]
        elif fmt in ("Q5_K", "Q6_K"):
            bits = 1 if fmt == "Q5_K" else 2
            high = int.from_bytes(raw[16:], "little")
            buf = [c + 16*((high >> (bits*i)) & ((1 << bits)-1)) + LINEAR[fmt][0]
                   for i, c in enumerate(buf)]
        else:
            assert fmt == "Q4_K"
    return struct.pack("<32b", *buf)


def packed_halves(a, b):
    ax, bx = struct.unpack("<8I", a), struct.unpack("<8I", b)
    halves = [0, 0]
    for g, (x, y) in enumerate(zip(ax, bx)):
        for shift in (0, 8, 16, 24):
            halves[g//4] += signed((x >> shift) & 255) * signed((y >> shift) & 255)
        assert abs(halves[g//4]) <= 16*128**2
    return tuple(halves)


def commit(fmt, meta, act_scale, act_sum, halves, acc, successive):
    """One binary32 rounding per native operation, after staged half loads."""
    base, code = meta
    b = widen(base)
    lo, hi = halves
    if fmt == "Q6_K":
        s, t = (mul(b, rn(signed(byte))) for byte in code.to_bytes(2, "little"))
    elif fmt == "IQ2_S":
        s, t = (mul(mul(b, rn(F(1, 2)+n)), rn(F(1, 4))) for n in (code & 15, code >> 4))
    else:
        if fmt == "IQ4_XS":
            b = mul(b, rn((code & 63)-32))
        term = mul(mul(act_scale, b), rn(lo+hi))
        if fmt in ("Q4_K", "Q5_K"):
            corr = mul(mul(act_scale, widen(code)), rn(act_sum))
            return add(add(acc, term), corr) if successive else add(acc, add(term, corr))
        return add(acc, term)
    return add(acc, mul(act_scale, add(mul(s, rn(lo)), mul(t, rn(hi)))))


def coded_metadata(fmt, base, code):
    if fmt in ("Q4_K", "Q5_K"):
        scale = mul(widen(base & 65535), rn(code & 63))
        minimum = mul(widen(base >> 16) ^ SIGN, rn(code >> 6))
        return narrow(scale), narrow(minimum)
    return base & 65535, code


def slab_checks(grids):
    rng = random.Random(27)
    activations = [tuple(int(i == j) for i in range(32)) for j in range(32)]
    activations += [(-128,)*32, (-128, 127)*16, (0,)*32, tuple(rng.randrange(-128, 128) for _ in range(32))]
    formats = ("Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "IQ2_S", "Q2_0")
    # Three columns, two strips (including a one-column tail), four K32 visits.
    for fmt in formats:
        blocks, slab = {}, {}
        bits = {"Q4_K": 12, "Q5_K": 12, "Q6_K": 16, "IQ4_XS": 6, "IQ2_S": 8, "Q2_0": 0}[fmt]
        pitch, phase, shift = 3, 6, 5
        bases = [0x3811 << 16 | h for h in (0x3c01, 0x03ff, 0xbc09, 0x8000, 0x37ff, 0x4001)]
        codes = []
        for k, col in product(range(4), range(3)):
            if fmt == "IQ2_S":
                raw = grid_block(fmt, [rng.randrange(1024) for _ in range(4)], rng.randbytes(4))
            elif fmt == "IQ4_XS":
                raw = rng.randbytes(16)
            else:
                low, high = LINEAR[fmt]
                raw = encode_linear(fmt, [rng.randint(low, high) for _ in range(32)])
            code = rng.randrange(1 << bits)
            codes.append(code)
            base = bases[(0 if k < 2 else 3) + col]
            blocks[k, col] = (raw, coded_metadata(fmt, base, code))
        bit_plane = (int.from_bytes(packed_fields(codes, bits), "little") << shift).to_bytes(
            ceildiv(shift+len(codes)*bits,8), "little")
        for start, width in ((0, 2), (2, 1)):
            records = bytearray()
            for k, local in product(range(4), range(width)):
                col = start+local
                raw, staged = blocks[k, col]
                if bits:
                    # Code and base planes use the original pitch across strip boundaries.
                    bit = shift+(k*pitch+col)*bits
                    window = int.from_bytes(bit_plane[bit//8:bit//8+3], "little")
                    code = (window >> (bit % 8)) & ((1 << bits)-1)
                    base = bases[(k+phase)//8*pitch+col]
                    meta = coded_metadata(fmt, base, code)
                    assert code == codes[k*pitch+col] and meta == staged
                else:
                    meta = staged  # Q2_0 has a per-block half scale.
                payload = slab_payload(fmt, raw, grids)
                assert struct.unpack("<32b", payload) == tuple(lane(fmt, raw, i, grids) for i in range(32))
                records.extend(payload + (struct.pack("<H", meta[0]) if fmt == "Q2_0" else struct.pack("<HH", *meta)))
            stride = 34 if fmt == "Q2_0" else 36
            for k, local in product(range(4), range(width)):
                offset = (k*width + local)*stride
                meta = (struct.unpack_from("<H", records, offset+32)[0], 0) if stride == 34 else (
                    struct.unpack_from("<HH", records, offset+32))
                slab[k, start+local] = (records[offset:offset+32], meta)
        for row, a in enumerate(activations):
            packed = struct.pack("<32b", *a)
            scale = (0x3f803001, 0xbf000100, SIGN)[row % 3]
            for col, successive in product(range(3), (False, True)):
                ref = out = SIGN
                for k in range(4):
                    raw, meta = blocks[k, col]
                    lanes = [lane(fmt, raw, i, grids) for i in range(32)]
                    dots = (dot(a[:16], lanes[:16]), dot(a[16:], lanes[16:]))
                    payload, loaded = slab[k, col]
                    packed_dots = packed_halves(packed, payload)
                    assert (loaded, packed_dots) == (meta, dots)
                    ref = commit(fmt, meta, scale, sum(a), dots, ref, successive)
                    out = commit(fmt, loaded, scale, sum(a), packed_dots, out, successive)
                    assert ref == out
    print("  Fused and slab output words agree for six formats, both correction orders and all 32 one-hot probes.")


def scale_counterexamples(grids):
    q6 = bytearray(24)
    q6[0], q6[16], q6[20] = 0xf1, 2, 3
    iq2 = bytes.fromhex("000001000000000000")
    for fmt, raw, code, target in (("Q6_K", q6, 0x7f01, 3937), ("IQ2_S", iq2, 0xf0, F(1333, 8))):
        payload = slab_payload(fmt, raw, grids)
        probes = [bytes(int(i == j) for i in range(32)) for j in (0, 16)]
        outputs = [value(commit(fmt, (0x3c00, code), ONE, 1, packed_halves(a, payload), 0, False))
                   for a in probes]
        assert outputs == [1, target]
        # First probe fixes the shared scale at 1/p. Exhaust all nonzero first bytes.
        for p in range(-128, 128):
            if p:
                assert not -128 <= target*p <= 127
    assert lane("Q4_K", bytes(16), 0, grids) == 0
    assert value(commit("Q4_K", (0x3c00, 0xbc00), ONE, 1, (0, 0), 0, False)) == -1
    # One active weight, activations [1,127,64,...,64]. Combining the
    # correction before adding the accumulator preserves the low bit here.
    for fmt in ("Q4_K","Q5_K"):
        meta = 0x3c00, narrow(rn(-8192))
        assert [value(commit(fmt, meta, ONE, 2048, (1,0), rn(2**24), order))
                for order in (False,True)] == [1,0]
    assert lane("IQ4_XS", bytes([8])*16, 0, grids) == 1
    original = commit("IQ4_XS", (0x3c01, 35), ONE, 1, (1, 0), 0, False)
    assert (original, widen(narrow(original))) == (0x40403000, 0x40404000)
    print("  Dual-scale one-hot outputs (1, 3937) and (1, 1333/8) exclude every shared int8 scale.")
    print("  Dropping the minimum loses -1. Narrowing IQ4_XS changes 0x40403000 to 0x40404000.")


# Compact and slab bytes/K32, source unpack VALU, row VALU.
COSTS = (
    ("IQ4_XS", 17, 36, 64, 11), ("IQ2_S/66", F(41, 4), 36, 66, 14),
    ("IQ2_S/74", F(41, 4), 36, 74, 14), ("IQ3_XXS", F(49, 4), 34, 72, 11),
    ("Q5_K", 22, 36, 46, 12), ("Q6_K", F(105, 4), 36, 28, 14),
    ("Q4_K", 18, 36, 24, 12), ("Q8_0", 34, 34, 1, 11),
)
READ, WRITE = F("806.7"), F("661.5")
DENSE, MOE = F("4879.072"), F("4702.72")
# Independent Lean certificates. Each cell is (ideal, spilled) in thousandths.
SPEEDUPS = (
    ((1086,478),(1087,486),(1000,388),(1124,486),(1221,540),(1285,576)),
    ((1070,533),(1071,542),(1000,387),(1115,512),(1194,576),(1241,618)),
    ((1079,537),(1080,546),(1000,393),(1127,522),(1216,589),(1269,633)),
    ((1097,497),(1098,506),(1000,385),(1145,501),(1255,565),(1325,608)),
    ((1057,488),(1058,495),(1000,406),(1082,490),(1146,530),(1188,558)),
    ((1030,514),(1030,522),(1000,428),(1045,504),(1078,534),(1099,555)),
    ((1030,474),(1030,482),(1000,369),(1047,452),(1080,486),(1101,509)),
    ((1000,457),(1000,462),(1000,430),(1000,464),(1000,467),(1000,469)),
)
STORE_FIRST = ((321,81,65),(321,81,65),(257,65,65),(257,65,65),
               (385,97,97),(641,161,161),(769,193,177),(None,None,None))
# Dense hot/spill, MoE hot/spill. Each pair is (first win, permanent win).
NO = (None, None)
PHASE = (
    ((65,65),NO,(17,17),(207,260)), ((65,65),(323,370),(17,17),(75,86)),
    ((65,65),(263,309),(17,17),(73,82)), ((65,65),NO,(17,17),(111,134)),
    ((129,129),NO,(33,33),(240,322)), ((321,321),(1025,1025),(81,81),(241,241)),
    ((257,257),NO,(65,65),(1008,1442)), (NO,NO,NO,NO),
)


def thresholds(wins):
    first = next((m for m, w in enumerate(wins, 1) if w), None)
    permanent = len(wins)-wins[::-1].index(False)+1 if False in wins else 1
    return first, permanent if permanent <= len(wins) else None


def thousandths(ratio):
    return math.floor(1000*ratio + F(1, 2))


def crossover_checks():
    for i, (name, d, s, u, c) in enumerate(COSTS):
        copy = name == "Q8_0"
        speedups = []
        for m in (595, 2048, 12, 32, 64, 128):
            rate = DENSE if m >= 595 else MOE
            t = ceildiv(m, 16 if copy or rate == MOE else 64)
            fused = d/READ + (t*u+m*c)/rate
            ideal = d/READ + ((t if copy else 1)*u+m*c)/rate
            spilled = ideal + s/WRITE + ceildiv(m, 16)*s/READ
            speedups.append((thousandths(fused/ideal), thousandths(fused/spilled)))
        assert tuple(speedups) == SPEEDUPS[i], (name, speedups)

        for j, (tile, rate) in enumerate(((64, DENSE), (16, DENSE), (16, MOE))):
            # Clear every rational denominator once. All subsequent arithmetic
            # is in the same integer time unit, including each strict comparison.
            prices = (d/READ, s/WRITE, s/READ, u/rate, c/rate, (d+s)/WRITE)
            denom = math.lcm(*(p.denominator for p in prices))
            compact, store, read, unpack, row, production = (int(p*denom) for p in prices)
            stored, hot, spill = [], [], []
            for m in range(1, 8193):
                visits = ceildiv(m, 16 if copy else tile)
                reads = ceildiv(m, 16)*read
                work = m*row
                fused = compact + visits*unpack + work
                ideal = compact + (visits if copy else 1)*unpack + work
                assert (ideal < fused) == (not copy and m > tile)
                assert ideal + store + reads > fused
                stored.append(ideal + store < fused)
                # A physical Q8 copy has the same native consumer on both arms.
                roof = max(visits*unpack + work, compact)
                hot_time = roof if copy else max(unpack, compact) + work
                spill_time = production + max(roof, reads) if copy else max(unpack, production) + max(work, reads)
                hot.append(hot_time < roof)
                spill.append(spill_time < roof)
                if name == "IQ2_S/66" and j == 2 and m in (64, 128):
                    assert (spill_time < roof) == (m == 128)
                if m <= 16:
                    charge = F(ideal + store + reads - fused, denom)
                    assert charge == s/WRITE + s/READ > 0
                    assert round(charge*10**7) == {34: 935454, 36: 990480}[s]
            expected = STORE_FIRST[i][j]
            assert thresholds(stored) == (expected, expected)
            if not copy:
                assert expected == 1 + tile*math.floor(1 + s*rate/(WRITE*u))
                assert u/rate + (d-s)/READ < 0
            if j != 1:
                pos = 0 if j == 0 else 2
                assert (thresholds(hot), thresholds(spill)) == PHASE[i][pos:pos+2]
    print("  Exact crossover sweep m=1..8192. IQ2_S (66 VALU) phased spill loses at 64, wins at 128.")
    print("  All 96 speedup cells verified. Q5_K MoE64 ideal 1.146x, Q6_K MoE32 ideal 1.045x,")
    print("  Q4_K MoE12 spilled 0.369x, Q8_0 dense2048 spilled 0.462x. Cold 34/36 B copies both lose.")


def cache_trace(events, discard=True):
    slots = [None]*4
    reads = writes = 0
    for op, line in events:
        slot = line % len(slots)
        old = slots[slot]
        hit = old is not None and old[0] == line
        if op == "retire":
            assert hit
            writes += old[1] and not discard
            slots[slot] = None
        else:
            reads += op == "read" and not hit
            writes += bool(old and old[1] and not hit)
            slots[slot] = (line, op == "store" or bool(hit and old[1]))
    return reads, writes


def resource_checks():
    staircase = []
    for v in range(1, 257):
        allocated = ceildiv(v, 4)*4
        waves = min(10, 256//allocated)
        assert waves == max(w for w in range(1, 11) if w*allocated <= 256)
        staircase.append(waves)
    assert staircase == sorted(staircase, reverse=True)
    for nt, mt, v, lds, alloc, limit, grid in (
            (64,16,71,10752,72,3,160), (64,32,83,12800,84,3,80),
            (128,32,114,21504,116,2,48)):
        assert ceildiv(v, 4)*4 == alloc
        assert min(staircase[v-1], 65536//lds) == limit
        assert ceildiv(512, mt)*ceildiv(320, nt) == grid
    assert [ceildiv(595, t) for t in (16,32,64)] == [38,19,10]
    assert [ceildiv(2048, t) for t in (16,32,64)] == [128,64,32]
    assert ceildiv(512,64)+ceildiv(83,32) == 11
    assert [sum(ceildiv(m,16) for m in hist) for hist in ((16,16),(8,24))] == [2,3]
    for m in (0, 1, 4, 16, 32, 595, 2048):
        tiles = [range(j, min(j+16, m)) for j in range(0, m, 16)]
        j, u, c = 12, 46, 12
        fused = sum(j*(u+len(rows)*c) for rows in tiles)
        hoisted = j*(ceildiv(m,64)*u + m*c)
        once = j*(bool(m)*u+m*c)
        assert fused-hoisted == j*(ceildiv(m,16)-ceildiv(m,64))*u
        assert hoisted-once == j*(ceildiv(m,64)-bool(m))*u
    cap = 1 << 22
    for k, s, expected in ((2560,34,1542),(2560,36,1456),(10240,34,385),(10240,36,364)):
        stride = k//32*s
        for reserve in (0, cap % stride, cap-1):
            width = (cap-reserve-1)//stride
            assert reserve+width*stride < cap <= reserve+(width+1)*stride
            if reserve == 0:
                assert width == expected
                if k == 2560:
                    assert width//64*64 == {34:1536, 36:1408}[s]
    for f, s, mib in ((256,34,1020),(256,36,1080),(320,36,1350)):
        required = 3*512*2560*f//32*s
        assert cap < required == mib*2**20 < 16*2**30
        assert (required <= 2**30) == (mib == 1020)  # One GiB of free VRAM.
    assert 1020*2**20 == 1069547520
    resident = [("store", 0), ("read", 0), ("retire", 0)]
    assert cache_trace(resident) == (0, 0) and cache_trace(resident, False) == (0, 1)
    assert cache_trace([("store",0), ("read",4), ("read",0)]) == (2, 1)
    raw = bytes(range(224, 256))
    assert struct.pack("<32b", *(lane("Q8_0", raw, i, {}) for i in range(32))) == raw
    assert (ceildiv(32,16)-1)*1 == 1  # Spurious nominal setup saving on the two-tile control.
    print("  gfx906 NT64/MT16, NT64/MT32, NT128/MT32 admit 3, 3, 2 CTAs/CU at 71, 83, 114 VGPRs.")
    print("  Strict 4 MiB strip widths at K2560 are 1542/1456. Two congruent lines cause a dirty eviction.")
    print("  Full expert layers need 1020/1080 MiB at F256 and 1350 MiB at F320 (36 B/K32).")


# Track 28. Exact operand lifts and ordered coarse-to-fine routing.
def slice_digits(n):
    sign = -1 if n < 0 else 1
    h, l = divmod(abs(n), 128)
    return sign*h, sign*l


def lifting_checks():
    direct = shifted = exceptional = 0
    zeros = []
    for w in range(65536):
        sign, field, frac = w & 0x8000, (w >> 7) & 255, w & 127
        x = FP32.unpack(U32.pack(w << 16))[0]
        if field == 255:
            assert math.isnan(x) if frac else math.isinf(x)
            exceptional += 1
            continue
        if not field and not frac:
            zeros.append(narrow(w << 16))
            assert widen(zeros[-1]) == w << 16
            continue
        if field:
            m, e = 128+frac, field-127
        else:
            shift = 8-frac.bit_length()
            m, e = frac << shift, -126-shift
        assert 128 <= m <= 255
        # Give each nonzero word a half-normal exponent of zero, including BF16 subnormals.
        normal = sign | (15 << 10) | ((m-128) << 3)
        assert U16.unpack(FP16.pack(math.ldexp(x, -e)))[0] == normal
        assert math.ldexp(FP16.unpack(U16.pack(normal))[0], e) == x
        shifted += 1
        if -14 <= e <= 15:
            half = sign | ((e+15) << 10) | ((m-128) << 3)
            assert half == narrow(w << 16) and widen(half) == w << 16
            direct += 1
    assert (direct, shifted, exceptional, zeros) == (7680, 65278, 256, [0, 0x8000])

    for n in range(-16383, 16384):
        h, l = slice_digits(n)
        assert max(abs(h), abs(l)) <= 127 and h*128+l == n
    offsets = 0
    for sign, m, e in product((-1,1), range(128,256), range(7)):
        n = sign*m*2**e
        h, l = slice_digits(n)
        assert -127 <= h <= 127 and -127 <= l <= 127 and 128*h+l == n
        offsets += 1
    assert offsets == 1792
    for digits in ((1,2),(129,131),(128,254),(131,255 << 7),(128,255 << 6)):
        quantum = min(abs(n) & -abs(n) for n in digits)
        for limit in (127, 16383):
            admissible = any(all(n % (1 << k) == 0 and abs(n >> k) <= limit for n in digits)
                             for k in range(16))
            assert admissible == (max(map(abs, digits)) <= quantum*limit)
    assert slice_digits(255 << 7)[0] > 127
    # A shift E normalizes all lanes iff E belongs to the intersection of the intervals.
    for emin, spread in product((-133,-20,0,90), range(41)):
        emax = emin + spread
        shifts = [e for e in range(emin-16, emax+16)
                  if all(-14 <= exp-e <= 15 for exp in (emin,emax))]
        assert shifts == list(range(emax-15, emin+15))
        assert bool(shifts) == (spread <= 29)
    assert (rn(2**20), rn(F(1,2**20))) == (0x49800000, 0x35800000)
    assert 20-15 > -20+24  # Even the least positive half subnormal cannot bridge this gap.
    for shift in range(-160,161):
        pair = [math.ldexp(1, e-shift) for e in (20,-20)]
        try:
            restored = [FP16.unpack(FP16.pack(x))[0] for x in pair]
        except OverflowError:
            assert pair[0] >= 2**16
        else:
            assert restored != pair
    activation = rn(1+F(1,4096))
    assert activation != widen(narrow(activation)) == ONE
    # Separate block scales must be restored before accumulating the half-pair dots.
    lifted = exact = F(0)
    for g, (u, v) in enumerate(((-10,3),(5,2),(0,-7))):
        left = [value(widen(0x3800+((i+g) % 128)*8)) for i in range(32)]
        right = [value(widen(0xbc00+(i % 128)*8)) for i in range(32)]
        pairs = [dot(left[i:i+2], right[i:i+2]) for i in range(0,32,2)]
        lifted += F(2)**(u+v)*sum(pairs)
        exact += dot([x*F(2)**u for x in left], [y*F(2)**v for y in right])
    assert lifted == exact
    print("  Of 65,536 BF16 words, 7680 embed directly as half normals and 65,278 with a shift. Both zero signs survive.")
    print("  32,767 radix-128 integers and 1792 signed exponent-offset cases reconstruct. Spread 40 fails even with subnormals.")


def bilinear_checks():
    rng = random.Random(28)
    for _ in range(512):
        qw, qh = ([rng.randint(-128,127) for _ in range(32)] for _ in range(2))
        # Common integer units of 1/16. Each operand has its own dyadic scale.
        sw, sh = rng.choice((1,2,4)), rng.choice((2,4,8))
        a, b = [sw*x for x in qw], [sh*x for x in qh]
        r, v = ([rng.randint(-3,3) for _ in range(32)] for _ in range(2))
        w, h = [x+y for x,y in zip(a,r)], [x+y for x,y in zip(b,v)]
        k32 = sum(packed_halves(struct.pack("<32b", *qw), struct.pack("<32b", *qh)))
        assert k32 == dot(qw,qh) == value(rn(k32))
        center = sw*sh*k32
        delta = dot(w,h)-center
        av, rh = dot(a,v), dot(r,h)
        assert delta == av+rh == av+dot(r,b)+dot(r,v)
        aa, bb = dot(a,a)*dot(v,v), dot(r,r)*dot(h,h)
        assert av*av <= aa and rh*rh <= bb
        # Square only a positive remainder when testing |delta| <= sqrt(aa)+sqrt(bb).
        remainder = delta**2-aa-bb
        assert remainder <= 0 or remainder**2 <= 4*aa*bb
        # Evaluate the native split graph and bound each rounding error in the same units.
        partials, error = [], F(0)
        for start in range(0,32,8):
            acc = 0
            for i in range(start,start+8):
                exact = value(acc)+F(w[i]*h[i], 256)
                acc = rn(exact)
                error += abs(value(acc)-exact)
            partials.append(acc)
        total = 0
        for part in partials:
            exact = value(total)+value(part)
            total = add(total,part)
            error += abs(value(total)-exact)
        radius = F(ceil_sqrt(aa)+ceil_sqrt(bb), 256) + error
        assert abs(value(total)-F(center,256)) <= radius
    for x, bound in ((-128,41943040),(127,41290240)):
        acc = 0
        for _ in range(640):
            acc += 4*x*x
            assert acc <= bound < 2**31
        assert acc == bound
    assert 512*4 == 2048 and 512*(2560//32)*4 == 163840
    print("  512 K32 bilinear residual and native split-K enclosure fixtures passed.")


def ceil_sqrt(n):
    root = math.isqrt(n)
    return root + (root*root < n)


def survivors(boxes, k):
    tau = sorted((lo for lo, _ in boxes), reverse=True)[k-1]
    return tau, [i for i, (_, hi) in enumerate(boxes) if hi >= tau]


def ranked(words, ids, k):
    return [(i, words[i]) for i in sorted(ids, key=lambda i: (-value(words[i]), i))[:k]]


def router_screen_checks():
    checks = 0
    for boxes in product(((-1,0), (0,2), (1,3)), repeat=4):
        for corner in product((0,1), repeat=4):
            raw = [rn(box[side], i % 2 == 1) for i, (box, side) in enumerate(zip(boxes,corner))]
            for k in range(1,5):
                tau, kept = survivors(boxes,k)
                assert all(value(raw[j]) < tau for j in range(4) if j not in kept)
                assert ranked(raw, kept, k) == ranked(raw, range(4), k)
                checks += 1
    assert checks == 5184
    # h is one-hot, so the split-K native score is exactly the first weight.
    for weights, expected_count in (([F(2)]*10+[F(7,4)]*5+[F(0)]*497, 15), ([F(0)]*512,512)):
        boxes = []
        for w in weights:
            center = round(w)
            radius = abs(w-center)
            boxes.append((center-radius,center+radius))
        tau, kept = survivors(boxes,10)
        words = [rn(w) for w in weights]
        assert len(kept) == expected_count and tau == weights[0]
        assert ranked(words, kept, 10) == ranked(words, range(512), 10) == list(enumerate(words[:10]))
        time = F(1,4) + F(len(kept),512)
        if len(kept) == 15:
            assert time == F(143,512) and 1/time == F(512,143)
            assert 1-time == F(369,512)
            assert F("7.23")*time == F(103389,51200)
            assert F("7.77")*time == F("2.17013671875")
        else:
            assert time == F(5,4)
    print("  5184 ordered winner checks. Retaining 15/512 gives 512/143 = 3.58042x and a 7.23 -> 2.01932 ms roof.")
    print("  A flat router retains all 512 experts and costs 1.25x the original compute time.")


def softmax_checks():
    # Positive pre-exponentiated masses at a common shift. No transcendental
    # approximation enters the partition or probability endpoint comparisons.
    checks = 0
    for box in product(((1,2),(2,5),(4,7)), repeat=3):
        zl, zu = map(sum, zip(*box))
        totals, probabilities = [], [[],[],[]]
        for masses in product(*box):
            z = sum(masses)
            totals.append(z)
            for j, mass in enumerate(masses):
                p = F(mass,z)
                probabilities[j].append(p)
                # Replay fixes the selected numerator. Only the other masses vary.
                lo, hi = mass + zl-box[j][0], mass + zu-box[j][1]
                pl, pu = F(mass,hi), F(mass,lo)
                assert pl <= p <= pu and rn(pl) <= rn(p) <= rn(pu)
                assert pu-pl == F(mass*(hi-lo),lo*hi) and pu/pl-1 == F(hi-lo,lo)
            checks += 1
        assert (min(totals), max(totals)) == (zl,zu)
        for (a,b), ps in zip(box, probabilities):
            assert min(ps) == F(a,a+zu-b) and max(ps) == F(b,b+zl-a)
    assert checks == 216
    for w in (0, 1, 0x007fffff, 0x00800000, 0x3effffff, 0x3f000000):
        left, right = value(w), value(w+1)
        mid = (left+right)/2
        eps = (right-left)/1024
        assert rn(mid) == w+(w % 2)
        assert (rn(mid-eps), rn(mid+eps)) == (w,w+1)
        assert rn(left) == rn(left+2*eps) == w
    print("  216 positive-mass softmax corners attain the partition and probability bounds. Six midpoint ties verified.")


@cache
def fixture_expf(w):
    """Enclose the correctly rounded exponentials used by the finite fixtures."""
    x = value(w)
    if x <= -151:
        # e > 2 gives a single binary32 cell over this entire tail interval.
        assert rn(F(1,2**151)) == 0
        return 0
    assert -1 <= x <= 0
    term = total = F(1)
    for k in range(1,20):
        term *= x/k
        total += term
    # Odd and following even truncations of the decreasing alternating series.
    lo, hi = total, total+term*x/20
    assert rn(lo) == rn(hi)
    return rn(lo)


def butterfly(lanes, strides, op):
    assert len(lanes) == 64
    for stride in strides:
        lanes = [op(word, lanes[i ^ stride]) for i, word in enumerate(lanes)]
    return lanes


def wave_publish(logits):
    full = (32,16,8,4,2,1)
    local = [max(logits[i::64], key=value) for i in range(64)]
    maxima = butterfly(local, full, lambda a,b: a if value(a) >= value(b) else b)
    mass = [fixture_expf(add(w, maxima[i % 64] ^ SIGN)) for i,w in enumerate(logits)]
    totals = butterfly([fold(mass[i::64]) for i in range(64)], full, add)
    probs = [mul(w, reciprocal(totals[i % 64])) for i,w in enumerate(mass)]
    winners = ranked(probs, range(512), 10)
    selected = [p for _, p in winners]+[0]*54
    sums = butterfly(selected, (16,8,4,2,1), add)
    output = [mul(p, reciprocal(z)) for p,z in zip(selected[:10],sums)]
    return winners, probs, totals, sums[:10], output


def publication_checks():
    tail, half, tiny = rn(-256), 0xbf317218, rn(-F(1,2**26))
    assert [fixture_expf(w) for w in (0,tail,half,tiny)] == [ONE,0,rn(F(1,2)),ONE]
    logits = [tiny]+[0]*10+[tail]*501
    assert [i for i,_ in ranked(logits,range(512),10)] == list(range(1,11))
    _, raw_kept = survivors([(value(w),value(w)) for w in logits],10)
    assert 0 not in raw_kept
    winners, *_ = wave_publish(logits)
    assert [i for i,_ in winners] == list(range(10))
    row_a, row_b = [0]*10+[tail]*502, [0]*10+[half]*4+[tail]*498
    boxes = [(value(a),value(b)) for a,b in zip(row_a,row_b)]
    assert survivors(boxes,10) == (0, list(range(10)))
    for row, total, prob, selected_sum, expected in (
            (row_a,10,0x3dcccccd,0x3f800000,0x3dcccccd),
            (row_b,12,0x3daaaaab,0x3f555556,0x3dcccccc)):
        assert ranked(row, range(512),10) == list(enumerate([0]*10))
        winners, probs, totals, sums, output = wave_publish(row)
        assert totals == [rn(total)]*64 and winners == list(enumerate([prob]*10))
        assert max(probs[10:]) < min(probs[:10])
        assert sums == [selected_sum]*10 and output == [expected]*10
    # A non-singleton tail can certify publication when every tail mass
    # rounds to zero. Scatter the winners across all eight wave64 visits.
    ids = [0,65,130,195,260,325,390,455,504,511]
    boxes = [(0,0) if i in ids else (-256,-200) for i in range(512)]
    assert survivors(boxes,10) == (0,ids)
    assert fixture_expf(rn(-256)) == fixture_expf(rn(-200)) == 0
    for side in (0,1):
        winners, _, _, _, words = wave_publish([rn(pair[side]) for pair in boxes])
        assert [i for i,_ in winners] == ids and words == [0x3dcccccd]*10
    print("  Raw-logit winners 1..10 become published IDs 0..9 under rounded probability ties.")
    print("  Wave64 full sums are 10 and 12. Selected sums are 0x3f800000 and 0x3f555556.")
    print("  All ten normalized weight words change from 0x3dcccccd to 0x3dcccccc.")


def ozaki_checks():
    passes = [2560//w for w in (1,2,4)]
    assert passes == [2560,1280,640]
    for a,b,t in product(range(1,5),range(1,5),range(7)):
        pairs = [(i,j) for i,j in product(range(a),range(b)) if i+j <= t]
        assert len(pairs) == sum(min(b,t+1-i) for i in range(min(a,t+1)))
        if t < min(a,b):
            assert len(pairs) == math.comb(t+2,2)
    for overhead in (F(0),F(1,256),F(1),F(4)):
        assert (4/(4+overhead) < 1) == (overhead > 0)
        assert (4/(3+overhead) > 1) == (overhead < 1)
    cases = 0
    for h,l,g,m in product((-63,-32,-1,0,1,32,63), repeat=4):
        p, q = h*g, l*m
        mid = signed((h+l) & 255)*signed((g+m) & 255)
        exact = (128*h+l)*(128*g+m)
        assert 128**2*p + 128*(mid-p-q) + q == exact
        assert exact-(128**2*p+128*(h*m+l*g)) == q
        cases += 1
    assert cases == 2401
    assert 127+127 == 254 and signed(254) == -2
    assert 2*63 <= 127 < 2*64 and 4*64**2 == 128**2
    print("  2401 admitted Karatsuba products reconstruct. 127+127 wraps to -2. Full 2x2 dot4 loses at positive overhead.")


# Track 29. Sequence coordinates and portable word-level state fixtures.
LENGTH = 595
ENDPOINTS = (*range(64,LENGTH,64), LENGTH)


def balanced(n):
    return tuple((i+1)*LENGTH//n-i*LENGTH//n for i in range(n))


def fragments(lengths):
    start = 0
    for end in accumulate(lengths):
        assert end > start
        yield start, end
        start = end


def aligned_partitions():
    for mask in range(1 << (len(ENDPOINTS)-1)):
        cuts = [p for i,p in enumerate(ENDPOINTS[:-1]) if mask & (1 << i)] + [LENGTH]
        yield tuple(b-a for a,b in zip([0]+cuts, cuts))


def sequence_checks():
    # A receiver stores immutable FP32 bytes by logical rank. Arrival varies
    # independently of the evaluation order. Each row carries an absolute tag.
    rows = [(rn(2**24), rn(-2**24), rn(i+1), SIGN) for i in range(LENGTH)]
    full = tuple(fold(r[1:], r[0]) for r in rows)
    assert value(full[0]) == 1 and value(fold((rows[0][2],rows[0][1],0),rows[0][0])) == 0
    planes = [b"".join(U32.pack(r[j]) for r in rows) for j in range(4)]
    orders = tuple(permutations(range(4)))
    for n in range(1,LENGTH+1):
        out = []
        for c,(start,end) in enumerate(fragments(balanced(n))):
            assert start == c*LENGTH//n and end == (c+1)*LENGTH//n
            banks = [None]*4
            for rank in orders[c % len(orders)]:
                packet = planes[rank][4*start:4*end]
                banks[rank] = struct.unpack(f"<{end-start}I",packet)
            out.extend(add(add(add(a,b),d),e) for a,b,d,e in zip(*banks, strict=True))
        assert tuple(out) == full
    assert [end-start for start,end in fragments((128,128,192,147))] == [128,128,192,147]
    print("  All 595 balanced partitions preserve absolute row order and canonical TP4 fold words.")


@cache
def wy_chunk(start, length, state, history):
    """Scalar WY fixture. W and U0 are local, every correction uses incoming S.
    Convolution history and the chunk-end state are both live at an aligned cut.
    """
    carry = state
    words = []
    for row in range(start,start+length):
        x = rn((13*row % 17)-8)
        u0 = add(x, mul(rn(F(1,4)), history))
        w = rn(F(row % 3+1,256))
        corrected = add(u0, mul(w,state) ^ SIGN)
        carry = add(carry, mul(rn(F(1,32)), corrected))
        words.append(add(corrected,carry))
        history = x
    return carry, history, tuple(words)


def wy_trace(lengths, reset=False):
    state, history = ONE, 0
    records = []
    for start,end in fragments(lengths):
        if reset:
            state, history = ONE, 0
        for p in range(start,end,64):
            length = min(end-p,64)
            state, history, words = wy_chunk(p,length,state,history)
            records.append((p,length,state,history,words))
    return records


def kv(pos):
    return pos, (pos*5 % 7), rn((pos*13 % 19)-9)


def query(i, prefix):
    # Frozen two-key causal query with absolute-ID tie breaking and a
    # rounded softmax on exactly representable scores 0 or -1.
    keys = sorted(prefix, key=lambda k: (abs(k[1]-(i % 7)),k[0]))[:2]
    scores = [0 if k[1] == i % 7 else -1 for k in keys]
    masses = [fixture_expf(rn(s-max(scores))) for s in scores]
    inv = reciprocal(fold(masses))
    result = fold(mul(mul(m,inv),k[2]) for m,k in zip(masses,keys))
    return tuple(k[0] for k in keys), result


def causal_replay(lengths, reset=False):
    slots = 23
    ring = [None]*slots
    for p in range(-3,0):
        ring[p % slots] = kv(p)
    out = []
    for start,end in fragments(lengths):
        if reset and start:
            ring = [None]*slots
        for i in range(start,end):
            ring[i % slots] = kv(i)
            visible = [ring[p % slots] for p in range(max(-3,i-slots+1),i+1)]
            if reset:
                visible = [v for v in visible if v is not None]
            out.append(query(i,visible))
    return out, tuple(sorted(v for v in ring if v is not None))


def state_checks():
    full = wy_trace((LENGTH,))
    assert [record[1] for record in full] == [64]*9+[19]
    count = 0
    for lengths in aligned_partitions():
        assert all(x % 64 == 0 for x in lengths[:-1]) and lengths[-1] % 64 == 19
        assert sum(lengths) == LENGTH and wy_trace(lengths) == full
        count += 1
    assert count == 512
    lengths = (128,128,192,147)
    assert wy_trace(lengths, reset=True) != full
    assert wy_trace((63,532)) != full
    baseline = [query(i,[kv(p) for p in range(max(-3,i-22),i+1)]) for i in range(LENGTH)]
    final_cache = tuple(kv(p) for p in range(LENGTH-23,LENGTH))
    for shape in (lengths, (448,128,19), (128,64,64,64,64,64,64,83), balanced(16)):
        assert causal_replay(shape) == (baseline, final_cache)
    assert causal_replay(lengths,reset=True)[0] != baseline
    # Same next chunk and convolution history, two reachable predecessor states.
    s1, h1, _ = wy_chunk(0,64,ONE,0)
    s2, h2, _ = wy_chunk(0,64,0,0)
    assert s1 != s2 and h1 == h2
    assert wy_chunk(64,64,s1,h1)[2] != wy_chunk(64,64,s2,h2)[2]
    durations = (3,1,4,2)
    end = 0
    for ready, duration in zip((0,0,1,4),durations):
        start = max(ready,end)
        end = start+duration
    assert end == sum(durations) > max(durations)
    print("  All 512 WY-aligned partitions preserve chunk outputs and carried states, including the 19-row tail.")
    print("  [128, 128, 192, 147] preserves WY and QSA prefix words. Resetting either carry changes outputs.")


def fifo(compute, transfer):
    p = q = 0
    for a,b in zip(compute, transfer, strict=True):
        p += a
        q = max(p,q)+b
    return q


def uniform(n, t, w, alpha, g, u):
    return max(t+alpha+w/n+(n-1)*(g+u), w+t/n+n*alpha+(n-1)*u)


def uniform_best(domain,t,w,alpha,g,u):
    """Adjacent-count threshold on each side of the compute/link boundary."""
    candidates = []
    for compute in (True,False):
        side = [n for n in domain if (t-w+n*(g-alpha) >= 0) == compute]
        if side:
            slope, numerator = (g+u,w) if compute else (alpha+u,t)
            candidates.append(next((x for x,y in zip(side,side[1:]) if slope*x*y >= numerator),side[-1]))
    return min((uniform(n,t,w,alpha,g,u),n) for n in candidates)


def schedule_checks():
    cases = 0
    for n in range(1,5):
        for services in product(range(3),repeat=2*n):
            a, b = services[:n], services[n:]
            assert fifo(a,b) == max(sum(a[:k+1])+sum(b[k:]) for k in range(n))
            cases += 1
    assert cases == 7380
    cases = 0
    for t,w,alpha,gamma,v,u in product(map(F,(0,2,7)),map(F,(0,3,7)),
                                         (0,F(1,2)),(0,F(1,3)),(0,F(1,5)),(0,F(3,2))):
        g = gamma+v
        for n in range(1,9):
            a, b = t/n, w/n+alpha
            finish = fifo([a]+[a+g]*(n-1),[b]*n)
            assert finish+(n-1)*u == uniform(n,t,w,alpha,g,u)
            if b <= a+g:
                assert finish-(t+(n-1)*g) == b
            else:
                assert finish == w+n*alpha+a
            cases += 1
    assert cases == 1152
    cases = 0
    for t,w,alpha,g,u,domain in product(map(F,(0,2,12)),map(F,(0,3,10,20)),(0,F(1,2)),
                                         (0,F(1,3)),(0,1,F(5,2)),
                                         ((1,), (1,2,4), (2,5,10), (1,4,5,8), tuple(range(1,11)))):
        assert uniform_best(domain,t,w,alpha,g,u) == min((uniform(n,t,w,alpha,g,u),n) for n in domain)
        cases += 1
    assert cases == 720
    print("  FIFO cut formula matched 7380 ragged schedules, 1152 uniform schedules and 720 optimizer cases.")


def ragged_price(lengths,t,w,alpha,g,u):
    compute = [t*rows/LENGTH+(g if i else 0) for i,rows in enumerate(lengths)]
    wire = [alpha+w*rows/LENGTH for rows in lengths]
    return fifo(compute,wire)+(len(lengths)-1)*u


def optimal_cuts(t,w,alpha,g,u):
    cells = {(0,0): (F(0),())}
    best = []
    for n in range(1,len(ENDPOINTS)+1):
        for end in ENDPOINTS:
            p = t*end/LENGTH + (n-1)*g
            entries = []
            for start in (0,*ENDPOINTS):
                if start >= end:
                    break
                if (n-1,start) in cells:
                    prev, path = cells[n-1,start]
                    rows = end-start
                    finish = max(prev,p)+alpha+w*rows/LENGTH
                    entries.append((finish,path+(rows,)))
            if entries:
                cells[n,end] = min(entries)
        finish, path = cells[n,LENGTH]
        best.append((finish+(n-1)*u,path))
    return min(best)


def wire_checks():
    t, w, alpha = F(160), F("20.30"), F("0.05")
    payload = LENGTH*2560*4
    pairs = tuple(permutations(range(4),2))
    assert len(pairs) == 12 and sum(payload for _ in pairs) == 73113600
    for n, expected in ((4,("5.075","15.225","5.125","15.175")),
                        (8,("2.5375","17.7625","2.5875","17.7125"))):
        finish = fifo([t/n]*n, [alpha+w/n]*n)
        exposed = finish-t
        assert (w/n,w-w/n,exposed,w-exposed) == tuple(map(F,expected))
    assert uniform_best(range(1,11),t,w,alpha,0,1) == (F("168.11"),5)
    brute = [(ragged_price(ns,t,w,alpha,0,1),ns) for ns in aligned_partitions()]
    best_cost, best_shape = optimal_cuts(t,w,alpha,0,1)
    assert best_cost == min(brute)[0] == F(276587,1700)
    # Different two-fragment prefix finishes can be hidden by the final
    # compute stage. An optimal traceback need only attain the common price.
    winners = sorted(shape for cost,shape in brute if cost == best_cost)
    assert winners == [(448,128,19), (512,64,19)] and best_shape in winners
    assert ragged_price((128,128,192,147),t,w,alpha,0,1) > best_cost
    # Cold sequence batches each fetch all blocks. Disjoint final-column strips
    # cover every physical block at its original multiplicity.
    sizes = (17,22,34,36,18)
    batches = balanced(4)
    sequence_fetches = [j for _ in batches for j in range(len(sizes))]
    strip_fetches = [j for strip in ((0,1),(2,3,4)) for j in strip]
    assert sum(sizes[j] for j in sequence_fetches) == 4*sum(sizes)
    assert sum(sizes[j] for j in strip_fetches) == sum(sizes)
    bmu = ragged_price(batches,t,w,alpha,0,0)
    # Illustrative strip service includes a serialized 2 ms packing/drain step.
    bs = fifo([t/2]*2,[alpha+w/2]*2)+2
    tie = (bs-bmu)/3
    assert tie > 0
    for reload in (0,tie/2,tie,tie*2):
        assert (bs < bmu+3*reload) == (reload > tie)
        assert (bs == bmu+3*reload) == (reload == tie)
    # Policy optima can use different counts. Include the unsplit sequence arm.
    strip_costs = [uniform(k,t,w,alpha,0,0)+2 for k in (1,2,4)]
    for reload in (0,1,10):
        seq_costs = [uniform(n,t,w,alpha,0,reload) for n in (1,2,4,8)]
        assert (min(strip_costs) < min(seq_costs)) == any(all(s < b for b in seq_costs) for s in strip_costs)
    print("  PCIe3 wire reference 20.30 ms. Explicit 12-pair FP32 push at 595 x 2560 totals 73,113,600 B.")
    print("  At 4/8 uniform batches the exposed wire is 5.125/2.5875 ms including startup.")
    print("  Optimal uniform count 5 costs 168.11 ms. Aligned optima [448, 128, 19] and [512, 64, 19] tie at 276587/1700 ms.")
    print(f"  Zero-reread strips beat four cold sequence batches above {tie} ms per extra sweep in the strip fixture.")


def publication_progress():
    # A state is the set of retired events. Three independent producers deliver
    # immutable words. Two consumers each require a subset of those producers.
    counted = 0
    data = (rn(2**24),rn(-2**24),ONE)
    for deps in product(range(8), repeat=2):
        seen, pending = set(), [0]
        while pending:
            done = pending.pop()
            if done in seen:
                continue
            seen.add(done)
            next_states = [done | (1 << i) for i in range(3) if not done & (1 << i)]
            for c, mask in enumerate(deps):
                flag = 1 << (3+c)
                acquired = mask & done
                visible = [data[i] for i in range(3) if acquired & (1 << i)]
                ready = len(visible) == mask.bit_count()
                assert ready == (acquired == mask)
                if done & flag:
                    assert ready
                elif ready:
                    # Ports can reuse a payload. Notification counts distinct producers.
                    ports = [i for i in (2,0,1,2) if mask & (1 << i)]
                    banks = {i:data[i] for i in range(3) if acquired & (1 << i)}
                    assert fold(banks[i] for i in ports) == fold(data[i] for i in ports)
                    next_states.append(done | flag)
            assert bool(next_states) == (done != 31)
            pending.extend(next_states)
        counted += len(seen)
    assert counted == 1069


def barrier_checks():
    for t, c in product(((9,1),(1,9),(4,4)),repeat=2):
        for deps in product(((),(0,),(1,),(0,1)), repeat=2):
            d = [max((t[i] for i in group),default=0) for group in deps]
            beta, delay = F(5,2), F(1,4)
            global_finish = max(t)+beta+max(c)
            split_finish = max(x+delay+y for x,y in zip(d,c))
            hidden = max(t)+max(c)-max(x+y for x,y in zip(d,c))
            assert hidden >= 0 and (hidden > 0) == all(x < max(t) or y < max(c) for x,y in zip(d,c))
            assert global_finish-split_finish == beta+hidden-delay
            if t == (9,1) and c == (1,9):
                if deps == ((0,),(1,)):
                    assert hidden == 8
                if deps == ((0,1),(0,1)):
                    assert hidden == 0
    # Separate matched serial windows in microseconds, with and without a
    # removable straggler. Charge notification once per replaced barrier.
    beta, notify = F(5,2), F(1,4)
    windows = [(9,1)]*150+[(9,9)]*(1632-150)
    global_us = sum(max(t)+beta+9 for t in windows)
    split_us = sum(max(t[0]+1,t[1]+9)+notify for t in windows)
    gross, skew = 1632*beta/1000, F(150*8,1000)
    assert (gross,skew) == (F("4.08"),F("1.20"))
    assert (global_us-split_us)/1000 == gross+skew-1632*notify/1000
    publication_progress()
    print("  1069 ready-admission states across 64 graphs complete. Matched stragglers hide 8 time units.")
    print("  1632 barriers at 2.5 us give 4.08 ms gross, plus 1.20 ms in the disjoint recoverable-skew fixture.")


def cta_steps(slots, state):
    producer, waiting, retired = state
    if waiting+retired < slots and waiting+(producer == "resident") < slots:
        yield producer,waiting+1,retired
    if producer == "queued" and waiting < slots:
        yield "resident",waiting,retired
    if producer == "resident":
        yield "published",waiting,retired
    if producer == "published" and waiting:
        yield producer,waiting-1,retired+1


def schedule_refutations():
    lengths = balanced(16)
    assert (lengths.count(37),lengths.count(38)) == (13,3)
    def tiles(rows):
        return ceildiv(rows,32)
    def waves(rows):
        return ceildiv(4*tiles(rows),60)
    assert (tiles(LENGTH),4*tiles(LENGTH),waves(LENGTH)) == (19,76,2)
    assert (sum(map(tiles,lengths)),sum(map(waves,lengths))) == (32,16)
    t, w, alpha = F(160), F("20.30"), F("0.05")
    assert w/15 == F(203,150)
    for v,u in ((0,2),(1,1),(2,0)):
        loss = ragged_price(lengths,t,w,alpha,v,u)-(t+w+alpha)
        assert loss >= 15*(v+u)-w > 0
    # Count directed edge traffic for two transfers. Each edge has its own capacity.
    size, bandwidth = LENGTH*2560*4, F(12_000_000)  # bytes and bytes/ms
    for paths, expected in (((("up",),("up",)),2), ((("up",),("down",)),1), ((("local",),("up",)),1)):
        demand = {edge:sum(size for path in paths if edge in path) for edge in ("up","down","local")}
        assert max(demand.values())/bandwidth == expected*size/bandwidth
        if expected == 2:
            assert size/(bandwidth/2) == demand["up"]/bandwidth
    for slots in (1,60):
        state = ("queued",0,0)
        for w in range(slots):
            target = ("queued",w+1,0)
            assert target in cta_steps(slots,state)
            state = target
        assert not list(cta_steps(slots,state))
        state = ("queued",0,0)
        for target in (("resident",0,0),("published",0,0)):
            assert target in cta_steps(slots,state)
            state = target
        for i in range(slots):
            for target in (("published",1,i),("published",0,i+1)):
                assert target in cta_steps(slots,state)
                state = target
        assert state == ("published",0,slots)
    print("  Sixteen cold sweeps reverse overlap above 203/150 ms per reload. Tile waves grow from 2 to 16.")
    print("  GDN corrections serialize. Shared directed PEX flows halve bandwidth. Consumer-first grids stall at 1 and 60 slots.")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN MI50 verification | exact words and rational schedule models")
    print("\nTrack 27. Unpack-once int8 slabs and LDS amortization")
    grids = native_grids()
    catalog_checks(grids)
    slab_checks(grids)
    scale_counterexamples(grids)
    crossover_checks()
    resource_checks()
    print("\nTrack 28. Packed dot lifting and certified coarse-to-fine routing")
    lifting_checks()
    bilinear_checks()
    router_screen_checks()
    softmax_checks()
    publication_checks()
    ozaki_checks()
    print("\nTrack 29. Off-CU SDMA microbatches and split barriers")
    sequence_checks()
    state_checks()
    schedule_checks()
    wire_checks()
    barrier_checks()
    schedule_refutations()
    print("\nPASS  All three tracks verified.")


# Lossless encoding of the six reflected native grids at revision b175b9e5.
# Each Lean table chunk contributes 128 little-endian bytes, excluding its fallback.
GRID_DATA = {
    "iq2xxs": (
        b"PDNIKVK3SLSCADH34UFDVA7OP67RSLGJTAWLLU6VFEJGF7EQMRTS37PICW4DP2AVBNHQG7QM5EK4WB56A6URLPZX3LTOLECZ"
        b"TFTTTBFPV5R6AEZARZ4TWPQXONPY4MM5R4ANQFVVY4VSAE4YVGGPAEO2A7W4PT7EJSIETFCJTDNEPFNSZUYZDQQGBBFIGL7E"
        b"PYP6SOFT4DCOQK6BJEL2CEVLBI5DWOU3BGKGHFYBR6FTEG6QPSAYZ47TSJHWBAN7AALMHATFAJHFSICAX4AZM6Y3HUAOPBTZ"
        b"ACPCXEJ26WCYXAEKGSEBAR3FLTFKXSEDSDXJNKA4SEGDDJKPV6JM2JDENL3URLFBHRCFLMMC5MIIOFNIVG2ZINQJOVD6ZFZC"
        b"OYV2VEP5Q5UGGEPROTWHK5IBVTTIBVYMDWA6AIYU44NPTGYFYDV3VZC3OFDFKJMUJNIHYCYLSQRKFIN2DMBIWUX2YST4GJOK"
        b"2HUUUQDZ2PWWUO6BPDA5SPOXDK76COICM2CKY3UJVKF35Y26HDBKD522QYBF6WQA4ZSBCJEOLOBKOIJPNQSL37ZVAJ4TLBDC"
        b"KF7WSGVTIGAEZLABXYNIK6XOJE3D6O7ZTR2AEULMGOJF4XG52VVY5STGZSJNDEE5DLSDKAL3FQMALT25HJ57VQ4SGZTENELG"
        b"2SRTDXLL2G5KPJVBVV6XVRWHXAMDB3KSUCAEFWDSK35VI73VLX7GDTUA63KKCJHIFJNZCP7PASLNI==="
    ),
    "iq2xs": (
        b"PDNHKV6RSXSDACH3OUF2UQP5643RHEBQHDY65S3RTNEWYEES6CWJKP2UATTA2KTCME6EARLQXZAEKYBOQCSQLNAQCX7Y7DMF"
        b"VEEMZDNQ7C4SCFP7J6GQJMBQCL436NQSQIXCORWF46UZ4KAVT52HVYSUYTRGOIKUPRPOXBLB4G5UAUU7VPIEXQN6T2DTWACY"
        b"7ACAES2ADSADZW3XID7P7EANSPKZH4JCBUYCURQVBXANR7IDJAVANDANLAWAZADZADW223SADMFV6BQ6BOPQ24GKM4RZAO2X"
        b"INONFWMQQ5DL2MLUQMIJJKCGXE345SIXCUG4VWOI5AFDPFFPY3ZGIOUZ5NTDJ5FXY2VYIFLFBRCXAEHBX4GXKPZCQ2FFDGEA"
        b"SMYG4FRQBGCMDRSNESLQUTDCMF2GWE4MEQ5KK3UEGN2MAJFAP5HSF6WOROIEKRCEUSRN65GKXQJJLA5QN2S3S2IOHCBZHSGO"
        b"ZDC4IYU53CI44JVYGO7RFPIID224I6TMSWPMJZZJADCIX6KRCOBFGIIKEGCEOPXUNHBDA5M56LVNYK5XPUF4OSC7QWJ2ZLIO"
        b"LQC4JDGACSJH6T2BXGJ2PMCAPYFCYEMKG4RSEAJJEYYDC6ROBYAXME7GG2FWQWT6Z3GMYAQNQVVLEUMPKNMO4CXSJ664LTOE"
        b"GWDYXB2BBHOJKY4O35RPAKL4EOCDSFVBFWF7DJZRIDXISOOGLZDODG4YMOTJI4Y2BDTBQ6AZBHCON3GIK3OGSLCUYS2NOMQ2"
        b"UOAWS45FLRTYC2K3SXN53EFG2JPQNBJB65DWWXOGJEE23XINBRJWNLYJBOUHOSEZWBGGBVMW5AMSNXKD5S5L6GWNJIMZR5FJ"
        b"2RPUMSAOA65RSIZGZQCXNLV4BWJOOCKAZAY5KUGOPANCPZRWZHLSYY4LWINSXK2K5JX2F7LHMWBZAE5MDEYXZ2GJ4FRGGRU2"
        b"QQ6FJ5KQ6V6CY5BVODSU5H262ICDLXM3WGDWPBMV5BUBBDBPS6QA3PWITTNI2CUQRQB7MWJWJQ7RFJGIXFZHMA3SHY6THP3G"
        b"7BVUKDIKC53A4DA7JZOPA3LQ3BMW3DT2WEALEATYDEYBWQA4AODWH4FQ63VK5OYBHYDZGNVOZZX7PUBREOD46HS4KJSAULLH"
        b"N4QEZ55UA3MUVSRZRN6HVVIE6GUNGMFRBF5LYLD7SJIUZIMQFNBNYBVDBJRNTJ3MGLF2TU2GGER7PXQD2RGC7B5RRRJSWSOQ"
        b"XQPUWUBR3EUYWYZQFYUJMYSHJFYOSQ6TRZVY77CGVNVC2OK3VQ3NJCVRLI5UDG3MVNEMB43EXW7WVIIJESJMZHCDDHXEIP64"
        b"WMW2DCK6K6RJ6R6RHRZBC3PQ5OYTVEPZ44D67ZR6XY======"
    ),
    "iq2s": (
        b"PDNILGLBO3SDACED775AUOQD667V6G43B4RWNUXOXY6LNW2JMKBZBBDHVXZSOMSK7YPZCUKL62A4RKHQDMRKHZAP2DFAPZED"
        b"ELR67R7MYGIVD4QXNGC32MBSFJ6ADEPR64XFXEEWXYXOZ56HONP6JT3ZWHQMR6G42U3RAGM7MX3A22OF26GULRXH4N62GWVS"
        b"BVDUNBJHIDFEIRH6XQZCCIZRSFI4VOHCNORLRHUH6XCGT2LLAKP7IRFGUUTTIMR63PWQS7VW2EJ72PHOHTDRGH7LERPD36LM"
        b"R2L3LASEY2OZ2VVAXXNFNKGIXDP5ECQXDF35SWRBEORZNLFQSFY2PPYVHIZO4NFXUUAYBSFIOBAOZNE4OXTVMIXPBMBQZNPB"
        b"AJAJCUKLA2UMROEX2MALMX5HSN4LLVABXTELQP6WQAMBSJIHUZLHYBLIMSKBFMERH4XX2BJQUWR5MXAKA63OIAEXDTUFU4WA"
        b"E4Z6YVH52EAGBHW4OIAZFVJXCX47FVRIDPOXD6RCUGT54QEROFL3SNKUMTONTDGML3SG4I3X3ENG77ZWWKWSE6NKIF6TMZDE"
        b"3SYG2DN24HMBU5GDEUJCNELQWDDA35KW3IFWWDNNEVV6YWDBBUPKHUM7XN5SWLRDF7KR5FVRVAFKZACFYZBMVRK5QKQBJEQT"
        b"QYGP3IAYORPCFCOVKECYULTVFSV5MJI4ZGEUPGNFJFAEARDSIIRKP7EFUAROHIMZJNMJD4OQZESTB3REAWI7DUGAEW3MQ6G2"
        b"7MJB2344QQD2ITZ3LYBGIZIQEEVSJ5LASKNB5WG7DVGIEPFQXU5YGMGZ4ENWDUTCOARD2TCGKYTSOSFECEVU2AOBSLA5KN25"
        b"RO54IGYZJ4NC6EMT7FE4QUAAW6PDJXAKJXBKMYVLOEQ33XMJTTOHEQPMKR5BEPAUYTJCC7AQGGER7BF4BEAFXBZTIHJBIBEQ"
        b"6UTAYD57OXSNDGVBMY3JU4FQK4XJBOT2SPDC3SKOKRB7EFMYGBSBOFJUJJLCWKM2IADUYYNCEOTEAPJKOSPBO7YK2WJ5YLSY"
        b"JABFAQUL5C4NKRNXLTQBKNWIH3JHLUNBKPYAAJNATDBHPVHHBJQKIAGS4FJQR2PVYLRHEQKE4KVCLFV6BISJN2SNFBFYH4XP"
        b"LFUKI34NSSMC5JHZRHNNF6JEJQCLLB42XFWYES2PMFNBB6525YNS76JWQGDEZJSQT7SHPQLWM4GUKUACTBZAUOWMHGCT25W3"
        b"L2A4PCS6UGLQTPRWLSX7AFZVVVTEMGZTJ5RXBE34P2ALSSY2O45OE5CH64HGAFPDOAP3DI34FRSQYZPIFCBUCRPFMMSL2VOK"
        b"WHOOJFARAEE7F4IO6EU4KWKORKIFUGIXSBKGJYHDKYMRVCSFGFEGMJOLY6RJEBS2J47MNIHCONGEC5KVLDY3DIVIJY7DMFHS"
        b"4XRUAKPLGRKHICDMBO54V3L3DEW3SDNPVXIWDURQMAZDWXGSJAL4T3LNDE2LTDJNQMDBVZDWWOQCVN4TUVSXFG2YTUX3PA4V"
        b"4PS3NLS2PG4V3Q46SUIZJW5OGKCDBS5QK7JU5FKRSTN2HERQXH6STJUS3ONOF3DJFSUYDXD62QR2NYO4NLPZZU43AGCSDZJS"
        b"L5FZVRSUF3H22BJW2C3LU5THIYTOL4SYRSGEPQSD4DSKNQIFPNB65JV43UJYEFZDBTZ4XZNFKJPMLSKFZLS6BY5EEFUXZUXX"
        b"VOQUM4PEGRM2KXSOOOJ5MSTL4U2FMXFSTSLCMDOVS3SPIUVGNUNHQFAR6OALLEGTICI7L4VWFWJFRXUOAVNEAJTPVNFAML4R"
        b"W5DV242ASDB7OY2QSDB2YWTJBYHHEWCU5YPID24DQS6HYZKJ4VSST2GI2NOZ43AOD2YJYPB5WXTTTEGIW7ZTDGEADL4WXCZ2"
        b"43ACF77VY7QMEP7GAAJVXEJ7A4MZYEJXMJAXTQA4OR4OAHDYZYYHGTJZF75G6AG2V33LYP72IDCAFF45P3PQDCKWM7Q4YNDM"
        b"MAHE43AIFZRGH3YDSWP4YYKSJAAKETBC43AEKYW6AYX62LL5DXAJU26NQS2MDDGEGIJJBYBZVCI7BN4BRVBLYDLOLBKIUBFF"
        b"KY2U5R2VEFFWTUW2ODXU4XI36S3JPDPDJF5MDF377XBNOLJVBABAIKEDUUYKWFMSS56V2UMDELOAAYGAFI26DGQAIIQQCESK"
        b"RG4VU7U4LZAKHNAAV3CMXD5VBOEJAHEAUTU3SCS4LHSCHZ3XKCSUH43YW2AAZJIC5BJPBVAQAC7PUSG6AC73UZFWAYALENGC"
        b"6JR322QMGSPQMKJOZQS3FNZ3FD5QSMTKJJB2C5RUKZEUI3UVIZ5RXLBDTOFOFT2BLOT5WPQG5ZBM3MTDQNVNZWTNV2JETEEG"
        b"F3DZGZTBSNQBWFYPQ4PA55BD4UYAFQBRGG7C2H6PRIQN4BTZEZIYRA4VIEQHHUAHONXQH7ZEDKSBTQUZQN75VXZCUK3QGAEY"
        b"ML2S6LNP7WVEYQTA6OQAAQT3HMYDRBYBS7YP4O2AQAECDGZYTPP3JWEJOEPDBRCJMXG3QOWVVTQTWV2RE4BETC3VAAA4D4VN"
        b"FV2FNX2S42LRAEHPHSUCQKA5MYUHG6SSDH3TWSMODRLD6JMKHQS6FZTZXJY76COBX4OXQHFEYW63FLBFEWMYNKBPL7VYZ2V4"
        b"LZTYJSI6VUR2Z6UYV63C2LJ7SZ7X4AEBZCHMI==="
    ),
    "iq3xxs": (
        b"PDNELEZRBZBTCCCDC5DEMRSGIZDGN3T7VQ7JGL7VI5LNENABMMODHMYAAXOM2EVMX7GQBHWM7SMWXVWADEEXIOEAQ5N4POYY"
        b"YDF236Q7ISRYB6YLDDADGLGBAJXWNUA3C54YDEQG5BQL2SPIMIVKWYXOQJFXDPRY36OG74UCN3VRZKYZ52XRKGEQWXTLHRZY"
        b"D56VCFQ52G4GESHDAW7JAV44DDVVHEIRN4QVNOVNUFGUWVX3RKHU6AGP6QUTBLDB2HABURD3QFARZX3GP4EICSHVQSJDV7RE"
        b"HTISJVOEJOFP5F2YKSQXOYUKQGDFEJ5BC2QPTCNM5N7NDH7A7LIJURQEGI66FKV67Q22CQDHEERUB5INHJNM3PR2XPWG3IDF"
        b"OS6WF3JKP5C2XFLISY66Y7ONROXYCGSFSIASVDONKMNQUJAE7MCNGR5DNBV3CRZHV2JQ3Y6ON2MPTJCGEJVCNBQYXHQZJK2O"
        b"M2AALIELIULLHREVQRQ4ABEW4A3QTOVAYMIW7HBUIWC5V2JTCVHCUOJA4SBNI3BU5QZRQLQ5EEODVXHWMP7YJITUBUOAJYOC"
        b"Y2CN3EVD3NJ2MHCU3UJ3HQWINIZ2ARQG6DI2AT74BYKLYCSH5R2JCZV5UJW27Q32BWIFTHVBBT6RUA2DPCO6DZKGEUJTHPKY"
        b"BCWAJM2JKJEJTOSXVTLYMF4RMT3APRFIMP4Q===="
    ),
    "iq3s": (
        b"PDNELFMLRLCTACCEBERCEIX677P64GPNOIUUHWRU6U22G7PPHUBQ4CWMXMGQGDQS6R34AQEBBCPJGLKQMCAPC4OIICZQ6DCD"
        b"BHTDHKGLIF7MMDOU44SMAAAL6ZAOFVDQLLAOPHHL5MBPGBISUCATT65OUD6CL4HEDEGDBAQNAU6KYAUXLHQJOBB4TYBSHGIA"
        b"BUZNSL7WYE2O7BVTOPEYNZI3MASJ3QEDUSJX2YC7CEKGDKUKJ2SKAQKQCTFSFJXCBB543XVQOKMTK5SZUP4YI5L2DFIJMKJG"
        b"TR55AIEC45RL7LVAOZ2FQ7WFWUVZ6FMYV7MJIRPJDJUZTUWBXXQV43QNSNFYJXIRNWWZKBHG3QD7W4I3ELFELVTQN2HDIXIF"
        b"AYIKIJLQCGMW4ANKXBX7NZUMVGBGJMKR5LRLADJAGHROGOLBWR4R5XVCHIVITZO4BOB4JQRTYJUITI6YVUFUYGMHLWAJBDKZ"
        b"52FXW33CNJ6LAZXTLVXQEMF3CVJOIBDHCWWMSM4JEHLBLG5NHLCKEGBY6EU4WXFLJKPPOACJJFKJEENBVYSLYTQGULP2C4YF"
        b"BN2V5H3QIXF5X3HFTVT2ZFMKJH5CVAPHK5MEZZFSV4J3QADI3QT25WHI3IDZBIHHLQB6QQFJTMWPNCYUEEIY5PRZITCBLXT5"
        b"ESQ2I3IWTURHAJAPNHET3DKTEOCRGFINIQRPRJEJWLYMSOTKVDDFPLZSFGOFPMNW2QXLFKNYL7BQLANB3EG45FTJGHCBXO3A"
        b"5VNC62BXYLMFNCURKDKDN7ITRS5BJWMGSRQJXUKKQSTCKUJI5W4YNFQCYWDC5UVFPFHWA36VQP522RBIWL2SZYLRCCPXI2LR"
        b"H4FCOV4MVBTIWZVSKR2FAZZE2CCEE47YFKVMESXUTEKS2A6DJKTVTHUQ2ENPDTFSQ3HHNEDINKEABVCAWWPSUBAJMSJTWOWU"
        b"62NFZDGONXCQ2RUMVOCUUENLEGFHWICJQ2TDBUSBGIU7KRG4QCBCNZGP7X4E4KJVSGJJCSSFXBFEFRB3YQKAVH7ERAAW43LS"
        b"E7LKRUKI32NQFKHTUKJQDBR7E2M43MQFY7CKG2KL6TNZSO4OO4IGFDJXHRR2Z6YMVJQVLQGSOS3FLOSYFK22EWSORUOL4MRO"
        b"US5ELVQUT63REQCNQFOWJRA3B2UKZWDEDIAEVANNFQRC2TJAFGJUKJ5JI2XXQUYCUZZ5BI2INI7G5O7R355TCIXJ4ZDMSGQZ"
        b"FNYBJUFKEZLFUFZV4UOMKQD2NCVJCTGLAHS6G3PSR3EAAYLCWFNFH73FGOAPRK34IM7O7V5YYOPHV2LXWNBV7P4J6WQCDRIH"
        b"RACVVDGAGXLF274Z2H2G5DIPRUDXKQH5G6OBIGBLGZVMEXYGJISSKXZK6FB7T6EB2C55WNIK4EH5SMBRZU======"
    ),
    "iq1s": (
        b"PDNHKW4LKYSEWCBD7775D3B2SUCMF2E65PC5NHT6KRAQQAN33475AVXFB5AFWXP4PWPIA4ZCNCFR6KC5SEPQI3IV4JBDQFYE"
        b"5X75HYYGHA3YE37Y7HXXHN7C6PLHUEGQ73OPM42M7NZ7TYWH354477X47BZ4YB5PPILHZAP2LTYV34D5R3DQBT3P6A43AXYY"
        b"WT7U2LAAZZBIB5XHNZ5WC4AWBC2D7LYHVY37QWHA6O6WHRCC4IWCQ2D7F3B7XAWXREC4OWLY2DLNSAGQP2PIFX367YD5U6Q3"
        b"QKZTCJP3ZZ6I7736RZ6QW3MYX3QO6KZWCK2J7DZPJ76JZ5XZPXNSHXZDK5WHRUKCY6UPAZGQKYQRYBFUWMKM6QNK2JQUAW3W"
        b"DTYLYZ5BMOSGH7JMCO4K5PZZDJUKXDXDPVXPZ7AX575O6GFUT4D2CHZMI767RQLSLAOMPFKTOFIXYEUOIOB7NM7LEA7IBKYJ"
        b"H36XE6A4Y4D62BYXKYQOABAENDP5UEIPK2QHZXAMBR2BABZQFYV6IKOZ2IYSFQB63MBS4P5Y7TQHFP73QDLY6AGEBFCH27MW"
        b"MECSMTUAQK3BRKHVELRT2DU7B5OMOHNYLL5M7ZKXEAB7U6KFMDRQIOAU5CA25ZLASQJR4FDS5BPYBKA3DXQ42JPPUULWV5YG"
        b"KC6OUHNL4CT6XODK3ED7J3FAPUYPIADE75DEB5LAU4PF5PF3BGYGUXYBWQBLNIUFRZIZDCI6BQYBBX7HYHH7CSMYUEFPCZBP"
        b"LRPPMAOXDHGHJYGFID2AJHYLPQPHBPKBWTMQAC62457PHZQCL3ID4N4Z3RFIY4DM6UDNOBOMAILQM6JTFC4E2XG44JRDYDCZ"
        b"B4ZTWIEAF5NOQGB4E3YL6ZO4BGQMDZ2EMT4HVNTIH4HVNDHGA6DNQO5PIRJLE6CWXFNI7KCYS2DWQTPUAV6Q77U6DYCHSURB"
        b"CIKJAHWWWMCFKXFX5V4TQCNMNCQWGJRUEA6VKCNONCQWGZHCCNSPO3CBERCCQMO26MVREZORILD6AMJSSGBPNZODREQECB3T"
        b"OPB4PDANPY27QPPN6OIOO743YFAUY3S4REEZVP5HOXSDFEKDBEO7ZONMCL6HXMMHY4V6CFZNMREQAAC2CKA2UJAAH4DAXM7U"
        b"R32ZFDQRIXQIOWVAQAQRA4U2R2NZGODBHYWKEAO2AKWUF3ITKGGCGMBOCYQUDD4PC6EGUG7RBI6G6IF7KYEIXSAIDFCWRCQW"
        b"HIDI7EMEU7PIMPB6AY7C3H43Z4DV4LYICE67D4NP67PBAZ6A6KU46BKBP5NCSS2LKVECEBO2FIJCX4HY3XU53HQ7EZ2ICGIA"
        b"XTX3G6FWUMFBWYRGBYQWZ2NID3APYPGEJWSIBLD4IBMEDUE3KUHMDQZBPJRGHDZNBXYRHG3ZPF5IRIGYQYQ3UJ2HJRLFIFQT"
        b"UUN6ESEUG3VHLIGGMRFEKONDS3IQSRQDBHO4HBXFCWMF2O4EKRXUKRBROZVY24IIFNUJ3AUYXFASF67IEREB6X5G3ZFQVWUX"
        b"S7A7U3AIF4HPCBNNKKOYQMFRQT4ZQ7VQBBZE2SAPRGUHS4RGAOBC3QOKIGC5TFCDVRPT4BPTFD6WBH5CTST32BUCRAVULS5V"
        b"YRUEJTCL6YAYEV7WUULTBHMAJOYAT7FTIX5RYA4E5FQUUIX2UB6XAPEUQHGJWHSHJTR7UYRTFUWULMKAGDZ2FBIKQZDT2GHK"
        b"V3QB6LCMEGAVGUFIKYIHP2C5GSWUEQ7E37KKMF3JAHRXYFJCHACQSTTBQJJ2BAEWJNTUNKOCQWMOVPKW5KIGXSGD363A4A2V"
        b"UEB5VNY5RTR2KWEAAXIKXP5YP5QDZL6CBCTUBURL6SFNSXJI5HF5JD4MDAWKBXTDGGHFOQMFKNMGTCO6Y6TNBQRJXBAGX3NC"
        b"W7VGI6OMGKLCFPSSU2VD6ZBJE26STWC4YV3MQP6VKHWU3CMFEPZRY6PHKQ42UZSUYV6MWOYVNTO3FDJLRJHFSRTSRTSJPEXM"
        b"KIU2WSB6OFC5FP6LFBDENMMNMZLM63DPTHR4UGHGSKKCOLB7BBUYKWSHG2IDZ4FAM4K3ILGLZNRGUZLZNQISBS6XLO3PVDCT"
        b"R25OEEXCT7ZLGRB6IQFJAZNHW5OKAL3Q5YGSVK3MHTS2ESZDIFBWLOKXU66DGNYUK5IW4UCM2YU4YT4Z4VKNGWJ6PFSU46PE"
        b"ALPGKUKHHFJ2O7DRTEBBP6SRS2UPZ4BLTVZMFZKDMWM2AMUAIR3MUACLTW3QYSE255NOAD72F3NG4JKWCJMR3OW6JHHUX5H4"
        b"2BYNC3RTQNFFUPMVXFFAFSHDQIPF76S3US6VGMWLCVCFORKTZEK5AQI7BU6ZL5CQGTIB47XJT5F7HJDPL62M3SKLMB6OQFQI"
        b"AZLLRE2WXFLDWNDK5DJ2CS2KUEFIKQ4PFYWREHNSCBCDUJH2KORD3IRXS7DBZ6SS2Q4U2X5ETCIK4FHJZKVVUVRN3W75HAE3"
        b"52O55GMJSS7I2KCMT43T3HRO2NLZVNGIV7NKZMULULXIOROOZK2GLKHJJRDXLUUPRNLKKDM46QQBE22BFRKGBKNYSMDAJ755"
        b"WXU66NDACCWVAG2HMCVSHNGJNGHAU2GYV2COOOTQNQP6ZBC5XNVCPPC6HCWQHH2WZA5ODMIODQFO4RQC5OAKOOTQEQMBV6BB"
        b"ZTQMBCVL3UHLR6ALB2OOGFOOUKZHKBGGCODK4PQYLYFCXM7Q7Y6TZ2UEYPFIBYO6JZ2Z23TK67WGAO3OYK4LN2W73XHRTNWS"
        b"TWGD3R3N5QBZ23SQM656W3FPW4K3TPLVW3JVTYYKVEVCKKVXUPHPFX3FV6X6KJW2NBMZDS23OWLLC4VZ5IWI6Q5C6K26XPEO"
        b"SNK6OY73OEVR7K6O5W6UXZ7SO3VDUQTR4WH722P5YMIZF5IDEA52KOVBFNH4IEM66VAZYC3UTUFYCUQ7KKUK4I2Y5NDDQAXW"
        b"XVYVOPQAZ2BUR2FGSLEEVHLUQP53ZBPQII7HQV56IAX224QL4W2TIIBRY764FVFJFWUP7NIA4JPL24R55APFW6FPQU6RW6VV"
        b"OA4MFPAWCJTUDO6OYJJLRF6SKIR4LBUQJ7EYQ7HPPMR4BDKAEM3AJNAN72OFMDMB3I665NLBNIKNI2IUNDRV5LJ5DPL3XWNV"
        b"G2ZCWNYUU7IVBJ7BACE7HFI3R7HA335BMCY7C7JXD3MVDEMCEVDZANCSU6AVDO5I3CHFF2IYLXUSAOEO2IN2YF3F5RFAPQTJ"
        b"RTUAXR5RXLJMC4A5VXOXVETDQXRXLJID5IJNJ3672FZEZT42DQDYK6Q7Y5A7DB5DVIYVHMS54HAHVBK6566JKQZBBWC3YR4L"
        b"27EAR2HYULQAUAE67JKC4MCOEIQHUTJPYFBSMNZA3Q4OVCWA2CJHOTE5JTAHITELMCNBOTZZWN4EU7O74JJ26WMT5HNJGZP6"
        b"CJ4FMUHLR5AMJ3YBRENZRWYZWRUKWEQGAMKDOQD3O5Q5Y3LR5GXO5AN2AUO2UOS46PLHEWLMJS4IDXK3ZVOICHXK3ACLU64K"
        b"VDUFY2WYIRANAS233LANBK4W3JANDFMAQEBRYEEW2EL5ACCANFTZ4XIVR6SKNUVRUMNHLNPJVXECUENOCIW24RQVGWZS4F6A"
        b"OCAKYKYBBQD4QOSY3BYMYCXS6AGXAXIJOQ4IABZZ4VENFPYCEAHBAQVWCHAERVDQINJR2BFXF3FJGXPUPZ5GK6GZNC7XKGVB"
        b"SLGLLCS5BG2PSVXQKP2QDXVH6OAI27EQC5GIWH5QCLCDGKY2VZNIE3SEAMLLFUBRQEO6KHUPGRPQ63ZMYAL7NOXJRXBVATSD"
        b"K5HSUEO5EJ3M6TGEJYGL26RYCYXVMA6YUN6X543MBSV7R2KNVIY2STFO2AT4COBJCC6NKUGGD6E2PB3JMUROUNMTICYRAS2D"
        b"S4JKOBGVLWI2Q6S5NIVXMZTQ2AHLMSTO6BZ6BZ5QO64HGDGZRVXJZBRXJ3RVXPIXGHCDHXXLY24IMTLOYLWBZQ3V4NOC3IZ2"
        b"BV2JYRV2TI5GNIF5ITVRS65FFCVKTLCJZQJGPVDC5QOFO5PCI3CRRKQTPHTXR2LXIJDTN5AVIE34C54OO65ALLUWTGMHJZ3Y"
        b"UZ5YN2T5JGVZCMR3QQATCKEAGMYKBFS4TXAQDHABAKOECAQTR2HHCP3VB5GDZZHSM4GM6MJEBHEIJJCDVVZZGQYEYWRHKTKP"
        b"OKGYPQNKJPC3RFZVVTHDCLJDS6QB3B7IBBJTXSHAJT3HJDR7NHWMTLJKEXNTVAYRAIFS3DQQ2PRUAYRVDVRT4JSUZCYZ4IKY"
        b"HGHOGSZ2NMUAX2EZ3GZCA2QJOU6CDLFI54OGG4MJ3U4ZNYQ6W26IPPOGEF4F2MOQ6FC7RXW5RUETQAY7NIM2XQXLDTP7AGLK"
        b"63LG4KVOSZGN74IKKWED3PJXPZXMJQZVDGGR5TOEYX2CFITNJ3JNQJMPFEB4ODJ2Y4FPYRQKIII5TTVRAAP2RV3NUKN627MX"
        b"LCO6255PSS7EJDB33PTV4SNVZM65FV6R6Y3FKN7VKEC53UMW7YRNZHPNMMJW6XACTZWV4D4N7RC4YO5HTNG5INMIKNTRAR5J"
        b"K6Q5NO6JWIEL3GQYEL3J33KPROERKU45IMC3KVPCVCOW2Q4T6LFPNHRH7M5KPV3ACKQKJVBRWU25JE2O3H5SFK3Q5BWHPOMA"
        b"KBSIQ4O5AKRLHDIEBK474U4JZY3JAZ6MKVUCRYW4TXXWRC5Y27INTVRQYPVWYWZYCVLHIXNHKDUWYM7YDU5NWBUOPAH6WIAH"
        b"U2SNQ5GK67XBVKJA5KKODTKAJX6RWWJIUUOO5QVJKPDDNA4VLTOSSP23LTXZJFONPA5VKW2TJSSZETUZ24GNSXFXW4VDOA3B"
        b"SWZKRV5UKJ6XEMLTMRGUGVVFJQESAJ2PJXVDUVAJDQMRB6FDGDWNKW65SOWORKCC7UYLPAGUAANR7XEDNTBHVSAKVNJL44QH"
        b"LCWJ26VL753ETLGSVRI2ZLRXPONN5JWYSDMAYKTEDFVQBQYSPLFSTFWQTSSVRWLUZIQ75G43J2M4HBLOE4VHCSDABLQE4FHR"
        b"JSKOIBSFOND5ITNB3QURPOHSSJLWTN7LST4TRBNUHFTZNZPWJUK4GLVHFPFOCRIOCEOXTANTIBJ6BJRA5KXUEPAL6BPDDMJL"
        b"Y7HLFTGMIHSZRSVNZYZMVTCCMWJ4XI4OOLDRFKO6WCZQYMJTCFDVBTDWSYIWMLRKDOLFAMCDJ5VTAUQVWGDFOIE3GR7UMWLK"
        b"772YH2NYFGWVFEYERBHLU3DRY52PQDDAYKBZQJH5R6HJUMTV2LFSK2AEBUOM6IBEOTJDUX2MLRF5RV2JZN6IU2EY76MFANFI"
        b"642NUHQABX5GDBVI5ETNHDQ4XZDSPPNQ6BZNENCOTK3OBIVUFNLVMF25NHZAUME5NHEUVRYVMSKAMVB3W45QAW2ETYEJHKBJ"
        b"DAL2NOKY56AEOSZEFZBARC45OADJHHAO7DAYCH4CGV4OH6MTQI7MFEDSQAYYNJIY67CF7HPBNZDI6M3ARMZWRK3QKT25YGJW"
        b"I2QE553XQUQHOVZO5Z2FW76JJXC6MNJSMH3WV7BKNSET22P3SXW3LLNICS6LUN42R4MIKMYIRQZRBDBTDCWMPFSA2Z4XXLZO"
        b"Z3QLAPVO2M5X73FT6TXR6MZZBQHQ===="
    ),
}
GRID_DIGEST = "73200ae7c65920e044fd65660b5c6ef66d2bdd99c3e9897a1e32eadd1d7d21f2"


if __name__ == "__main__":
    main()
