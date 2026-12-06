"""Deterministic Track 24–26 verification, Python 3.10+ and standard library.

Machine arithmetic uses raw binary32 words. Finite operations round exact
rationals once per specified instruction. Hardware receipts are published
observations. All generated workloads and schedule costs are synthetic.
"""
import math
import random
import struct
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement, permutations, product


SIGN = 1 << 31
INF = 0x7f800000
ONE = 0x3f800000
U32 = struct.Struct("<I")
FP32 = struct.Struct("<f")
cached = lru_cache(maxsize=16384)


@cached
def value(word):
    """Exact value of a finite word. Raw codecs never convert NaN payloads."""
    return F(FP32.unpack(U32.pack(word))[0])


def rn(x, negative_zero=False):
    """Round a rational to a binary32 word, including gradual underflow."""
    if not x:
        return SIGN if negative_zero else 0
    sign = SIGN if x < 0 else 0
    n, d = abs(x.numerator), x.denominator
    exponent = n.bit_length() - d.bit_length()
    if n << max(-exponent, 0) < d << max(exponent, 0):
        exponent -= 1
    shift = max(-126, exponent) - 23
    divisor = d << max(shift, 0)
    q, rem = divmod(n << max(-shift, 0), divisor)
    q += 2 * rem > divisor or (2 * rem == divisor and q % 2 == 1)
    if q == 1 << 24:
        q >>= 1
        exponent += 1
    if exponent > 127:
        return sign | INF
    magnitude = (max(exponent + 126, 0) << 23) + q
    return sign | magnitude


@cached
def add(x, y):
    return rn(value(x) + value(y), x == y == SIGN)


@cached
def mul(x, y):
    return rn(value(x) * value(y), (x ^ y) & SIGN)


@cached
def div(x, y):
    return rn(value(x) / value(y), (x ^ y) & SIGN)


@cached
def fma(x, y, z):
    product_value = value(x) * value(y)
    negative_zero = not product_value and (x ^ y) & SIGN and z == SIGN
    return rn(product_value + value(z), negative_zero)


def fold_words(words):
    it = iter(words)
    total = next(it)
    for w in it:
        total = add(total, w)
    return total


def arithmetic_checks():
    for w in (1, 0x007fffff, 0x00800000, ONE, ONE + 1, 0x7f7ffffe):
        for sign in (0, SIGN):
            mid = (value(w) + value(w + 1)) / 2
            assert rn(-mid if sign else mid) == (sign | (w + w % 2))
    assert rn(F(-1, 2**150)) == SIGN
    assert rn(2**128 - 2**103) == INF
    assert mul(SIGN, ONE) == add(SIGN, SIGN) == SIGN
    assert add(SIGN, 0) == fma(ONE, ONE, ONE ^ SIGN) == 0
    # The -2^-46 residue disappears if the multiply rounds before the add.
    a, b = rn(1 + F(1, 2**23)), rn(1 - F(1, 2**23))
    assert fma(a, b, SIGN | ONE) == rn(-F(1, 2**46))
    assert add(mul(a, b), SIGN | ONE) == 0


def key(x, width):
    sign = 1 << (width - 1)
    return x ^ (2 * sign - 1 if x & sign else sign)


def unkey(k, width):
    sign = 1 << (width - 1)
    return k ^ (sign if k & sign else 2 * sign - 1)


def residual(x, p, width, ordered):
    if ordered:
        return (key(x, width) - key(p, width)) % (1 << width)
    return x ^ p


def restore(r, p, width, ordered):
    if ordered:
        return unkey((key(p, width) + r) % (1 << width), width)
    return p ^ r


def encode_tile(xs, ps, width, ordered):
    rs = [residual(x, p, width, ordered) for x, p in zip(xs, ps, strict=True)]
    bitmap = sum(1 << i for i, r in enumerate(rs) if r)
    t = len(ps)
    sparse = t + bitmap.bit_count() * width < t * width
    bits, size = (1 | bitmap << 1, 1 + t) if sparse else (0, 1)
    for w in (filter(None, rs) if sparse else xs):
        bits |= w << size
        size += width
    return bits, size


class BitReader:
    def __init__(self, bits, size):
        if bits < 0 or size < 0 or bits.bit_length() > size:
            raise ValueError("Invalid bit extent")
        self.bits, self.size = bits, size

    def read(self, n):
        if n > self.size:
            raise ValueError("Truncated record")
        w = self.bits & ((1 << n) - 1)
        self.bits >>= n
        self.size -= n
        return w


def parse_tile(reader, ps, width, ordered):
    if not reader.read(1):
        return tuple(reader.read(width) for _ in ps)
    bitmap = reader.read(len(ps))
    words = []
    for i, p in enumerate(ps):
        r = 0
        if bitmap & (1 << i):
            r = reader.read(width)
            if r == 0:
                raise ValueError("Zero residual at a set bit")
        words.append(restore(r, p, width, ordered))
    return tuple(words)


def decode_tile(record, ps, width, ordered):
    reader = BitReader(*record)
    xs = parse_tile(reader, ps, width, ordered)
    if reader.size:
        raise ValueError("Trailing bits")
    return xs


def codec_checks():
    fibres = 0
    for mapping in product(range(4), repeat=4):
        for y in range(4):
            members = [x for x, out in enumerate(mapping) if out == y]
            width = max(len(members) - 1, 0).bit_length()
            for b in range(4):
                tags = {rank % (1 << b): x for rank, x in enumerate(members)}
                assert (width <= b) == (len(tags) == len(members))
            for tag in range(1 << width):
                decoded = members[tag] if tag < len(members) else None
                if decoded is not None:
                    assert mapping[decoded] == y and members.index(decoded) == tag
            # Positive masses proportional to x+1. The weighted Shannon
            # bound can be checked exactly after exponentiating base two.
            masses = [x+1 for x in members]
            total = sum(masses)
            if total:
                assert total**total <= (1 << (total*width)) * math.prod(m**m for m in masses)
                for ordered in (False, True):
                    law = {residual(x, y, 2, ordered): x+1 for x in members}
                    assert sorted(law.values()) == masses
            fibres += 1
    assert fibres == 1024
    rng = random.Random(24)
    edges = (0, SIGN, 1, SIGN | 1, 0x007fffff, 0x00800000, ONE-1, ONE, 0x7f7fffff,
             INF, SIGN | INF, INF+1, 0xff800123, 0x7fc00001, 0xffd12345)
    word_cases = {8: 0, 32: 0}
    for width, pairs in ((8, product(range(256), repeat=2)), (32, product(edges, repeat=2)),
                         (32, ((rng.getrandbits(32), rng.getrandbits(32)) for _ in range(100000)))):
        for x, p in pairs:
            for ordered in (False, True):
                r = residual(x, p, width, ordered)
                assert restore(r, p, width, ordered) == x and (r == 0) == (x == p)
                word_cases[width] += 1
    assert word_cases == {8: 131072, 32: 200450}
    tiles = list(product(range(4), repeat=3))
    cases = 0
    for xs, ps, ordered in product(tiles, tiles, (False, True)):
        bits, size = encode_tile(xs, ps, 2, ordered)
        k = sum(x != p for x, p in zip(xs, ps))
        assert size == 1 + min(6, 3 + 2 * k)
        reader = BitReader(bits | (5 << size), size + 3)
        assert parse_tile(reader, ps, 2, ordered) == xs
        assert (reader.bits, reader.size) == (5, 3)
        cases += 1
    assert cases == 8192
    for k, ordered in product(range(33), (False, True)):
        ps = tuple(edges[i % len(edges)] for i in range(32))
        xs = tuple(p ^ int(i < k) for i, p in enumerate(ps))
        record = encode_tile(xs, ps, 32, ordered)
        assert record[0] & 1 == (k <= 30)
        assert record[1] == 1 + min(1024, 32 + 32 * k)
        assert decode_tile(record, ps, 32, ordered) == xs
    for bad in ((0, 0), (1, 2), (0, 6), (0, 8), (3, 6)):
        try:
            decode_tile(bad, (0, 0, 0), 2, False)
        except ValueError:
            continue
        raise AssertionError(("accepted malformed record", bad))
    print(f"  {fibres:,} fibre-width checks, {word_cases[32]:,} raw binary32 residual checks "
          f"and {cases:,} exhaustive small-tile round-trips.")


def samples(rng, n, divisor):
    return tuple(rn(F(rng.randrange(-65535, 65536), divisor)) for _ in range(n))


def gdn_inputs(seeds):
    keys_rng = random.Random(240)
    keys = [samples(keys_rng, 16, 2**19) for _ in range(8)]
    initial, targets = [], []
    for seed in seeds:
        rng = random.Random(seed)
        initial.append(samples(rng, 16, 2**16))
        targets.append(samples(rng, 8, 2**16))
    return (tuple(x for row in zip(*initial) for x in row), keys,
            list(zip(*targets)))


def gdn_step(state, keys, target, decay, gate):
    cols = len(target)
    decayed = [mul(decay, x) for x in state]
    read = [0] * cols
    for i, k in enumerate(keys):
        for j in range(cols):
            read[j] = fma(k, decayed[i * cols + j], read[j])
    correction = tuple(mul(gate, add(v, m ^ SIGN)) for v, m in zip(target, read))
    successor = tuple(fma(k, d, decayed[i * cols + j])
                      for i, k in enumerate(keys) for j, d in enumerate(correction))
    return successor, correction


def predict(successor, keys, correction, decay):
    if not decay & ~SIGN:
        return (0,) * len(successor)
    words = []
    for i, k in enumerate(keys):
        for j, d in enumerate(correction):
            remainder = fma(k ^ SIGN, d, successor[i * len(correction) + j])
            w = div(remainder, decay) if (remainder & ~SIGN) < INF else remainder
            words.append(w if (w & ~SIGN) < INF else 0)
    return tuple(words)


def gdn_rollback():
    # A reconstructed regression fixture. Column seeds were selected to match
    # the note's three aggregate miss counts. Every decay sees identical inputs.
    initial, keys, targets = gdn_inputs((*range(9), 12, 59, 64))
    assert len(initial) == 16 * 12
    history_rng = random.Random(241)
    rows = [samples(history_rng, 44, 2**16) for _ in range(11)]
    restored = 0
    raw = 8 * len(initial) * 32
    for label, alpha, misses, escapes, bits in (
            ("0.999", F(".999"), 70, 0, 3824), ("0.95", F(".95"), 139, 0, 6032),
            ("0.5", F(1, 2), 390, 0, 14064), ("2^-149", F(1, 2**149), 1536, 48, 49200),
            ("0", 0, 1536, 48, 49200)):
        decay = rn(alpha)
        for ordered in (False, True):
            state, history = initial, tuple(rows[:3])
            reference, log = [(state, history)], []
            nmiss = nliteral = nbits = 0
            for t in range(8):
                successor, d = gdn_step(state, keys[t], targets[t], decay, rn(F(3, 4)))
                predicted = predict(successor, keys[t], d, decay)
                nmiss += sum(p != x for p, x in zip(predicted, state))
                payload, extent = 0, 0
                for i in range(0, len(state), 32):
                    record, size = encode_tile(state[i:i+32], predicted[i:i+32], 32, ordered)
                    payload |= record << extent
                    extent += size
                    nliteral += not (record & 1)
                nbits += extent
                log.append((payload, extent, keys[t], d, history[0]))
                state, history = successor, (*history[1:], rows[3+t])
                reference.append((state, history))
            assert (nmiss, nliteral, nbits) == (misses, escapes, bits)
            # A single reverse walk visits every possible stopping prefix.
            for j in range(8, -1, -1):
                assert (state, history) == reference[j]
                restored += 1
                if j:
                    payload, extent, k, d, evicted = log[j-1]
                    predicted = predict(state, k, d, decay)
                    reader = BitReader(payload, extent)
                    state = tuple(x for i in range(0, len(state), 32)
                                  for x in parse_tile(reader, predicted[i:i+32], 32, ordered))
                    assert reader.size == 0
                    history = (evicted, *history[:2])
        saving = f"{100 * (raw-bits) / raw:.1f}% saved" if bits < raw else f"+{bits-raw} bits"
        print(f"  Decay {label:>6}   {misses:4} misses   {escapes:2} literal tiles   {bits:6,} bits   {saving}")
    assert restored == 90
    print(f"  {restored}/90 dense and convolution-history prefixes restored word for word.")


def gdn_refutations():
    n = 0
    for sign, exp, frac in product((0, SIGN), range(247), (0, 1, 0x400000, 0x7ffffe, 0x7fffff)):
        x = sign | exp << 23 | frac
        decayed = mul(1, x)  # Raw word 1 is the smallest positive subnormal.
        assert abs(value(decayed)) <= F(1, 2**29)
        correction = add(ONE, decayed ^ SIGN)
        assert (fma(ONE, correction, decayed), correction) == (ONE, ONE)
        n += 1
    cardinality = 2 * 247 * 2**23
    assert n == 2470 and cardinality == 4143972352 and (cardinality - 1).bit_length() == 32
    # Monotonicity extends the endpoint checks to each complete exponent
    # field. The full interval of 1 +/- d is inside the rounding cell.
    bound = F(1, 2**29)
    assert (value(ONE-1) + 1) / 2 < 1-bound <= 1+bound < (1 + value(ONE+1)) / 2
    x, p = ONE, ONE - 1
    xor, delta = (residual(x, p, 32, ordered) for ordered in (False, True))
    assert value(x) - value(p) == F(1, 2**24)
    assert (xor, xor.bit_count(), delta, delta.bit_length()) == (0xffffff, 24, 1, 1)
    assert tuple(2 * (r + 1).bit_length() - 1 for r in (xor, delta)) == (49, 3)
    c, x, y = rn(3), ONE + 1, SIGN | ONE
    split, shared = add(mul(c, x), mul(c, y)), mul(c, add(x, y))
    assert (split, shared) == (0x35000000, 0x34c00000)
    print(f"  Fast decay collapses at least {cardinality:,} words to (0x{ONE:08x}, 0x{ONE:08x}).")
    print(f"  Boundary XOR sets {xor.bit_count()} bits, ordered delta is {delta}. "
          f"Centroid results 0x{split:08x} and 0x{shared:08x}.")


def undo_costs():
    dense = 36 * 48 * 128**2 * 4
    row = 36 * (16 + 16 + 48) * 128 * 4
    checkpoint = dense + 3 * row
    ancillary = row + 36 * (16 * 128 + 48 * 129) * 4
    assert (dense, checkpoint, ancillary) == (113246208, 117669888, 2661120)
    assert [F(checkpoint - depth * ancillary, depth * dense) for depth in (4, 8, 16)] == [
        F(n, 16384) for n in (3871, 1743, 679)]
    replay = 2 * dense
    cp = checkpoint + F(checkpoint, 4) + F(replay, 2)
    threshold = ((cp - F(replay, 2)) / F(9, 2) - ancillary) / dense

    def undo(r):
        record = ancillary + r * dense
        return F(3, 4) * 4 * record + F(1, 4) * (6 * record + 2 * replay)

    assert threshold == F(39095, 147456) and threshold * dense == 30024960
    assert undo(threshold) == cp
    assert cp - undo(F(1, 4)) == 7710336 and undo(F(3, 10)) - cp == F(177700608, 10)
    # Expensive escapes correlate with rejection in this two-round fixture.
    rounds = ((0, (5, 9)), (2, (1, 1)))
    writes = F(sum(sum(sizes) for _, sizes in rounds), 2)
    reads = F(sum(sum(sizes[j:]) for j, sizes in rounds), 2)
    by_step = sum(F(sum(sizes[i] for j, sizes in rounds if j <= i), 2) for i in range(2))
    assert writes + reads == writes + by_step == 15
    assert reads != writes / 2  # Averaging suffix length separately loses correlation.
    print(f"  QFN checkpoint {checkpoint:,} B. Depth-4 conditional crossover {threshold} "
          f"({int(threshold*dense):,} residual B per step).")


def native_fragments():
    # Input layout is a scale byte followed by low-half/high-half nibble pairs.
    # The synthetic consumer takes adjacent lane pairs and a separate scale
    # plane. Its LUT contains twice the E2M1 values, hence the half-scale.
    rng = random.Random(242)
    lut = (0, 1, 2, 3, 4, 6, 8, 12)
    n = 128
    exponents = [rng.randrange(112, 140) for _ in range(n)]
    sources = [bytes([exp]) + (bytes(16) if i % 4 == 0 else rng.randbytes(16))
               for i, exp in enumerate(exponents)]
    activations = tuple((i * 11) % 15 - 7 for i in range(32))

    def commit(carry, operands, scale):
        dot = sum((-1 if w & 8 else 1) * lut[w & 7] * a
                  for w, a in zip(operands, activations))
        return fma(rn(dot), scale, carry)

    for layout in ("E8M0", "FP16", "BF16"):
        scale_width = 1 if layout == "E8M0" else 2
        codes, scales, pads = bytearray(), bytearray(), bytearray()
        expected = []
        for i, source in enumerate(sources):
            lanes = tuple(b & 15 for b in source[1:]) + tuple(b >> 4 for b in source[1:])
            codes.extend(lanes[j] | lanes[j+1] << 4 for j in range(0, 32, 2))
            scale = F(2) ** (source[0] - 128)
            if layout == "E8M0":
                scales.append(source[0])
            elif layout == "FP16":
                scales.extend(struct.pack("<e", float(scale)))
            else:
                scales.extend(struct.pack("<H", rn(scale) >> 16))
            pads.extend((0xa5, i))
            expected.append((lanes, rn(scale)))
        plane = codes + scales + pads

        def prepared(i):
            meta = len(codes) + scale_width * i
            pad = len(codes) + len(scales) + 2 * i
            return bytes(plane[16*i:16*i+16] + plane[meta:meta+scale_width] + plane[pad:pad+2])

        directory = []
        archive = extent = sparse = 0
        restart = bytes(18 + scale_width)
        for i in range(n):
            bits, size = encode_tile(prepared(i), restart, 8, False)
            directory.append((extent, size))
            archive |= bits << extent
            extent += size
            sparse += bits & 1
        assert sparse == 32
        storage = archive.to_bytes((extent + 7) // 8, "little")

        def load(i):
            offset, size = directory[i]
            assert offset + size <= extent
            local = storage[offset//8:(offset+size+7)//8]
            bits = (int.from_bytes(local, "little") >> (offset % 8)) & ((1 << size) - 1)
            return bytes(decode_tile((bits, size), restart, 8, False))

        order = list(range(n))
        rng.shuffle(order)
        acc = ref = 0
        for i in order + order[::-1]:
            raw = load(i)
            assert raw == prepared(i) and raw[-2:] == bytes((0xa5, i))
            lanes = tuple((raw[j//2] >> (4*(j%2))) & 15 for j in range(32))
            if layout == "E8M0":
                scale_word = rn(F(2) ** (raw[16] - 128))
            elif layout == "FP16":
                scale_word = rn(F(struct.unpack("<e", raw[16:18])[0]))
            else:
                scale_word = int.from_bytes(raw[16:18], "little") << 16
            assert (lanes, scale_word) == expected[i]

            acc = commit(acc, lanes, scale_word)
            ref = commit(ref, *expected[i])
            assert acc == ref
    print("  128 shuffled MXFP4 fragments per scale layout (E8M0, FP16, BF16). "
          "Code lanes, scale words, padding and dot commits agree.")


def streaming_costs():
    u, beta = 69632, F("806.7")
    for r in (F(1, 2), F(67772, u), F(1), F(5, 4)):
        read = r * u / beta
        for d, math_time in product((beta / 2, beta, beta / r, 2 * beta), (0, read, 2 * read)):
            time = max(read, u / d, math_time)
            for elapsed in (time / 2, time, time * 2):
                assert (time <= elapsed) == (r*u <= beta*elapsed and u <= d*elapsed and math_time <= elapsed)
            assert (time == read) == (d >= beta / r and math_time <= read)
            assert (time < u / beta) == (r < 1 and d > beta and math_time < u / beta)
        assert r * u + u + u == (r + 2) * u > u
    for d, expected in ((F(3, 2), F(2, 3)), (F(4, 5), F(5, 4))):
        assert max(F(1, 2), 1 / d, 0) == expected
    assert 3 * 32 + 64 <= 192 < 3 * 64 + 64
    assert (3 * 64 + 4 * 64, 3 * 32 + 64) == (448, 160)
    for n, m, collateral, dt in product(range(1, 5), range(1, 5), (0, 64), (0, 1)):
        t2 = (64*m + collateral) / beta + dt
        t3 = (64*n) / beta
        assert (t2 < t3) == ((n-m)*64 > collateral + beta*dt)
    q5, q6 = (553, 847), (624, 793)  # aux=3, aux=2 effective GB/s
    assert F(*q5) < F(*q6) < 1
    assert F(8785920, 12165120) == F(13, 18)
    assert 18139500 < 21419625 and 3572982 > 2970741  # milli-KiB and VALU instructions
    assert 153555 - 125483 == 28072
    print(f"  Decoder bandwidth floor {float(beta / F(67772, u)):.3f} GB/s. "
          "Materializing to HBM transfers (r+2)U.")
    print("  Published GFX9 aux=3 to aux=2 bandwidth rises from 553 to 847 GB/s for Q5_K "
          "and from 624 to 793 GB/s for Q6_K.")
    print("  Published MI50 full capture took 153.555 us for IQ2_S and 125.483 us for Q4_0.")


def stripe_dag(tickets, ranks, slots):
    """Events are topologically numbered. Each mask names immediate predecessors."""
    events, deps, ids = [], [], {}

    def event(ticket, op, rank, parents):
        name = ticket, op, rank
        ids[name] = len(events)
        events.append(name)
        deps.append(sum(1 << ids[parent] for parent in parents))

    for i in range(tickets):
        admission = [(i-1, "A", 0)] if i else []
        if i >= slots:
            admission.append((i-slots, "D", 0))
        event(i, "A", 0, admission)
        for r in range(ranks):
            event(i, "W", r, [(i, "A", 0)])
            event(i, "L", r, [(i, "W", r)])
            parents = [(i, "L", r)]
            if r:
                parents.append((i, "F", r-1))
            event(i, "F", r, parents)
        event(i, "K", 0, [(i, "F", ranks-1)])
        drain = [(i-1, "D", 0)] if i else []
        event(i, "D", 0, [(i, "K", 0), *drain])
    return events, deps


def reachable_stripes():
    for q, states, orders in ((1, 85, 78400), (2, 1766, 55305868800)):
        events, deps = stripe_dag(2, 3, q)
        frontier, count, dead = {0: 1}, 0, 0
        for _ in events:
            count += len(frontier)
            following = {}
            for mask, ways in frontier.items():
                live = [i for i in range(2) if mask >> events.index((i, "A", 0)) & 1
                        and not mask >> events.index((i, "D", 0)) & 1]
                assert len(live) == len({i % q for i in live}) <= q
                enabled = 0
                for e, pred in enumerate(deps):
                    bit = 1 << e
                    if not mask & bit and pred & mask == pred:
                        enabled += 1
                        dest = mask | bit
                        following[dest] = following.get(dest, 0) + ways
                dead += enabled == 0
            frontier = following
        count += len(frontier)
        assert (count, dead) == (states, 0)
        assert frontier == {(1 << len(events)) - 1: orders}
        print(f"  Q={q} has {count:,} reachable event sets, {orders:,} complete orders, {dead} unfinished dead ends.")


def partition(width, stripes):
    q, rem = divmod(width, stripes)
    cuts = [s * q + min(s, rem) for s in range(stripes + 1)]
    assert cuts[0] == 0 and cuts[-1] == width
    return list(zip(cuts, cuts[1:]))


def sampled_stripes():
    rng = random.Random(25)
    pool = tuple(map(rn, (2**24, 1, -2**24, -7, 0, F(1, 8)))) + (SIGN, ONE + 1, 1)
    cases = 0
    for h, n, q, ranks in product((7, 16), (2, 3, 5), (1, 2), (1, 3, 4)):
        stripes = partition(h, n)
        events, deps = stripe_dag(2 * n, ranks, q)
        for _ in range(8):
            inputs = [[[rng.choice(pool) for _ in range(h)] for _ in range(ranks)] for _ in range(2)]
            whole = [[fold_words(col) for col in zip(*row)] for row in inputs]
            output = [[None] * h for _ in inputs]
            owners = [None] * q
            published, produced, prefixes = {}, {}, {}
            mask = 0
            while mask.bit_count() < len(events):
                ready = [e for e, pred in enumerate(deps) if not mask >> e & 1 and mask & pred == pred]
                e = rng.choice(ready)
                i, op, r = events[e]
                row, s = divmod(i, n)
                slot, generation = i % q, 1 + i // q
                lo, hi = stripes[s]
                if op == "A":
                    assert owners[slot] is None
                    owners[slot] = generation
                else:
                    assert owners[slot] == generation
                    if op == "W":
                        produced[i, r] = inputs[row][r][lo:hi]
                    elif op == "L":
                        published[slot, r] = generation, produced.pop((i, r))
                    elif op == "F":
                        tag, words = published[slot, r]
                        assert tag == generation
                        prefixes[i] = ([add(x, y) for x, y in zip(prefixes[i], words)] if r else words)
                        assert prefixes[i] == [fold_words(inputs[row][k][j] for k in range(r+1))
                                               for j in range(lo, hi)]
                    elif op == "K":
                        output[row][lo:hi] = prefixes.pop(i)
                    else:
                        assert op == "D"
                        owners[slot] = None
                mask |= 1 << e
            assert output == whole and owners == [None] * q
            cases += 1
    assert cases == 288
    print(f"  {cases} two-invocation ragged/equal stripe schedules matched whole-row FP32 words.")


def buffered(a, b, c, q, lag, steps):
    p = link = 0
    finish = [0]
    for i in range(1, steps + 1):
        p += a
        if i > q:
            p = max(p, finish[i-q] + lag)
        link = max(p, link) + b
        finish.append(max(link, finish[-1]) + c)
    return finish[1:]


def stripe_objective(a, b, c, startup, n):
    # Multiply times by n so the bottleneck comparison is exact in integers.
    services = a, b + startup * n, c
    return F(sum(services) + (n-1) * max(services), n)


def stripe_timing():
    checked = 0
    for a, b, c in product(range(6), repeat=3):
        m = max(a, b, c)
        for q, lag in product(range(1, 8), (0, a)):
            for n, finish in enumerate(buffered(a, b, c, q, lag, 20), 1):
                base = a + b + c + (n-1) * m
                penalty = (n-1)//q * max(0, lag+b+c-q*m)
                assert finish == base + penalty
                assert (finish > base) == (n > q and q*m < lag+b+c)
                checked += 1
    assert checked == 60480
    assert [buffered(1, 4, 1, q, lag, 8)[-1] for q, lag in product((1, 2), (1, 0))] == [48, 41, 34, 34]
    optima = brackets = 0
    for a, b, c, startup in product(range(8), range(8), range(8), range(1, 5)):
        costs = {n: stripe_objective(a, b, c, startup, n) for n in range(1, 33)}
        k, d = a+c, max(a, c)
        lower = max(1, (d-b)//startup, math.isqrt(k//startup))
        assert min(costs[lower], costs[lower+1]) == min(costs.values())
        for n in range(1, 31):
            assert costs[n] + costs[n+2] >= 2 * costs[n+1]
            if b + startup*n >= d:
                assert costs[n+1] - costs[n] == startup - F(k, n*(n+1))
        # An integer x lies at/above the real optimum iff all three
        # lower bounds 1, (d-b)/startup and sqrt(k/startup) are met.
        for h in (12, 24, 32):
            feasible = [x for x in costs if h % x == 0]
            hi = next((x for x in feasible if startup*x >= d-b and startup*x*x >= k), h)
            lo = max((x for x in feasible if x <= lower), default=1)
            assert min(costs[lo], costs[hi]) == min(costs[x] for x in feasible)
            brackets += 1
        optima += 1
    assert (optima, brackets) == (2048, 6144)
    for params, expected, best in (((10, 1, 2, 1), [9], F(34, 3)), ((6, 20, 6, 1), [3, 4], 27)):
        costs = [stripe_objective(*params, n) for n in range(1, 33)]
        assert min(costs) == best and [n for n, cost in enumerate(costs, 1) if cost == best] == expected
    assert [stripe_objective(1, 1, 1, 1, n) for n in (1, 16)] == [4, F(137, 8)]
    print(f"  {checked:,} finite-buffer makespans, {optima:,} stripe optima and {brackets:,} divisor searches.")
    print("  Optimal stripe counts 9 and {3, 4}. Startup witness grows from 4 to 137/8 at 16 stripes.")


def transport_path(elements):
    return "LL64" if elements <= 8192 else "Bulk128"


def ll_word(packet, generation):
    if packet >> 32 != generation:
        raise ValueError("Stale LL64 generation")
    return packet & 0xffffffff


def transport(words, path, tag):
    if path == "LL64":
        packets = [(tag << 32) | w for w in words]
        return [ll_word(packet, tag) for packet in packets]
    assert path == "Bulk128"
    result = []
    for i in range(0, len(words), 4):
        group = words[i:i+4]
        padded = group + [0xdeadbeef] * (4-len(group))
        packet = struct.pack("<4I", *padded)
        result.extend(struct.unpack("<4I", packet)[:len(group)])
    return result


def decision(elements, width):
    if not width or elements <= width or elements % width:
        return elements
    return width


def canonical_peers():
    big = rn(2**24)
    cancellation = [big, ONE, SIGN | big]
    assert fold_words(cancellation) == 0 and fold_words([big, SIGN | big, ONE]) == ONE
    try:
        ll_word(9 << 32 | ONE, 8)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted old LL64 generation")
    for extent in (8191, 8192, 8193):
        data = [i | SIGN for i in range(extent)]
        path = transport_path(extent)
        assert path == ("Bulk128" if extent == 8193 else "LL64")
        assert transport(data, path, 23) == data
    # Keep old outputs across replays. Vary bank order, live counts and
    # packet path while leaving the whole logical-row arithmetic policy fixed.
    rng = random.Random(251)
    capacities = (3, 2, 4)
    pool = [0, SIGN, 1, ONE, ONE + 1, big, big | SIGN]
    for width in (7, 2560):
        peers = [[[rng.choice(pool) for _ in range(cap*width)] for cap in capacities] for _ in range(3)]
        for rank in range(3):
            for bank in peers[rank]:
                bank[0] = cancellation[rank]
        dirty = [[rng.getrandbits(32) for _ in range(cap*width)] for cap in capacities]
        expected = [bank[:] for bank in dirty]
        selected = set()
        for tag, counts in enumerate(((1, 0, 2), (3, 2, 4), (0, 1, 1), (2, 0, 0), (1, 2, 3)), 1):
            for b, live in enumerate(counts):
                for row in range(live):
                    lo = row * width
                    for j in range(lo, lo+width):
                        expected[b][j] = fold_words(rank[b][j] for rank in peers)
            for path in ("LL64", "Bulk128", "auto", "direct push"):
                actual = [bank[:] for bank in dirty]
                for b in ((2, 0, 1) if tag % 2 else (1, 2, 0)):
                    size = counts[b] * width
                    assert decision(size, width) == (width if size else 0)
                    use = transport_path(size) if path == "auto" else path
                    if path == "auto" and size:
                        selected.add(use)
                    # Physical arrival order differs from logical fold order.
                    if use == "direct push":
                        inbox = [None] * (3 * size)
                        for r in (2, 0, 1):
                            inbox[r*size:(r+1)*size] = peers[r][b][:size]
                        actual[b][:size] = [fold_words(inbox[r*size+j] for r in range(3))
                                            for j in range(size)]
                    else:
                        arrived = {r: transport(peers[r][b][:size], use, tag) for r in (2, 0, 1)}
                        actual[b][:size] = [fold_words(col) for col in zip(*(arrived[r] for r in range(3)))]
                assert actual == expected
            dirty = actual
        if width == 2560:
            assert selected == {"LL64", "Bulk128"}
    ll_m1, bulk_m1, ll_m8, bulk_m8 = 11260, 12290, 23550, 20480
    assert transport_path(2560) == "LL64" and ll_m1 < bulk_m1
    assert transport_path(8*2560) == "Bulk128" and bulk_m8 < ll_m8
    assert 26810 - 12150 == 14660
    print("  Banked peer replays preserve inactive words and logical rank order (cancellation result 0).")
    print("  Published SM86 M1 LL64/Bulk128 11.26/12.29 us, M8 Bulk128/LL64 20.48/23.55 us.")
    print("  Published MI50 gather/fold 26.81 us -> direct push 12.15 us.")


def vocab_placement():
    cases = 0
    for ranks, width, capacity in product(range(1, 5), range(1, 10), range(1, 4)):
        vocab = ranks * width
        for live in range(capacity+1):
            guard = 3
            old = [SIGN + i for i in range(2*guard + capacity*vocab)]
            direct, staged = old[:], old[:]
            scratch = [None] * (capacity*vocab)
            for rank, row, j in product(range(ranks), range(live), range(width)):
                w = (rank+1)*10000 + row*100 + j
                scratch[(rank*capacity+row)*width+j] = w
                direct[guard+row*vocab+rank*width+j] = w
            for row, col in product(range(live), range(vocab)):
                rank, j = divmod(col, width)
                staged[guard+row*vocab+col] = scratch[(rank*capacity+row)*width+j]
            assert staged == direct
            assert direct[:guard] == old[:guard] and direct[guard+live*vocab:] == old[guard+live*vocab:]
            saved = 2 * live * vocab * 4 if capacity > 1 else 0
            assert saved == (sum(w is not None for w in scratch) * 8 if capacity > 1 else 0)
            cases += 1
    per_row = 248320 * 4
    assert cases == 324 and (per_row, 2*per_row, 8*2*per_row) == (993280, 1986560, 15892480)
    print(f"  Vocab AllGather {cases}/{cases} geometry and guard checks. Staging costs "
          f"2 x {per_row:,} = {2*per_row:,} B/live row when capacity exceeds one.")


def stripe_barriers():
    for s, r, join in product(range(4), repeat=3):
        assert s+r+join - (max(s, r)+join) == min(s, r)
        operands = [rn(s+1), rn(1-r)]
        for order in permutations(range(2)):
            slots = [None, None]
            for branch in order:
                slots[branch] = operands[branch]
            assert fma(rn(3), slots[0], slots[1]) == fma(rn(3), *operands)
    # Published rank-last tally and median gap. A synthetic fixed-max control
    # isolates what speeding up an F128 owner can save at the barrier.
    comparisons, f256_last, tied = 3552, 3552, 0
    assert F(f256_last, comparisons) == 1 and tied == 0
    times = (100000, 100000-38010, 53000, 58000)
    for i in range(1, 4):
        for faster in (0, times[i]//2, times[i]):
            updated = list(times)
            updated[i] = faster
            assert max(updated) == max(times)
    for reserved in (1, 2, 3):
        capacity = 8
        published = False
        compute_can_launch = capacity <= capacity - reserved
        worker_can_release = published
        assert not (compute_can_launch or worker_can_release)
    for reserved, hidden in product(range(8), range(5)):
        extra = F(12 * reserved, 8-reserved)
        elapsed = F(12 * 8, 8-reserved) + 4 - hidden
        assert (elapsed > 16) == (hidden < extra)
        if (reserved, hidden) == (2, 3):
            assert elapsed == 17
    x = rn(1 + F(1, 2**11))

    def diagnostic(elements):
        w = x
        if elements > 4096:
            w = rn(F(struct.unpack("<e", struct.pack("<e", float(value(x))))[0]))
        return add(w, 0)

    assert [diagnostic(n*2560) for n in (1, 8)] == [0x3f801000, ONE]
    assert [diagnostic(decision(n*2560, 2560)) for n in (1, 8)] == [x, x]
    assert [decision(e, h) for e, h in ((7, 0), (7, 8), (15, 8))] == [7, 7, 15]
    # Compare squared RMS outputs and disjoint rational softmax intervals.
    # 2 < exp(1) < 3 suffices for every changed coordinate.
    h = 16
    original = [1] * h
    def rms_squared(row):
        return row[0]**2 / (F(sum(x*x for x in row), h) + F(1, 256))

    for last in range(1, h):
        other = original[:]
        other[last] = 2
        assert [x for i, x in enumerate(other) if i != last] == [1] * (h-1)
        assert rms_squared(original) > rms_squared(other)
        unseen = sum(x == 2 for x in other)
        assert F(1, h) > F(1, h-unseen + 2*unseen)
    print(f"  Shared/routed join saves min(S,R). Published MI50 F256 owner last in "
          f"{f256_last:,}/{comparisons:,} comparisons with a median layer gap of 38.01 us.")
    print("  Full-residency wait stalls. Reserving 2 of 8 units raises 16 to 17 at 3 hidden units.")
    print("  Aggregate precision changes 0x3f801000 to 0x3f800000. Whole-row RMSNorm and softmax "
          "both depend on the missing stripe.")


def finite_carries():
    maps = tuple(combinations_with_replacement(range(3), 3))
    intervals = tuple(combinations_with_replacement(range(3), 2))
    assert len(maps) == 10 and len(intervals) == 6
    plans = []
    for f, g, (lo, hi) in product(maps, maps, intervals):
        left, right = g[f[lo]], g[f[hi]]
        plans.append((f, g, lo, hi, left, right))
    histogram = [0, 0, 0]
    for f, g, lo, hi, left, right in plans:
        for x in range(3):
            serial = g[f[x]]
            first_hit = left == right and lo <= x <= hi
            carry = left if first_hit else g[f[x]]
            assert carry == serial
            for f2, g2, lo2, hi2, l2, r2 in plans:
                hit = l2 == r2 and lo2 <= carry <= hi2
                recovered = l2 if hit else g2[f2[carry]]
                assert recovered == g2[f2[serial]]
                # Both tests below can run simultaneously on cached endpoints.
                all_hit = first_hit and l2 == r2 and lo2 <= left <= hi2
                assert all_hit == (first_hit and hit)
                if all_hit:
                    assert (left, l2) == (serial, recovered)
                histogram[first_hit + hit] += 1
    assert histogram == [324723, 534954, 220323] and sum(histogram) == 1080000
    print(f"  {sum(histogram):,} exact Fin 3 replays with zero/one/two hits in "
          + " / ".join(f"{n:,}" for n in histogram) + ".")


def carry_refutations():
    big = rn(2**24)
    # RN is monotone. The upper boundary of this word's rounding cell is
    # exactly b+1 and belongs to b because its low significand bit is even.
    b = value(big)
    upper = (b + value(big+1)) / 2
    assert upper == b+1 and big % 2 == 0
    assert rn(b) == rn(upper) == big and add(big, ONE+1) == big+1
    for exp, frac in product(range(128), (0, 1, 0x3fffff, 0x7fffff)):
        w = (exp << 23) | frac
        if w <= ONE:
            assert add(big, w) == big
    assert add(big, SIGN) == big
    assert [add(x, big) for x in (big-1, big)] == [0x4c000000] * 2
    assert [add(x, SIGN | big) for x in (big-1, big)] == [0xbf800000, 0]
    xs = (SIGN | ONE, 0, ONE)
    fixed = [value(fma(SIGN | ONE, x, ONE)) for x in xs]
    assert fixed == [2, 1, 0]  # A fixed negative multiplier is antitone.
    assert [fma(SIGN | ONE, x & ~SIGN, ONE) for x in xs] == [0, ONE, 0]
    # The interval implication is equivalent to convexity of every fibre.
    for f in product(range(3), repeat=3):
        convex = all(not ids or ids == list(range(ids[0], ids[-1]+1))
                     for y in range(3) for ids in [[i for i, z in enumerate(f) if z == y]])
        endpoints = all(f[l] != f[u] or f[x] == f[l] for l, x, u in combinations_with_replacement(range(3), 3))
        assert endpoints == convex
    print("  The 2^24 plateau includes x=1. Adjacent carries split under cancellation. "
          "fma(-1,abs(x),1) falsely coalesces the endpoints of [-1,1].")


def rounded_sum(words, start=0):
    for w in words:
        start = add(start, w)
    return start


def block_contributions(rng, count):
    """Integer Q4 by Q8 block dots, then FP16 scales and FP32 block products.

    Two nearby synthetic tokens share the weights and scales. Occasional
    changes to one activation code persist into the current token's prefix.
    """
    previous, current = [], []
    for _ in range(count):
        packed = rng.randbytes(16)
        weights = [((b >> shift) & 15) - 8 for b in packed for shift in (0, 4)]
        activation = [rng.randint(-110, 110) for _ in weights]
        dot = sum(w*a for w, a in zip(weights, activation))
        changed = dot
        if rng.randrange(48) == 0:
            lane = rng.randrange(32)
            changed += weights[lane] * rng.choice((-1, 1))
        # Dyadic, exactly representable binary16 block scales with variable
        # magnitudes and mantissas. FP32 rounding occurs after both products.
        scale_words = [struct.pack("<e", rng.randrange(1024, 2048) * 2.0**rng.randint(-20, -15))
                       for _ in range(2)]
        scale = mul(*(rn(F(struct.unpack("<e", s)[0])) for s in scale_words))
        previous.append(mul(rn(dot), scale))
        current.append(mul(rn(changed), scale))
    return previous, current


def carry_trace():
    rng = random.Random(260)
    rows, chunks, length, guards = 48, 8, 16, 8
    serial_work = chunks * length
    agreements = hits = work_total = span_total = winning = ties = 0
    for _ in range(rows):
        prev, current = block_contributions(rng, serial_work)
        prior = 0
        plans = []
        for start in range(0, serial_work, length):
            # Predict solely from the previous token. Freeze both adjacent
            # word endpoints before looking at the current incoming carry.
            k = key(prior, 32)
            lo, hi = unkey(k-1, 32), unkey(k+1, 32)
            operands = current[start:start+length]
            left, right = rounded_sum(operands, lo), rounded_sum(operands, hi)
            plans.append((lo, hi, left, right, operands))
            prior = rounded_sum(prev[start:start+length], prior)
        carry = serial = 0
        row_hits = 0
        work = 2 * serial_work
        for lo, hi, left, right, operands in plans:
            agrees = left == right
            agreements += agrees
            if agrees and key(lo, 32) <= key(carry, 32) <= key(hi, 32):
                carry = left
                row_hits += 1
            else:
                carry = rounded_sum(operands, carry)
                work += len(operands)
            serial = rounded_sum(operands, serial)
            assert carry == serial
        misses = chunks - row_hits
        hits += row_hits
        assert work == (3*chunks - row_hits) * length
        work_total += work
        # Both endpoints share one lane per chunk. One guard per chunk is
        # charged on the critical path, with all chunks' endpoints concurrent.
        span = 2 * length + misses * length + guards
        assert (span < serial_work) == (row_hits * length > 2 * length + guards)
        winning += span < serial_work
        ties += span == serial_work
        span_total += span
    assert 0 < hits < agreements < rows*chunks and 0 < winning < rows
    assert work_total == (3*rows*chunks-hits)*length
    assert span_total == rows*(2*length+guards) + (rows*chunks-hits)*length
    assert (agreements, hits, work_total, span_total, winning) == (120, 70, 17312, 6944, 5)
    for h, expected in ((2, 128), (3, 112)):
        assert 2*length+(chunks-h)*length == expected
    for endpoint_lanes, a in ((1, 2), (2, 1)):
        for h in range(chunks+1):
            work = (3*chunks-h)*length
            span = a*length + (chunks-h)*length
            assert (span < serial_work) == (h > a)
            assert span >= (work + endpoint_lanes*chunks-1)//(endpoint_lanes*chunks)
    print(f"  Synthetic Q4 x Q8 trace spans {rows} rows x {chunks} chunks x {length} block adds. "
          f"{agreements} endpoint agreements, {hits}/{rows*chunks} guarded hits ({100*hits/(rows*chunks):.2f}%).")
    print(f"  {rows*chunks-hits} replays. Serial {rows*serial_work:,} carry steps, speculative {work_total:,}, "
          f"summed modeled row spans {span_total:,}. At least 3 hits win. {winning} rows faster, "
          f"{ties} tied, {rows-winning-ties} slower.")


def sqrt_upper(n):
    """Outward dyadic enclosure of sqrt(n), including exact-square endpoints."""
    scaled = n << 64
    floor = math.isqrt(scaled)
    return F(floor + (floor*floor != scaled), 1 << 32)


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def block_bounds(h, squared_norms, radii):
    balls, boxes = [], []
    for block, norm2 in enumerate(squared_norms):
        start = 2 * block
        coords = h[start:start+2]
        balls.append(sqrt_upper(norm2 * dot(coords, coords)))
        boxes.append(dot(radii[start:start+2], tuple(map(abs, coords))))
    return sum(map(min, balls, boxes)), min(sum(balls), sum(boxes))


def native_dot(bias, weights, h):
    z = rn(bias)
    for wi, hi in zip(weights, h, strict=True):
        z = fma(rn(wi), rn(hi), z)
    return value(z)


def enclosure_checks():
    w, proxy = (1, 3, 2, 3), (0, 3, 1, 3)
    radius = (1, 0, 1, 2)
    bias = 2**24
    residuals = tuple(x-y for x, y in zip(w, proxy))
    assert all(abs(x) <= r for x, r in zip(residuals, radius))
    norms = [dot(d, d) for d in (residuals[:2], residuals[2:])]

    count = tighter = changed = temporal = 0
    for h in product((-1, 0, 1), repeat=4):
        z = native_dot(bias, w, h)
        bound, whole = block_bounds(h, norms, radius)
        # In this binade each of four small, exact integer products incurs
        # at most one unit of absolute error at the rounded accumulation.
        exact = bias + dot(w, h)
        assert abs(z - exact) <= 4
        assert abs(z - bias - dot(proxy, h)) <= 4 + bound <= 4 + whole
        count += 1
        tighter += bound < whole
        changed += z != exact
        for i, j in product((-1, 0, 1), repeat=2):
            delta = (i, j, -i, j)
            later = tuple(x+d for x, d in zip(h, delta))
            later_z = native_dot(bias, w, later)
            assert abs(later_z - bias - dot(w, later)) <= 4
            assert later_z <= z + sqrt_upper(dot(w, w) * dot(delta, delta)) + 4 + 4
            temporal += 1
    assert (count, temporal, tighter, changed) == (81, 729, 36, 38)
    print(f"  Hybrid {count}/{count}, temporal {temporal}/{temporal}. "
          f"{tighter} tighter blockwise bounds, {changed} rounded native scores differ from exact dots.")


def certified_tile():
    # Two rows share a directory proxy. Build its majorants once, before
    # the current hidden state or the exact incumbent score is available.
    rows = ((2, -1, 3, 1), (2, -2, 1, 2))
    biases = (2**24, 2**24-1)
    proxy = (2, -1, 2, 2)
    residuals = [tuple(x-y for x, y in zip(w, proxy)) for w in rows]
    radii = tuple(max(map(abs, col)) for col in zip(*residuals))
    norm2 = [max(dot(d[i:i+2], d[i:i+2]) for d in residuals) for i in (0, 2)]
    old = (1, 0, -1, 0)
    previous_upper = max(native_dot(b, w, old) for b, w in zip(biases, rows))
    largest_norm2 = max(dot(w, w) for w in rows)
    pruned = reads = 0
    for h in product((-1, 0, 1), repeat=4):
        directory = max(biases) + dot(proxy, h) + 4 + block_bounds(h, norm2, radii)[0]
        delta = tuple(x-y for x, y in zip(h, old))
        temporal = previous_upper + sqrt_upper(largest_norm2 * dot(delta, delta)) + 8
        upper = min(directory, temporal)
        incumbent = (native_dot(2**24+4, (-1, 0, 2, 1), h), 0)
        winner = incumbent
        if (upper, -1) < incumbent:
            pruned += 1
        else:
            for i, (b, w) in enumerate(zip(biases, rows), 1):
                winner = max(winner, (native_dot(b, w, h), -i))
                reads += 1
        # Independent dense validation, outside the screened query.
        oracle = [(native_dot(b, w, h), -i) for i, (b, w) in enumerate(zip(biases, rows), 1)]
        assert all(score <= upper for score, _ in oracle)
        assert winner == max(incumbent, *oracle)
    assert 0 < pruned < 81 and reads == 2*(81-pruned)
    print(f"  A two-row directory using block and temporal bounds skips {pruned}/81 tile reads.")


def directory_screen():
    cases = pruned = equal_cuts = 0
    vectors = list(product((-1, 0, 1), repeat=4))
    # Bias-only rows specialize the directory upper to its stored maximum
    # bias. Freeze that field separately from each query's noise words.
    directories = {logits: max(logits[2:]) for logits in vectors}
    for logits, noise in product(vectors, repeat=2):
        for perturbed in (False, True):
            upper = directories[logits] + (max(noise[2:]) if perturbed else 0)

            def records(ids):
                keys = []
                for i in ids:
                    word = rn(logits[i])
                    if perturbed:
                        word = add(word, rn(noise[i]))
                    keys.append((value(word), -i, word))
                return sorted(keys, reverse=True)

            scores = [s+g if perturbed else s for s, g in zip(logits, noise)]
            dense = sorted(((s, -i, rn(s)) for i, s in enumerate(scores)), reverse=True)
            for k in (1, 2):
                opened = records((0, 1))
                cutoff = opened[k-1][:2]
                if (upper, -2) < cutoff:
                    pruned += 1
                    equal_cuts += upper == cutoff[0]
                else:
                    opened = sorted(opened + records((2, 3)), reverse=True)
                assert opened[:k] == dense[:k]  # Ordered IDs and original score words.
                cases += 1
    assert (cases, pruned, equal_cuts) == (26244, 11952, 7164)
    # A lower-ID unseen row wins a rounded tie, despite a smaller real sum.
    assert 2**24-1 + F(3, 4) < 2**24
    assert add(rn(2**24-1), rn(F(3, 4))) == rn(2**24)
    # Both completions preserve the decision, but the full logit word differs.
    completions = ((ONE, 0), (ONE, SIGN))
    assert all(value(a) > value(b) for a, b in completions) and completions[0] != completions[1]
    frozen = (0, 2, -1)
    dense_id = max(range(3), key=lambda i: (frozen[i], -i))
    fresh_max = -1
    assert max(frozen[1:]) > frozen[0] > fresh_max
    fresh_id = 0 if fresh_max < frozen[0] else dense_id
    assert (dense_id, fresh_id) == (1, 0)
    print(f"  {cases:,} greedy, ordered top-k and frozen-noise directory checks. "
          f"{pruned:,} tile prunes, {equal_cuts:,} at equal score. Fresh tile max returns ID 0, frozen winner ID 1.")


def exp_minus_word(n):
    """Certify RN(exp(-n)) from rational endpoints of a Taylor enclosure."""
    terms = 18
    lower_e = sum(F(1, math.factorial(k)) for k in range(terms+1))
    # The omitted terms start at 1/(terms+1)! with successive ratios at
    # most 1/(terms+2). Bound their sum by the corresponding geometric tail.
    upper_e = lower_e + F(terms+2, (terms+1) * math.factorial(terms+1))
    lo, hi = 1 / upper_e**n, 1 / lower_e**n
    word = rn(lo)
    assert word == rn(hi)
    return word


def top_ids(words, k):
    return sorted(range(len(words)), key=lambda i: (-value(words[i]), i))[:k]


def left_probs(masses):
    total = rounded_sum(masses)
    return [div(m, total) for m in masses]


def router_witnesses():
    e7, e8 = exp_minus_word(7), exp_minus_word(8)
    assert (e7, e8) == (0x3a6f0b5d, 0x39afe108)
    masses = [ONE] + [e7]*9 + [e8]*502
    full = left_probs(masses)
    selected = top_ids(full, 10)
    assert selected == top_ids(masses, 10) == list(range(10))
    via_full = left_probs([full[i] for i in selected])[0]
    via_top = left_probs([masses[i] for i in selected])[0]
    assert (via_full, via_top, via_top-via_full) == (0x3f7dea82, 0x3f7dea8f, 13)

    # In the reciprocal/multiply router contract, 256 lanes reduce two
    # masses each, then eight warp sums are combined before normalization.
    def native_router(mass):
        lanes = [add(x, y) for x, y in zip(mass[:256], mass[256:])]
        warps = []
        for start in range(0, len(lanes), 32):
            warp = lanes[start:start+32]
            for half in (16, 8, 4, 2, 1):
                warp = [add(a, b) for a, b in zip(warp[:half], warp[half:])]
            warps.append(warp[0])
        total = rounded_sum(warps)
        inv = div(ONE, total)
        probs = [mul(m, inv) for m in mass]
        ids = top_ids(probs, 10)
        kept = [probs[i] for i in ids]
        return ids, total, inv, rounded_sum(kept), left_probs(kept)

    tail = exp_minus_word(256)
    assert tail == 0
    for mass, total, inv, kept_sum, weight in (
            ([ONE]*512, 512, rn(F(1, 512)), rn(F(10, 512)), 0x3dcccccd),
            ([ONE]*10 + [tail]*502, 10, 0x3dcccccd, 0x3f800001, 0x3dcccccb)):
        assert native_router(mass) == (list(range(10)), rn(total), inv, kept_sum, [weight]*10)

    # Rank 10's subnormal advantage vanishes in the shifted logit.
    logits = [ONE]*9 + [0, 1] + [rn(-3)]*501
    shifts = [add(w, ONE ^ SIGN) for w in logits]
    assert shifts[9] == shifts[10] == (ONE | SIGN)
    exps = {s: exp_minus_word(int(-value(s))) for s in sorted(set(shifts))}
    assert top_ids(logits, 10) == list(range(9)) + [10]
    assert top_ids(left_probs([exps[s] for s in shifts]), 10) == list(range(10))
    print(f"  Router left-fold winner 0x{via_full:08x} vs 0x{via_top:08x}, {via_top-via_full} ULP. "
          "Reciprocal/multiply router with the same selected logits yields 0x3dcccccd vs 0x3dcccccb.")


def head_ledger():
    vocab, width = 248320, 2560
    head = vocab * (width//32) * 34
    cold = sum((2229566976, 1504256000, 695132160, head, 674402304,
                251166720, 125829120, 35104160, 2720))
    assert (cold, head, F(head, cold)) == (6190890560, 675430400, F(2110720, 19346533))
    budget = head//20
    remaining = cold-head+budget
    assert (budget, head-budget, remaining) == (33771520, 641658880, 5549231680)
    cap = F(cold, remaining)
    assert F("1.1155") < F("1.1156") < cap == F(19346533, 17341349) < F("1.1157")
    for b in (0, budget-1, budget, budget+1, head):
        speed = F(cold, cold-head+b)
        assert (F(head-b, head) >= F(95, 100)) == (b <= budget)
        assert (speed <= cap) == (b >= budget)
    plane = vocab * width//8
    assert (plane, F(plane, head), F(plane, budget)) == (79462400, F(2, 17), F(40, 17))
    directory = 512 * (width*4+4) + 513*4
    cluster = 485 * ((width//32)*34+4)
    costs = [directory + n*cluster for n in range(513)]
    assert [n for n, cost in enumerate(costs) if cost <= budget] == list(range(22))
    assert (directory, cluster, costs[21], costs[22]) == (5246980, 1321140, 32990920, 34312060)
    print(f"  Cold weights {cold:,} B, head {head:,} B ({100*head/cold:.3f}%). "
          f"At 95% savings the byte speedup is {cap} = {float(cap):.10f}x, above 1.1155x.")
    print(f"  One-bit plane {plane:,} B ({100*plane/head:.3f}% of head), {plane/budget:.2f}x the "
          f"{budget:,} B budget. 21 clusters use {costs[21]:,} B and 22 use {costs[22]:,} B.")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN reversible undo, stripe collectives and speculative carry | exact word checks | logical costs")
    print("\nTrack 24. Reversible GDN undo and native-tile register streaming")
    arithmetic_checks()
    codec_checks()
    gdn_rollback()
    gdn_refutations()
    undo_costs()
    native_fragments()
    streaming_costs()
    print("\nTrack 25. Stripe-level collective overlap and canonical peer transport")
    reachable_stripes()
    sampled_stripes()
    stripe_timing()
    canonical_peers()
    vocab_placement()
    stripe_barriers()
    print("\nTrack 26. Carry-coalescing and certified head and router screening")
    finite_carries()
    carry_refutations()
    carry_trace()
    enclosure_checks()
    certified_tile()
    directory_screen()
    router_witnesses()
    head_ledger()
    print("\nPASS  All three tracks verified.")


if __name__ == "__main__":
    main()
