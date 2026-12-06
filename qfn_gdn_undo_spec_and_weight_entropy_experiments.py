"""Deterministic Track 11 and 12 verification on Python 3.10+.

Exact rational witnesses, explicitly rounded binary32 arithmetic, held-out
weight streams and logical TP1-equivalent weight bytes. Run with assertions on.
"""
import heapq
import math
import random
import struct
from bisect import bisect_left
from collections import Counter
from fractions import Fraction as F
from itertools import product
from typing import NamedTuple


H, VOCAB, LAYERS = 2560, 248320, 48
GDN, KEY_HEADS, VALUE_HEADS, WIDTH = 36, 16, 48, 128
QKV = (2*KEY_HEADS + VALUE_HEADS)*WIDTH
EXPERTS, ACTIVE, FF = 512, 10, 640
FP32, U32 = struct.Struct('<f'), struct.Struct('<I')
N = 65536
BLOCK = 128*128


def title(i, label):
    print(f"\n{i}. {label}")


def f32(x):
    return FP32.unpack(FP32.pack(x))[0]


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def entropy(values):
    counts = Counter(values)
    n = sum(counts.values())
    return math.fsum((k/n)*math.log2(n/k) for k in counts.values())


def rational_gdn():
    # Store columns of S, so each state vector has the same dimension as k.
    columns = [(F(1, 3), F(-2)), (F(2, 5), F(7, 4)), (F(-1), F(3))]
    k, v, a = (F(3, 4), F(1)), (F(3), F(-1), F(1, 7)), (2, -3, 1)
    shifted = [tuple(s+t*b for s, t in zip(col, k)) for col, b in zip(columns, a)]
    assert shifted != columns and dot(k, k) == F(25, 16)

    def update(state, lam, beta):
        out, log = [], []
        for col, value in zip(state, v):
            u = dot(k, col)
            d = beta*(value-lam*u)
            # Compute the target independently via the original gated update.
            y = tuple(lam*(s-beta*t*u)+beta*t*value for s, t in zip(col, k))
            assert y == tuple(lam*s+t*d for s, t in zip(col, k))
            out.append(y)
            log.append(d)
        return out, log

    for lam, beta in product((F(0), F(2, 3), F(1)), (F(0), F(1, 3), F(16, 25), F(1))):
        y, log = update(columns, lam, beta)
        y2, log2 = update(shifted, lam, beta)
        if not lam:
            assert (y, log) == (y2, log2) and log == [beta*x for x in v]
            continue
        for state, post, ds in ((columns, y, log), (shifted, y2, log2)):
            undo = [tuple((s-t*d)/lam for s, t in zip(col, k)) for col, d in zip(post, ds)]
            assert undo == state
        gap = 1-beta*dot(k, k)
        if gap == 0:
            assert y == y2 and log != log2
        else:
            assert y != y2
            for col, value, orig in zip(y, v, columns):
                z = tuple(s-beta*t*value for s, t in zip(col, k))
                assert tuple((s+t*beta*dot(k, z)/gap)/lam for s, t in zip(z, k)) == orig


def step32(state, key, value, beta, lam):
    """Columns of one head. Round each product, sum and difference to FP32."""
    output, log = [], []
    for col, v in zip(state, value):
        decayed = [f32(lam*s) for s in col]
        u = 0.0
        for k, s in zip(key, decayed):
            u = f32(u+f32(k*s))
        d = f32(beta*f32(v-u))
        log.append(d)
        output.append([f32(s+f32(k*d)) for s, k in zip(decayed, key)])
    return output, log


def relative_error(state, target):
    diff2 = math.fsum((a-b)**2 for x, y in zip(state, target) for a, b in zip(x, y))
    return math.sqrt(diff2 / math.fsum(v*v for col in target for v in col))


def fp32_sweep():
    rng = random.Random(1101)
    dk, dv = 16, 12
    initial = [[f32(rng.gauss(0, 1)) for _ in range(dk)] for _ in range(dv)]
    inputs = []
    for _ in range(192):
        k = [rng.gauss(0, 1) for _ in range(dk)]
        norm = math.sqrt(dot(k, k))
        inputs.append(([f32(x/norm) for x in k],
                       [f32(rng.gauss(0, 1)) for _ in range(dv)], f32(rng.uniform(.1, 1))))

    for decay in (0.0, .5, .85, .95, .99, .999):
        lam = f32(decay)
        states, logs = [initial], []
        for key, value, beta in inputs:
            state, delta = step32(states[-1], key, value, beta, lam)
            states.append(state)
            logs.append(delta)
        target = states[128]
        replay = [[0.0]*dk for _ in range(dv)]
        for key, value, beta in inputs[64:128]:
            replay, _ = step32(replay, key, value, beta, lam)
        tail = relative_error(replay, target)
        if decay in (0.0, .5):
            pack = struct.Struct(f'<{dk}f').pack
            assert all(pack(*x) == pack(*y) for x, y in zip(replay, target))
        if decay <= .85:
            assert tail < 1e-3
        undo = None
        if lam:
            state = states[192]
            for j in reversed(range(128, 192)):
                key = inputs[j][0]
                state = [[f32(f32(s-f32(k*d))/lam) for s, k in zip(col, key)]
                         for col, d in zip(state, logs[j])]
            undo = relative_error(state, target)
            if decay == .5:
                assert undo > 1e10
            if decay == .85:
                assert undo > 1e-3
            if decay >= .95:
                assert undo < 1e-3 and undo < tail
        rendered = 'undefined' if undo is None else f'{undo:.3e}'
        print(f"    {decay:5.3f}   {rendered:>9}   {tail:.3e}")


def undo_experiments():
    title(1, "GDN rank-one undo, singularity and decay (11A)")
    rational_gdn()
    collision = [step32([[s]], [1], [1], 1, 1) for s in (0.0, 2.0**-26)]
    assert collision[0] == collision[1] == ([[1.0]], [1.0])
    print("  Singular logged real error 0.0. A key-direction shift collides without the log.")
    print("  Sherman-Morrison inverse exact off the singularity. Zero decay erases both predecessors.")
    print("  FP32 predecessors 0 and 2^-26 both give (state, delta) = (1, 1).")
    print("  64-step relative Frobenius error, FP32 head 16 x 12")
    print("    decay        undo   forward from zero")
    fp32_sweep()

    A, B, r, w, tol = F(1, 10**7), F(1), 64, 64, F(1, 10**4)
    # The smaller of decreasing undo and increasing tail bounds attains
    # its worst case at their intersection. Compare powers exactly first.
    assert A**w * B**r > tol**(r+w)
    assert F(881682, 10**6)**(r+w) < A/B < F(881684, 10**6)**(r+w)
    switch = float(A/B)**(1/(r+w))
    worst = float(A)**(w/(r+w))*float(B)**(r/(r+w))
    lo, hi = float(tol/B)**(1/w), float(A/tol)**(1/r)
    assert lo < switch < hi and math.isclose(A*switch**-r, worst, rel_tol=1e-14)
    assert math.isclose(B*switch**w, worst, rel_tol=1e-14)
    assert (round(lo, 6), round(hi, 6)) == (.865964, .897687)
    for decay in (lo, switch, hi):
        assert min(A*decay**-r, B*decay**w) <= worst*(1+1e-14)
    # An asymmetric window with a rational crossing lets us verify both
    # powers and the direction of the better strategy without any rounding.
    crossing, ancient, back, window = F(3, 4), F(7, 3), 5, 9
    uncertainty = ancient*crossing**(back+window)
    optimum = uncertainty/crossing**back
    assert optimum == ancient*crossing**window
    assert optimum**(back+window) == uncertainty**window*ancient**back
    for decay in (F(2, 3), crossing, F(4, 5)):
        inverse, replay = uncertainty/decay**back, ancient*decay**window
        assert (inverse < replay) == (decay > crossing)
        assert (min(inverse, replay) == optimum) == (decay == crossing)
        assert min(inverse, replay) <= optimum

    heads = GDN*VALUE_HEADS
    dense, row = heads*WIDTH**2*4, GDN*QKV*4
    snapshot = dense + 3*row
    key_delta_decay = (2*WIDTH+1)*4
    aligned = (key_delta_decay+63)//64*64
    records = (row+heads*key_delta_decay, row+GDN*(KEY_HEADS*WIDTH+VALUE_HEADS*(WIDTH+1))*4,
               row+heads*aligned)
    depths = tuple((snapshot-1)//record for record in records)
    retention = heads*(64+(1+16//8)*WIDTH**2*4+16*aligned)
    assert (dense, 3*row, snapshot) == (113246208, 4423680, 117669888)
    assert records == (3250944, 2661120, 3354624) and depths == (36, 44, 35)
    assert tuple(F(snapshot, cost) for cost in records) == (F(51072,1411), F(2432,55), F(456,13))
    assert retention == 369930240
    print(f"  lambda* = {switch:.6f}, T_min = {worst:.6e}. Both bounds exceed 1e-4 inside ({lo:.6f}, {hi:.6f}).")
    print(f"  Snapshot {dense:,} dense + {3*row:,} conv1d = {snapshot:,} B.")
    for label, record, depth in zip(('Packed', 'Shared keys', '64B-aligned'), records, depths):
        print(f"  {label:11} {record:,} B/token, last cheaper depth {depth}.")
    print(f"  Llaminar cap-16 recurrence retention {retention:,} B.")
    return snapshot, row, records, retention


def softmax(z):
    mass = [math.exp(v-max(z)) for v in z]
    total = math.fsum(mass)
    return [v/total for v in mass]


def coupling():
    laws = [tuple(F(x, 4) for x in counts) for counts in product(range(5), repeat=4)
            if sum(counts) == 4]
    for p, q in product(laws, repeat=2):
        accepted = [b*min(F(1), a/b) if b else F(0) for a, b in zip(p, q)]
        alpha = sum(accepted)
        tv = sum(abs(a-b) for a, b in zip(p, q))/2
        assert accepted == list(map(min, p, q)) and alpha == 1-tv
        residual = [max(F(0), a-b) for a, b in zip(p, q)]
        assert sum(residual) == tv
        if tv:
            rejected_law = [x/tv for x in residual]
            assert sum(rejected_law) == 1
            assert tuple(a+(1-alpha)*r for a, r in zip(accepted, rejected_law)) == p
        else:
            assert tuple(accepted) == p == q
    assert len(laws)**2 == 1225

    eps = .7
    for scale in (1, math.sqrt(2)):
        t = eps/scale
        z, y = (-t/2, t/2), (t/2, -t/2)
        diffs = [b-a for a, b in zip(z, y)]
        radius = max(map(abs, diffs)) if scale == 1 else math.hypot(*diffs)
        tv = sum(abs(p-q) for p, q in zip(softmax(z), softmax(y)))/2
        assert math.isclose(radius, eps) and math.isclose(tv, math.tanh(t/2), abs_tol=2e-16)
    print(f"  {len(laws)**2:,} rational law pairs give alpha = 1 - TV and recover every target probability.")
    print(f"  At eps=.7, attained softmax TV is {math.tanh(eps/2):.8f} for L_inf and {math.tanh(eps/(2*math.sqrt(2))):.8f} for L2.")


def speculation_cost():
    for k, alpha in product(range(1, 9), (F(0), F(1, 4), F(3, 5), F(1))):
        # Enumerate the first rejection after j accepted proposals, plus the bonus token.
        emitted = sum((j+1)*alpha**j*(1-alpha) for j in range(k)) + (k+1)*alpha**k
        series = sum(alpha**j for j in range(k+1))
        assert emitted == series == ((1-alpha**(k+1))/(1-alpha) if alpha != 1 else k+1)
        threshold = (series-1)/k
        assert threshold <= alpha and (k != 1 or threshold == alpha)
        for c in (F(0), threshold/2, threshold, alpha, F(11, 20), F(1)):
            speed = emitted/(1+k*c)
            assert (speed > 1) == (c < threshold) and (speed == 1) == (c == threshold)
            assert speed <= 1 or alpha > c
    alpha, c, k = F(3, 5), F(11, 20), 4
    emitted = sum(alpha**i for i in range(k+1))
    threshold = (emitted-1)/k
    speed = emitted/(1+k*c)
    assert threshold == F(204, 625) < c
    assert alpha > c and speed == F(1441, 2000) < 1
    print(f"  At K=4 and alpha=.60, E_K = {float(emitted):.4f} and strict gain requires c < {float(threshold):.4f}. "
          f"At c=.55 the speed is {float(speed):.5f}x.")


def partition_decisions():
    accept = reject = unresolved = wrong = 0
    for weights in product(range(1, 5), repeat=4):
        z = sum(weights)
        for x, wx in enumerate(weights):
            known = (0,) if x == 0 else (0, x)
            subtotal = sum(weights[i] for i in known)
            tail = 4-len(known)
            lo, hi = subtotal+tail, subtotal+4*tail
            assert lo <= z <= hi
            for j in range(1, 9):
                uq = F(j, 8)*F(1, 4)
                exact = wx >= uq*z
                if wx >= uq*hi:
                    wrong += not exact
                    accept += 1
                elif wx < uq*lo:
                    wrong += exact
                    reject += 1
                else:
                    unresolved += 1
    assert (accept, reject, unresolved, wrong) == (5408, 432, 2352, 0)
    print(f"  Rational partition gates certified {accept:,} accepts and {reject:,} rejects, with {unresolved:,} unresolved and {wrong} incorrect.")


def subspace_acceptance():
    # Isotropic sign rows have covariance I/d. Cache their first eight
    # coordinates and residual norms. The planted top logit is shortlisted.
    rng = random.Random(1102)
    d, rank = 256, 8
    rows = [[rng.choice((-1, 1))/16 for _ in range(d)] for _ in range(255)]
    generic = [rng.choice((-1, 1)) for _ in range(d)]
    aligned = [math.sqrt(d/rank)*x for x in generic[:rank]] + [0.0002*x for x in generic[rank:]]
    rates = []
    for query in (generic, aligned):
        residual_norm = math.sqrt(dot(query[rank:], query[rank:]))
        mass, bounds = [math.exp(14)], [math.exp(14)]
        for row in rows:
            mid = dot(query[:rank], row[:rank])
            radius = residual_norm*math.sqrt(dot(row[rank:], row[rank:]))
            score = dot(query, row)
            assert mid-radius <= score <= mid+radius
            mass.append(math.exp(score))
            bounds.append(math.exp(mid+radius))
        z, hi = math.fsum(mass), math.fsum(bounds)
        # For p=q the exact acceptance probability is 1. Make the proposal's
        # numerator exact too, then integrate the certificate over x and u.
        rates.append(math.fsum((m/z)*(z/(hi-bound+m)) for m, bound in zip(mass, bounds)))
        assert mass[0]/z > .999
    assert 0 < rates[0] < .01 and .999 < rates[1] <= 1
    print(f"  With p=q, early acceptance was {rates[0]:.6f} for the isotropic query and {rates[1]:.6f} for the subspace-aligned query.")


def speculation():
    title(2, "Certified self-speculation and early partition decisions (11B)")
    coupling()
    speculation_cost()
    partition_decisions()
    subspace_acceptance()
    true_z = 1+math.exp(-20)
    rounded_z = f32(1+f32(math.exp(-20)))
    assert 1 < true_z and 1 >= rounded_z == 1.0
    print("  For (0, -20) and u=q0=1, true Z > 1 rejects and binary32 Z = 1 spuriously accepts.")
    ratios = []
    for p in (4, 8):
        dense = (p-1)*(VOCAB//p)*4*16   # Per-rank sends for both 16-row ring AllGathers.
        summary = (p-1)*12*16
        ratios.append(F(dense, summary))
    assert ratios == [F(62080, 3), F(31040, 3)]
    print(f"  At 12 B/rank/row, equal-scope ring wire ratios are {float(ratios[0]):,.2f}x at TP4 and {float(ratios[1]):,.2f}x at TP8.")
    return ratios


class BitWriter:
    """MSB first. A tile fits in a small Python integer."""
    def __init__(self):
        self.value = self.width = 0

    def put(self, value, width):
        assert 0 <= value < 1 << width
        self.value = (self.value << width) | value
        self.width += width

    def finish(self):
        return (self.value << (-self.width % 8)).to_bytes((self.width+7)//8, 'big')


class BitReader:
    def __init__(self, data):
        self.value = int.from_bytes(data, 'big')
        self.left = len(data)*8

    def peek(self, width):
        # Zero-extension permits table lookahead on the last short codeword.
        shift = self.left-width
        bits = self.value >> shift if shift >= 0 else self.value << -shift
        return bits & ((1 << width)-1)

    def take(self, width):
        assert width <= self.left
        field = self.peek(width)
        self.left -= width
        return field

    def finish(self):
        assert 0 <= self.left < 8 and self.peek(self.left) == 0


def huffman_lengths(symbols, alphabet):
    counts = Counter(symbols)
    # One pseudocount per symbol allows unseen held-out patterns. Node IDs
    # break ties independently of insertion or dictionary traversal order.
    heap = [(counts[s]+1, s, [s]) for s in range(alphabet)]
    heapq.heapify(heap)
    lengths = bytearray(alphabet)
    for node in range(alphabet, 2*alphabet-1):
        freq1, _, left = heapq.heappop(heap)
        freq2, _, right = heapq.heappop(heap)
        leaves = left+right
        for s in leaves:
            lengths[s] += 1
        heapq.heappush(heap, (freq1+freq2, node, leaves))
    return bytes(lengths)


class Canonical:
    def __init__(self, lengths):
        self.width = max(lengths)
        assert min(lengths) > 0 and self.width <= 20
        self.lookup = [None]*(1 << self.width)
        self.codes = [None]*len(lengths)
        code = prev = 0
        for n, s in sorted((n, s) for s, n in enumerate(lengths)):
            code <<= n-prev
            self.codes[s] = (code, n)
            span = 1 << (self.width-n)
            self.lookup[code*span:(code+1)*span] = [(s, n)]*span
            code += 1
            prev = n
        assert code == 1 << self.width and None not in self.lookup

    def read(self, reader):
        s, width = self.lookup[reader.peek(self.width)]
        assert width <= reader.left
        reader.left -= width
        return s


# One length byte per alphabet symbol. Each uint32 offset is relative to
# the payload start. Its high bit selects a verbatim tile on expansion.
HEADER = struct.Struct('<4sIH')  # format, weight count, weights per tile
VERBATIM = 1 << 31


def archive(kind, n, tile, metadata, tiles):
    offsets, data = [], bytearray()
    for raw, coded in tiles:
        use_raw = len(coded) >= len(raw)
        offsets.append(len(data) | (VERBATIM if use_raw else 0))
        data.extend(raw if use_raw else coded)
    assert len(data) < VERBATIM and len(offsets) == (n+tile-1)//tile
    return HEADER.pack(kind, n, tile)+metadata+struct.pack(f'<{len(offsets)}I', *offsets)+data


def read_tiles(wire, pos, n, tile):
    count = (n+tile-1)//tile
    offsets = struct.unpack_from(f'<{count}I', wire, pos)
    data = memoryview(wire)[pos+count*4:]
    starts = [x & (VERBATIM-1) for x in offsets]+[len(data)]
    assert starts[0] == 0
    for i in range(count):
        assert starts[i] < starts[i+1] <= len(data)
        yield bool(offsets[i] & VERBATIM), data[starts[i]:starts[i+1]], min(tile, n-i*tile)


FP8_LEVELS = tuple(m/512 if e == 0 else (1+m/8)*2**(e-7)
                   for e, m in product(range(16), range(8)) if (e, m) != (15, 7))


def fp8_word(x):
    y = abs(x)
    hi = bisect_left(FP8_LEVELS, y)
    if hi == len(FP8_LEVELS):
        hi -= 1
    elif hi:
        above, below = FP8_LEVELS[hi]-y, y-FP8_LEVELS[hi-1]
        if below < above or (below == above and hi % 2):
            hi -= 1
    return hi | (128 if math.copysign(1, x) < 0 else 0)


def bf16_word(x):
    u = U32.unpack(FP32.pack(x))[0]
    return (u+0x7fff+((u >> 16) & 1)) >> 16  # nearest, ties to even (finite fixture)


def float_fixture(samples, kind):
    if kind == b'BF16':
        return struct.pack(f'<{len(samples)}H', *map(bf16_word, samples)), b''
    if kind == b'E4M3':
        return bytes(map(fp8_word, samples)), b''
    assert kind == b'BFP8' and len(samples) % BLOCK == 0
    scales, words = bytearray(), bytearray()
    # The source matrix is laid out as consecutive, complete 128 x 128 blocks.
    for i in range(0, len(samples), BLOCK):
        block = samples[i:i+BLOCK]
        scale = f32(max(map(abs, block))/448)
        scales.extend(FP32.pack(scale))
        words.extend(fp8_word(x/scale) for x in block)
    return bytes(words), bytes(scales)


def field_layout(kind):
    return (8, 7, 2) if kind == b'BF16' else (4, 3, 1)


def word_values(raw, size):
    return (x for x, in struct.iter_unpack('<H', raw)) if size == 2 else iter(raw)


def put_float(bits, book, word, eb, mb):
    bits.put(*book.codes[(word >> mb) & ((1 << eb)-1)])
    sign = word >> (eb+mb)
    bits.put((sign << mb) | (word & ((1 << mb)-1)), mb+1)


def read_float(bits, book, eb, mb):
    exponent = book.read(bits)
    literal = bits.take(mb+1)
    return ((literal >> mb) << (eb+mb)) | (exponent << mb) | (literal & ((1 << mb)-1))


def float_archive(kind, train, raw, scales, tile):
    eb, mb, size = field_layout(kind)
    alphabet = 1 << eb
    lengths = huffman_lengths(((x >> mb) & (alphabet-1) for x in word_values(train, size)), alphabet)
    book = Canonical(lengths)

    def tiles():
        for pos in range(0, len(raw), tile*size):
            chunk = raw[pos:pos+tile*size]
            bits = BitWriter()
            for x in word_values(chunk, size):
                put_float(bits, book, x, eb, mb)
            yield chunk, bits.finish()

    return archive(kind, len(raw)//size, tile, lengths+scales, tiles())


def decode_float(wire):
    kind, n, tile = HEADER.unpack_from(wire)
    assert kind in (b'BF16', b'E4M3', b'BFP8')
    eb, mb, size = field_layout(kind)
    pos = HEADER.size + (1 << eb)
    book = Canonical(wire[HEADER.size:pos])
    scale_size = ((n+BLOCK-1)//BLOCK)*4 if kind == b'BFP8' else 0
    scales = wire[pos:pos+scale_size]
    result = bytearray()
    for raw, chunk, count in read_tiles(wire, pos+scale_size, n, tile):
        if raw:
            assert len(chunk) == size*count
            result.extend(chunk)
        else:
            reader = BitReader(chunk)
            values = [read_float(reader, book, eb, mb) for _ in range(count)]
            result.extend(struct.pack(f'<{count}H', *values) if size == 2 else bytes(values))
            reader.finish()
    assert len(result) == n*size
    return bytes(result), scales


def q8_fixture(seed, distribution):
    rng = random.Random(seed)
    records = []
    for _ in range(N//32):
        if distribution == 'crest 5.5':
            # Fix the RMS of 31 background coordinates before adding the peak.
            background = [rng.gauss(0, 1) for _ in range(31)]
            amp = .02*2**rng.uniform(-.5, .5)
            rms = math.sqrt(dot(background, background)/31)
            peak = amp*math.sqrt(31/(32/5.5**2-1))
            values = [v*amp/rms for v in background]+[rng.choice((-1, 1))*peak]
            rng.shuffle(values)
            assert math.isclose(max(map(abs, values))/math.sqrt(dot(values, values)/32), 5.5)
        elif distribution == '90% pruned':
            values = [.02*rng.gauss(0, 1) if rng.random() < .1 else 0.0 for _ in range(32)]
        else:
            assert distribution == 'Gaussian'
            values = [.02*rng.gauss(0, 1) for _ in range(32)]
        scale = max(map(abs, values))/127
        codes = bytes(round(x/scale) & 255 for x in values) if scale else bytes(32)
        records.append(struct.pack('<e', scale)+codes)
    return records


def sign_magnitude(x):
    # A negative zero bit pattern represents the two's-complement byte -128.
    return x if x < 128 else 128 | ((-x) & 127)


def put_planes(bits, codes):
    magnitudes = [sign_magnitude(x) for x in codes]
    mask = 0
    for x in magnitudes:
        mask |= x
    bits.put(mask, 8)
    for bit in range(8):
        if mask & (1 << bit):
            plane = 0
            for x in magnitudes:
                plane = (plane << 1) | ((x >> bit) & 1)
            bits.put(plane, len(codes))


def read_planes(bits, n):
    mask = bits.take(8)
    values = bytearray(n)
    for bit in range(8):
        if mask & (1 << bit):
            plane = bits.take(n)
            for i in reversed(range(n)):
                values[i] |= (plane & 1) << bit
                plane >>= 1
    return bytes(map(sign_magnitude, values))  # the map is its own inverse


def q8_archive(train, test, tile, planes=False):
    assert tile % 32 == 0
    scale_lengths = huffman_lengths((r[1] >> 2 & 31 for r in train), 32)
    scales = Canonical(scale_lengths)
    lengths = b'' if planes else huffman_lengths(b''.join(r[2:] for r in train), 256)
    book = Canonical(lengths) if lengths else None

    def tiles():
        blocks = tile//32
        for start in range(0, len(test), blocks):
            records = test[start:start+blocks]
            bits = BitWriter()
            for record in records:
                put_float(bits, scales, int.from_bytes(record[:2], 'little'), 5, 10)
            codes = b''.join(r[2:] for r in records)
            if planes:
                put_planes(bits, codes)
            else:
                for x in codes:
                    bits.put(*book.codes[x])
            yield b''.join(records), bits.finish()

    return archive(b'Q8_P' if planes else b'Q8_H', len(test)*32, tile, scale_lengths+lengths, tiles())


def decode_q8(wire):
    kind, n, tile = HEADER.unpack_from(wire)
    assert kind in (b'Q8_H', b'Q8_P') and n % 32 == tile % 32 == 0
    pos = HEADER.size+32
    scales = Canonical(wire[HEADER.size:pos])
    book = None
    if kind == b'Q8_H':
        book = Canonical(wire[pos:pos+256])
        pos += 256
    result = bytearray()
    for raw, chunk, count in read_tiles(wire, pos, n, tile):
        if raw:
            assert len(chunk) == count//32*34
            result.extend(chunk)
        else:
            reader = BitReader(chunk)
            words = [read_float(reader, scales, 5, 10) for _ in range(count//32)]
            codes = bytes(book.read(reader) for _ in range(count)) if book else read_planes(reader, count)
            reader.finish()
            for i, scale in enumerate(words):
                result.extend(scale.to_bytes(2, 'little'))
                result.extend(codes[i*32:(i+1)*32])
    assert len(result) == n//32*34
    return bytes(result)


class Size(NamedTuple):
    raw: int
    coded: int

    @property
    def saved(self):
        return F(self.raw-self.coded, self.raw)


def codec_experiments():
    title(3, "Lossless floating-point and Q8_0 weight codecs (12A)")
    print(f"  {N:,} held-out weights per fixture. File sizes include headers, scales, offsets and tile padding.")
    print("  Format / distribution       tile   entropy       raw B     coded B     saved")

    def report(label, tile, h, size):
        print(f"  {label:27} {tile:4}   {h:7.4f}   {size.raw:9,}   {size.coded:9,}   {float(size.saved):7.2%}")

    samples = []
    for seed in (12001, 12002):
        rng = random.Random(seed)
        samples.append([.02*rng.gauss(0, 1) for _ in range(N)])
    assert FP8_LEVELS[-1] == 448 and fp8_word(-0.) == 128 and fp8_word(448) == 126
    assert fp8_word(2**-10) == 0 and fp8_word(3*2**-10) == 2
    assert (bf16_word(1+2**-8), bf16_word(1+3*2**-8)) == (0x3f80, 0x3f82)

    floats = []
    for kind, label in ((b'BF16', 'BF16 Gaussian'), (b'E4M3', 'E4M3FN unscaled'), (b'BFP8', 'E4M3FN block-scaled')):
        train, _ = float_fixture(samples[0], kind)
        test, scales = float_fixture(samples[1], kind)
        wire = float_archive(kind, train, test, scales, 256)
        assert decode_float(wire) == (test, scales)
        size = Size(len(test)+len(scales), len(wire))
        eb, mb, width = field_layout(kind)
        h = entropy((v >> mb) & ((1 << eb)-1) for v in word_values(test, width))
        report(label, 256, h, size)
        floats.append(size)
    bf, fp, scaled = floats
    assert .32 < bf.saved < .334 and .27 < fp.saved < .29 and .15 < scaled.saved < .17
    q8, plane_sizes = {}, []
    for name in ('Gaussian', 'crest 5.5', '90% pruned'):
        train, test = [q8_fixture(seed, name) for seed in (12001, 12002)]
        raw = b''.join(test)
        h = entropy(b''.join(r[2:] for r in test))
        if name == 'Gaussian':
            assert 7.66 < h < 7.72
        for tile in ((32, 64, 256) if name == 'Gaussian' else (256,)):
            wire = q8_archive(train, test, tile)
            assert decode_q8(wire) == raw
            size = Size(len(raw), len(wire))
            report('Q8_0 '+name, tile, h, size)
            q8[name, tile] = size
        planes = q8_archive(train, test, 256, planes=True)
        assert decode_q8(planes) == raw
        plane_sizes.append(len(planes))
    gauss = q8['Gaussian', 256]
    assert -.10 < q8['Gaussian', 32].saved < -.07 and -.035 < q8['Gaussian', 64].saved < -.01
    assert .023 < gauss.saved < .035
    assert .38 < q8['crest 5.5', 256].saved < .405 and .725 < q8['90% pruned', 256].saved < .755
    assert tuple(v.coded for v in floats) == (88226, 47018, 55091)
    assert tuple(v.coded for v in q8.values()) == (75635, 71180, 67772, 42442, 18410)
    # Exercise an actual masked sign/magnitude plane stream, including -128,
    # negative zero and NaN scale bits. Include a raw tile and a short last tile.
    assert all(sign_magnitude(sign_magnitude(x)) == x for x in range(256))
    edge = [b'\x00\x80'+bytes([0, 128, 1, 255])*8, b'\x35\x7e'+bytes([127, 129, *range(30)]),
            b'\x01\x00'+bytes(32)]
    wire = q8_archive(train, edge, 32, planes=True)
    assert decode_q8(wire) == b''.join(edge)
    flags = [raw for raw, _, _ in read_tiles(wire, HEADER.size+32, 96, 32)]
    assert flags == [False, True, False]
    assert decode_q8(q8_archive(train, edge, 64)) == b''.join(edge)

    same, opposite = (64, 64)+(0,)*30, (64, -64)+(0,)*30
    for block in (same, opposite):
        assert F(max(map(abs, block))**2*32, dot(block, block)) == 4**2
    # Splitting a mass 2/32 into equal halves adds precisely its mass in bits.
    assert Counter(same)[64] == 2 and Counter(opposite)[64] == Counter(opposite)[-64] == 1
    delta_h = F(2, 32)*1
    assert delta_h == F(1, 16) and math.isclose(entropy(opposite)-entropy(same), delta_h)
    print(f"  Signed bitplane files round-trip in {plane_sizes[0]:,}, {plane_sizes[1]:,} and {plane_sizes[2]:,} B "
          f"for Gaussian, crest-5.5 and pruned Q8_0.")
    print(f"  The crest-4 pair has H = {entropy(same):.6f} and {entropy(opposite):.6f}, a gap of {delta_h} bit.")
    routed = 58*8*3*7168*2048
    bank = routed + 4*(routed//BLOCK)
    assert bank == 20439638016
    reference = Size(262208, 220104)
    assert round(float(bank*reference.saved)/1e9, 3) == 3.282
    print(f"  On {bank:,} routed DeepSeek-V3 B/token, the sample projects {float(bank*scaled.saved)/1e9:.3f} GB/token saved. "
          f"The Track 12 reference projects {float(bank*reference.saved)/1e9:.3f}.")
    return gauss, scaled


# (weights per block, code bytes, scale/min/other bytes)
FORMATS = {
    'Q8_0': (32, 32, 2), 'Q4_K': (256, 128, 16), 'Q5_1': (32, 20, 4),
    'Q5_K': (256, 160, 16), 'IQ4_NL': (32, 16, 2), 'IQ4_XS': (256, 128, 8),
    'MXFP4': (32, 16, 1), 'BFP8': (BLOCK, BLOCK, 4), 'E4M3FN': (1, 1, 0),
    'BF16': (1, 2, 0), 'FP16': (1, 2, 0), 'FP32': (1, 4, 0)
}


def weight_bytes(fmt, n):
    width, codes, metadata = FORMATS[fmt]
    assert n % width == 0
    return (n//width)*(codes+metadata)


def centroid(experts):
    center = [F(sum(col), len(experts)) for col in zip(*experts, strict=True)]
    deltas = [[x-m for x, m in zip(row, center)] for row in experts]
    total = sum(dot(row, row) for row in experts)
    residual = sum(dot(row, row) for row in deltas)
    assert all(sum(col) == 0 for col in zip(*deltas))
    assert total == residual + len(experts)*dot(center, center)
    return center, deltas, F(residual, total)


def centroid_experiments():
    title(4, "Cross-expert centroid and delta coding (12B)")
    for e, shared in product((2, 3, 10), (0, F(1, 2), 2)):
        # A common coordinate plus one private axis per expert.
        experts = [[shared]+[int(i == j) for j in range(e)] for i in range(e)]
        _, _, r = centroid(experts)
        rho = F(shared**2, 1+shared**2)
        norms = [dot(x, x) for x in experts]
        assert all(norm == norms[0] for norm in norms)
        assert all(dot(x, y) == rho*norms[0] for i, x in enumerate(experts) for y in experts[:i])
        assert r == (1-rho)*(1-F(1, e))

    experts = [(1, 1, -1, -1), (1, -1, 1, -1)]
    _, deltas, fraction = centroid(experts)
    pooled = [v for row in experts for v in row]
    residual = [v for row in deltas for v in row]
    assert fraction == F(1, 2) and Counter(residual) == {0: 4, -1: 2, 1: 2}
    assert entropy(pooled) == 1 and entropy(residual) == 1.5

    # Different down-projection inputs x_e on each route. Flatten each 2x3
    # matrix only while taking its centroid, retaining output-row order.
    rng = random.Random(1202)
    weights = [[F(rng.randrange(-12, 13), 7) for _ in range(6)] for _ in range(10)]
    center, deltas, _ = centroid(weights)
    for _ in range(16):
        xs = [[F(rng.randrange(-8, 9), 3) for _ in range(3)] for _ in weights]
        gates = [rng.randint(1, 10) for _ in weights]
        gates = [F(g, sum(gates)) for g in gates]
        combined = [dot(gates, col) for col in zip(*xs)]
        for i in (0, 3):
            direct = sum(g*dot(w[i:i+3], x) for g, w, x in zip(gates, weights, xs))
            delta = sum(g*dot(d[i:i+3], x) for g, d, x in zip(gates, deltas, xs))
            assert direct == dot(center[i:i+3], combined)+delta

    cutoffs = []
    centroid_bpw = F(8*weight_bytes('Q8_0', 32), 32)
    for m, rounded in ((EXPERTS, 20839), (ACTIVE, 691612)):
        # A cheaper common-rate model requires m*(-log2(r)/2) > centroid_bpw.
        # Clear the logarithm for an exact test on both sides of each threshold.
        exponent = 2*centroid_bpw
        assert exponent == 17
        for edge in (-1, 1):
            rho = F(2*rounded+edge, 2*10**6)
            r = (1-rho)*(1-F(1, EXPERTS))
            assert (r**m < F(1, 2**int(exponent))) == (edge == 1)
        cutoff = 1-2**float(-exponent/m)/(1-1/EXPERTS)
        assert round(cutoff, 6) == rounded/1e6
        cutoffs.append(cutoff)

    matrix = H*FF
    cold = (ACTIVE*weight_bytes('Q5_1', matrix),
            ACTIVE*weight_bytes('Q4_K', matrix)+weight_bytes('Q8_0', matrix))
    flops = (16*2*matrix*ACTIVE, 16*2*matrix*(ACTIVE+1))
    assert cold == (12288000, 10956800) and flops == (524288000, 576716800)
    print("  Rational Pythagorean and equicorrelated residual identities exact.")
    print(f"  Residual energy fraction {fraction}, pooled entropy {entropy(pooled):.1f} -> {entropy(residual):.1f} bits.")
    print(f"  Common-rate break-even rho is {cutoffs[0]:.6f} for bank storage and {cutoffs[1]:.6f} for ten cold experts.")
    print(f"  Factored down projections agree on 16 rows. Reusing ten experts gives {cold[0]:,} -> {cold[1]:,} cold B, "
          f"{flops[0]:,} -> {flops[1]:,} matrix FLOPs.")
    return cold, flops


class Component(NamedTuple):
    params: int
    size: int
    q8: int


def component(**counts):
    return Component(sum(counts.values()), sum(weight_bytes(fmt, n) for fmt, n in counts.items()),
                     weight_bytes('Q8_0', counts.get('Q8_0', 0)))


def decode_ledger():
    rates = {fmt: F(8*(codes+meta), n) for fmt, (n, codes, meta) in FORMATS.items()}
    assert rates == {
        'Q8_0': F(17, 2), 'Q4_K': F(9, 2), 'Q5_1': 6, 'Q5_K': F(11, 2),
        'IQ4_NL': F(9, 2), 'IQ4_XS': F(17, 4), 'MXFP4': F(17, 4),
        'BFP8': F(4097, 512), 'E4M3FN': 8, 'BF16': 16, 'FP16': 16, 'FP32': 32}
    head = H*VOCAB
    assert [weight_bytes(k, head) for k in ('BF16', 'Q8_0', 'Q4_K', 'MXFP4', 'BFP8')] == [
        1271398400, 675430400, 357580800, 337715200, 635854400]
    qsa, branch, sites, bot = LAYERS-GDN, H*4, LAYERS*2, 320
    matrix, vwidth = H*FF, VALUE_HEADS*WIDTH
    # Routed source inventory, given as (layer count, gate/up format, down format).
    routed = Counter()
    for layers, up, down in ((43, 'Q4_K', 'Q5_1'), (4, 'Q4_K', 'Q8_0'), (1, 'Q5_K', 'Q8_0')):
        routed[up] += layers*ACTIVE*2*matrix
        routed[down] += layers*ACTIVE*matrix
    ledger = {
        'GDN': component(Q8_0=GDN*H*(QKV+2*vwidth), FP16=GDN*2*VALUE_HEADS*H,
                         FP32=GDN*(4*QKV+2*VALUE_HEADS+WIDTH)),
        'Routed experts': component(**routed),
        'HC': component(Q8_0=(sites+1)*2*bot*branch, FP32=(sites+1)*branch+sites*4*branch),
        'Vocabulary head': component(Q8_0=head),
        'QSA': component(Q8_0=qsa*H*(3*24*256+2*2*256), BF16=qsa*H*(4+1)*128,
                         FP32=qsa*(2*256+2*128)),
        'Shared expert': component(Q8_0=LAYERS*3*matrix, FP32=LAYERS*H),
        'Router': component(FP16=LAYERS*EXPERTS*H),
        'PLE': component(Q8_0=H*(branch+H), FP32=(4+3)*branch, IQ4_NL=16*160),
        'Input embedding': component(Q8_0=H)}
    expected = ((2086510464, 2229566976), (2359296000, 1504256000), (640624640, 695132160),
                (635699200, 675430400), (617358336, 674402304), (236052480, 251166720),
                (62914560, 125829120), (32842240, 35104160), (2560, 2720))
    assert tuple((c.params, c.size) for c in ledger.values()) == expected
    bank = weight_bytes('Q4_K', 47*EXPERTS*2*matrix) + weight_bytes('Q5_K', EXPERTS*2*matrix)
    bank += weight_bytes('Q5_1', 43*EXPERTS*matrix) + weight_bytes('Q8_0', 5*EXPERTS*matrix)
    assert bank == 77017907200 and bank*ACTIVE == ledger['Routed experts'].size*EXPERTS
    eligible = sum(ledger[k].q8 for k in ('GDN', 'HC', 'Vocabulary head'))
    assert eligible == 3556802560
    print("  Component                 active parameters     weight B/token")
    for name, c in ledger.items():
        print(f"  {name:22} {c.params:17,}   {c.size:16,}")
    n, total = sum(c.params for c in ledger.values()), sum(c.size for c in ledger.values())
    bpw = F(8*total, n)
    assert (n, total) == (6671300480, 6190890560) and round(float(bpw), 6) == 7.423909
    print(f"  Total {n:,} parameters, {total:,} B/token, {float(bpw):.6f} effective bpw.")
    print(f"  Eligible GDN/HC/head Q8_0 {eligible:,} B, full routed bank {bank:,} B.")
    print("  Stored bits/weight   Q8_0 8.5   Q4_K/IQ4_NL 4.5   Q5_1 6   Q5_K 5.5   IQ4_XS/MXFP4 4.25   scaled FP8 8.001953125")
    return ledger, eligible, bank


def allocation(ledger):
    # D = sum(w_i a_i 4^-b_i), budget = sum(w_i b_i). For rational
    # multiplicities the AM-GM bound can be checked without extracting roots.
    mult = (1, 2, 3)
    for bits in product(range(1, 6), repeat=3):
        # Positive sensitivities (4,16,64). Equality iff all three terms match.
        terms = [F(4)**(s-b) for s, b in zip((1, 2, 3), bits)]
        power = sum(mult)
        mean = dot(mult, terms)/power
        geom_power = math.prod(t**m for t, m in zip(terms, mult))
        assert mean**power >= geom_power
        assert (mean**power == geom_power) == (len(set(terms)) == 1)
        assert geom_power == F(4)**(dot(mult, (1, 2, 3))-dot(mult, bits))

    # Exact iso-distortion witness. At 4 bpw, weighted sensitivities
    # (4^4, 4^5) yield D0=2. The equal-budget optimum has log4(D*)=1/3.
    # Thus log4(g)=1/2-1/3, exactly representable as a Fraction.
    counts, base_rates, log_s = (64, 32), (4, 4), (4, 5)
    w = [F(c, sum(counts)) for c in counts]
    d0 = sum(p*F(4)**(s-b) for p, s, b in zip(w, log_s, base_rates))
    log_star = dot(w, log_s)-dot(w, base_rates)
    assert d0 == 2 and d0**2 == 4 and log_star == F(1, 3)
    log_gain = F(1, 2)-log_star
    iso_rates = [s-log_star-log_gain for s in log_s]
    assert all(s-b == F(1, 2) for s, b in zip(log_s, iso_rates))
    assert (dot(counts, base_rates)-dot(counts, iso_rates))/8 == sum(counts)*log_gain/8 == 2

    n = sum(c.params for c in ledger.values())
    weights = [F(c.params, n) for c in ledger.values()]
    base = [F(8*c.size, c.params) for c in ledger.values()]
    budget = dot(weights, base)
    assert sum(weights) == 1 and n*budget/8 == 6190890560
    # Work in log4 sensitivity so even the fractional optimal rates, budgets
    # and all AM-GM equality conditions on the full ledger are exact rationals.
    for bump in (0, 1):
        loga = base.copy()
        loga[0] += bump  # a_GDN = 4^b0, then four times that sensitivity
        log_bound = dot(weights, loga)-budget
        optimum = [s-log_bound for s in loga]
        assert dot(weights, optimum) == budget and all(b >= 0 for b in optimum)
        assert all(s-b == log_bound for s, b in zip(loga, optimum))
        baseline_d = sum(w*F(4)**(s-b) for w, s, b in zip(weights, loga, base))
        assert baseline_d == 1+3*bump*weights[0]
        if bump == 0:
            assert optimum == base and log_bound == 0 and baseline_d == 1
        else:
            assert optimum != base and log_bound == weights[0]
    # g = D0 / 4^log_bound. Subtract log4(g) uniformly from the
    # optimal rates. The new rate is loga_i - log4(D0), giving exactly
    # D0 at every component. Check the coefficient of log4(D0) and the
    # rational constant of the byte saving independently.
    assert sum(c.params for c in ledger.values())/F(8) == n*sum(weights)/8
    assert sum(c.params*(b-s) for c, b, s in zip(ledger.values(), base, loga))/8 == -F(n, 8)*log_bound
    gain = float(baseline_d)/4**float(log_bound)
    shift = math.log(gain, 4)
    iso = [float(b)-shift for b in optimum]
    new_d = math.fsum(float(w)*4**(float(s)-b) for w, s, b in zip(weights, loga, iso))
    saved = n*shift/8
    assert math.isclose(new_d, float(baseline_d), rel_tol=2e-15)
    actual_saving = float(n*budget/8)-math.fsum(c.params*b/8 for c, b in zip(ledger.values(), iso))
    assert math.isclose(actual_saving, saved, rel_tol=1e-13)
    assert round(100*(1-1/gain), 3) == 20.405 and round(saved/1e6, 3) == 137.286
    print("  Weighted AM-GM equality attained at the exact budget. a_i = 4^b_i gives zero gain.")
    print(f"  Quadrupling GDN sensitivity lowers equal-byte distortion by {1-1/gain:.3%}. "
          f"Equal-distortion saving N*log4(g)/8 = {saved/1e6:.3f} MB.")
    return saved


def whole_model():
    title(5, "Whole-model weighted AM-GM and active decode ledger (12C)")
    ledger, eligible, bank = decode_ledger()
    saving = allocation(ledger)
    return ledger, eligible, bank, saving


def summary(undo, ratios, codecs, centroid_result, model):
    title(6, "End-to-end Track 11 and 12 cross-check")
    snapshot, conv_row, records, retention = undo
    gaussian, scaled = codecs
    cold, flops = centroid_result
    ledger, eligible, bank, saving = model
    # Recover the recurrence geometry from the separately priced GDN matrices.
    vwidth = (ledger['GDN'].q8//34*32//(GDN*H)-QKV)//2
    dense = vwidth*WIDTH*GDN*4
    assert snapshot == dense+3*conv_row and records[0]-records[1] == GDN*(VALUE_HEADS-KEY_HEADS)*WIDTH*4
    assert retention == 3*dense + 16*(records[2]-conv_row) + GDN*VALUE_HEADS*64
    # Derive the logit row from the Q8 head and the single input lookup.
    vocab = F(ledger['Vocabulary head'].size, ledger['Input embedding'].size)
    assert vocab == VOCAB and all(r*12*p == vocab*4 for r, p in zip(ratios, (4, 8)))
    matrix = ledger['Routed experts'].params//(3*LAYERS*ACTIVE)
    assert 16*2*matrix == flops[1]-flops[0] and bank*ACTIVE == ledger['Routed experts'].size*EXPERTS
    assert cold[0]-cold[1] == ACTIVE*(weight_bytes('Q5_1', matrix)-weight_bytes('Q4_K', matrix))-weight_bytes('Q8_0', matrix)
    assert gaussian.raw == weight_bytes('Q8_0', N) and scaled.raw == weight_bytes('BFP8', N)
    projected = eligible*gaussian.saved
    total = sum(c.size for c in ledger.values())
    assert 0 < projected < eligible < total and 0 < saving < total
    assert (total-eligible) + eligible*F(gaussian.coded, gaussian.raw) == total-projected
    print(f"  Snapshot and retention reconcile with GDN shapes. The head ledger implies {int(vocab)*4:,} B per dense logit row.")
    print(f"  Reusing the down weights across 16 rows saves {cold[0]-cold[1]:,} cold B and adds {flops[1]-flops[0]:,} FLOPs.")
    print(f"  Held-out Gaussian Q8_0 projects {float(projected)/1e6:.3f} MB/token saved on eligible matrices, "
          f"{float(total-projected)/1e9:.6f} GB/token across the ledger.")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN GDN undo, self-speculation and weight entropy | synthetic witnesses | logical bytes")
    undo = undo_experiments()
    ratios = speculation()
    codecs = codec_experiments()
    experts = centroid_experiments()
    model = whole_model()
    summary(undo, ratios, codecs, experts, model)
    print("\nPASS  All six sections verified.")


if __name__ == "__main__":
    main()
