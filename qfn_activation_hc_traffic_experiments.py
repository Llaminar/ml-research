#!/usr/bin/env python3
"""Deterministic QFN activation and HC traffic verification on Python 3.10+.

Synthetic numerical witnesses, logical operand bytes and per-rank sends.
Small HC mixers exercise the row and branch schedules. Ledgers use QFN shapes.
Run with assertions enabled.
"""
import math
import random
import struct
from bisect import bisect_left
from fractions import Fraction as F
from itertools import combinations
from operator import mul
from typing import NamedTuple


H, BR, BOT, LAYERS = 2560, 4, 320, 48
SITES = 2 * LAYERS
K, GROUP, EPS = 64, 128, 1e-6
FP = struct.Struct('<f')
U32 = struct.Struct('<I')


def title(i, s):
    print(f"\n{i}. {s}")


def f32(x):
    return FP.unpack(FP.pack(x))[0]


def words(x):
    return struct.pack(f'<{len(x)}f', *x)


def dot(x, y):
    assert len(x) == len(y)
    return sum(map(mul, x, y))


def mv(w, x):
    return [dot(row, x) for row in w]


def flat(rows):
    return [v for row in rows for v in row]


def norm(x):
    return math.sqrt(dot(x, x))


def diff(x, y):
    return [a-b for a, b in zip(x, y, strict=True)]


def sum_rows(rows):
    return [sum(col) for col in zip(*rows, strict=True)]


def write(t, j, o):
    return [[x + g*y for x, y in zip(row, o, strict=True)]
            for row, g in zip(t, j, strict=True)]


def rank(rows):
    """Exact elimination on the small rational rank witnesses."""
    a = [list(map(F, row)) for row in rows]
    r = 0
    for c in range(len(a[0])):
        pivot = next((i for i in range(r, len(a)) if a[i][c]), None)
        if pivot is None:
            continue
        a[r], a[pivot] = a[pivot], a[r]
        for i in range(r+1, len(a)):
            if a[i][c]:
                ratio = a[i][c] / a[r][c]
                a[i] = [x-ratio*y for x, y in zip(a[i], a[r])]
        r += 1
        if r == len(a):
            break
    return r


def had(x):
    """Normalized Sylvester butterfly. Factors 1/2 and 1/8 are dyadic."""
    n = len(x)
    assert n in (BR, K)
    y = list(x)
    stride = 1
    while stride < n:
        for start in range(0, n, 2*stride):
            for i in range(start, start+stride):
                a, b = y[i], y[i+stride]
                y[i], y[i+stride] = a+b, a-b
        stride *= 2
    return [v / math.isqrt(n) for v in y]


def branch_modes(t):
    return [list(row) for row in zip(*(had(col) for col in zip(*t, strict=True)))]


def pack_fields(fields):
    """LSB-first fields with zero padding at the end of the record."""
    wire = bytearray()
    acc = used = 0
    for value, bits in fields:
        assert 0 <= value < 1 << bits
        acc |= value << used
        used += bits
        while used >= 8:
            wire.append(acc & 255)
            acc >>= 8
            used -= 8
    if used:
        wire.append(acc)
    return bytes(wire)


class BitReader:
    def __init__(self, wire):
        self.word = int.from_bytes(wire, 'little')
        self.left = 8*len(wire)

    def take(self, bits):
        assert bits <= self.left
        value = self.word & ((1 << bits)-1)
        self.word >>= bits
        self.left -= bits
        return value

    def finish(self):
        assert self.left < 8 and self.word == 0


def pack_codes(codes, bits):
    return pack_fields((code, bits) for code in codes)


def unpack_codes(wire, n, bits):
    reader = BitReader(wire)
    codes = [reader.take(bits) for _ in range(n)]
    reader.finish()
    return codes


def bfword(x):
    u, = U32.unpack(FP.pack(x))
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16


def from_bf(u):
    return FP.unpack(U32.pack(u << 16))[0]


def bf16(x):
    return from_bf(bfword(x))


def rounded_write(t, j, o, store=f32):
    return [[store(f32(x + f32(g*y))) for x, y in zip(row, o, strict=True)]
            for row, g in zip(t, j, strict=True)]


def replay_packets(mixed):
    rng = random.Random(118)
    store = bf16 if mixed else f32
    base = [[store(rng.uniform(-2, 2)) for _ in range(H)] for _ in range(BR)]
    dense, packets, divergent = base, [], []
    for k in range(1, 5):
        o = [store(rng.uniform(-2, 2)) for _ in range(H)]
        j = [f32(rng.uniform(.1, 1.9)) for _ in range(BR)]
        dense = rounded_write(dense, j, o, store)
        payload = struct.pack(f'<{H}H', *map(bfword, o)) if mixed else words(o)
        wire = payload + words(j)
        n = H * (2 if mixed else 4)
        assert len(wire) == n+4*BR
        if mixed:
            vector = list(map(from_bf, struct.unpack(f'<{H}H', wire[:n])))
        else:
            vector = struct.unpack(f'<{H}f', wire[:n])
        packets.append((struct.unpack('<4f', wire[n:]), vector))

        # Replay each lane from its shared base, consuming only decoded operands.
        replay = []
        once = []
        for b, row in enumerate(base):
            for i, x in enumerate(row):
                acc = wide = x
                for gates, vector in packets:
                    product = gates[b]*vector[i]
                    acc = store(f32(acc + f32(product)))
                    wide += product
                replay.append(acc)
                once.append(store(wide))
        dense_words = words(flat(dense))
        assert words(replay) == dense_words
        wide_words = words(once)
        changed = sum(dense_words[i:i+4] != wide_words[i:i+4]
                      for i in range(0, len(wide_words), 4))
        assert 0 < changed < BR*H
        divergent.append(changed)
    return len(wire), divergent


def tree_dot32(x, y):
    level = [f32(a*b) for a, b in zip(x, y, strict=True)]
    while len(level) > 1:
        level = [f32(level[i]+level[i+1]) for i in range(0, len(level)-1, 2)] + (
            level[-1:] if len(level) % 2 else [])
    return level[0]


def trunk_delta():
    title(1, "Rank-one trunk deltas, ordered replay and the mHC boundary (H1)")
    rng = random.Random(111)
    t = [[rng.randrange(-4, 5) for _ in range(12)] for _ in range(BR)]
    base, deltas = t, []
    for _ in range(4):
        j = [F(rng.randrange(1, 16), 8) for _ in t]
        o = [rng.randrange(-5, 6) for _ in t[0]]
        y = write(t, j, o)
        delta = [diff(a, b) for a, b in zip(y, t)]
        assert rank(delta) == 1
        for old, new, g in zip(t, y, j):
            assert dot(new, new) == dot(old, old)+2*g*dot(old, o)+g*g*dot(o, o)
        deltas.append(delta)
        assert y == [sum_rows(rows) for rows in zip(base, *deltas)]
        t = y
    assert rank([diff(a, b) for a, b in zip(write(t, [0]*BR, o), t)]) == 0
    full = (BR*H*4, BR*H*2)
    fp, changed = replay_packets(False)
    bf, changed_bf = replay_packets(True)
    assert (full, fp, bf) == ((40960, 20480), 10256, 5136)
    for trunk, packet in zip(full, (fp, bf)):
        assert all(k*packet < trunk for k in (1, 2, 3)) and 4*packet-trunk == 64
    boundaries = LAYERS + (LAYERS-1-1) + 1  # Attention, FFN except PLE, terminal.
    saved = boundaries*full[0]
    assert (boundaries, saved) == (95, 3891200)

    o = [f32(1.2832)]*H
    t = [f32(-v + f32(1e-4)) for v in o]
    y = [f32(a+b) for a, b in zip(t, o)]
    direct = tree_dot32(y, y)
    inc = f32(f32(tree_dot32(t, t)+2*tree_dot32(t, o)) + tree_dot32(o, o))
    assert inc == -2**-10 and direct == 2.5608496798668057e-5

    ident = [[int(i == j) for j in range(BR)] for i in range(BR)]
    p = ident[1:] + ident[:1]
    assert all(min(row) >= 0 and sum(row) == 1 for row in p)
    assert sum_rows(p) == [1]*BR and mv(p, [1]*BR) == [1]*BR
    for i in range(1, BR):  # Basis of the zero-sum subspace.
        v = diff(ident[i], ident[0])
        assert sum(mv(p, v)) == 0 and dot(mv(p, v), mv(p, v)) == dot(v, v)
    r = rank([diff(a, b) for a, b in zip(p, ident)])
    assert r == 3  # T=I, o=0: the full mHC delta is P-I.
    print(f"  FP32 {full[0]:,} -> {fp:,} B ({full[0]/fp:.5f}x), "
          f"BF16 + FP32 gates {full[1]:,} -> {bf:,} B ({full[1]/bf:.5f}x)")
    print("  With a shared base, k=1..3 save bytes and k=4 costs 64 B extra in both formats")
    print(f"  {boundaries} direct write-to-norm edges save {saved:,} logical B/token")
    print(f"  At k=1..4 ordered replay changes 0 words, round-once changes FP32 {changed}, BF16 {changed_bf}")
    print(f"  FP32 squared norm is {inc:.2e} incremental and {direct:+.2e} direct. mHC rank(P4-I)={r}")
    return full, (fp, bf), saved


def encode_modes(rows, widths):
    wire = bytearray()
    for row, bits in zip(rows, widths, strict=True):
        assert len(row) == H
        limit = (1 << (bits-1))-1
        scales, packed = [], bytearray()
        for i in range(0, H, GROUP):
            block = list(map(f32, row[i:i+GROUP]))
            scale = f32(max(map(abs, block))/limit)
            scales.append(scale)
            codes = [limit+round(v/(scale or 1)) for v in block]
            assert all(0 <= c <= 2*limit for c in codes)
            packed.extend(pack_codes(codes, bits))
        wire.extend(words(scales))
        wire.extend(packed)
    return bytes(wire)


def decode_modes(wire, widths):
    pos = 0
    rows = []
    for bits in widths:
        scales = struct.unpack_from(f'<{H//GROUP}f', wire, pos)
        pos += 4*len(scales)
        row = []
        size, limit = GROUP*bits//8, (1 << (bits-1))-1
        for scale in scales:
            codes = unpack_codes(wire[pos:pos+size], GROUP, bits)
            assert max(codes) <= 2*limit
            row.extend(f32((c-limit)*scale) for c in codes)
            pos += size
        rows.append(row)
    assert pos == len(wire)
    return rows


def differential():
    title(2, "Branch Hadamard coding, AM-GM allocation and temporal deltas (H2)")
    ident = [[F(i == j) for j in range(BR)] for i in range(BR)]
    q = [had(row) for row in ident]
    assert [mv(q, row) for row in q] == ident
    t = [[F(3*b-i*b+i*i, 7) for i in range(9)] for b in range(BR)]
    j, o = [F(i, 3) for i in range(1, 5)], t[1]
    modes = branch_modes(t)
    assert branch_modes(modes) == t and dot(flat(t), flat(t)) == dot(flat(modes), flat(modes))
    assert branch_modes(write(t, j, o)) == write(modes, had(j), o)
    assert modes[0] == [v/2 for v in sum_rows(t)]

    rng = random.Random(224)
    ratios, gains, mse_gains = [], [], []
    for rho, expected in zip(map(F, ('.90', '.95', '.98')), (37, 77, 197)):
        cov = [[1 if i == k else rho for k in range(BR)] for i in range(BR)]
        spectrum = [1+3*rho] + [1-rho]*3
        for v, lam in zip(q, spectrum):
            assert mv(cov, v) == [lam*a for a in v]
        ratio = spectrum[0]/spectrum[1]
        assert ratio == expected
        ratios.append(int(ratio))
        gm = float(math.prod(spectrum))**.25
        rates = [5 + .5*math.log2(v/gm) for v in spectrum]
        distortions = [v*2**(-2*r) for v, r in zip(spectrum, rates)]
        assert abs(sum(rates)-20) < 1e-12 and max(distortions)-min(distortions) < 1e-16
        gain = float(sum(spectrum)*2**-10/sum(distortions))
        assert abs(gain-1/gm) < 1e-12
        gains.append(gain)
        if rho == F('.95'):
            continue
        energies = [0., 0.]
        for _ in range(4):
            # Independent Gaussian modes generate the specified branch covariance.
            source = [[rng.gauss(0, math.sqrt(v)) for _ in range(H)] for v in spectrum]
            trunk = branch_modes(source)
            for idx, widths in enumerate(((5, 5, 5, 5), (8, 4, 4, 4))):
                packet = encode_modes(branch_modes(trunk), widths)
                size = len(packet)
                assert size == BR*(H//GROUP)*4 + H*sum(widths)//8 == 6720
                restored = branch_modes(decode_modes(packet, widths))
                error = diff(flat(restored), flat(trunk))
                energies[idx] += dot(error, error)
        mse_gains.append(energies[0]/energies[1])
    assert [round(g, 4) for g in gains] == [4.0546, 6.7516, 13.3461]
    assert 2 < mse_gains[0] < 4.1 and 9 < mse_gains[1] < 14

    # Exact equal-norm vectors, including the 60-degree boundary.
    x = [1, 1, 0, 0]
    for y in ([0, 0, 1, 1], [1, 0, 1, 0], [1, 1, 0, 0], [-1, -1, 0, 0]):
        cosine = F(dot(x, y), dot(x, x))
        delta = diff(x, y)
        rel = F(dot(delta, delta), dot(x, x))
        assert dot(y, y) == dot(x, x) and rel == 2*(1-cosine)
        assert (rel < 1) == (cosine > F(1, 2))
        if cosine == 0:
            assert rel == 2
    e = [2, -4, 6]
    pair = write([e]*BR, [.5, .5, 1.5, 1.5], [-v for v in e])
    assert pair[0] == pair[1] == [-v for v in pair[2]] and pair[2] == pair[3]
    assert dot(pair[0], pair[2]) == -dot(pair[0], pair[0]) < 0
    print(f"  H4/2 preserves energy and the rank-one write exactly. Mode energy ratios {ratios} at rho=.90/.95/.98")
    print(f"  Optimal continuous MSE gains at rho=.90/.98 are {gains[0]:.4f}x / {gains[2]:.4f}x")
    print(f"  Packed INT8/4/4/4 uses {size:,} B ({BR*H*4/size:.2f}x FP32, {BR*H*2/size:.2f}x BF16), "
          f"equal-byte gains over INT5 {mse_gains[0]:.2f}x / {mse_gains[1]:.2f}x")
    print("  Equal-norm delta saves energy iff cosine > 1/2. Orthogonal tokens cost 2.0x energy. o=-e gives antiparallel pairs")
    return size, tuple(gains), tuple(mse_gains)


def sigmoid(z):
    a = math.exp(-abs(z))
    return (1 if z >= 0 else a)/(1+a)


def rms(x):
    return math.sqrt(dot(x, x)/len(x)+EPS)


class Mixer(NamedTuple):
    gain: list
    down: list
    up: list
    inject: list


def mixer(rng, width, bottleneck):
    def weights(rows, cols):
        scale = 2**-math.ceil(math.log2(math.sqrt(cols)*2))
        return [[rng.randrange(-4, 5)*scale for _ in range(cols)] for _ in range(rows)]

    n = BR*width
    gains = [[rng.randrange(6, 11)/8 for _ in range(width)] for _ in range(BR)]
    return Mixer(gains, weights(bottleneck, n), weights(n, bottleneck), weights(BR, n))


def gained(h, gamma):
    return [list(map(mul, x, g)) for x, g in zip(h, gamma, strict=True)]


def fold_projection(mat, gamma):
    width = len(gamma[0])
    return [[sum(row[b*width+i]*gamma[b][i] for b in range(BR))
             for i in range(width)] for row in mat]


def hc_finish(n, down, injection, up):
    low = [v/4*sigmoid(v/4) for v in down]
    gates = [sigmoid(z) for z in mv(up, low)]
    w = len(n[0])
    mixed = [sum(gates[b*w+i]*n[b][i] for b in range(BR))/4 for i in range(w)]
    return mixed, [2*sigmoid(z/4) for z in injection]


def projection_bound(w):
    # The largest absolute Gram row sum bounds the squared spectral norm.
    return math.sqrt(max(sum(abs(dot(a, b)) for b in w) for a in w))


def rollout(strength):
    rng = random.Random(337)
    width, bottleneck = 24, 8
    e = [rng.uniform(-1, 1) for _ in range(width)]
    t = [e]*BR
    for step in range(SITES):
        w = mixer(rng, width, bottleneck)
        h = [[x/r for x in row] for row, r in zip(t, map(rms, t))]
        n = gained(h, w.gain)
        center = [v/BR for v in sum_rows(h)]
        candidate = gained([center]*BR, w.gain)
        down = mv(w.down, flat(n))
        approx = mv(fold_projection(w.down, w.gain), center)
        logits = [strength*v for v in mv(w.inject, flat(n))]
        logits_c = [strength*v for v in mv(fold_projection(w.inject, w.gain), center)]
        read, j = hc_finish(n, down, logits, w.up)
        read_c, jc = hc_finish(n, approx, logits_c, w.up)
        residual = diff(flat(n), flat(candidate))
        assert norm(diff(diff(down, approx), mv(w.down, residual))) < 1e-12
        assert norm(diff(diff(logits, logits_c), [strength*v for v in mv(w.inject, residual)])) < 1e-12
        ed = projection_bound(w.down)*norm(residual)
        ej = strength*projection_bound(w.inject)*norm(residual)
        actual_d = norm(diff(down, approx))
        assert actual_d <= ed+1e-12 and norm(diff(logits, logits_c)) <= ej+1e-12
        # Both reads use the original normalized inputs in their final mixture.
        m = max(norm(col) for col in zip(*n))
        u_bound = projection_bound(list(zip(*w.up)))
        assert norm(diff(read, read_c)) <= m/16*u_bound*(1+1/math.e)*ed/4 + 1e-12
        assert norm(diff(j, jc)) <= ej/8+1e-12
        # Synthetic sublayer with a frozen signed permutation and a bias.
        noise = [rng.uniform(-.4, .4) for _ in range(width)]
        def core(mixed):
            return [v + (-1)**i*.4*mixed[(i+step+1) % width] for i, v in enumerate(noise)]
        o, oc = core(read), core(read_c)
        y = write(t, j, o)
        budget = norm(o)*ej/8
        assert norm(diff(flat(y), flat(write(t, jc, o)))) <= budget+1e-12
        assert norm(diff(flat(y), flat(write(t, jc, oc)))) <= budget+norm(jc)*norm(diff(o, oc))+1e-12
        if step == 0:
            assert not any(residual) and actual_d < 1e-12
        if step == SITES-1:
            relative = actual_d/norm(down)
            centered = [[v-sum(row)/width for v in row] for row in t]
            pearson = sum(dot(a, b)/(norm(a)*norm(b)) for a, b in combinations(centered, 2))/6
        t = y
    return pearson, relative


def centroid():
    title(3, "Centroid HC-down, Layer-0 collapse and RMSNorm bounds (H3)")
    rng = random.Random(331)
    w = mixer(rng, 12, 7)
    e = [rng.randint(-8, 8) for _ in w.gain[0]]
    assert all(a != b for a, b in combinations(w.gain, 2))
    # The replicated embedding has one common, positive RMS denominator.
    # Compute both projection numerators exactly, then apply that same divisor.
    n = gained([e]*BR, w.gain)
    for mat in (w.down, w.inject):
        folded = fold_projection(mat, w.gain)
        dense, collapsed = mv(mat, flat(n)), mv(folded, e)
        assert dense == collapsed and any(dense)  # Small dyadic sums are exact.
        assert max(abs(a/rms(e)-b/rms(e)) for a, b in zip(dense, collapsed)) == 0
    dense_flops = 2*(BOT+BR)*BR*H
    dense_bytes = 4*(BOT+BR)*BR*H
    assert (dense_flops, dense_flops//BR, dense_bytes, dense_bytes//BR) == (
        6635520, 1658880, 13271040, 3317760)
    for k in range(128):
        x, y = [[rng.uniform(-s, s) for _ in e] for s in (1, 2**((k % 17)-8))]
        rx, ry = rms(x), rms(y)
        d = diff([v/rx for v in x], [v/ry for v in y])
        # Lift to (x,sqrt(H*eps)); normalized lifted vectors have unit norm.
        lift = math.sqrt(len(x)*EPS)
        u, v = x+[lift], y+[lift]
        nu, nv = norm(u), norm(v)
        gap = diff([a/nu for a in u], [a/nv for a in v])
        dx = norm(diff(x, y))
        assert math.isclose(dx*dx, (nu-nv)**2+nu*nv*dot(gap, gap), rel_tol=2e-14)
        assert norm(d) <= dx/math.sqrt(rx*ry)+1e-12 <= dx/math.sqrt(EPS)+1e-12
        g = w.gain[0]
        assert norm(list(map(mul, g, d))) <= max(map(abs, g))*dx/math.sqrt(rx*ry)+1e-12

    x, y = [1, -2], [3, 4]
    attn, ffn = [[0, 0], [0, 0]], [[1, 0], [0, 1]]
    reuse = sum_rows([mv(attn, x), mv(attn, diff(y, x))])
    assert reuse == mv(attn, y) and diff(mv(ffn, y), reuse) == y
    near, mild = rollout(.002), rollout(3)
    assert near[0] > .9999 and near[1] < .01
    assert .90 < mild[0] < .999 and mild[1] > .05
    print(f"  Layer-0 D+J with unequal gains gives 0.0 real error, {dense_flops:,} -> {dense_flops//BR:,} FLOPs, "
          f"{dense_bytes:,} -> {dense_bytes//BR:,} FP32 B")
    print("  Lifted RMSNorm and HC read/write bounds hold. D_attn=0, D_ffn=I gives reuse error (3,4)")
    print(f"  Synthetic 96-write rollout (H=24), L47 FFN Pearson / relative D error "
          f"near-tied {near[0]:.8f} / {near[1]:.3%}, mild {mild[0]:.8f} / {mild[1]:.3%}")
    return dense_flops, dense_bytes, near, mild


# Nonnegative finite E4M3FN values in code order (0x7f is NaN).
E4 = tuple(i/512 if i < 8 else (1+(i % 8)/8)*2**(i//8-7) for i in range(127))


def e4_code(x):
    target = abs(x)
    hi = min(bisect_left(E4, target), len(E4)-1)
    lo = max(0, hi-1)
    code = min((lo, hi), key=lambda i: (abs(E4[i]-target), i % 2))
    return code | (128 if x < 0 else 0)


def peak_encode(block, fmt):
    assert len(block) == K
    peak = f32(max(map(abs, block)))
    if fmt == 'E4M3':
        codes = [e4_code(x/(peak or 1)*448) for x in block]
        return FP.pack(peak)+bytes(codes)
    limit = (1 << (fmt-1))-1
    codes = [limit + round(x/(peak or 1)*limit) for x in block]
    assert all(0 <= c <= 2*limit for c in codes)
    return FP.pack(peak)+pack_codes(codes, fmt)


def peak_decode(wire, fmt):
    peak, = FP.unpack_from(wire)
    if fmt == 'E4M3':
        assert len(wire) == 4+K
        return [(-1 if c & 128 else 1)*E4[c & 127]/448*peak for c in wire[4:]]
    limit = (1 << (fmt-1))-1
    return [(c-limit)/limit*peak for c in unpack_codes(wire[4:], K, fmt)]


def peak_roundtrip(x, fmt):
    return peak_decode(peak_encode(x, fmt), fmt)


def crest_row(rng):
    # Clipped Student-t(3) background plus three spikes at QFN width.
    row = []
    for _ in range(H):
        t = rng.gauss(0, 1)/math.sqrt(rng.gammavariate(1.5, 2)/3)
        row.append(max(-2.5, min(2.5, t)))
    spikes = rng.sample(range(H), H//(2*20**2))
    for i in spikes:
        row[i] = 0.
    scale = math.sqrt((H-len(spikes)*20**2)/dot(row, row))
    row = [f32(v*scale) for v in row]
    for i in spikes:
        row[i] = rng.choice((-20., 20.))
    assert abs(max(map(abs, row))*math.sqrt(H)/norm(row)-20) < 1e-6
    return row


def crest_errors():
    rng = random.Random(441)
    formats = (8, 6, 4, 'E4M3')
    energy = 0.
    errors = {fmt: [0., 0.] for fmt in formats}
    for _ in range(8):
        partials = [crest_row(rng) for _ in range(4)]
        for i in range(0, H, K):
            blocks = [row[i:i+K] for row in partials]
            modes = [had(row) for row in blocks]
            truth = sum_rows(blocks)
            energy += dot(truth, truth)
            for fmt in formats:
                raw = sum_rows([peak_roundtrip(row, fmt) for row in blocks])
                folded = had(sum_rows([peak_roundtrip(row, fmt) for row in modes]))
                for j, y in enumerate((raw, folded)):
                    e = diff(y, truth)
                    errors[fmt][j] += dot(e, e)
    return {fmt: tuple(math.sqrt(e/energy) for e in pair) for fmt, pair in errors.items()}


def stochastic_rounding():
    # INT4 levels -7..7, grid spacing 1/7. Enumerate each coordinate's
    # independent binomial sum exactly as well as drawing independent trials.
    positions = [F(-7)+F(14*i, K-1) for i in range(K)]
    fractions = [x-math.floor(x) for x in positions]
    variance = sum(t*(1-t)/49 for t in fractions)
    rng = random.Random(449)
    ps = (1, 2, 4, 8)
    for p in ps:
        exact = sum(math.comb(p, k)*t**k*(1-t)**(p-k)*(k-p*t)**2/49
                    for t in fractions for k in range(p+1))
        assert exact == p*variance
    observed = [0.]*8
    trials = 512
    for _ in range(trials):
        for t in map(float, fractions):
            err = 0.
            for i in range(8):
                err += ((rng.random() < t)-t)/7
                observed[i] += err*err
    means = [observed[p-1]/trials for p in ps]
    assert all(math.isclose(v, float(p*variance), rel_tol=.035) for p, v in zip(ps, means))
    return [float(p*variance) for p in ps], means


def owner_exchange(fmt):
    """One complete K64 shard per owner. Count only sends to other ranks."""
    p = 8
    rng = random.Random(448)
    packets = [[peak_encode([rng.uniform(-2, 2) for _ in range(K)], fmt)
                for _ in range(p)] for _ in range(p)]
    sent = [0]*p
    published = []
    for owner in range(p):
        incoming = []
        for sender in range(p):
            packet = packets[sender][owner]
            if sender != owner:
                sent[sender] += len(packet)
            incoming.append(peak_decode(packet, fmt))
        completed = [sum32(col) for col in zip(*incoming)]
        output = peak_encode(completed, fmt)
        assert peak_decode(output, fmt) != completed  # Owner's second rounding.
        sent[owner] += (p-1)*len(output)
        published.append(output)
    # Independent AllGather of partials: sum on the receiver, then compare
    # the owner's published bytes with an encoding of that same sum.
    gathered = [[v for packet in row for v in peak_decode(packet, fmt)] for row in packets]
    reduced = [sum32(col) for col in zip(*gathered)]
    assert published == [peak_encode(reduced[i:i+K], fmt) for i in range(0, p*K, K)]
    allgather = [(p-1)*sum(map(len, row)) for row in packets]
    assert len(set(sent)) == len(set(allgather)) == 1
    return F(allgather[0], p), F(sent[0], p)  # Per rank, normalized to one K64.


def allreduce():
    title(4, "Folded and online H64 AllReduce, error bounds and wire protocols (H4)")
    rng = random.Random(444)
    raw, folded = [], []
    for _ in range(4):
        w = [[rng.randrange(-8, 9) for _ in range(7)] for _ in range(K)]
        u = [rng.randrange(-4, 5) for _ in w[0]]
        raw.append(mv(w, u))
        qw = list(zip(*(had(col) for col in zip(*w))))
        folded.append(mv(qw, u))
        assert folded[-1] == had(raw[-1])
    assert had(sum_rows(folded)) == sum_rows(raw)  # Dyadic, exact throughout.
    overhead = F(6*H, 2*6144*H)
    assert overhead == F(1, 2048) and 4*overhead == F(1, 512)
    # Storing the folded checkpoint at its original precision can change it.
    w0 = had([1, 2**-11]+[0]*(K-2))[0]
    assert w0 == .12506103515625 and struct.unpack('<e', struct.pack('<e', w0))[0] == .125

    sizes = {}
    for fmt in (8, 6, 4, 'E4M3'):
        one = [0.]*K
        one[17] = 8.
        sizes[fmt] = len(peak_encode(one, fmt))
        assert peak_roundtrip(one, fmt) == one == had(peak_roundtrip(had(one), fmt))
        for _ in range(16):
            x = [rng.uniform(-2, 2) for _ in one]
            for row in (x, had(x)):
                row = list(map(f32, row))  # Representable peak, as assumed by the bound.
                peak = max(map(abs, row))
                denom = 28 if fmt == 'E4M3' else 2*((1 << (fmt-1))-1)
                assert norm(diff(peak_roundtrip(row, fmt), row)) <= math.sqrt(K-1)*peak/denom
        if fmt != 'E4M3':
            limit = (1 << (fmt-1))-1
            x = [2*limit]+[1]*(K-1)  # 63 midpoint ties; exact squared equality.
            err = diff(peak_roundtrip(x, fmt), x)
            assert dot(err, err) == (K-1)*(max(x)/(2*limit))**2
    assert [sizes[fmt] for fmt in (8, 6, 4, 'E4M3')] == [68, 52, 36, 68]
    x = [-1]+[1]*(K-1)
    y = had(x)
    assert peak_roundtrip(x, 4) == x and had(peak_roundtrip(had(y), 4)) == y
    witness = norm(diff(had(peak_roundtrip(y, 4)), x))
    assert round(witness, 5) == 1.98431 and peak_roundtrip(y, 4) != y

    errors = crest_errors()
    for fmt in (8, 6, 4):
        before, after = errors[fmt]
        assert before > 2*after > 0
    assert errors['E4M3'][1] > errors['E4M3'][0] > 0
    predicted, measured = stochastic_rounding()
    # Test the local downstream law on two distinct materialized writes.
    s = [F(v, 8) for v in (3, 7, 11, 15)]
    t = [[rng.randrange(-10, 11) for _ in range(K)] for _ in s]
    o = [rng.randrange(-20, 21) for _ in range(K)]
    error = [F(rng.randrange(-9, 10), 32) for _ in range(K)]
    delta = diff(flat(write(t, s, sum_rows([o, error]))), flat(write(t, s, o)))
    assert dot(delta, delta) == dot(s, s)*dot(error, error) > 0

    # Average sends per K64 on a balanced, block-sharded tensor. Quantize
    # the completed owner shard again only in the two-pass compressed scheme.
    a, dense = F(7, 8), 4*K
    ring = 2*a*dense
    gather, two_pass8 = owner_exchange(8)
    _, two_pass4 = owner_exchange(4)
    assert gather == 7*sizes[8] == 476 > ring == 448
    assert a*(sizes[8]+dense) < ring  # Owner's return leg in FP32.
    assert (two_pass8, two_pass4) == (2*a*sizes[8], 2*a*sizes[4])
    factors = (ring/two_pass8, ring/two_pass4)
    assert factors == (F(64, 17), F(64, 9))
    print(f"  Exact folded = online = original sum. Pre-butterfly costs {100*float(overhead):.5f}% "
          f"of projection ({400*float(overhead):.4f}% at TP4)")
    print(f"  Sharp K64 INT bound sqrt(63)*M/(2L). With 63 ones and one -1, raw INT4 L2 is 0, rotated {witness:.5f}")
    for fmt, (before, after) in errors.items():
        name = fmt if isinstance(fmt, str) else f"INT{fmt}"
        print(f"  TP4 crest-20, B=8, {name:4} relative L2 goes from {before:.3%} raw to {after:.3%} with H64")
    print("  Independent rounding at P=1/2/4/8, expected / sampled squared L2 = "
          + ", ".join(f"{p:.4f}/{m:.4f}" for p, m in zip(predicted, measured)))
    print(f"  Fixed-gate write norm law exact. TP8 INT8 gather {gather} > FP32 ring {int(ring)} B/K64, "
          f"two-pass owner INT8/INT4 {float(factors[0]):.3f}x / {float(factors[1]):.3f}x")
    return sizes, factors, errors


def sum32(values):
    acc = 0.
    for v in values:
        acc = f32(acc+v)
    return acc


def dot32(x, y):
    return sum32(f32(a*b) for a, b in zip(x, y, strict=True))


def hc32(t, w):
    n = []
    for row, gamma in zip(t, w.gain):
        r = f32(math.sqrt(f32(f32(dot32(row, row)/len(row))+f32(EPS))))
        n.extend(f32(f32(v/r)*g) for v, g in zip(row, gamma))
    down = [f32(dot32(row, n)/4) for row in w.down]
    low = [f32(z*f32(sigmoid(z))) for z in down]
    gate = [f32(sigmoid(dot32(row, low))) for row in w.up]
    width = len(t[0])
    mixed = [f32(sum32(f32(gate[k]*n[k]) for k in range(i, len(n), width))/4)
             for i in range(width)]
    j = [f32(2*f32(sigmoid(f32(dot32(row, n)/4)))) for row in w.inject]
    return mixed, j


def sequence_replay(p):
    rng = random.Random(558)
    batch, width = 8, 16
    first, second = mixer(rng, width, 5), mixer(rng, width, 5)
    trunks = [[[f32(rng.uniform(-2, 2)) for _ in range(width)] for _ in range(BR)]
              for _ in range(batch)]
    partials = [[[f32(rng.uniform(-2, 2)) for _ in range(width)] for _ in trunks]
                for _ in range(p)]

    def row_kernel(t, o):
        mixed, gates = hc32(t, first)
        y = rounded_write(t, gates, o)
        next_read, _ = hc32(y, second)
        return words(mixed), words(flat(y)), words(next_read)

    # Replicated AllReduce produces every row on every rank.
    complete = [[sum32(part[i] for part in col) for i in range(width)]
                for col in zip(*partials)]
    reference = [row_kernel(t, o) for t, o in zip(trunks, complete)]
    gathered = []
    # ReduceScatter in row shards with the original FP32 rank order. AllGather
    # publishes the next mixed rows; earlier mixed/trunk bytes are parity probes.
    for owner in range(p):
        start, end = owner*batch//p, (owner+1)*batch//p
        incoming = [rank_rows[start:end] for rank_rows in partials]
        shard = [[sum32(col) for col in zip(*rank_rows)] for rank_rows in zip(*incoming)]
        gathered.extend(row_kernel(t, o) for t, o in zip(trunks[start:end], shard))
    assert gathered == reference


def branch_replay(p):
    # Lift shared nonlinear evaluations to rationals. Thereafter regrouping
    # is exact, independently of floating-point summation order.
    rng = random.Random(555)
    width = 8
    w = mixer(rng, width, 5)
    t = [[F(rng.randrange(-12, 13), 4) for _ in range(width)] for _ in range(BR)]
    n = flat([[v*F(g)/F(rms(row)) for v, g in zip(row, gamma)] for row, gamma in zip(t, w.gain)])
    d, u, j = [[list(map(F, row)) for row in mat] for mat in (w.down, w.up, w.inject)]
    def activations(down, logits):
        return ([v/4*F(sigmoid(v/4)) for v in down],
                [2*F(sigmoid(v/4)) for v in logits])

    low, gates = activations(mv(d, n), mv(j, n))
    def gate_mix(wu, h, inputs):
        return [v*F(sigmoid(z))/4 for v, z in zip(inputs, mv(wu, h), strict=True)]
    products = gate_mix(u, low, n)
    mixed = [sum(products[i::width]) for i in range(width)]
    # Each owner sends its partial D and J before either nonlinearity.
    span = BR*width//p
    pieces = [slice(i, i+span) for i in range(0, BR*width, span)]
    pre = sum_rows([mv([row[s] for row in d+j], n[s]) for s in pieces])
    h, g = activations(pre[:len(d)], pre[len(d):])
    assert h == low and g == gates
    read_partials = []
    for s in pieces:
        values = gate_mix(u[s], h, n[s])
        read_partials.append([sum(values[i::width]) for i in range(width)])
    assert sum_rows(read_partials) == mixed
    o = sum_rows([[F(rng.randrange(-12, 13), 4) for _ in mixed] for _ in range(p)])
    assembled = []
    for owner in range(p):
        s = slice(owner*BR//p, (owner+1)*BR//p)
        assembled.extend(write(t[s], g[s], o))
    assert assembled == write(t, gates, o)


def crossover_model(weight, trunk_stream, extra, mixed):
    # Cold weights, one pass per batch, three trunk traversals. No startup.
    # Units for both bandwidths are directional decimal GB/s.
    expected = ((F(5568, 625), F(5568, 721)), (F(2784, 673), F(2784, 721)),
                (F(1856, 689), F(1856, 721)), (None, F(100224, 721)),
                (None, F(50112, 721)), (F(1152, 5), F(33408, 721)))
    limits = []
    for link in (25, 450):
        for d in (1000, 2000, 3000):
            penalty = F(2*extra*d, link)
            rep = F(weight, penalty-trunk_stream) if penalty > trunk_stream else None
            seq = F(weight, penalty)
            limits.append((rep, seq))
            for p in (2, 4):
                a = F(p-1, p)
                batches = [1, 4, 16, 128, 512, 4096, seq]
                if rep is not None:
                    batches.append(rep)
                for b in batches:
                    ring = 2*a*b*mixed/link
                    replicated = F(weight+b*trunk_stream, d)+ring
                    branch = F(weight+b*trunk_stream, p*d)+ring+2*a*b*extra/link
                    sequence = (weight+b*trunk_stream/F(p))/d+ring
                    assert (branch < replicated) == (rep is None or b < rep)
                    assert (branch < sequence) == (b < seq)
                    assert (branch == sequence) == (b == seq)
                    assert (branch == replicated) == (b == rep)
    assert tuple(limits) == expected
    warm = F(2*extra, trunk_stream)
    assert warm == F(721, 3840) and round(100*float(warm), 3) == 18.776
    return limits, warm


def parallel_hc():
    title(5, "Sequence- and branch-parallel HC and hardware crossovers (H5)")
    batch = 4096
    trunk, mixed = 4*BR*H, 4*H
    small = (BOT+BR)*4
    extra = small+mixed
    weight = 2*(BR*H*BOT//32)*34 + BR*(BR*H)*4
    assert (small, mixed, extra, weight) == (1296, 10240, 11536, 7127040)
    for p in (2, 4):
        sequence_replay(p)
        branch_replay(p)
        a = F(p-1, p)
        # In each phase a rank sends (P-1) equal row shards.
        rs = (p-1)*(batch//p)*H*4
        ag = (p-1)*(batch//p)*mixed
        assert rs == ag == a*batch*mixed and rs+ag-2*a*batch*mixed == 0
        assert batch*trunk//p == (160//p)*2**20
        assert 2*a*extra == {2: 11536, 4: 17304}[p]
    assert sum32([2**24, 1, -2**24]) == 0 and sum32([2**24, -2**24, 1]) == 1
    limits, warm = crossover_model(weight, 3*trunk, extra, mixed)
    print(f"  TP2/TP4 FP32 mixed, write and next read bit-identical. RS+AG = 2*a*B*{mixed:,} B, 0 extra B")
    print("  At B=4096 the trunk occupies 160 MiB/GPU replicated, 80 MiB at TP2, 40 MiB at TP4")
    print(f"  Branch replay exact with two extra payloads of {small:,} + {mixed:,} = {extra:,} B/row")
    print("  Strict batch limits for branch to beat replicated / sequence HC, cold weights and zero startup")
    for i, (rep, seq) in enumerate(limits):
        label = f"{float(rep):.2f}" if rep else "all"
        print(f"    {('PCIe 25', 'NVLink 450')[i//3]:10} GB/s, HBM {i%3+1} TB/s   {label} / {float(seq):.2f}")
    print(f"  Warm branch beats replicated when L/D > {warm} ({100*float(warm):.3f}%)")
    return weight, extra, rs+ag, warm


def sparse_encode(x):
    # Top 14 in FP16, six-bit local indices, INT4 tail with one FP32 peak.
    top = sorted(range(K), key=lambda i: (-abs(x[i]), i))[:14]
    tail = [x[i] for i in range(K) if i not in top]
    peak = f32(max(map(abs, tail)))
    fields = [(i, 6) for i in top]
    fields += [(int.from_bytes(struct.pack('<e', x[i]), 'little'), 16) for i in top]
    fields.append((U32.unpack(FP.pack(peak))[0], 32))
    fields.extend((7+round(7*v/(peak or 1)), 4) for v in tail)
    return pack_fields(fields)


def sparse_decode(wire):
    reader = BitReader(wire)
    top = [reader.take(6) for _ in range(14)]
    assert len(set(top)) == len(top)
    values = {i: struct.unpack('<e', reader.take(16).to_bytes(2, 'little'))[0] for i in top}
    peak = FP.unpack(U32.pack(reader.take(32)))[0]
    x = [values[i] if i in values else (reader.take(4)-7)/7*peak for i in range(K)]
    reader.finish()
    return x


Q8_BYTES = 2+32
ZERO = bytes(Q8_BYTES)


def bitmap_encode(records):
    flags = [v == ZERO for v in records]
    return pack_codes(flags, 1)+b''.join(v for v, skip in zip(records, flags) if not skip)


def bitmap_decode(wire, n):
    pos = (n+7)//8
    flags = unpack_codes(wire[:pos], n, 1)
    records = []
    for zero in flags:
        if zero:
            records.append(ZERO)
        else:
            records.append(wire[pos:pos+Q8_BYTES])
            pos += Q8_BYTES
    assert pos == len(wire)
    return records


def dict_encode(records):
    dictionary = list(dict.fromkeys(records))
    codes = {v: i for i, v in enumerate(dictionary)}
    bits = (len(codes)-1).bit_length()
    return U32.pack(len(codes))+b''.join(dictionary)+pack_codes((codes[v] for v in records), bits)


def dict_decode(wire, n):
    u, = U32.unpack_from(wire)
    end = 4+u*Q8_BYTES
    dictionary = [wire[i:i+Q8_BYTES] for i in range(4, end, Q8_BYTES)]
    ids = unpack_codes(wire[end:], n, (u-1).bit_length())
    return [dictionary[i] for i in ids]


def subspace_pp():
    title(6, "Subspace AllReduce, sparse coding and lossless PP transport (H6)")
    batches = (1, 128, 512, 4096)
    ranks = [(b*H-1)//(b+H) for b in batches]
    assert ranks == [0, 121, 426, 1575]
    for b, r in zip(batches, ranks):
        assert r*(b+H) < b*H <= (r+1)*(b+H)
    # Common orthonormal basis: reduce the first eight H64 coefficients.
    rng = random.Random(663)
    partials = [had([rng.randrange(-8, 9) for _ in range(8)]+[0]*56) for _ in range(4)]
    coeff = sum_rows([had(row)[:8] for row in partials])
    assert had(coeff+[0]*56) == sum_rows(partials)

    # Four rank-eight projectors on disjoint coordinate subspaces. Their sum
    # is I32: all singular values are one, so any best rank-eight fit drops 24.
    n = 32
    projectors = [[[int(i == j and 8*p <= i < 8*(p+1)) for j in range(n)]
                   for i in range(n)] for p in range(4)]
    assert [rank(m) for m in projectors] == [8]*4
    total = [sum_rows(rows) for rows in zip(*projectors)]
    assert total == [[int(i == j) for j in range(n)] for i in range(n)] and rank(total) == 32
    residual = diff(flat(total), flat(projectors[0]))
    lost = F(dot(residual, residual), dot(flat(total), flat(total)))
    assert lost == F(3, 4)
    # Both winner/loser pairs pass through the actual packed records.
    for idx, x in enumerate((had([127, 1]+[0]*62), [1, .5]+[0]*62)):
        dense = peak_encode(had(x), 8)
        sparse = sparse_encode(x)
        assert len(dense) == len(sparse) == (14*(6+16)+32+50*4+7)//8 == 68
        assert (had(peak_decode(dense, 8)) == x) == (idx == 0)
        assert (sparse_decode(sparse) == x) == (idx == 1)

    n = BR*H//32
    records = [struct.pack('<e32b', 1, *(rng.randint(-127, 127) for _ in range(32))) for _ in range(n)]
    records[0] = struct.pack('<e', -1)+bytes(32)  # Zero codes, distinct scale bits.
    half = [v if i % 2 == 0 else ZERO for i, v in enumerate(records)]
    repeated = [records[i % 4] for i in range(n)]
    for row in (records, half, repeated, [ZERO]*n, records[:7]):
        bm, dc = bitmap_encode(row), dict_encode(row)
        assert bitmap_decode(bm, len(row)) == row == dict_decode(dc, len(row))
        u = len(set(row))
        assert len(dc) == 4+u*Q8_BYTES+(len(row)*(u-1).bit_length()+7)//8
        assert len(bm) == (len(row)+7)//8+(len(row)-row.count(ZERO))*Q8_BYTES
    dense_bytes = len(b''.join(records))
    bitmap, dictionary = len(bitmap_encode(half)), len(dict_encode(repeated))
    assert (dense_bytes, bitmap, dictionary) == (10880, 5480, 220)
    assert n//8 == 40 and Q8_BYTES <= 40 < 2*Q8_BYTES
    for z in (0, 1, 2):
        row = [ZERO]*z+records[z:]
        pkt = bitmap_encode(row)
        assert (len(pkt) < dense_bytes) == (z >= 2) and bitmap_decode(pkt, n) == row
    print(f"  Fresh-factor max ranks at B=1/128/512/4096 are {ranks}. Shared rank-8 basis exact")
    print(f"  Four disjoint rank-8 partials sum to rank 32, optimal rank-8 relative error sqrt(3/4) = {math.sqrt(lost):.2%}")
    print("  At equal 68 B/K64, H64 INT8 alone is exact on rotated (127,1), top-14 + INT4 alone on (1,1/2)")
    print(f"  Q8_0 trunk {dense_bytes:,} B, bit-exact 50%-zero bitmap {bitmap:,} B, four-block dictionary {dictionary} B")
    print("  Two canonical zeros pay for the 40 B bitmap. Distinct scale bits survive")
    return dense_bytes, bitmap, dictionary, len(sparse)


def audit():
    title(7, "Llaminar b175b9e5 activation and HC traffic ledgers")
    t, u, d, j = 4*BR*H, 4*H, 4*BOT, 4*BR
    paired = sum((3*t, 4*t, 2*t, 4*d, u, u, 2*j))
    terminal = t+3*t+2*t+4*d+u
    total = SITES*paired+terminal
    trunk = ((2*SITES+1)+SITES)*t
    assert (paired, terminal, total, total*4, trunk) == (
        394272, 261120, 38111232, 152444928, 11837440)

    bank = 9*t+2*4
    commit = 2*(bank+bank)  # Read+write to build, then read+write to promote.
    swap_save = 2*bank
    ring_cost = 2*(t+4)
    ring_save = commit-ring_cost
    assert (bank, commit, swap_save, ring_cost, ring_save) == (
        368648, 1474592, 737296, 81928, 1392664)
    # A single-row append per ordinary accepted token with the same logical
    # chronological contents as copying both history banks, across wraparound.
    for length in (9, 2):
        history = list(range(length))
        circle, cursor = history.copy(), 0
        for token in range(length, length+23):
            history = history[1:]+[token]
            circle[cursor] = token
            cursor = (cursor+1) % length
            assert circle[cursor:]+circle[:cursor] == history

    matrix = (BR*H*BOT//32)*Q8_BYTES
    gain, inj = t, BR*BR*H*4
    terminal_w = 2*matrix+gain
    paired_w = terminal_w+inj
    weights = SITES*paired_w+terminal_w
    extra_weights = 3*weights
    assert (paired_w, terminal_w, weights, extra_weights) == (
        7168000, 7004160, 695132160, 2085396480)
    dead = 2*min(512, 128)*u  # GDN selector uses one direct output plane.
    assert dead == 2621440
    # Static plane extents in rows. The final plane starts at (splits-1)*M.
    capacity, live = 1024, 1
    qsa_splits = 2 if live <= 64 else 1
    qsa = ((qsa_splits-1)*capacity+live, 3*min(capacity, 256))
    capacity, live = 512, 128
    router_splits = 7 if live <= 128 else (5 if live <= 256 else 3)
    router = ((router_splits-1)*capacity+live, max(5*capacity, 20*min(capacity, 128)))
    assert qsa == (1025, 768) and router == (3200, 2560)
    assert qsa[0]*u > qsa[1]*u and router[0]*512*4 > router[1]*512*4
    # Grouped LocalTP on FP32 input converts only an FP16 transport request.
    element_bytes = {'FP32': 4, 'BF16': 2, 'FP16': 2}
    for request in element_bytes:
        priced = H*element_bytes[request]
        sent = H*(2 if request == 'FP16' else 4)
        assert (priced == sent) == (request != 'BF16')
        if request == 'BF16':
            bf_priced, bf_sent = priced, sent
    assert (bf_priced, bf_sent) == (5120, 10240)

    print(f"  Ordinary paired {paired:,} B, terminal {terminal:,} B, {total:,} B/token/rank, {4*total:,} B at TP4")
    print(f"  Trunk {trunk:,} B/token/rank (193 reads + 96 writes)")
    print(f"  PLE {commit:,} B/commit, swap saves {swap_save:,} B, M1 circular ring saves {ring_save:,} B")
    print(f"  Replicated Q8_0 D/U + FP32 gain/J {weights:,} B/rank, {extra_weights:,} B extra at TP4")
    print(f"  GDN dead scratch {dead:,} B. Split-K rows exceed allocation for QSA W_O ({qsa[0]} > {qsa[1]}) and "
          f"HCFFN router ({router[0]} > {router[1]})")
    print(f"  BF16 request on FP32 priced at {bf_priced:,} B, submitted at {bf_sent:,} B (2x)")
    return dict(paired=paired, terminal=terminal, total=total, trunk=trunk,
                commit=commit, swap=swap_save, ring=ring_save, weights=weights,
                extra_weights=extra_weights, dead=dead, extents=(qsa, router),
                price=bf_priced, sent=bf_sent)


def summary(delta, coding, collapse, comms, parallel, pp, ledger):
    title(8, "End-to-end QFN activation and interconnect summary")
    (trunk, trunk_bf), (fp, bf), saved = delta
    coded, ideal, measured = coding
    flops, first_bytes, near, mild = collapse
    sizes, factors, errors = comms
    weight, extra, sp_wire, warm = parallel
    raw_pp, bitmap, dictionary, sparse = pp
    u, u_bf = ledger['sent'], ledger['price']
    gate = BR*4
    assert trunk == BR*u == 2*trunk_bf and trunk_bf == BR*u_bf
    assert (fp, bf) == (u+gate, u_bf+gate) and 4*fp-trunk == 4*bf-trunk_bf == 64
    assert (F(trunk, fp), F(trunk_bf, bf)) == (F(2560, 641), F(1280, 321))
    assert coded == (5*BR*H)//8 + BR*(H//GROUP)*4
    assert (F(trunk, coded), F(trunk_bf, coded)) == (F(128, 21), F(64, 21))
    for rho, gain in zip((.90, .95, .98), ideal):
        assert math.isclose(gain**4*(1+3*rho)*(1-rho)**3, 1, rel_tol=1e-13)
    assert measured[1] > measured[0] > 1
    # The BP preactivation collective has the same D+J output width as
    # the first-read collapse. Folded D+J weights have one branch of inputs.
    pre = extra-u
    assert pre == (BOT+BR)*4 and first_bytes == pre*BR*H == 2*flops
    assert first_bytes//BR == H*pre and mild[1] > .1 > near[1]
    assert ledger['paired'] == 9*trunk+4*(pre-gate)+2*fp
    assert ledger['terminal'] == 6*trunk+4*(pre-gate)+u
    assert ledger['total'] == SITES*ledger['paired']+ledger['terminal']
    assert ledger['trunk'] == (3*SITES+1)*trunk and saved == (SITES-1)*trunk
    assert ledger['total']-saved == 34220032 and ledger['trunk']-saved == 7946240
    assert ledger['commit'] == 4*(9*trunk+8) == 2*ledger['swap']
    assert ledger['commit']-ledger['ring'] == 2*(trunk+4)
    assert ledger['weights'] == (SITES+1)*(weight+trunk)-BR*trunk
    assert ledger['extra_weights'] == 3*ledger['weights'] and ledger['dead'] == 256*u
    qsa, router = ledger['extents']
    assert (qsa[0]-qsa[1])*u == 2631680 and (router[0]-router[1])*512*4 == 1310720
    assert warm == F(2*extra, 3*trunk)

    blocks = BR*H//32
    assert raw_pp == blocks*Q8_BYTES and bitmap == blocks//8+raw_pp//2
    assert dictionary == 4+4*Q8_BYTES+blocks*2//8
    assert sparse == sizes[8] == sizes['E4M3'] and sizes[4] == 4+K//2
    assert errors[4][0]/errors[4][1] > 2 > errors['E4M3'][0]/errors['E4M3'][1]
    batch = 4096
    logical = SITES*batch*u
    ring = SITES*sp_wire
    assert SITES == 12+36+48 and logical == 4026531840
    assert ring == F(3, 2)*logical == 6039797760
    owner = [SITES*batch*F(3, 2)*(H//K)*sizes[fmt] for fmt in (8, 4)]
    assert owner == [1604321280, 849346560] and tuple(ring/v for v in owner) == factors
    print(f"  Ordinary HC {ledger['total']:,} less {saved:,} eligible norm-read B = "
          f"{ledger['total']-saved:,} logical B/token/rank")
    print(f"  A shared-base FP32 delta saves {trunk-fp:,} B. H4 packet {coded:,} B, "
          f"lossless Q8_0 bitmap/dictionary fixtures {bitmap:,}/{dictionary:,} B")
    print(f"  At B={batch}, {SITES} output sums carry {logical:,} logical B, TP4 ring = sequence {ring:,} sent B/rank")
    print(f"  Two-pass TP4 owner sends INT8 {int(owner[0]):,} B/rank, INT4 {int(owner[1]):,} B/rank")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN activation and HC traffic verification | synthetic operands | logical bytes and per-rank sends")
    print(f"  H={H}, {BR} branches, bottleneck {BOT}, {LAYERS} layers, {SITES} writes + terminal read")
    delta = trunk_delta()
    coding = differential()
    collapse = centroid()
    comms = allreduce()
    parallel = parallel_hc()
    pp = subspace_pp()
    ledger = audit()
    summary(delta, coding, collapse, comms, parallel, pp, ledger)
    print("\nPASS  All eight sections verified.")


if __name__ == "__main__":
    main()
