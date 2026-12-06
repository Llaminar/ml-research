#!/usr/bin/env python3
"""QFN gated delta network witnesses. Run with Python 3.10+.

S has key rows and value columns. Counts model logical payload or scheduled
scalar arithmetic. All numerical experiments use fixed synthetic inputs.
"""

import math
import os
import struct
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
from operator import mul
from random import Random
from typing import NamedTuple


F32, U32 = struct.Struct("<f"), struct.Struct("<I")
F64, U64 = struct.Struct("<d"), struct.Struct("<Q")
D, C, HK, HV, LAYERS = 128, 64, 16, 48, 36
PERIODS = (1, 8, 64)


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def word(x):
    return U32.unpack(F32.pack(x))[0]


def from_word(x):
    return F32.unpack(U32.pack(x))[0]


@lru_cache(maxsize=None)
def row_format(n):
    return struct.Struct(f"<{n}f")


def row32(row):
    fmt = row_format(len(row))
    return fmt.unpack(fmt.pack(*row))


def fma32(a, b, c):
    """Single-round ab+c for finite binary32 fixture operands and results."""
    p = a*b  # A binary32 product is exact in binary64.
    s = p+c
    if abs(s) >= 2.0**-126:
        midpoint = (U64.unpack(F64.pack(s))[0] & 0x1fffffff) == 0x10000000
    else:
        midpoint = abs(s)*2.0**149 % 1 == 0.5
    if midpoint:
        # FastTwoSum recovers the side of the midpoint before the FP64 round.
        tail = (p-s)+c if abs(p) >= abs(c) else (c-s)+p
        if tail:
            s = math.nextafter(s, math.copysign(math.inf, tail))
    return f32(s)


def unchanged(x):
    return x


def madd(a, b, c):
    return a*b+c


def dot(a, b):
    return sum(map(mul, a, b))


def inner(a, b, mac):
    if mac is madd:
        return dot(a, b)
    acc = 0.0
    for x, y in zip(a, b):
        acc = mac(x, y, acc)
    return acc


def zeros(n, d):
    return [[0]*d for _ in range(n)]


def eye(d):
    return [[int(i == j) for j in range(d)] for i in range(d)]


def scale(a, v):
    return [[v*x for x in row] for row in a]


def add(a, b, sign=1):
    return [[x+sign*y for x, y in zip(row, other)] for row, other in zip(a, b)]


def mm(a, b):
    cols = list(zip(*b))
    return [[dot(row, col) for col in cols] for row in a]


def project(q, state, mac=madd):
    return [inner(q, col, mac) for col in zip(*state)]


def max_error(a, b):
    return max(abs(x-y) for row, other in zip(a, b, strict=True)
               for x, y in zip(row, other, strict=True))


def word_diff(a, b):
    return sum(word(x) != word(y) for row, other in zip(a, b, strict=True)
               for x, y in zip(row, other, strict=True))


def squared_error(a, b):
    return sum((x-y)**2 for x, y in zip(a, b))


def unit(rng, d, length=1.0):
    v = [rng.gauss(0, 1) for _ in range(d)]
    factor = length/math.sqrt(dot(v, v))
    return [factor*x for x in v]


class Token(NamedTuple):
    k: tuple
    q: tuple
    v: tuple
    lam: float
    beta: float


def tokens(seed, n, dk, dv, decay=None):
    rng = Random(seed)
    result = []
    for _ in range(n):
        k = row32(unit(rng, dk))
        q = row32(unit(rng, dk, 1/math.sqrt(D)))
        v = row32(unit(rng, dv))
        lam = rng.uniform(.77, .999) if decay is None else decay
        beta = 1/(1+math.exp(-rng.gauss(0, 1)))
        result.append(Token(k, q, v, f32(lam), f32(beta)))
    return result


def serial_step(state, t, cast=unchanged, mac=madd):
    dec = scale(state, t.lam)
    if cast is f32:
        dec = list(map(row32, dec))
    residual = [cast(t.beta*cast(y-x)) for y, x in zip(t.v, project(t.k, dec, mac))]
    nxt = [[mac(k, r, x) for r, x in zip(residual, row)] for k, row in zip(t.k, dec)]
    return nxt, residual


def path_weights(stream, parents, cast, mac):
    """d[i,j] covers (j,i] on the path. The -1 entry includes the root."""
    paths, weights, lower = [], [], []
    for i, (t, parent) in enumerate(zip(stream, parents, strict=True)):
        assert -1 <= parent < i
        path = ([] if parent == -1 else paths[parent]) + [i]
        w = {i: 1}
        for j, child in reversed(list(zip(path, path[1:]))):
            w[j] = cast(w[child]*stream[child].lam)
        w[-1] = cast(w[path[0]]*stream[path[0]].lam)
        lower.append({j: cast(cast(t.beta*w[j])*inner(t.k, stream[j].k, mac))
                      for j in path[:-1]})
        paths.append(path)
        weights.append(w)
    return paths, weights, lower


def forward(lower, rhs, mac=madd):
    """Solve (I+lower) X = rhs, accumulating strict ancestors in order."""
    result = []
    for coeffs, row in zip(lower, rhs):
        acc = list(row)
        for j, coeff in coeffs.items():
            acc = [mac(-coeff, y, x) for x, y in zip(acc, result[j])]
        result.append(acc)
    return result


# GDNFusedWYAndParallelScan

class Chunk(NamedTuple):
    lam: float
    end_k: list
    w: list
    u0: list
    q0: list
    mask: list


def prepare(stream):
    _, weights, lower = path_weights(stream, range(-1, len(stream)-1), unchanged, madd)
    w = forward(lower, [[t.beta*a[-1]*x for x in t.k] for t, a in zip(stream, weights)])
    u0 = forward(lower, [[t.beta*y for y in t.v] for t in stream])
    end_k = list(zip(*[[weights[-1][i]*x for x in t.k] for i, t in enumerate(stream)]))
    q0 = [[a[-1]*x for x in t.q] for t, a in zip(stream, weights)]
    mask = [[a[j]*dot(t.q, s.k) if j <= i else 0 for j, s in enumerate(stream)]
            for i, (t, a) in enumerate(zip(stream, weights))]
    return Chunk(weights[-1][-1], end_k, w, u0, q0, mask)


def gemm32(a, b, bias, sign=1):
    cols = list(zip(*b))
    result = []
    for row, initial in zip(a, bias):
        signed = [sign*x for x in row]
        out = []
        for col, acc in zip(cols, initial):
            for x, y in zip(signed, col):
                acc = fma32(x, y, acc)
            out.append(acc)
        result.append(out)
    return result


def carry32(c, s, u):
    return gemm32(c.end_k, u, list(map(row32, scale(s, c.lam))))


def read32(c, s, u):
    base = gemm32(c.q0, s, zeros(len(c.q0), len(s[0])))
    return gemm32(c.mask, u, base)


def publish(matrix):
    return tuple(row_format(len(row)).pack(*row) for row in matrix)


def reload(payload):
    return [row_format(len(row)//4).unpack(row) for row in payload]


def fused_wy():
    stream = tokens(344, 80, 12, 12)
    s0 = [row32(unit(Random(800+i), 12)) for i in range(12)]
    chunks = [prepare(stream[i:i+16]) for i in range(0, len(stream), 16)]
    chunks32 = [Chunk(f32(c.lam), *(list(map(row32, a)) for a in c[1:])) for c in chunks]
    history = []
    state = s0
    for c in chunks32:
        u = gemm32(c.w, state, c.u0, -1)
        history.append((publish(state), publish(u)))
        state = carry32(c, state, u)
    staged = [y for c, (s, u) in zip(chunks32, history) for y in read32(c, reload(s), reload(u))]
    assert sum(len(row) for s, _ in history for row in s) == len(chunks)*12*12*4

    local, fused = s0, []
    for c in chunks32:
        u = gemm32(c.w, local, c.u0, -1)
        fused.extend(read32(c, local, u))
        local = carry32(c, local, u)
    counts = (word_diff(fused, staged), word_diff(local, state))
    sizes = (sum(map(len, fused)), sum(map(len, local)))
    assert counts == (0, 0) and sizes == (960, 144)

    # Independent token recurrence checks the prepared operands and orientation.
    serial, wy, outputs, expected = s0, s0, [], []
    for c in chunks:
        u = add(c.u0, mm(c.w, wy), -1)
        dense = mm(c.mask, u)
        cols = list(zip(*u))
        assert dense == [[dot(row[:i+1], col[:i+1]) for col in cols]
                         for i, row in enumerate(c.mask)]
        outputs.extend(add(mm(c.q0, wy), dense))
        wy = add(scale(wy, c.lam), mm(c.end_k, u))
    for t in stream:
        serial, _ = serial_step(serial, t)
        expected.append(project(t.q, serial))
    assert max(max_error(outputs, expected), max_error(wy, serial)) < 1e-13
    print(f"  Staged/fused FP32 differing words   outputs {counts[0]}/{sizes[0]}"
          f"   final state {counts[1]}/{sizes[1]}")


def traffic_and_gram():
    matrix_bytes = D*D*4
    chunks, forwards = 512//C, 262_144//512
    endpoint = 2*matrix_bytes*HV*LAYERS
    staged = endpoint + 2*chunks*matrix_bytes*HV*LAYERS
    assert (staged, endpoint) == (1944*2**20, 216*2**20)
    assert staged == 9*endpoint
    long_staged, long_fused = staged*forwards, endpoint*forwards
    assert (long_staged, long_fused, long_staged-long_fused) == tuple(
        x*2**30 for x in (972, 108, 864))

    groups = [tokens(610+h, 8, 12, 12) for h in range(HK)]
    grams = [[[dot(t.k, s.k) for s in group[:i]] for i, t in enumerate(group)]
             for group in groups]
    for h in range(HV):
        group, gram = groups[h % HK], grams[h % HK]
        gates = tokens(710+h, len(group), 12, 12)
        for i, t in enumerate(gates):
            for j in range(i):
                weight = t.beta*math.prod(u.lam for u in gates[j+1:i+1])
                assert weight*gram[i][j] == weight*dot(group[i].k, group[j].k)

    strict_pairs = sum(range(C))
    naive, shared = HV*C*C*D, HK*strict_pairs*D
    ratio = Fraction(naive, shared)
    upper = sum(j > i for i in range(C) for j in range(C))
    dead = Fraction(100*upper, C*C)
    assert (naive, shared, ratio) == (25_165_824, 4_128_768, Fraction(128, 21))
    assert (upper, C*C, dead) == (2016, 4096, Fraction(1575, 32))
    print("  Logical FP32 state traffic          staged       fused       saved")
    for label, before, after, unit_bytes in (
        ("512 tokens (MiB)", staged, endpoint, 2**20),
        ("262,144 tokens (GiB)", long_staged, long_fused, 2**30),
    ):
        print(f"  {label:32}  {before//unit_bytes:7,}     {after//unit_bytes:7,}"
              f"     {(before-after)//unit_bytes:7,}   {before//after}x ratio")
    print(f"  Gram FMAs/layer/chunk               {naive:,} -> {shared:,}   {float(ratio):.3f}x")
    print(f"  Upper M U FMAs/value column         {upper:,}/{C*C:,} dead   {float(dead):.5f}%")


def affine(c):
    return add(scale(eye(len(c.end_k)), c.lam), mm(c.end_k, c.w), -1), mm(c.end_k, c.u0)


def compose(later, earlier):
    a, b = later
    x, y = earlier
    return mm(a, x), add(mm(a, y), b)


def bk_levels(n):
    """Disjoint (destination, left prefix) pairs for inclusive Brent-Kung."""
    assert n > 0 and n & (n-1) == 0
    stride = 1
    while stride < n:
        yield [(i, i-stride) for i in range(2*stride-1, n, 2*stride)]
        stride *= 2
    stride //= 4
    while stride:
        yield [(i, i-stride) for i in range(3*stride-1, n, 2*stride)]
        stride //= 2


def rational_tokens(n):
    rng = Random(815)
    def vector():
        return tuple(Fraction(rng.randrange(-3, 4), 8) for _ in range(3))
    return [Token(vector(), vector(), vector(), Fraction(7+i%2, 9), Fraction(2+i%3, 5))
            for i in range(n)]


def parallel_scan():
    exact = rational_tokens(12)
    x, y, z = [affine(prepare(exact[i:i+4])) for i in (0, 4, 8)]
    identity = eye(3), zeros(3, 3)
    assert compose(z, compose(y, x)) == compose(compose(z, y), x)
    assert compose(identity, x) == x == compose(x, identity)

    stream = tokens(407, 64, 12, 12)
    chunks = [affine(prepare(stream[i:i+4])) for i in range(0, 64, 4)]
    s0 = [unit(Random(i+814), 12) for i in range(12)]
    segments = [compose(chunks[i+1], chunks[i]) for i in range(0, 16, 2)]
    for level in bk_levels(len(segments)):
        for i, j in level:
            segments[i] = compose(segments[i], segments[j])
    s, err = s0, 0.0
    for i, t in enumerate(stream, 1):
        s, _ = serial_step(s, t)
        if i % 8 == 0:
            a, b = segments[i//8-1]
            err = max(err, max_error(s, add(mm(a, s0), b)))
    assert err < 1e-13

    # FLOP convention: one scalar multiply = 1, one FMA = 2.
    # Eight partitions, first seeded by S0. A seeded prefix needs only a B
    # product. Replay supplies token outputs after each incoming state is known.
    n, p = 4096, 8
    seeded = [True]+[False]*(p-1)
    a_products = b_products = 0
    for level in bk_levels(p):
        for i, j in level:
            b_products += 1
            a_products += not seeded[j]
            seeded[i] = seeded[j]
    assert all(seeded) and (a_products, b_products) == (4, 11)
    k = n//p
    carry = 4*C*D**2+D**2
    readout = 2*C*D**2+C*(C+1)*D
    prep = k*carry+(p-1)*(4*C*D**2+2*(k-1)*carry)
    merge = (a_products+b_products)*2*D**3
    replay = (p-1)*(k*carry-(2*C*D**2+D**2))
    boundary = (prep+merge)/(n*carry)
    full = (prep+merge+replay+n*readout)/(n*(carry+readout))
    assert (round(boundary, 3), round(full, 3)) == (1.877, 2.078)
    # Full-width scan depth bound, a different processor count from P=8.
    # 12 up + at most 12 down rounds (11 nonempty down rounds for inclusive BK).
    levels = list(bk_levels(n))
    bound = 2*(n.bit_length()-1)
    assert (len(levels), bound, n) == (23, 24, 4096)
    merges = sum(map(len, levels))
    dense_fmas = merges*2*D**3
    serial_fmas = n*2*C*D**2
    assert merges == 8178 and Fraction(dense_fmas, serial_fmas) == Fraction(4089, 1024)
    print(f"  8-way affine prefix                exact monoid   FP64 max |error| {err:.2e}")
    print(f"  4,096 chunks, 8 partitions         carry {boundary:.3f}x   carry+readout/replay {full:.3f}x work")
    print(f"  Full-width parallel depth bound    {bound} ({len(levels)} nonempty rounds)   serial {n:,}")
    print(f"  Full-width dense merges alone      {merges:,} merges   {dense_fmas/serial_fmas:.3f}x serial carry FMAs")


# GDNTreeWYAndBlockInverse

def tree_trial(stream, parents, s0, cast, mac):
    paths, weights, lower = path_weights(stream, parents, cast, mac)
    rhs = [[cast(t.beta*cast(y-cast(w[-1]*z)))
            for y, z in zip(t.v, project(t.k, s0, mac))] for t, w in zip(stream, weights)]
    u = forward(lower, rhs, mac)
    serial, errors, diffs = [], [0, 0, 0], [0, 0]
    for i, (t, path, w) in enumerate(zip(stream, paths, weights)):
        parent = parents[i]
        state, r = serial_step(s0 if parent < 0 else serial[parent], t, cast, mac)
        serial.append(state)
        output = project(t.q, state, mac)
        # Compute the readout directly from the small U rows. Independently
        # reconstruct the dense matrix for each possible acceptance decision.
        read = [cast(w[-1]*x) for x in project(t.q, s0, mac)]
        commit = [[cast(w[-1]*x) for x in row] for row in s0]
        for j in path:
            key = stream[j].k
            score = cast(w[j]*inner(t.q, key, mac))
            read = [mac(score, y, x) for x, y in zip(read, u[j])]
            commit = [[mac(cast(w[j]*k), y, x) for x, y in zip(row, u[j])]
                      for k, row in zip(key, commit)]
        distances = (max_error([u[i]], [r]), max_error([read], [output]), max_error(commit, state))
        errors = list(map(max, errors, distances))
        if cast is f32:
            diffs[0] += word_diff([read], [output])
            diffs[1] += word_diff(commit, state)
    return max(map(len, paths)), errors, diffs


def tree_wy():
    stream = tokens(100, 16, 12, 12)
    rng = Random(102)
    s0 = [row32(unit(rng, 12)) for _ in range(12)]
    exact = rational_tokens(16)
    trees = (
        ("balanced 4-ary", [-1,0,0,0,0,1,1,1,1,2,2,3,3,4,5,5], 4),
        ("neck then fanout", [-1,0,1,2,3,4,5,6,6,6,6,6,6,6,6,6], 8),
        ("chain", list(range(-1, 15)), 16),
    )
    print("  16-node tree          H     FP64 max |residual|     |output|     |commit|")
    for name, parents, height in trees:
        assert tree_trial(exact, parents, eye(3), unchanged, madd)[1] == [0, 0, 0]
        h, errors, _ = tree_trial(stream, parents, s0, unchanged, madd)
        assert h == height and max(errors) < 1e-13
        print(f"  {name:18}   {h:2}         {errors[0]:11.3e}  {errors[1]:11.3e}  {errors[2]:11.3e}")
    _, _, (out, states) = tree_trial(stream, trees[-1][1], s0, f32, fma32)
    assert (out, states) == (160, 1742)
    print(f"  Chain, real-exact     FP32 differing words   outputs {out}/192   all commits {states}/2304")

    n, state = len(stream), 4*D**2
    tree = n*D*4+state                 # All U rows and one committed state.
    compact = 3*state+n*(2*D+1)*4     # Three state writes and (lambda,k,r) records.
    naive = n*state
    assert (tree, compact, naive) == (73_728, 213_056, 1_048_576)
    assert (compact-tree, naive-tree) == (139_328, 974_848)
    print(f"  16-node chain writes   Tree-WY {tree:,} B   Llaminar compact {compact:,} B   snapshots {naive:,} B")


def block_inverse(lower):
    """Invert 16-wide diagonal blocks, then form -D^-1 C A^-1 at two levels."""
    n = len(lower)
    inv = eye(n)
    count = 0
    for start in range(0, n, 16):
        for i in range(start, start+16):
            for j in range(start, i):
                acc = -lower[i][j]
                for k in range(j+1, i):
                    acc = fma32(-lower[i][k], inv[k][j], acc)
                    count += 1
                inv[i][j] = acc
    for width in (16, 32):
        # The 32-wide kernel issues complete 2x2 tiles at triangular edges.
        tile = 2 if width == 32 else 1
        for start in range(0, n, 2*width):
            mid = start+width
            tmp = zeros(width, width)
            for i in range(width):
                for j in range(width):
                    acc = 0.0
                    for k in range((i//tile+1)*tile):
                        acc = fma32(inv[mid+i][mid+k], lower[mid+k][start+j], acc)
                        count += 1
                    tmp[i][j] = acc
            for i in range(width):
                for j in range(width):
                    acc = 0.0
                    for k in range(j//tile*tile, width):
                        acc = fma32(-tmp[i][k], inv[start+k][start+j], acc)
                        count += 1
                    inv[mid+i][start+j] = acc
    return inv, count


def sparse_product(a, b, dest, mac=fma32):
    """Accumulate the scheduled product, counting structurally present FMAs."""
    count = 0
    for i, row in enumerate(a):
        out = dest[i]
        for k in sorted(row):
            for j, x in b[k].items():
                out[j] = mac(row[k], x, out.get(j, 0))
                count += 1
    return count


def with_identity(strict):
    return [[1 if i == j else row.get(j, 0) for j in range(len(strict))]
            for i, row in enumerate(strict)]


def doubling_inverse(lower, cast, mac):
    # Starting with I-L, multiply by (I+L^2), (I+L^4), ..., (I+L^32).
    power = lower
    partial = [{j: -x for j, x in row.items()} for row in lower]
    count = 0
    for _ in range((len(lower)-1).bit_length()-1):
        squared = [{} for _ in lower]
        count += sparse_product(power, power, squared, mac)
        power = squared
        nxt = [row.copy() for row in partial]
        for dest, row in zip(nxt, power):
            for j, x in row.items():
                dest[j] = cast(dest[j]+x)
        count += sparse_product(power, partial, nxt, mac)
        partial = nxt
    return with_identity(partial), count


def inverse_trials(coherent):
    rng = Random(228)
    base = unit(rng, D)
    keys = [unit(rng, D) for _ in range(C)]
    if coherent:
        for i, key in enumerate(keys):
            v = [x+.01*y for x, y in zip(base, key)]
            norm = math.sqrt(dot(v, v))
            keys[i] = [x/norm for x in v]
    lower = [{j: f32(.9*.99**(i-j)*dot(key, keys[j])) for j in range(i)}
             for i, key in enumerate(keys)]
    gold = forward(lower, eye(C))  # Every method sees exactly the same rounded L.
    assert max_error(mm(with_identity(lower), gold), eye(C)) < 1e-13
    block, count = block_inverse(lower)
    results = [(count, max_error(block, gold))]

    minus = [{j: -x for j, x in row.items()} for row in lower]
    power, partial = minus, [row.copy() for row in minus]
    count = 0
    for degree in range(2, 8):
        nxt = [{} for _ in lower]
        count += sparse_product(power, minus, nxt)
        power = nxt
        for dest, row in zip(partial, power):
            for j, x in row.items():
                dest[j] = f32(dest[j]+x)
        if degree+1 in (4, 8):
            results.append((count, max_error(with_identity(partial), gold)))

    inv, count = doubling_inverse(lower, f32, fma32)
    results.append((count, max_error(inv, gold)))
    if coherent:
        rational = [{j: Fraction(x) for j, x in row.items()} for row in lower]
        inv_q, count_q = doubling_inverse(rational, unchanged, madd)
        assert count_q == count and inv_q == forward(rational, eye(C))
    return results


def rational_inverse():
    """Toeplitz matrices stored by subdiagonal. Convolution is matrix product."""
    def product(a, b):
        return [dot(a[:i+1], reversed(b[:i+1])) for i in range(C)]

    beta, lam = Fraction(9, 10), Fraction(99, 100)
    lower = [0]+[beta*lam**i for i in range(1, C)]
    power = lower
    inv = [1]+[-x for x in lower[1:]]
    for _ in range(5):
        power = product(power, power)
        inv = [x+y for x, y in zip(inv, product(power, inv))]
    assert product(power, power) == [0]*C  # L^64 = 0.
    assert inv == [1]+[-beta*(1-beta)**(i-1)*lam**i for i in range(1, C)]
    assert product([1]+lower[1:], inv) == [1]+[0]*(C-1)
    # A path from column 0 to row 63 with 32 edges chooses 31 interior indices.
    paths = power[63]/(beta**32*lam**63)
    assert paths == math.comb(62, 31) == 465_428_353_255_261_088
    return int(paths)


def inverse_table():
    paths = rational_inverse()
    isotropic, coherent = inverse_trials(False), inverse_trials(True)
    expected = (45_760, 81_375, 221_914, 264_765)
    assert tuple(c for c, _ in isotropic) == tuple(c for c, _ in coherent) == expected
    block, n4, n8, full = [v for _, v in coherent]
    assert 1.06e-7 < block < 1.07e-7 and 705.47 < n4 < 705.48
    assert 1.393e7 < n8 < 1.394e7 and 1.120e9 < full < 1.121e9
    assert all(math.isclose(v, ref, rel_tol=.005) for (_, v), ref in
               zip(isotropic, (3.43e-8, .01541, 1.26e-4, 5.30e-8)))
    print("\n  C=64 inverse           scalar FMAs     FP32 max entry error vs FP64 solve")
    print("                                             isotropic         coherent")
    for name, (count, a), (_, b) in zip(("Block inverse", "4-term Neumann", "8-term Neumann",
                                         "64-term doubling"), isotropic, coherent):
        print(f"  {name:20}   {count:9,}         {a:12.5g}     {b:12.5g}")
    print("  Same coherent input    64-term Fraction doubling equals exact forward solve")
    print(f"  Coherent Toeplitz      exact path multiplicity C(62,31) = {paths:,}")


def row33_race():
    # lambda=1, beta=3/4; k0=e0, k32=(e0+e1)/sqrt(2), k33=e1.
    c = f32(.75/math.sqrt(2))
    mat = eye(34)
    mat[32][0], mat[33][32] = -c, c
    original = mat[33].copy()

    def cell(j):
        acc = -mat[33][j]
        for k in range(j+1, 33):
            acc = fma32(-mat[33][k], mat[k][j], acc)
        return acc

    mat[33][32] = cell(32)  # Lane 32 stores before lane 0 has loaded its input.
    corrupt = cell(0)
    mat[33] = original.copy()
    # Two phases: complete every read before any lane publishes the new row.
    buffered = [cell(j) for j in range(33)]
    for j in reversed(range(33)):
        mat[33][j] = buffered[j]
    fixed = mat[33][0]
    expected = f32(c*c)
    assert (word(expected), word(corrupt), word(fixed)) == (0x3e8fffff, 0xbe8fffff, 0x3e8fffff)
    assert mat[33][32] == -c and mat[33][1:32] == [0]*31
    print(f"  Row 33, column 0       {expected:+.8f} -> {corrupt:+.8f}   two-phase {fixed:+.8f} (0x{word(fixed):08x})")


# GDNContractiveQuantAndDecay

def contraction():
    lam = Fraction(99, 100)
    axis = (Fraction(3, 5), Fraction(4, 5))
    perp = (-axis[1], axis[0])
    assert dot(axis, axis) == dot(perp, perp) == 1 and dot(axis, perp) == 0
    for length in (0, Fraction(1, 3), 1):
        k = [length*x for x in axis]
        for beta in (0, Fraction(1, 8), 1, Fraction(3, 2), 2):
            for x in (axis, perp, (Fraction(-2, 7), Fraction(5, 8))):
                kx = dot(k, x)
                applied = [lam*(v-beta*w*kx) for v, w in zip(x, k)]
                bound = lam**2*dot(x, x)
                gap = lam**2*beta*(2-beta*dot(k, k))*kx**2
                actual = dot(applied, applied)
                assert bound-actual == gap >= 0
                if x == axis:
                    assert actual == bound*(1-beta*dot(k, k))**2
                    if 0 < beta*dot(k, k) < 2:
                        assert actual < bound
                if x == perp:
                    assert actual == bound
    print("  Scaled Householder     rational norm-gap identity exact; strict on k for 0 < beta ||k||^2 < 2")


def bf16_word(x):
    u = word(x)
    return (u+0x7fff+((u >> 16) & 1)) >> 16


def fp8_level(i):
    exponent, mantissa = divmod(i, 8)
    return mantissa*2.0**-9 if exponent == 0 else (1+mantissa/8)*2.0**(exponent-7)


FP8 = tuple(fp8_level(i) for i in range(127))
MID8 = tuple((a+b)/2 for a, b in zip(FP8, FP8[1:]))


def fp8(x):
    mag = abs(x)
    i = bisect_left(MID8, mag)
    if i < len(MID8) and mag == MID8[i]:
        i += i & 1
    return math.copysign(FP8[i], x)


def quantize(state, fmt):
    if isinstance(fmt, int):
        limit = (1 << (fmt-1))-1
        columns = []
        for col in zip(*state):
            peak = max(map(abs, col))
            step = max(from_word(1), f32(peak/limit)) if peak else 1.0
            columns.append([f32(step*max(-limit, min(limit, round(f32(x/step))))) for x in col])
        return list(zip(*columns))
    if fmt == "BF16":
        return [[from_word(bf16_word(x) << 16) for x in row] for row in state]
    assert fmt == "FP8"
    return [list(map(fp8, row)) for row in state]


def fp32_checks():
    assert FP8[-1] == fp8(1e6) == 448 and word(fp8(-0.0)) == 0x80000000
    assert all(fp8(v) == v for v in FP8)
    assert all(fp8(x) == FP8[i+(i & 1)] for i, x in enumerate(MID8))
    assert bf16_word(1+2**-8) == 0x3f80 and bf16_word(1+3*2**-8) == 0x3f82
    assert quantize([[127], [2.5], [-3.5]], 8) == [(127,), (2,), (-4,)]
    tiny = from_word(1)
    a = f32(1+2**-12)
    assert word(fma32(a, a, tiny)) == word(f32(a*a))+1
    assert word(fma32(a, a, -tiny)) == word(f32(a*a))
    x = tiny
    assert tiny == 2.0**-149
    for _ in range(10_000):
        x = f32(.75*x)
    assert word(x) == 1 and word(f32(.5*tiny)) == 0
    return word(x), word(f32(.5*tiny))


def replay(checkpoint, records):
    s = checkpoint
    for lam, key, residual in records:
        s = [[fma32(k, r, f32(lam*x)) for x, r in zip(row, residual)] for k, row in zip(key, s)]
    return s


def epoch_errors(fmt):
    n, d = 1024, 16
    stream = tokens(907, n, d, d, .99)
    ref, truth = zeros(d, d), []
    for t in stream:
        ref, _ = serial_step(ref, t, f32, fma32)
        truth.append(ref)
    errors = []
    for period in PERIODS:
        s = checkpoint = zeros(d, d)
        pending = []
        energy = 0.0
        peak_pending = 0
        for i, (t, gold) in enumerate(zip(stream, truth), 1):
            s, r = serial_step(s, t, f32, fma32)
            record = t.lam, t.k, r
            if i % period == 0:
                if i in (period, n):
                    assert word_diff(replay(checkpoint, [*pending, record]), s) == 0
                s = checkpoint = quantize(s, fmt)
                pending.clear()
            else:
                pending.append(record)
                peak_pending = max(peak_pending, len(pending))
                if i == period-1:
                    assert word_diff(replay(checkpoint, pending), s) == 0
            energy += sum(squared_error(row, other) for row, other in zip(s, gold))
        assert not pending and peak_pending == period-1
        errors.append(math.sqrt(energy/n))
    expected = {
        8: (.038915457804, .013845432311, .004828400691),
        "FP8": (.229108809337, .078443642025, .027043151867),
        "BF16": (.014012248200, .004832102673, .001729963347),
    }
    assert errors[0] > errors[1] > errors[2] > 0
    assert all(abs(x-y) < 1e-12 for x, y in zip(errors, expected[fmt]))
    return errors


def decay_allocation():
    """Minimize max a_h*2^-b, then minimize its summed square at that cap."""
    lams = [f32(2**(-1/(8*256**(h/47)))) for h in range(HV)]
    gains = [1/(1-lam**8) for lam in lams]
    choices, budget = (4, 6, 8, 12, 16), 8*HV
    proxy = [[a*2**-b for b in choices] for a in gains]
    caps = sorted({x for row in proxy for x in row})

    def minimum_bits(cap):
        return sum(next((b for b, x in zip(choices, row) if x <= cap), budget+1) for row in proxy)

    lo, hi = 0, len(caps)-1
    while lo < hi:
        mid = (lo+hi)//2
        if minimum_bits(caps[mid]) <= budget:
            hi = mid
        else:
            lo = mid+1
    states = {0: (0.0, ())}
    for row in proxy:
        nxt = {}
        for used, (cost, path) in states.items():
            for b, x in zip(choices, row):
                total = used+b
                if total <= budget and x <= caps[lo]:
                    candidate = cost+x*x, path+(b,)
                    if total not in nxt or candidate < nxt[total]:
                        nxt[total] = candidate
        states = nxt
    widths = states[budget][1]
    assert sum(widths) == 384 and minimum_bits(caps[lo-1]) > budget
    assert [widths.count(b) for b in choices] == [9, 12, 12, 15, 0]
    return list(zip(range(HV), lams, widths))


def head_errors(args):
    h, lam, width = args
    stream = tokens(3200+h%HK, 1024, 8, 8, lam)
    rng = Random(5000+h)
    # Reuse the uniform rollout for the heads where both policies pick INT8.
    formats = (8,) if width == 8 else (8, width)
    ref = zeros(8, 8)
    states = [ref for _ in formats]
    errors = [0.0 for _ in formats]
    energy = 0.0
    for i, shared in enumerate(stream, 1):
        v = row32(unit(rng, 8))
        beta = f32(1/(1+math.exp(-rng.gauss(0, 1))))
        t = Token(shared.k, shared.q, v, lam, beta)
        ref, _ = serial_step(ref, t, f32, fma32)
        expected = project(t.q, ref, fma32)
        energy += dot(expected, expected)
        for j, b in enumerate(formats):
            s, _ = serial_step(states[j], t, f32, fma32)
            states[j] = quantize(s, b) if i % 8 == 0 else s
            errors[j] += squared_error(project(t.q, states[j], fma32), expected)
    return energy, errors[0], errors[-1], width


def report_quant(epochs, heads):
    print("  Epoch RMS state error  format          P=1            P=8           P=64")
    for fmt, row in zip(("INT8", "FP8 E4M3FN", "BF16"), epochs):
        a, b, c = row
        print(f"  lambda=.99, T=1024     {fmt:10}  {a:12.8f}   {b:12.8f}   {c:12.8f}")
    sizes = [(p-1)*(1+2*D)*4 for p in PERIODS]
    assert sizes == [0, 7196, 64764]
    print(f"  Pending FP32 records   P=8 {sizes[1]:,} B/head   P=64 {sizes[2]:,} B/head")
    results = []
    for j in (1, 2):
        worst = max(math.sqrt(row[j]/row[0]) for row in heads)
        pooled = math.sqrt(sum(row[j] for row in heads)/sum(row[0] for row in heads))
        results.append((worst, pooled))
    ratios = [b/a for a, b in zip(*results)]
    assert len(heads) == HV and all(b > a > 0 for a, b in zip(*results))
    assert round(ratios[0], 1) == 14.0 and round(ratios[1], 2) == 5.04
    # Compare actual extra squared error from reducing widths with the error
    # saved by raising widths, under the identical 384-bit per-coordinate budget.
    extra = sum(mixed-uniform for _, uniform, mixed, width in heads if width < 8)
    saved = sum(uniform-mixed for _, uniform, mixed, width in heads if width > 8)
    assert extra > saved > 0 and all(u == m for _, u, m, w in heads if w == 8)
    print("  48 heads, mean 8 bits  output relative RMSE     worst head       pooled")
    for name, (worst, pooled) in zip(("uniform 8-bit", "decay-only"), results):
        print(f"                         {name:21}   {worst:10.6f}   {pooled:10.6f}")
    print(f"                         mixed/uniform            {ratios[0]:9.2f}x   {ratios[1]:9.2f}x")
    print(f"  Squared output error   extra on 4/6-bit heads {extra:.4g}   saved on 12-bit heads {saved:.4g}")


HALF = struct.Struct("<e")


def gated(output, gamma, gate):
    squares = row32([x*x for x in output])
    while len(squares) > 1:
        half = len(squares)//2
        squares = row32([x+y for x, y in zip(squares[:half], squares[half:])])
    inv = f32(1/math.sqrt(f32(f32(squares[0]/len(output))+f32(1e-6))))
    return row32([f32(f32(x*inv)*g)*z for x, g, z in zip(output, gamma, gate)])


def q8_codes(row, inv):
    return bytes(round(max(-127, min(127, f32(x*inv)))) & 255 for x in row)


def canonical_inverse(step):
    mant, exp = math.frexp(step)
    r = .75
    for _ in range(5):
        r = f32(r*f32(2-f32(2*mant*r)))
    return math.ldexp(r, 1-exp)


def payloads(y):
    peak = max(map(abs, y))
    step = f32(peak/127) if peak else 1.0
    packed = HALF.pack(min(65504, max(2**-24, f32(peak*f32(1/127))))) if peak else HALF.pack(1)
    half_step = HALF.unpack(packed)[0]
    return (row_format(len(y)).pack(*y), (word(step), q8_codes(y, f32(1/step))),
            tuple(map(bf16_word, y)), struct.pack(f"<{len(y)}e", *y),
            (packed, q8_codes(y, canonical_inverse(half_step))))


def halo_matches(lam):
    n, segment, halo = 2048, 256, 256
    stream = tokens(709, n, 8, 32, lam)
    rng = Random(824)
    gamma = row32([rng.uniform(.65, 1.35) for _ in range(32)])
    gates = [row32([1/(1+math.exp(-rng.gauss(0, 1))) for _ in gamma]) for _ in stream]

    def output(i, s):
        return payloads(gated(project(stream[i].q, s, fma32), gamma, gates[i]))

    ref, gold = zeros(8, 32), []
    for i, t in enumerate(stream):
        ref, _ = serial_step(ref, t, f32, fma32)
        gold.append(output(i, ref))
    matches = [0]*len(gold[0])
    for start in range(0, n, segment):
        s = zeros(8, 32)
        for i in range(max(0, start-halo), start+segment):
            s, _ = serial_step(s, stream[i], f32, fma32)
            if i >= start:
                for j, (a, b) in enumerate(zip(output(i, s), gold[i])):
                    matches[j] += a == b
    if lam == .85:
        assert matches == [n]*5
    else:
        assert lam == .999 and matches == [2*segment, 1193, 2022, 1917, 2047]
    return matches


def refutations():
    lam, beta, threshold = .9999, .0009, .001
    state = skipped = 0.0
    for _ in range(2048):
        dec = lam*state
        state = dec+beta*(1-dec)
        skipped *= lam
        if beta >= threshold:
            skipped += beta*(1-skipped)
    factor = lam*(1-beta)
    assert abs(state-beta*(1-factor**2048)/(1-factor)) < 1e-13
    assert round(state, 6) == .784075 and skipped == 0
    print(f"  Skip beta < {threshold:g}      repeated key, 2,048 tokens   {state:.6f} -> {skipped:g}")

    # One legal k=v=e_i, lambda=1, beta=1/2 write per axis. The singular
    # values of this diagonal state give the optimal Frobenius rank-r tail.
    diag = [0]*D
    for i in range(D):
        diag[i] += Fraction(1, 2)*(1-diag[i])
    rank = 32
    assert all(x == Fraction(1, 2) for x in diag)
    tail_sq = dot(diag[rank:], diag[rank:])/dot(diag, diag)
    assert tail_sq == Fraction(3, 4)
    lost = 100*math.sqrt(tail_sq)
    assert round(lost, 2) == 86.60
    print(f"  Rank {rank} on 0.5 I_128   optimal Frobenius tail / state norm   {lost:.2f}%")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    # Workers return values only. The parent checks and prints in fixture order.
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    with ProcessPoolExecutor(max_workers=min(8, cpus or 1)) as pool:
        epochs = [pool.submit(epoch_errors, fmt) for fmt in (8, "FP8", "BF16")]
        halos = [pool.submit(halo_matches, lam) for lam in (.85, .999)]
        heads = [pool.submit(head_errors, job) for job in decay_allocation()]

        print("QFN GDN   deterministic synthetic witnesses and logical work counts")
        print("\n1  Zero-S_hist fused WY, shared-K Gram and affine scan")
        fused_wy()
        traffic_and_gram()
        parallel_scan()
        print("\n2  Tree-WY, block inverse and row-33 race")
        tree_wy()
        inverse_table()
        row33_race()
        print("\n3  Contractive epochs, halo parity and refutations")
        contraction()
        tiny, zero = fp32_checks()
        report_quant([job.result() for job in epochs], [job.result() for job in heads])
        print("  256-token halo         whole outputs equal / 2,048 after RMSNorm and gating")
        print("  lambda                   FP32       SingleQ8      BF16      FP16    half-scale Q8")
        for lam, job in zip((.85, .999), halos):
            raw, q8, bf, half, canonical = job.result()
            print(f"  {lam:<8g}              {raw:6,}       {q8:6,}    {bf:6,}    {half:6,}           {canonical:6,}")
    print(f"  Min subnormal          10,000 x 0.75 -> 0x{tiny:08x}   one x 0.5 -> 0x{zero:08x}")
    refutations()
    print("\nPASS   All assertions passed.")


if __name__ == "__main__":
    main()
