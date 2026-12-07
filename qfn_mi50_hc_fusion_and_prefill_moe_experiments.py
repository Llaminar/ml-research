"""Deterministic CPU verification of QFN MI50 Tracks 30–32. Python 3.10+.

Binary32 fixtures round each primitive to nearest-even. All bounds, costs and
tensor coefficients use exact arithmetic. The phase clocks are calibration
inputs. Occupancy, issue and roofline results describe their specified models.
"""
import hashlib
import math
import struct
from bisect import bisect_left
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations, product


U32 = struct.Struct("<I")
FP32 = struct.Struct("<f")
HALF = struct.Struct("<e")
I8X4 = struct.Struct("<4b")
SIGN = 1 << 31
ONE = 0x3f800000
QUARTER = 0x3e800000
cache = lru_cache(maxsize=32768)


def ceildiv(n, d):
    return -(-n // d)


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def matmul(a, b):
    columns = list(zip(*b, strict=True))
    return [tuple(dot(row, col) for col in columns) for row in a]


@cache
def value(word):
    return F(FP32.unpack(U32.pack(word))[0])


@cache
def rn(x, negative_zero=False):
    """Encode a rational directly, including gradual underflow and ties."""
    if not x:
        return SIGN if negative_zero else 0
    n, d = abs(x.numerator), x.denominator
    e = n.bit_length() - d.bit_length()
    e -= (n << max(-e, 0)) < (d << max(e, 0))
    shift = max(e, -126) - 23
    divisor = d << max(shift, 0)
    q, r = divmod(n << max(-shift, 0), divisor)
    q += 2*r > divisor or (2*r == divisor and q % 2)
    if q == 1 << 24:
        q >>= 1
        e += 1
    bits = 0x7f800000 if e > 127 else (max(0, e+126) << 23) + q
    return bits | (SIGN if x < 0 else 0)


@cache
def add(x, y):
    return rn(value(x) + value(y), x == y == SIGN)


def sub(x, y):
    return add(x, y ^ SIGN)


@cache
def mul(x, y):
    return rn(value(x) * value(y), bool((x ^ y) & SIGN))


@cache
def fma(x, y, acc):
    return rn(value(x)*value(y) + value(acc), bool((x ^ y) & SIGN) and acc == SIGN)


@cache
def div(x, y):
    return rn(value(x) / value(y), bool((x ^ y) & SIGN))


def fold(words):
    acc = 0
    for w in words:
        acc = add(acc, w)
    return acc


@cache
def sqrt32(word):
    """Locate the two bounding FP32 roots and compare their squared midpoint."""
    x = value(word)
    assert x >= 0
    if not x:
        return word
    lo, hi = 0, 0x7f7fffff
    while hi-lo > 1:
        mid = (lo+hi)//2
        if value(mid)**2 <= x:
            lo = mid
        else:
            hi = mid
    middle = ((value(lo)+value(hi))/2)**2
    return lo + (x > middle or (x == middle and lo % 2))


@cache
def exp_bounds(word):
    # Decimal.exp is correctly rounded. Adjacent decimals enclose the real exp.
    with localcontext() as ctx:
        ctx.prec = 40
        arg = Decimal.from_float(FP32.unpack(U32.pack(word))[0])
        exp = arg.exp()
        return F(exp.next_minus()), F(exp.next_plus())


@cache
def exp32(word):
    lo, hi = exp_bounds(word)
    assert rn(lo) == rn(hi)
    return rn(lo)


@cache
def sigmoid(x):
    return div(ONE, add(ONE, exp32(x ^ SIGN)))


@cache
def silu(x):
    return div(x, add(ONE, exp32(x ^ SIGN)))


def checked_i32(x):
    assert -(1 << 31) <= x < 1 << 31
    return x


def dot4(left, right, acc=0):
    """v_dot4_i32_i8 on two packed little-endian words, without saturation."""
    return checked_i32(acc + dot(I8X4.unpack(left), I8X4.unpack(right)))


def pack4(values):
    assert len(values) % 4 == 0 and all(-128 <= x <= 127 for x in values)
    return [I8X4.pack(*values[i:i+4]) for i in range(0, len(values), 4)]


def byte_dot(left, right):
    acc = 0
    for a, b in zip(pack4(left), pack4(right), strict=True):
        acc = dot4(a, b, acc)
    return acc


# Track 30. The real residual writer precedes the next P1 norm.
def halves(partials):
    while len(partials) > 1:
        d = len(partials)//2
        partials = [add(x, y) for x, y in zip(partials[:d], partials[d:], strict=True)]
    return partials[0]


def norm_reference(row):
    # Logical standalone tree. The root joins lanes at distance one LAST.
    def tree(lane, stride):
        if stride < 256:
            return add(tree(lane, 2*stride), tree(lane+stride, 2*stride))
        acc = 0
        for x in row[lane::256]:
            acc = fma(x, x, acc)
        return acc
    return tree(0, 1)


def inverse(total, width=2560):
    return div(ONE, sqrt32(add(div(total, rn(width)), rn(F(1, 10**6)))))


def half_widen(word):
    return U32.unpack(FP32.pack(HALF.unpack(HALF.pack(float(value(word))))[0]))[0]


@cache
def publish(block, policy="division"):
    assert len(block) == 32
    peak = max(w & ~SIGN for w in block)
    scaled = mul(peak, 0x3c010204)
    if policy == "qsa":
        scale = scaled
        inv = div(rn(127), peak) if peak else 0
    else:
        assert policy in ("division", "refinement")
        scale = half_widen(min(0x477fe000, max(0x33800000, scaled)) if peak else ONE)
        inv = div(ONE, scale)
        if policy == "refinement":
            # Portable estimate fixture followed by the selected two-FMA graph.
            estimate = inv & ~0xff
            inv = fma(fma(scale ^ SIGN, estimate, ONE), estimate, estimate)
    codes = tuple(max(-127, min(127, round(value(mul(w, inv))))) for w in block)
    return scale, struct.pack("<32b", *codes)


def two_terms(block, policy):
    primary = publish(block, policy)
    error = tuple(sub(x, mul(primary[0], rn(c)))
                  for x, c in zip(block, struct.unpack("<32b", primary[1]), strict=True))
    return primary, publish(error, policy), error


def write(old, gate, completed):
    return add(old, mul(gate, completed))


def producer_branch(old, gate, completed):
    lane_sums = [0]*256
    forwarded = []
    for h, (before, y) in enumerate(zip(old, completed, strict=True)):
        x = write(before, gate, y)
        forwarded.append(x)
        lane_sums[h % 256] = fma(x, x, lane_sums[h % 256])
    return forwarded, halves(lane_sums)


def norm_fixture():
    stored_packets, inline_packets = [], []
    for token in range(8):
        completed = [rn(F((h*7+token)%17-8, 8)) for h in range(2560)]
        token_inverses = []
        for b in range(4):
            gate = mul(rn(2), sigmoid(mul(rn(b-1), QUARTER)))
            old = [rn(F(((h*5+token)%31-15)*(b+1), 16)) for h in range(2560)]
            gains = [rn(F((h+b)%6, 4)) for h in range(2560)]
            stored = [U32.unpack(U32.pack(write(x, gate, y)))[0]
                      for x, y in zip(old, completed)]
            forwarded, subtotal = producer_branch(old, gate, completed)
            total = norm_reference(stored)
            assert stored == forwarded and subtotal == total
            ref_inv, cut_inv = inverse(total), inverse(subtotal)
            token_inverses.append(cut_inv)
            assert ref_inv == cut_inv
            normalized = [mul(mul(x, ref_inv), g) for x, g in zip(stored, gains)]
            for start in range(0, 2560, 32):
                ref = tuple(normalized[start:start+32])
                # P2a's second visit reconstructs the gain-applied K32 in registers.
                local = tuple(mul(mul(forwarded[h], cut_inv), gains[h])
                              for h in range(start, start+32))
                assert local == ref
                policy = ("division", "refinement", "qsa")[token % 3]
                a, b_packet = publish(ref, policy), publish(local, policy)
                assert a == b_packet
                if token == 0:
                    stored_packets.append(a)
                    inline_packets.append(b_packet)
        assert len(set(token_inverses)) == 4
    assert len(stored_packets) == 320
    return stored_packets, inline_packets


def split_publish(stored, inline):
    # Full K=10240, N=320 fixture with eight code columns and ten column scales.
    # Staged scalar contractions and owner-local packed contractions have
    # independent loops. Each split starts a new binary32 accumulator.
    weights = [tuple((j*7+3*c)%15-7 for j in range(32)) for c in range(8)]
    scales = [rn(F(1+c//32, 8)) for c in range(320)]

    @cache
    def term(packet, c, packed):
        scale, codes = packet
        lanes = struct.unpack("<32b", codes)
        integer = byte_dot(lanes, weights[c]) if packed else dot(lanes, weights[c])
        return mul(scale, rn(F(integer, 65536)))

    for splits in (6, 12):
        partials = []
        for s in range(splits):
            start, end = 320*s//splits, 320*(s+1)//splits
            row = [fold(term(stored[k], (k+c)%8, False) for k in range(start, end))
                   for c in range(8)]
            partials.append([mul(row[c%8], scale) for c, scale in enumerate(scales)])
        staged = [fold(col) for col in zip(*partials)]
        activated = [silu(mul(w, QUARTER)) for w in staged]

        local_parts = []
        for c in range(8):
            column = []
            for s in range(splits):
                part = 0
                for k in range(320*s//splits, 320*(s+1)//splits):
                    part = add(part, term(inline[k], (k+c)%8, True))
                column.append(part)
            local_parts.append(column)
        owners = set()
        for block in range(10):
            start = block*32
            local_raw = []
            for c in range(start, start+32):
                parts = [mul(p, scales[c]) for p in local_parts[c%8]]
                assert parts == [split[c] for split in partials]
                local_raw.append(fold(parts))
            assert local_raw == staged[start:start+32]
            local = tuple(silu(mul(w, QUARTER)) for w in local_raw)
            ref = tuple(activated[start:start+32])
            assert local == ref
            for policy in ("division", "qsa"):
                assert two_terms(local, policy)[:2] == two_terms(ref, policy)[:2]
            owners.add(two_terms(local, "division")[:2])
        assert len(owners) == 10
    assert fold(map(rn, (2**24, 1, -2**24))) == 0 != fold(map(rn, (2**24, -2**24, 1)))
    print("  Writer to P1_Norm: 32 full branch trees and 2,560 K32 packets match.")
    print("  Two-pass P2a_HCDown and owner-local 6/12 split reductions agree on all 320 outputs and both banks.")


def residual_checks():
    x = tuple(map(rn, (127, F(1, 2), F(1, 4096)) + (0,)*29))
    bank, second, residual = two_terms(x, "division")
    assert bank == (ONE, bytes([127]+[0]*31))
    assert second == (0x3b810000, bytes([0, 127]+[0]*30))
    for i in range(32):
        a, b = value(bank[0])*bank[1][i], value(second[0])*second[1][i]
        e = value(residual[i])
        remainder = value(x[i])-a-b
        assert value(x[i]) == a+b+remainder and remainder == (value(x[i])-a-e)+(e-b)
        if i == 1:
            assert a+b-a == F(16383, 32768)
        if i == 2:
            assert remainder == F(1, 4096)
    for policy in ("division", "refinement", "qsa"):
        assert publish((SIGN,)*32, policy) == (0 if policy == "qsa" else ONE, bytes(32))
        exact = tuple(map(rn, range(-127, -95)))
        _, (s, codes), _ = two_terms(exact, policy)
        assert codes == bytes(32)
        ws = tuple(range(-128, -96))
        with_dots = byte_dot(ws, struct.unpack("<32b", codes))
        assert with_dots == 0
        assert mul(s ^ SIGN, rn(with_dots)) == mul(s ^ SIGN, rn(0)) == SIGN
    # Signed, nontrivial blocks also exercise rounding of the first residual.
    # With QSA's FP32 scale its product by an integer can itself need rounding.
    inexact = False
    for policy in ("division", "qsa"):
        for t in range(8):
            words = tuple(rn(F((i*17+5*t)%61-30, 3+t)) for i in range(32))
            (s, a), (u, b), e = two_terms(words, policy)
            tail = []
            for xw, ac, bc, ew in zip(words, struct.unpack("<32b", a), struct.unpack("<32b", b), e):
                xval, first, second = value(xw), value(s)*ac, value(u)*bc
                err = xval-first-second
                assert err == (xval-first-value(ew))+(value(ew)-second)
                inexact |= xval-first != value(ew)
                tail.append(second)
            assert dot(ws, tail)**2 <= dot(ws, ws)*dot(tail, tail)
    assert inexact
    lo, hi = 1-F(1, 2**26), 1+F(1, 2**25)
    assert rn(lo) == rn((lo+hi)/2) == rn(hi) == ONE
    print("  Dropping a nonzero residual changes the dot by 16383/32768. The third lane retains 1/4096.")


def hc_refutations():
    ones = [ONE]*2560
    changed = ones[:-1]+[rn(64)]
    assert changed[:-1] == ones[:-1]
    branch_inv = [inverse(norm_reference(x)) for x in (ones, changed)]
    assert branch_inv == [0x3f7ffff8, 0x3f1ec6c0]
    assert [mul(mul(x[0], g), ONE) for x, g in zip((ones, changed), branch_inv)] == branch_inv
    row = [ONE, rn(4096), ONE] + [0]*2557
    scalar = norm_reference(row)
    # Only the first float4 in the vector tree is nonzero on this witness.
    vector = 0
    for x in row[:4]:
        vector = fma(x, x, vector)
    vector = halves([vector]+[0]*127)
    assert (scalar, vector) == (0x4b800001, 0x4b800000)
    assert (inverse(scalar), inverse(vector)) == (0x3c4a62c1, 0x3c4a62c2)
    gate = mul(rn(2), sigmoid(mul(0, QUARTER)))
    assert gate == ONE
    # Same P3 mixed words and injection, two possible downstream block results.
    assert [write(0, gate, y) for y in (0, ONE)] == [0, ONE]
    raw = [(ONE, rn(2)), (rn(2), ONE)]
    assert [norm_reference(list(r)+[0]*2558) for r in raw] == [rn(5)]*2
    masked = [publish((mul(0, r[0]), mul(ONE, r[1]))+(0,)*30) for r in raw]
    assert masked[0][0] != masked[1][0]
    print("  An unseen 64 changes its branch inverse from 0x3f7ffff8 to 0x3f1ec6c0.")
    print("  P3_HCUp alone admits two different next writes. Changing the norm tree changes sum bits.")


def writer_observations():
    # Forward P3 logits into the four-branch read in branch order. Only a
    # completed downstream result can be supplied to the next residual writer.
    logits = [rn(x) for x in (2, -1, 1, -2)]
    trunk = [tuple(rn(F((i*3+b)%11-5, 4)) for i in range(32)) for b in range(4)]
    saved = [U32.unpack(U32.pack(w))[0] for w in logits]
    staged = []
    for i in range(32):
        acc = 0
        for b in range(4):
            acc = fma(sigmoid(saved[b]), trunk[b][i], acc)
        staged.append(mul(acc, QUARTER))
    live = [0]*32
    for logit, row in zip(logits, trunk):
        live = [fma(sigmoid(logit), x, acc) for x, acc in zip(row, live)]
    mixed = tuple(mul(acc, QUARTER) for acc in live)
    assert mixed == tuple(staged) and publish(mixed) == publish(tuple(staged))

    # Exhaust every order of a producer, consumer and scratch-slot reuser.
    # The producing write has to be the last visible write before the read.
    for schedule in permutations(("produce", "read", "reuse")):
        slot, observed = SIGN, None
        for event in schedule:
            if event == "read":
                observed = slot
            else:
                slot = mixed[0] if event == "produce" else ONE
        p, r, u = map(schedule.index, ("produce", "read", "reuse"))
        assert (observed == mixed[0]) == (p < r and not p < u < r)


def prefix_record(token):
    """Reduced-width, row-local Layer-0 word fixture through the GDN projections."""
    embed = tuple(rn(F((token*5+h)%17-8, 8)) for h in range(32))
    trunk = (embed,)*4
    inv = inverse(norm_reference(list(embed)), 32)
    normalized = [tuple(mul(mul(x, inv), rn(F(b+1, 4))) for x in branch)
                  for b, branch in enumerate(trunk)]
    packets = tuple(publish(v) for v in normalized)
    inj = tuple(mul(s, rn(sum(struct.unpack("<32b", c)))) for s, c in packets)
    down = tuple(fold(mul(packets[b][0], rn(struct.unpack("<32b", packets[b][1])[h]))
                      for b in range(4)) for h in range(32))
    banks = two_terms(tuple(silu(mul(w, QUARTER)) for w in down), "division")[:2]
    logits = [fold(mul(s, rn(struct.unpack("<32b", c)[b])) for s, c in banks)
              for b in range(4)]
    mixed = []
    for h in range(32):
        acc = 0
        for b in range(4):
            acc = fma(sigmoid(logits[b]), normalized[b][h], acc)
        mixed.append(mul(acc, QUARTER))
    # Distinct QKV, Z, alpha and beta projections of the mixed row.
    projections = tuple(fold(mixed[offset::4]) for offset in range(4))
    return trunk, inj, projections, packets


def history_suffix(records, initial):
    history, state = initial
    out = []
    for _, inj, (qkv, z, alpha, beta), _ in records:
        conv = silu(add(history[-1], qkv))
        history = (*history[1:], qkv)
        state = fma(state, QUARTER, add(conv, beta))
        out.append(fma(state, sigmoid(alpha), add(z, inj[0])))
    return out, (history, state)


def layer_zero_checks():
    # Run the same row contract at full and compact capacity, then restore the
    # original order before any history update. Dirty initial histories vary.
    for ids in ([], [1228]*512, list(range(9)), [(i*7)%13 for i in range(127)]):
        keys = list(dict.fromkeys(ids))
        inverse_index = {token: i for i, token in enumerate(keys)}
        full = [prefix_record(t) for t in ids]
        compact = [prefix_record(t) for t in keys]
        scattered = [compact[inverse_index[t]] for t in ids]
        assert full == scattered and len(set(keys)) == len(compact)
        assert len(set(row[2] for row in full)) == len(keys)
        for state in (0, ONE, rn(-2)):
            initial = ((state, 0, state), state)
            assert history_suffix(full, initial) == history_suffix(scattered, initial)
        if len(ids) == 512:
            assert (len(keys), ceildiv(len(ids), 16), ceildiv(len(keys), 16)) == (1, 32, 1)
    history, outputs = [0]*3, []
    for x in (ONE, ONE):
        taps = (0, 0, ONE, 0)
        outputs.append(silu(fold(mul(w, v) for w, v in zip(taps, history+[x]))))
        history = history[1:]+[x]
    assert outputs == [0, 0x3f3b26a8]
    print("  Layer-0 scatter preserves every record, suffix output and final history.")
    print("  Repeating a token after the causal conv1d cut produces 0x00000000 then 0x3f3b26a8.")


def hc_ledgers():
    trunk, plane, inv, bank = 4*2560*4, 4*2560*(32+4)//32, 4*4, 10*(32+4)
    assert (trunk, plane, inv, 2*bank) == (40960, 11520, 16, 720)
    for m, expected in [(595, [2339635200, 2290892800, 2315264000]),
                        (2048, [8053063680, 7885291520, 7969177600])]:
        assert [m*e*trunk for e in (96, 94, 95)] == expected
    for visits, expected in [(1, (104976, 64016, 81952)), (5, (151056, 110096, 245856))]:
        published = trunk+inv+(1+visits)*plane
        assert (published+trunk, published, (1+visits)*(trunk+inv)) == expected
    assert [2*320*4*s for s in (6, 12)] == [15360, 30720]
    assert 8*10240 == 81920 and 2*10*81920 == 1638400
    for alpha, elided, gate_cost in product((F(0), F(2, 3), F(1)), repeat=3):
        clock = F("35.86")
        one_stream = clock*alpha/2
        remaining = clock*(1-alpha)+one_stream+(1-elided)*one_stream+gate_cost
        assert clock-remaining == clock*alpha*elided/2-gate_cost
    elapsed = sum(map(F, ("35.86", "18.13", "13.83", "2.19")))
    roof = sum(map(F, ("32.13", "15.06", "10.76", "1.15")))
    assert (elapsed, roof, elapsed-roof) == tuple(map(F, ("70.01", "59.10", "10.91")))
    assert elapsed/roof == F(7001, 5910) and elapsed/(elapsed-F("16.02")) == F(7001, 5399)
    digest = hashlib.sha256(b" test"*512).hexdigest()
    assert digest == "d17afaa1069c1800ba2db70c90cc82ad85c213ec245d07e6916bf089fe06fe21"
    for r, gain in [(F(1, 512), F(24576, 24065)), (F(1, 4), F(64, 63)), (F(3, 5), F(120, 119))]:
        assert 1/(1-F(1, 48)*(1-r)) == gain
    def waves(v):
        return min(10, 256//(4*ceildiv(v, 4)))
    assert [waves(v) for v in range(60, 86)] == [4]*5+[3]*20+[2]
    assert F(90, waves(65))/F(100, waves(60)) == F(6, 5)
    print("  Four-phase budget 70.01 ms. Gross scans 2.340 GB at M=595 and 8.053 GB at M=2048.")
    print("  Repeated-token 512x row compression gives 24576/24065x at an assumed 1/48 time share.")
    print("  gfx906 VGPR ceiling falls from 4 waves at 60–64 to 3 at 65–84. At 90% work, time rises 20%.")


# Track 31. Integer numerators avoid square roots in the Euclidean comparisons.
def norm2(x, y):
    return x*x+y*y


def norm_chain(actual2, a, b, bound2):
    """Check sqrt(actual2) <= sqrt(a)+sqrt(b) <= sqrt(bound2) exactly."""
    gap = actual2-a-b
    assert gap <= 0 or gap*gap <= 4*a*b
    room = bound2-a-b
    assert room >= 0 and room*room >= 4*a*b


def prefix_cases():
    vectors = list(product(range(-2, 3), repeat=2))
    cases = improved = worse = tied = 0
    for weights in ((1, 1, 1), (3, 2, 1), (8, 1, 1)):
        total = sum(weights)
        a, b, c = weights
        for experts in product(vectors, repeat=3):
            (ax, ay), (bx, by), (cx, cy) = experts
            yx, yy = a*ax+b*bx+c*cx, a*ay+b*by+c*cy
            H = hx = hy = 0
            for r, (w, (x, y)) in enumerate(zip(weights, experts), 1):
                cases += 1
                H, hx, hy = H+w, hx+w*x, hy+w*y
                q = total-H
                # Drop errors in units 1/total, centered errors in 1/(total*H).
                tx, ty = yx-hx, yy-hy
                dx, dy = H*yx-total*hx, H*yy-total*hy
                tail_x = tail_y = centered_x = centered_y = 0
                lengths, centered_lengths = [0, 0], [0, 0]
                biggest = biggest_centered = 0
                for j in range(r, 3):
                    u, v = experts[j]
                    weight = weights[j]
                    du, dv = H*u-hx, H*v-hy
                    tail_x += weight*u
                    tail_y += weight*v
                    centered_x += weight*du
                    centered_y += weight*dv
                    raw2, centered2 = norm2(u, v), norm2(du, dv)
                    lengths[j-r] = weight**2*raw2
                    centered_lengths[j-r] = weight**2*centered2
                    biggest = max(biggest, raw2)
                    biggest_centered = max(biggest_centered, centered2)
                assert (tx, ty) == (tail_x, tail_y) and (dx, dy) == (centered_x, centered_y)
                drop2, renorm2 = norm2(tx, ty), norm2(dx, dy)
                norm_chain(drop2, *lengths, q*q*biggest)
                norm_chain(renorm2, *centered_lengths, q*q*biggest_centered)
                if q:
                    assert (renorm2 < H*H*drop2) == (2*H*(tx*hx+ty*hy) > q*norm2(hx, hy))
                    improved += renorm2 < H*H*drop2
                    worse += renorm2 > H*H*drop2
                    tied += renorm2 == H*H*drop2
    assert cases == 140625 and improved+worse+tied == 93750 and min(improved, worse, tied) > 0
    print(f"  {cases:,} 2D prefix cases satisfy both norm chains, the centered identity and strict-improvement iff.")


def certified_prefix(weights, bounds, budget, renorm):
    mass = sum(weights)
    assert mass == 1 and all(w > 0 for w in weights)
    head_w = head_b = 0
    tail_b = dot(weights, bounds)
    for r, (w, bound) in enumerate(zip(weights, bounds), 1):
        head_w += w
        head_b += w*bound
        tail_b -= w*bound
        certificate = tail_b + ((1-head_w)*head_b/head_w if renorm else 0)
        if certificate <= budget:
            return r
    raise AssertionError("full prefix must pass")


def gate_checks():
    # Scaled orthogonal maps give known, attained operator norms of 5, 2, 5.
    G, U, D = ((3, 4), (-4, 3)), ((0, -2), (2, 0)), ((4, -3), (3, 4))
    for matrix, length in zip((G, U, D), (5, 2, 5)):
        assert matmul(list(zip(*matrix)), matrix) == [(length**2, 0), (0, length**2)]
    for x in product(range(-2, 3), repeat=2):
        box = []
        for g, u in zip(G, U):
            s, t = dot(g, x), dot(u, x)
            lo, hi = exp_bounds(rn(-s))
            box.append(sorted((F(s*t)/(1+lo), F(s*t)/(1+hi))))
        # Convexity bounds the true real output anywhere inside this rectangle.
        for h in product(*box):
            assert sum(dot(d, h)**2 for d in D) <= (5*2*5*dot(x, x))**2
    flat = [F(1, 10)]*10
    peaked = [F(91, 100)]+[F(1, 100)]*9
    radii = [F(7, 3)]*10
    for weights in (flat, peaked):
        for bounds in (radii, [F(1+i*i, 16) for i in range(10)]):
            for normalize in (False, True):
                certs = []
                for r in range(1, 11):
                    W = sum(weights[:r])
                    certs.append(dot(weights[r:], bounds[r:]) + (
                        (1-W)*dot(weights[:r], bounds[:r])/W if normalize else 0))
                for epsilon in [F(0), F(9, 100)*bounds[0], *certs]:
                    actual = certified_prefix(weights, bounds, epsilon, normalize)
                    assert actual == next(r for r, v in enumerate(certs, 1) if v <= epsilon)
    budget = F(9, 100)*radii[0]
    assert [certified_prefix(w, radii, budget, False) for w in (flat, peaked)] == [10, 1]
    assert certified_prefix(flat, radii, radii[0]/10, False) == 9
    assert certified_prefix(flat, radii, budget, True) == 10
    for q in (F(1, 10), F(1, 3), F(1, 2)):
        R = F(7, 3)
        for tail in (R, -R):
            head = (1-q)*R
            y = head+q*tail
            assert abs(y-head) == q*R and abs(y-R) == (0 if tail == R else 2*q*R)
    print("  SwiGLU envelope and first certified prefixes agree. At 0.09 B, flat-10 keeps 10 and peaked keeps 1.")
    print("  Anti-aligned expert outputs give renormalized error 2qR and unrenormalized error qR.")


def route_budget_checks():
    # Enumerate final-score drift around one early ranking, including ties.
    # A prefetch supplies weights only. The final router still chooses slots.
    early = (5, 4, 4, 3, 1)
    pool = {i for i, w in enumerate(early) if w >= sorted(early, reverse=True)[2]-2}
    weights = [rn(x) for x in (2**24, 1, -2**24, 3, -1)]
    prefetched = {i: weights[i] for i in pool}
    counts = Counter()
    dropped = 0
    for drift in product((-1, 0, 1), repeat=5):
        scores = [a+b for a, b in zip(early, drift)]
        slots = sorted(range(5), key=lambda i: (-scores[i], i))[:3]
        assert set(slots) <= pool
        for r in range(1, 4):
            kept = slots[:r]
            assert fold(weights[i] for i in kept) == fold(prefetched[i] for i in kept)
            counts.update(kept)
            dropped += 3-r
    total = 3**5*3*3
    assert sum(counts.values())+dropped == total
    assert sum(6*2560*256*m for m in counts.values()) == 6*2560*256*(total-dropped)
    # A scalar Lipschitz chain with signs can cancel or attain the budget.
    L, delta = (2, F(1, 2), 3), (F(1, 3), F(1, 5), F(1, 7))
    bound = sum(d*math.prod(L[i+1:]) for i, d in enumerate(delta))
    for signs in product((-1, 1), repeat=3):
        error = 0
        for gain, perturbation, sign in zip(L, delta, signs):
            error = gain*error+sign*perturbation
        assert abs(error) <= bound and ((abs(error) == bound) == (len(set(signs)) == 1))


def selected_rows(keys, query, limit):
    pools, tail = divmod(len(keys), 4)
    score = lambda p: (-query*sum(keys[4*p:4*p+4]), p)
    chosen = sorted(sorted(range(pools), key=score)[:limit])
    return [4*p+j for p in chosen for j in range(4)] + list(range(4*pools, 4*pools+tail))


def attention_read(values, ids, query):
    # An order-sensitive word fold. The selector depends on index keys and Q.
    acc = query
    for i in ids:
        acc = (17*acc+values[i]) & 0xffffffff
    return acc


def lightcone_checks():
    qsa = [i for i in range(48) if (i+1)%4 == 0]
    assert len(qsa) == 12 and 48-len(qsa) == 36 and 46 not in qsa and qsa[-1] == 47
    for t in range(7):
        state = F(0)
        for i in range(7):
            state = state/2 + (int(i == t)-state/2)/2
        assert state == F(1, 2*4**(6-t)) > 0

    # Build a topological word fixture through GDN 46 into QSA 47. Each
    # 595-row prefix fits below the 512-complete-pool cutoff, so the ordered
    # final attention needs every visible value. Ring and pool state are roots.
    nodes = {}
    L = 595
    for t in range(L):
        preds = {
            "input": [], "gdn": [("input", t)] + ([("gdn", t-1)] if t else []),
            "ffn46": ["gdn"], "hcRead": ["ffn46"], "p3HCUp": ["hcRead", "ffn46"],
            "mainK": ["p3HCUp"], "mainV": ["p3HCUp"], "indexK": ["p3HCUp"],
            "keyCache": ["mainK"], "valueCache": ["mainV"],
            "partialKey": ["indexK"] + ([("partialKey", t-1)] if t%4 else []),
            "pool": ["partialKey"] + ([("pool", t-1)] if t else []),
            "ring": ["pool", "partialKey"], "query": ["p3HCUp"], "gate": ["p3HCUp"],
            "indexQ": ["p3HCUp"], "attention": ["query", "gate", "indexQ", "ring"]
            + [(name, j) for j in range(t+1) for name in ("keyCache", "valueCache")],
            "outProjection": ["attention"], "inject": ["ffn46", "outProjection"],
            "ffnHC": ["inject"], "router": ["ffnHC"], "routedGU": ["router", "ffnHC"],
            "routedDN": ["routedGU"], "sharedFFN": ["ffnHC"],
            "terminalHC": ["inject", "routedDN", "sharedFFN"], "head": ["terminalHC"],
        }
        for phase, parents in preds.items():
            nodes[phase, t] = tuple((p, t) if isinstance(p, str) else p for p in parents)

    roots = {(p, t) for t in range(L) for p in ("keyCache", "valueCache", "pool", "partialKey", "ring")}
    roots.update((p, L-1) for p in ("head", "gdn"))
    live = set(roots)
    pending = list(roots)
    while pending:
        for p in nodes[pending.pop()]:
            if p not in live:
                pending.append(p)
                live.add(p)

    def evaluate(keep):
        result = {}
        for (phase, t), parents in nodes.items():
            if (phase, t) in keep:
                w = t+ord(phase[0])
                for p in parents:
                    w = (w*31+result[p]) & 0xffffffff
                result[phase, t] = w
        return result
    full, cut = evaluate(nodes), evaluate(live)
    assert all(cut[p] == full[p] for p in roots)
    assert all(("p3HCUp", t) in live and ("ffn46", t) in live for t in range(L))
    for phase in ("query", "gate", "indexQ", "attention", "routedDN", "terminalHC", "head"):
        assert [t for t in range(L) if (phase, t) in live] == [L-1]
    saving = F(len(full)-len(cut), len(full))  # Fraction of *all* DAG nodes is distinct.
    assert 0 < saving < F(L-1, L) and round(10000*F(L-1, L)) == 9983

    for length, saved in [(595, 0), (2051, 0), (2052, 4), (4096, 2048)]:
        keys = [(19*i+3)%29 for i in range(length)]
        ids = selected_rows(keys, -2, 512)
        assert len(set(ids)) == len(ids) == length-saved == 4*min(length//4, 512)+length%4
        support = set(ids)
        values = [3*i+7 for i in range(length)]
        changed = [v if i in support else -v for i, v in enumerate(values)]
        assert sum(x != y for x, y in zip(values, changed)) == saved
        assert attention_read(values, ids, -2) == attention_read(changed, ids, -2)
    for fixture in range(8):
        keys = [(i*i+fixture*i)%23 for i in range(27)]
        values = [17*i-fixture for i in range(27)]
        ids = selected_rows(keys, (-1)**fixture, 2)
        fetched = {i: values[i] for i in ids}
        changed = [v if i in fetched else v+231 for i, v in enumerate(values)]
        assert values != changed and len(fetched) == 11
        assert attention_read(values, ids, fixture) == attention_read(changed, ids, fixture)
        assert attention_read(fetched, ids, fixture) == attention_read(values, ids, fixture)
    def continuation(contribution):
        rows = (contribution, 0)
        kv = tuple((v, v) for v in rows)
        return kv, F(sum(v for _, v in kv), 2)
    assert continuation(1) == (((1, 1), (0, 0)), F(1, 2))
    assert continuation(0) == (((0, 0), (0, 0)), 0)
    print("  L47 continuation skips 594/595 suffix rows (99.83%). Selected-value mutations outside support agree.")
    print("  All seven GDN impulses survive. Bypassing L46 FFN changes cached K/V and the last readout.")


def wy_slabs():
    # Test prepared WY factors over the ring of 32-bit words. The reference
    # saves chunk input states; the slab path completes readout before overwrite.
    mask = 0xffffffff

    def emit(state, factors, start, stop):
        W, Q, G, K, U, decay = factors
        def combine(a, b, sign):
            return [tuple((x+sign*y) & mask for x, y in zip(rx, ry, strict=True))
                    for rx, ry in zip(a, b, strict=True)]
        corrected = combine([r[start:stop] for r in U], matmul(W, state), -1)
        output = combine(matmul(Q, state), matmul(G, corrected), 1)
        successor = combine(matmul(K, corrected), state, decay)
        return output, successor

    for seed in range(32):
        def matrix(m, n, offset):
            return [tuple(((i+2)*(j+5)+seed+offset)%13-6 for j in range(n)) for i in range(m)]
        chunks = []
        for t in range(seed%6):
            c = 1+(seed+t)%4
            chunks.append((matrix(c, 3, 1), matrix(c, 3, 2), matrix(c, c, 3),
                           matrix(3, c, 4), matrix(c, 7, 5+t), 2+t))
        initial = state = matrix(3, 7, 0)
        history = []
        for chunk in chunks:
            history.append(state)
            _, state = emit(state, chunk, 0, 7)
        expected = [row for s, chunk in zip(history, chunks) for row in emit(s, chunk, 0, 7)[0]]
        for start in range(0, 7, 3):
            stop = min(start+3, 7)
            slab = [row[start:stop] for row in initial]
            actual = []
            for chunk in chunks:
                output, slab = emit(slab, chunk, start, stop)
                actual.extend(output)
            assert actual == [row[start:stop] for row in expected]
            assert slab == [row[start:stop] for row in state]


def wy_resources():
    feasible = []
    for c, expected in zip((16, 32, 64, 128), (
            (2304, 9216, 21504, 3, 12), (6656, 10240, 21504, 3, 12),
            (21504, 12288, 21504, 3, 12), (75776, 16384, 75776, 0, 0))):
        prep = 4*(c*(c+1)+16*c+3*c)
        stream = 4*(128+c)*16
        lds = 512*ceildiv(max(21504, prep, stream), 512)
        blocks = 65536//lds
        assert (prep, stream, lds, blocks, blocks*4) == expected
        if blocks:
            feasible.append(c)
    assert feasible == [16, 32, 64] and lds-65536 == 10240 and 4*128*129 == 66048
    for length, expected, first in [(512, [2180608, 4339200, 8787456], F(134912)),
                                    (595, [2524017, 4977417, 9981705], F(2453400, 19))]:
        work, carries = [], []
        for c in feasible:
            chunks = [min(c, length-i) for i in range(0, length, c)]
            def fmas(n):
                lower = n*(n-1)//2
                return 128*(lower+3*(lower+n))+math.comb(n, 3)
            work.append(sum(map(fmas, chunks)))
            carries.append(len(chunks))
        assert work == expected
        breaks = [F(work[i+1]-work[i], carries[i]-carries[i+1]) for i in (0, 1)]
        assert breaks == [first, 556032] and carries == [ceildiv(length, c) for c in feasible]
        for price in [0, first-1, first, first+1, 556031, 556032, 556033, 10**7]:
            winner = min((w+price*n, c) for c, w, n in zip(feasible, work, carries))[1]
            assert winner == (16 if price <= first else 32 if price <= 556032 else 64)
    # Packed-dot negative controls for lossless operands and accumulation order.
    assert half_widen(rn(1+F(1, 2048))) == ONE
    acc = rn(2**24)
    assert fma(ONE, ONE, fma(ONE, ONE, acc)) == acc != add(acc, rn(2))
    lanes = [(rn(F(i-8, 4)), rn(F(3-i, 2))) for i in range(16)]
    scalar = packed = 0
    for i in range(0, len(lanes), 2):
        (a, b), (c, d) = lanes[i:i+2]
        assert all(half_widen(x) == x for x in (a, b, c, d))
        scalar = fma(c, d, fma(a, b, scalar))
        packed = rn(value(packed)+value(a)*value(b)+value(c)*value(d))
        assert scalar == packed
    print("  GDN_WY slabs match staged output/state. At C=128 LDS is 75,776 B, exceeding 64 KiB by 10,240 B.")
    print("  Optimal feasible chunks 16/32/64 cross at 134912 and 556032 for L=512 (first at 2453400/19 for L=595).")


def tile_checks():
    partitions = 0
    for width in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64):
        for m in range(632):
            covered = []
            for j in range(ceildiv(m, width)):
                tile = range(j*width, min(m, (j+1)*width))
                assert tile[0]//width == tile[-1]//width == j
                covered.extend(tile)
            assert covered == list(range(m))
            partitions += 1
    assert partitions == 7584
    counts = (0, 1, 32, 15, 12, 11, 7, 5, 4, 3, 2, 8, 16, 31, 33)
    for width in (16, 24):
        tiles = [(e, j) for e, m in enumerate(counts) for j in range(ceildiv(m, width))]
        directory = sorted(tiles, key=lambda ej: -bisect_left((1, 2, 4, 7, 11, 15, 31), counts[ej[0]]))
        assert directory != tiles
        slots = {}
        for e, j in directory:
            for i in range(j*width, min((j+1)*width, counts[e])):
                assert (e, i) not in slots
                slots[e, i] = rn((17*e+i)%29-14)
        expected = [rn((17*e+i)%29-14) for e, m in enumerate(counts) for i in range(m)]
        assert [slots[k] for k in sorted(slots)] == expected

    def tiled(m, p=1, u=0):
        n = ceildiv(m, 16)
        return p*(16*n-m)+u*n
    for p, u, v in ((1, 0, F(1, 2)), (2, 1, F(1)), (1, 32, F(1, 4))):
        for m in range(1, 633):
            assert (tiled(m, p, u) <= v*m) == (ceildiv(m, 16)*(16*p+u) <= m*(p+v))
    trace = (3, 8, 12, 16, 17, 32)
    cost = sum(map(tiled, trace))
    prices = []
    for s in range(1, max(trace)+2):
        prices.append(cost)
        assert cost == sum(F(m, 2) if m < s else tiled(m) for m in trace)
        cost += trace.count(s)*(F(s, 2)-tiled(s))
    assert [s for s, price in enumerate(prices, 1) if price == min(prices)] == [9, 10, 11, 12]
    assert min(prices) == F(49, 2) and sum(min(F(m, 2), tiled(m)) for m in trace) == 18

    balanced = [11]*194+[12]*318
    zipf = [min(595, 962//e)+(e in (3, 9)) for e in range(1, 513)]
    for degrees, small, padding in [(balanced, 5950, 2242), (zipf, 1837, 5858)]:
        routes = [[] for _ in range(595)]
        offset = 0
        for expert, degree in enumerate(degrees):
            for i in range(offset, offset+degree):
                routes[i%595].append(expert)
            offset += degree
        assert offset == 5950 and all(len(row) == len(set(row)) == 10 for row in routes)
        observed = Counter(e for row in routes for e in row)
        assert [observed[i] for i in range(512)] == degrees
        assert sum(observed[e] < 16 for row in routes for e in row) == small
        assert sum(tiled(m) for m in degrees) == padding
    p = F(10, 512)
    probability = sum(math.comb(594, j)*p**j*(1-p)**(594-j) for j in range(15))
    assert round(10**8*probability) == 80881417
    print("  7,584 tile partitions cover every route. Best MT16/GEMV split costs 49/2 versus 18 with free dispatch.")
    print("  Small routes: Zipf 1,837/5,950, balanced 5,950/5,950, independent uniform expectation 80.881417%.")


# Track 32 certificate data from PracticalFastMatmulAndMI50GEMM.
# Each stage stores base-three coefficient rows (low trit first), a binary
# gate list, and signed one-based output wires. Wire 1 is the newest wire.
CIRCUITS = {
    "square55": (
        (
            [265, 1939, 1, 2187, 1, 13141, 15331, 6561, 6313, 262, 6561, 22, 243, 481, 27, 729,
            729, 495, 13144, 1774, 3, 81, 427],
            [(-4, 7), (-1, 10), (1, 10), (1, -7), (1, -5), (1, -13), (2, 8), (5, -12), (1, -14),
            (1, -12), (1, -12), (-16, 19), (-1, 3)],
            [11, 4, 22, 15, 22, 8, 7, 14, 3, 12, 14, 10, 17, 5, 19, 16, 16, 13, 9, 1, 21, 18, 6],
        ),
        (
            [9747, 64, 6570, 81, 2920, 6804, 243, 729, 27, 13663, 2187, 9477, 2187, 10, 3, 3, 9,
            730, 9720, 55, 9828, 81, 550],
            [(1, 7), (2, 5), (9, 11), (1, -9), (7, 13), (-11, 14), (1, -5), (4, -11), (4, 10),
            (1, -3), (2, 18), (2, -17), (1, -16), (4, 18)],
            [5, 11, 14, 19, 4, 13, 18, 17, 20, 8, 16, 2, 16, 12, 22, 22, 21, 10, 3, 9, 1, 19, 7],
        ),
        (
            [905186422, 3745635617, 387836514, 3146804563, 10465667613, 33017290395, 87703080,
            14407983, 818188047],
            [(-5, -13), (1, 19), (-18, 1), (15, 1), (27, -15), (1, 19), (12, 1), (14, 4),
            (30, 1), (-19, -21), (1, 2), (9, 5), (-16, 7), (1, 3), (-29, 13), (1, -5), (35, 19),
            (1, -11), (27, 20), (1, 30), (40, 28), (1, 34), (43, -19), (24, 27), (1, -38),
            (1, -17), (43, -44), (1, 20)],
            [17, 11, 6, 15, 9, 3, 13, 7, 1],
        ),
    ),
    "strassen": (
        (
            [28, 36, 1, 27, 4, 11, 57],
            [(4, -2), (5, 4), (6, 3), (6, -4), (6, 5)],
            [3, 1, 9, 6, 4, -5, 2],
        ),
        (
            [28, 1, 57, 11, 27, 4, 36],
            [(4, -2), (5, 4), (6, 3), (6, -4), (6, 5)],
            [3, 9, 2, -5, 6, 4, 1],
        ),
        (
            [919, 90, 30, 259],
            [(7, -3), (8, -7), (8, 6), (8, 6), (9, 6), (9, 6), (6, 1), (6, 3)],
            [2, 5, 6, 1],
        ),
    ),
    "winograd": (
        (
            [1, 3, 76, 27, 36, 38, 19],
            [(2, 1), (1, -5), (6, -4), (6, -2)],
            [8, 7, 1, 5, 4, 3, 2],
        ),
        (
            [1, 9, 27, 52, 5, 34, 33],
            [(3, -4), (2, -1), (3, -5), (2, -5)],
            [8, 6, 5, 1, 4, 3, 2],
        ),
        (
            [4, 334, 1027, 1054],
            [(7, 2), (1, 2), (2, 5), (10, 9), (2, 9), (4, -9), (5, 9)],
            [4, 3, 2, 1],
        ),
    ),
    "ksCore": (
        (
            [27, 9, 3, 1, 21, 5, 33],
            [(3, -2), (4, -5), (3, -5)],
            [4, 5, 6, 7, 3, 2, 1],
        ),
        (
            [27, 9, 3, 1, 33, 21, 5],
            [(1, -3), (4, -3), (5, -6)],
            [4, 5, 6, 7, 3, 2, 1],
        ),
        (
            [108, 1305, 732, 487],
            [(4, 3), (6, 4), (1, -4), (1, 4), (10, 5), (12, -7)],
            [6, 3, 2, 1],
        ),
    ),
    "ksOrdinary": (
        (
            [30, 45, 48, 1, 3, 50, 9],
            [(3, 1), (3, -1), (6, 1), (5, -4)],
            [4, -1, -3, 8, 7, -2, 6],
        ),
        (
            [30, 45, 48, 1, 9, 3, 50],
            [(3, 1), (3, -1), (6, 1), (5, -4)],
            [4, -1, -3, 8, 6, 7, -2],
        ),
        (
            [108, 582, 1639, 184],
            [(5, 3), (8, -1), (8, -2), (9, 2), (8, 7), (7, 3), (7, -5)],
            [3, -2, -1, 4],
        ),
    ),
    "extraColumn": (
        (
            [1, 3, 76, 27, 36, 38, 19, 1, 3, 9, 27],
            [(4, -2), (2, -1), (5, -1), (5, 4)],
            [8, 7, 2, 5, 1, 3, 4, 8, 7, 6, 5],
        ),
        (
            [1, 27, 81, 142, 5, 88, 87, 9, 243, 9, 243],
            [(6, -5), (3, 1), (7, -4), (6, -2)],
            [10, 7, 6, -1, -4, 3, -2, 8, 5, 8, 5],
        ),
        (
            [4, 334, 8748, 1027, 1054, 78732],
            [(11, 6), (8, 1), (13, 12), (12, 2), (12, -4), (10, -1), (11, 5), (11, 10), (10, 9)],
            [7, 6, 2, 4, 3, 1],
        ),
    ),
    "extraRow": (
        (
            [1, 3, 27, 52, 11, 46, 45, 81, 243, 81, 243],
            [(6, -4), (4, 1), (7, -1), (7, -6)],
            [10, 9, 7, -2, -4, 3, -1, 6, 5, 6, 5],
        ),
        (
            [1, 9, 70, 27, 30, 32, 7, 1, 9, 3, 27],
            [(4, -3), (2, -1), (5, 3), (5, -2)],
            [8, 6, 1, 5, 2, 3, 4, 8, 6, 7, 5],
        ),
        (
            [4, 1027, 334, 1054, 8748, 78732],
            [(11, 6), (8, 1), (13, 12), (12, 2), (12, -4), (10, -1), (11, 5), (11, 10), (10, 9)],
            [7, 4, 6, 3, 2, 1],
        ),
    ),
    "extraInner": (
        (
            [1, 3, 220, 81, 108, 110, 55, 9, 9, 243, 243],
            [(6, -3), (3, -1), (7, -1), (6, 5)],
            [10, 9, 2, 6, 1, 3, 4, 8, 8, 5, 5],
        ),
        (
            [1, 9, 27, 52, 5, 34, 33, 81, 243, 81, 243],
            [(6, -5), (4, 1), (7, -5), (7, -2)],
            [10, 8, 7, -1, -4, 3, -2, 6, 5, 6, 5],
        ),
        (
            [2191, 6895, 20710, 60103],
            [(11, 6), (8, 1), (13, 12), (12, 6), (12, -4), (10, -1), (11, 7), (11, 5), (10, 3),
            (8, 6), (9, 4)],
            [4, 2, 3, 1],
        ),
    ),
    "hopcroftKerr": (
        (
            [4, 1, 36, 10, 55, 332, 81, 490, 27, 30, 396, 243, 99, 153, 249],
            [(6, 5), (5, -3), (5, 1), (4, -3), (10, -7), (11, 9), (11, -7), (12, 10), (12, 11),
            (11, 6), (11, -8)],
            [11, 17, 3, 6, 7, 2, 13, -8, 14, 4, 1, 12, -10, -9, -5],
        ),
        (
            [27, 55, 3, 4, 30, 11, 9, 38, 165, 108, 405, 243, 582, 408, 524],
            [(6, -3), (6, -3), (6, -2), (4, 2), (10, -8), (11, 10), (11, 9), (11, -4), (11, 10),
            (11, -10), (11, -8)],
            [14, 11, 16, 6, 5, -7, 15, 9, 10, 3, -2, 12, 4, 8, -1],
        ),
        (
            [4, 26327, 4962306, 213, 13131, 4265379, 5590, 1889577, 177876],
            [(15, -6), (16, -9), (17, 16), (17, -15), (18, 12), (18, -10), (19, -13), (20, 18),
            (19, -8), (19, -8), (19, -1), (20, -13), (21, 16), (20, -2), (21, 6), (19, 17),
            (20, 17), (20, 4), (15, 11), (15, 3), (15, 5)],
            [19, 7, 2, -3, 15, -4, 11, 1, 9],
        ),
    ),
    "search15": (
        (
            [243, 567, 27, 468, 171, 414, 9, 489, 30, 61, 7, 70, 163, 487, 1],
            [(6, -5), (5, -3), (5, -2), (4, 2), (10, -5), (11, -7), (11, -7), (12, 10),
            (12, -6), (12, -6), (12, -11)],
            [12, 1, 14, -2, 10, 8, 15, 5, 4, -9, 11, 3, 6, 7, 17],
        ),
        (
            [280, 10, 27, 243, 252, 253, 1, 324, 84, 138, 189, 3, 12, 199, 196],
            [(6, 4), (4, -3), (7, -1), (4, 3), (10, -2), (10, 9), (11, 8), (11, 8), (11, 5),
            (11, 10), (10, 9)],
            [3, 11, 14, 12, 4, 8, 17, 2, 5, 9, 10, 16, 6, 1, 7],
        ),
        (
            [4809231, 85311, 11333044, 738, 334620, 1758, 1297, 12224446, 1866],
            [(13, -6), (11, -10), (16, 1), (10, -3), (19, -5), (16, -3), (11, 3), (9, 3),
            (23, -7), (22, 18), (22, -8), (22, 3), (20, -6), (18, -13), (18, -1), (18, -8),
            (17, 13), (12, -2), (11, 6)],
            [3, 13, 1, 10, 5, -9, 8, 2, -14],
        ),
    ),
    "cyclicHK": (
        (
            [27, 55, 3, 4, 30, 11, 9, 38, 165, 108, 405, 243, 582, 408, 524],
            [(6, -3), (6, -3), (6, -2), (4, 2), (10, -8), (11, 10), (11, 9), (11, -4), (11, 10),
            (11, -10), (11, -8)],
            [14, 11, 16, 6, 5, -7, 15, 9, 10, 3, -2, 12, 4, 8, -1],
        ),
        (
            [64, 736, 330, 3, 33, 18, 8757, 747, 4563, 27, 486, 7533, 4374, 4617, 729],
            [(9, -6), (10, -9), (10, -6), (11, -9), (11, -7), (12, 7), (13, 6), (13, -9),
            (13, -1), (14, -7), (14, -12), (15, 14), (15, 11), (14, 8), (15, 3)],
            [9, 3, 6, 23, -12, -22, 2, -11, -7, 21, -19, 1, -17, 5, 18],
        ),
        (
            [2785, 4369662, 2185785, 9588295, 3333159, 5023782],
            [(10, -8), (6, 3), (17, -2), (16, -2), (18, 16), (17, -8), (17, -3), (18, 5),
            (18, 17), (16, -3), (16, -11), (17, 2), (17, 16), (16, 12), (15, 14), (13, 5),
            (13, 11), (13, 10), (10, 5), (7, 5)],
            [3, 4, 2, 5, 9, 1],
        ),
    ),
    "smirnov": (
        (
            [6561, 6642, 2920, 29, 5832, 324, 13176, 7290, 81, 4455, 17496, 342, 6570, 730,
            6563, 261, 348, 7047, 5834, 20, 1, 216, 6567],
            [(9, 3), (8, -5), (7, -1), (5, 3), (13, -5), (14, -11), (15, 13), (15, -5),
            (16, -9), (17, 6), (17, 11), (17, 16), (18, 13), (18, -15), (19, 18), (20, 16),
            (20, -17), (20, 19), (21, 19), (21, 20)],
            [21, 5, 11, -15, -3, 6, -8, 2, 25, 7, -1, 18, 10, 20, -16, -19, -13, -4, -17, -14,
            29, -9, -12],
        ),
        (
            [785, 2241, 243, 12, 6, 2187, 1, 1, 4461, 192, 27, 4698, 7290, 496, 6562, 9396, 648,
            3645, 492, 6561, 6585, 3, 27],
            [(5, -2), (9, 8), (6, 2), (12, -6), (13, -8), (14, 6), (14, -6), (15, -12),
            (16, 12), (16, 5), (16, -12), (17, 8), (18, 5), (18, 17), (17, -16), (18, 16),
            (17, -14), (18, -16)],
            [-7, -8, 22, 17, -26, 20, 27, 27, -12, 6, 24, 16, 3, 9, 13, 2, -5, -4, -10, 19, 1,
            26, 24],
        ),
        (
            [63934478066, 430644780, 10072932804, 129141871, 20920713210, 19772984142, 120286,
            144426, 3880586718],
            [(19, -5), (22, 1), (17, -4), (7, 6), (27, -8), (28, -18), (29, -23), (29, -1),
            (30, -21), (29, -6), (29, 25), (29, -4), (30, -11), (31, 11), (30, -17), (31, 10),
            (30, 8), (29, -15), (30, 25), (30, -15), (30, -6), (30, -2), (31, -22), (31, 14),
            (30, 13), (26, 4), (25, -23), (17, 11), (16, 10), (12, 6), (10, 8)],
            [-6, 3, 5, 7, 18, 2, 16, 4, 1],
        ),
    ),
    "rect20": (
        (
            [5, 405, 18, 96, 582, 82, 432, 15, 29, 81, 87, 434, 108, 2, 243, 8, 455, 628, 15,
            194],
            [(5, -2), (7, -4), (6, -2), (5, -4), (9, -8), (6, -3), (6, -5), (13, -12), (14, 13),
            (15, 11), (13, -7), (14, 13), (13, 6), (12, -8), (13, 11)],
            [-8, -12, -19, 13, -10, 6, 5, -11, -14, 17, -15, -1, 4, -21, 16, -7, -2, -3, -11, 9],
        ),
        (
            [1, 246, 6643, 354458, 354294, 59832, 7, 59049, 59340, 2405, 298890, 118590, 27,
            59796, 400709, 59778, 98415, 39854, 82, 19926],
            [(12, 8), (7, 3), (13, 9), (10, 6), (16, 1), (7, 3), (18, -17), (17, -2), (18, -7),
            (18, -2), (19, -9), (20, -16), (17, -11), (17, -9), (18, 14), (18, -17), (17, -3),
            (18, 17), (19, 6), (19, 8)],
            [32, 18, 6, -3, -21, -10, 14, 22, 11, -1, 2, -15, 29, -12, -4, 19, -5, -16, 20, 17],
        ),
        (
            [774840998, 172367678, 30294324, 803677113, 3233287181, 2453664563, 2493429,
            775392237],
            [(20, -3), (18, 3), (18, -1), (17, 3), (24, 22), (24, -12), (25, 7), (22, -2),
            (23, -19), (22, -6), (23, -15), (23, -4), (23, 20), (23, 18), (23, -22), (24, 19),
            (23, 6), (23, -17), (20, 14), (20, -2), (19, 12), (19, -2), (20, 10), (20, 17),
            (15, 9), (14, 11), (13, 6)],
            [-9, 3, 11, -1, 6, -4, -2, 5],
        ),
    ),
    "rect26": (
        (
            [729, 2916, 243, 810, 4698, 324, 4401, 4401, 27, 27, 756, 4725, 1467, 36, 2910, 561,
            1236, 21, 489, 163, 1, 730, 244, 10, 2893, 4],
            [(7, -3), (6, -2), (8, -2), (7, 6), (12, -8), (13, 12), (14, 12), (15, 10),
            (16, 10), (16, -15), (16, -12), (17, 16), (17, 14), (18, 11), (18, 16), (19, 14),
            (18, -14), (19, 18), (19, -15), (19, -18), (19, 17), (19, 6), (18, 3)],
            [25, 6, 26, 9, -5, 20, 22, 22, 28, 28, 11, 3, 13, 12, -2, -10, 7, 14, 23, 19, 31,
            15, 16, 17, 1, 18],
        ),
        (
            [25342983, 34012224, 163, 4401, 4782969, 9570313, 14351094, 12227520, 1069443,
            12269559, 24984288, 4785156, 413343, 39855, 4377, 46416, 45927, 4617, 51600, 64,
            119565, 122499, 5104, 122475, 3, 5103],
            [(4, 2), (16, -8), (13, -1), (18, -12), (17, -13), (15, -14), (14, -4), (8, -7),
            (17, 10), (17, 2), (13, -10), (27, -3), (28, -24), (29, -26), (30, 9), (29, -21),
            (30, 3), (29, 12), (29, -27), (29, -4), (29, 21), (29, -25), (30, -29), (29, -19),
            (30, -21), (31, -30), (31, -17), (24, 17), (24, -2), (23, 19), (24, 13)],
            [3, -24, 19, 27, 33, 20, 11, 4, 10, 2, 22, 23, 6, -29, 28, 25, 9, 13, 1, 15, -12,
            -8, 17, -7, 46, 26],
        ),
        (
            [1726377598584, 282571641342, 1321501031226, 481187125640, 251040, 239423448,
            58113074025, 250967],
            [(22, -15), (19, -17), (14, 2), (23, 2), (6, -2), (30, -2), (24, 19), (24, 16),
            (11, -4), (35, -14), (36, -33), (35, -6), (36, -16), (36, -18), (36, -1), (36, -4),
            (37, -20), (36, -10), (33, 3), (33, 18), (31, -3), (32, -29), (32, -2), (30, -29),
            (30, -16), (26, 19), (27, 2), (27, 24), (26, -23), (25, -23), (23, 1), (23, 22),
            (22, 5), (21, 12), (20, 18), (16, 4), (14, 8), (14, 3), (13, 5)],
            [-1, 9, 13, -4, 21, -3, -2, -7],
        ),
    ),
    "rect29": (
        (
            [10, 3132, 14580, 731, 21, 7776, 11361, 2274, 108, 2349, 4782, 738, 2301, 13131,
            1459, 2403, 15309, 13365, 2193, 3032, 2205, 243, 567, 729, 7830, 18, 54, 2187, 2673],
            [(8, -2), (7, 6), (11, -5), (8, -3), (8, -5), (12, -6), (10, -3), (10, -3),
            (10, -7), (9, -8), (19, 17), (19, -18), (19, -14), (20, 16), (20, -7), (20, -17),
            (21, -20), (21, -19), (21, 19), (22, 11), (22, -21), (19, 12), (17, -16)],
            [13, 4, -5, -21, 12, 16, -1, 20, 22, -8, 17, 10, -14, 18, 21, 15, 3, 19, -23, -2,
            -11, 27, 7, 26, -9, -30, -29, 25, -6],
        ),
        (
            [1, 3, 78732, 27, 162, 157518, 249318, 484904, 972, 2436, 483327, 78734, 1982,
            72171, 3, 1947, 19683, 393687, 648, 73, 39447, 258066, 2187, 78750, 54, 13285, 1983,
            40095, 24057],
            [(3, 2), (11, 10), (9, 8), (7, -5), (16, -3), (10, 6), (17, -4), (4, -2), (20, -8),
            (21, -13), (21, -15), (21, -11), (21, -13), (22, 13), (22, -5), (23, -11),
            (24, -19), (25, 24), (25, -8), (25, -4), (26, -23), (26, -24), (25, -10), (24, -20),
            (24, 19), (24, 19), (24, 22), (20, -8)],
            [40, 39, 28, 37, -36, -15, 5, 1, 26, 10, 21, -20, -2, -25, 39, 22, 31, -6, -11, 24,
            12, 4, 33, -17, -37, -14, 3, 8, -7],
        ),
        (
            [847288609606, 15255102662292, 7822795229227, 45795601818369, 35628365935737,
            61067570742855, 36182376098028, 324270949788, 850820389200, 15251309767794,
            7813926889380, 45764217450504],
            [(14, 2), (28, -25), (23, -2), (23, 10), (12, 3), (6, 2), (35, -31), (35, 5),
            (35, -21), (27, -18), (27, -21), (24, -12), (24, 8), (19, -15), (17, -9), (4, 3),
            (42, -1), (43, -4), (43, 33), (42, -26), (42, -6), (42, 31), (41, -12), (42, 39),
            (40, -15), (38, -18), (37, 35), (35, -25), (35, 33), (34, -29), (34, -22), (35, 25),
            (31, 18), (31, -28), (30, 6), (29, 26), (29, 18), (29, 24), (28, 21), (23, 20),
            (20, 18), (20, 6), (19, 3), (19, 13), (18, 8), (18, 5), (17, 14), (9, 6)],
            [17, 4, 1, -6, 3, 15, -2, 14, 5, -23, -11, 33],
        ),
    ),
    "rect30": (
        (
            [9, 3132, 14580, 731, 21, 7776, 11361, 2274, 108, 2349, 4782, 738, 2301, 13131,
            1459, 2403, 15309, 13365, 2193, 3032, 2205, 243, 567, 729, 7830, 18, 54, 2187, 2673,
            1],
            [(8, -2), (7, 6), (11, -5), (8, -3), (8, -5), (12, -6), (10, -3), (10, -3),
            (10, -7), (9, -8), (18, -17), (18, -13), (19, 15), (19, -6), (19, -16), (20, -19),
            (20, -18), (20, 18), (21, 10), (21, -20), (18, 11), (16, -15)],
            [29, 4, -5, -20, 12, 15, -1, 19, 21, -8, 16, 10, -13, 17, 20, 14, 3, 18, -22, -2,
            -11, 26, 7, 25, -9, -29, -28, 24, -6, 31],
        ),
        (
            [1, 3, 78732, 27, 162, 157518, 249318, 484904, 972, 2436, 483327, 78734, 1982,
            72171, 3, 1947, 19683, 393687, 648, 73, 39447, 258066, 2187, 78750, 54, 13285, 1983,
            40095, 24057, 1],
            [(3, 2), (11, 10), (9, 8), (7, -5), (16, -3), (10, 6), (17, -4), (4, -2), (20, -8),
            (21, -13), (21, -15), (21, -11), (21, -13), (22, 13), (22, -5), (23, -11),
            (24, -19), (25, 24), (25, -8), (25, -4), (26, -23), (26, -24), (25, -10), (24, -20),
            (24, 19), (24, 19), (24, 22), (20, -8)],
            [40, 39, 28, 37, -36, -15, 5, 1, 26, 10, 21, -20, -2, -25, 39, 22, 31, -6, -11, 24,
            12, 4, 33, -17, -37, -14, 3, 8, -7, 40],
        ),
        (
            [69477665974489, 15255102662292, 76453172594110, 45795601818369, 35628365935737,
            61067570742855, 36182376098028, 324270949788, 850820389200, 15251309767794,
            7813926889380, 45764217450504],
            [(15, 3), (29, -26), (24, -2), (24, 11), (13, 3), (7, 2), (36, -32), (36, 5),
            (36, -22), (28, -19), (28, -22), (25, -13), (25, 8), (20, -16), (18, -9), (16, 9),
            (5, 4), (44, -1), (45, -5), (45, 35), (44, -28), (44, -7), (44, 33), (43, -13),
            (44, 41), (42, -16), (40, -19), (39, 37), (37, -26), (37, 35), (36, -30), (36, -23),
            (37, 17), (32, 19), (32, -29), (31, 6), (29, 17), (29, 24), (29, 28), (24, 21),
            (23, 20), (20, 18), (20, 4), (19, 3), (19, 13), (18, 9), (18, 5), (17, 14), (9, 6)],
            [17, 4, 1, -6, 3, 15, -2, 14, 5, -23, -12, 33],
        ),
    ),
}


# Shape, product count, binary additions by stage, and maximum absolute row sums.
PROFILES = {
    "strassen":     ((2, 2, 2), 7, (5, 5, 8), (2, 2, 4)),
    "winograd":     ((2, 2, 2), 7, (4, 4, 7), (4, 4, 4)),
    "ksCore":       ((2, 2, 2), 7, (3, 3, 6), (2, 2, 4)),
    "ksOrdinary":   ((2, 2, 2), 7, (4, 4, 7), (4, 4, 4)),
    "extraColumn":  ((2, 2, 3), 11, (4, 4, 9), (4, 4, 4)),
    "extraRow":     ((3, 2, 2), 11, (4, 4, 9), (4, 4, 4)),
    "extraInner":   ((2, 3, 2), 11, (4, 4, 11), (4, 4, 5)),
    "hopcroftKerr": ((3, 2, 3), 15, (11, 11, 21), (4, 4, 4)),
    "search15":     ((3, 2, 3), 15, (11, 11, 19), (4, 4, 8)),
    "cyclicHK":     ((2, 3, 3), 15, (11, 15, 20), (4, 3, 6)),
    "square55":     ((3, 3, 3), 23, (13, 14, 28), (8, 6, 11)),
    "smirnov":      ((3, 3, 3), 23, (20, 18, 31), (4, 4, 7)),
    "rect20":       ((2, 3, 4), 20, (15, 20, 27), (6, 5, 7)),
    "rect26":       ((2, 4, 4), 26, (23, 31, 39), (6, 7, 12)),
    "rect29":       ((3, 3, 4), 29, (23, 28, 48), (6, 9, 12)),
    "rect30":       ((3, 3, 4), 30, (22, 28, 49), (6, 9, 12)),
}
BASIS = [(1, 0, 0, 0), (0, 1, -1, 1), (0, 0, -1, 1), (0, 1, 0, 1)]
INVERSE = [(1, 0, 0, 0), (0, 1, -1, 0), (0, -1, 0, 1), (0, -1, 1, 1)]


def identity(n):
    return [tuple(int(i == j) for j in range(n)) for i in range(n)]


def expand_stage(stage, width, height):
    packed_rows, gates, outputs = stage
    assert len(packed_rows) == len(outputs) == height
    bank = identity(width)

    def read(index):
        assert 0 < abs(index) <= len(bank)
        row = bank[-abs(index)]
        return row if index > 0 else tuple(-c for c in row)
    for a, b in gates:
        bank.append(tuple(x+y for x, y in zip(read(a), read(b))))
    rows = [read(i) for i in outputs]
    for word, actual in zip(packed_rows, rows):
        expected = []
        for _ in range(width):
            word, digit = divmod(word, 3)
            expected.append((0, 1, -1)[digit])
        assert word == 0 and tuple(expected) == actual
    return rows


def norms(forms):
    return tuple(max(sum(map(abs, row)) for row in side) for side in forms)


def check_brent(shape, forms):
    """Expand the full integer tensor and compare to every schoolbook coefficient."""
    m, k, n = shape
    left, right, decoder = forms
    r = len(left)
    assert r == len(right) and len(decoder) == m*n
    for rows, width in zip(forms, (m*k, k*n, r)):
        assert all(len(row) == width for row in rows)
    tensor = [[[0]*(m*n) for _ in range(k*n)] for _ in range(m*k)]
    for u, v, w in zip(left, right, zip(*decoder), strict=True):
        supports = [[(i, c) for i, c in enumerate(row) if c] for row in (u, v, w)]
        for (i, a), (j, b), (z, c) in product(*supports):
            tensor[i][j][z] += a*b*c
    for i, j, h, l in product(range(m), range(k), range(k), range(n)):
        expected = [0]*(m*n)
        expected[i*n+l] = int(j == h)
        assert tensor[i*k+j][h*n+l] == expected


def kron_row(a, b, outer_cols, inner_cols):
    # Matrix block coordinates map (outer row, inner row, outer col, inner col).
    return tuple(a[i*outer_cols+j]*b[h*inner_cols+l]
                 for i in range(len(a)//outer_cols) for h in range(len(b)//inner_cols)
                 for j in range(outer_cols) for l in range(inner_cols))


def strassen_extra_column(st):
    u, v, w = st
    right = [(r[0], r[1], 0, r[2], r[3], 0) for r in v]
    atoms = [(r[0], r[1], 0, r[2], r[3], 0) for r in zip(*w)]
    left = list(u)
    for i, j in product(range(2), repeat=2):
        left.append(identity(4)[i*2+j])
        right.append(identity(6)[j*3+2])
        atoms.append(identity(6)[i*3+2])
    return left, right, list(zip(*atoms))


def certificate_checks():
    tables = {}
    assert CIRCUITS.keys() == PROFILES.keys()
    for name, (shape, r, counts, growth) in PROFILES.items():
        m, k, n = shape
        stages = CIRCUITS[name]
        forms = tuple(expand_stage(stage, width, height) for stage, width, height
                      in zip(stages, (m*k, k*n, r), (r, r, m*n)))
        assert tuple(len(gates) for _, gates, _ in stages) == counts
        assert norms(forms) == growth
        tables[name] = forms
        if name != "ksCore":
            check_brent(shape, forms)

    core = tables["ksCore"]
    assert matmul(BASIS, INVERSE) == matmul(INVERSE, BASIS) == identity(4)
    conjugated = matmul(core[0], BASIS), matmul(core[1], BASIS), matmul(INVERSE, core[2])
    assert conjugated == tables["ksOrdinary"]
    check_brent((2, 2, 2), conjugated)
    for level in range(1, 6):
        slots = len(BASIS)**level
        products = len(core[1])**level
        assert F(slots, 4**level) == 1 and F(products, slots) == F(7, 4)**level
    stored_q4 = [dot(BASIS[1], x) for x in product((-8, 7), repeat=4)]
    assert (min(stored_q4), max(stored_q4)) == (-23, 22)
    for x in product((-1, 0, 1), repeat=4):
        a, b, c, d = x
        c = d-c
        d = b+d
        b = b+c
        assert (a, b, c, d) == tuple(dot(row, x) for row in BASIS)
        c = b-c
        b = d-b
        d = d-c
        assert (a, c, b, d) == x
    core_adds = win_adds = 0
    for t in range(1, 6):
        core_adds = 7*core_adds+12*4**(t-1)
        win_adds = 7*win_adds+15*4**(t-1)
        assert core_adds == 4*(7**t-4**t) and win_adds == 5*(7**t-4**t)
        fibers = t*4**(t-1)
        if t == 4:
            assert core_adds+(6+F(3, 2))*fibers == 10500 < win_adds == 10725
        if t == 5:
            assert core_adds+9*fibers < win_adds
    ext = strassen_extra_column(tables["strassen"])
    check_brent((2, 2, 3), ext)
    assert norms(ext) == (2, 2, 4) and len(ext[0]) == 11
    assert tuple(sum(sum(c != 0 for c in row)-1 for row in stage) for stage in ext) == (5, 5, 10)
    hk = tables["hopcroftKerr"]
    cyclic = tables["cyclicHK"]
    for u, v, w, uc, vc, wc in zip(*hk[:2], zip(*hk[2]), *cyclic[:2], zip(*cyclic[2])):
        assert uc == v and vc == tuple(w[i*3+j] for j in range(3) for i in range(3))
        assert wc == tuple(u[i*2+j] for j in range(2) for i in range(3))
    u, v, w = tables["rect29"]
    us, vs, ws = tables["rect30"]
    assert us[1:-1] == u[1:] and us[-1] == (u[0][0],)+(0,)*8
    assert tuple(a+b for a, b in zip(us[0], us[-1])) == u[0]
    assert vs == v+[v[0]] and ws == [row+(row[0],) for row in w]
    for inside, growth, adds in [("strassen", (8, 8, 16), 442), ("winograd", (16, 16, 16), 397)]:
        inner = tables[inside]
        forms = []
        for A, B, cols in zip((hk[0], hk[1], zip(*hk[2])),
                              (inner[0], inner[1], zip(*inner[2])), (2, 3, 3)):
            forms.append([kron_row(a, b, cols, 2) for a, b in product(A, B)])
        forms[2] = list(zip(*forms[2]))
        assert len(forms[0]) == 105 and norms(forms) == growth
        check_brent((6, 4, 6), forms)
        assert 4*sum(PROFILES["hopcroftKerr"][2])+15*sum(PROFILES[inside][2]) == adds
    for name, saving in [("rect26", F(3, 16)), ("rect29", F(7, 36)), ("rect20", F(1, 6))]:
        shape, r, *_ = PROFILES[name]
        assert 1-F(r, math.prod(shape)) == saving
    assert 1-F(105, 144) == F(13, 48)
    print("  Strassen/Winograd/KS 7/8. KS core 3+3+6 adds, invertible 1.00x weight slots at equal width.")
    print("  Rank 11 in three orientations. HK/search 15/18 with 43/41 adds. Cyclic 15/18.")
    print("  Square 23/27: 55-add circuit and Smirnov norms (4,4,7). Rectangular 20/24, 26/32, 29/36, 30/36.")
    print("  Product savings 18.75% at 26/32, 19.44% at 29/36 and 27.08% at Kronecker 105/144.")
    return tables


def quadrants(matrix):
    h, w = len(matrix)//2, len(matrix[0])//2
    assert 2*h == len(matrix) and 2*w == len(matrix[0])
    return [[row[j:j+w] for row in matrix[i:i+h]] for i, j in product((0, h), (0, w))]


def combine_blocks(form, blocks, narrow):
    live = [(c, block) for c, block in zip(form, blocks, strict=True) if c]
    matrix = []
    for i in range(len(blocks[0])):
        row = []
        for j in range(len(blocks[0][0])):
            acc = 0
            for c, block in live:
                acc = checked_i32(acc+c*block[i][j])
            if narrow:
                assert -128 <= acc <= 127
            row.append(acc)
        matrix.append(tuple(row))
    return matrix


def strassen_dot4(A, B, levels, forms, carry=False):
    """Execute integer block Strassen down to packed signed dot4 leaves."""
    u, v, w = forms
    issued = 0

    def run(left, right, level, split_leaf=False):
        nonlocal issued
        if level == 0:
            result = []
            for x in left:
                row = []
                for y in zip(*right):
                    if split_leaf:
                        q, r = zip(*(divmod(z, 2) for z in x))
                        total = checked_i32(2*byte_dot(q, y)+byte_dot(r, y))
                        issued += 2*len(y)//4
                    else:
                        total = byte_dot(x, y)
                        issued += len(y)//4
                    row.append(total)
                result.append(tuple(row))
            return result
        a, b = quadrants(left), quadrants(right)
        products = []
        for lform, rform in zip(u, v):
            split = carry and sum(map(abs, lform)) > 1
            assert not split or level == 1
            products.append(run(combine_blocks(lform, a, not split),
                                combine_blocks(rform, b, True), level-1, split))
        c00, c01, c10, c11 = [combine_blocks(form, products, False) for form in w]
        return [x+y for x, y in zip(c00+c10, c01+c11)]
    result = run(A, B, levels)
    return result, issued


def integer_checks(tables):
    st = tables["strassen"]
    for encoder in st[:2]:
        signs = [(row.count(1), row.count(-1)) for row in encoder]
        paths = [(1, 0)]
        for depth in range(1, 6):
            paths = [(p*a+q*b, p*b+q*a) for (p, q), (a, b) in product(paths, signs)]
            if depth >= 3:
                extrema = min(-8*p-7*q for p, q in paths), max(7*p+8*q for p, q in paths)
                assert extrema == {3: (-64, 60), 4: (-128, 120), 5: (-256, 240)}[depth]
    for K in (2560, 10240):
        leaf = (K//8)*64**2
        assert leaf < 2**31 and 4**3*leaf < 2**31  # All decoder prefixes too.
    win = tables["winograd"]
    assert max(sum(map(abs, u))*sum(map(abs, v)) for u, v in zip(*win[:2])) == 9
    assert norms(win)[0]*norms(win)[1] == 16
    for seed in range(4):
        a = [tuple((i*j+5*j+7*i+seed)%16-8 for j in range(64)) for i in range(8)]
        b = [tuple((i*j+3*j+11*i-seed)%16-8 for j in range(8)) for i in range(64)]
        c, issue = strassen_dot4(a, b, 3, st)
        assert c == matmul(a, b) and issue == 2*343
        assert F(issue, 8*8*64//4) == F(343, 512)
    for limit, leaves in [(63, 7), (127, 12)]:
        for seed in range(4):
            alphabet = (-limit, -limit+1, 1, limit)
            a = [tuple(alphabet[(j+seed+i*(j%3))%4] for j in range(32)) for i in range(2)]
            b = [tuple((j*3+i*i+seed)%16-8 for j in range(2)) for i in range(32)]
            c, issue = strassen_dot4(a, b, 1, st, carry=(limit == 127))
            assert c == matmul(a, b) and issue == leaves*(16//4)
    for z in range(-254, 255):
        q, r = divmod(z, 2)
        assert -128 <= q <= 127 and r in (0, 1) and 2*q+r == z
        for b in range(-16, 17):
            assert 2*q*b+r*b == z*b
    assert norms(st)[0]*63 == 126 and norms(st)[1]*8 == 16 and norms(st)[0]*127 == 254
    assert (2**31-1)//96**2 == 233016 and 4**3*1280*96**2 == 754974720 < 2**31
    twice_e2m1 = (0, 1, 2, 3, 4, 6, 8, 12)
    a = [(-1)**i*twice_e2m1[i%8] for i in range(32)]
    b = [(-1)**(i//3)*twice_e2m1[(7*i+3)%8] for i in range(32)]
    for ea, eb in product((-3, 0, 3), repeat=2):
        sa, sb = F(2)**ea/2, F(2)**eb/2
        assert dot([x*sa for x in a], [y*sb for y in b]) == sa*sb*byte_dot(a, b)
    print("  Signed-nibble Strassen matches schoolbook at 343/512 leaf dots (33.0% fewer). All integer wires fit.")
    print("  Q7 x Q4 needs 7 leaf dots. Symmetric Q8 uses 12 with the signed quotient and one-bit carry.")


def rank(matrix):
    """Gaussian elimination over Q, including rectangular and zero slices."""
    a = [list(map(F, row)) for row in matrix]
    r = 0
    for col in range(len(a[0])):
        pivot = next((i for i in range(r, len(a)) if a[i][col]), None)
        if pivot is None:
            continue
        a[r], a[pivot] = a[pivot], a[r]
        for i in range(r+1, len(a)):
            coefficient = a[i][col]/a[r][col]
            if coefficient:
                a[i] = [x-coefficient*y for x, y in zip(a[i], a[r])]
        r += 1
    return r


def as_matrix(row, width):
    return [tuple(row[i:i+width]) for i in range(0, len(row), width)]


def rank_barriers(tables):
    for m, k, n in ((2, 2, 2), (3, 2, 3), (2, 4, 4), (1, 3, 4)):
        left, right, out = [], [], []
        for i, j, l in product(range(m), range(k), range(n)):
            left.append(identity(m*k)[i*k+j])
            right.append(identity(k*n)[j*n+l])
            out.append(identity(m*n)[i*n+l])
        forms = left, right, list(zip(*out))
        check_brent((m, k, n), forms)
        assert norms(forms)[0] == 1
        lower = 0
        for x, unit in enumerate(identity(m*k)):
            # A = E_ij. Restrict B to its j-th row and observe the i-th
            # output row. Each product owned by x contributes rank at most one.
            i, j = divmod(x, k)
            owners = [p for p, form in enumerate(left) if form[x]]
            restriction = [matmul(as_matrix(unit, k), as_matrix(b, n))[i]
                           for b in identity(k*n)[j*n:(j+1)*n]]
            needed = rank(restriction)
            assert restriction == identity(n) and needed == n == len(owners)
            for p in owners:
                outer = [[v*w for w in out[p][i*n:(i+1)*n]] for v in right[p][j*n:(j+1)*n]]
                assert rank(outer) == 1
            lower += needed
        assert lower == m*k*n == len(left)
    assert all(norms(f)[0] > 1 for f in tables.values())
    slice_ranks, map_ranks = [], []
    for column in zip(*INVERSE):
        D = as_matrix(column, 2)
        slice_ranks.append(rank(D))
        action = [sum(matmul(as_matrix(unit, 2), D), ()) for unit in identity(4)]
        map_ranks.append(rank(action))
    assert slice_ranks == [1, 2, 1, 1] and map_ranks == [2, 4, 2, 2]
    assert sum(map_ranks) == 10 > len(tables["ksCore"][1])
    # With M=1, probing each basis query flattens weights into independent
    # coordinates. With one fixed dense query each individual raw word matters.
    k, n = 3, 4
    flatten = []
    dense = [(1, -3, 2)]
    weights = as_matrix(range(k*n), n)
    for i, unit in enumerate(identity(k*n)):
        bump = as_matrix(unit, n)
        flatten.append(sum(matmul(identity(k), bump), ()))
        changed = [tuple(x+dx for x, dx in zip(row, delta)) for row, delta in zip(weights, bump)]
        before, after = matmul(dense, weights)[0], matmul(dense, changed)[0]
        assert [y-x for x, y in zip(before, after)] == [
            dense[0][i//n] if j == i%n else 0 for j in range(n)]
        assert after != before
    assert rank(flatten) == k*n
    sums = tuple(map(sum, zip(*weights)))
    layout = [sums, *weights[1:]]
    decoded = [tuple(s-sum(col) for s, col in zip(sums, zip(*layout[1:]))), *layout[1:]]
    assert decoded == weights and matmul([(1,)*k], weights)[0] == layout[0]
    for constant, boundary in ((10**6, 10**8), (10**12, 10**16)):
        assert constant**4 == boundary**3
        for size in (boundary-1, boundary, boundary+1):
            assert (constant**4 * size**9 < size**12) == (size > boundary)
    print("  One-sparse left slices need mkn products. KS basis slices require at least 10 with zero online weight adds.")
    print("  M=1 dense decode observes every raw weight. At omega=9/4 the strict crossovers are n>10^8 and n>10^16.")


def padded_issues(name, M, K, N, d):
    (m, k, n), r, (a, b, c), _ = PROFILES[name]
    p, q, s = ceildiv(M, m), ceildiv(K, k), ceildiv(N, n)
    return r*p*s*ceildiv(q, d)+a*p*q+b*q*s+c*p*s


def cost_checks():
    issue_rate, bandwidth = 5878400000000, 806700000000
    for name, extra, f32 in (("strassen", 0, 18), ("winograd", 0, 15), ("ksCore", 0, 12),
                             ("ksCore", 6, 18), ("hopcroftKerr", 0, F(43, 3)),
                             ("search15", 0, F(41, 3))):
        shape, r, counts, _ = PROFILES[name]
        volume, gates = math.prod(shape), sum(counts)+extra
        for d in (1, 4):
            threshold = F(gates*d, volume-r)
            assert threshold == f32*d
            sides = list(range(d, 129, d))
            wins = [t for t in sides if r*t**3//d+gates*t*t < volume*t**3//d]
            assert wins == [t for t in sides if t > threshold]
            if name in ("hopcroftKerr", "search15") and d == 4:
                assert wins[0] == (60 if name == "hopcroftKerr" else 56)
            for extra_bytes in (0, 4*shape[0]*shape[2]):
                b0 = 4*sum(shape[i]*shape[(i+1)%3] for i in range(3))
                b1 = b0+extra_bytes
                cold_threshold = max(threshold, F(d*issue_rate*b1, bandwidth*volume))
                for t in (cold_threshold-1, cold_threshold, cold_threshold+1):
                    base_time = max(F(volume, d)*t**3/issue_rate, b0*t**2/bandwidth)
                    fast_time = max((F(r, d)*t**3+gates*t*t)/issue_rate, b1*t*t/bandwidth)
                    assert (fast_time < base_time) == (t > cold_threshold)
    for n, ticks in ((64, (6093, 4459)), (128, (10155, 8919))):
        traffic = 4*(64*64+64*n+64*n)
        mem_ns, ops_ns = F(traffic*10**9, bandwidth), F(64*64*n*10**9, issue_rate)
        assert mem_ns > ops_ns and (round(100*mem_ns), round(100*ops_ns)) == ticks

    shapes = ((2560, 2560, 1), (2560, 512, 1), (10240, 320, 1),
              (320, 10240, 1), (2560, 2560, 4))
    for M, expected in [(595, [81539, 81940, 82075, 82752, 88996]),
                        (512, [81489, 81889, 82024, 82700, 88984]),
                        (2048, [81028, 81428, 81563, 82237, 88252])]:
        ratios = []
        for K, N, d in shapes:
            fast = padded_issues("rect29" if d == 1 else "strassen", M, K, N, d)
            base = M*N*ceildiv(K, d)
            ratios.append(round(100000*F(fast, base)))
        assert ratios == expected
    macs = 105*ceildiv(595, 6)*ceildiv(2560, 4)*ceildiv(2560, 6)
    assert round(100000*(1-F(macs, 595*2560**2))) == 26413

    # First win and first M after the last loss in the finite 1..2048 scan.
    # Both methods traverse A,B,C once cold. The integer column charges byte
    # Q7, packed Q4 and int32 output. Metadata, unpack and spills are excluded.
    crossings = [(15, 20, 30, 30), (15, 20, 32, 32), (15, 20, 33, 33),
                 (15, 23, 33, 33), (42, 50, 42, 50)]
    for (K, N, d), expected in zip(shapes, crossings):
        issue_wins, cold_wins = [], []
        for M in range(1, 2049):
            fast = padded_issues("rect29" if d == 1 else "strassen", M, K, N, d)
            base = M*N*ceildiv(K, d)
            traffic = 4*(M*K+K*N+M*N) if d == 1 else M*K+K*N//2+4*M*N
            memory_time = F(traffic, bandwidth)
            base_time = max(F(base, issue_rate), memory_time)
            fast_time = max(F(fast, issue_rate), memory_time)
            assert (fast_time < base_time) == (fast < base and base*bandwidth > traffic*issue_rate)
            issue_wins.append(fast < base)
            cold_wins.append(fast_time < base_time)
        def limits(wins):
            return wins.index(True)+1, max(i+2 for i, win in enumerate(wins) if not win)
        assert limits(issue_wins)+limits(cold_wins) == expected
    print("  M=595 padded issue ratios: dense 0.81539, router 0.81940, HC-down/up 0.82075/0.82752, dot4 0.88996.")
    print("  With equal compulsory F32 traffic, first cold wins at M=30 dense, 32 router, 33 HC-down/up.")


def winograd(a, b, plus, minus, times):
    s1 = plus(a[2], a[3])
    s2 = minus(s1, a[0])
    s3, s4 = minus(a[0], a[2]), minus(a[1], s2)
    t1 = minus(b[1], b[0])
    t2 = minus(b[3], t1)
    t3, t4 = minus(b[3], b[1]), minus(t2, b[2])
    p1, p2, p3, p4 = times(a[0], b[0]), times(a[1], b[2]), times(s4, b[3]), times(a[3], t4)
    p5, p6, p7 = times(s1, t1), times(s2, t2), times(s3, t3)
    u = plus(p1, p6)
    v, w = plus(u, p7), plus(u, p5)
    return plus(p1, p2), plus(w, p3), minus(v, p4), plus(v, p5)


def fixed_k(left, right):
    k = len(left)
    partials = []
    for s in range(8):
        acc = 0
        for i in range(k*s//8, k*(s+1)//8):
            acc = fma(left[i], right[i], acc)
        partials.append(acc)
    acc = partials[0]
    for part in partials[1:]:
        acc = add(acc, part)
    return acc


def floating_refutation():
    a = tuple(map(rn, (0, 0, 1, 2**24)))
    b = tuple(map(rn, (0, 1, 0, 0)))
    assert add(ONE, a[3]) == a[3]
    fixed = tuple(fixed_k(a[2*i:2*i+2], b[j::2]) for i, j in product(range(2), repeat=2))
    fast = winograd(a, b, add, sub, mul)
    assert fixed == (0, 0, 0, ONE) and fast == (0, 0, ONE, ONE)
    def combine(x, y):
        return x[0]+y[0], 1+max(x[1], y[1])
    def multiply(x, y):
        return x[0]*y[0], 1+x[1]+y[1]
    paths = winograd([(1, 0)]*4, [(1, 0)]*4, combine, combine, multiply)
    assert paths == ((2, 2), (18, 8), (18, 8), (18, 8))
    for (weight, depth), x, y in zip(paths, fixed, fast):
        assert abs(value(x)-value(y)) <= weight*((1+F(1, 2**24))**depth-1)*2**24
    print("  FixedKProjectionContract C[1,0] = 0x00000000. Binary32 Winograd C[1,0] = 0x3f800000.")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN MI50 verification | exact word fixtures and rational cost models")
    print("\nTrack 30. HyperConnection fusion and Layer-0 deduplication")
    split_publish(*norm_fixture())
    residual_checks()
    hc_refutations()
    writer_observations()
    layer_zero_checks()
    hc_ledgers()
    print("\nTrack 31. Certified MoE prefill, hybrid lightcone and GDN_WY chunking")
    prefix_cases()
    gate_checks()
    route_budget_checks()
    lightcone_checks()
    wy_slabs()
    wy_resources()
    tile_checks()
    print("\nTrack 32. Practical fast bilinear matmul and MI50 GEMM")
    tables = certificate_checks()
    integer_checks(tables)
    rank_barriers(tables)
    cost_checks()
    floating_refutation()
    print("\nPASS  All three tracks verified.")


if __name__ == "__main__":
    main()
