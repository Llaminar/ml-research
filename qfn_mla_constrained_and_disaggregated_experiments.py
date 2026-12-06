"""Deterministic Tracks 16 through 18 verification on Python 3.10+.

Rational identities and logical service/byte ledgers, synthetic quantization
replays, and explicitly rounded binary32 arithmetic. Run with assertions on.
"""
import heapq
import math
import random
import struct
from array import array
from bisect import bisect_left, bisect_right
from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import reduce
from itertools import accumulate, product


HEADS, LATENT, NOPE, ROPE, VALUE = 128, 512, 128, 64, 128
VOCAB, GDN, QSA = 248320, 36, 12
BANDS = (F(25, 2), F(25), F(50), F(450))  # bytes/ns = decimal GB/s
F32, U32 = struct.Struct('<f'), struct.Struct('<I')
LEVELS = (0, .5, 1, 1.5, 2, 3, 4, 6)
MIDS = tuple((a+b)/2 for a, b in zip(LEVELS, LEVELS[1:]))
E4M3 = tuple((i % 8) * 2.0**-9 if i < 8 else
             (1 + (i % 8)/8) * 2.0**(i//8-7) for i in range(127))


def title(n, label):
    print(f"\n{n}. {label}")


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def mv(matrix, x):
    return tuple(dot(row, x) for row in matrix)


def mm(a, b):
    cols = tuple(zip(*b, strict=True))
    return tuple(mv(cols, row) for row in a)


def transpose(matrix):
    return tuple(zip(*matrix, strict=True))


def rational_attention():
    rng = random.Random(1600)

    def matrix(rows, cols):
        return tuple(tuple(F(rng.randrange(-4, 5), 2) for _ in range(cols)) for _ in range(rows))

    # Use the common scale 8*log(2) on dyadic dot products. This gives
    # integer base-two logits and exactly representable softmax masses.
    for trial in range(512):
        c = matrix(4, 3)
        rotary = matrix(4, 2)
        visible = range(1 + trial % len(c))
        expanded, absorbed = [], []
        for _ in range(2):
            k, v, o = matrix(2, 3), matrix(2, 3), matrix(2, 2)
            q, qr = matrix(1, 2)[0], matrix(1, 2)[0]
            aq = mv(transpose(k), q)
            z = [8*(dot(q, mv(k, c[i]))+dot(qr, rotary[i])) for i in visible]
            za = [8*(dot(aq, c[i])+dot(qr, rotary[i])) for i in visible]
            assert z == za and all(s.denominator == 1 for s in z)
            weights = [F(2)**int(s-max(z)) for s in z]
            p = [w/sum(weights) for w in weights]
            values = [mv(v, c[i]) for i in visible]
            expanded.append(mv(o, mv(transpose(values), p)))
            mean = mv(transpose([c[i] for i in visible]), p)
            absorbed.append(mv(mm(o, v), mean))
        assert expanded == absorbed and tuple(map(sum, zip(*expanded))) == tuple(map(sum, zip(*absorbed)))

    def dot32(a, b):
        return reduce(lambda s, xy: f32(s+f32(xy[0]*xy[1])), zip(a, b), 0.0)

    q, c, k = (1, 1), (2**24, 1), ((1, 1), (0, -1))
    direct = dot32(q, [dot32(row, c) for row in k])
    folded = dot32([dot32(q, col) for col in transpose(k)], c)
    assert (direct, folded) == (16777215.0, 16777216.0)
    return direct, folded


def mla_costs(batch, length, prefix=0, causal=False):
    s = NOPE + VALUE
    a = LATENT*s
    suffix = length-prefix
    if causal:
        assert suffix == batch
    suffix_pairs = batch*(batch+1)//2 if causal else batch*suffix
    prefix_pairs = batch*prefix
    pairs = prefix_pairs + suffix_pairs
    unabsorbed = length*a + pairs*(s+ROPE)
    absorbed = batch*a + pairs*(2*LATENT+ROPE)
    split = batch*a + suffix*a + prefix_pairs*(2*LATENT+ROPE) + suffix_pairs*(s+ROPE)
    return tuple(2*HEADS*x for x in (absorbed, unabsorbed, split))


def hadamard(values):
    out = list(values)
    n = len(out)
    assert n and not n & (n-1)
    step = 1
    while step < n:
        for start in range(0, n, 2*step):
            for i in range(start, start+step):
                a, b = out[i], out[i+step]
                out[i], out[i+step] = a+b, a-b
        step *= 2
    return [x/math.sqrt(n) for x in out]


def nearest_even(grid, x):
    hi = bisect_left(grid, x)
    if hi == 0 or hi == len(grid):
        return grid[0] if hi == 0 else grid[-1]
    lo = hi-1
    mid = (grid[lo]+grid[hi])/2
    return grid[lo] if x < mid or (x == mid and lo % 2 == 0) else grid[hi]


def scale_for(peak, recipe, tensor):
    t = peak/6
    if recipe == 'mx':
        frac, exp = math.frexp(t)
        return math.ldexp(1.0, exp-int(frac == .5))
    if recipe == 'ocp':
        return math.ldexp(1.0, math.frexp(peak)[1]-3)
    if recipe == 'ceiling':
        return tensor * E4M3[min(bisect_left(E4M3, t/tensor), len(E4M3)-1)]
    assert recipe == 'nv'
    return tensor * nearest_even(E4M3, t/tensor)


def quant_mse(rows, recipe, block, tensor=1.0):
    error = 0.0
    count = 0
    for row in rows:
        assert len(row) % block == 0
        for i in range(0, len(row), block):
            chunk = row[i:i+block]
            peak = max(map(abs, chunk))
            count += block
            if peak == 0:
                continue
            if recipe == 'int4':
                scale = peak/7
                error += sum((x-scale*round(x/scale))**2 for x in chunk)
                continue
            scale = scale_for(peak, recipe, tensor)
            for raw in chunk:
                x = abs(raw)
                if scale:
                    z = x/scale
                    j = bisect_left(MIDS, z)
                    if j < len(MIDS) and j % 2 and z == MIDS[j]:
                        j += 1
                    x -= scale*LEVELS[j]
                error += x*x
    return error/count


def latent_gauge():
    # Rational rotation, exact gain-free RMSNorm (mean square 13, eps 3).
    q = ((F(3, 5), F(-4, 5)), (F(4, 5), F(3, 5)))
    down, inp = ((1, -1), (2, 1)), (2, 1)
    x = mv(down, inp)
    xr = mv(mm(q, down), inp)
    assert dot(x, x)/F(2)+3 == dot(xr, xr)/F(2)+3 == 16
    for gain in (2, 0):
        d = ((1, 0), (0, gain))
        for w in (((2, 1), (3, -1)), ((-1, 4), (0, 2))):
            folded = mm(mm(w, d), transpose(q))
            assert mv(folded, tuple(z/4 for z in xr)) == mv(mm(w, d), tuple(F(z, 4) for z in x))
    # Common irrational H2 normalization cancels from the commutator.
    h, d = ((1, 1), (1, -1)), ((1, 0), (0, 2))
    assert mv(mm(d, h), (1, 0)) == (1, 2)
    assert mv(mm(h, d), (1, 0)) == (1, 1)

    # Unit coordinate rows make both Gram matrices diagonal. A top
    # coordinate attains the largest diagonal entry in each case.
    gains2 = []
    for axes in ([0]*HEADS, range(HEADS)):
        diag = [0]*HEADS
        for axis in axes:
            diag[axis] += 1
        e = tuple(int(i == diag.index(max(diag))) for i in range(HEADS))
        assert sum(e[i]**2 for i in axes) == dot(diag, e) == max(diag)
        gains2.append(max(diag))
    assert gains2 == [128, 1]
    # Non-coordinate key and value rows share the same cache error.
    # Their Gram contributions add. Two orthogonal eigenvectors span
    # this plane, so the larger eigenvalue is the squared sharp bound.
    k, v = (F(3, 5), F(4, 5)), (F(-2, 5), F(3, 10))
    stack = (k, v)*HEADS
    gram = mm(transpose(stack), stack)
    assert gram[0][1] != 0 and dot(k, v) == 0
    assert mv(gram, k) == tuple(128*x for x in k)
    assert mv(gram, v) == tuple(32*x for x in v)
    error = (F(2, 3), F(-1, 5))
    transported = mv(stack, error)
    assert dot(transported, transported) == dot(error, mv(gram, error)) <= 128*dot(error, error)

    rng = random.Random(1601)
    rows = []
    for _ in range(48):
        raw = [rng.paretovariate(1.5)*(1 if rng.random() < .5 else -1) for _ in range(LATENT)]
        rms = math.sqrt(dot(raw, raw)/LATENT + 1e-6)
        rows.append([x/rms for x in raw])
    rotated = [hadamard(row) for row in rows]
    errors = []
    assert all(math.isclose(dot(x, x), dot(y, y), rel_tol=1e-14) for x, y in zip(rows, rotated))
    for sample in (rows, rotated):
        tensor = f32(max(max(map(abs, row)) for row in sample)/(6*448))
        errors.append((quant_mse(sample, 'int4', LATENT), quant_mse(sample, 'mx', 32),
                       quant_mse(sample, 'nv', 16, tensor)))
    before, after = errors
    assert tuple(round(x, 9) for x in before) == (.121447387, .030004324, .007903504)
    assert tuple(round(x, 9) for x in after) == (.013556199, .012471309, .009436604)
    assert before[0] > 5*after[0] and before[1] > 2*after[1] and before[2] < after[2]
    return before, after


def mla_experiments():
    title(1, "DeepSeek-V3 MLA equivalence, FLOP crossover and latent gauge (16A)")
    direct, folded = rational_attention()
    compact = LATENT+ROPE
    expanded = HEADS*(NOPE+VALUE)
    ratios = (F(expanded, LATENT), F(expanded+ROPE, compact), F(expanded+HEADS*ROPE, compact))
    assert ratios == (64, 57, F(640, 9))
    assert 57*2*compact == 2*(expanded+ROPE) == 65664 and 58*2*compact == 66816
    a, d = LATENT*(NOPE+VALUE), 2*LATENT-NOPE-VALUE
    assert F(a, d) == F(512, 3)
    for b in range(1, 171):
        first = 512*b//(512-3*b)+1
        for length in (first-1, first, 131072):
            fa, fu, _ = mla_costs(b, length)
            assert fa-fu == 2*HEADS*(b*a-length*(a-b*d))
            assert (fa < fu) == (length >= first)
    assert a-171*d < 0 and mla_costs(128, 512)[0] == mla_costs(128, 512)[1]
    assert mla_costs(170, 131072)[:2] == (6211931996160, 6223407611904)
    assert mla_costs(171, 131072)[:2] == (6248472772608, 6234145030144)
    for b, p in product(range(1, 181), (1, 5, 128, 960, 21802, 21803)):
        for causal in (False, True):
            u = b if causal else 64
            fa, fu, fs = mla_costs(b, p+u, p, causal)
            pairs = b*(b+1)//2 if causal else b*u
            assert fs-fu == 2*HEADS*(b*a-p*(a-b*d))
            assert fs-fa == 2*HEADS*(u*a-d*pairs)
    fa, fu, fs = mla_costs(1, 2, 1)
    assert (fa, fu, fs) == (34111488, 67272704, 67469312) and fs > max(fa, fu)
    fa, fu, fs = mla_costs(64, 1024, 960)
    assert (fa, fu, fs) == (20401094656, 39728447488, 21743271936) and fa < fs < fu
    for length in (21972, 21973):
        fa, fu, _ = mla_costs(170, length, length-170, True)
        assert (fa < fu) == (length == 21973)
    means, masses = (2, 6), (1, 3)
    assert F(dot(means, masses), sum(masses)) == 5 and F(sum(means), 2) == 4
    before, after = latent_gauge()
    print(f"  512 rational two-head attention cases agree. Binary32 scores {direct} vs {folded}.")
    print("  KV compression 64x / 57x / 640/9x. BF16 at 57 / 58 passes uses 65,664 / 66,816 B.")
    print("  Large-L absorbed winners B=1..170. Tie at (128,512). At L=131,072, 170 wins and 171 loses.")
    print("  Split (1,2,1) loses to both endpoints. Causal B=170 first wins at L=21,973. Merged mean 5 vs 4.")
    print("  Offline gain fold exact. Naive H2 and unequal gain do not commute. Coupled gains sqrt(128) / 1.")
    print("  Signed-Pareto H512 latent MSE, original -> rotated")
    for label, x, y in zip(('INT4 ', 'MXFP4', 'NVFP4'), before, after):
        print(f"    {label}  {x:.9f} -> {y:.9f}")
    return 2*compact, before, after


def scale_bounds():
    # Interior dyadic targets approach each upper E8M0 boundary ratio
    # from below. At the lower endpoint itself the ceiling is exact.
    for e in range(-127, 127):
        u = F(2)**e
        for offset in (F(0), F(1, 2**20), F(1, 2), F(1)):
            t = u*(1+offset)
            s = F(scale_for(6*float(t), 'mx', 1))
            assert s == (2*u if offset else u) and 1 <= s/t < 2
    normal = list(map(F, E4M3[8:]))
    adjacent = list(zip(normal, normal[1:]))
    assert max(v/u for u, v in adjacent) == F(9, 8)
    assert max(2*v/(u+v) for u, v in adjacent) == F(18, 17)
    for u, v in adjacent:
        # Midpoints have two equally close codes. Select the even code
        # there and verify both sides of the discontinuity independently.
        mid = (u+v)/2
        dx = (v-u)/2**16
        assert scale_for(6*float(u+dx), 'ceiling', 1) == v
        assert nearest_even(E4M3, float(mid-dx)) == u and nearest_even(E4M3, float(mid+dx)) == v
        assert E4M3.index(nearest_even(E4M3, float(mid))) % 2 == 0
    # The farthest point in a truncated cell is its midpoint or the
    # interval endpoint. The resulting ratio is monotone between knots.
    def worst(z):
        candidates = [F(m) for m in MIDS if m <= z] + [z]
        return max(min(abs(x-F(v)) for v in LEVELS) for x in candidates)

    knots = (F(3), F(7, 2), F(4), F(9, 2), F(5), F(6))
    for z in [F(i, 16) for i in range(48, 97)]:
        assert worst(z) == max(F(1, 2), min(1, z-4))
    assert worst(6) == 1 and max(6*worst(z)/z for z in knots) == 6*worst(F(5))/5 == F(6, 5)
    for block, expected in (((9, 9), (1, 0)), ((4, 1), (0, F(17, 2048)))):
        assert tuple(F(quant_mse([block], recipe, 2)) for recipe in ('mx', 'ceiling')) == expected


def gaussian_replay():
    rng = random.Random(16)
    row = [rng.gauss(0, 1) for _ in range(262144)]
    tensor = f32(max(map(abs, row))/(6*448))
    cases = (('mx', 32, 1), ('mx', 16, 1), ('ocp', 32, 1), ('ceiling', 16, 1),
             ('ceiling', 16, tensor), ('nv', 16, tensor))
    mse = [quant_mse([row], *case) for case in cases]
    anchors = (.0133719845726, .0127797326373, .0132448135155, .0100967332999,
               .0100861592459, .00903535458226)
    assert all(math.isclose(x, y, rel_tol=1e-11) for x, y in zip(mse, anchors))
    assert math.isclose(tensor, .00176921871025, rel_tol=1e-11)
    return mse


def hybrid_obstructions():
    h = ((1, 1), (1, -1))
    d = ((1, 0), (0, 2))
    dh, hd = mm(d, h), mm(h, d)
    assert tuple(tuple(a-b for a, b in zip(x, y)) for x, y in zip(dh, hd)) == ((0, -1), (1, 0))
    silu = lambda x: x/(1+math.exp(-x))
    delta = max(abs(a-silu(b)) for a, b in zip(hadamard([silu(1), silu(0)]), hadamard([1, 0])))
    assert math.isclose(delta, .043343545086987845, abs_tol=1e-15)
    clamp = lambda x: min(10, max(-10, x))
    assert (F(clamp(2*8), 2), clamp(8)) == (5, 8)
    turn = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
    reflect = ((1, 0, 0), (0, -1, 0), (0, 0, 1))
    assert max(abs(a-b) for x, y in zip(mm(turn, reflect), mm(reflect, turn))
               for a, b in zip(x, y)) == 2
    h4 = ((1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1))
    post = tuple(F(i, 10) for i in (1, 9, 1, 1))
    assert tuple(x/2 for x in mv(h4, post)) == tuple(F(i, 10) for i in (6, -4, 4, -4))


def v4_arithmetic():
    h, word = 2**22, 0x4B400000
    bias = 3*h
    assert U32.unpack(F32.pack(bias))[0] == word
    assert 32*127**2 == 516128 and 32*12*127 == 48768
    # Exhaust all words in bounded chunks, using native arrays for both
    # sides. The exponent is constant and the field advances by one.
    # Each exact difference from the bias is an integer of magnitude
    # at most 2**22, hence is itself exactly representable in binary32.
    assert array('f').itemsize == array('I').itemsize == 4
    for lo in range(-h, h, 1 << 16):
        hi = lo+(1 << 16)
        assert array('f', range(bias+lo, bias+hi)).tobytes() == array('I', range(word+lo, word+hi)).tobytes()
        assert (word+lo) >> 23 == (word+hi-1) >> 23 == 150
        assert ((word+lo) & 0x7fffff)-h == lo and ((word+hi-1) & 0x7fffff)-h == hi-1

    for n in (-4194305, -4194304, -516128, 0, 48768, 516128, 4194303, 4194304, 4194305):
        num = f32(bias+n)
        field = (U32.unpack(F32.pack(num))[0] & 0x7fffff)-h
        sub = f32(num-bias)
        bypass = f32(F32.unpack(U32.pack(word+n))[0]-bias)
        exceptional = {-h-1: (h-2, -h-1, -h-.5), h: (-h, h, h), h+1: (-h, h, h+2)}
        assert (field, sub, bypass) == exceptional.get(n, (n, n, n))
        if n == 0:
            assert F32.pack(bypass) == bytes(4)

    terms = [2047*255]*63 + [2046*255]
    assert max(2047, 2046).bit_length() == 11 and (255).bit_length() == 8
    assert all(f32(t) == t for t in terms)
    fold = lambda ts: reduce(lambda acc, x: f32(acc+x), ts, 0.0)
    assert (sum(terms), f32(sum(terms)), fold(terms)) == (33406785, 33406784, 33406754)
    assert fold([512**2]*64) == 64*512**2 == 2**24
    fail = 63*513**2 + 513*512
    assert (fail, f32(fail)) == (16842303, 16842304)
    chunks = ([2**24, 1]+[0]*62, [-2**24]+[0]*63)
    assert sum(map(fold, chunks)) == 0 and sum(map(sum, chunks)) == 1


def format_experiments():
    title(2, "MXFP4, NVFP4, hybrid gauge obstructions and V4 arithmetic (16B)")
    scale_bounds()
    gaussian = gaussian_replay()
    hybrid_obstructions()
    v4_arithmetic()
    print("  E8M0 ceiling <2. Normal E4M3 ceiling / nearest suprema 9/8 / 18/17. Peak-error ratio 6/5 at z=5.")
    print("  MSE (ceiling MX, ceiling E4) is (1, 0) on (9, 9) and (0, 17/2048) on (4, 1).")
    print("  Gaussian MSE on 262,144 draws, MX32 / MX16 / OCP32 / E4 unit / E4 tensor / nearest NV16")
    print("    " + "  ".join(f"{v:.11f}" for v in gaussian))
    print("  Unequal convolution taps and SiLU obstruct H2. Clamp gives 5 vs 8. RoPE commutator 2.0.")
    print("  H4/2 post-gates (0.6, -0.4, 0.4, -0.4). All 8,388,608 in-range bypass words agree.")
    print("  First upper field failure 4,194,304. First subtraction failures at 4,194,305.")
    print("  TF32 K64 33,406,785 -> 33,406,784 once, 33,406,754 serial. Digit 512 exact, 513 loses one.")
    print("  16,842,303 -> 16,842,304. Two widened binary32 partials give 0 vs exact 1.")
    return gaussian


def bridge_checks():
    # Affine recurrent update plus an append-only KV history, last three
    # convolution rows and a position. Start on an already processed prefix.
    def step(state, token):
        kv, rec, conv, pos = state
        key = token + pos
        return kv+(key,), F(3, 4)*rec+key, (conv+(token,))[-3:], pos+1

    initial = reduce(step, (2, 3), ((), F(5, 7), (), 0))
    for k in range(1, 11):
        tokens = tuple((3*j+2) % 7 for j in range(k))
        raw_path = constrained_path = F(1)
        for j, token in enumerate(tokens):
            weights = [1+(i+3*j) % 11 for i in range(7)]
            legal = [w if i == token else 0 for i, w in enumerate(weights)]
            law = tuple(F(w, sum(legal)) for w in legal)
            assert law == tuple(int(i == token) for i in range(7))
            raw_path *= F(weights[token], sum(weights))
            constrained_path *= law[token]
        assert 0 < raw_path < constrained_path == 1
        serial = reduce(step, tokens, initial)
        kv, rec, conv, pos = initial
        keys = tuple(t+pos+j for j, t in enumerate(tokens))
        block = (kv+keys, F(3, 4)**k*rec + sum(F(3, 4)**(k-1-j)*v for j, v in enumerate(keys)),
                 (conv+tokens)[-3:], pos+k)
        assert serial == block

    def speed(tokens, lengths, costs):
        return F(tokens, tokens-sum(lengths)+sum(costs))

    assert speed(100, [8]*5, [2]*5) == F(10, 7)
    assert speed(16, (2, 6), (1, 9)) == F(8, 9) and speed(16, (2, 6), (1, 1)) == F(8, 5)


def bpe(text, merges):
    ids = list(text)
    ranks = {pair: i for i, pair in enumerate(merges)}
    while True:
        best = min(((ranks[pair], i) for i, pair in enumerate(zip(ids, ids[1:]))
                    if pair in ranks), default=None)
        if best is None:
            return tuple(ids)
        i = best[1]
        ids[i:i+2] = [ids[i]+ids[i+1]]


def bpe_checks():
    merges = [('a', 'b'), ('b', 'c')]
    append = bpe('a', merges) + bpe('bc', merges)
    canonical = bpe('abc', merges)
    laws = {(): {'a': F(1, 4), 'ab': F(3, 4)}, ('a',): {'b': F(1, 2), 'bc': F(1, 2)},
            ('a', 'b'): {'c': 1}, ('ab',): {'c': F(2, 3), 'x': F(1, 3)}}
    masses = {}

    def visit(path, prob):
        spelled = ''.join(path)
        if spelled == 'abc':
            masses[path] = prob
        elif 'abc'.startswith(spelled):
            law = laws[path]
            assert sum(law.values()) == 1
            for token, p in law.items():
                visit(path+(token,), prob*p)

    visit((), F(1))
    assert masses == {('a', 'bc'): F(1, 8), ('a', 'b', 'c'): F(1, 8), ('ab', 'c'): F(1, 2)}
    marker = lambda path: int(path == ('a', 'bc'))
    total = sum(masses.values())
    assert total == F(3, 4)
    assert (marker(append), marker(canonical), sum(marker(p)*w for p, w in masses.items())/total) == (1, 0, F(1, 6))
    for depth in range(1, 17):
        old = 'abcdefghijklmnop'[:depth]
        full = old+'z'
        rules = [(old[i], full[i+1:]) for i in reversed(range(depth))]
        before, after = bpe('!'+old, rules), bpe('!'+full, rules)
        common = next(i for i, (a, b) in enumerate(zip(before, after)) if a != b)
        assert before == tuple('!'+old) and after == ('!', full) and len(before)-common == depth


def nucleus(ordered, w, rho):
    target = rho*sum(w[i] for i in ordered)
    mass = 0
    for j, i in enumerate(ordered, 1):
        mass += w[i]
        if mass >= target:
            return ordered[:j]
    return []


def mask_checks():
    layouts = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((3,), (0, 1, 2)))
    positive = infeasible = nonempty = 0
    for w, mask in product(product(range(3), repeat=4), range(16)):
        order = lambda i: (-w[i], i)
        active = lambda i: bool(mask & (1 << i)) and w[i] > 0
        dense = sorted(filter(active, range(4)), key=order)
        z = sum(w[i] for i in dense)
        for layout in layouts:
            shards = [sorted(filter(active, ids), key=order) for ids in layout]
            assert (z == 0) == (sum(map(len, shards)) == 0)
            if not z:
                infeasible += 1
                nonempty += bool(mask)
                continue
            positive += 1
            assert min((s[0] for s in shards if s), key=order) == dense[0]
            for k in (1, 2, 3, 4):
                assert sorted((i for s in shards for i in s[:k]), key=order)[:k] == dense[:k]
            peak = max(w[s[0]] for s in shards if s)
            # Merge shard softmax masses expressed relative to local maxima.
            scaled_z = sum(F(sum(w[i] for i in s), w[s[0]])*F(w[s[0]], peak) for s in shards if s)
            assert scaled_z*peak == z
            for alpha in (F(0), F(3, 4), F(1)):
                local = [i for s in shards for i in s if w[i] >= alpha*peak]
                keep = [i for i in dense if w[i] >= alpha*w[dense[0]]]
                assert sorted(local, key=order) == keep and sum(w[i] for i in local) == sum(w[i] for i in keep)
            for rho in (F(1, 2), F(3, 4), F(1)):
                # Probe scores in descending order and resolve crossing ties by global ID.
                for score in range(peak, 0, -1):
                    above = [i for s in shards for i in s if w[i] > score]
                    ties = sorted(i for s in shards for i in s if w[i] == score)
                    need = math.ceil((rho*z-sum(w[i] for i in above))/score)
                    if need <= len(ties):
                        assert sorted(above, key=order)+ties[:need] == nucleus(dense, w, rho)
                        break
                else:
                    raise AssertionError("No nucleus crossing")
            # Actual proposal has full support, including illegal tokens.
            target = [F(w[i], z) if active(i) else F(0) for i in range(4)]
            proposal = [F(i+1, 10) for i in range(4)]
            residual = [max(0, p-q) for p, q in zip(target, proposal)]
            reject = 1-sum(map(min, target, proposal))
            assert reject == sum(residual)
            result = list(map(min, target, proposal))
            for ids in layout:
                mass = sum(residual[i] for i in ids)
                if mass:
                    for i in ids:
                        result[i] += reject*F(mass, reject)*F(residual[i], mass)
            assert result == target
    assert (positive, infeasible, nonempty) == (3120, 768, 525)
    w = (9, 2, 1)
    assert [i for i in nucleus([0, 1, 2], w, F(1, 2)) if i in (1, 2)] == []
    assert nucleus([1, 2], w, F(1, 2)) == [1]
    p, q = (F(1, 2), F(1, 3), F(1, 6)), (F(1, 4), F(1, 4), F(1, 2))
    posdiff = lambda a, b: tuple(max(x-y, 0) for x, y in zip(a, b))
    assert posdiff(p, q)[:2] == (F(1, 4), F(1, 12))
    pm, qm = ([v/sum(row[:2]) for v in row[:2]] for row in (p, q))
    assert posdiff(pm, qm) == (F(1, 10), 0)
    return positive, infeasible, nonempty


def constrained_experiments():
    title(3, "Singleton bridges, BPE healing and sharded bitmasks (17A)")
    bridge_checks()
    bpe_checks()
    counts = mask_checks()
    sizes = tuple(math.ceil(F(VOCAB, 8*p)) for p in (1, 4, 8))
    assert sizes == (31040, 7760, 3880)
    print("  Constrained path probability 1. Causal block and serial fold agree. Latency factors 10/7 and 8/9.")
    print("  abc masses [a,bc]=1/8, [a,b,c]=1/8, [ab,c]=1/2, total 3/4. Next marker 1 / 0 / 1/6.")
    print("  One appended byte rolls back 1..16 tokens. QFN packed masks 31,040 / 7,760 / 3,880 B.")
    print(f"  Across three layouts {counts[0]:,} cases are feasible and {counts[1]} infeasible, including {counts[2]} with a nonempty mask.")
    print("  Nucleus before/after mask gives [] / [1]. Rejection residuals (1/4,1/12) / (1/10,0).")
    return sizes


def compositions(total, bins):
    if bins == 1:
        yield (total,)
    else:
        for first in range(total+1):
            for tail in compositions(total-first, bins-1):
                yield (first,)+tail


def winner(votes):
    return votes.index(max(votes))


def lock_checks():
    cases = strict_total = canon_total = 0
    for m in range(2, 5):
        rows = [list(compositions(i, m)) for i in range(10)]
        for limit in range(1, 10):
            for n in range(limit+1):
                r = limit-n
                for counts in rows[n]:
                    a = winner(counts)
                    gaps = [(counts[a]-counts[b]-r, b) for b in range(m) if b != a]
                    strict = all(gap > 0 for gap, _ in gaps)
                    canon = all(gap > 0 or (gap == 0 and a < b) for gap, b in gaps)
                    all_strict = all_canon = True
                    for tail in rows[r]:
                        end = tuple(x+y for x, y in zip(counts, tail))
                        all_canon &= winner(end) == a
                        all_strict &= winner(end) == a and end.count(max(end)) == 1
                    assert (strict, canon) == (all_strict, all_canon)
                    cases += 1
                    strict_total += strict
                    canon_total += canon
    assert (cases, strict_total, canon_total) == (2934, 1459, 1753)
    votes, r = (1, 3, 1), 2
    a = winner(votes)
    assert votes[a] == votes[2]+r and a < 2 and winner((votes[0]+r, *votes[1:])) == 0
    assert tuple(winner([7, 7, 7, last]) for last in (6, 8)) == (0, 3)


def lock_tails(limit, p, canonical):
    """Exact survival probabilities at n=0..N-1 via unrestricted binomial counts."""
    a_stop = (limit+1)//2 if canonical else limit//2+1
    b_stop = limit//2+1
    a, den = p.as_integer_ratio()
    b = den-a
    return [F(sum(math.comb(n, i)*a**i*b**(n-i)
                  for i in range(max(0, n-b_stop+1), min(n+1, a_stop))), den**n)
            for n in range(limit)]


def crossing_cost(limit, p, stop):
    """Integer live path masses share denominator p.denominator**n at look n."""
    a, den = p.as_integer_ratio()
    live, denom, cost = [1], 1, F(0)
    for n in range(1, limit+1):
        cost += F(sum(live), denom)
        nxt = [0]*(n+1)
        for i, mass in enumerate(live):
            nxt[i] += (den-a)*mass
            nxt[i+1] += a*mass
        live = [0 if stop(n, i) else mass for i, mass in enumerate(nxt)]
        denom *= den
    return cost, 1-F(sum(live), denom)


def log_bounds(x):
    # log(x) = 2 sum y^(2j+1)/(2j+1), y=(x-1)/(x+1). Geometric tail bound.
    def series(v):
        y = (v-1)/(v+1)
        lo = 2*sum(y**j/j for j in range(1, 32, 2))
        return lo, lo+2*y**33/(33*(1-y*y))

    e = x.bit_length()-1
    a, b = series(F(2))
    c, d = series(F(x, 2**e))
    return e*a+c, e*b+d


def hoeffding(limit, looks):
    lo, hi = log_bounds(40*looks)  # two directions, delta=1/20
    cut = [0]
    for n in range(1, limit+1):
        left, right = 2*n*lo, 2*n*hi
        floor = math.isqrt(left.numerator//left.denominator)
        assert floor**2 < left <= right < (floor+1)**2
        cut.append(floor+1)
    return lambda n, i: abs(2*i-n) >= cut[n]


def statistical_checks():
    anytime = hoeffding(64, 64)
    for p, expected, cert in ((F(17, 20), 31774227, 990859394), (F(19, 20), 19601413, 999999992)):
        cost, declared = crossing_cost(64, p, anytime)
        assert round(cost*10**6) == expected and round(declared*10**9) == cert
    fixed = hoeffding(256, 1)
    fair = F(1, 2)
    one = crossing_cost(64, fair, lambda n, i: n == 64 and fixed(n, i))[1]
    repeated = crossing_cost(256, fair, fixed)[1]
    valid = crossing_cost(64, fair, anytime)[1]
    assert tuple(round(v*10**12) for v in (one, repeated, valid)) == (8146902229, 73479658674, 414561848)
    # q=19/20. Factors 19/10 and 1/10 give the two LR numerators
    # 19**i and 19**(n-i) over a shared denominator 10**n.
    q = F(19, 20)
    for p in (F(0), F(1, 3), fair):
        assert p*(2*q)+(1-p)*2*(1-q) <= 1
    ville = lambda n, i: 19**max(i, n-i) >= 40*10**n
    assert not ville(5, 5) and ville(6, 6)
    cost = crossing_cost(64, q, ville)[0]
    null = crossing_cost(64, fair, ville)[1]
    assert round(cost*10**6) == 7880278 and round(null*10**9) == 40817242 and null <= F(1, 20)
    print("  Anytime Hoeffding E[samples] is 31.774227 at p=.85 and 19.601413 at p=.95.")
    print(f"  Fixed-n null error {float(one):.5f} at 64 -> {float(repeated):.5f} over 256 looks.")
    print(f"  Ville stops at six unanimous votes for q=.95, delta=.05. E[samples]={float(cost):.6f}, null error {float(null):.8f}.")


def reasoning_experiments():
    title(4, "Parallel reasoning, statistical stopping and wave scheduling (17B)")
    lock_checks()
    print("  All 2,934 prefix/horizons match completion enumeration. Runner-up ID fails on (1,3,1).")
    print("  Rewards [7,7,7] plus 6 or 8 elect IDs 0 or 3. Expected samples, strict / canonical")
    print("    p             N=8                  N=16                 N=32                 N=64")
    # Published values in millionths using exact ties-to-even rounding.
    # The N=8, p=.70 canonical value is exactly 5.5712455.
    anchors = (
        (7121600, 6131456, 13942019, 12748580, 27572666, 26180661, 54626771, 53072010),
        (6722525, 5571246, 12671400, 11349045, 24246593, 22837793, 47140918, 45713240),
        (6158400, 4978752, 11237627, 9996382, 21249729, 19999909, 41250000, 40000000),
        (5851879, 4700529, 10586635, 9411410, 19999994, 18823528, 38823529, 37647059),
        (5549225, 4443696, 9999920, 8888877, 18888889, 17777778, 36666667, 35555556),
        (5262742, 4210502, 9473684, 8421053, 17894737, 16842105, 34736842, 33684211))
    for pct, row in zip((60, 70, 80, 85, 90, 95), anchors):
        p = F(pct, 100)
        values = [sum(lock_tails(n, p, canon)) for n in (8, 16, 32, 64) for canon in (False, True)]
        assert tuple(round(x*10**6) for x in values) == row
        if pct == 60:
            assert values[:2] == [F(4451, 625), F(95804, 15625)]
        if pct == 95:
            assert tuple(round((1-x/64)*100000) for x in values[-2:]) == (45724, 47368)
        shown = [f"{round(x*10**6)/10**6:.6f}" for x in values]
        print(f"    .{pct}   " + "   ".join(f"{a}/{b}" for a, b in zip(shown[::2], shown[1::2])))
    print("  At p=.95, strict / canonical save 45.724% / 47.368% of 64 chains.")
    statistical_checks()
    tails = lock_tails(64, F(17, 20), False)
    widths = (1, 4, 8, 16, 32, 64)
    # A fresh wave launches precisely when survival holds at its start.
    waves = [sum(w*tails[i] for i in range(0, 64, w)) for w in widths]
    tau_mass = [x-y for x, y in zip(tails, tails[1:]+[F(0)])]
    for w, value in zip(widths, waves):
        assert value == sum(w*((t+w-1)//w)*mass for t, mass in enumerate(tau_mass, 1))
    assert tuple(round(x*10**6) for x in waves) == (38823529, 40321020, 41962145, 48019213, 64000000, 64000000)
    assert tails[32] == 1 and tails[33] < 1 and waves[-2] == 64
    n, prompt, generated, w = 64, 4096, 256, 8
    assert n*prompt == 262144 and F(n*prompt**2, prompt**2) == 64
    assert (n*(prompt+generated), prompt+n*generated) == (278528, 20480)
    image = GDN*4*(48*128**2+3*(16+16+48)*128)
    assert (n-1)*image == 7413202944 and (w+1)*image == 1059028992

    def branch_bytes(prompt_copies):
        return (w*image + 24576*(prompt_copies*prompt+w*generated)
                + 6144*(prompt_copies*(prompt//4)+w*math.ceil(F(generated, 4))) + 24576*w)

    private, shared = branch_bytes(w), branch_bytes(1)
    assert (private, shared) == (1850671104, 1101987840)
    print(f"  Shared prompt cuts prompt FLOPs 64x and saves {(n-1)*image:,} GDN prefill B.")
    print(f"  Eight-branch hybrid footprint {private:,} -> {shared:,} B.")
    print("  Expected chains for W=1/4/8/16/32/64 are " + " / ".join(f"{float(v):.6f}" for v in waves))
    return image, prompt, private-shared, waves


def pd_checks():
    def rate(gpus, g, p, d):
        return min(F(g, p), F(gpus-g, d))

    for gpus, p, d in product(range(2, 17), range(1, 26), range(1, 26)):
        star = F(gpus*p, p+d)
        assert rate(gpus, star, p, d) == F(gpus, p+d)
        near = {max(1, min(gpus-1, g)) for g in (math.floor(star), math.ceil(star))}
        best = max(rate(gpus, g, p, d) for g in near)
        assert best == max(rate(gpus, g, p, d) for g in range(1, gpus))
        assert best <= F(gpus, p+d)
    star = F(7, 5)
    assert (rate(7, round(star), 1, 4), rate(7, math.ceil(star), 1, 4)) == (1, F(5, 4))
    for gpus, loss in ((2, F(4, 9)), (4, F(1, 6))):
        best = max(rate(gpus, g, 1, 9) for g in range(1, gpus))
        assert 1-best/F(gpus, 10) == loss
    outcomes = set()
    for gpus, p, d in product(range(2, 10), range(1, 8), range(1, 8)):
        rates = [rate(gpus, g, p, d) for g in range(1, gpus)]
        for rc, h in product((F(1, 4), F(1, 2), F(1), F(3, 2)), (F(1, 2), F(1), F(2), F(4))):
            pd = max(min(r, 1/h) for r in rates)
            weak = math.ceil(rc*p)+math.ceil(rc*d) <= gpus and rc*h <= 1
            strict = math.floor(rc*p)+math.floor(rc*d)+2 <= gpus and rc*h < 1
            assert (pd >= rc, pd > rc) == (weak, strict)
            outcomes.add((weak, strict))
    assert outcomes == {(False, False), (True, False), (True, True)}


def flowshop(compute, sends):
    prefill = finish = 0
    for p, x in zip(compute, sends, strict=True):
        prefill += p
        finish = max(prefill, finish)+x
    return finish


def suffix_checks():
    cases = suffix_only = 0
    for n in range(1, 6):
        profiles = list(product(range(3), repeat=n))
        for p, x in product(profiles, repeat=2):
            finish = flowshop(p, x)
            assert finish == max(time+sum(x[i:]) for i, time in enumerate(accumulate(p)))
            suffix = all(sum(x[j:-1]) <= sum(p[j+1:]) for j in range(n-1))
            pairwise = all(a <= b for a, b in zip(x, p[1:]))
            assert (finish == sum(p)+x[-1]) == suffix and (not pairwise or suffix)
            suffix_only += suffix and not pairwise
            cases += 1
    assert (cases, suffix_only) == (66429, 13239)
    p, x = (1, 1, 3), (2, 1, 1)
    assert x[0] > p[1] and flowshop(p, x) == sum(p)+x[-1] == 6
    for n in (48, 61):
        for t, send in ((5, 2), (1, 3)):
            exposed = flowshop([t]*n, [send]*n)-n*t
            assert exposed == send + (n-1)*max(0, send-t)
            assert F(n*send, exposed) == (n if t == 5 else {48: F(144, 97), 61: F(61, 41)}[n])


def quartet(a, b, u, v):
    return (36*a+12*b+v + max(0, u-b, 2*u-a-b, 3*u-2*a-b)
            + 11*max(0, 3*u+v-3*a-b))


def critical_band(p, size):
    return max(F(sum(size[j:-1]), sum(p[j+1:])) for j in range(len(p)-1))


def streaming_experiments():
    title(5, "PD versus colocation and asynchronous layer handoff (18A-B)")
    pd_checks()
    suffix_checks()
    conv = 3*(16+16+48)*128*4
    matrix = 48*128**2
    raw = 4*matrix+conv
    clean = conv+48*(128**2+128*4)
    phase7 = clean+7*48*(2*128*4+4)
    assert (raw, clean, phase7) == (3268608, 933888, 1279296)
    formats = ((36*raw, 12*2176), (36*clean, 12*704), (36*phase7, 12*704), (0, 61*576*2))
    deadlines = ((275, 5058, 14622, 167655), (10801, 25583, 55146, 528158),
                 (9330, 24111, 53674, 526686), (1777, 3554, 7108, 63972))
    print("  G=7 nearest split rate 1 vs optimal 5/4. At p=1,d=9, integer loss 4/9 (44.44%) for G=2, 1/6 for G=4.")
    print("  Integer and link feasibility agree with enumeration for PD wins, ties and losses.")
    print("  Link deadline L_max, 10 ms slack and 10 us startup")
    print("    state                    12.5 GB/s     25 GB/s     50 GB/s    450 GB/s")
    for (floor, slope), ref, label in zip(formats, deadlines, ('QFN raw', 'Epoch-8 clean + H64', 'Epoch-8 phase-7 + H64', 'V3 BF16 MLA')):
        lengths = tuple((band*(10000000-10000)-floor)//slope for band in BANDS)
        assert lengths == ref
        for band, length in zip(BANDS, lengths):
            assert 10000+(floor+slope*length)/band <= 10000000 < 10000+(floor+slope*(length+1))/band
        print(f"    {label:22}" + "".join(f"{x:12,}" for x in lengths))
    print("  66,429 flow shops match suffix iff. (1,1,3)/(2,1,1) finishes at 6. Uniform exposed reductions 48x / 61x.")
    # Exact reported milliseconds for columns 1..3, numerator over
    # 3,515,625 ms for column 4. The recurrence itself works in ns.
    ms = (
        ('11.60107008', '5.82472704', '2.95018496', 10223408),
        ('3.43004160', '2.93187584', '2.91745792', 10211632),
        ('26.68942336', '13.68630272', '10.14083584', 34537264),
        ('10.24569344', '10.01500672', '9.89966336', 34443056),
        ('150.93408768', '78.16848384', '67.68668672', 229048112),
        ('68.52554752', '66.68005376', '65.75730688', 228294448),
        ('577.36897536', '299.25024768', '264.98674688', 895942448),
        ('268.34219008', '260.96021504', '257.26922752', 892927792))
    for j, length in enumerate((1024, 8192, 65536, 262144)):
        a = 32000+16*length
        b = 2*a
        compute = [a, a, a, b]*12
        for i, (gdn, kv) in enumerate(((raw, 2176), (clean, 704), (phase7, 704), (conv+matrix, 704))):
            sizes = [gdn]*3+[kv*length]
            critical = critical_band(compute, sizes*12)
            for column, band in enumerate(BANDS):
                u, v = gdn/band, kv*length/band
                finish = flowshop(compute, [u, u, u, v]*12)
                assert finish == quartet(a, b, u, v)
                assert (finish == sum(compute)+v) == (band >= critical)
                if i < 2:
                    row = ms[2*j+i]
                    reference = F(row[column]) if column < 3 else F(row[column], 3515625)
                    assert finish/10**6 == reference
            if length == 8192 and i < 2:
                assert critical == F((107936, 33472)[i], 3185)
            if length == 1024 and i in (1, 2):
                u, v = F(gdn, 15), F(kv*length, 15)
                backlog = 15*(quartet(a, b, u, v)-sum(compute)-v)
                assert backlog == (0, 11164672)[i-1]
    print("  Quartet formula matches 48-layer recurrence at four lengths and four bandwidths for four formats.")
    print("  L=8,192 critical bandwidth 33.89 -> 10.51 GB/s. At 1,024 / 15 GB/s phase 0 / 7 backlog 0 / 11,164,672 B.")
    return formats, deadlines


def dispatch_checks():
    cases = 0
    gains = set()
    for placement in product(range(4), repeat=8):
        # First treat all four destinations as remote, then make node 0 local.
        nodes = set(placement)
        gains.add(F(8, len(nodes)))
        remote = [n for n in placement if n != 0]
        assert len(set(remote)) <= min(len(remote), 3)
        assert len(set(remote)) == sum(n in nodes for n in (1, 2, 3))
        cases += 1
    assert cases == 65536 and gains == {F(8, n) for n in range(1, 5)}
    assert (min(gains), max(gains)) == (2, 8)
    flat, subtotal = 10*2560*4, 4*2560*16
    assert (flat, subtotal) == (102400, 163840) and F(subtotal, flat) == F(8, 5)


def zipf_trace(experts, k, exponent):
    # Decimal precision separates cumulative boundaries from 53-bit draws.
    # On the discrete grid an offset lies below a boundary iff its integer
    # coordinate lies below the ceiling of that boundary in grid units.
    unit = 1 << 53
    with localcontext() as ctx:
        ctx.prec = 60
        weights = [Decimal(i)**(-Decimal(exponent)) for i in range(1, experts+1)]
        for capped in range(k):
            scale = (k-capped)/sum(weights[capped:])
            if scale*weights[capped] <= 1:
                break
        probs = [min(Decimal(1), scale*w) for w in weights]
        assert abs(sum(probs)-k) < Decimal('1e-55') and probs.count(1) == capped
        ends = [math.ceil(x*unit) for x in accumulate(probs)]
        ends[-1] = k*unit
        means = [sum(probs[::ep])*ep/k for ep in (8, 32, 64)]
    rng = random.Random(18)
    counts = [0]*experts
    for _ in range(4096):
        u = rng.getrandbits(53)
        ids = [bisect_right(ends, u+j*unit) for j in range(k)]
        assert len(set(ids)) == k and ids[-1] < experts
        for expert in ids:
            counts[expert] += 1
    assert sum(counts) == 4096*k
    return counts, means


def replica_peak(counts, owners, eligible):
    # The selected experts share every rank in this pool. Pin other work
    # first, then give each movable assignment to a least-loaded rank.
    ranks = [0]*owners
    flexible = 0
    for i, load in enumerate(counts):
        if i in eligible:
            flexible += load
        else:
            ranks[i % owners] += load
    bound = max(max(ranks), (sum(counts)+owners-1)//owners)
    heapq.heapify(ranks)
    for _ in range(flexible):
        heapq.heapreplace(ranks, ranks[0]+1)
    assert max(ranks) == bound and sum(ranks) == sum(counts)
    return bound


def zipf_checks():
    # Realized rank peaks have denominator 4096*k/EP. Compare the
    # maximum of the *mean* load separately from the realized maximum.
    rows = (
        ('QFN', 512, 10, '1', (7698, 4741, 4330), (150272, 370597, 679759)),
        ('QFN', 512, 10, '1.2', (7308, 4591, 4305), (142282, 358937, 668469)),
        ('V3', 256, 8, '1', (6785, 4547, 4255), (165612, 443487, 830946)),
        ('V3', 256, 8, '1.2', (6352, 4446, 4218), (156901, 432884, 821855)))
    print("  Exact realized straggler ratios, 4,096 tokens, cyclic EP8 / EP32 / EP64")
    for name, experts, k, s, peaks, mean_ref in rows:
        counts, means = zipf_trace(experts, k, s)
        assert tuple(round(x*100000) for x in means) == mean_ref
        fractions = []
        copies = []
        for ep, expected in zip((8, 32, 64), peaks):
            loads = [sum(counts[i::ep]) for i in range(ep)]
            assert sum(loads) == 4096*k and max(loads) == expected
            average = F(4096*k, ep)
            assert average.denominator == 1 and F(max(loads), average) == F(expected*ep, 4096*k)
            fractions.append(f"{max(loads)}/{average}")
            if name == 'QFN' and s == '1':
                copies.append(replica_peak(counts, ep, range(4)))
        if copies:
            assert copies == [5120, 1839, 1497]
        print(f"    {name:3}  s={s:3}   " + "   ".join(fractions))
    return rows[0][2], rows[-1][2]


def restricted_v3():
    # A separate V3 trace uses contiguous node/rank ownership. Each node
    # scores its best two experts, then top eight come from four winning nodes.
    results = []
    for exponent in (1, 1.2):
        rng = random.Random(18)
        weights = [i**-exponent for i in range(1, 257)]
        counts = [0]*256
        flat = dedup = 0
        for token in range(4096):
            scores = [w / -math.log(1-rng.random()) for w in weights]
            ordered = [sorted(range(start, start+32), key=scores.__getitem__, reverse=True)
                       for start in range(0, 256, 32)]
            nodes = sorted(ordered, key=lambda ids: scores[ids[0]]+scores[ids[1]], reverse=True)[:4]
            chosen = sorted((e for ids in nodes for e in ids[:8]), key=scores.__getitem__, reverse=True)[:8]
            remote = [e//32 for e in chosen if e//32 != token % 8]
            assert len(set(e//32 for e in chosen)) <= 4
            flat += len(remote)
            dedup += len(set(remote))
            for e in chosen:
                counts[e] += 1
        peaks, copies = [], []
        for ep in (8, 32, 64):
            group = 256//ep
            peaks.append(max(sum(counts[i:i+group]) for i in range(0, 256, group)))
            node_peaks = []
            for start in range(0, 256, 32):
                loads = counts[start:start+32]
                # Only the first node owns any of the four copied experts.
                pinned = loads.copy()
                if start == 0:
                    pinned[:4] = [0]*4
                busiest = max(sum(pinned[i:i+group]) for i in range(0, 32, group))
                node_peaks.append(max(busiest, math.ceil(F(sum(loads), ep//8))))
            copies.append(max(node_peaks))
        results.append((peaks, copies, flat, dedup))
    assert results == [([20526, 12257, 8582], [20526, 5132, 3675], 28773, 11774),
                       ([23429, 15056, 10641], [23429, 5858, 4415], 28709, 10242)]
    return results[-1][0][-1], results[-1][1][-1]


def routing_checks():
    # Enumerate feasible splits of the copied expert's integer work.
    peaks = []
    for copied in range(3):
        loads, owners = (6, 5, 5), (0, 1, 1)
        options = []
        for moved in range(loads[copied]+1):
            ranks = [6, 10]
            ranks[owners[copied]] -= moved
            ranks[1-owners[copied]] += moved
            options.append(max(ranks))
        peaks.append(min(options))
    assert peaks == [10, 8, 8]
    for q1, q2, warm, cold in product(range(5), range(5), range(1, 5), range(1, 5)):
        assert (q1+warm < q2+cold) == (q1-q2 < cold-warm)
    cold, hit = 10**2, 8
    suffix, incremental = (10-hit)**2, cold-hit**2
    assert cold-incremental == 64 < 80 < 96 == cold-suffix

    def convoy(always_warm):
        # Time is integral in quarter-service units, including all tie decisions.
        free, assigned = [0, 0], [0, 0]
        max_wait = 0
        for t in range(0, 3001, 3):
            wait = [max(v-t, 0) for v in free]
            node = 0 if always_warm or wait[0]+4 <= wait[1]+8 else 1
            free[node] = t+wait[node]+(4, 8)[node]
            assigned[node] += 1
            max_wait = max(max_wait, wait[node])
        return assigned, F(wait[0], 4), F(max_wait, 4)

    assert convoy(True) == ([1001, 0], 250, 250)
    assert convoy(False) == ([752, 249], 1, 1)
    def schedule(first):
        a, b = (2, 3), (4, 100)
        free = [0, 0]
        free[first] = a[first]
        return a[first], min(free[i]+b[i] for i in range(2))

    greedy, other = schedule(0), schedule(1)
    assert (greedy, other) == ((2, 6), (3, 4))
    assert (sum(greedy)/2, max(greedy), sum(other)/2, max(other)) == (4, 6, 3.5, 4)


def expert_experiments():
    title(6, "DeepEP dispatch, stragglers, replica placement and warm-cache routing (18C)")
    dispatch_checks()
    print("  All 65,536 placements satisfy dispatch cardinality. Eight remote experts on four nodes give 2x..8x.")
    print("  Four 128-bit combine subtotals cost 163,840 B vs 102,400 B for ten FP32 terms.")
    active_counts = zipf_checks()
    peak, reduced = restricted_v3()
    routing_checks()
    print("  Copying load 6 vs either 5 gives peak 10 vs 8. QFN top-four replicas reduce peaks to 5,120 / 1,839 / 1,497.")
    print(f"  Four-node V3 Zipf-1.2 at EP64 peaks at {peak:,} assignments, or {reduced:,} with home-node top-four replicas.")
    print("  Warm iff queue gap < service saving. Quadratic savings 64 < wait 80 < 96 reverse the decision.")
    print("  Over 1,001 arrivals, maximum wait is 250 always warm and 1 with earliest completion (752 warm, 249 cold).")
    print("  A=(2,3), B=(4,100) give completions (2,6) vs (3,4), mean 4 vs 3.5, makespan 6 vs 4.")
    return active_counts


def summary(mla, gaussian, masks, branches, handoff, experts):
    title(7, "End-to-end Tracks 16-18 summary cross-check")
    compact, before, after = mla
    image, prompt, savings, waves = branches
    formats, deadlines = handoff
    (raw, per_token), (_, h64), _, (v3_floor, v3_slope) = formats
    assert v3_floor == 0 and v3_slope == 61*compact == 70272
    assert deadlines[-1][-1] == BANDS[-1]*(10000000-10000)//(61*compact)
    assert image == raw and savings == 7*prompt*per_token
    assert raw+per_token*1024 == (36*3268608+12*2176*1024)
    assert masks[0] == 8*masks[2] == 4*masks[1] and 8*masks[0] == VOCAB
    # Cost a full wave's grammar masks at the same strict stopping boundaries
    # as the recurrent images, then route one token per launched chain.
    qfn_k, v3_k = experts
    assert 8*(raw+masks[0]) == 941607424
    assert waves[2]*qfn_k < waves[-1]*qfn_k == 640 and waves[-1]*v3_k == 512
    assert gaussian[0] > gaussian[-1] and before[1] > after[1] and before[2] < after[2]
    print(f"  MLA gives {compact:,} B/layer-token and {v3_slope:,} B/token on the 61-layer link.")
    print(f"  QFN handoff and branch ledgers agree on {raw:,} fixed B and {per_token:,} raw / {h64:,} H64 B/token.")
    print(f"  Shared prompt eliminates {savings:,} QSA B across eight branches. Eight mutable GDN images plus masks cost 941,607,424 B.")
    print(f"  At one QFN routed token per chain, W=8 / 32 expects {float(waves[2]*qfn_k):.2f} / 640 expert assignments.")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN MLA, constrained decoding and disaggregated serving | synthetic witnesses | logical bytes")
    mla = mla_experiments()
    gaussian = format_experiments()
    masks = constrained_experiments()
    branches = reasoning_experiments()
    handoff = streaming_experiments()
    experts = expert_experiments()
    summary(mla, gaussian, masks, branches, handoff, experts)
    print("\nPASS  All seven sections verified.")


if __name__ == "__main__":
    main()
