#!/usr/bin/env python3
"""Deterministic QFN projection witnesses. Run with assertions on Python 3.10+.

Synthetic operands, including sparse and repeated blocks, exercise both paths
of each decision. Ledgers price the stated dense shapes at two ops per MAC.
Bytes are ideal weight payload or the specified buffer accesses at TP1.
"""
import math
import random
import statistics
import struct
from fractions import Fraction as F
from itertools import combinations, product
from operator import mul


H, Q, KV, D, ROT = 2560, 24, 2, 256, 64
IQ, IK, ID, POOL = 4, 1, 128, 4
GK, GV, GD = 16, 48, 128
N, GROUP = Q * D, Q // KV
QKV_GDN = (2 * GK + GV) * GD
QSA = 2 * N + 2 * KV * D + (IQ + IK) * ID
GDN = QKV_GDN + GV * GD + 2 * GV
STD_H, STD_Q, STD_KV, STD_D = 4096, 32, 8, 128
STD = (STD_Q + 2 * STD_KV) * STD_D
GEOMETRY = (("QSA", QSA, H), ("GDN", GDN, H), ("W_O", H, N),
            ("GQA", STD, STD_H))
EPS = 1e-6


def dot(a, b):
    assert len(a) == len(b)
    return sum(map(mul, a, b), 0)


def mv(w, x):
    return [dot(row, x) for row in w]


def mm(a, b):
    cols = list(zip(*b))
    return [mv(cols, row) for row in a]


def diff(a, b):
    return [x - y for x, y in zip(a, b, strict=True)]


def norm(x):
    return math.sqrt(dot(x, x))


def norm_inf(x):
    return max(map(abs, x))


def rms(x, eps=EPS):
    divisor = math.sqrt(dot(x, x) / len(x) + eps)
    return [v / divisor for v in x]


def softmax(z):
    top = max(z)
    weights = [math.exp(v - top) for v in z]
    total = math.fsum(weights)
    return [v / total for v in weights]


def sigmoid(x):
    e = math.exp(-abs(x))
    return (1 if x >= 0 else e) / (1 + e)


def bf16(x):
    """Direct binary64 to BF16 nearest/even, including gradual underflow."""
    if not math.isfinite(x) or x == 0:
        return x
    if abs(x) >= 2**128:
        return math.copysign(math.inf, x)
    step = max(math.frexp(abs(x))[1] - 8, -133)
    rounded = math.ldexp(round(math.ldexp(abs(x), -step)), step)
    return math.copysign(rounded if rounded < 2**128 else math.inf, x)


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def half(x):
    return struct.unpack('<e', struct.pack('<e', x))[0]


def title(number, name):
    print(f"\n{number}. {name}")


def factorization():
    title(1, "Exact factorization and shared-input fan-out")
    assert (QSA, GDN, N, STD, QKV_GDN) == (13952, 16480, 6144, 6144, 10240)
    print("  BF16 projection    shape       strict rank cutoff   max r    bytes saved")
    for (name, m, n), (last, saving) in zip(
            GEOMETRY, ((2163, 3328), (2215, 30400), (1807, 1024), (2457, 12288))):
        cutoff = F(m*n, m+n)
        r = math.ceil(cutoff) - 1
        saved = 2 * (m*n - r*(m+n))
        assert (r, saved) == (last, saving) and r < cutoff <= r+1
        assert 2*(r+1)*(m+n) >= 2*m*n
        print(f"  {name:5} {m:6} x {n:<5} {str(cutoff):>19} {r:7} {saved:14,}")
    # Two sibling matrices with one common input-side basis. A nonsingular
    # two-column minor of the stack also lower bounds any exact shared width.
    c = ((1, 0, 1), (0, 1, -1))
    a = ((1, 2), (-1, 0), (3, 1))
    w = [mv(list(zip(*c)), row) for row in a]
    assert w[0][0]*w[1][1] - w[0][1]*w[1][0] != 0
    for x in product((-1, 0, 1), repeat=3):
        assert mv(w, x) == mv(a, mv(c, x))
    # Column j of this full-size W_O is e_(j mod H). The first H columns
    # are the identity. Each remaining column gives an independent difference.
    columns = [i % H for i in range(N)]
    assert columns[:H] == list(range(H)) and all(0 <= j < H for j in columns)
    assert all(columns[j] == columns[j-H] for j in range(H, N))
    assert N-H == 3584 and F(N-H, N) == F(7, 12)
    print(f"  Full-row-rank W_O nullity {N-H}/{N} ({100*(N-H)/N:.2f}%), "
          "coordinate axes in witness kernel 0")


def hadamard(x):
    """Orthonormal Walsh-Hadamard transform, symmetric and self-inverse."""
    y, width = list(x), 1
    while width < len(y):
        for j in range(0, len(y), 2*width):
            for i in range(j, j+width):
                a, b = y[i], y[i+width]
                y[i], y[i+width] = a+b, a-b
        width *= 2
    return [v / math.sqrt(len(y)) for v in y]


def rope(x, position):
    y = list(x)
    for j in range(ROT//2):
        theta = position * 1e7**(-2*j/ROT)
        c, s = math.cos(theta), math.sin(theta)
        a, b = x[j], x[j+ROT//2]
        y[j], y[j+ROT//2] = c*a-s*b, s*a+c*b
    return y


def rank_one(w, balance=False):
    """Best right singular line for a two-column matrix, then restore scales."""
    rows = [[v/norm(row) for v in row] for row in w] if balance else w
    a, b = zip(*rows)
    aa, ab, bb = dot(a, a), dot(a, b), dot(b, b)
    if ab == 0:
        assert aa != bb
        axis = (1, 0) if aa > bb else (0, 1)
    else:
        theta = math.atan2(2*ab, aa-bb)/2
        axis = (math.cos(theta), math.sin(theta))
    return [[dot(row, axis)*v for v in axis] for row in w]


def svd_direction():
    # Unequal row scales in a full head. The leading eigenvector of the
    # unweighted Gram changes after row equilibration. Compare prepared logits.
    tilted = rank_one([(3, 3), (-1, 1)])
    assert norm(diff(tilted[0], (3, 3))) < 1e-14 and norm(tilted[1]) < 1e-14
    w = [(9, 0)]*(D//4) + [(0, 1)]*(3*D//4)
    tokens = [(1/32, -1), (1/64, 1), (-1/32, 1), (1/32, 1)]
    def logits(weight):
        z = [rope(rms(mv(weight, x)), i) for i, x in enumerate(tokens)]
        return [dot(q, k)/math.sqrt(D) for i, q in enumerate(z) for k in z[:i+1]]
    ref = logits(w)
    errors = [norm(diff(logits(rank_one(w, b)), ref))/math.sqrt(len(ref))
              for b in (False, True)]
    assert errors[0] > 5 and errors[1] < 1
    three = [(9, 0), (0, 1), (0, 1)]
    x = (1, .01)
    ref = rms(mv(three, x), 0)
    reversal = [norm(diff(rms(mv(rank_one(three, b), x), 0), ref))
                for b in (False, True)]
    assert [round(v, 5) for v in reversal] == [.00272, 2.44756]
    print(f"  Ordinary / row-normalized SVD logit RMSE {errors[0]:.5f} / {errors[1]:.5f}"
          f", three-row reversal {reversal[0]:.5f} / {reversal[1]:.5f}")


def algebra():
    title(2, "Gauge folds, RoPE and RMSNorm")
    rng = random.Random(209)
    # Work in a four-dimensional input restriction of each shared V bank.
    values = [[[rng.randrange(-4, 5) for _ in range(D)] for _ in range(4)]
              for _ in range(KV)]
    folded = [[hadamard(col) for col in bank] for bank in values]
    tokens = [[rng.randrange(-3, 4) for _ in range(4)] for _ in range(3)]
    errors = [0., 0., 0.]
    for h in range(Q):
        o = [rng.randrange(-4, 5) for _ in range(D)]
        p = (1/8, (h % 6+1)/8, (6-h % 6)/8)
        def context(bank):
            v = [mv(list(zip(*bank[h//GROUP])), x) for x in tokens]
            return [dot(p, column) for column in zip(*v)]
        u, v = context(values), context(folded)
        for i, gate in enumerate(([1]*D, [(h+1)/32]*D, [j % 8/8 for j in range(D)])):
            y = dot(o, list(map(mul, gate, u)))
            z = dot(hadamard(o), list(map(mul, gate, v)))
            errors[i] = max(errors[i], abs(y-z))
    assert errors[:2] == [0, 0] and errors[2] > 1
    rotation, diagonal = [[1, 1], [1, -1]], [[1, 0], [0, .25]]
    commutator = [diff(a, b) for a, b in zip(mm(diagonal, rotation), mm(rotation, diagonal))]
    assert commutator == [[0, .75], [-.75, 0]]
    print(f"  Hadamard max head error, ungated / scalar / elementwise "
          f"{errors[0]:.1f} / {errors[1]:.1f} / {errors[2]:.3f}")

    q, k = (rms([rng.randrange(-8, 9) for _ in range(D)]) for _ in range(2))
    gq, gk = ([2.**rng.randrange(-2, 3) for _ in range(D)] for _ in range(2))
    prep = lambda x, g, pos: rope(list(map(mul, x, g)), pos)
    old = dot(prep(q, gq, 7), prep(k, gk, 19))
    joint = [v*(gk[i] if i >= ROT else 1) for i, v in enumerate(gq)]
    new = dot(prep(q, joint, 7), prep(k, gk[:ROT]+[1]*(D-ROT), 19))
    # Quarter turn applied to D(2,3)e1 versus D(2,3) applied after it.
    rotate = lambda a: (-a[1], a[0])
    assert diff(rotate((2, 0)), list(map(mul, (2, 3), rotate((1, 0))))) == [0, -1]
    assert new == old and F(D-ROT, D) == F(3, 4) and KV*(D-ROT) == 384
    print(f"  NoPE logit error {abs(old-new):.1f}, {KV*(D-ROT)} key gains/token saved "
          "(75%), rotary commutator norm 1")
    for eps in (0., EPS, 1.):
        assert rms([v/4 for v in q], eps) == rms(q, 16*eps)
    kept, dropped = rms([.5], 1)[0], rms([1], 1)[0]
    radial = norm(diff(rms(q, 0), rms([2*v for v in q], 0)))
    assert kept == 1/math.sqrt(5) < dropped == 1/math.sqrt(2) and radial == 0
    print(f"  Divisor transport exact, positive-epsilon witness {kept:.6f} / {dropped:.6f}, "
          f"epsilon-zero radial error {radial:.1f}")
    svd_direction()


def final_prefill(rows, last_only):
    # Earlier queries have no downstream consumer on a last-logit-only run.
    # Every row still publishes its K, V and raw index key.
    keys, values, raw, outputs = [], [], [], []
    for t, x in enumerate(rows):
        keys.append(rms((x[0]+x[1], x[2]-x[3])))
        values.append((x[0]-x[3], x[1]+x[2]))
        raw.append(x[1]-2*x[3])
        if last_only and t+1 < len(rows):
            continue
        pools = [sum(raw[j:j+POOL])/POOL for j in range(0, len(raw)-POOL+1, POOL)]
        # Small top-two indexer keeps the final row dependent on earlier pools.
        ids = sorted(range(len(pools)), key=lambda i: (-max(0, x[0]*pools[i]), i))[:2]
        live = sorted(i*POOL+j for i in ids for j in range(POOL))
        live.extend(range(len(pools)*POOL, t+1))
        q = rms((x[1]-x[0], x[2]+x[3]))
        p = softmax([dot(q, keys[i])/math.sqrt(2) for i in live])
        u = [dot(p, [values[i][j] for i in live])*sigmoid(x[j]) for j in range(2)]
        outputs.append(mv(((3, 2), (-1, 4)), u))
    return outputs, (keys, values, raw)


def q8(block, bounded):
    top = max(map(abs, block))
    if not top:
        return (1. if bounded else 0.), [0]*len(block)
    s = half(min(65504, max(2.**-24, top/127))) if bounded else f32(top/127)
    inv = f32(1/s if bounded else 127/top)
    return s, [max(-127, min(127, round(f32(v*inv)))) for v in block]


def audit():
    title(3, "Linear commutation and dead projections (Llaminar b175b9e5)")
    rng = random.Random(347)
    x = [[rng.randrange(-4, 5) for _ in range(H)] for _ in range(POOL)]
    w = [[rng.randrange(-2, 3) for _ in range(H)] for _ in range(ID)]
    mean = lambda rows: [sum(col)/len(rows) for col in zip(*rows)]
    before, after = mean([mv(w, row) for row in x]), mv(w, mean(x))
    saved = (POOL-1)*2*H*ID
    assert before == after and saved == 1966080
    print(f"  Four-token raw index pool error {norm(diff(before, after)):.1f}, "
          f"{POOL}x fewer projection ops, {saved:,} saved/pool")
    rows = [[rng.randrange(-4, 5) for _ in range(4)] for _ in range(19)]
    full, cache = final_prefill(rows, False)
    last, cache2 = final_prefill(rows, True)
    dead = 3*2*H*N
    assert len(full) == len(rows) and last == full[-1:] and cache == cache2
    assert dead == 94371840 and any(last[0])
    print(f"  L=47 last-logit prefill, final row diff {norm(diff(last[0], full[-1])):.1f}, "
          f"{dead:,} ops/dead row")
    def accumulate(weights, row, prefix=0.):
        for a, b in zip(weights, row, strict=True):
            prefix = f32(prefix + a*b)
        return prefix
    emb = rms(rows[0])
    we, wh = [rng.random() for _ in emb], [rng.random() for _ in emb]
    prefix = accumulate(we, emb)
    dense = [accumulate(we+wh, emb+r) for r in rows[1:5]]
    shared = [accumulate(wh, r, prefix) for r in rows[1:5]]
    mtp = (4-1)*2*H**2
    assert dense == shared and len(set(shared)) == 4 and mtp == 39321600
    print(f"  MTP shared FP32 accumulator prefix, 4-branch diff {norm(diff(shared,dense)):.1f}, "
          f"{mtp:,} ops/token")

    block = [(-1)**j*(2.**-25)*j/31 for j in range(32)]
    for bounded in (False, True):
        s, codes = q8([0.]*32, bounded)
        assert s == int(bounded) and not any(codes)
        assert dot(codes, range(32))*s == 0
    s, codes = q8(block, True)
    assert s == 2**-24 and not any(codes) and any(q8(block, False)[1])
    assert q8([-2**-25, 2**-25, f32(2**-25*(1+2**-23))], True)[1] == [0, 0, 1]
    primary = [(-1)**j*j for j in range(31)] + [127]
    s, codes = q8(primary, True)
    residual = [f32(v-f32(s*c)) for v, c in zip(primary, codes)]
    s1, correction = q8(residual, True)
    weights = list(range(-16, 16))
    base = f32(s*dot(codes, weights))
    assert base != 0 and not any(residual) and not any(correction)
    assert f32(base+s1*dot(correction, weights)) == base
    ops, payload, correction_ops = 2*32*H, (32+2)*H, 2*32*QKV_GDN
    assert (ops, payload, correction_ops) == (163840, 87040, 655360)
    print(f"  QSA/GDN zero K32 {ops:,} ops, {payload:,} Q8_0 B/traversal, "
          "bounded amax <= 2^-25 emits zero codes")
    print(f"  TwoTermQ8 zero residual {correction_ops:,} ops, 0 weight B saved")
    blocks = H//32
    trig = ROT*Q-ROT//2
    trip, repeats = 2*4*GV*GD, GV*(GD//16-1)
    assert (blocks, 4*H, 36*blocks, trig, trip, repeats) == (80, 10240, 2880, 1504, 49152, 336)
    print(f"  CPU duplicate Q8_1 {blocks} blocks ({4*H:,} read + {36*blocks:,} write B), "
          f"ROCm shared RoPE saves {trig:,} sin/cos pairs")
    print(f"  GDN readout write/read {trip:,} B/row, {repeats} repeated decay/beta pairs")


def budget_prefix(bounds, budget):
    """Exact sum of dyadic channel bounds. Keep index order for ties."""
    spent, selected = F(0), set()
    for i in sorted(range(len(bounds)), key=bounds.__getitem__):
        charge = F(bounds[i])
        if spent+charge > budget:
            break
        spent += charge
        selected.add(i)
    return selected, spent


def int4_row(z):
    # BF16 W_g on x=e0. Each 128-weight block has a 7 and small nonzero
    # off-axis weights. Equal entries let us evaluate the full residual norm
    # by multiplicity. FP16 scales match the packed per-block byte ledger.
    def block(first):
        scale = half(max(7., abs(first))/7)
        approx = lambda v: max(-7, min(7, round(v/scale)))*scale
        squared = ((first-approx(first))**2 + (7-approx(7))**2
                   + 126*(.125-approx(.125))**2)
        return approx(first), squared
    coarse, sq = block(z)
    squared = sq+(H//128-1)*block(.125)[1]
    radius = f32(math.sqrt(squared))
    if radius*radius < squared:
        word = struct.unpack('<I', struct.pack('<f', radius))[0]
        radius = struct.unpack('<f', struct.pack('<I', word+1))[0]
    assert radius*radius >= squared
    assert abs(z-coarse) <= radius
    return bf16(sigmoid(coarse-radius)), bf16(sigmoid(coarse+radius)), radius


def qsa_pruning():
    rng = random.Random(0)
    # Match the reported marginal mean only. Head correlations are controlled
    # by layout. The same dyadic convex value mixtures serve both gate layouts.
    samples = [rng.betavariate(.60, .60*(1-.116)/.116) for _ in range(N)]
    logits = [bf16(math.log(s/(1-s))) for s in samples]
    gates = [bf16(sigmoid(z)) for z in logits]
    mean = statistics.mean(gates)
    assert abs(mean-.116) < .0005 and min(gates) > 0
    contexts, maxima = [], []
    for h in range(Q):
        p = (h+1)/32
        bank = [(-1)**(j+h//GROUP) for j in range(D)]
        contexts.extend([p*v+(1-p)*(-v) for v in bank])
        maxima.extend([abs(v) for v in bank])
    # Output rows repeat these two patterns. Every column infinity norm is 1/64.
    output = [[(-1)**(j//stride)/64 for j in range(N)] for stride in (1, 3)]
    costs = [max(abs(o[j]) for o in output)*maxima[j] for j in range(N)]
    def replay(g, closed):
        y = [c*s for c, s in zip(contexts, g)]
        return norm_inf(diff(mv(output, y), mv(output, [0 if i in closed else v
                                                        for i, v in enumerate(y)])))
    def counts(mask):
        return (len(mask), sum(all(i in mask for i in range(j, j+D)) for j in range(0, N, D)),
                sum(all(i in mask for i in range(j, j+64)) for j in range(0, N, 64)))
    print(f"  QSA synthetic gate mean {mean:.5f}, {sum(g < .01 for g in gates)}/{N} below .01, "
          "zero exact closures")
    for budget in (F(1, 1000), F(1, 20)):
        results = []
        for g in (gates, sorted(gates)):
            mask, spent = budget_prefix(list(map(mul, g, costs)), budget)
            assert replay(g, mask) <= spent <= budget
            results.append(counts(mask))
        mixed, grouped = results
        assert mixed[0] == grouped[0] > 0 and mixed[1:] == (0, 0)
        assert grouped[2] == grouped[0]//64 and grouped[1] == grouped[0]//D
        if budget == F(1, 20):
            assert grouped[1] > 0
        print(f"  Budget {float(budget):.3f}, mixed / grouped (channels, heads, 128-B lines per row) "
              f"{mixed} / {grouped}")

    intervals = [int4_row(z) for z in logits]
    lo, hi, radii = zip(*intervals)
    assert all(l <= g <= u for l, g, u in zip(lo, gates, hi))
    budget = F(1, 1000)
    early, spent = budget_prefix(list(map(mul, hi, costs)), budget)
    live = [i for i in range(N) if i not in early]
    refine = [i for i in live if lo[i] != hi[i]]
    resolved = list(lo)
    for i in refine:
        resolved[i] = bf16(sigmoid(logits[i]))
    assert all(resolved[i] == gates[i] for i in live)
    # Retain the charge for early decisions when exact gates become available.
    more, extra = budget_prefix([costs[i]*resolved[i] for i in live], budget-spent)
    closed = early.union(live[i] for i in more)
    c, h, _ = counts(closed)
    assert replay(gates, closed) <= spent+extra <= budget
    payload = N*(H//2 + 2*(H//128) + 4)
    saved = 2*H*(c+D*h+N-len(refine))
    flop_change = 2*N*H - saved - 4*2048*D*h
    byte_change = payload - saved
    radius = statistics.median(radii)
    assert payload == 8134656 and radius > 5 and len(refine) > .99*N
    assert flop_change > 0 and byte_change > 0
    print(f"  INT4-first median radius {radius:.3f}, {len(refine)}/{N} refined, "
          f"+{flop_change:,} FLOPs, +{byte_change:,} weight/metadata B vs dense")


def state_checks():
    rng = random.Random(185)
    weights = [[rng.randrange(-4, 5)/16 for _ in range(GD)] for _ in range(3)]
    gamma = [1+j % 4/4 for j in range(GD)]
    gates = [sigmoid(rng.uniform(-8, 1)) for _ in range(GD)]
    wg = [[a*b*c for a, b, c in zip(row, gamma, gates)] for row in weights]
    cap = math.sqrt(GD)*max(map(norm, wg))
    # No state or value envelope is used. Align a readout with the largest
    # weighted row to attain the Cauchy-Schwarz bound at epsilon zero.
    best = max(wg, key=norm)
    for scale in (0, 1e-8, 1, 1e8):
        u = [scale*rng.uniform(-1, 1) for _ in range(GD)]
        nu = rms(u)
        assert dot(nu, nu) <= GD*(1+1e-14) and norm_inf(mv(wg, nu)) <= cap
    assert math.isclose(norm_inf(mv(wg, rms(best, 0))), cap, rel_tol=1e-14)
    # One closed stored sigmoid followed by strictly subunit rational decays.
    m = 10**6
    state = F(1, 2)*F(1, 2)*(4*m)
    assert bf16(sigmoid(-93)) == 0 and state == m
    for n in range(1, 201):
        if n > 1:
            state *= 1-F(1, n*n)
        assert state == F(m*(n+1), 2*n) >= F(m, 2)
    # A 2x2 active state block. Compare the bytes at *every* step while
    # independently executing identical FP32 updates with optional readout.
    samples = [[rng.uniform(-1, 1) for _ in range(6)] for _ in range(40)]
    def trace(prune):
        state, history, readouts = [[0., 0.], [0., 0.]], [], []
        for i, (k0, k1, v0, v1, q0, q1) in enumerate(samples):
            k, v = [k0, k1], [v0, v1]
            t = [[f32(.875*s) for s in row] for row in state]
            delta = [f32(.5*(value-dot(k, col))) for value, col in zip(v, zip(*t))]
            state = [[f32(s+ki*d) for s, d in zip(row, delta)] for row, ki in zip(t, k)]
            history.append(struct.pack('<4f', *state[0], *state[1]))
            gate = 0 if i % 3 == 0 else .5
            if prune and gate == 0:
                readouts.append([0., 0.])
            else:
                u = mv(zip(*state), (q0, q1))
                readouts.append([gate*a for a in rms(u)])
        return history, readouts
    baseline = trace(False)
    assert baseline == trace(True) and len(set(baseline[0])) == len(samples)
    taps = (0, 1, 0, 0)
    conv = lambda rows: [dot(taps, ([0]*3+rows)[i:i+4][::-1]) for i in range(len(rows))]
    good, corrupt = conv([2, 0]), conv([0, 0])
    assert good == [0, 2] and corrupt == [0, 0]
    assert 2*sigmoid(2) != 0  # The difference survives the post-convolution SiLU.
    print(f"  GDN RMS sphere cap {cap:.6f} attained, state-write gap at n=200 {float(state):,.0f} "
          ">= M/2, 40/40 state snapshots bit-identical with readout pruning")
    print(f"  Raw-Q omission changes next lag-1 convolution by {good[1]-corrupt[1]}")


def gates_and_state():
    title(4, "Gate-first certificates and state-omission refutations")
    high = math.log(511)
    low = -math.log(2**134-1)
    assert 6.21875 < high <= 6.25 and -93 <= low < -92.5
    for z in (6.21875, 6.25, -93, -92.5, -8):
        assert bf16(z) == z
    assert bf16(1-2**-9) == 1 and bf16(2**-134) == 0
    assert bf16(2**128-2**119) == math.inf and bf16(-1e308) == -math.inf
    assert bf16(sigmoid(6.21875)) == 1-2**-8 and bf16(sigmoid(-92.5)) == 2**-133
    stored = [bf16(sigmoid(z)) for z in (6.25, -93, -8)]
    assert stored == [1., 0., .000335693359375] and math.copysign(1, stored[1]) == 1
    delta = -3/1024
    assert abs(delta) < 1/256 and bf16(1+delta) == .99609375
    print(f"  BF16 sigmoid at (6.25, -93, -8) = ({stored[0]}, +{stored[1]}, {stored[2]})")
    print(f"  Residual 1 - 3/1024 rounds to {bf16(1+delta)} despite |delta| < 1/256")
    qsa_pruning()
    state_checks()
    items = ((10, 60), (20, 100), (30, 120))
    left, greedy = 50, 0
    for charge, gain in sorted(items, key=lambda item: F(*item)):
        if charge <= left:
            left -= charge
            greedy += gain
    optimal = max(sum(v for _, v in chosen) for k in range(4) for chosen in combinations(items, k)
                  if sum(c for c, _ in chosen) <= 50)
    assert (greedy, optimal) == (160, 220)
    print(f"  Indivisible knapsack, ratio-greedy / optimum {greedy} / {optimal}")


def mgs(rows, limit):
    """Pivoted modified Gram-Schmidt. Exclude the largest eighth only as pivots."""
    b = len(rows)
    residual = [list(row) for row in rows]
    norms = [dot(row, row) for row in residual]
    trim = b//8 if b >= 16 else 0
    eligible = sorted(range(b), key=lambda i: (norms[i], i))[:b-trim]
    basis, coeff = [], [[] for _ in rows]
    for _ in range(min(b, limit)):
        if not eligible:
            break
        p = max(eligible, key=norms.__getitem__)
        if norms[p] == 0:
            break
        eligible.remove(p)
        length = math.sqrt(norms[p])
        q = [x/length for x in residual[p]]
        basis.append(q)
        for i, row in enumerate(residual):
            c = dot(row, q)
            coeff[i].append(c)
            e = [v-c*a for v, a in zip(row, q)]
            residual[i], norms[i] = e, dot(e, e)
    return basis, coeff, norms


def planted(batch):
    # Exactly representable orthonormal Walsh modes. Redundant anchors keep
    # eight clean pivots available after trimming. Other rows mix the modes.
    rng = random.Random(410)
    modes = [[(-1)**((i & j).bit_count())/8 for j in range(64)] for i in range(20)]
    rows = []
    for i in range(batch):
        if i < 4:
            row = [16*v for v in modes[8+i]]
        elif i < 36:
            row = [4*v for v in modes[i % 8]]
        else:
            weights = [rng.randrange(-4, 5)/8 for _ in range(8)]
            row = [dot(weights, col)+v/4096 for col, v in zip(zip(*modes[:8]), modes[12+i % 8])]
        rows.append(row)
    return rows


def projection_cost(b, m, n, r, s):
    build = 2*b*n + r*(6*b*n+n+1)
    dense = 2*b*m*n
    fast = build + 2*(r+s)*m*n + 2*(b-s)*m*r
    priced = F(build, dense) + F(r+s, b) + (1-F(s, b))*F(r, n)
    assert F(fast, dense) == priced and (fast < dense) == (priced < 1)
    return dense, fast, build


def spread_rows(rows, width):
    """Isometrically spread dyadic modes across the physical input columns."""
    blocks, rest = divmod(width, len(rows[0]))
    assert rest == 0
    scales = [1.]
    while len(scales)+3 <= blocks:
        largest = max(scales)
        scales.remove(largest)
        scales.extend([largest/2]*4)
    scales.extend([0.]*(blocks-len(scales)))
    assert dot(scales, scales) == 1
    return [[s*v for s in scales for v in row] for row in rows]


def prefill_batch(rows, m, n):
    # W applies 4x4 orthogonal blocks, then crops or zero-extends to m.
    # A basis vector in the first block attains its exact operator norm one.
    # The implementation elides identically zero output coordinates.
    def project(x):
        y = []
        for j in range(0, min(m, len(x)), 4):
            a, b, c, d = x[j:j+4]
            y.extend(((a+b+c+d)/2, (a-b+c-d)/2, (a+b-c-d)/2, (a-b-c+d)/2))
        return y
    b = len(rows)
    assert len(rows[0]) <= n and len(rows[0]) % 4 == 0
    basis, coeff, sq = mgs(rows, 8)
    r = len(basis)
    assert all(dot(u, v) == int(i == j) for i, u in enumerate(basis) for j, v in enumerate(basis))
    for x, c, tracked in zip(rows, coeff, sq):
        e = diff(x, mv(zip(*basis), c))
        assert dot(e, e) == tracked
    promoted = [i for i in range(b) if sq[i] > .003**2]
    dense, fast, build = projection_cost(b, m, n, r, len(promoted))
    ref = [project(x) for x in rows]
    fallback = fast >= dense
    if fallback:
        y = [project(x) for x in rows]
        work = dense+build
    else:
        packed = [project(x) for x in basis+[rows[i] for i in promoted]]
        direct = dict(zip(promoted, packed[r:]))
        cols = list(zip(*packed[:r]))
        y = [direct[i] if i in direct else mv(cols, c) for i, c in enumerate(coeff)]
        work = fast
    errors = [dot(v, v) for v in (diff(a, z) for a, z in zip(y, ref))]
    violations = sum(e > (0 if fallback or i in promoted else sq[i]) for i, e in enumerate(errors))
    assert violations == 0 and all(errors[i] == 0 for i in promoted)
    return r, promoted, fallback, dense, work, math.sqrt(max(errors)), violations


def subspace():
    title(5, "Certified prefill activation subspaces")
    # After the largest pivot, the second-longest row nearly vanishes.
    # Residual-norm pivoting must pick the independent third row next.
    probe = [[4., 0., 0.], [3., .25, 0.], [0., 1., 1.]]
    basis, coeff, sq = mgs(probe, 2)
    assert basis[0] == [1, 0, 0] and math.isclose(basis[1][2], 1/math.sqrt(2))
    assert math.isclose(sq[1], 1/32) and dot(basis[0], basis[1]) == 0
    assert all(math.isclose(norm(diff(row, mv(zip(*basis), c))), math.sqrt(rem), abs_tol=1e-14)
               for row, c, rem in zip(probe, coeff, sq))
    rows = planted(128)
    print("  Projection    r+s      dense FLOPs      priced FLOPs    ratio    max error")
    for (name, m, n), expected in zip(GEOMETRY, (901296136, 1061632008, 421937160, 642416648)):
        r, reject, fallback, dense, work, error, violations = prefill_batch(spread_rows(rows, n), m, n)
        assert r == 8 and reject == [0, 1, 2, 3] and not fallback and 0 < error <= .003
        assert work == expected and violations == 0
        print(f"  {name:8} {r:3}+{len(reject)} {dense:16,} {work:17,} "
              f"{dense/work:7.2f}x {error:12.8f}")
    # Dense orthonormal rows on their span force r+s >= B at this tolerance.
    iso = [[(-1)**((i & j).bit_count())/16 for j in range(256)] for i in range(128)]
    for b in (*range(1, 9), 128):
        r, reject, fallback, dense, work, error, _ = prefill_batch(iso[:b], QSA, H)
        assert len(reject) == b-r and fallback and work > dense and error == 0
    assert len(reject) == 120 and work == 9159987208
    # Cache only exact tuple keys, and compare every expanded result to its
    # dense projection. Count calls separately from the expanded token count.
    repeated = [tuple(iso[(5*i) % 8]) for i in range(128)]
    cache = {}
    for x in repeated:
        if x not in cache:
            cache[x] = hadamard(x)
    assert all(cache[x] == hadamard(x) for x in repeated)
    assert len(cache) == 8 and len(repeated) == 16*len(cache)
    print("  Four promoted rows per shape, outlier error 0.0, certificate violations 0")
    print(f"  Isotropic fallback {len(reject)}/128 promoted, {work:,} FLOPs incl. basis, "
          f"decode B=1..8 all fall back, exact duplicate reuse {len(repeated)//len(cache)}x")


def squared_error(a, b):
    return sum(dot(e, e) for e in (diff(x, y) for x, y in zip(a, b, strict=True)))


def shared_gqa():
    # E_g expands 64 coordinates into four signed copies divided by two.
    # E_g^T E_g = I. Q/K use the original 1/sqrt(256) scale in both paths.
    rng = random.Random(564)
    r = 64
    def expand(z, owner):
        return [v*sign/2 for sign in (1, -1, 1, 1-2*owner) for v in z]
    def latent():
        return [rng.randrange(-3, 4) for _ in range(r)]
    keys = [[latent() for _ in range(7)] for _ in range(KV)]
    vals = [[latent() for _ in bank] for bank in keys]
    probs = []
    for h in range(Q):
        g, q, o = h//GROUP, latent(), latent()
        full_q, full_o = expand(q, g), expand(o, g)
        full_k = [expand(k, g) for k in keys[g]]
        full_v = [expand(v, g) for v in vals[g]]
        p = softmax([dot(q, k)/math.sqrt(D) for k in keys[g]])
        ref = softmax([dot(full_q, k)/math.sqrt(D) for k in full_k])
        assert p == ref
        full_y = dot(full_o, [dot(ref, col) for col in zip(*full_v)])
        fast_y = dot(o, [dot(p, col) for col in zip(*vals[g])])
        assert math.isclose(fast_y, full_y, abs_tol=1e-13, rel_tol=1e-14)
        probs.append(tuple(p))
    assert len(set(probs)) == Q


def coupled():
    title(6, "Coupled bilinear and activation-whitened SVD")
    v, o = [[2, 0], [0, 1]], [[0, 0], [0, 1]]
    target = mm(o, v)
    independent, joint = mm(rank_one(o), rank_one(v)), rank_one(target)
    assert independent == [[0, 0], [0, 0]] and target == joint == o
    assert squared_error(target, independent) == 1 and squared_error(target, joint) == 0
    # The same product is Q^T K for a position-independent linear logit.
    for x, y in product(((1, 2), (-3, 1)), repeat=2):
        logit = dot(mv(zip(*o), x), mv(v, y))
        assert dot(x, mv(joint, y)) == logit != dot(x, mv(independent, y))

    # Embed in all 24 blocks. Column 0 is killed, column 1 has norm 2,
    # and the other columns map to distinct unit axes in each head.
    # These unused V lanes complete the concatenated W_O to full row rank.
    dense, separate, factored = ([0.]*H for _ in range(3))
    axes = set()
    tokens = ((1, -2, 2, 3), (3, 2, -1, 4), (-1, 4, 1, 5))
    for h in range(Q):
        owner = h//GROUP
        axes.add(h)
        axes.update(Q+(h*(D-2)+j) % (H-Q) for j in range(D-2))
        p = ((h+1)/32, (30-h)/32, 1/32)
        hidden = [x[2*owner:2*owner+2] for x in tokens]
        bank = [mv(v, x) for x in hidden]
        a = [dot(p, col) for col in zip(*bank)]
        dense[h] += 2*mv(o, a)[1]
        mu = [dot(p, col) for col in zip(*hidden)]
        separate[h] += 2*mv(independent, mu)[1]
        factored[h] += 2*mv(joint, mu)[1]
    assert len(axes) == H and norm(dense) > 0
    assert norm(diff(separate, dense))/norm(dense) == 1 and dense == factored
    # Same V bank, two distinct attention maps, opposite output coefficients.
    value = [1, -1]
    correct = dot((1, -1), [dot(p, value) for p in ((1, 0), (0, 1))])
    global_fold = (1-1)*value[0]
    assert (correct, global_fold) == (2, 0)
    print(f"  Independent / coupled error 100% / 0% for 2x2 V-O, Q-K and embedded V-O "
          f"({Q} heads), +1/-1 global fold gives {global_fold} vs {correct}")
    cuts = [F(d*(Q+KV), 2*Q) for d in (D, D-ROT)]
    expansion = KV*D//Q+1
    assert cuts == [F(416, 3), 104] and expansion == 22
    assert Q*(expansion-1) <= KV*D < Q*expansion
    shared_gqa()
    for b, pairs in ((1, 512), (64, 64*65//2)):
        dense_cost = 2*D*(b*H*(Q+KV)+pairs*Q)
        shared_cost = 2*64*(b*H*(Q+KV)+pairs*Q)
        assert dense_cost == 4*shared_cost and KV*64*4 == KV*D
    print(f"  Independent projection cutoffs {float(cuts[0]):.2f} / {cuts[1]} (NoPE), "
          f"cache grows at r={expansion}, group-shared r=64 costs 1/4")
    for t in (10, 100, 10000):
        l = [[1, 0], [0, t]]
        wl = mm(v, l)
        best = mm(rank_one(wl), [[1, 0], [0, 1/t]])
        losses = squared_error(wl, mm(rank_one(v), l)), squared_error(wl, mm(best, l))
        assert losses == (t*t, 4)
    print(f"  Whitened metric at t={t:,}, ordinary / Mahalanobis SVD losses "
          f"{losses[0]:,.0f} / {losses[1]:.0f}")


def prepared_radius(raw, eta, gain):
    d = len(raw)
    return norm_inf(gain)*math.sqrt(d)*eta/math.sqrt(max(0., norm(raw)-eta)**2+d*EPS)


def prepare(raw, gain, position):
    return rope(list(map(mul, rms(raw), gain)), position)


def margin_law(gap, n, gamma):
    tail_odds = (n-1)*math.exp(-gap)
    peak = 1/(1+math.exp(gamma))
    a = min(tail_odds/(1+tail_odds), peak)
    k1 = math.expm1(2*gamma)
    return k1*a*(1-a)/(1+k1*a)


def attainment(gap, n, gamma):
    # At small gaps put both the winner and its exact-gap runner-up in the
    # complement. Allocate the maximizing event mass to the remaining losers.
    peak, runner = 1/(1+math.exp(gamma)), math.exp(-gap)
    if (n-1)*runner <= peak/(1-peak):
        scores = [0.]+[-gap]*(n-1)
        start = 1
    else:
        loser = peak/(1-peak)*(1+runner)/(n-2)
        assert 0 < loser <= runner
        scores = [0., -gap]+[math.log(loser)]*(n-2)
        start = 2
    assert scores[0]-max(scores[1:]) == gap
    p = softmax(scores)
    q = softmax([z+(gamma if j >= start else -gamma) for j, z in enumerate(scores)])
    event = math.fsum(q[start:])-math.fsum(p[start:])
    tv = math.fsum(abs(x-y) for x, y in zip(q, p))/2
    assert abs(tv-event) < 1e-14
    return event


def query_planes(heads, d):
    """Packed signed high and unsigned low planes. Input e0 selects one column.

    Each residual head is a partial permutation, so its exact operator norm
    is one. Distinct head-major buffers allow independent low-plane reads.
    """
    stride = H//2
    planes = []
    for h in range(heads):
        high = bytearray([0xB7])*(d*stride)
        low = bytearray(d*stride)
        lane = ROT+1+h % 3
        for j in range(d):
            # Keep the other half-byte intact. Each 128/256-row permutation
            # maps a different input column to each output row.
            high[j*stride] = (0x70 if j == ROT else 0) | 7
            col = (j-lane) % d
            low[j*stride+col//2] = 1 if col % 2 else 16
        planes.append((bytes(high), bytes(low)))
    return planes


def read_plane(bank, d, signed):
    nib = [b >> 4 for b in bank[::H//2]]
    assert len(nib) == d and len(bank) == d*H//2
    return [16*(k if k < 8 else k-16) for k in nib] if signed else nib


def packed_replay(planes, refine, d):
    queries, reads, gemv, adds = [], 0, 0, 0
    for h, (high, low) in enumerate(planes):
        raw = read_plane(high, d, True)
        reads += len(high)
        gemv += 2*d*H
        if h in refine:
            fine = read_plane(low, d, False)
            raw = [a+b for a, b in zip(raw, fine)]
            reads += len(low)
            gemv += 2*d*H
            adds += d
        queries.append(raw)
    return queries, (reads, gemv, adds)


def score_pair(q, gap, d):
    # Two prepared key classes, each of norm sqrt(d), in the NoPE lanes.
    # Choose k0 to give precisely the target coarse margin after RMSNorm.
    coarse = 112/math.sqrt(112**2/d+EPS)
    k0 = gap*math.sqrt(d)/coarse
    winner = (q[ROT]*k0 + q[ROT+1]*math.sqrt(d-k0*k0))/math.sqrt(d)
    return winner, -q[ROT+1]


def progressive():
    title(7, "Sharp-head softmax and progressive query certification")
    rng = random.Random(581)
    # Independently enumerate both the endpoint logit perturbations and the
    # event masses of short rows, including cases away from the global peak.
    for _ in range(12):
        scores = [rng.uniform(-3, 3) for _ in range(6)]
        p = softmax(scores)
        g = rng.uniform(.1, .9)
        k1 = math.expm1(2*g)
        tv, best_event = 0., 0.
        for mask in product((False, True), repeat=len(p)):
            q = softmax([s+(g if inside else -g) for s, inside in zip(scores, mask)])
            tv = max(tv, math.fsum(abs(x-y) for x, y in zip(p, q))/2)
            a = math.fsum(x for x, inside in zip(p, mask) if inside)
            best_event = max(best_event, k1*a*(1-a)/(1+k1*a))
        assert abs(tv-best_event) < 1e-14
    # Nontrivial learned gains and positions exercise the full prepared bound.
    for d in (D, ID):
        for pos in range(16):
            raw = [rng.uniform(-2, 2) for _ in range(d)]
            delta = [rng.uniform(-.03, .03) for _ in range(d)]
            gain = [rng.uniform(.5, 2) for _ in raw]
            exact = [a+b for a, b in zip(raw, delta)]
            err = diff(prepare(raw, gain, pos*11), prepare(exact, gain, pos*11))
            k = prepare([rng.uniform(-1, 1) for _ in raw], gain, pos+3)
            radius = prepared_radius(raw, norm(delta), gain)
            assert norm(err) <= radius and abs(dot(err, k))/math.sqrt(d) <= radius*norm(k)/math.sqrt(d)
    # Check signed high and unsigned low extraction over every INT8 weight.
    for a in range(-128, 128):
        b = -1-a
        hi = ((a >> 4 & 15) << 4) | (b >> 4 & 15)
        lo = ((a & 15) << 4) | (b & 15)
        for code, shift in ((a, 4), (b, 0)):
            nib = (hi >> shift) & 15
            assert 16*(nib if nib < 8 else nib-16)+((lo >> shift) & 15) == code

    for heads, d in ((Q, D), (IQ, ID)):
        planes = query_planes(heads, d)
        all_heads = range(heads)
        coarse, hit = packed_replay(planes, (), d)
        full, miss = packed_replay(planes, all_heads, d)
        for h in all_heads:
            assert coarse[h][ROT] == 112 and norm(coarse[h]) == 112
            delta = diff(full[h], coarse[h])
            assert delta[ROT+1+h % 3] == 1 and norm(delta) == 1
        gain = [1]*d
        gamma = prepared_radius(coarse[0], 1, gain)
        qc = [prepare(z, gain, i) for i, z in enumerate(coarse)]
        qf = [prepare(z, gain, i) for i, z in enumerate(full)]
        assert all(norm(diff(a, b)) <= gamma for a, b in zip(qc, qf))
        if heads == Q:
            n, tol = 128, .005
            global_cap = math.tanh(gamma/2)
            assert global_cap > tol and round(global_cap, 6) == .071948
            print(f"  D_value=1, prepared gamma {gamma:.6f}, tolerance {tol}, {n} keys")
            print("  Margin   observed error    attainable cap    global cap    sharp/global passes")
            max_slack = 0.
            for gap in (0, 4, 6, 8, 10, 12, 14):
                refine, observed = [], []
                bound = margin_law(gap, n, gamma)
                for h in all_heads:
                    a, b = score_pair(qc[h], gap, d)
                    u, v = score_pair(qf[h], gap, d)
                    assert max(abs(u-a), abs(v-b)) <= gamma
                    measured = a-b
                    assert abs(measured-gap) < 1e-14
                    cap = margin_law(measured, n, gamma)
                    err = abs(softmax([a]+[b]*(n-1))[0]-softmax([u]+[v]*(n-1))[0])
                    observed.append(err)
                    assert err <= cap and cap <= global_cap+1e-15
                    if cap > tol:
                        refine.append(h)
                max_slack = max(max_slack, abs(attainment(gap, n, gamma)-bound))
                count = heads-len(refine)
                assert count == (24 if gap >= 10 else 0)
                chosen, costs = packed_replay(planes, refine, d)
                assert chosen == (coarse if count else full) and costs == (hit if count else miss)
                print(f"  {gap:6} {max(observed):16.6f} {bound:17.6f} {global_cap:13.6f} "
                      f"{count:6}/{heads} vs 0/{heads}")
            assert max_slack < 1e-14
            shift = softmax([.5, -.5, -100])[0]-softmax([0, 0, -100])[0]
            assert round(shift, 5) == .23106
            print(f"  Worst attainment discrepancy {max_slack:.2e}, top-2 internal shift {shift:.5f}")
            medium, costs = packed_replay(planes, range(Q//2), d)
            assert medium == full[:Q//2]+coarse[Q//2:]
            assert costs == (11796480, 47185920, 3072)
        else:
            index_certificates(qc, qf, gamma, planes)
        weights = heads*d*H
        assert hit == (weights//2, 2*weights, 0) and miss == (weights, 4*weights, heads*d)
        assert hit[0] == (7864320 if heads == Q else 655360)
        print(f"  {'W_Q' if heads == Q else 'W_q,idx'} packed INT8 dense / hit {weights:,} / "
              f"{hit[0]:,} B (2x), GEMV {hit[1]:,} ops on hit, {miss[1]:,} on full refine")


def index_certificates(qc, qf, gamma, planes):
    count, top = 640, 512
    inside = [(i*127) % count < top for i in range(count)]
    assert sum(inside) == top
    selected = lambda s: sorted(range(count), key=lambda i: (-s[i], i))[:top]
    results = []
    for gap in (0, .15, .30, 1, 6):
        sc, sf = ([score_pair(q, gap, ID) for q in qs] for qs in (qc, qf))
        # Dots already include the positive 1/sqrt(128) score scale.
        def scores(pairs, shift):
            types = [sum(max(0, z+shift) for z in group) for group in zip(*pairs)]
            return [types[0 if winner else 1] for winner in inside]
        low, high = scores(sc, -gamma), scores(sc, gamma)
        coarse, exact = scores(sc, 0), scores(sf, 0)
        assert all(l <= s <= u for l, s, u in zip(low, exact, high))
        ids = set(selected(coarse))
        margin = min(low[i] for i in ids)-max(high[i] for i in range(count) if i not in ids)
        certain = margin > 0
        assert certain == (gap >= .30)
        raw, _ = packed_replay(planes, () if certain else range(IQ), ID)
        replay = scores([score_pair(prepare(q, [1]*ID, h), gap, ID) for h, q in enumerate(raw)], 0)
        assert set(selected(replay)) == set(selected(exact))
        if certain:
            assert ids == set(selected(exact))
        if gap == 0:
            assert ids != set(selected(exact))
        if gap == .30:
            assert round(margin, 5) == .38460
        results.append("pass" if certain else "refine")
    print(f"  ReLU indexer {top}/{count} pools, radius {gamma:.6f}, gaps 0/.15/.30/1/6 "
          f"{' '.join(results)}, selected IDs exact")


def centroid():
    title(8, "Post-gate centroid factoring and structured matrices")
    rng = random.Random(809)
    # Signed embeddings with distinct output rows within each head. Each
    # block has exact spectral norm one. Precompute sums from the weights.
    blocks, sums = [], [dict() for _ in range(KV)]
    for h in range(Q):
        entries = []
        for j in range(D):
            i, w = (h*D+j) % H, rng.choice((-1, 1))
            entries.append((i, j, w))
            group = sums[h//GROUP]
            group[i, j] = group.get((i, j), 0)+w
        assert len({i for i, _, _ in entries}) == D
        blocks.append(entries)
    pooled = [[(i, j, w) for (i, j), w in group.items()] for group in sums]
    def project(matrices, vectors):
        y = [0.]*H
        for entries, x in zip(matrices, vectors, strict=True):
            for i, j, w in entries:
                y[i] += w*x[j]
        return y
    def centered(anchors, vectors, exceptions):
        y = project(pooled, anchors)
        for h in exceptions:
            e = diff(vectors[h], anchors[h//GROUP])
            for i, j, w in blocks[h]:
                y[i] += w*e[j]
        return y
    anchors = [[rng.randrange(-8, 9)/8 for _ in range(D)] for _ in range(KV)]
    post = [list(anchors[h//GROUP]) for h in range(Q)]
    for h in range(Q):
        if h % GROUP >= 10:
            post[h] = [v+rng.choice((-1, 1))/2 for v in post[h]]
    exceptions = [h for h, u in enumerate(post) if u != anchors[h//GROUP]]
    assert len(exceptions) == 4
    dense = project(blocks, post)
    exact_error = norm(diff(centered(anchors, post, exceptions), dense))
    assert exact_error == 0
    cost = 2*H*D*(KV+len(exceptions))
    assert 2*H*N == 31457280 == 4*cost and cost == 7864320
    for h in range(Q):
        if h not in exceptions:
            post[h] = [v+rng.choice((-1, 1))/16384 for v in post[h]]
    full = project(blocks, post)
    assert centered(anchors, post, range(Q)) == full
    err = norm(diff(centered(anchors, post, exceptions), full))
    cap = sum(norm(diff(u, anchors[h//GROUP])) for h, u in enumerate(post) if h not in exceptions)
    assert 0 < err <= cap < .02
    # Every head attends exclusively to its owner's sink. Use the first
    # head's *gated* sink as the candidate anchor for its siblings.
    gated = [[v*sigmoid(0 if h % GROUP == 0 else -2-(j % 3)/2)
              for j, v in enumerate(anchors[h//GROUP])] for h in range(Q)]
    guess = project(pooled, [gated[g*GROUP] for g in range(KV)])
    correct = project(blocks, gated)
    failure = norm(diff(guess, correct))/norm(correct)
    assert failure > .5
    print(f"  10/12 post-gate matches/group, exact W_O diff {exact_error:.1f}, "
          f"{2*H*N:,} -> {cost:,} projection FLOPs and FP16 B (4x)")
    print(f"  Near-collapse error {err:.6f} <= {cap:.6f}, equal pre-gate sinks with "
          f"different gates give {failure:.2%} relative error")


def structured():
    # One Strassen level. The prepared right operand consists of seven
    # half-by-half blocks. Ordinary GEMM reads four of that size.
    for x, w in ((((1, 3), (-1, 2)), ((2, -4), (3, 5))),
                 (((0, 2), (7, 3)), ((5, -1), (0, -3)))):
        (a, b), (c, d) = x
        (e, f), (g, h) = w
        right = (e+h, e, f-h, g-e, h, e+f, g+h)
        m1, m2, m3, m4, m5, m6, m7 = map(mul, (a+d, c+d, a, d, a+b, c-a, b-d), right)
        assert [[m1+m4-m5+m7, m3+m5], [m2+m4, m1-m2+m3+m6]] == mm(x, w)
    payload = len(right)*2*(H//2)*(N//2)
    assert F(payload, 2*H*N) == F(7, 4) and F(len(right), 2**3) == F(7, 8)
    # A Kronecker product A (40x96) times B (64x64) rearranges to
    # vec(A) vec(B)^T. Two independent tile patterns give an identity minor.
    tile = 64
    assert (H//tile, N//tile) == (40, 96)
    weight = {(0, 0): 1, (0, tile+1): 1}
    def entry(tile_row, tile_col, i, j):
        return weight.get((tile_row*tile+i, tile_col*tile+j), 0)
    minor = [[entry(0, t, 0, j) for j in (0, 1)] for t in (0, 1)]
    determinant = minor[0][0]*minor[1][1]-minor[0][1]*minor[1][0]
    assert minor == [[1, 0], [0, 1]] and determinant == 1
    print(f"  Strassen multiplies 7/8, prepared weight payload {payload:,} B (7/4), "
          f"Kronecker rearrangement minor det {determinant} (rank >= 2)")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN projection verification | synthetic operands | TP1 logical FLOPs and bytes")
    print(f"  H={H}, Q={Q}x{D} ({ROT} RoPE / {D-ROT} NoPE), KV={KV}x{D}, "
          f"index Q/K={IQ}/{IK}x{ID} pool={POOL}, GDN K/V={GK}/{GV}x{GD}")
    factorization()
    algebra()
    audit()
    gates_and_state()
    subspace()
    coupled()
    progressive()
    centroid()
    structured()
    print("\nPASS  All eight sections verified.")


if __name__ == "__main__":
    main()
