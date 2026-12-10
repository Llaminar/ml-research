#!/usr/bin/env python3
"""Track 79. Exact rational timing/reward models and independent binary32 replays.

Run with Python 3.10+. Times in the model are microseconds. The two hardware
captures and input confidence profiles have separate ledgers. No timing loop.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import accumulate, product
from math import prod
from operator import mul
from random import Random
from struct import Struct


# Audit §7.12 scorecard, §8.5 profile and §10.1 later MI50 release.
RTX_S = (7197, 15865, 24255, 14788)
RTX_M = (7350, 15927, 24348, 14421)
RTX_S_TPS = tuple(map(F, ("138.94", "230.52", "168.42", "244.97")))
RTX_M_TPS = tuple(map(F, ("136.06", "267.90", "202.20", "263.65")))
MI_S_LATER = (6492, 16223)
MI_Q4_LATER = (6776, 17140)
MI_F15 = {"IQ1_M": 30293, "IQ1_S": 30862}
RTX_PROFILE = 24220
HEAD, BLOCK, PEER = 4521, 3585, 4331
DRAFT = F(HEAD + BLOCK, 15)
COPY = F(100)  # scenario, full fork across the participating state
BUCKETS = (1, 4, 8, 16)
V8 = RTX_S[1] - 7 * DRAFT
V16 = RTX_PROFILE - 15 * DRAFT
VERIFY = {1: F(RTX_S[0]), 4: (RTX_S[0] + V8) / 2, 8: V8, 16: V16}
LL64, BULK8, DIRECT, MI_BW = map(F, ("11.26", "20.48", "12.15", "13.94"))
CHANNELS = 2560


def bucket(depth):
    return next(b for b in BUCKETS if 1 + depth <= b)


def chain_lengths(confidence):
    return tuple(accumulate((F(1), *accumulate(confidence, mul))))


def fitted_confidence(depth, observed, prefix=()):
    """Nearest milliprobability matching a measured mean on the remaining hops."""
    def error(i):
        trial = (*prefix, *((F(i, 1000),) * (depth - len(prefix))))
        return chain_lengths(trial)[-1] - observed

    lo, hi = 0, 1000
    while lo < hi:
        mid = (lo + hi) // 2
        if error(mid) < 0:
            lo = mid + 1
        else:
            hi = mid
    best = min((max(0, lo - 1), lo), key=lambda i: abs(error(i)))
    return F(best, 1000)


def profile(label, t7, r7, t15, r15, split):
    """Fit top-one survival to two yields. Split the unobserved residual by assumption."""
    observed = (t7 * r7 / 10**6, t15 * r15 / 10**6)
    early = fitted_confidence(7, observed[0])
    late = fitted_confidence(15, observed[1], (early,) * 7)
    p = (early,) * 7 + (late,) * 8
    lengths = chain_lengths(p)
    assert all(abs(lengths[d] - obs) < F(1, 100) for d, obs in zip((7, 15), observed))
    masses = tuple((x, (1-x)*split[0], (1-x)*split[1]) for x in p)
    assert all(a >= b >= c >= 0 and a+b+c <= 1 for a, b, c in masses)
    return label, masses


def tree_result(fanouts, masses):
    """Build explicit prefix cylinders. Other tokens leave the retained tree."""
    mass = {(): F(1)}
    frontier = [()]
    for fanout, row in zip(fanouts, masses[:len(fanouts)], strict=True):
        children = []
        for parent in frontier:
            for token in range(fanout):
                path = (*parent, token)
                mass[path] = mass[parent] * row[token]
                children.append(path)
        frontier = children
    parents = {p[:-1] for p in mass if p}
    copies = len(mass.keys() - parents) - 1
    forks = sum(sum((*p, t) in mass for t in range(3)) - 1 for p in parents)
    assert forks == copies
    # Disjoint endpoint probabilities give a second oracle for the prefix sum.
    endpoint_yield = F(0)
    terminal_mass = F(0)
    for path, weight in mass.items():
        exit_mass = weight - sum(mass.get((*path, t), 0) for t in range(3))
        assert exit_mass >= 0
        terminal_mass += exit_mass
        endpoint_yield += exit_mass * (1 + len(path))
    widths = tuple(accumulate(fanouts, mul))
    assert terminal_mass == 1 and endpoint_yield == sum(mass.values())
    assert sum(widths) == len(mass)-1
    return endpoint_yield, copies, widths


def tree_suite(profiles):
    shapes = {"C7": (1,)*7, "C15": (1,)*15, "T3": (3, 2, 1),
              "T4": (1, 2, 2, 2), "T5": (1, 2, 2, 1, 1)}
    print("Trees on the common RTX IQ1_S cost ledger: shape, widths, copies, E, ms, tok/s")
    for name, masses in profiles:
        print(name, "q1,q2,q3 =", *(f"{float(q):.4f}" for q in masses[0]),
              "late q1 =", float(masses[-1][0]))
        for shape, fanouts in shapes.items():
            e, copies, widths = tree_result(fanouts, masses)
            d, h = sum(widths), len(widths)
            assert d == (7 if shape == "C7" else 15)
            cost = VERIFY[bucket(d)] + h * DRAFT + copies * COPY
            if shape.startswith("C"):
                assert e == chain_lengths(tuple(row[0] for row in masses[:d]))[-1]
            if shape == "T4":
                assert copies == 7 and F(d, h) == F(15, 4)
                assert F(539, 100) * h / d == F(539, 375)
                assert h*DRAFT + copies*COPY < d*DRAFT <= h*DRAFT + copies*1000
            print(f"  {shape:3} {str(widths):48} {copies} {float(e):.4f} "
                  f"{float(cost)/1000:.4f} {float(e*10**6/cost):.2f}")
    # A first-level neck is different from a full binary tree from the root.
    binary = ((F(3, 4), F(1, 5), F(1, 40)),) * 15
    e4, copies, _ = tree_result(shapes["T4"], binary)
    ec = tree_result(shapes["C15"], binary)[0]
    assert e4 == 1 + F(3, 4) * sum(F(19, 20)**i for i in range(4))
    assert e4 / (4*DRAFT+V16+copies*COPY) > ec / RTX_PROFILE
    for w in (1, 2, 3):
        e, _, _ = tree_result((w,)*4, binary)
        q = sum(binary[0][:w])
        assert e == (1-q**5)/(1-q)
    return profiles[0][1]


@dataclass(frozen=True)
class Curve:
    name: str
    p: tuple
    e: tuple
    t: tuple


def curve(name, probabilities, verifier, draft):
    p = tuple(map(F, probabilities))
    assert all(0 <= x <= 1 for x in p)
    t = tuple(i*draft + verifier[bucket(i)] for i in range(len(p)+1))
    assert min(t) > 0
    return Curve(name, p, chain_lengths(p), t)


def backward(row, rate):
    """Extra surplus available from continuing. Ties select the earliest stop."""
    best, depth = F(0), len(row.p)
    for d in reversed(range(len(row.p))):
        step = row.e[d+1] - row.e[d] - rate*(row.t[d+1] - row.t[d])
        best += step
        if best <= 0:
            best, depth = F(0), d
    value = row.e[0] - rate*row.t[0] + best
    assert value == max(e-rate*t for e, t in zip(row.e, row.t))
    assert value == row.e[depth]-rate*row.t[depth]
    return depth, value


def optimum(curves, weights):
    """One shared renewal rate for a mixture whose class is observed at transaction start."""
    assert len(curves) == len(weights) and sum(weights) == 1 and min(weights) > 0
    rate, iterations = F(0), 0
    totals = tuple(zip(weights, curves))
    while True:
        iterations += 1
        choices, values = zip(*(backward(row, rate) for row in curves))
        gain = sum(w * v for w, v in zip(weights, values))
        e = sum(w * row.e[d] for (w, row), d in zip(totals, choices))
        t = sum(w * row.t[d] for (w, row), d in zip(totals, choices))
        assert e-rate*t == gain
        if gain == 0:
            break
        assert e/t > rate
        rate = e/t
    # Exhaust all conditional depth policies independently of the DP and its update.
    best = max(sum(w*row.e[d] for (w, row), d in zip(totals, policy)) /
               sum(w*row.t[d] for (w, row), d in zip(totals, policy))
               for policy in product(*(range(len(row.t)) for row in curves)))
    assert rate == best
    return rate, choices, e, t, iterations


def myopic(row, rate):
    return next((d for d in range(len(row.p)) if
                 row.e[d+1]-row.e[d] < rate*(row.t[d+1]-row.t[d])), len(row.p))


def stopping_suite(fitted):
    rows = (curve("low", [F(58-2*i, 100) for i in range(15)], VERIFY, DRAFT),
            curve("fitted S", [q[0] for q in fitted], VERIFY, DRAFT),
            curve("high", [F(96-i, 100) for i in range(15)], VERIFY, DRAFT))
    rate, depths, e, t, it = optimum(rows, (F(1, 4), F(1, 2), F(1, 4)))
    print("Verifier residuals (us)", {k: float(v) for k, v in VERIFY.items()})
    print(f"Observable mixture: rate {float(rate*10**6):.4f} tok/s, "
          f"E {float(e):.5f}, {float(t)/1000:.4f} ms, {it} passes")
    for row, d in zip(rows, depths):
        print(f"  {row.name:8} DP {d:2} myopic {myopic(row, rate):2} "
              f"E {float(row.e[d]):.4f} time {float(row.t[d])/1000:.4f} ms")
    print("Fitted S: d, bucket -> next, survival, next p, flat threshold, actual threshold")
    row = rows[1]
    for d in (0, 1, 2, 3, 4, 6, 7, 8):
        s = prod(row.p[:d], start=F(1))
        jump = VERIFY[bucket(d+1)]-VERIFY[bucket(d)]
        threshold = rate*(DRAFT+jump)/s
        assert (threshold > rate*DRAFT/s) == (jump > 0)
        assert (row.e[d+1]-row.e[d] >= rate*(row.t[d+1]-row.t[d])) == (row.p[d] >= threshold)
        print(f"  {d} {bucket(d):2}->{bucket(d+1):2} {float(s):.4f} {float(row.p[d]):.3f} "
              f"{float(rate*DRAFT/s):.4f} {float(threshold):.4f}")

    dip = (F(2, 5), F(99, 100), F(99, 100))
    cliff = curve("dip", dip, {1: F(2), 4: F(5, 2)}, F(1, 4))
    r, ds, *_ = optimum((cliff,), (F(1),))
    surplus = [e-r*t for e, t in zip(cliff.e, cliff.t)]
    assert r == F(54701, 81250) and myopic(cliff, r) == 0 and ds == (3,)
    assert surplus[1] < surplus[0] < surplus[2] < surplus[3] == 0
    print("Dip optimal rate", r, "surpluses", *surplus)
    for v in (F(1, 10), F(2), F(4)):
        flat = curve("flat", dip, dict.fromkeys(BUCKETS, v), F(1, 4))
        r, (d,), *_ = optimum((flat,), (F(1),))
        assert myopic(flat, r) == d


def completion(t, latency, setup, wire, k):
    """Two serial resources; compute releases each equal chunk in order."""
    a, b = t/k, latency+setup+wire/k
    done = F(0)
    for j in range(1, k+1):
        done = max(j*a, done) + b
    assert done == a+b+(k-1)*max(a, b)
    assert done >= t+latency
    if a >= b:
        assert done == t+latency+setup+wire/k
        assert t+latency+wire-done == wire*F(k-1, k)-setup
    return done


def overlap_suite():
    # M1's entire finite-payload service is a fixed proxy. 'wire' is incremental.
    trunk = 96
    rtx_wire16 = (PEER - 127*LL64) / 97
    assert 30*LL64 + 97*(LL64+rtx_wire16) == PEER
    print("Overlap: device mode k, projected tx ms, saving ms (negative = slower)")
    for device, latency, times in (("RTX", LL64, (RTX_S[0], RTX_S[1], RTX_PROFILE)),
                                   ("MI50", DIRECT, (*MI_S_LATER, MI_F15["IQ1_M"]))):
        for m, tx, t in zip((1, 8, 16), times, map(F, (26, 44, 60))):
            if device == "RTX":
                wire = {1: F(0), 8: BULK8-LL64, 16: rtx_wire16}[m]
            else:
                wire = F(3*4*CHANNELS*(m-1), 1000) / MI_BW
            unstriped = t+latency+wire
            print(f" {device:4} M{m:<2} T={float(t):.1f} L={float(latency):.2f} "
                  f"W={float(wire):.3f}", end="")
            candidates = {}
            for k in (1, 2, 4, 16):
                setup = F(3, 4) if k > 1 else F(0)
                wall = completion(t, latency, setup, wire, k)
                savings = trunk*(unstriped-wall)
                candidates[k] = savings
                print(f"  {k}: {float(tx-savings)/1000:.3f} ({float(savings)/1000:+.3f})", end="")
            print()
            assert candidates[1] == 0
            assert max(candidates, key=candidates.get) == (1 if m == 1 else 2)
            if device == "RTX" and m == 16:
                assert 1000 < candidates[2] < 1800
    for w in range(1, 80):
        for s in range(1, 9):
            costs = [k*s+F(w, k) for k in range(1, 33)]
            for k in range(1, 32):
                assert (costs[k-1] == min(costs)) == (s*k*(k-1) <= w <= s*k*(k+1))
            assert (costs[1] < min(costs[0], costs[15])) == (2*s < w < 32*s)


FLOAT = Struct("<f")


def f32(x):
    return FLOAT.unpack(FLOAT.pack(x))[0]


def add(a, b):
    return f32(a+b)


def multiply(a, b):
    return f32(a*b)


def words(values):
    return [FLOAT.pack(x) for x in values]


def tree_word_suite():
    """A small recurrent verifier with independent serial and batched prefix execution."""
    # Uneven prefix-closed topology with equal-depth siblings and terminal interior levels.
    levels = [((2,), (0,), (1,)), ((0, 1), (2, 0)), ((0, 1, 2),)]
    root = (f32(0.7), f32(-0.1))

    def advance(state, token):
        key = f32((token+1)/7)
        return (add(multiply(state[0], key), state[1]),
                add(multiply(state[1], f32(0.8)), key))

    bank = {(): root}
    corrupt_diffs = 0
    last_packed = root
    for level in levels:
        for path in level:
            serial = root
            for token in path:
                serial = advance(serial, token)
            bank[path] = advance(bank[path[:-1]], path[-1])
            assert words(bank[path]) == words(serial)
            last_packed = advance(last_packed, path[-1])
            corrupt_diffs += words(last_packed) != words(serial)
    assert corrupt_diffs > 0
    print(f"Ragged verifier: {len(bank)-1} prefix rows exact, linear-parent control "
          f"differs on {corrupt_diffs} rows")


def dense_oracle(weights, hidden, gates, ranks):
    """Channel-major serial oracle, canonical inner, slot and logical-rank order."""
    out = []
    for ch in range(CHANNELS):
        peer_words = []
        for r in range(ranks):
            acc = 0.0
            for slot, kernel in enumerate(weights[r]):
                dot = 0.0
                for coeff, act in zip(kernel, hidden[r][slot]):
                    dot = add(dot, multiply(coeff[ch], act))
                acc = add(acc, multiply(gates[r][slot], dot))
            peer_words.append(acc)
        total = peer_words[0]
        for value in peer_words[1:]:
            total = add(total, value)
        out.append(total)
    return words(out)


def striped_words(weights, hidden, gates, ranks, k):
    """Project a tile across channels, publish rank banks, then consume by logical rank."""
    span = CHANNELS // k
    assert k*span == CHANNELS
    result = [None]*CHANNELS
    for stripe in reversed(range(k)):
        lo, hi = stripe*span, (stripe+1)*span
        banks = []
        for r in range(ranks):
            bank = [0.0]*span
            for slot in range(10):
                dots = [0.0]*span
                for lane, act in enumerate(hidden[r][slot]):
                    coeffs = weights[r][slot][lane][lo:hi]
                    dots = [add(d, multiply(w, act)) for d, w in zip(dots, coeffs)]
                bank = [add(b, multiply(gates[r][slot], d)) for b, d in zip(bank, dots)]
            banks.append(bank)
        output = banks[0]
        for bank in banks[1:]:
            output = [add(a, b) for a, b in zip(output, bank)]
        result[lo:hi] = words(output)
    return result


def binary32_suite():
    rng = Random(79)

    def sample():
        return f32((rng.getrandbits(24) - 2**23) / 2**23)

    inner = 5
    weights = [[[[sample() for _ in range(CHANNELS)] for _ in range(inner)]
                for _ in range(10)] for _ in range(4)]
    hidden = [[[sample() for _ in range(inner)] for _ in range(10)] for _ in range(4)]
    gates = [[abs(sample()) for _ in range(10)] for _ in range(4)]
    for ranks in (2, 4):
        reference = dense_oracle(weights, hidden, gates, ranks)
        for k in (1, 2, 4, 16):
            result = striped_words(weights, hidden, gates, ranks, k)
            diff = sum(a != b for a, b in zip(reference, result, strict=True))
            assert diff == 0
            print(f" TP{ranks} k={k:2} differing words {diff}/{CHANNELS}")
        flipped = dense_oracle([r[::-1] for r in weights], [r[::-1] for r in hidden],
                               [r[::-1] for r in gates], ranks)
        changed = sum(a != b for a, b in zip(reference, flipped))
        assert changed > 0
        print(f" TP{ranks} reversed-slot control: {changed}/{CHANNELS} differ")


def main():
    print("Measured RTX S,M (M1/f7/f15/dyn15 us)", RTX_S, RTX_M)
    print("Profile wall/head-draft/blk.48/peer us", RTX_PROFILE, HEAD, BLOCK, PEER)
    print("Measured MI50 later M1/f7", MI_S_LATER, MI_Q4_LATER, "earlier f15", MI_F15)
    print("dyn15/f15 throughput gain (%)",
          *(f"{float(100*(rates[3]/rates[2]-1)):.2f}" for rates in (RTX_S_TPS, RTX_M_TPS)))
    profiles = [profile("RTX IQ1_S", RTX_S[1], RTX_S_TPS[1], RTX_S[2], RTX_S_TPS[2],
                        (F(4, 5), F(1, 10))),
                profile("RTX IQ1_M", RTX_M[1], RTX_M_TPS[1], RTX_M[2], RTX_M_TPS[2],
                        (F(1, 2), F(1, 3))),
                profile("MI50 IQ1_S", 17594, F("259.83"), MI_F15["IQ1_S"], F("188.52"),
                        (F(2, 5), F(3, 10)))]
    fitted = tree_suite(profiles)
    stopping_suite(fitted)
    overlap_suite()
    tree_word_suite()
    binary32_suite()
    print("All Track 79 checks passed.")


if __name__ == "__main__":
    main()
