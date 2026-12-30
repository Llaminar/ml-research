#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. SPDX-License-Identifier: Apache-2.0
"""Track 112. Deterministic CPU replay. No inference or GPU timings are taken."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import isqrt, prod
from random import Random

# Supplied end-to-end observations in tok/s. Last entry is 12 clients at --parallel 8.
NOBS = (1, 2, 4, 8, 12)
COLD = ((50.3, 70.5, 93.1, 103.9, 99.5), (69.1, 91.3, 128.8, 134.9),
        (59.3, 92.5, 108.7, 114.5), (70.9, 100.7, 111.9, 108.0))
DYNAMIC = (70.3, 77.2, 85.2, 93.7, 91.0)
WARM = (61.5, 93.1, 129.7, 165.8)
WARM_DYN = (87.1, 103., 100.3, 112.6)
WARM_US = (15900, 20400, 27900, 37700)
DECODE = ((57.2, 83.4, 112.9, 130.1), (81.7, 113.6, 171.1, 178.2),
          (68.8, 115.7, 138.5, 145.0), (85.5, 129.2, 144.6, 134.7))
US = (tuple(round(n * 1e6 / r) for n, r in zip(NOBS, DECODE[0])),
      (22500, 32200, 42000, 80700), (31300, 39200, 64400, 124300),
      (31000, 43200, 76400, 162200))
Q = 1 << 20


def fit(x, y):
    """Exact least squares for an intercept and slope."""
    mx, my = F(sum(x), len(x)), F(sum(y), len(y))
    b = sum((u - mx) * (v - my) for u, v in zip(x, y)) / sum((u - mx)**2 for u in x)
    return my - b * mx, b


def ceildiv(n, w):
    assert w > 0
    return (n + w - 1) // w


def l4_fallback():
    # Proxy for missing shapes only. Fit warm baseline, then cold residual per hop.
    ns = NOBS[:4]
    a, b = fit(ns, WARM_US)
    residual = [(US[k][i] - a * ceildiv(n, 16 // (k + 1)) - b * n * (k + 1)) / k
                for k in range(1, 4) for i, n in enumerate(ns)]
    c, d = fit(ns * 3, residual)
    return tuple(map(round, (a, b, c, d)))


@dataclass(frozen=True)
class Profile:
    B: int
    D: int
    mode: str
    price: tuple
    table: bool = False

    @property
    def width(self):
        return {"serial": self.B, "block": min(8, self.B), "single": 1}[self.mode]


L4 = Profile(16, 4, "serial", l4_fallback(), True)
DS = Profile(8, 5, "block", (6000, 970, 1200, 300))
ONE = Profile(8, 5, "single", DS.price)


def ledger(g, d):
    """Target forwards, target rows, draft forwards and drafting requests."""
    assert 0 < len(d) <= 64 and 0 <= min(d) <= max(d) <= g.D < g.B
    groups = sum(ceildiv(n, g.B // (k + 1)) for k, n in Counter(d).items())
    m = [sum(k > t for k in d) for t in range(g.D if g.mode == "serial" else 1)]
    return groups, len(d) + sum(d), sum(ceildiv(x, g.width) for x in m), sum(m)


def drain(g, d):
    """Independent findTurn replay, advancing passed only after the KV follow."""
    groups = rows = drafts = requests = follow = 0
    for turn in range(2 * g.D + 1):
        draft = turn < g.D
        if draft and g.mode != "serial" and turn:
            continue
        width = 1 if draft else turn - g.D + 1
        limit = min(len(d), g.width if draft else g.B // width)
        passed = 0
        while True:
            seen = took = 0
            for k in d:
                if (k > turn if draft else k == width - 1):
                    if seen >= passed:
                        took += 1
                    seen += 1
                    if took == limit:
                        break
            if not took:
                break
            if draft:
                drafts += 1
                requests += took
            else:
                groups += 1
                rows += took * width
                follow += int(g.D > 0)
            passed += took
    assert follow == (groups if g.D else 0)
    return groups, rows, drafts, requests


@lru_cache(maxsize=16384)
def time_us(g, d, allow_table=True):
    if allow_table and g.table and len(set(d)) == 1 and d[0] < 4:
        if len(d) in NOBS[:4]:
            return US[d[0]][NOBS.index(len(d))]
        if len(d) > 8:
            return US[d[0]][3] + time_us(g, d, False) - time_us(g, (d[0],)*8, False)
    return sum(x * y for x, y in zip(g.price, ledger(g, d)))


def curve(p, depth):
    return tuple(sum(p**i for i in range(k + 1)) for k in range(depth + 1))


def score(g, curves, d, table=True):
    return F(sum(s[k] for s, k in zip(curves, d)), time_us(g, d, table))


def best(g, curves, locked=None, cap=None):
    locked = (None,) * len(curves) if locked is None else locked
    cap = g.D if cap is None else cap
    def rate(k):
        return score(g, curves, tuple(k if j is None else j for j in locked),
                     all(j is None for j in locked))
    return max(range(cap + 1), key=rate)


def incremental(g, curves, locked):
    """Device scan. Pinned seats are fully repriced just once."""
    pin = [j for j in locked if j is not None]
    n = len(curves) - len(pin)
    a, b, c, r = g.price
    cost = (time_us(g, tuple(pin), False) if pin else 0) + b * n
    reward = sum(s[0 if j is None else j] for s, j in zip(curves, locked))
    out = []
    for k in range(g.D + 1):
        if k:
            reward += sum(s[k] - s[k-1] for s, j in zip(curves, locked) if j is None)
            cost += n * b
            if k == 1 or g.mode == "serial":
                m = sum(j >= k for j in pin)
                cost += c * (ceildiv(m + n, g.width) - ceildiv(m, g.width)) + n * r
        w = g.B // (k + 1)
        h = pin.count(k)
        us = cost + a * (ceildiv(h + n, w) - ceildiv(h, w))
        if not pin and g.table and k < 4:
            if n >= 8:
                us += (23041, 4712, -3252, -2890)[k]
            elif n in NOBS[:3]:
                us = US[k][NOBS.index(n)]
        out.append(F(reward, us))
    return out


def geometry():
    rng = Random(112)
    checked = 0
    for g in (L4, DS, ONE, Profile(32, 0, "serial", L4.price),
              Profile(32, 5, "block", DS.price)):
        for n in range(1, 65):
            for k in range(g.D + 1):
                d = (k,) * n
                turns = ledger(g, d)[0]
                assert (turns == 1) == (n <= g.B and k <= g.B // n - 1)
                assert (turns > 1) == (n * (k + 1) > g.B)
                assert drain(g, d) == ledger(g, d)
            for _ in range(4):
                locked = tuple(rng.choice([None, None, 0, rng.randrange(g.D + 1)])
                               for _ in range(n - 1)) + (None,)
                curves = [curve(F(rng.randrange(6), 5), g.D) for _ in locked]
                rates = incremental(g, curves, locked)
                for k in range(g.D + 1):
                    d = tuple(k if j is None else j for j in locked)
                    assert rates[k] == score(g, curves, d, all(j is None for j in locked))
                    assert ledger(g, d) == drain(g, d)
                    checked += 1
        for d in product(range(g.D + 1), repeat=4):
            assert ledger(g, d) == drain(g, d)
            assert len(set(d)) <= ledger(g, d)[0]
            checked += 1
    assert ledger(L4, (0, 1))[0] == 2
    assert [ledger(L4, (0,) * n)[0] for n in (12, 16, 17)] == [1, 1, 2]
    assert [best(DS, [curve(F(2, 3), DS.D)] * n) for n in NOBS[:4]] == [3, 2, 1, 0]
    print("Turn and mixed-eligibility comparisons:", checked)


def boundaries():
    # All vectors at three adjacent base prices. Left of 33, a split wins.
    for base in (32, 33, 34):
        g = Profile(8, 3, "serial", (base, 10, 0, 1))
        curves = [curve(F(p), 3) for p in (0, 1)]
        common = best(g, curves)
        assert common == 3
        split = score(g, curves, (0, 3))
        flat = score(g, curves, (common, common))
        assert (split > flat, split == flat) == (base < 33, base == 33)
        assert max(score(g, curves, d) for d in product(range(4), repeat=2)) == max(flat, split)
    for n, b, depth in ((4, 7, 2), (9, 8, 1)):
        g = Profile(b, depth, "serial", (22, 10, 0, 1))
        assert best(g, [curve(F(1), depth)] * n) == depth
    # Exhaust the signed threshold, including a pinned zero straggler.
    g = Profile(8, 3, "serial", (6000, 970, 1200, 300))
    curves = [curve(p, g.D) for p in (F(0), F(1, 2), F(4, 5), F(1))]
    for d in product(range(4), repeat=4):
        for u in ((0, 0, 0, 0), (1, 1, 1, 1), (0, 2, 2, 2)):
            gd, gu = ledger(g, d)[0], ledger(g, u)[0]
            ed, eu = (sum(s[k] for s, k in zip(curves, v)) for v in (d, u))
            xd, xu = time_us(g, d) - 6000*gd, time_us(g, u) - 6000*gu
            assert (score(g, curves, d) < score(g, curves, u)) == (
                ed*xu - eu*xd < 6000*(eu*gd - ed*gu))
    for n in NOBS[:4]:
        t0, t1, t2 = [time_us(L4, (j,)*n) for j in range(3)]
        for p in (F(i, 100) for i in range(101)):
            s = curve(p, 2)
            assert (s[0]/t0 > s[1]/t1) == (p < F(t1-t0, t0))
            assert (s[1]/t1 > s[2]/t2) == (p*p < (1+p)*F(t2-t1, t1))


def feedback():
    for c, d, x in product(range(1, 6), range(6), range(8)):
        a = min(x, d)
        v = min(a, c)
        censored = d < c and a == d
        compatible = {min(y, c) for y in range(8) if min(y, d) == a}
        assert censored == (len(compatible) > 1)
        assert censored or v == min(x, c)
        assert v <= c and (v < c and not censored) == (a < d and a < c)
        for k in range(d + 1):
            assert min(a, k) == min(x, k)
    for d in range(1, 6):
        h = Counter(min(x, d) for x in [0, 1, 1, 2, 3, 4, 5, 5])
        for k in range(d + 1):
            total = sum(w*(1+min(x, k)) for x, w in h.items())
            assert total == h.total() + sum(w for j in range(k) for x, w in h.items() if j < x)
    # The censored likelihood factors exactly, including zero and full blocks.
    rows = [(d, min(x, d)) for d, x in [(0, 5), (1, 1), (1, 0), (2, 1),
                                           (3, 3), (5, 2), (4, 5), (5, 5)]]
    n = [sum(j < d and j <= a for d, a in rows) for j in range(5)]
    s = [sum(j < a for d, a in rows) for j in range(5)]
    assert n[0] == 7 and sum(s) == sum(a for _, a in rows)
    km = [F(a, b) if b else F(0) for a, b in zip(s, n)]
    def likelihood(q):
        direct = prod(prod(q[:a]) * (1 - q[a] if a < d else 1) for d, a in rows)
        assert direct == prod(p**u * (1-p)**(v-u) for p, v, u in zip(q, n, s))
        return direct
    peak = likelihood(km)
    assert all(likelihood(q) <= peak for q in product((F(0), F(1, 2), F(1)), repeat=5))
    # Identical accepted lengths, different risk sets.
    assert [min(1, d) for d in (1, 2)] == [1, 1]
    assert [int(1 < d) for d in (1, 2)] == [0, 1]
    # Stop after first success. Predictable sampling, biased fitted fraction.
    assert F(1, 2)*1 + F(1, 4)*F(1, 2) == F(5, 8)
    p = F(4, 5)
    assert (p + p*p)/2 == F(18, 25) < p
    # Constant conditional continuation attains the IFR envelope.
    for tail in (F(0), F(1, 3), F(2, 3)):
        q = [p, F(2, 3), tail, tail, tail]
        for j in range(2, 6):
            assert prod(q[:j]) <= prod(q[:2]) * q[1]**(j-2)
    print("Mixed KM risk/pass:", n, s, "likelihood", peak)


def measured():
    assert L4.price == (14026, 3053, 250, 1608)
    print("L4 cold aggregate observations (tok/s); best observed decode arm, its cold aggregate, uplift")
    print("clients   fixed 0/1/2/3             dynamic    k   lookup     vs dynamic")
    for i, n in enumerate(NOBS):
        col = " ".join(f"{row[i]:5.1f}" if i < len(row) else "    -" for row in COLD)
        line = f"{n:7}   {col}    {DYNAMIC[i]:6.1f}"
        if i < 4:
            vals = [F(str(row[i])) for row in DECODE]
            e = [rate * us[i] / 10**6 for rate, us in zip(vals, US)]
            k = max(range(4), key=lambda j: e[j]/US[j][i])
            assert k == (3, 3, 1, 1)[i] and all(e[j]*US[k][i] <= e[k]*US[j][i] for j in range(4))
            assert k == max(range(4), key=lambda j: COLD[j][i])
            line += f"    {k}   {COLD[k][i]:6.1f}     {COLD[k][i]/DYNAMIC[i]-1:+.1%}"
        print(line)
    print("L4 warm measured, nomtp / dynamic:", WARM, WARM_DYN)
    print("L4 cold pure decode observations by k:", DECODE)
    # Different histories at different k. No exact shared survival law at n=2.
    y = [F(str(DECODE[k][1])) * US[k][1] / 2_000_000 for k in (1, 2, 3)]
    assert y[2] - y[1] > y[1] - y[0]


class Learner:
    """Serving-only eight-word statistics plus the existing seat and policy counters."""
    def __init__(self):
        self.rounds = self.accepted = self.clock = 0
        self.z = [0] * 8

    def observe(self, d, a):
        assert 0 <= a <= d <= 5
        self.clock += 1
        self.rounds += int(d > 0)
        self.accepted += a
        for j in range(min(d, a + 1)):
            if j:
                self.z[j-1] += 1
            if j < min(a, 4):
                self.z[4+j] += 1

    def yields(self, g):
        risk = [self.rounds] + self.z[:4]
        passed = self.z[4:] + [self.accepted - sum(self.z[4:])]
        out, surv = [Q], Q
        for n, s in zip(risk[:g.D], passed):
            assert 0 <= s <= n
            den = n + (5 if g.mode == "serial" else 6)
            surv = (surv * (s + 4) + den//2)//den
            out.append(out[-1] + surv)
        return out


def probe(t):
    return t > 0 and 4 * isqrt(t//4)**2 == t


def choose(g, seats, explore=True):
    if explore and any(probe(seat.clock+1) for seat in seats):
        return g.D
    sums = [0] * (g.D+1)
    for seat in seats:
        for k, v in enumerate(seat.yields(g)):
            sums[k] += v
    a = 0
    for k in range(1, g.D+1):
        if sums[k]*time_us(g, (a,)*len(seats)) > sums[a]*time_us(g, (k,)*len(seats)):
            a = k
    return a


def lockout():
    # k=1 is profitable at p=.8, yet no myopic play updates these failed first hops.
    naive, probing = ([Learner() for _ in range(8)] for _ in range(2))
    for seat in naive + probing:
        for _ in range(12):
            seat.observe(1, 0)
    rng = Random(64)
    first = None
    for t in range(1, 4097):
        assert choose(L4, naive, False) == 0
        k = choose(L4, probing)
        if first is None and choose(L4, probing, False) == 1:
            first = t
        for a, b in zip(naive, probing):
            a.observe(0, 0)
            b.observe(k, min(k, latent(rng, F(4, 5), 4)))
    assert all(s.rounds == 12 for s in naive) and first is not None
    assert sum(probe(t) for t in range(1, 4097)) == 32
    assert choose(L4, probing, False) == 1
    print("N=8 p=.8 after 12 misses: naive no recovery in 4096, probes recover k=1 at", first)


def latent(rng, p, D):
    for j in range(D):
        if rng.randrange(p.denominator) >= p.numerator:
            return j
    return D


def independent(g, ps):
    """Synthetic independent positive-depth oracle. No contention in its decision."""
    return tuple(max(range(1, g.D+1), key=lambda k: curve(p, k)[k]/time_us(g, (k,))) for p in ps)


@lru_cache(maxsize=None)
def choices(g, ps):
    curves = [curve(p, g.D) for p in ps]
    arms = [(sum(s[k] for s in curves), time_us(g, (k,)*len(ps))) for k in range(g.D+1)]
    k = best(g, curves)
    e, t = arms[k]
    assert max(u*t - e*v for u, v in arms) == 0
    d = independent(g, ps)
    separate = sum(s[j] for j, s in zip(d, curves)), time_us(g, d)
    return arms, k, separate


def stress(g, ps, steps=2048):
    arms, k, separate = choices(g, ps)
    rng = Random(112)
    seats = [Learner() for _ in ps]
    elapsed, emitted, total = 0, 0, F(0)
    for _ in range(steps):
        j = choose(g, seats)
        expected, us = arms[j]
        total += expected
        elapsed += us
        for seat, p in zip(seats, ps):
            a = min(j, latent(rng, p, g.D))
            seat.observe(j, a)
            emitted += 1 + a
    lam = F(*arms[k])
    assert total <= lam * elapsed  # predictable renewal bound, no realized-path claim
    assert abs(emitted - total) < 8 * (len(ps)*steps)**0.5 * g.D
    vals = [F(*arm) for arm in arms[:4] + [separate, arms[k], (total, elapsed)]]
    return k, " ".join(f"{float(x*10**6):6.1f}" for x in vals)


def churn(g):
    # Exogenous changes. Keep survivors in order and initialize arriving seats from scratch.
    rng = Random(67)
    seats, ps, states = [], [], []
    for n in (1, 2, 4, 8, 12, 8, 4, 2)*8:
        seats, ps = seats[:n], ps[:n]
        while len(seats) < n:
            seats.append(Learner())
            ps.append(rng.choice([F(0), F(1, 2), F(4, 5), F(1)]))
        arms, k, separate = choices(g, tuple(ps))
        for _ in range(16):
            j = choose(g, seats)
            states.append((arms, k, separate, j))
            for s, p in zip(seats, ps):
                s.observe(j, min(j, latent(rng, p, g.D)))
    # Exogenous state sequence has a *global* renewal optimum at one shadow price.
    def rate(pairs):
        e, t = zip(*pairs)
        return sum(e)/sum(t)
    lam = F(0)
    for _ in range(64):
        chosen = [max(arms, key=lambda a: a[0] - lam*a[1]) for arms, *_ in states]
        new = rate(chosen)
        if lam == new:
            break
        assert lam < new
        lam = new
    else:
        raise AssertionError("Dinkelbach did not converge")
    assert sum(max(u - lam*v for u, v in arms) for arms, *_ in states) == 0
    static = [rate([arms[k] for arms, *_ in states]) for k in range(g.D+1)]
    local = rate([arms[k] for arms, k, _, _ in states])
    online = rate([arms[j] for arms, _, _, j in states])
    separate = rate([pair for _, _, pair, _ in states])
    assert max(*static, local, online) <= lam
    print("churn  ", " ".join(f"{float(x*10**6):6.1f}" for x in
                              static[:4]+[separate, local, online]), f"global {float(lam*10**6):.1f}")


def main():
    measured()
    geometry()
    boundaries()
    feedback()
    lockout()
    for g, title in ((L4, "L4 B16 D4"), (DS, "DSpark B8 D5 batched")):
        print(title, "modeled decode tok/s (conditional progress / charged time)")
        print("scenario    k0     k1     k2     k3  indep  oracle online  best depth")
        for n in (1, 2, 4, 8, 12, 16, 17):
            k, row = stress(g, (F(4, 5),)*n)
            print(f".8 x {n:2} ", row, " k =", k)
        for name, ps in (("zero", [F(0)]*8), ("half", [F(1, 2)]*8),
                         ("0/.8", [F(0), F(4, 5)]*4), ("0/1", [F(0), F(1)]*4)):
            k, row = stress(g, tuple(ps))
            print(f"{name:7}", row, " k =", k)
        churn(g)
    print("Track 112 verification passed.")


if __name__ == "__main__":
    main()
