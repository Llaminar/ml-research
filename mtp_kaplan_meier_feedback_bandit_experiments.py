# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Track 105. Deterministic feedback-only experiments. No model or device access."""

from fractions import Fraction as Q
from functools import lru_cache
from itertools import accumulate, combinations_with_replacement, product
from math import comb, isclose, log, log1p, sqrt
from random import Random
from statistics import mean

D = 15
ARMS = range(1, D + 1)
REPS = 16
# ff587b6073, MTPDepthCostProfile.h:34-61, microseconds.
ROCM = {
    "G": (0, 33853, 38657, 44485, 50678, 54652, 59379, 64089, 72849,
          76018, 81652, 85536, 90843, 95966, 101074, 104359),
    "S": (0, 34022, 38758, 44734, 50902, 54971, 59622, 64427, 73224,
          76427, 82064, 86158, 91538, 96474, 101630, 104715),
}
# MTPDepthPolicyBellmanDinkelbach.h:148-219, c, V1, V4, V8, V16.
LEDGERS = {
    "Track79B": (Q(8106, 15), 7197, Q(96396, 10), Q(120822, 10), 16114),
    "TP2": (870, 7250, 9490, 9490, 9500),
    "Overlay": (1900, 12600, 14100, 14100, 14700),
    "PP": (650, 7550, 11250, 12790, 17650),
}
RIGS = ("TP4", "TP2", "Overlay")


def costs(rig, law):
    if rig == "TP4":
        return ROCM[law]
    c, v1, v4, v8, v16 = LEDGERS[rig]
    return (v1,) + tuple(d * c + (v4 if d <= 3 else v8 if d <= 7 else v16) for d in ARMS)


# Synthetic conditional pass percentages by hop. Repeat the last entry to depth 15.
SHAPES = {
    "Repetition": ((100, 100, 100, 100, 100, 30, 0), (100, 100, 100, 100, 99, 29, 0)),
    "Python": ((89, 86, 83, 82, 78, 72, 55, 40), (91, 88, 86, 83, 77, 63, 50, 30)),
    "Builtin": ((97, 94, 93, 92, 90, 87, 40, 25), (93, 92, 91, 90, 88, 84, 43, 20)),
    "Long-Python": ((87, 82, 78, 72, 61, 52, 30), (82, 79, 73, 61, 49, 31, 23)),
    "Prose": ((80, 79, 76, 72, 59, 44, 30), (87, 84, 83, 81, 76, 58, 42, 28)),
}
CASES = [(name, law, row + (row[-1],) * (D - len(row)))
         for name, pair in SHAPES.items() for law, row in zip("GS", pair)]


def sample(rng, shape):
    for i, pct in enumerate(shape):
        if rng.randrange(100) >= pct:
            return i
    return D


def histogram(lengths):
    h = [0] * 16
    for x in lengths:
        assert 0 <= x <= D
        h[x] += 1
    assert max(h) < 65536
    return h


def summary(h, d):
    return sum(h), sum(j * v for j, v in enumerate(h)), h[0], h[d]


def interval(d, k, stats):
    """Verified-state interval, MTPSurvivalScoreInterval.h:164-196."""
    r, a, z, f = stats
    if k >= d:
        return r + a, r + a + (k - d) * f
    n, s = r - z - f, a - d * f
    if d == 2:
        return r + f + n, r + f + n
    q, rem = divmod(s - n, d - 2)
    return (r + k * f + n + q * (k - 1) + min(rem, k - 1),
            r + k * f + min(s, k * n))


def update(h, d, trials, passed):
    """Convert a disjoint same-depth window to right-censored hop counts."""
    assert sum(h[d + 1:]) == 0
    live = sum(h)
    for i in range(d):
        trials[i] += live
        live -= h[i]
        passed[i] += live
    assert live == h[d]


def factors(trials, passed):
    return [Q(s, n) if n else Q(0) for n, s in zip(trials, passed)]


def curve(p):
    """S_0 = 1. Cumulative sum includes the mandatory verified state."""
    s = [1]
    for x in p:
        s.append(s[-1] * x)
    return s, list(accumulate(s))


def winner(e, t):
    return max(range(1, len(e)), key=lambda k: e[k] / t[k])


def bellman(p, t, limit=D + 1):
    """Backward surplus with earliest stopping, cross-checked against a full scan."""
    s, e = curve(p)
    rate = 0
    for _ in range(limit):
        gain, stop = 0, len(p)
        for k in range(stop - 1, 0, -1):
            gain += s[k + 1] - rate * (t[k + 1] - t[k])
            if gain <= 0:
                gain, stop = 0, k
        new = e[stop] / t[stop]
        if new <= rate or (isinstance(new, float) and new <= rate * (1 + 1e-12)):
            break
        rate = new
    best = winner(e, t)
    exact = e[best] / t[best]
    if isinstance(new, Q):
        assert new == exact and max(e[k] - new * t[k] for k in range(1, len(e))) == 0
    else:
        assert isclose(new, exact, rel_tol=1e-11)
    return stop, e


class Confirmation:
    """Interval ranking, disjoint confirmation, a charged trial and one rejection cache."""

    def __init__(self, t, required=3):
        self.t, self.required = t, required
        self.d, self.age = 5, 8
        self.bank = []
        self.pending = self.failed = None
        self.target = self.streak = 0

    def propose(self, stats, score):
        d, t = self.d, self.t
        r, a, _, _ = stats
        rank = []
        for k in ARMS:
            if k == d or (self.failed and self.failed[0] == k and score >= self.failed[1]):
                continue
            lo, hi = interval(d, k, stats)
            if hi * t[d] <= (r + a) * t[k]:
                continue
            supported = lo * t[d] > (r + a) * t[k]
            rank.append((not supported, -Q(lo, t[k]) if supported else 0,
                         abs(k - d), t[k], k))
        return min(rank)[-1] if rank else d

    def observe(self, x):
        self.bank.append(x)
        self.age += 1
        if len(self.bank) < 4:
            return
        d = self.d
        stats = summary(histogram(self.bank), d)
        r, a, _, _ = stats
        score = Q(r + a, r * self.t[d])
        if self.pending:
            old, ref = self.pending
            self.pending = self.failed = None
            if score <= ref:
                self.d, self.failed = old, (d, score)
        else:
            k = self.propose(stats, score) if self.age >= 8 else d
            if k == d and r < 16:
                return
            self.streak = (1 + self.streak if k == self.target else 1) if k != d else 0
            self.target = k
            if self.streak == self.required:
                self.d, self.pending, self.streak = k, (d, score), 0
                self.failed = None
        self.bank.clear()
        if self.d != d:
            self.age = 0


def two_stage(d, stats):
    r, a, z, f = stats
    first = (r - z) / r
    if not a:
        return 0., 0., 0.
    tail = first if d == 1 else (a - (r - z)) / (a - f)
    alpha, beta = a + 1, r - f + 1
    total = alpha + beta
    sd = sqrt(alpha * beta / (total * total * (total + 1)))
    ext = min(tail, max(0., alpha / total - sd)) if f else 0.
    return first, tail, ext


class TwoStage:
    """Scalar gates and two-stage fit from the Bellman header, lines 677-799."""

    def __init__(self, t):
        self.t, self.d, self.bank = t, 5, []

    def observe(self, x):
        self.bank.append(x)
        d, t = self.d, self.t
        r, a, z, f = stats = summary(histogram(self.bank), d)
        if not (r >= 16 or (d > 1 and not a) or (d > 2 and r >= 6 and 2 * a <= r)
                or (d <= 3 and r >= 8 and 4 * f >= 3 * r)
                or (d >= 7 and r >= 12 and not z and f == r)):
            return
        cap = d
        if f:
            cap = 7 if d < 7 or (d == 7 and (z or 4 * f < 3 * r)) else D
        first, tail, ext = two_stage(d, stats)
        k, e = bellman([first] + [tail] * (d - 1) + [ext] * (cap - d), t, 8)
        margin = 200 + (100 * (r < 16) + 200 * (d <= 7 < k) if k > d else 0)
        current = e[d] / t[d]
        if k != d and e[k] / t[k] > (1 + margin * 1e-4) * current:
            floor = 7 if d > 7 else d - 1
            target = max(k, floor) if k < d and a > r else k
            if target == k or e[target] / t[target] > 1.005 * current:
                self.d = target
        if self.d != d or r >= 16:
            self.bank.clear()


@lru_cache(None)
def upper(n, s):
    """Upper endpoint of a uniform-mixture likelihood-ratio confidence sequence."""
    if s == n:
        return 1.
    # Integral_0^1 p^s(1-p)^(n-s) dp = 1 / ((n+1) * binom(n,s)).
    threshold = -log((n + 1) * comb(n, s)) - log(D / .05)
    lo, hi = s / n, 1.
    for _ in range(45):
        q = (lo + hi) / 2
        if s * log(q) + (n - s) * log1p(-q) >= threshold:
            lo = q
        else:
            hi = q
    assert s / n <= hi <= 1
    return hi


def optimistic(trials, passed):
    u, last = [], 1.
    for n, s in zip(trials, passed):
        if n:
            last = upper(n, s)
        u.append(last)  # IFR projection for unexposed hops only.
    return u


class ProbeCommit:
    """Ablation. Use the first four runs at seven once, with no extrapolation."""

    def __init__(self, t):
        self.t, self.d, self.xs = t, 7, []

    def observe(self, x):
        if len(self.xs) < 4:
            self.xs.append(x)
            if len(self.xs) == 4:
                h = histogram(self.xs)
                totals = list(accumulate([4] + [sum(h[k:]) for k in range(1, 8)]))
                self.d = max(range(1, 8), key=lambda k: Q(totals[k], self.t[k]))


class RegimeA:
    def __init__(self, t):
        self.t, self.d = t, 7
        self.h = [0] * 16
        self.n, self.s = [0] * D, [0] * D

    def observe(self, x):
        self.h[x] += 1
        if sum(self.h) == 4:
            update(self.h, self.d, self.n, self.s)
            self.h = [0] * 16
            self.d, _ = bellman(optimistic(self.n, self.s), self.t)


# Eligible (played depth, accepted length) digit pairs from the two Recorded.h
# k{Greedy,Stochastic}TrainPythonExpected decision arrays, in chronological order.
RECORDED = (
    (1, "G", "55 51 51 51 11 11 11 11 11 11 11 11 22 22 21 22 22 21 22 20 30 33 30 30 "
             "22 22 22 22 20 22 21 22 44 44 44 44 43 44 43 44 33 33 33 33 33 33 33 30 "
             "40 42 44 44 33 32 33 33 33 33 33 33 55 55 55 54 55 55 55 55 66 66 65"),
    (1, "S", "53 55 55 50 60 62 60 66 55 55 55 55 53 50 51 55 72 77 75 73 55 52 55 51 "
             "51 53 52 52 33 33 33 33 31 32 33 33 44 44 44 44 44 44 43 40 55 55 55 55 "
             "55 55 55 51 66 66 66 66"),
    (3, "G", "55 51 51 51 55 55 51 55 51 51 51 53 51 53 50 54 50 55 55 50 52 52 55 55 "
             "55 55 55 54 66 60 66 66 55 55 50 52 55 52 50 53 52 55 55 55 55 55 55 54 "
             "52 52 55 55 55 55 55 55 55"),
    (3, "S", "53 55 55 50 50 52 50 55 55 55 55 52 54 52 50 51 55 52 55 55 55 51 55 55 "
             "50 51 51 53 52 52 55 51 53 55 52 55 55 51 55 55 55 55 53 50 66 66 66 66 "
             "66 66 63 66 66 66 66"),
)


def check_recorded():
    total = 0
    for required, law, pairs in RECORDED:
        policy = Confirmation(ROCM[law], required)
        for i, (d, x) in enumerate(pairs.split(), 1):
            assert policy.d == int(d), (required, law, i, policy.d, d)
            policy.observe(int(x))
            total += 1
    assert total == 239
    print(f"Recorded Python traces | {total}/{total} eligible played depths matched")


def check_histograms():
    for d, k in product(ARMS, repeat=2):
        recoverable = all(min(min(x, d), k) == min(x, k) for x in range(D + 1))
        assert recoverable == (k <= d)
    # Check both endpoints for every small multiset class, including empty interiors.
    for d in range(1, 8):
        groups = {}
        for xs in combinations_with_replacement(range(d + 1), 5):
            stats = summary(histogram(xs), d)
            for k in range(1, d + 1):
                groups.setdefault((stats, k), []).append(sum(1 + min(x, k) for x in xs))
        for (stats, k), vals in groups.items():
            assert interval(d, k, stats) == (min(vals), max(vals))
    assert interval(4, 2, (2, 4, 0, 0)) == (5, 6) and 5 * 12 < 6 * 11 < 6 * 12
    rng = Random(310105)
    total = width = gap = 0
    unresolved = dict.fromkeys(RIGS, 0)
    affected = dict.fromkeys(RIGS, 0)
    for i in range(10_000):
        _, law, shape = CASES[i % len(CASES)]
        d, r = rng.randint(1, D), rng.choice((4, 8, 16))
        xs = [min(d, sample(rng, shape)) for _ in range(r)]
        h = histogram(xs)
        stats = summary(h, d)
        n, s = [0] * D, [0] * D
        update(h, d, n, s)
        km, _ = curve(factors(n[:d], s[:d]))
        assert sum(s[1:]) == stats[1] - (r - h[0]) and sum(n[1:]) == stats[1] - h[d]
        assert sum(n) == stats[1] + r - h[d]
        assert all(a >= b for a, b in zip(s, s[1:]))
        tables = {rig: costs(rig, law) for rig in RIGS}
        hit = set()
        for k in range(1, d + 1):
            count = sum(h[k:])
            assert count == s[k - 1] == r * km[k]
            v = r + sum(h[j] * min(j, k) for j in range(d + 1))
            assert v == r + sum(s[:k]) == sum(1 + min(x, k) for x in xs)
            lo, hi = interval(d, k, stats)
            assert lo <= v <= hi
            total += 1
            width += lo < hi
            gap += hi - lo
            for rig, t in tables.items():
                inc = (r + stats[1]) * t[k]
                if lo * t[d] <= inc < hi * t[d]:
                    unresolved[rig] += 1
                    hit.add(rig)
                if lo * t[d] > inc:
                    assert v * t[d] > inc
                if hi * t[d] <= inc:
                    assert v * t[d] <= inc
        for rig in hit:
            affected[rig] += 1
    print(f"10,000 windows | {total} k<=d | {width} wide intervals | total width {gap} -> 0")
    for rig in RIGS:
        assert 0 < unresolved[rig] <= width
        print(f"{rig:8} unresolved {unresolved[rig]:5} in {affected[rig]:4} windows -> 0 "
              f"({total}/{total} exact)")


def check_likelihood():
    data = [(1, 1), (1, 0), (2, 2), (2, 1), (3, 2), (3, 3), (3, 0)]
    n, s = [0] * 3, [0] * 3
    for d, x in data:
        update(histogram([x]), d, n, s)
    assert n == [7, 4, 2] and s == [5, 3, 1]
    p = factors(n, s)

    def likelihood(q):
        raw = grouped = Q(1)
        for d, x in data:
            for a in q[:x]:
                raw *= a
            if x < d:
                raw *= 1 - q[x]
        for trials, passed, a in zip(n, s, q):
            grouped *= a ** passed * (1 - a) ** (trials - passed)
        assert grouped == raw
        return grouped

    optimum = likelihood(p)
    for q in product([Q(i, 10) for i in range(1, 10)], repeat=3):
        alt = likelihood(q)
        kl = sum(m * (a * log(a / b) + (1 - a) * log((1 - a) / (1 - b)))
                 for m, a, b in zip(n, p, q))
        assert optimum > alt and kl > 0 and isclose(log(optimum / alt), kl, abs_tol=1e-12)
    print(f"Mixed risk {n} passes {s} | exact likelihood {optimum}, 729 strict KL checks")


def check_beta_ifr():
    print("case           p0     tail   pooled   BetaTail  liveExt")
    for name, xs, d, direction in [
        ("decay", [0] + [1] * 7 + [2] * 2, 2, 1),
        ("bimodal", [0] * 6 + [2] * 4, 2, -1),
        ("prior flip 1", [0] * 9 + [1] * 4 + [3], 3, -1),
        ("prior flip 2", [0] + [1] + [3] * 2, 3, 1),
    ]:
        r, a, z, f = stats = summary(histogram(xs), d)
        b, n, s = r - z, a - f, a - (r - z)
        p0, tail = Q(b, r), Q(s, n)
        pool, post = Q(a + 1, a + r - f + 2), Q(s + 1, n + 2)
        assert n - s == r - z - f
        assert pool - post == Q(r, r + n + 2) * (p0 - post)
        assert pool - tail == (r * (p0 - tail) + 1 - 2 * tail) / (r + n + 2)
        assert Q(a, r + n) - tail == Q(r, r + n) * (p0 - tail)
        assert direction * (pool - post) > 0
        assert ((p0 - tail) * (pool - post) < 0) == name.startswith("prior")
        ext = two_stage(d, stats)[2]
        assert ext <= float(tail)
        print(f"{name:13} " + " ".join(f"{float(x):7.4f}" for x in (p0, tail, pool, post, ext)))

    t = ROCM["G"]
    # Compared with the unsmoothed tail, the +1 terms can reverse either sign.
    assert Q(8, 11) < Q(3, 4) < Q(4, 5)
    assert Q(4, 17) < Q(1, 4) < Q(6, 23)
    # Lean separation. Conditional probabilities over 7 measured hops.
    first, tail, _ = two_stage(7, (5, 34, 0, 4))
    assert first == 1 and tail == 29 / 30
    fit = [Q(1)] + [Q(29, 30)] * 14
    cap = [Q(1)] * 6 + [Q(4, 5)] * 9
    actual = cap[:7] + [Q(0)] * 8
    assert [bellman(p, t)[0] for p in (fit, cap, actual)] == [15, 7, 7]
    assert all(x <= y for x, y in zip(curve(actual)[0], curve(cap)[0]))
    # Repetition analogue. Five saturated hops do not reveal the sixth-hop cliff.
    p = [Q(1)] * 5 + [Q(3, 10)] + [Q(0)] * 9
    naive = bellman([Q(1)] * D, t)[0]
    safe = bellman(p[:6] + [p[5]] * 9, t)[0]
    star, e = bellman(p, t)
    loss = 1 - e[naive] * t[star] / (e[star] * t[naive])
    assert (naive, safe, star) == (15, 5, 5) and .44 < loss < .46
    print(f"TP4 fit/cap/true 15/7/7 | repetition 15/5/5 after exposing hop 6, "
          f"naive loss {float(loss):.3%}")
    # Pointwise optimism does not force the chosen arm to be optimal.
    assert Q(9, 5) < Q(61, 25) / Q(4, 3) and Q(66, 25) / Q(4, 3) < 2
    for _, law, shape in CASES:
        p = [Q(x, 100) for x in shape]
        assert all(a >= b for a, b in zip(p, p[1:]))
        for d in ARMS:
            bound = p[:d] + [p[d - 1]] * (D - d)
            u = [min(Q(1), a + Q(1, 20)) for a in bound]
            true_s, true_e = curve(p)
            assert all(x <= y <= z for x, y, z in zip(true_s, curve(bound)[0], curve(u)[0]))
            for rig in RIGS:
                t = costs(rig, law)
                k, e = bellman(u, t)
                j = winner(true_e, t)
                assert e[k] / t[k] >= true_e[j] / t[j] and k >= j
                assert all(e[a] * true_e[b] <= true_e[a] * e[b]
                           for a in ARMS for b in range(a, D + 1))


def check_minimax():
    """Exact deterministic game. The oracle also pays for its last transaction."""
    t, budget = ROCM["G"], 256
    lengths = range(1, 8)

    def play(l, probes):
        b, elapsed = budget, 0
        for d in probes:
            b -= 4 * (1 + min(l, d))
            elapsed += 4 * t[d]
        k = min(l, probes[-1])
        return elapsed + (b + k) // (1 + k) * t[k]

    oracle = {l: min((budget + min(l, k)) // (1 + min(l, k)) * t[k] for k in ARMS)
              for l in lengths}
    for l in lengths:
        for p in ARMS:
            yields = [1 + min(l, k) for k in range(p + 1)]
            assert max(range(1, p + 1), key=lambda k: Q(yields[k], t[k])) == min(l, p)
    assert all(oracle[l] == (budget + l) // (1 + l) * t[l] for l in lengths)
    worst = [max(play(l, [p]) - oracle[l] for l in lengths) for p in ARMS]
    crawl = max(play(l, range(1, min(l + 1, 7) + 1)) - oracle[l] for l in lengths)
    assert min(zip(worst, ARMS)) == (120944, 7) and crawl == 293659
    for l in lengths:
        assert play(l, [7]) - oracle[l] == 4 * (t[7] - t[l])

    # Broader deterministic policy class. Known length after failure, otherwise
    # the state is the lower bound on the latent length. Values are excess us.
    @lru_cache(None)
    def known(b, l):
        if b <= 0:
            return -oracle[l]
        return min(t[d] + known(b - 1 - min(l, d), l) for d in ARMS)

    @lru_cache(None)
    def game(b, low):
        if b <= 0:
            return max(-oracle[l] for l in range(low, 8)), 0
        choices = []
        for d in ARMS:
            outcomes = [known(b - 1 - l, l) for l in range(low, min(d, 8))]
            if d <= 7:
                outcomes.append(game(b - 1 - d, max(low, d))[0])
            choices.append((t[d] + max(outcomes), d))
        return min(choices)

    def replay(l):
        b, low, elapsed = budget, 1, 0
        while b > 0:
            _, d = game(b, low)
            x = min(l, d)
            b -= 1 + x
            elapsed += t[d]
            if x < d:
                return elapsed + known(b, x)
            low = max(low, d)
        return elapsed - oracle[l]

    value, initial = game(budget, 1)
    excess, witness = max((replay(l), l) for l in lengths)
    assert excess == value
    assert (value, initial) == (24416, 5) and value < min(worst)
    print(f"256-token minimax us | probe 7 {min(worst)} | unit crawl {crawl} | "
          f"adaptive first {initial} {value} (L={witness})")


def check_costs():
    assert costs("Track79B", "G")[7] == 15865
    assert costs("PP", "G")[15] == 27400
    for eps in (Q(13, 1000), Q(1, 10)):
        for rig, (c, _, v4, v8, v16) in LEDGERS.items():
            t = costs(rig, "G")
            for d in ARMS:
                v = v4 if d <= 3 else v8 if d <= 7 else v16
                for a, b in product((1 - eps, 1 + eps), repeat=2):
                    u = d * a * c + b * v
                    assert (1 - eps) * t[d] <= u <= (1 + eps) * t[d]
        guarantee = (1 - eps) / (1 + eps)
        if eps == Q(13, 1000):
            assert 1 - guarantee < Q(257, 10000)
        # Unit yields. Equal estimated times, adverse tie.
        times = (0, 1 + eps, 1 - eps)
        estimated = (0, times[1] * (1 - eps), times[2] * (1 + eps))
        assert estimated[1] == estimated[2] and winner([0, 1, 1], estimated) == 1
        assert (1 / (1 + eps)) / (1 / (1 - eps)) == guarantee
        lows = {}
        for rig in RIGS:
            low = Q(1)
            for _, law, shape in CASES:
                t = costs(rig, law)
                _, e = curve([Q(x, 100) for x in shape])
                a = winner(e, t)
                for k in ARMS:
                    # Most favorable corner for k. Include ties against the oracle.
                    perturb = [x * (1 - eps if j == k else 1 + eps) for j, x in enumerate(t)]
                    j = winner(e, perturb)
                    if e[k] / perturb[k] >= e[j] / perturb[j]:
                        ratio = (e[k] / t[k]) / (e[a] / t[a])
                        assert guarantee <= ratio <= 1
                        low = min(low, ratio)
            lows[rig] = low
        print(f"Costs +/-{float(eps):.1%} | floor {float(guarantee):.3%} | " +
              " ".join(f"{rig} {float(v):.3%}" for rig, v in lows.items()))

    scale = 65536
    for before, after in (("Overlay", "TP4"), ("TP4", "Overlay"), ("TP2", "TP4")):
        old, new = costs(before, "G"), costs(after, "G")
        x = [t * scale for t in old]
        errors = []
        for i in range(33):
            err = max(abs(Q(x[k], scale * new[k]) - 1) for k in ARMS)
            for k in ARMS:
                dist = abs(x[k] - scale * new[k])
                decay = Q(3, 4) ** i
                assert dist <= decay * abs(old[k] - new[k]) * scale + 2 * (1 - decay)
            if i in (0, 8, 16, 32):
                errors.append(err)
            x = [(3 * u + v * scale + 2) // 4 for u, v in zip(x, new)]
        assert errors[-1] < Q(1, 1000)
        print(f"Q16 {before:7}->{after:7} | max error @0/8/16/32 " +
              " ".join(f"{float(err):8.3%}" for err in errors))


def fixed(tape, budget, t):
    def elapsed(d):
        b = budget
        for i, x in enumerate(tape, 1):
            b -= 1 + min(x, d)
            if b <= 0:
                return i * t[d]
        raise AssertionError("short tape")
    return min((elapsed(d), d) for d in ARMS)


def request(tape, budget, t, controller, star):
    policy = controller(t)
    elapsed = last_miss = 0
    for i, latent in enumerate(tape, 1):
        d = policy.d
        assert d in ARMS
        x = min(d, latent)
        if d != star:
            last_miss = i
        budget -= 1 + x
        elapsed += t[d]
        if budget <= 0:
            # Transactions before a final uninterrupted oracle suffix of >= 4 runs.
            return elapsed, last_miss if i - last_miss >= 4 else None
        policy.observe(x)
    raise AssertionError("short tape")


def bakeoff():
    policies = (Confirmation, TwoStage, RegimeA, ProbeCommit)
    print(f"\nBest fixed = 100% | {REPS} shared tapes | cells %best,locks/mean tx before lock")
    for rig in RIGS:
        for budget in (256, 2048):
            print(f"\n{rig} B={budget}       fixed us      Confirm3        TwoStage        Regime A        Commit7")
            results = []
            for i, (name, law, shape) in enumerate(CASES):
                t = costs(rig, law)
                ref, times, locks = 0, [0] * len(policies), [[] for _ in policies]
                for rep in range(REPS):
                    rng = Random(1050000 + 100 * i + rep)
                    tape = [sample(rng, shape) for _ in range(budget)]
                    baseline, star = fixed(tape, budget, t)
                    ref += baseline
                    for j, policy in enumerate(policies):
                        elapsed, lock = request(tape, budget, t, policy, star)
                        times[j] += elapsed
                        if lock is not None:
                            locks[j].append(lock)
                scores = [100 * ref / elapsed for elapsed in times]
                results.append(scores)
                cells = [f"{v:5.1f},{len(xs):2}/{mean(xs):3.0f}" if xs else f"{v:5.1f}, 0/  -"
                         for v, xs in zip(scores, locks)]
                print(f"{name:11} {law} {ref / REPS:10.0f}   " + "    ".join(cells))
            stats = [(mean(col), 100 - min(col)) for col in zip(*results)]
            print("mean % / worst loss %    " +
                  "    ".join(f"{avg:6.2f}/{loss:5.2f}" for avg, loss in stats))


def main():
    check_recorded()
    check_histograms()
    check_likelihood()
    check_beta_ifr()
    check_minimax()
    check_costs()
    bakeoff()
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
