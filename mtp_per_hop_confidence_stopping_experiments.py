#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Track 106. Finite signal laws, exact renewal rates, and independent checks.

All times are microseconds. Fractions are retained through the solvers and
comparisons. Display formatting alone uses floating point. No model traces or
external libraries are needed.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import accumulate, product
from math import prod
from random import Random

D = 15
ZERO, ONE = F(0), F(1)
Depths = range(1, D + 1)
Row = tuple[tuple[F, F], ...]  # (mass, conditional acceptance)
Law = tuple[Row, ...]
Costs = tuple[F | None, ...]
Rule = tuple[F | None, ...]  # None means mandatory


def buckets(c: str, *residual: str) -> Costs:
    """MTPDepthPolicyBellmanDinkelbach.h, b = 1, 4, 8, 16."""
    return tuple(d * F(c) + F(residual[(d > 0) + (d > 3) + (d > 7)])
                 for d in range(D + 1))


# The zero sentinel in MTPDepthCostProfile.h is an unavailable transaction.
GREEDY = (33853, 38657, 44485, 50678, 54652, 59379, 64089, 72849,
          76018, 81652, 85536, 90843, 95966, 101074, 104359)
STOCHASTIC = (34022, 38758, 44734, 50902, 54971, 59622, 64427, 73224,
              76427, 82064, 86158, 91538, 96474, 101630, 104715)
LEDGERS: dict[str, Costs] = {
    "TP4-G": (None, *map(F, GREEDY)),
    "TP4-S": (None, *map(F, STOCHASTIC)),
    "TP2-79B": buckets("540.4", "7197", "9639.6", "12082.2", "16114"),
    "TP2-live": buckets("870", "7250", "9490", "9490", "9500"),
    "Overlay": buckets("1900", "12600", "14100", "14100", "14700"),
    "PP": buckets("650", "7550", "11250", "12790", "17650"),
}


def clip(x: F) -> F:
    return min(ONE, max(ZERO, x))


def row(*pairs: tuple[int, int]) -> Row:
    """Integer relative weights, acceptances in percent."""
    return tuple((F(w, sum(a for a, _ in pairs)), F(p, 100)) for w, p in pairs)


def beta_bins(a: int = 8) -> Row:
    """Exact bin masses and conditional means of Beta(a,2)."""
    def cdf(x: F) -> F:
        return (a + 1) * x**a - a * x**(a + 1)

    def moment(x: F) -> F:
        return a * x**(a + 1) - F(a * (a + 1), a + 2) * x**(a + 2)

    edges = (ZERO, F(13, 20), F(9, 10), ONE)
    bins = []
    for x, y in zip(edges, edges[1:]):
        mass = cdf(y) - cdf(x)
        bins.append((mass, (moment(y) - moment(x)) / mass))
    assert sum(w*p for w, p in bins) == F(a, a+2)
    return tuple(bins)


def phrase_law(lengths: tuple[int, ...]) -> Law:
    """Independent hazards giving the specified law of the first zero."""
    rows = []
    for d in range(D):
        live = sum(k > d+1 for k in lengths)
        dead = lengths.count(d+1)
        rows.append(row(*[(w, p) for w, p in ((live, 100), (dead, 0)) if w])
                    if live + dead else row((1, 0)))
    return tuple(rows)


def prefix_law(signal: Row, n: int, tail: int) -> Law:
    return (signal,) * n + (row((1, tail)),) * (D - n)


MIX = row((55, 99), (30, 83), (15, 24))
WORKLOADS = {
    "code+prose": prefix_law(MIX, 6, 84),
    "JSON+reason": (row((9, 99), (1, 50)),) * 3
                   + (row((6, 96), (4, 12)),) * 4 + (row((1, 73)),) * 8,
    "repeat+edits": prefix_law(row((9, 100), (1, 4)), 8, 97),
    "hot sampling": prefix_law(row((4, 91), (4, 63), (2, 18)), 5, 60),
    "phrases": phrase_law((4, 7, 11)),
}


def mean(signal: Row) -> F:
    return sum(w*p for w, p in signal)


def fixed(cost: Costs, law: Law) -> dict[int, F]:
    progress, survival = ONE, ONE
    rates = {}
    for d in Depths:
        survival *= mean(law[d-1])
        progress += survival
        rates[d] = progress / cost[d]
    return rates


@dataclass(frozen=True)
class Line:
    """Right-hand affine piece g*x - t starting just above cut, x = s/lambda."""
    cut: F
    g: F
    t: F


Curve = tuple[Line, ...]


def envelope(signal: Row, step: F, child: Curve) -> Curve:
    """Merge all pulled-back child breakpoints, then take max with zero."""
    # At a child switch the slope changes by w*p*dg and cost by w*dt.
    changes = defaultdict(lambda: ZERO)
    for w, p in signal:
        if p:
            prev = ZERO
            for line in child:
                changes[line.cut / p] += w*p*(line.g - prev)
                prev = line.g
    g, t = mean(signal), step
    out = []
    for x, dg in sorted(changes.items()):
        if not out and g*x > t:
            out.append(Line(t/g, g, t))
        g, t = g + dg, t + x*dg
        if out:
            out.append(Line(x, g, t))
    if not out and g:
        out.append(Line(t/g, g, t))
    prev_g = prev_t = ZERO
    for line in out:
        assert prev_g < line.g
        assert line.cut * (line.g - prev_g) == line.t - prev_t
        prev_g, prev_t = line.g, line.t
    assert all(a.cut < b.cut for a, b in zip(out, out[1:]))
    return tuple(out)


def active(curve: Curve, s: F, lam: F) -> tuple[F, F]:
    """Stop on a tie, including at the first breakpoint."""
    i = bisect_left(curve, s/lam, key=lambda line: line.cut)
    return (curve[i-1].g, curve[i-1].t) if i else (ZERO, ZERO)


def evaluate(cost: Costs, law: Law, rule: Rule, signals: Law | None = None) -> tuple[F, F]:
    """Independent forward propagation. Branch on estimates, score on truth."""
    signals = law if signals is None else signals
    # For equal estimated survival, keep both path mass and true live mass.
    states = {ONE: (ONE, ONE)}
    progress, time, stopped = ONE, ZERO, ZERO
    for d in range(D+1):
        nxt = defaultdict(lambda: (ZERO, ZERO))
        for s, (mass, live) in states.items():
            if d == D or (rule[d] is not None and s <= rule[d]):
                time += mass * cost[d]
                stopped += mass
                continue
            for (w, p), (v, estimate) in zip(law[d], signals[d], strict=True):
                assert w == v
                key = s * estimate
                a, b = nxt[key]
                nxt[key] = a + w*mass, b + w*live*p
                progress += w*live*p
        states = nxt
    assert stopped == 1 and time > 0
    return progress, time


def solve(cost: Costs, law: Law) -> tuple[F, Rule, Rule]:
    """Exact piecewise-linear Bellman recursion and finite Dinkelbach iteration."""
    assert len(law) == D
    curves = [()] * (D+1)
    start = int(cost[0] is None)
    for d in reversed(range(start, D)):
        assert cost[d+1] > cost[d] > 0
        assert sum(w for w, _ in law[d]) == 1
        assert all(w > 0 and 0 <= p <= 1 for w, p in law[d])
        curves[d] = envelope(law[d], cost[d+1] - cost[d], curves[d+1])
    lam = max(fixed(cost, law).values())
    while True:
        progress, time = ONE, cost[start]
        for w, p in (law[0] if start else ((ONE, ONE),)):
            g, t = active(curves[start], p, lam)
            progress += w*p*(start+g)
            time += w*t
        assert progress >= lam*time
        if progress == lam*time:
            break
        lam = progress / time
    tau, myopic = [None] * D, [None] * D
    for d in range(start, D):
        curve, mu = curves[d], mean(law[d])
        step = cost[d+1] - cost[d]
        tau[d] = clip(lam * curve[0].cut) if curve else ONE
        myopic[d] = clip(lam * step / mu) if mu else ONE
        assert ZERO <= tau[d] <= myopic[d] <= ONE
        # Recompute continuation directly on both sides and at the exact cut.
        # The strictly increasing slopes checked above certify the whole interval.
        for s in (ZERO, tau[d]/2, tau[d], (tau[d]+1)/2, ONE, myopic[d]):
            option = ZERO
            for w, p in law[d]:
                g, t = active(curves[d+1], s*p, lam)
                option += w*(s*p*g - lam*t)
            delta = s*mu + option - lam*step
            g, t = active(curve, s, lam)
            assert s*g - lam*t == max(ZERO, delta)
            assert (s > tau[d]) == (delta > 0)
            if s == myopic[d] and mu and lam*step <= mu:
                assert (option > 0) == (tau[d] < myopic[d])
    assert evaluate(cost, law, tuple(tau)) == (progress, time)
    return lam, tuple(tau), tuple(myopic)


def speed(rate: F) -> float:
    return float(1_000_000 * rate)


def pct(ratio: F) -> float:
    return float(100 * (ratio - 1))


def threshold_tables() -> None:
    print("1. Exact cuts, rates in tok/s.  * = mandatory first draft")
    for name, signal in (("mixture", MIX), ("Beta(8,2), three bins", beta_bins())):
        law = (signal,) * D
        print(name)
        print("profile    rate", "".join(f"{d:6}" for d in range(D)), "  myop3 myop7")
        for label, cost in LEDGERS.items():
            lam, tau, myopic = solve(cost, law)
            if label in ("TP2-79B", "PP"):
                assert all(tau[d] < myopic[d] for d in (3, 7))
            cuts = "".join(f"{float(v):6.3f}" if v is not None else "     *" for v in tau)
            print(f"{label:8} {speed(lam):6.2f} {cuts}  "
                  f"{float(myopic[3]):5.3f} {float(myopic[7]):5.3f}")
        # Uniform, uninformative observations reduce to a fixed stopping time.
        for cost in LEDGERS.values():
            flat = (((ONE, mean(signal)),),) * D
            assert solve(cost, flat)[0] == max(fixed(cost, flat).values())


def full_paths(law: Law) -> list[tuple[F, tuple[F, ...]]]:
    """Reveal the whole confidence sequence, keeping acceptance outcomes latent."""
    paths = [(ONE, ONE, (ONE,))]
    for signal in law:
        paths = [(mass*w, s*p, seq + (seq[-1]+s*p,))
                 for mass, s, seq in paths for w, p in signal]
    assert sum(mass for mass, _, _ in paths) == 1
    return [(mass, seq) for mass, _, seq in paths]


def clairvoyant(cost: Costs, paths: list[tuple[F, tuple[F, ...]]], lam: F) -> F:
    """Optimize the ratio of expectations with noncausal access to all signals."""
    while True:
        charge = {d: lam*t for d, t in enumerate(cost) if t is not None}
        progress = time = ZERO
        for mass, seq in paths:
            d = max(charge, key=lambda k: seq[k] - charge[k])
            progress += mass * seq[d]
            time += mass * cost[d]
        assert progress >= lam*time
        if progress == lam*time:
            return lam
        lam = progress/time


def bakeoff() -> None:
    print("\n2. Synthetic prompt laws, tok/s.  Gain relative to the best positive fixed depth")
    print("profile  workload       d   fixed   myopic    min1  Bellman   gain    full path")
    for name, law in WORKLOADS.items():
        paths = full_paths(law)
        for label, cost in LEDGERS.items():
            rates = fixed(cost, law)
            d = max(rates, key=rates.get)
            lam, _, myopic = solve(cost, law)
            length, time = evaluate(cost, law, myopic)
            forced_l, forced_t = evaluate(cost, law, (None, *myopic[1:]))
            upper = clairvoyant(cost, paths, lam)
            assert upper >= lam >= max(length/time, forced_l/forced_t)
            assert all(lam > rate for rate in rates.values())
            if cost[0] is not None:
                assert lam >= ONE/cost[0]
            print(f"{label:8} {name:13} {d:2} {speed(rates[d]):7.2f} "
                  f"{speed(length/time):8.2f} {speed(forced_l/forced_t):7.2f} {speed(lam):8.2f} "
                  f"{pct(lam/rates[d]):+6.2f}% {speed(upper):10.2f}")
    witness = (row((1, 0), (1, 100)),) + (row((1, 100)),) * (D-1)
    for label in ("TP4-G", "TP2-79B"):
        cost = LEDGERS[label]
        # The causal tree issues one draft, extending to 15 on survival one.
        assert solve(cost, witness)[0] == 17/(cost[1]+cost[15])
        assert max(fixed(cost, witness).values()) < 17/(cost[1]+cost[15])


def issue(size: int, phase: int, policy: int | str) -> int:
    """Binary cue with threshold 1/2, available before or after paying."""
    if isinstance(policy, int):
        return policy
    assert policy in ("cue", "paid")
    for hop in range(D):
        confidence = int(phase + hop < size - 1)
        if confidence <= F(1, 2):
            return hop + int(policy == "paid")
    return D


def cycle(cost: Costs, lengths: tuple[int, ...], policy: int | str) -> tuple[F, F, F]:
    """Actual token advancement. A rejection consumes the branch as the bonus."""
    elapsed = accepted = drafts = locks = calls = tokens = 0
    for size in lengths:
        phase = 0
        while phase < size:
            remaining = size-1-phase
            d = issue(size, phase, policy)
            used = min(d, remaining)
            accepted += used
            drafts += d
            tokens += used + 1
            phase += used + 1
            elapsed += cost[d]
            calls += 1
            locks += phase == size
    assert tokens == sum(lengths)
    return tokens/elapsed, F(accepted, drafts), F(locks, calls)


def phase_tests() -> None:
    print("\n3. TP4-G phase simulation.  Lock = fraction of calls ending on a boundary")
    print("Pinned tuning measurements, distinct workload: Fixed5 108.43, Fixed6 86.01 tok/s")
    cost = LEDGERS["TP4-G"]
    # Minimize completion time over all segmentations, including short calls.
    completion = [ZERO]
    for size in range(1, D+2):
        completion.append(min(cost[d] + completion[max(0, size-d-1)] for d in Depths))
        for phase in range(size):
            # A transient can have zero drafts. No missing ROCm time is imputed.
            for policy in ("cue", "paid"):
                d = issue(size, phase, policy)
                assert phase + min(d, size-1-phase) + 1 == size
                assert d == min(D, size-1-phase + int(policy == "paid"))
    for lengths in ((6,), (4, 7), (4, 7, 11)):
        cue, use, lock = cycle(cost, lengths, "cue")
        paid, paid_use, paid_lock = cycle(cost, lengths, "paid")
        assert lock == use == paid_lock == 1
        assert cue == sum(lengths)/sum(completion[p] for p in lengths)
        assert paid_use == F(sum(lengths)-len(lengths), sum(lengths))
        times = {d: cycle(cost, lengths, d) for d in Depths}
        best = max(times, key=lambda k: times[k][0])
        assert all(times[d][0] == sum(lengths) /
                   (sum((p-1)//(d+1)+1 for p in lengths) * cost[d]) for d in Depths)
        assert all(cue >= times[d][0] for d in Depths)
        if len(lengths) > 1:
            assert all(cue > times[d][0] for d in Depths)
        else:
            assert best == 5 and cue == times[5][0] and times[6][2] == 1
        print(f"{str(lengths):11} cue {speed(cue):6.2f} use/lock 100/100%  "
              f"paid {speed(paid):6.2f} use {float(100*paid_use):5.1f}%  "
              f"fixed{best} {speed(times[best][0]):6.2f}  {pct(cue/times[best][0]):+.2f}%")
        print("  fixed 1..15:", " ".join(f"{speed(times[d][0]):.2f}" for d in Depths))
    # A soft branch can be accepted. Under Fixed6 a pass advances seven
    # tokens and a rejection advances 6-r. The stationary weights are a^r/Z.
    for a in (ZERO, F(1, 2), ONE):
        weights = tuple(a**r for r in range(6))
        mass = sum(weights)
        for r, w in enumerate(weights):
            assert w == a * weights[r-1] + ((1-a)*mass if r == 0 else 0)
        length = sum(w * (7*a + (1-a)*(6-r)) for r, w in enumerate(weights))/mass
        assert length == 6 + 6*a**6/mass
        print(f"  pass={float(a):.1f}  Fixed5 {speed(6/cost[5]):6.2f}, "
              f"Fixed6 {speed(length/cost[6]):6.2f}, "
              f"Fixed6 starts at 0: {float(100/mass):5.1f}%")


def shift(law: Law, bias: F) -> Law:
    return tuple(tuple((w, clip(p + bias)) for w, p in signal) for signal in law)


def progress_curve(law: Law) -> tuple[F, ...]:
    return tuple(accumulate(accumulate(map(mean, law), lambda a, b: a*b), initial=ONE))


def labels(signal: Row, reported: Row) -> list[F]:
    """Sample truth, then give the estimator only reported p and binary outcomes."""
    rng = Random(106)
    residuals = []
    atoms = [(p, estimate) for (w, p), (_, estimate) in zip(signal, reported, strict=True)
             for _ in range(int(w*10))]
    assert len(atoms) == 10
    for _ in range(64):
        residual = ZERO
        for _ in range(256):
            p, estimate = rng.choice(atoms)
            accepted = rng.randrange(p.denominator) < p.numerator
            residual += estimate - accepted
        residuals.append(residual/256)
    return residuals


def calibration() -> None:
    print("\n4. Common additive bias, exact rates and regret ceilings in tok/s")
    print("profile    bias    ideal   biased   loss    2Δ/Tmin   D(D+1)ε/Tmin corrected  retained")
    law = prefix_law(row((2, 15), (2, 68), (6, 85)), 6, 85)
    eta = F(1, 8)
    for label in ("TP4-S", "TP2-79B"):
        cost = LEDGERS[label]
        tmin = min(t for t in cost if t is not None)
        ideal, _, _ = solve(cost, law)
        for b in (0, -2, 2, -5, 5, -10, 10, -15, 15):
            bias, eps = F(b, 100), F(abs(b), 100)
            reported = shift(law, bias)
            _, tau, _ = solve(cost, reported)
            length, time = evaluate(cost, law, tau, reported)
            achieved = length / time
            # Same sign on every edge implies that full-depth progress
            # bounds every stopped tree's expected absolute perturbation.
            gaps = [abs(x-y) for x, y in zip(progress_curve(law), progress_curve(reported))]
            assert all(gap <= d*(d+1)*eps/2 for d, gap in enumerate(gaps))
            assert gaps == sorted(gaps)
            tight, worst = 2*gaps[-1]/tmin, D*(D+1)*eps/tmin
            assert 0 <= ideal - achieved <= tight <= worst
            correction = ZERO
            for delta in labels(law[0], reported[0]):
                correction = (1-eta)*correction + eta*delta
            adjusted = shift(reported, -round(correction, 4))
            _, updated, _ = solve(cost, adjusted)
            length, time = evaluate(cost, law, updated, adjusted)
            recovered = length/time
            assert F(99, 100) * ideal < recovered <= ideal
            print(f"{label:8} {b:+4}%  {speed(ideal):7.2f}  {speed(achieved):7.2f} "
                  f"{speed(ideal-achieved):6.2f}  {speed(tight):9.2f}  {speed(worst):11.2f} "
                  f"{speed(recovered):9.2f}  {float(100*recovered/ideal):8.4f}%")
        # An exact window ratio is unbiased here. Pathwise noise need not vanish.
        estimate = ZERO
        for k in range(1, 33):
            estimate += eta * (ideal-estimate)
            assert abs(estimate-ideal) == (1-eta)**k * ideal
        print(f"  EWMA on exact means: 32 steps, {float(100*estimate/ideal):.3f}% of target")


def small_trees(cost: Costs, law: Law, d: int = 0) -> list[tuple[F, F]]:
    """Independent enumeration of every binary policy tree through depth three."""
    if d == 3:
        return [(ZERO, cost[3])]
    outcomes = [] if cost[d] is None else [(ZERO, cost[d])]
    children = small_trees(cost, law, d+1)
    for branches in product(children, repeat=2):
        gain = sum(w*p*(1+g) for (w, p), (g, _) in zip(law[d], branches, strict=True))
        time = sum(w*t for (w, _), (_, t) in zip(law[d], branches, strict=True))
        outcomes.append((gain, time))
    return outcomes


def checks() -> None:
    law = prefix_law(row((7, 98), (3, 11)), 3, 0)
    for cost in LEDGERS.values():
        assert max((1+g)/t for g, t in small_trees(cost, law)) == solve(cost, law)[0]
    # Distinct local ratio maximizers can still have a common action at the
    # pooled rate. First-hop p = 1 or .5, next conditional p = 0 or .8.
    e = ((F(2), F(2)), (F(3, 2), F(19, 10)))
    t = (4, 5)
    assert e[0][0]/4 > e[0][1]/5 and e[1][0]/4 < e[1][1]/5
    pooled = (e[0][0] + e[1][0])/8
    assert max((e[0][i]+e[1][j])/(t[i]+t[j]) for i in range(2) for j in range(2)) == pooled
    # Lower Brier error alone need not improve a particular stopping decision.
    a, b = row((1, 20), (1, 80)), row((50, 47), (3, 100))
    assert mean(a) == mean(b) == F(1, 2)
    assert sum(w*p*(1-p) for w, p in a) < sum(w*p*(1-p) for w, p in b)
    assert max(p for _, p in a) < F(9, 10) < max(p for _, p in b)
    # E[L/T] differs from E[L]/E[T] when L=1 and T is uniform on {1,3}.
    assert (ONE + ONE/3)/2 != 2*ONE/(1+3)
    # A small independent pathwise telescoping check with mixed-sign errors.
    p = (F(9, 10), F(4, 5), F(3, 4)) * 5
    q = tuple(x + F((-1)**i, 20) for i, x in enumerate(p))
    for d in Depths:
        budget = sum(abs(x-y) for x, y in zip(p[:d], q[:d]))
        assert abs(prod(p[:d])-prod(q[:d])) <= budget <= F(d, 20)


def main() -> None:
    checks()
    threshold_tables()
    bakeoff()
    phase_tests()
    calibration()
    print("\nAll exact comparisons passed.")


if __name__ == "__main__":
    main()
