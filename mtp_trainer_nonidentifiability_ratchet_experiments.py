#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact, offline Track 104 checks. Source snapshot Llaminar/llaminar ff587b6073.

The embedded fixtures are projections of the saved v3 baseline results.
The experiments never read the scout checkout or infer an unobserved trace.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction as Q
from itertools import combinations_with_replacement
from math import comb
from typing import NamedTuple

# MTPDepthCostProfile.h:40-45,52-57. Microseconds per physical run.
GREEDY = (0, 33853, 38657, 44485, 50678, 54652, 59379, 64089, 72849,
          76018, 81652, 85536, 90843, 95966, 101074, 104359)
STOCHASTIC = (0, 34022, 38758, 44734, 50902, 54971, 59622, 64427, 73224,
              76427, 82064, 86158, 91538, 96474, 101630, 104715)
PROFILES = {"G": GREEDY, "S": STOCHASTIC}
DEPTHS = range(1, 16)

# MTPDepthPolicyGenerated.inc:78-97. Inclusive ppm cuts and absolute targets.
# Every row has max_zero=1 and min_full=0. A separate positive-delta guard applies.
REGIONS = {
    1: ((783216, 928315, 943008, 977099, 1000000), (5, 4, 7, 5)),
    2: ((702830, 856383, 925537, 979885, 1000000), (5, 4, 7, 5)),
    3: ((636015, 789118, 884930, 977273, 1000000), (5, 4, 7, 5)),
    4: ((540625, 742308, 830792, 947727, 1000000), (5, 4, 7, 5)),
    5: ((0, 621179, 780952, 926786, 1000000), (4, 5, 7, 5)),
}


class Trace(NamedTuple):
    law: str
    confirmations: int
    executed: str
    accepted: str
    emitted: str
    streak: str
    clipped_last: bool
    outcomes: tuple[int, int, int]  # probes, keeps, returns
    windows: tuple[tuple[int, ...], ...]


# Each decimal digit is one transaction from decisions.rows, in ordinal order.
# Expected windows are (A,F,new,old,recommended,R,transaction,Z). Constant R=4
# is expanded for Confirmation stochastic. Only the flagged last rows are clipped.
# Survival is the earlier immediate-probe policy. Confirmation requires three banks.
TRACES = {
    # MTPDepthTraceSurvivalRecorded.h:706 kGreedyTrainPythonExpected
    "Survival G": Trace(
        "G", 1,
        "55551111111122222222333322222222444444443333333344443333333355555555666",
        "51111111111122122120030022220212444434343333333002443233333355545555665",
        "63221222222233323322132123332232555554544444444213454434444466665666777",
        "00000000000000000000000000000000000000000000000000000000000000000000000",
        False, (8, 5, 2), (
            (8, 1, 1, 5, 1, 4, 4, 0),
            (4, 4, 1, 1, 1, 4, 8, 0),
            (4, 4, 2, 1, 2, 4, 12, 0),
            (7, 3, 2, 2, 2, 4, 16, 0),
            (5, 2, 3, 2, 3, 4, 20, 1),
            (3, 1, 2, 3, 2, 4, 24, 3),
            (13, 6, 4, 2, 4, 8, 32, 1),
            (16, 4, 4, 4, 4, 4, 36, 0),
            (14, 2, 3, 4, 3, 4, 40, 0),
            (12, 4, 3, 3, 3, 4, 44, 0),
            (9, 3, 4, 3, 4, 4, 48, 1),
            (10, 2, 3, 4, 3, 4, 52, 1),
            (23, 7, 5, 3, 5, 8, 60, 0),
            (19, 3, 5, 5, 5, 4, 64, 0),
            (20, 4, 6, 5, 6, 4, 68, 0),
        )),
    # MTPDepthTraceSurvivalRecorded.h:1314 kStochasticTrainPythonExpected
    "Survival S": Trace(
        "S", 1,
        "555566665555555577775555555533333333444444445555555566666",
        "355002065555301527535251132233331233444444305555555166663",
        "556213166666512547745453243334443334555555515666666367774",
        "000000000000000000000000000000000000000000000000000000000",
        True, (6, 4, 2), (
            (13, 2, 6, 5, 6, 4, 4, 1),
            (8, 1, 5, 6, 5, 4, 8, 2),
            (29, 5, 7, 5, 7, 8, 16, 1),
            (17, 1, 5, 7, 5, 4, 20, 0),
            (21, 2, 3, 5, 3, 8, 28, 0),
            (12, 4, 3, 3, 3, 4, 32, 0),
            (9, 2, 4, 3, 4, 4, 36, 0),
            (16, 4, 4, 4, 4, 4, 40, 0),
            (11, 2, 5, 4, 5, 4, 44, 1),
            (20, 4, 5, 5, 5, 4, 48, 0),
            (16, 3, 6, 5, 6, 4, 52, 0),
            (24, 4, 6, 6, 6, 4, 56, 0),
        )),
    # MTPDepthTraceConfirmationRecorded.h:628 kGreedyTrainPythonExpected
    "Confirmation G": Trace(
        "G", 3,
        "5555555555555555555555555555666655555555555555555555555555",
        "5111551511131304055022555554606655025203255555542255555552",
        "6322563532242415156233566666626766235414356666663356666663",
        "0001111111111111111111122220000000000001111111122221111111",
        True, (1, 0, 1), (
            (8, 1, 5, 5, 1, 4, 4, 0),
            (16, 3, 5, 5, 6, 4, 8, 0),
            (6, 0, 5, 5, 1, 4, 12, 0),
            (8, 0, 5, 5, 3, 4, 16, 1),
            (10, 2, 5, 5, 6, 4, 20, 2),
            (14, 2, 5, 5, 6, 4, 24, 0),
            (19, 3, 6, 5, 6, 4, 28, 0),
            (18, 3, 5, 6, 5, 4, 32, 1),
            (22, 3, 5, 5, 6, 8, 40, 2),
            (17, 3, 5, 5, 7, 4, 44, 0),
            (19, 3, 5, 5, 7, 4, 48, 0),
            (14, 2, 5, 5, 6, 4, 52, 0),
            (20, 4, 5, 5, 7, 4, 56, 0),
        )),
    # MTPDepthTraceConfirmationRecorded.h:1230 kStochasticTrainPythonExpected
    "Confirmation S": Trace(
        "S", 3,
        "55555555555555555555555555555555555555555555666666666666",
        "35500205555242015255515501132251352551555530666666366661",
        "55621315666453125456635622243353454563566651677777567772",
        "00011111111111111111111222211111111111122220000000011111",
        True, (1, 1, 0), (
            (13, 2, 5, 5, 6, 4, 4, 1),
            (7, 1, 5, 5, 2, 4, 8, 2),
            (17, 3, 5, 5, 6, 4, 12, 0),
            (7, 0, 5, 5, 2, 4, 16, 1),
            (17, 3, 5, 5, 6, 4, 20, 0),
            (16, 3, 5, 5, 6, 4, 24, 0),
            (5, 0, 5, 5, 2, 4, 28, 1),
            (10, 1, 5, 5, 3, 4, 32, 0),
            (15, 2, 5, 5, 6, 4, 36, 0),
            (16, 3, 5, 5, 6, 4, 40, 0),
            (13, 2, 6, 5, 6, 4, 44, 1),
            (24, 4, 6, 6, 6, 4, 48, 0),
            (21, 3, 6, 6, 7, 4, 52, 0),
        )),
}


def first_match(d, ppm, full=True):
    cuts, targets = REGIONS[d]
    for lo, hi, target in zip(cuts, cuts[1:], targets):
        if lo <= ppm <= hi and (target <= d or full):
            return target
    return None


def rates(cost, t, p):
    """Two atoms at 0 and t. Values in verified tokens per second."""
    return {j: (1 + min(j, t) * p) * Q(1_000_000, cost[j]) for j in DEPTHS}


def collision(cost, d):
    m = max(1, d // 2)
    p = Q(m, d) if d > 1 else Q(123, 133)
    q = Q(1) if d > 1 else p
    assert p == q * min(m, d) / d
    x, y = rates(cost, 15, p), rates(cost, m, q)
    assert max(x, key=x.get) == 15 and max(y, key=y.get) == m
    dx = min(x[15] - x[j] for j in DEPTHS if j != 15)
    dy = min(y[m] - y[j] for j in DEPTHS if j != m)
    losses = {j: (x[15] - x[j] + y[m] - y[j]) / 2 for j in DEPTHS}
    best = min(losses, key=losses.get)
    floor = min(dx, dy) / 2
    assert 0 < floor <= losses[best]
    # Every mixture is a convex combination of these same fifteen losses.
    assert losses[best] == (max(x.values()) + max(y.values())
                            - max(x[j] + y[j] for j in DEPTHS)) / 2
    return p, m, best, losses[best], floor


def trainer():
    # QFN_MTP_DEPTH_RETRAINING_20261027.md:70-81,125-136.
    sets = ({5, 6, 7}, {4, 5, 6}, {3, 4})
    physical = (Q(369, 399),) * 3
    eligible = (Q(123, 133), Q(123, 133), Q(123, 132))
    assert len(set(physical)) == 1 and not set.intersection(*sets)
    assert physical[0] == eligible[0] == eligible[1] < eligible[2]
    assert sets[0] & sets[1] == {5, 6}
    print("1  Scalar collisions | builtin, Python, telemetry")
    print("physical 369/399 x3, empty target intersection | eligible 123/133, 123/133, 123/132")
    for d, (cuts, targets) in REGIONS.items():
        assert all(a < b for a, b in zip(cuts, cuts[1:]))
        assert first_match(d, cuts[0] - 1) is None
        assert first_match(d, cuts[0]) == targets[0]
        assert tuple(first_match(d, x) for x in cuts[1:]) == targets
        assert tuple(first_match(d, x + 1) for x in cuts[:-1]) == targets
        assert targets == ((5, 4, 7, 5) if d < 5 else (4, 5, 7, 5))
    assert first_match(1, 928315, False) is None
    print("ordered targets d1..4: 5 4 7 5 | d5: 4 5 7 5 | all 20 intervals checked")
    for cost in PROFILES.values():
        assert all(cost[j] > cost[j-1] for j in DEPTHS)
        assert [(d, k) for d in DEPTHS for k in DEPTHS if d < k
                and (k+1)*cost[d] <= (d+1)*cost[k]] == [(7, 8)]
        for t in DEPTHS:
            v = rates(cost, t, Q(123, 133))
            assert max(v, key=v.get) == (7 if t == 8 else t)
    print(" d    alpha optima    G best  regret    floor    S best  regret    floor  (tok/s)")
    for d in DEPTHS:
        rows = [collision(cost, d) for cost in PROFILES.values()]
        p, m = rows[0][:2]
        print(f"{d:2} {str(p):>8} 15/{m:<2}  " + "  ".join(
            f"{j:6} {float(loss):8.4f} {float(floor):8.4f}" for _, _, j, loss, floor in rows))


class Window(NamedTuple):
    d: int
    r: int
    a: int
    z: int
    f: int

    def valid(self):
        d, r, a, z, f = self
        n, s = r - z - f, a - d*f
        return (1 <= d <= 15 and 1 <= r < 2**32 and z >= 0 and f >= 0 and n >= 0
                and n <= s <= (d-1)*n)


def _score(e, k, old, new):
    """Validated MTPSurvivalScoreInterval.h:164-197. Return progress, including R."""
    d, r, a, z, f = e
    inc = r + a
    low = high = inc
    if k > d:
        high += (k-d)*f
    elif k < d:
        n, s = r-z-f, a-d*f
        if d == 2:
            low = high = r + f + n
        else:
            q, rem = divmod(s-n, d-2)
            low = r + k*f + n + q*(k-1) + min(rem, k-1)
            high = r + k*f + min(s, k*n)
    else:
        return "Incumbent", low, high
    if high * old <= inc * new:
        return "Dominated", low, high
    if low * old > inc * new:
        return "Supported", low, high
    return "Unresolved", low, high


def evaluateMTPPrefixSurvivalScore(e, k, old, new, eligible=True):
    """Integer score adapter. Reject out-of-contract inputs before comparison."""
    if not eligible or not e.valid() or k not in DEPTHS:
        raise ValueError("invalid scope, window or depth")
    if not (0 < old < 2**32 and 0 < new < 2**32) or (k == e.d and old != new):
        raise ValueError("invalid cost")
    return _score(e, k, old, new)


def tie_key(d, k, cost):
    return abs(k-d), cost[k], k


class Proposal(NamedTuple):
    kind: str
    target: int
    low: int
    high: int


def selectMTPSurvivalDepthProposal(e, cost, minimum=1, maximum=15, rejected=None, audit=None):
    """MTPSurvivalDepthSelector.h:106-197. A rejected sample is (depth,R,V)."""
    d, r, a, _, f = e
    if not (1 <= minimum <= d <= maximum <= 15 and e.valid()):
        raise ValueError("invalid bounds or evidence")
    if len(cost) <= maximum or any(not 0 < c < 2**32 for c in cost[minimum:maximum+1]):
        raise ValueError("missing or invalid cost")
    blocked = None
    if rejected is not None:
        j, n, v = rejected
        if not (minimum <= j <= maximum and j != d and 0 < n < 2**32 and n <= v <= (j+1)*n):
            raise ValueError("invalid rejected reference")
        if (r+a)*n*cost[j] >= v*r*cost[d]:
            blocked = j
    best = Proposal("Hold", d, r+a, r+a)
    unresolved = []
    for k in range(minimum, maximum+1):
        if k == d or k == blocked:
            continue
        kind, low, high = _score(e, k, cost[d], cost[k])
        if audit is not None:
            assert low <= high
            if k > d:
                audit["up"] += 1
                audit["up_supported"] += kind == "Supported"
                assert low == r+a and high == r+a+(k-d)*f and kind != "Supported"
            if k == d-1:
                assert low == high == r+a-f and kind != "Unresolved"
        j = best.target
        if kind == "Supported":
            diff = low*cost[j] - best.low*cost[k]
            if (best.kind != "SupportedProbe" or diff > 0 or
                    (diff == 0 and tie_key(d, k, cost) < tie_key(d, j, cost))):
                best = Proposal("SupportedProbe", k, low, high)
        elif kind == "Unresolved":
            unresolved.append(k)
            if best.kind == "Hold" or (
                best.kind == "UnresolvedProbe" and tie_key(d, k, cost) < tie_key(d, j, cost)
            ):
                best = Proposal("UnresolvedProbe", k, low, high)
    if audit is not None:
        audit["states"] += 1
        audit[best.kind] += 1
        if best.kind == "UnresolvedProbe":
            j = best.target
            assert j == min(unresolved, key=lambda k: tie_key(d, k, cost))
            if d-1 in unresolved and d+1 in unresolved:
                audit["adjacent"] += 1
            if 2*d-j in unresolved:
                assert j <= d-2
                audit["ties"] += 1
                audit[f"distance{d-j}"] += 1
                alt = 2*d-j
                if _score(e, alt, cost[d], cost[alt])[2]*cost[j] > best.high*cost[alt]:
                    audit["higher_upside"] += 1
    return best


def windows():
    """Every realizable count tuple with 1..16 runs, once, without histogram weights."""
    for d in DEPTHS:
        for r in range(1, 17):
            for z in range(r+1):
                for f in range(r-z+1):
                    n = r-z-f
                    for s in range(n, (d-1)*n+1):
                        yield Window(d, r, d*f+s, z, f)


def check_extrema():
    # Independent brute force on small histograms, including the d=2 branch.
    for d in range(1, 8):
        for r in range(1, 6):
            values = {}
            for xs in combinations_with_replacement(range(d+1), r):
                e = Window(d, r, sum(xs), xs.count(0), xs.count(d))
                for k in range(1, d+1):
                    values.setdefault((e, k), set()).add(r + sum(min(x, k) for x in xs))
            for (e, k), progress in values.items():
                _, low, high = evaluateMTPPrefixSurvivalScore(e, k, GREEDY[d], GREEDY[k])
                assert (low, high) == (min(progress), max(progress))


def sweep():
    print("\n2  Exact selector | unique count tuples, 1..16 runs, all 15 actions, no veto")
    print("law  states   upward checks  up supported  unresolved  +/-1 ties  farther ties  up better")
    check_extrema()
    for law, cost in PROFILES.items():
        counts = Counter()
        for e in windows():
            selectMTPSurvivalDepthProposal(e, cost, audit=counts)
        assert counts["states"] == 366420 and counts["adjacent"] == 0
        assert counts["ties"] > 0 and counts["up"] > 100_000
        u = counts["UnresolvedProbe"]
        print(f"{law}   {counts['states']:7} {counts['up']:14} {counts['up_supported']:13} "
              f"{u:11} {counts['adjacent']:10}"
              f" {counts['ties']:13} {counts['higher_upside']:10}")
        print(f"    adjacent wins 0/{u}, farther downward ties {counts['ties']}/{u}"
              f" ({counts['ties']/u:.3%} of unresolved proposals)")
        e = Window(9, 5, 36, 0, 3)
        assert selectMTPSurvivalDepthProposal(e, cost) == Proposal("UnresolvedProbe", 7, 34, 35)
        assert evaluateMTPPrefixSurvivalScore(e, 11, cost[9], cost[11]) == ("Unresolved", 41, 47)
        assert 35*cost[11] < 47*cost[7]
        full = [selectMTPSurvivalDepthProposal(Window(d, 4, 4*d, 0, 4), cost) for d in DEPTHS]
        assert [p.target for p in full] == [2, 3, 4, 5, 6, 7, 9, 7, 10, 11, 12, 13, 14, 15, 15]
        assert all(p.kind == ("Hold" if d == 15 else "SupportedProbe" if d == 8
                              else "UnresolvedProbe") for d, p in enumerate(full, 1))
        assert selectMTPSurvivalDepthProposal(Window(3, 4, 12, 0, 4), cost,
                                               rejected=(4, 4, 4)).target == 5
        assert selectMTPSurvivalDepthProposal(Window(3, 4, 12, 0, 4), cost,
                                               rejected=(4, 4, 20)).target == 4
    assert selectMTPSurvivalDepthProposal(Window(9, 4, 27, 0, 2), GREEDY).target == 7
    print("all-full, no veto: 1→2→3→4→5→6→7→9, 8→7, 9→10→…→15; 15 holds")



class Controller:
    """Measured path only. Fresh startups have complete cooldown credit."""

    def __init__(self, cost, confirmations, initial=5, maximum=15):
        self.cost, self.required, self.depth, self.maximum = cost, confirmations, initial, maximum
        self.age, self.tx, self.tokens = 8, 0, 0
        self.r = self.a = self.z = self.f = self.streak = 0
        self.target = initial
        self.pending = self.rejected = None
        self.events = []
        self.rows = []

    def observe(self, accepted, emitted, clipped=False):
        d = self.depth
        assert 0 <= accepted <= d and 1 <= emitted <= d+1
        self.tx += 1
        self.tokens += emitted
        if clipped:
            return
        self.age += 1
        self.r += 1
        self.a += accepted
        self.z += accepted == 0
        self.f += accepted == d
        if self.r < 4:
            return
        v = self.r + self.a  # verified progress, separate from emitted Y
        if self.pending is not None:
            old, runs, verified = self.pending
            self.pending = None
            if v*runs*self.cost[old] > verified*self.r*self.cost[d]:
                action = "keep"
            else:
                action = "return"
                self.depth = old
                self.rejected = d, self.r, v
            recommended = self.depth
        else:
            # At the default w=8, a full 16-run bank is always cooldown-eligible.
            if self.age < 8:
                return
            e = Window(d, self.r, self.a, self.z, self.f)
            choice = selectMTPSurvivalDepthProposal(e, self.cost, 1, self.maximum, self.rejected)
            recommended = choice.target
            if recommended == d:
                if self.r < 16:
                    return
                action = "hold"
            else:
                self.streak = self.streak + 1 if recommended == self.target else 1
                self.target = recommended
                action = "await"
                if self.streak == self.required:
                    action = "probe"
                    self.depth = recommended
                    self.pending = d, self.r, v
                    self.rejected = None
        if action != "await":
            self.target, self.streak = self.depth, 0
        if d != self.depth:
            self.age = 0
        self.rows.append((self.a, self.f, self.depth, d, recommended, self.r, self.tx, self.z))
        self.events.append((self.tx, self.tokens, action, self.depth))
        self.r = self.a = self.z = self.f = 0


def replay():
    print("\nbaseline          tx  windows  probes/keeps/returns  depth changes at tx")
    for name, t in TRACES.items():
        ctrl = Controller(PROFILES[t.law], t.confirmations)
        columns = (t.executed, t.accepted, t.emitted, t.streak)
        transactions = zip(*(map(int, s) for s in columns), strict=True)
        for i, (d, a, y, streak) in enumerate(transactions, 1):
            assert ctrl.depth == d, (name, i, ctrl.depth, d)
            ctrl.observe(a, y, t.clipped_last and i == len(t.executed))
            assert ctrl.streak == streak, (name, i, ctrl.streak, streak)
        assert tuple(ctrl.rows) == t.windows, (name, ctrl.rows)
        actions = Counter(event[2] for event in ctrl.events)
        assert (actions["probe"], actions["keep"], actions["return"]) == t.outcomes
        assert ctrl.tokens == 256
        changes = " ".join(f"{tx}→{new}" for _, _, new, old, _, _, tx, _ in ctrl.rows if new != old)
        print(f"{name:16} {ctrl.tx:3} {len(ctrl.rows):8} {str(t.outcomes):>18}    {changes}")
        if name == "Survival S":
            tail = [(tx, d, new, f, act) for (_, f, new, d, _, _, tx, _), (_, _, act, _)
                    in zip(ctrl.rows, ctrl.events, strict=True) if tx >= 32]
            assert tail == [(32, 3, 3, 4, "keep"), (36, 3, 4, 2, "probe"),
                            (40, 4, 4, 4, "keep"), (44, 4, 5, 2, "probe"),
                            (48, 5, 5, 4, "keep"), (52, 5, 6, 3, "probe"),
                            (56, 6, 6, 4, "keep")]
    print("Survival S: probes at 36/44/52 have F=2/2/3; keeps at 32/40/48/56 have F=4")


def climb(confirmations):
    # Isolate recovery, with d=2 at fresh startup and a cap of 5. No publication debt.
    ctrl = Controller(GREEDY, confirmations, initial=2, maximum=5)
    elapsed = 0
    while ctrl.tokens < 256:
        d = ctrl.depth
        y = min(256-ctrl.tokens, d+1)
        elapsed += GREEDY[d]  # price the final partial run at its requested depth
        ctrl.observe(y-1, y, y < d+1)
    starts = [(tx, y) for tx, y, a, _ in ctrl.events if a == "probe"]
    keeps = [(tx, y) for tx, y, a, _ in ctrl.events if a == "keep"]
    assert [d for _, _, a, d in ctrl.events if a == "keep"] == [3, 4, 5]
    assert [tx for tx, _ in keeps] == [i*(confirmations+1)*4 for i in (1, 2, 3)]
    if confirmations == 3:
        assert starts == [(12, 36), (28, 100), (44, 180)]
        assert keeps == [(16, 52), (32, 120), (48, 204)]
    return starts[-1], keeps[-1], ctrl.tx, elapsed


def binomial(n, p):
    return [(j, comb(n, j) * p**j * (1-p)**(n-j)) for j in range(n+1)]


def false_verdict(q, drift):
    """Exact conditional error over disjoint independent four-run banks.

    L=1 on a hard run, otherwise 5 or 6. An easy run has probability p in
    the reference and p+drift in the trial. Conditional on easy, P(L=6)=q.
    Condition on the final reference actually proposing 6. Earlier matching
    windows are independent and do not change this conditional distribution.
    """
    p = Q(7, 10)
    inferior = (2 + (4+q)*p)*GREEDY[5] < (2+4*p)*GREEDY[6]
    assert inferior == (q == Q(2, 5))
    # Each error is relative to a same-reference-phase comparison of the two means.
    total = kept = Q(0)
    for f, mass in binomial(4, p):
        e = Window(5, 4, 4+4*f, 0, f)
        proposed = selectMTPSurvivalDepthProposal(e, GREEDY).target == 6
        assert proposed == (f >= 2)
        if not proposed:
            continue
        for easy, trial_mass in binomial(4, p+drift):
            for full, extra_mass in binomial(easy, q):
                weight = mass * trial_mass * extra_mass
                total += weight
                if (8 + 4*easy + full)*GREEDY[5] > (8 + 4*f)*GREEDY[6]:
                    kept += weight
    assert 0 < kept < total == Q(9163, 10000)
    return (kept if inferior else total-kept) / total


def gate():
    print("\n3  Synthetic full recovery, 256 tokens | depth 2 startup, cap 5, greedy costs")
    print(" K   enter 5    keep 5     tx    time us    tok/s  vs fixed5   (events tx/tokens)")
    baseline = 43*GREEDY[5]
    print(f"fixed                      43 {baseline:10} {255e6/baseline:8.3f}")
    runs = []
    for k in (1, 3):
        start, keep, tx, us = climb(k)
        print(f"{k:2}  {start[0]:3}/{start[1]:3}   {keep[0]:3}/{keep[1]:3}    {tx:3} {us:10} "
              f"{255e6/us:8.3f}  {baseline/us-1:+.2%}")
        runs.append(us)
    assert baseline < runs[0] < runs[1]
    print("measured builtin (separate): 208/256 to reach 5, refreshed 76.80 vs 89.26 (-13.96%)")
    # Independent equal-variance window noise, with window variance normalized to one.
    pooled = sum(Q(1, 3)**2 for _ in range(3))
    assert 1/pooled == 3 and 2/(1+pooled) == Q(3, 2)
    print("variance ratios: reference 3x, trial-minus-reference 3/2x")
    print("easy probability shift   false keep   false return     exact conditional probabilities")
    errors = []
    for drift in (Q(-3, 20), Q(0), Q(3, 20)):
        fk, fr = (false_verdict(q, drift) for q in (Q(2, 5), Q(4, 5)))
        print(f"{float(drift):+20.2f}   {float(fk):10.4%}   {float(fr):12.4%}     {fk}  {fr}")
        errors.append((fk, fr))
    assert errors[0][0] < errors[1][0] < errors[2][0]
    assert errors[0][1] > errors[1][1] > errors[2][1]



def orbit(horizon, d):
    path, r = [], 0
    while r not in path:
        path.append(r)
        r = (r + 1 + min(horizon[r], d)) % len(horizon)
    assert r == 0  # All constructed paths start on their cycles.
    return tuple(path)


def per_run(horizon, d, phases):
    return 1 + Q(sum(min(horizon[r], d) for r in phases), len(phases))


def compare(horizon, d, k):
    x, y = orbit(horizon, d), orbit(horizon, k)
    old, same, actual = (per_run(horizon, depth, phases)
                         for depth, phases in ((d, x), (k, x), (k, y)))
    price = Q(GREEDY[d], GREEDY[k])
    forecast, realized = same/old*price - 1, actual/old*price - 1
    lo, hi = sorted((d, k))
    assert all(min(v, lo) <= min(v, hi) for v in horizon)
    assert forecast > 0 > realized and actual < old
    print(f"{len(horizon):4}  {d}→{k} {len(x):4}/{len(y):<4} {str(old):>6} {str(same):>7} "
          f"{str(actual):>7}  {float(forecast):+9.3%} {float(realized):+9.3%}")
    return forecast, realized


def repetition_256():
    """A constructive fit to the reported work totals, without observed phase labels."""
    horizon = [0]*256
    # Fixed5 path has 42 six-token strides and one four-token stride.
    for i in range(0, 252, 6):
        horizon[i] = 6  # maximize the unobserved tail at full depth-five starts
    horizon[252] = 3
    # Fixed6 shares only compatible starts with Fixed5.
    strides = [7, 4, 5, 5, 5, 5, 5]*6 + [7, 5, 7, 4, 4, 4, 4, 5]
    pos = 0
    for stride in strides:
        if pos % 6 == 0:
            assert stride == 7
        horizon[pos] = stride-1
        pos += stride
    assert pos == len(horizon)
    return horizon


def truncation_493():
    """Synthetic sign reversal calibrated to both rounded long-Python contrasts."""
    horizon = [0]*493
    # Fifteen 20-token blocks. Depth 4 always strides 5. Depth 3 takes
    # six runs in eleven blocks and five runs in four blocks.
    for start in range(0, 300, 20):
        for i in (0, 5, 10, 15):
            horizon[start+i] = 4
        for i in (4, 8, 12, 16):
            horizon[start+i] = 3
        if start < 220:
            horizon[start+16] = 2  # then a one-token stride at offset 19
    pos = 300
    for stride in [4]*37 + [3]*15:
        horizon[pos] = stride-1
        pos += stride
    assert pos == len(horizon)
    return horizon


def frontier():
    print("\n4  Deterministic phase cycles, frozen greedy prices | progress includes one")
    print("   P  move  cycle tx    old    same  actual   forecast  realized")
    repetition = (6, 0, 0, 6, 6, 6)
    branching = (0, 0, 2, 2, 4, 4)
    assert orbit(repetition, 5) == (0,) and orbit(repetition, 6) == tuple(range(6))
    assert orbit(branching, 4) == (0, 1, 2, 5, 4, 3)
    assert orbit(branching, 3) == (0, 1, 2, 5, 3)
    compare(repetition, 5, 6)
    compare(branching, 4, 3)
    fitted = repetition_256()
    compare(fitted, 5, 6)
    forecast, actual = compare(truncation_493(), 4, 3)
    assert round(100*forecast, 3) == Q(57, 1000) and round(100*actual, 2) == Q(-754, 100)
    # QFN_MTP_TP4_TUNING.md:17-19,120-128. Verify the reported work and
    # distinguish frozen price predictions from the two historical medians.
    observed = {5: (215, 213, 43, Q("108.43")), 6: (300, 206, 50, Q("86.01"))}
    print("depth   drafts accepted tx   profile tok/s  historical tok/s")
    for d, (drafts, accepted, runs, measured) in observed.items():
        phases = orbit(fitted, d)
        assert (len(phases), d*len(phases)) == (runs, drafts)
        assert sum(min(fitted[i], d) for i in phases) == accepted == 256-runs
        predicted = Q(255_000_000, runs*GREEDY[d])
        assert abs(predicted/measured - 1) < Q(1, 100)
        print(f"{d:5} {drafts:8} {accepted:8} {runs:2} {float(predicted):15.2f} {float(measured):17.2f}")
    ratio = observed[6][-1] / observed[5][-1] - 1
    assert round(100*ratio, 1) == Q(-207, 10)
    print(f"historical change {float(ratio):+.1%} | fitted orbits are synthetic examples")


def main():
    trainer()
    sweep()
    replay()
    gate()
    frontier()


if __name__ == "__main__":
    main()
