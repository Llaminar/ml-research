#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under Apache 2.0 license as described in the file LICENSE.
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/Llaminar/ml-research
"""Track 102. Exact work functions and simulated, calibrated placement experiments."""

from __future__ import annotations

import json
import math
import random
import statistics
from bisect import bisect_left
from itertools import accumulate, product
from pathlib import Path
from typing import NamedTuple

DOCS = Path(__file__).resolve().parent / "docs"
SEED = 30102
WINDOW = 16
HORIZON = 256
TRACES = 24
DRAWS = 8192
# ff587b6073 EXPERT_OVERLAY_TIER_MIGRATION_DESIGN.md, CPU NodeTP pair wave.
TRANSFER_NS = 17_091_000
INTERFERENCE_NS = 5_168_000
PRICE = TRANSFER_NS + INTERFERENCE_NS
PROJECTED_NS = 2_603_981_000
PROJECTED_TOKENS = 65_536
GAMMA = 63 / 64
LAG = 1
DELTA = 0.10
Z = math.sqrt((1 - DELTA) / DELTA)
Cost = tuple[int, int]
Trace = list[Cost]


class Result(NamedTuple):
    ns: int | float
    moves: int | float


def offline(trace: Trace, price: int) -> Result:
    """Exact integral DP. Resolve ties by fewer moves, including pre-positioning."""
    a, b = Result(0, 0), Result(price, 1)
    for ca, cb in trace:
        x, y = Result(a.ns + ca, a.moves), Result(b.ns + cb, b.moves)
        a = min(x, Result(y.ns + price, y.moves + 1))
        b = min(y, Result(x.ns + price, x.moves + 1))
    return min(a, b)


def credit(trace: Trace, price: int, *, reset: bool = False,
           timing: str = "divisible") -> Result:
    """Signed WFA or reflected reset credit. The trace is processed online."""
    assert timing in ("divisible", "revealed", "post")
    side = paid = moves = q = 0
    d = -price
    for row in trace:
        here, there = row[side], row[1 - side]
        if reset:
            gap = price - q
            q = max(0, q + here - there)
            move = q >= price
        else:
            gap = price + d if side else price - d
            d = max(-price, min(price, d + row[0] - row[1]))
            move = d == (-price if side else price)
        if not move:
            paid += here
            continue
        assert 0 <= gap <= here - there
        # Constant rates pay the cheaper service plus exactly the outstanding gap.
        service = {"divisible": there + gap, "revealed": there, "post": here}
        paid += price + service[timing]
        moves += 1
        side ^= 1
        q = 0
    return Result(paid, moves)


class Calibration(NamedTuple):
    hot: tuple[float, float]
    cold: tuple[float, float]
    turnover: float
    locality: tuple[float, ...]
    unit: int
    prior_variance: float


def calibration() -> Calibration:
    """Convert archived mass fractions into single-pair activation probabilities."""
    held = json.loads((DOCS / "qfn_batch20_outofsample_validation.json").read_text())
    live = json.loads((DOCS / "qfn_live_numerical_profile_q4kxl.json").read_text())
    row = held["track63b_cross_prompt_residency_and_rescues"]["by_C"]["50"]
    router = live["package_b_moe_router_experts_lmhead"]["router_decode"]
    top = live["architecture"]["moe_top_k"]
    assert top == 10 and live["architecture"]["moe_routed_experts"] == 512
    assert row["jacc_p5pf_hopf"] == 0.059 and row["jacc_p5dec_hodec"] == 0.131
    j = row["jacc_p5pf_hopf"]
    turnover = (1 - j) / (1 + j)
    hot = (row["insample_p5_dec"] * top / row["C"],
           row["insample_ho_dec"] * top / row["C"])
    cold = (row["oos_u_hodec_to_p5dec"]["hit_rate"] * top / row["C"],
            row["oos_u_p5dec_to_hodec"]["hit_rate"] * top / row["C"])
    # Inverse layer spread, normalized to preserve the mean activation rate.
    inv = [1 / layer["windows"][str(WINDOW)]["mean"] for layer in router["per_layer"]]
    assert len(inv) == live["architecture"]["n_layers"] == 48
    mean_inv = statistics.mean(inv)
    locality = tuple(v / mean_inv for v in inv)
    unit = round(PROJECTED_NS / PROJECTED_TOKENS / (hot[1] - cold[1]))
    prior = WINDOW * unit**2 * sum(p * (1 - p) for p in (hot[1], cold[1]))
    return Calibration(hot, cold, turnover, locality, unit, prior)


REGIMES = ("steady", "burst", "ping-pong", "shift")


def workload(rng: random.Random, cal: Calibration, regime: str, rep: int
             ) -> tuple[Trace, Trace]:
    """Return excess service in ns and the associated pair's per-window hits."""
    if regime == "steady":
        domains = [1] * 125
    elif regime == "burst":
        domains = [1] * (1 + rep % 4)
    elif regime == "ping-pong":
        domains = [1 - (i // 10) % 2 for i in range(120)]
    else:
        assert regime == "shift"
        domains = [0] * 48 + [1] * 112
    hits, costs = [], []
    for domain in domains:
        scale = rng.choice(cal.locality)
        hot, cold = cal.hot[domain], cal.cold[domain]
        if regime in ("burst", "ping-pong"):
            hot *= 3  # Stress a selected high-frequency expert.
        if regime == "shift" and domain:
            hot = cold + cal.turnover * (hot - cold)
        pa, pb = (cold, hot) if domain else (hot, cold)
        assert 0 <= min(pa, pb) and max(pa, pb) * scale <= 1
        a = sum(rng.random() < pa * scale for _ in range(WINDOW))
        b = sum(rng.random() < pb * scale for _ in range(WINDOW))
        hits.append((a, b))
        # Remove service common to both placements. A misses excess B hits.
        costs.append((max(0, b - a) * cal.unit, max(0, a - b) * cal.unit))
    return costs, hits


def legacy(trace: Trace, hits: Trace, price: int) -> Result:
    """Approximate the pair-level gates after each completed histogram."""
    seen = [0, 0]
    score = [0, 0]
    side = moves = paid = 0
    last = -3
    for wave, (cost, count) in enumerate(zip(trace, hits, strict=True)):
        paid += cost[side]
        for s in (0, 1):
            if wave and wave % 4 == 0:
                seen[s] >>= 1
            seen[s] = min(3, seen[s] + int(count[s] > 0))
            score[s] = (3 * score[s] + 256 * count[s]) // 4
        other = 1 - side
        gain = max(0, cost[side] - cost[other])
        if (wave - last > 2 and count[other] >= 2 and seen[other] >= 2
                and score[other] > score[side]
                and score[other] * 1000 >= score[side] * 1250
                and gain * HORIZON // WINDOW > price):
            side = other
            last = wave
            paid += price
            moves += 1
    return Result(paid, moves)


def exponential(trace: Trace, price: int, rng: random.Random,
                *, post: bool = False) -> Result:
    """Monte Carlo for one irrevocable purchase on positive rent.

    Prefix sums and binary search batch the simulation of first crossings.
    No threshold depends on the trace or its terminal time.
    """
    rents = list(accumulate(max(0, a - b) for a, b in trace))
    a_sum = list(accumulate((a for a, _ in trace), initial=0))
    b_sum = list(accumulate((b for _, b in trace), initial=0))
    paid = 0.0
    moves = 0
    for _ in range(DRAWS):
        threshold = price * math.log1p(rng.random() * math.expm1(1))
        i = bisect_left(rents, threshold)
        if i == len(trace):
            paid += a_sum[-1]
            continue
        moves += 1
        if post:
            paid += a_sum[i+1] + price + b_sum[-1] - b_sum[i+1]
        else:
            gap = threshold - (rents[i-1] if i else 0)
            paid += a_sum[i] + price + b_sum[-1] - b_sum[i] + gap
    return Result(paid / DRAWS, moves / DRAWS)


def bellman(trace: Trace, price: int, prior_variance: float) -> Result:
    """Re-estimate the current advantage after service, with a one-window lag."""
    history: list[int] = []
    paid = moves = side = 0
    for cost in trace:
        paid += cost[side]
        history.append(cost[side] - cost[1 - side])
        history = history[-16:]
        n = len(history)
        mean = sum(history) / n
        # Two prior degrees of freedom stabilize the first windows.
        variance = (sum((x - mean)**2 for x in history) + 2 * prior_variance) / (n + 1)
        lower = max(0.0, mean - Z * math.sqrt(variance / n))
        if GAMMA**LAG * lower > (1 - GAMMA) * price:
            paid += price
            side ^= 1
            moves += 1
            history.clear()
    return Result(paid, moves)


def brute_force(trace: Trace, price: int) -> Result:
    """Independent trajectory enumeration for tiny cases."""
    def score(path: tuple[int, ...]) -> Result:
        steps = sum(a != b for a, b in zip((0,) + path, path))
        return Result(price * steps + sum(row[s] for row, s in zip(trace, path)), steps)

    return min(score(path) for path in product((0, 1), repeat=len(trace)))


def extrapolate(gains: list[int], price: int) -> int:
    """Isolate the strict single-window gate, charging the observed window."""
    paid = 0
    for g in gains:
        paid += g
        if g * HORIZON // WINDOW > price:
            return paid + price
    return paid


def verify_trace(trace: Trace, price: int) -> Result:
    opt = offline(trace, price)
    for timing in ("revealed", "divisible"):
        wfa = credit(trace, price, timing=timing)
        naive = credit(trace, price, reset=True, timing=timing)
        assert opt.ns <= wfa.ns <= 3 * opt.ns, (trace, wfa, opt)
        assert opt.ns <= naive.ns <= 4 * opt.ns, (trace, naive, opt)
    post = credit(trace, price, timing="post")
    cap = max((abs(a - b) for a, b in trace), default=0)
    assert post.ns <= 3 * opt.ns + post.moves * cap
    return opt


def verify() -> None:
    alphabet = [(0, 0), (1, 0), (0, 2), (3, 0), (0, 3), (6, 1), (0, 7), (4, 4)]
    checked = 0
    for n in range(5):
        for rows in product(alphabet, repeat=n):
            trace = list(rows)
            assert verify_trace(trace, 3) == brute_force(trace, 3)
            checked += 1
    rng = random.Random(SEED)
    for _ in range(256):
        price = rng.randrange(1, 1_000_000)
        trace = [(rng.randrange(5 * price), rng.randrange(5 * price))
                 for _ in range(rng.randrange(1, 100))]
        verify_trace(trace, price)

    c = PRICE
    for factor in (1, 2):
        d = factor * c
        trace = [(d, 0), (0, d)] * 16
        opt = verify_trace(trace, c)
        wfa, reset = credit(trace, c), credit(trace, c, reset=True)
        if factor == 1:
            assert reset.ns == 4 * opt.ns and wfa.moves == 0
        else:
            assert wfa.ns == 3 * opt.ns and wfa.moves == len(trace)
        print(f"Alternating {factor}C: WFA {wfa.ns / opt.ns:.3f}x, "
              f"reset {reset.ns / opt.ns:.3f}x, OPT {opt.ns/1e6:.3f} ms")
    # A large completed window can invalidate a retroactive 3x claim.
    spike = [(100*c, 0)]
    assert verify_trace(spike, c).ns == c
    assert credit(spike, c, timing="post").ns == 101*c
    assert credit(spike, c).ns == 3*c
    # A revealed threshold is tight in the limit as the last task shrinks.
    fine = [(2*c - 1, 0), (1, 0)]
    assert verify_trace(fine, c).ns == c
    assert credit(fine, c, timing="revealed").ns == 3*c - 1
    # Same strict payoff test, different adversaries.
    g = c // 16 + 1
    assert extrapolate([g], c) == g + c > 16 * g
    for factor in (1, 10, 100):
        sub = [(1, 0)] * (32 * factor)
        opt = verify_trace(sub, 32)
        assert opt.ns == 32
        assert extrapolate([a for a, _ in sub], 32) == factor * opt.ns

    # Check the continuous expectation on monotone rent, including both tails.
    factor = math.e / math.expm1(1)
    for demand in (c // 4, c, 4*c):
        trace = [(demand, 0)]
        opt = verify_trace(trace, c)
        observed = exponential(trace, c, rng).ns / opt.ns
        assert abs(observed - factor) < 0.05, observed
    for b in range(1, 100):
        for t in range(1, 2*b+1):
            assert (t if t < b else 2*b-1) * b <= (2*b-1) * min(t, b)
    for gain in (0, c / 100, c / 25):
        move = GAMMA**LAG * gain / (1 - GAMMA) - c
        value = max(0, move)
        assert math.isclose(value, max(move, GAMMA * value))
    # Mass δ at +z and 1-δ at -1/z saturates Cantelli at unit variance.
    assert math.isclose(DELTA * Z, (1 - DELTA) / Z)
    assert math.isclose(DELTA * Z**2 + (1 - DELTA) / Z**2, 1)
    assert math.isclose(1 / (1 + Z**2), DELTA)
    print(f"Checked {checked} enumerated traces, 256 seeded traces and boundary cases.")


class Observation(NamedTuple):
    regime: str
    policy: str
    ratio: float
    moves: int | float
    ns: int | float
    saved: int | float


def benchmark(cal: Calibration) -> list[Observation]:
    rows = []
    for idx, regime in enumerate(REGIMES):
        for rep in range(TRACES):
            seed = SEED + 100*idx + rep
            trace, hits = workload(random.Random(seed), cal, regime, rep)
            opt = verify_trace(trace, PRICE)
            assert opt.ns > 0
            baseline = sum(a for a, _ in trace)
            results = {
                "OPT": opt,
                "legacy": legacy(trace, hits, PRICE),
                "reset": credit(trace, PRICE, reset=True),
                "WFA": credit(trace, PRICE),
                "random": exponential(trace, PRICE, random.Random(10*SEED + seed)),
                "LCB": bellman(trace, PRICE, cal.prior_variance),
                "post-reset": credit(trace, PRICE, reset=True, timing="post"),
                "post-WFA": credit(trace, PRICE, timing="post"),
                "post-random": exponential(trace, PRICE, random.Random(10*SEED + seed),
                                           post=True),
            }
            for name, result in results.items():
                assert result.ns >= opt.ns
                rows.append(Observation(regime, name, result.ns / opt.ns, result.moves,
                                        result.ns, baseline - result.ns))
    return rows


def report(rows: list[Observation]) -> None:
    print("Per-trace ratios, mean cost (ms), total moves and saving vs fixed A (ms)")
    print("regime      policy         mean     max    cost_ms     moves     saved_ms")
    for regime in (*REGIMES, "all"):
        for name in dict.fromkeys(row.policy for row in rows):
            group = [r for r in rows if r.policy == name and regime in (r.regime, "all")]
            ratios = [r.ratio for r in group]
            cost_ms = statistics.mean(r.ns for r in group) / 1e6
            moves = sum(r.moves for r in group)
            saved_ms = sum(r.saved for r in group) / 1e6
            print(f"{regime:11} {name:12} {statistics.mean(ratios):7.3f} "
                  f"{max(ratios):7.3f} {cost_ms:10.3f} {moves:9.3f} {saved_ms:12.3f}")


if __name__ == "__main__":
    calibration_data = calibration()
    print(f"C={PRICE} ns, {calibration_data.unit} ns/excess hit, "
          f"turnover={calibration_data.turnover:.6f}, {TRACES} traces/regime, "
          f"{DRAWS} draws/trace")
    verify()
    report(benchmark(calibration_data))
