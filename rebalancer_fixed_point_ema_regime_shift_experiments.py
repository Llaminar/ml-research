#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Batch 30, Track 101. Exact counter tests and a capture-calibrated routing simulation."""

import json
from bisect import bisect_right
from fractions import Fraction as F
from math import ceil, gcd, isclose, log
from pathlib import Path
from random import Random
from statistics import fmean

DOCS = Path(__file__).resolve().parent / "docs"
Q = 1 << 16
LAYERS, EXPERTS, ROUTES = 48, 512, 10
W, H, K = 16, 256, 50
WINDOWS, CHANGE = 200, 100
SEED = 300101
MASS = W * ROUTES
SIZE = EXPERTS * LAYERS


def smooth_count(s, n, h=3, c=1):
    return (h * s + c * n + (h + c) // 2) // (h + c)


def qema_step(s, n, h=3, c=1, q=Q):
    return (h * s + c * q * n) // (h + c)


def cusum_step(acc, d, delta):
    return max(0, acc + d - delta)


def exact_checks():
    """Check both tie endpoints, geometric decay and sharp finite-time envelopes."""
    for h in range(9):
        for c in range(1, 9):
            d = h + c
            g = gcd(h, c)
            for n in range(25):
                assert (smooth_count(n, 0, h, c) == n) == (c * n <= d // 2)
                assert (smooth_count(0, n, h, c) == 0) == (c * n + d // 2 < d)
                assert (qema_step(0, n, h, c, d) > 0) == (n > 0)
            # Force maximal remainders via the inverse of the reduced current weight.
            for t in range(1, 9):
                modulus = (d // g) ** t
                z = (-(d // g - 1) * pow(c // g, -1, modulus)) % modulus
                s = z
                for k in range(1, t + 1):
                    nxt = qema_step(s, 0, h, c)
                    assert (nxt == 0 if s == 0 else nxt < s)
                    s = nxt
                    power = F(h, d) ** k
                    assert s <= power * z
                    assert power * z - s == (1 - power) * F(d - g, c)
            for seed in (0, Q, 3 * Q):
                s = seed
                for _ in range(1024):
                    nxt = qema_step(s, 1, h, c)
                    assert min(s, Q) <= nxt <= max(s, Q)
                    if nxt == s:
                        break
                    s = nxt
                assert qema_step(s, 1, h, c) == s and 0 <= Q - s <= (d - 1) // c

    assert qema_step(0, 1) == 16384 and qema_step(Q - 3, 1) == Q - 3
    limit = 1 << 32
    for c in (1, limit // 2, limit - 1):
        h = limit - c
        s = Q * limit
        assert qema_step(s, limit, h, c) == s == 2**48 < 2**64
        assert h * s + c * Q * limit == 2**80 < 2**128

    a = F(1, 4)
    factor = a / (2 - a)
    assert factor == F(1, 7) and F(H, W) ** 2 == 256
    var, bias = F(1), F(2)
    for k in range(32):
        assert var == factor + (1 - a) ** (2 * k) * (1 - factor)
        assert bias == 2 * (1 - a) ** k
        assert (factor + bias**2 > 1) == (bias**2 > 1 - factor)
        var, bias = (1 - a) ** 2 * var + a**2, (1 - a) * bias
    assert (1 - a) ** 8 > F(1, 10) > (1 - a) ** 9
    # Exhaust independent signs. Initial noise ±1 with probability 1/14
    # each (the other 12 of 14 outcomes are zero) has variance 1/7.
    samples = [F(-1), F(1)] + [F(0)] * 12
    for k in range(9):
        mse = sum((2 - y) ** 2 for y in samples) / len(samples)
        assert mse == (1 - a) ** (2 * k) * 4 + factor
        assert (1 < mse) == (1 - factor < (1 - a) ** (2 * k) * 4)
        samples = [(1 - a) * y + a * x for y in samples for x in (1, 3)]
    for excess in range(1, 12):
        for gamma in range(1, 45):
            acc = 0
            for d in (0, 2, 5, 4, 5):
                acc = cusum_step(acc, d, 5)
                assert acc == 0
            for k in range(1, ceil(F(gamma, excess)) + 1):
                assert acc < gamma
                acc = cusum_step(acc, 5 + excess, 5)
                assert acc == k * excess
            assert acc >= gamma

    print("Exact checks   state <= 2^48 < 2^64   numerator <= 2^80 < 2^128")
    print(f"Variance       horizon x256   EMA/raw = {factor}   "
          f"half-life {log(0.5)/log(0.75):.3f} windows   <10% at 144 tokens")


def counter_replay():
    """A valid 160-hit seed and 500 windows activating 160 different IDs once each."""
    old = [2] * 64 + [1] * 32 + [0] * (EXPERTS - 96)
    x = [0] * 96 + [1] * MASS + [0] * (EXPERTS - 96 - MASS)
    assert sum(old) == sum(x) == MASS and F(EXPERTS, MASS) == F(16, 5)
    legacy, fixed = old, [Q * s for s in old]
    for t in range(1, 501):
        legacy = [smooth_count(s, n) for s, n in zip(legacy, x)]
        fixed = [qema_step(s, n) for s, n in zip(fixed, x)]
        assert legacy == old and min(fixed[96:96 + MASS]) > 0
        if t == 1:
            assert fixed[96] == Q // 4
    assert fixed == [(Q - 3) * n for n in x]
    print("\n500 updates     ghosts   stale hits   blind IDs   strict inversions")
    for label, state, scale, expected in (
        ("smoothCount", legacy, 1, (96, 160, 160, 15360)),
        ("Q16 floor", fixed, Q, (0, 0, 0, 0)),
    ):
        idle = [s for s, n in zip(state, x) if n == 0]
        active = [s for s, n in zip(state, x) if n == 1]
        stats = (sum(s > 0 for s in idle), sum(idle) // scale, active.count(0),
                 sum(s > a for s in idle for a in active))
        assert stats == expected
        print(f"{label:<15} {stats[0]:6} {stats[1]:12} {stats[2]:11} {stats[3]:19}")

    # Cycle 20 experts at eight hits each. Each window can be split into two
    # disjoint sets of ten, each selected on eight tokens. Wrap the last group.
    for start in range(0, EXPERTS, 20):
        counts = [8 * ((i - start) % EXPERTS < 20) for i in range(EXPERTS)]
        assert sum(counts) == MASS
        if start == 0:
            legacy, fixed = counts, [Q * n for n in counts]
        else:
            legacy = [smooth_count(s, n) for s, n in zip(legacy, counts)]
            fixed = [qema_step(s, n) for s, n in zip(fixed, counts)]
    for _ in range(500):
        legacy = [smooth_count(s, 0) for s in legacy]
        fixed = [qema_step(s, 0) for s in fixed]
    assert legacy == [2] * EXPERTS and not any(fixed)
    print(f"All idle after rotation   legacy mass {sum(legacy)}   Q16 mass {sum(fixed)}")


def captures():
    live = json.loads((DOCS / "qfn_live_numerical_profile_q4kxl.json").read_text(encoding="utf-8"))
    oos = json.loads((DOCS / "qfn_batch20_outofsample_validation.json").read_text(encoding="utf-8"))
    arch = live["architecture"]
    assert (arch["n_layers"], arch["moe_routed_experts"], arch["moe_top_k"]) == (LAYERS, EXPERTS, ROUTES)
    router = live["package_b_moe_router_experts_lmhead"]["router_prefill"]
    held = oos["track63_rocm_l47_kld_and_track62_heldout_router"]
    row = oos["track63b_cross_prompt_residency_and_rescues"]["by_C"][str(K)]
    layers = router["per_layer"]
    assert [p["layer"] for p in layers] == list(range(LAYERS))
    assert (router["tokens_per_layer"], oos["heldout_capture"]["prefill_tokens"]) == (595, 554)
    assert row["insample_p5_pf"] == router["expert_skew"]["top50_expert_share"]["mean"]
    assert row["insample_ho_pf"] == held["track63b_residency"][str(K)]["heldout_insample_pf"]
    assert row["jacc_p5pf_hopf"] == 0.059
    unique = (router["window_unique_experts"][str(W)]["mean"],
              held["track63a_rmax"]["heldout_pf"][f"M={W}"]["mean_unique_experts"])
    assert isclose(fmean(p["windows"][str(W)]["mean"] for p in layers), unique[0], abs_tol=0.001)
    print(f"\nQFN prefill    595/554 tokens   {LAYERS} layers   {EXPERTS} experts   top-{ROUTES}")
    print(f"Captured       J@{K}={row['jacc_p5pf_hopf']:.3f}   "
          f"top-{K} share={row['insample_p5_pf']:.6f}/{row['insample_ho_pf']:.6f}   "
          f"unique@{W}={unique[0]:.4f}/{unique[1]:.4f}")
    return layers, row, unique, router["expert_skew"]


def symmetric_sums(weights):
    """Table [k][j] of elementary symmetric sums on ranks [0,j)."""
    table = [[1.0] * (len(weights) + 1)]
    for _ in range(ROUTES):
        prev = table[-1]
        line = [0.0]
        for w, e in zip(weights, prev):
            line.append(line[-1] + w * e)
        table.append(line)
    return table


class RoutingLaw:
    """Independent Zipf Poisson counts conditioned on ten hits and no duplicate IDs."""

    def __init__(self, ids, share, unique):
        self.ids = ids
        count = len(ids)
        low, high = 0.0, 4.0
        for _ in range(24):
            exponent = (low + high) / 2
            weights = [(1 + i / 5) ** -exponent for i in range(count)]
            prefix = symmetric_sums(weights)
            suffix = symmetric_sums(weights[::-1])
            normalizer = prefix[ROUTES][-1]
            # Distribution of how many of the selected IDs are in the hot set.
            head = sum(j * prefix[j][K] * suffix[ROUTES - j][count - K]
                       for j in range(1, ROUTES + 1)) / normalizer
            if head < ROUTES * share:
                low = exponent
            else:
                high = exponent
        self.table = prefix
        # Inclusion probabilities from disjoint left and right rank intervals.
        p = [w * sum(prefix[j][i] * suffix[ROUTES - j - 1][count - i - 1]
                     for j in range(ROUTES)) / normalizer for i, w in enumerate(weights)]
        assert isclose(sum(p), ROUTES) and isclose(sum(p[:K]) / ROUTES, share, abs_tol=1e-6)
        assert 1 >= p[0] > p[-1] > 0 and p == sorted(p, reverse=True)
        self.mean = [0.0] * EXPERTS
        for i, prob in zip(ids, p):
            self.mean[i] = W * prob

        # Match window locality by occasionally reusing the previous token's route.
        # E[distinct] = sum_i 1 - (1-p_i)(1-refresh*p_i)^(W-1).
        low, high = 0.0, 1.0
        for _ in range(24):
            self.refresh = (low + high) / 2
            expected = sum(1 - (1 - u) * (1 - self.refresh * u) ** (W - 1) for u in p)
            if expected < unique:
                low = self.refresh
            else:
                high = self.refresh
        assert abs(expected - unique) < 0.001

    def window(self, rng):
        counts = [0] * EXPERTS
        for token in range(W):
            if token == 0 or rng.random() < self.refresh:
                # Draw the largest selected rank, then recurse on its strict prefix.
                route = []
                end = len(self.ids)
                for k in range(ROUTES, 0, -1):
                    line = self.table[k]
                    end = bisect_right(line, rng.random() * line[end], k, end) - 1
                    route.append(self.ids[end])
                assert len(set(route)) == ROUTES
            for i in route:
                counts[i] += 1
        assert sum(counts) == MASS and max(counts) <= W
        return counts


def routing_laws():
    layers, row, unique, skew = captures()
    rng = Random(SEED)
    domains = ([], [])
    overlap = row["jacc_p5pf_hopf"]
    shared = 2 * K * overlap / (1 + overlap)
    # Mixture of adjacent integer intersections to match the mean of layer Jaccards.
    small = int(shared)
    j0, j1 = small / (2 * K - small), (small + 1) / (2 * K - small - 1)
    extra = round(LAYERS * (overlap - j0) / (j1 - j0))
    sizes = [small + 1] * extra + [small] * (LAYERS - extra)
    rng.shuffle(sizes)
    for layer, common in zip(layers, sizes):
        prose = list(range(EXPERTS))
        rng.shuffle(prose)
        code = rng.sample(prose[:K], common) + prose[K:2 * K - common]
        rng.shuffle(code)
        rest = [i for i in prose[:K] if i not in code] + prose[2 * K - common:]
        rng.shuffle(rest)
        code.extend(rest)
        assert len(set(code)) == EXPERTS and len(set(code[:K]) & set(prose[:K])) == common
        count = EXPERTS - layer["dead_experts"]
        z = (layer["gini"] - skew["gini"]["mean"]) / skew["gini"]["std"]
        offset = z * skew["top50_expert_share"]["std"]
        for j, ids in enumerate((prose, code)):
            share = row[("insample_p5_pf", "insample_ho_pf")[j]] + offset
            target = layer["windows"][str(W)]["mean"] * unique[j] / unique[0]
            domains[j].append(RoutingLaw(ids[:count], share, target))
    simulated_j = fmean(n / (2 * K - n) for n in sizes)
    assert round(simulated_j, 3) == overlap
    print(f"Synthetic      J@{K}={simulated_j:.6f}   {LAYERS-extra} layers share {small} IDs, "
          f"{extra} share {small+1}")
    return domains


def sample(laws, rng):
    return [n for law in laws for n in law.window(rng)]


def divergence(state, counts):
    """Q16 half-L1 with fixed nominal mass. Compare before incorporating the sample."""
    return sum(abs(s - Q * n) for s, n in zip(state, counts)) // (2 * MASS * LAYERS)


def calibrate(domains):
    rng = Random(SEED + 1)
    peaks = []
    for laws in domains:
        forecast = [Q * n for n in sample(laws, rng)]
        distances = []
        for _ in range(24):
            x = sample(laws, rng)
            distances.append(divergence(forecast, x))
            forecast = [qema_step(s, n) for s, n in zip(forecast, x)]
        peaks.append(max(distances))
    delta = max(peaks) + Q // 64
    gamma = Q // 8
    print(f"Calibration    peaks {peaks[0]/Q:.5f}/{peaks[1]/Q:.5f}   "
          f"delta={delta}/65536   gamma={gamma}/65536")
    return delta, gamma


def scores(state, scale, laws, target, direction, norm2):
    """Per-expert horizon MSE, oracle top-K set recall, signed residual along the shift."""
    errors = [s / scale - mu for s, mu in zip(state, target)]
    mse = (H / W)**2 * sum(e * e for e in errors) / SIZE
    projection = sum(e * d for e, d in zip(errors, direction)) / norm2
    hits = 0
    for layer, law in enumerate(laws):
        start = layer * EXPERTS
        local = state[start:start + EXPERTS]
        top = sorted(range(EXPERTS), key=local.__getitem__, reverse=True)[:K]
        hits += len(set(top).intersection(law.ids[:K]))
    return mse, hits / (LAYERS * K), projection


def report(metrics):
    stationary = [*range(20, CHANGE), *range(CHANGE + 20, WINDOWS)]
    early = range(CHANGE, CHANGE + 8)
    print("\nHorizon hits^2      MSE steady   MSE first8   recall steady   recall first8   adapt tokens")
    for label, rows in metrics.items():
        mse, recall, lag = zip(*rows)
        delay = next(((t - CHANGE + 1) * W for t in range(CHANGE, WINDOWS - 2)
                      if max(map(abs, lag[t:t+3])) <= 0.1), ">1600")
        print(f"{label:<18} {fmean(mse[i] for i in stationary):11.4f} "
              f"{fmean(mse[i] for i in early):12.4f} "
              f"{fmean(recall[i] for i in stationary):15.2%} "
              f"{fmean(recall[i] for i in early):15.2%} {delay:>14}")
    raw, _, q16, reset = metrics.values()
    ratio = sum(raw[t][0] for t in stationary) / sum(q16[t][0] for t in stationary)
    assert 6.5 < ratio < 7.5
    assert sum(q16[t][1] for t in stationary) > sum(raw[t][1] for t in stationary)
    assert sum(reset[t][1] for t in early) > sum(q16[t][1] for t in early)
    assert sum(reset[t][0] for t in early) < sum(q16[t][0] for t in early)
    print(f"Observed steady raw/Q16 MSE ratio {ratio:.4f}")


def experiment():
    domains = routing_laws()
    delta, gamma = calibrate(domains)
    rng = Random(SEED + 2)
    means = [[v for law in laws for v in law.mean] for laws in domains]
    direction = [a - b for a, b in zip(*means)]
    norm2 = sum(d * d for d in direction)
    metrics = {label: [] for label in ("raw x16", "smoothCount", "Q16 floor", "Q16 + CUSUM")}
    acc = 0
    alarms, distances, distinct = [], [], []
    max_loss = 0
    for t in range(WINDOWS):
        phase = int(t >= CHANGE)
        laws = domains[phase]
        x = sample(laws, rng)
        distinct.append((SIZE - x.count(0)) / LAYERS)
        if t == 0:
            legacy = x
            fixed = adaptive = [Q * n for n in x]
            # Exact reference in counts with shared denominator 4^t.
            exact, denom = x, 1
            distances.append(0)
        else:
            d = divergence(adaptive, x)
            distances.append(d)
            acc = cusum_step(acc, d, delta)
            legacy = [smooth_count(s, n) for s, n in zip(legacy, x)]
            fixed = [qema_step(s, n) for s, n in zip(fixed, x)]
            if acc >= gamma:
                adaptive = [Q * n for n in x]
                alarms.append(t)
                acc = 0
            else:
                adaptive = [qema_step(s, n) for s, n in zip(adaptive, x)]
            exact = [3 * old + n * denom for old, n in zip(exact, x)]
            denom *= 4
            loss = [Q * mu - s * denom for mu, s in zip(exact, fixed)]
            max_loss = max(4 * max_loss, max(loss))
            assert min(loss) >= 0 and max_loss <= 3 * denom
            assert sum(exact) == denom * LAYERS * MASS
            assert 0 <= sum(loss) <= SIZE * 3 * denom
            assert max(fixed) <= W * Q < 2**64 and max(adaptive) <= W * Q
            assert all(n == 0 or s > 0 for n, s in zip(x, fixed))

        estimators = ((x, 1), (legacy, 1), (fixed, Q), (adaptive, Q))
        for rows, (state, scale) in zip(metrics.values(), estimators, strict=True):
            rows.append(scores(state, scale, laws, means[phase], direction, norm2))

    print(f"Trace          unique@{W}={fmean(distinct[:CHANGE]):.4f}/{fmean(distinct[CHANGE:]):.4f}   "
          f"max Q16 error={max_loss/denom:.8f} ULP = {max_loss/(denom*Q):.9g} hits")
    print(f"Detector       alarms={alarms}   pre-peak={max(distances[:CHANGE])/Q:.5f}   "
          f"shift={distances[CHANGE]/Q:.5f}   later peak={max(distances[CHANGE+1:])/Q:.5f}")
    assert alarms == [CHANGE]
    assert max(distances[:CHANGE] + distances[CHANGE+1:]) <= delta
    assert distances[CHANGE] - delta >= gamma
    report(metrics)


if __name__ == "__main__":
    exact_checks()
    counter_replay()
    experiment()
