#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under Apache 2.0 license as described in the file LICENSE.
# SPDX-License-Identifier: Apache-2.0
"""Batch 29, Track 96. Exact integer scoring on reconstructed QFN occupancies."""

import json
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from math import ceil, floor, lcm
from pathlib import Path
from random import Random

DOCS = Path(__file__).resolve().parent / "docs"
SEED = 290096
LAYERS, E, K, H = 48, 512, 10, 2560
ACT = 2 * H * 4
WEIGHTS = 3 * H * 640
IMAGES = {"Q4_K": WEIGHTS // 256 * 144, "Q6_K": WEIGHTS // 256 * 210,
          "Q8_0": WEIGHTS // 32 * 34}
RIGS = {"2CUDA/2CPU": "CCPP", "2ROCm/2CPU": "RRPP", "2CUDA/4ROCm": "CCRRRR"}
# Scenario rates in bytes/µs. One tick grid represents every transfer exactly.
MEM = {"C": 900_000, "R": 800_000, "P": 60_000}
LINK = {"C": 13_200, "R": 13_940}
DDR = 80_000
US = lcm(4, DDR, *MEM.values(), *LINK.values())
ROW = {"C": US // 2, "R": 3 * US // 4, "P": 5 * US}


def captures():
    live = json.loads((DOCS / "qfn_live_numerical_profile_q4kxl.json").read_text())
    oos = json.loads((DOCS / "qfn_batch20_outofsample_validation.json").read_text())
    assert live["schema"] == "qfn.live_numerical_profile.v1"
    assert oos["schema"] == "qfn.batch20_oos_validation.v1"
    arch = live["architecture"]
    assert (arch["n_layers"], arch["moe_routed_experts"], arch["moe_top_k"],
            arch["hidden_dim_d"]) == (LAYERS, E, K, H)
    dec = live["package_b_moe_router_experts_lmhead"]["router_decode"]
    assert [x["layer"] for x in dec["per_layer"]] == list(range(LAYERS))
    held = oos["track63_rocm_l47_kld_and_track62_heldout_router"]["track63a_rmax"]
    steps = oos["heldout_capture"]["decode_steps"]
    assert (dec["tokens_per_layer"], steps) == (63, 31)
    return dec, held["heldout_dec"], steps


def p90(values):
    return sorted(values)[ceil(0.9 * len(values)) - 1]


def apportion(values, total):
    """Largest remainders with deterministic index ties."""
    base = list(map(floor, values))
    left = total - sum(base)
    assert 0 <= left <= len(base)
    order = sorted(range(len(base)), key=lambda i: values[i] - base[i], reverse=True)
    for i in order[:left]:
        base[i] += 1
    return base


def supports(layer_means, total, target90, slots):
    """Retain the live layer ordering and fit held-out mean and nearest-rank p90."""
    anchor = p90(layer_means)
    lo, hi = 0.0, 3.0
    for _ in range(52):
        scale = (lo + hi) / 2
        fit = [min(slots, target90 + scale * (x - anchor)) for x in layer_means]
        if sum(fit) > total:
            lo = scale
        else:
            hi = scale
    result = apportion(fit, total)
    assert p90(result) == target90 and min(result) >= K
    return result


def reconstruct(m, live, record, steps):
    """Match aggregate constraints. Neither archive contains the held-out route IDs."""
    rng = Random(SEED + m)
    repeats = steps - m + 1
    size, slots = LAYERS * repeats, K * m
    means = [x["windows"][str(m)]["mean"] for x in live["per_layer"]]
    assert abs(sum(means) / LAYERS - live["window_unique_experts"][str(m)]["mean"]) < 1e-4
    distinct = round(record["mean_unique_experts"] * size)
    unions = supports(means * repeats, distinct, record["p90_unique_experts"], slots)
    gt4 = round(record["rmax4_mean_experts_gt4_per_layer"] * size)
    gt8 = round(record["rmax8_mean_experts_gt8_per_layer"] * size)
    # With m <= 16, a four-row tile needs extra reads at rows 5, 9 and 13.
    gt12 = round(record["rmax4_extra_read_frac"] * distinct) - gt4 - gt8
    saved = size * slots - distinct
    tiers = [apportion([k * (slots - u) / saved for u in unions], k)
             for k in (gt4, gt8, gt12)]
    windows = []
    for u, b, c, d in zip(unions, *tiers):
        assert u >= b >= c >= d >= 0
        groups = [1] * (u - b) + [5] * (b - c) + [9] * (c - d) + [13] * d
        remaining = slots - sum(groups)
        # Give some eligible groups the observed full-width maximum, then sample
        # spare places within each four-row band without changing any tail count.
        force = groups[-1] == m - 3 and remaining >= 3 and rng.randrange(4) == 0
        if force:
            groups[-1] += 3
            remaining -= 3
        for index in rng.sample(range(3 * (u - force)), remaining):
            groups[index // 3] += 1
        assert sum(groups) == slots and 1 <= min(groups) <= max(groups) <= m
        # Cyclically dealing each group to consecutive rows realizes top-K with
        # no duplicate ID in a row, since no group exceeds the window length.
        counts = groups + [0] * (E - u)
        rng.shuffle(counts)
        windows.append(counts)

    hist = Counter(x for counts in windows for x in counts if x)
    assert sum(hist.values()) == distinct and p90(list(map(max, windows))) == m
    assert record["max_expert_multiplicity_p90"] == m
    assert abs(size * slots / distinct - record["ideal_reuse_factor_10M_over_U"]) < 1e-5
    for threshold, target in zip((4, 8, 12), (gt4, gt8, gt12)):
        assert sum(v for x, v in hist.items() if x > threshold) == target
    for tile in (4, 8):
        extra = sum(((x - 1) // tile) * v for x, v in hist.items())
        assert abs(extra / distinct - record[f"rmax{tile}_extra_read_frac"]) < 1e-6
    print(f"M={m} live mean U={sum(means)/LAYERS:.4f}, held-out reconstruction "
          f"{size} windows, U={distinct/size:.4f} p90={p90(unions)}, "
          f"groups={distinct} >4/8/12={gt4}/{gt8}/{gt12}, reuse={size*slots/distinct:.5f}")
    return windows


def prepare(counts, owners, width):
    """Full scan of the assigned (active count, total rows) pairs."""
    active, rows = [0] * width, [0] * width
    for x, p in zip(counts, owners, strict=True):
        active[p] += x > 0
        rows[p] += x
    return list(zip(active, rows))


def swap(stats, p, x, q, y):
    """O(1) arithmetic for each changed participant, then a separate peak scan."""
    if p == q or x == y:
        return stats
    result = stats.copy()
    du, dr = (y > 0) - (x > 0), y - x
    result[p] = stats[p][0] + du, stats[p][1] + dr
    result[q] = stats[q][0] - du, stats[q][1] - dr
    return result


class Model:
    def __init__(self, rig, w):
        self.rig, self.w = rig, w
        self.width = len(rig)
        self.owners = [i % self.width for i in range(E)]
        self.cpu = rig.endswith("PP")
        self.link = LINK[rig[0]]
        self.load = [w * US // MEM[k] for k in rig]
        self.row = [ROW[k] + (ACT * US // self.link if k == "P" else 0) for k in rig]
        self.unit = [x + y for x, y in zip(self.load, self.row)]

    def resources(self, stats):
        if self.cpu:
            # One concurrent independent weight DMA. All CPU rows make a round trip.
            u = stats[2][0] + stats[3][0]
            dma = self.w + ACT * (stats[2][1] + stats[3][1])
            return max((self.w * u + dma) * US // DDR, dma * US // self.link)
        x = ACT * sum(r for _, r in stats[2:])
        return max(2 * x * US // DDR, x * US // LINK["C"], x * US // LINK["R"])

    def times(self, stats):
        linear = [self.unit[p] * r for p, (_, r) in enumerate(stats)]
        true = [self.load[p] * u + self.row[p] * r for p, (u, r) in enumerate(stats)]
        return linear, true

    def scores(self, stats):
        linear, true = self.times(stats)
        peak = max(true)
        return max(linear), peak, max(peak, self.resources(stats))


def examples():
    assert tuple(IMAGES.values()) == (2_764_800, 4_032_000, 5_222_400)
    for name, rig in RIGS.items():
        for quant, w in IMAGES.items():
            model = Model(rig, w)
            # Use 10 distinct slots per row. Repeat a hot ID on owner 2 and put
            # m/2 singletons on its identical peer. Fill the rest on other owners.
            for m in (1, 8, 16, 512):
                cold = max(1, m // 2)
                counts = [m] + [1] * cold
                owners = [2] + [3] * cold
                for i in range(K - 1):
                    counts.append(m - cold if i == 0 else m)
                    owners.append(i % 2)
                assert sum(counts) == K * m and len(counts) <= E
                stats = prepare(counts, owners, model.width)
                linear, true = model.times(stats)
                for p, (u, r) in enumerate(stats):
                    assert linear[p] - true[p] == model.load[p] * (r - u)
                if m == 1:
                    assert linear == true
                else:
                    assert linear[2] > true[2] and linear[3] == true[3]
                    assert linear[2] > linear[3] and true[2] < true[3]
                    assert F(linear[2], linear[3]) == 2
                    assert F(true[3], true[2]) == F(cold * model.unit[2],
                                                      model.load[2] + m * model.row[2])
            print(f"{name:12} {quant} {w} B: M=1 exact, M=8/16/512 strictly inverted")
    # Explicit equal-hardware swap from the proof, at W=10 and alpha=1.
    counts = [4, 3, 1, 1, 1]
    before = prepare(counts, [0, 0, 1, 1, 1], 2)
    after = swap(before, 0, 3, 1, 1)
    assert [max(11*r for _, r in stats) for stats in (before, after)] == [77, 55]
    assert [max(10*u+r for u, r in stats) for stats in (before, after)] == [33, 35]
    print("Swap witness: linear 77 -> 55, two-regime 33 -> 35")


def swap_checks(windows):
    rng = Random(SEED)
    for name, rig in RIGS.items():
        trials = changed = 0
        for w in IMAGES.values():
            model = Model(rig, w)
            for i in range(1024):
                counts = rng.choice(windows[8 if i % 2 else 16])
                owners = rng.sample(model.owners, E)
                used = [j for j, x in enumerate(counts) if x]
                a = rng.choice(used)
                b = rng.choice(used) if i % 3 else rng.randrange(E)
                before = prepare(counts, owners, model.width)
                p, q = owners[a], owners[b]
                delta = swap(before, p, counts[a], q, counts[b])
                owners[a], owners[b] = q, p
                full = prepare(counts, owners, model.width)
                assert delta == full and model.scores(delta) == model.scores(full)
                direct = [0] * model.width
                for j, x in zip(owners, counts):
                    if x:
                        direct[j] += model.load[j] + model.row[j] * x
                assert model.times(delta)[1] == direct
                changed += p != q and counts[a] != counts[b]
                trials += 1
        assert changed >= 1000
        print(f"{name:12} {trials} random swaps ({changed} changed), 0 discrepancies")


def rebalance(model, windows):
    """One best strict exchange per window, including idle IDs. Ties retain first ID pair."""
    pairs = inversions = improving = harmful = chosen = worse = binding = 0
    totals = [0] * 4
    for counts in windows:
        stats = prepare(counts, model.owners, model.width)
        linear, true = model.times(stats)
        for p, q in combinations(range(model.width), 2):
            pairs += 1
            inversions += (linear[p] - linear[q]) * (true[p] - true[q]) < 0
        source = model.scores(stats)
        binding += source[1] < source[2]
        best = [source] * 3
        # Only the two (owner, count) classes matter. Multiplicities recover
        # the exact number of improving and harmful individual ID exchanges.
        classes = Counter(zip(model.owners, counts))
        for (p, x), (q, y) in combinations(classes, 2):
            if p == q or x == y:
                continue
            candidate = model.scores(swap(stats, p, x, q, y))
            if candidate[0] < source[0]:
                weight = classes[p, x] * classes[q, y]
                improving += weight
                if candidate[2] > source[2]:
                    harmful += weight
            for j in range(3):
                if candidate[j] < best[j][j]:
                    best[j] = candidate
        chosen += best[0][0] < source[0]
        worse += best[0][2] > source[2]
        # All policies face the same choices, including the original placement.
        values = [source[2]] + [b[2] for b in best]
        assert values[-1] == min(values)
        for j, value in enumerate(values):
            totals[j] += value
    assert 0 < inversions < pairs and 0 <= worse <= chosen and 0 <= harmful <= improving
    assert totals[3] < totals[1] and 0 < binding <= len(windows)
    gain = F(totals[1] - totals[3], totals[1])
    means = "/".join(f"{t / (len(windows)*US):.3f}" for t in totals)
    print(f"pairs {inversions}/{pairs} ({inversions/pairs:.3%}), "
          f"harmful {harmful}/{improving}, chosen worse {worse}/{chosen}, "
          f"bound {binding}/{len(windows)}, µs {means}, gain {float(gain):.4%}")


def crossover_table():
    """Compare exact common-floor thresholds and the case of CPU-only DMA."""
    print("First strict stream win. CPU baseline, common DDR (quiet/busy), "
          "busy with CPU-only activation DMA, then resident ROCm vs cold CUDA")
    for quant, w in IMAGES.items():
        for kind in ("C", "R"):
            link = LINK[kind]
            # Track 82 row scenario, separately varying the CPU load intercept.
            c, g = 55 + F(ACT, link), F(5)
            f, s = F(w, MEM["P"]), F(w, link)
            base = floor(s / (c - g)) + 1
            wins = []
            busy_wins = []
            for bg in (0, 12 * w):
                ddr = F(bg + w, DDR)
                first = 1 + floor(max(0, (s - f) / (c - g), (ddr - f) / c))
                wins.append(first)
                for r in range(1, 513):
                    stream = max(ddr, s + g * r)
                    cpu = max(ddr, f + c * r)
                    assert (stream < cpu) == (r >= first)
                    assert (s + g * r < c * r) == (r >= base)
                    # Shipping activation payloads only on the CPU path also
                    # changes the DDR floor. A single monotone cutoff may fail.
                    cpu_act = max(ddr + F(ACT * r, DDR), f + c * r)
                    if bg and stream < cpu_act:
                        busy_wins.append(r)
                    assert (stream < cpu_act) == (s + g * r < ddr + F(ACT * r, DDR)
                                                  or s - f < (c - g) * r)
            assert wins[0] <= wins[1]
            assert busy_wins[0] == 1
            print(f"{quant} {kind}+CPU {base:2} {wins[0]:2}/{wins[1]:2} {busy_wins[0]:2}")
        # One resident MI50 reads the image. The four devices serve independent
        # experts. A host-to-CUDA fetch now adds a DDR read instead of replacing one.
        hbm, s = F(w, MEM["R"]), F(w, LINK["C"])
        stage = max(F(2*ACT, DDR), F(ACT, LINK["C"]), F(ACT, LINK["R"]))
        beta, g = 6, 5
        assert stage <= g < beta and F(w, DDR) <= s
        first = floor((s - hbm) / (beta - g)) + 1
        for r in range(1, 513):
            remote = max(hbm + beta*r, stage*r)
            stream = max(F(w, DDR), s + g*r)
            assert (stream < remote) == (r >= first)
        print(f"{quant} C+R resident {first}")


def main():
    dec, held, steps = captures()
    windows = {m: reconstruct(m, dec, held[f"M={m}"], steps) for m in (8, 16)}
    examples()
    swap_checks(windows)
    print("One exchange per reconstructed window. Mean coupled µs "
          "source/linear/isolated two-regime/coupled two-regime")
    for name, rig in RIGS.items():
        for m, sample in windows.items():
            for quant in ("Q4_K", "Q8_0"):
                print(f"{name:12} M={m:2} {quant} ", end="", flush=True)
                rebalance(Model(rig, IMAGES[quant]), sample)
    crossover_table()


if __name__ == "__main__":
    main()
