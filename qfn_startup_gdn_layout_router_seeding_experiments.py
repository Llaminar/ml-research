"""Batch 22, Track 72. Run from any directory with Python 3.10 or later."""

import json
import re
import struct
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from itertools import combinations, product
from math import isclose
from pathlib import Path
from statistics import median

DOCS = Path(__file__).resolve().parent / "docs"
REGIMES = ("fast_lt_0p5", "mid_0p5_to_0p99", "slow_ge_0p99")
CAPACITIES = (16, 32, 50, 64, 128, 192)


def load(name):
    with (DOCS / name).open(encoding="utf-8") as stream:
        return json.load(stream, parse_float=Decimal)


def equal(actual, expected, label):
    if actual != expected:
        raise AssertionError(f"{label}: got {actual!r}, expected {expected!r}")


def ceil_div(a, b):
    return (a + b - 1) // b


def check_layout(slow, groups):
    """Exercise both physical layouts on the same logical mask."""
    heads = range(3 * groups)
    packed = sorted(heads, key=slow.__contains__)
    owner = bytes(h // 3 for h in packed)
    equal(Counter(owner), {k: 3 for k in range(groups)}, "exact key multiplicities")
    equal(len(owner), len(heads), "owner bytes")
    equal([h in slow for h in packed],
          [False] * (len(heads) - len(slow)) + [True] * len(slow), "precision runs")
    protected = {packed[i] for i in range(len(heads) - len(slow), len(heads))}
    equal(protected, slow, "mapped protected IDs")

    slow_owners = {h // 3 for h in slow}
    keys = sorted(range(groups), key=slow_owners.__contains__)
    grouped = [3 * k + lane for k in keys for lane in range(3)]
    equal([h // 3 for h in grouped], [keys[i // 3] for i in heads], "aligned shared K")
    promoted = {h for h in grouped if h // 3 in slow_owners}
    occupancy = Counter(h // 3 for h in slow)
    tax = len(promoted - slow)
    equal(len(promoted), 3 * len(slow_owners), "group closure")
    equal(tax, sum(3 - n for n in occupancy.values()), "mixed-group tax")
    assert slow <= promoted and tax <= 2 * sum(n < 3 for n in occupancy.values())
    assert len(promoted) <= min(len(heads), 3 * len(slow))
    return len(promoted)


def check_gdn(profile, validation):
    arch = profile["architecture"]
    groups, heads = arch["gdn_key_heads"], arch["gdn_value_heads"]
    equal((arch["gdn_layers"], groups, heads, arch["gdn_head_dim"]), (36, 16, 48, 128), "GDN")
    layers = profile["package_c_gdn_state_svd_and_qsa_12L"]["gdn_per_layer"]
    gdn_ids = sorted(set(range(arch["n_layers"])) - set(arch["qsa_layers"]))
    equal(sorted(map(int, layers)), gdn_ids, "GDN layer coverage")
    totals = Counter()
    low = high = 0
    for layer in gdn_ids:
        row = layers[str(layer)]
        counts = row["head_regime_counts_pf_med_lam"]
        equal((row["layer"], set(counts), sum(counts.values())),
              (layer, set(REGIMES), heads), f"L{layer} regime census")
        totals.update(counts)
        s = counts[REGIMES[2]]
        # The archive gives counts. Construct both extremal placements consistent with each.
        clustered = set(range(s))
        dispersed = {3 * (i % groups) + i // groups for i in range(s)}
        minimum = check_layout(clustered, groups)
        maximum = check_layout(dispersed, groups)
        equal((minimum, maximum), (3 * ceil_div(s, 3), 3 * min(groups, s)),
              f"L{layer} tight FP32 range")
        low += minimum
        high += maximum

    track = validation["track65_live_wy_head_stability_and_track62_qsa_wo_stretch"]
    stability = track["track65b_stability_and_crossover"]
    matrix = stability["transition_matrix_p595_to_heldout"]
    equal(matrix, [[237, 29, 0], [2, 711, 45], [0, 22, 682]], "transition matrix")
    original, heldout = tuple(map(sum, matrix)), tuple(map(sum, zip(*matrix)))
    equal(original, tuple(totals[k] for k in REGIMES), "prompt595 cross-archive marginals")
    for capture, marginal in (("prompt595", original), ("heldout", heldout)):
        census = track[f"track65a_{capture}_C64"]["head_counts_by_med_lam"]
        equal(marginal, tuple(census[k] for k in REGIMES), f"{capture} WY marginals")
    equal(heldout, (239, 762, 727), "held-out regimes")
    agreement = Decimal(sum(matrix[i][i] for i in range(3))) / sum(original)
    equal(round(agreement, 6), stability["agreement_frac"], "diagonal agreement")
    equal((stability["fast_to_slow"], stability["slow_to_fast"]), (matrix[0][2], matrix[2][0]),
          "extreme transitions")
    equal(stability["cross_prompt_med_lam_pearson_r"], Decimal("0.986298"), "archived Pearson r")
    equal(stability["excursions"]["union_max_ge_0p99"], 1331, "token-level excursions")
    equal((low, high), (732, 1599), "tight 36-layer FP32 counts")
    for mask in range(1 << 9):
        check_layout({i for i in range(9) if mask & (1 << i)}, 3)
    equal(check_layout(set(range(0, heads, 3)), groups) - groups, 32, "sharp tax at 16 slow")
    cuda = validation["cuda_track62_audit_and_track63_65_silicon_summaries"]
    times = cuda["track65_cuda_sm86_state_and_wy"]["sm86_gdn_state_ms"]["TP1_B64"]
    fp32, adaptive = times["dense_fp32"], times["adaptive_fp16_slow_fp32"]
    equal((fp32, adaptive), (Decimal("17.463"), Decimal("12.357")), "RTX 3090 B64 times")
    print(f"GDN {original} -> {heldout}, agreement {100 * agreement:.2f}%, r = 0.986298.")
    print(f"FP32 counts: mapped {original[2]}, group-aligned {low}..{high}; "
          f"B64 {fp32}/{adaptive} = {fp32 / adaptive:.3f}x.")


def check_head_replay():
    """Exact scalar delta scan with rational projected streams and head-local parameters."""
    heads = range(48)
    slow = set(range(0, 48, 3))
    packed = sorted(heads, key=slow.__contains__)
    # Distinct per-head projection, gate, convolution, initial-state and output slices.
    params = [(h + 1, Fraction(h + 2, 53), Fraction(1, h + 2), (h % 5) - 2,
               Fraction(h - 20, 3), 1 + h % 7, h + 3) for h in heads]

    def rollout(rows, keys, batch):
        state = [row[4] for row in rows]
        outputs = []
        for t in range(1, 5):
            output = 0
            for i, (value, decay, beta, tap, _, gate, column) in enumerate(rows):
                k = Fraction(keys[i] + t + batch, 31)
                q = Fraction(2 * keys[i] - t, 17)
                v = value * (batch + t) + tap * (t - 1)
                prior = decay * state[i]
                state[i] = prior + beta * k * (v - k * prior)
                y = q * state[i]
                # Scalar RMS normalization with epsilon zero and a zero-output convention.
                output += column * gate * ((y > 0) - (y < 0))
            outputs.append(output)
        return state, outputs

    owners = [h // 3 for h in heads]
    for batch in (0, 1, 2):
        state, out = rollout(params, owners, batch)
        packed_rows = [params[h] for h in packed]
        mapped = [owners[h] for h in packed]
        got, readout = rollout(packed_rows, mapped, batch)
        equal((got, readout), ([state[h] for h in packed], out), "co-permuted scan and readout")
        wrong_state, wrong_out = rollout(packed_rows, owners, batch)
        assert wrong_state != got and wrong_out != readout


def check_mixed_storage():
    """Replay identical bounded updates and round only at the specified storage boundaries."""
    def rounded(fmt, value):
        return struct.unpack(fmt, struct.pack(fmt, value))[0]

    slow = set(range(0, 48, 3))
    heads = list(range(48))
    packed = sorted(heads, key=slow.__contains__)

    def replay(order, protected):
        state = [0.0] * len(order)
        for t in range(1, 18):
            for i, h in enumerate(order):
                retained = rounded("<f", 0.9375 * state[i])
                write = rounded("<f", (h - t) / 113)
                updated = rounded("<f", retained + write)
                state[i] = updated if h in protected else rounded("<e", updated)
        return dict(zip(order, state))

    reference = replay(heads, set(heads))
    mixed = replay(heads, slow)
    equal(replay(packed, slow), mixed, "mixed-width storage under co-permutation")
    equal([struct.pack("<f", mixed[h]) for h in sorted(slow)],
          [struct.pack("<f", reference[h]) for h in sorted(slow)], "designated FP32 bit equality")
    assert any(mixed[h] != reference[h] for h in heads if h not in slow)


def check_warps():
    """Count issued format paths and addressed 128-byte lines for aligned one-word loads."""
    def issues(tags):
        lines = {(256 * tag + lane * (4 if tag else 2)) // 128 for lane, tag in enumerate(tags)}
        return len(set(tags)), len(lines)

    warp = 32
    mixed = [i % 2 for i in range(2 * warp)]
    packed = sorted(mixed)
    for tags, expected in ((mixed, [(2, 2)] * 2), (packed, [(1, 1)] * 2)):
        equal([issues(tags[i:i + warp]) for i in (0, warp)], expected, "warp paths/lines")
    # A contiguous split inside a warp still needs two paths unless independently scheduled.
    tail = [0] * 21 + [1] * 27
    equal(issues(tail[:warp]), (2, 2), "unpeeled boundary warp")
    equal([issues(tail[:21]), issues(tail[21:])], [(1, 1), (1, 1)], "separate tail launches")
    print("Aligned model: two interleaved warps issue 4 path/line pairs; packed warps issue 2.")


def check_residency(profile, validation):
    records = validation["track63b_cross_prompt_residency_and_rescues"]["by_C"]
    equal(tuple(sorted(map(int, records))), CAPACITIES, "capacity coverage")
    held = validation["heldout_capture"]
    equal((held["prefill_tokens"], held["decode_steps"]), (554, 31), "held-out capture")
    arch = profile["architecture"]
    slots = arch["n_layers"] * arch["moe_top_k"] * held["decode_steps"]
    equal(slots, 14880, "held-out routed slots")
    overlaps = validation["track63_rocm_l47_kld_and_track62_heldout_router"]["track63b_residency"]
    expected_rates = [(107056, 186425), (184610, 276411), (254032, 352352),
                      (310215, 410148), (501008, 606788), (620363, 759207)]
    print("C    single %    pooled %   gain (pp, stored rates)")
    for c, expected in zip(CAPACITIES, expected_rates):
        row = records[str(c)]
        equal(row["C"], c, "row capacity")
        base = row["oos_u_p5pf_to_hodec"]
        single, pooled = base["hit_rate"], row["pool_u_to_hodec"]
        equal((10**6 * single, 10**6 * pooled), expected, f"C={c} archived hits")
        for rate in (single, pooled):
            count = round(rate * slots)
            equal(round(Decimal(count) / slots, 6), rate, f"C={c} integer slot accounting")
        assert abs(10 * (1 - single) - base["mean_cpu_misses_per_layer"]) <= Decimal("0.00001")
        if str(c) in overlaps:
            equal(row["insample_ho_dec"], overlaps[str(c)]["heldout_insample_dec"], "duplicate census")
        delta = 100 * (pooled - single)
        print(f"{c:3}  {single * 100:10.4f}  {pooled * 100:10.4f}  {delta:+10.4f}")
        if c in (50, 128, 192):
            headline = {50: "9.84", 128: "10.58", 192: "13.88"}[c]
            equal(round(100 * pooled, 2) - round(100 * single, 2), Decimal(headline),
                  f"C={c} displayed-endpoint gain")


def check_minimax():
    def hit(q, seed):
        return sum(q[i] for i in seed)

    def top(q, count):
        return sorted(range(len(q)), key=lambda i: (-q[i], i))[:count]

    domains = [[Fraction(n, 10) for n in row] for row in ((4, 3, 2, 1, 0, 0), (0, 0, 1, 2, 3, 4))]
    weights = (Fraction(3, 4), Fraction(1, 4))
    pooled = [sum(w * q[i] for w, q in zip(weights, domains)) for i in range(6)]
    for c in range(7):
        best = hit(pooled, top(pooled, c))
        for seed in combinations(range(6), c):
            mass = sum(w * hit(q, seed) for w, q in zip(weights, domains))
            equal(hit(pooled, seed), mass, "pooled mass identity")
            exchange = all(pooled[j] <= pooled[i] for i in seed for j in range(6) if j not in seed)
            equal(mass == best, exchange, "exchange characterization including ties")
            assert mass <= best
        if c and c % 2 == 0:
            mix = set().union(*(top(q, c // 2) for q in domains))
            assert len(mix) <= c and all(2 * hit(q, mix) >= hit(q, top(q, c)) for q in domains)
    # Uniform, disjoint C-supports attain the general 1/D floor.
    for d, c in ((2, 4), (3, 3)):
        blocks = [set(range(i * c, (i + 1) * c)) for i in range(d)]
        mix = set().union(*(sorted(b)[:c // d] for b in blocks))

        def worst(seed):
            return min(Fraction(len(b.intersection(seed)), c) for b in blocks)

        equal(worst(blocks[0]), 0, "single-domain worst hit")
        equal(worst(mix), Fraction(1, d), "balanced floor")
        equal(max(worst(s) for s in combinations(range(d * c), c)), worst(mix), "minimax optimum")
    # Positive tails permit nonzero cross-hit even with disjoint top-1 IDs.
    equal(hit([Fraction(1, 10), Fraction(9, 10)], [0]), Fraction(1, 10), "overlapping tails")


def check_router(profile):
    arch = profile["architecture"]
    equal((arch["n_layers"], arch["moe_routed_experts"], arch["hidden_dim_d"]), (48, 512, 2560),
          "router dimensions")
    router = profile["package_b_moe_router_experts_lmhead"]
    rows = sorted(router["static_weights"]["router_static_48L"], key=lambda r: r["layer"])
    equal([r["layer"] for r in rows], list(range(48)), "router layer IDs")
    for row in rows:
        assert isclose(row["stable_rank"], (row["frob_norm"] / row["sigma_max"]) ** 2, rel_tol=2e-5)
        assert isclose(row["row_norm_ratio_max_min"], row["row_norm_max"] / row["row_norm_min"],
                       rel_tol=2e-5)
        assert -1 <= row["pair_cos_p50"] <= row["pair_cos_max"] <= 1
    for field, expected in (("stable_rank", ("2.11793", "3.126295", "5.14585")),
                            ("pair_cos_max", ("0.868582", "0.963915", "0.991643")),
                            ("row_norm_ratio_max_min", ("1.74276", "3.53709", "7.3499"))):
        values = [row[field] for row in rows]
        equal((min(values), median(values), max(values)), tuple(map(Decimal, expected)), field)
        print(f"48L {field} min/median/max: {' / '.join(expected)}")
    equal((rows[0]["row_norm_ratio_max_min"], rows[44]["row_norm_ratio_max_min"]),
          (Decimal("5.52008"), Decimal("7.3499")), "L0 and maximum L44 ratios")
    for mode, tokens, dead in (("prefill", 595, 11345), ("decode", 63, 18391)):
        phase = router[f"router_{mode}"]
        equal(phase["tokens_per_layer"], tokens, mode)
        equal(sorted(r["layer"] for r in phase["per_layer"]), list(range(48)), mode)
        equal(sum(r["dead_experts"] for r in phase["per_layer"]), dead, mode)
        equal(round(Decimal(dead) / 48, 3), phase["expert_skew"]["dead_experts_out_of_512"]["mean"],
              "mean dead per layer")
        print(f"{mode}: {dead}/24576 untouched = {100 * dead / 24576:.1f}%.")

    rows = ((Fraction(11, 2), 0), (0, 1))
    trace = [(0, Fraction(i, 31)) for i in range(1, 32)]
    wins = Counter()
    for x in trace:
        logits = [sum(a * b for a, b in zip(w, x)) for w in rows]
        equal(logits, [0, x[1]], "orthogonal live trace")
        wins[logits.index(max(logits))] += 1
    equal((wins[0], wins[1]), (0, len(trace)), "dead row at norm ratio 5.5")


def partition(width, ranks, block):
    q, r = divmod(ceil_div(width, block), ranks)
    return [block * q] * (ranks - r) + [block * (q + 1)] * r


def check_tp(validation):
    # Small independent enumeration includes empty ranks and non-divisible logical widths.
    for ranks in (1, 2, 3, 4):
        for blocks in range(9):
            partitions = (xs for xs in product(range(blocks + 1), repeat=ranks) if sum(xs) == blocks)
            optimum = min(map(max, partitions))
            for b in (1, 2, 3):
                for f in range(max(0, (blocks - 1) * b + 1), blocks * b + 1):
                    widths = partition(f, ranks, b)
                    equal((sum(widths), max(widths)), (blocks * b, optimum * b), "padded optimum")
    raw, packed = (partition(640, 4, b) for b in (64, 32))
    equal(raw, [128, 128, 192, 192], "raw TP4")
    equal(packed, [160] * 4, "K32 TP4")
    equal((max(raw) - min(raw), max(packed) - min(packed)), (64, 0), "column skew")
    equal(Fraction(max(raw), max(packed)), Fraction(6, 5), "straggler factor")
    print(f"TP4 {raw} -> {packed}; width factor 5/6.")

    # The measurements are in the audit table. The validation JSON identifies its revision.
    audit = (DOCS / "qfn_empirical_trained_qfn_mi50_audit.md").read_text(encoding="utf-8")
    section = audit.split("### 10.1 ", 1)[1].split("### 10.2 ", 1)[0]
    equal(validation["llaminar_head"], "3a7754d22", "deployment revision")
    assert f"HEAD = {validation['llaminar_head']}" in section
    targets = {"UD-IQ1_M": "7.25", "UD-IQ1_S": "7.24", "UD-IQ4_XS": "7.14",
               "IQ4_NL": "7.42", "UD-Q4_K_XL": "6.99"}
    def timings(cell):
        return list(map(Decimal, re.findall(r"(\d+\.\d+) \(", cell)))

    for name, target in targets.items():
        cells = next(line for line in section.splitlines() if line.startswith(f"| **`{name}`** |"))
        _, pf, delta, decode, _, skew = cells.strip("|").split("|")
        old, new = timings(pf)
        assert new <= Decimal(re.search(r"<= (\d+\.\d+)", delta)[1])
        assert timings(decode)[-1] <= Decimal(target)
        assert skew.strip().endswith("0.00 MB`")
        if name in ("UD-IQ1_M", "UD-IQ1_S"):
            measured, old_skew = {"UD-IQ1_M": ("-18.35", "147.5"),
                                  "UD-IQ1_S": ("-18.20", "15.0")}[name]
            equal(new - old, Decimal(measured), f"{name} PF595 delta")
            equal(skew.strip(), f"`{old_skew} -> 0.00 MB`", f"{name} VRAM skew")
            print(f"{name}: PF595 {old} -> {new} ms, skew {old_skew} -> 0.00 MB.")
    print("MI50 milestone: 5/5 PF595 and 5/5 M=1 gates.")


def main():
    profile = load("qfn_live_numerical_profile_q4kxl.json")
    validation = load("qfn_batch20_outofsample_validation.json")
    equal((profile["schema"], validation["schema"]),
          ("qfn.live_numerical_profile.v1", "qfn.batch20_oos_validation.v1"), "archive schemas")
    check_gdn(profile, validation)
    check_head_replay()
    check_mixed_storage()
    check_warps()
    check_residency(profile, validation)
    check_minimax()
    check_router(profile)
    check_tp(validation)
    print("Track 72 verification passed.")


if __name__ == "__main__":
    main()
