#!/usr/bin/env python3
"""Verify Track 65 against the published capture summaries and independent exact models."""

import json
import math
import re
from fractions import Fraction
from pathlib import Path
from statistics import median

DOCS = Path(__file__).resolve().parent / "docs"
GROUPS = ("fast_lam_lt_0p5", "mid_lam_0p5_to_0p99", "slow_lam_ge_0p99")
COUNT_KEYS = ("fast_lt_0p5", "mid_0p5_to_0p99", "slow_ge_0p99")
RANKS = (1, 2, 4, 8, 16, 32, 64)


def check(condition, detail):
    if not condition:
        raise AssertionError(detail)


def close(actual, expected, detail, *, rel=2e-12, absolute=1e-14):
    check(math.isclose(actual, expected, rel_tol=rel, abs_tol=absolute),
          f"{detail}: {actual} vs {expected}")


def pair(summary):
    return summary["p50"], summary["p90"]


def check_distribution(summary, count, detail):
    keys = ("min", "p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "max")
    values = [summary[k] for k in keys]
    check(all(map(math.isfinite, values)) and values == sorted(values), detail)
    check(summary["count"] == count and values[0] <= summary["mean"] <= values[-1], detail)


def verify_spectra(package, layers, heads):
    counts = tuple(sum(row["head_regime_counts_pf_med_lam"][key] for row in layers)
                   for key in COUNT_KEYS)
    check(counts == (266, 758, 704), "per-layer regime totals")
    for row in layers:
        check(sum(row["head_regime_counts_pf_med_lam"].values()) == heads, row["layer"])
    all_counts = (sum(counts), *counts)
    metrics = ("stable_rank", "eff_rank", "r99", "r999")
    # Both snapshots use the same partition by the prefill median decay of each head.
    snapshots = (
        ("end_of_prefill_by_head_med_lam", "svd_pf_all48", (
            (1.12957, 1.70768, 1.80207, 4.90418, 8, 29, 21, 61),
            (1.00047, 1.02574, 1.00417, 1.14398, 1, 2, 1, 4),
            (1.11462, 1.62548, 1.66108, 4.12063, 6, 16, 13, 31),
            (1.24673, 1.94655, 2.57588, 6.53984, 20, 40, 49, 72))),
        ("post_decode_by_head_med_lam", "svd_end_all48", (
            (1.14156, 1.71818, 1.81681, 4.67547, 8.5, 24, 19, 51),
            (1.0004, 1.05304, 1.00361, 1.23194, 1, 2, 1, 3),
            (1.16936, 1.74991, 1.89808, 4.55053, 8, 15, 16, 29),
            (1.1995, 1.83239, 2.24482, 5.51604, 16, 31, 39, 62))),
    )
    for snapshot, layer_key, references in snapshots:
        groups = package["gdn_state_svd"][snapshot]
        for group, number, expected in zip(("all_1728", *GROUPS), all_counts, references):
            record = groups[group]
            check(record["count"] == number, (snapshot, group))
            check(tuple(x for m in metrics for x in pair(record[m])) == expected,
                  (snapshot, group, metrics))
            for key, stat in record.items():
                if key != "count":
                    check_distribution(stat, number, (snapshot, group, key))
        for key, total in groups["all_1728"].items():
            if key == "count":
                continue
            # Means and extrema can be independently pooled; quantiles cannot.
            for strata in ([row[layer_key][key] for row in layers],
                           [groups[group][key] for group in GROUPS]):
                check(sum(s["count"] for s in strata) == sum(counts), (snapshot, key))
                pooled = math.fsum(s["mean"] * s["count"] for s in strata) / sum(counts)
                close(pooled, total["mean"], (snapshot, key, "mean"), rel=1e-5)
                check(min(s["min"] for s in strata) == total["min"] and
                      max(s["max"] for s in strata) == total["max"], (snapshot, key, "extrema"))
    pf = package["gdn_state_svd"][snapshots[0][0]]
    check(pf[GROUPS[0]]["sv4_over_sv1"]["p50"] == 0.000588248, "fast fourth singular value")
    check(pf[GROUPS[2]]["eff_rank"]["max"] == 56.374, "slow maximum effective rank")
    print("SVD by prefill head median (fast/mid/slow):", counts)
    return counts


def verify_retrieval(package, counts):
    records = package["gdn_state_svd_truncation_retrieval_error"]
    check(sorted(map(int, records)) == list(RANKS), "published truncation ranks")
    # Compare ratios of p90s. The separately published median of paired ratios differs.
    all_amp = (1.39469, 1.37349, 1.31543, 1.30196, 1.18431, 1.07162, 1.12453)
    slow_amp = (1.33027, 1.30966, 1.23631, 1.19051, 1.17076, 1.16084, 1.26293)
    guardrail = {
        4: ((1.11262e-5, 0.00736964), (0.124803, 0.550879), (0.190831, 0.574044)),
        16: ((3.72606e-9, 4.88299e-8), (0.0191221, 0.161992), (0.0755793, 0.281824)),
    }
    numbers = dict(zip(("all", "fast", "mid", "slow"), (sum(counts), *counts)))
    previous = {}
    print("rank   all PF/d0 p90   all/slow d0-to-Frob p90   slow d0 p50/p90")
    for rank, ref_all, ref_slow in zip(RANKS, all_amp, slow_amp):
        record = records[str(rank)]
        for key, summary in record.items():
            if key == "slow_median_amp_out_over_frob":
                continue
            prefix = key.split("_")[0]
            number = numbers[prefix]
            check_distribution(summary, number, (rank, key))
            check(0 <= summary["min"] <= summary["max"] <= 1.00001, (rank, key))
            current = pair(summary)
            check(all(a <= b for a, b in zip(current, previous.get(key, (1, 1)))), (rank, key))
            previous[key] = current
        pooled = math.fsum(n * record[f"{g}_out_dec0_rel_err"]["mean"]
                           for g, n in zip(("fast", "mid", "slow"), counts)) / sum(counts)
        close(pooled, record["all_out_dec0_rel_err"]["mean"], (rank, "pooled d0"), rel=1e-5)
        d0 = record["all_out_dec0_rel_err"]["p90"]
        pf = record["all_out_pf_term_rel_err"]["p90"]
        slow = pair(record["slow_out_dec0_rel_err"])
        ra = d0 / record["all_frob_rel_err"]["p90"]
        rs = slow[1] / record["slow_frob_rel_err"]["p90"]
        close(ra, ref_all, rank, absolute=5.1e-6)
        close(rs, ref_slow, rank, absolute=5.1e-6)
        if rank in guardrail:
            measured = tuple(pair(record[f"{g}_out_dec0_rel_err"]) for g in ("fast", "mid", "slow"))
            check(measured == guardrail[rank], (rank, "d0 regime errors"))
        if rank <= 16:
            check(slow[0] >= 0.0755 and slow[1] >= 0.2818, (rank, "Guardrail #3"))
        print(f"{rank:4}   {pf:7.2%} {d0:7.2%}       {ra:.5f} {rs:.5f}          "
              f"{slow[0]:7.2%} {slow[1]:7.2%}")


def verify_dynamics(package, layers):
    references = (
        ("prefill", -0.676899, 0.114175, (0.553112, 0.191817, 0.0825647),
         ((0.101625, 0.953066, 0.799957, 0.968817), (0.927718, 0.5789, 0.230007, 0.590843),
          (0.999127, 0.183953, 0.0278264, 0.370765))),
        ("decode", -0.650303, 0.158259, (0.524931, 0.152971, 0.0579806),
         ((0.110522, 0.94661, 0.814452, 0.966542), (0.933365, 0.550205, 0.224059, 0.592362),
          (0.998055, 0.264089, 0.0430208, 0.408222))),
    )
    for phase, corr, align, cosine, reference in references:
        dynamics = package["gdn_dynamics"][phase]
        check(dynamics["corr_lam_beta"] == corr, (phase, "Pearson r"))
        check(dynamics["q_align_exact_spec"]["all"]["p50"] == align, (phase, "alpha_q"))
        check(tuple(dynamics["k_cos_adj"][k] for k in ("p50", "frac_gt_0p8", "frac_gt_0p9"))
              == cosine, (phase, "key cosine"))
        count = sum(dynamics[g]["count"] for g in GROUPS)
        check(count == dynamics["all"]["count"] == (594 if phase == "prefill" else 63) * 1728,
              (phase, "token-head transitions"))
        for group, values in zip(GROUPS, reference):
            record = dynamics[group]
            metrics = ("lam", "beta", "ds_rel_prev", "pred_res_dec")
            check(tuple(record[m]["p50"] for m in metrics) == values, (phase, group))
        print(f"{phase}: r={corr}, alignment={align}, slow cancellation={1-reference[2][3]:.4%}")
    for phase, tokens, reference in (("pf", 595, (6.10733, 49.9667, 205.321)),
                                     ("dec", 63, (4.98062, 51.14715, 201.603))):
        gains = []
        for row in layers:
            stat = row[f"gated_rms_norm_gain_{phase}"]
            check_distribution(stat, tokens, (row["layer"], phase))
            check(stat["min"] > 0, (row["layer"], phase, "gain"))
            gains.append(stat["p50"])
        for value, expected in zip((gains[0], median(gains), gains[-1]), reference):
            close(value, expected, (phase, "gain"))
        print(f"{phase} GATED_RMS_NORM layer medians: L00={gains[0]}, median={median(gains):.5f}, "
              f"L46={gains[-1]}")


def verify_storage(architecture, counts):
    heads, d = architecture["gdn_value_heads"], architecture["gdn_head_dim"]
    dense = architecture["gdn_layers"] * heads * d**2 * 4
    check(dense == 113246208 and dense // 2**20 == 108 and heads // 4 == 12, "FP32 dimensions")
    audit = (DOCS / "qfn_empirical_trained_qfn_mi50_audit.md").read_text(encoding="utf-8")
    section = audit.split("### 8.4 ", 1)[1].split("### 8.5 ", 1)[0]
    standalone, fused, verifier = map(Fraction, re.findall(r"\*\*`([0-9.]+) ms`", section))
    check((standalone, fused, verifier) == tuple(map(Fraction, ("0.120", "0.084", "0.004"))),
          "MI50 times from audit §8.4")
    check("1,234 (71.4%)" in section and "Hard NO-GO" in section, "worst-token max and verdict")
    check(round(2*dense/4/1e6, 2) == 56.62, "TP=4 read plus write MB/GPU")
    total = Fraction("6.70")  # Track 65 comparison baseline, milliseconds per step.
    check(standalone/total < Fraction("0.018") and total/(total-standalone) < Fraction("1.019"),
          "free removal ceiling")
    print("TP=4 Hard NO-GO: best possible removed time "
          f"{float(fused/total):.3%}–{float(standalone/total):.3%} of 6.70 ms")
    f, m, s = counts
    check(Fraction(sum(counts), s) == Fraction(27, 11), "dense slow ceiling")
    print("r_fast r_mid  bytes/sequence   dense fraction   compression   B64/B128 GiB")
    for rf, rm, expected in ((1, 4, 49514496), (2, 16, 59101184), (2, 32, 71520256),
                             (4, 32, 72065024)):
        size = 4 * (2*d*(f*rf + m*rm) + s*d**2)
        fraction = Fraction(f * 2*rf + m * 2*rm + s*d, sum(counts)*d)
        check(size == expected and Fraction(size, dense) == fraction >= Fraction(s, sum(counts)),
              (rf, rm, "exact byte accounting"))
        print(f"{rf:6} {rm:5} {size:15,} {str(fraction):>15} {float(1/fraction):12.5f} "
              f"{64*size/2**30:8.4f} {128*size/2**30:8.4f}")
    check([Fraction(b*dense, 2**30) for b in (64, 128)] == [Fraction("6.75"), Fraction("13.5")],
          "dense GiB at batch")


def row_norm(matrix):
    return max(math.fsum(map(abs, row)) for row in matrix)


def triangular_chunk(decays, betas, cosine):
    size = len(decays)
    lower = [[0.0] * size for _ in range(size)]
    inverse = [[0.0] * size for _ in range(size)]
    for i in range(size):
        decay_product = 1.0
        for j in reversed(range(i)):
            decay_product *= decays[j + 1]
            lower[i][j] = betas[i] * decay_product * cosine(i, j)
        inverse[i][i] = 1.0
        for j in range(i):
            inverse[i][j] = -math.fsum(lower[i][k]*inverse[k][j] for k in range(j, i))
    # Both products with I+L, checked independently of the diagonal-one forward solve.
    for i in range(size):
        for j in range(size):
            left = inverse[i][j] + math.fsum(lower[i][k]*inverse[k][j] for k in range(size))
            right = inverse[i][j] + math.fsum(inverse[i][k]*lower[k][j] for k in range(size))
            close(left, float(i == j), ("left inverse", i, j))
            close(right, float(i == j), ("right inverse", i, j))
    return lower, inverse


def verify_chunks(prefill):
    # Constant off-diagonal Gram c is realizable with k_i = sqrt(c)e_0 + sqrt(1-c)e_{i+1}.
    print("chunk     C    c       norm(L)    norm(inverse)   condition")
    fast, slow = prefill[GROUPS[0]], prefill[GROUPS[2]]
    af, bf = round(fast["lam"]["p50"], 3), round(fast["beta"]["p50"], 3)
    al, bl = round(slow["lam"]["p50"], 4), round(slow["beta"]["p50"], 3)
    for name, a, b, c in (("fast", af, bf, 0.9), ("slow", al, bl, 0.9),
                          ("stress", al, bf, 0.9), ("unit", 1.0, 1.0, 1.0)):
        for size in (16, 64):
            lower, inverse = triangular_chunk([a]*size, [b]*size, lambda i, j: c)
            n, g = size-1, b*c
            rho, eta = row_norm(lower), row_norm(inverse)
            geom = n if a == 1 else (1-a**n)/(1-a)
            close(rho, g*a*geom, (name, n, "geometric row sum"))
            check(rho <= g*n + 1e-12, (name, n, "linear envelope"))
            # All subdiagonals of the inverse from the exact Toeplitz generating function.
            for i in range(size):
                for j in range(i):
                    close(inverse[i][j], -g*a**(i-j)*(1-g)**(i-j-1), (name, i, j))
            close(eta, 1+g*a*sum((a*(1-g))**k for k in range(n)), "inverse norm")
            check(eta <= sum(rho**k for k in range(size)) + 1e-12, "finite Neumann envelope")
            if name == "fast":
                check(rho < 0.11 and eta <= 1/(1-rho), (name, n))
            if name == "stress" and size == 64:
                col = [row[0] for row in lower]
                squared = [math.fsum(row[k]*col[k] for k in range(i)) for i, row in enumerate(lower)]
                cubed_last = math.fsum(lower[n][k]*squared[k] for k in range(n))
                partial = -col[n] + squared[n] - cubed_last
                close(partial, -1085.074236, "four-term Neumann entry", absolute=0.000001)
                close(-g*a**n*(1-g)**(n-1), -2.55507487e-53, "analytic inverse entry",
                      rel=1e-8, absolute=0.0)
            if name == "unit":
                check(rho == n and eta == 2, "endpoint inverse")
            print(f"{name:7} {size:3}  {c:.1f}  {rho:12.6f} {eta:14.6f} {(1+rho)*eta:12.6f}")
    # Vary every gate and use signed Gram entries from explicit planar unit keys.
    decays = [0.2, 0.98, 0.1, 0.7, 0.3, 0.95]
    betas = [0.91, 0.22, 0.98, 0.46, 0.83, 0.18]
    def cosine(i, j):
        return math.cos(1.2*(i-j))
    lower, _ = triangular_chunk(decays, betas, cosine)
    cmax = max(abs(cosine(i, j)) for i in range(len(decays)) for j in range(i))
    for i in range(len(decays)):
        for j in range(i):
            close(lower[i][j], betas[i]*math.prod(decays[j+1:i+1])*cosine(i, j),
                  ("variable gates", i, j))
    check(row_norm(lower) <= max(betas)*cmax*sum(max(decays)**k for k in range(1, len(decays))),
          "heterogeneous chunk row envelope")


def verify_relative_drift():
    # A non-symmetric state distinguishes left key erasure from right multiplication.
    state = ((1.0, -2.0), (3.0, 0.5))
    key, value = (0.6, 0.8), (0.4, -1.1)
    frob = math.hypot(*(x for row in state for x in row))
    for a, b in ((0.102, 0.953), (0.9991, 0.184)):
        prediction = [sum(key[i]*state[i][j] for i in range(2)) for j in range(2)]
        residual = [value[j]-a*prediction[j] for j in range(2)]
        updated = [[a*state[i][j]+b*key[i]*residual[j] for j in range(2)] for i in range(2)]
        projection = [sum(key[i]*updated[i][j] for i in range(2)) for j in range(2)]
        for i in range(2):
            for j in range(2):
                erased = sum((float(i == k)-b*key[i]*key[k])*state[k][j] for k in range(2))
                close(updated[i][j], a*erased + b*key[i]*value[j], "left key erasure")
                close(updated[i][j] - key[i]*projection[j],
                      a*(state[i][j]-key[i]*prediction[j]), "projected residual")
        drift = math.hypot(*(updated[i][j]-state[i][j] for i in range(2) for j in range(2)))
        check(drift/frob <= 1-a + b*math.hypot(*residual)/frob, "one-step drift")


def verify_witnesses():
    # In rational arithmetic two orthogonal unit writes from zero produce diag(a,1).
    a = Fraction("0.102")
    state = [[Fraction(0), Fraction(0)] for _ in range(2)]
    for k, v in (((1, 0), (1, 0)), ((0, 1), (0, 1))):
        r = [v[j]-a*sum(state[i][j]*k[i] for i in range(2)) for j in range(2)]
        state = [[a*state[i][j]+k[i]*r[j] for j in range(2)] for i in range(2)]
    check(state == [[a, 0], [0, 1]] and a**3 < Fraction("0.0011"), "fast rank-two witness")
    for rank in range(1, 17):
        spectrum = [1.0]*rank + [0.01]
        truncated = spectrum[:-1] + [0.0]
        q = [0.0]*rank + [1.0]
        signal = math.hypot(*(s*x for s, x in zip(spectrum, q)))
        delta = [s-t for s, t in zip(spectrum, truncated)]
        loss = math.hypot(*(e*x for e, x in zip(delta, q))) / signal
        tail = math.hypot(*delta)/math.hypot(*spectrum)
        alpha = signal / (max(spectrum)*math.hypot(*q))
        check(loss == 1 and tail < 0.01 and loss > tail/alpha, ("orthogonal query", rank))
        close(loss, max(delta)/max(spectrum)/alpha, ("sharp spectral bound", rank))
    # Identical gate and normalization scale: opposite transverse offsets attain the signal gain.
    x, y, eps, gate = (0.03, 0.0001), (0.03, -0.0001), 1e-6, 0.8
    def gated(z):
        scale = gate/math.sqrt(sum(i*i for i in z)/len(z) + eps)
        return tuple(scale*i for i in z)
    gx, gy = gated(x), gated(y)
    close(math.dist(gx, gy)/math.dist(x, y), math.hypot(*gx)/math.hypot(*x), "transverse gain")


def main():
    profile = json.loads((DOCS / "qfn_live_numerical_profile_q4kxl.json").read_text(encoding="utf-8"))
    check(profile["schema"] == "qfn.live_numerical_profile.v1", "profile schema")
    package = profile["package_c_gdn_state_svd_and_qsa_12L"]
    architecture = profile["architecture"]
    layers = sorted(package["gdn_per_layer"].values(), key=lambda row: row["layer"])
    check([row["layer"] for row in layers] == [i for i in range(48) if i % 4 != 3], "36 GDN layers")
    check((architecture["gdn_value_heads"], architecture["gdn_head_dim"]) == (48, 128), "head shape")
    check(package["meta"]["total_gdn_state_matrices"] == 1728, "matrix count")
    replay = package["gdn_replay_verification"]
    for row, independent in zip(layers, replay["per_layer"], strict=True):
        check((row["layer"], row["replay_max_abs_err"], row["replay_rel_l2_err"]) ==
              (independent["layer"], independent["max_abs_err"], independent["rel_l2_err"]),
              ("FP64 replay", row["layer"]))
    check(max(row["replay_max_abs_err"] for row in layers) == replay["max_abs_err_across_36L"]
          == 5.96046e-7, "absolute replay error")
    check(max(row["replay_rel_l2_err"] for row in layers) == replay["max_rel_l2_err_across_36L"]
          == 3.2604e-7, "relative replay error")
    counts = verify_spectra(package, layers, architecture["gdn_value_heads"])
    verify_retrieval(package, counts)
    verify_dynamics(package, layers)
    verify_storage(architecture, counts)
    verify_relative_drift()
    verify_witnesses()
    verify_chunks(package["gdn_dynamics"]["prefill"])
    print("Track 65 checks passed.")


if __name__ == "__main__":
    main()
