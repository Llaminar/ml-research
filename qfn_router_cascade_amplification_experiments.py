#!/usr/bin/env python3
"""Track 62. Recompute from the live Q4_K_XL profile with Python 3.10+ stdlib."""

import itertools
import json
import math
import struct
from fractions import Fraction
from pathlib import Path
from statistics import fmean, median

PROFILE = Path(__file__).resolve().parent / "docs" / "qfn_live_numerical_profile_q4kxl.json"
LAYERS = 48
MODES = (("prefill", "pf", 595), ("decode", "dec", 63))
EPS_KEYS = ("1.1920929e-07", "1e-06", "1e-05", "0.0001", "0.001", "0.01")
QUANTILES = ("min", "p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "max")


def close(actual, expected, *, rel=1e-5, absolute=0.0):
    """The profile typically prints six significant digits per input and per summary."""
    if not math.isclose(actual, expected, rel_tol=rel, abs_tol=absolute):
        raise AssertionError(f"{actual:.12g} differs from {expected:.12g}")


def quantile(xs, p):
    ordered = sorted(xs)
    position = (len(xs) - 1) * p
    index = int(position)
    return ordered[index] + (position - index) * (ordered[math.ceil(position)] - ordered[index])


def ordered_summary(s, size_key, n):
    assert s[size_key] == n and s["min"] <= s["mean"] <= s["max"] and s["std"] >= 0
    assert all(s[a] <= s[b] for a, b in zip(QUANTILES, QUANTILES[1:]))


def compound(p):
    assert 0 <= p < 1
    return -math.expm1(LAYERS * math.log1p(-p))


def sandwich(p):
    return LAYERS * p - math.comb(LAYERS, 2) * p * p, LAYERS * p


def compound_layers(ps):
    """Heterogeneous independent product, with the pair-corrected union lower bound."""
    assert len(ps) == LAYERS and all(0 <= p < 1 for p in ps)
    total = math.fsum(ps)
    pairs = math.fsum(p * q for p, q in itertools.combinations(ps, 2))
    risk = -math.expm1(math.fsum(math.log1p(-p) for p in ps))
    assert total - pairs - 1e-14 <= risk <= total + 1e-14
    lo, hi = sandwich(fmean(ps))
    assert lo - 1e-14 <= compound(fmean(ps)) <= hi + 1e-14
    return risk


def router_audit(b):
    static = b["static_weights"]["router_static_48L"]
    assert [x["layer"] for x in static] == list(range(48))
    for x in static:
        close(x["stable_rank"], (x["frob_norm"] / x["sigma_max"]) ** 2, rel=2e-5)
    for key, value in (("stable_rank", 3.126295), ("pair_cos_max", .963915),
                       ("pair_diff_norm_min", .2718055), ("pair_diff_norm_p50", 1.01679)):
        close(median(x[key] for x in static), value)
    mtp = next(t for t in b["static_weights"]["mtp_blk48_static"]["tensors"]
               if t["name"] == "blk.48.ffn_gate_inp.weight")
    assert mtp["dims"] == [2560, 512]
    close(mtp["svd"]["stable_rank"], 2.80436)
    close(mtp["svd"]["kappa"], 173.573)
    law = b["router_prefill"]["asymptotic_flip_law"]
    margin = b["router_prefill"]["margin_delta_10_11"]
    for key in ("1e-2", "1e-3"):
        close(margin["frac_lt_" + key] / float(key), law["f_delta_zero_plus_lt_" + key],
              absolute=.0005)
    close(law["E_sigma_gap_unit"], .5693)
    slope = law["c1_theory_per_layer"]
    calc = law["f_delta_zero_plus_lt_1e-2"] * law["E_sigma_gap_unit"] / math.sqrt(2 * math.pi)
    close(calc, slope, absolute=.0003)
    close(48 * slope, law["c48_theory_48L"], absolute=.005)
    close(law["asymp_1ulp_1L"], slope * 2**-23, rel=.0002)
    close(law["asymp_1ulp_48L"], 48 * slope * 2**-23, rel=.0002)
    assert all(3.56 < c < 3.58 and 171 < 48 * c < 171.4 for c in (calc, slope))
    print(f"Slopes: rounded inputs {calc:.7f}, {48*calc:.5f}; profile {slope}, {48*slope:.4f}")
    print("mode   epsilon       model  [quadratic, linear]   separate product    observed  MC in model band")
    observed = {"prefill": (0, .0000262605, .00147059, .0131828, .160058, .834821),
                "decode": (0, 0, 0, .0133929, .153522, .856647)}
    for mode, short, count in MODES:
        router = b["router_" + mode]
        rows = router["per_layer"]
        assert [r["layer"] for r in rows] == list(range(48))
        assert router["tokens_per_layer"] == count and router["total_token_layers"] == count * 48
        margins = router["margin_delta_10_11"]
        ordered_summary(margins, "n", count * 48)
        for key in ("1e-3", "1e-2"):
            counts = 0
            for r in rows:
                assert r["M"] == count and 0 < r["margin_p10"] <= r["margin_p50"] <= r["margin_p90"]
                nhit = r["margin_lt_" + key] * count
                close(nhit, round(nhit), absolute=.0004)
                counts += round(nhit)
            close(counts / (count * 48), margins["frac_lt_" + key])
        # Capture regression values for pooled quantiles unavailable from per-layer medians.
        anchors = ((1.22846e-6, .000639045, .0030913, .00626325, .0169644, .0419433,
                    .08449, .144151, .191603, .304073, 1.04644) if short == "pf" else
                   (2.70864e-5, .000621806, .00317368, .00631707, .0176874, .0434508,
                    .0876174, .154546, .21176, .338301, .631141))
        for key, value in zip(QUANTILES, anchors):
            close(margins[key], value)
        fractions = [margins["frac_lt_" + key] for key in ("1e-4", "1e-3", "1e-2", "1e-1")]
        assert fractions == sorted(fractions)
        for fraction in fractions:
            nhit = fraction * count * 48
            close(nhit, round(nhit), absolute=.015)
        rates = router["perturbation_flip_rates"]
        assert set(rates) == set(EPS_KEYS)
        for key, expected in zip(EPS_KEYS, observed[mode]):
            stats = rates[key]
            for family, aggregate, mean_key in (
                ("mc", "compounded_48L_independent", "per_layer_mc_mean"),
                ("ana", "compounded_48L_analytical", "per_layer_analytical_mean"),
            ):
                rates_l = [r[family + "_flip_rate"][key] for r in rows]
                close(fmean(rates_l), stats[mean_key], absolute=1e-18)
                close(compound_layers(rates_l), stats[aggregate], absolute=1e-15)
                if family == "mc":
                    lo_union, hi_union = max(rates_l), min(1, math.fsum(rates_l))
                    for label, q in (("p50", .5), ("p90", .9), ("max", 1)):
                        close(quantile(rates_l, q), stats["per_layer_mc_" + label])
            mc = stats["compounded_48L_empirical_mc"]
            close(mc, expected)
            assert lo_union - 1e-7 <= mc <= hi_union + 1e-7
            p = slope * float(key)
            lower, upper = sandwich(p)
            risk = compound(p)
            assert lower <= risk <= upper
            print(f"{short:3} {float(key):10.4g} {risk:11.7f} [{lower:9.6f},{upper:9.6f}]"
                  f" {stats['compounded_48L_independent']:14.8f} {mc:13.8f}  {lower <= mc <= upper}")
    return slope


def head_audit(b, d, slope):
    head = b["final_norm_and_lmhead"]
    steps = head["per_step"]
    assert head["n_total_steps"] == 64 and [s["step"] for s in steps] == list(range(64))
    thresholds, margins, radii = [], [], []
    static = b["static_weights"]["lmhead_static"]
    assert static["shape"] == [248320, d]
    radius50 = -math.expm1(-math.log(2) / 48) / slope
    close(compound(radius50 * slope), .5)
    assert .004 < radius50 < .0041
    print("step  margin      adversarial       iso  iso/router-half")
    for s in steps:
        delta = s["margin_d12"]
        assert s["is_prefill"] == (s["step"] == 0) and s["top1_id"] != s["top2_id"]
        close(s["top1_logit"] - s["top2_logit"], delta, absolute=.0001)
        adv = delta / (s["w1_minus_w2_norm"] * s["h_norm"])
        tau = math.sqrt(d) * adv
        close(adv, s["adv_greedy_flip_rel_eps"], rel=2e-5)
        close(tau, s["iso_1sigma_greedy_flip_rel_eps"], rel=2e-5)
        thresholds.append(tau)
        margins.append(delta)
        # Round outward by more than the precision of the serialized factors.
        radii.append(.9999 * delta / (2 * static["row_norm_max"] * s["h_norm"]))
        print(f"{s['step']:4} {delta:8.5f} {adv:15.8f} {tau:9.5f} {tau/radius50:12.3f}")
    for xs, name in ((margins, "margin_d12"), (thresholds, "iso_1sigma_greedy_flip_rel_eps")):
        summary = head["all_64_lmhead"][name]
        for key, q in (("min", 0), ("p10", .1), ("p50", .5), ("p90", .9), ("max", 1)):
            close(quantile(xs, q), summary[key], rel=2e-5)
    ratios = [t / radius50 for t in thresholds]
    assert 196 < median(ratios) < 201 and sum(100 <= r <= 500 for r in ratios) == 20
    print(f"Half-risk radius {radius50:.9f}; ratio min/median/max"
          f" {min(ratios):.2f}/{median(ratios):.2f}/{max(ratios):.2f}; 20/64 in [100,500]")
    return min(thresholds), radii


def weight_norm_interval(w1, top3):
    """Bounds on E||w||₂ from means of the top weight and top-three mass."""
    lower = math.sqrt(w1**2 + (top3 - w1)**2 / 2 + (1 - top3)**2 / 7)
    return lower, math.sqrt(w1)


def amplification_audit(b, c):
    gdn, qsa = c["gdn_per_layer"], c["qsa_per_layer"]
    q_layers = list(range(3, 48, 4))
    assert sorted(map(int, qsa)) == q_layers
    assert sorted(map(int, gdn)) == sorted(set(range(48)) - set(q_layers))
    replay = {r["layer"]: r for r in c["gdn_replay_verification"]["per_layer"]}
    measured = {}
    for family, layers, field in (("GDN", gdn, "gated_rms_norm_gain_"), ("QSA", qsa, "wo_l2_amp_")):
        print(f"{family} layer   PF p50   DEC p50")
        for key, data in sorted(layers.items(), key=lambda kv: int(kv[0])):
            assert data["layer"] == int(key)
            values = []
            for _, short, count in MODES:
                stats = data[field + short]
                ordered_summary(stats, "count", count)
                values.append(stats["p50"])
                assert stats["min"] > 0
                if family == "GDN":
                    close(data["replay_max_abs_err"], replay[int(key)]["max_abs_err"])
                    close(data["replay_rel_l2_err"], replay[int(key)]["rel_l2_err"])
                    # Cross-check the normalized tensor's independent L2 and RMS summaries.
                    geom = data["gated_rms_norm_cond_" + short]
                    close(geom["l2_norm"]["p50"], math.sqrt(geom["dim"]) * geom["rms"]["p50"])
                else:
                    # Independent L2-to-RMS conversion from dimensions 6144 -> 2560.
                    rms_stretch = data["wo_rms_amp_" + short]["p50"]
                    close(rms_stretch / stats["p50"], math.sqrt(6144 / 2560))
            measured[family, int(key)] = values[0]
            print(f"{int(key):9} {values[0]:9.5f} {values[1]:9.5f}")
    gmed = median(measured["GDN", int(i)] for i in gdn)
    close(gmed, 49.97, absolute=.005)
    close(measured["GDN", 0], 6.11, absolute=.005)
    close(measured["GDN", 46], 205.3, absolute=.05)
    assert min(q_layers, key=lambda i: measured["QSA", i]) == 31
    for i, val in ((3, .770), (31, .189), (47, .709)):
        close(measured["QSA", i], val, absolute=.0005)
    experts = b["swiglu_and_inter_expert_cancellation_8L"]
    assert [r["layer"] for r in experts] == [0, 3, 8, 15, 23, 31, 40, 47]
    body_ratios = []
    print("expert  PF/DEC median cosine, cancellation; PF/DEC mean cosine; PF/DEC E||w||₂ intervals")
    for row in experts:
        layer = row["layer"]
        values = []
        means = []
        weight_bounds = []
        for mode, _, _ in MODES:
            data = row[mode]
            n = data["n_tokens_sampled"]
            cancel = data["inter_expert_cancellation_ratio"]
            cosine = data["inter_expert_pairwise_cos"]
            ordered_summary(cancel, "n", n)
            ordered_summary(cosine, "n", n * math.comb(10, 2))
            assert 0 < cancel["min"] <= cancel["max"] <= 1
            assert -1 <= cosine["min"] <= cosine["max"] <= 1
            dispatch = b["router_" + mode]["per_layer"][layer]
            low, high = weight_norm_interval(dispatch["w1_mean"], dispatch["w13_mean"])
            weight_bounds.append(f"[{low:.4f}, {high:.4f}]")
            if 3 <= layer <= 40:
                assert low <= .37 <= high
                assert .014 <= cosine["mean"] <= .043 and .375 <= cancel["p50"] <= .462
                if mode == "prefill":
                    body_ratios.append(cancel["p50"])
            values.extend([cosine["p50"], cancel["p50"]])
            means.append(cosine["mean"])
        print(f"{layer:6}", " ".join(f"{x:.6f}" for x in values + means), *weight_bounds)
    for mode, _, _ in MODES:
        wc = b["router_" + mode]["weight_concentration"]
        w1 = wc["w1"]["mean"]
        top3 = wc["sum_w1_to_w3"]["mean"]
        # Jensen on the three group means; sum w_i² <= w1 for each normalized row.
        lo, hi = weight_norm_interval(w1, top3)
        assert lo < .37 < hi
        print(f"{mode} pooled feasible E||w||₂ interval [{lo:.5f}, {hi:.5f}], audit benchmark ~0.37")
    return gmed, 1 / measured["QSA", 31], 1 / median(body_ratios)


def witness():
    """Evaluate binary32 fmaf and separate mul+add over their exact rational inputs."""
    # Every rounded result in this fixture lies in [1,2). Its exact binary32 lattice is uniform.
    ulp = Fraction(1, 2**23)
    def binary32_1_to_2(q):
        assert 1 <= q < 2
        return round(q / ulp) * ulp  # Fraction.__round__ breaks midway ties toward even.
    a, c = 1 + ulp, ulp / 2
    product = binary32_1_to_2(a*a)
    split = binary32_1_to_2(product + c)
    fused = binary32_1_to_2(a*a + c)
    def bits(x):
        return struct.unpack(">I", struct.pack(">f", float(x)))[0]
    assert (split, fused) == (1 + 2*ulp, 1 + 3*ulp)
    assert (bits(split), bits(fused)) == (0x3f800002, 0x3f800003)
    def route(x):
        scores = [2]*9 + [5*ulp, 2*(x-1)] + [-1]*501
        return sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:10]
    base, changed = route(split), route(fused)
    assert base == list(range(10)) and changed == list(range(9)) + [10]
    def logits(ids):
        return (0, -math.log(2) - 300 * (10 in ids))
    def log_softmax(z):
        m = max(z)
        logz = m + math.log(sum(math.exp(x-m) for x in z))
        return [x-logz for x in z]
    p, q = map(log_softmax, (logits(base), logits(changed)))
    assert p.index(max(p)) == q.index(max(q)) == 0
    kl = math.fsum(math.exp(x) * (x-y) for x, y in zip(p, q))
    close(kl, 100 - math.log(1.5))
    print(f"binary32 {bits(split):08x} -> {bits(fused):08x}, expert 9 -> 10, greedy 0, KL {kl:.7f} nats")
    # Exhaust all sign patterns. These unequal weights are a fixture independent of the profile.
    w = [.30, .13, .11, .09, .08, .07, .065, .06, .05, .045]
    close(math.fsum(w), 1)
    signal = math.sqrt(math.fsum(x*x for x in w))
    noise_power = fmean(math.fsum(s*x for s, x in zip(signs, w))**2
                        for signs in itertools.product((-1, 1), repeat=10))
    close(math.sqrt(noise_power) / signal, 1)
    close(math.fsum(w) / signal, 1 / signal)


def precision_audit(a, slope, gains, tau, all_row_radii):
    for mode, _, _ in MODES:
        terminal = a["final_norm"][mode + "_geom"]["quant"]
        for name in ("FP16", "BF16", "Q8_0_blk32"):
            print(f"{mode:7} final norm {name:11} {terminal[name]['snr_db_mean']:.2f} dB")
        close(terminal["Q8_0_blk32"]["snr_db_mean"], 42.13 if mode == "prefill" else 41.47)
        for stage, stats in a["category_summary"][mode].items():
            data = [r for r in a["post_proj_" + mode].values() if r["category"] == stage]
            assert len(data) == stats["n_layers"] and stats["fp16_total_overflows"] == 0
            for fmt in ("FP16", "BF16", "Q8_0_blk32"):
                db = [r["quant"][fmt]["snr_db_mean"] for r in data]
                close(fmean(db), stats["snr_db"][fmt]["mean"], absolute=.012)
                print(f"{mode:7} {stage:11} {fmt:11} layer mean {fmean(db):6.2f} dB")
    target = .01 / (48 * slope)
    sites = ("GDN pre-norm", "QSA pre-W_O L31", "routed common bias", "router input")
    print(f"1% linearized risk limit: common relative target {target:.8g}")
    ledger = []
    for stage, gain in zip(sites, (*gains, 1)):
        eps = target / (4 * gain)
        ledger.append(gain * eps)
        print(f"{stage:20} calibration gain {gain:9.4f}   1/4-share input cap {eps:.7g}")
    print("Stage scenarios: effective epsilon / modeled risk if every router sees that scale")
    for stage, gain in zip(sites, (*gains, 1)):
        cells = []
        for db in (73.7, 55.6, 44):
            effective = gain * 10 ** (-db / 20)
            risk = f"{compound(slope * effective):.3%}" if effective <= .01 else "beyond MC grid"
            cells.append(f"{effective:.6g} / {risk}")
        print(f"{stage:20} " + "   ".join(cells))
    close(sum(ledger), target)
    close(48*slope*sum(ledger), .01)
    print("nominal dB | epsilon | 48L model | pair second moment | steps with all-vocabulary certificate")
    for fmt, db, cap, router_max, pair_max in (
        ("FP16", 73.7, .000208, .0357, .000052), ("BF16", 55.6, .00167, .286, .00332),
        ("Q8_0", 44, .00631, .666, .0474), ("Q8_0", 45, .00631, .666, .0474)
    ):
        eps = 10**(-db/20)
        assert eps <= cap and compound(slope * cap) <= router_max and (cap / tau)**2 <= pair_max
        certified = sum(cap < radius for radius in all_row_radii)
        assert certified == {"FP16": 63, "BF16": 52, "Q8_0": 31}[fmt]
        print(f"{fmt:6} {db:4.1f} {eps:.7f} {compound(slope*eps):.7f} {(eps/tau)**2:.8f}"
              f" {certified}/64 at cap {cap}")
    print(f"All-vocabulary sufficient radius across 64 observations: {min(all_row_radii):.8g}")


def main():
    with PROFILE.open(encoding="utf-8") as source:
        profile = json.load(source)
    assert profile["schema"] == "qfn.live_numerical_profile.v1"
    arch = profile["architecture"]
    assert [arch[k] for k in ("n_layers", "hidden_dim_d", "moe_routed_experts", "moe_top_k",
                               "vocab_size")] == [48, 2560, 512, 10, 248320]
    a = profile["package_a_hyperconnections_residuals_ple"]
    b = profile["package_b_moe_router_experts_lmhead"]
    c = profile["package_c_gdn_state_svd_and_qsa_12L"]
    slope = router_audit(b)
    tau, radii = head_audit(b, arch["hidden_dim_d"], slope)
    gains = amplification_audit(b, c)
    witness()
    precision_audit(a, slope, gains, tau, radii)
    print("Track 62 verification passed.")


if __name__ == "__main__":
    main()
