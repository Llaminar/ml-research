"""Track 64. Check the recorded QFN capture and exact synthetic rounding controls."""

import json
import math
import struct
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import fmean

PROFILE = Path(__file__).resolve().parent / "docs" / "qfn_live_numerical_profile_q4kxl.json"
B = 32
D = 2560
SITES = tuple(f"L{i:02}_{branch}" for i in range(48) for branch in ("attn", "ffn"))
FAMILIES = ("GDN_o_proj", "QSA_o_proj", "MoE_FFN")
Q8, INT8 = "Q8_0_blk32", "INT8_pertok"


def near(value, expected, tolerance=1e-9):
    if not math.isclose(value, expected, rel_tol=0, abs_tol=tolerance):
        raise AssertionError(f"{value} differs from {expected} by more than {tolerance}")


def db(ratio):
    return 10 * math.log10(ratio)


def block_gain(d, hot_blocks, maximum, background):
    hot_lanes = hot_blocks * B
    assert 0 < hot_lanes <= d and 0 <= background <= maximum and maximum > 0
    return (d * maximum**2 /
            (hot_lanes * maximum**2 + (d - hot_lanes) * background**2))


def check_states(package, phase, tokens):
    states = package[f"hc_state_{phase}"]
    assert set(states) == {"H0_expand", *SITES, "H48_post_L47"}
    for site, state in states.items():
        assert state["T"] == tokens, site
        sv = state["sv_norm_mean"]
        assert len(sv) == 4 and sv[0] == 1 and sorted(sv, reverse=True) == sv and sv[-1] >= 0
        assert len(state["branch_l2_mean"]) == 4 and min(state["branch_l2_mean"]) > 0
        assert 1 <= state["stable_rank_mean"] <= state["eff_rank"]["mean"] <= 4
        assert 0.25 <= state["top1_energy_mean"] <= state["top2_energy_mean"] <= 1
        if "cos_matrix_mean" in state:
            cos = state["cos_matrix_mean"]
            assert len(cos) == 4 and all(len(row) == 4 for row in cos)
            for i, row in enumerate(cos):
                near(row[i], 1)
                for j, cosine in enumerate(row):
                    assert -1 <= cosine <= 1
                    near(cosine, cos[j][i])
            near(fmean(cos[i][j] for i in range(4) for j in range(i)),
                 state["mean_offdiag_cos"]["mean"], 0.00006)
    pf = phase == "prefill"
    landmarks = ("H0_expand", "L00_ffn", "L01_attn", "L31_ffn", "L47_ffn", "H48_post_L47")
    ranks = [states[site]["eff_rank"]["mean"] for site in landmarks]
    expected = ((1, 1.5194, 1.5031, 3.1718, 1.806, 1.858) if pf else
                (1, 1.5021, 1.2305, 3.1144, 1.7968, 1.8241))
    assert tuple(ranks) == expected
    assert max(states, key=lambda key: states[key]["eff_rank"]["mean"]) == "L31_ffn"
    assert states["H0_expand"]["sv_norm_mean"] == [1, 0, 0, 0]
    assert states["L00_ffn"]["sv_norm_mean"][2:] == [0, 0]
    near(states["L31_ffn"]["cond"]["mean"], 2.949 if pf else 3.347)
    for layer in (15, 23, 31, 43):
        for branch in ("attn", "ffn"):
            cos = states[f"L{layer:02}_{branch}"]["cos_matrix_mean"]
            assert all(-0.14 < cos[2][j] < 0.07 for j in (0, 1, 3))
    if pf:
        cos = states["L31_attn"]["cos_matrix_mean"]
        assert [round(cos[2][j], 3) for j in (0, 1, 3)] == [-0.103, -0.087, -0.120]
    print(f"{phase:7} 98 states, landmark effective ranks {ranks}")


def check_mean_gap(geom, d):
    """Test compatibility with a one-hot-block envelope using independent crest data."""
    quant = geom["quant"]
    gap = quant[Q8]["snr_db_mean"] - quant[INT8]["snr_db_mean"]
    # For actual block maxima A_g, sum(x_i²) <= B sum(A_g²).
    # The ideal scale-power ratio is at most min(G, crest²) per token.
    # Concavity of log gives the corresponding mean-dB upper bound.
    ceiling = min(db(block_gain(d, 1, 1, 0)), 20 * math.log10(geom["crest"]["mean"]))
    assert 0 < gap <= ceiling, (d, gap, ceiling)
    assert quant["FP16"]["overflow_count"] == 0
    for name in (Q8, INT8, "FP16"):
        q = quant[name]
        near(-20 * math.log10(q["rel_l2_max"]), q["snr_db_min"], 0.015)
    return gap


def check_operators(package, phase, tokens):
    pf = phase == "prefill"
    ops = package[f"hc_operators_{phase}"]
    post = package[f"post_proj_{phase}"]
    assert set(ops) == set(post) == set(SITES)
    for site in SITES:
        gate = ops[site]["w_pre_sig"]
        write = ops[site]["w_post"]
        jac = ops[site]["effective_J_signed"]
        assert 0 < gate["g_logit_dynamic_rel_l2"] < 1 and 0 < gate["sig_dynamic_rel_l2"] < 1
        assert min(gate[k] for k in ("within_tok_channel_std", "across_tok_std")) > 0
        near(fmean(gate["branch_mean"]), gate["w_pre_sum_over_4_branches_mean"], 0.00002)
        assert len(write["branch_mean"]) == 4 and 0 <= write["min"] <= write["max"] <= 2
        assert all(0 <= x <= 2 for x in write["branch_mean"])
        near(sum(write["branch_mean"]), write["sum_mean"], 0.00003)
        assert write["w_post_dynamic_rel_l2"] > 0 and max(write["branch_std_over_tok"]) > 0
        # rho(I+E) <= 1 + ||E||_F survives averaging over tokens.
        assert 1 <= jac["rho_mean"] <= 1 + jac["frob_J_minus_I_mean"] + 0.00002
        assert jac["mean_matrix_cond"] >= 1
        geom = post[site]
        layer = int(site[1:3])
        family = ("MoE_FFN" if site.endswith("ffn") else
                  "QSA_o_proj" if layer % 4 == 3 else "GDN_o_proj")
        assert geom["T"] == tokens and geom["category"] == family
        check_mean_gap(geom, D)

    fields = (("w_pre_sig", "g_logit_dynamic_rel_l2"), ("w_pre_sig", "sig_dynamic_rel_l2"),
              ("w_post", "w_post_dynamic_rel_l2"), ("w_post", "sum_mean"),
              ("effective_J_signed", "rho_mean"), ("effective_J_signed", "frob_J_minus_I_mean"),
              ("effective_J_signed", "mean_matrix_cond"))
    means = [fmean(row[group][key] for row in ops.values()) for group, key in fields]
    expected = ((0.44122, 0.25208, 0.27333, 1.34491, 1.002635, 0.004524, 1.004389) if pf else
                (0.44160, 0.25836, 0.29019, 1.37563, 1.002307, 0.004227, 1.004043))
    for value, ref in zip(means, expected):
        near(value, ref, 0.000005)
    near(max(row["effective_J_signed"]["rho_mean"] for row in ops.values()),
         1.07344 if pf else 1.06705)
    if pf:
        assert ops["L31_attn"]["w_post"]["branch_mean"] == [0.61502, 0.00663, 0.00014, 0.00255]
    print(f"{phase:7} 96 operators, logit/sig/write relL2, write sum, rho/F-defect/kappa",
          " ".join(f"{x:.5f}" for x in means))

    expected_steps = (0.286, 0.168, 0.202) if pf else (0.295, 0.209, 0.223)
    expected_shares = (0.737, 0.691, 0.596) if pf else (0.734, 0.691, 0.601)
    expected_cos = (-0.007, -0.203, 0.083) if pf else (-0.029, -0.193, 0.068)
    family_snr = ((44.06, 37.06), (44.08, 37.66), (44.96, 39.68)) if pf else (
        (44.10, 37.23), (44.20, 38.17), (44.95, 39.62))
    for n, family in enumerate(FAMILIES):
        sites = [s for s in SITES if post[s]["category"] == family]
        summary = package["category_summary"][phase][family]
        assert len(sites) == summary["n_layers"] == (36, 12, 48)[n]
        step = fmean(ops[s]["w_post"]["trunk_update_ratio_mean"] for s in sites)
        share = fmean(max(ops[s]["w_post"]["branch_mean"]) / ops[s]["w_post"]["sum_mean"]
                      for s in sites)
        cosine = fmean(post[s]["cos_vs_hread"]["mean"] for s in sites)
        near(step, expected_steps[n], 0.0005)
        near(share, expected_shares[n], 0.0005)
        near(cosine, expected_cos[n], 0.0005)
        near(cosine, summary["cos_vs_hread_mean"], 0.00002)
        near(fmean(post[s]["update_ratio_vs_hread"]["mean"] for s in sites),
             summary["update_ratio_mean"], 0.00011)
        near(max(post[s]["excess_kurtosis"]["max"] for s in sites),
             summary["excess_kurtosis_max"], 0.0011)
        assert summary["fp16_total_overflows"] == 0
        for name in ("FP16", "BF16", Q8, INT8):
            q = summary["snr_db"][name]
            near(q["mean"], fmean(post[s]["quant"][name]["snr_db_mean"] for s in sites), 0.011)
            near(q["min"], min(post[s]["quant"][name]["snr_db_min"] for s in sites), 0.011)
        quant = summary["snr_db"]
        assert (quant[Q8]["mean"], quant[INT8]["mean"]) == family_snr[n]
        near(quant["FP16"]["mean"], 73.7, 0.05)
        layers = [set(post[s]["top16_channels"]) for s in sites]
        freq = Counter(ch for layer in layers for ch in layer)
        persisted = package["layer_persistence"][phase][family]
        assert all(freq[ch] == count for ch, count in persisted["most_frequent_top16_channels"])
        near(fmean(len(a & b) / len(a | b) for a, b in zip(layers, layers[1:])),
             persisted["adjacent_layer_top16_jaccard_mean"], 0.00006)
        print(f"  {family:10} step {step:.3f}, dominant share {share:.3f}, cos {cosine:+.3f}, "
              f"Q8/INT8 {quant[Q8]['mean']:.2f}/{quant[INT8]['mean']:.2f} dB")
    if pf:
        sums = [fmean(ops[s]["w_post"]["sum_mean"] for s in SITES if s.endswith(branch))
                for branch in ("ffn", "attn")]
        near(sums[0], 2.033, 0.001)
        near(sums[0] / sums[1], 3.10, 0.01)
        cats = package["category_summary"][phase]
        near(cats["QSA_o_proj"]["update_ratio_mean"] / cats["MoE_FFN"]["update_ratio_mean"], 8, 0.1)
        for site, kurt, lower in (("L44_attn", 938.644, 17.53), ("L26_ffn", 819.456, 18.86)):
            geom = post[site]
            near(geom["excess_kurtosis"]["max"], kurt)
            q = geom["quant"]
            near(q[Q8]["snr_db_min"] - q[INT8]["snr_db_min"], lower)
            print(f"  {site} worst-INT8 token gain >= {lower:.2f} dB, site max kurtosis {kurt}")


def check_ple_final(package, phase, tokens):
    pf = phase == "prefill"
    ple = package["ple_layer1"][phase]
    pre, after = ple["pre_ple_H_state"], ple["post_ple_H_state"]
    assert after == package[f"hc_state_{phase}"]["L01_attn"]
    assert pre["sv_norm_mean"][-1] == 0 < min(after["sv_norm_mean"])
    near(pre["eff_rank"]["mean"], 1.1613 if pf else 1.1398)
    assert pre["eff_rank"]["mean"] < after["eff_rank"]["mean"]
    assert pre["mean_offdiag_cos"]["mean"] > after["mean_offdiag_cos"]["mean"]
    total = ple["ple_norm_ratio_vs_H"]["mean"]
    near(total, 0.486 if pf else 0.375, 0.0005)
    near(ple["gated_norm_ratio_vs_H"], 0.035 if pf else 0.023, 0.0006)
    assert 0.98 < ple["conv_act_norm_ratio_vs_H"] / total <= 1
    geom = ple["ple_total_geom"]
    final = package["final_norm"][f"{phase}_geom"]
    assert geom["T"] == final["T"] == tokens
    for key, expected in (("crest", 38.752 if pf else 48.498),
                          ("excess_kurtosis", 1048.53 if pf else 1852.77)):
        near(geom[key]["mean"], expected)
    if pf:
        near(geom["crest"]["max"], 54.513)
        near(geom["excess_kurtosis"]["max"], 2450.78)
    near(geom["top8_energy_mean"], 0.59158 if pf else 0.85918)
    assert {192, 728, 951} <= {ch % D for ch in geom["top8_channels"]}
    persist = package["layer_persistence"][phase]["Trunk_mean4"]
    assert persist["n_layers"] == 48
    assert dict(persist["most_frequent_top16_channels"])[951] == (35 if pf else 36)
    assert persist["global_top8_channels_by_energy"][:2] == [192, 951]
    near(persist["adjacent_layer_top16_jaccard_mean"], 0.681 if pf else 0.6576)
    assert final["top8_channels"][0] == 2187
    near(final["top8_channel_energy_fracs"][0], 0.10291 if pf else 0.12111)
    for row, d, pair in ((geom, 4*D, (41.22, 24.08) if pf else (40.83, 22.30)),
                         (final, D, (42.13, 29.71) if pf else (41.47, 28.63))):
        gap = check_mean_gap(row, d)
        assert tuple(row["quant"][name]["snr_db_mean"] for name in (Q8, INT8)) == pair
        if d == 4*D:
            # Global top channels have unequal amplitudes. Treating all eight as
            # equal token maxima would give an empirical gap above the model ceiling.
            occupied = len({ch // B for ch in row["top8_channels"]})
            assert occupied == 8 and db(block_gain(d, occupied, 1, 0)) < gap
        print(f"  {'PLE' if d == 4*D else 'FINAL_NORM'} {pair[0]:.2f}/{pair[1]:.2f} dB, "
              f"gap {gap:.2f} dB, single-block ceiling {db(d / B):.2f} dB")


def check_static(package):
    static = package["static_hc_gguf"]
    assert set(static["inject_weights"]) == set(SITES)
    sampled = static["down_up_rep"]
    assert len(sampled) == 16
    for direction, bounds in (("down", (141.09, 251.00)), ("up", (81.66, 181.23))):
        ranks, floors = [], []
        for row in sampled.values():
            ranks.append(row[f"{direction}_eff_rank"])
            s1, s10, s64 = (row[f"{direction}_s{k}"] for k in (1, 10, 64))
            assert s1 >= s10 >= s64 > 0
            floors.append(math.sqrt(64 - 16) * s64)
        assert (min(ranks), max(ranks)) == bounds
        print(f"16 sampled hc_{direction} matrices, erank {min(ranks):.2f}..{max(ranks):.2f}, "
              f"rank-16 Frobenius floor >= {min(floors):.2f}")
    assert sampled["L03_ffn"]["up_eff_rank"] == 81.66
    taps = static["ple_conv1d"]
    assert taps["shape"] == [4*D, 4]
    near(taps["tap_rms"][-1]**2 / sum(x*x for x in taps["tap_rms"]), 0.97989, 0.00001)


def quantize(values, group_size, half_scale=False):
    """Symmetric nearest INT8 with absmax/127 and ties away from zero.

    As in reference Q8_0, select codes using the original scale, store the
    block scale as binary16 for reconstruction. Synthetic scales are dyadic.
    """
    assert len(values) % group_size == 0
    decoded = []
    for start in range(0, len(values), group_size):
        group = values[start:start + group_size]
        step = max(map(abs, group)) / 127
        saved = struct.unpack("<e", struct.pack("<e", step))[0] if half_scale else step
        for x in group:
            code = int(math.copysign(math.floor(abs(x) / step + 0.5), x)) if step else 0
            assert -127 <= code <= 127
            decoded.append(code * saved)
    return decoded


def split_experiment(d, spikes):
    """Analytically counted SSE, independently compared to encode/decode of every lane."""
    groups = d // B
    hot = {i // B for i in spikes}
    k, h = len(spikes), len(hot)
    large, small, body = 127, Fraction(127, 128), Fraction(127, 256)
    x = [float(body) * (-1)**i for i in range(d)]
    for g in range(groups):
        anchor = next(i for i in range(g*B, (g+1)*B) if i not in spikes)
        x[anchor] = float(small)
    for i in spikes:
        x[i] = float(large)
    payload = [0.0 if i in spikes else z for i, z in enumerate(x)]
    split = quantize(payload, d, half_scale=True)
    for i in spikes:
        split[i] = struct.unpack("<e", struct.pack("<e", x[i]))[0]
    token, block = quantize(x, d), quantize(x, B, half_scale=True)
    observed = [Fraction(math.fsum((a-b)**2 for a, b in zip(x, y))) for y in (token, block, split)]
    body_count = d - k - groups
    hot_body = h*(B-1) - k
    # A cold midpoint misses by 1/256. A hot midpoint rounds to zero.
    cold_error = Fraction(1, 256)**2
    anchor_error = (1 - small)**2
    predicted = (body_count*body**2 + groups*anchor_error,
                 hot_body*body**2 + h*anchor_error + (body_count-hot_body)*cold_error,
                 body_count*cold_error)
    assert tuple(observed) == predicted and observed[0] > observed[1] > observed[2] > 0
    assert all(split[i] == x[i] for i in spikes)

    scales = [max(map(abs, x[g*B:(g+1)*B])) for g in range(groups)]
    block_budget = h*B*large**2 + (d-h*B)*small**2
    assert B * sum(Fraction(s)**2 for s in scales) == block_budget
    ideal = block_gain(d, h, Fraction(large), small)
    assert Fraction(d*large**2, block_budget) == ideal
    split_budget = (d-k)*small**2
    assert block_budget - split_budget == h*B*(large**2-small**2) + k*small**2
    for coeff in (Fraction(1, 4*127**2), Fraction(1, 12*127**2)):
        assert (coeff*d*large**2) / (coeff*block_budget) == ideal
    actual = db(observed[0] / observed[1]), db(observed[1] / observed[2])
    model = db(ideal), db(block_budget / split_budget)
    near(sum(actual), db(predicted[0] / predicted[2]))
    print(f"d={d:5} K={k} hot blocks={h}, token-to-block/block-to-split dB: "
          f"codec {actual[0]:.3f}/{actual[1]:.3f}, model {model[0]:.3f}/{model[1]:.3f}")


def sharp_absmax_controls():
    """Attain the two separate deterministic SSE suprema in the bounded-vector class."""
    spikes = {192, 193, 728}
    hot = {i // B for i in spikes}
    for m in (Fraction(127, 128), Fraction(127, 1024)):
        # M = 127 makes the token step one; both choices of m/127 fit binary16.
        t = min(m, Fraction(1, 2))
        token_witness = [127.0 if i in spikes else float(t) for i in range(D)]
        block_witness = token_witness.copy()
        for g in range(D // B):
            if g not in hot:
                start = g*B
                block_witness[start:start+B] = [float(m)] + [float(m/254)] * (B-1)
        token_out = quantize(token_witness, D)
        block_out = quantize(block_witness, B, half_scale=True)
        token_max = (D-len(spikes)) * t**2
        block_max = ((len(hot)*B-len(spikes)) * t**2
                     + (D//B-len(hot)) * (B-1) * (m/254)**2)
        assert Fraction(math.fsum((x-y)**2 for x, y in zip(token_witness, token_out))) == token_max
        assert Fraction(math.fsum((x-y)**2 for x, y in zip(block_witness, block_out))) == block_max
        assert token_max / block_max != block_gain(D, len(hot), Fraction(127), m)


def synthetic_controls():
    sharp_absmax_controls()
    for d, spikes in ((D, {2187}), (D, {192, 728, 951}), (D, {192, 193, 194}),
                      (4*D, {2752, 728, 3511})):
        split_experiment(d, spikes)
    assert block_gain(D, 1, 1, 1) == 1
    near(db(block_gain(D, 1, 1, 0)), 19.03089987, 1e-8)
    ratios = [block_gain(D, 1, r, 1) for r in (1, 2, 8, 128, 4096)]
    assert all(a < b for a, b in zip(ratios, ratios[1:])) and ratios[-1] < 80
    # Equal maxima in every block give identical grids and a nonzero error control.
    flat = [1.0 if i % B == 0 else 0.5 for i in range(D)]
    assert quantize(flat, D, True) == quantize(flat, B, True) != flat
    grid = [0.0] * D
    grid[2187] = 127.0
    assert quantize(grid, D) == quantize(grid, B, True) == grid
    near(10240 * 0.592**2 / 8 - 3, 445.59392)
    # Equal-magnitude energy on the selected eight lanes attains Cauchy–Schwarz there.
    vals = [1, -1]*4 + [0]*(4*D-8)
    e = sum(v*v for v in vals)
    assert sum(v**4 for v in vals) * 8 == e**2
    print("Flat grids, exactly representable spike, contrast ceiling and fourth moment passed.")


def main():
    with PROFILE.open(encoding="utf-8") as handle:
        profile = json.load(handle)
    assert profile["schema"] == "qfn.live_numerical_profile.v1"
    arch = profile["architecture"]
    assert (arch["hc_streams_K"], arch["hidden_dim_d"], arch["hc_flattened_dim"],
            arch["hc_read_bottleneck_rank"], arch["n_layers"]) == (4, D, 4*D, 320, 48)
    assert arch["hc_trunk_mixing_matrix_M"].startswith("I_4 (strictly identity")
    assert arch["ple_layers"] == [1] and arch["qsa_layers"] == list(range(3, 48, 4))
    replay = profile["capture"]["cross_verification"]
    assert replay["hc_write_block_vs_branch_out_max_diff"] == replay["final_norm_vs_lmhead_in_max_diff"] == 0
    package = profile["package_a_hyperconnections_residuals_ple"]
    assert package["meta"]["ple_layers"] == [1]
    check_static(package)
    for phase, tokens in (("prefill", 595), ("decode", 63)):
        check_states(package, phase, tokens)
        check_operators(package, phase, tokens)
        check_ple_final(package, phase, tokens)
    synthetic_controls()
    print("Guardrails 1, 2 and 6 passed.")


if __name__ == "__main__":
    main()
