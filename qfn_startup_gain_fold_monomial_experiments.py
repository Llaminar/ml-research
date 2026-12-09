"""Track 71. Reproduce survey statistics, K32 experiments and rounding witnesses."""

import itertools
import json
import math
import random
import struct
from fractions import Fraction
from pathlib import Path
from statistics import median

DOCS = Path(__file__).resolve().parent / "docs"
BLOCK = 32
QSA = tuple(range(3, 48, 4))
GDN = tuple(i for i in range(48) if i not in QSA)


def close(actual, expected, *, rel=1e-10, abs_tol=0.0):
    if not math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_tol):
        raise AssertionError(f"expected {expected}, observed {actual}")


def read_capture(filename):
    with (DOCS / filename).open(encoding="utf-8") as stream:
        return json.load(stream)


def verify_hc(live):
    arch = live["architecture"]
    a = live["package_a_hyperconnections_residuals_ple"]
    sites = {f"L{i:02}_{kind}" for i in range(48) for kind in ("attn", "ffn")}
    weights = a["static_hc_gguf"]["norm_weights"]
    assert set(weights) == sites | {"output_hc"}
    for row in weights.values():
        branches = row["branch_rms"]
        assert len(branches) == 4 and min(branches) > 0
        close(max(branches) / min(branches), row["branch_rms_ratio"], abs_tol=0.00008)
    ratios = [w["branch_rms_ratio"] for w in weights.values()]
    assert (min(ratios), median(ratios), max(ratios)) == (1.0052, 2.1818, 5.7457)
    assert weights["L00_ffn"]["branch_rms"] == [0.44065, 0.59973, 2.53184, 0.46218]
    assert weights["L01_attn"]["branch_rms_ratio"] == 3.7668
    final = live["package_b_moe_router_experts_lmhead"]["static_weights"]["output_hc_norm_static"]
    close(math.sqrt(sum(v*v for v in weights["output_hc"]["branch_rms"]) / 4),
          final["rms"], abs_tol=0.00001)
    assert (final["min"], final["max"]) == (0.632812, 13.375)
    close(final["max"] / final["min"], 21.1, abs_tol=0.05)

    for phase, tokens in (("prefill", 595), ("decode", 63)):
        states = a[f"hc_state_{phase}"]
        for name in ("H0_expand", "L00_attn"):
            row = states[name]
            assert row["T"] == tokens and row["sv_norm_mean"] == [1, 0, 0, 0]
            assert row["mean_offdiag_cos"]["mean"] == row["stable_rank_mean"] == 1
            assert len(set(row["branch_l2_mean"])) == 1
        assert states["L00_ffn"]["eff_rank"]["mean"] > 1
        operators = a[f"hc_operators_{phase}"]
        assert set(operators) == sites
        for op in operators.values():
            assert op["w_pre_sig"]["g_logit_dynamic_rel_l2"] > 0
            assert op["w_post"]["w_post_dynamic_rel_l2"] > 0
    k, width, rank = (arch[key] for key in
                      ("hc_streams_K", "hidden_dim_d", "hc_read_bottleneck_rank"))
    assert (k, width, rank, arch["hc_flattened_dim"]) == (4, 2560, 320, k * width)
    small = (rank + k) * width * 4
    assert (k * small, small) == (13271040, 3317760)
    print(f"HC: {len(weights)} gains, branch RMS ratios {min(ratios):.4f} / "
          f"{median(ratios):.4f} / {max(ratios):.4f}; final channel span "
          f"{final['max']/final['min']:.3f}x; entrance {k*small:,} -> {small:,} bytes")
    return final["max"]


def verify_gdn(live, held):
    arch = live["architecture"]
    a = live["package_a_hyperconnections_residuals_ple"]
    rows = live["package_c_gdn_state_svd_and_qsa_12L"]["gdn_per_layer"]
    jac = held["track64_and_track62_gated_rms_norm_jacobian"]["track62_gated_rmsnorm_jacobian"]
    layers, summary = jac["per_layer"], jac["summary_36L_prefill"]
    assert tuple(a["meta"]["gdn_layers"]) == GDN and set(map(int, rows)) == set(GDN)
    assert set(layers) == {f"L{i:02}" for i in GDN}
    heads, width = arch["gdn_value_heads"], arch["gdn_head_dim"]
    assert (arch["gdn_layers"], heads, width) == (len(GDN), 48, 128)
    ops = len(GDN) * heads * width
    assert ops == 221184
    for i in GDN:
        layer, r = rows[str(i)], layers[f"L{i:02}"]
        assert sum(layer["head_regime_counts_pf_med_lam"].values()) == heads
        assert layer["gated_rms_norm_gain_pf"]["count"] == 595
        assert 0 < r["Q8_0_err"]["rel_gain_lin_p50"] <= r["wc_rel_gain_bound_p50"]
    bounds = [r["wc_rel_gain_bound_p50"] for r in layers.values()]
    realized = [r["Q8_0_err"]["rel_gain_lin_p50"] for r in layers.values()]
    close(median(bounds), summary["wc_rel_gain_bound_p50_med"], abs_tol=0.00501)
    assert summary["wc_rel_gain_bound_p50_med"] == 6.03
    assert [min(realized), max(realized)] == summary["Q8_0_rel_gain_p50_range"] == [1.186, 6.2052]
    close(median(realized), summary["Q8_0_rel_gain_p50_med"])
    close(median(realized), 2.0396)
    zero = layers["L00"]
    close(median(r["fwd_norm_ratio_p50"] for r in layers.values()), 79.45, abs_tol=0.00501)
    assert (summary["fwd_norm_ratio_p50_med"], zero["fwd_norm_ratio_p50"]) == (79.45, 26.12)
    assert (zero["wc_rel_gain_bound_p50"], zero["wc_rel_gain_bound_p90"],
            zero["Q8_0_err"]["rel_gain_lin_p90"]) == (12.01, 28.81, 16.4725)
    print(f"GDN: {ops:,} multiplies/token; bound p50 6.03x; Q8 directional "
          f"{min(realized):.3f} / {median(realized):.4f} / {max(realized):.4f}x")


def verify_qsa(live, held):
    c = live["package_c_gdn_state_svd_and_qsa_12L"]["qsa_per_layer"]
    group = held["track65_live_wy_head_stability_and_track62_qsa_wo_stretch"]
    ref = group["track62_qsa_wo_prompt595"]["per_layer"]
    ho = group["track62_qsa_wo_heldout"]["per_layer"]
    assert tuple(live["architecture"]["qsa_layers"]) == QSA
    assert set(c) == set(ref) == set(ho) == set(map(str, QSA))
    spectra = []
    print("Held-out QSA PF     stable rank    condition    s_iso      c_O     Q8 gain")
    for i in QSA:
        k = str(i)
        row, spec = ho[k], ho[k]["W_O_spectral"]
        assert row["layer"] == c[k]["layer"] == ref[k]["layer"] == i
        assert spec == ref[k]["W_O_spectral"]
        close((spec["frob_norm"]/spec["sigma_max"])**2, spec["stable_rank"], rel=6e-6)
        close(spec["sigma_max"]/spec["sigma_min"], spec["cond"], rel=6e-6)
        close(spec["frob_norm"]/math.sqrt(6144), spec["s_iso"], rel=6e-6)
        close(c[k]["wo_l2_amp_pf"]["p50"], ref[k]["prefill"]["c_O"]["p50"], abs_tol=0.0002)
        pf = row["prefill"]
        q = pf["errors"]["q8_0_post_gate"]
        close(pf["inv_c_O"]["p50"] * spec["s_iso"], pf["iso_theory_gain_siso_over_cO"]["p50"],
              rel=1e-5)
        spectra.append(spec)
        print(f"L{i:02}                 {spec['stable_rank']:8.3f}     {spec['cond']:8.4f}"
              f"   {spec['s_iso']:7.5f}  {pf['c_O']['p50']:7.5f}"
              f"   {q['rel_gain_s_over_cO']['p50']:7.5f}")
    for key, bounds in (("stable_rank", (154.306, 560.384)), ("cond", (10.6931, 25.3362))):
        values = [s[key] for s in spectra]
        assert (min(values), max(values)) == bounds
    assert ho["31"]["W_O_spectral"]["s_iso"] == 1.09659
    assert ho["31"]["prefill"]["c_O"]["p50"] == 0.183746
    print("L31 corpus/phase   FP16 gain    Q8 gain   Q8 input %   Q8 output %")
    for label, row, count, expected in (
        ("595 PF", ref["31"]["prefill"], 595, (6.09081, 5.84767, 0.00466121, 0.0272845)),
        ("595 DEC", ref["31"]["decode"], 15, (5.79372, 5.54863, 0.00470301, 0.0263698)),
        ("HO PF", ho["31"]["prefill"], 554, (6.25207, 6.04821, 0.00456295, 0.0275825)),
        ("HO DEC", ho["31"]["decode"], 31, (6.5468, 6.44292, 0.00448521, 0.0285045)),
    ):
        errors = row["errors"]
        fp = errors["fp16_post_gate"]["rel_gain_s_over_cO"]["p50"]
        q = errors["q8_0_post_gate"]
        gain, inp, out = (q[key]["p50"] for key in ("rel_gain_s_over_cO", "input_rel_l2",
                                                    "output_rel_l2"))
        assert row["rows"] == count and (fp, gain, inp, out) == expected
        print(f"{label:16} {fp:9.5f}  {gain:9.5f}  {100*inp:11.5f}  {100*out:12.5f}")
    assert ref["31"]["prefill"]["verify_rel_l2_err"] == 0.026948
    assert ho["31"]["prefill"]["errors"]["fp16_post_gate"]["output_rel_l2"]["p50"] == 0.00130373


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def q8_block(values):
    """Q8_0 reference arithmetic: float32 absmax/127, roundf codes, stored FP16 scale."""
    if len(values) != BLOCK:
        raise ValueError("Q8_0 requires exactly 32 lanes")
    x = [f32(v) for v in values]
    scale = f32(max(map(abs, x)) / 127)
    inv = f32(1 / scale) if scale else 0.0
    stored = struct.unpack("<e", struct.pack("<e", scale))[0]
    codes = []
    for v in x:
        u = f32(v * inv)
        magnitude = math.floor(abs(u) + 0.5)
        codes.append(-magnitude if u < 0 else magnitude)
    assert all(-127 <= k <= 127 for k in codes)
    return scale, [stored * k for k in codes]


def pack(values):
    return [v for start in range(0, len(values), BLOCK)
            for v in q8_block(values[start:start + BLOCK])[1]]


def dot(row, x):
    return math.fsum(w*a for w, a in zip(row, x, strict=True))


def squared_error(x, y):
    return math.fsum((a-b)**2 for a, b in zip(x, y, strict=True))


def snr(signal_power, noise_power):
    return 10 * math.log10(signal_power / noise_power)


def check_fold_obstruction(m):
    flat = [1.0] * BLOCK
    folded = [m, *flat[1:]]
    before, qflat = q8_block(flat)
    after, qfold = q8_block(folded)
    close(after / before, m, rel=1e-7)
    close((after / before)**2, m*m, rel=1e-7)
    assert squared_error(folded[1:], qfold[1:]) > squared_error(flat[1:], qflat[1:])
    step = Fraction(107, 8) / 127
    assert round(1 / step) == 9 and 1 - 9 * step == Fraction(53, 1016)
    print(f"Single spike {m}: step ratio {after/before:.6f}, ideal squared budget {m*m:.6f}x; "
          f"stored-scale quiet SSE {squared_error(flat[1:], qflat[1:]):.9g} -> "
          f"{squared_error(folded[1:], qfold[1:]):.9g}")


def maxima(values, width):
    assert len(values) % width == 0
    return sorted(max(values[i:i + width]) for i in range(0, len(values), width))


def check_permutations():
    def compare(scales, shuffled, width):
        best = maxima(sorted(scales), width)
        observed = maxima(shuffled, width)
        assert all(a <= b for a, b in zip(best, observed, strict=True))
        for power in (1, 2, 3):
            assert sum(x**power for x in best) <= sum(x**power for x in observed)

    # Ties and a zero exercise the weak order at block boundaries.
    small = (7, 1, 0, 7, 3, 2)
    for layout in itertools.permutations(small):
        compare(small, layout, 2)
    rng = random.Random(71032)
    for groups in (1, 3, 32):
        scales = [rng.randrange(257) for _ in range(BLOCK * groups)]
        shuffled = scales.copy()
        for _ in range(128):
            rng.shuffle(shuffled)
            compare(scales, shuffled, BLOCK)
    print("Order statistics: 720 exhaustive six-lane layouts and 384 seeded K32 layouts passed")


def tensor_snr(original, quantized):
    power = sum(dot(v, v) for v in original)
    noise = sum(squared_error(v, z) for v, z in zip(original, quantized, strict=True))
    return snr(power, noise)


def compare_layouts(m):
    """Identical real operator, row signs and input tokens across the four strategies."""
    rng = random.Random(7122)
    gains = [m if j % BLOCK == 0 else 1.0 for j in range(BLOCK**2)]
    rows = [[rng.choice((-1, 1)) for _ in gains] for _ in range(16)]
    inputs = [[rng.uniform(-1, 1) for _ in gains] for _ in range(24)]
    weighted = [[w*g for w, g in zip(row, gains, strict=True)] for row in rows]
    outputs = [dot(row, x) for x in inputs for row in weighted]
    natural = list(range(len(gains)))
    balanced = [math.sqrt(g) for g in gains]
    sorted_order = sorted(natural, key=balanced.__getitem__)
    results = {}
    print("K32 strategy      weight SNR   activation SNR    output SNR (dB)")
    for name, d, order in (("unfolded", gains, natural), ("full fold", [1]*len(gains), natural),
                           ("balanced", balanced, natural), ("sorted balanced", balanced, sorted_order)):
        w = [[row[j] / d[j] for j in order] for row in weighted]
        x = [[d[j] * token[j] for j in order] for token in inputs]
        qw, qx = [pack(row) for row in w], [pack(v) for v in x]
        measured = [dot(row, token) for token in qx for row in qw]
        for token_id, token in enumerate(x):
            for row_id, row in enumerate(w):
                close(dot(row, token), outputs[token_id*len(rows) + row_id], abs_tol=3e-13)
        results[name] = (tensor_snr(w, qw), tensor_snr(x, qx),
                         snr(dot(outputs, outputs), squared_error(measured, outputs)))
        print(f"{name:16} " + "   ".join(f"{v:12.5f}" for v in results[name]))
    assert results["full fold"][0] < results["unfolded"][0]
    assert results["balanced"][2] > results["full fold"][2]
    assert results["sorted balanced"][2] > results["balanced"][2]
    assert results["sorted balanced"][1] > results["balanced"][1] + 3
    assert results["sorted balanced"][2] > results["unfolded"][2] + 3


def scattered_spikes():
    # The 32 intermediate channels fill one sorted block. Its FP16 scale is exact.
    eps = Fraction(1, 16*31)
    x = [0.] * BLOCK**2
    for g in range(BLOCK):
        x[g*BLOCK] = 127.
        x[g*BLOCK+1] = float(eps) if g else 127/16
    for background in (0., 1.):
        scales = [13.375 if j % BLOCK == 0 else background for j in range(BLOCK**2)]
        scattered_cost = sum(v*v for v in maxima(scales, BLOCK))
        sorted_cost = sum(v*v for v in maxima(sorted(scales), BLOCK))
        assert sorted_cost == 13.375**2 + 31 * background**2
        assert scattered_cost - BLOCK * background**2 == BLOCK * (sorted_cost - BLOCK * background**2)
    packed = sorted(x)
    before, after = squared_error(x, pack(x)), squared_error(packed, pack(packed))
    assert (Fraction(1, 16)**2 + 31 * eps**2) / (31 * eps**2) == BLOCK
    close(before/after, BLOCK)
    recovery = snr(dot(x, x), after) - snr(dot(x, x), before)
    close(recovery, 10 * math.log10(BLOCK))
    print(f"Scattered Q8_0 witness: SSE {before:.10g} -> {after:.10g}, SNR +{recovery:.5f} dB")


def check_cancellation():
    c = 23/125
    t = c*c - 1
    rows = ((1, t), (0, math.sqrt(1 - t*t)))
    output = [sum(w) for w in rows]
    for j in (0, 1):
        close(math.hypot(*(w[j] for w in rows)), 1)
    signal = dot(output, output)
    close(math.sqrt(signal/2), c)
    for p in itertools.permutations(range(2)):
        for d in ((1., 1.), (0.125, 8.), (1.5, 0.2), (7., 7.)):
            w = [[row[j]/v for j, v in zip(p, d, strict=True)] for row in rows]
            for observed, original in zip([dot(r, d) for r in w], output, strict=True):
                close(observed, original)
            relative = absolute = 0.
            for signs in itertools.product((-1, 1), repeat=2):
                rel = [s*v for s, v in zip(signs, d, strict=True)]
                relative += sum(dot(r, rel)**2 for r in w) / 4
                absolute += sum(dot(r, signs)**2 for r in w) / 4
            close(math.sqrt(relative / signal), 1/c)
            assert (absolute / signal) * (dot(d, d) / 2) >= (1/c)**2 - 1e-10
    print(f"Unit columns: c_O = {c:.3f}, independent-relative-error RMS gain {1/c:.6f}x")


def check_reassociation():
    def fold(values):
        acc = 0.
        for value in values:
            acc = f32(acc + value)
        return acc
    h = 2**24
    dots = ([h, 1, -h] + [0]*29, [h, -h, 1] + [0]*29)
    assert sum(dots[0]) == sum(dots[1]) == 1
    w = 9227469/8388608
    words = [struct.pack(">f", x).hex() for x in
             (fold(dots[0]), fold(dots[1]), f32(w * f32(w*3)), f32(f32(w*w) * 3))]
    assert words == ["00000000", "3f800000", "406851ed", "406851ec"]
    print("Binary32 K32 order / gain fold:", *words)


def main():
    live = read_capture("qfn_live_numerical_profile_q4kxl.json")
    held = read_capture("qfn_batch20_outofsample_validation.json")
    assert held["model"].startswith(live["model"])
    m = verify_hc(live)
    verify_gdn(live, held)
    verify_qsa(live, held)
    check_fold_obstruction(m)
    check_permutations()
    compare_layouts(m)
    scattered_spikes()
    check_cancellation()
    check_reassociation()


if __name__ == "__main__":
    main()
