"""Track 67. Recompute the Batch 20 calibrations and exercise the exact models."""

import json
import math
import struct
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "docs/qfn_batch20_outofsample_validation.json"
QSA = tuple(range(3, 48, 4))
INTERIOR = tuple(range(15, 44, 4))
PF_SLOPE = 203.7  # Rounded calibration used in the Lean crossover.
U16 = Fraction(1, 2**11)
U32 = Fraction(1, 2**24)


def check(test, label):
    if not test:
        raise AssertionError(label)


def close(actual, expected, label, *, atol=0.0, rtol=0.0):
    check(math.isclose(actual, expected, abs_tol=atol, rel_tol=rtol),
          f"{label}: {actual!r} vs {expected!r}")


def dot(x, y):
    return math.fsum(a * b for a, b in zip(x, y, strict=True))


def scale(c, x):
    return tuple(c * a for a in x)


def gated(y, w, stabilizer=0.0):
    rms = math.sqrt(dot(y, y) / len(y) + stabilizer)
    return tuple(v * a / rms for v, a in zip(y, w, strict=True))


def jacobian(y, e, w, stabilizer=0.0):
    energy = dot(y, y) + len(y) * stabilizer
    projection = dot(y, e) / energy
    rms = math.sqrt(energy / len(y))
    return tuple(a * (err - projection * v) / rms
                 for a, err, v in zip(w, e, y, strict=True))


def gains(y, e, w):
    out = math.hypot(*gated(y, w))
    derivative = math.hypot(*jacobian(y, e, w))
    return out / math.hypot(*y), (derivative / out) / (math.hypot(*e) / math.hypot(*y))


def verify_geometry():
    y, e, w = (2, -1, 3, 5), (-1, 4, 2, 1), (1, -9, 3, 0.25)
    forward, relative = gains(y, e, w)
    for c in (0.03125, 0.7, 1, 32):
        scaled_forward, scaled_relative = gains(scale(c, y), e, w)
        close(scaled_forward, forward / c, "forward scales inversely", rtol=2e-15)
        close(scaled_relative, relative, "relative scale invariance", rtol=2e-15)
    for stabilizer in (0, 0.125):
        h = 2**-17
        plus = gated(tuple(a + h*b for a, b in zip(y, e)), w, stabilizer)
        minus = gated(tuple(a - h*b for a, b in zip(y, e)), w, stabilizer)
        for left, right, analytic in zip(plus, minus, jacobian(y, e, w, stabilizer)):
            close((left - right) / (2*h), analytic, "central derivative", atol=2e-9)
    check(jacobian(y, scale(-2, y), w) == (0, 0, 0, 0), "radial null")
    check(math.hypot(*jacobian(y, y, w, 0.125)) > 0, "finite stabilizer retains radial term")
    axis, perp = (1, 0), (0, 1)
    close(gains(axis, perp, (3, 3))[1], 1, "uniform orthogonal gain", atol=1e-15)
    close(gains(axis, perp, (1, 8))[1], 8, "anisotropic witness", atol=1e-14)
    cos_theta = dot(y, e) / (math.hypot(*y) * math.hypot(*e))
    effective = math.hypot(*(a*b for a, b in zip(w, y))) / math.hypot(*y)
    check(relative <= max(map(abs, w)) / effective * math.sqrt(1 - cos_theta**2),
          "anisotropic angle envelope")

    # Exact finite ensemble in right singular coordinates, including a null direction.
    sigmas = (0, Fraction(1, 4), 2, 3)
    signs = list(product((-1, 1), repeat=len(sigmas)))
    output_energy = sum(sum((s*v)**2 for s, v in zip(sigmas, x)) for x in signs)
    input_energy = sum(sum(v*v for v in x) for x in signs)
    sigma_sq = sum(s*s for s in sigmas) / len(sigmas)
    check(output_energy / input_energy == sigma_sq > 1, "isotropic energy law")
    check(math.sqrt(sigma_sq) / sigmas[1] > 1 / sigmas[1], "reciprocal benchmark")


def verify_router(block):
    print("Router       M     gap p50    density      c1      c48      MC 48L (%)")
    for mode, size, prose_gap, gap, density, c1, c48, flips in (
        ("prefill", 554, 0.0419, 0.0346, 18.77, 4.244, 203.7, (2.03, 20.46, 89.41)),
        ("decode",  31, 0.0435, 0.0391, 18.28, 3.978, 190.9, (1.71, 16.63, 88.31)),
    ):
        row = block[mode]
        check(row["M"] == size and row["d1011_p50"] < prose_gap, mode + " sample and tightening")
        close(row["d1011_p50"], gap, mode + " gap", atol=0.00005)
        f0 = row["frac_lt_1e-2"] / 0.01
        close(f0, row["f0_lt_1e-2"], mode + " density calculation", atol=1e-4)
        close(f0, density, mode + " density", atol=0.005)
        slope = f0 * row["E_sigma_gap_unit"] / math.sqrt(2 * math.pi)
        close(slope, row["c1_theory"], mode + " analytic slope", atol=0.00002)
        close(48 * slope, row["c48_theory"], mode + " 48-layer slope", atol=0.001)
        close(slope, c1, mode + " displayed c1", atol=0.0005)
        close(row["c48_theory"], c48, mode + " displayed c48", atol=0.05)
        mc = []
        for epsilon, display in zip(("0.0001", "0.001", "0.01"), flips):
            trial = row["flips"][epsilon]
            rate = trial["48L_emp"]
            per_layer = trial["1L_mc"]
            check(per_layer <= rate <= min(1, 48 * per_layer) + 1e-6,
                  mode + " token union bounds")
            close(100 * rate, display, mode + " MC frequency", atol=0.005)
            mc.append(f"{100 * rate:.2f}")
        print(f"{mode:8} {size:5d}    {row['d1011_p50']:.4f}      {f0:.2f}"
              f"    {slope:.3f}    {row['c48_theory']:.1f}      {' / '.join(mc)}")
    close(100 * (block["prefill"]["c48_theory"] / 171.2 - 1), 19, "PF vs prose", atol=0.1)


def verify_gdn(block):
    rows = block["per_layer"]
    check(set(rows) == {f"L{i:02d}" for i in range(48) if i not in QSA}, "36 GDN layers")
    summary = block["summary_36L_prefill"]
    forward = [r["fwd_norm_ratio_p50"] for r in rows.values()]
    for value, key, expected in ((median(forward), "med", 79.45),
                                 (min(forward), "min", 26.12), (max(forward), "max", 271.83)):
        close(value, summary[f"fwd_norm_ratio_p50_{key}"], "forward " + key, atol=0.005)
        close(value, expected, "forward calibration " + key, atol=0.005)
    check((rows["L00"]["fwd_norm_ratio_p50"], rows["L46"]["fwd_norm_ratio_p50"])
          == (min(forward), max(forward)), "forward endpoints")
    print(f"GDN PF, median of 36 layer forward medians {median(forward):.2f}x")
    for style, low, high, mid in (("FP16", 1.0013, 1.3925, 1.0878), ("Q8_0", 1.186, 6.2052, 2.0396)):
        gains_by_layer = []
        for layer, row in rows.items():
            r = row[style + "_err"]
            for quantile in ("p50", "p90"):
                close(r["rel_gain_lin_" + quantile], r["rel_gain_nl_" + quantile],
                      f"{layer} {style} {quantile} nonlinear check", rtol=0.003)
            gains_by_layer.append(r["rel_gain_lin_p50"])
        for actual, expected in zip((min(gains_by_layer), max(gains_by_layer), median(gains_by_layer)),
                                    (low, high, mid)):
            close(actual, expected, style + " layer statistics", atol=0.000051)
        close(mid, summary[style + "_rel_gain_p50_med"], style + " summary", atol=0.00005)
        print(f"  {style:5} relative median {mid:.3f}x, layer range [{low:.4f}, {high:.4f}]")
    close(rows["L00"]["Q8_0_err"]["rel_gain_lin_p90"], 16.4725, "L00 tail")
    svd = summary["Rank16_SVD_exact_d0_6L"]
    sampled = {k: r["Rank16_SVD_exact_d0"] for k, r in rows.items() if "Rank16_SVD_exact_d0" in r}
    check(set(sampled) == {"L00", "L08", "L16", "L24", "L36", "L44"}, "exact SVD layers")
    check(sum(r["n_heads"] for r in sampled.values()) == svd["n_heads"] == 247, "exact SVD heads")
    for q, expected in (("p50", 1.7752), ("p90", 5.9675)):
        close(svd["rel_lin_" + q], expected, "exact SVD " + q)
        close(svd["rel_lin_" + q], svd["rel_nl_" + q], "SVD nonlinear " + q, atol=0.0013)
    slow = svd["by_regime"]["slow"]
    check((slow["n_heads"], slow["in_rel_err_p50"], slow["out_rel_err_p50"])
          == (146, 0.0525, 0.1445), "slow SVD absolute relative errors")
    print("  Exact rank-16 SVD, 247 heads in six layers: p50 1.7752x, p90 5.9675x")


def verify_qsa(group):
    reference_fp16 = (0.000889273, 0.000677047, 0.000856585, 0.00100388,
                      0.00130373, 0.00082357, 0.000713035, 0.00100787)
    reference_q8 = (0.0190051, 0.0178279, 0.0209275, 0.0256324,
                    0.0275825, 0.0224489, 0.0212862, 0.0229566)
    print("L31               1/cO    FP16 gain    Q8 gain    Q8 input %    Q8 output %")
    for corpus, pf, dec in (("prompt595", 595, 15), ("heldout", 554, 31)):
        rows = group["track62_qsa_wo_" + corpus]["per_layer"]
        check(set(rows) == {str(i) for i in QSA}, corpus + " 12 QSA layers")
        for phase, size in (("prefill", pf), ("decode", dec)):
            stretches = {"FP16": [], "Q8_0": []}
            for layer_id in QSA:
                layer = rows[str(layer_id)]
                row = layer[phase]
                label = f"{corpus} {phase} L{layer_id:02d}"
                check(layer["layer"] == layer_id and row["rows"] == size, label + " rows")
                spectrum = layer["W_O_spectral"]
                iso = spectrum["frob_norm"] / math.sqrt(6144)
                close(iso, spectrum["s_iso"], label + " RMS singular stretch", rtol=6e-6)
                inv_c = row["inv_c_O"]["p50"]
                close(row["iso_theory_gain_siso_over_cO"]["p50"], iso * inv_c,
                      label + " spectral gain", rtol=1e-5)
                spectral_gain = row["adv_gain_wspec_over_cO"]["p50"]
                close(spectral_gain, spectrum["sigma_max"] * inv_c,
                      label + " worst-direction gain", rtol=1e-5)
                errors = row["errors"]
                close(errors["isotropic_pre_wo"]["s_stretch"]["p50"], iso,
                      label + " sampled isotropic stretch", rtol=0.009)
                fp16, q8 = errors["fp16_post_gate"], errors["q8_0_post_gate"]
                for style, err in (("FP16", fp16), ("Q8_0", q8)):
                    stretches[style].append(err["s_stretch"]["p50"])
                    gain = err["rel_gain_s_over_cO"]["p50"]
                    close(gain / inv_c, err["ratio_realized_vs_1overcO_p50"],
                          label + style + " ratio to unit-stretch benchmark", rtol=1e-5)
                    if layer_id in INTERIOR:
                        check(err["s_stretch"]["p50"] > 1 and gain > inv_c, label + style + " super-unit")
                if layer_id == 3:
                    check(q8["s_stretch"]["p50"] < 1, label + " Q8 bookend")
                if layer_id == 31:
                    print(f"{corpus:9} {phase:7} {inv_c:6.3f}     "
                          f"{fp16['rel_gain_s_over_cO']['p50']:6.3f}     "
                          f"{q8['rel_gain_s_over_cO']['p50']:6.3f}       "
                          f"{100*q8['input_rel_l2']['p50']:6.3f}         "
                          f"{100*q8['output_rel_l2']['p50']:6.3f}")
                    # Match each statistic to its own population and reference.
                    if (corpus, phase) == ("prompt595", "prefill"):
                        close(inv_c, 5.30, label + " reciprocal", atol=0.005)
                        close(row["verify_rel_l2_err"], 0.026948, label + " live replay residual")
                    ref = {("prompt595", "prefill"): (6.09, 5.85, 2.728),
                           ("prompt595", "decode"): (5.79, 5.55, 2.637),
                           ("heldout", "prefill"): (6.25, 6.05, 2.758),
                           ("heldout", "decode"): (6.55, 6.44, 2.850)}
                    fg, qg, out_pct = ref[corpus, phase]
                    close(fp16["rel_gain_s_over_cO"]["p50"], fg, label + " FP16", atol=0.005)
                    close(q8["rel_gain_s_over_cO"]["p50"], qg, label + " Q8", atol=0.005)
                    close(100*q8["output_rel_l2"]["p50"], out_pct, label + " Q8 output", atol=0.0005)
                    if (corpus, phase) == ("heldout", "prefill"):
                        close(100*q8["input_rel_l2"]["p50"], 0.456, label + " Q8 input", atol=0.0005)

            # Rounded envelope across *all* 12 layer medians (including L03).
            endpoints = {
                ("prompt595", "prefill"): (1.06929, 1.25378, 0.957920, 1.11063),
                ("prompt595", "decode"): (1.05499, 1.24308, 0.961981, 1.10268),
                ("heldout", "prefill"): (1.06195, 1.23604, 0.955734, 1.10620),
                ("heldout", "decode"): (1.05401, 1.22829, 0.954920, 1.10633),
            }
            extrema = tuple(f(stretches[style]) for style in ("FP16", "Q8_0") for f in (min, max))
            check(extrema == endpoints[corpus, phase], f"{corpus} {phase} stretch range")

    rows = group["track62_qsa_wo_heldout"]["per_layer"]
    print("Interior PF    Q8 out %   FP16 out %   max transfer at 1% (Q8 / FP16)   FP32 cast bound (ppm)")
    for layer_id, ref16, ref8 in zip(INTERIOR, reference_fp16, reference_q8, strict=True):
        errors = rows[str(layer_id)]["prefill"]["errors"]
        f = errors["fp16_post_gate"]["output_rel_l2"]["p50"]
        q = errors["q8_0_post_gate"]["output_rel_l2"]["p50"]
        check(0 < f == ref16 < q == ref8, f"L{layer_id} precision crossover calibration")
        fp32_bound = float(U32) * rows[str(layer_id)]["prefill"]["adv_gain_wspec_over_cO"]["p50"]
        check(fp32_bound < f, f"L{layer_id} spectral FP32 input-cast envelope")
        print(f"  L{layer_id}          {100*q:.3f}       {100*f:.4f}           "
              f"{0.01/(PF_SLOPE*q):.6f} / {0.01/(PF_SLOPE*f):.5f}              {1e6*fp32_bound:.3f}")
    check(INTERIOR[reference_q8.index(max(reference_q8))] ==
          INTERIOR[reference_fp16.index(max(reference_fp16))] == 31, "binding layer")


def rounded(x, code):
    return struct.unpack(">" + code, struct.pack(">" + code, x))[0]


def verify_embedding():
    count = 0
    for exponent in range(-14, 16):
        for m in range(-255, 256):
            value = math.ldexp(m, exponent - 7)
            shifted = math.ldexp(8 * m, exponent - 10)
            check(abs(8 * m) < 2**11 and value == shifted == rounded(value, "e"),
                  f"binary16 embedding m={m}, e={exponent}")
            # A binary32 encoding with its low 16 bits zero is on the BF16 lattice.
            bits = int.from_bytes(struct.pack(">f", value), "big")
            check(bits & 0xffff == 0, "BF16 lattice")
            count += 1
    check(count == 15330, "signed exponent/significand pairs")
    for sign in (-1, 1):
        for e in range(-14, 16):
            for m in (1024, 1025, 1535, 2046):
                x = math.ldexp(sign * (m + 0.5), e - 10)
                check(abs(rounded(x, "e") - x) <= 2**-11 * abs(x), "nearest normal tie")
    print(f"BF16 -> FP16: {count:,} signed lattice pairs, all exact.")


def verify_collective(peer_rate):
    # Dyadic test inputs and FP results are exactly representable as Python Fractions.
    values = (1, 2**-24, 2**-11, -1, -2**-12, 3, 1.5, 2**-13, -0.25)
    for code, u in (("e", U16), ("f", U32)):
        saw_rounding = False
        for n in range(2, len(values) + 1):
            for sequence in (values[:n], values[:n][::-1]):
                serial = sequence[0]
                for v in sequence[1:]:
                    serial = rounded(serial + v, code)
                tree = list(sequence)
                while len(tree) > 1:
                    pairs = [rounded(a + b, code) for a, b in zip(tree[::2], tree[1::2])]
                    tree = pairs + (tree[-1:] if len(tree) % 2 else [])
                mass = sum(abs(Fraction(v)) for v in sequence)
                exact = sum(map(Fraction, sequence))
                for result in (serial, tree[0]):
                    saw_rounding |= Fraction(result) != exact
                    check(abs(Fraction(result) - exact) <= (n - 1) * u * mass, "reduction bound")
        check(saw_rounding, f"nonzero rounding exercised for {code}")
    check(U32 == U16 / 8192, "precision ratio")
    print("PeerPush    M=1 bytes    PF595 bytes    single-hop token flips (554-token replay)")
    for m, expected in ((1, 5120), (595, 3046400)):
        half, single = m * 2560 * 2, m * 2560 * 4
        check(half == expected and single == 2*half, f"PeerPush wire M={m}")
    for name, width, flips in (("FP16", 2, f"{peer_rate:.2%}"), ("FP32", 4, "0% (reference)")):
        print(f"{name:6}     {2560*width:7,d}    {595*2560*width:11,d}    {flips}")
    for k in range(97):
        budget = (96-k)*U16 + k*U32
        check(budget == 96*U16 - k*(U16-U32), "mixed addition budget")
        check((96-k)*5120 + k*10240 == (96+k)*5120, "mixed wire frontier")
    # At a 1% tolerance the exact startup threshold is 99 FP16 serializations.
    for b in (5120, 3046400):
        for startup in (0, 98*b, 99*b, 100*b):
            ratio = Fraction(startup + 2*b, startup + b)
            check((ratio <= Fraction(101, 100)) == (startup >= 99*b), "latency crossover")


def verify_cuda(audit, tokens):
    layers = tokens * 48
    check(layers == 26592, "CUDA denominator")
    for path, rel, db, count, rate in (("x16_w16", 2.299e-5, 92.8, 23, 0.0415),
                                       ("x32_w16", 1.29e-7, 137.8, 0, 0.0)):
        close(audit[path + "_rel_rms"], rel, path + " logit residual")
        close(-20 * math.log10(rel), audit[path + "_snr_db"], path + " SNR", atol=0.05)
        check(audit[path + "_snr_db"] == db and audit[path + "_layer_flips"] == count,
              path + " SNR and layer flips")
        close(audit[path + "_token_48L_flip_rate"], rate, path + " token frequency")
        close(count / tokens, rate, path + " inferred distinct affected tokens", atol=0.00005)
        print(f"{path}: {count}/{layers:,} token-layers, {count}/{tokens} tokens, {db:.1f} dB")
    close(36 / tokens, audit["allreduce_fp16_single_hop_token_flip_rate"],
          "FP16 PeerPush 36 affected tokens", atol=0.00005)
    check(audit["prefill_unchecked_fmaf_sites"] == 11, "P0 contraction sites")
    print("FP16 PeerPush: 36/554 tokens (6.50%) for one hop; FP32 self-reference 0%.")
    print("PF slope-equivalent epsilons (X16 / FP16 PeerPush): "
          f"{23/tokens/PF_SLOPE:.7f} / {36/tokens/PF_SLOPE:.7f}")


def main():
    with DATA.open(encoding="utf-8") as source:
        data = json.load(source)
    check(data["schema"] == "qfn.batch20_oos_validation.v1", "validation schema")
    capture = data["heldout_capture"]
    check((capture["prefill_tokens"], capture["decode_steps"]) == (554, 31), "held-out capture")
    verify_geometry()
    verify_router(data["track63_rocm_l47_kld_and_track62_heldout_router"]["track62_heldout_router"])
    verify_gdn(data["track64_and_track62_gated_rms_norm_jacobian"]["track62_gated_rmsnorm_jacobian"])
    verify_qsa(data["track65_live_wy_head_stability_and_track62_qsa_wo_stretch"])
    verify_embedding()
    cuda = data["cuda_track62_audit_and_track63_65_silicon_summaries"]
    audit = cuda["track62_cuda_router_x16_vs_x32_heldout_26592"]
    verify_cuda(audit, capture["prefill_tokens"])
    verify_collective(audit["allreduce_fp16_single_hop_token_flip_rate"])
    print("Track 67 verification passed.")


if __name__ == "__main__":
    main()
