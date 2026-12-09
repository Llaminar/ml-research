#!/usr/bin/env python3
"""Track 69. Verify recorded state timings, exact byte laws and rounded recurrences."""

import json
import math
import struct
from fractions import Fraction
from pathlib import Path


DATA = Path(__file__).resolve().parent / "docs" / "qfn_batch20_outofsample_validation.json"
LIVE = "track65_live_wy_head_stability_and_track62_qsa_wo_stretch"
CUDA = "cuda_track62_audit_and_track63_65_silicon_summaries"
REGIMES = ("fast", "mid", "slow")
HEADS = 36 * 48
DIM = 128
FP32_BYTES = HEADS * DIM**2 * 4


def expect(label, actual, expected):
    if actual != expected:
        raise AssertionError(f"{label}: got {actual!r}, expected {expected!r}")


def require(label, condition):
    if not condition:
        raise AssertionError(label)


def check_regimes(live):
    stability = live["track65b_stability_and_crossover"]
    matrix = stability["transition_matrix_p595_to_heldout"]
    expect("median transitions", matrix, [[237, 29, 0], [2, 711, 45], [0, 22, 682]])
    fast, mid, slow = row_counts = tuple(map(sum, matrix))
    held_counts = tuple(map(sum, zip(*matrix)))
    expect("head total", sum(row_counts), HEADS)
    expect("outgoing transitions",
           [stability[k] for k in ("fast_to_mid", "fast_to_slow", "mid_to_slow",
                                   "slow_to_fast", "slow_to_mid")],
           [matrix[0][1], matrix[0][2], matrix[1][2], matrix[2][0], matrix[2][1]])
    agree = Fraction(sum(matrix[i][i] for i in range(3)), HEADS)
    expect("median agreement", round(agree, 6), stability["agreement_frac"])
    excursions = stability["excursions"]
    for prompt, counts, maximum in (("prompt595", row_counts, "p595"),
                                    ("heldout", held_counts, "heldout")):
        buckets = live[f"track65a_{prompt}_C64"]["head_counts_by_med_lam"]
        expect(prompt, tuple(buckets[k] for k in ("fast_lt_0p5", "mid_0p5_to_0p99",
                                                  "slow_ge_0p99")), counts)
        expect(f"{prompt} slow visit", excursions[f"{maximum}_max_ge_0p99"],
               buckets["heads_max_lam_ge_0p99"])
    union = excursions["union_max_ge_0p99"]
    strict = excursions["strict_max_lt_0p5_both"]
    visit_mid = excursions["p595_mid_with_heldout_max_ge_0p99"]
    visit_fast = excursions["p595_fast_with_heldout_max_ge_0p99"]
    expect("visits and strictly fast", (union, strict, visit_mid, visit_fast), (1331, 67, 611, 11))
    expect("complement of union", excursions["strict_max_lt_0p99_both"], HEADS - union)
    expect("both prompts reach 0.99", excursions["p595_max_ge_0p99"] +
           excursions["heldout_max_ge_0p99"] - union, 1228)
    percentages = [Fraction(100*n, d) for n, d in
                   ((matrix[0][1], fast), (matrix[1][2], mid), (union, HEADS),
                    (strict, HEADS), (visit_mid, mid), (visit_fast, fast))]
    expect("tenths of one percent", [round(10*x) for x in percentages],
           [109, 59, 770, 39, 806, 41])
    print(f"Median transitions {matrix}, agreement {float(100*agree):.3f}%")
    print(f"Slow visits {union}/{HEADS}, strictly fast {strict}/{HEADS}, "
          f"held-out slow visits from prompt595 mid {visit_mid}/{mid} and fast {visit_fast}/{fast}")
    return row_counts


def check_payload_and_work(live, counts):
    fast, mid, slow = counts
    strat = Fraction(slow*DIM**2 + mid*2*32*DIM + fast*2*2*DIM, HEADS*DIM**2)
    adaptive = Fraction((fast+mid)*2 + slow*4, HEADS*4)
    expect("stratified payload", strat, Fraction(17461, 27648))
    expect("adaptive payload", adaptive, (1 + Fraction(slow, HEADS))/2)
    expect("ideal adaptive speedup", 1/adaptive, Fraction(27, 19))
    require("dense half wins against oracle bytes", Fraction(1, 2) < strat)
    ledger = live["track65b_stability_and_crossover"]["per_head_crossover"]
    dense = ledger["dense"]
    expect("dense FLOPs / read+write bytes / AI",
           (dense["flops"], dense["bytes_rw"], dense["ai"]),
           (7*DIM**2, 8*DIM**2, Fraction(7, 8)))
    brand = ledger["lowrank"]["r32_K1"]
    expect("rank-32 ledger", (brand["flops"], brand["bytes_rw"]), (1021068, 65792))
    intensity = Fraction(brand["flops"], brand["bytes_rw"])
    expect("reported Brand intensity", round(intensity, 4), brand["ai"])
    work_ratio = Fraction(brand["flops"], dense["flops"])
    print(f"Payload fractions FP16 1/2, zero-SVD {strat}, adaptive {adaptive}. "
          f"K1 r32 work {float(work_ratio):.3f}x, AI {float(intensity):.4f} FLOP/B")
    return adaptive


def check_us_rows(label, rows, fields, expected):
    """Pin every timing in integer microseconds. JSON times are exact decimal milliseconds."""
    expect(f"{label} configurations", set(rows), set(expected))
    for name, values in expected.items():
        expect(f"{label} {name}", tuple(1000*rows[name][f] for f in fields), values)


def check_sm86(cuda, adaptive):
    rows = cuda["sm86_gdn_state_ms"]
    fields = ("dense_fp32", "t65_brand_svd", "t65_0svd_oracle", "dense_fp16")
    check_us_rows("sm86", rows, fields, {
        "TP2_M1": (137, 602, 80, 71), "TP1_B1": (273, 1156, 153, 140),
        "TP1_B8": (2183, 9458, 1163, 1108), "TP1_B16": (4366, 18940, 2317, 2215),
        "TP1_B32": (8729, 37896, 4626, 4428), "TP1_B64": (17463, 75807, 9255, 8854),
    })
    for name, row in rows.items():
        fp32, brand, oracle, fp16 = (row[k] for k in fields)
        expect(f"{name} measured modes", set(row), set(fields) |
               ({"adaptive_fp16_slow_fp32"} if name == "TP1_B64" else set()))
        require(f"{name} timing order", fp16 < oracle < fp32 < brand)
        require(f"{name} Brand/dense", Fraction(42, 10) < brand/fp32 < Fraction(44, 10))
        print(f"{name:8s} Brand/FP32 {float(brand/fp32):.3f}x, FP32/FP16 "
              f"{float(fp32/fp16):.3f}x, FP16 saving {float(fp32-fp16):.3f} ms")
    last = rows["TP1_B64"]
    fp32, fp16 = last["dense_fp32"], last["dense_fp16"]
    mixed = last["adaptive_fp16_slow_fp32"]
    expect("mixed B64 µs", 1000*mixed, 12357)
    expect("savings in µs", tuple(1000*t for t in (fp32-fp16, fp32-mixed,
                                                   last["t65_0svd_oracle"]-fp16)),
           (8609, 5106, 401))
    model_error = 1 - (fp32/mixed)*adaptive
    expect("adaptive relative gap (% in thousandths)", round(100000*model_error), 552)
    fp32_resident = 64*FP32_BYTES
    expect("resident bytes at B64", (fp32_resident, fp32_resident//2, fp32_resident*adaptive),
           (7247757312, 3623878656, 5100273664))
    expect("effective B64 streaming bandwidth (GB/s)",
           (round(Fraction(2*fp32_resident, 10**6)/fp32),
            round(Fraction(fp32_resident, 10**6)/fp16)), (830, 819))
    # Illustrative 1 ms kernel-saving target. A scheduler must measure end-to-end overhead.
    for name, saving in (("dense", fp32-fp16), ("adaptive", fp32-mixed)):
        gain = saving/64
        first = math.ceil(1/gain)
        expect(f"{name} affine threshold", first, {"dense": 8, "adaptive": 13}[name])
        for batch in range(1, 65):
            expect(f"{name} threshold at {batch}", batch*gain >= 1, batch >= first)
    for batch in (1, 8, 16, 32, 64):
        row = rows[f"TP1_B{batch}"]
        expect(f"measured FP16 1 ms gate B{batch}",
               row["dense_fp32"] - row["dense_fp16"] >= 1, batch >= 8)
    print(f"B64 mixed {float(fp32/mixed):.4f}x vs ideal {float(1/adaptive):.4f}x, "
          f"relative gap {float(100*model_error):.3f}%")


def check_cpu_mi50(live):
    cpu = live["cpu_xeon6238r_28c_socket0_measured"]
    check_us_rows("Xeon", cpu, ("dense_fp32", "r2_svd", "r16_svd", "r32_svd", "t65_mix"),
                  {"B1_1728h_ms": (1962, 97, 2202, 12472, 6289)})
    xeon = cpu["B1_1728h_ms"]
    expect("Xeon DRAM GB/s", xeon["dram_gbs"], Fraction("115.4"))
    cpu_ratio = xeon["t65_mix"]/xeon["dense_fp32"]
    mi = live["mi50_gpu1_measured"]
    rows = mi["decode_state_36L_ms"]
    check_us_rows("MI50", rows, ("dense_fp32", "dense_fp16", "t65_brand_svd"), {
        "TP4_B1": (111, 66, 1617), "TP1_B1": (355, 188, 6032), "TP1_B4": (1299, 644, 21781),
        "TP1_B16": (5123, 2465, 97196), "TP1_B32": (10234, 4893, 201552),
        "TP1_B64": (20393, 9716, 395526),
    })
    bandwidth = {"TP4_B1": (511, 430), "TP1_B1": (639, 601), "TP1_B4": (698, 704),
                 "TP1_B16": (707, 735), "TP1_B32": (708, 741), "TP1_B64": (711, 746)}
    ratios = {}
    for name, row in rows.items():
        expect(f"MI50 {name} bandwidth", (row["dense_bw_gbs"], row["fp16_bw_gbs"]), bandwidth[name])
        require(f"MI50 {name} ordering", row["dense_fp16"] < row["dense_fp32"] < row["t65_brand_svd"])
        ratios[name] = row["t65_brand_svd"]/row["dense_fp32"]
    expect("observed largest Brand slowdown", max(ratios, key=ratios.get), "TP1_B32")
    expect("Xeon mix, MI50 maximum and B64 ratios (tenths)",
           tuple(round(10*x) for x in (cpu_ratio, max(ratios.values()), ratios["TP1_B64"])),
           (32, 197, 194))
    check_us_rows("MI50 WY", mi["wy_tri_inv_64_in_lds_36L_ms"],
                  ("L1", "L2", "L3", "ALL", "RegL1_0ULP"),
                  {"TP4_PF595_4320inv": (336, 128, 300, 668, 977),
                   "TP4_PF16K_110592inv": (7093, 2519, 6426, 16688, 24616)})
    print(f"Xeon mix/dense {float(cpu_ratio):.3f}x. MI50 peak at B32 "
          f"{float(max(ratios.values())):.3f}x, B64 {float(ratios['TP1_B64']):.3f}x")


def check_precision(live, cuda):
    fp = [cuda[f"dense_fp16_heldout_{k}_p50"] for k in REGIMES]
    expect("CUDA held-out FP16 p50", fp, list(map(Fraction, ("8.35e-5", "2.89e-4", "1.07e-3"))))
    bf = cuda["dense_bf16_heldout_slow_p50"]
    expect("BF16 slow p50", bf, Fraction("9.50e-3"))
    expect("slow BF16/FP16 hundredths", round(100*bf/fp[-1]), 888)
    wy = cuda["wy_tf32_heldout_all_1728_rel_l2_p50"]
    expect("WY pooled p50/max", (wy, cuda["wy_tf32_heldout_all_1728_rel_l2_max"]),
           (Fraction("1.10e-3"), Fraction("8.17e-3")))
    held = live["track65_rescue_state_precision_heldout"]
    for fmt, med, maximum in (("FP16", "0.00105559", "0.017922"),
                              ("BF16", "0.00944761", "0.096407")):
        rows = held[f"{fmt}_state"]
        expect(f"{fmt} held-out populations", tuple(rows[k]["n"] for k in REGIMES), (239, 762, 727))
        slow = rows["slow"]["pf_all_rel"]
        expect(f"{fmt} slow prefill p50 and max", (slow[0], slow[-1]),
               (Fraction(med), Fraction(maximum)))
    print(f"Held-out slow BF16/FP16 p50 {float(bf/fp[-1]):.4f}x. "
          f"Pooled WY p50 / FP16 fast, mid p50: {float(wy/fp[0]):.2f}x, {float(wy/fp[1]):.2f}x")


def check_excursion_witness():
    """A diagonal GDN with unit orthogonal targets, on a varying high-decay suffix."""
    for rank in (2, 32):
        width = rank+1
        diagonal = [Fraction(0)] * width
        # A median-fast prefix, followed by exactly one write per axis in the excursion.
        gates = [Fraction(1, 4)] * (2*width) + [Fraction(990 + t % 10, 1000) for t in range(width)]
        for t, gate in enumerate(gates):
            axis = t % width
            diagonal = [Fraction(1) if i == axis else gate*value for i, value in enumerate(diagonal)]
        suffix = gates[-width:]
        expect("diagonal singular coordinates", diagonal,
               [math.prod(suffix[i+1:]) for i in range(width)])
        sigma = min(diagonal)
        expect("first discarded singular value", sigma, math.prod(suffix[1:]))
        require("excursion lower bound", sigma >= Fraction(99, 100)**rank > 0)
        print(f"Paired writes r={rank}, W={width}: sigma_(r+1)={float(sigma):.6f}")


def fp32(value):
    return struct.unpack(">f", struct.pack(">f", value))[0]


def fp16(value):
    return struct.unpack(">e", struct.pack(">e", value))[0]


def bf16(value):
    """Round a finite FP32 update to BF16, nearest with ties to even, then widen."""
    bits, = struct.unpack(">I", struct.pack(">f", value))
    upper = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
    return struct.unpack(">f", struct.pack(">I", upper << 16))[0]


def check_stagnation():
    u16, ubf, u32 = (Fraction(1, 2**p) for p in (11, 8, 24))
    expect("unit roundoffs", (ubf/u16, u16/u32), (8, 8192))
    for gate in (Fraction(0), Fraction(1, 2), Fraction("0.99"), Fraction("0.999")):
        expect("steady envelopes", ubf/(1-gate), 8*u16/(1-gate))
    for cast, unit in ((fp16, u16), (bf16, ubf)):
        # Immediately below one, adjacent spacing is u. Exercise both tie parities and signs.
        u = float(unit)
        for sign in (1, -1):
            expect("even upper midpoint", cast(sign*(1-u/2)), sign)
            expect("even lower midpoint", cast(sign*(1-3*u/2)), sign*(1-2*u))
    x = 1-2**-10
    expect("exact decrement witness", (fp16(x), bf16(x)), (x, 1.0))
    gate = fp32(0.999)
    half = bfloat = reference = 1.0
    samples = {1: "3bfe", 32: "3bc0", 128: "3b00", 512: "38ed", 1024: "35da"}
    for t in range(1, 1025):
        previous = half
        half = fp16(fp32(gate*half))
        bfloat = bf16(fp32(gate*bfloat))
        reference = fp32(gate*reference)
        require("FP16 moves on each token", 0 < half < previous)
        expect("BF16 remains at one", bfloat, 1.0)
        if t in samples:
            expect(f"FP16 bits at {t}", struct.pack(">e", half).hex(), samples[t])
            print(f"Decay t={t:4d} reference32={reference:.9f} FP16={half:.9f} BF16={bfloat:.1f}")
    require("FP16 below 2% relative at final step", abs(half/reference - 1) < 0.02)


def main():
    with DATA.open(encoding="utf-8") as source:
        data = json.load(source, parse_float=Fraction)
    expect("schema", data["schema"], "qfn.batch20_oos_validation.v1")
    live = data[LIVE]
    cuda = data[CUDA]["track65_cuda_sm86_state_and_wy"]
    counts = check_regimes(live)
    adaptive = check_payload_and_work(live, counts)
    check_sm86(cuda, adaptive)
    check_cpu_mi50(live)
    check_precision(live, cuda)
    check_excursion_witness()
    check_stagnation()
    print("Track 69 checks passed.")


if __name__ == "__main__":
    main()
