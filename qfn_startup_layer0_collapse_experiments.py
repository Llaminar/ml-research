"""Batch 22, Track 73. Run with python3 -B -Werror; no weights or network required."""

import itertools
import json
import math
import operator
import re
import struct
from fractions import Fraction
from pathlib import Path


DOCS = Path(__file__).resolve().parent / "docs"
PROFILE = DOCS / "qfn_live_numerical_profile_q4kxl.json"
AUDIT = DOCS / "qfn_empirical_trained_qfn_mi50_audit.md"
F32 = struct.Struct("<f")
F16 = struct.Struct("<e")


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def word(x):
    return int.from_bytes(F32.pack(x), "little")


def ordered_sum(terms):
    acc = 0.0
    for term in terms:
        acc = f32(acc + term)
    return acc


def dot(row, vec):
    return ordered_sum(f32(a * b) for a, b in zip(row, vec, strict=True))


def capture_checks(profile):
    assert profile["schema"] == "qfn.live_numerical_profile.v1"
    arch = profile["architecture"]
    package = profile["package_a_hyperconnections_residuals_ple"]
    meta = package["meta"]
    assert (arch["hc_streams_K"], arch["hidden_dim_d"], arch["hc_read_bottleneck_rank"],
            arch["n_layers"], arch["vocab_size"]) == (4, 2560, 320, 48, 248320)
    assert arch["hc_flattened_dim"] == meta["hc_streams"] * meta["hidden_dim"] == 10240
    assert meta["ple_layers"] == arch["ple_layers"] == [1]
    assert 0 in meta["gdn_layers"] and len(meta["gdn_layers"]) == arch["gdn_layers"] == 36
    assert "CPU FP32" in profile["capture"]["execution_mode"]
    print("Package A   phase   rows   site         branch L2 x4   erank   offcos")
    for phase, count, branch_norm in (("prefill", 595, .2326), ("decode", 63, .1979)):
        states = package["hc_state_" + phase]
        for site in ("H0_expand", "L00_attn"):
            row = states[site]
            assert row["T"] == count
            assert row["branch_l2_mean"] == [branch_norm] * 4
            assert row["sv_norm_mean"] == [1, 0, 0, 0]
            assert row["stable_rank_mean"] == row["top1_energy_mean"] == 1
            assert set(row["eff_rank"].values()) == set(row["mean_offdiag_cos"].values()) == {1}
            assert row["cos_matrix_mean"] == [[1] * 4 for _ in range(4)]
            print(f"            {phase:7} {count:4}   {site:10}   {branch_norm:.4f}       "
                  f"{row['eff_rank']['mean']:.3f}   {row['mean_offdiag_cos']['mean']:.3f}")
        assert states["L00_ffn"]["sv_norm_mean"][1] > 0
    gain_rms = package["static_hc_gguf"]["norm_weights"]["L00_attn"]["branch_rms"]
    assert len(set(gain_rms)) == 4
    return arch, package


def exact_algebra():
    # Signed, branch-dependent gains and off-axis features exercise both sums.
    d = 7
    gains = [[Fraction(2*b-i+1, 7) for i in range(d)] for b in range(4)]
    u = [Fraction(3*i-5, 11) for i in range(d)]
    for o in range(9):
        weights = [[Fraction((o+2)*(i-3) + b, 13) for i in range(d)] for b in range(4)]
        sequential = sum(weights[b][i] * (gains[b][i] * u[i])
                         for b in range(4) for i in range(d))
        folded = [sum(weights[b][i] * gains[b][i] for b in range(4)) for i in range(d)]
        assert sequential == sum(map(operator.mul, folded, u))
    pre = [[Fraction((b+1)*(i+1), 160) for i in range(d)] for b in range(4)]
    for i in range(d):
        assert (sum(pre[b][i] * (gains[b][i]*u[i]) for b in range(4))
                == sum(pre[b][i]*gains[b][i] for b in range(4)) * u[i])

    h = 2**24
    blocks = ((h, 1), (-h, 0), (0, 0), (0, 0))
    sequential = ordered_sum(dot(row, (1, 1)) for row in blocks)
    effective = [ordered_sum(column) for column in zip(*blocks, strict=True)]
    folded = dot(effective, (1, 1))
    assert (word(sequential), word(folded)) == (0x00000000, 0x3f800000)
    print(f"FP32 branch fold  0x{word(sequential):08x}   column fold  0x{word(folded):08x}")


def projection(values, rows, seed):
    """Small fixed dyadic matrices for the synthetic kernel replay."""
    return tuple(dot([((3*i+5*j+seed) % 17 - 8)/16 for i in range(len(values))], values)
                 for j in range(rows))


def prefix_fixture(token):
    """Independent of position and state. Compute both cuts in a reduced-width HC/GDN graph."""
    e = [((token*(3+i) + i*i) % 37 - 17)/32 for i in range(5)]
    inverse_rms = f32(1/math.sqrt(f32(ordered_sum(f32(x*x) for x in e)/len(e)) + 1e-6))
    normalized = [f32(f32(x*inverse_rms) * ((b-i+9)/8))
                  for b in range(4) for i, x in enumerate(e)]
    down = projection(normalized, 3, 5)
    scaled = [f32(x/4) for x in down]
    hidden = [f32(x/(1+math.exp(-x))) for x in scaled]
    up = projection(hidden, len(normalized), 3)
    pre = [f32(.25/(1+math.exp(-x))) for x in up]
    post = [f32(2/(1+math.exp(-x/4))) for x in projection(normalized, 4, 1)]
    mixed = [ordered_sum(f32(pre[b*len(e)+i] * normalized[b*len(e)+i]) for b in range(4))
             for i in range(len(e))]
    qkvz_ab = tuple(x for j, width in enumerate((2, 2, 6, 6, 1, 1))
                    for x in projection(mixed, width, 2*j+3))
    return (mixed, post), (qkvz_ab, post)


def pack_cut(cut, vector_format):
    vec, post = cut
    return b"".join(vector_format.pack(x) for x in vec) + b"".join(F32.pack(x) for x in post)


def cache_replay():
    vocab = 248320
    selected = {0, 7, vocab-1}
    prompts = ((7, 1, 7, vocab-1, 0), (0, vocab-1, 9, 7))
    for tier in range(2):
        for fmt in (F32, F16):
            records = {v: pack_cut(prefix_fixture(v)[tier], fmt) for v in selected}
            hits = misses = diff_bits = 0
            for seq, initial_state in zip(prompts, (b"cold", b"warm"), strict=True):
                live_history = cached_history = initial_state
                for t, v in enumerate(seq):
                    live = pack_cut(prefix_fixture(v)[tier], fmt)
                    if v in selected:
                        cached = records[v]
                        hits += 1
                    else:
                        cached = pack_cut(prefix_fixture(v)[tier], fmt)
                        misses += 1
                    diff_bits += sum((a ^ b).bit_count() for a, b in zip(live, cached, strict=True))
                    # Consume words in chronological order along with distinct initial histories.
                    live_history += bytes([t]) + live
                    cached_history += bytes([t]) + cached
                assert live_history == cached_history
            assert (hits, misses, diff_bits) == (7, 2, 0)
            print(f"Tier {tier+1} native {8*fmt.size}-bit vectors   {hits} hits   "
                  f"{misses} misses   {diff_bits} differing bits")
        vectors, _ = prefix_fixture(7)[tier]
        assert any(word(x) != word(F16.unpack(F16.pack(x))[0]) for x in vectors)
    x = f32(1 + 2**-12)
    widened = F16.unpack(F16.pack(x))[0]
    assert (word(x), word(widened)) == (0x3f800800, 0x3f800000)


def cache_ledgers(arch):
    d, branches = arch["hidden_dim_d"], arch["hc_streams_K"]
    rank, flat = arch["hc_read_bottleneck_rank"], arch["hc_flattened_dim"]
    down, inj, up = flat*rank, flat*branches, rank*flat
    folded_down, folded_inj = d*rank, d*branches
    for original, folded in ((down, folded_down), (inj, folded_inj)):
        assert 2*original == 4*(2*folded) and 4*original == 4*(4*folded)
    original, folded = down+inj, folded_down+folded_inj
    assert (2*original, 2*folded, 4*original, 4*folded) == (6635520, 1658880, 13271040, 3317760)
    k, v, dh = arch["gdn_key_heads"], arch["gdn_value_heads"], arch["gdn_head_dim"]
    widths = (k*dh, k*dh, v*dh, v*dh, v, v)
    assert widths == (2048, 2048, 6144, 6144, 48, 48)
    width = sum(widths)
    hc_flops = 2*(down+inj+up)
    gdn_flops = 2*d*width
    entries = (2*d+4*branches, 2*width+4*branches)
    assert entries == (5136, 32976)
    assert (hc_flops, gdn_flops, hc_flops+gdn_flops) == (13189120, 84377600, 97566720)
    print(f"HC down+inj FLOPs {2*original:,} -> {2*folded:,}   "
          f"FP32 bytes {4*original:,} -> {4*folded:,}")
    print(f"Tier FLOPs/hit {hc_flops:,}, {hc_flops+gdn_flops:,}")
    for size, expected in ((4096, (21037056, 135069696)), (16384, (84148224, 540278784))):
        assert tuple(size*entry for entry in entries) == expected
        print(f"K={size:5} packed payload   " +
              "   ".join(f"{n:,} B ({n/2**20:.4f} MiB)" for n in expected))
    assert (4*(d+branches), 4*(width+branches)) == (10256, 65936)

    # Count one cold pass over down+inj (4 B/weight) and raw GDN input (2 B/weight).
    # Omitting HC-up gives a conservative subtotal under these explicit formats.
    weights = (4*original, 4*original + 2*d*width)
    assert weights == (13271040, 97648640)
    last_win = tuple((w-1)//e for w, e in zip(weights, entries, strict=True))
    assert last_win == (2583, 2961)
    print("All-hit cold-pass model   M   Tier 1 pass/fetch   Tier 2 pass/fetch")
    for m in (1, 8, 16, 512, 595, *sorted({n+i for n in last_win for i in (0, 1)})):
        ratios = [Fraction(w, m*e) for w, e in zip(weights, entries, strict=True)]
        assert all((r > 1) == (m <= n) for r, n in zip(ratios, last_win, strict=True))
        if m == 1:
            assert min(ratios) > 2500
        print(f"                       {m:4}        {float(ratios[0]):11.6f}x"
              f"          {float(ratios[1]):11.6f}x")


def coverage(vocab):
    # A tie at the budget boundary and an exhaustive independent optimum.
    p = (8, 1, 2, 4, 4, 1)
    for k in range(len(p)+1):
        optimal = sorted(p, reverse=True)[:k]
        assert sum(optimal) == max(map(sum, itertools.combinations(p, k)))
    print("Synthetic Zipf coverage    exponent       K=4096      K=16384")
    prev = (0., 0.)
    for exponent in (.8, 1., 1.2):
        weights = [i**(-exponent) for i in range(1, vocab+1)]
        total = math.fsum(weights)
        mass = tuple(math.fsum(weights[:k])/total for k in (4096, 16384))
        assert 0 < mass[0] < mass[1] < 1
        assert all(a > b for a, b in zip(mass, prev, strict=True))
        if exponent == 1:
            # Euler's harmonic-number approximation has sub-nanounit absolute error here.
            def harmonic(n):
                return math.log(n) + 0.5772156649015329 + 1/(2*n) - 1/(12*n*n)
            for k, h in zip((4096, 16384), mass, strict=True):
                assert abs(h - harmonic(k)/harmonic(vocab)) < 1e-14
        print(f"                            {exponent:4.1f}        {mass[0]:9.4%}    {mass[1]:9.4%}")
        prev = mass


def ple_checks(package):
    record = package["static_hc_gguf"]["ple_conv1d"]
    assert record["shape"] == [10240, 4]
    taps = tuple(Fraction(str(v)) for v in record["tap_rms"])
    assert taps == tuple(Fraction(n, 100000) for n in (277, 294, 368, 3814))
    total = sum(c*c for c in taps)
    current = taps[-1]**2 / total
    assert current == Fraction(14546596, 14845185) and current > Fraction(979, 1000)
    assert 1-current == Fraction(298589, 14845185)
    print(f"PLE squared-RMS share   current {float(current):.6%}   history {float(1-current):.6%}")
    ple = package["ple_layer1"]
    assert "normalized_query.bin" in ple["stage_files"]["gate_in"]
    assert {"gated.bin", "normalized.bin", "prior_history.bin"} <= set(ple["stage_files"]["conv_in"])
    for phase, gate, conv, combined in (("prefill", .03519, .47729, .485936),
                                        ("decode", .02347, .37475, .37482)):
        row = ple[phase]
        assert (row["gated_norm_ratio_vs_H"], row["conv_act_norm_ratio_vs_H"],
                row["ple_norm_ratio_vs_H"]["mean"]) == (gate, conv, combined)
        assert row["ple_gate_scalar"]["min"] < row["ple_gate_scalar"]["max"]
        print(f"PLE {phase:7}    gate/H {gate:.5f}   conv-act/H {conv:.5f}   PLE/H {combined:.6f}")
    # Scalar demonstration uses the RMS numbers as example coefficients.
    for past in ((-3, 4, -5), (1, 0, 0), taps[:3]):
        xs = (*past, Fraction(1))
        y = sum(map(operator.mul, taps, xs))
        error = y - taps[-1]*xs[-1]
        assert error == sum(map(operator.mul, taps[:3], past))
        bound = sum(c*c for c in taps[:3]) * sum(x*x for x in past)
        assert error**2 <= bound
        if past == taps[:3]:
            assert error**2 == bound
    fp_taps = tuple(f32(c) for c in taps)
    trunc = word(dot(fp_taps, (0, 0, 0, 1)))
    full = word(dot(fp_taps, (1, 0, 0, 1)))
    assert (trunc, full) == (0x3d1c38b0, 0x3d27913e)
    print(f"PLE fixed current row   cleared past 0x{trunc:08x}   changed past 0x{full:08x}")


def scope_checks(layers):
    # The f15 timers live in the audit, in a separate GPU run from the CPU word profile.
    row, = (line for line in AUDIT.read_text(encoding="utf-8").splitlines()
            if "Silicon Floor" in line and "f15" in line and "LMHead Q6_K" in line)
    times = re.search(r"([\d.]+) ms/tx` total.*LMHead Q6_K = ([\d.]+) ms.*"
                      r"PeerPush = ([\d.]+) ms", row)
    assert times, "expected total, LMHead and PeerPush milliseconds on the f15 audit row"
    total, head, peer = map(Fraction, times.groups())
    assert (total, head, peer) == tuple(map(Fraction, ("24.22", "4.647", "4.331")))
    layer = Fraction(1, layers)
    head_share = head/total
    assert round(100*head_share, 1) == Fraction("19.2")
    cap = 1/(1-layer)
    charged = (1-(head+peer)/total)*layer
    for h in (Fraction(0), Fraction(1, 2), Fraction(1)):
        assert 1/(1-h*charged) <= 1/(1-charged) < Fraction("1.015") < cap
    assert cap == Fraction(48, 47)
    ms_multiple = (head/2)/(total*layer)
    rounded_multiple = Fraction(".192")/2/layer
    assert ms_multiple > Fraction("4.5") and rounded_multiple == Fraction("4.608")
    assert 9*layer/2 == Fraction("4.5")*layer
    print(f"Uniform ceiling {float(cap):.7f}x   head/peer charged {float(1/(1-charged)):.7f}x")
    print(f"Head half {float(head/2):.4f} ms   Layer 0 ≤ {float(total*layer):.6f} ms   "
          f"{float(ms_multiple):.5f}x saved ({float(rounded_multiple):.3f}x at rounded share)")


def main():
    with PROFILE.open(encoding="utf-8") as stream:
        arch, package = capture_checks(json.load(stream))
    exact_algebra()
    cache_replay()
    cache_ledgers(arch)
    coverage(arch["vocab_size"])
    ple_checks(package)
    scope_checks(arch["n_layers"])
    print("All Track 73 checks passed.")


if __name__ == "__main__":
    main()
