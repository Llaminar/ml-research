"""Track 68. Run with python3 -B -Werror qfn_signed_key_wy_tf32_experiments.py."""

import json
import math
import random
import struct
from fractions import Fraction
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "docs" / "qfn_batch20_outofsample_validation.json"
WY_KEY = "track65_live_wy_head_stability_and_track62_qsa_wo_stretch"
REGIMES = ("fast_lt_0p5", "mid_0p5_to_0p99", "slow_ge_0p99")
PERCENTILES = ("min", "p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "max")
# Full chunks, all-head maxima (L, inverse, condition, FP32 relative error),
# fast-head frequency, fast maxima (L, four-term error), cosine medians and absolute maximum.
PUBLISHED = {
    ("prompt595", 64): (15552, 56.9589, 9.05971, 260.662, 2.30781e-5,
                        0.116959, 3.75853, 7.16582, 0.396045, 0.925052, 0.999653),
    ("heldout", 64): (13824, 57.3878, 7.67001, 232.172, 2.15718e-5,
                      0.15795, 3.40931, 10.5835, 0.353872, 0.928667, 1.0),
    ("prompt595", 16): (63936, 14.1989, 4.64098, 49.9238, 5.37501e-6,
                        0.06076, 3.75845, 5.59223, 0.427871, 0.869212, 0.999532),
    ("heldout", 16): (58752, 14.4716, 4.68259, 44.6631, 5.1192e-6,
                      0.0700222, 3.1883, 6.23533, 0.380277, 0.852833, 0.999915),
}


def audit_partition(groups, expected_count):
    """Reconcile rounded distributions and integer event counts across regimes."""
    all_heads = groups["all"]
    assert set(groups) == {"all", *REGIMES}
    counts = [groups[r]["norm_L_inf"]["count"] for r in REGIMES]
    assert sum(counts) == expected_count
    for name, combined in all_heads.items():
        strata = [groups[r][name] for r in REGIMES]
        if name.startswith("frac_"):
            events = 0
            for n, freq in zip(counts, strata):
                assert 0 <= freq <= 1 and abs(freq - round(n * freq) / n) < 5.1e-7
                events += round(n * freq)
            assert abs(combined - events / expected_count) < 5.1e-7, name
            continue
        for n, stats in zip([expected_count, *counts], [combined, *strata]):
            assert stats["count"] == n and 0 <= stats["std"]
            quantiles = [stats[k] for k in PERCENTILES]
            assert 0 <= quantiles[0] and quantiles == sorted(quantiles)
            assert quantiles[0] <= stats["mean"] <= quantiles[-1]
        assert min(s["min"] for s in strata) == combined["min"]
        assert max(s["max"] for s in strata) == combined["max"]
        mean = sum(n * s["mean"] for n, s in zip(counts, strata)) / expected_count
        variance = sum(n * (s["std"]**2 + (s["mean"] - mean)**2)
                       for n, s in zip(counts, strata)) / expected_count
        # The published moments have six significant digits.
        assert math.isclose(mean, combined["mean"], rel_tol=1.1e-5), name
        assert math.isclose(math.sqrt(variance), combined["std"], rel_tol=1.1e-5), name


def audit_capture():
    with SOURCE.open(encoding="utf-8") as stream:
        data = json.load(stream)
    assert data["schema"] == "qfn.batch20_oos_validation.v1"
    wy = data[WY_KEY]
    totals = {16: 0, 64: 0}
    for (label, size), expected in PUBLISHED.items():
        record = wy[f"track65a_{label}_C{size}"]
        assert record["label"] == (label if size == 64 else f"{label}_C16") and record["chunk_size"] == size
        full, tail = divmod(record["T"], size)
        assert (record["full_chunks"], record["total_chunks"]) == (full, full + bool(tail))
        groups = record["full_C_chunks_by_head_regime"]
        head_counts = record["head_counts_by_med_lam"]
        assert sum(head_counts[r] for r in REGIMES) == 1728
        for partition, blocks in (("full_C_chunks_by_head_regime", full),
                                  ("full_C_chunks_by_chunk_med_lam", full),
                                  ("all_chunks_by_head_regime", record["total_chunks"])):
            audit_partition(record[partition], blocks * 1728)
            if partition.endswith("by_head_regime"):
                for regime in REGIMES:
                    assert record[partition][regime]["norm_L_inf"]["count"] == blocks * head_counts[regime]
        all_heads, fast, slow = (groups[k] for k in ("all", REGIMES[0], REGIMES[2]))
        assert record["full_C_chunks_by_chunk_med_lam"]["all"] == all_heads
        assert slow["norm_L_inf"]["max"] == all_heads["norm_L_inf"]["max"]
        observed = (all_heads["norm_L_inf"]["count"], all_heads["norm_L_inf"]["max"],
                    all_heads["norm_Linv_inf"]["max"], all_heads["kappa_inf"]["max"],
                    all_heads["fp32_blk_rel_inf_err"]["max"], fast["frac_norm_L_ge_1"],
                    fast["norm_L_inf"]["max"], fast["neumann4_err_inf"]["max"],
                    all_heads["chunk_mean_abscos"]["p50"], all_heads["chunk_max_abscos"]["p50"],
                    all_heads["chunk_max_abscos"]["max"])
        assert observed == expected and all_heads["kappa_inf"]["min"] == 1, (label, size, observed)
        totals[size] += observed[0]
        print(f"{label:9} C={size} n={observed[0]:5} max inverse={observed[2]}"
              f" kappa={observed[3]} block rel_inf={observed[4]:g}"
              f" fast burst={observed[5]:.4%} fast E4={observed[7]}")
    assert totals == {64: 29376, 16: 122688}
    timing = wy["mi50_gpu1_measured"]["wy_tri_inv_64_in_lds_36L_ms"]
    measured = (timing["TP4_PF595_4320inv"]["ALL"], timing["TP4_PF16K_110592inv"]["ALL"])
    assert measured == (0.668, 16.688)
    cuda = data["cuda_track62_audit_and_track63_65_silicon_summaries"]["track65_cuda_sm86_state_and_wy"]
    tf32_pair = tuple(cuda[f"wy_tf32_heldout_all_1728_rel_l2_{k}"] for k in ("p50", "max"))
    assert tf32_pair == (0.0011, 0.00817)
    jac = data["track64_and_track62_gated_rms_norm_jacobian"]["track62_gated_rmsnorm_jacobian"]
    summary = jac["summary_36L_prefill"]
    svd = summary["Rank16_SVD_exact_d0_6L"]
    assert (summary["FP16_rel_gain_p50_med"], svd["rel_lin_p50"],
            summary["Q8_0_rel_gain_p50_med"]) == (1.0878, 1.7752, 2.0396)
    assert svd["n_heads"] == 247 and svd["rel_lin_p90"] == 5.9675
    assert jac["per_layer"]["L00"]["Q8_0_err"]["rel_gain_lin_p90"] == 16.4725
    router = data["track63_rocm_l47_kld_and_track62_heldout_router"]["track62_heldout_router"]
    assert router["prefill"]["c48_theory"] == 203.719
    print(f"MI50 PF595/PF16K {measured} ms; SM86 held-out rel_L2 p50/max {tf32_pair}")


def keep(value):
    return value


def identity(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def dot(x, y, rounded=keep):
    total = 0
    for a, b in zip(x, y, strict=True):
        total = rounded(total + rounded(a * b))
    return total


def matmul(left, right, rounded=keep):
    columns = list(zip(*right, strict=True))
    return [[dot(row, col, rounded) for col in columns] for row in left]


def difference(a, b):
    return [[x - y for x, y in zip(l, r, strict=True)] for l, r in zip(a, b, strict=True)]


def inf_norm(a):
    return max(sum(abs(x) for x in row) for row in a)


def unit_system(n, coefficient):
    return [[coefficient(i, j) if j < i else int(i == j) for j in range(n)] for i in range(n)]


def forward_inverse(a, rounded=keep):
    """Independent scalar forward substitution; every input diagonal equals one."""
    n = len(a)
    inverse = identity(n)
    for i in range(1, n):
        for j in range(i):
            total = 0
            for k in range(j, i):
                total = rounded(total + rounded(a[i][k] * inverse[k][j]))
            inverse[i][j] = -total
    return inverse


def block_inverse(a, rounded=keep):
    n = len(a)
    if n == 16:
        return forward_inverse(a, rounded)
    assert n in (32, 64)
    half = n // 2
    x = block_inverse([r[:half] for r in a[:half]], rounded)
    y = block_inverse([r[half:] for r in a[half:]], rounded)
    b = [r[:half] for r in a[half:]]
    ybx = matmul(matmul(y, b, rounded), x, rounded)
    return [r + [0] * half for r in x] + [
        [-v for v in row] + r for row, r in zip(ybx, y, strict=True)]


def exact_certificates():
    for n, a in ((1, Fraction(1)), (3, Fraction(1)), (12, Fraction(3, 20)),
                 (64, Fraction(1, 10))):
        for signed in (a, -a):
            m = unit_system(n, lambda i, j: signed)
            x = forward_inverse(m)
            for i in range(n):
                for j in range(i):
                    assert x[i][j] == -signed * (1 - signed)**(i - j - 1)
            expected = 2 - (1 - a)**(n - 1) if signed >= 0 else (1 + a)**(n - 1)
            assert inf_norm(x) == expected
            if signed < 0 and n == 64:
                assert expected > Fraction("9.06") and expected * inf_norm(m) > Fraction("260.7")
    rng = random.Random(68021)
    m = unit_system(64, lambda i, j: Fraction(rng.randrange(-75, 76), 1024))
    x = forward_inverse(m)
    assert block_inverse(m) == x
    assert matmul(m, x) == matmul(x, m) == identity(64)
    majorant = forward_inverse(unit_system(64, lambda i, j: -abs(m[i][j])))
    assert all(abs(v) <= w for row, ref in zip(x, majorant) for v, w in zip(row, ref))
    row_product = math.prod(1 + sum(map(abs, row[:i])) for i, row in enumerate(m))
    columns = [max(abs(m[i][j]) for i in range(j + 1, 64)) for j in range(63)]
    column_product = math.prod(1 + r for r in columns)
    assert inf_norm(x) <= min(row_product, column_product)
    assert inf_norm(forward_inverse(unit_system(64, lambda i, j: -columns[j]))) == column_product
    # The product of individual *row maxima* fails on two edges entering the last row.
    fan = unit_system(3, lambda i, j: -int(i == 2))
    assert inf_norm(forward_inverse(fan)) == 3 > math.prod(
        1 + max(map(abs, row[:i]), default=0) for i, row in enumerate(fan))
    print("Exact rational block parity, two-sided identities and comparison products passed.")


def neumann_tests():
    # Apply the partial sum to ones. In the negative triangle every omitted term is
    # nonnegative; the row sums increase with row index and attain the norm at row 63.
    n, rho = 64, Fraction("3.76")
    a = rho / (n - 1)
    p = [[a if j < i else 0 for j in range(n)] for i in range(n)]
    v = [1] * n
    partial = v.copy()
    for k in range(1, 4):
        v = [dot(row, v) for row in p]
        assert v == [math.comb(i, k) * a**k for i in range(n)]
        partial = [x + y for x, y in zip(partial, v)]
    err = max((1 + a)**i - partial[i] for i in range(n))
    assert inf_norm(p) == rho and Fraction("10.6") < err < rho**4
    # Same dimension and norm, four bounded incoming edges, no second step.
    fan = [[rho / 4 if i == n - 1 and j < 4 else 0 for j in range(n)] for i in range(n)]
    zero = [[0] * n for _ in range(n)]
    assert inf_norm(fan) == rho and matmul(fan, fan) == zero
    # Four consecutive layers with four incoming edges each attain rho^4 at depth four.
    chain = [[rho / 4 if i < 20 and i // 4 == j // 4 + 1 else 0
              for j in range(n)] for i in range(n)]
    v = [1] * n
    for _ in range(4):
        v = [dot(row, v) for row in chain]
    assert inf_norm(chain) == rho and max(v) == rho**4 and all(dot(row, v) == 0 for row in chain)
    print(f"At rho=3.76 four-term errors: fan 0, triangle {float(err):.6f},"
          f" four-layer path {float(rho**4):.6f}")


def fp32(x):
    return struct.unpack(">f", struct.pack(">f", x))[0]


def tf32(x):
    """Binary32 input, rounded to nearest with ties to even at ten fraction bits."""
    bits = struct.unpack(">I", struct.pack(">f", x))[0]
    rounded = (bits + 0xFFF + ((bits >> 13) & 1)) & 0xFFFFE000
    return struct.unpack(">f", struct.pack(">I", rounded))[0]


def synthetic_inputs():
    rng = random.Random(6821)

    def unit():
        v = [rng.uniform(-1, 1) for _ in range(8)]
        length = math.sqrt(dot(v, v))
        return [x / length for x in v]

    return ([unit() for _ in range(64)], [unit() for _ in range(64)],
            [rng.uniform(0.77, 1) for _ in range(64)], [rng.uniform(0.25, 1) for _ in range(64)],
            [rng.uniform(-1, 1) for _ in range(64)])


def recurrent_readout(inputs):
    keys, queries, decay, beta, values = inputs
    state = [0.0] * len(keys[0])
    output = []
    for key, query, lam, b, v in zip(keys, queries, decay, beta, values, strict=True):
        state = [lam * s for s in state]
        correction = b * (v - dot(key, state))
        state = [s + k * correction for k, s in zip(key, state)]
        output.append(dot(query, state))
    return output


def chunk_wy(inputs, operand, rounded):
    """Scalar-value chunk with zero incoming state. Tensor operands occur in the two Gram dots."""
    keys, queries, decay, beta, values = inputs
    keys = [[operand(v) for v in row] for row in keys]
    queries = [[operand(v) for v in row] for row in queries]
    n = len(keys)
    a = identity(n)
    readout = [[0.0] * n for _ in range(n)]
    for i in range(n):
        weight = 1.0
        for j in range(i, -1, -1):
            if j < i:
                a[i][j] = rounded(rounded(weight * rounded(beta[i])) * dot(keys[i], keys[j], rounded))
            readout[i][j] = rounded(weight * dot(queries[i], keys[j], rounded))
            weight = rounded(weight * rounded(decay[j]))
    v = [rounded(rounded(b) * rounded(y)) for b, y in zip(beta, values)]
    inverse = block_inverse(a, rounded)
    u = [dot(row, v, rounded) for row in inverse]
    return a, inverse, v, u, [dot(row, u, rounded) for row in readout]


def rel_l2(x, y):
    return math.sqrt(sum((a - b)**2 for a, b in zip(x, y)) / dot(y, y))


def vector_inf(x):
    return max(map(abs, x))


def floating_tests():
    for sign in (-1, 1):
        assert tf32(sign * (1 + 2**-11)) == sign
        assert tf32(sign * (1 + 3 * 2**-11)) == sign * (1 + 2**-9)
        assert tf32(sign * (2 - 2**-11)) == sign * 2
    inputs = synthetic_inputs()
    ref_a, ref_x, ref_v, ref_u, ref_y = chunk_wy(inputs, keep, keep)
    direct = forward_inverse(ref_a)
    err64 = inf_norm(difference(direct, ref_x)) / inf_norm(direct)
    assert err64 < 1e-14 and rel_l2(ref_y, recurrent_readout(inputs)) < 1e-14
    kappa = inf_norm(ref_a) * inf_norm(direct)
    errors = []
    for name, operand in (("FP32", fp32), ("TF32 operands", tf32)):
        a, x, v, u, y = chunk_wy(inputs, operand, fp32)
        ref_for_input = forward_inverse(a)
        block_err = inf_norm(difference(x, ref_for_input)) / inf_norm(ref_for_input)
        residual = inf_norm(difference(matmul(a, x), identity(64)))
        assert block_err < 2.3e-5 and block_err <= residual + 1e-14
        # Account for internal solve rounding through its computed RHS residual.
        # Then u solves the perturbed system with effective RHS A_rounded * u.
        effective_v = [dot(row, u) for row in a]
        ev = vector_inf([y1 - y0 for y1, y0 in zip(effective_v, ref_v)]) / vector_inf(ref_v)
        el = inf_norm(difference(a, ref_a)) / inf_norm(ref_a)
        assert kappa * el < 1
        bound = kappa * (el + ev) / (1 - kappa * el)
        rel_u = vector_inf([w - z for w, z in zip(u, ref_u)]) / vector_inf(ref_u)
        assert rel_u <= bound and all(math.isfinite(z) for z in v)
        err = rel_l2(y, ref_y)
        errors.append(err)
        print(f"Synthetic {name}: block rel_inf={block_err:.3e}, WY rel_L2={err:.3e},"
              f" solve rel_inf={rel_u:.3e} <= {bound:.3e} (eL={el:.3e}, ev={ev:.3e})")
    assert errors[0] > 0 and errors[1] > 100 * errors[0]
    print(f"FP64 block rel_inf={err64:.3e}; synthetic kappa={kappa:.5f}")


def budget_tests():
    b, c, u_tf, u_fp = map(Fraction, ("0.01", "203.7", "1/2048", "1/16777216"))
    assert u_tf / u_fp == 8192
    kappa = Fraction("260.7")
    for gamma in map(Fraction, ("1.09", "1.7752", "2.04", "5.9675", "16.4725")):
        thresholds = []
        for u in (u_tf, u_fp):
            limit = b / (u * (c * gamma + b))
            assert c * gamma * limit * u / (1 - limit * u) == b
            proxy = c * gamma * kappa * u / (1 - kappa * u)
            assert (proxy <= b) == (kappa <= limit)
            thresholds.append(float(limit))
        print(f"1% coefficient-only kappa thresholds, gain={float(gamma):g}:"
              f" TF32 {thresholds[0]:.6f}, FP32 {thresholds[1]:.6f}")
    proxy = c * Fraction("2.04") * kappa * u_fp / (1 - kappa * u_fp)
    assert Fraction("0.0064") < proxy < Fraction("0.0065") and 2 * proxy > b


if __name__ == "__main__":
    audit_capture()
    exact_certificates()
    neumann_tests()
    floating_tests()
    budget_tests()
