"""Wave 17B. Profile reductions, certified selection fixtures, and conditional cost models."""

import json
import math
import random
import struct
from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path


PROFILE = Path(__file__).resolve().parent / "data" / "qfn_empirical_activation_profile.json"
F32 = struct.Struct("<f")
HALF = struct.Struct("<e")
WORD = struct.Struct("<H")
SCALE = F32.unpack(F32.pack(1 / math.sqrt(128)))[0]


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def norm(x):
    return math.sqrt(dot(x, x))


def ceil_root(n):
    k = math.isqrt(n)
    return k + (k * k != n)


def half_norm_upper(squared):
    """Upward FP16 norm for native coordinates in units of 1/128. Compare squares exactly."""
    raw = HALF.pack(math.sqrt(squared) / 128)
    value = HALF.unpack(raw)[0]
    if (F(value) * 128) ** 2 < squared:
        raw = WORD.pack(WORD.unpack(raw)[0] + 1)
        value = HALF.unpack(raw)[0]
    assert (F(value) * 128) ** 2 >= squared
    return value


@dataclass(frozen=True)
class Proxy:
    lanes: tuple
    scale_units: int
    error_units: int
    decoded_norm_units: int


def q8(x):
    # Each record's power-of-two FP32 scale is scale_units/128 in this fixture.
    stride = 1 if max(map(abs, x)) <= 127 else 2
    lanes = tuple(round(t / stride) for t in x)
    assert all(abs(a) <= 127 for a in lanes)
    residual_sq = sum((a - stride * b) ** 2 for a, b in zip(x, lanes, strict=True))
    radius = math.ceil(128 * half_norm_upper(residual_sq))
    return Proxy(lanes, stride, radius, ceil_root(dot(lanes, lanes) * stride**2))


def score_word(lattice_sum):
    # Nonnegative FP32 words preserve the order; pool ID breaks cutoff ties.
    return int.from_bytes(F32.pack(lattice_sum / 128**2 * SCALE), "little")


def native_score(heads, key):
    """FP32 is exact through head sums on this bounded dyadic fixture, prior to final scale."""
    return score_word(sum(max(0, dot(q, key)) for q in heads))


def band(heads, key):
    lo = hi = 0
    for proxy, qnorm in heads:
        center = dot(proxy.lanes, key.lanes) * proxy.scale_units * key.scale_units
        radius = qnorm * key.error_units + proxy.error_units * key.decoded_norm_units
        lo += max(0, center - radius)
        hi += max(0, center + radius)
    return score_word(lo), score_word(hi)


def classify(bands, k):
    """The same tie priority is present in both endpoints and the native ranking."""
    low = [(lo, -p) for p, (lo, _) in enumerate(bands)]
    high = [(hi, -p) for p, (_, hi) in enumerate(bands)]
    tl, th = sorted(low, reverse=True)[k - 1], sorted(high, reverse=True)[k - 1]
    inside = {p for p, entry in enumerate(low) if entry >= th}
    outside = {p for p, entry in enumerate(high) if entry < tl}
    assert inside.isdisjoint(outside)
    return inside, set(range(len(bands))) - inside - outside


def winner_ids(scores, k):
    return sorted(sorted(range(len(scores)), key=lambda p: (-scores[p], p))[:k])


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def attention_words(row, records):
    """A scalar-value FP32 softmax fixture with 12 heads and 64-token ordinal partitions."""
    queries = [(h + 1 + row / 32) / 4 for h in range(12)]
    totals = [[0.0, 0.0] for _ in queries]
    part = [[0.0, 0.0] for _ in queries]
    ordinal = 0
    for record in records:
        for key, value in record:
            for h, q in enumerate(queries):
                w = f32(math.exp(f32(q * key)))
                part[h][0] = f32(part[h][0] + w)
                part[h][1] = f32(part[h][1] + f32(w * value))
            ordinal += 1
            if ordinal % 64 == 0:
                for (z, y), total in zip(part, totals, strict=True):
                    total[0], total[1] = f32(total[0] + z), f32(total[1] + y)
                part = [[0.0, 0.0] for _ in queries]
    assert ordinal == 2048
    return b"".join(F32.pack(y / z) for z, y in totals)


def selection_tile():
    rng = random.Random(1753)
    pools, k = 640, 512
    # At most 4*128*171^2 < 2^24 in numerator units in any FP32 reduction order.
    assert 4 * 128 * 171**2 < 2**24
    keys = [tuple(rng.randint(-160, 160) for _ in range(128)) for _ in range(pools)]
    keys[1:5] = [keys[0]] * 4
    base = [tuple(rng.randint(-158, 158) for _ in range(128)) for _ in range(4)]
    queries = [[tuple(v + rng.randint(-4, 4) for v in h) for h in base] for _ in range(32)]
    key_proxies = [q8(key) for key in keys]
    masks, references = [], []
    for row in queries:
        proxies = [(q8(q), ceil_root(dot(q, q))) for q in row]
        intervals = [band(proxies, key) for key in key_proxies]
        scores = [native_score(row, key) for key in keys]
        assert all(lo <= s <= hi for s, (lo, hi) in zip(scores, intervals, strict=True))
        masks.append(classify(intervals, k))
        references.append(winner_ids(scores, k))

    assert classify([(7, 7)] * 9, 3) == ({0, 1, 2}, set())
    assert classify([(0, 10)] * 9, 3) == (set(), set(range(9)))
    # Each physical pool contains four token records shared by all 12 sibling heads.
    bank = [tuple((rng.randrange(-128, 129)/128, rng.randrange(-256, 257)/128)
                  for _ in range(4)) for _ in keys]
    native_words = [attention_words(r, (bank[p] for p in ids)) for r, ids in enumerate(references)]
    differing = emitted_bits = output_diff = output_bits = 0
    for b in (16, 32):
        fetches = 0
        for start in range(0, len(queries), b):
            group = masks[start:start + b]
            union = set().union(*(a for _, a in group))
            assert len(union) <= len(group[0][1]) + sum(
                len(curr[1] - prev[1]) for prev, curr in zip(group, group[1:])
            )
            cache = {p: keys[p] for p in union}
            fetches += len(cache)
            picked_rows = []
            for r, (inside, amb) in enumerate(group, start):
                ordered = sorted(amb, key=lambda p: (-native_score(queries[r], cache[p]), p))
                chosen = sorted(inside.union(ordered[:k - len(inside)]))
                assert len(chosen) == k
                differing += sum((a ^ b_id).bit_count()
                                 for a, b_id in zip(chosen, references[r], strict=True))
                emitted_bits += 32 * k
                picked_rows.append(set(chosen))
            # Active row masks scatter each physical load into the proper chronological stream.
            row_streams = [[] for _ in picked_rows]
            for p in sorted(set.union(*picked_rows)):
                record = bank[p]
                for stream, ids in zip(row_streams, picked_rows, strict=True):
                    if p in ids:
                        stream.append(record)
            for r, stream in enumerate(row_streams, start):
                words = attention_words(r, stream)
                output_diff += sum((x ^ y).bit_count() for x, y in zip(words, native_words[r], strict=True))
                output_bits += 8*len(words)
        print(f"  Bq={b}: {fetches} distinct native fetches over {len(queries)//b} tile(s)")
    assert differing == output_diff == 0
    print(f"  {differing}/{emitted_bits} differing selected-ID bits, {output_diff}/{output_bits} "
          f"differing FP32 attention bits; {32*pools} Q8×K8 bands enclosed")


def ambiguity_obstructions():
    for a, threshold in [(F(8, 100), F(930, 1000)), (F(133, 1000), F(989, 1000))]:
        u = 1 - (1-a)**32
        assert u > threshold and F(134, 512) + u > 1
        print(f"  independent a={float(a):.3f}, E[union/I]={float(u):.8f}")
    # All rows select the SAME 512 IDs. Different boundary IDs straddle the cutoff.
    i, k = 4096, 512
    masks = []
    for r in range(32):
        border = {p for p in range(i) if (p-r) % 32 < 3}
        intervals = [(9, 12) if p in border else (20, 20) if p < k else (0, 0) for p in range(i)]
        truth = [11 if p < k and p in border else 10 if p in border else lo
                 for p, (lo, _) in enumerate(intervals)]
        inside, amb = classify(intervals, k)
        assert amb == border and len(amb) == 384
        assert inside | set(sorted(amb, key=lambda p: (-truth[p], p))[:k-len(inside)]) == set(range(k))
        masks.append(amb)
    assert len(set.union(*masks)) == i
    print("  identical top-512 with 9.375% row ambiguity and 100% tile union")


def softmax(z):
    m = max(z)
    w = [math.exp(t - m) for t in z]
    total = math.fsum(w)
    return [v / total for v in w]


def mean(p, v):
    return [dot(p, col) for col in zip(*v, strict=True)]


def hadamard64(x):
    result = list(x)
    stride = 1
    while stride < 64:
        for start in range(0, 64, 2 * stride):
            for j in range(start, start + stride):
                a, b = result[j], result[j+stride]
                result[j], result[j+stride] = a+b, a-b
        stride *= 2
    return [a / 8 for a in result]


def reconstruct(x, limit, rotated):
    result = []
    for offset in range(0, len(x), 64):
        block = x[offset:offset+64]
        transformed = hadamard64(block) if rotated else block
        scale = max(map(abs, transformed)) / limit
        decoded = [round(t / scale) * scale if scale else 0.0 for t in transformed]
        result.extend(hadamard64(decoded) if rotated else decoded)
    return result


def on_sphere(rng, radius):
    x = [rng.uniform(-1, 1) for _ in range(256)]
    length = norm(x)
    return [t * radius / length for t in x]


def codec_fixture(radius_q, radius_k, radius_v, rng):
    """Norm-matched fixture using actual grid residuals, separate from trained-row reductions."""
    q = on_sphere(rng, radius_q)
    keys = [on_sphere(rng, radius_k) for _ in range(32)]
    values = [on_sphere(rng, radius_v) for _ in keys]
    logits = [dot(q, key) for key in keys]
    original = mean(softmax(logits), values)
    diam = max(max(c)-min(c) for c in zip(*values, strict=True))
    results = []
    for limit, rotated in ((127, False), (7, True)):
        kr = [reconstruct(key, limit, rotated) for key in keys]
        vr = [reconstruct(v, limit, rotated) for v in values]
        # Post-RoPE keys are quantized and reconstructed in their original basis.
        approx = [dot(q, key) for key in kr]
        gamma = max(abs(a-b) for a, b in zip(logits, approx, strict=True))
        e_v = max(abs(a-b) for v, w in zip(values, vr, strict=True) for a, b in zip(v, w, strict=True))
        predicted = mean(softmax(approx), vr)
        actual = max(abs(a-b) for a, b in zip(original, predicted, strict=True))
        bound = diam * math.tanh(gamma/2) + e_v
        assert 0 < actual <= bound + 1e-12
        results.append(f"{actual:.5f}/{bound:.5f}")
    return ", ".join(results)


def mass_checks(mass, spread):
    # Sharp binary row (can be realized by log-mass logits for 0<M<1).
    p = softmax([math.log(mass), math.log1p(-mass)]) if mass < 1 else [1.0, 0.0]
    assert math.isclose(dot(p, [0.0, spread]), (1-mass)*spread, abs_tol=1e-13)
    assert math.isclose(dot(p, [spread, spread]), spread, abs_tol=1e-13)
    # A non-extremal, two-coordinate, four-token row checks renormalization.
    p = [0.25*mass, 0.4*(1-mass), 0.75*mass, 0.6*(1-mass)]
    values = [[0.0, 2.0], [1.0, 1.5], [-1.0, 0.0], [2.0, -0.5]]
    full = mean(p, values)
    selected = mean([0.25, 0.75], [values[0], values[2]])
    tail = mean([0.4, 0.6], [values[1], values[3]])
    assert all(math.isclose(f-s, (1-mass)*(t-s), abs_tol=1e-14)
               for f, s, t in zip(full, selected, tail, strict=True))


def profile_checks(profile):
    model = profile["model"]
    assert profile["schema_version"] == "1.0.0" and model["dumped_tokens"] == 17704
    assert model["main_attention"]["gqa_ratio"] == 12 and model["main_attention"]["head_dim"] == 256
    assert model["indexer"]["head_dim"] == 128 and model["audited_layers"] == [3, 23, 43]
    rng = random.Random(1754)
    for layer in model["audited_layers"]:
        name = f"L{layer}"
        row = profile["layers"][name]
        ix, main = row["indexer"], row["main_attention"]
        screen = ix["per_pool_int8_int4_exact_screening_16k"]["int8_exact_screen"]
        assert abs(sum(screen[k] for k in ("def_in_pct", "def_out_pct", "ambig_pct"))-100) < 0.011
        assert 7.9 < screen["ambig_pct"] < 13.3
        window = ix["adjacent_query_top512_overlap_16k"]["contiguous_window_union"]
        assert window["M=16"]["mean_union_pools"] < window["M=32"]["mean_union_pools"] < 4096
        h = main["horizons"]["16k"]
        assert set(main["horizons"]) == {"4k", "16k"}
        masses = [main["horizons"][s]["softmax_concentration"]["qsa_selected_2048_mass_captured"]["p50"]
                  for s in ("4k", "16k")]
        assert 0 < masses[1] < masses[0] < 1
        norms = main["norms_and_value_spread_16k"]
        spread = norms["S_V_global_per_coord_range"]["max"]
        for m in (*masses, 1.0):
            mass_checks(m, spread)
        # The published D_V is centered on each block mean. S_V is a full-sample diameter.
        rank = main["svd_structure"]["K_global_post_rope"]
        eff = rank["effective_rank_participation_ratio"]
        capture = rank["cum_var_at_k"]["16"]
        assert capture <= math.sqrt(16/eff)
        tail_cert = h["softmax_concentration"]["renyi_half_S2"]["p50"] / 8192
        assert tail_cert > 0.001/spread
        ratios = h["gqa_12head_cross_head"]["union_over_12K_ratio"].values()
        assert all(1/12 <= f <= 1 for f in ratios)
        prerope = ix["box_geometry_16k_chronological_pre_rope"]["16"]
        clustered = ix["box_geometry_16k_subspace_and_clustered_W16"]["W16_kmeans_nope64_only"]
        assert prerope["pruned_frac_below_t512"] == 0
        assert 4.47 < clustered["ratio_p50_cap_to_t512"] < 4.64
        print(f"  {name}: amb={screen['ambig_pct']:.2f}%, mean top-512 union32="
              f"{window['M=32']['mean_union_pools']:.1f}, M4/M16={masses[0]:.6f}/{masses[1]:.6f}, "
              f"PR={eff:.3f}, entropy certificate={tail_cert:.6f}")
        radii = [norms[k]["p50"] for k in ("u_scaled_L2", "K_L2", "V_L2")]
        print("    norm-matched fixtures, actual L∞/bound (Q8, H64-Q4): "
              + codec_fixture(*radii, rng))
        # Ideal symmetric per-block scales, applied to the sampled norm maxima.
        outward = 0.0000005  # Six fractional digits in the extractor's norm summaries.
        gamma = (norms["u_scaled_L2"]["max"]+outward)*4*(norms["K_L2"]["max"]+outward)/127
        eps_v = (norms["V_L2"]["max"]+outward)/254
        bound = (spread+outward)*math.tanh(gamma/2) + eps_v
        print(f"    native-block Q8 max-norm envelope: γ≤{math.ceil(1e5*gamma)/1e5:.5f}, "
              f"εV≤{math.ceil(1e5*eps_v)/1e5:.5f}, output≤{math.ceil(bound*1e5)/1e5:.5f}")


def geometric_checks():
    assert math.cosh(16) > 4_000_000 and math.exp(4.5) > 90
    assert 2.25 * math.sinh(1.87) > 0.001 and F(4, 84) < F("0.048")
    # Same marginal width for alternating signs and every cluster, with an actual box corner.
    for d in (64, 128):
        q = [(-1)**j for j in range(d)]
        corner = q.copy()
        assert dot(q, corner) == d and math.isclose(norm(q)*norm(corner), d)
        assert math.isclose(d / norm(q), math.sqrt(d))
    # Orthonormal inverse H64 turns coherent errors into an 8x single coordinate;
    # a uniformly chosen signed axis gives isotropic second moments exactly.
    e = 9.92 / 30
    assert math.isclose(hadamard64([e]*64)[0], 8*e)
    assert math.isclose(sum(x*x for x in hadamard64([e]+[0.0]*63)), e*e)
    # A symmetric per-record INT4 codec can realize a large error even at QFN-sized norms.
    span = F("9.92")
    peak = 8*span/11
    source = hadamard64([peak] + [peak/14]*63)
    assert max(map(abs, source))*2 == span and 7 < norm(source) < 8.5
    decoded = reconstruct(source, 7, True)
    worst = max(abs(a-b) for a, b in zip(source, decoded, strict=True))
    assert worst == 9*span/22 and worst > 4
    print(f"  H64 symmetric INT4 midpoint witness: span={float(span)}, "
          f"L2={norm(source):.5f}, attained L∞ loss={float(worst):.5f}")
    h = [set(range(20*j, 20*j+64)) for j in range(12)]
    u = len(set.union(*h))
    assert 64 <= u <= 12*64 - sum(len(a & b) for a, b in zip(h, h[1:]))
    assert set.intersection(*(set(range(284))-s for s in h)) == set()
    print(f"  heavy-union fixture {u}/768 IDs, joint skip empty; coherent H64 bound {8*e:.5f}")


def roofline_checks():
    for memory, b, counts in [(65536, 16, (147, 39, 39)), (65536, 32, (171, 45, 46)),
                               (49152, 16, (205, 54, 55)), (49152, 32, (256, 68, 69))]:
        slots = [(memory-b*512)//s for s in (512, 134, 136)]
        assert tuple((16384+c-1)//c for c in slots) == counts
        for s, c in zip((512, 134, 136), slots, strict=True):
            assert c*s <= memory-b*512 < (c+1)*s
    for device, bw, rate, expected in [
        ("MI50", "876.8", "11.76", F(20, 7)), ("7900 XTX", "960", "61.4", F(32768, 16885)),
        ("RTX 3090", "873.8", "37.3", F(279616, 116529))
    ]:
        bw, rate = F(bw), F(rate)*1000
        dense = max(512/bw, 32768/rate)
        staged = max(136/bw, 8192/rate) + max(128/bw, 32768/(10*rate))
        assert dense/staged == expected
        print(f"  {device} conditional score-only gain {float(expected):.4f}x")
    index_fraction, kv_fraction = F(136, 512)+F(1, 4), F(1, 4)
    for horizon, index, fa4, fa1, targets in [
        ("16K", "8.43", "18.26", "46.14", (F(10048, 3355), F(6848, 1993))),
        ("64K", "22.64", "19.95", "47.68", (F(34072, 13329), F(56256, 18875))),
        ("262K projection", "90.56", "19.95", "47.68", (F(44204, 20673), F(27648, 11723)))
    ]:
        index = F(index)
        for tp, fa, expected in zip((4, 1), (F(fa4), F(fa1)), targets, strict=True):
            total = index + fa
            candidate = index*index_fraction + fa*kv_fraction
            assert total/candidate == expected
            print(f"  {horizon} TP{tp}: {float(total):.2f} → {float(candidate):.5f} ms, "
                  f"{float(expected):.4f}x conditional; stage-only ceilings "
                  f"{float(total/fa):.4f}/{float(total/index):.4f}x")
    assert F("22.64")+F("47.68")-F("70.31") == F("0.01")


def main():
    with PROFILE.open(encoding="utf-8") as source:
        profile = json.load(source)
    print("Trained profile reductions and norm-matched codec fixtures")
    profile_checks(profile)
    print("Certified dyadic score fixtures and union counterexamples")
    selection_tile()
    ambiguity_obstructions()
    geometric_checks()
    print("Exact rational rooflines")
    roofline_checks()


if __name__ == "__main__":
    main()
