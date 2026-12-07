"""Reproduce profile arithmetic and exercise Tracks 50–52 on deterministic CPU witnesses."""

import json
import math
import random
import struct
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path

PROFILE = Path(__file__).resolve().parent / "data" / "qfn_empirical_activation_profile.json"
D, HEADS, K = 128, 4, 512
MASKS = [s for n in range(HEADS + 1) for s in combinations(range(HEADS), n)]
HI = tuple(range(12)) + tuple(range(32, 44))
LO = tuple(i for i in range(D) if i not in HI)
F32 = struct.Struct("<f")
F16 = struct.Struct("<e")
GAMMA = 14 * 2**-24 / (1 - 14 * 2**-24)


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def f16(x):
    return F16.unpack(F16.pack(x))[0]


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def norm(x):
    return math.sqrt(dot(x, x))


def minus(x, y):
    return [a - b for a, b in zip(x, y, strict=True)]


def quant(x, bits):
    """Symmetric per-vector nearest-even codec, including the all-zero block."""
    limit = 2**(bits - 1) - 1
    scale = max(map(abs, x)) / limit
    codes = [round(v / scale) if scale else 0 for v in x]
    assert max(map(abs, codes)) <= limit
    return scale, codes, [i * scale for i in codes]


def calibrate(profile):
    model = profile["model"]
    idx = model["indexer"]
    assert model["name"] == "Qwen3.8-Flash-Next-UD-Q4_K_XL"
    assert (model["dumped_tokens"], model["audited_layers"]) == (17704, [3, 23, 43])
    assert (idx["head_dim"], idx["q_heads"], idx["top_k_pools"], idx["pool_size"]) == (D, HEADS, K, 4)
    assert math.isclose(idx["scale"], 1 / math.sqrt(D), rel_tol=1e-15)
    print("Published 16K calibration, byte model with six metadata bytes")
    print("layer   out%    in%   amb%   bytes    gain   post/pre cosine   high-K%")
    for name in ("L3", "L23", "L43"):
        ix = profile["layers"][name]["indexer"]
        stats = ix["per_pool_int8_int4_exact_screening_16k"]
        q8, q4 = stats["int8_exact_screen"], stats["int4_exact_screen"]
        out, inside, amb = [Fraction(str(q8[key])) for key in ("def_out_pct", "def_in_pct", "ambig_pct")]
        assert abs(out + inside + amb - 100) <= Fraction(1, 100)
        cost = 134 + 512 * amb / 100
        assert (cost < 512) == (amb / 100 < Fraction(378, 512))
        assert q4["ambig_pct"] == 100 and q4["def_out_pct"] == q4["def_in_pct"] == 0
        assert q8["t_L"] < ix["score_cdf"]["16k_I4096"]["s_512"] < q8["t_H"]
        cosine = ix["consecutive_cosine_similarity"]
        post, pre = (cosine[f"pooled_keys_{frame}_rope"]["1"]["p50"] for frame in ("post", "pre"))
        high = ix["svd_and_band_structure"]["bands_energy_keys"]["rope_high24_pct"]
        assert all(.74 <= c <= .82 and .3276 <= 1-c*c <= .4524 for c in (pre, post))
        print(f"{name:4} {float(out):6.2f} {float(inside):6.2f} {float(amb):6.2f} "
              f"{float(cost):7.3f} {float(512/cost):6.3f}   {post:.5f}/{pre:.5f}    {high:.3f}")
        windows = ix["adjacent_query_top512_overlap_16k"]["contiguous_window_union"]
        for m in (4, 8, 16, 32):
            row = windows[f"M={m}"]
            mean_u = Fraction(str(row["mean_union_pools"]))
            mean_r = Fraction(str(row["kv_reuse_factor_M512_over_U"]))
            aggregate_r = m*K / mean_u
            # Jensen on the unrounded means, with the extractor's rounding cells.
            assert m*K / (mean_u + Fraction(1, 20)) <= mean_r + Fraction(1, 2000)
            assert K <= mean_u <= m*K and aggregate_r * (mean_u / K) == m
    print("Contiguous-window mean reuse (M=4/8/16/32); last-row 4K/16K cutoffs")
    for name, layer in profile["layers"].items():
        ix = layer["indexer"]
        windows = ix["adjacent_query_top512_overlap_16k"]["contiguous_window_union"]
        reuse = [windows[f"M={m}"]["kv_reuse_factor_M512_over_U"] for m in (4, 8, 16, 32)]
        cdf = ix["score_cdf"]
        thresholds = [cdf[h]["s_512"] for h in ("4k_I1024", "16k_I4096")]
        print(f"{name}: " + "/".join(f"{r:.3f}" for r in reuse)
              + "  " + "/".join(f"{t:.4f}" for t in thresholds))
    for tokens in (16384, 65536, 262144):
        pools = tokens // idx["pool_size"]
        allowances = (Fraction(134-86, 512)*pools, Fraction(134-102, 512)*pools)
        print(f"{tokens} tokens, strict INT5/INT6 excess replay budgets < {allowances[0]}/{allowances[1]} pools")


def native_score(heads, key, scale):
    """FP32 schedule on dyadic test operands whose lane FMAs are exact before rounding."""
    total = 0.0
    for q in heads:
        lane = [0.0] * 32
        for j in range(D):
            lane[j % 32] = f32(lane[j % 32] + q[j]*key[j])
        for stride in (16, 8, 4, 2, 1):
            lane = [f32(lane[i] + lane[i + stride]) for i in range(stride)]
        total = f32(total + max(0.0, lane[0]))
    return f32(total * scale)


def joint_query_data(heads, decoded):
    result = []
    for subset in MASKS:
        real = [sum(heads[h][i] for h in subset) for i in range(D)]
        proxy = [sum(decoded[h][i] for h in subset) for i in range(D)]
        result.append((subset, norm(real), sum(map(abs, real)), norm(proxy),
                       sum(map(abs, proxy)), norm(minus(real, proxy))))
    return result


def screen_fixture(scale):
    """Tie-safe two-sided replay on Q8 × K8, with exact native reference only for validation."""
    rng = random.Random(17)
    heads = [[rng.randint(-256, 256) / 128 for _ in range(D)] for _ in range(HEADS)]
    keys = [[rng.randint(-256, 256) / 128 for _ in range(D)] for _ in range(768)]
    scores = [native_score(heads, key, scale) for key in keys]
    boundary = sorted(range(len(keys)), key=lambda i: (-scores[i], i))[K-1]
    keys.extend([keys[boundary]] * 8)
    scores.extend([scores[boundary]] * 8)
    q8 = [quant(q, 8) for q in heads]
    query_data = joint_query_data(heads, [decoded for _, _, decoded in q8])
    qnorms = sum(map(norm, heads))
    intervals = []
    for key, score in zip(keys, scores, strict=True):
        step, kcode, kh = quant(key, 8)
        residual = norm(minus(key, kh))  # Stored/rounded upward by an implementing codec.
        proxy_norm = norm(kh)
        key_bound = proxy_norm + residual
        centers = []
        for qstep, qcode, _ in q8:
            full = dot(qcode, kcode)
            packed = sum(dot(qcode[i:i+4], kcode[i:i+4]) for i in range(0, D, 4))
            assert full == packed and abs(full) <= D*127**2 < 2**31
            centers.append(packed*qstep*step)
        lowers, uppers = [], []
        for subset, nq, lq, nu, lu, errq in query_data:
            r = min(min(nq*residual, lq*step/2) + errq*proxy_norm,
                    min(nu*residual, lu*step/2) + errq*key_bound)
            center = sum(centers[i] for i in subset)
            lowers.append(center-r)
            uppers.append(center+r)
        margin = GAMMA * scale * qnorms * key_bound
        lo, hi = scale*max(lowers)-margin, scale*max(uppers)+margin
        assert lo <= score <= hi
        intervals.append((lo, hi))
    tlo, thi = (sorted((band[j] for band in intervals), reverse=True)[K-1] for j in (0, 1))
    inside = [i for i, (lo, _) in enumerate(intervals) if lo > thi]
    outside = [i for i, (_, hi) in enumerate(intervals) if hi < tlo]
    ambig = [i for i, (lo, hi) in enumerate(intervals) if lo <= thi and hi >= tlo]
    refined = {i: native_score(heads, keys[i], scale) for i in ambig}
    picked = inside + sorted(ambig, key=lambda i: (-refined[i], i))[:K-len(inside)]
    reference = sorted(range(len(keys)), key=lambda i: (-scores[i], i))[:K]
    assert len(inside) + len(outside) + len(ambig) == len(keys)
    assert inside and outside and ambig and boundary in reference and len(scores)-1 not in reference
    staged_fixtures(heads, keys, scores, scale)
    id_bytes = struct.Struct(f"<{K}I")
    assert id_bytes.pack(*sorted(picked)) == id_bytes.pack(*sorted(reference))
    print(f"Q8 × K8 fixture: {len(keys)} enclosed FP32 scores, {len(inside)} in, "
          f"{len(outside)} out, {len(ambig)} replayed, 0 differing bits across {K} IDs")


def staged_fixtures(heads, keys, scores, scale):
    """Actually read stage two only for stage-one ambiguous IDs in each CPU fixture."""
    mass_factor = scale * sum(map(norm, heads))
    head_norms = list(map(norm, heads))
    hi_norms = [norm([q[j] for j in HI]) for q in heads]

    def key_band(i, bits):
        step, _, proxy = quant(keys[i], bits)
        residual = norm(minus(keys[i], proxy))
        radii = [min(n*residual, step/2*sum(map(abs, q))) for n, q in zip(head_norms, heads, strict=True)]
        centers = [dot(q, proxy) for q in heads]
        margin = GAMMA * mass_factor * (norm(proxy)+residual)
        return (scale*sum(max(0., c-r) for c, r in zip(centers, radii, strict=True))-margin,
                scale*sum(max(0., c+r) for c, r in zip(centers, radii, strict=True))+margin)

    # These sidecar norms would be computed at write time and stored with outward rounding.
    high_key_norms = [norm([key[j] for j in HI]) for key in keys]
    key_norms = list(map(norm, keys))

    retained = [[key[j] for j in LO] for key in keys]
    low_heads = [[q[j] for j in LO] for q in heads]

    def low_band(i):
        centers = [dot(q, retained[i]) for q in low_heads]
        radii = [n*high_key_norms[i] for n in hi_norms]
        margin = GAMMA * mass_factor * key_norms[i]
        return (scale*sum(max(0., c-r) for c, r in zip(centers, radii, strict=True))-margin,
                scale*sum(max(0., c+r) for c, r in zip(centers, radii, strict=True))+margin)

    def classify(bands, k):
        if k == 0:
            return [], []
        if k == len(bands):
            return list(bands), []
        lower, upper = (sorted((v[j] for v in bands.values()), reverse=True)[k-1] for j in (0, 1))
        return ([i for i, (lo, _) in bands.items() if lo > upper],
                [i for i, (lo, hi) in bands.items() if lo <= upper and hi >= lower])

    reference = set(sorted(range(len(keys)), key=lambda i: (-scores[i], i))[:K])
    first = {i: key_band(i, 5) for i in range(len(keys))}
    inside, amb = classify(first, K)
    second = {}
    for i in amb:
        lo, hi = key_band(i, 6)
        second[i] = max(first[i][0], lo), min(first[i][1], hi)
    final_in, replay = classify(second, K-len(inside))
    for bands in (first, second):
        assert all(lo <= scores[i] <= hi for i, (lo, hi) in bands.items())
    rescored = {i: native_score(heads, keys[i], scale) for i in replay}
    picked = inside + final_in + sorted(replay, key=lambda i: (-rescored[i], i))[:K-len(inside)-len(final_in)]
    assert set(picked) == reference
    cost = Fraction(86*len(keys)+102*len(amb)+512*len(replay), len(keys))
    print(f"INT5 to INT6 fixture: {len(amb)} stage-two reads, {len(replay)} FP32 reads, "
          f"{float(cost):.2f} B/pool, exact selection")
    first = {i: low_band(i) for i in range(len(keys))}
    assert all(lo <= scores[i] <= hi for i, (lo, hi) in first.items())
    inside, amb = classify(first, K)
    # Gather the remaining 24 coordinates and restore the native interleaved FMA order.
    rescored = {}
    for i in amb:
        restored = [0.] * D
        for j, x in zip(LO, retained[i], strict=True):
            restored[j] = x
        for j in HI:
            restored[j] = keys[i][j]
        rescored[i] = native_score(heads, restored, scale)
    assert set(inside + sorted(amb, key=lambda i: (-rescored[i], i))[:K-len(inside)]) == reference
    print(f"104D split fixture: {len(amb)}/{len(keys)} high-band fetches, exact selection")


def obstruction_fixtures():
    assert D*127**2 == 2064512 and D*128**2 < 2**31
    # q=k=2, qhat=khat=1. Both mixed caps and the proxy-centered three-term cap equal 3.
    assert 2*1+1*1 == 1*1+1*1+1*1 == 2*2-1*1
    assert math.sqrt(4) == 2 and norm([4]) == 4
    # half=1/2, ||e||=1 (four saturated coordinates). For a sparse dead head
    # the minimum singleton cap need not bound the increment of the minimum joint cap.
    def cap(x):
        return min(norm(x), sum(map(abs, x))/2)
    main = [10] + [1]*15
    dead = [1] + [0]*15
    v = [-.5, 10] + [0]*14
    together = [a+b for a, b in zip(main, dead, strict=True)]
    assert dot(dead, v) + cap(dead) == 0
    assert dot(together, v) + cap(together) > dot(main, v) + cap(main)
    # In a uniform-width bank, the upper tail alone cannot certify total ambiguity.
    for tail, expected_out in ((10, 0), (0, 1)):
        centers = [11] + [10]*511 + [tail]
        assert 2 > max(centers)-10
        assert sum(c+1 < 10-1 for c in centers) == expected_out
        assert all(c-1 < 10+1 for c in centers)
    # The threshold rises in this nested bank, but only two of eight high endpoints clear it.
    lows, highs = [1, 0], [1, 0]
    def out_fraction():
        return Fraction(sum(h < max(lows) for h in highs), len(highs))
    assert out_fraction() == Fraction(1, 2)
    lows.extend([2]*6)
    highs.extend([3]*6)
    assert out_fraction() == Fraction(2, 8)


def codec_fixtures(profile):
    hot = [14, 1] + [0]*30 + ([1] + [0]*31)*3
    flat = [14, 1] * 64
    for key, expected in ((hot, (2, 1)), (flat, (8, 8)), ([14]+[0]*127, (0, 0))):
        full = quant(key, 4)[2]
        blocks = [quant(key[i:i+32], 4)[2] for i in range(0, D, 32)]
        split = [x for block in blocks for x in block]
        e = minus(key, split)
        assert dot(e, e) == sum(dot(e[i:i+32], e[i:i+32]) for i in range(0, D, 32))
        assert (norm(minus(key, full)), norm(e)) == expected
    assert len(LO) == 104 and len(HI) == 24
    for name, layer in profile["layers"].items():
        c = layer["indexer"]["consecutive_cosine_similarity"]["pooled_keys_post_rope"]["1"]["p50"]
        # A constructed unit-circle trajectory at the layer's median post-RoPE cosine.
        angle = math.acos(c)
        rng = random.Random(51)
        v = [rng.uniform(-1, 1) for _ in range(D)]
        length = norm(v)
        v = [x/length for x in v]
        w = [rng.uniform(-1, 1) for _ in range(D)]
        projection = dot(w, v)
        w = minus(w, [projection*x for x in v])
        length = norm(w)
        w = [x/length for x in w]
        for bits in (5, 6):
            maximum = 0.
            old = v
            decoder = quant(v, bits)[2]
            for i in range(1, 65):
                x = [math.cos(i*angle)*a + math.sin(i*angle)*b for a, b in zip(v, w, strict=True)]
                assert math.isclose(dot(x, old), c, abs_tol=1e-12)
                assert math.isclose(norm(minus(x, [c*t for t in old]))**2, 1-c*c, abs_tol=1e-12)
                a = dot(x, decoder) / dot(decoder, decoder)
                prediction = [a*t for t in decoder]
                r = minus(x, prediction)
                assert abs(dot(r, decoder)) < 1e-12
                step, _, encoded = quant(r, bits)
                decoder = [p+z for p, z in zip(prediction, encoded, strict=True)]
                err = minus(x, decoder)
                assert norm(minus(err, minus(r, encoded))) < 1e-14
                assert max(map(abs, err)) <= step/2 + 1e-14
                maximum = max(maximum, norm(err))
                lo = sum(x[j]*v[j] for j in LO)
                hi = sum(x[j]*v[j] for j in HI)
                assert math.isclose(lo+hi, dot(x, v), abs_tol=1e-14)
                assert abs(hi) <= norm([x[j] for j in HI])*norm([v[j] for j in HI]) + 1e-14
                old = x
            print(f"{name} synthetic INT{bits} feedback: 64 local errors enclosed, peak norm {maximum:.5f}")
    for bits, first in ((5, 9), (6, 13)):
        step = D*bits//8 + 6
        for length in range(1, 65):
            average = Fraction(512+(length-1)*step, length)
            assert average == step + Fraction(512-step, length)
            assert (average < 134) == (length >= first)
    # A unit step always rounds to zero on this open-loop 4-unit grid.
    decoder = 0
    for i in range(1, 65):
        decoder += 4*round(1/4)
        assert i-decoder == i
    print("K32 hot/flat/grid-aligned norm ratios 2:1, 8:8, 0:0; open-loop unit drift reaches 64")


def prefill_fixtures():
    rng = random.Random(52)
    rows = [set(rng.sample(range(2048), K)) for _ in range(32)]
    # Actual bit pattern of an order- and boundary-sensitive local reducer.
    def reduce_tile(values):
        logits = [s for s, _ in values]
        m = max(logits)
        weights = [f16(math.exp(s-m)) for s in logits]
        return F32.pack(sum(w*v for w, (_, v) in zip(weights, values, strict=True))/sum(weights))

    def payload(row, pool):
        return [(((11*pool + 5*row + j) % 23)/8, ((pool + 7*j) % 19)/8) for j in range(4)]

    checked = 0
    for m in (4, 8, 16, 32):
        selected = rows[:m]
        masks = {}
        for r, row in enumerate(selected):
            for p in row:
                masks.setdefault(p, []).append(r)
        u = len(masks)
        assert sum(map(len, masks.values())) == m*K
        assert Fraction(m*K, u)*Fraction(u, K) == m
        for t in (1, 2, 4, m+1):
            counts = Counter(map(len, masks.values()))
            core = sum(n for pop, n in counts.items() if pop >= t)
            direct = sum(pop*n for pop, n in counts.items() if pop < t)
            saved = sum((pop-1)*n for pop, n in counts.items() if pop >= t)
            for d in (8, 16384):
                assert ((core+direct)*8192 + core*d < m*K*8192) == (core*d < saved*8192)
            if t == 2:
                assert core + direct == u
        pending = [[] for _ in selected]
        emitted = [bytearray() for _ in selected]
        for p, consumers in sorted(masks.items()):
            for r in consumers:
                pending[r].extend(payload(r, p))
                if len(pending[r]) == 64:
                    emitted[r].extend(reduce_tile(pending[r]))
                    pending[r].clear()
        for r, row in enumerate(selected):
            trace = [sv for p in sorted(row) for sv in payload(r, p)]
            reference = b"".join(reduce_tile(trace[j:j+64]) for j in range(0, len(trace), 64))
            assert not pending[r] and emitted[r] == reference
            checked += len(reference)//4
    # One foreign pool pushes pool 15 into the next 64-token union tile.
    assert (15//16, (15+1)//16) == (0, 1)
    # A moderate max shift changes a normal half-weight and then the normalized value.
    logits = (0., -.7)
    def weighted(m, round_weight):
        a, b = [round_weight(math.exp(s-m)) for s in logits]
        return b/(a+b)
    assert math.isclose(weighted(0, float), weighted(1, float), abs_tol=1e-15)
    delta = abs(weighted(0, f16)-weighted(1, f16))
    assert 0 < delta < 1e-3 and f16(2**-25) == 0
    for reuse in (Fraction(1), Fraction(11, 5), Fraction(17, 2)):
        for h, v in ((10, 5), (5, 10)):
            for overhead in (0, 1, 6):
                speed = Fraction(max(h, v), max(h/reuse, v+overhead))
                if v >= h:
                    assert speed <= 1 and (overhead == 0 or speed < 1)
                else:
                    assert speed == min(reuse, Fraction(h, v+overhead))
    print(f"Compaction: {checked} FP32 tile words, 0 differing bits; "
          f"two-weight FP16 max-shift witness |delta|={delta:.8f}")


def main():
    with PROFILE.open(encoding="utf-8") as source:
        profile = json.load(source)
    calibrate(profile)
    screen_fixture(f32(profile["model"]["indexer"]["scale"]))
    obstruction_fixtures()
    codec_fixtures(profile)
    prefill_fixtures()


if __name__ == "__main__":
    main()
