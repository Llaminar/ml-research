"""Track 70. Run with Python 3.10+ from any directory; all inputs are local."""
import json
import math
import random
import struct
from dataclasses import dataclass
from fractions import Fraction
from operator import mul
from pathlib import Path
from statistics import median

PROFILE = Path(__file__).resolve().parent / "docs/qfn_live_numerical_profile_q4kxl.json"
V, D, M = 4096, 256, 16
NATIVE_GRID, SHADOW_GRID, H_GRID = 1024, 8192, 4
TICKS = SHADOW_GRID * H_GRID
NATIVE_BLOCK = struct.Struct("<e32b")
HALF = struct.Struct("<e")
F32 = struct.Struct("<f")
# Signed codes, group length, packed bytes at d=2560. Q3 reserves one byte per group.
LAYOUTS = {"Q4_0": (4, 32, 1440), "Q3": (3, 64, 1080), "Q2_0": (2, 64, 720)}
Q = Fraction


def quantile(xs, q):
    s = sorted(xs)
    index = (len(s) - 1) * q
    i = int(index)
    return s[i] + (index - i) * (s[min(i + 1, len(s) - 1)] - s[i])


def close(x, y, tol=0.00011):
    assert math.isclose(x, y, rel_tol=0.000008, abs_tol=tol), (x, y)


def read_profile():
    with PROFILE.open(encoding="utf-8") as source:
        data = json.load(source)
    assert data["schema"] == "qfn.live_numerical_profile.v1"
    a = data["package_a_hyperconnections_residuals_ple"]["final_norm"]
    b = data["package_b_moe_router_experts_lmhead"]
    static = b["static_weights"]["lmhead_static"]
    expected = dict(frob_norm=332.421, sigma_max=140.964, sigma_min=2.01298, kappa=70.0278,
                    stable_rank=5.56105, effective_rank=942.689, r90=2014, r99=2465,
                    s16_over_s1=.0688271, s64_over_s1=.0580397, s256_over_s1=.0499984,
                    row_norm_min=.316929, row_norm_p01=.468079, row_norm_p10=.554379,
                    row_norm_p50=.659176, row_norm_p90=.773621, row_norm_p99=.876645,
                    row_norm_max=1.41416, row_norm_mean=.66141)
    assert all(static[k] == v for k, v in expected.items())
    assert static["shape"] == [248320, 2560] and static["dtype"] == "Q8_0"
    close(static["frob_norm"]**2 / static["sigma_max"]**2, static["stable_rank"])
    close(static["sigma_max"] / static["sigma_min"], static["kappa"])
    gain = b["static_weights"]["output_hc_norm_static"]
    assert (gain["rms"], gain["min"], gain["max"]) == (4.01811, .632812, 13.375)
    close(gain["max"] / gain["min"], 21.136, .001)
    live = b["final_norm_and_lmhead"]
    rows = live["per_step"]
    assert len(rows) == live["n_total_steps"] == data["capture"]["lmhead_predictions"] == 64
    assert live["n_decode_steps"] == data["capture"]["decode_steps"] == 63
    assert data["capture"]["cross_verification"]["final_norm_vs_lmhead_in_max_diff"] == 0
    for i, r in enumerate(rows):
        assert r["step"] == i and r["is_prefill"] == (i == 0)
        assert r["top1_id"] != r["top2_id"] and r["h_norm"] > 0
        close(r["top1_logit"] - r["top2_logit"], r["margin_d12"])
        assert 0 < r["mass_top1"] <= r["mass_top5"] <= r["mass_top16"] <= 1
        close(r["margin_d12"] / (r["w1_minus_w2_norm"] * r["h_norm"]),
              r["adv_greedy_flip_rel_eps"], 1e-6)
    probs = (0, .1, .5, .9, 1)
    labels = ("min", "p10", "p50", "p90", "max")
    for cohort, summary in [(rows, "all_64_lmhead"), (rows[1:], "decode_lmhead")]:
        for field in ("margin_d12", "mass_top1", "mass_top5"):
            x = [r[field] for r in cohort]
            for p, label in zip(probs, labels):
                close(quantile(x, p), live[summary][field][label])
    for field, values in [("top1_logit", (13.4446, 19.8355, 22.5848, 31.21108, 35.2528)),
                          ("h_norm", (97.3401, 126.1238, 159.688, 188.5645, 204.02))]:
        for p, v, label in zip(probs, values, labels):
            obs = quantile([r[field] for r in rows], p)
            close(obs, v)
            if field == "h_norm":
                close(obs, live["final_norm_decode_trajectory"]["l2_norm"][label], .001)
    pf, dec = a["prefill_geom"], a["decode_geom"]
    assert (pf["T"], dec["T"]) == (595, 63)
    assert (pf["l2_mean"], pf["l2_p50"], pf["crest"]["mean"],
            pf["excess_kurtosis"]["mean"]) == (149.248, 149.274, 15.138, 47.5)
    assert pf["top8_channels"] == [2187, 2190, 634, 490, 88, 723, 2028, 1027]
    assert dec["top8_channels"] == [2187, 2190, 490, 634, 88, 723, 1027, 1921]
    for geom, other, energy, ch0 in [
            (pf, live["final_norm_prefill_all_tokens"], .24652, .10291),
            (dec, live["final_norm_decode_trajectory"], .31841, .12111)]:
        assert geom["top8_energy_mean"] == energy and geom["top8_channel_energy_fracs"][0] == ch0
        assert other["persistent_top8_channels"] == geom["top8_channels"]
    assert live["final_norm_decode_trajectory"]["top8_energy_frac"]["p50"] == .320306
    print("profile: 64 prediction records; 595 prefill tokens; 63 decode gaps verified")
    return static, rows, pf["top8_channels"]


def calibrate(static, rows, ratios):
    """Exact floor from monotonic bands, allowing the last printed digit to round."""
    v, d = static["shape"]
    f_lo, f_hi = Q("332.42"), Q("332.422")
    assert f_lo <= Q(str(static["frob_norm"])) <= f_hi
    # Ranks 65..256 each have sigma >= 7. The following band has mean squared
    # singular value at least that of ranks r90..d, which contain > F^2 / 10.
    assert (Q(str(static["sigma_max"])) - Q(".001")) * (
        Q(str(static["s256_over_s1"])) - Q(".0000001")) > 7
    last = d - static["r90"] + 1
    tail = (256 - 64) * 7**2 + Q(d - 256, last) * f_lo**2 / 10
    assert tail > f_hi**2 / 2 and tail / v > Q(47, 100)**2
    rms = math.sqrt(tail / v)
    frac = [r["top1_logit"] / (rms * r["h_norm"]) for r in rows]
    print(f"rank64 E_tail > {tail} ({float(tail/f_hi**2):.6%}); RMS floor ~{rms:.6f}; "
          f"required perpendicular fraction {min(frac):.4f}..{max(frac):.4f}")
    for name, rel in ratios.items():
        factor = math.sqrt(.68) if "+S8" in name else 1.0
        radii = [rel * static["row_norm_p50"] * r["h_norm"] * factor for r in rows]
        below = sum(a < r["top1_logit"] for a, r in zip(radii, rows))
        print(f"{name:18s} norm ratio {rel:.5f} H-factor {factor:.4f}  radius min/p50/max "
              f"{min(radii):.3f}/{median(radii):.3f}/{max(radii):.3f}  below top1 {below}/64")
    svd = [rms * r["h_norm"] for r in rows]
    print(f"SVD unit perpendicular fraction: {min(svd):.3f}/{median(svd):.3f}/{max(svd):.3f}")
    assert max(frac) < 1


def hadamard(t, g):
    return -1 if (t & g).bit_count() % 2 else 1


def make_fixture(static, live, source_channels):
    """Place controlled logits on 16 queries; fill their null space with dense row variation."""
    rng = random.Random(7022)
    hot = {c % D for c in source_channels}
    assert len(hot) == 8
    amplitude = [35] * D                       # quarter units
    for c, a in zip(source_channels, [53, 31, 28, 25, 22, 19, 17, 16]):
        amplitude[c % D] = a * H_GRID
    hidden = [[a * hadamard(t, j % M) for j, a in enumerate(amplitude)] for t in range(M)]
    h2 = sum(x*x for x in hidden[0])
    eta = sum(amplitude[c]**2 for c in hot) / h2
    assert .247 < eta < .32 and 97.3 < math.sqrt(h2)/H_GRID < 204
    # Uniformly spaced empirical quantiles. Endpoints come from the actual profile.
    knots = [(p, static["row_norm_" + k]) for p, k in
             [(0, "min"), (.01, "p01"), (.1, "p10"), (.5, "p50"),
              (.9, "p90"), (.99, "p99"), (1, "max")]]
    targets = []
    for i in range(V):
        p = i / (V-1)
        for (p0, v0), (p1, v1) in zip(knots, knots[1:]):
            if p <= p1:
                targets.append(v0 + (v1-v0)*(p-p0)/(p1-p0))
                break
    rng.shuffle(targets)
    amp = [a/H_GRID for a in amplitude]
    energy = [sum(x*x for x in amp[g::M]) for g in range(M)]
    peak = median(r["top1_logit"] for r in live)
    gap = median(r["margin_d12"] for r in live[1:])
    bank, norms = [], []
    for i, target in enumerate(targets):
        desired = [rng.uniform(-5, 5) for _ in range(M)]
        if i < 12*M:
            rank, t = divmod(i, M)
            desired[t] = peak - (0 if rank == 0 else gap + (rank-1)*.31)
        # Each Walsh group contributes one scalar to the 16 requested scores.
        group_dot = [sum(hadamard(t, g)*y for t, y in enumerate(desired))/M for g in range(M)]
        signal = [a*group_dot[j % M]/energy[j % M] for j, a in enumerate(amp)]
        noise = [rng.uniform(-1, 1) for _ in range(D)]
        proj = [sum(map(mul, noise[g::M], amp[g::M]))/energy[g] for g in range(M)]
        noise = [x-a*proj[j % M] for j, (x, a) in enumerate(zip(noise, amp))]
        scale = math.sqrt((target**2 - sum(x*x for x in signal)) / sum(x*x for x in noise))
        weights = [round(NATIVE_GRID*(x+scale*y)) for x, y in zip(signal, noise)]
        packed = bytearray()
        for j in range(0, D, 32):
            block = weights[j:j+32]
            stride = 1
            while max(map(abs, block)) > 127*stride:
                stride *= 2
            packed.extend(NATIVE_BLOCK.pack(stride/NATIVE_GRID, *(round(x/stride) for x in block)))
        bank.append(bytes(packed))
        norms.append(math.sqrt(sum(x*x for x in decode_native(packed))) / NATIVE_GRID)
    for p, val in knots:
        close(quantile(norms, p), val, .002)
    print(f"fixture V={V} d={D} positions={M} H={math.sqrt(h2)/H_GRID:.3f} eta={eta:.4%} "
          f"row norm p10/p50/p90={quantile(norms,.1):.4f}/{median(norms):.4f}/{quantile(norms,.9):.4f}")
    return bank, hidden, hot


def make_q6_bank(bank):
    """Pack one Q6_K superblock per row, with 16 signed subscales and a binary16 super-scale."""
    converted = []
    for row in bank:
        w = decode_native(row)
        scales = [max(1, (max(map(abs, w[j:j+16])) + 30)//31) for j in range(0, D, 16)]
        codes = [32 + round(x/scales[j//16]) for j, x in enumerate(w)]
        low, high = bytearray(128), bytearray(64)
        for j, code in enumerate(codes):
            half, offset = divmod(j, 128)
            band, lane = divmod(offset, 32)
            low[64*half + 32*(band % 2) + lane] |= (code & 15) << (4*(band//2))
            high[32*half + lane] |= (code >> 4) << (2*band)
        packed = bytes(low + high) + struct.pack("<16be", *scales, 1/NATIVE_GRID)
        assert len(packed) == 210
        assert decode_native(packed) == [(c-32)*scales[j//16] for j, c in enumerate(codes)]
        converted.append(packed)
    return converted


def decode_native(packed):
    weights = []
    if len(packed) == 210:
        *scales, delta = struct.unpack_from("<16be", packed, 192)
        for half in range(2):
            for band in range(4):
                for lane in range(32):
                    low = packed[64*half + 32*(band % 2) + lane] >> (4*(band//2))
                    high = packed[128 + 32*half + lane] >> (2*band)
                    code = (low & 15) + 16*(high & 3) - 32
                    weights.append(int(delta*NATIVE_GRID)*scales[len(weights)//16]*code)
    else:
        assert len(packed) == NATIVE_BLOCK.size*(D//32)
        for scale, *codes in NATIVE_BLOCK.iter_unpack(packed):
            stride = int(scale*NATIVE_GRID)
            weights.extend(stride*c for c in codes)
    return weights


def native_word(packed, h):
    """Exact dyadic MAC in this fixture. All FP32 partial sums fit the 24-bit significand."""
    w = decode_native(packed)
    assert max(map(abs, w))*max(map(abs, h))*len(h) < 2**24
    return F32.pack(sum(map(mul, w, h))/(NATIVE_GRID*H_GRID))


def encode_shadow(w, layout):
    """Return the actual packed shadow. Q4_0 pairs low/high nibbles 16 coordinates apart."""
    bits, group, _ = LAYOUTS[layout]
    limit = 1 << (bits-1)
    out = bytearray()
    for j in range(0, len(w), group):
        block = w[j:j+group]
        extreme = max(block, key=abs)
        # Signed peak becomes -limit. All block scales on this fixture fit binary16 exactly.
        scale = -extreme/(NATIVE_GRID*limit)
        if bits == 2:
            scale = -scale  # Q2_0 uses the alphabet -1,0,1,2.
        packed_scale = HALF.pack(scale)
        assert HALF.unpack(packed_scale)[0] == scale
        out.extend(packed_scale)
        codes = [min(2*limit-1, max(0, math.floor(-limit*x/extreme + .5) + limit))
                 if extreme else limit for x in block]
        if bits == 2:
            codes = [3-c for c in codes]
        if bits == 4:
            out.extend(codes[k] + (codes[k+16] << 4) for k in range(16))
        else:
            payload = sum(c << (k*bits) for k, c in enumerate(codes))
            out.extend(payload.to_bytes(group*bits//8, "little"))
            if bits == 3:
                out.append(0)
    return bytes(out)


def decode_shadow(packed, layout):
    bits, group, _ = LAYOUTS[layout]
    payload = group*bits//8
    stride = 2 + payload + int(bits == 3)
    weights = []
    for start in range(0, len(packed), stride):
        scale = HALF.unpack_from(packed, start)[0]*SHADOW_GRID
        assert scale.is_integer()
        raw = packed[start+2:start+2+payload]
        if bits == 4:
            codes = [v & 15 for v in raw] + [v >> 4 for v in raw]
        else:
            word = int.from_bytes(raw, "little")
            codes = [(word >> k*bits) & ((1 << bits)-1) for k in range(group)]
        offset = 1 if bits == 2 else 1 << (bits-1)
        weights.extend(int(scale)*(c-offset) for c in codes)
    return weights


def half_ticks(bits):
    """Every nonnegative finite binary16 value is an integer multiple of 2^-24."""
    exponent, mantissa = divmod(bits, 1024)
    assert 0 <= exponent < 31
    return mantissa if exponent == 0 else (1024+mantissa) << (exponent-1)


def radius_word(squared):
    """Least half word whose square covers the exact integer residual energy / 8192^2."""
    lo, hi = 0, 0x7BFF
    need = squared * ((1 << 24)//SHADOW_GRID)**2
    while lo < hi:
        mid = (lo+hi)//2
        if half_ticks(mid)**2 < need:
            lo = mid+1
        else:
            hi = mid
    assert half_ticks(lo)**2 >= need and (lo == 0 or half_ticks(lo-1)**2 < need)
    return lo


@dataclass
class ShadowRow:
    weights: list
    radius: int


def prepare(bank, layout, hot):
    rows, relative = [], []
    for packed in bank:
        w = decode_native(packed)
        raw = encode_shadow(w, layout)
        assert len(raw) == LAYOUTS[layout][2]*D//2560
        q = decode_shadow(raw, layout)
        for c in hot:
            side = HALF.pack(w[c]/NATIVE_GRID)
            q[c] = int(HALF.unpack(side)[0]*SHADOW_GRID)
            assert q[c] == 8*w[c]
        e2 = sum((8*x-y)**2 for x, y in zip(w, q))
        relative.append(math.sqrt(e2/sum((8*x)**2 for x in w)))
        rows.append(ShadowRow(q, radius_word(e2)))
    return rows, median(relative)


def intervals(prepared, h, hot):
    cold2 = sum(x*x for j, x in enumerate(h) if j not in hot)
    denom = (1 << 24)//SHADOW_GRID
    bounds = []
    for row in prepared:
        square = half_ticks(row.radius)**2 * cold2
        root = math.isqrt(square)
        width = (root + (root*root < square) + denom-1)//denom
        center = sum(map(mul, row.weights, h))
        bounds.append((center-width, center, center+width))
    return bounds


def screen(bounds, k, replay):
    # Warm-start with k real native scores. Charge these reads even if a seed loses.
    ids = range(len(bounds))
    seeds = sorted(ids, key=lambda i: (-bounds[i][1], i))[:k]
    scored = {i: replay(i) for i in seeds}
    value = lambda i: F32.unpack(scored[i])[0]
    worst = min(seeds, key=lambda i: (value(i), -i))
    seed_cut = value(worst)*TICKS
    lower_cut = sorted((lo for lo, _, _ in bounds), reverse=True)[k-1]
    for i, (_, _, upper) in enumerate(bounds):
        if i in scored or upper < max(seed_cut, lower_cut):
            continue
        if upper == seed_cut and i > worst:
            continue
        scored[i] = replay(i)
    answer = sorted(scored, key=lambda i: (-value(i), i))[:k]
    return [(i, scored[i]) for i in answer], set(scored)


def exhaustive(bank, hidden):
    # Separate row traversal and an explicit binary32 accumulator for the reference.
    reference = [[] for _ in hidden]
    for packed in bank:
        weights = [x/NATIVE_GRID for x in decode_native(packed)]
        for t, h in enumerate(hidden):
            acc = 0.0
            for x, a in zip(weights, h):
                acc = F32.unpack(F32.pack(acc+x*(a/H_GRID)))[0]
            reference[t].append(F32.pack(acc))
    peaks, gaps = [], []
    for scores in reference:
        best, second = sorted((F32.unpack(x)[0] for x in scores), reverse=True)[:2]
        peaks.append(best)
        gaps.append(best-second)
    close(median(peaks), 22.5848, .1)
    close(median(gaps), 2.68653, .25)
    print(f"exhaustive native fixture median peak={median(peaks):.4f}, gap={median(gaps):.4f}")
    return reference


def traffic_table(name, sets, layout, hot_count, k):
    for m in (1, 8, 16):
        counts = []
        for t in range(0, M, m):
            window = sets[t:t+m]
            u = len(set.union(*window))
            assert max(map(len, window)) <= u <= sum(map(len, window))
            counts.append(u)
        alpha = Q(sum(counts), V*len(counts))
        # Price the measured fraction at both widths. Directory and sidecar stay per row.
        ratios = []
        for width in (D, 2560):
            shadow = LAYOUTS[layout][2]*width//2560 + 2 + 2*hot_count
            for native in (2720*width//2560, 2100*width//2560):
                effective = shadow + alpha*native
                ratios.append(float(native/effective))
                assert (effective < native) == (alpha < 1-Q(shadow, native))
        print(f"{name:11s} k={k:2d} M={m:2d} union={counts} alpha={alpha} "
              f"byte ratios d256/d2560 (Q8,Q6)={' '.join(f'{r:.4f}' for r in ratios)}")


def verify_screens(bank, hidden, hot, reference, codec):
    ratios = {"Q4 3.5% scenario": .035}
    for layout, split in [("Q4_0", False), ("Q3", False), ("Q2_0", False),
                          ("Q4_0", True), ("Q2_0", True)]:
        channels = hot if split else set()
        name = layout + ("+S8" if split else "")
        prepared, ratios[name] = prepare(bank, layout, channels)
        reads = {1: [], 10: []}
        for h, words in zip(hidden, reference):
            bounds = intervals(prepared, h, channels)
            native = [F32.unpack(w)[0] for w in words]
            assert all(lo <= x*TICKS <= hi for (lo, _, hi), x in zip(bounds, native))
            order = sorted(range(V), key=lambda i: (-native[i], i))
            for k in reads:
                got, fetched = screen(bounds, k, lambda i: native_word(bank[i], h))
                assert [i for i, _ in got] == order[:k]
                assert [w for _, w in got] == [words[i] for i in order[:k]]
                reads[k].append(fetched)
            if layout == "Q4_0" and not split:
                # Each contiguous rank tie-breaks in global-ID order, sends one 8-byte pair.
                messages = []
                shard = V//4
                for start in range(0, V, shard):
                    local, _ = screen(bounds[start:start+shard], 1,
                                      lambda j: native_word(bank[start+j], h))
                    j, word = local[0]
                    messages.append(word + struct.pack("<I", start+j))
                assert all(len(msg) == 8 for msg in messages)
                best = min(messages, key=lambda msg: (-F32.unpack(msg[:4])[0],
                                                       struct.unpack("<I", msg[4:])[0]))
                assert best == words[order[0]] + struct.pack("<I", order[0])
        for k, sets in reads.items():
            if layout == "Q4_0":
                assert all(len(fetched)*100 < V for fetched in sets)
            traffic_table(codec + "/" + name, sets, layout, len(channels), k)
    return ratios


def boundaries():
    # Smaller-ID equality must survive; preserve both native signed-zero words for k=2.
    bounds = [(-4, -2, 0), (0, 0, 0), (-4, -3, 0)]
    words = [F32.pack(-0.), F32.pack(+0.), F32.pack(-0.)]
    for k in (1, 2):
        got, fetched = screen(bounds, k, words.__getitem__)
        assert got == list(enumerate(words[:k])) and 2 not in fetched
    # W = diag(2,1), h = (1/4,-1); pad the second row with exact zeros to a Q4_0 block.
    w = [0, NATIVE_GRID] + [0]*30
    q = decode_shadow(encode_shadow(w, "Q4_0"), "Q4_0")
    h = [1, -4] + [0]*30
    lo, _, hi = intervals([ShadowRow(q, radius_word(sum((8*x-y)**2 for x,y in zip(w,q))))],
                          h, set())[0]
    best = Q(1, 2)
    assert Q(lo, TICKS) == Q(hi, TICKS) == -1 < best <= 1
    # A 128-by-128 direct sum of blocks [[2,1],[2,-1]]. Its columns are orthogonal.
    # The first column in each block has energy 8, the second 2, so rank 64
    # keeps exactly the 64 first columns. Every discarded row sees the same global radius.
    r = 64
    h = [0, H_GRID]*r
    for i in range(2*r):
        w = [0]*(2*r)
        w[2*(i//2)] = 2*NATIVE_GRID
        w[2*(i//2)+1] = (-1)**i * NATIVE_GRID
        q = decode_shadow(encode_shadow(w, "Q4_0"), "Q4_0")
        assert q == [8*x for x in w]
        native = sum(map(mul, w, h))//(NATIVE_GRID*H_GRID)
        approx = [x if j % 2 == 0 else 0 for j, x in enumerate(w)]
        svd_center = sum(map(mul, approx, h)) // (NATIVE_GRID*H_GRID)
        err2 = sum((x-y)**2 for x, y in zip(w, approx)) // NATIVE_GRID**2
        perp2 = sum(x*x for x in h[1::2]) // H_GRID**2
        assert native == (-1)**i and svd_center == 0 and err2*perp2 == 8**2
        assert svd_center + math.isqrt(err2*perp2) > 1
        assert (sum(map(mul, q, h)) < TICKS) == (i % 2 == 1)
    assert 2*1 + 2*(-1) == 0 and 2**2+2**2 > 1**2+(-1)**2
    # exp(log 2) and exp(0) have exact weights 2 and 1.
    z_full, z_kept = 2+1, 2
    p, q_kept = Q(2, z_full), Q(2, z_kept)
    assert z_full != z_kept and p == Q(2, 3) and q_kept == 1
    assert math.log(q_kept/p) > 0
    print("SVD loser upper=+1, Q4 upper=-1, winner=1/2; Z=3 -> 2; reverse KL=log(3/2)")


def main():
    static, live, channels = read_profile()
    bank, hidden, hot = make_fixture(static, live, channels)
    for codec, packed in [("Q8_0", bank), ("Q6_K", make_q6_bank(bank))]:
        print(f"native {codec}")
        reference = exhaustive(packed, hidden)
        ratios = verify_screens(packed, hidden, hot, reference, codec)
        if codec == "Q8_0":
            calibrate(static, live, ratios)
    boundaries()
    print("PASS: 0 differing greedy/top-10 IDs and 0 differing returned binary32 bits")


if __name__ == "__main__":
    main()
