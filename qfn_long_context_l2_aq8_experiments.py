"""Track 59. Run with python3 -B -Werror qfn_long_context_l2_aq8_experiments.py.

The JSON supplies 16K owner-0 summary statistics, not raw activations. All
generated IDs, longer-context unions and reconstructed vectors are scenarios.
"""
import itertools
import json
import math
import random
import struct
from collections import Counter, OrderedDict
from pathlib import Path

PROFILE = Path(__file__).with_name("data") / "qfn_empirical_activation_profile.json"
MIB = 1 << 20
POOLS = 512
POOL_SIZE = 4
K_SEL = POOLS * POOL_SIZE
FORMATS = {
    "FP16": 2 * 256 * 2,
    "FP16+V8": 512 + 256 + 8,
    "split+V8": 64 * 2 + 192 + 8 + 256 + 8,
    "AQ8+V8": 256 + 4 + 256 + 8,
    "K8+H64V4": 256 + 8 + 128 + 8,
}
DEVICES = (("MI50 L2", 8, (240,)), ("3090 L2", 6, (164, 328)),
           ("XTX Infinity Cache", 96, (240,)))
CONTEXTS = tuple(1 << n for n in range(14, 19))


def lru_misses(trace, slots):
    """Cold, fully associative LRU. Each ID consumes one equal-size slot."""
    resident = OrderedDict()
    misses = 0
    for token in trace:
        if token in resident:
            resident.move_to_end(token)
        else:
            misses += 1
            resident[token] = None
            if len(resident) > slots:
                resident.popitem(last=False)
    return misses


def traffic_and_channels():
    for distance in (255, 256, 257):
        trace = itertools.chain([0], range(1, distance + 1), [0])
        fills = lru_misses(trace, 16 * 1024 // 64) - distance
        assert fills * 64 == (64 if distance < 256 else 128)
    assert (128 + 64) / (64 + 64) == 1.5
    for tp, before, after, pct in ((4, 1549, 1036, 33.1), (1, 3117, 2093, 32.9)):
        saving = 100 * (before - after) / before
        assert round(saving, 1) == pct and abs(saving - 100 / 3) < 0.5
        print(f"Audit TP{tp} L2-to-CU {before} -> {after} MiB, {saving:.2f}% saved")
    for n in (16, 24, 32):
        for c in range(2 * n + 1):
            g = math.gcd(n, c)
            for start, y in ((0, 0), (5, 3), (2 * n + 1, n - 1)):
                hist = Counter((y + c*x) % n for x in range(start, start + n))
                assert len(hist) == n // g and set(hist.values()) == {g}
                assert (len(hist) == n) == (g == 1)
        print(f"Channels {n}, occupied x multiplicity " +
              ", ".join(f"c={c} {n//math.gcd(n,c)}x{math.gcd(n,c)}" for c in (2, 4, 7)))


def pool_curve(index):
    """Expected distinct pools in a prefix; two rows use measured intersection."""
    overlap = index["adjacent_query_top512_overlap_16k"]
    curve = {1: POOLS, 2: POOLS * (2 - overlap["pairwise_by_lag"]["1"]["overlap_frac_mean"])}
    for w in (4, 8, 16, 32):
        curve[w] = overlap["contiguous_window_union"][f"M={w}"]["mean_union_pools"]
    return curve


def prefix_pools(curve, rows):
    """Linear interpolation between exported means, with saturation after 32 rows."""
    if rows >= 32:
        return curve[32]
    for right in (2, 4, 8, 16, 32):
        if rows <= right:
            left = right // 2
            return curve[left] + (curve[right] - curve[left]) * (rows-left) / left
    raise ValueError("invalid row count")


def make_rows(curve, seed):
    """Match the prefix union checkpoints and lag-one retention where feasible."""
    rng = random.Random(seed)
    rows = [tuple(range(POOLS))]
    seen = POOLS
    adjacent = round(2 * POOLS - curve[2])
    for w in range(2, 33):
        target = round(prefix_pools(curve, w))
        fresh = target - seen
        previous = rows[-1]
        older = sorted(set(range(seen)).difference(previous))
        keep = min(POOLS-fresh, max(adjacent, POOLS-fresh-len(older)))
        ids = rng.sample(previous, keep) + rng.sample(older, POOLS-fresh-keep)
        rows.append(tuple(sorted(ids + list(range(seen, target)))))
        assert len(set(rows[-1])) == POOLS
        seen = target
    return rows


def cache_replay(name, curve):
    rows = make_rows(curve, 5900 + int(name[1:]))
    slots = 8 * MIB // (POOL_SIZE * FORMATS["FP16"])
    for w, mean_union in curve.items():
        trace = list(itertools.chain.from_iterable(rows[:w]))
        used = len(set(trace))
        misses = lru_misses(trace, slots)
        assert used == round(mean_union) and misses >= used
        if used <= slots:
            assert misses == used
        if w >= 4:
            print(f"{name} W={w:2} mean U={POOL_SIZE*mean_union:.1f} tokens, "
                  f"cold unlimited hit={1-used/len(trace):.2%}, LRU={1-misses/len(trace):.2%}")

    def schedule(batch, interleaved):
        order = ((r, b) for r in range(32) for b in range(batch)) if interleaved else (
            (r, b) for b in range(batch) for r in range(32))
        return (b*4096 + p for r, b in order for p in rows[r])

    hits = []
    for batch in range(1, 9):
        total = batch * 32 * POOLS
        contiguous = lru_misses(schedule(batch, False), slots)
        mixed = lru_misses(schedule(batch, True), slots)
        assert contiguous == batch * lru_misses(schedule(1, False), slots)
        assert contiguous <= mixed <= total
        hits.append(1 - mixed/total)
    even_odd = list(range(0, 32, 2)) + list(range(1, 32, 2))
    strided = lru_misses((p for r in even_odd for p in rows[r]), slots)
    print(f"{name} equal-work LRU, contiguous {hits[0]:.2%}, even/odd {1-strided/(32*POOLS):.2%}, "
          "round-robin B=1..8 " + " ".join(f"{v:.1%}" for v in hits))


def projected_union(curve, w, batch, context, growth_start):
    """Disjoint request IDs. Divide W evenly, giving the remainder one extra row each."""
    base, extra = divmod(w, batch)
    growth = math.sqrt(max(1, context / growth_start)) if growth_start else 1
    def tokens(rows):
        pools = round(POOLS + growth * (prefix_pools(curve, rows)-POOLS))
        return min(context, rows*K_SEL, pools*POOL_SIZE)
    return extra*tokens(base+1) + (batch-extra)*tokens(base)


def capacity_sweep(layers):
    assert tuple(FORMATS.values()) == (1024, 776, 592, 524, 400)
    for device, mib, windows in DEVICES:
        cap = mib * MIB
        print(f"{device} payload-only slots " + ", ".join(
            f"{fmt}={cap//width}" for fmt, width in FORMATS.items()))
        assert cap//524 == {6: 12006, 8: 16008, 96: 192105}[mib]
        # An explicit two-pass trace distinguishes a capacity miss from a first fill.
        for u in (cap//1024, cap//1024 + 1, cap//524, cap//524 + 1):
            for width in (1024, 524):
                misses = lru_misses(itertools.chain(range(u), range(u)), cap//width)
                assert misses == (u if u*width <= cap else 2*u)
        for w in windows:
            for layer, data in layers.items():
                curve = pool_curve(data["indexer"])
                counts = Counter()
                for scenario, growth_start in (("fixed", None), ("sqrt16", 16384), ("sqrt64", 65536)):
                    grid = []
                    for n in CONTEXTS:
                        marks = []
                        for b in range(1, 9):
                            u = projected_union(curve, w, b, n, growth_start)
                            assert b*K_SEL <= u <= min(w*K_SEL, b*n)
                            for fmt, width in FORMATS.items():
                                cross = u*width <= cap < u*1024
                                assert cross == (cap//1024 < u <= cap//width)
                                counts[fmt] += cross
                            marks.append("F" if u*1024 <= cap else "A" if u*524 <= cap else ".")
                        grid.append("".join(marks))
                    print(f"{device} W={w} {layer} {scenario} "
                          + " ".join(grid))
                print("  Crossing cells out of 120 per format " +
                      " ".join(f"{fmt}={counts[fmt]}" for fmt in FORMATS))


def cast(value, fmt):
    return struct.unpack(fmt, struct.pack(fmt, value))[0]


def scaled_direction(rng, dim, prev=None, rho=0.0):
    """Unit vector with prescribed cosine to the previous unit vector."""
    v = [rng.gauss(0, 1) for _ in range(dim)]
    if prev is not None:
        proj = sum(x*y for x, y in zip(v, prev))
        v = [x-proj*y for x, y in zip(v, prev)]
    n = math.hypot(*v)
    if prev is None:
        return [x/n for x in v]
    gain = math.sqrt(1-rho*rho)/n
    return [rho*y+gain*x for x, y in zip(v, prev)]


def band_vector(rotary, content, norm, frac):
    """Round the generated post-RoPE reference once to its FP16 bank words."""
    return [cast(x*norm*math.sqrt(share), "<e")
            for band, share in ((rotary, 1-frac), (content, frac)) for x in band]


def quantized(values, block, scale_fmt):
    """Symmetric round-to-nearest grid, rounded stored scale, reconstruction in real units."""
    out = []
    for start in range(0, len(values), block):
        v = values[start:start+block]
        scale = cast(max(map(abs, v))/127, scale_fmt)
        out.extend(scale * max(-127, min(127, round(x/scale))) if scale else 0.0 for x in v)
    return out


def dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b))


def softmax(z):
    peak = max(z)
    raw = [math.exp(x-peak) for x in z]
    denom = math.fsum(raw)
    return [x/denom for x in raw]


def mixture(weights, values):
    return [dot(weights, col) for col in zip(*values)]


def attention_probe(layer, data):
    """One full synthetic 2,048-token row per layer, identical ordinals for all paths."""
    main = data["main_attention"]
    norms = main["norms_and_value_spread_16k"]
    bands = main["band_energy_split"]
    qfrac, kfrac = (bands[field]["nope192_pct"]/100 for field in ("Q_owner0", "K_owner0"))
    cosines = main["consecutive_cosine_similarity_16k"]
    krho, vrho = (cosines[field]["1"]["mean"] for field in ("K_post_rope", "V"))
    print(f"{layer} owner-0 Q/K NoPE energy {qfrac:.2%}/{kfrac:.2%}, "
          f"lag-one cos K/V {krho:.5f}/{vrho:.5f}")
    for horizon in ("4k", "16k"):
        sample = main["horizons"][horizon]["softmax_concentration"]
        print(f"  {horizon} measured p50 effective support "
              f"{sample['effective_support_exp_H']['p50']:.1f}, selected mass "
              f"{sample['qsa_selected_2048_mass_captured']['p50']:.4f}")
    print(f"  Exported-sample coefficients Qmax/16={norms['Q_L2']['max']/16:.4f}, "
          f"D2<=2Vmax={2*norms['V_L2']['max']:.4f}, "
          f"Dinf<={norms['S_V_global_per_coord_range']['max']:.4f}")
    rng = random.Random(5959 + int(layer[1:]))
    q = band_vector(scaled_direction(rng, 64), scaled_direction(rng, 192),
                    norms["Q_L2"]["mean"], qfrac)
    qnorm, qcontent = math.hypot(*q), math.hypot(*q[64:])
    rot = content = vdir = None
    vref, vquant = [], []
    logits = {mode: [] for mode in ("FP16", "split", "AQ8")}
    gamma = {"split": 0.0, "AQ8": 0.0}
    eps_v = 0.0
    for token in range(K_SEL):
        rot = scaled_direction(rng, 64, rot, krho)
        content = scaled_direction(rng, 192, content, krho)
        vdir = scaled_direction(rng, 256, vdir, vrho)
        k = band_vector(rot, content, norms["K_L2"]["mean"], kfrac)
        v = [cast(x*norms["V_L2"]["mean"], "<e") for x in vdir]
        if token == 0:
            anchor = k.copy()
        split = k[:64] + quantized(k[64:], 64, "<e")
        residual = quantized([x-y for x, y in zip(k, anchor)], 256, "<f")
        aq = [a+r for a, r in zip(anchor, residual)]
        vt = quantized(v, 64, "<e")
        assert struct.pack("<64e", *split[:64]) == struct.pack("<64e", *k[:64])
        eps_v = max(eps_v, math.dist(v, vt))
        vref.append(v)
        vquant.append(vt)
        ref = dot(q, k)/16
        logits["FP16"].append(ref)
        for mode, kt, bound in (("split", split, qcontent*math.dist(k[64:], split[64:])/16),
                                ("AQ8", aq, qnorm*math.dist(k, aq)/16)):
            est = dot(q, kt)/16
            assert abs(est-ref) <= bound + 1e-12
            gamma[mode] = max(gamma[mode], bound)
            logits[mode].append(est)

    weights = softmax(logits["FP16"])
    out = mixture(weights, vref)
    diameter = 2*max(math.hypot(*v) for v in vref)
    for mode in gamma:
        probs = softmax(logits[mode])
        tv = sum(abs(a-b) for a, b in zip(weights, probs))/2
        kl = math.fsum(p*math.log(p/t) for p, t in zip(weights, probs))
        actual = mixture(probs, vquant)
        err = math.dist(out, actual)
        tv_cap = math.tanh(gamma[mode]/2)
        cap = diameter*tv_cap + eps_v
        logerr = max(abs(a-b) for a, b in zip(logits["FP16"], logits[mode]))
        changes = sum(struct.pack("<f", x) != struct.pack("<f", y) for x, y in zip(out, actual))
        assert tv <= tv_cap + 1e-12 and err <= cap + 1e-12 and kl >= -1e-12
        assert changes > 0
        print(f"  synthetic {mode} |dz|={logerr:.5f} <= {gamma[mode]:.5f}, "
              f"||dy||={err:.5f} <= {cap:.5f}, epsV={eps_v:.5f}, "
              f"attention KL={kl:.3g}, changed FP32 words={changes}/256")


def main():
    with PROFILE.open(encoding="utf-8") as source:
        profile = json.load(source)
    arch = profile["model"]
    layers = {name: profile["layers"][name] for name in ("L3", "L23", "L43")}
    assert (arch["indexer"]["top_k_pools"], arch["indexer"]["pool_size"]) == (POOLS, POOL_SIZE)
    assert tuple(arch["main_attention"][k] for k in ("rope_dim", "nope_dim", "scale")) == (64, 192, 1/16)
    traffic_and_channels()
    for layer, data in layers.items():
        cache_replay(layer, pool_curve(data["indexer"]))
    print("Projected residency F=FP16 fits, A=only the 524-byte member of the pair fits, "
          ".=both overflow. Columns 16/32/64/128/256 Ki tokens, digits B=1..8.")
    capacity_sweep(layers)
    # In a single-token row the softmax weight is exactly one. A group max of
    # 127 makes the V scale exactly one, so 1/4 reconstructs as positive zero.
    witness = [127.0, 0.25] + [0.0]*62
    decoded = quantized(witness, 64, "<e")
    assert struct.pack(">f", witness[1]).hex() == "3e800000"
    assert struct.pack(">f", decoded[1]).hex() == "00000000"
    assert quantized([0.0]*64, 64, "<e") == [0.0]*64
    for layer, data in layers.items():
        attention_probe(layer, data)
    print("Track 59 checks passed.")


if __name__ == "__main__":
    main()
