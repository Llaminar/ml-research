"""Track 63. Verify captured aggregates, rank-mass bounds and exact scheduling fixtures."""

import argparse
import itertools
import json
import math
import random
import statistics
import struct
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path

PROFILE = Path(__file__).resolve().parent / "docs/qfn_live_numerical_profile_q4kxl.json"
EXPERTS, K = 512, 10
WIDTHS = (2, 4, 8, 16, 32, 63)
PHASES = ("prefill", "decode")
EXPECTED_UNIONS = {
    "prefill": (16.29, 26.59, 43.06, 67.29, 98.44, 133.06),
    "decode": (16.22, 25.37, 40.17, 64.52, 97.06, 128.85),
}
# Published six-significant-digit layer distribution summaries.
SKEW = {
    "prefill": (0.811769, 236.354, 0.300249, 0.652745, 29.6999),
    "decode": (0.875923, 383.146, 0.333598, 0.770668, 29.3926),
}


def half_unit(record):
    """Half a unit at the sixth significant digit of a nonnegative profile statistic."""
    return 0.5 * 10 ** (math.floor(math.log10(record)) - 5) if record else 0


def agrees(value, record):
    assert abs(float(value) - record) <= half_unit(record) + 1e-12, (value, record)


def recover_total(record, count):
    """Invert a rounded mean only if exactly one integer total is compatible."""
    tol = half_unit(record) * count + 1e-9
    lo = math.ceil(record * count - tol)
    hi = math.floor(record * count + tol)
    assert lo == hi, (record, count, lo, hi)
    return lo


def percentile(values, q):
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low = math.floor(pos)
    return ordered[low] + (pos - low) * (ordered[math.ceil(pos)] - ordered[low])


def chain_cap(n, m, pair_novelty):
    """Worst sliding-window chain mean given only the sum of all pair novelties."""
    count = n - m + 1
    # Edge t joins tokens t-1 and t. Edge multiplicity varies near either end.
    mult = [min(t, count, m - 1, n - t) for t in range(1, n)]
    assert sum(mult) == count * (m - 1)
    full, rem = divmod(pair_novelty, K)
    weights = sorted(mult, reverse=True)
    total = K * sum(weights[:full]) + rem * (weights[full] if full < len(weights) else 0)
    return K + F(total, count)


def verify_windows(phase, router):
    n, rows = router["tokens_per_layer"], router["per_layer"]
    assert n == (595 if phase == "prefill" else 63)
    assert [r["layer"] for r in rows] == list(range(48))
    assert router["total_token_layers"] == 48 * n
    j = router["expert_skew"]["consec_token_jaccard"]
    assert j["n"] == 48 * (n - 1) and j["p50"] == 0.25
    agrees(F(7, 13), j["p90"])
    assert round(j["mean"], 3) == 0.262
    agrees(statistics.mean(r["consec_jaccard_mean"] for r in rows), j["mean"])
    for m, displayed in zip(WIDTHS, EXPECTED_UNIONS[phase]):
        count = n - m + 1
        sums, caps = [], []
        iid = EXPERTS * (1 - (1 - F(K, EXPERTS)) ** m)
        for r in rows:
            assert r["M"] == n
            layer = r["windows"][str(m)]
            total = recover_total(layer["mean"], count)
            mean = F(total, count)
            pair = recover_total(r["windows"]["2"]["mean"], n - 1) - K * (n - 1)
            d = F(pair, n - 1)
            jbar = r["consec_jaccard_mean"]
            # Jensen lower bound and endpoint chord upper bound for E[d(J)].
            assert K * (1 - jbar) / (1 + jbar) - 2e-5 <= d <= K * (1 - jbar) + 2e-5
            cap = min(chain_cap(n, m, pair), EXPERTS - r["dead_experts"])
            assert K <= mean <= cap and mean < iid
            assert mean <= layer["max"] <= min(K * m, EXPERTS)
            if m == 2:
                assert mean == cap
            if m == n:
                assert mean == EXPERTS - r["dead_experts"]
            sums.append(total)
            caps.append(cap)
        record = router["window_unique_experts"][str(m)]
        assert record["n"] == 48 * count
        mean = F(sum(sums), record["n"])
        agrees(mean, record["mean"])
        assert round(float(mean), 2) == displayed
        agrees(iid, record["iid_uniform_baseline"])
        agrees(mean / iid, record["locality_ratio_vs_iid"])
        reuse = K * m / mean
        assert mean < iid and reuse * sum(sums) == K * m * record["n"]
        if phase == "decode" and m in (8, 16, 63):
            assert reuse == {8: F(215040, 107981), 16: F(10240, 4129), 63: F(6048, 1237)}[m]
        print(f"{phase:7} M={m:2d} U={float(mean):8.4f} iid={float(iid):8.4f} "
              f"chain/support cap={float(statistics.mean(caps)):8.4f} reuse={float(reuse):.5f}")


def layer_mass_bounds(row, c):
    """Enclose a missing rank mass using support size, integer counts and the measured Gini."""
    live, slots = EXPERTS - row["dead_experts"], K * row["M"]
    if c >= live:
        return 1.0, 1.0
    # A sorted histogram is a mixture of uniforms on prefixes of length J.
    # E[J]=E*(1-Gini). Minorant and majorant for min(1,c/J) are in the report.
    g = row["gini"]
    j_min = EXPERTS * (1 - g - half_unit(g))
    j_max = EXPERTS * (1 - g + half_unit(g))
    lower = c / j_max if j_max >= 2 * c else 1 - j_max / (4 * c)
    upper = min(1, 1 - (j_min - c) / live)
    lo = math.ceil(slots * max(lower, c / live) - 1e-8)
    hi = min(math.floor(slots * upper + 1e-8), slots - (live - c), c * row["M"])
    assert 0 <= lo <= hi <= slots
    return lo / slots, hi / slots


def latency(hit):
    return 1 + (1 - hit) * 3


def verify_placement(phase, router, verbose):
    rows, skew = router["per_layer"], router["expert_skew"]
    n = router["tokens_per_layer"]
    keys = ("gini", "dead_experts_out_of_512", "top10_expert_share",
            "top50_expert_share", "max_over_mean_load")
    assert tuple(skew[k]["mean"] for k in keys) == SKEW[phase]
    for key, field in ((keys[0], "gini"), (keys[1], "dead_experts")):
        vals = [r[field] for r in rows]
        assert skew[key]["n"] == 48
        for actual, stat in ((min(vals), "min"), (max(vals), "max"), (statistics.mean(vals), "mean")):
            # Layer-level Gini values also carry six significant digits.
            assert abs(actual - skew[key][stat]) <= half_unit(skew[key][stat]) + half_unit(max(vals))
    bounds = {c: [layer_mass_bounds(r, c) for r in rows] for c in (10, 32, 50, 64)}
    hits = {}
    for c in (10, 50):
        rec = skew[f"top{c}_expert_share"]
        assert rec["n"] == 48
        denom = n * K * 48
        hits[c] = F(recover_total(rec["mean"], denom), denom)
        low, high = zip(*bounds[c])
        assert statistics.mean(low) <= hits[c] <= statistics.mean(high)
        for stat, value in rec.items():
            if stat in ("min", "max") or stat.startswith("p"):
                q = {"min": 0, "max": 1}.get(stat)
                if q is None:
                    q = int(stat[1:]) / 100
                assert percentile(low, q) - 1e-6 <= value <= percentile(high, q) + 1e-6

    print(f"{phase} Gini={skew['gini']['mean']:.6f} "
          f"dead={skew[keys[1]]['mean']/EXPERTS:.2%} H10={float(hits[10]):.4%} "
          f"H50={float(hits[50]):.4%} max/mean={skew[keys[-1]]['mean']:.2f}")
    # Propagate the layer-specific feasible masses through the same two-tier service model.
    for idx in range(len(rows)):
        for c in (32, 50, 64):
            lo, hi = bounds[c][idx]
            low_speed, high_speed = 4 / latency(lo), 4 / latency(hi)
            assert 1 <= low_speed <= high_speed <= 4
    if verbose:
        for idx, row in enumerate(rows):
            ranges = " ".join(f"H{c}=[{bounds[c][idx][0]:.3f},{bounds[c][idx][1]:.3f}]"
                              for c in bounds)
            speeds = " ".join(f"C{c}=[{4/latency(bounds[c][idx][0]):.2f},{4/latency(bounds[c][idx][1]):.2f}]"
                              for c in (32, 50, 64))
            print(f"  L{idx:02d} Gini={row['gini']:.6f} dead={row['dead_experts']/EXPERTS:.2%} "
                  f"{ranges} cold speedups {speeds}")
    a, b = hits[10], hits[50]
    # The mean sorted histogram is itself sorted and has no live ranks beyond max_live.
    max_live = max(EXPERTS - r["dead_experts"] for r in rows)
    assert max_live > 64
    tail = max_live - 50
    hist = [a / 10] * 10 + [(b-a) / 40] * 40 + [(1-b) / tail] * tail + [0] * (EXPERTS - max_live)
    assert sum(hist) == 1 and hist == sorted(hist, reverse=True)
    enclosed = {
        32: (a + F(22, 40)*(b-a), min(b-18*(1-b)/(max_live-50), a+22*a/10)),
        50: (b, b),
        64: (b + 14*(1-b)/(max_live-50), min(F(1), b+14*(b-a)/40)),
    }
    for c in (32, 50, 64):
        hit = sum(hist[:c])
        lo, hi = enclosed[c]
        assert hit == lo <= hi <= 1
        cost = sum(p * (1 if rank < c else 4) for rank, p in enumerate(hist))
        assert cost == latency(hit) and F(c, EXPERTS) < hit
        cold, uniform = F(4) / cost, latency(F(c, EXPERTS)) / cost
        if phase == "decode":
            assert cold == {32: F(806400, 459253), 50: F(8064, 3403), 64: F(8832, 3595)}[c]
            assert uniform == {32: F(768600, 459253), 50: F(59787, 27224), 64: F(8004, 3595)}[c]
        print(f"  C={c} rank-curve H={float(hit):.5f} cost={float(cost):.5f} "
              f"cold/scheduled={float(cold):.5f} uniform/scheduled={float(uniform):.5f} "
              f"captured H bounds=[{float(lo):.5f},{float(hi):.5f}]")


def verify_bookends(data, qsa, verbose):
    for phase in PHASES:
        rec = data[f"shared_vs_routed_{phase}"]
        rows = rec["per_layer"]
        assert [r["layer"] for r in rows] == list(range(48))
        ratios = [r["sh_post_over_rt_p50"] for r in rows]
        assert [i for i, r in enumerate(ratios) if r >= 1] == [0, 47]
        pf = phase == "prefill"
        assert (ratios[0], ratios[-1]) == ((1.72226, 3.27123) if pf else (1.91433, 3.09072))
        assert rec["sh_post_over_routed_norm"]["p50"] == (0.350426 if pf else 0.356493)
        assert (rows[0]["gate_sig_p50"], rows[-1]["sh_pre_over_rt_p50"]) == (
            (0.372958, 10.594) if pf else (0.40908, 10.3909))
        assert rows[-1]["cos_sh_rt_p50"] == (0.341607 if pf else 0.325976)
        body = rows[1:-1]
        assert 0.14 < statistics.mean(r["gate_sig_p50"] for r in body) < 0.147
        assert 0.059 < statistics.mean(r["cos_sh_rt_mean"] for r in body) < 0.063
        print(f"{phase} L0={ratios[0]:.5f} body median(layer p50)={statistics.median(ratios[1:-1]):.6f} "
              f"range=[{min(ratios[1:-1]):.6f},{max(ratios[1:-1]):.6f}] L47={ratios[-1]:.5f}")
        if verbose:
            print("  per-layer norm ratios", " ".join(f"{r:.5f}" for r in ratios))
    layers = data["swiglu_and_inter_expert_cancellation_8L"]
    assert [r["layer"] for r in layers] == [0, 3, 8, 15, 23, 31, 40, 47]
    for phase in PHASES:
        for r in layers:
            detail = r[phase]
            kurt = detail["swiglu_routed"]["excess_kurtosis"]["p50"]
            if r["layer"] == 47:
                assert kurt == (1.97768 if phase == "prefill" else 1.91362)
            else:
                assert 11 <= round(kurt) <= 39
            if 0 < r["layer"] < 47:
                assert 0.014 <= detail["inter_expert_pairwise_cos"]["mean"] <= 0.043
    # Fractions of scalar sigmoid entries. DEC has no upper-tail fraction field.
    pf_lo = (2.1, 1.9, 0.3, 0.1, 0.3, 1.1, 0.1, 0.1, 0.2, 2.6, 0.0, 24.7)
    dec_lo = (0.9, 0.8, 0.1, 0.0, 0.1, 0.7, 0.1, 0.0, 0.1, 0.8, 0.0, 24.6)
    qs = sorted(qsa.values(), key=lambda r: r["layer"])
    assert [r["layer"] for r in qs] == list(range(3, 48, 4))
    for r, pf_pct, dec_pct in zip(qs, pf_lo, dec_lo):
        pf, dec = r["output_gate_sigmoid_pf"], r["output_gate_sigmoid_dec"]
        assert (pf["count"], dec["count"]) == (595*24*256, 63*24*256)
        assert round(100 * pf["frac_lt_0p05"], 1) == pf_pct
        assert round(100 * dec["frac_lt_0p05"], 1) == dec_pct
        assert round(100 * pf["frac_gt_0p90"], 1) == (0.3 if r["layer"] == 47 else 0.0)
    low_pf = qs[-1]["output_gate_sigmoid_pf"]["frac_lt_0p05"]
    low_dec = qs[-1]["output_gate_sigmoid_dec"]["frac_lt_0p05"]
    assert (low_pf, low_dec) == (0.247477, 0.245802)
    print(f"L47 gate <0.05 PF/DEC={low_pf:.4%}/{low_dec:.4%}; routed median excess kurtosis="
          f"{layers[-1]['prefill']['swiglu_routed']['excess_kurtosis']['p50']}/"
          f"{layers[-1]['decode']['swiglu_routed']['excess_kurtosis']['p50']}")


def verify_set_laws():
    # Exhaust a small exact iid model with unequal inclusion marginals and dependent slots.
    routes = [frozenset(pair) for pair in itertools.combinations(range(4), 2)]
    probs = [F(n, 21) for n in range(1, 7)]
    inclusion = [sum(p for r, p in zip(routes, probs) if e in r) for e in range(4)]
    for width in (1, 2, 3):
        expected = F(0)
        mean_missing = mean_cost = F(0)
        resident = {1, 3}
        for picks in itertools.product(range(6), repeat=width):
            window = [routes[i] for i in picks]
            seen = window[0]
            chain = exact = len(seen)
            for prev, current in zip(window, window[1:]):
                j = F(len(prev & current), len(prev | current))
                diff = 2 * (1-j) / (1+j)
                assert diff == len(current - prev)
                chain += diff
                exact += len(current - seen)
                seen |= current
            assert exact == len(seen) <= chain
            prob = math.prod(probs[i] for i in picks)
            expected += prob * len(seen)
            mean_cost += prob * sum(1 if e in resident else 4 for e in seen)
            mean_missing += prob * len(seen - resident)
        assert expected == sum(1 - (1-p)**width for p in inclusion)
        uniform = 4 * (1 - F(1, 2)**width)
        assert (expected == uniform) if width == 1 else (expected < uniform)
        assert mean_missing == sum(1-(1-p)**width for e, p in enumerate(inclusion) if e not in resident)
        assert mean_cost == expected + 3*mean_missing


def verify_lru():
    for c in (1, 32, 50, 64):
        old = list(range(c))
        phase = list(range(c, 2*c))
        # Repetitions before warm-up completes, then two full warm passes.
        events = [item for i, x in enumerate(phase) for item in (x, phase[i//2])] + phase * 2
        assert not set(old).intersection(events)
        cache = old.copy()
        misses = 0
        for x in events:
            if x in cache:
                cache.remove(x)
            else:
                cache.pop()
                misses += 1
            cache.insert(0, x)
        assert misses == len(set(events)) == c
        for m in WIDTHS:
            u = set(events[:m])
            hot = set(phase[::2])
            assert sum(1 if e in hot else 4 for e in u) == len(u) + 3*len(u-hot)


WORD = struct.Struct(">f")


def f32(x):
    return WORD.unpack(WORD.pack(x))[0]


def dot(row, col):
    acc = 0.0
    for x, w in zip(row, col):
        acc = f32(acc + f32(x * w))
    return acc


def verify_grouping():
    # Each round uses simple finite binary32 operands, separate mul and add, and the
    # same reduction order within each output lane in independent and grouped GEMMs.
    rng = random.Random(6320)
    rows = [[f32(rng.uniform(-3, 3)) for _ in range(11)] for _ in range(63)]
    weights = [[[f32(rng.uniform(-2, 2)) for _ in range(11)] for _ in range(4)]
               for _ in range(EXPERTS)]
    routes = [rng.sample(range(24), 7) + rng.sample(range(24, EXPERTS), 3) for _ in rows]
    for route in routes:
        rng.shuffle(route)
    gates = [[f32(rng.uniform(0.02, 0.3)) for _ in route] for route in routes]
    comparisons = 0
    for m in WIDTHS:
        ref = []
        for t, row in enumerate(rows[:m]):
            acc = [0.0] * 4
            for s, expert in enumerate(routes[t]):
                for lane, col in enumerate(weights[expert]):
                    term = f32(gates[t][s] * dot(row, col))
                    acc[lane] = f32(acc[lane] + term)
            ref.append(acc)
        groups = defaultdict(list)
        for t in range(m):
            for s, expert in enumerate(routes[t]):
                groups[expert].append((t, s))
        buf = {}
        reads = 0
        for expert, jobs in sorted(groups.items()):
            block = weights[expert]
            reads += 1
            for t, s in jobs:
                assert (t, s) not in buf
                buf[t, s] = [f32(gates[t][s] * dot(rows[t], col)) for col in block]
        assert len(buf) == K*m and reads == len(set().union(*routes[:m])) < K*m
        for t in range(m):
            for lane in range(4):
                out = 0.0
                for s in range(K):
                    out = f32(out + buf[t, s][lane])
                assert WORD.pack(out) == WORD.pack(ref[t][lane])
                comparisons += 1
    h = 2.0**24
    assert WORD.pack(f32(f32(h + 1) - h)).hex() == "00000000"
    assert WORD.pack(f32(f32(h - h) + 1)).hex() == "3f800000"
    assert 0 < 1/32 < 0.05
    assert WORD.pack(f32((1/32) * 1)).hex() == "3d000000" != WORD.pack(0).hex()
    print(f"canonical replay: {comparisons} binary32 words, 0 differing bits; "
          "reassociation 00000000/3f800000; gate keep/skip 3d000000/00000000")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", action="store_true", help="print layer statistics and hit-mass enclosures")
    args = parser.parse_args()
    with PROFILE.open(encoding="utf-8") as stream:
        profile = json.load(stream)
    assert profile["schema"] == "qfn.live_numerical_profile.v1"
    arch = profile["architecture"]
    assert (arch["moe_routed_experts"], arch["moe_top_k"], arch["n_layers"]) == (EXPERTS, K, 48)
    data = profile["package_b_moe_router_experts_lmhead"]
    verify_set_laws()
    for phase in PHASES:
        router = data[f"router_{phase}"]
        verify_windows(phase, router)
        verify_placement(phase, router, args.layers)
    verify_lru()
    verify_grouping()
    verify_bookends(data, profile["package_c_gdn_state_svd_and_qsa_12L"]["qsa_per_layer"], args.layers)


if __name__ == "__main__":
    main()
