"""Track 56. Trained profile statistics, exact mask accounting and score fixtures."""

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
import json
from math import isqrt, sqrt
from pathlib import Path
from random import Random


PROFILE = Path(__file__).resolve().parent / "data" / "qfn_empirical_activation_profile.json"
WIDTHS = (1, 2, 4, 8, 16, 32)
SCREEN = F(136, 512)
BYTE_LIMIT = 1 - SCREEN
# GB/s read and TFLOP/s scalar ceilings used in Track 53.
CARDS = {
    "MI50": (F("876.8"), F("11.76")),
    "7900 XTX": (F(960), F("61.4")),
    "RTX 3090": (F("873.8"), F("37.3")),
}


def independent(a, b):
    return 1 - (1 - a)**b


def trained_profile():
    profile = json.loads(PROFILE.read_text(encoding="utf-8"), parse_float=F)
    model = profile["model"]
    assert model["dumped_tokens"] == 17704 and model["audited_layers"] == [3, 23, 43]
    assert (model["indexer"]["q_heads"], model["indexer"]["head_dim"]) == (4, 128)
    assert abs(float(model["indexer"]["scale"]) - 1/sqrt(128)) < 1e-15
    floors = {
        "L3": [(2823, 1499), (4849, 2774), (7347, 4778), (9296, 7273)],
        "L23": [(4344, 2402), (6801, 4228), (8976, 6669), (9895, 8890)],
        "L43": [(4299, 2375), (6750, 4186), (8944, 6620), (9888, 8857)],
    }
    for layer, expected in floors.items():
        ix = profile["layers"][layer]["indexer"]
        screen = ix["per_pool_int8_int4_exact_screening_16k"]
        q8 = screen["int8_exact_screen"]
        a = q8["ambig_pct"]/100
        assert sum(q8[k] for k in ("ambig_pct", "def_out_pct", "def_in_pct")) == 100
        assert screen["int4_exact_screen"]["ambig_pct"] == 100
        overlap = ix["adjacent_query_top512_overlap_16k"]["pairwise_by_lag"]["1"]["overlap_frac_mean"]
        c = ix["consecutive_cosine_similarity"]["prepared_query_h0_post_rope"]["1"]["p50"]
        norms = ix["norms_and_magnitudes_16k"]
        q, k = norms["q_L2"]["p50"], norms["k_L2"]["p50"]
        cdf = ix["score_cdf"]["16k_I4096"]
        span = cdf["s_1"] - cdf["min"]
        drift_sq = F(16, 128)*2*(1-c)*q*q*k*k
        assert drift_sq > span**2
        entries = []
        for b, bounds in zip((4, 8, 16, 32), expected, strict=True):
            old, new = independent(a, b), independent(a/2, b)
            assert tuple(int(10000*x) for x in (old, new)) == bounds
            assert old/2 < new < old
            assert (1-new)/(1-old) == ((1-a/2)/(1-a))**b
            entries.append(f"{b}: {float(old):.5f} -> {float(new):.5f}")
        assert (independent(a/2, 32) < BYTE_LIMIT) == (layer == "L3")
        print(f"{layer}: one-row a={float(a):.4f}, mean half-width={float(q8['mean_band_halfwidth']):.5f},"
              f" lag-1 top-512 overlap={float(overlap):.4f}, h0 cosine={float(c):.5f},"
              f" median plug-in drift={sqrt(drift_sq):.4f}, score span={float(span):.4f}")
        print("  Independent old -> halved marginal, by width:", ", ".join(entries))
        # Newer profile exports can include measured windows in addition to the one-row screen.
        for mode, summary in ix.get("cross_row_ambiguity_union_16k", {}).items():
            if isinstance(summary, dict) and "by_tile_size" in summary:
                tile = summary["by_tile_size"]["Bq=32"]
                print(f"  Profile windows {mode}: B=32 mean u={float(tile['union_ambig_u_pct']):.2f}%,"
                      f" mean row a={float(tile['mean_row_ambig_a_pct']):.2f}%,"
                      f" enclosure violations={summary['soundness_violations']}")


@dataclass(frozen=True)
class Counts:
    reads: int
    work: int


def census(rows, pools):
    """Reconstruct the 32-bit active-row word and the exact per-width dispatch counts."""
    assert len(rows) == 32 and pools > 0
    masks = [0] * pools
    for r, ids in enumerate(rows):
        for p in ids:
            assert 0 <= p < pools
            masks[p] |= 1 << r
    hist = Counter(word.bit_count() for word in masks if word)
    sparse = Counts(sum(hist.values()), sum(m*n for m, n in hist.items()))
    assert sparse.work == sum(map(len, rows))
    assert sparse.reads == len(set.union(*rows))
    assert max(map(len, rows)) <= sparse.reads <= min(pools, sparse.work)
    dense = {}
    for b in WIDTHS:
        groups = [set.union(*rows[t:t+b]) for t in range(0, 32, b)]
        loads = sum(map(len, groups))
        # Independent enumeration from dispatch masks, including empty groups and inactive lanes.
        word_mask = (1 << b) - 1
        group_hits = sum(bool((word >> r) & word_mask) for word in masks for r in range(0, 32, b))
        assert group_hits == loads
        dense[b] = Counts(loads, b*loads)
        assert sparse.reads <= loads <= sparse.work <= dense[b].work
        assert (b*loads < 32*sparse.reads) == (len(set(map(frozenset, groups))) > 1)
        if b > 1:
            assert dense[b].reads <= dense[b//2].reads and dense[b].work >= dense[b//2].work
    for tau in (1, 2, 3, 5, 32, 33):
        high = {p for p, word in enumerate(masks) if word.bit_count() >= tau}
        low = {p for p, word in enumerate(masks) if 0 < word.bit_count() < tau}
        assert high.isdisjoint(low) and len(high | low) == sparse.reads
        if tau == 2:
            assert len(low) == hist[1]
    return sparse, dense, hist


def kth(values, k):
    return sorted(values, reverse=True)[k-1]


def classify(lo, hi, k):
    """Rank by native score then smaller pool ID. Endpoints retain the native tie priority."""
    low = [(v, -p) for p, v in enumerate(lo)]
    high = [(v, -p) for p, v in enumerate(hi)]
    t_low, t_high = kth(low, k), kth(high, k)
    definite = {p for p, v in enumerate(low) if v >= t_high}
    amb = {p for p, v in enumerate(high) if v >= t_low and p not in definite}
    return definite, amb


def selected(scores, k):
    return set(sorted(range(len(scores)), key=lambda p: (-scores[p], p))[:k])


def cutoff_tests():
    # Exhaust all 3-ID ternary score banks, all ranks and every pair of banks, including ties.
    banks = list(product(range(3), repeat=3))
    for ref, row in product(banks, repeat=2):
        delta = max(abs(x-y) for x, y in zip(ref, row))
        for k in (1, 2, 3):
            assert abs(kth(ref, k)-kth(row, k)) <= delta
    # Endpoint orientations vary by pool. Test CDF atoms exactly at the lower and upper edges.
    inspected = 0
    for row in banks:
        for radii in product(((0, 0), (0, 1), (1, 0), (1, 1)), repeat=3):
            lo = [s-d for s, (d, _) in zip(row, radii)]
            hi = [s+d for s, (_, d) in zip(row, radii)]
            w = max(max(r) for r in radii)
            anchor = (0, 1, 2)
            delta = max(abs(s-a) for s, a in zip(row, anchor))
            for k in (1, 2, 3):
                _, amb = classify(lo, hi, k)
                cut = kth(anchor, k)
                radius = 2*(w+delta)
                band = {p for p, s in enumerate(anchor) if abs(s-cut) <= radius}
                assert amb <= band
                assert len(band) == bisect_right(anchor, cut+radius) - bisect_left(anchor, cut-radius)
                inspected += 1
    lo, hi, truth = [F("1.875"), 0], [F("3.875"), 2], [F("3.75"), F(".25")]
    assert classify(lo, hi, 1)[1] == {0, 1} and truth[0]-truth[1] > 2
    assert selected([lo[0], hi[1]], 1) == {1} and selected(truth, 1) == {0}
    print(f"Verified {inspected} interval/rank CDF envelopes and the half-width counterexample.")


def structural_fixtures():
    # For fixed row sizes the attainable union counts form the entire integer interval.
    unions = {}
    subsets = [{p for p in range(3) if mask & (1 << p)} for mask in range(8)]
    for rows in product(subsets, repeat=4):
        sizes = tuple(map(len, rows))
        unions.setdefault(sizes, set()).add(len(set.union(*rows)))
    for sizes, support in unions.items():
        assert support == set(range(max(sizes), min(3, sum(sizes))+1))
    dense_rows = [{0, 1} for _ in range(32)]
    sparse, dense, hist = census(dense_rows, 100)
    assert all(c.work == sparse.work for c in dense.values()) and hist == {32: 2}
    empty, dense, hist = census([set() for _ in range(32)], 1)
    assert empty == Counts(0, 0) and all(c == empty for c in dense.values()) and not hist
    for b in WIDTHS:
        sparse, dense, _ = census([{r//b} for r in range(32)], 32)
        assert dense[b].reads == sparse.reads and dense[b].work*(32//b) == dense[32].work
    clustered = [{(r//2) % 2} for r in range(32)]
    alternating = [{r % 2} for r in range(32)]
    s1, d1, _ = census(clustered, 8)
    s2, d2, _ = census(alternating, 8)
    assert s1 == s2 and (d1[2], d2[2]) == (Counts(16, 32), Counts(32, 64))
    # Track 53's fixed top-512 obstruction, with both upper and lower extreme unions.
    for moving in (False, True):
        rows = []
        for r in range(32):
            border = {p for p in range(4096) if (p - (r if moving else 0)) % 32 < 3}
            truth = [(11 if p < 512 else 10) if p in border else (20 if p < 512 else 0)
                     for p in range(4096)]
            lo = [9 if p in border else s for p, s in enumerate(truth)]
            hi = [12 if p in border else s for p, s in enumerate(truth)]
            inside, amb = classify(lo, hi, 512)
            assert amb == border and len(amb) == 384
            refined = sorted(amb, key=lambda p: (-truth[p], p))[:512-len(inside)]
            assert inside | set(refined) == selected(truth, 512) == set(range(512))
            rows.append(amb)
        sparse, _, _ = census(rows, 4096)
        assert sparse.reads == (4096 if moving else 384)
    # Pairwise independence permits a different joint miss probability.
    even = [(x, y, x ^ y) for x, y in product(range(2), repeat=2)]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert len({(bits[i], bits[j]) for bits in even}) == 4
    assert F(sum(any(bits) for bits in even), len(even)) == F(3, 4) < independent(F(1, 2), 3)
    print("Identical top-512 and a=3/32 permit both u=3/32 and u=1. Same (u,a) can double b=2 reads.")


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def q8(v):
    """The seeded vectors have max magnitude 254, hence exact symmetric Q8 scale two."""
    assert max(map(abs, v)) == 254
    return [2*round(x/2) for x in v]


def ceil_root(n):
    r = isqrt(n)
    return r + (r*r < n)


def subset_query_stats(heads, quantized):
    stats = []
    for m in range(16):
        live = [h for h in range(4) if (m >> h) & 1]
        q = [sum(heads[h][i] for h in live) for i in range(128)]
        err = [x - sum(quantized[h][i] for h in live) for i, x in enumerate(q)]
        stats.append((live, dot(q, q), sum(map(abs, q)), dot(err, err)))
    return stats


def score_fixture():
    rng = Random(56018)
    pools, k = 192, 24
    keys = []
    for _ in range(pools):
        key = [rng.randrange(-250, 251) for _ in range(128)]
        key[rng.randrange(128)] = 254
        proxy = q8(key)
        err = [x-y for x, y in zip(key, proxy)]
        keys.append((key, proxy, dot(err, err), dot(proxy, proxy)))
    anchors = [[rng.randrange(-210, 211) for _ in range(128)] for _ in range(4)]
    all_scores, inside_rows, joint_rows, head_rows = [], [], [], []
    for _ in range(32):
        heads = [[x+rng.randrange(-35, 36) for x in head] for head in anchors]
        for h, head in enumerate(heads):
            head[h] = 254
        proxies = [q8(head) for head in heads]
        stats = subset_query_stats(heads, proxies)
        truth, lo, hi, joint_lo, joint_hi = [], [], [], [], []
        for key, proxy, err_sq, proxy_sq in keys:
            s = sum(max(dot(q, key), 0) for q in heads)
            dots = [dot(q, proxy) for q in proxies]
            lower, upper = [], []
            for live, q_sq, q_one, qe_sq in stats:
                # q⋅(k-k8) + (q-q8)⋅k8. The maximum absolute key residual is at most one.
                radius = min(ceil_root(q_sq*err_sq), q_one) + ceil_root(qe_sq*proxy_sq)
                center = sum(dots[h] for h in live)
                lower.append(center-radius)
                upper.append(center+radius)
            lo.append(sum(max(0, lower[1 << h]) for h in range(4)))
            hi.append(sum(max(0, upper[1 << h]) for h in range(4)))
            joint_lo.append(max(lo[-1], max(lower)))
            joint_hi.append(min(hi[-1], max(upper)))
            assert lo[-1] <= joint_lo[-1] <= s <= joint_hi[-1] <= hi[-1]
            truth.append(s)
        _, head_amb = classify(lo, hi, k)
        inside, joint_amb = classify(joint_lo, joint_hi, k)
        assert joint_amb <= head_amb
        all_scores.append(truth)
        inside_rows.append(inside)
        head_rows.append(head_amb)
        joint_rows.append(joint_amb)
    head, _, _ = census(head_rows, pools)
    sparse, dense, hist = census(joint_rows, pools)
    for b in (*WIDTHS, None):
        work = loads = 0
        width = 32 if b is None else b
        for start in range(0, 32, width):
            ids = set.union(*joint_rows[start:start+width])
            loads += len(ids)
            dispatched = {r: [] for r in range(start, start+width)}
            for p in sorted(ids):
                for r, scored in dispatched.items():
                    if b is not None or p in joint_rows[r]:
                        scored.append((all_scores[r][p], -p))
                        work += 1
            for r, scored in dispatched.items():
                candidates = sorted((v for v in scored if -v[1] in joint_rows[r]), reverse=True)
                fill = {-neg_id for _, neg_id in candidates[:k-len(inside_rows[r])]}
                assert inside_rows[r] | fill == selected(all_scores[r], k)
        assert Counts(loads, work) == (sparse if b is None else dense[b])
    print(f"Seeded Q8×K8, {32*pools} integer-score enclosures: per-head -> joint/intersected"
          f" (union, incidences) {head} -> {sparse}. All seven schedules recover native top-{k}.")
    print("  b / FP32 reads / row-pool evaluations:", [(b, v.reads, v.work) for b, v in dense.items()])
    print("  Union multiplicity histogram:", sorted(hist.items()))


def ridge(card):
    bw, rate = CARDS[card]
    return 64*bw/(1000*rate)


def staged(rho, x, y, overhead=0):
    return max(SCREEN, rho/4) + max(x, rho*y) + overhead


def choose(card, pools, rows, overhead):
    """Compare all schedules in native memory-time units. Ties prefer baseline, then whole."""
    rho = ridge(card)
    sparse, dense, _ = census(rows, pools)
    candidates = [("Reject", max(1, rho))]
    for b in reversed(WIDTHS):
        tag = "Ship" if b == 32 else f"Sub-Tile {b}"
        candidates.append((tag, staged(rho, F(dense[b].reads, pools),
                                      F(dense[b].work, 32*pools), overhead[tag])))
    candidates.append(("Sparse", staged(rho, F(sparse.reads, pools),
                                        F(sparse.work, 32*pools), overhead["Sparse"])))
    return min(candidates, key=lambda pair: pair[1])


def hardware_fixtures():
    rows = [{(12*r+j) % 45 for j in range(12)} for r in range(32)]
    sparse, _, _ = census(rows, 100)
    u, a = F(sparse.reads, 100), F(sparse.work, 3200)
    assert (u, a) == (F(9, 20), F(3, 25))
    limits = [(F(4384, 1225), F(3, 4)), (F(72209, 98240), F(72209, 98304)),
              (F(52428, 46625), F(3, 4))]
    for (card, expected) in zip(CARDS, limits, strict=True):
        rho = ridge(card)
        baseline = max(1, rho)
        budget = baseline - max(SCREEN, rho/4)
        assert (budget, budget/rho) == expected
        dense, active = staged(rho, u, u), staged(rho, u, a)
        assert dense > active and dense < baseline
        assert (active == SCREEN+u) == (card == "7900 XTX")
        assert (rho*a > u) == (card == "MI50")
        for x, y in product((u, budget, F(1)), (a, u, budget/rho)):
            assert (staged(rho, x, y) < baseline) == (x < budget and y < budget/rho)
        print(f"{card}: read/work limits {budget}, {budget/rho};"
              f" witness dense/sparse gains {float(baseline/dense):.6f}x/{float(baseline/active):.6f}x")
    overhead = {f"Sub-Tile {b}": F(0) for b in WIDTHS[:-1]}
    overhead.update(Ship=F(0), Sparse=F(0))
    assert choose("7900 XTX", 100, rows, overhead)[0] == "Sparse"
    assert choose("7900 XTX", 100, [{0}]*32, overhead)[0] == "Ship"
    # MI50 is compute bound. The b=4 groups share IDs and incur no duplicate reads.
    shared = [{r//4} for r in range(32)]
    assert choose("MI50", 100, shared, dict(overhead, Sparse=F(1)))[0] == "Sub-Tile 4"
    assert choose("MI50", 100, [set(range(100)) for _ in range(32)], overhead)[0] == "Reject"
    assert F("22.64")*4 == F("90.56")


def main():
    trained_profile()
    cutoff_tests()
    structural_fixtures()
    score_fixture()
    hardware_fixtures()


if __name__ == "__main__":
    main()
