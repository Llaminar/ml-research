"""Track 78. Run from any directory with Python 3.10+ and the repository's Track 70 fixture."""
import json
import math
import struct
from dataclasses import dataclass
from fractions import Fraction
from operator import mul
from pathlib import Path
from statistics import median

import qfn_startup_lmhead_shadow_screen_experiments as t70

PROFILE = Path(__file__).resolve().parent / "docs/qfn_live_numerical_profile_q4kxl.json"
Q = Fraction
F32 = struct.Struct("<f")
PAIR = struct.Struct("<If")
VOCAB, WIDTH = 248320, 2560
V = t70.V
NATIVE = {"Q8_0": 2720, "Q6_K": 2100}
SHADOW = 1440 + 2
PROBABILITIES = tuple(map(Q, ("0.5", "0.6", "0.7", "0.8", "0.85", "0.9")))


def profile():
    with PROFILE.open(encoding="utf-8") as stream:
        data = json.load(stream)
    a = data["package_a_hyperconnections_residuals_ple"]["final_norm"]
    b = data["package_b_moe_router_experts_lmhead"]
    live = b["final_norm_and_lmhead"]
    static = b["static_weights"]["lmhead_static"]
    rows = live["per_step"]
    assert len(rows) == live["n_total_steps"] == data["capture"]["lmhead_predictions"] == 64
    assert static["shape"] == [VOCAB, WIDTH] and static["dtype"] == "Q8_0"
    assert data["capture"]["cross_verification"]["final_norm_vs_lmhead_in_max_diff"] == 0
    for i, row in enumerate(rows):
        assert row["step"] == i and row["is_prefill"] == (i == 0)
        assert 0 <= row["top1_id"] < VOCAB and 0 <= row["top2_id"] < VOCAB
        assert row["top1_id"] != row["top2_id"] and row["h_norm"] > 0
        t70.close(row["top1_logit"] - row["top2_logit"], row["margin_d12"])
        assert 0 < row["mass_top1"] <= row["mass_top5"] <= 1
    labels = ("min", "p10", "p50", "p90", "max")
    for field, expected in (
        ("top1_logit", (13.4446, 19.8355, 22.5848, 31.21108, 35.2528)),
        ("h_norm", (97.3401, 126.1238, 159.688, 188.5645, 204.020)),
        ("margin_d12", tuple(live["all_64_lmhead"]["margin_d12"][k] for k in labels)),
    ):
        values = [t70.quantile([r[field] for r in rows], p) for p in (0, .1, .5, .9, 1)]
        for k, value, target in zip(labels, values, expected):
            t70.close(value, target)
            if field == "h_norm":
                t70.close(value, live["final_norm_decode_trajectory"]["l2_norm"][k], .001)
        print(f"64-step {field} min/p10/p50/p90/max", *(f"{x:.5f}" for x in values))
    norm_keys = ("min", "p01", "p10", "p50", "p90", "p99", "max")
    assert tuple(static["row_norm_"+k] for k in norm_keys) == (
        .316929, .468079, .554379, .659176, .773621, .876645, 1.41416)
    pf, dec = a["prefill_geom"], a["decode_geom"]
    assert pf["T"] == 595 and dec["T"] == live["n_decode_steps"] == 63
    t70.close(pf["l2_p50"], live["final_norm_prefill_all_tokens"]["l2_norm"]["p50"])
    t70.close(median(r["h_norm"] for r in rows[1:]), dec["l2_p50"])
    for field, target in [("margin_d12", 2.68653), ("top1_logit", 22.5898), ("mass_top1", .895218)]:
        t70.close(median(r[field] for r in rows[1:]), target)
    return static, rows, pf["top8_channels"]


def pack_shadow(bank):
    """Persist exactly 144 shadow bytes and two little-endian radius bytes per fixture row."""
    packed = []
    maximum = 0
    for native in bank:
        w = t70.decode_native(native)
        raw = t70.encode_shadow(w, "Q4_0")
        q = t70.decode_shadow(raw, "Q4_0")
        energy = sum((8*x-y)**2 for x, y in zip(w, q))
        radius = t70.radius_word(energy)  # compares exact squares, including the predecessor
        assert len(raw) == 144
        packed.append(raw + struct.pack("<H", radius))
        maximum = max(maximum, radius)
    return packed, maximum


def width_ticks(radius, h2):
    square = t70.half_ticks(radius)**2 * h2
    root = math.isqrt(square)
    denom = (1 << 24)//t70.SHADOW_GRID
    return (root + (root*root < square) + denom-1)//denom


def shadow_rows(shadow, hidden, order):
    """One physical traversal. Decode each shadow weight row once for the whole tile."""
    energies = [sum(x*x for x in h) for h in hidden]
    for i in order:
        payload = shadow[i]
        weights = t70.decode_shadow(payload[:-2], "Q4_0")
        radius, = struct.unpack_from("<H", payload, len(payload)-2)
        intervals = []
        for h, h2 in zip(hidden, energies):
            center = sum(map(mul, weights, h))
            width = width_ticks(radius, h2)
            intervals.append((center-width, center, center+width))
        yield i, intervals


def value(word):
    return F32.unpack(word)[0]


def winner(results):
    return min(results, key=lambda pair: (-value(pair[1]), pair[0]))


def eligible(i, upper, seed, score_ticks):
    return i == seed or upper > score_ticks or (upper == score_ticks and i < seed)


@dataclass
class Plan:
    seed: int
    candidates: list  # (global ID, upper endpoint in exact integer ticks)


def plan_tile(shadow, max_radius, hidden, draft):
    """Retain a compact superset until the reached seed's native word is available."""
    D = len(draft)
    assert len(hidden) == D+1
    hint_rows = set(draft)
    order = sorted(hint_rows) + [i for i in range(len(shadow)) if i not in hint_rows]
    floors = [None]*D
    pending = [[] for _ in hidden]
    bonus_best = None
    bonus_width = width_ticks(max_radius, sum(x*x for x in hidden[D]))
    for i, bounds in shadow_rows(shadow, hidden, order):
        for t, (lo, center, upper) in enumerate(bounds):
            if t == D:
                if bonus_best is None or (center, -i) > bonus_best[:2]:
                    bonus_best = (center, -i, lo)
                # Even a later center winner has score >= current best center - max width.
                floor = bonus_best[0] - bonus_width
            else:
                if i == draft[t]:
                    floors[t] = lo
                floor = floors[t]
            if floor is None or upper >= floor:
                pending[t].append((i, upper))
    seeds = [*draft, -bonus_best[1]]
    floors.append(bonus_best[2])
    return [Plan(seed, [(i, u) for i, u in pool if u >= floor])
            for seed, pool, floor in zip(seeds, pending, floors)]


class NativeCache:
    """Cache weights across positions, with separate score computation for every activation."""
    def __init__(self, bank, hidden):
        self.bank = bank
        self.hidden = hidden
        self.decoded = {}
        self.calls = [[] for _ in hidden]

    def __call__(self, t, i):
        self.calls[t].append(i)
        if i not in self.decoded:
            self.decoded[i] = t70.decode_native(self.bank[i])
        w, h = self.decoded[i], self.hidden[t]
        assert max(map(abs, w))*max(map(abs, h))*len(h) < 2**24
        return F32.pack(sum(map(mul, w, h))/(t70.NATIVE_GRID*t70.H_GRID))


def tp_position(plan, size, ranks, read):
    """The seed owner reads first. Other ranks start with its broadcast word and known ID."""
    seed = plan.seed
    shard = size//ranks
    assert size % ranks == 0
    owner = seed//shard
    outgoing = [read(seed) if p == owner else None for p in range(ranks)]
    word, = [w for w in outgoing if w is not None]
    assert len(word) == 4
    cutoff = value(word)*t70.TICKS
    local = [(seed, word)]*ranks
    seen = {seed}
    for i, upper in plan.candidates:
        if i != seed and eligible(i, upper, seed, cutoff):
            seen.add(i)
            p = i//shard
            local[p] = winner([local[p], (i, read(i))])
    # Move raw words; converting a tied signed zero back from a selected numeric max loses bits.
    packets = [struct.pack("<I", i) + bits for i, bits in local]
    assert all(len(packet) == PAIR.size == 8 for packet in packets)
    return winner([(struct.unpack_from("<I", msg)[0], msg[4:]) for msg in packets]), seen


def verify(draft, plans, size, ranks, read):
    emitted, sets = [], []
    for t, plan in enumerate(plans):
        pair, seen = tp_position(plan, size, ranks, lambda i: read(t, i))
        emitted.append(pair)
        sets.append(seen)
        if t == len(draft) or draft[t] != pair[0]:
            return t, emitted, sets
    raise AssertionError("missing correction or bonus")


def exhaustive_prefix(draft, full):
    a = next((t for t, d in enumerate(draft) if full[t][0] != d), len(draft))
    return a, full[:a+1]


def oracle_set(bounds, words, seed):
    cutoff = value(words[seed])*t70.TICKS
    return {i for i, (_, _, u) in enumerate(bounds) if eligible(i, u, seed, cutoff)}


def union_size(sets):
    return len(set().union(*sets))


def ratio(codec, count):
    # Extrapolate a fixture survivor fraction to the real vocabulary, retaining Fraction precision.
    n = NATIVE[codec]
    return VOCAB*n/(Q(VOCAB*SHADOW) + Q(VOCAB*n, V)*count)


def baseline(bank, hidden, reference, shadow):
    """Independent full-tile Track 70 replay, including its exact lower-endpoint cutoff."""
    bounds = [[] for _ in hidden]
    for i, intervals in shadow_rows(shadow, hidden, range(V)):
        for t, (lo, center, hi) in enumerate(intervals):
            assert lo <= value(reference[t][i])*t70.TICKS <= hi
            bounds[t].append((lo, center, hi))
    sets = {1: [], 10: []}
    full, runner = [], []
    for t, row in enumerate(reference):
        order = sorted(range(V), key=lambda i: (-value(row[i]), i))
        full.append((order[0], row[order[0]]))
        runner.append(order[1])
        for k in sets:
            got, fetched = t70.screen(bounds[t], k, lambda i: t70.native_word(bank[i], hidden[t]))
            assert got == [(i, row[i]) for i in order[:k]]
            sets[k].append(fetched)
    return bounds, full, runner, sets


def exercise_hint(bank, h, bounds, words, best):
    """Keep Track 70 as fallback when a single arbitrary hint fails the one-read test."""
    ordinary, base = t70.screen(bounds, 1, lambda i: t70.native_word(bank[i], h))
    counts = []
    for hint in (best[0], min(range(V), key=lambda i: value(words[i]))):
        touched = {}
        def read(i):
            if i not in touched:
                touched[i] = t70.native_word(bank[i], h)
            return touched[i]
        cutoff = value(read(hint))*t70.TICKS
        ambiguous = [i for i, (_, _, u) in enumerate(bounds) if eligible(i, u, hint, cutoff)]
        if len(ambiguous) == 1:
            answer = (hint, touched[hint])
        else:
            got, _ = t70.screen(bounds, 1, read)
            answer = got[0]
        assert answer == ordinary[0] == best and len(touched) <= len(base)+1
        counts.append((len(ambiguous), len(touched)))
    print("M=1 (fixed-cut reads, protected reads) for winner and worst hint", counts)
    assert counts[1][0] > len(base)+1


def compare_transaction(bank, hidden, plans, draft, full, reference, bounds, a):
    base_a, base_emitted = exhaustive_prefix(draft, full)
    assert base_a == a
    seeds = [*draft, max(range(V), key=lambda i: (bounds[-1][i][1], -i))]
    all_sets = [oracle_set(b, row, seed) for b, row, seed in zip(bounds, reference, seeds)]
    assert [p.seed for p in plans] == seeds
    for ranks in (2, 4):
        cache = NativeCache(bank, hidden)
        actual_a, actual, sets = verify(draft, plans, V, ranks, cache)
        assert actual_a == base_a
        assert [i for i, _ in actual] == [i for i, _ in base_emitted]
        assert [w for _, w in actual] == [w for _, w in base_emitted]
        assert sets == all_sets[:a+1]
        for t, calls in enumerate(cache.calls):
            if t <= a:
                assert calls[0] == seeds[t] and len(calls) == len(set(calls)) == len(sets[t])
                assert set(calls) == sets[t]
            else:
                assert not calls
        assert set(cache.decoded) == set.union(*sets)
    return union_size(sets), union_size(all_sets), sum(map(len, sets))


def transactions(codec, bank, hidden, reference, shadow, maximum, bounds, full, runner, sets):
    for D, start in ((7, 0), (7, 8), (15, 0)):
        stop = start+D+1
        tile, gold = hidden[start:stop], full[start:stop]
        row_bounds, words = bounds[start:stop], reference[start:stop]
        old_greedy, old_ten = (union_size(sets[k][start:stop]) for k in (1, 10))
        counts = []
        for a in range(D+1):
            # Control the first mismatch. The losing proposal is the native runner-up.
            draft = [pair[0] for pair in gold[:-1]]
            if a < D:
                draft[a] = runner[start+a]
            plans = plan_tile(shadow, maximum, tile, draft)
            count, unordered, total = compare_transaction(
                bank, tile, plans, draft, gold, words, row_bounds, a)
            assert count <= unordered and count <= total
            counts.append(count)
            if a in (0, 1, 2, 4, 7, 15):
                print(f"{codec} f{D} start={start} a={a:2d} old={old_greedy}/{old_ten} "
                      f"seeded_full={unordered} prefix={count} dots={total} "
                      f"dense/old={float(ratio(codec,old_greedy)):.5f} "
                      f"dense/prefix={float(ratio(codec,count)):.5f}")
        print(f"{codec} f{D} start={start} prefix unions by a={counts}")
        for p in PROBABILITIES:
            masses = [p**t*(1-p) for t in range(D)] + [p**D]
            assert sum(masses) == 1
            reached = sum(m*(t+1) for t, m in enumerate(masses))
            assert reached == sum(p**t for t in range(D+1)) == (1-p**(D+1))/(1-p)
            expected_u = sum(m*k for m, k in zip(masses, counts))
            print(f"E {codec} f{D} start={start} p={p} positions={reached} ({float(reached):.5f}) "
                  f"position factor={float((D+1)/reached):.4f} E[union]={float(expected_u):.5f} "
                  f"dense/E[bytes]={float(ratio(codec,expected_u)):.5f} ({ratio(codec,expected_u)})")


def boundaries(bank, h, shadow, maximum, bounds, row, best):
    # Reuse one activation twice. This forces an actual weight-cache hit on every bonus survivor.
    plans = plan_tile(shadow, maximum, [h, h], [best[0]])
    cache = NativeCache(bank, [h, h])
    a, output, sets = verify([best[0]], plans, V, 4, cache)
    assert a == 1 and output == [best, best]
    assert len(cache.decoded) == union_size(sets) < sum(map(len, sets))
    assert sets[0] == oracle_set(bounds, row, best[0])
    print("repeated activation: unique native rows, native dots", len(cache.decoded), sum(map(len, sets)))

    # Exercise both zero word signs at real verifier depths, including cross-owner ties.
    pool = list(enumerate([0]*4))
    for D in (7, 15):
        sign = -0.0 if D == 7 else +0.0
        zero_words = [F32.pack(sign), F32.pack(-sign)]*2
        for reject in (0, 2, D):
            draft = [0]*D
            if reject < D:
                draft[reject] = 3
            plans = [Plan(i, pool) for i in [*draft, 0]]
            calls = []
            def read(t, i):
                calls.append((t, i))
                return zero_words[i]
            a, output, sets = verify(draft, plans, 4, 4, read)
            assert a == reject and output == [(0, zero_words[0])]*(a+1)
            assert all(seen == {0} for seen in sets[:a])
            assert sets[a] == ({0} if a == D else {0, 1, 2, 3})
            assert max(t for t, _ in calls) == a

    # Two indistinguishable partial replays; the unseen survivor changes the correction.
    for last, wanted in ((2, 2), (0, 1)):
        scores = [F32.pack(x) for x in (0, 1, last)]
        got, touched = tp_position(Plan(0, [(0, 0), (1, t70.TICKS), (2, 2*t70.TICKS)]),
                                   3, 1, scores.__getitem__)
        assert value(scores[1]) > value(scores[0]) and got == (wanted, scores[wanted])
        assert touched == {0, 1, 2}
    # At T=1 these exact unnormalized masses correspond to logits log(2) and zero.
    assert math.log(2) > 0
    full_z, truncated_z = 2+1, 2
    q_draft = Q(1)
    assert min(1, Q(2, full_z)/q_draft) == Q(2, 3)
    assert min(1, Q(2, truncated_z)/q_draft) == 1


def packed_one_read(codec):
    # Constant packed rows have zero Q4 residual. Rank three owns the strict winner.
    bank = [t70.NATIVE_BLOCK.pack(1/t70.NATIVE_GRID, *([code]*32))*8
            for code in (-64, 0, 32, 64)]
    if codec == "Q6_K":
        bank = t70.make_q6_bank(bank)
    h = [t70.H_GRID]*256
    shadow, maximum = pack_shadow(bank)
    assert maximum == 0
    full = winner([(i, t70.native_word(w, h)) for i, w in enumerate(bank)])
    assert full[0] == 3
    draft = [3]*15
    tile = [h]*16
    cache = NativeCache(bank, tile)
    a, result, sets = verify(draft, plan_tile(shadow, maximum, tile, draft), 4, 4, cache)
    assert a == 15 and result == [full]*16 and sets == [{3}]*16
    assert cache.calls == [[3]]*16 and set(cache.decoded) == {3}


def main():
    static, live, channels = profile()
    source, hidden, _ = t70.make_fixture(static, live, channels)
    for codec, bank in (("Q8_0", source), ("Q6_K", t70.make_q6_bank(source))):
        assert all(len(row)*10 == NATIVE[codec] for row in bank)
        reference = t70.exhaustive(bank, hidden)
        shadow, maximum = pack_shadow(bank)
        bounds, full, runner, sets = baseline(bank, hidden, reference, shadow)
        historical = (265, 111, 113, 211) if codec == "Q8_0" else (257, 111, 109, 206)
        assert (sum(map(len, sets[10])), union_size(sets[10][:8]),
                union_size(sets[10][8:]), union_size(sets[10])) == historical
        if codec == "Q8_0":
            assert [len(s) for s in sets[1]] == [12]*16 and union_size(sets[1]) == 192
        packed_one_read(codec)
        exercise_hint(bank, hidden[0], bounds[0], reference[0], full[0])
        transactions(codec, bank, hidden, reference, shadow, maximum, bounds, full, runner, sets)
        boundaries(bank, hidden[0], shadow, maximum, bounds[0], reference[0], full[0])
    print("PASS: 0 differing accepted lengths, 0 differing emitted IDs, 0 differing binary32 words")


if __name__ == "__main__":
    main()
