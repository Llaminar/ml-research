"""Track 75. Run from any directory with Python 3.10+, offline, without dependencies."""

from __future__ import annotations

import json
import random
import struct
from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path

PROFILE = Path(__file__).resolve().parent / "data" / "qfn_empirical_activation_profile.json"
K = 512
LAYERS = 12
NS = tuple(1 << power for power in range(14, 21))
MS = (1, 8, 16)
MIB = 1 << 20
Record = tuple[int, int]  # global pool ID, untouched binary32 score word
Key = tuple[int, int]  # larger wins
Bounds = tuple[list[Key], list[Key]]
WORD = struct.Struct("<I")
FLOAT = struct.Struct("<f")
PACKET = struct.Struct("<II")


def bits(value: float) -> int:
    return WORD.unpack(FLOAT.pack(value))[0]


def number(word: int) -> float:
    return FLOAT.unpack(WORD.pack(word))[0]


def key(word: int, pool: int) -> Key:
    assert 0 <= word < 0x7f800000 or word == 0x80000000
    return (0 if word == 0x80000000 else word, -pool)


def reference(words: list[int]) -> list[Record]:
    # Independent comparator uses binary32 values, including IEEE signed-zero equality.
    ids = sorted(range(len(words)), key=lambda i: (-number(words[i]), i))[:K]
    return [(i, words[i]) for i in ids]


def wire_merge(messages: list[list[Record]], limit: int = K) -> list[Record]:
    decoded = []
    for message in messages:
        wire = b"".join(PACKET.pack(*record) for record in message)
        decoded.extend(PACKET.iter_unpack(wire))
    assert len({i for i, _ in decoded}) == len(decoded)
    decoded.sort(key=lambda w: key(w[1], w[0]), reverse=True)
    return decoded[:limit]


def parity(got: list[Record], ref: list[Record]) -> None:
    assert len(got) == len(ref)
    assert sum(a != b for (a, _), (b, _) in zip(got, ref)) == 0, "global ID mismatch"
    assert sum(a != b for (_, a), (_, b) in zip(got, ref)) == 0, "raw score word mismatch"


def owners(count: int, ranks: int, stride: bool) -> list[range]:
    if stride:
        return [range(r, count, ranks) for r in range(ranks)]
    width = (count + ranks - 1) // ranks
    return [range(min(r * width, count), min((r + 1) * width, count)) for r in range(ranks)]


def geometry() -> None:
    # Independent per-layer replicated byte receipts at the smallest context.
    q0, fp0 = 557_056, 2_097_152
    assert PACKET.size == 8 and 4 * K == 2048
    assert [m * K * PACKET.size for m in MS] == [4096, 32768, 65536]
    print("tokens | Q8 MiB P1/2/4 | FP32 MiB P1/2/4 | 12-layer MiB/GPU P1/2/4")
    for j, n in enumerate(NS):
        pools = n // 4
        columns = [[], [], []]
        for p in (1, 2, 4):
            counts = list(map(len, owners(pools, p, True)))
            assert sum(counts) == pools and min(counts) == max(counts) == pools // p
            q, fp = 136 * max(counts), 512 * max(counts)
            total = LAYERS * (q + fp)
            assert (q * p, fp * p) == (q0 << j, fp0 << j)
            assert total * p == LAYERS * pools * 648
            for cap in (6 * MIB, 8 * MIB):
                assert (q <= cap) == (n <= 4 * p * (cap // 136))
            for col, value in zip(columns, (q, fp, total)):
                col.append(f"{value / MIB:.9g}")
        print(n, *("/".join(c) for c in columns), sep=" | ")
    for cap in (6 * MIB, 8 * MIB):
        for p in (1, 2, 4):
            last = 4 * p * (cap // 136)
            for n in range(last - 4, last + 9):
                biggest = max(map(len, owners(n // 4, p, True)))
                assert (136 * biggest <= cap) == (n <= last + 3)
    assert 12 * 648 * (65536 - 16384) == 382_205_952
    assert 12 * 648 * (262144 - 65536) == 1_528_823_808
    assert 136 * 65536 > 8 * MIB > 136 * 32768
    for p in (2, 4):
        for start in range(2 * p):
            for length in range(3 * p + 1):
                counts = [sum(i % p == r for i in range(start, start + length)) for r in range(p)]
                assert min(counts) == length // p and max(counts) == (length + p - 1) // p


def calibrated_words(cdf: dict, size: int, pattern: str, rng: random.Random) -> list[int]:
    # Interpolate the measured 4096-order statistics. A larger row reuses their quantiles.
    anchors = [(0, cdf["min"]), (410, cdf["p10"]), (2048, cdf["p50"]),
               (4096 - 513, cdf["s_513"]), (4096 - 512, cdf["s_512"]),
               (3686, cdf["p90"]), (4096 - 64, cdf["s_64"]),
               (4054, cdf["p99"]), (4095, cdf["s_1"])]
    scores = []
    j = 0
    for pos in range(size):
        x = pos * 4095 / (size - 1)
        while x > anchors[j + 1][0]:
            j += 1
        left, low = anchors[j]
        right, high = anchors[j + 1]
        assert low <= high
        scores.append(bits(low + (high - low) * (x - left) / (right - left)))
    if size == 4096:
        assert all(scores[pos] == bits(value) for pos, value in anchors)
    rng.shuffle(scores)
    if pattern == "recent":
        # Plant a single recent hot run without changing any marginal order statistic.
        scores.sort()
        body, burst = scores[:-K], scores[-K:]
        rng.shuffle(body)
        rng.shuffle(burst)
        return body + burst
    return scores


def intervals(words: list[int], halfwidth: float, rng: random.Random) -> Bounds:
    lo, hi = [], []
    for i, word in enumerate(words):
        value = number(word)
        center = value + rng.uniform(-0.75, 0.75) * halfwidth
        lo.append(key(bits(max(0.0, center - halfwidth)), i))
        hi.append(key(bits(max(0.0, center + halfwidth)), i))
        assert lo[-1] <= key(word, i) <= hi[-1]
    return lo, hi


def kth(values: list[Key], ids: range, k: int) -> Key:
    return sorted((values[i] for i in ids), reverse=True)[k - 1]


def fetch(words: list[int], ids: range, hi: list[Key], cut: Key,
          cache: dict[int, int]) -> list[Record]:
    exact = []
    for i in ids:
        if hi[i] >= cut:
            if i not in cache:
                cache[i] = words[i]
            exact.append((i, cache[i]))
    return exact


def select(words: list[int], ids: range, bounds: Bounds, seed: Key | None,
           cache: dict[int, int]) -> list[Record]:
    # An upper key below the witnessed cutoff cannot win.
    if not ids:
        return []
    lo, hi = bounds
    cut = kth(lo, ids, min(K, len(ids)))
    if seed is not None:
        cut = max(cut, seed)
    exact = fetch(words, ids, hi, cut, cache)
    survivors = [w for w in exact if seed is None or key(w[1], w[0]) >= seed]
    survivors.sort(key=lambda w: key(w[1], w[0]), reverse=True)
    return survivors[:K]


def global_seed(words: list[int], bounds: Bounds, shards: list[range],
                caches: list[dict[int, int]], tight: bool) -> Key:
    # One lower key per nonzero quota. All ranks derive the weakest proposal by allgather.
    remaining = min(K, sum(map(len, shards)))
    quotas = [0] * len(shards)
    while remaining:
        for r, ids in enumerate(shards):
            if quotas[r] < len(ids) and remaining:
                quotas[r] += 1
                remaining -= 1
    proposals = []
    for ids, q, cache in zip(shards, quotas, caches):
        if q:
            lower = kth(bounds[0], ids, q)
            if tight:
                records = fetch(words, ids, bounds[1], lower, cache)
                lower = sorted((key(w, i) for i, w in records), reverse=True)[q - 1]
            proposals.append(lower)
    return min(proposals)


@dataclass
class Row:
    winners: list[int]
    exact_reads: list[int]
    sent: list[int]
    ambiguous: list[int]
    cutoffs: list[float]


def exercise(words: list[int], bounds: Bounds, ranks: int, stride: bool, two: bool,
             tight: bool = False) -> Row:
    shards = owners(len(words), ranks, stride)
    assert sorted(i for ids in shards for i in ids) == list(range(len(words)))
    ref = reference(words)
    win = {i for i, _ in ref}
    caches: list[dict[int, int]] = [{} for _ in shards]
    seed = global_seed(words, bounds, shards, caches, tight) if two and words else None
    if seed is not None:
        assert seed <= key(ref[-1][1], ref[-1][0])
    messages, reads, counts, ambiguous, cutoffs = [], [], [], [], []
    for ids, cache in zip(shards, caches):
        msg = select(words, ids, bounds, seed, cache)
        messages.append(msg)
        reads.append(len(cache))
        counts.append(sum(i in win for i in ids))
        if ids:
            q = min(K, len(ids))
            low, high = (kth(b, ids, q) for b in bounds)
            ambiguous.append(sum(bounds[1][i] >= low and bounds[0][i] < high for i in ids))
            local = sorted((key(words[i], i) for i in ids), reverse=True)[q - 1]
            if len(ids) >= K:
                assert local <= key(ref[-1][1], ref[-1][0])
            cutoffs.append(number(local[0]))
    direct = wire_merge(messages)
    parity(direct, ref)
    tree = messages
    while len(tree) > 1:
        tree = [wire_merge(tree[j:j + 2]) for j in range(0, len(tree), 2)]
    parity(tree[0], ref)
    return Row(counts, reads, list(map(len, messages)), ambiguous, cutoffs)


def simulations(profile: dict) -> None:
    idx = profile["model"]["indexer"]
    assert (idx["pool_size"], idx["top_k_pools"], idx["head_dim"], idx["q_heads"]) == (4, K, 128, 4)
    assert len(profile["model"]["qsa_layers"]) == LAYERS
    rates = []
    print("L3 recent | pools/TP | layout | winners | cutoff range | local ambiguous | exact reads | sent")
    cases = 0
    for layer in profile["model"]["audited_layers"]:
        data = profile["layers"][f"L{layer}"]["indexer"]
        screen = data["per_pool_int8_int4_exact_screening_16k"]["int8_exact_screen"]
        rates.append(screen["ambig_pct"])
        cdf = data["score_cdf"]["16k_I4096"]
        assert screen["t_L"] <= cdf["s_512"] <= screen["t_H"]
        for n in (4096, 16384):
            for pattern in ("permuted", "recent"):
                rng = random.Random(75000 + n + layer)
                words = calibrated_words(cdf, n, pattern, rng)
                bounds = intervals(words, screen["mean_band_halfwidth"], rng)
                for p in (2, 4):
                    for stride, two, tight in ((False, False, False), (True, False, False),
                                               (True, True, False), (True, True, True)):
                        row = exercise(words, bounds, p, stride, two, tight)
                        cases += 1
                        if not two:
                            assert row.sent == [K] * p
                        if pattern == "recent":
                            ideal = [K // p] * p if stride else [0] * (p - 1) + [K]
                            # L23 has s_512 == s_513: an older equal score wins by ID.
                            boundary = min(words[-K:])
                            tied_body = words[:-K].count(boundary)
                            assert sum(abs(a - b) for a, b in zip(row.winners, ideal)) <= 2 * tied_body
                            if tight and row.winners == ideal:
                                assert row.sent == ideal
                        if layer == 3 and pattern == "recent":
                            layout = "tight" if tight else ("seed" if two else ("stride" if stride else "block"))
                            print(n, p, layout, row.winners,
                                  f"{min(row.cutoffs):.3f}..{max(row.cutoffs):.3f}",
                                  row.ambiguous, row.exact_reads, row.sent)
    assert rates == [7.96, 13.28, 13.11] and cases == 96
    print(f"{cases} CDF-calibrated distributed comparisons, zero ID and zero raw word differences")


def adversaries() -> None:
    # Exercise empty shards, uneven partitions, identity rows and the cutoff inside a zero tie.
    for n in (0, 1, 3, 511, 512, 513, 2051):
        words = [0x80000000 if i % 2 else 0 for i in range(n)]
        if n > K:
            words[-1] = bits(1.0)
        keys = [key(w, i) for i, w in enumerate(words)]
        for p in (2, 4):
            for stride, two in ((False, False), (True, False), (True, True)):
                exercise(words, (keys, keys), p, stride, two)
        if n >= K:
            assert {w for _, w in reference(words)} >= {0, 0x80000000}

    # Two equally scoring contenders for slot 512 in adjacent blocks. The second aliases slot 0.
    words = [0] * 2048
    words[1] = words[512] = bits(1)
    words[1024:1535] = [bits(2)] * 511
    tied = reference(words)
    local_messages = []
    for r, ids in enumerate(owners(len(words), 4, False)):
        ranked = sorted(ids, key=lambda i: key(words[i], i), reverse=True)[:K]
        local_messages.extend((words[i], i - ids.start, r, i) for i in ranked)
    aliased = sorted(local_messages, key=lambda w: (-w[0], w[1], w[2]))[:K]
    assert tied[-1][0] == 1 and aliased[-1][-1] == 512

    words = [bits(float(255 <= i < 767)) for i in range(2048)]
    shards = owners(len(words), 4, False)
    messages = [[(i, words[i]) for i in sorted(ids, key=lambda i: key(words[i], i),
                                                reverse=True)[:256]] for ids in shards]
    lost = {i for i, _ in reference(words)} - {i for i, _ in wire_merge(messages)}
    assert lost == {511}
    print("Cross-shard signed zeros retained; local-ID alias flips 1 to 512; cap 256 drops ID 511.")


@dataclass(frozen=True)
class Device:
    name: str
    p: int
    startup: F
    bandwidth: F  # decimal GB/s
    at64: tuple[F, ...]
    at32: tuple[F, ...]
    ms512: tuple[F, ...]  # measured qfn_cal, twelve layers
    alpha: tuple[F, ...]  # percentages, 16/32/64K


def numbers(values: str) -> tuple[F, ...]:
    return tuple(map(F, values.split()))


AMD = Device("MI50", 4, F("12.15"), F("13.94"), numbers("85.57 130.81 162.90"),
             numbers("67.86 111.19 135.08"), numbers("6.72 9.15 13.62 20.95 35.40"),
             numbers("16.82 10.11 5.90"))
RTX = Device("RTX 3090", 2, F("11.26"), F(16), numbers("37.1 54.7 71.1"), (),
             numbers("3.85 4.73 6.13 8.72 13.48"), numbers("23.2 13.0 7.1"))


def local_fit(gpu: Device, j: int) -> tuple[F, F]:
    t64 = gpu.at64[j]
    if gpu.at32:
        slope = (t64 - gpu.at32[j]) / 32768
    else:
        # Transfer only the relative 16K:64K M512 shape to the single available decode anchor.
        t16 = t64 * gpu.ms512[0] / gpu.ms512[2]
        slope = (t64 - t16) / (65536 - 16384)
    return t64 - 65536 * slope, slope


def pricing() -> None:
    merge = F(2)  # microseconds per layer, scenario for both machines
    for gpu in (AMD, RTX):
        print(gpu.name, "microseconds/layer, replicated / one round; M=1,8,16")
        cross = []
        for n in NS:
            cells = []
            for j, m in enumerate(MS):
                intercept, slope = local_fit(gpu, j)
                serial = intercept + slope * n
                local = intercept + slope * F(n, gpu.p)
                traffic = m * (gpu.p - 1) * K * PACKET.size
                wire = traffic / (1000 * gpu.bandwidth)
                tax = gpu.startup + merge + wire
                sharded = local + tax
                ns = tax / (slope * (1 - F(1, gpu.p)))
                align = 4 * gpu.p
                first = align * (ns // align + 1)
                assert first - align <= ns < first
                assert (sharded < serial) == (n >= first)
                if n == 65536:
                    assert serial == gpu.at64[j]
                if n == 32768 and gpu.at32:
                    assert serial == gpu.at32[j]
                if n == NS[0]:
                    cross.append(first)
                cells.append(f"{float(serial):.2f}/{float(sharded):.2f}")
            print(n, *cells, sep=" | ")
        print("first winning aligned N:", *cross)
        print("M512 measured ms/12L:", *(f"{float(x):.2f}" for x in gpu.ms512))
        # Global 64K, equal local shards at 16K (TP4) or 32K (TP2). Published M512 rates.
        alpha_local = gpu.alpha[0 if gpu.p == 4 else 1] / 100
        alpha_global = gpu.alpha[-1] / 100
        saved = (alpha_local - alpha_global) * (16384 // gpu.p)
        ratio = alpha_local / (gpu.p * alpha_global)
        print(f"64K local/replicated refinements {float(ratio):.4f}, "
              f"global-rate seed saves {float(saved):.3f} refinements/rank/row")
        # Ideal balanced survivors; charge the 8-byte proposal in the same effective wire budget.
        for m in MS:
            saved_wire = m * (gpu.p - 1) * (8 * (K - K // gpu.p) - 8) / (1000 * gpu.bandwidth)
            ref_cost = (gpu.startup - saved_wire) / (saved * m)
            print(f"M={m} ideal two-round break-even: t_ref > {float(1000 * ref_cost):.3f} ns")
    base, slope = local_fit(RTX, 1)
    m8_wire = 8 * K * PACKET.size / (1000 * RTX.bandwidth)
    for label, startup in (("Bulk128", F("20.48")), ("LL64", F("23.55"))):
        horizon = (startup + m8_wire + merge) / (slope / 2)
        first = 8 * (horizon // 8 + 1)
        print(f"3090 M8 {label} startup proxy {float(startup):.2f} us: "
              f"first N={first}, T1(64K)={float(base + slope * 32768 + startup + m8_wire + merge):.2f} us")
    assert F("13.94") / F("14.18") > F("0.98")


def main() -> None:
    with PROFILE.open(encoding="utf-8") as handle:
        profile = json.load(handle)
    geometry()
    simulations(profile)
    adversaries()
    pricing()


if __name__ == "__main__":
    main()
