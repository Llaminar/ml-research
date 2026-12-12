#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Batch 29, Track 99. Exact fabric and crossover tests, seeded residency replays."""

import json
from collections import Counter, OrderedDict, defaultdict
from fractions import Fraction as Q
from itertools import product
from math import ceil, floor
from pathlib import Path
from random import Random

SEED = 290099
WINDOWS = 96
OOS = Path(__file__).with_name("docs") / "qfn_batch20_outofsample_validation.json"


def wire(gen, lanes):
    """Gen3/4 encoded bytes per microsecond in one direction."""
    return Q({3: 8000, 4: 16000}[gen] * lanes * 128, 8 * 130)


def greedy(switch, mutual, local):
    """Use the pinned follower order and cap. A singleton stays on the host path."""
    used, groups = set(), []
    for i in range(len(switch)):
        if i in used:
            continue
        group = [i]
        used.add(i)
        for j in range(i + 1, len(switch)):
            if j in used or (local and switch[i] != switch[j]):
                continue
            if all(mutual[m][j] for m in group):
                group.append(j)
                used.add(j)
                if len(group) == 8:
                    break
        groups.append(group)
    return groups


def phase(switch, groups, payload, fold):
    """Route host and peer legs. Reverse all arrows for P2b."""
    links, crossbar, ddr = Counter(), Counter(), 0
    for leader, *peers in groups:
        for src, dst in [(None, leader)] + [(leader, p) for p in peers]:
            if fold:
                src, dst = dst, src
            a = None if src is None else switch[src]
            b = None if dst is None else switch[dst]
            if None in (a, b):
                ddr += payload
            for sw in {a, b} - {None}:
                crossbar[sw] += payload
            if a != b:
                if a is not None:
                    links[a, "out"] += payload
                if b is not None:
                    links[b, "in"] += payload
    return links, crossbar, ddr


def check_cliques():
    x, y = 2**20, 2**21
    single, split = (0, 0, 0, 0), (0, 0, 1, 1)
    full = [[True] * 4 for _ in range(4)]
    one = greedy(single, full, False)
    merged = greedy(split, full, False)
    local = greedy(split, full, True)
    assert one == merged == [[0, 1, 2, 3]] and local == [[0, 1], [2, 3]]
    blocked = [[a == b for b in split] for a in split]
    assert greedy(split, blocked, False) == local
    for b, fold in ((x, False), (y, True)):
        down, up = ("out", "in") if fold else ("in", "out")
        assert phase(single, one, b, fold) == ({(0, down): b}, {0: 4*b}, b)
        assert phase(single, [[i] for i in range(4)], b, fold) == (
            {(0, down): 4*b}, {0: 4*b}, 4*b)
        assert phase(split, merged, b, fold) == (
            {(0, down): b, (0, up): 2*b, (1, down): 2*b}, {0: 4*b, 1: 2*b}, b)
        assert phase(split, local, b, fold) == (
            {(0, down): b, (1, down): b}, {0: 2*b, 1: 2*b}, 2*b)

    def service(switch, groups, u, d):
        total = 0
        for b, fold in ((x, False), (y, True)):
            links, _, ddr = phase(switch, groups, b, fold)
            total += max(max(links.values()) / u, ddr / d)
        return total

    print("MI50 fabric floors in us for 1+2 MiB, DDR 48 GB/s: single / merged / local")
    for gen, lanes in product((3, 4), (8, 16)):
        u = wire(gen, lanes)
        for d in (u/2, u, 2*u, Q(48000)):
            one_t = service(single, one, u, d)
            cross_t = service(split, merged, u, d)
            local_t = service(split, local, u, d)
            assert one_t == (x+y) * max(1/u, 1/d)
            assert (local_t < cross_t) == (u < d)
            assert (local_t == cross_t) == (u == d)
            for ka, kb in product(range(1, 5), repeat=2):
                layout = (0,) * ka + (1,) * kb
                all_peers = [[True] * len(layout) for _ in layout]
                times = [service(layout, greedy(layout, all_peers, p), u, d)
                         for p in (True, False)]
                assert (times[0] < times[1]) == (kb > 1 and 2*u < kb*d)
            if d == 48000:
                print(f"  Gen{gen} x{lanes:<2}  {float(one_t):7.2f} "
                      f"{float(cross_t):7.2f} {float(local_t):7.2f}")


def check_rows():
    """Fit a line to two scenario anchors. The header gives ranges per regime."""
    for saved in (2500, 2950, 3400):
        slope = Q(33 + saved, 512 - 16)
        overhead = 33 + 16*slope
        # Illustrative 6 bytes per lane. Assume R_sw = 4 R_host at the reference point.
        ref = 6 * 2560 * Q(11, 4) / slope
        sw = 4 * ref
        bar = skew = overhead / 3
        starts = {}
        for k, gen, width in product((2, 4, 8), (3, 4), (2560, 3072, 4096)):
            host = ref * wire(gen, 16) / wire(3, 16)
            b = 6 * width
            delta = b * ((k-1)/host - 1/sw)
            assert 0 < delta and host < wire(gen, 16)
            star = overhead / delta
            starts[k, gen, width] = floor(star) + 1
            for m in (*range(513), star):
                direct = 100 + k*m*b/host
                peer = 100 + m*b*(1/host + 1/sw) + 2*bar + skew
                assert direct - peer == m*delta - overhead
                assert (peer < direct) == (m > star)
                assert (peer > direct) == (m < star)
                if isinstance(m, int):
                    assert (peer < direct) == (m >= starts[k, gen, width])
                if (k, gen, width) == (4, 3, 2560):
                    if m == 16:
                        assert peer - direct == 33
                    if m == 512:
                        assert peer - direct == -saved
        for k, gen, width in starts:
            if k < 8:
                assert starts[2*k, gen, width] < starts[k, gen, width]
            if gen == 3:
                assert starts[k, 3, width] < starts[k, 4, width]
            assert starts[k, gen, 4096] < starts[k, gen, 3072] < starts[k, gen, 2560]
        print(f"Row anchors +33 / -{saved} us: M*={float(overhead/slope):.4f}, "
              f"first win {starts[4, 3, 2560]}")
        if saved == 2950:
            print("  first winning M by d_model 2560 / 3072 / 4096")
            for k, gen in product((2, 4, 8), (3, 4)):
                print(f"  K={k} Gen{gen}", *(starts[k, gen, d] for d in (2560, 3072, 4096)))


def slots(wave, paths, rates, mem):
    """Count logical endpoint lanes and walk physical routes via the common prefix."""
    sends, receives, links = Counter(), Counter(), Counter()
    ddr = 0
    for src, dst, staged in wave:
        assert src != dst and 0 <= src < len(paths) and 0 <= dst < len(paths)
        sends[src] += 1
        receives[dst] += 1
        a, b = paths[src], paths[dst]
        common = 0
        if staged:
            ddr += 2
        else:
            while common < min(len(a), len(b)) and a[common] == b[common]:
                common += 1
        for direction, path in enumerate((a, b)):
            for i in range(common + 1, len(path) + 1):
                links[path[:i], direction] += 1
    ep = max([0, *sends.values(), *receives.values()])
    cut = max(ep, ceil(ddr / mem), *(ceil(n / rates[b]) for (b, _), n in links.items()))
    return ep, cut


def capacity_oracle(wave, paths, rates, mem):
    """Independently enumerate integer budgets using subtree membership on explicit legs."""
    root = len(paths)
    legs = []
    for a, b, staged in wave:
        legs.extend([(a, root), (root, b)] if staged else [(a, b)])
    bounds = [(sum(root in leg for leg in legs), mem)]
    for b, rate in rates.items():
        inside = {p for p, path in enumerate(paths) if path[:len(b)] == b}
        for i in (0, 1):
            bounds.append((sum(t[i] in inside and t[1-i] not in inside for t in legs), rate))
    ep = max(sum(t[i] == p for t in wave) for i in (0, 1) for p in range(root))
    n = ep
    while any(count > n * rate for count, rate in bounds):
        n += 1
    return ep, n


def valid(gain, slots_paid, minimum, *, swaps=1, wave=None,
          participants=(10, 12, 500, 500), ceiling=100):
    """Positive-slot valid() predicates on small integers, well below uint64 overflow."""
    pre, post, total, after = wave or (50 + gain, 50, 500, 500)
    a, b, t, u = participants
    return (slots_paid > 0 and swaps > 0 and gain > 0 and gain >= slots_paid * minimum
            and total == after > 0 and post < pre and t == u > 0 and (b < a or post < pre)
            and (ceiling == 0 or post * 1000 <= total * ceiling))


def check_waves():
    rng = Random(SEED)
    dual = ((0,), (0,), (1,), (1,))
    hybrid = ((0,), (0,), (), ())  # GPU pair and two logical CPU workers at the root
    unit = {(0,): Q(1), (1,): Q(1)}
    for paths, staged, expected in ((dual, False, 2), (hybrid, True, 4)):
        assert slots([(0, 2, staged), (1, 3, staged)], paths, unit, Q(1)) == (1, expected)
    assert slots([(0, 2, False), (2, 0, False)], dual, unit, Q(1)) == (1, 1)
    assert slots([], dual, unit, Q(1)) == (0, 0)
    for label, paths in (("4xMI50", dual), ("2xGPU/2xCPU", hybrid)):
        gaps = rejected = 0
        for _ in range(200):
            wave = []
            for _ in range(rng.randint(1, 12)):
                if paths == hybrid:
                    # Every cross-domain edge explicitly uses a two-leg RAM relay.
                    a, b = rng.randrange(2), rng.randrange(2, 4)
                    if rng.randrange(2):
                        a, b = b, a
                else:
                    a, b = rng.sample(range(4), 2)
                wave.append((a, b, paths == hybrid))
            choices = (Q(1, 2), Q(1), Q(3, 2), Q(2))
            rates = {p: rng.choice(choices) for p in sorted(set(paths) - {()})}
            mem = rng.choice(choices + (Q(4),))
            ep, cut = slots(wave, paths, rates, mem)
            assert (ep, cut) == capacity_oracle(wave, paths, rates, mem)
            assert 0 < ep <= cut
            gaps += ep < cut
            for minimum in (0, 3):
                lost = []
                for gain in range(cut * minimum + 2):
                    old, new = valid(gain, ep, minimum), valid(gain, cut, minimum)
                    assert not new or old
                    if old and not new:
                        lost.append(gain)
                assert lost == list(range(ep * minimum, cut * minimum))
                rejected += len(lost)
            for kw in (dict(swaps=0), dict(ceiling=99), dict(wave=(100, 50, 500, 499)),
                       dict(participants=(10, 12, 500, 0))):
                assert not any(valid(cut * 3, n, 3, **kw) for n in (ep, cut))
        assert 0 < gaps <= 200 and rejected > 0
        print(f"{label}: {gaps}/200 waves undercounted, {rejected} false (wave, gain) "
              "pairs rejected at floor 3")


def eligible(rc, seen_windows):
    return rc >= 2 or seen_windows >= 2


def cold_replay(stream, two_hit):
    """Online, unbounded shadow. Serve the triggering touch on CPU, then upload."""
    cache, seen, counts = set(), defaultdict(set), Counter()
    hits = 0
    for window, expert in stream:
        counts[window, expert] += 1
        seen[expert].add(window)
        if expert in cache:
            hits += 1
        elif not two_hit or eligible(counts[window, expert], len(seen[expert])):
            cache.add(expert)
    return hits, cache


def check_cold():
    rng = Random(SEED + 1)
    n, size = 100, 3_134_000
    for ones, r in product((0, 50, 55, 60, n), (2, 3, 5, 8)):
        # Some experts recur in the first window, others first recur across windows.
        stream = [(0, e) for e in range(n)]
        stream += [(i if e % 2 else 0, e) for e in range(ones, n) for i in range(1, r)]
        rng.shuffle(stream)
        stream.sort(key=lambda touch: touch[0])
        early, lru = cold_replay(stream, False)
        late, filtered = cold_replay(stream, True)
        assert lru == set(range(n)) and filtered == set(range(ones, n))
        assert early - late == n - ones and late == (r-2) * (n-ones)
        phi = Q(ones, n)
        assert len(lru - filtered) * size == phi*n*size
        if filtered:
            assert Q(len(lru)*size, len(filtered)*size) == 1/(1-phi)
        for value, cost in product((1, 2, 3), range(10)):
            two = late*value - len(filtered)*cost
            naive = early*value - len(lru)*cost
            assert (two > max(0, naive)) == (phi < 1 and cost < (r-2)*value and
                                              (1-phi)*value < phi*cost)
    print("Uncapped, no eviction: LRU / two-hit bytes at 50/55/60% one-shot = 2.00/2.22/2.50")


def make_trace(rng, rows, active, fraction, targets):
    """Synthetic windows with nested static hit totals and a changing working set."""
    routes = rows * 10
    singletons = min(floor(Q(3, 5)*active), max(ceil(Q(active, 2)), round(fraction*active)))
    assert Q(1, 2) <= Q(singletons, active) <= Q(3, 5)
    # Each tier contributes the difference between adjacent cumulative hit targets.
    tiers = [(0, Q(0)), *targets.items(), (512, Q(1))]
    trace = []
    for w in range(WINDOWS):
        if w % 8 == 0:
            pools = {}
        window = []
        for (lo, a), (hi, b) in zip(tiers, tiers[1:]):
            ones = round(b * singletons) - round(a * singletons)
            many = round(b * (active-singletons)) - round(a * (active-singletons))
            # Spread each tier’s integer quota over the windows, preserving all totals.
            hits = (round(b*routes*WINDOWS) + w)//WINDOWS - (round(a*routes*WINDOWS) + w)//WINDOWS
            assert 2*many <= hits-ones <= rows*many
            if lo not in pools:
                pools[lo] = rng.sample(range(lo, hi), min(hi-lo, 2*(ones+many)))
            ids = rng.sample(pools[lo], ones+many)
            base, extra = divmod(hits-ones, many)
            window.extend((e, 1) for e in ids[:ones])
            window.extend((e, base + (j < extra)) for j, e in enumerate(ids[ones:]))
        rng.shuffle(window)
        assert len(window) == active and sum(rc for _, rc in window) == routes
        assert sum(rc == 1 for _, rc in window) == singletons
        trace.append(dict(window))
    return trace


def simulate(trace, capacity, policy):
    """Two GPU shards backed by two CPU workers. Publish swaps between windows."""
    cache = [OrderedDict.fromkeys(range(p, capacity, 2)) for p in range(2)]
    score, last = [0] * 512, [-4] * 512
    hits = uploads = 0
    for t, window in enumerate(trace):
        misses = []
        for e, rc in window.items():
            gpu = cache[e % 2]
            if e in gpu:
                hits += rc
                gpu.move_to_end(e)
            else:
                misses.append(e)
        if policy == "static":
            continue
        if policy == "lru":
            for e in misses:
                gpu = cache[e % 2]
                gpu.popitem(last=False)
                gpu[e] = None
            uploads += len(misses)
            continue

        assert policy == "two-hit"
        # Scale the half-decay scores by 2^t to compare them exactly.
        score = [v + (window.get(i, 0) << t) for i, v in enumerate(score)]
        candidates = [e for e in misses if eligible(window[e], 1 + (t-last[e] < 4))]
        for e in window:
            last[e] = t
        changes = 0
        for e in sorted(candidates, key=score.__getitem__, reverse=True):
            gpu = cache[e % 2]
            victim = min(gpu, key=score.__getitem__)
            if score[e] > score[victim]:
                del gpu[victim]
                gpu[e] = None
                changes += 1
                if changes == 8:
                    break
        assert changes <= min(8, len(candidates))
        uploads += changes
    assert all(len(shard) == capacity//2 for shard in cache)
    return hits, uploads


def check_residency():
    data = json.loads(OOS.read_text(), parse_float=Q)
    by_c = data["track63b_cross_prompt_residency_and_rescues"]["by_C"]
    live = data["cuda_track62_audit_and_track63_65_silicon_summaries"]["track63_cuda_live_speculative_2x3090"]
    targets = {c: by_c[str(c)]["oos_u_p5pf_to_hodec"]["hit_rate"] for c in (50, 128, 192)}
    assert [round(t*1000) for t in targets.values()] == [254, 501, 620]
    # Use the OOS PCIe service budgets per copy. Backend pairings are scenarios.
    timing = by_c["50"]["rescue_b3_k16_u_hodec"]
    costs = {name: timing[key]*1000/timing["actual_swaps_48L"] for name, key in
             (("2xCUDA/2xCPU", "pcie4_ms_async"), ("2xROCm/2xCPU", "pcie3_ms_async"))}
    rng = Random(SEED + 2)
    wins = Counter()
    exposures = (Q(1), Q(1, 2), Q(1, 4))
    value = 100 - 25  # Illustrative serial work saved per GPU hit, in microseconds.
    print("Synthetic hit % / uploads per window near 55% tail: static, LRU, two-hit")
    for rows, pct in product((8, 16), (50, 55, 60)):
        active = round(live[f"iq1s_ho_f{rows-1}"]["mean_U"])
        trace = make_trace(rng, rows, active, Q(pct, 100), targets)
        total = rows * 10 * len(trace)
        for c, target in targets.items():
            stats = [simulate(trace, c, p) for p in ("static", "lru", "two-hit")]
            (base, zero), (early, lru), (late, filtered) = stats
            assert base == round(total*target) and zero == 0
            assert 0 < filtered <= 8 * len(trace) and filtered < lru
            if pct == 55:
                print(f"  f{rows-1} C={c:3}", *(f"{100*h/total:5.1f}/{m/len(trace):4.1f}"
                                                for h, m in stats))
                if c == 50:
                    lo = Q((early-late)*value, lru-filtered)
                    hi = Q((late-base)*value, filtered)
                    assert 0 < lo < hi
                    print(f"    two-hit wins at exposed copy cost ({float(lo):.2f}, {float(hi):.2f}) us")
            for name, exposure in product(costs, exposures):
                cost = exposure * costs[name]
                gains = [(h-base)*value - m*cost for h, m in stats]
                better = gains[2] > max(gains[:2])
                assert better == ((late-base)*value > filtered*cost and
                                  (lru-filtered)*cost > (early-late)*value)
                wins[name, exposure] += better
    for name, cost in costs.items():
        print(f"  {name}, {float(cost):.2f} us/copy: wins at 100/50/25% exposed",
              *(f"{wins[name, e]}/18" for e in exposures))


if __name__ == "__main__":
    check_cliques()
    check_rows()
    check_waves()
    check_cold()
    check_residency()
