"""Deterministic CPU verification of Batch 16, GQA Tracks 47–49. Python 3.10+.

Small active-coordinate fixtures embed in the stated head widths by zero padding.
Track 47 uses integer dot products in units of ln(2), so even the softmax mass
audit is exact. Repeated keys share arithmetic, but every token ID participates
in the dense oracle. Track 48 compares quadratic radicals exactly. Displays
and numerical entropy, RoPE and secant replays use binary64. GPU times use
rational roofline models for one sublayer with the decimal rates from Track 49.
"""

import heapq
import math
import random
from collections import Counter, deque
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product


LENGTHS = (4096, 16384, 65536, 262144)
HEADS = 12
FANOUT = 16


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def ceil_root(n):
    r = math.isqrt(n)
    return r + (r*r < n)


@dataclass(frozen=True)
class Box:
    lo: tuple
    hi: tuple
    norm2: int

    def support(self, q):
        return sum(v*(hi if v >= 0 else lo)
                   for v, lo, hi in zip(q, self.lo, self.hi, strict=True))


class BoxTree:
    """Chronological panels followed by 16-way reductions. Count all tested boxes."""

    def __init__(self, points, ids, panel):
        self.points, self.ids, self.panel = points, ids, panel
        boxes = []
        for start in range(0, len(ids), panel):
            keys = [points[j] for j in sorted(set(ids[start:start+panel]))]
            columns = list(zip(*keys))
            boxes.append(Box(tuple(map(min, columns)), tuple(map(max, columns)),
                             max(dot(key, key) for key in keys)))
        self.levels = [boxes]
        while len(boxes) > 1:
            parents = []
            for start in range(0, len(boxes), FANOUT):
                children = boxes[start:start+FANOUT]
                parents.append(Box(tuple(map(min, zip(*(b.lo for b in children)))),
                                   tuple(map(max, zip(*(b.hi for b in children)))),
                                   max(b.norm2 for b in children)))
            boxes = parents
            self.levels.append(boxes)

    def span(self, level, j):
        width = self.panel * FANOUT**level
        return j*width, min((j+1)*width, len(self.ids))

    def children(self, level, j):
        return range(j*FANOUT, min((j+1)*FANOUT, len(self.levels[level-1])))


def sibling_cones(queries, count):
    dist = [[sum((x-y)**2 for x, y in zip(q, v, strict=True)) for v in queries]
            for q in queries]
    centers = [0]
    while len(centers) < count:
        nearest = [min(row[c] for c in centers) for row in dist]
        if max(nearest) == 0:
            break
        centers.append(max(range(len(queries)), key=nearest.__getitem__))
    owner = [min(centers, key=row.__getitem__) for row in dist]
    return [(queries[c], max(dist[h][c] for h in range(HEADS) if owner[h] == c),
             tuple(h for h in range(HEADS) if owner[h] == c)) for c in centers]


def main_search(tree, queries, cone_count, tau):
    cones = sibling_cones(queries, cone_count)
    best = [None]*HEADS
    heap, kept, omitted = [], [], []
    reads = expanded = 0
    # Allocate a uniform per-token share of the row's omitted-mass budget.
    # With D=2 and epsilon=1/1000, 1999*N*2^cap <= 2^best suffices.
    mass_gap = (1999*len(tree.ids)-1).bit_length()
    required_gap = max(tau+1, mass_gap)

    def push(level, j):
        nonlocal reads
        box = tree.levels[level][j]
        caps = [0]*HEADS
        for q, dist2, heads in cones:
            upper = box.support(q) + ceil_root(dist2*box.norm2)
            for h in heads:
                caps[h] = upper
        heapq.heappush(heap, (-max(caps), level, j, caps))
        reads += 1

    push(len(tree.levels)-1, 0)
    while heap:
        _, level, j, caps = heapq.heappop(heap)
        start, end = tree.span(level, j)
        if best[0] is not None and all(b-u >= required_gap for u, b in zip(caps, best)):
            omitted.append((start, end, caps))
            continue
        expanded += 1
        if level:
            for child in tree.children(level, j):
                push(level-1, child)
        else:
            kept.append((start, end))
            keys = [tree.points[i] for i in set(tree.ids[start:end])]
            for h, q in enumerate(queries):
                peak = max(dot(q, key) for key in keys)
                best[h] = peak if best[h] is None else max(best[h], peak)

    # Check the frontier is an exact partition before using its mass as a budget.
    pos = 0
    for start, end in sorted(kept + [(i, j) for i, j, _ in omitted]):
        assert start == pos < end
        pos = end
    assert pos == len(tree.ids)
    counts = Counter(tree.ids)
    retained = Counter()
    for i, j in kept:
        retained.update(tree.ids[i:j])
    omitted_keys = [(set(tree.ids[i:j]), caps) for i, j, caps in omitted]
    union = 0
    false_negatives = 0
    worst = F(0)
    values = [i % 3 - 1 for i in range(len(tree.points))]
    for h, q in enumerate(queries):
        scores = [dot(q, key) for key in tree.points]
        assert all(max(scores[i] for i in keys) <= caps[h] for keys, caps in omitted_keys)
        peak = max(scores[i] for i in counts)
        assert best[h] == peak
        flags = bytes(int(s >= best[h]-tau) for s in scores).ljust(256, b'\0')
        oracle = tree.ids.translate(bytes(int(s >= peak-tau) for s in scores).ljust(256, b'\0'))
        found = bytearray(len(oracle))
        for i, j in kept:
            found[i:j] = tree.ids[i:j].translate(flags)
        false_negatives += oracle.count(1) - found.count(1)
        assert found == oracle
        union |= int.from_bytes(found, 'little')

        shift = min(scores[i] for i in counts)
        weights = [1 << (s-shift) if s >= shift else 0 for s in scores]
        z = sum(counts[i]*weights[i] for i in counts)
        lower = sum(retained[i]*weights[i] for i in retained)
        upper = sum((j-i) << (caps[h]-shift) for i, j, caps in omitted)
        assert 0 <= z-lower <= upper
        dense = F(sum(c*weights[i]*values[i] for i, c in counts.items()), z)
        approx = F(sum(c*weights[i]*values[i] for i, c in retained.items()), lower)
        bound = F(2*upper, lower+upper)
        assert abs(dense-approx) <= bound <= F(1, 1000)
        worst = max(worst, bound)
    return reads, expanded, sum(retained.values()), union.bit_count(), false_negatives, worst


def main_discovery():
    qs = [(4, h % 3-1, h//3 % 2, h//6) for h in range(HEADS)]
    background = [(0, -1, 1, 0), (0, 1, -1, 1), (0, 0, 1, -1), (0, 0, 0, 0)]
    points = background + [(15, -1, 1, 0), (15, 1, 0, -1), (15, 0, -1, 1), (18, 0, 0, 0)]
    print("  Main keys, 12 siblings | tokens scored (cluster / needle / diffuse)")
    print("        N      cluster     needle    diffuse     pruned   false negatives   max mass-error cap")
    for n, reads, expanded in zip(LENGTHS, (21, 33, 37, 49), (3, 3, 4, 4)):
        data = bytes(range(4))*(n//4)
        results = []
        for kind in ("cluster", "needle", "diffuse"):
            ids = bytearray(data)
            start = n//2
            if kind == "cluster":
                ids[start:start+48] = bytes((4, 5, 6))*16
            if kind == "needle":
                ids[start+19] = 7
            tree = BoxTree(points, bytes(ids), 64)
            result = main_search(tree, qs, 1, 2)
            split = main_search(tree, qs, 4, 2)
            assert split[:5] == result[:5] and split[5] <= result[5]
            assert result[4] == 0
            if kind == "diffuse":
                nodes = sum(map(len, tree.levels))
                assert result[:4] == (nodes, nodes, n, n) and result[5] == 0
            else:
                assert result[:4] == (reads, expanded, 64, 48 if kind == "cluster" else 1)
                assert 0 < result[5] < F(1, 1000)
            results.append(result)
        c, s, d = results
        print(f"  {n:7,} {c[2]:12,} {s[2]:10,} {d[2]:10,} "
              f"{100*(n-c[2])/n:10.4f}% {sum(r[4] for r in results):8} "
              f"{float(max(r[5] for r in results)):20.3g}")
    # Endpoint values attain the mass-dominance bound with a tight frontier.
    z, mass, diameter = 11, 7, 3
    assert F(z*0 + mass*diameter, z+mass) == diameter*F(mass, z+mass)
    # The second panel has no maxima, yet losing its mass would exceed tolerance.
    ids = bytes([0])*64 + bytes([1])*64
    tree = BoxTree([(9,), (0,)], ids, 64)
    assert main_search(tree, [(1,)]*HEADS, 1, 0)[2:4] == (128, 64)
    assert F(1, 2**9+1) > F(1, 1000)
    # Even if its mass is negligible, a panel exactly on the inclusive cutoff survives.
    tree = BoxTree([(30,), (0,)], ids, 64)
    assert main_search(tree, [(1,)]*HEADS, 1, 30)[2:4] == (128, 128)

    n = 16384
    points = [(0, 0, 0, 0, 100)] + [
        tuple(100*int(d == h) for d in range(4)) + (100,) for h in range(4)]
    ids = bytearray(n)
    for h in range(4):
        ids[1009+4000*h] = h+1
    qs = [tuple(16*int(d == h//3) + (h%3-1)*int(d == (h//3+1)%4)
                for d in range(4)) + (0,) for h in range(HEADS)]
    tree = BoxTree(points, bytes(ids), 64)
    one, four = [main_search(tree, qs, c, 32) for c in (1, 4)]
    assert one[2:5] == (n, 4, 0) and four[:5] == (81, 9, 256, 4, 0)
    print(f"  Divergent heads, 16K | 1 cone {one[2]:,} scored | 4 cones {four[2]} scored, "
          f"{four[0]} reads | same 4 heavy IDs")


INDEX_QUERIES = ((12, 1, 0, -1), (10, -1, 1, 0), (14, 0, -1, 1), (13, 1, -1, 1))


def quartet_search(tree, queries):
    # The native positive score scale preserves the ordering of these integer dots.
    def score(key):
        return sum(max(0, dot(q, key)) for q in queries)

    scores = {}
    heap, winners = [], []
    reads = expanded = scored = 0

    def push(level, j):
        nonlocal reads
        box = tree.levels[level][j]
        cap = sum(max(0, box.support(q)) for q in queries)
        start, _ = tree.span(level, j)
        heapq.heappush(heap, (-cap, start, level, j))
        reads += 1

    push(len(tree.levels)-1, 0)
    while heap:
        neg_cap, start, level, j = heapq.heappop(heap)
        if len(winners) == 512 and (-neg_cap, -start) <= winners[0]:
            break
        expanded += 1
        if level:
            for child in tree.children(level, j):
                push(level-1, child)
        else:
            _, end = tree.span(level, j)
            for i in range(start, end):
                key = tree.ids[i]
                if key not in scores:
                    scores[key] = score(tree.points[key])
                item = (scores[key], -i)
                if len(winners) < 512:
                    heapq.heappush(winners, item)
                else:
                    heapq.heappushpop(winners, item)
            scored += end-start

    dense = [score(key) for key in tree.points]
    ranked = sorted(range(len(tree.ids)), key=lambda i: -dense[tree.ids[i]])[:512]
    assert [-i for _, i in sorted(winners, reverse=True)] == ranked
    return reads, expanded, scored


def quartet_checks():
    print("  Base-16 QSA top-512 | descriptors read / exact quartet pools scored")
    print("        N         cluster          needle         diffuse     box bytes")
    for n, cluster_reads in zip(LENGTHS, (37, 49, 53, 65)):
        pools = n//4
        rng = random.Random(47000+pools)
        keys = [tuple(rng.randrange(-6, 7) for _ in range(4)) for _ in range(128)]
        keys += [(75, -1, 0, 3), (76, 1, 2, -3)]
        data = bytes(rng.randrange(128) for _ in range(pools))
        rows = []
        for kind in ("cluster", "needle", "diffuse"):
            ids = bytearray(data)
            points, qs = keys, INDEX_QUERIES
            if kind == "cluster":
                ids[pools//2:pools//2+512] = bytes((128, 129))*256
            elif kind == "needle":
                ids[pools//2+7] = 129
            else:
                # Every leaf scores zero. Every mixed box has a positive cap.
                points = [(1, -1), (-1, 1)]
                qs = [(a, a) for a in (1, 2, 3, 4)]
                ids = bytes((0, 1))*(pools//2)
            tree = BoxTree(points, bytes(ids), FANOUT)
            nodes = sum(map(len, tree.levels))
            reads, expanded, scored = quartet_search(tree, qs)
            if kind == "cluster":
                assert (reads, scored) == (cluster_reads, 512)
            elif kind == "needle":
                assert reads > cluster_reads and 512 < scored <= pools
            else:
                assert (reads, expanded, scored) == (nodes, nodes, pools)
            rows.append((reads, scored))
        box_bytes = 2*128*4*nodes
        cells = [f"{a:,}/{s:,}" for a, s in rows]
        print(f"  {n:7,} {cells[0]:>15} {cells[1]:>15} {cells[2]:>15} {box_bytes:13,}")
    pool_bytes = 128*4
    work = 2*4*128
    reads, scored = rows[0]
    base_f, tree_f = work*pools, work*(reads+scored)
    base_b, tree_b = pool_bytes*pools, pool_bytes*(2*reads+scored)
    kv = n*2*2*256*2
    assert (base_f, tree_f, base_b, tree_b, box_bytes) == (
        67108864, 590848, 33554432, 328704, 4473856)
    print(f"  262K cluster | {base_f:,} → {tree_f:,} FLOPs ({base_f/tree_f:.1f}×) | "
          f"{base_b:,} → {tree_b:,} bytes ({base_b/tree_b:.1f}×)")
    print(f"  Packed boxes | {100*box_bytes/base_b:.3f}% pool / {100*box_bytes/kv:.3f}% KV overhead")


def group_tests():
    cols = [frozenset(5*t+(a*t+b) % 5 for t in range(3)) for a, b in product(range(5), repeat=2)]
    rows = [[j for j, col in enumerate(cols) if i in col] for i in range(15)]
    assert min(map(len, cols)) == 3 and max(len(x & y) for x, y in combinations(cols, 2)) == 1
    cases = 0
    for size in range(3):
        for spikes in combinations(range(25), size):
            x = [100 if j in spikes else 1 for j in range(25)]
            positive = {i for i, row in enumerate(rows) if sum(x[j] for j in row) >= 100}
            assert tuple(j for j, col in enumerate(cols) if col <= positive) == spikes
            cases += size == 2
    assert cases == 300
    a, b = (9, 0, 0, 0), (0, 9, 0, 0)
    assert a.index(max(a)) != b.index(max(b))
    assert (sum(a[:2]), sum(a[2:])) == (sum(b[:2]), sum(b[2:]))
    assert max(0, 1-1) == 0 < max(0, 1)+max(0, -1)
    print(f"  15×25 2-disjunct tests | all {cases} spike pairs recovered | "
          "bucket swap hides ID, ReLU pooling cancels +1 and −1")


@dataclass(frozen=True)
class RootDifference:
    """base - sqrt(radicand). Compare by squaring only nonnegative quantities."""
    base: F
    radicand: F = F(0)

    def compare(self, other):
        d = other.base-self.base
        if d < 0:
            return -other.compare(self)
        if d == 0:
            delta = other.radicand-self.radicand
        else:
            # Compare sqrt(other.radicand) to d + sqrt(self.radicand).
            rem = other.radicand-self.radicand-d*d
            if rem < 0:
                return -1
            delta = rem*rem-4*d*d*self.radicand
        return (delta > 0) - (delta < 0)

    def __lt__(self, other):
        return self.compare(other) < 0

    def display(self):
        return float(self.base) - math.sqrt(self.radicand)


def edge_tail(a, b, k, z):
    """Tail on the edge [U_a,U_b] with squared root sum z, a <= z <= b."""
    if a == b:
        return RootDifference(F(max(0, a-k), a))
    # With y the smaller of the two probabilities, the larger is (1-(b-a)y)/a.
    tail_head = F(max(0, a-k), a)
    factor = max(0, b-max(a, k)) - (b-a)*tail_head
    t = F(a*(b-z), b-a)
    return RootDifference(tail_head + factor*(z+t)/b**2, (2*factor/b**2)**2*z*t)


def phase_checks():
    n, k = 16, 4
    budgets = (2, 4, 8, 12, 16)
    exact_upper = (RootDifference(F(17, 98), F(60, 2401)),
                   RootDifference(F(11, 45), F(8, 405)),
                   *(RootDifference(p) for p in (F(1, 2), F(2, 3), F(3, 4))))
    print("  N=16, k=4   S²     lower tail     upper tail     S²/(4k)")
    for z, expected in zip(budgets, exact_upper):
        upper = max(edge_tail(a, b, k, min(z, b)) for a in range(1, z+1)
                    for b in range(a, n+1))
        # On exact-entropy edges the minimum also includes the uniform-head/tail witness.
        lower = min(edge_tail(a, b, k, z) for a in range(1, z+1) for b in range(z, n+1))
        left, right = z*(n-k), k*(n-z)
        floor = (RootDifference(F(left+right, n*n), F(4*left*right, n**4))
                 if z > k else RootDifference(F(0)))
        assert lower.compare(floor) == upper.compare(expected) == 0
        assert upper.compare(RootDifference(F(z, 4*k))) <= 0
        print(f"              {z:2} {lower.display():14.6g} {upper.display():14.6g} "
              f"{z/(4*k):12.4g}")

    # Integer root coordinates give p_i = x_i²/sum(x²); normalization cancels.
    rows = 0
    for x in combinations_with_replacement(range(6), 6):
        if not any(x):
            continue
        for k in range(1, len(x)):
            assert 4*k*sum(t*t for t in x[:-k]) <= sum(x)**2
        rows += 1
    for k in range(1, 17):
        assert max(F(m-k, m*m) for m in range(k+1, 2*k+8)) == F(1, 4*k)
        uniform_tail = F(2*k-k, 2*k)
        assert uniform_tail == F(2*k, 4*k)
    # Integer counts give 24 H = log(24^24 / prod(x_i^x_i)).
    count = 0
    for x in combinations_with_replacement(range(25), 6):
        if sum(x) != 24:
            continue
        denominator = math.prod(t**t for t in x)
        for k in range(1, len(x)):
            assert denominator*(k+1)**sum(x[:-k]) <= 24**24
        count += 1
    assert (rows, count) == (461, 532)
    print(f"  Rényi sharp at U_(2k) | {rows} integer-root rows | "
          f"Shannon T_k ≤ H/ln(k+1) on {count} ordered rows")

    # Two peaks plus N^-2 uniform tail dust. H <= 3 ln 2 for N=2^m:
    # binary mixing entropy <= ln 2, head entropy <= ln 2, dust adds <= m*2^-2m ln 2.
    for m in (4, 16, 64, 256):
        n = 2**m
        dust = F(1, n*n)
        peak, low = (1-dust)/2, dust/(n-2)
        assert 2*peak+(n-2)*low == 1 and 1-peak >= F(1, 2)
        assert m*dust <= 1
        entropy = -2*float(peak)*math.log(peak) - float(dust)*math.log(low)
        assert entropy/math.log(n) <= 3/m
    print("  Shannon counterfamily N=2^m | T_1 ≥ 1/2 while H/ln N ≤ 3/m → 0")


def hard_phase():
    for n in (64, 75, 1024, 16384):
        k = math.isqrt(n)
        groups = n//k
        gamma = F(1, n*n)
        low, high = gamma/n, (1-gamma)/k+gamma/n
        assert low > 0 and k*high+(n-k)*low == 1
        omitted = 1-(k//4)*high
        assert omitted >= F(3, 4) and 1-k*high < gamma
        entropy = -float(k*high)*math.log(high) - float((n-k)*low)*math.log(low)
        mixing = -float(gamma)*math.log(gamma)-float(1-gamma)*math.log1p(-float(gamma))
        assert math.log(k) <= entropy <= math.log(k)+mixing+float(gamma)*math.log(n)
        # On group-constant inputs with zero leftover entries the induced map
        # is (1-gamma)I + k*low*11ᵀ. It has full group rank; a lower-rank map
        # kills some unit input here, on which the output norm is >= 1-2*gamma.
        assert 1-gamma-groups*k*low >= 1-2*gamma > 0
        if k == 8:
            # Directly multiply the positive token matrix by g-1 independent contrasts.
            for group in range(1, groups):
                value = [int(j//k == 0)-int(j//k == group) for j in range(n)]
                for g in range(groups):
                    numerator = sum((high if j//k == g else low)*v for j, v in enumerate(value))
                    assert numerator == (1-gamma)*value[g*k]
            # The remaining all-ones group direction also has a positive eigenvalue.
            assert k*high+(groups-1)*k*low == 1-gamma+groups*k*low > 0
    print("  floor(√N) peaks | top k/4 omits ≥ 3/4 | rank < floor(N/k) "
          "incurs ℓ∞ output error ≥ 1−2/N²")


def wavelets(values):
    """Integer child sums and centered first moments. A detail is diff/sqrt(2h)."""
    sums, moments = values, [0]*len(values)
    h, alpert = 1, 0
    bands = []
    while len(sums) > 1:
        details, parents, slopes = [], [], []
        for i in range(0, len(sums), 2):
            a, b = sums[i:i+2]
            c, d = moments[i:i+2]
            details.append(a-b)
            if h >= 2:
                # The child affine projections are one parent affine function
                # iff their slopes agree AND their means have the right offset.
                alpert += c != d or (h*h-1)*(b-a) != 6*h*c
            parents.append(a+b)
            slopes.append(c+d+h*(b-a))
        bands.append(details)
        sums, moments, h = parents, slopes, 2*h
    return sums[0], bands, alpert


def wave_pair(x, y):
    rx, bx, _ = x
    ry, by, _ = y
    # Multiply by N to avoid sqrt(length) in the orthonormal basis.
    return rx*ry + sum(len(a)*dot(a, b) for a, b in zip(bx, by, strict=True))


def wavelet_checks():
    print("  Dyadic streams    N  jumps    Haar step / affine     Alpert affine blocks")
    for n in (4096, 16384, 65536):
        for m in (8, 32, 128):
            step = [1+(j-1)//(n//m) for j in range(n)]
            values, y = [], 0
            for s in step:
                y += 1+s
                values.append(y+s)
            a, b = wavelets(step), wavelets(values)
            assert wave_pair(a, a) == n*dot(step, step)
            assert wave_pair(a, b) == n*dot(step, values)
            haar = sum(sum(v != 0 for v in band) for band in a[1])
            counts = [min(m, len(band)) for band in a[1]]
            assert haar == sum(counts) and b[2] == sum(counts[1:])
            assert all(all(band) for band in b[1])
            if m == 32:
                print(f"  {n:19,} {m:6} {haar:12,} / {n-1:<9,} {b[2]:15,}")
    n = 4096
    ramp = wavelets([3*j-7 for j in range(n)])
    for s, band in enumerate(ramp[1]):
        assert set(band) == {-3*(2**s)**2}
    assert ramp[2] == 0
    rng = random.Random(48)
    noise = [rng.randrange(-2**30, 2**30) for _ in range(n)]
    # A seeded draw of independent integer noise and an independent weight channel.
    weights = [rng.randrange(1, 1025) for _ in range(n)]
    v, p = wavelets(noise), wavelets(weights)
    assert sum(sum(x != 0 for x in band) for band in v[1]) == n-1
    assert wave_pair(v, v) == n*dot(noise, noise)
    assert wave_pair(p, v) == n*dot(weights, noise)
    print(f"  Single ramp | {n-1:,} Haar, 0 Alpert | white noise | {n-1:,} nonzero "
          "details, exact Parseval energy and attention pairing")


def frozen_gate():
    """Two frozen blocks and a new explicit token. All weights are powers of two."""
    old, drift, new = (1, 0), (0, 1), (1, 1)
    explicit = (((3, 2), -1), ((4, -1), 1))
    blocks = ((((1, -1), (3, 1)), (0, -1)),
              (((-1, 2), (1, 0)), (1, 0)))
    mass = sum(F(2)**dot(new, key) for key, _ in explicit)
    value = sum(v*F(2)**dot(new, key) for key, v in explicit)
    z, numerator, floor = mass, value, mass
    residuals = []
    for keys, vs in blocks:
        center = tuple(F(sum(col), len(keys)) for col in zip(*keys))
        offsets = [tuple(x-m for x, m in zip(key, center)) for key in keys]
        radius = sum(max(abs(dot(q, x)) for x in offsets) for q in (old, drift))
        assert max(abs(dot(new, x)) for x in offsets) <= radius
        anchor = dot(new, center)
        assert anchor.denominator == radius.denominator == 1
        w = len(keys)*F(2)**int(anchor)
        factor = F(2)**int(radius)
        mass += w
        value += w*F(sum(vs), len(vs))
        floor += w/factor
        residuals.append((w*(factor-1), vs))
        for key, v in zip(keys, vs):
            weight = F(2)**dot(new, key)
            z += weight
            numerator += weight*v
    estimate = value/mass
    cap = sum(w*max(abs(v-estimate) for v in vs) for w, vs in residuals)/floor
    error = abs(numerator/z-estimate)
    assert 0 < floor <= z and 0 < error <= cap
    return error, cap


def drift_checks():
    def guard_squared(x, y):
        return min(x*x+y*y, (abs(x)+F(abs(y), 2))**2)

    g, a, b = (guard_squared(*xy) for xy in ((3, 4), (3, 1), (0, 3)))
    assert (g, a, b) == (25, 10, F(9, 4))
    assert (5-F(3, 2))**2 > a  # both sides of 5-3/2 > sqrt(10) are positive
    for x, y in product(range(-6, 7), repeat=2):
        assert max(abs(x), F(abs(y), 2))**2 <= guard_squared(x, y)
    # A nonzero old radius transported on centered keys, in units of ln(2).
    keys = ((3, 1), (-3, -1), (1, -2), (-1, 2))
    def radius(q):
        return max(abs(dot(q, key)) for key in keys)

    for old, drift in product(((1, 0), (0, 1), (1, 2)), repeat=2):
        new = tuple(a+b for a, b in zip(old, drift))
        assert radius(new) <= radius(old)+radius(drift)
    print("  guard_failure | G(3,4) = 5 > √10 + 3/2 = G(3,1) + G(0,3)")
    error, cap = frozen_gate()
    assert (error, cap) == (F(15, 122), F(30, 43))
    print(f"  Two frozen blocks + new explicit token | exact output error {error} ≤ {cap}")
    print("  Frozen frontier          drift     dense error       bound     gate")
    for label, angle, passed in (("fast, one step", 1., False), ("slow, one step", .0001, True),
                                 ("MTP, identical", 0., True), ("MTP, changed", .02, True)):
        c, s = math.cos(angle), math.sin(angle)
        drift = math.hypot(c-1, s)
        assert math.isclose(drift, 2*abs(math.sin(angle/2)), abs_tol=1e-15)
        # Rescore the old explicit key and the newly visible key. The 32 tail
        # keys have center (3,0), signed values ±1 and new centered radius |s|.
        explicit = math.exp(5*c)+math.exp(4*c)
        weight = 32*math.exp(3*c)
        plus, minus = 16*math.exp(3*c+s), 16*math.exp(3*c-s)
        error = abs(plus-minus)/(explicit+plus+minus)
        floor = explicit+weight*math.exp(-abs(s))
        cap = weight*math.expm1(abs(s))/floor
        assert floor > 0 and error <= cap+1e-15
        assert (cap <= .05) == passed
        if angle == 1:
            assert drift > .95 and error > .62
        print(f"  {label:21} {drift:9.6f} {error:15.7f} {cap:11.7f} "
              f"{'accept' if passed else 'reject':>8}")
    # Rational orthogonal rotary pairs at a common position, plus a NoPE coordinate.
    def rotate(q):
        x, y, z = q
        return (F(3*x-4*y, 5), F(4*x+3*y, 5), z)

    qs = [(h % 3-1, h//3-1, h % 2) for h in range(HEADS)]
    for p, q in combinations_with_replacement(qs, 2):
        content = sum((x-y)**2 for x, y in zip(p, q))
        actual = sum((x-y)**2 for x, y in zip(rotate(p), rotate(q)))
        assert actual == content
    print("  Same-position parallel MTP | 12 siblings, exact squared distance preserved, "
          "zero positional drift")


def binary_round(x, precision, min_quantum_exp, outward=False):
    """Exact rounding on the finite fixture's binary grid, including subnormals."""
    x = F(x)
    if x == 0:
        return x
    magnitude = abs(x)
    exponent = magnitude.numerator.bit_length()-magnitude.denominator.bit_length()
    exponent -= magnitude < F(2)**exponent
    step = F(2)**max(min_quantum_exp, exponent+1-precision)
    return step*(math.ceil(x/step) if outward else round(x/step))


def up32(x):
    return binary_round(x, 24, -149, True)


def norm_upper(x):
    # First enclose the Euclidean length on a dyadic grid, then encode upward.
    sq = dot(x, x)
    return up32(F(ceil_root(math.ceil(sq*2**80)), 2**40))


def pack(values, fmt, outward=False):
    if fmt in ("FP16", "BF16"):
        p, emin = (11, -24) if fmt == "FP16" else (8, -133)
        return tuple(binary_round(x, p, emin, outward) for x in values)
    assert fmt == "INT8"
    scale = up32(max(map(abs, values))/F(127))
    if scale == 0:
        return tuple(F(0) for _ in values)
    codes = [(math.ceil(x/scale) if outward else round(x/scale)) for x in values]
    assert all(-127 <= code <= 127 for code in codes)
    return tuple(binary_round(code*scale, 24, -149, outward) for code in codes)


@dataclass(frozen=True)
class PackedGeometry:
    mean: tuple
    center: tuple
    widths: tuple
    delta: F


def packed_geometry(points, fmt):
    cols = list(zip(*points))
    mean = tuple(sum(col, F(0))/len(col) for col in cols)
    center = pack(mean, fmt)
    widths = [max(abs(x-m) for x in col) for m, col in zip(mean, cols)]
    decoded = pack(widths, fmt, outward=True)
    error = tuple(a-b for a, b in zip(center, mean))
    delta = norm_upper(error)
    assert all(x <= y for x, y in zip(widths, decoded)) and dot(error, error) <= delta**2
    return PackedGeometry(mean, center, decoded, delta)


def quantization_census():
    rng = random.Random(4901)
    queries = tuple(product(range(-2, 3), repeat=2))
    checks = 0
    for j in range(70):
        points = [tuple(F(rng.randrange(-63, 64), den) for den in (37, 91))
                  for _ in range(2+j % 4)]
        if j == 0:
            points = [(F(0), F(0))]*2
        for fmt in ("FP16", "BF16", "INT8"):
            geom = packed_geometry(points, fmt)
            for q in queries:
                anchor, decoded = dot(q, geom.mean), dot(q, geom.center)
                eta2 = dot(q, q)*geom.delta**2
                rho = dot(tuple(map(abs, q)), geom.widths)
                assert (anchor-decoded)**2 <= eta2
                scores = [dot(q, key) for key in points]
                assert sum(scores) == len(points)*anchor
                assert max(abs(z-anchor) for z in scores) <= rho
                excess = max(F(0), max(abs(z-decoded) for z in scores)-rho)
                assert excess**2 <= eta2
                checks += 1
    assert checks == 5250
    print(f"  {checks:,} rational outward-quantization checks | "
          "70 blocks × 25 queries × FP16/BF16/INT8")


def record_checks():
    rank, d, dv = 16, 256, 256
    def fp32(k):
        return 4*(d+2*dv+2*k+5)
    sizes = (fp32(8), fp32(rank), 2*(d+2*dv+2*rank)+8+8+4,
             48+d+2*dv+rank, 48+rank+2*dv+rank)
    assert sizes == (3156, 3220, 1620, 832, 592)
    nodes = 2*(2*(LENGTHS[-1]//64)-1)
    mib = 2**20
    expected = ((20, 15, 1328, 1993), (20, 15, 1302, 1953), (40, 30, 2589, 3883),
                (78, 59, 5041, 7561), (110, 83, 7084, 10627))
    print("  Packed record      bytes     gain   LDS64K  SMEM48K    L2 4MiB / 6MiB   IC 96MiB")
    for label, size, caps in zip(("FP32 k=8", "FP32 k=16", "FP16/BF16", "Full INT8",
                                  "Projected INT8"), sizes, expected):
        counts = [budget//size for budget in (65536, 49152, 4*mib, 6*mib, 96*mib)]
        assert tuple(counts[:4]) == caps
        assert counts[4]*size <= 96*mib < (counts[4]+1)*size
        gain = (fp32(8) if label == "FP32 k=8" else fp32(rank))/size
        print(f"  {label:16} {size:5,} B {gain:7.2f}× {counts[0]:7} {counts[1]:8} "
              f"{counts[2]:10,} / {counts[3]:<7,} {counts[4]:9,}")
    full, proj = (nodes*s for s in sizes[-2:])
    assert (nodes, full, proj) == (16382, 13629824, 9698144)
    assert proj < full <= 96*mib < 12*proj and 6*mib < full
    print(f"  262K, two owners | {nodes:,} records | full {full/mib:.3f} MiB, "
          f"projected {proj/mib:.3f} MiB | either layer fits XTX 96 MiB Infinity Cache")


def compact_replay(projected):
    # Eight periodic keys and two varying value coordinates embed in width 256.
    # The first key axis is in the rank-16 frame and the second in its complement.
    keys = [(F(x, 1000), F(y, 1000)) for x, y in
            ((66, -3), (71, 2), (69, 4), (78, 2), (73, -4), (75, -1), (64, 3), (82, -2))]
    values = [(F(x, 1000), F(y, 1000)) for x, y in
              ((-25, 8), (21, -7), (-15, 9), (4, 23), (11, -5), (20, 6), (5, 7), (-2, -16))]
    queries = [(F(5+h % 3, 8), F(h//3-2, 8)) for h in range(HEADS)]
    n = 1024
    ids = tuple(range(8))*(n//8)
    summaries = {}

    def summarize(block):
        ks, vs = [keys[i] for i in block], [values[i] for i in block]
        key, val = (packed_geometry(points, "INT8") for points in (ks, vs))
        # Store the projected-only centroid at its own signed-array scale.
        projected_center, = pack(key.mean[:1], "INT8")
        dp = up32(abs(projected_center-key.mean[0]))
        dc = max(abs(x-y) for x, y in zip(val.mean, val.center))
        dc = up32(dc)
        assert max(map(abs, val.center)) <= F(26, 1000)
        span = .052  # all decoded value coordinates lie in [-.026, .026]
        result = []
        for q in queries:
            if projected:
                z = q[0]*projected_center
                eta = abs(q[0])*dp+abs(q[1])*up32(abs(key.mean[1]))
            else:
                z, eta = dot(q, key.center), norm_upper(q)*key.delta
            rho = dot(tuple(map(abs, q)), key.widths)
            assert abs(z-dot(q, key.mean)) <= eta
            nkeys = len(block)
            lower = nkeys*math.exp(z-eta)
            anchor_hi = nkeys*math.exp(z+eta)
            upper = anchor_hi*math.cosh(rho)
            mid = (lower+upper)/2
            weights = [math.exp(dot(q, k)) for k in ks]
            mass = math.fsum(weights)
            assert lower-1e-12*nkeys <= mass <= upper+1e-12*nkeys
            budgets = []
            for t, (center, width) in enumerate(zip(val.center, val.widths)):
                residual = anchor_hi*float(width)*math.sinh(rho) + float(dc)*upper
                actual = math.fsum(w*float(v[t]-center) for w, v in zip(weights, vs))
                assert abs(actual) <= residual+1e-13*nkeys
                budgets.append((span*(upper-lower)/2+residual)/lower)
            result.append((mid, mid*float(val.center[0]), mid*float(val.center[1]), max(budgets)))
        return result

    # Equal signatures have equal normalized enclosures. Scale extensive fields
    # by the number of repeats when retrieving a completed Fenwick interval.
    nodes = [None]
    for end in range(1, n+1):
        size = end & -end
        signature = ids[end-size:end-size+min(size, 8)]
        if signature not in summaries:
            summaries[signature] = summarize(signature)
        nodes.append((size//len(signature), summaries[signature]))
    dense = [[0., 0., 0.] for _ in queries]
    peak = error = 0.
    replays = 0
    for end, i in enumerate(ids, 1):
        totals = [[0., 0., 0.] for _ in queries]
        stop, row_budget = end, 0.
        while stop:
            repeats, estimates = nodes[stop]
            for acc, (z, a, b, bound) in zip(totals, estimates):
                acc[0] += repeats*z
                acc[1] += repeats*a
                acc[2] += repeats*b
                row_budget = max(row_budget, bound)
            stop -= stop & -stop
        peak = max(peak, row_budget)
        replays += row_budget > .001-1e-10
        for q, ref, est in zip(queries, dense, totals):
            w = math.exp(dot(q, keys[i]))
            ref[0] += w
            for t, value in enumerate(values[i], 1):
                ref[t] += w*float(value)
                diff = abs(ref[t]/ref[0]-est[t]/est[0])
                assert diff <= row_budget+1e-12
                error = max(error, diff)
    assert replays == 0 and 0 < error <= peak < .001
    return replays, peak, error


def mask_checks():
    # Head h refines the path to leaf 4h+1. The reached leaf pairs are private.
    leaves = 64
    def accepts(j, h):
        level = (j+1).bit_length()-1
        width = leaves >> level
        start = (j+1-2**level)*width
        return width == 1 or not start <= 4*h+1 < start+width

    all_heads = (1 << HEADS)-1
    queue = deque([(0, all_heads)])
    visits, cuts = {}, [set() for _ in range(HEADS)]
    while queue:
        j, active = queue.popleft()
        passed = sum(1 << h for h in range(HEADS) if active & (1 << h) and accepts(j, h))
        failed = active & ~passed
        assert (passed | failed) == active and passed & failed == 0 and j not in visits
        visits[j] = active
        for h in range(HEADS):
            if passed & (1 << h):
                cuts[h].add(j)
        if failed:
            for child in (2*j+1, 2*j+2):
                assert (child-1)//2 == j
                queue.append((child, failed))

    for h in range(HEADS):
        stack, seen, accepted = [0], set(), set()
        while stack:
            j = stack.pop()
            seen.add(j)
            if accepts(j, h):
                accepted.add(j)
            else:
                stack.extend((2*j+1, 2*j+2))
        assert seen == {j for j, mask in visits.items() if mask & (1 << h)}
        assert accepted == cuts[h]
        for leaf in range(leaves-1, 2*leaves-1):
            path = [leaf]
            while path[-1]:
                path.append((path[-1]-1)//2)
            assert len(accepted.intersection(path)) == 1
    private = [mask for j, mask in visits.items() if j >= leaves-1]
    assert sorted(private) == sorted([1 << h for h in range(HEADS)]*2)
    issued = []
    for width in (12, 6, 4):
        slots = 0
        for h in range(0, HEADS, width):
            group = ((1 << width)-1) << h
            slots += width*sum(bool(mask & group) for mask in private)
        issued.append(slots)
    assert sum(mask.bit_count() for mask in private) == 24 and issued == [288, 144, 96]
    print(f"  Eytzinger BFS | {len(visits)} shared records, 12 cuts match independent DFS | "
          "24 disjoint leaf visits, 288/144/96 issued slots at widths 12/6/4")


def triangular(n):
    return n*(n+1)//2


def tile_reads(n, bq):
    """One shared KV fetch per owner through the final visibility of each query tile."""
    tiles, partial = divmod(n, bq)
    return bq*triangular(tiles) + (n if partial else 0)


@dataclass(frozen=True)
class Card:
    name: str
    arch: str
    dense_rate: F             # decimal TFLOP/s
    selected_rate: F
    scalar_rate: F
    read_bw: F                # decimal GB/s
    mixed_bw: F
    bq: int
    amd: bool

    def time(self, flops, scalar_ops, rate, byte_count, bandwidth):
        """One stage in microseconds. Sequential stages add their maxima."""
        return max(F(flops)/(rate*10**6), F(scalar_ops)/(self.scalar_rate*10**6),
                   F(byte_count)/(bandwidth*1000))


CARDS = (Card("MI50", "gfx906", F("23.51"), F("23.51"), F("11.76"), F("876.8"), F("661.5"), 16, True),
         Card("7900 XTX", "gfx1100", F(123), F("61.4"), F("61.4"), F(960), F(960), 16, True),
         Card("RTX 3090", "sm_86", F("164.1"), F("37.3"), F("37.3"), F("873.8"), F("801.7"), 32, False))


def selected(v):
    return 4*min(512, v//4) + v % 4


@dataclass(frozen=True)
class LayerTimes:
    prefill: tuple             # dense, pinned QSA, compact Fenwick, four-feature Whitney
    decode: tuple              # dense, pinned QSA, aligned warm and cold compact tree
    gain: F
    fallback: F               # strict weighted f_max for 10x, negative if infeasible
    steps: int


def roofline(n, gpu):
    stage = gpu.time
    pm, pv, ps = gpu.dense_rate, gpu.selected_rate, gpu.scalar_rate
    br, bw = gpu.read_bw, gpu.mixed_bw

    def projection(m, index=False):
        wi, wo = 2560*(12288+1024+640*index), 2560*6144
        return (stage(2*m*wi, 64*6144*m, pm, 2*wi+m*(10240+49152+2048+2560*index), bw)
                + stage(2*m*wo, 40*6144*m, pm, 2*wo+m*(49152+10240), bw))

    def dense(m, pairs, reads):
        return stage(24576*pairs, 35*24*pairs, pm, 2048*reads+49152*m, br)

    def qsa(m, pairs, pools, reads):
        return (stage(1024*pools, 0, ps, 520*pools+4*pairs+4*m, bw)
                + stage(24576*pairs, 35*24*pairs, pv, 2048*reads+4*pairs+49152*m, br))

    def query(m, visits, tail):
        # Visits count completed blocks per owner. The load is shared by 12 heads.
        return stage(24*(17978*m+3232*visits+1024*tail), 24*35*tail, ps,
                     49152*m+2*832*visits+2048*tail, br)

    leaves = n//64
    levels = leaves.bit_length()-1
    records = 2*(2*leaves-1)
    build = (stage(2*n*16640, 0, ps, 2*n*2112, bw)
             + stage(2*n*(levels+1)*4256+records*2496, 0, ps,
                     2*n*(levels+1)*4224+records*832, bw))
    # All lengths end on a power-of-two leaf boundary. Across v=1..n, the last
    # row replaces v=0 with one root visit. Each low bit is set on half the rows.
    visits = n*levels//2+1
    tail = n*63//2
    rows = range(1, n+1)
    assert visits == sum((v//64).bit_count() for v in rows)
    assert tail == sum(v % 64 for v in rows)
    pairs = sum(selected(v) for v in rows)
    pools = sum(v//4 for v in range(2052, n+1))
    identity = 2048 if gpu.amd else 0
    qsa_reads = pairs-triangular(identity)+tile_reads(identity, 16)
    incidences = n*levels//2
    whitney = (dense(n, triangular(64)*leaves, leaves*tile_reads(64, gpu.bq))
               + stage(26*incidences*(12*256+2*4*257+128+4*257), 0, ps,
                       incidences*(4*1024+24*(2*1024+2*1028)) + 2*(leaves-1)*2*4*1028, bw))
    baseline = dense(n, triangular(n), tile_reads(n, gpu.bq))
    near = build+query(n, visits, tail)
    common = projection(n)
    prefill = (common+baseline, projection(n, True)+qsa(n, pairs, pools, qsa_reads),
               common+near, common+whitney)
    gain = prefill[0]/prefill[2]
    assert 1 < gain <= baseline/near

    # Replay price is f*baseline, with f weighted by visible causal pairs.
    fallback = (prefill[0]/10-prefill[2])/baseline
    assert prefill[0] == 10*(prefill[2]+fallback*baseline)
    assert (gain > 10) == (fallback > 0)
    d = dense(1, n, n)
    root = query(1, 1, 0)
    common = projection(1)
    decode = (common+d, projection(1, True)+qsa(1, selected(n), n//4, selected(n)),
              common+root+build/n, common+root+build)
    # For an advancing prefix charge average leaf-tail and popcount, not one root per step.
    warm = query(1, F(levels, 2), F(63, 2))+build/n
    assert d > warm and decode[2] < decode[0] < decode[3]
    steps = math.floor(build/(d-warm))+1
    assert (steps-1)*(d-warm) <= build < steps*(d-warm)
    return LayerTimes(prefill, decode, gain, fallback, steps)


def roofline_checks():
    for n, b in product((31, 32, 33, *LENGTHS), (16, 32)):
        assert tile_reads(n, b) == sum(min(n, j) for j in range(b, n+b, b))
    n = LENGTHS[-1]
    assert (2048*triangular(n), 2048*tile_reads(n, 16)) == (70369012613120, 4398314946560)
    assert (selected(2051), selected(2052)) == (2051, 2048)
    suffix = n//10
    weighted = F(triangular(n)-triangular(n-suffix), triangular(n))
    assert weighted == F(suffix*(2*n-suffix+1), n*(n+1)) and F(18, 100) < weighted < F(19, 100)
    assert 1/(F(1, 100)+F(1, 10)) == F(100, 11)

    steps = ((42, 53, 64, 74), (32, 40, 48, 56), (35, 43, 52, 61))
    gain16, gain262 = (285, 240, 217), (310, 255, 227)
    basis_points = (699, 627, 577)
    # Independent published four-significant-digit rows, prefill ms then decode µs.
    reference = (
        ("26.13 29.57 18.30 19.52   160.4 161.4 150.9 543.5",
         "209.7 167.9 73.66 80.61   189.1 163.8 151.0 2140",
         "2523 1018 296.4 332.6     303.9 173.5 151.0 9781",
         "37030 9165 1193 1371      763.1 212.1 151.0 45370"),
        ("4.994 13.78 4.094 4.863   112.7 112.3 104.0 374.5",
         "40.09 95.66 16.69 21.20   138.9 114.0 104.0 1475",
         "482.2 627.7 68.04 91.82   243.8 120.6 104.0 6740",
         "7078 6027 277.2 395.3     663.2 147.2 104.1 31260"),
        ("3.743 18.63 3.367 4.305   134.1 134.0 124.5 448.4",
         "30.05 106.7 13.84 19.32   162.9 136.0 124.6 1766",
         "361.4 703.8 56.88 85.65   278.1 144.0 124.6 8071",
         "5305 7010 233.5 376.2     738.9 175.9 124.6 37430"))
    print("  Zero-replay roofline, modeled ms per attention sublayer (f_max for strict 10×, — infeasible)")
    print("  GPU / arch            Bq        N       dense        QSA    compact    Whitney    gain    f_max   decode steps")
    decode_rows = []
    for i, gpu in enumerate(CARDS):
        for j, n in enumerate(LENGTHS):
            r = roofline(n, gpu)
            assert r.steps == steps[i][j]
            if n == 16384:
                assert round(100*r.gain) == gain16[i] and r.fallback < 0
            if n == 262144:
                assert round(10*r.gain) == gain262[i] and round(10000*r.fallback) == basis_points[i]
            label = f"{gpu.name} {gpu.arch}"
            times = tuple(x/1000 for x in r.prefill) + r.decode
            rounded = [round(x, 4-len(str(int(x)))) for x in times]
            assert rounded == list(map(F, reference[i][j].split()))
            cells = [f"{int(x):,}" if x.denominator == 1 else str(float(x)) for x in rounded]
            speed = f"{float(r.gain):.1f}" if n == 262144 else f"{float(r.gain):.2f}"
            fallback = f"{float(100*r.fallback):.2f}%" if r.fallback > 0 else "—"
            print(f"  {label:21} {gpu.bq:2} {n:8,} " + " ".join(f"{x:>10}" for x in cells[:4])
                  + f" {speed:>6}× {fallback:>8} {r.steps:9}")
            decode_rows.append((label, n, cells[4:]))
    print("  Decode, modeled µs per sublayer | aligned warm and full-history cold tree")
    print("  GPU / arch                      N       dense        QSA       warm       cold")
    for label, n, times in decode_rows:
        print(f"  {label:21} {n:10,} " + " ".join(f"{x:>10}" for x in times))


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN verification | Batch 16 | deterministic causal GQA")
    print("\nTrack 47. Subquadratic discovery and group testing")
    main_discovery()
    quartet_checks()
    group_tests()
    print("PASS  Track 47")
    print("\nTrack 48. Entropy, wavelets and temporal reuse")
    phase_checks()
    hard_phase()
    wavelet_checks()
    drift_checks()
    print("PASS  Track 48")
    print("\nTrack 49. Compact records, warp-coherent traversal and rooflines")
    quantization_census()
    record_checks()
    for projected in (False, True):
        failed, cap, error = compact_replay(projected)
        label = "Projected" if projected else "Full"
        print(f"  {label} INT8 | {failed}/1,024 rows replayed | "
              f"max certificate {cap:.7f}, max dense error {error:.7f}")
    mask_checks()
    roofline_checks()
    print("PASS  Track 49")


if __name__ == "__main__":
    main()
