#!/usr/bin/env python3
# Copyright (c) 2027 David Sanftenberg. SPDX-License-Identifier: Apache-2.0
"""Track 113. Exact rational ledgers, CPU dependency checks and illustrative prices.

No model weights, accelerator or inference times are read. All MB and TB are
decimal. Use --tables to emit the reproducible Markdown tables alone.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import comb
from random import Random
from struct import pack, unpack

from mtp_continuous_batching_optimality_experiments import Profile, ledger

L, BLOCK, D, HC, MIX, SINKHORN = 3, 5, 4096, 4, 24, 20
HEADS, KV_HEADS, DIM, ROPE, WINDOW = 64, 1, 512, 64, 128
QA, GROUPS, OA, FF = 1024, 8, 1024, 2048
E, K, VOCAB, RANK = 256, 6, 129280, 256
SM, SMEM, REGISTERS, L2 = 132, 228 * 1024, 65536, 50_000_000
BW, BF16, INT8 = 3_350_000, 989_000_000, 1_979_000_000  # per us
NVL_BW, LINK = 3_900_000, 300_000  # per rank, one direction
EFF = F(85, 100)
SHAPES = tuple(product((1, 2, 4, 8), range(1, 6)))
KV_BYTES = ((DIM - ROPE + 2 * ROPE + (DIM - ROPE) // 64 + 7) // 8) * 8
EXPERT = 3 * D * FF // 32 * 17
EXIT = 4 * (HC * D * HC + HC + 1 + D) + 2 * (D + RANK)


def ceildiv(x, y):
    return (x + y - 1) // y


def plane(v, width):
    """CUDADraftHeadPlane::bytes includes 16-column padding and FP16 scales."""
    assert width % 256 == 0
    return ceildiv(v, 16) * 16 * (width + width // 32 * 2)


def matrices(tp):
    # Shape cuts from DrafterHalfLayout. QueryA and KV are replicated.
    q = HEADS * DIM
    out = GROUPS * OA
    return (D * QA, D * DIM, QA * q // tp, q // GROUPS * out // tp,
            out * D // tp, D * FF // tp, D * FF // tp, D * FF // tp)


def dense(tp, fmt):
    n = sum(matrices(tp))
    small = 4 * (2 * (D * HC * MIX + MIX + 3 + D) + HEADS // tp + QA + DIM + E)
    # SharedFP8Geometry duplicates the paired gate/up scale rows.
    packed = {"q8": n // 32 * 34, "bf16": n * 2,
              "fp8": n + (n + 2 * D * FF // tp) // (128 * 128)}
    return packed[fmt] + small + 2 * D * E


def expected(n):
    """Each row selects a uniform K-subset, independently across rows."""
    return E * (1 - F(E - K, E) ** n)


@cache
def expected_passes(n, cap):
    """Number of full expert-equivalent scans with a row cap per tile."""
    return E * sum(ceildiv(i, cap) * comb(n, i) * F(K, E)**i * F(E-K, E)**(n-i)
                   for i in range(1, n+1))


def check_distribution():
    # Independent exact count of route histories by distinct experts seen.
    # From u seen, j new IDs leave K-j to be drawn from those u.
    counts = Counter({0: 1})
    for n in range(1, 41):
        after = Counter()
        for u, weight in counts.items():
            for j in range(K + 1):
                after[u+j] += weight * comb(E-u, j) * comb(u, K-j)
        counts = +after
        outcomes = comb(E, K)**n
        assert sum(counts.values()) == outcomes
        assert min(counts) == K and max(counts) == min(E, n*K)
        assert F(sum(u * c for u, c in counts.items()), outcomes) == expected(n)
        assert expected(n-1) < expected(n) == expected_passes(n, 40)
        assert expected(n) <= expected_passes(n, 8) <= expected_passes(n, 4) <= n*K


def check_dag(p, k):
    """Build the full untrimmed row DAG, then trace only requested outputs."""
    deps = {}

    def add(node, parents, peer=0):
        assert node not in deps and all(x in deps for x in parents)
        deps[node] = parents, peer

    for seat in range(p):
        def node(label, layer, j):
            return label, layer, seat, j

        for i in range(BLOCK):
            add(node("in", -1, i), [])
        for l in range(L):
            for i in range(BLOCK):
                prev = node("post" if l else "in", l-1, i)
                add(node("pre", l, i), [prev], int(l > 0))
            for i in range(BLOCK):
                add(node("att", l, i), [node("pre", l, j) for j in range(BLOCK)])
                add(node("post", l, i), [node("att", l, i)], 1)
        for i in range(BLOCK):
            add(node("exit", L, i), [node("post", L-1, i)], 1)
            add(node("head", L, i), [node("exit", L, i)])
            prev = [node("win", L, i-1)] if i else []
            add(node("win", L, i), [node("head", L, i)] + prev, 1)
    live = set()
    todo = [("win", L, s, k-1) for s in range(p)]
    while todo:
        x = todo.pop()
        if x not in live:
            live.add(x)
            todo.extend(deps[x][0])
    for x in deps:
        label, l, _, i = x
        assert (x in live) == (label == "pre" or l < L-1 or i < k)
    for a, b in ((1, 0), (0, 1), (3, 7)):
        clock = {}
        for x, (parents, peer) in deps.items():
            if x in live:
                clock[x] = max((clock[y] + a + b * peer for y in parents), default=0)
        assert max(clock.values()) == (11 + k) * a + (6 + k) * b


def f32(x):
    return unpack("<f", pack("<f", x))[0]


def check_arithmetic():
    # Ordered folds matter. Three representable words suffice.
    assert f32(f32(2**24 + 1) - 2**24) != f32(f32(2**24 - 2**24) + 1)
    # Two exactly representable BF16 columns [x, 1, 0, ...], input e0.
    # round_up_fp16(1024/127) has step 1/128 in the binade [8,16).
    unit = F(ceildiv(1024*128, 127), 128*1024)
    scores = [F(1, 4), F(129, 512)]
    assert scores[0] < scores[1] and [round(x/unit) for x in scores] == [32, 32]
    # Exercise the wide expert algorithm on one real K dimension per case.
    # A scalar lane stands for a single output column. Give the K32 blocks
    # nonuniform scales so a changed partition tree is observable.
    rng = Random(113)
    for width in (4096, 2048, 1024):
        npkt = width//32
        span = npkt//16
        weights = [tuple(rng.randrange(-12, 13) for _ in range(32)) for _ in range(npkt)]
        inputs = [tuple(rng.randrange(-127, 128) for _ in range(width)) for _ in range(40)]

        def term(w, r, j):
            dot = sum(a*b for a, b in zip(w, inputs[r][32*j:32*j+32]))
            return f32(dot * 2.**(j % 23 - 12))

        def serial(r):
            result = 0.
            for part in range(16):
                subtotal = 0.
                for j in range(part*span, (part+1)*span):
                    subtotal = f32(subtotal + term(weights[j], r, j))
                result = f32(result + subtotal)
            return pack("<f", result)

        ref = [serial(r) for r in range(40)]
        for count in (1, 4, 8, 9, 16, 39, 40):
            result, reads = [0.]*count, []
            for start in range(0, npkt, span):
                partial = [0.]*count
                for j in range(start, start+span):
                    w = weights[j]
                    reads.append(j)
                    for warp in range(8):
                        for r in range(warp, count, 8):
                            partial[r] = f32(partial[r] + term(w, r, j))
                result = [f32(a+b) for a, b in zip(result, partial)]
            assert reads == list(range(npkt))
            assert [pack("<f", x) for x in result] == ref[:count]


def replay(seats, width, seed):
    """Small word-level oracle for grouping, compaction, tie and feedback.

    Scalar stand-ins for tensor operators expose indexing/order errors. They
    intentionally use non-associative FP32 sums and the real row/route counts.
    """
    def fold(values):
        z = 0.
        for v in values:
            z = f32(z + v)
        return z

    rng = Random(seed)
    x = {(s, j): f32((s + 1) / 7 if not j else 0.1) for s in seats for j in range(BLOCK)}
    groups = []
    for l in range(L):
        rows = width if l == L-1 else BLOCK
        kv = {(s, j): f32(v + (j + s) / 11) for (s, j), v in x.items()}
        q = {(s, i): fold([x[s, i]] + [kv[s, j] for j in range(BLOCK)])
             for s in seats for i in range(rows)}
        routes = {r: Random(pack("<f", v)).sample(range(E), K) for r, v in q.items()}
        groups.append(set().union(*routes.values()))
        jobs = [(e, r, pos) for r, ids in routes.items() for pos, e in enumerate(ids)]
        rng.shuffle(jobs)
        parts = {(r, pos): f32(q[r] * (e-128) / 127) for e, r, pos in jobs}
        x = {r: fold([q[r]] + [parts[r, pos] for pos in range(K)]) for r in q}
    answer = {}
    for s in seats:
        prev = s
        for j in range(width):
            scores = [(f32(x[s, j] * ((c + prev) % 7 - 3)), -c) for c in range(32)]
            # Shuffle reduction and shard order. Duplicated scores force ties.
            rng.shuffle(scores)
            value, neg_id = max(max(scores[:16]), max(scores[16:]))
            prev = -neg_id
            answer[s, j] = pack("<ffi", x[s, j], value, prev)
    return answer, groups


def check_rows(p, k):
    seats = tuple(range(p))
    full, before = replay(seats, BLOCK, 0)
    trim, after = replay(seats[::-1], k, 1)
    assert trim == {r: v for r, v in full.items() if r[1] < k}
    assert before[:2] == after[:2] and after[2] <= before[2]
    assert (len(after[2]) < len(before[2])) == bool(before[2] - after[2])
    for s in seats:
        assert replay((s,), k, 2)[0] == {r: v for r, v in trim.items() if r[0] == s}
    assert F(len(trim), len(full)) == F(k, BLOCK)
    repeated = [set(range(K)) for _ in range(p * BLOCK)]
    assert set.union(*repeated) == set.union(*repeated[:p*k])
    # Disjoint sets attain the opposite extreme, even for 40 rows.
    assert p * BLOCK * K <= E
    assert sum(len(u) for u in after) <= (2*p*BLOCK + p*k)*K
    check_dag(p, k)


def check_resources():
    def fits(c, regs, shared):
        return (c <= 32 and c * 8 <= 64 and regs <= 255 and c * 256 * regs <= REGISTERS
                and shared <= 227*1024 and c*(shared + 1024) <= SMEM)

    for c, r, kib in ((4, 64, 54), (3, 80, 72), (2, 80, 108)):
        assert fits(c, r, kib*1024) and not fits(c+1, r, kib*1024)
        assert c*SM in (528, 396, 264)
    assert not fits(2, 64, 5*36864)
    assert 2*4*40*36 == 11520  # two activation slabs of four K32 blocks
    for tp in (1, 2):
        v = VOCAB // tp
        assert v % 128 == 0
        assert [(job*8 + warp)*16 + i for job in range(v//128)
                for warp in range(8) for i in range(16)] == list(range(v))
        assert [128*j + i for j in range(32) for i in range(128)] == list(range(D))
        assert plane(v, D) == 16 * plane(v, RANK) < 2 * v * D
        assert plane(v, RANK) < L2
        assert (plane(v, RANK) + 4*40*v <= L2) == (tp == 2)
    assert (EXPERT, EXIT, KV_BYTES) == (13_369_344, 287_252, 584)
    assert (dense(1, "q8"), dense(2, "fp8")) == (145_661_400, 74_493_912)
    assert (plane(VOCAB, D), plane(VOCAB, RANK)) == (562_626_560, 35_164_160)
    for a, b, w, signal in product(range(9), repeat=4):
        if a <= b:
            assert (max(b, a+w) + signal < b+w) == (signal < min(b-a, w))
    assert (14-1) == 13 and MIX == HC*(HC+2) and SINKHORN == 20 and KV_HEADS == 1


@dataclass(frozen=True)
class Quote:
    fixed: int
    routed: F
    head: int
    bias: int
    wire: int
    ops8: int
    ops16: int

    @property
    def cold(self):
        return self.fixed + self.routed + self.head + self.bias

    def floor(self, bw=BW, bf16=BF16, int8=INT8):
        return max(self.cold / bw, F(self.ops16, bf16), F(self.ops8, int8), F(self.wire, LINK))

    def scenario(self, k):
        # Separate link transmission, one us per TP exchange, 25 us other.
        return self.floor() / EFF + 25 + (F(self.wire, LINK) + 6 + k if self.wire else 0)


def quote(p, k, tp, fmt, union=None):
    """Cold payload model. Additional compulsory inputs are explicit here."""
    assert 1 <= p <= 8 and 1 <= k <= BLOCK and tp in (1, 2)
    m, n, v = BLOCK*p, k*p, VOCAB//tp
    active = 2*m + n
    if union is None:
        union = 2*expected(m) + expected(n)
    # Full ring, distinct BF16 anchor embeddings plus one common noise row,
    # distinct W1 predecessors, four controller and four result words.
    fixed = (L * dense(tp, fmt) + EXIT + L * p * WINDOW * KV_BYTES
             + (p+1)*D*2 + n*RANK*2 + 16*p + 16*n)
    # Two 64-bit epoch packets per pair of FP32 columns. Winner protocol
    # sends [score0,id0,score1,id1] per seat including zero placeholders.
    wire = 0 if tp == 1 else 8*(2*active*D + 4*n)
    # Count useful matrix, QK and PV operations. Other scalar work is separate.
    cells = matrices(tp)
    projections = 2 * (L*m*cells[1] + active*(sum(cells)-cells[1]))
    routed = 2 * active * K * 3 * D * FF // tp
    attention = 4 * active * HEADS // tp * DIM * (WINDOW+BLOCK)
    head_bias = 2 * n * v * (D+RANK)
    router_conf = 2 * (active * D * E + n * (D+RANK))
    return Quote(fixed, F(union * (EXPERT//tp)), plane(v, D), plane(v, RANK), wire,
                 routed + head_bias + (0 if fmt == "bf16" else projections),
                 attention + router_conf + (projections if fmt == "bf16" else 0))


def baseline(p):
    return 1450 + 905*p


def check_traffic(p, k, tp, fmt):
    q = quote(p, k, tp, fmt)
    m, n = p*BLOCK, p*k
    low = quote(p, k, tp, fmt, 3*K)
    high = quote(p, k, tp, fmt, (2*m+n)*K)
    assert low.cold <= q.cold < high.cold
    assert q.cold + (k-1)*q.bias <= F(21, 17)*q.cold
    assert q.floor() == q.cold / BW
    assert q.floor() < q.scenario(k)
    assert q.head < 2 * VOCAB//tp * D
    # Hypothetical extra head passes only count here if each goes to HBM.
    passes = ceildiv(n, 24)
    assert (q.cold + (passes-1)*q.head > q.cold) == (n > 24)
    assert q.routed <= (2*expected_passes(m, 8) + expected_passes(n, 8))*(EXPERT//tp)
    assert (q.routed < quote(p, BLOCK, tp, fmt).routed) == (k < BLOCK)
    assert (q.cold - q.bias) / BW < q.floor()
    if tp == 2:
        assert q.floor(NVL_BW, 835_500_000, 1_670_500_000) == q.cold / NVL_BW
    if k == 2:
        assert (BLOCK-k)*5 == 3*BLOCK
        assert q.head == quote(p, BLOCK, tp, fmt).head
        if tp == 1 and p in (1, 8) and fmt == "q8":
            goal = 700 if p == 1 else 2500
            required = q.floor() / (goal-25)
            assert 0 < required < 1
            assert (required <= EFF) == (q.scenario(k) <= goal)


def rates(p, accept, fees, capacity=32):
    """Track 112 homogeneous verifier ledger, including the zero arm."""
    profile = Profile(capacity, BLOCK, "block", (6000, 300, 0, 0))
    result = []
    for k in range(BLOCK+1):
        bodies, rows, drafts, reqs = ledger(profile, (k,)*p)
        assert bodies == ceildiv(p, capacity // (k+1)) and rows == p*(k+1)
        assert (drafts, reqs) == ((1, p) if k else (0, 0))
        t = 6000*bodies + 300*rows
        reward = p*sum(accept**i for i in range(k+1))
        fee = fees(k) if k else 0
        rate = F(reward) / (t + fee)
        if not k:
            t0 = t
        else:
            assert (rate > result[0]) == (fee < (reward-p)*t0/p - (t-t0))
            old = baseline(p)
            assert rate - reward/(t+old) == reward*(old-fee)/((t+old)*(t+fee))
        result.append(rate)
    return result


def optimum(rs):
    winner = max(range(len(rs)), key=rs.__getitem__)
    assert all(x < rs[winner] for x in rs[:winner])
    return winner, float(rs[winner]/rs[0])


def check_prices():
    assert [baseline(p) for p in (1, 2, 4, 8)] == [2355, 3260, 5070, 8690]
    for a, k in ((F(5, 8), 2), (F(6, 8), 3)):
        for fee, want in ((8690, 0), (2500, k)):
            rs = rates(8, a, lambda _: fee)
            assert optimum(rs)[0] == want
            for j in range(6):
                reward = 8 * sum((a*8)**i * 2**(20-3*i) for i in range(j+1))
                time = 6000*ceildiv(8, 32//(j+1)) + 2400*(j+1) + (fee if j else 0)
                assert rs[j] == reward / (2**20*time)
    assert optimum(rates(8, F(1), lambda _: 1, capacity=8))[0] == 0


def tables():
    yield "| P | k | M | E[U2] | MX MB | 1x MB | 1x floor | 1x scenario | old 1x | TP Q8 floor | TP FP8 MB | TP FP8 floor | TP scenario | NVL floor |"
    yield "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for p, k in SHAPES:
        q = quote(p, k, 1, "q8")
        t = quote(p, k, 2, "fp8")
        alt = quote(p, k, 2, "q8")
        row = [p, k, p*k, f"{float(expected(p*k)):.2f}", f"{float(q.routed/10**6):.2f}",
               f"{float(q.cold/10**6):.2f}", round(q.floor()), round(q.scenario(k)), baseline(p),
               round(alt.floor()), f"{float(t.cold/10**6):.2f}", round(t.floor()),
               round(t.scenario(k)), round(t.floor(NVL_BW, 835_500_000, 1_670_500_000))]
        yield "| " + " | ".join(map(str, row)) + " |"
    yield ""
    yield "| P | k | TP wire B | 1x ungrouped | 1x repeated | TC 1x | TC TP | 1x no trim |"
    yield "|---:|---:|---:|---:|---:|---:|---:|---:|"
    for p, k in SHAPES:
        q = quote(p, k, 1, "q8")
        t = quote(p, k, 2, "fp8")
        high = quote(p, k, 1, "q8", K*p*(2*BLOCK+k))
        low = quote(p, k, 1, "q8", L*K)
        def compute(x):
            return f"{float(max(F(x.ops8, INT8), F(x.ops16, BF16))):.1f}"
        row = [p, k, t.wire, round(high.floor()), round(low.floor()), compute(q), compute(t),
               round(quote(p, BLOCK, 1, "q8").floor())]
        yield "| " + " | ".join(map(str, row)) + " |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", action="store_true")
    args = parser.parse_args()
    check_resources()
    check_arithmetic()
    check_distribution()
    check_prices()
    for p, k in product(range(1, 9), range(1, 6)):
        check_rows(p, k)
        for tp, fmt in ((1, "q8"), (1, "bf16"), (2, "q8"), (2, "fp8")):
            check_traffic(p, k, tp, fmt)
    if not args.tables:
        print("Track 113 | CPU model only | decimal MB and us | TP columns per rank")
        print("Scenarios assume 85% of supplied peaks, 25 us extra, plus TP wire and 1 us/round.")
    print("\n".join(tables()))
    if args.tables:
        return
    for a in (F(5, 8), F(6, 8)):
        print(f"Example P=8, capacity=32, a={a} | best k and rate relative to no draft")
        for label, price in (("old", lambda _: 8690), ("flat", lambda _: 2500),
                             ("1x", lambda k: quote(8, k, 1, "q8").scenario(k)),
                             ("TP", lambda k: quote(8, k, 2, "fp8").scenario(k))):
            k, gain = optimum(rates(8, a, price))
            print(f"{label:5}  k={k}  {gain:.5f}x")
    print("PASS | 40 row DAGs and replays, 160 traffic cases, exact routing counts, "
          "resource envelopes and Track 112 witnesses")


if __name__ == "__main__":
    main()
