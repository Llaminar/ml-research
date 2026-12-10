#!/usr/bin/env python3
"""Batch 25, Track 81. Deterministic greedy replays and calibrated cost scenarios.

Run with python3 -B -Werror. Times are analytic microseconds. Only the union
knots, OOS hot fractions, architecture and cited TRAIN table come from QFN.
"""

from array import array
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
import json
from pathlib import Path
from random import Random
import struct


DOCS = Path(__file__).resolve().parent / "docs"
TRAIN = (33853, 38657, 44485, 50678, 54652, 59379, 64089, 72849, 76018,
         81652, 85536, 90843, 95966, 101074, 104359)
BASE, EXPERT = 100, 200
RATE = Q(4, 64000)  # Incumbent tokens per microsecond.
SURVIVAL = Q(84, 100)
BONUS_MASS = (Q(55, 100), Q(25, 100), Q(14, 100), Q(6, 100))


@dataclass(frozen=True)
class Calibration:
    union: dict
    hot: dict
    vocab: int
    experts: int
    routes: int


def load_profile():
    def read(name):
        return json.loads((DOCS / name).read_text(encoding="utf-8"), parse_float=Q)

    live = read("qfn_live_numerical_profile_q4kxl.json")
    oos = read("qfn_batch20_outofsample_validation.json")
    arch = live["architecture"]
    router = live["package_b_moe_router_experts_lmhead"]["router_decode"]
    knots = {int(m): v["mean"] for m, v in router["window_unique_experts"].items()
             if int(m) <= 16}
    knots[1] = Q(arch["moe_top_k"])
    widths = sorted(knots)
    union = dict(knots)
    for lo, hi in zip(widths, widths[1:]):
        for m in range(lo + 1, hi):
            union[m] = knots[lo] + (knots[hi] - knots[lo]) * Q(m - lo, hi - lo)
    packs = oos["track63b_cross_prompt_residency_and_rescues"]["by_C"]
    hot = {int(c): v["oos_u_p5pf_to_hodec"]["hit_rate"] for c, v in packs.items()}
    assert widths == [1, 2, 4, 8, 16] and all(0 < h < 1 for h in hot.values())
    assert (arch["moe_routed_experts"], arch["moe_top_k"]) == (512, 10)
    return Calibration(union, hot, arch["vocab_size"], arch["moe_routed_experts"], arch["moe_top_k"])


def marginal(fresh, cold, multiple=8):
    return BASE + EXPERT * fresh + (multiple - 1) * EXPERT * cold


def choose_depth(profile, capacity, multiple=8):
    """Stop before the first negative marginal at the incumbent rate."""
    for t in range(1, 16):
        fresh = profile.union[t + 1] - profile.union[t]
        cost = marginal(fresh, fresh * (1 - profile.hot[capacity]), multiple)
        if SURVIVAL ** t < RATE * cost:
            return t - 1
    return 15


def bucket(rows):
    assert 1 <= rows <= 16
    return 1 << (rows - 1).bit_length()


def ranked_outcomes(chain, last, pos):
    """Capped geometric acceptance and a four-way conditional correction/bonus law."""
    law = []
    for k in range(len(chain) + 1):
        full = k == len(chain)
        mass = Q(3, 4) ** k * (1 if full else Q(1, 4))
        parent = chain[k - 1] if k else last
        expected = draft(parent, 1, pos + k)[0]
        candidates = [expected] if full else []
        for offset in (5, 9, 1, 3, 7):
            tok = (parent + offset) % VOCAB
            if tok not in candidates and (full or tok != chain[k]):
                candidates.append(tok)
        for tok, conditional in zip(candidates, BONUS_MASS):
            law.append((mass * conditional, (k, tok)))
    assert sum(m for m, _ in law) == 1 and len({key for _, key in law}) == len(law)
    return sorted(law, key=lambda pair: (-pair[0], pair[1]))


def costs(profile):
    union, hot = profile.union, profile.hot
    print("Decode mean distinct experts (width, mean)")
    print([(m, float(union[m])) for m in (1, 2, 4, 8, 16)])
    print("C | OOS hit | (depth,bucket,slack) at cold multiples 4,8,10")
    for c, h in sorted(hot.items()):
        plans = []
        for s in (4, 8, 10):
            d = choose_depth(profile, c, s)
            m = bucket(d + 1)
            plans.append((d, m, m - d - 1))
        print(c, f"{float(h):.6f}", *plans)

    print("C=64 chain | reach | fresh | expected cold | marginal us | keep")
    for t in range(1, 16):
        du = union[t + 1] - union[t]
        cold = (1 - hot[64]) * du
        dc = marginal(du, cold)
        print(t, f"{float(SURVIVAL**t):.6f} {float(du):.6f} {float(cold):.6f} {float(dc):.3f}",
              int(SURVIVAL ** t >= RATE * dc))

    print("M16 d10 branch | gain | fresh | cold | marginal us | tok/s | fill")
    for label, gain, fresh, cold in (
        ("shared", Q(".02"), 0, 0), ("hot", Q(".12"), 2, 0),
        ("OOS-C64", Q(".12"), 2, 2 * (1 - hot[64])), ("tier_1", Q(".02"), 2, 2)
    ):
        dc = marginal(fresh, cold)
        rate = (4 + gain) * 10**6 / (64000 + dc)
        print(label, float(gain), fresh, float(cold), float(dc), f"{float(rate):.6f}", int(gain > RATE * dc))
        assert (rate > RATE * 10**6) == (gain > RATE * dc)

    slack = 16 - (10 + 1)
    filled_rate = (4 + slack * Q(".02")) * 10**6 / (64000 + slack * marginal(2, 2))
    print("M16 five disjoint cold siblings tok/s", f"{float(filled_rate):.6f}")
    assert filled_rate < RATE * 10**6

    # Verify-only intercept plus expected union service. All times are in us.
    ver = 18000 + EXPERT * union[8] * (1 + 7 * (1 - hot[64]))
    fallback = 5250
    serial = ver + fallback
    law = ranked_outcomes(draft(0, 7, 0), 0, 0)
    print(f"Verifier {float(ver):.6f} us, serial SSD {float(serial):.6f} us")
    print("F | H(F) | helper us | helper speedup | shared GPU us | shared speedup")
    hit = Q(0)
    for fan, (mass, _) in enumerate(law[:16], 1):
        hit += mass
        work = fan * fallback
        helper = max(ver, work) + (1 - hit) * fallback
        shared = max(Q("1.12") * ver, work) + (1 - hit) * fallback
        print(fan, f"{float(hit):.6f} {float(helper):.3f} {float(serial/helper):.6f}",
              f"{float(shared):.3f} {float(serial/shared):.6f}")
        assert shared > serial
    print("P | K | stage us | break-even | speedups at p=0,.05,.25,.50,.75,1")
    for stages in (2, 4):
        k = stages - 1
        stage = ver / stages
        rb = 900 + 100 * k
        speeds = []
        for p in (0, Q(".05"), Q(".25"), Q(".50"), Q(".75"), 1):
            time = ver + rb - p * stage
            assert (time < ver) == (p > rb / stage)
            speeds.append(ver / time)
        print(stages, k, f"{float(stage):.3f} {float(rb/stage):.6f}", *(f"{float(v):.6f}" for v in speeds))

    rewards = [sum(Q(9, 10)**i for i in range(d + 1)) for d in range(1, 16)]
    static = [e * 10**6 / c for e, c in zip(rewards, TRAIN)]
    winner = max(range(15), key=static.__getitem__)
    print("TRAIN | best depth | best tok/s | depth 5 tok/s | cliff us")
    print(winner + 1, f"{float(static[winner]):.6f} {float(static[4]):.6f}", TRAIN[7] - TRAIN[6])
    print("Overlay | C | best depth | best tok/s | rate at TRAIN choice")
    for c, h in sorted(hot.items()):
        # Pin the M=2 baseline and price incremental cold exposure up to width d+1.
        times = [price + 1400 * (1 - h) * (union[d + 1] - union[2])
                 for d, price in enumerate(TRAIN, 1)]
        rates = [e * 10**6 / t for e, t in zip(rewards, times)]
        best = max(range(15), key=rates.__getitem__)
        print(c, best + 1, f"{float(rates[best]):.6f} {float(rates[winner]):.6f}")
        if c == 64:
            assert winner == 6 and best == 4 and rates[best] > rates[winner]


# The synthetic target has four ordered recurrent layers and 32 logit coordinates.
# PP changes only layer boundaries. Every operation below has explicit binary32 rounding.
VOCAB, LAYERS, N = 32, 4, 256
rng = Random(2581)
EMBED = tuple(rng.uniform(-1, 1) for _ in range(VOCAB))
POSITION = tuple(rng.uniform(-1, 1) for _ in range(67))
HEAD = tuple(rng.uniform(-1, 1) for _ in range(VOCAB))
ZERO = (0.0,) * LAYERS
BOS = 0


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def words(values):
    return b"".join(struct.pack("<f", x) for x in values)


def embedding(token, pos):
    return f32(f32(EMBED[token]) + f32(POSITION[pos % len(POSITION)]))


def layers(memory, x, lo, hi):
    """A private image of a contiguous stage's updated recurrent cells and boundary activation."""
    cells = []
    for j in range(lo, hi):
        x = f32(f32(memory[j] * f32(0.31 + j / 25)) + f32(x * f32(0.86 - j / 40)))
        cells.append(x)
    return tuple(cells), x


@dataclass(frozen=True)
class Row:
    token: int
    logits: bytes
    state: bytes


def observe(token, memory, pos):
    hidden = memory[-1]
    scores = [f32(f32(-3 + f32(w)) + f32(f32(w) * hidden)) for w in HEAD]
    usual = (token + 1) % VOCAB
    alt = (token + (5 if POSITION[pos % 67] > 0 else 9)) % VOCAB
    scores[usual] = f32(f32(1.1) + f32(hidden * f32(0.48)))
    scores[alt] = f32(f32(0.9) - f32(hidden * f32(0.33)))
    return Row(max(range(VOCAB), key=scores.__getitem__), words(scores), words(memory))


def step(memory, token, pos):
    updated, _ = layers(memory, embedding(token, pos), 0, LAYERS)
    return updated, observe(token, updated, pos)


def serial_trace():
    memory, token = ZERO, BOS
    trace = []
    for pos in range(N):
        memory, row = step(memory, token, pos)
        token = row.token
        trace.append(row)
    return trace


def draft(last, depth, pos):
    proposals = []
    for i in range(depth):
        advance = 5 if (pos + i + last) % 13 == 1 else 1
        last = (last + advance) % VOCAB
        proposals.append(last)
    return tuple(proposals)


def ssd_trace():
    memory, token = ZERO, BOS
    planned = draft(token, 7, 0)
    trace, counts = [], Counter()
    while len(trace) < N:
        chain = planned[:N - len(trace) - 1]
        # Materialize futures before inspecting the first target row of this transaction.
        pos = len(trace)
        cache = {key: draft(key[1], 7, pos + key[0] + 1)
                 for _, key in ranked_outcomes(chain, token, pos)[:6]}
        for k in range(len(chain) + 1):
            memory, row = step(memory, token, len(trace))
            trace.append(row)
            token = row.token
            if k == len(chain) or token != chain[k]:
                break
        if len(trace) == N:
            break
        outcome = (k, token)
        if outcome in cache:
            planned = cache[outcome]
            assert planned == draft(token, 7, len(trace))
            counts["hit"] += 1
        else:
            planned = draft(token, 7, len(trace))
            counts["miss"] += 1
    assert min(counts["hit"], counts["miss"]) > 0
    return trace, counts


def pp_trace(stages, dirty=False):
    width = LAYERS // stages
    token, memory = BOS, ZERO
    pending, trace, counts = {}, [], Counter()
    roots = (1, 5, 3)[:stages - 1]
    for pos in range(N):
        if token in pending:
            first, activation = pending[token]
            counts["hit"] += 1
        else:
            basis = memory
            if pending:
                counts["miss"] += 1
                if dirty:  # Rejected writes to stage zero leak into the retry.
                    rejected, _ = next(iter(pending.values()))
                    basis = rejected + memory[width:]
            first, activation = layers(basis, embedding(token, pos), 0, width)
        checkpoint = first + memory[width:]
        # Stage zero has finished the current token. Its next jobs cannot see the final stage.
        pending = {}
        if pos + 1 < N:
            for offset in roots:
                key = (token + offset) % VOCAB
                pending[key] = layers(checkpoint, embedding(key, pos + 1), 0, width)
        completed = first
        for lo in range(width, LAYERS, width):
            cells, activation = layers(memory, activation, lo, lo + width)
            completed += cells
        memory = completed
        row = observe(token, memory, pos)
        trace.append(row)
        token = row.token
    assert counts["hit"] + counts["miss"] == N - 1 and min(counts["hit"], counts["miss"]) > 0
    return trace, counts


class RecyclingTable:
    """Two little-endian successor IDs per input token. Zero encodes an empty slot."""

    def __init__(self, vocab):
        self.data = bytearray(vocab * 8)
        assert len(self.data) < 2_000_000

    def successors(self, context):
        pair = struct.unpack_from("<II", self.data, context[-1] * 8)
        return tuple(x - 1 for x in pair if x)

    def update(self, last, row):
        scores = struct.unpack(f"<{VOCAB}f", row.logits)
        a, b = sorted(range(VOCAB), key=scores.__getitem__, reverse=True)[:2]
        struct.pack_into("<II", self.data, last * 8, a + 1, b + 1)


class SuffixHistory:
    """Top two observed successors of the longest matching suffix (up to eight tokens)."""

    def __init__(self):
        self.ids = array("I")
        assert self.ids.itemsize == 4

    def successors(self, context):
        seen = tuple(self.ids)
        query = seen + context
        for size in range(min(8, len(query), len(seen) - 1), 0, -1):
            suffix = query[-size:]
            counts = Counter(seen[i] for i in range(size, len(seen)) if seen[i-size:i] == suffix)
            if counts:
                return sorted(counts, key=lambda t: (-counts[t], t))[:2]
        return ()

    def update(self, last, row):
        if len(self.ids) == 256:
            del self.ids[0]
        self.ids.append(last)


def proposal_routes(profile):
    """Seeded top-10 route estimates for the replay, with a fixed C=64 resident set."""
    gen = Random(51281)
    hot = set(range(64))
    # Split the expected hot count between adjacent integers using the OOS hot share.
    hot_count = profile.routes * profile.hot[len(hot)]
    hot_pool, cold_pool = sorted(hot), list(range(len(hot), profile.experts))
    # Common expert IDs and repeated group IDs give distinct paths overlapping panels.
    routes = []
    for token in range(VOCAB):
        n_hot = int(hot_count) + int(gen.random() < hot_count % 1)
        group = 67 + token // 4
        cold = {64, 65, 66, group}
        cold.update(gen.sample([e for e in cold_pool if e not in cold], profile.routes - n_hot - len(cold)))
        resident = {0, 1}
        resident.update(gen.sample(hot_pool[2:], n_hot - 2))
        panel = resident | cold
        assert len(panel) == profile.routes
        routes.append(panel)
    return routes, hot


def plan_tree(token, pos, remaining, routes, hot, source):
    """Build a prefix-closed tree before evaluating any target row."""
    chain = []
    union = set(routes[token])
    trunk = {()}
    proposed = draft(token, min(15, remaining - 1), pos)
    for t, child in enumerate(proposed, 1):
        fresh = routes[child] - union
        dc = marginal(len(fresh), len(fresh - hot))
        if SURVIVAL ** t < RATE * dc:
            break
        chain.append(child)
        trunk.add(tuple(chain))
        union.update(fresh)
    nodes = set(trunk)
    width = bucket(len(trunk))
    if source is not None:
        candidates = {}
        for i in range(len(chain) + 1):
            parent = tuple(chain[:i])
            if i + 1 >= remaining:
                break
            siblings = [parent + (child,) for child in source.successors((token,) + parent)
                        if parent + (child,) not in nodes]
            # Split the residual probability after the main child among distinct siblings.
            shares = (Q(1),) if len(siblings) == 1 else (Q(2, 3), Q(1, 3))
            for path, share in zip(siblings, shares):
                candidates[path] = SURVIVAL ** i * (1 - SURVIVAL) * share
        while candidates and len(nodes) < width:
            def surplus(path):
                fresh = routes[path[-1]] - union
                return candidates[path] - RATE * marginal(len(fresh), len(fresh - hot))

            path = max(candidates, key=lambda p: (surplus(p), p))
            if surplus(path) <= 0:
                break
            nodes.add(path)
            union.update(routes[path[-1]])
            del candidates[path]
    assert len(nodes) <= width and all(p[:-1] in nodes for p in nodes)
    return nodes, trunk, width, len(chain) < len(proposed)


def tree_trace(profile, source=None):
    memory, token = ZERO, BOS
    routes, hot = proposal_routes(profile)
    trace, counts = [], Counter()
    while len(trace) < N:
        pos = len(trace)
        nodes, trunk, width, cut = plan_tree(token, pos, N - pos, routes, hot, source)
        counts["transactions"] += 1
        counts["truncated"] += int(cut)
        counts["slack_before_fill"] += width - len(trunk)
        counts["side_rows"] += len(nodes) - len(trunk)
        # Grouped-verifier emulation. Siblings read their common parent's snapshot.
        evaluated = {}
        for path in sorted(nodes, key=lambda p: (len(p), p)):
            basis, input_id = (evaluated[path[:-1]][0], path[-1]) if path else (memory, token)
            evaluated[path] = step(basis, input_id, pos + len(path))
        path = ()
        while path in evaluated:
            memory, row = evaluated[path]
            if source is not None:
                source.update(token, row)
            trace.append(row)
            token = row.token
            counts["accepted_side"] += int(path not in trunk)
            path += (token,)
    assert counts["truncated"] and counts["slack_before_fill"]
    if source is not None:
        assert 0 < counts["accepted_side"] <= counts["side_rows"] <= counts["slack_before_fill"]
    return trace, counts


def differences(reference, trace):
    assert len(trace) == len(reference) == N
    def changed(a, b, size):
        assert len(a) == len(b) == 4 * size
        return sum(a[i:i + 4] != b[i:i + 4] for i in range(0, len(a), 4))

    ids = logits = states = 0
    for a, b in zip(reference, trace):
        ids += a.token != b.token
        logits += changed(a.logits, b.logits, VOCAB)
        states += changed(a.state, b.state, LAYERS)
    return ids, logits, states


def main():
    profile = load_profile()
    reference = serial_trace()
    costs(profile)
    print(f"Replay: {N} IDs, {N * VOCAB} binary32 logit words, {N * LAYERS} binary32 state words")
    runs = [("SSD F6", ssd_trace(), False)]
    for p in (2, 4):
        for dirty in (False, True):
            runs.append((f"PP{p} {'dirty' if dirty else 'clean'}", pp_trace(p, dirty), dirty))
    for label, source in (("EVICT", None), ("EVICT+recycling", RecyclingTable(profile.vocab)),
                          ("EVICT+suffix", SuffixHistory())):
        runs.append((label, tree_trace(profile, source), False))
    for label, (trace, counts), dirty in runs:
        diff = differences(reference, trace)
        print(label, dict(sorted(counts.items())), "diff IDs/logits/state", *diff)
        if dirty:
            assert all(x > 0 for x in diff)
        else:
            assert diff == (0, 0, 0)


if __name__ == "__main__":
    main()
