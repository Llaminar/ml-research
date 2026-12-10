"""Track 77. Reproduce the tensor ledger, conditional economics and verifier checks."""
from __future__ import annotations

import json
import struct
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import lcm, prod
from pathlib import Path
from random import Random

PROFILE = Path(__file__).resolve().parent / "docs" / "qfn_live_numerical_profile_q4kxl.json"
BLOCKS = {"Q8_0": (32, 34), "Q6_K": (256, 210), "Q4_0": (32, 18),
          "Q2_0": (64, 18), "F32": (1, 4), "BF16": (1, 2)}
GROUPS = ("routed", "shared", "attn", "hc_replicated", "nextn", "router_idx")
VOCAB, WIDTH = 248320, 2560
PROMPT = (11, 279, 13, 11, 279, 13, 74593)
POLICIES = ("baseline", "shortlist", "q4-top4", "hybrid")


def row_bytes(width, fmt):
    elements, size = BLOCKS[fmt]
    assert width % elements == 0
    return width // elements * size


def group(name):
    if name.startswith("attn_"):
        return "attn"
    if name.endswith("_exps"):
        return "routed"
    if name.endswith("_shexp"):
        return "shared"
    if name.startswith(("hc_", "nextn.hc_")):
        return "hc_replicated"
    if name.startswith("nextn."):
        return "nextn"
    assert name == "ffn_gate_inp" or name.startswith("indexer.")
    return "router_idx"


def ledger(tensors, tp, k=10, fmt="Q8_0"):
    totals = Counter()
    for tensor in tensors:
        name = tensor["name"].removeprefix("blk.48.").removesuffix(".weight")
        family = group(name)
        width, *axes = tensor["dims"]
        if family == "routed":
            assert axes[-1] == 512 and 0 < k <= 512
            axes[-1] = k
        dtype = tensor["type"]
        size = row_bytes(width, fmt if dtype == "Q8_0" else dtype) * prod(axes)
        ranks = tp if dtype == "Q8_0" and family in ("routed", "shared", "attn") else 1
        assert size % ranks == 0
        totals[family] += size // ranks
    return totals


def load_profile():
    with PROFILE.open(encoding="utf-8") as stream:
        profile = json.load(stream, parse_float=F)
    package = profile["package_b_moe_router_experts_lmhead"]
    tensors = package["static_weights"]["mtp_blk48_static"]["tensors"]
    head = package["static_weights"]["lmhead_static"]
    final = package["final_norm_and_lmhead"]
    steps = final["per_step"]
    assert head["shape"] == [VOCAB, WIDTH] and head["dtype"] == "Q8_0"
    assert final["n_total_steps"] == final["all_64_lmhead"]["n_steps"] == len(steps) == 64
    assert final["n_decode_steps"] == 63 and final["final_norm_decode_trajectory"]["n_tokens"] == 64
    assert [r["step"] for r in steps] == list(range(64))
    assert all(r["is_prefill"] == (i == 0) for i, r in enumerate(steps))
    assert all(0 <= r["top1_id"] < VOCAB and 0 <= r["top2_id"] < VOCAB and
               r["top1_id"] != r["top2_id"] and r["top1_logit"] > r["top2_logit"] and
               abs(r["top1_logit"] - r["top2_logit"] - r["margin_d12"]) < F(1, 1000)
               for r in steps)
    assert len({t["name"] for t in tensors}) == len(tensors) == 32
    assert Counter(t["type"] for t in tensors) == {"Q8_0": 19, "BF16": 2, "F32": 11}
    for s in (65536, 32768, 16384, 1024):
        inside = sum(r["top1_id"] < s for r in steps)
        extras = {i for i in PROMPT if i >= s}
        augmented = sum(r["top1_id"] < s or r["top1_id"] in extras for r in steps)
        print(f"ID-range shortlist {s} + {len(extras)} prompt IDs: "
              f"top-1 covered {inside}/64 -> {augmented}/64")
    return tensors, steps


def verify_ledger(tensors):
    reference = ((52224000, 5232640, 52922368, 21099520, 13977600, 8520704),
                 (26112000, 2621440, 26462208, 21099520, 13977600, 8520704),
                 (13056000, 1315840, 13232128, 21099520, 13977600, 8520704))
    for tp, expected in zip((1, 2, 4), reference):
        sizes = ledger(tensors, tp)
        assert tuple(sizes[g] for g in GROUPS) == expected
        print(f"TP{tp} bytes/hop {dict(sizes)} total={sizes.total()}")
    q6 = row_bytes(WIDTH, "Q6_K") * VOCAB
    assert (q6, row_bytes(WIDTH, "Q8_0") * VOCAB) == (521472000, 675430400)
    head15 = 15 * q6 // 2
    block15 = 15 * ledger(tensors, 2).total()
    assert (head15, block15, head15 + block15) == (3911040000, 1481902080, 5392942080)
    assert F(head15 + block15, 2110000000) > F(5, 2)
    print(f"f15 bytes/rank: head={head15} block={block15} sum={head15 + block15}")
    for fmt in ("Q8_0", "Q4_0"):
        for k in (10, 6, 4):
            sizes = [ledger(tensors, tp, k, fmt).total() for tp in (1, 2, 4)]
            # Independent closed form counts Q32 blocks and separately replicated scalars.
            b = BLOCKS[fmt][1]
            assert sizes == [((3*640*2560*(k+1) + 2560*19456)//32*b//tp +
                              (6*10240*320 + 2*10240*4 + 5120*2560)//32*b + 8707072)
                             for tp in (1, 2, 4)]
            print(f"{fmt} top-{k} TP1/2/4 {sizes}")


def expected(p, depth):
    tails = sum(p**i for i in range(depth + 1))
    pmf_mean = sum((i+1)*p**i*(1-p) for i in range(depth)) + (depth+1)*p**depth
    assert tails == pmf_mean and (p == 1 or tails == (1-p**(depth+1))/(1-p))
    return tails


def price(tensors):
    p = F(4, 5)
    cases = [("full", "Q8_0", 10, VOCAB, "Q6_K")]
    cases += [(f"{fmt}/k{k}", fmt, k, VOCAB, "Q6_K")
              for fmt, k in (("Q8_0", 6), ("Q8_0", 4), ("Q4_0", 10),
                             ("Q4_0", 6), ("Q4_0", 4))]
    cases += [(f"{s//1024}K", "Q8_0", 10, s, "Q6_K") for s in (65536, 32768, 16384, 1024)]
    cases += [(fmt+" head", "Q8_0", 10, VOCAB, fmt) for fmt in ("Q4_0", "Q2_0")]
    cases += [("combined", "Q4_0", 4, 32768, "Q6_K")]
    for tp, d, time, head, block in (
        (2, 15, F("24.22"), 15*F("0.3014"), F("3.585")),
        (4, 7, F("16.22"), 7*F("0.1803"), 7*F(ledger(tensors, 4).total(), 723000000)),
    ):
        fixed = time-head-block
        baseline_e = expected(p, d)
        print(f"f{d}: baseline ms={time}, fixed ms={float(fixed):.6f}, "
              "case | head B/rank | ms | strict E retention | tok/s | delta tok/s")
        for label, fmt, k, s, head_fmt in cases:
            head_bytes = s * row_bytes(WIDTH, head_fmt) // tp
            head_ratio = F(head_bytes, VOCAB * row_bytes(WIDTH, "Q6_K") // tp)
            block_ratio = F(ledger(tensors, tp, k, fmt).total(), ledger(tensors, tp).total())
            new_time = fixed + head*head_ratio + block*block_ratio
            new_e = expected(p/2 if s == 1024 else p, d)
            threshold = new_time/time
            rate = 1000*new_e/new_time
            delta = rate - 1000*baseline_e/time
            assert (delta > 0) == (new_e/baseline_e > threshold)
            assert (delta > 0) == ((baseline_e-new_e)/baseline_e < (time-new_time)/time)
            if s == 1024:
                assert delta < 0 and F(VOCAB, s) == F("242.5")
            print(f"{label:10} {head_bytes:>10} {float(new_time):7.3f} "
                  f"{float(100*threshold):7.3f}% ({threshold}) "
                  f"{float(rate):7.2f} {float(delta):+7.2f}")
    e, small = expected(p, 15), expected(p/2, 15)
    print(f"1K coverage 1/2: E={float(e):.6f} -> {float(small):.6f}, "
          f"loss={float(100*(1-small/e)):.3f}%")
    fast, slow = F("1.80")/F("16.61"), F("1.20")/F("16.11")
    assert slow < fast and F("1.78")/F("10.01") > F("1.80")/F("10.50")
    print(f"L_min=1 trap: {float(1000*fast):.2f} -> {float(1000*slow):.2f} tok/s")
    probe, neural, h = F("0.010"), F("0.5404"), F("0.40")
    hybrid = probe+(1-h)*neural
    assert hybrid == h*probe+(1-h)*(probe+neural) < neural
    assert p+h*(F("0.78")-p) == h*F("0.78")+(1-h)*p
    tx, m = F("24.22"), 5
    suffix_time = tx-m*neural
    assert tx == F("16.114")+15*neural
    assert (e/suffix_time)/(e/tx) == tx/suffix_time > 1
    print(f"40% hits: {float(hybrid):.6f} ms/hop; {m} free hits at fixed E: "
          f"{float(suffix_time):.3f} ms, {float(tx/suffix_time):.5f}x")


class SuffixAutomaton:
    """Online end-position classes, with the earliest occurrence for deterministic ties."""

    def __init__(self, tokens=()):
        self.edges = [{}]
        self.link = [-1]
        self.length = [0]
        self.first_end = [-1]
        self.history = []
        self.last = 0
        for token in tokens:
            self.append(token)

    def state(self, length, end, link, edges):
        i = len(self.edges)
        self.edges.append(edges)
        self.link.append(link)
        self.length.append(length)
        self.first_end.append(end)
        return i

    def append(self, token):
        last = self.last
        cur = self.state(self.length[last]+1, len(self.history), 0, {})
        self.history.append(token)
        self.last = cur
        while last != -1 and token not in self.edges[last]:
            self.edges[last][token] = cur
            last = self.link[last]
        if last == -1:
            return
        dest = self.edges[last][token]
        if self.length[last]+1 == self.length[dest]:
            self.link[cur] = dest
            return
        clone = self.state(self.length[last]+1, self.first_end[dest], self.link[dest],
                           self.edges[dest].copy())
        while last != -1 and self.edges[last].get(token) == dest:
            self.edges[last][token] = clone
            last = self.link[last]
        self.link[cur] = self.link[dest] = clone

    def lookup(self, query, minimum=2):
        """Longest query suffix with a recorded successor. Never index provisional tokens."""
        assert minimum >= 1
        state = length = 0
        for token in query:
            while state and token not in self.edges[state]:
                state = self.link[state]
                length = self.length[state]
            state = self.edges[state].get(token, 0)
            length = length+1 if state else 0
        while length >= minimum:
            following = self.first_end[state]+1
            if following < len(self.history):
                return self.history[following]
            state = self.link[state]
            length = self.length[state]
        return None


def check_suffix():
    queries = [q for n in range(5) for q in product(range(2), repeat=n)]
    for history in product(range(2), repeat=5):
        table = SuffixAutomaton(history)
        for query in queries:
            for minimum in (1, 2, 3):
                answer = next((history[i+n] for n in range(len(query), minimum-1, -1)
                               for i in range(len(history)-n) if history[i:i+n] == query[-n:]), None)
                assert table.lookup(query, minimum) == answer
    # A common one-token suffix points to the minority continuation at its earliest occurrence.
    ambiguous = SuffixAutomaton((1, 3, 1, 4, 1, 4, 1, 4, 1, 4))
    assert ambiguous.lookup((1,), 1) == 3
    assert ambiguous.lookup((1,), 2) is None


def fingerprint(prefix):
    value = 77
    for token in prefix:
        value = (value*65599 + token+1) % 2147483647
    return value


def exact_word(x):
    """Nearest-even binary32 from an exact rational, for zero and normal finite fixture values."""
    if x == 0:
        return 0
    a = abs(F(x))
    exponent = a.numerator.bit_length()-a.denominator.bit_length()
    if a < F(2)**exponent:
        exponent -= 1
    significand = round(a * F(2)**(23-exponent))
    if significand == 1 << 24:
        significand //= 2
        exponent += 1
    assert -127 < exponent < 128 and 1 << 23 <= significand < 1 << 24
    return (int(x < 0) << 31) + ((exponent+127) << 23) + significand - (1 << 23)


@dataclass(frozen=True)
class Scores:
    first: int
    second: int
    high: F
    low: F
    floor: F

    def buffer(self, oracle=False):
        def pack(x):
            if oracle:
                return exact_word(x).to_bytes(4, "little")
            return struct.pack("<f", float(x))
        buf = bytearray(pack(self.floor)) * VOCAB
        for i, x in ((self.first, self.high), (self.second, self.low)):
            buf[4*i:4*i+4] = pack(x)
        return buf

    def native_choice(self):
        high, low, floor = (struct.unpack("<f", struct.pack("<f", float(x)))[0]
                            for x in (self.high, self.low, self.floor))
        assert high > low > floor
        return self.first


class Replay:
    """Captured top-two observations on-path, with an explicit completion elsewhere."""

    def __init__(self, steps):
        self.steps = steps
        self.gold = tuple(r["top1_id"] for r in steps)
        rng = Random(77)
        self.weights = [[rng.randrange(-128, 113) for _ in range(32)] for _ in range(12)]

    def scores(self, prefix):
        n = len(prefix)
        row = self.steps[n]
        signature = fingerprint(prefix)
        shift = 0 if tuple(prefix) == self.gold[:n] else 1+signature % (VOCAB-1)
        return Scores((row["top1_id"]+shift) % VOCAB, (row["top2_id"]+shift) % VOCAB,
                      row["top1_logit"], row["top2_logit"], -40-F(signature % 17, 16))

    def proposal(self, prefix, policy, table, counters):
        if policy == "hybrid":
            hit = table.lookup((*PROMPT, *prefix))
            if hit is not None:
                counters["hits"] += 1
                return hit, True
        counters["neural"] += 1
        # Small calibrated fixture: perturb the two measured candidate scores with a
        # signed Q8 expert dot, or round its 32 weights to Q4 and route fewer experts.
        scores = self.scores(prefix)
        rng = Random(fingerprint(prefix))
        ranking = sorted(range(12), key=lambda _: rng.randrange(1 << 30), reverse=True)
        x = [rng.randrange(-2, 3) for _ in range(32)]
        diet = policy == "q4-top4"
        used = ranking[:4 if diet else 10]
        dot = 0
        for expert in used:
            for activation, w in zip(x, self.weights[expert]):
                value = 16*round(F(w, 16)) if diet else w
                dot += activation*value
        error = F(dot, 64*len(used))
        candidates = [(scores.high+error, scores.first), (scores.low-error, scores.second),
                      (scores.floor, 0)]
        if policy == "shortlist":
            candidates = [(value, i) for value, i in candidates if i < 32768 or i in PROMPT]
        return max(candidates, key=lambda pair: (pair[0], -pair[1]))[1], False


def greedy_run(model, policy, depth):
    prefix = []
    table = SuffixAutomaton(PROMPT)
    stats = Counter()
    limit = 7 if depth == "dyn" else depth
    while len(prefix) < len(model.steps):
        hops = min(limit, len(model.steps)-1-len(prefix))
        trial = prefix.copy()
        proposals = []
        for _ in range(hops):
            d, _ = model.proposal(trial, policy, table, stats)
            proposals.append(d)
            trial.append(d)
        # Compute the causal verifier rows along the provisional path, including the bonus.
        batch = [model.scores(trial[:n]) for n in range(len(prefix), len(trial)+1)]
        stats["transactions"] += 1
        for j, row in enumerate(batch):
            token = row.native_choice()
            expected_id = model.gold[len(prefix)]
            assert tuple(prefix) == model.gold[:len(prefix)] and token == expected_id
            reference = model.scores(model.gold[:len(prefix)])
            assert row.buffer() == reference.buffer(oracle=True)
            stats["words"] += VOCAB
            prefix.append(token)
            table.append(token)
            if j == hops:
                stats["bonus"] += 1
                break
            if token != proposals[j]:
                stats["corrections"] += 1
                break
            stats["accepted"] += 1
        if depth == "dyn":
            limit = min(15, limit+2) if j == hops else max(1, j)
    assert tuple(prefix) == model.gold and stats["words"] == 64*VOCAB
    if depth != 0:
        assert stats["accepted"] and stats["corrections"]
    if policy == "hybrid":
        assert stats["hits"] and stats["neural"]
    print(f"greedy {policy:9} D={str(depth):>3} {dict(stats)} ID diffs=0 word diffs=0")
    return tuple(prefix)


def draw(weights, rng):
    """Draw exactly from nonnegative rational weights, including unnormalized residuals."""
    denom = lcm(*(F(w).denominator for w in weights.values()))
    counts = {token: int(w*denom) for token, w in sorted(weights.items())}
    assert min(counts.values()) >= 0 and sum(counts.values()) > 0
    u = rng.randrange(sum(counts.values()))
    for token, count in counts.items():
        if u < count:
            return token
        u -= count
    raise AssertionError("incomplete categorical distribution")


def target_law(model, prefix):
    # Three-outcome stochastic fixture. The first mass uses the published decimal.
    row = model.scores(prefix)
    a = F(model.steps[len(prefix)]["mass_top1"])
    b = min(a/2, (1-a)/2)
    other = next(i for i in range(3) if i not in (row.first, row.second))
    return {row.first: a, row.second: b, other: 1-a-b}


def proposal_law(model, prefix, policy, table, stats, p):
    token, hit = model.proposal(prefix, policy, table, stats)
    if hit:
        return {token: F(1)}
    kept = {i: mass for i, mass in p.items() if policy != "shortlist" or i < 32768 or i in PROMPT}
    total = sum(kept.values())
    if total == 0:
        return {token: F(1)}
    q = {i: mass/(4*total) for i, mass in kept.items()}
    q[token] = q.get(token, 0) + F(3, 4)
    return q


def joint_kernel(p, q):
    """Enumerate standard rejection sampling, indexed by (draft, emitted) IDs."""
    assert sum(p.values()) == sum(q.values()) == 1
    ids = p.keys() | q.keys()
    common = {i: min(p.get(i, 0), q.get(i, 0)) for i in ids}
    z = 1 - sum(common.values())
    residual = {i: p.get(i, 0)-common[i] for i in ids}
    assert sum(residual.values()) == z
    kernel = Counter()
    for d, prob in q.items():
        if prob == 0:
            continue
        accept = min(F(1), F(p.get(d, 0), prob))
        kernel[d, d] = prob*accept
        if z:
            for i, remaining in residual.items():
                kernel[d, i] += prob*(1-accept)*remaining/z
    for i in ids:
        assert sum(kernel[d, i] for d in q) == p.get(i, 0)
        assert sum(kernel[i, v] for v in ids) == q.get(i, 0)
    return kernel, residual


def serial_sample(model):
    rng = Random(24077)
    prefix = []
    for _ in model.steps:
        prefix.append(draw(target_law(model, prefix), rng))
    return tuple(prefix)


def stochastic_run(model, policy, coupled, serial_ids, depth=7):
    # A conditional joint draw can share the serial outcome stream. Forward sampling
    # instead uses independent proposal, acceptance and residual decisions.
    output_rng, rng = Random(24077), Random(7715)
    prefix = []
    table = SuffixAutomaton(PROMPT)
    stats = Counter()
    chain = 0
    while len(prefix) < 64:
        p = target_law(model, prefix)
        if chain == depth:
            emitted = draw(p, output_rng if coupled else rng)
            stats["bonus"] += 1
            chain = 0
        else:
            q = proposal_law(model, prefix, policy, table, stats, p)
            kernel, residual = joint_kernel(p, q)
            if coupled:
                emitted = draw(p, output_rng)
                draft = draw({d: kernel[d, emitted] for d in q}, rng)
            else:
                draft = draw(q, rng)
                a = min(F(1), F(p.get(draft, 0), q[draft]))
                emitted = draft if draw({1: a, 0: 1-a}, rng) else draw(residual, rng)
            assert kernel[draft, emitted] > 0
            if emitted == draft:
                stats["accepted"] += 1
                chain += 1
            else:
                stats["residual"] += 1
                chain = 0
        if coupled:
            serial_prefix = serial_ids[:len(prefix)]
            assert tuple(prefix) == serial_prefix and emitted == serial_ids[len(prefix)]
            assert model.scores(prefix).buffer() == model.scores(serial_prefix).buffer(oracle=True)
        prefix.append(emitted)
        # The suffix index sees committed state only at transaction boundaries.
        if chain == 0 or len(prefix) == 64:
            for token in prefix[len(table.history)-len(PROMPT):]:
                table.append(token)
    assert stats["accepted"] and stats["residual"]
    diffs = sum(a != b for a, b in zip(prefix, serial_ids))
    if coupled:
        assert diffs == 0
    mode = "coupled" if coupled else "forward"
    print(f"stochastic {policy:9} {mode:7} exact marginals; residual={stats['residual']:2} "
          f"serial ID diffs={diffs}")


def missing_support():
    p, q = {0: F(1, 2), 1: F(1, 3), 2: F(1, 6)}, {0: F(3, 4), 1: F(1, 4)}
    kernel, residual = joint_kernel(p, q)
    z = sum(residual.values())
    assert 1-z == F(3, 4) <= 1-p[2] and residual[2]/z == F(2, 3)
    truncated = sum(mass for (_, v), mass in kernel.items() if v != 2)
    assert truncated == 1-p[2] == F(5, 6)
    renormalized = {v: sum(kernel[d, v] for d in q)/truncated for v in (0, 1)}
    assert renormalized == {0: F(3, 5), 1: F(2, 5)}
    assert joint_kernel(p, p)[1] == dict.fromkeys(p, 0)
    print(f"zero support: alpha={1-z}, missing residual share={residual[2]/z}, "
          f"truncated emission mass={truncated}")


def main():
    tensors, steps = load_profile()
    verify_ledger(tensors)
    price(tensors)
    check_suffix()
    missing_support()
    model = Replay(steps)
    serial_ids = greedy_run(model, "baseline", 0)
    for policy in POLICIES:
        for depth in (1, 7, 15, "dyn"):
            assert greedy_run(model, policy, depth) == serial_ids
    stochastic_ids = serial_sample(model)
    for policy in POLICIES:
        for coupled in (False, True):
            stochastic_run(model, policy, coupled, stochastic_ids)
    print("All Track 77 checks passed.")


if __name__ == "__main__":
    main()
