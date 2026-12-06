#!/usr/bin/env python3
"""Exact QFN tree certificates and independent small-instance oracles.

Run with python3 (3.10+). --llaminar DIR also checks the numerical inputs
against the checkout. No model, GPU, timing loop or third-party package
is needed. Rates are expected eligible state rows per second under explicit
cost hypotheses. All comparisons, including the rate tables, use rationals.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from pathlib import Path
import json
import re
from struct import pack, unpack


# costAt(1..15), ceil median original-TRAIN microseconds per physical run.
GREEDY = (33853, 38657, 44485, 50678, 54652, 59379, 64089, 72849, 76018,
          81652, 85536, 90843, 95966, 101074, 104359)
STOCHASTIC = (34022, 38758, 44734, 50902, 54971, 59622, 64427, 73224, 76427,
              82064, 86158, 91538, 96474, 101630, 104715)
# SM86 grouped GDN Q6_Q8, QSA Q6Fast and HCFFN ShardQ45a.
# Integer tenths of a microsecond per benchmarked component invocation.
SM86 = {1: (1311, 1198, 2222), 4: (1812, 1536, 2796),
        8: (3052, 2437, 3891), 16: (5663, 4280, 6052)}
# UD-IQ1_S TP2 roofline, M1/M8/M16, integer microseconds at the 85% target.
IQ1S_TARGET = {1: 7250, 8: 12600, 16: 17980}


def words(alphabet, depth):
    return [''.join(chars) for chars in product(alphabet, repeat=depth)]


def prefix_masses(law):
    mass = Counter()
    for path, weight in law.items():
        for depth in range(1, len(path) + 1):
            mass[path[:depth]] += weight
    return mass


def iid_binary(p, height):
    return {w: p**w.count('a') * (1-p)**w.count('b') for w in words('ab', height)}


def gain(tree, mass):
    return sum((mass[u] for u in tree), F(0))


def endpoint(path, tree):
    """The deepest surviving prefix, with '' for the condition."""
    for size in range(len(path), 0, -1):
        if path[:size] in tree:
            return path[:size]
    return ''


def subtrees(nodes):
    """Enumerate ideals independently of their weights."""
    trees = [frozenset()]
    for u in sorted(nodes, key=lambda v: (len(v), v)):
        trees += [t | {u} for t in trees if len(u) == 1 or u[:-1] in t]
    return trees


def verify_prefix_and_information():
    laws = [iid_binary(F(1, 2), 3), iid_binary(F(3, 5), 3), iid_binary(F(1), 3)]
    weights = (3, 1, 5, 1, 2, 6, 1, 1)
    laws.append(dict(zip(words('ab', 3), (F(w, sum(weights)) for w in weights))))
    trees = subtrees(prefix_masses(laws[0]))
    assert len(trees) == 676
    optimal = []
    for law in laws:
        mass = prefix_masses(law)
        ranked = sorted(mass, key=lambda v: (-mass[v], len(v), v))
        best = [frozenset(ranked[:b]) for b in range(len(ranked) + 1)]
        optimal.append(best)
        by_size = defaultdict(list)
        for tree in trees:
            score = gain(tree, mass)
            by_size[len(tree)].append(score)
            assert score == sum(p * len(endpoint(w, tree)) for w, p in law.items())
            frontier = [u for u in ranked if u not in tree and (len(u) == 1 or u[:-1] in tree)]
            leaves = [u for u in tree if not any(u+c in tree for c in 'ab')]
            swap = bool(leaves and frontier and max(mass[u] for u in frontier)
                        > min(mass[u] for u in leaves))
            assert swap == (score < gain(best[len(tree)], mass))
            collisions = []
            for d in range(1, 4):
                level = [u for u in tree if len(u) == d]
                collision = sum(mass[u]**2 for u in words('ab', d))
                coverage = gain(level, mass)
                assert coverage <= 1 and coverage**2 <= len(level) * collision
                collisions.append(collision)
            assert score**2 <= len(tree) * sum(collisions)
        for b, scores in by_size.items():
            assert best[b] in trees and max(scores) == gain(best[b], mass)

    for law, best_p in zip(laws, optimal):
        for draft, best_q in zip(laws, optimal):
            p, q = prefix_masses(law), prefix_masses(draft)
            tv = [sum(abs(p[u] - q[u]) for u in words('ab', d)) / 2 for d in range(1, 4)]
            assert tv == sorted(tv)
            # Complete the draft kernel by a fair coin at a null draft prefix.
            previous_tv = F(0)
            for d, distance in enumerate(tv, start=1):
                weighted_error = F(0)
                for u in words('ab', d-1):
                    pp = p[u] if u else F(1)
                    qq = q[u] if u else F(1)
                    if pp:
                        draft_a = q[u+'a']/qq if qq else F(1, 2)
                        weighted_error += pp*abs(p[u+'a']/pp - draft_a)
                assert distance <= previous_tv + weighted_error
                previous_tv = distance
            for tree in trees:
                h = max(map(len, tree), default=0)
                assert abs(gain(tree, p) - gain(tree, q)) <= sum(tv[:h])
            for oracle, proposed in zip(best_p, best_q):
                h = max(map(len, oracle | proposed), default=0)
                assert gain(oracle, p) - gain(proposed, p) <= 2 * sum(tv[:h])
    for j in range(50, 101):
        p = F(j, 100)
        assert (p*p >= 1-p) == ((2*p+1)**2 >= 5)
        for b in (2, 3, 7, 15):
            # Every legal first alternative on the all-a chain, plus its extension.
            frontier = [p**i*(1-p) for i in range(b)] + [p**(b+1)]
            assert (max(frontier) <= p**b) == (1-p <= p**b)
    assert F(3, 5)**2 < 1-F(3, 5) and F(5, 8)**2 > 1-F(5, 8)
    # Price error and draft error in one comparison. A fork may cost 10% more.
    rho = F(11, 10)
    chain, fork = {'a', 'aa'}, {'a', 'b'}
    fair = prefix_masses(iid_binary(F(1, 2), 2))
    def margin(mass):
        return 1 + gain(fork, mass) - rho*(1 + gain(chain, mass))
    assert margin(fair) == F(3, 40) and margin(fair)/rho == F(3, 44)
    for j in range(101):
        target = prefix_masses(iid_binary(F(j, 100), 2))
        error = F(0)
        for d in (1, 2):
            level = words('ab', d)
            weights = [int(w in fork) - rho*int(w in chain) for w in level]
            tv_d = sum(abs(target[w]-fair[w]) for w in level)/2
            assert max(weights)-min(weights) == rho
            error += (max(weights)-min(weights))*tv_d
        assert abs(margin(target)-margin(fair)) <= error
        if margin(fair) > error:
            assert margin(target) > 0
    print(f"[OK] Topology, collision and TV inequalities on {len(trees)} trees, four laws")


def ceil_div(n, r):
    return (n + r - 1) // r


def bucket(rows):
    return max(2, 1 << (rows - 1).bit_length())


def improves(reward, latency, extra_reward, extra_time):
    return extra_reward * latency > reward * extra_time


def verify_tiles_and_routes():
    for r in (2, 4, 8):
        for b in range(1, 16):
            m = b+1
            slack = r * ceil_div(m, r) - m
            assert 0 <= slack < r and ceil_div(m+slack+1, r) == ceil_div(m, r)+1
            assert all(ceil_div(m+j, r) == ceil_div(m, r) for j in range(slack+1))
            assert bucket(m) in (2, 4, 8, 16) and m <= bucket(m) < 2*m
            for j in range(1, 16-b):
                tau = 5 + 3*ceil_div(m, r) + F(m, 7)
                delta = 3*(ceil_div(m+j, r)-ceil_div(m, r)) + F(j, 7)
                reward, g = F(3, 2), F(j, 6)
                assert improves(reward, tau, g, delta) == ((reward+g)/(tau+delta) > reward/tau)
    # One purchase loses but four equal gains in the newly opened tile win.
    assert not improves(2, 10, F(1, 8), 2) and improves(2, 10, F(4, 8), 2)

    base = set(range(10))
    cases = [base, set(range(2, 12)), set(range(10, 20)), set(range(502, 512))]
    for schedule in product(cases, repeat=4):
        seen, counts, repeated = set(), Counter(), 0
        for routes in schedule:
            repeated += len(seen & routes)
            counts.update(routes)
            seen |= routes
        assert len(seen) == 40-repeated == 40-sum(c-1 for c in counts.values())
        for r in (2, 4, 8):
            visits = sum(ceil_div(n, r) for n in counts.values())
            assert len(seen) <= visits <= 40
            for new in cases:
                after = counts.copy()
                after.update(new)
                change = sum(ceil_div(n, r) for n in after.values())-visits
                assert change == sum(counts[e] % r == 0 for e in new)
    g, reward, tau, fixed, price = F(1, 5), 2, 10, F(1, 4), F(1, 8)
    assert improves(reward, tau, g, fixed+2*price)
    assert not improves(reward, tau, g, fixed+10*price)
    # A fully overlapping expert row can still open ten weighted panel visits.
    packed = Counter({e: 4 for e in base})
    weights = {e: 2+e for e in base}
    assert sum(weights[e] for e in base if packed[e] % 4 == 0) == 65
    assert len(base - packed.keys()) == 0
    print("[OK] Tile, bucket, lookahead and 10-of-512 expert-panel certificates")


def tree_work(tree, period, initial_phase):
    """Execute eager forks and advance the phase from each node's actual parent."""
    def visit(prefix, phase):
        children = [u for u in tree if u[:-1] == prefix]
        copies = max(0, len(children)-1)
        flushes = 0
        for u in children:
            next_phase = (phase+1) % period
            sub_copies, sub_flushes = visit(u, next_phase)
            copies += sub_copies
            flushes += (next_phase == 0) + sub_flushes
        return copies, flushes
    return visit('', initial_phase)


def verify_gdn():
    trees = subtrees(prefix_masses(iid_binary(F(1, 2), 3)))
    trees.extend([frozenset('a'*d for d in range(1, 16)),
                  frozenset('b'*d for d in range(1, 9)) | {'a', 'ba'}])
    for tree in trees:
        parents = {u[:-1] for u in tree}
        leaves = len(tree - parents)
        height = max(map(len, tree), default=0)
        frontier = {''}
        rounds = 0
        while next_level := {u for u in tree if u[:-1] in frontier}:
            rounds += 1
            frontier = next_level
        assert rounds == height and len(tree & parents) == len(tree)-leaves
        for phase in range(8):
            copies, flushes = tree_work(tree, 8, phase)
            assert copies == max(0, leaves-1)
            assert flushes == sum(sum(len(u) == d for u in tree)
                                  for d in range(8-phase, height+1, 8))
            assert (flushes == 0) == (height < 8-phase)

    early = {'a', 'b', 'c', 'ax', 'axu', 'axv', 'axw'}
    neck = {'a', 'ax', 'ay', 'az', 'axu', 'axv', 'axw'}
    law = {'axu': F(2, 15), 'axv': F(2, 15), 'axw': F(2, 15), 'ayy': F(1, 5),
           'azz': F(1, 5), 'bbb': F(1, 10), 'ccc': F(1, 10)}
    mass = prefix_masses(law)
    assert (1+gain(early, mass), 1+gain(neck, mass)) == (F(14, 5), 3)
    for phase, expected in ((0, (0, 0)), (6, (1, 3)), (7, (3, 1))):
        work = [tree_work(t, 8, phase) for t in (early, neck)]
        assert work == [(4, expected[0]), (4, expected[1])]
        print(f"CPU P=8 phi={phase}  B=7  early/neck flushes={expected}  rewards=14/5,3")
    for base in (26, 27, 28):
        early_rate, neck_rate = F(14, 5*(base+1)), F(3, base+3)
        assert (neck_rate > early_rate) == (base > 27)
        assert (neck_rate == early_rate) == (base == 27)

    # [key, value] matrix storage. Compare every output against an actual update.
    state = ((F(2), F(-1)), (F(1, 3), F(4, 7)))
    key, query, value = (F(3, 5), F(4, 5)), (F(-1, 4), F(2, 7)), (F(2), F(5))
    def action(matrix, vector):
        return [sum(x*y for x, y in zip(column, vector)) for column in zip(*matrix)]
    for decay, beta in product((F(0), F(3, 5), F(1)), repeat=2):
        corr = [beta*(v-decay*t) for v, t in zip(value, action(state, key))]
        updated = [[decay*x+k*c for x, c in zip(row, corr)] for row, k in zip(state, key)]
        eta = beta * sum(k*q for k, q in zip(key, query))
        adjusted = [decay*(q-eta*k) for q, k in zip(query, key)]
        assert action(updated, query) == [x+eta*v for x, v in zip(action(state, adjusted), value)]
    def f32(x):
        return unpack('f', pack('f', x))[0]
    assert f32(1 + f32(2**-25 - 1)) == 0 and f32(2**-25) > 0
    print("[OK] GDN leaf readout, FP32 witness, eager copies, phase boundaries and draft span")


def counts_valid(d, runs, accepted, zero, full):
    if not (1 <= d <= 15 and runs > 0 and 0 <= zero <= runs and 0 <= full <= runs-zero):
        return False
    n, interior = runs-zero-full, accepted-d*full
    if d == 1:
        return n == 0 and accepted == full
    return n <= interior <= (d-1)*n


def progress_interval(d, k, runs, accepted, zero, full):
    """Validated mathematical translation of evaluateMTPPrefixSurvivalScore."""
    if not (1 <= k <= 15 and counts_valid(d, runs, accepted, zero, full)):
        raise ValueError("invalid geometry or population")
    n, interior = runs-zero-full, accepted-d*full
    lo = hi = accepted
    if k > d:
        hi += (k-d)*full
    elif k < d:
        if d == 2:
            lo = hi = full+n
        else:
            q, rem = divmod(interior-n, d-2)
            lo = k*full+n+q*(k-1)+min(rem, k-1)
            hi = k*full+min(interior, k*n)
    return runs+lo, runs+hi


def include(extrema, key, lo, hi):
    if key in extrema:
        old_lo, old_hi = extrema[key]
        lo, hi = min(lo, old_lo), max(hi, old_hi)
    extrema[key] = lo, hi


def verify_survival():
    # A latent length 15 also represents every longer continuation. Enumerating
    # these lengths first is independent of either direction's endpoint formula.
    cells = 0
    for runs in range(1, 5):
        levels = range(1, 16)
        observed = {d: {} for d in levels}
        for latent in combinations_with_replacement(range(16), runs):
            totals = [sum(min(x, k) for x in latent) for k in levels]
            for d, a in zip(levels, totals):
                key = (a, latent.count(0), sum(x >= d for x in latent))
                for k, t in zip(levels, totals):
                    include(observed[d], (*key, k), runs+t, runs+t)
        for d in levels:
            for (a, z, f, k), bounds in observed[d].items():
                assert bounds == progress_interval(d, k, runs, a, z, f), (d, k, runs, a, z, f)
                cells += 1
            for a, z, f in product(range(runs*d+1), range(runs+1), range(runs+1)):
                assert counts_valid(d, runs, a, z, f) == ((a, z, f, d) in observed[d])
    max_runs = 2**32-1
    assert progress_interval(1, 15, max_runs, max_runs, 0, max_runs) == (2*max_runs, 16*max_runs)
    # d=6, n=3, S=9. Interior witnesses (1,3,5) and (3,3,3).
    assert progress_interval(6, 3, 5, 15, 1, 1) == (15, 17)
    print(f"[OK] Both sharp progress endpoints in {cells} evidence/depth cells, d,k=1..15")


def pruned_extrema(pairs, runs, height):
    """DP keyed by (A,Z,F) after each run. Pairs are feasible (old,new) lengths."""
    bounds = {(0, 0, 0): (0, 0)}
    for _ in range(runs):
        nxt = {}
        for (a, z, f), (lo, hi) in bounds.items():
            for old, new in pairs:
                include(nxt, (a+old, z+(old == 0), f+(old == height)), lo+new, hi+new)
        bounds = nxt
    return bounds


def verify_pruning():
    original = {'a', 'aa', 'aaa', 'ab', 'b', 'ba'}
    paths = words('ab#', 3)
    for retained in subtrees(original):
        pairs = set()
        for word in paths:
            end = endpoint(word, original)
            new = endpoint(word, retained)
            assert endpoint(end, retained) == new
            pairs.add((len(end), len(new)))
        bounds = pruned_extrema(pairs, 3, 3)
        actual = {}
        # Enumerate actual path triples up to permutation, then group their scores.
        outcomes = [(len(endpoint(p, original)), len(endpoint(p, retained))) for p in paths]
        for triple in combinations_with_replacement(outcomes, 3):
            lengths, scores = zip(*triple)
            key = (sum(lengths), lengths.count(0), lengths.count(3))
            include(actual, key, sum(scores), sum(scores))
        assert actual == bounds
    for d in range(1, 8):
        for k in range(1, d+1):
            pairs = {(x, min(x, k)) for x in range(d+1)}
            for (a, z, f), (lo, hi) in pruned_extrema(pairs, 4, d).items():
                assert (4+lo, 4+hi) == progress_interval(d, k, 4, a, z, f)
    print("[OK] Counterfactual subtree extrema and reduction to chain truncation")


def fair_rewards(b):
    # At binary level j there are 2**j atoms of mass 2**-j.
    tree = F(1)
    remaining, d = b, 1
    while remaining:
        take = min(remaining, 2**d)
        tree += F(take, 2**d)
        remaining -= take
        d += 1
    return 2-F(1, 2**b), tree


def verify_costs():
    print("MI50 TP4 exact-row price proxy, fair binary paths. Rates = verified rows/s")
    print(" B  chain R  tree R   greedy us  greedy chain/tree rates   stochastic us  stochastic chain/tree rates")
    best = {}
    for b in range(1, 16):
        chain, tree = fair_rewards(b)
        row = []
        for label, costs in (('greedy', GREEDY), ('stochastic', STOCHASTIC)):
            c = costs[b-1]
            rates = [10**6*r/c for r in (chain, tree)]
            for name, rate in zip(('chain', 'tree'), rates):
                key = label, name
                if key not in best or rate > best[key][0]:
                    best[key] = rate, b
            row.append(f"{c:6}   {rates[0]}  {rates[1]}")
        print(f"{b:2}  {str(chain):>11}  {str(tree):>5}   {row[0]}    {row[1]}")
    assert all(b == 2 for _, b in best.values())
    for label in ('greedy', 'stochastic'):
        assert best[label, 'tree'][0] / best[label, 'chain'][0] == F(8, 7)
    assert fair_rewards(7)[1]/fair_rewards(5)[1] == F(25, 22)
    print("gfx1100 M6->M8 fair-tree rate gain iff time ratio < 25/22")

    print("SM86 TP2 component compute proxy, 36 GDN + 12 QSA + 48 HCFFN")
    print(" M     us       chain rows/s      tree rows/s      speed ratio      overhead to tie (us)")
    tree_rates = {}
    for m, (gdn, qsa, ffn) in SM86.items():
        c = F(36*gdn + 12*qsa + 48*ffn, 10)
        chain, tree = fair_rewards(m-1)
        headroom = c*(tree/chain-1)
        assert tree/(c+headroom) == chain/c
        tree_rates[m] = tree/c
        print(f"{m:2}  {str(c):>8}    {10**6*chain/c}    {10**6*tree/c}    {tree/chain}    {headroom}")
        if m == 8:
            assert c == F(162942, 5) and tree/chain == F(80, 51)
    assert max(tree_rates, key=tree_rates.get) == 4
    print("SM86 UD-IQ1_S 85% roofline target scenario (separate denominator)")
    for m, c in IQ1S_TARGET.items():
        chain, tree = fair_rewards(m-1)
        print(f"M={m:2}  us={c:5}  chain={10**6*chain/c}  tree={10**6*tree/c} rows/s")
    assert fair_rewards(7)[1] * IQ1S_TARGET[16] > fair_rewards(15)[1] * IQ1S_TARGET[8]
    print("[OK] Checked-in price scenarios and exact break-even margins")


def classify(lo, hi, incumbent, old_cost, new_cost):
    """Classify validated evidence for a candidate distinct from the incumbent."""
    if hi * old_cost <= incumbent * new_cost:
        return 'Dominated'
    if lo * old_cost > incumbent * new_cost:
        return 'Supported'
    return 'Unresolved'


def verify_recorded_windows():
    # First consumed TRAIN Python windows, both at d=5. Only replay the
    # same-input scores. These are histogram observations of the served chain.
    for costs, a, z, f, k, expected in (
            (GREEDY, 8, 0, 1, 1, 'Supported'), (GREEDY, 8, 0, 1, 4, 'Dominated'),
            (STOCHASTIC, 13, 1, 2, 6, 'Unresolved')):
        lo, hi = progress_interval(5, k, 4, a, z, f)
        ratio = [F(v*costs[4], (4+a)*costs[k-1]) for v in (lo, hi)]
        assert classify(lo, hi, 4+a, costs[4], costs[k-1]) == expected
        print(f"TRAIN Python A/Z/F={a}/{z}/{f}  5->{k}  V=[{lo},{hi}]  "
              f"score ratio=[{ratio[0]},{ratio[1]}]  {expected}")
    assert classify(5, 6, 3, 1, 2) == 'Dominated'
    assert classify(6, 7, 3, 1, 2) == 'Unresolved'


def verify_sources(root):
    hdr = (root / 'src/v2/execution/mtp/MTPDepthCostProfile.h').read_text()
    rows = [(int(d), int(c)) for d, c in re.findall(r'case (\d+):return (\d+);', hdr)]
    assert rows == list(enumerate(GREEDY, 1)) + list(enumerate(STOCHASTIC, 1))
    doc = (root / 'docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md').read_text()
    for j, tag in enumerate(('GDN (Q6_Q8)', 'QSA (Q6Fast)', 'HCFFN (ShardQ45a)')):
        line = next(line for line in doc.splitlines() if f'VERIFIER_{tag}' in line)
        found = {int(m): 10*F(t) for m, t in re.findall(r'M=(\d+): ([0-9.]+) µs', line)}
        assert found == {m: components[j] for m, components in SM86.items()}
    line = next(line for line in doc.splitlines() if line.startswith('| `UD-IQ1_S`')
                and 'ALU' in line)
    targets = [F(x)*1000 for x in re.findall(r'\*\*`([0-9.]+) ms`\*\*', line)]
    assert targets[1:] == list(IQ1S_TARGET.values())
    fixture = (root / 'tests/v2/unit/mtp/fixtures/MTPDepthTraceSurvivalRecorded.h').read_text()
    for name, accepted, zero, full in (('Greedy', 8, 0, 1), ('Stochastic', 13, 1, 2)):
        record = re.search(r'k' + name + r'TrainPythonExpected = R"MTPV3\((.*?)\)MTPV3"',
                           fixture, re.DOTALL)
        windows = json.loads(record[1])['windows']
        row = dict(zip(windows['columns'], windows['rows'][0]))
        fields = ('old_depth', 'runs', 'accepted', 'zero', 'full')
        assert tuple(row[field] for field in fields) == (5, 4, accepted, zero, full)
    print("[OK] The two price tables and both recorded windows match their sources")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--llaminar', type=Path, help='also check the numerical source snapshots')
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so the verification assertions execute")
    if args.llaminar:
        verify_sources(args.llaminar)
    verify_prefix_and_information()
    verify_tiles_and_routes()
    verify_gdn()
    verify_survival()
    verify_pruning()
    verify_recorded_windows()
    verify_costs()
    print("ALL QFN MTP TREE CHECKS PASSED (0 failures)")


if __name__ == '__main__':
    main()
