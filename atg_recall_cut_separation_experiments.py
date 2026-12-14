# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under Apache 2.0 license as described in the file LICENSE.
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/Llaminar/ml-research

"""Independent finite checks for MLResearch.ATGRecallCutSeparation.

Python 3.10+, standard library only. All algebra and counts are exact.
Only the final comparisons of base-two logarithms use floating point.
"""

from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import comb, factorial, isclose, log2


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def transpose(a):
    return [list(col) for col in zip(*a, strict=True)]


def multiply(a, b):
    columns = transpose(b)
    return [[dot(row, col) for col in columns] for row in a]


def identity(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def rank(a, p=None):
    """Eliminate over the rationals or over a prime field."""
    if not a:
        return 0
    rows = [list(map(Q, row)) if p is None else [x % p for x in row] for row in a]
    r = 0
    for col in range(len(rows[0])):
        pivot = next((i for i in range(r, len(rows)) if rows[i][col]), None)
        if pivot is None:
            continue
        rows[pivot], rows[r] = rows[r], rows[pivot]
        value = rows[r][col]
        inverse = 1 / value if p is None else pow(value, -1, p)
        for row in rows[r + 1:]:
            if row[col]:
                factor = row[col] * inverse
                for j in range(col, len(row)):
                    row[j] -= factor * rows[r][j]
                    if p is not None:
                        row[j] %= p
        r += 1
    return r


def error_sq(a, b):
    return sum((x - y) ** 2 for u, v in zip(a, b, strict=True)
               for x, y in zip(u, v, strict=True))


def projection(a):
    """Rational Gram-Schmidt without normalizing the orthogonal columns."""
    basis = []
    for col in transpose(a):
        v = list(map(Q, col))
        for u in basis:
            scale = dot(u, v) / dot(u, u)
            v = [x - scale * y for x, y in zip(v, u, strict=True)]
        if any(v):
            basis.append(v)
    return [[sum(u[i] * u[j] / dot(u, u) for u in basis)
             for j in range(len(a))] for i in range(len(a))]


def verify_service():
    tables = 0
    for q, k, c in [(1, 3, 2), (2, 0, 3), (3, 3, 0), (2, 2, 1), (2, 2, 2), (2, 3, 1), (3, 2, 1)]:
        words = list(product(range(q), repeat=k * c))
        size = len(words)
        for pi in permutations(range(k)):
            indices = [key * c + h for key in pi for h in range(c)]
            outputs = [tuple(word[i] for i in indices) for word in words]
            service = [[int(y == z) for z in words] for y in outputs]
            assert multiply(service, transpose(service)) == identity(size)
            assert multiply(transpose(service), service) == identity(size)
            assert rank(service) == size == q ** (k * c)
            # Truncating rows factors through exactly q^s states in the linear table.
            for s in range(k * c + 1):
                width = q ** s
                approx = multiply([row[:width] for row in identity(size)], service[:width])
                delta_sq = Q(error_sq(approx, service), size)
                assert rank(approx) == width == (1 - delta_sq) * size
                if approx == service and q >= 2:
                    assert s >= k * c
            # Every encoder on small domains is tested for a consistent decoder.
            if size <= 4:
                for states in range(size + 2):
                    exact_count = 0
                    for enc in product(range(states), repeat=size):
                        decoder = dict(zip(enc, outputs, strict=True))
                        exact = [decoder[state] for state in enc] == outputs
                        assert exact == (len(set(enc)) == size)
                        if exact:
                            assert states >= q ** (k * c)
                            exact_count += 1
                    assert exact_count == factorial(size) * comb(states, size)
            tables += 1
    return tables


def verify_geometry():
    examples = 0
    for r in range(8):
        eye = identity(r)
        perm = eye[1:] + eye[:1]
        for s in range(r + 1):
            for subset in combinations(range(r), s):
                trunc = [[int(i == j and i in subset) for j in range(r)] for i in range(r)]
                assert rank(trunc) == s
                assert error_sq(trunc, eye) == r - s
                if r:
                    assert error_sq(trunc, eye) == (1 - Q(s, r)) * r
                routed = multiply(perm, trunc)
                assert rank(routed) == s and error_sq(routed, perm) == r - s
                if 0 < s <= r:
                    gamma_sq = Q(s * s, s * r)
                    assert gamma_sq == 1 - Q(error_sq(routed, perm), r)
                    assert isclose(log2(s), log2(r) + log2(gamma_sq), abs_tol=1e-12)
            if s:
                enc = [[Q(((i + 3) * (j + 1)) % 7 - 3, 5) for j in range(r)]
                       for i in range(s)]
                dec = [[int(i == j) - int(i == j + 1) for j in range(s)] for i in range(r)]
                x = multiply(dec, enc)
                factor = multiply([row[:s] for row in perm], eye[:s])
                assert (factor == perm) == (s == r)
            else:
                x = [[0] * r for _ in range(r)]
            # The projector and rank use independent algorithms.
            for a in (x, multiply(perm, x)):
                p = projection(a)
                d = rank(a)
                assert transpose(p) == p and multiply(p, p) == p and multiply(p, a) == a
                assert sum(p[i][i] for i in range(r)) == d <= s
                assert error_sq(a, eye) == r - d + error_sq(a, p)
                for target in (eye, perm):
                    assert r - error_sq(a, target) <= d
                    if a == target:
                        assert r <= s
                examples += 1
    # Vectorized tensors, including collinear and nearly orthogonal approximations.
    for y in ((1, 0, 0), (1, 2, -1), (1, 1, 1)):
        for v in product(range(-4, 5), repeat=3):
            x = tuple(Q(a, 2) for a in v)
            delta_sq = sum((a - b) ** 2 for a, b in zip(x, y, strict=True)) / dot(y, y)
            if delta_sq >= 1:
                continue
            gamma_sq = dot(x, y) ** 2 / (dot(x, x) * dot(y, y))
            assert 0 < gamma_sq <= 1 and 1 - gamma_sq <= delta_sq
            for diameter in (0, 1, 3):
                w = 7
                # Take the least P allowed by the explicit correlation premise.
                price = w - diameter * log2(1 / gamma_sq)
                assert price + 1e-12 >= w + diameter * log2(1 - delta_sq)
    return examples


def field_apply(matrix, x, q):
    return tuple(dot(row, x) % q for row in matrix)


def graph_profile(a, q):
    """Enumerate graph words and both projections, including the two trivial cuts."""
    n = len(a)
    code = {(x, field_apply(a, x, q)) for x in product(range(q), repeat=n)}
    assert len(code) == q ** n
    profile = []
    bits = 0.0
    for j in range(n + 1):
        prefix = {(x[:j], y[:j]) for x, y in code}
        suffix = {(x[j:], y[j:]) for x, y in code}
        cross = [row[:j] for row in a[j:]]
        local = [row[j:] for row in a[j:]]
        image = {field_apply(cross, x, q) for x, _ in prefix}
        independent = set()
        for x, y in suffix:
            local_response = field_apply(local, x, q)
            residual = tuple((v - z) % q for v, z in zip(y, local_response, strict=True))
            independent.add((x, residual))
        assert independent == set(product(product(range(q), repeat=n - j), image))
        d = rank(cross, q)
        assert len(prefix) == q ** j and len(image) == q ** d
        assert len(suffix) == len(independent) == q ** (n - j + d)
        states = Q(len(prefix) * len(suffix), len(code))
        assert states == q ** d and isclose(log2(states), d * log2(q))
        if 0 < j < n:
            profile.append(d)
            bits += log2(states)
    assert isclose(bits, log2(q) * sum(profile), abs_tol=1e-12)
    return profile


def verify_graphs():
    checked = 0
    # Every weakly causal square map at these sizes, including all strict ones.
    for q, limit in ((2, 4), (3, 3), (5, 2)):
        for n in range(limit + 1):
            positions = [(i, j) for i in range(n) for j in range(i + 1)]
            for entries in product(range(q), repeat=len(positions)):
                a = [[0] * n for _ in range(n)]
                for (i, j), value in zip(positions, entries, strict=True):
                    a[i][j] = value
                graph_profile(a, q)
                checked += 1
        # A strictly lower anti-diagonal attains every maximal cut rank at once.
        for n in range(1, 7 if q == 2 else 5):
            a = [[int(i > j and i + j == n - 1) for j in range(n)] for i in range(n)]
            assert graph_profile(a, q) == [min(j, n - j) for j in range(1, n)]
    for n in range(257):
        assert sum(min(j, n - j) for j in range(1, n)) == n * n // 4
    for q in (2, 3, 5):
        for rho, gain in product(range(q), repeat=2):
            n = 5
            a = [[pow(rho, t - i, q) * gain % q if i <= t else 0 for i in range(n)]
                 for t in range(n)]
            for j in range(1, n):
                for i in range(j):
                    for t in range(j, n):
                        assert a[t][i] == rho ** (t - j + 1) * gain * rho ** (j - 1 - i) % q
            assert graph_profile(a, q) == [int(rho * gain != 0)] * (n - 1)
    return checked


def controller(tokens):
    last = {}
    routes = {}
    for t, token in enumerate(tokens):
        previous = last.get(token)
        if previous is not None and previous + 1 < t:
            routes[t] = previous + 1
        last[token] = t
    return routes


def verify_trace(tokens, vocabulary, check_rank=False):
    n = len(tokens)
    routes = controller(tokens)
    assert len(set(routes.values())) == len(routes)
    span = [0] * vocabulary
    occurrences = [[] for _ in range(vocabulary)]
    for t, token in enumerate(tokens):
        occurrences[token].append(t)
        # Backwards search is independent of the table implementation.
        r = next((u for u in range(t - 1, -1, -1) if tokens[u] == token), None)
        if r is None or r + 1 == t:
            assert t not in routes
        else:
            assert routes[t] == r + 1 < t
            assert token not in tokens[r + 1:t]
            span[token] += t - routes[t]
    for v, positions in enumerate(occurrences):
        if positions:
            assert span[v] == positions[-1] - positions[0] - (len(positions) - 1)
    cuts = []
    for j in range(1, n):
        active = [t for t, src in routes.items() if src < j <= t]
        assert len(active) == len({tokens[t] for t in active}) <= vocabulary
        cuts.append(len(active))
        if check_rank:
            # One nonzero scan and a scaled follower, on disjoint coordinates.
            block = [[pow(2, t - i, 5) for i in range(j)] + [0] * j for t in range(j, n)]
            block.extend([[0] * j + [3 * int(routes.get(t) == i) for i in range(j)]
                          for t in range(j, n)])
            assert rank(block, 5) == 1 + len(active)
    distances = sum(t - src for t, src in routes.items())
    assert sum(cuts) == distances == sum(span) <= vocabulary * max(0, n - 1)
    for s, c in ((0, 0), (0, 2), (3, 0), (2, 3)):
        assert sum(s + c * b for b in cuts) == s * max(0, n - 1) + c * distances
    return distances


def verify_routes():
    count = 0
    for vocabulary, limit in ((1, 12), (2, 10), (3, 7), (4, 5)):
        for n in range(limit + 1):
            for word in product(range(vocabulary), repeat=n):
                verify_trace(word, vocabulary, check_rank=n <= 5)
                count += 1
    for period in range(2, 20):
        for n in (*range(42), 64, 127, 256):
            word = tuple(i % period for i in range(n))
            assert verify_trace(word, period) == max(n - period, 0) * (period - 1)
            count += 1
    # An adjacent repetition overwrites the previous match even though it misses.
    assert controller((1, 1, 0, 1, 1, 0, 1)) == {3: 2, 5: 3, 6: 5}
    # Key IDs are disjoint from payload IDs. The plan sees every raw token.
    for order in permutations(range(4)):
        values = (4, 4, 5, 4)
        prefix = tuple(a for k in range(4) for a in (k, values[k])) + (6, 6, 7)
        word = prefix + tuple(a for k in order for a in (k, values[k]))
        plan = controller(word)
        for h, key in enumerate(order):
            t = len(prefix) + 2 * h
            assert controller(word[:t + 1])[t] == plan[t] == 2 * key + 1
            assert word[plan[t]] == word[t + 1]
    return count


def add(a, b):
    return [[x + y for x, y in zip(u, v, strict=True)] for u, v in zip(a, b, strict=True)]


def layer(left, bridge, right):
    return ([row + [0] * len(right) for row in left]
            + [u + v for u, v in zip(bridge, right, strict=True)])


def verify_stack(m, layers):
    n = len(layers[0]) - m if layers else m
    result = identity(m + n)
    ranks = []
    for a in layers:
        c = [row[:m] for row in a[m:]]
        d = [row[m:] for row in a[m:]]
        old_left = [row[:m] for row in result[:m]]
        old_cross = [row[:m] for row in result[m:]]
        result = multiply(a, result)
        cross = [row[:m] for row in result[m:]]
        assert not any(any(row[m:]) for row in result[:m])
        assert cross == add(multiply(c, old_left), multiply(d, old_cross))
        ranks.append(rank(c))
        assert rank(cross) <= rank(old_cross) + ranks[-1]
    target = rank([row[:m] for row in result[m:]])
    r = max(ranks, default=0)
    assert target <= sum(ranks) <= len(layers) * r
    if r:
        assert len(layers) >= (target + r - 1) // r
    else:
        assert target == 0
    return target


def verify_layers():
    verify_stack(0, [])
    scalars = [[[a, 0], [c, d]] for a, c, d in product((-1, 0, 1), repeat=3)]
    for pair in product(scalars, repeat=2):
        verify_stack(1, pair)
    for m, n in ((1, 3), (4, 2), (3, 5), (4, 4)):
        layers = []
        for h in range(6):
            def block(rows, cols):
                return [[((i + 1) * (j + 2) + h) % 5 - 2 for j in range(cols)]
                        for i in range(rows)]

            layers.append(layer(block(m, m), block(n, m), block(n, n)))
            verify_stack(m, layers)
    # Disjoint diagonal bridges with identity side blocks saturate the depth bound.
    for target in range(1, 9):
        for r in range(1, target + 1):
            eye = identity(target)
            layers = []
            for start in range(0, target, r):
                c = [[int(i == j and start <= i < start + r) for j in range(target)]
                     for i in range(target)]
                layers.append(layer(eye, c, eye))
            assert verify_stack(target, layers) == target
            assert len(layers) == (target + r - 1) // r


def orbit(word):
    """Reachable assignments under adjacent key transpositions."""
    seen = {word}
    pending = [word]
    while pending:
        x = pending.pop()
        for i in range(1, len(x)):
            y = x[:i - 1] + (x[i], x[i - 1]) + x[i + 1:]
            if y not in seen:
                pending.append(y)
                seen.add(y)
    return seen


def verify_binding():
    for k in range(11):
        words = list(product((0, 1), repeat=k))
        classes = [[x for x in words if sum(x) == j] for j in range(k + 1)]
        assert [len(group) for group in classes] == [comb(k, j) for j in range(k + 1)]
        for group in classes:
            assert orbit(group[0]) == set(group)
        # Within an orbit a constant full answer matches at most one assignment.
        sequence = Q(sum(x == group[0] for group in classes for x in group), len(words))
        assert sequence == Q(k + 1, 2 ** k)
        assert sequence == sum(Q(comb(k, j), 2 ** k * comb(k, j)) for j in range(k + 1))
        if not k:
            assert sequence == 1
            continue
        formula = sum(Q(comb(k, j) * max(j, k - j), k * 2 ** k) for j in range(k + 1))
        for i in range(k):
            votes = [(sum(x[i] == 0 for x in group), sum(x[i] for x in group))
                     for group in classes]
            for j, (zeros, ones) in enumerate(votes):
                assert k * zeros == comb(k, j) * (k - j) and k * ones == comb(k, j) * j
            # Enumerate all invariant decisions for this query, including either tie break.
            best = max(sum(votes[j][b] for j, b in enumerate(rule))
                       for rule in product((0, 1), repeat=k + 1))
            majority = sum(x[i] == (2 * sum(x) >= k) for x in words)
            assert Q(best, len(words)) == Q(majority, len(words)) == formula
        if k >= 2:
            assert sequence < 1 and formula < 1
        if k == 8:
            assert formula == Q(163, 256) == Q("0.63671875") and sequence == Q(9, 256)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification.")
    print(f"Checked {verify_service()} service tables and {verify_geometry()} rational matrices.")
    print(f"Exhausted {verify_graphs()} causal maps and checked scan and maximal rank profiles.")
    print(f"Verified {verify_routes()} traces, including periodic equality and adjacent misses.")
    verify_layers()
    verify_binding()
    print("Layer ranks and sharp depths passed. Eight-key optima are 163/256 and 9/256.")


if __name__ == "__main__":
    main()

