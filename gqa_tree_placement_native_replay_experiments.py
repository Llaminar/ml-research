#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Batch 28, Track 95. Exact multicast min cuts and a binary32 row replay."""

from collections import deque
from itertools import product, repeat
from math import exp, isfinite
from operator import add, mul
from random import Random
from struct import Struct

SEED = 280095
ROWS, HEADS, DIM, POOLS, TOKENS, TILE = 32, 12, 256, 512, 4, 64
POOL = TOKENS * (DIM * 2 + DIM * 2)
VECTOR = HEADS * DIM * 4
A, B = 0, 1


def minimum_side(size, nets, pins, inside):
    """Dinic on the directed expansion. Terminals are vertices 0 through pins-1."""
    source = size + 2 * len(nets)
    sink = source + 1
    graph = [[] for _ in range(sink + 1)]
    capacity = []
    infinity = 1 + sum(weight for weight, _ in nets)

    def arc(a, b, weight):
        assert weight >= 0
        i = len(capacity)
        graph[a].append((b, i))
        graph[b].append((a, i + 1))
        capacity.extend((weight, 0))

    for i, (weight, endpoints) in enumerate(nets):
        left = size + 2 * i
        arc(left, left + 1, weight)
        for v in endpoints:
            arc(v, left, infinity)
            arc(left + 1, v, infinity)
    assert len(capacity) // 2 == 2 * sum(len(e) for _, e in nets) + len(nets)
    for v in range(pins):
        if v in inside:
            arc(source, v, infinity)
        else:
            arc(v, sink, infinity)

    def send(a, limit):
        if a == sink:
            return limit
        while current[a] < len(graph[a]):
            b, i = graph[a][current[a]]
            if capacity[i] and level[b] == level[a] + 1:
                pushed = send(b, min(limit, capacity[i]))
                if pushed:
                    capacity[i] -= pushed
                    capacity[i ^ 1] += pushed
                    return pushed
            current[a] += 1
        return 0

    flow = 0
    while True:
        level = [-1] * len(graph)
        level[source] = 0
        queue = deque([source])
        while queue:
            a = queue.popleft()
            for b, i in graph[a]:
                if capacity[i] and level[b] < 0:
                    level[b] = level[a] + 1
                    queue.append(b)
        if level[sink] < 0:
            # No residual arc leaves any minimum source side. Thus every such
            # side contains this reachable set, itself a minimum source side.
            side = {v for v in range(size) if level[v] >= 0}
            assert side.intersection(range(pins)) == inside
            assert flow == sum(w for w, e in nets if side.intersection(e) and not side.issuperset(e))
            return flow, side
        current = [0] * len(graph)
        while pushed := send(source, infinity):
            flow += pushed


def place(parent, tasks, nets):
    """One pin per site. Root 0 has no incoming edge. Parents precede children."""
    pins = len(parent)
    size = pins + tasks
    below = [{u} for u in range(pins)]
    for u in reversed(range(1, pins)):
        assert 0 <= parent[u] < u
        below[parent[u]].update(below[u])
    x = [0] * size
    cuts = []
    for u in range(1, pins):
        value, side = minimum_side(size, nets, pins, below[u])
        cuts.append((value, side))
        for v in side:
            x[v] = u  # Later memberships are deeper on this chain.
    assert x[:pins] == list(range(pins))
    for u, (_, side) in enumerate(cuts, 1):
        assert {v for v, site in enumerate(x) if site in below[u]} == side
    return x, cuts


def paths(parent):
    """Bit mask of root edges. XOR cancels the common prefix of two paths."""
    result = [0]
    for u in range(1, len(parent)):
        result.append(result[parent[u]] | (1 << (u - 1)))
    return result


def multicast_plan(nets, x, path):
    """Union the producer-to-consumer routes, charging each edge just once."""
    for weight, (producer, *consumers) in nets:
        used = 0
        for v in consumers:
            used |= path[x[producer]] ^ path[x[v]]
        yield weight, used


def loads(nets, x, path):
    result = [0] * (len(path) - 1)
    for weight, mask in multicast_plan(nets, x, path):
        while mask:
            bit = mask & -mask
            result[bit.bit_length() - 1] += weight
            mask ^= bit
    return result


def exhaustive(parent, prices, tasks, nets):
    """Independent route enumeration also checks the intersection of all minimizers."""
    pins = len(parent)
    path = paths(parent)
    x, cuts = place(parent, tasks, nets)
    best = [float("inf")] * (pins - 1)
    least = [set() for _ in best]
    optimum = float("inf")
    for choices in product(range(pins), repeat=tasks):
        y = (*range(pins), *choices)
        traffic = loads(nets, y, path)
        optimum = min(optimum, sum(map(mul, prices, traffic)))
        for i, value in enumerate(traffic):
            if value <= best[i]:
                side = {v for v, site in enumerate(y) if path[site] & (1 << i)}
                if value < best[i]:
                    best[i], least[i] = value, side
                else:
                    least[i].intersection_update(side)
    assert cuts == list(zip(best, least))
    assert loads(nets, x, path) == best
    assert sum(map(mul, prices, best)) == optimum
    return pins ** tasks


def check_trees():
    rng = Random(SEED)
    cases = 160
    total = 0
    for kind in ("chain", "star", "binary", "two-switch"):
        for _ in range(cases):
            pins = rng.randint(4, 6)
            if kind == "chain":
                parent = [-1, *range(pins - 1)]
            elif kind == "star":
                parent = [-1] + [0] * (pins - 1)
            elif kind == "binary":
                parent = [-1] + [(u - 1) // 2 for u in range(1, pins)]
            else:
                # Compute-capable sites at root and both branches, four GPU leaves.
                parent = [-1, 0, 0, 1, 1, 2, 2]
                pins = len(parent)
            if kind == "two-switch":
                prices = [rng.randint(8, 15), rng.randint(8, 15), 1, 2, 1, 2]
            else:
                prices = [rng.randrange(9) for _ in range(pins - 1)]
            tasks = rng.randint(1, 4)
            nets = []
            for _ in range(rng.randint(3, 12)):
                arity = rng.randint(1, min(6, pins + tasks))
                nets.append((rng.randrange(16), rng.sample(range(pins + tasks), arity)))
            total += exhaustive(parent, prices, tasks, nets)
        print(f"{kind}: {cases}/{cases} exhaustive total, edge and least-side checks")
    print(f"{4 * cases} trees, {total:,} placements, 100% passed")


def accounting():
    z = POOLS * TOKENS
    tiles, rem = divmod(z, TILE)
    assert rem == 0
    leading = 2 * (DIM + DIM) * z
    arith = leading + 2 * z - 1 + (DIM + 2) * (tiles - 1)
    counts = tuple(ROWS * HEADS * n for n in (leading, arith, z + tiles - 1, z - 1))
    assert counts == (805_306_368, 809_950_080, 798_336, 786_048)
    kernels = ROWS * (2 * VECTOR + POOLS * POOL + 4 * POOLS)
    assert kernels == 67_960_832
    assert (kernels + 2 * 512 * POOL, kernels + 2 * 97 * POOL) == (72_155_136, 68_755_456)
    print(f"QK+PV, arithmetic, exp, max = {counts}, row payload {kernels:,} B")


def qfn():
    """IDs 0..510 live at A, 511..1022 at B. ID 511 occurs in every row."""
    assert POOL == 4096 and 2 * VECTOR == 24_576 == 6 * POOL
    assert VECTOR == 3 * POOL and VECTOR // 2 + VECTOR == 18_432 == 9 * POOL // 2
    ids = [range(POOLS) if i < ROWS // 2 else range(POOLS - 1, 2 * POOLS - 1)
           for i in range(ROWS)]
    owners = [A] * (POOLS - 1) + [B] * POOLS
    kv = [(POOL, [owner] + [i + 2 for i, row in enumerate(ids) if j in row])
          for j, owner in enumerate(owners)]
    queries = [(VECTOR, [A, i + 2]) for i in range(ROWS)]
    outputs = [(VECTOR, [i + 2, A]) for i in range(ROWS)]
    nets = kv + queries + outputs
    parent = [-1, A]
    x, cuts = place(parent, ROWS, nets)
    assert x[2:] == [A] * 16 + [B] * 16
    path = paths(parent)
    costs = [loads(nets, y, path)[0] for y in ([A, B] + [A] * ROWS, [A, B] + [B] * ROWS, x)]
    assert costs == [512 * POOL, 703 * POOL, 97 * POOL] == [2_097_152, 2_879_488, 397_312]
    assert costs[2] == cuts[0][0]
    print(f"Uniform A/B and mixed bytes = {costs}, gain {costs[0] / costs[2]:.7f}x")
    return ids, owners, x, list(multicast_plan(nets, x, path))


# A fixed scalar program, vectorized only across independent coordinates.
# Each pack/unpack rounds to binary32, including between multiply and add.
F32 = Struct("<f")
SCORES = Struct(f"<{TILE}f")
LANES = Struct(f"<{DIM}f")
KV = Struct(f"<{2 * DIM}e")


def f32(value):
    return F32.unpack(F32.pack(value))[0]


def accumulate(state, scalar, vector, fmt):
    term = fmt.unpack(fmt.pack(*map(mul, repeat(scalar), vector)))
    if state is None:
        return term
    return fmt.unpack(fmt.pack(*map(add, state, term)))


def online_head(query, tiles):
    """Single split, chronological 64-token tiles, left-to-right reductions."""
    maximum = denominator = numerator = None
    for columns, values in tiles:
        scores = None
        for q, column in zip(query, columns, strict=True):
            scores = accumulate(scores, q, column, SCORES)
        scores = [f32(score / 16) for score in scores]
        block_max = max(scores)
        if maximum is None:
            maximum = block_max
        else:
            updated = max(maximum, block_max)
            scale = f32(exp(f32(maximum - updated)))
            denominator = f32(scale * denominator)
            numerator = accumulate(None, scale, numerator, LANES)
            maximum = updated
        for score, value in zip(scores, values, strict=True):
            weight = f32(exp(f32(score - maximum)))
            denominator = weight if denominator is None else f32(denominator + weight)
            numerator = accumulate(numerator, weight, value, LANES)
    return LANES.pack(*(v / denominator for v in numerator))


def native_row(query, selected, cache):
    """Expand the original ID list, reading only the supplied local cache."""
    tokens = [token for j in selected for token in KV.iter_unpack(cache[j])]
    assert len(tokens) == POOLS * TOKENS
    tiles = []
    for start in range(0, len(tokens), TILE):
        block = tokens[start:start + TILE]
        columns = tuple(zip(*(token[:DIM] for token in block)))
        tiles.append((columns, [token[DIM:] for token in block]))
    return b"".join(online_head(q, tiles) for q in LANES.iter_unpack(query))


def replay(ids, owners, x, plan):
    rng = Random(SEED + 1)
    pools = [b"".join(KV.pack(*(rng.uniform(-2, 2) for _ in range(2 * DIM)))
                      for _ in range(TOKENS)) for _ in owners]
    queries = [b"".join(LANES.pack(*(rng.uniform(-1, 1) for _ in range(DIM)))
                        for _ in range(HEADS)) for _ in ids]
    transferred = 0

    def deliver(index, payload, src, dst):
        nonlocal transferred
        size, mask = plan[index]
        assert len(payload) == size and mask == int(src != dst)
        if mask:
            transferred += size
            return memoryview(payload).tobytes()
        return payload

    cache = [{}, {}]
    for j, owner in enumerate(owners):
        cache[owner][j] = pools[j]
        if plan[j][1]:
            cache[1 - owner][j] = deliver(j, pools[j], owner, 1 - owner)
    assert set(cache[A]) == set(range(POOLS))
    assert set(cache[B]) == set(range(POOLS - 1, 2 * POOLS - 1))
    for i, selected in enumerate(ids):
        site = x[i + 2]
        q = deliver(len(pools) + i, queries[i], A, site)
        reference = native_row(queries[i], selected, pools)
        local = native_row(q, selected, cache[site])
        scheduled = deliver(len(pools) + ROWS + i, local, site, A)
        assert len(scheduled) == VECTOR and scheduled == reference
        assert all(isfinite(v) for (v,) in F32.iter_unpack(scheduled))
    assert transferred == 397_312
    print(f"Replay: {ROWS} x {HEADS} x {DIM} = {ROWS * HEADS * DIM:,} bit-identical FP32 outputs, 0 ULP")


if __name__ == "__main__":
    check_trees()
    accounting()
    replay(*qfn())
