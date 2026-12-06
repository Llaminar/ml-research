"""Deterministic Tracks 22 and 23 verification on Python 3.10+.

Host word models, finite serving traces and exact cost ledgers. Run with
assertions enabled. All fixtures are constructed in memory.
"""
import random
import struct
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import lru_cache, reduce
from itertools import combinations, permutations, product
from math import comb, isfinite


F32, U32, HALF = struct.Struct("<f"), struct.Struct("<I"), struct.Struct("<e")
SIGN, MASK = 1 << 31, (1 << 32) - 1


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def bits(x):
    return U32.unpack(F32.pack(x))[0]


def value(word):
    return F32.unpack(U32.pack(word))[0]


def add(x, y):
    return f32(x + y)


def mul(x, y):
    return f32(x * y)


def fold(xs):
    return reduce(add, xs, 0.0)


def passes(n, width):
    return (n + width - 1) // width


def rounded_word(x, negative_zero=False):
    """Round an exact rational once, RN-even, including gradual underflow."""
    sign = SIGN if x < 0 or (x == 0 and negative_zero) else 0
    if not x:
        return sign
    n, d = abs(x.numerator), x.denominator
    exponent = n.bit_length() - d.bit_length()
    if (n << max(0, -exponent)) < (d << max(0, exponent)):
        exponent -= 1
    shift = max(-126, exponent) - 23
    significand = round(F(n << max(0, -shift), d << max(0, shift)))
    if significand < 1 << 23:
        return sign | significand
    exponent = max(-126, exponent)
    if significand == 1 << 24:
        significand >>= 1
        exponent += 1
    if exponent > 127:
        return sign | 0x7f800000
    return sign | ((exponent + 127) << 23) | (significand - (1 << 23))


def fma_word(a, b, acc):
    x, y, z = (F(value(w)) for w in (a, b, acc))
    negative_zero = x * y == z == 0 and bool((a ^ b) & acc & SIGN)
    return rounded_word(x * y + z, negative_zero)


def section(label):
    print(f"\n{label}")


# Track 22. Edges are named by (consumer, port), even for repeated operands.
# Trees use integer leaf labels and (operation, children...) for interior nodes.
def gate(op, args):
    if op == "neg":
        return args[0] ^ SIGN
    if op == "sub":
        return bits(value(args[0]) - value(args[1]))
    assert op == "add"
    return bits(value(args[0]) + value(args[1]))


def serial_tree(tree, inputs):
    if isinstance(tree, int):
        return inputs[tree]
    return gate(tree[0], [serial_tree(t, inputs) for t in tree[1:]])


def compile_tree(tree, inputs, nodes, reference):
    if isinstance(tree, int):
        op, preds = inputs[tree], ()
    else:
        op = tree[0]
        preds = tuple(compile_tree(t, inputs, nodes, reference) for t in tree[1:])
    nodes.append((op, preds))
    reference.append(serial_tree(tree, inputs))
    return len(nodes) - 1


def topo_orders(deps, prefix=()):
    if len(prefix) == len(deps):
        yield prefix
    else:
        for node, preds in enumerate(deps):
            if node not in prefix and all(p in prefix for p in preds):
                yield from topo_orders(deps, prefix + (node,))


def cut_layout(nodes, cuts):
    """Contract uncut tree edges. Give each new fragment a register bank."""
    group = [None] * len(nodes)
    members, deps = [], []
    for node in reversed(range(len(nodes))):
        if group[node] is None:
            group[node] = len(members)
            members.append([])
            deps.append([])
        parent = group[node]
        members[parent].append(node)
        for port, pred in enumerate(nodes[node][1]):
            if (node, port) in cuts:
                group[pred] = len(members)
                deps[parent].append(group[pred])
                members.append([])
                deps.append([])
            else:
                group[pred] = parent
    return group, [block[::-1] for block in members], deps


def wires(nodes, cuts):
    sends = [[] for _ in nodes]
    for node, port in cuts:
        sends[nodes[node][1][port]].append((node, port))
    return sends


def execute(nodes, reference, cuts, sends, owner, order):
    regs, scratch = {}, {}
    for node in order:
        op, preds = nodes[node]
        args = []
        for port, pred in enumerate(preds):
            edge = (node, port)
            if edge in cuts:
                args.append(U32.unpack(scratch.pop(edge))[0])
            else:
                args.append(regs[owner[node], pred])
        word = gate(op, args) if preds else op
        assert word == reference[node] and (owner[node], node) not in regs
        regs[owner[node], node] = word
        for edge in sends[node]:
            scratch[edge] = U32.pack(word)
    assert len(regs) == len(nodes) and not scratch
    return [regs[owner[n], n] for n in range(len(nodes))]


def random_order(nodes, rng):
    waiting = [len(preds) for _, preds in nodes]
    children = [[] for _ in nodes]
    for node, (_, preds) in enumerate(nodes):
        for pred in preds:
            children[pred].append(node)
    ready = [n for n, count in enumerate(waiting) if not count]
    while ready:
        node = ready.pop(rng.randrange(len(ready)))
        yield node
        for child in children[node]:
            waiting[child] -= 1
            if not waiting[child]:
                ready.append(child)


def dag_experiments():
    section("22.1  Canonical binary32 DAGs and edge cuts")
    tree = ("sub", ("add", 0, 1), ("neg", 2))
    inputs = tuple(map(bits, (2**24, 1, -(2**24))))
    nodes, ref = [], []
    root = compile_tree(tree, inputs, nodes, ref)
    assert ref[root] == 0
    edges = [(n, port) for n, (_, preds) in enumerate(nodes) for port in range(len(preds))]
    node_orders = list(topo_orders([p for _, p in nodes]))
    component_runs = node_runs = 0
    for mask in range(1 << len(edges)):
        cuts = {edge for i, edge in enumerate(edges) if mask & (1 << i)}
        group, members, deps = cut_layout(nodes, cuts)
        sends = wires(nodes, cuts)
        assert len(members) == len(cuts) + 1
        for ordering in node_orders:
            execute(nodes, ref, cuts, sends, group, ordering)
            node_runs += 1
        for order in topo_orders(deps):
            issue = [n for g in order for n in members[g]]
            for workers in product(range(2), repeat=len(members)):
                execute(nodes, ref, cuts, sends, [workers[g] for g in group], issue)
                component_runs += 1
    assert component_runs == 3278 and node_runs == 32 * len(node_orders) == 640

    # A shared producer may be transferred on one port and read locally on another.
    shared = [(bits(-1), ()), ("neg", (0,)), ("sub", (1, 1)), ("add", (2, 1))]
    expected = list(map(bits, (-1, 1, 0, 1)))
    for mask in range(32):
        ports = [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1)]
        cuts = {edge for i, edge in enumerate(ports) if mask & (1 << i)}
        execute(shared, expected, cuts, wires(shared, cuts), [0]*4, range(4))

    rng = random.Random(2201)
    larger = ("add", tree, ("sub", ("add", 3, 0), ("neg", 1)))
    data = [tuple(map(bits, (2**24, 1+i, -2**24, i/8))) for i in range(8)]
    live_words = [serial_tree(larger, row) for row in data]
    assert len(set(live_words)) > 1
    gathered = 0
    for batch in range(1, 9):
        for trial in range(32):
            rows = list(range(batch)) + [None] * (1 + trial % 4)
            rng.shuffle(rows)
            nodes, ref, roots = [], [], []
            for row in rows:
                words = data[row] if row is not None else (0x7fc01234,)*4
                roots.append(compile_tree(larger, words, nodes, ref))
            cuts = {(n, port) for n, (_, preds) in enumerate(nodes)
                    for port in range(len(preds)) if rng.getrandbits(1)}
            group, members, _ = cut_layout(nodes, cuts)
            workers = [rng.randrange(4) for _ in members]
            result = execute(nodes, ref, cuts, wires(nodes, cuts), [workers[g] for g in group],
                             random_order(nodes, rng))
            for row, root in zip(rows, roots):
                if row is not None:
                    assert result[root] == live_words[row]
                    gathered += 1
    assert gathered == 1152
    print(f"  All 32 cuts, {node_runs:,} node schedules and {component_runs:,} component placements agree.")
    print(f"  All {gathered:,} permuted live roots match serial M1 at B=1..8 with NaN padding.")


def signed(z, width):
    half = 1 << (width - 1)
    return (z + half) % (2 * half) - half


def width_checks():
    bounds = [k * (-128)**2 for k in (32, 2560)]
    # Decode the largest finite and least subnormal words independently.
    endpoints = ((HALF.unpack(word.to_bytes(2, "little"))[0] for word in (0x7bff, 1)),
                 (value(word << 16) for word in (0x7f7f, 1)),
                 (value(word) for word in (0x7f7fffff, 1)))
    formats = ((11, -14, 15), (8, -126, 127), (24, -126, 127))
    for (p, emin, emax), (largest, smallest) in zip(formats, endpoints, strict=True):
        quantum = F(2)**(emin - (p - 1))
        max_finite = (2 - F(1, 2**(p - 1))) * 2**emax
        coeff = (2**p - 1) << (emax - emin)
        assert F(largest) == max_finite == quantum * coeff and F(smallest) == quantum
        bounds.append(2560 * coeff**2)
    widths = [1 + n.bit_length() for n in bounds]
    assert widths == [21, 27, 93, 535, 567] and signed(0, 1) == 0
    for n, width in zip(bounds, widths):
        assert signed(n, width) == n and signed(-n, width) == -n
        assert signed(n, width - 1) != n and 2**(width - 2) <= n < 2**(width - 1)
    # Exhaust the small signed operand domain and all paired permutations.
    extrema = set()
    for pairs in product(tuple(product(range(-2, 2), repeat=2)), repeat=3):
        terms = tuple(a*b for a, b in pairs)
        extrema.add(sum(terms))
        for x, y, z in permutations(terms):
            assert signed(signed(x+y, 5)+z, 5) == sum(terms)
    assert max(extrema) == 12 and signed(max(extrema), 4) != 12
    return widths


# Each packet contains two masked K16 dots and four distinct K8 activation sums.
def scalar_dots(a, w):
    products = tuple(x*y for x, y in zip(a, w, strict=True))
    return sum(products[:16]), sum(products[16:])


def dp4a_dots(a, w):
    acc = [0, 0]
    for k in range(0, 32, 4):
        dot4 = a[k]*w[k] + a[k+1]*w[k+1] + a[k+2]*w[k+2] + a[k+3]*w[k+3]
        acc[k//16] = signed(acc[k//16] + dot4, 32)
    return tuple(acc)


def mma_dots(a, w):
    # One output cell of each of two zero-initialized masked s8 K32 MMAs.
    # The integer contract admits this pairwise K tree within a tile.
    paired = [a[k]*w[k] + a[k+8]*w[k+8] for k in (*range(8), *range(16, 24))]
    return signed(sum(paired[:8]), 32), signed(sum(paired[8:]), 32)


def group_sums(a, engine):
    if engine is scalar_dots:
        return tuple(sum(a[i:i+8]) for i in range(0, 32, 8))
    if engine is dp4a_dots:
        lanes = [sum(a[i:i+4]) for i in range(0, 32, 4)]
        return tuple(lanes[i]+lanes[i+1] for i in (0, 2, 4, 6))
    return tuple(sum(a[i+j]+a[i+j+4] for j in range(4)) for i in (0, 8, 16, 24))


def packet_checks(rng):
    checks = 0
    for mode in range(3):
        for row in range(64):
            if mode == 0:
                a = w = (-128,)*32
            elif mode == 1:
                a = tuple((-128, 127)[(row+i)%2] for i in range(32))
                w = tuple((-128, 127)[(row+i//3)%2] for i in range(32))
            else:
                a, w = [tuple(rng.randrange(-128, 128) for _ in range(32)) for _ in range(2)]
            products = [x*y for x, y in zip(a, w)]
            for engine in (scalar_dots, dp4a_dots, mma_dots):
                lo, hi = engine(a, w)
                sums = group_sums(a, engine)
                assert (lo, hi, lo+hi) == (sum(products[:16]), sum(products[16:]), sum(products))
                assert sums == tuple(sum(a[k:k+8]) for k in range(0, 32, 8))
                assert sum(sums[:2]) == sum(a[:16]) and sum(sums) == sum(a)
                assert signed(lo+hi, 21) == f32(lo+hi) == lo+hi
                checks += 1
    assert checks == 576


def contribution(kind, dots, sums, activation_scale, scales):
    """DeviceNativeQuantisedContributionContract on decoded signed K32 fields."""
    lo, hi = dots
    low, high, low_min, high_min = scales
    if kind in ("single", "single_min"):
        term = mul(mul(activation_scale, low), lo+hi)
        if kind == "single_min":
            term = add(term, mul(mul(activation_scale, low_min), sum(sums)))
        return term
    term = mul(activation_scale, add(mul(low, lo), mul(high, hi)))
    if kind == "dual":
        return term
    if kind == "dual_min":
        correction = add(mul(low_min, sum(sums[:2])), mul(high_min, sum(sums[2:])))
    else:
        assert kind == "iq1_m"
        d0, d1, d2, d3 = (mul(d, s) for d, s in zip((.125, -.125, -.125, .125), sums))
        correction = add(mul(add(d0, d1), low), mul(add(d2, d3), high))
    return add(term, mul(activation_scale, correction))


@lru_cache(maxsize=8192)
def exp32(x):
    # Decimal.exp is correctly rounded. Certify both enclosing decimals select
    # the same binary32 word before using it in the fixed SwiGLU program.
    with localcontext() as ctx:
        ctx.prec = 35
        y = Decimal.from_float(x).exp()
        word = rounded_word(F(y.next_minus()))
        assert word == rounded_word(F(y.next_plus()))
        return value(word)


def swiglu(gate_row, up_row):
    return tuple(mul(f32(g / add(1, exp32(-g))), u) for g, u in zip(gate_row, up_row))


def quantize(row):
    peak = max(map(abs, row))
    scale = f32(peak / 127) if peak else 1.0
    inv = f32(1 / scale)
    codes = tuple(round(max(-127, min(127, mul(y, inv)))) for y in row)
    return codes, scale


def project(rows, columns, engine):
    """Rows carry (codes, scale). MMA cells share a 16-row by 8-column tile."""
    assert len(columns) == 32
    out = [[None]*32 for _ in rows]
    sums = [group_sums(a, engine) for a, _ in rows]
    tile_m, tile_n = (16, 8) if engine is mma_dots else (len(rows), 1)
    for i in range(0, len(rows), tile_m):
        for j in range(0, len(columns), tile_n):
            for col in range(j, j+tile_n):
                w, kind, scales = columns[col]
                for r in range(i, min(i+tile_m, len(rows))):
                    a, scale = rows[r]
                    # One K32 partition, followed by its ordered merge.
                    term = contribution(kind, engine(a, w), sums[r], scale, scales)
                    out[r][col] = add(0.0, add(0.0, term))
    return out


def packed(row):
    return struct.pack("<32f", *row)


def stage_words(g, u, y, quantized, d):
    codes, scale = quantized
    return packed(g), packed(u), packed(y), struct.pack("<32bf", *codes, scale), packed(d)


def serial_expert(row, weights):
    # One logical route in column order, independent of all tile, bucket and
    # physical row addresses used by project().
    def gemv(source, columns):
        a, scale = source
        sums = group_sums(a, scalar_dots)
        output = []
        for w, kind, scales in columns:
            block = contribution(kind, scalar_dots(a, w), sums, scale, scales)
            output.append(partition_fold([block], 1))
        return output

    g, u = (gemv(row, columns) for columns in weights[:2])
    y = swiglu(g, u)
    q = quantize(y)
    d = gemv(q, weights[2])
    return stage_words(g, u, y, q, d), d


def expert(rows, weights, engine):
    gate_rows, up_rows = (project(rows, cols, engine) for cols in weights[:2])
    activations = list(map(swiglu, gate_rows, up_rows))
    quantized = list(map(quantize, activations))
    down = project(quantized, weights[2], engine)
    traces = list(map(stage_words, gate_rows, up_rows, activations, quantized, down))
    return traces, down


def moe_experiments():
    section("22.2  Signed capacity and grouped K32 MoE")
    widths = width_checks()
    rng = random.Random(2202)
    packet_checks(rng)
    kinds = ("single", "single_min", "dual", "dual_min", "iq1_m")
    # Half-derived metadata and exact packet fields. Omitting the inner
    # scale rounding in the single-scale tree gives 0xc036705a here.
    scales = (1031/32768, 817/16384, -921/32768, 763/65536)
    terms = [contribution(kind, (-23971, 17658), (143, -321, 285, -79),
                          value(0x3c6b21f1), scales) for kind in kinds]
    assert [bits(x) for x in terms] == [0xc0367059, 0xc0372965, 0x3fe8094a, 0x3ff5a1e1, 0x3fe7387e]
    assert quantize((0.0,)*32) == ((0,)*32, 1.0)
    weights = []
    for e in range(2):
        stages = []
        for stage in range(3):
            cols = []
            for c in range(32):
                kind = kinds[(stage + e + c) % len(kinds)]
                w = tuple(rng.randrange(-7, 8) for _ in range(32))
                scales = tuple(HALF.unpack(HALF.pack(x / 997))[0] for x in (5+c%5, 11, -3, 1))
                cols.append((w, kind, scales))
            stages.append(cols)
        weights.append(stages)
    data = [(tuple(rng.randrange(-128, 128) for _ in range(32)), f32((5+r%7)/251))
            for r in range(64)]

    def route(r, s):
        return (r+s) % 2

    def weighted(r, s, row):
        weight = f32((1 + (r+2*s) % 7) / 11)
        return tuple(mul(weight, v) for v in row)

    shared = [tuple(mul(.5, f32((c-r)/113)) for c in range(32)) for r in range(64)]
    reference, serial = {}, []
    for r, row in enumerate(data):
        total = [0.0]*32
        for s in range(2):
            trace, down = serial_expert(row, weights[route(r, s)])
            contribution_row = weighted(r, s, down)
            reference[r, s] = trace, packed(contribution_row)
            total = list(map(add, total, contribution_row))
        serial.append(packed(map(add, total, shared[r])))
    assert len(set(serial)) == 64

    for m, engine in ((1, scalar_dots), (4, dp4a_dots), (64, mma_dots)):
        for padding in (0, 20):
            layout = list(range(64)) + [None]*padding
            rng.shuffle(layout)
            poison = object()
            ledger = [[poison, poison] for _ in layout]
            for e in (1, 0):
                keys = [(i, s) for i, r in enumerate(layout) if r is not None
                        for s in range(2) if route(r, s) == e]
                rng.shuffle(keys)
                for offset in range(0, len(keys), m):
                    chunk = keys[offset:offset+m]
                    assert len(chunk) == m
                    traces, down = expert([data[layout[i]] for i, _ in chunk], weights[e], engine)
                    for (i, s), trace, d in zip(chunk, traces, down, strict=True):
                        r = layout[i]
                        term = weighted(r, s, d)
                        assert (trace, packed(term)) == reference[r, s] and ledger[i][s] is poison
                        ledger[i][s] = term
            for i, r in enumerate(layout):
                if r is None:
                    assert ledger[i] == [poison, poison]
                    continue
                routed = tuple(fold(slots) for slots in zip(*ledger[i], strict=True))
                assert packed(map(add, routed, shared[r])) == serial[r]
    print(f"  INT8 needs {widths[0]}/{widths[1]} signed bits at K32/K2560. "
          f"K2560 FP16/BF16/FP32 needs {widths[2]}/{widths[3]}/{widths[4]} bits.")
    print("  576 packet checks. GEMV (m=1), DP4A (m=4) and integer MMA (m=64) agree through SwiGLU, Q8 and Down.")
    print("  Six grouped replays match all 2,048 serial output words and every live route stage.")


def list_schedule(preds, durations, priority, workers):
    """Dispatch ready jobs by priority, advancing to the next completion."""
    running, finish = [], [0]*len(preds)
    issued = done = now = 0
    while True:
        for j in priority:
            if len(running) == workers:
                break
            if not (issued >> j & 1) and preds[j] & ~done == 0:
                finish[j] = now + durations[j]
                running.append(j)
                issued |= 1 << j
        if not running:
            assert done == (1 << len(preds)) - 1
            return now, finish
        now = min(finish[j] for j in running)
        for j in running:
            if finish[j] == now:
                done |= 1 << j
        running = [j for j in running if finish[j] > now]


def scheduling_experiments():
    section("22.3  Worker utilization and frontier split crossovers")
    edges = list(combinations(range(4), 2))
    priorities = list(permutations(range(4)))
    schedules = 0
    for mask in range(64):
        parents = [[] for _ in range(4)]
        for i, (a, b) in enumerate(edges):
            if mask & (1 << i):
                parents[b].append(a)
        preds = [sum(1 << j for j in ps) for ps in parents]
        for times in product((1, 2), repeat=4):
            lengths = []
            for j, ps in enumerate(parents):
                lengths.append(times[j] + max((lengths[p] for p in ps), default=0))
            work, span = sum(times), max(lengths)
            for order in priorities:
                for workers in range(1, 5):
                    end, finish = list_schedule(preds, times, order, workers)
                    assert work <= workers*end and span <= end
                    # Trace a last finisher through its latest-finishing ancestors.
                    job = finish.index(end)
                    chain = times[job]
                    while parents[job]:
                        job = max(parents[job], key=finish.__getitem__)
                        chain += times[job]
                    assert workers*end-work <= (workers-1)*chain <= (workers-1)*span
                    schedules += 1
    assert schedules == 98304
    for s in range(1, 6):
        times = (1,)*(s*(s-1)) + (s,)
        end, _ = list_schedule([0]*len(times), times, range(len(times)), s)
        assert end == 2*s - 1 and s*end == sum(times) + (s-1)*max(times)
        for jobs in range(20):
            end, _ = list_schedule([0]*jobs, [3]*jobs, range(jobs), s)
            assert end == 3*passes(jobs, s)
            if jobs:
                assert F(3*jobs, s*end) == F(jobs, s*passes(jobs, s))
    print(f"  Graham work/span and idle-chain bounds hold on {schedules:,} list schedules.")

    cases = (
        ("RTX 3090", 82, [(F(1,82), 1, F(8,41), 15), (F(4,41), 2, F(32,41), 14)]),
        ("MI50", 60, [(F(1,60), 1, F(4,15), 15), (F(2,15), 3, F(32,45), 13)]),
        ("H100", 132, [(F(1,132), 1, F(4,33), 15), (F(2,33), 1, F(32,33), 15)]),
    )
    k, tau, join = 16, F(1), F(7, 3)
    overhead = (k-1)*F(4,5) + 2
    assert overhead == 14
    for name, s, expected in cases:
        outcomes = []
        for b, case in zip((1, 8), expected):
            owner_waves, split_waves = passes(b, s), passes(b*k, s)
            saved = k*owner_waves - split_waves
            assert (F(b, s*owner_waves), split_waves, F(b*k, s*split_waves), saved) == case
            assert saved == k*(s*owner_waves-b)//s
            owner = owner_waves*(k*tau+join)
            for cost in (overhead, saved*tau-1, saved*tau, saved*tau+1):
                split = split_waves*tau + owner_waves*join + cost
                assert (split < owner, split == owner) == (cost < tau*saved, cost == tau*saved)
            outcomes.append("win" if overhead < saved else "tie" if overhead == saved else "loss")
        print(f"  {name} (S={s}) at B=1/8 has thresholds {expected[0][-1]}/{expected[1][-1]} tau,"
              f" split {outcomes[0]}/{outcomes[1]} at overhead 14 tau.")


def numerical_max(a, b):
    # Work on words: converting a signaling NaN to a host float can quiet it.
    def nan_class(w):
        if (w & ~SIGN) > 0x7f800000:
            return "quiet" if w & 0x400000 else "signaling"
        return "number"
    ca, cb = nan_class(a), nan_class(b)
    if "signaling" in (ca, cb):
        return 0x7fc00000
    if ca == "quiet":
        return b
    if cb == "quiet":
        return a
    return a if value(a) >= value(b) else b


def partition_fold(blocks, partitions):
    width = passes(len(blocks), partitions)
    return fold(fold(blocks[j*width:(j+1)*width]) for j in range(partitions))


def arithmetic_witnesses():
    section("22.4  Floating reduction counterexamples")
    h = 2**24
    big, one, neg = map(bits, (h, 1, -h))
    assert (big, one, neg) == (0x4b800000, 0x3f800000, 0xcb800000)
    def chain(words, acc=0):
        return reduce(lambda s, w: fma_word(one, w, s), words, acc)
    first, suffix = chain([big]), chain([one, neg])
    assert value(suffix) == 1-h
    assert chain([one, neg], first) == chain([big, one, neg]) == 0
    assert bits(add(value(first), value(suffix))) == one

    blocks = [0.0]*20
    blocks[0], blocks[10], blocks[12] = h, 1, -h
    left, right = (partition_fold(chunk, 10) for chunk in (blocks[:10], blocks[10:]))
    assert (left, right) == (h, 1-h)
    assert (bits(partition_fold(blocks, 16)), bits(add(left, right))) == (0, one)

    terms = (h, 1, -h)
    assert (bits(fold(terms)), bits(fold(terms[s] for s in (0, 2, 1)))) == (0, one)
    assert {bits(fold(order)) for order in permutations(terms)} == {0, one}
    # A floating MMA interface permitting multiple F32 accumulation orders.
    tile = [(4096, 4096), (1, 1), (-4096, 4096)] + [(0, 0)]*13
    prods = [mul(*(HALF.unpack(HALF.pack(x))[0] for x in pair)) for pair in tile]
    assert bits(fold(prods)) == 0
    assert bits(fold(prods[i] for i in (0, 2, 1, *range(3, 16)))) == one

    a, s, b = bits(254), 0x7f800001, bits(127)
    peaks = (numerical_max(numerical_max(a, s), b), numerical_max(a, numerical_max(s, b)))
    padded = [reduce(numerical_max, [0]*29, peak) for peak in peaks]
    assert tuple(padded) == peaks == (b, a)
    scales = [bits(mul(value(w), value(rounded_word(F(1, 127))))) for w in padded]
    assert scales == [one, bits(2)]
    print("  Split-K restart, two F320 shards, atomicAdd arrival order and FP16 MMA each give 0 vs 1.")
    print("  Signaling-NaN max trees give 127 vs 254, with Q8 scale words encoding 1 vs 2.")


# Track 23. Token-ID paths exclude the root. Lower source rank owns duplicates.
PROMPT, SUFFIX, GRAMMAR, LEARNED = range(4)
SOURCES = (PROMPT, SUFFIX, GRAMMAR, LEARNED)


def prompt_lookup(prompt, query, depth):
    return [prompt[i+len(query):i+len(query)+depth]
            for i in range(len(prompt)-len(query)+1) if prompt[i:i+len(query)] == query]


class SuffixAutomaton:
    """Online suffix automaton with occurrence endpoints propagated over suffix links."""

    def __init__(self, history):
        self.history = history
        self.edges = [{}]
        link, length, self.ends = [-1], [0], [set()]
        last = 0
        for i, token in enumerate(history):
            cur = len(link)
            self.edges.append({})
            link.append(0)
            length.append(length[last]+1)
            self.ends.append({i})
            p = last
            while p >= 0 and token not in self.edges[p]:
                self.edges[p][token] = cur
                p = link[p]
            if p >= 0:
                q = self.edges[p][token]
                if length[p]+1 == length[q]:
                    link[cur] = q
                else:
                    clone = len(link)
                    self.edges.append(self.edges[q].copy())
                    length.append(length[p]+1)
                    link.append(link[q])
                    self.ends.append(set())
                    while p >= 0 and self.edges[p].get(token) == q:
                        self.edges[p][token] = clone
                        p = link[p]
                    link[q] = link[cur] = clone
            last = cur
        for v in sorted(range(1, len(link)), key=length.__getitem__, reverse=True):
            self.ends[link[v]].update(self.ends[v])

    def offers(self, suffix, depth):
        assert suffix
        state = 0
        for token in suffix:
            state = self.edges[state].get(token)
            if state is None:
                return []
        return [self.history[i+1:i+1+depth] for i in sorted(self.ends[state])]


def grammar_bridge(transitions, state, depth):
    path = ()
    for _ in range(depth):
        choices = transitions.get(state, {})
        if len(choices) != 1:
            break
        (token, state), = choices.items()
        path += (token,)
    return [path]


def learned_paths(draft_heads):
    """Take the greedy token at each synthetic MTP head, breaking ties by ID."""
    return [tuple(max(range(len(scores)), key=scores.__getitem__) for scores in heads)
            for heads in draft_heads]


def fuse(offers, depth, order=SOURCES):
    owners = {}
    for src in order:
        for path in offers[src]:
            for size in range(1, min(depth, len(path))+1):
                node = path[:size]
                owners[node] = min(owners.get(node, src), src)
    return owners


def binary_paths(depth):
    return [path for k in range(1, depth+1) for path in product((0, 1), repeat=k)]


def fusion_experiments():
    section("23.1  Four-source offer fusion")
    paths = binary_paths(2)
    for n in range(6):
        for history in product((0, 1), repeat=n):
            automaton = SuffixAutomaton(history)
            for query in paths:
                assert automaton.offers(query, 2) == prompt_lookup(history, query, 2)
    # Distinct continuations, a duplicate prompt occurrence and shared prefixes.
    prompt, history = (9, 0, 0, 9, 0, 0), (9, 0, 1, 9)
    grammar = {0: {1: 1}, 1: {0: 2}, 2: {0: 3, 1: 4}}
    drafts = learned_paths([((3, 1), (0, 5)), ((0, 2), (1, 4)), ((0, 2), (1, 4))])
    offers = (prompt_lookup(prompt, (9,), 3), SuffixAutomaton(history).offers(history[-1:], 3),
              grammar_bridge(grammar, 0, 3), drafts)
    assert offers[GRAMMAR] == [(1, 0)]
    expected = {(0,): PROMPT, (0, 0): PROMPT, (0, 1): SUFFIX,
                (1,): GRAMMAR, (1, 0): GRAMMAR, (1, 1): LEARNED}
    orders = list(permutations(SOURCES))
    for order in orders:
        assert fuse(offers, 2, order) == expected
        assert fuse(offers, 0, order) == {}
    # Exhaust every assignment of one binary path (including empty) to each
    # producer. The independent membership oracle scans suppliers of a node.
    cases = 0
    for choices in product([()] + paths, repeat=4):
        candidate = [(p,) for p in choices]
        actual = fuse(candidate, 2)
        for p in paths:
            suppliers = [i for i, offer in enumerate(choices) if offer[:len(p)] == p]
            assert actual.get(p) == min(suppliers, default=None)
        assert all(fuse(candidate, 2, order) == actual for order in orders)
        cases += 1
    assert cases == 2401

    # Retain all and only prefix-closed subsets, assigning nodes to sources.
    tries = []
    for mask in range(1 << len(paths)):
        chosen = [p for i, p in enumerate(paths) if mask & (1 << i)]
        if all(len(p) == 1 or p[:-1] in chosen for p in chosen):
            owners = fuse([chosen[i::4] for i in SOURCES], 2)
            assert set(owners) == set(chosen)
            tries.append(tuple(sorted(owners, key=lambda p: (len(p), p))))
    assert len(set(tries)) == 25
    print(f"  Verified {cases:,} four-source offer tuples from the depth-two binary path domain.")
    print("  All 24 source permutations preserve priority owners. All 25 binary tries retained.")
    return tries


@dataclass(frozen=True)
class ReqState:
    tokens: tuple
    gdn: int
    taps: tuple
    cursor: int
    kv: tuple
    pools: tuple
    quartet: tuple
    seed: int
    rng_position: int
    grammar: int


def draw(seed, pos, purpose):
    """A finite keyed tape. Proposal calls have a separate purpose."""
    x = (seed + 0x9e3779b9*(pos+1) + 0x85ebca6b*purpose) & MASK
    x = ((x ^ (x >> 16))*0x7feb352d) & MASK
    return x ^ (x >> 15)


def append_member(pools, tail, word):
    tail = tail + (word,)
    if len(tail) == 4:
        return pools + (sum(tail),), ()
    return pools, tail


def consume(s, token):
    """Teacher-forced local word program, including an overwritable KV ring."""
    cell = s.cursor % len(s.kv)
    gdn = (3*s.gdn + s.taps[0] + s.kv[cell] + 17*token + s.grammar + 1) & MASK
    kv_word = (gdn ^ (token << 8) ^ s.cursor) & 0xffff
    kv = s.kv[:cell] + (kv_word,) + s.kv[cell+1:]
    pools, quartet = append_member(s.pools, s.quartet, kv_word)
    return ReqState(s.tokens+(token,), gdn, s.taps[1:]+(gdn,), s.cursor+1, kv, pools,
                    quartet, s.seed, s.rng_position+1, (3*s.grammar+token+1) % 7)


def prefill(owner):
    rid, generation = owner
    seed = 101 + 13*rid + 31*generation
    s = ReqState((), seed, (0, 0, 0), 0, (0,)*4, (), (), seed, 0, rid % 7)
    for token in (2+rid, 4+generation, 3+rid):
        s = consume(s, token)
    return s


def pick(s):
    # Integer inverse CDF for two positive masses. The threshold depends on
    # committed model words; randomness depends only on the request's position.
    cutoff = 1 + (s.gdn+s.taps[0]+sum(s.kv)+sum(s.quartet)+sum(s.pools)+s.grammar) % 255
    return int(draw(s.seed, s.rng_position, 0) % 256 >= cutoff)


def serial_log(state, count, eos=None):
    records = []
    for _ in range(count):
        if state.tokens and state.tokens[-1] == eos:
            break
        token = pick(state)
        state = consume(state, token)
        records.append((token, state))
    return tuple(records)


@dataclass(frozen=True)
class Live:
    owner: tuple
    version: int
    state: ReqState


@dataclass(frozen=True)
class Transaction:
    slot: int
    owner: tuple
    version: int
    records: tuple
    accepted: int


def prepare(slots, plans, *, clip=None, eos=None):
    """Evaluate all branches privately, then select records by target picks.

    A plan specifies (physical slot, prefix-closed token paths). Rows from
    both requests share a padded physical bank and an interleaved issue order.
    """
    assert len({slot for slot, _ in plans}) == len(plans)
    trees = {slots[i].owner: paths for i, paths in plans}
    entry = {slots[i].owner: slots[i].state for i, _ in plans}
    tasks = sorted(((owner, path) for owner, paths in trees.items() for path in ((), *paths)),
                   key=lambda task: (len(task[1]), task[1], task[0]))
    # Reverse the physical bank and place a poison row between live addresses.
    labels = [None]*(2*len(tasks)+1)
    bank = [None]*len(labels)
    address = {}
    for i, key in enumerate(reversed(tasks)):
        address[key] = 2*i+1
        labels[2*i+1] = key
    for owner, path in tasks:
        if path:
            visible = [key for key in labels if key and key[0] == owner and key[1]
                       and len(key[1]) < len(path) and path[:len(key[1])] == key[1]]
            visible.sort(key=lambda key: len(key[1]))
            assert [p for _, p in visible] == [path[:j] for j in range(1, len(path))]
            parent = visible[-1] if visible else (owner, ())
            snap = consume(bank[address[parent]], path[-1])
            assert snap == reduce(consume, path, entry[owner])
        else:
            snap = entry[owner]
        bank[address[owner, path]] = snap

    writes = []
    for i, _ in plans:
        lane = slots[i]
        path, records, accepted = (), [], 0
        current = bank[address[lane.owner, path]]
        while current.tokens[-1] != eos and (clip is None or len(records) < clip):
            token = pick(current)
            child = path + (token,)
            addr = address.get((lane.owner, child))
            if addr is None:
                records.append((token, consume(current, token)))
                break
            current = bank[addr]
            records.append((token, current))
            path = child
            accepted += 1
        writes.append(Transaction(i, lane.owner, lane.version, tuple(records), accepted))
    assert all(bank[i] is None for i, key in enumerate(labels) if key is None)
    return tuple(writes)


class Serving:
    def __init__(self):
        self.slots = [None, None]
        self.logs, self.retired = {}, {}

    def arrive(self, slot, owner):
        assert self.slots[slot] is None and owner not in self.logs
        self.slots[slot] = Live(owner, 0, prefill(owner))
        self.logs[owner] = ()

    def migrate(self):
        self.slots = [Live(lane.owner, lane.version+1, lane.state) if lane else None
                      for lane in reversed(self.slots)]

    def depart(self, slot):
        lane = self.slots[slot]
        self.retired[lane.owner] = lane.state
        self.slots[slot] = None

    def publish(self, writes, abort=False):
        # Validate the whole set against the same entry image before any store.
        if abort or len({t.slot for t in writes}) != len(writes):
            return False
        for tx in writes:
            lane = self.slots[tx.slot]
            if lane is None or (lane.owner, lane.version) != (tx.owner, tx.version):
                return False
        for tx in writes:
            state = tx.records[-1][1] if tx.records else self.slots[tx.slot].state
            self.slots[tx.slot] = Live(tx.owner, tx.version+1, state)
            self.logs[tx.owner] += tx.records
        return True

    def image(self):
        return tuple(self.slots), self.logs.copy(), self.retired.copy()

    def check(self):
        observations = self.retired.copy()
        for lane in self.slots:
            if lane:
                assert lane.owner not in observations
                observations[lane.owner] = lane.state
        assert observations.keys() == self.logs.keys()
        for owner, records in self.logs.items():
            base = prefill(owner)
            assert records == serial_log(base, len(records))
            assert observations[owner] == (records[-1][1] if records else base)


def verify_round(engine, plans):
    before = engine.image()
    txs = prepare(engine.slots, plans)
    assert engine.image() == before
    for tx, (i, paths) in zip(txs, plans, strict=True):
        depth = max(map(len, paths), default=0)
        target = serial_log(before[0][i].state, depth+1)
        ids = tuple(tok for tok, _ in target)
        matched = max((len(p) for p in paths if p == ids[:len(p)]), default=0)
        assert tx.accepted == matched and tx.records == target[:matched+1]
    assert engine.publish(txs)
    engine.check()
    return txs


def materialize(state, pending):
    return (consume(state, pending) if pending is not None else state), None


def controlled_path(state, depth, accepted):
    """Construct an offer with a prescribed first miss, or a full match."""
    target = [t for t, _ in serial_log(state, depth)]
    if accepted < depth:
        target[accepted] ^= 1
    return tuple(tuple(target[:j]) for j in range(1, depth+1))


def transaction_experiments(tries):
    section("23.2  Transactional per-token projection")
    owners = ((0, 0), (1, 0))
    swaps = 0
    for left, right in product(tries, repeat=2):
        for admission in permutations(owners):
            engine = Serving()
            for i, owner in enumerate(admission):
                engine.arrive(i, owner)
            plans = [(0, left), (1, right)]
            verify_round(engine, plans)
            engine.migrate()
            engine.check()
            # Each logical request now occupies the opposite slot and sees
            # the other trie. The second entry state is its own first commit.
            verify_round(engine, plans)
            swaps += 1
    assert swaps == 1250

    cases = [(d, a) for d in range(4) for a in range(d+1)]
    lifecycle = 0
    for (d0, a0), (d1, a1), admission, move in product(cases, cases, permutations(owners), (False, True)):
        engine = Serving()
        for i, owner in enumerate(admission):
            engine.arrive(i, owner)
            engine.check()
        plans = []
        for i, lane in enumerate(engine.slots):
            d, a = ((d0, a0), (d1, a1))[lane.owner[0]]
            plans.append((i, controlled_path(lane.state, d, a)))
        aborted = prepare(engine.slots, plans)
        before = engine.image()
        assert not engine.publish(aborted, abort=True) and engine.image() == before
        committed = verify_round(engine, plans)
        assert all(tx.accepted == (a0, a1)[tx.owner[0]] for tx in committed)
        before = engine.image()
        assert not engine.publish(committed) and engine.image() == before
        stale = prepare(engine.slots, [(0, ()), (1, ())])
        if move:
            engine.migrate()
            engine.check()
            before = engine.image()
            assert not engine.publish(stale) and engine.image() == before
        stale = prepare(engine.slots, [(1, ()), (0, ())])
        old = engine.slots[0].owner
        engine.depart(0)
        engine.check()
        engine.arrive(0, (old[0], old[1]+1))
        # Same external ID and physical address. Make the peer write valid
        # and first in the list to detect partial publication on stale reuse.
        before = engine.image()
        assert not engine.publish(stale) and engine.image() == before
        survivor = engine.slots[1]
        verify_round(engine, [(0, tries[-1])])
        assert engine.slots[1] == survivor
        verify_round(engine, [(1, ()), (0, ())])
        lifecycle += 1
    assert lifecycle == 400

    # Isolate incarnation validation when both old and new versions are zero.
    engine = Serving()
    engine.arrive(0, owners[0])
    stale = prepare(engine.slots, [(0, ())])
    engine.depart(0)
    engine.arrive(0, (0, 1))
    before = engine.image()
    assert not engine.publish(stale) and engine.image() == before

    # Stop on either a budget cut or EOS, including EOS at the entry frontier.
    base = engine.slots[0].state
    for cut in range(4):
        tx, = prepare(engine.slots, [(0, tries[-1])], clip=cut)
        assert tx.records == serial_log(base, cut)
    stop = pick(base)
    for tree in ((), tries[-1]):
        tx, = prepare(engine.slots, [(0, tree)], eos=stop)
        assert tx.records == serial_log(base, 3, eos=stop) and len(tx.records) == 1
        deferred = materialize(base, tx.records[0][0])
        assert materialize(*deferred) == deferred == (tx.records[0][1], None)
    assert engine.publish((tx,))
    tx, = prepare(engine.slots, [(0, tries[-1])], eos=stop)
    assert not tx.records
    engine.check()
    print(f"  {swaps:,} two-round slot swaps and {lifecycle} lifecycle cases match serial token/post-state logs.")
    print("  Zero, interior and full acceptance, ring wrap, quartet rebuild, stale publication and EOS verified.")


def yield_law(depth, hit):
    """Enumerate binary continuations, stopping at the first missed edge."""
    mass = {}
    for path in product((0, 1), repeat=depth):
        emitted = path.index(0)+1 if 0 in path else depth+1
        hits = sum(path)
        prob = hit**hits * (1-hit)**(depth-hits)
        mass[emitted] = mass.get(emitted, 0) + prob
    assert sum(mass.values()) == 1
    mean = sum(y*p for y, p in mass.items())
    assert mean == 1 + sum(hit**i for i in range(1, depth+1))
    return mean, mass


def burst_gaps(durations, yields):
    now, timestamps = 0, [0]
    for dt, y in zip(durations, yields, strict=True):
        now += dt
        timestamps.extend([now]*y)
    return [b-a for a, b in zip(timestamps, timestamps[1:])]


def lower_p99(counts):
    total, cumulative = sum(counts.values()), 0
    for t in sorted(counts):
        cumulative += counts[t]
        if 100*cumulative >= 99*total:
            return t
    raise AssertionError("empty gap distribution")


def calibrations():
    section("23.3  Exact QFN yield, panel work and client timing")
    mu7, law7 = yield_law(7, F(9,10))
    mu8, law8 = yield_law(8, F(9,10))
    assert (mu7, mu8) == (F(56953279, 10000000), F(612579511, 100000000))
    # Independent uniform k-subsets within each row (without replacement).
    choices = tuple(map(frozenset, combinations(range(4), 2)))
    sizes = [len(a | b | c) for a, b, c in product(choices, repeat=3)]
    assert len(sizes) == 216 and F(sum(sizes), len(sizes)) == 4*(1-F(1,2)**3) == F(7,2)
    miss = F(comb(511, 10), comb(512, 10))
    assert miss == 1-F(10,512)
    union = 512*(1-miss**8)
    reuse = 80/union
    assert union == F(2692782861895299615, 36028797018963968)
    assert reuse == F(576460752303423488, 538556572379059923)
    visits = []
    for n in (8, 9):
        panels = [tuple(range(i, min(i+8, n))) for i in range(0, n, 8)]
        assert tuple(r for panel in panels for r in panel) == tuple(range(n))
        visits.append(len(panels))
    assert visits == [passes(n, 8) for n in (8, 9)] == [1, 2]
    assert F(8, visits[0]) == 8
    assert sum(passes(h, 8) for h in (0, 8, 1, 9)) == 4

    # A free-source hit prevents a learned call. Charging both providers for
    # an already-computed duplicate saves zero learned work.
    free_hits = (True, False, True, True, False, True, True, True)
    cd, cf = 4, F(1, 4)
    old = len(free_hits)*cd
    new = sum(cf if hit else cd for hit in free_hits)
    saved = old-new
    assert saved == sum(free_hits)*(cd-cf) == F(45, 2) and saved/5 == F(9, 2)
    assert sum(cd + cf*hit for hit in free_hits) >= old

    # Deferred publication ledger. Link incoming debt to the previous round.
    for debts in product((0, 1), repeat=4):
        published_total = emitted_total = 0
        for out, leading, trailing in zip((3, 2, 4), debts, debts[1:]):
            published, emitted = out-trailing, out-leading
            assert published == emitted+leading-trailing
            published_total += published
            emitted_total += emitted
        assert published_total-emitted_total == debts[0]-debts[-1]

    times, yields = (8, 12, 9, 11), (2, 4, 1, 3)
    gaps = burst_gaps(times, yields)
    counts = {t: gaps.count(t) for t in set(gaps)}
    assert sorted(gaps) == [0]*6 + sorted(times)
    assert F(sum(gaps), len(gaps)) == 4 and lower_p99(counts) == max(gaps) == 12
    for t in range(14):
        assert F(sum(g <= t for g in gaps), len(gaps)) == 1-F(sum(dt > t for dt in times), sum(yields))
    cutoff = []
    for y in (99, 100, 101):
        gaps = burst_gaps((10,), (y,))
        cutoff.append(lower_p99({t: gaps.count(t) for t in set(gaps)}))
    assert cutoff == [10, 0, 0]

    times = (F(10), F(21,2))
    p99s, maxima = [], []
    for dt, law in zip(times, (law7, law8)):
        # Token-weight each boundary/zero gap by its round's probability.
        counts = {0: sum((y-1)*p for y, p in law.items()), dt: sum(law.values())}
        p99s.append(lower_p99(counts))
        maxima.append(max(t for t, mass in counts.items() if mass))
    g = mu8-mu7
    assert g == F(9,10)**8
    for h in (0, F(1,2), times[0]*g/mu7, 1):
        assert ((times[0]+h)/mu8 < times[0]/mu7) == (h*mu7 < times[0]*g)
    assert 0 < times[1]-times[0] < times[0]*g/mu7
    assert times[1]/mu8 < times[0]/mu7 and p99s == maxima == list(times) and p99s[0] < p99s[1]
    print(f"  D=7/8 at a=9/10 yields E[Y]={float(mu7):.7f}/{float(mu8):.8f}.")
    print(f"  Eight uniform top-10 rows over 512 experts touch {float(union):.2f} distinct experts, {float(reuse):.2f}x reuse.")
    print(f"  8/9 rows visit {visits[0]}/{visits[1]} dense panels. Six displaced drafts save {saved}/round, {saved/5}/token.")
    print(f"  Gap p99 at 99/100/101 tokens is {cutoff}. D=7 to 8 moves mean TPOT from "
          f"{float(times[0]/mu7):.6f} to {float(times[1]/mu8):.6f} ms, p99/max 10 to 10.5 ms.")


def quartet_witness():
    # Each KV token has a raw selection key and a separate attention value.
    # Pool 512 already has three committed unit values before the rejection.
    cursor = 2051
    raw = [0]*cursor
    values = [int(i//4 == 512) for i in range(cursor)]
    prefix, residue = divmod(cursor, 4)
    old, tail = (), ()
    for word in raw:
        old, tail = append_member(old, tail, word)
    assert len(old) == 512 and len(tail) == residue == 3

    def reject(keep_private):
        slot = raw + [1]
        private_pools, private_tail = append_member(old, tail, slot[cursor])
        correction = 0
        assert slot[cursor] != correction
        slot[cursor] = correction
        pools, remaining = ((private_pools, private_tail) if keep_private
                            else append_member(old, tail, slot[cursor]))
        scores = [F(pool, 4) for pool in pools]
        ranked = sorted(range(len(scores)), key=lambda p: (-scores[p], p))[:512]
        payload = values + [1]
        visible = [payload[4*p+j] for p in ranked for j in range(4)]
        h = F(sum(visible), len(visible))
        assert len(pools) == 513 and len(visible) == 2048
        next_token = int(h > F(1,1024))
        return (correction, len(slot), remaining, tuple(slot)), set(ranked), h, next_token

    good, bad = reject(False), reject(True)
    assert good[0] == bad[0] == (0, 2052, (), (0,)*2052)
    assert good[1] == set(range(512)) and bad[1] == set(range(511)) | {512}
    assert (good[2:], bad[2:]) == ((0, 0), (F(1,512), 1))


def qsa_fold(parts, retained, padding=0):
    # Entries are (maximum, denominator word, weighted coordinate word).
    common = max(m for m, _, _ in parts)
    scales = {0: bits(1), -32: 0x28642328}
    denominator = numerator = 0
    for m, d, w in parts:
        if value(d) > 0 and isfinite(m):
            s = scales[m-common]
            denominator = fma_word(s, d, denominator)
            numerator = fma_word(s, w, numerator)
    if not value(denominator) > 0:
        outcome = ("trap",) if retained else ("value", 0)
        return denominator, numerator, outcome
    if retained:
        for _ in range(padding):
            numerator = fma_word(0, 0, numerator)
    divided = rounded_word(F(value(numerator))/F(value(denominator)), bool(numerator & SIGN))
    return denominator, numerator, ("value", bits(mul(value(divided), .5)))


def transactional_witnesses():
    section("23.4  Transactional and numerical counterexamples")
    def history_step(ring, taps, cursor, x):
        ring[cursor % len(ring)] = x
        visible = [ring[(cursor-i) % len(ring)] for i in range(min(cursor+1, len(ring)))]
        return F(sum(visible), len(visible)), taps[-1], taps[1:] + (x,)

    ring, taps = [0]*4, (0, 0, 0)
    serial = history_step(ring.copy(), taps, 0, 0)
    _, _, after_a = history_step(ring, taps, 0, 1)
    flat = history_step(ring, after_a, 1, 0)
    assert serial[:2] == (0, 0) and flat[:2] == (F(1,2), 1)
    quartet_witness()

    tiny = F(2)**-149
    assert rounded_word(-tiny/2) == SIGN and rounded_word(3*tiny/2) == 2
    assert fma_word(SIGN, bits(1), SIGN) == SIGN and fma_word(0, 0, SIGN) == 0
    # A genuinely fused multiply-add also differs from rounded multiply/add
    # without using zeros or subnormal multiplicands.
    x, y = 1+2.0**-23, 1-2.0**-23
    assert fma_word(bits(x), bits(y), bits(-1)) == bits(-2.0**-46)
    assert bits(add(mul(x, y), -1)) == 0
    scale = F(value(0x28642328))
    assert bits(exp32(-32.0)) == 0x28642328
    assert 0 < scale < F(2)**-24 and -tiny/2 < -scale*F(2)**-126 < 0
    active = [(0, bits(1), 0)]*7 + [(-32, bits(1), bits(-2.0**-126))]
    empty = (float("-inf"), 0, 0)
    parts = active + [empty]*25
    assert len(parts) == 33
    assert qsa_fold(parts, False) == (bits(7), SIGN, ("value", 0x80000000))
    for padding in (1, 2):
        assert qsa_fold(active, True, padding) == (bits(7), 0, ("value", 0x00000000))
    assert qsa_fold([empty]*33, False) == (0, 0, ("value", 0))
    for n in (8, 33):
        assert qsa_fold([empty]*n, True) == (0, 0, ("trap",))

    def shared_draw(order):
        tape = iter((F(1,4), F(3,4)))
        return {key: int(next(tape) >= F(1,2)) for key in order}
    assert shared_draw(("A",))["A"] == 0
    assert shared_draw(("B", "A"))["A"] == shared_draw(("discard", "A"))["A"] == 1
    for pos in range(32):
        serial = draw(101, pos, 0)
        for seed, purpose in ((202, 0), (101, 1), (101, 2)):
            draw(seed, pos, purpose)
            assert draw(101, pos, 0) == serial

    def report(batch):
        return batch[0], sum(map(len, batch)), tuple(map(len, batch))
    a, b = ((7,), (8,)), ((7,), (9,))
    assert report(a) == report(b) == ((7,), 2, (1, 1)) and a[1] != b[1]
    print("  Flattening leaks attention 1/2 and convolution tap 1 into request B.")
    print("  At 513 pools both emit correction 0. Next attention is 0 vs 1/512 and next token is 0 vs 1.")
    print("  Grouped/M1 QSA gives 0x80000000/0x00000000 with positive denominator and +0/trap on empty input.")
    print("  A shared RNG draw changes A's token. Identical request-0 IDs and counts hide B's mismatch.")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN canonical decode DAGs and transactional MTP | host word models and exact finite fixtures")
    dag_experiments()
    moe_experiments()
    scheduling_experiments()
    arithmetic_witnesses()
    tries = fusion_experiments()
    transaction_experiments(tries)
    calibrations()
    transactional_witnesses()
    print("\nPASS  All eight sections verified.")


if __name__ == "__main__":
    main()
