"""Track 60 numerical checks. Times are in units of one tile unless marked otherwise."""

from __future__ import annotations

import heapq
import math
import random
import struct
from fractions import Fraction
from operator import mul


def dot(x, y):
    return math.fsum(map(mul, x, y))


def matmul(left, right):
    columns = list(zip(*right))
    return [[dot(row, col) for col in columns] for row in left]


def max_difference(left, right):
    assert len(left) == len(right)
    return max((abs(x - y) for a, b in zip(left, right, strict=True)
                for x, y in zip(a, b, strict=True)), default=0.0)


def inverse_lower(system):
    """Construct the full inverse by forward substitution on the identity."""
    n = len(system)
    inv = [[0.0] * n for _ in system]
    for i in range(n):
        assert system[i][i] == 1.0
        inv[i][i] = 1.0
        for j in range(i):
            inv[i][j] = -math.fsum(system[i][t] * inv[t][j] for t in range(j, i))
    return inv


def inverse_gauss_jordan(matrix):
    """Independent reference for each truncated matrix, also handles the empty prefix."""
    n = len(matrix)
    rows = [list(row) + [float(i == j) for j in range(n)] for i, row in enumerate(matrix)]
    for j in range(n):
        pivot = max(range(j, n), key=lambda i: abs(rows[i][j]))
        rows[j], rows[pivot] = rows[pivot], rows[j]
        rows[j] = [v / rows[j][j] for v in rows[j]]
        for i in range(n):
            if i != j:
                p = rows[i][j]
                rows[i] = [x - p * y for x, y in zip(rows[i], rows[j])]
    return [row[n:] for row in rows]


def prefix_inverse_error(system, full_inverse):
    return max(max_difference([row[:a] for row in full_inverse[:a]],
                              inverse_gauss_jordan([row[:a] for row in system[:a]]))
               for a in range(len(system) + 1))


def project_base_once(base, stacked_rows):
    """One logical base-scalar read per (key,value) coordinate, broadcast to all rows."""
    d = len(base)
    projected = [[0.0] * d for _ in stacked_rows]
    reads = 0
    for i, column in enumerate(zip(*stacked_rows)):
        for j in range(d):
            s = base[i][j]
            reads += 1
            for z, out in zip(column, projected):
                out[j] += z * s
    return projected, reads


def run_prefixes(rng, m, d, reset=False):
    def vector(amplitude):
        return [rng.uniform(-amplitude, amplitude) for _ in range(d)]

    base = tuple(tuple(vector(0.25)) for _ in range(d))
    keys = [vector(1 / math.sqrt(d)) for _ in range(m)]
    queries = [vector(1 / math.sqrt(d)) for _ in range(m)]
    values = [vector(1.0) for _ in range(m)]
    lam = [rng.uniform(0.72, 0.99) for _ in range(m)]
    beta = [rng.uniform(0.1, 0.95) for _ in range(m)]
    if reset:
        lam[m // 2] = 0.0

    # tail[a][s] multiplies the write at s in the committed state at a.
    cumulative = [math.prod(lam[:a]) for a in range(m + 1)]
    tail = [[math.prod(lam[s+1:a]) for s in range(a)] for a in range(m + 1)]
    kk = [[dot(k, other) for other in keys] for k in keys]
    qk = [[dot(q, k) for k in keys] for q in queries]
    system = [[beta[i] * tail[i+1][t] * kk[i][t] if t < i else float(t == i)
               for t in range(m)] for i in range(m)]
    inv = inverse_lower(system)
    inv_error = prefix_inverse_error(system, inv)
    # Also probe strict lower matrices that do not come from GDN keys.
    general = [[rng.uniform(-0.5, 0.5) if t < i else float(t == i)
                for t in range(m)] for i in range(m)]
    inv_error = max(inv_error, prefix_inverse_error(general, inverse_lower(general)))
    projected, reads = project_base_once(base, keys + queries)
    assert reads == d**2
    rhs = [[beta[t] * (v - cumulative[t+1] * p) for v, p in zip(values[t], projected[t])]
           for t in range(m)]
    u = matmul(inv, rhs)
    # Produce every readout before the acceptance length is known.
    outputs = [[cumulative[t+1] * p + math.fsum(tail[t+1][s] * qk[t][s] * u[s][j]
                for s in range(t+1)) for j, p in enumerate(projected[m+t])] for t in range(m)]
    state = base
    state_error = read_error = 0.0
    for a in range(m + 1):
        committed = [[cumulative[a] * p + math.fsum(tail[a][s] * keys[s][i] * u[s][j]
                      for s in range(a)) for j, p in enumerate(row)] for i, row in enumerate(base)]
        state_error = max(state_error, max_difference(committed, state))
        if a:
            readout = [dot(queries[a-1], col) for col in zip(*state)]
            read_error = max(read_error, max_difference([outputs[a-1]], [readout]))
        if a < m:
            # Serial oracle uses only the incoming dense state and original token inputs.
            decayed = [[lam[a] * v for v in row] for row in state]
            residual = [beta[a] * (v - dot(keys[a], col))
                        for v, col in zip(values[a], zip(*decayed))]
            state = [[v + k * r for v, r in zip(row, residual)]
                     for k, row in zip(keys[a], decayed)]
    assert max(inv_error, state_error, read_error) < 1e-13
    return inv_error, state_error, read_error


def fp32(x):
    return struct.unpack('!f', struct.pack('!f', x))[0]


def bits(x):
    return struct.unpack('!I', struct.pack('!f', x))[0]


def restore_if_displaced(live, history, accepted, displaced):
    """Count the source read and destination write of an actual endpoint copy."""
    if displaced and accepted < len(history) - 1:
        saved = history[accepted]
        live[:] = saved
        return 2 * len(saved)
    return 0


def rounding_and_traffic():
    # Each product of two finite binary32 operands here is exact in binary64 before packing.
    s, decay = 1 + 2**-23, 0.75
    serial = fp32(fp32(s * decay) * decay)
    deferred = fp32(s * fp32(decay * decay))
    assert (serial * 2**27, deferred * 2**27) == (75497488, 75497480)
    assert bits(serial) - bits(deferred) == 1
    print(f"FP32 serial=0x{bits(serial):08x}, deferred=0x{bits(deferred):08x}, 1 ULP")
    state = 128**2 * 4
    endpoint = state * 32 * 36
    assert state == 65536 and state * 32 == 2 * 2**20 and endpoint == 72 * 2**20
    print("M  log_KiB  snapshots_KiB  ratio   partial_restore_B/head(eager,deferred)  normalized_AI")
    for m in (1, 4, 8, 16):
        log, snapshots = 2 * m * 128 * 4, m * state
        work = m * 2 * state
        history = [bytes([t]) * state for t in range(m + 1)]
        for a in range(m + 1):
            live = bytearray(history[m])
            retained = bytearray(history[0])
            eager_bytes = restore_if_displaced(live, history, a, True)
            deferred_bytes = restore_if_displaced(retained, history, a, False)
            assert eager_bytes == (2 * state if a < m else 0) and deferred_bytes == 0
            assert live == history[a] and retained == history[0]
        assert snapshots == 64 * log
        intensity = (Fraction(work, 2*m*state), Fraction(work, 2*state))
        assert intensity == (1, m)
        cold_commit = Fraction(work, 3 * state)
        assert cold_commit == Fraction(2*m, 3)
        print(f"{m:2} {log//1024:8} {snapshots//1024:14} {snapshots//log:6}"
              f" {2*state:18},0                     {intensity[0]},{intensity[1]}")
    print(f"Partial restore across the profile: eager {2*endpoint//2**20} MiB, deferred 0 B")


def grams(q, k):
    return ([[dot(row, key) for key in k] for row in k],
            [[dot(row, key) for key in k] for row in q])


def shared_heads(rng):
    c, d, hk, hv = 64, 128, 16, 32
    def panel():
        return [[rng.uniform(-0.1, 0.1) for _ in range(d)] for _ in range(c)]

    q, k = [panel() for _ in range(hk)], [panel() for _ in range(hk)]
    calls = 0
    for h in range(hk):
        cached = grams(q[h], k[h])
        for value_head in (2*h, 2*h+1):
            parent = value_head // 2
            assert grams(q[parent], k[parent]) == cached
            calls += 1
    saved_per_gram = (calls - hk) * c**2 * d
    assert hv == 2 * hk == calls and saved_per_gram == 8388608
    print(f"KK/QK constructions: {calls} -> {hk} pairs; saved {saved_per_gram:,} MACs per Gram")
    # Coherent keys and queries, S0=0. On B, beta=(1/2,1/2), lambda=(1/2,1/2), v=(2,0).
    # A's shared inverse is applied to B's own RHS and B's own decay weights.
    rhs = [[1.0], [0.0]]
    readouts = []
    for gate, decay in ((0.5, 0.5), (1.0, 1.0)):
        u = matmul(inverse_lower([[1, 0], [gate * decay, 1]]), rhs)
        readouts.append(0.5 * u[0][0] + u[1][0])
    assert readouts == [0.25, -0.5]
    print("Divergent gates: correct readout 0.25, borrowed inverse -0.5, absolute error 0.75")

    # Count live FP32 accumulators over one wave64, plus 32 other VGPRs per lane.
    def regs(heads, width):
        return 32 + (heads * 16 * width + 63)//64

    def smem(width):
        # One BF16 panel each for Q and K, one per head for V.
        return 2*c*d*2 + 2*c*width*2

    assert [regs(1, d), regs(2, d), regs(2, d//2)] == [64, 96, 64]
    for b in range(1, d+1):
        assert (regs(2, b) <= 64) == (smem(b) <= 48*1024) == (b <= 64)
    assert 4*64*64*4 == 64*1024
    assert 2*128**2*4 > 99*1024 >= smem(d)
    assert 2*(smem(64) + 1024) <= 100*1024 < 3*smem(64)
    assert 64*1024 < 2*smem(64)
    print("VGPR/lane (one, pair, half-pair): 64, 96, 64; paired shared panels: 64 / 48 KiB")


def list_schedule(jobs, workers):
    loads = [(0, i) for i in range(workers)]
    for duration in jobs:
        time, worker = loads[0]
        heapq.heapreplace(loads, (time + duration, worker))
    return max(time for time, _ in loads)


def grid_schedule(jobs, workers):
    loads = [0] * workers
    for t, duration in enumerate(jobs):
        loads[t % workers] += duration
    return max(loads)


def waves(tiles, workers):
    return (tiles + workers - 1) // workers


def scheduling(rng):
    print("workers tiles waves efficiency   split makespans (k=2,3,4; tile times)")
    for g in (180, 164, 246):
        for t in sorted({g-1, g, g+1, 192, 2*g-1, 2*g, 2*g+1}):
            w = waves(t, g)
            split = [Fraction(waves(k*t, g), k) for k in (2, 3, 4)]
            for k in (1, 2, 3, 4):
                jobs = [1] * (k*t)
                assert grid_schedule(jobs, g) == list_schedule(jobs, g) == waves(k*t, g)
            print(f"{g:7} {t:5} {w:5} {100*t/(w*g):8.2f}%   " + ", ".join(map(str, split)))
        # Identical workers, all jobs ready, zero dispatch latency. Long jobs align on worker 0.
        jobs = [9 if t % g == 0 else 1 for t in range(3*g)]
        static, queue = grid_schedule(jobs, g), list_schedule(jobs, g)
        assert queue < static
        for sample in (jobs, [rng.randrange(1, 100) for _ in range(7*g+13)]):
            bound = Fraction(sum(sample), g) + Fraction(g-1, g)*max(sample)
            assert list_schedule(sample, g) <= bound
        sharp = [1]*(g*(g-1)) + [g]
        assert list_schedule(sharp, g) == Fraction(sum(sharp), g) + Fraction(g-1, g)*max(sharp)
        print(f"Heterogeneous 3G jobs: static {static}, queue {queue}; sharp instance {2*g-1}")

    g, t = 180, 192
    assert sum(b+g < t for b in range(g)) == 12 and g-12 == 168
    assert Fraction(t, waves(t, g)*g) == Fraction(8, 15)
    assert g // math.gcd(t, g) == 15
    assert Fraction(waves(15*t, g), 15) == Fraction(t, g)
    ideal = (2 - Fraction(t, g))/t
    exact = [(2 - Fraction(waves(k*t, g), k))/(k*t) for k in (2, 3, 4)]
    assert ideal == Fraction(7, 1440) and exact == [Fraction(1, n) for n in (768, 864, 1024)]
    print("192/180 per-claim break-even, ideal / split 2,3,4:",
          ", ".join(map(str, [ideal] + exact)))


def main():
    rng = random.Random(6019)
    print("FP64 maximum absolute errors over all accepted lengths (including empty and full)")
    print(" M    inverse       commit       readout")
    for m in (4, 8, 16):
        normal = run_prefixes(rng, m, 128)
        zero_gate = run_prefixes(rng, m, 7, reset=True)
        print(f"{m:2} " + " ".join(f"{max(x, y):12.3e}" for x, y in zip(normal, zero_gate)))
    rounding_and_traffic()
    shared_heads(rng)
    scheduling(rng)


if __name__ == "__main__":
    main()
