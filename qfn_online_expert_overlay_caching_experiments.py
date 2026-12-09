"""Track 66. Run with python3 -B -Werror; all timings below are model times."""
from collections import Counter, OrderedDict
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
import json
from math import ceil, comb, floor
from pathlib import Path
import re
from struct import Struct

DATA = Path(__file__).resolve().parent / "docs/qfn_batch20_outofsample_validation.json"
CAPS = (16, 32, 50, 64, 128, 192)


def speed(hit, penalty, stall=0):
    """Serial time in GPU slot units, with exposed transfer time per slot."""
    return F(penalty) / (1 + (1 - hit) * (penalty - 1) + stall)


def null_overlap(experts, cap):
    total = comb(experts, cap)
    probabilities = {
        j: F(comb(cap, j) * comb(experts - cap, cap - j), total)
        for j in range(max(0, 2 * cap - experts), cap + 1)
    }
    assert sum(probabilities.values()) == 1
    mean = sum(j * p for j, p in probabilities.items())
    assert mean == F(cap**2, experts)
    return mean / (2 * cap - mean), sum(F(j, 2 * cap - j) * p for j, p in probabilities.items())


def audit_window_table(rows, rescue):
    """Cross-check the audit's f7/f15 table, including fields absent from the JSON."""
    audit = DATA.with_name("qfn_empirical_trained_qfn_mi50_audit.md").read_text(encoding="utf-8")
    section = audit.split("\n### 10.3 ", 1)[1].split("\n### 10.4 ", 1)[0]
    assert "cuts PCIe migration **`6–11×`**" in section
    digits = r"(\d+(?:\.\d+)?)"

    def ranges(cell):
        return [tuple(map(F, pair)) for pair in re.findall(digits + "–" + digits, cell)]

    table = {}
    for line in section.splitlines():
        if line.startswith("| **`"):
            cap, static, lru, prime, filtered = line.strip("|").split("|")
            table[int(re.search(digits, cap)[0])] = (static, lru, prime, filtered)
    assert set(table) == {50, 128, 192}
    for cap, (static, lru, prime, filtered) in table.items():
        row = rows[str(cap)]
        assert round(100 * row["oos_u_p5pf_to_hodec"]["hit_rate"], 1) == F(re.search(digits, static)[0])
        assert round(100 * row["rescue_b3_k16_u_hodec"]["hit_rate"], 1) == F(re.search(digits, prime)[0])
        hits, migrations, *net = ranges(filtered)
        assert migrations == {50: (F("3.9"), F("6.4")), 128: (F("5.6"), F("7.1")),
                              192: (F("3.8"), F("5.9"))}[cap]
        if cap == 50:
            assert hits == (38, 46) and net == [(F("1.36"), F("1.42"))]
            _, eager, _ = ranges(lru)
            # Envelope across rounded summaries; the individual windows are unpaired.
            envelope = eager[0] / migrations[1], eager[1] / migrations[0]
            assert tuple(map(round, envelope)) == (6, 11)
        else:
            prefix = f"C{cap}_2hit_lfu_k8_"
            assert [h / 100 for h in hits] == rescue[prefix + "hit"]
            assert list(net[0]) == rescue[prefix + "net_4x"]
            if cap == 192:
                assert list(net[1]) == rescue[prefix + "net_10x"]


def audit_archive():
    with DATA.open(encoding="utf-8") as stream:
        data = json.load(stream, parse_float=F)
    assert data["schema"] == "qfn.batch20_oos_validation.v1"
    capture = data["heldout_capture"]
    assert (capture["prefill_tokens"], capture["decode_steps"]) == (554, 31)
    rows = data["track63b_cross_prompt_residency_and_rescues"]["by_C"]
    rocm = data["track63_rocm_l47_kld_and_track62_heldout_router"]["track63b_residency"]
    cuda = data["cuda_track62_audit_and_track63_65_silicon_summaries"]["track63_cuda_live_speculative_2x3090"]
    assert set(map(int, rows)) == set(CAPS)
    assert (cuda["transactions_measured"], cuda["layer_evals"], cuda["token_diffs"]) == (213, 213 * 48, 0)

    # Independent decimal checkpoints in percent, displayed to two places.
    # p595/HO PF, p595/HO DEC, p595 PF -> HO PF/DEC, PF-prime k8/k16 -> HO DEC.
    expected = (
        (38.52, 32.52, 51.88, 48.74, 4.58, 10.71, 24.85, 28.81),
        (53.69, 48.65, 72.77, 67.43, 8.11, 18.46, 31.63, 39.54),
        (65.27, 60.51, 85.77, 79.66, 11.51, 25.40, 38.21, 45.93),
        (72.10, 67.23, 91.92, 86.34, 14.01, 31.02, 43.38, 50.56),
        (90.26, 84.63, 99.69, 99.09, 25.10, 50.10, 60.83, 67.41),
        (97.10, 92.80, 100, 100, 36.54, 62.04, 72.00, 77.78),
    )
    print("Archive    capacity    in-sample PF/DEC (p595, HO)    OOS PF/DEC    prime 8/16 (percent)")
    for cap, check in zip(CAPS, expected):
        row = rows[str(cap)]
        assert row["C"] == cap
        pf, dec, prime8, prime16 = (row[key]["hit_rate"] for key in (
            "oos_u_p5pf_to_hopf", "oos_u_p5pf_to_hodec", "rescue_b3_k8_u_hodec", "rescue_b3_k16_u_hodec"))
        values = [row["insample_" + key] for key in ("p5_pf", "ho_pf", "p5_dec", "ho_dec")]
        values += [pf, dec, prime8, prime16]
        assert tuple(round(100 * h, 2) for h in values) == tuple(F(str(h)) for h in check)
        print(f"{cap:19}", " ".join(f"{float(100*h):7.2f}" for h in values))
        assert pf < min(values[:2]) and dec < min(values[2:4])
        assert dec < row["pool_u_to_hodec"] and dec < prime8 <= prime16
        for key in ("oos_u_p5pf_to_hopf", "oos_u_p5pf_to_hodec", "rescue_b3_k16_u_hodec"):
            stats = row[key]
            assert abs(10 * (1 - stats["hit_rate"]) - stats["mean_cpu_misses_per_layer"]) <= F(1, 10000)
        assert round(speed(dec, 4), 3) == row["speedups"]["oos_u_p5pf_to_hodec"]["track63_formula_S4_serial"]
        if str(cap) in rocm:  # The independent ROCm residency block stops at 128.
            other = rocm[str(cap)]
            for src, dst in (("insample_ho_pf", "heldout_insample_pf"), ("insample_ho_dec", "heldout_insample_dec"),
                             ("phase_ho_pf_to_dec", "heldout_phase_pf_to_dec"), ("vram_gb_48L", "vram_gb_48L")):
                assert row[src] == other[dst]

    baseline, mean_j = null_overlap(512, 50)
    observed = rows["50"]["jacc_p5pf_hopf"]
    assert baseline == F(50, 974) and round(baseline, 4) == F("0.0513")
    assert baseline < mean_j < observed == F("0.059")
    print(f"PF Jaccard {float(observed):.3f}, random ratio of means {float(baseline):.6f}, mean J {float(mean_j):.6f}")
    rescue = cuda["rescue_2hit_lfu_k8_oos_C128_192"]
    audit_window_table(rows, rescue)
    assert rescue["C50_static_oos_hit"] == [F(".225"), F(".252")]
    assert rescue["C50_naive_lru_mig_per_L_tx"] == [F("20.4"), F("42.7")]
    for cap, vram, gain_pp, stall_ms in ((50, "7.52", "20.531", "23.65"),
                                         (128, "19.26", "17.312", "13.36"), (192, "28.88", "15.739", "9.5")):
        row = rows[str(cap)]
        dec = row["oos_u_p5pf_to_hodec"]["hit_rate"]
        prime = row["rescue_b3_k16_u_hodec"]["hit_rate"]
        assert row["vram_gb_48L"] == F(vram) and round((prime - dec) * 100, 3) == F(gain_pp)
        assert row["lru_warm595_ho_dec"]["pcie4_stall_ms_per_tok"] == F(stall_ms)
        print(f"C={cap} static S4/S10 {float(speed(dec,4)):.4f}/{float(speed(dec,10)):.4f}, prime +{gain_pp} pp")
    for cap, h, s4, s10 in ((128, (".684", ".710"), ("1.90", "1.96"), None),
                            (192, (".795", ".817"), ("2.28", "2.39"), ("3.51", "3.78"))):
        prefix = f"C{cap}_2hit_lfu_k8_"
        hits = rescue[prefix + "hit"]
        assert hits == list(map(F, h))
        for penalty, bounds in ((4, s4), (10, s10)):
            if bounds is not None:
                net = rescue[prefix + f"net_{penalty}x"]
                assert net == list(map(F, bounds))
                # Endpoints are rounded to 0.1 pp hit and 0.01x speed.
                ceiling = speed(max(hits) + F(".0005"), penalty)
                assert max(net) - F(".005") <= ceiling
                print(f"C={cap} k8 hit {h}, R={penalty} archived net {bounds}")


def check_laws():
    # Enumerate a small nonuniform probability space and every equal-cap pair.
    u = range(6)
    def mass(s):
        return sum((F(i + 1, 21) for i in s), F(0))

    for cap in range(1, 7):
        sets = [set(s) for s in combinations(u, cap)]
        for src in sets:
            for tgt in sets:
                j = F(len(src & tgt), len(src | tgt))
                assert 2 * cap * j / (1 + j) == len(src & tgt)
                assert mass(src) == mass(src & tgt) + mass(src - tgt) <= mass(src & tgt) + 1 - mass(tgt)
            assert F(sum(len(src & tgt) for tgt in sets), len(sets)) == F(cap**2, len(u))
    for gamma, expected_t in ((F(1, 2), 4), (F(3, 4), 8), (F(15, 16), 16)):
        initial, counts = 80, 3
        old, new = F(initial), F(0)
        crossing = None
        for t in range(1 + ceil(F(initial, counts))):
            assert old == gamma**t * initial and new == counts * (1 - gamma**t) / (1 - gamma)
            assert (old <= new) == (gamma**t <= counts / (counts + (1 - gamma) * initial))
            if old <= new and crossing is None:
                crossing = t
            old, new = gamma * old, gamma * new + counts
        assert 0 < crossing == expected_t < ceil(F(initial, counts))
    for k in (4, 8, 16):
        for n in range(193):
            windows = ceil(F(n, k))
            assert max(0, n - k * windows) == 0 and (windows == 0 or k * (windows - 1) < n)
    # A full LRU can reload a recurring ID. The first-load identity counts omit reloads.
    stream = [0, 1, 2, 0]
    assert len(set(stream)) == 3 and sum(i != j for i, j in zip([None] + stream, stream)) == 4
    for n1, n2 in ((5, 5), (6, 4)):
        stream = list(range(n1 + n2)) + list(range(n1, n1 + n2))
        freq = Counter()
        eager = filtered = 0
        for expert in stream:
            eager += freq[expert] == 0
            filtered += freq[expert] == 1
            freq[expert] += 1
        premium = sum(min(2, v) - min(1, v) for v in freq.values())
        assert (eager, filtered, premium) == (n1 + n2, n2, n2)
        assert F(eager - filtered, eager) == F(n1, n1 + n2)
    for r in (4, 10):
        for cost in (r - 2, r - 1, 2 * (r - 1), 2 * r):
            for uses in range(6):
                assert (uses * (r - 1) >= cost) == (uses >= ceil(F(cost, r - 1)))
                assert (uses * (r - 1) > cost) == (uses >= floor(F(cost, r - 1)) + 1)


# One layer, 512 experts, 16 tokens and 10 ordered slots per transaction.
E, C, K, PRIME_K = 512, 50, 8, 16
GAMMA = F(1, 2)
TRANSFER, OVERLAP = 6, 24  # GPU-slot time units per copy and per transaction
FP = Struct("<f")
WORD = Struct("<I")


def f32(x):
    return FP.unpack(FP.pack(x))[0]


def word(x):
    return WORD.unpack(FP.pack(x))[0]


def window(domain, t, stride=8):
    core = 16 * domain
    ring = 40 + 72 * domain
    result = []
    ri = si = 0
    for token in range(16):
        nr = 3 - token % 2
        ids = [core + (5 * token + j + t) % 20 for j in range(5)]
        ids += [ring + (stride * t + (ri + j) % 12) % 72 for j in range(nr)]
        ids += [200 + (40*t + si + j) % 312 for j in range(5 - nr)]
        ri += nr
        si += 5 - nr
        # Interleave the three groups, preserving a fixed slot order for all policies.
        result.append(tuple(ids[::2] + ids[1::2]))
        assert len(set(ids)) == len(ids) == 10
    counts = Counter(e for token in result for e in token)
    assert len(counts) == 72 and sum(v == 1 for v in counts.values()) == 40
    return result


def descending(ids, counts):
    return sorted(ids, key=lambda e: (-counts[e], e))


def training(stride=8):
    """Disjoint preceding windows train a source-heavy multi-domain base for every policy."""
    counts = Counter()
    for domain, windows in ((0, 32), (1, 2)):
        for t in range(-windows, 0):
            counts.update(e for token in window(domain, t, stride) for e in token)
    return counts


class History:
    """Two bits per expert encode 0, 1 or 2 distinct sightings in this prompt epoch."""

    def __init__(self):
        self.packed = bytearray((2 * E + 7) // 8)

    def observe(self, expert):
        index, field = divmod(expert, 4)
        shift = 2 * field
        count = min(2, 1 + ((self.packed[index] >> shift) & 3))
        self.packed[index] = (self.packed[index] & ~(3 << shift)) | (count << shift)
        return count


# Independent row-major host and column-major overlay kernels for a small FP32 GEMV.
# Signed non-dyadic inputs make the specified order of rounded operations observable.
WEIGHTS = tuple(tuple(tuple(f32(((23*e + 13*j + 7*i) % 53 - 26) / 17) for j in range(3))
                      for i in range(2)) for e in range(E))


def copy_weights(e):
    return tuple(zip(*WEIGHTS[e]))


def cpu(e, x):
    out = []
    for row in WEIGHTS[e]:
        acc = 0.0
        for w, arg in zip(row, x):
            acc = f32(acc + f32(w * arg))
        out.append(acc)
    return out


def gpu(columns, x):
    out = [0.0, 0.0]
    for col, arg in zip(columns, x):
        for i, w in enumerate(col):
            out[i] = f32(out[i] + f32(arg * w))
    return out


def fold(indexed_outputs):
    out = [0.0, 0.0]
    for slot, values in indexed_outputs:
        for i, value in enumerate(values):
            out[i] = f32(out[i] + f32(value * f32((slot + 1) / 19)))
    return tuple(map(word, out))


@dataclass
class Metrics:
    hits: int = 0
    slots: int = 0
    migrations: int = 0
    stall: int = 0
    diff_bits: int = 0

    def ratio(self, r):
        return speed(F(self.hits, self.slots), r, F(self.stall, self.slots))


class Cache:
    def __init__(self, policy, history):
        self.policy = policy
        base = descending(range(E), history)[:C]
        self.overlay = {e: copy_weights(e) for e in base}
        self.lru = OrderedDict.fromkeys(reversed(base))
        scale = F(1, 34) / (1 - GAMMA) if policy == "filtered" else 1
        self.scores = [history[e] * scale for e in range(E)]
        self.history = History()

    def route(self, e, x):
        hit = e in self.overlay
        values = gpu(self.overlay[e], x) if hit else cpu(e, x)
        if self.policy == "lru":
            if hit:
                self.lru.move_to_end(e)
            else:
                victim, _ = self.lru.popitem(last=False)
                del self.overlay[victim]
                self.overlay[e] = copy_weights(e)
                self.lru[e] = None
        return values, hit

    def publish(self, target):
        # All shadow words are copied before a new directory is published.
        fresh = target - self.overlay.keys()
        shadow = {e: self.overlay[e] for e in target if e in self.overlay}
        shadow.update((e, copy_weights(e)) for e in fresh)
        assert len(shadow) == C
        self.overlay = shadow
        return len(fresh)

    def finish_window(self, counts, prime):
        if self.policy == "lfu":
            for e, count in counts.items():
                self.scores[e] += count
            return self.publish(set(descending(range(E), self.scores)[:C]))
        assert self.policy == "filtered"
        self.scores = [GAMMA * v + counts[e] for e, v in enumerate(self.scores)]
        eligible = []
        for e, count in counts.items():
            seen = self.history.observe(e)
            if e not in self.overlay and (count >= 2 or seen >= 2):
                eligible.append(e)

        if prime:
            # Prompt PF target can only use observations available before DEC.
            target = set(descending(counts, counts)[:C])
            ins = descending(target - self.overlay.keys(), counts)[:PRIME_K]
            outs = descending(self.overlay.keys() - target, counts)[::-1][:len(ins)]
        else:
            ins, outs = [], []
            candidates = descending(eligible, self.scores)
            victims = descending(self.overlay, self.scores)[::-1]
            for e, v in zip(candidates[:K], victims):
                if self.scores[e] <= self.scores[v]:
                    break
                ins.append(e)
                outs.append(v)
        return self.publish((self.overlay.keys() - outs) | set(ins))


def simulate(policy, history, stride=8):
    cache = Cache(policy, history)
    phases = {"source": Metrics(), "PF": Metrics(), "DEC": Metrics()}
    windows = [(0, t, "source") for t in range(16)] + [(1, 0, "PF")] + [(1, t, "DEC") for t in range(1, 33)]
    for domain, t, phase in windows:
        stats = phases[phase]
        if phase == "PF":
            cache.history = History()
        counts = Counter()
        copies = 0
        for idx, slots in enumerate(window(domain, t, stride)):
            x = tuple(f32(((7 * t + idx + 3 * j) % 31 - 15) / 11) for j in range(3))
            reference = fold(enumerate(cpu(e, x) for e in slots))
            actual = []
            for e in slots:
                output, hit = cache.route(e, x)
                actual.append(output)
                counts[e] += 1
                stats.slots += 1
                stats.hits += hit
                copies += (not hit and policy == "lru")
            stats.diff_bits += sum((a ^ b).bit_count() for a, b in zip(reference, fold(enumerate(actual))))
        if policy in ("lfu", "filtered"):
            copies = cache.finish_window(counts, phase == "PF")
        if policy == "filtered":
            assert copies <= (PRIME_K if phase == "PF" else K)
        stats.migrations += copies
        stats.stall += max(0, copies * TRANSFER - (0 if policy == "lru" else OVERLAP))
    assert all(v.diff_bits == 0 and 0 < v.hits < v.slots for v in phases.values())
    return phases


def check_simulation():
    packed = History()
    assert len(packed.packed) == 128
    for expected in (1, 2, 2):
        assert all(packed.observe(e) == expected for e in range(E))
    # Confirm that changing the canonical order can change the observed output words.
    slots = window(1, 0)[0]
    vals = list(enumerate(cpu(e, (0.3, -0.7, 1.1)) for e in slots))
    assert fold(vals) != fold(reversed(vals))
    trained = training()
    runs = {p: simulate(p, trained) for p in ("static", "lru", "lfu", "filtered")}
    print("Synthetic held-out DEC    hits/slots    copies    exposed time    S4       S10     diff bits")
    for p, phases in runs.items():
        s = phases["DEC"]
        print(f"{p:21} {s.hits:5}/{s.slots} {s.migrations:8} {s.stall:12}", end=" ")
        print(f"{float(s.ratio(4)):8.4f} {float(s.ratio(10)):8.4f} {s.diff_bits:8}")
        for penalty in (4, 10):
            latency = s.hits + (s.slots - s.hits) * penalty + s.stall
            assert s.ratio(penalty) == F(s.slots * penalty, latency)
    hybrid = runs["filtered"]
    ratio = F(runs["lru"]["DEC"].migrations, hybrid["DEC"].migrations)
    print(f"DEC LRU/filtered copies {ratio} = {float(ratio):.4f}x; PF copies {hybrid['PF'].migrations}")
    assert 6 <= ratio == F(49, 8) <= 11 and 0 < hybrid["PF"].migrations <= PRIME_K
    # Changing just the ring stride illustrates the limits of the audit range.
    slower = training(stride=6)
    slow_lru = simulate("lru", slower, stride=6)["DEC"]
    slow_filtered = simulate("filtered", slower, stride=6)["DEC"]
    sensitivity = F(slow_lru.migrations, slow_filtered.migrations)
    assert sensitivity == F(736, 125)
    print(f"Stride 6 sensitivity: {slow_lru.migrations}/{slow_filtered.migrations} = {float(sensitivity):.4f}x")
    assert hybrid["DEC"].hits > runs["lfu"]["DEC"].hits
    for r in (4, 10):
        assert hybrid["DEC"].ratio(r) > max(runs[p]["DEC"].ratio(r) for p in ("static", "lru", "lfu"))
        # Also charge the entire PF and its uploads to this one request.
        times = {p: sum(s.hits + (s.slots - s.hits) * r + s.stall
                        for s in (phases["PF"], phases["DEC"])) for p, phases in runs.items()}
        assert times["filtered"] < min(times[p] for p in ("static", "lru", "lfu"))
        slots = hybrid["PF"].slots + hybrid["DEC"].slots
        print(f"PF-inclusive filtered S{r} {float(F(r * slots, times['filtered'])):.4f}")


if __name__ == "__main__":
    audit_archive()
    check_laws()
    check_simulation()
    print("All checks passed.")
