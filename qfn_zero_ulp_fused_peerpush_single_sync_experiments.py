"""Batch 25 Track 80. Run with python3 -B -Werror. CPU replay and timing models."""
import json
import math
import random
import struct
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from qfn_startup_lmhead_shadow_screen_experiments import decode_native, half_ticks

WIDTH, SITES, VOCAB = 2560, 96, 64
PROFILE = Path(__file__).resolve().parent / "docs/qfn_live_numerical_profile_q4kxl.json"
F32, HALF, RECORD = struct.Struct("<f"), struct.Struct("<e"), struct.Struct("<fI")
Q8 = struct.Struct("<e32b")
WT, ACT = 2**24, 4096  # integer ticks per unit of binary16 weight and query
SCALE = WT * ACT
EMPTY = RECORD.pack(-math.inf, 2**32-1)


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def fold(words):
    value = words[0]
    for x in words[1:]:
        value = f32(value + x)
    return F32.pack(value)


def peer_replay(ranks, m):
    """Standalone writes complete rows. Fused producers release rank-addressed tiles."""
    rng = random.Random(250080 + 16*ranks + m)
    size, tile = WIDTH*m, 64
    source = [[f32(math.ldexp(rng.uniform(-1, 1), rng.randint(-9, 25)))
               for _ in range(size)] for _ in range(ranks)]
    if ranks == 4:
        for part, value in zip(source, (2**24, 1, -2**24, 0)):
            part[0] = value
    standalone = [fold(column) for column in zip(*source)]
    diff = arrival_diff = 0
    for _ in range(ranks):
        for off in range(0, size, tile):
            order = list(range(ranks))
            rng.shuffle(order)
            if ranks == 4 and off == 0:
                order = [0, 2, 1, 3]
            inbox = {}
            for rank in order:
                inbox[rank] = b"".join(F32.pack(x) for x in source[rank][off:off+tile])
            data = {rank: [x[0] for x in F32.iter_unpack(raw)] for rank, raw in inbox.items()}
            for j in range(tile):
                expected = standalone[off+j]
                diff += fold([data[r][j] for r in range(ranks)]) != expected
                arrival_diff += fold([data[r][j] for r in order]) != expected
    assert not diff and (arrival_diff > 0) == (ranks == 4)
    print(f"peer TP{ranks} M{m}: {diff}/{ranks*size} words, arrival flips {arrival_diff}")


def two_tiles(window, floor, wire, setup):
    half = window/2
    service = floor + wire/2 + setup
    return max(window, half + service) + service


def boundary_ledger():
    print("96 isolated collective services (us): RTX FP16/FP32, MI50 FP32")
    for name, services in (("LL64 M1", (10.24, 11.26)), ("Bulk128 M8", (16.38, 20.48)),
                           ("direct M1", (12.15,))):
        print(f" {name}:", "/".join(f"{SITES*x:.2f}" for x in services))
    # Track 79's finite-payload prices already include M1 transmission.
    print("96 FP32 sites: baseline/standalone-2/fused-2 ms, bytes per GPU/fleet, "
          "cold-handoff us/GPU, useful wire bytes/GPU, serialization floor us/site")
    for tp, fabric, dram, floor, walls in (
            (2, 13.20, 875, 11.26, (7.197, 15.865, 24.220)),
            (4, 13.94, 806.7, 12.15, (6.492, 16.223, 30.293))):
        for m, window, wall in zip((1, 8, 16), (26, 44, 60), walls):
            sends = (tp-1)*WIDTH*4*m
            wire = ((0, 20.48-floor, (4331-127*floor)/97)[(1, 8, 16).index(m)]
                    if tp == 2 else (m-1)*(tp-1)*WIDTH*4/(1000*fabric))
            serial = window + floor + wire
            stripe = wall + SITES*(two_tiles(window, floor, wire, .75)-serial)/1000
            fused = wall + SITES*(two_tiles(window, floor, wire, 0)-serial)/1000
            handoff = SITES*2*m*WIDTH*4
            assert fused < stripe and (m != 1 or math.isclose(fused, wall))
            print(f" TP{tp} M{m}: {wall:.3f}/{stripe:.3f}/{fused:.3f} "
                  f"{handoff}/{tp*handoff} {handoff/(dram*1000):.3f} "
                  f"{SITES*sends} {sends/(fabric*1000):.3f}")


def read_profile():
    with PROFILE.open(encoding="utf-8") as f:
        profile = json.load(f)
    a = profile["package_a_hyperconnections_residuals_ple"]["post_proj_prefill"]
    attn, ffn = (a[k]["top8_channels"] for k in ("L47_attn", "L47_ffn"))
    hot = tuple(sorted((attn[0], attn[4], ffn[0], ffn[2])))
    assert hot == (192, 728, 951, 2187)
    b = profile["package_b_moe_router_experts_lmhead"]
    assert b["static_weights"]["lmhead_static"]["dtype"] == "Q8_0"
    head = b["final_norm_and_lmhead"]
    rows = head["per_step"]
    margins = head["all_64_lmhead"]["margin_d12"]
    assert len(rows) == margins["n"] == profile["capture"]["lmhead_predictions"] == 64
    assert sum(r["is_prefill"] for r in rows) == 1 and profile["architecture"]["hidden_dim_d"] == WIDTH
    for i, row in enumerate(rows):
        assert row["step"] == i and row["top1_id"] != row["top2_id"]
        assert abs(row["top1_logit"]-row["top2_logit"]-row["margin_d12"]) < .00011
    gaps = [r["margin_d12"] for r in rows]
    for x, key in ((.1, "frac_lt_0p1"), (.5, "frac_lt_0p5"), (1, "frac_lt_1p0")):
        assert sum(g < x for g in gaps)/len(gaps) == margins[key]
    print("all_64_lmhead.margin_d12", json.dumps(margins), "L47 split", hot)
    return rows, hot


@lru_cache(maxsize=None)
def l2opt_block(weights):
    """Exact L2 search for this fixture over signed binary16 scales and Q4_0 codes."""
    # weights are integer multiples of 1/1024. Compare SSE in binary16 subnormal ticks.
    xs = tuple(w*(WT//1024) for w in weights)
    hist = sorted(Counter(x for x in xs if x).items(), key=lambda pair: -abs(pair[0]))
    best, best_word = sum(n*x*x for x, n in hist), 0
    peak = max(map(abs, xs))
    for mag in range(1, 0x7c00):
        step = half_ticks(mag)
        if step > 2*peak:
            break  # all closest codes would be zero
        # The largest sample alone can rule out all scales with this magnitude.
        if max(0, peak-8*step)**2 >= best:
            continue
        for sign in (1, -1):
            loss = 0
            for x, count in hist:
                code = max(-8, min(7, (2*sign*x + step)//(2*step)))
                loss += count*(x-sign*step*code)**2
                if loss >= best:
                    break
            if loss < best:
                best, best_word = loss, mag + (0x8000 if sign < 0 else 0)
    delta = int(HALF.unpack(struct.pack("<H", best_word))[0]*WT)
    codes = [max(-8, min(7, (2*x*(1 if delta > 0 else -1)+abs(delta))//(2*abs(delta))))
             if delta else 0 for x in xs]
    assert sum((x-delta*c)**2 for x, c in zip(xs, codes)) == best
    return struct.pack("<H", best_word) + bytes((codes[j]+8) | ((codes[j+16]+8) << 4)
                                                for j in range(16))


def decode_q4(block):
    delta = int(HALF.unpack_from(block)[0]*WT)
    ns = [v & 15 for v in block[2:]] + [v >> 4 for v in block[2:]]
    return [delta*(n-8) for n in ns]


@lru_cache(maxsize=None)
def pack_native(codec, weights):
    """Q8_0 has 32 weights, Q6_K has 256 with sixteen signed subscales."""
    if codec == "Q8_0":
        stride = 1
        while max(map(abs, weights)) > 127*stride:
            stride *= 2
        return Q8.pack(stride/1024, *(round(x/stride) for x in weights))
    low, high, scales = bytearray(128), bytearray(64), []
    for group in range(16):
        values = weights[16*group:16*group+16]
        stride = 1
        while max(map(abs, values)) > 31*stride:
            stride *= 2
        scales.append(stride)
        for j, x in enumerate(values, 16*group):
            half, rem = divmod(j, 128)
            band, lane = divmod(rem, 32)
            code = 32 + round(x/stride)
            low[64*half+32*(band%2)+lane] |= (code & 15) << (4*(band//2))
            high[32*half+lane] |= (code >> 4) << (2*band)
    return bytes(low+high) + struct.pack("<16be", *scales, 1/1024)


@lru_cache(maxsize=None)
def native_ticks(block):
    if len(block) == Q8.size:
        d, *codes = Q8.unpack(block)
        return [int(d*1024)*c for c in codes]
    assert len(block) == 210
    return decode_native(block)


@dataclass
class Row:
    blocks: tuple
    native: list
    shadow: list
    hot_ticks: dict
    energies: dict
    max_weight: int


def make_rows(codec, hot):
    """Four contiguous quarters with clean leaders and progressively weaker challengers."""
    rng = random.Random(250080)
    patterns = [tuple(rng.randrange(-61, 62) for _ in range(32)) for _ in range(6)]
    width = 32 if codec == "Q8_0" else 256
    rows = []
    for i in range(VOCAB):
        quarter, slot = divmod(i, VOCAB//4)
        w = [0]*WIDTH
        w[quarter] = 1024
        if slot:
            w[4] = -1024
            w[32], w[64] = -128*(slot-1), -256*quarter if slot > 1 else 0
            for c in hot:
                w[c], w[c+1] = 5, 59
            # Cold residual energy concentrated in two of the eight feature groups.
            for b in (31, 32, 33, 50, 51, 52):
                w[32*b:32*b+32] = patterns[(slot+b) % len(patterns)]
        blocks = tuple(pack_native(codec, tuple(w[j:j+width])) for j in range(0, WIDTH, width))
        native = [x for block in blocks for x in native_ticks(block)]
        q4 = b"".join(l2opt_block(tuple(native[j:j+32])) for j in range(0, WIDTH, 32))
        assert len(q4) == 1440
        shadow = [x for j in range(0, len(q4), 18) for x in decode_q4(q4[j:j+18])]
        errors = [(x*(WT//1024)-y)**2 for x, y in zip(native, shadow)]
        energies = {}
        for split in (False, True):
            cold = errors.copy()
            if split:
                for c in hot:
                    cold[c] = 0
            for groups in (1, 4, 8):
                length = WIDTH//groups
                energies[groups, split] = [sum(cold[j:j+length]) for j in range(0, WIDTH, length)]
        hot_ticks = {c: int(HALF.unpack(HALF.pack(native[c]/1024))[0]*WT) for c in hot}
        assert all(hot_ticks[c] == native[c]*(WT//1024) for c in hot)
        rows.append(Row(blocks, native, shadow, hot_ticks, energies, max(map(abs, native))*(WT//1024)))
    return rows


def query(record, hot):
    """Place each recorded gap on a synthetic pair. Quantize features to ACT ticks."""
    peak = round(ACT*record["top1_logit"])
    gap = round(ACT*record["margin_d12"])
    leader = record["top1_id"] % 4
    a = {j: peak-gap-ACT*(18+(j-leader) % 4) for j in range(4)}
    a[leader] = peak
    a.update({4: gap, 32: ACT, 64: ACT})
    remainder = (ACT*record["h_norm"])**2 - sum(x*x for x in a.values())
    assert remainder > 0
    amplitude = round(math.sqrt(remainder/len(hot)))
    for j, c in enumerate(hot):
        a[c] = amplitude if j % 2 else -amplitude
    return sorted(a.items())


def exact_oracle(row, active):
    acc = 0.
    for j, x in active:
        acc = f32(acc + f32(row.native[j]/1024 * (x/ACT)))
    return acc


class Shard:
    def __init__(self, start, rows):
        self.start = start
        # Native Pass 2 lookup is [block][row within this shard].
        self.columns = tuple(zip(*(r.blocks for r in rows)))
        self.width = WIDTH//len(self.columns)

    def refine(self, row_id, active):
        slot, value, cursor = row_id-self.start, 0., 0
        for k, column in enumerate(self.columns):
            weights = native_ticks(column[slot])
            while cursor < len(active) and active[cursor][0] < (k+1)*self.width:
                j, x = active[cursor]
                product = f32(weights[j % self.width]/1024 * (x/ACT))
                value = f32(value + product)
                cursor += 1
        assert cursor == len(active)
        return RECORD.pack(value, row_id)


def winner(records):
    return max(records, key=lambda raw: (RECORD.unpack(raw)[0], -RECORD.unpack(raw)[1]),
               default=EMPTY)


def ceil_sqrt(n):
    floor = math.isqrt(n)
    return floor + (floor*floor < n)


def intervals(rows, active, hot, groups, split):
    a2 = [0]*groups
    for j, x in active:
        if not (split and j in hot):
            a2[j*groups//WIDTH] += x*x
    gamma_n = 2*len(active)  # bound separate normal binary32 products and additions
    l1 = sum(abs(x) for _, x in active)
    bounds = []
    for row in rows:
        center = sum(x*(row.hot_ticks[j] if split and j in hot else row.shadow[j])
                     for j, x in active)
        radius = sum(ceil_sqrt(e*a) for e, a in zip(row.energies[groups, split], a2))
        denom = 2**24-gamma_n
        rounding = (gamma_n*row.max_weight*l1+denom-1)//denom
        bounds.append((center-radius-rounding, center+radius+rounding))
    return bounds


def shard_pass(shards, bounds, active, global_seed):
    """Gather seed maxima only in the two-sync protocol. Empty shards send a sentinel."""
    size = len(bounds)//len(shards)
    cuts = [max(lo for lo, _ in bounds[s.start:s.start+size]) for s in shards]
    counts, gathered = [], []
    for s, cut in zip(shards, cuts):
        threshold = max(cuts) if global_seed else cut
        keep = [i for i in range(s.start, s.start+size) if bounds[i][1] >= threshold]
        gathered.append(winner(s.refine(i, active) for i in keep))
        counts.append(len(keep))
    return winner(gathered), counts


def shadow_replay(records, hot, codec):
    rows = make_rows(codec, hot)
    layouts = [(1, False), (4, False), (8, False), (8, True)]
    stats = Counter()
    by_tp = {tp: [Shard(i, rows[i:i+VOCAB//tp]) for i in range(0, VOCAB, VOCAB//tp)]
             for tp in (2, 4)}
    for record in records:
        active = query(record, hot)
        logits = [exact_oracle(row, active) for row in rows]
        reference = winner(RECORD.pack(z, i) for i, z in enumerate(logits))
        ranked = sorted(logits, reverse=True)
        assert abs(ranked[0]-ranked[1]-record["margin_d12"]) < 1/ACT
        previous = None
        for groups, split in layouts:
            raw = intervals(rows, active, hot, groups, split)
            # Intersect certified enclosures when group ceilings or changed centers differ.
            bounds = ([(max(l, p), min(u, q)) for (l, u), (p, q) in zip(raw, previous)]
                      if previous else raw)
            previous = bounds
            assert all(lo <= z*SCALE <= hi for (lo, hi), z in zip(bounds, logits))
            for tp, shards in by_tp.items():
                single, local = shard_pass(shards, bounds, active, False)
                double, glob = shard_pass(shards, bounds, active, True)
                key = (tp, groups, split)
                delta = [a-b for a, b in zip(local, glob)]
                assert min(delta) >= 0
                for candidate in (single, double):
                    stats[key, "ids"] += candidate[4:] != reference[4:]
                    stats[key, "words"] += candidate[:4] != reference[:4]
                stats[key, "local"] += sum(local)
                stats[key, "global"] += sum(glob)
                stats[key, "excess"] += max(delta)
    print(codec, "64 steps: TP G hot / one-rows two-rows sum(max-rank-excess) ID/word diffs")
    for tp in (2, 4):
        for g, split in layouts:
            key = (tp, g, split)
            values = [stats[key, name] for name in ("local", "global", "excess", "ids", "words")]
            assert values[-2:] == [0, 0]
            print(f" TP{tp} G{g} hot={int(split)}:", *values)
        cohort_excess = [stats[(tp, g, split), "excess"] for g, split in layouts]
        assert all(tighter < previous for previous, tighter in zip(cohort_excess, cohort_excess[1:]))


def controls():
    # Inclusive cutoff and lowest global ID preserve even the winning signed-zero word.
    tie = [RECORD.pack(0., 8), RECORD.pack(-0., 2)]
    assert winner(tie) == tie[1] and tie[0][:4] != tie[1][:4] and RECORD.size == 8
    # One winner on rank 0, 4096 tied losing rows with tight zero upper bounds on rank 1.
    shards = [[1], [0]*4096]
    seeds = [max(shard) for shard in shards]
    local = [sum(u >= t for u in shard) for shard, t in zip(shards, seeds)]
    glob = [sum(u >= max(seeds) for u in shard) for shard in shards]
    one, two = .25*max(local), .25*max(glob)+8+2
    assert local == [1, 4096] and glob == [1, 0] and one > two
    print(f"flat: local={local} global={glob}, one/two {one:.2f}/{two:.2f} us")
    print("15 blk.48 hops: 30 -> 15 RTTs; 60 -> 45 launches; "
          "at assumed RTT 8 us + launch 2 us: 150 us gross before excess work")


def main():
    for tp in (2, 4):
        for m in (1, 8, 16):
            peer_replay(tp, m)
    boundary_ledger()
    records, hot = read_profile()
    for codec in ("Q8_0", "Q6_K"):
        shadow_replay(records, hot, codec)
    controls()


if __name__ == "__main__":
    main()
