#!/usr/bin/env python3
"""Batch 25 Track 83. Run with python3 -B -Werror. All sizes are decimal SI."""

import heapq
import math
import random
import struct
from collections import Counter
from fractions import Fraction as F

MASKS = struct.Struct("<QQQ")
U32 = struct.Struct("<I")
FLOAT = struct.Struct("<f")
HALF = struct.Struct("<e")
SEED = 25083


def f32(x):
    return FLOAT.unpack(FLOAT.pack(x))[0]


def word32(x):
    return U32.unpack(FLOAT.pack(x))[0]


def from32(word):
    return FLOAT.unpack(U32.pack(word))[0]


def float_word(x, width):
    u = word32(x)
    if width == 32:
        return u
    # Round a finite FP32 input to nearest BF16, ties to even.
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16


def exponent(word, width):
    return (word >> (width - 9)) & 255


def best_window(hist):
    # ZipServ Algorithm 1 selects seven consecutive exponents. Lowest start wins ties.
    return max(range(250), key=lambda first: sum(hist[e] for e in range(first, first + 7)))


def tile_origins(rows, cols):
    if rows % 8 or cols % 8:
        raise ValueError("the fixture must contain complete 8 by 8 fragments")
    for r in range(0, rows, 8):
        for c in range(0, cols, 8):
            yield r, c


def encode_tbe(words, rows, cols, width, first):
    """One global start byte, then fragments of 3 masks, hit bytes and raw miss words."""
    assert width in (16, 32) and len(words) == rows * cols and 0 <= first < 250
    wire = bytearray([first])
    size, mb = width // 8, width - 9
    for r, c in tile_origins(rows, cols):
        planes = [0, 0, 0]
        hot, cold = bytearray(), bytearray()
        for lane in range(64):
            word = words[(r + lane // 8) * cols + c + lane % 8]
            tag = exponent(word, width) - first + 1
            if 1 <= tag <= 7:
                for bit in range(3):
                    planes[bit] |= ((tag >> bit) & 1) << lane
                literal = (word & ((1 << mb) - 1)) | ((word >> (width - 1)) << mb)
                hot.extend(literal.to_bytes(size - 1, "little"))
            else:
                cold.extend(word.to_bytes(size, "little"))
        wire.extend(MASKS.pack(*planes))
        wire.extend(hot)
        wire.extend(cold)
    return bytes(wire)


def tbe_lanes(wire, rows, cols, width):
    """Read the tag from three bitmaps and rank the selected payload in its stream."""
    first, size, mb = wire[0], width // 8, width - 9
    pos = 1
    view = memoryview(wire)
    for r, c in tile_origins(rows, cols):
        a, b, d = MASKS.unpack_from(wire, pos)
        present = a | b | d
        hits = present.bit_count()
        hot = pos + MASKS.size
        cold = hot + hits * (size - 1)
        pos = cold + (64 - hits) * size
        for lane in range(64):
            bit = 1 << lane
            rank = (present & (bit - 1)).bit_count()
            if present & bit:
                tag = ((a >> lane) & 1) + 2 * ((b >> lane) & 1) + 4 * ((d >> lane) & 1)
                off = hot + rank * (size - 1)
                literal = int.from_bytes(view[off:off + size - 1], "little")
                word = ((literal >> mb) << (width - 1)) | ((first + tag - 1) << mb)
                word |= literal & ((1 << mb) - 1)
            else:
                off = cold + (lane - rank) * size
                word = int.from_bytes(view[off:off + size], "little")
            yield r + lane // 8, c + lane % 8, word
    assert pos == len(wire)


def mac(acc, word, x, width):
    # Explicit binary32 multiply and add, in increasing column order for each row.
    return f32(acc + f32(from32(word << (32 - width)) * x))


def verify_float(words, wire, rows, cols, width, x):
    raw = []
    for r in range(rows):
        acc = 0.0
        for c, value in enumerate(x):
            acc = mac(acc, words[r * cols + c], value, width)
        raw.append(word32(acc))
    fused = [0.0] * rows
    differing_bits = count = 0
    for r, c, word in tbe_lanes(wire, rows, cols, width):
        differing_bits += (words[r * cols + c] ^ word).bit_count()
        fused[r] = mac(fused[r], word, x[c], width)
        count += 1
    differing_words = sum(ref != word32(value) for ref, value in zip(raw, fused))
    assert count == len(words) and differing_bits == differing_words == 0
    return differing_bits, differing_words


def huffman_cost(hist):
    """Weighted external path length, exactly the sum of all binary Huffman merges."""
    queue = list(hist.values())
    heapq.heapify(queue)
    cost = 0
    while len(queue) > 1:
        merged = heapq.heappop(queue) + heapq.heappop(queue)
        heapq.heappush(queue, merged)
        cost += merged
    return cost


def entropy(hist):
    n = sum(hist.values())
    return -math.fsum(k / n * math.log2(k / n) for k in hist.values())


def samples(rng, distribution, count, sigma):
    if distribution == "Gaussian":
        return [sigma * rng.gauss(0, 1) for _ in range(count)]
    if distribution == "Laplace":
        return [sigma / math.sqrt(2) * rng.choice((-1, 1)) * rng.expovariate(1)
                for _ in range(count)]
    if distribution == "heavy tail":
        # Gaussian scale mixture, 3% of coordinates at 12 times the background sigma.
        return [sigma * (12 if rng.random() < 0.03 else 1) * rng.gauss(0, 1)
                for _ in range(count)]
    raise ValueError(distribution)


def float_replay(label, words, rows, cols, width, first=None):
    hist = Counter(exponent(w, width) for w in words)
    if first is None:
        first = best_window(hist)
    hits = sum(hist[e] for e in range(first, first + 7))
    n = len(words)
    wire = encode_tbe(words, rows, cols, width, first)
    # Keep even near-max BF16 finite contributions within the range of this replay.
    x = [f32(((c * 71 + 23) % 257 - 128) / (128 * cols)) for c in range(cols)]
    differing_bits, differing_words = verify_float(words, wire, rows, cols, width, x)
    payload = len(wire) - 1
    bits = F(8 * payload, n)
    p = F(hits, n)
    assert bits == width + 3 - 8 * p
    h = entropy(hist)
    huff_total = (width - 8) * n + huffman_cost(hist)
    huff = F(huff_total, n)
    assert width - 8 + h <= float(huff) + 1e-12 and float(huff) <= float(bits)
    print(f"{label:23} {first:3} {hits:6}/{n:<6} {h:8.5f} {huff_total:7} {float(huff):9.5f}"
          f" {float(bits):9.5f} {payload:7} {len(wire):7} {n*width//8/len(wire):8.5f}"
          f" {differing_bits:3}/{differing_words:<3}")
    return bits


def signed(value, bits):
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


def encode_q8(raw, m):
    """FP16 scale, uint32 overflow mask, m uint32 low planes, signed-byte escapes."""
    assert len(raw) == 34 and 1 <= m <= 8
    planes = [0] * m
    mask, escapes = 0, bytearray()
    for i, u in enumerate(raw[2:]):
        value = signed(u, 8)
        if not -(1 << (m - 1)) <= value < (1 << (m - 1)):
            mask |= 1 << i
            escapes.append(u)
        for j in range(m):
            planes[j] |= ((u >> j) & 1) << i
    return raw[:2] + U32.pack(mask) + struct.pack(f"<{m}I", *planes) + escapes


def q8_lanes(wire, m):
    mask = U32.unpack_from(wire, 2)[0]
    planes = struct.unpack_from(f"<{m}I", wire, 6)
    off = 6 + 4 * m
    assert len(wire) == off + mask.bit_count()
    for i in range(32):
        bit = 1 << i
        if mask & bit:
            rank = (mask & (bit - 1)).bit_count()
            yield signed(wire[off + rank], 8)
        else:
            low = sum(((plane >> i) & 1) << j for j, plane in enumerate(planes))
            yield signed(low, m)


def quantize_k32(weights):
    # Construct native Q8_0 once. Both paths subsequently consume the same stored scale.
    scale = max(map(abs, weights)) / 127
    codes = bytes(round(w / scale) & 255 for w in weights) if scale else bytes(32)
    return HALF.pack(scale) + codes


def q8_mac(acc, scale_bits, lanes, x, xscale):
    dot = sum(v * a for v, a in zip(lanes, x, strict=True))
    return f32(acc + f32(f32(HALF.unpack(scale_bits)[0] * xscale) * dot))


def verify_q8(records, cols, m):
    x = [((i * 73 + 29) % 256) - 128 for i in range(cols)]
    ref = fused = 0.0
    hits = total = differing_bits = differing_words = rows = 0
    for i, raw in enumerate(records):
        c = (i * 32) % cols
        wire = encode_q8(raw, m)
        decoded = bytes(v & 255 for v in q8_lanes(wire, m))
        differing_bits += sum((a ^ b).bit_count() for a, b in zip(raw, wire[:2] + decoded, strict=True))
        xs = x[c:c + 32]
        xscale = 2.0 ** (-6 - (c // 32) % 3)
        ref = q8_mac(ref, raw[:2], struct.unpack_from("<32b", raw, 2), xs, xscale)
        fused = q8_mac(fused, wire[:2], q8_lanes(wire, m), xs, xscale)
        if c + 32 == cols:
            differing_words += word32(ref) != word32(fused)
            rows += 1
            ref = fused = 0.0
        hits += sum(-(1 << (m - 1)) <= v < (1 << (m - 1)) for v in struct.unpack_from("<32b", raw, 2))
        total += len(wire)
    assert rows * cols == 32 * len(records) and differing_bits == differing_words == 0
    assert total == (6 + 4 * m + 32) * len(records) - hits
    return hits, total, differing_bits, differing_words


def exhaustive():
    # Cycle every int8 through every K32 lane and vary FP16 scales, including specials.
    scales = (0x3c00, 0x8000, 0x0001, 0x7c00, 0x7e25)
    blocks = [scales[i % len(scales)].to_bytes(2, "little")
              + bytes((i + 79 * lane) % 256 for lane in range(32)) for i in range(256)]
    for m in range(1, 9):
        verify_q8(blocks, 32, m)
    # Test all BF16 patterns with both exceptional exponents also on the hot path.
    words = list(range(65536))
    for first in (0, 249):
        wire = encode_tbe(words, 256, 256, 16, first)
        verify_float(words, wire, 256, 256, 16, [1 / 512] * 256)
    print("Exhaustive BF16 x 2 windows and int8 x 32 lane positions x 8 widths:"
          " 0 differing stored bits, 0 differing FP32 GEMV words.")


def floating_experiments():
    print("\nTBE 8x8 | start hits/N H(exp) Huff total bits, Huff and TBE bits/w, payload B, wire B, raw/wire, bit/word diffs")
    # The layer-0 router Frobenius norm in the live numerical profile fixes its RMS.
    for width, rows, cols, sigma in ((16, 128, 256, .02), (32, 64, 2560, 28.6934 / math.sqrt(512 * 2560))):
        for i, distribution in enumerate(("Gaussian", "Laplace", "heavy tail")):
            rng = random.Random(SEED + 10 * width + i)
            words = [float_word(v, width) for v in samples(rng, distribution, rows * cols, sigma)]
            float_replay(f"{'BF16' if width == 16 else 'F32 router'} {distribution}", words, rows, cols, width)
    uniform = float_replay("BF16 uniform 256", list(range(65536)), 256, 256, 16)
    # Uniform on the 249 exponents outside a frozen 0..6 window, 64 occurrences each.
    misses = [(e << 7) | i for e in range(7, 256) for i in range(64)]
    worst = float_replay("BF16 uniform disjoint", misses, 249 * 8, 8, 16, 0)
    assert uniform == F(601, 32) and worst == 19


def q8_experiments():
    print("\nQ8_0 128x256 | m hits/32768 mean crest coded/raw B avg B/K32 saved bit/word diffs")
    print("Crest is peak/RMS of the source K32. One magnitude outlier per spiked block.")
    observed = {}
    for i, label in enumerate(("Gaussian", "Laplace", "spike 22-24", "spike 27-31")):
        rng = random.Random(SEED + i)
        records, crests = [], []
        for _ in range(1024):
            w = samples(rng, "Laplace" if i == 1 else "Gaussian", 32, .02)
            if i >= 2:
                lo, hi = (22, 24) if i == 2 else (27, 31)
                w[rng.randrange(32)] = .02 * rng.choice((-1, 1)) * rng.uniform(lo, hi)
            crests.append(max(map(abs, w)) / math.sqrt(math.fsum(v*v for v in w) / 32))
            records.append(quantize_k32(w))
        for m in (4, 5):
            hits, coded, bits, words = verify_q8(records, 256, m)
            raw = 34 * len(records)
            saving = F(raw - coded, raw)
            print(f"{label:15} {m} {hits:5}/32768 {sum(crests)/len(crests):8.5f}"
                  f" {coded:5}/{raw} {coded/len(records):10.6f} {float(saving):+9.4%} {bits}/{words}")
            if m == 4:
                if i >= 2:
                    assert F(15, 100) <= saving <= F(28, 100)
                    observed[label] = F(coded, 32 * len(records))
                elif i == 0:
                    assert saving < 0
    return observed


def roofs():
    # BW in GB/s and R in G equivalent operations/s, both per rank. Times in ps/weight.
    return (("sm_86", F("875.3"), 37300, 77500), ("gfx906", F("806.7"), 11760, 47030))


def roofline(observed):
    p = F(39, 40)
    bf, router = ((w + 3 - 8 * p) / 8 for w in (16, 32))
    q8 = F(26, 32)
    print("\nPer-rank fused model | GPU format M raw/packed B/w g d_max raw/fused ps/w (d=8 equiv ops/w)")
    for gpu, bw, fp, dot in roofs():
        for name, raw, packed, rate, rows in (
            ("BF16/index", 2, bf, fp, (1, 8)), ("F32 router", 4, router, fp, (1,)),
            ("BF16 PLE", 2, bf, fp, (0,)), ("Q8 q4=7/8", F(34, 32), q8, dot, range(1, 9)),
            *((label, F(34, 32), packed, dot, (1, 8)) for label, packed in observed.items())
        ):
            for m in rows:
                g, d = 2 * m, 8
                spare = packed * rate / bw - g
                raw_time = max(raw / bw, F(g, rate))
                fused = max(packed / bw, F(g + d, rate))
                assert (fused == packed / bw) == (d <= spare)
                print(f"{gpu:6} {name:12} {m} {float(raw):6.4f}/{float(packed):6.4f}"
                      f" {g:2} {float(spare):8.4f} {float(raw_time*1000):7.4f}/{float(fused*1000):7.4f}")
    for name, n, raw, b in (("routers", 48*512*2560, 4, router), ("indexers q+k", 2*12*640*2560, 2, bf),
                            ("PLE bank", 320001536*160, 2, bf)):
        print(f"{name}: {n*raw} -> {b*n} logical B at p=39/40")
    print(f"Fully eligible sm_86 M1 BF16 {12.5:.2f} -> {float(F('12.50')*bf/2):.2f} ms;"
          f" Q8_0 {7.93:.2f} -> {float(F('7.93')*26/34):.4f} ms at 26 B/K32.")
    # Independent MI50 instruction ledger. Count lane instructions per K32,
    # including unpack and scale work, with the reference M1/M8 issue efficiencies.
    bw, lane_rate = F("806.7"), F("91.85") * 64
    for m, efficiency in ((1, F(".28")), (8, F(".55"))):
        budget = 26 / bw * lane_rate * efficiency - (1 + 11 * m)
        print(f"gfx906 Q8 M{m}: {budget} = {float(budget):.5f} spare VALU lane instructions/K32")
    effective_rate = lane_rate * F(".55")
    for name, raw, g in (("IQ4_NL", 18, 57 + 11*8), ("Q6_K", F("26.25"), 28 + 14*8)):
        before = max(raw / bw, g / effective_rate)
        after = max(F(7, 10) * raw / bw, (g + 1) / effective_rate)
        assert before == g / effective_rate and after > before
        print(f"gfx906 M8 {name}: 30% fewer bytes, one extra VALU lane instruction/K32,"
              f" {float(before*1000/32):.5f} -> {float(after*1000/32):.5f} ps/weight")


if __name__ == "__main__":
    exhaustive()
    floating_experiments()
    roofline(q8_experiments())
