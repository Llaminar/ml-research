"""Track 57. Read trained summaries, then exercise centering on separate CPU fixtures."""

import json
import math
import random
import struct
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from itertools import groupby
from pathlib import Path


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def sub(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def add(x, y):
    return tuple(a + b for a, b in zip(x, y, strict=True))


def mixture(weights, rows):
    return tuple(dot(weights, column) for column in zip(*rows, strict=True))


def centroid(rows):
    return mixture([Fraction(1, len(rows))] * len(rows), rows)


def energy(rows, center):
    residuals = [sub(row, center) for row in rows]
    return sum(dot(r, r) for r in residuals) / len(rows)


def read_profile():
    path = Path(__file__).resolve().parent / "data" / "qfn_empirical_activation_profile.json"
    profile = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    model = profile["model"]["main_attention"]
    assert (model["head_dim"], model["kv_heads"], model["gqa_ratio"]) == (256, 2, 12)
    print("Trained owner 0 at 16K. Conditional RMS uses rounded lag-64 p50 as all-pairs cosine.")
    print("layer  lag64 mean/p50     V p50  S max  D p50  centered PR  proxy RMS/gain/bits")
    for layer, expected in [("L3", "0.308"), ("L23", "0.733"), ("L43", "0.666")]:
        data = profile["layers"][layer]["main_attention"]
        lag = data["consecutive_cosine_similarity_16k"]["V"]["64"]
        spread = data["norms_and_value_spread_16k"]
        svd = data["svd_structure"]["V_global"]
        assert svd["centered"] and svd["dim"] == 256 and svd["n_samples"] == 8192
        proxy = lag["p50"].quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
        assert proxy == Decimal(expected)
        factor = math.sqrt(1 - float(proxy))
        print(f"{layer:5}  {lag['mean']:.5f}/{lag['p50']:.5f}  "
              f"{spread['V_L2']['p50']:6.3f}  {spread['S_V_global_per_coord_range']['max']:5.3f}  "
              f"{spread['D_V_per_64tok_block_max_dev']['p50']:5.3f}  "
              f"{svd['effective_rank_participation_ratio']:11.3f}  "
              f"{factor:.6f}/{1/factor:.5f}/{-math.log2(factor):.3f}")


def exact_rows():
    # Seeded rational banks exercise nonuniform masses, sparse selections, and a partial tail.
    rng = random.Random(57)
    rows = [tuple(Fraction(rng.randrange(-48, 49), 8) for _ in range(4)) for _ in range(137)]
    zero = (Fraction(0),) * 4
    mu = centroid(rows)
    cal = (Fraction(1, 8), Fraction(-5, 4), Fraction(9, 4), Fraction(3))
    base = energy(rows, zero)
    assert base == energy(rows, mu) + dot(mu, mu)
    assert dot(mu, mu) == sum(dot(a, b) for a in rows for b in rows) / len(rows)**2
    for shift in (cal, mu, zero, tuple(-a for a in mu), tuple(2*a for a in mu)):
        diff = sub(mu, shift)
        shifted = energy(rows, shift)
        assert shifted == energy(rows, mu) + dot(diff, diff)
        assert (shifted < base) == (dot(diff, diff) < dot(mu, mu)) == (dot(shift, shift) < 2*dot(mu, shift))
    assert energy(rows, tuple(-a for a in mu)) == base + 3*dot(mu, mu) > base

    def span(column):
        return max(column) - min(column)

    def deviation(column):
        avg = sum(column) / len(column)
        return max(abs(x - avg) for x in column)

    for col, offset in zip(zip(*rows), cal, strict=True):
        translated = [x - offset for x in col]
        assert span(col) == span(translated)
        affine_step = span(col) / 15
        codes = [round((x - min(col)) / affine_step) for x in col]
        assert codes == [round((x - min(translated)) / affine_step) for x in translated]
        for start in range(0, len(col), 64):
            block = col[start:start + 64]
            assert deviation(block) == deviation([x - offset for x in block])

    visits = 0
    for end in (1, 63, 64, 65, 127, 128, 137):
        prefix = rows[:end]
        weights = [Fraction((j*3 + 5) % 11 if j % 4 == 0 or j == end-1 else 0) for j in range(end)]
        z = sum(weights)
        raw = mixture(weights, prefix)
        reference = tuple(x / z for x in raw)
        centered = mixture(weights, [sub(row, cal) for row in prefix])
        assert add(tuple(x / z for x in centered), cal) == reference
        assert add(mixture([w/z for w in weights], [sub(row, cal) for row in prefix]), cal) == reference
        corrected = zero
        for start in range(0, end, 64):
            block, w = prefix[start:start + 64], weights[start:start + 64]
            # Commit only closed groups. The open tail has raw values and a zero offset.
            offset = centroid(block) if len(block) == 64 else zero
            residual = mixture(w, [sub(row, offset) for row in block])
            corrected = add(corrected, add(residual, tuple(sum(w)*a for a in offset)))
        assert corrected == raw
        visits += sum(w > 0 for w in weights)
    print(f"Exact rationals: variance, Gram, prompt shift, extrema and {visits} positive visits over 7 causal prefixes.")


def cosine_obstructions():
    # Long opposite-sign runs yield median +1 at every recorded lag and global mean zero.
    signs = [1] * 256 + [-1] * 256
    for lag in (1, 2, 4, 8, 16, 64):
        cosines = sorted(a*b for a, b in zip(signs, signs[lag:]))
        assert cosines[len(cosines)//2 - 1:len(cosines)//2 + 1] == [1, 1]
    assert sum(signs) == 0
    # Common norms with unequal residual norms. The exact factor is a token RMS.
    rows = [(Fraction(x),) for x in (1, 1, -1)]
    mean = centroid(rows)
    assert dot(mean, mean) == Fraction(1, 9)
    assert energy(rows, mean) == Fraction(8, 9)
    assert {abs(row[0] - mean[0]) for row in rows} == {Fraction(2, 3), Fraction(4, 3)}


def h64(block):
    assert len(block) == 64
    values = list(block)
    width = 1
    while width < 64:
        for start in range(0, 64, 2*width):
            for j in range(start, start + width):
                a, b = values[j], values[j + width]
                values[j], values[j + width] = a+b, a-b
        width *= 2
    return tuple(x / 8 for x in values)


def proxy_banks():
    # Construct equal-norm banks at the three proxy cosines. The paired transverse
    # components cancel exactly in real arithmetic, leaving the first coordinate.
    for cosine in (0.733, 0.666, 0.308):
        rows = []
        for j in range(1, 9):
            for sign in (-1, 1):
                row = [0.0]*64
                row[0], row[j] = math.sqrt(cosine), sign*math.sqrt(1-cosine)
                rows.append(row)
        mean = centroid(rows)
        pair_cos = sum(dot(x, y) for x in rows for y in rows) / len(rows)**2
        rotated = [h64(sub(x, mean)) for x in rows]
        assert math.isclose(pair_cos, cosine)
        assert all(math.isclose(dot(x, x), 1) for x in rows)
        assert math.isclose(math.sqrt(energy(rotated, (0.,)*64)), math.sqrt(1-cosine))


def ieee(x, fmt):
    return struct.unpack(fmt, struct.pack(fmt, x))[0]


def encode_group(group, q, stored_scales):
    peak = max(map(abs, group))
    step = peak / q
    if stored_scales:
        step = ieee(step, "<e")
    if not step:
        return tuple(0 for _ in group), step
    codes = [min(q, max(-q, round(x / step))) for x in group]
    return tuple(code*step for code in codes), step


def codec_witnesses():
    for q in (127, 31, 7):
        mu = (Fraction(1),) * 3
        x = (Fraction(2), Fraction(1, q), 1 + Fraction(1, 2*q))
        r = sub(x, mu)
        direct, s0 = encode_group(x, q, False)
        residual, s1 = encode_group(r, q, False)
        assert s0 == 2*s1 and s1 == Fraction(1, q)
        assert max(map(abs, sub(x, direct))) == s0 / 2
        assert max(map(abs, sub(x, add(mu, residual)))) == s1 / 2
        # A strict box bound does not determine an adaptive scale.
        exact, step = encode_group((Fraction(0),)*64, q, False)
        assert step == 0 and not any(exact)

    # Track 54's equal mixture of a signed pair already has zero mean.
    a = Fraction(8)*Fraction("9.92")/11
    transformed = (a,) + (a/14,)*63
    v = h64(transformed)
    assert h64(v) == transformed and dot(v, v) == dot(transformed, transformed)
    assert centroid([v, tuple(-x for x in v)]) == (0,)*64
    decoded, _ = encode_group(h64(v), 7, False)
    loss = max(map(abs, sub(h64(decoded), v)))
    assert 2*max(map(abs, v)) == Fraction("9.92") and loss == 63*a/(14*8)

    # Both inputs are normal binary16 numbers. Subtract, normalize (Z=1), restore in binary32.
    value, offset = ieee(2**-14, "<e"), ieee(-2048, "<e")
    direct = ieee(value, "<f")
    restored = ieee(offset + ieee(value - offset, "<f"), "<f")
    assert direct == 2**-14 and restored == 0
    # A common direction 2048 times the residual. Both cache representations are exact.
    w, r = 2**-13, -2**-11
    assert all(ieee(x, "<e") == x for x in (w, 1+r, r))
    z = ieee(1+w, "<f")
    raw = ieee(ieee(1 + w*(1+r), "<f")/z, "<f")
    centered = ieee(1 + ieee(ieee(w*r, "<f")/z, "<f"), "<f")
    assert raw == 1 and centered == 1 - 2**-24
    print(f"Exact codec fixtures: Q8/Q6/Q4 half-steps attain 2x; zero-mean H64-Q4 L∞ loss {float(loss):.5f}.")
    print(f"Binary32 replay: one token {direct:.12g} versus {restored:g}; exact residuals {raw:g} versus {centered:.12g}.")


def softmax(logits):
    anchor = max(logits)
    weights = [math.exp(x - anchor) for x in logits]
    z = math.fsum(weights)
    return [x / z for x in weights]


def decode_token(row, offset, q, rotate):
    reconstructed = []
    residual = sub(row, offset)
    for start in range(0, len(row), 64):
        group = residual[start:start + 64]
        transformed = h64(group) if rotate else group
        decoded, _ = encode_group(transformed, q, True)
        reconstructed.extend(h64(decoded) if rotate else decoded)
    return add(reconstructed, offset)


def online_blocks(ids, logits, decoded, offsets):
    # Combine touched blocks in exponential units relative to the running row maximum.
    anchor, denominator = -math.inf, 0.
    numerator = (0.,)*len(decoded[0])
    entries = zip(ids, logits, decoded, offsets, strict=True)
    for _, entries_in_block in groupby(entries, key=lambda item: item[0] // 64):
        block = list(entries_in_block)
        mu = block[0][3]
        block_max = max(logit for _, logit, _, _ in block)
        new_max = max(anchor, block_max)
        carry = math.exp(anchor - new_max)
        weights = [math.exp(logit - new_max) for _, logit, _, _ in block]
        mass = math.fsum(weights)
        pv = mixture(weights, [sub(row, mu) for _, _, row, _ in block])
        numerator = tuple(carry*old + residual + mass*offset
                          for old, residual, offset in zip(numerator, pv, mu, strict=True))
        denominator = carry*denominator + mass
        anchor = new_max
    return tuple(x/denominator for x in numerator)


def synthetic_replay():
    # Separate calibration and evaluation prompts. Four actual FP16 scales per token.
    rng = random.Random(1857)
    width = 256
    bias = tuple(rng.randrange(-50, 51)/16 for _ in range(width))
    drift = tuple(rng.randrange(-3, 4)/16 for _ in bias)

    def prompt(offset, count):
        return [tuple(ieee(c + rng.randrange(-16, 17)/32, "<e") for c in offset) for _ in range(count)]

    cal = tuple(ieee(x, "<e") for x in centroid(prompt(bias, 32)))
    rows = prompt(add(bias, drift), 96)
    zero = (0.,)*width
    local = tuple(ieee(x, "<e") for x in centroid(rows[:64]))
    assert energy(rows, cal) < energy(rows, zero)
    ids = [j for j in range(len(rows)) if j % 5 in (0, 3)]
    selected = [rows[j] for j in ids]
    logits = [rng.randrange(-24, 25)/8 for _ in ids]
    key_delta = [rng.randrange(-6, 7)/32 for _ in ids]
    gamma = max(map(abs, key_delta))
    diameter = max(max(col) - min(col) for col in zip(*selected))
    print("Synthetic held-out replay. L∞ token error with stored FP16 means/scales:")
    print("codec      raw       static    closed-block + raw tail")
    for q, rotate, label in [(127, False, "INT8"), (31, False, "INT6"), (7, False, "INT4"), (7, True, "H64 INT4")]:
        errors = []
        for mode in ("raw", "static", "block"):
            offsets = [cal if mode == "static" else local if mode == "block" and j < 64 else zero for j in ids]
            decoded = [row if mode == "block" and j >= 64 else decode_token(row, offset, q, rotate)
                       for j, row, offset in zip(ids, selected, offsets, strict=True)]
            eps = max(max(map(abs, sub(v, r))) for v, r in zip(selected, decoded, strict=True))
            for sharpness in (0, 1, 32):
                z = [x*sharpness for x in logits]
                p = softmax(z)
                t = softmax(add(z, key_delta))
                y = mixture(p, selected)
                assert max(map(abs, sub(mixture(p, decoded), y))) <= eps + 1e-12
                mixed = mixture(t, decoded)
                assert max(map(abs, sub(mixed, y))) <= diameter * math.tanh(gamma/2) + eps + 1e-12
                if mode == "block":
                    restored = online_blocks(ids, add(z, key_delta), decoded, offsets)
                    assert max(map(abs, sub(mixed, restored))) < 1e-12
            errors.append(eps)
        print(f"{label:8}  {errors[0]:.6f}  {errors[1]:.6f}  {errors[2]:.6f}")

    # Disjoint constant blocks have D_block=0. Opposing logit perturbations attain the
    # full row-diameter term; a constant value reconstruction offset attains eps itself.
    g = 0.5
    v = [(-1.,), (1.,)]
    p, t = softmax([g/2, -g/2]), softmax([-g/2, g/2])
    difference = mixture(t, v)[0] - mixture(p, v)[0]
    assert math.isclose(difference, 2*math.tanh(g/2))
    eps = 0.25
    shifted = [(x+eps,) for x, in v]
    assert math.isclose(mixture(t, shifted)[0] - mixture(p, v)[0], difference + eps)
    assert math.isclose(mixture(p, shifted)[0] - mixture(p, v)[0], eps)


def roofline():
    print("64K ideal full-block traffic and 12-layer QSA ceilings (FA2 ms / total ms / gain):")
    layouts = [(16, 8), (8, 8), (8, 4)]
    static = [256*(k+v)//8 + 8*((k < 16) + (v < 16)) for k, v in layouts]
    assert static == [776, 528, 400]
    tax = 2*256//64
    assert Fraction(tax, min(static)) == Fraction(1, 50)
    assert [Fraction(1024, b) for b in static] == [Fraction(128, 97), Fraction(64, 33), Fraction(64, 25)]
    for tp, fa, total, owners, bw in [(4, "19.95", "42.59", 1, 646), (1, "47.68", "70.31", 2, 540)]:
        fa, total = Fraction(fa), Fraction(total)
        assert round(12*512*2048*1024*owners / (fa*10**6)) == bw
        for size in static + [b+tax for b in static]:
            stage = fa*size/1024
            time = total - fa + stage
            assert stage <= fa and total/time <= total/(total-fa)
            print(f"TP{tp} {size} B  {float(stage):.5f} / {float(time):.5f} / {float(total/time):.5f}x")


def main():
    read_profile()
    exact_rows()
    cosine_obstructions()
    proxy_banks()
    codec_witnesses()
    synthetic_replay()
    roofline()


if __name__ == "__main__":
    main()
