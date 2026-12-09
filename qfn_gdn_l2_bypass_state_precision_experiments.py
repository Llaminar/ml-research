"""Track 61. Deterministic cache traces, GDN storage rollouts, and payload ledgers."""
from __future__ import annotations

import math
import random
import struct
from collections import OrderedDict
from fractions import Fraction

MIB = 1 << 20
GROUP = 1 << 16
LAYERS = 48
DECAYS = (0.5, 0.75, 0.9, 0.95, 0.99, 0.995, 0.999, 0.9999)
DEVICES = (("MI50 L2", 8), ("RTX 3090 L2", 6), ("7900 XTX Infinity Cache", 96))


class LRU:
    """Fully associative read-allocate LRU. A bypass read goes directly to memory."""

    def __init__(self, capacity: int, line: int = 64) -> None:
        assert capacity > 0 and capacity % line == 0
        self.line = line
        self.slots = capacity // line
        self.resident: OrderedDict[tuple[int, int], None] = OrderedDict()
        self.fetched = 0

    def scan(self, region: int, size: int, bypass: bool = False) -> None:
        assert size % self.line == 0
        if bypass:
            self.fetched += size
            return
        for offset in range(0, size, self.line):
            tag = region, offset
            if tag in self.resident:
                self.resident.move_to_end(tag)
            else:
                self.fetched += self.line
                self.resident[tag] = None
                if len(self.resident) > self.slots:
                    self.resident.popitem(last=False)


def graph(capacity: int, reuse: int, stream: int, passes: int, bypass: bool, *,
          layers: int = LAYERS, cold: bool = False, postscan: bool = True,
          upstream: bool = False, local: int = 0, line: int = GROUP) -> int:
    """Each layer has fresh weights. All regions are read in aligned ascending groups."""
    cache = LRU(capacity, line)
    for layer in range(layers):
        if cold:
            cache.resident.clear()
        cache.scan(0, reuse)
        for _ in range(passes):
            cache.scan(1 + layer, stream, bypass)
        if upstream:
            cache.scan(-1 - layer, capacity)
        if postscan:
            cache.scan(0, reuse)
    if local:
        # A terminal subphase of the last layer supplies the local traffic saving.
        cache.scan(layers + 1, local)
        cache.scan(layers + 2, capacity, bypass)
        cache.scan(layers + 1, local)
    return cache.fetched


def saved(capacity: int, reuse: int, stream: int, passes: int, **options) -> int:
    return (graph(capacity, reuse, stream, passes, False, **options)
            - graph(capacity, reuse, stream, passes, True, **options))


def cache_experiments() -> None:
    # An aligned group is entirely present or absent at group boundaries. A miss
    # evicts one entire oldest group, a hit promotes the entire group in order.
    # Cross-check aggregate simulation against independent 64-byte tags and misses.
    for passes in (1, 2, 8):
        for bypass in (True, False):
            for cold in (True, False):
                args = (8 * GROUP, 6 * GROUP, 3 * GROUP, passes, bypass)
                assert graph(*args, layers=6, cold=cold, line=64) == graph(
                    *args, layers=6, cold=cold)
    print("48-layer ideal LRU: baseline minus bypass, external reads in MiB")
    print("device                      cold    live  ratio   r=8     r=16  fit  upstream")
    for device, mib in DEVICES:
        capacity = mib * MIB
        reuse = 4 * GROUP
        local = (LAYERS - 1) * reuse // 2
        args = (capacity, reuse, capacity, 1)
        cold = saved(*args, cold=True, postscan=False, local=local)
        live = saved(*args, postscan=False, local=local)
        assert cold == local and live == cold + (LAYERS - 1) * reuse == 3 * cold
        assert saved(*args) == LAYERS * reuse
        # Even eight row passes have no cacheable weight reuse on a forward scan
        # of c+one group. An intervening ordinary load now removes all protection.
        phantom_args = (capacity, reuse, capacity + GROUP, 8)
        probe = saved(*phantom_args, layers=6, cold=True)
        upstream = saved(*phantom_args, upstream=True)
        fit = saved(capacity, reuse, capacity - reuse, 1)
        assert probe == 6 * reuse and fit == upstream == 0
        # u=7s => r=8 is a tie despite protection; one further group over c/8
        # ensures the joint footprint overflows on every modeled device.
        stream = capacity // 8 + GROUP
        hot = 7 * stream
        assert hot <= capacity < hot + stream
        for r in (1, 2, 8, 16):
            delta = saved(capacity, hot, stream, r)
            assert delta == LAYERS * (hot - (r - 1) * stream)
        tie = saved(capacity, hot, stream, 8)
        loss = saved(capacity, hot, stream, 16)
        print(f"{device:25} {cold/MIB:6.3f} {live/MIB:7.3f} {live/cold:5.2f}"
              f" {tie/MIB:5.1f} {loss/MIB:8.1f} {fit:4} {upstream:9}")
    print(f"Cold 6-layer polluted probe saves {probe/MIB:g} MiB; common eviction saves 0.")
    for order, refills in (((2, 1, 0), 1), ((0, 1, 2), 3)):
        cache = LRU(3, 1)
        for tag in (0, 1, 2, 3):
            cache.scan(tag, 1)
        before = cache.fetched
        for tag in order:
            cache.scan(tag, 1)
        assert cache.fetched - before == refills


F32 = struct.Struct(">f")
F16 = struct.Struct(">e")


def fp32(value: float) -> float:
    return F32.unpack(F32.pack(value))[0]


def fp16(value: float) -> float:
    return F16.unpack(F16.pack(value))[0]


def bf16(value: float) -> float:
    """Direct binary64 to BF16 round-to-nearest-even, including gradual underflow."""
    if value == 0.0 or not math.isfinite(value):
        return value
    _, exponent = math.frexp(value)
    spacing = math.ldexp(1.0, max(-133, exponent - 8))
    result = round(value / spacing) * spacing
    if abs(result) >= 2.0**128:
        return math.copysign(math.inf, value)
    return math.copysign(abs(result), value)


def q8_0(values: list[float]) -> list[float]:
    """K32 symmetric Q8_0: FP32 absmax/127, nearest-away codes, stored FP16 scale."""
    assert len(values) % 32 == 0
    decoded = []
    for start in range(0, len(values), 32):
        block = [fp32(x) for x in values[start:start + 32]]
        amax = max(map(abs, block))
        scale = fp32(amax / 127)
        inverse = fp32(1 / scale) if scale else 0.0
        stored_scale = fp16(scale)
        for x in block:
            code = math.floor(abs(fp32(x * inverse)) + 0.5)
            assert 0 <= code <= 127
            decoded.append(stored_scale * (code if x >= 0 else -code))
    return decoded


def exact_envelopes() -> None:
    print("\nAligned geometric envelope: lambda, gain, fraction attained at T=100000")
    for decimal in DECAYS:
        lam = Fraction(str(decimal))
        eps = Fraction(1, 1024)
        err = Fraction(0)
        for _ in range(64):
            err = lam * err + eps
        assert err == eps * (1 - lam**64) / (1 - lam)
        gain = 1 / (1 - lam)
        n = 100_000
        approx = 0.0
        for _ in range(n):
            approx = decimal * approx + 1
        frac = -math.expm1(n * math.log(decimal))
        assert math.isclose(approx / float(gain), frac, rel_tol=2e-12)
        print(f"{decimal:8g} {float(gain):9g} {frac:14.9f}")
    # A non-axis unit key and a nonzero rank-one update, checked exactly.
    k = (Fraction(3, 5), Fraction(4, 5))
    initial = (Fraction(2, 7), Fraction(-3, 11))
    for decay in DECAYS:
        lam = Fraction(str(decay))
        for beta in (0, Fraction(1, 2), 1, Fraction(3, 2), 2):
            dot = sum(a*b for a, b in zip(k, initial))
            after = [lam*(x-beta*dot*a) for a, x in zip(k, initial)]
            energy = sum(x*x for x in initial)
            assert sum(x*x for x in after) == lam**2*(energy-beta*(2-beta)*dot**2)
            assert sum(x*x for x in after) <= lam**2 * energy


def gdn_step(state, lam, beta, key, value):
    """Two key coordinates by 32 values, shared affine update for each storage path."""
    x, y = key
    dot = [x*a + y*b for a, b in zip(state[:32], state[32:])]
    residual = [beta * (target - lam * prediction) for target, prediction in zip(value, dot)]
    return ([lam*a + x*r for a, r in zip(state[:32], residual)]
            + [lam*b + y*r for b, r in zip(state[32:], residual)])


def quantized_rollouts() -> None:
    rng = random.Random(6119)
    formats = {
        "FP32": lambda xs: list(map(fp32, xs)),
        "FP16": lambda xs: list(map(fp16, xs)),
        "BF16": lambda xs: list(map(bf16, xs)),
        "Q8_0": q8_0,
    }
    worst = dict.fromkeys(formats, 0.0)
    maximum_ratio = dict.fromkeys(formats, 0.0)
    steps = 192
    for head in range(32):
        lam = DECAYS[head % len(DECAYS)]
        ref = [0.0] * 64
        states = {name: ref.copy() for name in formats}
        eps = dict.fromkeys(formats, 0.0)
        propagated = dict.fromkeys(formats, 0.0)
        for t in range(1, steps + 1):
            key = rng.choice(((0.6, 0.8), (-0.8, 0.6), (1.0, 0.0)))
            beta = rng.choice((0.0, 0.25, 1.0, 1.5))
            value = [rng.uniform(-0.5, 0.5) for _ in range(32)]
            ref = gdn_step(ref, lam, beta, key, value)
            for name, quantize in formats.items():
                raw = gdn_step(states[name], lam, beta, key, value)
                states[name] = quantize(raw)
                injection = math.dist(raw, states[name])
                error = math.dist(ref, states[name])
                eps[name] = max(eps[name], injection)
                propagated[name] = lam * propagated[name] + injection
                envelope = eps[name] * (-math.expm1(t * math.log(lam))) / (1 - lam)
                assert error <= propagated[name] + 2e-13
                assert propagated[name] <= envelope + 2e-13
                worst[name] = max(worst[name], error)
                if envelope:
                    maximum_ratio[name] = max(maximum_ratio[name], error / envelope)
    print(f"\n32 synthetic heads, {steps} GDN steps, Frobenius error vs binary64 reference")
    for name in formats:
        print(f"{name:5} max error {worst[name]:.8g}  max error/envelope {maximum_ratio[name]:.6f}")


def allocation() -> None:
    weights = [(1-lam)**-2 for lam in DECAYS] * 4
    uniform = 16
    target = sum(weights) * 2**(-2 * uniform)
    rate = [0.5 * math.log2(w / (target / len(weights))) for w in weights]
    contributions = [w * 2**(-2 * b) for w, b in zip(weights, rate)]
    assert all(math.isclose(x, target / 32) for x in contributions)
    assert math.isclose(sum(contributions), target)
    assert min(rate) > 0 and sum(rate) < len(weights) * uniform
    print(f"\nContinuous allocation: D={target:.9g}, uniform {32*uniform} bits,"
          f" optimal {sum(rate):.5f}, per-head {min(rate):.3f}..{max(rate):.3f}")
    all_slow = [0.999 + (i % 2) * 0.0009 for i in range(32)]
    eligible = sum(lam <= 0.9 for lam in all_slow)
    assert eligible == 0 and layer_bytes(32-eligible, eligible, 0) == 2*MIB
    print("All-slow policy obstruction: 0/32 eligible, 0 bytes saved.")


def layer_bytes(full: int, half: int, blocks: int) -> int:
    assert full + half + blocks == 32 and min(full, half, blocks) >= 0
    return (4*full + 2*half)*128**2 + blocks*(128**2 // 32)*34


def footprint() -> None:
    print("\nPayload MiB; layer counts reserve 1 MiB on each card (TP1 layer sizing)")
    print(" FP32 FP16 Q8_0   /layer   state   R+W TP1    R+W TP4/GPU  saved TP1  MI50/3090")
    for full, half, blocks in ((32, 0, 0), (16, 16, 0), (8, 24, 0), (0, 32, 0),
                               (8, 16, 8), (0, 0, 32)):
        layer = layer_bytes(full, half, blocks)
        state = 36 * layer
        traffic = state * 2
        slots = [(c*MIB - MIB) // layer for c in (8, 6)]
        for c, n in zip((8, 6), slots):
            assert MIB + n*layer <= c*MIB < MIB + (n+1)*layer
        print(f"{full:5} {half:4} {blocks:4} {layer/MIB:8.5f} {state/MIB:7.3f}"
              f" {traffic/MIB:9.3f} {traffic/(4*MIB):14.3f} {144-traffic/MIB:10.3f}"
              f"    {slots[0]}/{slots[1]}")
    mixed_state = 24*layer_bytes(12, 20, 0) + 12*layer_bytes(8, 24, 0)
    assert mixed_state == 48*MIB
    print("24 layers at 12/20/0 + 12 at 8/24/0: 48 MiB state, 96 MiB TP1,"
          " 24 MiB/TP4 GPU, 48 and 12 MiB saved respectively.")
    assert 36*32*128**2*4 == 75_497_472 == 72*MIB


def stagnation() -> None:
    delta = 2.0**-149
    lam = fp32(0.999)
    assert lam.as_integer_ratio() == (16_760_439, 16_777_216)
    st32 = half = bf = 0.0
    for step in range(1, 2001):
        # Here the dyadic intermediate has <=34 significant bits. Binary64 computes
        # it exactly, so rounding at the FP32 store emulates one correctly rounded FMA.
        st32 = fp32(lam * st32 + delta)
        half = fp16(0.999 * half + delta)
        bf = bf16(0.999 * bf + delta)
        assert half == bf == 0 and st32 / delta == min(step, 501)
    for quantize, spacing in ((bf16, 2.0**-133), (fp16, 2.0**-24)):
        assert quantize(spacing/2) == 0
        assert quantize(math.nextafter(spacing/2, spacing)) == spacing
    limit = Fraction.from_float(delta) / (1 - Fraction(999, 1000))
    assert limit == 1000 * Fraction.from_float(delta)
    print("\ndelta=2^-149, gradual underflow, units of delta:"
          " FP16=BF16=0, FP32 FMA=501, exact-real limit=1000; relative error at zero=100%")


def main() -> None:
    cache_experiments()
    exact_envelopes()
    quantized_rollouts()
    allocation()
    footprint()
    stagnation()


if __name__ == "__main__":
    main()
