#!/usr/bin/env python3
"""Batch 25, Track 82. Read the two archived captures and run CPU-only scheduling models."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
import json
from pathlib import Path
from random import Random
from statistics import fmean
import struct


DOCS = Path(__file__).resolve().parent / "docs"
H, FR, K, EXPERTS, LAYERS = 2560, 640, 10, 512, 48
WEIGHTS = 3 * H * FR
BLOCKS = {"Q2_0": (32, 10), "Q4_K": (256, 144), "Q6_K": (256, 210), "Q8_0": (32, 34)}
PXB, MI50 = 13200, 13940  # decimal bytes per microsecond
ACTIVATIONS = 2 * H * 4  # one full FP32 input and returned output per participating row
CPU, GPU = 55, 5  # illustrative service per row in µs, common across quants and TP ranks
SEED = 2582


def expert_bytes(quant, tp):
    block, size = BLOCKS[quant]
    assert WEIGHTS % block == 0 and (WEIGHTS // block * size) % tp == 0
    return WEIGHTS // block * size // tp


def ship_us(rows, rate=PXB):
    return rows * (CPU + F(ACTIVATIONS, rate))


def fetch_us(quant, tp, rows, rate=PXB, slack=0):
    return max(0, F(expert_bytes(quant, tp), rate) - slack) + rows * GPU


def first_win(quant, tp, rate=PXB, slack=0):
    exposed = max(0, expert_bytes(quant, tp) - rate * slack)
    return exposed // (rate * (CPU - GPU) + ACTIVATIONS) + 1


@dataclass(frozen=True)
class Layer:
    attn_update: float
    ffn_update: float
    margin: float
    active_ids: int
    pair_union: float


def calibration():
    live = json.loads((DOCS / "qfn_live_numerical_profile_q4kxl.json").read_text())
    shift = json.loads((DOCS / "qfn_batch20_outofsample_validation.json").read_text())
    assert live["schema"] == "qfn.live_numerical_profile.v1"
    assert shift["schema"] == "qfn.batch20_oos_validation.v1"
    arch = live["architecture"]
    assert (arch["n_layers"], arch["moe_routed_experts"], arch["moe_top_k"],
            arch["hidden_dim_d"], arch["hc_streams_K"]) == (LAYERS, EXPERTS, K, H, 4)
    assert arch["hc_trunk_mixing_matrix_M"].startswith("I_4 ")
    hc = live["package_a_hyperconnections_residuals_ple"]["hc_operators_decode"]
    routers = live["package_b_moe_router_experts_lmhead"]
    dec = routers["router_decode"]
    pf, gen = routers["router_prefill"]["tokens_per_layer"], dec["tokens_per_layer"]
    assert (pf, gen) == (595, 63)
    assert [r["layer"] for r in dec["per_layer"]] == list(range(LAYERS))
    def update(layer, branch):
        return hc[f"L{layer:02d}_{branch}"]["w_post"]["trunk_update_ratio_mean"]

    layers = []
    for r in dec["per_layer"]:
        assert r["M"] == gen
        layers.append(Layer(update(r["layer"], "attn"), update(r["layer"], "ffn"), r["margin_p50"],
                            EXPERTS - r["dead_experts"], r["windows"]["2"]["mean"]))

    print(f"LIVE {LAYERS} layers x ({pf} prefill + {gen} decode) tokens, top {K}/{EXPERTS}")
    print("L   attn update  ffn update  router median gap  active IDs  temporal pair union")
    for i, x in enumerate(layers):
        print(f"{i:02}  {x.attn_update:10.5f}  {x.ffn_update:10.5f}  {x.margin:16.7f}"
              f"  {x.active_ids:10}  {x.pair_union:19.4f}")
    for field in ("attn_update", "ffn_update"):
        v = [getattr(x, field) for x in layers]
        print(f"{field} layer min/mean/max {min(v):.5f}/{fmean(v):.8f}/{max(v):.5f}")
    mass = dec["expert_skew"]["top50_expert_share"]["mean"]
    print(f"Live top-50 in-sample slot mass {mass:.6f}, mean cold slots/layer {K*(1-mass):.5f}")
    for m in (2, 4, 8, 16):
        union = dec["window_unique_experts"][str(m)]["mean"]
        print(f"Live M={m} mean distinct {union}, slots/mean distinct {K*m/union:.4f}")
    pair = dec["window_unique_experts"]["2"]["mean"]
    print(f"Temporal lag-1 mean intersection {2*K-pair:.4f}, share {(2*K-pair)/K:.5f}")

    by_c = shift["track63b_cross_prompt_residency_and_rescues"]["by_C"]
    capture = shift["heldout_capture"]
    print(f"Held-out {capture['prefill_tokens']} prefill + {capture['decode_steps']} decode")
    print("OOS C  J(PF,PF)  P595 PF->P595 DEC  P595 PF->HO PF  P595 PF->HO DEC"
          "  cold/layer  B3 K16 hit")
    for c in ("50", "128", "192"):
        r = by_c[c]
        oos = r["oos_u_p5pf_to_hodec"]
        assert abs(K * (1-oos["hit_rate"]) - oos["mean_cpu_misses_per_layer"]) < 0.00002
        print(f"{c:>5}  {r['jacc_p5pf_hopf']:.4f}    {r['phase_p5_pf_to_dec']:.6f}"
              f"           {r['oos_u_p5pf_to_hopf']['hit_rate']:.6f}"
              f"         {oos['hit_rate']:.6f}          {oos['mean_cpu_misses_per_layer']:.5f}"
              f"     {r['rescue_b3_k16_u_hodec']['hit_rate']:.6f}")
    heldout = shift["track63_rocm_l47_kld_and_track62_heldout_router"]["track63a_rmax"]["heldout_dec"]
    # The archived >4 occupancy counter is exactly the Q4_K TP1 modeled decision boundary.
    assert first_win("Q4_K", 1) == 5
    for width in (8, 16):
        r = heldout[f"M={width}"]
        eligible = r["rmax4_mean_experts_gt4_per_layer"]
        distinct = r["mean_unique_experts"]
        print(f"Held-out M={width} groups with >=5 rows: {eligible}/{distinct} per layer,"
              f" population share {eligible/distinct:.4%} before residency")
    return layers, by_c["50"]


def crossover_table():
    print("PXB per expert group: synchronous transfer µs, first strict weight win,"
          " and winner at 1/4/8/16 rows (F=ship, W=fetch)")
    for q in BLOCKS:
        for tp in (1, 2, 4):
            b = expert_bytes(q, tp)
            threshold = first_win(q, tp)
            winners = []
            for m in (1, 4, 8, 16):
                f, w = ship_us(m), fetch_us(q, tp, m)
                assert (w < f) == (m >= threshold)
                winners.append("F" if f < w else "W" if w < f else "=")
            assert fetch_us(q, tp, threshold-1) >= ship_us(threshold-1)
            assert fetch_us(q, tp, threshold) < ship_us(threshold)
            print(f"{q:4} TP{tp} {b:7} B  {float(F(b, PXB)):7.3f}  {threshold:2}"
                  f"  {' '.join(winners)}")
    low = F(expert_bytes("Q8_0", 1), 8*PXB) - F(ACTIVATIONS, PXB)
    high = F(expert_bytes("Q4_K", 4) - ACTIVATIONS, PXB)
    assert low < CPU - GPU < high
    print(f"Joint large-quant M=1 ship / M=8 fetch window: {float(low):.4f} <"
          f" CPU-GPU µs/row < {float(high):.4f}")
    iq2_xxs_tp2 = WEIGHTS // 256 * 66 // 2
    assert F(iq2_xxs_tp2, PXB) + GPU < ship_us(1)
    print(f"IQ2_XXS TP2 {iq2_xxs_tp2} B, singleton fetch {float(F(iq2_xxs_tp2, PXB)+GPU):.3f} µs")
    for rate in (PXB, MI50):
        print(f"{rate} B/µs Q8 TP1 transfer {float(F(expert_bytes('Q8_0', 1), rate)):.3f} µs")
        for slack in (50, 250):
            budgets = [[slack*rate // expert_bytes(q, tp) for tp in (1, 2, 4)] for q in BLOCKS]
            print(f"  slack {slack} µs, K_max by quant x TP {budgets}")


@dataclass(frozen=True)
class Contention:
    demand: F
    local: F
    share: F
    fee: F
    demand_compute: F = F(0)

    @property
    def baseline(self):
        return max(self.demand_compute + self.demand, self.local)

    @property
    def failed(self):
        return max(self.demand_compute + self.demand / (1 - self.share), self.local)

    @property
    def critical(self):
        return (self.failed - self.baseline + self.fee) / (self.failed - self.local)

    def gain(self, precision):
        return self.baseline - (precision*self.local + (1-precision)*self.failed + self.fee)


def contention_sweep():
    model = Contention(F(expert_bytes("Q4_K", 1), PXB), F(50), F(1, 2), F(2))
    print(f"Contention baseline {float(model.baseline):.4f} failed {float(model.failed):.4f}"
          f" µs, pi_crit={model.critical} ({float(model.critical):.6f})")
    for pi in (F(0), F(1, 4), F(1, 2), model.critical, F(3, 4), F(1)):
        gain = model.gain(pi)
        assert (gain > 0) == (pi > model.critical) and (gain < 0) == (pi < model.critical)
        print(f"  pi={float(pi):.6f} savings/launch {float(gain):+.4f} µs")
    print("Speculative share / critical precision / savings at pi=0.50 (µs)")
    for share in (F(0), F(1, 4), F(1, 2), F(3, 4)):
        case = Contention(model.demand, model.local, share, model.fee)
        assert case.gain(case.critical) == 0
        print(f"  {float(share):.2f} / {float(case.critical):.6f} / {float(case.gain(F(1, 2))):+.4f}")
    shipping = Contention(F(ACTIVATIONS, PXB), model.local, model.share, model.fee, F(CPU))
    assert GPU <= shipping.local and shipping.gain(shipping.critical) == 0
    print(f"M=1 shipping fallback: baseline {float(shipping.baseline):.4f},"
          f" failed {float(shipping.failed):.4f} µs, pi_crit {float(shipping.critical):.6f}")
    return model


def shift_replay(row, model):
    """A paired synthetic transition stream. Only the marginal C=50 hot rates come from JSON."""
    rng = Random(SEED)
    contexts = 16
    # Each context has a source-domain successor. In the target, rotate three of every four.
    def observe(target):
        context = rng.randrange(contexts)
        hot = row["oos_u_p5pf_to_hodec"]["hit_rate"] if target else row["phase_p5_pf_to_dec"]
        if rng.random() < hot:
            expert = rng.randrange(50)
        elif rng.random() < 0.95:
            offset = context
            if target and context % 4:
                offset = (context + 4) % contexts
            expert = 50 + offset
        else:
            expert = rng.randrange(50 + contexts, EXPERTS)
        return context, expert

    history = [deque(maxlen=32) for _ in range(contexts)]
    def propose(window):
        # All observations stay in the denominator, including resident hits.
        cold = Counter(e for e in window if e >= 50)
        if not cold:
            return None, F(0)
        candidate = max(cold, key=lambda e: (cold[e], -e))
        return candidate, F(cold[candidate], len(window))

    for _ in range(4096):
        c, e = observe(False)
        history[c].append(e)
    static = [propose(window)[0] for window in history]
    counts = {p: [0, 0] for p in ("source-static", "target-static", "target-online")}
    tests = 4096
    for target in (False, True):
        for _ in range(tests):
            c, e = observe(target)
            frozen = counts["target-static" if target else "source-static"]
            frozen[0] += 1
            frozen[1] += static[c] == e
            if target:
                guess, score = propose(history[c])
                if score > model.critical:
                    gated = counts["target-online"]
                    gated[0] += 1
                    gated[1] += guess == e
                history[c].append(e)  # observe exact route even when the gate declined a copy
    print("Synthetic co-activation shift at C=50: launches / timely cold hits /"
          " precision / µs saved per opportunity")
    for policy, (launched, hits) in counts.items():
        precision = F(hits, launched)
        print(f"  {policy}: {launched} / {hits} / {float(precision):.5f} /"
              f" {float(model.gain(precision)*launched/tests):+.4f}")
    assert counts["target-static"][1] < counts["source-static"][1]
    assert F(counts["target-static"][1], tests) < model.critical
    issued, correct = counts["target-online"]
    assert 0 < issued < tests and F(correct, issued) > model.critical


# Reduced-width arithmetic fixture. Every multiply and add has its own binary32 rounding.
WIDTH, RING_SLOTS = 6, 8
VECTOR = struct.Struct(f"<{WIDTH}f")


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def dot(a, b):
    value = 0.0
    for x, y in zip(a, b):
        value = f32(value + f32(x*y))
    return value


@lru_cache(maxsize=None)
def block(layer, expert):
    # Byte-exact immutable fixture images; CPU and GPU implement the same operation order.
    rng = Random(SEED + EXPERTS*layer + expert)
    return VECTOR.pack(*(rng.uniform(-1, 1) for _ in range(WIDTH)))


def copy_image(image):
    return memoryview(image).tobytes()


def expert_step(image, state):
    w = VECTOR.unpack(image)
    return tuple(f32(f32(x*w[i]) + f32(state[(i+1) % WIDTH]*w[(i+2) % WIDTH]))
                 for i, x in enumerate(state))


class Ring:
    """Two banks, each with tagged direct-mapped slots. The fault aliases their payloads."""
    def __init__(self, alias):
        self.tags = [[None]*RING_SLOTS for _ in range(2)]
        self.images = [[None]*RING_SLOTS for _ in range(2)]
        self.alias = alias

    def location(self, layer, expert):
        bank = layer % 2
        return bank, 0 if self.alias else bank, expert % RING_SLOTS

    def stage(self, layer, expert):
        bank, physical_bank, slot = self.location(layer, expert)
        self.images[physical_bank][slot] = copy_image(block(layer, expert))
        self.tags[bank][slot] = (layer, expert)  # publish only after completion

    def lookup(self, layer, expert):
        bank, physical_bank, slot = self.location(layer, expert)
        if self.tags[bank][slot] == (layer, expert):
            return self.images[physical_bank][slot]
        return None


@dataclass(frozen=True)
class Router:
    bias: list
    rows: list
    support: int

    def route(self, state):
        scores = [(f32(self.bias[e] + dot(self.rows[e], state)), e) for e in range(self.support)]
        scores.sort(key=lambda pair: (-pair[0], pair[1]))
        # Bounded synthetic gates travel with their exact slots.
        selected = [(e, f32(1 + abs(s))) for s, e in scores[:K]]
        total = 0.0
        for _, weight in selected:
            total = f32(total + weight)
        return [(e, f32(weight/total)) for e, weight in selected]


def routers_for(layers):
    rng = Random(SEED + 1)
    routers = []
    for x in layers:
        # IDs beyond the observed support are masked in this fixture. IDs/weights are synthetic.
        bias = [f32(rng.uniform(-1, 1)*x.margin*50) for _ in range(x.active_ids)]
        rows = [tuple(f32(rng.uniform(-0.7, 0.7)) for _ in range(WIDTH)) for _ in bias]
        routers.append(Router(bias, rows, x.active_ids))
    return routers


def replay(layers, routers, m, policy, *, reverse=False, alias=False):
    rng = Random(SEED + 2)
    states = [tuple(f32(rng.uniform(-1, 1)) for _ in range(WIDTH)) for _ in range(m)]
    ring = Ring(alias)
    counts = Counter()
    checkpoints = []
    exact_ids = []
    for layer, (stats, router) in enumerate(zip(layers, routers)):
        routes = [router.route(h) for h in states]
        exact_ids.append(tuple(tuple(e for e, _ in route) for route in routes))
        if layer + 1 < LAYERS and policy != "fiddler":
            # Before the current residual update, evaluate the NEXT router on the current h.
            predicted = Counter(e for h in states for e, _ in routers[layer+1].route(h) if e >= 50)
            budget = 250*PXB // expert_bytes("Q4_K", 2)
            for e, _ in predicted.most_common(budget):
                ring.stage(layer+1, e)
                counts["issued"] += 1

        groups = defaultdict(list)
        for token, route in enumerate(routes):
            for slot, (expert, gate) in enumerate(route):
                groups[expert].append((token, slot, gate))
        slots = [[None]*K for _ in states]
        for expert, jobs in sorted(groups.items()):
            resident = expert < 50
            image = None if resident else ring.lookup(layer, expert)
            if resident:
                path = "resident"
                image = block(layer, expert)
            elif image is not None:
                path = "staged"
            elif policy == "fiddler" or (policy == "hybrid" and len(jobs) < first_win("Q4_K", 2)):
                path = "ship"
                image = block(layer, expert)
            else:
                path = "fetch"
                image = copy_image(block(layer, expert))
            counts[path] += 1
            for token, slot, gate in jobs:
                h = states[token]
                if path == "ship":  # send activations, return full-precision partial output
                    y = VECTOR.unpack(VECTOR.pack(*expert_step(image, VECTOR.unpack(VECTOR.pack(*h)))))
                else:
                    y = expert_step(image, h)
                slots[token][slot] = tuple(f32(gate*v) for v in y)

        updated = []
        for h, contributions in zip(states, slots):
            residual = [0.0]*WIDTH
            for part in reversed(contributions) if reverse else contributions:
                residual = [f32(a+b) for a, b in zip(residual, part)]
            # Identity skip with update amplitudes driven by recorded branch ratios.
            # This is a reduced signed vector recurrence, not a reconstruction of captured states.
            updated.append(tuple(f32(f32(x + f32(stats.attn_update*h[(i+1) % WIDTH])) +
                                     f32(stats.ffn_update*residual[i])) for i, x in enumerate(h)))
        states = updated
        checkpoints.append(b"".join(VECTOR.pack(*h) for h in states))
    return b"".join(checkpoints), counts, exact_ids


def differences(a, b):
    assert len(a) == len(b) and len(a) % 4 == 0
    return sum(x != y for x, y in zip(struct.iter_unpack("<I", a), struct.iter_unpack("<I", b)))


def replay_suite(layers):
    routers = routers_for(layers)
    for m in (1, 8, 16):
        ref, _, route = replay(layers, routers, m, "fiddler")
        results = {}
        for policy in ("promoe", "hybrid"):
            actual, counts, ids = replay(layers, routers, m, policy)
            results[policy] = differences(ref, actual)
            assert results[policy] == 0 and ids == route
            assert 0 < counts["staged"] < counts["issued"]
            assert counts["fetch" if policy == "promoe" else "ship"] > 0
            if m >= 8 and policy == "hybrid":
                assert counts["fetch"] > 0
        swapped, _, _ = replay(layers, routers, m, "fiddler", reverse=True)
        aliased, _, _ = replay(layers, routers, m, "promoe", alias=True)
        order_diff, alias_diff = differences(ref, swapped), differences(ref, aliased)
        assert order_diff > 0 and alias_diff > 0
        print(f"M={m:2} checked {len(ref)//4:4} words/policy, {results},"
              f" order {order_diff}, alias {alias_diff}, hybrid groups {dict(counts)}")


def main():
    layers, row = calibration()
    crossover_table()
    model = contention_sweep()
    shift_replay(row, model)
    replay_suite(layers)


if __name__ == "__main__":
    main()
