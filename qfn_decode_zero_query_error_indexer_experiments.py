"""Track 76. Run with Python 3.10+, from any directory. All sizes count physical bytes."""
import json
import math
import random
import struct
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POOLS, D, HEADS, TOP = 4096, 128, 4, 512
MASKS = [tuple(h for h in range(HEADS) if m & (1 << h)) for m in range(16)]
SINGLES = (1, 2, 4, 8)
MODES = ("Q8/K8", "FP/K8", "2Q/K8", "2Q/K8 joint", "FP/K6", "2Q/K6 joint")
RHO = (0.0, 0.3, 0.7, 1.0)
NORM_FIELDS = ("q_L2", "k_L2", "q_Linf", "k_Linf", "k_crest_factor")
CDF_FIELDS = ("min", "p10", "p50", "s_513", "s_512", "p90", "s_64", "p99", "s_1")
RANKS = (0, 409.5, 2047.5, 3583, 3584, 3685.5, 4032, 4054.05, 4095)
# Numpy's linear percentile uses (I-1)*p. Exact order statistics use integer ranks.
EXPECTED = {
    "L3": ((11.098980, 10.918210, 2.849838, 2.635831, 2.733773),
           (.2005, 2.1693, 3.7135, 5.6121, 5.6127, 5.8987, 8.1169, 8.5509, 11.0843),
           7.96, .18506),
    "L23": ((11.254698, 11.398773, 2.883632, 3.087635, 3.064183),
            (1.3760, 3.0216, 4.4421, 6.4415, 6.4415, 6.6832, 8.7051, 9.0529, 13.8452),
            13.28, .26162),
    "L43": ((11.245910, 11.155491, 3.056217, 3.051780, 3.095943),
            (0, 1.4849, 3.5686, 5.7026, 5.7029, 5.9434, 7.8270, 8.2746, 12.2709),
            13.11, .26857),
}
MI_AMBIG = (16.82, 10.11, 5.90)
RTX_AMBIG = (23.2, 13.0, 7.1)
F32 = struct.Struct(">f")
U32 = struct.Struct(">I")
U = 2.0**-24


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def bits(x):
    return U32.unpack(F32.pack(x))[0]


def from_bits(i):
    return F32.unpack(U32.pack(i))[0]


def ceil32(x):
    """Least binary32 >= finite x, including negatives near zero."""
    y = f32(x)
    if y >= x:
        return y
    if y == 0:
        return from_bits(1)
    return from_bits(bits(y) + (1 if y > 0 else -1))


def floor32(x):
    return -ceil32(-x)


def upper_norm(v):
    n = math.hypot(*v)
    return ceil32(math.nextafter(n, math.inf)) if n else 0.0


def gamma(n):
    return (n * U) / (1 - n * U)


def fma_code(scale, code, acc):
    """RN32 of scale*integer+acc via exact signed dyadics, including halfway cases."""
    sn, sd = scale.as_integer_ratio()
    an, ad = acc.as_integer_ratio()
    den = max(sd, ad)
    value = sn * code * (den // sd) + an * (den // ad)
    mag = abs(value)
    shift = max(0, mag.bit_length() - 24)
    unit = 1 << shift
    k, r = divmod(mag, unit)
    k += 2*r > unit or (2*r == unit and k % 2)
    return math.ldexp(float(k if value >= 0 else -k), shift - (den.bit_length() - 1))


def dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b))


def fp_dot(a, b):
    """One binary32 rounding per product and per balanced adjacent-pair sum."""
    vals = [f32(x*y) for x, y in zip(a, b)]
    while len(vals) > 1:
        vals = [f32(vals[i] + vals[i+1]) for i in range(0, len(vals), 2)]
    return vals[0]


def native(q, k, scale):
    dots = [max(0.0, fp_dot(h, k)) for h in q]
    return f32(f32(f32(dots[0]+dots[1]) + f32(dots[2]+dots[3])) * scale)


def load_profile():
    with (ROOT / "data/qfn_empirical_activation_profile.json").open() as f:
        profile = json.load(f)
    spec = profile["model"]["indexer"]
    assert (spec["q_heads"], spec["head_dim"], spec["top_k_pools"]) == (HEADS, D, TOP)
    audit = (ROOT / "docs/qfn_empirical_trained_qfn_mi50_audit.md").read_text()
    section = audit.split("### 7.2 ", 1)[1].split("### 7.3 ", 1)[0]
    amd, nv = section.split("#### NVIDIA")
    for horizon, am, nv_frac in zip(("16K", "32K", "64K"), MI_AMBIG, RTX_AMBIG):
        row = next(s for s in amd.splitlines() if s.startswith("| `" + horizon + "`"))
        assert float(row.split("|")[4].strip().strip("`%")) == am
        row = next(s for s in nv.splitlines() if s.startswith("| `" + horizon + "`"))
        assert Fraction(row.split("|")[4].split("(")[1].split(")")[0])*100 == Fraction(str(nv_frac))
    print("Audit §7.2, 16K/32K/64K: MI50", MI_AMBIG, "RTX 3090", RTX_AMBIG)
    for layer, (norms, cdf, amb, width) in EXPECTED.items():
        idx = profile["layers"][layer]["indexer"]
        mags = idx["norms_and_magnitudes_16k"]
        assert tuple(mags[k]["p50"] for k in NORM_FIELDS) == norms
        for k in NORM_FIELDS:
            v = mags[k]
            assert v["min"] <= v["p10"] <= v["p50"] <= v["p90"] <= v["max"]
        assert tuple(idx["score_cdf"]["16k_I4096"][k] for k in CDF_FIELDS) == cdf
        single = idx["per_pool_int8_int4_exact_screening_16k"]["int8_exact_screen"]
        assert (single["ambig_pct"], single["mean_band_halfwidth"]) == (amb, width)
        print(layer, "medians", norms, "CDF", cdf, "FP/K8", amb, width,
              "16K RTX / FP and MI / FP", round(RTX_AMBIG[0]/amb, 4), round(MI_AMBIG[0]/amb, 4))
    return profile


def interpolate(rank, ranks, values):
    for i in range(1, len(ranks)):
        if rank <= ranks[i]:
            w = (rank-ranks[i-1]) / (ranks[i]-ranks[i-1])
            return values[i-1] + w*(values[i]-values[i-1])
    raise ValueError(rank)


def signs(pattern):
    return [(-1.0 if (pattern & m).bit_count() % 2 else 1.0) for m in (1, 2, 4, 7)]


class Fixture:
    """Fit the head Gram matrix, marginal medians and the published one-row score quantiles."""

    def __init__(self, idx, rho, seed, scale):
        self.rng = random.Random(seed)
        self.scale = scale
        self.cdf = [idx["score_cdf"]["16k_I4096"][k] for k in CDF_FIELDS]
        # Put both neighbours of fractional percentile knots on the reported value.
        self.knot_ranks, self.knot_scores = [], []
        for rank, value in zip(RANKS, self.cdf):
            for i in sorted({math.floor(rank), math.ceil(rank)}):
                self.knot_ranks.append(i)
                self.knot_scores.append(value)
        mags = idx["norms_and_magnitudes_16k"]
        qnorm, self.knorm, qinf, kinf, kcrest = (mags[k]["p50"] for k in NORM_FIELDS)
        self.kpeak = self.knorm * kcrest / math.sqrt(D)
        assert abs(self.kpeak / kinf - 1) < .003
        common, indiv = math.sqrt(rho), math.sqrt(1-rho)
        amp = qinf / (common + indiv)
        heads = [[] for _ in range(4)]
        self.gains = [[] for _ in range(4)]
        self.slopes = []
        # Eight character patterns give an orthogonal common vector and four head vectors.
        # Each pattern has one peak coordinate and seven equal-coordinate pairs.
        for p in range(8):
            weights = [0.65 + .7*self.rng.random() for _ in range(7)]
            factor = math.sqrt((qnorm*qnorm/8 - amp*amp)/2) / math.hypot(*weights)
            row = [amp] + [w*factor for w in weights for _ in range(2)]
            for h, sign in enumerate(signs(p)):
                vals = [f32(x*(common + indiv*sign)) for x in row]
                heads[h].extend(vals)
                self.gains[h].append(math.fsum(vals))
            total = math.fsum(g[p] for g in self.gains)
            self.slopes.append((total > 0) - (total < 0))
        self.q = [h + [0.0]*8 for h in heads]
        for i, h in enumerate(self.q):
            assert abs(math.hypot(*h)-qnorm) < 1e-6 and abs(max(map(abs,h))-qinf) < 1e-6
            assert all(abs(dot(h,j)/qnorm**2-rho) < 1e-7 for j in self.q[:i])
        slope = [dot(g, self.slopes) for g in self.gains]
        assert min(slope) > 0
        self.subslopes = [math.fsum(slope[h] for h in mask) for mask in MASKS[1:]]

    def key(self, pool):
        # Permute order statistics before assigning pool IDs. The 512/513 gap is explicit.
        rank = (2053*pool + 997) % POOLS
        target = interpolate(rank, self.knot_ranks, self.knot_scores) / self.scale
        for _ in range(1000):
            contrast = [self.rng.uniform(-.36, .36) for _ in range(4)]
            base = [dot(signs(p), contrast) for p in range(8)]
            dots = [dot(g, base) for g in self.gains]
            # All mask slopes are positive. The first mask to reach target solves max_S = target.
            t = min((target-math.fsum(dots[h] for h in mask))/s
                    for mask, s in zip(MASKS[1:], self.subslopes))
            center = [a + t*b for a, b in zip(base, self.slopes)]
            remaining = self.knorm**2 - self.kpeak**2 - 15*math.fsum(x*x for x in center)
            if remaining < 0 or max(map(abs, center)) >= self.kpeak:
                continue
            # Antisymmetric pair components change length and quantizer phase without changing dots.
            noise = [self.rng.uniform(-1, 1)*(self.kpeak-abs(x)) for x in center for _ in range(7)]
            multiplier = math.sqrt(remaining/2) / math.hypot(*noise)
            if any(abs(v)*multiplier + abs(center[i//7]) > self.kpeak for i,v in enumerate(noise)):
                continue
            k = []
            for i, a in enumerate(center):
                k.append(f32(a))
                for v in noise[7*i:7*i+7]:
                    b = v*multiplier
                    k.extend((f32(a+b), f32(a-b)))
            k.extend([f32(self.kpeak)] + [0.0]*7)
            assert abs(math.hypot(*k) - self.knorm) < 1e-6
            return k
        raise ValueError(("infeasible score", rank, target))


@dataclass
class Quant:
    scale: float
    codes: tuple
    recon: tuple
    err: tuple


def quant(v, limit):
    peak = max(map(abs, v))
    # Outward scale preserves endpoint coverage with a stored FP32 scale.
    scale = ceil32(peak / limit)
    codes = tuple(round(x/scale) if scale else 0 for x in v)
    recon = tuple(scale*z for z in codes)
    err = tuple(x-y for x, y in zip(v, recon))
    assert max(map(abs, codes)) <= limit and max(map(abs, err)) <= scale/2
    return Quant(scale, codes, recon, err)


@dataclass
class KeyRecord:
    scale: float
    codes: tuple
    error: float

    @classmethod
    def encode(cls, k, limit):
        q = quant(k, limit)
        return cls(q.scale, q.codes, upper_norm(q.err))


    def wire(self, width):
        """Little-endian two's-complement codes followed by the two FP32 fields."""
        mask = (1 << width)-1
        packed = sum((v & mask) << (width*i) for i,v in enumerate(self.codes))
        payload = packed.to_bytes(D*width//8, "little")
        return payload + struct.pack("<ff", self.scale, self.error)

    @classmethod
    def read(cls, data, width):
        size = D*width//8
        assert len(data) == size+8
        packed = int.from_bytes(data[:size], "little")
        sign = 1 << (width-1)
        mask = (1 << width)-1
        codes = tuple((((packed >> (width*i)) & mask) ^ sign)-sign for i in range(D))
        scale, error = struct.unpack_from("<ff", data, size)
        return cls(scale, codes, error)


@dataclass
class Support:
    norm: float
    l1: float
    proxy: float
    error: float


def supports(q, proxy):
    data = []
    for mask in MASKS:
        x = [math.fsum(q[h][j] for h in mask) for j in range(D)]
        y = [math.fsum(proxy[h][j] for h in mask) for j in range(D)]
        data.append(Support(upper_norm(x), ceil32(math.fsum(map(abs, x))), upper_norm(y),
                            upper_norm([a-b for a,b in zip(x,y)])))
    return data


class Query:
    def __init__(self, q, scale):
        self.q = q
        self.scale = scale
        self.first = [quant(h, 127) for h in q]
        self.second = [quant(a.err, 127) for a in self.first]
        recon1 = [a.recon for a in self.first]
        recon2 = [[a+b for a,b in zip(h, k.recon)] for h,k in zip(recon1,self.second)]
        self.support = [supports(q, x) for x in (q, recon1, recon2)]
        self.l2sum = math.fsum(self.support[0][m].norm for m in SINGLES)
        self.ratios = [math.hypot(*b.err)/math.hypot(*a.err) for a,b in zip(self.first,self.second)]

    def screen(self, key, joint, slices):
        # Everything below consumes only a resident query and the record.
        sk, codes, ek = key.scale, key.codes, key.error
        kn = ceil32(sk * math.sqrt(sum(k*k for k in codes)))
        true_kn = ceil32(kn + ek)
        centers, guards = [], []
        for h, (a, b) in enumerate(zip(self.first, self.second)):
            if slices == 0:
                c = f32(fp_dot(self.q[h], codes)*sk)
                guard = gamma(9)*self.support[0][SINGLES[h]].norm*kn
            else:
                d1 = sum(x*y for x,y in zip(a.codes, codes))
                assert abs(d1) <= 2064512
                v = f32(a.scale*d1)
                mass = abs(a.scale*d1)
                if slices == 2:
                    d2 = sum(x*y for x,y in zip(b.codes, codes))
                    assert abs(d2) <= 2064512
                    v = fma_code(b.scale, d2, v)
                    mass += abs(b.scale*d2)
                c = f32(sk*v)
                guard = gamma(3)*sk*mass
            centers.append(c)
            guards.append(guard)
        lo = hi = 0.0
        for m in (range(1,16) if joint else SINGLES):
            mask = MASKS[m]
            v = self.support[slices][m]
            # Mixed endpoint expansion. Bound true key norm from the stored record.
            radius = min(min(v.norm*ek, .5*sk*v.l1) + v.error*kn,
                         v.proxy*ek + v.error*true_kn)
            radius += math.fsum(guards[h] for h in mask)
            center = math.fsum(centers[h] for h in mask)
            if joint:
                lo, hi = max(lo, center-radius), max(hi, center+radius)
            else:
                lo += max(0.0, center-radius)
                hi += max(0.0, center+radius)
        # Reference depth = 1 product + 7 pair adds + 2 head adds + 1 scale.
        # The small binary64 bookkeeping allowance covers positive budget arithmetic and endpoints.
        mass = self.scale*self.l2sum*true_kn
        guard = gamma(11)*mass + 32*2.0**-52*(1+mass)
        return max(0.0, floor32(lo*self.scale-guard)), ceil32(hi*self.scale+guard)


def top(scores, ids, n):
    return sorted(ids, key=lambda i: (-scores[i], i))[:n]


def select(bounds, refine, reference):
    lo, hi = zip(*bounds)
    low_cut, high_cut = sorted(lo)[-TOP], sorted(hi)[-TOP]
    inside = [i for i,l in enumerate(lo) if l > high_cut]
    amb = [i for i,(l,h) in enumerate(bounds) if h >= low_cut and l <= high_cut]
    assert len(inside) <= TOP <= len(inside)+len(amb)
    # Only survivors are reread. DefIn membership needs no comparison, but its word is required.
    words = {i: refine(i) for i in inside + amb}
    chosen = top(words, inside + top(words, amb, TOP-len(inside)), TOP)
    oracle = top(reference, range(POOLS), TOP)
    ids = sum(a != b for a,b in zip(chosen,oracle))
    mismatches = sum(bits(words[i]) != bits(reference[j]) for i,j in zip(chosen,oracle))
    violations = sum(not (l <= x <= h) for x,(l,h) in zip(reference,bounds))
    assert (violations, ids, mismatches) == (0, 0, 0)
    # Binary32 endpoints are dyadic. Preserve the exact mean as a fraction.
    width = sum((Fraction(h)-Fraction(l) for l,h in bounds), Fraction()) / (2*POOLS)
    return len(amb), width


def scenario(idx, layer, rho, scale):
    fixture = Fixture(idx, rho, 76000 + int(layer[1:]), scale)
    query = Query(fixture.q, scale)
    keys = [fixture.key(i) for i in range(POOLS)]
    def refine(i):
        return native(fixture.q, keys[i], scale)
    reference = [refine(i) for i in range(POOLS)]
    scores = sorted(reference)
    for rank, target in zip(RANKS, fixture.cdf):
        actual = interpolate(rank, (math.floor(rank), math.ceil(rank)), (
            scores[math.floor(rank)], scores[math.ceil(rank)])) if rank % 1 else scores[int(rank)]
        assert abs(actual-target) < 3e-6, (layer,rho,rank,target,actual)
    results = []
    for limit in (127,31):
        records = [KeyRecord.encode(k,limit) for k in keys]
        width = 8 if limit == 127 else 6
        for rec in records[::257]:
            payload = rec.wire(width)
            assert len(payload) == (136 if width == 8 else 104)
            assert KeyRecord.read(payload, width) == rec
        paths = ((1,False),(0,False),(2,False),(2,True)) if limit == 127 else ((0,False),(2,True))
        for slices,joint in paths:
            bands = [query.screen(record,joint,slices) for record in records]
            results.append(select(bands, refine, reference))
    base = results[0][0]
    print(f"{layer} rho={rho:.1f} measured residual ratio {min(query.ratios):.6f}..{max(query.ratios):.6f}")
    for name,(count,width) in zip(MODES,results):
        print(f"  {name:12} {count:4}/{POOLS}  {100*count/POOLS:14.10f}%  "
              f"drop={100*(base-count)/POOLS:+14.10f} pp  HW={float(width):.8f} ({width})")
    for title, a,b in (("FP",4,1),("joint",5,3)):
        delta = results[a][0]-results[b][0]
        print(f"  K6-K8 {title} {delta:+d}/{POOLS} = {100*delta/POOLS:+.10f} pp  "
              f"{'PASS' if 16*delta < POOLS else 'FAIL'}")
    return results


def numerical_checks():
    # Both slices nonzero, with integer dots +1 and -1. A shared unit key scale suffices.
    z = Fraction(1) - Fraction(1,2**25)
    q = [127, 1, -2.0**-25, 127*2.0**-25, 0] + [0]*(D-5)
    key = quant([0, 1, 1, 0, 127] + [0]*(D-5), 127)
    a = quant(q, 127)
    b = quant(a.err, 127)
    d1 = sum(x*y for x,y in zip(a.codes,key.codes))
    d2 = sum(x*y for x,y in zip(b.codes,key.codes))
    assert (a.scale, b.scale, key.scale, d1, d2) == (1, 2**-25, 1, 1, -1)
    assert max(map(abs,b.err)) == max(map(abs,key.err)) == 0
    rounded = fma_code(b.scale, d2, f32(a.scale*d1))
    assert rounded == 1 and z < rounded and Fraction(rounded)-z == Fraction(1,2**25)
    assert floor32(float(z)) <= z <= ceil32(float(z))
    print("RN-even midpoint", z, "word", hex(bits(rounded)), "outward endpoints",
          hex(bits(floor32(float(z)))), hex(bits(ceil32(float(z)))))
    # Measured norm and coordinate contractions have counterexamples even in 128D.
    x = [127.0, .5] + [1/1016]*126
    first = quant(x,127)
    second = quant(first.err,127)
    assert second.err[-1] == first.err[-1] and math.hypot(*second.err)*127 > math.hypot(*first.err)
    assert quant([0.0]*D,127).scale == 0
    assert 128*127**2 == 2064512 < 2**24 < 2**31
    # Ties at a boundary retain low IDs; all equal zero-width intervals must survive.
    ref = [1.0]*POOLS
    assert select([(1.0,1.0)]*POOLS, ref.__getitem__, ref) == (POOLS, Fraction(0))
    assert 104+512*Fraction(1,16) == 136


def dispatch():
    bw = Fraction("0.936")
    paths = ((Fraction("13.4"),Fraction("53.6"),"dot4"),
             (Fraction("35.6")/bw,71/bw,"DP4A"),
             (Fraction("35.6")/bw,142/bw,"IMMA"))
    cuts = [(int(f*17/128),int(q*17/256),int(q*17/128)) for f,q,_ in paths]
    assert cuts == [(1,3,7),(5,5,10),(5,10,20)]
    conservative = tuple(int(Fraction(r*17, 256)) for r in (71,142))
    assert conservative == (4,9)
    print("Last FP/2Q/1Q rows, throughput divided by bandwidth:", cuts)
    print("Last RTX 2Q rows if 71/142 are already ops/B:", conservative)
    print("M  FP ops/B  2Q ops/B  MI50 / RTX DP4A / RTX IMMA (B=bandwidth, C=compute proxy)")
    for m in (1,2,4,8,16,32,512):
        ai = Fraction(128*m,17)
        tags = []
        for f,q,name in paths:
            if ai < f:
                tag = "FP:B"
            elif 2*ai < q:
                tag = "2Q:B"
            else:
                tag = "1Q:"+("B" if ai < q else "C")
            tags.append(name+"="+tag)
        print(m, ai, 2*ai, *tags)


def main():
    profile = load_profile()
    numerical_checks()
    dispatch()
    scale = f32(profile["model"]["indexer"]["scale"])
    for layer in EXPECTED:
        for rho in RHO:
            scenario(profile["layers"][layer]["indexer"], layer, rho, scale)
    print("PASS: 72 screens, 294912 score enclosures, 36864 winner ID/word pairs; zero differences.")


if __name__ == "__main__":
    main()
