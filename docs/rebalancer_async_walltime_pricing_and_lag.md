# Batch 30 · Track 100 · Pricing asynchronous TieredOverlay rebalancing

**Subtract exposed interference and shorten the earning horizon by the time to publication.** For the QFN example, an 800 µs copy at 25 ms/token loses one token. At 2.5 µs saved per token and 120 µs interference, the old signed score is $256(2.5)-800-120=-280$ µs. The new score is $255(2.5)-120=+517.5$ µs. The old unsigned field reports zero. [Lean witness](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L108)

**The unit of publication matters.** Price the complete dependent transaction once. Use Smith's ordering for work with independent activation times. Inside one atomic epoch, staging an expert first gives it no earlier inference credit.

## Source audit at `Llaminar/llaminar@ff587b6073`

| Site | Operational consequence |
|---|---|
| [Measurement contract, lines 5–26](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/ExpertTierTransferMeasurement.h#L5-L26) and [fields and saturating add, 35–91](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/ExpertTierTransferMeasurement.h#L35-L91) | Inference uses the old epoch during maintenance. Retain observed wall time. Device, host and transport intervals can overlap. Device timing may be disabled outside calibration. |
| [Policy defaults, 90–119](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/DeviceMoERebalancePolicyShared.h#L90-L119) | 256 tokens, 16 physical slots, four execution streams per GPU. Slot count and independent bandwidth are different quantities. |
| [Planning, 420–495](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L420-L495), [score fields, 840–855](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L840-L855) and [cycle order, 1870–1903](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L1870-L1903) | Bounded search and ranking use individual estimates. Keep co-critical candidates available for joint scoring. The ranking is a search heuristic, with no guarantee about physical queue order. |
| [Physical pricing, 1030–1084](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L1030-L1084), [cycle, 1086–1177](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L1086-L1177), [transaction, 1180–1280](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L1180-L1280) | Reciprocal rows quote the same wave, so take their max once. Longer shapes use conservative sums. Both gates currently subtract transfer plus interference after flooring the full-horizon projection. Preserve the composed participant makespan and phase veto. |
| [Shortfall and finalization, 1600–1675](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L1600-L1675) and [committed proof, 4668–4693](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L4668-L4693) | Keep rejection diagnostics, evidence validation and the committed net equation consistent with the new gate. |
| [Transport barrier, 5–8](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayTierMigrationTransport.cpp#L5-L8), [progress and wave clock, 521–594](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayTierMigrationTransport.cpp#L521-L594), [prepare and publish, 755–860](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayTierMigrationTransport.cpp#L755-L860) | Streams progress concurrently. All projections must be ready before bank preparation. The recorded wave time ends at staging, before selector publication. Include any remaining asynchronous delay in the lag estimate. |

## Decision rule

Use ns throughout. Let $P>0$ be old-epoch ns per routed token, $T$ asynchronous wall time until the new epoch is usable, $I$ exposed slowdown plus any synchronous fence, $H$ the token horizon and $g\ge0$ service ns saved per token. Count a token at time zero and give publication priority at an exact boundary. For $n=\lceil T/P\rceil$,

$$
V=g\max(0,H-n)-I,\quad V_0=gH-(T+I),\quad V-V_0=T-g\min(H,n).
$$

For $0\le T\le HP$, continuous accrual gives $V_{\rm cont}-V_0=T(1-g/P)$ and the discrete difference lies in $[T-g(T/P+1), T-gT/P]$. For $T>0$ the continuous sign changes at $g=P$. Discrete undervaluation requires $g\min(H,n)<T$. For example, $g=2,P=10,T=1,H=4,I=6$ gives legacy $+1$ and discrete zero. Strict false rejection occurs for $gn<gH-I<T$. Expiry gives a false acceptance when $n\ge H$ **and** $gH>T+I$. A high gain rate alone cannot imply expiry.

For $g>0$, strict profit starts **above** $n+I/g$, versus $(T+I)/g$ previously. The first profitable integer horizon is $n+\lfloor I/g\rfloor+1$. A division-free certificate is an integer $0\le j\le H$ with $T\le jP$ and $I+gj<gH$. Choosing the least such wall budget $j=n$ gives the exact test. For observed gain $G$ over $N>0$ tokens and minimum net $M$, production floors once. With $U=\max(0,H-n)$, require $GU\ge (I+M+1)N$. Testing only $GU>(I+M)N$ can accept a fractional nanosecond.

For an uncongested lane, continuous pre-expiry cost is $I+(g/P)T$. A capacity price $\mu\ge0$ adds $\mu T$ for occupied lane time. The old formula fixes $\mu=1-g/P$, or **0.9999** in the QFN example, and would require a negative price for $g>P$. With a backlog, use completion time for activation lag and charge capacity only on the job's own occupancy. Avoid charging a queue externality twice.

## C++20 replacement for the planning arithmetic

These are source replacements for the pinned lambdas. The [policy, lines 297–324](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthority.h#L297-L324) lacks token latency. Add the following inputs to the policy before `valid()`, require a positive period for this mode and freeze them for a proposal. Supply a measured cadence for the relevant workload. The delay is extra old-epoch time outside the quoted transfer, including any known queue and asynchronous preparation. Leave the fence at zero if interference already includes it.

```cpp
uint64_t token_period_ns = 0;
uint64_t extra_async_delay_ns = 0;
uint64_t publish_fence_ns = 0;
```

Insert after [the observed view at line 81](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L74-L83). Use the existing [unsigned 128-bit checked helpers](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityInternal.h#L746-L792). Splitting $G=qN+r$ avoids a potentially 192-bit product and preserves the fractional remainder.

```cpp
struct AsyncPrice { uint64_t gain, exposed, net; };
const auto async_price = [&](const auto &policy, WideCost G,
                             WideCost transfer, WideCost interference) {
    const uint64_t N = observed_evidence.tokenCount();
    const uint64_t P = policy.token_period_ns;
    const uint64_t H = policy.payoff_horizon_tokens;
    if (!N || !P) throw std::logic_error("Missing window or token period");
    WideCost C = transfer;
    checkedAddWide(&C, policy.extra_async_delay_ns, "activation time");
    const WideCost lag = C / P + (C % P != 0);
    const uint64_t U = lag < H ? H - static_cast<uint64_t>(lag) : 0;
    WideCost gain = checkedMultiplyWide(G / N, U, "whole service");
    checkedAddWide(&gain, (G % N) * U / N, "residual service");
    checkedAddWide(&interference, policy.publish_fence_ns, "exposed cost");
    return AsyncPrice{
        checkedCostToU64(gain, "realizable service"),
        checkedCostToU64(interference, "exposed cost"),
        checkedCostToU64(gain > interference ? gain - interference : 0, "net")
    };
};
```

Replace **426–439** with the following. Keep the subsequent assignments and eligibility tests.

```cpp
const auto quote = async_price(policy, service_gain_one_window, transfer, interference);
const WideCost projected_gain = quote.gain;
const WideCost net_benefit = quote.net;
```

Insert this common finalizer immediately after `CycleEconomyScore` at **876**.

```cpp
const auto finish_async = [&](CycleEconomyScore &s, const auto &policy, WideCost G,
                              WideCost transfer, WideCost interference) {
    const auto q = async_price(policy, G, transfer, interference);
    s.projected_service_gain_ns = q.gain;
    s.transfer_and_repack_ns = checkedCostToU64(transfer, "transfer wall");
    s.inference_interference_ns = q.exposed;
    s.projected_net_benefit_ns = q.net;
    s.payoff = q.net > policy.minimum_net_benefit_ns
        ? CyclePayoffDisposition::Accepted
        : (q.gain == 0 ? CyclePayoffDisposition::NoProjectedGain
                       : CyclePayoffDisposition::InsufficientPayoff);
};
```

In `score_economy_cycle`, replace **1148–1177**.

```cpp
finish_async(score, policy, service_gain_one_window,
             score.transfer_and_repack_ns, score.inference_interference_ns);
return score;
```

In `score_economy_transaction`, replace **1248–1279**. Keep the checks and the joint gain computation above it. This uses the existing conservative sum for uncalibrated shapes. Substitute a certified whole-wave wall estimate when available. Only one fence is charged.

```cpp
finish_async(score, policy, service_gain_one_window, transfer, interference);
return score;
```

At **1611** initialize `WideCost required_gain = 0;` so 1612–1628 compute the missing *realizable* gain against $I+M+1$. Keep the physical wall in the evidence. Version the host pricing convention and include the new inputs in the audit fingerprint. In the enabled, nonempty async branch of the evidence validator, use the following arithmetic after metadata checks. Mirror it in the committed time proof with zero minimum when that proof has no policy field. Preserve legacy validation for older and device-produced evidence.

```cpp
return projected_service_gain_ns >= projected_inference_interference_ns &&
       projected_net_benefit_ns ==
           projected_service_gain_ns - projected_inference_interference_ns &&
       projected_net_benefit_ns > minimum_net_benefit_ns;
```

Replaying the previous transfer-plus-interference equation would invalidate a newly accepted proof. Refresh the model if queueing changes before dispatch. Do not bypass residency, phase, capacity, epoch or joint transaction checks.

## Ordering independent publications

For fixed durations $T_i>0$, rates $r_i=g_i/P$ and $C_k=\sum_{j\le k}T_j$,

$$
L=\sum_k r_k C_k=\underbrace{\sum_i r_iT_i}_{D}+\sum_{i<j}r_jT_i,
\qquad V_{\rm wave}=\sum_i(r_i H_{\rm ns}-I_i)-L.
$$

The value identity requires the last completion by $H_{\rm ns}$. Changing $ab$ to $ba$ gives $L_{ba}-L_{ab}=r_aT_b-r_bT_a$. Descending $r_i/T_i$ realizes the smaller contribution for **every** unordered pair, including ties. Multiplication by $P$ gives the gain-weighted identity. Putting layer 0 (duration 10, rate 3) before layer 47 (duration 1, rate 2) loses $20-3=17$ units regardless of surrounding work. For this pair alone at $P=10$, token rounding flips the result. The long job first costs 70 versus 80 for Smith order.

For $K$ independent streams, $L_1^*/K\le L_K$ by serializing in completion order. At time $t$, at most $Kt$ work has finished. For any input list, earliest-free dispatch gives $L_K\le D+(L_{\rm serial}-D)/K$, strictly better than that serial order if $K>1$ and waiting loss is positive. Sorting each fixed lane is exact. Choosing the partition by list scheduling is heuristic.

**Queue code.** Use this at the owner of independent ready work, before [factory preparation, lines 1146–1164](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayTierMigrationTransport.cpp#L1146-L1164). The composite transport receives already enqueued operations. Use one entry per independently publishable job, common $N,P$, raw observed $G$ before lag, unique stable IDs in canonical input order and the actual compatible stream count. The helper returns the enqueue order, lane and predicted wait. It compares even 128-bit gains exactly by splitting off the quotient.

```cpp
struct ReadyJob { std::size_t id; WideCost G; uint64_t wall; };
struct Launch { std::size_t id, lane; uint64_t wait_ns; };
const auto dispatch_order = [](std::vector<ReadyJob> ready, std::size_t K) {
    if (!K) throw std::logic_error("Empty stream pool");
    for (const auto &j : ready)
        if (!j.wall) throw std::logic_error("Missing duration");
    std::stable_sort(ready.begin(), ready.end(), [](const auto &a, const auto &b) {
        const WideCost x = a.G / a.wall, y = b.G / b.wall;
        if (x != y) return x > y;
        return (a.G % a.wall) * b.wall > (b.G % b.wall) * a.wall;
    });
    std::vector<uint64_t> free_at(K, 0);
    std::vector<Launch> out;
    for (const auto &j : ready) {
        auto it = std::min_element(free_at.begin(), free_at.end());
        const auto lane = static_cast<std::size_t>(it - free_at.begin());
        out.push_back({j.id, lane, *it});
        *it = checkedCostToU64(WideCost{*it} + j.wall, "stream completion");
    }
    return out;
};
```

Use each wait once in the job's delay estimate. Leave transaction indices, geometry and original command identities intact. For the pinned single-bank barrier, optimize staging makespan across compatible streams and price the joint gain at the last ready time plus publication delay. A per-cycle Smith sort inside that barrier has no independent-activation guarantee. Shared PCIe, copy engines, HBM, NUMA paths, shadow slots and RCU retirement can couple durations or restrict eligibility. Recalibrate wall and exposed interference at the actual concurrency, including synchronous waits. A phase mix or variable cadence may require observed token-start counts.

## Deterministic replay

[Python suite](../rebalancer_async_walltime_pricing_experiments.py) · [Lean module](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean). These are equally weighted scenarios using the supplied timing ranges. No hardware trace or frequency weighting is assumed. Each trial is a separate decision. Summed forgone savings describe that grid only.

With $H=256$, $M=0$, use $P=5,10,25,40$ ms, interference 5% through 30% in steps of 5%, and $g=250,500,1000,2500,5000,10000,20000$ ns. In µs, peer times are 150/250/400, staged PCIe 800/1250/1800/2500 and CPU↔GPU 1500/2400/3200/4000. CUDA/CPU uses peer and CPU, CUDA/ROCm peer and staged, ROCm/CPU 250/400/1250/2500 and CPU. All lose one token. The missed fraction counts legacy rejections among positive async moves. There were zero false accepts on this grid.

| Rig | Trials | Missed / wins | Rate | Forgone ms |
|---|---:|---:|---:|---:|
| 2×CUDA/2×CPU | 1,176 | 448 / 880 | 50.909% | 265.890 |
| 2×CUDA/4×ROCm | 1,176 | 456 / 960 | 47.500% | 178.150 |
| 2×ROCm/2×CPU | 1,344 | 556 / 940 | 59.149% | 376.415 |
| **Total** | **3,696** | **1,460 / 2,780** | **52.518%** | **820.455** |

**Expiry stress at 256 tokens** uses ns. The first two deliberately exceed unit rate and stress the model outside ordinary per-layer decode. The last loses the entire horizon to ceiling rounding.

| $g$ | $P$ | $T$ | $I$ | Lag | Legacy | Async |
|---:|---:|---:|---:|---:|---:|---:|
| 18,000 | 10,000 | 4,000,000 | 200,000 | 400 | +408,000 | −200,000 |
| 7,000 | 5,000 | 1,500,000 | 150,000 | 300 | +142,000 | −150,000 |
| 9,999 | 10,000 | 2,550,001 | 5,000 | 256 | +4,743 | −5,000 |

**Wave losses in µs** sum three 16-job waves per rig, partitioned by layer ID modulo three. The [generator](../rebalancer_async_walltime_pricing_experiments.py#L334) varies durations, interference and gains across layers 0–47 at $P=5$ ms. Each order uses the same jobs and earliest-free assignment. Gain sorts by $g$, net by clamped legacy `projected_net_benefit_ns` then service gain. Gaps subtract Smith's continuous loss. For four lanes these compare policies, without assuming an optimal partition.

| Rig | K | Layer | Gain | Net | Smith | Layer gap | Net gap | Discrete layer / net / Smith |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 2×CUDA/2×CPU | 1 | 1796.235 | 1532.490 | 1040.910 | 991.490 | 804.745 | 49.420 | 2108.5 / 1391 / 1362.5 |
| | 4 | 476.140 | 413.420 | 343.400 | 341.885 | 134.255 | 1.515 | 817 / 790 / 775.5 |
| 2×CUDA/4×ROCm | 1 | 1079.185 | 917.035 | 697.335 | 628.840 | 450.345 | 68.495 | 1419 / 1031 / 1032 |
| | 4 | 288.370 | 251.350 | 219.235 | 213.205 | 75.165 | 6.030 | 635.5 / 635.5 / 627 |
| 2×ROCm/2×CPU | 1 | 1826.010 | 1336.120 | 1071.700 | 1031.250 | 794.760 | 40.450 | 2142.5 / 1417 / 1400.5 |
| | 4 | 520.090 | 393.740 | 351.405 | 347.420 | 172.670 | 3.985 | 893.5 / 771 / 719.5 |

**Two limits are visible in the replay.** The mixed rig's one-lane net order wins by 1 µs under $\sum g_i\lceil C_i/P\rceil$. Even two jobs $(T,g)=(4,3),(9,5)$ at $P=10$ give Smith token loss 13 versus 11 in reverse. For each prefix of length 1–7 of the first CUDA/CPU wave, the suite checks all permutations and all splits into four labeled lanes including empty lanes. At seven jobs the **5,040** serial orders give a minimum **29,255 ns**. The **604,800** four-lane schedules give **16,910 ns**, versus **17,305 ns** for Smith list dispatch. Every fixed partition attains its minimum with Smith order in each lane.

**Telemetry.** When component intervals cover the elapsed interval and each component counts its own ticks once, $\max(d,h,tr)\le W\le S=d+h+tr$. Nested intervals attain the lower bound. Poll gaps or missing GPU events can break coverage, and sums of simultaneous same-component events need separate treatment. The header's `valid()` checks identity, bytes and wall positivity only. Use measured wall even when these bounds do not apply. At $P=5$ ms, $g=2500$ ns/token, positive overlap strictly increases continuous lag under the sum proxy. Value drops strictly with positive gain and remaining horizon. Discrete value drops exactly when $n_W<H$ and $S>n_WP$.

| Component µs | Wall / sum µs | Token lag | Excess continuous / token cost ns |
|---|---:|---:|---:|
| 800 / 600 / 400 | 800 / 1800 | 1 → 1 | 500 / 0 |
| 3200 / 2400 / 1700 | 4000 / 7300 | 1 → 2 | 1650 / 2500 |
| 800 / 500 / 700 | 2000 / 2000 | 1 → 1 | 0 / 0 |

Saturate only telemetry. The replay checks **259,200** integer decisions against arbitrary-precision products, including 64-bit boundaries, and catches **1,413** unrepresentable projections before threshold combinations.

## Lean results and reproduction

All 32 public theorems live in `MLResearch.RebalancerAsyncWallTimePricingAndLag`. The serial order results apply to the continuous loss. The strict value interpretation uses the non-expiry condition.

| Theorem | Result |
|---|---|
| [`lagTokens_le_iff`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L43) | Token and wall budgets agree by cross multiplication. |
| [`continuous_distortion`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L48) | Continuous signed difference before expiry. |
| [`discrete_distortion`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L55) | Exact signed difference with horizon clipping. |
| [`discrete_bracket`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L66) | One-token bracket before expiry. |
| [`continuous_threshold`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L76) | Both strict continuous price regimes. |
| [`rounding_counterexample`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L92) | Ceiling reversal and equal lag for unequal walls. |
| [`false_rejection`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L100) | Necessary and sufficient strict false rejection interval. |
| [`decode_witness`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L108) | QFN sign reversal and exact values. |
| [`false_admission`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L116) | Expired profitable legacy candidate loses its exposed cost. |
| [`expiry_witness`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L122) | Four-millisecond, 400-token expiry. |
| [`break_even`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L129) | Both strict profit cutoffs. |
| [`value_monotone`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L138) | Joint monotonicity in all five economic inputs, for both models. |
| [`integer_pricing`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L151) | Natural-number decision and division-free witness. |
| [`window_test`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L182) | Exact integer projection threshold with a minimum margin. |
| [`shadow_price`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L191) | Free-lane value and unique implicit legacy multiplier. |
| [`wave_before_expiry`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L256) | Clipped wave payoff equals the linear objective when all jobs finish. |
| [`smith_ratio`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L281) | Division and cross-product order coincide. |
| [`adjacent_swap`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L286) | Signed loss change under any adjacent exchange. |
| [`inversion_strict`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L301) | Strict loss and value penalty for an inversion. |
| [`pairwise_decomposition`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L322) | Self cost plus all ordered waiting contributions. |
| [`smith_optimal`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L368) | Global loss minimum and value maximum over all permutations. |
| [`naive_order_regret`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L385) | Layer and raw-gain order lose 17 continuously but win 70 to 80 with rounding. |
| [`smith_per_lane`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L411) | Optimality for every fixed partition. |
| [`parallel_lower_bound`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L471) | Serial optimum bounds achievable parallel speedup. |
| [`list_schedule_bound`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L579) | Earliest-free upper bound for any input order. |
| [`list_schedule_strict`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L588) | Strict parallel improvement with positive waiting cost. |
| [`wall_bounds`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L606) | Union cardinality between maximum and sum. |
| [`full_overlap`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L615) | Nested intervals attain the minimum wall. |
| [`overlap_continuous`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L623) | Strict lag inflation and pre-expiry value loss. |
| [`overlap_discrete`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L633) | Exact boundary and horizon criteria for strict discrete loss. |
| [`saturation_exact`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L651) | Unsigned guard and preservation of in-range sums. |
| [`saturation_monotone`](../MLResearch/RebalancerAsyncWallTimePricingAndLag.lean#L659) | Monotone increments and equivalent early clamping. |

Run from the worktree root with the existing Mathlib build and Python 3.10 or later.

```bash
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/RebalancerAsyncWallTimePricingAndLag.lean
python3 -B -Werror rebalancer_async_walltime_pricing_experiments.py
```

The C++ blocks were compiled and exercised in a standalone C++20 harness with the supplied checked helpers and score type. Production integration still requires cadence wiring, evidence versioning and a build with the runtime dependencies.
