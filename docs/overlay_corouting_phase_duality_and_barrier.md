# Batch 29 · Track 98 · Co-routing phase duality and three-way cycle escape

**A window imbalance of 1.000 can hide a 2× or 4× decode barrier.** On the exact witnesses the shared selector proposes zero swaps. On a held-out synthetic QFN cold tier, anti-clustering reduced the single-row barrier relative to LPT by **8.20% on two participants** and **12.75% on four**. Clustering cut distinct destinations by **10.65%** and **16.54%** respectively. These are work and label counts. No CPU or GPU latency was measured. [Witnesses](../overlay_corouting_phase_duality_experiments.py#L105) · [Replay](../overlay_corouting_phase_duality_experiments.py#L402)

**Recommendation.** Let the CPU and device controllers consider co-routing proposals even when the marginal test returns early. Use the quadratic score to shortlist exchanges, then replay actual transaction maxima and token dispatch costs before moving weights. Keep the current layout as a candidate.

## What the histogram loses

At `Llaminar/llaminar@qfn-megakernels`, revision `ff587b6073`, [SocketAwareRebalancer.cpp:229–297](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/SocketAwareRebalancer.cpp#L229-L297) sums expert counts by socket and delegates to `bestDynamicOwnershipSwap`. [DeviceMoERebalancePolicyShared.h:1257–1330](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/DeviceMoERebalancePolicyShared.h#L1257-L1330) selects the first maximum and first minimum. They coincide on a flat window.

Let $O_p$ be the expert IDs owned by $p$, $L_{tp}=\sum_{e\in O_p}n_e^{(t)}$, $W_p=\sum_t L_{tp}$ and $B=\sum_t\max_p L_{tp}$. Every $W_p\le B$. The window retains only $\sum_t n_e^{(t)}$ per expert. [Window identity](../MLResearch/OverlayCoRoutingPhaseDualityAndBarrier.lean#L52) · [Flat-window rejection](../MLResearch/OverlayCoRoutingPhaseDualityAndBarrier.lean#L557)

Take $P$ transactions with $1\le k\le P$. Row $t$ requests the $k$ distinct cold experts $(t,j)$ once each. Place them on $t$ or on $(t+j)\bmod P$. Each participant owns $k$ experts and receives $W_p=k$ either way. Clustering gives $B=Pk$, separation gives $B=P$. The two-socket example goes **4 → 2** and the four-MI50 example **16 → 4**. [Construction](../MLResearch/OverlayCoRoutingPhaseDualityAndBarrier.lean#L152) · [Exact gap](../MLResearch/OverlayCoRoutingPhaseDualityAndBarrier.lean#L219)

## Decode favors a cut

For $C_{ab}=\sum_t n_a^{(t)} n_b^{(t)}$, expanding the squares gives

$$
\Phi=\sum_{t,p}L_{tp}^2
=\sum_a C_{aa}+\sum_p\sum_{a\in O_p}\sum_{b\in O_p\setminus\{a\}}C_{ab}.
$$

The diagonal is fixed. Every unordered internal edge appears twice. Minimizing $\Phi$ at fixed capacities is exactly balanced Max-$P$-Cut. For row work $K_t=\sum_p L_{tp}>0$ and $Q_t=\sum_p L_{tp}^2$, $Q_t/K_t\le\max_p L_{tp}\le\sqrt{Q_t}$. The peak equals $K_t/P$ exactly at zero variance. For binary routes, zero internal off-diagonal weight gives a peak of one on each nonempty row and zero otherwise, globally optimal. Even if each row fits, overlapping rows can prevent such a placement. [Identity and cut](../MLResearch/OverlayCoRoutingPhaseDualityAndBarrier.lean#L292) · [Bounds](../MLResearch/OverlayCoRoutingPhaseDualityAndBarrier.lean#L324) · [Optimum](../MLResearch/OverlayCoRoutingPhaseDualityAndBarrier.lean#L396)

For $a\in O_p$, $b\in O_q$, $p\ne q$, write $A=O_p\setminus\{a\}$, $D=O_q\setminus\{b\}$ and $C(x,S)=\sum_{e\in S}C_{xe}$. The signed change is

$$
\Phi_{\rm after}-\Phi_{\rm before}
=2\big(C(a,D)+C(b,A)-C(a,A)-C(b,D)\big).
$$

Scanning two sparse rows costs $O(\deg a+\deg b)$. All 500 random swaps passed both the signed delta and the full identity before and after. **Lower energy can raise the barrier.** A top-10 row going from $(5,5,0,0)$ to $(6,2,1,1)$ drops energy from 50 to 42 while raising the peak to six. [Swap proof](../MLResearch/OverlayCoRoutingPhaseDualityAndBarrier.lean#L480) · [Random checks](../overlay_corouting_phase_duality_experiments.py#L192) · [Counterexamples](../overlay_corouting_phase_duality_experiments.py#L218)

## Shared-label dispatch favors clustering

Under one activation delivery per consuming participant, a token's expert set $S$ is an ATG shared-label hyperedge. Its cost counts distinct owners $f=|o(S)|$. For nonempty $S$, $1\le f\le\min(|S|,P)$. Only full co-location gives one. The upper endpoint requires distinct owners up to $P$, then coverage of every owner. An empty cold set costs zero. [Fan-out extrema](../MLResearch/OverlayCoRoutingPhaseDualityAndBarrier.lean#L68)

With compute price $c$ and delivery price $d$, $J=cB+d\sum_t f_t$. For the two clique layouts,

$$
J_{\rm cluster}-J_{\rm anti}=P(k-1)(c-d).
$$

For $k\ge2$, anti-clustering wins iff $d<c$, clustering wins iff $d>c$, and the endpoints tie iff $d=c$. **This compares two layouts.** At $k=P=4$ and $c=d=1$, a balanced 2+2 split costs four per token and both endpoints cost five. [Exact crossover](../MLResearch/OverlayCoRoutingPhaseDualityAndBarrier.lean#L245)

For grouped work, take one compute maximum per invocation and retain one label per token. [MoEOverlayROCmFollowerP2PExchange.h:204–235](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayROCmFollowerP2PExchange.h#L204-L235) documents lock-free direct host mapping for $M=2\ldots16$. Larger prefill defaults to in-switch broadcast and return pre-fold. The distinct-owner charge is a model for direct dispatch or cross-NUMA traffic. Broadcast, return paths and overlap require separate prices.

## A cycle the endpoint search misses

[DeviceMoERebalancePolicyShared.h:1350–1460](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/DeviceMoERebalancePolicyShared.h#L1350-L1460) enumerates heavy/light pairs only on the chosen endpoints, with transfer checks and `heavy_count > light_count`. For a positive minimum, the [per-mille test](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/DeviceMoERebalancePolicyShared.h#L1075-L1105) requires strict ratio improvement at zero floor and the configured reduction otherwise. At zero minimum the new minimum must become positive or the maximum must fall. Spread is an extra diagnostic. [Lean admission](../MLResearch/OverlayCoRoutingPhaseDualityAndBarrier.lean#L517) assumes valid arrays and no overflow, taking physical eligibility as an input.

Give owners 0, 1 and 2 the slots **(4,4), (3,3), (1,4)**. For four participants add **(3,3)**. All four endpoint pairs preserve extrema 8 and 5. Two pass the count filter and simply reverse the extrema. Rotate the first slots $0\to1\to2\to0$. Loads become **(5,7,7)** with the optional fourth unchanged at six. The peak drops 8 → 7, spread 3 → 2 and ratio 1.6 → 1.4. An unrestricted 0–1 exchange also improves the ratio. The obstruction is specific to the chosen endpoints. [Cycle proof](../MLResearch/OverlayCoRoutingPhaseDualityAndBarrier.lean#L587) · [Exhaustive replay](../overlay_corouting_phase_duality_experiments.py#L125)

## Held-out synthetic replay

The [live profile](qfn_live_numerical_profile_q4kxl.json) gives 512 experts, top-10 and mean decode Gini 0.875923. The [Batch 20 capture](qfn_batch20_outofsample_validation.json) gives own-prefill-to-decode $H(128)=0.734207$. The [Track 86 capped Zipf prior](planner_skewed_overlay_and_mtp_cost.md#zipf-sensitivity-and-apportioned-barriers) at $s=0.90$ gives 0.736408. This single calibration point cannot identify co-routing.

[Seed 290098](../overlay_corouting_phase_duality_experiments.py#L254) generates 8,192 training and 4,096 test tokens by systematic sampling without replacement. In each 32-token block, 80% of draws in expectation share one of four domain orderings and an offset bin. The rest use fresh orders and offsets. Test $H(128)=0.729053$. IDs follow popularity rank. Removing the first 128 ranks leaves 384 cold experts. [Both searches](../overlay_corouting_phase_duality_experiments.py#L311) start from capacity-limited longest processing time first (LPT) and try the same 50,000 random pairs. Anti minimizes single-token energy locally. Cluster accepts fan-out reductions. Each owner keeps 96 or 192 slots.

Each cell gives **summed decode peak / summed grouped peak at width 8 / token fan-out**. The grouped run reuses the placements. Empty cold rows stay in the sample.

| Cold tier | Contiguous ID | LPT | Anti | Cluster |
|---|---:|---:|---:|---:|
| 4×MI50 | 6633 / 5099 / 8133 | 6290 / 4460 / 8513 | 5488 / 4167 / 9432 | 7636 / 5383 / 7105 |
| 2×CPU | 8425 / 7472 / 6212 | 8166 / 6898 / 6386 | 7496 / 6505 / 6825 | 8959 / 7524 / 5706 |

For $r=d/c$, the anti/cluster ties are **12/13** and **1463/1119** at width one, **1216/2327** and **1019/1119** at width eight, in table order. On four participants at width one the cheapest of all four candidates goes anti → LPT → ID → cluster at $802/919$, $343/380$ and $1003/1028$. When all 512 experts participate, the width-one pairwise ties move to 2.78146 and 10.72470. [Exact rational sweep](../overlay_corouting_phase_duality_experiments.py#L377)

## C++ experiment to run

1. Inside [MoEOverlayPreparedTransactionCost.h:35–155](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayPreparedTransactionCost.h#L35-L155), add a read-only visitor over private `counts_`. Per layer and phase, accumulate $m n_a n_b$ once per unordered pair in each distinct transaction with occurrence count $m$. Use checked wide arithmetic. Never form the outer product of a whole window. For grouped labels retain the original row boundaries during preparation. Identical grouped counts can cost two or four token deliveries.
2. Feed the sparse graph to a bounded search alongside `bestDynamicOwnershipSwap` and `SocketAwareRebalancer`. Try non-extreme pairs and three-owner rotations when the endpoint search stalls. [MoEOverlayCycleSearch.h:29–55](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayCycleSearch.h#L29-L55) already finds cycles toward **given** target owners. Selecting a better target is the missing step here.
3. Reprice finalists with [`scoreSwap`](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayPreparedTransactionCost.h#L230-L272) or full `score` for rotations. Preserve evidence, transfer-slot and publication checks. Include migration and measured exposed dispatch time. Require an improvement on held-out wall time before enabling the policy.

## Reproduction

The [Lean module](../MLResearch/OverlayCoRoutingPhaseDualityAndBarrier.lean) has 30 public theorems. The [audit](../scripts/Audit.lean) ran with a temporary umbrella import, restored after verification. Standalone checks use Lean 4.34.1 and Python 3.10+.

```sh
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/OverlayCoRoutingPhaseDualityAndBarrier.lean
python3 overlay_corouting_phase_duality_experiments.py
```
