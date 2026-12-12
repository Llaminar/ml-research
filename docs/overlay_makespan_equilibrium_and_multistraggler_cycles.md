# Batch 29 · Track 97 · TieredOverlay makespan, tied stragglers and cycle waves

**At 128 of 512 experts, nine hot/cold exchanges cut the modeled peak by 29.3% (1.4139×) on 2×CUDA / 4×ROCm.** At 192 experts the gain was 1.5954×. Both CPU pairings kept the additive placement at both quotas in the bandwidth model. These are predictions from fitted histograms and service proxies. No mixed-backend execution speedup was measured. [Placement replay](../overlay_makespan_equilibrium_cycles_experiments.py#L102)

**Test joint selection before changing publication policy.** Five synthetic ties gave zero eligible cycles. Covering every tied source lowered the peak by 25–40% and paid even the serial movement bill. The pinned implementation already recovers some dependencies. Its remaining blind spot is a profitable group with no eligible seed. [Economy replay](../overlay_makespan_equilibrium_cycles_experiments.py#L240) · [Positive control](../overlay_makespan_equilibrium_cycles_experiments.py#L306)

## Fixed quota, parallel tiers

All C++ references use [Llaminar/llaminar, qfn-megakernels at ff587b6073](https://github.com/llaminar/llaminar/commit/ff587b6073), under `src/v2/execution/moe/`. [MoERoutedExpertPlacementPlanner.cpp:580–633](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoERoutedExpertPlacementPlanner.cpp#L580-L633) sums activation count times service across priced phases. [Lines 696–714 and 737–793](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoERoutedExpertPlacementPlanner.cpp#L696-L793) derive exact quotas and select the smallest cost differences, breaking ties by moves and ID. This solves the additive problem.

Let $H$ be tier zero's share of routed slots. With constant tier costs $0<c_0<c_1$, the additive score $A=c_0H+c_1(1-H)+\tau$ strictly favors the largest feasible mass $H_{\max}$ at quota $C_0$. The fixed staging term is a model assumption. With parallel service the two lines give

$$
M(H)=\max\{c_0H,c_1(1-H)+\tau\},\qquad
H^*=\min\left(1,\frac{c_1+\tau}{c_0+c_1}\right),\qquad
M(H^*)=\max\left(\tau,\frac{c_0(c_1+\tau)}{c_0+c_1}\right).
$$

The continuous optimum is unique on $[0,1]$. **For $\tau>c_0$ the minimum is $\tau$** because staging remains payable at $H=1$. When $H_{\max}\le H^*$, saturation wins. When $H_{\max}>H^*$, reaching the crossing saves exactly $c_0(H_{\max}-H^*)$, a ratio of $H_{\max}/H^*$ approaching two as $c_0$ approaches $c_1$ from below with zero staging and full hits. Whole experts may skip the crossing. Compare the nearest attainable masses on both sides by time. [Quota](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L49) · [Equilibrium](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L82) · [Binding ceiling](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L109) · [Ratio](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L122) · [Demotion](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L134) · [Sharp limit](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L147)

The [Batch 20 capture](qfn_batch20_outofsample_validation.json) supplies `track63b_cross_prompt_residency_and_rescues.by_C`. Held-out prefill → decode hits at 16/32/50/64/128/192 slots were .288844/.425538/.524664/.578965/.734207/.828495. These are realized hits. Each experiment separately fits a [capped Zipf prior](planner_skewed_overlay_and_mtp_cost.md#L59) to **one** anchor, treating that hit as the synthetic top-$C$ mass. The capture does not identify individual IDs or guarantee that prefill found the hottest decode experts. The script rounds mass to parts per million, then constructs reciprocal swaps by subset sum. Each witness attains the lower bound from the two adjacent integer masses clipped to the feasible interval. This proves optimal peak for that histogram. Swap count can be nonminimal. [Fit](../overlay_makespan_equilibrium_cycles_experiments.py#L35) · [Integer certificate](../overlay_makespan_equilibrium_cycles_experiments.py#L60)

[Whole-model M=1 times](qfn_empirical_trained_qfn_mi50_audit.md#L413) on 2×RTX 3090 / 4×MI50 give slope proxies of 7.262/7.845 ms for IQ1_S and 7.404/7.939 ms for IQ1_M. The 30 cases cross five anchors, two cost pairs and three staging scenarios ($0$, $0.02c_0$, or the value giving $H^*=0.55$). Gains span **1.3349–1.7764×**. The table uses IQ1_S and zero staging, $H^*=0.519296$ rounded.

| Anchor | Quota | Fitted top mass | Exchanges | Additive peak / optimum |
|---|---:|---:|---:|---:|
| Held-out prefill → decode | 128 | .734207 | 9 | 1.4139× |
| Held-out prefill → decode | 192 | .828495 | 10 | 1.5954× |
| Held-out in-sample decode | 50 | .796573 | 8 | 1.5339× |
| Held-out in-sample decode | 64 | .863374 | 10 | 1.6626× |
| Prompt595 in-sample decode | 64 | .919153 | 12 | 1.7700× |

**The direction depends on the slopes.** [Measured streaming rates](qfn_mtp_branching_strategy.md#L62) give $2(873.8)$ GB/s on CUDA, $4(876.8)$ on ROCm and $102.73+110.00$ on the Xeon sockets. Using inverse aggregate rates and zero staging gives $H^*=.332572$ for 2×CUDA / 4×ROCm. Here $c_1<c_0$, so additive placement **minimizes** CUDA mass and balancing promotes work to CUDA. For 2×CUDA / 2×CPU and 2×ROCm / 2×CPU the targets .891483 and .891814 exceed both held-out ceilings. Neither bandwidth nor full decode timing isolates concurrent routed service. [Controls](../overlay_makespan_equilibrium_cycles_experiments.py#L134)

**Planner change.** Keep `buildMinimumCostPlacement` as a seed. Estimate per-phase slopes and staging with both tiers active. Search equal-size hot/cold exchanges around the crossing, respect byte and count quotas, then rescore actual participant loads on held-out traces. Keep deterministic integer comparisons, incumbent and ID tie breaks. Reject moves that fail to repay migration.

## Where the tie stalls

For $B=\{p:L_p=M\}$, $M=\max_p L_p$, a cycle lowering one source and leaving a second maximizer untouched gains zero if the receiver stays at or below $M$. Two disjoint cycles covering exactly two maximizers with strict headroom gain **more than the sum of their two zero gains**. This is strict supermodularity at that pair. No global supermodularity claim follows. [Isolated gain](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L202) · [No seed](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L223) · [Pair](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L234)

The distinction matters in [MoEOverlayResidencyAuthorityPlanning.cpp:277–450](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L277-L450). `isolated_cycle_service` scores tier alternatives. [Lines 483–497](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L483-L497) explicitly retain ineligible ones. The later economy path can still stall.

1. [`score_economy_cycle` at 1086–1177](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L1086-L1177) scores a participant-only cycle against **all tier moves**. A tie must persist on that baseline too. Zero projected gain fails even with zero cost and zero minimum benefit.
2. [1834–1846](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L1834-L1846) filters the ordinary order. [1904–2007](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L1904-L2007) seeds `DependentCycleCohort` only from an eligible participant-only cycle with a rejected same-layer tier prerequisite.
3. With neither route available, the [full transaction shortcut at 2440–2456](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L2440-L2456) cannot fire for a nonempty delta. [2655–2670](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L2655-L2670) returns unchanged placement. Repeating identical evidence reproduces the stall.

The [synthetic one-layer cases](../overlay_makespan_equilibrium_cycles_experiments.py#L262) have unchanged other phases, one-window payoff, sufficient slots and residency, and 300 ns per exchange. CPU sockets are separate execution targets. A fixed CPU cohort must remain one target. The mixed three-way case leaves two tied MI50s after the tier prerequisite. In the positive control that prerequisite leaves just one, so the current code can seed the pair.

| Tied sources | Exchanges | Peak ns before → after | Cut |
|---|---|---:|---:|
| Two of four MI50s | Within ROCm | 10,000 → 7,000 | 30% |
| All four MI50s | Four to two CUDA receivers | 10,000 → 7,500 | 25% |
| Three MI50s | One tier and two participant moves | 10,000 → 7,500 | 25% |
| Two Xeon sockets | To two CUDA receivers | 10,000 → 6,000 | 40% |
| Two Xeon sockets | To two ROCm receivers | 10,000 → 6,500 | 35% |

**Authority change.** Before filtering `cycle_order`, index rejected cycles by relieved bottleneck and build a same-layer cover. One reducing cycle per maximizer suffices if the cycles target only non-bottlenecks and every receiver stays strictly below the old peak **after all arrivals**. A spare receiver implies $|B|\le P-1$. For equal time transferred, $0<\delta<M-L_q$ drops $\Phi_2=\sum_p L_p^2$ by $2\delta(M-L_q-\delta)$ on the first move. Use this to order tentative moves. It cannot pay a real transfer bill. Rebuild the complete map through `build_cycle_subset_transaction` (1812–1827), check shadow slots, residency and wave budgets, then apply `score_economy_transaction` before publication. [Cover](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L279) · [Potential](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L307)

## Cycle work and transfer prices

Each moving expert is a directed edge. Equal in/out counts give a successor. The first repeated vertex closes a simple cycle of length $2$ through $P$. Removing it preserves balance, so the moving IDs partition exactly. In `findMoEOverlayPlacementCycle` from [MoEOverlayCycleSearch.h:61–106](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayCycleSearch.h#L61-L106) the start vertex has no scan frame. Visited vertices stay marked and cursors only advance. Thus each root inspects at most $(P-1)E$ inner edges, including skipped IDs. The counter accumulates across failed roots. [Existence](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L376) · [Partition](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L434) · [Trace bound](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L463) · [DFS port](../overlay_makespan_equilibrium_cycles_experiments.py#L151)

**500 balanced deltas, 6,622 cycles, 1,478,070 inspections, 5,647 waves.** Every search with work found a cycle on its first root. First-fit packing improved 331 deltas. Synthetic transfer charges fell from 2,407,922 to 2,273,093 ns, **1.0593×** overall. [Replay](../overlay_makespan_equilibrium_cycles_experiments.py#L202) · [Packing and trials](../overlay_makespan_equilibrium_cycles_experiments.py#L312)

[MoEOverlayResidencyAuthorityPlanning.cpp:994–1056](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L994-L1056) already prices a calibrated reciprocal pair once. [1190–1224 and 1254–1279](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L1190-L1279) sum transfer (1216–1219) and interference (1220–1223) **across cycles**. For independent simultaneous transfers, $\max c_i\le\sum c_i\le k\max c_i$. Three 100 ns cycles clear a 160 ns gain in parallel and fail under serial pricing. A single shared bridge can restore the entire 300 ns cost. [Lanes](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L488) · [Bound](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L516) · [Sharpness](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L525) · [False rejection](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L534)

**Price only certified overlap.** Pack by endpoints, bridges, copy engines, repack workers and shared host links. Sum the maxima of concurrently executed independent waves. Keep additive pricing for uncalibrated conflicts and measure inference interference separately.

## Phase policy

[MoEOverlayResidencyAuthorityPlanning.cpp:895–909](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L895-L909) defines `phases_do_not_regress`, used at 1126 and 1231. A 1 ns prefill increase vetoes arbitrarily large weighted gains for any fixed positive weights. With decode/prefill/grouped-verifier weights $(31,1,4)$, saving 1,000 µs per decode and paying 20,000 ns to move leaves **30,979,999 ns** net. The verifier is unchanged. [Unbounded ratio](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L558) · [Witness](../overlay_makespan_equilibrium_cycles_experiments.py#L376)

**Keep zero drift for hard phase limits.** For a total-request policy, use measured phase counts on the same horizon, enforce $T'_i-T_i\le\epsilon_i$ and require $\sum_i w_i(T_i-T'_i)>C_{\rm move}$ plus the policy margin. This strictly lowers weighted time including movement and caps worst positive phase drift by $\max_i\epsilon_i$. Apply the policy consistently at ranking, cycle and transaction gates. [Soundness](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L585)

## Reproduction

Python 3.10+, standard library, seed 29097. Lean 4.34.1 checked 28 public theorems. The full build, lint, audit and trust-zero umbrella check used a temporary import, then restored `MLResearch.lean`. The repository audit requires that import to include this module. Standalone checks work with the restored umbrella.

```sh
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean
python3 overlay_makespan_equilibrium_cycles_experiments.py
```
