# Batch 29 · Track 96 · Concave expert cost, shared bandwidth and swap inversions in TieredOverlay

**The linear scorer can reward a slower swap.** Give one owner counts $(4,3)$ and the other $(1,1,1)$. Exchange the three-row expert with a singleton. At $W=10,\alpha=1$, the linear peak falls **77 → 55**. Charging each image once changes the endpoint times from $(27,33)$ to $(25,35)$. The peak **rises 33 → 35**. This passes a strict service-improvement test. Publication still depends on the migration policy. [Lean witness](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L254) · [Replay](../overlay_two_regime_concave_cost_experiments.py#L208)

**Test the shared-resource score first on 2×CUDA/4×ROCm.** In the reconstructed windows, 262 of 3,704 chosen linear swaps raised the coupled floor there. On the two CPU rigs that count was 0 of 7,360. Switching objectives cut modeled time by **4.39–6.89%** and **0.25–0.37%** respectively. The captures constrain occupancy. They supply neither placement traces nor timings for these alternatives. [Search](../overlay_two_regime_concave_cost_experiments.py#L246)

## Where the price goes wrong

At `Llaminar/llaminar@qfn-megakernels` pin `ff587b6073`, [MoEOverlayTransactionCost.h:89–151](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayTransactionCost.h#L89-L151) walks logical slots. Lines 137–138 add the owner's price on **every** hit, then lines 142–150 take separate maxima. [MoEOverlayPreparedTransactionCost.h:54–71](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayPreparedTransactionCost.h#L54-L71) already counts by expert. [Lines 114–141](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayPreparedTransactionCost.h#L114-L141) multiply by activations, and [245–273](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayPreparedTransactionCost.h#L245-L273) replace the two linear contributions in `scoreSwap`.

Write $A_p=\{e:o(e)=p,\ n_e>0\}$, $U_p=|A_p|$ and $R_p=\sum_{o(e)=p}n_e$. For nonnegative prices, one ideal grouped read gives

$$
L_p=c_pR_p,\qquad T_p=\sum_{e\in A_p}(W_p+\alpha_p n_e)=W_p U_p+\alpha_pR_p.
$$

The first row costs $W_p+\alpha_p$, each later row $\alpha_p$. At $c_p=W_p+\alpha_p$, $L_p-T_p=W_p\sum_{e\in A_p}(n_e-1)$. Decode with distinct top-k IDs is exact. Any repeated owned expert costs strictly too much when $W_p>0$. Fusing two independent batches at fixed ownership saves $W_p|A_p^{(1)}\cap A_p^{(2)}|$. Dependent invocations retain separate maxima. A kernel that reloads every four rows needs a different load count. [Concavity](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L56) · [Grouped sum](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L77) · [Decode](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L100) · [Overcharge](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L107) · [Fusion](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L119)

For identical endpoints with $W>0$, **$L_p>L_q$ and $T_p<T_q$ iff** $R_p>R_q$ and $\alpha(R_p-R_q)<W(U_q-U_p)$. At fixed row totals $k>m>1$, the maximum $T_q/T_p$ is $m(W+\alpha)/(W+k\alpha)$, attained by one hot group against $m$ singletons. For $k=16,m=8$ the linear ratio is 2 in the other direction when $7W>8\alpha$. At $W=120\alpha>0$ the true ratio is $121/17\approx7.12$, approaching 8 as $\alpha/W\to0$. This example requires a load-dominated endpoint. [Inversion](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L148) · [Bound](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L158) · [Attainment](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L176)

## One controller, two uplinks

For **2×CUDA/2×CPU** or **2×ROCm/2×CPU**, let $I$ be the maximum of the four endpoint times. One shared controller at $D$ bytes/µs must serve $Y=w(U_{CPU0}+U_{CPU1})+B_{DMA,act}+B_{DMA,weights}$. The layer takes at least $\max(I,Y/D)$, strictly above $I$ iff $Y>ID$. Apply this per physical contention domain. Independent NUMA controllers need separate byte ledgers. [DDR excess](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L279) · [Conservation](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L287) · [Strictness](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L298) · [Track 85](planner_heterogeneous_topology_and_contention.md#transfer-overlap-and-shared-ddr)

For **2×CUDA/4×ROCm**, let $T_C,T_R$ be the two- and four-device maxima. If $x$ payload bytes including returns cross both uplinks via host memory, each costs one host write and one read. The bound is $\max(T_C,T_R,2x/D,x/B_C,x/B_R)$. These maxima are exact for the resource inequalities alone. Dependencies, startup and limited buffering can raise latency. The pinned `2026-09-27-six-gpu-expert-overlay-return-packing.md`, lines 3–15, 109–116 and 141–172, reports a different 122B workload. Faster isolated dispatch even regressed its whole-model result. [Mixed floor](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L326) · [Resource model](../overlay_two_regime_concave_cost_experiments.py#L160)

## What the replay measures

The [live Q4_K_XL profile](qfn_live_numerical_profile_q4kxl.json) has 48 layers, 512 experts, top ten and 63 decode tokens. Live mean unions at $M=8,16$ are **40.1715 / 64.5156**. The [Batch 20 held-out capture](qfn_batch20_outofsample_validation.json) has 31 decode tokens. Its `track63a_rmax.heldout_dec` reports **43.2188 / 68.9427**, p90 **57 / 91**. Assuming all sliding windows gives 1,152 / 768 layer-windows and 49,788 / 52,948 distinct groups. Counts above 4, 8 and 12 rows are **3,659 / 0 / 0** and **6,419 / 1,941 / 623**. The last tail follows from the four-row extra-read fraction. [Inputs](../overlay_two_regime_concave_cost_experiments.py#L31) · [Reconstruction](../overlay_two_regime_concave_cost_experiments.py#L78)

The archive omits the joint routes. Scale the live layer means to held-out mean and p90, allocate tails in proportion to repeated rows, fill within four-row bands and shuffle IDs with seed 290096 plus width. Some eligible groups receive the full width to match the reported p90 maximum. Every window has $10M$ slots and multiplicity at most $M$. IDs start round-robin. For each window, choose at most one best strict owner exchange, including idle IDs, with first-ID ties. This gives each objective the same candidates and perfect knowledge of that window. It excludes migration time, history and feasibility beyond equal image capacity. [Fit](../overlay_two_regime_concave_cost_experiments.py#L62) · [Candidate grouping](../overlay_two_regime_concave_cost_experiments.py#L261)

Assume **900 / 800 / 60 GB/s** for CUDA / ROCm / one CPU socket, **80 GB/s** shared DDR and **13.20 / 13.94 GB/s** for CUDA / ROCm links. Use $W=w/\mathrm{BW}$ and row times **0.5 / 0.75 / 5 µs** plus a 20,480-byte FP32 round trip on CPU rows. CPU rigs include one concurrent independent image DMA and an aggregate link bound. On the mixed rig all ROCm rows cross to a CUDA continuation. Q4_K / Q6_K / Q8_0 images contain **2,764,800 / 4,032,000 / 5,222,400 B**. The replay reuses Q4_K_XL routing across formats. [Geometry and rates](../overlay_two_regime_concave_cost_experiments.py#L16) · [Scoring](../overlay_two_regime_concave_cost_experiments.py#L149)

Inversions count strict opposite rankings of isolated $L,T$ over **all** unordered participant pairs, including ties in the denominator. Each time is mean coupled µs after choosing by linear, isolated two-regime or coupled two-regime peak. Gain compares the last with the first. Optimizing the evaluation floor over the same candidates guarantees nonnegative gain. The magnitude is scenario-dependent.

| Rig | M | Quant | Inversions | Linear | Isolated | Coupled | Gain |
|---|---:|---|---:|---:|---:|---:|---:|
| 2 CUDA + 2 CPU | 8 | Q4_K | 275/6912 | 767.028 | 764.926 | 764.205 | 0.368% |
| | 8 | Q8_0 | 297/6912 | 1428.743 | 1425.048 | 1423.835 | 0.344% |
| | 16 | Q4_K | 256/4608 | 1225.375 | 1222.063 | 1221.100 | 0.349% |
| | 16 | Q8_0 | 299/4608 | 2275.580 | 2271.559 | 2269.865 | 0.251% |
| 2 ROCm + 2 CPU | 8 | Q4_K | 264/6912 | 766.741 | 764.654 | 763.929 | 0.367% |
| | 8 | Q8_0 | 294/6912 | 1428.656 | 1424.960 | 1423.748 | 0.344% |
| | 16 | Q4_K | 238/4608 | 1224.703 | 1221.486 | 1220.515 | 0.342% |
| | 16 | Q8_0 | 290/4608 | 2275.466 | 2271.446 | 2269.752 | 0.251% |
| 2 CUDA + 4 ROCm | 8 | Q4_K | 1978/17280 | 78.205 | 77.623 | 72.987 | 6.672% |
| | 8 | Q8_0 | 2273/17280 | 84.617 | 83.481 | 80.899 | 4.394% |
| | 16 | Q4_K | 1661/11520 | 157.188 | 155.770 | 146.358 | 6.890% |
| | 16 | Q8_0 | 2033/11520 | 158.516 | 157.533 | 148.116 | 6.561% |

## When to stream one cold expert

Let $r$ count rows of **this expert**. Both CPU execution and GPU streaming read $w$ bytes of DDR once. With other traffic $b$, let $d=(b+w)/D$, $s=w/B$, $f$ be isolated CPU load time and $v=c+a/B$ include activation shipping. For $v>g\ge0$, compare $F=\max(d,f+vr)$ with $S=\max(d,s+gr)$. Streaming strictly wins iff

$$
r>r^*=\max\left(\frac{s-f}{v-g},\frac{d-f}{v}\right).
$$

The first positive win is $1+\lfloor\max(0,r^*)\rfloor$. Keeping other DDR traffic identical can turn a service win into a tie. If CPU-only activation DMA also disappears, replace the CPU floor by $d+h$ with $h=ar/D>0$. Then $S<F$ iff $s+gr<d+h$ **or** $s-f<(v-g)r$. In the busy cases below even one row saves 0.256 µs at the controller. [One read](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L306) · [Crossover](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L348) · [Integer cutoff](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L357) · [CPU-only DMA](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L371)

For a **separate sensitivity test**, use [Track 82](qfn_zero_ulp_tiered_overlay_prefetch_vs_fiddler.md#crossover-by-quant-tp-rank-and-expert-occupancy)'s $c=55,g=5$ µs/row and $a=20{,}480$ B. The CPU columns give first strict wins for baseline $(f,d)=(0,0)$, then $f=w/60{,}000$ with quiet $b=0$ and busy $b=12w$ common traffic. The fourth entry removes CPU-only activation DMA in the busy case. [Exact rational sweep](../overlay_two_regime_concave_cost_experiments.py#L290)

| Quant | 2 CUDA + 2 CPU | 2 ROCm + 2 CPU | 2 CUDA + 4 ROCm |
|---|---:|---:|---:|
| Q4_K | 5 / 4 / 8 / 1 | 4 / 3 / 8 / 1 | 206 |
| Q6_K | 6 / 5 / 11 / 1 | 6 / 5 / 11 / 1 | 301 |
| Q8_0 | 8 / 6 / 14 / 1 | 8 / 6 / 14 / 1 | 390 |

Four MI50s at 800 GB/s each offer **3.2 TB/s aggregate** for independent images. One resident expert uses one device at $H=800$ GB/s. A cold CUDA stream **adds** a host weight read. Compare $\max(w/H+\beta r,\lambda r)$ against $\max(w/D,w/B_C+gr)$, where $\lambda=\max(2a/D,a/B_C,a/B_R)$. Here $\lambda\le g<\beta=6$ µs/row and $D\ge B_C$, so streaming needs $r>(w/B_C-w/H)/(\beta-g)$. Neither M=8 nor M=16 reaches it. [Resident comparison](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L380) · [Mixed integer cutoff](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L389) · [Simulation](../overlay_two_regime_concave_cost_experiments.py#L322)

## C++ changes to test

1. In `MoEOverlayTransactionCost.h:46–54,89–151` pass calibrated phase/layer/endpoint load and row prices plus invocation-local first-touch scratch. Charge $\alpha$ each slot and $W$ once per expert for both maps. Preserve stride, ID, owner, price and overflow failures. Compute link and controller totals for each map before returning the peak. Keep the M=1 fast path for guaranteed distinct IDs.
2. In `MoEOverlayPreparedTransactionCost.h:114–141,210–227,245–279` price each compact entry by $W+\alpha n$. Cache $(U,R)$ per endpoint and $(i_e,n_e)$ per expert with $i_e=[n_e>0]$. At owner $p$ subtract $(i_a,n_a)$ and add $(i_b,n_b)$, reversing the update at $q$. Use $p$'s rates for both terms in $T'_p=T_p-W_pi_a-\alpha_p n_a+W_pi_b+\alpha_p n_b$. Update affected byte totals, widen products and check even unselected owners. Arithmetic is $O(1)$ per affected endpoint. The selected maximum still scans $P$ participants. [Counters](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L221) · [Exact delta](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L228) · [Other owners](../MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean#L239) · [Python](../overlay_two_regime_concave_cost_experiments.py#L138)
3. [MoEOverlayResidencyAuthorityPlanning.cpp:245–311](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L245-L311) uses the prepared search for isolated reciprocal two-edge moves. Rebuild from the accepted epoch, preserve certified cohorts and use the same objective for longer cycles and final full-map admission. Keep [phase safety, residency, interference and net benefit at lines 339–450](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L339-L450). Measure actual grouped reads and concurrent traffic before enabling a policy change.

## Reproduction

All 30 public theorems passed the temporary umbrella build, lint, audit and trust-zero check. The umbrella was restored. [Constructed M=1/8/16/512 checks](../overlay_two_regime_concave_cost_experiments.py#L180) covered decode, MTP and prefill shapes on all nine rig/quant combinations. [Random swaps](../overlay_two_regime_concave_cost_experiments.py#L217) matched full recomputation in **9,216/9,216** trials, including 5,301 exchanges of unequal counts across owners.

```sh
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/OverlayTwoRegimeConcaveCostAndContention.lean
python3 overlay_two_regime_concave_cost_experiments.py
```
