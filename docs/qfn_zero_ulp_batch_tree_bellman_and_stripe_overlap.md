# Track 79 · Batched draft trees, Bellman stopping and striped PeerPush

On two RTX 3090s, fixed-15 IQ1_S spends **4.521 ms on 15 draft vocabulary sweeps** and **4.331 ms on peer reductions** in a 24.22 ms transaction. A four-level tree can issue the same 15 candidates with four draft sweeps. The IQ1_S model gives **200.77 tok/s** after charging seven GDN copies, compared with **168.69** for the modeled fixed-15 chain and **230.76** for fixed-7. Independently, a two-stripe projection model saves **1.364 ms** on fixed-15. The measured dynamic chain already achieves **244.97 tok/s**. These proposals act on different parts of the timing ledger. Combining them requires remeasuring the number and size of the surviving collectives. [RTX scorecard](qfn_empirical_trained_qfn_mi50_audit.md#L612) · [Fixed-15 profile](qfn_empirical_trained_qfn_mi50_audit.md#L690)

## Silicon anchors

| System and capture | M=1 ms/token | f7 ms/tx · tok/s | f15 ms/tx · tok/s | dyn15 ms/tx · tok/s |
|---|---:|---:|---:|---:|
| 2×RTX 3090, IQ1_S, certified | 7.197 | 15.865 · 230.52 | 24.255 · 168.42 | 14.788 · 244.97 |
| 2×RTX 3090, IQ1_M, certified | 7.350 | 15.927 · 267.90 | 24.348 · 202.20 | 14.421 · 263.65 |
| 4×MI50, IQ1_M, §7.12 | 6.830 | 17.367 · 204.73 | 30.293 · 117.37 | — |
| 4×MI50, IQ1_S, §7.12 | 6.856 | 17.594 · 259.83 | 30.862 · 188.52 | — |
| 4×MI50, IQ1_S, later release `3a7754d22` | 6.492 | 16.223 · 281.8 | — | — |
| 4×MI50, Q4_K_XL, same later release | 6.776 | 17.140 · 196.5 | — | — |

Across these RTX runs the throughput gains from f15 to dyn15 are **45.45% for IQ1_S** and **30.39% for IQ1_M**. For IQ1_S, multiplying tokens/s by seconds/tx gives about 4.085 tokens per fixed-15 transaction and 3.623 per dynamic transaction. The shorter transaction more than pays for the reduction in progress. These aggregate figures provide a baseline for evaluating stopping policies. They cannot identify a token-by-token confidence curve or establish that the deployed controller attains the Bellman optimum. The later MI50 milestone reports M=1 and f7. The 30.293–30.862 ms f15 observations come from the earlier scorecard. [Certified MI50 and RTX rows](qfn_empirical_trained_qfn_mi50_audit.md#L603) · [Later MI50 milestone](qfn_empirical_trained_qfn_mi50_audit.md#L849)

| RTX IQ1_S f15 component | Audited quantity | Use here |
|---|---:|---|
| 15 × M=1 Q6_K draft LMHead | 301.4 µs each, 4.521 ms total, 98.8% of peak GDDR6X | Price a repeated weight sweep |
| 15 × draft blk.48 | ~2.55 ms floor note, 3.585 ms profiled | Profile-based hop costs 540.4 µs. The floor-note pairing gives 471.4 µs |
| Final M=16 head | ~0.40 ms in the floor estimate | Retained in common verifier cost |
| 48 × GV_HCFFN | 7.586 ms, 158.0 µs/layer | Bounds the gross projection-side work available for overlap |
| 36 × GV_GDN | 3.412 ms, 94.8 µs/layer | Branch state requires its own ledger |
| 12 × QSA | 1.150 ms | Tree attention must respect ancestry |
| PeerPush | 4.331 ms, 17.88% of 24.22 ms | Approximately 34.10 µs per boundary over 127 boundaries |

The floor note's total head estimate is 4.92 ms. The profile reports 4.647 ms under its LMHead category. Its six listed categories sum to 24.711 ms against a 24.22 ms wall clock. The model subtracts only the selected draft head and blk.48 prices from wall time. It does not treat all counters from the two captures as an additive decomposition. The MI50 fixed-7 floor study separately found 13.87/13.55 ms on Q4_K_XL/IQ4_XS, rising to 14.62/14.45 ms after substituting measured head and peer timings. [§7.5 calibration](qfn_empirical_trained_qfn_mi50_audit.md#L388) · [§8.5 silicon profile](qfn_empirical_trained_qfn_mi50_audit.md#L688)

## A. One draft weight read per live level

Let the nonempty levels contain $W_0,\ldots,W_{h-1}$ candidates, $D=\sum_j W_j$. The condition occupies another verifier row, so both the chain and the tree use $M=D+1$. Assume that a batch of siblings fits one weight-panel pass and that the per-GPU weight traffic of each pass is $B$. The two traffic counts are $DB$ and $hB$, the saving is $(D-h)B$, and the ratio is $D/h$ for $h,B>0$. For widths 1, 2, 4, 8 there are 15 draft nodes, four sweeps and 16 verifier rows. Applying that ratio to the stipulated 5.39 GB/GPU draft-weight budget gives **1.4373 GB/GPU**, a **3.9527 GB/GPU saving**. These are decimal weight bytes. Activations, additional panel visits, GDN images and collective traffic have separate costs. [`level_byte_saving`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L21) · [`sweep_ratio`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L35) · [`fifteen_node_bucket`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L40)

Progress counts one guaranteed target row plus accepted draft edges on eligible, unclipped transactions. Under a coupled target trajectory with prefix masses $m(u)$ it is $E_T=1+\sum_{u\in T}m(u)$. On a full homogeneous tree offering $W$ children **per parent**, $Q_W=\sum_{i=1}^W q_i$ and $E_{h+1}=1+Q_WE_h$, $E_0=1$. Hence $E_h=(1-Q_W^{h+1})/(1-Q_W)$ for $Q_W<1$, and $E_h=h+1$ for $Q_W=1$. The 1, 2, 4, 8 example offers only the top-one child at the condition and then makes binary forks. With constant masses its reward is $1+q_1(1+Q_2+Q_2^2+Q_2^3)$. Using the full-binary formula at the condition would overstate its progress. At a stop token or transaction boundary the implementation must also account for clipping and carries before interpreting the row rate as emitted tok/s. [`uniform_tree_length`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L51) · [Track 1 execution and progress contract](qfn_mtp_tree_optimizations.md#L5)

For tree and chain rewards $E_T,E_C$ and common verifier residual $V$, put $t_C=Dc_s+V$ and $t_T=hc_b+V+g$, where $g$ includes the eager GDN copy tax. For positive times the tree wins precisely when $E_C g < E_T t_C-E_C(hc_b+V)$. At $q_1=0.75,q_2=0.20$, $c_s=c_b=540.4$ µs, $V=16{,}114$ µs and $g=7\times100$ µs, Lean proves strict dominance. The chain yields 3.95991 tokens in 24.220 ms and the tree 3.78241 in 18.9756 ms, or **163.50 versus 199.33 tok/s**. A tree can win even after losing some yield at depth. [`tree_rate_crossover`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L61) · [`four_level_rate_witness`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L69)

### Chain and tree comparison

The suite fits two conditional top-one probabilities, one for hops 1–7 and another for 8–15, to the measured f7 and f15 mean progress of each profile. It picks the nearest fit on a 0.001 grid. Aggregate chain counters leave the allocation of residual probability among siblings unidentified. The table uses three explicit allocations. For all depths the second and third masses are fixed shares of $1-q_1$ within a profile. The remaining mass exits the offered tree. [Fit procedure](../qfn_zero_ulp_batch_tree_bellman_stripe_experiments.py#L62)

| Acceptance profile | Early top-one | Early second-ranked token mass $q_2$ | Early third-ranked token mass $q_3$ | Late top-one | Shares of residual for second, third |
|---|---:|---:|---:|---:|---|
| RTX IQ1_S | 0.756 | 0.1952 | 0.0244 | 0.776 | 80%, 10% |
| RTX IQ1_M | 0.808 | 0.0960 | 0.0640 | 0.770 | 50%, 33⅓% |
| MI50 IQ1_S, §7.12 | 0.831 | 0.0676 | 0.0507 | 0.873 | 40%, 30% |

All columns below use **one RTX IQ1_S cost ledger** to isolate the effect of acceptance. The last two columns transfer only the acceptance fit. Each profile cell gives **expected tokens/tx · modeled tok/s**. T3 offers 3/2/1 children per parent across successive levels, T4 offers 1/2/2/2 and T5 offers 1/2/2/1/1. Every retained prefix has a unique parent. The suite computes the same expectation independently by summing disjoint terminal outcomes. [Tree construction and endpoint oracle](../qfn_zero_ulp_batch_tree_bellman_stripe_experiments.py#L75)

| Schedule | Level widths | Verifier rows | GDN copies | ms/tx | RTX IQ1_S profile | RTX IQ1_M profile | MI50 IQ1_S profile |
|---|---|---:|---:|---:|---:|---:|---:|
| Chain 7 | 7 × 1 | 8 | 0 | 15.8650 | 3.6611 · 230.76 | 4.2621 · 268.65 | 4.5715 · 288.15 |
| Chain 15 | 15 × 1 | 16 | 0 | 24.2200 | 4.0857 · 168.69 | 4.9218 · 203.21 | 5.8180 · 240.22 |
| T3 | 3, 6, 6 | 16 | 5 | 18.2352 | 3.6052 · 197.70 | 3.5501 · 194.69 | 3.5112 · 192.55 |
| T4 | 1, 2, 4, 8 | 16 | 7 | 18.9756 | 3.8098 · 200.77 | 3.7957 · 200.03 | 3.8517 · 202.98 |
| T5 | 1, 2, 4, 4, 4 | 16 | 3 | 19.1160 | 4.0672 · 212.76 | 4.1634 · 217.79 | 4.2697 · 223.36 |

With one reusable writable child at each parent, Track 1 counts exactly $\ell-1$ eager copies for $\ell$ leaves. The per-copy price here is an assumed **100 µs for all affected state**. For T4 the 11 saved sweeps buy 5.9444 ms. Its wall-time advantage vanishes at **849.2 µs/copy**. Its rate advantage on the fitted IQ1_S curve vanishes earlier, at about **616 µs/copy**. At 1 ms/copy the tree also loses on time. For unequal yields, exhausting the time saving proves a rate loss only if $E_T\le E_C$ (equality of time and yield gives a tie). The formal result reuses Track 1's structural copy theorem. [Track 1 copy count](../MLResearch/MTPGdnEpochTree.lean#L114) · [`leaf_copy_time_crossover`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L340) · [`leaf_copy_rate_bound`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L347)

Verifier equivalence is a per-prefix claim. Start each tree row from the exact bits of its parent, use the same serial token transition, and induction gives the serial state on every retained path of any prefix-closed topology. The state can include every FP32 word, KV/GDN state and sampler history. Which path ultimately commits depends on the target rule. A ragged six-row recurrent replay matches all serial paths, while consuming the preceding packed row corrupts five. [`tree_verifier_exact`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L76) · [Ragged replay](../qfn_zero_ulp_batch_tree_bellman_stripe_experiments.py#L301)

## B. Draft stopping at verifier bucket boundaries

For depth $d$, $S_0=1$, $S_d=\prod_{i=1}^d p_i$, $E_d=\sum_{i=0}^d S_i$, and $T_d=dc+V(d)>0$. Every issued draft hop costs $c$, since target verification occurs after drafting. Under a stationary renewal model with finite means, the throughput objective is the ratio of expected progress to expected time. An attained rate $\lambda$ is optimal precisely when the greatest policy surplus $\mathbb E[L_\pi]-\lambda\mathbb E[T_\pi]$ equals zero. Both weak and strict comparisons follow by multiplying by positive expected time. Averaging individual transaction rates would weight the transactions differently. [`rate_surplus_sign`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L99) · [`optimal_rate_zero`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L104)

Write $F_d=E_d-\lambda T_d$. Its increment is $\delta_d=S_d p_{d+1}-\lambda(c+V(d+1)-V(d))$. Backward induction sets $B_D=F_D$ and $B_d=\max(F_d,B_{d+1})$. Equivalently, the extra value from continuing is $G_d=\max(0,\delta_d+G_{d+1})$, $G_D=0$. For finite observable classes the DP chooses a depth for each class at the **same** rate. Dinkelbach then replaces $\lambda$ by the selected policy's aggregate $\mathbb E[L]/\mathbb E[T]$. Each positive-surplus update strictly increases the rate. Finitely many policies and exact arithmetic give termination at zero. [`marginal_surplus`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L118) · [`bellman_exact`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L132) · [Exact iteration and exhaustive oracle](../qfn_zero_ulp_batch_tree_bellman_stripe_experiments.py#L168)

If $0\le p_i\le1$, then $S_{d+1}\le S_d$ even if the next conditional confidence rises. For $\lambda\ge0$ and nondecreasing verifier increments, $\delta_d$ is nonincreasing. All steps before the first nonpositive increment increase surplus, and every longer horizon has at most the surplus at that stop. A strictly negative stopping test picks the last member of a plateau of optima. This proves the requested result under decreasing confidence and also covers confidence rebounds. Positive bucket jumps followed by flat steps violate discrete convexity. In that case a locally unprofitable payment can unlock multiple cheap hops, which the backward pass prices together. [`survival_antitone`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L149) · [`first_stop_optimal`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L158)

### A calibrated stopping table

With $c=540.4$ µs, choose the verifier bucket by the smallest capacity covering the condition and $d$ candidates. The residual prices for capacities **1, 4, 8, 16** are **7,197.0, 9,639.6, 12,082.2, 16,114.0 µs**. M8 and M16 subtract 7 and 15 draft hops from their measured transaction walls. M4 is an interpolation between M1 and M8. These residuals include other transaction work. A new implementation needs prices measured at its own dispatch boundaries. [Experiment cost inputs](../qfn_zero_ulp_batch_tree_bellman_stripe_experiments.py#L27)

Consider three observable context classes with weights ¼, ½, ¼. The low class starts at 0.58 and loses 0.02 per hop, the middle class uses the fitted IQ1_S curve, and the high class starts at 0.96 and loses 0.01 per hop. At **291.8911 modeled tok/s**, four exact backward passes including the zero-surplus check give the following policy. Enumerating all $16^3=4096$ conditional policies produces the same optimum. Its mixture means are 3.93605 tokens and 13.4847 ms/tx. Class weights and confidence curves are scenario inputs. The audited dyn15 measurement remains 14.788 ms/tx on IQ1_S. [Stopping experiment](../qfn_zero_ulp_batch_tree_bellman_stripe_experiments.py#L197)

| Observable class | Bellman stop depth | Myopic stop at the same rate | Expected tokens/tx at Bellman stop | ms/tx |
|---|---:|---:|---:|---:|
| Low | 0 | 0 | 1.0000 | 7.1970 |
| Fitted IQ1_S | 3 | 0 | 2.7596 | 11.2608 |
| High | 15 | 3 | 9.2250 | 24.2200 |

For $S_d>0$ the next hop alone pays when $p_{d+1}\ge\tau_d=\lambda(c+\Delta V)/S_d$. At the same survival a positive jump increases the threshold by exactly $\lambda\Delta V/S_d$. A threshold above one rules out a profitable single hop. The table includes counterfactual depths so both bucket transitions can be inspected even when the fitted class would already have stopped. For zero survival use the unnormalized marginal. [`bucket_cliff`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L173)

| Depth | Bucket now → next | Survival | Next confidence | Threshold at flat price | Actual threshold |
|---:|---|---:|---:|---:|---:|
| 0 | 1 → 4 | 1.0000 | 0.756 | 0.1577 | 0.8707 |
| 1 | 4 → 4 | 0.7560 | 0.756 | 0.2086 | 0.2086 |
| 2 | 4 → 4 | 0.5715 | 0.756 | 0.2760 | 0.2760 |
| **3** | **4 → 8** | **0.4321** | **0.756** | **0.3651** | **2.0152** |
| 4 | 8 → 8 | 0.3267 | 0.756 | 0.4829 | 0.4829 |
| 6 | 8 → 8 | 0.1867 | 0.756 | 0.8449 | 0.8449 |
| **7** | **8 → 16** | **0.1411** | **0.776** | **1.1176** | **9.4557** |
| 8 | 16 → 16 | 0.1095 | 0.776 | 1.4402 | 1.4402 |

**Exact dip counterexample.** Use $p=(2/5,99/100,99/100)$, $c=1/4$ and bucket prices 2 at depth zero and $5/2$ at depths 1–3, in normalized time units. The optimal rate is $54701/81250$ tokens/unit. In depth order the surpluses are $-14076/40625$, $-146711/325000$, $-9089/40625$, and $0$. One-step lookahead stops at zero, two steps recover the initial loss and depth three maximizes throughput. Both the confidence dip and the price schedule are explicit. With a flat verifier price the marginal rewards are $0.4,0.396,0.39204$ against a constant marginal cost, so the proposed reversal from confidence alone is impossible. [`confidence_dip_cliff`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L323) · [`flat_price_no_recovery`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L331)

## C. Output stripes and the peer tail

The stripe layout is a bijection from logical channels to pairs of stripe ID and stripe-local index. For $k=2$, channels 0–1279 and 1280–2559 belong to distinct producers. For each channel the kernel sees the same ordered K operands, rounding/contraction contract, slot weights, slot accumulation from 0 through 9 and shared contribution where applicable. Each collective starts from logical rank zero and consumes the other rank words in communicator order. Transport readiness may change across channels. No arithmetic operand or instruction order within a channel may change. Lean proves equality of the entire word-valued output function for arbitrary word operators and any bijective partition. The same layout argument applies to an attention output projection with its canonical per-channel arithmetic. [`striped_channel_exact`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L194) · [Native slot fold](qfn_reversible_undo_stripe_and_carry.md#L139) · [Native peer fold and protocol selection](qfn_reversible_undo_stripe_and_carry.md#L125)

The binary32 fixture uses a 2,560-channel routed down projection with five inner terms per slot and separate multiply and add rounding. A channel-major serial interpreter and a tile-major implementation with reverse stripe completion produce **0/2,560 differing words** for each of $k=1,2,4,16$, on both TP2 and TP4. Reversing the ten slots as a negative control changes **1,677/2,560** TP2 and **1,750/2,560** TP4 words. This exercises finite synthetic operands and exact byte comparisons. Native quantized readers, fused instructions, cast modes and shared-expert placement still need parity against the deployed kernels. The audit records a real one-ULP contraction change that propagated into routing. [Serial oracle](../qfn_zero_ulp_batch_tree_bellman_stripe_experiments.py#L329) · [Stripe replay](../qfn_zero_ulp_batch_tree_bellman_stripe_experiments.py#L349) · [Router cascade](qfn_empirical_trained_qfn_mi50_audit.md#L694)

For $k\ge1$ stripes, set $a=T_{\rm proj}/k$ and $b=L_{\rm lat}+L_s+W/k$. The $j$th stripe becomes ready at $ja$. Its peer engine finishes at $F_j=\max(ja,F_{j-1})+b$, $F_0=0$. For nonnegative service times this gives $F_k=a+b+(k-1)\max(a,b)$. If $a\ge b$ the producer covers each preceding service and the last stripe finishes at $T_{\rm proj}+L_{\rm lat}+L_s+W/k$. The saving against an unstriped dispatch is $(k-1)W/k-L_s$. Two covered stripes win exactly when $W/2>L_s$. If service exceeds compute, the queue grows, so the tables evaluate the recurrence at every count. [`pipeline_no_backlog`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L209) · [`covered_roofline`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L222) · [`hidden_wire_fraction`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L231) · [`two_stripe_break_even`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L239)

A scheduler that pays **every submission's setup on the critical path** has a separate exposed budget $H(k)=kL_s+W/k$. For $W,L_s>0$ the unique positive real minimizer is $z=\sqrt{W/L_s}$ because $H(x)-H(z)=L_s(x-z)^2/x$. A positive integer $k$ minimizes the budget precisely when $L_s k(k-1)\le W\le L_s k(k+1)$. Thus two is an integer optimum when $2L_s\le W\le6L_s$, and beats both one and sixteen strictly when $2L_s<W<32L_s$. For $L_s=3$ µs and $W=12$ µs, those three budgets are 15, 12 and 48.75 µs. The physical pipeline has a different optimum because a covered setup drops out of wall time. [`continuous_stripe_optimum`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L249) · [`integer_stripe_optimum`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L273) · [`two_beats_extremes`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L355)

### Pricing 96 trunk boundaries

The underlying collective measurements are finite-payload services. On RTX, M1 LL64 measured 11.26 µs (Bulk128 12.29) and M8 Bulk128 measured 20.48 µs (LL64 23.55). On MI50, a direct-push reduction of 2,560 FP32 elements measured 12.15 µs. The separate MI50 streaming transport achieved 13.94 GB/s against a 14.18 GB/s shader-ring ceiling, reported as 98.2%. That streaming measurement includes a different transport path. It supplies a bandwidth proxy for pricing, while the exact word contract requires bit-preserving transport. [PeerPush measurements](qfn_reversible_undo_stripe_and_carry.md#L127) · [MI50 transport ceiling](qfn_empirical_trained_qfn_mi50_audit.md#L307)

- **RTX service split.** Treat the whole M1 service as an effective fixed floor $L=11.26$ µs. Incremental wire is zero at M1 and $20.48-11.26=9.22$ µs at M8. For f15 allocate the 4,331 µs aggregate across 30 draft M1 boundaries and 97 verifier-sized boundaries (96 trunk plus one final). The inferred incremental price per verifier boundary is $(4331-127L)/97=29.907$ µs. This allocation is underdetermined by the profile. It avoids counting the finite M1 payload again.
- **MI50 service split.** Use $L=12.15$ µs and price $3\times2560\times4\times(M-1)$ extra sender bytes at 13.94 GB/s. This assumes serialized injection to three peers and gives $W=0,15.426,33.056$ µs for M1/M8/M16. The 30.293 ms f15 reference uses IQ1_M, while M1 and f7 use the later IQ1_S runs.
- **Compute and setup assumptions.** Apply the change only at the 96 trunk boundaries and leave draft and final communication in the baseline. Take $T_{\rm proj}=26,44,60$ µs per eligible boundary at M1/M8/M16 and incremental $L_s=0.75$ µs for $k>1$. Use zero incremental setup for the unstriped dispatch. These are candidate overlap windows and setup costs. The 158 µs gross HCFFN layer time cannot establish any of them. [Scheduling and price replay](../qfn_zero_ulp_batch_tree_bellman_stripe_experiments.py#L246)

Each entry is projected **ms/tx**, with **ms saved** in parentheses. Negative savings mean the extra stripe launches lengthen the transaction.

| Platform | Mode | k = 1 | k = 2 | k = 4 | k = 16 |
|---|---|---:|---:|---:|---:|
| 2×RTX 3090 | M1 | 7.197 (0) | 7.269 (−0.072) | 8.856 (−1.659) | 22.223 (−15.026) |
| 2×RTX 3090 | f7 | 15.865 (0) | **15.494 (+0.371)** | 16.228 (−0.363) | 29.271 (−13.406) |
| 2×RTX 3090 | f15 | 24.220 (0) | **22.856 (+1.364)** | 23.431 (+0.789) | 36.186 (−11.966) |
| 4×MI50 | M1 | 6.492 (0) | 6.564 (−0.072) | 8.407 (−1.915) | 22.800 (−16.308) |
| 4×MI50 | f7 | 16.223 (0) | **15.555 (+0.668)** | 16.842 (−0.619) | 30.911 (−14.688) |
| 4×MI50 | f15 | 30.293 (0) | **28.778 (+1.515)** | 29.760 (+0.533) | 43.541 (−13.248) |

On RTX f15 each half has 30 µs of compute and about 26.96 µs of service. Hiding half the incremental wire pays back 14.20 µs per eligible boundary after setup, or 1.364 ms across 96. With only 72 eligible boundaries the same assumptions give 1.023 ms. The upper end of a 1.0–1.8 ms estimate would require a different wire/latency split or more hideable work. Even hiding half of *all* incremental f15 wire in this allocation gives only 1.450 ms before setup. [Overlap recurrence and assertions](../qfn_zero_ulp_batch_tree_bellman_stripe_experiments.py#L232)

For every positive $k$, the last stripe is released at $T_{\rm proj}$ and still owes its peer service. Consequently $F_k\ge T_{\rm proj}+L_{\rm lat}$ for any backlog. This bound survives arbitrarily fine splitting. Positive per-stripe latency can make the queue grow as $k$ increases. At M1 a covered, zero-incremental-wire service with zero extra setup exactly attains the bound. The 11.26 and 12.15 µs values instantiate the **effective M1 floor assumption**. Establishing a physical zero-byte latency would require a same-protocol size sweep. [`tail_latency_barrier`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L306) · [`latency_only_exact`](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L317)

## Llaminar integration and qualification

1. **Populate the `MTPSpeculativeController` decision table.** Key calibration by device group, quantization, physical verifier bucket, depth and an observable confidence class. Record issued hops, prefix reach/miss counts, censoring, committed tokens, carry in/out and transaction wall time on matched exposures. Estimate conditional reach from the population still at risk. Fit $V_1,V_4,V_8,V_{16}$ and hop costs on calibration exposures, then evaluate the table on held-out prompts. Keep excluded or unobserved siblings separate from misses. Run the shared-rate Dinkelbach update offline, publish stop/continue bits with a profile version, and let the controller consult them before issuing the next draft hop. If later observations reveal new confidence information, the continuation entry needs an expectation over **observable successor states** and their survival estimates. The printed finite-class table assumes the class is observable at entry. [Track 1 controller evidence](qfn_mtp_tree_optimizations.md#L125) · [Exact DP implementation](../qfn_zero_ulp_batch_tree_bellman_stripe_experiments.py#L154)
2. **Batch `blk.48` and LMHead by level.** Reserve a condition row plus 15 candidate rows with explicit parent IDs, token positions and stable top-token ties. Issue a grouped predictor/head on each live frontier and place children by parent and token ID. Distinguish the number of parent logits produced from the number of selected children. Include root seeding, carry, padding and any second panel visit in the measured level price. Supply ancestor-only QSA masks and private parent-indexed GDN images/checkpoints. On rejection discard off-path state. Apply the serial RNG, penalty history, correction/bonus and commit rules only to the chosen path. Validate every live row against a serial replay of its own prefix, including logits, GDN words and KV positions. Record GDN bytes copied and actual fork counts. [Track 1 state contract](qfn_mtp_tree_optimizations.md#L48) · [Arbitrary-tree verifier theorem](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean#L76)
3. **Split `GV_HCFFN` down and attention `W_O` on output columns.** Produce two complete 1,280-channel tiles per live row. Preserve each dot, slot order, shared contribution and peer rank order. Give each tile a disjoint receive buffer and generation. Release its producer event only after every source word is visible, then enqueue that tile's `PeerPush` while the next tile projects. All ranks must agree on protocol, stripe extent and row stride, including partial or padded rows. Recompute LL64/Bulk128 eligibility for the **actual** stripe payload. Join both completion events before residual, normalization, slot reuse or graph publication. Use bounded launch/event dependencies that allow both engines to make progress. The retained cooperative grid has a documented spin-wait residency hazard. [Protocol threshold and rank fold](qfn_reversible_undo_stripe_and_carry.md#L125) · [Residency and completion edges](qfn_reversible_undo_stripe_and_carry.md#L135)
4. **Qualify by bucket and topology.** Capture producer-end, peer-start, peer-end and consumer-ready timestamps per stripe and per rank. Fit startup and bytes/service in each protocol, charge the slowest rank, and compare k=1/2/4/16 under the same clocks, token exposure and graph mode. Use bytewise projection outputs, rank banks, row logits, greedy IDs and committed state as parity checks. For the integrated controller compare against both fixed-7 and deployed dyn15 with matched prompt/seed distributions. Report observed tokens and total elapsed time alongside the verifier-bucket histogram. This separates fewer draft levels, fewer transactions and overlapped peer service in an end-to-end result. [Audit parity and timing baselines](qfn_empirical_trained_qfn_mi50_audit.md#L612)

## Reproduction

The module contains **28 public theorems**, seven per pillar. The Python suite uses exact fractions for probability, cost, Dinkelbach iteration and the peer recurrence. Decimal table entries are rounded for display. Its only floating-point workload is the bounded binary32 fixture and display conversion. The commands below operate from the repository root and lint the source in memory.

```sh
export PATH="$HOME/.elan/bin:$PATH"
module=MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean
grep -c '^theorem ' "$module"
lake env lean --trust=0 -DwarningAsError=true "$module"
{ cat "$module"; printf '\n#lint only docBlame\n#lint only docBlameThm\n'; } |
  lake env lean --trust=0 -DwarningAsError=true --stdin -
python3 -B -Werror qfn_zero_ulp_batch_tree_bellman_stripe_experiments.py
```
