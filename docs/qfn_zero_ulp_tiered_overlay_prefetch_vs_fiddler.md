# Batch 25 · Track 82 — Zero-ULP cross-layer TieredOverlay prefetch

**A cold expert used by one row and the same expert used by eight rows call for different transfers.** At 13.20 GB/s, fetching a TP1 Q8_0 expert takes 395.636 µs before compute. Shipping one FP32 activation and its result takes 1.552 µs on the link. With the illustrative CPU and GPU services below, activation shipping wins at one row and weight fetching first wins at eight. The decision uses the number of rows routed to **that expert**. In held-out eight-row decode, only 7.35% of distinct expert groups even reach the five-row Q4_K TP1 threshold. [Crossover proof](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L111) · [Held-out groups](./qfn_batch20_outofsample_validation.json)

## Where the next-layer copy fits

The supplied December 10, 2026 pin is `llaminar/llaminar@qfn-megakernels`, commit `64d4245054`. Its `CUDAMappedGroupedVerifierHCFFNM1.cuh` runs the M1 megakernel at three CTAs/SM and overlaps the router with shared gate/up work. Within the same layer, dispatch overlaps local `tier_0` execution. In `CUDAMappedOverlayReturnFoldGate.cu`, the return path combines zero-copy return handling with an overlapped P2P broadcast. Track 72B seeds startup residency from the multi-domain `llaminar.moe-routing-prior v1`. These schedules still wait for the current layer’s cold contributions at the fold. Cross-layer staging is the proposed change. The available source checkout predates the requested pin, so these kernel details follow the supplied commit descriptions. [3-CTA M1](https://github.com/llaminar/llaminar/commit/64d4245054) · [Track 72B seeding](https://github.com/llaminar/llaminar/commit/1fb3158e7e) · [Overlapped broadcast](https://github.com/llaminar/llaminar/commit/0f5932b8f7) · [Zero-copy return](https://github.com/llaminar/llaminar/commit/9d3368c1b8)

For two branches launched after a common prefix, the first legal fold starts at $T_{attn}+\max(T_{local},T_{remote\ miss})$. Here $T_{remote\ miss}$ ends when the **last required remote slot** is ready, including any shared-link serialization. Across 48 joins per step, the supplied UD-Q4_K_XL, UD-Q6_K_XL and Q8_0 scenario has 1–4 cold slots at an affected join. Local work of 40–60 µs against a 150–400 µs remote branch leaves 90–360 µs exposed. Those timing ranges describe the scenario. The captures below measure router behavior. [Critical path](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L75) · [Exposed stall](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L78)

While layer $l$ runs, copy predicted cold blocks for $l+1$ into a separate bank. Publish a complete image with its layer and expert tag, scoped to the same model version, quant and TP shard. At $l+1$, consume a ready image only for an exact router-selected slot. Resolve a missing or stale tag through the normal path. Scatter each result to its token and original slot, then run the canonical fold with the original gates. Bit equality requires the CPU and GPU paths to deliver the same per-slot words, including the chosen rounding and reduction order. [Disjoint write](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L34) · [Sound publication](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L38) · [Consumption iff](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L49) · [Exact fallback](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L54) · [Canonical fold](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L67)

## Crossover by quant, TP rank and expert occupancy

Three matrices with $H=2560$ and $F_r=640$ contain 4,915,200 weights per expert. Block payloads are 10 B/32 weights for Q2_0, 144 B/256 for Q4_K, 210 B/256 for Q6_K and 34 B/32 for Q8_0. TP2 and TP4 divide each image by two and four. The PXB calibration is a 16 MB peer copy. The MI50 PCIe3 comparison uses 13.94 GB/s peer streaming. Applying either rate to host traffic is a modeling assumption. [Geometry proof](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L100) · [SM86 roofline, measured transfer](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md#L20) · [MI50 measurements](./qfn_empirical_trained_qfn_mi50_audit.md#L30)

Let $M$ rows use one cold shard of $b$ bytes. An FP32 activation round trip costs $a=2H\cdot4=20{,}480$ bytes per row. At $B$ bytes/µs with $s$ µs of uncontended lookahead, set $b_e=\max(0,b-Bs)$. Fiddler service is $M(c+a/B)$ and weight service is $b_e/B+Mg$. For $D=a+B(c-g)>0$, the **first strict weight win** is $M^*=\lfloor b_e/D\rfloor+1$. A tie goes to shipping. If $D\le0$, the weight path has no strict win in this model. [Closed form](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L111) · [Slack monotonicity](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L149)

The table assumes $c=55$ and $g=5$ µs per participating row, $B=13{,}200$ B/µs per rank, one cold copy per group and $s=0$. The two service constants are scenario inputs. Startup, TP collectives and contention are excluded here. **F** ships activations and **W** fetches weights. [Threshold matrix](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L126) · [Singletons](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L131) · [Grouped rows](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L135)

| Quant | TP | Bytes/rank | Copy µs | First W | M=1 | M=4 | M=8 | M=16 |
|---|---:|---:|---:|---:|:---:|:---:|:---:|:---:|
| Q2_0 | 1 | 1,536,000 | 116.364 | 3 | F | W | W | W |
| Q2_0 | 2 | 768,000 | 58.182 | 2 | F | W | W | W |
| Q2_0 | 4 | 384,000 | 29.091 | 1 | W | W | W | W |
| Q4_K | 1 | 2,764,800 | 209.455 | 5 | F | F | W | W |
| Q4_K | 2 | 1,382,400 | 104.727 | 3 | F | W | W | W |
| Q4_K | 4 | 691,200 | 52.364 | 2 | F | W | W | W |
| Q6_K | 1 | 4,032,000 | 305.455 | 6 | F | F | W | W |
| Q6_K | 2 | 2,016,000 | 152.727 | 3 | F | W | W | W |
| Q6_K | 4 | 1,008,000 | 76.364 | 2 | F | W | W | W |
| Q8_0 | 1 | 5,222,400 | 395.636 | 8 | F | F | W | W |
| Q8_0 | 2 | 2,611,200 | 197.818 | 4 | F | W | W | W |
| Q8_0 | 4 | 1,305,600 | 98.909 | 2 | F | W | W | W |

Q8_0 TP1 costs **400.636 µs** including GPU compute versus **56.552 µs** for one shipped row. Across all three large quants and TP degrees, simultaneous M=1 shipping and M=8 fetching require $47.9030<c-g<50.8121$ µs/row (rounded endpoints). The singleton weight criterion is $b_e<680{,}480$ B. Q2_0 TP4 meets it, as does IQ2_XXS TP2 at 633,600 B (66 B per 256 weights). [Q8 loss](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L259) · [Small-shard proof](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L142) · [IQ2_XXS layout](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/tensors/BlockStructures.h#L545)

## What the two captures establish

The live `qfn.live_numerical_profile.v1` capture covers 48 layers × (595 prefill + 63 decode tokens), with top-10 routing among 512 experts and $M_l=I_4$. In package A, `hc_operators_decode.Lxx_{attn,ffn}.w_post.trunk_update_ratio_mean` gives the relative updates at each branch. Across L0–L47, attention min/mean/max are **0.08625 / 0.27305708 / 1.98884**, and FFN values are **0.07485 / 0.22279042 / 1.74289**. Both maxima occur at L0. Package B's `router_decode.per_layer` contains support sizes, token-window unions and 10th–11th margins. The replay reads every layer record. [Live profile](./qfn_live_numerical_profile_q4kxl.json)

For an additive identity-trunk update $h'=h+\Delta$ in the **same router input space**, Cauchy–Schwarz bounds a row’s logit change by $\lVert w\rVert_2\lVert\Delta\rVert_2$. For a selected/challenger pair use their row difference $w_i-w_j$. A strict gap above that bound preserves their order. Certifying a whole top ten requires coverage of every boundary pair and any normalization or HC readout between trunk and router input. Mean update ratios alone cannot certify an individual token. [Logit drift](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L163) · [Pairwise margin](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L167)

In live decode the in-sample layer top-50 sets cover **0.770668** of slots, implying **2.29332** cold slots per layer on average. Mean unique experts per 4/8/16-token window are **25.3684 / 40.1715 / 64.5156**. The held-out `track63a_rmax.heldout_dec` counts **3.17622 / 43.2188** and **8.35807 / 68.9427** groups per layer with at least five rows out of all distinct groups at widths 8 and 16. Those give **7.3492%** and **12.1232%** before checking residency. [Live router windows](./qfn_live_numerical_profile_q4kxl.json) · [Held-out occupancy](./qfn_batch20_outofsample_validation.json)

For the Batch 20 `qfn.batch20_oos_validation.v1` capture, the held-out prompt is C++ and numerical linear algebra, with 554 prefill and 31 decode tokens. The table reads `track63b_cross_prompt_residency_and_rescues.by_C`. The fixed resident sets come from prompt595 prefill. The final column is the archived B3/K16 residency rescue. All hit rates are fractions of selected slots. [OOS capture](./qfn_batch20_outofsample_validation.json)

| C | Prefill top-C Jaccard across prompts | Same-prompt decode hit | Held-out prefill hit | Held-out decode hit | Held-out cold slots/layer | B3/K16 decode hit |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.0590 | 0.411156 | 0.115061 | 0.254032 | 7.45968 | 0.459341 |
| 128 | 0.1450 | 0.742272 | 0.250951 | 0.501008 | 4.98992 | 0.674126 |
| 192 | 0.2673 | 0.851882 | 0.365411 | 0.620363 | 3.79637 | 0.777755 |

The live consecutive-token pair union of 16.2218 gives **3.7782 shared IDs**, a temporal carryover share of **0.37782** at fixed layer. Predicting across layers needs the joint counts for $P(e_{l+1}\mid e_l)$. For resident-hit probability $r$, improving conditional cold rescue from $p_s$ to $p_c$ adds $(1-r)(p_c-p_s)$ to slot hit rate. Neither archive publishes the paired cross-layer IDs. Even identical expert marginals allow complete reversal of conditional transitions. For equal-size sets with Jaccard $J$, the uniform shared fraction is $2J/(1+J)\le2J$. Using the reported mean 0.059 as input gives an upper bound of 0.118 at archive precision. Activation-weighted cold precision needs separate observations. [Conditional mixture](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L175) · [Carry gain](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L184) · [Reversal witness](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L234) · [Jaccard bound](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L243)

## Copy budget and the PCIe contention trap

With identical images and available link time $s$, the maximum fully hidden copies are $K_{max}=\lfloor sB/b\rfloor$. A 50 µs PXB window can hide one Q2_0 TP4 image and zero complete images in the other eleven configurations. At 250 µs it hides 1/2/4 Q4_K copies at TP1/2/4. On MI50 those counts are 1/2/5, and a TP1 Q8_0 copy takes 374.634 µs. Slack must be available on the copy engine and link while the prior layer runs. [Budget equivalence](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L157)

Consider one critical Q4_K TP1 demand copy, with 50 µs of local work. A timely cold hit saves $S=209.4545-50$ µs. When a failed speculation takes half the link throughout the demand copy, it inflates service from 209.4545 to 418.9091 µs, adding $E=209.4545$ µs. Charge $f=2$ µs per issue. Expected savings per launch are $\pi S-(1-\pi)E-f$, positive exactly when $\pi>\pi_{crit}=(E+f)/(S+E)=1163/2029$. For $n>0$ launches the minimum profitable realized precision is $(\lfloor n\pi_{crit}\rfloor+1)/n$, if attainable. The continuous boundary breaks even. [Precision threshold](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L192) · [Integer minimum](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L199) · [Slowdown](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L208) · [Demand inflation](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L215)

| Timely cold precision | 0 | 0.25 | 0.50 | 1163/2029 | 0.75 | 1 |
|---|---:|---:|---:|---:|---:|---:|
| Savings per launch (µs) | −211.4545 | −119.2273 | −27.0000 | 0 | +65.2273 | +157.4545 |

At fixed 50% precision, increasing the speculative share of the saturated link from 25% to 50% to 75% changes savings from **+42.8182** to **−27.0000** to **−236.4545 µs** per launch. The corresponding break-even precisions are 0.313243, 0.573189 and 0.800138. Choosing Fiddler as the M=1 fallback gives a different threshold. At 50% link share its activation transfer doubles while the 55 µs CPU service stays fixed. Baseline and failed joins take 56.5515 and 58.1030 µs, respectively. The ready GPU result fits within 50 µs of local work, giving $\pi_{crit}=0.438295$ to six decimals.

**Synthetic domain-shift test.** Sixteen predecessor IDs each have a preferred cold successor with conditional probability 0.95 on a cold draw. The generator takes its C=50 hot probabilities from the two measured same-prompt and held-out decode hits above. It rotates the successor for 12 of 16 contexts on shift. After 4,096 training observations, the frozen proposal hits 2,281/4,096 times in the source domain and 733/4,096 in the target. On the same target stream, an online predictor uses the previous 32 observations of each context, including resident hits in the denominator. It issues only above the precision threshold and updates after exact routing even when it declines to issue. It hits **2,626/3,662** launches. Modeled savings per target opportunity change from **−145.4364 µs** frozen to **+47.4631 µs** online. Measuring that gain on QFN requires a timestamped cross-layer routing and DMA trace. [Experiment](../qfn_zero_ulp_tiered_overlay_prefetch_experiments.py)

## Binary32 replay

The six-coordinate fixture uses seeded router and expert weights. It uses the observed layer support, median router margins and residual update ratios to construct the workload. The predictor evaluates the next router on the current state before its residual update. A 250 µs Q4_K TP2 budget permits two copies at each of 47 boundaries. Two separately tagged, eight-slot banks hold the staged bytes. The baseline ships cold activations, ProMoE fetches a missed block, and the hybrid chooses the cheaper fallback at each expert’s actual occupancy. All three round each multiply and add to binary32 and use the exact gate and canonical slot at return. The comparisons cover every layer output and check the exact route IDs. [Replay implementation](../qfn_zero_ulp_tiered_overlay_prefetch_experiments.py)

| Width | Words compared per policy | ProMoE differences | Hybrid differences | Reversed fold differences | Aliased bank differences |
|---:|---:|---:|---:|---:|---:|
| 1 | 288 | 0 | 0 | 250 | 276 |
| 8 | 2,304 | 0 | 0 | 1,089 | 2,208 |
| 16 | 4,608 | 0 | 0 | 2,002 | 4,308 |

The order control reverses the floating-point fold. The alias control maps the next and current banks onto the same physical payloads while keeping separate live tags, so a matching tag can return overwritten bytes. A properly tagged direct-mapped collision instead evicts the candidate and forces a demand fallback. At M=16 the hybrid consumed 89 staged groups, shipped 622 cold groups and fetched 621 on demand. These are CPU fixture results. Device parity and end-to-end speed remain unmeasured. [Aliased-word witness](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L221) · [Premature eviction](../MLResearch/QFNZeroULPTieredOverlayPrefetchVsFiddler.lean#L227)

## Literature and reproduction

Fiddler chooses CPU or GPU expert execution based on participating tokens and transfer costs. ProMoE uses intermediate states to predict later experts and prefetch their weights asynchronously. DuoServe-MoE separates prefill scheduling from predictive decode caching. MoE-Infinity uses activation traces for cache placement and prefetch. MoE-SpeQ uses a quantized draft to look ahead across future tokens. Track 82 borrows these scheduling choices while retaining the exact target router at each layer. [Fiddler, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/8cd1ce03ea58b3d7dfd809e4d42f08ea-Abstract-Conference.html) · [ProMoE, 2025 revision](https://arxiv.org/abs/2410.22134v3) · [DuoServe-MoE, 2025](https://arxiv.org/abs/2509.07379v1) · [MoE-Infinity, 2025 revision](https://arxiv.org/abs/2401.14361v3) · [MoE-SpeQ, 2025](https://arxiv.org/abs/2511.14102v1)

Run from the repository root with Lean 4.34.1 and Python 3.10 or later.

```sh
export PATH="$HOME/.elan/bin:$PATH" && lake build --wfail MLResearch.QFNZeroULPTieredOverlayPrefetchVsFiddler
python3 -B -Werror qfn_zero_ulp_tiered_overlay_prefetch_experiments.py
```
