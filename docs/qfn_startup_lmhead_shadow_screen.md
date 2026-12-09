# Track 70 · Startup-precomputed certified sub-byte LMHead screening

A vocabulary row can be skipped when its **upper bound on the deployed native logit** loses to an established native winner or top-`k` cutoff. The shadow supplies bounds. The returned IDs and score words come from native replay. On the 4,096-row Q8_0 fixture, Q4_0 fetched 12 rows per greedy query and 13–19 per top-10 query. All returned binary32 words matched exhaustive evaluation. On the same top-10 queries, split Q2_0 fetched 99.11% of rows. Precision choice changes the economics even when both screens certify every decision. [Verification suite](../qfn_startup_lmhead_shadow_screen_experiments.py)

## What the hardware and profile measure

The dual RTX 3090 `UD-IQ1_S` MTP f15 trace charges **4.647 ms out of 24.22 ms** to the Q6_K head, or **19.19%** of the step, at **98.8% of peak GDDR6X bandwidth**. This motivates reducing bytes in the projection itself. The numerical capture is a separate unsplit CPU FP32 run of `UD-Q4_K_XL` with a Q8_0 head and ordinary greedy decoding. Its 64 predictions comprise the last position of a 595-token prefill and 63 decode steps. [Silicon trace](qfn_empirical_trained_qfn_mi50_audit.md#L688) · [Capture protocol](qfn_empirical_trained_qfn_mi50_audit.md#L699) · [Profile JSON](qfn_live_numerical_profile_q4kxl.json)

| Static LMHead or output-gain statistic | Profile value |
|---|---:|
| Vocabulary × width | 248,320 × 2,560 |
| Frobenius norm, largest and smallest singular values | 332.421, 140.964, 2.01298 |
| Condition number, stable rank, effective rank | 70.0278, 5.56105, 942.689 |
| Ranks reaching 90% and 99% energy | 2,014 and 2,465 |
| Singular values 16, 64, 256 relative to the first | 0.0688271, 0.0580397, 0.0499984 |
| Row L2 min / p10 / p50 / p90 / max | 0.316929 / 0.554379 / 0.659176 / 0.773621 / 1.41416 |
| Row L2 mean | 0.661410 |
| Output HC gain RMS, min, max | 4.01811, 0.632812, 13.375 (21.14× spread) |

The suite loads `package_b_moe_router_experts_lmhead.static_weights`, including `lmhead_static` and `output_hc_norm_static`. It recomputes stable rank and condition number. The following quantiles use linear interpolation on the actual `final_norm_and_lmhead.per_step` records. The cohort matters for both the gap and the probability mass. [Machine-readable measurements](qfn_live_numerical_profile_q4kxl.json)

| Observable | Steps | Min | p10 | p50 | p90 | Max |
|---|---:|---:|---:|---:|---:|---:|
| Top-1 logit | 64 | 13.4446 | 19.8355 | 22.5848 | 31.2111 | 35.2528 |
| Top-1/2 gap | 64 | 0.09704 | 0.39906 | 2.65895 | 14.3055 | 19.9264 |
| Top-1/2 gap | 63 decode | 0.09704 | 0.38873 | 2.68653 | 14.3415 | 19.9264 |
| Hidden L2 | 64 | 97.3401 | 126.1238 | 159.688 | 188.5645 | 204.020 |
| Top-1 mass (%) | 64 | 9.6374 | 38.3738 | 87.2070 | 99.9999 | 100¹ |
| Top-1 mass (%) | 63 decode | 9.6374 | 38.0174 | 89.5218 | 99.9999 | 100¹ |
| Top-5 mass (%) | 64 | 23.5516 | 82.4618 | 99.3539 | 99.9999 | 100¹ |
| Top-5 mass (%) | 63 decode | 23.5516 | 82.3923 | 99.4971 | 99.9999 | 100¹ |

¹ Rounded as exported. Each record also satisfies the top-two score-gap identity to export precision. Package A gives prefill hidden L2 mean 149.248, median 149.274, mean crest 15.138 and mean excess kurtosis 47.5. The capture found zero maximum difference between FINAL_NORM and the LMHead input. [Package A and B data](qfn_live_numerical_profile_q4kxl.json)

The prefill persistent channels, in order, are **2187, 2190, 634, 490, 88, 723, 2028, 1027**. Channel 2187 accounts for 10.291% of prefill and 12.111% of decode energy by the persistent-channel statistic. Decode replaces 2028 with 1921 in its first eight. The mean tokenwise top-eight share is 24.652% for prefill and 31.841% for decode. The 64-prediction trajectory has a 32.0306% median. Summing the eight fixed-channel fractions gives 23.426% and 29.871% for the respective phase-specific lists. A kernel using a fixed list must measure that list's energy for the current input. [FINAL_NORM profile](qfn_live_numerical_profile_q4kxl.json) · [Outlier audit](qfn_empirical_trained_qfn_mi50_audit.md#L740)

## Certificate and native decision

At startup, decode the actual native row $w_i$ and its proposed packed shadow $q_i$ under their respective format contracts. Accumulate $D_i=\sum_j(w_{ij}-q_{ij})^2$ exactly, or with a verified upper enclosure. Store the least outward representable radius $r_i$ satisfying $r_i^2\ge D_i$. An ordinary nearest-rounded FP16 square root can understate the error. The suite compares integer squares to binary16 values and also checks that the predecessor fails. At runtime the one-sided bound is $r_i\lVert h\rVert$. For a quantized input $a$, the identity

$$
\langle w_i,h\rangle-\langle q_i,a\rangle
=\langle w_i-q_i,h\rangle+\langle q_i,h-a\rangle
$$

gives radius $r_i\lVert h\rVert+\lVert q_i\rVert\lVert h-a\rVert$ with no cross term. To enclose the native output, add certified absolute errors for the native dot and the computed shadow center, account for any bias or input transformation, and round endpoints outward. [Single-sided theorem](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L24) · [Quantized activation theorem](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L30) · [Native rounding enclosure](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L38)

For greedy, an exact incumbent $(b,z_b)$ rules out row $i$ when $u_i<z_b$, or when $u_i=z_b$ and $b<i$. For top-$k$, take the $k$-th largest lower endpoint $t$. There are $k$ distinct rows with native score at least $t$. Hence every row with $u_i<t$ can be removed even when the true boundary has ties. Refining the best $k$ shadow centers first can raise the cutoff. A row tied with the worst exact seed may be discarded only if all $k$ seeds outrank it under the global-ID rule. Charge the seed reads. Re-evaluating the remaining rows in the native arithmetic contract preserves the ordered prefix and its original score words, including signed zeros. [Tie rule](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L45) · [Distinct lower witnesses](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L51) · [Ordered IDs and words](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L66)

On TP4, each shard can establish a local incumbent, prune locally and return its best native FP32 word and global uint32 ID. Every eliminated row is dominated by a retained row on that shard. Dominance composes through the local winner and the global winner. The greedy reduction has an **8-byte candidate payload** per position per participant. A global top-$k$ merge needs each shard's ordered local top-$k$, or an equivalent distributed cutoff and replay. The suite separately runs the four-shard greedy reduction. [Shard composition](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L80) · [Shipped shard-local path](qfn_empirical_trained_qfn_mi50_audit.md#L306)

### Exact hot channels and block norms

Use $q_i^{split}=P_S w_i+P_{S^c}q_i$. Its error is $P_{S^c}(w_i-q_i)$, orthogonal to $P_Sh$. For nonzero $h$, let $\eta=\lVert P_Sh\rVert^2/\lVert h\rVert^2$. The cold radius is $\lVert P_{S^c}(w_i-q_i)\rVert\sqrt{1-\eta}\lVert h\rVert$. At $\eta=0.32$ the contraction is between 0.8246 and 0.8247. Strict improvement requires positive unsplit error and nonzero input as well as positive hot energy. If a split changes the cold codebook, recompute its error and check the cold-error comparison. [Coordinate decomposition](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L104) · [Cold norm](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L118) · [Split enclosure](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L128) · [Strictness](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L135) · [Numeric factor](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L167)

For disjoint blocks, write $a_g=\lVert e_{i,g}\rVert$ and $b_g=\lVert h_g\rVert$. The sum of block radii $\sum_g a_g b_g$ covers the absolute dot error and is at most $\lVert a\rVert_2\lVert b\rVert_2=\lVert e_i\rVert_2\lVert h\rVert_2$. Equality holds precisely when $\lVert b\rVert a=\lVert a\rVert b$, including either zero profile. Nonproportional profiles give a strict gain for exact norms. With outward-rounded metadata, intersect valid bounds or take their minimum. Replacing one radius per row with $G$ half words costs $2GV$ bytes. [Block enclosure](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L147) · [Equality and strictness](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L157)

## How much rank 64 leaves behind

For a truncated SVD, write residual row $R_i=\sum_{j>r}\sigma_j u_{ij}v_j$. Orthogonality of the right singular vectors removes cross terms. Each left singular column contributes $\sum_i u_{ij}^2=1$. Thus $\sum_i\lVert R_i\rVert^2=E_{tail}=\sum_{j>r}\sigma_j^2$, and the RMS row residual is $\sqrt{E_{tail}/V}$. The singular-tail identity requires the SVD truncation. A general rank-$r$ approximation can have a larger residual. [Orthogonal tail identity](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L178) · [Mean-square identity](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L195)

Using one-based ranks, let $A,B,C$ be the squared energy in 65–256, 257–2013 and 2014–2560, respectively. The ratio for $s_{256}$ and $s_1$ gives $s_{256}>7$ even allowing for printed precision, so $A\ge192\cdot7^2$. The first 2,013 modes fall short of 90%, so $C>F^2/10$. Monotonicity gives $547B\ge1757C$ by summing all pairwise inequalities across the two bands. For $332.42\le F\le332.422$ this yields

$$
E_{tail}>192\cdot7^2+\frac{2304}{547}\frac{332.42^2}{10}
=\frac{95\,644\,000\,608}{1\,709\,375}.
$$

This exceeds **50.6338%** of total energy, giving an RMS residual above **0.47468** versus 0.667087 for the full row. Squaring and averaging across rows cannot give a lower bound for every row. The claim of a 75% floor from $r_{90}=2014$ alone fails on an explicit descending spectrum with the same crossing and a 45.67% tail. Assuming a 75% tail would give RMS 0.578 and radius 86.7 at perpendicular norm 150. The measured summaries support the smaller certified floor. [Ordered bands](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L204) · [QFN rational floor](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L211) · [Counterexample to the stronger inference](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L233)

An SVD radius uses $\lVert h_\perp\rVert$, the activation outside the retained right-singular subspace. For the live steps, the sufficient fraction $z_{top1}/(\sqrt{E_{floor}/V}\,\lVert h\rVert)$ ranges from **0.1399 to 0.6505**. Above the corresponding threshold the RMS radius exceeds the observed winning score. The profile supplies no per-step projection or row-aligned centers from which to count survivors. For a separation witness, take $W=\mathrm{diag}(2,1)$ and $h=(1/4,-1)$. The winning score is $1/2$. The rank-one loser's upper bound is $+1$. Its exactly representable Q4_0 shadow gives upper bound $-1$. The suite also constructs 64 independent two-column blocks with singular values $\sqrt8,\sqrt2$. All 128 rank-64 upper bounds are 8 against an incumbent of 1. The nibble shadows exclude all 64 negative rows. [Directional condition](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L226) · [Exact nibble witness](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L239)

### Calibration across all 64 live inputs

The table uses the real median row norm 0.659176 and each recorded hidden norm. A row-relative shadow error of 3.5% is a scenario. The other ratios are measured medians on the Q8_0 synthetic bank. Each is applied to every live step to make the scale comparable. Radius below top-1 alone cannot certify DefOut; elimination also depends on the center and the applicable lower cutoff. [Profile](qfn_live_numerical_profile_q4kxl.json) · [Executable calibration](../qfn_startup_lmhead_shadow_screen_experiments.py)

| Radius model | Relative error | Min | p50 | Max | Radius below observed top-1 |
|---|---:|---:|---:|---:|---:|
| SVD floor, perpendicular fraction 1 | RMS floor | 46.206 | 75.801 | 96.845 | 0/64 |
| Q4_0 scenario | 0.03500 | 2.246 | 3.684 | 4.707 | 64/64 |
| Q4_0 fixture calibration | 0.06873 | 4.410 | 7.235 | 9.244 | 64/64 |
| Q3 fixture calibration | 0.14837 | 9.520 | 15.618 | 19.954 | 61/64 |
| Q2_0 fixture calibration | 0.32344 | 20.753 | 34.046 | 43.498 | 9/64 |

With eight exact channels and a *hypothetical* fixed hot share of 0.32, the Q4_0 and Q2_0 fixture median cold residual ratios are 0.06768 and 0.31863. Applying the 0.8246 norm factor gives respective median radii of 5.875 and 27.658 logits. The production certificate uses the actual row radius and current cold norm.

## Native replay and survivor unions

The deterministic fixture has 4,096 rows of width 256 and 16 sign-pattern queries. It interpolates the observed row-norm quantiles, maps the eight prefill channel IDs modulo 256, and puts 25.704% of each query's energy there. Hidden norm is 159.864. A planted group of contenders per query matches the measured winner and gap; the background target logits are uniform on $[-5,5]$. Dense random components orthogonal to those queries set each row's norm. The Q8_0 bank has p10/p50/p90 row norms 0.5542/0.6592/0.7737, median winning score 22.5886 and median top-two gap 2.6981. The synthetic design controls the bulk and the top-10 boundary, neither of which the profile exports per row.

The suite packs and decodes the shadow, stores each least outward half radius, and evaluates endpoints by integer square-root bounds. It checks every interval against exhaustive binary32 accumulation before comparing ranked IDs and packed score words. The dyadic native weights and hidden inputs keep every product and partial sum within the binary32 precision budget. Independent integer-dot replay can therefore reproduce the reference exactly here. The score comparison includes signed-zero and global-ID tie fixtures. The Q3 shadow uses 64 signed three-bit codes, a binary16 scale and one padding byte per group. Q2_0 uses 64 two-bit codes and a binary16 scale. [Executable codecs, screens and replay](../qfn_startup_lmhead_shadow_screen_experiments.py)

Each $M=1$ column below counts charged native reads over 16 queries (denominator 65,536). The $M=8$ columns give counts for two disjoint windows (denominator 4,096 each). The last column counts distinct rows over all 16. These are exact weight-read unions when the gather shares weights across the tile.

| Q8_0 native fixture | Decision | M=1 count | M=1 rate | M=8 union counts | M=16 union count |
|---|---|---:|---:|---:|---:|
| Q4_0 | Greedy | 192 | 0.293% | 96, 96 | 192 |
| Q4_0 + 8 exact | Greedy | 175 | 0.267% | 86, 89 | 175 |
| Q3 | Greedy | 2,774 | 4.233% | 717, 743 | 1,043 |
| Q2_0 | Greedy | 64,744 | 98.792% | 4,094, 4,093 | 4,095 |
| Q2_0 + 8 exact | Greedy | 61,394 | 93.680% | 4,083, 4,084 | 4,089 |
| Q4_0 | Top-10 | 265 | 0.404% | 111, 113 | 211 |
| Q4_0 + 8 exact | Top-10 | 204 | 0.311% | 103, 99 | 199 |
| Q3 | Top-10 | 24,313 | 37.099% | 3,511, 3,459 | 3,756 |
| Q2_0 | Top-10 | 65,447 | 99.864% | 4,096, 4,096 | 4,096 |
| Q2_0 + 8 exact | Top-10 | 64,954 | 99.112% | 4,094, 4,094 | 4,095 |

Re-encoding the same fixture as native Q6_K produces a 210-byte superblock per row. Its exhaustive median winner and gap are 22.5972 and 2.6586. Each shadow is rebuilt against that native bank. For both native formats, all five shadow configurations gave **zero differing greedy or top-10 IDs and zero differing returned score bits** over the 16 positions. Across both banks the suite also checked 655,360 row intervals. The table prices each bank's own measured top-10 survivor fraction at the 2,560-dimensional deployment widths.

| Shadow | Q6_K native M=1 reads / 65,536 | Q6_K M=8 counts | Q6_K M=16 count | Single-position Q8_0 / Q6_K byte ratio |
|---|---:|---:|---:|---:|
| Q4_0 | 257 | 111, 109 | 206 | 1.8720× / 1.4480× |
| Q4_0 + 8 exact | 210 | 105, 101 | 201 | 1.8548× / 1.4337× |
| Q3 | 24,857 | 3,524, 3,526 | 3,788 | 1.3008× / 1.1179× |
| Q2_0 | 65,445 | 4,096, 4,095 | 4,096 | 0.7911× / 0.7449× |
| Q2_0 + 8 exact | 64,974 | 4,095, 4,094 | 4,095 | 0.7921× / 0.7447× |

## DRAM traffic, residency and the MTP tile

Let $s,m,n$ be per-vocabulary-row bytes for the shadow, metadata and native weights. A cold scan with $K$ distinct native reads costs $V(s+m)+Kn$. Effective bytes per row are $s+m+\alpha n$ with $\alpha=K/V$. At equal bandwidth the native/screened time ratio is $n/(s+m+\alpha n)$, greater than one precisely when $\alpha<1-(s+m)/n$. At width 2,560, Q8_0 uses $80\times34=2720$ B/row, or **675,430,400 B**. Q6_K uses $10\times210=2100$ B/row, or **521,472,000 B**. The following caps include the 2 B/row radius. The ratios at 1% are bandwidth-model projections. [Effective bytes](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L260) · [Equal-bandwidth ratio](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L264) · [Strict break-even law](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L270) · [Exact format caps](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L276)

| Shadow | Shadow B/row | Shadow payload B | Q8_0 strict survivor cap | Q6_K strict survivor cap | Q8_0 / Q6_K byte ratio at 1% |
|---|---:|---:|---:|---:|---:|
| Q4_0 | 1,440 | 357,580,800 | 639/1360 = 46.985% | 47/150 = 31.333% | 1.8513× / 1.4354× |
| Q3 | 1,080 | 268,185,600 | 819/1360 = 60.221% | 509/1050 = 48.476% | 2.4522× / 1.9039× |
| Q2_0 | 720 | 178,790,400 | 999/1360 = 73.456% | 689/1050 = 65.619% | 3.6305× / 2.8264× |

| Resident shadow layout | Extra bytes incl. metadata | Native Q8_0 + extra B | Native Q6_K + extra B |
|---|---:|---:|---:|
| Q4_0 | 358,077,440 | 1,033,507,840 | 879,549,440 |
| Q3 | 268,682,240 | 944,112,640 | 790,154,240 |
| Q2_0 | 179,287,040 | 854,717,440 | 700,759,040 |
| Q4_0 + 8 exact | 362,050,560 | 1,037,480,960 | 883,522,560 |
| Q4_0 + 32 exact | 373,969,920 | 1,049,400,320 | 895,441,920 |
| Q2_0 + 8 exact | 183,260,160 | 858,690,560 | 704,732,160 |
| Q2_0 + 32 exact | 195,179,520 | 870,609,920 | 716,651,520 |

The directory alone is **496,640 B**. An additional two-byte exact sidecar costs $2VS$, or 3,973,120 B for eight channels and **15,892,480 B** for 32. These totals keep the complete shadow and add the sidecar, with no credit for repacking holes. The 2-byte assumption requires exact representability of the prepared hot coefficients; a dequantized FP16 scale times an integer code can require extra significand bits. Verify the round trip, retain native codes and their scales, or price a wider representation. Include sidecar reads in $s$ and the actual alignment, indices and workspace in a device budget.

For f7/f15 verifier tiles of 8/16 positions, let $U_M=\bigcup_t S_t$ be the union of seed and survivor rows. Sharing both scans across the tile gives $s+m+(\#U_M/V)n$ bytes per vocabulary row **per tile**. Divide by $M$ for per-position traffic. Each constituent fits in the union, and $\#U_M\le\sum_t\#S_t$. Dense batched native weights also get one sweep in this comparison. The Q8_0 fixture's Q4_0 top-10 union grows from 0.404% per position to 211/4096 = 5.151% at $M=16$. At deployment row widths this changes the Q8_0 byte ratio from 1.8720× to 1.7192×. Q3 reaches 3756/4096, beyond its break-even cap. Seed and survivor gathers must actually reuse native transactions to realize the union law. [Tile byte law](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L282) · [Union bound](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L289)

For the Q6_K fixture's 206/4096 top-10 f15 union, the QFN-width byte ratio is 1.3569×. Applying that ratio to the entire measured 4.647 ms head, at identical bandwidth, with perfect tile reuse and zero incremental overhead, would give 3.425 ms for the head and 22.998 ms for the step (1.053×). Validating this estimate requires the union on a trained verifier tile and the bandwidth achieved by both passes.

## Qualification in Llaminar/llaminar

1. **Prepare the vocabulary shard at model load.** Use the shard's actual prepared Q8_0 or Q6_K decoder, global ID range, scales and bias configuration. Bind the packed shadow and outward metadata to those bytes, format, layout and hot set. Rebuild when any of them changes. Check residual squares row by row, including zero blocks, extremal codes, subnormal scales and radius overflow. A row with an unbounded certificate stays eligible for native replay.
2. **Attach the screen at the requested positions in LMHeadStage.** Consume exactly the post-FINAL_NORM activation routed to the projection. Honor last-position selection, activation offsets, all-position verifier layouts and optional bias. For each backend derive a finite enclosure for its actual dequantization, input packing, product, FMA or separate multiply/add, reduction and final cast. For a finite normal sequential dot, a conventional forward-error bound uses $\gamma_p\sum_j|w_jh_j|$, with $\gamma_p=pu/(1-pu)$, $pu<1$, and $p$ covering that path's rounding operations. Subnormals, FTZ, mixed precision and backend transforms require their own treatment. Unknown or nonfinite bounds take the native path. [Head stage and row ownership](qfn_moe_prefetch_sampling_and_serving.md#L125) · [Native arithmetic sensitivity](qfn_empirical_trained_qfn_mi50_audit.md#L688)
3. **Feed native results into ShardLocalArgmaxStage.** Replay each ambiguous row using the same native arithmetic, lane order and score representation used for exhaustive output. Verify score/ID tie order across shards, empty or fully ambiguous candidate lists, signed zeros, and the existing nonfinite-input behavior. For global top-$k$, exercise shard boundaries with equal scores. Qualify separately for greedy and for each requested $k$. [Shard-local precedent](qfn_empirical_trained_qfn_mi50_audit.md#L306)
4. **Measure the decision path end to end.** On the intended trained weights and prompts, compare all ordered IDs and returned IEEE words against exhaustive native execution. Record bound violations, each row's residual and center, per-token hot fractions, seed counts, union populations at 1/8/16, and actual DRAM bytes including gather overfetch and rereads. Time startup, shadow sweep, compaction, native replay and collective separately, then time the full step. Price the additional resident bank against available shard memory. A 98.8%-bandwidth native kernel sets a demanding baseline for a two-stage implementation.

**Full-vocabulary sampling has a different output contract.** At logits $(\log 2,0)$ the losing row is certified out for greedy. Removing it changes $Z$ from 3 to 2 and the winner's probability from $2/3$ to 1. The reverse KL is $\log(3/2)>0$ and the full-to-pruned KL is infinite because positive support was removed. Removing any finite-logit row lowers $Z$. Full-logit consumers require the omitted words; exact full-vocabulary sampling requires a separately certified partition or sampling procedure that still accounts for that support, such as an exact rejection sampler. [Partition and KL witness](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L295)

## Reproduce

Run from the repository root. The verification uses cached Mathlib and the Python standard library. It writes no experiment outputs.

```bash
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean
(cat MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean && echo '#lint only docBlame') |
  lake env lean --trust=0 -DwarningAsError=true --stdin -
grep -c '^theorem ' MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean
python3 -B -Werror qfn_startup_lmhead_shadow_screen_experiments.py
```
