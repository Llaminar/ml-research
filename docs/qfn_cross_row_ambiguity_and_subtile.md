# Track 56 · Cross-row ambiguity and sub-tile refinement

Keep the 32-row Q8 × K8 screen intact. Choose the FP32 schedule using the **ambiguous pool IDs** on each contiguous tile. Active-row refinement attains the minimum record count and the minimum score count simultaneously. Whether it wins time depends on mask construction, dispatch, and the device. The MI50 acceptance baseline is the captured **22.64 ms** 12-layer prefill indexer at 65,536 tokens. **90.56 ms** at 262,144 tokens is a fourfold projection. [MI50 audit, §§5–6](qfn_empirical_trained_qfn_mi50_audit.md) · [Track 53 baseline and staging geometry](qfn_recalibrated_tiled_gqa_obstruction.md)

## What the trained profile measures

The 17,704-token dump contains a late 16K query screened with four original query heads and per-pool INT8 keys, a score CDF summary for that row over 4,096 keys, and top-512 overlap over adjacent prefill queries. Those fields give the following calibration. The first column is a one-row incidence fraction. A Q8 × K8 tile needs its own masks. [Trained profile](../data/qfn_empirical_activation_profile.json) · [Activation extractor](../scripts/extract_qfn_activation_profile.py)

| Layer | Ambiguous / mean half-width | Top-512 overlap, lag 1 | Head-0 lag-1 cosine p50 | Q / K norm p50 | Four-head drift estimate | Cutoff / full score span |
|---|---|---|---|---|---|---|
| L3 | 7.96% / 0.18506 | 70.54% | 0.79456 | 11.0990 / 10.9182 | 27.4629 | 5.6127 / 10.8838 |
| L23 | 13.28% / 0.26162 | 63.39% | 0.76775 | 11.2547 / 11.3988 | 30.9129 | 6.4415 / 12.4692 |
| L43 | 13.11% / 0.26857 | 57.96% | 0.78692 | 11.2459 / 11.1555 | 28.9551 | 5.7029 / 12.2709 |

Even **identical** native top-512 IDs and 384 ambiguous IDs per row permit either 384 or all 4,096 ambiguous IDs across 32 rows. The suite constructs both cases with sound intervals and the same native membership. Winner overlap supplies no small-union certificate. [Track 53 counterexample](qfn_recalibrated_tiled_gqa_obstruction.md) · [Executable fixtures](../qfn_cross_row_ambiguity_experiments.py)

## Exact schedule counts

Let $I>0$ count distinct visible pool addresses across a tile. Mark a row's invisible IDs inactive. Write $A_r$ for its ambiguity mask, $B=32$, $U=\bigcup_r A_r$, $H=\sum_r|A_r|$, $u=|U|/I$, and $a=H/(BI)$. For contiguous groups of $b$ rows write $g=B/b$, $U_t=\bigcup_{j<b} A_{tb+j}$, and $S_b=\sum_t|U_t|$. A score evaluation comprises four head dots. Record counts below charge one cold 512-byte staging load per distinct address **per refinement group**. Actual HBM traffic also depends on cache reuse and transactions.

| Refinement schedule | FP32 record loads | Row/pool evaluations |
|---|---:|---:|
| Whole tile | $\lvert U\rvert$ | $B\lvert U\rvert$ |
| Dense groups of $b=1,2,4,8,16,32$ | $S_b$ | $b S_b$ |
| Active rows per pool | $\lvert U\rvert$ | $H=BIa$ |

Grouping gives $|U|\le S_b\le H$. Merging adjacent groups decreases or preserves loads and increases or preserves dense work. Splitting saves work exactly when $S_b<g|U|$, equivalently when the local unions differ. The extra staged bytes are exactly $512(S_b-|U|)$. Disjoint local unions attain the $g$-fold work reduction at zero extra bytes when the union is nonempty. The common screen still costs $136I$ bytes at aligned stride. At 16,384 pools the modeled AMD staging rounds fall from 171 to 46 aligned or 45 packed. The 3090 rounds fall from 256 to 69 or 68. This gives the 3.71–3.80× barrier ratio under Track 53's equal-barriers-per-round assumption. [Staging round counts](../MLResearch/QFNTiledIndexerFusionAndCoalescing.lean#L49)

For $m_p=\#\{r:p\in A_r\}$, summing $m_p$ over $U$ counts each required pair once. Any policy that evaluates every unresolved score needs at least $H$ evaluations and all $|U|$ records. Sparse saves arithmetic strictly if a dense group dispatches an inactive row, and saves reads strictly if some pool occurs in two local unions. Identical row masks tie dense work at every width. Disjoint group unions tie sparse reads. The partition at threshold $\tau$ splits both IDs and incidences exactly. High IDs have $m_p\ge\tau$, low IDs have $1\le m_p<\tau$. The low class consists precisely of singletons at $\tau=2$. In arithmetic cost units with score cost $c$, incremental metadata wins exactly when $O_{\rm meta}<c(b S_b-H)$. A latency comparison uses the two bottlenecks below.

The sharp support range for fixed row sizes $n_r$ is $\max_r n_r\le |U|\le\min(I,H)$. For any integer $z$ in this interval, deal $H$ consecutive IDs modulo $z$ to the rows in blocks of lengths $n_r$. No row repeats an ID and the blocks cover all $z$ IDs. Thus $u_{\max}(a,B)=\min(1,Ba)$. With only $H$ fixed the minimum is $\lceil H/B\rceil/I$ in fraction units, attained by balanced row sizes on nested supports. The one-row marginal alone permits a full 32-row union at all three trained rates if each row has that rate, up to count rounding.

## Coupling a row boundary to its anchor

For $s_r(p)=\mathrm{scale}\sum_{h<4}\max(0,\langle q_{r,h},k_p\rangle)$, ReLU contraction and Cauchy–Schwarz give $|s_r(p)-s_0(p)|\le\mathrm{scale}\,\|k_p\|_2\sum_h\|q_{r,h}-q_{0,h}\|_2$. If the per-pool shifts on the same bank are at most $\Delta_r$, the K-th largest score shifts by at most $\Delta_r$. Indeed, if the new cutoff exceeded the old one plus $\Delta_r$, at least K old scores would be strictly above their K-th score. Reversing the roles proves the other direction, including ties. The argument requires $1\le K\le I$. With changing causal visibility, either certify the cutoff shift separately or compare on a common visible bank and account for entering IDs.

For each row take K-th lower and upper endpoints $t_L,t_H$. An unresolved interval satisfies $hi_p\ge t_L$ and $lo_p\le t_H$. Let $w$ bound **native-score-to-endpoint distance** across the tile. Both endpoint order statistics are within $w$ of the native cutoff, hence $|s_r(p)-t_K(r)|\le 2w$. With $\Delta=\max_r\Delta_r$, transporting the score and its cutoff gives $R=2(w+\Delta)$. The union lies in the closed anchor band $[t_K(0)-R,t_K(0)+R]$. Consequently $u\le F_0(t_K(0)+R)-F_0((t_K(0)-R)^-)$ for the anchor's exact empirical CDF. The left limit retains ties on the lower edge. The JSON's few quantiles cannot reconstruct arbitrary band counts.

**Half-width counterexample.** For K=1 take intervals $[1.875,3.875]$ and $[0,2]$ and native scores $3.75,0.25$. Either ID can win, yet the second lies 3.5 below the cutoff with proxy half-width 1 and zero drift. For ordinary proxy-centered enclosures of maximum half-width $h$, $w=2h$ is always safe, giving $R=4h+2\Delta$. The factor four is sharp in the limit by letting two width-$2h$ intervals barely overlap and choosing opposite outer endpoints. The requested $2(h+\Delta)$ holds with the stronger native-centered radius hypothesis. A mean half-width cannot certify a maximum.

At equal norm $Q$, a cosine $c$ gives one-head displacement $Q\sqrt{2(1-c)}$. Substituting the reported medians and repeating head 0 four times gives **27.46–30.91** at scale $1/\sqrt{128}$. Each estimate already exceeds its entire observed score span, so that band admits every pool even with $w=0$. These are worst-direction **plug-in estimates**. The cosine covers head 0, and the norms are separate summaries. A certified per-tile bound needs its actual four displacements, key norms and native roundoff allowance. Direct counts can still find a small union.

## Tightening and dependence

For homogeneous independent hits across rows at each fixed ID, the **expected** union fraction is $f_b(a)=1-(1-a)^b$. A marginal change $a\mapsto a/\kappa$ gives $f_b(a)/\kappa\le f_b(a/\kappa)<f_b(a)$ for $0<a\le1$, $b>0$, $\kappa>1$. The **miss probability** multiplies by $[(1-a/\kappa)/(1-a)]^b$ for $a<1$. This amplification can move a schedule across a threshold even though union contraction is at most $\kappa$-fold. If joint miss probabilities before and after differ from the factorized values by at most $e_0,e_1$, the gain differs by at most $e_0+e_1$. Pairwise independence alone leaves a gap. Three fair bits $(X,Y,X\mathbin{\mathrm{xor}}Y)$ have union probability $3/4$ versus $7/8$ under joint independence. [Track 53 expectation theorem](../MLResearch/QFNTiledIndexerFusionAndCoalescing.lean#L145)

Each cell gives the old → new **lower bound in basis points** for $\kappa=2$. Adding one basis point gives the strict upper bound.

| Rounded one-row marginal | $b=4$ | $b=8$ | $b=16$ | $b=32$ |
|---|---:|---:|---:|---:|
| L3, 0.0796 | 2823 → 1499 | 4849 → 2774 | 7347 → 4778 | 9296 → 7273 |
| L23, 0.1328 | 4344 → 2402 | 6801 → 4228 | 8976 → 6669 | 9895 → 8890 |
| L43, 0.1311 | 4299 → 2375 | 6750 → 4186 | 8944 → 6620 | 9888 → 8857 |

At $b=32$ the independent aligned byte gate requires the new marginal below $1-(17/64)^{1/32}\approx0.040581$. Only halved L3 clears it. Joint 16-subset ReLU can halve an L2 support coefficient for orthogonal heads. Collinear heads can give equality. Halving a proxy width does not imply halving the ambiguous population, e.g. every interval around a common cutoff can still straddle it. Measure each classifier. [Track 50 joint support](qfn_recalibrated_screen_delta_union.md)

## Device gates and live measurement

Normalize time by the native 32-row score pass's memory time $M$. Let $\rho=C/M=64\,\mathrm{BW}/(1000\,\mathrm{TFLOP/s})$ for 32,768 native FLOPs and 512 bytes per pool. With ideal overlap **within** each sequential stage, fourfold packed-dot throughput, and candidate overhead $O$ in units of $M$, the score time is

$$T(x,y,O)=\max(17/64,\rho/4)+\max(x,\rho y)+O.$$

The reference is $D=\max(1,\rho)$. Put $R=D-\max(17/64,\rho/4)-O$. A strict modeled latency win requires **both** $x<R$ and $y<R/\rho$. The independent counters for saving both resources require $x<47/64$ and $y<3/4$. For whole dense use $(x,y)=(u,u)$, for sparse use $(u,a)$, and for width $b$ use $(S_b/I,S_b/(gI))$. If both resource savings and latency improvement are required, whole dense needs $u<\min(47/64,R,R/\rho)$ and $u<3/4$, while sparse needs $u<\min(47/64,R)$ and $a<\min(3/4,R/\rho)$.

Since $a\le u$ and $47/64<3/4$, the two **resource-only** feasible regions coincide for aligned records. The **time** regions can differ strictly. At $O=0$, MI50 admits sparse at $(u,a)=(0.8,0.12)$ while dense fails the 0.75 compute gate. Here sparse raises staged bytes, a trade a compute-limited device can accept. The local sums needed for sub-tiles cannot be recovered from $(u,a)$. Taking alternating singleton IDs versus clustering identical IDs into adjacent pairs gives identical $(u,a)=(1/4,1/8)$ on an eight-pool bank, yet $S_2$ is 32 versus 16.

| Device model | GB/s / TFLOP/s | Read ceiling $R$, $O=0$ | Work ceiling $R/\rho$ | Dense / sparse speedup at $(0.45,0.12)$ |
|---|---:|---:|---:|---:|
| MI50 gfx906 | 876.8 / 11.76 | 4384/1225 | 3/4 | 1.42857× / 2.70270× |
| 7900 XTX gfx1100 | 960 / 61.4 | 72209/98240 | 72209/98304 | 1.39772× / 1.39829× |
| RTX 3090 sm_86 | 873.8 / 37.3 | 52428/46625 | 3/4 | 1.42857× / 1.81771× |

The witness is realizable with 100 pools, 12 cyclic IDs per row drawn from a 45-ID union. Dense refinement is compute-limited on all three models. **7900 XTX** reaches the full HBM-limited sparse cost of $17/64+0.45=229/320$ in native memory-time units. Dense costs $351659/491200$, leaving only $9/30700$ units for extra sparse overhead. **MI50** remains compute-limited in sparse refinement. **3090** is compute-limited during the screen and memory-limited during sparse refinement. These are score-pass models. Selecting, launching, and the rest of the timed indexer stage have their own costs. [Device ceilings](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L902) · [Measured MI50 stage scope](qfn_empirical_trained_qfn_mi50_audit.md#L175)

1. For each contiguous 32-row CTA on a shared physical bank, form one 32-bit word per pool from the exact classifier and causal predicates. Log $I$, nonzero-word count, sum of popcounts, the $m=1,\ldots,32$ histogram, and $S_b$ for all six widths. A sub-tile read occurs for each nonzero $b$-bit field. Keep counts per tile, layer, context and screen variant. Aggregate counts with their denominators. Use separate runs for instrumented counts and acceptance timing.
2. Compare **Ship** (whole dense), each **Sub-Tile** width including rowwise, and **Sparse** (compact nonzero words, iterate set bits). Evaluate $T$ for each measured $(x,y)$ with its own overhead. For example, sparse beats dense width $b$ iff its **incremental** overhead is below $\max(x_b,\rho y_b)-\max(u,\rho a)$. Charge gathers, queue traffic, register pressure, rescans and any lost occupancy once. The 32-row staging geometry must survive the mask allocation.
3. Time viable candidates against the same native indexer, using matched prompts, layers, visibility, TP, chunk size and warm-up. **Ship** when whole dense gives the best repeatable strict stage win, **Sub-Tile** when a measured width wins, **Sparse** when the active-row dispatch wins. Require identical selected IDs with native ties, chronological downstream output words, and correct native rounding enclosures. **Reject** a candidate on parity failure or absence of a repeatable win, and retain the baseline when none qualify. MI50 must beat 22.64 ms at 64K on the audited workload. Use 90.56 ms only for 262K planning and capture the native 262K comparator before shipping. Capture matching native baselines on the XTX and 3090 as well.

## Verification

| Theorem family | Declarations |
|---|---|
| Record loads and dense work | [hbm_chain](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L49) · [dense_work](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L54) · [strict_split](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L60) · [disjoint_speedup](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L76) · [extra_bytes](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L83) |
| Sparse dispatch and multiplicities | [multiplicity_sum](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L107) · [sparse_pareto](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L119) · [sparse_minimal](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L129) · [metadata_crossover](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L139) · [multiplicity_partition](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L145) |
| Feasible support and equality cases | [feasible_union](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L178) · [layout_witness](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L409) · [identical_work](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L417) |
| Anchor scores and interval ranking | [score_lipschitz](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L202) · [kth_shift](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L229) · [interval_boundary](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L242) · [union_band](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L254) · [cdf_envelope](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L269) |
| Calibration and obstructions | [halfwidth_obstruction](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L289) · [drift_calibration](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L302) · [tightening_law](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L319) · [dependent_gain](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L338) · [calibrated_unions](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L351) |
| Dispatch and hardware gates | [resource_gates](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L358) · [staged_map](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L375) · [hardware_budgets](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L385) · [xtx_separation](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L393) · [other_ridges](../MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean#L400) |

**28 public theorems.** The module passed `lake env lean --trust=0 -DwarningAsError=true MLResearch/QFNCrossRowAmbiguityAndSubTileSchedule.lean` and the repository’s full Lean option set. `python3 -B -Werror qfn_cross_row_ambiguity_experiments.py` verifies 5,184 interval/rank cases, the exact rational independence table, and all four dispatch outcomes. On the seeded 32 × 192 four-head Q8 × K8 fixture, the per-head screen gives 70 union IDs and 1,161 incidences. Intersecting with joint bounds gives 54 and 716. Whole dense and active sparse each stage 54 records and execute 1,728 and 716 row/pool evaluations respectively. All seven schedules match native top-24 membership. These are CPU fixtures. A production decision still requires the GPU captures above. [Experiment suite](../qfn_cross_row_ambiguity_experiments.py)
