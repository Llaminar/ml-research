# Track 76 · Decode screening with a resident query

**FP32 queries remove one of the two indexer error terms at zero additional key bytes.** On the L3 fixture with four orthogonal heads, 775 of 4,096 pools were ambiguous with one-slice Q8. The count fell to 427 with FP32, 429 with two-slice Q8, and 230 with two-slice Q8 plus joint screening. Changing that last path to K6 raised the count to 861. The extra 631 refinements exceed the 256-pool byte break-even point. All 12 calibrated layer/correlation combinations failed this K6 test. The GPU evidence below comes from the existing QFN audit. The six new modes were tested in a deterministic CPU verifier. [Verification suite](../qfn_decode_zero_query_error_indexer_experiments.py)

## What the trained profile measures

Each row below describes the indexer, with four 128-dimensional post-RoPE query heads and one pooled key. The magnitude columns are medians over the extractor's vectors. The Q crest column is estimated from its two marginal medians as $\sqrt{128}\,Q_\infty/Q_2$. The profile stores the median of the *individual* K crests directly. L3 supplies the frequently quoted 2.85 and 2.64 peaks. The later layers have higher key crests. [Activation profile](../data/qfn_empirical_activation_profile.json) · [Magnitude definitions](../scripts/extract_qfn_activation_profile.py#L155)

| Layer | Q L2 | K L2 | Q max abs | K max abs | Q crest estimate | K crest p50 | FP32 × K8 ambiguous | Mean halfwidth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L3 | 11.09898 | 10.91821 | 2.849838 | 2.635831 | 2.905 | 2.733773 | 7.96% | 0.18506 |
| L23 | 11.254698 | 11.398773 | 2.883632 | 3.087635 | 2.899 | 3.064183 | 13.28% | 0.26162 |
| L43 | 11.245910 | 11.155491 | 3.056217 | 3.051780 | 3.075 | 3.095943 | 13.11% | 0.26857 |

| 16K score CDF | Min | p10 | p50 | 513th | 512th | p90 | 64th | p99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L3 | 0.2005 | 2.1693 | 3.7135 | 5.6121 | 5.6127 | 5.8987 | 8.1169 | 8.5509 | 11.0843 |
| L23 | 1.3760 | 3.0216 | 4.4421 | 6.4415 | 6.4415 | 6.6832 | 8.7051 | 9.0529 | 13.8452 |
| L43 | 0.0000 | 1.4849 | 3.5686 | 5.7026 | 5.7029 | 5.9434 | 7.8270 | 8.2746 | 12.2709 |

The stored single-row INT8 entry quantizes **only K**. Its center is $\langle q,\hat k\rangle$ and its per-head radius is the smaller of $\|q\|_2\|e_k\|_2$ and $s_k\|q\|_1/2$. It sums four bounded ReLUs and scales by $1/\sqrt{128}$. The last 16K row sees all 4,096 pools. The separate 128-row probe uses the same rule in Mode 1, both mixed-endpoint bilinear bounds plus the coordinate cap in Mode 2, and a maximum over subsets in Mode 3. The checked-in JSON contains the single-row entry. Its DefIn comparison uses `>=`. The later probe and this suite use strict cuts and defer ties. [Single-row computation](../scripts/extract_qfn_activation_profile.py#L312) · [Three probe modes](../scripts/extract_qfn_activation_profile.py#L350) · [Probe cuts](../scripts/extract_qfn_activation_profile.py#L419)

| Shipped two-sided screen, M=512 | 16K ambiguity | 32K ambiguity | 64K ambiguity | Measured 64K M=1 screen/refine indexer vs FP32 |
|---|---:|---:|---:|---:|
| MI50, BF16 outward bands | 16.82% | 10.11% | 5.90% | 85.57 vs 118.56 µs |
| RTX 3090 | 23.2% | 13.0% | 7.1% | 37.1 vs 71.7 µs |

The MI50 percentages use the audit's `qRho=0.85` rows. That telemetry parameter describes the workload and differs from the **intra-row head cosine** varied below. At 16K the RTX percentage divided by each layer's single-sided percentage gives 2.91, 1.75 and 1.77. Those observations motivate a paired experiment. The different row populations, native schedules and endpoint encodings prevent attribution of those ratios to Q quantization alone. Similar norms and crests motivate the matched-error model, while the score density around rank 512 determines how many IDs a narrower band resolves. [Dual-GPU timings](qfn_empirical_trained_qfn_mi50_audit.md#L245) · [Ambiguity telemetry](qfn_empirical_trained_qfn_mi50_audit.md#L270)

## What contracts when Q takes a second slice

For a nonzero peak, set $s_1=\max_i |q_i|/127$, round $q_i/s_1$ to the nearest integer, and form $e_1=q-s_1q_1$. Repeat on $e_1$, obtaining $s_2,q_2,e_2$. A zero input uses zero codes and zero scale. Both code vectors lie in the signed range $[-127,127]$, and $q=s_1q_1+s_2q_2+e_2$ exactly over the reals. The proofs use nearest rounding with ties upward. The half-step statements hold for either nearest tie rule. The experiment uses ties-to-even and rounds the stored scale upward to binary32. That final scale conversion can increase the mathematical step by one scale ULP. The simulated certificate uses the actual decoded residual. [Nearest code](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L37) · [Two-slice identity](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L59)

$$
s_2=\|e_1\|_\infty/127\le s_1/254,\qquad
|e_{2,i}|\le s_2/2\le s_1/508,\qquad
\|e_2\|_2\le\sqrt d\,s_1/508.
$$

The sharp 254× improvement compares two **worst-case coordinate budgets**. A half-step of the second quantizer attains the final budget when the first peak residual is $s_1/2$. A small residual can also round to zero and survive unchanged. For $s_1=1$, take one peak coordinate 127, one input $1/2$, and 126 inputs $1/1016$. All 126 small residuals survive. Their squared mass already exceeds $\|e_1\|_2^2/127^2$. A sufficient condition for the measured norm ratio to be at most $1/127$ is residual crest $\sqrt d\,\|e_1\|_\infty/\|e_1\|_2\le2$. The experiment measures this ratio directly. [Peak contraction](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L74) · [L2 budget](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L90) · [Crest condition](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L149) · [Sharpness and counterexample](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L275)

Write $u=s_1q_1+s_2q_2$ and $v=s_k k_q$. Linearity gives
$\langle q,k\rangle-\langle u,v\rangle=\langle q,k-v\rangle+\langle q-u,v\rangle$.
The real proxy is $s_k(s_1d_1+s_2d_2)$ for signed integer dots $d_j=\langle q_j,k_q\rangle$. Each partial dot has magnitude at most $128\cdot127^2=2{,}064{,}512<2^{24}<2^{31}$. A signed int32 accumulator and its single binary32 conversion preserve every such integer exactly. [Bilinear radius](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L108) · [Both accumulators](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L117) · [Integer-dot scaling](../MLResearch/QFNPerPoolExactScreenAndJointReLU.lean#L61)

Let $A=\|q\|\|k-v\|$ and $B=\|e_1\|\|v\|$. For $A=B>0$, FP32 Q gives $A/(A+B)=1/2$. If $\|e_2\|\le\|e_1\|/127$, two slices give at most $(1+1/127)/2=64/127$ of the original bilinear radius. Both statements refer to a single head before the coordinate minimum, ReLU and ranking. Only FP32 has identically zero *query quantization* error. [Matched halfwidth](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L140) · [Two-slice fraction](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L144)

## Joint four-head ReLU and binary32 refinement

The sum of positive dots equals the maximum of the 16 subset sums, including zero for the empty subset. For each subset $S$, let $x_S=\sum_{h\in S}q_h$, $y_S=\sum_{h\in S}u_h$, $c_S=\langle y_S,v\rangle$. The shared key residual gives
$r_S=\|x_S\|\|k-v\|+\|x_S-y_S\|\|v\|$. Maximize $c_S-r_S$ and $c_S+r_S$ **separately** to enclose the score, then apply the positive score scale. The suite also intersects the mixed-endpoint and coordinate certificates used by the extractor. It obtains $\|k\|\le\|v\|+\|k-v\|$ from the packed record so screening never needs a raw key. [Joint enclosure](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L155) · [Extractor subset supports](../scripts/extract_qfn_activation_profile.py#L395)

For equal head norms $n$ and pairwise cosine $\rho$, the full-mask sum has norm $n\sqrt{4+12\rho}$ from the four diagonal and twelve off-diagonal Gram terms. Positive semidefiniteness requires $-1/3\le\rho\le1$ for nonzero heads. At $\rho=0$, the independent coefficient $4n$ falls to $2n$. Combined with elimination of a matched query term, the full-mask radius falls from $8n\|e_k\|$ to $2n\|e_k\|$. At $\rho=1$, even the complete ReLU envelopes coincide. At $-1/3$, the **full-mask** key term cancels and other masks can still control either endpoint. For a subset of size $j$, the squared coefficient is $n^2[j+j(j-1)\rho]$. Actual maximizing subsets explain why a 4× full-mask result need not produce a 4× mean halfwidth or ambiguity reduction. [Gram law](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L171) · [Endpoints](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L188) · [Combined gain](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L194) · [Correlated obstruction](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L257)

**Rounding witness.** With $s_k=s_1=1$, $s_2=2^{-25}$ and integer dots $(+1,-1)$, the exact proxy is $33554431/33554432$. Both quantization residuals can be zero. The subtraction lands midway between `0x3f7fffff` and `0x3f800000`. Nearest-even returns the latter, exactly one half-spacing above the real center. A zero-radius interval centered on the rounded value misses the exact dot. The suite constructs actual 128D codes and checks both outward endpoints. In the normal finite regime, with $u=2^{-24}$ and $\gamma_j=ju/(1-ju)$, depth-two slice combination costs at most $\gamma_2(|s_1d_1|+|s_2d_2|)$. Factoring out the common key scale adds a third rounding stage. Widen separately for the native reference schedule. [Combine guard](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L285) · [Nearest-even witness](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L301) · [Outward comparison](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L307)

Let $t_L,t_H$ be the 512th largest widened lower and upper endpoints. Drop when $H_i<t_L$ and grant membership when $L_i>t_H$. Recompute native words for the definite-ins and unresolved IDs, fill the remaining slots using native score descending then pool ID ascending, and publish in the consumer's required order. Equality stays in refinement. This gives identical selected IDs and payloads for the **same native scorer**. In the suite that scorer rounds each of 128 products to binary32, uses seven adjacent-pair reduction levels, two head-sum levels and one scale. Its guard uses $\gamma_{11}$ and an upper bound on absolute product mass. The compiled GPU's depth and contraction order must be used for GPU word parity. [Strict cuts](../MLResearch/QFNPerPoolExactScreenAndJointReLU.lean#L288) · [ID and word recovery](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L126) · [GPU depth-14 guard](../MLResearch/QFNPerPoolExactScreenAndJointReLU.lean#L268)

## Paired six-mode experiment

Each layer supplies its own Q and K L2 medians, Q peak, K crest and nine 16K score knots including ranks 512 and 513. Four fixed-seed queries per layer span $\rho=0,0.3,0.7,1$. An orthogonal sign basis gives the prescribed cosine and Q marginal magnitudes. For each pool, the generator solves the positive-part score along a direction with positive subset slopes. Opposite perturbations in equal-query coordinate pairs set K length without changing the true dots. A query-null coordinate fixes K peak. K peaks agree with recorded medians within 0.3%. The native score knots agree within $3\times10^{-6}$. A permutation assigns ranks to pool IDs. Within each row all six screens use identical keys, query and native reference. Across correlation settings the generator refits the keys to keep the CDF fixed. This construction tests sensitivity at a controlled score density. The JSON contains summaries and cannot specify the live joint distribution of heads, keys and quantization errors. [Fixture and verifier](../qfn_decode_zero_query_error_indexer_experiments.py)

The suite checked all 294,912 enclosures and compared all 36,864 ordered winner ID/word pairs. It found zero violations, zero differing IDs and zero differing score words. Measured second-to-first residual norm ratios spanned 0.003262 to 0.004374. In the tables, **1Q** and **2Q** denote one and two Q8 slices. **J** uses the joint envelope. FP and unmarked integer modes use independent head bounds.

### Ambiguous share of 4,096 pools

Percentages are rounded to two decimals. The last column gives the exact extra joint K6 count against joint K8. Strict savings require fewer than 256 extra pools.

| Layer | Head cosine | 1Q/K8 | FP/K8 | 2Q/K8 | 2Q/K8 J | FP/K6 | 2Q/K6 J | Extra joint K6 pools |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L3 | 0.0 | 18.92% | 10.42% | 10.47% | 5.62% | 36.89% | 21.02% | 631 |
| L3 | 0.3 | 20.75% | 10.82% | 10.82% | 8.20% | 38.45% | 28.47% | 830 |
| L3 | 0.7 | 23.63% | 12.45% | 12.48% | 11.13% | 44.24% | 39.87% | 1177 |
| L3 | 1.0 | 25.24% | 13.43% | 13.45% | 13.45% | 51.46% | 51.49% | 1558 |
| L23 | 0.0 | 20.92% | 12.35% | 12.38% | 6.86% | 45.04% | 24.15% | 708 |
| L23 | 0.3 | 22.49% | 12.50% | 12.60% | 9.40% | 45.26% | 33.81% | 1000 |
| L23 | 0.7 | 26.15% | 14.33% | 14.40% | 12.87% | 53.54% | 47.22% | 1407 |
| L23 | 1.0 | 27.00% | 15.21% | 15.33% | 15.33% | 62.28% | 62.38% | 1927 |
| L43 | 0.0 | 21.92% | 11.69% | 11.69% | 6.57% | 40.75% | 21.70% | 620 |
| L43 | 0.3 | 21.85% | 11.87% | 11.89% | 8.94% | 41.80% | 31.84% | 938 |
| L43 | 0.7 | 25.02% | 13.26% | 13.28% | 11.84% | 47.05% | 43.04% | 1278 |
| L43 | 1.0 | 27.95% | 14.48% | 14.50% | 14.50% | 54.98% | 55.00% | 1659 |

### Mean band halfwidth in scaled score units

Each entry averages $(H_i-L_i)/2$ after outward widening. The verifier prints the exact dyadic mean, the integer ambiguity count, and the percentage-point change from one-slice K8 for every cell.

| Layer | Head cosine | 1Q/K8 | FP/K8 | 2Q/K8 | 2Q/K8 J | FP/K6 | 2Q/K6 J |
|---|---:|---:|---:|---:|---:|---:|---:|
| L3 | 0.0 | 0.325987 | 0.165281 | 0.165972 | 0.096778 | 0.672399 | 0.394836 |
| L3 | 0.3 | 0.353298 | 0.169378 | 0.170047 | 0.127595 | 0.689702 | 0.519673 |
| L3 | 0.7 | 0.415074 | 0.198998 | 0.199783 | 0.178269 | 0.808474 | 0.723602 |
| L3 | 1.0 | 0.507983 | 0.257611 | 0.258688 | 0.258688 | 1.045775 | 1.046829 |
| L23 | 0.0 | 0.387808 | 0.211483 | 0.212162 | 0.118615 | 0.860639 | 0.483977 |
| L23 | 0.3 | 0.417475 | 0.216679 | 0.217388 | 0.160546 | 0.882989 | 0.654081 |
| L23 | 0.7 | 0.490582 | 0.254387 | 0.255220 | 0.226788 | 1.033698 | 0.921440 |
| L23 | 1.0 | 0.561170 | 0.305688 | 0.306670 | 0.306670 | 1.253611 | 1.254592 |
| L43 | 0.0 | 0.379195 | 0.188535 | 0.189214 | 0.110156 | 0.764452 | 0.448276 |
| L43 | 0.3 | 0.381864 | 0.190933 | 0.191609 | 0.145053 | 0.772806 | 0.587977 |
| L43 | 0.7 | 0.447748 | 0.223442 | 0.224234 | 0.200705 | 0.906103 | 0.813199 |
| L43 | 1.0 | 0.603530 | 0.300518 | 0.301598 | 0.301598 | 1.210897 | 1.211943 |

### K6 byte verdict

With a 512-byte marginal native key fetch and a per-pool ambiguity fraction $a$, the accounting is $B_6=104+512a_6$ versus $B_8=136+512a_8$. The crossover is strict at $a_6-a_8<1/16$. Saving 32 bytes and spending exactly 32 extra bytes ties. For the FP-to-FP comparison, the excess ranged from **26.46484375 to 47.0703125 percentage points**. For joint two-slice against joint two-slice it ranged from **15.13671875 to 47.0458984375 points**. Even at zero head cosine the joint excess was 631, 708 and 620 pools respectively. K6 failed every like-for-like comparison. Audit §7.7 previously reported +13.9–21.7 points at 16K and +8.9–10.5 at 64K for a separate oracle closed-loop lag-1 DPCM INT6 model. This experiment encodes direct symmetric K6. [Byte equivalence](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L244) · [Track 51 audit](qfn_empirical_trained_qfn_mi50_audit.md#L449)

The half-step at a common peak $P$ grows from $P/254$ to $P/62$, a factor of $127/31=4.09677\ldots$. Even eliminating an exactly matched query term leaves the K6 half-step budget $127/62=2.04839\ldots$ times the two-sided K8 budget. A key exactly representable at K6 can have zero measured K6 residual even when its half-step budget is large. Orthogonal heads help both key formats when both receive the joint envelope. A different distribution can pass the byte test if sufficiently little score mass sits near the cutoff. Warm L2, mandatory reads for definite-in score words, row-union reuse, K6 unpack cost and occupancy change the actual time comparison. In a byte model charging all surviving reads, replace $a$ by the fraction actually reread. [Key-step law](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L248) · [Measured MI50 cache effects](qfn_empirical_trained_qfn_mi50_audit.md#L290)

## Decode and prefill dispatch

Four heads × 128 MACs × two operations/MAC give 1,024 operations per pool and row. Assume a 136-byte K8 record read once for $M$ resident queries. For FP32 or one integer slice the dot intensity is $128M/17$. Two slices issue $256M/17$ integer operations per byte. The prepared FP32 Q footprint is $2M$ KiB. Two packed byte slices occupy $M$ KiB plus their row scales. Retaining the original query for refinement also needs residency. Under these assumptions the incremental **screen key storage and key traffic are both 0 B**. Total traffic also depends on query staging, writes, spills, cache-line efficiency and exact refinement. [One-slice intensity](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L206) · [Two-slice intensity and row footprint](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L209)

| Peak model input | Bandwidth (TB/s) | FP32 ridge (FLOP/B) | INT8 ridge (ops/B) | Last FP32 row | Last two-slice row | Last one-slice integer row |
|---|---:|---:|---:|---:|---:|---:|
| MI50, 13.4 TFLOP/s and 53.6 TOPS dot4 | 1.000 | 13.4 | 53.6 | 1 | 3 | 7 |
| RTX 3090, 35.6 TFLOP/s and assumed 71 TOPS DP4A | 0.936 | 38.0342 | 75.8547 | 5 | 5 | 10 |
| RTX 3090, same FP32 and assumed 142 TOPS IMMA | 0.936 | 38.0342 | 151.7094 | 5 | 10 | 20 |

For MI50, $128/17<13.4<256/17$ and $768/17<53.6<1024/17$. For RTX FP32, $640/17=37.647\ldots <38<768/17$. Using **71 and 142 directly as ops/B** yields conservative RTX two-slice limits of **4 and 9**. Using those numbers as TOPS and dividing by 0.936 TB/s gives **5 and 10**. Counting both integer dots rules out two-slice bandwidth-side coverage through MI50 M=8 or RTX M=16 under either convention. [MI50 boundaries](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L228) · [RTX FP32](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L233) · [Both RTX INT8 conventions](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L238)

The dispatch matrix chooses FP32 when it fits, then two slices when they fit, then one slice. **B** and **C** describe the bandwidth and compute sides of the ideal dot roofline, using peak throughput divided by bandwidth. The two RTX columns show what the dispatch can use when each instruction family is available. At small $M$, IMMA tile fill, conversion and launch overhead may change the timing order.

| M | FP32 or 1Q ops/B | 2Q ops/B | MI50 | RTX 3090 DP4A | RTX 3090 IMMA |
|---:|---:|---:|---|---|---|
| 1 | 128/17 | 256/17 | FP32 B | FP32 B | FP32 B |
| 2 | 256/17 | 512/17 | 2Q dot4 B | FP32 B | FP32 B |
| 4 | 512/17 | 1024/17 | 1Q dot4 B | FP32 B | FP32 B |
| 8 | 1024/17 | 2048/17 | 1Q dot4 C | 1Q DP4A B | 2Q IMMA B |
| 16 | 2048/17 | 4096/17 | 1Q dot4 C | 1Q DP4A C | 1Q IMMA B |
| 32 | 4096/17 | 8192/17 | 1Q dot4 C | 1Q DP4A C | 1Q IMMA C |
| 512 | 65536/17 | 131072/17 | 1Q dot4 C | 1Q DP4A C | 1Q IMMA C |

At M=512 the intensities are 3,855.06 and 7,710.12 ops/B. All stipulated ridges are far below these values. When a tiled prefill kernel rereads a record between row tiles, the per-read reuse count replaces global $M$ in the intensity calculation. The matrix gives candidate formats for benchmarking. Measured latency and an end-to-end optimum also depend on conversion, histograms, the 16 maxima, on-chip capacity and the number of refined keys. [Prefill inequalities](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L316) · [One-slice boundaries](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L322)

## Integration in Llaminar/llaminar

1. **Record producer.** Keep the audited `QwenSparsePoolQ8Record` layout and the `emitPoolQ8Record` producer in `QwenSparseGPU.cuh`. Read 128 signed key bytes, the FP32 scale and `residual_l2_hi`. Bind the residual to the same reconstruction used by the proxy. The verifier exercises 136-byte K8 and 104-byte K6 wire round trips. For K6, 128 signed six-bit codes occupy 96 bytes before the two scalars. The results above support keeping K8 as the decode candidate. [Producer and shipped metadata](qfn_empirical_trained_qfn_mi50_audit.md#L625)
2. **Prepare each visible query row.** Stage the true FP32 query for the FP path and winner scoring. For the integer screen, also form two per-head scales, two signed-byte code rows and outward residual norms. Precompute the 16 outward FP32 values $\|x_S\|_2$ once per row in LDS/shared memory or registers. That key-error table costs **64 bytes per query** including the empty mask. For two slices, bound the residual term by summing resident per-head residual norms over the mask, or compute tighter subset residual norms. The suite uses the tighter subset norm, subset L1 and proxy norm. Caching those optional arrays costs additional **query-local** space. The 64-byte figure covers the true-query subset norm table. [Joint bound](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L155)
3. **ROCmQwenSparseScreening.cuh.** Specialize the existing screen at decode dispatch. Load each swizzled key tile once. For FP32, widen signed bytes, dot with true Q, and apply the common key scale. For two slices, feed the same packed key lanes into two signed `v_dot4` chains per head. Promote their exact int32 results once, combine with the two query scales, then multiply by the key scale. Carry a bound for the FP32 center. Derive the reconstructed key norm from the codes during this load when the residual query term needs it. Reuse the rowwise histogram and native refine path. Measure VGPR count and occupancy with Q, codes and subset norms live together. The MI50 audit found a substantial scatter/materialization penalty and hot raw keys for the rowwise path. [ROCm schedule and cache comparison](qfn_empirical_trained_qfn_mi50_audit.md#L287) · [Screen staging measurements](qfn_empirical_trained_qfn_mi50_audit.md#L509)
4. **CUDAQwenSparseAttention.cu.** At the CUDA scorer/selection dispatch, select the query format per resident row tile. Reuse signed `__dp4a` key loads or supply the same key fragments to both IMMA accumulators. Use warp-shared head centers and the query norm table to take the two subset maxima. Preserve causal pool visibility and the stable ID tie rule. Quantize lower histogram endpoints downward and uppers upward **after** adding center and native guards. Feed strict cuts to the existing select/refine machinery. Stage timing should include the FP32 query conversion, both histogram passes where applicable, and native winner payload writes. [CUDA resolver and launch references](qfn_qsa_llaminar_implementation_plan.md#L155) · [GPU rounding schedule](qfn_qsa_llaminar_implementation_plan.md#L190)
5. **Native comparison.** Use the exact deployed reduction and contraction order for the raw-key reread. A normal-only relative-error proof requires a separate absolute allowance or native fallback for subnormals, FTZ, overflow and nonfinite inputs. Validate zero word differences at tied cutoffs, cancellation, and causal tails on each backend. Compare cold/warm record traffic, spills, active waves, ambiguous pairs and full decode latency at M=1/2/4/8/16. The isolated roofline gives a reason to measure the FP32 and two-slice paths. The audit's GPU timings describe earlier kernels. [Reference enclosure](../MLResearch/QFNDecodeZeroQueryErrorIndexer.lean#L307) · [Dual-GPU baseline](qfn_empirical_trained_qfn_mi50_audit.md#L245)

## Reproduction

The module has 28 public theorems, seven per section. Run from the repository root with the pinned Lean environment and Python 3.10 or later.

```sh
export PATH="$HOME/.elan/bin:$PATH"
grep -c '^theorem ' MLResearch/QFNDecodeZeroQueryErrorIndexer.lean
lake env lean --trust=0 -DwarningAsError=true MLResearch/QFNDecodeZeroQueryErrorIndexer.lean
{ cat MLResearch/QFNDecodeZeroQueryErrorIndexer.lean
  printf '\n#lint only docBlame\n#lint only docBlameThm\n'
} | lake env lean --trust=0 -DwarningAsError=true --stdin -
python3 -B -Werror qfn_decode_zero_query_error_indexer_experiments.py
```
