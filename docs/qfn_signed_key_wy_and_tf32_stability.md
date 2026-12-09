# Track 68 · Signed-key chunk-WY conditioning and CUDA precision

Across 29,376 full 64-token head-chunks, the largest observed inverse norm was **9.05971** and the largest condition number was **260.662**. Both occurred in the prompt595 slow-head group. The held-out group reached 7.67001 and 232.172. Thus 9.06 and 260.7 are outward-rounded ceilings for the pooled sample. A fast-head label also leaves room for substantial truncation error. On held-out fast heads the median four-term error was 0.000773246 and the maximum was 10.5835. [Batch 20 validation data](qfn_batch20_outofsample_validation.json) · [Deployment audit §10.5–10.6](qfn_empirical_trained_qfn_mi50_audit.md#L909)

## Capture and units

The archive uses schema `qfn.batch20_oos_validation.v1`, Llaminar revision `3a7754d22`, 1,728 heads, 595 prompt tokens and 554 held-out prefill tokens. One observation is one head in one chunk. The two widths partition the same prompts differently. The following rows use `full_C_chunks_by_head_regime` under `track65_live_wy_head_stability_and_track62_qsa_wo_stretch`. Tail chunks are excluded. The suite checks the separately published partitions by chunk median and with partial tails included. It reconciles counts, event frequencies, extrema and pooled moments against the regime summaries and checks the ordering of every published quantile. The archive supplies summary distributions. Individual key tensors and per-chunk matrices would be needed to replay the captures. [Validation JSON](qfn_batch20_outofsample_validation.json) · [Verification suite](../qfn_signed_key_wy_tf32_experiments.py)

Write $A=I+L$, $N=A^{-1}$, and $\kappa=\|A\|_\infty\|N\|_\infty$. Matrix norms below use the maximum absolute row sum. Maxima in different columns can come from different chunks.

| Capture | C | Full head-chunks | Max ‖L‖∞ | Median / max ‖N‖∞ | Median / max κ | Max FP32 block rel∞ |
|---|---:|---:|---:|---:|---:|---:|
| prompt595 | 64 | 15,552 | 56.9589 | 2.61883 / 9.05971 | 12.9073 / 260.662 | 2.30781e-5 |
| held-out | 64 | 13,824 | 57.3878 | 2.72105 / 7.67001 | 13.6409 / 232.172 | 2.15718e-5 |
| prompt595 | 16 | 63,936 | 14.1989 | 1.89364 / 4.64098 | 4.66370 / 49.9238 | 5.37501e-6 |
| held-out | 16 | 58,752 | 14.4716 | 1.91134 / 4.68259 | 4.61036 / 44.6631 | 5.11920e-6 |

The C=64 inverse peaks exceed 2 by factors of 4.53 and 3.84. The condition peaks exceed 128 by factors of 2.04 and 1.81. Both slow-head groups exceeded the 52.507442 high-decay, high-write stress case. At C=16 both captures also exceeded the coherent endpoint $2C=32$. The full-chunk minimum κ is 1.0 in all four rows. The often quoted 1.2 describes a representative fast case. [Track 65 model and stress cases](qfn_regime_stratified_gdn_and_stationarity.md#L130) · [Validation JSON](qfn_batch20_outofsample_validation.json)

The C=64 medians of the **per-chunk mean absolute cosine** are 0.396045 and 0.353872. The means of those summaries are 0.448876 and 0.412435. Likewise, 0.925052 and 0.928667 are **medians of chunk maxima**. The absolute maxima in the file are 0.999653 and 1.0. The audit records signed keys. The absolute-cosine summaries alone cannot identify the sign pattern of the worst chunk. [Validation JSON](qfn_batch20_outofsample_validation.json) · [Audit account of signed keys](qfn_empirical_trained_qfn_mi50_audit.md#L911)

## A. How sign changes the inverse

Forward substitution gives $N_{ii}=1$, $N_{ij}=0$ above the diagonal and $N_{ij}=-\sum_{k=j}^{i-1}L_{ik}N_{kj}$ below it. For constant strict-lower coefficient $a$, the first subdiagonal is $-a$. Each successive lag multiplies this entry by $1-a$. The formula $-a(1-a)^{i-1-j}$ includes the endpoint $a=1$. [Forward substitution](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L46) · [Closed form](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L72) · [Finite-section inverse](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L209)

For $0\le a\le1$, row $i$ has absolute sum $2-(1-a)^i\le2$. Also $\|A\|_\infty=1+(C-1)a$, giving $\kappa\le2C$. Track 65's coherent decaying example has its own lag factor and meets these caps. Its small-norm theorem continues to apply wherever the input cap holds. Extending the coherent example to all live heads is the step the captures disprove. [Inverse cap](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L114) · [System norm](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L155) · [Condition bound](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L169) · [Track 65 finite envelope](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L405)

For $a=-\alpha$, $\alpha>0$, every path contribution has the same sign. The off-diagonal entries become $\alpha(1+\alpha)^{i-1-j}$, and the last row attains $\|N\|_\infty=(1+\alpha)^{C-1}$. Three rows at $\alpha=1$ give 4. At $C=64,\alpha=0.1$, the inverse norm is 405.2651 and κ is 2,958.435. This signed triangular stress test isolates the algebra. A Gram matrix with constant off-diagonal cosine $-\alpha$ on 64 unit keys must satisfy $0\le\|\sum_i k_i\|_2^2=64(1-63\alpha)$. Thus the uniform 0.1 witness cannot represent those keys. The empirical ceilings come from the captures, and the floating-point experiment below uses actual Gram matrices of unit vectors. [Negative inverse norm](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L124) · [64-row witness](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L181)

## B. Comparison and the shipped block solve

Taking absolute values in the recurrence and inducting on the destination row gives $|N_{ij}|\le[(I-|L|)^{-1}]_{ij}$ for every finite strict lower real matrix. Negative entries throughout attain equality. This provides a computable per-chunk certificate using a second triangular solve. It can be conservative when signed paths cancel. [Entrywise comparison](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L227)

There are two useful product bounds. With $r_j=\max_{i>j}|L_{ij}|$ the bound is $\prod_{j=0}^{C-2}(1+r_j)$. It is **sharp for every vector of column caps**. Choose $L_{ij}=-r_j$ below the diagonal. Solving on ones gives the prefix products as the row sums. Alternatively take $s_i=\sum_{j<i}|L_{ij}|$. The new inverse row sum is at most one plus $s_i$ times the largest earlier inverse row sum. Iteration gives $\|N\|_\infty\le\prod_{i=1}^{C-1}(1+s_i)$. Replacing each $s_i$ with its own row's largest entry would be invalid. A three-row triangle with last row $(-1,-1,0)$ and zeros elsewhere has product 2 by that rule and inverse norm 3. [Sharp column product](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L296) · [Row-sum product](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L326)

If the diagonal tiles have inverses $X=A_0^{-1}$ and $Y=D^{-1}$, the lower-left tile of the inverse is $-YBX$, in that order. Both block products equal the identity. Four 16-row solves supply the leaves, two merges produce 32-row tiles, and one merge produces the 64-row inverse. For a computed inverse $\widehat N$, the residual identity $\widehat N-N=N(A\widehat N-I)$ gives $\|\widehat N-N\|_\infty/\|N\|_\infty\le\|A\widehat N-I\|_\infty$. This separates algebraic correctness from the effects of rounding in a particular kernel. [Block identity](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L362) · [16 → 32 → 64 composition](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L370) · [Residual certificate](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L379)

The shipped MI50 `phase6a1WYInvAndMat` in-LDS schedule measured **0.668 ms** over 4,320 inversions at TP4 PF595 (about 0.3% of prefill) and **16.688 ms** over 110,592 at PF16K. The JSON's `mi50_gpu1_measured.wy_tri_inv_64_in_lds_36L_ms` gives these combined timings. The largest captured block-relative error, 2.30781e-5, rounds to the audit's 2.3e-5. A literal upper bound for the reported samples is **2.31e-5**. These are separate accuracy and timing populations. [Deployment audit](qfn_empirical_trained_qfn_mi50_audit.md#L914) · [Validation JSON](qfn_batch20_outofsample_validation.json)

## C. Four terms on fast heads

The fast stratum uses the head's median $\lambda<0.5$ for that prompt. $E_4$ denotes the absolute infinity-norm truncation error for the polynomial through degree three. The archive calls it `neumann4_err_inf`.

| Capture | C | Fast head-chunks | Chunks with ‖L‖∞ ≥ 1 | Fraction | Fast max ‖L‖∞ | Fast median / max E₄ |
|---|---:|---:|---:|---:|---:|---:|
| prompt595 | 64 | 2,394 | 280 | 11.6959% | 3.75853 | 0.000418561 / 7.16582 |
| held-out | 64 | 1,912 | 302 | 15.7950% | 3.40931 | 0.000773246 / 10.5835 |
| prompt595 | 16 | 9,842 | 598 | 6.0760% | 3.75845 | 0.0000541902 / 5.59223 |
| held-out | 16 | 8,126 | 569 | 7.00222% | 3.18830 | 0.0000868978 / 6.23533 |

The largest fast-head norm and the largest fast-head four-term error occur on different prompts. Across all heads, the C=64 error maxima rise to 27,345.3 and 28,005.1. A fast median provides insufficient information to select a four-term solve. [Validation JSON](qfn_batch20_outofsample_validation.json)

With $P=-L$ and $S_k=\sum_{m=0}^{k-1}P^m$, the exact error is $N-S_k=P^kN$. Triangularity gives $P^C=0$ and exact termination by term $C$. If $\rho=\|L\|_\infty<1$, then $\|N-S_k\|_\infty\le\rho^k/(1-\rho)$. Above that regime, growth depends on the paths available to successive powers. For $P\ge0$, suppose each row at positive depth receives at least $\rho$ total weight from the preceding depth. A row of depth at least $k$ gives $\|N-S_k\|_\infty\ge\rho^k$ for $k<C$. The proof tests the tail on ones and counts the weight surviving each of the first $k$ steps. [Remainder](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L392) · [Finite termination](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L417) · [Sustained burst](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L426)

Three exact 64-row examples have the same $\rho=3.76$. Four incoming edges of weight 0.94 in the last row have no path of length two, giving zero error. A constant negative triangle with $\alpha=3.76/63$ gives error **18.395669**. Its final Neumann row sum through degree three is $\sum_{m=0}^3\binom{63}{m}\alpha^m=20.158740$, versus an exact inverse row sum of 38.554409. Finally, four successive transitions between groups of four, each destination receiving four weights of 0.94, attain **$3.76^4=199.871734$**. These examples explain why a single row-sum statistic supplies neither a universal lower bound nor an indication of divergence. [Isolated burst](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L495) · [Path count](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L513) · [Four-term bound](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L549) · [64-row witness](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L570)

## D. Precision and the router budget

Write the perturbed solve as $(A+\Delta L)(u+\Delta u)=v+\Delta v$, with $Au=v$ and $u\ne0$. Define $\epsilon_L=\|\Delta L\|_\infty/\|A\|_\infty$ and $\epsilon_v=\|\Delta v\|_\infty/\|v\|_\infty$. Subtraction gives $\Delta u=N[\Delta v-\Delta L(u+\Delta u)]$. If $\|N\|_\infty\|\Delta L\|_\infty=\kappa\epsilon_L<1$, isolating the $\Delta u$ term gives

$$
\frac{\|\Delta u\|_\infty}{\|u\|_\infty}
\le \frac{\kappa(\epsilon_L+\epsilon_v)}{1-\kappa\epsilon_L}.
$$

Round-to-nearest unit roundoffs are $2^{-11}$ for TF32 inputs with ten fraction bits and $2^{-24}$ for FP32, a ratio of 8,192. Effective matrix and right-hand-side perturbations depend on the products, accumulations and cancellation used to form the WY system. They can be measured as in the suite. [System subtraction](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L582) · [Relative perturbation theorem](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L590) · [Roundoff ratio](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L629)

On SM86 the shipped CUDA C=64 WY path recorded **1.10e-3 median / 8.17e-3 maximum** held-out relative L2 error over 1,728 heads. The FP32 WY **2.9–4.0e-7** reference range comes from the audit prose. The JSON has the two TF32 scalars and separate FP32 **block inverse** infinity-norm errors. Its FP32 block values and the CUDA readout values measure different outputs. [CUDA and ROCm audit](qfn_empirical_trained_qfn_mi50_audit.md#L914) · [CUDA silicon summary](qfn_batch20_outofsample_validation.json)

The `GATED_RMS_NORM` measurements give relative directional gains of 1.0878 for FP16 and 2.0396 for Q8_0 (medians of layer medians). For the 247-head, six-layer exact-d₀ SVD replay, the linear median is 1.7752 and p90 is 5.9675. Layer L00's Q8_0 p90 reaches 16.4725. The held-out prefill router summary gives $c_{48}=203.719$ for the small-perturbation slope. These gains concern specific directions and populations. To certify a flip rate one would also need compatible error metrics, a gain bound covering the actual WY perturbation, and a valid router response bound over that range. In particular, relative L2 output errors and relative infinity-norm solve errors cannot be exchanged without a norm conversion. [Jacobian and router summaries](qfn_batch20_outofsample_validation.json) · [Conditional gain composition](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L634)

For an explicit scenario take $\epsilon_L=u_{\rm round}$, $\epsilon_v=q u_{\rm round}$, a compatible directional gain $\Gamma$, and $c=203.7$. The composed upper-bound proxy is $R=c\Gamma(1+q)\kappa u_{\rm round}/(1-\kappa u_{\rm round})$. On its positive-denominator domain the **exact threshold** for $R\le b$ is $\kappa\le b/[u_{\rm round}(c\Gamma(1+q)+b)]$. The table uses $b=0.01$, $q=0$. Values above threshold lose the model's budget certificate. An upper bound exceeding one percent cannot establish a measured flip rate. [Budget equivalence](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L644) · [Precision separation](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L651)

| Directional gain Γ | TF32 threshold κ | FP32 threshold κ |
|---:|---:|---:|
| 1.09 | 0.092234 | 755.584 |
| 1.7752 | 0.056634 | 463.948 |
| 2.04 | 0.049283 | 403.727 |
| 5.9675 | 0.016848 | 138.017 |
| 16.4725 | 0.006103 | 50.000 |

Every nonsingular nonempty matrix has $\kappa\ge1$, so the coefficient-only TF32 envelope exceeds budget even at the mildest listed gain. At $\kappa=260.7$, $\Gamma=2.04$, the FP32 proxy is **0.645727%**, giving **1.55×** headroom. Charging one roundoff to the right-hand side as well gives **1.29145%**. Thus the 8,192× input precision ratio cannot give 1,000× budget headroom across the requested range. At the higher directional p90s, even the coefficient-only FP32 thresholds fall inside the observed κ range. Extrapolations of the unbounded linear proxy above one have no probability interpretation. [FP32 endpoint](../MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean#L668)

## Reproducible numerical checks

The stdlib suite verifies block inversion and both matrix products on a signed 64-row dyadic matrix using exact rational arithmetic. A separate seeded chunk uses normalized eight-dimensional keys, independent queries, tokenwise decay and write gates, a scalar value channel and zero incoming state. Its FP64 WY output agrees with a direct token-by-token gated recurrence to relative L2 error below 1e-14. The FP64 recursive inverse differs from scalar forward substitution by **7.676e-17** in relative infinity norm. [Experiments](../qfn_signed_key_wy_tf32_experiments.py)

| Synthetic operand format | Block inversion rel∞ | WY readout rel L2 vs FP64 | Solve rel∞ vs FP64 | Perturbation bound |
|---|---:|---:|---:|---:|
| FP32 | 3.630e-8 | 1.771e-7 | 7.275e-8 | 1.973e-6 |
| TF32 Gram operands | 4.110e-8 | 4.043e-4 | 9.177e-5 | 2.707e-3 |

The synthetic TF32 case rounds the operands of the key/key and query/key dots to nearest, ties to even. Both paths round each multiply and addition to binary32 and use the same FP32 triangular solve. Block parity uses a forward solve of each path's own rounded matrix. The perturbation check charges the computed solve residual to the effective right-hand side. This isolates operand precision on a known chunk. The CUDA numbers above come from the archived hardware measurement. [Experiments](../qfn_signed_key_wy_tf32_experiments.py)

## Precision decisions

- **ROCm.** Retain the in-LDS 16 → 32 → 64 solve. It costs 0.668 ms at PF595. A fixed four-term replacement gives large errors even in the fast group. For changes to the merge arithmetic, record the inverse residual and paired WY readout errors against the current path.
- **CUDA.** Use full FP32 WY as the comparison path for router-sensitive prefill. Before selecting TF32, compare both formats on identical held-out keys, values and router inputs. Measure post-normalization directional error, actual top-$k$ membership changes and elapsed prefill time. Stratify by chunk condition and retain tail statistics. The hardware summary supports a precision difference, while a production throughput or flip-rate trade-off needs paired measurements.
- **Dispatch.** A truncated solve needs a per-chunk tail certificate commensurate with the downstream budget. A head's median decay cannot provide that certificate. At high measured gain or when both coefficient and RHS errors matter, evaluate the full composed expression with measured perturbations.

From the repository root, the following commands check the 28 public theorems (seven per section), their documentation and the numerical suite.

```bash
export PATH="$HOME/.elan/bin:$PATH"
module=MLResearch/QFNSignedKeyChunkWYAndTF32Stability.lean
grep -c '^theorem ' "$module"
lake env lean --trust=0 -DwarningAsError=true "$module"
{ cat "$module"; printf '\n#lint only docBlame\n#lint only docBlameThm\n'; } |
  lake env lean --trust=0 -DwarningAsError=true --stdin -
python3 -B -Werror qfn_signed_key_wy_tf32_experiments.py
```
