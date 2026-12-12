# Batch 28 · Track 93 · Robust ATG cuts and finite-softmax retrieval

**One percent relative Frobenius error still requires 4096 whole bits** for a universal identity table on 256 independent 16-bit symbols. **Numerical retrieval has a separate obstruction.** A fully visible block that retrieves distinct keys forces high approximation rank. Neither result rules out useful average-case KV quantization. [Channel bound](../MLResearch/GQARobustATGCuts.lean#L212) · [Numerical rank](../MLResearch/GQARobustATGCuts.lean#L327)

## Sharp loss from ATG §8

For a nonzero shared-label target $Y$ and $\|X-Y\|_F\le\varepsilon\|Y\|_F$ with $0\le\varepsilon<1$, completing the square gives $X\ne0$ and $\gamma^2\ge1-\varepsilon^2$ for the absolute Frobenius cosine. Lean takes ATG §8 *Correlation with shared labels* as a hypothesis, $w(Y)\le\mathcal P(X)+\Delta\log_2(1/\gamma^2)$. The spectral sum law is a second input for $m\ge1$ wire constructions with maximum cost $C_{\max}$. Writing $L=\log_2(1/(1-\varepsilon^2))$ gives

$$
\mathcal P(X)\ge w(Y)-\Delta L,\qquad
C_{\max}\ge w(Y)-\Delta(\log_2 m+L).
$$

[Cosine](../MLResearch/GQARobustATGCuts.lean#L47) · [Equation (1)](../MLResearch/GQARobustATGCuts.lean#L63) · [Equation (2)](../MLResearch/GQARobustATGCuts.lean#L89)

For $D_S(d)$ the lower bound is $\Delta\log_2((1-\varepsilon^2)d)$. Keeping $r$ diagonal entries gives squared relative error $1-r/d$ and squared cosine $r/d$. Embedding the full $r$-state label on those coordinates and using spectral normalization and padding monotonicity gives the matching value $\Delta\log_2 r$. Ordinary separated GQA heads share numerical operands. Summing their branches alone supplies no common readable label at all sites. [Shared label](../MLResearch/GQARobustATGCuts.lean#L76) · [Geometry](../MLResearch/GQARobustATGCuts.lean#L118) · [Sharpness](../MLResearch/GQARobustATGCuts.lean#L130)

| Relative error | 0.001 | 0.01 | 0.1 | 0.2 | 0.5 |
|---|---:|---:|---:|---:|---:|
| Loss $L$ in normalized bits | 0.000001443 | 0.000144277 | 0.01449957 | 0.05889369 | 0.41503750 |

The saving at fixed error is additive and independent of $d$. Lean proves $L(0.1)<1/60$ and $L(0.5)<1/2$. Python checks the table and 341 truncations. [Ten percent](../MLResearch/GQARobustATGCuts.lean#L148) · [Half](../MLResearch/GQARobustATGCuts.lean#L153) · [Replay](../gqa_robust_atg_cuts_experiments.py#L19)

## Finite tables and physical bits

For $I_r$, [Track 39's trace inequality](../MLResearch/GQAChebyshevRankAndDFT.lean#L460) gives $2\operatorname{tr}B\le\operatorname{rank}B+\|B\|_F^2$. Expanding $\|B-I_r\|_F^2$ leaves at least $r-\operatorname{rank}B$. Thus relative error $\varepsilon$ requires rank at least $\lceil(1-\varepsilon^2)r\rceil$. A cut whose rank is bounded by $2^C$ requires $C\ge\log_2 r+\log_2(1-\varepsilon^2)$ for $\varepsilon<1$. [Residual](../MLResearch/GQARobustATGCuts.lean#L175) · [Equation (3)](../MLResearch/GQARobustATGCuts.lean#L189) · [Ceiling](../MLResearch/GQARobustATGCuts.lean#L196) · [Capacity](../MLResearch/GQARobustATGCuts.lean#L201)

Taking all $2^{4096}$ bit patterns through $2^{2048}$ states forces $1-\varepsilon^2\le2^{-2048}$. This models a universal FP16-to-INT8 replacement with no side channel. **Theorem 1.1's $b$ specifies the coefficient lattice $Z\in2^{-b}\mathbb Z$.** It controls denominator precision. Physical storage also depends on range, the encoded alphabet, metadata and the number of coordinates. Setting $b=8$ gives no INT8 bandwidth guarantee. [Bottleneck](../MLResearch/GQARobustATGCuts.lean#L221)

Each disagreement in a one-hot table moves a unit to a different coordinate and costs two squared units. Hence $\|T_f-T_g\|_F^2/\|T_f\|_F^2=2\delta$ for disagreement fraction $\delta$. Changing a quarter of the binary16 outputs by one ULP or overwriting them with $-65504$ gave **the same squared error of 1/2**. Practical quantizers can exploit restricted input distributions, correlations, residuals and tolerance to small numerical errors. [Identity](../MLResearch/GQARobustATGCuts.lean#L250) · [Binary16 comparison](../gqa_robust_atg_cuts_experiments.py#L131)

## Numerical retrieval

If every competitor trails by at least $W$, nonpreferred mass is at most $u/(1+u)\le u$ for $u=(N-1)e^{-W}$. Reorder the $n$ distinct preferred keys onto the diagonal. With mass defect at most $\eta$, each row contributes at most $\eta^2$ on the diagonal and $\eta^2$ elsewhere, even if some keys lie outside the block. Thus $\|A_0-I_n\|_F^2\le2n\eta^2$. For $\|B-A_0\|_F\le\delta\sqrt n$ the triangle inequality gives

$$
\operatorname{rank}B\ge n\big[1-(\delta+\sqrt2\,\eta)^2\big].
$$

This limits uniform low-rank linear features. A full-rank permutation still takes linear time to apply. [Margin](../MLResearch/GQARobustATGCuts.lean#L273) · [Block error](../MLResearch/GQARobustATGCuts.lean#L317) · [Equation (4)](../MLResearch/GQARobustATGCuts.lean#L327)

The replay uses positive rational rows $p$ with logits $\ln p$. Matrices $A_{ij}=p_{i\oplus j}$ have a Walsh singular basis in these fixtures. Rational elimination checked ranks independently for 68 SVD truncations and 32 random identity perturbations. At $n=16,\eta=0.01$, the bound for a rank-12 truncation was 11.870301, requiring all 12 dimensions. [Elimination](../gqa_robust_atg_cuts_experiments.py#L50) · [Exact inequalities](../gqa_robust_atg_cuts_experiments.py#L67) · [SVD](../gqa_robust_atg_cuts_experiments.py#L80)

## QFN witness and exact decoding

Python generates $2^{18}$ binary words from the constant, eight linear and nine quadratic monomials on eight bits. XOR of messages gives XOR of words, so enumerating all 262,143 nonzero differences checks every pair. The minimum Hamming distance is 64. Map bits to $\pm2$ and use the intended key as the query. Each mismatch costs $8/16$ in scaled logits. Lean proves the margin of 32 from the distance condition and $262143e^{-32}<3.32\times10^{-9}$. [Codebook](../gqa_robust_atg_cuts_experiments.py#L155) · [Margin](../MLResearch/GQARobustATGCuts.lean#L343) · [Tail](../MLResearch/GQARobustATGCuts.lean#L356)

On $[-1,1]$ payloads the coordinate error is at most twice the nonpreferred mass, hence below $6.64\times10^{-9}$. Each codeword has only 92 nearest competitors. Evaluating the complete distance histogram gives a worst-case error of **$2.3302131\times10^{-12}$**, attained with opposite endpoint values. These are prepared norm-32 keys and exact-real attention. A floating-point kernel needs its own error analysis. [Value error](../MLResearch/GQARobustATGCuts.lean#L367) · [QFN bound](../MLResearch/GQARobustATGCuts.lean#L391) · [60-digit replay](../gqa_robust_atg_cuts_experiments.py#L181)

The uniform 16-bit grid has half-spacing $1/65535$. An additional absolute error below $1.525\times10^{-5}$ still permits exact nearest-symbol recovery. The replay checked both ends of the error interval for every symbol with rational arithmetic. [Metric decoder](../MLResearch/GQARobustATGCuts.lean#L401) · [Separation](../MLResearch/GQARobustATGCuts.lean#L414) · [Recovery](../MLResearch/GQARobustATGCuts.lean#L428) · [65,536 symbols](../gqa_robust_atg_cuts_experiments.py#L197)

## Appendix B counterexample

Co-locating every point makes the projected perturbation common to every score. Its mean vanishes, leaving $\max_i t_i$ in the rank-one expression. For $m\ge2$ finite logits, keeping a maximizer and one other summand gives

$$
\ln\sum_i e^{t_i}-\max_i t_i\ge\ln(1+e^{-(\max t-\min t)})>0.
$$

Equal logits give exactly $\ln m$, about 12.47665 at QFN length. Even the pair $(-64,64)$ has a gap of $2.57\times10^{-56}$. This rules out identifying the general Appendix B maximum with the softmax log-partition. [Gap](../MLResearch/GQARobustATGCuts.lean#L456) · [Strict inequality](../MLResearch/GQARobustATGCuts.lean#L482) · [Equal scores](../MLResearch/GQARobustATGCuts.lean#L489) · [85-digit replay](../gqa_robust_atg_cuts_experiments.py#L210)

## Reproduction

All 28 public theorems passed the four repository checks with the temporary umbrella import. The audit covered 117 modules and 19,316 declarations at trust level zero. The import was then removed. These standalone checks use Lean 4.34.1 and the Python 3.10+ standard library.

~~~sh
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/GQARobustATGCuts.lean
python3 gqa_robust_atg_cuts_experiments.py
~~~
