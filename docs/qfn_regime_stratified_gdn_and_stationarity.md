# Track 65 · Regime-stratified GDN state geometry and chunk-WY conditioning

**Batch 20 · Qwen3.8-Flash-Next UD-Q4_K_XL.** A rank-16 SVD of the end-of-prefill state loses **7.56% at p50 and 28.18% at p90** of slow-head retrieval on the first decode query. Fast heads have p90 loss below 0.000005% at the same rank. Keeping all slow states dense caps aggregate compression at **2.455×**. At ranks (2, 32) for fast and mid heads, the factor is **1.583×**. On the audited 4×MI50 TP=4 configuration the entire state time occupies less than 1.792% of the 6.70 ms comparison step. **TP=4 remains a Hard NO-GO.** [Audit §8.4](qfn_empirical_trained_qfn_mi50_audit.md#L678) · [Guardrail #3 in §9.5](qfn_empirical_trained_qfn_mi50_audit.md#L818)

## Capture and populations

Package C of `qfn.live_numerical_profile.v1` covers 595 prefill tokens (PF), 63 decode steps (DEC), 36 GDN layers, 48 value heads per layer and 128 × 128 states. The exact FP64 state replay agrees with the CPU FP32 recurrence output to maximum absolute error $5.96046\times10^{-7}$ and maximum relative L2 error $3.2604\times10^{-7}$. The package publishes grouped SVD statistics and 36 per-layer summaries. The verification suite independently pools counts, means and extrema from these summaries and checks the reported quantiles. Recomputing the original SVDs or Pearson correlations would require the raw states or samples. [Numerical profile](qfn_live_numerical_profile_q4kxl.json) · [Capture and SVD audit](qfn_empirical_trained_qfn_mi50_audit.md#L781) · [Verification suite](../qfn_regime_stratified_gdn_experiments.py)

Three populations matter here. The SVD tables classify **heads by their prefill median** $\lambda_h$, using $[0,0.5)$, $[0.5,0.99)$ and $[0.99,1]$. The dynamics table classifies **token-head transitions by the current decay**. The older §8.4 spectrum reports **1,234/1,728 = 71.4%** whose **maximum** over prefill reaches 0.99. That section reports 703 slow head medians in its own capture. The Package C per-layer counts sum to **704** and supply all budget weights below. [Audit §8.4](qfn_empirical_trained_qfn_mi50_audit.md#L678) · [Package C](qfn_live_numerical_profile_q4kxl.json)

## State geometry of a fast write

Index $S$ by key rows and value columns, so retrieval is $S^\top q$. With the pre-update residual $r=v-(\lambda S)^\top k$, the serial step in this convention is

$$
S'=\lambda S+\beta k r^\top
   =\lambda(I-\beta k k^\top)S+\beta k v^\top .
$$

In value-by-key storage this transposes to $S'^\top=\lambda S^\top(I-\beta k k^\top)+\beta v k^\top$. The side of the key projector matters even when both dimensions are 128. [`residual_write`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L39)

For unit $u$, let $P=I-uu^\top$. Every $A+uw^\top$ satisfies $P(A+uw^\top)=PA$ and $\|PA\|_F\le\|A\|_F$. Taking $A=\lambda S$ leaves at most $\lambda\|S\|_F$ perpendicular to the current write. Across a window of $k$ steps, unrolling the **actual** residuals gives $S_k=(\prod_t\lambda_t)S_0+UV$, where $U$ has $k$ columns and $V$ has $k$ rows. If every decay in that window is at most $a$, the Frobenius error of the best rank-$k$ truncation is at most $a^k\|S_0\|_F$. This follows by taking the constructed $UV$ as an SVD approximation competitor. Different steps can write different directions. [`projected_write_bound`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L47) · [`write_factorization`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L69) · [`geometric_rank_tail`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L94)

At $a=0.102$, $a^3=0.001061208$. This is an **absolute** old-state tail in units of the incoming norm. For example, $\sigma_4(S_3)/\sigma_1(S_3)\le a^3\|S_0\|_F/\sigma_1(S_3)$ for a window satisfying that cap. A head median supplies neither a uniform cap nor this norm ratio. Two orthogonal unit writes from zero at this very decay and $\beta=1$ give $\operatorname{diag}(0.102,1)$ with nonzero determinant. The fast-head collapse seen in the capture concerns energy and retrieval at the displayed precision. [`fast_three_writes`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L107)

**End-of-prefill geometry.** Entries with two numbers are p50 / p90. $r_p$ counts singular directions required for $p$ percent of squared Frobenius energy. Stable rank is $\|S\|_F^2/\sigma_1^2$. Effective rank is the profile’s `eff_rank`. The last two columns are relative retrieval errors for the first decode query applied to that snapshot. [Package C, `gdn_state_svd` and `gdn_state_svd_truncation_retrieval_error`](qfn_live_numerical_profile_q4kxl.json)

| Regime | Heads | Stable rank | Effective rank (max) | $r_{90}$ | $r_{99}$ | $r_{99.9}$ | Median $\sigma_4/\sigma_1$ | Rank 4 d0 | Rank 16 d0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fast | 266 (15.4%) | 1.00 / 1.03 | 1.00 / 1.14 (2.0) | 1 / 1 | 1 / 2 | 1 / 4 | 0.000588 | 0.00% / 0.74% | 0.00% / 0.00% |
| Mid | 758 (43.9%) | 1.11 / 1.63 | 1.66 / 4.12 (18.3) | 2 / 5 | 6 / 16 | 13 / 31 | 0.111 | 12.5% / 55.1% | 1.9% / 16.2% |
| Slow | 704 (40.7%) | 1.25 / 1.95 | 2.58 / 6.54 (56.4) | 3 / 11 | 20 / 40 | 49 / 72 | 0.140 | 19.1% / 57.4% | 7.6% / 28.2% |
| All | 1,728 | 1.13 / 1.71 | 1.80 / 4.90 (56.4) | 2 / 7 | 8 / 29 | 21 / 61 | 0.109 | 11.7% / 52.0% | 3.4% / 20.3% |

The raw fast rank-4 p50 error is $1.11262\times10^{-5}$ as a fraction, and rank-16 p90 is $4.88299\times10^{-8}$. The fourth singular value and both readout errors are measurable. At the second snapshot (end of decode), slow $r_{99}$ is 16 / 31 and slow $r_{99.9}$ is 39 / 62 under the same head labels. [Package C](qfn_live_numerical_profile_q4kxl.json)

## Query alignment and the normalization obstruction

Write $E=S-S_r$ and $\alpha_q=\|S^\top q\|/(\|S\|_2\|q\|)$ for a nonzero signal. The spectral estimate and its conversion to relative Frobenius units are

$$
\frac{\|E^\top q\|}{\|S^\top q\|}
\le \frac{\|E\|_2/\|S\|_2}{\alpha_q}
\le \frac{\|E\|_F}{\|S\|_F}\,\frac{\sqrt{\operatorname{srank}(S)}}{\alpha_q}.
$$

For a truncated SVD the numerator contains a subset of the denominator’s squared singular-coordinate contributions, so the relative loss is also at most one. A query in a discarded left singular direction with positive singular value attains one. For a state with 16 leading singular values equal to 1 and a final value 0.01, probing that last direction gives $\alpha_q=0.01$, spectral tail ratio 0.01, Frobenius tail ratio $0.01/\sqrt{16.0001}<0.0025$, and **100% loss**. Thus reciprocal alignment is sharp for the spectral ratio. Multiplying a *relative Frobenius ratio* by reciprocal alignment alone can understate the loss. The same construction works at any positive prescribed rank. [`spectral_query_bound`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L129) · [`frobenius_query_bound`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L140) · [`orthogonal_query_witness`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L155) · [`rank_sixteen_obstruction`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L171) · [`nested_query_tails`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L187)

Median $\alpha_q$ is **0.114175** on the terminal PF query and **0.158259** across decode. The following ratios divide the d0 retrieval p90 by the Frobenius p90 *within the same population*. All-head ratios span 1.0716–1.3947× over the seven published ranks. Slow-head ratios span 1.1608–1.3303×. The audit’s 1.16–1.39× shorthand captures prominent cases. At all-head ranks 32 and 64 the ratios are 1.07× and 1.12×. At rank 16 the profile separately reports **0.648283** as the slow-head *median of paired ratios*. These statistics answer different questions. [Package C, truncation errors and query alignment](qfn_live_numerical_profile_q4kxl.json)

| Rank | All Frob p90 | All PF query p90 | All d0 p90 | All ratio | Slow Frob p90 | Slow d0 p50 / p90 | Slow ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64.37% | 85.98% | 89.78% | 1.395× | 69.73% | 37.46% / 92.76% | 1.330× |
| 2 | 51.06% | 64.41% | 70.13% | 1.373× | 56.66% | 26.64% / 74.20% | 1.310× |
| 4 | 39.53% | 47.38% | 52.00% | 1.315× | 46.43% | 19.08% / 57.40% | 1.236× |
| 8 | 27.78% | 29.13% | 36.17% | 1.302× | 35.55% | 12.48% / 42.32% | 1.191× |
| 16 | 17.11% | 16.28% | 20.26% | 1.184× | 24.07% | 7.56% / 28.18% | 1.171× |
| 32 | 8.90% | 6.91% | 9.54% | 1.072× | 12.86% | 3.93% / 14.93% | 1.161× |
| 64 | 2.77% | 2.08% | 3.12% | 1.125× | 4.16% | 1.32% / 5.26% | 1.263× |

**Guardrail #3.** Shrinking a nested SVD truncation from rank 16 increases or preserves each query’s loss. Consequently every uniform SVD rank $r\le16$ inherits at least the observed **7.56% / 28.18%** slow-head p50 / p90 on d0. The obstruction occurs before `GATED_RMS_NORM` or `gdn_out_proj`. It already rules out uniformly accurate retrieval, without an assumption about a downstream router flip. [`nested_query_tails`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L187) · [Empirical guardrail](qfn_empirical_trained_qfn_mi50_audit.md#L818)

**Layer gain.** Each cell below gives the PF / DEC median of `gated_rms_norm_gain` on that layer. The median across the 36 PF layer medians is **49.9667×**, with **6.10733× at L00** and **205.321× at L46**. The DEC median of medians is 51.14715×. The intervening layers vary substantially. [Package C, `gdn_per_layer`](qfn_live_numerical_profile_q4kxl.json)

| Layer | PF / DEC gain | Layer | PF / DEC gain | Layer | PF / DEC gain |
|---|---:|---|---:|---|---:|
| L00 | 6.11 / 4.98 | L16 | 50.73 / 55.82 | L32 | 39.59 / 41.91 |
| L01 | 49.03 / 54.20 | L17 | 57.53 / 57.25 | L33 | 37.49 / 38.77 |
| L02 | 68.01 / 75.02 | L18 | 49.80 / 48.70 | L34 | 38.05 / 43.30 |
| L04 | 51.70 / 52.16 | L20 | 62.20 / 60.95 | L36 | 84.53 / 95.54 |
| L05 | 41.25 / 43.67 | L21 | 34.16 / 27.95 | L37 | 43.20 / 40.45 |
| L06 | 53.73 / 50.14 | L22 | 7.54 / 7.82 | L38 | 7.65 / 8.41 |
| L08 | 9.84 / 10.70 | L24 | 9.21 / 9.40 | L40 | 11.78 / 11.07 |
| L09 | 70.16 / 78.27 | L25 | 45.56 / 49.09 | L41 | 18.61 / 15.91 |
| L10 | 65.19 / 70.09 | L26 | 50.13 / 54.04 | L42 | 50.35 / 55.13 |
| L12 | 77.03 / 77.16 | L28 | 63.48 / 66.06 | L44 | 43.22 / 46.09 |
| L13 | 54.10 / 56.79 | L29 | 31.96 / 33.08 | L45 | 176.10 / 166.77 |
| L14 | 85.73 / 88.02 | L30 | 64.32 / 64.33 | L46 | 205.32 / 201.60 |

The measured activation gain describes signal scale. Certifying the effect of a particular truncation requires the gain on its perturbation direction. For a fixed gate and learned coordinate weights absorbed into $D$, let $F(x)=Dx/\sqrt{\|x\|^2/d+\epsilon}$, $g=\max_i |D_{ii}|$, and $\epsilon>0$. One rigorous two-point gain is
$G=2g\sqrt d/\max(\sqrt{\|x\|^2+d\epsilon},\sqrt{\|y\|^2+d\epsilon})$.
For a downstream linear map $P$ and a router-row difference $w$, the absolute logit-gap change is at most $\|w\|\|P\|G\|x-y\|$. A larger initial gap preserves that pair’s order. This also applies with a certified bound for each intervening map. Transverse errors can experience the full signal gain, as the suite demonstrates on equal-norm inputs. A post-norm relative error or router flip rate cannot be obtained by multiplying the reported percentiles. [`gated_rms_bound`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L197) · [`downstream_margin`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L215)

## Compression budget and hardware crossover

A factored square state stores $2rd$ entries, so its fraction of dense storage is $2r/d$. At $d=128$ this gives 64× compression at rank 1 and 16× at rank 4 **for that head**. With equal scalar precision, absorbed singular values and slow heads kept dense, the aggregate byte fraction is
$f=f_\mathrm{fast}(2r_f/d)+f_\mathrm{mid}(2r_m/d)+f_\mathrm{slow}$.
Since $f\ge704/1728$, compression $1/f\le27/11=2.45455\ldots$. Factor maintenance, indices, workspace and layout padding are outside this payload count. [`factor_fraction`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L115) · [`fast_factor_savings`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L119) · [`stratified_bytes`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L228) · [`dense_slow_floor`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L235) · [`compression_ceiling`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L242)

| Fast / mid ranks | Bytes per sequence | Exact dense fraction | Compression | B=64 GiB | B=128 GiB |
|---|---:|---:|---:|---:|---:|
| Dense baseline | 113,246,208 | 1 | 1× | 6.7500 | 13.5000 |
| 1 / 4 | 49,514,496 | 8059/18432 | 2.2871× | 2.9513 | 5.9026 |
| 2 / 16 | 59,101,184 | 14429/27648 | 1.9161× | 3.5227 | 7.0454 |
| 2 / 32 | 71,520,256 | 17461/27648 | 1.5834× | 4.2629 | 8.5259 |
| 4 / 32 | 72,065,024 | 8797/13824 | 1.5714× | 4.2954 | 8.5908 |

**TP=4 latency.** On each MI50, 12 local heads imply 56,623,104 bytes for one dense read and write over all 36 layers. The standalone sweep takes 0.120 ms and the fused cold recurrence takes 0.084 ms. Its cold versus L2-hot difference is 0.015 ms. The f7/f15 state-read delta is just 0.004 ms (3.52 µs before rounding). Even removing the entire 0.084–0.120 ms from a 6.70 ms baseline saves only 1.254–1.791% of step time, a speedup of 1.0127–1.0182×. At (2, 32), perfect proportional time scaling and free factor processing would save only **0.0310–0.0442 ms**. The baseline is the Track 65 comparison value. The audit supplies the component measurements. [Audit §8.4](qfn_empirical_trained_qfn_mi50_audit.md#L678) · [`qfn_budget`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L247) · [`tp4_time_ceiling`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L265)

**TP=1, large batch and CPU offload.** Let $T$ be total step time, $t$ the component that scales with state bytes and $h$ the added overhead in the same units. In the linear bandwidth model $T'=T-t(1-f)+h$. For $T'>0$ and target speedup $s>0$, the exact crossover is $T/T'>s$ iff $t(1-f)>h+T(1-1/s)$. An offloaded read and write over a link of sustained bandwidth $W$ bytes/s has ideal $t=2B\,113246208/W$ seconds when transfers are exposed. TP=1 and larger batches can change $t$ or make memory capacity binding. Each needs its own measured critical-path time and quality check. [`speedup_crossover`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L251)

Capacity follows directly from $36\cdot48\cdot128^2\cdot4=113{,}246{,}208$ bytes per sequence, **113.25 MB = 108 MiB**. Thus $B=64$ is **7.25 GB = 6.75 GiB**, and $B=128$ is **14.50 GB = 13.50 GiB**. A state-only allowance $M$ fits precisely the integer batches $B\le\lfloor M/(113246208 f)\rfloor$. For illustration, an 8 GiB state allowance fits 75 dense sequences or 120 at (2, 32). These counts concern state capacity alone. [`batch_capacity`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L271)

## Quasi-stationarity and chunk-WY conditioning

For a unit key, $\|\Delta S\|_F\le(1-\lambda)\|S_\mathrm{prev}\|_F+\beta\|r\|_2$ by the triangle inequality and $\|kr^\top\|_F=\|r\|_2$. Division by a positive previous norm gives the relative drift bound. At the representative slow PF decay, $1-\lambda\simeq0.0009$. The small write gain and a small residual relative to the fresh value further suppress the write. The residual statistic uses $\|v\|$ as its denominator, whereas the drift uses $\|S_\mathrm{prev}\|_F$. Reconstructing a drift percentile requires the joint measurements. [`relative_state_drift`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L294)

| Transition regime | Median $\lambda$ PF / DEC | Median $\beta$ PF / DEC | Relative drift PF / DEC | Residual/value PF / DEC |
|---|---:|---:|---:|---:|
| Fast | 0.101625 / 0.110522 | 0.953066 / 0.946610 | 79.996% / 81.445% | 0.968817 / 0.966542 |
| Mid | 0.927718 / 0.933365 | 0.578900 / 0.550205 | 23.001% / 22.406% | 0.590843 / 0.592362 |
| Slow | 0.999127 / 0.998055 | 0.183953 / 0.264089 | 2.783% / 4.302% | 0.370765 / 0.408222 |

The complement of the slow residual/value norm ratio gives **62.92% PF / 59.18% DEC** cancellation in amplitude. This quantifies the audit’s approximate “60–63%” description. Fast transitions retain nearly the full fresh-value amplitude. The pooled Pearson correlations between $\lambda$ and $\beta$ are **−0.676899 PF / −0.650303 DEC**. Adjacent-key cosine has median **0.553112 / 0.524931**. In PF, 19.1817% exceed 0.8 and 8.25647% exceed 0.9. DEC gives 15.2971% and 5.79806% respectively. [Package C, `gdn_dynamics`](qfn_live_numerical_profile_q4kxl.json)

**The two damping mechanisms.** For chunk length $C$, put $n=C-1$. The strict lower entries are $L_{ij}=\beta_i(\prod_{m=j+1}^i\lambda_m)\langle k_i,k_j\rangle$. Suppose $0\le\lambda_m\le a\le1$, $|\beta_i|\le b$ and all off-diagonal absolute key cosines are at most $c\le1$. At lag $h=i-j$ the entry magnitude is at most $bc\,a^h$. The induced maximum absolute row sum obeys

$$
\|L\|_\infty\le bc\sum_{h=1}^{n}a^h
= bca\,\frac{1-a^n}{1-a}\quad(a<1),
\qquad \|L\|_\infty\le bc\,n\quad(a\le1).
$$

Uniform gates and constant positive off-diagonal cosine attain the lag sum in the final row. The $a=1$ endpoint is covered by the finite sum. Measured adjacent cosine concerns one lag only, and head or transition medians do not bound every gate. The unconditional coherence choice for unit keys is $c=1$. These hypotheses explain how fast decay and small write gain suppress different factors, without inferring a live-chunk certificate from a pooled correlation. [`wy_entry_bound`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L313) · [`wy_row_norm`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L336) · [`wy_dual_envelope`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L371)

Taking $(a,b)=(0.102,0.953)$ *as caps* gives $\|L\|_\infty\le 0.953(0.102)/(1-0.102)<0.10825$ even at $c=1$. For slow $(0.9991,0.184)$, the linear envelope is $0.184c(C-1)$. At equal decay and coherence, the row bound is **5.435× smaller than for $\beta=1$**, or **5.179× smaller than for $\beta=0.953$**. The latter is the 5.2× comparison. The inverse norm and full condition number depend on the signed triangular solve. [`representative_envelopes`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L428)

Strict triangularity gives $L^C=0$. Thus $N=\sum_{k=0}^{C-1}(-L)^k$ is a two-sided exact inverse of $I+L$. If $\|L\|_\infty\le t$, then $\|N\|_\infty\le\sum_{k=0}^{C-1}t^k$. For $t<1$, the simpler envelopes are $1/(1-t)$ for the inverse norm and $(1+t)/(1-t)$ for $\kappa_\infty(I+L)$. The fast caps give bounds of 1.1214 and 1.2428 respectively. At the slow representative values the finite bound still holds even when the row sum exceeds one. [`wy_inverse_envelope`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L405)

**Controlled coherent chunks.** The following are constructed real-arithmetic model cases evaluated in binary64. For the first three cases $c=0.9$ is the same for *every* pair, realized by unit keys $k_i=\sqrt c\,e_0+\sqrt{1-c}\,e_{i+1}$. With $g=\beta c$ and $h=i-j>0$, $L_{ij}=g a^h$ and $N_{ij}=-g a^h(1-g)^{h-1}$. This follows by multiplying the lower triangular Toeplitz generating series, or by forward substitution. The suite independently solves each triangular system, checks all inverse entries against the formula and verifies both matrix products against the identity. It also exercises time-varying gates with signed, nonconstant cosines. [Numerical verification](../qfn_regime_stratified_gdn_experiments.py)

| Case | $a$ | $\beta$ | $c$ | $C$ | ‖L‖∞ | ‖inverse‖∞ | $\kappa_\infty(I+L)$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fast PF representative | 0.102 | 0.953 | 0.9 | 16 | 0.097422 | 1.088774 | 1.194845 |
| Fast PF representative | 0.102 | 0.953 | 0.9 | 64 | 0.097422 | 1.088774 | 1.194845 |
| Slow PF representative | 0.9991 | 0.184 | 0.9 | 16 | 2.466190 | 1.929668 | 6.688595 |
| Slow PF representative | 0.9991 | 0.184 | 0.9 | 64 | 10.137848 | 1.994579 | 22.215321 |
| High-decay, high-write stress | 0.9991 | 0.953 | 0.9 | 16 | 12.773256 | 1.998951 | 27.532062 |
| High-decay, high-write stress | 0.9991 | 0.953 | 0.9 | 64 | 52.507442 | 1.998951 | 106.958745 |
| Coherent endpoint | 1 | 1 | 1 | 16 | 15 | 2 | 32 |
| Coherent endpoint | 1 | 1 | 1 | 64 | 63 | 2 | 128 |

**Counterexample and 0-ULP boundary.** At $a=b=c=1$ the row sum attains $C-1$. The inverse for $C\ge2$ has ones on the diagonal and minus ones on the first subdiagonal, giving $\kappa_\infty=2C$. Large intermediate powers can cancel to a bounded inverse. In the 64-token stress case above the four-term partial sum has entry (63, 0) equal to −1085.074236 (rounded), while the closed-form inverse entry is approximately $-2.56\times10^{-53}$. Track 5 exhibits a four-term partial sum with an entry above 100 while the corresponding inverse entry is below one, and a separate binary32 example in which even the complete polynomial and doubling disagree with the serially rounded result. All WY identities here are exact-real statements. **Serial 0-ULP equivalence remains the scheduling contract**. Preserve each head’s serial FP32 operation order and rounding semantics, including its FMA contraction decisions. The norm envelopes supply no permission to reassociate or truncate that computation. [`coherent_row_obstruction`](../MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean#L437) · [Track 5 partial sum](../MLResearch/GDNTreeWYAndBlockInverse.lean#L718) · [Track 5 rounding witness](../MLResearch/GDNTreeWYAndBlockInverse.lean#L709)

## Reproduction

Run from the repository root with the cached Lean toolchain and Python 3.10 or later. The Lean module has 28 public theorems, seven in each pillar. The lint invocation feeds the complete source through stdin so it checks the new declarations in the current module.

```sh
export PATH="$HOME/.elan/bin:$PATH"
module=MLResearch/QFNRegimeStratifiedGDNStateAndStationarity.lean
grep -c '^theorem ' "$module"
lake env lean --trust=0 -DwarningAsError=true "$module"
{ cat "$module"; printf '\n#lint only docBlame\n'; } | lake env lean --trust=0 -DwarningAsError=true --stdin -
python3 -B -Werror qfn_regime_stratified_gdn_experiments.py
```
