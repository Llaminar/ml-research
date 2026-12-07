# Certified full-prefix GQA for Qwen3.8-Flash-Next · Peeling, RoPE bands and Gibbs-centered Whitney tiles

## Overview and unit of work

**One exact key per affected block removed all 15,871 planted-needle replays at 16,384 tokens.** The peeled schedule used **212.16× fewer modeled FLOPs than dense attention**. In a separate CPU FP64 pilot, peeling gave a **14.70×** inclusive prefill speedup on gapped keys. On a different fixture, clustering the queries of all twelve siblings let one Gibbs anchor serve the entire prefix in **1.387 s** against **45.690 s** dense. These results depend on different properties of the inputs. [Peel work ledger](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L137) · [Clustered and separated-sibling checks](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L769)

**Batch 16, Tracks 44–46** target one causal attention layer. QFN uses 12:1 GQA with 24 query heads, two KV owners and 12 siblings per owner. Each head has $d=d_v=256$, with 64 RoPE and 192 NoPE key/query coordinates. For row $i$ and head $h$, let $g=\lfloor h/12\rfloor$, $u=q_{ih}/16$ and $w_j=\exp(u^\top k_{jg})$. The target is the ungated context $y=A/Z$, where $A=\sum_{j=0}^{i}w_jv_{jg}$ and $Z=\sum_{j=0}^{i}w_j$. The diagonal is visible. The prefill pilots time one KV owner, all its siblings and all 256 output coordinates. [QFN fixture geometry](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/tests/v2/unit/models/qwen4exp/Qwen4ExpMetadataFixture.h#L52-L55) · [Prepared main Q, K and V](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L371-L379) · [Scale, grouping and output boundary](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L396-L402)

**Empirical audit on trained QFN activations (`17.7K` real `L3/L23/L43`).** All three tracks are empirically refuted on real trained `Qwen3.8-Flash-Next` activations (`0.00%` accept / `100.0%` dense replay at `ε = 10⁻³`): Track 44 peeling `m = 0 → 4` trims `med(ρ)` by only `2–4%` (`24.6→24.1` .. `30.1→28.9`) due to flat spherical key/value spectra (global PR rank `K = 45–84`, `V = 73–89`); Track 45 `M_q=16..64` query tiles capture only `41–60%` (`s=1`) / `50–69%` (`s=2`) of 1-head energy (`perp_logit = 4.5–12.2`, `B = 9.2–14.6 >> 3`, `0%` Chebyshev cert); Track 46 Whitney tiles hit `g_exact p50 = 13.7–15.2` (12-sib) / `5.4–14.0` (per-head) and fixed-anchor prefixes hit `g_exact p50 = 8.5–21.2` (`0.00%` accept). Full root-cause analysis and machine-readable activation spectra: [Empirical Audit §4.2](qfn_empirical_trained_qfn_mi50_audit.md#42-tracks-44-45-46-48--49--empirical-refutations--root-cause-map-177k-real-l3--l23--l43-ε--10⁻³) · [`qfn_empirical_activation_profile.json`](../data/qfn_empirical_activation_profile.json)

## 1. Advances Over Official Reference Kernels (Training-Free)

### Executive scorecard

The reference operator is dense causal scaled dot-product attention with GQA enabled and dropout zero. The arithmetic baseline evaluates every visible head/key pair. Wall times below use separately timed, blocked NumPy FP64 dense baselines on synthetic inputs. Track 41 supplies an additional research comparator for replay and FLOP counts. The PyTorch reference defines the target for both math and fused implementations. [Official PyTorch SDPA](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) · [Track 41 baseline](qfn_gqa_anisotropic_hybrid_and_adjacent.md) · [Dense schedule](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L145)

| Track | Work in the reference | Training-free change | Result and condition |
|---|---|---|---|
| 44 | Score every visible key and accumulate its value. | Evaluate high-residual IDs exactly, recenter the core and fit a first-order key-to-value correction where it tightens the certificate. | One slot removed every needle replay at 1K, 4K and 16K. A rank-16 dipole removed all 308 replays on correlated wide values. |
| 45 | Form one exponential per main QK dot and normalize over keys. | Factor the per-key weight by rotary band and contract a polynomial in the measured query span. | At degree eight, a two-dimensional query span in 16 dimensions cut packed state from 756.1 MB to 46,260 B. |
| 46 | Visit the strict causal triangle and the diagonal. | Share Gibbs-weighted key and value moments across nearby queries on unmasked rectangles, or across prefixes at a fixed anchor. | At 16K on clustered gapped data, all 16,383 Whitney tiles passed. Fixed-anchor prefix updates also passed at every position. |

### 44 · Exact top-$m$ residual peeling

For a block $B$ with mean $\mu_B$ and an orthonormal-row sketch $Q$, set $E=I-Q^\top Q$. Rank token **IDs** by $\lVert E(k_j-\mu_B)\rVert_2$, breaking ties deterministically. Take the top $m$ eligible IDs as $O$ and let $C=B\setminus O$. The experiment takes at most one score above $\theta=1$. More generally the number of scores above $\theta>0$ is at most $\sum_B\lVert E(k_j-\mu_B)\rVert_2^2/\theta^2$. Score $O$ with each head's complete dot and add its exact $(Z_O,A_O)$ once per disjoint prefix cover. An empty core contributes zero. [Ranked partition](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L37) · [Mass and value accounting](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L53) · [Residual energy](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L83) · [Selection and exact add-back](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L95)

On a nonempty core recompute the key mean $\mu_C$, value mean $c$ and **all** radii. For $x_j=k_j-\mu_C$, let $R,r,s$ bound the lengths of $x_j,Qx_j,Ex_j$ and $b,b_p$ bound the coordinate magnitudes of $x_j$ and $Qx_j$, respectively. Every centered logit lies in $[-\rho,\rho]$ for

$$
\rho=\min\left\{\lVert u\rVert R,\; |u|^\top b,\;
\min(\lVert Qu\rVert r,\;|Qu|^\top b_p)+\lVert Eu\rVert s\right\}.
$$

Write $n=|C|$ and $a=e^{u^\top\mu_C}$. The centered logits sum to zero, so the exponential tangent and secant give $Z_O+na\le Z_B\le Z_O+na\cosh\rho$. With $D_\ell=\max_C|v_{j\ell}-c_\ell|$, subtracting a constant weight from the centered value sum gives $|A_{B\ell}-A_{O\ell}-c_\ell(Z_B-Z_O)|\le naD_\ell\sinh\rho$. A disjoint cover can pool the midpoint masses and centered-value budgets before normalization. [Core cancellation](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L59) · [Guard](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L67) · [Translated mass interval](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L75) · [Core probe](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L51)

The planted needle is at zero-based token 513. The first affected prefix has length 514. The standard-library run verifies all twelve outputs at every prefix against independent dense sums on the periodic fixture. Its full-width schedule charges two FLOPs per FMA, 35 per exponential, $4db$ for a flagged block rescan of size $b$, $(b-1)(16d+8k+32)$ to rebuild its core and $4d+36$ per head/exact-token visit, with $k=16$. The counts are exact for this schedule. The ratios are rounded to two decimals. [Fixture](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L39) · [Prefix checks and operation counts](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L118) · [Rational ratio checks](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L150)

| $N$ | Track 41 → peeled replay rows | Dense FLOPs | Unpeeled Track 41 FLOPs | Peeled FLOPs | Dense / peeled | Track 41 / peeled |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 511 → 0 | 6,675,486,720 | 5,408,467,640 | 426,147,824 | 15.66× | 12.69× |
| 4,096 | 3,583 → 0 | 106,653,769,728 | 106,756,821,688 | 1,867,726,512 | 57.10× | 57.16× |
| 16,384 | 15,871 → 0 | 1,705,844,244,480 | 1,711,833,772,728 | 8,040,258,928 | **212.16×** | **212.91×** |

**Separate CPU NumPy FP64 pilot.** The Track 44 study, “Outlier peeling, value dipoles, and streaming GQA,” timed inclusive prefill on a Ryzen 7 4700U with one pinned core and one OpenBLAS thread. Inputs and dense error comparison were outside the timers. At 16,384 the peeled tree accepted every row on both fixtures. At 1,024 gapped tokens it took 0.267 s against 0.257 s dense. The deterministic transcript in §5 reproduces the operation ledger.

| Needle fixture at $N=16{,}384$ | Dense | Unpeeled Track 41 | Peeled | Dense / peeled | Track 41 / peeled | Max coordinate error across tested lengths |
|---|---:|---:|---:|---:|---:|---:|
| Gapped spectrum | 51.825 s | 56.993 s | **3.525 s** | **14.70×** | **16.17×** | $\le 1.020\times10^{-5}$ |
| Periodic | 53.656 s | 54.867 s | **3.954 s** | **13.57×** | **13.88×** | $\le 2.442\times10^{-5}$ |

### 44 · A first-order $K\to V$ dipole

On the centered core let $p_j=Qx_j$, $t_j=u^\top x_j$ and fit $v_j-c=g_j+e_j$ with $g_j=Wp_j$. Both $g$ and the residual $e$ have mean zero. With $M=\sum_Cp_jx_j^\top$ and $h(t)=e^t-1-t$, the exact centered numerator, before multiplying by $a$, is

$$
\sum_C e^{t_j}(v_j-c)=WMu+\sum_C h(t_j)g_j+\sum_C(e^{t_j}-1)e_j .
$$

Using the core mass midpoint $\widehat Z_C$, the dipole emits $c\widehat Z_C+aWMu$. The mixed moment needs the ambient key for a general query. A full $W,M$ costs 8,192 scalars at $k=16,d=d_v=256$. For $W=bw^\top$, folding $M^\top w$ at build time cuts the readout state to 512 scalars before geometry and error radii. [Dipole identity](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L138) · [Mixed contraction](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L158) · [Rank-one fold](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L171)

For $G_\ell=\max|g_{j\ell}|$, $F_\ell=\max|e_{j\ell}|$ and global coordinate range $S_\ell$, subtract the midpoint of each coefficient range in the two zero-sum remainders. The resulting local budget per unit mass floor is

$$
\frac{S_\ell}{2}(\cosh\rho-1)
+\frac{G_\ell}{2}(e^\rho-1-\rho)+F_\ell\sinh\rho .
$$

When the fit is exact the fitted-value charge starts at $G_\ell\rho^2/4$. Compare with the monopole charge $D_\ell\sinh\rho$ after the common mass term and emit the candidate belonging to the smaller bound. The pooled proof centers the mass error at the **true** output, which lies in the value range even if the dipole estimate leaves it. [Sharp remainder](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L210) · [Dipole error](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L244) · [Pooled gate](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L271) · [Rational checks](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L188)

In the separate 1,024-token gapped pilot, $S=0.5$ and the gate used $10^{-3}-10^{-10}$. With rank-16 correlated wide values, the rank-16 fit changed **308 → 0** replay rows, with maximum accepted error $8.52\times10^{-8}$. With independent wide values, the guarded minimum changed **894 → 718**, with maximum accepted error $2.17\times10^{-5}$. These counts measure acceptance. Fitting and reading the slopes have their own cost.

### 44 · Binary carries and the cold decode horizon

A streaming binomial forest keeps one aligned block per set bit of the visible length. Append a singleton and merge adjacent equal-size blocks. Append $t$ performs $v_2(t)$ merges, where $v_2$ is the exponent of two in $t$. With $p(t)=\operatorname{popcount}(t)$, the one-step root balance telescopes to

$$
\sum_{t=N+1}^{N+T}v_2(t)=T+p(N)-p(N+T)<T+\lfloor\log_2(N+T)\rfloor \qquad(T>0).
$$

This counts merge **events**. Exact extrema around a new mean or a fresh residual ranking can require a rescan proportional to the merged block size. The CPU pilot charged append, carries and the new query. Starting at each listed power of two, 32 appends produced 31 merges. Five runs supplied median costs and paired cumulative savings. [Adjacent dyadic blocks](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L311) · [Carry total](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L340) · [Strict bound](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L369) · [Forest checks](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L233)

| Initial $N$ | Cold build | Dense step | Append + carries + query | First measured cumulative win |
|---:|---:|---:|---:|---:|
| 4,096 | 19.204 ms | 3.202 ms | 0.310 ms | **7 tokens** |
| 16,384 | 83.392 ms | 12.405 ms | 0.318 ms | **7 tokens** |
| 65,536 | 334.053 ms | 51.070 ms | 0.322 ms | **7 tokens** |

At 16K the paired saving after the cold build was −10.990 ms at six tokens and +1.194 ms at seven. The Python run checks the first winning integer from the recorded step costs. The historical 16K root-only model gives eight tokens. [Fixed-cost thresholds](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L253) · [Growing-prefix criterion](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L387)

### 45 · The NoPE-192 × RoPE-64 kernel and its output certificate

Split the **prepared** dot on the same visible key. Write $a_j=e^{u_N^\top k_{Nj}}$, $b_j=e^{u_R^\top k_{Rj}}$. Then $w_j=a_jb_j$ exactly. If $\widehat a_j=a_j(1+d_1)$ and $\widehat b_j=b_j(1+d_2)$ with $|d_k|\le\varepsilon_k$, the relative discrepancy is $|d_1+d_2+d_1d_2|$. Its sharp upper bound is **$\varepsilon_1+\varepsilon_2+\varepsilon_1\varepsilon_2$**, attained when both errors take their upper endpoints. [Per-key factorization](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L40) · [Product bound](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L47) · [Attainment](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L61)

For $0\le\varepsilon_k<1$, retain the two joint endpoints $l=(1-\varepsilon_1)(1-\varepsilon_2)$ and $h=(1+\varepsilon_1)(1+\varepsilon_2)$. For a coordinate with value range $D$ the sharp **normalized** bound is

$$
|\widehat y-y|\le D\,\tau(l,h),\qquad
\tau(l,h)=\frac{\sqrt h-\sqrt l}{\sqrt h+\sqrt l}.
$$

Two keys with masses $\sqrt h,\sqrt l$, approximate-to-true weight ratios $l,h$ and values $0,D$ attain it. The rational test checks every endpoint choice for four keys, then attains $\tau=1/2$ on two. Positive block-specific scales must multiply mass and value sums before combining tiles. [Sharp mean bound](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L67) · [Scaled block readout](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1960) · [Exact split and normalization checks](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L265)

### 45 · Which rotary pairs can be frozen?

For $L$ contiguous text positions, use their real midpoint $c$ and half-width $H=(L-1)/2$. Pair $t\in\{0,\ldots,31\}$ rotates at $\omega_t=\beta^{-t/32}$ for base $\beta$. Its relative displacement at phase $\phi$ is the chord $2|\sin(\phi/2)|$. Throughout the centered interval the chord stays below or equal to $\eta$ precisely when $H\omega_t\le 2\arcsin(\eta/2)$ for $0<\eta<2$. At $\eta=0.10$ the same test is exact on integer tokens. With step $\omega_t\le1$, the first sampled angle exceeding the cutoff lies within the failing arc. The experiment certifies the endpoints rationally and independently enumerates the tokens. [Continuous cutoff](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L227) · [Sampled cutoff](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L249) · [Enumeration](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L293)

| Base, 32 pairs | Quasi-static at $L=64$ | At $L=512$ | At $L=4096$ |
|---|---:|---:|---:|
| $10^4$ | 12 | 4 | **0** |
| $10^7$, Llaminar QFN metadata fixture | **20** | **16** | **12** |

Multiplying both prepared complex pairs by $e^{-\mathrm i c\omega_t}$ demodulates exactly. Their dot now uses phases $(i-c)\omega_t$ and $(j-c)\omega_t$. Freezing drops the latter key rotation on a slow set $S$. Its logit cost is at most $\sum_{t\in S}d_t\lVert u_t\rVert\lVert k_{jt}\rVert\le\eta\lVert u_S\rVert\lVert k_{jS}\rVert$, where $d_t$ bounds that pair's chord. An established logit budget $\gamma$ expands a projected weight-ratio interval $[l,h]$ to $[le^{-\gamma},he^\gamma]$. [Exact demodulation](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L292) · [Frozen-band displacement](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L319) · [Ratio transport](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1563)

A single pair has the Fourier expansion of $e^{r\cos\phi}$ with coefficients $I_{|m|}(r)$. Truncation at $|m|\le M$ has uniform absolute error $2\sum_{m>M}I_m(r)$, attained at phase zero. At fixed frequency $z=e^{\mathrm i m\omega_t}$, a key-side payload $x_j$ has the exact oscillator prefix $H_i=zH_{i-1}+x_i=\sum_{j=0}^iz^{i-j}x_j$, $H_{-1}=0$. A varying amplitude $I_{|m|}(\lVert u_{it}\rVert\lVert k_{jt}\rVert)$ still couples query and key and needs its own separated representation. [Harmonic truncation](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L436) · [Prefix recurrence](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L498) · [Gaussian-rational rotations and prefix checks](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L350)

At **base $10^4$**, $\omega_t=10^{-t/8}$, hence **$10\omega_{t+8}=\omega_t$** for all 24 in-range index pairs. For a single sampled lag and stationary coefficients, group the indices by $t\bmod8$. A class of $q$ pairs gives $(2M+1)^q$ distinct decimal digit sums for $M\le4$ and $1+2M(10^q-1)/9$ for $M\ge5$. The eight class counts multiply. The class powers are rationally independent and their algebraic differences cannot equal a nonzero multiple of $2\pi$. This describes exactly when signed harmonics can share one oscillator. [Sampled mode count and regrouping](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1331) · [Exact frequency identity](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L320)

### 45 · Query-span compression and certified cross approximation

If prepared queries in a visible rectangle have the form $u_i=Ua_i$ with $s$ basis directions, project each key once. Then $u_i^\top k_j=a_i^\top(U^\top k_j)$, and any shifted degree-$p$ polynomial in the dot separates through at most $\binom{s+p}{p}$ key monomials. Each feature stores one FP32 mass and 256 FP32 value sums, or 1,028 B per KV owner. [Projection identity](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1525) · [Rectangular factorization](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1532) · [Exact feature and byte counts](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L428)

| Prepared query family | Degree | Features | Packed bytes per owner | Copies in 48 KiB / 64 KiB |
|---|---:|---:|---:|---:|
| Unrestricted in 16 dimensions | 8 | 735,471 | 756,064,188 (756.1 MB) | 0 / 0 |
| Two-dimensional span | 8 | 45 | 46,260 | 1 / 1 |
| One direction | 16 | **17** | **17,476** | **2 / 3** |

The two-dimensional basis reduces the feature count **16,343.8×**. The directional Chebyshev state fits twice in the specified RTX 3090 48 KiB SMEM budget and three times in 64 KiB LDS, before staging and other storage. To certify accuracy, suppose $|z|\le B$ and $|P(z)-e^z|\le d_P$. The lifted polynomial $P+d_P$ gives ratios in $[1,1+2e^Bd_P]$ with the same features. For an exact span at $B=3$, the reported bounds per unit value range are $0.00312$ for the 45-feature state and $6.88\times10^{-11}$ for the 17-feature state on a single direction. An approximate span must additionally enclose the omitted perpendicular dot and restore the row/block scale. [Packed state limits](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1605) · [Positive lift and output error](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1577) · [Directional perturbation](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1563)

**Adaptive cross approximation (ACA).** For the positive rectangular kernel $K$, a nonzero residual pivot gives $R\gets R-R_{:j}R_{i:}/R_{ij}$, eliminating its row and column. If $K_{I,J}$ is invertible of order $\operatorname{rank}K$, the skeleton $K_{:,J}K_{I,J}^{-1}K_{I,:}$ is exact. To accept an approximate skeleton $\widehat K$, check $|\widehat K_{ij}-K_{ij}|\le eK_{ij}$ everywhere, or certify $\lVert\widehat K-K\rVert_2\le e\,d_{\min}$ with a positive entry floor $d_{\min}\le\min K_{ij}$. For $e<1$ the normalized row error is at most $D\tau(1-e,1+e)$. In the separate $80\times96$ tile study, full-pivot ACA used 27 features at logit rank two, $B=4$ and relative tolerance $10^{-3}$. Pivot search and a full residual scan can each cost a pass over the rectangle. [Cross-skeleton theorem](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1616) · [Tile residual certificate](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1658) · [Build and verification charges](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1960)

### 46 · Gibbs-centered bilinear tiles

On a visible query/key rectangle choose a query anchor $a$. Put $\beta_j=e^{a^\top k_j}$, $W_J=\sum_{j\in J}\beta_j>0$, and form the Gibbs key and value centroids $b=\sum_J\beta_jk_j/W_J$, $c=\sum_J\beta_jv_j/W_J$. For $x_i=u_i-a$, let $\alpha_i=e^{x_i^\top b}$ and $\delta_{ij}=x_i^\top(k_j-b)$. Bilinearity gives the exact factorization and both cancellations

$$
\exp(u_i^\top k_j)=\alpha_i\beta_j\exp(\delta_{ij}),\qquad
\sum_J\beta_j\delta_{ij}=0,\qquad \sum_J\beta_j(v_j-c)=0 .
$$

For $g\ge\max_J|\delta_{ij}|$, $l_i=\alpha_iW_J$ and $D_\ell=\max_J|v_{j\ell}-c_\ell|$, summing the tangent and secant against $\beta_j$ gives

$$
l_i\le Z_{i,J}\le l_i\cosh g,\qquad
|A_{i,J,\ell}-c_\ell Z_{i,J}|\le l_iD_\ell\sinh g .
$$

Use the Track 41 ball, box and projected/complement guards on **both displacements** $x_i,k_j-b$. Emit midpoint mass $\widehat Z=l_i(1+\cosh g)/2$ and numerator $c\widehat Z$. With global value range $S_\ell$, $D_\ell\sinh g+S_\ell(\cosh g-1)/2\le\epsilon$ suffices locally. The budgets pool over disjoint rectangles and exact contributions. [Factorization](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L40) · [Weighted cancellation](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L57) · [Mass sandwich](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L150) · [Centered values](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L101) · [Pooled gate](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L186)

If query and key deviations are each $O(h)$, the residual is $O(h^2)$, the relative mass width is $O(h^4)$ and the centered-value term is generally $O(h^2)$. If the old radius is $16g$ and the new radius is $g>0$, the change shrinks **relative secant width** by more than **256×**. At $g=\ln2$ the exact ratio $(\cosh(16g)-1)/(\cosh g-1)$ is $4294836225/32768$. The experiment checks factorization, both cancellations and both bounds in **648 rational Gibbs cases**. It separately checks **7,443 arithmetic-anchor drift enclosures**. [Sixteenfold radius change](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L128) · [Exact Gibbs census](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L484) · [Drift census](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L510)

### 46 · Whitney FMM, online readout and fixed-anchor prefixes

For $N=2^L$, put each strict causal pair in the right-child × left-child tile of its smallest common dyadic ancestor. Take the $N$ diagonal terms exactly. At side $m=2^s$ there are $N/(2m)$ rectangles. Thus the strict triangle has $N-1$ tiles and total side incidence $N\log_2 N$. A Gibbs pass builds $(W_J,b,c)$ for the chosen $(a,J)$. An accepted tile uses one shared value vector and one midpoint coefficient per head-row. Replaying a rejected tile costs $12m^2$ main head/key pairs. The fresh-pass implementation with sketch rank $r$ costs $O(12N(dr+d_v)\log N)$ on all-accepted prefixes. Section 3 gives the matching harmonic obstruction for fresh side work. [Unique Whitney tile](../MLResearch/GQAAdjacentFieldTransfers.lean#L101) · [Side count](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L139) · [Exact residual-zero tile](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L169) · [Replay accounting](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L709)

An **online** Gibbs-centered fast multipole method (FMM) on these tiles can fix $a$ from already-visible queries when the left key block is available, then test each incoming head-row with a prefix-stable decision. Earlier estimates are independent of later query rows. The deterministic stationary-sibling fixture checks every prefix. At 16K its clustered guard rejected **0/16,383** tiles, the key-only Track 41 tree replayed **16,383/16,384** rows, and separating the sibling directions forced 8,191 tile replays. [Per-head mass factors](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L359) · [Tile probe](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L624) · [Dense comparisons at every prefix](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L735)

**Separate CPU NumPy FP64 pilot.** On the clustered gapped-spectrum fixture, the Whitney pilot used an **offline** block mean over queries and a common decision over the tile. Track 41 replayed 16,383 of 16,384 rows in that same comparison. The prefix pilot kept one query anchor fixed. Both timed one owner on a Ryzen 7 4700U, with one OpenBLAS thread, a supplied rank-16 basis, all 12 sibling heads and materialized width-256 outputs. The rows below have independently timed dense comparators.

| $N=16{,}384$, clustered gapped fixture | Dense | Track 41 | Track 46 | Dense / Track 46 | Rejections | Max coordinate error |
|---|---:|---:|---:|---:|---|---:|
| Whitney prefill | 55.443 s | 54.348 s | **4.961 s** | **11.17×** | 0 tiles | $3.27\times10^{-5}$ |
| Fixed-anchor prefix | 45.690 s | — | **1.387 s** | **32.95×** | 0 prefixes | $5.34\times10^{-5}$ |

**Strictly linear accepted path.** Fix $a$ once, for example at the mean of the twelve position-zero queries. When key $j$ arrives, add $\beta_j[1,k_j,v_j]$ to the prefix moments. Their ratios give $b_i,c_i$. Updated coordinate extrema and fixed-origin radii bound the translated key radius, for example $R_i\le\max_{j\le i}\lVert k_j\rVert+\lVert b_i\rVert$. Treat the whole prefix as one block. Each sibling can emit $c_i$ if $D_{i\ell}\sinh(g_{ih})\le\epsilon$ in every coordinate, since its true mass is at least $\alpha_{ih}W_i$. At fixed head count and sketch rank, one update per key and one test per head cost **$O(Nd)$** for $d_v=d$, including materialization. On the pilot, the largest bound was $3.50\times10^{-4}$ at tolerance $10^{-3}$. At these fixed head counts and $d_v=d$, dense replay adds $O(d\sum_{i\in\mathrm{failed}}(i+1))$ work. [One-term moment update](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L352) · [Linear prefix state](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L665) · [Independent moment and output checks](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L741)

## 2. Direct Implementation Wins & Soundness Audits Over Llaminar (b175b9e5)

The implementation baseline is **llaminar/llaminar at `b175b9e5d2b7643b18d6664db358e2bd9be90da0`**. In its QFN reference, four width-128 index queries score complete four-token pools with separate weights. The selector keeps up to 512 pools, then appends the incomplete suffix. At visibility $v$ this gives $4\min(\lfloor v/4\rfloor,512)+(v\bmod4)$ live positions. The native GPU path takes every ID through $v=2051$. At $v=2052$ it takes 2,048. The research operator in §1 still includes every visible key in its error budget. The timings in §1 compare full-prefix implementations. A native selected-QSA speedup requires a separate benchmark. [Reference index projections and pooling](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L360-L370) · [Reference selection](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L382-L395) · [GPU identity region](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L295-L303) · [GPU selected count](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L329-L343)

### 44 · Share the peel and forest at the KV owner

The main GPU partition maps the global query head to its owner by integer division by 12. It resolves logical KV positions, reads the effective key through the chosen cache codec, reduces the signed dot and applies $1/16$. This gives a natural place to share block geometry, exact outlier IDs and $M$ across siblings. Each head still needs its own outlier weights and dipole contraction. The indexer's pooled ReLU score measures a different vector in a different space. It cannot certify the surviving main-key residual radius. A full-prefix path needs access to the effective KV for every position it might replay. [Owner and logical mapping](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L805-L833) · [Main key and score](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L869-L880) · [Separate index score](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L229-L258) · [Peel guard](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L67)

The reference appends prepared keys and values to its cache. The GPU commit path computes the surviving partial quartet from the accepted row count and the prior prefix. A serving forest must publish roots for the same logical prefix, preserving prior roots across speculative appends that can be rejected. A stale root would count a rejected token even if its error radius were sound. [Main cache publication](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L371-L379) · [Acceptance and partial suffix](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L1216-L1235) · [Carry invariant](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L331)

### 45 · Use the model's rotary base and budget the actual tile

The Python reference reads `qwen4exp.rope.freq_base` from metadata. It builds 32 inverse frequencies, pairs lanes $t$ and $t+32$ in the first 64 lanes, and passes lanes 64–255 through. The QFN metadata **test fixture** sets `qwen4exp.rope.freq_base` to **10,000,000**. This identifies the $20/16/12$ row in §1 for that fixture. Selecting the $12/4/0$ row or using its eight-index decimal alias requires an actual $10^4$ schedule. [Metadata read](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L218-L222) · [Half-split rotation](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L257-L266) · [Fixture base and sections](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/tests/v2/unit/models/qwen4exp/Qwen4ExpMetadataFixture.h#L65-L67) · [Cutoff theorem](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L227)

| Device budget | Standalone conclusion | Existing allocation at the pin | Consequence on that path |
|---|---|---|---|
| RTX 3090, 48 KiB SMEM | Two 17-feature states occupy 34,952 B. One 45-feature state occupies 46,260 B. | The CUDA selected-attention kernel groups four or six siblings. Its double buffer takes 18,432 B before shared Q and probabilities. | Two directional states plus that buffer need 53,384 B. A 45-feature state plus the buffer needs 64,692 B. Both exceed this carveout. |
| MI50 / 7900 XTX, 64 KiB LDS | Three directional states occupy 52,428 B. One 45-feature state leaves 19,276 B. | The cited ROCm tile declares 36,864 B of LDS. | The remaining 28,672 B can hold one directional state. Two directional states or one 45-feature state exceed the remaining space. |

The capacity test is per live owner and buffer. Actual residency also depends on the other arrays, registers and launch geometry. The CUDA path rounds scaled Q to half and stores scaled probabilities in half while reducing the denominator in FP32. A word-level claim for the final gated context would require enclosures for those casts, reductions and the downstream sigmoid. [CUDA grouping](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAQwenSparseFP16Attention.cuh#L427-L447) · [CUDA shared arrays](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAQwenSparseFP16Attention.cuh#L473-L478) · [ROCm shared arrays](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L939-L943) · [Scaled Q](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAQwenSparseFP16Attention.cuh#L480-L490) · [Probability and denominator](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAQwenSparseFP16Attention.cuh#L594-L607) · [Reference gate](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L396-L402)

### 46 · Reuse tilted moments and charge rejected area against GPU rooflines

A positive Gibbs moment belongs to the pair $(a,J)$. With fixed $a$ the main owner's append can update mass, key and value moments once for twelve sibling readouts. With a fresh $a$ per tile the implementation must rebuild those tilted moments, restore each row's scale, and charge each failed rectangle at its full area. The reference computes probabilities and values on selected IDs per head. Replacing that operation with a certified full-prefix readout changes the long-row target. [Main grouped readout](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L396-L402) · [Fixed-anchor update](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L352) · [Shared decode](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L359)

Track 49 models the **whole attention sublayer** on one card, including projections, state construction, tile reads and readouts. Under its zero-replay **compact Fenwick** schedule, the modeled tiled-dense / compact ratios are as follows. The model separately prices a four-feature Whitney schedule. The Track 44 and 46 wall times in §1 come from independent CPU pilots. [Track 49 GPU rooflines](qfn_gqa_discovery_entropy_and_roofline.md#49--tiled-dense-prefill-compact-prefill-and-the-exact-replay-threshold) · [Stage costs and card inputs](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L896) · [Sublayer accounting](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L920) · [Checked scenarios](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L1000)

| Track 49 hardware scenario | Dense query tile | $N=16{,}384$ | $N=262{,}144$ | Read / mixed bandwidth used |
|---|---:|---:|---:|---:|
| MI50, gfx906 | 16 | 2.85× | 31.0× | 876.8 / 661.5 GB/s |
| 7900 XTX, gfx1100 | 16 | 2.40× | 25.5× | 960 / 960 GB/s |
| RTX 3090, sm_86 | 32 | 2.17× | 22.7× | 873.8 / 801.7 GB/s |

The pin provides per-card MI50 and RTX 3090 calibration. For the XTX, Track 49 uses peak bandwidth for both traffic mixes. Attributing any of these ratios to Gibbs centering would require pricing its own geometry, materialized readouts and exact replay. [Pinned MI50 microbenchmarks](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CODEBOOK_AWARE_ROOFLINE.md#L9-L12) · [Pinned RTX 3090 microbenchmarks](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md#L11-L17) · [Pinned XTX bandwidth](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-01/ARCHITECTURE_EXECUTION_SCENARIOS.md#L969-L974) · [Area-weighted replay model](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L971)

## 3. Honestly Refuted / Narrowed Ideas

### 44 · A slot, a slope and a warm root each have a failure case

- **A stale center breaks the Jensen floor.** Peel 3 from $(0,0,3)$ at $u=1$. The old mean is 1, so the two remaining centered logits sum to $-2$. The claimed floor $2e$ exceeds the true core mass 2. Recentering at zero makes both endpoints 2. [Exact witness](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L101) · [Experiment](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L166)
- **$m+1$ orthogonal needles defeat every top-$m$ peel.** Take $m+1$ zero keys and $4\sqrt{m+1}\,e_i$ for $m+1$ residual axes. The unit query $\sum_i e_i/\sqrt{m+1}$ sees logits 0 and 4 after any $m$ removals. Every center therefore has radius at least 2. With value range one the mass charge alone is $(\cosh2-1)/2>1$. [Survivors and radius](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L111) · [Exhaustive small peels](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L174)
- **Wide values can give zero dipole gain.** For keys $(-1,0,1)$ and values $(1,-2,1)$ the mixed moment is zero, key energy is 2 and the least-squares slope vanishes. The true centered numerator is $2(\cosh u-1)$ while the fitted correction vanishes and both gates coincide. In the independent wide-value pilot, finite-block sample correlations sometimes helped, but forcing the rank-16 dipole **worsened 894 → 993** replay rows. Taking the smaller certified budget gave 718. [Zero-covariance witness](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L300) · [Equal rejecting gates](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L220)
- **Cold decode must earn back the build.** For build $B$ and per-step costs $D>S$, write $T^*=B/(D-S)$. A strict win needs $T>T^*$, so the first winning integer is $\lfloor T^*\rfloor+1$. For varying costs it needs $\sum_{i=1}^T(D_i-S_i)>B$. At the historical 16K costs the threshold is $85.688/(12.078-0.296)=7.273$ tokens. An already-built root answers a different timing question. [Fixed horizon](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L381) · [Growing horizon](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L387) · [Integer checks](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L253)

### 45 · Exact identities that rule out general low-rank shortcuts

- **Independent prefix sums introduce cross-key terms.** The mass uses $\sum_j a_jb_j$. Multiplying two prefix sums adds $\sum_{j\ne k}a_jb_k$ even for constant values. Direct multiplication of two separated feature maps can require their tensor product. [Split witness](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L265)
- **Independent phases multiply ranks.** With $J$ independent angular pairs of positive amplitude and truncation $-M,\ldots,M$, the product-torus kernel has exact separation rank $(2M+1)^J$. Its Fourier matrix on a tensor grid has that many nonzero diagonal entries in Fourier coordinates. At $M=1$, 20 fast pairs already give $3^{20}=3,486,784,401$ modes. The sampled single-lag aliases in §1 have additional stationarity assumptions. At base $10^4$ and $L=4096$, **zero** of the 32 pairs meet the 10% freezing tolerance. [Exact torus rank](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L576) · [Grid rank tests](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L375) · [Cutoff checks](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L301)
- **Additive coordinate exponentials miss the mixed term.** For two coordinate products $s=u_1x_1$, $t=u_2x_2$, the discrepancy $e^{s+t}-e^s-e^t+1$ equals $(e^{u_1x_1}-1)(e^{u_2x_2}-1)$. The four-corner mixed difference vanishes for every additive approximant. Its minimax uniform error on $[0,a]\times[0,b]$ is exactly $(e^a-1)(e^b-1)/4$, attained by centering both exponential factors at their endpoint midpoints. [Cross term](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1395) · [Minimax box](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1402) · [Rational corners](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L398)
- **Even rank-one logits can have full exponential rank.** Take $q_i=i$ and distinct scalar keys $k_j$. Then $e^{q_i k_j}=(e^{k_j})^i$ is an exponential Vandermonde matrix with nonzero determinant and **rank $n$**. Rescaling distinct keys preserves this obstruction on a bounded logit interval. [Vandermonde theorem](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1553) · [Exact determinants](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L474)

**Hypercube lower bound for approximate rank.** On $x,y\in\{\pm1\}^r$ set $z=(B/r)x^\top y$. The exponential matrix is the $r$-fold tensor power of the two-point Gibbs matrix. Relative to its largest singular value, degree $j$ has singular value $\tanh(B/r)^j$ with multiplicity $\binom rj$. A $10^{-3}$ relative error at **every entry** implies a $10^{-3}$ relative Frobenius bound. The discarded spectral energy therefore gives the following necessary feature counts for **any** separated approximation on this instance. The cube can occupy disjoint query and key blocks of the causal triangle. [Walsh spectrum and proved floors](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1942) · [Rational brackets](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L440)

| Logit rank $r$ | $B=1$ | $B=2$ | $B=3$ | $B=4$ |
|---:|---:|---:|---:|---:|
| 8 | **≥145** | ≥219 | ≥251 | ≥255 |
| 16 | **≥687** | ≥5,566 | ≥14,257 | **≥26,240** |

### 46 · Centering, rejection area and prefix stability

- **An arithmetic centroid can overstate the Gibbs floor.** For keys $(-1,1)$, $a=\ln2$ and $u=0$, arithmetic centering gives $b=0$, $\alpha=1$ and $W_J=1/2+2=5/2$. The true mass is 2. The Gibbs centroid $b=3/5$ restores cancellation. For an arithmetically centered residual $|x_j|\le g$ and tilt ratio $\beta_{\max}/\beta_{\min}\le e^{2\eta}$, the tilted mean can drift by $g\tanh\eta$. Its exponential mean lies in $[e^{-g\tanh\eta},\,\cosh g+\tanh\eta\sinh g]$. [arithmetic_fails](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L134) · [Weighted drift](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L221) · [7,443 exact enclosures](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L510)
- **Clustering must cover all twelve siblings for the shared gate.** Twelve independent, time-stationary sibling directions rejected all 511 nonsingleton tiles at 1,024 on the periodic control. For $n$ orthonormal directions the squared distance to their common mean is $1-1/n$. More generally a uniform residual guard $g$ implies $|(u_1-u_2)^\top(k_1-k_2)|\le4g$ for any four entries, independently of the anchors. The signed-axis isotropic test violates this constraint at $g=1/4$ with probability $13/32$ per independent quadruple. [Orthonormal obstruction](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L267) · [Mixed-difference guard](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L291) · [Isotropic census](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L566)
- **Rejected area dominates runtime.** At 16,384 on the moderately clustered pilot, only **28 of 16,383** tiles failed. They contained **127,897,600** position pairs, **95.30%** of the strict triangle. The full prefill took 48.552 s including probes and readout against 51.902 s dense. On the i.i.d. isotropic control every nonsingleton fell back to dense, covering 134,201,344 pairs. The pilot took 48.408 s against 48.498 s dense. The fixed-anchor variant rejected **759/1,024** prefixes on moderate clustering and 1,023/1,024 on the isotropic control. A few long failed prefixes can restore quadratic prefill work. [Rejected tile area in the deterministic control](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L709) · [Prefix certificate](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L101)
- **An offline query mean can leak future information.** Take keys and values $(-1,1)$. Hold the first query at zero and move a later query from zero to $2t$. Their block mean changes from zero to $t$ and the first approximate block readout changes from zero to $\tanh t$. Both can pass for small $t$. Online serving requires prefix-stable anchors **and** prefix-stable acceptance decisions for earlier rows. The fixed position-zero anchor has this property with running prefix bounds. [Tilted value update](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L352) · [Shared normalized readout](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L359)

**Fresh unmasked rectangles have a harmonic lower bound.** Give each strict causal pair $(i,j)$ weight $1/(i-j)$. Summing by lag gives the exact triangle weight

$$
\sum_{i>j}\frac1{i-j}=\sum_{d=1}^{N-1}\frac{N-d}{d}=N(H_N-1),
\qquad H_N=\sum_{d=1}^{N}\frac1d .
$$

In a wholly visible strict rectangle with $a$ rows and $b$ keys, order each side outwards from the cut. At offsets $p,q$ the distance is at least $p+q+1$. The part with $q\le p$ contributes at most one per row and the part with $p<q$ at most one per column. The tile therefore carries weight at most $a+b$, including for noncontiguous index sets. Adding over **any cover**, even with overlap, forces $\sum_{\rm tiles}(a+b)\ge N(H_N-1)=\Omega(N\log N)$. Thus any unmasked schedule that pays fresh work for both sides of each rectangle incurs this lower bound. Fixed-anchor prefix moments escape it by updating the same summary across rows. Lean proves the rectangle inequality for every $a,b$. The exact Python check covers 3,084 rectangles and checks the full-triangle identity. [Harmonic rectangle](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L331) · [Exact finite checks](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L541) · [Cross-prefix reuse](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L352)

## 4. Machine-Checked Lean 4 Proof Inventory (84 Public Theorems)

Each link opens the theorem declaration. The inventory counts the 28 public theorems in each module. Private proof helpers and definitions are outside this count.

### 44 · GQAOutlierPeelDipoleAndStreamingTree (28)

| Public theorem | Verified result |
|---|---|
| [topm_partition](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L37) | Ranked distinct eligible IDs split into a top set of size $\min(m,n)$ and a disjoint remainder. Every selected score dominates every remaining score. |
| [peel_sums](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L53) | Adding the exact outlier and core sums recovers the original mass and weighted numerator. |
| [recenter](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L59) | Subtracting the arithmetic mean of a nonempty core makes each coordinate sum zero. |
| [peel_guard](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L67) | The minimum of the ambient ball, ambient box and projected/complement bounds encloses each core logit. |
| [peel_mass](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L75) | Exact outlier mass translates both endpoints of the centered core's secant interval. |
| [threshold_count](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L83) | At positive threshold $\theta$, the number selected with score at least $\theta$ is bounded by total squared score divided by $\theta^2$. |
| [parseval_sum](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L93) | An orthonormal-row projection splits total squared key energy into projected and residual energies. |
| [stale_center](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L101) | Peeling 3 from $(0,0,3)$ leaves centered sum $-2$ at the old mean and true mass below its claimed floor. |
| [needle_survivor](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L111) | Removing at most $m$ IDs from two families of size $m+1$ leaves a member of each. Logits 0 and 4 force radius at least 2 about any center. |
| [residual_mean](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L128) | Subtracting a zero-sum fit from centered values leaves zero-sum residuals. |
| [dipole_identity](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L138) | The exact centered numerator splits into a mixed first moment, an exponential remainder on the fit and a weighted residual. |
| [mixed_contract](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L158) | Contracting a slope row, the projected-to-ambient mixed moment and the query equals the tokenwise dipole sum. |
| [rank_one_fold](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L171) | A rank-one slope folds the mixed moment into one ambient vector shared by its output coefficients. |
| [remainder_chord](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L180) | On a positive-radius symmetric interval, $e^t-1-t$ is nonnegative and bounded by its endpoint-exact chord. |
| [sinh_ge](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L196) | For $r\ge0$, $\sinh r\ge r$. |
| [sharp_rem](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L210) | On $[-r,r]$ the tangent remainder is bounded in absolute value by $e^r-1-r$, its value at the right endpoint. |
| [zero_sum_half_range](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L223) | Centered multipliers of magnitude at most $D$ against weights in $[L,U]$ give absolute sum at most $nD(U-L)/2$. |
| [dipole_error](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L244) | The corrected centered numerator costs at most $na[G(e^\rho-1-\rho)/2+F\sinh\rho]$ in absolute error. |
| [pooled_dipole_gate](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L271) | Local residual and mass budgets certify the normalized dipole output when the candidate denominator covers a positive sum of floors. |
| [zero_cov_witness](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L300) | Keys $(-1,0,1)$ and values $(1,-2,1)$ have zero mixed moment and positive key energy. The exponential numerator is $2(\cosh u-1)$. |
| [merge_tiles](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L311) | Adjacent equal-size dyadic intervals are disjoint, have the stated side length and unite to form their parent. |
| [legendre2](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L325) | The binary valuation of $n!$ plus the population count of $n$ equals $n$. |
| [carry_step](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L331) | The merges on append $n+1$ plus the new root count equal one plus the old root count. |
| [carry_total](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L340) | Merges across $T$ appends plus $p(N+T)$ equal $T+p(N)$. |
| [pop_lower_value](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L351) | An integer with $p(n)$ set bits satisfies $2^{p(n)}\le n+1$. |
| [strict_merges](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L369) | A positive horizon has strictly fewer than $T+\lfloor\log_2(N+T)\rfloor$ merges. |
| [horizon](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L381) | With $D>S$, building and streaming beats dense exactly when $T>B/(D-S)$. |
| [growing_horizon](../MLResearch/GQAOutlierPeelDipoleAndStreamingTree.lean#L387) | With varying step costs, a strict win is equivalent to cumulative step savings exceeding the build cost. |

### 45 · GQARoPEBandSplitAndSubExpKernel (28)

| Public theorem | Verified result |
|---|---|
| [split_exp_dot](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L40) | Splitting a finite dot across two bands factors its exponential into two weights on the same key. |
| [product_relative](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L47) | Two relative error budgets $e,f$ on nonnegative factors give a product error bound $e+f+ef$. |
| [product_relative_attained](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L61) | Taking the upper endpoint in both factors attains the product error bound. |
| [band_ratio_mean](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L67) | Two positive ratio intervals multiply. Their joint endpoints give the sharp normalized-mean bound, attained on two keys. |
| [midpoint_drift](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L87) | Angular offset about an interval midpoint is bounded by half its width times the nonnegative frequency. |
| [rotary_chord_linear](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L103) | Rotation moves a vector by the chord times its length, bounded by the absolute phase change times its length. |
| [continuous_band_cutoff](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L227) | The continuous chord test gives the first slow index and proves all six cutoffs for the two schedules at 10%. |
| [sampled_band_cutoff](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L249) | For frequency at most one and $2\arcsin(\eta/2)<\pi-1/2$, the sampled test is equivalent to the endpoint-angle criterion. |
| [center_demodulation](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L292) | A common inverse center rotation preserves the pair dot and shifts both phases to block-relative positions. |
| [freeze_band_logit](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L319) | Chord bounds control squared frozen-key displacement, the band dot error and enlargement of a key-cluster radius. |
| [harmonic_ellipse](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L351) | A Bernstein ellipse bound controls uniform error after truncating the harmonics of $e^{r\cos x}$. |
| [bessel_tail_factorial](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L436) | For $r<2(M+2)$, the first omitted Bessel term bounds the tail geometrically. The uniform error is attained at phase zero. |
| [oscillator_prefix_succ](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L498) | Advancing one position multiplies the previous complex prefix by its oscillator and adds the new payload. |
| [product_torus_rank](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L576) | The truncated positive-amplitude product on $J$ independent pairs has exact separation rank $(2M+1)^J$, also attained on a finite grid. |
| [sampled_product_modes](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1331) | The eight-step decimal frequency identity gives an exact distinct-mode count and a regrouping of the sampled lag sum. |
| [additive_cross_term](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1395) | The two-coordinate exponential mixed difference is the product of the two exponential increments. |
| [additive_minimax_box](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1402) | The minimax uniform additive error on $[0,a]\times[0,b]$ is exactly $(e^a-1)(e^b-1)/4$. |
| [additive_pure_power_error](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1496) | On an $\ell_1$ ball the $1+rp$ pure Taylor features attain their sharp absolute error at equal positive coordinates. |
| [query_span_contract](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1525) | Expressing a query in a common span transfers each basis dot to the key side. |
| [projected_polynomial_rank](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1532) | On an $m\times n$ rectangle a shifted degree-$p$ polynomial in an $s$-dimensional query span has rank at most $\min(m,n,\binom{s+p}{p})$. |
| [rank_one_logit_full_exp](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1553) | Exponentiating scalar logits at consecutive integer queries and distinct keys yields a Vandermonde matrix of rank $n$. |
| [directional_relative](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1563) | A one-direction degree-$p$ map has $p+1$ features. A logit residual bounded by $\gamma$ rescales ratio endpoints by $e^{\mp\gamma}$. |
| [positive_lift_output](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1577) | Adding uniform error $d_P$ makes polynomial weights positive, with upper ratio $1+2e^Bd_P$ and a normalized output bound. |
| [packed_state_limits](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1605) | The packed byte products yield 47 and 63 feature slots, or two and three complete degree-16 directional states. |
| [aca_cross_skeleton](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1616) | A nonzero ACA pivot eliminates its row and column. An invertible minor spanning the matrix rank gives exact skeleton reconstruction. |
| [tile_residual_certificate](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1658) | A uniform relative entry enclosure or an operator-norm residual scaled by an entry floor certifies each normalized row. |
| [hypercube_rank_floor](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1942) | Walsh diagonalization and a clipped spectral-energy inequality prove all eight necessary ranks at relative entry tolerance $10^{-3}$. |
| [whitney_band_output](../MLResearch/GQARoPEBandSplitAndSubExpKernel.lean#L1960) | Restoring positive block scales preserves the normalized ratio certificate. Build and verification costs add to dyadic contraction work. |

### 46 · GQACenteredBilinearWhitneyFMM (28)

| Public theorem | Verified result |
|---|---|
| [centered_dot](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L34) | Arbitrary query and key anchors split a dot into a row term, a key term and a bilinear residual. |
| [exp_factor](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L40) | The kernel entry is exactly the product of the row factor, the key tilt and the residual exponential. |
| [weight_pos](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L46) | A nonempty finite block has strictly positive Gibbs mass. |
| [centroid](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L51) | Subtracting the weighted centroid cancels a coordinate's weighted first moment for nonzero total weight. |
| [dot_zero](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L57) | Coordinatewise weighted cancellation gives zero weighted residual dot in every query direction. |
| [lower](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L69) | A nonnegative tilt and zero weighted residual mean give a mass floor by the exponential tangent. |
| [upper](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L77) | The same cancellation removes the slope of the exponential secant, bounding tilted mass by total tilt times $\cosh g$. |
| [midpoint](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L95) | The mass midpoint's absolute error is bounded by half the secant interval width. |
| [value_bound](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L101) | A centered value coordinate of radius $D$ has weighted numerator deviation at most $W_JD\sinh g$ before row scaling. |
| [gain16](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L128) | For $g>0$, $\cosh(16g)-1>256(\cosh g-1)$. |
| [arithmetic_fails](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L134) | The opposite-key witness has true mass $2<e^{\ln2}+e^{-\ln2}=5/2$. |
| [side_work](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L139) | Summing both sides of all equal-side dyadic Whitney tiles gives $2^L L$. |
| [scaled_mass](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L150) | A nonnegative row factor scales both ends of the centered Gibbs mass sandwich. |
| [guarded](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L161) | The ambient ball, box and projected/complement minimum encloses the bilinear residual logit. |
| [tile_exact](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L169) | With every bilinear residual zero, the shared tilted mass and numerator times the row factor are exact. |
| [pooled_gate](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L186) | Local residuals bounded by $\epsilon$ times their floors give total normalized error at most $\epsilon$ when true mass covers the floors. |
| [local_residual](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L197) | A block's pooled residual is bounded by its centered numerator error plus its mass error times its center-to-output distance bound. |
| [plain_zero_pass](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L209) | Two unweighted zero-mean logits yield a secant certificate at the sum of their radii. |
| [weighted_drift](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L221) | Under weight ratio at most $e^{2\eta}$, the tilted mean of a zero-unweighted-mean residual of radius $g$ is at most $g\tanh\eta$ in magnitude. |
| [plain_stats_insufficient](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L250) | Two key lists agree in count, sum, extrema and radius, yet their tilted masses are $9/2$ and $5$. |
| [alternating_separation](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L261) | Alternating unit-sign keys have arithmetic-centered support $T$ at query $T\ge0$. Anchoring at the query cancels the residual. |
| [orthogonal_mean_distance](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L267) | Every member of an orthonormal family of size $n$ has squared distance $1-1/n$ from its mean. |
| [mixed_difference](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L283) | The four-corner mixed logit difference equals the dot of query and key differences for any anchors. |
| [mixed_guard](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L291) | A common radius $g$ on four residual logits bounds the anchor-independent mixed difference by $4g$ in magnitude. |
| [merged_incidence](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L306) | A linear bound on total side incidence bounds separately priced query and key work by the larger side price times that incidence bound. |
| [harmonic_rectangle](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L331) | The reciprocal-distance sum $\sum_{p<a,q<b}1/(p+q+1)$ is at most $a+b$. |
| [prefix_moment](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L352) | Inserting a fresh key adds one Gibbs-weighted payload to the fixed-anchor moment. |
| [shared_decode](../MLResearch/GQACenteredBilinearWhitneyFMM.lean#L359) | Each sibling's row factor distributes over the same shared key mass and value moment. |

## 5. Verification Transcript

### Repository-wide paranoid Lean gate

Lean 4.34.1 completed **3,639 build jobs** with warnings treated as errors. The linter passed. MLAudit verified **15,445 declarations across 74 modules** at `trustLevel=0`. The source inventory contains **2,019 public theorems**, including the 84 above. [Lake configuration](../lakefile.toml) · [Paranoid audit driver](../scripts/Audit.lean)

```sh
lake build --wfail
lake lint
lake test
awk '/^theorem / { n++ } END { printf "%d public theorems\n", n }' MLResearch/*.lean
```

```text
Build completed successfully (3639 jobs).
Running linter on specified modules: [MLResearch]
-- Linting passed for MLResearch.
MLAudit PASSED: 74 modules, 15445 declarations verified at trustLevel=0 (axioms ⊆ {propext, Classical.choice, Quot.sound}; 0 sorry/admit/unsafe/custom-axioms/overrides).
2019 public theorems
```

### Deterministic Python stdout

CPython 3.10.12 exited with status 0. The stdout below is **3,025 UTF-8 bytes, 43 lines** including the final LF. Its SHA-256 is `108f65c2cc2ffad762a1decb871583a752dbbe0b6a5c7c39b3acad647fab1f7f`. The command runs the standard-library checks with assertions enabled. The separate NumPy pilot timings appear in §1. [Experiment entry point](../qfn_gqa_peel_rope_and_whitney_fmm_experiments.py#L779)

```sh
python3 -B -Werror qfn_gqa_peel_rope_and_whitney_fmm_experiments.py
```

```text
QFN verification | Batch 16

Track 44. Outlier peeling, value dipoles and streaming trees
      N   replay old → new   nodes   core IDs     peeled FLOPs   dense/peel   old/peel
  1,024       511 → 0        9      1,525      426,147,824      15.66×     12.69×
  4,096     3,583 → 0       11      7,667    1,867,726,512      57.10×     57.16×
  16,384    15,871 → 0       13     32,241    8,040,258,928     212.16×    212.91×
  Stale (0,0,3) floor 2e > 2. Every peel of ≤ m IDs leaves radius ≥ 2 (m=0..4).
  Dipole WMu verified. Per-token fitted and residual budgets use (exp(r)−1−r)/2 and sinh(r).
  Orthogonal values have zero slope and 0% replay savings.
  Carries = T + popcount(N) − popcount(N+T). Cold crossover 7/7/7 tokens
  at 4K/16K/65K and 8 tokens for the historical 16K cost model.
PASS  Track 44

Track 45. RoPE band splitting and exponential kernels
  NoPE-192 × RoPE-64 | sharp relative error ε₁+ε₂+ε₁ε₂, normalized bound attained at τ=1/2.
  Quasi-static pairs at η=0.10       L=64     L=512    L=4096
      10,000                         12         4         0
  10,000,000                         20        16        12
  Base 10⁴ alias | 10 ω[t+8] = ω[t] for all 24 index pairs.
  Demodulation and complex oscillator agree exactly with direct sums.
  Independent 3-torus ranks 27 and 125 at M=1 and 2. At M=1, 20 fast pairs need 3²⁰ modes.
  Additive obstruction | corner difference 3, optimal uniform error 3/4.
  Rank-2 span | 735,471 → 45 features (16,343.8×), 756,064,188 → 46,260 B.
  Directional | 17 features, 17,476 B. RTX 3090 48 KiB SMEM fits 2 copies, 64 KiB LDS fits 3.
  Hypercube rank floor (relative error 10⁻³)     B=1      B=2      B=3      B=4
    r=8                                           145      219      251      255
    r=16                                          687    5,566   14,257   26,240
  Rank-one logits give full exponential Vandermonde rank at n=2, 5, 8.
PASS  Track 45

Track 46. Gibbs-centered bilinear Whitney FMM
  648 rational Gibbs cases. At g=ln 2 the 16-fold secant gain is 4294836225/32768 > 256.
  7,443 arithmetic-anchor drift enclosures. Arithmetic-center floor 5/2 > 2. Gibbs b=3/5.
  3,084 rectangles, weight ≤ a+b. Full triangle N(H_N−1), between N log₂N/2 and N log₂N.
  Isotropic mixed difference | Pr(|Δ|>4t)=13/32 at t=1/4. Pr(tile admits g≤t) ≤ (1−p)^s for s disjoint tests.
  Rational gapped prefill, 12 heads | clustered siblings and separated-sibling control
      N     tiles   side work   T41 rows replayed   rejected   prefix updates   control rejects / area
    256       255       1,024                 255          0              256       127 / 32,512
  1,024     1,023       5,120               1,023          0            1,024       511 / 523,264
  4,096     4,095      24,576               4,095          0            4,096     2,047 / 8,384,512
  16,384    16,383     114,688              16,383          0           16,384     8,191 / 134,201,344
PASS  Track 46
```
