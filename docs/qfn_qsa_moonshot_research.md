# Sparse-attention moonshots for QFN

## Overview and scientific method

QFN makes two distinct decisions. Its indexer ranks four-token pools by the sum of four rectified 128-dimensional query–key dots and selects up to 512 pools. Main attention then normalizes token weights over the selected history, with 12 query heads sharing each value bank. A valid index bound can save an exact key score while preserving every selected ID. A valid main-attention bound can save a value read if the resulting output error fits the row budget. [QFN operator and reference implementation](qfn_qsa_llaminar_implementation_plan.md#operator-contract)

We tested seven conjectures and banked four results. On a 65,536-key outlier fixture, Hadamard INT4 screening recovered the exact top-512 after pruning 48,001 keys. On a quartet with unknown weights, a stored mean reduced the error certificate roughly 200-fold. A per-head mass test eliminated 49.80% of shared value reads on a large-gap GQA fixture. An angular directory visited 12.30% of 16,384 keys on two planted-topic queries. The units differ across these results. Wall-clock gains on learned QFN histories remain an implementation question. [Reproducible experiment](../qfn_qsa_moonshot_experiments.py) · [Qualification plan](qfn_qsa_llaminar_implementation_plan.md)

The 2025–2026 literature suggested which information might survive compression. Adamas uses Hadamard-domain codes for retrieval, and SIA uses transform-domain signs as an index. Multipole Attention groups keys around centroids. We asked whether these representations could *certify* which QFN pools fall below a witnessed cutoff. [Adamas, arXiv:2510.18413](https://arxiv.org/abs/2510.18413) · [SIA, arXiv:2609.13205](https://arxiv.org/abs/2609.13205) · [Multipole Attention](https://arxiv.org/abs/2506.13059)

For the output stage, the earlier SparQ work reallocates attention mass to a mean value. KV-Surgeon accounts for interactions under renormalization, and TriTile uses block means as one tile approximation. These motivate a worst-case question about an *unknown* tile mass. FlashAttention-4's software exponential motivates a second question about what a weight-level error guarantee buys on a particular row. [SparQ](https://proceedings.mlr.press/v235/ribar24a.html) · [KV-Surgeon, arXiv:2610.25933](https://arxiv.org/abs/2610.25933) · [TriTile](https://arxiv.org/abs/2610.35706) · [FlashAttention-4, arXiv:2603.05451](https://arxiv.org/abs/2603.05451)

| Conjecture tested | Deciding comparison | Outcome |
|---|---|---|
| A rank-16 prefill cascade can amortize projection and refinement (M1). | Charge basis construction, projections, screening and all ambiguous pairs against dense scoring. | Cut on the coherent-row fixture. |
| A shared transform and a short key code can certify index losers. | Compare raw and rotated sign-only, INT3, INT4 and INT8 screens against exhaustive ordered IDs and native bytes. | Win 1 for midpoint INT4/INT8 under the measured geometry. |
| Splitting fast and slow RoPE bands tightens page support (M3). | Hold fast-band energy fixed and introduce within-page content drift. | Cut on both drift fixtures. |
| A tile mean and a weight interval suffice for useful substitution. | Maximize error over all feasible masses and realize the extremal values. | Win 2. |
| Each GQA head can omit values under its own error budget. | Check all endpoint mass choices and intersect the admitted masks per KV owner. | Win 3, omission. |
| A bound on relative exponential error gives sharp output bounds from row statistics. | Search binary extremizers and enumerate every vertex of a fixed seven-token row. | Win 3, exponential error. |
| Angular cluster summaries can reduce exact key visits. | Compare shell upper bounds with dense scores and charge one probe per cluster. | Win 4 under the directory work law. |

Python tested each conjecture against a dense reference, an extremal construction or an explicit work ledger. The index oracle orders ties by ascending original ID. The quantization tests use integer arithmetic and outward square roots, the minimax tests use rational endpoints, and the angular experiment checks every returned ID. Lean 4 formalizes the general bounds, their hypotheses and the available equality or counterexample witnesses. The refutations include four empirical dead ends and four narrower failed claims. [Experiment and assertions](../qfn_qsa_moonshot_experiments.py) · [Refutation log](#honest-refutation-log)

## Master Moonshot-to-Lean-Proof Traceability Table

Each of the **69 public theorems** appears once, under its primary role. Each module link names the Lean namespace. Within that module, the identifier in the relevant column names the declaration.

| Win and Lean module | Claim | Accuracy / Soundness | Effectiveness / Sharpness / Dominance |
|---|---|---|---|
| 1 · [MLResearch.QSAMoonshotHadamardQuant](../MLResearch/QSAMoonshotHadamardQuant.lean) | Power-of-two construction and flat normalized entries | `sylvester_isHadamard`, `hadamard_exists_pow2`, `normalized_flat` | |
| 1 | Common signed rotation preserves dot, energy and four-head score | `hadamard_inner_eq`, `hadamard_norm_sq_eq`, `hadamard_relu4_eq` | `sparse_crest_collapse` |
| 1 | Fourth moment, bank average and worst aligned key | `rademacher_fourth_moment` | `bank_fourth_moment_exists`, `shared_sign_uniform_counterexample` |
| 1 | Better of two bases and its equality case | | `two_basis_crest_bound`, `two_basis_crest_attained` |
| 1 | Orthant support and complementary energies | `orthant_sphere_upper`, `orthant_pythagoras`, `floor_residual_energy` | `orthant_sphere_attained` |
| 1 | Box∩Ball optimizer and separate-support gap | `waterfill_box_ball_optimal` | `waterfill_strictly_beats_min_box_ball` |
| 1 | INT4 radius on sparse keys before and after rotation | | `unrotated_outlier_int4`, `hadamard_sparse_quant_beats_page_ball` |
| 2 · [MLResearch.QSAMoonshotMinimaxTile](../MLResearch/QSAMoonshotMinimaxTile.lean) | Sharp residual for a prescribed mass | `mean_zero_half_card_scalar`, `mean_zero_half_card_vector` | `mean_zero_half_card_attained` |
| 2 | Fixed-mass error and finite search | `tile_substitution_error`, `linear_frac_endpoint_max` | `four_point_minimax_reduction`, `even_tile_three_points` |
| 2 | Optimal coefficient and realizable adversarial outputs | | `minimax_optimal_lambda`, `scalar_extreme_outputs`, `scalar_breakpoint_error_attained`, `arbitrary_scalar_minimax_lower_bound` |
| 2 | Row-wide compensation and concrete quartet gain | `multi_tile_compensation_identity`, `cosh_mass_enclosure`, `multi_tile_online_certificate` | `quartet_beats_omission` |
| 3 · [MLResearch.QSAMoonshotSoftmaxBounds](../MLResearch/QSAMoonshotSoftmaxBounds.lean) | Centered omission error and an aligned witness | `vector_omission_identity`, `vector_omission_bound` | `vector_omission_bound_attained` |
| 3 | Exact robust decision and strict improvement over the naive ratio | `robust_budget_iff` | `robust_budget_strictly_dominates_naive`, `robust_budget_strict_witness` |
| 3 | Scaled logit and weight intervals, shared value traffic | `split_slab_logit_enclosure`, `exp_weight_enclosure` | `gqa_shared_v_skip_law` |
| 3 | Renormalization and mean absolute deviation | `softmax_mult_centering_identity`, `mult_exp_mad_bound` | `mult_exp_mad_sharp` |
| 3 | Bhatia–Davis ratio and standard deviation | `bhatia_davis_ratio`, `mult_exp_sd_bound` | `bhatia_davis_ratio_attained`, `mult_exp_sd_strictly_better_const`, `mult_exp_sd_attained` |
| 3 | Diameter constant and binary counterexample | `mult_exp_diam_bound` | `mult_exp_diam_attained`, `mult_exp_diam_refutes_naive` |
| 3 | Endpoint perturbations and one maximizing vertex per row | | `mult_exp_vertex_attained`, `mult_exp_vertex_maximum` |
| 4 · [MLResearch.QSAMoonshotSphericalCap](../MLResearch/QSAMoonshotSphericalCap.lean) | Directional and radial support | `cap_dir_upper`, `shell_support_upper`, `solid_cap_support` | `cap_dir_attained`, `shell_support_attained` |
| 4 | Fixed-radius dominance, zero zones and the solid-cone counterexample | `relu_zero_zone_cap` | `cap_dominates_ball`, `relu_zero_zone_ball_impossible_ge_45`, `anti_axis_relu_zero`, `raw_ball_unsound_for_solid_cone` |
| 4 | Four-head upper, exact threshold survivors and directory break-even | `qsa_cap_score_upper` | `cluster_directory_exact_and_work` |

## Win 1. Certified Hadamard quantization

Let $H=W/\sqrt d$ be a normalized Sylvester matrix, $D_\sigma$ a diagonal sign matrix and $C(k)=\sqrt d\,\|k\|_\infty/\|k\|_2$ the crest of a nonzero key. Applying $H D_\sigma$ to each query and to the key preserves every dot, the key energy and hence the entire four-head ReLU score in real arithmetic. For a key supported on $s$ coordinates, each flat row gives $C(H D_\sigma k)\le\sqrt{s}$ for **every** signing. A one-sparse outlier becomes flat. [Hadamard proofs](../MLResearch/QSAMoonshotHadamardQuant.lean)

Dense keys require different quantifiers. Averaging over the finite Rademacher sign cube gives exactly $\mathbb E_\sigma[(\sum_j\sigma_j a_j)^4]=3(\sum_j a_j^2)^2-2\sum_j a_j^4$. For any fixed nonempty finite bank of nonzero keys, one shared signing makes the **bank mean** of $C^4$ at most $3d-2$, strictly below $d^2$ for $d\ge4$. For every prescribed signing there is also a sign-valued key aligned with a Hadamard row for which $C^4=d^2$. A deterministic two-basis alternative satisfies

$$
2\min\{\|k\|_\infty,\|Hk\|_\infty\}
\le \|k\|_2\sqrt{2+2/\sqrt d}.
$$

An oriented coordinate vector plus a flat row attains equality. For signed coordinates $s_j$ and radius $R$, the support of the sign orthant intersected with the closed ball is exactly $R\|(s\odot u)_+\|_2$ in query direction $u$. The positive and negative parts split $\|u\|_2^2$ by Pythagoras. This explains both what the sign bits certify and how much directional uncertainty they can leave. [Crest and orthant proofs](../MLResearch/QSAMoonshotHadamardQuant.lean)

**Midpoint Box∩Ball water-filling.** A midpoint code supplies coordinate half-widths $w_j$ and the sidecar supplies an outward residual radius $r$. To bound a dot, set $c_j=|u_j|$ and maximize $\sum_j c_jz_j$ subject to $0\le z_j\le w_j$ and $\sum_j z_j^2\le r^2$. If the box optimum fits, use it. With an active radius, the optimizer has $z_j=\min(w_j,\lambda c_j)$ with $\sum_j z_j^2=r^2$. For $c=(3,1)$, $w=(1,1)$ and $r=5/4$, the optimum at $(1,3/4)$ is $15/4<5\sqrt{10}/4<4$. Intersecting the constraints beats taking the smaller of their separate supports. [Water-filling proof and witness](../MLResearch/QSAMoonshotHadamardQuant.lean)

Under the INT4 half-step premise $|e_j|\le\|H D_\sigma k\|_\infty/14$, at most four nonzero input coordinates give $\|e\|_2/\|k\|_2\le1/7<0.15$, **over 4.5× tighter** than the 0.68 page-radius benchmark. The corresponding unrotated one-sparse half-step certificate in dimension 128 is $\sqrt{128}/14>0.80$. These compare worst-case certificates. The experiment uses explicit signed-magnitude midpoint bins and the outward-rounded squared energy of the actual residual. [INT4 comparison](../MLResearch/QSAMoonshotHadamardQuant.lean) · [Executable quantizers](../qfn_qsa_moonshot_experiments.py)

Each bank has **65,536 distinct pool keys** (262,144 tokens), built from 512 directions and 128 Walsh sign modulations per direction. Each screen exactly scores 512 proxy-selected seeds, takes their minimum score as a cutoff, and keeps ties live. The entries below count keys excluded before exact refinement. Every configuration recovered **100% of the ordered top-512 IDs**. The low-crest rows show why basis choice belongs in the measured plan. [Quantization experiment](../qfn_qsa_moonshot_experiments.py)

| Input fixture | Raw INT4 water-fill | Rotated INT4 ball only | Rotated INT4 water-fill | Rotated INT8 water-fill |
|---|---:|---:|---:|---:|
| Sphere | 30,099 | 27,614 | 28,507 | 64,776 |
| Crest 2.5 | 38,515 | 29,432 | 30,367 | 64,783 |
| Crest 4 | 7,692 | 27,626 | 28,496 | 64,776 |
| Crest 6 | 73 | 32,793 | 33,702 | 64,799 |
| Crest 8 | 0 | 36,885 | 37,724 | 64,845 |
| **Crest 10** | **0** | **47,439** | **48,001** | **64,805** |

## Win 2. Minimax quartet and tile substitution

Let $Z_R>0$ and $y_R$ be retained mass and output. A tile of $n$ values supplies its unweighted mean $\mu$, a radius $\|V_i-\mu\|\le D$, and weight bounds $0\le a\le w_i\le b$. The unknown mass is $T=\sum_i w_i$. Set $p=\lfloor n/2\rfloor$. Since the centered values sum to zero, the sharp bound on their weighted sum is

$$
\left\|\sum_i w_i(V_i-\mu)\right\|\le D\,m(T),
\qquad m(T)=\min\{T-na,\;nb-T,\;p(b-a)\}.
$$

At every feasible mass, scalar values with $p$ offsets $+D$, $p$ offsets $-D$ and one zero for odd $n$ attain it. Fill the positive, zero and negative blocks in that order from $a$ to $b$. This gives the half-cardinality term even for odd tiles. [Mean-zero bounds and attainment](../MLResearch/QSAMoonshotMinimaxTile.lean)

Emit $(1-\widehat\lambda)y_R+\widehat\lambda\mu$. Write $L=\|\mu-y_R\|$, $\lambda(T)=T/(Z_R+T)$ and $r(T)=D\,m(T)/(Z_R+T)$. The fixed-mass worst error is $r(T)+L|\lambda(T)-\widehat\lambda|$. Its two signed branches are linear-fractional on each piece of $m$, so it suffices to check the **four masses** $na$, $na+p(b-a)$, $nb-p(b-a)$ and $nb$. The shoulders coincide for even $n$, giving **three** evaluations for a QFN quartet. Over those masses set $A=\max_T(L\lambda(T)+r(T))$ and $B=\max_T(r(T)-L\lambda(T))$. The realizable scalar extremes are $-B$ and $A$. Their midpoint gives

$$
\lambda^*=(A-B)/(2L),\qquad E^*=(A+B)/2 \quad (L>0).
$$

When $L=0$ both centers coincide and the worst radius is $\max_T r(T)$. For $L>0$, even an arbitrary scalar estimator using the same summaries has an admissible tile with error at least $E^*$. The scalar witnesses make the vector guarantee minimax sharp. [Optimal coefficient and arbitrary-estimator lower bound](../MLResearch/QSAMoonshotMinimaxTile.lean)

**Quartet witness.** Take $Z_R=4$, $y_R=0$, $\mu=10$, $D=1$ and $w_i\in[0.99,1.01]$. Emitting 5 has exact worst error $5/199$. The minimax coefficient $19999/39999$ improves the error to $1000/39999\approx0.02500063$. Omission incurs **5.0** on the admissible all-unit-weight row. That single witness is 199× the first certificate and 199.995× the second. Both substitutions require **zero individual $V_i$ reads** once the quartet summaries are available. [Lean quartet witness](../MLResearch/QSAMoonshotMinimaxTile.lean) · [Rational minimax experiment](../qfn_qsa_moonshot_experiments.py)

**Multiple tiles.** On tile $P$ with mean logit $\bar\ell_P$, common anchor $m$ and $|\ell_i-\bar\ell_P|\le g_P$, put $\widehat T_P=|P|\exp(\bar\ell_P-m)$. Jensen's inequality and the exponential secant yield $\widehat T_P\le T_P\le\widehat T_P\cosh(g_P)$. Write $y_c$ for the summary-substituted row and $D_P$ for its tile value radii. The common-denominator identity gives the online certificate

$$
\|y-y_c\|\le
\frac{\sum_P\widehat T_P\,[\cosh(g_P)D_P+(\cosh(g_P)-1)\|\mu_P-y_c\|]}
     {Z_R+\sum_P\widehat T_P}.
$$

With eight 32-token cold tiles at total $T/Z_R=0.10$, the observed error was 0.00499365. The certificate **0.00870185 < 0.01** admits the row, while omission errs by **0.09091732**. [Online certificate](../MLResearch/QSAMoonshotMinimaxTile.lean) · [Eight-tile experiment](../qfn_qsa_moonshot_experiments.py)

## Win 3. Per-head omission and multiplicative exp error

**Division-free omission.** For omitted tokens $t$, let $0\le L_t\le w_t\le U_t$ be independent mass intervals, $d_t\ge\|V_t-y_R\|$ and $Z_R>0$. Restoring the tokens moves the row by $\sum_t w_t(V_t-y_R)/(Z_R+\sum_t w_t)$. Aligned scalar values attain the bound obtained by substituting $d_t$ for the centered vectors. Thus the necessary-and-sufficient test for error at most $\varepsilon$ over all rows consistent with those summaries is

$$
\sum_t\max\{L_t(d_t-\varepsilon),\,U_t(d_t-\varepsilon)\}\le\varepsilon Z_R .
$$

Moving the common denominator across the inequality makes each weight choice independent. A small-deviation token with $d_t<\varepsilon$ takes its **lower** endpoint in the worst case. The naive ratio $\sum U_t d_t/(Z_R+\sum L_t)$ implies the test and can reject admissible rows. With one token, $Z_R=1$, $[L,U]=[0,1]$, $d=2$ and $\varepsilon=1$, the exact worst ratio is 1 and the naive ratio is 2. The logit enclosure for a partly proxied key and a common exponential anchor supply admissible weight endpoints. [Per-head omission proofs](../MLResearch/QSAMoonshotSoftmaxBounds.lean)

For 12 query heads sharing one KV owner, let $O_h$ be each head's omitted token set. The saved probability-times-value (PV) work is $d_V\sum_h|O_h|$, while only $\bigcap_h O_h$ avoids a shared V fetch. On 2,048 selected tokens with two owners and $\varepsilon=10^{-5}$, this distinction accounts for the full **53.42%–95.44%** range in per-head PV skipped. Percentages are means over the two owners. [Shared-V law](../MLResearch/QSAMoonshotSoftmaxBounds.lean) · [GQA fixture](../qfn_qsa_moonshot_experiments.py)

| Cold logit gaps | Per-head PV skipped | Shared V skipped | Largest observed error | Largest certificate |
|---|---:|---:|---:|---:|
| 5–30 | 53.42% | 0.05% | 8.24e-8 | 9.99e-6 |
| 20–30 | 95.44% | **49.80%** | 8.42e-9 | 6.86e-7 |

**Three sharp exponential constants.** Start with normalized weights $p_i$ and output $y=\sum_i p_iV_i$. Multiply each weight by $1+\delta_i$ with $|\delta_i|\le\eta<1$, then renormalize. The displacement is $\sum_i p_i\delta_i(V_i-y)/\sum_i p_i(1+\delta_i)$. Each row statistic below, multiplied by its coefficient, bounds the displacement norm. The binary witnesses use values 0 and 1 with opposite endpoint perturbations. [Multiplicative exponential theorems](../MLResearch/QSAMoonshotSoftmaxBounds.lean)

| Row statistic | Best universal coefficient | Sharpness for $0<\eta<1$ |
|---|---|---|
| Mean absolute deviation $\sum_i p_i\lVert V_i-y\rVert$ | $\eta/(1-\eta)$ | A binary row with mass $t$ on 1 gives the ratio $\eta/(1-\eta+2\eta t)$. It approaches the coefficient as $t\downarrow0$. |
| Standard deviation $(\sum_i p_i\lVert V_i-y\rVert^2)^{1/2}$ | $\eta/\sqrt{1-\eta^2}$ | Bhatia–Davis bounds the multiplier variance at fixed mean. The harmonic-mean mass $1-\eta^2$ attains the optimum, with $t=(1-\eta)/2$. |
| Pairwise value diameter | $\eta/(1+\sqrt{1-\eta^2})$ | A binary row attains equality when the perturbed mass is the geometric mean $\sqrt{1-\eta^2}$. |

At $\eta=4/5$, the diameter-one row with $t=1/4$ moves from $1/4$ to $3/4$, so **$1/2>4/9=\eta/(1+\eta)$**. On any *fixed* row, varying one multiplier traces the segment between its two endpoint outputs. Convexity of the error norm permits rounding to a vertex, and one vertex simultaneously maximizes error over the entire box (`mult_exp_vertex_maximum`). Enumerating all 128 vertices of the seven-token fixture gave a maximum of 0.595611729480. [Extremizers and fixed-row maximum](../MLResearch/QSAMoonshotSoftmaxBounds.lean) · [Rational vertex checks](../qfn_qsa_moonshot_experiments.py)

For the FlashAttention-4 fractional cubic `exp2` core, the Python certificate encloses relative error over $[0,1]$ using 8,192 interpolation intervals, a second-derivative remainder and three round-to-nearest binary32 FMAs. It gives **$\eta\le8.786\times10^{-5}$** for the modeled core. On the 32-token gap-16 row, the SD and MAD bounds tighten the baseline $2\eta\max_i\|V_i\|/(1-\eta)$ by **75.6×** and **2,509×**, respectively. These factors compare output-error bounds on that row. A backend using this result must also enclose its argument reduction, scaling and attention arithmetic. [Cubic certificate and row experiment](../qfn_qsa_moonshot_experiments.py) · [FlashAttention-4](https://arxiv.org/abs/2603.05451)

## Win 4. Spherical-cap shells and angular clustering

Let $v$ be a unit cluster axis, $0\le\alpha\le\pi/2$ its aperture, and $0\le r_-\le r_+$ its radial limits. For query $u$, write $a=\langle u,v\rangle$, $n=\|u\|$ and $b=\sqrt{\max(0,n^2-a^2)}$. The directional support $g$ and the signed shell support are

$$
g=\begin{cases}
n & a\ge n\cos\alpha,\\
a\cos\alpha+b\sin\alpha & a<n\cos\alpha,
\end{cases}
\qquad h(u)=r_+\max(g,0)+r_-\min(g,0).
$$

Inside the cap, the normalized nonzero query attains the support. Outside, a rim direction does. Attainment assumes an available unit direction perpendicular to the axis, as in QFN's 128 dimensions. Scaling by the selected radial endpoint attains $h$. For a solid cone $r_-=0$, the origin supplies zero whenever $g<0$. [Cap and shell proofs](../MLResearch/QSAMoonshotSphericalCap.lean)

At fixed radius $R>0$ the enclosing Euclidean ball has support $R(a\cos\alpha+n\sin\alpha)$. For a nonzero query and $0<\alpha<\pi/2$ the exact cap is strictly tighter off the equator $a=0$. It certifies a ReLU zero exactly when $a/n\le-\sin\alpha$. The ball requires $a/n\le-\tan\alpha$ for acute apertures. At **45°** the ball can certify only the antipode, and **above 45°** its threshold is impossible. The cap still certifies the anti-axis through 90°. [Dominance and zero-zone proofs](../MLResearch/QSAMoonshotSphericalCap.lean)

For four heads, maximize shell support over their 16 subset sums and apply the nonnegative score scale. This bounds the sum of rectified dots for every key in the cluster. For a disjoint cover of visible keys, leave a cluster live on cutoff equality. Dropping only clusters with upper bound strictly below the cutoff preserves **every** threshold survivor. Counting one probe per cluster and one visit per live key gives the exact work law

$$
N_{\rm clusters}+\sum_{\rm live}|C|<N_{\rm keys}
\quad\Longleftrightarrow\quad
N_{\rm clusters}<\sum_{\rm skipped}|C|.
$$

The fixture fixes 256 planted clusters and grows their membership from 16 to 32 to 64. Mean key visits across two topic queries fell from **28.71%** at 4,096 keys to **18.75%** at 8,192 and **12.30%** at 16,384, with **100% exact top-512 IDs**. At the largest size, the two queries visited 1,728 and 2,304 keys. The ball directory visited exactly the same counts there. The experiment demonstrates sublinear growth in key visits over these three sizes. The iff law specifies when a directory wins at a given size, and gives no distribution-free asymptotic speedup. [Directory theorem](../MLResearch/QSAMoonshotSphericalCap.lean) · [Angular search experiment](../qfn_qsa_moonshot_experiments.py)

## Honest refutation log

The first four rows are the **four empirical dead ends**. The remaining rows record narrower claims that failed while deriving the surviving methods. A workload-specific loss identifies the tested fixture and comparator. [Refutation experiments](../qfn_qsa_moonshot_experiments.py)

| Conjecture cut | Falsifying observation or witness |
|---|---|
| M1 rank-16 prefill cascade pays on coherent queries | On 64 rows and 2,048 keys, modeled FLOPs cross dense at **0.2476%** residual energy, bracketed by 0.24763804% and 0.24763806% (89,564 and 89,565 ambiguous pairs). The coherent fixture has **3.0566%** residual. |
| M3 fast/slow RoPE band split tightens a page under drift | At 25% fast energy the split and midpoint mean score uppers are 1.0536× and 1.0568× the full-ball upper. At 50% they are 1.1177× and 1.1195×. Both variants loosen the upper bound by **1.05×–1.12×**. |
| A 1-bit SIA-style sign-only certificate prunes QFN pools | Even with the oracle top-512 cutoff, both raw and rotated orthant screens prune **0/65,536** on every tested bank. This tests certified exclusion under the QFN score. |
| Nearest-code INT3 pays for its own scan | Each key costs 48 code bytes plus 8 metadata bytes, and each ambiguous key costs another 512 native bytes. Every tested crest loses in both bases at **1.107–1.109×** dense bytes. |
| A coordinate floor is the best center of a uniform quantization cell | At every bit-width a cell of width $\Delta>0$ gives the floor worst-case absolute error $\Delta$ and the midpoint $\Delta/2$. The floor's residual-energy inequality remains valid. This comparison concerns within-bin error. [Floor residual proof](../MLResearch/QSAMoonshotHadamardQuant.lean) |
| A single shared signing flattens every possible key | For any fixed signs and chosen Hadamard row, a matching sign-valued key attains fourth-power crest $d^2$. The bank theorem controls the finite mean. [Shared-sign witness](../MLResearch/QSAMoonshotHadamardQuant.lean) |
| The raw fixed-radius ball upper also bounds the solid cone | At $R=1$, $\alpha=\pi/6$, $u=-v$, it returns $(1-\sqrt3)/2<0$. The cone contains the origin, whose dot is zero. [Origin witness](../MLResearch/QSAMoonshotSphericalCap.lean) |
| $\eta/(1+\eta)$ bounds the error per unit diameter | The $\eta=4/5$, $t=1/4$ binary row moves by $1/2$ against the proposed $4/9$. [Binary witness](../MLResearch/QSAMoonshotSoftmaxBounds.lean) |

## Upgrades to the Llaminar execution plan

| Phase | Upgrade | What decides admission |
|---|---|---|
| [2 · Certified index](qfn_qsa_llaminar_implementation_plan.md#phase-2--progressive-two-sided-certified-quantized-indexer) | **Win 1.** Rotate prepared Q and K with the same signs. Screen midpoint codes by water-filling and resolve ambiguous IDs with the native scorer. | Enclose transform and native rounding. Compare raw/rotated held-out refinement counts and charge sidecar construction, reads and exact fetches. |
| [3 · Shared selected KV](qfn_qsa_llaminar_implementation_plan.md#phase-3--share-selected-kv-blocks-across-ranked-rows-in-chronological-order) | **Wins 2 and 3.** Prepare quartet mean/radius summaries for the bounded-error consumer. Track each KV owner's union of head-local V demand during shared loads. | Preserve the exact ordered-fold reference. Count summary bytes, PV operations and distinct V fetches separately. |
| [4 · Certified output error](qfn_qsa_llaminar_implementation_plan.md#phase-4--replace-the-rocm-fa2-40-cutoff-with-certified-omission) | **Wins 2 and 3.** Use the three-mass minimax substitute for a quartet, the online certificate for several tiles, or the division-free omission test per head. Apply a proved multiplicative coefficient when using a bounded `exp` approximation. | Compose all errors against the same no-cutoff row reference and tolerance before skipping a payload. Compare measured outputs to that reference. |
| [5 · Geometric acquisition](qfn_qsa_llaminar_implementation_plan.md#phase-5--trace-gated-geometric-and-temporal-pruning) | **Win 4.** Fit angular shells to visible keys. Traverse by upper bound and retain ties for exact native scoring. | Price the directory, failed cuts and remaining key visits on learned traces. Verify ordered top-512 parity and complete-request latency. |

The existing plan supplies the backend-specific arithmetic, ordered replay and held-out timing controls for these comparisons. [QFN QSA Llaminar implementation plan](qfn_qsa_llaminar_implementation_plan.md)
