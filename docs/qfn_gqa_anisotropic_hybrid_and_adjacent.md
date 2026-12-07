# Certified full-prefix GQA for Qwen3.8-Flash-Next

## Overview and unit of work

**A rank-16 sketch let all 12 sibling heads accept every prefix at 16,384 tokens on a synthetic fixture.** The dense-to-guarded operation ratio in the Fenwick prefill model was **222.46×**. A separate NumPy FP64 pilot measured **10.70×** and **10.52×** inclusive prefill speedups on two synthetic key spectra. For a single cold decode at the same length, building the gapped index took 85.688 ms before the 0.296 ms query. [Prefill crossover](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L246) · [Full-prefix visit and replay checks](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L285)

**Batch 15, Tracks 41–43** use one causal attention layer. QFN has 24 query heads, two KV groups and 12 siblings per KV owner. Each head has $d=d_v=256$ with 64 RoPE and 192 NoPE key/query coordinates. At zero-based row $i$, head $h$ reads keys and values from owner $g=\lfloor h/12\rfloor$ on $U=\{0,\ldots,i\}$. With $u=q_{ih}/16$, its full-prefix target is $y=A/Z$, where $w_j=\exp(u^\top k_{jg})$, $A=\sum_{j\in U}w_jv_{jg}$ and $Z=\sum_{j\in U}w_j$. Track 41 times one owner. The Track 42 ledger charges both owners and all 24 readouts. [Published geometry](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpPublishedGeometry.h#L14-L18) · [Main and indexer dimensions](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpConfig.cpp#L122-L132) · [Layer accounting](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L473)

## 1. Advances Over Official Reference Kernels (Training-Free)

### Executive scorecard

The reference operation is dense causal scaled dot-product attention with grouped KV heads and dropout disabled. PyTorch documents this operator for its math and FlashAttention backends. The pinned DeepMind sequence-model formalization also treats causal softmax attention. Its mathematical output includes the diagonal. The FLOP comparisons count explicit dense contractions or the stated dense softmax schedule. The wall-clock comparator is a blocked NumPy dense implementation. This batch reports no hardware timings against vendor fused kernels. [DeepMind sequence-model formalization](https://github.com/google-deepmind/formal-papers-2025/blob/9723d7c647bd42b3c8f451f3913d535195da94a2/arxiv/2503.12295/README.md) · [PyTorch scaled dot-product attention](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) · [Tree cost model](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L275) · [Contraction and byte models](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L473)

| Track | Reference work | Training-free change | Result and condition |
|---|---|---|---|
| 41 | Score each visible key, or certify its block with an ambient ball and box | Bound the signed logit on a projected subspace and its orthogonal complement | At width 256, rank 16 accepted all four fixture lengths. The ambient test replayed every row after the first. |
| 42 | Accumulate all visible weights and values per query head | Evaluate sinks, local tokens and shared heavy hitters exactly. Certify the remaining tail and replay a failed head-row | Across 400 rational cases the absolute and BF16 gates accepted 282 and 236, respectively. Each gate had zero silent failures. |
| 43 | Mask the dense causal triangle and sum individual kernel weights | Factor unmasked dyadic tiles, use positive deterministic feature sums, or replace separated modes by transport atoms | Tile work is $N\sum_s r_s$. All three design rules had positive denominators on 100 rows. A two-atom certificate had transport cost $3/512$ across three mode separations. |

### 41 · A guarded radius for centered logits

Center each block $B$ at its arithmetic mean $\mu$ and write $x_j=k_j-\mu$. Choose $Q\in\mathbb R^{k\times d}$ with $QQ^\top=I_k$ and let $D=I_d-Q^\top Q$. Then $u^\top x_j=(Qu)^\top Qx_j+(Du)^\top Dx_j$. Measure the maxima over **all** block keys to obtain the ambient radius $R$, projected radius $r$, complement radius $s$, and coordinate half-widths $b^a,b^p$ in ambient and projected coordinates. With $\operatorname{box}(u,b)=\sum_t |u_t|b_t$, the guarded radius is

$$
\begin{aligned}
L_{\rm split}(u)&=\min\bigl(\lVert Qu\rVert_2 r,\operatorname{box}(Qu,b^p)\bigr)+\lVert Du\rVert_2 s,\\
\rho_B(u)&=\min\bigl(\lVert u\rVert_2R,\operatorname{box}(u,b^a),L_{\rm split}(u)\bigr).
\end{aligned}
$$

Each term bounds $|u^\top x_j|$ for every key and every query. The minimum preserves both ambient tests even when different keys attain the two split maxima. In the exact integer-grid census, the frame was $(3,4)/5$, the blocks were $\{\pm a,\pm b\}$ for 325 unordered grid pairs with replacement, and the queries were the 24 nonzero points in $[-2,2]^2\cap\mathbb Z^2$. Across **7,800** cases the raw split was **4,648 tighter, 480 tied and 2,672 wider** than the ball. The three-way minimum had **0 violations** against exact support. [Orthogonal decomposition](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L96) · [Split radius](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L118) · [Ambient support](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L77) · [Minimum guard](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L128) · [Scaled-integer census](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L29)

For $u=(1,\ldots,1)/16$ and antipodal unit keys supported equally on the first 16 axes, projection onto those axes gives $s=0$ and reduces the ball radius from $1$ to $1/4$. For centered logits and $a=\exp(u^\top\mu)$, the block mass lies in $[|B|a,\,|B|a\cosh\rho_B]$. The **secant mass width shrinks by a factor greater than 16** when the radius drops from $4r$ to $r>0$, since

$$
\cosh(4r)-1>16(\cosh r-1).
$$

The ratio is exactly $225/8$ at $r=\ln 2$. The output certificate also pays for value dispersion through $D_B\sinh\rho_B$, where $D_B$ bounds coordinate deviations from the block value mean. If the center logit is known only within $\eta$ of $z_0$, the mass endpoints become $|B|e^{z_0-\eta}$ and $|B|e^{z_0+\eta}\cosh\rho_B$. A singleton can have zero centered spread and a large omitted center logit. [Strict secant gain](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L154) · [Mass interval](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L168) · [Center uncertainty](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L382) · [Exact witnesses](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L56)

### 41 · Fenwick prefill work and CPU wall time

At visibility $v$ the tree uses the disjoint intervals ending at $v,v-\operatorname{lowbit}(v),\ldots$. For $N=2^L$ a direct build touches $M=N(1+L/2)$ token memberships. Visiting every initial prefix cover costs $V=12(1+NL/2)$ head/node visits versus $J=12N(N+1)/2$ dense head/token pairs. The fixture tests all 12 siblings at every block. Failure by any sibling charges a dense replay of the entire row. With global value range $S$, the local sufficient test is $S(\cosh\rho_B-1)/2+D_B\sinh\rho_B\le\epsilon$ per unit lower mass. Accepted budgets add over the disjoint cover. [Pooled error budget](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L252) · [Node construction and local test](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L168) · [Prefix traversal](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L240)

| $N$ | Dense head/token pairs | Head/node visits | Replayed rows, ball + box | Replayed rows, guarded | Dense FLOPs / guarded FLOPs |
|---:|---:|---:|---:|---:|---:|
| 256 | 394,752 | 12,300 | 255 | 0 | 4.44× |
| 1,024 | 6,297,600 | 61,452 | 1,023 | 0 | 16.22× |
| 4,096 | 100,687,872 | 294,924 | 4,095 | 0 | 59.86× |
| 16,384 | 1,610,711,040 | 1,376,268 | 16,383 | 0 | **222.46×** |

The standard-library experiment uses periodic keys, a known rank-16 frame, stationary sibling queries and one varying value coordinate. It checks accepted outputs against independent dense prefix sums. Its operation model charges full-width projection, direct node builds, query preparation, visits, value accumulation and replay. Dense costs $12N(2d+3)+J(4d+35)$ with two FLOPs per FMA and 35 per exponential. At 16,384 it counts **1,705,844,244,480** dense FLOPs, **1,709,864,362,552** for ball + box with replay, and **7,668,134,016** guarded. [Build, probe and replay charges](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L275) · [Verified counts](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L285)

**Separate NumPy FP64 CPU pilot.** The Track 41 survey, “Deterministic anisotropic envelopes for full causal GQA,” evaluated every prefix, all 12 heads and all 256 value coordinates on a Ryzen 7 4700U with one OpenBLAS thread. The sketch used a supplied population basis in the NoPE coordinates, small query projections on its leading key axes, bounded values in $[-0.025,0.025]$ and tolerance $10^{-3}$. Prefill times include index construction and projections. The basis was supplied before timing.

| Synthetic key spectrum at $N=16{,}384$ | Dense FP64 | Ball + box | Guarded rank 16 | Dense / guarded | Max coordinate error |
|---|---:|---:|---:|---:|---:|
| Gapped power law | 47.316 s | 51.549 s | **4.422 s** | **10.70×** | $9.74\times10^{-6}$ |
| Smooth power law | 53.318 s | 54.807 s | **5.071 s** | **10.52×** | $7.38\times10^{-5}$ |

The guarded tree accepted every row on both pilot fixtures at 1,024, 4,096 and 16,384. The smooth fixture at 1,024 took 0.287 s against 0.236 s dense. At 16,384 on the gapped fixture, an already-built root cost **0.296 ms** per terminal query against **12.08 ms** dense (12.078 ms unrounded), an amortized query-only ratio of **40.8×**. Building the root for that one decode cost **85.688 ms**, reducing dense / cold projected to **0.14×**. These are prior pilot measurements on synthetic data. The reproducible standard-library run in §5 emits operation counts and covers different fixtures.

### 42 · Four-tier H-GQA and the full-prefix certificate

| Tier | Work for one head-row | What the certificate uses |
|---|---|---|
| 0 · Exact sinks and local window | Intersect both with visibility and deduplicate into $E_0$. | Exact mass and value numerator for this head. |
| 1 · Exact shared heavy hitters | Union the nominations of the 12 siblings, remove $E_0$ and score the resulting $E_1$ with each head’s main operands. | Every nominee is in $E=E_0\cup E_1$. A two-sided, per-head logit enclosure controls the surviving tail $T=U\setminus E$. |
| 2 · Certified tail | Contract Chebyshev prefix moments or sum disjoint anisotropic secant blocks. | A lower mass bound and a coordinate residual bound for $T$. A block intersecting $E$ needs splitting or recomputed statistics. |
| 3 · Exact fallback | In tolerance mode require every coordinate bound to pass. In word mode require every enclosure to lie strictly inside its target rounding cell. Otherwise evaluate the full visible row. | Outward bounds on the emitted candidate and a positive denominator floor. A BF16 midpoint or exhausted probe budget can trigger replay. |

Let $\widehat Z=Z_E+\widehat Z_T>0$, $\widehat A_c=A_{E,c}+\widehat A_{T,c}$ and $\widehat y_c=\widehat A_c/\widehat Z$. Exact contributions cancel in the **master identity**,

$$
y_c-\widehat y_c=
\frac{(A_{T,c}-\widehat A_{T,c})-\widehat y_c(Z_T-\widehat Z_T)}{Z_E+Z_T}.
$$

If the absolute centered numerator is at most $B_c$ and $L_T\le Z_T$ with $Z_E+L_T>0$, the computable bound is $\eta_c=B_c/(Z_E+L_T)$. With $|\widetilde w_j-w_j|\le\delta w_j$ and $|v_{jc}-\widehat y_c|\le D_c$ on $T$, the residual is a sum of $(w_j-\widetilde w_j)(v_{jc}-\widehat y_c)$. Thus $|y_c-\widehat y_c|\le\delta D_c Z_T/Z$. An exact sink fraction $\alpha_0$ bounds $Z_T/Z$ by $1-\alpha_0$. This is rowwise damping. Cross-row total-variation contraction needs a common distribution of sink mass. [Disjoint partition](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L44) · [Sibling union](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L50) · [Master identity](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L99) · [Certified coordinate bound](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L106) · [Tail residual](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L114) · [Cross-row condition](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L138)

A degree-$p$ Chebyshev approximation to the exponential on a certified projected-logit band gives $R_p=\binom{r+p}{p}$ monomials in $r$ key coordinates. Store $\sum_j x_j^\nu[1,v_j]$ per owner, contract with head-specific coefficients, then add $(w_j-P_p(t_j))[1,v_j]$ once for each $j\in E$. A relative polynomial error $b$ and a signed projection error at most $\gamma$ compose to $\delta=(1+b)e^\gamma-1$. The alternative secant engine uses mass midpoint $\widehat Z_B$, mass half-width $e_B$, mean value $c_B$ and centered numerator error $f_{Bc}$. Each block contributes at most $|c_{Bc}-\widehat y_c|e_B+f_{Bc}$ to $B_c$. [Moment contraction](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L72) · [Exact corrections](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L79) · [Error composition](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L87) · [Secant contribution](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L221)

The absolute gate at $1/64$ accepted **282/400** rational cases and replayed 118. The strict BF16 cell gate accepted **236/400** and replayed 164. Both had **zero silent failures**. The check uses exact rational midpoints, including subnormals and the sign boundary at zero. Native word parity would additionally require enclosures for the actual kernel arithmetic. At fixed width, sufficient conditions for near-linear prefill are a near-linear build, amortized polylogarithmic discovery and readout, and $\sum_{\text{replayed head-rows}}(i+1)=O(N\,\mathrm{polylog}\,N)$. A capped unsuccessful probe adds at most its cap to dense replay cost. [Rounding-cell implication](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L148) · [Fallback guarantee](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L155) · [Probe cap](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L210) · [400 rational cases](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L370) · [BF16 boundaries](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L354)

### 42 · One-layer FLOP and byte ledger

One FP32 moment holds 256 value sums and one denominator, **1,028 bytes per feature per owner**. Twelve siblings can use one build, saving eleven redundant builds while retaining twelve contractions. At one live owner, one buffer and zero scratch, 64 KiB of MI50 or 7900 XTX LDS fits $\lfloor65536/1028\rfloor=63$ features. The specified 48 KiB RTX 3090 SMEM carveout fits $\lfloor49152/1028\rfloor=47$. Thus `features(8,2)=45` fits all three, while `features(5,3)=56` and `features(9,2)=55` fit the two AMD budgets. Section 2 accounts for the pinned kernels’ competing tile storage. [Build sharing](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L194) · [State size](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L200) · [Hardware caps](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L205)

Counting two FLOPs per FMA gives $24(2d+2d_v)=24{,}576$ dense QK+PV FLOPs per visible position across all heads. Both owners together supply 2,048 bytes per FP16 K+V token with sibling reuse. Let $P=N(N+1)/2$, $E_N=\sum_{v=1}^N\min(v,32)=32N-496$ at the tabulated lengths, and $F_N=\sum_{v=1}^N\operatorname{popcount}(\max(v-32,0))$. The illustrative accepted polynomial schedule uses rank one and degree three (four moments), charging $2(2+24)257\cdot4N+24(1024+8)E_N$ FLOPs. The tree keeps the last 32 tokens exact at full visibility and charges $24576 E_N+24\cdot2\cdot1033F_N$ at sketch rank eight. [Exact schedule formulas](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L473)

| $N$ | Dense QK+PV FLOPs | Polynomial FLOPs | Tree blocks per head, all rows | Tree FLOPs | Dense KV bytes, independent rows | Dense KV bytes, 16-row tiles | Exact-32 KV bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 206,208,761,856 | 3,453,062,144 | 24,279 | 4,412,885,712 | 17,184,063,488 | 1,077,936,128 | 267,419,648 |
| 16,384 | 3,298,736,209,920 | 13,849,103,360 | 114,329 | 18,541,601,328 | 274,894,684,160 | 17,196,646,400 | 1,072,726,016 |
| 65,536 | 52,777,363,439,616 | 55,433,268,224 | 523,867 | 77,502,839,184 | 4,398,113,619,968 | 274,945,015,808 | 4,293,951,488 |
| 262,144 | 844,428,151,357,440 | 221,769,927,680 | 2,358,813 | 323,105,624,304 | 70,369,012,613,120 | 4,398,314,946,560 | 17,178,853,376 |

The byte columns count $2048P$, $2048\cdot16\,m(m+1)/2$ for $m=N/16$, and $2048E_N$. Actual memory traffic depends on reuse between rows and launches. For example, spilling and reloading the polynomial state once per row adds $4(1028R_p)N$ bytes across both owners. Fetching one packed 3,156-byte rank-eight tree record per owner and common frontier block adds $2\cdot3156F_N$ bytes. Discovery, basis fitting, tree construction, scalar softmax work, interval arithmetic and fallback require their own charges. The dense terminal decode reads 8, 32, 128 and 512 MiB and uses $24576N$ FLOPs. The full terminal ledger, including native QSA, appears in §5. [Payload and decode counts](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L473)

### 43 · Non-Obvious Adjacent-Field Transfers

**Harmonic analysis · Whitney tiles (OpenAI 082).** For $N=2^L$, take the smallest dyadic ancestor containing a strict causal pair $j<i$. The query is in its right child and the key in its left. Their Cartesian product is an unmasked rectangle, and uniqueness of the ancestor makes the tiles disjoint. Scale $s$ contributes $2^{L-1-s}$ rectangles of side $2^s$. Summing counts gives $2^L-1$ tiles. Summing areas gives exactly $N(N-1)/2$ pairs. Handle the $N$ diagonal terms separately for inclusive attention. [Dyadic harmonic-analysis source](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/docs/082.md) · [Unique tile](../MLResearch/GQAAdjacentFieldTransfers.lean#L101) · [Conserved counts](../MLResearch/GQAAdjacentFieldTransfers.lean#L142)

For a tile with separated weights $F_i^\top G_j$, contract $\sum_jG_j[1,v_j]$ first. Each scale costs $Nr_s$ at fixed value width, so constant rank $r$ costs $rN\log_2N$. If the usable rank satisfies $r_s\le R\theta^s$ for fixed $0\le\theta<1$, the sum is at most $NR/(1-\theta)$, an $O(N)$ bound with no logarithmic factor. The fixture gives $16(N-1)$ for real budgets $8/2^s$, and $15N$ for integer ranks $8,4,2,1,0,\ldots$ when $L\ge4$. At $N=4096$, rank eight costs 393,216 units, geometric budgets 65,520. This work count assumes that each tile admits its assigned rank at the required accuracy. The partition alone certifies only coverage. [Factored contraction](../MLResearch/GQAAdjacentFieldTransfers.lean#L171) · [Scale sum](../MLResearch/GQAAdjacentFieldTransfers.lean#L183) · [Coverage and cost checks](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L532)

**Design theory · Positive kernel attention (PaperLib/SphericalDesign and OpenAI 090).** Use fixed positive quadrature weights $a_t$ and feature $\phi_t(x)=\exp(\omega_t^\top x-\lVert x\rVert^2/2)$. The kernel estimate $\sum_t a_t\phi_t(u)\phi_t(k)$ is strictly positive. Every nonempty denominator is positive, and a fixed rule has zero sampling variance. The $2d$ signed axes at radius $\sqrt d$ give a spherical 3-design. A signed orbit with $d\,2^d$ nodes matches spherical moments through degree five. One shell has fourth radial moment $d^2$ against the Gaussian target $d(d+2)$. Give the origin mass $2/(d+2)$ and rescale the shell to radius $\sqrt{d+2}$ with the remaining mass to match Gaussian moments through degree five. [Spherical energy source](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/docs/090.md) · [PaperLib spherical designs](https://github.com/google-deepmind/formal-papers/tree/91adefe6461210c45db016e24d90cbff62062886/PaperLib/NumericalAnalysis/SphericalDesign) · [Axis rule](../MLResearch/GQAAdjacentFieldTransfers.lean#L337) · [Signed orbit](../MLResearch/GQAAdjacentFieldTransfers.lean#L396) · [Radial correction](../MLResearch/GQAAdjacentFieldTransfers.lean#L510)

On 100 distinct four-dimensional rows with nine keys each, signed axes, radially lifted signed pairs and the lifted signed orbit each gave **0/100 negative denominators**. Random Maclaurin with eight signed features gave **46/100**. The three deterministic rules used 8, 25 and 65 nodes, respectively. This tests positivity across methods with different feature counts. Approximation bias remains. Matching truncated moments bounds the absolute kernel error by the common exponential prefactor times the larger of the quadrature and Gaussian Taylor remainders. The full orbit grows exponentially with dimension. [Positive mass and truncation bound](../MLResearch/GQAAdjacentFieldTransfers.lean#L648) · [Rules and denominators](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L657) · [Random Maclaurin estimator](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L642)

**Optimal transport · A two-atom key-block coreset (OpenAI 374).** Couple original keys $x_i$ to representatives $c_j$ with a nonnegative matrix $\Gamma$ having the prescribed mass marginals. Under the common logit ceiling $M$, the exponential weight is $e^M\lVert u\rVert$-Lipschitz on the supports. The finite Kantorovich–Rubinstein estimate gives $|Z-\widehat Z|\le e^M\lVert u\rVert\sum_{ij}\Gamma_{ij}\lVert x_i-c_j\rVert$. Minimizing this coupling cost gives $W_1$. To certify the numerator, also charge the coupled value displacement and multiply the key term by a bound on representative value norms. For mass and numerator errors $e,f$ with $\widehat Z>e$, the output error is at most $(f+\lVert\widehat y\rVert e)/(\widehat Z-e)$. [Brenier-map stability source](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/docs/374.md) · [Mass stability](../MLResearch/GQAAdjacentFieldTransfers.lean#L765) · [Numerator stability](../MLResearch/GQAAdjacentFieldTransfers.lean#L785) · [Normalization](../MLResearch/GQAAdjacentFieldTransfers.lean#L829)

Place equal mass on four keys near two modes at $\pm g$, with $g=2,3,4$. Assign each pair to its nearest atom of weight $1/2$. The coupling attains the pointwise lower bound, giving **$W_1=3/512$ at every separation**. The smallest centroid-ball diameter divided by $W_1$ was $2056/3$. The smallest centroid secant mass half-width divided by the transport bound was **31.98×** for the tested queries $u=\pm1$. Mode separation can enlarge diameter without increasing the within-mode transport cost. The factor $e^M$ still depends on the query and supports. [Finite coupling estimate](../MLResearch/GQAAdjacentFieldTransfers.lean#L715) · [Exact repeated modes](../MLResearch/GQAAdjacentFieldTransfers.lean#L852) · [Optimal coupling and half-width comparisons](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L693)

**Lattice covering · $E_8$ and $\mathbb Z^8$.** Compare lattices at equal covolume one. Rounding to the integer or half-integer coset of $D_8$, with a parity repair, gives $E_8$ covering radius 1. A deep hole attains it. Coordinate rounding in $\mathbb Z^8$ has radius $\sqrt2$, attained at the half-integer corner. At matched positive scale $x$, $\cosh(\sqrt2 x)-1>2(\cosh x-1)$, a **2.1694×** cubic-to-$E_8$ secant excess at unit scale. This is a Voronoi covering and secant-factor comparison. Applying the centered mass bound also requires a certified center and zero-mean deviations. The high-dimensional packing source motivates the geometry. The eight-dimensional covering proof is local. [OpenAI ten-proofs, sphere packing](https://github.com/openai/ten-proofs/blob/94bc0feb6a9ff12c7d31d6de640a725c9d43d2b6/SpherePacking.lean) · [Constructive cover](../MLResearch/GQAAdjacentFieldTransfers.lean#L934) · [Deep holes and covolume](../MLResearch/GQAAdjacentFieldTransfers.lean#L1067) · [Strict secant cut](../MLResearch/GQAAdjacentFieldTransfers.lean#L1116) · [Lattice witnesses](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L756)

**Tensor train and higher-order SVD (HOSVD).** If $x-y=\sum_t r_t$ and stage residuals lifted back into the same ambient space are pairwise orthogonal, then $\lVert x-y\rVert^2=\sum_t\lVert r_t\rVert^2\le\sum_t e_t^2$ for stage bounds $\lVert r_t\rVert\le e_t$. This gives root-sum-square (RSS) error for truncations satisfying those hypotheses. On the rotated $3\times3\times3$ fixture, TT-SVD has squared error $26+41=67$ and HOSVD has $26+20+25=71$. A two-state tensor-train contraction also sums binary words up to the query index inclusively, preserving causality when suitable cores are available. Rank selection and a softmax error certificate remain separate costs. [Google DeepMind formal-papers, PaperLib/HOSVD background](https://github.com/google-deepmind/formal-papers/tree/91adefe6461210c45db016e24d90cbff62062886) · [Orthogonal RSS](../MLResearch/GQAAdjacentFieldTransfers.lean#L1140) · [Inclusive prefix](../MLResearch/GQAAdjacentFieldTransfers.lean#L1237) · [Exact stage losses](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L786)

**Littlewood polynomials · A bounded-crest RoPE sign pattern (OpenAI 076).** Starting at $(1,1)$, the Rudin–Shapiro recursion sends $(P,Q)$ to $(P+z^n Q,P-z^n Q)$ at length $n=2^k$. On the unit circle $|P|^2+|Q|^2=2n$. The coefficients are $\pm1$, so the RMS of $P$ is $\sqrt n$ and its crest factor is at most $\sqrt2$. Integer autocorrelations check every unit-circle phase for $k=0,\ldots,8$. The transferable part of the ultraflat Littlewood idea is a deterministic upper bound for a RoPE sum with harmonics $1,z,\ldots,z^{n-1}$. The result gives neither a uniform lower amplitude nor a crest bound for arbitrary learned coefficients and RoPE frequencies. [Ultraflat Littlewood source](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/docs/076.md) · [Rudin–Shapiro energy](../MLResearch/GQAAdjacentFieldTransfers.lean#L1305) · [Laurent coefficients](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L836)

## 2. Direct Implementation Wins & Soundness Audits Over Llaminar (b175b9e5)

The implementation baseline is **llaminar/llaminar at `b175b9e5d2b7643b18d6664db358e2bd9be90da0`**. It computes native selected attention on every fourth layer of the 48-layer trunk. H-GQA would compute a different operator on ranked rows. It evaluates full-prefix attention with a certified approximate tail or dense replay. This audit identifies reusable work, an unsound inference from index scores and device-specific staging limits. It establishes no end-to-end GPU speedup or trained-checkpoint quality result. [Published geometry](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpPublishedGeometry.h#L14-L18) · [Layer assignment](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpConfig.cpp#L147-L154) · [Indexer and selected-attention graph](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/qwen4exp/Qwen4ExpSparseAttentionBuilder.cpp#L342-L367)

### 42 · The selector keeps up to 2,051 positions

For $v$ visible tokens the selector keeps the best 512 complete four-token pools, or all complete pools if fewer, plus the incomplete suffix. Its exact count is $s(v)=4\min(\lfloor v/4\rfloor,512)+(v\bmod4)$. At **2051 → 2051** there are 512 complete pools plus three tokens. At **2052 → 2048** the 513th pool completes, ranking starts and one quartet drops out. At **262144 → 2048** there is again no suffix. The GPU threshold breaks score ties in increasing pool order and expands winners chronologically. The CPU installed heap also prefers lower pool ID at equal score, sorts the winners and appends the suffix. [Selector ABI](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseAttention.h#L28-L36) · [GPU identity, ties and suffix](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L295-L343) · [CPU heap and expansion](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/attention/CPUQwenSparseAttention.cpp#L169-L228) · [Identity region](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L183) · [Three exact counts](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L189)

### 42 · Two score spaces and an exhaustive indexer

| Pinned path | Operands and work | Consequence for H-GQA |
|---|---|---|
| Index projections and preparation | The builder projects 512 query components and 128 raw key components with dedicated index weights. The indexer prepares four width-128 queries and averages each quartet’s raw index keys before normalization and rotation. [Index projections](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/qwen4exp/Qwen4ExpSparseAttentionBuilder.cpp#L287-L311) · [Index query and pooled key](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L143-L183) | Retain a mask as a source of candidate IDs. Its scores refer to a pooled key in a separate representation. |
| Ranked pool scoring | GPU and CPU score every eligible complete pool, applying ReLU per index-head dot, summing four heads, then scaling by $1/\sqrt{128}$. The GPU assigns a subgroup per pool. [GPU score loop](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L229-L258) · [CPU score loop](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/attention/CPUQwenSparseAttention.cpp#L135-L149) · [Ranked-row dispatch](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/attention/CPUQwenSparseAttention.cpp#L324-L339) | The indexer has linear dot work on a long terminal row and quadratic cumulative prefill dot work. Top-512 selection follows scoring. |
| Main selected attention | The graph binds a different prepared query and native KV cache. The main kernel maps the global head to its KV owner, reads a width-256 query, transforms keys on read when required and scales the signed token dot by $1/16$. [Distinct stage operands](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/qwen4exp/Qwen4ExpSparseAttentionBuilder.cpp#L344-L363) · [Main query and owner](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L805-L833) · [Main key dot and scale](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L869-L880) | Recompute weights on deduplicated nominees with the main operands. Certify omitted tokens against both ends of each head’s band, using the effective main K and V. |

**An exact subset $E$ is the valid reuse.** At $v=2052$, tie all index scores so the first 512 quartets win. Give one token in the excluded quartet main weight 2,048 and value one, and the other 2,051 tokens weight one and value zero. Selected attention returns zero. Full attention returns $2048/4099$. Increasing the excluded token’s main logit leaves the tied index mask unchanged in this prepared-operand witness. No tail-spread or omitted-mass bound follows from these scores. A full-prefix fallback needs access to all visible tokens. The fixed 2,051-entry selected-ID bank can also overflow if sinks or local tokens enlarge a union. [Mask capacity](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseAttention.h#L28-L35) · [Tie selection and emitted IDs](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L308-L342) · [Two-sided tail hypothesis](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L64)

**Exact QSA layer ledger.** Put $S=\sum_{v=1}^N s(v)$ and $I=\sum_{v=2052}^N\lfloor v/4\rfloor$. Main work is $24576S$ FLOPs and $2048S$ FP16 KV payload bytes with sibling reuse. Per index replica, four width-128 dots cost $1024I$ FLOPs and a single FP32 pooled-panel read costs $512I$ bytes. Materializing each score adds $4I$ written bytes before selection rereads. [Row sums and index charges](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L473)

| $N$ | Selected pairs/head $S$ | Ranked row-pools $I$ | Selected QK+PV FLOPs | Index dot FLOPs | Selected KV bytes | Pooled-panel bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 6,295,552 | 1,570,816 | 154,719,485,952 | 1,608,515,584 | 12,893,290,496 | 804,257,792 |
| 16,384 | 31,479,808 | 33,025,024 | 773,647,761,408 | 33,817,624,576 | 64,470,646,784 | 16,908,812,288 |
| 65,536 | 132,216,832 | 536,329,216 | 3,249,360,863,232 | 549,201,117,184 | 270,780,071,936 | 274,600,558,592 |
| 262,144 | 535,164,928 | 8,589,343,744 | 13,152,213,270,528 | 8,795,487,993,856 | 1,096,017,772,544 | 4,397,743,996,928 |

At 262,144, a terminal row spends 67,108,864 FLOPs on index dots alongside 50,331,648 selected main FLOPs. Its pooled panels occupy 32 MiB versus 4 MiB of selected KV payload. Reusing every native nominee also changes the exact-32 schedule in §1. Its exact-token count becomes at least $S$. [Prefill and terminal decode](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L473)

### 42 · Tier-2 staging headroom and native arithmetic

| Per-owner Chebyshev state | Features | FP32 bytes | MI50 / 7900 XTX, 64 KiB LDS free before allocation | RTX 3090, 48 KiB SMEM free before allocation |
|---|---:|---:|---:|---:|
| Rank 8, degree 2 | 45 | 46,260 | 19,276 B left | 2,892 B left |
| Rank 5, degree 3 | 56 | 57,568 | 7,968 B left | 8,416 B over |
| Rank 9, degree 2 | 55 | 56,540 | 8,996 B left | 7,388 B over |

The limits of **63 and 47 features** assume a packed, standalone state. With $g$ live owners, $b$ buffers and $J$ bytes already committed, the cap becomes $\lfloor(C-J)/(1028bg)\rfloor$. The pinned CUDA FP16 kernel’s double buffer alone takes 18,432 B, plus shared queries and probabilities. Adding the smallest state to that buffer requires 64,692 B, above this RTX carveout. A classic ROCm path declares 36,864 B total LDS, leaving 28,672 B out of 65,536, below even the 45-feature state. Separate staging or a different tile layout would be needed on these paths. These are byte feasibility checks for the specified budgets. [CUDA shared arrays](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAQwenSparseFP16Attention.cuh#L473-L478) · [ROCm LDS arrays](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L939-L943) · [Packed capacities](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L205) · [State ledger](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L455)

| Native boundary | Source-level finding | Full-prefix integration consequence |
|---|---|---|
| KV publication and visibility | Retained ROCm and CUDA code can rotate or transform keys before the FP16 ring write. Accepted speculative rows determine the surviving partial suffix. [ROCm ring write](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L2608-L2635) · [CUDA ring write](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/qwen4exp/CUDARetainedQSA.cu#L670-L702) · [Acceptance commit](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L1216-L1237) | Bind summaries to the request, layer, KV owner, logical interval, ring incarnation and read-time transform. Publish them with KV and roll back rejected rows. Retain or restore prefix KV for dense replay. |
| CUDA and ROCm arithmetic | CUDA groups four or six sibling heads per tile, rounds scaled Q to half, stores scaled probabilities in half and reduces the denominator in FP32. Two ROCm paths zero a tile contribution when its maximum is more than 40 below the running maximum. [CUDA grouping](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAQwenSparseFP16Attention.cuh#L427-L452) · [Scaled Q](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAQwenSparseFP16Attention.cuh#L480-L491) · [PV and denominator](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAQwenSparseFP16Attention.cuh#L595-L608) · [First ROCm cutoff](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2353-L2369) · [Second cutoff](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2742-L2759) | A mathematical full-prefix word needs a bound for every positive tail contribution. Reproducing a particular executable word additionally requires its casts, cutoff and reduction order. |
| Partial fold and output | The generic fold normalizes, optionally rotates values and gates the output. Retained CUDA folds and quantizes, retained ROCm divides by the sigmoid denominator before SingleQ8, and the grouped verifier has its own ordered partial fold. [Generic output](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L1196-L1214) · [CUDA retained output](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/qwen4exp/CUDARetainedQSA.cu#L834-L898) · [ROCm retained output](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L3066-L3099) · [Grouped verifier](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.cuh#L488-L539) | A certified ungated coordinate needs an explicit handoff. A BF16 certificate for it cannot certify a downstream grouped Q8 scale or every emitted code. |

## 3. Honestly Refuted / Narrowed Ideas

### 41 · What makes the projected tree fail

**Separate maxima can make the raw split $\sqrt2$ wider.** For $Q=[1\ \ 0]$, keys $\{\pm e_1,\pm e_2\}$ and $u=(1,1)$, true support is 1, the isotropic ball gives $\sqrt2$ and the split gives 2. Different keys attain its two maxima. Since $r,s\le R$, Cauchy–Schwarz gives $L_{\rm split}\le\lVert u\rVert\sqrt{r^2+s^2}\le\sqrt2\,\lVert u\rVert R$, so the factor is sharp. The raw split exceeded the ball in **2,672/7,800** grid cases. Diagonal rescaling also needs a guard. On keys $\pm(1,2)$ and query $e_1$, scaling the query by $\operatorname{diag}(2,1)$ and the key by its inverse raises the ball bound from $\sqrt5$ to $\sqrt{17}$. [Separate maxima](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L135) · [Scaling witness](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L203) · [Exact frequency](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L29)

**The winning fixtures require joint query/key alignment and bounded value spread.** Small projected queries against the broad key directions and a small complement spread made the guard effective. In the standard-library controls ordinary isotropic queries replayed **1,023/1,024** rows. A needle at zero-based token 513 forced **511/511 visible prefixes** to replay, or 511 of all 1,024 rows. In the separate NumPy pilot, widening values tenfold or tightening the tolerance to $10^{-4}$ each replayed 894 rows out of 1,024. Removing the spectral break while retaining exponent 1.2 replayed 1,023. At 16K a cold gapped decode spent 85.984 ms on build and query against 12.078 ms dense (**0.14×**), despite accepting the root. The basis-fit cost and acceptance rate on held-out, trained QFN activations were unmeasured. The FP64 pilot’s numerical margin was empirical. A native certificate must bound rounding in the projections, means, extrema, exponentials and reductions. [Query controls](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L124) · [First failing prefixes](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L285) · [Inclusive cost criterion](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L246)

**Empirical refutation on trained QFN activations.** Subsequent measurement on real trained `Qwen3.8-Flash-Next` post-RoPE activations (`L3, L23, L43`, disjoint Prompt A/B, `N ∈ {595, 2048, 4096}`) directly refutes Track 41 on QFN: keys are high-rank and flat (Prompt A `k=16` captures `34–48%` in-dist and **`18.6–32.9%`** held-out), queries are `2.5×` more aligned with leading key PCs than isotropic (`14.1–17.5%` vs `1/1024`), and real value oscillation is **`S_V = 4.68–8.92`** (`100–180×` the pilot's `0.05`). Held-out Prompt B (`k ∈ {8, 16, 32}`, Full-256 and NoPE-192) yields `med(ρ) = 21.1–29.5` -> **`0.00%` block accept** and **`99.2–100.0%` dense replay** (`1/128` trivial `end=1` singleton only); in-distribution (`Prompt A -> Prompt A`) still gives `min(ρ) = 18.40–20.36` (**`0.000%` accept** at `10⁻³` and `10⁻²`), and even **oracle per-block `k=16` SVD** leaves `min(L_split) = 16.27–21.01` (`med = 24.46–28.73`). [Trained QFN & MI50 empirical audit](qfn_empirical_trained_qfn_mi50_audit.md#24-track-41--track-42--guarded-rank-k-anisotropic-envelope-fenwick-tree)

**A small key cover gives no comparable query cover (OpenAI 329).** At unit $\ell_\infty$ radius, $K=\tfrac12 B_1^d$ fits in one cube. Its polar $K^\circ=2B_\infty^d$ needs exactly $2^d$. Distinct corners are distance four apart and centers $(\pm1,\ldots,\pm1)$ attain the count. This refutes the fixed-scale inference behind a dual-tree shortcut. A projected grid can bound logits when every assigned key satisfies both the projected and complement budgets. A small average clustering cost leaves individual outliers unconstrained. [Metric-entropy duality](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/docs/329.md) · [Polar body](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L286) · [Corner lower bound](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L311) · [Matching cover](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L326) · [Per-key lift](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L210) · [Metric clustering background](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/docs/125.md)

The covering and clustering results motivate candidate blocks. Acceptance still needs their measured extrema. A grid with $m+1$ cells per coordinate has $(m+1)^k$ centers. Even zero complement error leaves projected logits unconstrained. In one dimension, keys $jL$ with unit query force any block of two distinct keys to have mean-centered radius at least $L/2$ for $L>0$. A smaller opening threshold therefore visits singletons. [Projected grid count](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L238) · [OpenAI 092, convex-body coverings](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/docs/092.md) · [OpenAI 100, cylinder coverings](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/docs/100.md)

**Rank leaves a measurable residual (OpenAI 098).** For any orthonormal-row sketch, $\sum_i\lVert De_i\rVert^2=d-k$. On the centered block $\{\pm e_i\}$ at $(d,k)=(256,16)$ this sum is 240. At least one basis vector has complement norm at least $\sqrt{15/16}$, the exact RMS across the basis. The arithmetic mean can be smaller, as the two norms 0 and 1 at $(2,1)$ show. The finite trace calculation applies to linear orthogonal sketches. Result 098 addresses bi-Lipschitz embeddings of a compact Hilbert subset. [Dimension-reduction obstruction](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/docs/098.md) · [Codimension identity](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L341) · [Worst direction](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L357) · [Mean and RMS](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L369)

**Even metric distortion $E=1$ can change a logit (OpenAI 094).** In $\ell_p$, $1<p<\infty$, map $0$ to $0$ and $e_1$ to $(2^{-1/p},2^{-1/p})$. The only nonzero pairwise distance stays one. Using $e_1$ as query against keys $0,e_1$ changes the second dot from $1$ to $2^{1-2/p}$ for $p\ne2$, changing softmax. The valid transfer starts with a signed-logit bound $|s'_j-s_j|\le\delta$. It places each weight between $e^{-\delta}w_j$ and $e^\delta w_j$ and bounds a coordinate’s output change by $D_v\tanh(\delta/2)$ for value diameter $D_v$. An exact linear encoding of all ambient vectors also needs at least $d$ coordinates if it is injective. [Metric distortion result](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/docs/094.md) · [Injective dimension](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L259) · [Weight interval](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L268) · [Softmax transfer](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L276)

### 42 · Tail mass, range and discovery each need evidence

OpenAI 139 concerns exact value-and-gradient queries to continuous, strongly log-concave potentials. Token logits may be $(L,0,L)$ for any $L>0$. At $L=\ln2$ the weights are $(2,1,2)$, violating discrete midpoint log-concavity since $1^2<2\cdot2$. Subpolynomial sampling in that oracle model supplies no token index. Likewise, OpenAI 234’s ensemble pressure limit assumes a spectral law and Haar eigenvectors. A deterministic head-row has no such assumption. [Log-concave sampling](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/docs/139.md) · [Discrete counterexample](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L232) · [Spin-glass pressure hypotheses](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/docs/234.md)

The pinned QSA mask gives an exact subset once all nominees are rescored on main Q/K. Its exhaustive index work and two score spaces leave no tail certificate. Even a selector that finds all large main weights can leave a single very negative logit and a wide two-sided tail. An exact-token budget below $N/2$ also cannot extract a heavy set of size $N/2$. Dense fallback after a capped probe preserves correctness. A positive fraction of long replays can restore quadratic work. [Exhaustive index dots](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L229-L258) · [Main token logits](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L869-L880) · [Required range evidence](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L64) · [Extraction limit](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L214)

A normalized tail mean alone loses mass information. Give the exact set mass one and value one, and a zero-valued tail true mass one but estimated mass three. The full outputs differ by $1/4$. On a uniform 4,096-token row, placing $+1$ on any 64 selected tokens and $-1$ elsewhere gives truncation error $63/32$. Conversely, a single exact needle of mass $s$ and value $a$ against a flat tail of mass $m$ and mean $b$ yields $b+s(a-b)/(s+m)$. Sink damping on one row does not imply inter-row contraction. Two rows with sink laws $(1-t,t)$ and $(t,1-t)$ have TV distance $1-2t$ for $0\le t\le1/2$ despite putting all mass on the same sink set. [Lost denominator](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L162) · [Diffuse truncation](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L166) · [Needle correction](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L173) · [Common minorant condition](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L138)

### 43 · Limits of the adjacent-field transfers

**Invariant subspaces.** The `isp-hilbert-spaces` counterexample is a bounded operator on infinite-dimensional complex $\ell^2$. Every finite complex matrix of dimension at least two has an eigenvector spanning a proper invariant line. A finite real key Gram matrix $K^\top K$ even has an orthogonal eigenbasis with nonnegative eigenvalues. An invariant line by itself supplies no energy-decay rate or uniform logit error. [Pinned invariant-subspace project](https://github.com/anthropics/formal-math/tree/6bb031d7ecd6f25331359cd20e5d4333f389da9b/isp-hilbert-spaces) · [Finite invariant line](../MLResearch/GQAAdjacentFieldTransfers.lean#L1266) · [Gram spectral theorem](../MLResearch/GQAAdjacentFieldTransfers.lean#L1282)

**Thorp shuffle and Hadamard mixing (OpenAI 238).** A common coordinate permutation preserves dots and preserves the number of nonzeros exactly. A one-sparse vector stays one-sparse, however well the permutation mixes card positions. At width $D=2^d$, $k$ rounds of $D/2$ pair switches touch $kD$ coordinates. A normalized power-of-two Hadamard transform sends one coordinate basis vector to $D$ entries of magnitude $1/\sqrt D$ and preserves main dots when both operands receive the same orthogonal transform. A fast butterfly costs $O(D\log D)$ arithmetic. Shuffle mixing time supplies no such amplitude-spreading bound. [Thorp mixing result](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/docs/238.md) · [Permutation invariants and switch cost](../MLResearch/GQAAdjacentFieldTransfers.lean#L1334) · [Power-of-two sign matrix](../MLResearch/QSAMoonshotHadamardQuant.lean#L70) · [Dot preservation](../MLResearch/QSAMoonshotHadamardQuant.lean#L100)

**Needle capacity and approximate rank (OpenAI 229).** The noiseless identity channel on $N$ tokens has $Y=X$, so $I(X;Y)=H(X)$ and the uniform input attains capacity $\ln N$ nats. Distinct needle rows have TV distance one. A factorization $UV$ with per-row $\ell_1$ error strictly less than one against $I_N$ is nonsingular by strict diagonal dominance, hence its inner width is at least $N$. With unit diagonal and off-diagonal magnitudes at most $\varepsilon$, the weaker entrywise criterion gives $\operatorname{rank}(A)\ge N/(1+(N-1)\varepsilon^2)$. The simplex Gram attains $N-1$ at $\varepsilon=1/(N-1)$. These obstructions apply to the stated channel and factorization. An explicitly represented needle plus a background sum can still be cheap to apply. [Tree reconstruction and capacity source](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/docs/229.md) · [Noiseless capacity](../MLResearch/GQAAdjacentFieldTransfers.lean#L1414) · [Row-error threshold](../MLResearch/GQAAdjacentFieldTransfers.lean#L1348) · [Entrywise bound](../MLResearch/GQAAdjacentFieldTransfers.lean#L1369) · [Exact rank witnesses](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L868)

## 4. Machine-Checked Lean 4 Proof Inventory (84 Public Theorems)

Each link lands on the public theorem declaration. The three modules contribute 28 theorems apiece. Private lemmas and definitions are excluded from this count.

### 41 · GQAAnisotropicCoveringAndSketch (28)

| Public theorem | Verified result |
|---|---|
| [dot_cs](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L67) | The absolute signed logit is bounded by the product of Euclidean lengths. |
| [dot_box](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L77) | Coordinate half-widths enclose each dot by the box support function. |
| [box_attained](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L84) | The corner with signs chosen by the query attains the box support. |
| [ortho_split](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L96) | The ambient dot is the sum of the projected and complement dots when $QQ^\top=I$. |
| [energy_split](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L113) | Projected and complement squared lengths sum to the ambient squared length. |
| [split_encloses](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L118) | The smaller projected ball/box bound plus the complement allowance encloses the absolute dot. |
| [guarded_encloses](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L128) | Taking the minimum of a valid bound and the ambient ball retains enclosure and never widens the ball. |
| [separate_maxima_gap](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L135) | Two coordinate keys realize different maxima. The raw split at $(1,1)$ exceeds the ambient ball. |
| [fourfold_secant_gain](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L154) | For positive $r$, the secant excess at $4r$ strictly exceeds 16 times the excess at $r$. |
| [split_secant](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L168) | Zero-sum centered logits bounded by $\rho$ give mass between $na$ and $na\cosh\rho$. |
| [dual_transform](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L180) | Dual transforms with $A^\top T=I$ bound the original dot by the product of transformed lengths. |
| [diagonal_opt](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L188) | Balancing $w_i^2a_i=b_i$ attains $\sum_i a_ib_i$ in the scaled norm product. |
| [scaled_bound_can_grow](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L203) | The scaled bound $\sqrt{17}$ strictly exceeds the isotropic $\sqrt5$ in the two-coordinate witness. |
| [lift_cover](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L210) | A projected displacement budget and a per-key complement budget of $\tau/2$ each give signed-logit error at most $\tau$. |
| [cube_grid](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L238) | An $(m+1)^k$ product grid covers its coordinate cube with coordinate error at most $e$. |
| [prefill_crossover](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L246) | For token cost $T>0$, build $B$, visits $V$ at cost $C$ and replay count $X$ beat $P$ token evaluations iff $X+(B+VC)/T<P$. |
| [pooled_budget](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L252) | Per-block errors bounded by $\epsilon$ times lower mass yield pooled relative error at most $\epsilon$ for a positive total floor. |
| [linear_dim](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L259) | A linear map $\mathbb R^d\to\mathbb R^k$ with trivial kernel requires $d\le k$. |
| [weight_interval](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L268) | Additive logit error $\delta$ gives multiplicative weight factors $e^{-\delta}$ and $e^\delta$. |
| [embedding_softmax](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L276) | Signed-logit error at most $(E-1)\gamma$ bounds softmax mean error by value diameter times $\tanh((E-1)\gamma/2)$. |
| [polar_small](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L286) | The polar of the half-unit $\ell_1$ ball is the $\ell_\infty$ cube of radius two. |
| [primal_one_cover](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L303) | A unit cube centered at zero covers the entire primal body. |
| [polar_cover_lower](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L311) | A unit-radius cover of all polar corners needs at least $2^d$ centers. |
| [polar_cover_upper](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L326) | The $2^d$ centers with coordinates $\pm1$ cover the entire polar cube at unit radius. |
| [basis_residual_energy](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L341) | Squared complement lengths of the coordinate basis sum to $d-k$. |
| [basis_residual_max](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L357) | For $d>0$ some basis direction has squared complement length at least $1-k/d$. |
| [mean_norm_obstruction](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L369) | The sum of basis residual norms is at least $d-k$. Norms 0 and 1 have mean strictly below their RMS. |
| [uncertain_center_mass](../MLResearch/GQAAnisotropicCoveringAndSketch.lean#L382) | Center-logit uncertainty $\eta$ expands the mass endpoints to $ne^{z_0-\eta}$ and $ne^{z_0+\eta}F$. |

### 42 · GQAHybridNearLinearAndLlaminar (28)

| Public theorem | Verified result |
|---|---|
| [cut_disjoint](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L40) | The exact set is disjoint from the visible prefix after removal of that set. |
| [three_sums](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L44) | The two nested exact tiers and their remaining tail partition any visible sum under the subset hypotheses. |
| [union_catches](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L50) | A token nominated by any of 12 siblings belongs to the shared union. |
| [projected_box](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L55) | The projected box support plus a bounded residual encloses a signed logit deviation. |
| [tail_width](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L64) | A common two-sided band on the tail bounds every surviving pairwise logit difference by the band width. |
| [state_contract](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L72) | Contracting shared feature sums with per-head coefficients equals the individual weighted readout. |
| [replace_once](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L79) | Correcting a full approximate sum once per exact token leaves approximate weights only outside the exact set. |
| [projected_relative](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L87) | Relative polynomial error $b$ and projected-weight error $c$ compose to $b(1+c)+c$ against the true weight. |
| [residual_identity](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L99) | Centering numerator and mass differences at the candidate quotient recovers the exact error after division by true mass. |
| [master_eta](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L106) | A residual enclosure $B$ and positive mass floor $L$ certify coordinate error at most $B/L$. |
| [tail_budget](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L114) | Relative weight error and centered value radius bound the residual by their product times true tail mass. |
| [sink_damping](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L126) | The tail mass fraction times a nonnegative budget is at most $(1-Z_0/Z)$ times that budget. |
| [sink_floor](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L134) | A total-mass upper bound $U$ gives the normalized sink floor $m/U$. |
| [common_component](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L138) | Removing an identical component of weight $a$ leaves a factor $1-a$ on the residual rowwise $\ell_1$ distance. |
| [cell_word](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L148) | Strict enclosure inside a cell on which rounding is constant certifies the emitted word. |
| [fallback_safe](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L155) | Returning the dense value whenever the error bound exceeds tolerance meets that tolerance in both branches. |
| [mass_counterexample](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L162) | Replacing zero-valued tail mass one by three changes the full output by $1/4$. |
| [diffuse_gap](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L166) | Every size-64 selection on a uniform 4,096-token row admits values giving error $63/32$ after renormalization. |
| [needle_plus_flat](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L173) | A needle of mass $s$ and value $a$ changes a flat tail mean $b$ by $s(a-b)/(s+m)$. |
| [selected_identity](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L183) | QSA preserves the full visible count through 2,051 tokens. |
| [selected_cliff](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L189) | The selected counts at 2,051, 2,052 and 262,144 tokens are 2,051, 2,048 and 2,048. |
| [shared_build](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L194) | One build and 12 readouts save exactly 11 builds relative to 12 independent builds and readouts. |
| [state_fits](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L200) | Packed state fits in $C$ bytes iff its feature count is at most $\lfloor C/1028\rfloor$. |
| [local_limits](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L205) | The two capacities are 63 and 47 features. The $(5,3),(8,2),(9,2)$ examples use 56, 45 and 55. |
| [cap_fallback](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L210) | A capped probe followed by dense replay costs at most dense work plus the cap. |
| [half_heavy](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L214) | An exact set smaller than $\lfloor n/2\rfloor$ cannot contain a heavy set of that cardinality. |
| [secant_residual](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L221) | A block contributes centered numerator error plus mass error times the distance from its value center to the candidate output. |
| [midpoint_nonconcave](../MLResearch/GQAHybridNearLinearAndLlaminar.lean#L232) | For every $L>0$, the triple $(L,0,L)$ violates midpoint concavity. |

### 43 · GQAAdjacentFieldTransfers (28)

| Public theorem | Verified result |
|---|---|
| [whitney_unique](../MLResearch/GQAAdjacentFieldTransfers.lean#L101) | Each strict causal pair has a unique separating dyadic sibling tile, and every tile pair is strict causal. |
| [whitney_scale_card](../MLResearch/GQAAdjacentFieldTransfers.lean#L128) | Scale $s<L$ has $2^{L-1-s}$ tiles with two sides of length $2^s$ and all keys before all queries. |
| [whitney_conservation](../MLResearch/GQAAdjacentFieldTransfers.lean#L142) | Total tile count is $2^L-1$ and total area is $\binom{2^L}{2}$. |
| [whitney_contract](../MLResearch/GQAAdjacentFieldTransfers.lean#L171) | A separated tile readout equals a query contraction against pre-aggregated key/value factors. |
| [whitney_work](../MLResearch/GQAAdjacentFieldTransfers.lean#L183) | Work is $2^L\sum_s r_s$, bounded by $2^LLR$ for bounded rank and by $2^LR/(1-\theta)$ under geometric decay. |
| [axis_three](../MLResearch/GQAAdjacentFieldTransfers.lean#L337) | The signed-axis rule is normalized, nonnegative and symmetric and matches directional moments through degree three. |
| [orbit_five](../MLResearch/GQAAdjacentFieldTransfers.lean#L396) | The signed orbit lies on the radius-$\sqrt d$ sphere and matches spherical directional moments through degree five. |
| [single_shell](../MLResearch/GQAAdjacentFieldTransfers.lean#L491) | At squared radius $d>0$, the radial fourth moment is $d^2$, strictly below the Gaussian $d(d+2)$. |
| [radial_five](../MLResearch/GQAAdjacentFieldTransfers.lean#L510) | Adding origin mass and rescaling a symmetric degree-five shell restores Gaussian moments through degree five. |
| [axis_cosh](../MLResearch/GQAAdjacentFieldTransfers.lean#L598) | The signed-axis exponential average equals an average of coshes, is positive, and has a fourth-order bound on its quadratic remainder. |
| [favor_certificate](../MLResearch/GQAAdjacentFieldTransfers.lean#L648) | A nonempty key sum has positive mass. Matched truncated moments and a directional bound control kernel error by two Taylor remainders. |
| [coupling_lipschitz](../MLResearch/GQAAdjacentFieldTransfers.lean#L715) | A nonnegative coupling bounds the difference of marginal averages by its average pointwise cost. |
| [transport_mass](../MLResearch/GQAAdjacentFieldTransfers.lean#L765) | With a common upper logit $M$, mass error is bounded by $e^M\lVert u\rVert$ times the coupled key displacement. |
| [transport_value](../MLResearch/GQAAdjacentFieldTransfers.lean#L785) | Numerator error is bounded by $e^M(C_v+B\lVert u\rVert C_k)$ for coupled value and key costs $C_v,C_k$ and representative value norm bound $B$. |
| [transport_ratio](../MLResearch/GQAAdjacentFieldTransfers.lean#L829) | Mass error $e<\widehat Z$ and numerator error $f$ give normalized error at most $(f+\lVert\widehat y\rVert e)/(\widehat Z-e)$. |
| [atomic_modes](../MLResearch/GQAAdjacentFieldTransfers.lean#L852) | Aggregating repeated mode weights preserves the sum of every observable on the modes. |
| [e8_cover](../MLResearch/GQAAdjacentFieldTransfers.lean#L934) | Every real eight-vector is within squared distance one of $E_8$. |
| [lattice_holes_rate](../MLResearch/GQAAdjacentFieldTransfers.lean#L1067) | Deep holes attain squared radii one and two. $\mathbb Z^8$ covers at squared radius two and the displayed $E_8$ basis generates the lattice with determinant magnitude one. |
| [secant_cover](../MLResearch/GQAAdjacentFieldTransfers.lean#L1116) | At every positive scale the cubic lattice’s covering-radius secant excess exceeds twice the $E_8$ excess. |
| [tt_rss](../MLResearch/GQAAdjacentFieldTransfers.lean#L1140) | For pairwise orthogonal stage residuals summing to the error, squared error equals their summed energies and is bounded by summed squared budgets. |
| [qtt_prefix](../MLResearch/GQAAdjacentFieldTransfers.lean#L1237) | A two-state tensor-train contraction sums exactly the words with binary index at most the query index. |
| [finite_invariant_line](../MLResearch/GQAAdjacentFieldTransfers.lean#L1266) | A complex matrix in dimension at least two has a nonzero eigenvector spanning a proper line. |
| [gram_spectral](../MLResearch/GQAAdjacentFieldTransfers.lean#L1282) | The finite real Gram $K^\top K$ has an orthogonal diagonalization and nonnegative eigenvalues. |
| [rs_crest](../MLResearch/GQAAdjacentFieldTransfers.lean#L1305) | The Rudin–Shapiro pair conserves unit-circle energy $2\cdot2^k$. The first polynomial has $2^k$ sign coefficients and crest at most $\sqrt2$. |
| [shuffle_cost](../MLResearch/GQAAdjacentFieldTransfers.lean#L1334) | Common permutation preserves dots and support size. At width $2^d$, $k$ rounds of pair switches account for $k2^d$ coordinate touches for $d>0$. |
| [needle_factor](../MLResearch/GQAAdjacentFieldTransfers.lean#L1348) | If every row of a width-$r$ factorization has $\ell_1$ error below one against the corresponding row of $I_n$, then $n\le r$. |
| [perturbed_identity](../MLResearch/GQAAdjacentFieldTransfers.lean#L1369) | A unit diagonal and off-diagonal magnitudes at most $\varepsilon$ imply $n\le\operatorname{rank}(A)(1+(n-1)\varepsilon^2)$. |
| [needle_channel](../MLResearch/GQAAdjacentFieldTransfers.lean#L1414) | Maximum input entropy is $\ln n$, attained by the uniform law. Distinct noiseless needle rows are at TV distance one. |

## 5. Verification Transcript

### Repository-wide paranoid Lean gate

Lean 4.34.1 completed **3,633 build jobs** with warnings treated as errors. The linter passed. MLAudit verified **14,829 declarations across 68 modules** at `trustLevel=0`. The source inventory contains **1,851 public theorems**, including the 84 above. [Lake configuration](../lakefile.toml) · [Paranoid audit driver](../scripts/Audit.lean)

```sh
lake build --wfail
lake lint
lake test
awk '/^theorem / { n++ } END { printf "%d public theorems\n", n }' MLResearch/*.lean
```

```text
Build completed successfully (3633 jobs).
Running linter on specified modules: [MLResearch]
-- Linting passed for MLResearch.
MLAudit PASSED: 68 modules, 14829 declarations verified at trustLevel=0 (axioms ⊆ {propext, Classical.choice, Quot.sound}; 0 sorry/admit/unsafe/custom-axioms/overrides).
1851 public theorems
```

### Deterministic Python stdout

Run from the repository root with assertions enabled. CPython 3.10.12 exited with status 0 and produced **76 lines, 5,529 UTF-8 bytes including the final LF**. The SHA-256 of stdout is `d9b22825fd186e003ce6afa1960c5d0d43463821dd8d22cbca37a49ab2801961`. [Experiment entry point](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L910)

```sh
python3 -B -Werror qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py
```

```text
QFN verification | deterministic causal GQA

Track 41. Anisotropic covering and sketch
  7,800 enclosures | 4,648 tighter | 480 tied | 2,672 raw-split wider | 0 violations
  separate_maxima_gap | raw 2 / ball √2 = √2. Fourfold radius reduction gives secant gain 225/8 > 16.
  Primal/polar unit covers 1 / 2^d (d=1..8). Basis residual energy 240 = 256 - 16.
  Fenwick prefill, width 256, rank 16, 12 siblings (FLOP model)
      N     dense head pairs   head visits  replay ball/split       dense FLOPs          ball+box          guarded
    256              394,752        12,300        255/0           419,624,448       458,043,448       94,455,936
   1024            6,297,600        61,452      1,023/0         6,675,486,720     6,861,675,064      411,586,688
   4096          100,687,872       294,924      4,095/0       106,653,769,728   107,528,651,320    1,781,657,728
  16384        1,610,711,040     1,376,268     16,383/0      1,705,844,244,480  1,709,864,362,552    7,668,134,016
      N      dense/ball+box           dense/guarded
    256       52453056/57255431          1092772/245979  (4.44x)
   1024     834435840/857709383        52152240/3215521  (16.22x)
   4096  13331721216/13441081415      833232576/13919201  (59.86x)
  16384  213230530560/213733045319     4442302720/19969099  (222.46x)
  isotropic queries | 1,023/1,024 rows replayed (first visible length 2).
  residual needle at token 513 | 511/1,024 rows replayed (first visible length 514).
PASS  Track 41

Track 42. Hybrid near-linear GQA and Llaminar
  400/400 rational four-tier H-GQA identities and certificates. Sink damping reaches βδ (δ=3/32).
  Gate                 accepted  dense fallback    silent failures
  Absolute 1/64             282             118    0
  Strict BF16 cell          236             164    0
  b175b9e5 QSA | 2051 → 2051 | 2052 → 2048 | 262144 → 2048
  FP32 owner state | MI50/XTX LDS 65536 // 1028 = 63 | RTX 3090 SMEM 49152 // 1028 = 47
  Rank  degree  features    bytes    MI50/XTX    RTX 3090
     8       2        45   46,260        fits        fits
     5       3        56   57,568        fits        over
     9       2        55   56,540        fits        over
  Prefill contraction FLOPs (index dots per replica, exact-32 hybrid schedule)
       N             dense               QSA         QSA index       polynomial             tree
    4096   206,208,761,856   154,719,485,952     1,608,515,584    3,453,062,144    4,412,885,712
   16384  3,298,736,209,920   773,647,761,408    33,817,624,576   13,849,103,360   18,541,601,328
   65536  52,777,363,439,616  3,249,360,863,232   549,201,117,184   55,433,268,224   77,502,839,184
  262144  844,428,151,357,440  13,152,213,270,528  8,795,487,993,856  221,769,927,680  323,105,624,304
  Prefill payload bytes (sibling reuse, one index replica, two owners)
       N           dense KV        16-row tile             QSA KV        pool panels       exact-32 KV
    4096     17,184,063,488      1,077,936,128     12,893,290,496        804,257,792       267,419,648
   16384    274,894,684,160     17,196,646,400     64,470,646,784     16,908,812,288     1,072,726,016
   65536  4,398,113,619,968    274,945,015,808    270,780,071,936    274,600,558,592     4,293,951,488
  262144  70,369,012,613,120  4,398,314,946,560  1,096,017,772,544  4,397,743,996,928    17,178,853,376
  Terminal decode FLOPs and payload bytes
       N      dense FLOPs      QSA FLOPs    index FLOPs      dense KV       QSA KV   pool panels
    4096      100,663,296     50,331,648      1,048,576     8,388,608    4,194,304       524,288
   16384      402,653,184     50,331,648      4,194,304    33,554,432    4,194,304     2,097,152
   65536    1,610,612,736     50,331,648     16,777,216   134,217,728    4,194,304     8,388,608
  262144    6,442,450,944     50,331,648     67,108,864   536,870,912    4,194,304    33,554,432
  OpenAI Result 139 | logits (ln 2, 0, ln 2) violate midpoint log-concavity (1 < 4).
PASS  Track 42

Track 43. Adjacent field transfers
  Whitney partition of the strict causal triangle
   L      N    rectangles   strict pairs    rank-8 work    geometric work
   4     16            15            120            512               240
   6     64            63          2,016          3,072             1,008
   8    256           255         32,640         16,384             4,080
  10  1,024         1,023        523,776         81,920            16,368
  12  4,096         4,095      8,386,560        393,216            65,520
  Constant rank costs 8 N log2(N). Geometric budgets cost 16(N-1), or 15N for integer ranks.
  Kernel attention (100 distinct rows)         negative denominators
  Signed axes (3-design)                         0/100
  Signed pairs + radial shell (5-design)         0/100
  Signed orbit + radial shell (5-design)         0/100
  Random Maclaurin (8 features)                 46/100
  All three quadratures have zero trial variance in mass and normalized output.
  Bimodal 2-atom W1 = 3/512 | minimum ball diameter/W1 = 2056/3x
  Minimum centroid secant / transport mass half-width ratio ≈ 31.98x.
  Voronoi radii E8 = 1, Z^8 = √2 | cubic/E8 secant excess 2.1694x at unit scale (>2x).
  Orthogonal RSS | TT-SVD error² = 26+41 = 67 | HOSVD error² = 26+20+25 = 71
  Rudin–Shapiro k=0..8 | ±1 coefficients | all unit-circle crest factors ≤ √2
  Needle capacity = ln N (uniform input), distinct-row TV = 1.
  Perturbed identity | rank ≥ N/(1+(N-1)ε²), attained at N-1 for the simplex Gram.
PASS  Track 43
```
