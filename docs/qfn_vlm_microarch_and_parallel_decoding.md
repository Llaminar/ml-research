# Training-free visual token merging, GPU scheduling, lattice quantization and parallel decoding for Qwen3.8-Flash-Next

## Overview and unit of work

**A repeated visual key can represent arbitrarily different values exactly.** For one attention row, keep the visible multiplicity and the arithmetic value centroid. At 16,384 visual tokens and 1,024 groups, this divides QK pair count by 16. The factor of 256 requires reducing query rows as well. For video, repeated pre-rotation keys can still produce different scores at different position IDs. At 16 frames, separating the invariant coordinates of Qwen3.8-Flash-Next (QFN) saves **85.693359375% of QK coordinate products** under the fixed-spatial-ID condition. [Group identity](../MLResearch/VLMTokenMergingAndMRoPE.lean#L62) · [Pair counts](../MLResearch/VLMTokenMergingAndMRoPE.lean#L74) · [Video product counts](../MLResearch/VLMTokenMergingAndMRoPE.lean#L572)

**Whole-tile assignment, buffer depth and quantizer shape have different limits.** At 83 equal-cost output tiles on 82 workers, whole-tile GEMM fills only 83 of 164 available tile slots. Stream-K can recover the idle compute time if partial-tile fixups fit inside the saving. Each extra buffer stage consumes on-chip memory. The $D_4$ lattice cuts high-rate mean squared error (MSE) by **8.07612%** at equal cell volume, while a finite two-bit-per-dimension codebook can increase MSE even at the same cardinality. [Wave minima](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L142) · [Residency optimizer](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L371) · [24-cell calculation](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L495) · [Finite Gaussian codebooks](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L519)

**A verifier’s offer distribution determines the value of its rows.** On one binary target, single-draft acceptance, SpecInfer sequential acceptance, SpecTr K-SEQ membership and optimal two-draft membership take four distinct values. At four draft rows, swapping a point distribution and a fair distribution reverses the width-versus-depth choice while keeping single-draft acceptance at $1/2$. [Four-way separation](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L510) · [Attaining transport plans](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L602) · [Row-budget reversal](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L752)

Q, K and V denote queries, keys and values. Attention counts cover one head and its visible keys. K/V bytes count the key and value payload at the stated precision. Multimodal rotary position embeddings (M-RoPE) assign rotary pairs to temporal, height and width axes. Scheduling results use equal-cost inner-loop iterations or cycles per tile. Decoding rewards count emitted tokens per verifier invocation, including one correction or bonus when the remaining horizon permits it. The experiment uses synthetic fixtures. Hardware timings in Section 2 come from the identified Llaminar revision. [End-to-end accounting](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L1041)

## 1. Advances Over Official Reference Kernels (Training-Free)

### Executive scorecard

| Explicit reference baseline | Training-free change | Result and conditions |
|---|---|---|
| **ToMe proportional attention / uncertified VLM visual token merging** | Certify the existing log-size bias per visible group and propagate key and value dispersion. | Equal scores preserve the full vector row. For approximate centroids, both the within-group and between-group coefficients have equality witnesses. [ToMe implementation](https://github.com/facebookresearch/ToMe/blob/main/tome/patch/timm.py) · [Centroid theorem](../MLResearch/VLMTokenMergingAndMRoPE.lean#L373) |
| **Dense Qwen2-VL / Qwen3-VL M-RoPE video attention and serial vision-encoder/LLM prefill** | Share the invariant dot and pre-RoPE payload across occurrences. Pipeline independent stages and cache effective encoder inputs in first-occurrence order. | At $F=16$, fixed spatial IDs save **70.3125% / 58.59375%** of coordinate products in the two heads. Encoder calls fall from $T$ to $U$ even when LLM completion time stays fixed. [Qwen2-VL configuration](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct/raw/main/config.json) · [Qwen3-VL configuration](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/raw/main/config.json) · [Order-sensitive makespan](../MLResearch/VLMTokenMergingAndMRoPE.lean#L658) |
| **Data-parallel (DP) whole-tile GEMM / Split-K GEMM** | Partition flattened tile iterations across workers and charge the exposed cost of partial reductions. | Stream-K reaches the aggregate-work lower bound, with at most one MAC-tile iteration of imbalance and at most $\min(M,S-1)$ affected output tiles. [Stream-K](https://arxiv.org/abs/2301.03598) · [Partition](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L63) · [Fixups](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L225) |
| **Synchronous single-stage loads / ad-hoc asynchronous GEMM pipelining** | Model slot reuse at compute completion, then choose depth from a finite set of SRAM-feasible candidates. | From $L+c$ cycles/tile at depth one to $c$ at depth $1+\lceil L/c\rceil$, provided copy issue bandwidth suffices. [CUTLASS pipelines](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html) · [Cycle time](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L297) |
| **Scalar $\mathbb Z^d$ quantization** | Compare normalized second moments at equal volume and repair parity for an exact nearest $D_n$ point. | High-rate MSE cuts of **3.77496% / 8.07612% / 13.98148%** for $A_2,D_4,E_8$. The $E_8$ gain is equivalent to **0.10864 bits/dimension**. [Conway–Sloane moments](https://neilsloane.com/doc/Me82.pdf) · [Parity optimum](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L586) |
| **Scalar FMA, LUT-GEMM and T-MAC bit-plane lookup** | Price building and reusing a sign-paired group table and charge its simultaneous footprint. | Two-bit, group-four Cartesian lookup first wins at **43 rows** under unit prices. A group-four binary bit plane needs **16 B** at FP16. [LUT-GEMM](https://proceedings.iclr.cc/paper_files/paper/2024/hash/a4f98ce85f440ee269b0df57b4368719-Abstract-Conference.html) · [T-MAC](https://arxiv.org/abs/2407.00088) · [Price table](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L668) |
| **Autoregressive (AR) greedy decoding / Lookahead Decoding** | Apply one causal rule to all old prefixes or verify candidate n-grams against their own histories. | Jacobi reaches the serial window in at most $K$ passes. A pool returns exactly the maximum longest common prefix (LCP). Frozen position-wise noise extends parity to a realized serial sample. [Lookahead Decoding](https://arxiv.org/abs/2402.02057) · [Fixation](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L46) · [Pool verifier](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L138) |
| **Single-draft speculation, SpecInfer and SpecTr multi-draft speculation** | Track the unnormalized sequential residual, compare it with joint offer capacities and price surviving physical paths. | With two binary drafts the sequential rate is $13/16$, K-SEQ reaches $(23+\sqrt{17})/32$, and optimal transport (OT) reaches $15/16$. [SpecInfer](https://arxiv.org/abs/2305.09781) · [SpecTr](https://proceedings.neurips.cc/paper_files/paper/2023/file/6034a661584af6c28fd97a6f23e56c0a-Paper-Conference.pdf) · [Binary rates](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L462) |

### 19A · Visible multiplicity and certified centroids

Fix a query, absorb $1/\sqrt d$ into $q$, and partition its visible keys into nonempty, disjoint groups. If the $m_g$ members of group $g$ have common scaled score $s_g$, their mass is $m_ge^{s_g}=e^{s_g+\ln m_g}$. Their vector numerator is $e^{s_g+\ln m_g}\bar v_g$ with $\bar v_g=m_g^{-1}\sum_{i\in g}v_i$. Summing and normalizing proves exact real-arithmetic proportional attention for duplicates **and for identical keys with unequal values**. ToMe already places the size bias after scaling. Here the proof specifies the row, mask and centroid for which equality holds. [ToMe attention](https://github.com/facebookresearch/ToMe/blob/main/tome/patch/timm.py) · [Mass and numerator](../MLResearch/VLMTokenMergingAndMRoPE.lean#L48) · [Visible partition](../MLResearch/VLMTokenMergingAndMRoPE.lean#L62)

With $N=16{,}384$ and $G=1{,}024$, dense visual self-attention evaluates $N^2=268{,}435{,}456$ pairs. K/V-only merging evaluates $NG=16{,}777{,}216$ (**16×** reduction). Merging Q+K+V evaluates $G^2=1{,}048{,}576$ (**256×**). Reconstructing all dense output rows in the second case requires equivalent query outputs within each group, including visibility and positional biases. Equal keys establish equality on the K/V side only. [Exact counts](../MLResearch/VLMTokenMergingAndMRoPE.lean#L74) · [Replay](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L44)

For approximate merging, let $\bar k_g,\bar v_g$ be arithmetic centroids, $R_{K,g},R_{V,g}$ bound member distances from them, and $\gamma_g=\|q\|_2R_{K,g}$. Write $\gamma=\max_g\gamma_g$, $R_V=\max_g R_{V,g}$ and $D_c=\max_{g,h}\|\bar v_g-\bar v_h\|$. Within a group, $w_i=e^{s_i}$ lies in $[a,b]$. The harmonic mean $h=2ab/(a+b)$ satisfies $\lvert w_i-h\rvert\le w_i(b-a)/(b+a)$. Subtract $h$ before weighting the zero-sum value offsets. Division by $\sum_iw_i$ bounds the shift of that group’s value by $R_{V,g}\tanh((\max s_i-\min s_i)/2)$. Opposite score offsets $\pm\gamma$ paired with value offsets $\pm R_V$ attain it. The rational replay gives error/bound **1.000000000000**. [Harmonic inequality](../MLResearch/VLMTokenMergingAndMRoPE.lean#L146) · [Attainment](../MLResearch/VLMTokenMergingAndMRoPE.lean#L206) · [Rational and vector fixtures](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L89)

Let $M_g=m_g e^{\bar s_g}$ with $\bar s_g=q^\top\bar k_g$, and let $W_g$ be the true exponential mass. Jensen’s inequality and the secant of the exponential on $[-\gamma_g,\gamma_g]$ give $1\le W_g/M_g\le\cosh\gamma_g$ because the score offsets sum to zero. The group-logit perturbations $\log(W_g/M_g)$ thus have range at most $\log\cosh\gamma$. Center that interval at its midpoint to obtain the between-group term. For the proportional-centroid estimate $\hat Y$ and dense output $Y$,

$$
\|Y-\hat Y\|\le D_c\tanh\!\left(\frac{\log(\cosh\gamma)}4\right)+R_V\tanh\gamma
\le D_c\gamma^2/8+R_V\gamma .
$$

For nonuniform groups, let $P_g=W_g/\sum_h W_h$, $\rho_g=\log(W_g/M_g)$ and let $\operatorname{osc}$ denote maximum minus minimum. Keeping the actual mass and score ranges gives the finer bound $\sum_g P_g R_{V,g}\tanh(\operatorname{osc}_{i\in g}s_i/2)+D_c\tanh(\operatorname{osc}_g\rho_g/4)$. The two coefficients in the uniform bound are separately sharp. For the mass term, let one group’s multiplier be $H=\cosh\gamma$, the other’s 1, with constant values one unit apart. Baseline odds $1/\sqrt H$ become $\sqrt H$. At $H=4$ their normalized mass difference is exactly $1/3$. For arbitrary representatives with score error $\gamma$, value diameter $D$ and value error $R$, the weaker guarantee is $D\tanh(\gamma/2)+R$. [Mass sandwich](../MLResearch/VLMTokenMergingAndMRoPE.lean#L219) · [Combined bound](../MLResearch/VLMTokenMergingAndMRoPE.lean#L373) · [Arbitrary representatives](../MLResearch/VLMTokenMergingAndMRoPE.lean#L305)

A computable certificate avoids fetching the true $W_g$. Set $H_g=\cosh\gamma_g$ and form $Y_{\rm mid}$ by normalizing weights $M_g(1+H_g)/2$ on the value centroids. The denominator of the dense row is at least $\sum_g M_g$. Subtracting $Y_{\rm mid}$ inside the numerator gives

$$
\|Y-Y_{\rm mid}\|\le
\frac{\sum_g M_g\left[\tfrac{H_g-1}{2}\|\bar v_g-Y_{\rm mid}\|
                    +R_{V,g}\sinh\gamma_g\right]}{\sum_g M_g}.
$$

The evaluator needs the query, counts, centroids and certified radii. The suite checked the true-mass-weighted, uniform and midpoint bounds on 1,000 seeded vector trials. [Secant-midpoint certificate](../MLResearch/VLMTokenMergingAndMRoPE.lean#L427) · [Vector checks](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L89)

### 19B–C · Rotary drift, reusable QK products and tile service

A rotary pair $x_j$ with incremental phase $\delta$ has squared displacement $2(1-\cos\delta)\|x_j\|^2$. With equal prepared pre-RoPE keys, fixed **actual** height and width IDs, temporal pairs $\mathcal T$ and temporal ID difference $\Delta t$, orthogonality gives

$$
\|k'_{\rm post}-k_{\rm post}\|^2=
4\sum_{j\in\mathcal T}\sin^2(\omega_j\Delta t/2)\|x_j\|^2 .
$$

Whole-key equality requires every energized temporal pair to advance by a multiple of $2\pi$. At $\pi$ a pair is negated. For one fixed query, write the invariant dot as $c$ and the frame-specific temporal dot as $\tau_t$. The group mass is exactly $e^c\sum_t e^{\tau_t}$. A shared value needs a single final multiplication by that mass. [Mixed-axis drift](../MLResearch/VLMTokenMergingAndMRoPE.lean#L511) · [Zero-drift criterion](../MLResearch/VLMTokenMergingAndMRoPE.lean#L522) · [Split numerator](../MLResearch/VLMTokenMergingAndMRoPE.lean#L552)

For $F$ visible occurrences, head width $d$ and invariant width $d_I$, the coordinate-product count falls from $Fd$ to $d_I+F(d-d_I)$. The saved fraction is $(1-1/F)d_I/d$. At $F=16$, **dense Qwen2-VL-7B** with axis pair counts $[16,24,24]$ has $d_I=96$ of 128 and uses **2,048 → 608** products (**70.3125%** saved). **Dense Qwen3-VL-8B** with $[24,20,20]$ has $d_I=80$ of 128 and uses **2,048 → 848** (**58.59375%**). **Dense QFN** with $[11,11,10]$ and 192 unrotated coordinates has $d_I=234$ of 256 and uses **4,096 → 586** (**85.693359375%**). QFN first reaches **90% at $F=65$**. Identical prepared FP16 K and V across 16 occurrences cost **16,384 → 1,024 B** per 256-wide KV head before position and mask metadata. The consumer reconstructs the rotations per occurrence. FP bit parity additionally requires the reference precision and reduction order. [QFN configuration](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/21a7c3ca68484a9987d62fd51b78130d9b9a11f8/config.json) · [Product counts](../MLResearch/VLMTokenMergingAndMRoPE.lean#L572) · [Payload ledger](../MLResearch/VLMTokenMergingAndMRoPE.lean#L600) · [Rotation replay](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L198)

Suppose two independently available stages serve $T\ge1$ tiles in order, with encoder cost $a$, LLM cost $b$, buffering and incremental prefill. Tile $i$ is ready at $ia$. With $L_0=0$, $L_i=\max(ia,L_{i-1})+b$, hence **$L_T=a+b+(T-1)\max(a,b)$**. For $T\ge2$, there is no post-startup LLM stall iff $a\le b$. Equal positive stage times attain speedup $2T/(T+1)$ over serial $T(a+b)$. A global vision dependency or serialized resources can invalidate this schedule. [Two-stage makespan](../MLResearch/VLMTokenMergingAndMRoPE.lean#L613) · [Stall and balance](../MLResearch/VLMTokenMergingAndMRoPE.lean#L632)

Encode each distinct effective input once in first-occurrence order. Let $U_i$ count distinct inputs through occurrence $i$, indexed from 1. In-order consumption has encountered every first occurrence through $i$, so $aU_i$ is an equivalent prefix readiness constraint even on a cache hit that was ready earlier. Unrolling the recurrence gives **$L_T^{\rm dedup}=\max_{1\le i\le T}\{aU_i+(T-i+1)b\}$**. Exactly $T-U_T$ encoder calls disappear. Every original LLM occurrence still contributes its service time, position and mask. [Critical occurrence](../MLResearch/VLMTokenMergingAndMRoPE.lean#L658) · [Schedule oracle using actual hit-ready times](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L286)

### 20A–B · Whole-tile waves, Stream-K and the SRAM depth limit

Let $M$ be the number of output tiles, $K$ the equal-cost MAC iterations per tile, $S>0$ the number of workers and $w=\lceil M/S\rceil$. DP allocates $w$ waves in $T_{\rm DP}=wK$ steps. Stream-K cuts the $MK$ iterations at $\lfloor jMK/S\rfloor$. Every worker receives a floor or ceiling share, so the largest load $T_{\rm SK}=\lceil MK/S\rceil$ meets the work lower bound. Subtract that ceiling from the integer $wK$ to obtain

$$
T_{\rm DP}-T_{\rm SK}=\left\lfloor\frac{(Sw-M)K}{S}\right\rfloor .
$$

If $r=M\bmod S>0$, the first strict saving occurs at $K=\lceil S/(S-r)\rceil$. Each distinct interior cut creates one extra partial. At most $\min(M,S-1)$ different tiles split, with equality at $M=S-1,K=S$. A single tile may need several merges. At $S\mid M$ or $K=1$ both the cuts inside tiles and the saving vanish. With iteration time $t$, the strict elapsed-time test is $t_{\rm fixup}<(T_{\rm DP}-T_{\rm SK})t$. [Savings identity](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L36) · [First strict gain](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L77) · [Sharp split bound](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L201) · [Fixup crossover](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L225)

DP efficiency is $M/(Sw)$. For $M\ge S$ its minimum is $(S+1)/(2S)$ at $M=S+1$. This is **133/264 = 50.38%** on H100 SXM (132 SMs), **83/164 = 50.61%** on RTX 3090 (82 SMs) and **61/120 = 50.83%** on MI50 (60 CUs), with one logical worker per SM or CU. Multiple resident thread blocks change the wave model. For padded Split-K with $P$ partitions, put $u=\lceil MP/S\rceil,v=\lceil K/P\rceil$. The $uv$ compute steps waste $Suv-MK=(Su-MP)v+M(Pv-K)$ worker-iterations. The first term prices idle wave slots and the second prices padding. Exposed reduction time is an additional charge. [H100 configurations](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) · [Minima](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L102) · [Split-K ledger](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L148)

For a circular buffer of $d\ge1$ stages, each load takes $L$ and each compute takes $c>0$. The first $d$ loads issue together. Each slot becomes reusable at its compute **completion** and refills immediately. With unrestricted overlapping loads and serial compute, the start at zero-based tile $i\ge d$ is $s_i=\max(s_{i-1}+c,s_{i-d}+c+L)$. The solution is $s_i=L+ic+\lfloor i/d\rfloor[L-(d-1)c]_+$. The mean over any complete turn and the limiting cycles per tile are

$$
\tau(d)=\max\!\left(c,\frac{L+c}{d}\right),\qquad d^*=1+\lceil L/c\rceil .
$$

$d^*$ is the first stall-free depth. For $(d,L,c)=(2,10,2)$ the starts are $10,12,22,24,34,36$ and the mean is 6. A serial copy port taking 10 cycles per tile imposes its own throughput bound. Applying this model to Hopper’s Tensor Memory Accelerator (TMA) requires checking when a slot can be reused and how many transfers can overlap. [Start recurrence](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L246) · [Exact cycle time](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L297) · [Zero-stall depth](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L330)

For configured SRAM $H$, base allocation $B_0$ and $B_1>0$ bytes/stage, resident thread blocks (CTAs) number $C(d)=\min(C_{\max},\lfloor H/(B_0+dB_1)\rfloor)$. Enumerate feasible resident counts $1\le j\le C_{\max}$ with $j(B_0+B_1)\le H$. For each, find $u_j=\lfloor(\lfloor H/j\rfloor-B_0)/B_1\rfloor$ and score $C(d)/\tau(d)$ at $d=\min(u_j,d^*)$. These finitely many candidates include a global maximizer under independent CTA service. At fixed residency, depth can help up to $d^*$, after which further stages consume memory with no cycle-time benefit. For CTAs sharing one matrix multiply–accumulate (MMA) resource, the modeled rate is $\min(1/c,C(d)d/(L+c))$. [Residency criterion](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L346) · [Finite optimizer](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L371) · [Shared-resource witness](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L419)

### 20C–D · The $D_4$ integral, parity decoding and group lookup

For a $d$-dimensional Voronoi cell of volume $V$ let $I=\int_{\rm cell}\|x\|^2\,dx$. Its normalized second moment is $G=I/(dV^{1+2/d})$. For $D_4=\{z\in\mathbb Z^4:\sum z_i\text{ even}\}$ the 24 roots $\pm e_i\pm e_j$ give bisectors $\lvert x_i\rvert+\lvert x_j\rvert\le1$. In the resulting polytope choose signs and the largest-magnitude coordinate $a$. There are $16\cdot4=64$ congruent sectors, up to measure-zero ties. Each of the remaining three magnitudes ranges independently from 0 to $u=\min(a,1-a)$ for $0\le a\le1$. Thus $V=64\int_0^1u^3\,da=64(1/64+1/64)=2$. The polytope contains the Voronoi cell, whose covolume is also 2 because $D_4$ has index two in $\mathbb Z^4$. This identifies the cell. [Sector volume](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L458) · [Conway–Sloane Voronoi regions](https://neilsloane.com/doc/Me82.pdf)

At fixed $a$ the largest coordinate contributes $a^2u^3$ to the radial moment. The other coordinates contribute $3u^2\int_0^u x^2\,dx=u^5$. Splitting at $1/2$ and substituting $u=1-a$ in the second half gives the two polynomial integrals below.

$$
\begin{aligned}
I &=64\left(\int_0^{1/2}2a^5\,da+
             \int_0^{1/2}(u^3-2u^4+2u^5)\,du\right)\\
  &=64\left(\frac1{192}+\frac1{120}\right)=\frac{13}{15},\\
G(D_4)&=\frac{13/15}{4\cdot 2^{3/2}}=\frac{13}{120\sqrt2}.
\end{aligned}
$$

Lean evaluates the sector integrals by verified polynomial antiderivatives. The rational oracle independently integrates the monomials. [Integrated second moment](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L473) · [Normalization](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L495) · [Independent oracle](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L427)

Against scalar $G(\mathbb Z^d)=1/12$ at equal cell volume, the MSE reduction is $1-12G$. The hexagonal $A_2$ cell has $G=5/(36\sqrt3)$ (**3.77496%**), $D_4$ gives **8.07612%**, and the unit-covolume $E_8$ cell has $G=929/12960$ (**13.98148%**, exactly $151/1080$ reduction). The suite computes the $A_2$ mean square from one of six origin triangles, and the $E_8$ mean square $929/1620$ from the Gram matrix of a fundamental Weyl simplex. The equivalent high-rate saving is $\tfrac12\log_2((1/12)/G)$, or **0.10864 free bits/dimension** for $E_8$. [Moment ordering](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L515) · [MSE reductions](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L525) · [Simplex calculation](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L427)

For nearest-point decoding in $D_n$, round each coordinate and keep the result if its sum is even. Otherwise the residuals obey $\lvert r_i\rvert\le1/2$. Moving one unit toward the input on coordinate $i$ increases squared error by $1-2\lvert r_i\rvert$ and moving away costs $1+2\lvert r_i\rvert$. Flipping a largest absolute residual is globally optimal. Every parity-changing integer displacement contains a nonzero component, and all the other incremental costs are nonnegative. Equal magnitudes allow ties. For $E_8$, compare the nearest points of $D_8$ and its half-shifted coset. The replay compares squared distances against exhaustive search on 168 dyadic inputs. [Flip cost](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L543) · [Global parity optimum](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L586) · [Decoder checks](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L505)

A complement-ordered symmetric $b$-bit alphabet leaves $E=2^{gb-1}$ representatives in a full Cartesian group of $g$ coordinates. For $g>1$ dividing the inner width $K$, the unit-cost model builds a table at cost $E$ per group and reuses it at cost one per output row. Comparing $(K/g)(E+N)$ to $NK$ scalar FMAs gives the first strict win at **$N\ge\lfloor E/(g-1)\rfloor+1$**. At $b=2,g=4$, $E=128$ occupies 256 B at FP16 and row **43** wins $171<172$. Charging the lookup and add separately moves it to **65**. With prices $p,u,f$ for build, group use and scalar FMA, the test is $p<N(gf-u)$. Include base storage plus replicas × simultaneously live tables × bytes/entry × $E$. T-MAC splits weights into binary planes and repeats lookups across them. Group four has eight sign representatives and **16 B per FP16 bit-plane table**. [Sign pairing](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L622) · [Price and capacity tests](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L644) · [Thresholds](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L668) · [T-MAC](https://arxiv.org/abs/2407.00088)

### 21A · Jacobi prefix fixation and Lookahead n-grams

At fixed committed history, let $f_j$ be the deterministic rule for token $j$ given its strict predecessors. Serial evaluation produces $y^*$. A Jacobi pass sets $(Jy)_j=f_j(y_{<j})$ for every $j$ using the old window. If $L(y)$ is its longest matching serial prefix, all positions through the next token read the correct history. Hence

$$
L(Jy)\ge\min(K,L(y)+1).
$$

After $s$ passes the guaranteed length is $\min(K,L(y)+s)$ and by pass $K$ the window equals $y^*$. Consecutive equal windows certify the unique fixed point. An additional run of $\ell$ lucky matches after a certified prefix of length $r$ raises the next guarantee to $\min(K,r+\ell+1)$. Isolated matches beyond a mismatch carry no such guarantee. The rule includes the actual precision, state, causal mask and tie handling. With $m$ passes costing $c(K)$ serial-token times each, speedup is $K/(m\,c(K))$. Include any pass used to test equality. [Prefix lemma](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L46) · [Unique fixed point](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L72) · [Lucky matches](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L81) · [Runtime criterion](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L94)

For stochastic AR, draw independent standard Gumbels $g_{j,x}$ per position and vocabulary entry, then reuse that array on every pass. Conditional on it, $\arg\max_x(\log p_j(x\mid y_{<j})+g_{j,x})$ is a deterministic causal rule. Jacobi reaches the *same realized tokens* as serial Gumbel-max. Averaging over independent position arrays gives the AR law. Lean proves the stronger deterministic statement for any frozen array and sampler. The suite observed zero pathwise mismatches over 2,000 Gumbel arrays. [Frozen-noise theorem](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L87) · [Sampling replay](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L697)

Lookahead verifies candidate $w$ on its own prefixes at the current committed history. Before its first mismatch, induction identifies that history with the serial history, so its verified length equals $\operatorname{LCP}(w,y^*)$. The maximum over an n-gram pool is sound, including ties, duplicates and candidates from earlier Jacobi windows. Retaining old candidates makes the maximum monotone. A correction at the first mismatch comes from the serial prefix too. All 7,168 three-candidate pools in the length-three Boolean enumeration agreed with a separate serial oracle. [Lookahead Decoding](https://arxiv.org/abs/2402.02057) · [Pool theorem](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L138) · [Exhaustive replay](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L642)

### 21B–C · Residual mass, subset capacities and physical row budgets

At one prefix let $p$ be the target and let independent drafts arrive from $q_1,\ldots,q_M$ in a fixed order. For SpecInfer, start at $r_0=p$, $R_j=\sum_x r_j(x)$, $R_0=1$. At reached stage $j$ the conditional target is $r_{j-1}/R_{j-1}$. Scaling its single-draft test back to unconditional mass gives

$$
a_j(x)=\min(r_{j-1}(x),R_{j-1}q_j(x)),\qquad
r_j(x)=[r_{j-1}(x)-R_{j-1}q_j(x)]_+ .
$$

After all rejections, sample $r_M/R_M$ if $R_M>0$. Telescoping yields $\sum_j a_j(x)+r_M(x)=p(x)$ and $\alpha_{\rm seq}=1-R_M$. Zero reach requires no normalization. For i.i.d. $q$, $H_0=0$, $H_{j+1}=H_j+R_j$ and **$r_M=(p-H_Mq)_+$** coordinatewise. Each further offer is weighted by the probability of reaching it. [SpecInfer Algorithm 2](https://arxiv.org/abs/2305.09781) · [Mass conservation](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L321) · [Scalar coverage](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L344)

For any finite joint tuple law let $S$ be the set of offered tokens. In any coupling with $Y\sim p$, membership on $Y\in A$ consumes capacity $\Pr(S\cap A\ne\varnothing)$. Therefore

$$
\Pr(Y\in S)\le 1-\max_{A\subseteq V}\big[p(A)-\Pr(S\cap A\ne\varnothing)\big].
$$

This upper bound is the finite OT optimum. Connect a source to tokens with capacities $p_x$, tokens to containing tuples with capacity greater than one, and tuples to the sink with their joint masses. The least cut retaining tokens $A$ costs $1-p(A)+\Pr(S\cap A\ne\varnothing)$. Max flow realizes the matched mass. Couple the equal residual totals to complete the marginals. For i.i.d. proposals the hit capacity is $1-(1-q(A))^M$. Lean proves the upper bound for every coupling and explicit attaining plans for the witnesses below. The general attainability argument uses finite max-flow/min-cut. Integer flow and independent subset enumeration agreed on **2,296 heterogeneous and 900 i.i.d.** cases. [Subset characterization](https://arxiv.org/abs/2502.18779) · [Formal upper bound](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L435) · [Flow/cut grid](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L888)

With $p=(1/2,1/2)$ and $q=(1/4,3/4)$, the rejection mass after $M\ge1$ sequential offers is $(1/4)(3/4)^{M-1}$. For two offers the strict **four-way separation** is

$$
\underbrace{12/16}_{\rm single}<\underbrace{13/16}_{\rm SpecInfer}
<\underbrace{(23+\sqrt{17})/32}_{\rm SpecTr\ K\text{-}SEQ}
<\underbrace{15/16}_{\rm optimal\ transport}.
$$

K-SEQ uses $\beta=1/4+1/(2\rho)$ and balances $1-(1-\beta)^2=\rho\beta$ at $\rho=(7+\sqrt{17})/8$. Its membership rate is about 0.847597. The optimal pair plan emits 0 whenever the tuple contains 0. On `11` it emits 1 with probability $8/9$, covering $8/16$ in addition to the $7/16$ mass of tuples containing 0. Misses have total mass $1/16$ and the target remains fair. At **$M=3$** an explicit coupling reaches **1**. [SpecTr transport and K-SEQ](https://proceedings.neurips.cc/paper_files/paper/2023/file/6034a661584af6c28fd97a6f23e56c0a-Paper-Conference.pdf) · [K-SEQ coupling](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L510) · [Pair and triple optima](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L602)

Allocate $B=2D$ draft-node rows, with one condition row charged separately. A chain with constant conditional survival $a$ emits $S_B(a)=\sum_{d=0}^B a^d$ expected tokens. For a deterministic target and two independent physical paths with independent per-token hit probability $a$, level $d$ survives iff a path hits its first $d$ tokens. The tail-sum expectation is $E_{\rm paths}=1+\sum_{d=1}^D[1-(1-a^d)^2]$. Expanding and summing gives the exact identity

$$
(1+a)(E_{\rm paths}-S_{2D}(a))
=\left(\sum_{d=1}^D a^d\right)\left[1-(1+2a)a^D\right].
$$

For $a,D>0$ the paths win in tokens per invocation iff $(1+2a)a^D<1$. At $B=2,4,8$ their crossovers are **0.500 / 0.657 / 0.789**. An offer that covers every target prefix to depth $D$ emits $D+1$ tokens when there is room for the bonus. The chain reaches that ceiling at **0.618 / 0.741 / 0.843**. The first is an attainable binary fork. The latter two are perfect-depth ceilings, which need sufficient distinct rows to realize every branch. Two physical paths only retain continuations under the prefix actually selected. A full binary tree through depth $D$ costs $\sum_{d=1}^D2^d$ distinct draft rows. [Path identity](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L713) · [Crossover theorem](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L724) · [Numerical roots and exhaustive path lengths](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L1002)

## 2. Direct Implementation Wins & Soundness Audits Over Llaminar `b175b9e5`

The implementation baseline is revision `b175b9e5d2b7643b18d6664db358e2bd9be90da0`. The pinned records give kernel geometry, measured times and existing data layouts. The derived savings below price changes to those boundaries. No new GPU timing enters the comparison.

### QFN rotary layout and cache ownership

The QFN reference specifies a 256-wide key and 64 rotary coordinates. Its text-position helper pairs $j$ with $j+32$ in the first 64 lanes and passes through the remaining **192 NoPE** lanes. The model loader accepts the three interleaved section lengths **[11, 11, 10]** with an optional zero terminator. In video with equal prepared keys and equal actual spatial phases, only the 11 temporal pairs can move while $192+2(11+10)=234$ coordinates are temporally invariant. That is **234/256 = 91.40625% (91.41%)** of the head. The text helper applies one position to all rotary pairs. The video count requires the three-axis positions of the actual invocation. [`python/reference/qwen4exp.py` head geometry](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L40-L47) · [`python/reference/qwen4exp.py` rotation](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L257-L266) · [`src/v2/models/qwen4exp/Qwen4ExpConfig.cpp` section validation](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpConfig.cpp#L234-L239)

The reference normalizes and rotates $k$, computes $v$ and appends both to their caches. Sharing before rotation would move the cache boundary to the **normalized pre-RoPE key** and equal value, with per-occurrence position and visibility records. In the 1,024-group fixture with 16 occurrences/group this cuts FP16 payload from **16,777,216 to 1,048,576 B** per head. Keeping the per-frame temporal scores cuts **4,194,304 to 600,064** QK coordinate products per query at fixed spatial IDs. Actual reuse frequency depends on equality at that layer and head. [`python/reference/qwen4exp.py` Q/K/V and cache insertion](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L371-L379) · [Cross-check](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L1041)

### RTX 3090 waves and MI50 codebook costs

| Pinned boundary | Observed implementation or measurement | Consequence for the proposed kernel |
|---|---|---|
| RTX 3090 wave quantization | The roofline calibrates **82 SMs** and records cooperative synchronization for 296 and 328 CTAs. Its 595-token prefill is split into 512 and 83 **token rows**. [`docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md` device and sync measurements](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md#L5-L19) · [Prefill geometry](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md#L28-L32) | Count **output tiles** after tiling each GEMM. With one worker/SM, 83 tiles leave 81 slots idle in wave two. DP spends $2K$ steps and ideal Stream-K recovers $\lfloor81K/82\rfloor$ before fixups. Converting the 83-token tail to tiles requires the launch shape. [Wave identity](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L36) |
| SM86 shared-memory allocation and async copies | The record prices **22,928 B/CTA**, two persistent prefill CTAs/SM (164 total) in a **48 KiB configured SRAM budget**, and three CTAs/SM for QSA Post. It records `cp.async` for sparse FP16 attention and persistent prefill. [`docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md` async paths](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md#L69-L71) · [Kernel residency](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md#L73-L78) | The two CTA allocations use 45,856 B of 49,152 B. Model the documented 48 KiB as this kernel’s effective carveout. SM86’s **architectural maximum is 100 KiB/SM**. NVIDIA lists selectable SM86 carveouts of 0, 8, 16, 32, 64 and 100 KiB and a 48 KiB static-allocation limit. The pinned measurement alone does not identify a 48 KiB hardware selector setting. [Ampere occupancy and carveouts](https://docs.nvidia.com/cuda/archive/12.9.1/ampere-tuning-guide/index.html) |
| SRAM for buffers and LUTs | The measured prefill residency above is a different allocation from the synthetic three-stage example. At 16 KiB/stage, two CTAs with 256 B of LUT each require $2(3\cdot16{,}384+256)=98{,}816$ B. [Persistent prefill allocation](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md#L75-L76) · [Combined SRAM ledger](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L1041) | These payloads fit a **100 KiB** budget, leaving 3,584 B before other charges. They exceed **48 KiB** even for one CTA. One three-stage CTA with a Cartesian 64 KiB LUT needs **114,688 B**, beyond even the per-SM maximum. Include per-block limits, reserved bytes, other storage and register residency when translating the ledger to a launch. |
| MI50 wave and LDS limits | The codebook roofline reports a 60-CTA issue calibration on four MI50s, **876.8 GB/s** median streaming reads and different VALU/LDS instruction charges for Q8_0, Q6_K and IQ3_XXS. The native GEMM design specifies **60 CUs and 64 KiB LDS/CU**. [`docs/v2/projects/2026-12/QFN_CODEBOOK_AWARE_ROOFLINE.md` measurements](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CODEBOOK_AWARE_ROOFLINE.md#L5-L14) · [Per-codebook charges](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CODEBOOK_AWARE_ROOFLINE.md#L17-L28) · [`docs/v2/projects/2026-03/NATIVE_QUANTISED_GEMM_DESIGN.md` hardware](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-03/NATIVE_QUANTISED_GEMM_DESIGN.md#L13) | At 61 whole tiles on 60 workers the two-wave DP efficiency is $61/120$. A standalone Cartesian 64 KiB table consumes the entire LDS budget before buffering. The 16 B bit-plane alternative buys capacity at the cost of repeated lookups. Use the actual codebook’s unpack, accumulation and LDS costs in $p<N(gf-u)$. [Threshold and storage](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L644) |

### MTP verifier rows and Track 1’s distinct-child fork

Llaminar’s multi-token prediction (MTP) state contract enforces `target_rows == draft_count + 1`. Capture setup similarly adds one to retained draft depth, then resolves a physical width for the graph family. Hosted captured transactions use exact logical rows, standalone uses bounded buckets, and the native conditional parent can use a dynamic envelope. A proposed tree with $B$ distinct draft nodes needs $B+1$ logical rows when the condition is shared. Its verifier must give each node only its own ancestors. The chain’s existing capture geometry supplies a cost boundary for this proposal. [`src/v2/execution/mtp/MTPSpecStateContract.cpp` transaction shape](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/mtp/MTPSpecStateContract.cpp#L216-L223) · [`src/v2/execution/mtp/MTPServingForwardCaptureGeometry.h` role](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/mtp/MTPServingForwardCaptureGeometry.h#L32-L42) · [Retained logical and physical widths](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/mtp/MTPServingForwardCaptureGeometry.h#L99-L117)

The RTX record times the Q6Fast grouped QSA verifier at **119.8 / 153.6 / 243.7 / 428.0 µs** for **1 / 4 / 8 / 16** rows, and labels MTP-7 as eight rows. This is kernel compute per invocation. Track 1 prices the current capture bucket and each active stage’s panel slack together. At six live rows, width-four and width-eight stages can grow by two in the model. Adding a width-two stage leaves zero common slack. For expected reward $R$ in time $t$, an extension with gain $g$ and added time $h$ improves throughput exactly when $gt>Rh$. Equivalently, compare $E_{\rm paths}t_{\rm chain}$ with $S_{2D}t_{\rm paths}$, including draft, verify and publication costs. [`docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md` verifier timings](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md#L81-L86) · [MTPTileAndThroughput capacity](../MLResearch/MTPTileAndThroughput.lean#L181) · [Throughput test](../MLResearch/MTPTileAndThroughput.lean#L193)

At **two draft rows plus one condition**, Track 1’s binary fork offers *both distinct children*. Its expected accepted-draft gain is 1 against $a+a^2$ for its chain, tying at $(\sqrt5-1)/2\approx\mathbf{0.618}$. Track 21’s two i.i.d. offers can coincide. For its deterministic target their gain is $1-(1-a)^2$, tying the chain at **0.500** for positive $a$. A runtime choice needs the distribution of offered prefixes and the physical price of verifying them. [MTPPrefixTree chain and fork](../MLResearch/MTPPrefixTree.lean#L506) · [Golden-ratio threshold](../MLResearch/MTPPrefixTree.lean#L514) · [Physical-path crossover](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L724)

## 3. Honestly Refuted / Narrowed Ideas (Formally Proved & Experimentally Confirmed)

The Lean links identify the exact identities and finite witnesses. The FP32, position-builder and Gaussian results are executable checks. The two finite-codebook studies use different calibration and held-out samples, so their percentages are reported separately.

### Visual merging, video positions and tile caches

| Claim tested | Counterexample | Surviving condition |
|---|---|---|
| Identical duplicates can discard their counts. | At equal scores let one foreground value be 1 and $m$ repeated backgrounds be 0 or $-1$. Unweighted merging incurs absolute errors $(m-1)/(2(m+1))$ or $(m-1)/(m+1)$. These approach **50% / 100% of a unit**. At $m=16{,}383$ they are $8191/16384$ and $8191/8192$. [Error formulas](../MLResearch/VLMTokenMergingAndMRoPE.lean#L87) · [Rational replay](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L44) | Keep the visible count. Equal multiplicities across *all* visible groups cancel as a common logit shift. [Cancellation](../MLResearch/VLMTokenMergingAndMRoPE.lean#L114) |
| The log-count bias can be placed anywhere in the dot product. | At $d=4,m=4$, scaling $\ln4$ by $1/\sqrt d$ gives effective weight 2 in place of 4. The foreground output changes **$1/5\to1/3$**. Even at the correct insertion point binary32 absorbs **$2^{24}+\ln2$** into $2^{24}$, changing the dense foreground $0.3333333432674408$ to $0.5$. [Scaling witness](../MLResearch/VLMTokenMergingAndMRoPE.lean#L122) · [FP32 replay](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L44) | Add multiplicity after score scaling. Numerical parity also depends on when the maximum is subtracted and when the biased logits are rounded. |
| A causal prefix can immediately consume the full cluster. | With zero logits, values $(0,1,0)$ and group $\{1,3\}$, row 2 should return **$1/2$**. Placing the whole group at its first or last position gives **$1/3$ or $1$**. [Causal witness](../MLResearch/VLMTokenMergingAndMRoPE.lean#L136) · [Row replay](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L177) | Intersect each group with row visibility, omit empty intersections and use the visible-value centroid. |
| Mean rotary phasors preserve softmax. | Two unit-key frames with scores $+1,-1$ have mass **$2\cosh1\approx3.08616$**. The mean phase-vector contribution with log-count bias gives **2.0**. Against a zero-score competitor the shared value receives 0.75527 of attention mass versus 0.66667. [Strict exponential inequality](../MLResearch/VLMTokenMergingAndMRoPE.lean#L585) · [Two-frame construction](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L198) | Reuse the invariant dot and sum the exponentials of the distinct temporal scores. |
| Equal local patch coordinates fix the rotated height key. | The Qwen3-VL v4.57.1 builder adds a running offset to all three axes in timestamped groups. Two identical local $(h,w)$ yield IDs $(2,2,2)$ and $(6,6,6)$. A unit key in height pair 1 moves **1.999999** with $\omega=5{,}000{,}000^{-2/128}$. [Qwen3-VL position builder](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py) · [ID and drift replay](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L198) | Compare actual phases and prepared features. Reusing a layer’s post-RoPE spatial partial requires both to match for the relevant coordinates. |
| Tile count and pixel equality determine the prefill saving. | Both `AABB` and `ABAB` remove two encoder calls. At $(a,b)=(5,1)$ their completion times fall from 21 to **12** and **13**. With $(1,5)$, `AABB` still takes **21**. Identical pixels $(0,2)$ have masked means 1 and 0 under masks $(1,1)$ and $(1,0)$. [Order witnesses](../MLResearch/VLMTokenMergingAndMRoPE.lean#L699) · [Mask witness](../MLResearch/VLMTokenMergingAndMRoPE.lean#L709) · [Replay](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L298) | Use the sequence of prefix unique counts. Cache effective encoder inputs, including masks, supplied positions, tubelet contents and any cross-tile dependencies. |

### GPU scheduling, finite quantizers and lookup tables

| Claim tested | Counterexample | Surviving condition |
|---|---|---|
| DP is always at least 50% efficient. | **$M=1$ gives $1/S$**. The near-50% minimum at $M=S+1$ is restricted to **$M\ge S$**. At $S=4,M=7$, $K=3$ still ties DP and $K=4$ saves just one step. [Both sharp minima](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L102) · [First gain](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L77) | Specify the tile domain, worker count and inner length before pricing wave savings. |
| Padded Split-K time prices all Split-K schedules. | At $M=2,K=3,P=2,S=3$, padded time is **4**. Unpadded slices $2,1,2,1$ admit loads $[2],[2],[1,1]$, reaching the six-iteration work bound in **2** steps. At $M=1,K=S=8$ Stream-K splits only one tile but needs seven binary merges. [Padding proof](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L148) · [Partial counts](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L319) | Charge actual slice lengths and exposed reduction time. In the $M=3,K=4,S=2$ witness, one, two and three units of fixup give a win, tie and loss. |
| Halving CTA residency halves throughput. | With $H=100$ KiB, $B_0=0$, $B_1=16$ KiB, cap 2, $L=9,c=4$, depth 3 → 4 halves residency. Independent CTA throughput drops $6/13\to1/4$. A shared MMA sustains **$1/4=1/4$** tiles/cycle. [Cliff proof](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L419) · [Schedule replay](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L379) | Specify whether CTAs share the saturated execution resource before maximizing their aggregate rate. |
| The infinite lattice fixes two-bit Gaussian distortion. | At exactly $2^{2d}$ entries, separately retuned elongated codebooks make $D_4$ **9.64%** and $E_8$ **11.99%** worse than scalar in the 2,048-vector replay. The 40,000-vector companion reports **12.18%** and **11.89%** worse. The observed penalties thus span **+9.64–12.18%** and **+11.89–11.99%**. The replay’s shaped controls reduce MSE by 12.76% and 12.81%. [Calibration and paired test](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L519) · [High-rate normalization](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L525) | $G$ describes equal-volume granular distortion. Finite shaping, overload, source and fitted scale determine the held-out loss. |
| Every group-four, four-bit LUT takes 64 KiB. | Full Cartesian sign pairing stores 32,768 FP16 entries (**65,536 B**). A binary T-MAC bit plane has eight sign representatives (**16 B**). At two bits and group four the Cartesian table occupies 256 B. [Footprints](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L668) · [Lookup replay](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L589) | Count the chosen representation, simultaneous replicas, repeated plane lookups and accumulation cost. |

### Parallel decoding and stochastic verification

| Claim tested | Counterexample | Surviving condition |
|---|---|---|
| Prefix fixation guarantees a Jacobi speedup. | Force token one to zero and let each subsequent token copy its predecessor. From $1^K$, pass $s\le K$ produces $0^s1^{K-s}$. The decoder executes **all $K$ passes**. Its elapsed time is **$c(K)$ times AR time**, slower whenever $c(K)>1$. [Sharp chain](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L103) · [Eight-token replay](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L642) | Price $m\,c(K)$ against $K$. |
| Fresh noise becomes exact after settling or repeating. | Draw the first bit with $P(0)=3/4$ and copy it to the second serial token. From **fixed pass $s=2$** onward, fresh Jacobi outputs $(A_s,A_{s-1})$. Its law on `00,01,10,11` is **$(9/16,3/16,3/16,1/16)$** against serial **$(3/4,0,0,1/4)$**. From `00` the uncapped first-repeat probability of `00` is **147/151**. Stopping on equality or at pass two gives $(3/4,3/16,0,1/16)$. Even a positive copy/flip kernel diverges at pass two. [Fixed-pass proof](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L185) · [Uncapped hitting law](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L241) · [Positive kernel](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L280) · [Stopping-law replay](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L738) | Bind noise to each position across passes for pathwise agreement. Independence across positions supplies the serial joint law. |
| Sequential tests can treat correlated drafts as independent. | Set $p=(1/2,1/4,1/4)$, $q=(1/4,0,3/4)$ and $X_2=X_1$. Using the marginal $q$ again after a rejection emits **$(5/12,1/3,1/4)$**. The target marginal itself changes. [Correlated plan](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L372) · [Branch enumeration](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L919) | On a reached branch use the proposal conditional on the revealed history. |
| Singleton token availability determines optimal membership. | For $p=(2/5,2/5,1/5)$, $q=(1/4,1/4,1/2)$ and two i.i.d. offers, the singleton bound is **1**. The first two tokens demand $4/5$ but are hit with probability $3/4$. Their deficit $1/20$ is tight. Single, sequential and OT rates are $7/10$, $17/20$ and **$19/20$**. [Attaining plan and cut](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L647) · [Transport replay](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L919) | Test all subsets for the exact optimum. |
| A target-preserving verifier also preserves the law conditional on emitted block length. | In the binary $15/16$ plan, a one-token draft hit emits two tokens and a miss emits one. Every miss emits 0. Thus **$\Pr(Y_1=0\mid\tau=1)=1\ne1/2$**, with $\Pr(\tau=1)=1/16$. [Conditional law](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L676) · [Joint-law replay](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L919) | State stream correctness at a fixed output horizon. Selecting blocks by length can reveal the output. |
| Single-draft $\alpha_1$ determines the best row layout. | At **$\alpha_1=1/2$** and four draft rows, a point target with fair independent drafts gives **$35/16>31/16$** for two paths against a chain. A fair i.i.d. target with identical point drafts gives **$7/4<31/16$**. [Exact reversal](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L752) · [Independent LCP check](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L1041) | Price actual prefix-survival probabilities at the admitted row count. |

## 4. Complete one-to-one Lean 4 theorem traceability matrix

The three modules contain **28 + 28 + 28 = 84 public theorems**. Each row links to its declaration in source order. The two declarations named `pipeline_closed_form` belong to different namespaces and solve different recurrences.

### VLMTokenMergingAndMRoPE (28)

| Public theorem | Category | Verified statement |
|---|---|---|
| [exp_log_count](../MLResearch/VLMTokenMergingAndMRoPE.lean#L43) | Attention mass | For a positive count $m$, exponentiating $s+\ln m$ gives $m e^s$. |
| [identical_score_centroid](../MLResearch/VLMTokenMergingAndMRoPE.lean#L48) | Attention mass | In a nonempty constant-score cluster the biased exponential equals total mass. Multiplying it by the arithmetic value centroid recovers the vector numerator. |
| [identical_key_attention_eq](../MLResearch/VLMTokenMergingAndMRoPE.lean#L62) | Row exactness | On a disjoint partition into nonempty constant-score groups, normalized biased centroids reproduce the original vector attention row. |
| [visual_pair_counts](../MLResearch/VLMTokenMergingAndMRoPE.lean#L74) | Work | For positive $N,G$, the two dense-to-merged ratios are $N/G$ and $(N/G)^2$. The 16,384-to-1,024 instance gives 16 and 256. |
| [unweighted_merge_errors](../MLResearch/VLMTokenMergingAndMRoPE.lean#L87) | Counterexample | For one unit foreground and $m>0$ identical backgrounds of value 0 or $-1$, replacing their count by one gives errors $(m-1)/(2(m+1))$ and $(m-1)/(m+1)$. |
| [equal_multiplicity_cancels](../MLResearch/VLMTokenMergingAndMRoPE.lean#L114) | Row exactness | Adding the same log-count to every logit, for any common positive multiplicity, preserves the normalized mean for arbitrary scores and values. |
| [misplaced_bias_witness](../MLResearch/VLMTokenMergingAndMRoPE.lean#L122) | Counterexample | Four background copies at dimension four give foreground $1/5$ with the properly scaled score and $1/3$ with a scaled count bias. |
| [causal_merge_witness](../MLResearch/VLMTokenMergingAndMRoPE.lean#L136) | Counterexample | The visible second row for values $(0,1,0)$ is $1/2$. Relocating the weight of both duplicates to the first or last changes it to $1/3$ or 1. |
| [harmonic_mean_weight_bound](../MLResearch/VLMTokenMergingAndMRoPE.lean#L146) | Error bound | For $0<a\le w\le b$, the distance from $w$ to $2ab/(a+b)$ is at most $w(b-a)/(b+a)$. |
| [centered_value_bound](../MLResearch/VLMTokenMergingAndMRoPE.lean#L172) | Error bound | For a nonempty group of zero-sum residuals bounded by $R$, its exponential mean has norm at most $R\tanh((h-l)/2)\le R\tanh\gamma$ when scores lie in $[l,h]$ of half-width at most $\gamma$. |
| [two_token_centroid_attains](../MLResearch/VLMTokenMergingAndMRoPE.lean#L206) | Sharpness | Opposite score and value offsets of sizes $\gamma,R\ge0$ attain $R\tanh\gamma$. |
| [centered_mass_sandwich](../MLResearch/VLMTokenMergingAndMRoPE.lean#L219) | Error bound | With zero-sum score offsets of magnitude at most $\gamma$, the dense-to-centroid mass ratio lies in $[1,\cosh\gamma]$. |
| [attention_perturbation_bound](../MLResearch/VLMTokenMergingAndMRoPE.lean#L305) | Error bound | A nonempty row with score error at most $\gamma$, original value diameter $D$ and pointwise value error $R$ has output error at most $D\tanh(\gamma/2)+R$. |
| [combined_centroid_bound](../MLResearch/VLMTokenMergingAndMRoPE.lean#L373) | Error bound | For score-centered groups, centroid diameter $D$ and value radius $R$, proportional-centroid error is at most $D\tanh(\log(\cosh\gamma)/4)+R\tanh\gamma\le D\gamma^2/8+R\gamma$. |
| [secant_midpoint_certificate](../MLResearch/VLMTokenMergingAndMRoPE.lean#L427) | Computable bound | For per-group radii $\gamma_g,R_g$, normalize midpoint weights $M_g(1+\cosh\gamma_g)/2$. The error bound uses centroid distances to that estimate, $R_g\sinh\gamma_g$ and denominator $\sum_g M_g$. |
| [rotary_pair_drift](../MLResearch/VLMTokenMergingAndMRoPE.lean#L500) | Rotary geometry | Rotating $(x,y)$ by $\delta$ gives squared drift $4\sin^2(\delta/2)(x^2+y^2)$. |
| [mixed_axis_drift](../MLResearch/VLMTokenMergingAndMRoPE.lean#L511) | Rotary geometry | With unchanged phases outside a temporal subset, summed squared drift is $4\sum_{j\in\mathcal T}\sin^2(\omega_j\Delta t/2)(x_j^2+y_j^2)$. |
| [zero_drift_iff](../MLResearch/VLMTokenMergingAndMRoPE.lean#L522) | Rotary geometry | Total squared drift vanishes iff every temporal pair of nonzero energy has zero half-increment sine. |
| [phase_reversal](../MLResearch/VLMTokenMergingAndMRoPE.lean#L537) | Rotary geometry | At phase increment $\pi$, a pair becomes its negative. Its displacement norm doubles its original norm and its dot with the original is minus its squared norm. |
| [split_invariant_attention](../MLResearch/VLMTokenMergingAndMRoPE.lean#L552) | Row exactness | With a shared invariant partial $c$ and value $v$, each full dot is $c+\tau_t$, the mass is $e^c\sum_t e^{\tau_t}$ and the vector numerator is that mass times $v$. |
| [split_qk_product_counts](../MLResearch/VLMTokenMergingAndMRoPE.lean#L572) | Work | For $F,d>0$ and $d_I\le d$, the fraction saved is $(1-1/F)d_I/d$. The theorem evaluates all three $F=16$ geometries and QFN at $F=65$. |
| [phasor_averaging_witness](../MLResearch/VLMTokenMergingAndMRoPE.lean#L585) | Counterexample | Scores $+1,-1$ have mass $2\cosh1$, strictly above twice the exponential of their mean. |
| [pre_rope_payload_bytes](../MLResearch/VLMTokenMergingAndMRoPE.lean#L600) | Storage | A QFN FP16 K/V head occupies 1,024 B. Sixteen payloads occupy 16,384 B, giving a 16-fold payload ratio. |
| [pipeline_closed_form](../MLResearch/VLMTokenMergingAndMRoPE.lean#L613) | Latency | For $T>0$ and $a\ge0$, the two-stage recurrence equals $a+b+(T-1)\max(a,b)$. |
| [pipeline_idle_and_balanced_speedup](../MLResearch/VLMTokenMergingAndMRoPE.lean#L632) | Latency | For $T\ge2$, completion equals $a+Tb$ iff $a\le b$. Equal positive stage times give serial-to-pipelined speedup $2T/(T+1)$. |
| [dedup_pipeline_closed_form](../MLResearch/VLMTokenMergingAndMRoPE.lean#L658) | Latency | For nonempty service with prefix counts $U_i$, completion equals the maximum of $aU_i$ plus the remaining inclusive LLM service, $(T-i+1)b$ in one-based indexing. |
| [dedup_order_witnesses](../MLResearch/VLMTokenMergingAndMRoPE.lean#L699) | Counterexample | At $(a,b)=(5,1)$, dense time 21 becomes 12 for AABB and 13 for ABAB. At $(1,5)$, dense and cached AABB both take 21. |
| [masked_tile_cache_witness](../MLResearch/VLMTokenMergingAndMRoPE.lean#L709) | Counterexample | Masked means of identical pixels $(0,2)$ are 1 under mask $(1,1)$ and 0 under $(1,0)$. |

### StreamKPipelineAndLatticeLUT (28)

| Public theorem | Category | Verified statement |
|---|---|---|
| [stream_savings](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L36) | Work | For any $S>0$, balanced Stream-K takes at most DP time and saves $\lfloor(S\lceil M/S\rceil-M)K/S\rfloor$ iterations, including empty workloads. |
| [balanced_partition](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L63) | Load balance | Flattened interval endpoints span $0$ to $MK$. Each load is a floor or ceiling share, and any two loads differ by at most one. |
| [first_strict_gain](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L77) | Crossover | With $r=M\bmod S>0$, the first strict compute gain occurs at $K=\lceil S/(S-r)\rceil$. At $M=7,S=4$, $K=3$ ties and $K=4$ saves one. |
| [wave_efficiency_minima](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L102) | Efficiency | For positive $M,S$, efficiency is at least $1/S$, attained at one tile. For $M\ge S$ the sharp minimum is $(S+1)/(2S)$ at $S+1$ tiles. |
| [hardware_wave_minima](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L142) | Efficiency | The first two-wave efficiencies at $S=132,82,60$ are exactly $133/264,83/164,61/120$. |
| [padded_split_work](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L148) | Work | For $u=\lceil MP/S\rceil,v=\lceil K/P\rceil$, waste splits into $(Su-MP)v+M(Pv-K)$. The unpadded length assignment $[2],[2],[1,1]$ attains two steps against four padded. |
| [split_tiles_bound](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L170) | Fixups | For positive $K,S$, at most $\min(M,S-1)$ distinct output tiles contain a strictly interior boundary. |
| [aligned_no_cuts_or_savings](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L189) | Alignment | For $S>0$, if either $S\mid M$ or $K=1$, the split set is empty and savings are zero. |
| [split_tiles_sharp](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L201) | Sharpness | With $S>0$, $M=S-1$ and $K=S$, the split set contains exactly tile indices $0,\ldots,S-2$. |
| [fixup_crossover](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L225) | Crossover | Stream-K plus fixup wins iff exposed fixup costs less than saved iterations times their price. At $(M,K,S)=(3,4,2)$ costs 1, 2 and 3 produce win, tie and loss at unit price. |
| [pipeline_closed_form](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L246) | Buffer timing | With $d>0$, tile $i$ starts at $L+ic+\lfloor i/d\rfloor[L-(d-1)c]_+$ in the slot-reuse recurrence. |
| [pipeline_cycle_time](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L297) | Buffer timing | The mean start spacing over every complete turn is $\max(c,(L+c)/d)$, which is also the limiting start time per tile. |
| [zero_stall_threshold](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L330) | Buffer timing | For integer cycles with $c,d>0$, zero steady-state stall is equivalent to $d\ge1+\lceil L/c\rceil$, or $L\le(d-1)c$. |
| [residency_iff](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L346) | SRAM | For positive per-CTA allocation $b(d)$, at least $j$ CTAs fit iff $j\le C_{\max}$ and $j b(d)\le H$. |
| [finite_pipeline_optimizer](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L371) | SRAM | If one depth-one CTA fits and stage cost, compute and resident cap are positive, a feasible resident count’s deepest depth clipped at $d^*$ attains the maximum independent-CTA throughput over all positive depths. |
| [occupancy_cliff](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L419) | Counterexample | For $H=100,B_0=0,B_1=16,C_{\max}=2,L=9,c=4$, depths 3 and 4 hold two and one CTAs. Independent rates are $6/13,1/4$ and shared rates are both $1/4$. |
| [cell_volume](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L458) | Exact calculus | Integrating $u^3$ on both halves of a sector with $u=\min(a,1-a)$, then multiplying by 64, yields volume 2. |
| [cell_second_moment](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L473) | Exact calculus | Integrating $a^2u^3+u^5$ across the same 64 sectors yields the total radial second moment $13/15$. |
| [cell_normalized_moment](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L495) | Normalization | With the evaluated integrals, $I/(4V\sqrt V)=13/(120\sqrt2)$. |
| [lattice_moment_order](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L515) | Quantization | The exact constants obey $929/12960<13/(120\sqrt2)<5/(36\sqrt3)<1/12$. |
| [lattice_mse_reductions](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L525) | Quantization | Relative to $1/12$, the $E_8$ reduction is exactly $151/1080$. The theorem certifies strict lower bounds of 8% for $D_4$ and 3.7% for $A_2$. |
| [parity_flip_cost](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L543) | Nearest point | For a rounding residual of magnitude at most $1/2$, the unit step toward it costs $1-2\lvert r\rvert\ge0$ and the opposite step costs $1+2\lvert r\rvert$. |
| [optimal_single_flip](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L556) | Nearest point | Flipping a maximum-magnitude residual toward the input minimizes cost among unit flips. Another toward flip ties iff magnitudes agree, and an away flip ties only when the maximum magnitude is zero. |
| [nearest_parity_correction](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L586) | Nearest point | The selected step has odd coordinate sum and minimizes total squared distance over every odd-sum integer displacement from the rounded vector. |
| [sign_paired_table](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L622) | Table representation | For positive $g,b$, complementing every code pairs upper and lower halves involutively. The lower half has exactly $2^{gb-1}$ representatives. |
| [lut_break_even](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L644) | Price and capacity | Group lookup wins iff $p<N(gf-u)$. Simultaneous tables fit iff base storage fits and the live-table count fits the remaining budget after replication and entry-size charges. |
| [unit_lut_threshold](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L658) | Crossover | For $g>1$ and unit operation prices, $(E+N)/g<N$ iff $N\ge\lfloor E/(g-1)\rfloor+1$. |
| [lut_break_even_table](../MLResearch/StreamKPipelineAndLatticeLUT.lean#L668) | Numerical ledger | Cartesian cases $(b,g)=(2,4),(4,4),(4,2)$ first win at 43, 10,923 and 129 rows. The two-bit threshold becomes 65 with a second use charge. A binary group-four FP16 table occupies 16 B. |

### JacobiDecodingAndMultiDraftOT (28)

| Public theorem | Category | Verified statement |
|---|---|---|
| [jacobi_prefix_fixation](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L46) | Prefix exactness | Agreement on the first $n$ serial tokens implies agreement through $\min(K,n+1)$ after one simultaneous causal pass. |
| [jacobi_iterate_prefix](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L56) | Prefix exactness | Starting from an agreeing prefix of length $n$, $s$ passes certify agreement through $\min(K,n+s)$. |
| [jacobi_converges](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L66) | Convergence | From every initial window, $K$ passes give exactly the serial trajectory. |
| [jacobi_fixed_iff](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L72) | Early stop | $Jy=y$ iff $y$ equals the serial window. Equality of successive windows is an exact stopping certificate. |
| [jacobi_lucky_matches](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L81) | Prefix exactness | If the current window agrees for $r+\ell$ consecutive tokens, the next agrees through $\min(K,r+\ell+1)$. |
| [frozen_noise_pathwise](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L87) | Sampling | For any fixed per-position noise array and causal sampler, $K$ passes reproduce the serial evaluation using that same array. |
| [jacobi_speedup_iff](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L94) | Latency | For positive pass count $m$ and pass cost $c$, $K/(mc)>1$ iff $mc<K$ in serial-token time units. |
| [copy_chain_sharp](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L103) | Worst case | With forced zero then predecessor copying, from all ones exactly the first $\min(s,K)$ tokens are zero at pass $s$. First arrival is at $K$. |
| [lookahead_pool_sound](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L138) | Prefix verification | A candidate checked on its own prefixes verifies exactly to its LCP with the serial word. Pool maximum is monotone under inclusion. |
| [fresh_copy_fixed_pass](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L185) | Counterexample | At every fixed $s\ge2$ from any normalized start, the fresh-noise copy example gives $(9,3,3,1)/16$ on `00,01,10,11`. Serial gives $(3,0,0,1)/4$. |
| [fresh_copy_capped](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L217) | Counterexample | From `00`, stopping on a first-pass repeat or returning pass two yields $(12,3,0,1)/16$, different from the serial copy law. |
| [fresh_copy_uncapped](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L241) | Hitting probability | The finite-horizon hitting probabilities define a supremum solving the repeat Bellman system. Its `00` start value is $147/151\ne3/4$. |
| [fresh_positive_conditional](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L280) | Counterexample | With positive copy/flip probabilities $3/4,1/4$, serial law is $(9,3,1,3)/16$. From a normalized start the fresh pass-two law is $(15,9,5,3)/32$. |
| [seq_step_conservation](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L312) | Residual mass | At each coordinate one stage’s accepted mass plus its new residual equals the old residual, and the new residual is nonnegative. |
| [seq_target_preservation](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L321) | Sampling | Summing $M$ stages of accepted mass and adding the terminal residual gives back $p(x)$ for every token. A nonnegative initial coordinate has nonnegative terminal residual. |
| [seq_total_acceptance](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L337) | Acceptance | For normalized $p$, total sequential acceptance is one minus the total terminal residual. |
| [iid_residual_coverage](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L344) | Scalar recursion | With repeated nonnegative proposal $q$ and $p\ge0$, the residual at $x$ is $[p_x-H_M q_x]_+$, where $H_M$ sums the previous rejection masses. |
| [correlated_draft_failure](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L372) | Counterexample | Two marginal tests on the same draw at $p=(1/2,1/4,1/4)$, $q=(1/4,0,3/4)$ emit $(5/12,1/3,1/4)$. |
| [ot_subset_upper_bound](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L435) | Transport bound | For a coupling with normalized target and any token set $A$, membership mass is at most $1-p(A)+\Pr(S\cap A\ne\varnothing)$. |
| [ot_singleton_upper_bound](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L448) | Transport bound | Summing the smaller of target mass and singleton hit capacity per token bounds membership for any coupling. |
| [binary_sequential_rate](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L462) | Exact acceptance | On the fair-target, $q_0=1/4$ binary witness, $n+1$ sequential offers leave rejection mass $(1/4)(3/4)^n$. Single and two-stage rates are $12/16$ and $13/16$. |
| [kseq_four_way_separation](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L510) | Strict separation | At $\rho=(7+\sqrt{17})/8$, the K-SEQ plan has the prescribed marginals and rate $(23+\sqrt{17})/32$. The theorem proves $12/16<13/16<(23+\sqrt{17})/32<15/16$. |
| [binary_transport_optima](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L602) | Attainability | An explicit two-offer coupling attains the universal $15/16$ upper bound for this pair law. A three-offer coupling attains membership one. |
| [singleton_bound_strictly_loose](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L647) | Cut and coupling | In the three-token case the singleton bound is one. A two-token cut and an attaining plan prove optimum $19/20$, strictly above sequential $17/20$ and single $7/10$. |
| [block_length_conditioning_trap](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L676) | Selection bias | The binary pair plan misses with probability $1/16$. Conditional on a miss, token 0 has probability one while its target marginal is $1/2$. |
| [physical_path_chain_identity](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L713) | Row allocation | For two paths of depth $D$ against a $2D$ chain, multiplying their expected-length difference by $1+a$ gives $(\sum_{d=1}^D a^d)[1-(1+2a)a^D]$, including the endpoints. |
| [physical_path_crossover](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L724) | Crossover | For $a,D>0$ the paths win iff $(1+2a)a^D<1$. At $D=1$ this means $a<1/2$. The distinct-child comparison $a+a^2<1$ has cutoff $(\sqrt5-1)/2$. |
| [single_rate_layout_reversal](../MLResearch/JacobiDecodingAndMultiDraftOT.lean#L752) | Counterexample | Exchanging a point and a fair law keeps $\alpha_1=1/2$ and four-row chain length $31/16$. Two-path expected lengths $35/16$ and $7/4$ fall on opposite sides. |

## 5. Empirical verification and reproduction

Run the standard-library experiment from the repository root with Python 3.10 or later and assertions enabled. The SHA-256 of the **experiment source file** is `49cfbd1e8fac9abbe992b69f2757547f9923181f53325eb2d0e7ea0ce89323a4`. The suite uses exact integers and fractions for the ledgers, cut capacities and finite probability laws. It uses binary32 for the absorbed-bias witness and binary64 for rotary comparisons, Gumbels, transcendental bounds and seeded Gaussian measurements. [Experiment source](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L1) · [Suite entry point](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L1074)

```sh
python3 qfn_vlm_microarch_and_parallel_decoding_experiments.py
```

The companion study `r19_vlm_token_merging_and_mrope.md` reports the larger centroid and rotary sweeps. `r20_streamk_tma_and_lattice_lut.md` reports the 3,072-vector calibration and 40,000-vector paired Gaussian test. The repository replay fits scales on 512 vectors and evaluates on 2,048 held-out vectors per lattice. `r21_jacobi_and_multidraft_ot.md` gives the general cut construction and physical-path analysis. The transcript below contains only output from the repository experiment. [Gaussian fixtures](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L519) · [Integer flow](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L822) · [Path enumeration](../qfn_vlm_microarch_and_parallel_decoding_experiments.py#L1002)

### Verified stdout

CPython 3.10.12 produced **73 lines, 5,098 bytes including the final LF**. The stdout SHA-256 is `b89e2488540f4eca347cf8d0b4aa6bafbbdede258a91591d8b34ffa2a8b63286`. Reproduce it with `python3 qfn_vlm_microarch_and_parallel_decoding_experiments.py | sha256sum`.

```text
QFN visual attention, microarchitecture and parallel decoding | synthetic witnesses | logical costs

1. Certified +ln(m) visual token merging and centroid bounds (19A)
  Exact duplicate and identical-key centroids. Unweighted errors 8191/16384, 8191/8192.
  Misplaced bias 1/5 -> 1/3. FP32 bias absorption at 2^24 gives 0.3333 -> 0.5000.
  QK pairs 268,435,456 dense, 16,777,216 K/V only (16x), 1,048,576 Q+K+V (256x).
  Harmonic two-token attainment 1.000000000000. Between-group attainment 1/3.
  Weighted, uniform and secant-midpoint certificates passed 1,000 vector trials with 0 violations.
  Causal row 2 gives 1/2. Premature first/last placement gives 1/3 / 1.

2. M-RoPE video reuse and Vision–LLM overlap (19B–C)
  Squared rotary drift and split QK agree on 300 layouts. Unit-key dots -0.98999, -1.0.
  Qwen2-VL at F=16 uses 2,048 -> 608 products, saving 70.3125% at fixed spatial IDs.
  Qwen3-VL at F=16 uses 2,048 -> 848 products, saving 58.59375% at fixed spatial IDs.
  QFN at F=16 uses 4,096 -> 586 products, saving 85.693359375% at fixed spatial IDs.
  Phasor averaging changes mass from 3.08616 to 2.0, attention from 0.75527 to 0.66667.
  Frame IDs [(2, 2, 2), (6, 6, 6)], height drift 1.999999. QFN saves 90% at F=65.
  Shared pre-RoPE FP16 K/V payload 16,384 -> 1,024 B before occurrence metadata.
  AABB with stage times (5,1) finishes in 21 -> 12.
  ABAB with stage times (5,1) finishes in 21 -> 13.
  AABB with stage times (1,5) finishes in 21 -> 21.
  Identical pixels with different masks give encoder values 1 and 0.

3. Stream-K waves and circular-buffer occupancy (20A–B)
  At S=4, M=7, K=3 ties and K=4 saves one step. Split tiles <= min(M,S-1).
  H100 worst DP efficiency for M >= S is 133/264 = 50.38%.
  RTX 3090 worst DP efficiency for M >= S is 83/164 = 50.61%.
  MI50 worst DP efficiency for M >= S is 61/120 = 50.83%.
  Unpadded/padded Split-K 2/4 steps. Fixup costs 1/2/3 give win/tie/loss.
  Buffer starts [10, 12, 22, 24, 34, 36], mean 6 cycles/tile. Zero stalls at d >= 1+ceil(L/c).
  Depth 3 -> 4 gives 2 -> 1 resident CTAs, independent rates 6/13 -> 1/4, shared MMA 1/4 = 1/4.

4. Lattice distortion and LUT-GEMM break-evens (20C–D)
  D4 24-cell V=2, I=13/15. Normalized moments A2=5/(36 sqrt(3)), D4=13/(120 sqrt(2)), E8=929/12960.
  Cubic MSE reductions A2 3.77496%, D4 8.07612%, E8 13.98148%. E8 0.10864 bits/dim.
  D4 and E8 nearest-point distances agree with exhaustive search on 168 dyadic inputs, including ties.
  D4 at 2 bits/dim on 2,048 held-out Gaussian vectors. Shaped MSE 12.76% lower than scalar, elongated 9.64% higher.
  E8 at 2 bits/dim on 2,048 held-out Gaussian vectors. Shaped MSE 12.81% lower than scalar, elongated 11.99% higher.
  LUT b=2, g=4 first wins at 43 rows and uses 256 B.
  LUT b=4, g=4 first wins at 10,923 rows and uses 65,536 B.
  LUT b=4, g=2 first wins at 129 rows and uses 256 B.
  Charging the add separately takes 65 rows for b=2, g=4. T-MAC g=4 uses 8 sign representatives, 16 B.

5. Jacobi fixation, lookahead pools and fresh noise (21A)
  All 524,288 map/start pairs. First-arrival counts at passes 0..4 are [32768, 131072, 196608, 131072, 32768].
  Eight-token copy-chain prefix lengths [0, 1, 2, 3, 4, 5, 6, 7, 8].
  Longest verified n-gram equals the serial LCP across 7,168 pools.
  Frozen position-wise Gumbels gave 0 pathwise mismatches in 2,000 arrays.
  State order 00,01,10,11. AR (3/4, 0, 0, 1/4), fresh pass 2 (9/16, 3/16, 3/16, 1/16).
  Capped stop (3/4, 3/16, 0, 1/16), uncapped first repeat (147/151, 0, 0, 4/151).
  With positive conditionals, AR gives (9/16, 3/16, 1/16, 3/16), fresh pass 2 gives (15/32, 9/32, 5/32, 3/32).

6. Multi-draft residuals, optimal transport and row allocation (21B–C)
  Sequential residuals reconstruct p. Repeated correlated draft gives (5/12, 1/3, 1/4).
  Binary single < SpecInfer < K-SEQ < OT gives 12/16 < 13/16 < (23+sqrt(17))/32 < 15/16.
  K-SEQ rounds to 0.847597. OT reaches 1 at M=3.
  P(Y1=0 | tau=1) = 1, marginal 1/2.
  Three-token acceptance is 7/10 for single, 17/20 for SpecInfer, 19/20 for OT. Singleton bound 1.
  Integer max flow equals the minimum subset cut on 2,296 heterogeneous and 900 i.i.d. grid cases.
  On the heterogeneous grid, OT exceeds sequential in 417 cases and the singleton bound exceeds OT in 102.
  B=2 gives two-path crossover 0.500000, perfect distinct-child depth bound 0.618034.
  B=4 gives two-path crossover 0.657298, perfect distinct-child depth bound 0.741271.
  B=8 gives two-path crossover 0.789161, perfect distinct-child depth bound 0.843002.
  At alpha1=1/2 and B=4, independent paths 35/16 > chain 31/16, identical paths 7/4 < chain 31/16.

7. End-to-end Tracks 19–21 summary cross-check
  Sharing 1,024 groups of 16 equal pre-RoPE payloads takes 16,777,216 -> 1,048,576 B.
  Fixed spatial IDs take 4,194,304 -> 600,064 QFN coordinate products per query.
  At depth 3, two CTAs with one 256 B table each use 98,816 of 102,400 B.
  One CTA with the 4-bit group-four table needs 114,688 B.
  Exhaustive lookahead reproduces the four-row layout means 35/16, 31/16, 7/4.

PASS  All seven sections verified.
```

### Paranoid Lean verification

Lean 4.34.1 passed the warnings-as-errors build, Batteries linters, kernel/axiom and source-hygiene audit, and trust-zero umbrella recheck. The gate verified **46 modules, 1,235 public theorems, 5,016 declarations at `trustLevel = 0` and 14 Python suites**. The umbrella recheck exits silently on success. The last two lines report the public theorem inventory and completed suite loop. [Pinned toolchain](../lean-toolchain#L1) · [Strict build configuration](../lakefile.toml#L12) · [CI gate](../.github/workflows/lean.yml#L24) · [Kernel audit](../scripts/Audit.lean#L210)

```sh
set -eu
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true MLResearch.lean
awk '/^theorem / { n++ } END { printf "%d public theorems\n", n }' MLResearch/*.lean
suites=0
for suite in qfn_*_experiments.py
do
  python3 "$suite" > /dev/null
  suites=$((suites + 1))
done
printf '%d Python suites passed\n' "$suites"
```

The captured gate output from the built checkout follows.

```text
ℹ [3091/3275] Replayed MLResearch.Common
info: MLResearch/Common.lean:55:0: 'MLResearch.sq_loss_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound]
info: MLResearch/Common.lean:56:0: 'MLResearch.sq_loss_eq_zero_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: MLResearch/Common.lean:57:0: 'MLResearch.sq_loss_add_le' depends on axioms: [propext, Classical.choice, Quot.sound]
info: MLResearch/Common.lean:58:0: 'MLResearch.young_sq_le' depends on axioms: [propext, Classical.choice, Quot.sound]
info: MLResearch/Common.lean:59:0: 'MLResearch.sq_convex_comb_le' depends on axioms: [propext, Classical.choice, Quot.sound]
Build completed successfully (3307 jobs).
Running linter on specified modules: [MLResearch]
-- Linting passed for MLResearch.
MLAudit PASSED: 46 modules, 5016 declarations verified at trustLevel=0 (axioms ⊆ {propext, Classical.choice, Quot.sound}; 0 sorry/admit/unsafe/custom-axioms/overrides).
1235 public theorems
14 Python suites passed
```

All three track sources also passed individual trust-zero checks. The per-theorem axiom reports cover all **84** public declarations in source order. Every reported dependency belongs to `propext`, `Classical.choice` or `Quot.sound`.

```sh
set -eu
for module in VLMTokenMergingAndMRoPE StreamKPipelineAndLatticeLUT JacobiDecodingAndMultiDraftOT
do
  source_file="MLResearch/$module.lean"
  {
    cat "$source_file"
    awk -v ns="MLResearch.$module" '/^theorem / {print "#print axioms " ns "." $2}' "$source_file"
  } | lake env lean --trust=0 -DwarningAsError=true -Dwarn.sorry=true \
        -DautoImplicit=false -DrelaxedAutoImplicit=false -Ddebug.skipKernelTC=false \
        -Ddebug.proofAsSorry=false -Ddebug.byAsSorry=false --stdin
done
```

The document audit matched **84/84 theorem names and declaration lines**. It resolved all **224 relative links** (114 distinct targets) and verified **16 pinned Llaminar line ranges across 7 files** against the checkout and its Git blobs. Both transcript blocks matched the captured bytes, including their final line feeds. The report passed the machine-local path and URI hygiene check.
