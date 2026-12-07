# Certified GQA discovery, entropy and GPU rooflines for Qwen3.8-Flash-Next

## Overview and unit of work

**At 262,144 visible tokens, a shared search scored 64 main keys and recovered every heavy token for all 12 sibling heads on the clustered and single-needle fixtures.** The diffuse fixture required all 262,144 keys. In a separate search over quartet index keys, the top-512 tree cut clustered decode index work by **113.6×**. A third experiment priced a full attention sublayer on one GPU. With zero replay, the compact tree gave **2.17×–2.85× at 16K** against tiled dense attention. These figures measure tokens visited, index contractions and modeled elapsed time, respectively. [Main-key oracle](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L171) · [Quartet oracle and ledger](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L278) · [Layer roofline](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L920)

**Batch 16, Tracks 47–49** use QFN's 12:1 grouped-query attention (GQA) with 24 query heads, two KV owners, 12 siblings per owner, $d=d_v=256$. Of the 256 key/query coordinates, 64 use RoPE and 192 are unrotated. At zero-based row $i$, head $h$ uses owner $g=\lfloor h/12\rfloor$, effective query $u=q_{ih}/16$ and effective keys $k_{jg}$ on the visible prefix $0\le j\le i$. The full-prefix target is $y_h=A_h/Z_h$, with $w_{hj}=\exp(u^\top k_{jg})$, $Z_h=\sum_j w_{hj}$ and $A_h=\sum_j w_{hj}v_{jg}$. Discovery and replay fixtures exercise one owner. The roofline charges both owners and all 24 readouts. A terminal decode measures one row. Prefill sums over every causal row, including its diagonal. [Published geometry](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpPublishedGeometry.h#L14-L18) · [Rotary and head dimensions](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpConfig.cpp#L122-L132) · [Two-owner accounting](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L920)

**Empirical audit on trained QFN activations (`4K–64K` real `L3/L23/L43`) & MI50 hardware.** Tracks 47, 48, and 49 are empirically refuted on real trained `Qwen3.8-Flash-Next` activations: Track 47 base-16 quartet boxes yield **`L/I = 1.0000`** (`0/1,024` boxes pruned at `4K/16K/64K`; prefill `0.882×` byte slowdown; surprise root cause: **NOT RoPE** — removing 100% of RoPE and even k-means clustering `NoPE-64` still explodes `4.4–5.9×` above `t_512` due to `O(d)` coordinatewise `L_∞` corner alignment on the 128-sphere), while 12-sibling main-key cones prune `0/256`; Track 48 finds high entropy (`exp(H_{1/2}) = 1,143–2,246`), broadband `V` (`89–96%` blocks for 99% energy under Haar/Alpert-2), and MTP token content drift (`0.99–1.20`) dwarfing RoPE drift (`7–67×`) for `0%` reuse; Track 49 compact INT8 nodes hit `100.0%` replay vs MI50's `f_max = 6.99%` cutoff. Meanwhile, **per-pool symmetric INT8 exact indexer screening** (zero cross-pool spread) resolves **`86.7%–92.0%`** of pools (`Ambig = 8.0%–13.3%`, `2.6–2.9×` HBM cut, `0` diff bits), and exact multi-row tiled `scorePoolsTiled32` + `FA2Sparse1Row` cut 12L MI50 QSA @64K from `236.82 → 42.59 ms` (**`5.56×`**, `0` diff bits). Full report & JSON dataset: [Empirical Audit §4–§6](qfn_empirical_trained_qfn_mi50_audit.md#4-batch-16-tracks-4449-track-6-k3--phase-1c-empirical-refutations--root-cause-analysis) · [`qfn_empirical_activation_profile.json`](../data/qfn_empirical_activation_profile.json)

## 1. Advances Over Official Reference Kernels (Training-Free)

### Executive scorecard

The reference operator is dense causal scaled dot-product attention with grouped KV and dropout disabled, as specified by PyTorch SDPA. Exact discovery uses exhaustive scoring as its oracle. An approximate full-prefix output requires a passing error certificate or exact replay. The GPU comparison uses a tiled dense cost model. No vendor-kernel wall time was measured for these methods. [PyTorch SDPA](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) · [Dense stage](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L930)

| Track | Reference work | Training-free change | Result and scope |
|---|---|---|---|
| 47 | Score every effective key for each sibling | Share a priority queue of query-cone bounds and certify the mass left on its frontier | **99.9756% pruned, 0 false negatives** at 262K on two fixtures. For the separate quartet-ranking objective, the clustered top-512 search cut payload **102.1×**. |
| 48 | Accumulate a probability-weighted value at every visible token | Bound the discarded probability by entropy, contract dyadic value coefficients, or certify reuse of a previous partition | The sharp dimension-independent tail cap is $S^2/(4k)$. At $N=16,k=4,S^2=4$, normalization tightens it from 0.25 to **0.103899**. A same-position RoPE transform contributes exactly zero positional drift. |
| 49 | Read full-width KV through each dense query tile | Share compact certified block records among siblings and scan the partial causal leaf exactly | **832 B** full-center or **592 B** projected-center. The full-center single-card model gives **31.0× / 25.5× / 22.7×** at 262K on MI50 / XTX / RTX 3090, conditional on zero replay. |

### 47 · A 12-sibling priority search with a rowwise omission budget

Give a group of scaled queries a center $v$ and radius $\delta\ge\max_h\lVert u_h-v\rVert_2$. For each visible block $B$, store a key center $\mu_B$, an upper support bound $\rho_B(v)\ge\max_{j\in B}v^\top(k_j-\mu_B)$ and $R_B\ge\max_{j\in B}\lVert k_j\rVert_2$. Splitting $u_h^\top k_j$ at $v$ gives a single upper endpoint for every assigned sibling,

$$
u_h^\top k_j\le U_{Bh}=v^\top\mu_B+\rho_B(v)+\delta R_B .
$$

A coordinate box supplies the center-direction support by choosing its upper or lower endpoint according to the sign of each query coordinate. Farthest-first centers give one to four cones. Checking the assigned distances certifies each cone. Visit the highest remaining cap first. A head's best observed score $a_h$ lower-bounds its final maximum $m_h$. The strict test $U_{Bh}<a_h-\tau$ excludes every descendant from that head's inclusive heavy set $\{j:s_{hj}\ge m_h-\tau\}$. A shared node passes this exclusion only when every participating head passes. Refilter scored tokens at the final maxima. [Cone bound](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L32) · [Subcone](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L42) · [Frontier stop](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L101) · [Cone construction and heap](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L75)

**How much output can an omitted frontier change?** For one head, let $Z$ be retained mass, $T$ omitted mass, and $y_R,y_T$ the respective means. A disjoint frontier covering every omitted token gives $T\le M=\sum_B |B|\exp U_{Bh}$. With $0<Z_{\rm lo}\le Z$ and coordinate value diameter $D$,

$$
y-y_R=\frac{T}{Z+T}(y_T-y_R),\qquad
|y-y_R|\le D\,\frac{M}{Z_{\rm lo}+M}.
$$

At $T=0$ the error is zero. Tight mass bounds with values 0 on the retained set and $D$ on the omitted set attain equality. For $0<\epsilon<D$ it suffices that $(D-\epsilon)M\le\epsilon Z_{\rm lo}$. A consistent exponential shift across the whole frontier preserves the test. The deterministic driver uses integer scores in units of $\ln 2$, power-of-two weights, $D=2$ and $\epsilon=10^{-3}$. Its prune rule reserves a per-token share of this mass budget **and** respects the inclusive score cutoff. It checks the whole head/token incidence matrix, the partition and the output error against dense evaluation. [Forest mass](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L61) · [Sharp omission bound](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L82) · [Equality witness](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L91) · [Prune rule and dense audit](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L89)

| Terminal row | Descriptors read / expanded | Main tokens scored | Heavy union | False negatives |
|---|---:|---:|---:|---:|
| Cluster, 262,144 | 49 / 4 | 64 | 48 | 0 |
| Single needle, 262,144 | 49 / 4 | 64 | 1 | 0 |
| Diffuse, 262,144 | 4,369 / 4,369 | 262,144 | 262,144 | 0 |
| Divergent heads, 16,384, one cone | All bottom panels reached | 16,384 | 4 | 0 |
| Same divergent heads, four cones | 81 / 9 | 256 | 4 | 0 |

A shared large key component orthogonal to the four query directions widens the one-cone $\delta R_B$ term. Splitting separates the four winning panels. For the close siblings at 262K, one cone sufficed and the largest omission certificate across the three fixtures was $6.06\times10^{-13}$. With fanout $B$, height $H$ and at most $W$ competitive expansions per level, the root and its tested descendants cost at most $1+BHW$ descriptor reads. Fixed dimensions, bounded panels and polylogarithmic width on **every prefix** give $O(N\,\mathrm{polylog}\,N)$ discovery if building, seeds, heap operations and output enumeration fit that budget. For example, put a unit needle $e_1$ at token zero, keep unit background keys orthogonal to $e_1$, and center the cone at $e_1$. For $\tau<1-2\delta$ the needle path outranks every background-only block. One bottom panel suffices for threshold discovery. The mass test has its own stopping condition. [Width charge](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L126) · [Fixtures and divergent heads](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L171)

### 47 · Positive group tests and stable quartet top-512

Let $P$ contain at most $k$ spikes of height at least $H>0$ in a nonnegative score vector $x$. Assume $\sum_{j\notin P}x_j\le\eta<H$. In a $k$-disjunct binary test matrix every outsider has a row containing it and avoiding $P$. Mark row $r$ positive when $(Mx)_r\ge H$. Every test incident to a spike is positive. Every outsider's private row is negative. Thus a column belongs to $P$ exactly when **all its incident tests are positive**. Over $\mathbb F_5$, evaluate the 25 affine functions at three arguments and use 15 argument/symbol tests. Column weight three and pairwise overlap at most one give 2-disjunctness. All **300 spike pairs** recovered. Random disjunct designs exist with $O(k^2\log N)$ tests. Forming the measurements and decoding generic columns still cost work. In particular, this theorem requires sums of the nonnegative scores after rectification. [Exact decoder](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L157) · [Overlap criterion](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L173) · [Exhaustive construction check](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L326)

For a separate **top-$K$ ranking** obtain $K$ scored witnesses, with current boundary $(t,i_*)$ sorted by decreasing score then increasing ID. A node loses if its cap is below $t$, or equals $t$ and its minimum eligible ID loses the tie. For quartet pools, bound each of four index dots by its sign-selected box endpoint, apply ReLU to each cap, then sum. The positive common scale preserves ranking in the exact fixture. At 262K tokens the base-16 clustered search reads 65 boxes and scores 512 out of 65,536 pools. The exact stable ranking matches exhaustive search. Charging full-width records gives **67.1M → 590.8K FLOPs (113.6×)** and **33.6 MB → 328.7 KB (102.1×)** of payload in decimal units. These are terminal index-search counts. Section 2 derives the prices from the pinned selector. [Top-$K$ witnesses](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L111) · [Tie rule](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L118) · [Stable oracle](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L233) · [Full-width ledger](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L278)

### 48 · Sharp tail mass at fixed entropy

Order $p_1\ge\cdots\ge p_N\ge0$, $\sum p_i=1$, and write $T_k=\sum_{j>k}p_j$ for $1\le k<N$. Renormalizing the top $k$ moves a value coordinate by at most $D T_k$, attained by assigning 0 and $D$ to head and tail. Put $S=\sum_i\sqrt{p_i}$, so $S^2=\exp H_{1/2}(p)$. At $x=\sqrt{p_{k+1}}$ each tail probability is at most $x\sqrt{p_j}$ and the head uses at least $kx$ of the root sum. Completing the square gives

$$
T_k\le x(S-kx)\le\frac{S^2}{4k}.
$$

The uniform law on $2k$ tokens attains equality whenever $2k\le N$. More generally for $0<\alpha<1$ the sharp finite coefficient multiplying $(\sum_i p_i^\alpha)^{1/\alpha}$ is $\max_{k<m\le N}(m-k)/m^{1/\alpha}$. For Shannon entropy $H(p)=-\sum p_i\ln p_i$, every tail probability satisfies $p_j\le1/(k+1)$, so $T_k\ln(k+1)\le H(p)$. The driver checks 461 ordered integer-root rows and 532 ordered Shannon rows. A bound on the number of known IDs to retain leaves their discovery cost open. [Sharp coefficient](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L108) · [Half-order bound](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L273) · [Shannon bound](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L718) · [Integer checks](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L384)

**Exact finite upper envelope.** Write $U_m$ for the law uniform on the first $m$ ranks. Every ordered row is $\sum_m\lambda_m U_m$ with $\lambda_m=m(p_m-p_{m+1})$ and $p_{N+1}=0$. Fixing the tail mass adds one linear constraint to $\sum_m\lambda_m=1$. A concave root sum attains its minimum on this slice at a mixture of at most two prefixes. It therefore suffices to maximize the tail over edges $[U_a,U_b]$ at root budget $S$. For $1\le a<b\le N$, $\sqrt a\le S$, put $s=\min(S,\sqrt b)$ and

$$
X=\frac{s+\sqrt{(b-a)(b-s^2)/a}}{b},\qquad
Y=\frac{s-\sqrt{a(b-s^2)/(b-a)}}{b}.
$$

The row has $a$ entries $X^2$, then $b-a$ entries $Y^2$, then zeros. The largest tail under $\sum\sqrt{p_i}\le S$ is the maximum of $(a-k)_+X^2+(b-\max(a,k))_+Y^2$ over these edges and the feasible pure-prefix values $(1-k/a)_+$. At **measured** root sum $S$, groupwise Cauchy–Schwarz gives $S\le\sqrt{k(1-T_k)}+\sqrt{(N-k)T_k}$. The exact lower envelope is zero for $S\le\sqrt{k}$ and otherwise $(S\sqrt{N-k}-\sqrt{k(N-S^2)})^2/N^2$, attained by a uniform head and a uniform tail. [Two-prefix reduction](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L216) · [Attained upper envelope](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L566) · [Attained lower envelope](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L684)

| $N=16,\ k=4$ | $S^2=2$ | $S^2=4$ | $S^2=8$ | $S^2=12$ | $S^2=16$ |
|---|---:|---:|---:|---:|---:|
| Exact lower tail, rounded | 0 | 0 | 0.0669873 | 0.25 | 0.75 |
| Exact upper tail, rounded | **0.0153884** | **0.103899** | **0.5** | **0.666667** | **0.75** |
| Homogeneous cap $S^2/(4k)$ | 0.125 | 0.25 | 0.5 | 0.75 | 1 |

At $S^2=4$ the maximizing row has one large entry and five equal smaller ones. The first two upper values are exactly $17/98-\sqrt{60/2401}$ and $11/45-\sqrt{8/405}$. The census compares radicals by signed rational comparisons before formatting decimals. At the diffuse extreme, a logit range of $2\rho$ certifies the prefix mean to $D\tanh(\rho/2)$ by total variation. This gives a second way to certify an output when many tokens carry weight. [Exact edge comparison](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L347) · [Phase census](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L384) · [Spread-to-mean certificate](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L972)

### 48 · Orthogonal Haar and order-two Alpert on causal prefixes

On a dyadic block of length $\ell$, the normalized Haar detail is $d_B=\sqrt{\ell}(\bar v_L-\bar v_R)/2$. The scaling coefficient is $\sqrt N\,\bar v$. Each merge is orthogonal, so $\sum_j\lVert v_j\rVert^2=N\lVert\bar v\rVert^2+\sum_B\lVert d_B\rVert^2$ and $p^\top V=(Wp)^\top(WV)$. On a partial prefix, keep the binary forest of completed blocks. A block becomes available at its right endpoint. Dropping detail set $I$ incurs residual $\sum_{B\in I}(Wp)_B d_B$, bounded both by the product of the two discarded energy norms and by $\sum_{B\in I}|(Wp)_B|\max_{B\in I}\lVert d_B\rVert$. [Causal support](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1073) · [Parseval](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1114) · [Pairing](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1120) · [Two residual bounds](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1126)

For $N=2^L$, a nonzero step-stream detail requires an internal jump. Each of $M$ jumps crosses at most one block per scale, giving $\sum_{s=1}^L\min(M,N/2^s)$ details. For dyadic $1\le M\le N/2$ this is $M\log_2(N/M)+M-1$. For piecewise-affine values, discrete order-2 **Alpert multiwavelets** retain the constant and centered-linear modes. At a merge of two children of length $h\ge2$, four child modes split into two parent modes and two details. With child sums $S_L,S_R$ and centered first moments $D_L,D_R$ in the integer basis $2i-h+1$, both details vanish precisely when $D_L=D_R$ and $(h^2-1)(S_R-S_L)=6hD_L$. A nonzero detail block must cross a change of affine piece. There are at most $\sum_{s=2}^L\min(M,N/2^s)$ such blocks and twice as many scalar details per channel. This restores $O(M\log(N/M))$ sparsity for $M\le N/2$, or $O(M\log(eN/M))$ uniformly for $1\le M<N$. At $N=65,536,M=32$ the step stream used **383 Haar details**. The affine stream used **65,535 Haar details** but only **351 Alpert detail blocks**. [Haar jump count](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1161) · [Alpert count and zero test](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1342) · [Integer transform and fixtures](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L471)

Attention must still supply $(Wp)_B=(p(B_L)-p(B_R))/\sqrt{|B|}$. One constructive case has affine **effective keys and values** on known runs. For logits $c+j\delta$ and values $b+ja$ on $0\le j<h$, put $r=e^\delta$ and $G_h(r)=\sum_{j<h}r^j$. The run contributes $e^c G_h(r)$ to mass and $e^c[bG_h(r)+a\,rG'_h(r)]$ to the numerator. At $r=1$ the two sums are $h$ and $h(h-1)/2$. Summing visible runs costs $O(M+1)$ per decode at fixed width. Alternatively, uniform key/value reconstruction errors $e_K,e_V$ certify output error at most $e_V+D\tanh(\lVert u\rVert e_K/2)$. [Affine contraction](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1469) · [Reconstruction error](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1422)

### 48 · Reusing a frozen frontier and a same-depth MTP cover

On fixed old keys, define the true radius $r_B(u)=\max_{j\in B}|u^\top(k_j-\mu_B)|$. If $u'=u+\Delta u$, the cached enclosure $\hat r_B$ transports to $R_B=\hat r_B+G_B(\Delta u)$ for any valid drift guard $G_B$. Rescore old explicit tokens, add newly visible tokens, and recompute the center logit $u'^\top\mu_B$ for each disjoint block. With $w_B=|B|\exp(u'^\top\mu_B)$, form $\hat y$ from explicit terms and block surrogates $(w_B,w_B\bar v_B)$. The true denominator is at least $L=Z_{\rm explicit}+\sum_B w_Be^{-R_B}>0$. For $D_B\ge\max_{j\in B}\lVert v_j-\hat y\rVert$,

$$
\lVert y'-\hat y\rVert\le \frac{\sum_B w_B(e^{R_B}-1)D_B}{L}.
$$

A pass at the new tolerance reuses the partition without descending. The two-block rational replay had error **$15/122$** against certificate **$30/43$**. For equal position ID and frequency schedule, rotary pairs undergo the same orthogonal map and NoPE coordinates pass through unchanged. Thus $\lVert R_t q'-R_t q\rVert=\lVert q'-q\rVert$. Parallel multi-token prediction (MTP) siblings at identical depth add **zero positional drift**. Content drift still enters the guard. At tolerance 0.05, changed same-position content gave error 0.0151982 and certificate 0.0155871. [Transport](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1533) · [Output gate](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1631) · [Sibling isometry](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1724) · [Drift experiments](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L569)

### 49 · Shift-corrected compact multipole records

For a block of $n$ keys, let $\mu,c$ be its true key and value means. The residuals $x_j=u^\top(k_j-\mu)$ sum to zero. Compute a radius $\rho\ge\max_j|x_j|$ with outward-rounded width and radius fields. If $\hat z$ is the decoded anchor and $|u^\top\mu-\hat z|\le\eta$, the tangent and secant bounds for $\exp x_j$ give

$$
L=n e^{\hat z-\eta}\le Z_B\le n e^{\hat z+\eta}\cosh\rho=U.
$$

For a full center, $\eta=\lVert u\rVert\Delta_\mu$ covers centroid rounding. For a rank-$k$ center, let $Q$ have orthonormal rows and $E=I-Q^\top Q$. Use $\hat z=(Qu)^\top\widehat{Q\mu}$ and $\eta=\lVert Qu\rVert\Delta_\parallel+\lVert Eu\rVert\,\lVert E\mu\rVert^\uparrow$. This last term prices the omitted center component even for a block of identical keys. One true-centered radius uses the smaller projected ball/box bound plus $\lVert Eu\rVert r_\perp^\uparrow$. For value coordinate $t$, bound the true-centered deviations by $D_t^\uparrow$ and the centroid error by $\Delta_c$. Cancellation of the true-centered values gives

$$
|A_{Bt}-\hat c_t Z_B|
\le n e^{\hat z+\eta}D_t^\uparrow\sinh\rho+\Delta_c U .
$$

The midpoint mass has error at most $(U-L)/2$. Multiply that half-width by the decoded value range, add the value residual above, and accept if the result is at most $\epsilon L$ in each coordinate. These budgets add over a disjoint frontier with positive total lower mass. Centroids round to nearest with certified errors. Nonnegative bounds round outward through decoding, e.g. $s\lceil x/s\rceil\ge x$ for positive scale $s$. A native floating-point certificate must also enclose the dot products, exponential and reductions used to evaluate the endpoints. [Shifted mass](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L47) · [Projected-center allowance](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L34) · [Value shift](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L57) · [Pooled residual](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L69) · [Quantizer](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L646)

| Rank-16 packed layout | Bytes per node | Reduction from FP32 | Whole nodes in 64 KiB LDS / 48 KiB SMEM |
|---|---:|---:|---:|
| FP32 | 3,220 | 1.00× | 20 / 15 |
| FP16 or BF16 | 1,620 | 1.99× | 40 / 30 |
| Full-center INT8 | **832** | **3.87×** | **78 / 59** |
| Projected-center INT8 | **592** | **5.44×** | **110 / 83** |

FP32 uses $4(d+2d_v+2k+5)$ bytes. Each INT8 layout has a 48 B header for indices, scales, centroid errors, radius codes, discarded-center norm and flags. Its four arrays hold the key center ($d$ or $k$ entries), value center ($d_v$), value deviations ($d_v$) and projected widths ($k$). With $N=262,144$ and 64-token leaves, two full binary trees contain $2(2N/64-1)=16,382$ records. One active full-center layer occupies **13,629,824 B = 12.998 MiB** and one projected layer **9,698,144 B = 9.249 MiB**. The leaf granularity matters. Two token-level Fenwick arrays at 832 B/token would occupy 416 MiB. The tiled tree prices its incomplete leaf explicitly. [Layouts](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L85) · [Capacities](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L93) · [Tree count](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L98) · [Record census](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L706)

**Quantization evidence.** The deterministic driver checks **5,250 exact rational** key/query/format cases (70 blocks × 25 queries × FP16/BF16/INT8) for centroid error, outward widths and signed support. Its eight-key periodic fixture embeds two varying coordinates in width 256 and compares both INT8 layouts to dense prefix outputs for all 12 heads. The separate Track 49 NumPy experiment uses a supplied rank-16 basis in the NoPE subspace, 256-dimensional keys and values, and a whole-row gate at $10^{-3}-10^{-10}$. NumPy 2.5.5 generates the basis with seed 41 and the data with seed 15041. The gapped key amplitudes follow $0.6j^{-1.2}$ with a further factor 0.03 beyond mode 16. The smooth amplitudes follow $0.3j^{-1.7}$. Replay counts and maximum certificates are per 1,024 causal rows. [Rational census](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L679) · [Periodic replay and dense output](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L733) · [Absolute-error budget](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L69)

| Fixture | Full INT8 replays | Full max certificate | Projected INT8 replays | Projected max certificate |
|---|---:|---:|---:|---:|
| Periodic, standard-library driver | 0/1,024 | 0.0002809 | 0/1,024 | 0.0002766 |
| Gapped power law, NumPy | **0/1,024** | 0.00073443 | **0/1,024** | 0.00024984 |
| Smooth power law, NumPy | **0/1,024** | 0.00094437 | **0/1,024** | 0.00092587 |

### 49 · Lockstep breadth-first traversal and its crossover

Store each owner's binary tree in flat Eytzinger order with children $2i+1,2i+2$. Each level queue carries a node ID and a 12-bit active-head mask. Load the record once. Passing heads accumulate the node into their own numerator, denominator and error budget. Push both children with the failing mask, charging exact visible tokens at a leaf when refinement is needed. The two masks are disjoint and exhaust the incoming mask. Induction on depth preserves a disjoint prefix cover for each head. With the same head-local decisions this reproduces each independent cut. The executable check compared **12 cuts** to independent DFS, reading **73 distinct records**. [Eytzinger arithmetic](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L132) · [Mask partition](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L105) · [Disjointness](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L111) · [BFS/DFS oracle](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L818)

Let $F_h$ include **all visited nodes**, $V=\sum_h |F_h|$, $U=|\bigcup_h F_h|$, $a$ the record access time, $d$ the independent traversal's access multiplier, $e$ the cost per issued head-slot, $K$ the group slots issued and $q$ extra queue and synchronization time. The exact coalescing-versus-overwork crossover in the additive model is

$$
aU+eK+q < adV+eV
\quad\Longleftrightarrow\quad
e(K-V)+q < a(dV-U).
$$

A fully packed schedule has $K=V$. A fixed-width schedule issues $K=12U$. For subgroups $g$ with union sizes $U_g$, splitting pays when $a(\sum_g U_g-U)+q_{\rm split}-q_{\rm group}<e(12U-\sum_g |g|U_g)$. These equations price both duplicate loads and idle slots. Coalesced transactions depend on which words the lanes actually load. [Union bounds](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L116) · [Traversal crossover](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L136) · [Subgroup crossover](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L142)

### 49 · Tiled dense prefill, compact prefill and the exact replay threshold

Write $J=N(N+1)/2$. Dense QK and PV cost $24\cdot2(d+d_v)J=24,576J$ FLOPs. Two FP16 KV owners use 2,048 B/token. If a query tile reads each owner's KV once through its last visible row, then for $N=mB_q+r$ with $0\le r<B_q$ its total KV request is

$$
P_{\rm tiled}=2048\left[B_q\,m(m+1)/2+\mathbf 1_{r>0}N\right].
$$

For complete tiles the independent-row to tiled-request ratio is $B_q(N+1)/(N+B_q)$. At 262K, $B_q=16$ lowers the KV ledger from **70,369,012,613,120 B** to **4,398,314,946,560 B**. At a positive compute rate $P$ and bandwidth $\beta$, compute dominates when work/bytes $\ge P/\beta$. Sharing all siblings gives asymptotic contraction intensity $12B_q$ FLOPs/B. Each stage in the driver takes the maximum of contraction time, scalar time and transfer time, then serial stages add. Traffic here counts modeled requests crossing the stated boundary. [Tile sum](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L151) · [Roofline ridge](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L160) · [Partial-tile handling](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L878) · [Stage price](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L896)

For visibility $v$, the compact Fenwick cover visits $\operatorname{popcount}(\lfloor v/64\rfloor)$ completed blocks per owner and evaluates $v\bmod64$ tail tokens exactly. Cold prefill includes tree construction, query preparation, full-width value updates, KV publication, gated Q/K/V projections and the output projection. The model uses two-byte projection weights, 832 B records, and one record load shared by all 12 siblings. The unit is **one unsharded attention sublayer on one card**. FFN, collectives and other layers lie outside the ledger. These are conditional roofline times with zero replay. Section 2 gives the card rates and native schedule. [Build, tail and per-visit costs](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L937) · [Zero-replay prefill and fallback](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L963)

| Card and architecture | $B_q$ | 16,384 dense / compact (ms) | Speedup | 262,144 dense / compact (ms) | Speedup | Strict 10× replay cutoff at 262K |
|---|---:|---:|---:|---:|---:|---:|
| MI50 (`gfx906`) | 16 | 209.7 / 73.66 | **2.85×** | 37,030 / 1,193 | **31.0×** | 6.99% |
| 7900 XTX (`gfx1100`) | 16 | 40.09 / 16.69 | **2.40×** | 7,078 / 277.2 | **25.5×** | 6.27% |
| RTX 3090 (`sm_86`) | 32 | 30.05 / 13.84 | **2.17×** | 5,305 / 233.5 | **22.7×** | 5.77% |

For a replay indicator $r_{ih}$ define the visibility-weighted fraction $f=\sum_{i,h} r_{ih}(i+1)/(24J)$. Let $C$ be common projection time, $D$ dense-core time and $Q$ all near-path time including build and failed probes. At replay price $fD$, a strict sublayer target $S_0$ requires

$$
\frac{C+D}{C+Q+fD}>S_0
\quad\Longleftrightarrow\quad
f<f_{\max}(N;S_0)=\frac{(C+D)/S_0-(C+Q)}{D}.
$$

All three cost functions depend on card and length. The equality defines the break-even boundary. The table rounds its percentages, while the driver evaluates the inequality in exact rational arithmetic. At 16K all three $f_{\max}(N;10)$ are negative, so even zero replay falls short of 10×. At 262K the positive cutoffs are small enough that the *positions* of failed rows matter. [Weighted work](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L165) · [Strict target](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L181) · [Exact sublayer computation](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L972)

Decode has a different break-even point. At a power-of-two leaf boundary a passing warm root costs one visit per owner. At 262K the modeled dense / aligned warm / full-history cold times in µs are **763.1 / 151.0 / 45,370** (MI50), **663.2 / 104.1 / 31,260** (XTX) and **738.9 / 124.6 / 37,430** (3090). For build time $B$ and constant per-step saving $d-w>0$, the first profitable integer step count is $\lfloor B/(d-w)\rfloor+1$. Charging the advancing stream its mean 31.5 tail tokens, mean completed-block visits and maintenance gives **74 / 56 / 61 steps** at 262K. [Decode threshold](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L197) · [Warm, cold and advancing-prefix prices](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L975)

## 2. Direct Implementation Wins & Soundness Audits Over Llaminar (b175b9e5)

The implementation baseline is **llaminar/llaminar at `b175b9e5d2b7643b18d6664db358e2bd9be90da0`**. The pin defines four-token QSA selection and native main attention. The quartet hierarchy below targets the pin's exact selector output. Compact multipoles and frozen covers target certified full-prefix attention and would need their own execution paths. [Selector geometry](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseAttention.h#L26-L36) · [Main selected-token dot](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L860-L881)

### 47 · Place the pool-max hierarchy directly above the prepared quartet bank

The index projections produce four width-128 query vectors and one width-128 key. Preparation rounds and averages four raw index keys, then normalizes and rotates the result at the quartet's first position. The persistent bank declares `float *pooled_keys` with shape `[block_capacity,128]` and checks its span with `sizeof(float)`. A complete quartet therefore costs **512 B**. For each ranked row the GPU visits every complete pool, sums four rectified dots and multiplies by $1/\sqrt{128}$. It emits winners chronologically, favors the smaller pool ID on ties, and appends the incomplete suffix. Its exact selected length is $4\min(512,\lfloor v/4\rfloor)+(v\bmod4)$, giving **2,051 → 2,051** followed by **2,052 → 2,048**. [Index projections](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/qwen4exp/Qwen4ExpSparseAttentionBuilder.cpp#L297-L311) · [Pool preparation](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L162-L183) · [Persistent pool](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseAttention.h#L105-L124) · [Checked byte span](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseAttention.cpp#L199-L208) · [Exhaustive score](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L229-L258) · [Ties, order and suffix](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L295-L343)

Group the stored pools chronologically in sixteens. For each node, store the coordinate minima and maxima of all descendants. A node's four ReLU upper bounds certify a pool-score maximum. For native parity use outward bounds on the stored operands, preserving the pin's FMA, lane reduction, ReLU, head addition and scale order. A conservative infinite cap can force descent when an endpoint is indeterminate. Score surviving leaves with the native program. Publish only complete visible quartets, treat the suffix separately, and restore affected summaries with their transaction after speculative rejection. This preserves selector membership and order. The main-token kernel reads different keys and scales its dot by $1/16$. Certifying a native pool winner alone supplies no upper bound on an omitted main logit. [Native index arithmetic](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L229-L258) · [Immutable replay and pool state](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseAttention.h#L105-L124) · [Main operands and scale](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L860-L881) · [Stable search](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L233)

| 262,144-token terminal decode, one index replica | Exhaustive | Base-16 clustered |
|---|---:|---:|
| Exact complete pools scored | 65,536 | 512 |
| FP32 box descriptors read | 0 | 65 |
| Index contraction FLOPs | 67,108,864 | 590,848 |
| Pool and box payload bytes | 33,554,432 | 328,704 |

For $I$ complete pools, $L$ scored leaves and $A$ internal descriptors **read**, the counts are $1024I$ versus $1024(L+A)$ FLOPs and $512I$ versus $512(L+2A)$ B. Each box holds $2\cdot128$ FP32 endpoints. Both ledgers improve iff $I-L>2A$. The counts exclude heap maintenance, transactions, score-buffer traffic and the separate selected main QK/PV stage (50,331,648 FLOPs at 2,048 selected tokens). Across a causal prefill the pinned exhaustive ranking still has a quadratic term. At 262K the 4,369 internal boxes add **4,473,856 B**, or **13.333% of the 33,554,432 B pool bank / 0.833% of the 536,870,912 B main FP16 KV cache**. [Leaf and KV payloads](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L223) · [Cost crossover](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L233) · [Physical ledger](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L278)

### 49 · Price the pinned tiles and the available staging space

| Single-card model input | Dense / selected / scalar (TFLOP/s) | Read / mixed (GB/s) | Basis |
|---|---:|---:|---|
| MI50 `gfx906` | 23.51 / 23.51 / 11.76 | 876.8 / 661.5 | Pinned four-card rig's per-card rates, FP16 dot2 and FP32 FMA. [QFN_CODEBOOK_AWARE_ROOFLINE.md](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CODEBOOK_AWARE_ROOFLINE.md#L5-L15) |
| 7900 XTX `gfx1100` | 123 / 61.4 / 61.4 | 960 / 960 | Matrix/vector peak scenario. The published bandwidth is used for both streams. [Pinned XTX bandwidth](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-01/ARCHITECTURE_EXECUTION_SCENARIOS.md#L969-L974) · [Model inputs](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L902) |
| RTX 3090 `sm_86` | 164.1 / 37.3 / 37.3 | 873.8 / 801.7 | Pinned FP16 HMMA, FP32 FMA and streaming microbenchmarks. The selected stage uses a vector-rate proxy. [QFN_CUDA_SM86_ROOFLINE.md](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md#L5-L18) |

The HIP HD256 dense specialization uses a $16\times16$ tile. CUDA constructs its generic query tile from the selected number of query warp groups. Its dedicated native tensor admission list excludes the unsharded 24Q/2KV case. The model chooses $B_q=16/16/32$. For **selected** attention, CUDA assigns one warp per head, four or six siblings per CTA, one row and 64-token tiles. The ROCm FA2 path supports $16\times64$ tiles, and its ranked path groups up to six siblings for shared KV. Ranked rows can have different selected lists. The ledger shares across siblings, credits 16-row reuse to the aligned 2,048-row HIP identity region, and charges the ranked gathers. The ordered HIP reduction family requires compiled wave64. [HIP dense HD256](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmFlashAttentionKernels.hip#L3435-L3440) · [CUDA dense tile](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAFlashAttentionShardImpl.cu.inc#L496-L515) · [CUDA admission](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDATensorPrefillGeometry.h#L38-L64) · [CUDAQwenSparseFP16Attention.cuh](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAQwenSparseFP16Attention.cuh#L428-L453) · [ROCmQwenSparseFP16Attention.cuh](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2063-L2085) · [HIP ranked groups](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2573-L2590) · [Wave contract](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/common/ROCmCompiledWaveContract.h#L3-L15) · [Selected traffic](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L955)

For full-center / projected-center INT8, one 64 KiB per-workgroup LDS budget on MI50 or XTX stages **78 / 110 nodes**. A 48 KiB SMEM budget on 3090 stages **59 / 83**. These counts allocate all bytes to records. A real CTA must also allocate its tile buffers, queue and reductions. The pinned HIP FA2 kernel alone budgets 20,864 B of LDS. By capacity one full-center 12.998 MiB active layer fits the XTX's **96 MiB Infinity Cache**, while it exceeds a 4 or 6 MiB L2. The modeled read rates assume a stated sharing schedule. Weight, KV and activation traffic compete for cache residency. [Exact capacities](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L93) · [Packed cache census](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L706) · [Pinned HIP allocation](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2063-L2085) · [AMD cache specifications](https://rocm.docs.amd.com/en/docs-6.3.2/reference/gpu-arch-specs.html)

For the pinned QSA schedule the model gives **167.9 / 95.66 / 106.7 ms** at 16K and **9,165 / 6,027 / 7,010 ms** at 262K in MI50 / XTX / 3090 order. Those times include index projections, exhaustive pool scans, selected gathers and output projection. They use the pin's selected-token objective. For a measured point of reference, the pinned 3090 TP=2 Q6Fast stage reports **1,693.7 µs** for `PREFILL_QSA` at M512 and **119.8 µs** for `VERIFIER_QSA` at M1. Absolute-error gates also have a different contract from bitwise equivalence. CUDA publishes rounded half probabilities in one path, and HIP's FA2 branch drops a tile contribution below a running maximum minus 40. A native-word claim needs those operations and final rounding covered. [QSA stage model](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L933) · [Measured TP=2 stages](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md#L73-L85) · [CUDA probability rounding](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAQwenSparseFP16Attention.cuh#L586-L607) · [HIP cutoff](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2353-L2369)

### 48 · Equal-depth MTP siblings on the verifier paths

The runner builds a compact verifier input plan from request IDs and their draft-token lists. The grouped CUDA QSA verifier reads a prefix and ring cursor, gives row $r$ visibility `prefix + r + 1`, rotates its normalized query using `position_ids_device[r]`, and writes its KV to `(cursor + r) % cap`. The input plan lays out each request contiguously. Its rows verify successive drafts and the final row supplies the bonus distribution. For a parallel branch verifier, siblings at the same logical depth from a common prefix can use the same position ID and RoPE schedule. On **their common visible keys**, the positional transform then preserves the distance between their normalized pre-RoPE queries exactly. [Verifier input plan](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/runner/MTPVerifierForwardExecutor.cpp#L127-L155) · [Draft and bonus row order](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/mtp/MTPSpecDecodeMetadata.cpp#L530-L543) · [Row visibility](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.cuh#L230-L246) · [Position-indexed rotary transform](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.cuh#L396-L428) · [Ring publication](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.cuh#L449-L457) · [Isometry](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1724)

Share the immutable-prefix block descriptors and trial cut. For each branch, rescore the explicit tokens and centers with that branch's query, bound its content drift, and include only its own newly visible ancestors and token. Refine or replay a failing branch. Distinct ring origins, masks, or private KV change the covered set. Reusing a chain row as a sibling without parent-specific visibility would admit another branch's tokens. The proved saving is the elimination of positional drift from the common-prefix cover check. The pin supplies the verifier operations against which that extension must preserve semantics. [New-query gate](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1631) · [Equal-position fixture](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L611) · [Pinned visibility and position](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.cuh#L230-L246)

## 3. Honestly Refuted / Narrowed Ideas

### 47 · Worst-case discovery, priority order and linear-pooling obstructions

**Isolated maxima can force exhaustive work.** For query $(1,1)$, alternate $(1,0)$ and $(0,1)$ in every bottom panel. All background scores are 1, yet every mixed box has cap 2. A planted $(3/4,3/4)$ scores 1.5. Finding it leaves every mixed box competitive. On a diffuse row the inclusive heavy set itself can have size $N$, giving quadratic output size across prefixes. Best-first also need not minimize visits globally. For two heads with seeded maxima $(120,0)$ and $\tau=0$, let two singleton panels have exact score vectors $(90,1)$ and $(0,30)$. Both are initially competitive for head two. Priority by largest absolute cap opens the first panel. Opening the second first certifies immediate exclusion of the first for **both** heads. Duplicating the heads embeds this example among 12 siblings. The cone bound can also be loose. For scalar keys $1,-2$, center 1 and radius $1/2$, summing separately attained maxima gives 2 while the exact joint maximum is 1.5. [Strict cutoff](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L101) · [Conditional width bound](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L126) · [Queue priority](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L99)

**One quartet needle leaves 511 winners unresolved.** In the Track 47 NumPy study at 262K, the base-16 single-needle search read 4,369 boxes and scored 47,072 pools, costing $1024(4,369+47,072)=$ **52,675,584 FLOPs (52.68M)**. The checked-in standard-library driver uses a different seeded background. It reads 4,369 boxes and scores 50,000 pools, or **55,673,856 FLOPs**. Both check the complete top-512 against exhaustive ranking. On the driver's adversarial flat row, alternating $(1,-1),(-1,1)$ gives zero true rectified scores but positive mixed-box caps, even with stable tie-breaking. All $I$ pools and $J$ descriptors must be read. A perfect $B$-ary tree has $J=(I-1)/(B-1)$, so the full-scan FLOP factor $1+J/I$ tends to **$1+1/(B-1)$**. The box-byte factor tends to $1+2/(B-1)$. At $B=16$ the often-quoted **6.67%** counts internal nodes relative to leaves. A box is twice the bytes of a leaf, giving **13.333%** pool-bank overhead at 262K. [Edge count](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L226) · [Exhaustive price](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L238) · [Seeded and adversarial fixtures](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L278)

**A signed linear sketch has a different observation model from a disjunct test.** Identical measurement columns make two token IDs indistinguishable under a key swap. Rectifying a sum of $+1,-1$ gives 0 while summing their ReLUs gives 1. Thus a prepared linear key sketch does not directly produce measurements of the rectified vector. Even when post-ReLU tests are available, equality $\eta=H$ lets background alone trigger a positive row. Generic column elimination can take $O(\operatorname{nnz}(M)+N)$ work. [Column swap](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L189) · [ReLU cancellation](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L185) · [Strict-gap decoder](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L157)

**There is no universal $N/\Delta$ or $N/\Delta^2$ measurement threshold.** The relevant obstructions depend on the sketch, background amplitude and decoder.

- In a raw bucket of size $b$ with background in $[-a,a]$, an empty bucket sum ranges over $[-ba,ba]$. Replacing one entry by a spike $\Delta>0$ gives $[\Delta-(b-1)a,\Delta+(b-1)a]$. The intervals overlap **iff $\Delta\le(2b-1)a$**. With independent $\pm a$ background, the difference of the two background sums is $W=a\sum_{i=1}^{2b-1}\epsilon_i$. For $r=2b-1$, $\mathbb EW^2=ra^2$ and $\mathbb EW^4=(3r^2-2r)a^4$. Symmetry and Paley–Zygmund give $\Pr(W\ge a\sqrt{r/2})\ge1/24$. This is a failure bound for ranking raw sums at small gaps. A known off-lattice spike could reveal its bucket from the residue instead. [Exact overlap](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L206) · [Moment recurrence](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L210)
- The $N-1$ contrasts $k_i-k_N$ preserve every ranking for arbitrarily small positive gaps, ruling out both proposed universal inverse-gap counts. Conversely a linear sketch of rank below $N-1$ has a nonconstant kernel vector $v$. Put $\pm\epsilon v_j$ in one coordinate of each unit key, use a common small tie-breaking coordinate, and complete the norm with the same third coordinate in both tables. The sketches agree, while a query on the first two coordinates has distinct unique winners. [Anchor contrasts](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L216)
- For a **normalized fixed gap**, project onto the row space of a rank-$r$ sketch with projector $P$. Two low-leverage indices satisfy $P_{ii}+P_{jj}\le2r/N$. Then $w=(I-P)(e_i-e_j)$ differs from $e_i-e_j$ in sup norm by at most $e=2\sqrt{r/N}$. Put $v=w/(1+e)$ and form unit-key tables $(\pm v_j,\sqrt{1-v_j^2})$. The sketch is identical in both, and the unit query $e_1$ selects different winners with gap at least $(1-2e)/(1+e)\ge1/2$ for $r\le N/100$. This adversarial rank bound assumes unit keys and queries. It coexists with exact recovery under a nonnegative total-background promise.

### 48 · Entropy, value regularity and time do not certify each other

**Shannon entropy cannot give a universal $O(H/\ln(N/k))$ tail cap.** Put $(1-N^{-2})/2$ on each of the first two tokens and spread the remaining $N^{-2}$ equally. For $k=1$, $H\to\ln2$ and $T_1\to1/2$ while $H/\ln N\to0$. In another row, one peak plus uniform dust $\varepsilon$ has $H=h_2(\varepsilon)+\varepsilon\ln(N-1)$ and $T_k=\varepsilon(N-k)/(N-1)$. Halving the dust requires $k\ge(N+1)/2$. For diffuse logits the suggested KL bound $\ln\cosh\rho$ also fails. Weights $(e^2,1,1,1,1,1)$ give KL to uniform about 0.467782 at $\rho=1$, above 0.433781. The proved quadratic upper bound is $\rho^2/2$. [Shannon counterfamily](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L429) · [Needle and dust](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L743) · [KL bounds](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L841)

**The intermediate phase defeats both pure sparse and pure low-rank approximations.** Take $k=\lfloor\sqrt N\rfloor$ and $g=\lfloor N/k\rfloor$ disjoint groups of $k$ columns. Each row averages one group, then mixes in uniform dust $\gamma=N^{-2}$, using every group. The row has $k$ peaks of height $(1-\gamma)/k+\gamma/N$ and entropy near $\ln k$. Keeping $\lfloor k/4\rfloor$ columns omits at least $3/4$ of its mass. On the $g$-dimensional subspace of group-constant values, any rank-$r<g$ approximation kills some input of sup norm one. The group-average map preserves that norm, and mixing the dust changes the output by at most $2\gamma$. The induced output error is therefore at least $1-2/N^2$. The construction fits a late-query/earlier-key causal rectangle. Sharing group sums still evaluates the structured family efficiently. The lower bounds apply to the two representation classes. [Sparse and rank witness](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L988) · [Positive finite rows](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L442)

**Value sparsity needs both the right basis and accessible attention masses.** A ramp $v_j=aj+b$ gives $d_B=-a\ell^{3/2}/4$ on every length-$\ell$ block. At $N=4,096$ all **4,095 Haar details** survive a nonzero slope and **zero Alpert blocks** survive. Gaussian white noise has white covariance after an orthogonal transform and every detail is nonzero almost surely. The seeded integer-noise fixture also had **4,095/4,095 nonzero Haar details**. Discrete noise can cancel in other draws. The two discarded-detail bounds have no universal ordering. Taking $a=(c,0),d=(1,1)$ gives energy bound $\sqrt2|c|$ and maximum-detail bound $|c|$, while $a=(c,c),d=(1,0)$ reverses the inequality. Even a single step value can require the mass of an entire half-prefix. One unexamined logit can change that mass by a constant. [Ramp identity](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1202) · [White noise](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1399) · [Residual bounds](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1126) · [Noise and ramp fixtures](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L500)

**A valid guard can violate subadditivity.** For centered keys $\{\pm(1,0),\pm(0,1/2)\}$, $G(x,y)=\min(\sqrt{x^2+y^2},|x|+|y|/2)$ encloses the support. Yet $G(3,4)=5>\sqrt{10}+3/2=G(3,1)+G(0,3)$. Transport the old bound on the **true radius** using a fresh drift enclosure. Recompute the center logit even for identical keys, since its common shift may be large. [Exact counterexample](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1515) · [True-radius inequality](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1503) · [Transported guard](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1533)

**One time step can invalidate post-RoPE reuse on identical content.** For rotary pair $\ell$ at frequency $\omega_\ell$, fixed pre-RoPE content gives $\lVert R_{t+\Delta}q-R_t q\rVert^2=4\sum_\ell\sin^2(\Delta\omega_\ell/2)\lVert q_\ell\rVert^2$. A unit pair at $\omega=1$ moves 0.958851 in one step. Its dense output error 0.6208156 exceeds tolerance 0.05 and the frozen gate rejects. At $\omega=10^{-4}$ the gate accepts with bound 0.0000760. The fast-band lower bound depends on how much query energy lies in the band. At equal position the positional term vanishes, while differing content, visibility or private KV still require checks. [Chord law](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1687) · [Fast-band lower bound](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1704) · [Fast, slow and same-position trials](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L569)

### 49 · Byte floors, divergent masks and late replay

**A rounded centroid breaks zero-mean secant cancellation.** Centering logits at $\hat z$ gives residual sum $n(z-\hat z)$. For a singleton with $z=1,\hat z=0$, true-centered spread is zero but mass is $e$, outside the naive interval $[1,1]$. Projecting a center can also hide its entire dot. Two singleton centers $\pm M e_2$, values $\pm1$, $Q=e_1^\top$ and $u=e_2$ give true output $\tanh M$ against a zero projected estimate. The $\eta$ shift covers both errors. A constant-value block with rounded value center also needs the $\Delta_c U$ term. [Shift sum](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L42) · [Shifted secant](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L47) · [Value correction](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L57)

**The four byte arrays alone exceed 700 B.** At rank 16, $256+256+256+16=784$ B before the 48 B header. At 262K, twelve full-center layers total **155.98 MiB**, and even twelve projected-center layers need **110.99 MiB**. The XTX's **96 MiB** can stage the one active layer assumed here by capacity. A twelve-layer residency claim fails. Capacity arithmetic allows up to seven full-center or ten projected layers if every byte were available. Actual residency requires sharing the cache with other traffic. [Wire sizes](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L85) · [Cache inequalities](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L101) · [Byte census](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L706)

**Twelve disjoint sibling frontiers inflate fixed-width lockstep work 12×.** On a private level with $v$ visits per head, $U=V=12v$ record/head visits, but fixed-width issue is $12U=144v$ slots for $12v$ useful evaluations. The fixture's 24 disjoint leaf visits issued **288 / 144 / 96 slots** at widths 12 / 6 / 4. Complete traversals from one root share at least that root. Counting disjoint leaf visits as disjoint whole traversals misprices the crossover. [Disjoint sets](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L125) · [Subgroup tradeoff](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L142) · [Issued-slot census](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L818)

**An untiled FLOP count overstates GPU speedup.** Track 41's **222.46×** at 16K was a dense-to-guarded operation ratio on one owner. Here the 16K tiled zero-replay, full-sublayer estimates are **2.85× / 2.40× / 2.17×**. Common projections reduce even a favorable core speedup. Cache capacity alone establishes neither achieved bandwidth nor compulsory external reads. With independent per-head fetches, asymptotic dense contraction intensity at $B_q=16$ is only 16 FLOPs/B, below the MI50 read ridge of about 26.8 FLOPs/B. The four-feature centered Whitney scenario in the transcript also assumes zero replay. On the separate power-law study, its gate failed on 960/1,024 rows on each spectrum, corresponding to 99.604% of causal work. Its rank-one control passed. [Track 41 operation ledger](../qfn_gqa_anisotropic_hybrid_and_adjacent_experiments.py#L285) · [Core/sublayer inequality](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L207) · [Whitney cost scenario](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L960) · [Card comparisons](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L988)

**Fallback imposes a hard Amdahl ceiling in additive cost units.** With $a=C_{\rm near}/C_{\rm dense}$ including failed probes, and replay costing at least $fC_{\rm dense}$, speedup is at most $1/(f+a)$. For $a=0.01,f=0.10$ it is at most $100/11=9.091$×. Replaying the last $m$ full rows gives $f=m(2N-m+1)/(N(N+1))$. Thus the last 10% of rows cost about **19%** of dense work, and with the same probe budget the ceiling falls to about **5×**. For sublayer time use the common-stage formula in §1. Different replay throughput changes the time price of a failed pair. [Amdahl bound](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L171) · [Suffix work](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L187) · [Exact fallback checks](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L988)

## 4. Machine-Checked Lean 4 Proof Inventory (84 Public Theorems)

The three modules contribute 28 public theorems apiece. Each link points to the declaration line. The proofs establish the stated bounds, identities and model implications. The experiment driver supplies fixture counts and device-model inputs.

### 47 · GQASubquadraticDiscoveryAndGroupTest (28)

| Public theorem | Verified result |
|---|---|
| [cone_guard](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L32) | Center-direction support plus query radius times maximum key norm bounds every member logit. |
| [subcone_guard](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L42) | An assigned sibling inherits its own cone's center and radius bound. |
| [guarded_min](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L49) | Taking the smaller of two valid upper endpoints preserves the enclosure. |
| [block_mass](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L53) | A logit ceiling $U$ bounds block mass by $\lvert B\rverte^U$. |
| [forest_mass](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L61) | Mass caps add over a pairwise-disjoint forest of omitted blocks. |
| [removal](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L69) | Removing tail mass changes the mean by its original mass fraction times the difference of conditional means. |
| [fraction_cap](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L75) | A retained floor $\ell>0$ and omitted cap $m$ bound the omitted fraction by $m/(\ell+m)$. |
| [omission](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L82) | Multiplying that fraction bound by a value diameter bounds the coordinate error. |
| [sharp](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L91) | Retained value 0 and omitted value $D$ attain the omission bound at tight masses. |
| [threshold](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L97) | A strict cap below the observed maximum minus $\tau$ excludes a true $\tau$-heavy token. |
| [frontier_stop](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L101) | Per-head strict cutoffs over a covering frontier exclude every remaining token for every head. |
| [kth_witness](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L111) | $K$ retained witnesses above a strict cap prove at least $K$ visible scores outrank the pruned item. |
| [tie_guard](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L118) | At an equal score cap, a smaller boundary ID defeats every possible descendant ID. |
| [width_charge](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L126) | At most $HW$ expansions of fanout at most $B$ cost at most $1+BHW$ reads including the root. |
| [private_neg](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L137) | Each outsider with a private clean row has an incident negative test. |
| [spike_row](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L146) | A nonnegative row containing a spike of height at least $H$ has sum at least $H$. |
| [clean_row](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L151) | A background-only row has sum below $H$ under the strict total-background gap. |
| [disjunct_decode](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L157) | All tests incident to a column are positive exactly for the spike columns. |
| [pairwise_private](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L173) | Column weight greater than the sum of the overlap bounds guarantees a private test. |
| [relu_cancel](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L185) | Summing $+1,-1$ before ReLU loses one unit of rectified mass. |
| [collision](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L189) | Swapping two keys with identical measurement columns preserves every vector-valued measurement. |
| [interval_overlap](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L206) | The lower spike endpoint is at most the upper empty endpoint exactly when $\Delta\le(2b-1)a$. |
| [sign_moment_step](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L210) | Averaging the updates $w\pm a$ gives the second- and fourth-moment recurrences. |
| [contrasts](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L216) | Equal score differences to a common anchor preserve every strict pairwise ranking. |
| [payload](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L223) | A width-128 FP32 pool is 512 B. Two owners' width-256 FP16 K and V cost 2,048 B/token. |
| [edge_count](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L226) | The edge count of a full $B$-ary tree gives $(B-1)J+1=I$ for $J$ internal nodes and $I$ leaves. |
| [crossover](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L233) | Tree work beats exhaustive work exactly when descriptor cost is below skipped-leaf cost. |
| [flat_cost](../MLResearch/GQASubquadraticDiscoveryAndGroupTest.lean#L238) | Scoring every leaf and internal node at equal price costs $1+J/I$ times the flat scan. |

### 48 · GQAEntropyPhaseWaveletAndReuse (28)

| Public theorem | Verified result |
|---|---|
| [renyi_tail_sharp](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L108) | A uniform prefix attains the best finite homogeneous coefficient for $0<\alpha<1$. |
| [tail_slice_two_prefixes](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L216) | On a feasible fixed-tail slice, a continuous concave functional has a minimizer supported on at most two prefix weights. |
| [half_tail_fin](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L273) | A separating square-root threshold bounds tail squares by the squared total root sum divided by four times head cardinality. |
| [half_tail_cap_exact](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L566) | The finite maximum over feasible prefix pairs equals the greatest tail under a root-sum budget. |
| [half_tail_floor_exact](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L684) | At exact root sum $S$, the least tail is zero up to $\sqrt k$ and equals the attained two-group inverse above it. |
| [shannon_tail_log](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L718) | On an ordered probability row, the tail mass times $\ln(k+1)$ is at most the Shannon entropy. |
| [needle_dust_tail](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L743) | One peak plus equal dust gives explicit entropy, tail mass and the exact retention threshold for halving the dust. |
| [spread_kl](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L841) | A logit spread $2\rho$ bounds KL from the base row by both $\rho^2/2$ and the endpoint-chord bound. |
| [spread_mean_error](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L972) | A common logit shift cancels, and bounded relative logit spread controls total variation and vector mean error. |
| [block_peaks_sparse_rank](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L988) | Positive block-peak rows have an explicit sparse omission floor. Rank below the group count loses some bounded group-constant input. |
| [haar_whitney_support](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1073) | A Haar test covers the union of its two child intervals and closes at the right endpoint of the associated Whitney block. |
| [haar_parseval](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1114) | Across value channels, squared dyadic block energy equals normalized root energy plus all detail energies. |
| [wave_pair](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1120) | An orthogonal matrix preserves the inner product of the transformed weight and value channels. |
| [drop_detail_bounds](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1126) | Both the product of energy norms and the weight one-norm times the largest dropped detail bound the residual. |
| [jump_detail_count](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1161) | At each scale the number of nonzero Haar blocks is at most the smaller of jump count and available blocks. |
| [haar_affine_block](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1202) | An affine slope $a$ gives child-sum difference $-ah^2$ for child length $h$. |
| [alpert_jump_count](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1342) | Only affine-piece changes can activate Alpert detail blocks. Two child-moment equations characterize zero detail. |
| [white_noise_coeff_cov](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1399) | Orthogonal transforms preserve white covariance. Under a joint density every transformed coefficient is nonzero almost surely. |
| [kv_reconstruction_error](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1422) | Uniform key and value errors give output error at most $e_V+D\tanh(\lVert u\rVert e_K/2)$. |
| [affine_run_contract](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1469) | Geometric mass and first moment contract visible affine runs, including the constant-logit limit. |
| [centered_drift](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1492) | Changing the query changes a centered logit by its drift dotted with the centered key, bounded by the product of norms. |
| [true_radius_subadditive](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1503) | The maximum absolute centered dot is subadditive in the query. |
| [guard_failure](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1515) | A concrete minimum of ball and box enclosures violates subadditivity. |
| [frozen_frontier](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1533) | Adding an old centered enclosure and a drift enclosure bounds every new centered logit. |
| [reuse_output_gate](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1631) | Rescored explicit tokens plus frozen block summaries give a positive denominator floor and normalized error certificate. |
| [rope_chord](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1687) | A rotary pair's squared displacement is four times its squared norm times the squared half-angle sine. |
| [fast_band_lower](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1704) | A minimum chord and a lower bound on fast-band energy yield a lower bound on total rotary drift. |
| [sibling_isometry](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L1724) | Applying the same rotations to two queries preserves squared content distance including NoPE coordinates. |

### 49 · GQAWarpCoherentCompactNodesAndRoofline (28)

| Public theorem | Verified result |
|---|---|
| [radius_shift](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L29) | Moving a center enlarges an absolute radius by at most the center distance. |
| [projected_anchor](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L34) | Projected rounding and the discarded-center dot contribute additively to the anchor error. |
| [sum_shift](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L42) | Shifting zero-sum residuals by $t$ makes their sum $nt$. |
| [shifted_mass](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L47) | A decoded anchor with error $\eta$ gives lower mass $ne^{\hat z-\eta}$ and upper mass $ne^{\hat z+\eta}\cosh\rho$. |
| [value_shift](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L57) | Value-centroid error $d$ adds at most $Ud$ to a block's centered numerator residual. |
| [midpoint](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L64) | A mass in $[L,U]$ differs from its midpoint by at most $(U-L)/2$. |
| [local_pool](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L69) | Local residuals bounded by $\epsilon L_B$ certify a pooled normalized error at most $\epsilon$. |
| [outward_scale](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L80) | Positive-scale ceiling quantization decodes to a valid upper endpoint. |
| [record_bytes](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L85) | The five packed records cost 3,156, 3,220, 1,620, 832 and 592 B. |
| [capacities](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L93) | 64 KiB / 48 KiB hold 78 / 59 full INT8 or 110 / 83 projected INT8 nodes. |
| [tree_count](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L98) | Two full trees with 64-token leaves at 262K have 16,382 records. |
| [cache_fit](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L101) | One full-center layer fits 96 MiB. Twelve projected layers exceed it. |
| [mask_partition](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L105) | Passing and failing subsets together cover the incoming sibling mask. |
| [mask_disjoint](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L111) | The outgoing pass and fail masks are disjoint. |
| [union_upper](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L116) | The shared visit count is at most the sum of individual visit counts. |
| [union_lower](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L120) | The shared visit count is at least each participating head's visit count. |
| [disjoint_twelve](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L125) | Twelve pairwise-disjoint sets of cardinality $v$ have $12v$ elements in their union. |
| [eytzinger](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L132) | Integer parent indexing recovers the parent from either zero-based child index. |
| [traversal_crossover](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L136) | Group traversal wins exactly when saved record time exceeds extra head-slot and queue time. |
| [split_crossover](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L142) | A subgroup split wins exactly when saved slot time exceeds duplicate reads and added queue cost. |
| [tile_sum](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L151) | Summing complete query tiles' terminal visibilities gives $B_q m(m+1)/2$. |
| [ridge](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L160) | At positive rates compute time dominates exactly when bytes times compute rate is at most work times bandwidth. |
| [weighted_work](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L165) | The visibility-weighted replay fraction times its pair denominator recovers replay work. |
| [amdahl](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L171) | A replay floor and additive probe cost cap speedup by the reciprocal of their dense-cost fractions. |
| [fallback_target](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L181) | Strict speedup above $S$ needs replay fraction below $1/S-a$ in the reciprocal model. |
| [last_rows](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L187) | The last $m$ rows contain exactly $m(2N-m+1)/2$ visible pairs per head. |
| [decode_threshold](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L197) | A build amortizes strictly above build time divided by per-step saving, first at the floor plus one. |
| [whole_layer](../MLResearch/GQAWarpCoherentCompactNodesAndRoofline.lean#L207) | Adding common nonnegative stage time reduces a favorable core speedup toward one. |

## 5. Verification Transcript

### Repository-wide paranoid Lean gate

Lean 4.34.1 completed **3,639 build jobs** with warnings treated as errors. The linter passed, and MLAudit verified **15,445 declarations across 74 modules** at `trustLevel=0`. The source inventory contains **2,019 public theorems**, including the 84 in §4. [Lake configuration](../lakefile.toml) · [Paranoid audit driver](../scripts/Audit.lean)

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

CPython 3.10.12 exited with status 0 from the repository root with assertions enabled. Stdout contains **87 lines, 6,873 UTF-8 bytes including the final LF**. Its SHA-256 is `87b94271dcf7dec0bcdd8cce235ec51c01acf5ba0bb678b3f25d80902e435493`. [Experiment entry point](../qfn_gqa_discovery_entropy_and_roofline_experiments.py#L1043)

```sh
python3 -B -Werror qfn_gqa_discovery_entropy_and_roofline_experiments.py
```

```text
QFN verification | Batch 16 | deterministic causal GQA

Track 47. Subquadratic discovery and group testing
  Main keys, 12 siblings | tokens scored (cluster / needle / diffuse)
        N      cluster     needle    diffuse     pruned   false negatives   max mass-error cap
    4,096           64         64      4,096    98.4375%        0             9.33e-15
   16,384           64         64     16,384    99.6094%        0             3.77e-14
   65,536           64         64     65,536    99.9023%        0             1.51e-13
  262,144           64         64    262,144    99.9756%        0             6.06e-13
  Divergent heads, 16K | 1 cone 16,384 scored | 4 cones 256 scored, 81 reads | same 4 heavy IDs
  Base-16 QSA top-512 | descriptors read / exact quartet pools scored
        N         cluster          needle         diffuse     box bytes
    4,096          37/512        69/1,024        69/1,024        70,656
   16,384          49/512       273/4,096       273/4,096       279,552
   65,536          53/512    1,093/14,704    1,093/16,384     1,119,232
  262,144          65/512    4,369/50,000    4,369/65,536     4,473,856
  262K cluster | 67,108,864 → 590,848 FLOPs (113.6×) | 33,554,432 → 328,704 bytes (102.1×)
  Packed boxes | 13.333% pool / 0.833% KV overhead
  15×25 2-disjunct tests | all 300 spike pairs recovered | bucket swap hides ID, ReLU pooling cancels +1 and −1
PASS  Track 47

Track 48. Entropy, wavelets and temporal reuse
  N=16, k=4   S²     lower tail     upper tail     S²/(4k)
               2              0      0.0153884        0.125
               4              0       0.103899         0.25
               8      0.0669873            0.5          0.5
              12           0.25       0.666667         0.75
              16           0.75           0.75            1
  Rényi sharp at U_(2k) | 461 integer-root rows | Shannon T_k ≤ H/ln(k+1) on 532 ordered rows
  Shannon counterfamily N=2^m | T_1 ≥ 1/2 while H/ln N ≤ 3/m → 0
  floor(√N) peaks | top k/4 omits ≥ 3/4 | rank < floor(N/k) incurs ℓ∞ output error ≥ 1−2/N²
  Dyadic streams    N  jumps    Haar step / affine     Alpert affine blocks
                4,096     32          255 / 4,095                 223
               16,384     32          319 / 16,383                287
               65,536     32          383 / 65,535                351
  Single ramp | 4,095 Haar, 0 Alpert | white noise | 4,095 nonzero details, exact Parseval energy and attention pairing
  guard_failure | G(3,4) = 5 > √10 + 3/2 = G(3,1) + G(0,3)
  Two frozen blocks + new explicit token | exact output error 15/122 ≤ 30/43
  Frozen frontier          drift     dense error       bound     gate
  fast, one step         0.958851       0.6208156   2.2881240   reject
  slow, one step         0.000100       0.0000760   0.0000760   accept
  MTP, identical         0.000000       0.0000000   0.0000000   accept
  MTP, changed           0.020000       0.0151982   0.0155871   accept
  Same-position parallel MTP | 12 siblings, exact squared distance preserved, zero positional drift
PASS  Track 48

Track 49. Compact records, warp-coherent traversal and rooflines
  5,250 rational outward-quantization checks | 70 blocks × 25 queries × FP16/BF16/INT8
  Packed record      bytes     gain   LDS64K  SMEM48K    L2 4MiB / 6MiB   IC 96MiB
  FP32 k=8         3,156 B    1.00×      20       15      1,328 / 1,993      31,895
  FP32 k=16        3,220 B    1.00×      20       15      1,302 / 1,953      31,261
  FP16/BF16        1,620 B    1.99×      40       30      2,589 / 3,883      62,137
  Full INT8          832 B    3.87×      78       59      5,041 / 7,561     120,989
  Projected INT8     592 B    5.44×     110       83      7,084 / 10,627    170,039
  262K, two owners | 16,382 records | full 12.998 MiB, projected 9.249 MiB | either layer fits XTX 96 MiB Infinity Cache
  Full INT8 | 0/1,024 rows replayed | max certificate 0.0002809, max dense error 0.0000709
  Projected INT8 | 0/1,024 rows replayed | max certificate 0.0002766, max dense error 0.0000709
  Eytzinger BFS | 73 shared records, 12 cuts match independent DFS | 24 disjoint leaf visits, 288/144/96 issued slots at widths 12/6/4
  Zero-replay roofline, modeled ms per attention sublayer (f_max for strict 10×, — infeasible)
  GPU / arch            Bq        N       dense        QSA    compact    Whitney    gain    f_max   decode steps
  MI50 gfx906           16    4,096      26.13      29.57       18.3      19.52   1.43×        —        42
  MI50 gfx906           16   16,384      209.7      167.9      73.66      80.61   2.85×        —        53
  MI50 gfx906           16   65,536      2,523      1,018      296.4      332.6   8.51×        —        64
  MI50 gfx906           16  262,144     37,030      9,165      1,193      1,371   31.0×    6.99%        74
  7900 XTX gfx1100      16    4,096      4.994      13.78      4.094      4.863   1.22×        —        32
  7900 XTX gfx1100      16   16,384      40.09      95.66      16.69       21.2   2.40×        —        40
  7900 XTX gfx1100      16   65,536      482.2      627.7      68.04      91.82   7.09×        —        48
  7900 XTX gfx1100      16  262,144      7,078      6,027      277.2      395.3   25.5×    6.27%        56
  RTX 3090 sm_86        32    4,096      3.743      18.63      3.367      4.305   1.11×        —        35
  RTX 3090 sm_86        32   16,384      30.05      106.7      13.84      19.32   2.17×        —        43
  RTX 3090 sm_86        32   65,536      361.4      703.8      56.88      85.65   6.35×        —        52
  RTX 3090 sm_86        32  262,144      5,305      7,010      233.5      376.2   22.7×    5.77%        61
  Decode, modeled µs per sublayer | aligned warm and full-history cold tree
  GPU / arch                      N       dense        QSA       warm       cold
  MI50 gfx906                4,096      160.4      161.4      150.9      543.5
  MI50 gfx906               16,384      189.1      163.8        151      2,140
  MI50 gfx906               65,536      303.9      173.5        151      9,781
  MI50 gfx906              262,144      763.1      212.1        151     45,370
  7900 XTX gfx1100           4,096      112.7      112.3        104      374.5
  7900 XTX gfx1100          16,384      138.9        114        104      1,475
  7900 XTX gfx1100          65,536      243.8      120.6        104      6,740
  7900 XTX gfx1100         262,144      663.2      147.2      104.1     31,260
  RTX 3090 sm_86             4,096      134.1        134      124.5      448.4
  RTX 3090 sm_86            16,384      162.9        136      124.6      1,766
  RTX 3090 sm_86            65,536      278.1        144      124.6      8,071
  RTX 3090 sm_86           262,144      738.9      175.9      124.6     37,430
PASS  Track 49
```
