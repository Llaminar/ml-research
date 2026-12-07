# Certified near-linear full softmax attention for Qwen3.8-Flash-Next

## Overview and the post-ETH full-attention question

**A universal near-linear replacement for dense causal softmax would also give a near-linear Orthogonal Vectors (OV) algorithm** in the growing-dimensional regime below. The reduction is unconditional. A runtime lower bound requires an OV hardness hypothesis. **Certified near-linear full GQA is achievable under checkable geometric conditions.** A tree can account for every visible token with a small frontier, and affine-lattice keys admit an exact, full-rank `O(N log³ N)` causal prefill in field operations at fixed width.

At **65,536 tokens and width 256**, one cold, synthetic 12-head decode on tight key *and* value clusters used **8.16× fewer FLOPs and ran 2.06× faster** at both $10^{-3}$ and $10^{-4}$ maximum coordinate error. For correctly rounded **BF16**, the factors were **2.43× and 1.16×**, with **0/3,072 bit diffs**. The CPU benchmark charged the full index build and the scans needed to resolve rounding boundaries. Wide isotropic clusters sent all heads back to dense, at **0.89× FLOP speedup and 0.70× wall-clock speedup** at the same length. These timings describe one terminal row of one KV group. Measuring a speedup across trained QFN layers and all prefill rows remains open.

### Operator and unit of work

QFN uses attention at layers $3,7,\ldots,47$ (zero-based), **12 of its 48** trunk layers. Each has $H_q=24$, $H_{kv}=2$, and $d=d_v=256$. Head $h$ reads the K and V of owner $g=\lfloor h/12\rfloor$. Of the 256 Q/K channels, 64 undergo RoPE and 192 use no positional rotation (NoPE). For prepared Q and K after rotation, set $u_{ih}=q_{ih}/16$. Traditional dense causal softmax, before the output gate, is

$$
w_{ihj}=\exp(u_{ih}^{\mathsf T}k_{jg}),\qquad
Z_{ih}=\sum_{j=0}^{i}w_{ihj},\qquad
y_{ih}=\frac{\sum_{j=0}^{i}w_{ihj}v_{jg}}{Z_{ih}} .
$$

The diagonal is visible. QFN's usual sparse attention (QSA) first selects tokens with a separate indexer. Here the sum runs over the **entire prefix**, even if the indexer nominates heavy candidates. Twelve siblings can share the index build, key features and value summaries. Each query retains its own weights, normalizer and error test. At $N=262{,}144$, one dense prefill has $N(N+1)/2=34{,}359{,}869{,}440$ causal pairs per query head, or $824{,}636{,}866{,}560$ per attention layer. [Layer count and interval](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpPublishedGeometry.h#L14) · [Layer assignment](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpConfig.cpp#L149) · [Head geometry](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpPublishedGeometry.h#L16) · [Partial rotary transform](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L264) · [Grouped KV reads](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L396) · [Scaled softmax and value contraction](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L398)

### Which complexity premise survives?

The October 2026 Anthropic and OpenAI papers give $2^{o(n)}$-time algorithms for counting satisfying assignments at every fixed clause width, up to polynomial input factors. Decision follows by testing whether the count is positive. This refutes ETH and SETH. The split-and-list implication runs from a faster explicit-list OV algorithm to a SAT algorithm. Reversing that arrow would require a further reduction. We therefore state low-dimensional OV hardness directly whenever using it. [Anthropic paper and formal statements](https://github.com/anthropics/formal-math/blob/16a5ce41304fcdaea4e0be7c132e1c361dc26da5/eth/README.md) · [OpenAI paper, revised October 25](https://github.com/openai/math/blob/main/preprints/The-Exponential-Time-Hypothesis-is-False-October-25-2026/build/main_full_version.tex)

Entry bounds change the question. For $d=O(\log N)$, entries bounded by $o(\sqrt{\log N})$ and inverse-polynomial additive error, Alman and Song give an unconditional $N^{1+o(1)}$ upper bound for their $QK^\top/d$ normalization. At $d=256$, substituting $4Q,4K$ reproduces QFN's scale. Establishing the required entry bound still takes a separate argument. A November preprint reports the conditional exponent $1+\min\{W/\ln N,1\}$ at fixed nontrivial precision with bounded values, $d/\log N\to\infty$ and $d=N^{o(1)}$, where $W$ is the maximum within-row logit spread. Section 1 gives a simpler causal decision reduction with an explicit gap. Neither growing-dimensional statement sets an asymptotic lower bound on one fixed-width checkpoint. [Alman and Song, Theorems 1.3–1.4](https://proceedings.neurips.cc/paper_files/paper/2023/file/c72861451d6fa9dfa64831102b9bb71a-Paper-Conference.pdf) · [Fast Attention after SETH](https://hexagonmath.org/2611.00132v1)

## Executive scorecard and `ShorResearch` technique transfer map

| Candidate | Guarantee for the dense output | Evidence and limiting condition |
|---|---|---|
| Direct causal OV and purity | A tenth-accurate scalar decides OV. A retained set's mass is bounded by row purity. | Ordinary causal mask, positive exponential weights, full normalization. Top-64 can err by 1.96875 even with exact scores. |
| N2-Fast · secant monopole | Deterministic coordinate intervals on a query-specific frontier. One BF16 cell certifies one exact output word. | Cold 65,536-token CPU decode wins on tight clusters. The measured dispersion grid had 0/162 prefill wins. |
| N6 · affine lattice | For arbitrary queries and values, every causal numerator and denominator is a prefix polynomial. | Full-rank rational cases exact at all 64 and 128 rows. Fast arithmetic requires a stable evaluation scheme for finite precision. |
| N1 · landmarks and heavy corrections | Signed tail approximations give a deterministic error certificate if $\widehat Z>E$. | One corrected key suffices at 262K on the spike-plus-flat row. Rank-32 raw power bounds were vacuous on 24/24 sampled head-rows. |
| N3 · partial-RoPE templates | A uniform logit perturbation $\gamma$ gives the sharp output bound $D\tanh(\gamma/2)$ for value range $D$. | Two keys attain equality. Work depends on template counts and NoPE separation rank. |
| N4 · shared proposal | One proposal minimizes the sum of 12 collision factors. Whole-row envelope rejection gives unbiased readout. | Summed factor 32.2347 to 20.2500 on the replay. A balanced flat row still needs $10^8$ independent draws for RMS $10^{-4}$. |
| N5 · Random Maclaurin | The scalar Chebyshev truncation and the random feature estimator have separate errors. | At width 128 per degree, median output error 0.6504 and 18/100 nonpositive denominators at operand scale two. |

**Five mathematical transfers.** The source column identifies the original result. The right column states the additional attention argument. In particular, the shared-head minimizer and the frontier error certificate have their own Batch 6 proofs.

| Technique | Pinned `ShorResearch` source | Transfer to full GQA |
|---|---|---|
| 1 · Account for discarded spectral energy | Marginal $\chi^2$ equals the sum of squared nonconstant Walsh biases of a normalized law. [`ReadoutPhaseTransition.lean`](https://github.com/dbsanfte/ShorResearch/blob/0baff33a1afad5be21257c88a5c51de71c99c2cc/ShorResearch/ReadoutPhaseTransition.lean#L1313) | For an orthonormal row expansion on $m$ tokens, discarded squared energy $E_2$ gives $\lVert e\rVert_1\le\sqrt{mE_2}$. A cheap per-query energy bound can pay for N1 tail error or N3 truncation. Computing the whole row to get $E_2$ spends the saving. |
| 2 · Conserve mass under adaptive refinement | Each distinct-query leaf has its cylinder mass, and the leaf masses sum to one. [`ScatteredReadout.lean`, leaf identity](https://github.com/dbsanfte/ShorResearch/blob/0baff33a1afad5be21257c88a5c51de71c99c2cc/ShorResearch/ScatteredReadout.lean#L1923) · [Conservation](https://github.com/dbsanfte/ShorResearch/blob/0baff33a1afad5be21257c88a5c51de71c99c2cc/ShorResearch/ScatteredReadout.lean#L1946) | Replacing a parent by a disjoint cover of its children preserves the exact numerator and mass. N2 can split different blocks for different heads. The same partition can supply N4 proposal strata. |
| 3 · Bound and optimize quadratic mass objectives | The total-purity bound controls the mass retained on any subset. The weighted covering objective sums squared amplitudes divided by positive weights. [`WhiteBoxCircuitBarriers.lean`](https://github.com/dbsanfte/ShorResearch/blob/0baff33a1afad5be21257c88a5c51de71c99c2cc/ShorResearch/WhiteBoxCircuitBarriers.lean#L114) · [`PrescribedSosAndAdaptiveReadoutBarriers.lean`](https://github.com/dbsanfte/ShorResearch/blob/0baff33a1afad5be21257c88a5c51de71c99c2cc/ShorResearch/PrescribedSosAndAdaptiveReadoutBarriers.lean#L156) | Cauchy–Schwarz bounds sparse capture by $\sqrt{k\sum p_j^2}$. Applied to shared proposal weights, its equality case gives $\pi_j\propto\sqrt{\sum_h p_{hj}^2}$. The former concerns discarded mass, the latter estimator variance. |
| 4 · Diagonalize only with a verified symmetry | The shell operator has a multiplicative-character identity with a Dirichlet symbol. [`RunAutocorrelationAndDirichletShell.lean`](https://github.com/dbsanfte/ShorResearch/blob/0baff33a1afad5be21257c88a5c51de71c99c2cc/ShorResearch/RunAutocorrelationAndDirichletShell.lean#L329) | A fixed rotary content pair yields a kernel of positional lag and admits convolution. Actual token content needs a template-residual bound before this symmetry can be used. |
| 5 · Evaluate one polynomial at many shifts | A translated interval product is an evaluation of a polynomial independent of its start. [`IntervalProjection.lean`](https://github.com/dbsanfte/ShorResearch/blob/0baff33a1afad5be21257c88a5c51de71c99c2cc/ShorResearch/IntervalProjection.lean#L13) | N6 builds one polynomial of left-block values and evaluates it at all right-sibling query bases. Sharing this polynomial works for arbitrary values and a nonsingular exponential kernel. |

## 1. Direct causal OV, the purity lower bound and exact full-rank affine lattices

### A ten-line reduction to the ordinary dense operator

1. Start with two lists $A,B$ of $n\ge1$ Boolean vectors of dimension $d_0$. Choose an integer $L\ge\ln(8n)$, for example $\lceil\log_2(8n)\rceil$.
2. Emit $n$ database tokens with keys $(-Lb_j,0)$ in $d_0+1$ dimensions and scalar value one.
3. Append one sentinel with zero key and zero value, then $n$ query tokens with keys $(0,-L)$ and zero values.
4. Give query token $i$ the scaled query $u_i=(a_i,1)$. Its prefix contains all database keys, the sentinel and $m=i+1\le n$ query keys.
5. Each database logit is $-L\langle a_i,b_j\rangle$. Write $M=\sum_j e^{-L\langle a_i,b_j\rangle}$. The dense output is $y=M/(M+1+m e^{-L})$.
6. All visible query keys together carry at most $ne^{-L}\le1/8$ unnormalized mass. The sentinel contributes exactly one.
7. Without a witness every overlap is at least one, so $M\le1/8$ and $y\le M/(1+M)\le1/9\le1/8$.
8. With a witness at least one weight is one, so $M\ge1$ and $y\ge M/(M+1+1/8)\ge8/17$.
9. The conservative gap is $8/17-1/8=47/136$. Opposing errors of $\pm0.1$ leave $99/680>0$ between the two ranges. Threshold $\widehat y_i$ at $3/10$.
10. Output YES iff any query crosses the threshold. One pass over $2n+1$ tokens decides OV. Copying the query across the 12 siblings gives the same answer on each head.

The input construction and readout cost $O(nd_0)$ for a fixed number of heads. With logits $q^\top k/16$, take $q=16u$. If for every $\delta>0$ some $c$ makes two-list OV in $d_0=c\log n$ impossible in $O(n^{2-\delta})$, then a uniform truly subquadratic algorithm on these unrestricted prepared inputs cannot achieve even this additive accuracy on every row. A randomized algorithm with joint per-instance success requires the corresponding randomized OV premise. The reduction allows coordinates to grow with $n$ and does not require that a particular trained model generate its inputs. On 1,536 rational replay rows the largest no-witness output was 0.110919 and the smallest witness output was 0.471462.

### How much of a diffuse row can a selector retain?

For normalized weights $p$, purity $P=\sum_jp_j^2$ and a retained set $S$ of size $k$, Cauchy–Schwarz gives $(\sum_{j\in S}p_j)^2\le kP$. Capturing $1-\alpha$ mass requires $k\ge(1-\alpha)^2/P$ for $0\le\alpha\le1$. On the uniform 4,096-token row, $P=1/4096$. Any 64 selected tokens capture exactly $1/64$. Give those tokens value $+1$ and the rest $-1$. Renormalization returns $+1$, dense returns $-31/32$, and the error is **$63/32=1.96875$**. This is a worst-case bounded-value assignment for a given selection. A prefix value sum computes the uniform row exactly.

### N6 · A full-rank matrix with a fast causal product

Assume the **prepared keys in time order** satisfy $k_j=\mu+jb$. Queries and values may vary arbitrarily. Set $X_i=e^{u_i^\top b}>0$. Factoring the weight gives $w_{ij}=e^{u_i^\top\mu}X_i^j$. The positive row shift cancels, leaving
$$
y_i=\frac{\sum_{j=0}^i v_jX_i^j}{\sum_{j=0}^i X_i^j}.
$$
For distinct $u_i^\top b$, the dense unmasked kernel has determinant $(\prod_i e^{u_i^\top\mu})\prod_{i<j}(X_j-X_i)\ne0$. Masking gives a lower triangular matrix with positive diagonal. Positive row normalization also preserves full rank.

For coefficients $v$, define $P_{\ell,m}(X)=\sum_{t=0}^{m-1}v_{\ell+t}X^t$. Split a dyadic interval into halves of length $m$. Recurse on each half. For the $r$th row of the right half, add the common left polynomial to the shifted right-local prefix.
$$
P_{\ell,m+r}(X_i)=P_{\ell,m}(X_i)+X_i^m P_{\ell+m,r}(X_i),\qquad 1\le r\le m .
$$
A single multipoint evaluation supplies the first term for all $m$ right-half queries. The diagonal is the recursion base. Use unit coefficients once for the denominator and the same points for every value column. Padding at the end to a power of two preserves all original prefixes.

With fast multiplication $M(m)=O(m\log m)$, the standard subproduct and remainder trees charge $O(m\log^2 m)$ field operations per cross-half evaluation. For $N=2^k$, the normalized charge satisfies $T_0=0$, $T_{k+1}=2T_k+2^k(k+1)^2$, hence $T_k\le N k^3$. Lean proves the recursive prefix identity and this recurrence bound with an arbitrary constant on the cross charge. Its multipoint operator specifies evaluation at the points. The time bound uses the fast polynomial algorithm to implement that operator. Per head, prefill costs $O((d_v+1)N\log^3 N)$ field operations plus $O(Nd)$ projections and $N$ exponentials. At $N=2^{18}$, $N^2/(N\log_2^3 N)=262144/5832>44.9$. This **normalized asymptotic advantage** uses $N^2$ as the comparator. Constants, actual triangular pair counts, precision and bit complexity matter for latency. [Multipoint evaluation and bit complexity](https://arxiv.org/abs/1304.8069)

| $N$ | Distinct bases / rank | Exact rational prefixes | FP64 invalid normalizers | Max FP64 multipoint output error | Max FP64 Horner error |
|---:|---:|---:|---:|---:|---:|
| 64 | 64 / 64 | 64/64 | 0 | 0.0294 | $1.1\times10^{-14}$ |
| 128 | 128 / 128 | 128/128 | 21 | 141 | $4.3\times10^{-14}$ |

Here $X_i=1+(i+1)/N$, so $X_{\max}=2$. Rational subproduct-tree evaluation agrees with direct prefixes in both numerator and mass. The earlier four-fixture experiment also matched all 384 rational prefixes. Loss of precision in the naive FP64 remainder calculation already corrupts mass signs at $N=128$. Direct Horner is the quadratic reference for this comparison. [OV, purity and lattice proofs](../MLResearch/GQANearLinearBarriersAndLattice.lean)

## 2. Certified secant-monopole and adaptive multipole causal tree (N2-Fast)

### Why a linear-size node changes the FLOP balance

For a nonempty block $B$ of $n$ keys, store the mean key $\mu$, mean value $c$ and enclosures for both spreads. For query $u$ let $x_j=u^\top(k_j-\mu)$, $a=e^{u^\top\mu}$ and choose $\rho\ge\max_{j\in B}|x_j|$. A ball of radius $R$ gives $\rho=\lVert u\rVert R$. A coordinate box with half-widths $r_t$ gives $\rho=\sum_t |u_t|r_t$. Take the tighter valid enclosure. For each value coordinate let $D\ge\max_j|v_j-c|$. Below, $A_B=\sum_j w_jv_j$ and $Z_B=\sum_j w_j$ refer to this block and coordinate.

The tangent $e^x\ge1+x$ and the upper secant $e^x\le\cosh\rho+(x/\rho)\sinh\rho$ on $[-\rho,\rho]$ enclose every weight. The linear terms vanish on summation because $\sum_jx_j=0$. At $\rho=0$ all weights are $a$. This gives the **secant-midpoint mass estimate**
$$
na\le Z_B\le na\cosh\rho,\qquad
\widehat Z_B=na\,\frac{1+\cosh\rho}{2},\qquad
E_{Z,B}=na\,\frac{\cosh\rho-1}{2}.
$$
The error is second order in $\rho$. For the numerator, subtract $a\cosh\rho$ from each weight in $\sum_j w_j(v_j-c)$. The constant vanishes because $\sum_j(v_j-c)=0$, and the remaining weights have magnitude at most $a\sinh\rho$. Thus
$$
|A_B-cZ_B|\le E_{R,B}=naD\sinh\rho .
$$
Value spread can therefore be the limiting, first-order term. At QFN width the rank-zero node costs $O(d+d_v)=O(d)$ to store and evaluate. The earlier moment node needed a key covariance and a key–value cross moment, each $256\times256$. On 4,096 shuffled keys at $10^{-4}$, clustering that earlier tree cut visits from 2,292 to 768 and token scans from 49,152 to zero. Maximum error was $1.6\times10^{-6}$, yet the cold build and queries used **6.87× the FLOPs of dense**. Reusing the clustered index across eight prefixes still used 3.77× dense FLOPs. [Earlier multilevel attention work](https://arxiv.org/abs/2310.11960)

### From a block enclosure to a full causal output word

Start at a disjoint dyadic cover of $[0,i]$. Split an uncertain block into disjoint children, or score its tokens exactly. A frontier $F$ whose union is the visible prefix has *exactly* the dense output $y=(\sum_B A_B)/(\sum_B Z_B)$. The computable estimate and its coordinate certificate are
$$
\widehat y=\frac{\sum_B c_B\widehat Z_B}{\sum_B\widehat Z_B},\qquad
|y-\widehat y|\le
\frac{\sum_{B\in F}\bigl(|c_B-\widehat y|E_{Z,B}+E_{R,B}\bigr)}
     {\sum_{B\in F}Z_{\mathrm{lo},B}}=:\eta .
$$
Use $Z_{\mathrm{lo},B}=n_Ba_B$ for a summary. An exactly scored contribution can use its true mass, its weighted mean as $c_B$, and zero errors. To see the cancellation, subtract $\widehat y Z_B$ from each $A_B$. The sum of $(c_B-\widehat y)\widehat Z_B$ is zero, leaving one mass residual and one centered-value residual per block. A positive lower total and a nonzero estimated total suffice. Refinement can use the largest contributions to the numerator of $\eta$.

For absolute accuracy, accept when $\eta\le\epsilon$ on every requested coordinate. For a BF16 word, take the open round-to-nearest/even cell $(l,h)$ containing $\widehat y$. If $\eta<\min(\widehat y-l,h-\widehat y)$, then $y$ and $\widehat y$ round to the same word. Include arithmetic error in the enclosure before applying this test. A boundary touch requires refinement or a correctly resolved tie. The Lean result applies to any quantizer constant on the stated cell. The measured BF16 target is **direct rounding of mathematical dense attention on the stored inputs**. Parity with a particular GPU reduction, gate or later activation encoding requires an enclosure for that program.

**A sufficient near-linear regime.** Suppose the canonical dyadic blocks have certified $\rho_B\le\rho_*$, $D_B\le D_*$ and a global coordinate range $S$. Positive midpoint masses imply $|c_B-\widehat y|\le S$. If
$$
S(\cosh\rho_*-1)/2+D_*\sinh\rho_*\le\epsilon ,
$$
each starting cover passes. With a balanced time tree, a linear or $O(dN\log N)$ shared build and $O(\log N)$ blocks per prefix give $O(dN\log N)$ prefill per fixed head group. More generally, count **all** visited nodes and scanned or replayed tokens over all heads and rows. Near-linear work follows when this sum and the build work are $O(N\operatorname{polylog}N)$ at fixed width. For BF16 each coordinate's available cell margin replaces the absolute tolerance, with strict containment. The 65,536-token timing measures the build and evaluation of one cold terminal row.

### The geometric crossover, down to adjacent binary64 radii

For an antipodal block with projected offsets $\pm\lVert u\rVert R$ and aligned values $c\pm D$, $\widehat y=c$ and the mass-error term vanishes. The centered numerator attains its bound. Dividing by the Jensen lower mass gives the ideal certificate $D\sinh(\lVert u\rVert R)$. The actual error is $D\tanh(\lVert u\rVert R)$. For $D>0$ and $\lVert u\rVert>0$, monotonicity gives the exact **certificate** crossover
$$
D\sinh(\lVert u\rVert R)\le\epsilon
\quad\Longleftrightarrow\quad
R\le\frac{\operatorname{arsinh}(\epsilon/D)}{\lVert u\rVert}.
$$

| $\lVert u\rVert$ | $R$ at $10^{-3}$ | $R$ at $10^{-4}$ | $R$ at BF16 midpoint distance $1/512$ |
|---:|---:|---:|---:|
| 1 | 0.25328318 | 0.02559720 | 0.48121183 |
| 2 | 0.12664159 | 0.01279860 | 0.24060591 |

Here $c=0.75$, $D=1/256$. At norm one and exact $\epsilon=1/10000$, the analytic threshold lies between the adjacent binary64 numbers **0.02559720462164551** and **0.025597204621645515**. With the CPU implementation's outward padding, rebuilding the actual index at the two adjacent inputs **0.025597095136250355** and **0.02559709513625036** verified acceptance at the first and refinement at the second. The table's BF16 column locates the cell boundary. The strict word test applies on the interior. Timing also depends on build reuse, value spread and fallback work.

### Cold 12-head decode and sampled prefill

The single-threaded AVX2/FMA study used one fused 12-head dense scan as baseline and charged one complete shared build. For $g$ sibling heads the per-group cost is $B+\sum_h Q_h$, or $B/g$ of build per head. The tight fixture used $(\sigma_K,\sigma_V)=(0.0001,0.002)$ and the isotropic fixture $(0.02,0.05)$. Each cell below gives **dense/candidate FLOPs followed by dense/candidate wall time**. Tight-control wall ratios are medians of three complete trials.

| Visible tokens | Geometry | $10^{-3}$ | $10^{-4}$ | Certified BF16 |
|---:|---|---:|---:|---:|
| 16,384 | Isotropic | 0.89× / 0.57× | 0.89× / 0.57× | 0.89× / 0.58× |
| 16,384 | Tight | 7.89× / 1.44× | 7.89× / 1.45× | 1.79× / 0.84× |
| 65,536 | Isotropic | 0.89× / 0.70× | 0.89× / 0.70× | 0.89× / 0.70× |
| 65,536 | Tight | **8.16× / 2.06×** | **8.16× / 2.06×** | **2.43× / 1.16×** |

At 65,536 the dense schedule takes **832,837,668 FLOPs**. At both absolute tolerances each head accepts 32 blocks. Build plus query costs $100{,}876{,}352+1{,}152{,}936=102{,}029{,}288$ FLOPs. BF16 requires key rescans for six heads across eight four-coordinate value tiles. The corresponding total is $100{,}876{,}352+241{,}418{,}672=342{,}295{,}024$ FLOPs. The CPU BF16 trial took **65.687 ms** against **76.187 ms** dense, range **1.153×–1.189×** over three trials. All $12\times256=3{,}072$ coordinates certified, with zero bit differences. The tight control's largest observed coordinate error was $4.78\times10^{-9}$ against the unpruned FP64 calculation, whose stated enclosure was $1.27\times10^{-10}$.

The native prefill study sampled three prefixes at lengths 2,048, 4,096 and 8,192, at width **64**. Across six dispersion pairs, three regimes and three accuracy targets it won **0/162** comparisons. Every sampled head needed all visible keys. There were **0/124,416** BF16 coordinate mismatches and **432/432** visible needle/head/prefix cases explicitly scored at each target. A separate two-directional key control certified $10^{-4}$ for 36/36 head-rows using rank-two dipoles. Sharing its build across three rows gave 2.97× FLOP speedup and 0.36× wall speedup. The measured 65,536-token win depends on keeping both key and value residuals small.

### Dyadic time cover with key clustering inside each interval

Time determines visibility. Key clustering determines which *already visible* tokens can share a tight enclosure. Partition each dyadic time block by a key coordinate, then refine inside the bucket. This preserves the union and disjointness identities even after shuffling chronological order. In the seeded 4,096-token test, three prefixes and 12 heads gave the following totals at $10^{-4}$. Visits include routing the hybrid cover. Scans count individually scored tokens.

| Row fixture | Visits, time tree → hybrid | Scans, time tree → hybrid | Visible planted needles explicitly scored |
|---|---:|---:|---:|
| Shuffled background | 5,868 → 1,416 | 94,872 → 168 | — |
| Same data with one spike | 5,868 → 1,536 | 94,872 → 612 | 24/24 |

The planted token at index 2,117 is invisible to the earliest prefix. It carries over 15% of the visible mass in the 24 tested head-rows that can read it. The hybrid opens the relevant bucket, while tight background buckets can retire as summaries. These counts measure query work. Charging cluster construction remains necessary for a throughput claim.

### Second-order moments and the variance-only needle

Dense moment nodes retain a valid, stronger expansion. With $s_2=\sum_j x_j^2$, $|x_j|\le\rho$ and $|v_j-c|\le D$, the quadratic and linear Taylor remainders give
$$
\begin{aligned}
\left|Z_B-a(n+s_2/2)\right| &\le a e^\rho\,\rho s_2/6,\\
\left|(A_B-cZ_B)-a\sum_jx_j(v_j-c)\right| &\le a e^\rho D s_2/2.
\end{aligned}
$$
The constants **$1/6$ and $1/2$** come from $3!$ and $2!$. Centering removes the linear mass term and preserves the mixed key–value term. The secant scheme removes both matrix contractions by bounding that mixed effect with the value radius.

A small empirical logit variance alone cannot justify this replacement. Give one of $N=262{,}144$ tokens logit $\ln(N-1)$ and value one, all others logit and value zero. Its exact softmax mass is $1/2$. The centroid prediction is $1/N$, so the error is **$131071/262144$**, or **0.499996** to six decimals. Meanwhile the logit variance is $(N-1)\ln^2(N-1)/N^2$, only **0.000594** to six decimals. Lean proves that every valid pair of radii has $\rho>1$ and $D\sinh\rho>0.499$. A radius check detects the needle that a variance gate would merge. [Secant, frontier, rounding and needle proofs](../MLResearch/GQACertifiedSecantMultipole.lean)

## 3. Shared landmarks, sharp partial-RoPE templates, the shared proposal and Random Maclaurin

### N1 · Shared-GQA landmark Nyström with signed heavy corrections

On prepared vectors use $\kappa(x,t)=\exp(x^\top t)$ with $x=q/4$, $t=k/4$. Then $\kappa$ is the unnormalized weight at scale $1/16$. Choose landmarks $L$ per KV owner, with Gram matrix $G=\kappa(L,L)$. Projection onto the landmark span in the reproducing kernel Hilbert space (RKHS) gives
$$
\widetilde w(x,t)=\kappa(x,L)G^\dagger\kappa(L,t),\qquad
P(t)^2=\kappa(t,t)-\kappa(t,L)G^\dagger\kappa(L,t).
$$
The kernel residual is the inner product of the two orthogonal projection residuals. Thus $|w-\widetilde w|\le P(x)P(t)$. Precompute the key-feature sums weighted by $[1,v_j]$ over each prefix. For each head evaluate that prefix summary and add $\sum_{j\in H}(w_j-\widetilde w_j)[1,v_j]$ on its heavy set $H$. This subtraction replaces the approximate heavy contribution exactly once. Landmarks and prefix state can be shared by 12 heads. Heavy discovery, scoring and any factorization or basis rebuild enter the work budget. Fixed ranks and polylogarithmic heavy search and correction per row suffice for near-linear prefill if the certificates pass.

Let $\widehat Z,\widehat A$ be the resulting hybrid sums. If $|v_j|\le V_*$ and
$$
E=P(x)\left(\sum_{j\le i}P(t_j)-\sum_{j\in H}P(t_j)\right)<\widehat Z,
$$
then $Z\ge\widehat Z-E>0$ and for $\widehat y=\widehat A/\widehat Z$,
$$
|y-\widehat y|\le\frac{(V_*+|\widehat y|)E}{\widehat Z-E}.
$$
The tail sum uses a prefix lookup and subtraction of the heavy set. Signed Nyström weights are allowed. Lean proves the correction identity and this normalization inequality under the pointwise residual hypothesis. Computing a safe finite-precision $P$ also requires enclosing the Gram solve and subtraction in $P^2$. Sparse-plus-low-rank attention and heavy-plus-sampled-tail methods have earlier algorithmic precedents. [Scatterbrain](https://arxiv.org/abs/2110.15343) · [HyperAttention](https://arxiv.org/abs/2310.05869)

| Test | Dense | Top-64 | Pure landmark | Corrected landmark |
|---|---:|---:|---:|---:|
| $N=262{,}144$, one key of weight $N-1$ and value $+1$, all others weight one and value $-1$ | 0.0 | $262080/262206\approx0.99952$ | $-262142/262144\approx-0.99999$ | **0.0** |
| One exact heavy of weight $3m$ and value zero, $m$ tails each of weights 1 and 2 with values $-1,+1$ | $1/6$ | — | Equal predicted tail weights | **0** |

In the first row, one zero landmark predicts one everywhere. One exact correction restores the spike and leaves zero tail residual. In the second, the tail logit spread is only $\ln2$. Giving both populations the same predicted weight makes their value contributions cancel. At $m=1{,}024$ and predicted weight one, the absolute weight residual is 1,024 and the ratio certificate is $1/4$, covering the actual $1/6$ error. A common prediction $3/2$ gives the same error and certificate $1/5$.

The earlier $d=256$, intrinsic-dimension-16 fixture gives a different outcome at ranked budgets. Rank 32 plus 32 corrections reached maximum error **0.0248**, against **0.0723** for top-64, **0.952** for pure Nyström and **0.947** for Performer at the reported comparison budgets. Dense fit within 30% of the hybrid's budget. Across both tested fixtures, **0/24** rank-32 tail bounds were finite. A large query norm enters $\kappa(x,x)=e^{\lVert x\rVert^2}$ even when all cross-logits are moderate. The resulting $P(x)\sum_{\rm tail}P(t_j)$ can exceed $\widehat Z$. Small observed output error then carries no certificate from this bound.

### N3 · The sharp $D\tanh(\gamma/2)$ partial-RoPE template bound

Let $z,z'$ be full visible logit rows, $\max_j|z'_j-z_j|\le\gamma$, and let one value coordinate lie in $[a,a+D]$. Here $D$ is the **range**, whereas the monopole's $D$ is a radius about a mean. Positive weights may tilt by factors in $[e^{-\gamma},e^\gamma]$. For any split of the weighted row, the odds can increase by at most $e^{2\gamma}$. Maximizing the resulting probability change over the initial odds gives $(e^\gamma-1)/(e^\gamma+1)$. Applying the same calculation to the fractional split $(v_j-a)/D$ and its complement gives
$$
|y(z')-y(z)|\le D\tanh(\gamma/2).
$$
Constant values give zero error directly. The two rows $(-\gamma/2,\gamma/2)$ and $(\gamma/2,-\gamma/2)$ with values $(D,0)$ attain equality. The replay has **zero rational slack** for four odds ratios, checks 128 perturbed rows and 32 rotary pairs, and attains the bound with both the 64- and 192-channel parts perturbed.

For orthogonal rotations $R_i,R_j$, the exact rotary dot uses the relative rotation $R_i^\top R_j$. Expand the difference between the actual and template dots into one query residual and one key residual. Norm preservation and Cauchy–Schwarz give
$$
\gamma_R=\frac{\lVert q_R-\bar q_R\rVert\,\lVert k_R\rVert
                   +\lVert\bar q_R\rVert\,\lVert k_R-\bar k_R\rVert}{16}.
$$
Use a bound uniform over the visible keys and add the certified NoPE log-error $\gamma_N$ for $\gamma=\gamma_R+\gamma_N$. The Lean orthogonal-matrix lemma preserves a common rotation. Applying the dot-product estimate to the relatively rotated keys gives the two-position formula. A fixed query/key template pair has an exponentiated kernel of lag $i-j$. With $A,B$ templates and certified NoPE separated rank $r_N$, masked template streams can use $ABr_N(d_v+1)$ zero-padded causal convolutions, each $O(N\log N)$. Actual content varies, so the template counts, residuals and ranks determine applicability. The number of NoPE channels fixes the input width. The required NoPE rank still depends on the observed keys and queries. [Alman and Song, Fast RoPE Attention](https://arxiv.org/abs/2505.11892)

### N4 · One optimal proposal for 12 heads and an exact softmax sampling law

For normalized tail weights $p_{hj}$ and a positive proposal $\pi$ on their support, the mass estimator's relative variance with $S$ independent draws is $(C_h-1)/S$, where $C_h=\sum_jp_{hj}^2/\pi_j$. The ratio of sampled numerator to sampled mass is generally biased. For the **sum** of the headwise collision factors set $b_j=\sqrt{\sum_h p_{hj}^2}$. Cauchy–Schwarz gives
$$
\sum_h C_h=\sum_j b_j^2/\pi_j\ \ge\ (\sum_j b_j)^2,\qquad
\pi_j^*=\frac{b_j}{\sum_t b_t}.
$$
Equality holds at $\pi^*$. Exact $p$ can be expensive to obtain. If block summaries enclose $w_{hj}\le U_{hj}$ and $0<L_h\le Z_h$, replace $p_{hj}$ by $U_{hj}/L_h$. The same minimizer formula optimizes the resulting upper bound. With constant envelopes per block, sample a block by its aggregate mass and a token uniformly inside it. Individual heads can prefer different proposals. On 12 heads and 48 tokens, summed factors were **32.2347 uniform**, **25.2000 using any one head**, and **20.2500 shared optimum**. The earlier, different fixture gave 31.24 to 18.13. [Weighted quadratic covering objective](https://github.com/dbsanfte/ShorResearch/blob/0baff33a1afad5be21257c88a5c51de71c99c2cc/ShorResearch/PrescribedSosAndAdaptiveReadoutBarriers.lean#L156)

For an **unbiased dense output**, use a whole-row envelope $U_j\ge w_j>0$. Propose $j$ with probability $U_j/\sum_t U_t$ and accept with probability $w_j/U_j$. Acceptance has probability $Z/\sum_t U_t$. Conditional on acceptance, token $j$ has probability exactly $w_j/Z$, so its value has expectation exactly $y$. The mean waiting time is $\sum_t U_t/Z$. This rejection rule uses the proposal proportional to its envelope. The collision-optimal shared proposal above solves a separate objective.

Statistical precision remains expensive even with perfect acceptance. On a uniform row of balanced $\pm1$ values, the sample mean of $S$ independent draws has exactly $\mathrm{MSE}=1/S$. Hence RMS $\le10^{-4}$ iff **$S\ge10^8$**. The replay's maximum error over 12 heads fell from 0.18750 at 128 accepted draws to 0.01814 at 16,384. These are errors of sample means with zero bias, measured on one seed. A diffuse row may instead admit an exact value summary. [BalanceKV's discrepancy-based streaming approach](https://papers.neurips.cc/paper_files/paper/2025/hash/1de510838faddd72f79a7a0e9c564f0c-Abstract-Conference.html)

### N5 · Scalar Chebyshev accuracy and Random-Maclaurin variance

At width $W=8$, degree $p=13$, a scalar Chebyshev approximation to $\exp(z)$ on $[-8,0]$ gives a **$2.4\times10^{-5}$ maximum relative error on the replay grid**. Evaluating that polynomial on known scalars and aggregating it through random tensor features are different computations. Even at true logit zero, the latter can be ill-conditioned.

Take $x=Le_1$, keys $\pm Le_2$ and corresponding values $\pm1$. Dense returns zero. For a degree-$p$ Random-Maclaurin sample, multiply $(\sigma_r^\top x)(\sigma_r^\top k)$ over $p$ independent Rademacher vectors. Each factor is a signed $L^2$. At $p>0$ the product has mean zero and squared magnitude **$L^{4p}$ for every sign realization**. With coefficient $c_p$ and $S$ samples the variance contribution is $c_p^2L^{4p}/S$. Scaling $L$ from 1 to 2 at $p=13$ multiplies that contribution by **$2^{52}$**. Opposite keys share the feature signs with degree-dependent parity, so the denominator itself can cross zero.

At **128 features per degree** over 100 seeds, the median absolute output error was 0.0566 at $L=1$ and **0.6504** at $L=2$. The number of nonpositive denominators rose from **0 to 18**. These observations concern this sketch and width. The Lean theorem establishes the pointwise second moment, while independent fair signs turn it into a variance. Other polynomial sketches require their own variance analysis. [PolySketchFormer](https://proceedings.mlr.press/v235/kacham24a.html) · [Landmark, template, proposal and sketch proofs](../MLResearch/GQALandmarkNystromAndSharedProposal.lean)

## 4. Honest refutation and boundary log

Entries 3a and 3b record the two N2 cost claims separately. The first charges dense moments, the second charges dense fallback.

| ID | Claim tested | Witness or measurement | Boundary that survives |
|---|---|---|---|
| 1 | The ETH refutations give a universal truly subquadratic full-attention algorithm | A $2n+1$-token ordinary causal pass at $\pm0.1$ decides two-list OV. | Any universal speedup in this dimension/entry regime transfers to OV. Ruling it out requires the independent OV hypothesis. |
| 2 | Logit variance alone licenses monopole acceptance | Variance 0.000594, needle mass $1/2$, centroid error 0.499996. | Enclose extremal logits and centered values, or score the outlier. |
| 3a | Dense $d\times d$ moment nodes pay at 4,096 | Cold clustered run used 6.87× dense FLOPs despite zero remaining token scans. | Build and matrix contractions can dominate a short frontier. |
| 3b | The linear-size monopole accelerates wide isotropic clusters | 65,536 tokens, all 12 heads fell back, 0.89× FLOP and 0.70× wall speed. | Fallback preserves the answer and still pays preprocessing. Tight cold decode reached 2.06× wall speed at absolute tolerance. |
| 4 | N1's raw exponential RKHS certificate stays informative on large-norm queries | Rank 32 gave 0/24 finite tail bounds. Even a $\ln2$ tail spread can hide a $1/6$ error. | Require a sound residual and positive $\widehat Z-E$ for each head. |
| 5 | Optimizing N4 collisions gives high-precision flat-row readout cheaply | $C=1$ and perfect acceptance coexist with balanced-value MSE $1/S$. | The independent sample mean requires $10^8$ accepted draws for RMS $10^{-4}$. |
| 6 | A width-128 Random-Maclaurin sketch inherits the scalar degree-13 accuracy | Orthogonal keys at $L=2$, median error 0.6504, 18/100 nonpositive normalizers. | Certifying the scalar approximation leaves feature variance and denominator positivity to control. |
| 7 | N6's exact multipoint proof ensures accurate naive FP64 outputs at $X_{\max}=2$ | At 128 prefixes there were 21 invalid normalizers and max error 141. Horner stayed within $4.3\times10^{-14}$. | Exact field complexity and stable finite-precision complexity require separate bounds. |

## 5. Complete one-to-one Lean 4 theorem traceability matrix

Each row links to the declaration of one public `theorem`. Counts are **31 + 14 + 11 = 56**. The result column records the proved statement or implication. Timings and sampled errors belong to the experiments.

### `GQANearLinearBarriersAndLattice` · 31 theorems

| Public theorem | Category | Result |
|---|---|---|
| [`causal_ov_database_logit`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L62) | Accuracy / Soundness | The ordinary real dot product equals $-L$ times Boolean overlap on every database key. |
| [`causal_ov_dense_softmax`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L75) | Accuracy / Soundness | Summing exponentials and values over the visible database, sentinel and queries gives the stated normalized row. |
| [`causal_ov_log_scale`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L89) | Accuracy / Soundness | $L\ge\ln(8n)$ bounds a query-token weight by $1/(8n)$. |
| [`causal_ov_query_mass_le`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L106) | Accuracy / Soundness | At most $n$ visible query tokens contribute at most $1/8$ total mass. |
| [`causal_ov_no_witness_mass_le`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L116) | Counterexample / Barrier | Positive Boolean overlap everywhere bounds the entire database mass by $1/8$. |
| [`causal_ov_no_witness_le_ninth`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L134) | Counterexample / Barrier | Including the sentinel sharpens the no-witness output upper bound to $1/9$. |
| [`causal_ov_no_witness_le`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L142) | Counterexample / Barrier | The no-witness row also satisfies the conservative $1/8$ threshold. |
| [`causal_ov_witness_mass_ge`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L148) | Counterexample / Barrier | A single orthogonal database key forces database mass at least one. |
| [`causal_ov_witness_ge`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L155) | Counterexample / Barrier | A witness forces the normalized row output to at least $8/17$. |
| [`causal_ov_gap_constants`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L162) | Counterexample / Barrier | The conservative gap is $47/136$, leaving $99/680$ after opposite tenth-errors. |
| [`causal_ov_gap_decides`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L168) | Counterexample / Barrier | A $3/10$ cutoff decides either alternative for every tenth-accurate row. |
| [`causal_ov_batch_decides`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L182) | Counterexample / Barrier | Taking the disjunction over all query rows decides existence of a pair across the two lists. |
| [`causal_ov_gqa_replication`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L194) | Counterexample / Barrier | Any replicated query head over the shared KV group inherits both threshold decisions. |
| [`purity_captured_mass_le`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L212) | Counterexample / Barrier | Squared captured mass is at most subset cardinality times ambient purity. |
| [`purity_captured_mass_le_sqrt`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L222) | Counterexample / Barrier | Taking a square root bounds captured mass on every subset. |
| [`sparse_capture_card_lower`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L227) | Counterexample / Barrier | Capturing mass at least $1-\alpha$ requires cardinality at least $(1-\alpha)^2/P$. |
| [`diffuse_top64_failure`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L235) | Counterexample / Barrier | Every 64-element choice on the uniform 4,096-token row admits unit-bounded values with error $63/32$. |
| [`affine_exp_factor`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L296) | Accuracy / Soundness | An affine-lattice exponential weight factors into one row shift and a geometric power. |
| [`affine_den_pos`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L305) | Accuracy / Soundness | The true causal denominator is positive for every row. |
| [`affine_shift_cancels`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L309) | Accuracy / Soundness | Normalization cancels the shift and yields a ratio of two prefix polynomials. |
| [`blockPoly_split`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L323) | Accuracy / Soundness | A block polynomial splits into left and shifted-right polynomials. |
| [`blockPolynomial_eval`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L333) | Accuracy / Soundness | Evaluating the shared coefficient polynomial recovers the scalar block sum. |
| [`blockPolynomial_degree_lt`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L338) | Accuracy / Soundness | A nonempty coefficient block of length $m$ has natural degree below $m$. |
| [`dyadic_causal_eval_exact`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L371) | Accuracy / Soundness | The dyadic recursion computes each local prefix at its own query base, at every offset. |
| [`dyadic_full_causal_softmax_exact`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L391) | Accuracy / Soundness | Dyadic evaluations of value and unit coefficients give the exact dense causal softmax ratio. |
| [`vandermonde_2x2_det_ne_zero`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L399) | Effectiveness / Dominance | Distinct bases give a nonsingular two-by-two Vandermonde kernel. |
| [`affine_kernel_det_ne_zero`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L405) | Effectiveness / Dominance | Distinct projected queries make the entire unmasked, shifted exponential kernel nonsingular. |
| [`dyadic_cross_work_le`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L427) | Effectiveness / Dominance | The normalized cross-half work recurrence is at most $2^k k^3$. |
| [`dyadic_cross_work_scaled`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L439) | Effectiveness / Dominance | A constant-factor bound on each cross charge scales the recurrence and its closed upper bound. |
| [`dyadic_cross_work_lt_quadratic`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L454) | Effectiveness / Dominance | For $k\ge10$, both the recurrence and its cubic-log bound are strictly below $N^2$. |
| [`dyadic_work_examples`](../MLResearch/GQANearLinearBarriersAndLattice.lean#L473) | Effectiveness / Dominance | The normalized bound beats $1024^2$ at $k=10$ and yields a ratio strictly between 44.9 and 45 at $k=18$. |

### `GQACertifiedSecantMultipole` · 14 theorems

| Public theorem | Category | Result |
|---|---|---|
| [`exp_secant_le`](../MLResearch/GQACertifiedSecantMultipole.lean#L41) | Accuracy / Soundness | The endpoint secant upper-bounds the exponential on a symmetric interval of positive radius. |
| [`monopole_mass_sandwich`](../MLResearch/GQACertifiedSecantMultipole.lean#L50) | Accuracy / Soundness | Centered logits confine true block mass to $[na,na\cosh\rho]$. |
| [`monopole_midpoint_mass_error`](../MLResearch/GQACertifiedSecantMultipole.lean#L80) | Accuracy / Soundness | The midpoint has absolute mass error at most $na(\cosh\rho-1)/2$. |
| [`monopole_centered_value_error`](../MLResearch/GQACertifiedSecantMultipole.lean#L93) | Accuracy / Soundness | Centered values and bounded weights give a residual at most $naD\sinh\rho$. |
| [`disjoint_frontier_output_eq`](../MLResearch/GQACertifiedSecantMultipole.lean#L124) | Accuracy / Soundness | A disjoint frontier covering the prefix has exactly the dense token-level quotient. |
| [`adaptive_frontier_output_bound`](../MLResearch/GQACertifiedSecantMultipole.lean#L136) | Accuracy / Soundness | Mass and centered-value residuals bound the complete normalized coordinate on any admissible frontier. |
| [`adaptive_frontier_rounding_cell_exact`](../MLResearch/GQACertifiedSecantMultipole.lean#L166) | Accuracy / Soundness | An error interval strictly inside a constant quantization cell preserves the exact quantized output. |
| [`sinhR_arsinhR`](../MLResearch/GQACertifiedSecantMultipole.lean#L182) | Accuracy / Soundness | The logarithmic inverse hyperbolic sine is a right inverse of hyperbolic sine. |
| [`sinhR_strictMono`](../MLResearch/GQACertifiedSecantMultipole.lean#L196) | Accuracy / Soundness | Hyperbolic sine is strictly increasing on the real line. |
| [`monopole_crossover_iff`](../MLResearch/GQACertifiedSecantMultipole.lean#L202) | Effectiveness / Dominance | The ideal centered-value acceptance test is equivalent to the closed-form key-radius cutoff. |
| [`gqa_tree_amortized_work`](../MLResearch/GQACertifiedSecantMultipole.lean#L226) | Effectiveness / Dominance | One shared build amortizes over positive head count and gives the tight-control cold FLOP comparisons. |
| [`exp_taylor2_remainder`](../MLResearch/GQACertifiedSecantMultipole.lean#L276) | Accuracy / Soundness | Cubic and quadratic remainder bounds for the exponential carry the factorial constants $1/6$ and $1/2$. |
| [`second_order_moment_bounds`](../MLResearch/GQACertifiedSecantMultipole.lean#L288) | Accuracy / Soundness | Summing the Taylor remainders bounds both the mass estimate and the centered mixed-moment estimate. |
| [`variance_only_needle_refutation`](../MLResearch/GQACertifiedSecantMultipole.lean#L338) | Counterexample / Barrier | An explicit 262K needle has tiny variance, large centroid error and a radius certificate that rejects it. |

### `GQALandmarkNystromAndSharedProposal` · 11 theorems

| Public theorem | Category | Result |
|---|---|---|
| [`nystrom_heavy_correction_sum`](../MLResearch/GQALandmarkNystromAndSharedProposal.lean#L41) | Accuracy / Soundness | The implemented hybrid sum equals the full landmark sum plus signed corrections on the heavy set. |
| [`nystrom_heavy_output_bound`](../MLResearch/GQALandmarkNystromAndSharedProposal.lean#L55) | Accuracy / Soundness | A pointwise tail residual and $\widehat Z>E$ bound normalized output error for signed approximations. |
| [`nystrom_heavy_beats_both_baselines`](../MLResearch/GQALandmarkNystromAndSharedProposal.lean#L113) | Effectiveness / Dominance | At 262K a single heavy correction agrees with dense while top-64 and rank-one landmarks approach opposite extremes. |
| [`nystrom_narrow_tail_counterexample`](../MLResearch/GQALandmarkNystromAndSharedProposal.lean#L139) | Counterexample / Barrier | Correcting the heavy token on a $\ln2$-spread tail still permits exactly $1/6$ error. |
| [`softmax_log_perturbation_tanh`](../MLResearch/GQALandmarkNystromAndSharedProposal.lean#L234) | Accuracy / Soundness | A uniform logit perturbation bounds a softmax mean shift by value range times $\tanh(\gamma/2)$. |
| [`softmax_log_perturbation_tanh_attained`](../MLResearch/GQALandmarkNystromAndSharedProposal.lean#L270) | Effectiveness / Dominance | Two exchanged logits with endpoint values attain the perturbation bound exactly. |
| [`rope_template_error_le`](../MLResearch/GQALandmarkNystromAndSharedProposal.lean#L296) | Accuracy / Soundness | Orthogonal rotation preserves dot products and the two template residuals give a Euclidean norm bound. |
| [`shared_gqa_proposal_optimal`](../MLResearch/GQALandmarkNystromAndSharedProposal.lean#L330) | Effectiveness / Dominance | Normalized column lengths minimize the summed quadratic head objective over positive proposals. |
| [`rejection_softmax_exact_unbiased`](../MLResearch/GQALandmarkNystromAndSharedProposal.lean#L363) | Accuracy / Soundness | Envelope rejection yields the exact conditional softmax law, its mean and reciprocal acceptance rate. |
| [`flat_row_balanced_sample_variance`](../MLResearch/GQALandmarkNystromAndSharedProposal.lean#L415) | Counterexample / Barrier | Enumerating independent balanced flat-row draws gives MSE $1/S$ and the exact RMS sample threshold. |
| [`random_maclaurin_variance_explosion`](../MLResearch/GQALandmarkNystromAndSharedProposal.lean#L450) | Counterexample / Barrier | Orthogonal scaled axes give squared feature magnitude $L^{4p}$ for every sign array, including $2^{52}$ at the tested scale. |

## 6. Empirical verification and reproduction

From the repository root, run the deterministic standard-library harness with assertions enabled. It constructs causal OV rows, compares rational lattice prefixes with direct sums, encloses synthetic softmax coordinates and checks the N1–N5 witnesses. [Experiment harness](../qfn_nearlinear_gqa_experiments.py)

```sh
python3 qfn_nearlinear_gqa_experiments.py
```

**Evidence behind the two decode tables.** The harness folds identical tokens by multiplicity, uses outward exponential enclosures on its integer grid, and checks whole BF16 coordinates for its 4,096- and 16,384-token cases. Its 65,536-token lines replay the **expanded scalar FLOP schedule** of the independent AVX2/FMA benchmark. The CPU milliseconds, 65,536-token word comparisons and padded-radius bisection in section 2 come from that benchmark (`nearlinear_r2b_monopole_lab.py`). The earlier dense-moment and landmark budget comparisons come from the separate numerical study (`nearlinear_gqa_lab.py`). The command above reproduces the following stdout, including the two distinct BF16 accounting regimes. [Decode checks](../qfn_nearlinear_gqa_experiments.py#L530) · [65,536-token accounting replay](../qfn_nearlinear_gqa_experiments.py#L593)

### Verified stdout

```text
GQANearLinearBarriersAndLattice
OV   no/witness rows 970/566   max no 0.110919   min yes 0.471462   limits 1/8, 8/17   gap 47/136   gap after +/-0.1 99/680
ShorResearch purity barrier, N=4096
row            purity     k90 lower   k90 actual   top64 mass   abs error
sharp        0.390659            3         3004     0.630769     0.73846
medium       0.019781           41         3620     0.153231     1.69354
diffuse      0.000244         3318         3687     0.015625     1.96875
N6     N   rank   Xmax  zero-error prefixes   FP64 bad Z   multipoint error   Horner error
N6    64     64      2           64/64             0             0.0294        1.1e-14
N6   128    128      2          128/128           21                141        4.3e-14

GQACertifiedSecantMultipole
Secant mass, midpoint and centered-value bounds passed exactly on 100 blocks.
Antipodal Rcrit     eps=1e-3     eps=1e-4     BF16 (1/512)
norm  1          0.25328318     0.02559720     0.48121183
norm  2          0.12664159     0.01279860     0.24060591
Cold expanded FLOPs, 12 heads, d=256, ratio = dense / (build + query)
geometry        N  target       dense      build       query  ratio replay   max diff  bit diffs/certified coords
tight        4096   0.001    52058148    6320192     1152936   6.97      0    1.6e-07           -
tight        4096  0.0001    52058148    6320192     1152936   6.97      0    1.6e-07           -
tight        4096    BF16    52058148    6320192    13184687   2.67      5    1.6e-07      0/3072
tight       16384   0.001   208214052   25231424     1152936   7.89      0    1.6e-07           -
tight       16384  0.0001   208214052   25231424     1152936   7.89      0    1.6e-07           -
tight       16384    BF16   208214052   25231424    49249967   2.80      5    1.6e-07      0/3072
isotropic   16384   0.001   208214052   25231424   209363894   0.89     12          0           -
isotropic   16384  0.0001   208214052   25231424   209363894   0.89     12          0           -
isotropic   16384    BF16   208214052   25231424   209376182   0.89     12          0      0/3072
QFN 65536 accounting replay, 32 blocks/head, BF16 rescans 6 heads over 8 value tiles
   0.001   832837668 / (100876352 + 1152936) = 832837668 / 102029288 = 8.1627x
  0.0001   832837668 / (100876352 + 1152936) = 832837668 / 102029288 = 8.1627x
    BF16   832837668 / (100876352 + 241418672) = 832837668 / 342295024 = 2.4331x
Shuffled causal prefixes       visits time/cluster     scans time/cluster   needle hits/visible
background                   5868/1416            94872/168                    -
with needle                  5868/1536            94872/612                24/24
Variance-only needle N=262144   variance 0.000594   mass 1/2   centroid error 0.499996

GQALandmarkNystromAndSharedProposal
N1          tokens      dense       top64       rank1   corrected
separation  262144        0.0     0.99952    -0.99999         0.0
N1 narrow tail, weight ratio 2   dense 1/6   corrected 0   L1 residual 1024   certificate 1/4
N3   128 perturbed rows   32 rotary template pairs   two-point rational slack 0
N4 summed collision factors       uniform   any single head   shared optimum
   12 heads, 48 tokens            32.2347           25.2000          20.2500
   Rejection mean, max error 0.18750 at 128 draws, 0.01814 at 16384. Balanced flat-row MSE = 1/S.
N5   W=8   p=13   S=128/degree   scalar grid max relative error 2.4e-05
 L    median abs error    nonpositive Z / 100    degree-13 variance
 1              0.0566                 0/100               1.19e-25
 2              0.6504                18/100               5.36e-10
     Degree-13 variance multiplier 2^52

All verification checks passed.
```

### Paranoid Lean verification

All three sources passed Lean 4.34.1 at trust level zero with warnings treated as errors, implicit variable creation disabled and kernel type checking enabled. Printing the axioms of all 56 public declarations gave a combined set of `propext`, `Classical.choice` and `Quot.sound`. The audit used the pinned compiler and the existing project dependencies. The following Bash commands reproduce the source and axiom checks from the repository root with those dependencies built. Appending the queries to the source lets Lean check the new declarations directly. [Pinned toolchain](../lean-toolchain) · [Mathlib revision and project options](../lakefile.toml)

```bash
set -euo pipefail
for module in GQANearLinearBarriersAndLattice GQACertifiedSecantMultipole GQALandmarkNystromAndSharedProposal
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

For a fresh dependency cache the first two commands below prepare Mathlib and the common module. The remaining commands invoke the repository-wide build, lint, axiom and umbrella gates. At audit time the umbrella omitted the three Batch 6 imports. The successful direct checks above cover the three source modules independently of repository-wide import coverage. [Umbrella module](../MLResearch.lean) · [Repository audit](../scripts/Audit.lean) · [CI workflow](../.github/workflows/lean.yml)

```bash
set -euo pipefail
find MLResearch.lean MLResearch -name '*.lean' -exec awk '/^import Mathlib/ {print $2}' {} + \
  | sort -u | xargs -r lake exe cache get
lake build --wfail MLResearch.Common
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true MLResearch.lean
```
