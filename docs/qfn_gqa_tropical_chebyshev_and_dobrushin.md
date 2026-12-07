# Tropical screening, Chebyshev prefix states and Dobrushin bounds for Qwen3.8-Flash-Next

## Overview and unit of work

**Twelve query heads can share a KV read, a polynomial state, or a content-attention result. Each form of reuse has a different test.** Track 38 counts overlap between head-specific heavy sets. Track 39 requires a shared key basis and positive approximate weights. Track 40 permits a representative content query when the centered logit error and each head’s sink mass meet the output budget. [Union of reads](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L255) · [Certified prefix](../MLResearch/GQAChebyshevRankAndDFT.lean#L812) · [Sibling certificate](../MLResearch/GQADobrushinSinkAndQJL.lean#L252)

Batch 15 studies QFN’s **12:1 grouped-query attention (GQA)**. There are 24 query heads and two KV groups. Owner $g=\lfloor h/12\rfloor$ supplies the keys and values for 12 siblings. The Q/K width is $d=256$, of which 64 coordinates use RoPE and 192 use NoPE. The value width is $d_v=256$. For query position $i$, the visible prefix includes token $i$. With prepared query $u_{ih}=q_{ih}/16$, score $s_{ihj}=u_{ih}^{\mathsf T}k_{jg}$, and one coordinate of $v_{jg}$, the full-prefix reference before the output gate is

$$
y_{ih}=\frac{\sum_{j=0}^{i}e^{s_{ihj}}v_{jg}}{\sum_{j=0}^{i}e^{s_{ihj}}}.
$$

$N$ counts context tokens, $D$ is the range of the value coordinate under comparison, and one **head-row** is one query head evaluated on one visible prefix. A complete prefill has $N(N+1)/2$ visible pairs per head. The experiments below measure output errors on deterministic fixtures. Read counts, state sizes and work crossovers use the explicit baselines beside them. [QFN operator](qfn_nearlinear_full_gqa.md#operator-and-unit-of-work) · [Replay](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L686)

## 1. Advances Over Official Reference Kernels (Training-Free)

### Executive scorecard

The reference operator is dense causal scaled dot-product attention with GQA enabled and dropout zero. PyTorch’s reference formulation repeats the KV group along the head axis, applies the causal mask, normalizes each head and contracts with V. This specifies the comparison output. The reuse factors below count logical work against independently evaluated heads. Fused kernels can already share physical reads. [PyTorch SDPA reference](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html)

| Track | Reference work | Training-free change and result |
|---|---|---|
| 38 · Tropical split | Exponentiate every visible main score and sum its value contribution. | Keep each head’s heavy weights exact. A degree-4 lower proxy gave **0.044733** maximum output error at each of four lengths. Heavy-only omission reached **1.249955**. [Row calculation](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L73) · [Length sweep](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L150) |
| 38 · Shared reads | Fetch one KV record per heavy head–key incidence. | Fetch each distinct union key once per owner. Incidences per union key were **12×** for identical and flat sets, **24/13×** for mixed sets and **1×** for disjoint sets. [Reuse criterion](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L261) · [Read counts](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L120) |
| 39 · Shared features | Form every visible query–key weight, or maintain the same polynomial KV state for each sibling. | One causal state serves 12 readouts, saving **12×** in state words and updates against duplicate states. At $B=4,p=16$, maximum output error was **4.767e-10** against dense exponentials, versus **1.344e-6** for same-degree Taylor. [State cost](../MLResearch/GQAChebyshevRankAndDFT.lean#L345) · [Circle sweep](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L364) |
| 40 · Shared content query | Evaluate a separate content softmax for each head. | Preserve each head’s sink mass and sink value. One representative served all 12 siblings with maximum error **0.021806** under a **0.072550** certificate. [Group bound](../MLResearch/GQADobrushinSinkAndQJL.lean#L252) · [Twelve-query replay](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L526) |
| 40 · Shared sign screen | Read each full key to compute the main logits. | A coarse key, a residual norm bound and one sign bit per key ruled out **4/9** keys for all 12 heads. The largest certified output error was **32/1041**. [Group mass budget](../MLResearch/GQADobrushinSinkAndQJL.lean#L308) · [One-bit replay](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L641) |

### 38 · A sharp heavy/tail sandwich

Fix a head and write $m_i=\max_{j\le i}s_{ij}$, $x_j=s_{ij}-m_i$, $w_j=e^{x_j}$. For $\tau\ge0$, keep $H=\{j:s_{ij}\ge m_i-\tau\}$, including ties, and put the remaining keys in $T$. Write $a=\sum_H w_j$, $b=\sum_T w_j$ and $Z=a+b$. A maximizing key contributes one, each other heavy key contributes at least $e^{-\tau}$ and each tail key contributes less. Hence $a\ge 1+(|H|-1)e^{-\tau}$ and **$a\le Z\le a+|T|e^{-\tau}$**. [Partition](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L72) · [Anchor](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L77) · [Denominator sandwich](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L94)

Writing $y_H,y_T$ for the two conditional means gives $y-y_H=(b/Z)(y_T-y_H)$, with zero contribution from an empty tail. For values in $[\ell,\ell+D]$, the output lies between $y_H+(b/Z)(\ell-y_H)$ and $y_H+(b/Z)(\ell+D-y_H)$. Its worst error over admissible values is exactly

$$
\sup_v |y-y_H|=D\,\frac bZ\le D\,\frac{|T|e^{-\tau}}{a+|T|e^{-\tau}}.
$$

Assign $\ell$ to every heavy key and $\ell+D$ to every tail key to attain equality on the left. At tolerance $0<\varepsilon<D$, omission is safe for every such value assignment exactly when $b\le\varepsilon a/(D-\varepsilon)$. A certified tail cap can replace $b$ in this test. [Mixture identity](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L102) · [Drop budget](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L111) · [Exact endpoint witness](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L73)

For a tail in $[-W,-\tau)$, put $L=W-\tau$ and keep the heavy weights exact. The shifted Taylor lower proxy and its relative deficit are

$$
P_p(x)=e^{-W}\sum_{k=0}^{p}\frac{(x+W)^k}{k!},\qquad
\rho_p(L)=1-e^{-L}\sum_{k=0}^{p}\frac{L^k}{k!}.
$$

The retained fraction $e^{-z}\sum_{k=0}^p z^k/k!$ decreases on $z\ge0$. Thus $0\le w_j-P_p(x_j)\le\rho_p(L)w_j$ on the tail. Subtract the proxy mean $\widehat y$ from each value in the residual numerator. The heavy terms cancel, giving $|y-\widehat y|\le D\sum_T(w_j-P_p(x_j))/Z\le D\rho_p(L)b/Z$. At $p=0$ the tail needs only its count and its unweighted value sum. [Shifted lower bound](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L182) · [Residual identity and bound](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L120) · [Constant proxy](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L205)

The replay uses $W=6\log 2$, $\tau=\log 2$ and dyadic exact weights. At **each** $N\in\{1024,4096,65536,262144\}$ it checks four causal prefixes, two owners, four support patterns and 12 siblings, or **384 head-rows per length**. Maximum omission error rises from 1.238497 to 1.249955. The exact constant-proxy maximum is $13557/22952=0.590667479958\ldots$, printed upward as **0.590668**. The degree-4 maximum is **0.044733** to six decimal places at every length. The constant and omission checks use rational arithmetic, and the degree-4 calculation uses binary64. [Scores and head shifts](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L55) · [Proxy checks](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L73) · [Counts and rounding](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L150)

### 38 · When a lopsided heavy-set union saves reads

For one owner put $U=\bigcup_h H_h$, $u=|U|$ and $e=\sum_h|H_h|$. The ratio $e/u$ is the mean number of sibling requests per distinct heavy key. It lies in $[1,12]$ and reaches 12 exactly when all 12 sets coincide. One common key plus one private key per head gives $e=24,u=13$. Flat scores give full reuse while still requiring every visible key. The group predicate is $\max_h(s_{hj}-m_h)\ge-\tau$, with a separate maximum for each sibling. A certified projected-score envelope can eliminate a key when all 12 upper bounds fall below their respective thresholds. [Union membership](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L273) · [Full reuse](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L261) · [Projected envelope](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L291)

If a read costs $c$, one evaluation costs $f$ and discovery/routing adds $A$, a scan evaluating every sibling on every union key wins precisely when **$A+f(12u-e)<c(e-u)$**. A routed incidence list need evaluate only the $e$ requested pairs. Reads already spent finding the union count toward $A$. [Fused-scan crossover](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L269) · [Boundary cases](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L120)

### 39 · Shifted Chebyshev–Bernstein causal prefix sums

Center the row’s score interval at $c$ with half-width $B$. The common factor $e^c$ cancels in normalized attention. For $B>0$ and $t=(s-c)/B$, truncate the Chebyshev expansion at degree $p$ as $C_{B,p}(t)=I_0(B)+2\sum_{m=1}^p I_m(B)T_m(t)$. The modified Bessel coefficients are nonnegative, $|T_m(t)|\le1$, and $T_m(1)=1$. Thus the scalar uniform error is attained at $t=1$ and has the exact certificate

$$
\delta_p=2\sum_{m>p}I_m(B)=e^B-I_0(B)-2\sum_{m=1}^{p}I_m(B).
$$

The public Lean theorem bounds this tail by $2\exp[B(\rho+\rho^{-1})/2]/[\rho^p(\rho-1)]$ for any Bernstein ellipse parameter $\rho>1$. The replay encloses the Bessel coefficients and $e^B$ by positive rational series to resolve the smaller endpoint residual. At $B=0$ the prefix mean is exact with one constant feature. [Shift cancellation](../MLResearch/GQAChebyshevRankAndDFT.lean#L68) · [Bernstein ellipse](../MLResearch/GQAChebyshevRankAndDFT.lean#L184) · [Rational Bessel enclosures](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L232)

Suppose the effective dot product has $r$ coordinates. Expanding the shifted polynomial in the **original** score $q^\top k$ puts all coefficients and the row center on the query side. The key map $\Phi(k)$ consists of monomials of total degree at most $p$, giving $R_p\le\binom{r+p}{p}$. Each owner appends the current token before its siblings read the state.

$$
S_i=S_{i-1}+\Phi(k_i)v_i^\top,\qquad z_i=z_{i-1}+\Phi(k_i),\qquad
\widehat y_{ih}=\frac{\Psi(q_{ih})^\top S_i}{\Psi(q_{ih})^\top z_i}.
$$

Distributing the contraction over the prefix recovers every dense polynomial numerator and denominator. Sharing uses $R_p(d_v+1)$ state words per owner and one update per token, a **12×** reduction from twelve copies. Each sibling still contracts and divides. With features available and equal unit costs per dense pair, feature update or readout (suppressing value width), the crossover is $N+1>2R_p(1+1/12)$. For example, $p=8$ gives 45 monomials at $r=2$ and 12,870 at $r=8$. A low-dimensional score representation needs its own error budget if it approximates the prepared logits. [Universal key basis](../MLResearch/GQAChebyshevRankAndDFT.lean#L310) · [Prefix contraction](../MLResearch/GQAChebyshevRankAndDFT.lean#L339) · [State and update counts](../MLResearch/GQAChebyshevRankAndDFT.lean#L345) · [Break-even](../MLResearch/GQAChebyshevRankAndDFT.lean#L350)

Set $s=\delta_p e^B$. For $s<1$, each approximate weight is positive and its ratio to the exact weight lies in $[1-s,1+s]$. For any envelope $0<l\le\widehat w_j/w_j\le u$, the sharp normalized-output bound is $D(\sqrt u-\sqrt l)/(\sqrt u+\sqrt l)$, attained by two tokens. Substitution gives $D s/(1+\sqrt{1-s^2})$. To certify $10^{-4}D$, the rational test is $s\le 2\cdot10^{-4}/(1+10^{-8})$. These are the **minimal degrees for this certificate** at each half-width. The enclosures reject every preceding degree. [Positive mass](../MLResearch/GQAChebyshevRankAndDFT.lean#L359) · [Sharp ratio bound](../MLResearch/GQAChebyshevRankAndDFT.lean#L376) · [Attainment](../MLResearch/GQAChebyshevRankAndDFT.lean#L418) · [Degree test](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L232)

| $B$ | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 3.5 | 4.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Minimum $p$ for $10^{-4}D$ | 4 | 5 | 7 | 8 | 9 | 10 | 11 | 13 |

On the 40-token unit circle with 12 queries per prefix, the scalar uniform tail at $B=4,p=16$ is **1.032e-9**. The measured maximum **output** error is **4.767e-10** for Chebyshev and **1.344e-6** for Taylor, about **2,819× sharper** on this fixture. Across the sweep, dense Clenshaw evaluation and shared monomial-prefix readout agree to **1.11e-15**. An independent degree-4 `Fraction` check with nonzero shift $c=3/7$ gives exact equality of **144/144 prefix numerator and mass pairs**. [Dense and shared evaluations](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L326) · [Sweep maxima](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L364) · [Rational shifted prefix](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L306)

For a polynomial **of a matrix** $A$, OpenAI Result 325 supplies the comparison on the complex numerical range $W(A)$. Under the constant-two hypothesis at $A$, a scalar residual bounded there by $\varepsilon$ gives $\|P(A)-Q(A)\|_2\le2\varepsilon$. For the causal shift $J_n$, the rotated Hermitian part has sine eigenmodes with eigenvalues $\cos(k\pi/(n+1))$, giving numerical radius **$w(J_n)=\cos(\pi/(n+1))$**. The replay checks four rotations at $n=2,4,8,16$. Lean proves unconditionally that $J_2^2=0$, $\|J_2\|_2=1$ and $w(J_2)=1/2$, attaining the factor two. The scalar Bessel certificate above applies to the entrywise attention weights. [openai/math @ 231fff3d · Result 325](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/ComparatorChallenges/DirectCrouzeix.lean) · [Conditional matrix bound](../MLResearch/GQAChebyshevRankAndDFT.lean#L774) · [Two-dimensional witness](../MLResearch/GQAChebyshevRankAndDFT.lean#L783) · [Sine-mode replay](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L426)

### 40 · Dobrushin oscillation, attention sinks and a shared sign screen

For two probability rows $p,q$, put $\mathrm{TV}(p,q)=\tfrac12\sum_j|p_j-q_j|$ and $\mathrm{osc}(v)=\max v-\min v$. The positive and negative parts of $p-q$ each have mass $\mathrm{TV}(p,q)$. Lowering values to their minimum on the negative support and raising them to their maximum on the positive support gives the sharp inequality

$$
|\langle p-q,v\rangle|\le\mathrm{TV}(p,q)\,\mathrm{osc}(v).
$$

Equality holds exactly when every index with $p_j>q_j$ has the maximum value and every index with $p_j<q_j$ has the minimum, or when the two endpoints are reversed. Indices with $p_j=q_j$ impose no restriction. For probability rows $\mathrm{TV}=1-\sum_j\min(p_j,q_j)$, so common mass on any sink set gives an immediate upper bound. In the three-state replay, $(1,0,0)$ attains $\tau_1=1/2$ and all 27 ternary value vectors pass. [Oriented slack](../MLResearch/GQADobrushinSinkAndQJL.lean#L87) · [Equality criterion](../MLResearch/GQADobrushinSinkAndQJL.lean#L148) · [Sink overlap](../MLResearch/GQADobrushinSinkAndQJL.lean#L178) · [Endpoint replay](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L480)

For a sink of mass $\alpha$ and conditional value $s_0$, write $y=\alpha s_0+(1-\alpha)u$. Reusing a content mean $w$ while retaining the head’s $\alpha,s_0$ gives exactly $(1-\alpha)|u-w|$ error. Replacing $\alpha$ by $\widehat\alpha$ adds the signed term $(\alpha-\widehat\alpha)(s_0-w)$. Even with the sink numerator fixed, changing the content mass changes the normalized sink fraction. [Mixture decomposition](../MLResearch/GQADobrushinSinkAndQJL.lean#L189) · [Damping with unequal masses](../MLResearch/GQADobrushinSinkAndQJL.lean#L205) · [Normalizer sensitivity](../MLResearch/GQADobrushinSinkAndQJL.lean#L211)

Center the content keys at $b$ with $\|k_j-b\|\le R$. Subtracting the common shift $\langle u_h-u_*,b\rangle$ bounds each logit difference from a representative query $u_*$ by $g\ge R\|u_h-u_*\|$. Every sibling with $\alpha_h\ge\alpha_{\min}$ then has error at most $(1-\alpha_{\min})D\tanh(g/2)$. In the replay $R=1$, $D=4$, $\alpha_{\min}=4/5$ and $g=3\log(17/16)$. Across all 12 heads, the measured maximum and certified bound are **0.021806 ≤ 0.072550**. [Centered logits](../MLResearch/GQADobrushinSinkAndQJL.lean#L225) · [Twelve-head theorem](../MLResearch/GQADobrushinSinkAndQJL.lean#L252) · [Rational replay](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L526)

Using $\tanh(g/2)\le g/2$, the admissible **linear query radius** for fixed output tolerance $\varepsilon$ is $2\varepsilon/[(1-\alpha)DR]$. With $D=R=1$, $\varepsilon=1/100$ and content means $3/4$ and $1/4$, the gains in the next table are exact relative to $\alpha=0$. The nonlinear secant cutoff in Lean inverts a separate $\sinh$ bound. [Sink and radius replay](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L506) · [Secant cutoff](../MLResearch/GQADobrushinSinkAndQJL.lean#L215)

| Sink mass $\alpha$ | Output error | Error reduction | Linear query radius | Radius gain |
|---:|---:|---:|---:|---:|
| 0 | $1/2$ | 1× | $1/50$ | 1× |
| 0.5 | $1/4$ | **2×** | $1/25$ | **2×** |
| 0.8 | $1/10$ | **5×** | $1/10$ | **5×** |
| 0.9 | $1/20$ | **10×** | $1/5$ | **10×** |

The **one-bit screen** stores the sign of the first residual coordinate alongside a coarse key. With $\|e_j\|\le1$ and $q_x>0$, a negative sign bounds the upward residual contribution by $|q_y|$. Norm-only upper bounds admit all nine keys at score threshold zero. Keys 4–7 (zero-based) have a strictly negative upper score for every sibling, so the group can discard all four. For each head, let $K>0$ be a retained-mass floor and $E$ a discarded-mass cap, formed by exponentiating the corresponding logit bounds. The output error is at most $DE/(K+E)$. The replay evaluates the five retained keys exactly. The largest of the 12 error bounds is **$32/1041<1/32$**. [Sign envelope](../MLResearch/GQADobrushinSinkAndQJL.lean#L277) · [Headwise mass certificate](../MLResearch/GQADobrushinSinkAndQJL.lean#L308) · [Dense check after screening](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L641)

## 2. Direct Implementation Wins & Soundness Audits Over Llaminar (b175b9e5)

At `llaminar/llaminar` revision `b175b9e5d2b7643b18d6664db358e2bd9be90da0`, native Qwen sparse attention (QSA) has **two score functions**. Its indexer scores four-token pools using four 128-dimensional index queries, positive-part reduction and a head sum. On ranked rows it selects 512 full pools and appends the incomplete tail, yielding $2048+(\mathrm{visible}\bmod4)$ tokens. Main attention then reads the selected IDs, maps the global query head to its KV owner and computes width-256 dots scaled by $1/16$. An index score can nominate a key. Certifying heavy membership or omitted mass requires a bound on the **main** score. [Published geometry](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpPublishedGeometry.h#L16-L18) · [Pool scoring](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L229-L258) · [Selection and tail](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L295-L342) · [Owner mapping](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L805-L818) · [Main logits](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L859-L884)

| Track | What the pinned path already does | Incremental opportunity and condition |
|---|---|---|
| **38 · Heavy union** | Cooperative CPU single-row decode can share one decoded KV row across up to 12 siblings. CUDA selected FP16 tiles group four or six heads within one owner. | Screen each head against its own main-score threshold. A union reduces records beyond existing sharing only when it avoids records those groups would fetch. Compare discovery and extra evaluations with saved reads. When ROCm skips a tile whose maximum is below `m_old - 40`, its $t$ visible tokens add at most $t e^{-40}$ mass in the units of the old maximum. Sum these caps in common units to budget the omission. [CPU cooperative path](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/attention/CPUQwenSparseAttention.cpp#L388-L404) · [CUDA tile ownership](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAQwenSparseFP16Attention.cuh#L429-L452) · [ROCm cutoff](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2353-L2369) · [Crossover](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L269) |
| **39 · Prefix state** | The retained CUDA path normalizes/rotates heads and appends FP16 KV to the ring. The builder supplies selected IDs and counts to main attention. | For a full-prefix mode, build $\Phi(k)$ and $\Phi(k)v^\top$ from the effective stored K/V once per owner and visible token. Read each prefix at its logical position. A query-dependent sparse mask requires its own subset sums or exact corrections. Speculative appends must publish only the accepted prefix for subsequent rows. [KV append](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/qwen4exp/CUDARetainedQSA.cu#L613-L629) · [Stored operands](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/qwen4exp/CUDARetainedQSA.cu#L679-L702) · [Stage inputs and dependencies](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/qwen4exp/Qwen4ExpSparseAttentionBuilder.cpp#L342-L364) · [Inclusive update](../MLResearch/GQAChebyshevRankAndDFT.lean#L335) |
| **40 · Representative content and sign bounds** | Head-specific partials feed a normalized output, sigmoid gate and quantized projection input. | Share a content readout only for siblings passing the centered-radius test. Each retains its sink mean and exact mass or charges the mass mismatch. Attach a residual bound and bit to each effective main key, then apply the retained floor and discarded cap to the target set before the per-head fold and gate. [Head-specific partials](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L805-L818) · [Retained epilogue](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/qwen4exp/CUDARetainedQSA.cu#L885-L898) · [Cluster bound](../MLResearch/GQADobrushinSinkAndQJL.lean#L252) · [Group screen](../MLResearch/GQADobrushinSinkAndQJL.lean#L308) |

A certificate over QSA’s selected IDs bounds error relative to **native selected attention**. To approximate **dense full-prefix GQA**, the omitted-mass or feature-error budget must cover every visible token, including those outside the QSA mask. CUDA’s selected tile also rounds scaled exponentials to FP16 for the value numerator while reducing the denominator in FP32. The real-arithmetic bounds apply before that rounding and the output gate. Reproducing output words requires accounting for this arithmetic as well. The batch supplies source-level integration points and synthetic error measurements. Incremental device latency and trained-model accuracy are unmeasured. [Selected-token expansion](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L295-L342) · [CUDA numerator and denominator](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAQwenSparseFP16Attention.cuh#L595-L607) · [Fold and gate](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/qwen4exp/CUDARetainedQSA.cu#L885-L898)

## 3. Honestly Refuted / Narrowed Ideas

### 38 · Tropical limits, min-plus work and tensor cuts

**A maximum estimate does not locate heavy keys.** At inverse temperature $\beta>0$, the log-sum-exp score $F_\beta$ obeys $m\le F_\beta\le m+\log n/\beta$. For $\beta\ge\log n/\delta$, scores above $F_\beta-\tau$ are heavy, and screening at $F_\beta-\tau-\delta$ retains every heavy key. Permuting $(0,-2\tau)$ leaves $F_\beta$ unchanged and exchanges the heavy index. With the heavy list supplied and tail spread $L$, a rejection sampler accepts with probability at least $e^{-L}$, giving a light-side work factor $N\min(e^L,N)$ at fixed sampling precision. Discovering the list and building an index still cost work. A lower proxy also improves the worst-case guarantee even if a particular output gets worse. For weights $(1,1/4,1/8)$, values $(1/3,0,1)$ and $\tau=\log2$, omission is exact, while assigning both tails weight $1/8$ gives error $1/30$. [Temperature thresholds](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L234) · [Permutation witness](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L240) · [Acceptance](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L305) · [Work identity](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L315) · [Proxy budget](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L120)

**Anthropic `3sum-apsp` gives the wrong crossover for width 256.** Its min-plus theorem concerns square integer products on a word RAM. Main attention takes a dot product over coordinates and maximizes over keys. Even charging both cost expressions at unit constant, $N^{2.99942}/(256N^2)=N^{49971/50000}/256$. The integer check $256^{49971}<256^{50000}<257^{49971}$ makes 257 the first integer where the min-plus expression loses. At $N=262{,}144$ it costs **1,016.6×** as much (ratio 1016.616615). Against cubic work with constant handicap $C>1$, the exponent saving wins only for $N>C^{50000/29}$. These are work-expression comparisons. [anthropics/formal-math @ 6bb031d7 · min-plus statement](https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/3sum-apsp/EndStatement.lean) · [Dense crossover](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L325) · [Cubic threshold](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L330) · [Integer-power verification](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L137)

**The swap–singlet identity survives, but the middle cut can have rank $N/2$.** Anthropic’s `eth` contraction uses $\mathrm{SWAP}=I-2|\psi^-\rangle\langle\psi^-|$ in a closed counting problem. Attention exposes an open block of $M=N/2$ future query rows against $M$ past keys. On just three NoPE coordinates one can form scores proportional after row shifts to $-(t-j)^2$ on the past and add a constant boost on visible future keys. With $0<r<1$ the normalized past block factors entrywise as

$$
C_{tj}=\frac{r^{(t-j)^2}}{Z_t}=\frac{r^{t^2}}{Z_t}\,r^{j^2}\,(r^{-2t})^j.
$$

The row and column factors are positive and the $M$ Vandermonde nodes are distinct. Every exact linear interface $C=PQ$ therefore needs intermediate dimension at least $M$, **131,072 at $N=262{,}144$**. The replay checks node distinctness at all four sizes and exact rank 7 on the rational $7\times7$ block. At $r=1/16$ and future boost 8 the latter’s diagonal margin is at least $13/153$. A kernel vector of any rank-deficient approximation, scaled to unit sup norm, witnesses at least that induced output error. The obstruction applies to a fixed linear cut. A full-rank causal matrix can even have a zero middle cut, as the identity shows. [Pinned ETH construction](https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/eth/README.md) · [SWAP](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L337) · [Cut rank](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L350) · [Bond lower bound](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L360) · [Identity cut](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L344) · [Exact margin replay](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L196)

**Empirical refutation of tropical `P_4(x)` and tile-skipping on trained QFN (and confirmation of 12-head KV sharing).** Direct activation audits on trained `Qwen3.8-Flash-Next` (`L3, L23, L43`, `N ∈ {595, 2048, 4096}`, MI50 `gfx906`) show that post-QK-RMSNorm logit spreads are only `16.9–24.9` median (`19.7–30.9` max): at `τ = 12` (`P4_max = 0.0022–0.0045 > 10⁻³`), `65.7–84.0%` of keys are heavy per head and the 12-head union covers **`97.8–100.0%`** of all keys (`U₆ = 95.1–99.9%`); at `τ = 8`, `P4_max` explodes to `0.053–0.141` while `U₁₂` is already `59.6–91.5%`. Conversely, exact 12-head KV sharing (`GMAX=12`, vectorized `3×4`/`3×2` `fdot2`) shipped bit-identically in `llaminar@50a2802de` with **`3.56–3.79×`** TP1 / **`2.52–2.55×`** TP4 MI50 speedups (`0 / 11,796,480` differing bits). [Trained QFN & MI50 empirical audit](qfn_empirical_trained_qfn_mi50_audit.md)

### 39 · Retrieval rank, signed weights and the Fourier crossover

**Sharp retrieval constrains the width on a fully visible block.** A preferred token with logit margin $W$ over $N-1$ competitors has probability at least $e^W/(e^W+N-1)$. Guaranteeing $1-\varepsilon$ requires $W\ge\log((N-1)(1-\varepsilon)/\varepsilon)$ in the tied-competitor case. A normalized feature approximation on a fully visible block factors as $\operatorname{diag}(\widehat Z^{-1})\Psi\Phi^\top$ and has rank at most $R_p$. If every diagonal entry of a nonnegative stochastic approximation $A$ is at least $1-\varepsilon$, then $\operatorname{tr}A\ge N(1-\varepsilon)$ and $\|A\|_F^2\le N$. The trace–Frobenius inequality gives **$\operatorname{rank}A\ge(1-\varepsilon)^2N$**. An analogous argument works for a substochastic database block. Thus fixed small width fails when many different future queries each have to retrieve their own past needle with high probability. [google-deepmind/formal-papers @ 91adefe6](https://github.com/google-deepmind/formal-papers/tree/91adefe6461210c45db016e24d90cbff62062886) · [Margin](../MLResearch/GQAChebyshevRankAndDFT.lean#L440) · [Trace–Frobenius](../MLResearch/GQAChebyshevRankAndDFT.lean#L460) · [Visible block rank](../MLResearch/GQAChebyshevRankAndDFT.lean#L673)

For an unrestricted approximation with entrywise error $\eta$ to a target already $\varepsilon$ from the identity in maximum entry norm, set $t=\varepsilon+\eta<1$. The bound becomes $N(1-t)^2/[(1+t)^2+(N-1)t^2]$. Both errors matter, and a fixed entrywise tolerance alone gives a different rank claim from high diagonal probability in stochastic rows. The exact trace–Frobenius witnesses at $N=4,8,16,32$ have ranks $3,7,15,31$ and attain equality. [Composed identity errors](../MLResearch/GQAChebyshevRankAndDFT.lean#L485) · [Alon entrywise-power bound](../MLResearch/GQAChebyshevRankAndDFT.lean#L520) · [Rank witnesses](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L399)

DeepMind’s `ApproximateRankBounds` also uses Sylvester–Hadamard matrices. For $HH^\top=NI$, $\|H-A\|_F^2\ge N(N-\operatorname{rank}A)$. If $\max_{ij}|H_{ij}-A_{ij}|\le\varepsilon\le1$, then $\operatorname{rank}A\ge (1-\varepsilon^2)N\ge(1-\varepsilon)^2N$. The replay attains the stronger bound at orders 4, 16 and 64 with rank $N-1$ and entrywise error $1/\sqrt N$. To transfer signed $H$ to positive softmax rows, use $P_{ij}=(1+\gamma H_{ij})/Z_i$ for $0<\gamma<1$. Undoing row normalization and subtracting the all-ones matrix costs at most one rank. For probability-entry tolerance $\eta$, this gives $\operatorname{rank}A\ge N[1-(Z_{\max}\eta/\gamma)^2]-1$. The scale of $\eta$ and the logit dimension of the embedding matter. [Hadamard residual](../MLResearch/GQAChebyshevRankAndDFT.lean#L614) · [Positive embedding](../MLResearch/GQAChebyshevRankAndDFT.lean#L636) · [Sylvester fixtures](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L399)

**The rank of the whole triangular matrix does not lower-bound prefix feature width.** Weights $t^j$ with $t>1$ use one query-independent key feature, yet after causal normalization the matrix has rank $N$ and every diagonal probability exceeds $1-1/t$. The retrieval obstruction needs a fully visible hard block and a requirement to reproduce its weights or its outputs over sufficiently many values. When the heavy keys account for the hard part, correcting their weights exactly leaves normalized error at most $Ds\theta$ for nonnegative approximate weights, positive normalizers, relative tail error $s$ and true tail mass fraction $\theta$. [Geometric causal counterexample](../MLResearch/GQAChebyshevRankAndDFT.lean#L689) · [Exact-heavy hybrid bound](../MLResearch/GQAChebyshevRankAndDFT.lean#L825)

**Degree four can produce negative attention weights.** On the circle fixture the smallest $p=4$ weights are **−0.062119 at $B=3$** and **−0.75412 at $B=4$**. A finite normalized result on these rows gives no stochastic-row certificate. Use a non-negativity guard with a positive denominator, or choose a sufficient degree with $\delta_p<e^{-B}$. Any modification of the polynomial weights needs a corresponding error bound. The $2^{p-1}$ minimax improvement applies to approximating $x^p$ by a polynomial of degree below $p$ on a symmetric interval. The 2,819× exponential-output comparison is specific to the tested degree, interval and values. [Sign failures](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L364) · [Strict exponential floor](../MLResearch/GQAChebyshevRankAndDFT.lean#L359) · [Monic minimax theorem](../MLResearch/GQAChebyshevRankAndDFT.lean#L223)

**OpenAI Result 130 gives a galactic crossover against a standard FFT.** For a fixed lag kernel $h$, the causal sum $\sum_{j\le i}h_{i-j}v_j$ is coefficient $i$ of a linear convolution. With a supplied root of unity, the uniform exact-arithmetic result replaces $O(N\log N)$ by $O(N(\log N)^{1-\delta})$ for $\delta=10^{-13}$. Against a factor-two overhead and $k=\log_2 N$, the power saving wins exactly when $k^\delta>2$, or **$\log_2 N>2^{10^{13}}$**. At $N=2^{18}$ the nominal gain is only $18^\delta\approx1+2.89\times10^{-13}$. Dyadic scheduling adds a logarithmic factor, and a general content-dependent GQA kernel would first need a valid lag representation. The 16-point DFT replay checks nine zero-padded convolution coefficients. [Pinned uniform Fourier comparator](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/ComparatorChallenges/UniformFourier.lean) · [Lag identity](../MLResearch/GQAChebyshevRankAndDFT.lean#L729) · [Dyadic cost](../MLResearch/GQAChebyshevRankAndDFT.lean#L714) · [Factor-two crossover](../MLResearch/GQAChebyshevRankAndDFT.lean#L754) · [Convolution replay](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L426)

### 40 · Residual rollout and three KV-compression counterexamples

For a stochastic kernel $P$, the Dobrushin coefficient $\tau_1(P)=\max_{i,j}\mathrm{TV}(P_i,P_j)$ contracts value oscillation and is submultiplicative. For a residual layer $P_\beta=(1-\beta)I+\beta P$, $0\le\beta\le1$, the usable upper bound is **$(1-\beta)+\beta\tau_1(P)$**. Multiply these lifted factors across stochastic layers. The three-layer replay gives $707/2048\le25/64$. A rank-one two-state sink has $\tau_1(P)=0$, yet $P_\beta(0,1)^\top=(0,1-\beta)^\top$ and $\tau_1(P_\beta)=1-\beta$. The bound can also be strict. Mixing a two-state swap equally with the identity gives coefficient zero. Applying this model to a full network would require accounting for value and output projections, gates and the actual skip weights. [Stochastic product](../MLResearch/GQADobrushinSinkAndQJL.lean#L391) · [Residual law](../MLResearch/GQADobrushinSinkAndQJL.lean#L495) · [Rank-one skip](../MLResearch/GQADobrushinSinkAndQJL.lean#L545) · [Half-swap](../MLResearch/GQADobrushinSinkAndQJL.lean#L541) · [Rollout replay](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L567)

DeepMind’s formalization audits printed claims in *Ablation, Statistical Inference, and Validation for KV-Cache Compression* (`arXiv:2607.09683v1`). Track 40 reproduces three counterexamples. They concern a projection law, a score formula, and a metric range, respectively. [google-deepmind/formal-papers-2026 @ 8cd73cea](https://github.com/google-deepmind/formal-papers-2026/tree/8cd73ceae7ea5b64c09aafdc37ce69971b5175cc) · [Counterexample replay](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L601)

1. **Rademacher rows with Gaussian normalization.** In $d=2$, take $q=e=(1,0)$ and draw a sign row $s$ uniformly from $\{-1,1\}^2$. The unscaled product $(s^\top q)\operatorname{sign}(s^\top e)$ equals one for each of the four outcomes. The estimator mean is **$\sqrt{\pi/2}>1$** for target $\langle q,e\rangle=1$, giving bias $\sqrt{\pi/2}-1$. More independent rows preserve this mean. [Four-outcome proof](../MLResearch/GQADobrushinSinkAndQJL.lean#L571)
2. **Printed SQ-QJL leading term.** Even granting an unbiased residual correction with mean $\langle q,z-\widehat z\rangle$, adding it to the original score gives **$2\langle q,z\rangle-\langle q,\widehat z\rangle$**. For $q=z=(1,0)$ and $\widehat z=0$, the mean is **2**, the target **1** and the bias **+1**. Starting with $\langle q,\widehat z\rangle$ restores the target under the stated residual assumption. [Bias identity and equality condition](../MLResearch/GQADobrushinSinkAndQJL.lean#L586)
3. **Range of $d_2$.** For cosine $c$ and relative squared error $r$, $d_2^2=(1-c)^2+[r/(1+r)]^2$. A nonzero $T$ and its antipode have $c=-1,r=4$, so **$d_2(T,-T)=2\sqrt{29}/5>\sqrt2$**. On the ray $-tT$, $t>0$, $r=(1+t)^2$ and $d_2(T,-tT)\to\sqrt5$. Every finite value is strictly below $\sqrt5$ and a continuous planar family attains the entire interval $[0,\sqrt5)$. [Upper bound](../MLResearch/GQADobrushinSinkAndQJL.lean#L597) · [Antipode and limit](../MLResearch/GQADobrushinSinkAndQJL.lean#L641) · [Exact planar range](../MLResearch/GQADobrushinSinkAndQJL.lean#L650)

**Empirical refutation on trained QFN activations.** Direct audits on trained `Qwen3.8-Flash-Next` (`L3, L23, L43`, `N ∈ {595, 2048, 4096}`) refute both Track 40 shortcuts on QFN: real median token-0 attention-sink mass is only **`0.0099–0.0394`** (`p90 = 0.069–0.244`, giving `(1 - α) ≈ 0.90–0.99`), sibling dispersion is `g = 16.2–22.8` median (`D = 5.6–8.2`) yielding **`0.0%`** certificate pass rate and `0.20–0.46` median error (even the single closest sibling pair gives `0.123–0.178` median error and **`0.0%`** pass at `10⁻³`), and the 1-bit shared sign screen drops **`0.00%` keys** across all tested layers, horizons, head groups, and `ε ∈ {10⁻⁴, 10⁻³, 10⁻²}` even under an eval-set oracle rank-16 PCA (`‖e_j‖ ≈ 15–20`). [Trained QFN & MI50 empirical audit](qfn_empirical_trained_qfn_mi50_audit.md#23-track-40--attention-sink-dobrushin-damping-shared-content-query-and-1-bit-shared-sign-screen)

## 4. Machine-Checked Lean 4 Proof Inventory (84 Public Theorems)

Each module contributes 28 public theorems. The tables follow declaration order.

### 38 · Tropical screening, shared reads and open cuts

| Public theorem | Statement |
|---|---|
| [`split_sum`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L72) | Any finite sum splits into the heavy and strictly light contributions. |
| [`anchor_mass`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L77) | A maximizing key gives the heavy set at least one unit of shifted mass. |
| [`tail_cap`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L84) | The tail has mass at most its cardinality times $e^{-\tau}$. |
| [`denominator_sandwich`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L94) | The shifted normalizer lies between heavy mass and heavy mass plus the tail cap. |
| [`mixture_error`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L102) | Omission error equals the tail mass fraction times the conditional-mean gap. |
| [`drop_budget`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L111) | An upper bound $B$ on tail mass gives omission budget $DB/(1+B)$ when the heavy mass is at least one. |
| [`proxy_residual`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L120) | A lower weight proxy bounds the mean error by the missing mass times the value-deviation bound, divided by true mass. |
| [`proxy_mass_budget`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L142) | Pointwise relative deficits sum to a relative mass bound. |
| [`shifted_taylor_lower`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L182) | The lower shifted Taylor polynomial has relative deficit at most $\rho_p(W-\tau)$. |
| [`constant_proxy_certificate`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L205) | Degree zero has relative deficit at most $1-e^{-(W-\tau)}$. |
| [`lse_sandwich`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L213) | The log-sum-exp score lies between the maximum and the maximum plus $\log(n)/\beta$. |
| [`temperature_screen`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L234) | A finite-temperature error budget gives inner and outer heavy-score thresholds. |
| [`lse_permutation`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L240) | Swapping two logits preserves the log-sum-exp and changes which index is heavy. |
| [`union_reads`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L255) | The number of distinct reads is at most the incidence count, itself at most twelve times the distinct reads. |
| [`full_reuse_iff`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L261) | All twelve heavy sets coincide exactly when the upper incidence bound is attained. |
| [`scan_crossover`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L269) | The fused scan wins exactly when its saved reads pay for routing and extra score evaluations. |
| [`union_screen`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L273) | Union membership is equivalent to crossing at least one sibling’s own shifted threshold. |
| [`group_norm_bound`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L286) | Norm products bound the largest inner product across twelve sibling queries. |
| [`projected_envelope`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L291) | A known projected score and residual norms tighten each head’s score envelope. |
| [`hybrid_acceptance`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L305) | The heavy-exact, tail-envelope proposal accepts with probability between $e^{-L}$ and one. |
| [`spread_work`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L315) | The light-side work expression equals $N\min(e^L,N)$. |
| [`dense_crossover`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L325) | The $N^{2.99942}$ expression beats $dN^2$ exactly when $N^{0.99942}<d$. |
| [`saving_threshold`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L330) | Overcoming a multiplicative handicap $C$ against cubic work requires $N>C^{50000/29}$. |
| [`swap_singlet`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L337) | The two-bit swap equals identity minus twice the normalized singlet projector. |
| [`identity_middle_zero`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L344) | The future-to-past middle block of the identity is zero. |
| [`vandermonde_cut_rank`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L350) | Invertible row and column scalings preserve full Vandermonde rank on distinct nodes. |
| [`cut_bond_lower`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L360) | A factorization of a rank-$n$ square cut through $r$ coordinates requires $n\le r$. |
| [`cut_margin`](../MLResearch/GQATropicalLopsidedAndTensorCuts.lean#L366) | A diagonal margin bounds a row’s absolute output at a coordinate of maximum input magnitude one. |

### 39 · Chebyshev features, retrieval rank and DFT

| Public theorem | Statement |
|---|---|
| [`shift_mean`](../MLResearch/GQAChebyshevRankAndDFT.lean#L68) | A common shift of exponential logits preserves the normalized value mean. |
| [`exp_cheb_ellipse`](../MLResearch/GQAChebyshevRankAndDFT.lean#L184) | The degree-$p$ exponential Chebyshev truncation satisfies a uniform Bernstein-ellipse bound. |
| [`monic_minimax`](../MLResearch/GQAChebyshevRankAndDFT.lean#L223) | The optimal monic power residual on $[-B,B]$ has uniform norm $B^p/2^{p-1}$. |
| [`feature_card`](../MLResearch/GQAChebyshevRankAndDFT.lean#L287) | Degree padding counts the monomial basis as $\binom{r+p}{p}$. |
| [`separate_shifted_poly`](../MLResearch/GQAChebyshevRankAndDFT.lean#L310) | One key map separates every polynomial of degree at most $p$ and every row shift. |
| [`state_succ`](../MLResearch/GQAChebyshevRankAndDFT.lean#L335) | Appending a token increments the prefix state by its value-weighted key feature. |
| [`prefix_contract`](../MLResearch/GQAChebyshevRankAndDFT.lean#L339) | Contracting the state recovers the dense polynomial sum over the visible tokens. |
| [`twelve_state_cost`](../MLResearch/GQAChebyshevRankAndDFT.lean#L345) | Twelve independent states use twelve copies of the storage and build work. |
| [`group_break_even`](../MLResearch/GQAChebyshevRankAndDFT.lean#L350) | The group’s unit-cost crossover includes one shared build and every head’s readout. |
| [`positive_relative_mass`](../MLResearch/GQAChebyshevRankAndDFT.lean#L359) | Additive error below the exponential floor gives positive weights and a positive mass floor. |
| [`ratio_mean`](../MLResearch/GQAChebyshevRankAndDFT.lean#L376) | A positive multiplicative weight envelope bounds the change in normalized mean. |
| [`ratio_attained`](../MLResearch/GQAChebyshevRankAndDFT.lean#L418) | A two-token row attains the square-root ratio bound. |
| [`retrieval_gap`](../MLResearch/GQAChebyshevRankAndDFT.lean#L440) | A preferred-token mass target gives an exact logit-gap threshold against tied competitors. |
| [`trace_frobenius`](../MLResearch/GQAChebyshevRankAndDFT.lean#L460) | Trace squared is at most rank times squared Frobenius norm. |
| [`identity_rank`](../MLResearch/GQAChebyshevRankAndDFT.lean#L485) | Target-to-identity and approximation-to-target errors compose in the rank lower bound. |
| [`alon_power`](../MLResearch/GQAChebyshevRankAndDFT.lean#L520) | Each positive entrywise power gives a binomial rank inequality for a perturbed identity. |
| [`alon_log`](../MLResearch/GQAChebyshevRankAndDFT.lean#L557) | A log-ratio choice of power gives an explicit logarithmic rank lower bound. |
| [`hadamard_residual`](../MLResearch/GQAChebyshevRankAndDFT.lean#L614) | Each missing rank dimension costs at least $n$ squared Frobenius error for an order-$n$ Hadamard matrix. |
| [`hadamard_softmax`](../MLResearch/GQAChebyshevRankAndDFT.lean#L636) | Undoing normalization and a rank-one offset transfers the Hadamard lower bound to probability rows. |
| [`visible_block_rank`](../MLResearch/GQAChebyshevRankAndDFT.lean#L673) | On a fully visible block, row normalization preserves the upper bound of feature width on rank. |
| [`causal_geom`](../MLResearch/GQAChebyshevRankAndDFT.lean#L689) | Causal geometric weights give full triangular rank and diagonal probability above $1-1/t$. |
| [`dyadic_charge`](../MLResearch/GQAChebyshevRankAndDFT.lean#L714) | A dyadic divide-and-conquer recurrence adds one logarithmic power to its per-level work. |
| [`toeplitz_prefix`](../MLResearch/GQAChebyshevRankAndDFT.lean#L729) | A causal Toeplitz sum equals the corresponding linear convolution coefficient. |
| [`fourier_threshold`](../MLResearch/GQAChebyshevRankAndDFT.lean#L754) | The Result 130 exponent saving covers a factor of two exactly when $\log_2 N>2^{10^{13}}$ for $k=\log_2 N$. |
| [`crouzeix_residual`](../MLResearch/GQAChebyshevRankAndDFT.lean#L774) | The constant-two numerical-range premise bounds the operator residual of two polynomials. |
| [`jordan_witness`](../MLResearch/GQAChebyshevRankAndDFT.lean#L783) | The $2\times2$ causal shift squares to zero, has norm one and has numerical radius $1/2$. |
| [`certified_prefix`](../MLResearch/GQAChebyshevRankAndDFT.lean#L812) | The contracted numerator and mass states inherit the normalized multiplicative error budget. |
| [`hybrid_tail_mass`](../MLResearch/GQAChebyshevRankAndDFT.lean#L825) | Exact heavy weights leave an error bounded by relative tail error times tail mass fraction and value range. |

### 40 · Dobrushin contraction, sinks and QJL

| Public theorem | Statement |
|---|---|
| [`gap_shift`](../MLResearch/GQADobrushinSinkAndQJL.lean#L62) | A common value offset cancels from the gap of equal-mass rows. |
| [`signed_masses`](../MLResearch/GQADobrushinSinkAndQJL.lean#L68) | The positive and negative parts of the row difference each have mass equal to total variation. |
| [`oriented_slack`](../MLResearch/GQADobrushinSinkAndQJL.lean#L87) | The deficit from the oriented bound is a sum of coordinatewise endpoint deficits. |
| [`gap_le_tv_osc`](../MLResearch/GQADobrushinSinkAndQJL.lean#L109) | Total variation times value oscillation bounds the absolute row-output gap. |
| [`gap_eq_iff`](../MLResearch/GQADobrushinSinkAndQJL.lean#L148) | Equality holds exactly for one of the two endpoint orientations on the signed support. |
| [`tv_overlap`](../MLResearch/GQADobrushinSinkAndQJL.lean#L167) | Unit-mass rows have total variation equal to one minus their overlap. |
| [`tv_sink`](../MLResearch/GQADobrushinSinkAndQJL.lean#L178) | Overlap on any sink subset bounds total variation for probability rows. |
| [`mix_error`](../MLResearch/GQADobrushinSinkAndQJL.lean#L189) | The output gap splits into a content error and a sink-mass mismatch term. |
| [`mix_damping`](../MLResearch/GQADobrushinSinkAndQJL.lean#L205) | Equal sink masses damp the content error exactly, and unequal masses have a two-term budget. |
| [`mass_ratio`](../MLResearch/GQADobrushinSinkAndQJL.lean#L211) | Changing the content normalizer gives an explicit difference of normalized sink masses. |
| [`sink_secant_cutoff`](../MLResearch/GQADobrushinSinkAndQJL.lean#L215) | Inverting the sink-damped hyperbolic-sine error gives a secant radius cutoff. |
| [`centered_logit`](../MLResearch/GQADobrushinSinkAndQJL.lean#L225) | Centering keys removes a common logit shift and bounds each residual by distance times radius. |
| [`cluster_cert`](../MLResearch/GQADobrushinSinkAndQJL.lean#L235) | A bounded content-logit perturbation gives a sink-damped hyperbolic-tangent budget. |
| [`group_cluster_cert`](../MLResearch/GQADobrushinSinkAndQJL.lean#L252) | A single centered-radius test certifies the representative readout for each selected sibling. |
| [`sign_envelope`](../MLResearch/GQADobrushinSinkAndQJL.lean#L277) | Sign half-spaces and a residual norm give deterministic one-sided inner-product bounds. |
| [`screen_mass`](../MLResearch/GQADobrushinSinkAndQJL.lean#L292) | A retained-mass floor and discarded-mass cap imply a normalized omission budget. |
| [`group_screen`](../MLResearch/GQADobrushinSinkAndQJL.lean#L308) | Per-head logit envelopes certify dropping the same block for a group of up to twelve heads. |
| [`kernel_span`](../MLResearch/GQADobrushinSinkAndQJL.lean#L363) | A stochastic matrix contracts oscillation by at most its Dobrushin coefficient. |
| [`kernel_mul`](../MLResearch/GQADobrushinSinkAndQJL.lean#L391) | Dobrushin coefficients are submultiplicative for stochastic matrices. |
| [`rollout`](../MLResearch/GQADobrushinSinkAndQJL.lean#L432) | The product of layer coefficients bounds the coefficient of a finite stochastic rollout. |
| [`residual_law`](../MLResearch/GQADobrushinSinkAndQJL.lean#L495) | A convex identity skip lifts the bound, with equality under the absorbing-state minimum-mass condition. |
| [`swap_half`](../MLResearch/GQADobrushinSinkAndQJL.lean#L541) | Mixing a swap equally with identity reduces its coefficient from one to zero. |
| [`rank_one_skip`](../MLResearch/GQADobrushinSinkAndQJL.lean#L545) | A rank-one sink has zero coefficient, but its residual preserves a nonconstant component of size $1-\beta$. |
| [`rad2_basis`](../MLResearch/GQADobrushinSinkAndQJL.lean#L571) | The four Rademacher basis outcomes have mean $\sqrt{\pi/2}$ under Gaussian scaling. |
| [`printed_bias`](../MLResearch/GQADobrushinSinkAndQJL.lean#L586) | An unbiased residual added to the exact leading score double-counts the residual mean. |
| [`d2_range_bound`](../MLResearch/GQADobrushinSinkAndQJL.lean#L597) | For valid cosine and error coordinates, $0\le d_2<\sqrt5$. |
| [`antipode_test`](../MLResearch/GQADobrushinSinkAndQJL.lean#L641) | The antipode exceeds $\sqrt2$ and the negative ray approaches $\sqrt5$. |
| [`d2_plane_range`](../MLResearch/GQADobrushinSinkAndQJL.lean#L650) | A planar score curve realizes every value in $[0,\sqrt5)$. |

## 5. Verification Transcript

### Paranoid Lean gate

The recorded Batch 15 gate used Lean 4.34.1. The warnings-as-errors build completed **3,633 jobs**, Batteries lint passed, and `lake test` verified **68 modules and 14,829 declarations at trust level zero**. The umbrella recheck exited successfully without output. A source count across the 68 modules gives **1,851 public theorems**, including the 84 above. [Toolchain](../lean-toolchain) · [Strict options and audit driver](../lakefile.toml) · [CI gate](../.github/workflows/lean.yml)

```sh
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true MLResearch.lean
awk '/^theorem / { n++ } END { print n, "public theorems" }' MLResearch/*.lean
```

```text
Build completed successfully (3633 jobs).
-- Linting passed for MLResearch.
MLAudit PASSED: 68 modules, 14829 declarations verified at trustLevel=0 (axioms ⊆ {propext, Classical.choice, Quot.sound}; 0 sorry/admit/unsafe/custom-axioms/overrides).
1851 public theorems
```

### Deterministic Python replay

```sh
python3 -B -Werror qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py
```

The command exited 0. Its stdout is **64 lines, 3,976 bytes**, including the final newline. SHA-256 is `0cc0f676b6fcb62269e5a1223b54fa8c474a4e46970de17a627bcbab9cc828b4`. [Experiment entry point](../qfn_gqa_tropical_chebyshev_and_dobrushin_experiments.py#L686)

```text
QFN grouped-query attention verification | two KV owners, twelve siblings per owner

Track 38. Tropical softmax, shared reads and tensor cuts
       N  head-rows    omit max   const upper   degree-4 max   cut rank    3sum-apsp ratio
    1024        384    1.238497      0.590668       0.044733        512           3.983951
    4096        384    1.247103      0.590668       0.044733       2048          15.922997
   65536        384    1.249819      0.590668       0.044733      32768         254.358589
  262144        384    1.249955      0.590668       0.044733     131072        1016.616615
  Constant maximum 13557/22952, rounded upward in the table.
  KV reads (incidences/union)  identical 12x, mixed 24/13x, disjoint 1x, flat 12x
  3sum-apsp crossover  256^49971 < 256^50000 < 257^49971
  SWAP 16/16 entries, causal Vandermonde rank 7/7, margin >= 13/153 on 128 signs
PASS  Track 38

Track 39. Chebyshev features, rank and DFT
    B   p    uniform tail    Cheb output err   Taylor output err
  0.5   4       1.716e-05          6.238e-06          7.790e-05
  0.5   8       2.170e-11          9.156e-12          1.524e-09
  0.5  12       4.895e-18          2.220e-16          5.218e-15
  0.5  16       3.331e-25          1.110e-16          1.110e-16
  1.0   4       5.913e-04          2.004e-04          1.913e-03
  1.0   8       1.161e-08          4.799e-09          6.419e-07
  1.0  12       4.139e-14          1.243e-14          3.748e-11
  1.0  16       4.474e-20          1.110e-16          6.661e-16
  2.0   4       2.336e-02          6.246e-03          3.538e-02
  2.0   8       6.751e-06          2.373e-06          1.782e-04
  2.0  12       3.712e-10          9.827e-11          1.633e-07
  2.0  16       6.291e-15          2.276e-15          4.540e-11
  3.0   4       2.367e-01          4.247e-02          1.222e-01
  3.0   8       3.096e-04          1.191e-04          3.248e-03
  3.0  12       8.197e-08          2.224e-08          1.580e-05
  3.0  16       6.839e-12          2.832e-12          2.289e-08
  4.0   4       1.426e+00          1.749e-01          2.814e-01
  4.0   8       5.158e-03          2.160e-03          1.831e-02
  4.0  12       4.055e-06          1.090e-06          2.877e-04
  4.0  16       1.032e-09          4.767e-10          1.344e-06
  Dense Clenshaw vs shared prefix  max output difference 1.11e-15 < 1e-14
  Minimum p=4 weights  B=3 -0.062119, B=4 -0.75412
  B              0.5  1.0  1.5  2.0  2.5  3.0  3.5  4.0
  p for 1e-4 D     4    5    7    8    9   10   11   13
  Shifted Fraction polynomial  144/144 prefix numerator and mass pairs equal
  Trace^2 = rank * Frobenius^2  N=4,8,16,32  ranks 3,7,15,31
  Sylvester-Hadamard  N=4,16,64  ranks 3,15,63  max entry errors 1/2,1/4,1/8
  DFT  16-point zero-padded convolution agrees with all 9 integer coefficients
  Shift w(J)=cos(pi/(n+1))  n=2,4,8,16  0.500000  0.809017  0.939693  0.982973
PASS  Track 39

Track 40. Dobrushin contraction, attention sinks and QJL
  Dobrushin tau_1=1/2 attained on (1, 0, 0), 27 value vectors checked
  alpha   output error   error gain   linear query radius   radius gain
    0.0            1/2           1x                 1/50            1x
    0.5            1/4           2x                 1/25            2x
    0.8           1/10           5x                 1/10            5x
    0.9           1/20          10x                  1/5           10x
  Shared query  12/12 siblings, max error 0.021806 <= (1-alpha_min) D tanh(g/2) = 0.072550
  Rollout tau_1=707/2048 <= product[(1-beta)+beta*tau_1(P)]=25/64
  Rank-1 sink tau_1=0, skip tau_1=1-beta, half-identity plus half-swap tau_1=0
  arXiv:2607.09683  d=2 Rademacher basis mean sqrt(pi/2) > 1 (all four sign rows)
  Printed SQ-QJL mean  2<q,z> - <q,zhat> = 2, target 1, bias +1
  d_2(T,-T) = 2 sqrt(29)/5 > sqrt(2), d_2(T,-tT) tends to sqrt(5)
  1-bit shared sign screen  4/9 keys discarded for 12/12 heads, error bound 32/1041
PASS  Track 40

PASS  Tracks 38, 39 and 40 verified.
```
