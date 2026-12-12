# Batch 28 · Track 92 · Placed GQA tensors and shared labels

**The four-linear coefficient tensor has CP rank and border rank $GMNd_kd_v$.** Grouping queries with outputs and keys with values leaves spatial weight $\|x_Q-x_K\|\log_2(d_kd_v)$, independent of context length. Sending the sufficient statistic can still take $d_kd_v$ scalar words. Neither quantity predicts GPU time. [Ranks](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L122) · [Placement](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L310)

**QFN prefill switches at 139 tokens.** For dense, unnormalized linear attention with 12 heads and $d_k=d_v=256$, building $K^\top V$ first then costs fewer classical FLOPs. **NO-GO for rebuilding it at every decode step.** With 12 query rows a leading-order win at some context length requires $d<24$. Maintaining a statistic incrementally changes the accounting. Softmax changes the operator. [Prefill](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L175) · [Decode](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L193)

## One KV owner

Write $L=GM$, $a=d_k$, $c=d_v$ and use base-two logs. Testing scores against a third matrix gives the rectangular matrix multiplication tensor $\langle L,a,N\rangle$. Testing $(QK^\top)V$ against $Z$ gives four independent equalities in graph order.

$$
T_{\rm lin}=D_{QK}(a)\otimes D_{KV}(N)\otimes D_{VZ}(c)\otimes D_{ZQ}(L).
$$

For placed sites at distances $d_{uv}$, its weight is $d_{QK}\log a+d_{KV}\log N+d_{VZ}\log c+d_{ZQ}\log L$. [Score coefficients](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L41) · [Score weight](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L296) · [Cycle coefficients](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L61) · [Cycle weight](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L302)

**ATG is conditional.** [Flat](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L281) takes additivity on independent labels and $\mathcal P(D_I(d))=\Delta(I)\log d$ as inputs. [Spectrum](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L352) takes monotonicity under local coordinate projections and a branch-sum bound. The placement hypotheses identify locally padded or permuted copies with the corresponding labels. Module A does not construct a global spectral flat.

**Separated heads share numerical operands.** Each padded branch has the four-cycle weight $w_g$ with $M$ rows. Project one query leg onto its active block to isolate that head. For the sum on the full site set $S$,

$$
\max_g w_g\le\mathcal P(T_{\rm sep})\le\max_g w_g+\Delta(S)\log G.
$$

A readable global head tag would be an extra input to the model. Ordinary GQA gives no reason to charge a common $(G+1)$-party diagonal. [Inactive coordinates](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L366) · [Sum bound](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L391)

## Rank versus arithmetic

The alternating flattening sends $((i,\alpha),(j,\beta))$ to $((j,\alpha),(i,\beta))$. Permute the columns and the whole matrix is the identity. Each CP term contributes at most one matrix rank. The coordinate expansion attains $LaNc$, and continuity keeps the reordered determinant nonzero along the tail of every converging sequence. The constant sequence attains the border bound. [Bijection](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L76) · [Permutation rank](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L95) · [Border proof](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L138) · [Rational checks](../gqa_placed_tensors_shared_labels_experiments.py#L34)

A circuit can reuse intermediate products. Counting one multiply and one add as two FLOPs gives $F_1=LN(2a-1)+Lc(2N-1)$ for scores first and $F_2=ac(2N-1)+Lc(2a-1)$ for the statistic first. The leading comparison is $ac(N+L)<LN(a+c)$. [Counts](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L162) · [Crossover](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L169) · [Replay](../gqa_placed_tensors_shared_labels_experiments.py#L59)

| QFN case | $F_1$ | $F_2$ |
|---|---:|---:|
| Prefill, $N=138$ | 233,360,208 | 234,653,696 |
| Prefill, $N=139$ | 236,757,588 | 236,354,560 |
| Decode, $N=131072$ | 1,609,036,800 | 17,181,373,440 |

**Quadratic features cost 32.5 MiB per KV owner.** The multinomial lift replaces $a$ in the four-cycle by $r_p=\binom{a+p-1}{p}$ for homogeneous degree $p$. At $a=256$, $r_2=32{,}896$. Including the constant and linear terms gives $R_2=33{,}153$. With 256 numerator lanes and one denominator, $R_2\cdot257=8{,}520{,}321$ FP32 scalars, or 32.502445 MiB. This counts the dense lifted state. The original feature map is nonlinear. [Stars and bars](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L208) · [Lift](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L214) · [Arithmetic](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L225) · [Enumeration](../gqa_placed_tensors_shared_labels_experiments.py#L76)

## Where a shared diagonal really occurs

For fixed retrieval $\pi$, the numerical map $V\mapsto(V_{\pi(i)})_i$ has rank $c|\operatorname{im}\pi|$. Repeated requests repeat rows. For the finite operator table, group repeated requests at one output site. Each used record has a source $s_j$, requesting sites $H_j$ and a $2^{Bc}$-symbol alphabet. The table factors into $D_{\{s_j\}\cup H_j}(2^{Bc})$ over used records, with weight $Bc\sum_{j:H_j\ne\varnothing}\Delta(\{s_j\}\cup H_j)$. Unused records impose no equality. [Linear range](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L244) · [Table factorization](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L325) · [4,096 entries](../gqa_placed_tensors_shared_labels_experiments.py#L96)

## Identical cuts, different spectral values

Take $k,d\ge3$. The generalized little CW tensor has one star at any one site or one matching color at any two sites, with vacuum elsewhere. There are $d-2$ colors. On either side of an arbitrary cut, the columns are vacuum, the internal CW tensor and the single-color excitations. A single chosen site on either side supplies a permutation minor. Both $U_{k,d}$ and $D_S(d)$ have **rank $d$ on every nontrivial cut**. Exact Gaussian elimination checked 224 cases across $k=3,4,5,6$ and $d=3,4,5,7$ for each tensor. [Construction](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L448) · [Cut expansion](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L498) · [CW rank](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L539) · [Diagonal rank](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L551) · [All cuts](../gqa_placed_tensors_shared_labels_experiments.py#L144)

Pinning spectators to vacuum leaves a permuted diagonal on a farthest pair. Conversely, each pair branch carries only $d-2$ colors. With $D=\operatorname{diam}(S)>0$,

$$
D\log d\le\mathcal P(U_{k,d})\le D\log(d-2)+\Delta(S)\log\left(\binom{k}{2}+k\right).
$$

The diagonal costs $\Delta(S)\log d$. At fixed placement its ratio to the CW value tends to $\Delta(S)/D$. For a regular rim the half-perimeter formula gives $n\sin(\pi/(2n))$ with $n=G/2$ for even $G$ and $n=G$ for odd $G$. Lean bounds this expression between 1 and $\pi/2$. [Upper](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L608) · [Lower](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L647) · [Limit](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L685) · [Polygon bound](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L730)

## A central hub still needs wires

For one product of wires with endpoints confined to a hub and a regular rim, assume each singleton cut carries at least $b_0$ bits. Put $s=\sin(\pi/G)$. Pricing each rim cut at $Rs$ and the hub at $R(1-s)$ charges each edge at most its Euclidean length. Summing gives $C_{\rm wire}\ge R[1+(G-1)s]b_0$. [Euclidean lengths](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L780) · [Prices](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L806) · [Dual proof](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L846)

| Twelve rim sites and a hub | Per $Rb_0$ |
|---|---:|
| Diameter | 2 |
| ATG half-perimeter | 3.105828541 |
| Singleton wire lower bound | 3.847009496 |
| Terminal-only multicast tree | 6.694018992 |

The hub lies inside the hull. It adds no perimeter but must participate in the wire network. The ATG ratio is **1.552914271**. Lean certifies the strict gap and evaluates the one-spoke, eleven-chord tree formula. Python separately computes a minimum spanning tree from the coordinates. Extra relays change the model. These numbers give no bandwidth or latency guarantee. [Certified intervals](../MLResearch/GQAPlacedTensorsAndSharedLabels.lean#L875) · [Tree](../gqa_placed_tensors_shared_labels_experiments.py#L160) · [Geometry](../gqa_placed_tensors_shared_labels_experiments.py#L174)

## Reproduction

All 28 public theorems passed the trust-zero gate with a temporary umbrella import. The [audit](../scripts/Audit.lean) requires that import for a full rerun. The delivered umbrella is unchanged. Standalone checks use the existing Mathlib build and Python 3.10+ with only the standard library.

```sh
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/GQAPlacedTensorsAndSharedLabels.lean
python3 gqa_placed_tensors_shared_labels_experiments.py
```
