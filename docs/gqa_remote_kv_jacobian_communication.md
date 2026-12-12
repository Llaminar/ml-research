# Batch 28 · Track 94 · Remote-KV Jacobian rank and context-parallel GQA

**Complete KV exchange is optimal for prefill under the anchor and query conditions below.** At four QFN ranks and 262,144 tokens the full schedule moves **768 MiB** per KV owner at two bytes per scalar. Contiguous causal prefill needs **384 MiB**. For one-token decode, passing queries and reducing stable softmax states takes **55,584 bytes** at every listed horizon. [Full CP](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L892) · [Causal CP](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L911) · [Decode](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L1003)

## Identifying the remote records

Write $u=q/\sqrt a$, $p_j=\exp(u^\top k_j)/\sum_m\exp(u^\top k_m)$ and $O=\sum_j p_jV_j$. Differentiating the exponential numerator and denominator gives

$$
D_{V_j}O=p_j I_c,\qquad D_{k_j}O[\delta]=p_j(u^\top\delta)(V_j-O).
$$

[Quotient rule](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L74) · [Values](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L137) · [Keys](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L158) · [Central differences](../gqa_remote_kv_jacobian_communication_experiments.py#L42)

**Proposition 4.** For $a\ge2$, $c\ge1$ and $n$ remote records take $t=\lceil n/c\rceil$ known anchors and $n+at$ independently selectable rows seeing them all. Each group has at most $c$ members, distinct basis values and one zero-valued anchor. The first two key coordinates use the circle chart $z(x)=(1-x^2,2x)/(1+x^2)$. Group $h$ starts at $x=h+1$. Remote record $j$ adds $(j+1)/T^2$ to its group's parameter. [Construction](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L404) · [Exact gap](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L245)

* The $n$ probes $T^6 k_j$ give within-group logit gaps of order $T^2$. Exponential decay beats the derivative's polynomial factor. The limiting rows recover the value perturbations. [Decay](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L454) · [Retrieval limit](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L527)
* Each group has $a$ independent directions selecting its center. At scale $T$, division of these rows by $T$ leaves only key derivatives. The $s$ members and anchor have limiting weight $1/(s+1)$. The centered block $I-\mathbf1\mathbf1^\top/(s+1)$ has inverse $I+\mathbf1\mathbf1^\top$. [Directions](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L299) · [Group limit](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L605) · [Inverse](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L174) · [Kronecker injection](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L207)

The limit is injective. Evaluation on a finite basis upgrades pointwise convergence to operator convergence, so the Jacobian has rank **$n(a+c)$ at sufficiently large finite $T$**. [Stability](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L656) · [Witness](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L724) · [Rank](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L764)

## What crosses a rank boundary

Fix local data. Interactive messages can depend on earlier traffic in either direction. If the receiver reads its outputs from $r$ incoming real scalars through differentiable maps, the chain rule bounds the remote Jacobian rank by $r$. The matching protocol transmits every missing KV coordinate. The model charges each point-to-point receipt once, with fixed transcript lengths, local query/output ownership and no initial KV replicas. [Factorization](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L784) · [Rank bound](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L789) · [Row selection and attainment](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L843)

With $N=Pb$ and $t=\lceil n/c\rceil$, require $b\ge t$ and at least $n+at$ available rows. In full CP with $a=c=d$ and $d\mid(P-1)b$, it suffices that $P-1\le d$ and $G\ge2(P-1)$. [Divisibility](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L920) · [Four-horizon check](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L933)

| Prefill schedule | Missing records $n$ | Available rows | Exact aggregate scalars |
|---|---:|---:|---:|
| Ring all-gather or one broadcast tree per shard | $(P-1)b$ | $Gb$ | $(P-1)N(a+c)$ |
| Forward propagation to rank $i$, indexed from zero | $ib$ | $G(b-t)$ | $(P-1)N(a+c)/2$ |

For decode, a public weight cut costs at least $c\,\mathrm{rank}(A)$ scalars. With at least $G$ keys per nonroot shard the generic outgoing bound sums to $(P-1)Gc$. Broadcast $G$ queries, then merge one maximum, one mass and $c$ numerators per query per edge. The cost is $(P-1)G(a+c+2)$. [Cut](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L946) · [Generic rank](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L1557) · [Lower bound](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L964) · [Merge](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L983) · [Cost](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L999) · [Reduction replay](../gqa_remote_kv_jacobian_communication_experiments.py#L217)

For $P=4,G=12,a=c=256$ this gives **9,216** versus **18,504** scalars, a ratio of **2.0078125**. With replicated queries the ratio is **1.0078125**. The [payload table](../gqa_remote_kv_jacobian_communication_experiments.py#L235) uses two-byte KV and queries and four-byte reduction state. These are transport choices. A real scalar lower bound alone gives no FP16 entropy guarantee.

| Tokens | Full anchors | Full probes | Full CP | Causal CP | Pass-Q |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 12 | 6,144 | 12 MiB | 6 MiB | 55,584 B |
| 16,384 | 48 | 24,576 | 48 MiB | 24 MiB | 55,584 B |
| 65,536 | 192 | 98,304 | 192 MiB | 96 MiB | 55,584 B |
| 262,144 | 768 | 393,216 | 768 MiB | 384 MiB | 55,584 B |

## A common finite alphabet for nonlinear attention

Include each receiver's own input in its basis state. Its derivative in **all visible variables** is injective at a witness. A fixed linear left inverse there gives an analytic determinant equal to one at that point. The identity theorem makes its nonzero set dense. Intersecting the open dense conditions gives one joint KV center, even though each receiver uses its own probes. [Observable](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L1135) · [Witness](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L1202) · [Density](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L1086)

If $\|Lv\|\ge\sigma\|v\|$ and $\|DF-L\|\le\sigma/2$ on a convex ball, the mean value theorem on $F-L$ gives $\|F(x)-F(y)\|\ge\lambda\|x-y\|$ for $\lambda=\sigma/2$. Lean uses coordinate maximum norms and allows rectangular derivatives. On the common product grid of $2^B$ symbols per coordinate with spacing $h$, error **strictly below $\lambda h/2$** permits exact local decoding. [Estimate](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L1016) · [Ball](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L1053) · [Grid](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L1284) · [Spacing](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L1301) · [Decoder](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L1031)

In the ATG preprint's notation $D_I(d)$ shares one index of size $d$ among the readers in $I$. The exact table is represented by its basis labels for every grid word. Local bijections on the supported states identify the summands term by term. With $b_s=BN_s(a+c)$, the product-diagonal law gives

$$
Y_{\rm full}\cong D_{[P]}(2^{BN(a+c)}),\qquad
\mathcal P(Y_{\rm full})=BN(a+c)\Delta([P]),
$$

$$
Y_{\rm causal}\cong\bigotimes_s D_{I_s}(2^{b_s}),\qquad
\mathcal P(Y_{\rm causal})=\sum_s b_s\Delta(I_s),\quad I_s=\{i:i\ge s\}.
$$

Lean evaluates the binary diagonal law with $\Delta$ supplied by the placement. The balanced compulsory bit counts are $(P-1)BN(a+c)$ and half that, respectively. [Relabeling](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L1368) · [Single index](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L1393) · [Spectra](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L1421) · [Approximate transcripts](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L1477) · [Counting](../MLResearch/GQARemoteKVJacobianAndCommunication.lean#L1462)

**Scope.** This is a worst-case local grid with unrestricted real prepared Q, K and V. The proof gives no uniform conditioning or global inversion guarantee for ordinary FP16 QFN activations.

## Reproduction

The [rational construction](../gqa_remote_kv_jacobian_communication_experiments.py#L70) uses $T=10$ for the seven rank checks. Clearing squared softmax denominators makes each minor a Laurent polynomial in $e^{1/L}$, with $L$ a common logit denominator. The script substitutes $4^{s\bmod 500000003}$ for $e^s$ modulo $1000000007$. All required denominators are invertible. A nonzero minor after substitution proves the polynomial is nonzero, and $e^{1/L}$ is transcendental. [Specialization](../gqa_remote_kv_jacobian_communication_experiments.py#L106) · [Pivoted elimination](../gqa_remote_kv_jacobian_communication_experiments.py#L126) · [Assertions](../gqa_remote_kv_jacobian_communication_experiments.py#L147)

| $(n,a,c)$ | (2,2,1) | (3,2,2) | (8,3,4) | (11,5,3) | (12,4,4) | (13,7,6) | (20,2,3) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rank | 6 | 12 | 56 | 88 | 96 | 169 | 100 |

Maximum derivative discrepancies were $2.37\times10^{-11}$ for keys and $1.02\times10^{-11}$ for values. The [grid experiment](../gqa_remote_kv_jacobian_communication_experiments.py#L178) recovered **256/256** noisy words at $(n,a,c)=(2,2,2)$, $T=3$, $B=1$. The minimum sampled output/input distance ratio was 0.3708881. The inverse-norm estimate used a more conservative $\lambda=0.005909643$ and $h\approx8.00\times10^{-10}$.

The 32 public theorems passed the repository gate with the module temporarily imported in the umbrella. For a standalone replay with the existing build dependencies, run

```sh
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/GQARemoteKVJacobianAndCommunication.lean
python3 gqa_remote_kv_jacobian_communication_experiments.py
```
