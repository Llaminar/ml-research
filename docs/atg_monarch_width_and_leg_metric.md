# Track 110 · Monarch width and the LegOpt metric

A single Monarch branch can have full rank and strictly positive entries.
Fixing the input block and output lane always gives a slice of rank at most one.
The same block sizes that reduce forward arithmetic also determine the cost
of solving the LegOpt metric.

[Lean proofs](../MLResearch/ATGMonarchWidthAndLegMetric.lean) ·
[Independent checks](../atg_monarch_width_and_leg_metric_experiments.py)

The 36 public theorems live in `MLResearch.ATGMonarchWidthAndLegMetric`.
The five private lemmas are marked below. The results implement the
`MonarchGram.lean` blueprint in §8 of the Chord v2 report.

## Width and expressivity · §§2.3–2.4, Theorem 2

For $h=ab$, `blockA` acts within each input block $i$. After `swap` exchanges
the axes, `blockB` acts within each lane $k$. Restoring the original grid
order gives `monarchMat`. Each output-input pair has just one intermediate
coordinate $(i,k)$.

| Lean result | Consequence |
|---|---|
| `monarch_entry` | $M_{rk,ij}=B^{(k)}_{ri}A^{(i)}_{kj}$ by summing over the grid. |
| `width_counts` | Each branch stores $ab^2+ba^2=h(a+b)$ coefficients and executes that many MACs per vector. The two branches together use $2h(a+b)$ MACs, or $4h(a+b)$ scalar operations. |
| `width_balance` | $(a+b)^2\ge4h$ and $a+b\ge2\sqrt h$, with equality exactly when $a=b$. The balanced branch costs $2h^{3/2}$ MACs. |
| `monarch_isUnit_iff` | The determinant factors into the two products of block determinants. Every block must be invertible, and this suffices. |
| `blocks_cancel` (private), `monarch_inverse` | Cancel each block with its inverse. Undo the $B$ stage first, then the $A$ stage. |
| `J_inverse`, `positive_full_rank` | For $P=\mathbf1\mathbf1^\top$ of order $m$, $(I+P)^{-1}=I-P/(m+1)$. Using $I+P$ in every block gives rank $h$ and every coefficient at least one. |
| `deficient_not_unit` | Rank below $h$ precludes invertibility of the whole map. A low-rank update to an invertible base can preserve invertibility. |
| `slice_minor`, `no_identity_slice` | With $i,k$ fixed, the $r,j$ slice is an outer product. All $2\times2$ minors vanish. For $a,b\ge2$ no two rows and columns of the slice can form the identity matrix. |

## Damped right metric · §3.2, benchmark lines 478–542

Each square leg of order $k>0$ has its own state, initially $S=0$. On steps
$1,5,9,\ldots$ the benchmark uses the moment-normalized direction $U$ to update

$$
S\gets0.85S+0.15\,U^\top U/k,\qquad Q=I+S.
$$

Other steps reuse the factor. Write $\langle X,Y\rangle_F=\operatorname{tr}(XY^\top)$,
$P=UQ^{-1}$ and $\Phi(D)=\operatorname{tr}(DQD^\top)/2-\langle U,D\rangle_F$.
All matrix norms in this section are Frobenius norms.

| Lean result | Guarantee |
|---|---|
| `refresh_psd`, `ema_psd` | One refresh preserves positive semidefiniteness. Induction permits any Boolean refresh schedule, including stale steps. |
| `damped_metric`, `damped_eigenvalues` | $Q$ is positive definite and invertible, $x^\top Qx>0$ for nonzero $x$, and every eigenvalue is at least one. |
| `frobenius_sq`, `trace_cauchy`, `trace_coercive` | The trace pairing gives the squared norm and satisfies Cauchy–Schwarz. If $Q\succeq cI$, then $\operatorname{tr}(XQX^\top)\ge c\lVert X\rVert_F^2$. |
| `solve_gap`, `unique_minimum` | For any $Q\succ0$, $PQ=U$ and $\Phi(D)-\Phi(P)=\operatorname{tr}((D-P)Q(D-P)^\top)/2$. The gap is strictly positive for $D\ne P$. |
| `damped_gap` | $Q=I+S$ gives the stronger lower bound $\lVert D-P\rVert_F^2/2$. Positive definiteness alone would allow $Q=I/2$. |
| `shifted_pd`, `right_solve_bound` (private), `solve_contraction` | For $Q\succeq cI$ with $c>0$, the metric is positive definite and $c\lVert P\rVert_F^2\le\langle U,P\rangle_F\le\lVert U\rVert_F\lVert P\rVert_F$. LegOpt has $c=1$. |
| `inverse_stability` | Factor $Q_1^{-1}-Q_2^{-1}=Q_1^{-1}(Q_2-Q_1)Q_2^{-1}$. Two solve bounds give $\lVert Q_1-Q_2\rVert_F/c^2$ when both metrics dominate $cI$, $c>0$. |
| `cap_norm`, `cap_support` (private), `cap_nonexpansive` | $C(D)=D/\max(1,\lVert D\rVert_F/k)$ has norm $\min(\lVert D\rVert_F,k)$. The projection inequality $\langle D-C(D),Y-C(D)\rangle_F\le0$ for feasible $Y$ yields pairwise nonexpansiveness. |
| `weight_bound` | For $\lambda>0$ and $0<\lambda\gamma<1$, $W^+=(1-\lambda\gamma)W-\gamma C(D)$ preserves the bound $\max(\lVert W_0\rVert_F,k/\lambda)$ by induction. |

## Exact optimizer arithmetic · §4.1, benchmark lines 676–680

The counts below are additional to AdamW. Each multiply, addition, subtraction,
division and square root costs one. The final elementwise scaling replaces
AdamW's learning-rate multiply. Comparisons and layout permutations are free
in this arithmetic model.

| Lean result | Count per square block |
|---|---|
| `solve_ops_exact` | At index $i$ the two substitutions use $2i+1$ and $2(k-i-1)+1$ operations per row. Summing, accumulating the squared norm and computing the scale gives $A_k=2k^3+2k^2+3$. |
| `triangle_exact`, `cholInner_exact` | The lower triangle has $k(k+1)/2$ roots or divisions. Earlier columns contribute $\sum_{i<k}\sum_{j\le i}2j=(k-1)k(k+1)/3$. Both divisions are exact in $\mathbb N$. |
| `refresh_ops_exact` | The full Gram and EMA add $k^2(2k+4)$ operations, diagonal damping adds $k$, giving $R_k=k^2(2k+4)+k+k(k+1)/2+(k-1)k(k+1)/3$. |

`cubic_sum` gives $ab^3+ba^3=h(a^2+b^2)=2h^2+h(a-b)^2$ per branch.
One layer pays $2(aA_b+bA_a)$ every step and $2(aR_b+bR_a)$ on refreshes.
Balanced blocks thus require $\Theta(h^2)$ optimizer arithmetic per layer,
even though their forward MAC count scales as $\Theta(h^{3/2})$.

## Conditional convergence · §3.3, Theorem 4

`quadratic_contraction` proves the scalar spectral estimate for $0<m\le M$.
With $\kappa_e=M/m$, $\gamma=2/(M+m)$ and $\rho=(\kappa_e-1)/(\kappa_e+1)$,
the multiplier $1-\gamma z$ stays in $[-\rho,\rho]$ on $[m,M]$ and attains
both endpoints. `minimax_rate` proves that every constant step has worst
endpoint magnitude at least $\rho$. For a diagonalized fixed quadratic with
tight endpoints, squaring the mode amplitudes gives worst relative gap
$\rho^{2t}$. Applying this estimate to changing metrics requires a common
error norm and uniform spectral bounds.

`geometric_floor` takes the one-step estimate $r_{t+1}\le\rho r_t+\gamma\delta$
as a hypothesis for $0\le\rho<1$. With $F=\gamma\delta/(1-\rho)$ it gives
$r_t\le F+\rho^t(r_0-F)$. For $F<g<r_0$ and $0<\rho<1$, `hitting_time`
identifies the **first crossing of the upper bound**, hence a sufficient time
for the actual sequence,

$$
T=\left\lceil\frac{\log((r_0-F)/(g-F))}{\log(1/\rho)}\right\rceil.
$$

When $\rho=0$ one step suffices. The estimate gives no guarantee below $F$.

`pl_contraction` works in a real inner product space. Let $g=\nabla f(x)$,
$v=Q_t^{-1}g$, $d=-\gamma(v+e)$ and $G=f(x)-f_*$. Assume the smooth upper
bound along $d$, $\lVert g\rVert^2\ge2\mu G$,
$\langle g,v\rangle\ge l\lVert g\rVert^2$, $\lVert v\rVert\le u\lVert g\rVert$
and $\lVert e\rVert\le E$. For positive $l,u,L$ and $0\le\gamma\le l/(4Lu^2)$,

$$
G^+\le(1-\gamma l\mu)G+\gamma(1/l+L\gamma)E^2.
$$

For $0\le1-\gamma l\mu<1$ the same comparison gives floor
$(1/l+L\gamma)E^2/(l\mu)$. Applying this to LegOpt requires a bound on the
whole direction error, including momentum, normalization, clipping, decay
and stale factors. Gram positivity alone supplies no task-curvature estimate.

`corrected_limit` (private) proves that a vanishing input drives a
bias-corrected EMA to zero for $0\le\beta<1$. `adamw_obstruction` applies it
to both moments on $(x-a)^2/2$. Convergence to $a\ne0$ would make the adaptive
term vanish for positive denominator offset, while constant positive step
and decay leave displacement $-\gamma\lambda a\ne0$. A transient hit remains possible.

## Reproduction

```bash
lake build --wfail MLResearch.ATGMonarchWidthAndLegMetric
lake env lean --trust=0 -DwarningAsError=true MLResearch/ATGMonarchWidthAndLegMetric.lean
python3 -B -Werror atg_monarch_width_and_leg_metric_experiments.py
```

The Python 3.10 standard-library suite uses rational elimination and Schur
complements for exact matrix checks. It counts executed Cholesky and solve
operations on selected positive orders through 32 and checks integer loop
sums for $0\le k\le100$. Binary64 simulations cover stale factors, clipping,
decay, rotating metrics, a nonquadratic PL objective and AdamW. The limit
and universal claims come from Lean.
