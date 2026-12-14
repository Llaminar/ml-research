# Recall cuts and causal graph codes

[Track 108, Batch 32](../MLResearch/ATGRecallCutSeparation.lean) formalizes the finite and real linear algebra of the recall separation in `MLResearch.ATGRecallCutSeparation`. The theorem names below are relative to that namespace. Write $k=|K|$, $c=|C|$ and $q_0=|\Sigma|$. All prices use base-two logarithms. Positions start at zero, so cut $j$ separates $[0,j)$ from $[j,N)$.

## Exact service and the cost of approximation

For the open-loop service of the codesign report §2.2, the assignment $x:K\to C\to\Sigma$ determines the entire suffix $x\circ\pi$. Row $x$ of the one-hot table has its unit entry in column $x\circ\pi$. The table has $q_0^{kc}$ rows. The real coordinate response has only $kc$ rows.

| Lean theorem | Mathematical statement |
| --- | --- |
| `service_invertible`, `service_rank` | The inverse permutation undoes the service. Its rank is $q_0^{kc}$, hence the cut price is $kc\log_2 q_0$ for $q_0\ge1$. |
| `state_card_ge`, `state_width_ge` | Exact decoding forces the encoder to be injective. Thus $\lvert S\rvert\ge q_0^{kc}$, and $S=\Sigma^s$ implies $s\ge kc$ when $q_0\ge2$. A singleton alphabet has no such width constraint. |
| `linear_state_width_ge` | In standard bases, $DE=P$ with inner dimension $s$ implies $kc=\operatorname{rank}P\le s$ for any permutation of the $K\times C$ coordinates. |

ATG §2, Theorem 2.1 (`thm:robust-cut-rank`), isolates an identity block and bounds the rank of its perturbation. The results here prove the **ordinary Frobenius error** step directly. The further bound in that theorem for a quantized matrix plus a divisible error has additional hypotheses and a different coefficient.

For $X\in\mathbb R^{r\times r}$ let $P$ project orthogonally onto its column space. The exact certificate is

$$
\|X-I\|_F^2
= r-\operatorname{rank}X+\|X-P\|_F^2.
$$

| Lean theorem | Mathematical statement |
| --- | --- |
| `projection_certificate` | $P^\top=P$, $P^2=P$, $PX=X$ and $\operatorname{tr}P=\operatorname{rank}X$. |
| `identity_residual` | Expanding the Frobenius squares as traces gives the displayed identity, including $r=0$. |
| `robust_identity_rank`, `robust_permutation_rank` | For $U=I$ or any permutation matrix, $\operatorname{rank}X\le s$ and $\lVert X-U\rVert_F^2\le\delta^2 r$ imply $s\ge(1-\delta^2)r$. Inverse row permutation preserves rank and squared error. |
| `truncation_exact` | Keeping any $s$ diagonal entries has rank $s$ and squared error $r-s=(1-s/r)r$ for $r>0$. The empty matrix has zero error. |
| `robust_service_capacity` | Factoring the approximate table through $q_0^s$ coordinates gives $q_0^s\ge(1-\delta^2)q_0^{kc}$. |

For report §1.1, equation (1), take $Y\ne0$ and $\|X-Y\|\le\delta\|Y\|$ with $0\le\delta<1$. Vectorizing a real tensor gives the required inner product space. With $\gamma=|\langle X,Y\rangle|/(\|X\|\|Y\|)$, `gammaSq` denotes $\gamma^2$.

| Lean theorem | Mathematical statement |
| --- | --- |
| `projection_cosine` | Removing the component of the residual parallel to $X$ gives $\gamma^2>0$ and $1-\gamma^2\le\delta^2$. |
| `correlation_deficit` | Given $\Delta\ge0$ and the explicit ATG §8 hypothesis `correlation_lower`, $\mathcal P(X)+\Delta\log_2(\gamma^{-2})\ge w$, one gets $\mathcal P(X)\ge w+\Delta\log_2(1-\delta^2)$. |

The hypothesis is the single-test inequality of `modular:thm:hyperedge` (A2381–2393). At two sites one unit apart, substituting $\mathcal P(X)=\log_2\operatorname{rank}X$, $w=\log_2 r$ and $\Delta=1$ yields the log-rank deficit. The matrix results above require no spectral hypothesis.

## Finite-field graph codes and line cuts

For the split in report §1.2, let $u\in F^m$, $v\in F^n$ and $q_0=|F|$. The code pairs inputs with outputs on each side of the cut,

$$
\big((u,A_{11}u),(v,A_{21}u+A_{22}v)\big).
$$

The upper-right block vanishes. Both strictly and weakly causal maps satisfy this condition. Put $d=\operatorname{rank}A_{21}$.

| Lean theorem | Mathematical statement |
| --- | --- |
| `graph_card`, `prefix_graph_card` | The graph preserves both inputs, giving $q_0^{m+n}$ words. The prefix preserves exactly $u$, giving $q_0^m$ projected words. |
| `suffix_graph_card` | The equivalence `suffixEquiv` sends $(v,y)$ to $(v,y-A_{22}v)\in F^n\times\operatorname{im}A_{21}$. Adding back the local response inverts it. The suffix has $q_0^{n+d}$ words. |
| `graph_cut_states`, `graph_cut_bits` | For graph code $G$, the Appendix A quotient $\lvert\pi_{\rm pre}G\rvert\,\lvert\pi_{\rm suf}G\rvert/\lvert G\rvert$ equals $q_0^d$. Its logarithm is $d\log_2 q_0$. |
| `prefix_price` | Given the unit-line evaluation `line_cut`, summing over $1\le j<N$ yields equation (2), $w=(\log_2 q_0)\sum_j\operatorname{rank}A_{>j,\le j}$ in the report’s one-based block notation. |
| `scan_factorization`, `scan_rank_one` | In one-based coordinates $i\le j<t$, $\rho^{t-i}\lambda=(\rho^{t-j}\lambda)\rho^{j-i}$. The outer product has rank one on every nonempty split when $\rho\lambda\ne0$. |
| `full_rank_sum` | The saturated rectangular profile sums to $\sum_{j=1}^{N-1}\min(j,N-j)=\lfloor N^2/4\rfloor$. Increasing $N$ by two adds $N+1$. |

ATG Appendix A (`thm:code-cut`, A7023–7045) identifies the quotient with flattening rank and supplies the Gaussian cut formula. The formalization evaluates the finite quotient and makes the passage from a line price to a sum of cut logarithms an explicit premise. The split maps in `prefix_price` can be supplied separately at each cut.

## Most-recent-successor routing

The controller in report §§2.1–2.2 reads the table before updating it. A hit at $t$ uses $\pi(t)=r+1$ for the last earlier occurrence $r$ of $x_t$, provided $r+1<t$. On a miss, `source` returns $t$ as a sentinel excluded from `hits`. Only the first $N$ entries of the stream are used.

| Lean theorem | Mathematical statement |
| --- | --- |
| `lastSeen_spec` | The table contains $r$ exactly when $r<t$, the ID matches and no later position before $t$ has that ID. |
| `source_spec`, `source_strict` | The hit criterion is necessary and sufficient. Every routed successor lies strictly in the past. First occurrences and adjacent repeats miss. |
| `source_injective` | Equal sources would give the same previous occurrence. The earlier of two different requests would then intervene before the later one. |
| `crossing_sum` | For $b_j=\#\{t\text{ hit}:\pi(t)<j\le t\}$, counting incidences gives $\sum_j b_j=D=\sum_{t\text{ hit}}(t-\pi(t))$. |
| `vocabulary_bound` | Intervals for one ID have disjoint cut sets, so each ID contributes at most one route per cut. Thus $D\le \lvert V\rvert(N-1)$ with natural subtraction. |
| `cycle_distance` | For $x_t=t\bmod J$, $J\ge2$, the exact distance is $\max(N-J,0)(J-1)$. |
| `service_wire_price` | Summing the given per-cut price $(s+cb_j)\log_2 q_0$ gives equation (3), $w_{\rm service}=(\log_2 q_0)(s(N-1)+cD)$. |

Equation (3) prices independent scan and follower coordinates conditional on fixed IDs. It excludes construction of the plan. The nonlinear choice of addresses is outside the linear graph code.

## Layer depth and loss of key binding

| Lean theorem | Mathematical statement |
| --- | --- |
| `causal_composition` | For two block lower triangular Jacobians, the crossing block is $C_2A_1+D_2C_1$. Its rank is at most $\operatorname{rank}C_2+\operatorname{rank}C_1$. |
| `stack_rank_sum` | The recursively composed blocks equal the ordered matrix product. Their crossing rank is bounded by the sum of individual crossing ranks, including the empty stack. |
| `depth_bound` | With each rank at most $r>0$, the total is at most $Lr$. A required rank $R$ forces $L\ge\lceil R/r\rceil$. |

Report §7.1 conditions this Jacobian argument on fixed controls. For the binary variant of the recall task in §5.1, represent the independent fair payloads by the set of keys carrying one. A `KeyBlind` prediction is invariant under every permutation of that set across keys, with the query held fixed. This restriction is essential. The report’s measured language uses four payload IDs and teacher forcing. The following optima concern binary assignments with no additional binding information.

| Lean theorem | Mathematical statement |
| --- | --- |
| `key_blind_token` | For a fixed key, $k>0$, majority attains $2^{-k}\sum_{j=0}^k\binom{k}{j}\max(j,k-j)/k$. Every invariant predictor has at most this accuracy. |
| `key_blind_sequence` | Each weight class permits one correct complete assignment. Selecting one representative per class attains $\sum_{j=0}^k\binom{k}{j}/(2^k\binom{k}{j})=(k+1)/2^k$, also for $k=0$. |
| `eight_key_accuracies` | At $k=8$ the token optimum is $163/256=0.63671875$ and the complete-assignment optimum is $9/256$. |

**Proof dependencies.** `perm_inverse` verifies matrix inversion. `frob_sq` and `frob_trace` convert the norm to entries and trace. `hit_witness` and `intervals_ordered` recover and order the previous occurrences. `rank_sum_le` bounds the dimension of a sum of images. `weight_exists` and `representative_card` construct weight representatives. `by_weight` groups the uniform sample space into permutation orbits, `token_class` counts successes in each orbit by erasing the query key, and `token_score` weights those counts.

## Reproduction

```sh
lake build --wfail MLResearch.ATGRecallCutSeparation
lake env lean --trust=0 -DwarningAsError=true MLResearch/ATGRecallCutSeparation.lean
python3 -B -Werror atg_recall_cut_separation_experiments.py
```

The [independent checks](../atg_recall_cut_separation_experiments.py) use rational projections, prime-field elimination, graph enumeration, raw-token traces, block products and exhaustive invariant binary decisions. Only logarithm comparisons use floating point.
