# Joint spacetime scaling for Chord v2

Track 111 · Batch 32 · [Lean proofs](../MLResearch/ATGJointSpacetimeScaling.lean) · [Exact Python checks](../atg_joint_spacetime_scaling_experiments.py)

**Checkpointing changes the milestone.** At $N=2^{20}$ and $d=8192$, streamed AdamW uses 2,306.71 times Chord’s step work and 194.53 times its peak slots. Layer checkpointing raises the work ratio to 2,976.27 and lowers the peak ratio to 29.06. This peak alone rules out a joint 100× gain at any stopping time. Along a balanced family with growing depth, both gains eventually exceed every fixed target even against this schedule.

The 36 public theorems live in `MLResearch.ATGJointSpacetimeScaling`. They price the specified schedules in *Chord v2*, §§1.3, 2.1, 4 and 6. A work unit is a counted scalar operation. Peak counts simultaneously live scalar or index slots. Fold counts word-distance for cached activations. Only the time-to-target comparison assumes matched capability.

## Layer clocks and sequence cuts

| Lean theorem | Identity and interpretation |
|---|---|
| `sum_odd_fold` | Forward layer $i$ and its reverse are $2L-1-2i$ ticks apart for $0\le i<L$. Summing gives $L^2$, hence $D_0L^2$ for $D_0$ saved words per layer. |
| `sum_turn_fold` | A two-tick turn gives $\sum_{i<L}2(L-i)=L(L+1)$. |
| `prefix_sum`, `cross_cut_sum` | Summing $j$ and $\min(j,N-j)$ for $0\le j<N$ gives $N(N-1)/2$ and $\lfloor N^2/4\rfloor$. The first uses `twice_prefix`. |
| `dyadic_edges`, `dyadic_span` | For $N=2^p$, $p\ge1$, the two Blelloch sweeps use $E=2N-2-p$ edges with total span $D=N(p-1)+1$. |
| `span_overhead` | $D/(N-1)=p-1+p/(N-1)$. The excess over a serial scan is $N(p-2)+2>0$ for $p\ge2$. |

Removing stride one deletes $2^p$ upward and $2^p-1$ downward edges at length $2^{p+1}$. Each remaining edge spans twice its distance in the smaller tree. Thus $E_{p+1}=E_p+2^{p+1}-1$ and $D_{p+1}=2D_p+2^{p+1}-1$, starting at zero. The verifier also executes the $2p-1$ stages.

## Four training schedules

For batch size $B$, feed-forward width $f$ and $H_q$ query heads, write $m=BN$, $t=md$, $E_p=BH_qN(N+1)/2$, $q=\min(m,\mathrm{chunk})$. The shared head charges

$$
C_{\rm LM}=m(6Vd+6V+10+9d)+\lceil m/\mathrm{chunk}\rceil dV+2,
\qquad H_*=3t+m+qV.
$$

`Shape.dense` and `Shape.chord` implement the benchmark’s `ledger` and `opt_counts` (lines 676–734). $F,B'$ denote one layer’s forward and reverse work before replay or reconstruction. Dense reconstruction costs $Z=E_p(2d/H_q+5)$. Put $D_m=m(6d+f+2)+E_p$ and $D_s=m(6d+f+2)+2mH_q$.

| Schedule | Layer work | Cached fold | Optimizer slots $J$ |
|---|---|---|---|
| Materialized GD or AdamW | $F+B'$ | $L^2D_m$ | $0$ or $2P_D$ |
| Streamed AdamW | $F+B'+Z$ | $L^2D_s$ | $2P_D$ |
| Streamed with layer checkpoints | $2F+B'+Z$ | $L^2t$ | $2P_D$ |
| Chord LegOpt | $2F+B'$ | $t$ | $2P_A+2LW_A$ |

$P_D$ and $P_A$ count trainable parameters, including $2Vd$ untied embedding and output entries. Dense layers use $4d^2+2df$ matrix entries plus per-head buckets. For Chord, $h=d/2=ab$, $c=\lfloor h/2\rfloor$ and $s=h-c$. A layer holds $W_A=2h(a+b)$ matrix entries, $2s$ scan parameters and, when $c>0$, $2V$ gates.

Each normal step costs $C_{\rm LM}+L\,C_{\rm layer}+C_{\rm opt}$. Peak is $2P+J+2m+C_{\rm live}$. The dense cache adds the larger of reverse scratch and $H_*$ to the full tape. Checkpointing takes the maximum of the head phase and the replay phase with one reconstructed tape. Chord retains the plan and takes the maximum over table construction, the head and reverse scratch. Its unit bridge fold excludes plan traffic, optimizer history and replay edges.

- `dense_positive` and `chord_positive` establish positive work, peak and fold, including positive LegOpt refresh work. `dense_cost_order` proves the GD to AdamW increase and the exact $LZ$ and $LF$ increments.
- `stream_peak_le` uses $E_p\ge2mH_q$ and $f\ge2d$ so the extra row workspace fits. `checkpoint_fold_ratio` proves the exact $L^2$ quotient. `chord_hit_monotone` proves that more hits weakly increase work while preserving peak.
- GD costs $2P$ and AdamW costs $15P+8$. LegOpt adds $2L(aA_b+bA_a)$ every step and $R_A=2L(aR_b+bR_a)$ on steps $1,1+\tau,\ldots$, with $A_k=2k^3+2k^2+3$ and $R_k=k^2(2k+4)+k+k(k+1)/2+(k-1)k(k+1)/3$. For fixed normal cost $C_A$, `Ledger.run` charges $TC_A+\lceil T/\tau\rceil R_A$. `complete_periods` gives the exact work ratio $\tau C_D/(\tau C_A+R_A)$ over complete periods.

## When both exponents fall

`Balanced` fixes $B=1$, $d=64H_q=2a^2>0$, $b=a$, $f=4d$, $N=2^p$, $L>0$, $K\le N$ hits, $V\le32768$ and at most 128 buckets per head. The chunk and refresh period can be any positive integers. For each resource $X$ and leading term $U$, the following theorems prove $U/128\le X\le3{,}000{,}000\,U$. Chord step work here is the mean over a period.

| Bound | Leading term $U$ | Exponent for $N\asymp d^\nu$, $L\asymp d^\ell$ |
|---|---|---|
| `dense_step_bounds`, all dense modes | $L\max(Nd^2,N^2d)$ | $\ell+\max(\nu+2,2\nu+1)$ |
| `chord_step_bounds` | $L\max(Nda,d^2)$ | $\ell+\max(\nu+3/2,2)$ |
| `dense_peak_bounds`, materialized | $L\max(d^2,N^2d)$ | $\ell+\max(2,2\nu+1)$ |
| `dense_peak_bounds`, either streamed | $L\max(d^2,Nd)$ | $\ell+\max(2,\nu+1)$ |
| `chord_peak_bounds` | $\max(Lda,Nd)$ | $\max(\ell+3/2,\nu+1)$ |

`exponent_bounds` uses natural indices $u=2\nu$, $v=2\ell$ with $N^2\le d^u\le2N^2$ and $L^2\le d^v\le2L^2$. For each listed exponent $e$, `Growth` proves

$$
d^{2e}\le131072\, X^2,\qquad X^2\le 3{,}000{,}000^2 d^{2e}.
$$

Lean clears the period denominator before squaring. The factor two allows half powers when $d$ is an odd power of two. `exponent_dichotomy` compares the exponents over the reals for **every** $\nu>0,\ell\ge0$. Step work and materialized peak strictly improve. Either streamed peak strictly improves exactly when $\nu<1$ or $\ell>0$.

`diagonal_gains` takes $N=d$ and $L=a=\sqrt{d/2}$. Both gains are at least $a/384{,}000{,}000$. This integer depth realizes the $\sqrt d$ order while keeping both legs exact. `every_milestone` sets $a=2^k$, $d=2^{2k+1}$ and proves eventual simultaneous passage for every natural target $z$ and every dense mode. It suffices that $k\ge3$ and $2^k>384{,}000{,}000z$. Conversely, `fixed_depth_ceiling` bounds either streamed peak ratio by $3{,}000{,}000L$ whenever $N\ge d$.

<details>
<summary>Proof dependencies for the finite bounds</summary>

- `n_pos` and the `Balanced` lemmas `tokens`, `half`, `leg_pos`, `dk` and `head_bounds` reduce dimensions and bound the shared head.
- `dense_weight`, `dense_bank`, `score_bounds`, `dense_arithmetic` and `dense_cost_sandwich` bound work. `tape_bounds`, `scratch_bound` and `cache_bounds` bound the two peak phases.
- `chord_weight`, `chord_bank` and `chord_cache` bound live storage. `block_bounds`, `leg_work`, `chord_arithmetic` and `normal_step` account for the quadratic solve term, refreshes and token work.
- `Within.mul` and `Within.sup` propagate squared bounds through products and maxima. `Within.growth` and `Within.single` transfer them to the ledgers. `gain_of_bands` compares resources and `diagonal_balanced` verifies the dyadic family.

</details>

## Matched training and wall time

For mean step work $\bar C_X$ and positive hitting times, put $R_C=\bar C_D/\bar C_A$, $R_T=T_D/T_A$. Equation (8) follows from `joint_iff` and its integer counterpart `joint_iff_nat`, which floors only the final quotients.

$$
\min(R_CR_T,M_D/M_A)\ge z
\iff M_D\ge zM_A\quad\text{and}\quad
\bar C_DT_D\ge z\bar C_AT_A.
$$

`trainRatio_spec` requires two positive `some` times. A censored `none` yields no point estimate. If dense misses through step $b$, `censored_lower_bound` gives the sharp finite-completion lower bound $R_C(b+1)/T_A$ at fixed positive costs. With changing hit counts, sum the actual steps before forming means. `contraction_floor` separately proves $r_t\le r_\infty+\rho^t(r_0-r_\infty)$ from $r_{t+1}\le\rho r_t+\varepsilon$, $0\le\rho<1$, $r_\infty=\varepsilon/(1-\rho)$. Applying it requires an independent bound on the full update error.

`hardware_threshold` gives $t_D/t_A=(v_A/v_D)R_CR_T$ for complete-step effective rates. A wall gain of at least $z$ occurs exactly when $v_A/v_D\ge z/(R_CR_T)$. In a split timing model, `uncovered_obstruction` rules out every positive Chord kernel rate when uncovered time $u_A>R_T(C_D/v_D+u_D)/z$. At equal steps, streamed 4K/8192 needs about 0.564 relative throughput for 100× time. At 1M/8192, 1,000× time needs 0.434 streamed or 0.336 checkpointed. Both miss 1,000× space. These thresholds are conditional on measured rates.

## Production and links

The grid uses $V=32768$, 128-token exact softmax chunks, 128 buckets, $\tau=4$, $B=1$, $f=4d$ and $H_q=d/64$. It prices $K=N-J$ hits with cycle $J=\min(V,N/2)$. Lengths are $2^{12},2^{15},2^{17},2^{20}$. The four $(d,L,a,b)$ settings are $(768,12,16,24)$, $(2048,24,32,32)$, $(4096,48,32,64)$ and $(8192,80,64,64)$. The table shows equal-step **work / peak** ratios against Chord LegOpt. The Lean witnesses compare integers before rounding.

| Lean witness | $(N,d,L)$ | Material AdamW | Stream AdamW | Stream + checkpoint |
|---|---|---|---|---|
| `grid_4k_8192` | $(4096,8192,80)$ | 176.11 / 132.80 | 177.32 / 102.22 | 235.77 / 93.70 |
| `grid_1m_4096` | $(2^{20},4096,48)$ | 1,369.39 / 91,980.76 | 1,592.45 / 116.06 | 2,051.99 / 16.89 |
| `grid_1m_8192` | $(2^{20},8192,80)$ | 1,995.34 / 152,190.51 | 2,306.71 / 194.53 | 2,976.27 / 29.06 |

All three uncheckpointed streamed rows clear 100× jointly. Both million-token materialized rows clear 1,000×. The last checkpointed peak is exactly $1{,}076{,}167{,}180{,}288/37{,}037{,}056{,}000$, strictly between 29.055 and 29.060. No checkpointed point in the 16-case grid clears 100× jointly.

For $4\mid d$ and $P>1$ contiguous equal shards of width $w=N/P$, define $b_j=[\min(N,j+J-1)-\max(J,j)]_+$ and $S=\sum_{i=1}^{P-1}(1+b_{iw})$. `chain_ratio` proves the cross-multiplied sequence ratio $4N(P-1)/S$ and full word-hop totals

$$
D=(P-1)(3dLN+2P_D),\qquad
A=3L(d/4)S+2(P-1)(N+P_A).
$$

`short_cycle_requests` gives $S=(P-1)J$ for $1\le J\le w$. `million_link_ratio` then gives exactly 128× sequence traffic at $N=2^{20},P=8,J=32768$. Full traffic includes the plan and gradient collectives.

## Reproduction

```sh
lake build --wfail MLResearch.ATGJointSpacetimeScaling
lake env lean --trust=0 -DwarningAsError=true MLResearch/ATGJointSpacetimeScaling.lean
python3 -B -Werror atg_joint_spacetime_scaling_experiments.py
```

The standalone verifier checks the small instrumented counts, 80 production ledgers, fold ratios, 48 chain budgets, stopping and throughput thresholds, exponent bounds and large dyadic witnesses. The separate sensitivity checks use hypothetical loss-only step factors of 6 for GD and 4 for AdamW. No production training or GPU timing is assumed.
