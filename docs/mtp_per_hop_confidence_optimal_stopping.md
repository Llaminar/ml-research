# Track 106 · Per-hop confidence stopping for dynamic MTP

A controller can choose whether to issue the next draft **inside** a speculative transaction. For a finite, depth-dependent signal law, the optimum needs one survival threshold per hop. On the five synthetic workloads below the gain over the best positive fixed depth ranges from **1.03% to 35.40%**. The GPU cost profiles come from the pinned source. All confidence laws and all performance projections in the experiments are synthetic.

[Lean module](../MLResearch/MTPPerHopConfidenceOptimalStopping.lean) · [Reproducible experiments](../mtp_per_hop_confidence_stopping_experiments.py) · [Track 79B](../MLResearch/QFNZeroULPBatchTreeBellmanAndStripeOverlap.lean)

## What the controller knows

Count drafts from zero. After $d$ issued hops the controller knows their signals, but verification has yet to reveal any acceptance. On issuing the next draft it observes atom $i$ with mass $w_{di}$ and calibrated conditional acceptance $p_{di}=\phi(q_d,d)$. Use $S_0=1$ and $S_{d+1}=S_d p_{di}$. For a stopped path of length $k$ the conditional expected progress includes the guaranteed row,

$$L=1+\sum_{j=1}^k S_j,\qquad T=T(0)+\sum_{j=0}^{k-1}\Delta T_j.$$

This uses two modeling assumptions.

* Given the observed signals, the acceptance hazard on a surviving prefix is calibrated. Later signals provide no further evidence about earlier latent acceptances. A marginal calibration plot alone cannot establish this.
* The next signal law is fixed by depth within the modeled context. Past signals affect continuation through survival. A persistent hidden easy/hard state can require a posterior in addition to $S_d$. Even a transition law depending on $s$ can break the convexity argument. Use separate tables for observable contexts and a shared renewal rate when aggregating them.

The ratio of expectations models repeated transactions with the given renewal law. Policy-dependent distributions of **future transaction starts** require separate accounting. The phrase experiment below does that explicitly. A controller restricted to a single stationary class with no useful observations has a fixed-depth optimum. Predictive window context can itself have value.

## Bellman recursion and the threshold

Let $n=D-d$, $\mu_d=\sum_i w_{di}p_{di}$, $\lambda$ be tokens per microsecond and $\Delta T_d=T(d+1)-T(d)\ge0$. The remaining surplus excludes all sunk costs and earned rewards.

$$
V_D(s)=0,\qquad
V_d(s)=\max\left(0,\ s\mu_d+\sum_i w_{di}V_{d+1}(sp_{di})-\lambda\Delta T_d\right).
$$

A `Plan` with positive remaining horizon either stops or issues a draft and supplies an arbitrary subtree for each observed atom. The same depth and survival may occur in different subtrees. Backward induction in `bellman_exact_adapted` bounds every history-dependent tree and constructs a maximizer. For a fixed tree $a$, future surplus is affine, $sG_a-\lambda C_a$, where $0\le G_a\le n$ and $C_a\ge0$. Time accrues even on paths whose prefixes will eventually be rejected. Independent randomized choices mix such trees and cannot improve their maximum surplus.

The optimal value is the upper envelope of these lines. It is convex, increasing weakly in survival, decreasing weakly in price, and satisfies $|V_d(s)-V_d(t)|\le n|s-t|$. For $\lambda\ge0$, $V_d(0)=0$ and $0\le V_d(s)\le ns$ on the unit interval. Convexity permits linear pieces. The **largest zero** on $[0,1]$ is the threshold $\tau_d$. Continue exactly when $S_d>\tau_d$. Ties stop, $\tau_d=1$ means never continue, and the thresholds need not be monotone in depth.

Adding the base row gives the maximal full surplus

$$F(\lambda)=1-\lambda T(0)+V_0(1)
 =\max_a\{\mathbb E L_a-\lambda\mathbb E T_a\}.$$

Positive times imply that $F(\lambda)\le0$ exactly when every rate is at most $\lambda$. Equality at zero characterizes the attained optimal rate. The proof applies Track 79B's `optimal_rate_zero` to the finite tree family. Dinkelbach iteration replaces the candidate by the winning tree's ratio of expectations. Starting at the best fixed rate, each nonterminal iteration strictly increases the rate within a finite set.

With one atom per depth every path is deterministic. The recurrence reduces to Track 79B's static horizon optimum, the fixed-depth limit relevant to Track 105. A useless signal can be ignored by replacing it with calibrated depth means under the stated independence assumptions. Arbitrarily bad calibration can reduce throughput.

### Flat prices, cliffs and observation timing

For $\mu_d>0$, the one-step cutoff is $a=\lambda\Delta T_d/\mu_d$. If the future option vanishes at the feasible cutoff, the same cutoff, clipped to $[0,1]$, applies. `flat_threshold` proves the stronger sufficient condition that every later mean is at most today's and every later step costs at least as much. For i.i.d. hops inside a flat bucket with only nonnegative later jumps, this gives $\lambda c/\mu$.

At a cliff $\Delta T_d=c+\Delta V_d$, a strictly positive expected future value **at the myopic indifference point** $a\le1$ makes continuing there strictly profitable. Continuity gives $\tau_d<a$. Option value only at a larger survival does not suffice. For $a>1$, even a positive option at 1 may fail to pay the shortfall. To improve on the clipped cutoff one needs $\mu_d+\mathbb E V_{d+1}(P_d)>\lambda\Delta T_d$. Zero mean implies no continuation for nonnegative prices.

Two timing conventions matter for implementation.

1. A confidence observed after drafting updates $S_{d+1}$. It can prevent the **next** issue. The preceding recurrence charges the current hop and its verification increment.
2. If a candidate may be discarded before enlarging the verifier, pay the probe price $c$ on every branch. The value of probing is
   $$-\lambda c+\sum_i w_{di}\max(0,sp_{di}+V_{d+1}(sp_{di})-\lambda(\Delta T_d-c)).$$
   `post_observation` optimizes this inclusion decision with standard continuation. Compare the result with zero before probing. For repeated optional probes use the corresponding future probe value recursively. Set $c=0$ only for a genuinely free signal. A sampled-token-dependent discard changes the proposal law and needs its own sampling correctness argument.

### When the information gain is strict

A fixed-depth tree ignores all observations. More generally a fine controller can simulate any coarse policy if a lottery over its policies reproduces both expected progress and time. `refinement` proves the resulting weak Blackwell comparison.

Let $r$ be the pooled best fixed rate, $a$ a maximizing fixed action, $u_i(b)=e_i(b)-r t_i(b)$, and $f_i$ a maximizer of this **common-price** surplus in regime $i$. The regime must be observed before the relevant actions diverge. Actions may be suffix plans following an identical paid prefix, with that prefix included in $e,t$. If no action maximizes surplus in every positive-mass regime, then for some $j$,

$$
\lambda^*_{\rm conf}-r
\ \ge\ \frac{\sum_i w_i[u_i(f_i)-u_i(a)]}{\sum_i w_i t_i(f_i)}
\ \ge\ \frac{w_j[u_j(f_j)-u_j(a)]}{\sum_i w_i t_i(f_i)}>0.
$$

For two branches choosing between stop and continue, opposite incremental surpluses $g_1>0>g_2$ give a Jensen numerator $\min(w_1g_1,-w_2g_2)$ against the better common choice. Both branches must be reachable. The general result also covers refinements that split a coarse decision into incompatible optima.

Two counterexamples are checked in Python.

* With equal masses, times $(4,5)$ and progress rows $(2,2)$ and $(1.5,1.9)$, the individual ratio winners differ. At the pooled rate $3.5/8$, both choose the shorter action since the second branch gains only $0.4$ for one extra time unit. These rows arise from first-hop probabilities $1,0.5$ and subsequent conditional probabilities $0,0.8$.
* Calibrated forecasts $(0.2,0.8)$ with equal weights and $(0.47,1)$ with weights $(50,3)/53$ both average $0.5$. The former has lower Brier error but never crosses a $0.9$ action cutoff. Only the latter has positive option value there.

For the Lean hardware witnesses the first hop has survival zero or one with equal probability and all later conditional probabilities are one. The causal policy issues 1 or 15 drafts. Across one outcome of each kind it earns 17 tokens at cost $T(1)+T(15)$, compared with $d+2$ tokens at cost $2T(d)$ for fixed $d$. Both ledgers give a strict win for every $d=1,\ldots,15$. CUDA also includes $d=0$.

## Integration at `qfn-megakernels@ff587b6073`

The following anchors refer to the read-only `Llaminar/llaminar` snapshot.

| Source | Existing boundary |
|---|---|
| `MTPDepthPolicyBellmanDinkelbach.h` 80–278 | The physical widths for $d=0,1..3,4..7,8..15$ are $1,4,8,16$. The tariff is $dc+V(b(d))$. |
| Same header 341–365, 529–629 | The online selector uses completed window counts, maturity gates, a two-stage survival estimate, a search cap and a stability margin. Full maturity defaults to 16 runs with early exceptions. |
| Same header 988–1018, 1074–1116 | The reference solver optimizes a static curve per observable class and uses one aggregate rate across classes. |
| `MTPDepthCostProfile.h` 34–61 | Exact-row ROCm TP4 integer microseconds cover depths 1–15 in greedy and stochastic modes. Zero signals missing data. Both ROCm simulations force the first draft and pay $T(1)$, then use successive differences. |
| `DeviceGenerationGraphProgram.h` 25–35, 49–66, 68–101 | `DeviceGenerationGraphControl` borrows policy and persistent device rows. `native` compiles a complete repeated transaction. `ticketPublisher` publishes scheduler tickets. The header exposes no per-hop hook or draft-loop body. |

**Proposed change.** Inside the recorded transaction child, immediately after the `blk.48` draft head selects a proposal, derive a calibrated conditional probability and update survival. Before scheduling another draft, test the cutoff for the **new** issued count. Pass the actual issued count to verifier width selection, masks, cache commit/rollback and counters. Keep the verifier's acceptance and correction rule intact. Make the decision uniform across participating ranks before any collective. Preserve the existing context, retained-depth, remaining-output and EOS guards. A static capture containing all 15 drafts needs conditional execution or separately selectable suffixes to save work. Merely masking verifier rows cannot reclaim launches already paid for.

The following C++17 sketch targets `PRIV = 0`. Keep the active survival scalar in the request's device state across kernel boundaries. Supply one threshold from a read-only table or a specialized call site. Initialize $S_0=1$ and apply the depth-zero guard separately when permitted. The caller validates the table, probabilities, rate and supported horizon.

```cpp
#if defined(__CUDACC__) || defined(__HIPCC__)
#define HOP_INLINE __host__ __device__ __forceinline__
#else
#define HOP_INLINE inline
#endif

HOP_INLINE bool shouldContinueMTPDraftHop(unsigned d, float survival,
                                         float tau_d) noexcept {
    return d < 15u && survival > tau_d;
}

// Call after issue. d counts all drafts including the latest one.
// tau_d is a dummy scalar at the terminal depth, never load table[15].
HOP_INLINE bool afterDraft(unsigned d, unsigned cap, float calibratedP,
                           float tau_d, float& survival) noexcept {
    if (!(calibratedP >= 0.f && calibratedP <= 1.f)) {
        survival = 0.f;
        return false;
    }
    survival *= calibratedP;
    return d < cap && shouldContinueMTPDraftHop(d, survival, tau_d);
}

// Once per completed window, in tokens per microsecond.
HOP_INLINE float updateRate(float rate, float eta, float tokens,
                            float elapsedUs) noexcept {
    if (!(elapsedUs > 0.f && tokens >= 0.f && eta > 0.f && eta <= 1.f))
        return rate;
    return rate + eta * (tokens / elapsedUs - rate);
}

#undef HOP_INLINE
```

The inner arithmetic is one FP32 multiply and one survival comparison when bounds are already checked. There is no runtime Bellman loop or thread-local threshold array. Confidence extraction, distributed top-two reductions or softmax normalization, calibration, threshold loads, synchronization, guards and graph dispatch can add costs. Argmax alone does not supply a normalized probability. Neither zero extra launches nor an instruction count or spill count follows from the header. Check generated ISA, AMD private segment size, CUDA local memory and full-application latency on each build. Check FP32 decisions close to ties against the rational reference. The snapshot was left unchanged.

## Experiments

All rate columns use tokens per second. Fractions are exact through optimization and scoring. For $\lambda>0$ write $x=s/\lambda$. The script stores the increasing affine pieces $g x-t$ of $V_d(s;\lambda)/\lambda$. Pull each child breakpoint back by dividing by its positive probability, merge slope changes weighted by $w p$, then clip the envelope at zero. The first switch $x_d$ yields $\tau_d=\min(1,\lambda x_d)$, so a price refresh can rescale a precomputed table while the law and ledger stay valid. An independent forward pass propagates path mass and true live mass under the chosen rule. The suite also enumerates every three-hop binary policy, checks ties and both sides of each cutoff, and verifies deterministic collapse.

The two TP4 rows are direct integer lookups. The remaining four header factories give the following prices in microseconds.

| Profile | Factory | Draft | V1 | V4 | V8 | V16 |
|---|---|---:|---:|---:|---:|---:|
| TP2-79B | `rtx3090TP2Track79B` | 540.4 | 7197 | 9639.6 | 12082.2 | 16114 |
| TP2-live | `cudaTP2RTX3090Live` | 870 | 7250 | 9490 | 9490 | 9500 |
| Overlay | `cudaTieredOverlay2x3090_4xMI50` | 1900 | 12600 | 14100 | 14100 | 14700 |
| PP | `heterogeneousPP2x3090_4xMI50` | 650 | 7550 | 11250 | 12790 | 17650 |

### 1. Offline thresholds

The i.i.d. mixture draws $p=(0.99,0.83,0.24)$ with masses $(0.55,0.30,0.15)$. The second law integrates Beta(8,2) on bins cut at 0.65 and 0.90, replacing each bin by its conditional mean. The solver is exact for this discrete law. The continuous-density problem can have different thresholds.

| Profile | Mixture rate | Myopic 3 → optimal | Myopic 7 → optimal | Binned Beta rate | Myopic 3 → optimal | Myopic 7 → optimal |
|---|---:|---:|---:|---:|---:|---:|
| TP4-G | 82.51 | .616 → .521 | .871 → .599 | 68.84 | .533 → .481 | .754 → .568 |
| TP4-S | 82.11 | .611 → .520 | .871 → .600 | 68.50 | .528 → .481 | .753 → .569 |
| TP2-79B | 315.77 | 1 → .542 | 1 → .620 | 270.48 | 1 → .527 | 1 → .656 |
| TP2-live | 331.46 | .348 → .348 | .352 → .351 | 271.95 | .296 → .296 | .299 → .296 |
| Overlay | 190.76 | .437 → .437 | .575 → .505 | 158.40 | .376 → .376 | .495 → .476 |
| PP | 281.57 | .743 → .419 | 1 → .666 | 242.41 | .664 → .420 | 1 → .708 |

Myopic cutoffs are clipped at 1. The flat depth-3 prices on TP2-live and Overlay explain the equalities. ROCm uses measured differences, without imposing bucket structure. All 15 thresholds for both laws print in experiment 1. For example the TP2-79B mixture uses the following rounded values.

| $d$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8–14 each |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $\tau_d$ | .595 | .206 | .206 | .542 | .206 | .206 | .206 | .620 | .206 |

### 2. Fixed oracle and causal stopping

Each law is calibrated by construction. Code+prose uses the mixture for six hops then .84. JSON+reason uses three draws of (.99,.50) at 9 to 1 odds, four of (.96,.12) at 6 to 4, then .73. Repeat+edits uses eight draws of (1,.04) at 9 to 1 then .97. Hot sampling uses five draws of (.91,.63,.18) at 4 to 4 to 2 then .60. Phrases uses independent binary hazards whose first zero falls on token 4, 7 or 11 with equal probability. Here each transaction restarts the law. The next section instead advances along a stream.

Fixed selects the best of 1–15. Myopic uses the one-step test at the Bellman rate. It can decline even the initial bucket jump. Min1 forces the first hop of that same baseline. Full path sees every future confidence at transaction start and recomputes the optimal shared rate. It never sees latent acceptance outcomes. Gain compares Bellman to fixed using unrounded rates.

| Profile | Workload | d | Fixed | Myopic | Min1 | Bellman | Gain | Full path |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| TP4-G | code+prose | 5 | 72.36 | 81.34 | 81.34 | 81.67 | +12.87% | 83.71 |
| TP4-S | code+prose | 5 | 71.94 | 80.94 | 80.94 | 81.26 | +12.96% | 83.29 |
| TP2-79B | code+prose | 7 | 287.04 | 138.95 | 274.32 | 312.77 | +8.96% | 327.17 |
| TP2-live | code+prose | 7 | 292.29 | 137.93 | 324.93 | 324.93 | +11.17% | 337.46 |
| Overlay | code+prose | 6 | 167.85 | 187.65 | 187.65 | 187.82 | +11.90% | 193.73 |
| PP | code+prose | 7 | 262.62 | 132.45 | 272.17 | 279.94 | +6.59% | 295.36 |
| TP4-G | JSON+reason | 4 | 82.47 | 87.19 | 87.19 | 87.19 | +5.71% | 91.77 |
| TP4-S | JSON+reason | 4 | 82.11 | 86.78 | 86.78 | 86.78 | +5.69% | 91.35 |
| TP2-79B | JSON+reason | 3 | 325.00 | 138.95 | 325.00 | 329.97 | +1.53% | 354.07 |
| TP2-live | JSON+reason | 5 | 325.44 | 137.93 | 343.62 | 343.62 | +5.59% | 357.56 |
| Overlay | JSON+reason | 4 | 192.61 | 201.72 | 201.72 | 201.72 | +4.73% | 210.69 |
| PP | JSON+reason | 6 | 282.00 | 132.45 | 277.25 | 298.70 | +5.92% | 315.19 |
| TP4-G | repeat+edits | 7 | 90.04 | 103.34 | 103.34 | 120.73 | +34.08% | 124.85 |
| TP4-S | repeat+edits | 7 | 89.57 | 102.83 | 102.83 | 120.25 | +34.26% | 124.37 |
| TP2-79B | repeat+edits | 15 | 371.01 | 138.95 | 310.68 | 488.58 | +31.69% | 518.54 |
| TP2-live | repeat+edits | 15 | 398.48 | 137.93 | 516.73 | 516.73 | +29.67% | 542.66 |
| Overlay | repeat+edits | 7 | 210.61 | 79.37 | 285.17 | 285.17 | +35.40% | 296.54 |
| PP | repeat+edits | 7 | 332.80 | 132.45 | 265.14 | 433.31 | +30.20% | 462.60 |
| TP4-G | hot-sampling | 2 | 53.73 | 56.25 | 56.25 | 56.37 | +4.91% | 57.92 |
| TP4-S | hot-sampling | 2 | 53.59 | 56.00 | 56.00 | 56.12 | +4.71% | 57.64 |
| TP2-79B | hot-sampling | 3 | 209.07 | 210.05 | 210.05 | 211.22 | +1.03% | 222.02 |
| TP2-live | hot-sampling | 4 | 195.45 | 206.21 | 206.21 | 206.21 | +5.51% | 217.50 |
| Overlay | hot-sampling | 3 | 118.90 | 125.52 | 125.52 | 125.52 | +5.57% | 131.12 |
| PP | hot-sampling | 3 | 178.35 | 132.45 | 181.40 | 182.90 | +2.55% | 196.25 |
| TP4-G | phrases | 6 | 101.05 | 89.92 | 89.92 | 112.01 | +10.85% | 118.59 |
| TP4-S | phrases | 6 | 100.63 | 89.42 | 89.42 | 111.45 | +10.75% | 118.01 |
| TP2-79B | phrases | 7 | 399.20 | 138.95 | 355.21 | 426.14 | +6.75% | 457.35 |
| TP2-live | phrases | 6 | 407.89 | 137.93 | 470.59 | 470.59 | +15.37% | 488.78 |
| Overlay | phrases | 6 | 235.29 | 247.59 | 247.59 | 265.70 | +12.92% | 278.48 |
| PP | phrases | 7 | 365.24 | 132.45 | 303.03 | 386.78 | +5.90% | 407.11 |

### 3. Phase alignment and the six-token example

A phrase consists of $L=P-1$ predictable tokens followed by one certain rejection. At phase $x\le L$ the predictable remainder is $L-x$. The verifier emits one additional row even on a rejection. A fixed call advances $\min(d,L-x)+1$. Covering a phrase from phase zero costs $\lceil P/(d+1)\rceil T(d)$.

Suppose $L\le D$ and the cue exceeds the relevant threshold exactly on interior positions. This separation is an additional assumption. A binary signal with cutoff 1/2 suffices. With a cue **before** issue, the scan drafts exactly $L-x$ predictable tokens and the verifier completes the phrase. With a cue **after** issue, one more draft is paid unless the cap intervenes. Both versions reach phase zero in one transaction and stay aligned by induction on arbitrary lengths within the cap. The paid version can use the product of binary survival signals. A free advance cue requires additional predictive information. A low but nonzero probability of accepting the hard token also weakens the deterministic guarantee.

| Repeating lengths | Advance cue | Paid signal | Paid draft use | Best fixed | Cue gain |
|---|---:|---:|---:|---:|---:|
| 6 | 109.79 | 101.05 | 83.3% | 109.79 (5) | 0% |
| 4, 7 | 105.91 | 95.85 | 81.8% | 92.63 (6) | +14.34% |
| 4, 7, 11 | 118.59 | 109.83 | 86.4% | 92.63 (6) | +28.03% |

Both versions end 100% of calls at a boundary. Advance cues use 100% of issued drafts. The script checks all initial phases for lengths 1–16, then times complete aligned cycles on TP4-G. A starting phase already on the hard token can require a serial transaction whose price is unavailable here. The script also checks the minimum possible time for the timed phrases over all positive-depth segmentations via $C(0)=0$, $C(k)=\min_d[T(d)+C(\max(0,k-d-1))]$. Calling once per phrase need not minimize time on other ledgers. Nor can varying lengths alone ensure strict wins for arbitrary tariffs.

**Phase drift requires a mechanism.** In the period-six hard-reset model, Fixed5 and Fixed6 both realign even from phase five. Fixed6 pays for an extra rejected draft. To exhibit genuine precession, let a branch pass with probability $a$. From phase $r$, Fixed6 advances seven tokens on success and $6-r$ on failure. The phase moves to $(r+1)\bmod 6$ or resets to zero. Its stationary weights are proportional to $1,a,\dots,a^5$. The script verifies stationarity. With $a=0.5$, Fixed6 begins at zero 50.8% of the time and reaches 101.85 tok/s. At $a=1$ it rotates through every phase and reaches 117.89 tok/s. Drift alone does not imply a slowdown.

**Measured context.** `QFN_MTP_TP4_TUNING.md` lines 115–125 report **108.43 vs 86.01 tok/s** at Fixed5 and Fixed6, with 43 vs 50 verifier calls and 1 vs 42 rejections. Those counts cannot come from the deterministic single-hard-token model. The aggregate data do not identify a transition kernel. Lines 79–86 give a separate confirmation cohort, including stochastic Python at 81.15 vs 80.80. `QFN_MTP_DEPTH_RETRAINING_20261027.md` lines 189–205 give new dynamic vs fresh fixed at 82.42 vs 81.13 on stochastic train-python and 81.69 vs 79.67 on train-builtin. The retrained policy still lost on held-outs. None of these measurements evaluates the proposed per-hop policy.

### 4. Calibration stability and online updates

For unit-interval probabilities and pointwise error at most $\varepsilon$, telescope products by replacing one factor at a time. Every untouched product has magnitude at most one. Hence

$$|\hat S_d-S_d|\le\sum_{j<d}|\hat p_j-p_j|\le d\varepsilon,\qquad
|\hat E_d-E_d|\le d(d+1)\varepsilon/2.$$

On a fixed signal tree the same bound holds by induction on the remaining horizon. Keep signal masses and prices fixed, so each *given* policy has unchanged expected time. The estimated and true optimizers can be different trees. Charging one error on each side of their comparison bounds true rate regret by $2\Delta E_{\max}/T_{\min}\le D(D+1)\varepsilon/T_{\min}$. For the sweep's common-sign bias the full-depth expected progress difference bounds every stopped difference. This supplies the tighter $\Delta E_{\max}$ column in the script. These bounds do not cover changes in the signal distribution, execution overhead or policy-induced shifts in subsequent prompts.

The calibration law uses six i.i.d. draws of (.15,.68,.85) at weights (.2,.2,.6), then .85. Add the same signed offset to every signal. Estimate a single offset by an EWMA with $\eta=1/8$ over 64 batches of 256 uncensored first-hop labels. Each batch supplies the mean reported probability minus the observed binary outcome. Use seed 106, round the final correction to four decimal places, clamp to $[0,1]$, and solve again. The table scores the policy under the true law. The script tests both signs at every nonzero error.

| Absolute bias | TP4-S low / high | TP2-79B low / high | TP4-S corrected | TP2-79B corrected |
|---:|---:|---:|---:|---:|
| .00 | 58.34 / 58.34 | 220.64 / 220.64 | 58.34 | 220.64 |
| .02 | 58.25 / 58.20 | 220.64 / 220.64 | 58.34 | 220.64 |
| .05 | 57.96 / 57.75 | 218.54 / 217.00 | 58.34 | 220.64 |
| .10 | 57.27 / 53.80 | 218.54 / 202.96 | 58.34 | 220.64 |
| .15 | 55.88 / 51.90 | 218.54 / 200.83 | 58.34 | 220.64 |

All corrected policies recover over 99% in this experiment. Small residual errors can leave every reachable decision unchanged. First-hop calibration transfers to the tail here because the bias is common. In deployment, track conditional calibration by hop, keep censored unverified suffixes out of the rejection labels, and evaluate on held-out traces before enabling deeper speculation.

For $\lambda_{t+1}=(1-\eta)\lambda_t+\eta X_t$, a fixed target and $\mathbb E X_t=\lambda^*$ give
$$|\mathbb E\lambda_t-\lambda^*|=(1-\eta)^t|\lambda_0-\lambda^*|.$$
This contracts the **absolute bias**. The expected absolute error can retain noise. If each error is bounded by $B$, the pathwise bound adds $[1-(1-\eta)^t]B$. In particular, constant gain is an EWMA. A diminishing-step Robbins–Monro convergence theorem would require additional hypotheses. For $L=1$ and equiprobable $T=1,3$, the average instantaneous ratio is $2/3$ while the renewal rate is $1/2$. Use aggregate progress divided by aggregate time for rate estimation, with finite-window bias and changing policies taken into account. The exact-mean check reaches 98.606% from zero after 32 updates. A noisy ratio update has no unconditional guarantee of reaching the optimal rate.

## Lean theorem index

The namespace is `MLResearch.MTPPerHopConfidenceOptimalStopping`. The 32 public theorems are listed in source order.

| Theorem | Result |
|---|---|
| `bellmanV_nonneg` | Immediate stopping lower bound |
| `bellman_exact_adapted` | Constructive optimum and upper bound over all causal trees |
| `bellmanV_zero` | Zero value at zero survival for nonnegative prices |
| `bellmanV_mono` | Monotonicity in survival |
| `bellmanV_antitone_lam` | Antitonicity in rate |
| `bellmanV_convex` | Convexity from the maximizing affine payoff |
| `bellmanV_lipschitz` | Two-sided slope bound and continuity |
| `bellmanV_upper_bound` | Remaining-horizon envelope |
| `single_threshold` | Largest zero and exact strict continuation interval |
| `dinkelbach_bound` | All rates bounded iff maximal surplus is nonpositive |
| `dinkelbach_exact` | Optimality iff zero surplus and attainment by the chosen policy |
| `renewal_exists` | Existence of an optimal rate by finiteness |
| `flat_threshold` | One-step rule under later mean and price bounds |
| `cliff_lookahead` | Strict improvement over the raw cutoff under the option condition |
| `post_observation` | Exact branchwise inclusion optimum after a paid probe |
| `dominates_fixed` | Weak domination of all fixed trees |
| `refinement` | Blackwell comparison via randomized simulation |
| `strict_jensen` | Shared-price information surplus and single-regime lower bound |
| `rocm_confidence_witness` | TP4 greedy comparison at all 15 positive depths |
| `cuda_confidence_witness` | TP2 Track 79B comparison at depths 0–15 |
| `boundary_stop` | Separated scan consumes the entire predictable remainder |
| `phase_lock` | Arbitrary-length alignment after one call, paid or free |
| `periodic_reset` | Six-token reset for both fixed depths |
| `calls_exact` | Minimal fixed-call count for a phrase |
| `alternating_dominance` | Strict TP4-G time saving over all fixed depths on 4 and 7 |
| `survival_error` | Sum of individual errors and uniform product bound |
| `reward_error` | Triangular fixed progress error |
| `adapted_error` | Same time and triangular error on a causal tree |
| `renewal_regret` | Two-sided policy selection penalty |
| `bellman_regret` | Deployment bound for the estimated Bellman optimizer |
| `ewma_bias` | Finite trajectory expectation under unbiased signals |
| `ewma_tracking` | Bounded-noise geometric tracking estimate |

## Reproduce from the worktree root

```bash
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/MTPPerHopConfidenceOptimalStopping.lean
python3 -B -Werror mtp_per_hop_confidence_stopping_experiments.py
```
