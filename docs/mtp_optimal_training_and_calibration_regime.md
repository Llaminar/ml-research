# Track 107 · Offline MTP training and calibration

**Five timings identify an exact bucket ledger.** They do not identify an
arbitrary exact-row cost curve. On the supplied ROCm TP4 medians, the
widest-span fit misses a row by up to 5.04% even without noise. Keep the
measured rows available.

**The confidence policy merits a controlled trial.** In the synthetic
seven-prompt comparison, Regime B clears the 95% economic gate in 14/14
cases on each of three ledgers. The feedback policy clears 0/14 on each.
The recorded traces establish controller chronology only. They contain
neither confidence scores nor outcomes for alternative transaction boundaries.

[Lean module](../MLResearch/MTPOptimalTrainingAndCalibrationRegime.lean) ·
[Deterministic experiment](../mtp_optimal_training_calibration_experiments.py)

```bash
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/MTPOptimalTrainingAndCalibrationRegime.lean
python3 -B -Werror mtp_optimal_training_calibration_experiments.py
```

The Python 3.10+ suite uses only the standard library. All measured tables,
scoped rules, packed transactions and expected windows are embedded. The
following sections distinguish reported measurements, replay checks and
synthetic experiments.

## What the historical campaign established

The source snapshot is `Llaminar/llaminar`, `qfn-megakernels@ff587b6073`.
The exact-row campaign used QFN UD-Q4_K_XL with a shared Q8_0 predictor,
four MI50s, TP4/PP1, C4096 and retained depth 15. Requests emitted 256
tokens, with 255 in the after-prefill denominator. Greedy used T0/k1/p1
and seed 42. Stochastic used T0.7/k40/p0.9 and seed 4242.

| Source anchor | What it supplies |
|---|---|
| `scripts/train_mtp_depth_policy.py` 483–558 | Complete d1–3 controls, best-throughput labels, optional startup ties, whole-group holdout split |
| Same file 559–590 | Startup on the intersection of TRAIN depths, maximizing mean log-relative throughput, shallower tie break |
| Same file 591–758 | Six-decimal ordered predicates, positive full-prefix promotion support, minimum number of contiguous economic regions, then startup coverage, log score and deterministic ties |
| Same file 964–1032 | First supported match, whole-policy denominator, separate exact labels, matched-only regret |
| `QFN_MTP_DEPTH_RETRAINING_20261027.md` 18–75, 117–156 | Collection, support collision, corrected Observe inputs, cost variation and failed fit |
| Same file 181–249 | Actual sequential diagnostic, full-prefix guard and TRAIN-only leave-one-prompt-out (LOPO) |
| `QFN_MTP_TP4_TUNING.md` 79–97 | Separate five-prompt confirmation comparison and its retained 6/10 diagnostic |
| `MTPDepthCostProfile.h` 34–61 | Mode-specific TP4 transaction medians in μs for d1–15. Zero means unavailable |
| `MTPDepthPolicyBellmanDinkelbach.h` 148–219, 321–668 | Four discrete ledgers, censored MLE, extension cap, horizon, price iteration and stability guards |

Seven prompts × two laws × 17 arms (Off, fixed 1–15, Dynamic) × three
measured repeats gave 714 requests. Four additional stochastic TRAIN
prompts added 204. Thus **918 = 306 × 3**, plus warmups. The 270 separate
Observe diagnostics and subsequent sequential trials have different purposes.
Counting depths as independent prompt labels would greatly overstate the
evidence for the 80 scoped predicates. Greedy had five TRAIN prompts and
stochastic had nine.

The original stochastic fit favored d5 and lost up to 10.5827% on holdouts.
An apparent depth-one collision at 369/399 physical acceptance changed when
eligible observations were used. Python and builtin had 123/133, telemetry
123/132. Correcting the feature restored partition feasibility. The resulting
offline gate still failed.

| Reported fixed observations | Matched | Within 5% | Worst matched loss |
|---|---:|---:|---:|
| Greedy holdout | 30/30 | 30/30 | 1.6337% |
| Stochastic holdout | 24/30 | 0/30 | 9.3894% |
| Greedy TRAIN LOPO | 71/75 | 41/75 | 20.59% |
| Stochastic TRAIN LOPO | 131/135 | 86/135 | 20.56% |

These are published aggregates. The raw per-depth training TSVs are absent.
The script preserves the aggregates separately from its own refits.

### Measured seven-prompt comparison

Each entry gives old Dynamic, fresh fixed control with depth, then new
Dynamic in after-prefill tok/s. These are the unguarded sequential trial
at lines 189–205. The later guarded trial has separate timings.

| Prompt | Greedy | Stochastic |
|---|---|---|
| repetition | 89.60 / 108.02 (5) / 107.74 | 88.79 / 108.39 (5) / 108.03 |
| python | 73.46 / 79.50 (4) / 76.09 | 75.68 / 81.13 (6) / 82.42 |
| prose | 62.89 / 64.46 (4) / 61.22 | 71.91 / 75.32 (5) / 75.07 |
| builtin | 79.22 / 89.04 (6) / 87.12 | 72.80 / 79.67 (6) / 81.69 |
| long-python | 65.86 / 70.13 (4) / 66.83 | 60.46 / 62.84 (3) / 58.90 |
| holdout-library | 79.51 / 84.46 (7) / 80.40 | 64.59 / 66.24 (3) / 61.83 |
| holdout-workshop | 67.13 / 67.66 (4) / 67.72 | 53.39 / 55.54 (2) / 50.58 |

Among the two complete Dynamic columns, both TRAIN criteria pick new
Dynamic in both laws. Its seven-prompt geometric mean changes versus fixed
are −3.04% greedy and −2.72% stochastic. Its stochastic holdout floor is
91.07%. The separate tuning table yields −3.93% across ten comparisons,
13.96% worst loss and 6/10 passes.

**Fixed startup is underidentified by this table.** Only one fixed depth
is published per row. The script fills missing rates at 60% except for a
common d8 at 99%, then repeats with d9 instead. Both completions preserve
all reported fixed winners and change both startup choices. The modeled
depth comparison below uses explicitly generated curves.

## Replacement trainer

1. Freeze semantic TRAIN and HOLDOUT groups before feature design. Keep
   every depth, repeat and derived token from one prompt together. Freeze
   the law, score definition, bins, cost scope, tie tolerance and rollback
   behavior. Repeat model selection inside TRAIN folds only.
2. On a warmed scope, measure d0, d3, d7, d8 and d15 on a dummy prompt.
   Count **physical verifier transactions** and use like-for-like pricing.
   Check additional depths and prompts for lack of fit. Retain an exact
   table or fit measured residuals when bucket errors exceed the budget.
3. On each TRAIN prompt log a fixed-d15 request. Store the hop, score
   available before verification, eligibility, accepted prefix, clipping
   and law. Fit the monotone conditional acceptance curve using reached
   trials only. Estimate the future score distribution separately.
4. Reprice shorter prefixes on common exposures. Pick the startup maximizing
   the minimum TRAIN relative rate. Treat this as a provisional fallback.
   Re-simulate the full stopping process and qualify the frozen policy
   against fresh fixed controls and Off outputs on held-out requests.

A pilot for one compatible scope and law costs **five micro-calibrations
plus five fixed-d15 requests**. The raw count ratios are 918/10 = 91.8
and 918/5 = 183.6 for a ledger-only refresh. The legacy total covers two
laws, supplements and controls. Two independently calibrated laws would
cost 20 pilot runs. These ratios compare counts of unequal units. No
wall-clock reduction or sub-15-second calibration has been measured.
Warmups, repeated timings, validation, failed model checks and performance
qualification are additional work.

### Hardware design and transfer

The verifier includes the base row. Widths 1, 4, 8 and 16 cover respectively
d0, d1–3, d4–7 and d8–15. For $T(d)=dc+V_{b(d)}$, choose two distinct
endpoints $i,j$ in one bucket and one anchor per bucket, reusing an endpoint.

$$
\hat c=\frac{T(j)-T(i)}{j-i},\qquad \hat V_b=T(d_b)-d_b\hat c.
$$

A missing bucket leaves its intercept free. With one sample per bucket,
any change in slope can be absorbed by all four intercepts. The full design
has rank five. Of 4,368 five-depth subsets, 576 are identifying. Permuting
rows and columns puts three singleton indicators first and leaves the block
$\left(\begin{smallmatrix}1&i\\1&j\end{smallmatrix}\right)$. Thus
$\det(X^\top X)=(j-i)^2$. Twelve designs share the unique best ordered
pair (8,15).

Centered uncorrelated equal-variance errors give
$\operatorname{Var}(\hat c)=2\sigma^2/(j-i)^2$. Against spans 1, 3 and
2 the variance factors are 49, 49/9 and **49/4** respectively. The pair
(1,3) has span two. If $z=\hat c-c$ and $e$ is the timing error at anchor
$d$, the intercept variance is
$\operatorname{Var}(e)+d^2\operatorname{Var}(z)-2d\operatorname{Cov}(e,z)$.
A reused lower endpoint contributes covariance $-\sigma_i^2/(j-i)$.

The test enumerates independent timing signs at all five coordinates.
Equal absolute noise uses 0.5% of the smallest available latency, giving
exactly 49× on all profiles. Relative jitter uses ±0.5% of each row.
Then the ratio depends on the squared endpoint times. The table gives
maximum absolute relative prediction error over d1–15, with wide (0,3,7,8,15)
and adjacent (0,3,6,7,15) fits. Jitter columns maximize over the signs too.

| Ledger | Clean wide | Clean adjacent | Jitter wide | Jitter adjacent | Relative variance ratio |
|---|---:|---:|---:|---:|---:|
| RTX 3090 TP2 Track 79B | 0% | 0% | 1.23% | 5.93% | 23.74× |
| RTX 3090 TP2 live | 0% | 0% | 1.25% | 7.13% | 28.86× |
| TieredOverlay | 0% | 0% | 1.35% | 6.91% | 24.87× |
| Heterogeneous PP | 0% | 0% | 1.26% | 5.81% | 22.30× |
| TP4 greedy | 4.81% | 3.58% | 6.22% | 8.65% | 23.09× |
| TP4 stochastic | 5.04% | 3.24% | 6.44% | 9.57% | 23.13× |

TP4 lacks d0, so only the four positive probes are used and $V_1$ stays
unknown. The wide fit plus per-row corrections is exact by construction.
Maximum corrections are 1,629.1 and 1,714.6 μs. Learning them requires
the additional rows. Recovering an embedded ledger exactly also leaves
any discrepancy between that ledger and physical timings intact.

If actual costs lie between $(1-\varepsilon)T$ and $(1+\varepsilon)T$
and expected progress is fixed, the nominal winner retains at least
$(1-\varepsilon)/(1+\varepsilon)$ of the actual optimum. Loss is at most
$2\varepsilon/(1+\varepsilon)$, about 2.57% at 1.3% drift. The observed
0.5–1.3% spread concerned stochastic depths 2–15. Supplemental d1 measured
about 53 ms versus 34 ms originally, with fresh checks at 33.80–34.11 ms.
The anomaly remains unresolved. A new context, batch, topology or kernel
needs a scope check before either price or calibration reuse.

### Token calibration and sample size

At hop $k$ fit $\phi(q,k)=P(Y_k=1\mid q_k=q,\ L\ge k-1)$ under a fixed
checkpoint, tokenizer, draft procedure and verification law. If $L$ of
$d$ hops are accepted, the reached labels are $L$ successes and one
failure when $L<d$. A full prefix censors the next trial. Never mark the
remaining unverified suffix as failures. A 256-token request need not
yield 300–500 labels. In the simulator each transaction contributes
$1+L$ progress and at most that many reached labels. More observations
require additional evidence, for example explicit counterfactual scoring.
Track drift by hop, law, domain and implementation. Reuse across hardware
requires score and acceptance semantics to survive numerical and sampling
changes.

For finite cells with positive mass, conditional residuals sum to zero
within each cell. Expanding the square gives
$R(f)=R(\phi)+\lVert f-\phi\rVert_w^2$. For ordered true block means
$x\le y$, violating fitted levels $a>b$ and masses $u,v>0$, pooling at
$(ua+vb)/(u+v)$ reduces error by exactly

$$
\frac{uv}{u+v}\big((a-b)^2+2(a-b)(y-x)\big)>0.
$$

Within-block scatter cancels even for varying true cell means. Induction
gives contraction along every sequence of such merges. Equality is possible
if no merge is needed. The implementation checks nonnegative prefix sums
of weighted residuals and their vanishing at strict jumps. These are the
adjacent KKT multipliers. The projection inequality plus monotone output
certifies the constrained optimum.

With common variance $v$, centered uncorrelated observations and balanced
counts, each of $B$ cells receives $NM/B$ trials. Its sample mean has
MSE $Bv/(NM)$ and RMSE $\sqrt{Bv/(NM)}$. Any unbiased linear estimator
from $N$ equally noisy uncorrelated prompt labels has MSE at least $v/N$.
The MSE gain at equal $v$ is $M/B$. **1,280/8 = 160 samples per cell,
or 32× five prompt labels.** This is a variance calculation for a specified
estimation problem. Prompt classification error, correlation within prompts,
selection into later hops, sparse cells, distribution shift and binning
bias require separate analysis. Separate hop fits increase the cell count.

The synthetic link has eight ordered probabilities
`(.02, .20, .45, .69, .83, .91, .95, 1)` shared across hops. In 64
replicates, each with five balanced TRAIN and two independent test prompts
of 256 trials, PAV made a merge in four. Platt uses Newton updates of a
two-parameter logistic model on the bin score.

| Estimator | Held-out Brier | Mean squared link error |
|---|---:|---:|
| Raw bin means | 0.115801 | 0.000700 |
| PAV | 0.115790 | 0.000695 |
| Platt | 0.116646 | 0.001358 |
| Mean of five prompt rates | 0.232242 | 0.118928 |

The last comparator predicts one probability. The actual interval trainer
returns a depth, so its comparison uses economic regret. In a separate
synthetic stress test, five laws have continuation .94 through .98 for
five hops, then .20. Two test laws start at .985 and .995 for two hops,
drop to .30 and .33 on hop three and then .20. The fitted d5 regions match
24/30 and pass **0/30**. Leaving out the rare weak-tail prompt in a
four-strong/one-weak TRAIN set gives 0/15 passes and 20.88% worst matched
loss. This illustrates the failure mechanism independently of the historical
LOPO counts.

### Startup, coverage and economic gates

Write $r_{i,d}$ for throughput divided by prompt $i$'s best fixed throughput.
For positive rates, $1-r\le-\log r\le(1-r)/r$. Negative average log rate
bounds mean regret. Bounding the worst by this quantity alone generally
costs a factor equal to the prompt count. Minimax maximizes the smallest
relative throughput. Consider three candidate rows across three prompts.

| Startup | P1 | P2 | P3 | Product | Worst loss |
|---|---:|---:|---:|---:|---:|
| A | 1 | 1 | .89 | .890000 | 11% |
| B | .96 | .96 | .96 | .884736 | 4% |
| C | .50 | .50 | 1 | .250000 | 50% |

A uniquely wins by geometric mean. B uniquely clears the 5% gate.
A high probe at $H$ reveals $\min(L,d)$ for all $d\le H$ on that exposure.
Suppose the startup loss weight is $a>0$ and each action has a
prompt-independent continuation fee. Start high over an alternative if
its saved continuation fee covers $a$ times its excess worst startup
regret. With equal fees this reduces to minimax. Censoring alone cannot
prove that paying for d15 is worthwhile.

Freeze the complete fit before scoring HOLDOUT. An action passes when
$r\ge1-\tau$ against the original best control. A miss earns no accuracy
credit. With matched coverage $c$, matched losses at most $\tau$ and
unknown fallback losses in $[0,1]$, overall mean loss is at most
$c\tau+1-c$. The worst uncovered loss can still reach one. Successive
bands $a,b$ compose to $a+b-ab$. Two 5% ties can lose 9.75%.

For an explicit sequential counterexample use two equal-duration windows.
In world one action A gives (2,1) and B gives (1,2). In world two exchange
the rows. Every fixed total is three in both worlds. A then B yields four
in the first and two in the second. No scorer using just those fixed
totals can distinguish the two gate outcomes. Adaptive changes to future
transaction boundaries add another source of ambiguity.

## Unified QFN replay and sequential comparison

### Recorded ROCm:0 audit

`MTPDepthTraceSurvivalRecorded.h` and `MTPDepthTraceConfirmationRecorded.h`
supply the v3 `kGreedyTrainPython` and `kStochasticTrainPython` requests
and their independent `Expected` chronologies. The suite decodes the
packed records using `MTPDepthTransactionTrace.h`, checks token witnesses,
rollback, clipping and incoming/outgoing debt, then recomputes all 53
windows. Each check covers accepted count, full count, new depth, old
depth, recommendation, runs, closing transaction and zero count. A pending
trial is allowed at the end. The v2 `MTPDepthTraceRecorded.h` repetition
captures use reserved debt bits. Their audit infers debt from rollback
and checks fixed chronology, without applying the v3 controller.

| Capture | Transactions | Windows | Probes / keeps / returns | End depth |
|---|---:|---:|---:|---:|
| Survival greedy Python | 71 | 15 | 8 / 5 / 2 | 6 |
| Survival stochastic Python | 57 | 12 | 6 / 4 / 2 | 6 |
| Confirmation greedy Python | 58 | 13 | 1 / 0 / 1 | 5 |
| Confirmation stochastic Python | 56 | 13 | 1 / 1 / 0 | 6 |
| Repetition greedy | 43 | 2 | 0 / 0 / 0 | 5 |
| Repetition stochastic | 43 | 2 | 0 / 0 / 0 | 5 |

### Synthetic workload and offline checks

For each published TP4 control depth $d$ and speed $v$, set
$E=vT(d)/10^6$. Solve $1+\sum_{k=1}^d p^k=E$. Before and including
$d$, use survival $S_k=(p^k+(E-1)/d)/2$, with $S_0=1$. Beyond the anchor
use continuation .30. This choice exactly preserves expected progress
at the control and deliberately makes the change of slope easy to detect.
At each hop draw a score whose mean conditional acceptance is $S_k/S_{k-1}$.
With probability .55 interpolate between the extreme cells, otherwise
between the nearest two. This gives informative scores by construction.

A separate fixed-d15 tape per TRAIN prompt produces 1,270 reached labels
per law from 3,898 greedy or 3,995 stochastic drafted hops. Fit a shared
PAV link per law and estimate a histogram of drafted scores at each hop.
The two test requests each contribute to a total of 508 reached labels
per law. Greedy test Brier is .05818 PAV and .05789 Platt. Stochastic is
.08215 and .08041. Test link MSE is .00217/.00192 and .00162/.00142
respectively. Raw bin means were already ordered in these two fits.

The synthetic interval refit uses population progress and throughput,
distinct positive support, full-prefix eligibility, midpoint PPM cuts,
zero hold margin and the lexicographic partition objective. It passes
70/75 greedy and 60/75 stochastic TRAIN LOPO observations, then 15/30
and 12/30 on holdouts. Maximum matched holdout losses are 6.16% and
12.35%. In a separate offline diagnostic, re-fit without each tested
group and use its **unlabeled full-request score histograms** to forecast
one fixed depth via products of calibrated means. PAV and Platt both
pick population winners on 5/5 LOPO and 2/2 holdout prompts per law
(0% depth regret). The histogram is extra information unavailable at
startup. This diagnostic gives no sub-1% guarantee for sequential service.

For the startup comparison, fit both choices on the same five fixed-d15
prefix logs, repriced at all TP4 depths. Score on the generated population
curves. These are modeled rates relative to the modeled best fixed.

| Law and objective | Depth | TRAIN floor | HOLDOUT floor | Seven-prompt GM |
|---|---:|---:|---:|---:|
| Greedy geometric | 5 | 95.68% | 93.84% | 96.82% |
| Greedy minimax | 5 | 95.68% | 93.84% | 96.82% |
| Stochastic geometric | 5 | 87.34% | 77.64% | 91.87% |
| Stochastic minimax | 4 | 90.07% | 83.35% | 90.50% |

### Six policies

Each synthetic request uses a seeded latent score and acceptance path
at every committed offset. A transaction at depth $d$ advances by
$1+\min(L,d)$ and pays the actual ledger price. The next offset depends
on that outcome. The final transaction clips to the remaining budget,
with a minimum one-row draft charge. Budget-limited requests contribute
time but no clipped feedback. No policy sees future acceptance. Only
the confidence policy reads a score after paying for that draft hop.

1. **BestFixedOracle** minimizes total elapsed time over 15 constant
   actions for each prompt and law across 16 paired replicas.
2. **Legacy1DTrainer** starts at d5 and uses all 80 frozen scoped
   `MTPDepthPolicyGenerated.inc` regions on TP4. Other ledgers use the
   synthetic TRAIN partition. It checks after four runs, consumes changes
   or a full 16-run window and holds on misses.
3. **ROCmSurvivalConfirm3** ranks attainable lower/upper progress from
   runs, accepted, zero and full counts as in `MTPSurvivalScoreInterval.h`
   and `MTPSurvivalDepthSelector.h`. It requires three matching disjoint
   windows, then a four-run trial, strict verified-rate improvement,
   failed-target suppression and an eight-step cooldown as in
   `MTPReversibleProposalGate.h`. The earlier Survival audit uses one
   confirmation.
4. **CUDABellman2Stage** starts at d7, uses $(R-Z)/R$ and
   $(A-R+Z)/(A-F)$ for observed first and tail hops, and caps extensions
   with the pooled Beta$(A+1,R-F+1)$ mean minus one standard deviation.
   It applies horizon, maturity, margin and demotion guards. The discrete
   Dinkelbach sweep checks its answer against exhaustive enumeration.
5. **Regime A** starts at d15 for four trials. Maintain two counts per
   length 0–15 for rejection events and censored full prefixes. At hop
   $k$, successes count lengths at least $k$, trials add failures at
   $k-1$. Products of their ratios give the Kaplan–Meier estimate.
   Conditional tail successes are $\sum(L-1)_+$, failures count
   $0<L<d$. With a uniform prior these give exact constant-tail Beta
   moments. For unobserved hops use mean plus one standard deviation.
   For observed hops add $\sqrt{\log(30t^2)/(2n_k)}$ to the empirical
   rate. Cap at one and take running minima from hop two under increasing
   failure rate (IFR). Re-optimize every four trials. The Beta extrapolation,
   IFR restriction and exploration schedule are modeling choices.
6. **Regime B** prices with the wide fit, using four positive anchors on
   TP4. The simulator always charges the original table. Maintain prefix
   survival $x$, initially one, updating $x\leftarrow x\phi(q,k)$
   after each draft. For price $\lambda>0$ set $z=x/\lambda$. With
   exogenous future hop laws, continued surplus in time units obeys

   $$
   G_d(z)=\mathbb E_{q_{d+1}}\left[z\phi+
      \max(0,G_{d+1}(z\phi))\right]-(T(d+1)-T(d)),\quad G_{15}=0.
   $$

   This is monotone in $z$. The cut is the zero crossing. At the compulsory
   first hop add base reward $z$, charge $T(1)$ and use the crossing to
   initialize the Dinkelbach price. Slot zero is then forced, leaving 14
   optional cuts in a 15-scalar table. Continue when $x>\lambda_t c_d$.
   The code uses linear interpolation on 2,048 intervals, checks against
   4,096 and updates the price by accumulated verified progress divided by
   time with a four-token prior. The initial price and cuts use only TRAIN.

The policy implementations are device-free models. Transplanting the ROCm
and CUDA comparators across ledgers is a controlled comparison outside
their native admission scopes. The synthetic generator uses the supplied
holdout anchors to define the test environments. Those anchors never
select training parameters. The human-designed environment, strong score
signal and sharp tail change limit external validity.

### Sequential results under synthetic acceptance

For each prompt-law pair divide pooled fixed-oracle time by pooled
policy time. GM Δ is the geometric mean of those ratios minus one.
Worst loss is the largest nonnegative deficit. Pass counts ratios at
least .95. HOLD GM Δ covers the four held-out pairs. Mean d is total
drafts divided by transactions. Adaptive policies can outperform the
constant-depth oracle. All percentage columns below are in percent.

| ROCm TP4 ExactLogicalRows | GM Δ | Worst loss | Pass | HOLD GM Δ | Mean d |
|---|---:|---:|---:|---:|---:|
| BestFixedOracle | +0.00 | 0.00 | 14/14 | +0.00 | 4.15 |
| Legacy1DTrainer | −5.15 | 16.44 | 7/14 | −8.10 | 4.49 |
| ROCmSurvivalConfirm3 | −3.88 | 10.96 | 11/14 | −5.79 | 4.71 |
| CUDABellman2Stage | −7.49 | 14.57 | 4/14 | −8.90 | 5.57 |
| Regime A | −18.53 | 22.23 | 0/14 | −19.47 | 7.30 |
| Regime B | +3.02 | 3.29 | 14/14 | +2.55 | 4.11 |

| CUDA TP2 live 2×RTX 3090 | GM Δ | Worst loss | Pass | HOLD GM Δ | Mean d |
|---|---:|---:|---:|---:|---:|
| BestFixedOracle | +0.00 | 0.00 | 14/14 | +0.00 | 4.27 |
| Legacy1DTrainer | −2.81 | 5.10 | 13/14 | −2.91 | 4.84 |
| ROCmSurvivalConfirm3 | −2.85 | 7.61 | 12/14 | −4.00 | 4.95 |
| CUDABellman2Stage | −5.37 | 9.79 | 4/14 | −5.46 | 5.94 |
| Regime A | −17.33 | 19.59 | 0/14 | −16.70 | 8.52 |
| Regime B | +2.96 | 1.34 | 14/14 | +3.52 | 4.35 |

| TieredOverlay 2×3090 + 4×MI50 | GM Δ | Worst loss | Pass | HOLD GM Δ | Mean d |
|---|---:|---:|---:|---:|---:|
| BestFixedOracle | +0.00 | 0.00 | 14/14 | +0.00 | 4.15 |
| Legacy1DTrainer | −3.47 | 6.89 | 12/14 | −3.16 | 4.41 |
| ROCmSurvivalConfirm3 | −3.93 | 12.79 | 11/14 | −5.89 | 4.85 |
| CUDABellman2Stage | −7.00 | 12.69 | 4/14 | −7.30 | 5.67 |
| Regime A | −18.63 | 21.69 | 0/14 | −18.27 | 7.66 |
| Regime B | +2.84 | 2.91 | 14/14 | +2.93 | 4.15 |

Regime A spends too much of this short horizon drafting deeply. Its
optimistic estimates stay high at low exposure counts. That result is
specific to the probe budget and uncertainty rule above. Regime B can
react within a transaction, especially when an extreme score appears.
The tables exclude instrumentation, kernel branching, graph selection,
score extraction, cross-rank synchronization and estimator overhead.
Measured end-to-end performance could reverse the ranking.

## Llaminar implementation sequence

**Phase 1 — feedback-only diagnostic.** Add an opt-in controller path
beside the scoped selector. Consume eligible committed prefix lengths and
executed depths using existing commit feedback, with zero draft-kernel
changes. Preserve rejection versus full censoring, request reset, terminal
clipping, pending debt and rollback. Validate a CPU reference against
retained CPU/device traces and check TP participant agreement. Compare
the high-probe schedule with the minimax fallback and shorter exploration
on TRAIN. Keep this configuration out of defaults given its measured
simulation losses.

**Phase 2 — per-hop confidence.** Add a fixed-d15 capture path with an
explicit score definition, law and eligibility mask. Export aggregate
histograms or offline records after the request. Audit reached trials,
tail sparsity and calibration by hop before sharing a link. Generate a
versioned host-side policy containing score calibration, costs and 15
scalar cuts. Use scalar selection or read-only device constants and a
resident price update. Check compiled private segment size for `PRIV=0`,
register use, occupancy and graph compatibility. That resource target
requires compiled evidence. Maintain identical sampling semantics and
synchronize depth decisions across participants.

**Promotion gate.** Freeze the split, implementation and thresholds.
Replay genuine captures only to the first unsupported counterfactual.
Run new unprofiled, paired Off, fixed and Dynamic comparisons on held-out
prompts under both laws. Check exact own-Off output, physical work, eligible
counts, retirement and full-request throughput. Keep misses, per-prompt
deficits, long-context tests and fallback results visible. A change in
hardware may require only repricing if the score law and workload remain
valid. A changed model, score or future confidence distribution calls for
fresh model-side checks.

## Lean theorem index

All 32 public theorems belong to
`MLResearch.MTPOptimalTrainingAndCalibrationRegime`. The finite moment
identities use weighted sums. To interpret them as variances, use
probability weights and centered errors. Only the explicitly stated
orthogonality conditions are used in the algebra.

| # | Theorem | Guarantee |
|---:|---|---|
| 1 | `invert_exact` | Arbitrary same-bucket slope and four valid intercept anchors reconstruct the parameters |
| 2 | `five_point_unique` | Equality on d0,3,7,8,15 implies parameter equality |
| 3 | `full_design_rank` | The full 16-row linear operator has rank five |
| 4 | `five_necessary` | Every injective linear measurement design needs at least five rows |
| 5 | `slope_variance` | Secant error second moment with zero cross moment |
| 6 | `widest_span` | Squared design volume, unique maximal pair and exact variance ratios |
| 7 | `intercept_variance` | Corrected second moment and absolute cross-term bound |
| 8 | `transfer_regret` | Nominal winner's loss under relative timing drift |
| 9 | `brier_decomposition` | Finite conditional residual cancellation |
| 10 | `brier_unique` | Unique optimum for positive-mass bins |
| 11 | `pool_identity` | Exact strict improvement from pooling two violating levels |
| 12 | `block_merge_strict` | Strict contraction on arbitrary ordered finite blocks |
| 13 | `pav_contraction` | Nonincrease over the reflexive transitive merge closure |
| 14 | `pav_projection` | Pythagorean inequality from a tight-constraint dual flow |
| 15 | `linear_mse` | Exact quadratic error of a weighted sum of orthogonal errors |
| 16 | `mean_efficiency` | Sample mean achieves the unbiased linear lower bound |
| 17 | `sample_separation` | Balanced cell MSE and exact variance multiplier |
| 18 | `qfn_budget` | 160 observations per cell, 32× relative to five |
| 19 | `log_mix` | Strict concavity of log throughput |
| 20 | `log_sandwich` | Two-sided log loss bounds |
| 21 | `minimax_iff` | Minimizing maximum regret equals maximizing minimum rate |
| 22 | `regret_vs_log` | Worst regret bounded by total regret and summed log loss |
| 23 | `startup_separation` | Unique product and minimax winners on a normalized three-prompt instance |
| 24 | `start_high_coupling` | Clipping identity and exact continuation-fee break-even |
| 25 | `factorization` | Throughput optimality iff the two-factor Dinkelbach residual certificate holds |
| 26 | `threshold_order` | Monotone continuation advantage under exogenous future hop laws |
| 27 | `train_only` | Fitting on restricted data is invariant to any outside changes |
| 28 | `admissible_iff` | Ratio loss and inclusive throughput gate agree |
| 29 | `coverage_bounds` | Worst fallback contribution to total loss |
| 30 | `compose_band` | Tight multiplicative composition of two loss bands |
| 31 | `band_not_transitive` | Five-percent tolerance counterexample |
| 32 | `fixed_controls_insufficient` | Identical fixed reports give opposite sequential gate outcomes |

Factorization presumes a fixed distribution over confidence paths, a
fixed class of feasible stopping rules and correct conditional survival
products. The two learned factors alone cannot determine a changed
future score law. If future scores depend on history beyond the prefix
survival scalar, the Bellman state may need that history. The proofs do
not establish a universal optimum over nonstationary requests or certify
a specific GPU implementation.
