# Track 104 · What an MTP depth window can identify

**A fixed-depth average can hide the optimal action. A valid upward interval can never certify an improvement under either TP4 price law. Changing depth can also change which inputs the verifier sees.** These are separate obstacles to using one window to predict response throughput.

The [Lean module](../MLResearch/MTPTrainerNonIdentifiabilityAndRatchet.lean) proves 32 results. The [standalone experiment](../mtp_trainer_nonidentifiability_ratchet_experiments.py) checks both profiles, replays four historical traces and constructs deterministic counterexamples. The formal results identify mechanisms and limits on inference. Establishing which mechanism caused a particular timing loss requires controlled measurements.

Three qualifications matter in interpreting the results.

* The original `369/399` collision used physical totals. Eligible Observe measurements separate telemetry from the other two prompts.
* The proposed adjacent unresolved tie is impossible. The downward tie-break does operate at greater distances, including on a five-run witness where it discards the higher optimistic score.
* Even with full acceptance, the TP4 optimum can never be 8 on a common exposure distribution. The all-full selector skips from 7 to 9 and moves from 8 to 7 when all actions are available.

## Evidence and scope

All external references below are local read-only sources from `Llaminar/llaminar`, `qfn-megakernels@ff587b6073`. Line ranges refer to that snapshot. The measured scope is QFN ROCm TP4, exact logical rows, candidate depths 1–15. Rates from the interval model use verified progress. Historical timing tables use 255 after-prefill tokens for a 256-token response. The frozen integer prices estimate time per physical run from original TRAIN data.

| Source | Lines | Contract or evidence used |
|---|---:|---|
| `scripts/train_mtp_depth_policy.py` | 423–432, 483–541, 653–758 | Full-prefix guard, group labels, scalar interval fit and ordered scoring |
| `MTPDepthPolicyGenerated.inc` | 1–17, 78–97, 130–149 | `OFFLINE_GATE_FAILED / NOT_PROMOTABLE`, stochastic predicates, scoped startup 5 |
| `MTPDepthCostProfile.h` | 5–10, 34–61 | Cost provenance, both integer switches and zero sentinel |
| `MTPSurvivalScoreInterval.h` | 26–51, 104–198 | Eligibility, consistent counts, attainable endpoints and strict comparison |
| `MTPSurvivalDepthSelector.h` | 75–197, 235–284 | Rank, single rejected target, confirmation history and final reference |
| `MTPReversibleProposalGate.h` | 335–344, 346–494 | Pending priority, keep, return, cached comparison, trial start |
| `MTPDepthController.cpp` | 330, 364, 403–423, 518–545, 775–849, 909–983 | Fresh credit, eligibility, early evaluation, step increment, gate and resets |
| `QFN_MTP_DEPTH_RETRAINING_20261027.md` | 39–81, 117–146, 209–231, 244–249 | Physical and eligible fits, truncation forecast, guard and leave-one-prompt-out results |
| `QFN_MTP_VERIFIED_PROGRESS_20261028.md` | 18–31, 46–81, 141–167 | Boundary debt, selector semantics, sequential trial limitations |
| `QFN_MTP_TARGET_CONFIRMATION_20261028.md` | 13–33, 43–64, 119–147 | Defaults, bank ownership, fresh comparison and builtin chronology |
| `QFN_MTP_TP4_TUNING.md` | 15–19, 79–96, 105–130 | Refreshed panel, historical fixed-depth timings and work |
| `MTPDepthTraceSurvivalRecorded.h` | 15–705, 706, 707–1313, 1314 | Earlier greedy and stochastic Python requests and saved results |
| `MTPDepthTraceConfirmationRecorded.h` | 15–627, 628, 629–1229, 1230 | Three-confirmation requests and saved results |

## 1. Scalar acceptance and irreducible regret

### What the training evidence shows

`label_examples` chooses the highest measured whole-request decode rate, breaking ties toward the smaller depth. A training-only startup can take precedence inside a tolerance. `learn_rules` sorts each domain/depth lane by acceptance, minimizes the number of contiguous regions, then favors startup coverage and log relative throughput. Each target must pass the economic band and support tests on every training point in its region. Line 738 emits vacuous zero/full rate thresholds of 1 and 0. **Positive moves still require positive full-prefix evidence** through `promotion_supported`. The scalar theorem applies to policies observing only the scalar. At depth 1 the full indicator is already determined by the accepted count.

| Stochastic TRAIN prompt | Physical depth-1 aggregate | Eligible Observe | Acceptable targets in the original collision |
|---|---:|---:|---|
| builtin | 369/399 | 123/133 | 5, 6, 7 |
| Python | 369/399 | 123/133 | 4, 5, 6 |
| telemetry | 369/399 | 123/132 | 3, 4 |

The three-way intersection is empty. The first two sets share 5 and 6. Clipping changes the eligible denominator for telemetry. After that correction stochastic training reached 135/135, yet six of 30 held-out examples were uncovered and 24 were wrong. Economic accuracy was 0% and maximum matched loss was 9.3894%. TRAIN-only leave-one-prompt-out worst losses were 20.59% greedy and 20.56% stochastic. These comparisons establish poor transfer independently of the original collision.

The generated table is a frozen diagnostic artifact. The active measured cost path calls the survival selector. The following parts per million are exact inclusive endpoints with first-match priority and promotion support.

| Depth | Ordered cuts, including outer endpoints | Targets in order |
|---:|---|---|
| 1 | 783216, 928315, 943008, 977099, 1000000 | 5, 4, 7, 5 |
| 2 | 702830, 856383, 925537, 979885, 1000000 | 5, 4, 7, 5 |
| 3 | 636015, 789118, 884930, 977273, 1000000 | 5, 4, 7, 5 |
| 4 | 540625, 742308, 830792, 947727, 1000000 | 5, 4, 7, 5 |
| 5 | 0, 621179, 780952, 926786, 1000000 | 4, 5, 7, 5 |

For example, 928315 still maps to 5 at depth 1. The first integer ppm mapping to 4 is 928316. The reversals disprove monotonicity of this fit. They alone say nothing about the cost of imposing monotonicity.

### Exact collision on common exposures

Let \(S_i=\Pr[L\ge i]\), with \(S_0=1\) and nonincreasing nonnegative entries through \(D\). Define

\[
E(S,j)=1+\sum_{i=1}^j S_i,\qquad
v_S(j)=E(S,j)/C_j,\qquad
\bar\alpha_d=(E(S,d)-1)/d.
\]

For \(2\le d\le D\), set \(m=\lfloor d/2\rfloor\) and \(p=m/d\). Law B puts mass \(p\) at \(D\) and the rest at zero. Law T always stops at \(m\). Both give exactly \(m\) expected accepts at \(d\). A finite realization uses \(d\) runs, with \(m\) full runs in B and \(d\) identical runs in T. Even depths give the familiar 50/50 mixture. Odd depths need the adjusted mass for a deterministic cliff. Full and zero counts can distinguish these two laws.

For a cutoff \(t\) and surviving mass \(p\), progress is \(1+p\min(j,t)\). A sufficient condition for unique optimality at \(t\) is positive strictly increasing prices and \((3+j) C_t < (3+t) C_j\) for every positive \(j<t\), with \(p\ge1/3\). This condition works for arbitrary caps when the two cutoffs satisfy it. For both measured tables, \(D=15\), the proof checks it at 15 and every possible \(m\) from 1 to 7. Thus B uniquely chooses 15 and T uniquely chooses \(m\), even when the observed depth itself is 15.

At \(d=1\) use the same surviving mass \(123/133\) at cutoffs 15 and 1. More generally all cutoffs work with price \(4+j\) and any common \(p\in[1/3,1]\). The TP4 tables allow every cutoff **except 8** in that range. Indeed \(E_7\ge 1+7S_8\ge8S_8\), so \(E_8/E_7\le9/8\). Both tables have \(C_8/C_7>9/8\). No valid tail can make 8 beat 7 on the same distribution. At \(p=0\) increasing costs force depth 1.

### Bayes loss

For distinct unique winners \(a,b\), let \(\Delta_i\) be the positive difference between the best and second-best rates for prompt \(i\). A common scalar forces a common distribution over actions. Every action misses at least one optimum. Under equal prompt priors the expected regret of any such rule is at least \(\min(\Delta_1,\Delta_2)/2>0\). A deterministic rule is a point mass. This argument conditions on an identical observed feature, without making a sampling-noise assumption.

The exact minimum is \((v_B(a)+v_T(b)-\max_j(v_B(j)+v_T(j)))/2\). The suite evaluates every action with rational arithmetic. Below, rates are rounded to four decimals in verified tokens/s. The best common action is the same under both laws. These are constructed populations, so the magnitudes apply to the stated mixture.

| d | Scalar | Winners | Common action | Greedy minimum | Greedy bound | Stochastic minimum | Stochastic bound |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 123/133 | 15, 1 | 15 | 19.2069 | 2.2591 | 19.0970 | 2.3943 |
| 2 | 1/2 | 15, 1 | 2 | 18.5272 | 1.1498 | 18.3768 | 1.2279 |
| 3 | 1/3 | 15, 1 | 1 | 9.0539 | 0.7147 | 9.0540 | 0.7703 |
| 4 | 1/2 | 15, 2 | 2 | 14.8563 | 1.1498 | 14.7852 | 1.2279 |
| 5 | 2/5 | 15, 2 | 2 | 10.2564 | 0.8887 | 10.2030 | 0.9533 |
| 6 | 1/2 | 15, 3 | 3 | 12.6254 | 1.1498 | 12.6434 | 1.2279 |
| 7 | 3/7 | 15, 3 | 3 | 9.9006 | 0.9633 | 9.9226 | 1.0318 |
| 8 | 1/2 | 15, 4 | 4 | 11.1262 | 1.1498 | 11.1180 | 1.2279 |
| 9 | 4/9 | 15, 4 | 4 | 9.3260 | 1.0048 | 9.3218 | 1.0754 |
| 10 | 1/2 | 15, 5 | 5 | 8.7040 | 1.1498 | 8.7514 | 1.2279 |
| 11 | 5/11 | 15, 5 | 5 | 7.5166 | 1.0312 | 7.5630 | 1.1031 |
| 12 | 1/2 | 15, 6 | 6 | 7.0429 | 1.1498 | 7.0417 | 1.2279 |
| 13 | 6/13 | 15, 6 | 6 | 6.2219 | 1.0494 | 6.2222 | 1.1223 |
| 14 | 1/2 | 15, 7 | 7 | 5.6174 | 1.1498 | 5.6631 | 1.2279 |
| 15 | 7/15 | 15, 7 | 7 | 5.0422 | 1.0628 | 5.0865 | 1.1364 |

## 2. What the selector can certify

### Integer bounds and ranking

An eligible, unclipped, non-stopped run with accepted prefix \(l\) verifies \(1+l\) states. Let \(R,A,Z,F\) count runs, summed accepts, zeros and full runs at \(d\). The controller uses \(V=R+A\) for the comparison. The emitted ledger \(Y\) differs by boundary debt, with \(V=Y+\text{incoming}-\text{outgoing}\). A pending comparison may have a different number of runs from its reference.

For \(k<d\), write \(n=R-Z-F\), \(s=A-dF\). At \(d=2\) both accepted endpoints are \(F+n\). For \(d\ge3\), write \(s-n=q(d-2)+u\), \(0\le u<d-2\). Then

\[
\ell=kF+n+q(k-1)+\min(u,k-1),\qquad h=kF+\min(s,kn).
\]

At \(k=d\) both equal \(A\). For \(k>d\) they are \(A\) and \(A+(k-d)F\). The Lean module reuses [MTPSurvivalInterval](../MLResearch/MTPSurvivalInterval.lean)'s `acceptedInterval`, `scoreClass` and proof of attainable extrema. `interval_sound` specializes the proof directly to an arbitrary latent list clipped at both depths. This also covers a bounded observed tuple by taking the tuple itself as the latent list.

The incumbent is its own class. For a different candidate, \((R+h)C_d\le(R+A)C_k\) means Dominated. Otherwise \((R+\ell)C_d>(R+A)C_k\) means Supported. The remaining case is Unresolved. Exact Python integers implement the same fraction order as the overflow-avoiding C++ comparator. Invalid inputs raise `ValueError` in the Python adapters.

* **No conservative upward win.** For \(k>d\), \(\ell=A\). Strictly increasing prices and \(R>0\) give \((R+\ell)C_d<(R+A)C_k\). This holds even when every run was full. Any Supported candidate is therefore downward and takes priority over every Unresolved candidate.
* **No adjacent unresolved tie.** At \(d-1\) both endpoints equal \(A-F\). This candidate is either Supported or Dominated. The comparator would prefer the cheaper of two equally distant neighbors, but the unresolved branch cannot present that pair.
* **A realizable downward tie.** At \(d=9\), prefixes \([1,8,9,9,9]\) give \(R=5,A=36,Z=0,F=3\). Candidates 7 and 11 have progress intervals \([34,35]\) and \([41,47]\). Both are Unresolved. Neither neighbor can win and there is no Supported candidate. On both tables \(47/C_{11}>35/C_7\), yet distance ties and \(C_7<C_{11}\) select 7. The ordering ignores optimistic magnitude. Repetition scales summed scores, while per-run upside stays bounded.

Supported candidates compete first on lower progress per cost. Ties and all unresolved comparisons use the lexicographic key \((|k-d|,C_k,k)\). A failed target alone is excluded when the current verified rate is at least its cached trial rate. A lower current rate can reopen it. All-full conclusions below assume no such veto.

### Exhaustive check

Each feasible tuple has unit weight. For \(1\le R\le16\) enumerate \(Z,F\) with \(Z+F\le R\) and every \(n\le s\le(d-1)n\). This forces \(n=s=0\) at depth 1. Test every alternative among 1–15. The suite also enumerates small prefix multisets independently to check exact lower and upper extrema through depth 7 and five runs.

| Profile | Tuples | Upward comparisons | Upward Supported | Unresolved proposals | Adjacent tie wins | Farther downward ties | Of those, higher upward ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|
| Greedy | 366,420 | 1,501,080 | 0 | 60,895 | 0 | 2,033 | 494 |
| Stochastic | 366,420 | 1,501,080 | 0 | 62,213 | 0 | 2,427 | 1,093 |

Among unresolved proposals the adjacent share is exactly 0/60,895 and 0/62,213. Conditioning on the presence of two unresolved neighbors would have a zero denominator. Farther ties account for 2,033/60,895 (3.339%) and 2,427/62,213 (3.901%). The counts measure combinatorial incidence. Deployment frequencies require a distribution over windows.

### Full acceptance and recorded trajectories

All-full evidence makes lower and upper progress \((\min(d,k)+1)R\) and \((k+1)R\). Both price tables have exactly one inversion of full progress per cost among all 105 ordered pairs with \(d<k\). Greedy gives \(8/64089>9/72849\), stochastic \(8/64427>9/73224\). With all depths available and no veto, the exact proposal is

| Incumbent | Proposal |
|---|---|
| 1–6 or 9–14 | UnresolvedProbe at \(d+1\) |
| 7 | UnresolvedProbe at 9, since 8 is Dominated |
| 8 | SupportedProbe at 7 |
| 15 | Hold |

Thus full windows at 3, 4 and 5 really do require separate upward steps. A blocked neighbor can change the winner even there. Partial windows can also jump.

The suite embeds each `kGreedyTrainPythonExpected` and `kStochasticTrainPythonExpected` window array, expanding the constant four runs in the last fixture. It reconstructs banks from saved transaction prefix and emission columns, checks executed depth before consuming feedback, skips flagged terminal clipping, compares all 53 windows and checks total emissions and probe outcomes. It checks retained streaks on the confirmation fixtures. The survival fixtures predate target confirmation and use immediate probes, modeled by \(K=1\). This is a chronology check on actual visited depths. It makes no claims about unrecorded alternatives or native ABI certification.

| Python baseline | Transactions | Windows | Probes / keeps / returns | Depth changes shown as transaction → new depth |
|---|---:|---:|---:|---|
| Survival greedy | 71 | 15 | 8 / 5 / 2 | 4→1, 12→2, 20→3, 24→2, 32→4, 40→3, 48→4, 52→3, 60→5, 68→6 |
| Survival stochastic | 57 | 12 | 6 / 4 / 2 | 4→6, 8→5, 16→7, 20→5, 28→3, 36→4, 44→5, 52→6 |
| Confirmation greedy | 58 | 13 | 1 / 0 / 1 | 28→6, 32→5 |
| Confirmation stochastic | 56 | 13 | 1 / 1 / 0 | 44→6 |

The last greedy survival probe is pending at end of response. In stochastic survival the 3→4→5→6 climb starts probes at transactions 36, 44 and 52 with \(F=2,2,3\) out of four. The **pending** banks ending at 32, 40, 48 and 56 have \(F=4\) and are kept. Describing 28–56 as continuously full would conflate proposals with trials. The greedy 3→5 at transaction 60 follows a failed 4, illustrating why the veto matters.

## 3. Confirmation cost, variance and drift

### Exact cadence

Let \(K\) be the required matching confirmations, \(r\) minimum runs, and \(w\) cooldown. The ordinary full window is 16. A nonhold can close early when cooldown and minimum samples are satisfied. A hold waits for the full window. The gate always resolves a pending trial at \(r\) eligible runs. Every completed bank is consumed once. A changed target restarts the streak at one, a hold clears it, and only the final confirming bank supplies the reference.

On a fresh request the cooldown counter starts at \(w\). A trial start resets it to zero. During the trial it advances by \(r\), and a keep leaves it there because the depth stays unchanged. A return changes depth and resets it. Thus a first confirming bank needs at least \(\max(r,w-c)\) runs given credit \(c\). For an uninterrupted sequence of \(\Delta\ge1\) successful **one-step** trials, through the last keep, the fresh lower bound is

\[
(K+1)r+(\Delta-1)\bigl(\max(r,w-r)+(K-1)r+r\bigr).
\]

The Lean parameter `K` in `Cadence` counts the **additional** confirmations, so it equals \(K-1\) in this display. The bound counts eligible transactions. It is attained at the defaults with immediate, stable nonhold proposals. A first move after a return uses credit zero. Additional holds, target changes or full-window flushes can delay completion. Jumps change the number of trials required.

At \(K=3,r=4,w=8\) a fresh uninterrupted climb enters each trial after transactions 12, 28 and 44 and completes at 16, 32 and 48. Charging eight extra idle runs per cycle double counts cooldown. A fresh depth-2 synthetic response with full accepts, no boundary debt and cap 5 isolates recovery from overshoot. It prices even the final clipped run at the requested depth, excludes that run from learning, and divides 255 by elapsed seconds.

| Synthetic policy | Enter 5, tx / tokens | Keep 5, tx / tokens | Total tx | μs | tok/s | vs fixed 5 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 5 | start | — | 43 | 2,350,036 | 108.509 | — |
| Immediate probe | 20 / 84 | 24 / 108 | 49 | 2,500,840 | 101.966 | −6.03% |
| Three confirmations | 44 / 180 | 48 / 204 | 57 | 2,696,968 | 94.551 | −12.86% |

In the **measured builtin** run the controller started at 5, spent 32 transactions at 2 and reached 5 again after 208 emitted tokens. The original confirmation study reports −13.984%. The refreshed tuning panel gives 76.80 vs 89.26 tok/s (−13.96%). The synthetic example shows the scale of delayed recovery. The Python fixtures contain different prompts and cannot reconstruct the builtin timing. Pooling left all four observed builtin verdicts unchanged.

### Statistical cost of the sequential test

Under equal window-mean variance \(v>0\), zero cross-covariances and an uncorrelated trial of the same variance, the pooled incumbent has variance \(v/K\). Keeping one reference multiplies its variance by \(K\). The variance of trial minus reference changes from \(v+v/K\) to \(2v\), a factor \(2K/(K+1)\), or **1.5×** for three windows. The reciprocal \((K+1)/(2K)\) describes the reduction from pooling. Disjointness alone gives no independence, especially after conditioning on matching targets.

For true rates \(b>t\), the strict gate keeps an inferior trial exactly when a shift **in trial rate units** satisfies \(\delta>b-t\). Equality returns. A worsening phase can symmetrically reject a better action. The gate computes \(V/(RC)\) on each side, so a shift in expected accepted tokens must first be divided by the trial cost.

The synthetic stochastic model uses greedy prices, depth 5 vs 6, four runs per bank and independent horizon draws. A hard run has \(L=1\). An easy run has \(L=5\) or \(6\), with conditional probability \(q\) of 6. The easy probability is \(p=0.70\) in the reference and \(p+s\) in the trial. At the reference phase, progress means are \(2+4p\) and \(2+(4+q)p\). Use \(q=0.4\) for an inferior trial and \(q=0.8\) for a superior one. The trial rate shift is \(s(4+q)/C_6\).

The program sums exact binomial masses conditional on the selector actually proposing 6, which occurs at two or more easy reference runs with probability 0.9163. Earlier independent matching windows cancel under this conditioning. Each column uses its own true ranking at the **reference phase**. These scenarios illustrate sensitivity to a plausible change in difficulty. The probabilities are illustrative inputs, with no calibration to production drift.

| Easy-probability shift | False keep | False return |
|---:|---:|---:|
| −0.15 | 22.2639% | 63.7891% |
| 0 | 38.4625% | 43.7854% |
| +0.15 | 57.8909% | 22.9989% |

## 4. Frontier coupling and phase precession

Let a periodic stream have horizon \(L(r)\) at phase \(r\in\mathrm{Fin}(P)\). A deterministic transition advances to

\[
T_d(r)=(r+1+\min(L(r),d))\bmod P .
\]

At every fixed phase, increasing depth weakly increases acceptance. If \(x\) is a closed cycle in transition order, advancing permutes its uniform occupation measure. Hence that measure is stationary and every complete traversal has the same mean progress. The verified rate on these phases is
\[
v(d;x)=\frac{1+\sum_i\min(L(x_i),d)/|x|}{C_d}.
\]
A forecast changes only \(d\). Actual execution also replaces \(x\) by the new orbit. The statements concern the orbit reached from phase zero. Deterministic chains can have other invariant measures and need not converge pointwise to stationarity.

**Depth 5 to 6.** Take \(L=[6,0,0,6,6,6]\). Depth 5 advances six tokens from phase zero and stays there. At depth 6 every stride is either seven or one, so the phase advances by one modulo six. The cycle visits all six phases. Accepted drafts fall from five to four per transaction and progress falls from six to five. The rate falls even at equal prices. The horizon \(5-r\) would never expose the sixth draft and would give identical transitions.

**Depth 4 to 3.** Take \(L=[0,0,2,2,4,4]\). The depth-4 orbit is \([0,1,2,5,4,3]\). Exact truncation on those starts retains 10 of 12 accepted drafts. The depth-3 orbit is \([0,1,2,5,3]\), skipping phase 4 and accepting only seven drafts over five transactions. Both frozen price laws reverse the sign of the forecast.

| Period | Move | Cycle lengths | Old progress | Same-input progress | New-orbit progress | Greedy forecast | Greedy realized |
|---:|---|---|---:|---:|---:|---:|---:|
| 6 | 5→6 | 1 / 6 | 6 | 7 | 5 | +7.379% | −23.301% |
| 6 | 4→3 | 6 / 5 | 3 | 8/3 | 12/5 | +1.264% | −8.863% |
| 256 | 5→6 | 43 / 50 | 256/43 | 298/43 | 256/50 | +7.139% | −20.846% |
| 493 | 4→3 | 112 / 138 | 493/112 | 433/112 | 493/138 | +0.057% | −7.542% |

The last two rows are **calibrated constructions**. The period-256 witness uses 42 six-token strides and one four-token stride at depth 5. It maximizes the unused sixth tail at full depth-5 starts. At depth 6 it uses 50 compatible strides totaling 256. The period-493 witness joins fifteen 20-token blocks to a common suffix. Depth 4 takes four transactions per block. Depth 3 takes six in eleven blocks and five in four blocks. The suffix takes 52 transactions at either depth. The resulting changes round to the reported long-Python +0.057% forecast and −7.54% outcome. Many horizons can yield these totals. Neither construction recovers private phase labels.

| Fixed depth | Drafts | Accepted | Verifier calls | Frozen estimate, tok/s | Historical median, tok/s |
|---:|---:|---:|---:|---:|---:|
| 5 | 215 | 213 | 43 | 108.51 | 108.43 |
| 6 | 300 | 206 | 50 | 85.89 | 86.01 |

The historical drop is \(86.01/108.43-1\), approximately −20.7%. The estimates use \(255\cdot10^6/(\text{calls}\cdot C_d)\). The shared denominator cancels in the ratio. The period-256 fit reproduces the work counts exactly. Frozen prices give estimates within 1% of each measured median. The counts and median times alone do not establish a unique mechanism behind the measured loss.

## Design implications for Tracks 105–107

| Follow-up | Proposed comparison | What to measure |
|---|---|---|
| 105 · Trainer | Compare a scalar baseline with eligible prefix statistics, censoring flags and a policy that can defer or request a probe. Preserve a separate physical-work ledger. | Per-prompt coverage, regret, unsupported actions, and complete held-out responses. Split by prompt before startup choice and fitting. At depth 1 extra counters cannot recover the unseen tail. |
| 106 · Selector and gate | Compare the current unresolved ordering with an explicit, reversible return to a priced startup anchor. Include the pending cost, remaining budget, cache and exposure bias. Test pooling and drift controls separately. | Time and tokens to enter and to keep a depth, opportunity cost of rejected probes, rank changes at distances ≥2, and paired keep/return outcomes. Include 7→9 and 8→7 as regression cases. |
| 107 · Frontier | Compare fixed and adaptive actions from matched starting contexts, then follow each policy's own token frontiers. Use the two six-phase examples as sign tests. | Whole-response time, physical runs, phase occupancy, token identity, boundary debt and clipping. Stop historical replay at the first unsupported depth and collect fresh runs for divergent policies. |

These are proposed experiments. The confirmation study reports six of ten speed comparisons passing the diagnostic and explicitly separates correctness from economics. These results supply no new production qualification.

## Lean theorem index

All entries are in `MLResearch.MTPTrainerNonIdentifiabilityAndRatchet`. Kernel reduction checks finite prices and small cycles. The remaining statements use arbitrary lists, numerical inequalities or finite sums as appropriate.

| # | Public theorem | Result |
|---:|---|---|
| 1 | `rocm_costs_strict` | Positive, strictly ordered costs for every measured pair |
| 2 | `full_rate_order` | Unique inversion of full-progress rates |
| 3 | `cliff_survival` | Two-atom tails satisfy the survival constraints |
| 4 | `cliff_progress` | Closed form for cutoff progress |
| 5 | `cliff_unique` | Sufficient price and survival conditions for a unique cutoff optimum |
| 6 | `depth_one_total` | Arbitrary finite cap and target for the linear price example |
| 7 | `depth_one_ambiguity` | All 14 attainable targets at a common high first survival under TP4 |
| 8 | `depth_eight_dominated` | Strict dominance of 8 by 7 for every common survival law |
| 9 | `scalar_collision` | General bimodal and deterministic collision with distinct optima |
| 10 | `rocm_collision` | Both ROCm laws and every observation depth 2–15 |
| 11 | `best_has_margin` | Positive separation for each unique finite maximizer |
| 12 | `bayes_regret_floor` | Equal-mixture lower bound for every scalar action distribution |
| 13 | `rocm_regret` | Positive policy-independent regret at each depth 1–15 |
| 14 | `generated_reversals` | Inclusive endpoints and failures of both monotone orders |
| 15 | `interval_sound` | Truncation and extension bounds on every latent tuple |
| 16 | `upward_support_impossible` | Strict lower-score loss precludes upward support |
| 17 | `downward_tie` | Lower-cost symmetric candidate wins in either comparison order |
| 18 | `adjacent_decided` | Point interval at the preceding depth rules out an unresolved tie |
| 19 | `actual_downward_tie` | Realizable distance-two win despite higher upward optimism |
| 20 | `full_window_classes` | All distinct-depth classifications on every nonempty full bank |
| 21 | `full_window_proposal` | All-full winner below cap without a veto, including both exceptions |
| 22 | `confirmation_tax` | Sum of eligible-run lower bounds with correct cooldown credit |
| 23 | `discarded_window_variance` | Reference and comparison variance ratios for diagonal covariance |
| 24 | `drift_threshold` | Strict false-keep threshold and equality return |
| 25 | `same_input_monotone` | Pointwise and aggregate monotonicity on fixed phases |
| 26 | `trajectory_on_cycle` | All iterates follow a certified cycle |
| 27 | `stationary_cycle` | Invariance of the uniform cycle average for any real test function |
| 28 | `repetition_cycles` | Fixed point and six-phase orbit from the same start |
| 29 | `repetition_means` | Exact fixed, precessing and same-input accepted means |
| 30 | `precession_collapse` | Strict rate loss even for equal costs |
| 31 | `truncation_cycles` | Closed orbits and missing phase under truncation |
| 32 | `truncation_paradox` | Strict positive forecast and strict negative realized change on both profiles |

## Reproduction

Run from the repository root with the existing Lean dependencies and Python 3.10 or later. The experiment uses only the standard library, has no randomness and does no file or network reads for its inputs.

```bash
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/MTPTrainerNonIdentifiabilityAndRatchet.lean
python3 -B -Werror mtp_trainer_nonidentifiability_ratchet_experiments.py
```
