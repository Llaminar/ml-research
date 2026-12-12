# Track 102 · When to move a resident expert

**Use signed work credit for a reversible pair with a fixed, symmetric movement price.** Start in A with $\Delta=-C$. Each service observation adds $c_A-c_B$ and saturates at $\pm C$. Change sides only at the opposite endpoint. The competitive factor is exactly **3** with divisible service, compared with **4** for credit that resets after losing just $C$. A one-way promotion has a different break-even rule and factor **2**.

The result depends on when the scheduler can act. A completed 16-token histogram can already contain more than $3C$ in avoidable service. **A controller acting only after publication has no unconditional 3× guarantee.** On the 96 simulated traces below its worst observed factor was 2.912. One deliberately oversized task takes it to 101.

[Lean proofs](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean) · [Reproducible simulation](../rebalancer_online_skirental_bellman_experiments.py) · [Results](#benchmark) · [Theorem index](#lean-index)

## What changes at ff587b6073

The [economy policy](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthority.h#L297-L325) delegates several defaults to the [shared device policy](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/DeviceMoERebalancePolicyShared.h#L45-L100). The [planner](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp#L1135-L1180) floors the positive one-window makespan difference times the token horizon divided by observed tokens. The result has to exceed transfer/repack plus interference and the minimum net benefit, which defaults to zero. The ratio is 16 at the initial 16-token cadence and 2 at the 128-token ceiling.

| Existing field | Default | Proposed role for a single feasible pair |
|---|---:|---|
| `payoff_horizon_tokens` | 256 | Accumulate actual excess service, or estimate residual life in the stochastic model. |
| `minimum_residency_generations` | 2 | Let the $2C$ credit span determine the return time. |
| `admission_min_hits` | 2 | Use estimated service savings per window and their uncertainty. |
| `admission_min_seen` | 2 | Use effective sample size in the standard error. |
| `score_margin_permille` | 1250 | Replace the demand ratio with a confidence margin in time units. |
| `admission_decay_wave_period` | 4 | The old two-bit count shifts right every four waves. Retire this with the count. |

The [score test](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/DeviceMoERebalancePolicyShared.h#L345-L370) requires strict improvement and, above 1000, promoted mass times 1000 at least demoted mass times the margin. Historical and current weights default to 3 and 1. These are distinct from the one-window payoff projection. Keep phase, capacity, cohort, consistency and publication checks. The analysis assumes that both placements remain feasible and that the two service costs refer to the same workload, participants and background plan.

Use a positive **exposed** cost per direction. For example, $C=I_c+g_c\tau_{\rm lag}$ can price interference and forgone gain in a deterministic model. If the Bellman model already discounts those missing windows, exclude that same lag loss from $C$. A reciprocal wave is one transaction. Price it once.

## One-way purchase

Write $G=\sum g_t$ for the loss of remaining cold, with $g_t\ge0$. The clairvoyant pays $\min(G,C)$. On a continuous stream, rent until $\theta>0$ and buy at equality. For $G<\theta$ the cost is $G$ and the ratio is bounded by $\max(1,\theta/C)$. For $G\ge\theta$ the cost is $\theta+C$ and the denominator is smallest at the crossing. Thus

$$
\mathrm{CR}(\theta)=\frac{\theta+C}{\min(\theta,C)}
=1+\max\{\theta/C,C/\theta\}.
$$

Only $\theta=C$ attains two. A constant unit-rate stream reduces any deterministic policy to its first buying time. Stopping at that time gives the same lower bound. An immediate purchase loses arbitrarily much on tiny demands and waiting forever loses arbitrarily much on long ones.

* **After a window.** At first crossing, previous rent is below $C$ and the increment is bounded by $g_{\max}$. Total cost is at most $2\,\mathrm{OPT}+g_{\max}$. Without a crossing the cost equals OPT.
* **Before request B.** For integer price $B\ge1$ and unit rent, pay for $B-1$ requests and buy on request $B$. The worst ratio is $(2B-1)/B$. Buying after request $B$ would pay one more unit.
* **Random threshold.** For an oblivious horizon draw $X=C\log(1+U(e-1))$ for uniform $U$ on $[0,1]$. The density is $p(x)=e^{x/C}/((e-1)C)$ on $[0,C]$. With $m=\min(G,C)$ the integral in Lean is

$$
\int_0^m (x+C)p(x)\,dx+G\int_m^C p(x)\,dx
=\frac{e}{e-1}m \approx 1.582\,m .
$$

For a matching randomized lower bound, take an independent demand with survival $e^{-x/C}$ up to $C$, placing the residual mass $1/e$ at $2C$. Every fixed purchase time $x\le C$ costs $C(1-e^{-x/C})+Ce^{-x/C}=C$ in expectation. Later purchases cost at least $C$, as does never buying. Expected OPT is $C(1-1/e)$. Averaging over purchase times proves the lower bound. The Lean result proves the achieving integral.

**Two distinct extrapolation failures.** Write $H$ in windows. For $H\ge2$, $g=C/(H-1/2)$ passes the strict test $gH>C$. Ending after that observation gives $(g+C)/g=H+1/2$. For fixed $H$ and $g\le C$ this single-window loss is bounded by $1+H$. Unbounded loss at fixed $H$ arises when the rule keeps **rejecting** small gains. Repeat $g=C/H$ under a strict test, or use $C/(2H)$ for slack. Rent grows without limit while OPT buys once. These witnesses isolate the payoff rule. A cold candidate may need earlier observations to pass the separate seen-count filter.

## Reversible placement

Let $R$ be the radius of the work interval. For the work-function algorithm (WFA), $R=C$. Set $w_0(A)=0,w_0(B)=R$. For $x=w(A)+c_A$ and $y=w(B)+c_B$ update

$$
w'(A)=\min(x,y+R),\qquad w'(B)=\min(y,x+R).
$$

The state includes an optional move **after** the last service. The initial $R$ lets the optimizer move before the first task. Induction over all $2^n$ service trajectories gives each endpoint minimum, so the free-terminal optimum is their minimum. The difference always has magnitude at most $R$. Subtraction gives

$$
\Delta'=\operatorname{clip}_{[-R,R]}(\Delta+c_A-c_B).
$$

Switch A to B at $+R$, B to A at $-R$. Positive saturation can erase earlier evidence. After reaching $+C$, hitting $-C$ requires **some suffix** of the intervening tasks with $\sum(c_B-c_A)\ge2C$. For example, another $+5C$ followed by $-2C$ still causes a return. The entire interval has net forward advantage $3C$. The rule limits reversals by their service cost, with no minimum number of generations.

### Potential and exact constants

Let $s$ be the active side, $\bar s$ its peer and $k=1+C/R$. The cumulative cost satisfies

$$
\mathrm{ALG}+kR\le w(s)+k\,w(\bar s).
$$

Initially both sides equal $kR$. On a stay, active work rises by exactly its service charge, and peer work cannot decrease for nonnegative service. On a move, let $x,y$ be the **previous** active and peer work, and $b$ the peer service. The new active and peer work are $y+b$ and $y+b+R$. The right side rises by

$$
(y-x)+(1+k)b+kR = C+b+[R-(x-y)]+kb .
$$

In the revealed-task model the scheduler sees both costs before choosing where to serve and spends $C+b$. At constant rates, a divisible crossing also spends the outstanding differential $R-(x-y)$ before switching. Both fit the same budget. Lipschitz continuity bounds the right side by $(1+k)\min w+kR$ for $k\ge1$. The initial offset cancels exactly.

| Credit rule | Radius | Bound | Two divisible tasks attaining it | ALG / OPT |
|---|---:|---:|---|---:|
| Signed WFA | $C$ | $3\,\mathrm{OPT}_C$ | $(2C,0),(0,2C)$ | $6C/2C$ |
| Reset after losing $C$ | $C/2$ | $4\,\mathrm{OPT}_C$ | $(C,0),(0,C)$ | $4C/C$ |

In incumbent coordinates $q=R+\Delta$ in A and $R-\Delta$ in B. Add incumbent minus peer service, reflect at zero and reset on reaching $2R$. This proves the reset interpretation for $R=C/2$, still paying $C$ per switch. Its smaller comparator satisfies $\mathrm{OPT}_{C/2}\le\mathrm{OPT}_C$. On the $C$-alternation WFA stays in A and achieves OPT. With revealed tasks the sharp ratios are suprema. Split each phase into its total less $\epsilon$ and a final $\epsilon$ to approach them.

**Why three is optimal for deterministic schedulers.** Charge $\epsilon<C$ on the incumbent before every revealed task and zero on its peer. With total offered charge $D$ and $m$ moves, ALG pays $D+m(C-\epsilon)$. The two fixed paths give $2\,\mathrm{OPT}\le D+C$ in sum. Following the opposite of each pre-task incumbent gives $\mathrm{OPT}\le(m+1)C$. Hence $\mathrm{ALG}\ge(3-\epsilon/C)\mathrm{OPT}-2C$. If OPT stays bounded the ratio diverges as $D$ grows. Otherwise let the horizon grow and $\epsilon$ shrink. This adversary argument is separate from the formal upper bounds and sharp witnesses.

**After service**, each instantaneous boundary move can add its crossing overshoot. For $m$ moves and $|c_A-c_B|\le D_{\max}$ the bound becomes $3\,\mathrm{OPT}+mD_{\max}$ by comparison with the divisible run on the same trace. One task $(100C,0)$ already costs $101C$ with a terminal boundary move, against OPT of $C$. Further execution delay or blocked moves require a separate model.

## Geometric stopping and uncertainty

Assume stationary gain $g\ge0$, continuation probability $0\le\gamma<1$, no new information except survival, cost paid now, and first usable service after $\tau$ windows. Relative to **never** moving,

$$
M=\sum_{j=0}^\infty\gamma^{\tau+j}g-C
=\frac{\gamma^\tau g}{1-\gamma}-C,\qquad
V=\max(M,\gamma V)=\max(0,M).
$$

Waiting one step and reconsidering has value $\gamma V$. A planned delay of $j$ steps pays $M$ conditional on survival and zero otherwise, hence $\gamma^jM$ in expectation. No mixture of such delays beats the fixed point. Exercise strictly beats never moving iff $\gamma^\tau g>(1-\gamma)C$. At equality either choice is optimal. For positive $\gamma$ the gain cutoff is $(1-\gamma)C/\gamma^\tau$. For $\gamma=0$ and positive lag the first benefit never arrives. Increasing continuation raises gross value, and increasing lag reduces it.

At zero lag the only positive horizon giving the same decision for **every** gain is $1/(1-\gamma)$ windows. Thus 256 tokens at 16 tokens per window implies $\gamma=15/16$ if the current window pays. If the first gain is next window, the effective horizon is $\gamma/(1-\gamma)$, and matching 16 requires $\gamma=16/17$. Estimate survival in the same units as the observations. A fixed token horizon need not fit both short chat and long decode.

For a lower confidence bound (LCB), let $\hat g=g+X$ with centered error and $\mathbb E X^2\le s^2$, $s>0$. On $X\ge t>0$, $(X+a)^2\ge(t+a)^2$ for $a=s^2/t$. Taking expectations gives Cantelli's bound $s^2/(s^2+t^2)$. Use

$$
z=\sqrt{(1-\delta)/\delta},\qquad
g_L=\max(0,\hat g-zs),\qquad
\gamma^\tau g_L>(1-\gamma)C.
$$

For a truly unprofitable move this event implies $X\ge zs$. Its probability at **one prespecified decision** is at most $\delta=1/(1+z^2)$. Lean proves this for finite weighted laws, including a conservative variance bound. For independent equally noisy windows, $s^2=\sigma^2/n$. For a stationary EMA with independent innovations and $0<\alpha\le1$, summing squared weights gives $s^2=\alpha^2\sigma^2/(1-(1-\alpha)^2)=\alpha\sigma^2/(2-\alpha)$. Correlated windows need a covariance adjustment.

This gives one risk parameter in place of separate score and sample cutoffs. More samples narrow the margin automatically. A plug-in sample variance, a biased shrinkage estimator, selection of the best pair, repeated looks or a wrong survival model can invalidate nominal coverage. For a finite family of prespecified tests use valid individual bounds with error budgets summing to the desired total. Adaptive selection needs conditional control or fresh evidence. The simulator's prior-regularized estimate is an engineering example without a coverage certificate.

## C++ decision helper

For one pair, initialize `Credit state{-C}` in A. Use signed nanoseconds with $0<C\le$ `INT64_MAX/2` and each nonnegative service cost at most `INT64_MAX/2`, checked before conversion. The estimate points **from the current placement toward the alternate**. Require finite inputs, nonnegative `se` and `z`, and `0 <= gamma < 1`. This C++17 helper returns a request. Use the published side until acknowledgement.

```cpp
#include <algorithm>
#include <cmath>
#include <cstdint>

enum class Mode { Work, Bellman, Both };
struct Credit {
    std::int64_t delta;
    bool request(bool inB, std::int64_t cA, std::int64_t cB, std::int64_t C,
                 double mean, double se, double z, double gamma, unsigned lag,
                 Mode mode) {
        delta = std::clamp(delta + (cA - cB), -C, C);
        const bool cross = inB ? delta == -C : delta == C;
        if (mode == Mode::Work) return cross;
        const double lower = std::max(0.0, mean - z * se);
        const double survival = lag == 0 ? 1.0 : std::pow(gamma, lag);
        const bool profitable = survival * lower > (1.0 - gamma) * C;
        return profitable && (mode == Mode::Bellman || cross);
    }
};
```

Feed one observation per epoch, suppress duplicate in-flight requests and reinitialize at the actual side if the pair, cost or accounting baseline changes. Keep `DeviceMoERebalanceCadenceRecipe.h`'s publication, maintenance under the original nonzero device predicate, and acknowledgement sequence. Do not reset signed credit on a successful switch. A full transaction still needs measured repricing and all feasibility checks.

* **Adversarial service.** Run `Work` alone. A shadow LCB can predict useful candidates or pre-stage data if that adds no uncharged costs and never delays a crossing.
* **Stationary service.** Use `Bellman` when gain and residual life have defensible estimates. Continuing to re-estimate after a move is a heuristic extension of the one-way stopping model.
* **Both tests.** A veto can keep a losing placement forever. Allowing early moves can also destroy the work budget. Evaluate `Both` separately. It inherits neither the 3× bound nor Bellman optimality. With post-service evidence, report realized overshoot, delay and rejected moves in any mode.

## Benchmark

### Inputs and assumptions

The [Batch 20 archive](qfn_batch20_outofsample_validation.json) records prompt statistics. The experiment generates individual pair trajectories from those statistics. In `track63b_cross_prompt_residency_and_rescues.by_C["50"]`, the top-50 decode masses for prose and held-out code/math are 0.857661 and 0.796573. The corresponding other-domain lists hit 0.272446 and 0.234274. Multiply each mass by $10/50$ to model a representative expert's per-token hit probability. A is the prose placement and B is the code placement. The requested **0.059** is the **prefill** Jaccard. Decode Jaccard is 0.131. The shift experiment uses the prefill statistic to scale the new contrast by the equal-size turnover fraction $(1-J)/(1+J)=0.888574$.

The [live Q4_K_XL profile](qfn_live_numerical_profile_q4kxl.json) supplies 48 layers, 512 routed experts, top-10 routing and `router_decode.per_layer[].windows["16"].mean`. Each window samples one layer and scales both probabilities by its inverse mean distinct count, normalized across layers. Draw independent Bernoulli hits for each member. For counts $a,b$, charge $(\max(b-a,0),\max(a-b,0))$ times the per-hit cost. Ratios therefore measure avoidable time. They exclude all service common to both sides.

The pinned `EXPERT_OVERLAY_TIER_MIGRATION_DESIGN.md`, lines 1735–1747, reports a Qwen 3.5 35B-A3B **CPU NodeTP** reciprocal wave of 17.091 ms plus 5.168 ms interference, giving $C=22.259$ ms. It projects 2,603.981 ms over 65,536 routed tokens. Dividing this rate by the code-domain hit probability difference gives 353,314 ns per excess hit after rounding. This is a cross-workload scale assumption. The numbers below are synthetic estimates, with no QFN hardware latency claims.

| Regime | Construction per trace |
|---|---|
| Steady | 125 code windows, 2,000 tokens |
| Burst | 1–4 code windows, 16–64 tokens, six traces per length, then idle |
| Ping-pong | 120 windows alternating code and prose every 10 windows |
| Shift | 48 prose windows followed by 112 code windows |

Burst and ping-pong triple the hot probability to stress selected experts. Each regime uses 24 independently seeded traces, starting in A. The exact integer DP minimizes cost, breaking ties by fewer moves. The fixed-A reference never migrates. A positive saving means less latency than this reference, including every move.

* **Legacy** approximates pair admission after service. It uses 3:1 smoothed scores in units of 1/256 hit, the strict floored payoff on raw service, both hit filters, saturated seen counts with four-wave decay, 1250 per mille and two full frozen generations. It omits the wider planner search.
* **Reset and WFA** use divisible crossings in the primary comparison. **Random** uses the inverse CDF, 8,192 seeded draws per trace and one irrevocable purchase on accumulated positive excess. Its one-way guarantee requires nonnegative savings throughout. On signed traces it continues paying any subsequent B losses.
* **LCB** uses the last 16 signed advantages since the last move, $\gamma=63/64$, $\tau=1$, $\delta=0.10$ and $z=3$. The variance is $(\sum(x_i-\bar x)^2+2v_0)/(n+1)$, with $v_0$ from independent code-window binomial counts at the base rates. Divide by $n$ for squared standard error. This controller and legacy see completed windows and can still pay for a terminal move.

### Results

Each cell shows **mean / maximum** cost divided by that trace's OPT. For Random, average the draws before computing the trace ratio. Each trace has equal weight.

| Policy | Steady | Burst | Ping-pong | Shift |
|---|---:|---:|---:|---:|
| OPT | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Legacy | 1.184 / 1.824 | 3.170 / 5.846 | 2.512 / 2.965 | 1.278 / 3.103 |
| Reset | 1.847 / 1.940 | 1 / 1 | 2.825 / 3.661 | 1.778 / 1.887 |
| WFA | 2.693 / 2.881 | 1 / 1 | 1 / 1 | 2.556 / 2.775 |
| Random | 1.470 / 1.539 | 1.580 / 1.596 | 1.331 / 1.545 | 1.387 / 1.502 |
| LCB | 1.759 / 2.933 | 3.930 / 10.000 | 1.276 / 1.520 | 1.954 / 2.859 |

Across all 96 traces, cost is the mean per trace in ms. Moves and latency saved are totals. The last three rows replay the crossing policies after each completed window for a common decision cadence with Legacy and LCB.

| Policy | Mean ratio | Max ratio | Cost (ms) | Moves | Saved vs A (ms) |
|---|---:|---:|---:|---:|---:|
| OPT | 1.000 | 1.000 | 51.635 | 48 | 2400.052 |
| Legacy | 2.036 | 5.846 | 113.105 | 356 | −3501.066 |
| Reset | 1.862 | 3.661 | 129.851 | 251 | −5108.677 |
| WFA | 1.812 | 2.881 | 73.894 | 48 | 263.188 |
| Random | 1.442 | 1.596 | 70.244 | 76.805 | 613.661 |
| LCB | 2.230 | 10.000 | 77.446 | 91 | −77.749 |
| Post-service reset | 1.898 | 3.777 | 133.399 | 251 | −5449.217 |
| Post-service WFA | 1.824 | 2.912 | 74.214 | 48 | 232.470 |
| Post-service random | 1.464 | 1.670 | 70.934 | 76.805 | 547.436 |

Legacy moves 288 times on ping-pong, while WFA and OPT both stay put. On the shift, exact-crossing WFA spends 70.678 ms more than fixed A in aggregate because it often moves too late to recover its price. LCB moves on 21 of 24 bursts. A high-confidence estimate of the current rate cannot repair a lifetime assumption of 64 windows when the entire request lasts at most four.

The suite checks the DP against exhaustive trajectory enumeration on 4,681 traces of lengths zero through four, then checks another 256 seeded traces. It verifies the WFA and reset bounds by integer comparisons for both timing models, including zero OPT, and tests the post-service overshoot allowance. In 32 alternating tasks of size $C$, WFA costs 1× OPT and reset costs 4×. At $2C$, WFA costs 3× and reset costs 2×. These stress tests are excluded from the workload means. The script also checks the randomized expectation on three monotone demands and a finite two-point law attaining Cantelli’s bound.

## Lean index

All 32 public theorems are in `MLResearch.RebalancerOnlineSkiRentalAndBellmanStopping`.

| Theorem | Statement |
|---|---|
| [`threshold_exact`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L41) | Worst-case ratio and the attaining demand for every positive threshold |
| [`break_even_two`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L60) | Two-competitive break-even purchase |
| [`threshold_lower`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L68) | Adversary with strict separation away from break-even |
| [`minimax_unique`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L80) | Uniqueness of the minimizing deterministic threshold |
| [`window_overshoot`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L91) | Post-service first-crossing bound |
| [`unit_exact`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L101) | Unit requests, upper bound, attainment and strict improvement over two |
| [`density_normalized`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L134) | Positive exponential density with mass one on the support |
| [`exponential_exact`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L147) | Expected cost integral at every nonnegative demand |
| [`exponential_lt_two`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L168) | Strict improvement of the randomized factor |
| [`extrapolation_terminal`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L174) | Immediate-stop loss exceeding the horizon multiplier |
| [`extrapolation_unbounded`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L190) | Unbounded repeated subthreshold loss at fixed horizon |
| [`offline_exact`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L261) | Attainment and minimality among all service trajectories and endpoints |
| [`work_lipschitz`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L288) | Absolute difference at most the switching radius |
| [`clip_identity`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L300) | Difference of capped minima equals clipping |
| [`signed_credit`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L347) | Online scalar equals the offline work difference |
| [`work_potential`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L390) | Inductive cost budget at general radius |
| [`wfa_three`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L437) | Three-competitive bound without an additive term |
| [`reset_four`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L452) | Four-competitive bound at half radius and full price |
| [`credit_transition`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L470) | Incumbent reflection, switch condition and signed endpoint |
| [`hysteresis`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L525) | Reverse suffix of net advantage at least twice the price |
| [`wfa_sharp`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L546) | Divisible two-task equality at factor three |
| [`reset_sharp`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L556) | Divisible two-task equality at factor four |
| [`geometric_tail`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L577) | Convergent expected gross benefit including lag |
| [`horizon_iff`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L587) | Uniqueness of the equivalent fixed no-lag horizon |
| [`bellman_fixed_point`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L609) | Unique value with the option to reconsider |
| [`stop_iff`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L629) | Strict improvement over never moving |
| [`gain_threshold`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L635) | Explicit cutoff with positive survival |
| [`lag_discount`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L641) | Survival factor and monotonicity in lag |
| [`continuation_mono`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L651) | Monotonicity in continuation |
| [`cantelli`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L666) | One-sided finite-law second-moment inequality |
| [`standardized_tail`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L697) | Tail probability at a chosen number of standard errors |
| [`false_move`](../MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean#L710) | Calibrated per-decision false-migration guarantee |

## Reproduce

From the worktree root, run the individual module and the Python 3.10+ standard-library suite.

```bash
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/RebalancerOnlineSkiRentalAndBellmanStopping.lean
python3 -B -Werror rebalancer_online_skirental_bellman_experiments.py
```
