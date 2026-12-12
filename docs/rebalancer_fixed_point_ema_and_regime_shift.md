# Fixed-point placement forecasts and CUSUM resets

Batch 30 · Track 101 · Llaminar/llaminar `qfn-megakernels@ff587b6073`

**Keep 16 fractional bits through ranking.** Half-up rounding lets a stale two-hit counter outrank a one-hit-per-window stream indefinitely. The proposed floor update removes every idle counter in finite time. With the default weights its error is at most **3/65536 hits per counter**, uniformly over time. On a capture-calibrated simulation, resetting on a routing change reduced the measured time to 10% residual lag from **128 to 16 tokens**.

[Lean proofs](../MLResearch/RebalancerFixedPointEMAAndRegimeShift.lean) · [Deterministic experiment](../rebalancer_fixed_point_ema_regime_shift_experiments.py) · [Live QFN profile](qfn_live_numerical_profile_q4kxl.json) · [Held-out validation](qfn_batch20_outofsample_validation.json)

## Where the estimates enter the planner

| Pinned source under `src/` | Relevant behavior |
|---|---|
| `MoEOverlayResidencyAuthorityInternal.h:1394–1415` | `smoothCount` widens products, adds half the total weight, divides and checks the result before narrowing. The lost fractions cause the defect. |
| `MoEOverlayResidencyAuthorityInternal.h:1425–1520` | `PlacementDemandForecast` seeds from observed counts, detaches the transaction trace, deduplicates generations, smooths source-token and source-expert primitives, and derives totals. Only candidate ranking borrows these counts. |
| `MoEOverlayResidencyAuthority.h:297–325` | `MoEOverlayMigrationEconomyPolicy` defaults to historical weight 3 and current weight 1. |
| `DeviceMoERebalancePolicyShared.h:49–99` | The initial maintenance window is 16 tokens. The two cold-admission minima are two hits and two seen windows. The payoff horizon is 256 tokens. |
| `MoEOverlayResidencyAuthorityPlanning.cpp:1135–1178` | `score_economy_cycle` takes the nonnegative observed one-window makespan improvement and floors its projection to the token horizon at lines 1148–1158. The factor is exactly 16 for 16 observed tokens. |

The admission gates still apply to observed evidence. Giving one hit a positive ranking score does not by itself authorize migration. The variance calculation below applies directly to the linear projection of a scalar gain. The simulation projects expert counts as a demand proxy. It does not reconstruct transaction makespans, realized transfer costs or device speedups.

## How rounding reverses the ranking

Write $D=h+c$, $h\ge0$, $c>0$, and $b=\lfloor D/2\rfloor$. Production computes

$$R(s,n)=\left\lfloor\frac{hs+cn+b}{D}\right\rfloor.$$

* On silence, $R(s,0)=s$ exactly when $cs\le b$. The lower quotient inequality is $Ds\le hs+b$ and the upper one holds automatically since $b<D$. The largest such integer is $\lfloor b/c\rfloor$.
* From zero, $R(0,n)=0$ exactly when $cn+b<D$, equivalently $n\le\lfloor(D-1)/(2c)\rfloor$. Equality at the rounding midpoint promotes a hit. Any sequence inside this dead zone stays at zero by induction.

With $(h,c)=(3,1)$ the idle fixed points are 0, 1 and 2. Monotonicity keeps every larger starting counter at or above 2. One hit every window from zero stays at zero. In particular, after 1,000 windows the idle two still beats the active zero. QFN routes 10 of 512 experts per token, so uniform demand is $160/512=0.3125$ hits per expert per window. The invisible stream is **3.2 times** that mean.

The first test seeds 64 experts with two hits and 32 with one. Each subsequent window assigns one hit to each of 160 previously cold experts. The other 256 experts remain unused. Each histogram contains 160 hits. An inversion counts one idle/active pair whose idle score is strictly larger.

| After 500 updates | Positive idle counters | Stale hits | Active zeros | Inversions |
|---|---:|---:|---:|---:|
| `smoothCount` | 96 | 160 | 160 | 15,360 |
| Q16 floor | 0 | 0 | 0 | 0 |

A second test rotates groups of 20 experts at eight hits each until every ID has been hit, then supplies 500 zero-input updates. All 512 legacy counters retain two hits, reaching the **1,024-hit** idle fixed-point ceiling. Q16 retains zero. The silence suffix tests counter arithmetic in isolation. A fully routed live window still has 160 hits per layer.

## Exact error and convergence

Store $S$ in units of $1/Q$ hit. Start the real reference at $\mu_0=S_0/Q$ and use the same observations for both recursions.

$$S_{t+1}=\left\lfloor\frac{hS_t+cQn_t}{D}\right\rfloor,\qquad
\mu_{t+1}=\frac{h\mu_t+cn_t}{D}.$$

For $n_t=0$, every positive state strictly decreases. Hence $S_k=0$ for $k\ge S_0$ and $S_k\le (h/D)^k S_0$. A geometric upper bound below one already certifies extinction. For $cQ\ge D$ any positive input from zero is visible. The first default hit gives $16{,}384$ units or exactly $0.25$ hit.

A constant input $m$ yields a monotone sequence bounded by the seed and $Qm$. It stabilizes at an integer $v$ satisfying $0\le Qm-v\le\lfloor(D-1)/c\rfloor$. From above the limit is exactly $Qm$. From below it can fall short. The one-hit default stream from zero settles at **65,533**. For general weights the integer bound equals $\lceil h/c\rceil$, which can exceed $h/c$.

Let $g=\gcd(h,c)$, $\rho=h/D$ and $r_t=(hS_t+cQn_t)\bmod D$. Every remainder is a multiple of $g$, so $0\le r_t\le D-g$. For $e_t=\mu_t-S_t/Q$,

$$e_{t+1}=\rho e_t+\frac{r_t}{DQ},\qquad
0\le e_t\le(1-\rho^t)\frac{D-g}{cQ}\le\frac{D-1}{cQ}.$$

The middle bound is **attainable at every finite horizon** over arbitrary scaled seeds. Divide both weights by $g$ to get $h',c'$ and $D'=h'+c'$. Choose $S_0$ solving $c'S_0+D'-1\equiv0\pmod{(D')^t}$. Coprimality gives an inverse. Under silence each step consumes one power of $D'$ and leaves remainder $D'-1$ in reduced units. Taking the limit proves that $(D-g)/(cQ)$ is the least uniform bound. The maximizing seed may depend on $t$ and exceed a particular device cap. For the default weights the fixed one-hit example already approaches the same three-unit supremum with a bounded seed.

Summing over $E$ experts gives a one-sided mass deficit of at most $E(D-1)/(cQ)$. For 512 experts at the defaults this is **0.0234375 hits per layer**. The floor introduces no excess over exact EMA mass. Recent hits still have a decaying tail. With multiple source phases, count all separately floored primitives in this budget.

## Variance, tracking and the reset decision

For constant gain $\alpha=c/D$ and centered window innovations of variance $\sigma^2$, orthogonality to the preceding centered estimate gives

$$V_{k+1}=(1-\alpha)^2V_k+\alpha^2\sigma^2,\qquad
V_k=V_*+(1-\alpha)^{2k}(V_0-V_*),\qquad
V_*=\frac{\alpha}{2-\alpha}\sigma^2.$$

Independent windows suffice. For $0<\alpha\le1$ this tends to $V_*$. Higher gain strictly increases the variance factor and decreases the residual bias fraction at every positive horizon. For $\alpha=1/4$, the stationary variance is $\sigma^2/7$. Scaling by $H/W$ multiplies variance by $(H/W)^2$, giving $256\sigma^2$ for the raw estimator versus $256\sigma^2/7$ for the stationary EMA. This identity assumes a fixed multiplier. A varying token count or a fractional projection followed by flooring needs separate analysis.

After a step of size $\Delta$ with unchanged stationary variance and pre-shift equilibrium,

$$\text{lag}_k=(1-\alpha)^k\Delta,\qquad
\operatorname{MSE}_k=(1-\alpha)^{2k}\Delta^2+V_*.$$

The default half-life is 2.409 windows, about 38.55 tokens. **Eight windows leave 10.0113%** of the bias. Nine leave 7.5085%, so the first strictly sub-10% mean lag occurs at **144 tokens**. An observed noisy trajectory can cross earlier or later.

A full reset to an unbiased post-shift sample removes the mean lag and costs variance $\sigma^2$. Its MSE is strictly smaller precisely when

$$(1-\alpha)^{2k}\Delta^2>
\left(1-\frac{\alpha}{2-\alpha}\right)\sigma^2.$$

At equality the two MSEs coincide. This is a fixed-horizon comparison. If the detector selects the reset sample because it was extreme, its conditional moments can change. The inequality alone gives no unconditional guarantee for a data-dependent reset. Check the observed reset policy on separate traces.

## Detector and integer integration

Use $C_0=0$ and $C_{t+1}=\max(0,C_t+d_t-\delta)$ with $\delta,\gamma>0$. Test **$C_{t+1}\ge\gamma$** before clearing the accumulator. If every $d_t\le\delta$, the trace stays at zero. From any change time, $k$ consecutive excesses of at least $\varepsilon>0$ imply $C\ge k\varepsilon$ unless an alarm has already fired. The sharp worst-case delay is $\lceil\gamma/\varepsilon\rceil$ windows. Constant excess after quiet history attains it. Strict `>` would require one more window at exact divisibility.

For fixed geometry, compare the new counts $n_i$ to the **previous** forecast over the same coordinates. With total nominal activation count $M=48\cdot16\cdot10=7{,}680$, compute

$$d_{\rm Q16}=\left\lfloor\frac{\sum_i |Qn_i-S_i|}{2M}\right\rfloor.$$

This is half the normalized $L_1$ distance in Q16 units. It equals quantized total variation when the two masses match. Using the nominal denominator tolerates the small floor deficit. The 0.059 archive Jaccard describes the overlap of two prefill hot sets. It is not a per-window threshold for this statistic.

### C++20 candidate path

The following helpers use the existing policy type. `previousQ` is scaled and `current` is raw. The input spans contain corresponding validated counters for one fixed geometry. Call the detector once per fresh generation. The accumulator, drift and threshold all use the same Q16 units.

```cpp
#include <stdint.h>
#include <span>
#include <stdexcept>

using WideQ = __uint128_t;
constexpr uint64_t Q16 = uint64_t{1} << 16;

uint64_t smoothCountQ16(uint64_t previousQ, uint64_t current,
                        const MoEOverlayMigrationEconomyPolicy& p) {
    const uint64_t h = p.historical_window_weight, c = p.current_window_weight;
    if (!c || h + c > (1ULL << 32) || current > (1ULL << 32) ||
        previousQ > (1ULL << 48))
        throw std::invalid_argument("Q16 forecast range");
    return uint64_t((WideQ{h} * previousQ + WideQ{c} * Q16 * current) / (h + c));
}

bool cusumResetQ16(std::span<const uint64_t> previousQ,
                   std::span<const uint64_t> current, uint64_t mass,
                   uint64_t delta, uint64_t gamma, uint64_t& C) {
    if (previousQ.size() != current.size() || !mass || !delta || !gamma)
        throw std::invalid_argument("CUSUM geometry or policy");
    WideQ l1 = 0;
    for (std::size_t i = 0; i < current.size(); ++i) {
        const WideQ x = WideQ{current[i]} * Q16, s = previousQ[i];
        l1 += x >= s ? x - s : s - x;
    }
    const WideQ total = WideQ{C} + l1 / (WideQ{2} * mass);
    const WideQ next = total > delta ? total - delta : 0;
    const bool alarm = next >= gamma;
    C = alarm ? 0 : uint64_t(next);
    return alarm;
}
```

* Validate the raw cap and geometry on **every** path, including seeding and resets. With $N_{\max}=2^{32}$ and $S\le QN_{\max}$, the next state remains at most $2^{48}<2^{64}$. The numerator is at most $(h+c)QN_{\max}\le2^{80}<2^{128}$. Cast before multiplication. For the fixed histogram, the detector sum is at most $2MQ$ and narrowing `next` occurs only below the 64-bit threshold. The Lean word bounds cover the EMA arithmetic.
* Seed the private arrays with `Q16 * current[i]` on the first observation. On a new generation, compute the alarm against the old forecast. On alarm seed again from the current histogram, otherwise apply `smoothCountQ16` per primitive. Apply the same decision to source-token primitives. Rebuild redundant totals from the scaled primitives with checked wide sums. Commit the accumulator and forecast together after validation. Preserve the fingerprint and retransmission checks.
* Keep scaled counters in private ranking storage. Compare scores in consistent units, rescaling absolute thresholds if needed. Rounding back to hits before ranking recreates the blind spot. Leave admission evidence, the transaction trace, executable geometry and payoff validation in observed units. When window sizes or phase mixes change, normalize rates first or restart with separate calibration.

### Practical calibration

The simulator uses two independent stationary calibration runs, one per domain, with a seed window and 24 subsequent windows each. The peak distances were 0.57785 and 0.63632. It sets $\delta$ to the larger integer peak plus $Q/64$, or **42,726/65,536**, and $\gamma=Q/8$, or **8,192/65,536**. The evaluation trace peaked at 0.57890 before the shift and 0.63345 afterward, excluding the change window. At window 100 the distance was 0.84364, enough for one inclusive alarm. There were no other alarms.

For deployment, measure stationary excursions over representative lengths, including the noisy first update after seeding, and reserve independent runs for validation. A calibration maximum is an empirical choice. Only a pointwise bound gives the zero-alarm theorem. Choose a minimum sustained excess $\varepsilon$ to detect and set $\gamma\le k\varepsilon$ for a budget of $k$ windows. Increasing $\gamma$ rejects shorter bursts but the forecast may catch up before a transient signal accumulates. Recalibrate after changing cadence, layer aggregation or routing policy.

## Reproducible comparison

The JSON files contain summaries. The 200-window sequence below is synthetic, with a common change point across 48 layers. No expert-ID time series is inferred from the summaries.

| Prefill statistic | Prose | Held-out code/math |
|---|---:|---:|
| Captured tokens | 595 | 554 |
| Captured share on each domain's own top 50 | 0.652745 | 0.605092 |
| Captured distinct experts per layer per 16 tokens | 67.2942 | 66.8345 |
| Simulated distinct experts per layer per 16 tokens | 67.4146 | 66.9067 |

* `qfn_live_numerical_profile_q4kxl.json` supplies the architecture and `package_b_moe_router_experts_lmhead.router_prefill`. The experiment uses each layer's dead count, Gini coefficient and 16-token distinct count. The held-out file supplies `track63b_cross_prompt_residency_and_rescues.by_C["50"]` and the held-out `track63a_rmax` window statistic. The captured prefill-to-prefill `jacc_p5pf_hopf` is **0.059**. The separate decode-to-decode measure is 0.131.
* For each layer, randomly permute IDs and retain its captured active support size in both domains. Set each domain's target top-50 share to its captured mean plus the layer's standardized prose Gini times the captured prose top-50 share standard deviation. Transfer the held-out change in mean distinct count proportionally across layers. These are modeling choices. The synthetic top-50 sets intersect in five IDs on 21 layers and six on 27, giving mean Jaccard **0.058931**.
* Fit shifted Zipf weights $(1+r/5)^{-a}$ on zero-based ranks by bisection on top-50 share. Condition independent Poisson counts on ten total hits and no duplicates. Each ten-set then has probability proportional to the product of its weights. Prefix and suffix elementary symmetric sums give the exact sampling law and inclusion probabilities $p_i$ up to floating-point arithmetic. The first token gets a fresh draw. Within a window, refresh the route with probability $u$, otherwise reuse it. Fit $u$ to $\sum_i[1-(1-p_i)(1-up_i)^{15}]$. Each expert's latent mean is still $16p_i$. Windows start independently.
* Seeds 300101, 300102 and 300103 drive domain construction, calibration and evaluation respectively. Windows 0–99 use prose, 100–199 use code/math. Forecasts start at the first observed histogram. All methods see the same observations, and all horizon estimates use the same $256/16$ multiplier.

For estimate $\hat m$ and the current domain mean $m$, MSE is the mean of $[16(\hat m_i-m_i)]^2$ over experts, layers and selected windows. It measures estimation of the expected horizon count after each update. Steady windows are 20–99 and 120–199. Early windows are 100–107. Recall is the mean fraction of each layer's true top-50 IDs in the predicted 50, breaking score ties by smaller ID. These are ranking metrics before migration constraints.

For adaptation use $b=m_{\rm prose}-m_{\rm code}$ and measure $|\langle\hat m-m_{\rm code}, b\rangle|/\|b\|^2$ over all layer-expert coordinates. Report the end of the first shifted window in a run of three at or below 10%. Confirmation uses two later windows. The measure isolates lag along the change direction and can be small despite high sampling variance.

| Estimator | Steady MSE | Early MSE | Steady recall | Early recall | Adaptation tokens |
|---|---:|---:|---:|---:|---:|
| Raw window ×16 | 149.2191 | 163.7515 | 52.70% | 50.65% | 16 |
| `smoothCount` | 346.3121 | 370.0110 | 48.87% | 43.72% | >1,600 |
| Q16 floor | 21.4096 | 68.5800 | 74.01% | 59.18% | 128 |
| Q16 + CUSUM | 21.4095 | 63.1043 | 74.01% | 64.31% | 16 |

The steady raw/Q16 MSE ratio was **6.9697**. Reset gained **5.13 percentage points** of early recall over plain Q16. Legacy never met the adaptation criterion in 100 post-shift windows. The comparison uses one deterministic trace, so the observed improvements do not establish a general deployment effect.

For the uninterrupted Q16 run, Python carries the real EMA as integer numerators over $4^t$ and checks all 4,915,200 states including the seed. The largest observed deficit was **2.87414189 Q16 units**, or **0.0000438559248 hits**. The tests also force maximal remainders for small weight pairs, enumerate independent signs to check the MSE comparison, and check exact CUSUM delays including threshold ties.

## Lean theorem index

All 32 public theorems are in `MLResearch.RebalancerFixedPointEMAAndRegimeShift`. Time zero denotes the state before the first update. The bounded-input assumption is needed for machine widths. The error bounds allow arbitrary natural observations.

| # | Theorem | Result |
|---:|---|---|
| 1 | `smooth_ghost_iff` | Exact idle fixed-point criterion, including the tie. |
| 2 | `smooth_dead_zone_iff` | Exact strict cold-start cutoff. |
| 3 | `smooth_default_examples` | Both idle fixed points and the discarded first hit. |
| 4 | `smooth_ghost_floor` | Any seed at least two stays at least two under silence. |
| 5 | `smooth_blind_forever` | Repeated one-hit windows from zero stay at zero. |
| 6 | `smooth_rank_inversion` | Both stale counters beat the active counter for every horizon. |
| 7 | `qema_strict_decay` | Strict decrease of positive idle states. |
| 8 | `qema_extinction` | Zero by the initial scaled count and forever after. |
| 9 | `qema_geometric` | Exponential idle upper bound. |
| 10 | `qema_first_hit` | Positive response when $cQ\ge D$. |
| 11 | `qema_capacity` | Inductive $QN_{\max}$ bound for the entire trace. |
| 12 | `q16_word_bounds` | 64-bit state and 128-bit numerator safety. |
| 13 | `qema_constant_monotone` | Monotonicity and no overshoot from either side. |
| 14 | `qema_constant_limit` | Finite stabilization and integer deficit bound. |
| 15 | `qema_error_envelope` | One-sided geometric truncation bound with gcd correction. |
| 16 | `qema_uniform_error` | Uniform $(D-1)/(cQ)$ corollary. |
| 17 | `qema_mass_bound` | Expert-sum mass deficit bound. |
| 18 | `qema_error_sharp` | Finite-horizon bound attained on a silent path. |
| 19 | `qema_best_bound` | Least all-time upper bound over arbitrary scaled seeds. |
| 20 | `variance_step` | Weighted variance recursion from orthogonality. |
| 21 | `ema_variance_closed` | Transient solution for arbitrary initial variance. |
| 22 | `ema_variance_limit` | Convergence to $\alpha\sigma^2/(2-\alpha)$. |
| 23 | `variance_reduction` | Positive variance factor strictly below one for interior gains. |
| 24 | `default_rates` | Q16 first hit, variance factors and the eight/nine-window cutoff. |
| 25 | `gain_tradeoff` | Larger gain raises stationary variance factor and reduces lag fraction. |
| 26 | `shift_bias` | Exact signed step response. |
| 27 | `shift_mse` | Weighted squared loss from centered moments and transient bias. |
| 28 | `horizon_variance` | Squared scaling law and factor 256. |
| 29 | `cusum_no_false_alarm` | Pointwise quiet divergence keeps the accumulator zero. |
| 30 | `cusum_growth` | Lower bound after consecutive excesses from any change time. |
| 31 | `cusum_delay_iff` | Necessary and sufficient worst-case horizon for the inclusive alarm. |
| 32 | `reset_dominance_iff` | Exact variance-penalty criterion for strict MSE improvement. |

Run from the worktree root with the existing Lean dependencies.

```bash
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/RebalancerFixedPointEMAAndRegimeShift.lean
python3 -B -Werror rebalancer_fixed_point_ema_regime_shift_experiments.py
```
