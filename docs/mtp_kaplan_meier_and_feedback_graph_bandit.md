# Track 105 · Feedback-only dynamic MTP

**A 32-byte histogram is enough to price every shorter prefix on the same transactions.** Across 10,000 simulated windows the histogram recovered all 80,103 comparisons at or below the played depth. A separate 120-byte table of 32-bit hop counters pools censored windows. Both updates use verifier feedback alone. The statistical model and rate solver apply to CPU, ROCm, CUDA and heterogeneous backends given a valid local price table.

**Policy choice depends on the horizon and the class of environments.** With greedy TP4 prices, four trials and a constant unknown prefix of length 1–7, probing seven minimizes worst-case excess time among single-probe truncation policies. Allowing a decision after every transaction changes the minimax first action to five. In the synthetic prompt comparison, three-window confirmation had the highest mean throughput on all six hardware and budget combinations. Conservative hopwise optimism protected upward visibility but spent too much of a short request exploring.

[Lean module](../MLResearch/MTPKaplanMeierAndFeedbackGraphBandit.lean) · [Deterministic experiments](../mtp_kaplan_meier_feedback_bandit_experiments.py)

## What the pinned implementation measures

All line numbers refer to `Llaminar/llaminar`, `qfn-megakernels@ff587b6073`. The proposed changes below leave the pinned sources untouched.

| Source | Relevant behavior |
|---|---|
| `MTPSurvivalScoreInterval.h:121–163,164–198` | Checks the scope, counts, geometry and prices. Computes integer progress bounds, then compares both endpoints with the incumbent. |
| `MTPSurvivalDepthSelector.h:68–197,199–end` | Ranks supported lower scores first, then unresolved trials by distance, cost and depth. Filters a cached failed target and counts disjoint confirmations. |
| `MTPDepthController.cpp:403–423,909–982` and `MTPReversibleProposalGate.h:392–427` | Allow early priced proposals, confirm, charge an actual trial and keep only a strict improvement. |
| `MTPDepthPolicyBellmanDinkelbach.h:148–219,238–277` | Track 79B, live CUDA TP2, TieredOverlay and heterogeneous pipeline ledgers. |
| Same header, `321–338,351–369,379–419` | No extension with zero full accepts. Below seven the horizon ends at seven. At seven promotion needs no zero prefixes and at least 75% full. Maturity, basis-point margins and asymmetric demotion floors apply. |
| Same header, `421–437,440–497` | The extension statistic pools the initial trials. The observed conditional tail fit at 486–492 already subtracts them. The Jeffreys comment at 457–459 differs from executable lines 430–436. |
| Same header, `586–660,677–799` | Backward surplus and Dinkelbach iteration, with a scalar device variant. |
| `MTPDepthCostProfile.h:34–61,71–86` | Separate greedy and stochastic TP4 price vectors with a narrow measured scope. |
| `QFN_MTP_DEPTH_RETRAINING_20261027.md:141–155,191–202,290–299` | Reports about 45% loss at 15 on repetition, failed request-wide prediction from adjacent truncation, about 0.5–1.3% variation at stochastic depths 2–15 and a separate depth-one anomaly. |
| `MTPDepthTraceSurvivalRecorded.h` and `MTPDepthTraceConfirmationRecorded.h` | The four `k{Greedy,Stochastic}TrainPythonExpected` arrays provide eligible pairs of played depth and accepted length. The experiment embeds 71, 56, 57 and 55 pairs respectively and reproduces all 239 incoming depths. |

The interval selector can probe upward. When prices rise, the lower progress bound for a higher arm is the incumbent progress, so upward **support** vanishes. An unresolved upper endpoint can still authorize a trial. A controller that requires support alone would be stuck. The recorded confirmation paths include upward moves.

## Prefix information

Let $X$ be the latent accepted length under a common verifier, draft path and sampling coupling. Playing $d$ reveals $L=\min(X,d)$. Use eligible, non-stopped, unclipped transactions. Count verified states $1+L$, keeping emitted-token debt separate. The counterfactual for $k\le d$ is $\min(L,k)$. For $k>d$, $X=d$ and $X=k$ yield identical observations at $d$ and different rewards at $k$. An early failure does reveal that this particular prefix cannot extend. The ambiguity above $d$ comes entirely from full accepts.

Write $h_j=\#\{L=j\}$, $R=\sum h_j$, $A=\sum jh_j$, $Z=h_0$, $F=h_d$. Then

$$
 H_m=\sum_{j\ge m}h_j,\qquad
 E_h(k)=R+\sum_j h_j\min(j,k)=R+\sum_{m=1}^k H_m .
$$

Each length contributes one unit at each threshold it passes. The increment $H_{k+1}$ is nonnegative and nonincreasing. Thus progress is monotone and discretely concave, including saturation. An eligible window gives all empirical rates $E_h(k)/(R T(k))$ simultaneously. No extra probe or intervening prompt drift enters these comparisons. Conversely, all the increments recover the histogram by differences, with $H_0=R,H_{d+1}=0$. This is exact information equivalence. The 32-byte representation is convenient, with no claim of bit minimality.

For $1\le k<d$ and $d\ge3$, put $n=R-Z-F,\ s=A-dF,\ x=s-n,\ c=d-2,\ t=k-1$. The header's limits are

$$
 L_k=R+kF+n+\lfloor x/c\rfloor t+\min(x\bmod c,t),
 \qquad U_k=R+kF+\min(s,kn).
$$

For each interior length the excess $j-1$ is at most $c$. If $a$ such excesses reach $t$ and the smaller ones sum to $b$, then $x\le ac+b$ and their capped sum is $at+b$. Comparing $a$ with $\lfloor x/c\rfloor$ proves the integer lower bound. Capping by the total and by $kn$ gives the upper bound. At $d=2,k=1$ both equal $R+F+n$, and at $k=d$ both equal $R+A$. For larger candidates the interval is $[R+A,R+A+(k-d)F]$.

Inclusion is closed. At $d=4,k=2$, lengths $(1,3)$ and $(2,2)$ share $(2,4,0,0)$. The interval is $[5,6]$ and incumbent progress 6. At $T(2)=11,T(4)=12$, $5\cdot12<6\cdot11<6\cdot12$. The first window retains four and the second selects two. A strictly interior example is $(1,2,2,3)$ with interval $[10,12]$, exact progress 11 and incumbent 12. At prices 7 and 8 only the exact comparison certifies depth two.

## Right censoring and likelihood

Array index $i$ tests hop $i+1$. For each observed pair $(d,L)$, expose $i<d$ with $i\le L$, record a pass when $i<L$, and a failure when $i=L<d$. A full prefix has no failure. A controller may choose the depth from the past. For statistical inference assume the conditional hop law is stationary and the choice is independent of the current unseen outcome given that history. Pooling after a regime change can violate this assumption.

For risk $n_i$ and passes $s_i$, the conditional likelihood factors, up to terms independent of the parameters, as

$$
 \mathcal L(q)=\prod_i q_i^{s_i}(1-q_i)^{n_i-s_i},
 \quad \hat p_i=s_i/n_i,\quad \hat S_k=\prod_{i<k}\hat p_i .
$$

At one depth $n_i=H_i,\ s_i=H_{i+1}$ for $i<d$. Cancellation gives $\hat S_k=H_k/R$ for all $k\le d$ when $R>0$. If a risk set empties, a preceding factor is already zero. With mixed depths, an empty risk set can also indicate an unidentified suffix. The zero convention for an empty factor in the Lean product never serves as evidence against an unseen hop.

For interior counts and probabilities the log-likelihood deficit is exactly

$$
 \ell(\hat p)-\ell(q)=\sum_i n_i
 \left[\hat p_i\log\frac{\hat p_i}{q_i}
 +(1-\hat p_i)\log\frac{1-\hat p_i}{1-q_i}\right].
$$

Apply $\log x\le x-1$ to both reverse ratios, with strict inequality off equality. Each block is nonnegative and strict for a changed observed coordinate. This proves the unique unconstrained NPMLE on those coordinates. With the extended likelihood, all-fail and all-pass blocks with positive risk have boundary optima 0 and 1. Zero-risk coordinates are free. Shape-constrained fitting would require an additional optimization if empirical hazards violate the shape constraint.

The mixed-depth test uses $(1,1),(1,0),(2,2),(2,1),(3,2),(3,3),(3,0)$. Risks are $(7,4,2)$, passes $(5,3,1)$, and the exact maximized likelihood for the ordered observations is $84375/210827008$. The suite checks the raw and factored products and the strict KL deficit at 729 alternatives.

### What to change in the extension estimate

For a common conditional tail parameter, let $b=R-Z,\ n=A-F,\ s=A-b$. Of the $A+R-F$ pooled trials, $R$ tested the initial hop. Removing them leaves $s$ passes and $n-s=b-F$ failures. The uniform-prior update is

$$
 \operatorname{Beta}(A-(R-Z)+1,\ R-Z-F+1).
$$

With independent uniform priors the per-hop updates are $\operatorname{Beta}(s_i+1,n_i-s_i+1)$. Both formulas follow by multiplying the Bernoulli likelihood by the prior density. With no exposed tail trials the prior remains unchanged. Only a common-tail model justifies interpreting the first formula as a posterior for a single continuation probability.

For $R,n>0$, write $p_0=b/R,\ p_t=s/n,\ \mu_t=(s+1)/(n+2)$, and $\mu_P=(A+1)/(A+R-F+2)$. The exact offsets are

$$
 \mu_P-\mu_t=\frac{R}{R+n+2}(p_0-\mu_t),\quad
 \frac{A}{R+n}-p_t=\frac{R}{R+n}(p_0-p_t),\quad
 \mu_P-p_t=\frac{R(p_0-p_t)+1-2p_t}{R+n+2}.
$$

The raw pooling direction always follows $p_0-p_t$. The prior can reverse that sign in finite samples. For example $R=5,b=4,n=4,s=3$ gives $p_0=4/5>3/4$ but $\mu_P=8/11<3/4$. At $R=17,b=4,n=4,s=1$, $4/17<1/4<6/23$. The directional tendency reappears on scaling counts with a fixed nonzero raw gap.

| Length histogram | Initial | Tail MLE | Pooled mean | Tail mean | Live extension |
|---|---:|---:|---:|---:|---:|
| (1,7,2) | .9000 | .2222 | .5714 | .2727 | .2222 |
| (6,0,4) | .4000 | 1.0000 | .5625 | .8333 | .4422 |
| (9,4,0,1) | .3571 | .3333 | .3636 | .3750 | .2633 |
| (1,1,0,2) | .7500 | .8000 | .7273 | .7143 | .5987 |

The live function returns zero for $F=0$ and otherwise caps $\max(0,\mu_P-\sigma_P)$ at the observed tail MLE. Its output cannot exceed that fitted rate. For a two-stage repair pass `zero_accepts` into the helper and use `alpha = A - (R - Z) + 1` and `beta = R - Z - F + 1` for both the mean and standard deviation, after validating counts in wide arithmetic. A mean minus one standard deviation has no general confidence guarantee. The nonparametric alternative below retains all hop counts.

### Increasing failure hazard

IFR means decreasing continuation. If $p_i$ is nonincreasing and the first $d>0$ factors are known, then

$$
 S_m\le S_d p_{d-1}^{m-d},\quad m\ge d .
$$

The sequence $q_i=p_{\min(i,d-1)}$ attains equality at every later depth and preserves IFR. The plug-in curve is a sharp envelope for an IFR-compatible fitted prefix. Sampling error requires upper confidence limits to transfer the bound to the population. Bimodal mixtures can violate IFR.

* At depth seven, one length six and four lengths seven give $p_0=1,\ p_t=29/30$ and a last-hop factor $4/5$. Refitting the entire tail gives $E(k)=31-30(29/30)^k$, which selects 15 on greedy TP4. The exact prefix plus IFR gives $E(k)=k+1$ through six and $11-4(4/5)^{k-6}$ thereafter. It selects seven. Cutting continuation to zero after seven also selects seven. Lean checks the scaled integer scores at all 15 depths. This comparison isolates the extrapolator from the live gates.
* In a synthetic repetition example five certain passes precede a 30% sixth hop and zero seventh. A geometric model fit through five selects 15. Once hop six is exposed the IFR cap selects five, the true optimum. The loss at 15 is $1-(6.3/6)(54652/104359)=45.012\%$. This reconstructs the magnitude in the retraining note. The original private repetition inputs are unavailable. With only five perfect hops the sharp IFR cap is still one.

## Renewal control and identification

For a stationary renewal law, $E(d)=1+\sum_{k=1}^d S_k$ and time $T(d)>0$. If the law is known and each depth is chosen before observing the current prefix, the best fixed renewal rate $\lambda^*=\max_d E(d)/T(d)$ bounds any predictable policy's ratio of expected progress to expected time over a fixed transaction horizon. Condition on the history at each step, apply $E(d)\le\lambda^*T(d)$, and sum. A maximizing fixed depth attains equality. Terminal overshoot, learning, hidden regimes and predictive context change the problem.

### One-sided feedback and finite regret

The graph has every edge $d\to k$ with $1\le k\le d$. A policy constrained by $d_{i+1}\le d_i+1$ takes at least $d^*-d_0$ upward phases when starting below the target. A policy allowed to jump can probe 15 on its next step. The graph alone imposes no linear lower bound. Never visiting the censored region leaves observationally equivalent laws, for example constant lengths $d$ and $d+1$ at all plays through $d$.

Let $p\ge d^*$ be a probe depth. If the first $R_0\le N$ runs identify a true optimum and all subsequent runs use it, the time regret against equal progress at the oracle rate is

$$
 0\le R_0\left(T(p)-E(p)/\lambda^*\right)
 \le R_0\left(T(p)-T(d^*)\right).
$$

Optimality gives the first inequality and progress monotonicity gives the second. The identity compares expected work on full renewals. An empirical argmax after a short noisy window can be wrong.

**The exact 256-token game** uses greedy TP4, unknown constant $l\in\{1,\ldots,7\}$, legal depths 1–15 and a full charge for the last clipped transaction. The best fixed price is $O_l=\lceil256/(1+l)\rceil T(l)$, verified against all arms. One policy plays $p$ four times then commits to $\min(l,p)$. Another starts at one and takes four runs per depth through the first non-full depth or seven, then commits to $l$. The time comparison includes the progress from every probe.

| Policy class or rule | First depth | Worst excess µs | Witness |
|---|---:|---:|---|
| Minimax among four-run single-probe truncation rules | 7 | 120,944 | $l=1$ |
| Specified unit-step crawl | 1 | 293,659 | $l=7$ |
| Minimax among deterministic policies deciding every run | 5 | 24,416 | $l=7$ |

Lean proves the first two rows, including a lower bound against every candidate probe. The Python suite independently enumerates them, solves the last row and replays the resulting policy at each possible length. For remaining budget $b$ and known $l$, let $K_l(b)$ denote minimum further cost less $O_l$. Its terminal value is $-O_l$, and its recursion minimizes $T(d)+K_l(b-1-\min(l,d))$. After full accepts the possible lengths form a suffix $[a,7]$. The value $V(b,a)$ has terminal value $\max_{l\ge a}(-O_l)$. For each legal $d$, add $T(d)$ to the maximum of

* $K_l(b-1-l)$ for $a\le l<d,\ l\le7$, when a failure reveals $l$,
* $V(b-1-d,\max(a,d))$ when $d\le7$ and full acceptance is possible.

Minimize over $d$. These exhaustive branches reduce the budget and preserve exactly the consistent lengths. This proves the recursion by backward induction. Different environment classes, randomized exploration and predictable context require separate games.

### Optimism, feedback coverage and stopping

With $n_i>0$, use $u_i=\min(1,\hat p_i+\mathrm{rad}_i)$. Copy the last exposed upper factor to unexposed hops under IFR, starting at one if no hop is exposed. Risk sets are nested. For non-IFR settings the unrestricted unseen upper factor is one. Let $U_k=\prod_{i<k}u_i$. For each price $\lambda$, Bellman continuation from $d$ is

$$
 G_D=0,\quad G_d=\max(0,U_{d+1}-\lambda[T(d+1)-T(d)]+G_{d+1}).
$$

Equivalently scan every stop for the largest $E_U(d)-\lambda T(d)$. Update $\lambda$ to that stop's rate. With exact arithmetic a positive maximum strictly increases the rate, so at most 15 distinct candidate rates precede termination. A zero maximum certifies global optimality even across verifier cliffs.

There are two different guarantees.

1. **Survival coverage** $S_k\le U_k$ implies $\max E_U/T\ge\lambda^*$. It permits a wrong shallow choice forever. At prices $1,4/3$ let $(S_1,S_2)=(.8,.64)$ and $(U_1,U_2)=(1,.64)$. The true rates are 1.8 and 1.83. The optimistic rates are 2 and 1.98.
2. **Conditional coverage** $0\le p_i\le u_i$ through the optimum gives stronger information. For $j\le k$, $U_j S_k\le S_j U_k$ by multiplying suffix factors. Sum over $j\le a$, including zero, then over $a<k\le b$. This gives $E_U(a)E(b)\le E(a)E_U(b)$ for $a\le b$. Any strictly better deeper arm still beats the shallow arm under optimism. Thus every exact optimistic maximizer reaches at least the *smallest* true maximizing depth. Each play reveals that optimum through truncation. This proves zero upward lockout on the coverage event with correct prices and a full search. It allows playing too deep. Convergence of the selected arm needs uncertainty to shrink on repeatedly played suboptimal arms.

The simulation uses a simultaneous, time-uniform construction. For a hop after $s$ passes in $n$ trials, invert the uniform mixture likelihood ratio

$$
 M_n(q)=\frac{1}{(n+1)\binom{n}{s}\,q^s(1-q)^{n-s}} .
$$

The numerator integrates the Bernoulli likelihood over a uniform alternative. For each fixed alternative, the likelihood ratio at the true parameter has conditional expected multiplier one on exposure and remains unchanged off exposure. Integration preserves the nonnegative martingale property in the interior, with a supermartingale at the boundary. Stopping at the first crossing up to any finite horizon gives crossing probability at most $0.05/15$ at threshold $15/0.05$. Take increasing horizons and a union bound over hops. This argument needs the stationary conditional law even at adaptively selected exposures. Python bisects the upper root above $s/n$ with 45 iterations, choosing one on all-pass blocks. The Lean results condition on coverage. They do not formalize the probability calculation or floating-point rounding.

## C++17 integration sketch

Use one zero-initialized, persistent `MTPPrefixHistogram16` per depth-homogeneous bank and one persistent `MTPRisk15` per request or stationary epoch. Give the commit lane exclusive write ownership. Validate scope, debt, clipping and terminal status before calling `add`. On a completed bank, merge exactly once, refresh radii from the resulting counts, then call `selectKM`. Supply 15 nonnegative radii and a finite positive device-resident cost vector indexed 1–15. The experiment's radius is `upper(n,s) - double(s)/n` at positive exposure. For a known transaction limit $N$, a simpler choice is $\sqrt{\log(15N/0.05)/(2n)}$ using a union bound over counts and hops. At zero exposure the routine reuses the previous factor.

```cpp
#include <stdint.h>
#if defined(__CUDACC__) || defined(__HIPCC__)
#define MTP105_HD __host__ __device__ __forceinline__
#elif defined(__AMDGCN__)
#define MTP105_HD inline __attribute__((always_inline))
#else
#define MTP105_HD inline
#endif

struct alignas(4) MTPPrefixHistogram16 {
    uint16_t h[16];
    MTP105_HD bool add(unsigned d, unsigned x) {
        if (!d || d > 15 || x > d || h[x] == UINT16_MAX) return false;
        ++h[x];
        return true;
    }
};
static_assert(sizeof(MTPPrefixHistogram16) == 32);
struct MTPRisk15 { uint32_t n[15], s[15]; };

MTP105_HD bool mergeWindow(MTPPrefixHistogram16& w, MTPRisk15& a, unsigned d) {
    if (!d || d > 15) return false;
    uint32_t live = 0;
    for (unsigned j = 0; j <= 15; ++j) {
        if (j > d && w.h[j]) return false;
        live += w.h[j];
    }
    if (!live || live > UINT32_MAX - a.n[0]) return false;
    for (unsigned i = 0; i < d; ++i) {
        a.n[i] += live;
        live -= w.h[i];
        a.s[i] += live;
        w.h[i] = 0;
    }
    w.h[d] = 0;
    return true;
}

// rad[0..14] corresponds to the merged counts. t[1..15] is positive.
MTP105_HD unsigned selectKM(const MTPRisk15& a, const double* rad, const double* t) {
    double rate = 0;
    unsigned pick = 1;
    for (unsigned it = 0; it < 16; ++it) {
        double p = 1, s = 1, e = 1, best = 0, progress = 0;
        for (unsigned i = 0; i < 15; ++i) {
            if (a.n[i]) {
                const double u = double(a.s[i]) / a.n[i] + rad[i];
                p = u < 1 ? u : 1;
            }
            s *= p;
            e += s;
            const double surplus = e - rate * t[i + 1];
            if (!i || surplus > best) {
                best = surplus;
                progress = e;
                pick = i + 1;
            }
        }
        const double next = progress / t[pick];
        if (next <= rate * (1 + 1e-12)) break;
        rate = next;
    }
    return pick;
}
#undef MTP105_HD
```

The window occupies eight 32-bit words. The two 15-entry counter arrays, costs and radii are additional storage. A rejected add or merge leaves the corresponding bank intact. Flush before any 16-bit bin overflows and rotate epochs before the first risk counter overflows, since all other counters are bounded by it. Do not mix depths or silently discard a rejected sample. Use separate banks or synchronization for concurrent writers. Keep controller storage in resident memory and pass references. The forward surplus scan uses scalar temporaries and the same stopping objective as the backward recursion. The numerical tolerance can affect nearly tied choices.

**Implementation checks.** The snippet passed C++17 host checks with warnings as errors, including the size assertion, censored merge, overflow guards and the 7 versus 15 separation. For an isolated code-generation check, Clang 15.0.1 emitted AMDGPU IR at `-O3 -ffreestanding -nogpulib` and LLVM 15 lowered it for gfx906 and gfx1100. Two `amdgpu_kernel` wrappers called `add` followed by `mergeWindow` and `selectKM` respectively through pointer arguments. Both reported `.amdhsa_private_segment_fixed_size 0` on both targets with forced inlining. This verifies PRIV=0 for those wrappers. The full resident kernel, radius computation, HIP/CUDA builds and hardware timing remain separate integration checks.

## Price errors and online tracking

For $T(d)=d c+V(b(d))$, relative bounds on $c$ and each residual propagate by addition. Direct per-arm prices also suffice. Given $(1-\varepsilon)T\le\widehat T\le(1+\varepsilon)T$, $0\le\varepsilon<1$, let $a$ maximize $E/\widehat T$. For every $k$,

$$
 \frac{1-\varepsilon}{1+\varepsilon}\frac{E(k)}{T(k)}
 \le (1-\varepsilon)\frac{E(k)}{\widehat T(k)}
 \le (1-\varepsilon)\frac{E(a)}{\widehat T(a)}
 \le \frac{E(a)}{T(a)} .
$$

Unit yields and times $1+\varepsilon,1-\varepsilon$ perturbed to the common product attain equality with adverse tie breaking. At 1.3% the loss ceiling is $26/1013<2.57\%$. The source reports cross-prompt variation, which by itself gives no uniform error guarantee. The test puts each candidate at its lowest price and every competitor at its highest. This most favorable corner detects every potentially winning candidate, including ties. Cells give worst retained true throughput across the ten synthetic laws.

| Relative error | Sharp floor | TP4 | TP2 | Overlay |
|---|---:|---:|---:|---:|
| ±1.3% | 97.433% | 97.453% | 97.615% | 97.471% |
| ±10% | 81.818% | 81.903% | 82.433% | 82.121% |

Use Q16 microseconds in 64-bit arithmetic, with measured time converted to the same units. The test updates each sampled depth by `(3*old + measured + 2) / 4` with integer truncation. For retention $\rho<1$, fixed target $T$ and additive update error bounded by $\delta$, the distance after $n$ updates is at most $\rho^n|x_0-T|+\delta(1-\rho^n)/(1-\rho)$. At $\rho=3/4$ with only rounding, the limiting bound is two Q16 units. The shift test uses noiseless observations of every arm on every sweep.

| Shift | Initial max error | 8 sweeps | 16 | 32 |
|---|---:|---:|---:|---:|
| Overlay → TP4 | 59.139% | 5.921% | .593% | .006% |
| TP4 → Overlay | 144.731% | 14.489% | 1.451% | .015% |
| TP2 → TP4 | 78.550% | 7.864% | .787% | .008% |

Timing feedback is required to learn costs. Prefix lengths alone cannot identify a price table. In production an unvisited arm stays stale, noisy or drifting costs add error, and switching topology should invalidate the old scope or trigger new calibration. The bound isolates price error with yields held fixed.

## Simulation results

### Ambiguity

The suite enumerates all five-run multisets through depth seven to check the exact extrema. It then draws 10,000 windows cycling over ten synthetic prompt and law combinations, uniformly selecting depths 1–15 and sizes 4, 8 or 16. All three price tables use the same windows. Out of 80,103 candidate comparisons including incumbents, 47,165 intervals had positive width. Their total width was 412,507 verified states. The histogram reduced both figures to zero. A wide interval can still settle a rate comparison.

| Prices | Unresolved comparisons before | Windows affected | Unresolved after |
|---|---:|---:|---:|
| ROCm TP4 | 6,866 | 3,014 | 0 |
| CUDA TP2 | 19,000 | 5,285 | 0 |
| TieredOverlay | 10,109 | 4,063 | 0 |

### Policy comparison

The script's `SHAPES` gives all ten stationary conditional pass curves in percent. The names describe synthetic workloads with differing prefix lengths and cliffs. The two recorded files contain Python trajectories only. They cannot supply the missing potential outcomes for a cross-policy replay. The experiment generates 16 seeded latent tapes per combination and shares each tape by transaction ordinal across all arms and policies. Controllers see only the capped outcome of the chosen depth. The terminal transaction pays full price, progress is clipped at the token budget, and the terminal result never updates a controller. These are verified-state token budgets under a renewal abstraction. They exclude debt, prefill, launch costs beyond the ledger and prompt evolution.

* **Fixed** tries all 15 constant depths on the tape, choosing the least total time with shallow tie breaking. It scores 100%. Its hindsight depth can differ from the stationary renewal optimum.
* **Confirm3** starts at five with minimum four, window 16, cooldown eight and three identical disjoint proposals before a priced reversible trial. It follows the recorded selector and gate logic.
* **TwoStage** starts at five, evaluating the scalar Bellman maturity gates after each eligible run, resetting on a move or at 16. It uses the live pooled lower estimate, single-tier horizon, margins, demotion clamp and eight-pass limit. The initial depth and evaluation cadence are simulation choices.
* **Regime A** starts at seven. Every four runs it merges the exact histogram into cumulative risk counts and solves the full IFR-UCB renewal problem. **Commit7** isolates the exploration cost by taking the same initial window and committing to the exact empirical winner through seven.
* TP4 uses the corresponding ROCm ExactLogicalRows vector. TP2 uses the live 2×3090 DynamicDeviceEnvelope ledger. Overlay uses the 2×3090 + 4×MI50 ExactLogicalRows ledger. Applying both baseline algorithms to all price tables is a controlled comparison across scopes.

Each prompt score is $100\sum_{\rm tapes}T_{\rm fixed}/\sum_{\rm tapes}T_{\rm policy}$, with equal output budgets. Entries below are the unweighted mean score across ten prompt/law cells and worst loss in percentage points relative to 100. A dynamic rule can in principle outperform a fixed comparator.

| Rig | Budget | Confirm3 | TwoStage | Regime A | Commit7 |
|---|---:|---:|---:|---:|---:|
| TP4 | 256 | 97.75/5.79 | 95.96/6.49 | 68.68/42.70 | 96.39/6.07 |
| TP4 | 2048 | 98.11/3.02 | 96.81/5.12 | 91.55/12.80 | 97.21/4.98 |
| TP2 | 256 | 98.29/2.75 | 95.65/6.38 | 72.76/34.89 | 96.87/6.19 |
| TP2 | 2048 | 98.77/1.95 | 96.04/6.51 | 90.39/13.14 | 97.57/5.04 |
| Overlay | 256 | 98.13/3.64 | 95.70/6.64 | 68.75/41.81 | 96.74/5.48 |
| Overlay | 2048 | 98.37/2.34 | 95.84/7.89 | 91.21/12.76 | 97.42/4.43 |

The confidence bounds are particularly expensive when early trials nearly all pass. An exposed all-pass hop has upper endpoint one and that endpoint propagates through unseen hops. Even a few costly deep windows can consume a large fraction of 256 tokens. Exact truncation removes same-history ambiguity at once. It cannot pay for repeated optimistic exploration. The high score of Commit7 here also depends on the chosen curves, whose attractive depths are mostly visible by seven. A longer or changing regime can require renewed exploration.

### Limits and Track 106

The feedback graph answers which actions are observed. It cannot identify every future context. For instance, suppose a new independent difficulty state makes the prefix either one or two with equal probability and prices are 1 and 1.4. Fixed rates are 2 and $2.5/1.4$. No feedback-only action selected before the draw improves on 2 in the long run. A controller seeing the state can choose the matching depth and earn $2.5/1.2>2$. Rapid changes inside a window therefore motivate a separate evaluation of predictive signals in Track 106. None are required by this design.

## Lean theorem index

All 32 public theorems live under `MLResearch.MTPKaplanMeierAndFeedbackGraphBandit`. Counts and finite games use naturals. Likelihoods, rate comparisons and perturbation bounds use real arithmetic.

| # | Theorem | Result |
|---:|---|---|
| 1 | `hist_step` | Each added hop contributes its survival count. |
| 2 | `hist_double_sum` | Exact progress by summing survival counts. |
| 3 | `hist_survival_antitone` | Higher thresholds have fewer or equal survivors. |
| 4 | `hist_monotone` | Truncated progress is monotone. |
| 5 | `hist_concave` | Diminishing discrete increments. |
| 6 | `hist_interval` | Inclusion in the integer header bounds for all positive visible depths. |
| 7 | `hist_strict_separation` | Opposite winners at identical four scalars and a strict interior witness. |
| 8 | `risk_decomposition` | Weighted exposure equals passes plus uncensored failures. |
| 9 | `km_single_depth` | Product-limit collapse including extinction. |
| 10 | `gibbs_strict` | Strict Bernoulli KL inequality off equality. |
| 11 | `npmle_unique` | Global interior likelihood maximum with equality characterization. |
| 12 | `tail_counts` | Conditional successes and risks from the prefix histogram. |
| 13 | `pooling_gap` | Three exact raw and smoothed offsets. |
| 14 | `pooling_sign` | Both strict posterior directions. |
| 15 | `pooling_witnesses` | Integer separations and sign reversals. |
| 16 | `ifr_envelope` | Upper survival under decreasing continuation. |
| 17 | `ifr_attained` | Simultaneous attainment by a flat suffix. |
| 18 | `ifr_separation` | Exact TP4 price comparison at all 15 depths. |
| 19 | `feedback_iff` | Necessary and sufficient condition for universal truncation. |
| 20 | `crawl_lower_bound` | Phase lower bound for unit-step ascent. |
| 21 | `start_high_regret` | Equal-progress time overhead under successful identification. |
| 22 | `minimax_256` | Exact single-probe minimax and crawl worst case. |
| 23 | `ucb_survival` | Conditional confidence plus IFR gives survival coverage. |
| 24 | `ucb_optimism` | Optimistic maximum dominates every feasible true rate. |
| 25 | `dinkelbach_certificate` | Rate dominance is equivalent to nonpositive surplus. |
| 26 | `optimism_counterexample` | Pointwise survival coverage alone permits shallow lockout. |
| 27 | `no_permanent_lockout` | Hopwise coverage preserves every strict deeper improvement. |
| 28 | `profile_error` | Relative component error propagates to full prices. |
| 29 | `cost_stability` | Sharp throughput ratio against any comparator. |
| 30 | `cost_tight` | A tie on two perturbed prices attains the factor. |
| 31 | `cost_013` | Exact 1.3% endpoint loss below 2.57%. |
| 32 | `ema_tracking` | Geometric transient and bounded additive errors. |

## Reproduction

From the worktree root with its existing Lean dependencies and Python 3.10 or later, run

```bash
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/MTPKaplanMeierAndFeedbackGraphBandit.lean
python3 -B -Werror mtp_kaplan_meier_feedback_bandit_experiments.py
```

The Python program uses only the standard library. It embeds the ledgers and eligible trace pairs. It uses rational arithmetic for exact witnesses and double precision for the online likelihood inversion and rate iteration, cross-checking the latter by a full scan. There are no runtime source-tree reads.

## Per-prompt results

G denotes greedy, S stochastic. Fixed µs is the mean hindsight time over 16 tapes. Each policy entry gives `percent,locks/transactions`. A lock is a final unbroken suffix of at least four transactions at that tape's best fixed depth. Transactions means the rounded mean number of completed transactions before that suffix among locked tapes. Zero means the initial choice lasted throughout, and a dash means no qualifying suffix. This finite diagnostic cannot certify future convergence.

#### TP4 · 256 tokens

| Prompt | Law | Fixed µs | Confirm3 | TwoStage | Regime A | Commit7 |
|---|---|---:|---:|---:|---:|---:|
| Repetition | G | 2350036 | 98.1,16/36 | 94.7,0/- | 87.1,3/21 | 98.1,14/4 |
| Repetition | S | 2363753 | 97.8,13/36 | 94.3,0/- | 86.5,1/28 | 98.4,16/4 |
| Python | G | 3280562 | 98.8,8/32 | 97.7,8/12 | 62.0,0/- | 95.4,2/4 |
| Python | S | 3210118 | 99.3,4/40 | 97.7,8/7 | 66.3,0/- | 95.5,6/4 |
| Builtin | G | 2695847 | 98.8,7/27 | 96.6,4/32 | 72.6,1/20 | 97.7,10/4 |
| Builtin | S | 2877912 | 98.3,6/32 | 96.4,5/32 | 70.8,1/24 | 98.4,7/3 |
| Long-Python | G | 3625488 | 97.4,5/34 | 95.9,2/52 | 58.9,0/- | 96.4,4/4 |
| Long-Python | S | 3880386 | 94.2,1/68 | 93.5,3/52 | 61.4,0/- | 94.3,2/4 |
| Prose | G | 3944302 | 95.6,2/48 | 95.5,4/62 | 57.3,0/- | 93.9,4/4 |
| Prose | S | 3416561 | 99.1,9/19 | 97.2,8/15 | 63.8,0/- | 95.7,7/4 |

#### TP4 · 2048 tokens

| Prompt | Law | Fixed µs | Confirm3 | TwoStage | Regime A | Commit7 |
|---|---|---:|---:|---:|---:|---:|
| Repetition | G | 18690984 | 98.5,4/328 | 96.6,0/- | 97.8,16/82 | 99.5,14/4 |
| Repetition | S | 18813825 | 98.5,12/330 | 96.5,0/- | 97.7,16/77 | 99.8,16/4 |
| Python | G | 26625771 | 98.4,4/436 | 97.2,9/491 | 88.4,0/- | 95.9,2/4 |
| Python | S | 25564951 | 98.1,4/456 | 97.5,4/380 | 90.3,0/- | 95.8,3/4 |
| Builtin | G | 21031300 | 98.2,11/313 | 97.2,4/255 | 93.6,16/146 | 97.7,9/4 |
| Builtin | S | 22682445 | 98.6,6/368 | 97.7,11/320 | 93.7,16/169 | 98.0,7/4 |
| Long-Python | G | 29086194 | 97.9,4/565 | 96.9,2/558 | 88.6,1/228 | 98.0,5/4 |
| Long-Python | S | 31006254 | 97.0,4/650 | 94.9,8/632 | 88.2,10/525 | 95.0,2/4 |
| Prose | G | 31667759 | 97.4,2/644 | 96.4,7/670 | 87.2,0/- | 95.1,3/4 |
| Prose | S | 27794712 | 98.4,5/453 | 97.1,6/462 | 89.9,2/410 | 97.3,6/4 |

#### TP2 · 256 tokens

| Prompt | Law | Fixed µs | Confirm3 | TwoStage | Regime A | Commit7 |
|---|---|---:|---:|---:|---:|---:|
| Repetition | G | 594280 | 98.5,15/33 | 95.3,0/- | 86.0,2/28 | 98.4,9/4 |
| Repetition | S | 594280 | 98.4,11/36 | 95.0,0/- | 85.1,2/28 | 98.7,14/4 |
| Python | G | 822365 | 98.3,6/39 | 95.5,5/26 | 70.5,0/- | 96.0,2/4 |
| Python | S | 803290 | 99.0,9/35 | 95.7,3/24 | 71.3,0/- | 96.0,5/4 |
| Builtin | G | 666463 | 97.7,7/33 | 96.8,2/16 | 73.8,0/- | 97.7,9/4 |
| Builtin | S | 709743 | 97.2,3/45 | 96.4,5/16 | 73.1,0/- | 98.7,9/3 |
| Long-Python | G | 936610 | 98.4,3/60 | 96.8,6/20 | 65.9,0/- | 97.4,6/4 |
| Long-Python | S | 1017591 | 97.9,5/59 | 93.6,5/28 | 67.2,0/- | 95.3,8/4 |
| Prose | G | 1029658 | 98.1,6/54 | 95.7,4/42 | 65.1,0/- | 93.8,7/4 |
| Prose | S | 859668 | 99.4,6/39 | 95.8,3/41 | 69.5,0/- | 96.8,6/4 |

#### TP2 · 2048 tokens

| Prompt | Law | Fixed µs | Confirm3 | TwoStage | Regime A | Commit7 |
|---|---|---:|---:|---:|---:|---:|
| Repetition | G | 4733280 | 99.2,8/327 | 93.8,0/- | 97.3,2/202 | 99.4,9/4 |
| Repetition | S | 4736740 | 99.1,8/324 | 93.5,0/- | 96.8,3/213 | 99.9,16/4 |
| Python | G | 6701850 | 99.1,10/440 | 96.9,10/403 | 87.1,1/444 | 96.9,5/4 |
| Python | S | 6421894 | 99.0,4/431 | 97.0,3/324 | 87.6,1/236 | 96.8,3/4 |
| Builtin | G | 5210098 | 98.1,5/343 | 97.6,0/- | 91.2,1/256 | 97.8,9/4 |
| Builtin | S | 5596236 | 98.6,3/359 | 97.4,1/370 | 91.8,0/- | 98.4,8/4 |
| Long-Python | G | 7507109 | 99.0,7/517 | 96.6,5/499 | 87.1,0/- | 98.5,6/4 |
| Long-Python | S | 8173532 | 98.0,7/588 | 95.9,5/573 | 89.6,0/- | 96.0,7/4 |
| Prose | G | 8271021 | 98.5,6/586 | 95.6,4/618 | 86.9,2/476 | 95.0,5/4 |
| Prose | S | 6997850 | 99.0,4/464 | 96.0,2/502 | 88.5,0/- | 97.1,6/4 |

#### Overlay · 256 tokens

| Prompt | Law | Fixed µs | Confirm3 | TwoStage | Regime A | Commit7 |
|---|---|---:|---:|---:|---:|---:|
| Repetition | G | 1014800 | 98.0,13/34 | 93.5,0/- | 86.7,1/32 | 97.6,9/4 |
| Repetition | S | 1014800 | 97.9,12/36 | 93.4,0/- | 85.8,1/28 | 98.5,16/4 |
| Python | G | 1412488 | 98.7,7/33 | 96.6,4/20 | 63.9,0/- | 96.2,2/4 |
| Python | S | 1376244 | 99.2,3/39 | 97.1,5/18 | 66.3,0/- | 95.3,4/4 |
| Builtin | G | 1157356 | 98.5,8/28 | 96.7,3/21 | 69.6,0/- | 98.0,9/4 |
| Builtin | S | 1231669 | 98.2,6/29 | 96.6,5/29 | 69.9,0/- | 98.5,7/3 |
| Long-Python | G | 1575819 | 98.4,5/45 | 96.3,3/33 | 59.8,0/- | 97.3,7/4 |
| Long-Python | S | 1698269 | 96.4,5/64 | 94.0,5/58 | 62.9,0/- | 94.5,4/4 |
| Prose | G | 1723569 | 96.7,4/61 | 95.9,5/42 | 58.2,0/- | 95.0,8/4 |
| Prose | S | 1467094 | 99.3,8/32 | 96.9,9/21 | 64.4,0/- | 96.6,6/4 |

#### Overlay · 2048 tokens

| Prompt | Law | Fixed µs | Confirm3 | TwoStage | Regime A | Commit7 |
|---|---|---:|---:|---:|---:|---:|
| Repetition | G | 8071200 | 98.5,10/328 | 92.1,0/- | 97.5,16/132 | 98.7,9/4 |
| Repetition | S | 8077100 | 98.4,8/325 | 92.5,0/- | 97.4,16/110 | 99.8,16/4 |
| Python | G | 11493944 | 99.0,7/429 | 96.6,5/482 | 87.9,0/- | 96.8,2/4 |
| Python | S | 10975475 | 98.5,7/409 | 97.0,5/427 | 89.5,0/- | 95.8,3/4 |
| Builtin | G | 9031781 | 98.2,4/326 | 96.9,0/- | 92.0,16/198 | 98.1,9/4 |
| Builtin | S | 9701156 | 98.3,5/369 | 97.3,7/335 | 92.9,14/220 | 98.0,7/4 |
| Long-Python | G | 12596850 | 97.7,8/528 | 96.6,5/540 | 87.5,0/- | 98.2,10/4 |
| Long-Python | S | 13654262 | 98.2,3/626 | 96.5,5/614 | 90.7,10/383 | 95.6,6/4 |
| Prose | G | 13844600 | 98.1,5/547 | 96.1,7/662 | 87.2,0/- | 95.8,6/4 |
| Prose | S | 11932456 | 99.0,6/469 | 96.8,11/468 | 89.6,0/- | 97.4,6/4 |
