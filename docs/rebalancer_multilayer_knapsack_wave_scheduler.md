# Track 103 · Exact multi-layer migration waves

**A 48-layer, 16-slot wave needs at most 4,080 menu inspections with five options per layer.** On the mixed-width fixture the optimum is 346, compared with 200 for raw ranking capped at four transactions and 309 for next-prefix density. A second resource changes the decision. On the CUDA/CPU trace a 144 µs exposure limit reduced modeled p99 disruption from 192 to 144 µs and delayed recovery by eight windows relative to the baseline.

[Lean proofs](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean) · [Reproduction script](../rebalancer_multilayer_knapsack_wave_experiments.py) · [Single-wave results](#single-wave-results) · [Trace results](#trace-results) · [Theorem index](#theorem-index)

## Where to insert the scheduler

The source snapshot is `Llaminar/llaminar`, `qfn-megakernels@ff587b6073`. Line numbers refer to the read-only `batch29_scout/src` copies. This track supplies a proposed integration and a simulator. The production checkout is unchanged.

| File and lines | What the source does | Integration consequence |
|---|---|---|
| `DeviceMoERebalancePolicyShared.h` 57–70, 73–98, 99–119 | Defaults are two prefill cycles per layer, a 16-token initial window, four dynamic paired swaps per layer, 32 command entries, a 256-token payoff horizon, 16 transfer slots and four execution streams per GPU. | Keep physical limits. Make policy caps configurable before generating the alternatives. |
| `MoEOverlayCycleSearch.h` 30–50, 60–95 | Lexicographic DFS over participants closes a simple cycle at `depth + 1`. | Two, three and four edges are examples. Retain expert IDs, dependencies and the resource vector of each closure. |
| `MoEOverlayResidencyAuthorityPlanning.cpp` 455–495 | The tier sort prefers eligibility, then raw `projected_net_benefit_ns`, service gain and demand. Lines 483–493 deliberately retain unprofitable seeds. | Pass complete prefixes and profitable dependent groups to the wave selector. |
| Same file 795–813, 1143–1176, 1180–1189, 1243–1277 | `fits_wave_budget` tests concurrent cycle count and shadow requirements per endpoint/layer. The payoff scales observed gain by horizon / tokens and charges transfer plus interference. The transaction scorer evaluates the joint critical path. | Preserve those checks and the joint scorer. The new additive exposure ceiling is a separate constraint. |
| Same file 1340–1375, 1875–1890 | Eligible alternatives and economy-ranked full cycles use raw net benefit, with additional tie rules. | Raw order can build menus. It cannot certify the best cross-layer combination with heterogeneous charges. |
| Same file 1894–1915, 2000–2030 | `DependentCycleCohort` is atomic. A feasible, profitable candidate competes on whole-transaction benefit, service gain and indices. | Keep this existing escape from tied peaks. Never discard prerequisites solely for zero individual gain. |

**Resource accounting matters.** The header describes physical migration-cycle slots and two durable commands per paired swap. The cited guards do not establish a universal one-edge-per-slot mapping. Here $w$ is the chosen admission charge. Under a transfer-count convention, a promotion costs one, a pair two, a three-cycle three and $k$ disjoint pairs $2k$. Under cycle accounting, populate $w$ with actual cycle occupancy. Check the 32-entry ceiling independently unless it follows from the charges. Preserve endpoint/layer, ownership, phase and publication guards. If additional constraints couple layers, add resources or use a stronger feasibility model. Rejecting a reconstructed wave afterward can lose optimality.

[Track 97](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L200) proves that moving one co-critical source can save zero. Its [cohort descent result](../MLResearch/OverlayMakespanEquilibriumAndMultiStragglerCycles.lean#L278) needs every bottleneck covered and enough joint receiver headroom. This is why a menu value comes from scoring the full transaction.

## Optimization contract

Layer $\ell$ offers a finite menu of mutually exclusive $(w,I,v)$ options including $(0,0,0)$. `Valid` pairs lists positionally, so a wave contains exactly one option from each layer. Costs and benefits are nonnegative integers. Drop negative standalone plans only after constructing useful dependent alternatives. With idle available, a negative complete plan cannot improve the additive objective. Assume layer-local validity, additive values and additive resource accounting across layers.

For the first $l$ layers and **at most** $s$ slots and $i$ exposure ticks, the recurrence is

$$
D_0(s,i)=0,\qquad
D_{l+1}(s,i)=\max_{p\in M_l,\ w_p\le s,\ I_p\le i}
  \left[D_l(s-w_p,i-I_p)+v_p\right].
$$

The one-resource version uses one exposure column and zero exposure charges. Lean constructs suffix rows, while Python and C++ iterate forward. Each alternative reads the previous row, which prevents choosing two options from one layer. For soundness, remove the chosen head from any feasible wave and bound the remainder in its residual cell. For attainment, idle keeps each filtered menu nonempty. Take a maximizing option and recurse on the corresponding cell. Python and C++ keep predecessor indices for reconstruction.

The number of candidate checks in one dimension is $(S+1)\sum_l |M_l|\le L(S+1)M$. With five options **including idle** that gives $48\cdot17\cdot5=4080$. Skipping column zero gives 3,840 when every free plan has zero benefit. These are candidate counts. Each transition can require several machine instructions. Two budgets multiply the bound by $I_{\max}+1$. The two value rows use $O((S+1)(I_{\max}+1))$ space and traceback adds one index per layer and cell. For tick duration $d$, use $\lceil I_p/d\rceil$ and $\lfloor I_{\max}/d\rfloor$ to protect the physical limit. Rounding can exclude physically feasible waves.

### When greedy works and when it fails

| Policy | Instance | Greedy | Exact |
|---|---|---:|---:|
| Raw benefit | $S=4$, independent $(4,10),(2,8),(2,8)$ | 10 | 16 |
| Whole-plan density | $S=3$, $(2,7),(3,10)$, so $7/2>10/3$ | 7 | 10 |
| Next unit marginal | $S=2$, prefix values $[0,0,10]$ and $[0,4]$ | 4 | 10 |
| Fixed cap $c<S$ on one hot layer | $S$ hot increments worth $a$ each, $S$ cold singleton layers worth $b<a$ | $ca+(S-c)b$ | $Sa$ |

In the first family, replace the wide option by $(2n,v+1)$ and supply $n$ copies of $(2,v)$ at $S=2n$. If $nv\ge v+1$, the ratio $nv/(v+1)$ approaches $S/2$. The cohort example distinguishes the two density policies. Its complete bundle has density five, so whole-plan density would choose it. Only the first exposed increment is worth zero. The exact loss from a cap is $(S-c)(a-b)$, including on concave menus. With a positive global cap per layer the singleton cold layers remain available.

**Concave exception.** Represent every integer prefix of a layer by its length and cumulative gain, with nonincreasing nonnegative unit gains. Flatten a feasible choice to a sublist. After sorting all gains together, exchange the first selected entry for any skipped larger head and repeat. This bounds every selection by the sum of the largest $S$. Conversely, distribute that top multiset back across layers, respecting multiplicities. Replace each layer's selected sublist by its equally long prefix. The same exchange shows the value cannot fall. This yields a legal optimum even with ties or unused capacity. Break equal-gain ties in prefix order when materializing it. Arbitrary layer order, sparse menus, variable-width jumps and a second resource have no such guarantee.

### Two prices and a stopping rule

For $a=\lambda_S\ge0$ and $b=\lambda_I\ge0$ define

$$
U(a,b)=aS+bI_{\max}+\sum_l\max_{p\in M_l}(v_p-aw_p-bI_p).
$$

Any feasible selection has value at most $U$. For any collection $x$ of independent adjusted-score maximizers,

$$
U(a,b)-V(x)=a(S-W(x))+b(I_{\max}-I(x)).
$$

A feasible maximizer with both priced slacks zero is optimal. Setting the budgets to its realized charges proves Everett's theorem for arbitrary integer menus. A different target may have a strict gap. A single two-slot option worth two plus idle at $S=1,I=0$ has optimum zero and $U=a+\max(0,2-2a)\ge1$. Use prices as certificates and solve the 2D DP when the certificate misses. Never publish an infeasible price maximizer.

The latency statement assumes a **pointwise envelope** $T_{\rm wave}(t)\le T_{\rm base}(t)+\sum I_p(t)$ on matched observations. A hard cap implies each latency is at most its baseline plus the cap. At any baseline threshold $q$, every wave exceedance above $q+I_{\max}$ implies a baseline exceedance above $q$. Counting gives the empirical p99 result without assuming independent transfers. Individual p99 estimates alone do not establish this premise. An unrestricted one-slot operation can carry arbitrarily large exposure.

## Fixed-array C++17 selector

Pass exactly 48 menus with $1\le n\le5$, idle at index zero, nonnegative charges, and validated bounds on all index arithmetic, signed products, sums and price increments. Use `solve(m)` for slots and `solve<24>(m)` for a 24-tick ceiling. A strict comparison retains the earlier option on ties. `pick[l]` indexes the original layer transaction. Revalidate the snapshot before atomic publication.

```cpp
#include <algorithm>
#include <cstdint>
namespace wave103 {
using V = std::int64_t;
struct Plan { int w, i; V v; };
struct Menu { int n; Plan p[5]; };  // p[0] = {0,0,0}
struct Wave { V v; unsigned char pick[48]; };
template<int B = -1> Wave solve(const Menu (&m)[48]) {
    constexpr int H = B < 0 ? 0 : B;
    V d[2][17][H+1]{};
    unsigned char from[48][17][H+1]{};
    for (int l=0; l<48; ++l) {
        auto &prev=d[l&1], &cur=d[(l+1)&1];
        for (int s=0; s<=16; ++s) for (int i=0; i<=H; ++i) {
            V &v=cur[s][i]; v=prev[s][i];
            for (int k=1; k<m[l].n; ++k) {
                auto p=m[l].p[k]; int e=B<0 ? 0 : p.i;
                if (p.w>s || e>i) continue;
                V z=prev[s-p.w][i-e]+p.v;
                if (z>v) { v=z; from[l][s][i]=k; }
            }
        }
    }
    Wave out{d[0][16][H], {}};
    for (int l=47,s=16,i=H; l>=0; --l) {
        int k=out.pick[l]=from[l][s][i];
        s-=m[l].p[k].w; if (B>=0) i-=m[l].p[k].i;
    }
    return out;
}
struct Bound { V upper, a, b; };
Bound price(const Menu (&m)[48], int B, V maxA, V maxB) {
    Bound best{INT64_MAX,0,0};
    for (V b=0; b<=maxB; ++b) {
        for (V lo=0,hi=maxA; lo<=hi;) {
            V a=lo+(hi-lo)/2, u=16*a+B*b, dw=-16;
            for (auto &r : m) {
                V top=0; int j=0;
                for (int k=1; k<r.n; ++k) {
                    auto p=r.p[k]; V z=p.v-a*p.w-b*p.i;
                    if (z>top) { top=z; j=k; }
                }
                u+=top; dw+=r.p[j].w;
            }
            if (u<best.upper) best={u,a,b};
            if (dw>0) lo=a+1; else hi=a-1;
        }
    }
    return best;
}
}
```

`price(m,B,maxA,maxB)` minimizes the upper bound on the specified nonnegative integer price grid. For each exposure price, selected slot demand is nonincreasing in the slot price. The dual is convex in that coordinate and $16-W$ is a subgradient. Bisection retains the better side and records the best visited value. A zero subgradient already certifies the coordinate minimum. The cost is $O((1+\mathrm{maxB})\log(2+\mathrm{maxA})LM)$. Use small price units or restrict the grid for online use. The bound at any visited pair remains valid. For finer prices, scale values consistently. Guard fixed-array stack usage for large grids. At $B=24$ the two rows and traceback use 27,200 bytes in total with eight-byte scores.

In the Python fixtures, `dual_schedule` searches through the maximum plan value for $a$ and through the largest $\lceil v/I\rceil$ over positive exposures for $b$. Larger prices cannot make a positive charge more attractive than idle. It returns a feasible tight maximizer early or runs the exact 2D solve. In C++, compare `Bound.upper` to a feasible score, or run `solve<B>` directly. If a feasible lower bound equals the upper bound, the selection is certified.

## Single-wave results

Each entry gives **net score / exposure ticks**. One tick is 4 µs in the timing model. The first three cases use one tick per slot to isolate selection quality. The first four policies enforce slots only. The two raw columns cap transaction count per layer. Next-prefix density compares $\Delta v/\Delta w$. The dual column gives an upper bound and one integer price pair for the capped problem.

| Fixture | Tick limit | Raw 2 | Raw 4 | Next | MCKP | Exact 2D | Dual upper $(a,b)$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed widths | 16 | 168/16 | 200/16 | 309/16 | **346/16** | 346/16 | 347 (0,16) |
| Local shift | 16 | 360/16 | 704/16 | 1232/16 | **1232/16** | 1232/16 | 1232 (48,0) |
| Tied cohorts | 16 | 277/16 | 264/16 | 158/16 | **278/16** | 278/16 | 278 (0,17) |
| 2×CUDA / 2×CPU | 24 | 440/48 | 416/48 | 445/48 | 445/48 | **286/24** | 286 (5,8) |
| 2×ROCm / 2×CPU | 24 | 440/96 | 416/96 | 445/96 | 445/96 | **236/21** | 250 (10,3) |

The seeded mixed case builds four successive transactions per layer, each of width 1–4. The shift places 80% of aggregate full-menu value in layers 0, 1, 46 and 47. Available lengths are 1, 2, 4 and 8. The cohort case pits 16 singleton offers against indivisible two- and three-unit gains with valueless earlier prefixes. In the tight cases CPU-facing copies cost 8% of the respective Gen4 or Gen3 proxy rounded up to ticks. Other transfers cost one tick. Unrestricted MCKP spends twice and four times the exposure allowance. The ROCm/CPU optimum leaves three ticks unspent and the reported price bound exceeds it by 14.

**Local timing.** On an AMD Ryzen 7 4700U, CPython 3.10.12 took 196.8 µs per wave in a representative run, median of nine batches of 100 calls to `exact(mixed)` using process CPU time. GCC 11.4 with `-O3 -march=native -std=c++17` took 2.813 µs per call to `solve(m)` on the same mixed fixture, median of nine batches of 10,000 calls using `std::clock` with compiler barriers around the call and result. Both include traceback. These are separate warm measurements. They exclude pricing, a second resource, menu generation, transport and synchronization. CPU time varies by run. The sub-5 µs observation is specific to this build and workload. On all five fixtures, the compiled routines reproduced both primal scores and the grid bounds with `maxA=800` and `maxB=100`. Minimizing price pairs can differ on a plateau.

## From routing to publication

```text
completed top-10 observations + versioned owner state
    ├── Track 101   Q16 counts, layer CUSUM and reset
    └── Track 102   signed two-state regret per legal exchange
                         ↓
Batch 29   quota-preserving cycles → cohort critical path → local validity
           topology, phase and shared-resource checks → complete layer alternatives
                         ↓
Track 100  forecast gain minus exposure and asynchronous lag loss
                         ↓
Track 103  idle + menus → optional two-price bound → certified choice or 2D DP
                         ↓
Track 100  order by g/T → earliest free of K streams → completion events
                         ↓
version and resource recheck → atomic owner publication → next observations
```

This diagram describes the proposed composition. The trace models fixed disjoint exchanges. The single-wave cases exercise unequal widths and the Track 97 dependency explicitly. A live planner must construct and score its own certified menus.

### Calibration and assumptions

- The [live numerical profile](qfn_live_numerical_profile_q4kxl.json) supplies `architecture` with 48 layers, 512 routed experts, top-10, and the 48 decode Gini coefficients in `package_b_moe_router_experts_lmhead.router_decode.per_layer`. The four migration streams come from the policy header. Hyperconnection streams have a separate meaning.
- The [Batch 20 archive](qfn_batch20_outofsample_validation.json) supplies `track63b_cross_prompt_residency_and_rescues.by_C["50"]`. The reported 0.059 is **prefill** top-50 set Jaccard across prompt595 and held-out code/math. Decode Jaccard at that quota is 0.131. The stress trace uses the prefill overlap with in-sample decode masses 0.857661 and 0.796573. It reconstructs a scenario from aggregates. The archive contains no joint hybrid migration trace for these policies.
- `rescue_b3_k4_u_hodec` has 192 swaps, 601.7 MB, and 25.07 / 50.14 ms asynchronous PCIe scenarios. Dividing yields 3.134 MB and 131 / 261 µs per payload after timing rounding. These are transfer proxies. [Measured streaming rates](qfn_mtp_branching_strategy.md#L62) give 873.8 GB/s per CUDA card, 876.8 per ROCm card, and 102.73 / 110.00 on the two sockets. Time a balanced read of $16\cdot48\cdot10$ payloads at summed bandwidth to obtain window scales of 12,278 µs for 2×CUDA / 2×CPU and 4,580 µs for 2×CUDA / 4×ROCm.
- Roughly four fifths of the 288 pairs cross tiers. A CPU exchange takes two Gen4 transfers with 8% exposed. A CUDA/ROCm exchange uses Gen4 plus Gen3 with 4% exposed. A local exchange uses one Gen4 duration with 3% exposed. Round each fee up to 4 µs ticks. A CPU hit saves the difference between one mean-socket and one CUDA read, about 26 µs. Other pairs save one critical CUDA read, about 4 µs, assuming receiver slack. Exposure fractions, headroom, candidate sets and budgets are scenario choices. Neither JSON measures these hybrid latencies.

### Replay and information boundaries

The trace has 176 windows of 16 tokens, beginning in prose. Window 24 starts code. Windows 88–90 briefly return to prose, code resumes at 91 and prose returns at 116. Each layer has two 50-ID hot sets with five or six shared IDs. The aggregate intersection/union is 0.05890. At each token sample a binomial hot count with the relevant decode mass plus $0.8$ times the layer's deviation from mean Gini. Sample distinct IDs inside and outside that set for exactly ten routes. Six disjoint prose/code pairs per layer may switch. All other work cancels against a fixed, initially prose-resident reference.

Both online policies observe only completed windows. Candidates are positive-scoring moves ordered within a layer, with prefix lengths drawn from $\{1,2,4,n\}$ up to the candidate count $n$, plus idle. An exchange consumes two modeled slots. The wave selected after $t$ completes during $t+1$. On completion, integrate the old and new states for their actual fractions of the window under uniform within-window arrivals, and charge interference once. No policy gets credit for moving before observing a shift except the hindsight comparator.

| Component | Baseline proxy for `ff587b6073` | Unified model |
|---|---|---|
| Counts | `smoothCount(3,1)` modeled as nearest-integer $(3h+x+2)\mathbin{//}4$ for direction | Floor $(3h+2^{16}x)/4$ in Q16. Per-layer CUSUM adds the absolute count residual over the six pairs minus 12, clips below at zero, resets the layer to current counts at 20. |
| Switching | Smoothed direction and positive projected payoff | Signed $\Delta\gets\mathrm{clip}(\Delta+g_t,-C,C)$ per pair in fixed prose-to-code orientation. $g_t$ is the current signed service difference and $C$ is its exposure fee. Start at $-C$. Require the opposite boundary and a matching smoothed direction. |
| Pricing | Raw one-window advantage times $256/16=16$, less $T+C$ | Estimated window advantage $g$ earns $g(16-(T+q)/W)-C$ over 16 windows of duration $W$. $q=\lceil7T_{\max}/4\rceil$ bounds the wait behind at most seven other jobs on four identical streams. |
| Selection and dispatch | Raw whole-prefix scores, cap four paired exchanges, layer-ID order | Exact two-resource DP, then descending $g/T$ list scheduling to the first free stream. Slot-only removes the exposure cap with every other unified component unchanged. |

The online price uses a conservative queue bound to keep layer scores separable. Replay uses actual simulated finish times for both policies. Smith ordering is exact for the single-stream weighted completion problem. The four-stream list schedule is a heuristic. A change in ownership, queue contention or nonadditive gain can invalidate the forecast. These conventions model the requested policies and make no claim to reproduce every production tie rule, EMA implementation or candidate.

**Why hindsight is an upper bound.** Remove both capacity limits and transfer lag, retain the same positive switch fees, and solve each pair's two-state dynamic program with full future knowledge. In window $t$, state $r$ earns $r g_t$ and pays $C$ on a change. Trace back all maximizing paths. An online job finishes within its next window. Choosing the better of the two states actually visited for that whole window weakly improves the prorated reward. The resulting sampled path can have no more changes than the continuous path, so its fees cannot increase. The relaxed DP dominates even that path. Its simultaneous changes can be physically infeasible.

## Trace results

Savings are milliseconds relative to keeping prose placement throughout. Churn counts paired exchanges, including reversals. P99 is the nearest-rank wave exposure over all windows, including idle windows. Recovery is the first end-of-window offset from 24 with at least 80% of pairs in the code state before the burst. A dash means that threshold was never reached in that interval. Capture divides savings by the same rig's relaxed hindsight savings.

| Rig | Policy | Saved ms | Exchanges | P99 µs | Recovery, windows | Capture |
|---|---|---:|---:|---:|---:|---:|
| 2×CUDA / 2×CPU | Baseline | 756.935 | 624 | 192 | 31 | 56.40% |
| | Unified, slots only | 799.939 | 624 | 192 | 29 | 59.60% |
| | Unified, 144 µs cap | 641.323 | 614 | 144 | 39 | 47.78% |
| | Hindsight | 1,342.186 | 1,161 | 5,320 | 0 | 100% |
| 2×CUDA / 4×ROCm | Baseline | 32.497 | 328 | 80 | — | 13.59% |
| | Unified, slots only | 124.958 | 630 | 128 | 29 | 52.26% |
| | Unified, 96 µs cap | 115.183 | 630 | 96 | 33 | 48.17% |
| | Hindsight | 239.116 | 874 | 3,584 | 0 | 100% |

**Interpretation.** The CPU cap buys 48 µs of modeled p99 headroom relative to slots alone at a cost of 158.616 ms in savings over the trace. On the mixed GPUs, the capped policy recovers within 33 windows and saves 82.686 ms more than baseline. It also schedules 302 more exchanges and raises modeled p99 by 16 µs versus that baseline. The cap protects a specified envelope. It need not beat a conservative policy's observed spike. These results illustrate the choice of budget. They cannot establish production decode speedups or a measured token p99 guarantee.

## Theorem index

The [module](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean) contains 32 public theorems in `MLResearch.RebalancerMultiLayerKnapsackWaveScheduler`. The private lemmas share the array kernel, positional choice decomposition and exchange machinery.

| # | Theorem | Guarantee |
|---:|---|---|
| 1 | [`mckp_sound`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L140) | Every feasible wave is bounded by the final cell. |
| 2 | [`mckp_attained`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L145) | Idle options give an optimal witness. |
| 3 | [`mckp_step`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L152) | Bellman recurrence for independently sized subproblems. |
| 4 | [`mckp_mono`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L174) | More slots preserve feasibility. |
| 5 | [`mckp_nil`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L180) | No layers give zero. |
| 6 | [`mckp_zero`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L185) | Zero slots give zero if all free plans have zero gain. |
| 7 | [`mckp_superadditive`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L199) | Combining disjoint groups and budgets dominates a prescribed split. |
| 8 | [`mckp_subadditive`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L223) | Two copies of the full budget bound the combined problem. |
| 9 | [`transition_bound`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L237) | The menu-inspection bound is $L(S+1)M$. |
| 10 | [`qfn_transition_bound`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L247) | At most 4,080 QFN candidate checks. |
| 11 | [`wide_cycle_loss`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L263) | Raw ranking gives 10 versus 16. |
| 12 | [`density_loss`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L269) | Bundle density gives 7 versus 10. |
| 13 | [`tied_cohort_loss`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L283) | Next-slot greedy gives 4 versus 10. |
| 14 | [`raw_family`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L312) | Exact parametric separation for $2n$ slots. |
| 15 | [`prefix_exchange`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L355) | A sorted prefix dominates every bounded sublist. |
| 16 | [`concave_greedy`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L418) | Global top-$S$ equals the prefix-menu DP under diminishing gains. |
| 17 | [`cap_regret`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L466) | Exact strictly positive cap loss. |
| 18 | [`wave_sound`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L496) | Two-dimensional upper bound. |
| 19 | [`wave_attained`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L501) | Two-dimensional optimal witness. |
| 20 | [`wave_mono`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L507) | Monotonicity in both capacities. |
| 21 | [`interference_switch`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L513) | A tighter exposure cap changes the optimum. |
| 22 | [`priced_exists`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L535) | Independent menu maximizers exist. |
| 23 | [`reduced_sum`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L544) | Per-option charges sum to aggregate charges. |
| 24 | [`weak_duality`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L570) | Every feasible value lies below the dual. |
| 25 | [`wave_dual_bound`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L580) | The executable 2D optimum obeys that bound. |
| 26 | [`dual_identity`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L587) | The exact difference is the sum of priced slacks. |
| 27 | [`complementary_slackness`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L594) | Feasibility and zero priced slack certify both equalities. |
| 28 | [`everett`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L607) | Global optimality at the realized budgets. |
| 29 | [`integer_gap`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L618) | All price pairs leave a gap in the two-slot example. |
| 30 | [`tail_protection`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L630) | A pointwise additive envelope transfers the cap to latency. |
| 31 | [`p99_protection`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L646) | Matched empirical p99 exceedance counts remain bounded. |
| 32 | [`slots_unbounded`](../MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean#L658) | A slot-only optimum can exceed any proposed exposure limit. |

## Reproduction

From the repository root, with the existing Lean environment and Python 3.10 or newer, run

```bash
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/RebalancerMultiLayerKnapsackWaveScheduler.lean
python3 -B -Werror rebalancer_multilayer_knapsack_wave_experiments.py
```

The script uses the standard library, seeds 30103 and 30104, and the two local JSON files. It enumerates every selection in small randomized instances, checks both budgets and witnesses, exercises all separation families, tests exchange with ties, uses exact rational prices for certificate checks, and tests latency exceedances. The trace verifies budget usage, completion within a window and the hindsight ceiling. The tables on standard output are deterministic. The Python timing diagnostic on standard error is measured afresh.
