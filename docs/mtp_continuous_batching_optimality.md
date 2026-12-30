# Batch 33 · Track 112 · Continuous-batched dynamic MTP

[Lean proofs](../MLResearch/MTPContinuousBatchingOptimality.lean) · [deterministic replay](../mtp_continuous_batching_optimality_experiments.py) · [C++ patch](mtp_continuous_batching_optimality.patch) · [host and CUDA verification](../scripts/check_mtp_continuous_batching.sh)

**Choose the smallest maximizer of total expected verified rows divided by total decode time.** Score zero and every feasible common depth. A single-body cutoff is exact only with a dominance certificate. The optimizer assumes fixed participation, known conditional survival and a specified price ledger. Estimating either input and paying for exploration can change the achieved rate.

## From the captured loop to a price

Reference revision `fe9e8afd24a5bb3640ef718c0aafa7309e830a32` in the PR67 checkout. Paths below start at `src/v2/`.

- `execution/serving/GPUServingGeometry.{h,cpp}` and `kernels/common/ServingStepRules.h` give 1–64 seats, 0 ≤ D ≤ 5 and D < B ≤ 32. `plan` counts live Decode seats with permission or forced output before page grants. Use the successful decode set for realized costs. A held seat makes the pre-grant prediction inexact.
- `findTurn` drains requests in step order. Let C(n,w) = ⌈n/w⌉. For depths d, let nⱼ count dᵢ = j and mₜ count dᵢ > t. Then G = Σⱼ C(nⱼ, ⌊B/(j+1)⌋) and R = Σᵢ (1+dᵢ). Clamping capacities to the physical seat count leaves C unchanged. Even (0,1) at B = 16 takes two target bodies.
- Charge F(m,w) = c₀ C(m,w) + cᵣ m. Inline drafting costs Σₜ F(mₜ,B). DSpark costs F(m₀,w) with w = 1 for unbatched blocks or min(B,8) for batched blocks. In this revision `after` sets `following` on settled verification rows whenever a predictor exists, **including block mode**. Fold the follow into the target prices. Thus T = t₀ G + X, where X = tᵣ R + drafting. Only the forward counts are hardware independent. The affine ledger assumes t₀ > 0 and nonnegative remaining prices.
- `takeResults` stops at the first mismatch. Sᵢ(m) is conditional survival through m drafts. E(d) = N + Σᵢ Σₘ₌₁..dᵢ Sᵢ(m) counts retained rows before terminal output clipping. Prompt work, queue delay and stop tokens are outside this decode objective. Add any common prompt cost to X if pricing a whole step.

## When to collapse or cap

For a replacement u define A = E(u)G(d) − E(d)G(u) and H = E(d)X(u) − E(u)X(d). The exact strict test is **t₀ A > H**. If A > 0 the threshold is H/A. At A = 0 require H < 0. A negative slope reverses the threshold. Equality gives equal rates. This test covers a best common depth, the minimum depth, and mixtures with locked seats. For G(d) ≥ 2 and G(u) = 1 it suffices to bound E(d) above by U and X(d) below by L and check U(t₀+X(u)) < E(u)(2t₀+L).

For N ≤ B, exactly the common depths through min(D,⌊B/N⌋−1) fit one body. The capped winner is globally optimal over vectors if every multiple-body vector loses to some such depth (`single_body_optimal`). For just the common actions it suffices that no omitted arm beats the capped winner (`capped_exact`). When B/2 < N ≤ B only zero fits. When N > B there is no one-body depth. Scan all arms, including zero with ⌈N/B⌉ bodies.

* With B = 8, D = 3, two seats with p = 0 and 1, and (tᵣ,c₀,cᵣ) = (10,0,1), the split (0,3) earns 5/(2t₀+53). Common j earns (2+j)/(t₀+20+22j). For t₀ ≥ 24 the best common choice is 3. The split wins below 33, ties at 33 and loses above 33. A forced zero makes common positive depths infeasible across both seats.
* For four perfect seats at B = 7 and t₀ = 22 with the same remaining prices, depth two beats zero, 12/172 > 4/62. At N = 9, B = 8 depth one beats zero, 18/255 > 9/134. Neither fragmentation nor overflow alone certifies loss.

## Renewal and feedback

`conditional_progress` uses linearity across seats. For any predictable fixed-load homogeneous policy with the same conditional means, sum E(k) − λT(k) ≤ 0 over histories with their visitation masses. The least such λ is max E/T, attained by repeating a maximizing arm. This bounds the ratio of expected totals, including predictable stopping. No independence between seats is required. The ascending strict scan is exact even at price cliffs. `integer_scan_exact` proves the executable cross-product version for Q20 rewards and integer times.

For loads low and high with nested feasible intervals, the smallest optimizer is nonincreasing if for every i < j the difference r(j)−r(i) cannot increase, or if the positive rate ratio r(j)/r(i) cannot increase. Discrete body counts can violate both. With p first-hop survival, q conditional second-hop survival and Tⱼ the common costs, zero beats one iff p < T₁/T₀−1. One beats two iff pq < (1+p)δ with δ = T₂/T₁−1. For q = p and δ ≥ 0 the boundary is (δ+√(δ²+4δ))/2. At L4 N = 8 the two estimated thresholds are 0.3124 and 1.0532.

For each common exposure histogram h, Hₘ = Σₗ≥ₘ hₗ. At supported depths the empirical mean is 1 + Σₘ Hₘ/Σₗ hₗ. Sum seat means, or use N times a representative pooled mean. For executed depth d and latent prefix X let a = min(X,d). The individual controller wants c.

| Observation | Individual observation | Mixed-depth evidence |
|---|---|---|
| d ≥ c | min(a,c) is exact | All exposed hops |
| d < c and a < d | a = X is exact | Include the failed hop |
| d < c and a = d | Only X ≥ d is known | No failure at the cap |

Hop j, zero based, is at risk iff j < d and j ≤ a. It passes iff j < a. Pool within a stratum with a common conditional hop law. The conditional prefix likelihood factors into qⱼ raised to passes times (1−qⱼ) raised to failures. The product-limit fit uses sⱼ/nⱼ, including endpoint optima. Zero risk leaves that factor unidentified. This likelihood assumes the corresponding conditional Bernoulli model. Correlated seats can require a joint law. An IFR tail repeating the last observed conditional factor gives a sharp upper envelope. A Beta continuation is an estimate.

Predictability gives an unbiased estimating equation E[sⱼ−qⱼnⱼ] = 0. It does **not** guarantee unbiased fitted ratios. Stop after the first success or after two fair trials and the fitted mean has expectation 5/8. Pooling unlike prompts can also change the risk population. Even at constant p = 0.8, expected accepted/drafted at depth two is 0.72. A histogram of accepted lengths alone loses the exposure depth.

With exact zero-arm price and optimistic coverage of a profitable alternative, zero cannot win. If the optimal arm stays covered and each inferior arm's upper error falls below its gap after Mⱼ direct plays, total surplus regret through that horizon is at most Σⱼ Mⱼ(λ−rⱼ)Tⱼ. The device uses a separate deterministic safeguard. Probe the maximum feasible common depth at eligible counts 4,16,36,…, so a persistent seat with positive feasible depth and available pages cannot stay at zero. Each clock adds at most ⌊√H/2⌋ probes by H, each costing at most the maximum one-step regret. Infinitely many costly probes preclude a constant lifetime bound. The Beta policy has no unconditional UCB coverage guarantee.

## Device integration

The [patch](mtp_continuous_batching_optimality.patch) changes only `kernels/common/ServingStepRules.h`. It targets the supplied deployments. Bind prices to the actual deployment before use. Geometry alone cannot identify a GPU.

1. `GPUServingSession.cpp::depthPolicy` disables mid-round stopping and clamps positive policy depths. `enter` initializes the 132-word rows and disables DRY drafting. After the suspension check, run `commonDepth` once before `takePages`. Exclude inactive seats. Pin DRY, forced tokens, and seats without positive headroom to zero. Keep Fixed and Observe at their allowed depths. Enforce block context for a whole block, permission, remaining output, context and per-seat maximum. The intersection of movable limits gives K. A single movable seat uses the same scan.
2. Use `State.growth` for Q20 survival and `release` for locked depth or a sentinel until page planning reuses both. Price locked groups once. For k = 0..K, merge M movable seats into locked group k by adding C(nₖ+M,wₖ)−C(nₖ,wₖ) launches. Advance the running row and predictor costs by one hop, using the corresponding difference for draft launches. Block drafting pays only at k = 1. Update each movable survival by rounded multiplication by (s+4)/(n+5) inline or (s+4)/(n+6) block. Compare 64-bit cross products strictly. The added work is O(seat_count × (D+1)) in one thread, with no new arrays. Existing age and page scans have their own cost.
3. Apply the winner to `Step.drafts` only. Keep the original three-argument `draftsOf` behavior for direct callers and retain the individual policy without a bound profile. The example enables inline B16 D4 and block B8. Preserve page safety, fallback to zero and held-seat behavior. Never overwrite a positive controller depth with zero.
4. In `commit` record physical risk/pass evidence before policy mutation. In the serving-only rows of `DeviceGenerationControlLayout.h`, words 122–125 hold risks 1–4 and 126–129 hold passes 0–3. Risk 0 is `Seat.rounds`. Pass 4 is `Seat.accepted` minus the other passes. Word 5 clocks committed eligible decisions including zeros. Retry a due probe on page fallback. These roles require fresh, zero-initialized rows without per-hop confidence telemetry or another transaction-count writer.
5. Publish the first min(a,c)+1 verified rows via `commitAppend`. Use the actual row increment for both the publication witness and word 43. Pass min(a,c), rollback iff a < d and a < c, and budget-limited iff d < c and a = d to `SamplingMath.h::record_device_generation_depth_observation`. Skip it at d = 0. Restore physical word 43, append remaining reserved rows and truncate once to a+1. Keep physical counters and `finishDecodes` unchanged. The original learner retains its histogram (108–115), decay, `selectNextDepthFromHistogram32B` and generated single-request pricing. Its eligible windows can overrepresent early rejections. Only the separate risk/pass bank drives batch survival.

## Evidence and reproduction

The supplied Qwen4-35B-A3B-UD-IQ3_S L4 pure decode rates select k = 3,3,1,1 among measured k = 0..3 at 1,2,4,8 clients. Corresponding **existing fixed** cold aggregate rates are 70.9,100.7,128.8,134.9 versus dynamic 70.3,77.2,85.2,93.7 tok/s. At 12 clients with parallelism eight only nominal zero and dynamic are reported, 99.5 and 91.0. The runs do not identify a common survival curve or a new policy's end-to-end speed.

The replay uses measured homogeneous step times where available, with no-MTP cold decode as a proxy for zero. For missing shapes it fits warm zero latency, then cold residual per hop, giving (14026,3053,250,1608) microseconds. Above eight homogeneous seats retain the eight-seat residual for measured depths. Mixed or pinned vectors use the affine model. These extrapolations depend on cache state and follow overhead. DSpark uses the header's (6000,970,1200,300) microsecond model. All synthetic rates divide conditional progress by charged time along seeded histories. The independent comparator optimizes each seat in isolation over positive depths.

At p = 0.8, eight L4 seats yield 145.6 independent, 178.4 common optimum and 176.9 online tok/s. The half-zero, half-perfect mix yields 149.3, 148.7 and 147.6. Under simulated arrival churn those figures are 122.3, 134.3 and 121.0. Even the instantaneous optimum can lose to a single Dinkelbach price across a known exogenous load sequence (135.5). Persistent low acceptance followed by recovery is tested separately.

```sh
python3 mtp_continuous_batching_optimality_experiments.py
scripts/check_mtp_continuous_batching.sh /home/dbsanfte/llaminar-pr67 --cuda
```

The optional second command patches a temporary header under `.lake` and builds the upstream replay plus [additional tests](../scripts/mtp_continuous_batching_replay.cpp). Omit `--cuda` for host-only validation. With CUDA 13.5 it checks the real `CUDAServingWindow.cu` kernel resources for sm_89 and sm_90. These checks cover compilation and host replay. They do not measure live GPU speed or verify arbitrary compiler versions.
