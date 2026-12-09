# Track 61 · Shared-cache bypass and decay-conditioned GDN storage

**A streaming load helps when the reusable bytes it protects exceed the weight bytes it must fetch again.** For GDN state storage, the corresponding decision needs a per-head decay bound, an error budget for the candidate format, and a tolerated state error. The 28 Lean results below establish these criteria. The [Python replay](../qfn_gdn_l2_bypass_state_precision_experiments.py) supplies synthetic traces and storage experiments.

## What the GPU runs measured

On MI50, §7.6C reports an 8 MiB L2 and an 88.5% L2 hit rate in a warm TP4 QSA run. For Win #24, cold single-GPU measurements predicted 0.04–0.32 ms saved per 48 layers. Three real TP4 mixes saved 0.824–1.053 ms/token with the combined HCFFN changes, which included streaming loads, preload overlap, and unpack changes. The audit attributes the larger gain to inter-layer cache survival. Its timings do not identify the refill bytes of individual activations, GDN states or LUTs. The later combined checkpoint cleared all five MI50 M=1 gates at 6.704–6.869 ms/token. [Cache counters](qfn_empirical_trained_qfn_mi50_audit.md#L425) · [Win #24](qfn_empirical_trained_qfn_mi50_audit.md#L500) · [Combined checkpoint](qfn_empirical_trained_qfn_mi50_audit.md#L604)

For Win #35, a cold six-layer Q8_0 M=8 Verify_GDN probe suggested 0.35 ms saved. Paired profiling over 7,488 calls measured **0.00 µs** gain. The audit attributes the apparent win to allocation and clock alignment and records a SHA-256-identical revert for that variant. A byte trace can exhibit the same direction of benchmark error without identifying the cause of that timing. [Win #35 and profiler attribution](qfn_empirical_trained_qfn_mi50_audit.md#L583)

## When bypass changes memory traffic

Let U be a reusable cohort, S a disjoint fresh weight stream, and C the fully associative cache capacity, all in equal-sized lines. U may represent activations, a live state tile, a shared LUT or QSA KV. Start with U resident in ascending recency or insertion order. Each layer makes r consecutive forward weight passes, then revisits U in its original order. Additional immediate scans of U hit. This provides at least two touches across the initial scan and revisit. Bypass sends every streamed read to external memory.

| Result | Condition and consequence | Lean proof |
|---|---|---|
| Full pollution | For U ≤ C < U+S, each forward revisit misses. Earlier misses advance the FIFO insertion count and earlier distinct references advance the LRU age. | [forward_scan_full](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L44) |
| Joint fit | With the stated entry order and U+S ≤ C, every revisit hits. | [forward_scan_fit](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L52) |
| Access-order obstruction | C=U=3, S=1. Revisiting newest first costs one refill. Oldest first costs three under either policy. | [footprint_only_counterexample](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L70) |
| Single-pass saving | With a warm entry and r=1, L layers save exactly L·U lines, strictly positive for positive sizes. Multiply by bytes per line. | [single_pass_pollution](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L81) |
| Batched weight cost | When S ≤ C, caching pays the first fresh fill and hits on consecutive repeats. Bypass adds (r−1)·S lines. | [repeated_weight_reloads](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L93) |
| Strict crossover | Under full pollution, bypass wins exactly when U > (r−1)·S. | [batch_crossover](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L98) |
| Loss and tie | With V lines actually protected, bypass loses if V < (r−1)·S and ties at equality. Common eviction makes V=0, so cacheable weight reuse still carries a penalty. | [bypass_loss_or_tie](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L107) |
| Cold-entry bias | With a cold graph entry the first fill is common. Flushing every layer hides (L−1)·U lines of live savings. | [cold_flush_hidden_gain](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L115) |
| Amplification | For positive local saving Δ in the same units, live/local = 1+(L−1)·U/Δ. The ratio is unbounded as L grows. | [amplification_ratio](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L122) |
| Phantom gain | A single-pass polluted probe saves U even when a common capacity-sized stream removes the live benefit, or when both live cohorts fit. | [phantom_single_pass](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L132) |

**Replay.** All three capacities give 5.875 MiB cold and 17.625 MiB live savings over 48 layers. A 0.25 MiB cohort survives 47 boundaries. A final within-layer reuse supplies the 5.875 MiB local saving, chosen to realize exactly 3×. In a separate eight-pass six-layer probe, weights exceeding capacity give a 1.5 MiB apparent saving. A common intervening eviction gives zero live savings. For a fitting weight stream with U=7S and U+S>C, eight passes tie. Sixteen passes cost bypass an extra **408 MiB** on the MI50 trace, **312 MiB** on the 3090 trace and **4,632 MiB** on the XTX trace. S scales with C in this last comparison. The simulator checks grouped scans against individual 64-byte lines.

The ideal bypass model describes a possible effect of MI50 `slc`. NVIDIA specifies `ld.global.cs` as allocating with evict-first priority in L1 and L2. On the 7900 XTX, 96 MiB is Infinity Cache and the L2 is 6 MiB. Each replay models one capacity at a time. Translating a traffic difference into time needs the live instruction policy, traffic counters and a paired timing. [NVIDIA cache operators](https://docs.nvidia.com/cuda/archive/12.3.0/parallel-thread-execution/index.html#cache-operators) · [AMD cache specifications](https://rocm.docs.amd.com/en/docs-6.3.3/reference/gpu-arch-specs.html)

## State error and the precision decision

For equal starting states and a shared GDN write, the difference evolves as $D_{t+1}=\lambda(I-\beta_t k_t k_t^T)D_t+E_t$. The key-step condition is $0\le\beta_t\lVert k_t\rVert^2\le2$. Errors and budgets below use the Frobenius norm. For a varying time gate, a certified per-head supremum below one can replace the constant decay in the bound. [GDN contraction and time-varying bounds](../MLResearch/GDNContractiveQuantAndDecay.lean#L135)

| Result | Consequence | Lean proof |
|---|---|---|
| One noisy write | The shared affine input cancels. Householder contraction and the triangle inequality give next error ≤ λ times previous error + ε. | [noisy_gdn_step](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L161) |
| Finite horizon | After T steps, error ≤ ε(1−λᵀ)/(1−λ) for 0 ≤ λ < 1. | [finite_noise_envelope](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L173) |
| Sharpness | β=0 and repeated aligned noise attain the formula in one coordinate. | [aligned_sharp](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L195) |
| Equilibrium | The sharp envelope tends to ε/(1−λ). It is strictly below the limit exactly when ε·λᵀ > 0. At λ=0 a positive-time step already reaches the cap. | [equilibrium_and_strictness](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L208) |
| Decay dependence | λ ≤ 0.5 gives gain ≤2 and λ ≤ 0.9 gives ≤10. At 0.999 and 0.9999 the gains are 1,000 and 10,000. | [gain_dichotomy](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L224) |
| Precision budget | For tolerance τ the worst-case steady-state certificate is exactly ε ≤ τ(1−λ). Each candidate format needs its own ε over the live state range. | [precision_budget](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L232) |
| Rate model | With sensitivity w=(1−λ)⁻² and continuous bits b, weighted squared error x=w·2⁻²ᵇ gives b=½ log₂(w/x). | [bits_realize_distortion](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L244) |
| Optimal allocation | For 32 heads and total distortion D, set each weighted contribution to D/32. Summing log(y) ≤ y−1 proves optimality, strict for any other feasible allocation. | [optimal_rate_allocation](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L281) |
| Uniform precision | At the uniform allocation’s exact distortion, heterogeneous decays strictly reduce total continuous bits. Rounding rates to supported formats or bounding rates can remove the strict gain. | [heterogeneous_beats_uniform](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L298) |

The replay uses rational arithmetic for aligned error and a non-axis rank-one step. Across 32 synthetic heads and 192 shared-input steps per head, maximum Frobenius deviations from a binary64 reference were **3.23×10⁻⁷ FP32**, **0.00430 FP16**, **0.03515 BF16** and **0.03582 Q8_0**. Every step satisfied its measured noise envelope. At λ=0.9999, T=100,000 attained 99.99546% of the sharp asymptote. In the continuous unit-scale rate model, a synthetic spectrum spanning 0.5–0.9999 used **327.292 bits** across 32 scalars at the same squared-error budget as **512 uniform bits**. These are fractional rates before packing. The optimal rates are nonnegative when D/32 ≤ min(w).

## State footprint and residency

A head stores 128×128 values. Across 36 layers, FP32 occupies **75,497,472 B = 72 MiB**. FP16 and BF16 halve the footprint. A Q8_0 block stores 32 signed bytes and a two-byte scale in place of 128 FP32 bytes, a **3.765×** reduction. The table charges one full read and write per token and balances each format across four shards. These are logical traffic savings. They translate into HBM savings to the extent the accesses reach external memory. Verification with multiple rows also depends on when the kernel reads and commits intermediate states. [Geometry proof](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L330) · [Traffic proof](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L358)

| FP32 / 16-bit / Q8_0 heads | MiB/layer | State MiB | TP1 R+W MiB | Saved MiB TP1 / TP4 per GPU | Layers fitting MI50 / 3090 |
|---|---:|---:|---:|---:|---:|
| 32 / 0 / 0 | 2 | 72 | 144 | 0 / 0 | 3 / 2 |
| 16 / 16 / 0 | 1.5 | 54 | 108 | 36 / 9 | 4 / 3 |
| 8 / 24 / 0 | 1.25 | 45 | 90 | 54 / 13.5 | 5 / 4 |
| 0 / 32 / 0 | 1 | 36 | 72 | 72 / 18 | 7 / 5 |
| 8 / 16 / 8 | 1.1328125 | 40.78125 | 81.5625 | 62.4375 / 15.609375 | 6 / 4 |

The last column reserves 1 MiB for other data and uses TP1 layer sizes. Each of the 36 GDN layers owns a distinct state. Only data accessed again within the cache lifetime contributes to U. For reserve A ≤ C and layer size P>0 the exact capacity limit is ⌊(C−A)/P⌋. A mix of FP32 and 16-bit heads fits in 1.25 MiB exactly when at most eight heads use FP32. The **1–1.25 MiB** range therefore saves **54–72 MiB/token** at TP1. The broader **36–72** range includes 1.5 MiB layers. Another balanced example uses 24 layers with 12 FP32 heads and 12 with eight, the rest FP16. Its 48 MiB state saves 48 MiB/token at TP1 and 12 MiB/token/GPU at TP4. Actual residency also depends on access order and set conflicts. [Capacity threshold](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L336) · [Head threshold and device counts](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L343)

## Deployment obstructions

- **All-slow spectrum.** If all 32 heads have λ ≥ 0.999, a policy compressing only heads with λ ≤ 0.9 selects **0/32** and saves **0 bytes**. Keep FP32 as the reference for slow heads. A decay threshold alone cannot certify a format. A live per-head, per-layer gate capture over relevant contexts, observed state magnitudes and format-specific rounding errors are prerequisites for claiming savings on trained QFN. [All-slow proof](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L371)
- **Stagnation at zero.** With gradual underflow, round-to-nearest-even, and δ=2⁻¹⁴⁹, each update from zero lies below half the FP16 and BF16 minimum subnormal. Storing λS+δ therefore returns zero forever in both formats. The exact-real λ=0.999 recurrence tends to 1,000δ. Relative to that reference, the rounded trajectory has 100% error at every positive time. [IEEE zero cells](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L394) · [Rounded iterates](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L399) · [Real limit and relative error](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L416)
- **FP32 has a different equilibrium.** For the same input, a binary32 fused multiply-add with the binary32 value of 0.999 reaches **501δ** at step 501 and stays there. This witness specifies subnormal handling and operation order. [Binary32 witness](../MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean#L443)

Run both checks from the repository root.

```sh
lake env lean --trust=0 -DwarningAsError=true MLResearch/GDNMultiLayerL2BypassAndStatePrecision.lean
python3 -B -Werror qfn_gdn_l2_bypass_state_precision_experiments.py
```
