# Track 69 · Batched GDN state dominance

**Batch 21 decision.** Keep Dense FP32 for single-request decode. Hold Dense FP16 for opt-in batched serving at measured RTX 3090 TP=1 batch sizes 8, 16, 32 and 64. At B=64 it takes **8.854 ms**, ahead of the **9.255 ms** zero-SVD oracle, **17.463 ms** Dense FP32 and **75.807 ms** Brand-SVD. FP16 saves **8.609 ms per batched state step** and **3.624 GB of resident state**. Adaptive FP16/FP32 takes **12.357 ms** and is the minimum-byte mixed-width choice when designated slow heads require continuous FP32 storage. These times cover the GDN state operation. Serving admission also needs a measured whole-step gain and a quality budget. [Batch 20 validation data](qfn_batch20_outofsample_validation.json) · [Audit §10.5](qfn_empirical_trained_qfn_mi50_audit.md#L910)

The validation file uses schema `qfn.batch20_oos_validation.v1` and records `llaminar` revision `3a7754d22`. The reference capture used Qwen3.8-Flash-Next UD-Q4_K_XL, unsplit CPU FP32, 554 prefill tokens and 31 decode steps on C++/linear-algebra text held out from the 595-token ML prompt. The head census covers 36 layers × 48 heads. The two source objects are `track65_live_wy_head_stability_and_track62_qsa_wo_stretch` and `cuda_track62_audit_and_track63_65_silicon_summaries`. The verifier reads their decimal records as exact rationals. [Validation data](qfn_batch20_outofsample_validation.json) · [Python verifier](../qfn_batched_fp16_gdn_state_experiments.py)

## A. What the byte floor predicts

For a square state of dimension $d$, a full FP32 head holds $4d^2$ bytes. Two dense FP32 rank-$r$ factors hold $4(2rd)$ bytes. Count the two factors even if updating them costs zero FLOPs. Omit singular-value vectors, metadata, scratch and buffering to favor the oracle. Reading and writing each payload once doubles the absolute traffic. With head fractions summing to one, the traffic and resident fractions relative to FP32 are

$$
F_{\rm strat}=f_{\rm slow}+f_{\rm mid}\frac{2r_{\rm mid}}{d}
                         +f_{\rm fast}\frac{2r_{\rm fast}}{d},
\qquad F_{\rm FP16}=\tfrac12.
$$

At any positive payload and common positive bandwidth, FP16 moves strictly fewer bytes and has strictly less ideal streaming time **if and only if** $F_{\rm strat}>1/2$. At $(d,r_{\rm fast},r_{\rm mid})=(128,2,32)$ with $(266,758,704)/1728$, the oracle fraction is **17461/27648 = 0.631547**. The B=64 state payloads below use decimal GB and exclude the rest of the model. [`stratified_payload`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L28) · [`dense_half_payload`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L37) · [`strict_zero_svd_oracle`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L42) · [`qfn_oracle_separation`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L49)

| B=64 layout | Resident fraction | Resident GB | State ms, RTX 3090 TP=1 |
|---|---:|---:|---:|
| Dense FP32 | 1 | 7.247757 | 17.463 |
| Dense FP16 | 1/2 | 3.623879 | 8.854 |
| Dense BF16 | 1/2 | 3.623879 | Unreported |
| Lossless-slow two-factor oracle | 17461/27648 | 4.577296 | 9.255 (zero-SVD comparator) |
| FP16 with 704 FP32 heads | 19/27 | 5.100274 | 12.357 |

The byte model predicts the ordering. Multiplying 17.463 ms by 0.631547 gives **11.029 ms**. The CUDA oracle comparison independently reports **9.255 ms**, or 0.5300 of its FP32 time. Even against that more favorable comparator FP16 wins by **0.401 ms**. Its B=64 effective bandwidth is $2(3.623879\,\mathrm{GB})/0.008854\,\mathrm{s}=818.6$ GB/s, versus 830.1 GB/s for FP32. [Validation data, `sm86_gdn_state_ms`](qfn_batch20_outofsample_validation.json)

**The Brand-SVD crossover depends on the ridge.** Write $P$ for sustained FLOP/s, $v$ for sustained bytes/s, $I=F/b$ for work per byte and $I_*=P/v$. The ideal time is $\max(F/P,b/v)$. If $I_{\rm dense}\le I_*<I_{\rm SVD}$, the dense time equals $b_{\rm dense}/v$ and the SVD time equals $F_{\rm SVD}/P$. Their ratio is exactly $(F_{\rm SVD}/F_{\rm dense})I_{\rm dense}/I_*$. A tenfold work increase gives a lower bound of $10 I_{\rm dense}/I_*$ **under those ridge hypotheses**. Timing the kernels establishes the realized slowdown. The capture supplies no sustained arithmetic ceiling for the SVD kernel. [`memory_roof`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L55) · [`compute_roof`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L61) · [`brand_roof_ratio`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L67)

| Per-head work model | FLOPs | R+W bytes | FLOP/B | Work / dense |
|---|---:|---:|---:|---:|
| Dense FP32 | 114,688 | 131,072 | 0.875 | 1.000× |
| JSON rank 32, K=1 | 1,021,068 | 65,792 | 15.5196 | 8.903× |

The audit quotes a separate approximate per-step estimate of **1.2M FLOPs, 10.6×** and reports that buffering 32 updates raises VRAM to **100.2%** of dense. The exact JSON ledger above gives **8.903×** under its own counting convention. The silicon measurements below time the Track 65 **mixed** policy. The Xeon record explicitly distinguishes mixed and uniform-rank runs. [Validation data, `per_head_crossover`](qfn_batch20_outofsample_validation.json) · [Audit §10.5](qfn_empirical_trained_qfn_mi50_audit.md#L917)

| RTX 3090 configuration | FP32 ms | Brand ms | Zero-SVD ms | FP16 ms | Brand / FP32 | FP16 saving, ms |
|---|---:|---:|---:|---:|---:|---:|
| TP2 M1 | 0.137 | 0.602 | 0.080 | 0.071 | 4.394× | 0.066 |
| TP1 B1 | 0.273 | 1.156 | 0.153 | 0.140 | 4.234× | 0.133 |
| TP1 B8 | 2.183 | 9.458 | 1.163 | 1.108 | 4.333× | 1.075 |
| TP1 B16 | 4.366 | 18.940 | 2.317 | 2.215 | 4.338× | 2.151 |
| TP1 B32 | 8.729 | 37.896 | 4.626 | 4.428 | 4.341× | 4.301 |
| TP1 B64 | 17.463 | 75.807 | 9.255 | 8.854 | 4.341× | 8.609 |

| MI50 configuration | FP32 ms | Brand ms | FP16 ms | Brand / FP32 | FP32 / FP16 |
|---|---:|---:|---:|---:|---:|
| TP4 B1 | 0.111 | 1.617 | 0.066 | 14.568× | 1.682× |
| TP1 B1 | 0.355 | 6.032 | 0.188 | 16.992× | 1.888× |
| TP1 B4 | 1.299 | 21.781 | 0.644 | 16.768× | 2.017× |
| TP1 B16 | 5.123 | 97.196 | 2.465 | 18.972× | 2.078× |
| TP1 B32 | 10.234 | 201.552 | 4.893 | 19.694× | 2.092× |
| TP1 B64 | 20.393 | 395.526 | 9.716 | 19.395× | 2.099× |

On one 28-core Xeon 6238R socket at B=1, dense FP32 took **1.962 ms** (115.4 GB/s) and the Track 65 mix took **6.289 ms**, or **3.205×** as long. The individual rank-2, rank-16 and rank-32 timings were **0.097, 2.202 and 12.472 ms**. The CPU record omits an FP16 timing. The audit’s **3.2–19.4×** summary captures the Xeon mix and MI50 B64 endpoints. Including MI50 B32 extends the maximum to **19.694×**. The GPU sweep and held-out errors support rejecting mixed Brand updates for this serving use. [Validation data, `cpu_xeon6238r_28c_socket0_measured` and `mi50_gpu1_measured`](qfn_batch20_outofsample_validation.json)

## B. A stable median can hide a rank obstruction

Rows classify each head by its prompt595 median decay. Columns classify the same head by its held-out median. Fast means $\lambda<0.5$, mid means $0.5\le\lambda<0.99$ and slow means $\lambda\ge0.99$. [Validation data, `track65b_stability_and_crossover`](qfn_batch20_outofsample_validation.json)

| prompt595 → held-out | Fast | Mid | Slow | Row total |
|---|---:|---:|---:|---:|
| Fast | 237 | 29 | 0 | 266 |
| Mid | 2 | 711 | 45 | 758 |
| Slow | 0 | 22 | 682 | 704 |
| Column total | 239 | 762 | 727 | 1,728 |

Median agreement is **1,630/1,728 = 94.33%**. Yet **29/266 = 10.9%** of fast heads moved to mid and **45/758 = 5.9%** of mid heads moved to slow. On individual tokens, 1,233 heads visited the slow band on prompt595 and 1,326 on held-out. Their union was **1,331/1,728 = 77.0%**. The held-out visits include **611/758 = 80.6%** of prompt595-mid heads and **11/266 = 4.1%** of prompt595-fast heads. Only **67/1,728 = 3.9%** stayed strictly below 0.5 on both prompts. [`qfn_excursion_counts`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L219) · [Validation data, `excursions`](qfn_batch20_outofsample_validation.json)

**What fails under a static cap.** Consider any $W$-token window with $0<h\le1$ and $\lambda(t)\ge h$. Start with a diagonal state in orthonormal coordinates. Use unit coordinate keys, matching unit value targets and learning rate one. The actual GDN delta update resets the written diagonal to one and multiplies every other diagonal by the current decay. A coordinate written at time $t$ retains magnitude at least $h^{W-1-t}$ at the end. If $r+1$ distinct axes are written during the window, each retains at least $h^{W-1}>0$. This construction permits repeated writes and time-varying decays. [`orthogonal_write_rollout`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L91) · [`excursion_retention`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L105) · [`dynamic_excursion_obstruction`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L196)

Take **any** rank-at-most-$r$ approximation $A$. Its restriction to those $r+1$ rows and columns has a nonzero kernel vector. Extend that vector by zeros to a full probe $x$. On the selected coordinates the residual acts diagonally, so $\|(S-A)x\|_2/\|x\|_2$ is at least their smallest magnitude. In sorted singular coordinates choose the leading $r+1$ axes to obtain **$\|S-A\|_2\ge\sigma_{r+1}(S)$**, also a lower bound on Frobenius error. For the excursion witness this is at least $0.99^{W-1}$ at $h=0.99$. The verifier constructs variable-decay examples with a median-fast prefix, reaching $\sigma_3=0.983072$ and $\sigma_{33}=0.833057$. [`singular_block_obstruction`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L137) · [`first_discarded_singular_value`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L186)

A single high-$\lambda$ observation supplies neither a window length nor independent value writes. Orthogonal keys can all write zero values. The 77.0% therefore measures exposure to the slow band. The construction explains why a prompt-level median cannot certify accuracy for fixed $(2,32)$ caps. Full-width FP16 retains all 128 coordinate slots under any regime sequence and can store the rank-128 identity exactly. Its rank-projection error is identically zero on the **stored** matrix. Rounding can still change a particular matrix’s numerical rank and its readout. [`dense_full_width`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L211)

## C. Exact mantissa separation and a stagnating recurrence

For rounding to nearest with $p$ significant bits, $u=2^{-p}$. FP16, BF16 and FP32 have $p=11,8,24$ respectively. Thus **$u_{\rm BF16}=8u_{\rm FP16}$** and **$u_{\rm FP16}=8192u_{\rm FP32}$**. In normalized units, the scalar envelope for constant $0\le\lambda<1$ is $E_\infty=u/(1-\lambda)$. A forcing of $+u$ each step converges to it from any initial error. Perturbations bounded in magnitude by $u$ stay inside it if initialized inside it. This gives an **exact 8× ratio of envelopes** for every such decay. At $\lambda=0.999$, these envelopes are 0.48828125 and 3.90625 for FP16 and BF16 respectively. [`bf16_fp16_gap`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L232) · [`fp16_fp32_gap`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L235) · [`steady_limit`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L241) · [`steady_precision_separation`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L261)

| Held-out CUDA summary | FP16 relative error, p50 | BF16 relative error, p50 |
|---|---:|---:|
| Fast | 8.35e-5 | Unreported |
| Mid | 2.89e-4 | Unreported |
| Slow | 1.07e-3 | 9.50e-3 |

The slow median ratio is **8.8785×**. The separate slow-head `pf_all_rel` series gives FP16 **0.00105559 p50 / 0.017922 max** and BF16 **0.00944761 p50 / 0.096407 max**. The audit quotes **0.0967** as the BF16 slow maximum. The CUDA JSON summary supplies the p50 and omits that maximum. The shipped WY-TF32 pooled p50/max are **0.00110 / 0.00817**. Dividing the pooled p50 by the fast and mid FP16 medians gives **13.17× and 3.81×**. The audit’s “4–10×” and “60× cleaner than rank-32 p90” are cross-summary comparisons. For scale, the earlier rank-32 pooled terminal-prefill query p90 is **0.0691135**, about 65× the newer slow FP16 median. A paired same-head, same-prompt, same-percentile comparison would require a joint record. [Validation data, CUDA summary and `track65_rescue_state_precision_heldout`](qfn_batch20_outofsample_validation.json) · [Earlier rank-32 profile](qfn_live_numerical_profile_q4kxl.json) · [Audit §10.5](qfn_empirical_trained_qfn_mi50_audit.md#L918)

For a normal state $S$, the sufficient stagnation band $|\Delta S|<(u/2)|S|$ is eight times wider in BF16. At a positive power of two with a normal predecessor the inward spacing is $uS$, making $uS/2$ the **exact inward midpoint**. Elsewhere the precise midpoint depends on binade and update direction. With $S=1$ and $\Delta S=-2^{-10}$, the result is exactly two FP16 predecessor steps below one. BF16 rounds back to one. Lean checks both nearest-even values on the exact rational grid. [`stagnation_separation`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L287) · [`inward_stagnation`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L304) · [`binary_update_witness`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L322)

**Deterministic simulation.** Start each state at one. Multiply by FP32(0.999) in FP32, then round back to its storage format on every token. Python uses IEEE binary16 packing and BF16 round-to-nearest-even on FP32 bits, including tests of both midpoint parities. BF16 stalls on the very first update. The FP16 state moves on all 1,024 updates. [Python verifier](../qfn_batched_fp16_gdn_state_experiments.py)

| Updates | FP32 reference | FP16 state | BF16 state |
|---:|---:|---:|---:|
| 1 | 0.999000013 | 0.999023438 | 1.0 |
| 32 | 0.968491375 | 0.968750000 | 1.0 |
| 128 | 0.879798174 | 0.875000000 | 1.0 |
| 512 | 0.599146366 | 0.615722656 | 1.0 |
| 1,024 | 0.358976334 | 0.365722656 | 1.0 |

## D. Adaptive storage and batch admission

If a fraction $s$ of heads must follow an FP32 reference, protect those heads from initialization and store all others in FP16. The payload fraction is $F=(4s+2(1-s))/4=(1+s)/2$. Ideal streaming time and resident bytes both scale by $F$. Under identical inputs, arithmetic and initial state, a protected head has **zero additional storage-induced error relative to FP32** at every step. Any two-width assignment protecting a fraction $p\ge s$ uses at least as many bytes, with equality exactly when $p=s$. This establishes the Pareto knee within that policy family. [`adaptive_bytes`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L337) · [`adaptive_time_capacity`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L344) · [`protected_slow_trajectory`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L352) · [`adaptive_pareto_knee`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L362)

With 704 protected heads, $F=19/27=70.3704\%$ and ideal state speedup is **27/19 = 1.42105×**. At B=64 the measured speedup is **17.463/12.357 = 1.41321×** (rounded), **0.552%** below ideal. It saves **5.106 ms** and **2.147 GB**. The 704-head prompt595 mask covers 682 of the 727 held-out median-slow heads. A head promoted after FP16 writes carries its earlier error into FP32. If all 1,331 heads observed to visit the slow band needed continuous protection, the historical two-prompt mask alone would cost **88.51%** of dense. Any deployment with a different mask must reprice its bytes. [`qfn_b64_savings`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L401) · [Validation data](qfn_batch20_outofsample_validation.json)

**Integer Amdahl gate.** Fit a baseline whole-step time $T(B)=a+bB$ and per-request state saving $g$. Charge fixed conversion/dispatch overhead $o$ and reserve a minimum absolute saving $m$. Require $Bg-o\ge m+\eta T(B)$ for target fractional saving $0\le\eta<1$. With $g-\eta b>0$, the exact gate is

$$
B\ge B_{\min}=\left\lceil\frac{m+\eta a+o}{g-\eta b}\right\rceil_{\mathbb N}.
$$

For positive adjusted new time, this is equivalent to a speedup of at least $1/(1-\eta)$ after charging $m$. If the marginal gain cannot clear $\eta b$, enlarging the batch supplies no increasing margin against that target. A concrete **illustrative** floor of 1 ms per batched state step, $o=\eta=0$ and $g=8.609/64$ ms gives **$B_{\min}=8$**. The measured FP16 savings of 1.075, 2.151, 4.301 and 8.609 ms clear it at all four tested batches. Using $g=5.106/64$ puts the same illustrative adaptive gate at **13**. Only B=64 has a recorded adaptive timing. The endpoints establish a state-kernel crossover, with E2E scheduling costs still to measure. [`amdahl_batch_gate`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L370) · [`qfn_batch_gate`](../MLResearch/QFNBatchedFP16GDNStateDominance.lean#L388)

**B=1 remains NO-GO.** The RTX 3090 saves 0.066 ms at TP=2 and 0.133 ms at TP=1. On 4×MI50 TP=4, the historical **entire FP32 state time** of 0.084–0.120 ms consumes only **1.25–1.79%** of the 6.70 ms comparison step. Even removing all of it caps that step’s speedup at 1.0183×. In the separate MI50 sweep the FP16 saving is just **0.111 − 0.066 = 0.045 ms** for TP4 B1. The 6.70 ms denominator belongs to the MI50 comparison. No matched whole-step CUDA denominator appears in the timing rows. [Track 65 latency audit](qfn_regime_stratified_gdn_and_stationarity.md#L98) · [Validation data](qfn_batch20_outofsample_validation.json)

### Llaminar/llaminar serving contract

1. **Dispatch on actual concurrent decode requests.** Keep the FP32 path for B=1. Treat Dense FP16 at TP1 B=8,16,32,64 on RTX 3090 as opt-in candidates. Speculative prefix length and prefill chunk length do not count as concurrent requests. Measure intermediate batches, different TP layouts and ROCm on their own paths.
2. **Change persistent state storage at the kernel boundary.** Load the local 128×128 head state, widen to FP32, execute the same gated update and round once on storage. Keep that dtype in cache descriptors, checkpoint/restore and accepted-prefix commit or rollback. Count explicit conversions, temporary buffers and allocator padding in the timed path. Dense FP16 requires no SVD or regime lookup.
3. **Make slow-head protection explicit.** Allocate protected heads in FP32 from the start of the request. Ensure they receive the same inputs and FP32 updates as the reference. If protection changes, replay from an FP32 checkpoint with matching inputs for a zero-drift claim. Charge replay or shadow storage to the adaptive policy. Report the actual protected fraction and missed held-out slow heads.
4. **Gate rollout on serving evidence.** Compare each candidate with Dense FP32 under the same prompt, TP layout, occupancy and sequence lengths. Record full-step latency, throughput, peak resident bytes, per-regime retrieval p50/p90/max, router decisions and output divergence. Include long slow-decay windows and speculative rollback. Enable a precision mode only where the measured admission inequality and the serving quality budget both pass. Use the dense FP32 fallback for other cells. The BF16 slow tail and Brand timings rule them out as current candidates.

## Reproduce

From the repository root with the cached toolchain, these commands check all **28 public theorems**, the documentation lint and the deterministic experiments. The lint reads the full module on stdin.

```sh
export PATH="$HOME/.elan/bin:$PATH"
module=MLResearch/QFNBatchedFP16GDNStateDominance.lean
grep -c '^theorem ' "$module"
lake env lean --trust=0 -DwarningAsError=true "$module"
{ cat "$module"; printf '\n#lint only docBlame\n#lint only docBlameThm\n'; } | lake env lean --trust=0 -DwarningAsError=true --stdin -
python3 -B -Werror qfn_batched_fp16_gdn_state_experiments.py
```
