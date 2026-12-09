# Track 59 (Batch 19B) · Passive KV locality and opt-in hybrid KV

At 65,536 tokens the shipped MI50 FP16 path recorded 88.5% L2 hits at TP4 and 79.8% at TP1, with `MemUnitStalled = 0.1%`. Building the selected-KV union in a separate pass ran at 0.48× and 0.53× baseline speed. The bit-exact win came from coalescing K loads, removing LDS bank conflicts and using a persistent 240-CTA grid. The combined change saved 85.32 ms at 17,489 tokens and 182.12 ms at 33,291, with all 15 paired iterations faster. These are measurements from the audit. [Counters](qfn_empirical_trained_qfn_mi50_audit.md#L425) · [Two-pass results](qfn_empirical_trained_qfn_mi50_audit.md#L451) · [End-to-end results](qfn_empirical_trained_qfn_mi50_audit.md#L526)

## Which windows can reuse KV?

Let `u` be the number of distinct selected token IDs for one owner across `W` rows, each with `K` selections. In an isolated, fully associative cache with `u·b ≤ C`, every initially absent ID costs one fill. The cold byte ratio is exactly `W·K/u`, and the hit fraction is at least `1 − u/(W·K)`. Warm IDs can improve it. This counts token payloads and assumes no competing footprint or conflict eviction. Permuting independent CTAs preserves every FP32 output word, the FLOP count and the barrier count when each row runs its original program and writes its own output. The union is an analysis quantity. [Resident fills](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L31) · [Hit and reuse bounds](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L52) · [Schedule invariance](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L76)

For matched row groups, distinct request addresses turn the union into the sum of the group sizes. This costs between one and B times their shared-address union. For B equal groups of W/B rows, each of size u₀, the footprint is B·u₀·b. A repeated cyclic sweep has reuse distance B·u₀−1 across requests and u₀−1 within one request. Crossing capacity forces every cyclic revisit to miss. Other orders can still hit. Contiguity helps when nearby rows share IDs. For example, rows selecting A, B, A favor a stride of two. A monotone footprint and a latency-hiding floor give the feasible interval W_min ≤ W ≤ W_max. MI50 regressed at 60 and 120 CTAs and gained 59 µs/layer at 240 in the TP4 probe. [Tagged sum](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L84) · [Union envelope](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L88) · [Interleaved cliff](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L104) · [Concurrency interval](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L115) · [Underfilled grid](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L123) · [Grid measurements](qfn_empirical_trained_qfn_mi50_audit.md#L440)

The 16K profile gives mean unions for 4–32 rows of 512 four-token pools. The replay generates IDs to match the rounded prefix means and uses the measured lag-one overlap. It holds the rows and total work fixed for each scheduling comparison. The final two columns are cold, software LRU hit fractions on the MI50 budget. The audit's **hardware** disjoint counters were 54.1% TP4 and 34.5% TP1. [Activation profile](../data/qfn_empirical_activation_profile.json) · [Hardware distributions](qfn_empirical_trained_qfn_mi50_audit.md#L429)

| Layer | Mean distinct tokens, W=32 | Whole requests, contiguous | Four requests, round-robin |
|---|---:|---:|---:|
| L3 | 7,815.2 | 88.07% | 54.6% |
| L23 | 8,904.0 | 86.25% | 50.6% |
| L43 | 9,444.8 | 84.69% | 46.3% |

## Transactions and channel aliasing

A 16 KiB L1D holds 256 lines of 64 B. After 256 distinct intervening lines, fully associative LRU fetches the second 32 B half again. K costs 128 B for 64 B useful. With equally sized V read once, total traffic falls from 192 B to 128 B, a one-third saving. The measured L2→CU totals fell from 1,549 to 1,036 MiB at TP4 (33.12%) and 3,117 to 2,093 MiB at TP1 (32.85%). TP4 LDS conflicts went from 11.30 in the original probe to 0.00 after the coalescing and LDS changes. [Half-line law](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L129) · [Combined traffic](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L134) · [Final counters](qfn_empirical_trained_qfn_mi50_audit.md#L508)

For the modeled address map (y+c·x) mod n, collisions occur precisely at equal residues modulo n/gcd(c,n). Any n consecutive tiles reach n/gcd(c,n) channels, so at least one services gcd(c,n) tiles. Stride 7 reaches all 16 or 32 once each. Stride 2 reaches half twice each. The audit records a 183 µs gain for the stride-7 screen swizzle and a 3.55→7.16 ms/layer regression for the separate TokenMajor TP1 `kv_outer` schedule with bit-9 (512 B) half-channel starvation. The congruence models a channel selector. Timings depend on the hardware address map and kernel. [Collision criterion](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L143) · [Image size](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L154) · [Bijection iff coprime](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L170) · [Serialization](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L193) · [Concrete strides](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L212) · [Screen swizzle](qfn_empirical_trained_qfn_mi50_audit.md#L298)

## Where compression changes residency

| K + V, per token and owner | Bytes | FP16 ratio | MI50 8 MiB slots | 3090 6 MiB slots | XTX 96 MiB slots |
|---|---:|---:|---:|---:|---:|
| FP16 + FP16 | 512 + 512 = 1,024 | 1.000× | 8,192 | 6,144 | 98,304 |
| FP16 + INT8 | 512 + 264 = 776 | 1.320× | 10,810 | 8,107 | 129,720 |
| RoPE-64 FP16 / NoPE-192 INT8 + INT8 | 328 + 264 = 592 | 1.730× | 14,169 | 10,627 | 170,039 |
| AQ8 + INT8 | 260 + 264 = 524 | 1.954× | 16,008 | 12,006 | 192,105 |
| INT8 + H64 INT4 | 264 + 136 = 400 | 2.560× | 20,971 | 15,728 | 251,658 |

These are packed-payload upper limits. Reserve space separately for the shared AQ8 first-key anchor (1,024 B/owner), competing data, alignment and transaction effects. Llaminar exposes AQ8 **key-only** through `bank.anchor`, Q8_1 at 288 B and TQ4/TQ8 at 136/264 B. The split proposal charges 128 rotary bytes, 192 INT8 bytes and 8 metadata/padding bytes. XTX's 96 MiB models Infinity Cache. Its L2 is 6 MiB. [Layouts](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L220) · [Ratios](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L226) · [Exact floors](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L231) · [Native contracts](qfn_empirical_trained_qfn_mi50_audit.md#L324) · [Anchor accounting](qfn_kv_cache_moonshots.md#L46) · [AMD cache specifications](https://rocm.docs.amd.com/en/docs-6.3.3/reference/gpu-arch-specs.html)

For α = 1024/b, the compressed slot count is ⌊α·C/1024⌋. The cliff interval is **C < 1024u ≤ αC**. Each fetch saves a fraction 1−1/α of its bytes. On a cold cyclic scan followed by r further scans across that cliff, the HBM byte ratio is exactly α(1+r). If FP16 already fits, the ratio stays α. An 88.5% hardware hit rate alone cannot establish whole-window residency. [Amplified capacity](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L237) · [Cliff interval](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L247) · [Repeated-scan ratio](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L265) · [Resident obstruction](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L282)

The sweep covers 16,384–262,144 tokens, B=1…8 and all five widths. W is 240 on MI50 (60 CUs × 4 CTAs), 164/328 on 3090 (82 SMs × 2/4), and 240 as a comparison on XTX. It divides W across requests, saturates each prefix union after the last measured 32-row point, and either holds that union fixed or grows its excess over one row by √(N/N₀) above N₀ = 16K or 64K. In the L3 64K-plateau scenario, a single request fits MI50 FP16 through 65,536 and crosses into the AQ8-only interval at 131,072 and 262,144. Two requests already cross at 16K. The fixed and faster-growth scenarios give different answers. The formal counterexamples and the measured L23/L43 unions explain why context length and batch size alone cannot select a format. [Context obstruction](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L346) · [Experiment](../qfn_long_context_l2_aq8_experiments.py)

## Split-band accuracy and opt-in gate

Copying the 64 rotary words and applying the same rotary arithmetic gives zero rotary distortion. For split K, the scaled logit error is at most γ = ‖q_NoPE‖₂·‖e_NoPE‖₂/16. Equality is possible for parallel vectors. AQ8 uses the full query norm and full anchor-residual reconstruction error. With fixed selected IDs, a uniform logit cap γ, row value diameter D and maximum value reconstruction error ε, the output L2 error is at most D·tanh(γ/2)+ε. [Rotary identity](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L298) · [Split logit](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L302) · [Anchor-residual logit](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L310) · [Selected-row output](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L319)

The next table pairs **measured** owner-0 Q/K NoPE energy shares with **synthetic** errors. Each seeded 2,048-token row uses the layer's mean Q/K/V norms and measured lag-one post-RoPE K and V cosines. The split and V grids use groups of 64 with FP16 scales. The AQ8 surrogate uses a first-key anchor and one FP32 residual scale. Each cell reports observed error / certified upper bound for that generated row, with D bounded by twice its maximum value norm. Aggregate energy fractions do not bound an individual query. The script also reports the exported 4K/16K selected mass and effective support, and the sampled value norm and coordinate-range bounds. [Calibration data](../data/qfn_empirical_activation_profile.json)

| Layer | NoPE energy Q / K | Split max logit | AQ8 max logit | Split output L2 | AQ8 output L2 |
|---|---:|---:|---:|---:|---:|
| L3 | 63.98% / 68.61% | .02877 / .13210 | .06143 / .37654 | .00565 / 1.05619 | .00730 / 2.87551 |
| L23 | 71.67% / 77.98% | .03279 / .18413 | .07294 / .45690 | .00741 / 1.62626 | .01225 / 3.88346 |
| L43 | 74.47% / 84.99% | .04487 / .19017 | .07543 / .51768 | .00622 / 1.38134 | .01067 / 3.59823 |

FP16 remains the bit-exact default. With a fixed anchor, a codebook smaller than the number of distinguishable inputs loses a FP32 observation on some input. In a one-token row, INT8 V with unit scale reconstructs ¼ as zero, changing the output word from `0x3e800000` to `0x00000000`. Exactly representable values can survive. Each hybrid therefore needs explicit opt-in and held-out dual-owner evaluation against PyTorch/HF next-token KLD. The synthetic attention-row KL and the real-arithmetic error certificates cannot clear that gate. [Bit-identity obstruction](../MLResearch/QFNLongContextL2SchedulingAndAQ8.lean#L334) · [Audit gate](qfn_empirical_trained_qfn_mi50_audit.md#L324)

Run from the repository root.

```sh
lake env lean --trust=0 -DwarningAsError=true MLResearch/QFNLongContextL2SchedulingAndAQ8.lean
python3 -B -Werror qfn_long_context_l2_aq8_experiments.py
```
