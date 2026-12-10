# Track 74 · Step-`n−1` threshold-seeded single-pass decode

Scoring any 512 distinct valid pools exactly gives a certified threshold for the current row. A cooperative kernel can use that threshold on the first Q8 visit to each remaining pool, compute the native score only for passes, and return the same 512 ordered IDs and binary32 words as exhaustive selection. On a successful layer this removes the dense score array, the histogram and three launches. **Seed quality determines the amount of work.** In the 64K simulation a fixed previous-512 seed passed 15,803–15,872 records. A fixed previous-1,024 seed passed 38–54 under the same score distribution and an explicit model of rank turnover. GPU timings below belong to the shipped indexer. [Merge theorem](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L129) · [Deterministic experiment](../qfn_decode_seeded_single_pass_indexer_experiments.py)

## Measured reference points

All six 64K results below passed the audit's bitwise comparisons. MI50 used HIP graph capture at `62d1bc9f8`. RTX 3090 used CUDA graph capture and the `3cea803b4` path. The 12-layer column multiplies the per-layer timing by 12. [Dual-GPU audit §7.1](qfn_empirical_trained_qfn_mi50_audit.md#L245)

| GPU | M | FP32 µs/L | Shipped µs/L | Shipped ms/12L | FP32 / shipped |
|---|---:|---:|---:|---:|---:|
| MI50 | 1 | 118.56 | 85.57 | 1.03 | 1.39× |
| MI50 | 8 | 199.21 | 130.81 | 1.57 | 1.52× |
| MI50 | 16 | 202.08 | 162.90 | 1.95 | 1.24× |
| RTX 3090 | 1 | 71.7 | 37.1 | 0.45 | 1.93× |
| RTX 3090 | 8 | 125.6 | 54.7 | 0.66 | 2.30× |
| RTX 3090 | 16 | 128.1 | 71.1 | 0.85 | 1.80× |

At 32K the MI50 took **67.86 / 111.19 / 135.08 µs/L** for M = 1 / 8 / 16. At 64K the RTX M=1 indexer alone took 2.71× the 13.7 µs sparse FA2 stage. A 64K history has 16,384 four-token pools. Its Q8 bank occupies exactly 2,228,224 B = 2.125 MiB ≈ 2.23 MB. Streaming those bytes at a common reference bandwidth of 800 GB/s costs 2.78528 µs. Measured M=1 latency divided by that floor is **30.72× on MI50 and 13.32× on RTX**. M=16 takes respectively 1.90× and 1.92× M=1. Shared bank reads and fixed launch costs are consistent with this scaling. These timings cannot isolate how much time the launches, score traffic, arithmetic or synchronization each consume. [Baseline arithmetic](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L279) · [Audit §7.1](qfn_empirical_trained_qfn_mi50_audit.md#L254)

The 16K activation dump has 4,096 pools. Overlap is the intersection size divided by 512. J is the recorded mean pairwise Jaccard index. Averaging the two statistics independently matters. The profile records lags 1, 2 and 4 in the requested range. Lag 3 has no observation. [Activation profile](../data/qfn_empirical_activation_profile.json) · [Profile assertions](../qfn_decode_seeded_single_pass_indexer_experiments.py#L50)

| Layer | Lag 1 overlap / J | Lag 2 overlap / J | Lag 4 overlap / J | p50 | s₅₁₂ | s₅₁₃ | p90 | s₁ |
|---|---|---|---|---:|---:|---:|---:|---:|
| L3 | 70.54% / .5513 | 62.04% / .4585 | 55.03% / .3910 | 3.7135 | 5.6127 | 5.6121 | 5.8987 | 11.0843 |
| L23 | 63.39% / .4830 | 59.84% / .4425 | 53.28% / .3755 | 4.4421 | 6.4415 | 6.4415 | 6.6832 | 13.8452 |
| L43 | 57.96% / .4335 | 54.28% / .3913 | 48.97% / .3388 | 3.5686 | 5.7029 | 5.7026 | 5.9434 | 12.2709 |

| Layer | FP32 Q × K8 mean halfwidth | DefOut | DefIn | Ambig | Measured lower / upper cutoff |
|---|---:|---:|---:|---:|---:|
| L3 | .18506 | 82.76% | 9.28% | 7.96% | 5.4286 / 5.8097 |
| L23 | .26162 | 79.52% | 7.20% | 13.28% | 6.1209 / 6.7467 |
| L43 | .26857 | 79.59% | 7.30% | 13.11% | 5.3992 / 6.0065 |

The score gap at rank 512 is smaller than the mean band halfwidth on every audited layer. L23 even reports identical scores to four decimal places. Production selection therefore needs the native score word and global ID at the boundary. A rounded CDF entry alone cannot establish a native tie. [Activation profile](../data/qfn_empirical_activation_profile.json)

## Selection and the four proof pillars

**A · Seed certificate and merge.** Let each valid ID contribute exactly one native pair to the finite universe. Lean sorts by increasing `(−scoreCode, globalID)`. For finite binary32 values the code interprets the sign and magnitude, so both zeros compare equally. Keep the original score word as payload. The inclusive prefix ending at a K-th pair has exactly K members. Sorting any seed of size at least K produces such a pair. Embedding these K witnesses into the full universe proves the global K-th pair ranks at least as well as the seed pair, hence its numeric score is at least the seed score. [Canonical precedence](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L83) · [Sorted cutoff existence](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L88) · [Seed lower bound](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L107)

Score seeds in the current row. For any remaining pool, a certified `hi < t_seed`, or `hi == t_seed && id_seed < p`, places even its optimistic pair behind K witnesses. Equal-score smaller IDs must pass. A worker may raise its pair threshold whenever K distinct valid pools witness the published pair. Different visits may see different witnessed cutoffs. The merge retains the entire exhaustive winning prefix, including better IDs on the boundary. Selecting again and looking up the stored words by ID preserves both ranked output and chronological order. [Tie-safe pruning](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L112) · [Witnessed raise](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L120) · [Exact merge](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L129) · [Word and ID-list equality](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L156)

**B · What overlap buys.** Let o count global winners in the seed and d = K − o. The one-based global rank of the seed K-th pair is exactly K + d + e, where e counts nonseed nonwinners preceding or equal to that cutoff. Exactly K seeds precede or equal it. Every missed global winner does too. With exactly K seeds and d > 0, place o retained seeds first and d dropped seeds last. The bottom block starts at **zero-based index I − d**, its first one-based rank is I − d + 1, and the **seed cutoff has one-based rank I**. For example, at I = 4,096 and o = 511 the seed cutoff can be rank 4,096. At full overlap it is rank 512. The expression I − (K − o) describes the block start and would give an incorrect worst-case cutoff. [Exact rank identity](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L168) · [General bottom-block construction](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L185)

For K + r seeds the cutoff reaches the true rank-R pair **if and only if** the seed contains at least K of the top R. Any seed superset improves or preserves the cutoff and can only shrink the remaining pass set. For a fixed unseeded domain, score-only screening satisfies

```text
passes(t_seed) = passes(s_K) + count(t_seed ≤ hi < s_K).
```

For tie-aware screening replace each scalar by its quality pair (score descending, ID ascending), with the same inclusive weak boundary and exclusive strong boundary. Using scalar inequalities to price a tie-aware pass can miscount equal-score ties. For one row, adding r seeds breaks even on native read bytes when it avoids r refinements and saves bytes above that point. Charging skipped Q8 loads and 8-byte survivor writes gives the alternative break-even condition 376r ≤ 520 × avoided passes. A separate global merge read changes the latter coefficient to 528 for a successful row. [Top-R capture](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L207) · [Seed enlargement](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L214) · [Excess count](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L226) · [Read break-even](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L235) · [Payload break-even](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L239)

**C · Traffic, launches and overflow.** Use S for physical native seed-key loads, L for shared Q8 loads, R₄ and R₁ for native refinement loads, E for pairs emitted, and H for charged histogram bytes. In this ledger one dense score write and one read per row cost 8MI bytes. The four-pass and one-pass payloads through survivor emission are exactly

```text
B₄ = 136I + 8MI + H + 512R₄
B₁ = 512S + 136L + 512R₁ + 8E.
```

A rejected nonseed causes zero bytes of per-pool writeback. A global compact buffer also needs an 8E-byte merge read on success. Shared-memory retention removes that external read and can also remove the external emit write. With a common seed of size S, the pool-major implementation loads L = I − S Q8 records once for the batch. With row-specific seeds, L counts the union of the unseeded domains. The per-row charge is total bytes divided by M. A full sweep's 136I/M Q8 term ranges from 136 B/pool/row at M=1 to 8.5 B at M=16. The seed loads can also be shared when the IDs agree. Per-row FP32 arithmetic and compaction still grow with M. [Balance identity](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L252) · [Scratch elimination](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L259) · [MTP amortization](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L269)

The fast path uses one cooperative launch per layer for seed, stream and merge. Four launches become one, or **48 become 12** over 12 layers. A row with E ≤ capacity merges exactly. A larger row invalidates its buffer and uses an exact first pass for the native K-th pair and a second pass to collect and order its inclusive prefix. An attempted launch followed by two replay launches costs three for the affected layer if the replay is launched separately and failed rows are batched. Charge the attempted work and replay. [Launch budget](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L266) · [Exact replay](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L284) · [Fail-closed theorem](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L288)

**D · Obstructions and binary32.** A row can move every true winner outside the seed. Give the K old winners score 0 and every other pool positive score. The exact seed threshold is zero, overlap is zero when there are at least K replacements, and even perfect upper bounds pass **100% of the unseeded pools** at that fixed threshold. The 4,096-pool fixture passes all 3,584. At capacity 512, dropping a late score of 2 would lose the best pool. Replaying returns it. At capacity 3,584 the same row succeeds directly. An arbitrary Q8 center can fail much earlier. For K=1, a seed with native score 1 and center 3 falsely prunes a native winner with exact upper bound 2. Lower-score certificates can witness screening, while returned score words still come from the native scorer. [All-pass witness](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L323) · [Zero overlap and overflow](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L342) · [Truncation](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L371) · [Center obstruction](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L378) · [Certified lower bounds](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L384)

For signed zero, normalize only the comparison key and return the winning ID's original score word. At word `0x40e74af7` the ULP is 2⁻²¹. Lean places two values 0.9043 ULP apart strictly inside its rounding cell. Python also constructs two native reductions that lose their opposite perturbations before the final scale. With 511 higher scores, ID 24,896 wins the boundary over seed ID 30,858. The historical observation involved those same IDs, while the verification suite uses constructed operands. [Signed-zero merge](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L397) · [Sub-ULP merge](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L405) · [Historical reproduction context](qfn_qsa_llaminar_implementation_plan.md#L848)

## Simulation results

The program loads the JSON directly and checks every reported 16K CDF field, the screening percentages, mean halfwidth, lower/upper thresholds, and all three statistics for each available lag through four. For each layer it builds a single 128-coordinate native key bank and a symmetric Q8 bank. Each row uses four identical one-coordinate query heads, FP32 head reduction and the QFN scale. Padding coordinates orthogonal to these queries calibrate the residual norm. The outward binary32 residual bounds the dequantized coordinate error. The suite checks every row/pool interval against its independently evaluated native score. The specialized heads allow a direct test of shared record loads and word parity. General production reduction trees require separate device validation. [Bank construction](../qfn_decode_seeded_single_pass_indexer_experiments.py#L117)

A piecewise-linear descending curve anchors the measured quantiles and near-cut ranks. The larger bank extends the curve in quantile space while K stays fixed. Each successive ranking retains the rounded measured lag-1 overlap. Three quarters of new winners come from the old ranks 513–1,024 and the rest from the tail. The **three-quarters assumption** determines how well the larger seed performs. The audit supplies neither that fraction nor 64K activation CDFs. All M rows receive the same prior committed seed, and each row has its own native threshold. [Rank generator](../qfn_decode_seeded_single_pass_indexer_experiments.py#L86)

One-step M=1 results below use one-based cutoff ranks. “Oracle” counts upper-bound passes at the true global K-th pair among the **same** unseeded pools. “Live” raises the cut after each exact pass using a heap of distinct witnesses. R₄ includes scoring guaranteed-in IDs because the output contract includes native words.

| I | Layer | Overlap / 512 | R₄ | 512 seed rank | 512 passes / oracle / live | 1,024 seed rank | 1,024 passes / oracle / live |
|---:|---|---:|---:|---:|---|---:|---|
| 4,096 | L3 | 361 | 847 | 3,986 | 3,514 / 266 / 461 | 550 | 38 / 38 / 38 |
| 4,096 | L23 | 325 | 950 | 3,875 | 3,430 / 332 / 563 | 559 | 47 / 47 / 47 |
| 4,096 | L43 | 297 | 924 | 4,072 | 3,584 / 341 / 569 | 566 | 54 / 54 / 54 |
| 16,384 | L3 | 361 | 769 | 16,184 | 15,803 / 243 / 475 | 550 | 38 / 38 / 38 |
| 16,384 | L23 | 325 | 916 | 16,104 | 15,831 / 328 / 619 | 559 | 47 / 47 / 47 |
| 16,384 | L43 | 297 | 943 | 16,349 | 15,872 / 353 / 705 | 566 | 54 / 54 / 54 |

At 64K L3 the 512-seed fixed cut caused 15,560 excess refinements (15,803 − 243). Live raising cut the total to 475. Expanding the seed then saved 437 live refinements (475 − 38) at the price of 512 extra seed reads. FP32 reads actually increased by 75 keys, even though the pass count fell. This illustrates why the refinement counter and the total byte ledger answer different questions.

For the pool-major MTP run below, the seed contains the previous 1,024 IDs, thresholds can rise, and each row has capacity 1,024. The Q8 column counts physical record fetches in the simulator for each of M=1, 8 and 16. All rows fit in these runs. The suite also exercises both seed sizes at all three widths, exact 1,024-ID refresh, equality at capacity, and mixed success and overflow within one batch. Every successful or replayed selection has **zero differing IDs and zero differing native score words** against exhaustive FP32. [Four-pass reference](../qfn_decode_seeded_single_pass_indexer_experiments.py#L193) · [Single-pass implementation](../qfn_decode_seeded_single_pass_indexer_experiments.py#L242) · [Adversarial cases](../qfn_decode_seeded_single_pass_indexer_experiments.py#L305)

| I | Layer | Shared Q8 loads per batch | Total streamed native scores, M=1 / 8 / 16 | Largest row at M=16 |
|---:|---|---:|---|---:|
| 4,096 | L3 | 3,072 | 38 / 1,013 / 3,216 | 336 |
| 4,096 | L23 | 3,072 | 47 / 1,225 / 3,973 | 421 |
| 4,096 | L43 | 3,072 | 54 / 1,358 / 4,388 | 453 |
| 16,384 | L3 | 15,360 | 38 / 999 / 3,166 | 336 |
| 16,384 | L23 | 15,360 | 47 / 1,202 / 4,071 | 431 |
| 16,384 | L43 | 15,360 | 54 / 1,416 / 4,864 | 544 |

## Byte and launch budgets

The following reproducible scenario fixes 1,024 common seed loads, 512 streamed refinements and emits per row, and 1,024 four-pass native key reads per row. It makes costs comparable at horizons without measured activation rows. For the MI-style ledger H is one write and one read of two 1,024-bin arrays of four-byte counters per row. The RTX-style scenario with 2,048 bins adds 16,384M bytes to the baseline column. These are declared logical transfers. The layouts, histogram accumulation, cache hits, cache-line amplification and physical HBM counters of a GPU will affect observed traffic. Totals exclude common final output, query reads, seed metadata, barriers and atomics. The last column includes one global merge-buffer read of 4,096M bytes. [Executable pricing](../qfn_decode_seeded_single_pass_indexer_experiments.py#L458)

| Context | Pools | Full Q8 B | Eliminated score B at M=1 | Four-pass B, MI-style M=1 / 8 / 16 | One-pass B including merge read, M=1 / 8 / 16 |
|---|---:|---:|---:|---|---|
| 16K | 4,096 | 557,056 | 32,768 | 1,130,496 / 5,144,576 / 9,732,096 | 1,212,416 / 3,104,768 / 5,267,456 |
| 32K | 8,192 | 1,114,112 | 65,536 | 1,720,320 / 5,963,776 / 10,813,440 | 1,769,472 / 3,661,824 / 5,824,512 |
| 64K | 16,384 | 2,228,224 | 131,072 | 2,899,968 / 7,602,176 / 12,976,128 | 2,883,584 / 4,775,936 / 6,938,624 |
| 131K | 32,768 | 4,456,448 | 262,144 | 5,259,264 / 10,878,976 / 17,301,504 | 5,111,808 / 7,004,160 / 9,166,848 |
| 262K | 65,536 | 8,912,896 | 524,288 | 9,977,856 / 17,432,576 / 25,952,256 | 9,568,256 / 11,460,608 / 13,623,296 |

Multiply the eliminated score column by M for the full layer. Launches are 4 versus 1 per successful layer at every horizon and width. At M=1 the modeled total grows at 16K and 32K despite eliminating the dense array. At 64K the modeled one-pass totals including merge reads correspond to **3.604 / 5.970 / 8.673 µs** at 800 GB/s, compared with measured MI50 **85.57 / 130.81 / 162.90 µs** and RTX **37.1 / 54.7 / 71.1 µs** on the shipped path. The floors price bytes only. A 512-key seed reads 256 KiB with a 0.32768 µs floor. A 1,024-key seed reads 512 KiB with a 0.65536 µs floor. Scattered reads, native scoring and selection all require additional work.

## Integration contract for Llaminar/llaminar

1. **Dispatch and state.** Gate the proposed ROCm path at `ROCmQwenSparseScreening.cuh` and its HIP launcher, and the CUDA path at `CUDAQwenSparseAttention.cu`. Select a decode specialization for M=1, 8 or 16 before graph capture. Allocate a ring of 1,024 global 32-bit pool IDs per layer per sequence (4 KiB/L, 48 KiB/12L) plus length, generation and commit metadata. Validate the sequence, layer, accepted step, pool generation and row-specific causal mask. Deduplicate and discard stale IDs. If fewer than K valid pools remain in the seed, fill from distinct eligible recent IDs or use exact selection. If the entire eligible history is shorter than K, return all valid pools in contract order. Only accepted speculative state advances the ring. [Existing decode dispatch and launch context](qfn_qsa_llaminar_implementation_plan.md#L155)
2. **Acquire an exact seed cutoff in the launch.** Read the 128-float native keys for the chosen IDs, evaluate the target's shipped head reduction and scaling order for each row, and retain its K best native pairs. Use `prev_top512`, a pre-existing `prev_top1024`, or previous winners plus deduplicated recent IDs. A successful K=512 output alone does not supply an exact previous top 1,024 for the next step. To promise that stronger state, maintain the rank-1,024 frontier with sufficient seeds and capacity, then return its first 512 and charge the additional work. Alternatively retain a heuristic 1,024-ID ring and rescore it each step. Exactness requires only valid distinct seed IDs. The previous-1,024 experiment starts with a known exact list and verifies the stronger refresh separately.
3. **Screen and refine pool-major.** Stage a 136-byte `QwenSparsePoolQ8Record` once for each pool needed by at least one row. Use the shipped outward-rounded `residual_l2_hi` and native arithmetic guards. Load an exact key for a passing row, score inline, preserve the native payload word and compact the pair. Reject in registers. Per-row membership masks handle different causal ends and seed sets. Generate any membership mask without reintroducing a score-sized write per visit, for example by scanning a sorted seed-ID list within each pool shard. With optional raises, publish a coherent packed score/ID pair atomically after K distinct witnesses are known. A stale valid cutoff only costs work. A torn pair or an unqualified local maximum can lose a winner. For nonfinite inputs or an unavailable certificate, route to the existing exact policy. [Record and bound provenance, §8.1](qfn_empirical_trained_qfn_mi50_audit.md#L623)
4. **Bound reservations and synchronize.** Use per-row warp/wave aggregated reservations, sufficiently wide counters, and a sticky overflow bit. Compare the full reservation against `C_buf` before writing, and guard individual lanes. Never wrap a count or address. `C_buf=1,024` is 8 KiB/row, or 128 KiB for M=16. Keep the exact K seed winners per row separately. Use a persistent cooperative grid limited to device-resident blocks for the actual register and LDS/shared-memory requirements. Check the device's cooperative launch and graph support. Grid-wide synchronization separates seed publication, streaming completion and final merge. Software spinning across unschedulable blocks can deadlock. Use the exact preselected alternative where a resident cooperative grid is unavailable.
5. **Merge or replay before publication.** Merge only complete rows in the same launch. Emit deterministic score order and the chronological ID view required downstream. Suppress partial output and ring commits for an overflowing row. An ordered graph branch or dispatcher executes exact two-pass replay before attention reads the result. Count fallback launches and bytes separately. Include bank epochs and output ordering in the commit so rejected MTP branches cannot corrupt subsequent seeds. [Exact dispatch semantics](../MLResearch/QFNDecodeSeededSinglePassIndexer.lean#L288)

The hardware acceptance test is a per-row comparison of every ranked ID and native word against the device's own exhaustive path, including changed topics, cold starts, equality at capacity, ties, signed zero and MTP rollback. Record seed cutoff rank, passes, failed rows, actual DRAM bytes, cache hit rates, spills, residency, grid synchronization, and graph-captured latency per layer and per accepted decode step. The audit's M=512 experiments show why those measurements matter. MI50 lost occupancy from 3 to 2 in a bucketed variant that reduced refinement from 927 to 628. RTX showed a small 64K gain for that variant followed by a regression through 262K. The two devices also exhibited different query-cache behavior. These observations concern a different batch regime and do not establish a speedup for Track 74. [Schedule and cache audit §7.2–7.3](qfn_empirical_trained_qfn_mi50_audit.md#L270) · [Refinement and long-context results §8.1](qfn_empirical_trained_qfn_mi50_audit.md#L626)

## Reproduction

Run from the repository root with its pinned Lean toolchain. The module has seven public theorems in each pillar. The stdin lint run checks the declarations in the new source directly.

```sh
export PATH="$HOME/.elan/bin:$PATH"
module=MLResearch/QFNDecodeSeededSinglePassIndexer.lean
grep -c '^theorem ' "$module"
lake env lean --trust=0 -DwarningAsError=true "$module"
{ cat "$module"; printf '\n#lint only docBlame\n#lint only docBlameThm\n'; } |
  lake env lean --trust=0 -DwarningAsError=true --stdin -
python3 -B -Werror qfn_decode_seeded_single_pass_indexer_experiments.py
```
