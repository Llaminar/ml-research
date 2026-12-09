# Track 58 · Exact dynamic refinement and two-level cache scheduling

On three calibrated 16K-token rows, updating the cutoff and stopping a four-head refinement early saved **669–814 FP32 head dots per row**. Every selected FP32 score word and pool ID matched exhaustive scoring. At 131,072 tokens, Q8 keys occupy **4.25 MiB** and FP32 keys occupy **16 MiB**. The two arrays therefore cross the audited cache budgets at different contexts. The long-context experiment verifies selection and stripe capacity through 1,048,576 tokens. [CPU experiment](../qfn_indexer_dynamic_refine_experiments.py) · [Trained activation profile](../data/qfn_empirical_activation_profile.json)

## Production baseline

Phase 2A per-pool INT8 screening shipped on both backends. At 64K and M = 512, MI50 commit `62d1bc9f8` took **1,000.69 µs** per layer, **1.84×** the FP32 baseline speed. The 32-row, three-pass active-row schedule reached **0.93×** and the three-kernel cooperative variants **0.43–0.77×**. MI50 profiling attributed **55–63%** of indexer time to FP32 refinement (3.75–6.25 ms) and **6–9%** to the first histogram pass (0.60 ms). At 64K the 9-bit telemetry classified 5.90% of row/pool incidences as ambiguous, with 493,389 refinement hits. [Audit §7.1–7.3](qfn_empirical_trained_qfn_mi50_audit.md#L245) · [Refinement breakdown, §7.9](qfn_empirical_trained_qfn_mi50_audit.md#L509)

RTX 3090 first shipped active-row sparse refinement at `3cea803b4`. Commit `44c339871` retired that path with Tensor Core IMMA screening and single-CTA, 2,048-bin dual-cutoff refinement. The isolated 64K indexer gained **2.04–2.64×** over FP32. The combined CUDA release, including sparse attention changes, saved **312.43 / 557.33 ms** on the 17,489 / 33,291-token prompts. Those are hardware measurements of the shipped kernels. The Track 58 results below count work on a CPU replay. [Audit §7.10](qfn_empirical_trained_qfn_mi50_audit.md#L529)

## Exact selection

For a nonempty row and legal K, the Kth score is the unique threshold reached by at least K IDs and exceeded by fewer than K. Initialize the live state with one certified lower bound per visible pool. Refining a pool replaces its lower bound with its native score. The Kth lower bound can only rise. If a remaining upper bound falls strictly below it, K distinct pools already outrank that ID. At equality the native lower-ID tie rule still applies. [Kth-cut existence and uniqueness](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L43) · [Live-cutoff monotonicity](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L66) · [Definite exclusion](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L77)

Visit ambiguous pools by descending upper bound, or by descending **upper bucket edge**. The first failed strict test certifies the entire remaining suffix. Deleting that suffix preserves the exact winner set even when the remaining ranks are recomputed. Equal highs or ascending highs yield **zero dynamic skips** among initially ambiguous pools if only earlier visits have supplied new scores. Sorting buys no reduction in that case. [Suffix deletion and ID equality](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L117) · [Order obstruction](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L133)

Use a common window of width W with B = 2ᵇ cells and Δ = W/B. The lower histogram counts left edges and the upper histogram counts right edges. The replay chooses an origin strictly below all endpoints and an upper edge strictly above them, so both arrays need exactly B counters. A monotone edge map commutes with the Kth cutoff, including ties. Drop only for rounded hi < rounded tL and admit directly only for rounded lo > rounded tH. [Outward rounding](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L153) · [Kth histogram edges](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L178) · [Both membership decisions](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L184)

The excess cutoff width is less than 2Δ. Moving from 9 to 11 bits quarters this bound at a cost of **4 → 8 → 16 KiB** of dual UInt32 histograms. Counts of ambiguous pools depend on the score distribution. With unit cells, an exact loser at 0.75 and winner at 1.25 round toward the same comparison edge, 1. A strict test retains the loser for refinement. [Cutoff width](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L197) · [Bin range and memory](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L204) · [Boundary witness](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L217)

## Key residuals and four-head refinement

Put a = sₖ/2. The box radius √128 a is attained exactly when every coordinate has magnitude a. Uniform marginals on [−a,a] give E‖eₖ‖² = 128a²/3, even for dependent coordinates. Thus √3 is the box-to-RMS ratio. A corner violates any rule that uses the RMS as a per-key cap. At key publication, compute the residual against the original key and round its norm **upward** in the existing field. Intersect it with the box bound. If Q is quantized too, the dot certificate also charges the query residual norm times the reconstructed-key norm. The tested record uses 128 code bytes, four scale bytes, two radius bytes and two padding bytes. Additional storage is **zero**. Arbitrary exact square roots require an enclosure for finite storage, and identical Q8 codes can arise from different residuals. [Corner characterization](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L222) · [Uniform second moment](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L239) · [Dot bound and record layout](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L271) · [Repository record specification](qfn_qsa_llaminar_implementation_plan.md#L629)

After m = 1, 2 or 3 native FP32 heads, add the exact positive parts of the evaluated heads to certified Q8 upper bounds for the remaining positive parts. Multiply by the nonnegative FP32 scale and add an **absolute** margin at least γ₁₄ times a certified scaled mass, where γ₁₄ = 14u/(1−14u) and u = 2⁻²⁴. The proof covers rounded head accumulation and final scaling in the normal relative-error regime. Suffix caps must already enclose each native head. A strict comparison with the live cutoff certifies the skip. A broadcast of the reduced predicate is unanimous within the 16-lane pool. Different pools in one wave may still disagree. [Rounded hybrid certificate](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L307) · [Lane consensus](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L351)

When every head reaches its cap and the initial upper score reaches the cutoff, every prefix can require continuation. One registered FP32 key already costs one 512-byte payload. With load time L, dot time D and check cost C on the compute path, the model compares max(L, mD+C) with max(L, 4D). A strict gain requires **both** L < 4D and C < (4−m)D. Early exit can save VALU instructions while leaving time at the HBM floor. [Tight-head obstruction](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L345) · [Exact roofline crossover](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L357)

## Query and key residency

The query gate is Bq × row dimension × 4 ≤ usable cache bytes. A 128-component head occupies **16 KiB across 32 rows**. Four such heads give row dimension 512 and a **64 KiB** tile. That exceeds MI50's 16 KiB vector cache and the XTX's 32 KiB L0 vector cache, and fits the audited 128 KiB 3090 budget. A tile retained across repeated scans needs one query fill. A three-pass schedule also transfers **2 Bq I × 4** score bytes plus H scattered four-byte read/modify/writes. At 32 rows and 16,384 pools the round trip is **4 MiB per tile**. Eight such tiles account for 32 MiB (33.55 MB) before updates. Each RMW moves eight logical payload bytes, with physical transaction costs determined by locality. [Query residency and reuse](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L374) · [Score materialization](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L387)

In the audit's MI50 run the pooled keys were approximately 96% L2-hot across row CTAs. The fused schedule avoided score materialization and the separate select. In the additive time model, fusion wins exactly when the sparse schedule's compute and hot-key savings are smaller than its query reload penalty plus materialization, scatter and select costs. Identical cache capacities admit a tie or a reversal if sparse compute savings are large enough. Cache size alone cannot certify elapsed time or a hit rate. [Two-level schedule inequality](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L395) · [Measured schedule comparison](qfn_empirical_trained_qfn_mi50_audit.md#L287)

| Key budget | Last Q8 pool count (136 B) | Last FP32 pool count (512 B) | Last joint pool count (648 B) |
|---|---:|---:|---:|
| MI50, audit §7.6C, 8 MiB | 61,680 | 16,384 | 12,945 |
| RTX 3090, 6 MiB | 46,260 | 12,288 | 9,709 |
| RX 7900 XTX, 6 MiB L2 | 46,260 | 12,288 | 9,709 |
| RX 7900 XTX, 96 MiB Infinity Cache | 740,171 | 196,608 | 155,344 |

Each capacity is ⌊usable bytes / record bytes⌋. The MI50 row uses the **8 MiB reported for the audited device** in §7.6C. AMD's architecture table lists 4 MiB for MI50 (32 GB). The same table distinguishes XTX's 6 MiB L2 from its 96 MiB Infinity Cache. Which physical capacity applies to a particular MI50 requires device-level confirmation. [Capacity equivalence](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L408) · [Exact integer capacities](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L412) · [Audit §7.6C](qfn_empirical_trained_qfn_mi50_audit.md#L425) · [AMD architecture specifications](https://rocm.docs.amd.com/en/docs-6.3.2/reference/gpu-arch-specs.html)

| Tokens | Pools | Q8 MiB | FP32 MiB |
|---:|---:|---:|---:|
| 16,384 | 4,096 | 0.53125 | 2 |
| 65,536 | 16,384 | 2.125 | 8 |
| 131,072 | 32,768 | 4.25 | 16 |
| 262,144 | 65,536 | 8.5 | 32 |
| 1,048,576 | 262,144 | 34 | 128 |

FP32 exactly fills the 8 MiB budget at 65,536 tokens and the 6 MiB budget at 49,152 tokens. Q8 fits both budgets at 131,072 tokens and exceeds both at 262,144. Reserve space for other live data before sizing a stripe. For co-resident Q8 and FP32 keys, choose width w ≤ ⌊available bytes / 648⌋. The quotient and remainder partition all IDs into exactly ⌈I/w⌉ contiguous stripes. This guarantees a capacity fit. Physical pinning requires a placement or reuse guarantee covering associativity, competing traffic and the order of CTA execution. [Context cliffs](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L419) · [Stripe coverage, ownership and fit](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L429)

Rank each disjoint stripe by descending native score then ascending **global** ID. The bounded merge is associative on sorted summaries. A streaming fold retains up to K entries and produces the same ordered result as a full sort. With FP32 score and UInt32 ID, the stream consumes exactly 8 Σⱼ min(K, nⱼ) summary bytes per row, at most 8SK. Writing and then reading external summaries doubles that transfer. [Merge associativity](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L452) · [Ordered streaming equality](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L458) · [Exact merge bytes](../MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean#L469)

## Reproducible CPU measurements

The fixture interpolates each layer's 16K score CDF, matches key and query norm statistics, and uses exactly Q8-representable queries to isolate key residual error. The profile's measured INT8 ambiguous fractions are **7.96%, 13.28%, 13.11%** for L3/L23/L43. Their mean band half-widths are **0.18506, 0.26162, 0.26857**. The generated rows each contain 4,096 distinct pool IDs and select K = 512. The table gives synthetic counts. The static and online dot totals use the same tightened 11-bit bands and both include scoring definite winners for ordered output. [Calibration and reference implementation](../qfn_indexer_dynamic_refine_experiments.py)

| Layer | Ambiguous, box / stored radius at 512 bins | At 1,024 bins | At 2,048 bins | Dynamic suffix skipped | Exits after 1 / 2 / 3 heads | Native dots, static → online |
|---|---:|---:|---:|---:|---:|---:|
| L3 | 660 / 433 | 650 / 414 | 642 / 404 | 130 | 45 / 33 / 30 | 3,180 → 2,429 |
| L23 | 734 / 494 | 678 / 456 | 665 / 438 | 149 | 39 / 38 / 25 | 3,248 → 2,434 |
| L43 | 657 / 411 | 641 / 399 | 628 / 386 | 125 | 33 / 20 / 30 | 3,076 → 2,407 |

The sampled box-to-residual RMS ratios were **1.7329 / 1.7333 / 1.7331**. The long-context test repeats a calibrated row with distinct global IDs to put ties across stripe boundaries. At 262,144 tokens, the 8 / 6 MiB joint budgets needed **6 / 7 stripes** and **24,576 / 28,672** input summary bytes per row. At 1,048,576 tokens they needed **21 / 28 stripes** and **86,016 / 110,600** bytes. Forward and reverse merges matched the exhaustive FP32 score/ID byte stream in every case. GPU latency for these refinements and long-context cache hit rates remain unmeasured.

```sh
lake env lean --trust=0 -DwarningAsError=true MLResearch/QFNIndexerDynamicRefineAndL2Cache.lean
python3 -B -Werror qfn_indexer_dynamic_refine_experiments.py
```
