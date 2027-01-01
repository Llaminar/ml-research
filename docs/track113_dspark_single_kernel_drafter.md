# Track 113 · One-launch DSpark block drafting on H100

**Batch 34 · Design and verification, January 2027**

[Lean proofs](../MLResearch/DSparkSingleKernelOptimality.lean) · [CPU sweep](../dspark_single_kernel_optimality_experiments.py) · [Track 112](mtp_continuous_batching_optimality.md)

**Recommendation.** Make the draft a single persistent, cooperative launch **per participating GPU**. Keep all five KV inputs in each seat. Shorten the final query and FFN lists, group routes across the whole live batch, and transpose the head loop so each weight serves every active bank before eviction. The primary target is `P=8, k=2`. Its expected cold payload is 6.312 GB on one GPU, or 3.162 GB per FP8 TP2 rank. At the specified bandwidth the corresponding expected transfer floors are 1.884 and 0.944 ms, rounded. The supplied one-GPU calibration gives 8.690 ms at eight seats.

This is a conditional optimum for **logical row evaluation, cold range reads and launches**. An H100 timing, spill report, machine-code size and win over vLLM all require an implementation and a device run. No instruction-count or wall-time optimum over unrestricted programs follows. In particular, the best launch count and the best elapsed time can diverge when code size or resource use increases.

## 1. Source audit and scope

I compared the read-only Llaminar checkout at `95cdd3726` with [PR #157 at 406f3488d](https://github.com/Llaminar/llaminar/tree/406f3488db725e876182ba70ebcf2bc30b1e1dbe/src/v2) in a temporary Git repository. [Wave 14D/14E, dc969b1cc](https://github.com/Llaminar/llaminar/commit/dc969b1cc3bf6f9447e1ff9aa6ef71a2afa5461a) reports 994.4 tok/s. This is a reference result for that branch. Wave 14F follows it. The geometry and affine one-card calibration come from the supplied GGUF description and serving run. The CPU sweep uses no model file.

| Source under `src/v2` | Consequence for implementation |
|---|---|
| `models/deepseek4/DeepSeekV4DSparkCUDADraftGraph.cpp`, `buildGreedyGraph` | Keep owner, PMA, ring, device, head and shape checks. The unsplit graph has ingress, three QKV/attention/post triples, head mix and norm, target GEMM and Markov. These are 14 logical entries. Use the supplied 14 launches for the baseline and verify actual kernel records with a trace. At P=1 its GEMM already uses `proposals`. |
| `DeepSeekV4DSparkCUDADraftLayer.cpp`, `preparePre`, `preparePost`, `makeBatchedStages`, `makeCompletion` | A paired stage can record both pre and post kernels. Use inline sums when the communicator has rank-ordered PeerPush and enough channels. Wave 14E has 40 channels, a final inline sum in exit and a separate staged fallback. Do not multiply the one-card launch savings by two to price this graph. |
| `DeepSeekV4DSparkCUDAMarkovStage.cpp` and `kernels/cuda/deepseek4/CUDADSparkGreedyMarkov.cu` | The shared TP head already projects `requests × proposals`. A BF16 W2 may already be encoded for the single-rank L2 path or the TP held path. Preserve the predecessor edge, the confidence pre-norm input, greedy support and proposal stride. |
| `CUDADeepSeekV4DraftPostAttention.inc` | The fast Q8 path uses a cooperative grid, an ordered 16-part K reduction, four-row MXFP4 passes and repeated grid joins. Its admission excludes an inline routed sum. Preserve raw Q8 Out-A arithmetic separately from packed Out-B. |
| `CUDADeepSeekV4PostAttentionGroupedFlow.cuh` and `CUDADeepSeekV4PreAttentionRowsFlow.cuh` at PR head | The grouped table has 240 pairs. The executable planner buckets by count and normally chunks by eight, sometimes four. Retain the Wave 14E `cp.async.ca` activation layout, full-panel Out-B, and per-row arrivals. The CSA-specific optimizations concern the target. DSpark uses `Block`, physical ring order, and no CSA or ring write. |
| `CUDADeepSeekV4DraftExit.cu`, `CUDADeepSeekV4DraftHead.cu` and `.cuh` | Exit is a 256-thread ordered HC update/mixer/RMS. The head encodes INT8 with FP16 K32 scales. The checkout holds up to two eight-row banks. PR #157 holds up to three, requiring a second pass above 24 rows. |
| `kernels/deepseek4/DeepSeekV4DrafterHalfPlanes.h`, `DeepSeekV4SharedFP8Geometry.h` and `models/deepseek4/DeepSeekV4DrafterHalfLoad.cpp` | Exact FP8 packing requires eligible BF16 source matrices. A Q8 file does **not** become an FP8 file by selecting TP2. Existing expert-only halves are restricted for batched requests. A true batched Q8 TP2 cut is a new loader and arithmetic path. |
| `execution/local_execution/orchestrators/DeviceGraphOrchestratorServingBodies.cpp` and `kernels/common/ServingStepRules.h` | The retained binding supplies a proposal **capacity**. `takeResults` reads `sampled[request * most_drafts + j]`. Add a device depth binding before relying on dynamically trimmed execution. |

The proposed arithmetic policies are Q8 dense with BF16 router on one card, exact-source FP8 halves when eligible, and a separate proposed Q8 TP2 variant. A BF16 dense specialization retains its own reference reduction tree. All use MXFP4 routed weights. Enable INT8 copies only for **draft** head and W2, with a separate policy ID and a matching one-seat oracle. A BF16 fallback can keep the original target head and W2. Leave target verification, committed context, controller ownership and sampling policy unchanged.

## 2. What can be removed exactly

Let `N = 5P`, `M = Pk` and `A = 2N + M`. For heterogeneous depth use `M = Σ k_s` over drafting seats. A seat of depth zero bypasses drafting. A step of all zeros needs no draft kernel. The graph proof for common positive k extends seatwise because block attention never reads another seat.

| Work | Layer 0 | Layer 1 | Layer 2 |
|---|---:|---:|---:|
| Input HC read/mix, normalization, KV projection, QAT and RoPE | N | N | N |
| Q-A, query norm, Q-B, head RMS and RoPE | N | N | M |
| QK, sink softmax, PV, inverse rotation, Out-A/B | N | N | M |
| Attention HC write, FFN HC read, router, shared FFN, final HC write | N | N | M |
| Routed slots | 6N | 6N | 6M |
| Exit, head, biased vocabulary winner and confidence | — | — | M |

`Closed` models layer outputs and KV prerequisites as sets of (seat, row) pairs. A requested terminal output requires all B keys for its seat, including noise tokens outside the prefix. Each key requires that row in the preceding layer. Backwards induction gives all keys and every preceding output. `tight_rows` constructs a matching schedule for every positive depth and arbitrary last layer. `missing_key` supplies an indistinguishability witness for the worst case. These are tight counts of required DAG vertices. Storage can be streamed or recomputed. Degenerate weights or additional semantic identities can permit other algorithms.

For a retained position i, the compact expression is `body(i, x[i], j ↦ KV(j,x[j]))`. Only the domain of i changes. The body includes its own attention, projection, router, FFNs, exit and head. Each next token sees the same predecessor and base logits, starting at the same anchor. `prefix_exact` and `trimmed_recurrence` prove equality of every prefix for arbitrary word-level functions, including a state that records all outputs. This requires identical arithmetic, no cross-row side effects and identical addressing. No suffix observation may be part of the contract being preserved.

`work_saving` and `two_of_five` price any positive linear row cost. At k=2 the terminal body saves 60%, while the three-layer body together drops from 15P to 12P rows, saving 20%. The KV row count stays at 15P. A pretrimmed head or Markov stage saves nothing further at the same k. Tiles with padding may save fewer instructions. The minimum count of distinct experts can stay at six even after removing three fifths of the rows.

**Bitwise boundary.** Use `network_invariant` for layer composition, `ordered_fold` for indexed K partials and `batch_invariant` for the batched predecessor recurrence. No associativity of floating-point addition is assumed. Compare finite scores by greater value then smaller global ID. Canonicalize signed zero for the comparison key, reject non-finite values according to the reference and validate masked lanes. `winner_permutation` and `lower_id` justify arbitrary shard arrival order for that maximum. They do not authorize floating-point sum reordering.

For a counterexample to cross-format parity, give two BF16 columns first coordinates 1/4 and 129/512, second coordinate 1 and all others zero. Input the first basis vector. Both first coordinates encode to 32 under the stored scale, making token 0 win the INT8 tie. Token 1 wins the original BF16 comparison. A change of TP partition can also change an FP32 sum. Test `M=1 == M=P` **within each fixed format, partition and topology**, including the same math flags and clamp policy. Refit survival after changing any policy.

## 3. Cold traffic and time

### 3.1 Byte ledger

All sizes below are **payload bytes per rank**. A cold required range has to cross the HBM interface at least once under the fixed uncompressed evaluation model. Count each physical range once, including shared scales. This model excludes transfer granularity, ECC, page tables, cold descriptors, alternate encodings, and unrelated service work. Count any additional reads and writebacks in X. For a warm start subtract the bytes already resident before applying the cover argument. If embedding and output alias in the same physical representation, count their union.

| Term | One GPU | TP2 per rank |
|---|---:|---:|
| Matrix cells per layer, excluding router and HC | 132,120,576 | 69,206,016 |
| Q8 dense incl. small weights | 145,661,400 | 78,814,552 |
| Alternative dense incl. small weights | BF16 269,524,440 | FP8 74,493,912 |
| MXFP4 per distinct expert per layer | 13,369,344 | 6,684,672 |
| INT8 head H | 562,626,560 | 281,313,280 |
| INT8 W2 W | 35,164,160 | 17,582,080 |
| BF16 head / BF16 W2 | 1,059,061,760 / 66,191,360 | 529,530,880 / 33,095,680 |
| Exit HC, output norm and confidence | 287,252 | 287,252 |
| Packed ring per seat per full layer | 74,752 | 74,752 |

For t ranks, matrix cells equal `4096(1024+512) + (3·4096·8192 + 3·4096·2048)/t`. Query-A and KV replicate. Q-B, Out-A, Out-B and shared Gate/Up/Down split. Add the router `2·4096·256` and `4[2(16384·24+24+3+4096)+64/t+1024+512+256]` for HC, gains, sinks and bias. Q8 uses 34 bytes per 32 weights. FP8 halves use one exponent per 128×128 plus 512 duplicate scale bytes for paired Gate/Up. An expert is `3·4096·2048·17/(32t)`. Use the views actually accessed, including any wider prepared scales when present.

`CUDADraftHeadPlane::bytes` is `16 ceil(v/16) (d+2d/32)`. Both vocabulary widths align. In particular 546 MB and 34 MB would underprice these planes in decimal units. W1 occupies 66,191,360 BF16 bytes but is a lookup, charged at 512 bytes per distinct predecessor. A ring entry is 448 FP8 bytes, 128 BF16 bytes, seven exponents and one pad byte. Replace 128 by `min(frontier_s,128)` for short seats.

Let `U_l` be the union size of the six-element routing sets for the live rows of layer l. Layer IDs distinguish weights. Write D for the appropriate dense cost per layer, e for a local expert, v for local vocabulary size. The numerical convention uses a full ring, P distinct BF16 anchors plus one shared noise embedding, M distinct W1 lookup IDs, four 32-bit device input words per seat and four mandatory result words per proposal. Replace these assumptions by observed unique IDs, actual target embedding strides and endpoint requirements on a trace.

```text
F = 3D + 287252 + 3·P·128·584 + (P+1)·8192 + M·512 + 16P + 16M
C = F + e·(U0 + U1 + U2) + H + W
T_HBM = (C + X) / 3350000                     microseconds
```

`compulsory` sums range size times read multiplicity. `grouped_optimal` instantiates the three expert unions, head and W2, proving the minimum C and a single-fill witness. `panel_owner` proves a unique logical owner for every head coordinate. A second **HBM** head pass adds H. A per-route schedule adds `e(6A−ΣU_l)` if each duplicate fetch misses. `extra_passes` gives the strictness test. A BF16 head adds `v·3840` bytes at fixed width. Intermediate transfers that really reach DRAM add to X whether caused by kernel boundaries or intra-kernel scratch. The ideal fused ledger has X=0. A launch boundary by itself does not force a DRAM writeback.

`reload_bound` gives a cache sensitivity guarantee. If W2 is cold once and at most once per subsequent hop, charge at most `C+(k−1)W+X_other ≤ (21/17)C+X_other` since H=16W and k≤5. Full residence through the recurrence attains the 1× weight bound. Residence from an earlier step saves the initial W. There is no finite factor for unrestricted rereads or arbitrary scratch. At M=40 W2 plus FP32 logits occupy 55,848,960 B on one rank, above even 50 MiB. At M=16 they occupy 43,438,080 B. TP2 halves the pressure. Treat L2 persistence as a measurable optimization.

### 3.2 Distinct experts

For n positive rows, `6 ≤ U(n) ≤ min(256,6n)`. Both extremes are attainable here. `union_saving` proves strict savings exactly when some expert disappears, and `repeated_routes` gives equality for identical route sets. Under independent uniform six-subsets each expert misses with probability `250/256` per row. Counting missing experts by indicators gives

```text
u(n) = 256 [1 − (250/256)^n]
E[ΣU_l] = 2u(N) + u(M)
expected scans at cap c = 256 E[ceil(Z/c)],  Z ~ Binomial(n,6/256).
```

`mean_union` and `independent_union` derive the first formula for balanced independent row outcomes. `mean_strict` proves strict growth. No within-row replacement is assumed. The script also enumerates exact counts by the hypergeometric transition from u seen to u+j seen, with multiplicity `choose(256−u,j) choose(u,6−j)`. Uniform routing gives a sensitivity case. Replace it with observed histograms for production.

At P=8, k=2 the last-layer expectation falls from 156.86 to 80.84, a 48.47% decrease. The three-layer total is 394.56 distinct layer/expert pairs against 576 routed slots. Under this law even a four-row cap adds only about 4.83 µs of one-card peak traffic if every repeated read misses. An eight-row cap adds about 0.00062 µs. Preserve the fast path for small groups and test skewed traces before spending occupancy on large ones.

### 3.3 Rooflines for all 20 serving shapes

Use decimal MB, µs and the same requested 3.35 TB/s, 989 TFLOP/s BF16 and 1979 TOP/s INT8/FP8 per modeled rank. `MX MB` covers all three layers on one card. The TP Q8 column uses proposed sharded Q8, while TP FP8 uses eligible halves. `NVL floor` separately prices those halves at 3.9 TB/s, 835.5 TFLOP/s and 1670.5 TOP/s, based on [NVIDIA’s SKU table](https://www.nvidia.com/en-us/data-center/h100/) with the starred sparse figures halved. Use SM count and occupancy from the actual device. The requested 132 SMs serve as the design point. NVLink is modeled as 300 GB/s per direction under symmetric use of 600 GB/s aggregate. All TP numbers are per critical rank. Each rank pays for every replicated weight it reads.

The TC columns give optimistic useful-dot times. Let J be the per-rank matrix-cell count, R = 4096·512 and v = 129280/t. Charge two operations per multiply-add. For the Q8/FP8 cases use

```text
O8  = 2[3NR + A(J−R) + A·6·3·4096·2048/t + Mv(4096+256)]
O16 = 4A(64/t)·512·133 + 2[A·4096·256 + M·4352]
wire = 0 on one card, 8·(2A·4096 + 4M) bytes sent per TP2 rank
TC = max(O8/1979000000, O16/989000000)
floor = max(C/3350000, TC, wire/300000)
```

For BF16 dense move the first two terms inside the O8 brackets into O16 with the same factor two. These are equivalent useful operations. Split BF16 limbs, DP4A, FP32 chains, padding, unpacking, HC and Sinkhorn, softmax, cache bandwidth, barrier and issue limits need separate device measurements. In all sweep entries HBM dominates this relaxed maximum. A sum of per-phase measured costs will usually be higher.

The **scenario** columns use 85% of specified peaks, 25 µs additional time and, on TP2, serialized wire time plus 1 µs per exchange. These assumptions illustrate the required efficiency. The old column uses `1450 + 905P` for every k. No comparable TP2 baseline latency was supplied. The second table brackets expert reuse using disjoint or repeated route sets. `1x no trim` runs the full five-row ledger throughout, with the same encoded head. Neither extreme represents a measured kernel. Reproduce both tables with `python3 dspark_single_kernel_optimality_experiments.py --tables`.

<!-- sweep:start -->

| P | k | M | E[U2] | MX MB | 1x MB | 1x floor | 1x scenario | old 1x | TP Q8 floor | TP FP8 MB | TP FP8 floor | TP scenario | NVL floor |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 6.00 | 845.65 | 1880.95 | 561 | 686 | 2355 | 286 | 945.73 | 282 | 367 | 242 |
| 1 | 2 | 2 | 11.86 | 923.98 | 1959.29 | 585 | 713 | 2355 | 298 | 984.90 | 294 | 382 | 253 |
| 1 | 3 | 3 | 17.58 | 1000.48 | 2035.79 | 608 | 740 | 2355 | 309 | 1023.15 | 305 | 396 | 262 |
| 1 | 4 | 4 | 23.17 | 1075.19 | 2110.49 | 630 | 766 | 2355 | 320 | 1060.50 | 317 | 410 | 272 |
| 1 | 5 | 5 | 28.63 | 1148.15 | 2183.45 | 652 | 792 | 2355 | 331 | 1096.98 | 327 | 425 | 281 |
| 2 | 1 | 2 | 11.86 | 1603.82 | 2639.36 | 788 | 952 | 3260 | 399 | 1325.05 | 396 | 502 | 340 |
| 2 | 2 | 4 | 23.17 | 1755.03 | 2790.57 | 833 | 1005 | 3260 | 422 | 1400.65 | 418 | 530 | 359 |
| 2 | 3 | 6 | 33.96 | 1899.23 | 2934.77 | 876 | 1056 | 3260 | 443 | 1472.76 | 440 | 557 | 378 |
| 2 | 4 | 8 | 44.24 | 2036.75 | 3072.29 | 917 | 1104 | 3260 | 464 | 1541.52 | 460 | 582 | 395 |
| 2 | 5 | 10 | 54.05 | 2167.90 | 3203.44 | 956 | 1150 | 3260 | 484 | 1607.09 | 480 | 607 | 412 |
| 4 | 1 | 4 | 23.17 | 2895.14 | 3931.15 | 1173 | 1406 | 5070 | 592 | 1971.18 | 588 | 734 | 505 |
| 4 | 2 | 8 | 44.24 | 3176.87 | 4212.87 | 1258 | 1504 | 5070 | 634 | 2112.04 | 630 | 785 | 542 |
| 4 | 3 | 12 | 63.41 | 3433.10 | 4469.10 | 1334 | 1594 | 5070 | 673 | 2240.16 | 669 | 832 | 574 |
| 4 | 4 | 16 | 80.84 | 3666.13 | 4702.14 | 1404 | 1676 | 5070 | 707 | 2356.68 | 703 | 875 | 604 |
| 4 | 5 | 20 | 96.69 | 3878.08 | 4914.09 | 1467 | 1751 | 5070 | 739 | 2462.65 | 735 | 914 | 631 |
| 8 | 1 | 8 | 44.24 | 4785.76 | 5822.69 | 1738 | 2070 | 8690 | 875 | 2917.42 | 871 | 1076 | 748 |
| 8 | 2 | 16 | 80.84 | 5275.02 | 6311.96 | 1884 | 2242 | 8690 | 948 | 3162.05 | 944 | 1164 | 811 |
| 8 | 3 | 24 | 111.11 | 5679.73 | 6716.67 | 2005 | 2384 | 8690 | 1008 | 3364.41 | 1004 | 1238 | 863 |
| 8 | 4 | 32 | 136.15 | 6014.50 | 7051.45 | 2105 | 2501 | 8690 | 1058 | 3531.80 | 1054 | 1300 | 906 |
| 8 | 5 | 40 | 156.86 | 6291.41 | 7328.36 | 2188 | 2599 | 8690 | 1099 | 3670.26 | 1096 | 1351 | 941 |

| P | k | TP wire B | 1x ungrouped | 1x repeated | TC 1x | TC TP | 1x no trim |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 720928 | 572 | 381 | 3.7 | 1.9 | 652 |
| 1 | 2 | 786496 | 596 | 381 | 4.6 | 2.3 | 652 |
| 1 | 3 | 852064 | 620 | 381 | 5.4 | 2.8 | 652 |
| 1 | 4 | 917632 | 644 | 381 | 6.3 | 3.2 | 652 |
| 1 | 5 | 983200 | 668 | 381 | 7.1 | 3.6 | 652 |
| 2 | 1 | 1441856 | 836 | 381 | 7.4 | 3.8 | 956 |
| 2 | 2 | 1572992 | 884 | 381 | 9.2 | 4.7 | 956 |
| 2 | 3 | 1704128 | 932 | 381 | 10.9 | 5.5 | 956 |
| 2 | 4 | 1835264 | 980 | 381 | 12.6 | 6.4 | 956 |
| 2 | 5 | 1966400 | 1027 | 381 | 14.3 | 7.2 | 956 |
| 4 | 1 | 2883712 | 1363 | 381 | 14.9 | 7.6 | 1467 |
| 4 | 2 | 3145984 | 1459 | 381 | 18.3 | 9.3 | 1467 |
| 4 | 3 | 3408256 | 1554 | 381 | 21.7 | 11.0 | 1467 |
| 4 | 4 | 3670528 | 1650 | 381 | 25.1 | 12.7 | 1467 |
| 4 | 5 | 3932800 | 1746 | 381 | 28.5 | 14.5 | 1467 |
| 8 | 1 | 5767424 | 2417 | 381 | 29.8 | 15.2 | 2188 |
| 8 | 2 | 6291968 | 2608 | 381 | 36.6 | 18.6 | 2188 |
| 8 | 3 | 6816512 | 2800 | 381 | 43.4 | 22.1 | 2188 |
| 8 | 4 | 7341056 | 2991 | 381 | 50.3 | 25.5 | 2188 |
| 8 | 5 | 7865600 | 3183 | 381 | 57.1 | 28.9 | 2188 |

<!-- sweep:end -->

`mean_transfer` lifts the union expectation to a mean cold transfer floor. `k_two_rooflines` checks rational intervals in µs for k=2. The one-card means lie in (584.86, 584.87) at P=1 and (1884.16, 1884.17) at P=8. FP8 TP2 at P=8 lies in (943.89, 943.90) per rank at the common 3.35 TB/s assumption.

The one-card k=2 scenarios give 0.713 ms at P=1 and 2.242 ms at P=8. With 25 µs fixed residual and no other excess, 0.700 ms at P=1 needs 86.65% effective bandwidth. At P=8, 2.000 ms requires 95.40% and 2.500 ms requires 76.13%. At k=3 the expected HBM floor alone is 2.005 ms. Report the required efficiency with each target. A pessimistic fully evicted FP32 logit round trip adds `8Mv` bytes (16,547,840 B at P=8, k=2 on one card), before other scratch.

## 4. Dependency cuts and global synchronization

`Edge` describes one seat at the requested phase granularity. Ingress precedes three copies of Pre → Attention → Post. Pre includes all KV and the live query paths. Attention includes Out-A/B. Post includes the routed/shared merge. Exit precedes Head. Winner i needs its own head row and, for i>0, winner i−1. For TP2 mark the output-to-post, post-to-next-pre or exit, and local-to-global winner transitions. Both ranks must reconstruct the same replicated HC and predecessor. A head shard can contain the global maximum at every hop.

`clock_feasible` verifies a labeling for every edge and `clock_optimal` proves a chain attaining the lower bound. Charging a per dependency and b extra per TP exchange gives `(11+k)a + (6+k)b`. There are 12+k macro stages along the path, hence 11+k cuts in a strictly bulk-synchronous evaluation. In the replicated-state, sharded-vocabulary contract, 6+k **logical peer rounds** suffice and are necessary. This counts simultaneous sends in both directions once. It excludes transport handshakes. Full replication or single-owner publication would change the graph.

A standalone positive draft needs at least one kernel invocation per rank. Assign each cut either to a kernel boundary, a bulk barrier or a local notification. `delivery_partition` and `one_launch` give one launch, zero required whole-grid barriers and 11+k logical arrivals for an all-local assignment. This is a phase bound. A tiled implementation has additional producer completions, joins and fences. A single CTA doing all work also disproves a mandatory positive number of grid barriers. Conversely, if only grid barriers can communicate and all consecutive stages use different CTAs, each path cut requires one. A one-kernel-per-stage schedule takes 12+k launches in this abstraction. The actual graph already fuses some stages. For equal per-launch cost λ, N→1 saves `(N−1)λ`, or 13λ from 14. In graph replay this is the node overhead actually removed. It is not 13 host round trips and cannot explain a several-millisecond saving alone.

`arrival_gain` compares an independent consumer (ready at e, duration w) and a straggler ready at l≥e. A grid join finishes at l+w, while arrival dispatch finishes at `max(l,e+w)+s` for additional signaling cost s. Arrival dispatch wins exactly when `s < min(l−e,w)`. Equal readiness, a compulsory all-row join, or expensive atomics can erase the gain. Widths 5–40 versus 132 SMs motivate stripe-level parallelism but imply no strict latency inequality. In particular, waiting for all router choices is deliberate when guaranteeing a single pass per expert.

## 5. Implementation contract

### 5.1 Integrate into the retained graph

1. Create `src/v2/kernels/cuda/deepseek4/CUDADeepSeekV4DSparkMegakernel.cuh` and `.cu`. Keep the public host-facing declarations CUDA-header-free where needed. Add a `DSparkMegaStage` in the model layer. Give the graph one terminal node `dspark.draft.mega` after the existing checks in `buildGreedyGraph`, before appending ingress. Retain the old construction as a cold fallback. Exclude NextN, training, sampling modes other than this greedy contract, and configurations whose observable outputs cannot be preserved.
2. In `declareActivations` and workspace quoting, reserve typed roots for the selected path. Preserve original ownership of prepared embedding, original target head, sidecar, descriptors, IQ tables, packed weights, slots and peer bindings. Reuse the PMA-arena and `PreparedStorageSeal` checks. Bind every read and published output in the stage contract. Keep optional observed banks in a compatibility variant or use the old graph. Never advertise an uninitialized suffix as valid.
3. Add `const uint32_t *depth` to the retained serving input and binding. In the existing device turn builder populate it **in the same order as `w.member`** from `w.step.drafts`. Keep a capacity field and a separate fixed-depth mode for graphs without this pointer. In one control CTA compute `off[0]=0`, `off[s+1]=off[s]+depth[s]`, `M=off[P]` and `maxK=max(depth)`. Check `1 ≤ depth[s] ≤ proposalCapacity ≤ 5`, distinct valid seat IDs, context bounds, rank agreement, pointer alignment and generation. Exclude zero-depth seats using the existing drafting turn. Never infer a dynamic k from a cached graph shape.
4. Use `r=5s+j` for trunk, query positions, block KV and the physical controller-to-seat map. Build `phys[off[s]+j]=r` and `owner[off[s]+j]=s`. Compact final query, exit, base-logit and winner arrays use `m=off[s]+j`. Scatter proposals to `s*most_drafts+j`. Scatter support, probability and confidence with their own declared row and support strides. For ragged Markov rounds build a list of seats with `j<depth[s]` and remap the eight MMA rows back to their owners. Neither a new stride nor the original block stride may silently replace the controller's stride.
5. During `prepareGraphLaunch` validate formats and create immutable device-resident layer tables, not by-value arrays of tensor descriptors. Encode the cold head and W2 planes once with `CUDADraftHeadPlane::encode` on the owning explicit stream. Quote each plane separately. Cache by source identity, partition, encoding and generation. Never reinterpret a quantized target head as BF16. Retain it for the verifier. An unsupported original or a failed exact FP8 admission takes the matching fallback.
6. Specialize at build/dispatch by the admitted arithmetic path. Loop over the three layer descriptors and actual rows to avoid separate template instantiations per width, depth and layer. Use `sm_90` for portable Hopper MMA and `sm_90a` through Llaminar’s `cmake/LinkHopperFP8.py` for architecture-specific WGMMA. Do not assume WGMMA in a generic `sm_90` image. Check each entry and its linked helpers against the stated text gate.

A schematic ABI follows. Use the project's prepared-launch owner and error wrappers in the final TU. The device descriptor points into preallocated regions. The kernel does no host callback, allocation, graph construction or nested launch.

```cpp
struct Launch {
    const DevicePlan* plan;         // layer views, head/W2, peer layout, generation
    const DeviceTurn* turn;         // member-ordered live device pointers
    Workspace* ws;                  // per execution lease, including queue and tags
    DeviceOutputs out;              // retained GPU pointers and strides
};

template<class Policy, int MinBlocks>
__global__ __launch_bounds__(256, MinBlocks)
void draftMega(const __grid_constant__ Launch a) {
    extern __shared__ __align__(128) unsigned char bytes[];
    auto& local = *reinterpret_cast<Scratch*>(bytes);
    open_epoch(a, local);
    for (;;) {
        // Lane zero selects a ready range and broadcasts into the common header.
        obtain_ticket(a, local);
        __syncthreads();
        if (local.ticket.stop) break;
        execute_tile<Policy>(a, local);    // CTA-uniform dispatch, no blocking child wait
        drain_async_and_join(local);
        publish_completion(a, local);
        __syncthreads();
    }
}
```

Cold admission sets `cudaFuncAttributeMaxDynamicSharedMemorySize` where required and checks `cudaDevAttrCooperativeLaunch`, function attributes and `cudaOccupancyMaxActiveBlocksPerMultiprocessor` with exactly 256 threads and the actual allocation. Cap by the prepared co-residency reservation. For a grid G = available SMs × admitted CTAs/SM, record the equivalent of `cudaLaunchCooperativeKernel(fn, dim3(G), dim3(256), args, sharedBytes, stream)` on a non-null, non-legacy, non-per-thread-default stream. Use the capture-compatible Llaminar boundary, validate graph instantiation on the deployment driver, check immediate status and retain addresses through replay. Both ranks must be able to launch concurrently. No device or stream synchronize, pageable copies, occupancy queries, or per-step cache policy changes during recording or replay.

### 5.2 CTA jobs and phase ordering

Use a fixed grid of 256-thread CTAs. At 132 SMs try G=396 first, with 264 and 528 as separately qualified images. **Job counts below are logical tickets**, independent of G. Let `R=N,N,M` by layer, `h=64/t`, `g=8/t`, `f=2048/t` and `v=129280/t`. Local output channels are contiguous except for the documented column cuts. For a projection define `panel(C) = ceil(C/16)`. A ticket owns 16 output columns across its live rows. Its eight warps cooperate on the K partitions prescribed by the descriptor, with indexed partials and a fixed fold. For narrow projections, split the ticket over the existing K partitions to fill the grid, then enqueue one merge per 16 columns. Never invent a new FP sum tree merely to increase CTA count. Where the prepared implementation has a narrower fixed tile, bundle disjoint tiles in one ticket.

| Ticket | Count | Ownership, inputs and publication |
|---|---:|---|
| Open and ingress | 1 then N | Build maps. Each CTA decodes one frozen embedding row, publishes anchor/noise, `frontier+j` and four HC streams. The shared noise row can be cached. |
| Pre HC | 32N stripes then N finishers | 128 hidden columns/stripe, four streams. For layers 1–2 first consume the preceding FFN sum. Use the 24-way attention mixer and original scale/base, fixed reduction, 20 Sinkhorn iterations, gain and RMS. Publish all N normalized rows, including dead terminal queries. Keep post/comb for live consumers. |
| KV and Q-A | 32 + 64 panels | Apply KV to N rows and Q-A to R. KV finish has N tickets for 512-dimensional RMS, 64-dimensional RoPE and FP8-NoPE/BF16-RoPE QAT. Q-A has R bottleneck RMS tickets. Publish KV-ready bits per seat and row. |
| Q-B | `panel(512h)` then Rh | Stream 1024-wide K. Finish each head with reference RMS and RoPE at physical position. Publish groups of 16 heads. |
| Block attention | `Rh/16` | One ticket per (live row, 16 heads). Wait for the query group and five KV bits of its seat. Use the schedule below. Publish disjoint attention output slices. |
| Out-A and Out-B | `g·64` then 256 panels | Each Out-A group maps 4096 input channels to 1024. Out-B folds `1024g` across each of 4096 outputs. Publish the local partial and push its TP packets. |
| Post HC and routing | `32R + R` then 128 router pairs and R selectors | Consume the rank-ordered Out-B sum, apply HC write, FFN mixer, Sinkhorn and normalization. Two BF16 expert logits per router ticket, strip-mine the R inputs in fours. Keep bias for selection and the reference scoring, top-six order, scaling and clamp semantics. |
| Pack and plan | `16R` packers plus one plan CTA | Eight warps pack eight K32 packets per 256-column hidden stripe. The last selector opens a 256-bin histogram/prefix sum over at most 240 (row, slot) records. Publish an expert directory, stable inverse map and counts. |
| Shared FFN | `panel(2f)`, `Rf/32`, 256 panels | Apply shared Gate and Up, clamp and quantize SwiGLU, then Down. This branch needs the normalized row, independent of the route plan. Defer Down reads until activation-ready if they displace routed data. |
| Routed Gate/Up | `U_l·f/32` | For each nonempty expert and 32-column stripe, load all its rows through the small or wide algorithm below. Store packed middle codes/scales in grouped order. |
| Routed Down | `U_l·128` | Start an expert after its `f/32` Gate/Up stripes publish. Each ticket produces 32 columns per routed slot. Write disjoint `[row][slot][4096]` partials. |
| FFN merge | `16R` | 256 columns each. Multiply each route weight exactly once, fold slots 0–5, then add shared output with the original operand order. Push combined partials in TP2. Consume in the next pre-HC or exit. |
| Exit | M | One CTA per compact row. Fold rank sums, apply final HC write, four output mixes, RMS, sigmoid/base and final gain. Keep pre-norm for confidence. Round the normalized row into the head activation plane. |
| Head | `v/128` = 1010 or 505 | Each warp owns 16 local vocabulary columns across M rows. Store FP32 base logits once. The last contributor to a hop enables its local bias reduction. |
| Markov j | `v/128` and one final reducer per hop | Pack W1 of the anchor or the previous winner for the active seats. One CTA per 128 columns processes W2 for all seats. Reduce local best pairs and exchange one batch of winners. Publish support ID, probability 1 and proposal. |
| Confidence and close | M plus last completion | One ticket per compact row uses pre-norm and the same predecessor W1 row. Keep the 32-lane FMA chains and XOR order. Close when all required outputs and peer retirements have published. |

**Projection rules.** Retain the original prepared Q8 activation scales, K32 dot and K-partition accumulation. In particular, preserve `publishDraftLowRankQ8Fast`'s raw Out-A dequantization and FP32 activation chains. Use the `verifier_rows` ordered helpers for the packed Out-B and shared paths. BF16 selects the reference floating projection, including its prescribed split limbs. Exact FP8 halves use `DrafterHalfLayout` cuts and `RowsPanel` folds. Adapt Wave 14E's full-panel Out-B so a loaded panel serves all live rows. Keep the panel across row microbatches or keep its next slab and indexed running sums in shared memory. If another CTA rereads it, charge uncovered fills to X. Hold HC and router weights by stripe across rows where profitable. Multiple CTA reads of small replicated tables require L2 reuse to attain F.

For Q8 TP2, build prepared views of complete K32 groups. Q-A and KV replicate, Q-B and Out-A split output rows, Out-B splits K, both FFNs split middle channels, and Down splits K. Keep each shared activation scale block whole. Use a TP2 oracle with those cuts. Add a separate admission predicate and workspace quote instead of bypassing the existing expert-only batching check. The loader must decline a source that cannot produce the required prepared views.

**Attention.** Preserve `sparseAttentionBody<false, DSparkBlockAttentionArgs>` for the one-card math path, replacing physical block IDs with ticket coordinates. Use 16 keys per tile, eight warp slices of 64 dimensions, the original three-term BF16 query and probability path, sink term, online corrections and inverse rotation. Visit physical committed slots 0 through `min(frontier,128)−1` then all five temporary KV rows in order. Never write the ring. For the TP path preserve `planBlock`'s own partition and fold order from `PreAttentionRowsFlow`. A logical 16-head ticket may issue its existing subgroups in sequence. Keep the same query and key coordinates even if a ticket is late. Do not import target causality, a sliding origin per query, CSA selection or compressed pool reads.

**Routed experts.** Bucket larger counts first, as in `WideGroupScratch`. For `c≤4` on Q8 and `c≤8` on the grouped FP8 path retain the native single-chunk, coalesced code/exponent loader. Retile its physical grid ranks to tickets and remove embedded grid waits. Always choose arithmetic compatible with the same one-row reference. For counts that would need multiple scans, assign one CTA the whole (expert, 32 output columns) ticket. Let warp w own grouped indices `w+8i<c`, i=0..4, and lane l own column `base+l`.

```text
for branch in [Gate, Up] or [Down]:
    total[0..4] = +0
    for p = 0..15:
        stage one partition of (codes, exponents) once per CTA
        stage K32 activations and scales for the c rows
        part[0..4] = +0
        for j in ascending packet order of partition p:
            decode one MXFP4 lane vector and exponent
            for each owned row i:
                dot = 8 ordered dp4a over the 32 signed values
                part[i] = add_rn(part[i], singleScaleBlock(dot, ws, as[i]))
        total[i] = moe_accumulate_rn(total[i], part[i])
    Gate saves total in scratch
    Up combines with Gate using publishExpertDecodeSwiGLUK32
    Down stores unweighted slots for the final route fold
```

Gate and Up each have eight K32 packets per partition. Down has four on 1x and two per TP2 rank. The packet-to-SMEM copy is CTA-cooperative, so eight warps can serve different rows without refetching weights. Pipeline by ping-ponging partitions. Use the existing nibble LUT and scaling function for the policy. For the one-seat oracle compare K32 dots, per-part FP32 sums and the final weights before enabling the wide path. Where the native Down already applies `moe_weight_route_rn`, either remove that multiply and use the central epilogue or mark that producer as weighted. Never apply it twice. Unroll only the five register slots, with constant subscripts, and mask invalid rows. The alternative wide IMMA path must retain K32 partial and 16-part FP32 rounding. DP4A can lose on highly reused experts. Measure both against the native chunked IMMA path.

**Single-pass head.** Five full `draft_head::Rows` would require 184,320 B/CTA. Use a compact global activation plane of size `M·128·36` bytes before row-bank padding. Store signed codes in the operand swizzle from `roundNoSync`, using the same RN division, RNE code, and scale including `1/kScaleUnit`. Use `ceil(M/8)` banks padded to eight rows, zero masked inputs, and retain 4 FP32 sums per bank per lane, at most 20. For each CTA and ascending slab 0..31, stage four consecutive K32 activation blocks for every bank. Warp w reads group `8·ticket+w`. Load each K32 512-byte code group once. For each group of four K32s load its 128-byte scale record once using eight lanes and warp broadcasts. Use `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` and the existing scale-product/FMA order across all banks before advancing the code fragment. Avoid keeping two full `kAhead=8` chunks live with five banks. At lane `4g+t` emit columns g and g+8 for rows 2t and 2t+1 of each valid bank. Store by **local** column and add `firstColumn` only to candidate identifiers. This also avoids forming a pointer before the allocation on rank 1.

**Markov and exit storage.** Base logits for future hops must survive the predecessor edge. Retain compact logits in arena scratch. For each hop adapt `residentDSparkL2BiasMarkovKernel` to tickets with a single eight-seat bank, eight K32 steps and a 256-channel lookup. W1 for confidence is the original embedding. W2 uses its rounded copy of the input. Use `__fadd_rn` and the same finite check as the reference. Each ticket emits a pair per active seat, then a fixed-order CTA reducer owns the participant maximum. Reuse the partial buffer only after this reducer publishes. The fast greedy contract can suppress biased-logit writes if the graph has no observer. Keep them and any last-row debug operands when required. For exit, stream `i=0..15` per lane through the four HC streams, materialize updated values to scratch/trunk, and reread after mix coefficients are known. This removes the simultaneously live `x[16][4]` and large weight arrays in `draftExitKernel`. Preserve its original i, j, k and warp summation order.

### 5.3 Progress and visibility protocol

Use monotonic generations on the same explicit stream. Maintain a separate lease for every concurrent graph execution. Overlap is allowed only across disjoint storage and communicator ownership. A convenient initial implementation uses bounded range descriptors and a ready bitmap. Do not embed a stock resident kernel as a device function. Its fixed `blockIdx` roles, grid joins, static shared arrays and required block count remain part of its ABI.

- **Open.** Cold-zero `last[G]` and `published` for a fixed grid/lease. Each CTA reads its own `epoch=last[blockIdx.x]+1`. CTA 0 initializes maps, root tickets, all range counters and the terminal join. It release-stores `published=epoch`. Other CTAs acquire that value before accessing mutable data. Record `last` before returning. Use 64-bit scheduler epochs and rebuild the lease on a grid or generation change. Handle PeerPush's own rollover according to its wire contract.
- **Claim.** Use pre-sized `{next,limit,pending,done,tag}` per range and a hierarchical ready bitmap. One leader round-robins ready ranges, uses a bounded CAS on `next` to claim a ticket, and broadcasts it to the CTA. Give fan-in closers priority, with a rotating start to prevent starvation. A range is opened once per epoch. Never clear its bit before its last claim. A lost hint must be recoverable by scanning the range tags. No task can block while holding the only means of producing its input.
- **Complete.** Producers drain in-flight copies and tensor-core groups, then join the CTA. One leader publishes the exact payload by a device-scope acquire-release RMW on the dependency counter. The last arrival acquires all preceding completions through the RMW chain and release-publishes the consumer range. Consumer leaders acquire the flag and synchronize the CTA before using data. Use `cuda::atomic_ref<..., cuda::thread_scope_device>` or the project's equivalent PTX primitives. Do not mix ordinary polling with atomic updates. Handle failed device validation and communicator abort on all polling paths.
- **Fan-in.** Use per-seat five-bit KV-ready masks and per-group Q counters. For grouped panel work, require all its input rows or retain the panel until its full row list is consumed. Open routing after the corresponding normalized row. The plan waits for R selectors, Gate/Up for the plan and packing, Down for the matching expert, and the merge for its six Down slots and shared stripe. One head ticket can publish all of its base logits before contributing a single completion. The reducer waits for `v/128` partials for its hop. Confidence can run as soon as that hop's predecessor and pre-norm are available. Count its publication independently of the final winner.
- **Retire.** The next layer reuses scratch only after the previous last reader. A conservative first version serializes layer workspace reuse after all merge consumers release, using a last-arrival range opener. This can introduce bulk waits even with zero `grid.sync()` calls. For row overlap use ping-pong banks or reference-counted row lifetimes. Recycle a tag only after every consumer releases it. Finish after all M confidences, maxK winner rounds, required observed-bank stores and all peer retirements. Last completion release-stores the stop tag. Every CTA acquires it and exits uniformly. Keep idle polling bounded between ready scans.
- **TP2.** Reuse `CUDAInlineRankSum.cuh`, `CUDADeepSeekV4SplitVocabulary.cuh` and the ordered communicator. Require peer access, matching plans, participant IDs, abort word and at least N channels. Use the physical row as the channel even after compaction. A 4096-vector has eight 512-column epoch lanes. Stage local FP32 outputs, push `[epoch:32, payload:32]` packets with the source's system-scope operations, and keep the current epoch and parity slot until the last receiver retires. Use canonical rank 0 then rank 1 arithmetic on both participants. Record sends before enabling receives. A locally available ticket for a receive can lack remote data. Probe tagged words without consuming them, defer incomplete stripes, and continue issuing sends. Use a nonblocking per-stripe state machine or a separately reserved progress role. Never let the whole grid spin inside `receive` while unsent work remains. Retire each channel exactly once per exchange after all eight lanes have completed. Stale suffix channels keep their own progress. Avoid reusing channel zero for `bestOfParticipantsBatch` until the last FFN exchange on it retires. The winner uses four 64-bit packets per seat per rank including zero placeholders. An ID fits exactly in FP32. Lockstep hop order and symmetric masks are mandatory. A plain device-scope ready flag cannot publish to a peer.

Example of a multi-producer join, with exactly one decrement per unique ticket. Initialize the counter before enabling the producer range. The last-arriving leader enqueues work instead of recursively invoking it.

```cpp
// All threads finished writing their disjoint output slice.
__syncthreads();
if (threadIdx.x == 0) {
    auto left = cuda::atomic_ref<unsigned, cuda::thread_scope_device>(gate.pending);
    if (left.fetch_sub(1, cuda::memory_order_acq_rel) == 1) {
        auto ready = cuda::atomic_ref<unsigned long long,
                                      cuda::thread_scope_device>(child.ready);
        ready.store(epoch, cuda::memory_order_release);
        hint_ready(child.id);
    }
}
__syncthreads();
```

### 5.4 Storage, occupancy and code size

The [Hopper tuning guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) gives 65,536 registers, 64 warps, 32 CTAs and 228 KiB shared memory per SM, with 227 KiB per CTA. Budget 1 KiB per CTA for the system and use allocation-rounded sizes. `Fits` checks `256cr ≤ 65536`, `8c ≤ 64`, and `c(S+1024) ≤ 233472` plus per-CTA limits. `union_fits` proves disjoint phase storage uses the maximum. All blocks reserve that maximum for the entire invocation. Do not change residency partway through a kernel.

Start with `S=73728` B including a 1,024 B common aligned header (ticket, addresses, async state and abort flags). The following are design allocations for the phase **union** beside the header. Values for code that is being retiled are ceilings to enforce with `static_assert`. The register column is a target for the complete live set at that point, including dispatch. It is not a reported ptxas allocation.

| Phase | Bytes in union | Construction | Register target/thread |
|---|---:|---|---:|
| Ingress, control and plan | 8,192 | 256 histogram and offset words each, 240 slot and inverse words each, job metadata and warp scans | 48 |
| HC mix and collapse | 32,768 | 12,288 double-buffered mixer weights, 5×64×8 FP32 streams, 5×256 folds, 5,120 remaining bytes | 64 |
| Dense projection | 49,152 | Two 128-wide FP32 activation slabs for 40 rows (40,960), two BF16 16×128 weight slabs (8,192). Use smaller paired slabs for encoded matrices | 72 |
| 16-head attention | 65,088 | 18,432 sliced BF16 KV, 12,288 score partials, 1,536 probability tile, 64 corrections, 32,768 FP32 running PV. Stream Q limbs to limit liveness | 80 |
| Native grouped post | 55,296 | PR `kGroupedPostSharedBytes`, after retargeting the ticket ABI. Shared FP8 and router use alternate union members | 64 |
| Wide MXFP4 | 36,864 | `2(32·8·17 + 40·8·36) + 40·32·4` for partition ping-pong and Gate | 72 |
| Exit | 17,408 | One 4096-float row plus 1,024 reduction and coefficient bytes. Trunk lives in the arena | 64 |
| Head | 16,384 | Two `4·40·36` activation slabs and 4,864 bytes for alignment, scales and pipeline state | 80 |
| Markov or confidence | 40,960 | Match `L2BiasMarkovScratch`. Two 4352-float confidence arrays need 34,816 bytes | 72 |

The rounded phase capacity is 72,704 B after the header. Discharge every `cp.async` group, apply the required async proxy fences, finish WGMMA and synchronize all readers before changing the active member. A helper with unaccounted static shared memory breaks this layout. Size the TP attention variant separately. If the actual helper does not fit, retile it and rerun parity tests before admission.

| Compiled variant | Registers/thread | Shared/CTA | CTAs/SM | Grid at 132 SMs | Limit |
|---|---:|---:|---:|---:|---|
| Primary | 80 | 72 KiB | 3 | 396 | 61,440 registers and 219 KiB incl. reserve |
| Compact | 64 | 54 KiB | 4 | 528 | 65,536 registers and 220 KiB incl. reserve |
| Wide | 80 | 108 KiB | 2 | 264 | 40,960 registers and 218 KiB incl. reserve |

The compact variant requires retiling attention (e.g. hold part of PV in registers), fitting the common header **inside** 54 KiB and shaving the native grouped scratch accordingly. It cannot simply use the primary layout. 65 registers already exclude four 256-thread CTAs. A cap can cause spills. Do not force `-maxrregcount` to pass occupancy.

Global scratch is real. Allocate separate aligned arena spans, using checked `size_t` products. At maximum width, one trunk is `40·16384·4 = 2,621,440` B. Temporary KV uses 81,920 B. Q and attention each use `40·h·512·4`. Q-rank, low-rank and attention/FFN sums use `40·(1024+1024g+2·4096)·4`. A full routed Down slot bank uses 3,932,160 B. Packed expert input and middle use `(40·4096+240f)·36/32`. Size extra HC/mix, router, shared and partial arrays from the selected descriptors, including any K-split outputs. Head activation storage is `ceil(M/8)·36864`, base logits `4Mv` and Markov pairs `8P·(v/128)`. Preserve pre-norm until the last confidence consumer. Include the queue, counter arrays and lease generations in the quote. Reuse retired storage across layers and then for logits. Cross-CTA payloads use global addresses and may be served by L2. A single launch cannot guarantee their elimination from HBM.

Check `l2CacheSize`, `persistingL2CacheMaxSize` and `accessPolicyMaxWindowSize` before opting into a W2 graph-node access policy. Respect other users of the cache and use streaming loads for the head and one-shot expert stripes. The [CUDA L2 guidance](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#device-memory-l2-access-management) describes policy hints and competing streams. Revert the policy when retiring the graph, outside replay. Test TP held-bias versus L2. Keeping an entire W2 in distributed CTA scratch across unrelated phases would break the phase-union argument.

**Admission is a binary check.** Keep each TU under 7,000 physical lines. Suggested source split within `.cu` is 600 lines for preparation and ABI, 650 for scheduling and TP, 1,650 for pre/attention, 1,700 for post, 950 for exit/head/Markov and 450 for launch and dispatch, totaling 6,000. Factor compact device helpers into `.cuh`, avoid instantiating unrelated target or codebook paths, keep `#pragma unroll 1` on outer loops, and use constant register indices. Existing entry points have their own exceptions in `cmake/gpu_kernel_text_budgets.json`. Grant none to this entry.

For each architecture and policy build with line info, `-Xptxas=-v,-warn-spills,-warn-lmem-usage` and the production floating-point options. Inspect cubin resources with `cuobjdump --dump-resource-usage`, disassemble with `cuobjdump --dump-sass`, and sum reachable ELF text sections using `readelf -SW` on extracted cubins. Require zero spill load/store bytes, zero stack and LOCAL, no unexpected LDL/STL, at most 524,288 B of reachable text, and the measured register/occupancy limits. If a decimal 512 KB budget is enforced by the build, use the smaller 512,000 B ceiling. Check the runtime function attributes, including local bytes, and `cudaOccupancyMaxActiveBlocksPerMultiprocessor`. A compiler upgrade invalidates the certificate. `image_gate` proves the consequences of a passing certificate, not its existence. No GPU or CUDA image was available for these checks here.

## 6. Track 112 pricing and launch decision

Let Bv be verifier row capacity, b the verifier cost per body including matching KV follow, r the price per verified row, and S the pooled expected number of accepted draft tokens. The homogeneous Track 112 model is

```text
V_k = b ceil(P / floor(Bv/(k+1))) + rP(k+1)
S_k = sum over seats s and hops j=1..k of Pr_s(accept through j)
T*_0 = 0
T*_k = overhead(P,k) + max((C+X)/3350000, O16/989000000, O8/1979000000)/η
rate_k = (P + S_k) / (V_k + T*_k)
rate_k > rate_0  iff  T*_k < S_k V_0 / P − (V_k − V_0)
```

Use η in (0,1] only for an explicitly priced scenario. The numerical TP case includes serialized wire and round cost in overhead. Lean prices a concrete integral byte count and integral overhead in µs. The sweep averages compulsory bytes and keeps fractional peer time using rational arithmetic. The maximum for each tested shape is the HBM term. Fit the production table with on-device timings of the entire draft body, including scratch and peer tails. The closed form is a screening tool.

`single_wave_time` substitutes the whole per-candidate price as the block start fee with marginal zero for `1≤P≤8≤Bv`. `depth_optimum` applies Track 112's `select_spec` and `dinkelbach` to all six arms, including zero, and proves the earliest maximizing depth and nonpositive competing surplus. `rate_gain` gives the exact additive rate change at fixed reward E and verifier V as `E(old−new)/((V+new)(V+old))`. If quantization changes acceptance, use different rewards on each side. The threshold then follows by comparing the two rates directly.

**Illustrative verifier prices.** Take P=8, Bv=32, b=6,000 µs, r=300 µs, and survival `a^j`. Zero costs 8,400 µs. At a=5/8, k=2 the maximum profitable draft fee is 3,731.25 µs. At a=3/4, k=3 it is 7,368.75 µs. Q20 represents all five powers exactly. `example_progress`, `example_exact` and `eight_seats` connect the following constant-fee witnesses to the real score. The variable-price columns use the Python sweep with the same illustrative target ledger.

| Conditional acceptance | Old 8,690 µs | Flat 2,500 µs | 1x scenario | TP2 scenario |
|---|---:|---:|---:|---:|
| 5/8 | k=0, 1.00000× | k=2, 1.07842× | k=2, 1.09647× | k=2, 1.17869× |
| 3/4 | k=0, 1.00000× | k=3, 1.26899× | k=3, 1.27719× | k=3, 1.36408× |

The comparison depends on verifier geometry. With Bv=8 and P=8, `ceil(8/floor(8/(k+1))) ≥ k+1`. Even perfect progress is at most `8(k+1)`. `saturated` proves a strict loss for every positive fee. A lower draft price alone cannot restore an optimum at depth two. Read the actual `most_body_rows`, `mixed_block_verify` mode, costs and survival before enabling the new policy. Track 112's example with eight verifier rows cannot be silently reused as a positive witness.

Add a policy- and topology-keyed `time_us[8][5]` for homogeneous turns to `ServingCostCalibration.h` and the retained device state. Calibrate outside capture or update from completed measurements outside the hot path. In `ServingStepRules.h` price the whole candidate at its live depth every time. The old first-hop-only block fee would miss k-dependent savings. Compare Q20 progress and integer times by strict cross products with checked integer widths. Re-evaluate overflow bounds for the new maximum fee. Retain the calibrated affine fallback for missing shapes. For mixed or locked seats use the true active set per turn and a ragged price keyed at least by counts at each hop. Reprice the complete candidate after changing a seat. The homogeneous proof establishes no global optimum for the heterogeneous scheduler or confidence gating.

## 7. Migration and acceptance on PR #157

1. **Freeze references.** Pin `406f3488d`, capture paired initial states and keep Wave 14E's existing pre/post and rank-order behavior. Trace the 14-entry path and the actual TP2 path separately. Record `P,k,most_drafts,most_body_rows`, fixed versus dynamic mode, input lengths, context, active counts, survival, unique expert counts, arithmetic policy, hardware, clocks, node counts, DRAM bytes, NVLink and step timings. Keep the comparator on the identical workload.
2. **Trim before fusing.** First add the member-ordered device depth map and guards in QKV, attention query dispatch, post, exit and head. Preserve every KV and prior-layer row. Test k=1, k=5 and ragged turns before optimizing the scheduler. Guard any observer of suffix scratch. Port `DeepSeekV4DSparkCUDADraftGraphReplay.inc`, `DeepSeekV4DSparkCUDAQKVReplay.inc` and `Test__CUDADeepSeekV4DSparkBlockAttentionReplay.cpp`.
3. **Qualify arithmetic independently.** Add a cold full-width INT8 head plane on one card if admissible. Check the K-slab head against the one-seat encoded-plane oracle. Compare against BF16 separately, measuring proposal changes, confidence drift and acceptance. Use `DeepSeekV4DSparkGreedyMarkovReplay.inc` for recurrence, ties, support and confidence. Test every seat position against its one-seat reference, shuffled batches, repeated anchors, ragged depths, frontiers 0, 1, 127, 128, 129 and wrapped rings. Compare retained FP32 words, IDs, tags and ring bytes. Poison inactive rows. Verify the target sequence under greedy verification.
4. **Unify on one GPU.** Validate a conservative cooperative dispatch with bulk joins first. Replace joins by the ready ranges incrementally. Add stable routing, then the wide single-pass path. Stress all routes identical, all disjoint, counts at 4/5/8/9/40, late producers, epoch changes, graph recapture and cancellation. Use Compute Sanitizer memcheck, racecheck and synccheck where supported, plus explicit global-memory publication tests and timeouts. Run the binary gate for each change. Preserve a working staged fallback.
5. **Add TP2.** Start with admitted FP8 halves and shared vocabulary. Check packet ordering, skewed rank start, deferred receives, communicator abort and repeated graph replay across changing k. Validate no stale slots or overlapping channel ownership. Add Q8 halves only after separately qualifying the loader and projection math. Use the same proposal inputs on both ranks and require identical winners. Verify zero host synchronization and one launch per rank in the captured draft, excluding unrelated controller and target work.
6. **Choose by measurement.** For each sweep shape and real trace, use device event timing outside replay, warm-up, repeated runs and percentile intervals. Collect DRAM read/write bytes, L2 hit traffic, SM active cycles, instruction-cache stalls, barrier stalls and NVLink bytes. Separate cold and warm W2, native 4/8-row chunks and new groups, full and trimmed rows, old and new head, bulk and arrival schedules. Reconcile X against the ledger. If one-launch resource or performance gates fail, ship the independently measured safe stages and keep the candidate disabled.
7. **Benchmark the service.** Compare fixed k=2 at P=8 and the full depth scan against equal model/precision, hardware, context, prompts, output length, sampling, concurrency, cache policy and timing scope on vLLM and PR #157. Report accepted output tok/s, TTFT, inter-token p50/p95/p99, draft/verify/follow times and acceptance by hop. For a measured competitor rate R in tok/s the allowable *other* decode time in µs is strictly less than `10^6(P+S_k)/R − T*_k`. For illustration, the TP2 k=2 scenario at a=5/8 leaves 15.051 ms for all other work against 994.4 tok/s. That number comes from the PR, not from a matched vLLM run. Require a reproducible end-to-end improvement with unchanged correctness and comparable tail latency before declaring a win.

## 8. Reproduction

```sh
lake build --wfail && lake lint && lake test && lake env lean --trust=0 -DwarningAsError=true MLResearch.lean
python3 dspark_single_kernel_optimality_experiments.py
```

The stdlib-only suite checks every P from 1 to 8 at every k, emits the requested 20 shapes, computes rational costs, counts all routing histories by union size, traces the full row DAG backwards, tests ordered K32 folds at width 4096/2048/1024, and replays scalar FP32 stand-ins across seat permutations. It also exercises the quantization tie counterexample and the Track 112 ledger. It does not simulate SASS, implement the network or recover missing inference traces.
