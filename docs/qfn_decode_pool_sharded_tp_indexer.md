# Track 75 · Pool-sharded TP4 / TP2 decode indexer

At 1,048,576 visible tokens, four replicated MI50 indexers hold **8,153,726,976 bytes** of index keys across twelve layers. Striding the pools across TP4 cuts that to **509,607,936 bytes per GPU**, saving **1,528,823,808 bytes per GPU**. At 262,144 tokens it reduces the Q8 bank scanned by each MI50 from **8.5 to 2.125 MiB per layer**. Both changes preserve the global top-512. The Lean proof covers arbitrary finite partitions. The offline replay found zero differing IDs and zero differing binary32 score words in 96 calibrated comparisons, including two ways of constructing a certified threshold. [Proof of partition merge](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L73) · [Verification suite](../qfn_decode_pool_sharded_tp_indexer_experiments.py)

**Deployment decision.** A 64K MI50 M1 row has an 85.57 µs measured indexer baseline and a 74.04 µs modeled one-round alternative. The RTX 3090 figures are 37.10 and 41.42 µs. At 16K the model favors replication on both machines for M1, M8 and M16. The distributed candidate collective still needs a captured GPU measurement before a latency admission decision. Capacity savings follow directly from ownership. [Decode measurements, §7.1](./qfn_empirical_trained_qfn_mi50_audit.md#L245)

## Operator and proof boundary

Each live row at visible length $N$ has $I=\lfloor N/4\rfloor$ complete pools. Each of twelve QSA layers has four 128-dimensional index queries and one shared index key per pool. Today the indexer is replicated across main-head TP participants. Every rank scans the same pools to recover the same $\min(512,I)$ IDs. At full K the final ID mask occupies 2,048 bytes per row. The scored *candidate* used in the merge occupies eight bytes. The analysis assumes finite nonnegative scores from the admitted scorer, with either representation of zero. [Operator contract](./qfn_qsa_llaminar_implementation_plan.md#L49)

Order the stored words by decreasing numerical score and increasing **global** ID. On this domain, unsigned magnitude words have the same order as the values. Map negative zero to positive zero only in the comparison key. A packet carries the original score word, even when it is 0x80000000. Write $B_K(S)$ for the first $\min(K,\#S)$ distinct keys. If a global winner were absent from its owner's local prefix, that owner alone would supply K better keys. Once every winner survives, taking the global prefix again gives exactly the same keys. This applies to $I<K$, empty shards, cutoff ties and arbitrary processing order. [canonical_order](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L48) · [owner_keeps](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L55) · [partition_merge](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L73)

For striding, rank $r$ owns $i\bmod P=r$ and stores the key at local ordinal $\lfloor i/P\rfloor$. The inverse is $r+P\lfloor i/P\rfloor=i$. For contiguous blocks of width $b=\lceil I/P\rceil>0$, the owner is $\lfloor i/b\rfloor$. Either partition can ship the local prefix and merge it on every rank. The original ID identifies the same raw score on both sides of the proof. Associativity allows a tree or a flat merge, including truncation back to K at each internal node. The theorem takes scored words as input. The GPU implementation must preserve the scorer's operand order and rounding. [strided_merge](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L93) · [contiguous_merge](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L98) · [global_id_and_word](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L104) · [merge_associative](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L121)

## Storage and Q8 residency

All entries are per GPU. Each triplet is **P1 / P2 / P4**. The Q8 column gives MiB per layer, the FP32 column gives MiB per layer, and the combined column gives MiB across twelve layers. Every displayed horizon divides evenly into stripes. A partial stripe needs space for $\lceil I/P\rceil$ records on its largest rank. The 648 bytes per pool comprise a 136-byte Q8 record including the outward residual and a 512-byte FP32 key. The table covers persistent index keys only. [storage_factor](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L248) · [Shipped Q8 record, §8.1](./qfn_empirical_trained_qfn_mi50_audit.md#L623)

| Visible tokens | Pools | Q8 MiB/L | FP32 MiB/L | Combined MiB/12L |
|---:|---:|---:|---:|---:|
| 16,384 | 4,096 | 0.53125 / 0.265625 / 0.1328125 | 2 / 1 / 0.5 | 30.375 / 15.1875 / 7.59375 |
| 32,768 | 8,192 | 1.0625 / 0.53125 / 0.265625 | 4 / 2 / 1 | 60.75 / 30.375 / 15.1875 |
| 65,536 | 16,384 | 2.125 / 1.0625 / 0.53125 | 8 / 4 / 2 | 121.5 / 60.75 / 30.375 |
| 131,072 | 32,768 | 4.25 / 2.125 / 1.0625 | 16 / 8 / 4 | 243 / 121.5 / 60.75 |
| 262,144 | 65,536 | 8.5 / 4.25 / **2.125** | 32 / 16 / 8 | 486 / 243 / 121.5 |
| 524,288 | 131,072 | 17 / 8.5 / **4.25** | 64 / 32 / 16 | 972 / 486 / 243 |
| 1,048,576 | 262,144 | 34 / 17 / 8.5 | 128 / 64 / 32 | 1,944 / 972 / 486 |

At 64K, the replicated bank is 2.23 MB Q8 + 8.39 MB FP32, or 10.62 MB per layer and 127.4 MB per GPU. At 262K it is 8.91 MB + 33.55 MB, or 42.47 MB per layer and **509.6 MB per GPU**. Four replicas cost 2.038 GB. Sharding saves **382.206 MB = 364.5 MiB per GPU** there. At 1M the saving is **1.529 GB = 1.423828125 GiB per GPU**. MB and GB use powers of ten. MiB and GiB use powers of two. [mi50_byte_receipts](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L254)

For $C$ bytes of L2, the largest Q8 stripe fits when $136\lceil I/P\rceil\le C$, equivalently $I\le P\lfloor C/136\rfloor$. The maximum quartet-aligned horizon is $4P\lfloor C/136\rfloor$. Up to three more live tail tokens share that footprint. Thus the 8.5 MiB replicated bank at 262K exceeds **both** devices' capacities. TP4 restores a capacity fit on MI50 at 262K and 512K. At 1M its 8.5 MiB per rank exceeds 8 MiB again. These are footprint bounds. The §8.1 screen was already tiled and showed no measured wall-clock cliff through 262K. [l2_residency](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L262) · [Confirmed L2 sizes and measured scaling](./qfn_empirical_trained_qfn_mi50_audit.md#L621)

| Device | L2 bytes | Q8 records that fit | Max aligned N, P1 | Max aligned N, deployed P |
|---|---:|---:|---:|---:|
| MI50 gfx906 | 8,388,608 | 61,680 | 246,720 | **986,880** at TP4 |
| RTX 3090 sm_86 | 6,291,456 | 46,260 | 185,040 | **370,080** at TP2 |

## Winner concentration and the local threshold

Every consecutive P IDs contain exactly one ID of each residue. A contiguous winning run of length L therefore gives every strided rank either $\lfloor L/P\rfloor$ or $\lceil L/P\rceil$ winners, even with an unaligned start. This also proves prefix capacity balance. A recent run of 512 gives exactly 128 winners on TP4 and 256 on TP2. A union of separate runs can accumulate one unit of skew per run. An arbitrary residue-correlated score pattern can concentrate on one rank even with striding. [run_balance](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L157) · [prefix_balance](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L172) · [winning_run_skew](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L178)

A contiguous owner with all K winners forces every other full shard to send K losing candidates in one round. At least $2K$ distinct global keys precede or equal each losing shard's Kth key. They comprise the K global winners and that shard's K best records. Its cutoff falls by at least K **rank positions**. Equal scores can still produce a zero numerical score gap. In general $t_K^{(r)}\le t_K^{global}$ for every shard with at least K pools. The theorem compares the complete tie-broken keys. A depressed cutoff's effect on refinement count depends on the local score density and interval widths. [concentrated_obstruction](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L186) · [local_cutoff](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L207)

| Tokens | Pools | FP32×K8 QFN profile | MI50 Ambig, M512 | RTX 3090 Ambig, M512 |
|---:|---:|---|---:|---:|
| 16,384 | 4,096 | L3 7.96%, L23 13.28%, L43 13.11% | 16.82% | 23.2% |
| 32,768 | 8,192 | — | 10.11% | 13.0% |
| 65,536 | 16,384 | — | 5.90% | 7.1% |

The JSON gives per-layer 16K score CDFs and screening statistics. The GPU rates are from the separate §7.2 M512 telemetry cohort. Its table's aggregate tile counts differ from the single-row pool counts above. For a strided sample modeled by the shorter-horizon rate, a rank refines $\alpha(N/P)I/P$ pools against $\alpha(N)I$ on each replica. At 64K the modeled per-rank counts are about **689 vs 967** on MI50 and **1,065 vs 1,163** on RTX 3090. The exact ratios from the published percentages are **0.7127** and **0.9155**. Dividing the replicated count by P alone would underprice refinement. The transfer of M512 ambiguity to decode rows is a modeling assumption. [refinement_ratio](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L217) · [Activation profile](../data/qfn_empirical_activation_profile.json) · [GPU telemetry, §7.2](./qfn_empirical_trained_qfn_mi50_audit.md#L268)

## Certified two-round protocol

1. For each **row** give each rank a quota $q_r$ whose sum is $\min(K,I)$ and which fits its visible shard. For the balanced full rows here $q_r=K/P$. Select the local $q_r$th lower-bound key, carrying the global ID tie component. Each nonempty quota certifies $q_r$ distinct true scores at least as good as its proposal. The tight variant refines locally wherever the upper bound can meet that quota cutoff and uses the exact $q_r$th key. Cache these raw words for the next pass.
2. Allgather the proposals and take the **weakest** proposal as the common seed. Unique ownership gives K distinct witnesses at or above that seed for a full row. A high endpoint strictly worse than the seed can be dropped. Refine possible survivors, keep exact keys **at least as good** as the seed, and send at most the best K per owner. Taking the stronger of the seed and the ordinary local Kth lower bound is also safe. Filter ties by the complete key. A score-only comparison must include equality. [threshold_survivors](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L228) · [owner_keeps](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L55)

If the quotas match the true winner counts, the tight seed equals the global Kth key and the ranks emit exactly K records in aggregate. TP4 then emits **128 records = 1 KiB per rank per row**, against 512 records = 4 KiB for one round. TP2 emits 256 records = 2 KiB. A loose seed or an uneven sample can produce more survivors. Reserve for $P K$ across ranks. The seed itself is one 8-byte key per participating rank and row. Generating it with a distributed histogram would also require pricing that histogram's traffic.

### Replay evidence

The suite reads the JSON directly and reconstructs L3, L23 and L43 order statistics using the minimum, p10, p50, p90, p99, maximum, and ranks 64, 512 and 513. The endpoints agree at binary32 precision with the supplied 4,096-pool anchors. The 16,384-pool replay interpolates the same **quantiles**. It is a modeled 64K score population. Seeded permutations exercise diffuse winners and a recent hot run while preserving the marginal distribution. Bounded synthetic score intervals use each layer's measured mean INT8 halfwidth. L23 has equal stored values for ranks 512 and 513, so an older equal-scoring ID can win even in the planted recent-run fixture. [Verification suite](../qfn_decode_pool_sharded_tp_indexer_experiments.py) · [CDF and band-width inputs](../data/qfn_empirical_activation_profile.json)

The table gives the L3 **16,384-pool** recent-run replay. “Reads” counts distinct exact score requests on the busiest rank, including any seed work. For scored packet parity, every retained candidate must have an exact word. The shipped DefIn path can bypass score production when only the mask is demanded. Reads in this fixture and measured Ambig head work have different denominators.

| TP | Protocol | True winners by rank | Local Kth score range | Max exact reads | Records sent by rank |
|---:|---|---|---|---:|---|
| 4 | Contiguous, one round | 0 / 0 / 0 / 512 | 5.452–7.702 | 816 | 512 / 512 / 512 / 512 |
| 4 | Strided, one round | 128 / 128 / 128 / 128 | 5.606–5.621 | 804 | 512 / 512 / 512 / 512 |
| 4 | Strided, lower-bound seed | 128 / 128 / 128 / 128 | 5.606–5.621 | 192 | 163 / 161 / 159 / 156 |
| 4 | Strided, tight seed | 128 / 128 / 128 / 128 | 5.606–5.621 | 190 | 128 / 128 / 128 / 128 |
| 2 | Contiguous, one round | 0 / 512 | 6.035–7.702 | 742 | 512 / 512 |
| 2 | Strided, one round | 256 / 256 | 6.881–6.886 | 632 | 512 / 512 |
| 2 | Strided, lower-bound seed | 256 / 256 | 6.881–6.886 | 379 | 317 / 316 |
| 2 | Strided, tight seed | 256 / 256 | 6.881–6.886 | 369 | 256 / 256 |

Each flat and tree merge deserializes 8-byte packets and compares the ranked IDs and original score words with an independently sorted floating-point reference. Additional fixtures cover both zeros at the selection boundary, rows shorter than K and empty shards. In a TP4 tie for slot 512, global ID 1 beats ID 512, but the latter has local offset zero and wins if the comparator uses local offsets. With contiguous 512-wide shards, the winning run [255, 767) splits 257/255. Truncating every rank to 256 irretrievably drops ID 511. Any local message cap below the number of true local winners has this obstruction. [aliased_tie](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L333) · [under_k_loss](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L340) · [lost_257th](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L352)

## Peer pricing and context crossover

The shipped MI50 direct-push reduction measured 12.15 µs on four same-switch GPUs. The streaming transport achieved 13.94 GB/s against a 14.18 GB/s shader-ring ceiling (reported as 98.2%). On two RTX 3090s the M1 LL64 reduction measured 11.26 µs, and M8 measured 20.48 µs with Bulk128 and 23.55 µs with LL64. These are finite-payload collective measurements. Treating them as startup proxies and adding the candidate wire time is a scenario that may count part of the measured transfer twice. An 8-byte-record allgather needs its own latency and bandwidth fit. [Peer transport measurements, Track 25](./qfn_reversible_undo_stripe_and_carry.md#L127) · [MI50 ceiling, §7.4](./qfn_empirical_trained_qfn_mi50_audit.md#L302)

For balanced shards, with bandwidth $B$ in **bytes/µs**, one serialized all-peer exchange costs

$$
T_1 = T_{\rm local}(N/P,M) + L_{\rm comm}
    + M(P-1)8K/B + T_{\rm merge}.
$$

One source rank sends **4 KiB per peer per row**, or **32 / 64 KiB per peer for M8 / M16**. TP4 injects three such payloads per rank. At 13.94 GB/s this costs 0.881 / 7.052 / 14.104 µs for M1/8/16. Receiving ranks merge locally and already possess the final IDs. The model assumes one startup, aggregate serialized sender bandwidth, and no overlap. With asynchronous rank work use the slowest local compute time. [mtp_payload](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L270) · [peer_crossover](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L282)

For the following tables, write $T_{\rm rep}(N,M)=a_M+b_M N$. MI50 uses a separate two-point fit for each M at the measured 32K and 64K anchors from revision `62d1bc9f8`. RTX 3090 uses the 64K anchor from `3cea803b4`. One decode point cannot identify a slope. For each M the scenario sets $T(16K)=T(64K)\times3.85/6.13$, borrowing the measured relative M512 shape between those two horizons. Evaluate the same fit at $N/P$ for the local shard. Both scenarios assume a 2 µs merge per layer. RTX bandwidth is **assumed 16 decimal GB/s**. Smaller M at long horizons, especially 512K and 1M, is an extrapolation. The fit includes no cache-cliff bonus. [Decode anchors, §7.1](./qfn_empirical_trained_qfn_mi50_audit.md#L245) · [Horizon sweep, §8.1](./qfn_empirical_trained_qfn_mi50_audit.md#L641)

**Shipped M512 horizon check.** The §8.1 calibrated totals below cover twelve layers, in **ms**. The §7.1 MI50 v2 64K M512 measurement of 1,000.69 µs/L (12.01 ms/12L) and RTX 3090 measurement of 1,041.4 µs/L are separate runs. Only the §8.1 sweep supplies the RTX shape ratio above. [§7.1 measurements](./qfn_empirical_trained_qfn_mi50_audit.md#L245) · [§8.1 measurements](./qfn_empirical_trained_qfn_mi50_audit.md#L641)

| Device | 16K | 32K | 64K | 131K | 262K |
|---|---:|---:|---:|---:|---:|
| MI50 | 6.72 | 9.15 | 13.62 | 20.95 | 35.40 |
| RTX 3090 | 3.85 | 4.73 | 6.13 | 8.72 | 13.48 |

Each cell below is **replicated / one-round µs per layer**. Bold replicated values are measured decode anchors. All sharded values are modeled. The table headings use the exact binary horizons in the capacity table.

| 4×MI50, TP4 | M1 | M8 | M16 |
|---:|---:|---:|---:|
| 16K | 59.01 / 67.40 | 101.38 / 115.22 | 121.17 / 138.99 |
| 32K | **67.86** / 69.61 | **111.19** / 117.68 | **135.08** / 142.47 |
| 64K | **85.57** / 74.04 | **130.81** / 122.58 | **162.90** / 149.42 |
| 131K | 120.99 / 82.89 | 170.05 / 132.39 | 218.54 / 163.33 |
| 262K | 191.83 / 100.60 | 248.53 / 152.01 | 329.82 / 191.15 |
| 512K | 333.51 / 136.02 | 405.49 / 191.25 | 552.38 / 246.79 |
| 1M | 616.87 / 206.86 | 719.41 / 269.73 | 997.50 / 358.07 |

| 2×RTX 3090, TP2 | M1 | M8 | M16 |
|---:|---:|---:|---:|
| 16K | 23.30 / 34.52 | 34.35 / 46.27 | 44.65 / 57.60 |
| 32K | 27.90 / 36.82 | 41.14 / 49.66 | 53.47 / 62.01 |
| 64K | **37.10** / 41.42 | **54.70** / 56.44 | **71.10** / 70.83 |
| 131K | 55.50 / 50.62 | 81.83 / 70.01 | 106.36 / 88.46 |
| 262K | 92.30 / 69.01 | 136.08 / 97.13 | 176.88 / 123.72 |
| 512K | 165.89 / 105.81 | 244.59 / 151.39 | 317.92 / 194.24 |
| 1M | 313.08 / 179.41 | 461.60 / 259.90 | 600.00 / 335.28 |

Let $H=L_{\rm comm}+M(P-1)8K/B+T_{\rm merge}$. For positive saved slope the **strict** crossover is $N>N^*=H/[b_M(1-1/P)]$. The table gives the first winning multiple of $4P$. Outside an affine fit use the pointwise inequality $T_{\rm rep}-\max_r T_r>H$. Cache changes and protocol switches can produce several winning intervals. [affine_horizon](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L289) · [synchronized_finish](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L315)

| First winning aligned tokens | M1 | M8 | M16 |
|---|---:|---:|---:|
| 4×MI50 | 37,088 | 47,216 | 44,384 |
| 2×RTX 3090, 11.26 µs startup proxy | 96,288 | 73,968 | 64,520 |

The RTX M16 64K modeled margin is only 0.27 µs. At M8, substituting the 20.48 µs Bulk128 proxy moves the crossover to **118,520** tokens and gives 65.66 µs/L at 64K. The 23.55 µs M8 LL64 proxy gives **133,352** and 68.73 µs/L. The measured protocol choice matters more here than fine rounding of $N^*$.

**Short-context no-go.** If the largest removable scan portion is $(1-1/P)T_{\rm scan}\le L_{\rm comm}$, any positive wire or merge cost makes the distributed schedule strictly slower. Equality with zero extra cost permits a tie. The MI50 M1 fit at 16K saves just **6.64125 µs** of scalable work against the 12.15 µs startup proxy. Counting fixed per-layer work as divisible by P would reverse this decision incorrectly. [short_context_no_go](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L308)

**Stragglers.** The end of a synchronized phase is the earliest time at which all ranks have finished, $\max_r T_r$. For a refinement-only phase with common per-refinement cost and serial work $W$, speedup is $W/\max_r R_r$ and parallel efficiency is $W/(P\max_r R_r)$. If $W=\sum_r R_r$, imbalance gives strictly less than P speedup. If a serial full scan executes I equivalent units, substitute $W=I$. If the reference refines $\alpha(N)I$ pools, use that count. Local cutoffs can change total work as well as skew. [straggler_loss](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L320) · [refine_efficiency](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L326)

### When the second exchange pays

For one row, the saved refinement time under the rate model is $(\alpha(N/P)-\alpha_{seed})(I/P)t_{ref}$. Use the actual difference between the two critical paths for uneven rows. With a barrier between phases, add each phase’s maximum even if different ranks set the two maxima. The extra round wins iff **saved refinement + saved wire exceeds extra startup + seed work**, counting proposal bytes in wire and any extra scan, packing or merge work in seed work. A tight global cutoff can approach $\alpha_{seed}=\alpha(N)$. The seed proof guarantees membership for any certified lower bound. Its tightness and refinement cost depend on the row. [two_round_crossover](../MLResearch/QFNDecodePoolShardedTPIndexer.lean#L298)

At 64K, taking the global rate as a scenario saves 447.2832 refinements per rank per row on MI50 and 483.328 on RTX. Assume $K/P$ round-two records per sender, one 8-byte proposal, zero extra seed computation, and additive work for M rows. Per-rank wire savings are $M(P-1)[8(K-K/P)-8]/B$. These assumptions give the following **minimum marginal cost per avoided refinement** in ns, with a strict win above the boundary. Cross-row reuse, quota refinement, extra flags or skew can change the decision. [Pricing implementation](../qfn_decode_pool_sharded_tp_indexer_experiments.py)

| Device | M1 | M8 | M16 |
|---|---:|---:|---:|
| 4×MI50 | 25.690 | 1.921 | 0.224 |
| 2×RTX 3090 | 23.033 | 2.648 | 1.192 |

## Llaminar integration specification

1. **Plan the layout and policy.** Extend `Qwen4ExpSparseAttentionBuilder` at its existing query-demand and replay boundary. Bind logical TP rank, P, row visibility, layer, position origin and request generation. Select replicated or pool-sharded *storage* at request admission. Admit sharding for a measured horizon/M/protocol bucket only when the strict critical-path gate above holds, or expose it as an explicitly capacity-driven policy with its short-row price. A request that grows across $N^*$ needs a planned state conversion and priced copy, or a fixed layout throughout. A short row on a sharded-only bank cannot scan a full replica. [Builder and demand contract](./qfn_qsa_llaminar_implementation_plan.md#L51)
2. **Append by global ownership.** Form each completed quartet in chronological FP32 order, apply the existing weighted RMSNorm and the specified split-half RoPE at the first token's absolute position. Write both the native FP32 key and `emitPoolQ8Record` result on owner `pool_id % P`. Its logical ordinal is `pool_id / P`. A ring of C local slots addresses `ordinal % C` and tags the slot with absolute pool ID and generation. Keep the 0–3 incomplete raw keys for the next append. Retain every still-visible pool, size C for the admitted history, and retire a slot only after its last reader. Commit accepted MTP pools and invalidate speculative generations on rollback. [Native key preparation](./qfn_qsa_llaminar_implementation_plan.md#L51) · [Q8 record fields](./qfn_empirical_trained_qfn_mi50_audit.md#L625)
3. **Screen and refine locally.** Prepare identical query operands on all owners using the admitted path. For row $j$, restrict reads to global IDs below $\lfloor(\text{prefix}+j+1)/4\rfloor$. Keep four independent native dots, ReLU per head, ascending unweighted sum and the shipped FP32 scale. Maintain `ProvenNoRanking`, `RankingOnly` and `AllLive` behavior, including key preparation on identity rows. Emit raw (uint32 global ID, uint32 score bits) pairs, a per-row valid count and the request epoch. A seeded pass may reuse exact words only for the same row and generation. [Mask acquisition and emission](./qfn_qsa_llaminar_implementation_plan.md#L52)
4. **Exchange typed packets.** Reserve worst-case local $MK$ records, receiver inboxes for $(P-1)MK$ records, immutable rank/row extents, optional $MP$ proposals, and generations through `PhysicalMemoryAuthority` before graph capture. Reuse PeerPush receiver-local inboxes with system-release publication and matching acquire reads, or LL64/Bulk128 transport with valid-byte masks. Use a bit-copy candidate allgather with counts or compact offsets. A reduction that adds words or transports them via FP16 would corrupt IDs and score bits. Budget all peers, valid-count traffic, barriers, seed scratch and reuse acknowledgments in the measured gate. Equal per-rank worst-case allocations remain necessary for the two-round variable-length payload. [Memory/replay contract](./qfn_qsa_llaminar_implementation_plan.md#L55) · [Peer kernel and publication](./qfn_mi50_unpack_dot4_and_sdma.md#L143)
5. **Merge and publish the mask.** Every participant uses the same canonical comparator on received and local records, selects $\min(K,I)$ winners and sorts their global IDs ascending for consumption. Expand each ID into its four chronological token IDs and append that row's visible tail. Through $N=2051$ every token is visible. At 2052 exactly one complete pool loses. Keep the existing main-head GQA owner mapping, arithmetic and output gate. Publish on the participant streams before FA2 consumes the row. [Mask and attention contract](./qfn_qsa_llaminar_implementation_plan.md#L52)
6. **Measure the admission gate.** For each TP topology at M1/8/16, compare captured replicated, one-round and seeded paths on identical state and inputs across 16K–1M. Record whole-layer and twelve-layer times, worst local screen/refine time, per-rank winner counts and bytes, seed/peer/merge times, VRAM receipts and L2 counters. Check every rank's IDs, original score words and expanded mask against the shipped reference, including signed zeros, local/global ID reversal, the 257-winner witness, growing prefixes, nondivisible stripes and MTP rollback. Select a measured winning bucket on-device with pre-bound buffers and streams. Keep the existing replicated path for its admitted buckets. [Runtime and MTP replay contract](./qfn_qsa_llaminar_implementation_plan.md#L57)

## Reproduction

Run from the repository root with the existing Lean dependencies and Python 3.10 or later.

```bash
export PATH="$HOME/.elan/bin:$PATH"
module=MLResearch/QFNDecodePoolShardedTPIndexer.lean
grep -c '^theorem ' "$module"
lake env lean --trust=0 -DwarningAsError=true "$module"
{ cat "$module"; printf '\n#lint only docBlame\n#lint only docBlameThm\n'; } |
  lake env lean --trust=0 -DwarningAsError=true --stdin -
python3 -B -Werror qfn_decode_pool_sharded_tp_indexer_experiments.py
```

The four proof sections contain seven public theorems each. The suite uses integer byte counts and rational crossover comparisons before rounding for display. All timing inputs are documented above. The suite measures word parity, ownership and payload counts on the host.
