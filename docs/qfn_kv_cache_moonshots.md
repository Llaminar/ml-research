# QFN KV-cache moonshots

## Overview, QFN KV-cache geometry and full byte ledger

At 262,144 visible tokens, one dense multi-token prediction (MTP) hop reads **512 MiB** of distinct FP16 K and V. A single target row across **all 12** Qwen sparse attention (QSA) layers reads **432 MiB** of distinct operands, of which **384 MiB** is prepared indexer K. This difference changes where it pays to compress the cache. For a 16-row target verification, sharing the indexer scan and preserving each row’s independent selection saves **91.69%** of modeled main-plus-indexer traffic at 80% adjacent overlap. For eight dense draft hops, compression alone saves **2,944 MiB**. These two savings apply to different parts of a speculative cycle. [Dense predictor dispatch](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpPredictorGraph.cpp#L99-L117) · [Target indexer scan](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L229-L257) · [Experiment](../qfn_kv_moonshot_experiments.py)

The reference is `llaminar/llaminar` at `b175b9e5d2b7643b18d6664db358e2bd9be90da0`. The ledgers assume one request, both KV heads on one participant, binary MiB and GiB, and a cold prefix unless specified. **Capacity** counts resident bytes once. **Operand traffic** counts reads or writes each time the stated schedule requests them. **Issued payload** also counts replication across GPU head groups. Cache hits, memory transactions, instruction costs, end-to-end latency, model quality and draft acceptance require measurements on the executing model. The Lean results concern functions, error bounds and integer counts. The finite-word comparisons use the Python programs in section 7.

### Geometry and ownership

The 48-layer, width-2,560 trunk has 36 Gated DeltaNet (GDN) layers and 12 QSA layers, at zero-based indices $3,7,\ldots,47$. In each QSA layer $H_q=24$, $H_{kv}=2$ and $d_{\rm head}=256$. Twelve consecutive Q heads share one K/V head (12:1 GQA). Q and K have learned, full-head RMS normalization. RoPE mixes lanes $i$ and $i+32$ for $0\le i<32$. The remaining 192 NoPE coordinates pass through. V has its own projection. The main attention uses $q^\top k/16$ and gates the resulting context coordinatewise by a sigmoid. [Published geometry](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpPublishedGeometry.h#L14-L20) · [Layer schedule and index projections](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpConfig.cpp#L145-L169) · [Rotary pairs](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L257-L266) · [Reference QK, PV and gate](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L371-L402) · [Qwen architecture report](https://arxiv.org/abs/2608.30320)

The independent indexer has four 128-wide Q heads and **one** 128-wide K head. Four consecutive raw keys produce one normalized, rotated pool key at the first position of their quartet. Each ranked pool score sums four rectified dots and scales by $1/\sqrt{128}$. For $t$ visible tokens let $b(t)=\lfloor t/4\rfloor$ and $s(t)=4\min(512,b(t))+(t\bmod4)$. The selector emits every token through $t=2{,}051$, then the winning 512 complete pools in chronological order, plus the incomplete tail. Lower IDs win score ties. At exactly 262K the tail is empty, so $s=2{,}048$. [Indexer dimensions and budgets](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpConfig.cpp#L107-L138) · [Pool preparation](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L157-L183) · [Scoring](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L229-L257) · [Selection, ties and tail](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L295-L342)

| FP16 GPU baseline, one request at 262K | Per QSA layer | All 12 QSA layers or indicated owner |
|---|---:|---:|
| Main K, $262144\times2\times256\times2$ B | 256 MiB | 3,072 MiB |
| Main V, same geometry | 256 MiB | 3,072 MiB |
| Prepared FP32 indexer K, $65536\times128\times4$ B | 32 MiB | 384 MiB |
| **Trunk main banks + prepared indexer K** | **544 MiB** | **6,528 MiB = 6.375 GiB** |
| Raw indexer tail, four reserved FP32 vectors | 2,048 B | 24,576 B reserved, zero live at this boundary |
| Main selected K+V read per target row, $2048\times2048$ B | 4 MiB | 48 MiB |
| Prepared indexer scan per target row | 32 MiB | 384 MiB |
| **Distinct reads per target row** | **36 MiB** | **432 MiB** |
| G6 issued main reads + one indexer scan | $8+32$ MiB | $96+384=480$ MiB |
| **Dense0 `blk.48`**, separate shifted K+V | 512 MiB resident | **512 MiB/hop, 4,096 MiB read across eight full-prefix hops** |

Dense0 uses source layer 48, learned depth zero and cache-local layer zero. Shifted prefill appends K/V. Recursive drafting executes dense attention over its visible prefix. Thus the resident FP16 trunk main banks, prepared index and predictor sum to **6.875 GiB** before other owners. The eight-hop line counts eight reads of one predictor cache. G6 splits the twelve siblings into two groups of six. Its 33 partitions divide the selected positions. [Predictor source and origin](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpPredictorPolicy.h#L27-L43) · [Dense0/PerBranch identity](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen/LayerGraphIdentity.h#L67-L81) · [Paired graph](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpPredictorGraph.cpp#L35-L61) · [Prefill and draft paths](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpPredictorGraph.cpp#L99-L117) · [Default phase schedule](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseAttentionArithmetic.h#L219-L239) · [G6 launch](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAQwenSparseAttention.cu#L135-L154) · [Head and partition ownership](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAQwenSparseFP16Attention.cuh#L438-L453)

### Native formats, other owners and cold prefill

For native head-row sizes $k,v$ in bytes, one token costs $2(k+v)$ B/layer and $24(k+v)$ B/trunk. The table includes inline scales, sums and codec headers. The prepared FP32 index is a separate 384 MiB for every trunk layout.

| Main K/V format | K / V B per head | B/token/layer | B/token/trunk | Trunk MiB at 262K |
|---|---:|---:|---:|---:|
| FP32 | 1,024 / 1,024 | 4,096 | 49,152 | 12,288 |
| FP16 (GPU AUTO) or internal BF16 | 512 / 512 | 2,048 | 24,576 | 6,144 |
| CPU `q16_1` (also CPU AUTO storage) | 528 / 528 | 2,112 | 25,344 | 6,336 |
| GPU hybrid Q8_1 | 288 / 288 | 1,152 | 13,824 | 3,456 |
| CPU hybrid AQ8 K / Q8_1 V | 260 / 288 | 1,096 | 13,152 | 3,288 |
| Generic AQ8 K / TQ4 V, hypothetical trunk equivalent | 260 / 136 | 792 | 9,504 | 2,376 |
| Generic AQ8 K / TQ8 V, hypothetical trunk equivalent | 260 / 264 | 1,048 | 12,576 | 3,144 |
| Proposed symmetric block INT4 | 144 / 144 | 576 | 6,912 | 1,728 |
| Proposed split 8/4/3 | 176 / 112 | 576 | 6,912 | 1,728 |

CPU Q16_1 uses two 264-byte blocks per plane, **3.125% more capacity than FP16**. Q8_1 uses eight 36-byte blocks. AQ8 adds a fixed FP32 first-token anchor, 2,048 B/layer for two heads. The generic TQ selectors pair AQ8 K with TQ values. Hybrid cache admission rejects both TQ modes at this pin. Section 3 prices their dense rotation tables separately. [AUTO precision](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/config/RuntimeConfig.h#L293-L315) · [Q16_1 block](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/tensors/BlockStructures.h#L170-L177) · [Q8_1 block](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/tensors/BlockStructures.h#L85-L92) · [AQ8 block](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/tensors/BlockStructures.h#L759-L769) · [CPU hybrid](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/KernelFactory.cpp#L4547-L4579) · [ROCm hybrid](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/kvcache/ROCmHybridRingKVCacheFactory.cpp#L24-L43) · [TQ selector](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/kvcache/TurboQuantKVMode.h#L24-L49) · [TQ4 record](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/tensors/BlockStructures.h#L648-L660) · [TQ8 record](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/tensors/BlockStructures.h#L707-L717) · [Hybrid admission](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/planning/KVCacheMemoryEstimator.cpp#L398-L401) · [Anchor and matrix accounting](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/planning/KVCacheMemoryEstimator.cpp#L285-L325)

| Other owner or stream | One-request accounting |
|---|---|
| GPU ring addressing | No per-token page table on this path. Two int32 cursor/count words and two LP64 pointers cost 24 B/entry, or 288 B for the 12 ordinary entries. A logical origin maps selected IDs into the ring. [Device tables](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/planning/KVCacheMemoryEstimator.cpp#L154-L176) · [Logical-to-physical mapping](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseMath.h#L255-L280) |
| GDN recurrence and short convolution | GPU payload per GDN layer is $48\times128^2\times4+3\times(16+16+48)\times128\times4=3{,}268{,}608$ B, or 117,669,888 B for 36. The CPU epoch-eight layout gives 3,665,088 B/layer and 131,943,168 B total. [GDN dimensions](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpConfig.cpp#L107-L138) · [GPU state shapes](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/HybridGDNStateGeometry.h#L161-L203) · [CPU history layout](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/CPUGDNStateLayout.h#L63-L89) |
| Per-layer embedding histories | Accepted and next histories together occupy 737,296 B on their owning participant, $2(2\times4+9\times10240\times4)$. Candidate and rollback records depend on the MTP row budget. [Persistent and speculative histories](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpBufferLayout.cpp#L57-L79) |
| Query and selector workspace | Raw and prepared index Q cost 2,048 B each per row, raw K 512 B, selected IDs and count 8,208 B. An FP32 score row costs 262,144 B at 262K. Row capacities 64/128/256/512 require 16/32/64/128 MiB of scores. Buffers can be reused across layers. [QSA buffers](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpBufferLayout.cpp#L57-L79) · [Capacity and lifetime dimensions](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpBufferLayout.cpp#L331-L357) |
| Conversion workspace | The general two-plane requirement is 512 MiB each, or 1 GiB capacity. Section 2 gives the direct-store conditions for eliminating it. [Workspace contract](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/kvcache/KVCacheWorkspaceContract.h#L84-L125) · [ROCm row sizing](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/kvcache/ROCmRingKVCache.cpp#L2737-L2750) |

Cold prefill charges $24{,}576\sum_{t=1}^C s(t)$ B for distinct selected main operands and $12\times512\sum_{t:b(t)>512}b(t)$ B for prepared-index operands. Reuse across queries can reduce physical reads. At aligned endpoints, ring writes are $24{,}576C$ B and prepared-pool writes are $12\times512(C/4)$ B. [Per-row causal scan](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L229-L257) · [Actual selected length](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L295-L342) · [Pool storage](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpBufferLayout.cpp#L57-L79)

| Cold tokens | FP16 main ring writes, B | Prepared pool writes, B | Selected main operands, B | Indexer pool operands, B |
|---:|---:|---:|---:|---:|
| 4,096 | 100,663,296 | 6,291,456 | 154,719,485,952 | 9,651,093,504 |
| 8,192 | 201,326,592 | 12,582,912 | 361,028,911,104 | 48,299,507,712 |
| 16,384 | 402,653,184 | 25,165,824 | 773,647,761,408 | 202,905,747,456 |
| 32,768 | 805,306,368 | 50,331,648 | 1,598,885,462,016 | 821,355,872,256 |
| 65,536 | 1,610,612,736 | 100,663,296 | 3,249,360,863,232 | 3,295,206,703,104 |
| 131,072 | 3,221,225,472 | 201,326,592 | 6,550,311,665,664 | 13,190,710,689,792 |
| 262,144 | 6,442,450,944 | 402,653,184 | 13,152,213,270,528 | 52,772,927,963,136 |

At 262K the aligned raw index K stream also writes and reads **1,610,612,736 B each**. There are 8,589,343,744 ranked pool/query pairs per layer. The 12-layer score writes total 412,288,499,712 B. The pinned large-prefill selector’s 31 threshold scans, greater-than count and emission scan imply 13,605,520,490,496 B of score reads. These are separate from both pool operands and the retained main-producer traffic in section 2. [Raw-to-prepared keys](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L157-L183) · [Score store](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L229-L257) · [Prefill versus bounded decode dispatch](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/qwen4exp/Qwen4ExpSparseAttentionBuilder.cpp#L171-L190) · [Threshold and emission scans](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L295-L342)

## Executive scorecard

| Family | Contribution relative to published methods | Result and scope |
|---|---|---|
| **K3 · exact target verification** | Qwen/SGLang IndexShare reuses a draft selection. DeFT shares prefix KV. K3 shares the physical union of independently elected target pools and preserves each row’s arithmetic order. | At $M=16$ and 410/512 adjacent pools retained, **12.04×** fewer main-plus-indexer operand bytes. Ordered output and score replays agree bit for bit. [IndexShare](https://www.lmsys.org/blog/2026-08-26-qwen-flash-next/) · [DeFT](https://arxiv.org/abs/2404.00242) |
| **K1 · QFN codec** | DeepSeek/vLLM distinguishes positional precision, TurboQuant uses rotated scalar quantization, and KIVI chooses different K/V quantization axes. This comparison prices QFN’s split, an implicit basis, all scales and a matched-byte control. | Both layouts save **71.875%** of main KV. Symmetric 4/4 has **0.03920** pooled gated RMS against **0.07916** for 8/4/3. Both are lossy. [DeepSeek sparse attention in vLLM](https://vllm.ai/blog/2025-09-29-deepseek-v3-2) · [TurboQuant](https://arxiv.org/html/2504.19874v1) · [KIVI](https://arxiv.org/abs/2402.02750) |
| **K2 · certified selective fetch** | SparQ selects cached history to reduce bandwidth. K2 requires every consumer to certify a joint omission at its declared output format, then charges metadata and score traffic. | **0/755,712** differing output bits in the specified arithmetic. Divergent BF16 saves **5.47%** with resident scores and **−3.91%** with a spill. [SparQ](https://proceedings.mlr.press/v235/ribar24a.html) |
| **K4 · Llaminar-specific fixes** | Fuse through the retained ROCm producer’s FP32 boundaries, bound ring validity by the cursor, specialize workspace by consumer, and align the explicit CPU Q16_1 reader/writer bases. | **30 GiB** less prefill staging traffic, **6 GiB** fewer one-time initialization writes, **1 GiB** less conditional capacity. The asymmetric CPU witness has **17.0** maximum logit error. [ROCm stores](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L2543-L2582) · [Ring initialization](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/kvcache/ROCmRingKVCache.cpp#L642-L678) · [CPU guard](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/factory/InferenceRunnerFactory.cpp#L3337-L3349) · [Sparse codec](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/attention/CPUQwenSparseNativeCodec.h#L101-L113) |
| **K5 · application to Llaminar Dense0** | Apply K1 and the all-head half-zero case of K2 to the paired dense predictor’s own cache. The official SGLang draft path has a different indexer policy. | Eight-hop reads fall from **4,096** to **785.61 / 1,082.87 / 1,152.00 MiB** for correlated / divergent / diffuse synthetic heads. [Predictor policy](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen/LayerGraphIdentity.h#L67-L81) · [Dense invocation](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpPredictorGraph.cpp#L99-L117) |

The external comparisons identify what each algorithm already supplies. All ratios in the scorecard use the stated local baselines. A performance lead over an official implementation would require matched model outputs, hardware and workloads.

## 1. Bit-exact MTP cross-row KV union and multi-row indexer pool reuse (K3)

**Share the fetch, preserve the fold.** Let $S_r$ be the complete pools elected by verifier row $r$. Visit $U=\bigcup_r S_r$ in increasing pool ID. Attach an $M$-bit membership mask to each pool. Only set bits advance a row. Filtering the ordered union by bit $r$ recovers the entire sorted list $S_r$, so even a nonassociative state update consumes the same sequence. Each row/head retains its own 64-token partition boundaries, normalizer, reduction tree and gate. The proof permits the state and step to be finite-word programs. It assumes identical fetch results and step arithmetic. [Cross-row proofs](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean) · [Per-row FP16 kernel](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAQwenSparseFP16Attention.cuh#L438-L453)

A causal chain also has short tails. At frontier $P+r+1$, score only complete pools visible there. Emit that row’s zero to three tail tokens in chronological order. A token that is a tail now can belong to a complete, ranked pool later. The replay distinguishes singleton and quartet events and stages overlapping physical tokens once. The number of target rows can include a bonus row. Arbitrary sibling branches would require their own ancestry and visibility contract. [Single-request consumer](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpGraph.cpp#L948-L961) · [Verifier capacity](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/config/RuntimeConfig.h#L1377-L1396) · [Complete pools and tail](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L295-L342) · [Replay and descriptor construction](../qfn_kv_moonshot_experiments.py#L82)

For the indexer, stage a prepared 512-byte pool vector once, then evaluate each live, eligible row’s **own four dots** in its original arithmetic. Append to independent score arrays and apply the original tie-break. This removes repeated pool reads even if the winning sets are disjoint. Existing CUDA and ROCm grouped paths share KV across heads of one verifier row, as does the CPU head-span scheduler. ROCm also shares identity-selection prefill tiles across rows. Diverging learned selections require the membership mask. [Indexer row ownership](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L229-L257) · [CUDA head groups](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAQwenSparseAttention.cu#L135-L154) · [ROCm head groups](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseAttention.hip#L134-L162) · [CPU head spans](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/attention/CPUQwenSparseAttention.cpp#L447-L481) · [Identity prefill](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2197-L2236) · [Diverging sparse prefill](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2572-L2594)

**Sixteen-row ledger.** The chain starts at $262144-16$. Each row elects 512 quartets. Exactly 410/512 (80.078125%) of consecutive pools survive in this fixture. There are **8,192 pool visits, 2,021 unique pools**, 32,792 token visits with tails, and 8,084 distinct token positions. Adjacent overlap alone does not determine union size. For comparison, the pinned study reports median consecutive overlap of 65.9–84.2% on three initial histories. [Observed overlap and its scope](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-10/QFN_QSA_CERTIFIED_PRUNING_STUDY.md#L263-L274)

| Stream over 12 layers | Row-local bytes | Union bytes | Basis |
|---|---:|---:|---|
| Main K+V with construction | 805,896,192 (768.56 MiB) | 199,358,352 (190.12 MiB) | Union payload $8084\times24576$ B, 393,216 B of input IDs, and a write plus a read of 2,033 six-byte descriptors per layer |
| Prepared indexer K, full-bank convention | 6,144 MiB | 384 MiB | 16 full banks versus one bank |
| Prepared indexer K, actual causal lengths | 6,442,229,760 B (6,143.789 MiB) | 402,653,184 B (384 MiB) | $512\sum_r b(P+r+1)$ B/layer versus the largest visible bank |
| **Main + causal indexer** | **6,912.35 MiB** | **574.12 MiB** | **12.04×**, **91.69%** saved |
| **G6 issued main + causal indexer** | **7,680.91 MiB** | **574.12 MiB** | **13.38×** assuming one shared main load per physical token in the proposed schedule |

For equal-size pool payload $B_p$ and descriptor $B_m$, the simple union pass wins exactly when $|U|(B_p+B_m)<B_p\sum_r|S_r|$. Lean’s concrete example prices an eight-byte descriptor for full pools and proves a combined factor above twelve. The replay ledger separately prices tails, construction and both descriptor transfers. Its 512 B/index pool matches the pinned **one FP32 key head**. The script obtains that byte constant via an equivalent product of two 128-wide FP16 rows. Any additional score materialization, synchronization, occupancy loss or cache reuse belongs in a backend measurement. [Concrete Lean byte model](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L102) · [Replay byte model](../qfn_kv_moonshot_experiments.py#L284) · [Native index layout](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpBufferLayout.cpp#L57-L79)

**Exactness and control.** All $M=2,4,8,16$ rows in the 70/80/85/90% sweep retain identical FP32 outputs and index-score words. At $M=16$, the comparison covers **1,572,864 output bits** and **33,553,280 score bits** per overlap setting. The broad sweep expands two structured V lanes to 256 coordinates. A separate $M=2$ replay uses 256 dense V lanes and changes **0/196,608 bits**. Reversing the 80% row-0 pool list changes **6,147 bits** with identical membership. Qwen/SGLang IndexShare reuses the last accepted draft-extend selection, adds in-flight positions and avoids draft indexer invocations. That ranking is approximate relative to rerunning the moved query. K3 keeps every target election and its distinct arithmetic trace. [Qwen/SGLang IndexShare](https://www.lmsys.org/blog/2026-08-26-qwen-flash-next/) · [Dense and reversed controls](../qfn_kv_moonshot_experiments.py#L309)

## 2. Bit-exact retained prefill, cursor validity, forwarding ceilings and the CPU Q16_1 basis mismatch (K4)

**Producer traffic.** On the traced ROCm retained projection path, the producer materializes FP32 K and V. Its norm/append phase reads them, rewrites normalized, optionally rotated FP32 K, then performs the FP16 K/V ring stores. Direct production keeps the per-head reduction, FP32 projection and normalization roundpoints, rotary policy, final cast and slot mapping. Lean proves equality of the list of encoded byte arrays when the staged and fused calls use the same functions. Reassociation inside GEMM or RMSNorm needs its own word comparison. [Projection destinations](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L2805-L2816) · [Reads, K rewrite and native stores](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L2543-L2582) · [Cursor-advance phase](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L3018-L3019)

| Main producer stream | Staged B/token/layer | Direct B/token/layer | Staged → direct at 262K × 12 |
|---|---:|---:|---:|
| Write projected FP32 K and V | 4,096 | 0 | 12 → 0 GiB |
| Read projected FP32 K and V | 4,096 | 0 | 12 → 0 GiB |
| Rewrite prepared FP32 K | 2,048 | 0 | 6 → 0 GiB |
| Write final FP16 ring rows | 2,048 | 2,048 | 6 → 6 GiB |
| **Total** | **12,288** | **2,048** | **36 → 6 GiB, saving 30 GiB (83.33%)** |

**Initialization and conversion are separate line items.** `ROCmRingKVCache.cpp` allocates the whole K/V slab and calls `hipMemsetAsync` over it. A reader that depends only on the installed live prefix sees the same bytes for arbitrary backing as for zero backing. Write both planes and publish their validity before any reader can address them. At wrap or speculative truncation, apply that invariant in logical cursor order. A seven-slot replay starting from `0xa5` compares valid rows through wrap and gives **0/1,605,632 differing bits**. Omitting the dead clear saves **6 GiB of writes once per fresh set of rings**. The theorem’s premise covers every reader of those bytes, including export or restore when enabled. [ROCmRingKVCache.cpp, lines 642–678](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/kvcache/ROCmRingKVCache.cpp#L642-L678) · [Ring mapping](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseMath.h#L255-L280) · [Truncation on publication](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/mtp/MTPSpecKVPublisher.cpp#L102-L135) · [Wrap replay](../qfn_kv_moonshot_experiments.py#L424)

Two aligned conversion buffers each reserve $262144\times\max(2048,1024)=512$ MiB. A direct native producer and selected reader can eliminate **1 GiB of conversion workspace capacity** if every admitted user of those buffers has an alternative. The existing selected-attention admission correction explicitly retains full-context KV conversion and the independent predictor workspace. Its documented TP case shows that reducing an estimator charge need not reduce actual allocation. The 1 GiB capacity opportunity and the one-time clear have different units of use from the 30 GiB per cold prefill. [ROCm conversion geometry](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/kvcache/ROCmRingKVCache.cpp#L2737-L2750) · [Pair of requirements](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/kvcache/KVCacheWorkspaceContract.h#L84-L125) · [Scope of existing admission fix](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-11/QFN_SELECTED_ATTENTION_WORKSPACE_ADMISSION_20261108.md#L5-L16) · [Budget and actual allocation](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-11/QFN_SELECTED_ATTENTION_WORKSPACE_ADMISSION_20261108.md#L25-L37)

**Same-chunk forwarding.** In each aligned $B$-token chunk, row $r$ has at most $r+1$ same-chunk causal sources. Across $C/B$ chunks the tight ceiling is $(C/B)B(B+1)/2=C(B+1)/2$ visits. For the four tested widths, $B$ is divisible by four and at most 2,048. Choosing all visible local complete quartets plus the mandatory tail attains the ceiling, with older pools filling the budget as needed. The denominator is **535,164,928** selected visits per layer, or **13,152,213,270,528 B** for the FP16 trunk. The actual numerator depends on which pools win. [Causal counting proof](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L267) · [Selection contract](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L295-L342)

| Chunk $B$ | Maximum same-chunk bytes | Maximum share of all selected main reads |
|---:|---:|---:|
| 64 | 209,379,655,680 | 1.592% |
| 128 | 415,538,085,888 | 3.159% |
| 256 | 827,854,946,304 | 6.294% |
| 512 | 1,652,488,667,136 | 12.564% |

**Live CPU `q16_1` basis-mismatch bug.** The explicit `q16_1` selector with default-enabled `LLAMINAR_KV_ROTATION` creates a seed-42 full-head rotation. The generic FP32 append rotates both K and V before encoding. The selected graph returns before the dense attention consumer. Its sparse codec classifies only TQ4/TQ8 as rotated, so explicit Q16_1 can consume rotated K with an ordinary Q and accumulate rotated V without the inverse. The retained CPU one-row lowering declines a non-null rotation. CPU `auto` resolves to Q16_1 storage without entering the explicit-selector rotation guard. [InferenceRunnerFactory.cpp, lines 3337–3349](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/factory/InferenceRunnerFactory.cpp#L3337-L3349) · [Default setting](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/utils/DebugEnv.h#L4345-L4348) · [Rotation before packing](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/KVCacheAppendStage.cpp#L410-L426) · [Both operands](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/KVCacheAppendStage.cpp#L430-L437) · [Selected return](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen/QwenGraphBase.cpp#L5187-L5197) · [CPUQwenSparseNativeCodec.h, lines 101–113](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/attention/CPUQwenSparseNativeCodec.h#L101-L113) · [Native query basis predicate](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseMath.h#L194-L198) · [Query handling](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/attention/CPUQwenSparseExecution.h#L315-L339) · [PV basis handling](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/attention/CPUQwenSparseExecution.h#L410-L437) · [Retained path guard](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/qwen4exp/RetainedCPUMegakernelStages.cpp#L4519-L4527) · [AUTO resolution](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/config/RuntimeConfig.h#L293-L315)

For $R^\top R=I$, $(Rq)^\top(Rk)=q^\top k$ and $R^\top\sum_i w_i Rv_i=\sum_i w_i v_i$. Lean’s four-dimensional unit-vector witness has true logit 1, asymmetric logit $1/2$, and a changed V direction before quantization. The 256-dimensional source-traced replay uses $q=16e_{19}$, $k=\pm q$, $v=\pm4e_{67}$, gate $\sigma(0.75)$, and the seeded signed Hadamard transform. Its Q16_1 values round-trip exactly on this input. The asymmetric path has **max logit error 17, max gated error 2.5874, cosine 0.0625**. Symmetric Q rotation plus inverse V, and rotation off, both give **zero error and cosine 1.0000**. A consistent fix must carry the basis through Q and the weighted V output before the coordinatewise gate, or publish both banks in the ordinary basis. The path is present in the pinned source. The witness is a Python reproduction, with live-model logits unmeasured. [Forward and inverse transforms](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/rotation/ActivationRotation.h#L3-L16) · [Rotation proofs](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L192) · [Seed-42 witness](../qfn_kv_moonshot_experiments.py#L386)

## 3. Split RoPE-64 / NoPE-192 block-Hadamard compression and sharp-attention V dominance (K1 and K5)

**Transform and codec are separate operations.** Use $H_{64}=W_{64}/8$, where $W_{64}$ is the Sylvester sign matrix. Six stages replace pairs $(a,b)$ by $(a+b,a-b)$, followed by division by eight. $H_{64}^\top=H_{64}$ and $H_{64}^\top H_{64}=I$. A single-coordinate spike of amplitude $c$ becomes 64 entries of magnitude $|c|/8$. For Q and K take $T_K=\operatorname{diag}(I_{64},H_{64},H_{64},H_{64})$. For V take four independent $H_{64}$ blocks. Applying $T_K$ to both dot operands preserves the real logit. Each RoPE pair lies wholly in lanes 0..63, so $T_K$ commutes with RoPE at every position. Linearity permits inverse-transforming the weighted V sum once, before gating. These equalities describe the unquantized transform. [Split transforms and butterfly specification](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean) · [QFN RoPE lanes](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L257-L266)

The generated butterfly stores **0 B of rotation tables**. In Llaminar’s generic `TurboQuantRotation` implementation the orthogonal matrix comes from Gaussian QR. The GPU estimator prices a forward and transposed FP32 matrix, $2\times256^2\times4=$ **524,288 B = 512 KiB/head/layer**, or **12 MiB** for 24 head-layer pairs. This is a comparison of basis storage. The hybrid QFN FP16 baseline already stores zero rotation tables. Transform instructions, temporary registers and codec scales have separate costs. [TurboQuantRotation](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/turboquant/TurboQuantRotation.h#L3-L32) · [GPU rotation replicas](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/planning/KVCacheMemoryEstimator.cpp#L285-L325) · [Hybrid format boundary](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/planning/KVCacheMemoryEstimator.cpp#L398-L401)

**Matched 288-byte layouts.** Both codecs pack actual codes, with a binary16 scale for each group of 32 quantized coordinates. The experiment reconstructs K and V from the serialized records. The symmetric control applies $H_{64}$ to **all four K blocks after RoPE** and all four V blocks. Applying a butterfly inside the positional slab before RoPE would change that control. Only the split transform has the stated positional commutation guarantee. [Packing and decoding](../qfn_kv_moonshot_experiments.py#L493) · [Commutation and negative control](../qfn_kv_moonshot_experiments.py#L533)

| K / V layout | K codes + scales | V codes + scales | Total B/head |
|---|---:|---:|---:|
| FP16 | 512 B | 512 B | 1,024 |
| Symmetric 4/4 | $128+16=144$ B | $128+16=144$ B | **288** |
| Split 8/4/3, in order RoPE K / NoPE K / V | $64+96+16=176$ B | $96+16=112$ B | **288** |
| Split 8/4/2, capacity calculation | $64+96+16=176$ B | $64+16=80$ B | 256 |
| Split FP16/4/2, capacity calculation | $128+96+12=236$ B | $64+16=80$ B | 316 |

At 288 B/head the two KV owners take **576 B/token/layer**. The retained fraction is $9/32$, a **71.875% reduction (3.556×)**. The 12-layer main bank falls **6,144 → 1,728 MiB**. Including the unchanged prepared index gives **6,528 → 2,112 MiB**. Dense0 falls **512 → 144 MiB/hop**, or **4,096 → 1,152 MiB** over eight equal-length reads. A nominal FP16/4/2 calculation that counts only 288 B of codes misses 28 B of scales and reaches 1,896 MiB for the trunk. No residual refinement tier is included in any of these base-layout counts.

**Global deterministic error bound.** Fix a nonempty attention row and one output coordinate. Let $p=\operatorname{softmax}(z)$, $p'=\operatorname{softmax}(z')$, $y=\sum_i p_i v_i$ and $y'=\sum_i p'_i v'_i$. Let $\varepsilon_K$ bound the maximum **scaled-logit** change and $\varepsilon_V$ the maximum decoded value-coordinate change. For values in $[a,b]$, take $D=b-a$ and $R=\max_i|v_i-y|\le D$. Each perturbed numerator is at least $e^{-\varepsilon_K}$ times its original and the partition grows by at most $e^{\varepsilon_K}$. Thus $p'_i\ge e^{-2\varepsilon_K}p_i$. Removing that common floor leaves nonnegative mass $1-e^{-2\varepsilon_K}$. Centering the remaining sum at $y$ gives

$$
 |y'-y|
 \le (1-e^{-2\varepsilon_K})R+\varepsilon_V
 \le 2\varepsilon_K D+\varepsilon_V .
$$

The first coefficient saturates at one. The linear corollary holds at all perturbation sizes. Multiplying by the same sigmoid gate can only shrink the real-coordinate error. The theorem supplies a worst-case bound for each output coordinate. It places no distributional ordering on two equal-size codecs. [Softmax floor and diameter bounds](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L307)

**Why V determines the matched-byte result.** The fixture has 512 FP16 source tokens, amplified K channels, and V rows with planted peaks. It tunes six queries each to a largest softmax probability of 0.28 and 0.90. Both codecs see the same 12 queries and gates. RMS is computed across the 256 output coordinates and then pooled over the relevant queries. In the isolated-plane columns only the named plane is quantized. [Fixture and matched queries](../qfn_kv_moonshot_experiments.py#L554) · [Gated RMS and cancellation](../qfn_kv_moonshot_experiments.py#L603)

| 288 B/head | Medium RMS | Sharp RMS | Pooled RMS | K-only RMS | V-only RMS |
|---|---:|---:|---:|---:|---:|
| Symmetric block-$H_{64}$ INT4 | 0.02120 | **0.05123** | **0.03920** | 0.0112 | **0.0373** |
| Split 8/4/3 | 0.03410 | **0.10664** | **0.07916** | **0.0092** | 0.0787 |

Moving bits from V to positional K buys only 0.0020 K-only RMS and more than doubles V-only RMS. The asymmetric/symmetric ratio is **2.02× pooled**, and **2.08× on the sharp rows alone**. Across queries the aggregate absolute logit errors are at most 8.71% (symmetric) or 9.63% (split) of the sums of unsigned coordinate contributions. Signed errors in the 256-D dot cancel. Value errors enter directly as $\sum_i p_i\,\delta v_i$. The derivative of the ungated output coordinate with respect to $z_i$ is $p_i(v_i-y)$, so changing a dominant token’s already-saturated score can have little effect while changing its value moves the output directly.

Under centered, uncorrelated token errors with common variance $\sigma_V^2$, the weighted V variance is exactly $\sigma_V^2\sum_i p_i^2$. A token of mass $c$ supplies at least $c^2$ gain, **0.81** for the sharp fixture, reaching one at unit mass. Under the corresponding coordinate-noise model, K logit variance is $\|q\|_2^2\sigma_K^2/256$. A unit-RMS Q has gain one, a unit-norm Q has gain $1/256$. Lean’s additive MSE model says that doubling the V noise amplitude loses whenever the modeled K benefit is less than $3\sigma_V^2\sum_i p_i^2$. These are conditional mechanisms. The actual 2.02× ratio and the V-dominant ablations come from the serialized-codec replay. They do not require assuming the fixture has independent quantization errors. [Variance and MSE laws](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L364)

## 4. Certified V-on-demand across 12 GQA heads, traffic break-even and Dense0 (K2 and K5)

**Joint omission.** Score the selected keys first. For physical V tile $t$ and output coordinate $j$, keep a center $\mu_{tj}$ and an outward radius $r_{tj}$ covering all its values. For head $h$, write $m_{ht}=\sum_{i\in t}p_{hi}$ for its nonnegative mass. Replacing every omitted tile $t\in U$ by its center keeps the same denominator and gives

$$
 |\Delta y_{hj}|\ \le\ \sum_{t\in U}m_{ht}r_{tj}.
$$

Each sibling supplies a set $A_h$ certified **as a whole** against its tolerance. The permissible physical skip set is $U=\bigcap_{h=1}^{12} A_h$. Nonnegative mass and radius make the budget monotone under taking subsets. If every head’s enclosure lies in one output cell, the encoded result for every head agrees. Even one head needing a tile causes a physical V fetch. The same reasoning extends to all rows that share that fetch. [Pinned ROCm early V issue](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L1019-L1032) · [CPU QK-first then PV](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/attention/CPUQwenSparseExecution.h#L410-L437) · [Tile budget and consumer intersection](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L435)

**Which bits are certified.** The half-zero policy omits PV only if every consuming head’s actual running-anchor FP16 tile coefficients vanish. It still updates the FP32 denominator and applies the same rescaling. The cell policy uses a separately specified FP32 reduction tree, a fixed denominator, and the coordinatewise gate. Fetch tiles in descending mass-times-radius order until the intervals for the remaining centers fit BF16, FP16 or SingleQ8. For SingleQ8 each group of 32 must retain its FP32 scale word and all 32 signed codes as the group maximum varies. A scalar real bound alone cannot certify that joint encoder. The two policies are replayed against their respective full-V arithmetic. Across three regimes and 12 consumers, **0/755,712 bits differ**, including the scales. Pinned ROCm FA2 also has a tile-local exponent path, so transferring the half-zero certificate requires checking that path’s actual coefficients. [Two numerical policies](../qfn_kv_moonshot_experiments.py#L767) · [Scale-cell check](../qfn_kv_moonshot_experiments.py#L707) · [Pinned encoder](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L44-L68) · [Gated consumer](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L3063-L3104) · [FA2 exponent anchor](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2347-L2369)

With 32 physical tiles the formal divergent-head construction gives every head **28/32** individually skippable tiles. Twelve private hot pairs and one, two or four additional distinct local pairs leave just **6, 4 or 0** globally skippable tiles. In the numerical replay divergent BF16 goes from 28 for head 0 to **4** shared, divergent FP16 from 25 to **1**, and divergent SingleQ8 from 24 to **0**. In the correlated fixture, BF16 retains all 24 skips head 0 certified. Diffuse attention yields zero shared skips in every format. The construction shows what is possible at fixed per-head counts. The replay measures a format-specific instance. [Twelve-head construction](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L519) · [Numerical intersections](../qfn_kv_moonshot_experiments.py#L861)

**Exact break-even.** With $T$ tiles, $s$ joint skips and $k,v$ bytes per K,V tile, the full and selective reads are $T(k+v)$ and $Tk+(T-s)v+\mathrm{meta}+\mathrm{spill}$. The latter is strictly smaller exactly when **`meta + spill < skipped * vTileBytes`**. For one FP16 KV owner at $T=32$, each 64-token plane tile costs $64\times512=32{,}768$ B. Baseline reads are 2,097,152 B. Each cell summary costs $256\times2+2=514$ B. Four BF16 V skips save 131,072 B gross and 114,624 B after 16,448 B of metadata, or **5.47%**. A write and reload of one FP32 score per head and token costs $2\times12\times2048\times4=196{,}608$ B. Net saving becomes **−3.91%**, with **seven** shared skips needed for a strict win at that spill cost. [Traffic model](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L535) · [Break-even replay](../qfn_kv_moonshot_experiments.py#L924)

If $k=v>0$ and fraction $f$ of V is fetched, zero-overhead main traffic retains $(1+f)/2$ of baseline, **strictly above one half when $f>0$**. The maximum reduction factor is $2/(1+f)$, strictly below 2× whenever any V is read. At $f=0$ exactly one half remains. For $f=0.20$ or $0.05$, the often-quoted 5× or 20× V-only ratio becomes **1.67× or 1.90×** for main KV. Including the 32 MiB index scan alongside 4 MiB of selected main KV gives $36/[32+2(1+f)]$, only **1.047× or 1.056×** before overhead.

**Dense0 `blk.48`.** The eight sequential synthetic hops read both KV owners at a fixed 262K length. The fixture represents 4,096 physical 64-token tiles by 32 repeated classes. It scores the **decoded 8/4/3** K bank for each hop, with a signal from the preceding computation influencing the next query pattern. K2 here means only jointly zero FP16 PV coefficients with the full FP32-weight denominator. It needs no center/radius metadata. Its exactness is relative to that decoded codec’s full-V computation. The table prices the asymmetric record’s **176 B K and 112 B V**. The symmetric RMS control in section 3 has a different K/V byte split and would need its own skip experiment. [Dense0 fixture](../qfn_kv_moonshot_experiments.py#L938) · [Production dense attention](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpPredictorGraph.cpp#L99-L117)

| Eight hops, both owners | FP16, MiB | K1, MiB | K1 + K2 resident scores, MiB | Saved vs FP16 | K1 + K2 with spill, MiB |
|---|---:|---:|---:|---:|---:|
| Correlated | 4,096 | 1,152 | **785.61** | **80.82%** | 1,169.61 |
| Divergent | 4,096 | 1,152 | **1,082.87** | **73.56%** | 1,466.87 |
| Diffuse | 4,096 | 1,152 | **1,152.00** | **71.88%** | 1,536.00 |

Compression saves 2,944 MiB across eight hops before consulting any V certificate. With resident scores, all-head skipping saves a further 366.39 MiB on correlated heads, 69.13 MiB on divergent heads and zero on diffuse heads. The modeled score spill costs 384 MiB in every case, enough to make each two-pass result more expensive than compression alone.

## 5. Honest refutation and impossibility log

| Claim tested | Witness or bound | Surviving claim |
|---|---|---|
| 1. Spending extra bits on rotary K in 8/4/3 beats symmetric 4/4 on sharp attention. | At equal 288 B/head the sharp RMS is 0.10664 vs 0.05123. The asymmetric codec is **2.02× worse pooled** and 2.08× worse on sharp alone. Its K-only improvement is outweighed by its V-only error. | Split rotations commute with RoPE. Bit allocation still needs a measured output-error comparison. |
| 2. One head’s V skips transfer to a 12-head GQA owner. | With 28/32 skips per head the intersection can be 6/32, **4/32 or 0/32**. Divergent BF16 moves from 5.47% net saving to **−3.91%** after a score spill. | Intersect the joint certificates of every consumer and charge the additional reads and writes. |
| 3. Fetching 5–20% of V yields a 5–20× main-cache gain. | Mandatory K yields **$2/(1+f)<2$** for $f>0$ at equal plane sizes. Including the full index scan gives at most 1.056× in the stated examples. | The 5–20× factor describes V traffic in isolation. |
| 4. Same-chunk SRAM forwarding covers most selected prefill reads. | Even perfect local selection gives only **1.59%–12.56%** for aligned chunks of 64–512 at 262K. Earlier chunks supply the balance. | Forwarding is bounded by causality. Producer staging elimination independently saves 30 GiB. |
| 5. An unordered union preserves FP32 output bits. | Reversing the same pool set flips **6,147** bits in one gated output row. | A sorted union, filtered by membership with row-local partitioning and arithmetic, preserves the full row trace. |
| 6. Explicit CPU `q16_1` rotation is transparent to the selected consumer. | Seed 42 gives **cosine 0.0625**, logit error 17 and gated error 2.5874. Both basis-consistent controls have cosine 1 and zero error. | Symmetric orthogonal processing is exact over the reals. Native correctness requires a compatible writer, query and output basis. |

## 6. Complete one-to-one Lean 4 theorem traceability matrix

The two modules declare **54 public theorems (22 + 32)**. Each row links to the declaration itself. Accuracy / Soundness covers ordered equality, real identities and sufficient error bounds. Effectiveness / Dominance covers byte counts, achievable limits and conditional error tradeoffs. Counterexample marks an explicit construction falsifying a stronger claim. Quantities in the replay have a theorem here only to the extent specified in its statement.

### KVMTPCrossRowUnionAndPrefill (22)

| Public theorem | Category | Verified statement |
|---|---|---|
| [`unionOrder_filter_eq_rowOrder`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L51) | Accuracy / Soundness | Filtering the chronological union by row membership reproduces that row’s sorted pool list. |
| [`mtp_union_fold_exact`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L60) | Accuracy / Soundness | Every masked row state equals its independent ordered fold for arbitrary state, fetch and step functions. |
| [`mtp_indexer_multirow_exact`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L75) | Accuracy / Soundness | Every row’s tiled array equals the complete independent array of scores on the same ordered bank. |
| [`mtp_indexer_savings`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L90) | Effectiveness / Dominance | One shared index bank of $I$ bytes saves $(M-1)I$ over $M$ reads, using natural subtraction. |
| [`mtp_indexer_traffic_lt`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L94) | Effectiveness / Dominance | For $M\ge2$ rows and $I>0$ shared bank bytes, one read is strictly cheaper. |
| [`mtp_union_card_le`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L98) | Effectiveness / Dominance | Union cardinality is at most the sum of row-local cardinalities, including empty selections. |
| [`mtp_union_traffic_lt_iff`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L111) | Effectiveness / Dominance | A pass charging each distinct pool its payload and descriptor wins exactly when that total is below the independent payload sum. |
| [`qfn_mtp_traffic`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L121) | Effectiveness / Dominance | For 2,021 distinct pools, 8,192 visits and an eight-byte descriptor, full-pool reads improve by over 4× and the fixed-bank combined ledger by over 12×. |
| [`prefill_staging_fusion`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L146) | Accuracy / Soundness | Mapping projection, normalization and packing separately or per token gives identical ordered ring byte arrays. |
| [`qfn_prefill_staging_traffic`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L154) | Effectiveness / Dominance | The 12,288-to-2,048 B/token/layer rewrite removes exactly 32,212,254,720 B over the 262K trunk. |
| [`cursor_bounded_no_zero_init`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L167) | Accuracy / Soundness | Readers determined by installed live rows give the same result on cleared and arbitrary backing, including empty and full cursors. |
| [`cursor_init_write_savings`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L179) | Effectiveness / Dominance | Removing initialization of $C$ slots saves $C$ times the native row size in writes. |
| [`qfn_cursor_init_savings`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L183) | Effectiveness / Dominance | Eliding one initialization of twelve 262,144-slot FP16 rings saves 6,442,450,944 B. |
| [`orthogonal_kv_symmetric_exact`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L214) | Accuracy / Soundness | Column-orthogonal rotation preserves paired QK dots. The transpose decodes any weighted sum of rotated V. |
| [`hadamard4_orthogonal`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L232) | Accuracy / Soundness | The explicitly given normalized four-point Hadamard matrix has Gram matrix $I$. |
| [`asymmetric_hadamard_corrupts`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L241) | Counterexample | With the first basis vector, rotating K alone changes logit 1 to 1/2 and returning rotated V changes the output. Symmetric processing recovers both. |
| [`same_chunk_triangular`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L275) | Effectiveness / Dominance | The sum of the $r+1$ causal row ceilings in one width-$B$ chunk is $B(B+1)/2$. |
| [`maxTotalSelf_eq`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L283) | Effectiveness / Dominance | For $Q$ complete aligned chunks, the total same-chunk ceiling is $Q$ times the triangular number. |
| [`same_chunk_forwarding_tight`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L288) | Effectiveness / Dominance | The ceiling is the greatest attainable count over distinct causal source subsets. Taking each whole local prefix attains it. |
| [`qfn_selected_visit_bytes`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L303) | Effectiveness / Dominance | 535,164,928 selected visits at 24,576 B across the trunk total 13,152,213,270,528 B. |
| [`qfn_same_chunk_64`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L307) | Effectiveness / Dominance | At width 64 the maximum is 8,519,680 visits or 209,379,655,680 B, rounding to 1.592% of selected traffic. |
| [`qfn_same_chunk_512`](../MLResearch/KVMTPCrossRowUnionAndPrefill.lean#L316) | Effectiveness / Dominance | At width 512 the maximum is 67,239,936 visits or 1,652,488,667,136 B, rounding to 12.564%. |

### KVSplitHadamardAndGQAValueSkip (32)

| Public theorem | Category | Verified statement |
|---|---|---|
| [`splitKeyTransform_inner_eq`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L67) | Accuracy / Soundness | Applying the same orthogonal 64-wide transform to the three NoPE blocks of Q and K preserves their full dot. |
| [`splitKeyTransform_commutes_rope`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L74) | Accuracy / Soundness | Any block transform confined to NoPE commutes with arbitrary positional angles on the 32 RoPE pairs. |
| [`splitValTransform_linear_inv`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L79) | Accuracy / Soundness | Applying a symmetric orthogonal block map again decodes the weighted sum of transformed V blocks for arbitrary real weights. |
| [`nope_block_sparse_crest_collapse`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L88) | Effectiveness / Dominance | For a single spike of amplitude $c$, every output of a flat normalized block has magnitude $\lvert c\rvert/8$. |
| [`sylvester64_spec`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L107) | Accuracy / Soundness | The normalized order-64 Sylvester matrix is symmetric and orthogonal with every entry of magnitude $1/8$. |
| [`sylvester64_matrix_free`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L164) | Accuracy / Soundness | Six recursive butterfly stages followed by division by eight equal the specified dense matrix-vector map. |
| [`rotation_matrix_storage`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L178) | Effectiveness / Dominance | Generated, forward-plus-transpose dense, and 24-pair dense rotation tables occupy 0 B, 512 KiB and 12 MiB respectively. |
| [`packed_kv_traffic_capacity`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L191) | Effectiveness / Dominance | The scaled INT4 layout costs 288 B/head and 576 B/token/layer, retaining $9/32$ of FP16 and saving 71.875%. |
| [`trunk_kv_capacity`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L203) | Effectiveness / Dominance | Twelve 262K main banks fall from 6,144 to 1,728 MiB, saving 4,416 MiB. |
| [`dense0_predictor_dominance`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L210) | Effectiveness / Dominance | A 512 MiB predictor hop exceeds 432 MiB per target row. Packing gives 144 MiB/hop and saves 2,944 MiB over eight. |
| [`softmax_weight_floor`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L240) | Accuracy / Soundness | On a nonempty row with uniform logit error at most $\varepsilon$, $p'_i\ge e^{-2\varepsilon}p_i$ for each token. |
| [`softmax_weight_sandwich`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L260) | Accuracy / Soundness | Every new probability lies between $e^{-2\varepsilon}p_i$ and $e^{2\varepsilon}p_i$. |
| [`softmax_weight_l1_le`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L272) | Accuracy / Soundness | Probability-row L¹ distance is at most $2(1-e^{-2\varepsilon})\le4\varepsilon$. |
| [`softmax_kv_perturbation_floor_le`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L309) | Accuracy / Soundness | The actual centered value radius gives a global coordinate bound $(1-e^{-2\varepsilon_K})R+\varepsilon_V$. |
| [`softmax_kv_perturbation_le`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L329) | Accuracy / Soundness | The same hypotheses also imply the looser exponential bound $(e^{2\varepsilon_K}-1)R+\varepsilon_V$. |
| [`softmax_kv_perturbation_diameter_le`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L339) | Accuracy / Soundness | Values in $[a,b]$ give the saturating diameter bound and its upper bound $2\varepsilon_K(b-a)+\varepsilon_V$. |
| [`softmax_kv_perturbation_linear_le`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L357) | Accuracy / Soundness | The global linear diameter bound holds for any nonempty row and value interval. |
| [`uncorrelated_linear_variance`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L373) | Accuracy / Soundness | Diagonal common second moments give weighted noise second moment $\sigma^2\sum_i w_i^2$, equal to variance for centered errors. |
| [`sharp_attention_v_variance_law`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L390) | Effectiveness / Dominance | A token with $p_i\ge c\ge0$ forces $\sum_j p_j^2\ge c^2$. That gain multiplies V noise variance under the diagonal model. |
| [`sharp_attention_unit_gain`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L398) | Effectiveness / Dominance | A normalized nonnegative row with a unit-mass token has squared-weight gain exactly one. |
| [`scaled_logit_variance`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L409) | Accuracy / Soundness | At positive width $d$, diagonal coordinate noise gives scaled-logit second moment $\sigma_K^2\lVert q\rVert_2^2/d$. |
| [`qfn_logit_variance`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L418) | Accuracy / Soundness | At width 256, query squared norm 256 gives gain one and squared norm one gives gain $1/256$. |
| [`sharp_attention_mse_tradeoff`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L429) | Effectiveness / Dominance | Doubling V noise amplitude worsens the additive MSE exactly when the modeled key gain divided by $d$ is below $3\sigma_V^2\sum_i p_i^2$. |
| [`v_tile_center_omission_le`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L453) | Accuracy / Soundness | For any nonnegative weights, joint replacement by tile centers costs at most the sum of omitted masses times their radii. |
| [`mem_sharedSkip`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L482) | Accuracy / Soundness | A tile belongs to the physical skip set exactly when every sibling head admits it. |
| [`sharedSkip_eq_inf'`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L486) | Accuracy / Soundness | For a nonempty group, the shared skip set is the finite infimum of the individual sets. |
| [`gqa_intersection_le_min`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L492) | Effectiveness / Dominance | Shared skip cardinality cannot exceed the admissible count of any sibling head. |
| [`gqa_v_skip_intersection_sound`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L497) | Accuracy / Soundness | Nonnegative tile budgets certified for each head remain within every head’s tolerance after intersection. |
| [`gqa_v_skip_rounding_eq`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L509) | Accuracy / Soundness | If the encoder is constant throughout each head’s tolerance interval, the shared omission preserves its encoded output. |
| [`gqa_divergent_collapse_witness`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L527) | Counterexample | All 12 heads individually skip 28/32 tiles in three constructions whose physical intersections have cardinality 6, 4 and 0. |
| [`qk_first_v_skip_breakeven`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L545) | Effectiveness / Dominance | For a valid skip count, strict net byte savings are equivalent to metadata plus spill being less than skipped V bytes. |
| [`qk_first_equal_size_ceiling`](../MLResearch/KVSplitHadamardAndGQAValueSkip.lean#L555) | Effectiveness / Dominance | At equal positive plane sizes and zero overhead, retained traffic exceeds one half exactly when at least one V tile is fetched. |

## 7. Empirical verification and reproduction

From the repository root, run the standard-library experiment with Python 3.10 or newer and assertions enabled. The printed ratios use tightly packed logical bytes. The run uses synthetic keys, values and queries, replays encoded outputs, and ends only after checking its numerical and integer assertions. A second run matched all 82 lines (6,406 bytes) of the transcript below. An automated check matched the 54 matrix rows to their declaration lines and resolved each local link and pinned source range. [Experiment source](../qfn_kv_moonshot_experiments.py)

```sh
python3 qfn_kv_moonshot_experiments.py
```

```text
QFN KV-cache verification | synthetic fixtures | logical operand bytes

1  MTP cross-row union and indexer reuse
  overlap   M   pool visits / union   main MiB before / after   FP32 output flips / bits   score flips / bits
    0.70   2      1,024 /   666         96.07 /  62.61             0 /   196,608        0 /  4,194,048
    0.70   4      2,048 /   973        192.14 /  91.42             0 /   393,216        0 /  8,388,128
    0.70   8      4,096 / 1,581        384.28 / 148.59             0 /   786,432        0 / 16,776,384
    0.70  16      8,192 / 2,796        768.56 / 262.89             0 / 1,572,864        0 / 33,553,280
    0.80   2      1,024 /   614         96.07 /  57.73             0 /   196,608        0 /  4,194,048
    0.80   4      2,048 /   818        192.14 /  76.88             0 /   393,216        0 /  8,388,128
    0.80   8      4,096 / 1,224        384.28 / 115.08             0 /   786,432        0 / 16,776,384
    0.80  16      8,192 / 2,021        768.56 / 190.12             0 / 1,572,864        0 / 33,553,280
    0.85   2      1,024 /   589         96.07 /  55.38             0 /   196,608        0 /  4,194,048
    0.85   4      2,048 /   742        192.14 /  69.74             0 /   393,216        0 /  8,388,128
    0.85   8      4,096 / 1,049        384.28 /  98.65             0 /   786,432        0 / 16,776,384
    0.85  16      8,192 / 1,659        768.56 / 156.14             0 / 1,572,864        0 / 33,553,280
    0.90   2      1,024 /   563         96.07 /  52.94             0 /   196,608        0 /  4,194,048
    0.90   4      2,048 /   665        192.14 /  62.51             0 /   393,216        0 /  8,388,128
    0.90   8      4,096 /   867        384.28 /  81.57             0 /   786,432        0 / 16,776,384
    0.90  16      8,192 / 1,271        768.56 / 119.71             0 / 1,572,864        0 / 33,553,280
  M=16, 80% target (410/512 retained)   indexer MiB   6,144 full bank / 6,143.789 causal -> 384 shared   16x full bank
  Combined causal main + indexer   12.04x   91.69% saved   13.38x vs GPU G6
  Dense V, 2 rows x 12 heads x 256 lanes   0 / 196,608 bits differ
  Reversed pool order, row 0 at 80%   6,147 output bits differ

2  ROCm prefill at 262,144 tokens, 12 layers
  stream                     before GiB   after GiB    saved GiB
  projection and append            36           6           30  (83.33%)
  fresh ring zero-fill              6           0            6
  conversion capacity               1           0            1
  Staged vs fused, overwrite-before-read   0 / 1,605,632 valid ring bits differ
  Chunk B    max same-chunk bytes     total selected bytes     ceiling (rounded)
       64         209,379,655,680       13,152,213,270,528            1.592%
      128         415,538,085,888       13,152,213,270,528            3.159%
      256         827,854,946,304       13,152,213,270,528            6.294%
      512       1,652,488,667,136       13,152,213,270,528           12.564%
  CPU q16_1, seed 42       max logit error   max gated error     cosine
  asymmetric                          17.0            2.5874     0.0625
  symmetric                            0.0            0.0000     1.0000
  rotation off                         0.0            0.0000     1.0000

3  RoPE-64 / NoPE-192 compression and gated output RMS
  logical storage                    FP16 / dense matrices       packed / butterflies
  rotation bytes / head / layer                     524,288                          0
  trunk rotation matrices (MiB)                          12                          0
  K+V bytes / head                                    1,024                        288
  K+V bytes / token / layer                           2,048                        576
  trunk KV (MiB)                                      6,144                      1,728
  Dense0 KV / hop (MiB)                                 512                        144
  KV reduction   71.875%   3.556x
  H64 Gram = I exactly. Identity on the RoPE prefix commutes with RoPE.
  Codec (288 B/head)          medium      sharp     pooled     K-only     V-only   K signed/unsigned*
  symmetric H64 INT4         0.02120    0.05123    0.03920     0.0112     0.0373            8.71%
  split 8/4/3                0.03410    0.10664    0.07916     0.0092     0.0787            9.63%
  Split / symmetric pooled RMS   2.02x   max error <= 2*eps_K*D_V + eps_V on all 24 cases
  *Largest fraction across queries after cancellation in 256-D key dots. V error enters the weighted sum directly.

4  GQA certified V-on-demand, 12 consumers per KV owner
  regime        policy       head 0 / 32   all 12 / 32     read bytes     net save
  correlated    half-zero           23            23      1,343,488       35.94%
  correlated    BF16                24            24      1,327,168       36.72%
  correlated    FP16                24            23      1,359,936       35.15%
  correlated    SingleQ8            21            17      1,556,544       25.78%
  divergent     half-zero           26             1      2,064,384        1.56%
  divergent     BF16                28             4      1,982,528        5.47%
  divergent     FP16                25             1      2,080,832        0.78%
  divergent     SingleQ8            24             0      2,113,600       -0.78%
  diffuse       half-zero            0             0      2,097,152        0.00%
  diffuse       BF16                 0             0      2,113,600       -0.78%
  diffuse       FP16                 0             0      2,113,600       -0.78%
  diffuse       SingleQ8             0             0      2,113,600       -0.78%
  Half-zero and output-cell comparisons, including SingleQ8 scales   0 / 755,712 differing bits
  Divergent BF16   break-even spill 114,624 B   actual spill 196,608 B   net 5.47% -> -3.91%   needs 7 shared skips

Dense0 MTP predictor (blk.48), 8 sequential hops, both owners
  regime          FP16 MiB     K1 MiB    K1+K2 MiB     net save    with spill MiB
  correlated         4,096      1,152       785.61       80.82%          1,169.61
  divergent          4,096      1,152     1,082.87       73.56%          1,466.87
  diffuse            4,096      1,152     1,152.00       71.88%          1,536.00
  K1 uses split 8/4/3 and saves 71.88%. K2 skips only zero FP16 PV weights of the decoded codec.

PASS  All numerical and memory-ledger assertions passed.
```

### Paranoid Lean verification

Both modules were checked directly using the pinned Lean 4.34.1 compiler at trust level zero with warnings as errors and kernel checking enabled. A second pass inspected `#print axioms` for all 22 + 32 declarations. Their combined axiom set was `propext`, `Classical.choice` and `Quot.sound`. The following commands reproduce the module checks and print each theorem’s dependencies using the Lake environment. [Pinned toolchain](../lean-toolchain) · [Project options and pinned Mathlib](../lakefile.toml)

```sh
set -eu
for module in KVMTPCrossRowUnionAndPrefill KVSplitHadamardAndGQAValueSkip
do
  source_file="MLResearch/$module.lean"
  {
    cat "$source_file"
    awk -v ns="MLResearch.$module" '/^theorem / {print "#print axioms " ns "." $2}' "$source_file"
  } | lake env lean --trust=0 -DwarningAsError=true -Dwarn.sorry=true \
        -DautoImplicit=false -DrelaxedAutoImplicit=false -Ddebug.skipKernelTC=false \
        -Ddebug.proofAsSorry=false -Ddebug.byAsSorry=false --stdin
done
```

For a clean environment the first command below fetches the project’s pinned Mathlib imports. The remaining commands are the repository-wide build, linter, source/axiom audit and umbrella recheck. In the checkout used for this report, `MLResearch.lean` has no imports for these two new modules. The repository audit requires umbrella coverage of every module on disk. The direct checks above establish the two-module result independently of that integration step. [CI workflow](../.github/workflows/lean.yml) · [Umbrella imports](../MLResearch.lean) · [Audit driver](../scripts/Audit.lean)

```sh
find MLResearch.lean MLResearch -name '*.lean' -exec awk '/^import Mathlib/ {print $2}' {} + \
  | sort -u | xargs -r lake exe cache get
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true MLResearch.lean
```
