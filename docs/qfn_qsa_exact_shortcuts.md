# Exact zero-loss attention shortcuts and dead-work elimination for QFN

Batch 4 asks which Qwen sparse attention (QSA) operations can be removed while preserving the selected tokens, the attention state or the emitted payload. The reference is `llaminar/llaminar` on `qfn-megakernels` at `b175b9e5d2b7643b18d6664db358e2bd9be90da0`. QK denotes query–key scoring and PV the probability-weighted value update. Four Lean modules cover the mathematical contracts. The deterministic experiment supplies finite-word replays and logical work counts on synthetic inputs. Hardware traffic, occupancy and end-to-end latency require the implementation plan’s backend measurements. [Pinned Llaminar revision](https://github.com/llaminar/llaminar/tree/b175b9e5d2b7643b18d6664db358e2bd9be90da0) · [Implementation and qualification plan](qfn_qsa_llaminar_implementation_plan.md)

## Two-tier exactness contract

| Contract | Observable and comparison |
|---|---|
| **Tier 1 (Bit-Exact: 0 differing bits)** | Compare the named finite program or encoder on identical valid inputs. For ordered folds, fix the input words, partition, operation order and rounding behavior. For a rounding-cell certificate, enclose both programs and compare every observable output word. A certificate for a quantized consumer covers its whole encoded record. |
| **Tier 2 (Real-Exact: 0 real-arithmetic error)** | Compare the normalized softmax, or its explicitly reanchored numerator and denominator, over the reals. Anchor changes, regrouping and reordering can satisfy this contract while producing different FP32 words. Real inequalities below also serve as premises for Tier 1 certificates. |
| **Refuted / Falsified Claims** | A concrete word mismatch refutes universal bit parity. A failed work comparison records its fixture, unit and baseline. Section 5 distinguishes mathematical counterexamples from distributions on which an exact shortcut saves no work. |

## Executive scorecard

| Banked family | Exact observable | Quantitative result and pinned implementation site |
|---|---|---|
| [Dead work and scheduling](../MLResearch/QSAExactDeadWorkAndSchedule.lean) | Tier 1, selected IDs, stored scores and each head’s ordered fold | Projecting 2,051 dead rows at width 2,560 costs 5,376,573,440 dense-equivalent FLOPs. With chunk proofs, the crossing chunk at `p = 2048` has three. Balanced pool scans have ideal speedup up to $P$. Sharing FP16 KV in the fixed FP32 core reduces requested payload from 24 MiB to 2 MiB per group of 12 heads. [Chunk proof](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/local_execution/engine/ForwardExecutionEngineInternal.h#L569-L580) · [CPU row scheduling](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/attention/CPUQwenSparseAttention.cpp#L324-L339) · [GPU head ownership](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L805-L818) |
| [IEEE underflow and absorption](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean) | Tier 1 for running-anchor half weights and FP32 mass under the stated bounds | On 384 sharp-row tiles, a cutoff of −40 selects 0. The running-anchor certificates select 238 full skips (62.0%) or 307 PV skips (79.9%). At the pin, ROCm FA2 subtracts a tile-local maximum and has a nonzero witness below −40. [Contiguous FA2](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2347-L2369) · [Sparse FA2](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2737-L2762) |
| [Gated output rounding cells](../MLResearch/QSAExactQuantizedRoundingSkip.lean) | Tier 1, all output bits including the SingleQ8 scale | On sharp rows the joint certificate skips 63/96 tiles for SingleQ8, 74/96 for BF16 and 62/96 for FP16. Across regimes and references, 0/2,119,552 payload bits differ. [Retained gate](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L3063-L3104) · [32-coordinate encoder](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L44-L68) |
| [Lazy rescaling, shared prefixes and key fibres](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean) | Tier 2 for lazy anchors, Cascade merge and collapsed fibres. Tier 1 for tie elision, cached weights and ordered folds under their word contracts. | A maximizing first tile needs zero later rescales. Ordered prefix sharing saves 25.00%–92.03% of logical KV traffic with 0/1,488 changed FP32 words. On repeated effective keys, memoization saves 75% of QK and exp evaluations with 0/72 changed words. [FA2 rescaling](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2435-L2450) · [Ordered traversal](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2631-L2646) · [Fixed-core PV](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L893-L917) |

## 1. Bit-exact dead-work elimination and redundant-load removal

**Dead index-Q.** With prefix $p$, live chunk length $n$ and zero-based row $r$, the visible length is $v=p+r+1$. Every complete quartet wins while $\lfloor v/4\rfloor\le512$. Including the incomplete tail gives the chronological range $0,\ldots,v-1$ through $v=2051$. Replacing the index query on those rows leaves selection identical. Key preparation still feeds later ranked rows. The exact dead prefix is $R=\min(n,\max(0,2051-p))$. [Identity emitter](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L295-L303) · [Query demand](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/qwen4exp/Qwen4ExpSparseAttentionBuilder.cpp#L156-L168)

| Per sparse layer and projection participant | Work for $R$ dead rows | $H=2560$, $R=2051$ |
|---|---:|---:|
| Projection of four 128-coordinate heads, two FLOPs per MAC | $1024HR$ FLOPs | 5,376,573,440 FLOPs |
| Raw query write, preparation read, prepared query write | $3\cdot512\cdot4R$ bytes | 12,601,344 bytes |
| Squares, reduction adds, gain/normalization multiplies and rotary arithmetic | $4(128+127+256+192)R$ scalar operations | 5,767,412 prep ops |

The full count prices an `AllLive` invocation that actually projects those rows. The scheduler already proves whole early chunks `ProvenNoRanking`. At $p=2048,n=64$, only the first $R=3$ rows have dead index queries, saving at most 7,864,320 projection FLOPs and 18,432 buffer bytes. A GEMM tile may still issue the same instructions for its 61 live rows. Preserve valid-input checks, live-row reduction order and any required producer outputs on the specialized path. [Chunk construction](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/local_execution/engine/ForwardExecutionEngineInternal.h#L569-L580) · [Retained projection](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L2935-L2962) · [Preparation](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L88-L121)

**CPU pool sharding at $M=1$.** The ranking indexer distributes rows over workers. One live row therefore leaves one worker scanning all $B$ pools. Keep the four native dots, ReLUs, head sum and stored scale unchanged for each pool. Order entries by descending stored score and ascending original ID, merge shard top-512 lists and emit selected IDs chronologically. The longest balanced scan is $\lceil B/P\rceil$ pools for $P>0$. At $B=16{,}384$ and $P=8,16$ this gives 2,048 or 1,024 scores per worker, an ideal $P$-fold scoring speedup before bandwidth, barriers and merge. The cutoff-tie fixture has 0 differing IDs and 0 differing score bits for 1, 2, 4, 8 and 16 workers. [CPU score loop](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/attention/CPUQwenSparseAttention.cpp#L135-L149) · [CPU worksharing](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/attention/CPUQwenSparseAttention.cpp#L324-L339)

**GPU shared KV.** The fixed FP32 core assigns one row, query head and partition to a CTA. Twelve sibling query heads share a KV owner. Stage each selected FP16 K/V pair once and give each head its own original QK chain, reduction tree and ordered PV fold. For 2,048 tokens and 256 coordinates per plane, one owner supplies $2048\cdot256\cdot2\cdot2=2{,}097{,}152$ bytes (2 MiB). Twelve independent traversals request 24 MiB. The 12:1 replay changes 0 bits. These are logical payload reads, whose physical cost depends on caching and occupancy. [Head-to-KV mapping](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L805-L818) · [QK chain](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L859-L880) · [PV recurrence](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L893-L917)

**Identity validation and causal scores.** An immutable identity list has the same contents at every head. Across visible lengths 1–2,051, validating the four-byte IDs at 24 heads, validating once, and consuming a proved implicit range request **202,015,296 → 8,417,304 → 0 bytes**, respectively. The last case requires a private identity representation. A shared check of external data must still reject malformed IDs. For aligned 2,048-token prefill, 32 diagonal blocks of width 64 contain $32\cdot64\cdot63/2=64{,}512$ scores above the causal diagonal. They account for **64,512 / 2,162,688 = 2.98%** of issued QK pairs. The remaining 2,098,176 are visible. The FA2 kernel issues QK before applying each row’s count. [Head validation](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2201-L2218) · [QK issue](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2271-L2299) · [Causal mask](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2347-L2369)

**Two binary32 witnesses.** RN-even maps $1/\sqrt{128}$ to `0x3db504f3`. Multiplying adjacent scores `0x3fb504f7` and `0x3fb504f8` by this scale rounds both to `0x3e000003`. Give the smaller score the smaller ID at the selection boundary. The scaled tie elects it, while dropping the scale elects its rival. For three equal logits and values $(1,0,4)$, normalizing weights before CPU PV produces `0x3fd55556`. Deferring `/Z` until after PV produces `0x3fd55555`. Both real expressions equal $5/3$. [Stored scale](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L242-L256) · [Tie selection](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L304-L336) · [CPU normalization](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/attention/CPUQwenSparseExecution.h#L410-L416) · [CPU PV](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/attention/CPUQwenSparseExecution.h#L446-L455)

## 2. Binary16 underflow, binary32 denominator absorption and the ROCm local maximum

Let $g=z-m$ at the anchor used **before** conversion to FP16. The following boundaries use the exact exponential. For compiled subtraction, `expf` and scaling, apply the test to the actual conversion operand or an outward enclosure of it. RN denotes round-to-nearest, ties-to-even.

| Conversion | Exact zero condition for a nonnegative operand | Log gap |
|---|---|---|
| Gradual underflow, unscaled | $\exp(g)\le2^{-25}$ | $g\le-25\ln2$ (−17.32868, conservative −17.33) |
| Gradual underflow, classic $2^{-7}$ scaling | $2^{-7}\exp(g)\le2^{-25}$ | $g\le-18\ln2$ (−12.47665, conservative −12.48) |
| Flush subnormal results **after** RN | $\exp(g)<2^{-14}-2^{-25}$ | $g<\ln(2^{-14}-2^{-25})$ (−9.70455, conservative −9.71) |

At $2^{-25}$, even zero wins. Its next binary32 neighbor $2^{-25}+2^{-48}$ rounds to the minimum half subnormal $2^{-24}$. At the FTZ transition the tie rounds **up** to the minimum normal `0x0400`. The open interval below $-14\ln2$ already contains gaps that round to this word, including −9.7042 in the replay. Classic packing uses the scaled tile-local weight. [Classic CUDA packing](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/attention/CUDAQwenSparseFP16Attention.cuh#L593-L607) · [FA2 packing and FP32 sum](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2347-L2369)

**Full running-anchor skip.** Let $g=m_{\rm tile}-m_{\rm old}$, use the old anchor for every cold weight, and let $L$ be the stored FP32 denominator in binade $e\ge0$. A nonnegative incoming mass $\widehat D<2^{e-24}$ rounds away on addition to the grid word $L$. It suffices that $n\rho_{\rm sum}\rho_{\rm exp}\exp(g)<2^{-24}$, where the factors bound the evaluated mass from above. At $n=64$ and $g\le-31\ln2$, the ideal tile mass is at most $64\cdot2^{-31}=2^{-25}$. The **2× cushion** admits a product of error factors strictly below two. One exponential and six reduction levels each bounded by $1+2^{-22}$ satisfy $(1+2^{-22})^7<2$. At this gap the rounded half weights are zero as well. The full skip preserves the modeled denominator and gives zero PV for every finite real value. Word-level deployment must cover the exp error, rounding/flush mode and signed-zero behavior of the chosen PV update. [Underflow and absorption proofs](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean)

**Dominance depends on the anchor.** For the same list of gaps a larger threshold includes every eligible tile from a smaller threshold, with a strict gain when a gap lies between them. On the sharp running-anchor rows, −40 gives **0/384**, −21.5 gives **238/384 full skips (62.0%)**, and −17.33 gives **307/384 PV skips (79.9%)**. A PV-only skip still accumulates the FP32 denominator. With post-rounding FTZ the PV count is 360/384. These replays keep the running maximum fixed at the first hot tile. [Experiment](../qfn_qsa_exact_shortcuts_experiments.py)

**Why a whole ROCm tile survives.** Both pinned FA2 branches subtract $t=m_{\rm tile}$ from their logits before half conversion, so at least one valid winner has $\exp(t-t)=1$. For any proposed gap cutoff $-C$, the real model takes $t=-(\max(C,0)+1)$, old state $(M,L,O)=(0,64,0)$ and a singleton with $V=1$. Skipping gives zero and including the singleton gives positive output. Lean also proves binary32 denominator absorption and a **normal** output at −41. In the word replay, gaps −22 ($L=1$) and −41 ($L=64$) leave the respective denominators unchanged but give outputs `0x2f995a46` and `0x1ee6a405`, against skipped `0x00000000`. A **within-tile outlier** still rounds to zero when its own gap from $t$ is at most $-25\ln2$. Counting a V load as saved additionally requires that the decision precede its issue. [Contiguous cutoff and packing](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2347-L2369) · [Sparse cutoff and packing](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2737-L2762) · [Denominator update](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2435-L2450) · [Numerator restore](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2487-L2499)

## 3. Bit-identical output quantization and contractive-gate rounding cells

For $\sigma(g)=1/(1+e^{-g})$, the derivative factor $\sigma(g)(1-\sigma(g))$ is at most $1/4$, attaining that value at zero. Hence $\sigma$ is globally $1/4$-Lipschitz. At a fixed finite gate, $|\sigma(g)a-\sigma(g)a'|=\sigma(g)|a-a'|$, a strict contraction for unequal inputs. If the gate changes too, add $|a'|\,|g-g'|/4$ to $\sigma(g)|a-a'|$. [Gate and omission proofs](../MLResearch/QSAExactQuantizedRoundingSkip.lean)

For retained mass $Z_R>0$ and mean $y_R$, let disjoint omitted tiles have total mass $H\le W$ and coordinate deviations $|V_{i,d}-y_{R,d}|\le M_d$. The **joint** gated radius is

$$
\delta_d=\sigma(g_d)\frac{W}{Z_R+W}M_d,\qquad
W=\sum_t n_t\exp(\mathrm{peak}_t-A)
$$

for a common anchor $A$ and certified tile peaks. Test the whole omitted union against each coordinate’s remaining distance to the nearer rounding midpoint. A strict fit in every open BF16 or FP16 cell preserves the vector of encoded words. Use the actual lower and upper spacings at a binade edge. Include native accumulation, gating and conversion errors when certifying native outputs, and distinguish the two zero encodings. The retained kernel evaluates its gate as `av / (1 + __expf(-gv))`. [Retained gate and observable stores](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L3063-L3104)

**SingleQ8 requires two certificates.** First bound the change in the block maximum $a=\max_d |x_d|$ by the largest coordinate perturbation. In the model, keeping $a/127$ in one FP32 rounding cell preserves the **32-bit scale word**. For positive decoded scale, every normalized coordinate must also remain in its integer cell or clamped tail. Together these conditions preserve **all $D$ signed int8 codes and the scale word**. Equal codes alone can encode different outputs. The experiment uses one FP32 scale and 256 codes for the entire output vector. The pinned kernel uses 32-coordinate groups, stores the rounded product `amax * (1.f/127.f)` and rounds codes using `127.f/amax` followed by multiplication. A backend certificate must enclose those operations for each group, including the zero-block branch, and cover gated FP32 stores wherever observable. [Scale and code packing](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L44-L68) · [Gate and group indexing](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L3063-L3104) · [Projection consuming both arrays](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L3135-L3149)

**Cell widths and their limits.** At a shared center inside a normal binade, BF16 and FP16 symmetric half-ULPs exceed the FP32 half-ULP by **65,536×** and **8,192×**. Between the widths, a coarse-format certificate can succeed when the FP32 margin test fails. At arbitrary inputs the margin to a coarser boundary can be smaller. The BF16 and unit-scale Q8 witnesses straddle $257/256$ and $3/2$ by $2^{-28}$ on each side. Each pair fits inside one FP32 cell as real inputs to the encoders. The Q8 codes change from 1 to 2 at fixed scale one. [BF16 boundary witness](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L494 "fp32_cell_crosses_bf16_boundary") · [Q8 boundary witness](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L562 "fp32_cell_crosses_q8_boundary")

Three 2,048-token sharp rows give **65.62% SingleQ8**, **77.08% BF16** and **64.58% FP16** tile skips. The diffuse rows admit none. Each tested omission passes both the ideal-softmax and the modeled half-PV/FP32 program enclosures for its own reference, followed by the rounded gate. Single-tile and joint replays compare complete payloads with their respective full replays and find **0/2,119,552 differing payload bits**. [Experiment](../qfn_qsa_exact_shortcuts_experiments.py)

## 4. Lazy-anchor rescaling, max-first scheduling, ordered prefixes, Cascade and key fibres

**FlashAttention-4-style lazy anchor (Tier 2).** At finite anchor $A$ store $L_A=\sum_i e^{z_i-A}$ and $O_A=\sum_i e^{z_i-A}V_i$. Changing the anchor to $A'$ multiplies both sums by $e^{A-A'}$ and preserves $O/L$ exactly over the reals. Initialize at the first nonempty tile’s maximum. With $\tau>0$, rescale only if the next maximum exceeds $A+\tau$ strictly. Every new weight is at most $e^\tau$. For $\tau=8\ln2$ this is $256\le65504$. For $\tau=8$, $e^8<3^8=6561\le65504$. This gives FP16 overflow safety for the **real weight**. Lower-tail underflow, accumulation and compiled exponential error have separate bounds. [Lazy-anchor proofs](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean) · [FlashAttention-4](https://arxiv.org/abs/2603.05451)

For $T$ nonempty tiles and $W=\max_t m_t-m_{\rm first}$, the number $k$ of rescales after initialization satisfies $k\le\min(T-1,\lfloor W/\tau\rfloor)$ and **$k\tau<W$ whenever $k>0$**. Max-First sees the largest tile first and achieves the minimum, zero. Sink+Local-First also achieves zero when its first tile attains the global maximum. On the rising-max fixture the globally maximizing tile is visited **second** in that ordering, which gives one rescale at either slack. Ascending order gives six or four, against 31 eager rescales. The real coefficient identities hold in all four cases and 11 or 12 of the 12 FP32 output words change. [FA2 traversal order](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2631-L2646) · [Experiment](../qfn_qsa_exact_shortcuts_experiments.py)

**ROCm tie and cached factor (Tier 1).** On a later finite tile with $m_{\rm tile}=m_{\rm old}$, the rescale factor is one. When `expf(0)` returns the one word and multiplication by one preserves the live accumulator words, the original additions can consume those words directly. This removes **256 multiplies and one `expf` expression** per row/head at a tie, subject to the same denominator rounding. For a sinking tile, compute $b=\mathrm{expf}(t-M)$ once and reuse its identical word after PV. Keep the lift, the PV update and the restore in their original order. The saving is one repeated exponential expression. [Tie and sinking branches](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2435-L2450) · [Post-PV use](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2487-L2499) · [Sparse rescale](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2803-L2815) · [Sparse restore](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2842-L2847)

**Ordered prefix KV sharing (Tier 1) and Cascade (Tier 2).** Stage a common *selected* prefix once, advance each query’s own state in its original order, then fold each private suffix. With $B$ branches, $P$ common bytes and $U$ total private bytes, requested traffic drops from $BP+U$ to $P+U$. The fixture spans 2–32 branches and 50%–95% common prefixes, saving **25.00%–92.03%** with **0/1,488 changed FP32 output words**. For one query, Cascade instead summarizes disjoint prefix and suffix at $m_P,m_S$. At $m=\max(m_P,m_S)$ multiply each pair $(L_j,O_j)$ by $e^{m_j-m}$ and add. This gives exactly the concatenated real sums and output. The regrouped FP32 merge changed **1,197/1,488** output words. Each distinct query still needs its own prefix state. [Ordered selected IDs](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2631-L2646) · [Pinned partition merge](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/attention/ROCmQwenSparseFP16Attention.cuh#L2923-L2944)

**Key fibres.** Group selected tokens by identical effective keys and score inputs for this query. A fibre of size $k>0$, logit $s$ and value sum $V_F$ contributes $(k e^{s-A},e^{s-A}V_F)$. A representative with shifted logit $s+\ln k$ and mean value $V_F/k$ gives the same real result. For Tier 1, memoize identical score words and, at a common anchor, identical weight words. Replay them at every original position with its original value. On 160 tokens with 40 distinct keys, this avoids **75% of QK/exp evaluations** with **0/72 changed FP32 words**. Independently generated 4-bit keys were all distinct. Matching raw codes at different positions also requires matching their decoded and rotated keys and any additive score terms. [Key decoding and positional rotation](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseMath.h#L275-L303) · [Fixed partition weight and PV order](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/QwenSparseGPU.cuh#L893-L917)

## 5. Honest refutation and impossibility log

| Claim tested | Formal witness or measured failure |
|---|---|
| 1. A whole ROCm local-max tile can be dropped at −40 or −21.5. | Its winner enters PV with half weight one. Cold singletons at −41 and −22 yield normal FP32 output against skipped zero. The universal gap witness is over the reals. |
| 2. Post-rounding FTZ guarantees zero below $-14\ln2$. | The half midpoint $2^{-14}-2^{-25}$ rounds up to minimum normal. At −9.7042 the replay emits `0x0400`. |
| 3. Removing the positive indexer scale $1/\sqrt{128}$ preserves top-K. | Two ordered pre-scale words collide after scaling. Ascending ID resolves the tie and reverses the boundary winner. |
| 4. CPU can defer `/Z` through PV with FP32 parity. | For values $(1,0,4)$ and equal logits, the two orders give adjacent words `0x3fd55556` and `0x3fd55555`. |
| 5. An FP32 open-cell certificate always implies a direct BF16 or Q8 cell certificate on the same real inputs. | The FP32 cell around the BF16 midpoint $257/256$ and the one around the unit-scale Q8 threshold $3/2$ each contain inputs on opposite sides of the coarser boundary. |
| 6. E3 sequential-head or query-sorted slab early exit pays on the tested banks. | Both seeded top-512 searches return the correct IDs. Sequential heads save 0/12,288 dots (0.00%) on both banks. After charging incremental norm FMAs, the sorted slabs add **41.29%** on spherical keys and **40.98%** on clustered keys. |
| 7. E2 lazy/reordered runs preserve ascending eager FP32 words, and E4 independent 4-bit keys yield reusable fibres. | E2 changes 11/12 or 12/12 FP32 words. E4 finds **160/160** distinct independent full keys and saves **0%**. The repeated-key control saves 75%. |
| 8. Exact IEEE-754 tile skips (`>17.33`, `>21.5`, `>40.0`, `>81.33`) and `BF16`/`FP16`/`SingleQ8` rounding-cell skips eliminate material tiles on trained QFN. | On real trained `Qwen3.8-Flash-Next` (`L3, L23, L43`, `47,232` tiles/layer), post-QK-RMSNorm logit spread is only `16.9–24.9` median (`19.7–30.9` max): **`0.00%`** skip rate for all IEEE-754 thresholds and `BF16`/`FP16` rounding cells; even an oracle single-head `SingleQ8` test skips `2.6–13.9%` (`~0.0%` intersection across 6–12 shared GQA heads). [Empirical audit](qfn_empirical_trained_qfn_mi50_audit.md#21-track-4--track-38--exact-ieee-754-underflow-denominator-absorption--rounding-cell-tile-skips) |

## 6. Lean 4 theorem traceability matrix

Each row links to the public declaration in its module. The 51 + 28 + 35 + 22 rows cover 136 theorems. The accuracy categories identify the object of the proof, including real-valued bounds used to establish a final word equality. Work counts refer to the operation or byte model stated in the row.

### QSAExactDeadWorkAndSchedule

| Public theorem | Category | Statement |
|---|---|---|
| [`select_allLive_eq_range`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L39) | Accuracy / Bit-Exact | When $v\le K$, selection equals the canonical set of IDs below $v$ for every query, row and ranked selector. |
| [`lt_deadIndexRows_iff`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L46) | Effectiveness / Work Dominance | Exactly the in-chunk rows with $p+r+1\le K$ have $r<\min(n,K-p)$, with natural subtraction. |
| [`chunk_dead_rows_exact`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L52) | Accuracy / Bit-Exact | On any such dead row, a computed query and any replacement give the same selected set. |
| [`deadIndex_costs_exact`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L67) | Effectiveness / Work Dominance | Splitting $n$ into ranked and dead rows decomposes projection FLOPs, buffer bytes and prep ops exactly, with dead-row costs $1024H$, 6144 and 2812 per row. |
| [`deadIndexRows_pos_of_lt`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L77) | Effectiveness / Work Dominance | A nonempty chunk starting at $p<K$ has at least one dead row. |
| [`deadIndex_savings_pos`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L81) | Effectiveness / Work Dominance | For $H>0$, $n>0$ and $p<K$, all three modeled savings are strictly positive. |
| [`qfn_deadIndex`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L88) | Effectiveness / Work Dominance | All 2,051 early rows are dead. At $H=2560$ they account for 5,376,573,440 FLOPs, 12,601,344 bytes and 5,767,412 prep ops. The 64-row chunk at 2,048 has three dead rows. |
| [`shard_scores_eq`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L98) | Accuracy / Bit-Exact | If concatenated shards are the ordered range of $B$ IDs, mapping the same score function over them reproduces the entire serial score vector. |
| [`pool_lt_iff`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L111) | Accuracy / Bit-Exact | Strict pool priority prefers the greater score, then the smaller ID exactly when scores tie. |
| [`mergeBest_assoc`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L123) | Accuracy / Bit-Exact | Grouping three optional shard winners either way gives the same winner, including empty shards. |
| [`mergeBest_idem`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L128) | Accuracy / Bit-Exact | Merging an optional winner with itself returns it. |
| [`mergeBest_comm`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L132) | Accuracy / Bit-Exact | Swapping two optional winners leaves their merge unchanged. |
| [`shard_winners_eq`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L150) | Accuracy / Bit-Exact | From any incumbent, folding local winners equals scanning all concatenated shards. |
| [`topPools_append`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L196) | Accuracy / Bit-Exact | Merging two sorted top-$k$ summaries and taking $k$ equals the ordered top-$k$ of the concatenated inputs. |
| [`shard_topK_eq`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L210) | Accuracy / Bit-Exact | Taking the top-$k$ of all concatenated local top-$k$ lists gives the serial top-$k$. |
| [`shard_reductions_eq_of_perm`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L222) | Accuracy / Bit-Exact | Any shard partition whose concatenation permutes the serial entries preserves both the single winner and the ordered top-$k$ list. |
| [`shardWork_le_total`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L240) | Effectiveness / Work Dominance | For $P\ge1$, the ceiling load $\lceil B/P\rceil$ is at most $B$. |
| [`shardWork_lt_total`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L249) | Effectiveness / Work Dominance | With at least two workers and two pools, the ceiling load is strictly below $B$. |
| [`shardWork_covers`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L257) | Effectiveness / Work Dominance | For $P\ge1$, the capacity $P\lceil B/P\rceil$ covers all $B$ pools. |
| [`pool_schedule_exact`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L287) | Accuracy / Bit-Exact | The contiguous construction gives exactly $P>0$ shards of length at most $\lceil B/P\rceil$ and reproduces the ordered serial score vector. |
| [`qfn_shard_work`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L296) | Effectiveness / Work Dominance | For 16,384 pools the eight- and sixteen-worker loads are 2,048 and 1,024. For 65,536 pools they are 8,192 and 4,096. |
| [`coop_gqa_fold_eq_per_head`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L305) | Accuracy / Bit-Exact | Projecting the cooperative fold onto any head gives that head’s independent fold with the same initial state, tokens and step function. |
| [`shared_kv_bytes_lt`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L314) | Effectiveness / Work Dominance | A shared positive KV payload costs strictly fewer bytes than $g$ copies when $g\ge2$. |
| [`qfn_shared_kv_bytes`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L319) | Effectiveness / Work Dominance | One 2,048-token FP16 K/V payload is 2,097,152 bytes, twelve copies are 25,165,824, and sharing saves 23,068,672. |
| [`allLive_headTokens`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L328) | Accuracy / Bit-Exact | Every head’s all-live token list equals the ordered range of $v$ IDs. |
| [`shared_validation_eq`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L332) | Accuracy / Bit-Exact | On an all-live row a deterministic validator applied per head equals the constant function returning its result on the range. |
| [`implicit_validation_eq`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L339) | Accuracy / Bit-Exact | Every all-live head’s equality test against the implicit canonical range returns true. |
| [`validation_costs_exact`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L346) | Effectiveness / Work Dominance | For $H$ explicit copies the cost is $H$ times one validation, one costs $4v$ bytes, and zero copies cost zero. |
| [`shared_validation_bytes_lt`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L351) | Effectiveness / Work Dominance | For $H\ge2$ and $v>0$, a single validation reads strictly fewer bytes than $H$ copies. |
| [`twice_triangle`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L363) | Effectiveness / Work Dominance | Twice the sum of row lengths 1 through $n$ equals $n(n+1)$. |
| [`validation_sum`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L372) | Effectiveness / Work Dominance | Validating $c$ copies at every length 1 through $n$ reads exactly $2cn(n+1)$ bytes. |
| [`qfn_validation_sum`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L380) | Effectiveness / Work Dominance | At lengths 1 through 2,051, one and 24 validators read 8,417,304 and 202,015,296 bytes respectively. |
| [`tilePairs_eq`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L396) | Effectiveness / Work Dominance | Dense tiles of width $B$ on or below a $T$-tile diagonal evaluate $B^2T(T+1)/2$ pairs. |
| [`causalPairs_eq`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L404) | Effectiveness / Work Dominance | The $TB$ visible token positions yield $(TB)(TB+1)/2$ causal pairs including the diagonal. |
| [`deadCausalPairs_eq`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L410) | Effectiveness / Work Dominance | Strict upper triangles inside the diagonal tiles contain $TB(B-1)/2$ dead pairs, also covering zero-size tiles. |
| [`causalPairs_add_dead`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L423) | Effectiveness / Work Dominance | Visible pairs plus dead diagonal-tile pairs equal all evaluated pairs. |
| [`qfn_causal_counts`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L434) | Effectiveness / Work Dominance | For $B=64,T=32$, the 2,162,688 evaluated pairs split into 2,098,176 visible and 64,512 dead. |
| [`roundF32_of_interior`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L461) | Accuracy / Bit-Exact | On the specified normal binade grid, strict distance below half a quantum from grid index $n$ forces rounding to that point. |
| [`roundF32_midpoint`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L477) | Accuracy / Bit-Exact | At the midpoint below grid index $n$, rounding picks $n-1$ when $n$ is odd and $n$ otherwise. |
| [`index_scale_words`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L498) | Accuracy / Bit-Exact | Rationally decodes the input words `0x3fb504f7` and `0x3fb504f8`, scale `0x3db504f3` and result `0x3e000003`. |
| [`index_scale_sqrt_cell`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L505) | Accuracy / Bit-Exact | The real $1/\sqrt{128}$ lies in binade −4 and strictly within half a quantum of the decoded scale. |
| [`index_scale_is_rn`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L528) | Accuracy / Bit-Exact | Rounding $1/\sqrt{128}$ on that binary32 grid yields `0x3db504f3`. |
| [`index_scale_product_cells`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L539) | Accuracy / Bit-Exact | The inputs are strictly ordered, but both exact scaled products are in binade −3 and strictly inside the same rounded word’s cell. |
| [`index_scale_products_round`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L546) | Accuracy / Bit-Exact | Both scaled products round to binary32 `0x3e000003`. |
| [`index_scale_winner_reversal`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L555) | Counterexample / Impossibility | Assign the smaller input ID $i<j$. The unscaled winner is $j$ and the scaled winner is $i$. |
| [`pv_real_exact`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L564) | Accuracy / Real-Exact | For values $(1,0,4)$, weighting each by one third and dividing the sum by three both give $5/3$. |
| [`pv_words`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L569) | Accuracy / Bit-Exact | Rationally decodes the rounded third `0x3eaaaaab`, its quadruple `0x3faaaaab` and the two result words `0x3fd55556` and `0x3fd55555`. |
| [`pv_rounding_cells`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L575) | Accuracy / Bit-Exact | Locates $1/3$, five rounded thirds and $5/3$ in their binades and strictly inside the respective binary32 half-ULP cells. |
| [`pv_weight_products`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L583) | Accuracy / Bit-Exact | One third rounds to the stored weight, and multiplying that weight by one or four gives the exact corresponding binary32 result. |
| [`pv_one_ulp_divergence`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L590) | Counterexample / Impossibility | Early and deferred division give distinct words whose difference is exactly one binade-zero binary32 ULP. |
| [`pv_schedules_diverge`](../MLResearch/QSAExactDeadWorkAndSchedule.lean#L597) | Counterexample / Impossibility | The explicit rounded three-term PV recurrence differs from rounding the deferred quotient $(1+0+4)/3$. |

### QSAExactIEEEUnderflowAndAbsorption

| Public theorem | Category | Statement |
|---|---|---|
| [`roundF16Subnormal_eq_zero_iff`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L93) | Accuracy / Bit-Exact | On nonnegative inputs the RN-even half subnormal grid gives zero exactly for $x\le2^{-25}$. |
| [`roundF16SubnormalFTZ_eq_zero_iff`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L113) | Accuracy / Bit-Exact | After rounding and flushing half subnormal outputs, a nonnegative input gives zero exactly for $x<2^{-14}-2^{-25}$. |
| [`exp_le_subnormalTie16_of_gap`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L143) | Accuracy / Real-Exact | A gap $z-m\le-25\ln2$ implies $\exp(z-m)\le2^{-25}$. |
| [`runningAnchor_pv_zero_of_tile_gap`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L149) | Accuracy / Bit-Exact | If all logits are at most the tile peak and its gap to the running anchor is at most $-25\ln2$, every weight is in the half zero cell and the rounded-weight PV sum is zero for any real values. |
| [`exp_le_classic_subnormalTie16_of_gap`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L161) | Accuracy / Real-Exact | For $z-m\le-18\ln2$, the classic scaled exponential $2^{-7}\exp(z-m)$ is at most the half zero midpoint. |
| [`exp_lt_ftzTie16_of_gap`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L170) | Accuracy / Real-Exact | Below the strict FTZ log boundary the exponential is strictly below the minimum-normal rounding midpoint. |
| [`exp_roundF16_zero_cutoffs`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L176) | Accuracy / Bit-Exact | For an exact exponential, gradual-underflow zero is equivalent to $g\le-25\ln2$ and post-RN FTZ zero to $g<\ln(2^{-14}-2^{-25})$. |
| [`next_binary32_above_subnormalTie16`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L188) | Accuracy / Bit-Exact | The half zero midpoint rounds to zero, while $2^{-25}+2^{-48}$ is above it and rounds to the nonzero minimum subnormal. |
| [`ftz_neg14_log2_fails`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L212) | Counterexample / Impossibility | The FTZ midpoint and an operand strictly between it and minimum normal both round to minimum normal. The latter’s log is strictly below $-14\ln2$. |
| [`subnormalTie16_binary32_successor`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L256) | Accuracy / Bit-Exact | The point $2^{-25}+2^{-48}$ is on the binade −25 binary32 grid, and every grid point strictly above the midpoint is at least this large. |
| [`halfUlp32_ge_of_nonneg`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L283) | Accuracy / Real-Exact | For a nonnegative binade exponent $e$, the FP32 half-ULP $2^{e-24}$ is at least $2^{-24}$. |
| [`roundF32_add_eq_of_absorbed`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L289) | Accuracy / Bit-Exact | Adding a nonnegative increment strictly below the binade half-ULP to a denominator on its grid rounds back to that denominator. |
| [`full_tile_absorption_general`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L306) | Accuracy / Bit-Exact | If the $n$-token peak bound with exponential and sum error factors is below $2^{-24}$, the enclosed nonnegative mass is absorbed for $e\ge0$. For $n\ge2$ each exact weight is strictly below the half zero midpoint. |
| [`seven_error_factors_lt_two`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L338) | Accuracy / Real-Exact | Seven multiplicative factors of $1+2^{-22}$ have product strictly below two. |
| [`full_tile_absorption_n64`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L343) | Accuracy / Bit-Exact | At gap $\le-31\ln2$ with combined factor below two, the 64-token mass bound is below $2^{-24}$ and the unscaled peak exponential is at most the half zero midpoint. |
| [`full_tile_skip_n64`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L357) | Accuracy / Bit-Exact | Under the 64-token gap, grid and mass-envelope hypotheses, adding the computed mass preserves the denominator word and every rounded-weight PV sum is zero. |
| [`log_two_bounds`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L375) | Accuracy / Real-Exact | Proves the rational enclosure $0.69<\ln2<0.6932$. |
| [`decimal_gap_bounds`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L386) | Accuracy / Real-Exact | The decimals −21.5, −17.33 and −9.71 lie strictly below the respective full-skip, gradual PV and FTZ log thresholds. |
| [`strict_threshold_ordering`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L399) | Effectiveness / Work Dominance | Orders the thresholds strictly as $-40<-31\ln2<-25\ln2<-18\ln2<\ln(2^{-14}-2^{-25})$. |
| [`rocm_localMax_weight_one`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L414) | Accuracy / Real-Exact | A tile maximum at its own anchor has exact exponential weight $\exp(t-t)=1$. |
| [`rocm_localMax_wholeTile_skip_impossible`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L422) | Counterexample / Impossibility | For every real $C$, a singleton at $t=-(\max(C,0)+1)$ beats the proposed coldness test $t<-C$ yet gives positive real output from $(M,L,O)=(0,64,0)$ where skipping gives zero. |
| [`rocm_localMax_concrete_witnesses`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L431) | Counterexample / Impossibility | In that real model the cold singleton gives positive output at −22, at −23 below −22, and at −41 below −40. |
| [`rocm_neg41_denominator_absorbed`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L470) | Accuracy / Bit-Exact | At old mass 64, adding $e^{-41}$ rounds to 64 whether the exponential is exact or first rounded in binade −60. |
| [`rocm_neg41_output_normal`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L489) | Counterexample / Impossibility | $e^{-41}/64$ exceeds the smallest normal binary32. Its rounded value is in $[2^{-66},2^{-65}]$ and equals the rounded exponential divided by 64. |
| [`rocm_withinTile_outlier_zero`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L510) | Accuracy / Bit-Exact | A token at least $25\ln2$ below its own tile maximum has ideal exponential weight in the RN-even half zero cell. |
| [`skippedTiles_mono`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L521) | Effectiveness / Work Dominance | Raising an inclusive gap threshold can only enlarge the finite set of eligible tiles. |
| [`skippedTiles_card_strict_gt`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L528) | Effectiveness / Work Dominance | A tile with gap in $(a,b]$ makes the eligible count at $b$ strictly greater than at $a$. |
| [`skippedTiles_threshold_dominance`](../MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean#L538) | Effectiveness / Work Dominance | A gap in $(-40,-31\ln2]$ strictly improves the full-skip count over −40. A gap in $(-31\ln2,-25\ln2]$ makes the PV count strictly larger than both smaller-threshold counts. |

### QSAExactQuantizedRoundingSkip

| Public theorem | Category | Statement |
|---|---|---|
| [`sigmoid_pos`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L30) | Accuracy / Real-Exact | The real sigmoid is positive at every real gate input. |
| [`sigmoid_lt_one`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L35) | Accuracy / Real-Exact | Every real sigmoid value is strictly less than one. |
| [`sigmoid_deriv_bound`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L40) | Accuracy / Real-Exact | The logistic derivative factor $\sigma(g)(1-\sigma(g))$ is at most $1/4$. |
| [`sigmoid_lipschitz_quarter`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L85) | Accuracy / Real-Exact | The absolute change in sigmoid is at most one quarter of the absolute change in its argument. |
| [`gated_fixed_contraction`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L93) | Accuracy / Real-Exact | The absolute difference of two outputs at fixed gate equals $\sigma(g)$ times their ungated difference in magnitude. |
| [`gated_fixed_contraction_le`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L98) | Accuracy / Real-Exact | Applying the same gate never increases the absolute output difference. |
| [`gated_fixed_contraction_lt`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L104) | Accuracy / Real-Exact | For distinct attention values a fixed finite gate strictly reduces the absolute difference. |
| [`gated_joint_perturbation`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L110) | Accuracy / Real-Exact | Changing both attention and gate gives a bound of $\sigma(g)\lvert a-a'\rvert+\lvert a'\rvert\lvert g-g'\rvert/4$. |
| [`multiTile_omission_error_le`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L133) | Accuracy / Real-Exact | For disjoint retained and omitted sets with $Z_R>0$, nonnegative omitted mass $H$ and centered deviations bounded by $M$, restoring all omitted tokens moves the mean by at most $HM/(Z_R+H)$. |
| [`multiTile_omission_uniform_bound`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L157) | Accuracy / Real-Exact | With omitted absolute values bounded by $B$, the centered bound becomes $H(\lvert y_R\rvert+B)/(Z_R+H)$. |
| [`multiTile_omission_weight_upper`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L169) | Accuracy / Real-Exact | For $M\ge0$ and total omitted mass $H\le W$, the same mean displacement is at most $WM/(Z_R+W)$. |
| [`omitted_mass_le_tile_peaks`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L181) | Accuracy / Real-Exact | The union of disjoint tiles has mass at most the sum of their counts times their peak exponential at the common shift. |
| [`const_on_cell_of_lt_margin`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L213) | Accuracy / Bit-Exact | If the encoder is constant on an open interval, moving an interior point by less than its nearer-boundary distance preserves its word. |
| [`nearest_word_on_float_cell`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L221) | Accuracy / Bit-Exact | With other decoded words separated by the stated neighboring gaps, a candidate at least as near as the center must be the center word strictly between its midpoints. |
| [`float_cell_invariance`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L239) | Accuracy / Bit-Exact | In an asymmetric open rounding cell, a perturbation below the remaining margin stays in the cell and rounds like both the original value and its center. |
| [`gated_multiTile_error_le`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L283) | Accuracy / Real-Exact | The joint omission certificate bounds every gated coordinate by its gate times $WM_d/(Z_R+W)$. |
| [`gated_float_vector_skip_exact`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L293) | Accuracy / Bit-Exact | If each joint gated radius fits strictly in its coordinate’s certified cell, restoring the omitted union preserves the entire rounded vector. |
| [`abs_amax_sub_le`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L310) | Accuracy / Real-Exact | For positive dimension, a uniform coordinate change of at most $\delta$ changes the maximum absolute coordinate by at most $\delta$. |
| [`singleQ8_scale_word_exact`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L328) | Accuracy / Bit-Exact | A uniform perturbation preserves the rounded maximum-over-127 scale word when $\delta/127$ fits strictly in its constant-word cell. |
| [`roundInt_eq_of_mem`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L353) | Accuracy / Bit-Exact | A real input strictly between $k-1/2$ and $k+1/2$ rounds to integer $k$. |
| [`q8Code_pos_sat`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L364) | Accuracy / Bit-Exact | A normalized coordinate strictly above 126.5 emits the clamped code 127. |
| [`q8Code_neg_sat`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L372) | Accuracy / Bit-Exact | A normalized coordinate strictly below −126.5 emits the clamped code −127. |
| [`singleQ8_code_exact_of_same_scale`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L387) | Accuracy / Bit-Exact | At fixed positive scale, a bounded perturbation inside one integer cell or one clamped tail preserves the signed code. |
| [`singleQ8_full_payload_skip_exact`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L407) | Accuracy / Bit-Exact | A joint omission certificate that fixes the 32-bit scale word, with positive decoded scale and valid code cells in all $D>0$ coordinates, preserves the full scale-and-code record. |
| [`centered_binade_margin`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L430) | Accuracy / Real-Exact | At the center of a symmetric binade cell, the distance to its nearer boundary equals the half-ULP. |
| [`bf16_halfUlp_ratio_f32`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L435) | Effectiveness / Work Dominance | At the same exponent, precision-8 BF16 has 65,536 times the half-ULP of precision-24 FP32. |
| [`fp16_halfUlp_ratio_f32`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L441) | Effectiveness / Work Dominance | At the same exponent, precision-11 FP16 has 8,192 times the half-ULP of precision-24 FP32. |
| [`bf16_halfUlp_ratio_fp16`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L447) | Effectiveness / Work Dominance | At the same exponent, the BF16 half-ULP is eight times the FP16 half-ULP. |
| [`quantized_cert_dominates_f32`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L454) | Effectiveness / Work Dominance | At a common symmetric center, the nonnegative certified radii form strict inclusions from FP32 to FP16 to BF16. |
| [`float_word_exact_in_width_gap`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L471) | Accuracy / Bit-Exact | A radius strictly between the FP32 and coarser half-ULPs fails the centered FP32 margin test but guarantees the coarser word for any displacement within it under the coarse-cell contract. |
| [`strict_skip_set_iff`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L482) | Effectiveness / Work Dominance | Given pointwise ordered margins, skip-set inclusion is strict exactly when some candidate radius is at least its fine margin and strictly below its coarse margin. |
| [`fp32_cell_crosses_bf16_boundary`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L501) | Counterexample / Impossibility | The two reals $257/256\pm2^{-28}$ fit the FP32 margin test but cross the BF16 midpoint at $257/256$. |
| [`singleQ8_strict_skip_witness`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L514) | Effectiveness / Work Dominance | Two equally weighted singleton tiles with gate $1/2$ give a second-coordinate change exceeding the FP32 half-ULP at $5/4$ while preserving the complete modeled Q8 payload under the stated unit-scale cell. |
| [`fp32_cell_crosses_q8_boundary`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L569) | Counterexample / Impossibility | A displacement from $3/2-2^{-28}$ to $3/2+2^{-28}$ fits the FP32 margin but changes the unit-scale Q8 code from 1 to 2. |
| [`skipped_tile_work`](../MLResearch/QSAExactQuantizedRoundingSkip.lean#L587) | Effectiveness / Work Dominance | For disjoint kept and omitted tile sets, saved visits equal the omitted count, and saved value loads and PV FMAs equal the corresponding sums over omitted tiles. |

### QSAExactLazyRescaleAndPrefixShare

| Public theorem | Category | Statement |
|---|---|---|
| [`lazyRun_sums`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L111) | Accuracy / Real-Exact | After the first tile and any suffix, the stored denominator and numerator equal the full processed-token sums expressed at the current anchor. |
| [`lazyRun_denom_pos`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L129) | Accuracy / Real-Exact | A run beginning with a nonempty tile has strictly positive denominator for any slack. |
| [`lazyRun_exact_real_softmax`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L141) | Accuracy / Real-Exact | The ratio in the final lazy state equals the exact real softmax of all processed tokens. |
| [`lazyStep_exponent_le_tau`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L150) | Accuracy / Real-Exact | For $\tau\ge0$, each incoming token satisfies $z-A_{\rm new}\le\tau$ and its new weight is at most $e^\tau$. |
| [`fa4_tau_fp16_safe`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L165) | Accuracy / Real-Exact | $e^{8\ln2}=256\le65504$ and $e^8<3^8$ with $e^8\le65504$. |
| [`lazyRun_rescale_invariant`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L190) | Effectiveness / Work Dominance | The final anchor is at least the first maximum plus $k\tau$, strictly above it for $k>0$, and at most the maximum seen. The rescale count $k$ is at most the number of later tiles. |
| [`lazyRun_rescales_le`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L210) | Effectiveness / Work Dominance | For $\tau>0$ and first-to-maximum span $W\ge0$, $k\le\min(T-1,\lfloor W/\tau\rfloor)$, with $k\tau<W$ for $k>0$. The count beats $T-1$ if the floor does. |
| [`lazyRun_maxFirst_zero_rescales`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L227) | Effectiveness / Work Dominance | Starting at a tile whose maximum bounds every later maximum gives zero rescales for $\tau\ge0$. |
| [`rocm_tie_elision_exact`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L243) | Accuracy / Real-Exact | On equal maxima the exponential factor is one, so the real numerator and denominator updates reduce to adding local PV and mass. |
| [`rocm_tie_elision_words`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L251) | Accuracy / Bit-Exact | If the tie exponential is the one word and multiply-by-one preserves each live numerator and denominator word, the two word-level updates agree with tie elision. |
| [`rocm_cached_weight_exact`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L261) | Accuracy / Bit-Exact | Passing one evaluated weight to the denominator and numerator consumers equals evaluating the same function at the same input for each consumer. |
| [`rocm_elision_work`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L269) | Effectiveness / Work Dominance | A tie eliminates one zero-argument exponential and 256 unit-factor multiplies. Deduplicating the two equal sink arguments removes one exponential. |
| [`ordered_prefix_share_exact`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L287) | Accuracy / Bit-Exact | Each branch’s shared-prefix state followed by its private suffix fold equals that branch’s independent ordered fold of the concatenation. |
| [`ordered_prefix_share_traffic`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L305) | Effectiveness / Work Dominance | For $B$ consumers, $P$ prefix bytes and $U$ total suffix bytes, sharing saves $(B-1)P$ bytes with natural subtraction, strictly improving traffic for $B\ge2,P>0$. |
| [`ordered_prefix_share_percentage`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L320) | Effectiveness / Work Dominance | The rational savings percentage is $100(B-1)P/(BP+U)$, with natural subtraction in $B-1$. |
| [`ordered_prefix_share_percentages`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L328) | Effectiveness / Work Dominance | With positive common prefix and no private suffix, 2, 4, 8, 16 and 32 consumers save exactly 50%, 75%, 87.5%, 93.75% and 96.875%. |
| [`cascade_merge_exact_real`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L339) | Accuracy / Real-Exact | Reanchoring prefix and suffix summaries at the larger anchor and adding them gives the concatenated denominator, numerator and exact real softmax. |
| [`keyFibre_collapse_exact_real`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L369) | Accuracy / Real-Exact | For keys equal to their fibre representative, mass equals the sum of count times representative weight, and numerator equals the sum of representative weight times fibre value sum. |
| [`keyFibre_shifted_logit`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L389) | Accuracy / Real-Exact | For a nonempty fibre of size $k$, $k\exp(s-A)=\exp(s+\ln k-A)$. |
| [`keyFibre_ordered_memo_exact`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L400) | Accuracy / Bit-Exact | With correct cached representative scores and matching effective keys, both the mapped weight list and the original token-indexed state fold are identical in any specified order. |
| [`keyFibre_eval_savings`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L411) | Effectiveness / Work Dominance | Counting one evaluation per token or per representative gives $N$ versus $r$, saving $N-r$ calls (natural subtraction), positive exactly when $r<N$. |
| [`keyFibre_eval_savings_example`](../MLResearch/QSAExactLazyRescaleAndPrefixShare.lean#L419) | Effectiveness / Work Dominance | At $N=160$ and $r=40$, exactly 120 evaluations, or 75%, are saved. |

## 7. Empirical verification and reproduction

Run the deterministic standard-library experiment from the repository root with Python 3.10 or newer and assertions enabled. It checks rounded exponentials on its finite arguments, compares individual and joint omissions with full replays, and checks exact integer coefficients for real exponential sums. The 384-tile underflow panels use 12 rows per regime. The 96-tile output-encoding panels use three rows per regime, each with 32 tiles of 64 tokens. The early-exit experiment charges incremental norm work even when full-key norms are supplied. [Experiment source](../qfn_qsa_exact_shortcuts_experiments.py)

```sh
python3 qfn_qsa_exact_shortcuts_experiments.py
```

The complete stdout below includes the controls with zero skips and the FP32 mismatches from real-exact transformations.

```text

1  Dead index-Q work and redundant loads
  v <= 2051: 5,376,573,440 FLOPs  12,601,344 bytes  5,767,412 prep ops  |  p=2048, M=64: R=3
  Identity-list validation bytes   202,015,296 -> 8,417,304 -> 0
  Causal QK pairs   2,162,688 -> 2,098,176  (64,512, 2.98%)
  Index scale 3db504f3: 3fb504f7/3fb504f8 -> 3e000003, winner 1 -> 0
  CPU divide by Z   weighted 3fd55556   deferred 3fd55555
  M=1, 4096 pools, top-512     workers    differing IDs / score bits
                                     1                0 / 0
                                     2                0 / 0
                                     4                0 / 0
                                     8                0 / 0
                                    16                0 / 0
  GQA logical KV bytes   25,165,824 -> 2,097,152 (12x)  |  0 differing bits

2  Running-anchor FP16 weights and FP32 denominator
  Scale 1         boundary logits -17.328680038, -17.328678131 -> 0000, 0001
  Scale 0.0078125 boundary logits -12.476649284, -12.476648331 -> 0000, 0001
  Post-round FTZ   -9.7042 -> 0400   -9.71 -> 0000
  4096 adversarial 64-token tiles at -31 ln 2 / -21.5   0 mismatches
  ROCm local max     old Z         full y       skipped word    full word
             -22         1    2.78947e-10       00000000     2f995a46
             -41        64      2.442e-20       00000000     1ee6a405
  2048-token rows    tiles     -40 full     -21.5 full     -17.33 PV      -9.71 FTZ PV
  Sharp              384     0   0.0%   238  62.0%   307  79.9%   360  93.8%
  Medium             384     0   0.0%    71  18.5%   190  49.5%   360  93.8%
  Diffuse            384     0   0.0%     0   0.0%     0   0.0%   196  51.0%
  Full skips bypass PV and Z. PV skips still accumulate Z. All replay states matched.

3  Joint rounding-cell certificates after the FP32 sigmoid gate
  Each skipped tile must pass both ideal-softmax and native FP16-PV/FP32 enclosures.
  Regime    format     skipped/all tiles     single/joint replays   differing/checked bits
  Sharp     SingleQ8   63/96 ( 65.62%)          63/3              0/274,560
  Sharp     BF16       74/96 ( 77.08%)          74/3              0/630,784
  Sharp     FP16       62/96 ( 64.58%)          62/3              0/532,480
  Medium    SingleQ8   22/96 ( 22.92%)          22/3              0/104,000
  Medium    BF16       31/96 ( 32.29%)          31/3              0/278,528
  Medium    FP16       26/96 ( 27.08%)          26/3              0/237,568
  Diffuse   SingleQ8    0/96 (  0.00%)           0/3              0/12,480
  Diffuse   BF16        0/96 (  0.00%)           0/3              0/24,576
  Diffuse   FP16        0/96 (  0.00%)           0/3              0/24,576
  Complete payloads, including SingleQ8 scale words: 0/2,119,552 differing bits

4  Lazy-anchor rescaling, ordered sharing, Cascade and key fibres
  Order        slack     rescales / T-1    FP64 max |error|   FP32 words vs ascending
  ascending   8 ln 2       6 / 31            2.78e-16         11/12
  ascending   8            4 / 31            4.44e-16         12/12
  sink+local  8 ln 2       1 / 31            1.11e-15         12/12
  sink+local  8            1 / 31            1.11e-15         12/12
  Equal-max rescale elision   1 -> 0 calls, 0 differing state/output bits
  Shared-prefix logical KV load reduction (%)
  Branches         50%      65%      75%      85%      90%      95%
         2      25.000   32.500   37.500   42.500   45.000   47.500
         4      37.500   48.750   56.250   63.750   67.500   71.250
         8      43.750   56.875   65.625   74.375   78.750   83.125
        16      46.875   60.938   70.312   79.688   84.375   89.062
        32      48.438   62.969   72.656   82.344   87.188   92.031
  Ordered prefix 0/1488 differing FP32 words. Cascade: exact real coefficients, 1197/1488 differing FP32 words.
  Full decoded keys      distinct/N    QK/exp savings     differing FP32 words
  repeated 4-bit          40/160           75%                  0/72
  independent 4-bit      160/160            0%                  0/72

5  Four-head and query-sorted slab early exit (seeded top-512)
  Keys         head exits      saved head dots    slab dot FMAs saved    norm FMAs    net FMA change
  spherical     0/2048          0/12288 (0.00%)       132,992         782,432    +41.29%
  clustered     0/2048          0/12288 (0.00%)       136,928         781,440    +40.98%

PASS  All numerical witnesses, counterexamples and replay assertions passed.
```

### Paranoid Lean verification

From the repository root, fetch the pinned Mathlib imports, build with warnings treated as errors, run the Batteries linters and repository axiom/source audit, then recheck the umbrella module at trust level zero. [CI workflow](../.github/workflows/lean.yml) · [Build configuration](../lakefile.toml) · [Audit driver](../scripts/Audit.lean)

```sh
find MLResearch.lean MLResearch -name '*.lean' -exec awk '/^import Mathlib/ { print $2 }' {} + | sort -u | xargs -r lake exe cache get
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true MLResearch.lean
```
