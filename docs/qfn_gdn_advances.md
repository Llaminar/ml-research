# Gated DeltaNet advances for Qwen3.8-Flash-Next

## Overview and QFN GDN operator contract

For Qwen3.8-Flash-Next (QFN), reading out each chunk while its incoming state is resident cuts modeled recurrent-state traffic from **1,944 MiB to 216 MiB** per 512-token forward. The fused and staged WY replays agree on every output and final-state word. On the inverse test, the complete 64-term polynomial on coherent keys gives a maximum entry error of **1.12e9** under FP32 doubling, even though rational doubling solves the same system exactly. The implementation reference throughout is Llaminar at `b175b9e5d2b7643b18d6664db358e2bd9be90da0`. [Official QFN model](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [Experiment harness](../qfn_gdn_advances_experiments.py)

QFN has 48 main layers. Every fourth layer uses sparse attention, leaving **36 GDN layers**. Each GDN layer has 16 Q/K heads and 48 V heads of width 128. In converted GGUF order, V head $h$ uses Q and K from $h\bmod16$. Heads 0, 16 and 32 share both vectors while retaining individual values, gates and state. A width-four causal depthwise convolution with three saved input frames and SiLU acts on $2,048+2,048+6,144=10,240$ channels. Q and K use $x/\sqrt{\sum_i x_i^2+10^{-6}}$, with a further $1/\sqrt{128}$ on Q. [Published geometry](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpPublishedGeometry.h#L14-L16) · [GDN dimensions](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpConfig.cpp#L107-L121) · [Layer selection](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpConfig.cpp#L147-L155) · [Convolution](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L285-L295) · [Head order and normalization](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L320-L336)

For one value head write $S$ in logical $[k,v]$ order. With projected logits $a_t,b_t,z_t$ and the stored `ssm_a` coefficient, the reference computes

$$
\begin{aligned}
g_t &= \mathrm{ssm\_a}[h]\,\mathrm{softplus}(a_t+\mathrm{dt\_bias}[h]),&
\lambda_t &= \exp(g_t),& \beta_t &= \sigma(b_t),\\
D_t &= \lambda_t S_{t-1},&
r_t &= \beta_t(v_t-D_t^\top k_t),\\
S_t &= D_t+k_t r_t^\top,&
o_t &= S_t^\top q_t .
\end{aligned}
$$

The prediction reads the **decayed** state and the query reads the **updated** state. GGUF stores $-\exp(A_{\rm raw})$ in `ssm_a`. Per-head RMSNorm with learned gain and a coordinatewise **sigmoid** output gate precede projection. SingleQ8 is the default prepared activation for this projection. The persistent state is FP32. CUDA defaults to key-major storage and ROCm to value-major storage. The upstream Qwen3-Next-80B-A3B checkpoint has 16/32 K/V heads, contiguous Q/K repetition and a SiLU output gate. These differences determine which heads can reuse data and which output words a certificate must cover. [Stored coefficient](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/loaders/gguf_loader.py#L450-L464) · [QFN recurrence and readout](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/python/reference/qwen4exp.py#L334-L354) · [Layout policy](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/config/GDNRecurrenceStatePolicy.h#L25-L33) · [QFN gate and gain](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen35/Qwen35Graph.cpp#L1697-L1712) · [Activation default](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/GraphTypes.h#L187-L190) · [Qwen3-Next config](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json) · [Upstream recurrence](https://github.com/huggingface/transformers/blob/fbdb715c41eba47b8e507e3688f55a375be27b0e/src/transformers/models/qwen3_next/modeling_qwen3_next.py#L585-L631) · [Upstream gate](https://github.com/huggingface/transformers/blob/fbdb715c41eba47b8e507e3688f55a375be27b0e/src/transformers/models/qwen3_next/modeling_qwen3_next.py#L59-L80)

One $128\times128$ FP32 state occupies **65,536 B = 64 KiB/head**. Across the model, dense single-token GPU decode reads 108 MiB and writes 108 MiB, or **216 MiB/tok**. With dots accumulated from zero and two FLOPs per FMA, decay, prediction, update and readout cost $7d^2+2d=114,944$ useful FLOPs/head at $d=128$. Dividing by the 131,072 state bytes gives **0.877 FLOP/byte**. These counts exclude projections, convolution, gates outside the recurrence, cache effects and physical memory transactions. Grouped terminal-only execution can already keep a matrix resident across multiple rows. [CUDA initial load](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/gdn/CUDAGatedDeltaNetKernels.cu#L578-L599) · [Prediction and correction](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/gdn/CUDAGatedDeltaNetKernels.cu#L731-L761) · [Update and readout](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/gdn/CUDAGatedDeltaNetKernels.cu#L785-L808) · [Terminal store](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/gdn/CUDAGatedDeltaNetKernels.cu#L840-L852)

### Two-tier exactness contract

| Contract | Observable and conditions |
|---|---|
| **Tier 1 · Bit-exact** | Same input words, chunk partition, carry and readout functions, rounding points, FMA and reduction order, and subnormal behavior. Compare the entire named output and final state. For encoded readouts, compare the whole record, including its scale. A proof about abstract word arrays applies once the implementation realizes those functions. |
| **Tier 2 · Real-exact** | Equality of the specified state, correction or readout in exact arithmetic. Affine regrouping and triangular solves qualify here. Contraction and Lipschitz results are inequalities in this tier. Encoded parity follows only if a bound covering the finite programs fits inside the consumer's rounding cells. |
| **Evidence and units** | A Lean theorem quantifies over its stated hypotheses. A replay counts words on a seeded fixture. Byte and FMA ledgers count specific transfers or operations. GPU timings, physical HBM counters and trained-model quality were outside this experiment. |

## Executive scorecard

### Algorithmic and numerical results against upstream baselines

| Baseline | Contribution and measured boundary |
|---|---|
| FLA chunked WY and the Qwen3-Next recurrence | FLA already has a hierarchical intra-chunk solve with fused WY preparation and a chunk-ordered state carry. The streaming proof preserves a fixed finite WY program. The affine proof admits a parallel carry over exact scalars. At 4,096 chunks its full-width depth budget falls to 24 at 3.993× the serial carry FMAs for merges alone. [FLA intra-chunk solve](https://github.com/fla-org/flash-linear-attention/blob/de9f182aaa2cfcb6af854f76d9f831cd662d747a/fla/ops/gated_delta_rule/chunk_fwd_intra.py#L412-L532) · [FLA carry](https://github.com/fla-org/flash-linear-attention/blob/de9f182aaa2cfcb6af854f76d9f831cd662d747a/fla/ops/common/chunk_delta_h.py#L169-L218) |
| TreeWY | The published algorithm already solves on speculative trees and reconstructs the accepted state. The Lean result covers arbitrary topologically numbered parent maps, stacked initial projections, commit at any node and nilpotence at tree height. The 16-node FP32 chain changes 160/192 output words. [TreeWY](https://arxiv.org/abs/2608.20961) |
| Truncated Neumann and nilpotent doubling | The coherent-chain closed forms separate bounded inverse entries from exponentially large path counts in individual powers. A rounded four-row witness reaches the final inverse entry. The C64 experiment tests unblocked polynomials. Published variants also study blocked inversion, structured masks and residual correction. [Triangular inversion for delta-rule transformers](https://arxiv.org/abs/2605.21325) · [Masked Neumann with correction](https://arxiv.org/abs/2606.06034) |
| LeapQuant | Per-window quantization with buffered high-precision updates is prior work. Here the exact energy identity gives a conditional epoch error bound, a byte cost for the pending updates and a test for preserving a gated output's encoding. Periodic INT8 checkpoints reduce synthetic RMS state error. A decay-only bit allocation worsens worst-head output error 14.03×. [LeapQuant](https://arxiv.org/abs/2609.38166) |

### Llaminar fixes and audits at `b175b9e5`

| Pinned site | Consequence for QFN |
|---|---|
| ROCm retained WY prefill | From 192 live rows the admitted long path uses 64-row chunks with separate state propagation and readout. Removing their history stream saves **864 GiB** on 262,144 tokens in full 512-token forwards. [Constants](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNLayout.hip.inc#L72-L74) · [Dispatch and phase boundaries](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc#L3982-L4044) |
| ROCm Gram and output loops | Retained code shares unweighted K·K and Q·K across siblings. Strict K·K masking can still remove 96/2,112 scalar dots there. The standalone output multiply traverses the full chunk and can omit 2,016/4,096 products per value column. [Retained Gram scheduling](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc#L2553-L2577) · [Two-by-two accumulators](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc#L2625-L2641) · [Standalone output loop](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/gdn/ROCmGatedDeltaNetWYPrefill.hip.inc#L715-L746) |
| CUDA retained WY header | The in-place row solve admits a cross-warp sign reversal. Computing from a row snapshot and then publishing restores the specified word on the replay. The header was benchmarked separately. Production CUDA long prefill has a serial temporal loop. [Conflicting accesses](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.cuh#L536-L549) · [Production loop](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/gdn/CUDAGatedDeltaNetKernels.cu#L1263-L1292) · [Benchmark and wiring status](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md#L76-L93) |
| Compact GPU chain verifier and CPU epochs | At 16 nodes the compact verifier writes **213,056 B/head** to preserve acceptance choices. The modeled Tree-WY alternative writes **73,728 B/head** at Tier 2. CPU already batches queries against an FP32 checkpoint and flushes on its eight-position boundary. [Verifier layout](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/gdn/GDNDenseCompactSnapshots.h#L146-L156) · [CPU period](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/CPUGDNStateLayout.h#L62-L66) · [CPU checkpoint flush](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/gdn/CPUFixedEpochGDN.h#L594-L609) |

## 1. Zero-`S_hist` fused carry-readout, shared-K lower-triangular Gram and affine-monoid parallel scan

### Emit from the incoming state

For a prepared chunk $c$, let $S$ be its incoming matrix, $W_c$ the key-side solve, $U_c^0$ the value-side solve, $K_e$ the end-weighted transposed keys, $Q_0$ the queries weighted from the chunk start, $M_c$ the inclusive causal Q·K scores, and $\Lambda_c$ the full chunk decay. The real identities are

$$
U_c=U_c^0-W_c S,\qquad O_c=Q_0 S+M_c U_c,\qquad S'=\Lambda_c S+K_e U_c.
$$

Staged WY publishes $S$ to `S_hist`, updates the carry, then reloads $S$ for readout. Fusion emits $O_c$ while $S$ and $U_c$ are resident, before overwriting $S$ with $S'$. An induction on the chunk list preserves every ordered output and the final state for arbitrary deterministic carry and readout functions, even on arrays of machine words. In the replay, five 16-token chunks and a $12\times12$ state give **0/960 differing FP32 output words and 0/144 differing state words** against staged WY. A backend port must preserve its own dot accumulation and subtraction order. The separate comparison to token-serial recurrence uses FP64. [Streaming module](../MLResearch/GDNFusedWYAndParallelScan.lean) · [Replay](../qfn_gdn_advances_experiments.py#L241-L279) · [Pinned correction order](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/gdn/ROCmGatedDeltaNetWYPrefill.hip.inc#L481-L508)

For $K$ chunks and $s$ bytes per model-wide state, staged traffic is $(2+2K)s$ and fused traffic is $2s$. The two endpoints account for one initial read and one final write. Each saved incoming matrix otherwise adds one write and one read, including the first chunk.

| Full workload across 36 layers and 48 V heads | Staged | Fused | Saved |
|---|---:|---:|---:|
| One 512-token forward, eight chunks of 64 | 1,944 MiB | 216 MiB | 1,728 MiB |
| 262,144 tokens, 512 forwards | 972 GiB | 108 GiB | **864 GiB** |

The **9×** ratio covers recurrent-state payload only. The pinned retained ROCm writer and reader expose both transfers. Standalone ROCm also uses `S_hist`. Its separate dispatch has a limit of 24 request-heads for the prenormalized path, so a single unsharded 48-head QFN does not enter that gate. The CUDA WY header already combines output and carry within each chunk. [Retained history write](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc#L3098-L3117) · [Retained history read](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc#L3265-L3290) · [Standalone write](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/gdn/ROCmGatedDeltaNetWYPrefill.hip.inc#L443-L463) · [Standalone read](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/gdn/ROCmGatedDeltaNetWYPrefill.hip.inc#L641-L667) · [Standalone admission](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/gdn/ROCmGatedDeltaNet.h#L1010-L1033) · [CUDA fused readout and carry](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.cuh#L647-L693)

### Reuse the unweighted Gram, then apply the head's gate

For $j<i$, the strict coefficient is $\beta_i(\prod_{t=j+1}^i\lambda_t)(k_i^\top k_j)$. All three sibling V heads can gather the same raw K·K or Q·K dot from their Q/K head. Each sibling applies its own decays and $\beta$. The unit diagonal of $I+L$ is prescribed, so K·K needs only the strict lower triangle. The readout needs the Q·K diagonal as well.

| K·K baseline, one 64-token chunk per layer | Dot products | Scalar FMAs at width 128 |
|---|---:|---:|
| Full square per V head | $48\cdot64^2=196,608$ | 25,165,824 |
| Full square per Q/K head | $16\cdot64^2=65,536$ | 8,388,608 |
| Strict lower triangle per Q/K head | $16\cdot2,016=32,256$ | 4,128,768 |

The dense-to-shared-strict ratio is $128/21=$ **6.095×**. At the pin, retained ROCm already evaluates the Gram once per key head. Its 32-row tiles and active $2\times2$ groups evaluate $1,024+2(136)(4)=2,112$ K·K entries per full chunk/head. Exact strict masking removes 96 of those (4.55%). Standalone WY uses expanded heads and has its own triangular tile predicate. [Retained key-head ownership and mask](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc#L2553-L2577) · [Joint K·K and Q·K](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc#L2628-L2651) · [Per-V-head gather and gates](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc#L2682-L2705) · [Standalone Gram](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/gdn/ROCmGatedDeltaNetWYPrefill.hip.inc#L143-L182)

A different saving comes from $M_cU_c$. Row $i$ uses $j\le i$, hence 2,080 products contribute per value column and **2,016/4,096 = 49.21875%** occupy the dead upper triangle in a full-width multiply. This is the standalone loop's scalar baseline. Retained output already skips whole tiles above the diagonal. With ten complete $16\times16$ lower tiles the ledger is 2,560 slots, 480 above the inclusive triangle, or 544 beyond the strict triangle for a K·K solve. The prefix identity is algebraic. Word parity for eliding zero FMAs requires the surviving accumulation order and a finite-word contract covering signed zeros. [Standalone multiply](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/gdn/ROCmGatedDeltaNetWYPrefill.hip.inc#L730-L746) · [Retained tile predicate](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc#L3340-L3357)

### How much parallelism costs

The chunk defines $S\mapsto A_cS+B_c$ with $A_c=\Lambda_c I-K_eW_c$ and $B_c=K_eU_c^0$. Composition in time order is $(A_2,B_2)\circ(A_1,B_1)=(A_2A_1,A_2B_1+B_2)$, with identity $(I,0)$. Matrix distributivity and associativity give a monoid over any ring. Splitting a stream anywhere and composing the prefix summaries recovers the sequential state in Tier 2. The eight-way prefix replay agrees with serial FP64 endpoints to $1.11\times10^{-16}$.

| Schedule at 4,096 chunks ($C=64$, $d=128$) | Depth or work included |
|---|---|
| Serial chunk carry | Depth 4,096. Two rectangular products cost $2Cd^2=2,097,152$ FMAs/chunk, or 8,589,934,592 in total. |
| Full-width inclusive Brent–Kung | Depth budget **24**, with 12 up and 11 nonempty down rounds. For $N=2^s$, $2N-s-2$ merges give 8,178 at $s=12$. Two square products per merge cost $2d^3$ FMAs, totaling 34,301,018,112 or **3.993×** serial carry. This counts merges with leaf maps supplied. |
| Eight partitions of 512 chunks | One partition starts with $S_0$. The others form summaries. The boundary network needs four transition products and eleven injection products. The harness charges preparation and merges at **1.877×** sequential carry work. Charging output replay gives **2.078×** sequential carry-plus-readout work. |

These schedules answer different resource questions. The 24-stage budget assumes full width. The eight-partition calculation includes serial work inside each partition. Even with the full-width leaf maps supplied, the carry-only time model $\mathrm{FMAs}/\mathrm{rate}$ favors the scan only above $4089/1024$ times the serial effective rate. Launch cost, occupancy and actual rates require device measurements. [Scan construction and work model](../qfn_gdn_advances_experiments.py#L353-L410)

## 2. Generalized Tree-WY, the coherent-key stability dichotomy and the CUDA row-33 fix

### One triangular solve for arbitrary prefix trees

Number nodes so that every parent precedes its child. Let $x\prec u$ denote a strict ancestor, $x\preceq u$ include $u$, $d_{xu}$ be the product of decays on $(x,u]$, and $a_u$ the full root-to-$u$ decay. Define $L_{ux}=\beta_u d_{xu} k_u^\top k_x$ on strict ancestors and zero elsewhere. Stack all key and query rows in one product $\begin{bmatrix}K\\Q\end{bmatrix}S_0$. With $U_u$ the value-sized correction at $u$, the tree equations are

$$
\begin{aligned}
U_u+\sum_{x\prec u}L_{ux}U_x
  &=\beta_u(v_u-a_u S_0^\top k_u),\\
o_u &=a_u S_0^\top q_u+\sum_{x\preceq u}d_{xu}(q_u^\top k_x)U_x,\\
S_u &=a_u S_0+\sum_{x\preceq u}d_{xu}k_x U_x^\top .
\end{aligned}
$$

A forward solve gives every $U_u$ without forming intermediate dense states. Only corrections on the chosen path enter the committed matrix. This holds for any accepted node, branching factor and topological numbering. Each nonzero factor of $L$ traverses a strict ancestor edge, so $L^H=0$ when every inclusive path has at most $H$ nodes. The harness checks all nodes on a balanced four-way tree, a long neck with fanout, and a chain (heights 4, 8, 16). Rational residual, output and commit differences are zero. Maximum FP64 commit error is $2.22\times10^{-16}$. On the chain, **160/192 FP32 output words** and **1,742/2,304 commit words** differ from the serial recurrence. [Tree-WY module](../MLResearch/GDNTreeWYAndBlockInverse.lean) · [Tree and commit replay](../qfn_gdn_advances_experiments.py#L413-L469) · [TreeWY paper](https://arxiv.org/abs/2608.20961)

| Writes per head, 16-node chain at QFN width | What is written | Bytes |
|---|---|---:|
| Tree-WY | Sixteen 128-word pseudo-values and one dense committed matrix | **73,728** |
| Llaminar compact verifier | Initial checkpoint, two eight-row checkpoints, sixteen $(k,r,\lambda)$ records of 1,028 live bytes | **213,056** |
| Dense post-node snapshots | Sixteen dense matrices | **1,048,576** |

The ledger assumes keys, gates and $S_0$ remain available to Tree-WY. It charges one dense commit there. For Llaminar it counts forward retention writes, excluding headers, record padding and subsequent acceptance traffic. The compact layout aligns its 257-word records to 272 words (1,088 B stride) and replays up to seven updates from the selected checkpoint. Storing the actual rounded correction matters for that finite program. Tier 2 Tree-WY saves 139,328 B against this chain verifier under these accounting rules. [Checkpoint interval and alignment](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/gdn/GDNDenseCompactSnapshots.h#L108-L113) · [Verifier layout](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/gdn/GDNDenseCompactSnapshots.h#L146-L156) · [Checkpoint and record selection](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/gdn/GDNDenseCompactSnapshots.h#L199-L223) · [Accepted checkpoint](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/gdn/CUDADenseCompactSnapshots.cuh#L225-L233) · [Ordered record replay](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/gdn/CUDADenseCompactSnapshots.cuh#L258-L285)

### Block inversion and the coherent-key stability dichotomy

Over any ring, with two-sided diagonal inverses,

$$
\begin{pmatrix}A&0\\F&D\end{pmatrix}^{-1}
=\begin{pmatrix}A^{-1}&0\\-D^{-1}FA^{-1}&D^{-1}\end{pmatrix}.
$$

Retained ROCm uses four 16-row triangular solves, two merges to width 32, then a pair-padded merge to 64. The schedule costs $4\binom{16}{3}+2(16^2)(17)+32^2(34)=$ **45,760 scalar FMAs**. In exact arithmetic the alternative $(I-L)(I+L^2)(I+L^4)\cdots(I+L^{32})$ is also an inverse when $L^{64}=0$. Multiplication by $I+L$ telescopes to $I-L^{64}$. The unblocked doubling schedule costs **264,765 FMAs**. Tokamax's GDN source uses Schur block-doubling, a different evaluation of the triangular inverse. [Retained hierarchical solve](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc#L2796-L2893) · [Tokamax GDN implementation](https://raw.githubusercontent.com/openxla/tokamax/main/tokamax/_src/ops/causal_conv1d_gated_delta_rule/compute_gdn.py)

**Coherent-key stability dichotomy.** For identical unit keys, constant gate $\beta$ and decay $\lambda$, write $n=i-j>0$. Then $L_{ij}=\beta\lambda^n$. The strictly lower entries of the exact inverse and of the positive powers satisfy

$$
[(I+L)^{-1}]_{ij}=-\beta\lambda^n(1-\beta)^{n-1},\qquad
(L^m)_{ij}=\beta^m\lambda^n\binom{n-1}{m-1}\quad(1\le m\le n).
$$

The inverse has ones on the diagonal. Its strict lower entries stay in **$[-1,0]$** for $0\le\beta,\lambda\le1$. The power counts all choices of $m-1$ intermediate indices and vanishes for $m>n$. At $(i,j,m)=(63,0,32)$, the path multiplicity is **$\binom{62}{31}=465{,}428{,}353{,}255{,}261{,}088$**. For $\beta=0.9,\lambda=0.99$ the power entry exceeds $10^{15}$ and lies **more than 231,000,000** in absolute distance from *every* finite binary32 number, on a grid of spacing $2^{29}$ in its binade. This is a storage lower bound for an intermediate term. A separate final-entry proof with exactly representable $\beta=8191/8192$, $\lambda=1$ gives numerators $0,-16384,-8191$ over $8192^3$ for complete four-term Neumann, doubling and the block row solve respectively. The exact numerator is $-8191$.

| C64 inverse schedule | Scalar FMAs | Isotropic max error | Coherent max error |
|---|---:|---:|---:|
| Hierarchical block | 45,760 | 3.4344e−8 | **1.0662e−7** |
| Four-term Neumann | 81,375 | 0.015411 | **705.48** |
| Eight-term Neumann | 221,914 | 0.000126 | **1.3937e7** |
| Full 64-term doubling | 264,765 | 5.3016e−8 | **1.1209e9** |

Here the coherent keys are *nearly* parallel, made by adding a 0.01-scaled random direction to a common direction and renormalizing. Each method in a column receives the **same rounded $L$**. Errors are maximum absolute inverse-entry differences from an FP64 forward solve. Exact rational doubling on that very FP32 input equals exact forward substitution. Truncation already fails in real arithmetic on the ideal coherent chain. The complete polynomial fails in FP32 because its rounded terms lose the cancellation that recovers the bounded inverse. The block result of roughly $1.07\times10^{-7}$ is a fixture result. [Common-input inverse experiment](../qfn_gdn_advances_experiments.py#L542-L618)

### The live row-33 dependency in the CUDA WY header

At zero-based row $i=33$, threads 0–31 and thread 32 belong to different warps. For each $j<i$, the thread starts from $-r_j$, reads original row entries $r_p=\mathrm{mat}[i,p]$ for $j<p<i$, and accumulates against already solved entries $V_{pj}$. Thread 32's sum is just $-r_{32}$. If it publishes first, any earlier column still reading $r_{32}$ sees its negation. The CTA barrier at line 548 occurs after the write at line 546. For this interleaving the exact difference for $j<32$ is

$$
\operatorname{raced}(j)-\operatorname{spec}(j)=2r_{32}V_{32j}.
$$

A nonzero product is precisely the condition for an error in that column under the modeled schedule. The rational witness has $r_{32}=3/4,\ V_{32,0}=-3/8$ and gives $+9/32$ versus $-9/32$. The FP32 GDN fixture uses $r_{32}=\mathrm{RN}_{32}(0.75/\sqrt{2})$ and $V_{32,0}=-r_{32}$. Column 0 flips **+0.28124997 → −0.28124997** (`0x3e8fffff` → `0xbe8fffff`). [CUDARetainedPrefillGDN.cuh, lines 536–549](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.cuh#L536-L549) · [Rounded replay](../qfn_gdn_advances_experiments.py#L620-L644)

**Two-phase fix.** Each active thread computes its entire answer into a private scalar while the source row is immutable. All CTA threads reach a barrier. Active threads publish their scalars, then all threads reach the existing end-of-row barrier before starting the next row. Equivalently, compute into a disjoint row buffer and synchronize before consuming the new row. Every complete publication order from the snapshot yields the specified row. The two-phase replay restores `0x3e8fffff`. This is a demonstrated dependency in the benchmark header and a verified fix design. The pinned production long path runs serial recurrence, and the project lists CUDA header wiring and end-to-end qualification as outstanding. [Retained WY entry points](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.cuh#L935-L949) · [Production temporal loop](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/gdn/CUDAGatedDeltaNetKernels.cu#L1275-L1303) · [Integration status](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md#L88-L93)

## 3. Contractive delta-rule state quantization, epoch plateaus, halo transport and the subnormal trap

### How much of a state error survives a write

Fix the projected inputs, gates and decays of both executions. The shared write $\beta_t k_t v_t^\top$ cancels in their difference. Each error column $x$ evolves by the scaled Householder-type map $A=\lambda(I-\beta kk^\top)$. Its exact energy identity is

$$
\lVert Ax\rVert_2^2=\lambda^2\left(\lVert x\rVert_2^2-\beta(2-\beta\lVert k\rVert_2^2)(k^\top x)^2\right).
$$

If $\beta\ge0$, $\beta\lVert k\rVert^2\le2$ and $\lambda\ge0$, then $\lVert AE\rVert_F\le\lambda\lVert E\rVert_F$. With positive $\lambda,\beta$, strict spectral inequality and $k^\top x\ne0$, the subtracted term is positive. Thus the key direction damps strictly **even at $\lambda=1$**. An orthogonal component retains the full decay factor. For injected errors $\delta_j$ and $e_t=\lVert E_t\rVert_F$, the one-based recurrence gives

$$
e_t\le\left(\prod_{i=1}^t\lambda_i\right)e_0+
\sum_{j=1}^t\delta_j\prod_{i=j+1}^t\lambda_i .
$$

### Checkpoint period trades a smaller error bound for live records

Let $0\le\lambda_t\le a<1$ and assume each quantizing write injects at most $\delta$ in Frobenius norm. Suppose quantization occurs only at positive multiples of $P$, with zero injected error between them. Then at epoch boundaries

$$
e_{kP}\le a^{kP}e_0+\delta\frac{1-a^{kP}}{1-a^P}.
$$

The steady noise bound **$\delta/(1-\lambda^P)$** for constant $\lambda=a$ improves on the per-step bound $\delta/(1-\lambda)$ by exactly $\sum_{r=0}^{P-1}\lambda^r$. At $\lambda=0.99$ the factor exceeds **7.72×** for $P=8$ and **47.4×** for $P=64$. The scalar equality recurrence attains the geometric envelope. Actual quantization errors have directions and magnitudes. A finite-program use must include any arithmetic mismatch in the injection budget. [Contraction and epoch module](../MLResearch/GDNContractiveQuantAndDecay.lean)

| Per-head quantity | $P=1$ | $P=8$ | $P=64$ |
|---|---:|---:|---:|
| INT8 RMS Frobenius state error | 0.03891546 | 0.01384543 | 0.00482840 |
| FP8 E4M3FN RMS Frobenius state error | 0.22910881 | 0.07844364 | 0.02704315 |
| BF16 RMS Frobenius state error | 0.01401225 | 0.00483210 | 0.00172996 |
| Peak live pending records at QFN width | 0 B | **7,196 B** | **64,764 B** |
| INT8 checkpoint codes plus live records at QFN width | 16,384 B | 23,580 B | 81,148 B |

The error rows use a seeded $16\times16$ state, $\lambda=.99$, 1,024 tokens, and RMS over time against an unquantized FP32 recurrence. The rounded INT8 series is **0.03892 → 0.01385 → 0.004828**. Quantizing a checkpoint uses an FP32 scale per value column for INT8. Each live QFN record holds a normalized key, the actual rounded correction and decay, or $(128+128+1)4=1,028$ bytes. Up to $P-1$ remain pending. At $P=8$, BF16 and INT8 checkpoint payloads plus records save 25,572 B and 41,956 B/head relative to 65,536 B FP32, before scales, alignment and metadata. At $P=64$, even the INT8 payload plus records exceeds the dense state. Across QFN, 54 MiB describes BF16 **checkpoint words alone**. The pinned CPU fixed-epoch path separately stores raw $(k,v,\lambda,\beta)$ against its checkpoint. [Epoch replay and error metric](../qfn_gdn_advances_experiments.py#L728-L771) · [CPU raw records](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/gdn/CPUFixedEpochGDN.h#L566-L584)

### From discarded history to output words

Restart with zero state $W$ tokens before a segment and replay its halo on identical inputs. The omitted state $S_{\rm in}$ contributes at most $(\prod_{t=1}^W\lambda_t)\lVert S_{\rm in}\rVert_F$ to the boundary difference. Cauchy–Schwarz transports a state bound $e$ to a readout bound $\lVert q\rVert_2 e$. For nonzero $x,y$, spherical normalization satisfies

$$
\left\|\frac{x}{\lVert x\rVert_2}-\frac{y}{\lVert y\rVert_2}\right\|_2
\le\frac{2\lVert x-y\rVert_2}{\max(\lVert x\rVert_2,\lVert y\rVert_2)} .
$$

For output width $v>0$ and RMSNorm stabilizer $\epsilon>0$, lift each readout by a common coordinate $\sqrt{v\epsilon}$. With $R(x)=\sqrt{\lVert x\rVert_2^2+v\epsilon}$ the RMSNorm difference is at most $2\sqrt v\,\lVert x-y\rVert_2/\max(R(x),R(y))$. A fixed sigmoid gate in $(0,1)$ preserves this upper bound. For a learned gain vector $\gamma$, include its diagonal operator norm $\lVert\gamma\rVert_\infty$ (or the tighter maximum absolute gated gain). This covers a common query, gain and gate. [Gated transport](../MLResearch/GDNContractiveQuantAndDecay.lean#L398-L432) · [Pinned gain and gate](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen35/Qwen35Graph.cpp#L1697-L1712)

If the resulting bound, including finite-operation error, is **strictly below** a radius on which every coordinate encoder is constant, the two payloads agree. For a block encoder one must first certify the shared rounded scale, then every code with that scale fixed, including any derived fields the consumer observes. The half-scale SingleQ8 contract rounds its scale to binary16 and quantizes with the prepared inverse. In the harness each match means a complete vector or scale-and-codes record after gain and sigmoid gating. [Canonical Q8 scale](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/common/DeviceQ8ActivationNumericalContract.h#L85-L116) · [Code rounding](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/common/DeviceQ8ActivationNumericalContract.h#L125-L135) · [Payload comparison](../qfn_gdn_advances_experiments.py#L864-L921)

| 256-token halo and 256-token segments | FP32 vectors | SingleQ8, FP32 scale | BF16 | FP16 | Half-scale SingleQ8 |
|---|---:|---:|---:|---:|---:|
| $\lambda=.85$, matches / 2,048 | 2,048 | 2,048 | 2,048 | 2,048 | 2,048 |
| $\lambda=.999$, matches / 2,048 | 512 | 1,193 | 2,022 | 1,917 | 2,047 |

At slow decay, only the first 512 FP32 outputs match. Their replay reaches the sequence origin. Even the half-scale Q8 payload changes once. The fast-decay fixture establishes whole-output parity on that stream. Certifying other inputs requires their own decay, error and cell margins.

### Binary32 subnormal fixed-point trap

Under gradual underflow and round-to-nearest-even, the least positive subnormal is $m=2^{-149}$. The zero-cell boundary is $m/2=2^{-150}$. Because $m/2<0.75m<m$, **$\mathrm{roundF32}(0.75\,m)=m$ forever** under iteration from $m$. Lean proves both $(3/4)^{304}<2^{-126}$ and survival after 304 rounded steps. The replay keeps `0x00000001` after 10,000 multiplications. A single multiplication of $m$ by $1/2$ rounds the tie to zero. These are distinct operations from taking one exact product and rounding once. [Tiny-interval rounding model](../MLResearch/GDNContractiveQuantAndDecay.lean#L444-L452) · [FP32 replay](../qfn_gdn_advances_experiments.py#L710-L725)

## 4. Honest refutation and impossibility log

The unit-key, unit-decay constructions below use the boundary of the spectral model. They test universal claims about the delta rule. The slow-decay skip replay uses a decay strictly below one.

| Claim tested | Witness and scope |
|---|---|
| 1. Truncated Neumann or complete nilpotent doubling is reliably accurate in FP32. | For the same rounded coherent C64 matrix, four and eight terms give maximum absolute errors of 705.48 and $1.39\times10^7$. Full 64-term doubling reaches **$1.12\times10^9$** despite exact rational parity. The block solve gives $1.07\times10^{-7}$. The $>231$ million storage bound concerns one power. The four-row dyadic witness independently proves final-entry failure. |
| 2. Allocating bits by decay alone improves worst-head readout at fixed budget. | With 48 heads and 384 bits per coordinate across heads, the epoch-eight proxy $2^{-b_h}/(1-\lambda_h^8)$ assigns 9/12/12/15 heads to 4/6/8/12 bits. Worst-head relative RMSE rises from 0.004768 to 0.066921 (**14.03×**) and pooled RMSE from 0.004334 to 0.021827 (5.04×). Coarsening costs 0.06054 in squared output error while extra precision saves 0.001027. These are readout errors on the tested heads. [Allocation and measurement](../qfn_gdn_advances_experiments.py#L774-L862) |
| 3. A product of decays below $2^{-126}$ makes a per-step FP32 history expendable. | Start at $2^{-149}$ with a scalar $3/4$ decay. The exact decay product crosses the proposed cutoff at 304 steps. The nonzero subnormal is a rounded fixed point for arbitrarily many steps. |
| 4. A fixed halo gives unconditional exact resets, even at slow decay. | At $\lambda=.999$, a 256-token halo changes 1,536/2,048 whole FP32 outputs and 855/2,048 FP32-scale SingleQ8 records. Even BF16 changes 26 and half-scale SingleQ8 changes one. |
| 5. Tree-WY must have serial FP32 bit parity because the tree equations are exact. | The 16-node chain changes 160/192 output words and 1,742/2,304 words across all possible commits. The same path equations hold over the rationals. |
| 6. Any sufficiently small $\beta$ permits step skipping. | For every positive threshold, a repeated unit key with an eligible positive gate and $\lambda=1$ builds coefficient $1-(1-\beta)^T\ge1/2$. Skipping leaves zero, giving **100% relative Frobenius error**. With $\beta=.0009<.001$ and $\lambda=.9999$, the 2,048-token replay accumulates 0.784075 versus zero. |
| 7. A fixed low rank accurately represents every reachable state. | From zero, one orthogonal coordinate write per axis with $k=v=e_i$, $\lambda=1$, $\beta=1/2$ reaches $0.5I_{128}$. All singular values are equal. The optimal rank-32 residual has relative Frobenius norm $\sqrt{96/128}=\sqrt{3}/2$, or **86.60%**. The discarded fraction of squared energy is 75%. [Skip and rank witnesses](../qfn_gdn_advances_experiments.py#L924-L949) |

## 5. Lean 4 theorem traceability matrix

Each row links to the public `theorem` declaration itself. The three modules contribute **36 + 28 + 38 = 102** declarations. The category identifies the conclusion proved. Numerical replay figures appear separately unless the declaration proves them.

### GDNFusedWYAndParallelScan · 36 theorems

| Public theorem | Category | Statement |
|---|---|---|
| [`stagedCarry_history_length`](../MLResearch/GDNFusedWYAndParallelScan.lean#L41) | Accuracy / Soundness | The history list contains exactly one incoming state per chunk. |
| [`fusedCarryReadout_eq_staged`](../MLResearch/GDNFusedWYAndParallelScan.lean#L71) | Accuracy / Soundness | For any deterministic step and readout, fusion returns the staged output list in order and the same final state. The state type may be machine words. |
| [`matrixBytes_saved`](../MLResearch/GDNFusedWYAndParallelScan.lean#L89) | Effectiveness / Dominance | Dropping $K$ history writes and reads saves $2Ks$ bytes for states of size $s$. |
| [`fusedMatrixBytes_lt_staged`](../MLResearch/GDNFusedWYAndParallelScan.lean#L94) | Effectiveness / Dominance | Saving is strict for $K\ge1$ and positive state size. |
| [`matrixBytes_factor`](../MLResearch/GDNFusedWYAndParallelScan.lean#L100) | Effectiveness / Dominance | Staged state bytes are exactly $(1+K)$ times the fused endpoints. |
| [`qfn_endpoint_bytes`](../MLResearch/GDNFusedWYAndParallelScan.lean#L109) | Effectiveness / Dominance | A model-wide endpoint is 113,246,208 B (108 MiB). Both endpoints total 216 MiB. |
| [`qfn_forward_traffic`](../MLResearch/GDNFusedWYAndParallelScan.lean#L114) | Effectiveness / Dominance | A full 512-token forward has eight chunks. The state-byte ratio is nine and the saving is 1,728 MiB. |
| [`qfn_prefill_traffic`](../MLResearch/GDNFusedWYAndParallelScan.lean#L122) | Effectiveness / Dominance | Over 512 full forwards the staged 972 GiB split into 108 GiB of endpoints and 864 GiB of histories. |
| [`sharedK_gram_eq`](../MLResearch/GDNFusedWYAndParallelScan.lean#L150) | Accuracy / Soundness | Computing the K·K and Q·K tables after repeating heads equals gathering the per-key-head Gram by the head remainder. |
| [`sharedK_sibling_gram_eq`](../MLResearch/GDNFusedWYAndParallelScan.lean#L155) | Accuracy / Soundness | Equal key-head remainders imply equality of both complete unweighted Gram tables. |
| [`kkGram_symmetric`](../MLResearch/GDNFusedWYAndParallelScan.lean#L160) | Accuracy / Soundness | Exchanging token indices preserves the K·K dot over a commutative semiring. |
| [`wyUnitLower_eq_of_strictLower`](../MLResearch/GDNFusedWYAndParallelScan.lean#L169) | Accuracy / Soundness | Agreement on the strict lower triangle gives the entire weighted unit lower matrix. |
| [`sharedGram_factor`](../MLResearch/GDNFusedWYAndParallelScan.lean#L187) | Effectiveness / Dominance | Computing dense K·K per value head repeats exactly $g$ times the per-key-head work for $g$ siblings. |
| [`twice_strictLower_lt_square`](../MLResearch/GDNFusedWYAndParallelScan.lean#L192) | Effectiveness / Dominance | For $C\ge1$, twice the strict lower count is less than $C^2$. |
| [`six_sharedLower_lt_naive`](../MLResearch/GDNFusedWYAndParallelScan.lean#L199) | Effectiveness / Dominance | With three siblings and positive dimensions, six times the shared strict count is less than the per-V dense count. |
| [`sharedK_concrete_counts`](../MLResearch/GDNFusedWYAndParallelScan.lean#L211) | Effectiveness / Dominance | For 64 tokens and 16 key heads, strict sharing uses 32,256 dots. The 48-head and 32-head dense counts are 196,608 and 131,072. QFN's ratio is $128/21$. |
| [`lowerTriangular_mul_eq_prefix`](../MLResearch/GDNFusedWYAndParallelScan.lean#L219) | Accuracy / Soundness | The contribution to row $i$ of a lower-triangular matrix times a value column is exactly the prefix through $i$. |
| [`deadProducts_per_column`](../MLResearch/GDNFusedWYAndParallelScan.lean#L229) | Effectiveness / Dominance | The omitted suffixes sum to $C(C-1)/2$ dead scalar products per value column. |
| [`triangle_entries_partition`](../MLResearch/GDNFusedWYAndParallelScan.lean#L234) | Effectiveness / Dominance | Inclusive lower and strict upper triangle counts sum to the full square. |
| [`rocm_triangle_counts`](../MLResearch/GDNFusedWYAndParallelScan.lean#L247) | Effectiveness / Dominance | Ten full 16-square tiles have 2,560 slots. Strict and inclusive counts are 2,016 and 2,080. The strict triangle occupies $63/128$ of the dense square. |
| [`chunkMap_apply_comp`](../MLResearch/GDNFusedWYAndParallelScan.lean#L285) | Accuracy / Soundness | Evaluating a composed affine map equals evaluating the earlier map and then the later one. |
| [`chunkMap_comp_assoc`](../MLResearch/GDNFusedWYAndParallelScan.lean#L290) | Accuracy / Soundness | The two chronological parenthesizations of three maps have the same transition and injection. |
| [`chunkMap_apply_id`](../MLResearch/GDNFusedWYAndParallelScan.lean#L295) | Accuracy / Soundness | Evaluating the empty summary returns the incoming state. |
| [`chunkMap_id_comp`](../MLResearch/GDNFusedWYAndParallelScan.lean#L299) | Accuracy / Soundness | Composing the identity after a chunk leaves its summary unchanged. |
| [`chunkMap_comp_id`](../MLResearch/GDNFusedWYAndParallelScan.lean#L302) | Accuracy / Soundness | Composing a chunk after the identity returns the chunk summary. |
| [`chunkSummary_append`](../MLResearch/GDNFusedWYAndParallelScan.lean#L318) | Accuracy / Soundness | A concatenated list's summary composes the suffix summary after the prefix summary. |
| [`chunkSummary_apply`](../MLResearch/GDNFusedWYAndParallelScan.lean#L325) | Accuracy / Soundness | Applying the list summary agrees with the chronological left fold on the initial state. |
| [`chunkMap_fold_split`](../MLResearch/GDNFusedWYAndParallelScan.lean#L332) | Accuracy / Soundness | Composing the summaries on either side of any split produces the sequential final state. |
| [`parDepth_pow_two`](../MLResearch/GDNFusedWYAndParallelScan.lean#L348) | Effectiveness / Dominance | The two-sweep depth budget at $2^s$ chunks is $2s$. |
| [`scan_depth_4096`](../MLResearch/GDNFusedWYAndParallelScan.lean#L352) | Effectiveness / Dominance | At 4,096 chunks the budget is 24 stages. The serial-to-parallel budget ratio is $512/3$. |
| [`affineMerge_double_chunk`](../MLResearch/GDNFusedWYAndParallelScan.lean#L365) | Effectiveness / Dominance | When $d=2C$, a dense affine merge costs twice a sequential chunk carry. |
| [`qfn_chunk_merge_fmas`](../MLResearch/GDNFusedWYAndParallelScan.lean#L371) | Effectiveness / Dominance | At $C=64,d=128$, carry and merge cost 2,097,152 and 4,194,304 FMAs respectively. |
| [`brentKungMerges_eq`](../MLResearch/GDNFusedWYAndParallelScan.lean#L382) | Effectiveness / Dominance | An inclusive power-of-two network on $2^s$ inputs uses $2\cdot2^s-s-2$ merges. |
| [`brentKung_work_lt_iff`](../MLResearch/GDNFusedWYAndParallelScan.lean#L400) | Effectiveness / Dominance | For $d>0$ and $N=2^s$, the merge work beats sequential carry exactly when $\mathrm{merges}(s)\,d<NC$. |
| [`brentKung_work_4096`](../MLResearch/GDNFusedWYAndParallelScan.lean#L412) | Effectiveness / Dominance | The 8,178 full-width merges cost exactly $4089/1024$ times the sequential carry FMAs. |
| [`brentKung_time_lt_iff`](../MLResearch/GDNFusedWYAndParallelScan.lean#L420) | Effectiveness / Dominance | At positive achieved rates in the carry-only model, scan wins exactly when its rate exceeds $4089/1024$ times the serial rate. |

### GDNTreeWYAndBlockInverse · 28 theorems

| Public theorem | Category | Statement |
|---|---|---|
| [`L_T_eq`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L157) | Accuracy / Soundness | The coupling is the descendant gate times path decay times the key dot for strict ancestors, and zero elsewhere. |
| [`treeWY_state_eq`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L186) | Accuracy / Soundness | Each node state equals its decayed initial state plus all decay-weighted rank-one writes on its inclusive path. |
| [`treeWY_triangular_eq`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L220) | Accuracy / Soundness | The true corrections satisfy the unit lower system with the decayed initial key projection on the right. |
| [`treeWY_output_eq`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L235) | Accuracy / Soundness | The node query projects the initial state and the path's pseudo-values with the corresponding query–key dots. |
| [`treeWY_commit_reconstruction_eq`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L248) | Accuracy / Soundness | Stored corrections agreeing on the winning path suffice to reconstruct that node's exact state. |
| [`treeWYSolve_eq`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L273) | Accuracy / Soundness | Forward substitution using stacked initial key projections gives the dense recurrence's corrections at every node. |
| [`treeWY_fused_readout_eq`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L295) | Accuracy / Soundness | A stacked key/query projection and one tree solve supply all node readouts. |
| [`snapshot_write_bytes`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L318) | Effectiveness / Dominance | Snapshot traffic decomposes into internal-node writes, leaf writes and extra leaf copies for a feasible leaf count. |
| [`treeWY_writes_lt_snapshot`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L324) | Effectiveness / Dominance | From two nodes onward the one-commit pseudo-value ledger is strictly smaller than the modeled snapshot writes. |
| [`chain_write_bytes`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L330) | Effectiveness / Dominance | For 16 nodes, Tree-WY uses 73,728 B and compact retention 213,056 B. The ratio lies strictly between 2.889 and 2.890. |
| [`snapshot_write_ratio_16`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L336) | Effectiveness / Dominance | At 16 nodes the snapshot/Tree-WY ratio is between 14.2 and 28. One and sixteen leaves cost 1,048,576 and 2,031,616 snapshot bytes respectively. |
| [`block_lower_tri_inv`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L346) | Accuracy / Soundness | With two-sided diagonal inverses, the block formula with lower-left entry $-D^{-1}FA^{-1}$ is a two-sided inverse over a ring. |
| [`inverse_fma_counts`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L376) | Effectiveness / Dominance | The modeled block, four-term, eight-term and full doubling schedules use 45,760, 81,375, 221,914 and 264,765 FMAs respectively. |
| [`nilpotent_doubling_inv`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L412) | Accuracy / Soundness | Multiplying the dyadic product through stage $m$ on the left by $1+L$ gives $1-L^{2^{m+1}}$. |
| [`doubling_inverse_of_nilpotent`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L420) | Accuracy / Soundness | When $L^{2^{m+1}}=0$, the dyadic product is a two-sided inverse of $1+L$. |
| [`treeWY_nilpotent_of_height`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L480) | Accuracy / Soundness | If every inclusive path has depth at most $H$, the tree coupling satisfies $L^H=0$. |
| [`coherent_inv_exact`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L537) | Accuracy / Soundness | The explicit coherent-chain matrix satisfies $(I+L)\,\mathrm{Inv}=I$ at every chain length. |
| [`coherent_inv_bounded`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L552) | Accuracy / Soundness | For $\beta,\lambda\in[0,1]$, every strict lower entry of the closed inverse lies in $[-1,0]$. |
| [`coherent_pow_exact`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L595) | Accuracy / Soundness | At gap $n\ge m\ge1$ the power entry is $\beta^m\lambda^n\binom{n-1}{m-1}$. It vanishes at smaller gaps. |
| [`coherent_doubling_exact`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L608) | Accuracy / Soundness | Once the dyadic cutoff covers the chain length, its exact product equals the bounded closed form. |
| [`coherent_choose_62_31`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L624) | Accuracy / Soundness | The number of 32-edge paths across a gap of 63 is exactly 465,428,353,255,261,088. |
| [`coherent_pow_explosion`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L629) | Counterexample | At $\beta=.9,\lambda=.99$, the $(63,0)$ entry of $L^{32}$ exceeds both $10^{15}$ and $10^8\,2^{24}$. |
| [`coherent_pow_binary32_error`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L644) | Counterexample | Every finite binary32 value differs from that exact power entry by more than 231,000,000. |
| [`coherent_binary32_final_witness`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L709) | Counterexample | At $\beta=8191/8192,\lambda=1$ the complete four-row schedules return numerators $0,-16384,-8191$. Only the tile gives the exact numerator. |
| [`coherent_neumann_four_error`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L718) | Counterexample | At $(63,0)$ the exact four-term sum has magnitude above 100 while the exact inverse entry has magnitude below one. |
| [`fixedRow33_eq_spec`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L763) | Accuracy / Soundness | Computing from an immutable snapshot gives the complete specified row for every publication order covering all 33 columns. |
| [`racedRow33_error`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L777) | Counterexample | If thread 32 publishes first, the rational error at each $j<32$ is exactly $2r_{32}V_{32j}$. |
| [`racedRow33_sign_flip_witness`](../MLResearch/GDNTreeWYAndBlockInverse.lean#L801) | Counterexample | Binary-representable row coefficients give $+9/32$ at column zero in the specification and $-9/32$ under the raced schedule. |

### GDNContractiveQuantAndDecay · 38 theorems

| Public theorem | Category | Statement |
|---|---|---|
| [`deltaOp_normSq_eq`](../MLResearch/GDNContractiveQuantAndDecay.lean#L54) | Accuracy / Soundness | The squared energy lost relative to decay alone is $\lambda^2\beta(2-\beta\lVert k\rVert^2)(k^\top x)^2$. |
| [`deltaOp_normSq_le`](../MLResearch/GDNContractiveQuantAndDecay.lean#L69) | Accuracy / Soundness | For $\beta\ge0$ and $\beta\lVert k\rVert^2\le2$, output energy is at most $\lambda^2$ times input energy. |
| [`deltaOp_strict_damping`](../MLResearch/GDNContractiveQuantAndDecay.lean#L77) | Effectiveness / Dominance | For positive $\lambda,\beta$, $\beta\lVert k\rVert^2<2$ and nonzero $k^\top x$, damping strictly improves on decay alone. |
| [`deltaOp_frobSq_le`](../MLResearch/GDNContractiveQuantAndDecay.lean#L85) | Accuracy / Soundness | Summing column energies bounds the output squared Frobenius norm by $\lambda^2$ times the input's. |
| [`deltaMat_frob_le`](../MLResearch/GDNContractiveQuantAndDecay.lean#L93) | Accuracy / Soundness | For nonnegative decay and the spectral step bound, the Frobenius norm contracts by at most the factor $\lambda$. |
| [`error_recurrence_unroll`](../MLResearch/GDNContractiveQuantAndDecay.lean#L100) | Accuracy / Soundness | For nonnegative decays, the initial error and each injection are bounded with exactly their subsequent decay products. |
| [`perStep_plateau_le`](../MLResearch/GDNContractiveQuantAndDecay.lean#L135) | Accuracy / Soundness | For $0\le a<1$ bounding all decays and noise at most $\delta$, the noise contribution after $t$ steps is at most $\delta(1-a^t)/(1-a)$. |
| [`perStep_plateau_uniform`](../MLResearch/GDNContractiveQuantAndDecay.lean#L147) | Accuracy / Soundness | With a nonnegative noise budget, per-step error is uniformly bounded by $a^t e_0+\delta/(1-a)$. |
| [`epochP_plateau_le`](../MLResearch/GDNContractiveQuantAndDecay.lean#L155) | Accuracy / Soundness | For $P>0$ and injections confined to positive multiples of $P$, the finite-time geometric bound at epoch $k$ uses decay $a^P$. |
| [`epochP_plateau_uniform`](../MLResearch/GDNContractiveQuantAndDecay.lean#L185) | Accuracy / Soundness | Epoch-boundary error is at most $a^{kP}e_0+\delta/(1-a^P)$ under the periodic noise assumptions. |
| [`epochP_strictly_beats_perStep`](../MLResearch/GDNContractiveQuantAndDecay.lean#L195) | Effectiveness / Dominance | The ratio between the two plateau expressions is given by the geometric sum via the exact factorization of $1-a^P$. |
| [`epochP_plateau_lt_perStep`](../MLResearch/GDNContractiveQuantAndDecay.lean#L202) | Effectiveness / Dominance | For $0<a<1$, $\delta>0$ and $P\ge2$, the epoch plateau bound is strictly smaller. |
| [`epochP_factor_examples`](../MLResearch/GDNContractiveQuantAndDecay.lean#L209) | Effectiveness / Dominance | At $a=.99$ the improvement factors exceed 7.72 for period eight and 47.4 for period 64. |
| [`epochP_pending_bytes`](../MLResearch/GDNContractiveQuantAndDecay.lean#L219) | Effectiveness / Dominance | Periods eight and 64 need 7,196 and 64,764 live record bytes. At eight, BF16 and INT8 payload savings are 25,572 and 41,956 B/head. |
| [`rollout_difference_step`](../MLResearch/GDNContractiveQuantAndDecay.lean#L235) | Accuracy / Soundness | Rollouts with identical token inputs differ after one more step by precisely the homogeneous delta operator on their previous difference. |
| [`halo_decoupling_frob_le`](../MLResearch/GDNContractiveQuantAndDecay.lean#L265) | Accuracy / Soundness | After a $W$-token common halo, resetting the initial state to zero incurs at most its norm times the product of the halo decays. |
| [`readout_error_le`](../MLResearch/GDNContractiveQuantAndDecay.lean#L280) | Accuracy / Soundness | A query maps Frobenius state error to Euclidean readout error at most $\lVert E\rVert_F\lVert q\rVert_2$. |
| [`normalize_lipschitz_le`](../MLResearch/GDNContractiveQuantAndDecay.lean#L305) | Accuracy / Soundness | Two nonzero vectors' spherical normalizations differ by at most twice their distance divided by the larger radius. |
| [`rmsnorm_lipschitz_le`](../MLResearch/GDNContractiveQuantAndDecay.lean#L351) | Accuracy / Soundness | At positive width and stabilizer, RMSNorm is locally Lipschitz with factor $2\sqrt d/\max(R(x),R(y))$ for $R(x)=\sqrt{\lVert x\rVert_2^2+d\epsilon}$. |
| [`sigmoid_mem_unit`](../MLResearch/GDNContractiveQuantAndDecay.lean#L391) | Accuracy / Soundness | The sigmoid of every finite real logit is strictly between zero and one. |
| [`gated_rmsnorm_error_le`](../MLResearch/GDNContractiveQuantAndDecay.lean#L398) | Accuracy / Soundness | A common coordinatewise sigmoid gate preserves the RMSNorm distance upper bound. |
| [`gated_readout_error_le`](../MLResearch/GDNContractiveQuantAndDecay.lean#L419) | Accuracy / Soundness | For a common query and gate, the gated readout error is bounded by the RMSNorm factor times $\lVert S-R\rVert_F\lVert q\rVert_2$. |
| [`output_rounding_cell_eq`](../MLResearch/GDNContractiveQuantAndDecay.lean#L433) | Accuracy / Soundness | A norm bound strictly inside a common margin of coordinatewise constancy preserves all encoded coordinates. |
| [`subnormal32_fixed_point_trap`](../MLResearch/GDNContractiveQuantAndDecay.lean#L454) | Counterexample | Rounding three quarters of the smallest positive binary32 subnormal returns that same subnormal. |
| [`subnormal32_trap_iterate`](../MLResearch/GDNContractiveQuantAndDecay.lean#L459) | Counterexample | Any number of rounded three-quarter steps keeps the minimum subnormal nonzero. |
| [`subnormal32_cutoff_304`](../MLResearch/GDNContractiveQuantAndDecay.lean#L471) | Counterexample | The exact 304-step decay product is below $2^{-126}$ while the rounded iterated state survives. |
| [`subnormal32_singleShot_flush`](../MLResearch/GDNContractiveQuantAndDecay.lean#L481) | Accuracy / Soundness | The half-minimum tie rounds to zero, as does any exact product of magnitude at most $2^{-150}$ in the tiny rounding model. |
| [`subnormal32_half_decay_flush`](../MLResearch/GDNContractiveQuantAndDecay.lean#L488) | Accuracy / Soundness | A nonnegative decay at most one half flushes any input of magnitude at most $2^{-149}$ in one rounded multiplication. |
| [`repeatedKey_state`](../MLResearch/GDNContractiveQuantAndDecay.lean#L496) | Accuracy / Soundness | From zero and with $\lambda=1$, repeating a unit key and fixed target gives $S_T=(1-(1-\beta)^T)kv^\top$. |
| [`repeatedKey_tendsto_one`](../MLResearch/GDNContractiveQuantAndDecay.lean#L516) | Accuracy / Soundness | For $0<\beta\le1$ the repeated-write coefficient tends to one. |
| [`beta_skip_relative_error`](../MLResearch/GDNContractiveQuantAndDecay.lean#L523) | Counterexample | For a repeated unit key and unit scalar target, once $(1-\beta)^T\le1/2$, skipping all writes gives relative Frobenius error one. |
| [`beta_skip_adversarial_error`](../MLResearch/GDNContractiveQuantAndDecay.lean#L544) | Counterexample | For every positive skip threshold there is an eligible positive gate and a horizon with at least half a unit of signal and 100% relative error. |
| [`scaled_identity_reachable`](../MLResearch/GDNContractiveQuantAndDecay.lean#L563) | Accuracy / Soundness | Starting from zero with unit decay, one matching coordinate key/value per axis and gate $c$ constructs $cI_d$. |
| [`low_rank_identity_loss`](../MLResearch/GDNContractiveQuantAndDecay.lean#L636) | Counterexample | Any rank-at-most-$r$ approximation to $cI_d$ incurs squared Frobenius error at least $\max(d-r,0)c^2$. |
| [`scaled_identity_frobSq`](../MLResearch/GDNContractiveQuantAndDecay.lean#L661) | Accuracy / Soundness | The exact squared Frobenius energy of $cI_d$ is $dc^2$. |
| [`coordinate_truncation_exact`](../MLResearch/GDNContractiveQuantAndDecay.lean#L677) | Accuracy / Soundness | For $c\ne0$, keeping $r$ chosen coordinates gives rank $r$, retains $rc^2$ energy and discards exactly $(d-r)c^2$. |
| [`low_rank_identity_relative`](../MLResearch/GDNContractiveQuantAndDecay.lean#L694) | Counterexample | For $c>0$ and $r<d$, any rank-at-most-$r$ approximation has relative Frobenius error at least $\sqrt{(d-r)/d}$. |
| [`low_rank_identity_128_32`](../MLResearch/GDNContractiveQuantAndDecay.lean#L706) | Counterexample | At $d=128$ and $r\le32$, the relative norm error exceeds 0.866 for any positive scale. |

## 6. Empirical verification and reproduction

From the repository root, run the deterministic standard-library harness with Python 3.10 or later and assertions enabled. It uses exact rational controls, FP64 forward solves on the same inputs, single-round binary32 FMA emulation on finite fixture operands, and byte comparisons for whole outputs. Small-state numerical fixtures and QFN-width traffic counts use their respective dimensions as labeled above. [Experiment source](../qfn_gdn_advances_experiments.py)

```sh
python3 qfn_gdn_advances_experiments.py
```

### Verified stdout

```text
QFN GDN   deterministic synthetic witnesses and logical work counts

1  Zero-S_hist fused WY, shared-K Gram and affine scan
  Staged/fused FP32 differing words   outputs 0/960   final state 0/144
  Logical FP32 state traffic          staged       fused       saved
  512 tokens (MiB)                    1,944         216       1,728   9x ratio
  262,144 tokens (GiB)                  972         108         864   9x ratio
  Gram FMAs/layer/chunk               25,165,824 -> 4,128,768   6.095x
  Upper M U FMAs/value column         2,016/4,096 dead   49.21875%
  8-way affine prefix                exact monoid   FP64 max |error| 1.11e-16
  4,096 chunks, 8 partitions         carry 1.877x   carry+readout/replay 2.078x work
  Full-width parallel depth bound    24 (23 nonempty rounds)   serial 4,096
  Full-width dense merges alone      8,178 merges   3.993x serial carry FMAs

2  Tree-WY, block inverse and row-33 race
  16-node tree          H     FP64 max |residual|     |output|     |commit|
  balanced 4-ary        4           1.110e-16    1.431e-17    1.110e-16
  neck then fanout      8           1.110e-16    1.128e-17    2.220e-16
  chain                16           1.110e-16    1.128e-17    2.220e-16
  Chain, real-exact     FP32 differing words   outputs 160/192   all commits 1742/2304
  16-node chain writes   Tree-WY 73,728 B   Llaminar compact 213,056 B   snapshots 1,048,576 B

  C=64 inverse           scalar FMAs     FP32 max entry error vs FP64 solve
                                             isotropic         coherent
  Block inverse             45,760           3.4344e-08       1.0662e-07
  4-term Neumann            81,375             0.015411           705.48
  8-term Neumann           221,914             0.000126       1.3937e+07
  64-term doubling         264,765           5.3016e-08       1.1209e+09
  Same coherent input    64-term Fraction doubling equals exact forward solve
  Coherent Toeplitz      exact path multiplicity C(62,31) = 465,428,353,255,261,088
  Row 33, column 0       +0.28124997 -> -0.28124997   two-phase +0.28124997 (0x3e8fffff)

3  Contractive epochs, halo parity and refutations
  Scaled Householder     rational norm-gap identity exact; strict on k for 0 < beta ||k||^2 < 2
  Epoch RMS state error  format          P=1            P=8           P=64
  lambda=.99, T=1024     INT8          0.03891546     0.01384543     0.00482840
  lambda=.99, T=1024     FP8 E4M3FN    0.22910881     0.07844364     0.02704315
  lambda=.99, T=1024     BF16          0.01401225     0.00483210     0.00172996
  Pending FP32 records   P=8 7,196 B/head   P=64 64,764 B/head
  48 heads, mean 8 bits  output relative RMSE     worst head       pooled
                         uniform 8-bit             0.004768     0.004334
                         decay-only                0.066921     0.021827
                         mixed/uniform                14.03x        5.04x
  Squared output error   extra on 4/6-bit heads 0.06054   saved on 12-bit heads 0.001027
  256-token halo         whole outputs equal / 2,048 after RMSNorm and gating
  lambda                   FP32       SingleQ8      BF16      FP16    half-scale Q8
  0.85                   2,048        2,048     2,048     2,048            2,048
  0.999                    512        1,193     2,022     1,917            2,047
  Min subnormal          10,000 x 0.75 -> 0x00000001   one x 0.5 -> 0x00000000
  Skip beta < 0.001      repeated key, 2,048 tokens   0.784075 -> 0
  Rank 32 on 0.5 I_128   optimal Frobenius tail / state norm   86.60%

PASS   All assertions passed.
```

### Paranoid Lean verification

All three source modules passed Lean 4.34.1 directly at `--trust=0` with warnings treated as errors, automatic implicit declarations disabled and kernel type checking enabled. A separate `#print axioms` check of each of their 102 public theorems found only dependencies from the set `{propext, Classical.choice, Quot.sound}`. From the repository root the direct checks can be reproduced with the pinned toolchain and dependencies. [Toolchain](../lean-toolchain) · [Build settings](../lakefile.toml)

```sh
set -eu
find MLResearch.lean MLResearch -name '*.lean' -exec awk '/^import Mathlib/ { print $2 }' {} + | sort -u | xargs -r lake exe cache get
lake build --wfail MLResearch.Common
for module in GDNFusedWYAndParallelScan GDNTreeWYAndBlockInverse GDNContractiveQuantAndDecay
do
  lake env lean --trust=0 -DwarningAsError=true -DautoImplicit=false -Ddebug.skipKernelTC=false "MLResearch/$module.lean"
done
```

The repository-wide gate also checks import coverage. At the time of the direct checks the umbrella module omitted the three GDN imports. The axiom audit requires every module on disk to be reachable from that umbrella. The following are the full CI reproduction commands. The verified results above cover the three named modules and their public theorems. [Umbrella imports](../MLResearch.lean) · [Import-coverage and axiom audit](../scripts/Audit.lean#L210-L247) · [CI workflow](../.github/workflows/lean.yml)

```sh
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true MLResearch.lean
```
