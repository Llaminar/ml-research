# Training-free activation traffic, HyperConnection trunks and tensor-parallel collectives for Qwen3.8-Flash-Next

## Overview and unit of work

**A four-branch residual write has one new output vector.** When the receiver owns the same base trunk, the Qwen3.8-Flash-Next (QFN) write can be sent in **10,256 B** and replayed in the original arithmetic order. At the first attention read, all four branch inputs come from one embedding. Folding their distinct gains into the frozen projection columns removes **75% of the down and injection projection work** at that read, with zero error over the reals. [Ordered packet replay](../qfn_activation_hc_traffic_experiments.py#L167) · [First-read collapse](../MLResearch/HCCentroidAndRMSNormBounds.lean#L80)

**A prefill row can keep its trunk on one GPU.** At 4,096 rows and four tensor-parallel ranks (TP4), scattering complete output rows, executing row-local HyperConnection (HC) work, and gathering the next mixed input takes **160 → 40 MiB of resident trunk per GPU at the same FP32 ring send volume**. Compressing the collective is a separate choice. Sending scaled INT8 in both directions saves 3.765× in wire volume and rounds the completed owner shard a second time. [Sequence replay](../qfn_activation_hc_traffic_experiments.py#L755) · [Owner exchange](../qfn_activation_hc_traffic_experiments.py#L618)

**Geometry.** Track 10 uses hidden width $H=2560$, four persistent branches, HC bottleneck 320 and 48 layers. There are 36 Gated DeltaNet (GDN) and 12 sparse attention (QSA) outputs, 48 FFN outputs, 96 HC writes and a terminal read. The 96-site communication ledger assumes one row-parallel output sum per attention/GDN and one combined routed/shared FFN sum per layer. Zero-based layer 1 inserts a per-layer embedding (PLE) before its attention read. $B$ counts input rows, $P$ counts tensor-parallel ranks, and $a=(P-1)/P$. [QFN configuration](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json) · [QFN HyperConnections](https://docs.nvidia.com/nemo/automodel/nemo-automodel/nemo_automodel/components/models/qwen3_8_flash_next/layers) · [End-to-end ledger](../qfn_activation_hc_traffic_experiments.py#L1076)

**Accounting and evidence.** A multiply–accumulate counts as two dense-equivalent FLOPs. Operand bytes count one traversal of each named stage input or output. Storage bytes count resident arrays. Wire bytes count sends per rank on a balanced exchange, excluding protocol headers and padding. MiB denotes $2^{20}$ bytes. The proofs concern real identities, inequalities, finite layouts and exact integer ledgers. The Python replay checks serialized bytes, selected floating-point schedules and errors on frozen synthetic inputs. The hardware crossovers use specified bandwidth and startup assumptions. Checkpoint quality, physical HBM traffic and GPU latency remain unmeasured.

## 1. Advances Over Official Reference Kernels (Training-Free)

### Executive scorecard

| Explicit reference baseline | Training-free change | Result and conditions |
|---|---|---|
| **Standard uncompressed HyperConnection / DeepSeek mHC residual trunk and write-then-read execution** | H1. Send a shared output and four gates for an additive QFN write. Transport earlier gates through later mixers for general HC. Fuse the write with the next eligible norm. | **40,960 → 10,256 B (3.99376×)** for one FP32 additive update. One to three packets beat a full trunk with a shared base. Avoiding one scan on 95 direct QFN edges saves **3,891,200 B/token**. [Hyper-Connections](https://arxiv.org/abs/2409.19606) · [DeepSeek mHC](https://arxiv.org/abs/2512.24880) · [QFN delta replay](../qfn_activation_hc_traffic_experiments.py#L216) |
| **Standard uncompressed four-stream HyperConnection / QFN residual trunk transport** | H2. Rotate the branch axis by $H_4/2$ and allocate more bits to the common mode. | **6,720 B** including scales with INT8/4/4/4, **6.10× FP32 / 3.05× BF16**. At $\rho=.98$ a separate 9/6/6/5 allocation cut 18.18% from direct INT8 bytes at the tested error target. [QFN HC](https://docs.nvidia.com/nemo/automodel/nemo-automodel/nemo_automodel/components/models/qwen3_8_flash_next/layers) · [Packing](../qfn_activation_hc_traffic_experiments.py#L268) · [Matched-target bytes](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L413) |
| **Standard QFN/HC replicated-trunk attention/FFN pipeline with four-branch HC_down and injection projections** | H3. Fold gains offline, project the normalized centroid once, and bound each omitted residual. | At Layer 0 attention the residuals vanish even for unequal gains. Dense $D+J$ falls **6,635,520 → 1,658,880 FLOPs**, **13,271,040 → 3,317,760 FP32 weight B**. [QFN layers](https://docs.nvidia.com/nemo/automodel/nemo-automodel/nemo_automodel/components/models/qwen3_8_flash_next/layers) · [Projection ledger](../MLResearch/HCCentroidAndRMSNormBounds.lean#L95) |
| **Standard BF16/FP32 AllReduce, NCCL ring and Megatron-LM tensor-parallel output collectives** | H4. Fold a normalized $H_{64}$ into output weights or apply it online. Quantize K64 partials, reduce decoded shards at their owners, and optionally encode the return leg. | On crest-20 TP4 rows, one-pass INT8 relative $L_2$ fell **1.314% → 0.489%**. With both legs compressed, sends over 96 sites at $B=4096$ fall from **6,039,797,760 FP32 B/rank to 1,604,321,280 INT8 or 849,346,560 INT4 B/rank**. [NCCL collectives](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2297/user-guide/docs/usage/collectives.html) · [Megatron parallelism](https://arxiv.org/abs/2205.05198) · [Crest replay](../qfn_activation_hc_traffic_experiments.py#L572) |
| **Standard QFN/HC replicated-trunk attention/FFN pipeline and Megatron-LM tensor-parallel collectives** | H5. Keep complete rows on sequence owners between ReduceScatter and AllGather, or shard the branches and reduce both HC dependencies. | **0 extra wire bytes** for sequence-parallel HC, **4× less trunk storage and row-local work per GPU** at balanced TP4. Branch-parallel HC instead shards the weights and adds **11,536 logical B/row** before the ring factor. [Megatron sequence parallelism](https://arxiv.org/abs/2205.05198) · [Parallel HC replay](../qfn_activation_hc_traffic_experiments.py#L855) |
| **Standard uncompressed pipeline-parallel Q8_0 activation transport (dense stream of GGML records)** | H6. Bitmap-code canonical zero records or dictionary-code repeated complete records before a pipeline-parallel (PP) send. | One 320-record trunk costs **10,880 → 5,480 B at 50% zeros**, or **220 B at four distinct records**. Two canonical zeros pay for the bitmap. Both decoders restore the stored scale and all code bits. [GGML block definitions](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) · [Packed PP replay](../qfn_activation_hc_traffic_experiments.py#L947) |

### H1 · A shared-base packet and the general mHC recurrence

For trunk $T\in\mathbb R^{4\times H}$, block output $o$ and post-gate coefficients $j$, the QFN write is $T'=T+jo^\top$. The real delta has rank one when both factors are nonzero and rank zero otherwise. One FP32 packet takes $4(H+4)=10{,}256$ B, saving **30,704 B one way**. A native BF16 output and four FP32 gates cost 5,136 B against a 20,480 B BF16 trunk (3.98754×). Shipping a fresh FP32 base as well as one packet costs 51,216 B. [Outer-product theorem](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L39) · [Packet sizes](../qfn_activation_hc_traffic_experiments.py#L216)

With a common base $T_0$, $T_k=T_0+\sum_{s<k}j_so_s^\top$. A lazy log of one, two or three FP32 packets costs 10,256, 20,512 or 30,768 B. Each subsequent mixer still needs the correct intermediate state to compute its gates and output. Starting from four copies of $e$, the branch rows lie in the span of $e,o_0,\ldots,o_{k-1}$, giving rank bounds 1, 2 and 3 through the two Layer 0 writes, before PLE. Word-exact reconstruction replays each multiply, add and store rounding in order. The FP32 and BF16 packet tests reproduced every branch word at each of four steps. [Early span](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L97) · [Serialized operands and word comparison](../qfn_activation_hc_traffic_experiments.py#L167)

A fused write and norm can persist the updated trunk and accumulate its squared values while they are local. There are 48 attention→FFN, 46 uninterrupted FFN→next-attention and one FFN→terminal transition. The other interlayer edge passes through PLE. Removing one FP32 read at each direct boundary saves **$95\times40{,}960=3{,}891{,}200$ B/token** against separate write and norm. This saving assumes the updated trunk is still published. The packet saving assumes an available base at the destination. Charging both to the same transfer would count it twice. On one Ryzen 7 4700U core, the companion study measured separate versus fused write/norm at 11.18 vs 10.01 µs for a single token and 17.23 vs 11.74 µs per token for 512 rows, with identical stored trunk and normalized words. [Boundary count](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L87)

General HC and DeepSeek mHC allow $T_{s+1}=A_sT_s+j_so_s^\top$. Write $\Phi_{k,s}=A_{k-1}\cdots A_s$, with $\Phi_{k,k}=I$. Exact replay transports the base through all mixers and each gate through only the later ones,
$$
T_k=\Phi_{k,0}T_0+\sum_{s<k}(\Phi_{k,s+1}j_s)o_s^\top .
$$
For exactly doubly stochastic $A$, $A\mathbf1=\mathbf1$ and $\mathbf1^\top A=\mathbf1^\top$. Thus the common branch signal is fixed and a zero-sum difference signal stays zero-sum. A permutation can preserve all its difference energy. The invariance uses exact sums, including when an implementation approximates the constraint by finite Sinkhorn iterations. [Transported replay](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L136) · [Mode invariance](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L201) · [mHC formulation](https://arxiv.org/abs/2512.24880)

### H2 · Branch-Hadamard differential coding and a measured INT8 target

Let $Q=H_4/2$ be the normalized four-way Walsh–Hadamard transform. The first row of $QT$ is twice the branch mean, and the remaining rows vanish on a common signal. $Q^\top Q=I$ preserves Frobenius energy. A write in mode coordinates is $QT+(Qj)o^\top$. For centered equicorrelated branches with marginal variance $s$, the eigenvalues of $s[(1-\rho)I+\rho\mathbf1\mathbf1^\top]$ are $s(1+3\rho)$ once and $s(1-\rho)$ three times. The common-to-**one-differential-mode** energy ratios at $\rho=.90,.95,.98$ are **37, 77 and 197**. [Mode identities](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L248) · [Diagonalization](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L269)

For positive mode variances $v_i$, model distortions $d_i=cv_i2^{-2b_i}$ with common $c>0$. Fix $\sum b_i=4\bar b$. Their product is fixed, so AM–GM attains the minimum mean distortion when all four $d_i$ are equal. With $G=(\prod_i v_i)^{1/4}$, the optimum and uniform-to-optimal MSE ratio are
$$
b_i^*=\bar b+\tfrac12\log_2(v_i/G),\qquad
\frac{\mathrm{MSE}_{\rm uniform}}{\mathrm{MSE}_{\rm opt}}
=\frac{\mathrm{AM}(v)}{G}=[(1+3\rho)(1-\rho)^3]^{-1/4}.
$$
This gives **4.0546× at $\rho=.90$ and 13.3461× at $\rho=.98$** for admissible continuous rates. A nonnegative-rate constraint requires a new active set if a rate hits zero. Integer widths and stored scales have their own operating points. [Attaining allocation](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L319) · [Strict gain enclosures](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L387)

On 2,560 features, INT8/4/4/4 uses 6,400 code bytes plus 80 FP32 scales, one per 128 values per mode. At **6,720 B** the replay measured **2.81× / 11.47×** lower MSE than equal-byte INT5 at $\rho=.90/.98$. In the separate held-out Gaussian study, 32 calibration trunks set widths and 32 fresh trunks tested the direct branch INT8 error target. At $\rho=.98$, **9/6/6/5** used **8,640 vs 10,560 B** with 0.758× direct INT8 MSE, a **1,920 B (18.18%)** saving. The 6,720 B packet and the matched-error packet answer different rate–distortion questions. [Equal-byte replay](../qfn_activation_hc_traffic_experiments.py#L304) · [Matched-error byte arithmetic](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L413)

### H3 · Gain-folded centroid projections and downstream certificates

Independently normalize each branch $t_b$ with $r_b=\sqrt{\|t_b\|_2^2/H+\epsilon}$ and $h_b=t_b/r_b$. Write $n_b=\gamma_b\odot h_b$, where $\gamma_b$ is the effective learned gain. For `HC_down`, fold $W_b=D_b\operatorname{diag}(\gamma_b)$ offline, take $\bar h=\tfrac14\sum_b h_b$ and $\delta_b=h_b-\bar h$. Then
$$
Dn=(\sum_b W_b)\bar h+\sum_b W_b\delta_b,\qquad \sum_b\delta_b=0 .
$$
Apply the same construction separately to the injection matrix $J$. At **Layer 0 attention**, $t_b=e$ makes every $\delta_b=0$ even with unequal $\gamma_b$. Replacing four inputs by one in the $320+4$ output rows gives the exact **4×** $D+J$ FLOP and FP32 weight-byte reductions in the scorecard. The HC-up matrix, mixed read and write still execute. Regrouped dots or requantized folded weights require a separate floating-point comparison. In the full-width study with BF16 operands, FP32 accumulation and BF16 output, the fold changed 4,020 of 9,600 tested output words. [Gain folding](../MLResearch/HCCentroidAndRMSNormBounds.lean#L58) · [Unequal-gain replay](../qfn_activation_hc_traffic_experiments.py#L470)

On later reads, omitting a set $S$ gives the signed projection residual $\sum_{b\in S}W_b\delta_b$, with norm at most $E_D=\sum_{b\in S}\|W_b\|_{\rm op}\|\delta_b\|_2$. For a candidate $\tilde y$, $(1+\tau)E_D\le\tau\|\tilde y\|_2$ suffices for $\|y-\tilde y\|_2\le\tau\|y\|_2$ by the triangle inequality. Use the injection matrix's own bound $E_J$ for its four logits. Reading the summed bank plus three residual banks still costs four block reads. [Omitted-branch certificate](../MLResearch/HCCentroidAndRMSNormBounds.lean#L101) · [Relative-error test](../MLResearch/HCCentroidAndRMSNormBounds.lean#L111)

For gain-free RMSNorm $N(x)=x/r_x$, lift $x$ to $(x,\sqrt{H\epsilon})$ and $y$ to the same extra coordinate. The squared distance splits into a nonnegative radial square and the product of the lifted radii times the squared angular distance. Dropping the radial term and projecting onto the first $H$ coordinates gives the sharp two-radius bound for $H>0,\epsilon>0$,
$$
\|N(x)-N(y)\|_2\le \frac{\|x-y\|_2}{\sqrt{r_xr_y}}
\le\frac{\|x-y\|_2}{\sqrt{\epsilon}} .
$$
Equal-radius inputs attain the first inequality. Nonzero opposite inputs tending to zero approach the uniform constant. A branch gain contributes a factor $\|\gamma_b\|_\infty$. [Lifted distance identity](../MLResearch/HCCentroidAndRMSNormBounds.lean#L132) · [RMSNorm certificate](../MLResearch/HCCentroidAndRMSNormBounds.lean#L167)

At fixed $n$ with $M_n=\max_i\|n_{:,i}\|_2$, the HC read applies SiLU to $Dn/4$, then $U$, sigmoid and a four-way weighted mean. The SiLU slope bound $11/10$ and sigmoid slope bound $1/4$ give $\|\Delta m\|_2\le(M_n/16)\|U\|_{\rm op}(11/10)(E_D/4)$. For $j=2\sigma(Jn/4)$, $\|\Delta j\|_2\le E_J/8$, so at fixed $o$ the Frobenius write error is at most $\|o\|_2 E_J/8$. When $o$ also changes, add $\|j'\|_2\|\Delta o\|_2$ for the new gates $j'$. Repeated writes require propagating the changed trunk into the next normalization and gate evaluation. [Read bound](../MLResearch/HCCentroidAndRMSNormBounds.lean#L268) · [Write bound](../MLResearch/HCCentroidAndRMSNormBounds.lean#L235) · [96-write rollout](../qfn_activation_hc_traffic_experiments.py#L422)

### H4 · Folded and online Hadamard AllReduce

For rank partials $o_p=W_pu_p$, let $Q$ apply $H_{64}/8$ independently to each of the 40 feature blocks. Orthogonality gives
$$
Q^\top\sum_p(QW_p)u_p=Q^\top\sum_p Q(W_pu_p)=\sum_p o_p .
$$
Scalar routed and shared expert weights commute with $Q$. This permits folding the output side of $W_O$, GDN `ssm_out` or expert down projections without moving a gate through a nonlinearity. An offline fold saves the pre-reduction butterfly. Re-encoding a folded weight as $QW_p+E_p$ adds the decoded error $Q^\top\sum_p E_pu_p$. Online rotation uses the original weights. Its six butterfly stages take $6H=15{,}360$ adds/subtracts per row, **0.04883%** of a full $2H(6144)$ projection, or **0.1953%** of a TP4 rank's ideally sharded projection. The inverse, scaling, packing and launches are additional costs. [Folding identity](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L40) · [Stored-weight residual](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L49) · [Online cost](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L67)

**Error per reduction.** The replay uses eight FP32 rows of width 2,560 at TP4, with a clipped heavy-tailed background and three spikes per row. Crest 20 is the whole-row peak/RMS ratio. Each K64 block has its own FP32 peak. With one quantization per partial, relative $L_2$ error of the completed sum goes **1.314% → 0.489% for INT8**, **5.160% → 1.985% for INT6**, and **19.500% → 8.894% for INT4**. For symmetric nearest integer quantization with $L=2^{b-1}-1$ positive levels and representable peak $M$, at least one endpoint is exact. The sharp block bound is $\sqrt{63}M/(2L)$, attained with 63 half-cell errors. A pure spike is exactly representable in either domain. [Crest construction and measurement](../qfn_activation_hc_traffic_experiments.py#L555) · [Peak-bound proof](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L74)

In exact reduction arithmetic the squared output error is $\|\sum_p e_p\|_2^2$, where $e_p$ is the error in the rotated partial. Aligned errors of norm $\eta$ can reach $P\eta$ in norm. Zero pairwise cross moments give additive expected **squared** error. The independent centered stochastic replay gives expected/sampled squared norms of 0.2116/0.2102 at TP1 and 1.6931/1.6865 at TP8. At fixed trunk and fixed write gates, an output perturbation $e$ causes $\Delta T=je^\top$ and $\|\Delta T\|_F=\|j\|_2\|e\|_2$. This prices the immediately following write. Later gates are recomputed. [Rounding replay](../qfn_activation_hc_traffic_experiments.py#L593) · [Rank cross terms](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L182) · [Downstream write](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L286)

**Wire protocol.** Let $F=4BH$ be a full FP32 partial and $C$ its encoded size. One K64 record occupies 256 B in FP32, 128 B in BF16, or 68/52/36 B in scaled INT8/6/4. Independent rank-local peaks require decoding before summation. AllGather of every compressed partial sends $(P-1)C$ per rank. Sending compressed shards to owners and returning completed FP32 shards costs $a(C+F)$. Encoding the completed owner shards before AllGather costs $2aC$ with a second quantization. The FP32 ring costs $2aF$. At TP4, $B=4096$, across 96 sites, the FP32 logical payload is 4,026,531,840 B. FP32 ring sends are **6,039,797,760 B/rank**, BF16 ring sends are **3,019,898,880**, and two-pass owner sends are **1,604,321,280 INT8** or **849,346,560 INT4 B/rank**, factors **3.765× and 7.111× against FP32**. The $B=8$ crest figures above have one rounding per partial. In the separate $B=512$ crest-20 study, encoding the completed shard raised rotated INT8 error from 0.492% to 0.716% and INT4 from 8.933% to 13.042%. [Owner protocol](../qfn_activation_hc_traffic_experiments.py#L618) · [Wire laws](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L293) · [96-site totals](../qfn_activation_hc_traffic_experiments.py#L1076)

### H5 · Sequence- and branch-parallel HC

**Sequence ownership.** Replace the row-parallel output AllReduce by **ReduceScatter$(o)$ + AllGather$(m)$** around a row-local HC write and the following read. Each owner holds all four branches and the complete reduced output for its rows. It publishes the next $H$-wide mixed rows in original token order for attention or FFN. At equal widths and balanced shards each leg sends $aB(4H)$, giving **0 extra wire bytes** compared with the ring. At $B=4096$ the FP32 trunk occupies **160 MiB/GPU replicated, 80 MiB at TP2, 40 MiB at TP4**. Row-local HC work falls by the same factors. The FP32 replay at TP2 and TP4 matched the mixed read, updated trunk and next read bit-for-bit, using the same per-element reduction order, accumulator precision and row kernel. With uneven rows the largest shard owns $\lceil B/P\rceil$ rows. At single-token decode only one rank owns the row. Sequence sharding retains the full HC weights per rank. [Token-order and word replay](../qfn_activation_hc_traffic_experiments.py#L755) · [Conservation proof](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L323)

**Branch ownership.** Assign whole branches to TP2 or TP4 ranks. Branch RMSNorm stays local. Column-shard $D,J$ by input branch, sum their 320 and four preactivations **before** SiLU and sigmoid, then row-shard $U$ and sum the $H$-wide mixed read. The core output reduction still supplies the complete $o$ to every owner. Partitioning finite sums proves exact equivalence over the reals. The rational replay fixes the nonlinear values and reproduces every assembled branch. A floating-point regrouping can change the sum order. The extra logical payloads are **$4(320+4)+4(2560)=1{,}296+10{,}240=11{,}536$ B/row**. They add 11,536 B/rank at TP2 or 17,304 B/rank at TP4 in a ring. [Branch proof](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L333) · [Branch replay](../qfn_activation_hc_traffic_experiments.py#L785)

**Hardware crossover.** For one interior mixer, assume one cold $D,U,J$ weight pass $W=7{,}127{,}040$ B (Q8_0 $D,U$, FP32 $J$), three FP32 trunk traversals $S=122{,}880$ B/row and $C_h=11{,}536$ extra logical B/row. Let $D$ be effective HBM bandwidth, $L$ directional link bandwidth, $\lambda$ per-call overhead, and $A=2(P-1)\alpha+\lambda$ the ring startup including per-step latency $\alpha$. For serial exposed transfers, branch beats replicated exactly when $a(W+BS)/D>2aBC_h/L+2A$. It beats sequence when $aW/D>2aBC_h/L+2A-\lambda$. Sequence beats replicated when $aBS/D>\lambda$. At zero startup, the strict upper batch limits for branch versus **replicated / sequence** are as follows for either TP2 or TP4. [All three crossover proofs](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L367) · [Exact rational thresholds](../qfn_activation_hc_traffic_experiments.py#L822)

- **PCIe at 25 GB/s.** For HBM at 1, 2 and 3 TB/s respectively, the limits are $5568/625$ / $5568/721$ (**8.91 / 7.72**), $2784/673$ / $2784/721$ (**4.14 / 3.86**), and $1856/689$ / $1856/721$ (**2.69 / 2.57**).
- **NVLink at 450 GB/s.** The corresponding limits are all batches / $100224/721$ (**all / 139.01**), all batches / $50112/721$ (**all / 69.50**), and $1152/5$ / $33408/721$ (**230.40 / 46.34**).

With warm weights ($W=0$), positive batch and zero startup, branch beats replicated iff **$L/D>2C_h/S=721/3840$** (threshold **18.776%** rounded). It loses the cold-weight advantage over sequence sharding. These crossovers depend on the three-traversal schedule. Fusion, overlap and startup change the exposed cost. [Warm-weight threshold](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L391)

### H6 · Lossless Q8_0 records at a pipeline boundary

A PP cut carrying one full FP32 QFN trunk needs 40,960 B/row. For a boundary already carrying Q8_0, the reference is the dense sequence of $N=320$ fixed $w=34$ B records, each with an FP16 scale and 32 signed codes. A bitmap marks the $Z$ records identical to a canonical zero and transmits the remaining literals in order. The packet size is $\lceil N/8\rceil+(N-Z)w$. It beats $Nw$ iff $Zw>\lceil N/8\rceil$. Here **$Z=2$** pays for the **40 B bitmap** (10,852 B), and **$Z=160$** gives **5,480 vs 10,880 B**. A dictionary of $U$ distinct full records costs $4+Uw+\lceil N\lceil\log_2 U\rceil/8\rceil$ B for a nonempty row. For $U=4$, that is **$4+136+80=220$ B**. Byte equality includes the scale even when all code bytes are zero. The replay also round-trips an all-zero row and a partial bitmap byte. The endpoint must already agree on framing and record count. Checkpoint duplicate and zero rates remain unmeasured. [Packed encoders and decoders](../qfn_activation_hc_traffic_experiments.py#L913) · [Lossless byte ledger](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L657)

## 2. Direct Implementation Wins & Soundness Audits Over Llaminar `b175b9e5`

### Pinned operator and cost ledger

The audit covers revision `b175b9e5d2b7643b18d6664db358e2bd9be90da0`. Its ordinary replicated HC graph is the implementation baseline here. Use one FP32 row per rank, a separate floating down activation, materialized read logits and a paired write. Let $T=40{,}960$ B for the trunk or another four-branch row, $V=10{,}240$ B for a mixed row or block output, $d=1{,}280$ B for the down projection, and $g=16$ B for four injection logits. The ledger ends at the HC interfaces. The core attention/FFN, weights, optional quantization banks and PLE have separate operands. [Published geometry](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpPublishedGeometry.h#L14-L20) · [Layer and expert schedule](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpConfig.cpp#L147-L176) · [Read stages](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.cpp#L320-L356) · [Write stages](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.cpp#L410-L435)

| Pinned operator or boundary | Logical operands per row per rank | Verified total |
|---|---|---:|
| Ordinary paired read and write | Trunk $3T$ (norm read, update read, update write). Normalized $4T$ (publish, down, mix, inject). Read logits $2T$ (publish, mix). Raw and activated down $4d$ despite aliased storage. Mixed output and block input $2V$. Injection logits $2g$. [Ordinary graph operands](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.cpp#L388-L435) · [Down alias](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen/QwenGraphBaseResidual.cpp#L76-L85) | **394,272 B/sublayer**, 788,544 B/layer |
| Terminal read | Trunk $T$, normalized $3T$, read logits $2T$, down $4d$, mixed output $V$. Terminal needs no injection. [Terminal builder](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.cpp#L401-L409) · [Replication policy](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpSchema.h#L27-L46) | **261,120 B** |
| Ordinary complete token | $96(394{,}272)+261{,}120$ per rank. Multiply by the number of replicated ranks for the aggregate. [Replicated stage roles](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpSchema.h#L68-L87) · [Operand ledger](../MLResearch/HCCentroidAndRMSNormBounds.lean#L321) | **38,111,232 B/token/rank**, **152,444,928 B/token at TP4** |
| Trunk only | 193 reads and 96 writes give $289T$. In the fully separate CPU/CUDA two-scan norm schedule add one scan for each of 97 norms, giving $386T$. ROCm's register path at this width retains the input values for normalization. [CPU scans](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cpu/qwen4exp/CPUQwen4ExpSIMD.h#L118-L156) · [CUDA input scan](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/GPUBranchRMSNormBody.cuh#L266-L310) · [CUDA norm reload](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/GPUBranchRMSNormBody.cuh#L237-L247) · [GPU norm dispatch](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/GPUQwen4ExpKernels.cuh#L93-L148) | **11,837,440 operand B/rank** vs **15,810,560 two-scan B/rank** per token |

### Recoverable work and work already shared

**Write-to-norm boundaries.** PLE interrupts the Layer 0 FFN→Layer 1 attention edge. Of the other 95 direct writes, each eligible unfused edge can remove one $T$ reread, **3,891,200 B/token/rank** in the ordinary graph. Its operand ledger then falls **38,111,232 → 34,220,032 B/token/rank**. This is the opportunity relative to the fully separate graph. The adjacent GPU kernel already stages updated values while publishing the full trunk, and the terminal rewrite checks execution role and phase. A retained ROCm previous-write input named `prev_write_residual` is a **full base trunk**. The packet-sized inputs are the block output and four gate logits, which the kernel maps to write coefficients. One retained QSA path stores the update and later rereads it. Counting only the packet at every prefix would underprice that path. [PLE insertion](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpGraph.cpp#L854-L859) · [Terminal rewrite guard](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen/QwenGraphBaseResidual.cpp#L460-L477) · [Adjacent kernel](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/GPUQwen4ExpKernels.cuh#L450-L535) · [Previous-write input and output extents](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/qwen4exp/RetainedROCmPrefillGDNStage.cpp#L179-L201) · [QSA previous write](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L263-L298) · [QSA reread and mixed outputs](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L1745-L1761) · [Ordinary-graph subtraction](../qfn_activation_hc_traffic_experiments.py#L1076)

**Layer 0 and terminal selection.** The embedding expansion broadcasts one vector into four physical branch rows. A broadcast view represents the input in 10,240 B, and consuming the original embedding directly can elide the 40,960 B expansion store. For the first attention $D+J$, pre-summed gain-folded blocks give the exact real **4×** collapse in Section 1. The FP32 weight comparison assumes equal storage width before and after folding. At the terminal end, final normalization currently precedes LM-head row selection. On last-logit-only prefill with $m\ge1$ live rows, selecting the requested trunk row first removes **$(m-1)\times261{,}120$ ordinary HC operand B/rank**, before selection cost. Preserve any raw terminal rows requested by MTP or prefix state. [Four-copy store](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/GPUQwen4ExpKernels.cuh#L295-L309) · [Read stages](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.cpp#L320-L356) · [Write stages](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.cpp#L410-L435) · [Terminal ordering](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen/QwenGraphBase.cpp#L2454-L2475) · [MTP raw-row selection](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen/QwenGraphBase.cpp#L2164-L2179) · [Terminal arithmetic](../MLResearch/HCCentroidAndRMSNormBounds.lean#L347)

**Sequence-parallel HC.** The schema replicates HC operands and stage roles across core TP participants. At an interior boundary with an attention output sum and a combined FFN sum, sequence owners can apply the existing row function between ReduceScatter$(o)$ and AllGather$(m)$. At TP4, $B=4096$, this prices **160 → 40 MiB trunk/GPU, 4× fewer HC rows/GPU and 0 extra wire bytes** vs the balanced FP32 ring. The FP32 word comparison holds the reduction tree, row kernel and token order fixed. PLE, raw terminal consumers and actual collective selection must follow the chosen ownership. [Replication policy](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpSchema.h#L27-L46) · [Replicated stage roles](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpSchema.h#L68-L87) · [Attention sum and guards](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen/QwenGraphBase.cpp#L5458-L5491) · [Combined and separate FFN sums](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen35moe/Qwen35MoEGraph.cpp#L3072-L3148) · [Sequence replay](../qfn_activation_hc_traffic_experiments.py#L755)

**Branch-parallel HC.** Each paired read has two Q8_0 $320\times10{,}240$ banks (opposite orientations), a 10,240-element FP32 gain and four FP32 injection rows. That is **7,168,000 B** per paired mixer and **7,004,160 B** at terminal without $J$. The complete replicated inventory is **$96(7{,}168{,}000)+7{,}004{,}160=695{,}132{,}160$ B/rank**, **2,085,396,480 B extra at TP4** over one copy. This is a weight footprint. Amortization across rows depends on cache residency. Sharding branches across four owners can eliminate those redundant weight copies. Its two additional HC reductions must carry 11,536 logical B/row before collective multiplication. [Replication policy](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpSchema.h#L27-L46) · [Read stages](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.cpp#L320-L356) · [Write stages](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.cpp#L410-L435) · [Q8_0 bytes](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/tensors/BlockStructures.h#L57-L64) · [Weight ledger](../MLResearch/HCCentroidAndRMSNormBounds.lean#L338)

**Ordinary PLE accepted history.** Nine chronological four-branch rows and two 32-bit token IDs occupy $9T+8=368{,}648$ B. The commit reads and writes the next bank, then the promotion reads and writes the same number of bytes into accepted storage. This is **1,474,592 B/commit** per request or chunk. Transferring ownership of the completed bank saves the promotion's **737,296 B/commit**. For one-token decode (M1), a circular nine-row history plus a two-token ring needs just $2(T+4)=81{,}928$ local read/write B, saving **1,392,664 B/token** before cursor metadata. These alternatives require chronological convolution taps, correct accepted-prefix and verifier state, and valid addresses under graph capture. [Current commit and promotion dependency](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/qwen4exp/Qwen4ExpAuxiliaryState.cpp#L530-L547) · [Convolution and history commit](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/qwen4exp/GPUQwen4ExpKernels.cuh#L1083-L1138) · [Promotion copies](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/qwen4exp/Qwen4ExpAuxiliaryState.cpp#L80-L95) · [History arithmetic](../MLResearch/HCCentroidAndRMSNormBounds.lean#L332)

**Dead GDN scratch and native PP.** The retained ROCm GDN `ssm_out` split selector returns one and the projection selects the direct output. The layout still reserves $2\min(M,128)\times10{,}240$ B at capacity $M$, or **2,621,440 B** for $M\ge128$. This is a reusable scratch reservation. The larger of the two overlaid regions determines the change to peak arena size. In native pipeline generation, the pinned transfer explicitly sends `residualWidth()` FP32 elements, or 40,960 B/QFN row. The lossless H6 comparison starts at an already encoded Q8_0 interface. [GDN selectors](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNLayout.hip.inc#L85-L99) · [GDN reserved banks](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNLayout.hip.inc#L194-L222) · [GDN direct destination](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc#L4056-L4064) · [PP send datatype/count](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/local_execution/orchestrators/PipelineDeviceGeneration.cpp#L2194-L2209)

### Live soundness, sizing and accounting findings

Here $M$ is the reserved row capacity and $m$ the live row count. The first two comparisons measure the highest addressed **extent** in whole rows, including gaps between planes. Source inspection establishes the layout disagreement. The Python replay and Lean theorems check the integer inequalities. GPU execution and physical memory effects were outside the audit. [Arithmetic replay](../qfn_activation_hc_traffic_experiments.py#L1006)

| Pinned path | Source contract and numerical witness | Correction |
|---|---|---|
| **ROCm QSA $W_O$ split-K** | The partial bank reserves $3\min(M,256)$ FP32 output rows. With two planes separated by $M$, the extent is $M+m$ rows even though only $2m$ rows hold partials. At **$M=1024,\ m=1$**, **$1025>768$**. [QSA selector](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSALayout.hip.inc#L120-L125) · [QSA allocation](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSALayout.hip.inc#L203-L217) · [QSA output destination](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L3098-L3104) · [Producer stride](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L1150-L1160) · [Reducer stride](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc#L2414-L2436) | Derive reserved extent and both producer/reducer strides from one layout. [QSA extent witness](../MLResearch/HCCentroidAndRMSNormBounds.lean#L355) |
| **ROCm HCFFN router split-K** | The partial bank reserves $\max(5M,20\min(M,128))$ rows of 512 FP32 scores. The seven-split path uses capacity stride, requiring $6M+m$. At **$M=512,\ m=128$**, **$3200>2560$**. The selector also has a two-split short-Q8 case. [Router selector](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNLayout.hip.inc#L118-L126) · [Router allocation](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNLayout.hip.inc#L430-L436) · [Router producer](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNCommon.hip.inc#L2655-L2663) · [Router plane stride](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNCommon.hip.inc#L2848-L2852) · [Router addressing](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNCommon.hip.inc#L3028-L3043) | Size the bank for every supported split/stride combination or use the same compact planes throughout. [Router extent witness](../MLResearch/HCCentroidAndRMSNormBounds.lean#L360) |
| **`TPAllreduceStage` BF16 pricing vs `LocalTPContext` FP32 submission** | For an explicit BF16 transport request on an FP32 tensor the stage charges two bytes per element. The grouped local conversion predicate selects FP16 only. The ordinary grouped path forwards the original FP32 dtype to the backend. At $H=2560$ the estimator prices **5,120 B**, while the submitted wire operand is **10,240 B**, a **2× underpricing** before any topology multiplier. [BF16 pricing](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/TPAllreduceStage.cpp#L194-L211) · [Conversion gate](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/collective/LocalTPContext.cpp#L1168-L1175) · [Precision predicate](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/collective/AllreducePrecisionPolicy.h#L71-L77) · [Original dtype forwarded](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/collective/LocalTPContext.cpp#L1358-L1384) · [Backend submission](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/collective/LocalTPContext.cpp#L4761-L4771) | Price the resolved backend dtype and effective element count, or implement a matching BF16 transport path. [Pricing ledger](../MLResearch/HCCentroidAndRMSNormBounds.lean#L351) |

## 3. Honestly Refuted / Narrowed Ideas (Formally Proved & Experimentally Confirmed)

The algebraic barriers below have Lean statements in Section 4. The FP32 cancellation, Pearson/error pair and E4M3 percentages are measurements of the specified arithmetic and synthetic data. Their proofs concern the underlying identities or sufficient bounds.

| Claim tested | Counterexample or limiting measurement | Surviving condition |
|---|---|---|
| **Every DeepSeek mHC / general HC write has a rank-one delta** | Take $T=I$, $o=0$ and $A=P_4$, the cyclic permutation on four branches. Each row and column sums to one, yet **$\operatorname{rank}(P_4-I)=3$**. The fixed space is the common line. [Rank proof](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L165) · [Four-cycle replay](../qfn_activation_hc_traffic_experiments.py#L216) | The injection alone has rank at most one. The full delta includes $(A-I)T$. Replay needs the ordered products in H1. |
| **A shared-base lazy log always saves bytes and may round once** | At $k=4$, **41,024 > 40,960 B** in FP32 and **20,544 > 20,480 B** with BF16 outputs and FP32 gates. Both lose **64 B**. At this step, rounding once changed **5,250/10,240 FP32** and **4,241/10,240 BF16** entries in the repository fixture. [Strict cutoff](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L81) · [Word replay](../qfn_activation_hc_traffic_experiments.py#L167) | One through three packets save bytes with a shared base. Reproduce every intermediate store for word equality. |
| **Incremental FP32 squared norms can replace direct sum of squares** | For $t$ nearly cancelling $o$ and $j=1$, the real polarization identity gives three large terms. In binary32 it yields **$-9.77\times10^{-4}$** against the direct **$+2.56\times10^{-5}$**. Clamping the negative result to zero still changes the norm. [Real identity](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L121) · [Cancellation replay](../qfn_activation_hc_traffic_experiments.py#L216) | Accumulate squared updated values in the fused write using the required reference reduction schedule. |
| **A previous token is always a cheaper predictor** | $\lVert x-y\rVert ^2<\lVert x\rVert ^2$ iff $2\langle x,y\rangle>\lVert y\rVert ^2$. Equal nonzero norms require **$\cos\theta>1/2$**. Equality gives a tie, and orthogonal tokens **double** the energy. [Cosine criterion](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L427) · [Temporal replay](../qfn_activation_hc_traffic_experiments.py#L304) | The decoder needs a synchronized predictor. Energy reduction saves bytes only when the encoder can lower the rate or omit records. |
| **Shared rank-one outputs force positive branch correlation** | Start four branches at a nonzero centered $e$. Set **$o=-e,\ j=(0.5,0.5,1.5,1.5)$**. The new rows are $e/2,e/2,-e/2,-e/2$. Four cross-pairs have cosine and Pearson correlation $-1$, and the six-pair mean dot is $-\lVert e\rVert ^2/12$. [Antiparallel witness](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L444) · [Positive-gate replay](../qfn_activation_hc_traffic_experiments.py#L304) | Shared updates alone guarantee no positive lower bound on cross-branch correlation. Measure the mode energies entering the codec. |
| **High Pearson correlation certifies dropping centroid residuals** | At the Layer 47 FFN read of the 96-write, $H=24$ rollout, near-tied gates gave Pearson **0.99999998** and relative $D$ error **0.008%**. Mild gates still gave **0.9579**, yet error reached **11.849%**. The separate full-width rollout also found no later reads meeting its 1% certificate for mild gates. [Rollout](../qfn_activation_hc_traffic_experiments.py#L422) · [Projection certificate](../MLResearch/HCCentroidAndRMSNormBounds.lean#L101) | Bound actual residual norms after normalization and their projected contribution for the requested row and matrix. |
| **Carry an attention $D$ projection into the FFN by adding the input delta** | $D_{\rm attn}n+D_{\rm attn}(n'-n)-D_{\rm ffn}n'=(D_{\rm attn}-D_{\rm ffn})n'$. With **$D_{\rm attn}=0,\ D_{\rm ffn}=I$**, the candidate loses the whole $(3,4)$ output. [Mismatch identity](../MLResearch/HCCentroidAndRMSNormBounds.lean#L308) · [Two-coordinate witness](../qfn_activation_hc_traffic_experiments.py#L503) | Reuse is exact when the matrix difference annihilates this input. Each sublayer has its own frozen weights. |
| **A fixed $H_{64}$ always improves block quantization** | A K64 with **63 ones and one minus one** is raw INT4-exact. Its rotated magnitudes are $31/4$ once and $1/4$ on 63 lanes, giving inverse-rotated $L_2$ error **1.98431 vs 0**. On TP4 crest-20 rows, E4M3FN FP8 **worsened from 1.599% to 2.570%** relative $L_2$. [Off-grid theorem](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L147) · [INT4 and FP8 controls](../qfn_activation_hc_traffic_experiments.py#L648) | The peak-based envelope and realized error have different comparisons. Test the format and distribution together. |
| **One-pass scaled-INT8 AllGather always beats a standard FP32 ring** | At TP8, $(P-1)68=\mathbf{476}$ vs $2(7/8)256=\mathbf{448}$ sent B/rank per K64. The four-byte scale travels with every partial. [TP8 proof](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L312) · [Packet exchange](../qfn_activation_hc_traffic_experiments.py#L618) | AllGather saves bytes iff $PC<2F$. Owner reduction has different return traffic and, for a compressed return, an additional rounding. |
| **A fresh rank-$r$ subspace reduces decode payload, or independently low-rank partials ensure a shared fit** | A fresh basis and coefficients need $r(B+H)<BH$. At **$B=1$ only $r=0$** can save words. Four rank-$r$ identities on disjoint supports sum to $I_{4r}$, giving optimal relative Frobenius error **$\sqrt{3/4}=86.60\%$** under any one rank-$r$ fit. [Fresh factors](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L410) · [Sharp rank loss](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L447) · [Rank-eight replay](../qfn_activation_hc_traffic_experiments.py#L947) | A cached shared orthonormal basis $V$ needs only $Br$ coefficient words and is exact iff $(\sum_pX_p)(I-VV^\top)=0$. Independently gathered fresh factors must also cover their AllGather volume. |
| **Sparse exceptions or Hadamard INT8 dominate at equal wire cost** | Top-14 six-bit indices plus FP16 literals, an INT4 tail on 50 lanes and one FP32 scale occupy 540 bits, padded to **68 B/K64**, the scaled-INT8 budget. $x=Q^\top(127,1,0,\ldots)$ is exact only for Hadamard INT8. $(1,\tfrac12,0,\ldots)$ is exact only for the sparse codec. [Two-sided theorem](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L518) · [Packed witnesses](../qfn_activation_hc_traffic_experiments.py#L947) | Select a codec using the actual block or innovation distribution and include exception indices, peaks and tail padding. |

## 4. Complete one-to-one Lean 4 theorem traceability matrix

The three modules contain **28 + 24 + 28 = 80 public theorems**. Each row links to its declaration in source order. The byte and FLOP theorems price the specified layouts. Word comparisons, measured codec errors and the pinned source audit provide the corresponding implementation evidence.

### HCDeltaTrunkAndBranchCoding (28)

| Public theorem | Category | Verified statement |
|---|---|---|
| [trunk_write_delta](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L39) | Accuracy / Soundness | Subtracting the base from an additive write leaves $jo^\top$ entrywise, of rank at most one. |
| [trunk_write_rank_one](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L49) | Accuracy / Soundness | If both factors are nonzero the write delta attains rank one. |
| [additive_replay](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L62) | Accuracy / Soundness | After $k$ additive steps each entry equals the initial entry plus its sum of gated outputs. |
| [single_packet_bytes](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L74) | Effectiveness / Dominance | FP32 uses 10,256 vs 40,960 B, saving 30,704 B. BF16 with FP32 gates uses 5,136 vs 20,480 B. |
| [lazy_log_break_even](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L81) | Counterexample / Barrier | The FP32 log is strictly smaller exactly for $k\le3$. Four packets exceed the full trunk by 64 B. |
| [direct_boundary_read_bytes](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L87) | Effectiveness / Dominance | Removing the Layer 0 FFN→PLE edge leaves 95 writes. One FP32 trunk read per edge totals 3,891,200 B. |
| [replicated_branch_span](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L97) | Accuracy / Soundness | From equal initial rows, each branch lies in the span of the embedding and the first $k$ outputs. Its dimension bounds trunk rank by $k+1$. |
| [trunk_norm_polarization](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L121) | Accuracy / Soundness | The updated squared norm is the old energy plus the gated cross term and the squared-gate output energy in real arithmetic. |
| [transported_replay](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L136) | Accuracy / Soundness | Ordered mixer products act on the base and on each earlier gate, giving the exact trunk after $k$ mixed writes. |
| [four_cycle_doubly_stochastic](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L153) | Accuracy / Soundness | The four-cycle permutation has nonnegative entries and unit row and column sums. |
| [four_cycle_delta_rank](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L165) | Counterexample / Barrier | The four-cycle minus identity has rank three, including as a full update of the identity trunk with zero injection. |
| [stochastic_mode_invariance](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L201) | Accuracy / Soundness | Unit row sums fix the constant vector. Unit column sums preserve the zero-sum subspace. |
| [hadamard_orthogonal](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L218) | Accuracy / Soundness | The normalized four-way matrix is symmetric, orthogonal, and its own inverse. |
| [hadamard_parseval](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L228) | Accuracy / Soundness | The sum of the four squared branch coordinates is invariant under the transform. |
| [hadamard_frobenius](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L235) | Accuracy / Soundness | Columnwise Parseval preserves the entire trunk's squared Frobenius norm. |
| [hadamard_write](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L241) | Accuracy / Soundness | Changing branch coordinates transforms only the gate factor of the rank-one write. |
| [hadamard_common_and_differential](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L248) | Accuracy / Soundness | The common mode is half the branch sum. Each other row sums to zero and annihilates constant signals. |
| [equicovariance_diagonalization](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L269) | Accuracy / Soundness | The transformed covariance is diagonal, with one $s(1+3\rho)$ and three $s(1-\rho)$ entries. |
| [variance_concentration_ratios](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L284) | Effectiveness / Dominance | Common-to-differential variance ratios are exactly 37, 77 and 197 at correlations .90, .95 and .98. |
| [coding_mse_lower_bound](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L302) | Accuracy / Soundness | For positive mode variances and mean rate $r$, AM–GM gives a lower bound on mean distortion of $G4^{-r}$ under the unit-constant model. |
| [optimal_bits_attain](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L319) | Effectiveness / Dominance | The logarithmic real-valued allocation spends exactly $4r$, equalizes every mode distortion and attains the lower bound. |
| [equicovariance_mse_gain](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L351) | Effectiveness / Dominance | For positive mode variances, uniform-to-optimal MSE is $[(1+3\rho)(1-\rho)^3]^{-1/4}$ independently of scale and rate. |
| [equicovariance_gain_bounds](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L387) | Effectiveness / Dominance | The gains lie strictly between 4.05461 and 4.05462 at .90, and between 13.34607 and 13.34608 at .98. |
| [packed_hadamard_bytes](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L407) | Effectiveness / Dominance | INT8/4/4/4 and 80 four-byte scales take 6,720 B. The FP32 and BF16 ratios exceed 6.09 and 3.04. |
| [matching_int8_bytes](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L413) | Effectiveness / Dominance | The 9/6/6/5 ledger saves 1,920 of 10,560 B at equal scale overhead, a fraction $2/11$. |
| [temporal_delta_break_even](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L419) | Accuracy / Soundness | Differencing reduces squared energy exactly when twice the cross inner product exceeds the predictor energy. |
| [temporal_delta_equal_norm](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L427) | Counterexample / Barrier | For equal positive lengths the strict cutoff is cosine $>1/2$. Orthogonality doubles squared energy. |
| [antiparallel_branch_witness](../MLResearch/HCDeltaTrunkAndBranchCoding.lean#L444) | Counterexample / Barrier | Positive gates applied to $-e$ produce two rows each of $e/2$ and $-e/2$, with negative mean pair inner product. |

### HCCentroidAndRMSNormBounds (24)

| Public theorem | Category | Verified statement |
|---|---|---|
| [gain_fold_mul_vec](../MLResearch/HCCentroidAndRMSNormBounds.lean#L58) | Accuracy / Soundness | Column-scaling a projection by its branch gain exactly implements gain followed by the projection. |
| [centroid_residual_sum](../MLResearch/HCCentroidAndRMSNormBounds.lean#L66) | Accuracy / Soundness | The four deviations from the normalized centroid sum to zero at every feature. |
| [centroid_projection_decomposition](../MLResearch/HCCentroidAndRMSNormBounds.lean#L71) | Accuracy / Soundness | The summed folded matrix on the centroid plus the individual folded residual images equals the original projection. |
| [layer_zero_projection_collapse](../MLResearch/HCCentroidAndRMSNormBounds.lean#L80) | Accuracy / Soundness | Equal input branches give equal normalized inputs, zero residuals and a single folded projection with arbitrary branch gains. |
| [layer_zero_projection_ledger](../MLResearch/HCCentroidAndRMSNormBounds.lean#L95) | Effectiveness / Dominance | First-read $D+J$ FLOPs and equal-width FP32 weight bytes both fall by exactly four. |
| [omitted_branch_l2_bound](../MLResearch/HCCentroidAndRMSNormBounds.lean#L101) | Accuracy / Soundness | Any omitted subset's summed image norm is bounded by the sum of its valid block operator bounds times residual norms. |
| [relative_error_certificate](../MLResearch/HCCentroidAndRMSNormBounds.lean#L111) | Accuracy / Soundness | An absolute error bound $E$ satisfying $(1+\tau)E\le\tau\lVert \tilde y\rVert $ certifies error at most $\tau\lVert y\rVert $ for $\tau\ge0$. |
| [lifted_rms_identity](../MLResearch/HCCentroidAndRMSNormBounds.lean#L132) | Accuracy / Soundness | Appending $\sqrt{H\epsilon}$ gives an exact radial-plus-angular squared-distance identity, including the appended coordinate. |
| [rms_norm_lipschitz](../MLResearch/HCCentroidAndRMSNormBounds.lean#L167) | Accuracy / Soundness | The RMS-normalized distance is at most the input distance divided by $\sqrt{r_xr_y}$, and hence by the $\sqrt\epsilon$ floor. |
| [inject_gate_lipschitz](../MLResearch/HCCentroidAndRMSNormBounds.lean#L219) | Accuracy / Soundness | The scalar map $2\sigma(z/4)$ is $1/8$-Lipschitz on the unscaled logit. |
| [inject_l2_lipschitz](../MLResearch/HCCentroidAndRMSNormBounds.lean#L229) | Accuracy / Soundness | The same $1/8$ constant holds in Euclidean norm for the four injection gates. |
| [fixed_output_write_bound](../MLResearch/HCCentroidAndRMSNormBounds.lean#L235) | Accuracy / Soundness | At fixed output $o$, the Frobenius write error is at most $\lVert o\rVert _2/8$ times the injection-logit error norm. |
| [hc_down_to_read_bound](../MLResearch/HCCentroidAndRMSNormBounds.lean#L268) | Accuracy / Soundness | At fixed normalized inputs of featurewise branch norm at most $M_n$, down error $E$ costs at most $(M_n/16)\lVert U\rVert (11/10)(E/4)$ in read norm. |
| [cross_sublayer_delta_error](../MLResearch/HCCentroidAndRMSNormBounds.lean#L308) | Accuracy / Soundness | Using attention matrix $A$ to update its cached projection leaves exactly $(A-F)n'$ error against the requested FFN matrix $F$. |
| [cross_sublayer_delta_counterexample](../MLResearch/HCCentroidAndRMSNormBounds.lean#L313) | Counterexample / Barrier | Zero attention matrix and identity FFN matrix give nonzero reuse error for every nonzero next input. |
| [ordinary_hc_operand_ledger](../MLResearch/HCCentroidAndRMSNormBounds.lean#L321) | Effectiveness / Dominance | The ordinary paired and terminal operands price at 394,272 and 261,120 B, giving 38,111,232 B/token/rank and 152,444,928 B at TP4. |
| [ordinary_trunk_ledger](../MLResearch/HCCentroidAndRMSNormBounds.lean#L327) | Effectiveness / Dominance | One or two scans at each of 97 reads, with 96 standalone updates, yield 11,837,440 or 15,810,560 trunk B/token/rank. |
| [ple_history_commit_ledger](../MLResearch/HCCentroidAndRMSNormBounds.lean#L332) | Effectiveness / Dominance | The 368,648 B bank costs 1,474,592 B per commit. Ownership swap and one-row ring save 737,296 and 1,392,664 B respectively. |
| [replicated_hc_weight_ledger](../MLResearch/HCCentroidAndRMSNormBounds.lean#L338) | Effectiveness / Dominance | Q8_0 down/up plus FP32 gain/injection cost 695,132,160 B per model copy and 2,085,396,480 B for three extra copies. |
| [dead_gdn_scratch_ledger](../MLResearch/HCCentroidAndRMSNormBounds.lean#L344) | Effectiveness / Dominance | At capacity 512 the two reserved output planes capped at 128 live rows occupy 2,621,440 B. |
| [terminal_row_trim_saving](../MLResearch/HCCentroidAndRMSNormBounds.lean#L347) | Effectiveness / Dominance | Removing all but the last terminal HC row saves $(m-1)\times261{,}120$ logical bytes per rank. |
| [bf16_allreduce_pricing_ledger](../MLResearch/HCCentroidAndRMSNormBounds.lean#L351) | Counterexample / Barrier | For 2,560 elements the FP32 operand is exactly twice the 5,120 B BF16 estimate. |
| [qsa_split_extent_witness](../MLResearch/HCCentroidAndRMSNormBounds.lean#L355) | Counterexample / Barrier | At capacity 1,024 and one live row the two-plane extent 1,025 exceeds 768 reserved rows. |
| [hcffn_split_extent_witness](../MLResearch/HCCentroidAndRMSNormBounds.lean#L360) | Counterexample / Barrier | At capacity 512 and 128 live rows the seven-plane extent 3,200 exceeds 2,560 reserved rows. |

### TPCollectiveHadamardAndParallelHC (28)

| Public theorem | Category | Verified statement |
|---|---|---|
| [folded_allreduce_weighted](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L33) | Accuracy / Soundness | A common orthogonal output transform folded into every matrix decodes the exact scalar-weighted sum of projections. |
| [folded_online_allreduce](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L40) | Accuracy / Soundness | Folding the transform into weights and applying it online to each partial both decode to the original unweighted sum. |
| [folded_weight_residual](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L49) | Accuracy / Soundness | Errors in stored folded weights give exactly the inverse-transformed sum of their residual images and preserve its squared energy. |
| [online_butterfly_fraction](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L67) | Effectiveness / Dominance | One six-stage pre-butterfly costs $1/2048$ of the full projection FLOPs and $P/2048$ of the ideally sharded projection. |
| [peak_block_bound_sharp](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L74) | Accuracy / Soundness | With one exact endpoint and a half-cell bound elsewhere, squared error is at most $63(M/(2L))^2$, attained by 63 equal half-cell errors. |
| [near_one_hot_envelope](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L91) | Accuracy / Soundness | A spike of magnitude $M$ spreads to $M/8$ per coordinate. Additive noise raises the peak bound by at most $\lVert \eta\rVert _1/8$. |
| [hadamard_int4_counterexample](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L147) | Counterexample / Barrier | The one-sign-flip block is on the raw INT4 grid. Its rotated non-DC magnitudes $1/4$ are off the grid with peak $31/4$. |
| [rank_error_decomposition](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L182) | Accuracy / Soundness | The squared norm of the rank-error sum equals the sum of energies plus twice all unordered cross terms. Orthogonality cancels them. |
| [rank_error_triangle_sharp](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L207) | Counterexample / Barrier | A per-rank error budget $\epsilon$ permits $P\epsilon$ total norm in the worst case. Equal aligned error vectors attain the triangle bound. |
| [additive_rounding_mse](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L216) | Accuracy / Soundness | Zero pairwise weighted cross moments make the finite weighted mean squared error additive over ranks. |
| [independent_centered_rounding_mse](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L238) | Accuracy / Soundness | Independent normalized finite laws with coordinatewise centered errors give exactly the sum of their separate MSEs. |
| [downstream_hc_write_energy](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L286) | Accuracy / Soundness | For fixed gates, the write error has squared Frobenius norm equal to gate energy times output-error energy. |
| [collective_wire_laws](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L293) | Effectiveness / Dominance | Prices one-pass gather and both owner protocols. Gather beats a dense ring iff $PC<2F$. Compressing both legs gives factor $F/C$ for $C>0$. |
| [tp8_wire_ledger](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L312) | Counterexample / Barrier | At TP8 scaled INT8 gather sends 476 vs 448 FP32 ring B/K64. Compressing both legs gives FP32 ratios $64/17$ for INT8 and $64/9$ for INT4. |
| [sequence_parallel_conservation](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L323) | Accuracy / Soundness | A bijective row layout restores the row-kernel output in order. Equal-width scatter/gather preserves ring bytes and divides balanced trunk storage by $P$. |
| [branch_parallel_equivalence](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L333) | Accuracy / Soundness | Partitioning branch contributions to both preactivations before the gates, then summing local reads, gives the original mixed coordinate. |
| [branch_payload_ledger](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L350) | Effectiveness / Dominance | The joint 320-plus-four FP32 preactivations cost 1,296 B and the mixed row 10,240 B, totalling 11,536 B. |
| [latency_crossovers](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L367) | Effectiveness / Dominance | All three strict pairwise latency comparisons reduce to the HBM/link/startup inequalities in H5. |
| [warm_weight_crossover](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L391) | Effectiveness / Dominance | With zero weight traffic and startup, branch beats replicated iff $L/D>2C_h/S$. The three-traversal threshold rounds to 18.776%. |
| [fresh_factor_crossovers](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L410) | Counterexample / Barrier | Fresh factors win iff $r(B+H)<BH$. Independent factor gather needs $Pr(B+H)<2BH$. No positive rank wins at decode, and rank 121 is the last saving rank at $B=128,H=2560$. |
| [shared_basis_exact_iff](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L426) | Accuracy / Soundness | Shared-basis reconstruction is exact iff the sum of partials annihilates the complementary factor $I-VV^\top$ on the right. |
| [four_disjoint_rank_loss](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L447) | Counterexample / Barrier | Four disjoint rank-$r$ projectors sum to identity. Relative squared error is at least $3/4$ for any rank-at-most-$r$ fit and one partial attains equality. |
| [sparse_hadamard_non_dominance](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L518) | Counterexample / Barrier | At 68 B/K64, two exact spikes defeat rotated INT8, and the inverse rotation of two INT8 codes defeats any 14-exception seven-level tail. |
| [bitmap_round_trip](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L577) | Accuracy / Soundness | Decoding restores the input in order. The encoder emits one bit per record and one literal per noncanonical record. |
| [bitmap_size_break_even](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L596) | Effectiveness / Dominance | Packed bitmap and literals occupy $\lceil N/8\rceil+(N-Z)w$ bytes and win exactly when saved literals exceed bitmap bytes. |
| [dictionary_round_trip](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L625) | Accuracy / Soundness | Dictionary decoding returns the original sequence. The table contains exactly the distinct records once each and there is one index per input. |
| [dictionary_size_break_even](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L638) | Effectiveness / Dominance | A dictionary wins exactly when omitted duplicate literals pay for its four-byte header and packed index stream. |
| [qfn_codec_ledger](../MLResearch/TPCollectiveHadamardAndParallelHC.lean#L657) | Effectiveness / Dominance | Of 320 Q8_0 records, two canonical zeros suffice for the 40 B bitmap. Half zeros take 5,480 B and four distinct dictionary entries take 220 B. |

## 5. Empirical verification and reproduction

From the repository root, run the deterministic standard-library experiment with Python 3.10 or later and assertions enabled. The suite uses fixed seeds, serializes and decodes real packets, checks ordered rounding and row ownership, and prices the stated QFN shapes. The centroid rollout uses $H=24$ and 96 writes. The crest-20 test uses the full $H=2560$ at $B=8$ and TP4. The SHA-256 of the experiment **source file** is `d3d8faa5457ec6054b0e48e1671a8ed28eecb7703e1e898e2bebb4cb25e701a1`. [Experiment source](../qfn_activation_hc_traffic_experiments.py#L1) · [Suite entry point](../qfn_activation_hc_traffic_experiments.py#L1132)

```sh
python3 qfn_activation_hc_traffic_experiments.py
```

The companion study `r2_delta_trunk_and_branch_algebra.md` records the full-width synthetic trajectories and the calibration and held-out comparison against direct INT8. `r3_comms_hadamard_and_branch_parallel.md` records the larger-batch collective error sweeps and the bandwidth model. `r1_llaminar_activation_hc_traffic.md` records the source inventory behind Section 2. The implementation citations there link to the pinned revision.

### Verified stdout

CPython 3.10.12 produced 66 lines, **4,694 bytes including the final LF**. The SHA-256 of those bytes is `b3290585ee01a83a7e8589b1418bb5107a7f24500cf97f99c1725f0301e117d6`. To reproduce the digest, run `python3 qfn_activation_hc_traffic_experiments.py | sha256sum`.

```text
QFN activation and HC traffic verification | synthetic operands | logical bytes and per-rank sends
  H=2560, 4 branches, bottleneck 320, 48 layers, 96 writes + terminal read

1. Rank-one trunk deltas, ordered replay and the mHC boundary (H1)
  FP32 40,960 -> 10,256 B (3.99376x), BF16 + FP32 gates 20,480 -> 5,136 B (3.98754x)
  With a shared base, k=1..3 save bytes and k=4 costs 64 B extra in both formats
  95 direct write-to-norm edges save 3,891,200 logical B/token
  At k=1..4 ordered replay changes 0 words, round-once changes FP32 [3129, 4321, 4801, 5250], BF16 [2, 3025, 3608, 4241]
  FP32 squared norm is -9.77e-04 incremental and +2.56e-05 direct. mHC rank(P4-I)=3

2. Branch Hadamard coding, AM-GM allocation and temporal deltas (H2)
  H4/2 preserves energy and the rank-one write exactly. Mode energy ratios [37, 77, 197] at rho=.90/.95/.98
  Optimal continuous MSE gains at rho=.90/.98 are 4.0546x / 13.3461x
  Packed INT8/4/4/4 uses 6,720 B (6.10x FP32, 3.05x BF16), equal-byte gains over INT5 2.81x / 11.47x
  Equal-norm delta saves energy iff cosine > 1/2. Orthogonal tokens cost 2.0x energy. o=-e gives antiparallel pairs

3. Centroid HC-down, Layer-0 collapse and RMSNorm bounds (H3)
  Layer-0 D+J with unequal gains gives 0.0 real error, 6,635,520 -> 1,658,880 FLOPs, 13,271,040 -> 3,317,760 FP32 B
  Lifted RMSNorm and HC read/write bounds hold. D_attn=0, D_ffn=I gives reuse error (3,4)
  Synthetic 96-write rollout (H=24), L47 FFN Pearson / relative D error near-tied 0.99999998 / 0.008%, mild 0.95791585 / 11.849%

4. Folded and online H64 AllReduce, error bounds and wire protocols (H4)
  Exact folded = online = original sum. Pre-butterfly costs 0.04883% of projection (0.1953% at TP4)
  Sharp K64 INT bound sqrt(63)*M/(2L). With 63 ones and one -1, raw INT4 L2 is 0, rotated 1.98431
  TP4 crest-20, B=8, INT8 relative L2 goes from 1.314% raw to 0.489% with H64
  TP4 crest-20, B=8, INT6 relative L2 goes from 5.160% raw to 1.985% with H64
  TP4 crest-20, B=8, INT4 relative L2 goes from 19.500% raw to 8.894% with H64
  TP4 crest-20, B=8, E4M3 relative L2 goes from 1.599% raw to 2.570% with H64
  Independent rounding at P=1/2/4/8, expected / sampled squared L2 = 0.2116/0.2102, 0.4233/0.4203, 0.8466/0.8423, 1.6931/1.6865
  Fixed-gate write norm law exact. TP8 INT8 gather 476 > FP32 ring 448 B/K64, two-pass owner INT8/INT4 3.765x / 7.111x

5. Sequence- and branch-parallel HC and hardware crossovers (H5)
  TP2/TP4 FP32 mixed, write and next read bit-identical. RS+AG = 2*a*B*10,240 B, 0 extra B
  At B=4096 the trunk occupies 160 MiB/GPU replicated, 80 MiB at TP2, 40 MiB at TP4
  Branch replay exact with two extra payloads of 1,296 + 10,240 = 11,536 B/row
  Strict batch limits for branch to beat replicated / sequence HC, cold weights and zero startup
    PCIe 25    GB/s, HBM 1 TB/s   8.91 / 7.72
    PCIe 25    GB/s, HBM 2 TB/s   4.14 / 3.86
    PCIe 25    GB/s, HBM 3 TB/s   2.69 / 2.57
    NVLink 450 GB/s, HBM 1 TB/s   all / 139.01
    NVLink 450 GB/s, HBM 2 TB/s   all / 69.50
    NVLink 450 GB/s, HBM 3 TB/s   230.40 / 46.34
  Warm branch beats replicated when L/D > 721/3840 (18.776%)

6. Subspace AllReduce, sparse coding and lossless PP transport (H6)
  Fresh-factor max ranks at B=1/128/512/4096 are [0, 121, 426, 1575]. Shared rank-8 basis exact
  Four disjoint rank-8 partials sum to rank 32, optimal rank-8 relative error sqrt(3/4) = 86.60%
  At equal 68 B/K64, H64 INT8 alone is exact on rotated (127,1), top-14 + INT4 alone on (1,1/2)
  Q8_0 trunk 10,880 B, bit-exact 50%-zero bitmap 5,480 B, four-block dictionary 220 B
  Two canonical zeros pay for the 40 B bitmap. Distinct scale bits survive

7. Llaminar b175b9e5 activation and HC traffic ledgers
  Ordinary paired 394,272 B, terminal 261,120 B, 38,111,232 B/token/rank, 152,444,928 B at TP4
  Trunk 11,837,440 B/token/rank (193 reads + 96 writes)
  PLE 1,474,592 B/commit, swap saves 737,296 B, M1 circular ring saves 1,392,664 B
  Replicated Q8_0 D/U + FP32 gain/J 695,132,160 B/rank, 2,085,396,480 B extra at TP4
  GDN dead scratch 2,621,440 B. Split-K rows exceed allocation for QSA W_O (1025 > 768) and HCFFN router (3200 > 2560)
  BF16 request on FP32 priced at 5,120 B, submitted at 10,240 B (2x)

8. End-to-end QFN activation and interconnect summary
  Ordinary HC 38,111,232 less 3,891,200 eligible norm-read B = 34,220,032 logical B/token/rank
  A shared-base FP32 delta saves 30,704 B. H4 packet 6,720 B, lossless Q8_0 bitmap/dictionary fixtures 5,480/220 B
  At B=4096, 96 output sums carry 4,026,531,840 logical B, TP4 ring = sequence 6,039,797,760 sent B/rank
  Two-pass TP4 owner sends INT8 1,604,321,280 B/rank, INT4 849,346,560 B/rank

PASS  All eight sections verified.
```

### Paranoid Lean verification

Lean 4.34.1 passed the warnings-as-errors build, Batteries linters, source-hygiene and kernel/axiom audit, and the trust-zero umbrella recheck. The gate verified **35 modules and 3,741 declarations at `trustLevel = 0`**. The source inventory counted **927 public theorems** and all **10 Python suites** passed. The final two lines below come from the inventory and suite loop. The umbrella recheck exits silently on success. [Pinned toolchain](../lean-toolchain#L1) · [Project configuration](../lakefile.toml#L12) · [CI checks](../.github/workflows/lean.yml#L24) · [Kernel audit](../scripts/Audit.lean#L210)

```sh
set -eu
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true MLResearch.lean
awk '/^theorem / { n++ } END { printf "%d public theorems\n", n }' MLResearch/*.lean
suites=0
for suite in qfn_*_experiments.py
do
  python3 "$suite" > /dev/null
  suites=$((suites + 1))
done
printf '%d Python suites passed\n' "$suites"
```

The captured gate output from the built checkout follows.

```text
ℹ [3091/3145] Replayed MLResearch.Common
info: MLResearch/Common.lean:55:0: 'MLResearch.sq_loss_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound]
info: MLResearch/Common.lean:56:0: 'MLResearch.sq_loss_eq_zero_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: MLResearch/Common.lean:57:0: 'MLResearch.sq_loss_add_le' depends on axioms: [propext, Classical.choice, Quot.sound]
info: MLResearch/Common.lean:58:0: 'MLResearch.young_sq_le' depends on axioms: [propext, Classical.choice, Quot.sound]
info: MLResearch/Common.lean:59:0: 'MLResearch.sq_convex_comb_le' depends on axioms: [propext, Classical.choice, Quot.sound]
Build completed successfully (3296 jobs).
Running linter on specified modules: [MLResearch]
-- Linting passed for MLResearch.
MLAudit PASSED: 35 modules, 3741 declarations verified at trustLevel=0 (axioms ⊆ {propext, Classical.choice, Quot.sound}; 0 sorry/admit/unsafe/custom-axioms/overrides).
927 public theorems
10 Python suites passed
```

The three Track 10 sources also passed individual trust-zero checks. Across their 80 public theorems, `#print axioms` reported dependencies only from `propext`, `Classical.choice` and `Quot.sound`. The per-theorem check uses the built imports and prints the dependencies in declaration order.

```sh
set -eu
for module in HCDeltaTrunkAndBranchCoding HCCentroidAndRMSNormBounds TPCollectiveHadamardAndParallelHC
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

The document audit matched all **80/80** matrix rows to theorem names and declaration lines, resolved every relative source link, and checked 54 pinned Llaminar citations against the Git blobs and checkout at the full revision in Section 2. It compared both verification fences with the captured output bytes and checked the Markdown for machine-local paths and URI schemes.
