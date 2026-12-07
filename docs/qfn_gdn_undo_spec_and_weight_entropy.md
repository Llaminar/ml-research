# Gated DeltaNet undo logs, exact self-speculation and weight entropy for Qwen3.8-Flash-Next

## Overview and unit of work

**One full Gated DeltaNet (GDN) state image costs 117,669,888 B.** A log that stores each shared key once costs **2,661,120 B per token**, including the evicted convolution row. Forty-four such records fit below the cost of one image. Over the reals the log recovers the predecessor even when the forward matrix is singular. In binary32, two different predecessors can produce identical state and log words after just one step. This distinction matters when the recovered state will verify a draft. [Logged inverse](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L55) · [Storage comparison](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L233) · [FP32 collision](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L147)

**An approximate draft can produce exact target samples.** The target verifier accepts a fraction $1-\mathrm{TV}(p,q)$ of proposals and corrects the rest by sampling the target's positive residual. A bound on the draft's final logit error therefore gives a lower bound on acceptance. Whether verification saves time also depends on depth and draft cost. [Target law](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L287) · [Euclidean logit bound](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L412) · [Strict speedup](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L462)

**BF16 exponents compressed more than Gaussian Q8_0 codes.** On 65,536 held-out Gaussian weights, exponent coding saved **32.69% for BF16** and **15.96% for block-scaled FP8**. Coding native Q8_0 records saved **2.67%** at the same tile size. Expert centering and whole-model bit allocation answer a different question about distortion at a given rate. [Held-out codec replay](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L650) · [Centroid identity](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L299) · [Optimal allocation](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L537)

**Accounting and evidence.** Qwen3.8-Flash-Next (QFN) uses 48 main layers, 36 GDN layers, hidden width 2,560 and a 248,320-token vocabulary. Snapshot bytes cover one request and one full set of heads. Weight traffic is one cold, TP1-equivalent traversal per ordinary target token. A multiply–accumulate counts as two dense matrix FLOPs. MB and GB use powers of ten. Wire ratios compare sends across the same rows, ranks and ring protocol. Section 5 reproduces the repository fixtures. The companion studies supply the larger synthetic sweeps and trained Qwen3-Reranker controls. QFN end-to-end acceptance, GPU codec throughput and latency for the proposed paths remain unmeasured. [QFN configuration](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json) · [Decode ledger](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L830)

## 1. Advances Over Official Reference Kernels (Training-Free)

### Executive scorecard

| Explicit reference baseline | Training-free change | Result and conditions |
|---|---|---|
| **Gated DeltaNet / Flash Linear Attention (FLA) full-state snapshots** | **11A.** Retain the forward key, correction and decay. Alternatively invert the unlogged update away from singularity, or replay a bounded forward tail. | Packed, shared-key and aligned logs cost **3,250,944 / 2,661,120 / 3,354,624 B/token**. Their last strictly cheaper depths against one full image are **36 / 44 / 35**. [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [FLA recurrent state interface](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/fused_recurrent.py) · [Byte proof](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L233) |
| **Leviathan et al. speculative decoding with full target verification** | **11B.** Use a frozen shortcut as the proposal. Convert its terminal logit error into an acceptance and cost certificate for exact sampling. | At $\epsilon=.7$, the worst-case acceptance floors are **0.66362446** for $L_\infty$ and **0.75744469** for $L_2$. A $K$-token draft wins when its mean accepted prefix per proposal exceeds its normalized per-token cost. [Leviathan et al.](https://proceedings.mlr.press/v202/leviathan23a.html) · [Attainment](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L371) · [Geometric yield](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L447) |
| **Dense LM-head verification in Leviathan et al. speculative decoding, with full FP32 vocabulary AllGather under tensor parallelism** | **11B.** Bound the uncomputed partition or combine shard summaries and sample the rejection residual locally. | The rational partition test made **5,840 decisive comparisons, zero errors**. A **12 B/rank/row** verification summary reduces equal-scope ring sends by **20,693.33× at TP4 / 10,346.67× at TP8**. [Partition gates](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L488) · [Ring ledger](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L522) |
| **Uncompressed BF16 / block-scaled FP8 / GGML Q8_0 weight streaming and DeepSeek-V3 routed FP8** | **12A.** Prefix-code exponents or signed integer symbols and retain the literal fields necessary to reconstruct the source records. | BF16 saved **32.69% held-out / 32.31–32.64% trained control**. E4M3FN saved **28.26% unscaled / 15.96% block-scaled**. Q8_0 saved **39.05% at crest 5.5 / 73.56% at 90% pruning**. [GGML blocks](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) · [DeepSeek-V3 configuration](https://huggingface.co/deepseek-ai/DeepSeek-V3-0324/raw/main/config.json) · [Codec replay](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L650) |
| **Standard independent MoE expert quantization and separate down products for the QFN routed experts** | **12B.** Encode deviations from a shared centroid. Factor its matrix product across the selected experts for each row. | Ten reused down experts over 16 rows cost **12,288,000 → 10,956,800 cold B** with **52,428,800 extra matrix FLOPs**. Exact factoring assumes the same decoded matrices. [QFN expert geometry](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json) · [Factoring proof](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L364) · [Cold ledger](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L374) |
| **Standard uniform-precision BF16 decode and the fixed native mixed-format QFN budget** | **12C.** Optimize continuous component rates at a fixed active bit budget under an additive distortion law. | On **6,671,300,480 active parameters / 6,190,890,560 B/token**, quadrupling GDN sensitivity from a constructed equality case yields **20.405% lower modeled distortion** at equal bytes or **137.286 MB saved** at equal distortion. [Equality condition](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L528) · [Sensitivity construction](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L879) |

### 11A · What a rank-one correction remembers

For one key-by-value state $S$, key $k$, value $v$, decay $\lambda$ and write gate $\beta$, let $\delta=\beta(v-\lambda S^\top k)$. Substituting $kk^\top S=k(S^\top k)^\top$ into the reference recurrence gives
$$
S'=\lambda(I-\beta kk^\top)S+\beta kv^\top
   =\lambda S+k\delta^\top,\qquad
S=\lambda^{-1}(S'-k\delta^\top)\quad(\lambda\ne0).
$$
The stored $\delta$ resolves the lost key direction at $\beta\lVert k\rVert^2=1$. With only $k,v,\beta,\lambda,S'$ available, Sherman–Morrison instead gives
$$
S=\lambda^{-1}\!\left(I+\frac{\beta kk^\top}{1-\beta\lVert k\rVert^2}\right)(S'-\beta kv^\top).
$$
This second formula needs both denominators nonzero. Near the singular gate the small denominator amplifies errors along $k$. [Rank-one factorization](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L46) · [Logged inverse](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L55) · [No-log inverse](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L76)

The snapshot comparison charges a full returned GDN state plus convolution history at a saved boundary. The FP32 recurrence costs $36\cdot48\cdot128^2\cdot4=113,246,208$ B. One convolution row costs $36(16+16+48)\cdot128\cdot4=1,474,560$ B. Three rows bring the image to **117,669,888 B**. Each incremental record needs only one evicted row. The packed per-value-head record adds $36\cdot48\cdot257\cdot4$ B. Storing each identical prepared key once uses 16 keys, 48 corrections and 48 decays per layer. Rounding each ordinary 1,028 B head record to a 64 B boundary instead gives a 1,088 B stride. For record size $U$ and image size $I$, the last strictly cheaper depth is $\lfloor(I-1)/U\rfloor$. The three exact image-to-record ratios are $51,072/1,411$, $2,432/55$ and $456/13$, respectively. The working endpoint is common to both strategies. [Layout and strict depth tests](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L233) · [Rational and integer replay](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L147)

With fixed logged writes, a terminal perturbation $e$ becomes $(\prod_{i<r}\lambda_i^{-1})e$ after undo. A local defect $d_j$ introduced **after** the division at chronological step $j$ gains the factor $\prod_{i<j}\lambda_i^{-1}$. For constant $0<\lambda\le1$, terminal uncertainty $A$ and a forward window with ancient-state norm bound $B$ and $\beta\ge0$, $\beta\lVert k\rVert^2\le2$ at each forward step, the two budgets before local arithmetic error are $A\lambda^{-r}$ for undo and $B\lambda^W$ for a forward tail. For $0<A\le B$ and $r,W>0$, the decreasing and increasing curves meet at
$$
\lambda_*=(A/B)^{1/(r+W)},\qquad
\max_{0<\lambda\le1}\min(A\lambda^{-r},B\lambda^W)
=T_{\min}=A^{W/(r+W)}B^{r/(r+W)} .
$$
Slow decay favors undo above the crossing. Fast decay favors forward replay below it. With variable decay each window needs its own product. A zero in the forward window erases the ancient-state error and a zero in the reverse path loses the predecessor. [Defect expansion](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L120) · [Crossing and attainment](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L154) · [Minimax proof](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L175) · [Frobenius contraction](../MLResearch/GDNContractiveQuantAndDecay.lean#L85) · [Forward error recurrence](../MLResearch/GDNContractiveQuantAndDecay.lean#L100)

### 11B · Turning a draft error bound into exact target samples

Let $q$ be the actual processed proposal law and $p$ the target law at the same accepted prefix. On a draw $x\sim q$, accept with probability $\min(1,p_x/q_x)$. The accepted mass at $x$ is $\min(p_x,q_x)$. Every coupling's diagonal mass is bounded by the sum of these minima, and this procedure attains it. On rejection sample with weights $(p_x-q_x)_+$, whose sum is $\mathrm{TV}(p,q)$. The unconditional output mass at each token is exactly $p_x$. When TV is zero all proposals pass. This is Leviathan et al.'s sampling law. The new certificates price a cheaper draft or a cheaper verification decision against that law. Exactness requires the true target state, including after a rejected GDN suffix. [Reference sampler](https://proceedings.mlr.press/v202/leviathan23a.html) · [Overlap and residual mass](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L270) · [Maximality](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L306)

For two softmax logit vectors $z,w$, write $\alpha=1-\mathrm{TV}(p,q)$. The sharp bounds for an error radius $\epsilon$ are
$$
\begin{aligned}
\lVert z-w\rVert_\infty\le\epsilon &\implies \mathrm{TV}\le\tanh(\epsilon/2),\\
\lVert z-w\rVert_2\le\epsilon &\implies \mathrm{TV}\le\tanh\!\bigl(\epsilon/(2\sqrt2)\bigr).
\end{aligned}
$$
Subtract either right-hand side from one for an acceptance floor. The Euclidean bound holds at every vocabulary size because the spread of the coordinate errors is at most $\sqrt2\,\epsilon$ and a common logit shift cancels. Swapped binary logits attain both constants. A Track 8 winner-gap certificate can tighten the event probability bound further. At QFN vocabulary size and $\epsilon=.7$, the companion study gives floors **.663624, .835102 and .998440** for winner gaps 0, 15 and 20. The bound applies to the logits entering softmax, including temperature scaling. Discontinuous top-1 truncation can give disjoint processed laws for arbitrarily close logits. [Infinity bound](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L347) · [Euclidean bound](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L412) · [Binary witness](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L371) · [Winner-gap event bound](../MLResearch/ProjectionSubspaceBilinearAndMargin.lean#L417)

This gives Tracks 5–10 a common test. Propagate the GDN, KV, attention, projection, expert or HC shortcut to a certified **terminal** logit error on the same prefix. Use the resulting floor for the conditional chance of keeping each proposal. For example, the companion's single-layer synthetic QFN-size head tests gave floor/observed acceptance **.9640/.9941** for medium-attention H64 INT4 KV, **.8881/.9804** for sharp attention, **.6351/.9326** for renormalized ten-to-four routing and **.9117/.9845** for a 50% SwiGLU mask. A per-layer error alone does not specify that terminal radius. [GDN](qfn_gdn_advances.md) · [KV](qfn_kv_cache_moonshots.md) · [Full GQA](qfn_nearlinear_full_gqa.md) · [Projections](qfn_attention_projections.md) · [MoE and SwiGLU](qfn_moe_ffn_hc_optimizations.md) · [HC](qfn_activation_hc_traffic.md)

For $K>0$ proposals with constant conditional acceptance $\alpha$, the probability of reaching accepted prefix length $i$ is $\alpha^i$. Including the correction or bonus token gives $E_K(\alpha)=\sum_{i=0}^K\alpha^i=(1-\alpha^{K+1})/(1-\alpha)$ for $\alpha<1$, and $K+1$ at $\alpha=1$. A conditional floor gives a lower bound on this yield. Normalize a target-only token and one parallel target verification round to unit cost and let $c$ be the cost of one draft step. The modeled speedup is $E_K/(1+Kc)$ and exceeds one **iff** $c<K^{-1}\sum_{i=1}^K\alpha^i$. Measured verification, rollback and synchronization costs enter the denominator when they differ from this model. [Prefix expectation](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L447) · [Cost criterion](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L462) · [Rational tests](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L242)

For a proposed $x$ and uniform draw $u$, take a positive enclosure $Z_{\rm lo}\le Z=\sum_j e^{z_j}\le Z_{\rm hi}$. A shortlist contributes its exact mass to both endpoints. Each omitted row adds lower and upper mass bounds, for example from projected logits and residual norms. **Accept** if $e^{z_x}\ge uq_x Z_{\rm hi}$, **reject** if $e^{z_x}<uq_x Z_{\rm lo}$, and refine unresolved draws, up to the full head. Equality belongs to acceptance. On 8,192 rational cases this certified 5,408 accepts and 432 rejects, leaving 2,352 for refinement. [Two-sided proof](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L488) · [Exhaustive comparisons](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L264) · [Subspace fixture](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L289)

At $V=248,320$, a dense FP32 logit row costs $4V=993,280$ B. Each shard can instead contribute its local maximum $m_s$, shifted exponential sum $a_s$, and the proposed logit from its owner in a third 32-bit field. With $m=\max_s m_s$, $Z=e^m\sum_s e^{m_s-m}a_s$. Given $q_x$ and the decision threshold, these scalars suffice for the real acceptance comparison. Here the proposal owner supplies its logit and the corresponding field on other ranks is unused. For $n$ rows and $P$ ranks, a ring AllGather sends $n(P-1)4V$ aggregate dense bytes or $n(P-1)P\cdot12$ summary bytes. At $n=16$ that is **47,677,440 / 2,304 B at TP4** and **111,247,360 / 10,752 B at TP8**. The factors **20,693.33× / 10,346.67×** price the verification exchange alone. Residual sampling, broadcasting the result and numerical refinement incur their own costs. [Equal-scope ring theorem](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L522) · [Per-rank calculation](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L317)

### 12A · A lossless code for the words the kernel reads

For positive symbol probabilities $p_i$ on the source support and code lengths $L_i$ satisfying Kraft's inequality $\sum_i2^{-L_i}\le1$, the expected length is at least $H(p)=-\sum_i p_i\log_2 p_i$. Equality requires $L_i=-\log_2p_i$ on the support. Those ideal real lengths exhaust the Kraft mass. Integer prefix lengths, literal fields, codebooks and random-access metadata determine the actual file size. Even allowing the empty string, only $2^N-1$ binary strings are shorter than $N$ bits, so an injective encoder cannot shorten every $N$-bit input. For a Kraft-admissible code over all $2^N$ words, shortening one forces a longer word elsewhere. [Shannon lower bound](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L68) · [Equality](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L85) · [Pigeonhole barrier](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L97) · [Strict expansion witness](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L113)

Split each stored BF16 word into its eight exponent bits and its eight literal sign/mantissa bits. For E4M3FN the split is four plus four. Both maps are bijections on **all** word patterns, including signed zeros and exceptional encodings. The replay fits a canonical Huffman code on independent calibration exponents, gives every symbol a pseudocount, and reassembles the original fields. A block-scaled FP8 archive copies the FP32 scales verbatim. For Q8_0, one stream codes the FP16 scale exponents and another codes the signed bytes, retaining the other scale bits. Tiles may fall back to a verbatim copy. The replay checks all stored words and scales byte for byte. [BF16 bijection](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L147) · [FP8 bijection](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L152) · [Float archive](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L496) · [Q8_0 reconstruction](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L615)

At 256 weights/tile, the BF16 Gaussian file shrank **131,072 → 88,226 B (32.69%)**. The companion study measured **32.31–32.64%** on four trained Qwen3-Reranker matrices. The unscaled E4M3FN Gaussian file shrank **65,536 → 47,018 B (28.26%)**. Scaling the same distribution in $128\times128$ blocks gave **65,552 → 55,091 B (15.96%)**, scales included. On Q8_0 the sharp wins were **69,632 → 42,442 B (39.05%)** at fixed pre-quantization crest 5.5 and **69,632 → 18,410 B (73.56%)** with 90% independent pruning. The pruning fixture measures compression of an already sparse source. Creating sparsity in a dense model would change its weights. [Checkpoint used by the companion study](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) · [Source distributions](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L535) · [Encoded sizes](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L699)

DeepSeek-V3-0324 selects eight experts in each of 58 routed layers. Three $7168\times2048$ matrices per selected expert give **20,434,649,088 active FP8 bytes** plus **4,988,928 FP32 scale bytes**, or **20,439,638,016 B/token** for a cold traversal. Applying the **scaled** Gaussian file ratios gives **3.262 GB/token** saved for the repository sample and **3.282 GB/token** for the companion's 262,144-weight sample. This **3.26–3.28 GB/token** projection is conditional on the routed weights sharing those measured rates. The trained BF16 control measures a different model and format. [DeepSeek configuration](https://huggingface.co/deepseek-ai/DeepSeek-V3-0324/raw/main/config.json) · [DeepSeek weight scale layout](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py) · [Routed byte proof](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L282) · [Projection arithmetic](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L722)

For $T$ weights, raw width $W$ bits/weight, average coded payload $\bar L$ and $M$ metadata bits, a tile wins **iff** $M<T(W-\bar L)$. The archive charges a ten-byte header, one length byte per codebook symbol, a four-byte offset per tile and byte padding. The offset's high bit selects a raw tile. For Gaussian Q8_0, the four-byte offset alone costs 1 bit/weight at 32 weights and 0.125 bit/weight at 256. A fallback caps payload expansion inside the tile while the archive still pays the directory. With raw $b$ bytes/weight, compressed fraction $f$, bandwidth $B$ and incremental decoder rate $R$ weights/s, perfect overlap gives $t=\max(fb/B,1/R)$ per weight. For $0<f<1$ a strict speedup requires $R>B/b$, and the full $1/f$ bandwidth speedup requires $R\ge B/(fb)$. Section 2 evaluates both thresholds for Q8_0. [Tile crossover](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L157) · [Bandwidth crossover](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L163) · [Wire format](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L418)

### 12B · What expert centering saves

Flatten each expert matrix $W_e$ over the same coordinates. With $C=E^{-1}\sum_e W_e$ and $\Delta_e=W_e-C$, the residuals sum to zero. Expanding their squared norms cancels the cross term and gives
$$
\sum_e\lVert W_e\rVert_F^2=E\lVert C\rVert_F^2+\sum_e\lVert\Delta_e\rVert_F^2 .
$$
For equal nonzero squared norms $\sigma^2$ and average off-diagonal inner product $\rho\sigma^2$, the residual energy fraction is exactly $r=(1-\rho)(1-1/E)$. Equicorrelated experts satisfy the hypothesis. Under the additional common distortion law $D\propto\sigma^2 4^{-b}$, positive $r$ then saves $-\tfrac12\log_2r$ bits per residual weight at fixed distortion. If $u$ experts share the read or storage cost of a $b_C$-bit centroid, net savings require $r<4^{-b_C/u}$. Cold decode uses the number of distinct experts touched, whereas storage uses the cluster size. [Pythagorean identity](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L299) · [Mean residual energy](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L313) · [Two break-evens](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L408)

For a row routed with weights $w_e$ and distinct down inputs $x_e$, linearity gives
$$
\sum_e w_e W_ex_e=C\left(\sum_e w_e x_e\right)+\sum_e w_e\Delta_e x_e .
$$
For 16 rows that all reuse ten $2560\times640$ down matrices, ideal once-only cold reads change from ten Q5_1 matrices (**12,288,000 B**) to ten Q4_K deltas and one Q8_0 centroid (**10,956,800 B**). The added centroid multiply per row changes the dense matrix work from **524,288,000 to 576,716,800 FLOPs**. The algebra holds for exact deltas. Encoding those deltas in a new lossy format requires its own fidelity test. Gate/up centroids with common input may be projected once before each expert applies its own SwiGLU. Moving the weighted sum across that nonlinearity changes the function. [Linear identity](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L364) · [Down-projection ledger](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L374) · [Distinct-input replay](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L757)

### 12C · Spending bits where distortion is most sensitive

For component $i$, let $N_i>0$ count active parameters, $S_i>0$ be its distortion coefficient, $a_i=S_i/N_i$ and $w_i=N_i/N_{\rm tot}$. At mean rate $\bar b=\sum_i w_i b_i$, take the continuous model $D=\sum_i S_i4^{-b_i}$. Set $G=\prod_i a_i^{w_i}$. The weighted geometric mean of $a_i4^{-b_i}$ is fixed by the budget, so weighted AM–GM gives
$$
D\ \ge\ D_* = N_{\rm tot}G4^{-\bar b},\qquad
b_i^*=\bar b+\log_4(a_i/G).
$$
These rates spend the full budget and equalize distortion **per parameter**. The proof covers uniform precision (ordinary BF16 uses two bytes per active parameter) and any mixed rates with the same total bit budget as the proposed allocation. For $g=D_{\rm baseline}/D_*\ge1$, lowering every optimal rate by $\log_4 g$ restores the baseline distortion. The exact **iso-distortion saving is $N_{\rm tot}\log_4(g)/8$ bytes**. Format constraints, fixed metadata and minimum rates can restrict which continuous solutions are deployable. [Sharp floor](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L520) · [Attaining rates](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L537) · [Iso-distortion saving](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L591)

Use the nine active QFN components in Section 2, with $b_i^0=8\,\mathrm{bytes}_i/N_i$ and $\bar b=7.423908521$ bits/weight. Start with $a_i=4^{b_i^0}$ and then quadruple only $a_{\rm GDN}$. Writing $w=2,086,510,464/6,671,300,480$, the baseline distortion per active parameter changes from 1 to $1+3w$, and the optimum becomes $4^w$. Hence $g=(1+3w)/4^w=1.256366$, giving **20.405% lower modeled distortion** for the same **6,190,890,560 B/token**, or **137.286 MB fewer bytes** for the same distortion. These sensitivities are constructed. Selecting a QFN format mix at a quality target needs measured component sensitivities. [Sensitivity experiment](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L879) · [Strict improvement condition](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L579)

## 2. Direct Implementation Wins & Soundness Audits Over Llaminar `b175b9e5`

The implementation baseline is `llaminar/llaminar` revision `b175b9e5d2b7643b18d6664db358e2bd9be90da0`. The comparisons below use the pinned storage, arithmetic and ownership contracts. All implementation links point to the cited lines in that revision.

### GDN retention and accepted-prefix publication

**One image and one transaction have different lifetimes.** The model configuration supplies 16 key heads, 48 value heads, width 128 and a four-tap convolution. `HybridGDNStateGeometry.h` sizes the GPU recurrence by value heads and the history by Q/K/V width and kernel length minus one. A single full image across all 36 GDN layers is **117,669,888 B**. With distinct TP-local and full banks, the durable GPU payload also serializes the distinct extents. The single-image figure applies directly when local and full geometry coincide. [Qwen4ExpConfig.cpp](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpConfig.cpp#L108-L125) · [HybridGDNStateGeometry.h, bank geometry](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/HybridGDNStateGeometry.h#L161-L213) · [Device serialization](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/HybridGDNStateGeometry.h#L261-L300)

**The native forward pass already captures $k,\delta,\lambda$.** It records the prepared key and decay, forms $\delta$ from the decayed state and stores the computed correction. `GDNDenseCompactSnapshots.h` distinguishes exact corrections, full snapshots and live-row threshold policies. In exact-corrections mode each request/head has a 64 B header, checkpoint zero, one 65,536 B matrix every eight rows, and a 1,088 B aligned correction slot for each row of capacity. At capacity 16, recurrence retention for one request is exactly $36\cdot48(64+3\cdot65,536+16\cdot1,088)=$ **369,930,240 B**, before convolution history. This prices reserved capacity, including all three checkpoints. [CUDAGatedDeltaNetKernels.cu](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/gdn/CUDAGatedDeltaNetKernels.cu#L725-L766) · [Retention policies and arithmetic](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/gdn/GDNDenseCompactSnapshots.h#L32-L59) · [Interval and alignment](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/gdn/GDNDenseCompactSnapshots.h#L110-L117) · [Head stride](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/gdn/GDNDenseCompactSnapshots.h#L146-L175) · [Integer proof](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L248)

For accepted count $a$, the exact-corrections selector takes checkpoint $\lfloor a/8\rfloor$ and replays $a\bmod8$ records **forward**, at most seven updates. The CUDA publisher rounds the state–decay multiplication, then performs the fused key–correction add for each element in chronological order. Backward undo would start at the live terminal matrix and process the **rejected suffix** in reverse. For example, accepting 15 of 16 rows takes seven forward updates from checkpoint eight or one backward step from row 16. Shared keys plus one evicted convolution row can reduce incremental storage. The FP32 collision and decay amplification in Section 3 limit any claim of exact accepted-state publication from this inverse. The 3,354,624 B/token option combines the native recurrence stride with a proposed one-row convolution log. [Prefix selection](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/gdn/GDNDenseCompactSnapshots.h#L337-L351) · [CUDADenseCompactSnapshots.cuh, checkpoint source](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/gdn/CUDADenseCompactSnapshots.cuh#L226-L234) · [Ordered reconstruction](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/kernels/cuda/gdn/CUDADenseCompactSnapshots.cuh#L302-L319) · [Terminal perturbation](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L137)

### Stochastic MTP ownership and the full-vocabulary gather

For multi-token prediction (MTP), `MTPStochasticVerificationOwner.cpp` admits distributed model peers through the coordinated, graph-gathered CPU GlobalTP path. A local TP GPU requires full-vocabulary logits, device stochastic verification and resident state publication. An original pipeline continuation owns the full vocabulary at its tail, and expert followers cannot own verification. `NativeVocabularyAllGatherStage.cpp` checks disjoint local and full FP32 buffers, executes the vocabulary AllGather and assembles live column shards for multiple rows. `DeviceSampler.cpp` already merges shard-local greedy or bounded top-$k$ candidates. That merge discards the remaining mass needed for general stochastic rejection. [MTPStochasticVerificationOwner.cpp](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/runner/MTPStochasticVerificationOwner.cpp#L23-L65) · [NativeVocabularyAllGatherStage.cpp, buffers](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/NativeVocabularyAllGatherStage.cpp#L81-L90) · [Collective and publication](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/NativeVocabularyAllGatherStage.cpp#L102-L131) · [DeviceSampler.cpp, greedy and candidate cap](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/local_execution/orchestrators/DeviceSampler.cpp#L325-L371) · [Shard top-$k$ and merge](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/local_execution/orchestrators/DeviceSampler.cpp#L413-L480)

**Stochastic verification with zero full-vocabulary AllGather.** Replace the dense logits exchange on the verification path with the three-scalar contribution in 11B. A reduction to an owner suffices. The equal-scope ring benchmark specifically prices an AllGather **of summaries**. Each rank contributes **192 B for 16 rows**, or **768 B across TP4 / 1,536 B across TP8** before ring forwarding. On rejection, each shard computes $r_s=\sum_{x\in s}(p_x-q_x)_+$ from its normalized, processed probabilities. Select shard $s$ with probability $r_s/\sum_t r_t$ and then token $x$ with probability $(p_x-q_x)_+/r_s$ on that shard. Their product is the global residual law. Zero-mass shards are skipped. The companion's integer residual test matched the serial draw **10,000/10,000** times at both TP4 and TP8. This path needs locally accessible proposal probabilities, residual masses, a shared sampling decision and accepted-state publication. Twelve bytes price the first verification record. [Residual normalization](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L287) · [Verification wire ledger](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L522) · [Pinned publication requirement](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/runner/MTPStochasticVerificationOwner.cpp#L49-L65)

Depth also changes the measured native control. The pinned TP4 profile reports **43.433, 90.161, 86.388 and 59.621 decode tokens/s** for MTP off, fixed-3, fixed-7 and fixed-15 respectively. Those timings use the native predictor and its verification envelope. The frozen shortcut drafts in 11B have a separate cost and acceptance distribution. [Native MTP depth sweep](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-10/QFN_MTP_TP4_HOST_PROFILE_20261027.md#L115-L123)

### Nine active components and the lossless decode crossover

The ledger counts one ordinary target token with ten routed experts per layer, all twelve sparse-attention index queries active, an FP16 prepared router and FP16 GDN alpha/beta projections. It counts selected embedding rows, including one input embedding. It excludes predictor weights, activations, state traffic and TP replication. The `UD-Q4_K_XL` routed mix has 43 Q4_K/Q5_1 gate-up/down pairs, four Q4_K/Q8_0 and one Q5_K/Q8_0. The source-aware contract resolves arithmetic and materialization by role. In particular, the FP16 router and alpha/beta here are prepared-weight assumptions. [Expert dimensions](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpConfig.cpp#L172-L176) · [Pinned routed format census](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-11/QFN_MI50_STAGE_COMPARISON_20261118.md#L595-L601) · [PreparedWeightRepresentationContract.h](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/loaders/PreparedWeightRepresentationContract.h#L203-L216) · [Role-specific fallback](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/loaders/PreparedWeightRepresentationContract.h#L294-L307) · [Component formulas](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L830)

| Active component | Parameters touched | Weight B/token | What is read |
|---|---:|---:|---|
| GDN | 2,086,510,464 | 2,229,566,976 | 36 layers of Q8_0 projections, FP16 alpha/beta and FP32 convolution and small vectors |
| Routed experts | 2,359,296,000 | 1,504,256,000 | Ten gate/up/down triplets per layer across the three format pairs |
| HyperConnections (HC) | 640,624,640 | 695,132,160 | 97 Q8_0 down/up pairs, gains and 96 injections |
| Vocabulary head | 635,699,200 | 675,430,400 | One Q8_0 $248,320\times2,560$ matrix |
| Sparse attention (QSA) | 617,358,336 | 674,402,304 | 12 layers of projections, BF16 index projections and gains |
| Shared expert | 236,052,480 | 251,166,720 | 48 Q8_0 triplets and their FP32 scalar gate weights |
| Router | 62,914,560 | 125,829,120 | 48 FP16 $512\times2,560$ projections |
| Per-layer embedding (PLE) | 32,842,240 | 35,104,160 | Projections, convolution, gains and sixteen selected embedding slices |
| Input embedding | 2,560 | 2,720 | One Q8_0 lookup row |
| **Total** | **6,671,300,480** | **6,190,890,560** | **7.423908521 effective bits per active parameter** |

The routed bank holds **77,017,907,200 B** across all 512 experts per layer, equal to $512/10$ times the active routed traffic. GDN, HC and head together contribute **3,600,129,536 B/token**. Their eligible Q8_0 matrices contribute **2,205,941,760 + 675,430,400 + 675,430,400 = 3,556,802,560 B/token**. Applying the held-out Gaussian Q8_0 ratio only to those matrices projects **95.009 MB/token** saved, leaving **6.095882 GB/token**. The larger companion sample projects **104.25 MB/token** on the same subset. [Active and complete bank proof](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L275) · [Cross-check against head and expert shapes](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L954)

`BlockStructures.h` fixes Q8_0 at 34 B/32, Q5_1 at 24 B/32, Q4_K at 144 B/256 and Q5_K at 176 B/256. IQ4_NL is 18 B/32 and IQ4_XS is 136 B/256. `MXFP4Format.h` defines 17 **source** B/32 with an E8M0 scale byte. Its native quantized preparation stores the scale as an FP16 word and checks exact representability or an all-zero block. Charging 17 B/32 to every prepared MXFP4 operand would miss that distinction. The QFN ledger charges its selected native and prepared formats. [BlockStructures.h, IQ4_NL and Q8_0](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/tensors/BlockStructures.h#L27-L64) · [Q5_1](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/tensors/BlockStructures.h#L451-L460) · [Q4_K and Q5_K](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/tensors/BlockStructures.h#L488-L509) · [IQ4_XS](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/tensors/BlockStructures.h#L592-L601) · [MXFP4Format.h](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/tensors/MXFP4Format.h#L3-L22) · [Native byte ratios](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L262)

The pinned MI50 roofline uses **806.7 GB/s** for read-heavy work. At $b=34/32$ B/weight the incremental decoder needs **more than 759.247 Gweights/s** just to beat the raw stream with perfect overlap. To sustain the *compressed* read rate it needs **780.08 Gweights/s** for the 67,772/69,632 fixture or **782.17 Gweights/s** for the 270,364/278,528 companion. The corresponding maximum bandwidth-only speeds are **1.02744× and 1.03020×** (about **1.03×**). Launches, writes of decoded blocks and bandwidth contention can reduce the gain. [MI50 read-heavy calibration](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CODEBOOK_AWARE_ROOFLINE.md#L5-L13) · [Overlap crossover](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L163)

## 3. Honestly Refuted / Narrowed Ideas (Formally Proved & Experimentally Confirmed)

The Lean rows in Section 4 identify the exact algebraic and counting results. The repository replay and the named companion controls establish the floating-point and trained-model observations for their stated inputs.

| Claim tested | Counterexample or limiting measurement | Surviving condition |
|---|---|---|
| **A GDN step always has a zero-log inverse** | At $\beta\lVert k\rVert^2=1$, $S$ and $S+ka^\top$ have the same successor for every $a$, with distinct predecessors for $a\ne0$. At $\lambda=0$, even the logged pair is fixed at $\delta=\beta v$ and $S'=\beta kv^\top$. [Singular collision](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L85) · [Zero decay](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L105) · [Rectangular rational replay](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L44) | Logging resolves the singular gate for $\lambda\ne0$. At zero decay forward replay can restart from zero. |
| **Logged real undo restores FP32 words** | Take $k=\beta=\lambda=v=1$. Predecessors **0 and $2^{-26}$** both produce **$(S',\delta)=(1,1)$**. The rounded correction absorbs the subtraction and the rounded final update absorbs the small predecessor, even with `fmaf`. [FP32 step](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L82) · [Collision fixture](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L147) | Forward publication from a bit-exact checkpoint can reproduce the original rounding schedule. One pair of output/log words cannot identify both inputs. |
| **One of 64-step undo or 64-step forward replay always certifies $10^{-4}$** | For $A=10^{-7}, B=1, r=W=64$, the gap is $(10^{-4/64},10^{-3/64})\approx$ **$(0.865964,0.897687)$**, with $\lambda_*\approx0.881683$ and **$T_{\min}=10^{-3.5}\approx3.162\times10^{-4}$**. On the 16×12 FP32 head at $\lambda=.5$, relative undo error was $1.396\times10^{12}$ and the forward tail matched every word. At $.95$, errors were $4.129\times10^{-6}$ and $1.145\times10^{-2}$. [Exact open gap](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L193) · [FP32 sweep](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L101) | The open interval describes failure of both certificates. Actual errors depend on the trajectory. The separate 128×128 study first exceeded $10^{-3}$ in undo at depths 15 and 60 for $.5$ and $.85$. |
| **An accurate single-layer draft guarantees a faster whole model** | With $c\ge\alpha$ no positive depth strictly wins. Even with $c=.55<\alpha=.60$, $K=4$ gives $E_K=2.3056$ and **0.72050×**. Across all **28 layers** of trained Qwen3-Reranker-0.6B, the companion's 50% SwiGLU mask gave acceptance **0.4364541 / 0.2766486** on two prefixes. [Boundary examples](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L480) · [Cost replay](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L242) · [Control model](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | Verify end-to-end processed laws and the per-depth cost. At $K=1$, $c=\alpha$ ties. At larger $K$ the strict threshold is the mean of $\alpha^1,\ldots,\alpha^K$. |
| **A peaked target makes a generic LM-head norm bound decisive** | At $p=q$, exact acceptance is one. Isotropic early acceptance was only **0.000847** in the repository's 256-dimensional fixture. On the companion's full QFN-size synthetic $248,320\times2,560$ head, a .999155 top probability and an oracle top-64 shortlist still gave **$1.62\times10^{-19}$** with row norms and $3.09\times10^{-19}$ with fitted rank-32 SVD. [Repository subspace experiment](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L289) · [Decision theorem](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L488) | A subspace-aligned query raised early acceptance to .999999 in the small fixture and .99976 for the full-size SVD control. Unresolved draws require refinement. |
| **Twelve-byte FP32 partition summaries guarantee an exact decision** | For logits **$(0,-20)$** and **$u=q_0=1$**, $Z=1+e^{-20}>1$ strictly rejects. Round-to-nearest-even binary32 gives $Z=1$ and **spuriously accepts** on equality. [Binary32 absorption proof](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L498) · [Rounded comparison](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L317) | Use outward enclosures and refine an ambiguous comparison, or reproduce a separately specified finite-arithmetic target. The real sampling theorem assumes the true partition. |
| **Lossless Q8_0 coding provides a broadly useful 30% bandwidth cut** | At 256 weights/tile Gaussian Q8_0 saved **2.67–2.93%** across the two studies. At 32/64 weights the repository files **expanded by 8.62% / 2.22%**. Four trained Qwen3-Reranker stored Q8_0 matrices saved **2.99–3.56%**. The 256-weight Gaussian bandwidth-only ceiling rounds to **1.03×**, with **>759 Gweights/s** needed for any gain at the MI50 rate. [Tile experiment](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L650) · [Decoder crossover](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L163) | Count offsets, codebooks, scales and alignment. The signed-bitplane variant also cost 70,047 / 70,180 / 70,264 B on Gaussian / crest-5.5 / pruned inputs against 69,632 raw B each. The signed-symbol code captured the large structured savings. |
| **Crest determines lossless entropy, or one FP8 compression rate applies across scale layouts** | $(64,64,0,\ldots,0)$ and $(64,-64,0,\ldots,0)$ both have K32 crest 4. Splitting symbol mass $2/32$ into equal signed halves raises entropy **0.337290 → 0.399790**, exactly **$1/16$ bit** per coordinate. With E4M3FN, $128\times128$ block scaling nearly halves the unscaled saving, **28.26% → 15.96%**. [Crest witness](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L226) · [Field and scale fixtures](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L460) · [Code entropies](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L712) | K32 crest is bounded above by $\sqrt{32}$. The symbol distribution and retained scale bits price the archive. |
| **Lower centroid residual energy guarantees lower lossless entropy** | The two expert rows $(1,1,-1,-1)$ and $(1,-1,1,-1)$ have centroid $(1,0,0,-1)$. Subtraction **halves each row's energy, 4 → 2**, and **increases coordinate entropy from 1.0 to 1.5 bits**. [Exact entropy and energy](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L350) · [Rational witness](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L757) | The $-\tfrac12\log_2 r$ rate saving needs the common distortion law. A lossless encoder must price its actual residual symbols and its centroid. |
| **A 512-expert bank saving pays for ten cold experts** | With an 8.5-bpw centroid and $r=(1-\rho)(511/512)$, savings require $\rho>1-4^{-8.5/u}/(511/512)$. The crossover is **0.020839** at $u=512$ but **0.691612** at $u=10$. Orthogonal experts ($\rho=0$) **grow the 77,017,907,200 B bank by 229.38 MB** in this model. [Storage and cold tests](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L408) · [Formal threshold witnesses](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L418) · [Numerical enclosures](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L757) | Charge the centroid once for each independently cold cluster. The 229.38 MB increase equals $(120,795,955,200/8)[8.5/512+\tfrac12\log_2(511/512)]$ bytes. |
| **The whole-model optimum always improves the baseline** | Choose $a_i=4^{b_i^0}$ for the exact nine-row budget. Then every baseline per-weight distortion is one, AM–GM already attains equality, $g=1$ and the iso-distortion saving is **zero bytes**. [Equality iff](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L528) · [Constructed zero-gain case](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L879) | Strict gain requires at least one component to miss equality at the baseline rates. Quadrupling only the GDN sensitivity produces the positive case in 12C. |

## 4. Complete one-to-one Lean 4 theorem traceability matrix

The two modules contain **28 + 28 = 56 public theorems**. Each row links to the declaration in source order. The probability statements use real laws, the coding bijections operate on words, and the integer ledgers count the specified layouts. Empirical percentages and trained-model observations have the scopes given in Sections 1–3.

### GDNUndoLogAndSelfSpeculation (28)

| Public theorem | Category | Verified statement |
|---|---|---|
| [gdn_step_rank_one](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L46) | Accuracy / Soundness | The rectangular gated update equals the decayed state plus the outer product of the key and its logged value correction. |
| [logged_undo_exact](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L55) | Accuracy / Soundness | Subtracting that outer product and dividing by nonzero decay recovers the predecessor for every gate and key. |
| [no_log_sherman_morrison](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L66) | Accuracy / Soundness | If $1-\beta\lVert k\rVert^2\ne0$, the rank-one Sherman–Morrison factor is a left inverse of $I-\beta kk^\top$. |
| [no_log_recovery](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L76) | Accuracy / Soundness | Removing the target write, applying that left inverse and undoing the nonzero decay recovers the state without the correction. |
| [singular_update_collision](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L85) | Counterexample / Barrier | At $\beta\lVert k\rVert^2=1$, adding $ka^\top$ preserves the successor and changes the predecessor whenever $a\ne0$. |
| [zero_decay_replay](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L105) | Counterexample / Barrier | At zero decay the correction equals $\beta v$ and the successor equals $\beta kv^\top$ for every input, including a zero replay state. |
| [rollback_error_expansion](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L120) | Accuracy / Soundness | The terminal error is multiplied by all reciprocal decays. A post-division defect at step $j$ is multiplied by the reciprocal product over $i<j$. |
| [rollback_terminal_perturbation](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L137) | Accuracy / Soundness | With positive decays, fixed writes and zero local defects, rollback is exact at the true endpoint. A terminal perturbation gains exactly the full reciprocal product. |
| [decay_balance](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L154) | Accuracy / Soundness | For $0<A\le B$ and positive depths, the crossing lies in $(0,1]$ and both error budgets equal $T_{\min}$ there. |
| [decay_minimax](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L175) | Effectiveness / Dominance | Above the crossing the undo budget is at most $T_{\min}$. Below it the forward budget is at most $T_{\min}$. Their minimum satisfies this bound for every positive decay. |
| [decay_gap_witness](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L193) | Counterexample / Barrier | The 64-step crossing gives $10^{-7/2}>10^{-4}$. Joint failure occurs exactly between $10^{-4/64}$ and $10^{-3/64}$. |
| [qfn_snapshot_and_undo_bytes](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L233) | Effectiveness / Dominance | One image costs 117,669,888 B. The three record sizes are 3,250,944, 2,661,120 and 3,354,624 B with strict image crossovers after depths 36, 44 and 35. |
| [qfn_native_retention_bytes](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L248) | Effectiveness / Dominance | At capacity 16, per-head headers, three checkpoints and sixteen aligned correction slots total 369,930,240 recurrence bytes across QFN. |
| [coupling_mass_identities](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L270) | Accuracy / Soundness | For unit-sum laws, the positive residual sums to TV and the tokenwise overlap sums to $1-\mathrm{TV}$. |
| [speculative_output_exact](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L287) | Accuracy / Soundness | For positive TV the normalized residual is nonnegative and sums to one. Its rejection-weighted mixture with the accepted mass gives $p_x$ for every token. |
| [zero_tv_full_acceptance](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L297) | Accuracy / Soundness | Zero TV implies identical laws and acceptance probability one for a normalized target. |
| [coupling_agreement_le](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L306) | Accuracy / Soundness | The agreement mass of any nonnegative joint law with the stated marginals is bounded by their overlap. |
| [softmax_tv_linf](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L347) | Accuracy / Soundness | Coordinatewise logit errors bounded by $\epsilon$ give softmax TV at most $\tanh(\epsilon/2)$. |
| [binary_softmax_attainment](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L371) | Accuracy / Soundness | Swapping the binary logits $(\epsilon,0)$ attains $\tanh(\epsilon/2)$ at infinity radius $\epsilon$ and Euclidean radius $\sqrt2\,\epsilon$. |
| [logit_spread_le_l2](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L389) | Accuracy / Soundness | Under an $L_2$ error budget $\epsilon$, the difference of any two coordinate perturbations is at most $\sqrt2\,\epsilon$. |
| [softmax_tv_l2](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L412) | Accuracy / Soundness | Midrange centering yields TV at most $\tanh(\epsilon/(2\sqrt2))$ for every finite vocabulary at Euclidean radius $\epsilon$. |
| [softmax_acceptance_floor](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L436) | Effectiveness / Dominance | On a nonempty vocabulary, an infinity-radius logit certificate gives acceptance at least $1-\tanh(\epsilon/2)$. |
| [expected_tokens_geometric](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L447) | Accuracy / Soundness | The capped first-rejection expectation equals $\sum_{i=0}^K\alpha^i$. Multiplying that sum by $1-\alpha$ gives $1-\alpha^{K+1}$. |
| [wall_clock_speedup](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L462) | Effectiveness / Dominance | For $K>0$ and $\alpha\in[0,1]$, strict gain is equivalent to $Kc<\sum_{i=1}^K\alpha^i$ and requires $c<\alpha$. |
| [speedup_boundary_examples](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L480) | Counterexample / Barrier | At $K=1$, $c=\alpha$ ties. With $K=2,\alpha=1/2,c=2/5$, expected yield is below round cost despite $c<\alpha$. |
| [partition_decision_certificates](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L488) | Accuracy / Soundness | A positive partition enclosure certifies inclusive acceptance with the upper endpoint and strict rejection with the lower endpoint. |
| [fp32_partition_rounding_trap](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L498) | Counterexample / Barrier | For $(0,-20)$ the exact partition exceeds one and its reciprocal is below one. Binary32 nearest-even rounding of the partition on the unit binade gives one. |
| [tp_ring_wire_ledger](../MLResearch/GDNUndoLogAndSelfSpeculation.lean#L522) | Effectiveness / Dominance | For 16 rows at TP4/TP8, 12 B/rank/row gives 2,304/10,752 aggregate ring bytes against 47,677,440/111,247,360 dense bytes. Ratios are $20,693+1/3$ and $10,346+2/3$. |

### LosslessWeightEntropyAndAllocation (28)

| Public theorem | Category | Verified statement |
|---|---|---|
| [entropy_le_kraft_length](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L68) | Accuracy / Soundness | For a positive normalized source and Kraft-admissible lengths, Shannon entropy bounds expected code length from below. |
| [ideal_lengths_attain_entropy](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L77) | Accuracy / Soundness | Ideal real lengths $-\log_2 p_i$ exhaust Kraft mass and attain expected length $H(p)$. |
| [entropy_eq_kraft_length_iff](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L85) | Accuracy / Soundness | Under Kraft's inequality for a positive source, equality with entropy holds exactly when every length equals its ideal length. |
| [no_injective_shorter_words](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L97) | Counterexample / Barrier | There is no injection from all $2^N$ source words into the set of binary strings of length strictly below $N$. |
| [shorter_forces_longer](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L113) | Counterexample / Barrier | Among Kraft-admissible lengths for all $N$-bit inputs, any length below $N$ forces some length above $N$. |
| [exponent_split_fields](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L136) | Accuracy / Soundness | With exponent radix $e$ and mantissa radix $m$, a word $x$ yields $(\lfloor x/m\rfloor\bmod e,\ x\bmod m + m\lfloor x/(me)\rfloor)$. |
| [bf16_split_round_trips](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L147) | Accuracy / Soundness | Both inverse compositions are identities between all 16-bit words and pairs of eight-bit fields. |
| [fp8_split_round_trips](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L152) | Accuracy / Soundness | Both inverse compositions are identities between all E4M3FN bit patterns and pairs of four-bit fields. |
| [tile_metadata_break_even](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L157) | Effectiveness / Dominance | A coded tile is strictly shorter exactly when its metadata costs fewer bits than $T(W-\bar L)$. |
| [bandwidth_decode_crossover](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L163) | Effectiveness / Dominance | Under perfect overlap, the maximum of compressed read time and decode time equals read time iff $R\ge B/(fb)$ for $0<f<1$. |
| [k32_crest_ceiling](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L184) | Accuracy / Soundness | Peak squared is at most total energy, giving peak/RMS at most $\sqrt{32}$ for every nonzero 32-coordinate block. |
| [equal_crest_different_entropy](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L226) | Counterexample / Barrier | Two crest-four blocks have peak 64 and RMS 16. Giving their two nonzero coordinates opposite signs adds exactly $1/16$ bit of coordinate entropy. |
| [native_bytes_per_weight](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L262) | Accuracy / Soundness | The exact bytes per weight for Q8_0, Q4_K, Q5_1, Q5_K and source MXFP4 are $17/16,9/16,3/4,11/16,17/32$. |
| [qfn_active_and_bank_ledger](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L275) | Effectiveness / Dominance | The nine rows total 6,671,300,480 active parameters and 6,190,890,560 B. The eligible subset costs 3,556,802,560 B and the entire routed bank costs 77,017,907,200 B. |
| [deepseek_v3_routed_ledger](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L282) | Effectiveness / Dominance | 58 routed layers with eight selected experts yield 20,434,649,088 FP8 data bytes and 4,988,928 FP32 scale bytes, totaling 20,439,638,016 B. |
| [centroid_pythagorean](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L299) | Accuracy / Soundness | Total expert squared energy equals $E$ times centroid squared energy plus the sum of residual squared energies. |
| [mean_residual_energy](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L313) | Accuracy / Soundness | Equal squared norms $\sigma^2$ and the stated sum of off-diagonal inner products give mean residual energy $\sigma^2(1-\rho)(1-1/E)$. |
| [centering_halves_energy_increases_entropy](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L350) | Counterexample / Barrier | For each of two explicit expert rows, centering takes energy from 4 to 2 and coordinate entropy from 1 to $3/2$ bits. |
| [shared_centroid_mulVec](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L364) | Accuracy / Soundness | Any common matrix factors out of a weighted sum of matrix–vector products and acts once on the weighted input sum, even with distinct expert inputs. |
| [ten_expert_down_ledger](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L374) | Effectiveness / Dominance | Reusing ten down matrices on 16 rows saves 1,331,200 cold B and takes dense matrix work from 524,288,000 to 576,716,800 FLOPs. |
| [centroid_rate_comparison](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L392) | Effectiveness / Dominance | Given positive residual fraction $r$ and amortization $u$, the common-rate saving beats centroid cost $b_C$ iff $r<4^{-b_C/u}$. The reverse strict inequality characterizes growth. |
| [storage_and_cold_break_even](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L408) | Effectiveness / Dominance | Storage and cold-read tests use the same residual fraction and thresholds $4^{-b_C/E}$ and $4^{-b_C/k}$ for cluster size $E$ and selected count $k$. |
| [qfn_centroid_correlation_thresholds](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L418) | Counterexample / Barrier | With 512 experts and an 8.5-bpw centroid, orthogonal experts increase storage and a ten-expert cold saving requires $\rho>0.69$. Section 3 evaluates the sharper crossover. |
| [weighted_allocation_lower_bound](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L520) | Accuracy / Soundness | Every allocation at the fixed bit budget has distortion at least $N_{\rm tot}G4^{-\bar b}$ for positive counts and sensitivities. |
| [allocation_equality_iff](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L528) | Accuracy / Soundness | The distortion attains the bound iff each component's distortion per parameter equals $G4^{-\bar b}$. |
| [optimal_allocation_attains](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L537) | Effectiveness / Dominance | The logarithmic allocation spends the exact budget, equalizes all per-parameter distortions and attains the bound. |
| [optimal_strict_improvement_iff](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L579) | Counterexample / Barrier | At equal budget the explicit optimum strictly improves a baseline iff some component misses the equality condition. |
| [iso_distortion_byte_saving](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L591) | Effectiveness / Dominance | Lowering every optimal rate by $\log_4 g$ recovers baseline distortion and saves exactly $N_{\rm tot}\log_4(g)/8$ nonnegative bytes. |

## 5. Empirical verification and reproduction

From the repository root, run the deterministic standard-library experiment using Python 3.10 or later with assertions enabled. It tests rectangular GDN states in rational and rounded arithmetic, finite proposal/target laws, bounded partition decisions, actual serialized weight files, distinct-input expert products and the complete one-token ledger. The SHA-256 of the experiment **source file** is `6a6a770fc0a2efc683d3652a230a2b6d2e3d011c3a870838664cc8ef0d6adc4e`. [Experiment source](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L1) · [Suite entry point](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L982)

```sh
python3 qfn_gdn_undo_spec_and_weight_entropy_experiments.py
```

The companion study `r11_gdn_undo_and_self_spec.md` reports the 128×128 FP32 sweep, QFN-size synthetic LM head, two trained reranker prefixes and TP residual sampling trials. `r12_weight_entropy_and_centroid_coding.md` reports the 262,144-weight held-out files and four trained matrices. The repository experiment uses a 16×12 FP32 head, a 256-dimensional early-acceptance fixture and 65,536 held-out weights per distribution. Its DeepSeek projection also cross-checks the larger study's recorded file sizes. [FP32 sweep](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L101) · [Early-acceptance fixture](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L289) · [Held-out files](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L650) · [Routed projection](../qfn_gdn_undo_spec_and_weight_entropy_experiments.py#L722)

### Verified stdout

CPython 3.10.12 produced 74 lines, **4,951 bytes including the final LF**. The SHA-256 of those bytes is `e38d5d21d64bbb484c3b83986d1170a28c3439a57e541347698167fbd4c794f5`. To reproduce the digest, run `python3 qfn_gdn_undo_spec_and_weight_entropy_experiments.py | sha256sum`.

```text
QFN GDN undo, self-speculation and weight entropy | synthetic witnesses | logical bytes

1. GDN rank-one undo, singularity and decay (11A)
  Singular logged real error 0.0. A key-direction shift collides without the log.
  Sherman-Morrison inverse exact off the singularity. Zero decay erases both predecessors.
  FP32 predecessors 0 and 2^-26 both give (state, delta) = (1, 1).
  64-step relative Frobenius error, FP32 head 16 x 12
    decay        undo   forward from zero
    0.000   undefined   0.000e+00
    0.500   1.396e+12   0.000e+00
    0.850   4.100e-03   1.090e-05
    0.950   4.129e-06   1.145e-02
    0.990   3.504e-07   1.295e-01
    0.999   2.137e-07   2.183e-01
  lambda* = 0.881683, T_min = 3.162278e-04. Both bounds exceed 1e-4 inside (0.865964, 0.897687).
  Snapshot 113,246,208 dense + 4,423,680 conv1d = 117,669,888 B.
  Packed      3,250,944 B/token, last cheaper depth 36.
  Shared keys 2,661,120 B/token, last cheaper depth 44.
  64B-aligned 3,354,624 B/token, last cheaper depth 35.
  Llaminar cap-16 recurrence retention 369,930,240 B.

2. Certified self-speculation and early partition decisions (11B)
  1,225 rational law pairs give alpha = 1 - TV and recover every target probability.
  At eps=.7, attained softmax TV is 0.33637554 for L_inf and 0.24255531 for L2.
  At K=4 and alpha=.60, E_K = 2.3056 and strict gain requires c < 0.3264. At c=.55 the speed is 0.72050x.
  Rational partition gates certified 5,408 accepts and 432 rejects, with 2,352 unresolved and 0 incorrect.
  With p=q, early acceptance was 0.000847 for the isotropic query and 0.999999 for the subspace-aligned query.
  For (0, -20) and u=q0=1, true Z > 1 rejects and binary32 Z = 1 spuriously accepts.
  At 12 B/rank/row, equal-scope ring wire ratios are 20,693.33x at TP4 and 10,346.67x at TP8.

3. Lossless floating-point and Q8_0 weight codecs (12A)
  65,536 held-out weights per fixture. File sizes include headers, scales, offsets and tile padding.
  Format / distribution       tile   entropy       raw B     coded B     saved
  BF16 Gaussian                256    2.5478     131,072      88,226    32.69%
  E4M3FN unscaled              256    1.4148      65,536      47,018    28.26%
  E4M3FN block-scaled          256    2.5548      65,552      55,091    15.96%
  Q8_0 Gaussian                 32    7.6853      69,632      75,635    -8.62%
  Q8_0 Gaussian                 64    7.6853      69,632      71,180    -2.22%
  Q8_0 Gaussian                256    7.6853      69,632      67,772     2.67%
  Q8_0 crest 5.5               256    4.5942      69,632      42,442    39.05%
  Q8_0 90% pruned              256    1.1288      69,632      18,410    73.56%
  Signed bitplane files round-trip in 70,047, 70,180 and 70,264 B for Gaussian, crest-5.5 and pruned Q8_0.
  The crest-4 pair has H = 0.337290 and 0.399790, a gap of 1/16 bit.
  On 20,439,638,016 routed DeepSeek-V3 B/token, the sample projects 3.262 GB/token saved. The Track 12 reference projects 3.282.

4. Cross-expert centroid and delta coding (12B)
  Rational Pythagorean and equicorrelated residual identities exact.
  Residual energy fraction 1/2, pooled entropy 1.0 -> 1.5 bits.
  Common-rate break-even rho is 0.020839 for bank storage and 0.691612 for ten cold experts.
  Factored down projections agree on 16 rows. Reusing ten experts gives 12,288,000 -> 10,956,800 cold B, 524,288,000 -> 576,716,800 matrix FLOPs.

5. Whole-model weighted AM-GM and active decode ledger (12C)
  Component                 active parameters     weight B/token
  GDN                        2,086,510,464      2,229,566,976
  Routed experts             2,359,296,000      1,504,256,000
  HC                           640,624,640        695,132,160
  Vocabulary head              635,699,200        675,430,400
  QSA                          617,358,336        674,402,304
  Shared expert                236,052,480        251,166,720
  Router                        62,914,560        125,829,120
  PLE                           32,842,240         35,104,160
  Input embedding                    2,560              2,720
  Total 6,671,300,480 parameters, 6,190,890,560 B/token, 7.423909 effective bpw.
  Eligible GDN/HC/head Q8_0 3,556,802,560 B, full routed bank 77,017,907,200 B.
  Stored bits/weight   Q8_0 8.5   Q4_K/IQ4_NL 4.5   Q5_1 6   Q5_K 5.5   IQ4_XS/MXFP4 4.25   scaled FP8 8.001953125
  Weighted AM-GM equality attained at the exact budget. a_i = 4^b_i gives zero gain.
  Quadrupling GDN sensitivity lowers equal-byte distortion by 20.405%. Equal-distortion saving N*log4(g)/8 = 137.286 MB.

6. End-to-end Track 11 and 12 cross-check
  Snapshot and retention reconcile with GDN shapes. The head ledger implies 993,280 B per dense logit row.
  Reusing the down weights across 16 rows saves 1,331,200 cold B and adds 52,428,800 FLOPs.
  Held-out Gaussian Q8_0 projects 95.009 MB/token saved on eligible matrices, 6.095882 GB/token across the ledger.

PASS  All six sections verified.
```

### Paranoid Lean verification

Lean 4.34.1 passed the warnings-as-errors build, Batteries linters, source-hygiene and kernel/axiom audit, and the trust-zero umbrella recheck. The gate verified **40 modules and 4,289 declarations at `trustLevel = 0`**. The source inventory counted **1,067 public theorems** and all **12 Python suites** passed. The umbrella recheck exits silently on success. The final two lines come from the theorem count and Python suite loop. [Pinned toolchain](../lean-toolchain#L1) · [Project configuration](../lakefile.toml#L12) · [CI checks](../.github/workflows/lean.yml#L24) · [Kernel audit](../scripts/Audit.lean#L210)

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
ℹ [3092/3301] Replayed MLResearch.Common
info: MLResearch/Common.lean:55:0: 'MLResearch.sq_loss_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound]
info: MLResearch/Common.lean:56:0: 'MLResearch.sq_loss_eq_zero_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: MLResearch/Common.lean:57:0: 'MLResearch.sq_loss_add_le' depends on axioms: [propext, Classical.choice, Quot.sound]
info: MLResearch/Common.lean:58:0: 'MLResearch.young_sq_le' depends on axioms: [propext, Classical.choice, Quot.sound]
info: MLResearch/Common.lean:59:0: 'MLResearch.sq_convex_comb_le' depends on axioms: [propext, Classical.choice, Quot.sound]
Build completed successfully (3301 jobs).
Running linter on specified modules: [MLResearch]
-- Linting passed for MLResearch.
MLAudit PASSED: 40 modules, 4289 declarations verified at trustLevel=0 (axioms ⊆ {propext, Classical.choice, Quot.sound}; 0 sorry/admit/unsafe/custom-axioms/overrides).
1067 public theorems
12 Python suites passed
```

Both track modules also passed individual trust-zero checks. Across their 56 public theorems, `#print axioms` reported only dependencies from `propext`, `Classical.choice` and `Quot.sound`. To reproduce the per-theorem check in declaration order, run the following after the build.

```sh
set -eu
for module in GDNUndoLogAndSelfSpeculation LosslessWeightEntropyAndAllocation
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

The document audit matched **56/56** matrix rows to the corresponding theorem names and declaration lines. It resolved all 176 relative links, checked 27 pinned Llaminar citations against the checkout and the 14 corresponding Git blobs, and compared both output fences byte for byte with the captures. The report passed the machine-local path and URI hygiene check.
