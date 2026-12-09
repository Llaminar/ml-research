# Track 72 · Startup GDN head layout, ExpertOverlay warm seeding and symmetric TP repacking

The QFN loader can fix GDN head ownership, initial expert residency and tensor-parallel block boundaries before the first request. These choices have different accuracy contracts. A consistent head permutation preserves the real GDN output. A resident expert set changes where a dispatch runs. A TP repack must preserve decoded weights, arithmetic and reduction order wherever bit parity is required.

| Startup decision | Quantitative result | Deployment scope |
|---|---|---|
| Store GDN heads in contiguous [FP16 \| FP32] blocks | 704 designated FP32 heads with a 48-byte owner map per layer. Promoting key triples allows 732–1,599 FP32 heads with the observed layer counts. | Proposed physical layout for batched serving. The measured adaptive state operation already takes 12.357 ms at B=64. |
| Seed a hybrid ExpertOverlay from several domains | Held-out decode gains at all six tested capacities. At C=128, 50.1008% becomes 60.6788% before runtime priming. | Measured dispatch coverage. Service-time savings depend on CPU, GPU and transfer costs. |
| Repack the Q2_0 intermediate to K32 before sharding | TP4 rank widths become 160 columns each. Measured VRAM skew falls from 147.5 MB and 15.0 MB to 0.00 MB. | Shipped in the MI50 milestone ending at `3a7754d22`. |

The live archive covers a 595-token prose prefill (PF) and 63 greedy decode steps (DEC) on the unsplit CPU FP32 reference. Batch 20 adds a 554-token C++20 and numerical linear algebra prefill, 31 decode steps, cross-prompt statistics and the RTX state measurements. The MI50 release timings and memory measurements come from the audit. [Live profile](qfn_live_numerical_profile_q4kxl.json) · [Batch 20 validation](qfn_batch20_outofsample_validation.json) · [MI50 audit §10.1](qfn_empirical_trained_qfn_mi50_audit.md#L843)

## A. Head layout and shared-key ownership

QFN has 36 GDN layers, each with 16 shared Q/K heads and 48 value heads of width 128. Key owner $k$ serves value heads $3k,3k+1,3k+2$. Track 60B already shares each Q/K Gram result on CUDA and ROCm. The audit verified byte-identical static FP32 `ssm_a` and `dt_bias` on `UD-Q4_K_XL` and `UD-IQ1_S`. Those tensors are available at load time. The reported correlation is between **live per-head median decay on two prompts**. Computing a precision mask from weights alone would require an independently validated predictor. A loader can instead read a calibration mask keyed to the checkpoint. [Shared Gram implementation](qfn_empirical_trained_qfn_mi50_audit.md#L662) · [Decay capture and static tensors](qfn_empirical_trained_qfn_mi50_audit.md#L680)

### What the permutation preserves

Let $p(j)$ map physical slot $j$ to its logical value head. A stable partition lists the half-precision IDs first and the protected IDs second. For a fixed batch row, history and output coordinate, write the head contribution as $O_h f(QK_{\lfloor h/3\rfloor},VZ_h,\alpha\beta_h,\mathrm{conv}_h,\mathrm{norm}_h,S_h)$. Here $O_h$ applies that head’s output-projection columns. Gathering every head-local argument and $O_h$ through $p$, and the shared argument through $\lfloor p(j)/3\rfloor$, preserves the initial state and commutes with each token update by induction. The final projection reindexes a finite sum for each output coordinate. Each head must retain its assigned storage policy on both sides of the comparison. Floating-point output projection can change when physical packing changes accumulation order. [Contiguous layout](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L28) · [Real output invariance](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L47)

| Physical layout | Shared Gram lookup | Number of FP32 heads per layer | Metadata and implications |
|---|---|---:|---|
| Stable-partition individual heads | `k_owner[j] = p[j] // 3` | $s$ | 48 bytes of owner IDs per layer, 1,728 bytes across 36 layers. Each logical key has exactly three consumers. |
| Stable-partition whole key triples and gather Q/K in the same key order | Physical key index `j // 3` | $3g$ | $g$ counts groups touched by the $s$ slow heads. All three consumers stay adjacent. |

If $n_k$ slow lanes occupy touched group $k$, the exact extra FP32 count is $3g-s=\sum_{k:n_k>0}(3-n_k)$. Each mixed group contributes one or two extra heads. A full group contributes zero. Since $g\leq\min(16,s)$, the promoted count is at most $\min(48,3s)$ and the tax is at most $2s$. Putting one slow lane in every group gives $s=g=16$, 48 FP32 heads and 32 extras. The owner map incurs zero precision over-promotion for that same mask. [Owner multiplicity](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L74) · [Exact allocation](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L112) · [Per-group and global bounds](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L121) · [Equality witness](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L139)

### What the captures determine

The transition matrix uses the bands $\lambda_{\rm med}<0.5$, $0.5\leq\lambda_{\rm med}<0.99$ and $\lambda_{\rm med}\geq0.99$. The verifier totals all 36 layer records in the live profile, then checks the row and column sums against the separate Track 65A inventories in Batch 20. The archived Pearson coefficient is 0.986298. The matrix independently yields $1,630/1,728=94.33\%$ agreement and zero fast↔slow transitions. Of the 727 held-out slow heads, 45 had been mid on prose. Across the two prompts, 1,331 heads reached 0.99 on at least one token. The per-head median vectors needed to recompute Pearson’s coefficient are absent from these summaries. [Live package C](qfn_live_numerical_profile_q4kxl.json) · [Track 65A/B validation](qfn_batch20_outofsample_validation.json) · [Token excursions](qfn_empirical_trained_qfn_mi50_audit.md#L915)

| Prose PF → held-out PF | Fast | Mid | Slow | Prose total |
|---|---:|---:|---:|---:|
| Fast | 237 | 29 | 0 | 266 |
| Mid | 2 | 711 | 45 | 758 |
| Slow | 0 | 22 | 682 | 704 |
| Held-out total | 239 | 762 | 727 | 1,728 |

The live profile gives layer counts without the slow-head ID list. For each observed $s$, filling complete triples first attains $3\lceil s/3\rceil$ FP32 heads. Placing one slow head in as many different triples as possible attains $3\min(s,16)$. The table shows fast/mid/slow counts and these two attainable FP32 endpoints. The machine-readable slow total is 704 in both the layer census and the transition rows. Audit §8.4 quotes 703 in its earlier threshold summary. [Layer census](qfn_live_numerical_profile_q4kxl.json) · [Earlier threshold summary](qfn_empirical_trained_qfn_mi50_audit.md#L682)

| Layer | F / M / S | FP32 range | Layer | F / M / S | FP32 range | Layer | F / M / S | FP32 range |
|---:|---|---:|---:|---|---:|---:|---|---:|
| 0 | 26 / 10 / 12 | 12–36 | 16 | 3 / 12 / 33 | 33–48 | 32 | 3 / 12 / 33 | 33–48 |
| 1 | 11 / 22 / 15 | 15–45 | 17 | 5 / 24 / 19 | 21–48 | 33 | 5 / 27 / 16 | 18–48 |
| 2 | 8 / 24 / 16 | 18–48 | 18 | 2 / 22 / 24 | 24–48 | 34 | 2 / 24 / 22 | 24–48 |
| 4 | 8 / 23 / 17 | 18–48 | 20 | 3 / 21 / 24 | 24–48 | 36 | 4 / 20 / 24 | 24–48 |
| 5 | 13 / 21 / 14 | 15–42 | 21 | 7 / 29 / 12 | 12–36 | 37 | 8 / 28 / 12 | 12–36 |
| 6 | 11 / 25 / 12 | 12–36 | 22 | 12 / 19 / 17 | 18–48 | 38 | 10 / 19 / 19 | 21–48 |
| 8 | 7 / 24 / 17 | 18–48 | 24 | 6 / 27 / 15 | 15–45 | 40 | 8 / 17 / 23 | 24–48 |
| 9 | 3 / 22 / 23 | 24–48 | 25 | 3 / 23 / 22 | 24–48 | 41 | 10 / 17 / 21 | 21–48 |
| 10 | 8 / 23 / 17 | 18–48 | 26 | 8 / 19 / 21 | 21–48 | 42 | 7 / 34 / 7 | 9–21 |
| 12 | 6 / 18 / 24 | 24–48 | 28 | 6 / 17 / 25 | 27–48 | 44 | 5 / 4 / 39 | 39–48 |
| 13 | 2 / 34 / 12 | 12–36 | 29 | 2 / 35 / 11 | 12–33 | 45 | 17 / 16 / 15 | 15–45 |
| 14 | 2 / 18 / 28 | 30–48 | 30 | 2 / 15 / 31 | 33–48 | 46 | 23 / 13 / 12 | 12–36 |

Summing the endpoints gives 732–1,599 FP32 heads, or **28–895 extra** over the mapped layout. At TP1 and B=64 each extra dense $128\times128$ state costs $64\cdot128^2\cdot(4-2)=2$ MiB, hence 56–1,790 MiB of additional resident state. These are placement bounds. Measuring the actual tax requires the logical mask and its original key ownership. [Verification suite](../qfn_startup_gdn_layout_router_seeding_experiments.py)

### What the GPU measurements establish

For a nonempty warp, count the formats among its active lanes. If each format’s accesses fit one aligned line and the two formats use distinct lines, this count also gives the number of lines addressed by that warp instruction. A uniform warp takes one format path and touches one line. A mixed warp takes two paths and touches two lines. The suite exercises two 32-lane warps, one word per lane, distinct 128-byte-aligned regions. Alternating formats give four warp-line incidences, packing gives two. A split at lane 21 still produces a mixed warp if a single launch spans the boundary. Separate format ranges with tail predication remove that mixed warp. Actual transactions depend on lane mapping, sector size, vector width, alignment and cache state. If lanes already access columns of a single head, a head mask can be warp-uniform before packing. [Warp and line theorem](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L86) · [Address-level simulation](../qfn_startup_gdn_layout_router_seeding_experiments.py)

| RTX 3090, TP1 B=64, state operation | ms/step | Precision scope |
|---|---:|---|
| Dense FP32 | 17.463 | Reference storage |
| Adaptive FP16 fast+mid, FP32 designated slow | 12.357 | 5.106 ms saved, 1.413× |
| Dense FP16 | 8.854 | Held-out slow-head FP16 median relative error about $1.07\times10^{-3}$ |

Zero designated-slow FP16 storage drift requires FP32 from initialization, identical inputs and the same update arithmetic as the FP32 reference. This applies to heads actually designated for protection. The 12.357 ms measurement establishes the adaptive baseline. Incremental timing for startup co-permutation, owner-map lookup and whole-triple promotion requires a new comparison. Single-request MI50 TP4 state R+W was only 0.120 ms across 36 layers. [State timings and held-out errors](qfn_batch20_outofsample_validation.json) · [Batched serving scope](qfn_empirical_trained_qfn_mi50_audit.md#L918) · [MI50 single-request ceiling](qfn_empirical_trained_qfn_mi50_audit.md#L684)

## B. Expected-hit optimality and worst-domain coverage

At one layer, let $q^{(d)}_i$ be the fraction of domain $d$’s routed slots assigned to expert $i$. For a resident set $S$, $H_d(S)=\sum_{i\in S}q^{(d)}_i$. With nonnegative workload weights summing to one, $\bar q_i=\sum_d w_dq^{(d)}_i$. Commuting two finite sums gives $H_{\bar q}(S)=\sum_dw_d H_d(S)$. Replacing a resident $i$ by a cold $j$ changes this objective by exactly $\bar q_j-\bar q_i$. Thus a capacity-$C$ set is optimal exactly when every resident has at least as much pooled mass as every cold expert. Ties can use logical expert ID for reproducibility. [Mixture identity](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L163) · [Exchange characterization](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L170) · [Existence for every feasible budget](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L178)

For a worst-domain guarantee, assume $1\leq D$, $C=Dk\leq E$ and $k\geq1$. Take each domain’s top $k$ and form their union $S_{\rm mix}$, filling any spare slots arbitrarily. Partition any domain’s optimal $C$ experts into $D$ sets of size $k$. Each part has mass at most the top-$k$ mass for that domain. Nonnegative mass makes the union at least as good as its own-domain subset. Consequently
$$
H_d(S_{\rm mix})\geq H_{\rm opt}^{(d)}/D,
\qquad
\min_d H_d(S_{\rm mix})\geq \min_d H_{\rm opt}^{(d)}/D>0.
$$
This proof also covers overlapping domain supports. For indivisible budgets, taking $\lfloor C/D\rfloor$ slots per domain leaves a remainder to allocate. With $C<D$, disjoint supports can force a zero floor. [Quota comparison](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L193) · [Balanced floor](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L211)

The factor is sharp. Take $D\geq2$ domains uniform on mutually disjoint blocks of $C$ experts. A single-domain top-$C$ seed hits zero in every other domain. Any $C$-slot cache has a domain with at most $k$ slots, so its worst-domain hit is at most $k/C=1/D$. The balanced seed attains equality. For distributions with positive tails, disjoint **top-$C$ lists alone** allow positive cross-hit. For instance, two domains with probabilities $(0.9,0.1)$ and $(0.1,0.9)$ have different top-1 IDs and 10% cross-hit. Pooled top-$C$ maximizes the chosen average. A workload with one sufficiently large mixture weight can still starve another domain. [Zero-hit support condition](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L187) · [Minimax upper witness](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L229)

### Held-out decode before runtime priming

The single-domain seed is `oos_u_p5pf_to_hodec.hit_rate`. The multi-domain seed is `pool_u_to_hodec` in `track63b_cross_prompt_residency_and_rescues.by_C`. Both use a uniform slot capacity per layer. Each percentage counts hits out of $48\cdot31\cdot10=14,880$ held-out decode dispatch slots. The last column subtracts the stored decimal rates before rounding. [Batch 20 capacity records](qfn_batch20_outofsample_validation.json)

| C / layer | Weights across 48L (GB) | Single-domain hit (%) | Pooled hit (%) | Gain (pp) |
|---:|---:|---:|---:|---:|
| 16 | 2.41 | 10.7056 | 18.6425 | +7.9369 |
| 32 | 4.81 | 18.4610 | 27.6411 | +9.1801 |
| 50 | 7.52 | 25.4032 | 35.2352 | +9.8320 |
| 64 | 9.63 | 31.0215 | 41.0148 | +9.9933 |
| 128 | 19.26 | 50.1008 | 60.6788 | +10.5780 |
| 192 | 28.88 | 62.0363 | 75.9207 | +13.8844 |

Subtracting the displayed two-decimal percentages gives **+9.84, +10.58 and +13.88 pp** at C=50, 128 and 192. In particular, the first headline uses 35.24% minus 25.40%. The C=50 prose/code PF top-50 Jaccard was 0.059. These are recorded pooled-base evaluations on held-out **decode**. The archives provide aggregate rates and omit per-expert calibration histograms and a fully specified split for fitting the pool. They support neither reconstructing its exact IDs nor estimating a worst-case rate on a third, unseen domain. Runtime PF-primed shadow promotion and two-hit EWMA-LFU are separate policies with separate migration costs. [Cross-domain measurements](qfn_batch20_outofsample_validation.json) · [Hybrid rescue and priming](qfn_empirical_trained_qfn_mi50_audit.md#L883)

## C. What static router geometry certifies

The live package contains 48 router summaries, each for a $512\times2560$ matrix. The suite recomputes stable rank as $\lVert W\rVert_F^2/\sigma_1^2$ and the row-norm ratio from the extrema, within the precision of the stored fields. Here `pair_cos_max` is the maximum over pairs **within one layer**, followed by the listed statistic across layers. [Live package B, static weights](qfn_live_numerical_profile_q4kxl.json) · [Audit §9.3](qfn_empirical_trained_qfn_mi50_audit.md#L753)

| Statistic across layers | Minimum | Median | Maximum |
|---|---:|---:|---:|
| Stable rank | 2.11793 | 3.126295 | 5.14585 |
| Maximum pair cosine | 0.868582 | 0.963915 | 0.991643 |
| Largest / smallest row norm | 1.74276 | 3.53709 | 7.34990 (L44) |

For $z_i=\langle w_i,x\rangle$, the absolute envelope is $|z_i|\leq\lVert w_i\rVert R$ when $\lVert x\rVert\leq R$. For two rows the tighter certificate is $|z_i-z_j|\leq\lVert w_i-w_j\rVert\lVert x\rVert$. If their lengths are $a,b>0$ and their cosine is at least $1-\varepsilon$, then
$$
\lVert w_i-w_j\rVert^2=(a-b)^2+2ab(1-\cos\theta)
\leq(a-b)^2+2ab\varepsilon .
$$
For unit-length rows at cosine 0.964 this bounds the unit-input logit gap by $\sqrt{0.072}\simeq0.2683$. The norm mismatch term matters for actual pairs. A strict dominance certificate additionally needs input direction. For example, if $\langle w_i,x\rangle\geq\gamma a\lVert x\rVert$ with $\gamma a>b$ and $x\ne0$, then $z_i>z_j$. A startup index can use these bounds to identify candidate neighbors while retaining every expert ID and its exact route. [Row envelope](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L248) · [Logit gap](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L252) · [Distance identity](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L257) · [Cosine certificate](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L263) · [Directional dominance](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L276)

| Prose capture | Tokens | Untouched expert-layer IDs / 24,576 | Mean untouched per layer | Share |
|---|---:|---:|---:|---:|
| PF | 595 | 11,345 | 236.354 | 46.2% |
| DEC | 63 | 18,391 | 383.146 | 74.8% |

At L0 the norm ratio is **5.52008×**. For a two-expert top-1 example of comparable scale, take $w_1=(11/2,0)$ and $w_2=(0,1)$. On the entire activation line $x=(0,t)$ the first logit is zero. For a live trace with $0<t\leq1$ the second logit is positive on every token. The high-norm row receives 0% of dispatches, the lower-norm row 100%. Changing the activation direction to $(t,0)$ reverses the winner with exactly the same static weights. Thus weights alone cannot identify demand for an unknown activation distribution. The measured “untouched” counts describe finite traces and carry no claim of permanent expert inactivity. [Router dispatch census](qfn_live_numerical_profile_q4kxl.json) · [Orthogonal construction](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L284) · [Exact trace counts](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L294)

## D. TP block alignment and release evidence

Take logical width $F$, $P>0$ identical ranks and indivisible physical blocks of $b>0$ columns. With tail padding the loader must assign $N=\lceil F/b\rceil$ blocks. A cap of $m$ columns per rank permits at most $P\lfloor m/b\rfloor$ blocks in total. For achievability, write $N=Pq+r$, $0\leq r<P$. Give $q$ blocks to the first $P-r$ ranks and $q+1$ to the remaining $r$. Counts sum to $N$ and the largest count is $\lceil N/P\rceil$. Hence the least feasible maximum rank width is exactly $b\lceil\lceil F/b\rceil/P\rceil$. If padding is prohibited, the source format additionally requires $b\mid F$. If $bP\mid F$, all ranks receive $F/P$ columns, with zero padding. [Capacity lower bound](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L316) · [Block conservation](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L326) · [Rank cap](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L337) · [Exact minimax makespan](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L348) · [Divisible case](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L360)

| F=640, TP4 | Source blocks | Balanced rank widths | Max / ideal | Width skew |
|---|---:|---|---:|---:|
| Raw Q2_0, 64 columns | 10 | 128, 128, 192, 192 | 192/160 = 6/5 | 64 |
| Repacked K32, 32 columns | 20 | 160, 160, 160, 160 | 1 | 0 |

The raw format forces at least one rank to own at least three blocks. Balancing gives the production two-light/two-heavy layout. The raw widths correspond to four or six K32 blocks per rank, which excluded the original five-block `DualOut` specialization on the affected layers. After repacking, $32\cdot4=128\mid640$, each rank has five K32 blocks and the width-bound part of the makespan falls by a factor $5/6$. Equal widths give equal shard bytes when their per-column storage and fixed costs agree. Actual GPU memory also includes other tensors, replicated buffers and allocator overhead. [Raw arithmetic](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L372) · [Symmetric arithmetic](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L380) · [Original DualOut guard](qfn_empirical_trained_qfn_mi50_audit.md#L692)

| MI50 release measurement | PF595 baseline → release (ms) | Δ (ms) | M=1 release (ms/token) | VRAM skew baseline → release (MB) |
|---|---:|---:|---:|---:|
| UD-IQ1_M | 253.18 → 234.83 | −18.35 | 6.608 | 147.5 → 0.00 |
| UD-IQ1_S | 252.61 → 234.41 | −18.20 | 6.492 | 15.0 → 0.00 |
| UD-IQ4_XS | 236.22 → 233.52 | −2.70 | 6.789 | 0.00 at release |
| IQ4_NL | 228.87 → 228.15 | −0.73 reported | 6.824 | 0.00 at release |
| UD-Q4_K_XL | 223.96 → 223.51 | −0.45 | 6.776 | 0.00 at release |

The audit compares `3a7754d22` with `3628f0719` and reports all five PF595 and M=1 gates cleared. Both waves contribute to that comparison, including generalized DualOut, the exact FP32 multiply/add contract and QSA DirectKV changes. The −18.35/−18.20 ms values therefore describe the stacked release. Isolating K32 wall time would require a matched repack-only comparison. [Release scoreboard](qfn_empirical_trained_qfn_mi50_audit.md#L845) · [M=1 gates](qfn_empirical_trained_qfn_mi50_audit.md#L604)

## Loader and repacker changes for Llaminar/llaminar

1. **Build the GDN permutation before placing weights.** Bind the calibrated slow mask to the tensor shapes, logical head IDs and checkpoint revision. Compute the exact tax from the real mask on each rank. For a per-head layout, persist `k_owner` and keep shared Q/K and shared convolution channels indexed by that key. For a whole-triple layout, apply the same group permutation to the 16 Q/K heads. Gather the value/Z parts of `W_QKVZ`, the head slices of `W_αβ`, `conv1d`, `ssm_a`, `dt_bias`, head-indexed gated RMS parameters and `W_O_gdn` input columns consistently. Shared parameters can be broadcast. Allocate recurrent and convolution histories in the same order and version any saved state with its layout. Preserve existing TP ownership or explicitly redistribute all dependent slices. [Permutation contract](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L47)
2. **Schedule two precision ranges per batch.** Align both base pointers and handle each range’s final partial warp independently. Keep the shared Gram cache keyed by logical key ID. Compare masked, owner-map and whole-triple paths on identical B=8–64 workloads with hardware transaction counters, state bytes, warp efficiency and complete decode timings. Replay canonical logical output folds when testing bit parity, then measure any proposed reordered fold against the unsplit reference, including router IDs and logit deltas. Initialize designated slow state in FP32 at request start. [Warp contract](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L86) · [Precision sensitivity](qfn_empirical_trained_qfn_mi50_audit.md#L692)
3. **Install the hybrid base before serving requests.** Count routed slots per layer and domain offline, normalize within each domain, record workload weights, then select pooled top-$C$ with a stable tie rule. For a worst-domain service objective, reserve top-$k$ slots per domain, deduplicate the union and allocate remaining slots by pooled mass. Hand logical IDs and exact weight buffers to `DeviceMoERebalancePolicyShared` and publish a complete `ExpertOverlayRCU` generation after transfers finish. Keep CPU fallback and canonical top-10 accumulation. Record initial hits separately from PF-primed hits, subsequent two-hit promotions, PCIe bytes and latency on additional held-out requests. Use router geometry to prioritize candidates for calibration. [Pooled selection](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L170) · [Domain guarantee](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L211) · [Hybrid integration points](qfn_empirical_trained_qfn_mi50_audit.md#L886)
4. **Retain the shipped symmetric partition in all format paths.** Convert complete Q2_0 source blocks into K32 records while their original scale and code metadata are available. Validate both halves against the source decoder before assigning 160-column shards. Apply identical rank intervals to the intermediate-producing and intermediate-consuming tensors and their metadata. Preserve the loader’s rank ordering and the device contraction policy. Regression measurements should include decoded-weight parity, maximum per-rank bytes, `DualOut` eligibility, PF595, M=1 and routing/logit checks for each quant mix. [General partition criterion](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean#L348) · [Shipped repack](qfn_empirical_trained_qfn_mi50_audit.md#L847)

## Reproduction

From the repository root, the following commands check 28 public theorems in four groups of seven, run documentation lint on the module source via stdin, and run the deterministic suite. The suite reads both JSON archives and the MI50 audit table. It also enumerates all 512 masks for three key groups, compares rational head recurrences, checks mixed-width storage, exhausts small cache and TP partitions and checks a dead high-norm router. [Lean source](../MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean) · [Python suite](../qfn_startup_gdn_layout_router_seeding_experiments.py)

```sh
export PATH="$HOME/.elan/bin:$PATH"
module=MLResearch/QFNStartupGDNLayoutAndRouterSeeding.lean
grep -c '^theorem ' "$module"
lake env lean --trust=0 -DwarningAsError=true "$module"
{ cat "$module"; echo '#lint only docBlame'; } | lake env lean --trust=0 -DwarningAsError=true --stdin -
python3 -B -Werror qfn_startup_gdn_layout_router_seeding_experiments.py
```
