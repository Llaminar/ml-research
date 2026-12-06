# Machine Learning Research in Lean 4

Formally verified inference optimizations for **Qwen3.8-Flash-Next (QFN)** sparse attention and multi-token prediction, engineered against pinned reference kernels in [`llaminar/llaminar`](https://github.com/llaminar/llaminar/tree/b175b9e5d2b7643b18d6664db358e2bd9be90da0) (`qfn-megakernels` @ `b175b9e5`), **Qwen QSA**, **DeepSeek DSA / DeepInfer**, and **FlashAttention-2 / FlashAttention-4**.

Every claimed optimization is backed by **both accuracy (soundness / bit-exactness / sharp error)** and **effectiveness (work, traffic, or rescale dominance)** proofs in Lean 4 — audited at kernel trust level 0 (`18` modules, `475` public theorems, `2,153` declarations, zero `sorry`, standard axioms only) and cross-checked with deterministic stdlib Python verification suites.

---

## Headline Wins vs. Reference Kernels

Every result below is tagged by whether it delivers **Speed** (with **Bit-Exact** 0-bit drift or **Real-Exact** 0-real-error contracts), **Accuracy** (formal soundness / tighter certificates / bug prevention), or **Both**.

| Win | Gain Type | Verified Headline Result | How It Improves Upon Reference Kernels | Proofs & Docs |
|---|---|---|---|---|
| **Fused Tiled DeepSelect (streaming + sharded top-512)** | **Speed** *(Bit-Exact IDs)* | Eliminates **31.998 GiB** of FP32 score writes and **1,055.927 GiB** of score reads per cold 262K layer (`64` compactions for `B1024` at 65,536 pools). | Replaces Llaminar GPU prefill's materialized dense score grid and 33-pass `Installed` selector; shards `M=1` scans across `J` CTAs / CPU workers instead of 1 owner. | [QSATiledDeepSelect.lean](MLResearch/QSATiledDeepSelect.lean) · [QSA Plan](docs/qfn_qsa_llaminar_implementation_plan.md) |
| **Bit-Exact Dead-Work & Redundant-Load Elimination** | **Speed** *(Bit-Exact, 0 differing bits)* | Saves **5.377 GFLOP** (`5,376,573,440` FLOPs) & **12.6 MiB** on `v ≤ 2051` index-Q; **12×** GPU KV payload (`24 MiB → 2 MiB`); **24×** validation reads (`202 MiB → 8.4 MiB → 0 B`); ideal **`P`×** CPU `M=1` indexer scaling. | Fixes verified dead work in Llaminar (`b175b9e5`): unnarrowed/straddling `AllLive` index-Q rows (`R = 3` at `p = 2048`), single-worker CPU `M=1` pool scoring, 1-CTA-per-head GPU fixed-FP32 KV loads, and 24-head repeated identity-list validation. | [QSAExactDeadWorkAndSchedule.lean](MLResearch/QSAExactDeadWorkAndSchedule.lean) · [Exact Shortcuts](docs/qfn_qsa_exact_shortcuts.md) |
| **Gated Output Rounding-Cell Skipping (`SingleQ8`, `BF16`, `FP16`)** | **Speed** *(Bit-Exact payload: 0 / 2,119,552 differing bits)* | Jointly skips **65.62%** (`SingleQ8`, including FP32 scale word), **77.08%** (`BF16`), and **64.58%** (`FP16`) of sharp-row tiles with literal bit-identical output records. | Bypasses the FP32 local-max barrier in ROCm FA2 by certifying tile omission directly at QFN's post-sigmoid quantized output boundary (`65,536×` wider half-ULP for `BF16`, `8,192×` for `FP16` at shared centers). | [QSAExactQuantizedRoundingSkip.lean](MLResearch/QSAExactQuantizedRoundingSkip.lean) · [Exact Shortcuts](docs/qfn_qsa_exact_shortcuts.md) |
| **Exact IEEE-754 Running-Anchor Underflow & Absorption** | **Both** *(Bit-Exact for running-anchor FP16-PV; catches unsound `-40`)* | Skips **62.0%** full tiles (`-21.5` / `-31 ln 2`, 2× rounding cushion) and **79.9%** PV tiles (`-17.33` / `-25 ln 2`) vs. **0.0%** at `-40` (`0` mismatches in 4,096 adversarial tiles). | Strictly dominates ROCm FA2's ad-hoc `-40` cutoff on running-anchor FP16-PV kernels while formally proving ROCm's tile-local-max `-40` cutoff is *unsound* for whole tiles (`-41` yields positive normal `0x1ee6a405`). | [QSAExactIEEEUnderflowAndAbsorption.lean](MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean) · [Exact Shortcuts](docs/qfn_qsa_exact_shortcuts.md) |
| **Ordered Prefix Sharing, Lazy Rescaling (FA4) & Key Fibres** | **Speed** *(Bit-Exact for prefix/tie/fibre replay; Real-Exact for FA4 lazy & Cascade)* | **25.00%–92.03%** logical KV load reduction (`0/1,488` changed FP32 words); cuts rising-row rescales **31 → 4–6** (or **0** max-first); **75%** QK/exp savings on repeated keys (`0/72` changed words). | Eliminates redundant multi-branch KV reads, ROCm FA2's `m_tile = m_old` unit rescales (`256` multiplies + `1 expf`) and duplicate `expf(t - M)` calls, and unnecessary accumulator rescaling from FlashAttention-2. | [QSAExactLazyRescaleAndPrefixShare.lean](MLResearch/QSAExactLazyRescaleAndPrefixShare.lean) · [Exact Shortcuts](docs/qfn_qsa_exact_shortcuts.md) |
| **Certified Hadamard + Box∩Ball INT4/INT8 Index Screening** | **Both** *(Bit-Exact top-512 + outlier immunity)* | On 65,536 `crest 10` outlier keys, raw INT4 excludes **0** keys; rotated INT4 excludes **48,001 (73.2%)** and rotated INT8 excludes **64,805 (98.9%)** with 100% exact ordered top-512 IDs. | Advances beyond Qwen QSA / DeepSeek DSA exhaustive scans, Llaminar's `0.68`-radius page-ball pruning (**>42×** tighter for INT8, **>4.5×** for sparse rotated INT4), and uncertified Hadamard heuristics (Adamas/SIA); includes GPU depth-14 FP32 rounding (`γ_14`) to fix Llaminar's layer-47 sub-ULP tie reversal. | [QSACertifiedQuantizedIndex.lean](MLResearch/QSACertifiedQuantizedIndex.lean) · [QSAMoonshotHadamardQuant.lean](MLResearch/QSAMoonshotHadamardQuant.lean) · [Moonshots](docs/qfn_qsa_moonshot_research.md) |
| **Minimax Tile Substitution & Per-Head GQA Softmax Bounds** | **Both** *(Certified error + shared KV skip)* | **~200×** tighter quartet error certificate via 3-point minimax mean substitution; **49.80%** shared GQA value-read elimination; sharp `MAD` / Bhatia–Davis `SD` / `Diameter` error constants. | Replaces uncertified sparse/mean heuristics (SparQ, TriTile) and naive ratio bounds with exact worst-case certificates; directly bounds FlashAttention-4-style approximate exponentials per row. | [QSAMoonshotMinimaxTile.lean](MLResearch/QSAMoonshotMinimaxTile.lean) · [QSAMoonshotSoftmaxBounds.lean](MLResearch/QSAMoonshotSoftmaxBounds.lean) · [QSABlockUnionAndSoftmax.lean](MLResearch/QSABlockUnionAndSoftmax.lean) |
| **Spherical-Cap Angular Index Directory** | **Speed** *(Bit-Exact top-512)* | Visits only **12.30%** of 16,384 clustered keys with 100% exact top-512 recovery; gives exact break-even directory work law. | Strictly dominates Euclidean page balls on directional clusters and fixes soundness bugs where raw balls fail on solid cones and ReLU zero-zones (`≥ 45°`). | [QSAMoonshotSphericalCap.lean](MLResearch/QSAMoonshotSphericalCap.lean) · [Moonshots](docs/qfn_qsa_moonshot_research.md) |
| **MTP Prefix Trees, Tile-Plateau Packing & GDN Epoch Alignment** | **Both** *(Higher accepted tokens/sec + exact target law & survival bounds)* | **8/7×** tree/chain progress at `B = 2` on MI50 TP4 (`C_2 / 7` latency headroom); **80/51×** ratio at `M = 8` on RTX 3090 SM86 TP2; **leaf elimination** saves `L` of `B` `64 KiB/head` GDN writes; **3×** fewer epoch flushes on phase-7 neck-then-fanout trees. | Improves over Llaminar's width-1 linear MTP chain by exploiting free `kRowChunk = 4` / `bucket16` hardware slack and `P = 8` fixed-epoch boundaries; formally proves Llaminar's production `MTPSurvivalScoreInterval.h` bounds are both sound and sharp (`IsLeast`/`IsGreatest`) with a 32-bit overflow guard (`16R < 2^36`). | [MTPPrefixTree.lean](MLResearch/MTPPrefixTree.lean) · [MTPTileAndThroughput.lean](MLResearch/MTPTileAndThroughput.lean) · [MTPGdnEpochTree.lean](MLResearch/MTPGdnEpochTree.lean) · [MTPSurvivalInterval.lean](MLResearch/MTPSurvivalInterval.lean) |

> **Honest scope note:** Lean proves exact arithmetic, bit-identity, error enclosures, and logical work/traffic laws. End-to-end wall-clock GPU/CPU latency depends on kernel occupancy, fusion, and memory scheduling — see the [Llaminar Implementation & Testing Plan](docs/qfn_qsa_llaminar_implementation_plan.md) for backend qualification gates.

---

## Honestly Refuted / Killed Ideas

To prevent wasted kernel engineering, every failed conjecture and false bit-exactness shortcut is explicitly documented — and where algebraic/IEEE-754, formally disproved in Lean 4:

| Refuted Claim / Heuristic | Verdict | Exact Counterexample or Failure Mode |
|---|---|---|
| **ROCm local-max whole-tile `-40` / `-21.5` cutoff** | **Formally disproved** | `rocm_localMax_wholeTile_skip_impossible` & `rocm_neg41_output_normal`: subtracting tile-local max forces weight `1.0` on the tile's max token; at gap `-41` (`L = 64`), skipping gives `0x00000000` while unskipped gives normal binary32 `0x1ee6a405`. |
| **Post-rounding FP16 FTZ at `-14 ln 2`** | **Formally disproved** | `ftz_neg14_log2_fails`: gaps in `(ln(2^-14 - 2^-25), -14 ln 2)` (e.g. `-9.7042`) still round *up* to the smallest normal `0x0400` before flush. |
| **Dropping indexer scale `c = 1/√128` (`0x3db504f3`)** | **Formally disproved** | Adjacent binary32 scores `0x3fb504f7 < 0x3fb504f8` both round to `0x3e000003` after scaling, reversing a lower-ID tie at the top-512 cutoff. |
| **Deferring `/Z` after PV in CPU attention** | **Not bit-exact** *(Real-exact only)* | On equal logits with `V = (1, 0, 4)`, weighted PV gives `0x3fd55556` while deferred `/3` gives `0x3fd55555` (1-ULP shift). |
| **Unconditional FP32 → BF16 / SingleQ8 dominance** | **Formally disproved** | `fp32_cell_crosses_bf16_boundary` & `fp32_cell_crosses_q8_boundary`: an FP32 value sitting right beside a coarse quantization midpoint can pass FP32's margin while flipping a BF16/int8 bit. |
| **4-head sequential & query-sorted slab ReLU early exit** | **Killed empirically** | Seeded 4-head exit saved **0.00%** of head dots on spherical & clustered 128-dim keys; sorted slabs caused a **+41.0%–41.3% net FMA increase** from key-norm overhead. |
| **Lazy/Cascade ascending FP32 parity & independent 4-bit key fibres** | **Narrowed / killed** | Lazy rescaling and Cascade merge are real-exact (`~1e-16` vs. FP64) but change FP32 words (`11/12`–`12/12`, `1,197/1,488`); independent 4-bit keys yield **0** reusable key fibres. |
| **Rank-16 prefill cascade, RoPE band splitting & raw solid-cone balls** | **Killed / disproved** | Rank-16 cascade lost to dense scoring after basis/refinement overhead; RoPE fast/slow split failed on within-page drift; `raw_ball_unsound_for_solid_cone` and `relu_zero_zone_ball_impossible_ge_45` disprove naive Euclidean ball bounds. |

---

## Research Tracks & Module Map (`18` Modules, `475` Public Theorems)

### Track 1 — QFN MTP Prefix-Tree & GDN Epoch Optimizations (`179` public theorems)
- [MTPPrefixTree.lean](MLResearch/MTPPrefixTree.lean) (`53`) — Modular expected length, top-$B$ ancestor-first optimality, golden-ratio fork-vs-chain cutoff $p > (\sqrt{5}-1)/2$, Rényi-2 collision ceilings, and depth-compounding TV draft regret.
- [MTPTileAndThroughput.lean](MLResearch/MTPTileAndThroughput.lean) (`56`) — Panel-pass count $\lceil M/r\rceil$, `bucket16` / `kRowChunk = 4` free plateau slack, 10-of-512 MoE expert-union laws, and exact rational MI50 TP4 / RTX 3090 SM86 TP2 / `gfx1100` certificates.
- [MTPGdnEpochTree.lean](MLResearch/MTPGdnEpochTree.lean) (`33`) — Exact GDN leaf-elimination readout identity $S'^\top q = S^\top[\lambda(q - \eta k)] + \eta v$, eager-copy conservation (`copies = leaves - 1`), and phase-aware $P = 8$ epoch neck-then-fanout dominance.
- [MTPSurvivalInterval.lean](MLResearch/MTPSurvivalInterval.lean) (`37`) — Exact soundness and sharpness (`IsLeast`/`IsGreatest`) of Llaminar's `MTPSurvivalScoreInterval.h`, 32-bit progress overflow guard, and counterfactual subtree-pruning DP.
- Guides & experiment: [QFN MTP branching strategy](docs/qfn_mtp_branching_strategy.md) · [Tree optimization proposal](docs/qfn_mtp_tree_optimizations.md) · [qfn_mtp_tree_experiments.py](qfn_mtp_tree_experiments.py)

### Track 2 — QFN Sparse Attention, DeepInfer, ETH & Llaminar Implementation Plan (`84` public theorems)
- [QSAComplexityAndScaling.lean](MLResearch/QSAComplexityAndScaling.lean) (`16`) — Orthogonal Vectors reduction, clique-table probe bounds, exact softmax Vandermonde feature width, and 262K cold/marginal work crossings.
- [QSATiledDeepSelect.lean](MLResearch/QSATiledDeepSelect.lean) (`16`) — Exact streaming and sharded bounded top-`K` merge, `B1024` compaction work envelope, and causal query-panel key-load reuse.
- [QSACertifiedQuantizedIndex.lean](MLResearch/QSACertifiedQuantizedIndex.lean) (`21`) — Nested INT4/INT8 proxy envelopes, sign-filtered head subsets, GPU depth-14 FP32 rounding (`γ_14`), and `DefIn`/`DefOut`/`Ambig` exact top-`K` recovery.
- [QSAGeometricZonotopePruning.lean](MLResearch/QSAGeometricZonotopePruning.lean) (`12`) — Masked prefill page exclusions, directional subspace support bounds, and temporal decode zonotope drift bounds.
- [QSABlockUnionAndSoftmax.lean](MLResearch/QSABlockUnionAndSoftmax.lean) (`19`) — Order-preserving shared KV block-union folds, online rescaling partitions, and value-centered softmax omission bounds.
- Guides & experiment: [QSA, DeepInfer & ETH analysis](docs/qfn_qsa_deepinfer_and_eth_analysis.md) · [Five combined QSA optimizations](docs/qfn_qsa_optimizations.md) · [Llaminar implementation & testing plan](docs/qfn_qsa_llaminar_implementation_plan.md) · [qfn_qsa_optimization_experiments.py](qfn_qsa_optimization_experiments.py)

### Track 3 — Moonshot Sparse-Attention Advances (`69` public theorems)
- [QSAMoonshotHadamardQuant.lean](MLResearch/QSAMoonshotHadamardQuant.lean) (`20`) — Sylvester Hadamard rotation invariance, Rademacher fourth-moment crest collapse, two-basis crest minimax, and Box∩Ball water-filling optimality.
- [QSAMoonshotMinimaxTile.lean](MLResearch/QSAMoonshotMinimaxTile.lean) (`15`) — Sharp mean-zero half-cardinality residual, 3-point minimax optimal coefficient for unknown-mass tiles, and online multi-tile compensation.
- [QSAMoonshotSoftmaxBounds.lean](MLResearch/QSAMoonshotSoftmaxBounds.lean) (`22`) — Exact per-head robust omission, GQA shared value-skip law, and sharp `MAD` / Bhatia–Davis `SD` / `Diameter` bounds for multiplicative weight perturbations.
- [QSAMoonshotSphericalCap.lean](MLResearch/QSAMoonshotSphericalCap.lean) (`12`) — Exact spherical-cap & shell support, ReLU zero-zones, solid-cone ball refutation, and cluster-directory work break-even law.
- Guide & experiment: [Sparse-attention moonshot research](docs/qfn_qsa_moonshot_research.md) · [qfn_qsa_moonshot_experiments.py](qfn_qsa_moonshot_experiments.py)

### Track 4 — Exact Zero-Loss Shortcuts & Dead-Work Elimination (`136` public theorems)
- [QSAExactDeadWorkAndSchedule.lean](MLResearch/QSAExactDeadWorkAndSchedule.lean) (`51`) — Exact `v ≤ 2051` dead index-Q savings, bit-preserving CPU `M=1` pool sharding, GPU 12:1 GQA shared KV folds, 24× validation hoisting, causal dead-QK conservation, and binary32 scale/division counterexamples.
- [QSAExactIEEEUnderflowAndAbsorption.lean](MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean) (`28`) — Exact binary16 underflow/FTZ cutoffs, binary32 denominator absorption (`n = 64` 2× cushion), strict dominance over `-40`, and ROCm local-max whole-tile impossibility.
- [QSAExactQuantizedRoundingSkip.lean](MLResearch/QSAExactQuantizedRoundingSkip.lean) (`35`) — `1/4`-Lipschitz contractive sigmoid gate, joint multi-tile omission, BF16/FP16 & complete `SingleQ8` (scale + codes) rounding-cell bit-identity, and boundary-proximity counterexamples.
- [QSAExactLazyRescaleAndPrefixShare.lean](MLResearch/QSAExactLazyRescaleAndPrefixShare.lean) (`22`) — FlashAttention-4 real-exact lazy-anchor rescaling (`min(T-1, ⌊W/τ⌋)` & Max-First `0`-rescale optimality), bit-exact ROCm tie elision, ordered prefix KV sharing, real-exact Cascade merge, and key-fibre collapsing / ordered score memoization.
- Guide & experiment: [Exact zero-loss shortcuts report](docs/qfn_qsa_exact_shortcuts.md) · [qfn_qsa_exact_shortcuts_experiments.py](qfn_qsa_exact_shortcuts_experiments.py)

### Shared Infrastructure (`7` public theorems)
- [MLResearch.lean](MLResearch.lean) — root umbrella module importing all 18 submodules.
- [MLResearch/Common.lean](MLResearch/Common.lean) (`7`) — shared algebraic and inequality helpers.
- [scripts/Audit.lean](scripts/Audit.lean) — paranoid kernel, axiom, and source-hygiene verifier (`lake test` / `mlAudit`).
- [.github/workflows/lean.yml](.github/workflows/lean.yml) — GitHub Actions CI running the full build, lint, and audit gate.

---

## Reproducing the Experiments

All four self-checking suites require only Python 3.10+ (standard library only, deterministic seeds, exit `0` when all assertions pass):

```sh
python3 qfn_mtp_tree_experiments.py
python3 qfn_qsa_optimization_experiments.py
python3 qfn_qsa_moonshot_experiments.py
python3 qfn_qsa_exact_shortcuts_experiments.py
```

---

## Paranoid Verification & Building the Proofs

Every module under `MLResearch/` is verified under strict kernel and linter rules configured in [lakefile.toml](lakefile.toml) and [scripts/Audit.lean](scripts/Audit.lean):
- **Trust level 0 & warnings as errors:** `--trust=0`, `warningAsError = true`, `autoImplicit = false`, `relaxedAutoImplicit = false`, plus strict Lean/Mathlib linters.
- **No escape hatches:** `mlAudit` strips comments/strings across all `.lean` files to reject `sorry`, `sorryAx`, `admit`, `axiom`, `unsafe`, `implemented_by`, `native_decide`, `ofReduceBool`, `trustCompiler`, `opaque`, `set_option`, and `nolint`, imports `MLResearch` with `trustLevel = 0` and `loadExts = false`, confirms every module under `MLResearch/` is imported by [MLResearch.lean](MLResearch.lean), and walks every kernel constant body to require axioms $\subseteq \{\texttt{propext}, \texttt{Classical.choice}, \texttt{Quot.sound}\}$.

With [Elan](https://lean-lang.org/install/) installed, run from the repository root:

```sh
find MLResearch.lean MLResearch -name '*.lean' -exec awk '/^import Mathlib/ { print $2 }' {} + | sort -u | xargs -r lake exe cache get
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true MLResearch.lean
```

Pinned revisions: [lean-toolchain](lean-toolchain) · [lake-manifest.json](lake-manifest.json) · [GitHub Actions CI](https://github.com/dbsanfte/ml-research/actions/workflows/lean.yml)
