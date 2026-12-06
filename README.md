# Machine Learning Research in Lean 4

Formal proofs, systems analysis, and mathematical foundations for machine learning inference and training, verified in Lean 4 with paranoid kernel, linter, and axiom checks.

## Research tracks

### Track 1 — QFN MTP prefix-tree and GDN epoch optimizations

Four Lean modules model multi-token prediction for **Qwen3.8-Flash-Next** (QFN, `qwen4exp`). The production baseline verifies a linear chain on ROCm/HIP, CUDA and CPU. The prefix-tree proposal asks which additional predictions earn their cost once verifier tile sizes, expert reuse and GDN checkpoint writes are included. The reference implementation is revision `b175b9e5d2b7643b18d6664db358e2bd9be90da0` of Llaminar’s `qfn-megakernels` branch. [Pinned Llaminar source](https://github.com/llaminar/llaminar/tree/b175b9e5d2b7643b18d6664db358e2bd9be90da0)

- **Existing ROCm, CUDA, and CPU MTP architecture.** Production QFN (48 main layers: 36 GDN + 12 QSA, 4 HC streams, 10-of-512 routed MoE + shared expert, layer-1 PLE, and `blk.48` Dense0 shared sidecar) verifies a width-1 linear chain (`d ≤ 15`, `M = d + 1 ≤ 16`) with exact backend divergence across ROCm `HostScheduledCapturedTransactions` (`ExactRows`, wave64 dot4 `r ∈ {2,4,8}`, MI50 `M4`/`M6` FFN, GFX9 `slc`-only `aux=2`), CUDA `NativeConditionalGraph` (`BoundedBuckets {2,4,8,16}`, `kRowChunk = 4` grouped verifier headers), and CPU compact rows (`r ∈ {2,4}`, production `P = 8` fixed-epoch backward-query GDN, plus the standalone `gdn_leaf_elimination` tree harness). [QFN MTP branching strategy](docs/qfn_mtp_branching_strategy.md)
- **Prefix-tree topology, golden-ratio crossover, collision ceilings, and compounding draft regret.** Modular expected accepted length $\mathbb{E}[L(T)] = \sum_{u \in T} m(u)$, exact top-$B$ ancestor-first optimality (`topB_isGreatest`) and lightest-leaf vs. heaviest-child swap certificate (`swap_iff_suboptimal`), the exact golden-ratio chain-vs-fork cutoff $p > (\sqrt{5}-1)/2$ (`golden_cut`) and $B$-step chain criterion $1 - p \le p^B$ (`iid_chain_cut`), Rényi-2 collision-mass ceilings (`collision_level_cap`, `collision_budget_cap`), $2\sum_{d=1}^H \mathrm{TV}(P_d, Q_d)$ draft-ranking regret with depth-compounding TV weights (`regret_depth_compounds`), and joint price+draft conservative rate margins (`weighted_event_discrepancy`). [MTPPrefixTree.lean](MLResearch/MTPPrefixTree.lean) · [Tree optimization proposal](docs/qfn_mtp_tree_optimizations.md)
- **Tile-quantized plateau packing, 10-of-512 MoE expert-union costs, and exact QFN hardware certificates.** Exact panel-pass count $\lceil M/r\rceil$, zero-extra-pass slack, `bucket16` (`{2,4,8,16}`) simultaneous stable slack, two-regime marginal throughput and plateau lookahead (`flat_lookahead_iff`, `four_row_lookahead`), exact MoE expert-union identity $|S_{\text{end}}| + \sum c_i = Mk$ and panel-visit work $\sum_e \lceil n_e/r_e\rceil W_e$, plus exact rational certificates on checked-in QFN measurements: MI50 TP4 (`B = 2` unique optimum under fair binary continuations, `8/7` tree/chain ratio, `C_2 / 7` headroom), RTX 3090 SM86 TP2 (`80/51` ratio and `1575106/85 µs` break-even margin at `M = 8`, `UD-IQ1_S` 85% roofline optimality at `M = 8`), `gfx1100` (`t_8 / t_6 < 25/22`), and phase-6/7 epoch rate thresholds (`t > 27 f`). [MTPTileAndThroughput.lean](MLResearch/MTPTileAndThroughput.lean)
- **GDN recurrent-state tree economy and phase-aware `P = 8` fixed-epoch alignment.** Exact leaf elimination (`persistentWrites = nodes - leaves`), algebraic GDN leaf readout identity $S'^\top q = S^\top[\lambda(q - \eta k)] + \eta v$ over any commutative ring (`leaf_readout_eq_dense`), exact eager-copy conservation (`copies = leaves - 1`), operational period-$P$ phase-aware checkpoint flush count $\sum_{k \ge 1} w_{kP - \phi}$ (`epochCount_eq_levels`), zero-flush horizon $H < P - \phi$ (`no_flush_iff`), single-crossing neck-then-fanout dominance (`neck_fanout_dominates`) with explicit 7-node witnesses flipping `(0,0)`, `(1,3)`, and `(3,1)` across phases `0, 6, 7`, and predictor-sidecar sequential hop compression (`span = height`). [MTPGdnEpochTree.lean](MLResearch/MTPGdnEpochTree.lean)
- **Exact soundness and sharpness of `MTPSurvivalScoreInterval.h` and counterfactual subtree pruning.** Constructive realizability (`counts_iff_realizable`), exact `IsLeast` and `IsGreatest` proofs with attaining witnesses for `llaminar`'s production survival-interval formulas across all `k < d`, `k = d`, and `k > d`, `ScoreClass` soundness (`Incumbent` / `Dominated` / `Supported` / `Unresolved`), 32-bit progress overflow guard (`16R < 2^36`), and counterfactual subtree-pruning DP correctness (`pruneDP_correct`) recovering `acceptedInterval` on chains. [MTPSurvivalInterval.lean](MLResearch/MTPSurvivalInterval.lean)

The MTP experiment checks the tree and epoch identities and reproduces the rational throughput tables. [qfn_mtp_tree_experiments.py](qfn_mtp_tree_experiments.py)

### Track 2 — QFN sparse attention, DeepInfer, ETH and the Llaminar implementation plan

The ETH analysis traces which attention lower bounds depend on the Exponential Time Hypothesis and which require an independent Orthogonal Vectors hypothesis. It then counts the work in QFN’s two sparse-attention stages. At 262,144 tokens, cold prefill scores 8,589,343,744 query–pool pairs per layer and indexer replica, then visits 535,164,928 selected query–token pairs per main head. [QSA, DeepInfer and ETH analysis](docs/qfn_qsa_deepinfer_and_eth_analysis.md)

Five QSA modules contain **84 public accuracy and effectiveness theorems**. The optimization guide maps each theorem to the claim it supports. [QSA optimizations and master traceability table](docs/qfn_qsa_optimizations.md#master-optimization-to-lean-proof-traceability-table)

The implementation plan maps those proofs to Llaminar kernels, learned-operand measurements, bit-parity tests and per-backend release gates. [QSA + DeepInfer implementation and testing plan](docs/qfn_qsa_llaminar_implementation_plan.md)

- **Complexity and scaling** covers the Orthogonal Vectors reduction, clique-table probe counts, exact softmax feature width, and cold and marginal work. [QSAComplexityAndScaling.lean](MLResearch/QSAComplexityAndScaling.lean)
- **Tiled DeepSelect** proves that streaming and sharded merges recover the global top-K and counts key reads, merge traffic and compaction work. [QSATiledDeepSelect.lean](MLResearch/QSATiledDeepSelect.lean)
- **Certified quantized screening** bounds native score error and identifies definite winners and losers before exact refinement of ambiguous keys. [QSACertifiedQuantizedIndex.lean](MLResearch/QSACertifiedQuantizedIndex.lean)
- **Geometric pruning** proves per-row page exclusions and bounds score changes between queries using the zonotopes generated by their four heads. [QSAGeometricZonotopePruning.lean](MLResearch/QSAGeometricZonotopePruning.lean)
- **Selected KV reuse and softmax** preserves each row’s evaluation order when loading shared blocks, counts saved loads and bounds the output error from omitted tiles. [QSABlockUnionAndSoftmax.lean](MLResearch/QSABlockUnionAndSoftmax.lean)

The QSA experiment checks exact top-512 IDs on synthetic histories, models screening traffic, and tests shared KV loads and softmax omission. [qfn_qsa_optimization_experiments.py](qfn_qsa_optimization_experiments.py)

### Track 3 — Moonshot extension for sparse attention

Four Lean modules contribute **69 public theorems**. Two results tighten exact top-512 acquisition. Two certify the output error from substituting tile summaries, omitting values per head, or approximating exponential weights. The report maps every theorem to its claim and records the conjectures that failed. [Sparse-attention moonshot research](docs/qfn_qsa_moonshot_research.md) · [Master proof table](docs/qfn_qsa_moonshot_research.md#master-moonshot-to-lean-proof-traceability-table)

- **Hadamard quantization** preserves the four-head ReLU score and bounds each midpoint residual by intersecting a coordinate box with an energy ball. [QSAMoonshotHadamardQuant.lean](MLResearch/QSAMoonshotHadamardQuant.lean)
- **Minimax tile substitution** gives an optimal summary-only estimate for unknown softmax mass. Three candidate masses suffice for a QFN quartet. [QSAMoonshotMinimaxTile.lean](MLResearch/QSAMoonshotMinimaxTile.lean)
- **Softmax bounds** give an exact per-head omission test, count shared GQA value loads and identify the sharp MAD, SD and diameter constants for multiplicative weight errors. [QSAMoonshotSoftmaxBounds.lean](MLResearch/QSAMoonshotSoftmaxBounds.lean)
- **Spherical-cap shells** give the largest directional score allowed by a cluster's angle and radial limits, and an exact condition for a directory to save work. [QSAMoonshotSphericalCap.lean](MLResearch/QSAMoonshotSphericalCap.lean)

On the synthetic crest-10 bank, rotated INT4 excluded 48,001 of 65,536 keys and rotated INT8 excluded 64,805. Both recovered every ordered top-512 ID. [Moonshot experiment](qfn_qsa_moonshot_experiments.py)

### Track 4 — Exact zero-loss attention shortcuts and dead-work elimination

Four Lean modules contribute **136 public theorems**. The report specifies which shortcuts preserve every observed bit and which preserve the real softmax. It maps each claim to the pinned Llaminar code and records the arithmetic witnesses and synthetic work counts. [Batch 4 research report](docs/qfn_qsa_exact_shortcuts.md) · [Theorem traceability matrix](docs/qfn_qsa_exact_shortcuts.md#6-lean-4-theorem-traceability-matrix)

| Lean module | Theorems | Result |
|---|---:|---|
| [QSAExactDeadWorkAndSchedule.lean](MLResearch/QSAExactDeadWorkAndSchedule.lean) | 51 | Eliminates unused index queries, preserves pool-sharded top-K and per-head folds, and counts shared KV loads and causal work. |
| [QSAExactIEEEUnderflowAndAbsorption.lean](MLResearch/QSAExactIEEEUnderflowAndAbsorption.lean) | 28 | Certifies running-anchor FP16 zeros and FP32 mass absorption. A tile-local winner witnesses the failure of the ROCm gap cutoff. |
| [QSAExactQuantizedRoundingSkip.lean](MLResearch/QSAExactQuantizedRoundingSkip.lean) | 35 | Bounds joint omission after a sigmoid gate and certifies every BF16/FP16 word or the complete SingleQ8 scale-and-code payload. |
| [QSAExactLazyRescaleAndPrefixShare.lean](MLResearch/QSAExactLazyRescaleAndPrefixShare.lean) | 22 | Proves real-exact lazy rescaling, Cascade and key-fibre collapse, and preserves ordered prefix and memoized score folds word for word. |

The experiment compares full and skipped payloads, replays shared loads in the original order and checks the counterexamples. It found zero differing bits in 2,119,552 output-payload bit comparisons. [Exact-shortcuts experiment](qfn_qsa_exact_shortcuts_experiments.py)

## Shared project files

- [MLResearch.lean](MLResearch.lean) — umbrella module importing every module under `MLResearch/`.
- [MLResearch/Common.lean](MLResearch/Common.lean) — shared elementary algebraic and inequality helpers.
- Research guides in `docs/` cover [MTP branching](docs/qfn_mtp_branching_strategy.md), [prefix trees](docs/qfn_mtp_tree_optimizations.md), [QSA complexity](docs/qfn_qsa_deepinfer_and_eth_analysis.md), [QSA optimizations](docs/qfn_qsa_optimizations.md), [moonshots](docs/qfn_qsa_moonshot_research.md), [exact zero-loss shortcuts](docs/qfn_qsa_exact_shortcuts.md) and the [Llaminar implementation plan](docs/qfn_qsa_llaminar_implementation_plan.md).
- [scripts/Audit.lean](scripts/Audit.lean) — paranoid verification driver (`lake test` / `mlAudit`).
- [.github/workflows/lean.yml](.github/workflows/lean.yml) — GitHub Actions CI pipeline.

## Run the experiments

All four scripts run from the repository root with Python 3.10 or newer and use only the standard library.

```sh
python3 qfn_mtp_tree_experiments.py
python3 qfn_qsa_optimization_experiments.py
python3 qfn_qsa_moonshot_experiments.py
python3 qfn_qsa_exact_shortcuts_experiments.py
```

## Verification standards

Every module under `MLResearch/` is compiled and checked under the same strict paranoid standards:

- **Kernel trust level 0 and warnings as errors.** `MLResearch` builds with `--trust=0`, `warningAsError = true`, `autoImplicit = false`, `relaxedAutoImplicit = false`, and strict Lean/Mathlib style and soundness linters configured in [lakefile.toml](lakefile.toml).
- **Batteries environment linters.** `lake lint` runs `batteries/runLinter` over `MLResearch`.
- **Paranoid axiom, kernel, and source-hygiene audit.** `lake test` runs `mlAudit` ([scripts/Audit.lean](scripts/Audit.lean)), which:
  1. Scans `MLResearch.lean` and every `.lean` file under `MLResearch/` (after stripping comments and string literals) to forbid `sorry`, `sorryAx`, `admit`, `axiom`, `unsafe`, `implemented_by`, `native_decide`, `ofReduceBool`, `trustCompiler`, `opaque`, `set_option`, and `nolint`.
  2. Imports `MLResearch` at `trustLevel = 0` with `loadExts = false`.
  3. Verifies every `.lean` module under `MLResearch/` is imported by [MLResearch.lean](MLResearch.lean).
  4. Walks kernel constant bodies directly for every declaration in `MLResearch` and `MLResearch.*`, forbidding custom `axiom`, `opaque`, and `unsafe` declarations and requiring all transitive axioms to lie in `{propext, Classical.choice, Quot.sound}`.

## Build the Lean proofs

With Elan installed, run the following from the repository root. The first command downloads prebuilt Mathlib imports. The remaining commands build every module in `MLResearch/` with warnings as errors, run the linters and axiom audit, and re-verify the umbrella module at kernel trust level 0. [Elan installation](https://lean-lang.org/install/)

```sh
find MLResearch.lean MLResearch -name '*.lean' -exec awk '/^import Mathlib/ { print $2 }' {} + | sort -u | xargs -r lake exe cache get
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true MLResearch.lean
```

The repository pins Lean and Mathlib. GitHub Actions runs the same build and audit on pushes and pull requests. [Lean toolchain](lean-toolchain) · [Dependency revisions](lake-manifest.json) · [CI runs](https://github.com/dbsanfte/ml-research/actions/workflows/lean.yml)
