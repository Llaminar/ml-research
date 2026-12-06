# Machine Learning Research in Lean 4

Formal proofs, systems analysis, and mathematical foundations for machine learning inference and training, verified in Lean 4 with paranoid kernel, linter, and axiom checks.

## Research tracks

### QFN multi-token prediction (MTP) megakernels and prefix-tree optimization

Analyzing **Qwen3.8-Flash-Next (QFN, `qwen4exp`)** in [`llaminar/llaminar`](https://github.com/llaminar/llaminar) (`qfn-megakernels` branch, commit `b175b9e5d2b7643b8d6664db358e2bd9be90da0`), we document the existing production MTP branching strategy across **ROCm/HIP, CUDA, and CPU** and prove six interconnected tree-optimization theorems across **5 modules (1,118 declarations verified at `trustLevel = 0`)**:

- **Existing ROCm, CUDA, and CPU MTP architecture.** Production QFN (48 main layers: 36 GDN + 12 QSA, 4 HC streams, 10-of-512 routed MoE + shared expert, layer-1 PLE, and `blk.48` Dense0 shared sidecar) verifies a width-1 linear chain (`d ≤ 15`, `M = d + 1 ≤ 16`) with exact backend divergence across ROCm `HostScheduledCapturedTransactions` (`ExactRows`, wave64 dot4 `r ∈ {2,4,8}`, MI50 `M4`/`M6` FFN, GFX9 `slc`-only `aux=2`), CUDA `NativeConditionalGraph` (`BoundedBuckets {2,4,8,16}`, `kRowChunk = 4` grouped verifier headers), and CPU compact rows (`r ∈ {2,4}`, production `P = 8` fixed-epoch backward-query GDN, plus the standalone `gdn_leaf_elimination` tree harness). [QFN MTP branching strategy](docs/qfn_mtp_branching_strategy.md)
- **Prefix-tree topology, golden-ratio crossover, collision ceilings, and compounding draft regret.** Modular expected accepted length $\mathbb{E}[L(T)] = \sum_{u \in T} m(u)$, exact top-$B$ ancestor-first optimality (`topB_isGreatest`) and lightest-leaf vs. heaviest-child swap certificate (`swap_iff_suboptimal`), the exact golden-ratio chain-vs-fork cutoff $p > (\sqrt{5}-1)/2$ (`golden_cut`) and $B$-step chain criterion $1 - p \le p^B$ (`iid_chain_cut`), Rényi-2 collision-mass ceilings (`collision_level_cap`, `collision_budget_cap`), $2\sum_{d=1}^H \mathrm{TV}(P_d, Q_d)$ draft-ranking regret with depth-compounding TV weights (`regret_depth_compounds`), and joint price+draft conservative rate margins (`weighted_event_discrepancy`). [MTPPrefixTree.lean](MLResearch/MTPPrefixTree.lean) · [Tree optimization proposal](docs/qfn_mtp_tree_optimizations.md)
- **Tile-quantized plateau packing, 10-of-512 MoE expert-union costs, and exact QFN hardware certificates.** Exact panel-pass count $\lceil M/r\rceil$, zero-extra-pass slack, `bucket16` (`{2,4,8,16}`) simultaneous stable slack, two-regime marginal throughput and plateau lookahead (`flat_lookahead_iff`, `four_row_lookahead`), exact MoE expert-union identity $|S_{\text{end}}| + \sum c_i = Mk$ and panel-visit work $\sum_e \lceil n_e/r_e\rceil W_e$, plus exact rational certificates on checked-in QFN measurements: MI50 TP4 (`B = 2` unique optimum under fair binary continuations, `8/7` tree/chain ratio, `C_2 / 7` headroom), RTX 3090 SM86 TP2 (`80/51` ratio and `1575106/85 µs` break-even margin at `M = 8`, `UD-IQ1_S` 85% roofline optimality at `M = 8`), `gfx1100` (`t_8 / t_6 < 25/22`), and phase-6/7 epoch rate thresholds (`t > 27 f`). [MTPTileAndThroughput.lean](MLResearch/MTPTileAndThroughput.lean)
- **GDN recurrent-state tree economy and phase-aware `P = 8` fixed-epoch alignment.** Exact leaf elimination (`persistentWrites = nodes - leaves`), algebraic GDN leaf readout identity $S'^\top q = S^\top[\lambda(q - \eta k)] + \eta v$ over any commutative ring (`leaf_readout_eq_dense`), exact eager-copy conservation (`copies = leaves - 1`), operational period-$P$ phase-aware checkpoint flush count $\sum_{k \ge 1} w_{kP - \phi}$ (`epochCount_eq_levels`), zero-flush horizon $H < P - \phi$ (`no_flush_iff`), single-crossing neck-then-fanout dominance (`neck_fanout_dominates`) with explicit 7-node witnesses flipping `(0,0)`, `(1,3)`, and `(3,1)` across phases `0, 6, 7`, and predictor-sidecar sequential hop compression (`span = height`). [MTPGdnEpochTree.lean](MLResearch/MTPGdnEpochTree.lean)
- **Exact soundness and sharpness of `MTPSurvivalScoreInterval.h` and counterfactual subtree pruning.** Constructive realizability (`counts_iff_realizable`), exact `IsLeast` and `IsGreatest` proofs with attaining witnesses for `llaminar`'s production survival-interval formulas across all `k < d`, `k = d`, and `k > d`, `ScoreClass` soundness (`Incumbent` / `Dominated` / `Supported` / `Unresolved`), 32-bit progress overflow guard (`16R < 2^36`), and counterfactual subtree-pruning DP correctness (`pruneDP_correct`) recovering `acceptedInterval` on chains. [MTPSurvivalInterval.lean](MLResearch/MTPSurvivalInterval.lean)

## Repository layout

- [MLResearch.lean](MLResearch.lean) — umbrella module importing every module under `MLResearch/`.
- [MLResearch/Common.lean](MLResearch/Common.lean) — shared elementary algebraic and inequality helpers.
- [MLResearch/MTPPrefixTree.lean](MLResearch/MTPPrefixTree.lean) — prefix-tree topology, optimality, collision ceilings, and draft regret.
- [MLResearch/MTPTileAndThroughput.lean](MLResearch/MTPTileAndThroughput.lean) — tile-quantized packing, MoE expert-union bounds, and exact QFN rational certificates.
- [MLResearch/MTPGdnEpochTree.lean](MLResearch/MTPGdnEpochTree.lean) — GDN leaf elimination, eager-copy conservation, phase-aware `P=8` epoch flushes, and predictor span.
- [MLResearch/MTPSurvivalInterval.lean](MLResearch/MTPSurvivalInterval.lean) — exact production survival-interval soundness/sharpness and counterfactual subtree pruning DP.
- [docs/qfn_mtp_branching_strategy.md](docs/qfn_mtp_branching_strategy.md) — source-cited documentation of existing ROCm, CUDA, and CPU QFN MTP branching in `llaminar`.
- [docs/qfn_mtp_tree_optimizations.md](docs/qfn_mtp_tree_optimizations.md) — QFN MTP tree-optimization proposals and engineering analysis.
- [qfn_mtp_tree_experiments.py](qfn_mtp_tree_experiments.py) — Python 3.10+ stdlib-only self-checking verification and exact rational throughput tables.
- [scripts/Audit.lean](scripts/Audit.lean) — paranoid verification driver (`lake test` / `mlAudit`).
- [.github/workflows/lean.yml](.github/workflows/lean.yml) — GitHub Actions CI pipeline.

## Run the experiments

From the repository root, run the self-checks with Python 3.10 or newer (standard library only):

```sh
python3 qfn_mtp_tree_experiments.py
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
