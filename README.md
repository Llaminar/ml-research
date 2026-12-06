# Machine Learning Research in Lean 4

Formal proofs and mathematical foundations for machine learning research, verified in Lean 4 with paranoid kernel, linter, and axiom checks.

## Repository layout

- [MLResearch.lean](MLResearch.lean) — umbrella module importing every module under `MLResearch/`.
- [MLResearch/Common.lean](MLResearch/Common.lean) — shared elementary algebraic and inequality helpers.
- [scripts/Audit.lean](scripts/Audit.lean) — paranoid verification driver (`lake test` / `mlAudit`).
- [.github/workflows/lean.yml](.github/workflows/lean.yml) — GitHub Actions CI pipeline.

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
