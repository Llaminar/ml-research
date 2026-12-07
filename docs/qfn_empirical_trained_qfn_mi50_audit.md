# Empirical Trained-QFN Activation & MI50 (`gfx906`) Hardware Audit (Tracks 4, 24, 28, 38, 40, 41 & 42)

## Overview and Experimental Setup

Several Batch 4, Batch 12, Batch 13, and Batch 15 tracks proved sound mathematical bounds on synthetic fixtures while explicitly flagging trained-model activation spectra, attention-sink distributions, logit spreads, and on-device GPU timings as unmeasured. This report records direct empirical measurements on **trained `Qwen3.8-Flash-Next` (`UD-IQ1_S` / `UD-Q4_K_XL`) activations and AMD Instinct MI50 (`gfx906`, 60 CUs, 32 GiB HBM2) hardware** against `Llaminar/llaminar` `qfn-megakernels` (`9acd0b517 -> 50a2802de` and `348614d65`).

- **Real QFN activation capture**: Post-QK-RMSNorm, post-RoPE `(Q, K, V, Gate, selected)` tensors from `Qwen3.8-Flash-Next-UD-IQ1_S` across three representative QSA layers (**L3** early, **L23** middle, **L43** late; `24` query heads / `2` KV owners = `12:1` GQA, `d = d_v = 256` with `64` RoPE + `192` NoPE) evaluated on strictly disjoint natural **Prompt A** (calibration) and **Prompt B** (held-out evaluation) at horizons `N ∈ {595, 2048, 4096}`.
- **MI50 hardware harness**: Exclusively MI50 `GPU[0]` (`gfx906`, NUMA node 0) with HIP-graph-captured `hipEventElapsedTime` timings across `N ∈ {595, 2048, 4096, 16384, 65536}` for both `TP1 (24Q/2KV 12:1)` and `TP4 (6Q/1KV 6:1)`, plus `4×MI50` (`gfx906` TP4) `rocprofv3` production decode traces (`UD-Q4_K_XL`).
- **Scope note**: Every Lean 4 theorem in Tracks 4, 24, 28, 38, 40, 41, and 42 remains mathematically sound under its stated hypotheses. The refutations below establish that **trained `Qwen3.8-Flash-Next` activations violate the empirical geometric premises** (sharp logit spreads, `0.8–0.9` attention sinks, low-rank keys with orthogonal queries and small value oscillation) required for those shortcuts to yield non-vacuous work reductions on QFN.

---

## 1. Executive Empirical Scorecard

| Track / Claim Tested | Outcome on Trained QFN | Key Measured Evidence |
|---|---|---|
| **Track 4 & 38 · Exact IEEE-754 tile skips (`>17.33`, `>21.5`, `>40.0`, `>81.33`) & rounding-cell skips (`BF16`/`FP16`/`SingleQ8`)** | **Refuted (Vacuous on QFN)** | Real QFN post-QK-RMSNorm logit spread `W` is **`16.9–24.9` median (`19.7–30.9` max)**. Across `47,232` tested tiles/layer: **`0.00%`** skipped at `>17.33`, `>21.5`, `>40.0`, `>81.33`, `BF16`, and `FP16`. Oracle single-head `SingleQ8` skips `2.6–13.9%` (`~0.0%` intersection across 6–12 shared GQA heads). |
| **Track 38 · Tropical heavy/tail split + shifted `P_4(x)` tail proxy** | **Refuted on QFN** | At `τ = 12` (`P4_max = 0.0022–0.0045 > 10⁻³`, `P4_cert = 0.012–0.020`), `65.7–84.0%` of keys are heavy per head and the 12-head union is **`97.8–100.0%`** of all keys (`U₆ = 95.1–99.9%`). At `τ = 8`, `P4_max = 0.053–0.141` while `U₁₂ = 59.6–91.5%`. |
| **Track 40 · Attention-sink Dobrushin damping & shared content query** | **Refuted on QFN** | Real QFN median `α(tok0) = 0.0099–0.0394` (`p90 = 0.069–0.244`), giving `(1 - α) ≈ 0.90–0.99` (~`1×` damping). Real sibling dispersion `g = R‖u_h - u_*‖` median **`16.2–22.8`** (exact `2.63–5.28`), `D = 5.6–8.2`: **`0.0%`** pass rate (`med err = 0.20–0.46`); even the single closest sibling pair gives `med(best_pair_err) = 0.123–0.178` (`0.0%` at `10⁻³`). |
| **Track 40 · 1-bit shared sign screen** | **Refuted on QFN** | Even with an optimistic **eval-set oracle** rank-16 PCA: **`0.00%` keys dropped** across all layers (`L3, L23, L43`), horizons (`595, 2048, 4096`), 12-head & 6-head groups, and `ε ∈ {10⁻⁴, 10⁻³, 10⁻²}` (`‖e_j‖ ≈ 15–20`). |
| **Track 41 & 42 · Guarded rank-`k` anisotropic envelope Fenwick tree** | **Refuted on QFN** | Real QFN keys are high-rank/flat (`k=16` captures `34–48%` in-dist, **`18.6–32.9%`** held-out), queries are `2.5×` more aligned with leading key PCs than isotropic (`14.1–17.5%` vs `1/1024`), and `S_V = 4.68–8.92` (`100–180×` synthetic pilot's `0.05`). Held-out `med(ρ) = 21.1–29.5` -> **`0.00%` block accept**, **`99.2–100.0%` dense replay**; in-distribution `0.000%` accept at `10⁻³` and `10⁻²`; even **oracle per-block `k=16` SVD** gives `min(L_split) = 16.27–21.01`. |
| **Track 38/QSA · Adjacent-row `BQ=2` chronological pool union** | **Narrowed / Hold** | Real QSA-2048 lists share `78.0–80.4%` (`mean \|U\| = 2,281–2,313`, `1.465 ms` TP4), but `1-row/CTA` `GMAX=12` already reaches **`1.452 ms`** with **`0` differing bits** (avoiding `BQ=2`'s `~10⁻⁴` FP16 re-tiling shift). |
| **Track 24A · Reversible GDN undo on `4×MI50` `M=8` with `"LSUP"`** | **Narrowed** | Once `"LSUP"` leaf elimination suppresses `cp1`, `cp4` snapshot (`~47 µs/step`) + `compact_accepted_prefix` (`155 µs/step`) total `~202 µs/step` (`1.0%` of `18.803 ms/step` GPU `ksum`). |
| **Track 28 · FP32 router screening baseline (`7.77 ms`)** | **Superseded** | Production ROCm already executes Q8 `v_dot4` routing by default (`moe_router_q8 = true`), superseding the pinned FP32 baseline. |
| **Track 38 · Full 12-head shared KV (`GMAX=12`, `3×4`/`3×2` `fdot2`) + flattened sparse FA2** | **Verified & Shipped (`llaminar@50a2802de`)** | **`0 / 11,796,480` differing bits** on real QFN L3/L23/L43; **`3.56–3.79×`** TP1 (`-17.01 s` @64K) and **`2.52–2.55×`** TP4 (`-5.09 s` @64K) on MI50, `0B` spills on `gfx906;gfx1100`. |

---

## 2. Detailed Empirical Refutations on Trained `Qwen3.8-Flash-Next` Activations

### 2.1 Track 4 & Track 38 — Exact IEEE-754 Underflow, Denominator Absorption & Rounding-Cell Tile Skips

The formal thresholds proved in `QSAExactIEEEUnderflowAndAbsorption.lean` (`-25 ln 2 ≈ -17.33` FP16 gradual underflow, `-31 ln 2 ≈ -21.5` FP32 absorption at `n = 64`) and `QSAExactQuantizedRoundingSkip.lean` (`BF16`/`FP16`/`SingleQ8` rounding-cell omission) require rows whose tile maxima fall far below the running maximum.

- **Measured real QFN logit spread**: Because QFN applies per-head QK-RMSNorm before scaling by `1/16`, observed post-RoPE logit spreads `W = m_max - m_min` across Layers 3, 23, and 43 at `N ∈ {595, 2048, 4096}` are only **`16.9–24.9` median (`19.7–30.9` max)**.
- **Measured tile-skip rates (`47,232` 64-token tiles/layer)**:
  - `m_old - m_tile > 17.33`: **`0.00%`** skipped.
  - `m_old - m_tile > 21.5`: **`0.00%`** skipped.
  - `m_old - m_tile > 40.0` (legacy ROCm cutoff, already repaired to overflow-safe `eff_tm = fmaxf(tm, m_old - 64.0f)` in `llaminar`): **`0.00%`** fired on real QFN (the repair remains mandatory for worst-case soundness; a latent test bug where `FP16PrefillFA2NoCutoffMinus41WitnessAndTieParity` omitted `TileFP16WithFP32Totals` was also fixed in `llaminar@50a2802de`).
  - `m_old - m_tile > 81.33`: **`0.00%`** skipped.
  - Exact `BF16` and `FP16` rounding-cell omission: **`0.00%`** skipped.
  - **Oracle `SingleQ8` rounding-cell omission** (granting exact post-QK mass and V-oscillation): only **`2.6–13.9%`** of individual single-head tiles pass; intersecting across `6` (TP4) or `12` (TP1/TP2) shared GQA heads reduces the shared skip fraction to **`~0.0%`**.
- **Conclusion**: Tile-skipping branches incur control-flow overhead for zero real-world work saved on trained QFN.

### 2.2 Track 38 — Tropical Heavy/Tail Split and Shifted `P_4(x)` Lower Proxy

The sharp heavy/tail sandwich (`GQATropicalLopsidedAndTensorCuts.lean`) and shifted degree-4 lower proxy `P_4(x)` assume a small heavy set `H_h = {j : s_{hj} ≥ m_h - τ}` with tight 12-sibling union `U₁₂ = ⋃_h H_h`.

- At **`τ = 12`**, the degree-4 proxy still has worst-case empirical error **`P4_max = 0.0022–0.0045`** (exceeding `10⁻³`) and certificate **`P4_cert = 0.012–0.020`**, while **`65.7–84.0%`** of all visible keys are already heavy per head and the 12-head union covers **`97.8–100.0%`** of all keys (`6`-head TP4 union **`95.1–99.9%`**).
- At **`τ = 8`**, `U₁₂` already covers **`59.6–91.5%`** of keys while empirical error degrades to **`P4_max = 0.053–0.141`**.
- On Layer 43 at `τ = 12`, `P_4(x)` barely improves over naive heavy-only omission (`0.00452` vs `0.00461`).
- **Conclusion**: On trained QFN, any `τ` tight enough to bound error near `10⁻³` forces `~100%` of keys into the 12-head heavy union.

### 2.3 Track 40 — Attention-Sink Dobrushin Damping, Shared Content Query, and 1-Bit Shared Sign Screen

Track 40 (`GQADobrushinSinkAndQJL.lean`) relies on (a) large per-head attention-sink masses `α ∈ [0.5, 0.9]` giving `(1 - α)` error/radius contraction, (b) tight 12-sibling query clustering `g = R‖u_h - u_*‖`, and (c) low residual norm `‖e_j‖` for 1-bit sign screening.

- **Attention-sink mass on real QFN**: Across Layers 3, 23, and 43 (all 24 heads), median token-0 sink mass is **`α(tok0) = 0.0099–0.0394`** (`p90 = 0.069–0.244`), leaving `(1 - α) ≈ 0.90–0.99` (no `2×–10×` sink damping).
- **12-sibling content sharing**: Real sibling query dispersion has median **`g = R‖u_h - u_*‖ = 16.2–22.8`** (exact centered logit diff `2.63–5.28`) with value oscillation **`D = 5.6–8.2`**. Both norm-based and exact certificates pass **`0.0%`** of head-rows, and actual empirical output error has median **`0.20–0.46`**.
- **Relaxed closest-pair control**: Even relaxing 12-head sharing to just the **single closest sibling pair** yields `med(best_pair_err) = 0.123–0.178` (`min = 0.0208`), **`0.0%` pass rate at `10⁻³`** (`20–200×` wider than `SingleQ8` half-cell `0.00079–0.00147`).
- **1-bit shared sign screen**: Even using an optimistic **eval-set oracle** rank-16 PCA to minimize residual norms, real residual magnitudes `‖e_j‖ ≈ 15–20` keep every upper bound above threshold -> **`0.00%` keys dropped** across all tested layers (`L3, L23, L43`), horizons (`595, 2048, 4096`), both 12-head and 6-head groups, and all `ε ∈ {10⁻⁴, 10⁻³, 10⁻²}`.

### 2.4 Track 41 & Track 42 — Guarded Rank-`k` Anisotropic Envelope Fenwick Tree

Track 41 (`GQAAnisotropicCoveringAndSketch.lean`) proved `222.46×` FLOP reduction and `10.52×–10.70×` CPU pilot speedups on synthetic spectra where keys have strong rank-16 decay, queries place tiny energy (`1/1024`) on broad key directions, and values stay in `[-0.025, 0.025]` (`S_V = 0.05`), while explicitly noting that *"the basis-fit cost and acceptance rate on held-out, trained QFN activations were unmeasured."*

Real trained QFN activations violate all three pilot assumptions simultaneously:

| Geometric Quantity | Track 41 Synthetic Pilot | Trained QFN (`L3 / L23 / L43`, `d = 256`) |
|---|---|---|
| Key variance captured by rank-16 PCA | `>99%` (gapped power law) | `34–48%` in-distribution (Prompt A), **`18.6–32.9%` held-out** (Prompt B) |
| Query energy on leading 16 key PCs | `~1/1024` (`0.1%`, anti-aligned) | **`14.1–17.5%`** (**`2.5×` more aligned** than isotropic `16/256 = 6.25%`) |
| Value coordinate oscillation `S_V` | `0.05` (`[-0.025, 0.025]`) | **`4.68–8.92`** (**`100–180×` larger**) |
| Guarded logit radius `ρ_B(u)` | `≪ 1` | **`med(ρ) = 21.1–29.5`** (`min = 18.40–20.36` in-dist) |
| Block / Row acceptance rate (`ε = 10⁻³`) | `100%` (`0` replays) | **`0.00%` block accept**, **`0.8%` row accept** (`1/128` = `end=1` singleton only -> **`99.2–100.0%` dense replay**) |

- **In-distribution control (`Prompt A -> Prompt A`)**: `min(ρ) = 18.40–20.36`, **`0.000%` acceptance** at both `ε = 10⁻³` and `ε = 10⁻²` across `k ∈ {8, 16, 32}` (both Full-256 and NoPE-192 splits).
- **Oracle per-block `k=16` SVD control** (fitting an optimal rank-16 basis individually to every block): still yields **`min(L_split) = 16.27–21.01`, `med = 24.46–28.73`** (`cosh(16) > 4×10⁶`), proving the failure is intrinsic to high-rank 256-dim QK-RMSNormed attention rather than calibration drift.

### 2.5 Additional Narrowed Operational Findings on `4×MI50`

- **Track 38/QSA `BQ=2` chronological pool union**: Real QFN QSA-2048 lists share `78.0–80.4%` across adjacent rows (`mean |U| = 2,281–2,313`, `1.77–1.80×` KV read cut; `BQ=4`: `3.22–3.28×`; `BQ=8`: `5.99–6.08×`). On MI50 TP4, a `BQ=2` prototype reached `1.465 ms` (1-pair/CTA) with `meanAbs = 6.7e-7..1.56e-6`, `maxAbs = 5.1e-5..1.24e-4` (`99.4%` differing FP32 elements due to 64-token FP16 local-max tile-boundary shifts). However, a `1-row/CTA` `GMAX=12` (`3×2`) kernel already reached **`1.452 ms` with `0` differing bits**, matching `BQ=2` latency without re-tiling drift.
- **Track 24A reversible GDN undo with `"LSUP"`**: On live `4×MI50` `UD-Q4_K_XL` `fixed7 (M=8)` `rocprofv3` traces (`llaminar@348614d65`, `18.803 ms/step` total GPU `ksum`), `"LSUP"` leaf-store elimination already suppresses `cp1`, leaving `cp4` snapshot write (`~47 µs/step`) + `rocm_gdn_dense_compact_accepted_prefix` (`155 µs/step`) at `~202 µs/step` (`1.0%` of step time).
- **Track 28 FP32 router screening**: Production ROCm already defaults to Q8 `v_dot4` routing (`moe_router_q8 = true`), superseding the pinned `7.77 ms` FP32 baseline.

---

## 3. Verified Bit-Exact Hardware Win & Next Bottleneck (`llaminar@50a2802de`)

While the approximate and tile-skipping mechanisms in Tracks 4, 38, 40, and 41 were refuted on trained QFN, **Track 38's exact 12-head shared KV principle** exposed a major bottleneck in `ROCmQwenSparseFP16Attention.cuh`: on ranked sparse rows (`v ≥ 2052`), production capped head-sharing at `GMAX = 6` (loading every KV tile `2×` at `12:1` GQA) and executed scalar `1×6` `fdot2` (`1.14–1.63 TFLOP/s`), making sparse QSA `2.5–2.7×` slower than dense FA2 at `N = 4096`.

Upgrading to full `GMAX = 12` (`3×4`/`3×2` vectorized `fdot2`) + heavy-first flattened sparse FA2 (`llaminar@50a2802de`) delivered **bit-exact** MI50 speedups (`0 / 11,796,480` differing bits on real QFN L3/L23/L43, `0B` spills and `0B` private memory on `gfx906;gfx1100`, `0.0%` dense `v ≤ 2051` regression):

| MI50 `GPU[0]` 12-Layer QSA Sparse Prefill | Before (`9acd0b517`) | After (`50a2802de`, `0` diff bits) | Speedup / Savings |
|---|---:|---:|---:|
| **TP1 (`24Q/2KV`) late `M=512` @ 4K / 16K / 64K** | `189.3 / 189.4 / 189.8 ms` | **`50.0 / 51.9 / 53.4 ms`** | **`3.79× / 3.65× / 3.56×`** (`516 GB/s`, now `1.56×` faster than Dense @4K) |
| **TP4 (`6Q/1KV`) late `M=512` @ 4K / 16K / 64K** | `67.4 / 67.9 / 68.0 ms` | **`26.5 / 26.8 / 27.0 ms`** | **`2.55× / 2.53× / 2.52×`** (`487 GB/s`, beats Dense @4K) |
| **TP1 64K cold prefill (all chunks, 12L)** | `23.64 s` | **`6.63 s`** | **`3.57×`** (`-17.01 s`) |
| **TP4 64K cold prefill (all chunks, 12L)** | `8.46 s` | **`3.37 s`** | **`2.51×`** (`-5.09 s`) |

With sparse main attention now at `26.8 ms` (TP4) / `51.9 ms` (TP1) per 512-token chunk, **`scorePools` in the QSA indexer (`75.8 ms` 12L @16K; `198.6 ms` 12L @64K) is now `3×–7×` slower than sparse attention**, making exact multi-row tiled `scorePools` + Track 47's exact quartet box-pruning hierarchy (`I - L > 2A`) the highest-leverage next target to test empirically on trained QFN `pooled_keys`.
