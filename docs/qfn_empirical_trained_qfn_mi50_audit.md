# Empirical Trained-QFN Activation & GPU Hardware Audit (Wins, Refutations, Root Causes & Activation Profile)

## Overview and Experimental Setup

Several Batch 4, Batch 6, Batch 12–18 tracks proved sound mathematical bounds (`trustLevel = 0`) on synthetic or recalibrated fixtures while explicitly flagging trained-model activation spectra, attention-sink distributions, logit spreads, cross-row ambiguity unions, and on-device GPU timings as unmeasured. This report records **both empirical wins and empirical refutations** measured directly on **trained `Qwen3.8-Flash-Next` (`UD-IQ1_S`, `UD-IQ1_M`, `UD-IQ4_XS`, `UD-Q4_K_XL`) activations and real AMD Instinct MI50 (`gfx906`, 60 CUs, 32 GiB HBM2) and NVIDIA RTX 3090 (`sm_86`, 82 SMs, 24 GiB GDDR6X) hardware** against `Llaminar/llaminar` `qfn-megakernels` (`9acd0b517..62d1bc9f8`), together with a **machine-readable real-QFN activation characterization dataset** ([`data/qfn_empirical_activation_profile.json`](../data/qfn_empirical_activation_profile.json), extractor [`scripts/extract_qfn_activation_profile.py`](../scripts/extract_qfn_activation_profile.py)) so future `ml-research` tracks can validate hypotheses against real trained QFN distributions before formalizing proofs.

- **Real QFN activation capture**:
  - **PR #1 (`N ∈ {595, 2048, 4096}`)**: Post-QK-RMSNorm, post-RoPE `(Q, K, V, Gate, selected)` tensors from `Qwen3.8-Flash-Next-UD-IQ1_S` across **L3** (early), **L23** (middle), **L43** (late; `24` Q / `2` KV = `12:1` GQA, `d = d_v = 256` with `64` RoPE + `192` NoPE) on strictly disjoint **Prompt A** (calibration) and **Prompt B** (held-out evaluation).
  - **PR #2 (`N = 4,652`, `17,704` real + `64K` exact `freq_base = 10^7` RoPE)**: Full `pooled_keys`, `prepared_query`, `selected`, and main `(Q, K, V)` tensors dumped via `llaminar2` `StageDumper` from `Qwen3.8-Flash-Next-UD-Q4_K_XL` across `L3, L23, L43` on `17,704` disjoint real code + technical-prose tokens (cross-checked at **`512/512` exact selected-ID match** against `llaminar2`).
- **Hardware harnesses**:
  - AMD MI50 `GPU[0]` (`gfx906`, NUMA node 0) HIP-graph-captured `hipEventElapsedTime` microbenchmarks (`N ∈ {595, 2048, 4096, 16384, 65536}`, `TP1` / `TP2` / `TP4`) plus `4×MI50` (`gfx906` TP4) quiet Release E2E & `rocprofv3` traces (`UD-Q4_K_XL`, `UD-IQ4_XS`).
  - NVIDIA `2×RTX 3090` (`sm_86` TP2) quiet Release E2E benchmarks (`UD-IQ1_S`, `UD-IQ1_M`).
- **Scope note**: Every Lean 4 theorem audited below remains mathematically sound under its stated hypotheses. The refutations establish where **trained `Qwen3.8-Flash-Next` activations or GPU bottlenecks violate the empirical premises** required for a theorem to yield net speedups; the verified wins and positive structural signals establish what **actually delivers strict bit-exact (`0` differing bits) speedups on real hardware**.

---

## 1. Executive Empirical Scorecard (Wins & Refutations)

| Track / Claim Tested | Outcome on Trained QFN / Hardware | Key Measured Evidence |
|---|---|---|
| **Track 38 · Full 12-head shared KV (`GMAX=12`, `3×4`/`3×2` `fdot2`) + flattened sparse FA2** | **Verified & Shipped (`llaminar@50a2802de`)** | **`0 / 11,796,480` diff bits** on real QFN L3/L23/L43; **`3.56–3.79×`** TP1 (`-17.01 s` @64K) and **`2.52–2.55×`** TP4 (`-5.09 s` @64K) on MI50, `0B` spills on `gfx906;gfx1100`. |
| **MI50 QSA Systems Baseline (`scorePoolsTiled32`, `FA2Sparse1Row`, `ProvenNoRanking`, `Tiles33G12`)** | **Verified & Shipped (`211212dda..fc25a11b3`)** | **`0` diff bits**: `64K` indexer **`9.24×`** (`209.31 -> 22.64 ms`, `scorePools` **`13.06×`**); `FA2Sparse1Row` **`1.38–1.50×`** TP4 (total 12L QSA @64K **`236.82 -> 42.59 ms` = `5.56×`**, **`6.5×`** vs pre-`50a2802de`); `ProvenNoRanking` **`-170 µs/step`** on `M=8`; `Tiles33G12` **`1.30–1.42×`** TP1 / **`1.22–1.38×`** TP2 verifier. |
| **Track 31B · Full Layer-47 continuation lightcone + Layer-1 PLE dedup + UAF fix** | **Verified & Shipped (ROCm + CUDA)** | **`0` diff bits**: ROCm `4×MI50` (`9acd0b517`, `863a10b4f`) **`UD-IQ4_XS` `PF595` clears 85% gate** (`248.84 -> 241.00 ms` / `2,468.9 tok/s <= 242.2 ms`), `UD-Q4_K_XL` `236.69 -> 228.04 ms` (`2,609.2 tok/s`); CUDA `2×RTX 3090` (`a0d44fd40`) **`-5.67 ms`** (`UD-IQ1_S`, `183.39 ms` / `3,244.4 tok/s`) & **`-6.50 ms`** (`UD-IQ1_M`, `219.86 ms` / `2,706.3 tok/s`); `MoEIntermediateShardPipeline` UAF fixed (`655c3d902`). |
| **GDN Zero-`S_hist` / In-LDS WY Fusion + Quad-DPP WYState** | **Verified & Shipped (`9acd0b517`, `863a10b4f`)** | **`0` diff bits** (`64/64` exact on `4×MI50`), zero spills on `gfx906;gfx1100`, key contributor to the `-8.65 ms` `UD-Q4_K_XL` / `-7.84 ms` `UD-IQ4_XS` `PF595` prefill gain. |
| **Tracks 34, 35 & 36 · Bit-exact CUDA codebook decode (`Q6_K` IMAD+PRMT, `IQ4`/`MXFP4` sign-gated `prmt.b32`, `4 KiB` `IQ1` LUT + 2-op signs)** | **Verified & Shipped on CUDA (`llaminar@a10e82b7e`)** | **`0` diff bits** (`64/64` exact, `ord==f7==f15==dyn`, `0B` spills across 65 CUDA TUs on `2×RTX 3090`): `UD-IQ1_S PF595` **`-1.01 ms`** (`188.11 ms` / `3,163.0 tok/s`), `M1` `8.26 -> 8.23 ms` (`121.44 tok/s`), `f7` `21.76 -> 21.68 ms/tx` (`184.52 tok/s`); `UD-IQ1_M PF595` **`-0.43 ms`** (`225.93 ms`), `M1` `8.62 -> 8.58 ms` (`116.61 tok/s`). |
| **Phase 2A (Tracks 50 & 53) + Track 56 · Per-pool INT8 (`sdot4`/`__dp4a`) exact screening & L1D/L2 schedule split** | **Verified & Shipped on BOTH CUDA (`3cea803b4`) & ROCm (`62d1bc9f8`)** | **`0` diff bits (`memcmp == 0`), `0B` spills**: **RTX 3090 (`sm_86`, 128 KB L1D)** Track 56 active-row sparse `b=32` beats `1.82×` model → **`1.96×` @ `64K M=512`** (`2,037.0 → 1,041.4 µs`, `M=1/8/16 = 1.93×/2.30×/1.80×`; total 1L TP2 QSA w/ `Sparse1RowTC` = **`1,771.5 µs`**). **MI50 (`gfx906`, 16 KB L1D)** confirms dense `b=32` obstruction (`0.44×`) AND discovers an **L1D/L2 cache-regime split**: 3-pass active-row sparse `b=32` thrashes 16 KB L1D (`0.93×`), while 1-pass fused `16×64 BF16` swizzled + `16-lane DPP` rowwise (`96%` L2-hot `pooled_keys`) hits **`1,000.69 µs` (`964 µs` raw = `1.84× / 1.91×` @ `64K M=512`, `16K 1.27×`, `32K 1.56×`, `49/49` tests PASS)**! |
| **Track 57 · `V`-mean centering for lossy `INT8`/`INT4` `V` KV** | **Excluded from Default Bit-Exact FP16 KV (Policy Verdict)** | Per Track 57's own `fp32_cancellation` proof, even unquantized `(v - μ) + μ` breaks FP32 bit-identity (`1 - 2⁻²⁴` vs `1`, `0` vs `2⁻¹⁴`). Excluded from default FP16 KV; retained strictly for future opt-in quantized-KV modes certified via PyTorch/HF Frozen-History Full-Vocab KLD Panel. |
| **Track 37 · Physical-26 `Q2_0` CUDA prefill overlay & `M15 → M16` monotonicity** | **Verified & Shipped on CUDA (`llaminar@a2231fbbb`)** | Both live bugs confirmed & fixed: `Q2_0` (`CB=26`) skips incompatible `Q4_0`-only `BK256` (`386` cells) & `16B/20B` async-staging (`30` cells) overlays, and `M15 → M16` `TensorCoreMma16` monotonicity enforced (`9/9` `CUDANativeQuantisedPrefillStaging` PASS). |
| **Track 14 · Zero-AllGather greedy `ShardLocalArgmax` + 1-launch fused `LMHead+Argmax`** | **Verified & Shipped (ROCm + CUDA: `2b1ef7a67`, `62a1ae5ce`, `4a76941ed`, `b9b243fab`)** | **`0` diff bits**: cuts vocab AllGather `993 KB → 8 B` (`4×MI50`) / `496 KB → 8 B` (`2×RTX 3090`); 1-launch fused `Q8_0` (`217.8 µs / 775 GB/s`) & `Q6_K` (`180.3 µs / 723 GB/s`) `LMHead + ShardLocalArgmax` removes 14 HIP graph nodes/step (`-4.88 ms/step` combined `Q6_K` sharding + fusion!). |
| **Track 29A · Off-CU Vega20 SDMA vs Shader Ring Push on `4×MI50` NUMA-1** | **Narrowed on Local `4×MI50` NUMA-1** | Bare-metal 4-GPU ring microbenchmarks on NUMA-1 measured AMD SDMA 4-GPU ring **`12.09 GB/s`** vs uncached Shader Ring Push **`14.18 GB/s/GPU`** (true hardware ceiling); shipped `peerPushStreamingRSAGFP32ViaFP16Kernel` already hits **`13.94 GB/s` (`98.2%` of ceiling, `+17%` faster than AMD SDMA!)**. |
| **Track 4 & 38 · Exact IEEE-754 tile skips (`>17.33..81.33`) & rounding-cell skips (`BF16`/`FP16`/`SingleQ8`)** | **Refuted (Vacuous on QFN)** | Real QFN post-QK-RMSNorm logit spread `W` is **`16.9–24.9` median (`19.7–30.9` max)**. Across `47,232` tested tiles/layer: **`0.00%`** skipped at `>17.33`, `>21.5`, `>40.0`, `>81.33`, `BF16`, and `FP16`. Oracle single-head `SingleQ8` skips `2.6–13.9%` (`~0.0%` intersection across 6–12 shared GQA heads). |
| **Track 38 · Tropical heavy/tail split + shifted `P_4(x)` tail proxy** | **Refuted on QFN** | At `τ = 12` (`P4_max = 0.0022–0.0045 > 10⁻³`, `P4_cert = 0.012–0.020`), `65.7–84.0%` of keys are heavy per head and the 12-head union is **`97.8–100.0%`** of all keys (`U₆ = 95.1–99.9%`). At `τ = 8`, `P4_max = 0.053–0.141` while `U₁₂ = 59.6–91.5%`. |
| **Track 40 · Attention-sink Dobrushin damping, shared content query & 1-bit sign screen** | **Refuted on QFN** | Real QFN median `α(tok0) = 0.0045–0.0574` (`16K`) / `0.01–0.04` (`4K`), leaving `(1 - α) ≈ 0.90–0.99`. Real sibling dispersion `g = 16.2–22.8` (`0.0%` pass even for closest pair, `med err = 0.123–0.178`). 1-bit sign screen drops **`0.00%` keys** even with eval-set oracle rank-16 PCA. |
| **Track 41 & 42 · Guarded rank-`k` anisotropic envelope Fenwick tree** | **Refuted on QFN** | Flat spherical keys (`K` PR rank `45–84`, `k=16` captures `18.6–32.9%` held-out), `2.5×` query alignment, `S_V = 4.68–9.92` (`100–180×` synthetic `0.05`). Held-out `med(ρ) = 21.1–29.5` → **`0.00%` block accept**, **`99.2–100.0%` dense replay**; oracle per-block `k=16` SVD still gives `min(L_split) = 16.27–21.01`. |
| **Track 44 · Top-`m` residual peeling (`m=0..4`) + rank-16 `K→V` dipole** | **Refuted on QFN** | At `17.7K`, peeling `m = 0 → 4` trims `med(ρ)` by only **`2–4%`** (`24.6→24.1`, `30.1→28.9`, `28.9→27.9`); dipole residual `F = 1.2–2.6`; **`0.00%` monopole accept, `0.00%` dipole accept**. |
| **Track 45 · `NoPE-192 × RoPE-64` band split & query-span `s ≤ 2` compression** | **Refuted on QFN** | `Q`/`K` are `64–85%` NoPE, but `M_q=16..64` tiles capture only `41–60%` (`s=1`) / `50–69%` (`s=2`) of 1-head energy (`31–48%` 12-head), leaving perpendicular logits `4.5–12.2` (`exp(4.5)=90×` weight error) and `B = 9.2–14.6 >> 3` → **`0%` Chebyshev cert**. |
| **Track 46 · Gibbs-centered bilinear Whitney FMM & fixed-anchor `O(Nd)` prefix** | **Refuted on QFN** | At `16K`, even with offline oracle anchor & exact `g_exact`, Whitney tiles hit `g_exact p50 = 13.7–15.2` (12-sib) / `5.4–14.0` (per-head), `min ≥ 1.87`, `g_guard p50 = 20.9–39.4` → **`0.00%` accept / `100.0%` rejected**; fixed-anchor prefix `g_exact p50 = 8.5–21.2` → **`0.00%` accept**. |
| **Track 47 · Bit-exact Base-16 quartet box hierarchy & 12-sibling main-key cone search** | **Refuted on QFN** | **`L/I = 1.0000`** (`0/64`, `0/256`, `0/1024` boxes pruned at `4K/16K/64K`!), prefill **`0.882×` byte slowdown**; **surprise root cause: NOT RoPE** — removing 100% of RoPE (`pre-RoPE W=16`) still gives `4.37–5.91×` above `t_512` (`0%` pruned), `60–69%` of `\|q\|·r` is unrotated `NoPE-64`, and k-means `W=16` still prunes `0.00%`. Main-key cone search prunes **`0/256`** even with 12 per-head cones (`δ=0`). |
| **Track 48 · `H_{1/2}` entropy bound, Alpert-2 wavelets on `V` & MTP sibling reuse** | **Refuted on QFN** | High entropy (`exp(H) = 147–301`, `exp(H_{1/2}) = 1,143–2,246` → `S²/(4k) = 0.14–0.27` even at `k=2048`); broadband `V` (Haar needs `89–95%` blocks for 99% energy, Alpert-2 `91–96%`); MTP same-depth RoPE isometry is exact, but real token content drift (`0.99–1.20`) dwarfs 1-step RoPE drift (`0.018–0.138`) by `7–67×` → **`0%` frozen-frontier reuse**. |
| **Track 49 · `832B` Full-INT8 / `592B` Proj-INT8 nodes vs MI50 `f_max = 6.99%`** | **Refuted on QFN** | Full-INT8 (`ρ p50 = 25.8–31.5`) and Proj-INT8 (`η p50 = 12.2–12.8`, `ρ = 25.8–31.5`) both give **`0.00%` accept / `f = 100.00%` replay** (**FAIL** vs `6.99%` cutoff). |
| **Track 6 (`K3`) · `M`-bit cross-row verifier KV union on MI50 `Parts=33`** | **Refuted on MI50 `Parts=33`** | Even at 100% KV overlap with zero union/mask cost, `R=2/4` on `TP4` regressed `M=8` (`557.9 → 565.1/605.6 µs`) — `Parts=33` is LDS/VALU-bound, and 64-tok ordinal shifts break serial `M=1` bit-identity. *(Prefill query-tile top-512 union remains a positive `4.5–8.5×` KV-reuse signal!)* |
| **Phase 1C · Sharded `J=16` `scoreAndShardSelect` (`M=1`) on MI50** | **Refuted on MI50** | Unfused `scorePoolsSingleRow` + fast `selectPoolsBounded` beat `J=16` sharded merge cleanly (`108.6 vs 220.9 µs` @16K; `164.8 vs 262.4 µs` @64K). |
| **Track 38/QSA · Adjacent-row `BQ=2` chronological pool union** | **Narrowed / Hold** | `1-row/CTA` `GMAX=12` (`FA2Sparse1Row`, `25600b83a`) matches `BQ=2` (`1.452 vs 1.465 ms` TP4) with **`0` diff bits** (avoiding `BQ=2`'s `~10⁻⁴` FP16 re-tiling shift). |
| **Track 24A · Reversible GDN undo on `4×MI50` `M=8` with `"LSUP"`** | **Narrowed** | Once `"LSUP"` leaf elimination suppresses `cp1`, `cp4` snapshot (`~47 µs/step`) + `compact_accepted_prefix` (`155 µs/step`) total `~202 µs/step` (`1.0%` of `18.803 ms/step` GPU `ksum`). |
| **Track 28 · FP32 router screening baseline (`7.77 ms`)** | **Superseded** | Production ROCm already executes Q8 `v_dot4` routing by default (`moe_router_q8 = true`), superseding the pinned FP32 baseline. |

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


---

## 4. Batch 16 (Tracks 44–49), Track 6 `K3` & Phase 1C Empirical Refutations + Root-Cause Analysis

### 4.1 Track 47 — Bit-Exact Quartet Base-16 Min/Max Box Hierarchy & 12-Sibling Cone Search

Evaluated directly on real trained `Qwen3.8-Flash-Next-UD-Q4_K_XL` `L3, L23, L43` post-RoPE `pooled_keys` and `prepared_query` (`N = 4,652`, `17,704`, and exact `freq_base = 10^7` RoPE-extended `64K`, cross-checked at `512/512` exact selected-ID parity against `llaminar2`):

| Layer | Horizon (`M=1` Decode) | `I` Pools | `A` Boxes Read | `L` Leaves Scored | `L/I` | `I - L` vs `2A` | `smax` / `t512` | `B16 box_cap` min / med | Boxes `< t512` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **L3** | `4K` (real) | 1,024 | 69 / 69 | 1,024 | **1.0000** | `0` vs `138` (**FAIL**) | `10.84 / 3.87` | `32.54 / 36.97` | **0 / 64** |
| **L3** | `16K` (real) | 4,096 | 273 / 273 | 4,096 | **1.0000** | `0` vs `546` (**FAIL**) | `11.08 / 5.61` | `26.78 / 34.80` | **0 / 256** |
| **L3** | `64K` (RoPE) | 16,384 | 1,093 / 1,093 | 16,384 | **1.0000** | `0` vs `2,186` (**FAIL**) | `11.45 / 6.31` | `23.58 / 33.83` | **0 / 1,024** |
| **L23** | `4K` (real) | 1,024 | 69 / 69 | 1,024 | **1.0000** | `0` vs `138` (**FAIL**) | `13.31 / 5.64` | `34.23 / 39.79` | **0 / 64** |
| **L23** | `16K` (real) | 4,096 | 273 / 273 | 4,096 | **1.0000** | `0` vs `546` (**FAIL**) | `13.85 / 6.44` | `31.98 / 39.02` | **0 / 256** |
| **L23** | `64K` (RoPE) | 16,384 | 1,093 / 1,093 | 16,384 | **1.0000** | `0` vs `2,186` (**FAIL**) | `13.85 / 7.63` | `31.69 / 38.83` | **0 / 1,024** |
| **L43** | `4K` (real) | 1,024 | 69 / 69 | 1,024 | **1.0000** | `0` vs `138` (**FAIL**) | `14.00 / 5.97` | `34.87 / 41.00` | **0 / 64** |
| **L43** | `16K` (real) | 4,096 | 273 / 273 | 4,096 | **1.0000** | `0` vs `546` (**FAIL**) | `12.27 / 5.70` | `30.37 / 38.57` | **0 / 256** |
| **L43** | `64K` (RoPE) | 16,384 | 1,093 / 1,093 | 16,384 | **1.0000** | `0` vs `2,186` (**FAIL**) | `12.27 / 6.94` | `30.03 / 38.37` | **0 / 1,024** |

- **Prefill (`M=512`, `17.7K` real)**: `A = 298/298`, `L = 4,421.8/4,426` (`L/I = 0.999`, `I-L = 4.2 << 2A = 596`, **`0.882×` byte slowdown / `0.938×` FLOP slowdown** + `+13.3%` memory).
- **Main-Key 12-Sibling Cone Search (`16K`, `B=64`)**: prunes **`0 / 256` (`0.0%`)** blocks across `1`, `4`, and even `12` per-head cones (`δ = 0`, `U_bh min = 21.2–52.1` vs `max_l med = 10.3–14.1`).
- **Counterintuitive Root Cause (NOT Primarily RoPE!)**:
  - Adjacent `pooled_keys` have strong cosine similarity (`cos(k_i, k_{i+1}) p50 = 0.743–0.793` post-RoPE, `0.782–0.818` pre-RoPE), yet RMSNorm pins `‖k‖₂ ≈ 10.9–11.4` and `‖k‖₁ ≈ 95.6–100.6` across `PR eff_rank = 33.6–54.6` (`30.0–34.3` pre-RoPE). Taking coordinatewise `[min, max]` over `W=16` pools allows `q·c + |q|·r` to align **all 128 coordinate half-widths coherently with `sign(q)`** (`O(d)` instead of `O(√d)`), inflating `box_cap` to **`3.7×–8.8×` above `t_512`** and **`2.0×–3.2×` above global `smax`**.
  - **Exact `W=16` Subspace & Clustering Ablation (`box_cap p50 / t512`, `% pruned`)**:
    - Post-RoPE chronological `128D`: **`6.37× / 6.15× / 6.32×`** (`0.00%` pruned)
    - **Pre-RoPE chronological `128D` (100% of RoPE removed)**: **`4.37× / 5.50× / 5.91×`** (`0.00%` pruned)
    - **Chronological `NoPE-64` ONLY (zero rotary dims)**: **`5.60× / 5.13× / 5.22×`** (`0.00%` pruned)
    - **Non-chronological K-Means clustered `128D`**: **`5.85× / 5.65× / 5.79×`** (`0.00%` pruned)
    - **Non-chronological K-Means clustered `NoPE-64` ONLY**: **`4.48× / 4.52× / 4.63×`** (`0.00%–0.39%` pruned)
    - Band share of `|q|·r` at `W=16` (post-RoPE): `rope_high24 = 6.8%–8.9%`, `rope_low40 = 23.8%–30.9%`, **`nope64 = 60.2%–69.4%`**.
    - Even fanout `W=2` prunes `0.10%–0.32%` (`2.02–2.12×` above `t_512`), and L2 ball bounds prune `0/73`.
  - **Design Rule**: Any coordinatewise (`L_∞`/box) envelope over multi-vector groups in `d = 128..256` RMSNormed space fails unconditionally — even without RoPE and even with offline k-means clustering. Bounds must be **per-pool** (e.g., Phase 2A INT8, zero cross-pool spread) rather than multi-pool coordinate boxes.

### 4.2 Tracks 44, 45, 46, 48 & 49 — Empirical Refutations & Root-Cause Map (`17.7K` Real `L3 / L23 / L43`, `ε = 10⁻³`)

| Track | Mechanism Audited | Real-QFN Measurement (`L3 / L23 / L43`, `17.7K`) | Root Cause in Trained QFN |
|---|---|---|---|
| **Track 44** | Top-`m` residual peeling (`m=0..4`) + rank-16 `K→V` dipole (`B=64`) | Held-out PCA-16 `med(ρ)` `m=0→4`: `24.62→24.12`, `30.14→28.95`, `28.92→27.94` (`-2%..-4%`); oracle per-block SVD-16 `20.29→19.19 / 22.94→21.91 / 24.41→22.67`; dipole residual `F = 1.2–2.6`, `S = 6.1–9.9`, `D = 2.1–3.7`. **`0.00%` monopole & dipole accept**. | Real key residuals are flat/high-rank across `>> 4` dims (global PR rank `K = 45.0–84.0`, `V = 72.7–89.4`), and `K→V` is not low-rank linear. |
| **Track 45** | `NoPE-192 × RoPE-64` (`freq_base=10⁷`) + query-span compression (`M_q=16..64`) | `64–75%` `Q` / `69–85%` `K` energy is NoPE, yet fast RoPE pairs still hold `17–40%` (`L=64`) to `45–70%` (`L=4096`) of rotary energy. Query tiles (`1-head`) capture only `41–60%` (`s=1`, `perp_logit = 6.24–12.22`) and `50–69%` (`s=2`, `perp_logit = 4.49–8.65`, `exp(4.5)=90×` ratio distortion), `B = 9.2–14.6 >> 3` (`12-head`: `s=2` only `31–48%`). **`0%` Chebyshev cert**. | Real prefill query tiles are high-rank; low-rank directional states (`s ≤ 2`) omit large perpendicular logit energy. |
| **Track 46** | Gibbs-centered bilinear Whitney FMM & fixed-anchor `O(Nd)` prefix (`16K`) | 12-sib Whitney `g_exact p50 = 13.65 / 15.21 / 14.35` (`min = 5.59–6.10`, `g_guard p50 = 29.7–39.0`); per-head Whitney `g_exact p50 = 5.43 / 13.97 / 9.84` (`min = 1.87–4.44`, `g_guard = 20.9–39.4`); fixed-anchor prefix `g_exact p50 = 8.52–21.18` (`min = 2.97–9.02`). **`0.00%` accept / `100.00%` rejected**. | Dual centering cannot shrink real intra-tile logit dispersion into the Taylor/Whitney convergence radius, even with an offline oracle anchor. |
| **Track 48** | Entropy `H_{1/2}`, Haar vs Alpert-2 wavelets on `V` & MTP same-depth isometry | `H_shannon p50 = 5.34–6.05`, `exp(H) = 147–301`, **`S² = exp(H_{1/2}) p50 = 1,143–2,246`** (`S²/(4k) = 0.14–0.27` even at `k=2048`). Real `V` is broadband: Haar needs `40–71%` blocks for 90% energy (`89–95%` for 99%); Alpert-2 is slightly worse (`42–73%` / `91–96%`). MTP same-depth `pos_drift = 0` is exact, but real token content drift (`0.99–1.20`) dwarfs 1-step RoPE drift (`0.018–0.138`) by **`7×–67×`** (`content_drift * R_blk = 19.4–27.1`). **`0%` reuse-gate accept**. | Real attention is high-entropy; `V` is broadband along sequence position; MTP token content drift completely dominates RoPE drift. |
| **Track 49** | `832B` Full-INT8 / `592B` Proj-INT8 nodes vs MI50 `f_max = 6.99%` 262K 10× cutoff | Full-INT8: `η p50 = 0.13–0.19`, `ρ p50 = 25.76–31.50` → **`0.00%` accept, `f = 100.00%` replay** (**FAIL**). Proj-INT8: omitted `‖Eμ‖` drives `η p50 = 12.21–12.76` (`exp(2η) > e²⁴`), `ρ = 25.76–31.50` → **`0.00%` accept, `f = 100.00%` replay** (**FAIL**). | Compact INT8 nodes inherit the same `ρ ~ 26–32` spherical floor (plus center-projection error on `592B`). |

### 4.3 Track 6 `K3` Verifier KV Union & Phase 1C Sharded `M=1` Indexer — Hardware Refutations on MI50

- **Track 6 (`K3`) `M`-bit Cross-Row Verifier KV Union on MI50 `Parts=33`**: Even at **100% KV overlap (`N=2048` identity)** with zero union-build, zero `M`-bit mask, and zero extra scratch, multi-row KV sharing (`R=2/4` rows/CTA) on `TP4` (`6Q/1KV`) measured **`557.9 → 565.1 / 605.6 µs`** (`M=8`, regression) and `942.5 → 880.4 µs` (`M=16`, only `-5.2 µs/L`); `80%`-overlap vs independent sets at `64K` measured identical `86.5 vs 88.0 µs`. MI50 `Parts=33` is LDS/VALU (`fdot2`/`hfma2`) bound (`46.6 µs/L` for `16.8 MB` KV at `M=8 TP4`), NOT HBM2-KV-bandwidth bound, and sparse `4K–64K` ordinal shifts across 64-token `part = ordinal/64` boundaries break serial `M=1` FP16 `__hfma2` bit-identity unless split into 3–4 kernels with new BOM scratch (`>30 µs/L` overhead). *(Contrast: for **prefill** query tiles `M=16..32`, top-512 KV reuse is `4.5×–8.5×` without `Parts=33` barrier overhead — see §6.2.)*
- **Phase 1C Sharded `J=16` `scoreAndShardSelect` (`M=1` Decode) on MI50**: Unfused `scorePoolsSingleRow` + wave-adaptive `selectPoolsBounded` beat `J=16` sharded merge decisively (`108.6 vs 220.9 µs` @16K; `164.8 vs 262.4 µs` @64K) on MI50.

---

## 5. Verified Bit-Exact Hardware Wins & Updated Production Baselines (`llaminar@9acd0b517..a10e82b7e`)

While distributional attention pruning in Tracks 4, 38, 40–42, and 44–49 failed on trained QFN, **exact algebraic/structural tracks and GPU systems kernels delivered large, strictly bit-exact (`0` differing bits) production wins** on both AMD `4×MI50` (`gfx906`) and NVIDIA `2×RTX 3090` (`sm_86`):

### 5.1 New Exact MI50 QSA Baseline (Any Future Pruning Proposal Must Beat These Numbers!)

Four strictly bit-exact (`memcmp == 0`, `0B` spills, `0B` private on `gfx906;gfx1100`) commits (`llaminar@211212dda`, `25600b83a`, `89af84202`, `fc25a11b3`) on top of `50a2802de` cut 12-layer TP4 QSA at `64K` from `~277 ms/chunk` (`pre-50a2802de`) / `236.82 ms/chunk` (`post-50a2802de`) down to **`42.59 ms/chunk`** (**`6.5×`** cumulative, **`5.56×`** over `50a2802de`, **`-194.2 ms/chunk`**):

| Commit (`llaminar`) | Bit-Exact Mechanism | Measured MI50 `GPU[0]` 12-Layer Captured Speedup |
|---|---|---|
| **`211212dda`** | Multi-row LDS-tiled `scorePoolsTiled32/16` + `scorePoolsSingleRow` + wave-adaptive `selectPoolsBounded` | **Prefill `M=512` Indexer**: @64K `209.31 →` **`22.64 ms`** (**`9.24×`**, `scorePools` **`13.06×`**); @16K `48.42 →` **`8.43 ms`** (**`5.75×`**); @4K `11.47 →` **`3.75 ms`** (**`3.06×`**). **Decode `M=1`**: @64K `274.2 → 164.8 µs` (**`1.66×`**), @16K `165.2 → 108.6 µs` (**`1.52×`**). **Verifier `M=8/16` @64K**: **`1.88× / 2.65×`**. |
| **`25600b83a`** | Dedicated `1-row/CTA` proven-sparse (`prefix ≥ 2051`) `FA2Sparse1Row` (`56–63` VGPR, `4 CTAs/CU = 100%` occupancy) | **Prefill `M=512` Sparse FA2**: **TP4** @4K/16K/64K `26.89/27.13/27.51 →` **`17.94/18.26/19.95 ms`** (**`1.50×/1.49×/1.38×`**); **TP1** `50.46/52.65/54.14 →` **`44.92/46.14/47.68 ms`** (**`1.12–1.14×`**). **Total 12L QSA @64K**: TP4 **`42.59 ms`**, TP1 **`70.31 ms`**. |
| **`89af84202`** | 2-barrier wave64 DPP+`__shfl_xor` `prepareHead` + single-launch `ProvenNoRanking` fusion (`22` VGPR, `512 B` LDS) | **12L `ProvenNoRanking`**: `M=8, N=2048` `~288 →` **`117.4 µs/step`** (**`-170 µs/step`**, `73.6 µs` GPU kernel); `M=1, N=2048` `153.1 → 114.2 µs`; `M=512, N=595/2048` `213 → 116 µs` / `260 → 178 µs`. |
| **`fc25a11b3`** | `selectedAttentionFP16Tiles33G12` (`G=12`, 12 active waves/CTA, `45` VGPR, `40.7 KB` LDS) | **12L Verifier `TilesOnly`**: **TP1** `M=16` `1.34–1.42×` (`-0.41..-0.99 ms`), `M=8` `1.30–1.39×` (`-0.20..-0.50 ms`); **TP2** `M=16` `1.32–1.38×` (`-0.20..-0.45 ms`), `M=8` `1.22–1.35×` (`-0.12..-0.18 ms`). Zero regression on `TP4`/`M=1`. |

### 5.2 Exact Algebraic & Codebook Wins Shipped on `4×MI50` and `2×RTX 3090`

- **Track 31B Full Layer-47 Continuation Lightcone + Layer-1 PLE Dedup + Live UAF Fix**:
  - **ROCm `4×MI50` (`9acd0b517`, `863a10b4f`)**: Combined with in-LDS fused `phase6a1WYInvAndMat`, Quad-DPP `P6b_WYState`, and vectorized `phase6SerialRecurrence`, dropped `UD-IQ4_XS PF595` **`248.84 → 241.00 ms` (`2,468.9 tok/s`, clearing the `<= 242.2 ms` 85% roofline gate)** and `UD-Q4_K_XL PF595` **`236.69 → 228.04 ms` (`2,609.2 tok/s`)**, `64/64` bit-exact, `0B` spills on `gfx906;gfx1100`.
  - **CUDA `2×RTX 3090` (`a0d44fd40`)**: Track 31B terminal Layer-47 trimming dropped `--no-mtp` `PF595` **`189.06 → 183.39 ms` (`-5.67 ms` / `3,244.4 tok/s`)** on `UD-IQ1_S` and **`226.36 → 219.86 ms` (`-6.50 ms` / `2,706.3 tok/s`)** on `UD-IQ1_M`, `64/64` bit-exact, `ord == f7 == f15 == dyn`, `0B` spills.
  - **Live Bug Fix (`655c3d902`)**: Confirmed and fixed the `read_node->device` use-after-free in `MoEIntermediateShardPipeline.cpp` identified in the audit.
- **Batch 14 Bit-Exact Codebook Decode — Tracks 34, 35 & 36 on CUDA `2×RTX 3090` (`a10e82b7e`)**:
  - Track 34 (`Q6_K` 3-op `IMAD 0x00401004u` + `PRMT 0x3401u` + 2-op centering, plus `Q4_0`/`Q5_0`/`Q3_K` 2-op centering), Track 35 (Ampere sign-gated `prmt.b32` for `IQ4_NL`/`IQ4_XS` and 2-word `MXFP4`), and Track 36 (`16 KiB → 4 KiB` compact `IQ1_S`/`IQ1_M` ternary mirror + 2-op carry-free sign apply): **`UD-IQ1_S` `PF595` `-1.01 ms`** (`188.11 ms` / `3,163.0 tok/s`), `M1` `8.26 → 8.23 ms` (`121.44 tok/s`), `fixed7` `21.76 → 21.68 ms/tx` (`184.52 tok/s`); **`UD-IQ1_M` `PF595` `-0.43 ms`** (`225.93 ms`), `M1` `8.62 → 8.58 ms` (`116.61 tok/s`); **`64/64` bit-exact (`0` diff bits)**, `0B` spills across all 65 CUDA TUs.

---

## 6. Machine-Readable Real-QFN Activation Characterization Profile & Positive Structural Signals

To prevent future tracks from calibrating bounds on synthetic low-rank or spiky priors, the full measured activation statistics from authentic `Qwen3.8-Flash-Next-UD-Q4_K_XL` (`L3, L23, L43`, `17,704` real code+prose tokens, evaluated at `4K` and `16K` horizons) are checked into:

- **Dataset**: [`data/qfn_empirical_activation_profile.json`](../data/qfn_empirical_activation_profile.json) (`schema_version = 1.0.0`, 152 KB)
- **Extractor**: [`scripts/extract_qfn_activation_profile.py`](../scripts/extract_qfn_activation_profile.py)

### 6.1 Summary of Authentic Trained-QFN Activation Geometry (`16K` Horizon, `L3 / L23 / L43`)

| Quantity | `L3` | `L23` | `L43` |
|---|---:|---:|---:|
| **Indexer `‖q‖₂ / ‖k‖₂` (`p50`)** | `11.10 / 10.92` | `11.25 / 11.40` | `11.25 / 11.16` |
| **Indexer `K_post / K_pre` SVD PR eff. rank** | `54.58 / 34.29` | `33.59 / 29.96` | `39.12 / 32.77` |
| **Indexer `cos(k_i, k_{i+1})` (`post / pre`, `p50`)** | `0.743 / 0.791` | `0.793 / 0.818` | `0.761 / 0.782` |
| **Indexer `s_513 / s_512 / s_1` (`16K`)** | `5.6121 / 5.6127 / 11.08` | `6.4415 / 6.4415 / 13.85` | `5.7026 / 5.7029 / 12.27` |
| **Main `‖Q‖₂ / ‖K‖₂ / ‖V‖₂` (`p50`)** | `20.17 / 20.93 / 7.58` | `21.37 / 23.97 / 8.46` | `20.63 / 23.08 / 6.98` |
| **Main Global SVD PR rank (`K_post / K_pre / V`)** | `84.05 / 66.73 / 72.73` | `45.02 / 39.35 / 89.40` | `55.09 / 53.29 / 84.62` |
| **Main `S_V` global max / `D_V` 64-tok `p50`** | `9.92 / 2.99` | `6.06 / 2.25` | `6.87 / 3.73` |
| **Main Logit gap `max - s_j` (`p50 / p90 / max`)** | `10.89 / 14.89 / 23.89` | `12.69 / 17.71 / 30.97` | `10.90 / 14.97 / 27.61` |
| **Main `% keys` with gap `> {14, 17.33, 21.5, 40}`** | `16.1 / 1.55 / 0.006 / 0.0%` | `36.2 / 11.65 / 1.242 / 0.0%` | `16.3 / 2.25 / 0.059 / 0.0%` |
| **Main Sink `α(tok0)` `p50` (`p90 / max`)** | `0.0148` (`0.086 / 0.300`) | `0.0045` (`0.058 / 0.378`) | `0.0574` (`0.139 / 0.267`) |
| **Main `exp(H)` / `exp(H_{1/2})` (`p50`)** | `218.8 / 1,987.6` | `147.2 / 1,142.8` | `301.2 / 2,245.5` |
| **Main Softmax mass in `top-{16, 64, 256, 2048}`** | `46.3 / 66.1 / 81.4 / 95.6%` | `50.0 / 71.3 / 87.7 / 98.3%` | `42.6 / 60.8 / 76.9 / 95.0%` |
| **Native QSA-2048 mass recall (`16K / 4K`, `p50`)** | `86.9% / 95.4%` | `89.1% / 96.0%` | `83.1% / 97.0%` |
| **12-head GQA logit Pearson corr / `\|U\|/(12·64)`** | `0.626 / 0.452` | `0.836 / 0.319` | `0.845 / 0.323` |

### 6.2 Four Positive Structural Signals (Where Fruitful Real-QFN Theorems Actually Live)

1. **Per-Pool Symmetric INT8 Exact Indexer Screening (Phase 2A — `0` Diff Bits!)**:
   - Unlike multi-pool coordinate boxes (`0%` pruned) and raw INT4 (`100%` ambiguous due to `crest ≈ 2.7–3.1`), **per-pool symmetric INT8 (`128 B/pool + 4 B scale`) exact interval screening** resolves **`86.7%–92.0%`** of all pools on real QFN at `16K` (**`DefOut = 79.5%–82.8%`, `DefIn = 7.2%–9.3%`, `Ambig = ONLY 8.0%–13.3%`**; half-width `±0.185–0.269`).
   - Clears `128n + 512b < 512n` (`b/n = 0.08–0.13 << 0.75`) by a wide margin: **cuts effective indexer HBM bandwidth `2.6×–2.9×`** (`~187 B/pool` vs `512 B/pool`, plus `4×` `v_dot4`/`dp4a` compute) while remaining **100% strictly bit-identical** via exact FP32 refinement on the `~10%` ambiguous band. Per-pool quantization (or Hadamard-rotated INT4/INT6 per-pool bounds) avoids cross-pool geometric spread completely!
2. **Cross-Query Top-512 Reuse Across Prefill Query Tiles (`4.5×–8.5×` KV Reuse)**:
   - Adjacent prefill queries share `58%–71%` (`d=1`) and `40%–50%` (`d=16`) of their top-512 pools. A contiguous `M=16` query tile's union covers only `1,536–1,850` pools (**`4.47×–5.48×` KV reuse**); `M=32` covers `1,954–2,361` pools (**`6.94×–8.53×` KV reuse**). Exact union-based KV coalescing for **prefill** query tiles (without decode-style `Parts=33` barrier overhead) is a high-yield bit-exact direction.
3. **12-Head GQA Sibling Correlation & Heavy-Key Union Sharing (`2.0×–3.8×`)**:
   - The 12 Q heads sharing 1 KV head exhibit strong logit Pearson correlation (`0.626–0.845`) and `2.0×–3.8×` heavy-key union sharing (`|U|/(12K) = 0.27–0.51`), explaining why bit-exact `G=12` shared-KV kernels won `2.55×–3.79×` (prefill) and `1.37×` (TP1 verifier).
4. **Spherical Lag-1 Locality (`cos = 0.74–0.82`) & Native QSA-2048 Mass Recall (`83%–97%`)**:
   - Consecutive `pooled_keys` have strong L2-spherical cosine similarity (just not L1-box compactness), favoring residual/quantized-delta or per-pool quantized exact screening over axis-aligned boxes, while accelerating native QSA-2048 directly beats replacing dense attention with low-rank/tree/sink surrogates.

---

## 7. Batch 17 & 18 Dual-GPU Empirical Verification — Phase 2A (`Tracks 50/53`), Track 56 L1D/L2 Split, Track 57 Policy Verdict & Track 37 Fixes (`llaminar@487e03b07..62d1bc9f8`)

Following Batch 17 (Tracks 50–55) and Batch 18 (Tracks 56–57), we implemented, verified at **strict `0` differing bits (`memcmp == 0`)**, and benchmarked end-to-end Phase 2A (`int8x4` `sdot4`/`__dp4a`) per-pool exact screening + Track 56 cross-row ambiguity refinement across **BOTH** shipping GPU architectures: **AMD Instinct MI50 (`gfx906`, 60 CUs, 16 KiB L1D/CU, 4 MiB L2)** and **NVIDIA GeForce RTX 3090 (`sm_86`, 82 SMs, 128 KiB L1D/SM, 6 MiB L2)** (`llaminar@487e03b07`, `fb7471783`, `ef064af41`, `3cea803b4`, `62d1bc9f8`).

### 7.1 Verified Bit-Exact Phase 2A + Track 56 Dual-GPU Performance (`memcmp == 0`, `0B` Spills)

#### AMD MI50 `GPU[0]` (`gfx906`, HIP-Graph Captured, `llaminar@62d1bc9f8`, `PRIV = 0` on `gfx906;gfx1100`, `49/49` Tests & 10 Adversarial Witnesses A–J PASS)

| Context | `M` | FP32 Indexer (`µs`) | Phase 2A v1 (`487e03b07`, `µs`) | **Phase 2A v2 (`62d1bc9f8`, `µs`)** | **Speedup vs FP32** | **Speedup vs v1** | Parity |
|---:|---:|---:|---:|---:|---:|---:|---|
| `16K` | `512` | `631.38` | `~674` (`0.95×`) | **`495.67`** | **`1.27×`** | **`1.36×`** | **`0` diff bits** |
| `32K` | `512` | `1,064.69` | `~933` (`1.14×`) | **`684.23`** | **`1.56×`** | **`1.36×`** | **`0` diff bits** |
| `64K` | `512` | `1,840.78` | `~1,484` (`1.24×`) | **`1,000.69`** *(964 µs raw kernel)* | **`1.84×`** *(`1.91×` raw)* | **`1.48×` (`-483 µs/L`)** | **`0` diff bits** |
| `32K` | `1 / 8 / 16` | `91.59 / 147.19 / 152.19` | — | **`67.86 / 111.19 / 135.08`** | **`1.35× / 1.32× / 1.13×`** | Parity retained | **`0` diff bits** |
| `64K` | `1 / 8 / 16` | `118.56 / 199.21 / 202.08` | — | **`85.57 / 130.81 / 162.90`** | **`1.39× / 1.52× / 1.24×`** | Parity retained | **`0` diff bits** |

- Across 12 QSA layers at `64K M=512`, the MI50 indexer dropped from **`209.31 ms`** (pre-`211212dda`) → `22.64 ms` (`211212dda` FP32 tiled) → `17.81 ms` (`487e03b07` Phase 2A v1) → **`12.01 ms`** (`62d1bc9f8` Phase 2A v2 — **`17.4×`** cumulative over original FP32!).

#### NVIDIA RTX 3090 (`sm_86`, TP2 `12Q/1KV`, CUDA-Graph Captured, `llaminar@ef064af41` + `3cea803b4`, `0B` Spills, `20/20` Release & `31/31` Integration PASS)

| Shape (`64K`, 1 Layer) | FP32 Tiled Indexer (`µs`) | **Phase 2A `__dp4a` + Track 56 (`µs`)** | **Indexer Speedup** | Sparse FA2 (`Sparse1RowTC` @512) | **Total 1L QSA (`µs`)** | Parity |
|---|---:|---:|---:|---:|---:|---|
| `64K M=1` | `71.7` | **`37.1`** | **`1.93×`** | `13.7` | **`50.8`** | **`0` diff bits** |
| `64K M=8` | `125.6` | **`54.7`** | **`2.30×`** | `50.0` | **`104.6`** | **`0` diff bits** |
| `64K M=16` | `128.1` | **`71.1`** | **`1.80×`** | `84.0` | **`155.1`** | **`0` diff bits** |
| `64K M=512` | `2,037.0` | **`1,041.4`** | **`1.96×`** *(beats `1.82×` model!)* | **`730.1`** *(`>7×` TC)* | **`1,771.5`** | **`0` diff bits** |

### 7.2 Empirical Track 56 `(I, |U|, H, u, a, S_b)` Telemetry Across `16K / 32K / 64K` (`M = 512`)

#### AMD MI50 Telemetry (16 Contiguous 32-Row Tiles, 9-Bit Dual `(lo16, hi16)` Screening)

| Regime | `DefOut` | `DefIn` | `Ambig` | `I` | `\|U\|` (`u_32`) | `H` (`a`) | `avg_m` | `singleton%` | `S_b / I` (`b = 1 / 2 / 4 / 8 / 16 / 32`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `16K` (`qRho=0.85`) | `76.94%` | `6.25%` | `16.82%` | `64,576` | `58,742 (0.910)` | `347,046 (0.168)` | `5.91` | `9.3%` | `5.374 / 4.152 / 3.074 / 2.184 / 1.473 / 0.910` |
| `32K` (`qRho=0.85`) | `87.18%` | `2.71%` | `10.11%` | `130,112` | `98,647 (0.758)` | `420,832 (0.101)` | `4.27` | `19.0%` | `3.234 / 2.542 / 1.943 / 1.464 / 1.089 / 0.758` |
| `64K` (`qRho=0.85`) | `92.95%` | `1.14%` | `5.90%` | `261,184` | `149,361 (0.572)` | `493,389 (0.059)` | `3.30` | `27.8%` | `1.889 / 1.500 / 1.178 / 0.929 / 0.739 / 0.572` |
| `64K` (`qRho=0.79` T56) | `92.96%` | `1.14%` | `5.89%` | `261,184` | `167,750 (0.642)` | `492,408 (0.059)` | `2.94` | `30.5%` | `1.885 / 1.558 / 1.268 / 1.033 / 0.837 / 0.642` |

#### NVIDIA RTX 3090 Telemetry (`M = 512`, `b = 32`, `3cea803b4`)

| Horizon | `I` | `\|U\|` (`u_32`) | `H` (`a`) | `S_32` (`32·\|U\| / H` dense-vs-sparse ratio) |
|---|---:|---:|---:|---:|
| `16K` | `63,488` | `58,610 (0.923)` | `471,383 (0.232)` | `8.04×` |
| `32K` | `129,024` | `100,711 (0.781)` | `534,895 (0.130)` | `5.31×` |
| `64K` | `260,096` | `155,408 (0.598)` | `591,828 (0.071)` | `3.81×` |

### 7.3 Architectural Discovery — The L1D/L2 Cache-Regime Split on Track 56 (`sm_86` vs `gfx906`)

Executing Track 56's complete Step-3 schedule showdown on **MI50 (`gfx906`, `64K M=512`, all `0` diff bits)** confirmed Track 56's dense `b=32` obstruction theorem **and** uncovered an unexpected hardware-cache split between `sm_86` and `gfx906`:

| MI50 `64K M=512` Schedule | Refine+Select (`µs`) | Full E2E (`µs`) | vs FP32 (`1,841 µs`) | Root Cause on MI50 (`16 KiB` L1D / `4 MiB` L2) |
|---|---:|---:|---:|---|
| Whole Dense `b=32` (`D4`) | — | `4,211.72` | `0.44×` | **Confirms Track 56 obstruction theorem (`32\|U\| ≫ H`)!** |
| Dense Sub-Tiles `b=4 / 8 / 16` (`D1..D3`) | — | `1,869 / 2,210 / 3,013` | `0.98× / 0.83× / 0.61×` | Strictly slower than sparse & fused rowwise. |
| 3-Pass Active-Row Sparse `b=32` (CUDA `3cea803b4` port, L2-`Q`) | `~1,198` | `~1,980` | `0.93×` | `32` rows of `Q` (`64 KiB`) fit RTX 3090's **128 KiB L1D**, but thrash MI50's **16 KiB L1D** (`1.01 GB` `Q` traffic) + 3-pass `p.scores` (`33.5 MB` extra read + `493K` scattered 4B RMWs across `64 KiB` stride + `309 µs` separate select)! |
| 3-Pass Active-Row Sparse `b=8` (LDS-`Q` + LDS-`K`) | `~1,627` | `~2,426` | `0.76×` | Removes `Q` L1D thrash (`16 KiB` LDS), but still pays 3-pass `p.scores` + scattered RMWs + separate select. |
| Fused 1-Pass Rowwise `b=1` (`487e03b07` v1) | `712.45` | `1,483.96` | `1.24×` | Zero `p.scores` writeback, `2 KiB` LDS `Q`, `pooled_keys` already **96% L2-hot** across 180 concurrent CTAs (`L2-hot` vs `real` delta was only `19–21 µs`!). |
| **Phase 2A v2 (`16×64 BF16` Swizzled + `16L DPP` Rowwise, `62d1bc9f8`)** | **`468.39`** | **`1,000.69`** *(964 µs raw)* | **`1.84×`** *(`1.91×` raw)* | **MI50 Pareto optimum**: swizzled `ky = (by + bx·7) % gy` eliminates `-183 µs` `64 KiB` HBM2/L2 aliasing (`734 → 454 µs` screen), branchless directed-rounding BF16 + 10-bit dual histogram + `DefIn` skip + 16-lane zero-`ds_bpermute` DPP exact `4+5+4+1` refine (`712 → 468 µs`) keeps `pooled_keys` 96% L2-hot without thrashing 16 KiB L1D! |

> **Actionable Roofline Refinement for Future Tracks**: Track 56's `(u, a)` schedule law accurately predicts **RTX 3090 (`128 KiB` L1D → `1.96×` active-row sparse `b=32`)**, whereas MI50 (`16 KiB` L1D, `4 MiB` shared L2) sits in a **second cache regime**: `B_q · d_idx · 4 B` (`64 KiB` at `B_q = 32`) exceeds L1D while concurrent row CTAs keep `pooled_keys` 96% L2-hot (`21 µs` HBM delta), making **1-pass fused rowwise (`O_3pass = 0`) + swizzled screen + 16-lane DPP refine** (`1.84× / 1.91×`) strictly dominate 3-pass active-row sparse (`0.93×`)! Future GPU schedule theorems should explicitly include the **`B_q · d · 4 ≤ L1D_cap`** residency gate and the **3-pass score-materialization tax (`2·B_q·I·4 B` + scattered RMWs)**.

### 7.4 Track 57 Policy Verdict, Track 37 & Track 14 Shipped Wins, Track 29A Ceiling & Updated Production Baselines

- **Track 57 (`V`-Mean Centering for Quantized KV — Policy Verdict)**: Excluded from Llaminar's default bit-exact FP16 KV path because Track 57's own Theorem `fp32_cancellation` proves even unquantized `(v - μ) + μ` breaks FP32 bit-identity (`1 - 2⁻²⁴` vs `1`, `0` vs `2⁻¹⁴`) and its bandwidth gains require lossy `INT8`/`INT4` `V` quantization. Retained strictly for a future explicit opt-in quantized-KV mode certified on the PyTorch/HF Frozen-History Full-Vocab KLD Panel.
- **Track 37 (`llaminar@a2231fbbb` — Verified & Shipped on CUDA)**: Confirmed and repaired both live CUDA dispatch defects (`Q2_0` physical codebook `26` skipping incompatible `Q4_0`-only `BK256` [`386` cells] and `16B/20B` async-staging [`30` cells] overlays, plus `M15 → M16` `TensorCoreMma16` monotonicity; `9/9` `CUDANativeQuantisedPrefillStaging` PASS).
- **Track 14 (`llaminar@2b1ef7a67`, `62a1ae5ce`, `4a76941ed`, `b9b243fab` — Verified & Shipped on ROCm & CUDA)**: Zero-AllGather greedy `ShardLocalArgmaxStage` cuts vocab AllGather from `993 KiB → 8 B` (`4×MI50`) / `496 KiB → 8 B` (`2×RTX 3090`), and 1-launch fused `Q8_0` (`217.8 µs / 775.3 GB/s`) & `Q6_K` (`180.3 µs / 723 GB/s`) `LMHead + ShardLocalArgmax` removes 14 HIP graph nodes/step (`-4.88 ms/step` combined with `0751fbca2` `VocabularySharded` default fix!).
- **Track 29A (`4×MI50` NUMA-1 Transport Ceiling)**: Bare-metal 4-GPU ring microbenchmarks on NUMA-1 measured AMD SDMA 4-GPU ring at **`12.09 GB/s`** vs uncached Shader Ring Push at **`14.18 GB/s/GPU`** (true hardware ceiling); shipped `peerPushStreamingRSAGFP32ViaFP16Kernel` already achieves **`13.94 GB/s` (`98.2%` of ceiling, `+17%` faster than AMD SDMA)**.
- **Updated Certified E2E Production Baselines (`llaminar@62d1bc9f8`, `compat = 0`, `0B` Spills, `0` Diff Bits)**:
  - **`4×MI50 TP=4` (`gfx906`)**: `UD-Q4_K_XL` **`PF595 = 226.13 ms` (`2,631.3 tok/s` — CLEARS `<= 226.3 ms` 85% gate!)**, **`62K` unified `= 25,080.4 ms` (`2,454.0 tok/s`, `-17.86 s` / `1.71×`)**, `fixed7 = 18.762 ms/step`; `UD-IQ4_XS` **`PF595 = 240.13 ms` (`2,477.8 tok/s` — CLEARS `<= 242.2 ms` gate!)**, `fixed7 = 19.294 ms/step` (`255.16 tok/s`, `-8.241 ms/step` / `+89.14 tok/s`). All 5 local QFN GGUF mixes admitted with full megakernel fusion (`238–240` nodes, `compat = 0`).
  - **`2×RTX 3090 TP=2` (`sm_86`, `384/384` `no-mtp == ord == f7 == f15 == dyn`)**: `UD-IQ1_S` `PF595 = 184.12 ms` (`--no-mtp`), `M1 = 7.95 ms` (`-n 64`) / `8.08 ms` (`-n 384`), `f7 = 20.42 ms/tx` (`177.4 tok/s`), `dyn15 = 207.03 tok/s`; `UD-IQ1_M` `PF595 = 187.90 ms` (`--no-mtp`, `-43.9 ms` vs W2), `M1 = 8.32 / 8.42 ms`, `f7 = 20.81 ms/tx` (`200.6 tok/s`), `dyn15 = 215.52 tok/s`.

---

### 7.5 Live Dual-GPU Swarm Update — `62d1bc9f8 → 02f37817e` (pushed) & `84eec4c34..56c39439d` (18 verified local commits, `2026-12-08 20:37Z`)

> **Commit provenance note:** Commits up to `02f37817e` are pushed on `Llaminar/llaminar` (`origin/qfn-megakernels`). The **18 swarm commits** (`84eec4c34..56c39439d`) are gated and stacked locally on `qfn-megakernels` (zero merge conflicts, pending user-approved push). Every landed commit enforces **strict `0` differing output bits** (`no-mtp == off == f7 == f15 == dyn15`, existing `0-ULP` numerical contracts), **`0B` register spills** (`max_priv = 0, max_vs = 0` on `gfx906;gfx1100`, `STACK=0 LOCAL=0` on `sm_86`), `gpu_text_guard.py` PASS, TU `<= 7,000` lines, `compat = 0`, and `0` non-terminal GPU D2H (only canonical HIP scheduler tickets on ROCm).

#### A. Stale `README.md` Entries Already Shipped in `Llaminar/llaminar`

| `README.md` Row / Track | Status to Update | Exact Code Evidence (`llaminar@56c39439d`) |
|---|---|---|
| **Track 6 `K4a` / `K4b` (`30 GiB` prefill KV staging fusion & `6 GiB` zero-init elimination)** | **Verified & Shipped (ROCm)** | `6a7f643a8` (direct-to-FP16 KV staging fusion in retained QSA prefill) & `e1d9138aa` (eliminated dead full-slab fresh-ring zero-init in `ROCmRingKVCache`). |
| **Tracks 34 / 35 / 36 (`Q6_K` high-plane bypass, `v_perm_b32` nibble LUTs, carry-free IQ sign apply) — ROCm** | **Verified & Shipped (CUDA *and* ROCm)** | Already shipped on CUDA (`a10e82b7e`) **and** in ROCm retained prefill (`ROCmRetainedPrefillFastQ6K.cuh:173-188` `v_perm_b32(0, 0x1000F0E0)` + `ROCmRetainedPrefillHCFFNMoEFast.hip.inc:47-169` pure-register `IQ4_NL`/`IQ4_XS`/`MXFP4` LUT expand & 3-cycle packed-byte negation). |
| **Track 57 (Value mean centering)** | **Excluded from Default Bit-Exact FP16 KV** | Confirmed vs `QwenSparseNativeBankContract.h:76-94`: Llaminar already has `AQ8` (`260 B/tok/owner`, currently `Key`-only via `bank.anchor`), `Q8_1` (`288 B`), and `TQ4`/`TQ8` (`136/264 B`), which drop to generic `selectedAttentionPartitions`. Retain static `μ` (NOT block-64, which pays `512/k` centroid bytes on cold sparse gathers!) strictly as a future opt-in quantized-KV accuracy probe gated on held-out dual-owner transfer + PyTorch/HF KLD. |
| **Track 52 (Active-row compacted prefill KV unions)** | **Queued / Active GPU Evaluation** | Still untested on live GPU; dedicated worker (`rocm-long-pf`) launched on idle `MI50 (gfx906) GPU[1]` (`M=4..8`, strict `0` diff bits via per-row local 16-pool softmax tile closure + `rocprofv3` L2 reuse baseline first). Note RTX 3090 `Sparse1RowTC` (`730.1 µs/L`) already reaches **`1,471 GB/s` effective** (`1.68×` GDDR6X peak) via passive `6 MiB` L2 reuse. |

#### B. Pushed Wave Summary (`62d1bc9f8 → 02f37817e`, 19 commits on `origin/qfn-megakernels`)

- **`4×MI50` (`gfx906`, TP4)**: `ef1234536` (512T 2-CTA/CU virtual-33 grouped QSA), `2f0fd8c99` (`P=4` PeerPush Dual-RSAG / Wave1 tiny AllGather), `59a1e89ec` (balanced LMHead & single-pass `M=16`), `eb8b7ba1a` (`3×` GDN DenseCompact + M=1 HCFFN/QSA push → **clears both primary `M=1` gates!**), `687bf5b94` (`blk.48` draft + FlashDecode Split-Major), `83ef9a2a1` (`IQ4_NL M=1` retained HCFFN `~2.85×` + `Q5_K` GDN cliff), `6f4b0cd6d` (1-launch `Q6_K M=1` leader-quant LMHead+argmax), `64b9e42c9` (`blk.48` `MTPInputMix`/`HCHead`/`HCFFNM1Q8`), `f922ab917` (`96L HCPrefix` + `48L HCFFNCompact8` `-0.16/-0.29 ms/step f7`), `02f37817e` (`GDNCompact8Fast` `-140/-274 µs/step`).
- **`2×RTX 3090` (`sm_86`, TP2)**: `0923a3f2f` (1-launch coalesced `Q6_K M=1` DirectPublish), `d5b6ed753` (240-CTA `M=1` HCFFN + `IQ2_XS/S`), `b5c365fa0` (`7`-sync `M=1` HCFFN + pipelined IQ2 SMEM LUTs), `cca427503` (tail-CTA `alpha/beta` + QSA indexer overlap), `a3dfb1920` (`6`-sync atomic-fold `M=1` HCFFN → **clears both `M=1 nomtp-64` gates!**), `f6c473635` + `cf8660a17` (1-launch fused `Q6_K M=1` LMHead + shard-local argmax), `02f21ef3d` (`GV_HCFFN M=8/16`), `1dc44f3cf` (Wave 4 Pillar 1 `ldmatrix` IMMA `GV_GDN`/`GV_QSA`).

#### C. 18 Verified Dual-Backend Swarm Wins (`84eec4c34..56c39439d`, local `qfn-megakernels`, quiet `AB+BA` gated)

| # | Local SHA | Backend | Change | Verified Standalone Quiet `AB+BA` E2E Delta (`0` diff bits, `0B` spills) |
|---:|---|---|---|---|
| 1 | `84eec4c34` | ROCm | `C4`: fused `M=1` RingKV `append+advance` + `FlashDecode` last-block-reduce + direct device count (`-3` nodes/hop = `-21 f7` / `-45 f15`) | `Q4KXL f7 -53.0 µs`, `f15 -116.6 µs`; `IQ4XS f7 -75.6 µs`, `f15 -158.1 µs` |
| 2–4 | `1d2fe40b3`, `dda44061c`, `5eaec6735` | CUDA | `P2b` persistent `blk.48` draft megakernels + `P2c` batched 1-launch `GDNRestore` (`72→1` launch, `88%` HBM roof) + `P2b-v3` (`f15 854→543` kernels/tx) | Combined `P2b+P2c`: `IQ1_S f7 -116.8 / f15 -174.8 / dyn15 -131.5 µs`; `IQ1_M f7 -111.6 / f15 -82.3 / dyn15 -137.8 µs` |
| 5 | `58c6ecf58` | CUDA | `GV_HCFFN P3-M1`: dynamic atomic work-stealing, fused 32-col `IQ2` GU+SwiGLU-Q8, `ldmatrix` IMMA `SharedGU`, `Q2_0` IMMA, `11→9 grid.sync()` | `IQ1_S f7 -0.855 ms/tx (+9.60 tok/s)`, `f15 -1.668 ms/tx (+8.60 tok/s)`, `dyn15 -0.596 ms/tx`; `IQ1_M f7 -0.903 ms/tx (+11.36 tok/s)`, `f15 -1.795 ms/tx (+10.76 tok/s)`, `dyn15 -0.607 ms/tx` |
| 6 | `51a0f63f1` | ROCm | `C11B-clean`: `DenseFAPostM1` `AS4 s_load_dwordx4` (`flat_load 15→0`) + wave-staggered 2-lane `DenseFAM1` QKV (regressive WIP dropped) | `Q4KXL f7 -46.5 µs` (`B2-A2 -86.5`), `f15 -75.4 µs`; `IQ4XS f7 -9.2 µs`, `f15 -75.4 µs` |
| 7 | `4bd3c6662` | CUDA | `P2a-v3`: zero-barrier 1-pass 6-col streaming PLE + branchless multi-row prefix (`36/36` iters faster) | `IQ1_S f7 -59.1 / f15 -153.1 / dyn15 -116.6 µs`; `IQ1_M f7 -67.3 / f15 -167.7 / dyn15 -106.0 µs` |
| 8 | `0e77a7baf` | ROCm | `HCFFN-C2`: `Q6K_10w` FIFO `ShGU` + 1-bar `64c4w Rot3 soff` `P5` + `TopK`/`ActDir`/`P7` | `IQ4XS f7 -208.1 µs (+2.99 tok/s)`, `dyn15 -173.3 µs`; `Q4KXL f7 -27..-29 µs` (`-59 µs` stacked) |
| 9 | `30566e6f5` | ROCm | Bugfix: uniform `workgroupJoin<LDSOnly>()` before zeroing `shared.prefix[256]` in `GDNCompact8` | Fixes pre-existing `02f37817e` `live>=3` LDS race (`2,781 B` non-det corruption; `80/80 0-DIFF`) |
| 10 | `e81301e09` | ROCm | `Task 3A`: `UltraSplit60` `V2\|\|qsa_key`, `OvlpLd0`, `s_qh_lut[256]`, `bk+=2` pure-SLC, `36L GDN P7 Q8_0`, wave64 `preparePools` (`62→7 s_barrier`) | `Q4KXL f7 -166.9 µs (+1.47 tok/s)`; `IQ4XS f7 -263.6 µs (+3.85 tok/s)` (`16/16` iters faster) |
| 11 | `2a62ee7d3` | CUDA | `P2d-v2`: `blk.48 int4`/L2-prefetch + `12L QSA` Wave-2 `tile16 kb=16` split + `3-CTA/SM QSAPost` (`36/36` iters faster) | `IQ1_S f7 -104.2 / f15 -168.1 / dyn15 -87.3 µs`; `IQ1_M f7 -111.5 / f15 -215.8 / dyn15 -100.2 µs` |
| 12 | `de07acbb4` | ROCm | `GDN-W2`: hoisted `runAB`, decoupled 11w `Z2\|\|Conv\|\|AB`, 1-bar `P6a`, GFX9 DPP `row_shr:4` quarter fold (`Q6_K` SGPR reloads `43→1`) | `Q4KXL f7 -114.4 raw / -180.6 µs quiet (+1.57 tok/s)`, `dyn15 -141.4 µs`; `IQ4XS f7 -151.7 µs (+2.17 tok/s)`, `dyn15 -153.1 µs` |
| 13 | `a4b7792ce` | ROCm | `Task 4`: `96L HCPrefix Compact8` `AS4 s_load_dwordx16 → v_dot4` scalar K$ + preloaded FP16 scales (`18/18` iters faster) | `Q4KXL f7 18.116→17.996 ms/st (-120.5 µs, 161.65 tok/s)`, `dyn15 -147.1 µs`; `IQ4XS f7 18.227→17.923 ms/st (-303.8 µs, 274.68 tok/s)`, `dyn15 -310.4 µs` *(warm-L2 multi-layer delta vs `-538 µs` cold-L2 isolated)* |
| 14 | `4989dcd70` | ROCm | `HCFFN-C3`: `P4a` hides `DeferredFP32Inj`, 0-bar DPP ballot 1w `selectExact512`, 4-bar `atomicOr ActDir`, P5-hidden `ShardRow`, balanced 60-CTA `P7`, `IQ4_XS v_bfi_b32` | **`Q4KXL f7 18.309→17.837 ms/st (-471.1 µs, 163.09 tok/s, +4.20)`**, `dyn15 -479.1 µs`; **`IQ4XS f7 18.427→18.008 ms/st (-418.6 µs, 273.38 tok/s, +6.21)`**, `dyn15 -425.6 µs` |
| 15 | `15d4881d0` | ROCm | `GDN-W3`: generalize `GDNCompact8Fast`/1024 to `UD-IQ1_M`, `UD-IQ1_S`, `IQ4_NL` + 3 pre-existing parity bugfixes | **`UD-IQ1_M f7 44.701→34.993 ms/st (-9.708 ms, 79.54→101.61 tok/s, 1.28×)`**; **`UD-IQ1_S f7 48.623→38.690 ms/st (-9.933 ms, 94.02→118.16 tok/s, 1.26×)`**; `IQ4_NL -12.17 ms/36L` cold-L2 (`63/63 0-DIFF`); primary flat (`+0.5 / -23.6 µs`) |
| 16 | `44f11346e` | CUDA | `GV_HCFFN P3-M3b`: continuous `IQ2` DP4A + `__ldg` sign LUTs, fused col-16 `Q2_0` Down (`K=64` IMMA `rc>=3`) + SMEM `RouteFold` (`9→8 grid.sync()`), 16-col `HCDown` (`35/36` iters) | `IQ1_S f7 17.576→17.415 (-0.161 ms, 210.00 tok/s)`, **`f15 27.158→26.547 (-0.611 ms, 153.88 tok/s)`**; **`IQ1_M f7 17.937→17.546 (-0.391 ms, 243.18 tok/s)`**, **`f15 27.608→26.593 (-1.015 ms, 185.13 tok/s)`** *(note: `48L HCFFN` alone dropped `-0.711 ms/tx`, offset by `+0.31 ms/tx` in shared `GDN`/`QSAPre` helpers being fixed in `P3-M4`)* |
| 17 | `f2bd95444` | CUDA | `PF595 PF-M1v2` (`0-ULP`): `IQ2_XXS/S/XS` streaming `LDG.E.64.EF` + `8B cp.async.ca`, unified `y8` SwiGLU-Q8 epilogue, dead `routed_out` skip (**`54/54` iters faster**) | **`IQ1_S` `nomtp64` `184.60→180.52 ms (-4.08 ms, 3,296.0 tok/s)`**, `f7 -5.11 ms`; **`IQ1_M` `nomtp64` `188.16→182.77 ms (-5.39 ms, 3,255.6 tok/s)`**, `f7 -5.56 ms`, `dyn15 -6.29 ms` |
| 18 | `56c39439d` | ROCm | `HCFFN-5MIX`: specialized fast `Verify_HCFFN` shards for `IQ2_XXS`, `IQ2_XS`, mixed `{13,15}`, and `IQ4_NL` (`HcCB=4`), eliminating `30/36/48L` `399 KB` `ShardGen` (`compat`) cliffs | **`UD-IQ1_M f7 44.515→28.310 ms/st (-16.205 ms, 79.87→125.60 tok/s, 1.57×)`**, **`f15 69.545→47.004 (-22.541 ms, 1.48×)`**; **`UD-IQ1_S f7 48.478→28.567 ms/st (-19.911 ms, 94.30→160.03 tok/s, 1.70×)`**, **`f15 74.145→47.630 (-26.515 ms, 1.56×)`**; `IQ4_NL -27.68/-30.26 ms/48L` cold-L2; primary flat (`+21/+11 µs f7`, `-27/-32 µs f15`) |

- **In-flight staged wins (not yet cherry-picked at `20:37Z`):**
  - `ROCm GDN-W4` (`3cb5399f4`, gating now): `1.000×`-weight-read `GDNCompact16Fast` (`M=9..16`) — cold-L2 `AB+BA` `-2.10 ms` `Q4KXL` (`-587 MB/step`), `-2.54 ms` `IQ4XS` (`-503 MB`), `-2.39 ms` `IQ1_M`, `-2.45 ms` `IQ1_S`, `-1.79 ms` `IQ4_NL` (`90/90 0-DIFF`, `258/258` ELFs `PRIV=0`).
  - `ROCm Task 5` (`M=9..16 HCPrefix`, staging): `79/79 0-ULP`, DPM-locked `-1.879 ms/96L` (`Q8 1.532×`, `H2 1.476×`).

#### D. Updated Dual-Backend Production Scoreboard (Certified Checkpoints & Stacked Projections)

- **`4×MI50 (gfx906, TP=4)`** *(certified stacked `e81301e09`, `-n 64`, `0/64` diffs; projected `56c39439d` combines landed `de07acbb4 + a4b7792ce + 4989dcd70 + 15d4881d0 + 56c39439d` pending batched Release `.so` rebuild)*:
  - **`UD-Q4_K_XL`**: `PF595 = 226.13 ms (2,631.3 tok/s)` **PASS** (`<= 226.3`) | `M=1 off = 6.971 ms/tok (143.45 tok/s)` **PASS** (`<= 6.99`) | `fixed7`: `18.051 ms/st (161.16 tok/s)` certified `@e81301e09` → **`~17.28 ms/st (~168.4 tok/s)` projected `@56c39439d`** (`-1.48 ms/st` vs `62d1bc9f8` `18.762`).
  - **`UD-IQ4_XS`**: `PF595 = 240.13 ms (2,477.8 tok/s)` **PASS** (`<= 242.2`) | `M=1 off = 6.959 ms/tok (143.70 tok/s)` **PASS** (`<= 7.14`) | `fixed7`: `18.067 ms/st (272.49 tok/s)` certified `@e81301e09` → **`~17.19 ms/st (~286.4 tok/s)` projected `@56c39439d`** (`-2.10 ms/st` vs `62d1bc9f8` `19.294`).
  - **`UD-IQ1_M` / `UD-IQ1_S`**: `fixed7` drops from `44.7 / 48.6 ms/st (79.5 / 94.0 tok/s)` → **`~18.6 / ~18.6 ms/st (~191 / ~245 tok/s, ~2.4–2.6× E2E!)`** stacking `GDN-W3` + `HCFFN-5MIX`. `M=1 off` remains `8.046 / 7.991 ms/tok` (vs `~7.25/7.24` gate) and matched MTP `off`-cell `PF595` is `342.9 / 343.5 ms` (`+46.6 / +47.3 ms` vs matched `Q4KXL 296.3 ms`).
- **`2×RTX 3090 (sm_86, TP=2)`** *(certified stacked `2a62ee7d3`, `-n 384`, `0/384` diffs; projected `f2bd95444` adds `P3-M3b` + `PF-M1v2`)*:
  - **`UD-IQ1_S`**: `nomtp-64 M=1 = 7.229 ms/tok (138.33 tok/s)` **PASS** (`<= 7.25`) | `f7 = 17.204 ms/tx (212.58 tok/s)` → `~17.04 ms/tx` | `f15 = 26.504 ms/tx (154.13 tok/s)` → `~25.89 ms/tx` (`-7.34 ms` vs `62d1bc9f8` `33.23`) | `PF595 nomtp-64`: **`184.60 → 180.52 ms (3,296.0 tok/s)`**.
  - **`UD-IQ1_M`**: `nomtp-64 M=1 = 7.397 ms/tok (135.19 tok/s)` **PASS** (`<= 7.45`) | `f7 = 17.560 ms/tx (242.98 tok/s)` → `~17.17 ms/tx` | `f15 = 26.973 ms/tx (182.52 tok/s)` → `~25.96 ms/tx` (`-7.80 ms` vs `62d1bc9f8` `33.76`) | `PF595 nomtp-64`: **`188.16 → 182.77 ms (3,255.6 tok/s)`**.

#### E. Empirical Rejections, Regressions & Hardware Disproofs (Do Not Repeat)

- **ROCm `gfx906` (MI50) rejected paths:**
  - *QSA `C11B` WIP (`+68 µs Q4KXL / +119 µs IQ4XS`)*: `Q6_K` coalesced LDS (`+33.3 µs`, L1I bloat `44→61 KB`); BF16 indexer (`+11.4 µs`, dead at `kv_len<=2051`, `V 52→64`); 16w split-K `HC_Up` (`+4 µs`); mixed `AS3`/generic ternary `use_lds_a ? lds : aqi` emitting `16× flat_load_dwordx4` (`+39.8 µs`).
  - *`HCFFN-C1` `32c4w`*: `+423 µs` `Q4KXL` / `+23..+54 µs` `IQ4XS` (spilled into 2 passes at real `n_chk > 48`).
  - *`PG-Win1` `P3bSlc (QkvCB!=19)` `aux=0`*: `+101.2 µs` `Q4KXL` (L2 eviction + `DeferredInj` code bloat).
  - *`Task 4B` `HCPrefix` sweeps*: `171` contiguous cols, `Pipe=3`, `aux=0`, LDS double-buffering, `16w 1br/grp`, and SMEM `nq8` — all `0` or regressive vs scalar K$ `s_load_dwordx16 → v_dot4`.
  - *`Task 5` `b25` L1-V$ `doV1` (`M=16 H2`)*: `58.14 µs/L` vs scalar-K$ `38.44 µs/L` & LDS `40.54 µs/L` (**`+19.7 µs/L` loss**).
  - *`M=8 HCFFN-C4` probes*: `2w` Full-K (`+50 µs`), `RMax=4 Pipe=2` (`+4.5..+7.8 µs/L`), `P6 K$ r1` (`+0.5..+2.2 µs/L`), hybrid L1D `iq3` (`+5.3 µs/L`); remaining `aux=0` + `IQ3` batching total `< 0.13 ms/step` (below bar — halted).
  - *`M=16 HCFFN P5` probes*: L1D `mixed_q8` (`120..150 µs` vs `80 µs` LDS — drained HBM2 `vmcnt`); static `2w64`/`4w64` suffered Round-2 tail underfill (`104..116 µs`).
  - *`Prefill_GDN` lab negatives (`C1 B512 = 1,473 µs`)*: native `v_fmac_f32_dpp` (`-20%` VALU) gave `0.0 µs` on `P6b A/O/B` (LDS/L2-bound); `sK[2][8][128]` added `+10.7 µs` barriers; `CPB=32` `P6_Ser` gave `0.0 µs` (total realizable `Prefill_GDN` headroom is only `~1.48 ms/36L`, already close to floor).
  - *Other MI50 rejects*: `HC 12→16` wave expansion; `FlashDecode gqa2/gqa4`; `2Row768T` FP16 attn; `FlashDecode` V/K overlap; zero-`gridBarrier` `QSAPost`; atomic LBR on QSA attn; 1-launch `Q8_0 M=1` leader-quant LMHead.
  - *HW quirk (`SQC_ICACHE`)*: `+0x2500` `.text` offset shift inside `ShardQ8` shifted tight back-to-back microbench latency `+5.76 µs/L` despite **100% bit-identical machine code** and identical `TCC_EA_RDREQ` / `L2_HIT` (`31.2%`); flat (`-0.05 µs`) under `rocprofv3`.
- **CUDA `sm_86` (RTX 3090) rejected paths:**
  - *`P2a` (`768T` SMEM-A BF16 PLE)*: `f7 +75/+82 µs`, `f15 +280/+232 µs` (20 K-loop `__syncthreads()`, 1 CTA/SM, scalar `__ldcs(uint16_t*)`). *`P2a-v2` (`kSubCols=2`)*: `+41.1 µs` `IQ1_S dyn15` (3 serial `A` passes). Both superseded by `P2a-v3` (`4bd3c6662`, `36/36` faster).
  - *`GV_GDN`*: `tile8 + cp.async` was **`1.55×` slower** than `tile16 + ld.global.cs.v4.u32`; `warpQuadQ8Sum` added `+2.2/+2.9 µs` vs `act_sums`; `kRegSlices=0 + #pragma unroll 1` SMEM accum added `+4..+6 µs/L` on `Q5_K`/`Q6_K`; flat `2,560`-warp `CUDARetainedGDN` rejected. (Conversely, **TOP-of-P2 1-burst SMEM staging of `w_ab[col]`** cut `AB` from `9.8/13.6 → ~0.9 µs`!)
  - *`GV_HCFFN`*: `4w/tile` wave cliff on small tails & ALU `sign7` (`+3..+9 µs/L` vs `__ldg(sign7)`); `col16` scalar DP4A `Q2_0` Down hit **`+9.1/+19.3 µs/L` skew tax** at `max_rc >= 4` (solved via `K=64` `m16n8k32.s8` IMMA for `rc >= 3` in `44f11346e`).
  - *`PF595`*: `HMMA.F16` (`173–199 µs`) loses to `IMMA` (`80 µs`); FP32 L2-persist `strip128` (`386 vs 341 µs`); `HCUp M=512` `mixed_out` L2 caching (`+2.5/+2.2 µs/L`); `4B cp.async.ca` in `NoBpIQ9B` (`1/4` LSU width + L1/L2 thrash vs `LDG.E.64.EF` + `8B cp.async.ca`).

#### F. Calibrated Roofline-Model Corrections & Newly Surfaced Production Gaps

- **`4×MI50 fixed7` calibrated empirical floor** (vs uncalibrated `12.95/12.96 ms`, `85% = 15.23/15.25 ms`):
  - Two model dimension fixes (`F_SHARED 160→256`, `N_QSA_KV 256→1024`: `+0.084 / +0.083 ms`) + `96L HCPrefix` bare-metal non-GEMM floor (`1.013→1.800 ms`, `+0.787 ms` — `P2_HCDown` at `92–95%` zero-compute HBM2 floor, `P3b_Up` at `92%` pure VALU floor) → **strict calibrated floor `13.87 / 13.55 ms` (`85% = 16.32 / 15.95 ms`)**; substituting measured `96–97%`-peak `7× LMHead` + PCIe3 `PeerPush` RTT (`1.884 / 1.980 ms`) gives **`14.62 / 14.45 ms` (`85% = 17.20 / 17.00 ms`)** — putting stacked `56c39439d` (`~17.28 / ~17.19 ms`) at **`80.3–84.6%` (`Q4_K_XL`) / `78.8–84.0%` (`IQ4_XS`)** of calibrated roof. *(Also note `rocprofv3 --attach` inflated hop-0 `WallGap` to `716–930 µs`; real HIP ticket boundary is `~96–113 µs`.)*
- **`2×RTX 3090 f15` fixed floor note**: `15× Q6_K M=1 LMHead` (`301.4 µs = 98.8%` of `875.3 GB/s` GDDR6X peak) + `1× M=16 LMHead` = `4.92 ms` + `15× blk.48 (~2.55 ms)` + `127× PeerPush (~1.98 ms)` = **`9.45 ms`** (vs spreadsheet `7.20 + 0.34 = 7.54 ms`).
- **Real loader check**: `ModelLoader.cpp:695` + `PreparedWeightRepresentationContract.h:308-312` already promote `GDNAlphaBetaProjection` `Q8_0 → FP32` under default startup (no `IQ4_NL` `ab=Q8_0` cliff in default `Prefill_GDN` or `M=1 RetainedGDN`).
- **Active defects currently being closed:**
  1. `ROCmFastFullNativeHCFFN` (`M=1` across 7 shards): **`3,561` `flat_load/store`s** + serial uncached global `IQ2_XXS/XS/S` LUT loads (`3.2/16 KiB` LDS used).
  2. `ROCmRetainedPrefillHCFFN`: `IQ2_XXS/XS` missing LDS grid cache + 1-row `DualGU` (`+46.6/+47.3 ms` `IQ1_M/S` MTP `PF595` gap).
  3. Long-context QSA prefill queue (`rocm-long-pf` on idle `MI50 GPU[1]`): **Track 52** (`FA2Sparse1Row` `M=4..8` compacted unions) → **Track 53** (`sK[64]` wider LDS pool staging) → **Track 51** (closed-loop lag-1 spherical DPCM `INT5`/`INT6` offline break-even check).

---

### 7.6 Update (`2026-12-08 21:44Z`) — Certified Stacked `e9fbff330` (19 Commits), `GDN-W4`, & Track 52 Live `MI50` L2 Discovery

#### A. Landed Win #19 — `ROCm GDN-W4` (`e9fbff330`, local `qfn-megakernels`, `0` diff bits, `258/258` ELFs `PRIV=0`)
- Adds `1.000×`-HBM2-weight-read `GDNCompact16Fast` for `M=9..16` across all 5 mixes (`+1,362/-0` additive, `0B` diff `Prefix.cuh`, `12/12` `f15` SS iters faster, `-380..-592 MB/step` HBM2 saved):
  - `UD-Q4_K_XL` `f15`: **`35.784 → 33.429 ms/st` (`-2.355 ms`, `81.30 → 87.02 tok/s`, `1.070×`)** | `f7` canary flat `+4.8 µs` (**confirms `ShardQ8` `+0x2500` offset shift has ZERO E2E impact**).
  - `UD-IQ4_XS` `f15`: **`37.482 → 34.751 ms/st` (`-2.731 ms` clean [`-3.197` raw], `155.22 → 167.42 tok/s`, `1.079×`)** | `f7` canary flat `+8.9 µs`.
  - `UD-IQ1_M` `f15`: **`60.372 → 57.688 ms/st` (`-2.684 ms`, `58.89 → 61.63 tok/s`)**.
  - `UD-IQ1_S` `f15`: **`64.818 → 62.250 ms/st` (`-2.568 ms`, `89.76 → 93.47 tok/s`)**.
- **Staged & pre-audited in `verifier` queue (f15 triple crown, additive with `GDN-W4`):**
  - `ROCm Task 5` (`7f30d03eb`, `M=9..16 96L HCPrefix1024Q8`, gating now): **`-1.778 ms/step` (`lv=16`) / `-1.710 ms/step` (`lv=15`)**, `79/79 0-ULP` + `58.1 MB cmp 0-DIFF`, `.so -2.63 MB`, `GDN1024 -6.23 KB`.
  - `ROCm HCFFN-M16` (`6d47250eb`, `48L M=16`, queued next): **`450/450 0-DIFF`**, `246/246` ELFs `PRIV=0`, `M=8` flat — cold-L2 `AB+BA`: `IQ1_S -2.465 ms (1.188×)`, `IQ1_M -2.284 ms (1.170×)`, `Q4_K_XL -1.966 ms (1.151×)`, `IQ4_XS -1.736 ms (1.125×)`, `IQ4_NL -1.444 ms (1.097×)`.

#### B. Measured Certified Stacked Combined Release Checkpoint `lib_e9fbff330.so` (`506/506` GPU kernels `0B` spills, `0` diffs, `0` compat)

| Backend / Model | `PF595` (`--no-mtp --no-prefix-cache`) | `M=1` (`nomtp` / `off`) | `f7` (`ms/st`, `tok/s`) | `f15` (`ms/st`, `tok/s`) | `dyn15` (`ms/st`, `tok/s`) |
|---|---:|---:|---:|---:|---:|
| **`4×MI50` `UD-Q4_K_XL`** | **`226.17 ms`** (`2,630.7 t/s`, PASS `≤226.3`) | **`6.865`** (PASS) / `6.973` | **`17.358 ms`** (`167.59 t/s`, `-0.984` vs `02f`) | **`33.279 ms`** (`87.41 t/s`) | **`17.375 ms`** (`167.43 t/s`) |
| **`4×MI50` `UD-IQ4_XS`** | **`238.66 ms`** (`2,493.1 t/s`, PASS `≤242.2`) | **`6.870`** (PASS) / `6.944` | **`17.238 ms`** (`285.60 t/s`, `-1.328` vs `02f`) | **`34.784 ms`** (`167.27 t/s`) | **`17.253 ms`** (`285.35 t/s`) |
| **`4×MI50` `UD-IQ1_M`** | `262.46 ms` clean (`2,267 t/s`) | `7.939` / `8.040` | **`17.703 ms`** (`200.85 t/s`, **`-27.00 / 2.53×`**) | **`34.998 ms`** (`101.59 t/s`, **`-34.55 / 1.99×`**) | **`17.731 ms`** (`200.52 t/s`) |
| **`4×MI50` `UD-IQ1_S`** | `264.06 ms` clean (`2,253 t/s`) | `7.845` / `7.982` | **`17.974 ms`** (`254.34 t/s`, **`-30.65 / 2.71×`**) | **`35.564 ms`** (`163.60 t/s`, **`-38.58 / 2.09×`**) | **`18.001 ms`** (`253.95 t/s`) |
| **`4×MI50` `IQ4_NL`** *(no MTP `add_eos_token`)* | `249.54 ms` (`2,384.4 t/s`) | `7.559` (`132.29 t/s`) | — | — | — |
| **`2×RTX 3090` `UD-IQ1_S`** *(`-n 384`, `90/90` faster)* | **`180.27 ms`** (`3,300.6 t/s`, `-3.96`) | `7.262`\* / `7.357` (`-6 µs`) | **`17.022 ms`** (`214.85 t/s`, `-1.48` vs `02f`) | **`25.816 ms`** (`158.24 t/s`, `-3.22` vs `02f`) | **`15.935 ms`** (`227.35 t/s`) |
| **`2×RTX 3090` `UD-IQ1_M`** *(`-n 384`, `90/90` faster)* | **`183.10 ms`** (`3,249.7 t/s`, `-5.17`) | **`7.404`** (PASS) / `7.499` | **`17.168 ms`** (`248.52 t/s`, `-1.74` vs `02f`) | **`25.937 ms`** (`189.81 t/s`, `-3.71` vs `02f`) | **`15.608 ms`** (`243.60 t/s`) |

*\*`UD-IQ1_S nomtp-64 M=1` shifted `+22.8 µs` (`7.239→7.262`, post-faster-prefill boost shift); `-n 384 off` improved `-6 µs` (`3/3`).*

#### C. Major Empirical Finding — Track 52 Phase 1 `rocprofv3` Counter Probe on `MI50 (gfx906) GPU[1]` (`64K M=512 K_sel=2048`)

Hardware counters on idle `MI50 GPU[1]` (`PCI 0000:8c:00.0`, 60 CUs) **refute the assumption that shipped `FA2Sparse1Row` is currently HBM2-bound (and correct the MI50 L2 size assumption from `4 MiB` → actual `8 MiB`!):**

| Mode | Distribution (`R4/R8/R16/R32`) | Warm `µs/L` (`12L ms`) | Eff. Payload | **`L2Hit%`** | HBM `FETCH` (`MiB`) | `VALU%` | `MEM%` | **`LDSconf`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| TP4 (`G=6`) | `qfn_cal` (`1.73/2.38/3.35/4.81×`) | `1,464` (`17.56`) | `734 GB/s` | **`88.5%`** | `172.8 / 1024` | `55.5%` | `28.9%` | **`11.30`** |
| TP4 (`G=6`) | `qfn_cons` (`1.31/1.61/2.09/2.86×`) | `1,486` (`17.83`) | `722 GB/s` | `75.3%` | `~372 / 1024` | `54.7%` | `31.0%` | `11.14` |
| TP4 (`G=6`) | `disjoint` (`1.00×`) | `1,583` (`19.00`) | `678 GB/s` | `54.1%` | `~722 / 1024` | `49.7%` | `40.1%` | `10.25` |
| TP1 (`G=12×2`) | `qfn_cal` (`1.73/2.38/3.35/4.81×`) | `3,541` (`42.49`) | `607 GB/s` | **`79.8%`** | `614.6 / 2048` | `64.6%` | `24.3%` | **`9.69`** |
| TP1 (`G=12×2`) | `disjoint` (`1.00×`) | `3,802` (`45.63`) | `565 GB/s` | `34.5%` | `~2059 / 2048` | `60.4%` | `35.4%` | `9.39` |
| TP1 (`G=12×2`) | **`identical` (`R=512`, `U=512`)** | **`3,522` (`42.26`)** | `610 GB/s` | **`97.5%`** | `~114 / 2048` | `65.7%` | `21.8%` | `9.75` |

- **`MemUnitStalled = 0.1%`!** Even forcing **100% identical rows (`R=512`)** moves TP1 by only **`-19 µs/L` (`-0.5%`)** — MI50's `8 MiB` L2 already captures `80–89%` of KV reuse passively!
- **True bottleneck (`71–74%` on-chip overhead):** `SQ_INSTS_VALU` is **`3.10×` `fdot2`** (TP4) / **`2.21×`** (TP1). `s_memtime()` X-ray shows `K_DOT+PV_DOT` is only **`28.9%` TP4 / `25.7%` TP1** — dominated by 8-way `sV[8][256]` + 4-way `sK[32][68]` LDS bank conflicts (`11.30 / 9.69`), unhidden `issueVS(0)` `vmcnt(0)` stalls (`V_INIT+RESC` `14.5% / 22.0%`), scalar `packPair`, and `ds_bpermute` + 14-op `expf` (`12.0% / 13.9%`).
- **Swizzle negative proof:** `kv_outer` regressed **`2.0×`** on `TokenMajor` TP1 (`3.55→7.16 ms/L`, bit-9 `512 B` half-channel TCC starvation); lower CTA concurrency (`60/120`, `slice_64/128/256`) regressed sharply; `pers_240` TP4 saves `-59 µs/L` (`-0.71 ms/12L`).
- **Roofline implication for Track 52:** Eliminate `FA2Sparse1Row`'s `71–74%` on-chip LDS-conflict/VALU/waitcnt tax **first** (`0` diff bits, wins for ALL `R` incl. `R=1.0`!), *then* layer Track 52 `M=4..8` bit-exact union sharing once HBM2 traffic actually becomes exposed!

#### D. Additional Stale `README.md` Items & New Negative Proofs
- **Already gone in `llaminar@56c39439d`:** `README.md` `L155` `26.2 MB` GFX9 FP32 gate/up scratch (actual `C1=11.52 MB, C2=3.01 MB`); `L156` `336` repeated GDN prefill decay/beta pairs (already hoisted at `ROCmRetainedPrefillGDNCommon.hip.inc:4204-4221`); `L155` skipping `502` router `expf`s breaks `0-ULP` renorm (`P4b` total is only `2.1 ms`); `ROCmRetainedPrefillHCFFNMoEFast.hip.inc:2158,2166` already stages `iq2xxs`/`iq2xs` grids into LDS.
- **New rejects:** ROCm `M=1` 1-wave `TopK512` (`+1.3..+1.7 µs/L` slower than 8-wave DPP `fastSelectRawTopK512`), `IQ4_NL` 3-in-flight (`+1.0 µs/L`, `V=50→58`), peeled `IQ4_NL` `.text` (`+4.15 KB`, `+19 µs`), `5× P3` unroll (`+11..+95 µs`); CUDA `PF-M2` pass-1 K-split (`+0.34/+0.44 ms` flat + 1-ULP greedy flip at tok 12/15 — dropped); CUDA `GV_GDN` `bal98` `fastLdm32Tile` (`256→320` masked tiles `+25%`, `+10.5 µs/L` — replaced by `V2-Q56Pref`).

---

### 7.7 Update (`2026-12-08 22:16Z`) — Definitive Track 52 & Track 51 Empirical Verdicts, `FA2Sparse1Row K2x64V4`, & Wins #20–#21

#### A. Definitive Live-GPU / Real-QFN Verdicts on Tracks 52 & 51 (`MI50 gfx906 GPU[1]`, `0` diff bits)

| Track | New Verdict (`README.md`) | Exact Empirical Measurement (`64K` & `16K`, `M=512`, `K_sel=2048`) |
|---|---|---|
| **Track 52 · Two-pass compacted active-row prefill KV unions (`FA2Sparse1Row`)** | **Refuted on MI50 (`0.48× / 0.53×`)** | Three bit-exact (`0-DIFF`) two-pass union variants (`v1–v3`) ran **`3,034 µs/L` (`0.48×`) TP4** and **`6,693 µs/L` (`0.53×`) TP1** at `64K` (`2,943–3,164 µs/L` at `16K`) vs shipped `1,464 / 3,607 µs/L`. MI50's **`8 MiB` L2** already captures `75–89%` reuse (`156.9` vs `172.8 MiB` `FETCH_SIZE`), so strict-ordinal 2-pass `scores`/`p_pool` round-trip + union/softmax overhead destroys ROI. |
| **Track 51 · Closed-loop lag-1 spherical DPCM (`INT5`/`INT6`) exact screening** | **Refuted on QFN (fails oracle break-even)** | Evaluated directly on `ml-research`'s published real `L3/L23/L43` JSON profiles: even **oracle** closed-loop lag-1 DPCM **`INT6` (`Δa₁₆ = +13.9..+21.7%`, `Δa₆₄ = +8.9..+10.5%` > `6.25%` ceiling)** and **`INT5` (`+37.2..+58.9%` / `+32.7..+36.4%` > `9.375%` ceiling)** fail single-stage break-even; moreover `pooled_keys_q8` is only **`2.2 MiB`** (already fits inside MI50's `8 MiB` L2, `FETCH = 21 MiB`). |
| **`FA2Sparse1Row K2x64V4` (on-chip fix discovered during Track 52 probe)** | **Positive Signal / In-Flight Win (`memcmp == 0`)** | Shipped `issueKS` half-cacheline `K` loads (`32B/64B` across 4 qtrs) evicted MI50's `16 KiB` L1 before the second half → **`2.0×` `K` L2→CU overfetch (`1,546.6→1,033.8 MiB` TP4 `-33.2%`; `3,105.9→~2,081 MiB` TP1 `-33.0%`)**. Fixing coalescing + `LDSBankConflict` **`11.27 → 0.00`** + `gldU4Off32` + `readfirstlane` uniform `sQ/sP` + `v_perm_b32` `sV` + DPP softmax yields (`0B` spills `gfx906;gfx1100`, *fewer* VGPRs `52/64` vs `56/63`): **TP4 `1,463.8→1,254.1 µs/L` (`-2.52 ms/12L, 1.167×, 856.2 GB/s` eff.!)** / `disjoint -2.51 ms`; **TP1 `3,607.2→3,222.9 µs/L` (`-4.61 ms/12L, 1.119×`)** / `disjoint -4.93 ms`! Stacking `pers_240` + **Track 53** (`screen 16×64` prefetch `-0.48 ms` + fused 10-bit dual BF16 hist removing `refine`'s `32 MiB/L` read pass) before staging. |

#### B. Newly Landed Verified Swarm Wins #20–#21 (`local qfn-megakernels`, 21 commits stacked over `02f37817e`)
- **#20 — `107831405` (`ROCm Task 5`, `M=9..16 96L HCPrefix1024Q8`, `0/64` diffs, `222/222` dual-arch ELFs `PRIV=0`, `.so -2.63 MB`, `8/8` `f15` SS iters faster):**
  - `UD-Q4_K_XL` `f15`: **`35.511 → 34.281 ms/st` clean (`-1.230 ms`, `+2.94 tok/s`; raw `-1.305 ms`, `84.86 tok/s`)** | `f7` flat `+5.5 µs`.
  - `UD-IQ4_XS` `f15`: **`37.255 → 36.071 ms/st` (`-1.184 ms`, `156.17 → 161.30 tok/s`, `+5.13`)** | `f7` flat `+12.0 µs`.
  - Plus 2 pre-existing cold-path fixes (`q8Injection1024` `actual_parts > 16`, register-direct `fallbackHCUpPrefix1024`).
- **#21 — `b5f767765` (`CUDA GV_GDN m1` `V2-Q56Pref`, `0/384`+`0/64` diffs, `9/9` `sm_86` `0B` spills, `33/36` MTP iters faster — `12/12 f7`, `12/12 dyn15`, `9/12 f15`):**
  - `UD-IQ1_S`: **`f7 18.294→18.111 (-0.184 ms, 201.94 tok/s)`**, **`dyn15 -0.157 ms`**, `f15 -0.030 ms`, `nomtp-64 7.248` PASS (`≤7.25`).
  - `UD-IQ1_M`: **`f7 18.713→18.462 (-0.251 ms, 231.11 tok/s)`**, **`dyn15 -0.199 ms`**, **`f15 -0.119 ms`**, `nomtp-64 7.401` PASS (`≤7.45`).
  - *(Projected stacked `2×RTX 3090 f7` breaks **sub-17.0 ms/tx: `~16.84 / ~16.92 ms/tx`**; `gdn-m2` `V2-Q56AsyncBM` queued next!)*
- **Staged in `verifier` queue:** `ROCm HCFFN-M16` (`6d47250eb`, gating now) and `ROCm M=1 FastFullNativeHCFFN` (`b53affb3b + 78edecd5e`, `470/470` ELFs `0B` spills, `7,582` unit + `66/66` full `memcmp==0`, `5/5` mixes faster cold-L2: `IQ1_S -315 µs`, `IQ1_M -306 µs`, `IQ4_XS -72 µs`, `Q4KXL -46 µs`, `IQ4_NL -35 / -77 µs`).

#### C. Additional Rejections & Structural Findings
- **CUDA `PF-M2v2` (`P1_NormQ8 full_rows=480` 4-branch/CTA at `M=512`):** regressed **`+23..+30 µs/L`** DRAM-row/TLB spread across 95L (`+1.27/+0.93 ms` net, masking `-1.15 ms` real `0-ULP` wins on `B83` GDN/QSA + `B512 Imma128`) — reverted.
- **CUDA `GV_HCFFN P3-M4` partial rejects:** `skew dirxb` 4× `__ldg` (`+10..+30 µs/L`), `cp.async HCDown` (`+0.94 µs/L`), `P2a shpq` (`+2.29 µs/L`) — cut while keeping `P1a float4` (`-2.34/-1.92 µs/L`).
- **ROCm `PF595` 5-mix attribution (`MI50 GPU[3]`):** static `tile = blockIdx.x; tile += 180` causes **`+89..+185 µs` Wave-2 solo-CTA tails** in `PrefillGDN`/`QSA` across all 5 mixes (`C2 P4`: `192` tiles / `180` CTAs → `66→134 µs` cliff!), plus `1L ROCmRetainedPrefillPLE` drops to `g=120 gen=1` on `IQ4_NL` (`+3.06 ms`) & `IQ1_M/S` (`+3.28 ms`). Conversely, `M=1` `36L RetainedGDN` (`Q5_K`) & `12L RetainedQSA` (`Q6_K`) are **NOT** secondary-mix cliffs (`2.19/2.20` vs `2.17 ms` `Q4_K_XL`).

---

### 7.8 Update (`2026-12-08 23:05Z`) — `4×MI50 f15` Triple Crown Complete (`HCFFN-M16`) & CUDA `P3-M4v2` (`-0.93 / -0.98 ms/tx`, `36/36`)

- **Win #22 — `e841e1df1` (`ROCm HCFFN-M16`, local `qfn-megakernels`, `1` file `5,208 L`, `0/64` diffs, `246/246` ELFs `PRIV=0`, `12/12` `f15` SS iters faster):**
  - Completes the `4×MI50 f15` megakernel triple crown (stacking additively with `GDN-W4` `e9fbff330` + `Task 5` `107831405` → projected stacked `f15` **`~30.2–32.3 ms/step`** across all 4 admissible mixes, `~2.2–2.3×` vs pre-swarm `UD-IQ1_M/S` `69.5 / 74.1 ms`!):
    - `UD-Q4_K_XL` `f15`: **`35.753 → 33.901 ms/st` (`-1.852 ms`, `81.37 → 85.81 tok/s`, `1.055×`)** | `dyn15 -27.8 µs`, `f7` flat `+12.3 µs`.
    - `UD-IQ4_XS` `f15`: **`37.443 → 35.411 ms/st` (`-2.032 ms`, `155.39 → 164.30 tok/s`, `1.057×`)** | `f7 -22.6 µs`.
    - `UD-IQ1_M` `f15`: **`47.010 → 45.066 ms/st` (`-1.944 ms`, `75.63 → 78.90 tok/s`)** | `off -30 µs`.
    - `UD-IQ1_S` `f15`: **`47.643 → 45.600 ms/st` (`-2.043 ms`, `122.12 → 127.59 tok/s`)** | `f7 -26 µs`.
- **Win #23 — `8c54dcdba` (`CUDA GV_HCFFN P3-M4v2`, local `qfn-megakernels`, **`+224/-87` lines ONLY**, `0/384`+`0/64` diffs, `104/104` `sm_86` `0B` spills, **`36/36` paired MTP iters faster!**):**
  - Dedicated branchless `FP32` `hc_{attn,ffn}_inject` (`8`-in-flight `r_cnt==1` / `2`-in-flight `r_cnt>=2`, matching `PreparedWeightRepresentationContract.h:206` promoting all 103 layer injection weights to `FP32`!) + `float4` `verifierHCWriteNormQ8` + non-stalling 1-ahead `HCDownQ8`:
    - `UD-IQ1_S`: **`f7 17.402→16.467 (-0.934 ms, 222.09 tok/s, +11.93)`**, **`f15 26.493→25.657 (-0.835 ms, 159.22)`**, **`dyn15 16.334→15.429 (-0.905 ms, 234.79, +13.01)`**.
    - `UD-IQ1_M`: **`f7 17.571→16.593 (-0.978 ms, 257.13 tok/s, +14.30)`**, **`f15 26.633→25.777 (-0.856 ms, 190.99)`**, **`dyn15 16.009→15.083 (-0.926 ms, 252.07, +14.58)`**.
  - Projected stacked `2×RTX 3090 f7`: **`~15.9–16.0 ms/tx`** (`-4.4..-4.8 ms/tx` vs `62d1bc9f8`, noting slight overlap w/ `b5f767765` `GDN` `HCWriteNormQ8`).
- **Staged & pre-audited (`ROCm Task 6 / Option B`, `d1ead66eb`, `154/154` dual-arch ELFs `PRIV=0 VS=0`, `202/202 0-ULP memcmp==0`):** `PF595 PrefillHCFFN` `48L` cold-L2 `ABBA`: **`IQ4_NL -17.34 ms (1.152×)`**, **`UD-IQ1_S -6.46 ms (1.060×)`**, **`UD-IQ1_M -5.83 ms (1.053×)`**, `IQ4_XS -0.27 ms`, `Q4_K_XL` flat (`+0.0 KiB`).
- **New negative proofs / rejects:**
  - *CUDA `PF-M2v3` `persistentImma64xN` (`64×32` & `64×64` `BK=64`)*: regressed **`+12.63 / +12.09 ms`** (`0/64` diffs) — per-tile K-loop is latency/barrier-bound at `~1.95 µs/BK64-step` regardless of `BN`, so `5–6` tiles/CTA crushed `1–2` `128×128` tiles.
  - *CUDA `GV_GDN m2` `cp.async.cg`*: regressed `M=8 P2+3a` (`+1.7..+2.3 µs/L`) & `P4` (`+0.5 µs`) — dropped (keeping `bm_p2_w + single-load xbH` `-3.3..-3.8 µs/L` at `M=16`).
  - *ROCm `PrefillHCFFN` Option B ablations (`MI50 GPU[2]`)*: `P8_DN Hot32 1Colx32` at `PRIV=0` (`+16..+35 µs/L`), `P3_PP` (`+4V` spill), `Hot32` on `{4,5,12,13,15}`, `Q2_0 v_perm` (lost to `sQ2Lut[256]` by **`-0.90 ms`** in prefill — unlike `M=1` decode where `v_perm` won!), `HW saddr` (`+6..+10 µs`).

---

### 7.9 Update (`2026-12-08 23:35Z`) — All 5/5 `4×MI50 M=1` Gates Cleared (`slc` L2-Bypass Miracle) & Track 53 `NO-GO`

- **Win #24 — `ecad72819` + `6836b91ec` (`ROCm M=1 FastFullNativeHCFFN`, `0/64` diffs all 5 mixes, `470/470` dual-arch ELFs `PRIV=0`, `24/24` iters faster on `IQ1_S/IQ1_M/IQ4_NL/IQ4_XS`):**
  - **Key architectural discovery (`3×` E2E amplification from `slc` L2-bypass!):** Single-GPU cold-flushed-L2 benchmarks showed `-0.04..-0.32 ms/48L`, whereas **real 48-layer `4×MI50` E2E gained `-0.82 to -1.05 ms/tok` (`3×` larger!)** because generic `global_load` on `IQ2_XXS/XS/S` & `IQ4_NL` evicted MI50's shared `8 MiB` L2 cache across layers; switching to `slc` L2-bypass + overlapped `FastIQGridPreload512` + `v_perm_b32` `Q2_0` (`flat_load 18→2`) **clears ALL 5/5 `4×MI50 M=1` 85% roofline gates simultaneously:**
    - `UD-IQ1_S`: **`7.898 → 6.845 ms/tok` (`-1.053 ms`, `126.62 → 146.10 tok/s`, `1.154×`, PASS `≤7.24`)**
    - `UD-IQ1_M`: **`7.915 → 7.045 ms/tok` (`-0.870 ms`, `126.35 → 141.97 tok/s`, `1.124×`, PASS `≤7.25`)**
    - `IQ4_NL`: **`7.545 → 6.720 ms/tok` (`-0.824 ms`, `132.56 → 148.81 tok/s`, `1.123×`, PASS `≤7.42`)**
    - `UD-IQ4_XS`: **`6.879 → 6.719 ms/tok` (`-0.160 ms`, `145.37 → 148.84 tok/s`, PASS `≤7.14`)** (`off -83.5 µs`)
    - `UD-Q4_K_XL`: **`6.818 ms/tok` (`146.69 tok/s`, flat, PASS `≤6.99`)** (`off -22.1 µs`)
- **Finalized Long-Context `FA2Sparse1Row K2x64` (`efbb918c8`, staged & pre-audited) + Definitive Track 53 `NO-GO` (`MI50 GPU[1]`):**
  - **`efbb918c8` (`360/360` paired `AB+BA` iters faster, `memcmp == 0`):** `64K M=512` **TP4 `1,475.2→1,171.8 µs/L` (`-3.64 ms/12L, 1.259×, 916.3 GB/s` eff.!)** | **TP1 `3,753.0→3,215.2 µs/L` (`-6.45 ms/12L, 1.167×, 667.9 GB/s`)** | wins `-2.54 / -5.46 ms` even at worst-case `disjoint (R=1.0)`. `rocprofv3`: `L2_tot` **`1,549→1,036 MiB` (`-33.1%`, logical floor `1,024`)**, TP1 **`3,117→2,093 MiB` (`-32.9%`)**, `LDSconf 10.62/9.53 → 0.00`, `VALU -22.2% / -9.9%`.
  - **Track 53 (`ROCmQwenSparseScreening.cuh` wider LDS pool staging / 3-kernel cooperative refine) → `NO-GO` (`< 3.0 ms` ceiling on MI50):** `32×64 +0.18 ms`, `16×128 -0.05 ms`, `all8/hist2048 -0.05 ms`, `pipe2/uint4/qreg2c +50..+190 µs/L`, 3-kernel cooperative `RWin=8/16` **`0.43–0.77×`** (`+32 MiB` score pass + loss of `dyn_tL`); `fp32_refine` is `55–63%` (`3.75–6.25 ms`), `hist_pass1` only `6–9%` (`0.60 ms`). *(In contrast, initial RTX 3090 probe shows CUDA `SingleCTA 3-k` beats shipped 4-kernel `refineActive32` **`1,134.6 → 813.1 µs/L (-3.86 ms/12L)`** — prototyping `IMMA m16n8k32` now!)*
- **Staged `ROCm c6_ret_iq1` (`f166b4ab8`, `217/217 0-DIFF`, `258/258` ELFs `PRIV=0`):** dynamic integer work queues in `PrefillGDN`+`QSA` + fast `BF16`/`IQ4_NL` `1L PLE` (`2.45×`) → additive `PF595` wins across all 5 mixes: **`Q4_K_XL -2.33 ms`, `IQ4_XS -3.34 ms`, `IQ4_NL -5.29 ms`, `IQ1_M -5.72 ms`, `IQ1_S -6.24 ms`**.
- **Silicon-floor proof (`M=1 96L fullNativeHCFFNPrefix`, `MI50 GPU[0]`):** back-to-back `12L` captured HIP graph (no artificial L2 flush) measures `16.64–16.96 µs/L` vs `16.48 µs` bare-metal burst+barrier floor (**`97–99%` of silicon floor!**); all 18 variants rejected (2-bar fused Norm+HCDown `+2.0..+3.3 µs/L`, scalar K$ `+0.5..+0.7 µs/L`, `3/4`-pass preload `+0.4..+0.9 µs/L`; impossible delete-the-phase oracle sum `-0.167 ms/96L`).

---

### 7.10 Update (`2026-12-09 01:02Z`) — Dual-Backend Long-Context QSA Real E2E Wins (`-182 ms` ROCm / `-557 ms` CUDA @33.3K) & `4×MI50 PF595` Cascade (`qfn-megakernels` `HEAD = 42e6f259e`, 29 local commits, all strict `0-ULP` / `memcmp == 0`)

- **Win #26 — `919e6293c` (`← d1ead66eb`, `ROCm Task 6 / Option B`, `PF595 PrefillHCFFN`, `154/154` dual-arch ELFs `PRIV=0 VS=0`, `0/64` diffs all 5 mixes, `0` PerfStats anomalies):**
  - Quiet `4×MI50 (gfx906, TP=4)` `AB+BA` (`--no-mtp --no-prefix-cache`, `-n 64`, `24/24` iters faster on first 4 mixes) vs exact parent `7f30d03eb`:
    - `IQ4_NL`: **`249.72 → 234.02 ms` (`-15.70 ms`, `2,382.7 → 2,542.5 tok/s`, `1.067×`)**
    - `UD-IQ1_S`: **`263.99 → 257.89 ms` (`-6.09 ms`, `2,253.9 → 2,307.1 tok/s`, `1.024×`)**
    - `UD-IQ1_M`: **`262.56 → 258.05 ms` (`-4.51 ms`, `2,266.2 → 2,305.8 tok/s`, `1.017×`)**
    - `UD-IQ4_XS`: **`238.91 → 238.61 ms` (`-0.30 ms`, `2,493.6 tok/s`, PASS `≤242.2`)**
    - `UD-Q4_K_XL`: **`226.10 → 226.04 ms` (`-0.06 ms`, `2,632.3 tok/s`, flat, PASS `≤226.3`)**
- **Win #27 — `a6f2c9750` (`← efbb918c8`, `ROCm Long-PF K2x64`, `FA2Sparse1Row`, `304/304` dual-arch ELFs `PRIV=0 VS=0`, `0` token diffs after `33.3K` FP16-KV prefill, `0` PerfStats anomalies):**
  - Quiet `4×MI50 (gfx906, TP=4)` `AB+BA` real E2E long-context prefill (`UD-Q4_K_XL`, FP16 KV, `M=512` chunks, **`15/15` = `100%` paired iters faster**) vs exact parent `56c39439d`:
    - **`17,489` tok (`30` sparse chunks):** **`6,846.90 → 6,761.58 ms` (`-85.32 ms`, `2,554.3 → 2,586.5 tok/s`, `1.0126×`, `-2.84 ms/sparse-chunk`)**
    - **`33,291` tok (`61` sparse chunks):** **`13,216.39 → 13,034.27 ms` (`-182.12 ms`, `2,518.9 → 2,554.1 tok/s`, `1.0140×`, `-2.99 ms/sparse-chunk`)**
    - **`595` tok canary (`prefix < 2051`):** `226.12 → 225.88 ms` (`-0.24 ms`, `2,634.2 tok/s`, `0/64` diffs)
- **Win #28 — `44c339871` (`← 25d75b88f`, `CUDA Long-PF QSA`, `151/151` `sm_86` `STACK=0 LOCAL=0`, `max_text 103.25 → 97.25 KB`, `.so -56,320 B`, `0` non-terminal D2H, `0` diffs after `33.3K` FP16-KV prefill):**
  - **Architecture note for README (`Track 56` superseded on CUDA too):** `screenPoolsQ8Imma32x64BF16<256>` (native `sm_80+` `mma.sync.aligned.m16n8k32` + XOR-swizzled SMEM + outward-rounded BF16 packer) + upgraded `refineAndSelectSingleCTAKernel` (`2,048`-bin dual-cutoff `(t_L, t_H)` histogram, `REG 80→64`, `TEXT 97.9→57.6 KB [-40.3 KB]`) **retires the superseded 4-kernel Track 56 CUDA prefill path** (`screenPoolsQ8Tiled32x32<256>`, `histLo9PrefillKernel`, `refineActiveRowSparse32Kernel<512>`, `selectRefinedSingleCTAKernel`); paired with 4-stage `128B cp.async.cg` XOR-swizzled `FA2Sparse1RowTC` (64-bit addressing; all `M≤16` decode kernels `+0 B` untouched).
  - Quiet `2×RTX 3090 (sm_86, TP=2)` `AB+BA` real E2E long-context prefill (`UD-IQ1_S`, FP16 KV, `M=512` chunks, **`12/12` = `100%` long-PF iters faster**) vs exact parent `efbb918c8`:
    - **`17,489` tok (`35` chunks):** **`5,461.07 → 5,148.64 ms` (`-312.43 ms`, `3,202.9 → 3,397.0 tok/s`, `1.0607×`; `SS -309.49 ms`, `-11.46 ms/chunk >4K`)**
    - **`33,291` tok (`66` chunks):** **`10,597.27 → 10,039.95 ms` (`-557.33 ms`, `3,141.6 → 3,316.0 tok/s`, `1.0555×`; `SS -559.83 ms`, `-9.65 ms/chunk >4K`)** — `33.3K` now runs faster in `tok/s` than `PF595`!
    - **`595` tok canary:** `181.83 → 181.48 ms` (`-0.36 ms`, `3,278.7 tok/s`, `0/64` diffs)
  - Isolated cold-L2 `64K M=512` `12L` (`151/151` `memcmp == 0`, RTX 3090): Indexer `2.04–2.64×` (`-5.32..-7.42 ms/12L`; `8K` `3.124×` `-6.32 ms`), `FA2Sparse1RowTC` TP1 **`-2.43..-2.64 ms/12L` (`1.15–1.18×`, `1,607–1,755 GB/s` eff.)** → combined `12L` TP2 `-5.47..-7.57 ms` (`1.500×`), **TP1 `-7.96..-10.06 ms` (`1.474×`)**.
- **Win #29 — `42e6f259e` (`← f166b4ab8`, `ROCm c6_ret_iq1`, `PF595 GDN+QSA+PLE`, `258/258` dual-arch ELFs `PRIV=0 VS=0`, `0/64` diffs all 5 mixes, `0` PerfStats anomalies):**
  - Quiet `4×MI50 (gfx906, TP=4)` `AB+BA` (`--no-mtp --no-prefix-cache`, `-n 64`, **`30/30` `ALL3` & `20/20` `SS` iters faster!**) vs exact parent `6d47250eb` (completely disjoint files from `919e6293c`, purely additive!):
    - `UD-Q4_K_XL`: **`225.99 → 224.19 ms` (`-1.80 ms`, `2,654.0 tok/s`, `1.0080×`, PASS `≤226.3`)**
    - `UD-IQ4_XS`: **`238.62 → 236.34 ms` (`-2.29 ms`, `2,517.6 tok/s`, `1.0097×`, PASS `≤242.2`)**
    - `IQ4_NL`: **`249.68 → 244.42 ms` (`-5.26 ms`, `2,434.4 tok/s`, `1.0215×`; `~-20.96 ms` projected stacked w/ `919e6293c` → `~228.8 ms`)**
    - `UD-IQ1_M`: **`262.39 → 257.66 ms` (`-4.73 ms`, `2,309.3 tok/s`, `1.0184×`; `~-9.24 ms` projected stacked → `~253.2 ms`)**
    - `UD-IQ1_S`: **`263.91 → 258.76 ms` (`-5.15 ms`, `2,299.4 tok/s`, `1.0199×`; `~-11.24 ms` projected stacked → `~252.7 ms`)**
- **Pre-audited ROCm decode/MTP queue (staged, awaiting `verifier` `AB+BA` gate — all `0B` dual-arch spills, `memcmp == 0`):**
  - `Task 7` (`cf0c472c6`, `12L Verify_QSA M=2..16`): cold-L2 `Q6_K M=16 -0.664 ms` (`+q -0.762 ms, 1.46×`), `M=9..15 -0.585..-0.714 ms`, `Q8_0 M=16 -0.406 / -0.495 ms`.
  - `c7_iq2_slc` (`419b96c46`, `Verify_HCFFN` `IQ2_S/XS` `slc` bypass `buf_slc 27→90` + `64c4w` + `Pipe=2`/`RMax=8` + `Q2_0 v_perm_b32`): cold-L2 `M=8 (f7)` **`UD-IQ1_M -0.750 ms` (`1.109×`), `UD-IQ1_S -0.535 ms` (`1.080×`)** & `M=16 (f15)` `-0.423 / -0.370 ms` *before* `4×MI50` L2-bypass bonus.
  - `m1-ple-hcffn-w2` (`ad0dc71c9`): `BF16 PLE` (`M=7` **`893→191 µs, -702 µs, 4.67×`**, `M=8 -115`, `M=16 -142`, `M=1 -82 µs`) + `HCHead IQ4_NL` (`-79..-111 µs`) + `36L Verify_GDN slc` (`M=8 Q8/Q6 -0.345/-0.371 ms/36L`, `M=16 -0.05..-0.22 ms`).
- **New negative proofs / rejects / sibling audit verdicts:**
  - *ROCm `FA2Sparse1Row` (`a6f2c9750`) round 2 (`MI50 GPU[1]`)*: **`NO-GO`** — `916–930 GB/s = 66%` of `1,398.1 GB/s` bare-metal L2→CU `uint4` floor (`QK+PV = 929 µs`).
  - *ROCm `selectedAttentionFP16Tiles33*` (decode/MTP, `64K cnt=2048`)*: **`NO-GO`** — already full 256B K / 512B V contiguous, `LDSBankConflict = 0.00`; TP4 total only `0.37/0.66/0.99 ms/12L` at `M=1/8/16`.
  - *ROCm `selectedAttentionFP16PrefillFA2` (dense `prefix < 2051`)*: deferred (same 32B K half-cacheline `1.50×` overfetch, `LDSconf = 11.85`; `PF595` ceiling `~-0.9 ms`, full 4-chunk dense ramp `~-3.1 ms` one-time).
  - *ROCm `PrefillHCFFN` Wave 2*: dropped (`-1.02..-1.52 ms`, below `5.0 ms` prefill bar).
  - *CUDA `GV_HCFFN` `p3-m5a/m5b` ablations (`sm_86`)*: `P1a hc_down` prefetch (`+1.6/+2.8 µs/L`), `ShDN<32u>` (`+1.1 µs/L` `M=16`), if-converted `FSETP.NAN` (`+5.2/+9.8 µs/L`), inline `asm volatile @ps bra` (serialized `LDG` 2-ahead→1-ahead, `+10.8/+13.5 µs/L`). Also confirmed `491` `CALL.ABS.NOINC __cuda_sm70_shflsync_*` stubs under `-rdc=true` are `BRA.CONV ~URZ`-guarded (zero runtime call when convergent; `~39 KB` cold L1I footprint only).
  - *CUDA `GV_GDN` `gdn_lab3` (`sm_86`)*: `Fused160_Pair`/`Split160` `P1cd` lost to `Fused80` (`7.08/7.58/8.88` vs `8.40/8.81/10.20 µs`); `96`-CTA `float4` `P3b` lost to `160`-CTA unrounded (`9.27/14.16` vs `10.21/16.12 µs`).
  - *CUDA `PF-M2v4` held offline (`-1.33/-2.32 ms` `< 5 ms` bar)*: phase X-ray proved `Imma128` `s_ep` + mid-barrier cost `+18..+29 µs` per GEMM (`v5A_2bar_am_stcsf2` recovers `~-8.5..-10+ ms` `0-ULP` standalone).

---

### 7.11 Update (`2026-12-09 04:30Z`) — Full Queue Drained: 6 More Strict `0-ULP` Wins (#30–#35, `qfn-megakernels` `HEAD = d1622031d`, 35 consecutive zero-conflict commits)

- **Win #30 — `d40b3d7ab` (`← cf0c472c6`, `ROCm Task 7`, `12L Verify_QSA M=2..16`, `40/40` dual-arch ELFs `PRIV=0 VS=0`, `0B` diff `gfx1100`, `0/64` diffs, `8/8` `f15` wins):**
  - `1.00×`-HBM2 `slc` `OvlpLd0` `Pipe=2` QSA Pre+Post + balanced 2-wave `qsa_query` (`63,488 B` LDS, 1 CTA/CU). Quiet `4×MI50 TP=4` `AB+BA` (`SS`, `-n 64`) vs `d1ead66eb`:
    - `UD-Q4_K_XL` `f15`: **`34.277 → 33.755 ms/step` (`-0.522 ms`, `84.87 → 86.18 tok/s`, `1.0155×`, `4/4`)**
    - `UD-IQ4_XS` `f15`: **`36.082 → 35.319 ms/step` (`-0.764 ms`, `161.25 → 164.73 tok/s`, `1.0216×`, `4/4`)** (`UD-IQ1_M/S` share `Q6_K` QSA)
    - Completes all 4 `4×MI50 f15` pillars (`GDN-W4 + Task 5 + HCFFN-M16 + Task 7`: `~-6.0..-6.7 ms/step` on `Q4_K_XL`/`IQ4_XS`, `~-38..-42 ms/step` on `IQ1_M`/`IQ1_S`).
- **Win #31 — `00dce7992` (`← 419b96c46`, `ROCm c7_iq2_slc`, `Verify_HCFFN` `IQ2_S/XS slc` + `64c4w` + `Pipe=2`/`RMax=8` + `Q2_0 v_perm_b32`, `246/246` ELFs `PRIV=0`, `0/64` diffs, `24/24` target wins):**
  - Quiet `4×MI50 TP=4` `AB+BA` (`SS`, `-n 64`) vs `c5_m16`:
    - `UD-IQ1_M`: `f7` **`-0.126 ms` (`4/4`)** | **`f15` `-0.369 ms` (`45.046→44.677, 1.008×, 4/4`)** | `dyn15` **`-0.119 ms` (`4/4`)**
    - `UD-IQ1_S`: `f7` **`-0.165 ms` (`4/4`)** | **`f15` `-0.310 ms` (`45.596→45.286, 1.007×, 4/4`)** | `dyn15` **`-0.177 ms` (`4/4`)**
    - *Note on warm-L2 vs cold-L2 transfer:* `f15` delivered full `-0.37/-0.31 ms` vs `-0.42/-0.37` single-GPU cold-L2 prediction, while warm-L2 `4×MI50 f7` delivered clean `-0.12..-0.18 ms` (vs `-0.75/-0.54` cold-flushed prediction).
- **Win #32 — `cd0b69b0a` (`← 947a12acd`, `CUDA GV_GDN m2`, `11/11` `sm_86` `STACK=0 LOCAL=0`, `EIATTR_FRAME_SIZE=0x0`, smaller `.text` on ALL `E0..E7`, `E8 +0 B`, `0` non-terminal D2H, `0/384` diffs, `6/6` MTP lanes GREEN [`12/12` `B<A`]):**
  - Block-major Q8 staging (`bm_p2`/`bm_p4`), `mma.sync.aligned.m16n8k16.s8` `Q6_K`, `fastQ56Tile16Kb16`, fused `M=1` `P1cd` (`-1 grid.sync()`), delegating promoted `FP32` `hc_injection` to `Common.cuh`. Quiet `2×RTX 3090 TP=2` `AB+BA` vs `m1`:
    - `UD-IQ1_S`: `nomtp64` **`7.236 ms/tok` (`138.19 t/s`, PASS `≤7.25`)** | `f7` **`-0.050 ms/tx`** | **`f15` `-0.382 ms/tx` (`28.573→28.191, 144.91 t/s`)** | `dyn15` **`-0.045 ms/tx`**
    - `UD-IQ1_M`: `nomtp64` **`7.401 ms/tok` (`135.12 t/s`, PASS `≤7.45`)** | `f7` **`-0.028 ms/tx`** | **`f15` `-0.288 ms/tx` (`29.106→28.818, 170.84 t/s`)** | `dyn15` **`-0.014 ms/tx`**
- **Win #33 — `8d2a406e7` (`← e3a00dffd`, `CUDA PF-M2v6`, `100/100` `sm_86` `STACK=0 LOCAL=0`, `97/97` `FRAME_SIZE=0x0`, `≥+7.75 KB` `.text` headroom, `0` non-terminal D2H, `0/384` diffs, **`36/36` `PF595` iters faster**):**
  - `H=2560 FP32`-injection `P1_NormQ8` fast path (`-32.8 µs/L` swing!), `BK=64` double-buffered `HCDown`/`SharedDown`, non-volatile `cp.async.cg` async-meta `Imma128` (`10/10` GEMMs faster), zero-div `FusedHCUpCtrl`, `NoBpIQ9B`. Quiet `2×RTX 3090 TP=2` vs `pf_m1v2`:
    - `UD-IQ1_S` `nomtp64 PF595`: **`180.55 → 174.22 ms` (`-6.33 ms`, `3,295.4 → 3,415.2 tok/s`, `1.0363×`, `6/6`)** (`camp384` `12/12`: `-5.43 / -5.36 / -6.23 / -4.82 ms`)
    - `UD-IQ1_M` `nomtp64 PF595`: **`182.98 → 174.97 ms` (`-8.01 ms` / `SS -8.20 ms`, `3,251.8 → 3,400.6 tok/s`, `1.0458×`, `6/6`)** (`camp384` `12/12`: `-7.34 / -6.28 / -7.01 / -6.94 ms`)
    - Combined w/ `PF-M1v2` (`f2bd95444`): **`-10.4 ms` `IQ1_S` (`184.60→174.22`)**, **`-13.2 ms` `IQ1_M` (`188.16→174.97`)** — both mixes now **`> 3,400 tok/s`**.
- **Win #34 — `fd34d43b9` (`← fa93dda8a`, `CUDA GV_HCFFN P3-M5`, `46/46` `sm_86` `STACK=0 LOCAL=0`, `46/46` `FRAME_SIZE=0x0`, `GDN E8 = 1,237/1,264 KB`, `0` non-terminal D2H, `0/384` diffs, **`10/10` lanes GREEN**):**
  - 4-ahead unrolled `verifierSharedGateDotWarp` (also cuts `M=1` `-58..-63 µs/tok`), fused `ShGU32` pre-Q8 + `m16n8k32.s8` `SharedDown`, 8-warp double-buffered `TopK`, transposed-Q8 `dp4a.u32.s32` / `mma.u8.s8` `Q2_0` Down, `Unr5Rot3` `IQ2_XXS` + pre-loop NaN/neg-subnormal guard (`24/24` synthetic `0-DIFF`). Quiet `2×RTX 3090 TP=2` `AB+BA` vs `p3_m4`:
    - `UD-IQ1_S`: `nomtp64` **`7.183 ms/tok` (`139.22 t/s`, PASS `-67 µs`!)** | `off` **`-0.058`** | `f7` **`-0.014` (`16.446`)** | **`f15` `-0.242 ms/tx` (`25.426, 160.67 t/s`)** | `dyn15` **`-0.014` (`15.417`)**
    - `UD-IQ1_M`: `nomtp64` **`7.358 ms/tok` (`135.91 t/s`, PASS `-92 µs`!)** | `off` **`-0.063`** | `f7` **`-0.082` (`16.513`)** | **`f15` `-0.327 ms/tx` (`25.467, 193.32 t/s`)** | `dyn15` **`-0.056` (`15.024`)**
- **Win #35 — `d1622031d` (`← c99a4131f`, `ROCm m1-ple-hcffn-w2b`, `264/264` dual-arch ELFs `PRIV=0`, `0/64` diffs all mixes, **`40/40` target `IQ1`+`f15` `SS` iters faster**):**
  - `1.00×`-HBM2 `slc` `BF16` `PLE` (`M=7` cold-L2 **`893→191 µs, 4.67×`**), `IQ4_NL` `HCHead` (`1.85–3.09×` for MTP; `Q8_0` SHA-256 byte-identical), and `Verify_GDN` `M=16` / `Q5_K` / `Q6_K` `slc` + `P7 Q5_K Pipe=3` (`Q8_0 M=8` reverted to SHA-256 byte-identical after paired `rocprofv3` proved `0.00 µs` gain over `7,488` calls and `-270 KB` `.so`). Quiet `4×MI50 TP=4` `AB+BA` (`SS`, `-n 64`) vs `b53affb3b`:
    - `UD-IQ1_M` (`16/16`): `off` **`7.115→6.998 ms/tok` (`-0.117 ms`, `142.89 t/s`)** | `f7` **`-0.127 ms`** | `f15` **`-0.212 ms`** | `dyn15` **`-0.133 ms`**
    - `UD-IQ1_S` (`16/16`): `off` **`7.051→6.963 ms/tok` (`-0.088 ms`, `143.61 t/s`)** | `f7` **`-0.165 ms`** | `f15` **`-0.218 ms`** | `dyn15` **`-0.157 ms`**
    - `UD-Q4_K_XL` `f15` **`-0.041 ms` (`4/4`)**, `f7` **`-0.014 ms` clean (`4/4`)** | `UD-IQ4_XS` `f15` **`-0.042 ms` (`4/4`)**, `f7` flat (`+0.007`).
- **Key engineering & negative lessons logged:**
  - *`PreparedWeightRepresentationContract` `FP32` promotion of `hc_*_inject`:* On CUDA, `BF16`-only fast paths ran `0/96` layers (costing `-3.0 ms` in `PF-M2v5` until fixed in `PF-M2v6`), and a custom `#pragma unroll 1` `FP32` injection loop regressed `GV_GDN` `f7`/`dyn15` by `+2.57 µs/L` until deleted in `m2 v4a` (`cd0b69b0a`). Always verify promoted runtime encodings!
  - *MI50 `slc` warm-L2 caveat & `rocprofv3` forensics (`ad0dc71c9` held → `c99a4131f` passed):* Synthetic cold-L2 `6L` microbenches overstated `Q8_0 M=8` `GDN` `slc` by `~0.35 ms` purely from allocation/clock alignment (`0.00 µs` real gain on `4×MI50` paired `rocprofv3`); also verified `IQ4_NL --no-mtp M=1` bimodal P-state steps (`±90..126 µs`) on unchanged binaries (`0/74` kernels touched).
  - *CUDA `GV_HCFFN` rejects:* `P2a sm_meta` dedicated-SM (`+5.3..+5.9 µs/L` from sequential `Extra1Col`), dropping `tid==224` `fetch_next` (`NoW7Pref +2.4..+4.2 µs/L` on `IQ2_XS/S`), `Q2_0 HW16` cross-expert prefetch (`+0.0 µs`, ALU/decode-bound — solved by transposed-Q8 `dp4a.u32.s32` instead).
  - *CUDA `GV_GDN` rejects:* `BalSM` half-tile split regressed `+1..+3 µs/L` under full `-rdc=true` (`L1I` footprint) vs pure topology-general `bm_p2+bm_p4`.
  - *Next:* Combined dual-backend `HAVE_CUDA=ON HAVE_ROCM=ON` Release stacked checkpoint (`lib_d1622031d.so`, `16` new commits since `lib_e9fbff330.so`) now running across all 5 ROCm + 2 CUDA mixes.

---

### 7.12 Update (`2026-12-09 05:50Z`) — Certified Combined Dual-Backend Release Stacked Checkpoint `lib_3628f0719.so` (`37` commits ahead of `02f37817e`, `18` new since `e9fbff330`: **`40/40` cells faster, `0` regressions, `0` diffs, `0B` spills**)

- **Integration & Guard Certification (`HAVE_CUDA=ON HAVE_ROCM=ON`, `lib_3628f0719.so`):**
  - Two small cross-branch integration fixes (`c7cca9803` `+54/-0` verbatim restore of `quantizeTwoTermBlock32ToGlobal` for `IQ4_NL` HCFFN; `3628f0719` `+3/-1` cross-phase `warp` CSE break for `CUDA GDN E0/E5`) brought `100%` of both backends green with `6/6` static+TU policies PASS:
  - **ROCm `gfx906;gfx1100` (`2,668` kernels):** `max_vs=0` everywhere, `max_priv=0` across `100%` of megakernel/touched TUs, **`max_hc_nongen [gfx906] = 149.25/160 KB (+10.75 KB)`**, `[gfx1100] = 97.80/160 KB`.
  - **CUDA `sm_86` (`327` entries):** `321/321` megakernel/verifier/prefill/FA2Sparse `STACK=0 LOCAL=0`, `0` nonzero `EIATTR_FRAME_SIZE`, **`GDNShardCompat E8 = 1,227.00/1,264 KB (+37.00 KB)`**, `GV_HCFFN E7 = 478.25/480 KB`, `PF_HCFFN E13 = 1,318.75/1,344 KB`, `PF_GDN E12 = 1,035.50/1,056 KB`, `PF_QSA E4 = 941.00/960 KB`.
- **Certified `4×MI50 (gfx906, TP=4)` Scorecard (`23/23 full_graph`, `0/64` & `0/16` diffs, `0` PerfStats anomalies, delta vs `lib_e9fbff330.so`):**
  - **ALL `5/5` `M=1` 85% gates PASSED** (`--no-mtp --no-prefix-cache`): `UD-Q4_K_XL` **`6.869 ms` (`145.58 t/s`, PASS `≤6.99`)** | `UD-IQ4_XS` **`6.730 ms` (`148.60 t/s`, PASS `≤7.14`)** | `IQ4_NL` **`6.704 ms` (`149.16 t/s`, `-0.874`, PASS `≤7.42`)** | `UD-IQ1_M` **`6.830 ms` (`146.42 t/s`, `-1.067`, PASS `≤7.25`)** | `UD-IQ1_S` **`6.856 ms` (`145.86 t/s`, `-1.009`, PASS `≤7.24`)**.
  - **`3/5` `PF595` 85% gates PASSED:** `UD-Q4_K_XL` **`224.14 ms` (`2,654.5 t/s`, `-1.76`, PASS `≤226.3`)** | `UD-IQ4_XS` **`236.07 ms` (`2,520.4 t/s`, `-2.70`, PASS `≤242.2`)** | **`IQ4_NL` `229.10 ms` (`2,597.1 t/s`, `-20.24 ms!!`, PASS `≤231.5`)** | `UD-IQ1_M` `253.40 ms` (`2,348.1 t/s`, `-9.18`, `+11.0` to `242.4` gate) | `UD-IQ1_S` `252.29 ms` (`2,358.4 t/s`, `-11.60`, `+9.2` to `243.1` gate).
  - **`PF16K` (`17,489` tok FP16 KV, `UD-Q4_K_XL`):** **`6,686.49 ms` (`2,615.6 tok/s`, `-161.00 ms` vs `e9fbff330`, `0/16` diffs)** — confirms `a6f2c9750` + `c6_ret_iq1` stacking.
  - **Canonical MTP (`16/16` cells faster vs `e9fbff330`):**
    - `UD-Q4_K_XL`: `f7` **`17.287 ms/st` (`168.28 t/s`, within `0.09 ms` of `17.20` emp. floor)** | **`f15` `29.169 ms/st` (`99.73 t/s`, `-4.120 ms / 1.141×`)**
    - `UD-IQ4_XS`: `f7` **`17.222 ms/st` (`285.86 t/s`, within `0.22 ms` of `17.00` emp. floor)** | **`f15` `30.308 ms/st` (`191.97 t/s`, `-4.247 ms / 1.140×`)**
    - `UD-IQ1_M`: `f7` **`17.367 ms/st` (`204.73 t/s`, `-0.299`, `2.57×` vs `02f`)** | **`f15` `30.293 ms/st` (`117.37 t/s`, `-4.686 ms / 1.155×`, `2.30×` vs `02f`)**
    - `UD-IQ1_S`: `f7` **`17.594 ms/st` (`259.83 t/s`, `-0.402`, `2.76×` vs `02f`)** | **`f15` `30.862 ms/st` (`188.52 t/s`, `-4.653 ms / 1.151×`, `2.40×` vs `02f`)**
- **Certified `2×RTX 3090 (sm_86, TP=2)` Scorecard (`20/20 full_graph`, **`69/69` iters faster**, `0/384`+`0/64`+`0/16` diffs, **`nonzero_d2h=0`**, delta vs `lib_e9fbff330.so`):**
  - **`UD-IQ1_S`:** `M=1` **`7.197 ms/tok` (`138.94 t/s`, PASS `≤7.25`)** | `PF595` **`173.36 ms` (`3,432.2 t/s`, `-6.18`)** | **`PF16K` `4,959.95 ms` (`3,526.2 t/s`, `-491.25 ms, 1.099×`!!)** | **`f7` `15.865 ms/tx` (`230.52 t/s`, `-1.146`)** | **`f15` `24.255 ms/tx` (`168.42 t/s`, `-1.451`)** | **`dyn15` `14.788 ms/tx` (`244.97 t/s`, `-1.084`)**.
  - **`UD-IQ1_M`:** `M=1` **`7.350 ms/tok` (`136.06 t/s`, PASS `≤7.45`)** | `PF595` **`175.75 ms` (`3,385.5 t/s`, `-7.03`)** | **`f7` `15.927 ms/tx` (`267.90 t/s`, `-1.191`)** | **`f15` `24.348 ms/tx` (`202.20 t/s`, `-1.484`)** | **`dyn15` `14.421 ms/tx` (`263.65 t/s`, `-1.106`)**.
- **Active follow-up wave:** Closing the remaining `9.2–11.0 ms` `4×MI50 PF595` gap on `UD-IQ1_M`/`UD-IQ1_S` (`QSA Pre Overlay-A` + `GDN C2 192/180` + `GDN_WY`/`HCFFN` subphase audit) and parallel `2×RTX 3090` `PF595` (`173→138 ms`) + `GV_HCFFN P3-M6` (`P2a ShGU32` split + `P3a` gap).

---

## 8. Batch 19 (`Tracks 58–61`) Dual-GPU Empirical Verification, Live QFN `λ_h(t)` Spectrum & Hardware Floor Proofs (`llaminar@3628f0719`, `2026-12-09 11:16Z`)

Direct empirical verification of **Batch 19 (Tracks 58–61, `ml-research@bc1aeeb`)** on **AMD Instinct MI50 (`gfx906`, `60 CUs`, `16 KiB` L1D, confirmed `8 MiB` L2 via `rocminfo`)** and **NVIDIA GeForce RTX 3090 (`sm_86`, `82 SMs`, `128 KiB` L1D, `6 MiB` L2)** against `Llaminar/llaminar` `3628f0719`. All benchmarked candidates preserved `0B` register spills and strict `0`-diff-bit (`memcmp == 0`) parity where applicable.

### 8.1 Track 58 (`QFNIndexerDynamicRefineAndL2Cache.lean`) — Dual-GPU MI50 & RTX 3090 Verification

- **Pre-Check (Already Shipped):** `emitPoolQ8Record` (`src/v2/kernels/qwen4exp/QwenSparseGPU.cuh:176-221`) **already** computes and stores the exact outward-rounded residual `‖e_k‖₂` (`residual_l2_hi`) inside the `136 B` `QwenSparsePoolQ8Record` (not the `√3×` box diagonal). Both `1,024`-bin rotated (ROCm) and `2,048`-bin dual-cutoff (CUDA) histograms plus `dyn_tL` and `DefIn` bypass are already shipped.
- **Track 58A-(a) — Descending-`hi` Bucket Visiting + Live `dyn_tL` Suffix Stop → `NO-GO` (ROCm & CUDA):**
  - **MI50 `GPU[1]` (`64K, M=512`, `screen16x64 = 465.4 µs/L = 5.59 ms/12L`):**
    - `qfn_cal_unif` (`def=162, ref=927`): `m0_ship [0-DIFF]` **`568.2 µs/L (6.82 ms/12L)`** | `m1_fp32cut` `570.2 (+0.02 ms)` | `m2_2band_desc` `601.3 (+0.40 ms, 0.945×)` | `m3_bkt64_b128` (`ref 927→628`, `skip=316`, occ `3→2`) **`717.8 (+1.80 ms/12L, 0.792×)`** | `m4_bkt64_b64` `810.6 (+2.91 ms)`.
    - `qfn_cal_recency` (`ref=1,109`): `m0 568.5` → `m2 612.8 (+0.53 ms)` | `m3 (skip=294)` **`765.6 (+2.37 ms/12L)`**.
    - `uncorr_gauss` (`ref=826`): `m0 549.4` → `m2 589.1 (+0.48 ms)` | `m3 (skip=257)` **`725.8 (+2.12 ms/12L)`**.
    - `high_amb_spike` (`ref=1,907`): `m0 783.7` → `m2 [0-DIFF] 745.8 (-0.46 ms)` | `m3 943.1 (+1.91 ms)`.
    - *Root cause:* All `927` FP32 refinements cost only `~184 µs/L (2.21 ms/12L)`; skipping `~33%` caps ideal zero-overhead savings at `~-0.72 ms/12L`, swamped by global scatter/gather, extra compactions, `3→2` occupancy drop, and bitonic sorting.
  - **RTX 3090 `GPU 0` (`64K, M=512`, `screenImma32x64 = 108.5–113.7 µs/L = 1.30–1.36 ms/12L`):**
    - `qfn_cal_unif` (`ref=913`): `m0_ship` **`400.4 µs/L (4.80 ms/12L)`** | `m1` `399.4 (-0.01 ms)` | `m2` `429.1 (+0.34 ms)` | `m3_bkt64_b128 [0-DIFF]` (`skip=116`) `374.8 (-0.31 ms/12L, 1.068×)` | `m4` `403.5 (+0.04 ms)`.
    - `qfn_cal_recency` (`ref=1,099`): `m0 398.3` → `m3 (skip=356)` `389.1 (-0.11 ms/12L)`; `uncorr_gauss`: `364.5` → `360.4 (-0.05 ms/12L)`.
    - *Long-context reversal:* `m3` flips to **regression** at `131K` (`508.9 → 516.1 µs/L, +0.09 ms/12L`) and `262K` (`711.7 → 801.7 µs/L`, **`+1.08 ms/12L`**).
- **Track 58A-(b) — Unanimous 16-Lane 4-Head Early Exit (`m=1,2,3` w/ `γ₁₄`) → Provably `NO-GO` (ROCm & CUDA):**
  - Measured **impossible zero-cost, zero-storage oracles** (`m5_oracle_1head`: skips 75% of all dots `h=1..3`; `m6_oracle_2head`: skips 50%):
    - **MI50 (`64K, M=512`):** `m5_oracle_1head = -0.43..-0.74 ms/12L` (`568.2 → 511.8 µs/L, 1.110×`); `m6_oracle_2head = -0.30..-0.40 ms/12L`. Realistic `~18%` dot skip caps at **`≤ -0.17 ms/12L`**.
    - **RTX 3090 (`64K, M=512`):** `m5_oracle_1head = -1.06..-1.28 ms/12L` (`400.4 → 294.9 µs/L, 1.358×`); `m6_oracle_2head = -0.79..-0.97 ms/12L`. Realistic `~18%` dot skip caps at **`≤ -0.31 ms/12L`**.
  - *Hardware confirmation of Track 58's own roofline (`max(L, mD+C) ≈ L`):* the `512 B` FP32 key load is shared across all 4 heads, and storing/reading 4 per-head upper bounds (`+67 MB` at `64K`) or re-reading Q8 keys costs `+0.9..1.5 ms/12L` — strictly net-negative on both GPUs.
- **Track 58B — `128K–262K` L2 Key-Spill Cliff & Joint `Q8+FP32` Key Striping → `NO-GO` through `262K`:**

| Context (`M=512`) | FP32 Keys | MI50 `Screen` (`µs/L`, L2 hit) | MI50 `Refine` (`qfn_cal` / `uncorr`, L2 hit) | MI50 `12L` Total | RTX 3090 `Screen` (`µs/L`) | RTX 3090 `Refine` (`qfn_cal` / `uncorr`) | RTX 3090 `12L` Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`16K`** | `2.1 MiB` | `169.9` (`67.9%`) | `357.8 / 343.7` (`85.1% / 88.5%`) | `6.72 / 6.54 ms` | `41.0` | `267.3 / 249.9` | `3.85 / 3.64 ms` |
| **`32K`** | `4.1 MiB` | `279.5` | `450.4 / 433.4` | `9.15 / 8.96 ms` | `64.5` | `317.4 / 301.1` | `4.73 / 4.52 ms` |
| **`64K`** | `8.1 MiB` | `533.0` (`54.6%`) | `569.6 / 549.3` (`68.8% / 57.3%`) | `13.62 / 13.37 ms` | `109.6` | `389.1 / 363.5` | `6.13 / 5.82 ms` |
| **`131K`** | `16.1 MiB` | `908.0` (`21.7%`) | `805.4 / 768.0` (`53.8% / 33.3%`) | `20.95 / 20.28 ms` | `205.8` | `508.9 / 477.2` | `8.72 / 8.34 ms` |
| **`262K`** | `32.1 MiB` | `1,724.3` (`9.3%`) | `1,193.3 / 1,147.7` (`40.9% / 14.8%`) | `35.40 / 34.89 ms` | `399.4` | `711.7 / 679.9` | `13.48 / 13.09 ms` |

  - **Zero wall-clock L2 cliff through `262K` on either GPU:** `Screen` is already K-chunk tiled (`ns/pool` actually drops `40.2 → 26.3` MI50, `9.7 → 6.08` RTX 3090) and `~85%` VALU/LDS-bound; `Refine` scales sublinearly (`3.33×` MI50 / `2.66×` RTX 3090 across `16×` context). Even as L2 hit drops `88.5% → 14.8%` at `262K`, extra FP32-key HBM reads hide behind `269 MB` `p.scores` streaming (`uncorr_gauss` stays slightly faster than `qfn_cal_unif`). Joint `w=8,192` striping (`S=6..8`) still materializes `16.8 MB > L2` of `p.scores` per stripe while multiplying `Refine` passes `6–8×` plus summary merges (`~+400–600 µs/L`).
  - *(Adjacent MI50 `0-ULP` cleanup probed & held sub-bar: `Swz7_BCF` bank-conflict-free `sQ+sK` + `R4_rot_u4_2048` saves `-0.50 ms` @16K, `-0.73 ms` @64K [`-1.54 ms` PoT `cap=16384`], `-1.08 ms` @131K, `-1.92 ms` @262K.)*

### 8.2 Track 59 (`QFNLongContextL2SchedulingAndAQ8.lean`) — Contiguous CTA Audit & Opt-In Hybrid KV

- **Track 59A (Contiguous-Request Passive-L2 CTA Scheduling) → Already Satisfied:** Both `ROCmQwenSparseAttention.hip:924-959` (`dim3(numKvGroups, persRows)`, `W=240` contiguous rows) and `CUDAQwenSparseAttention.cu:919-924` execute a single request's `QwenSparseReplay` contiguously whole-request-at-a-time (`0` cross-request round-robin interleaving).
- **Track 59B (Opt-In `AQ8` `524 B` & Split `RoPE-64 FP16 + NoPE-192 INT8` `592 B`) → Held (Opt-In Quantized KV Only):** Excluded from default bit-exact FP16 KV (per Track 59's own `0x3e800000 → 0` bit-identity obstruction); reserved for future explicit opt-in `131K–262K` / `B ≥ 2` quantized-KV mode certified via PyTorch/HF Frozen-History Full-Vocab KLD.

### 8.3 Track 60 (`GDNDeferredWYAndWaveTailScheduling.lean`) — Dual-GPU MI50 & RTX 3090 Verification

- **Track 60B (`3:1` Shared-`K` `Q/K` Gram Fusion, QFN `H_k=16, H_v=48`) → ALREADY SHIPPED on BOTH Backends; In-CTA Fusion Rejected (`NO-GO`):**
  - **ROCm MI50 `GPU[0]` (`ROCmRetainedPrefillGDNCommon.hip.inc` `phase6a0WYGram`):** Already shares `3:1` `Q/K` Gram (`nk * nc * 3` tasks):
    - `TP=4 M=512`: `P6a0_unshared 46.72` → **`P6a0_shipped 23.68 µs/L (0.852 ms/36L, 27.28 ms @16K, 1.97× — -0.829 ms/36L / -26.54 ms @16K ALREADY BANKED)`** (`P6a1 = 2.903 ms`, `P6b = 5.898 ms`, `FULL_WY = 9.141 ms/36L`).
    - `TP=1 M=512`: `145.76` → **`51.68 µs/L (1.860 ms/36L, 2.82× — -3.387 ms/36L / -108.38 ms @16K ALREADY BANKED)`**.
    - In-CTA `ProtoA_Fused3to1_P6a` (`0-ULP`, `0B` spills, `38 KB` LDS → `1 CTA/CU`, `133` VGPR): **`212.64` vs `104.32 µs/L` → `+3.900 ms/36L (+124.78 ms @16K)` REGRESSION at TP=4** (`+12.851 ms/36L` at TP=1).
  - **CUDA RTX 3090 `GPU 0` (`CUDARetainedPrefillGDN.cuh:831-944` `dedup_qk`):** Already shares `3:1` `Q/K` Gram into L2-hot `attn_output` (`%globaltimer` X-ray matches `nsys` `49.45 ms` within `<0.4%`):
    - `P6a_0_dedupQK` is only **`10.53 µs/L (0.379 ms/36L, 1.0%)` at `M=512`** and **`7.17 µs/L (0.258 ms/36L)` at `M=83`** (`P4_QKV+Z||AB = 15.45 ms`, `P6b_WYStateOut = 4.11 ms`, `P6a_WYPrep = 2.60 ms`).
    - Standalone `0-ULP` `0B`-spill lab (`22.8 KiB <= 48 KiB` SMEM): `TP=2` in-CTA `V2a_InCTA3to1` **regressed `+12.29 µs/L (+0.442 ms/36L, +14.16 ms @16K)` at `M=512`** and **`+48.13 µs/L (+1.733 ms/36L)` at `M=83`** (serializing 3 distinct `(λ, β)` passes on `64`/`16` CTAs starves `18`/`66` SMs vs `192`/`48` tasks). `V3_DedupQK+FastLinv` (`4×`-ILP `0-ULP` `L_inv`) gains only `-0.111 ms` `C1` / `-0.037 ms` `C2`. *(Side note: `P6b_WYStateOut` `96`-slice tail on TP=2 has `~-1.1..-1.3 ms PF595 / ~-35..-40 ms PF16K` long-context potential.)*
- **Track 60A (`Prefill_GDN C2 M=83`, `192/180` `k=2..4` Subtile Split) → `NO-GO` (MI50):**
  - Only `P4` (`Q6_K` & `Q5+Q6` `32×64K2`: `120+72=192` tiles) hits `192/180` (`ab` already packs on idle CTAs `12..179`).
  - Measured `180` vs `192` actual wave-2 waste: **`Q6_K` (`UD-IQ4_XS`): `~0.00 ms` (`-0.076 ms`)** (the 12 tail tiles cover only 19 live rows `m=64..82`!); **`Q5+Q6` (`UD-IQ1_M/S`): `0.594 ms/36L`** (`16.51 µs/L`).
  - All `0-ULP` N-subtile splits **regressed** (halved coalescing/B-reuse): `Q6_K P4 k=2 (32×32) +0.939 ms/36L (0.86×)`, `k=4 (32×16) +3.640 ms (0.62×)`, `Q8_0 P4 k=2 +1.428 ms (0.73×)`, `Q8_0 P7 k=2 +0.703 ms (0.70×)`. K-split (`sk=2..4`, non-`0-ULP`) nets `≤ ~0.1 ms` after split-K reduce+barrier.
- **Track 60C (`GDNRestore` + Snapshot-Write in `f7`/`f15`) → Definitive `NO-GO` (ROCm & CUDA):**
  - **ROCm `4×MI50`:** Shipped `rocm_gdn_dense_compact_accepted_prefix_batched_vector4` takes only **`89.4–92.0 µs/step`** (`+6.9 µs` publish) in `rocprofv3`; cold-L2 `56.62 MB` R+W takes `96.3 µs (a=0, 588 GB/s)` to `109.8 µs (a=7, 544 GB/s)` (all 7 serial rank-1 replays add only `+13.4 µs = 1.9 µs/replay`!). In-kernel `GDNCompact{8,16}Fast` snapshot-write (`36L` captured graph): `cp0` is hidden on idle waves `12..15` (`-12.0 µs`), Leaf-Store Elimination suppresses `cp_final`, leaving `TOTAL_SNAP = +53.0 µs (f7)` / `+86.6 µs (f15)`. Subtracting the irreducible `28.31 MB` final state write leaves **`≤ 0.10–0.15 ms/step`** removable headroom under strict `0-ULP` (where WY-commit is excluded by Track 60's `1-ULP` witness).
  - **CUDA `2×RTX 3090`:** Landed 1-launch `cudaGroupedVerifierGDNRestoreBatchedKernel` (`dda44061c`) takes only **`151.3 µs/tx (f7)` / `152.7 µs/tx (f15)`** against the `142–150 µs/tx` pure GDDR6X byte floor (`113.25 MB` `S` R+W + `4.42 MB` conv + deltas → **`94–99%` GDDR6X roofline, `~820+ GB/s`**!). In-kernel `GV_GDN` snapshot probe: `compactDelta` (`0.20 MB/L`, skipping `1.57 MB/L` full `S` write-back) is **`-0.037 ms/tx` faster at `M=8`** and `+0.037 ms/tx` at `M=16` → **`≤ 0.04 ms/tx`** total removable ceiling.

### 8.4 Track 61B (`GDNMultiLayerL2BypassAndStatePrecision.lean`) — Live Trained-QFN `λ_h(t)` Spectrum & State R+W Ceiling (`Hard NO-GO`)

- **Real Live Trained-QFN `λ_h(t)` Decay Spectrum** (`UD-Q4_K_XL` `prompt595.txt`, `LLAMINAR_STAGE_DUMP_TYPES=GDN_RECURRENCE`: **`595` tokens × `36L` × `48` value heads = `1,028,160` live samples**; static FP32 `ssm_a` & `dt_bias` verified byte-identical between `UD-Q4_K_XL` and `UD-IQ1_S`):
  - **All `1,028,160` live samples:** `min = 0.0000`, `p10 = 0.1719`, `p50 = 0.9745`, `p90 = 0.9999`, `max = 1.0000` | `≤ 0.5`: `16.51%` | `≤ 0.9`: `34.51%` | `≥ 0.99`: `40.18%` | `≥ 0.999`: `21.03%`.
  - **Per-head median (`1,728` heads):** `p10 = 0.1724`, `p50 = 0.9766`, `p90 = 0.9999` | `≤ 0.5`: `266 (15.4%)` | `≤ 0.9`: `560 (32.4%)` | `≥ 0.99`: `703 (40.7%)` | `≥ 0.999`: `366 (21.2%)` (`W_{1e-4}` horizon: `p10 = 5.2`, `p50 = 389.4`, `p90 = 84,594` tokens; `46.9% ≥ 512`).
  - **Per-head worst-case max over `595` tokens (`1,728` heads):** `≤ 0.9`: `195 (11.3%)` | **`≥ 0.99`: `1,234 (71.4%)`** | **`≥ 0.999`: `744 (43.1%)`**. Strongly depth-bimodal (`L0`: `33/48 ≤ 0.9`; post-QSA `L16`/`L32`: `33/48 ≥ 0.99`, `13–16/48 ≥ 0.999`).
- **MI50 `36L` TP=4 FP32 State R+W Ceiling (`56.62 MB`, `12` heads/GPU):**
  - Standalone `36L` FP32 state R+W (`12/12` heads): **`0.120 ms` (`119.84 µs`, `472.5 GB/s`)**; fused `M=1` recurrence: **`0.084 ms` (`675 GB/s`)** cold vs `0.069 ms` L2-hot (`HBM_state_RW = 0.015 ms`); `f7`/`f15` `P6a` HBM state-read delta vs L2-hot: **`0.004 ms` (`3.52 µs`)**.
  - **Verdict (`Hard NO-GO`):** Both high slow-head share (`71.4%` worst-case `≥ 0.99`) and tiny total HBM state cost (`0.084–0.120 ms/step`) leave zero economical payoff for lossy state quantization on TP=4.

### 8.5 Empirical Hardware Floor Proofs (`2×RTX 3090`) & `4×MI50` `Q2_0` 1-ULP MoE Router Cascade Discovery

- **`2×RTX 3090` MTP `f15` Silicon Floor (`nsys`, `UD-IQ1_S`, `24.22 ms/tx` total):** `48L GV_HCFFN = 7.586 ms/tx` (`158.0 µs/L`, `~670 GB/s` DRAM floor; real moderate-skew `158 µs/L` vs synthetic uniform `204 µs/L` caused `P3-M6` `-10..-15 µs/L` X-ray wins to compress to `-0.135 / -0.159 ms/tx` E2E — stopped cleanly) + `LMHead Q6_K = 4.647 ms` (`98.8%` peak) + `PeerPush = 4.331 ms` (PCIe4 PXB wire floor) + `15× M1 draft = 3.585 ms` + `36L GV_GDN = 3.412 ms` + `12L QSA = 1.150 ms`.
- **`2×RTX 3090` `PF595` `350W` TDP Boost-Clock Floor (`nsys`, `UD-IQ1_M`, `172.6 ms`):** `GDN<9> = 49.45 ms (28.0%)` + `HCFFN = 77.09 ms (43.8%)` + `PeerPush = 24.34 ms (14.1%` PCIe wire) + `QSA/Attn/PLE = 20.18 ms`. Sustained `175 ms` all-layer execution hits the `350W` TDP boost-clock wall: `-9.5 ms` of verified `0-ULP` cold microbench wins (`PF-M3v4`) compressed to **`-1.71 ms` (`UD-IQ1_S`, `172.04 ms`) / `-2.31 ms` (`UD-IQ1_M`, `172.84 ms`)** E2E — true DRAM-byte cuts transferred (`-2.25 ms`), while stall-hiding gains were clawed back by boost-clock throttling.
- **`4×MI50` `Q2_0` Double-Penalty & 1-ULP `fmaf` MoE Router Cascade Discovery:**
  - Root-caused `100%` of the remaining `+16–17 ms` `UD-IQ1_M/S` vs `UD-IQ4_XS` `PF595` gap: raw GGUF `Q2_0` `64`-elem source-block alignment forced `Fr=640` onto unequal `[128, 128, 192, 192]` (`bpr = 4, 6`) on `46–48/48` layers, creating both a `+20%` `Fr=192` AllReduce straggler AND dropping all 4 GPUs out of `ROCmRetainedPrefillHCFFN` `DualOut` (`bpr == 5` guard).
  - Generalizing `DualOut` to `bpr <= 6` uncovered a **latent `fmaf` vs `mul+add` 1-ULP MoE router cascade**: on `UD-IQ4_XS` (`2` `Q2_0` layers, `512` experts, top-10 hard routing across `48L`), a single 1-ULP `fmaf` difference in `DualOut<26>` produced **`max_KL = 0.155` (`15.5%`), `max|dL| = 1.641`** despite `0/64` greedy token diffs (and collapsed `UD-IQ1_S` into a `<|im_start|>` loop). Switching that single line to exact `device_fp32_contract` `mul+add` (`0060b0fc9`, entering `verifier`) restored **`mean_KL = 0.000e+00, max_KL = 0.000e+00, max|dL| = 0.000e+00`** across all `16/16` rows (`3.97M` logits) while self-gating **`UD-IQ1_M 253.01 → 239.93 ms (-13.08 ms)`** and **`UD-IQ1_S 252.45 → 239.46 ms (-12.99 ms)`** (`0/64` diffs, `152/152` dual-arch `0B` spills).

---

## 9. Full-Model Live-Inference Numerical Anatomy of Trained `Qwen3.8-Flash-Next` (`UD-Q4_K_XL`, All 48 Layers × 658 Tokens, `2026-12-09 11:45Z`)

> **Machine-Readable Companion Dataset:** [`docs/qfn_live_numerical_profile_q4kxl.json`](./qfn_live_numerical_profile_q4kxl.json) (`1.63 MB`, schema `qfn.live_numerical_profile.v1`) contains all per-layer (`L0..L47` + `FINAL_NORM` + `LM_HEAD` + static `MTP blk.48`), per-HC-site (`96` sites), per-head SVD (`1,728` matrices), and prefill-vs-decode summary statistics. Research agents should load this JSON directly when formulating or falsifying theorems rather than assuming synthetic Gaussian, scalar-mHC, or uniform-rank models.

**Capture & Cross-Verification Protocol:** Single unsplit CPU FP32 reference capture (`UD-Q4_K_XL`, `prompt595.txt` = `595` prefill tokens + `63` autoregressive greedy `M=1` decode steps = `658` tokens / `64` `LM_HEAD` predictions; `LLAMINAR_QFN_RETAINED_CPU_MEGAKERNELS=0`, `0` NaN/Inf). Independent cross-verification:
- GDN exact FP64 replay vs dumped `GDN_RECURRENCE/output` across all `36L × 48 heads × 658 tokens`: **`max_abs_err = 5.960e-7`**, **`max_rel_l2 = 3.260e-7`**.
- `RESIDUAL_WRITE/block` vs branch output (`gdn_out_proj` / `wo_proj` / `MoE combined_output`) and `FINAL_NORM` vs `LM_HEAD/hidden_states`: **`0.0` max diff**.
- Exact FP64 `x @ W_router.T` vs dumped CPU FP32 top-10 experts: `99.93%` PF / `99.90%` DEC exact match (the `0.07–0.10%` diff is itself caused by the sub-`1e-5` boundary margins quantified in `§9.3`).

### 9.1 Exact Architectural Ground Truth (Preventing False Model Assumptions)

Before stating any theorem on QFN's residual or PLE structure, note three exact architectural facts verified directly against trained GGUF weights and live execution:
1. **Exact Dimensions:** $K = 4$ HyperConnection (Generalized-Residual) streams × **$d = 2560$** (flattened width `10,240`), `48` layers (`36` GDN + `12` QSA at `L3, 7, 11, ..., 47`), `512` routed MoE experts (`top-10` active) + `1` gated shared expert per layer, `16` GDN key heads / `48` GDN value heads (`d_k = d_v = 128`), `248,320` vocabulary.
2. **Exact Generalized-Residual Equations (`M_l ≡ I_4` Identity Theorem):** QFN has **NO $4 \times 4$ cross-stream trunk mixing matrix** (unlike scalar mHC). Trunk propagation is strictly identity-mixed across streams:
   $$H_{\ell+1,b}(t) = H_{\ell,b}(t) + w_{\text{post},\ell}(t)[b]\,\Delta h_\ell(t), \quad b \in \{0,1,2,3\}$$
   Therefore, linearly $M_\ell \equiv I_4$ identically ($\rho(M_\ell)=1, \|M_\ell - I_4\|_F = 0$, Birkhoff/doubly-stochastic defect $= 0$, $\kappa(M_\ell) = 1$, negative entries $= 0$). Cross-stream coupling occurs *exclusively* through the branch read/write bottlenecks:
   - **Read (`w_pre`)** is a **per-channel dynamic rank-320 bottleneck** ($W_{\text{down}} \in \mathbb{R}^{320 \times 10240}$, $W_{\text{up}} \in \mathbb{R}^{10240 \times 320}$): $w_{\text{pre},\ell}(t)[b,c] = \frac{1}{4}\sigma\!\left(W_{\text{up}}\,\text{SiLU}(W_{\text{down}}\tilde{H}_\ell(t)/4)\right)_{b,c} \in (0, 0.25)$.
   - **Write (`w_post`)** is a **per-branch dynamic scalar gate** ($W_{\text{inj}} \in \mathbb{R}^{4 \times 10240}$): $w_{\text{post},\ell}(t)[b] = 2\sigma\!\left((W_{\text{inj}}\tilde{H}_\ell(t))[b]/4\right) \in (0, 2)$.
3. **Per-Layer Embeddings (`PLE`) Only at Layer 1:** `qwen4exp.ple.layers = [1]` — PLE executes **once**, between `L0_ffn` and `L1_attn` (NOT across all 48 layers).

### 9.2 HyperConnections (`K = 4`), Post-Projection Residuals, Persistent Outliers & PLE (`96` Sites)

#### 4-Stream HC State Matrix $H_\ell \in \mathbb{R}^{4 \times 2560}$ Across Depth (`595` PF / `63` DEC)

| Site | PF Stream L2 `[b0, b1, b2, b3]` | `max/min` | Normalized SVs `[σ1..σ4]` | PF `erank` | `srank` | `top1` | `top2` | `κ = σ1/σ4` | PF `offcos` | DEC `erank / offcos` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `H0_expand` | `[0.2, 0.2, 0.2, 0.2]` | `1.00` | `[1.00, 0.00, 0.00, 0.00]` | `1.00` | `1.00` | `1.000` | `1.000` | `∞` | `+1.000` | `1.00 / +1.000` |
| `L00_ffn` | `[0.2, 0.2, 0.7, 0.2]` | `3.74` | `[1.00, 0.42, 0.00, 0.00]` | `1.52` | `1.18` | `0.851` | `1.000` | `∞` | `+0.679` | `1.50 / +0.661` |
| `L01_attn` (post-PLE) | `[0.2, 0.6, 1.7, 0.3]` | `8.47` | `[1.00, 0.34, 0.13, 0.04]` | `1.50` | `1.18` | `0.868` | `0.984` | `28.9` | `+0.430` | `1.23 / +0.502` |
| `L03_attn` | `[0.2, 0.6, 2.1, 0.6]` | `9.98` | `[1.00, 0.32, 0.20, 0.08]` | `1.63` | `1.18` | `0.861` | `0.957` | `12.9` | `+0.258` | `1.35 / +0.311` |
| `L15_attn` | `[1.1, 1.0, 2.1, 2.6]` | `3.30` | `[1.00, 0.76, 0.37, 0.22]` | `2.66` | `1.78` | `0.568` | `0.891` | `5.0` | `+0.257` | `2.54 / +0.282` |
| `L23_attn` | `[1.6, 2.0, 3.0, 3.2]` | `2.21` | `[1.00, 0.78, 0.44, 0.32]` | `2.95` | `1.91` | `0.528` | `0.844` | `3.3` | `+0.191` | `2.76 / +0.204` |
| **`L31_ffn` (Peak)** | `[3.5, 2.7, 3.0, 4.0]` | **`1.63`** | **`[1.00, 0.68, 0.58, 0.34]`** | **`3.17`** | **`1.92`** | **`0.523`** | **`0.762`** | **`2.9`** | **`+0.169`** | **`3.11 / +0.177`** |
| `L43_attn` | `[21.4, 18.2, 2.9, 10.1]` | `7.80` | `[1.00, 0.51, 0.30, 0.11]` | `2.15` | `1.37` | `0.732` | `0.924` | `9.3` | `+0.242` | `2.23 / +0.241` |
| `L47_ffn` | `[35.4, 55.6, 7.7, 15.1]` | `7.40` | `[1.00, 0.44, 0.18, 0.08]` | `1.81` | `1.24` | `0.807` | `0.967` | `12.5` | `+0.565` | `1.80 / +0.556` |
| `H48_post_L47` | `[34.9, 54.8, 8.0, 14.5]` | `7.07` | `[1.00, 0.46, 0.20, 0.09]` | `1.86` | `1.26` | `0.795` | `0.962` | `11.6` | `+0.487` | `1.82 / +0.506` |

- **Bell-Curve Stream Specialization & Orthogonal Stream `b2`:** Stream effective rank rises `1.00 → 3.17` (`L31_ffn`, near-4-way independence, `κ = 2.9`) before re-converging `3.17 → 1.81` in `L39..L47` as `b0, b1` surge `10–20×`. Across `L15..L43`, **Stream `b2` is orthogonal/anti-correlated to `{b0, b1, b3}`** (`L31_attn` cosine: `b0-b1=+0.502, b1-b3=+0.670, b0-b3=+0.322`, vs **`b2-{b0,b1,b3} = [-0.103, -0.087, -0.120]`**). Sink token `t = 0` diverges sharply in mid-layers (`b0` `3–5×` body, `erank 1.72..1.97` vs `2.67..3.08`).
- **Dynamic, 1-Stream-Sparse HC Operators (`96` sites):**
  - `w_pre`: genuinely input-dynamic (`g_logit_dyn_relL2 = 0.441 PF / 0.442 DEC [0.21..0.68]`, `sig_dyn_relL2 = 0.252 / 0.258`), strong branch (`br_std = 0.260`) and channel (`ch_std = 0.200`) selectivity; static `hc_down/up` weights are high-rank (`erank 141..251 / 320` down, `109..181 / 320` up — **refuting naive static-HC or ultra-low-rank HC-gate approximations**).
  - `w_post`: **`sum(w_post) = 1.345 PF / 1.376 DEC [0.04..5.69]`** (NOT `4.0`), strongly **1-stream sparse** on attention (`69–74%` of write weight into 1 dominant stream, e.g. `L03_attn = [0.005, 0.000, 0.001, 0.077]`, `L31_attn = [0.615, 0.007, 0.000, 0.003]`), while `MoE` boosts `sum(w_post) = 2.03` (`3.1×` attn) to compensate `8×` smaller raw `‖Δh‖`. Dynamic across tokens (`wp_dyn_relL2 = 0.273 / 0.290`). Effective signed rank-1 coupling $J_{\text{eff}} = I_4 + \alpha_s w_{\text{post}}\bar{w}_{\text{pre}}^\top$ stays near-identity (`ρ = 1.0026 [max 1.073]`, `‖J - I‖_F = 0.0045`, `κ = 1.0044`).

#### Post-Projection Residual Geometry, Persistent Super-Channels & Quantization Floors (`PF / DEC`)

| Family (`N` L) | `‖Δh‖ / ‖h_read‖` | `‖w_post·Δh‖ / ‖H‖` | `cos(h_read, Δh)` | Crest (mean / max) | Excess Kurt (mean / max) | `E_top1 / top8 / top32` | `FP16` dB (`ovf`) | `BF16` dB | `Q8_0` dB (mean / min) | `INT8` dB (mean / min) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`GDN_o_proj` (36L)** | `0.184 / 0.179` | **`0.286`** | `-0.007 / -0.029` | `6.49 / 39.3` | `3.4 / 939` | `1.9% / 7.2% / 16.7%` | `73.7 (0)` | `55.6` | **`44.1 / 38.5`** (`0.63%`) | `37.1 / 21.0` (`1.47%`) |
| **`QSA_o_proj` (12L)** | `0.265 / 0.282` | **`0.168`** | **`-0.203 / -0.193`** | `5.88 / 13.6` | `2.6 / 18` | `1.4% / 6.8% / 17.1%` | `73.7 (0)` | `55.6` | **`44.1 / 41.0`** (`0.63%`) | `37.7 / 30.2` (`1.34%`) |
| **`MoE_FFN` (48L)** | `0.033 / 0.033` | **`0.202`** | `+0.083 / +0.068` | `4.75 / 38.1` | `0.9 / 819` | `1.0% / 4.6% / 12.3%` | `73.7 (0)` | `55.6` | **`45.0 / 40.0`** (`0.57%`) | `39.7 / 21.1` (`1.08%`) |
| **`FINAL_NORM` (1L)** | — | — | — | **`15.1 / 36.2`** | **`47.5 / 67.1`** | **`9.9–11.9% / 24.7–32.0%`** | `73.7 (0)` | `55.6` | **`42.1 / 41.5`** | **`29.7 / 28.6`** |

- **Step-Size Regulation & Branch Alignment:** Despite an `8×` gap in raw `‖Δh‖ / ‖h_read‖`, `w_post` regulates trunk-relative step size tightly to `0.17–0.29` across all 3 families. **`QSA_o_proj` is systematically anti-aligned (`cos = -0.20`)** (residual cancellation/error-correction), vs orthogonal `GDN` (`-0.01`) and positively aligned `MoE` (`+0.08`).
- **PLE (`L1`) Super-Channel Seeding & Symmetry Breaking:** `‖PLE‖ / ‖H‖ = 0.486 PF / 0.375 DEC`, `93–100%` dominated by `ple_conv1d` (`tap_rms = [0.0028, 0.0029, 0.0037, 0.0381]` -> `98%` energy on current token `t = 0`), while `ple_gate` contributes only `0.035 / 0.024`. PLE is **hyper-spiky (`crest = 38.8 / 48.5 [max 54.5]`, `excess kurtosis = 1,048 / 1,853 [max 2,451]`)**, concentrating **`59.2%` of energy in 8 of `10,240` channels** (`(b2,1682), (b2,579), (b2,36), (b2,268), (b1,192), (b1,788), (b0,728), (b1,951)`). This immediately breaks early-layer stream collapse (`erank 1.161 → 1.503`, `offcos +0.706 → +0.430`) and **seeds the persistent trunk super-channels (`192, 728, 951`)**: `Trunk_mean4` adjacent-layer top-16 Jaccard is **`0.681 PF / 0.658 DEC`**, with **`ch 951`** persisting in top-16 across `35–36/48` trunk, `25–28/36` GDN, `28–37/48` MoE, and `7–8/12` QSA layers (`FINAL_NORM` top-8: `[2187, 2190, 634, 490, 88, 723, 2028, 1027]`, `ch 2187` alone = `10.3–12.1%` energy).
- **Quantization Floors:** **Zero FP16 overflows** across all `96` sublayers × `658` tokens (`FP16 = 73.7 dB`, `BF16 = 55.6 dB`). Block-32 `Q8_0` (`44.1–45.0 dB`, `min 38.5 dB`) outperforms per-token `INT8` by `+5.3..+12.9 dB` mean and **`+17.5..+19.0 dB`** on spike tokens (`L44_attn` kurt `939`, `L26_ffn` kurt `819`, `PLE` `41.2 vs 24.1 dB`).

### 9.3 MoE Router Perturbation-Flip Theorem, Expert Locality (`MTP` Unions), Shared-vs-Routed & `LMHead` (`48L × 512` Experts)

- **Low-Rank Router Collapse (`48L` FP32 `[512, 2560]` + `MTP blk.48`):** Static router weights exhibit extreme stable-rank collapse (`srank = 2.12..5.15, p50 = 3.13`; `erank p50 = 58.9`; `κ p50 = 86.7`; `blk.48` mirrors this at `srank = 2.80, κ = 173.6`) with severe near-duplicate expert rows (**`pair_cos_max = 0.869..0.992, p50 = 0.964`**, `min ‖w_i - w_j‖_2 p50 = 0.272` vs median `1.017`).
- **Constant-Near-Zero Boundary Density & Closed-Form Linear Perturbation Flip Theorem:**
  - Across `28,560` PF and `3,024` DEC token-layers, the top-10/11 logit margin $\Delta_{10,11} = z_{(10)} - z_{(11)}$ is **PF/DEC invariant**: `p01 = 0.00063`, `p10 = 0.0063`, **`p50 = 0.0419 (PF) / 0.0435 (DEC)`**, `p90 = 0.144 / 0.155`, with fractions **`< 1e-4: 0.13–0.17%`, `< 1e-3: 1.52–1.61%`, `< 1e-2: 15.6–15.7%`, `< 1e-1: 79.2–80.5%`** — obeying a strictly constant density $f_\Delta(0^+) \approx 15.7\text{–}16.1$ near zero. (Raw pre-renorm top-10 softmax mass is only `16.7–18.8%`; renorm `w1 = 0.217`, `sum(w1..3) = 0.485`, `w10/w1 = 0.284`, `H/ln(10) = 0.947`.)
  - With $\mathbb{E}[\sigma_{\text{gap,unit}}] = \mathbb{E}[\|w_{e_{10}} - w_{e_{11}}\|\|x\|/\sqrt{2560}] = 0.5693$, isotropic relative residual perturbation $\epsilon = \|\delta x\|/\|x\|$ obeys (verified against `1.83M`-trial correlated Monte Carlo in $\mathbb{R}^{2560}$):
    $$P_{\text{flip},1L}(\epsilon) \approx \mathbf{3.568\,\epsilon}, \qquad P_{\text{flip},48L}(\epsilon) = 1 - (1 - 3.568\epsilon)^{48} \approx \mathbf{171.2\,\epsilon}$$
  - **Empirical 48L Token Flip Rate:** `ε = 1e-6 → 0.0026%`, `ε = 1e-5 → 0.147%`, **`ε = 1e-4 (FP16/BF16-scale) → 1.32% PF / 1.34% DEC`**, **`ε = 1e-3 → 16.0% PF / 15.4% DEC`**, `ε = 1e-2 → 83.5–85.7%`. This mathematically explains why the 1-ULP `DualOut<26> fmaf` difference in `§8.5` cascaded across 48 hard top-10 routers into `max_KL = 0.155`!
  - **Contrast Theorem vs `LMHead` (`248,320` vocab, `64` steps):** `LMHead` (`Q8_0`, `srank = 5.56, κ = 70.0`) has wide top-1/2 margins (`min = 0.097, p10 = 0.399, p50 = 2.659, p90 = 14.31`, `top-1 = 75.4%` mean / `87.2%` p50, `top-5 = 93.0%` mean / `99.35%` p50, `H p50 = 0.538 nats`), with isotropic 1-σ greedy-flip threshold **`min = 2.90e-2, p50 = 0.804`** (`adversarial min = 5.74e-4, p50 = 1.59e-2`). **The `48L` MoE router cascade is `~100–500×` more perturbation-sensitive than the terminal 248K-vocab `LMHead`!**

#### Expert Load Skew & `M`-Token Window Unique-Expert Unions (`512` Routed Experts, `top-10`)

- **Severe Load Skew & Temporal Locality:** PF (`595` tok): `Gini = 0.812 [0.66..0.92]`, `236.4 / 512 (46.2%)` dead experts, `top-10` experts take `30.0%` (`max 53.9%`) and `top-50` take `65.3%` of dispatches (`max/mean = 29.7×`). DEC (`63` tok): `Gini = 0.876`, `383.1 / 512` untouched, `top-50` take `77.1%` (`max/mean = 29.4×`). Consecutive-token Jaccard $|E_t \cap E_{t+1}|/|E_t \cup E_{t+1}| = \mathbf{0.262}$ (`p50 = 0.250, p90 = 0.539`) in both PF and DEC.

| Window $M$ | PF Unique Mean (`p50 / p90`) | DEC Unique Mean (`p50 / p90`) | i.i.d. Uniform Baseline | DEC Ratio vs i.i.d. | **Exact DEC Weight Reuse (`10M / \|U\|`)** |
|---:|---:|---:|---:|---:|---:|
| `2` | `16.29 (16 / 20)` | `16.22 (16 / 20)` | `19.80` | `0.819×` | `1.23×` |
| `4` | `26.59 (27 / 34)` | `25.37 (25 / 32)` | `38.84` | `0.653×` | `1.58×` |
| **`8` (`MTP f7`)** | `43.06 (43 / 57)` | **`40.17 (39 / 52)`** | `74.74` | **`0.537×`** | **`1.99×`** |
| **`16` (`MTP f15`)** | `67.29 (67 / 91)` | **`64.52 (62 / 86)`** | `138.57` | **`0.466×`** | **`2.48×`** |
| `32` | `98.44 (98 / 133)` | `97.06 (92 / 130)` | `239.64` | `0.405×` | `3.30×` |
| `63` | `133.06 (133 / 174)` | `128.85 (122 / 158)` | `364.23` | `0.354×` | **`4.89×`** |

- **Shared-vs-Routed Bookend U-Shape & Inter-Expert Orthogonality (`8` rep layers dequantized, `recon rel_L2 = 0.7–1.1%`):**
  - Body layers (`L1..L46`) are routed-dominated (`‖Shared_post‖ / ‖Routed‖ = 0.350 PF / 0.357 DEC`, `σ(g_sh) = 0.146`, near-orthogonal `cos = +0.06`), whereas **both boundary layers are strongly Shared-dominated**: **`L0` (`1.72 PF / 1.91 DEC`, `σ = 0.37–0.41`)** and **`L47` (`3.27 PF / 3.09 DEC`, `sh_pre/rt = 10.6×`, `cos = +0.34`)**.
  - On `L3..L40`, the 10 active routed experts are **nearly mutually orthogonal (`pair_cos = 0.014–0.043`)**, yielding `~2.4×` vector cancellation (`‖Σ w_e y_e‖ / Σ w_e ‖y_e‖ = 0.38–0.46`, near the independent $\sqrt{\sum w_e^2} \approx 0.37$ floor; higher alignment only at `L0 = 0.69` and `L47 = 0.48–0.51`).
  - Post-SwiGLU hidden activations are exact `50.0%` sign-symmetric (`20–30%` below `0.1·rms`), heavy-tailed in body layers (`kurt = 11–39`) collapsing to near-Gaussian at `L47` (`kurt = 2.0`), with `Q8_0` holding `39.4–42.7 dB` SNR everywhere.

### 9.4 GDN Recurrent State $S_{\ell,h}(t) \in \mathbb{R}^{128 \times 128}$ Spectral Anatomy (`36L × 48` Heads) & All-12-Layer QSA Conditioning

#### Exact FP64 SVD of All `1,728` GDN State Matrices (Stratified by Head Median $\lambda_h$)

| Regime (`N`, %) | Snap | `‖S‖_F` `p50/p90` | `srank` `p50/p90` | `erank` `p50/p90 (max)` | `r90` `p50/p90` | `r99` `p50/p90` | `r99.9` `p50/p90` | `σ4/σ1` | `σ16/σ1` | Rank-4 `d0` Ret. Err `p50/p90` | Rank-16 `d0` Ret. Err `p50/p90` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All** (`1,728`, 100%) | PF `t=595` | `0.549 / 1.514` | `1.13 / 1.71` | `1.80 / 4.90 (56.4)` | `2 / 7` | `8 / 29` | `21 / 61` | `0.109` | `0.021` | `11.7% / 52.0%` | `3.4% / 20.3%` |
| **Fast** (`λ<0.5`; `266`, 15.4%) | PF `t=595` | `0.504 / 1.491` | **`1.00 / 1.03`** | **`1.00 / 1.14 (2.0)`** | **`1 / 1`** | **`1 / 2`** | **`1 / 4`** | `0.0006` | `0.0000` | **`0.00% / 0.74%`** | **`0.00% / 0.00%`** |
| **Mid** (`0.5..0.99`; `758`, 43.9%) | PF `t=595` | `0.343 / 0.749` | `1.11 / 1.63` | `1.66 / 4.12 (18.3)` | `2 / 5` | `6 / 16` | `13 / 31` | `0.111` | `0.012` | `12.5% / 55.1%` | `1.9% / 16.2%` |
| **Slow** (`λ≥0.99`; `704`, 40.7%) | PF `t=595` | **`0.866 / 2.565`** | `1.25 / 1.95` | `2.58 / 6.54 (56.4)` | `3 / 11` | **`20 / 40`** | **`49 / 72`** | `0.140` | `0.043` | **`19.1% / 57.4%`** | **`7.6% / 28.2%`** |
| **All** (`1,728`) | DEC `t=658` | `0.626 / 1.515` | `1.14 / 1.72` | `1.82 / 4.68 (55.0)` | `2 / 6` | `8.5 / 24` | `19 / 51` | `0.113` | `0.021` | — | — |

- **Tri-Modal Spectral Stratification & `50–205×` `GATED_RMS_NORM` Amplification:** Aggregate `srank p50 = 1.13` masks an extreme split: fast heads (`15.4%`) are exact rank-1 (`r99 = 1`), whereas slow heads (`40.7%`) store heavy-tailed memory (`r99 = 20/40`, `r99.9 = 49/72`, `erank max = 56.4`). Queries probe sub-dominant singular directions (`‖S^T q‖ / (‖S‖_2 ‖q‖) p50 = 0.114 PF / 0.158 DEC`), so even rank-16 truncation causes `7.6% / 28.2%` slow-head retrieval error (`p90` tail exceeds Frobenius error by `1.16–1.39×`), which `GATED_RMS_NORM` then **amplifies `49.97×` median (`6.11×` at `L00` → `205.3×` at `L46`)** before `gdn_out_proj`!
- **Strong $\lambda$–$\beta$ Anti-Correlation (`r = -0.677 PF / -0.650 DEC`):**
  - Fast heads (`λ p50 = 0.102`): high write gain `β = 0.953`, huge step change `‖ΔS‖_F / ‖S‖_F = 0.800`, fresh writes (`‖v - (λS)^T k‖ / ‖v‖ = 0.969`).
  - Slow heads (`λ p50 = 0.9991`): small write gain `β = 0.184`, **quasi-stationary state (`‖ΔS‖_F / ‖S‖_F = 0.0278 PF / 0.0430 DEC`)**, and **`60–63%` DeltaNet write cancellation (`residual = 0.371 PF / 0.408 DEC`)**.
  - Adjacent key cosine is strongly positive (`cos(k_t, k_{t+1}) p50 = 0.553 PF / 0.525 DEC`, `19.2% > 0.8`, `8.3% > 0.9`).

#### All-12-Layer QSA (`L03..L47`) Output Gate, $W_O$ Null-Space Cancellation & Sink-$V$ Profile

| Layer | Pre-Gate `‖y‖_2` | Gate `σ(g)` `p50 (p10)` | `σ < 0.05 / > 0.9` | **`W_O` L2 Amp (`PF / DEC`)** | Sink `V` `t0/body` (`h0/h1`) | Post-`W_O` Crest / Kurt | `E_top32` / `J16` | `Q8_0` / `INT8` (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L03` | `25.30` | `0.186 (0.082)` | `2.1% / 0.0%` | **`0.770 / 0.771`** | `0.70 (0.73 / 0.68)` | `6.29 / 2.73` | `18.3% / 0.436` | `43.9 / 36.8` |
| `L07` | `50.76` | `0.205 (0.089)` | `1.9% / 0.0%` | `0.498 / 0.516` | `1.24 (1.37 / 1.14)` | `5.53 / 1.44` | `15.3% / 0.374` | `44.3 / 37.4` |
| `L11` | `40.82` | `0.243 (0.122)` | `0.3% / 0.0%` | `0.446 / 0.472` | `1.47 (1.87 / 1.12)` | `5.01 / 0.57` | `12.4% / 0.159` | `44.8 / 38.5` |
| `L15` | `44.78` | `0.319 (0.175)` | `0.1% / 0.0%` | `0.258 / 0.269` | `1.13 (1.26 / 1.05)` | `5.04 / 0.73` | `13.0% / 0.245` | `44.8 / 38.7` |
| `L19` | `41.43` | `0.249 (0.132)` | `0.3% / 0.0%` | `0.364 / 0.354` | `1.48 (1.21 / 1.96)` | `5.60 / 1.26` | `14.7% / 0.207` | `44.3 / 37.5` |
| `L23` | `44.51` | `0.227 (0.116)` | `1.1% / 0.0%` | `0.297 / 0.294` | `1.17 (1.34 / 1.04)` | `5.73 / 1.81` | `16.5% / 0.323` | `44.0 / 37.4` |
| `L27` | `44.27` | `0.267 (0.150)` | `0.1% / 0.0%` | `0.240 / 0.255` | **`2.71 (3.77 / 1.96)`** | `6.29 / 1.56` | `15.1% / 0.240` | `44.4 / 36.5` |
| `L31` | `42.16` | `0.326 (0.193)` | `0.1% / 0.0%` | **`0.189 / 0.195`** | `1.29 (1.41 / 1.22)` | `5.41 / 0.83` | `13.1% / 0.245` | `44.7 / 38.0` |
| `L35` | `30.62` | `0.236 (0.135)` | `0.2% / 0.0%` | `0.324 / 0.329` | `1.21 (1.05 / 1.53)` | `4.98 / 0.95` | `13.7% / 0.218` | `44.5 / 38.1` |
| `L39` | `42.66` | `0.208 (0.087)` | `2.6% / 0.0%` | `0.375 / 0.356` | `1.06 (1.06 / 1.06)` | `5.13 / 1.10` | `14.4% / 0.177` | `44.4 / 37.9` |
| `L43` | `36.98` | `0.359 (0.226)` | `0.0% / 0.0%` | `0.222 / 0.210` | `1.16 (1.16 / 1.16)` | `6.66 / 4.39` | `22.8% / 0.525` | `42.8 / 36.4` |
| `L47` | `67.82` | `0.158 (0.012)` | **`24.7% / 0.3%`** | **`0.709 / 0.682`** | `0.97 (1.00 / 0.94)` | **`7.04 / 11.04`** | **`33.5% / 0.603`** | `41.8 / 35.4` |

- **Interior $W_O$ Null-Space Cancellation (`5.3×` at `L31`!):** Output gates never saturate (`> 0.9` is `0.0%` on `L03..L43`; only `L47` exhibits `24.7%` near-zero gating `< 0.05`). Interior QSA `W_O` cancels **63–81% of L2 norm** (`0.770` at `L03` → **`0.189` at `L31`** → `0.709` at `L47`), meaning pre-`W_O` quantization or attention-pruning errors falling outside $W_O$'s null space suffer up to **`5.3×` relative error amplification** before entering the MoE router!

### 9.5 Actionable Guidance for `ml-research` Agents: 7 Grounded Theorem Opportunities & 6 Refutation Guardrails

**Fruitful Theorem & Optimization Directions (Grounded in `§9.1–§9.4`):**
1. **Exact `1-ULP` & Precision-Budget Allocation Theorem (`48L` Router Cascade vs `LMHead`):** Because $P_{\text{flip},48L}(\epsilon) \approx 171.2\epsilon$ (`100–500×` more sensitive than `LMHead`), formalize mixed-precision error propagation *weighted by the router Jacobian* and the `50–205×` `GATED_RMS_NORM` + `5.3×` interior QSA $W_O$ amplification factors — proving exactly which tensors demand `0-ULP` / `FP32` vs where `Q8_0` (`44–45 dB`) or `FP16` (`73.7 dB`) is provably safe.
2. **MTP / Batched-Decode Expert-Union & Hot-Set Caching Theorems (`512` Experts):** Exploit the empirically measured `1.99×` (`M=8`), `2.48×` (`M=16`), and `4.89×` (`M=63`) expert weight reuse (`Gini = 0.81–0.88`, `top-50` = `77%` of decode dispatches, `J_consec = 0.262`) for exact expert-grouped scheduling, dynamic VRAM/L2 residency (especially heterogeneous `CPU+GPU` / `ExpertOverlay` topologies!), and token-reordering bounds.
3. **1-Stream-Sparse `w_post` & Identity-Trunk (`M_l ≡ I_4`) Residual Dynamics:** Formulate exact stability/conditioning bounds for identity-trunk multi-stream Generalized Residuals (`M_l = I_4`) with 1-stream-sparse dynamic writes (`69–74%` single-stream concentration on attention) and bell-curve stream rank (`1.00 → 3.17 → 1.81`) with orthogonal stream `b2`.
4. **Cross-Layer Persistent Super-Channel Geometry (`PLE` Seeding at `L1`):** Model the `L1` PLE conv-spike seeding of channels `{192, 728, 951}` (persisting across `35–36/48` layers, `J16 = 0.681`) and `FINAL_NORM` channel `2187` (`10–12%` energy) for exact outlier-aware block quantization (`Q8_0` `+17–19 dB` over per-token `INT8`) or channel-split preconditioning.
5. **Opt-In Regime-Adaptive (Non-Uniform) GDN State Compression (`Fast` vs `Slow`):** Fast heads (`15.4%`) are provably rank-1 (`r99 = 1`, `0.00%` rank-4 error), while slow heads (`40.7%`) require `r99 = 20–40` and suffer `50–205×` `GATED_RMS_NORM` gain — only *regime-stratified* (never uniform) state approximations can avoid retrieval collapse (and note HBM cost on `TP=4` MI50 is already `0.08–0.12 ms`, so any such win targets `TP=1` / huge-batch / CPU-bandwidth-bound regimes).
6. **Bookend `L0`/`L47` Shared-Expert & `L47` Output-Gate Special Structure:** Both bookend layers behave structurally differently from body layers (`L0`/`L47` Shared-dominated `1.7–3.3×`; `L47` QSA gate `24.7% < 0.05` and SwiGLU Gaussian `kurt = 2.0`) — layer-aware theorems should separate `{L0, L47}` from interior `{L1..L46}`.
7. **Slow-Head DeltaNet Quasi-Stationarity (`‖ΔS‖/‖S‖ = 2.8–4.3%`, `60–63%` Write Cancellation) & High Adjacent Key Cosine (`p50 = 0.553`):** Exploit high `cos(k_t, k_{t+1})` and slow-head write predictability for exact chunk-WY algebraic scheduling (without breaking `0-ULP` serial equivalence).

**Refutation Guardrails (Assumptions Now Empirically Falsified on Real QFN):**
1. **Do NOT assume a $4 \times 4$ cross-stream HC mixing matrix $M_\ell$ or Sinkhorn/Birkhoff defect:** $M_\ell \equiv I_4$ identically in QFN (`§9.1`).
2. **Do NOT assume static / token-invariant or ultra-low-rank HC read/write gates:** `w_pre` (`relL2 = 0.44`) and `w_post` (`relL2 = 0.27–0.29`) are strongly input-dynamic, and `hc_down/up` have `erank = 109–251 / 320`.
3. **Do NOT assume uniform low-rank GDN state ($r \le 16$):** Slow heads (`40.7%`) suffer `7.6% / 28.2%` decode retrieval error at `r = 16`, amplified `50–205×` by `GATED_RMS_NORM`.
4. **Do NOT assume wide MoE router margins or benign 1-ULP rounding inside MoE/HC:** `15.7%` of token-layers have $\Delta_{10,11} < 10^{-2}$ (`1.6% < 10^{-3}`), giving `1.3%` 48L flip rate at `1e-4` and `16%` at `1e-3`.
5. **Do NOT assume QSA $W_O$ is norm-preserving:** Interior `W_O` cancels up to `81%` of L2 norm (`0.189` at `L31`), magnifying non-null-space attention/V errors up to `5.3×`.
6. **Do NOT assume per-token `INT8` matches `Q8_0` on QFN residuals/PLE:** Persistent super-channels (`kurt 819–2451`) collapse per-token `INT8` to `21–24 dB` vs `Q8_0` `38.5–45.0 dB` (`+17–19 dB` gap).

---

## 10. Batch 20 (`Tracks 62–65`) Out-of-Sample & Dual-GPU Empirical Validation + Verified `4×MI50` Production Milestones (`llaminar@3a7754d22`, `2026-12-09 13:47Z`)

> **Machine-Readable Companion Dataset:** [`docs/qfn_batch20_outofsample_validation.json`](./qfn_batch20_outofsample_validation.json) (`679 KB`, schema `qfn.batch20_oos_validation.v1`) contains all held-out prompt statistics (`554` PF + `31` DEC tokens on C++20 lock-free SPSC ring buffer + SPD Krylov/Lanczos linear algebra — distinctly different domain from `prompt595.txt` prose), exact directional `GATED_RMS_NORM` Jacobians (`36L × 48` heads), exact all-12-layer QSA `W_O` realized error stretches, exact `29,376` live `C=64` chunk-WY condition numbers, cross-domain `Top-C` hybrid residency collapse & rescue curves, and `sm_86`/`gfx906`/`CPU` GDN state benchmarks.

### 10.1 Verified `4×MI50` Production Milestones Landed Since PR #4 (`llaminar@83fb0525a` + `3a7754d22`, `43` commits ahead of `02f37817e`)

Two major ROCm waves cleared full `4×MI50` `ABBA` acceptance + dual-arch `0B` register-spill certification (`gfx906;gfx1100`) and landed cleanly stacked on `qfn-megakernels` (`HEAD = 3a7754d22`, zero conflicts, `0/64` diffs across all 5 mixes, `0/16` diffs on `PF16K`):
1. **`pf-hcffn-w3` r2 (`defae7af3` + `83fb0525a`, `154/154` `0B` spills):** Generalized `ROCmRetainedPrefillHCFFN` `DualOut`/`ColStream` to `bpr = 1..6` with exact `device_fp32_contract` `mul+add` on `DualOut<26>` (restoring **`mean_KL = 0.000e+00, max_KL = 0.000e+00, max|dL| = 0.000e+00`** across 23/23 rows on `UD-IQ4_XS` & `UD-Q4_K_XL`) and hoisted `a1`/`sMeta` LDS loads -> **`UD-IQ1_M PF595 -13.19 ms (240.13 ms, 2,477.8 t/s)`**, **`UD-IQ1_S PF595 -12.99 ms (239.73 ms, 2,481.9 t/s)`**, clearing **ALL `5/5` `4×MI50` `PF595` 85% roofline targets**!
2. **`rocm-retained-pf-w2` r3 (`131127874..3a7754d22`, `105/105` `0B` spills):** Enabled symmetric CPU/CUDA/ROCm `Q2_0 K32 [160×4]` intermediate partitioning + `QSA Pre DirectKV -> Overlay-B` (`0.000e+00` KL on `UD-Q4_K_XL` 23/23 rows). Eliminated `Q2_0` VRAM skew (`147.5 / 15.0 MB -> 0.00 MB`) and beat baseline `3628f0719` against independent unsplit `CPU_REF` on `UD-IQ4_XS` (**`-21.2%` mean KL `2.576e-2` vs `3.268e-2`, `-35.3%` max KL `5.217e-2` vs `8.064e-2`, `top1 = 7/7`, `top5 = 0.914` vs `0.886`**):

| Model (`4×MI50`, `3a7754d22` vs `3628f0719`) | `PF595 [ALL]` `ms (tok/s)` | `dPF [ALL / SS]` | `M=1 [SS]` `ms/tok (tok/s)` | `MTP f7` `ms/tx (tok/s)` | `VRAM Skew` |
|---|---|---|---|---|---|
| **`UD-IQ1_M`** | `253.18 (2,350.1) ->` **`234.83 (2,533.8)`** | **`-18.35 / -18.30 ms`** (`<= 242.4` PASS) | `6.925 (144.4) ->` **`6.608 (151.3)`** (`-0.317`) | `16.867 (189.7) ->` **`16.328 (196.0)`** (`-0.539`) | `147.5 -> 0.00 MB` |
| **`UD-IQ1_S`** | `252.61 (2,355.4) ->` **`234.41 (2,538.3)`** | **`-18.20 / -18.20 ms`** (`<= 243.1` PASS) | `6.886 (145.2) ->` **`6.492 (154.1)`** (`-0.394`) | `17.525 (260.9) ->` **`16.223 (281.8)`** (**`-1.302`**) | `15.0 -> 0.00 MB` |
| **`UD-IQ4_XS`** | `236.22 (2,518.8) ->` **`233.52 (2,548.0)`** | **`-2.70 / -2.60 ms`** (`<= 242.2` PASS) | `6.789 (147.3)` (`<= 7.14` PASS) | — | `0.00 MB` |
| **`IQ4_NL`** | `228.87 (2,599.7) ->` **`228.15 (2,607.9)`** | **`-0.73 / -0.94 ms`** (`<= 231.5` PASS) | `6.824 (146.6)` (`<= 7.42` PASS) | — | `0.00 MB` |
| **`UD-Q4_K_XL`** | `223.96 (2,656.7) ->` **`223.51 (2,662.1)`** | **`-0.45 / -0.42 ms`** (`<= 226.3` PASS) | `6.867 (145.6) ->` **`6.776 (147.6)`** (`-0.090`) | `17.185 (196.0) ->` **`17.140 (196.5)`** (`-0.045`) | `0.00 MB` |
| **`PF16K (Q4_K_XL)`** | `6,688.09 (2,615.0) ->` **`6,682.47 (2,617.2)`** | **`-5.62 / -5.50 ms (6/6)`** | — | — | — |

---

### 10.2 Track 62 (`QFNRouterCascadeAndAmplificationBudget.lean`) — **Actionable CUDA Bugs Found & Greenlit + 3 Sharp Mathematical Refinements**

1. **Held-Out Code+Math Router Slope is `+19%` Steeper (`48L × 554` PF / `31` DEC):**
   - Margin $\Delta_{10,11}$ tightens out-of-sample: `p50 = 0.0346` PF / `0.0391` DEC (vs `0.0419 / 0.0435` prose), $f_\Delta(0^+) = 18.77 / 18.28$ (vs `15.71`), raising the closed-form flip slope to **`c_1 = 4.244 / L, c_48 = 203.7` (PF)** and **`c_1 = 3.978 / L, c_48 = 190.9` (DEC)** vs `171.2` prose! Empirical 48L MC flips: `2.03% / 20.46% / 89.41%` (PF) and `1.71% / 16.63% / 88.31%` (DEC) at `ε = 1e-4 / 1e-3 / 1e-2`.
2. **Realized Directional `GATED_RMS_NORM` Jacobian (Crucial Refinement of Track 62's `50–205×` Forward Ratio):**
   - Across all `36L × 48` heads on held-out C++20/math, the `79.45×` median (`26.1× L00 .. 271.8× L46`) forward ratio $\|N(y)\|/\|y\|$ is **ONLY the absolute error gain** — $1/r$ cancels in relative error!
   - The **exact realized relative directional Jacobian** $\Gamma(y, e) = \frac{\|DN_y[e]\|/\|N(y)\|}{\|e\|/\|y\|}$ (cross-verified against nonlinear finite differences to 3 digits) is **`1.088×` median** on `FP16` errors (`[1.001×..1.393×]`), **`2.040×` median** on `Q8_0` (`[1.19×..6.21×]`, `p90` up to `16.5×` at `L00`), and **`1.775×` median (`p90 = 5.97×`)** on exact Rank-16 SVD retrieval errors (still stretching `5.25%` slow-head SVD error to `14.45%` post-norm!).
3. **Realized All-12-Layer QSA `W_O` Error Stretch (STRENGTHENS Track 62 by `+10..+15%`!):**
   - Unlike `GATED_RMS_NORM`, real `FP16` and `Q8_0` errors injected pre-`W_O` (verified against exact GGUF `Q8_0 W_O` to `rel_L2 = 1.49e-4`) stretch by **`s = 1.00–1.11` (`Q8_0`)** and **`s = 1.07–1.25` (`FP16`)**, **exceeding Track 62's `s = 1` benchmark across every interior layer**: at `L31`, realized relative gain hits **`6.09×` (`p595`) / `6.25×` (`HO` PF) / `6.55×` (`HO` DEC)** (`5.85–6.44×` on `Q8_0`), turning live `0.456%` (`46.8 dB`) `Q8_0` input error into **`2.69–2.85%` (`30.9–31.4 dB`)** post-`W_O` error!
4. **Real Codebase Audit Findings (ROCm + CUDA `234` files):**
   - **ROCm:** `Verify_HCFFN`/`Verify_QSA`/`GDN` are clean (`2` minor prefill fast-vs-universal contraction flags documented so future specializations strictly use `device_fp32_contract`).
   - **CUDA (`GO` — Live Accuracy Hardening Greenlit!):** Caught **3 real live precision-budget gaps**:
     - **(P0, `~0.00 ms`):** Exact mirror of ROCm's `0.155`-nat KL `DualOut<26> fmaf` bug across **11 CUDA Prefill `Q2_0`/`IQ2_XXS`/`IQ2_S`/`Shared Q8_0` sites** (`CUDARetainedPrefillMoeKernels.cuh`, `CUDARetainedPrefillCommon.cuh:2711`).
     - **(P1, `0.00 ms` weight DRAM):** `MoERouterArithmeticPolicy` forces `X16 × W16` on `qwen4exp` Decode/MTP (`rel_rms = 2.30e-5`, **`23/554 = 4.15%` 48L token router flips** on held-out), whereas CUDA Prefill already uses `X32 × W16` (**`0/26,592 = 0.00%` flips, `137.8 dB`**) on lossless BF16-originated `ffn_gate_inp` FP16 weights! Upgrading Decode/MTP to `X32 × W16` is in flight (`t62-cuda-router-parity`).
     - **(Audit Flag):** Default `AllreducePrecisionPolicy = fp16` (`__hadd2` PeerPush across 96 boundaries) induces **`36/554 = 6.50%`** single-hop token router flips on `TP >= 2` (being A/B-evaluated against `fp32` on `M=1`).

---

### 10.3 Track 63 (`QFNMoEHotSetCachingAndBookendSchedule.lean`) — **63A Already Shipped; 63B Static/LRU Refuted Out-of-Sample -> Rescued for Hybrid `CPU+GPU`; 63C `L47` Gate Skip Hard `NO-GO`**

1. **Track 63A (`MTP f7/f15` Expert-First Grouping + Canonical Fold) — `ALREADY-SHIPPED` (`ROCm` & `CUDA`):**
   - Shipped in both `ROCmGroupedVerifierHCFFN` (`ActiveDir` LPT CSR + `0->9` `device_fp32_contract` fold: `100%` reuse on `f7`, `96.1–96.3%` on `f15` fast mixes) and `CUDAGroupedVerifierHCFFN` (`fuse_topk_compact` + `verifierColOwnedQ20DownSlice16` + `0->9` fold: `100%` `UD-IQ1_S`, `95.8%` `UD-IQ1_M`; `L4/L27` `IQ4_NL` reload ceiling is only `0.021–0.023 ms/tx` -> `NO-GO`).
   - **Live `2×RTX 3090 TP=2` Speculative `f7/f15` Probe (`213` real speculative txs × `48L = 10,224` layer evals, `0/1,024` diffs):** Live speculative reuse matches `92–99%` of Track 63's greedy predictions despite `29–64%` rejected-draft novel experts: `UD-IQ1_S` **`|U_8| = 43.6–43.7` (`1.83–1.84×`)**, **`|U_16| = 67.2–69.1` (`2.32–2.38×`)**; `UD-IQ1_M` **`|U_8| = 41.9–42.9` (`1.86–1.91×`)**, **`|U_16| = 65.4–69.2` (`2.31–2.45×`)** (`TP2imbal = 1.0000×`).
2. **Track 63B (Hybrid `CPU+GPU` Top-`C` Residency) — Literal Static & Naive LRU = `NO-GO`; Rescued (`HOLD-FOR-HYBRID GO`, `0-ULP`) via `Multi-Domain Base + Prefill-Primed Shadow + 2-Hit EWMA-LFU`:**
   - **Cross-Domain Collapse:** QFN's 512 experts are severely domain-specialized — `top-50` prose-vs-code/math Jaccard is **`0.059`** (vs `0.051` random!). Static `C=50` collapses from `79.7–85.8%` in-sample decode to **`11.5–11.9%` OOS PF / `22.5–25.4%` OOS DEC** (`-52..-62 pp`; layer-adaptive `C_l` adds `< +0.7 pp`).
   - **Naive LRU Thrash:** `50–60%` of live active experts in `f7/f15` have `rc == 1` (one-hit wonders), causing Naive LRU to upload `20.4–42.7` experts/layer/tx (`~1.3 GB/tx` PCIe4 thrash, `23.7 ms/tok` stall at `C=50`), dropping `f15` NET speedup below static (`1.06–1.11×`).
   - **Concrete `0-ULP` Hybrid Rescue (Targeting Llaminar's `DeviceMoERebalancePolicyShared` + `ExpertOverlayRCU`):** Combining (a) multi-domain static base + (b) prefill-primed async shadow promotion (`k = 8..16`) + (c) a `128 B/layer` **2-hit admission filter (`rc >= 2 || seen_windows >= 2`) with EWMA-LFU eviction** (`k = 4..8` async swaps/L/tx) cuts PCIe migration **`6–11×`** vs LRU and recovers **`+18..+24 pp`** OOS:

| Cap `C` (`48L` VRAM `Q4_K_XL`) | Static OOS `595->HO` (`DEC` / `f15` Win) | Naive LRU `f15` (`Hit` / `Mig/L/tx` / `NET 4×`) | **`Prefill-Primed k=16` (`HO DEC` Hit)** | **`2-Hit EWMA-LFU k=8` (`f7/f15` Win Hit / `Mig` / `NET 4×` / `10×`)** |
|---:|---:|---|---|---|
| **`50`** (`7.52 GB`) | `25.4%` / `22.5–23.2%` | `38–42%` / `38–43` / `1.06–1.11×` | `45.9%` (`+20.5 pp`) | `38–46%` / `3.9–6.4` / `1.36–1.42×` / — |
| **`128`** (`19.26 GB`) | `50.1%` / `47.6–48.3%` | `78.7%` (`13.4 ms/t` stall) | `67.4%` (`+17.3 pp`) | **`68.4–71.0%`** / `5.6–7.1` / **`1.90–1.96×`** / — |
| **`192`** (`28.88 GB`) | `62.0%` / `60.9–62.0%` | `84.9%` (`9.5 ms/t` stall) | **`77.8%`** (`+15.8 pp`) | **`79.5–81.7%`** / `3.8–5.9` / **`2.28–2.39×`** / **`3.51–3.78×`** |

3. **Track 63C (`{L0, L47}` Bookends & `L47` QSA Gate Skip `< 0.05`) — `L47` Gate Skip = `HARD NO-GO` (Even Opt-In):**
   - Held-out confirms `{L0, L47}` Shared-dominance and `L47` `23.0–23.8%` scalar lanes `< 0.05`, **BUT `whole_head {max, p95, rms} < 0.05 = 0.00%` (DEC)** (`mean < 0.05 = 3.65% < 1 us/tok` ceiling -> zero attention compute saved!).
   - Zeroing `L47` scalar `< 0.05` lanes (`23.1%`) injects **`26.11%` relative error into `L47 W_O`**, flips **`11/32` `L47` routers**, and produces **`mean KL = 0.0631, max KL = 0.3596, max |ΔLogit| = 2.879`**, flipping **`6/32 (18.8%)` greedy tokens** (`head_mean < 0.05` still causes `max KL = 0.1015` and `1/32` greedy flip!).

---

### 10.4 Track 64 (`QFNIdentityTrunkHCAndSuperChannelQuant.lean`) — **Invariants Already Shipped; `w_post` Skip & Fixed-ID Super-Channel Split = `HARD NO-GO`**

- **Track 64A (Code Audit & `w_post < 0.05` Skip):** Both ROCm & CUDA ALREADY enforce `M_l ≡ I_4`, 4-write `Δh_l` reuse, dynamic `w_pre`/`w_post`, full `4×2560` `L1` PLE, and 100% block-32 `Q8_0`/`Q8_1` (zero per-token `INT8`; trunk/PLE/FinalNorm stay FP32). Because `P1` fuses `Write + BranchRMSNorm`, skipping `w_post < 0.05` saves at most `0.002 ms` (`M=1`) / `0.045 ms` (`f15`) / `1.4–1.5 ms` (`PF595`) while injecting **`2.0%` mean (`23.5%` max) trunk error** (`~100%` 48L router flip -> **Hard NO-GO**).
- **Track 64B (Real-Data Refutation of Synthetic Fixed-ID Split-Codec on Held-Out Prompt):**
  - While `PLE_L1` top-5 is structural (`miss = 0–1.1%`) and `ch 951` stays in top-16 on `31/48` trunk layers, per-token fixed-ID argmax miss rates are **`35.8% PF / 27.6% DEC`** on Trunk `K=3 {192, 728, 951}`, **`56.0% PF / 38.7% DEC`** on `FINAL_NORM {2187}`, and **`77.6–98.2%`** on GDN/QSA/MoE!
  - Crucially, real QFN activations carry a continuous multi-channel heavy tail (`post_strip_crest = 5.7–13.6` after stripping `K=3..16`), NOT isolated spikes on a flat floor. **Shipped block-32 `Q8_0` (`43.77 / 37.70 dB` Trunk, `40.88 / 40.56 dB` PLE) crushes Fixed-ID Split + `INT8` by `+5.5..+9.6 dB` everywhere** — and even beats a **16-channel dynamic-topK oracle + `INT8`** (`42.53 dB` Trunk, `40.71 dB` PLE)!

---

### 10.5 Track 65 (`QFNRegimeStratifiedGDNStateAndStationarity.lean`) — **Signed-Key WY Correction; Brand-SVD = `HARD NO-GO` Everywhere; `Dense FP16` Batched Rescue Strictly Dominates SVD**

1. **Track 65A (Live `29,376` Real `C=64` Chunks Break Track 65's `κ_∞ <= 128` Toeplitz Model):**
   - Across `15,552` `prompt595` + `13,824` held-out real `C=64` chunks, signed key cosines (`mean |cos| ≈ 0.35–0.40`, `max 0.93`) drive constructive triangular cancellation up to **`‖(I+L)^{-1}‖_∞ = 9.06` (`p595`) / `7.67` (`HO`)** (`3.8–4.5×` above Track 65's `2.0` cap!) and **`κ_∞ = 260.7` (`p595`) / `232.2` (`HO`)** (`2×` above `2C = 128`!), while slow `‖L‖_∞` hits `56.96–57.39` (exceeding Track 65's `52.51` uncoupled stress case).
   - Even **fast heads** breach `‖L‖_∞ >= 1` on `> 11–14%` of real chunks (`max 3.76`, 4-term Neumann error up to `10.6`), ruling out Neumann shortcuts.
   - Shipped ROCm exact in-LDS 3-level `64×64` block-triangular inversion (`phase6a1WYInvAndMat`) holds `<= 2.3e-5` max rel error across all `29,376` chunks in just **`0.668 ms`** (`0.3%` of `PF595`, `7.5×` below `5 ms` bar; `16.69 ms` on `PF16K`). Shipped CUDA `C=64` WY uses `TF32` (`1.10e-3` median / `8.17e-3` max real held-out `rel_L2` vs exact FP32 WY `2.9–4.0e-7`).
2. **Track 65B (Cross-Prompt Head-Regime Instability + `4.2–4.4×` Brand-SVD Slowdown -> `Dense FP16` Rescue for `B >= 8..64`):**
   - **Cross-Prompt Instability:** Across `prompt595 -> heldout`, `10.9%` (`29/266`) of fast heads shift to mid and `5.9%` (`45/758`) of mid heads shift to slow. Worse, **`1,331 / 1,728 (77.0%)`** of heads hit `λ >= 0.99` on at least one token across the two prompts (`80.6%` of mid heads!); only `67/1,728 (3.9%)` stay strictly `< 0.5`! Static `(r_fast=2, r_mid=32)` is therefore unsafe out-of-sample.
   - **Silicon Physics (`RTX 3090`, `825–830 GB/s` Dense FP32 = `94–95%` GDDR6X roof):** Per-step `r=32` Brand-SVD requires `~1.2M` FLOPs (`10.6×` dense `128×128`), running **`4.2–4.4×` SLOWER than Dense FP32** at every batch size (`B=1: 1.156 vs 0.273 ms`; **`B=64: 75.81 vs 17.46 ms`!**; `3.2–19.4×` slower across CPU/ROCm/CUDA). Even amortized `m=32` buffering inflates VRAM to `100.2%` of dense FP32.
   - **Opt-In Batched-Serving Rescue (`HOLD-FOR-BATCHED-SERVING`, `B >= 8..64`):** **`Dense FP16` GDN State** (`0` SVD, `0` regime-switch risk, `819 GB/s`) runs in **`8.854 ms` at `TP=1 B=64` (`1.97×`, `-8.61 ms` — FASTER than Track 65's unachievable `9.255 ms` Zero-SVD Oracle!)**, cuts VRAM **`-50.0%` (`3.62 GB` vs `7.25 GB`)**, and achieves **`8.35e-5 / 2.89e-4` p50** on Fast/Mid heads (`4–10×` cleaner than shipped `WY_TF32`, `60×` cleaner than `r=32` `p90`) and `1.07e-3` on Slow heads (or `Adaptive FP16 Fast+Mid + FP32 Slow`: `12.36 ms, -5.11 ms, 0` Slow drift; `BF16` fails at `9.50e-3 p50 / 9.67e-2 max`). Single-request `B=1` decode (`TP=2: 0.066 ms`, `TP=1: 0.133 ms`) remains **`NO-GO`**.

---

### 10.6 High-Value Directions for Next `ml-research` Wave (Grounded in `§10`)

1. **Online Non-Stationary `ExpertOverlay` Caching Theory (`Track 63B` Rescue):** Formalize competitive/regret bounds for `2-Hit Filtered EWMA-LFU + Prefill-Primed Async Shadow Promotion` under domain phase shifts (`top-50` Jaccard `0.059`, `50–60%` `rc=1` one-hit-wonder tails) and asymmetric PCIe/CPU bandwidth budgets — directly feeding Llaminar's `2×CUDA+2×CPU` & `2×ROCm+2×CPU` hybrid topologies.
2. **Interior QSA `W_O` (`L15..L43`) Precision-Budget & Activation-Precision Crossover:** Given `6.05–6.55×` realized `W_O` error amplification (`2.69–2.85%` live `Q8_0` output error at `L31`), analyze exact KLD / router-flip trade-offs of `FP16`/`FP32` activations on interior QSA `W_O` (`L15..L43`) and `FP32` vs `FP16` `PeerPush` AllReduce (`6.50%` single-hop flip rate).
3. **Signed-Key Chunk-WY Conditioning Bounds:** Replace non-negative Toeplitz `‖(I+L)^{-1}‖_∞ <= 2` / `κ_∞ <= 2C` envelopes with signed-cosine envelopes matching real `‖N‖_∞ <= 9.06` / `κ_∞ <= 260.7`, and bound CUDA `TF32` vs `FP32` WY error propagation through the `1.09–2.04×` relative `GATED_RMS_NORM` Jacobian.

---

## 11. Batch 21 (`Tracks 66–69`) Full 48-Layer Live-KLD & Dual-GPU Pareto Verification + Track 62/67 CUDA Win & 48L Chaos-Saturation Discovery (`llaminar@8078bab2d`, `2026-12-09 16:10Z`)

> **Machine-Readable Companion Dataset:** [`docs/qfn_batch21_48l_kld_and_pareto_validation.json`](./qfn_batch21_48l_kld_and_pareto_validation.json) (`qfn.batch21_48l_kld_and_pareto.v1`) contains all 3-domain `UD-Q4_K_XL` `ExpertOverlay` controller replays (Track 66), all 13 live 48L `UD-Q4_K_XL` interior QSA `W_O` + router full-vocab KLD modes & MI50 timings (Track 67), all 9 `sm_86` WY Pareto variants scored on `1,728` live `prompt595` heads + 47L CUDA router-flip traces (Track 68), all 8 live 48L `UD-Q4_K_XL` GDN state-precision modes across 4 prompts (`34` rows incl. `stress-2k`) + MI50 `TP=1 B=1..64` crossover (Track 69), and our certified `4×MI50` PyTorch/HF KLD panel + CUDA `8078bab2d` sign-off.

### 11.1 Fundamental Discovery Across All 3 Accuracy Tracks (`67, 68, 69`): The 48-Layer GDN-Recurrence + MoE Router-Chaos Saturation Law

Independently replicated across **ROCm/CPU `UD-Q4_K_XL` (`Track 67` & `Track 69`)** and **CUDA `2×RTX 3090` `UD-IQ1_S` (`Track 68`)**:
- **Single-layer error reductions do NOT linearly reduce 48-layer KLD** once even `1–2` early tokens cross a borderline `top-10/512` router margin! Those flipped tokens contaminate downstream `GDN` recurrent states `S_t`, which then cascade across every subsequent token and saturate within `~8` layers into a universal chaotic plateau (`~12–38%` 48L token-layer flips, `~3–5e-2` nats decode KL):
  - **Track 67 (`UD-Q4_K_XL`):** `INT8_FP16` cuts immediate `L15` flips **`10×` (`20 -> 2`)**, yet those `2` flipped tokens infect `L16` GDN state (`L16:6 -> L17:18 -> L23:42..52 -> L47:109..124`), saturating to the **exact same 48L flip count (`2,211 == 2,211`, `7.64%`)** as `INT8_Q8`! Similarly, truncating `W32 -> W16` alone (FP16 subnormal flush `<= 2.98e-8`) flips just `1` token at `L1`, cascading to `3,575/28,944 (12.35%)` flips (`DEC_KL = 0.0491`).
  - **Track 68 (`2×RTX 3090 UD-IQ1_S`):** Even exact `FP32 FFMA` WY (`3.8e-7`) and `Ozaki3` (`8.1e-7`) eliminate `L0` flips `100%` (`0/1,235`), yet `3–14` tiny `L1` flips saturate to the exact same 47L plateau (`prompt595`: `12.9% FP32 / 12.6% Ozaki3` vs `12.0%` shipped `TF32` WY; `b512`: `62.9% / 61.7%` vs `65.1%`).
  - **Track 69 (`UD-Q4_K_XL` `34` rows incl. `stress-2k`):** Even exact `FP32_serial` vs `FP32_epoch8` (`2.5e-7` diff) saturates to `34.1% PF / 39.0% DEC` 1L flips! Leaving even `384–1,024` fast heads in FP16 (`Adaptive_704/1344`) immediately hits the exact same plateau (`34.3–34.8% PF`, `41.5–41.9% DEC`), **destroying the single-head rationale for mixed FP32/FP16 head masks** while proving that keeping **prefill** exact FP32 (`WY_FP32_PF_to_FP16_DEC`) cuts decode KL in HALF (`-51%`)!

---

### 11.2 Track 66 (`QFNOnlineExpertOverlayCachingAndShift.lean`) — **`GO` for Hybrid Topologies #3/#4 (7 Shipped Controller Blockers Found & Fixed in 3-Domain Replay)**

- **Live Codebase Audit (`MoEOverlayDeviceController*`, `DeviceMoERebalancePolicyShared.h`, `MoEOverlayPhysicalResidencyFabricInternal.h`):** Uncovered **7 real shipped blockers** explaining why shipped `MoEOverlayDeviceController` executed only `0..7` swaps across all 48 layers during cross-domain shifts:
  1. GPU leader kernel (`Device.inl:2697`) never reads `EconomyHeader::{historical,current}_window_weight` (`3:1`) and executes an undecayed monotonic sum `prev + delta` (while Host `smoothCount` truncates `delta=1 -> 0` in integer math).
  2. Global `maximum_cycles_per_wave = 5` across ALL 48 layers (`0.104` swaps/L/wave) + `DynamicPlacementAxisProgress` skipping `L1..L46`.
  3. `50 per mille` (`5.0%`) single-cycle layer-wide floor rejects `~100%` of 512-expert swaps (`1–3%`/expert).
  4. Non-resetting `256 -> 4096 ×1.5` cooldown in GPU `MaintenanceBoundaryGate` causes `0` swaps on domain shift once steady traffic hits `4096`.
  5. `DynamicPrefill` gated behind `256..4096` instead of launching an immediate pipelined async micro-wave over the **already-existing exact-geometry shared shadow pool (`16` slots = `~50 MB` total / `~25 MB/GPU`, `0.1%` VRAM — zero `1.2 GB` bloat!)**.
  6. Missing `2-Hit` filter (`rc >= 2 || seen >= 2`, `128 B/L`): `54.7–56.3%` (`f7`) / `46.8–51.2%` (`f15`) of live `UD-Q4_K_XL` experts are `rc == 1` one-hit wonders; decaying `2-Hit` cuts steady-state PCIe traffic **`6.6×`** uncapped (`30.27 -> 4.56 GB`) / `1.9–2.3×` at `W16 k=4..8`.
  7. `payoff_horizon_tokens = 65,536` admits `0.0005%` noise swaps once blockers #1–#4 are lifted; interactive `H=256` + `1.25×` margin eliminates boundary ping-pong.
- **Authentic 3-Domain `UD-Q4_K_XL` Replay (`p595` prose + `heldout` C++20/Krylov + `domain3` SQL/Raft, `0` diff bits):**
  - **Sustained `512` DEC (`p595 -> 4× heldout`, `C=192`):** Shipped DevCtrl stuck at `40.7% M1 / 45.3% f7` (`0..3` swaps) -> **`T66_AdaptW16to128_k8_REC` hits `90.3–91.6% M1 (+50.9 pp) / 83.8–85.9% f7 (+40.6 pp)`** (`S=4×: 3.07/2.90× M1, 2.65/2.41× f7`; `S=10×: 5.65/5.36× M1, 4.35/4.03× f7` — **`3.58×` faster M1 / `2.57×` faster f7 than shipped!**).
  - **4-Req Ping-Pong (`p595 -> ho -> d3 -> ho`, `2,787 PF + 508 DEC`, `C=192`):** Shipped `61.6% M1 / 63.5% f7` | Naive LRU `63.58 GB` thrash (`sync f7 = 1.40×` worse than static!) | **`T66_AdaptW16to128_k8_REC`: `85.5% M1 / 79.5% f7`, `11.6–15.9 GB` (`4.0–5.5×` less PCIe than LRU), `S=4×: 2.76/2.57× M1`, `S=10×: 4.26/4.01× M1`!**

---

### 11.3 Track 67 (`QFNInteriorWOPrecisionAndRouterParity.lean`) — **CUDA `8078bab2d` LANDED (`-21.6%` KL, `+44..+68 t/s` `UD-IQ1_M`!); ROCm Audit & Interior 8L `W_O` Live 48L Study**

1. **CUDA `t62-cuda-router-parity` (`llaminar@8078bab2d`, `verifier` APPROVED & LANDED):**
   - Fixed all 12 CUDA Prefill `Q2_0`/`IQ2_XXS`/`IQ2_S`/`Shared Q8_0` `fmaf` sites + upgraded Decode/MTP router `X16×W16 -> WideFP16 X32×W16` (`-127` net prod lines, `0B` spills on `sm_86`, `0/384` diffs `off==f7==f15==dyn15`, `non_term_d2h=0`, `ProductionTestPreflight` `2/2 PASS`).
   - **Verified `2×RTX 3090` `UD-IQ1_S` 48L KLD vs PyTorch-equiv `CPU_FP32`:** **`dec_mean -21.6%` (`1.217e-2 -> 9.539e-3`), `dec_max -27.8%` (`3.834e-2 -> 2.767e-2`)** (`-20.7% / -33.9%` vs default CPU).
   - **Real E2E Throughput (`2×RTX 3090`):** Both `M=1` gates PASS (`UD-IQ1_S 7.250 <= 7.25`, `UD-IQ1_M 7.403 <= 7.45`), AND eliminating `4.15%` router-flip noise boosted `UD-IQ1_M` MTP draft acceptance: **`f7 266.9 -> 311.1 t/s (+44.2 t/s)`**, **`f15 201.3 -> 268.9 t/s (+67.6 t/s)`**, **`dyn15 263.0 -> 317.2 t/s (+54.2 t/s)`**!
   - **Live `AllReduce=fp32` A/B (`UD-IQ1_S`):** `M=1 +0.030 ms`, **`PF595 +21.82 ms (+12.4%)`**, and higher decode KL (`2.48e-2` vs `9.54e-3`) -> **definitively confirmed keeping default `AR=fp16`!**
2. **ROCm Audit (`gfx906`) & Live 48L `UD-Q4_K_XL` Interior 8L QSA `W_O` (`L15..L43`) Study:**
   - **ROCm Router:** Confirmed all 6 ROCm paths run `X16×W16`. On `gfx906`, `WideFP16` (`X32×W16`) is free on Decode/MTP (`M=1 -0.004 ms`, `f7 <= +0.151 ms` -> `CONDITIONAL GO`) but **`+5.36 ms` `NO-GO` on `PF595`** (`2×` `fdot2` peak; breaches `Q4_K_XL <= 226.3 ms`!).
   - **Interior 8L QSA `W_O` (`13`-mode live 48L `UD-Q4_K_XL` KLD, `m10` matches real `4×MI50` `o9 PF_KL` to `1.1%`):** Single-layer theorem confirmed (`L31` solo `FP16` eliminates `26 -> 0` immediate flips and cuts `DEC_KL -33.8% / MAX_KL -54.6%`), yet isolated `int8_fp16` saturates to `2,211 == 2,211` 48L flips (`HOLD / NO-GO` standalone). Combined `INT8_FP16 + X32×W16` vs shipped `m10`: **`PF_KL -72.7%` (`1.52e-2 -> 4.13e-3`), `DEC_KL -10.1%`, `MAX_KL -27.9%` (`0.146 -> 0.105`)**. On MI50 silicon (`0B` spills), **`FP32 W_O` wins Decode/MTP** (`M=1 -0.029 ms` faster than `Q8_0`, `f7 +0.018 ms`), **`FP16` (`fdot2`) wins Prefill** (`+0.693 ms`), and **`TwoTermQ8` is strictly Pareto-dominated (`NO-GO`)**!

---

### 11.4 Track 68 (`QFNSignedKeyChunkWYAndTF32Stability.lean`) — **Default `FP32`/`Ozaki3` WY = `NO-GO`; `#642` `V6_TF32_RNA_1pass` & `V4_Ozaki3_All` Dominate Pareto Frontier**

- **Live `2×RTX 3090` `UD-IQ1_S` 16-Row Full-Vocab KLD + `1,728` Live `prompt595` Heads (`0B` spills on all 10 standalone kernels):**

| Variant (`RTX 3090 sm_86`) | FullMega Spill | `1,728`h `O rel_L2` (`p50 / max`) | `TP=2 PF595` (`Δ`) | `TP=2 PF16K` (`Δ`) | `p595 PF / DEC KL` vs `CPU_FP32` | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `V0_TF32_Shipped` (RTZ) | `0B` | `1.10e-3 / 8.64e-3` | `9.065 ms (+0.00)` | `217.68 ms (+0.00)` | **`3.53e-3` / `1.08e-2`** | Shipped Default |
| **`V6_TF32_RNA_1pass` (`#642`)** | **`0B`** | **`2.84e-4 / 2.69e-3`** (`3.9×`) | `9.427 ms (+0.36)` | `226.18 ms (+8.50)` | `7.99e-3` / `7.74e-3` (`24/24` T1 vs ser) | `HOLD` (beats `V2/V5`) |
| `V2_Sel_P6aFP32_P6bTF` (68Bc) | `0B` | `7.18e-4 / 2.79e-3` | `10.265 ms (+1.20)` | `242.75 ms (+25.07)` | `9.97e-3` / `8.00e-3` | **`NO-GO`** (dominated) |
| `V5_Ozaki2_OneSide` (2-pass) | `0B` | `2.11e-4 / 1.63e-3` | `11.019 ms (+1.95)` | `262.34 ms (+44.66)` | — | **`NO-GO`** (unsplit `b_lo`) |
| **`V4_Ozaki3_All` (3-pass TC)** | **`0B`** | **`8.06e-7 / 2.64e-5`** (`1370×`) | `12.031 ms (+2.97)` | `288.00 ms (+70.32)` | `6.91e-3` / `7.04e-3` | **`HOLD` exact-FP32 TC** (beats FFMA!) |
| `V1_FP32_FFMA_Full` (68Bb) | **`8B`** | `3.80e-7 / 2.64e-5` | `13.103 ms (+4.04)` | `319.04 ms (+101.36)` | `5.70e-3` / `6.45e-3` | **`NO-GO`** (slower + spills) |

- **Key Takeaways:** Shipped `TF32` WY sits inside CUDA's non-WY baseline floor (`original-nine M=9`: `PF=6.96e-3, DEC=1.39e-2`), so paying `+3–4 ms PF595 / +70–101 ms PF16K` by default is `NO-GO`. If a strict-precision mode is ever needed, **`V4_Ozaki3_All` strictly beats native `FP32 FFMA` even on consumer `sm_86`** (`0B` vs `8B` spills, `-1.07 ms PF595 / -31.0 ms PF16K`), and **`V6_TF32_RNA_1pass` (`cvt.rna.tf32`)** eliminates Ampere's silent RTZ bias (`3.9×` cleaner) for `+0.36 ms`.

---

### 11.5 Track 69 (`QFNBatchedFP16GDNStateDominance.lean`) — **`WY_FP32_PF -> FP16_DEC` = `CONDITIONAL GO` (`B >= 6` MI50, `B >= 8` CUDA); `Adaptive 704/1344` & `BF16` = `NO-GO`**

- **Live 48L `UD-Q4_K_XL` Full-Vocab KLD (`34` rows across `orig9`, `prompt595`, `heldout-code-math`, `stress-2k` `2,048` tok) + `MI50 (gfx906)` Batched Crossover:**

| Mode (`vs_FP32_serial`, 0-ULP matched) | 4-All `PF_KL` (`max`) | 4-All `DEC_KL` (`max`) | `Top1` (`34`) | 48L `PF / DEC` 1L Flips | `MI50 B=64` `ms (GB/s)` | `MI50 B_min` (`1 ms` floor) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **`WY_FP32_PF_to_FP16_DEC` (`#642`)** | **`0.000e+00`** (`0.000`) | **`3.629e-02`** (`2.45e-1`) | **`33/34`** | **`0.00% / 32.01%`** | **`9.71 ms (746, 2.10×)`** | **`6`** (`-50%` VRAM) | **`CONDITIONAL GO` (`B>=6/8`)** |
| `WY_FP32_PF_to_Adaptive704_DEC` | `0.000e+00` (`0.000`) | `4.195e-02` (`2.08e-1`) | `33/34` | `0.00% / 37.57%` | `14.19 ms (719, 1.44×)` | `11` (`-30%` VRAM) | **`NO-GO`** (worse KL & BW!) |
| `Dense_FP16` (step PF+DEC) | `4.030e-02` (`1.31e-1`) | `7.398e-02` (`4.78e-1`) | `31/34` | `34.06% / 37.22%` | `9.71 ms (746)` | `6` | **`NO-GO`** (dirty PF) |
| `Adaptive_FP16_704` (step) | `1.881e-01` (`7.23e-1`) | `7.113e-02` (`3.09e-1`) | `32/34` | `34.34% / 41.46%` | `14.19 ms (719)` | `11` | **`NO-GO`** |
| `Adaptive_FP16_1344` (step) | `1.077e-01` (`4.00e-1`) | `1.390e-01` (`1.99e+0`) | `30/34` | `34.79% / 41.88%` | `17.86 ms (718)` | `26` | **`NO-GO`** |
| `Scaled_FP16` (pow2, `0%` subnormals) | `5.263e-02` (`1.62e-1`) | `8.025e-02` (`2.89e-1`) | `31/34` | `34.68% / 41.32%` | — | — | **`NO-GO`** (proves mantissa!) |
| `Dense_BF16` (step) | `2.188e-01` (`7.92e-1`) | `1.229e-01` (`7.51e-1`) | `30/34` | `39.33% / 47.57%` | — | — | **`HARD NO-GO`** |

- **Key Takeaways:** Keeping prefill in exact FP32 and casting once to `Dense FP16` at prefill end (`WY_FP32_PF_to_FP16_DEC`) beats EVERY variant on BOTH accuracy (`PF_KL = 0.000`, `DEC_KL = 3.63e-2` — **below** our certified `4×MI50` FP32-state KLD panel `4.77e-2`!, `stress-2k DEC_KL = 6.79e-3`, `Top1 = 9/9`) AND speed (`2.10×` MI50 `B_min = 6` / `1.97×` RTX 3090 `B_min = 8`, `-50%` VRAM, ZERO mask overhead!). `Scaled_FP16` (`0%` subnormals) proves **`10`-bit mantissa rounding across router margins — NOT FP16 subnormal underflow** — drives the error floor.

---

### 11.6 Certified `4×MI50` PyTorch/HF KLD Panel (`3a7754d22`) & Full 11-Quant HF `UD-*` Codebook Coverage Findings

- **Golden Accuracy Reference — PyTorch/HF Exact-GGUF CPU/FP32 Frozen-History KLD Panel (`UD-Q4_K_XL`, `4×MI50`, `35` rows / `8.69M` logits):** Prefill (`4` buckets): **`mean_KL = 0.028809 nats`, `top1 = 4/4 (100.0%)`, `top5 = 80.00%`**; Decode (`24` rows): **`mean_KL = 0.047668 nats`, `top1 = 21/24 (87.5%)`, `top5 = 88.33%`**; `reset_byte_equal = True`; paired `3628f0719` vs `3a7754d22` = **`0.000e+00`** across all `8.69M` logits; `607` `ProductionTestPreflight` tests PASS (`0` regressions).
- **Full 11-Quant `unsloth/Qwen3.8-Flash-Next-GGUF` `UD-*` Sweep In Progress (`4×MI50`):** `UD-Q2_0` passed on first run (`PF595 234.94 ms [2,532.6 t/s]`, `M=1 6.617 ms [151.1 t/s]`, **`f7 16.316 ms/tx [301.7 t/s E2E!]`**, `0.00 MB` VRAM skew), while `UD-IQ2_XS` & `UD-Q2_K_XL` caught a missing `36L` GDN `(qkv=Q8_0, z=Q6_K, out=Q8_0)` tuple across both ROCm (`+29.5 ms PF595 / +10.1 ms/tx f7`) and CUDA, plus `UD-Q3_K_XL` caught a missing ROCm verifier `HCFFN` tuple (`ShExp Q6_K + MoE IQ2_S×Q5_0`) — all 3 dual-backend fixes are actively being implemented now.
