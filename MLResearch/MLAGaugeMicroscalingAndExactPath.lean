/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.ProjectionAlgebraAndGauges
import MLResearch.SparseSwiGLUAndMoEGauge
import MLResearch.MoEPrefetchAndExactSuperaccumulators

/-!
# MLA gauges, microscaling and exact accumulation

The FLOP counts charge one expansion per visible KV row, with a shared prefix and
factored value/output projections. All attention and gauge identities use real arithmetic.
The finite-precision witnesses use exact rational decoding and nearest-even rounding.
-/

namespace MLResearch.MLAGaugeMicroscalingAndExactPath

open Finset Matrix
open GDNContractiveQuantAndDecay (normSq rmsNorm sigmoid)
open SparseSwiGLUAndMoEGauge (silu)
open WithLp (toLp)
open MoEPrefetchAndExactSuperaccumulators (roundBinary32 nearestEven integer_partial_sum_bound)

noncomputable section

variable {m n d k t : ℕ}

/-! ## Absorption, cache traffic and FLOPs -/

/-- Move the key up-projection to the query side of a score. -/
theorem absorbed_score (K : Matrix (Fin n) (Fin d) ℝ) (q : Fin n → ℝ) (c : Fin d → ℝ) :
    dotProduct q (K *ᵥ c) = dotProduct (Kᵀ *ᵥ q) c := by
  rw [← dotProduct_transpose_mulVec, dotProduct_comm]

/-- Absorb the value up-projection after averaging the visible latents. -/
theorem absorbed_value_output (O : Matrix (Fin m) (Fin n) ℝ) (V : Matrix (Fin n) (Fin d) ℝ)
    (c : Fin t → Fin d → ℝ) (p : Fin t → ℝ) :
    O *ᵥ (∑ s, p s • (V *ᵥ c s)) = (O * V) *ᵥ (∑ s, p s • c s) := by
  simp only [← mulVec_mulVec, mulVec_sum, mulVec_smul]

/-- NoPE, shared-RoPE and replicated-RoPE ratios, and the BF16 pass boundary. -/
theorem kv_compression_and_bytes :
    128 * (128 + 128) = (32768 : ℕ) ∧ 32768 + 64 = (32832 : ℕ) ∧
    128 * (128 + 128 + 64) = (40960 : ℕ) ∧ 512 + 64 = (576 : ℕ) ∧
    512 * 256 = (131072 : ℕ) ∧ 2 * 512 - 256 = (768 : ℕ) ∧
    (32768 : ℚ) / 512 = 64 ∧ (32832 : ℚ) / 576 = 57 ∧ (40960 : ℚ) / 576 = 640 / 9 ∧
    2 * 576 = (1152 : ℕ) ∧ 2 * 32832 = (65664 : ℕ) ∧ 57 * 1152 = (65664 : ℕ) ∧
    58 * 1152 = (66816 : ℕ) ∧ (65664 : ℕ) < 66816 := by norm_num

/-- Pure expanded cost for a given number of distinct rows and visible query-key pairs.
Here `a` is the row expansion cost and `w` the expanded attention width. -/
def unabsorbedFlops (H a w rows pairs : ℕ) : ℕ := 2 * H * (rows * a + pairs * w)

/-- Pure absorbed cost, with excess attention width `d` and one projection per query. -/
def absorbedFlops (H a w d B pairs : ℕ) : ℕ := 2 * H * (B * a + pairs * (w + d))

/-- Mixed schedule with an absorbed prefix of length `P` and expanded suffix of length `U`. -/
def splitFlops (H a w d B P U : ℕ) : ℕ :=
  2 * H * (B * a + U * a + B * P * (w + d) + B * U * w)

/-- The common pair cost cancels. Natural subtraction also covers the nonpositive-slope region. -/
theorem rectangular_crossover (B L : ℕ) :
    (absorbedFlops 128 131072 320 768 B (B * L) < unabsorbedFlops 128 131072 320 L (B * L) ↔
      B * (131072 + L * 768) < L * 131072) ∧
    (B * (131072 + L * 768) < L * 131072 ↔ 512 * B < L * (512 - 3 * B)) := by
  unfold absorbedFlops unabsorbedFlops
  rw [Nat.mul_sub_left_distrib, Nat.lt_sub_iff_add_lt]
  constructor <;> constructor <;> intro h <;> nlinarith only [h]

/-- Above the cutoff the expanded path strictly wins at every positive length. -/
theorem unabsorbed_wins_from_171 {B : ℕ} (hB : 171 ≤ B) (L : ℕ) :
    unabsorbedFlops 128 131072 320 L (B * L) < absorbedFlops 128 131072 320 768 B (B * L) := by
  unfold unabsorbedFlops absorbedFlops
  nlinarith [Nat.mul_le_mul_right L hB]

/-- First winning integer length, with strict inequality at the crossover. -/
theorem absorbed_first_length {B : ℕ} (hB : B ≤ 170) (L : ℕ) :
    absorbedFlops 128 131072 320 768 B (B * L) < unabsorbedFlops 128 131072 320 L (B * L) ↔
      512 * B / (512 - 3 * B) + 1 ≤ L := by
  rw [(rectangular_crossover B L).1, (rectangular_crossover B L).2, Nat.succ_le_iff,
    Nat.div_lt_iff_lt_mul (by omega)]

/-- The three first lengths, the exact tie, and opposite decisions at the long-context boundary. -/
theorem rectangular_boundary_witnesses :
    let first (B : ℕ) := 512 * B / (512 - 3 * B) + 1
    let A (B L : ℕ) := absorbedFlops 128 131072 320 768 B (B * L)
    let U (B L : ℕ) := unabsorbedFlops 128 131072 320 L (B * L)
    first 1 = 2 ∧ first 128 = 513 ∧ first 170 = 43521 ∧ A 128 512 = U 128 512 ∧
      A 170 131072 < U 170 131072 ∧ U 171 131072 < A 171 131072 := by decide

/-- Exact signed differences, endpoint dominance, and a one-query split losing to both ends. -/
theorem split_prefix_differences (H a w d B P U : ℕ) :
    let S := splitFlops H a w d B P U
    let F := unabsorbedFlops H a w (P + U) (B * (P + U))
    let A := absorbedFlops H a w d B (B * (P + U))
    (S : ℤ) - F = 2 * H * ((B : ℤ) * a - P * ((a : ℤ) - B * d)) ∧
    (S : ℤ) - A = 2 * H * U * ((a : ℤ) - B * d) ∧ min A F ≤ S ∧
    max (absorbedFlops 128 131072 320 768 1 2) (unabsorbedFlops 128 131072 320 2 2) <
      splitFlops 128 131072 320 768 1 1 1 := by
  intro S F A
  have diffF : (S : ℤ) - F = 2 * H * ((B : ℤ) * a - P * ((a : ℤ) - B * d)) := by
    simp only [S, F, splitFlops, unabsorbedFlops, Nat.cast_mul, Nat.cast_add, Nat.cast_ofNat]
    ring
  have diffA : (S : ℤ) - A = 2 * H * U * ((a : ℤ) - B * d) := by
    simp only [S, A, splitFlops, absorbedFlops, Nat.cast_mul, Nat.cast_add, Nat.cast_ofNat]
    ring
  refine ⟨diffF, diffA, ?_, by decide⟩
  rcases le_total ((B : ℤ) * d) a with h | h
  · apply (min_le_left A F).trans
    have := mul_nonneg (show (0 : ℤ) ≤ 2 * H * U by positivity) (sub_nonneg.mpr h)
    omega
  · apply (min_le_right A F).trans
    have hp := mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg (α := ℤ) P) (sub_nonpos.mpr h)
    have := mul_nonneg (show (0 : ℤ) ≤ 2 * H by positivity)
      (sub_nonneg.mpr (hp.trans (show (0 : ℤ) ≤ B * a by positivity)))
    omega

/-- For a causal chunk only the active triangle is visible. At 170 queries the first total
length is 21973, including the active chunk itself. -/
theorem causal_chunk_crossover (B P a w d : ℕ) :
    let E := B * (B + 1) / 2
    (absorbedFlops 128 a w d B (B * P + E) < unabsorbedFlops 128 a w (P + B) (B * P + E) ↔
      d * E < P * (a - B * d)) ∧
    (absorbedFlops 128 131072 320 768 170 (170 * P + 14535) <
      unabsorbedFlops 128 131072 320 (P + 170) (170 * P + 14535) ↔ 21973 ≤ P + 170) ∧
    170 * (170 + 1) / 2 = (14535 : ℕ) := by
  intro E
  unfold absorbedFlops unabsorbedFlops
  rw [Nat.mul_sub_left_distrib, Nat.lt_sub_iff_add_lt]
  exact ⟨by constructor <;> intro h <;> nlinarith only [h], by omega, by decide⟩

/-- Coordinatewise merge of two locally normalized partitions. The weights may be exponentials
of logits. Masses one and three distinguish the global mean from the unweighted mean. -/
theorem softmax_partition_merge (wp xp : Fin m → ℝ) (wu xu : Fin n → ℝ)
    (hp : 0 < ∑ i, wp i) (hu : 0 < ∑ i, wu i) :
    let Zp := ∑ i, wp i
    let Zu := ∑ i, wu i
    let Sp := ∑ i, wp i * xp i
    let Su := ∑ i, wu i * xu i
    (Sp + Su) / (Zp + Zu) = (Zp * (Sp / Zp) + Zu * (Su / Zu)) / (Zp + Zu) ∧
      (1 * 2 + 3 * 6 : ℝ) / (1 + 3) = 5 ∧ (2 + 6 : ℝ) / 2 = 4 ∧ (4 : ℝ) ≠ 5 := by
  dsimp only
  simp only [← mul_div_assoc, mul_div_cancel_left₀ _ hp.ne', mul_div_cancel_left₀ _ hu.ne']
  norm_num

/-! ## Offline gauges and coupled error transport -/

/-- Gain-free RMS normalization with a common stabilizer. -/
abbrev normVec (ε : ℝ) (x : Fin d → ℝ) := rmsNorm ε x

private theorem gram_energy (W : Matrix (Fin n) (Fin d) ℝ) (x : Fin d → ℝ) :
    normSq (W *ᵥ x) = dotProduct x ((Wᵀ * W) *ᵥ x) := by
  rw [← mulVec_mulVec, dotProduct_transpose_mulVec]
  simp only [normSq, dotProduct, sq]

/-- Orthogonal transport preserves the RMS denominator for every stabilizer. -/
theorem norm_vec_orthogonal (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1)
    (ε : ℝ) (x : Fin d → ℝ) : normVec ε (Q *ᵥ x) = Q *ᵥ normVec ε x := by
  have energy : normSq (Q *ᵥ x) = normSq x := by
    rw [gram_energy, hQ, one_mulVec]
    simp only [dotProduct, normSq, sq]
  funext i
  simp only [normVec, rmsNorm, energy, mulVec, dotProduct, ← mul_div_assoc, sum_div]

/-- Fold the learned gain and both basis changes into stored projections. The rightmost
identity directly uses the converted down-projection, with no separate rotation at inference. -/
theorem offline_gain_fold (W : Matrix (Fin m) (Fin d) ℝ) (Q : Matrix (Fin d) (Fin d) ℝ)
    (hQ : Qᵀ * Q = 1) (γ : Fin d → ℝ) (D : Matrix (Fin d) (Fin n) ℝ) (x : Fin n → ℝ) (ε : ℝ) :
    let target := W *ᵥ (fun i => γ i * normVec ε (D *ᵥ x) i)
    (W * diagonal γ * Qᵀ) *ᵥ normVec ε (Q *ᵥ (D *ᵥ x)) = target ∧
      (W * diagonal γ * Qᵀ) *ᵥ normVec ε ((Q * D) *ᵥ x) = target := by
  intro target
  rw [← mulVec_mulVec x Q D, norm_vec_orthogonal Q hQ, mulVec_mulVec, Matrix.mul_assoc, hQ,
    Matrix.mul_one, ← mulVec_mulVec]
  rw [and_self]
  exact congrArg (W *ᵥ ·) (funext (mulVec_diagonal γ _))

/-- Normalized order-two Walsh-Hadamard transform. -/
def hadamardTwo : Matrix (Fin 2) (Fin 2) ℝ :=
  let r := (Real.sqrt 2)⁻¹
  !![r, r; r, -r]

/-- Leaving unequal gains in place changes the second coordinate of the rotated input. -/
theorem unequal_gain_obstruction :
    let D := diagonal (![1, 2] : Fin 2 → ℝ)
    let x : Fin 2 → ℝ := ![1, 0]
    hadamardTwoᵀ * hadamardTwo = 1 ∧ D * hadamardTwo ≠ hadamardTwo * D ∧
      D *ᵥ (hadamardTwo *ᵥ x) ≠ hadamardTwo *ᵥ (D *ᵥ x) := by
  intro D x
  have vector : D *ᵥ (hadamardTwo *ᵥ x) ≠ hadamardTwo *ᵥ (D *ᵥ x) := by
    intro h
    have he := congrFun h 1
    norm_num [D, x, mulVec_diagonal, mulVec, dotProduct, Fin.sum_univ_two, hadamardTwo] at he
  refine ⟨?_, fun h => vector (by rw [mulVec_mulVec, h, ← mulVec_mulVec]), vector⟩
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [hadamardTwo, mul_apply, Fin.sum_univ_two, ← mul_inv, Real.mul_self_sqrt]

/-- All 128 heads consume the same error. Their squared Euclidean norms add to one Gram form. -/
theorem coupled_gram_energy (K : Fin 128 → Matrix (Fin n) (Fin d) ℝ)
    (V : Fin 128 → Matrix (Fin k) (Fin d) ℝ) (e : Fin d → ℝ) :
    (∑ h, (‖toLp 2 (K h *ᵥ e)‖ ^ 2 + ‖toLp 2 (V h *ᵥ e)‖ ^ 2)) =
      dotProduct e ((∑ h, ((K h)ᵀ * K h + (V h)ᵀ * V h)) *ᵥ e) := by
  simp only [EuclideanSpace.real_norm_sq_eq, sum_mulVec, add_mulVec,
    dotProduct_sum, dotProduct_add, ← gram_energy, normSq]

/-- Repeated first-coordinate rows have sharp gain √128. The 128 coordinate rows preserve
every unit vector. The first basis vector attains both gains. -/
theorem repeated_and_orthogonal_rows :
    let R : Matrix (Fin 128) (Fin 128) ℝ := of fun _ j => if j = 0 then 1 else 0
    let I : Matrix (Fin 128) (Fin 128) ℝ := 1
    let e : Fin 128 → ℝ := Pi.single 0 1
    (∀ x : Fin 128 → ℝ, normSq x = 1 →
      normSq (R *ᵥ x) ≤ 128 ∧ normSq (I *ᵥ x) = 1) ∧
    normSq e = 1 ∧ √(normSq (R *ᵥ e)) = √128 ∧ √(normSq (I *ᵥ e)) = 1 := by
  classical
  intro R I e
  have rep (x : Fin 128 → ℝ) : normSq (R *ᵥ x) = 128 * (x 0) ^ 2 := by
    simp [R, normSq, mulVec, dotProduct, ite_mul]
  have unit : normSq e = 1 := by simp [e, normSq, Pi.single_apply]
  refine ⟨fun x hx => ⟨?_, by simpa [I] using hx⟩, unit, ?_, ?_⟩
  · rw [rep]
    have h := single_le_sum (f := fun i => (x i) ^ 2) (fun i _ => sq_nonneg _) (mem_univ 0)
    change (x 0) ^ 2 ≤ normSq x at h
    rw [hx] at h
    linarith
  · rw [rep]
    simp [e]
  · simp [I, unit]

/-- Exact finite output change, retaining both value error and the change of attention mass. -/
theorem attention_error_decomposition (O : Fin 128 → Matrix (Fin m) (Fin k) ℝ)
    (V : Fin 128 → Matrix (Fin k) (Fin d) ℝ) (C E : Matrix (Fin t) (Fin d) ℝ)
    (p p' : Fin 128 → Fin t → ℝ) :
    (∑ h, O h *ᵥ (V h *ᵥ ((C + E)ᵀ *ᵥ p' h))) - (∑ h, O h *ᵥ (V h *ᵥ (Cᵀ *ᵥ p h))) =
      ∑ h, O h *ᵥ (V h *ᵥ (Eᵀ *ᵥ p' h + Cᵀ *ᵥ (p' h - p h))) := by
  rw [← sum_sub_distrib]
  apply sum_congr rfl
  intro h _
  simp only [transpose_add, add_mulVec, mulVec_add, mulVec_sub]
  abel

/-! ## Microscale grids and structural gauge obstructions -/

/-- Ceiling power-of-two scale, restricted to inputs whose exponent fits the scale format. -/
def ceilingDyadic (t : ℝ) : ℝ := (2 : ℝ) ^ ⌈Real.log t / Real.log 2⌉

private theorem dyadic_cell {t : ℝ} (ht : 0 < t) (e : ℤ)
    (hl : (2 : ℝ)^(e - 1) < t) (hu : t ≤ (2 : ℝ)^e) : ceilingDyadic t = 2^e := by
  unfold ceilingDyadic
  congr 1
  have hb : 0 < Real.log 2 := Real.log_pos (by norm_num)
  apply Int.ceil_eq_iff.mpr
  rw [lt_div_iff₀ hb, div_le_iff₀ hb]
  exact ⟨by simpa [Real.log_zpow] using Real.log_lt_log (by positivity) hl,
    by simpa [Real.log_zpow] using Real.log_le_log ht hu⟩

private theorem approach_ratio {a b r : ℝ} (ha : 0 < a) (hab : a < b) (hr : r < b/a) :
    ∃ t ∈ Set.Ioc a b, r < b/t := by
  by_cases hpos : 0 < r
  · have hlim : a < min b (b/r) :=
      lt_min hab ((lt_div_iff₀ hpos).mpr (by linarith [(lt_div_iff₀ ha).mp hr]))
    obtain ⟨t, hat, ht⟩ := exists_between hlim
    obtain ⟨htb, htr⟩ := lt_min_iff.mp ht
    exact ⟨t, ⟨hat, htb.le⟩, (lt_div_iff₀ (ha.trans hat)).mpr
      (by linarith [(lt_div_iff₀ hpos).mp htr])⟩
  · exact ⟨b, ⟨hab, le_rfl⟩, (not_lt.mp hpos).trans_lt (div_pos (ha.trans hab) (ha.trans hab))⟩

/-- Ceiling E8M0 scale inflation on the in-range power-of-two grid. -/
theorem e8m0_ceiling_ratio {t : ℝ} (ht : 0 < t) :
    1 ≤ ceilingDyadic t / t ∧ ceilingDyadic t / t < 2 ∧
    ∀ r : ℝ, r < 2 → ∃ y ∈ Set.Ioc (1 : ℝ) 2, r < ceilingDyadic y / y := by
  have sharp (r : ℝ) (hr : r < 2) : ∃ y ∈ Set.Ioc (1 : ℝ) 2, r < ceilingDyadic y / y := by
    obtain ⟨y, hy, hyr⟩ := approach_ratio (by norm_num : (0 : ℝ) < 1) (by norm_num : (1 : ℝ) < 2)
      (by simpa using hr)
    have hypos : 0 < y := (by norm_num : (0 : ℝ) < 1).trans hy.1
    have cell := dyadic_cell hypos 1 (by simpa using hy.1) (by simpa using hy.2)
    exact ⟨y, hy, by simpa [cell] using hyr⟩
  let k := ⌈Real.log t / Real.log 2⌉
  have hb : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have h₁ : Real.log t ≤ (k : ℝ) * Real.log 2 := (div_le_iff₀ hb).mp (Int.le_ceil _)
  have h₂ := mul_lt_mul_of_pos_right (Int.ceil_lt_add_one (Real.log t / Real.log 2)) hb
  rw [add_mul, div_mul_cancel₀ _ hb.ne', one_mul] at h₂
  change 1 ≤ (2 : ℝ) ^ k / t ∧ (2 : ℝ) ^ k / t < 2 ∧ _
  rw [le_div_iff₀ ht, one_mul, div_lt_iff₀ ht,
    ← Real.log_le_log_iff ht (by positivity), ← Real.log_lt_log_iff (by positivity) (by positivity),
    Real.log_zpow, Real.log_mul (by norm_num) ht.ne']
  exact ⟨h₁, by linarith, sharp⟩

/-- Round upward on the E4M3 normal binade of exponent `e`, with three stored fraction bits. -/
def ceilingNormalE4m3 (e : ℤ) (t : ℝ) : ℝ :=
  let step := (2 : ℝ)^e / 8
  step * ⌈t / step⌉

/-- Adjacent normal E4M3 scales have significands (8+j)/8 and (9+j)/8.
The midpoint bounds the nearest inflation for either tie choice. In the first cell
both bounds are approached by inputs that round strictly upward. -/
theorem e4m3_adjacent_ratios (e : ℤ) (j : Fin 8) :
    let b := (2 : ℝ) ^ e / 8
    let u := b * (8 + (j.val : ℝ))
    let v := b * (9 + (j.val : ℝ))
    v / u ≤ 9 / 8 ∧ 2 * v / (u + v) ≤ 18 / 17 ∧
    (∀ t, u < t → t ≤ v → ceilingNormalE4m3 e t = v ∧ 1 ≤ v / t ∧ v / t < 9 / 8 ∧
      ∀ s, (s = u ∨ s = v) → |s - t| ≤ min |u - t| |v - t| → s / t ≤ 18 / 17) ∧
    (∀ r : ℝ, r < 9/8 → ∃ t ∈ Set.Ioc (1 : ℝ) (9/8), r < (9/8)/t) ∧
    (∀ r : ℝ, r < 18/17 → ∃ t ∈ Set.Ioc (17/16 : ℝ) (9/8), r < (9/8)/t) ∧
    (18 : ℝ) / 17 < 17 / 16 := by
  intro b u v
  have hb : 0 < b := by positivity
  have hu : 0 < u := by positivity
  have hv : 0 < v := by positivity
  have gap : 8 * v ≤ 9 * u := by
    dsimp [u, v]
    nlinarith [mul_nonneg hb.le (Nat.cast_nonneg (α := ℝ) j.val)]
  refine ⟨(div_le_iff₀ hu).mpr (by linarith), (div_le_iff₀ (add_pos hu hv)).mpr (by linarith),
    ?_, fun r hr => approach_ratio (by norm_num) (by norm_num) (by simpa using hr),
    fun r hr => approach_ratio (by norm_num) (by norm_num) (by norm_num; linarith), by norm_num⟩
  intro t hut htv
  have ht := hu.trans hut
  have code : ⌈t / b⌉ = 9 + (j.val : ℤ) := by
    apply Int.ceil_eq_iff.mpr
    dsimp [u] at hut
    dsimp [v] at htv
    push_cast
    rw [lt_div_iff₀ hb, div_le_iff₀ hb]
    constructor <;> linarith
  refine ⟨?_, (le_div_iff₀ ht).mpr (by linarith), (div_lt_iff₀ ht).mpr (by linarith), ?_⟩
  · change b * (⌈t / b⌉ : ℝ) = v
    rw [code]
    push_cast
    rfl
  rintro s (rfl | rfl) h
  · exact (div_le_iff₀ ht).mpr (by linarith)
  · have dist := h.trans (min_le_left ..)
    rw [abs_of_nonneg (sub_nonneg.mpr htv), abs_of_nonpos (sub_nonpos.mpr hut.le)] at dist
    exact (div_le_iff₀ ht).mpr (by linarith)

/-- Nearest absolute error on the signed E2M1 grid. Symmetry reduces the search to the
eight distinct magnitudes, and either choice at a midpoint has the same error. -/
def e2m1Error (x : ℝ) : ℝ :=
  let y := |x|
  min y (min |y - 1/2| (min |y - 1| (min |y - 3/2| (min |y - 2|
    (min |y - 3| (min |y - 4| |y - 6|))))))

/-- Radius on the normalized interval of peak `z`. -/
def peakRadius (z : ℝ) : ℝ := max (1/2) (min 1 (z - 4))

private theorem grid_cover {x z : ℝ} (hx : |x| ≤ z) (hz : z ≤ 6) :
    e2m1Error x ≤ peakRadius z := by
  let r := peakRadius z
  have half : 1/2 ≤ r := le_max_left ..
  have top : min 1 (z - 4) ≤ r := le_max_right ..
  have endCell : |x| ≤ 4 + r ∨ 1 ≤ r := by
    rcases le_total 1 (z - 4) with h | h
    · exact Or.inr (by rwa [min_eq_left h] at top)
    · rw [min_eq_right h] at top
      exact Or.inl (by linarith)
  change e2m1Error x ≤ r
  simp only [e2m1Error, min_le_iff, abs_le]
  grind

private theorem top_cell_error {z : ℝ} (hl : 4 ≤ z) (hu : z ≤ 5) :
    e2m1Error z = z - 4 := by
  rw [e2m1Error, abs_of_nonneg (by linarith : 0 ≤ z)]
  rw [abs_of_nonpos (show z - 6 ≤ 0 by linarith), abs_of_nonneg (sub_nonneg.mpr hl)]
  apply le_antisymm
  · simp [min_le_iff]
  · simp only [le_min_iff]
    repeat' constructor
    all_goals first | linarith | exact le_trans (by linarith) (le_abs_self _)

private theorem radius_attained {z : ℝ} (hl : 3 < z) :
    ∃ y : ℝ, 0 ≤ y ∧ y ≤ z ∧ e2m1Error y = peakRadius z := by
  rcases le_total z (9/2) with h | h
  · refine ⟨5/2, by norm_num, by linarith, ?_⟩
    rw [peakRadius, max_eq_left ((min_le_right ..).trans (by linarith))]
    norm_num [e2m1Error]
  · rcases le_total z 5 with h' | h'
    · refine ⟨z, by linarith, le_rfl, ?_⟩
      rw [top_cell_error (by linarith) h', peakRadius, min_eq_right (by linarith),
        max_eq_right (by linarith)]
    · refine ⟨5, by norm_num, h', ?_⟩
      rw [peakRadius, min_eq_left (by linarith)]
      norm_num [e2m1Error]

private theorem scaled_peak_maximum {s M : ℝ} (hs : 0 < s) (hl : 3 < M / s) (hu : M / s ≤ 6) :
    IsGreatest ((fun x => s * e2m1Error (x / s)) '' {x : ℝ | |x| ≤ M})
      (s * peakRadius (M / s)) := by
  obtain ⟨y, hy, hyz, hey⟩ := radius_attained hl
  refine ⟨⟨y * s, ?_, ?_⟩, ?_⟩
  · change |y * s| ≤ M
    rw [abs_of_nonneg (mul_nonneg hy hs.le)]
    exact (le_div_iff₀ hs).mp hyz
  · simp [hs.ne', hey]
  · rintro _ ⟨x, hx, rfl⟩
    apply mul_le_mul_of_nonneg_left _ hs.le
    apply grid_cover _ hu
    rw [abs_div, abs_of_pos hs]
    exact div_le_div_of_nonneg_right hx hs.le

/-- The worst absolute error is an attained maximum on the entire signed interval.
Its ratio to the ideal-scale radius M/6 is at most 6/5, with equality at z = 5.
A peak of five gives an in-range dyadic ceiling scale of one. -/
theorem e2m1_fixed_peak {s M : ℝ} (hs : 0 < s) (hl : 3 < M / s) (hu : M / s ≤ 6) :
    IsGreatest ((fun x => s * e2m1Error (x / s)) '' {x : ℝ | |x| ≤ M})
      (s * peakRadius (M / s)) ∧
    IsGreatest ((fun x => (M/6) * e2m1Error (x / (M/6))) '' {x : ℝ | |x| ≤ M}) (M/6) ∧
    s * peakRadius (M / s) / (M / 6) ≤ 6 / 5 ∧
    s * peakRadius 5 / ((5 * s) / 6) = 6 / 5 ∧ ceilingDyadic (5/6) = 1 := by
  let z := M / s
  have hz : M = z * s := (div_mul_cancel₀ _ hs.ne').symm
  have hM : 0 < M := by linarith [(lt_div_iff₀ hs).mp hl]
  have rideal : M / (M/6) = 6 := by field_simp
  have ideal := scaled_peak_maximum (s := M/6) (M := M) (by positivity)
    (by rw [rideal]; norm_num) (by rw [rideal])
  rw [rideal, show peakRadius 6 = 1 by norm_num [peakRadius], mul_one] at ideal
  refine ⟨scaled_peak_maximum hs hl hu, ideal, ?_, ?_, ?_⟩
  · have hr : peakRadius z ≤ z / 5 := by
      apply max_le (by dsimp [z]; linarith)
      rcases le_total z 5 with h | h
      · exact (min_le_right ..).trans (by linarith)
      · exact (min_le_left ..).trans (by linarith)
    apply (div_le_iff₀ (show 0 < M / 6 by positivity)).mpr
    nlinarith only [mul_le_mul_of_nonneg_left hr hs.le, hz]
  · norm_num [peakRadius]
    field_simp
  · simpa using dyadic_cell (by norm_num : 0 < (5/6 : ℝ)) 0 (by norm_num) (by norm_num)

/-- With tensor scale one the blocks (9,9) and (4,1) reverse the ordering of the two MSEs.
The inequalities certify the ceiling cells for the ideal peak/6 scales. -/
theorem e2m1_mse_reversal :
    let mse (s x y : ℝ) := ((s * e2m1Error (x/s))^2 + (s * e2m1Error (y/s))^2) / 2
    (1 : ℝ) < 9/6 ∧ 9/6 ≤ (2 : ℝ) ∧ (11/8 : ℝ) < 9/6 ∧ (9/6 : ℝ) = 12/8 ∧
    (1/2 : ℝ) < 4/6 ∧ 4/6 ≤ (1 : ℝ) ∧ (10/16 : ℝ) < 4/6 ∧ 4/6 ≤ (11/16 : ℝ) ∧
    mse (ceilingDyadic (9/6)) 9 9 = 1 ∧ mse (ceilingNormalE4m3 0 (9/6)) 9 9 = 0 ∧ mse (ceilingDyadic (4/6)) 4 1 = 0 ∧
    mse (ceilingNormalE4m3 (-1) (4/6)) 4 1 = 17/2048 ∧ (0 : ℝ) < 17/2048 := by
  rw [dyadic_cell (by norm_num : 0 < (9/6 : ℝ)) 1 (by norm_num) (by norm_num),
    dyadic_cell (by norm_num : 0 < (4/6 : ℝ)) 0 (by norm_num) (by norm_num)]
  norm_num [ceilingNormalE4m3, e2m1Error]

/-- At a fixed depthwise lag unequal taps force the off-block entries of the gauge to vanish. -/
theorem depthwise_tap_obstruction (tap : Fin d → ℝ) (Q : Matrix (Fin d) (Fin d) ℝ)
    (h : diagonal tap * Q = Q * diagonal tap) : ∀ i j, tap i ≠ tap j → Q i j = 0 := by
  intro i j hij
  have entry := congrFun (congrFun h i) j
  rw [diagonal_mul, mul_diagonal] at entry
  exact (mul_eq_zero.mp (show (tap i - tap j) * Q i j = 0 by linarith)).resolve_left
    (sub_ne_zero.mpr hij)

/-- On the first basis vector Hadamard transport changes SiLU and sigmoid. The clamp at
ten changes the inverse-rescaled up branch at input eight. -/
theorem nonlinear_gauge_obstructions :
    let x : Fin 2 → ℝ := ![1, 0]
    silu ∘ (hadamardTwo *ᵥ x) ≠ hadamardTwo *ᵥ (silu ∘ x) ∧
    sigmoid ∘ (hadamardTwo *ᵥ x) ≠ hadamardTwo *ᵥ (sigmoid ∘ x) ∧
    max (-10 : ℝ) (min 10 (2 * 8)) / 2 = 5 ∧ max (-10 : ℝ) (min 10 8) = 8 ∧ (5 : ℝ) ≠ 8 := by
  intro x
  let r := (Real.sqrt 2)⁻¹
  have hr : 0 < r := by positivity
  have hr1 : r < 1 := by
    apply (inv_lt_one₀ (by positivity)).mpr
    nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2), Real.sqrt_nonneg 2]
  have sil : silu r < r * silu 1 := by
    have hex := Real.exp_lt_exp.mpr (neg_lt_neg hr1)
    simp only [silu, ← mul_div_assoc, mul_one]
    exact div_lt_div_of_pos_left hr (by positivity) (by linarith)
  have sig : sigmoid r > r * (sigmoid 1 - sigmoid 0) := by
    have he := Real.exp_lt_one_iff.mpr (neg_lt_zero.mpr hr)
    have s0 : sigmoid 0 = 1/2 := by norm_num [sigmoid]
    have sr : 1/2 < sigmoid r := by
      unfold sigmoid
      exact div_lt_div_of_pos_left (by norm_num) (by positivity) (by linarith)
    have s1 := (GDNContractiveQuantAndDecay.sigmoid_mem_unit 1).2
    rw [s0]
    nlinarith [mul_lt_mul_of_pos_left s1 hr]
  refine ⟨?_, ?_, by norm_num⟩
  · intro h
    have he := congrFun h 0
    simp [x, hadamardTwo, mulVec, dotProduct, Fin.sum_univ_two, show silu 0 = 0 by simp [silu]] at he
    exact sil.ne he
  · intro h
    have he := congrFun h 1
    simp [x, hadamardTwo, mulVec, dotProduct, Fin.sum_univ_two] at he
    change sigmoid r = r * sigmoid 1 + -(r * sigmoid 0) at he
    linarith

/-- A positive four-branch HC post-vector acquires two negative entries. -/
theorem hc_hadamard_obstruction :
    let H : Matrix (Fin 4) (Fin 4) ℝ := (1/2 : ℝ) •
      !![1, 1, 1, 1; 1, -1, 1, -1; 1, 1, -1, -1; 1, -1, -1, 1]
    let x : Fin 4 → ℝ := ![1/10, 9/10, 1/10, 1/10]
    H *ᵥ x = ![3/5, -2/5, 2/5, -2/5] ∧ (∀ i, 0 < x i) ∧ (H *ᵥ x) 1 < 0 := by
  intro H x
  have he : H *ᵥ x = ![3/5, -2/5, 2/5, -2/5] := by
    ext i
    fin_cases i <;> norm_num [H, x, mulVec, dotProduct, Fin.sum_univ_succ]
  refine ⟨he, ?_, by rw [he]; norm_num⟩
  intro i
  fin_cases i <;> norm_num [x]

/-- On an active RoPE plane, the orthogonal reflection has commutator twice a signed
isometry against a quarter-turn. Every Euclidean vector is stretched by exactly two. -/
theorem rope_reflection_commutator :
    let D := ProjectionAlgebraAndGauges.diag2 1 (-1)
    let J := ProjectionAlgebraAndGauges.rot2 (Real.pi / 2)
    Dᵀ * D = 1 ∧ J * D ≠ D * J ∧
      ∀ x : Fin 2 → ℝ, ‖toLp 2 ((J * D - D * J) *ᵥ x)‖ = 2 * ‖toLp 2 x‖ := by
  intro D J
  have comm : J * D - D * J = (2 : ℝ) • ProjectionAlgebraAndGauges.swap2 := by
    convert ProjectionAlgebraAndGauges.rope_gain_commutator (Real.pi / 2) 1 (-1) using 2
    norm_num
  refine ⟨?_, ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;> norm_num [D, ProjectionAlgebraAndGauges.diag2, mul_diagonal]
  · intro h
    have he := congrFun (congrFun comm 0) 1
    rw [h, sub_self] at he
    norm_num [ProjectionAlgebraAndGauges.swap2] at he
  · intro x
    rw [comm]
    apply (sq_eq_sq₀ (norm_nonneg _) (by positivity)).mp
    simp [mul_pow, EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two,
      ProjectionAlgebraAndGauges.swap2, dotProduct]
    ring

/-! ## Mantissa bypass and the K64 flush contract -/

open QSAExactDeadWorkAndSchedule (normalF32Value f32Quantum)

/-- Addition to the magic word bijects the signed interval with the complete fraction field.
Decoding the actual word and subtracting the bias recovers the integer. At the first upper
endpoint the field wraps, and one step farther the next binade has spacing two. -/
theorem mantissa_bypass_bijection :
    let h : ℤ := 2^22
    let M : ℤ := 3 * h
    let word (n : ℤ) := (0x4B400000 + n).toNat
    h = 4194304 ∧ M = 12582912 ∧
    (∀ n, -h ≤ n → n < h → 0 ≤ h + n ∧ h + n < 2^23 ∧ M + n = 2^23 + (h + n) ∧
      (word n % 2^23 : ℕ) = (h + n).toNat ∧ normalF32Value (word n) - M = n) ∧
    (∀ f : ℤ, 0 ≤ f → f < 2^23 → ∃! n : ℤ, (-h ≤ n ∧ n < h) ∧ h + n = f) ∧
    32 * 127^2 = (516128 : ℤ) ∧ 516128 < h ∧ 32 * 12 * 127 = (48768 : ℤ) ∧ 48768 < h ∧
    (∀ x y : Fin 32 → ℤ, (∀ i, |x i| ≤ 127 ∧ |y i| ≤ 127) → |∑ i, x i * y i| ≤ 516128) ∧
    (∀ x y : Fin 32 → ℤ, (∀ i, |x i| ≤ 12 ∧ |y i| ≤ 127) → |∑ i, x i * y i| ≤ 48768) ∧
    h + h = 2^23 ∧ word h % 2^23 = 0 ∧ M + (h + 1) = 2^24 + 1 ∧
    normalF32Value (word (h + 1)) - normalF32Value (word h) = 2 ∧
    roundBinary32 (M + (h + 1)) = 2^24 := by
  intro h M word
  refine ⟨rfl, rfl, ?_, ?_, by decide, by decide, by decide, by decide, ?_, ?_, by decide +kernel⟩
  · intro n hn hu
    change -4194304 ≤ n at hn
    change n < 4194304 at hu
    have expField : word n / 2^23 = 150 := by dsimp [word]; omega
    have frac : (word n % 2^23 : ℕ) = (h + n).toNat := by dsimp [word, h]; omega
    refine ⟨by dsimp [h]; omega, by dsimp [h]; omega, by dsimp [M, h]; omega, frac, ?_⟩
    rw [normalF32Value, expField, frac]
    have hn' : 0 ≤ h + n := by dsimp [h]; omega
    have fieldValue : ((h + n).toNat : ℚ) = (h : ℚ) + n := by
      exact_mod_cast Int.toNat_of_nonneg hn'
    simp only [Nat.cast_add, fieldValue]
    norm_num [f32Quantum, M, h]
    ring
  · intro f hf hu
    refine ⟨f - h, ⟨⟨by omega, by dsimp [h]; omega⟩, by omega⟩, ?_⟩
    rintro n ⟨_, he⟩
    omega
  · intro x y hxy
    simpa using integer_partial_sum_bound univ x y 127 127 (fun i _ => hxy i)
  · intro x y hxy
    simpa using integer_partial_sum_bound univ x y 12 127 (fun i _ => hxy i)

/-- All TF32-by-BF16 products in this K64 dot are binary32 fixed points.
The odd sum lies in the spacing-two binade and rounds down by one. -/
theorem tf32_k64_odd_sum :
    let a : ℕ := 2047 * 255
    let b : ℕ := 2046 * 255
    let S := 63 * a + b
    2047 < (2^11 : ℕ) ∧ 255 < (2^8 : ℕ) ∧ roundBinary32 a = a ∧ roundBinary32 b = b ∧
    S = 33406785 ∧ S % 2 = 1 ∧ 2^24 < S ∧ S < 2^25 ∧ roundBinary32 S = S - 1 := by
  decide +kernel

/-- Nearest-even rational model for a finite binary result with the given fraction width
and minimum spacing exponent. Use (23, −149) for binary32 and (52, −1074) for binary64. -/
def roundFiniteBinary (frac : ℕ) (minExp : ℤ) (x : ℚ) : ℚ :=
  let guess : ℤ := (x.num.natAbs.log2 : ℤ) - x.den.log2
  let exponent := if |x| < (2 : ℚ) ^ guess then guess - 1 else guess
  let ulp : ℚ := 2 ^ max minExp (exponent - frac)
  ulp * nearestEven (x / ulp)

private theorem exact_integer_step (n e : ℤ) (he : e ≤ 0) :
    (2 : ℚ)^e * nearestEven ((n : ℚ) / 2^e) = n := by
  let k := (-e).toNat
  have ek : e = -(k : ℤ) := by dsimp [k]; omega
  rw [ek, zpow_neg, zpow_natCast, div_inv_eq_mul]
  have hn (v : ℤ) : nearestEven (v : ℚ) = v := by simp [nearestEven]
  rw [show (n : ℚ) * 2^k = ((n * 2^k : ℤ) : ℚ) by push_cast; rfl, hn]
  push_cast
  field_simp

private theorem exact_integer_round {frac : ℕ} {minExp : ℤ} (hmin : minExp ≤ 0)
    (n : ℤ) (hn : |n| < (2 : ℤ)^(frac + 1)) : roundFiniteBinary frac minExp n = n := by
  have habs : n.natAbs < 2^(frac + 1) := by
    exact_mod_cast (show (n.natAbs : ℤ) < 2^(frac + 1) by rwa [Int.natCast_natAbs])
  have bits : n.natAbs.log2 ≤ frac := by
    by_cases h : n.natAbs = 0
    · simp [h]
    · exact Nat.le_of_lt_succ ((Nat.log2_lt h).mpr habs)
  apply exact_integer_step
  simp only [Rat.num_intCast, Rat.den_intCast, show Nat.log2 1 = 0 by rfl, Nat.cast_zero, sub_zero]
  split_ifs <;> omega

/-- Every subset of the 64 signed products is exact at digit bound 512, including the
endpoint of the consecutive-integer range. Widening each such partial to binary64 is exact.
At bound 513 an odd full sum rounds up by one. -/
theorem centered_k64_flush_boundary (I : Finset (Fin 64)) (x y : Fin 64 → ℤ)
    (h : ∀ i ∈ I, |x i| ≤ 512 ∧ |y i| ≤ 512) :
    let S := ∑ i ∈ I, x i * y i
    (64 : ℤ) * 512^2 = 2^24 ∧ |S| ≤ 2^24 ∧ roundBinary32 S = S ∧
    roundFiniteBinary 52 (-1074) (roundBinary32 S) = S ∧
    let bad : ℕ := 63 * 513^2 + 513 * 512
    bad = 16842303 ∧ bad % 2 = 1 ∧ 2^24 < bad ∧ roundBinary32 bad = bad + 1 := by
  intro S
  have bound := integer_partial_sum_bound I x y 512 512 h
  have size : I.card ≤ 64 := (card_le_univ I).trans_eq (Fintype.card_fin 64)
  have hS : |S| ≤ 2^24 := by dsimp [S]; omega
  have f32 : roundBinary32 S = S := by
    rcases lt_or_eq_of_le hS with hlt | heq
    · exact exact_integer_round (frac := 23) (minExp := -149) (by decide) S hlt
    · rcases le_total 0 S with hs | hs
      · rw [abs_of_nonneg hs] at heq
        rw [heq]
        decide +kernel
      · rw [abs_of_nonpos hs] at heq
        rw [show S = -(2^24) by omega]
        decide +kernel
  refine ⟨by decide, hS, f32, ?_, by decide +kernel⟩
  rw [f32]
  exact exact_integer_round (by decide) S (by omega)

/-- The first nearest-even binary32 chunk loses one. Binary64 widening, cancellation
with the second chunk, and final binary32 rounding preserve the resulting zero. -/
theorem two_flush_loss :
    let a : ℚ := 2^24
    let first := roundBinary32 (a + 1)
    let second := roundBinary32 (-a)
    let wide := roundFiniteBinary 52 (-1074)
    first = a ∧ second = -a ∧ wide first = a ∧ wide second = -a ∧
    wide (wide first + wide second) = 0 ∧ roundBinary32 (wide (wide first + wide second)) = 0 ∧
    (a + 1) + (-a) = 1 := by decide +kernel

end

end MLResearch.MLAGaugeMicroscalingAndExactPath
