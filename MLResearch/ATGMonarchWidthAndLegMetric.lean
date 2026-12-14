/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.Matrix.Normed
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Reindex
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic

/-! # Batch 32, Track 110 — Monarch width and the LegOpt metric

The block Gram is formed from moment-normalized directions. The final section
states separate conditions on the metric used for a descent estimate.
-/

namespace MLResearch.ATGMonarchWidthAndLegMetric

open Matrix
noncomputable section

/-- Real square matrix of order `k`. -/
abbrev Block (k : ℕ) := Matrix (Fin k) (Fin k) ℝ

section Width

variable {a b : ℕ}

/-- Exchange the two axes between stages. -/
def swap (a b : ℕ) : Fin a × Fin b ≃ Fin b × Fin a := Equiv.prodComm _ _

/-- In grid order the first index selects the block. -/
def blockA (A : Fin a → Block b) : Matrix (Fin a × Fin b) (Fin a × Fin b) ℝ :=
  reindexAlgEquiv ℝ ℝ (swap a b).symm (blockDiagonal A)

/-- The second stage in transposed grid order. -/
def blockB (B : Fin b → Block a) : Matrix (Fin b × Fin a) (Fin b × Fin a) ℝ :=
  blockA B

/-- Transport the second stage back to the original coordinates and compose. -/
def monarchMat (A : Fin a → Block b) (B : Fin b → Block a) :=
  reindexAlgEquiv ℝ ℝ (swap a b).symm (blockB B) * blockA A

variable (A : Fin a → Block b) (B : Fin b → Block a)

theorem monarch_entry (r i : Fin a) (k j : Fin b) :
    monarchMat A B (r, k) (i, j) = B k r i * A i k j := by
  change (blockDiagonal B * blockA A) (r, k) (i, j) = _
  rw [Matrix.mul_apply, Fintype.sum_prod_type]
  change (∑ p, ∑ q, (if k = q then B k r p else 0) *
    (if p = i then A p q j else 0)) = _
  simp [ite_mul, mul_ite]

/-- One parameter and one MAC per local coefficient, for each of the two stages. -/
def branchCost (a b : ℕ) : ℕ :=
  (∑ _ : Fin a, ∑ _ : Fin b, b) + ∑ _ : Fin b, ∑ _ : Fin a, a

theorem width_counts (a b : ℕ) :
    branchCost a b = a * b ^ 2 + b * a ^ 2 ∧
    a * b ^ 2 + b * a ^ 2 = (a * b) * (a + b) ∧
    2 * branchCost a b = 2 * (a * b) * (a + b) := by
  simp only [branchCost, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  exact ⟨by ring, by ring, by ring⟩

theorem width_balance (a b : ℕ) :
    4 * (↑(a * b) : ℝ) ≤ ((a : ℝ) + b) ^ 2 ∧
    (((a : ℝ) + b) ^ 2 = 4 * (↑(a * b) : ℝ) ↔ a = b) ∧
    2 * Real.sqrt (a * b : ℕ) ≤ (a : ℝ) + b ∧
    ((a : ℝ) + b = 2 * Real.sqrt (a * b : ℕ) ↔ a = b) := by
  push_cast
  have hd : ((a : ℝ) + b) ^ 2 - 4 * (a * b : ℝ) = ((a : ℝ) - b) ^ 2 := by ring
  have he : ((a : ℝ) + b) ^ 2 = 4 * (a * b : ℝ) ↔ a = b := by
    rw [← sub_eq_zero, hd, sq_eq_zero_iff, sub_eq_zero, Nat.cast_inj]
  have hs := Real.sq_sqrt (show 0 ≤ (a : ℝ) * b by positivity)
  have hge := sq_nonneg ((a : ℝ) - b)
  refine ⟨by nlinarith, he, by nlinarith, ?_⟩
  rw [← he]
  constructor
  · intro h
    rw [h, mul_pow, hs]
    norm_num
  · intro h
    nlinarith [Real.sqrt_nonneg ((a : ℝ) * b)]

theorem monarch_isUnit_iff :
    IsUnit (monarchMat A B) ↔ (∀ i, IsUnit (A i)) ∧ (∀ k, IsUnit (B k)) := by
  change IsUnit (blockDiagonal B * blockA A) ↔ _
  simp only [isUnit_iff_isUnit_det, det_mul, blockA, det_reindexAlgEquiv,
    det_blockDiagonal, isUnit_iff_ne_zero, mul_ne_zero_iff, Finset.prod_ne_zero_iff,
    Finset.mem_univ, forall_const]
  exact and_comm

private theorem blocks_cancel (h : ∀ i, IsUnit (A i)) :
    blockDiagonal A * blockDiagonal (fun i => (A i)⁻¹) = 1 := by
  rw [← blockDiagonal_mul]
  have hc : (fun i => A i * (A i)⁻¹) = 1 :=
    funext fun i => mul_nonsing_inv _ ((isUnit_iff_isUnit_det _).mp (h i))
  rw [hc, blockDiagonal_one]

/-- In the original grid, the inverse first undoes the second stage. -/
theorem monarch_inverse (hA : ∀ i, IsUnit (A i)) (hB : ∀ k, IsUnit (B k)) :
    (monarchMat A B)⁻¹ =
      blockA (fun i => (A i)⁻¹) * reindexAlgEquiv ℝ ℝ (swap a b).symm
        (blockB (fun k => (B k)⁻¹)) := by
  apply inv_eq_right_inv
  change blockDiagonal B * blockA A *
    (blockA (fun i => (A i)⁻¹) * blockDiagonal (fun k => (B k)⁻¹)) = _
  rw [← mul_assoc, mul_assoc (blockDiagonal B), blockA, blockA, ← map_mul,
    blocks_cancel A hA, map_one, mul_one, blocks_cancel B hB]

/-- All-ones `m × m` real matrix. -/
def ones (m : ℕ) : Block m := of fun _ _ => 1

/-- Strictly positive rank-one perturbation `I + 1 1ᵀ` of order `m`. -/
def J (m : ℕ) : Block m := 1 + ones m

theorem J_inverse (m : ℕ) :
    IsUnit (J m) ∧ (J m)⁻¹ = 1 - (1 / ((m : ℝ) + 1)) • ones m := by
  have hsq : ones m * ones m = (m : ℝ) • ones m := by
    ext i j
    simp [ones, Matrix.mul_apply]
  have h : J m * (1 - (1 / ((m : ℝ) + 1)) • ones m) = 1 := by
    rw [J, add_mul, one_mul, mul_sub, mul_one, mul_smul_comm, hsq, smul_smul]
    ext i j
    simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
    field_simp
    ring
  exact ⟨(isUnit_iff_isUnit_det _).mpr (isUnit_det_of_right_inverse h), inv_eq_right_inv h⟩

/-- All coefficients are at least one, even though each slice has rank at most one. -/
theorem positive_full_rank (a b : ℕ) :
    let M := monarchMat (fun _ : Fin a => J b) (fun _ : Fin b => J a)
    IsUnit M ∧ M.rank = a * b ∧ ∀ x y, 1 ≤ M x y := by
  have hu := (monarch_isUnit_iff (fun _ : Fin a => J b) (fun _ : Fin b => J a)).mpr
    ⟨fun _ => (J_inverse b).1, fun _ => (J_inverse a).1⟩
  refine ⟨hu, by simpa using rank_of_isUnit _ hu, ?_⟩
  rintro ⟨r, k⟩ ⟨i, j⟩
  rw [monarch_entry]
  have hj (m : ℕ) (p q : Fin m) : 1 ≤ J m p q := by
    simp [J, ones, Matrix.one_apply]
    split <;> norm_num
  exact one_le_mul_of_one_le_of_one_le (hj _ _ _) (hj _ _ _)

theorem deficient_not_unit (M : Matrix (Fin a × Fin b) (Fin a × Fin b) ℝ)
    (h : M.rank < a * b) : ¬ IsUnit M := by
  intro hu
  rw [rank_of_isUnit M hu] at h
  simp at h

theorem slice_minor (i : Fin a) (k : Fin b) (r₁ r₂ : Fin a) (j₁ j₂ : Fin b) :
    monarchMat A B (r₁, k) (i, j₁) * monarchMat A B (r₂, k) (i, j₂) -
    monarchMat A B (r₁, k) (i, j₂) * monarchMat A B (r₂, k) (i, j₁) = 0 := by
  simp only [monarch_entry]
  ring

/-- Even an arbitrary selection of two rows and columns cannot realize this slice. -/
theorem no_identity_slice (i : Fin a) (k : Fin b) (r : Fin 2 → Fin a) (j : Fin 2 → Fin b) :
    ¬ ∀ p q, monarchMat A B (r p, k) (i, j q) = (1 : Block 2) p q := by
  intro h
  have hz := slice_minor A B i k (r 0) (r 1) (j 0) (j 1)
  norm_num [h, Matrix.one_apply] at hz

end Width

section LegOpt

open scoped Matrix.Norms.Frobenius ComplexOrder
variable {k : ℕ} {S Q : Block k}

/-- One refresh. The input is the bias-corrected Adam direction. -/
def refresh (S U : Block k) : Block k :=
  (0.85 : ℝ) • S + (0.15 : ℝ) • ((k : ℝ)⁻¹ • (Uᵀ * U))

theorem refresh_psd (hS : S.PosSemidef) (U : Block k) : (refresh S U).PosSemidef := by
  have hg : (Uᵀ * U).PosSemidef := by
    simpa only [conjTranspose_eq_transpose_of_trivial] using posSemidef_conjTranspose_mul_self U
  exact (hS.smul (by norm_num : (0 : ℝ) ≤ 0.85)).add
    ((hg.smul (by positivity : 0 ≤ (k : ℝ)⁻¹)).smul (by norm_num : (0 : ℝ) ≤ 0.15))

theorem ema_psd (G U : ℕ → Block k) (tick : ℕ → Bool) (initial : G 0 = 0)
    (step : ∀ t, G (t + 1) = if tick t then refresh (G t) (U t) else G t) (t : ℕ) :
    (G t).PosSemidef := by
  induction t with
  | zero => rw [initial]; exact .zero
  | succ t ih =>
    rw [step]
    split
    · exact refresh_psd ih _
    · exact ih

theorem damped_metric (hS : S.PosSemidef) :
    (1 + S).PosDef ∧ IsUnit (1 + S) ∧
    ∀ x : Fin k → ℝ, x ≠ 0 → 0 < x ⬝ᵥ ((1 + S) *ᵥ x) := by
  have h := PosDef.one.add_posSemidef hS
  exact ⟨h, h.isUnit, fun _ hx => by simpa using h.dotProduct_mulVec_pos hx⟩

theorem damped_eigenvalues (hS : S.PosSemidef) (i : Fin k) :
    1 ≤ (damped_metric hS).1.isHermitian.eigenvalues i := by
  let h := (damped_metric hS).1.isHermitian
  let v := h.eigenvectorBasis i
  have hv : star v.ofLp ⬝ᵥ v.ofLp = 1 := by
    rw [dotProduct_comm, ← EuclideanSpace.inner_eq_star_dotProduct, real_inner_self_eq_norm_sq,
      show ‖v‖ = 1 from h.eigenvectorBasis.orthonormal.1 i, one_pow]
  rw [h.eigenvalues_eq i, add_mulVec, one_mulVec, dotProduct_add, hv]
  simpa using hS.re_dotProduct_nonneg v.ofLp

/-- The square of the Frobenius norm as a trace. -/
theorem frobenius_sq (X : Block k) : ‖X‖ ^ 2 = (X * Xᵀ).trace := by
  rw [frobenius_norm_def, ← Real.sqrt_eq_rpow, Real.sq_sqrt (by positivity)]
  simp [trace, Matrix.mul_apply, pow_two]

theorem trace_cauchy (X Y : Block k) : (X * Yᵀ).trace ≤ ‖X‖ * ‖Y‖ := by
  have h := Real.sum_mul_le_sqrt_mul_sqrt Finset.univ
    (fun p : Fin k × Fin k => X p.1 p.2) (fun p => Y p.1 p.2)
  simpa only [trace, diag_apply, Matrix.mul_apply, transpose_apply, frobenius_norm_def,
    ← Real.sqrt_eq_rpow, Real.rpow_two, Real.norm_eq_abs, sq_abs, Fintype.sum_prod_type] using h

/-- A lower bound on the right metric lifts to the entire block. -/
theorem trace_coercive {c : ℝ} (h : (Q - c • (1 : Block k)).PosSemidef) (X : Block k) :
    c * ‖X‖ ^ 2 ≤ (X * Q * Xᵀ).trace := by
  have ht := (h.mul_mul_conjTranspose_same X).trace_nonneg
  rw [conjTranspose_eq_transpose_of_trivial, mul_sub, Matrix.mul_smul, mul_one, sub_mul,
    smul_mul_assoc, trace_sub, trace_smul, smul_eq_mul, ← frobenius_sq] at ht
  exact sub_nonneg.mp ht

/-- Quadratic right-metric variational objective minimized by `U * Q⁻¹`. -/
def phi (U Q D : Block k) : ℝ := (D * Q * Dᵀ).trace / 2 - (U * Dᵀ).trace

theorem solve_gap (h : Q.PosDef) (U D : Block k) :
    let P := U * Q⁻¹
    P * Q = U ∧ phi U Q D - phi U Q P = ((D - P) * Q * (D - P)ᵀ).trace / 2 := by
  let P := U * Q⁻¹
  have hp : P * Q = U := nonsing_inv_mul_cancel_right _ _ ((isUnit_iff_isUnit_det _).mp h.isUnit)
  have hs : Qᵀ = Q := by simpa only [conjTranspose_eq_transpose_of_trivial] using h.isHermitian.eq
  have cross : (D * Q * Pᵀ).trace = (U * Dᵀ).trace := by
    rw [← trace_transpose, transpose_mul, transpose_transpose, transpose_mul, hs, ← mul_assoc, hp]
  refine ⟨hp, ?_⟩
  change phi U Q D - phi U Q P = ((D - P) * Q * (D - P)ᵀ).trace / 2
  simp only [phi, transpose_sub, sub_mul, mul_sub, trace_sub, hp, cross]
  ring

/-- Strict global optimality for any positive definite metric. -/
theorem unique_minimum (h : Q.PosDef) (U D : Block k) (hne : D ≠ U * Q⁻¹) :
    phi U Q (U * Q⁻¹) < phi U Q D := by
  let X := D - U * Q⁻¹
  have hx : X ≠ 0 := sub_ne_zero.mpr hne
  have ht : (X * Q * Xᵀ).PosSemidef := by
    simpa only [conjTranspose_eq_transpose_of_trivial] using
      h.posSemidef.mul_mul_conjTranspose_same X
  have hn : X * Q * Xᵀ ≠ 0 := by
    intro he
    apply hx
    ext i j
    by_cases hi : X i = 0
    · exact congrFun hi j
    · have hv := h.dotProduct_mulVec_pos hi
      have hz := Matrix.mul_mul_apply X Q Xᵀ i i
      rw [he, transpose_transpose] at hz
      simp at hv hz
      exact absurd hz (ne_of_lt hv)
  rw [← sub_pos, (solve_gap h U D).2]
  exact half_pos (lt_of_le_of_ne ht.trace_nonneg (Ne.symm (mt ht.trace_eq_zero_iff.mp hn)))

theorem damped_gap (hS : S.PosSemidef) (U D : Block k) :
    ‖D - U * (1 + S)⁻¹‖ ^ 2 / 2 ≤ phi U (1 + S) D - phi U (1 + S) (U * (1 + S)⁻¹) := by
  rw [(solve_gap (damped_metric hS).1 U D).2]
  have h : (1 + S - (1 : ℝ) • (1 : Block k)).PosSemidef := by simpa using hS
  exact div_le_div_of_nonneg_right (by simpa using trace_coercive h (D - U * (1 + S)⁻¹))
    (by norm_num)

private theorem shifted_pd {c : ℝ} (hc : 0 < c) (h : (Q - c • (1 : Block k)).PosSemidef) :
    Q.PosDef := by
  simpa using PosDef.posSemidef_add h (PosDef.one.smul hc)

private theorem right_solve_bound {c : ℝ} (hc : 0 < c)
    (h : (Q - c • (1 : Block k)).PosSemidef) (U : Block k) :
    ‖U * Q⁻¹‖ ≤ ‖U‖ / c := by
  let X := U * Q⁻¹
  have eq : X * Q = U := (solve_gap (shifted_pd hc h) U X).1
  have ht : c * ‖X‖ ^ 2 ≤ ‖U‖ * ‖X‖ := calc
    _ ≤ (X * Q * Xᵀ).trace := trace_coercive h X
    _ = (U * Xᵀ).trace := by rw [eq]
    _ ≤ _ := trace_cauchy U X
  rw [le_div_iff₀ hc]
  by_cases hz : X = 0
  · change ‖X‖ * c ≤ _
    simp [hz]
  · apply le_of_mul_le_mul_right _ (norm_pos_iff.mpr hz)
    change ‖X‖ * c * ‖X‖ ≤ _
    linarith

theorem solve_contraction (hS : S.PosSemidef) (U : Block k) :
    ‖U * (1 + S)⁻¹‖ ≤ ‖U‖ := by
  have h : (1 + S - (1 : ℝ) • (1 : Block k)).PosSemidef := by simpa using hS
  simpa using right_solve_bound one_pos h U

/-- Two solve estimates avoid a spurious dimension factor from the norm of the identity. -/
theorem inverse_stability {Q₁ Q₂ : Block k} {c : ℝ} (hc : 0 < c)
    (h₁ : (Q₁ - c • (1 : Block k)).PosSemidef) (h₂ : (Q₂ - c • (1 : Block k)).PosSemidef) :
    Q₁⁻¹ - Q₂⁻¹ = Q₁⁻¹ * (Q₂ - Q₁) * Q₂⁻¹ ∧
    ‖Q₁⁻¹ - Q₂⁻¹‖ ≤ ‖Q₁ - Q₂‖ / c ^ 2 := by
  have p := shifted_pd hc h₁
  have q := shifted_pd hc h₂
  have hid : Q₁⁻¹ - Q₂⁻¹ = Q₁⁻¹ * (Q₂ - Q₁) * Q₂⁻¹ := by
    rw [mul_sub, sub_mul, nonsing_inv_mul _ ((isUnit_iff_isUnit_det _).mp p.isUnit),
      mul_assoc, mul_nonsing_inv _ ((isUnit_iff_isUnit_det _).mp q.isUnit), one_mul, mul_one]
  have hs : (Q₁⁻¹)ᵀ = Q₁⁻¹ := by
    simpa only [conjTranspose_eq_transpose_of_trivial] using p.inv.isHermitian.eq
  refine ⟨hid, ?_⟩
  rw [hid]
  calc
    _ ≤ ‖Q₁⁻¹ * (Q₂ - Q₁)‖ / c := right_solve_bound hc h₂ _
    _ ≤ ‖Q₁ - Q₂‖ / c / c := by
      apply div_le_div_of_nonneg_right _ hc.le
      rw [← frobenius_norm_transpose (Q₁⁻¹ * _), transpose_mul, hs]
      simpa only [frobenius_norm_transpose, norm_sub_rev Q₂ Q₁] using
        right_solve_bound hc h₁ (Q₂ - Q₁)ᵀ
    _ = _ := by ring

/-- The executable caps RMS at one on a square block of order k. -/
def cap (D : Block k) : Block k := (max 1 (‖D‖ / k))⁻¹ • D

theorem cap_norm (hk : 0 < k) (D : Block k) : ‖cap D‖ = min ‖D‖ (k : ℝ) := by
  have hp : (0 : ℝ) < k := by exact_mod_cast hk
  rw [cap, norm_smul, Real.norm_eq_abs, abs_of_pos (by positivity)]
  rcases le_total ‖D‖ (k : ℝ) with h | h
  · rw [max_eq_left ((div_le_one hp).mpr h), min_eq_left h, inv_one, one_mul]
  · rw [max_eq_right ((one_le_div hp).mpr h), min_eq_right h, inv_div,
      div_mul_cancel₀ _ (hp.trans_le h).ne']

private theorem cap_support (hk : 0 < k) (D Y : Block k) (hy : ‖Y‖ ≤ (k : ℝ)) :
    ((D - cap D) * (Y - cap D)ᵀ).trace ≤ 0 := by
  have hp : (0 : ℝ) < k := by exact_mod_cast hk
  rcases le_total ‖D‖ (k : ℝ) with h | h
  · have he : cap D = D := by simp [cap, max_eq_left ((div_le_one hp).mpr h)]
    simp [he]
  · have he : D - cap D = (‖D‖ / k - 1) • cap D := by
      rw [sub_smul, one_smul]
      congr 1
      rw [cap, max_eq_right ((one_le_div hp).mpr h), smul_inv_smul₀
        (div_pos (hp.trans_le h) hp).ne']
    rw [he, smul_mul_assoc, trace_smul, smul_eq_mul, transpose_sub, mul_sub, trace_sub,
      ← frobenius_sq]
    apply mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr ((one_le_div hp).mpr h))
    apply sub_nonpos.mpr
    refine (trace_cauchy _ _).trans ?_
    rw [sq, cap_norm hk, min_eq_right h]
    exact mul_le_mul_of_nonneg_left hy hp.le

theorem cap_nonexpansive (hk : 0 < k) (X Y : Block k) :
    ‖cap X - cap Y‖ ≤ ‖X - Y‖ := by
  have hb (D : Block k) : ‖cap D‖ ≤ (k : ℝ) := (cap_norm hk D).trans_le (min_le_right _ _)
  have hx := cap_support hk X (cap Y) (hb Y)
  have hy := cap_support hk Y (cap X) (hb X)
  have ht : ‖cap X - cap Y‖ ^ 2 ≤ ((X - Y) * (cap X - cap Y)ᵀ).trace := by
    rw [frobenius_sq]
    simp only [transpose_sub, sub_mul, mul_sub, trace_sub] at hx hy ⊢
    linarith
  have hc := ht.trans (trace_cauchy _ _)
  nlinarith [norm_nonneg (X - Y)]

theorem weight_bound (hk : 0 < k) (W D : ℕ → Block k) {γ decay : ℝ}
    (hd : 0 < decay) (hγ : 0 < decay * γ) (hs : decay * γ < 1)
    (step : ∀ t, W (t + 1) = (1 - decay * γ) • W t - γ • cap (D t)) (t : ℕ) :
    ‖W t‖ ≤ max ‖W 0‖ ((k : ℝ) / decay) := by
  let R := max ‖W 0‖ ((k : ℝ) / decay)
  have hg : 0 < γ := pos_of_mul_pos_right hγ hd.le
  have hr : (k : ℝ) ≤ R * decay := (div_le_iff₀ hd).mp (le_max_right _ _)
  induction t with
  | zero => exact le_max_left _ _
  | succ t ih =>
    rw [step]
    refine (norm_sub_le _ _).trans ?_
    rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
      abs_of_pos (sub_pos.mpr hs), abs_of_pos hg, cap_norm hk]
    calc
      _ ≤ (1 - decay * γ) * R + γ * (R * decay) :=
        add_le_add (mul_le_mul_of_nonneg_left ih (sub_nonneg.mpr hs.le))
          (mul_le_mul_of_nonneg_left ((min_le_right _ _).trans hr) hg.le)
      _ = R := by ring

end LegOpt

section Operations

/-- Two triangular substitutions per row, then the squared norm and three scalar ops. -/
def solveOps (k : ℕ) : ℕ :=
  (∑ _ : Fin k, ((∑ i : Fin k, (2 * i.val + 1)) +
    ∑ i : Fin k, (2 * (k - (i.val + 1)) + 1))) + 2 * k ^ 2 + 3

/-- One root or division at each lower triangular position. -/
def triangle (k : ℕ) : ℕ := ∑ i : Fin k, ∑ _ : Fin (i.val + 1), 1

/-- Two operations per earlier column in the Cholesky inner loop. -/
def cholInner (k : ℕ) : ℕ := ∑ i : Fin k, ∑ j : Fin (i.val + 1), 2 * j.val

/-- Total scalar operations for one `k × k` Gram EMA update and Cholesky factorization. -/
def refreshOps (k : ℕ) : ℕ :=
  (∑ _ : Fin k, ∑ _ : Fin k, (2 * k + 4)) + k + triangle k + cholInner k

theorem solve_ops_exact (k : ℕ) : solveOps k = 2 * k ^ 3 + 2 * k ^ 2 + 3 := by
  have h (i : Fin k) : 2 * i.val + 1 + (2 * (k - (i.val + 1)) + 1) = 2 * k := by omega
  simp only [solveOps, ← Finset.sum_add_distrib, h, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, smul_eq_mul]
  ring

theorem triangle_exact (k : ℕ) :
    2 ∣ k * (k + 1) ∧ triangle k = k * (k + 1) / 2 := by
  have he : 2 * triangle k = k * (k + 1) := by
    induction k with
    | zero => simp [triangle]
    | succ k ih =>
      unfold triangle at *
      rw [Fin.sum_univ_castSucc, mul_add]
      simp only [Fin.val_castSucc, ih]
      simp only [Fin.val_last, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, smul_eq_mul, mul_one]
      ring
  exact ⟨⟨triangle k, he.symm⟩, by omega⟩

theorem cholInner_exact (k : ℕ) :
    3 ∣ (k - 1) * k * (k + 1) ∧ cholInner k = (k - 1) * k * (k + 1) / 3 := by
  have row (n : ℕ) : (∑ j : Fin (n + 1), 2 * j.val) = n * (n + 1) := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Fin.sum_univ_castSucc]
      simp only [Fin.val_castSucc, ih, Fin.val_last]
      ring
  have he : 3 * cholInner k = (k - 1) * k * (k + 1) := by
    induction k with
    | zero => simp [cholInner]
    | succ n ih =>
      unfold cholInner at *
      rw [Fin.sum_univ_castSucc, mul_add]
      simp only [Fin.val_castSucc, ih]
      simp only [Fin.val_last, row, Nat.succ_sub_one]
      cases n with
      | zero => norm_num
      | succ n => rw [Nat.succ_sub_one]; ring
  exact ⟨⟨cholInner k, he.symm⟩, by omega⟩

theorem refresh_ops_exact (k : ℕ) :
    refreshOps k = k ^ 2 * (2 * k + 4) + k + k * (k + 1) / 2 +
      (k - 1) * k * (k + 1) / 3 := by
  simp only [refreshOps, (triangle_exact k).2, (cholInner_exact k).2,
    Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  ring

/-- The excess over the balanced cubic sum is exactly width times squared imbalance. -/
theorem cubic_sum (a b : ℕ) :
    a * b ^ 3 + b * a ^ 3 = a * b * (a ^ 2 + b ^ 2) ∧
    a * b ^ 3 + b * a ^ 3 = 2 * (a * b) ^ 2 + a * b * (a - b + (b - a)) ^ 2 ∧
    (a = b → a * b ^ 3 + b * a ^ 3 = 2 * (a * b) ^ 2) := by
  refine ⟨by ring, ?_, ?_⟩
  · rcases le_total a b with h | h
    · obtain ⟨c, rfl⟩ := Nat.exists_eq_add_of_le h
      rw [Nat.sub_eq_zero_of_le (Nat.le_add_right _ _), Nat.add_sub_cancel_left]
      ring
    · obtain ⟨c, rfl⟩ := Nat.exists_eq_add_of_le h
      rw [Nat.add_sub_cancel_left, Nat.sub_eq_zero_of_le (Nat.le_add_right _ _)]
      ring
  · rintro rfl
    ring

end Operations

section Convergence

open Filter Topology

/-- Minimax gradient-descent contraction factor `(κ - 1) / (κ + 1)` for `κ = M / m`. -/
def rate (m M : ℝ) : ℝ := (M / m - 1) / (M / m + 1)

/-- The endpoints attain opposite signed multipliers, including the equal-endpoint case. -/
theorem quadratic_contraction {m M : ℝ} (hm : 0 < m) (h : m ≤ M) :
    let γ := 2 / (M + m)
    rate m M = (M - m) / (M + m) ∧ 0 ≤ rate m M ∧ rate m M < 1 ∧
    1 - γ * m = rate m M ∧ 1 - γ * M = -rate m M ∧
    ∀ z ∈ Set.Icc m M, |1 - γ * z| ≤ rate m M := by
  have hM := hm.trans_le h
  have hr : rate m M = (M - m) / (M + m) := by
    unfold rate
    field_simp
  have ha : 1 - 2 / (M + m) * m = rate m M := by rw [hr]; field_simp; ring
  have hb : 1 - 2 / (M + m) * M = -rate m M := by rw [hr]; field_simp; ring
  refine ⟨hr, hr.symm ▸ div_nonneg (sub_nonneg.mpr h) (by positivity), ?_, ha, hb, ?_⟩
  · rw [hr, div_lt_one (by positivity)]
    linarith
  · intro z hz
    have hg : 0 < 2 / (M + m) := by positivity
    rw [abs_le, ← hb, ← ha]
    exact ⟨sub_le_sub_left (mul_le_mul_of_nonneg_left hz.2 hg.le) _,
      sub_le_sub_left (mul_le_mul_of_nonneg_left hz.1 hg.le) _⟩

theorem minimax_rate {m M : ℝ} (hm : 0 < m) (h : m ≤ M) (γ : ℝ) :
    rate m M ≤ max |1 - γ * m| |1 - γ * M| := by
  let R := max |1 - γ * m| |1 - γ * M|
  have hM := hm.trans_le h
  have ha : 1 - γ * m ≤ R := (le_abs_self _).trans (le_max_left _ _)
  have hb : -(1 - γ * M) ≤ R := (neg_le_abs _).trans (le_max_right _ _)
  rw [(quadratic_contraction hm h).1, div_le_iff₀ (by positivity)]
  change M - m ≤ R * (M + m)
  linarith [mul_le_mul_of_nonneg_left ha hM.le, mul_le_mul_of_nonneg_left hb hm.le]

/-- Scalar comparison in a common error norm. The disturbance is γ times δ. -/
theorem geometric_floor {r : ℕ → ℝ} {ρ γ δ : ℝ} (hρ : 0 ≤ ρ) (hlt : ρ < 1)
    (step : ∀ t, r (t + 1) ≤ ρ * r t + γ * δ) (t : ℕ) :
    let F := γ * δ / (1 - ρ)
    r t ≤ F + ρ ^ t * (r 0 - F) := by
  let F := γ * δ / (1 - ρ)
  have hf : F * (1 - ρ) = γ * δ := div_mul_cancel₀ _ (sub_pos.mpr hlt).ne'
  change r t ≤ F + ρ ^ t * (r 0 - F)
  induction t with
  | zero => simp
  | succ t ih =>
    refine (step t).trans ?_
    rw [pow_succ]
    linarith [mul_le_mul_of_nonneg_left ih hρ]

/-- Exact first crossing of the comparison envelope, hence a sufficient time for the iterates. -/
theorem hitting_time {r : ℕ → ℝ} {ρ γ δ goal : ℝ} (hρ : 0 < ρ) (hlt : ρ < 1)
    (step : ∀ t, r (t + 1) ≤ ρ * r t + γ * δ)
    (hg : γ * δ / (1 - ρ) < goal) (hi : goal < r 0) (t : ℕ) :
    let F := γ * δ / (1 - ρ)
    let T := ⌈Real.log ((r 0 - F) / (goal - F)) / Real.log (1 / ρ)⌉₊
    (T ≤ t ↔ F + ρ ^ t * (r 0 - F) ≤ goal) ∧ (T ≤ t → r t ≤ goal) := by
  let F := γ * δ / (1 - ρ)
  have hp : 0 < goal - F := sub_pos.mpr hg
  have hq : 0 < r 0 - F := sub_pos.mpr (hg.trans hi)
  have hl := Real.log_pos ((one_lt_div hρ).mpr hlt)
  have he : ⌈Real.log ((r 0 - F) / (goal - F)) / Real.log (1 / ρ)⌉₊ ≤ t ↔
      F + ρ ^ t * (r 0 - F) ≤ goal := by
    rw [Nat.ceil_le, div_le_iff₀ hl, ← Real.log_pow, Real.log_le_log_iff (by positivity)
      (by positivity), div_pow, one_pow, div_le_div_iff₀ hp (by positivity)]
    constructor <;> intro hw <;> linarith
  exact ⟨he, fun ht => (geometric_floor hρ.le hlt step t).trans (he.mp ht)⟩

/-- One smooth PL step. Here g is the gradient and v the reference inverse-metric direction. -/
theorem pl_contraction {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (f : H → ℝ) (x g v e : H) {fmin L μ l u E γ : ℝ}
    (hL : 0 < L) (hl : 0 < l) (hu : 0 < u) (hγ : 0 ≤ γ) (hs : γ ≤ l / (4 * L * u ^ 2))
    (smooth : let d := (-γ) • (v + e)
              f (x + d) ≤ f x + inner ℝ g d + L / 2 * ‖d‖ ^ 2)
    (pl : 2 * μ * (f x - fmin) ≤ ‖g‖ ^ 2)
    (lower : l * ‖g‖ ^ 2 ≤ inner ℝ g v) (upper : ‖v‖ ≤ u * ‖g‖) (err : ‖e‖ ≤ E) :
    f (x + (-γ) • (v + e)) - fmin ≤
      (1 - γ * l * μ) * (f x - fmin) + γ * (1 / l + L * γ) * E ^ 2 := by
  have young : -inner ℝ g e ≤ l * ‖g‖ ^ 2 / 4 + E ^ 2 / l := by
    refine (neg_le_abs _).trans ((abs_real_inner_le_norm g e).trans ?_)
    refine (mul_le_mul_of_nonneg_left err (norm_nonneg g)).trans ?_
    apply le_of_mul_le_mul_right _ hl
    linarith [sq_nonneg (l * ‖g‖ - 2 * E), div_mul_cancel₀ (E ^ 2) hl.ne']
  have dir : ‖v + e‖ ^ 2 ≤ 2 * u ^ 2 * ‖g‖ ^ 2 + 2 * E ^ 2 := by
    have hn := (norm_add_le v e).trans (add_le_add upper err)
    nlinarith [sq_nonneg (u * ‖g‖ - E), norm_nonneg (v + e)]
  have size : L * γ * u ^ 2 ≤ l / 4 := by
    linarith [(le_div_iff₀ (by positivity : 0 < 4 * L * u ^ 2)).mp hs]
  have descent : inner ℝ g (v + e) ≥ 3 * l * ‖g‖ ^ 2 / 4 - E ^ 2 / l := by
    rw [inner_add_right]
    linarith
  dsimp only at smooth
  rw [real_inner_smul_right, norm_smul, Real.norm_eq_abs, abs_neg, abs_of_nonneg hγ] at smooth
  rw [show E ^ 2 / l = 1 / l * E ^ 2 by ring] at descent
  linarith only [smooth, mul_le_mul_of_nonneg_left descent hγ,
    mul_le_mul_of_nonneg_left dir (show 0 ≤ L * γ ^ 2 by positivity),
    mul_le_mul_of_nonneg_right size (show 0 ≤ γ * ‖g‖ ^ 2 by positivity),
    mul_le_mul_of_nonneg_left pl (show 0 ≤ γ * l by positivity)]

/-- A vanishing input forces the bias-corrected exponential average to vanish. -/
private theorem corrected_limit {β : ℝ} (hb : 0 ≤ β) (hlt : β < 1)
    {m g : ℕ → ℝ} (step : ∀ t, m (t + 1) = β * m t + (1 - β) * g t)
    (hg : Tendsto g atTop (𝓝 0)) :
    Tendsto (fun t => m (t + 1) / (1 - β ^ (t + 1))) atTop (𝓝 0) := by
  have hp := tendsto_pow_atTop_nhds_zero_of_lt_one hb hlt
  have hm : Tendsto m atTop (𝓝 0) := by
    apply Metric.tendsto_atTop.mpr
    intro ε hε
    obtain ⟨N, hn⟩ := Metric.tendsto_atTop.mp hg (ε / 2) (half_pos hε)
    have bound (t : ℕ) : |m (t + N)| ≤ ε / 2 + β ^ t * |m N| := by
      induction t with
      | zero => simp; linarith
      | succ t ih =>
        rw [Nat.succ_add, step, pow_succ]
        refine (abs_add_le _ _).trans ?_
        rw [abs_mul, abs_mul, abs_of_nonneg hb, abs_of_pos (sub_pos.mpr hlt)]
        have ht := hn (t + N) (Nat.le_add_left _ _)
        rw [Real.dist_eq, sub_zero] at ht
        linarith [mul_le_mul_of_nonneg_left ih hb,
          mul_le_mul_of_nonneg_left ht.le (sub_nonneg.mpr hlt.le)]
    have hv := hp.mul_const |m N|
    obtain ⟨T, ht⟩ := eventually_atTop.mp
      (hv.eventually (gt_mem_nhds (show 0 * |m N| < ε / 2 by linarith)))
    refine ⟨T + N, fun n h => ?_⟩
    rw [Real.dist_eq, sub_zero, ← Nat.sub_add_cancel (show N ≤ n by omega)]
    have ht' : β ^ (n - N) * |m N| < ε / 2 := ht _ (by omega)
    linarith [bound (n - N)]
  apply (tendsto_add_atTop_iff_nat (f := fun t => m t / (1 - β ^ t)) 1).mpr
  simpa [Pi.div_def] using hm.div ((tendsto_const_nhds (x := (1 : ℝ))).sub hp)
    (by norm_num : (1 : ℝ) - 0 ≠ 0)

/-- AdamW on the scalar quadratic with gradient x - a, with both moment recurrences. -/
theorem adamw_obstruction (x m v : ℕ → ℝ) {a γ decay ε β₁ β₂ : ℝ}
    (ha : a ≠ 0) (hg : 0 < γ) (hd : 0 < decay) (he : 0 < ε)
    (hb₁ : 0 ≤ β₁) (ht₁ : β₁ < 1) (hb₂ : 0 ≤ β₂) (ht₂ : β₂ < 1)
    (first : ∀ t, m (t + 1) = β₁ * m t + (1 - β₁) * (x t - a))
    (second : ∀ t, v (t + 1) = β₂ * v t + (1 - β₂) * (x t - a) ^ 2)
    (step : ∀ t, x (t + 1) = (1 - γ * decay) * x t -
      γ * ((m (t + 1) / (1 - β₁ ^ (t + 1))) /
        (Real.sqrt (v (t + 1) / (1 - β₂ ^ (t + 1))) + ε))) :
    ¬ Tendsto x atTop (𝓝 a) := by
  intro hx
  have hgrad : Tendsto (fun t => x t - a) atTop (𝓝 0) := by simpa using hx.sub_const a
  have hm := corrected_limit hb₁ ht₁ first hgrad
  have hv := corrected_limit hb₂ ht₂ second (by simpa using hgrad.pow 2)
  have hu := hm.div (hv.sqrt.add_const ε) (by simpa using he.ne')
  have limit : Tendsto (fun t => x (t + 1)) atTop (𝓝 ((1 - γ * decay) * a)) := by
    simp_rw [step]
    simpa using (hx.const_mul (1 - γ * decay)).sub (hu.const_mul γ)
  have eq := tendsto_nhds_unique ((tendsto_add_atTop_iff_nat 1).mpr hx) limit
  exact (mul_ne_zero (mul_pos hg hd).ne' ha) (by linarith)

end Convergence

end

end MLResearch.ATGMonarchWidthAndLegMetric
