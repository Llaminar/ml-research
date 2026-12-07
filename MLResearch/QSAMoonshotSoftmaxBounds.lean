/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Data.Finset.Lattice.Fold

/-!
# Sharp softmax omission and multiplicative weight perturbation

All mass and error enclosures are over the reals. The GQA count measures useful
multiply-accumulates and distinct required value vectors within one head group.
-/

namespace MLResearch.QSAMoonshotSoftmaxBounds

open Finset
open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-! ## Omitted mass and shared value loads -/

private theorem centered_sum (S : Finset ℕ) (w : ℕ → ℝ) (V : ℕ → E) (y : E) :
    (∑ i ∈ S, w i • (V i - y)) = (∑ i ∈ S, w i • V i) - (∑ i ∈ S, w i) • y := by
  simp only [smul_sub, sum_sub_distrib, sum_smul]

/-- The displacement caused by restoring omitted tokens is their centered numerator
divided by the restored mass. -/
theorem vector_omission_identity (O : Finset ℕ) (Z : ℝ) (w : ℕ → ℝ) (V : ℕ → E) (yR : E)
    (hZ : 0 < Z) (hw : ∀ t ∈ O, 0 ≤ w t) :
    (Z + ∑ t ∈ O, w t)⁻¹ • (Z • yR + ∑ t ∈ O, w t • V t) - yR =
      (Z + ∑ t ∈ O, w t)⁻¹ • ∑ t ∈ O, w t • (V t - yR) := by
  have h := add_pos_of_pos_of_nonneg hZ (sum_nonneg hw)
  rw [centered_sum]
  calc
    _ = (Z + ∑ t ∈ O, w t)⁻¹ •
        ((Z • yR + ∑ t ∈ O, w t • V t) - (Z + ∑ t ∈ O, w t) • yR) := by
          rw [smul_sub, inv_smul_smul₀ h.ne']
    _ = _ := by rw [add_smul]; congr 1; abel

private theorem radius_mono (O : Finset ℕ) (Z : ℝ) (L w U d : ℕ → ℝ)
    (hZ : 0 < Z) (hL : ∀ t ∈ O, 0 ≤ L t) (hw : ∀ t ∈ O, L t ≤ w t ∧ w t ≤ U t)
    (hd : ∀ t ∈ O, 0 ≤ d t) :
    (∑ t ∈ O, w t * d t) / (Z + ∑ t ∈ O, w t) ≤
      (∑ t ∈ O, U t * d t) / (Z + ∑ t ∈ O, L t) := by
  apply div_le_div₀
  · exact sum_nonneg fun t ht => mul_nonneg ((hL t ht).trans ((hw t ht).1.trans (hw t ht).2)) (hd t ht)
  · exact sum_le_sum fun t ht => mul_le_mul_of_nonneg_right (hw t ht).2 (hd t ht)
  · exact add_pos_of_pos_of_nonneg hZ (sum_nonneg hL)
  · exact add_le_add_right (sum_le_sum fun t ht => (hw t ht).1) _

/-- The exact-weight omission radius bounds displacement. Interval endpoints give
a second, directly computable upper bound. -/
theorem vector_omission_bound (O : Finset ℕ) (Z : ℝ) (L w U d : ℕ → ℝ) (V : ℕ → E) (yR : E)
    (hZ : 0 < Z) (hL : ∀ t ∈ O, 0 ≤ L t) (hw : ∀ t ∈ O, L t ≤ w t ∧ w t ≤ U t)
    (hd : ∀ t ∈ O, ‖V t - yR‖ ≤ d t) :
    ‖(Z + ∑ t ∈ O, w t)⁻¹ • (Z • yR + ∑ t ∈ O, w t • V t) - yR‖ ≤
        (∑ t ∈ O, w t * d t) / (Z + ∑ t ∈ O, w t) ∧
    (∑ t ∈ O, w t * d t) / (Z + ∑ t ∈ O, w t) ≤
        (∑ t ∈ O, U t * d t) / (Z + ∑ t ∈ O, L t) := by
  have hw₀ t ht := (hL t ht).trans (hw t ht).1
  have hz := add_pos_of_pos_of_nonneg hZ (sum_nonneg hw₀)
  refine ⟨?_, radius_mono O Z L w U d hZ hL hw (fun t ht => (norm_nonneg _).trans (hd t ht))⟩
  rw [vector_omission_identity O Z w V yR hZ hw₀, norm_smul, Real.norm_eq_abs,
    abs_of_pos (inv_pos.mpr hz), div_eq_inv_mul]
  apply mul_le_mul_of_nonneg_left _ (inv_nonneg.mpr hz.le)
  apply norm_sum_le_of_le
  intro t ht
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hw₀ t ht)]
  exact mul_le_mul_of_nonneg_left (hd t ht) (hw₀ t ht)

/-- Aligned scalar deviations attain the exact-weight omission radius for every
collection of nonnegative weights and deviation radii. -/
theorem vector_omission_bound_attained (O : Finset ℕ) (Z yR : ℝ) (w d : ℕ → ℝ)
    (hZ : 0 < Z) (hw : ∀ i ∈ O, 0 ≤ w i) (hd : ∀ i ∈ O, 0 ≤ d i) :
    ‖(Z + ∑ i ∈ O, w i)⁻¹ • (Z • yR + ∑ i ∈ O, w i • (yR + d i)) - yR‖ =
      (∑ i ∈ O, w i * d i) / (Z + ∑ i ∈ O, w i) := by
  rw [vector_omission_identity O Z w (fun i => yR + d i) yR hZ hw]
  simp only [add_sub_cancel_left, smul_eq_mul, Real.norm_eq_abs, ← div_eq_inv_mul]
  exact abs_of_nonneg (div_nonneg (sum_nonneg fun i hi => mul_nonneg (hw i hi) (hd i hi))
    (add_nonneg hZ.le (sum_nonneg hw)))

/-- The worst division-free budget is attained by taking the upper endpoint exactly
where the deviation exceeds the tolerance. -/
theorem robust_budget_iff (O : Finset ℕ) (Z ε : ℝ) (L U d : ℕ → ℝ) (hZ : 0 < Z)
    (hLU : ∀ t ∈ O, 0 ≤ L t ∧ L t ≤ U t) :
    (∀ w : ℕ → ℝ, (∀ t ∈ O, L t ≤ w t ∧ w t ≤ U t) →
      (∑ t ∈ O, w t * d t) / (Z + ∑ t ∈ O, w t) ≤ ε) ↔
      ∑ t ∈ O, max (L t * (d t - ε)) (U t * (d t - ε)) ≤ ε * Z := by
  have test (w : ℕ → ℝ) (hw : ∀ t ∈ O, L t ≤ w t ∧ w t ≤ U t) :
      (∑ t ∈ O, w t * d t) / (Z + ∑ t ∈ O, w t) ≤ ε ↔
      ∑ t ∈ O, w t * (d t - ε) ≤ ε * Z := by
    rw [div_le_iff₀ (add_pos_of_pos_of_nonneg hZ (sum_nonneg fun t ht =>
      (hLU t ht).1.trans (hw t ht).1))]
    simp only [mul_sub, sum_sub_distrib, ← sum_mul]
    constructor <;> intro h <;> linarith
  constructor
  · intro h
    let w (t : ℕ) := if ε < d t then U t else L t
    have hw : ∀ t ∈ O, L t ≤ w t ∧ w t ≤ U t := by
      intro t ht
      dsimp [w]
      split <;> simp [(hLU t ht).2]
    refine le_trans (le_of_eq (sum_congr rfl fun t ht => ?_)) ((test w hw).mp (h w hw))
    by_cases hsign : ε < d t
    · simp [w, hsign, max_eq_right (mul_le_mul_of_nonneg_right (hLU t ht).2 (sub_nonneg.mpr hsign.le))]
    · simp [w, hsign, max_eq_left (mul_le_mul_of_nonpos_right (hLU t ht).2 (sub_nonpos.mpr (le_of_not_gt hsign)))]
  · intro h w hw
    apply (test w hw).mpr
    refine (sum_le_sum fun t ht => ?_).trans h
    rcases le_total ε (d t) with hs | hs
    · exact (mul_le_mul_of_nonneg_right (hw t ht).2 (sub_nonneg.mpr hs)).trans (le_max_right ..)
    · exact (mul_le_mul_of_nonpos_right (hw t ht).1 (sub_nonpos.mpr hs)).trans (le_max_left ..)

/-- Passing the separate numerator/denominator test implies passing the sharp test. -/
theorem robust_budget_strictly_dominates_naive (O : Finset ℕ) (Z ε : ℝ) (L U d : ℕ → ℝ)
    (hZ : 0 < Z) (hLU : ∀ t ∈ O, 0 ≤ L t ∧ L t ≤ U t) (hd : ∀ t ∈ O, 0 ≤ d t)
    (h : (∑ t ∈ O, U t * d t) / (Z + ∑ t ∈ O, L t) ≤ ε) :
    ∑ t ∈ O, max (L t * (d t - ε)) (U t * (d t - ε)) ≤ ε * Z := by
  exact (robust_budget_iff O Z ε L U d hZ hLU).mp fun w hw =>
    (radius_mono O Z L w U d hZ (fun t ht => (hLU t ht).1) hw hd).trans h

/-- One token with radius two, mass in [0,1], retained mass one, and tolerance one
saturates the sharp budget while the separate-endpoint radius is two. -/
theorem robust_budget_strict_witness :
    let O : Finset ℕ := {0}
    let L := fun _ : ℕ => (0 : ℝ)
    let U := fun _ : ℕ => (1 : ℝ)
    let d := fun _ : ℕ => (2 : ℝ)
    (∑ t ∈ O, max (L t * (d t - 1)) (U t * (d t - 1))) ≤ 1 * 1 ∧
      1 < (∑ t ∈ O, U t * d t) / (1 + ∑ t ∈ O, L t) := by norm_num

/-- Across a shared-value group (in particular twelve heads), a selected token is
absent from the union of loads exactly when every head omits it. The useful PV MACs saved
equal the value dimension times the sum of the per-head omission counts. -/
theorem gqa_shared_v_skip_law (H S : Finset ℕ) (O : ℕ → Finset ℕ) (dv : ℕ)
    (hne : H.Nonempty) (hO : ∀ h ∈ H, O h ⊆ S) :
    H.biUnion (fun h => S \ O h) = S \ H.inf' hne O ∧
    (∑ _h ∈ H, dv * S.card) - (∑ h ∈ H, dv * (S \ O h).card) =
      dv * ∑ h ∈ H, (O h).card := by
  constructor
  · ext t
    simp only [mem_biUnion, mem_sdiff, mem_inf']
    grind
  · have hcount : (∑ h ∈ H, dv * (S \ O h).card) + dv * ∑ h ∈ H, (O h).card =
        ∑ _h ∈ H, dv * S.card := by
      rw [mul_sum, ← sum_add_distrib]
      exact sum_congr rfl fun h hh => by
        rw [← Nat.mul_add, card_sdiff_add_card_eq_card (hO h hh)]
    omega

/-- Replacing the residual key slab by a certified proxy perturbs the scaled logit
by at most one sixteenth of the query norm times the residual radius. -/
theorem split_slab_logit_enclosure {A B : Type*} [NormedAddCommGroup A] [InnerProductSpace ℝ A]
    [NormedAddCommGroup B] [InnerProductSpace ℝ B] (qA kA : A) (qB kB pB : B) (rB : ℝ)
    (hr : ‖kB - pB‖ ≤ rB) :
    |(1/16 : ℝ) * (⟪qA, kA⟫_ℝ + ⟪qB, kB⟫_ℝ) -
      (1/16 : ℝ) * (⟪qA, kA⟫_ℝ + ⟪qB, pB⟫_ℝ)| ≤ (1/16 : ℝ) * ‖qB‖ * rB := by
  rw [← mul_sub, add_sub_add_left_eq_sub, ← inner_sub_right, abs_mul, mul_assoc]
  norm_num only [abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 1/16)]
  exact mul_le_mul_of_nonneg_left ((abs_real_inner_le_norm _ _).trans
    (mul_le_mul_of_nonneg_left hr (norm_nonneg _))) (by norm_num)

/-- Exponentiating an anchored logit enclosure yields positive, ordered weight endpoints. -/
theorem exp_weight_enclosure (x c e anchor : ℝ) (h : |x - c| ≤ e) :
    0 < Real.exp (c - e - anchor) ∧ Real.exp (c - e - anchor) ≤ Real.exp (x - anchor) ∧
      Real.exp (x - anchor) ≤ Real.exp (c + e - anchor) := by
  obtain ⟨hl, hu⟩ := abs_le.mp h
  exact ⟨Real.exp_pos _, Real.exp_le_exp.mpr (by linarith), Real.exp_le_exp.mpr (by linarith)⟩

/-! ## Perturbed row means and mean absolute deviation -/

/-- The exact output of a row with normalized weights. -/
noncomputable def rowMean (S : Finset ℕ) (p : ℕ → ℝ) (V : ℕ → E) : E := ∑ i ∈ S, p i • V i

/-- Total mass after multiplying each probability by one plus its relative error. -/
noncomputable def rowMass (S : Finset ℕ) (p δ : ℕ → ℝ) : ℝ := ∑ i ∈ S, p i * (1 + δ i)

/-- Row output after applying multiplicative weight errors and renormalizing. -/
noncomputable def perturbedMean (S : Finset ℕ) (p : ℕ → ℝ) (V : ℕ → E) (δ : ℕ → ℝ) : E :=
  (rowMass S p δ)⁻¹ • ∑ i ∈ S, (p i * (1 + δ i)) • V i

private theorem mass_bounds {S : Finset ℕ} {p δ : ℕ → ℝ} {η : ℝ}
    (hp : ∀ i ∈ S, 0 ≤ p i) (hs : ∑ i ∈ S, p i = 1) (hd : ∀ i ∈ S, |δ i| ≤ η) :
    1 - η ≤ rowMass S p δ ∧ rowMass S p δ ≤ 1 + η := by
  have avg (c : ℝ) : ∑ i ∈ S, p i * c = c := by rw [← sum_mul, hs, one_mul]
  constructor
  · calc
      _ = _ := (avg (1 - η)).symm
      _ ≤ _ := sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (by linarith [(abs_le.mp (hd i hi)).1]) (hp i hi)
  · calc
      _ ≤ _ := sum_le_sum fun i hi => mul_le_mul_of_nonneg_left
        (show 1 + δ i ≤ 1 + η by linarith [(abs_le.mp (hd i hi)).2]) (hp i hi)
      _ = _ := avg (1 + η)

private theorem scaled_center (S : Finset ℕ) (p δ : ℕ → ℝ) (V : ℕ → E) (c : ℝ)
    (hs : ∑ i ∈ S, p i = 1) (hm : rowMass S p δ ≠ 0) :
    rowMass S p δ • (perturbedMean S p V δ - rowMean S p V) =
      ∑ i ∈ S, (p i * ((1 + δ i) - c)) • (V i - rowMean S p V) := by
  have hz : (∑ i ∈ S, p i • (V i - rowMean S p V)) = 0 := by
    rw [centered_sum, hs, one_smul, ← rowMean, sub_self]
  calc
    _ = ∑ i ∈ S, (p i * (1 + δ i)) • (V i - rowMean S p V) := by
      rw [centered_sum, smul_sub, perturbedMean, smul_inv_smul₀ hm]; rfl
    _ = _ := by
      simp only [mul_sub, sub_smul, sum_sub_distrib]
      simp_rw [mul_comm (p _) c, mul_smul, ← smul_sum, hz, smul_zero, sub_zero]

/-- The renormalized output error depends only on values centered at the original mean. -/
theorem softmax_mult_centering_identity (S : Finset ℕ) (p δ : ℕ → ℝ) (V : ℕ → E)
    (hs : ∑ i ∈ S, p i = 1) (hm : rowMass S p δ ≠ 0) :
    perturbedMean S p V δ - rowMean S p V =
      (rowMass S p δ)⁻¹ • ∑ i ∈ S, (p i * δ i) • (V i - rowMean S p V) := by
  have h := scaled_center S p δ V 1 hs hm
  simp only [add_sub_cancel_left] at h
  rw [← h, inv_smul_smul₀ hm]

/-- Mean absolute deviation controls the output error with coefficient η/(1−η). -/
theorem mult_exp_mad_bound (S : Finset ℕ) (p δ : ℕ → ℝ) (V : ℕ → E) (η : ℝ)
    (hp : ∀ i ∈ S, 0 ≤ p i) (hs : ∑ i ∈ S, p i = 1) (hη : 0 ≤ η) (h1 : η < 1)
    (hd : ∀ i ∈ S, |δ i| ≤ η) :
    ‖perturbedMean S p V δ - rowMean S p V‖ ≤
      (η / (1 - η)) * ∑ i ∈ S, p i * ‖V i - rowMean S p V‖ := by
  have hlo := (mass_bounds hp hs hd).1
  have hm : 0 < rowMass S p δ := lt_of_lt_of_le (sub_pos.mpr h1) hlo
  rw [softmax_mult_centering_identity S p δ V hs hm.ne', norm_smul, Real.norm_eq_abs,
    abs_of_pos (inv_pos.mpr hm), ← div_eq_inv_mul]
  calc
    _ ≤ (η * ∑ i ∈ S, p i * ‖V i - rowMean S p V‖) / (1 - η) := by
      apply div_le_div₀ (mul_nonneg hη (sum_nonneg fun i hi => mul_nonneg (hp i hi) (norm_nonneg _)))
        _ (sub_pos.mpr h1) hlo
      rw [mul_sum]
      apply norm_sum_le_of_le
      intro i hi
      rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_of_nonneg (hp i hi)]
      calc
        _ ≤ (p i * η) * ‖V i - rowMean S p V‖ :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hd i hi) (hp i hi)) (norm_nonneg _)
        _ = _ := by ring
    _ = _ := by ring

private theorem binary_error (η t : ℝ) (hη : 0 ≤ η) (h1 : η < 1) (ht : 0 ≤ t) (ht1 : t ≤ 1) :
    |t * (1 + η) / (t * (1 + η) + (1 - t) * (1 - η)) - t| =
      2 * η * (t * (1 - t)) / (1 - η + 2 * η * t) := by
  have hm : 0 < 1 - η + 2 * η * t :=
    add_pos_of_pos_of_nonneg (sub_pos.mpr h1) (by positivity)
  rw [show t * (1 + η) + (1 - t) * (1 - η) = 1 - η + 2 * η * t by ring]
  have he : t * (1 + η) / (1 - η + 2 * η * t) - t =
      2 * η * (t * (1 - t)) / (1 - η + 2 * η * t) := by
    apply (eq_div_iff hm.ne').mpr
    rw [sub_mul, div_mul_cancel₀ _ hm.ne']
    ring
  rw [he, abs_of_nonneg (div_nonneg (by have := sub_nonneg.mpr ht1; positivity) hm.le)]

/-- For every positive slack a binary row on values one and zero exceeds the
MAD coefficient minus that slack. The first value has probability t and multiplier 1+η. -/
theorem mult_exp_mad_sharp (η ε : ℝ) (hη : 0 < η) (h1 : η < 1) (hε : 0 < ε) :
    ∃ t : ℝ, 0 < t ∧ t < 1 ∧ η / (1 - η) - ε <
      |t * (1 + η) / (t * (1 + η) + (1 - t) * (1 - η)) - t| /
        (t * |1 - t| + (1 - t) * |0 - t|) := by
  let a := 1 - η
  have ha : 0 < a := sub_pos.mpr h1
  have hcap : 0 < ε * a ^ 2 / (2 * η ^ 2) := by positivity
  obtain ⟨t, ht, hu⟩ := exists_between (lt_min (by norm_num : (0 : ℝ) < 1) hcap)
  obtain ⟨ht1, hsmall⟩ := lt_min_iff.mp hu
  have hsmall' := (lt_div_iff₀ (by positivity : 0 < 2 * η ^ 2)).mp hsmall
  have hm : 0 < a + 2 * η * t := by positivity
  refine ⟨t, ht, ht1, ?_⟩
  rw [binary_error η t hη.le h1 ht.le ht1.le, abs_of_pos (sub_pos.mpr ht1), zero_sub, abs_neg,
    abs_of_pos ht]
  change η / a - ε < (2 * η * (t * (1 - t)) / (a + 2 * η * t)) / _
  have hmad : t * (1 - t) + (1 - t) * t ≠ 0 := by
    have := sub_pos.mpr ht1
    positivity
  have he : (2 * η * (t * (1 - t)) / (a + 2 * η * t)) / (t * (1 - t) + (1 - t) * t) =
      η / (a + 2 * η * t) := by field_simp; ring
  rw [he, lt_div_iff₀ hm]
  field_simp [ha]
  nlinarith only [hsmall', mul_pos (mul_pos (mul_pos hε ha) hη) ht]

/-! ## Standard deviation and the Bhatia–Davis inequality -/

private theorem one_sub_sq_pos {η : ℝ} (hη : 0 ≤ η) (h1 : η < 1) : 0 < 1 - η ^ 2 := by
  nlinarith [mul_pos (sub_pos.mpr h1) (show 0 < 1 + η by linarith)]

/-- The squared Bhatia–Davis radius divided by squared mass is maximized at
the harmonic mean of the multiplier endpoints. -/
theorem bhatia_davis_ratio (η μ : ℝ) (hη : 0 ≤ η) (h1 : η < 1) (hl : 1 - η ≤ μ)
    (_hu : μ ≤ 1 + η) :
    (1 + η - μ) * (μ - (1 - η)) / μ ^ 2 ≤ η ^ 2 / (1 - η ^ 2) := by
  have hm : 0 < μ := by linarith
  apply (div_le_div_iff₀ (sq_pos_of_pos hm) (one_sub_sq_pos hη h1)).mpr
  nlinarith [sq_nonneg (μ - (1 - η ^ 2))]

/-- The harmonic-mean mass lies between the endpoints and attains the Bhatia–Davis ratio. -/
theorem bhatia_davis_ratio_attained (η : ℝ) (hη : 0 ≤ η) (h1 : η < 1) :
    let μ := 1 - η ^ 2
    1 - η ≤ μ ∧ μ ≤ 1 + η ∧ μ = 2 * (1 - η) * (1 + η) / ((1 - η) + (1 + η)) ∧
    (1 + η - μ) * (μ - (1 - η)) / μ ^ 2 = η ^ 2 / (1 - η ^ 2) := by
  dsimp only
  have hn := (one_sub_sq_pos hη h1).ne'
  refine ⟨by nlinarith [mul_nonneg hη (sub_nonneg.mpr h1.le)], by nlinarith [sq_nonneg η], ?_, ?_⟩
  · rw [show (1 - η) + (1 + η) = 2 by ring]; ring
  · field_simp; ring

/-- For positive error, the SD coefficient is strictly smaller than the MAD coefficient,
hence less than half the usual coefficient 2η/(1−η). -/
theorem mult_exp_sd_strictly_better_const (η : ℝ) (hη : 0 < η) (h1 : η < 1) :
    η / Real.sqrt (1 - η ^ 2) < η / (1 - η) ∧
    2 * (η / Real.sqrt (1 - η ^ 2)) < 2 * η / (1 - η) := by
  have h : 1 - η < Real.sqrt (1 - η ^ 2) := (Real.lt_sqrt (sub_nonneg.mpr h1.le)).mpr
    (by nlinarith [mul_pos hη (sub_pos.mpr h1)])
  have hdiv := div_lt_div_of_pos_left hη (sub_pos.mpr h1) h
  exact ⟨hdiv, by rw [mul_div_assoc]; linarith⟩

private theorem weighted_cs (S : Finset ℕ) (p u : ℕ → ℝ) (X : ℕ → E)
    (hp : ∀ i ∈ S, 0 ≤ p i) :
    ‖∑ i ∈ S, (p i * u i) • X i‖ ≤
      Real.sqrt (∑ i ∈ S, p i * (u i) ^ 2) * Real.sqrt (∑ i ∈ S, p i * ‖X i‖ ^ 2) := by
  have squares (v : ℕ → ℝ) :
      (∑ i ∈ S, (Real.sqrt (p i) * v i) ^ 2) = ∑ i ∈ S, p i * (v i) ^ 2 := by
    exact sum_congr rfl fun i hi => by rw [mul_pow, Real.sq_sqrt (hp i hi)]
  calc
    _ ≤ ∑ i ∈ S, (Real.sqrt (p i) * |u i|) * (Real.sqrt (p i) * ‖X i‖) := by
      apply norm_sum_le_of_le
      intro i hi
      rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_of_nonneg (hp i hi)]
      nlinarith only [show (Real.sqrt (p i)) ^ 2 * (|u i| * ‖X i‖) =
        p i * (|u i| * ‖X i‖) by rw [Real.sq_sqrt (hp i hi)]]
    _ ≤ _ := (Real.sum_mul_le_sqrt_mul_sqrt S (fun i => Real.sqrt (p i) * |u i|)
      (fun i => Real.sqrt (p i) * ‖X i‖)).trans_eq (by rw [squares, squares]; simp only [sq_abs])

private theorem multiplier_variance (S : Finset ℕ) (p r : ℕ → ℝ) (a b μ : ℝ)
    (hp : ∀ i ∈ S, 0 ≤ p i) (hs : ∑ i ∈ S, p i = 1) (hm : ∑ i ∈ S, p i * r i = μ)
    (hr : ∀ i ∈ S, a ≤ r i ∧ r i ≤ b) :
    ∑ i ∈ S, p i * (r i - μ) ^ 2 ≤ (b - μ) * (μ - a) := by
  calc
    _ ≤ ∑ i ∈ S, ((p i * r i) * (a + b - 2 * μ) + p i * (μ ^ 2 - a * b)) := by
      apply sum_le_sum
      intro i hi
      nlinarith only [mul_nonneg (hp i hi) (mul_nonneg (sub_nonneg.mpr (hr i hi).2)
        (sub_nonneg.mpr (hr i hi).1))]
    _ = _ := by rw [sum_add_distrib, ← sum_mul, ← sum_mul, hm, hs]; ring

/-- The mass-coupled standard-deviation bound holds in every real normed vector space. -/
theorem mult_exp_sd_bound (S : Finset ℕ) (p δ : ℕ → ℝ) (V : ℕ → E) (η : ℝ)
    (hp : ∀ i ∈ S, 0 ≤ p i) (hs : ∑ i ∈ S, p i = 1) (hη : 0 ≤ η) (h1 : η < 1)
    (hd : ∀ i ∈ S, |δ i| ≤ η) :
    ‖perturbedMean S p V δ - rowMean S p V‖ ≤ (η / Real.sqrt (1 - η ^ 2)) *
      Real.sqrt (∑ i ∈ S, p i * ‖V i - rowMean S p V‖ ^ 2) := by
  let μ := rowMass S p δ
  let r i := 1 + δ i
  let v := ∑ i ∈ S, p i * (r i - μ) ^ 2
  let σ := Real.sqrt (∑ i ∈ S, p i * ‖V i - rowMean S p V‖ ^ 2)
  obtain ⟨hl, hu⟩ := mass_bounds hp hs hd
  have hm : 0 < μ := lt_of_lt_of_le (sub_pos.mpr h1) hl
  have hv : 0 ≤ v := sum_nonneg fun i hi => mul_nonneg (hp i hi) (sq_nonneg _)
  have hvar : v ≤ (1 + η - μ) * (μ - (1 - η)) := by
    apply multiplier_variance S p r _ _ μ hp hs rfl
    intro i hi
    obtain ⟨hlo, hhi⟩ := abs_le.mp (hd i hi)
    dsimp [r]
    constructor <;> linarith
  have hratio := (div_le_div_of_nonneg_right hvar (sq_nonneg μ)).trans
    (bhatia_davis_ratio η μ hη h1 hl hu)
  have hcoef := Real.sqrt_le_sqrt hratio
  rw [Real.sqrt_div hv, Real.sqrt_sq hm.le, Real.sqrt_div (sq_nonneg η), Real.sqrt_sq hη] at hcoef
  have hnum := weighted_cs S p (fun i => r i - μ) (fun i => V i - rowMean S p V) hp
  rw [← scaled_center S p δ V μ hs hm.ne', norm_smul, Real.norm_eq_abs, abs_of_pos hm] at hnum
  change μ * ‖perturbedMean S p V δ - rowMean S p V‖ ≤ Real.sqrt v * σ at hnum
  calc
    _ ≤ (Real.sqrt v * σ) / μ := (le_div_iff₀ hm).mpr (by linarith only [hnum])
    _ = (Real.sqrt v / μ) * σ := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right hcoef (Real.sqrt_nonneg _)

/-- The binary endpoint row with probability (1−η)/2 on value one attains the SD
bound exactly, with perturbed mass 1−η². -/
theorem mult_exp_sd_attained (η : ℝ) (hη : 0 < η) (h1 : η < 1) :
    let t := (1 - η) / 2
    let μ := t * (1 + η) + (1 - t) * (1 - η)
    0 < t ∧ t < 1 ∧ μ = 1 - η ^ 2 ∧
      |t * (1 + η) / μ - t| = (η / Real.sqrt (1 - η ^ 2)) *
        Real.sqrt (t * |1 - t| ^ 2 + (1 - t) * |0 - t| ^ 2) := by
  dsimp only
  let t := (1 - η) / 2
  have ht : 0 < t := by dsimp [t]; linarith
  have ht1 : t < 1 := by dsimp [t]; linarith
  refine ⟨ht, ht1, by ring, ?_⟩
  rw [binary_error η t hη.le h1 ht.le ht1.le, sq_abs, sq_abs]
  have hvar : t * (1 - t) ^ 2 + (1 - t) * (0 - t) ^ 2 = (1 - η ^ 2) / 4 := by dsimp [t]; ring
  rw [hvar, Real.sqrt_div (one_sub_sq_pos hη.le h1).le]
  have hs4 : Real.sqrt 4 = 2 := by norm_num
  have cancel (s : ℝ) (hs : s ≠ 0) : (η / s) * (s / 2) = η / 2 := by field_simp
  rw [hs4, cancel _ (Real.sqrt_pos.mpr (one_sub_sq_pos hη.le h1)).ne']
  have hden : 1 - η + 2 * η * t = 1 - η ^ 2 := by dsimp [t]; ring
  rw [hden]
  field_simp [(one_sub_sq_pos hη.le h1).ne']
  dsimp [t]
  ring

/-! ## Diameter and binary extremizers -/

private theorem two_weight_diameter (S : Finset ℕ) (f g : ℕ → ℝ) (X : ℕ → E) (D : ℝ)
    (hf : ∀ i ∈ S, 0 ≤ f i) (hg : ∀ i ∈ S, 0 ≤ g i)
    (hD : ∀ i ∈ S, ∀ j ∈ S, ‖X i - X j‖ ≤ D) :
    ‖∑ i ∈ S, (((∑ j ∈ S, g j) * f i) - ((∑ j ∈ S, f j) * g i)) • X i‖ ≤
      (∑ i ∈ S, f i) * (∑ j ∈ S, g j) * D := by
  have innerSum (i : ℕ) :
      (∑ j ∈ S, (f i * g j) • (X i - X j)) =
        ((∑ j ∈ S, g j) * f i) • X i - f i • (∑ j ∈ S, g j • X j) := by
    simp only [smul_sub, sum_sub_distrib]
    rw [← sum_smul, ← mul_sum, mul_comm (f i)]
    simp only [mul_smul, smul_sum]
  calc
    _ = ‖∑ i ∈ S, ∑ j ∈ S, (f i * g j) • (X i - X j)‖ := by
      simp only [innerSum]
      simp only [sub_smul, sum_sub_distrib, mul_smul, ← smul_sum, ← sum_smul]
    _ ≤ ∑ i ∈ S, ∑ j ∈ S, f i * g j * D := by
      apply norm_sum_le_of_le
      intro i hi
      apply norm_sum_le_of_le
      intro j hj
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (hf i hi) (hg j hj))]
      exact mul_le_mul_of_nonneg_left (hD i hi j hj) (mul_nonneg (hf i hi) (hg j hj))
    _ = _ := by simp only [← sum_mul, ← mul_sum]

private theorem diameter_ratio (η μ : ℝ) (hη : 0 < η) (h1 : η < 1) (hm : 0 < μ) :
    (μ - (1 - η)) * (1 + η - μ) / (2 * η * μ) ≤ η / (1 + Real.sqrt (1 - η ^ 2)) := by
  let s := Real.sqrt (1 - η ^ 2)
  have hs : s ^ 2 = 1 - η ^ 2 := Real.sq_sqrt (one_sub_sq_pos hη.le h1).le
  have hs₀ : 0 ≤ s := Real.sqrt_nonneg _
  have hd : 0 < 2 * η * μ := by positivity
  calc
    _ ≤ (2 * (1 - s) * μ) / (2 * η * μ) := by
      apply div_le_div_of_nonneg_right _ hd.le
      nlinarith only [sq_nonneg (μ - s), hs]
    _ = (1 - s) / η := by field_simp
    _ = _ := by
      change _ = η / (1 + s)
      apply (div_eq_div_iff hη.ne' (by positivity : 1 + s ≠ 0)).mpr
      nlinarith only [hs]

/-- A pairwise diameter bound controls displacement with sharp coefficient
η/(1+√(1−η²)). The proof uses the two nonnegative weights pᵢ(rᵢ−a) and pᵢ(b−rᵢ)
to express the displacement as a sum of pairwise value differences. -/
theorem mult_exp_diam_bound (S : Finset ℕ) (p δ : ℕ → ℝ) (V : ℕ → E) (η D : ℝ)
    (hp : ∀ i ∈ S, 0 ≤ p i) (hs : ∑ i ∈ S, p i = 1) (hη : 0 ≤ η) (h1 : η < 1)
    (hd : ∀ i ∈ S, |δ i| ≤ η) (hD : ∀ i ∈ S, ∀ j ∈ S, ‖V i - V j‖ ≤ D) :
    ‖perturbedMean S p V δ - rowMean S p V‖ ≤ (η / (1 + Real.sqrt (1 - η ^ 2))) * D := by
  rcases hη.eq_or_lt with he | hpos
  · subst η
    simpa using mult_exp_mad_bound S p δ V 0 hp hs le_rfl h1 hd
  have hne : S.Nonempty := by
    rcases S.eq_empty_or_nonempty with he | hn
    · simp [he] at hs
    · exact hn
  obtain ⟨k, hk⟩ := hne
  have hD₀ := (norm_nonneg _).trans (hD k hk k hk)
  let μ := rowMass S p δ
  have hm : 0 < μ := lt_of_lt_of_le (sub_pos.mpr h1) (mass_bounds hp hs hd).1
  let a := 1 - η
  let b := 1 + η
  let r i := 1 + δ i
  let f i := p i * (r i - a)
  let g i := p i * (b - r i)
  have hf i hi : 0 ≤ f i := mul_nonneg (hp i hi) (by dsimp [r, a]; linarith [(abs_le.mp (hd i hi)).1])
  have hg i hi : 0 ≤ g i := mul_nonneg (hp i hi) (by dsimp [r, b]; linarith [(abs_le.mp (hd i hi)).2])
  have hF : ∑ i ∈ S, f i = μ - a := by simp only [f, mul_sub, sum_sub_distrib, ← sum_mul, hs, one_mul]; rfl
  have hG : ∑ i ∈ S, g i = b - μ := by simp only [g, mul_sub, sum_sub_distrib, ← sum_mul, hs, one_mul]; rfl
  have hpair := two_weight_diameter S f g (fun i => V i - rowMean S p V) D hf hg
    (fun i hi j hj => by simpa only [sub_sub_sub_cancel_right] using hD i hi j hj)
  rw [hF, hG] at hpair
  have hpoint i : (b - μ) * f i - (μ - a) * g i = (2 * η) * (p i * (r i - μ)) := by
    dsimp [f, g, a, b]; ring
  simp only [hpoint, mul_smul (2 * η), ← smul_sum] at hpair
  have hscaled := scaled_center S p δ V μ hs hm.ne'
  change μ • _ = ∑ i ∈ S, (p i * (r i - μ)) • (V i - rowMean S p V) at hscaled
  rw [← hscaled, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
    abs_of_pos hm, abs_of_pos (by positivity : 0 < 2 * η)] at hpair
  calc
    _ ≤ ((μ - a) * (b - μ) * D) / (2 * η * μ) :=
      (le_div_iff₀ (by positivity)).mpr (by linarith only [hpair])
    _ = ((μ - a) * (b - μ) / (2 * η * μ)) * D := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (diameter_ratio η μ hpos h1 hm) hD₀

/-- For every positive admissible η, a binary row of diameter one attains the
diameter coefficient. Its perturbed mass is the geometric mean of the two multipliers. -/
theorem mult_exp_diam_attained (η : ℝ) (hη : 0 < η) (h1 : η < 1) :
    ∃ t : ℝ, 0 < t ∧ t < 1 ∧
      t * (1 + η) + (1 - t) * (1 - η) = Real.sqrt (1 - η ^ 2) ∧
      |t * (1 + η) / (t * (1 + η) + (1 - t) * (1 - η)) - t| =
        η / (1 + Real.sqrt (1 - η ^ 2)) := by
  let s := Real.sqrt (1 - η ^ 2)
  let c := η / (1 + s)
  let t := (1 - c) / 2
  have hs : 0 < s := Real.sqrt_pos.mpr (one_sub_sq_pos hη.le h1)
  have hsq : s ^ 2 = 1 - η ^ 2 := Real.sq_sqrt (one_sub_sq_pos hη.le h1).le
  have hc : 0 < c := div_pos hη (by positivity)
  have hc1 : c < 1 := (div_lt_one (by positivity : 0 < 1 + s)).mpr (by linarith)
  have hprod : c * (1 + s) = η := div_mul_cancel₀ _ (by positivity)
  have hrel : η * c = 1 - s := by
    calc
      _ = η ^ 2 / (1 + s) := by dsimp [c]; ring
      _ = _ := (div_eq_iff (by positivity : 1 + s ≠ 0)).mpr (by nlinarith only [hsq])
  have hm : t * (1 + η) + (1 - t) * (1 - η) = s := by dsimp [t]; nlinarith only [hrel]
  refine ⟨t, by dsimp [t]; linarith, by dsimp [t]; linarith, hm, ?_⟩
  have hhat : t * (1 + η) / s = c + t := by
    apply (div_eq_iff hs.ne').mpr
    dsimp only [t]
    nlinarith only [hprod, hrel]
  rw [hm, hhat, add_sub_cancel_right, abs_of_pos hc]

/-- The binary row at η = 4/5 moves by 1/2, attaining the sharp diameter
coefficient and exceeding the proposed η/(1+η) coefficient of 4/9. -/
theorem mult_exp_diam_refutes_naive :
    let η : ℝ := 4/5
    let t : ℝ := 1/4
    let μ := t * (9/5) + (1-t) * (1/5)
    |t * (9/5) / μ - t| = 1/2 ∧ η / (1+η) = 4/9 ∧ (4/9 : ℝ) < 1/2 ∧
      η / (1 + Real.sqrt (1 - η ^ 2)) = 1/2 := by
  norm_num

/-! ## Fixed-row vertex maxima -/

private theorem norm_mix_le (a b : ℝ) (x y : E) (ha : 0 ≤ a) (hb : 0 ≤ b) :
    ‖a • x + b • y‖ ≤ (a + b) * max ‖x‖ ‖y‖ := by
  calc
    _ ≤ ‖a • x‖ + ‖b • y‖ := norm_add_le _ _
    _ ≤ _ := by
      rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg ha,
        abs_of_nonneg hb, add_mul]
      exact add_le_add (mul_le_mul_of_nonneg_left (le_max_left ..) ha)
        (mul_le_mul_of_nonneg_left (le_max_right ..) hb)

private theorem mixed_row_le (S : Finset ℕ) (p d u v : ℕ → ℝ) (V : ℕ → E) (a b : ℝ)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hs : ∑ i ∈ S, p i = 1)
    (hd : 0 < rowMass S p d) (hu : 0 < rowMass S p u) (hv : 0 < rowMass S p v)
    (hmix : ∀ i ∈ S, p i * (1 + d i) = a * (p i * (1 + u i)) + b * (p i * (1 + v i))) :
    ‖perturbedMean S p V d - rowMean S p V‖ ≤
      max ‖perturbedMean S p V u - rowMean S p V‖ ‖perturbedMean S p V v - rowMean S p V‖ := by
  let err e := perturbedMean S p V e - rowMean S p V
  let X i := V i - rowMean S p V
  have hmass : rowMass S p d = a * rowMass S p u + b * rowMass S p v := by
    unfold rowMass
    rw [mul_sum, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl hmix
  have num (e : ℕ → ℝ) (he : 0 < rowMass S p e) :
      (∑ i ∈ S, (p i * (1 + e i)) • X i) = rowMass S p e • err e := by
    simpa only [sub_zero] using (scaled_center S p e V 0 hs he.ne').symm
  have hvec : rowMass S p d • err d =
      (a * rowMass S p u) • err u + (b * rowMass S p v) • err v := by
    rw [← num d hd, mul_smul, mul_smul, ← num u hu, ← num v hv,
      smul_sum, smul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun i hi => by rw [hmix i hi, add_smul, mul_smul a, mul_smul b]
  have h := norm_mix_le _ _ (err u) (err v) (mul_nonneg ha hu.le) (mul_nonneg hb hv.le)
  rw [← hvec, ← hmass, norm_smul, Real.norm_eq_abs, abs_of_pos hd] at h
  exact (mul_le_mul_iff_right₀ hd).mp h

private theorem round_coordinate (S : Finset ℕ) (p d : ℕ → ℝ) (V : ℕ → E) (η : ℝ)
    (hp : ∀ i ∈ S, 0 ≤ p i) (hs : ∑ i ∈ S, p i = 1) (hη : 0 < η) (h1 : η < 1)
    (hd : ∀ i ∈ S, |d i| ≤ η) (k : ℕ) (hk : k ∈ S) :
    ∃ e : ℕ → ℝ, (∀ i ∈ S, |e i| ≤ η) ∧ (e k = η ∨ e k = -η) ∧
      (∀ i, i ≠ k → e i = d i) ∧
      ‖perturbedMean S p V d - rowMean S p V‖ ≤ ‖perturbedMean S p V e - rowMean S p V‖ := by
  let u := Function.update d k (-η)
  let v := Function.update d k η
  have box (x : ℝ) (hx : |x| ≤ η) : ∀ i ∈ S, |Function.update d k x i| ≤ η := by
    intro i hi
    by_cases he : i = k
    · simpa [he] using hx
    · simpa [Function.update_of_ne he] using hd i hi
  have hu : ∀ i ∈ S, |u i| ≤ η := box _ (by rw [abs_neg, abs_of_pos hη])
  have hv : ∀ i ∈ S, |v i| ≤ η := box _ (by rw [abs_of_pos hη])
  have pos {e : ℕ → ℝ} (he : ∀ i ∈ S, |e i| ≤ η) : 0 < rowMass S p e :=
    lt_of_lt_of_le (sub_pos.mpr h1) (mass_bounds hp hs he).1
  let a := (η - d k) / (2 * η)
  let b := (η + d k) / (2 * η)
  obtain ⟨hl, hh⟩ := abs_le.mp (hd k hk)
  have ha : 0 ≤ a := div_nonneg (by linarith) (by positivity)
  have hb : 0 ≤ b := div_nonneg (by linarith) (by positivity)
  have hab : a + b = 1 := by dsimp [a, b]; field_simp; ring
  have hdₖ : a * (-η) + b * η = d k := by dsimp [a, b]; field_simp; ring
  have hmix i : a * u i + b * v i = d i := by
    by_cases he : i = k
    · simpa [he, u, v] using hdₖ
    · simp only [u, v, Function.update_of_ne he, ← add_mul, hab, one_mul]
  have he := mixed_row_le S p d u v V a b ha hb hs (pos hd) (pos hu) (pos hv) (by
    intro i _
    calc
      p i * (1 + d i) = p i * ((a + b) + (a * u i + b * v i)) := by rw [hab, hmix]
      _ = _ := by ring)
  rcases le_total ‖perturbedMean S p V u - rowMean S p V‖
      ‖perturbedMean S p V v - rowMean S p V‖ with huv | hvu
  · exact ⟨v, hv, Or.inl (Function.update_self ..), fun _ hi => Function.update_of_ne hi ..,
      he.trans_eq (max_eq_right huv)⟩
  · exact ⟨u, hu, Or.inr (Function.update_self ..), fun _ hi => Function.update_of_ne hi ..,
      he.trans_eq (max_eq_left hvu)⟩

/-- Every admissible perturbation of a fixed row is dominated by a box vertex.
The construction rounds each active coordinate to an endpoint with at least the
current output error, preserving endpoints already chosen. -/
theorem mult_exp_vertex_attained (S : Finset ℕ) (p δ : ℕ → ℝ) (V : ℕ → E) (η : ℝ)
    (hp : ∀ i ∈ S, 0 ≤ p i) (hs : ∑ i ∈ S, p i = 1) (hη : 0 ≤ η) (h1 : η < 1)
    (hd : ∀ i ∈ S, |δ i| ≤ η) :
    ∃ e : ℕ → ℝ, (∀ i ∈ S, e i = η ∨ e i = -η) ∧
      ‖perturbedMean S p V δ - rowMean S p V‖ ≤ ‖perturbedMean S p V e - rowMean S p V‖ := by
  rcases hη.eq_or_lt with he | hpos
  · subst η
    exact ⟨δ, fun i hi => Or.inl (abs_nonpos_iff.mp (hd i hi)), le_rfl⟩
  have round (T : Finset ℕ) (hT : T ⊆ S) :
      ∃ d : ℕ → ℝ, (∀ i ∈ S, |d i| ≤ η) ∧ (∀ i ∈ T, d i = η ∨ d i = -η) ∧
        ‖perturbedMean S p V δ - rowMean S p V‖ ≤ ‖perturbedMean S p V d - rowMean S p V‖ := by
    induction T using Finset.induction_on with
    | empty => exact ⟨δ, hd, by simp, le_rfl⟩
    | @insert k T hk ih =>
      obtain ⟨d, hbox, hver, hle⟩ := ih ((subset_insert k T).trans hT)
      obtain ⟨e, hbox', hend, hagree, hle'⟩ :=
        round_coordinate S p d V η hp hs hpos h1 hbox k (hT (mem_insert_self ..))
      refine ⟨e, hbox', ?_, hle.trans hle'⟩
      intro i hi
      rcases mem_insert.mp hi with rfl | hi
      · exact hend
      · rw [hagree i (fun he => hk (he ▸ hi))]
        exact hver i hi
  obtain ⟨e, _, hvertex, hle⟩ := round S (Subset.rfl)
  exact ⟨e, hvertex, hle⟩

/-- One fixed vertex simultaneously maximizes the error over the whole box.
Its positive endpoints form a subset of the active tokens. -/
theorem mult_exp_vertex_maximum (S : Finset ℕ) (p : ℕ → ℝ) (V : ℕ → E) (η : ℝ)
    (hp : ∀ i ∈ S, 0 ≤ p i) (hs : ∑ i ∈ S, p i = 1) (hη : 0 ≤ η) (h1 : η < 1) :
    ∃ A ⊆ S, ∀ δ : ℕ → ℝ, (∀ i ∈ S, |δ i| ≤ η) →
      ‖perturbedMean S p V δ - rowMean S p V‖ ≤
        ‖perturbedMean S p V (fun i => if i ∈ A then η else -η) - rowMean S p V‖ := by
  classical
  let vertex (A : Finset ℕ) (i : ℕ) := if i ∈ A then η else -η
  let error (e : ℕ → ℝ) := ‖perturbedMean S p V e - rowMean S p V‖
  obtain ⟨A, hA, hmax⟩ := S.powerset.exists_max_image (fun B => error (vertex B)) S.powerset_nonempty
  refine ⟨A, mem_powerset.mp hA, ?_⟩
  intro δ hd
  obtain ⟨e, he, hle⟩ := mult_exp_vertex_attained S p δ V η hp hs hη h1 hd
  let B := S.filter (fun i => e i = η)
  have hex i (hi : i ∈ S) : e i = vertex B i := by
    by_cases heq : e i = η
    · simp [vertex, B, hi, heq]
    · simp [vertex, B, hi, (he i hi).resolve_left heq]
  have hm : rowMass S p e = rowMass S p (vertex B) :=
    sum_congr rfl fun i hi => by rw [hex i hi]
  have hn : (∑ i ∈ S, (p i * (1 + e i)) • V i) = ∑ i ∈ S, (p i * (1 + vertex B i)) • V i :=
    sum_congr rfl fun i hi => by rw [hex i hi]
  have hout : perturbedMean S p V e = perturbedMean S p V (vertex B) := by
    simp only [perturbedMean, hm, hn]
  rw [hout] at hle
  exact hle.trans (hmax B (mem_powerset.mpr (filter_subset ..)))

end MLResearch.QSAMoonshotSoftmaxBounds
