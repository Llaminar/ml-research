/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GQACertifiedSecantMultipole
import MLResearch.GQALandmarkNystromAndSharedProposal
import MLResearch.KVSplitHadamardAndGQAValueSkip
import MLResearch.ProjectionAlgebraAndGauges
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-!
# Visual token merging, temporal rotary reuse and tile scheduling

All attention identities concern one visible row over the reals. Values may be
vectors. The video counts assume identical prepared payloads and fixed actual
spatial phases. Pipeline times assume independently available encoder and LLM stages.
-/

namespace MLResearch.VLMTokenMergingAndMRoPE

open Finset Matrix
open scoped InnerProductSpace

noncomputable section

variable {ι κ E : Type*}

/-! ## Proportional attention on a visible partition -/

/-- A normalized weighted sum with vector values. -/
def attentionMean [AddCommGroup E] [Module ℝ E] (U : Finset ι) (w : ι → ℝ) (v : ι → E) : E :=
  (∑ i ∈ U, w i)⁻¹ • ∑ i ∈ U, w i • v i

/-- A cluster's arithmetic value centroid. -/
def centroid [AddCommGroup E] [Module ℝ E] (C : Finset ι) (v : ι → E) : E :=
  (C.card : ℝ)⁻¹ • ∑ i ∈ C, v i

/-- Adding the log count to a scaled score multiplies its exponential by the count. -/
theorem exp_log_count (s : ℝ) {m : ℕ} (hm : 0 < m) :
    Real.exp (s + Real.log m) = m * Real.exp s := by
  rw [Real.exp_add, Real.exp_log (by exact_mod_cast hm), mul_comm]

/-- Equal scores preserve both the mass and the full vector numerator of a cluster. -/
theorem identical_score_centroid [AddCommGroup E] [Module ℝ E]
    (C : Finset ι) (hC : C.Nonempty) (s : ι → ℝ) (v : ι → E) (sBar : ℝ)
    (hs : ∀ i ∈ C, s i = sBar) :
    (∑ i ∈ C, Real.exp (s i)) = Real.exp (sBar + Real.log C.card) ∧
    (∑ i ∈ C, Real.exp (s i) • v i) = Real.exp (sBar + Real.log C.card) • centroid C v := by
  have hm : (C.card : ℝ) ≠ 0 := by exact_mod_cast hC.card_pos.ne'
  rw [exp_log_count _ hC.card_pos]
  constructor
  · simp [sum_congr rfl (fun i hi => congrArg Real.exp (hs i hi))]
  · calc
      _ = ∑ i ∈ C, Real.exp sBar • v i := sum_congr rfl fun i hi => by rw [hs i hi]
      _ = _ := by rw [← smul_sum, centroid, smul_smul]; congr 1; field_simp

/-- On a disjoint visible partition the biased centroids give the original attention row. -/
theorem identical_key_attention_eq [DecidableEq ι] [AddCommGroup E] [Module ℝ E]
    (G : Finset κ) (C : κ → Finset ι) (s : ι → ℝ) (v : ι → E) (sBar : κ → ℝ)
    (hdisj : (G : Set κ).PairwiseDisjoint C) (hne : ∀ g ∈ G, (C g).Nonempty)
    (hs : ∀ g ∈ G, ∀ i ∈ C g, s i = sBar g) :
    attentionMean (G.biUnion C) (Real.exp ∘ s) v =
      attentionMean G (fun g => Real.exp (sBar g + Real.log (C g).card))
        (fun g => centroid (C g) v) := by
  have h g hg := identical_score_centroid (C g) (hne g hg) s v (sBar g) (hs g hg)
  simp only [attentionMean, Function.comp_apply, sum_biUnion hdisj]
  rw [sum_congr rfl fun g hg => (h g hg).1, sum_congr rfl fun g hg => (h g hg).2]

/-- Pair-count ratios for a dense visual block with either all or only merged query rows. -/
theorem visual_pair_counts {n g : ℕ} (hn : 0 < n) (hg : 0 < g) :
    (n : ℝ)^2 / (n * g) = n / (g : ℝ) ∧
    (n : ℝ)^2 / g^2 = (n / (g : ℝ))^2 ∧
    16384^2 = 16 * (16384 * 1024 : ℕ) ∧ 16384^2 = 256 * (1024^2 : ℕ) := by
  have hn' : (n : ℝ) ≠ 0 := by positivity
  have hg' : (g : ℝ) ≠ 0 := by positivity
  exact ⟨by field_simp, (div_pow ..).symm, by decide, by decide⟩

/-- One unit foreground contributes mass one, alongside one unit of mass per background. -/
def foregroundMean (m : ℕ) (background : ℝ) : ℝ :=
  (1 + ∑ _i ∈ range m, background) / (1 + ∑ _i ∈ range m, (1 : ℝ))

/-- Dropping the multiplicity gives the exact errors for zero and negative backgrounds. -/
theorem unweighted_merge_errors {m : ℕ} (hm : 0 < m) :
    foregroundMean m 0 = 1 / (m + 1 : ℝ) ∧ foregroundMean 1 0 = 1 / 2 ∧
    |foregroundMean 1 0 - foregroundMean m 0| = (m - 1 : ℝ) / (2 * (m + 1)) ∧
    foregroundMean m (-1) = (1 - m : ℝ) / (m + 1) ∧ foregroundMean 1 (-1) = 0 ∧
    |foregroundMean 1 (-1) - foregroundMean m (-1)| = (m - 1 : ℝ) / (m + 1) := by
  have hm' : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hden : 0 < (m : ℝ) + 1 := by positivity
  have hzero : 1 / 2 - 1 / ((m : ℝ) + 1) = (m - 1) / (2 * (m + 1)) := by field_simp; ring
  have hneg : -((1 - (m : ℝ)) / (m + 1)) = (m - 1) / (m + 1) := by ring
  simp only [foregroundMean, sum_const, card_range, nsmul_eq_mul, mul_zero, mul_one,
    mul_neg, add_zero, Nat.cast_one, ← sub_eq_add_neg]
  rw [add_comm (1 : ℝ) (m : ℝ)]
  have he₁ := abs_of_nonneg (div_nonneg (sub_nonneg.mpr hm') (mul_nonneg (show (0 : ℝ) ≤ 2 by norm_num) hden.le))
  have he₂ := abs_of_nonneg (div_nonneg (sub_nonneg.mpr hm') hden.le)
  norm_num [one_div] at hzero ⊢
  simp_all [one_div]
  rw [abs_of_nonpos (div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (by exact_mod_cast hm : (1 : ℝ) ≤ m)) hden.le), hneg]

private theorem attention_scale [AddCommGroup E] [Module ℝ E] (U : Finset ι)
    (w : ι → ℝ) (v : ι → E) {c : ℝ} (hc : c ≠ 0) :
    attentionMean U (fun i => c * w i) v = attentionMean U w v := by
  unfold attentionMean
  rw [← mul_sum]
  simp_rw [mul_smul c]
  rw [← smul_sum, smul_smul, _root_.mul_inv_rev, mul_assoc, inv_mul_cancel₀ hc, mul_one]

/-- A common log-count shift cancels, including for unequal scores and values. -/
theorem equal_multiplicity_cancels [AddCommGroup E] [Module ℝ E] (G : Finset κ)
    (s : κ → ℝ) (v : κ → E) {m : ℕ} (hm : 0 < m) :
    attentionMean G (fun g => Real.exp (s g + Real.log m)) v =
      attentionMean G (Real.exp ∘ s) v := by
  simp_rw [exp_log_count _ hm]
  exact attention_scale _ _ _ (by exact_mod_cast hm.ne')

/-- With dimension four, moving the count bias inside the scale halves the effective log count. -/
theorem misplaced_bias_witness :
    1 / (1 + Real.exp (Real.log 4)) = 1 / 5 ∧
    1 / (1 + Real.exp (Real.log 4 / Real.sqrt 4)) = 1 / 3 := by
  have hlog : Real.log 4 = 2 * Real.log 2 := by
    convert Real.log_pow (2 : ℝ) 2 using 1; norm_num
  constructor
  · rw [Real.exp_log (by norm_num)]
    norm_num
  · rw [hlog, show Real.sqrt 4 = 2 by norm_num, mul_div_cancel_left₀ _ (by norm_num : (2 : ℝ) ≠ 0)]
    rw [Real.exp_log (by norm_num)]
    norm_num

/-- At row two of the zero-logit sequence with values zero, one, zero, the full
background group has only one visible member. Relocating both occurrences changes the row. -/
theorem causal_merge_witness :
    let visible := univ.filter (fun i : Fin 3 => i ≤ 1)
    let row := fun w : Fin 3 → ℝ => attentionMean visible w (![0, 1, 0] : Fin 3 → ℝ)
    row ![1, 1, 1] = 1 / 2 ∧ row ![2, 1, 0] = 1 / 3 ∧ row ![0, 1, 2] = 1 := by
  have h : univ.filter (fun i : Fin 3 => i ≤ 1) = {0, 1} := by decide
  norm_num [h, attentionMean, smul_eq_mul]

/-! ## Sharp value-centroid and group-mass certificates -/

/-- The harmonic mean has relative error at most the endpoint contrast throughout the interval. -/
theorem harmonic_mean_weight_bound {a w b : ℝ} (ha : 0 < a) (haw : a ≤ w) (hwb : w ≤ b) :
    |w - 2 * a * b / (a + b)| ≤ ((b - a) / (b + a)) * w := by
  have hb := ha.trans_le (haw.trans hwb)
  rw [add_comm b a, abs_le]
  constructor <;> field_simp <;> nlinarith [mul_nonneg ha.le (sub_nonneg.mpr hwb),
    mul_nonneg hb.le (sub_nonneg.mpr haw)]

private theorem exp_contrast (lo hi : ℝ) :
    (Real.exp hi - Real.exp lo) / (Real.exp hi + Real.exp lo) = Real.tanh ((hi - lo) / 2) := by
  let mid := (hi + lo) / 2
  let half := (hi - lo) / 2
  have hp : Real.exp hi = Real.exp mid * Real.exp half := by rw [← Real.exp_add]; congr 1; ring
  have hm : Real.exp lo = Real.exp mid * Real.exp (-half) := by rw [← Real.exp_add]; congr 1; ring
  rw [hp, hm, ← mul_sub, ← mul_add, mul_div_mul_left _ _ (Real.exp_ne_zero mid)]
  exact (Real.tanh_eq _).symm

private theorem tanh_mono : Monotone Real.tanh := by
  intro x y h
  rw [Real.tanh_eq, Real.tanh_eq, div_le_div_iff₀ (by positivity) (by positivity)]
  have hxy : Real.exp x * Real.exp (-y) ≤ Real.exp y * Real.exp (-x) := by
    rw [← Real.exp_add, ← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith)
  linarith only [hxy]

/-- Subtracting the harmonic mean costs nothing on centered residuals. The bound uses
the actual score interval and then any enclosing half-width. -/
theorem centered_value_bound [NormedAddCommGroup E] [NormedSpace ℝ E]
    (C : Finset ι) (hC : C.Nonempty) (s : ι → ℝ) (u : ι → E) {lo hi γ R : ℝ}
    (hs : ∀ i ∈ C, lo ≤ s i ∧ s i ≤ hi) (hwidth : (hi - lo) / 2 ≤ γ)
    (hcenter : ∑ i ∈ C, u i = 0) (hu : ∀ i ∈ C, ‖u i‖ ≤ R) :
    ‖attentionMean C (Real.exp ∘ s) u‖ ≤ R * Real.tanh ((hi - lo) / 2) ∧
    R * Real.tanh ((hi - lo) / 2) ≤ R * Real.tanh γ := by
  let w := Real.exp ∘ s
  let a := Real.exp lo
  let b := Real.exp hi
  let c := 2 * a * b / (a + b)
  let r := (b - a) / (b + a)
  obtain ⟨i, hiC⟩ := hC
  have hR := (norm_nonneg _).trans (hu i hiC)
  have hr : 0 ≤ r := div_nonneg (sub_nonneg.mpr (Real.exp_le_exp.mpr
    ((hs i hiC).1.trans (hs i hiC).2))) (by dsimp [a, b]; positivity)
  have hZ : 0 < ∑ j ∈ C, w j := sum_pos (fun j _ => Real.exp_pos (s j)) ⟨i, hiC⟩
  have hsum : (∑ j ∈ C, w j • u j) = ∑ j ∈ C, (w j - c) • u j := by
    simp [sub_smul, sum_sub_distrib, ← smul_sum, hcenter]
  have hb : ‖∑ j ∈ C, w j • u j‖ ≤ (∑ j ∈ C, w j) * (R * r) := by
    rw [hsum, sum_mul]
    refine (norm_sum_le ..).trans (sum_le_sum fun j hj => ?_)
    rw [norm_smul, Real.norm_eq_abs]
    have hw := harmonic_mean_weight_bound (Real.exp_pos lo) (Real.exp_le_exp.mpr (hs j hj).1)
      (Real.exp_le_exp.mpr (hs j hj).2)
    calc
      _ ≤ (r * w j) * R := mul_le_mul hw (hu j hj) (norm_nonneg _) (mul_nonneg hr (Real.exp_pos _).le)
      _ = _ := by ring
  refine ⟨?_, mul_le_mul_of_nonneg_left (tanh_mono hwidth) hR⟩
  change ‖(∑ j ∈ C, w j)⁻¹ • _‖ ≤ _
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hZ), ← exp_contrast]
  change (∑ j ∈ C, w j)⁻¹ * ‖∑ j ∈ C, w j • u j‖ ≤ R * r
  exact (inv_mul_le_iff₀ hZ).2 hb

/-- Opposite score and value offsets on two tokens attain the within-cluster coefficient. -/
theorem two_token_centroid_attains {γ R : ℝ} (hγ : 0 ≤ γ) (hR : 0 ≤ R) :
    let v : Fin 2 → ℝ := ![-R, R]
    let y := attentionMean univ (fun i : Fin 2 => Real.exp (![-γ, γ] i)) v
    centroid univ v = 0 ∧ y = R * Real.tanh γ ∧ ‖y - centroid univ v‖ = R * Real.tanh γ := by
  intro v y
  have hc : centroid univ v = 0 := by simp [v, centroid, Fin.sum_univ_two]
  have hy : y = R * Real.tanh γ := by
    simp [y, v, attentionMean, Fin.sum_univ_two, Real.tanh_eq, smul_eq_mul, div_eq_inv_mul, add_comm]
    ring
  rw [hc, hy, sub_zero, Real.norm_eq_abs, abs_of_nonneg (mul_nonneg hR (Real.tanh_zero ▸ tanh_mono hγ))]
  exact ⟨rfl, rfl, rfl⟩

/-- The group mass divided by its proportional-attention mass lies between one and cosh. -/
theorem centered_mass_sandwich (C : Finset ι) (hC : C.Nonempty) (s : ι → ℝ) {sBar γ : ℝ}
    (hγ : 0 ≤ γ) (hc : ∑ i ∈ C, (s i - sBar) = 0) (hs : ∀ i ∈ C, |s i - sBar| ≤ γ) :
    let ratio := (∑ i ∈ C, Real.exp (s i)) / ((C.card : ℝ) * Real.exp sBar)
    1 ≤ ratio ∧ ratio ≤ Real.cosh γ := by
  have hm : 0 < (C.card : ℝ) := by exact_mod_cast hC.card_pos
  have h := GQACertifiedSecantMultipole.monopole_mass_sandwich C _ (Real.exp_pos sBar) hγ hc hs
  simp only [← Real.exp_add, add_sub_cancel, GQACertifiedSecantMultipole.coshR,
    ← Real.cosh_eq] at h
  exact ⟨(one_le_div (by positivity)).2 h.1, (div_le_iff₀ (by positivity)).2
    (by simpa [mul_comm (Real.cosh γ)] using h.2)⟩

private theorem exp_sum_pos (U : Finset ι) (hU : U.Nonempty) (s : ι → ℝ) :
    0 < ∑ i ∈ U, Real.exp (s i) := sum_pos (fun i _ => Real.exp_pos (s i)) hU

private theorem mean_sub_const [AddCommGroup E] [Module ℝ E] (U : Finset ι)
    (w : ι → ℝ) (v : ι → E) (c : E) (hZ : (∑ i ∈ U, w i) ≠ 0) :
    attentionMean U w (fun i => v i - c) = attentionMean U w v - c := by
  simp only [attentionMean, smul_sub, sum_sub_distrib, ← sum_smul, smul_smul,
    inv_mul_cancel₀ hZ, one_smul]

private theorem centroid_centered [AddCommGroup E] [Module ℝ E]
    (C : Finset ι) (hC : C.Nonempty) (v : ι → E) :
    ∑ i ∈ C, (v i - centroid C v) = 0 := by
  have hm : (C.card : ℝ) ≠ 0 := by exact_mod_cast hC.card_pos.ne'
  rw [sum_sub_distrib, sum_const, ← Nat.cast_smul_eq_nsmul ℝ, centroid, smul_smul,
    mul_inv_cancel₀ hm, one_smul, sub_self]

private theorem cluster_value_error [NormedAddCommGroup E] [NormedSpace ℝ E]
    (C : Finset ι) (hC : C.Nonempty) (s : ι → ℝ) (v : ι → E) {sBar γ R : ℝ}
    (hs : ∀ i ∈ C, |s i - sBar| ≤ γ) (hv : ∀ i ∈ C, ‖v i - centroid C v‖ ≤ R) :
    ‖attentionMean C (Real.exp ∘ s) v - centroid C v‖ ≤ R * Real.tanh γ := by
  have h := centered_value_bound C hC s _ (lo := sBar - γ) (hi := sBar + γ)
    (γ := γ) (fun i hi => by obtain ⟨hl, hu⟩ := abs_le.mp (hs i hi); constructor <;> linarith)
    (by linarith) (centroid_centered C hC v) hv
  rw [mean_sub_const C (Real.exp ∘ s) v (centroid C v) (exp_sum_pos C hC s).ne'] at h
  exact h.1.trans h.2

private theorem mean_value_change [NormedAddCommGroup E] [NormedSpace ℝ E]
    (U : Finset ι) (hU : U.Nonempty) (w : ι → ℝ) (v v' : ι → E) {R : ℝ}
    (hw : ∀ i ∈ U, 0 < w i) (hv : ∀ i ∈ U, ‖v i - v' i‖ ≤ R) :
    ‖attentionMean U w v - attentionMean U w v'‖ ≤ R := by
  have hZ := sum_pos hw hU
  simp only [attentionMean, ← smul_sub, ← sum_sub_distrib, norm_smul, Real.norm_eq_abs,
    abs_of_pos (inv_pos.mpr hZ)]
  apply (inv_mul_le_iff₀ hZ).2
  rw [sum_mul]
  refine (norm_sum_le ..).trans (sum_le_sum fun i hi => ?_)
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (hw i hi)]
  exact mul_le_mul_of_nonneg_left (hv i hi) (hw i hi).le

open GQALandmarkNystromAndSharedProposal (softmaxMean weightedMean tanhR softmax_log_perturbation_tanh)

private theorem projected_mean [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U : Finset ι) (s : ι → ℝ) (v : ι → E) (e : E) :
    ⟪e, attentionMean U (Real.exp ∘ s) v⟫_ℝ = softmaxMean U s (fun i => ⟪e, v i⟫_ℝ) := by
  simp [attentionMean, softmaxMean, weightedMean, real_inner_smul_right, inner_sum, div_eq_inv_mul]

private theorem mean_logit_change [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U : Finset ι) (hU : U.Nonempty) (s t : ι → ℝ) (v : ι → E) {D γ : ℝ}
    (hD : 0 ≤ D) (hγ : 0 ≤ γ) (hs : ∀ i ∈ U, |s i - t i| ≤ γ)
    (hv : ∀ i ∈ U, ∀ j ∈ U, ‖v i - v j‖ ≤ D) :
    ‖attentionMean U (Real.exp ∘ s) v - attentionMean U (Real.exp ∘ t) v‖ ≤
      D * Real.tanh (γ / 2) := by
  let e := attentionMean U (Real.exp ∘ s) v - attentionMean U (Real.exp ∘ t) v
  change ‖e‖ ≤ _
  by_cases he : ‖e‖ = 0
  · rw [he]
    exact mul_nonneg hD (Real.tanh_zero ▸ tanh_mono (show 0 ≤ γ / 2 by positivity))
  obtain ⟨j, hj, hmin⟩ := U.exists_min_image (fun i => ⟪e, v i⟫_ℝ) hU
  have hinterval i (hi : i ∈ U) : ⟪e, v j⟫_ℝ ≤ ⟪e, v i⟫_ℝ ∧
      ⟪e, v i⟫_ℝ ≤ ⟪e, v j⟫_ℝ + ‖e‖ * D := by
    refine ⟨hmin i hi, ?_⟩
    have h := (real_inner_le_norm e (v i - v j)).trans
      (mul_le_mul_of_nonneg_left (hv i hi j hj) (norm_nonneg _))
    rw [inner_sub_right] at h
    linarith
  have h := softmax_log_perturbation_tanh U hU t s _ _ _ γ (mul_nonneg (norm_nonneg _) hD)
    hγ hs hinterval
  rw [← projected_mean, ← projected_mean, ← inner_sub_right] at h
  change |⟪e, e⟫_ℝ| ≤ _ at h
  rw [real_inner_self_eq_norm_mul_norm, abs_of_nonneg (by positivity), tanhR, ← Real.tanh_eq,
    mul_assoc] at h
  exact (le_of_mul_le_mul_left h (lt_of_le_of_ne (norm_nonneg _) (Ne.symm he)))

/-- Expand each merged representative into its visible copies. Errors in the scores
and values then contribute the sharp diameter term and the value radius. -/
theorem attention_perturbation_bound [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U : Finset ι) (hU : U.Nonempty) (s t : ι → ℝ) (v vBar : ι → E) {D γ R : ℝ}
    (hD : 0 ≤ D) (hγ : 0 ≤ γ) (hs : ∀ i ∈ U, |s i - t i| ≤ γ)
    (hd : ∀ i ∈ U, ∀ j ∈ U, ‖v i - v j‖ ≤ D) (hv : ∀ i ∈ U, ‖v i - vBar i‖ ≤ R) :
    ‖attentionMean U (Real.exp ∘ s) v - attentionMean U (Real.exp ∘ t) vBar‖ ≤
      D * Real.tanh (γ / 2) + R := by
  exact (norm_sub_le_norm_sub_add_norm_sub _ (attentionMean U (Real.exp ∘ t) v) _).trans
    (add_le_add (mean_logit_change U hU s t v hD hγ hs hd)
      (mean_value_change U hU _ v vBar (fun i _ => Real.exp_pos (t i)) hv))

/-- The dense row written as two finite sums over its groups and their members. -/
def fullAttention [AddCommGroup E] [Module ℝ E] (G : Finset κ) (C : κ → Finset ι)
    (s : ι → ℝ) (v : ι → E) : E :=
  (∑ g ∈ G, ∑ i ∈ C g, Real.exp (s i))⁻¹ • ∑ g ∈ G, ∑ i ∈ C g, Real.exp (s i) • v i

private theorem grouped_mean [AddCommGroup E] [Module ℝ E] (G : Finset κ) (C : κ → Finset ι)
    (s : ι → ℝ) (v : ι → E) (hne : ∀ g ∈ G, (C g).Nonempty) :
    fullAttention G C s v = attentionMean G (fun g => ∑ i ∈ C g, Real.exp (s i))
      (fun g => attentionMean (C g) (Real.exp ∘ s) v) := by
  unfold fullAttention attentionMean
  congr 1
  exact sum_congr rfl fun g hg => by
    simp [smul_smul, (exp_sum_pos (C g) (hne g hg) s).ne']

private theorem mean_weight_congr [AddCommGroup E] [Module ℝ E]
    (G : Finset κ) {w w' : κ → ℝ} (c : κ → E) (h : ∀ g ∈ G, w g = w' g) :
    attentionMean G w c = attentionMean G w' c := by
  unfold attentionMean
  rw [sum_congr rfl h, sum_congr rfl fun g hg => congrArg (fun z : ℝ => z • c g) (h g hg)]

private theorem tanh_le_id {x : ℝ} (hx : 0 ≤ x) : Real.tanh x ≤ x := by
  have h := Real.le_log_one_add_of_nonneg (sub_nonneg.mpr
    (Real.one_le_exp_iff.mpr (show 0 ≤ 2 * x by positivity)))
  rw [add_sub_cancel, Real.log_exp] at h
  have ht := exp_contrast 0 (2*x)
  simp only [Real.exp_zero, sub_zero, mul_div_cancel_left₀ _ (two_ne_zero : (2 : ℝ) ≠ 0)] at ht
  rw [← ht]
  rw [show Real.exp (2*x) - 1 + 2 = Real.exp (2*x) + 1 by ring] at h
  rw [mul_div_assoc] at h
  linarith only [h]

private theorem log_cosh_le {x : ℝ} (hx : 0 ≤ x) : Real.log (Real.cosh x) ≤ x^2 / 2 := by
  let f (t : ℝ) := Real.cosh t * Real.exp (-(t^2 / 2))
  let slope (t : ℝ) := (Real.sinh t - t * Real.cosh t) * Real.exp (-(t^2 / 2))
  have deriv (t : ℝ) : HasDerivAt f (slope t) t := by
    have hc : HasDerivAt Real.cosh (Real.sinh t) t := by
      simp_rw [funext Real.cosh_eq, Real.sinh_eq]
      convert ((Real.hasDerivAt_exp t).add ((hasDerivAt_id t).neg.exp)).div_const 2 using 1 <;> simp
      ring
    have he := (((hasDerivAt_id t).mul (hasDerivAt_id t)).div_const 2).neg.exp
    convert hc.mul he using 1
    · funext u
      simp [f, pow_two]
    · simp [slope, pow_two]
      ring
  have bound t (ht : t ∈ Set.Ico 0 x) : slope t ≤ 0 := by
    have h := tanh_le_id ht.1
    rw [Real.tanh_eq_sinh_div_cosh, div_le_iff₀ (Real.cosh_pos _)] at h
    exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr h) (Real.exp_pos _).le
  have h := image_le_of_deriv_right_le_deriv_boundary (f := f) (B := fun _ => (1 : ℝ))
    (fun t _ => (deriv t).continuousAt.continuousWithinAt)
    (fun t _ => (deriv t).hasDerivWithinAt) (by simp [f]) continuousOn_const
    (fun t _ => (hasDerivAt_const t 1).hasDerivWithinAt) bound (show x ∈ Set.Icc 0 x from ⟨hx, le_rfl⟩)
  apply (Real.log_le_iff_le_exp (Real.cosh_pos _)).2
  simpa [f, Real.exp_neg, ← div_eq_mul_inv, div_le_one (Real.exp_pos _)] using h

/-- Arithmetic score and value centering separate the between-group and within-group errors.
The second inequality gives a quadratic score term and a linear value term. -/
theorem combined_centroid_bound [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (G : Finset κ) (hG : G.Nonempty) (C : κ → Finset ι) (hne : ∀ g ∈ G, (C g).Nonempty)
    (s : ι → ℝ) (v : ι → E) (sBar : κ → ℝ) {γ D R : ℝ} (hγ : 0 ≤ γ) (hD : 0 ≤ D)
    (hc : ∀ g ∈ G, ∑ i ∈ C g, (s i - sBar g) = 0)
    (hs : ∀ g ∈ G, ∀ i ∈ C g, |s i - sBar g| ≤ γ)
    (hv : ∀ g ∈ G, ∀ i ∈ C g, ‖v i - centroid (C g) v‖ ≤ R)
    (hd : ∀ g ∈ G, ∀ h ∈ G, ‖centroid (C g) v - centroid (C h) v‖ ≤ D) :
    let M := fun g => ((C g).card : ℝ) * Real.exp (sBar g)
    let err := ‖fullAttention G C s v - attentionMean G M (fun g => centroid (C g) v)‖
    let cert := D * Real.tanh (Real.log (Real.cosh γ) / 4) + R * Real.tanh γ
    err ≤ cert ∧ cert ≤ D * γ^2 / 8 + R * γ := by
  intro M err cert
  let W g := ∑ i ∈ C g, Real.exp (s i)
  let c g := centroid (C g) v
  let V g := attentionMean (C g) (Real.exp ∘ s) v
  let L := Real.log (Real.cosh γ)
  have hW g hg : 0 < W g := exp_sum_pos _ (hne g hg) _
  have hM g (hg : g ∈ G) : 0 < M g := by
    have hm : 0 < ((C g).card : ℝ) := by exact_mod_cast (hne g hg).card_pos
    exact mul_pos hm (Real.exp_pos _)
  have ratio g hg := centered_mass_sandwich (C g) (hne g hg) s hγ (hc g hg) (hs g hg)
  have rho g (hg : g ∈ G) : 0 ≤ Real.log (W g / M g) ∧ Real.log (W g / M g) ≤ L :=
    ⟨Real.log_nonneg (ratio g hg).1, Real.log_le_log (div_pos (hW g hg) (hM g hg)) (ratio g hg).2⟩
  obtain ⟨g₀, hg₀⟩ := hG
  have hL := (rho g₀ hg₀).1.trans (rho g₀ hg₀).2
  obtain ⟨i, hi⟩ := hne g₀ hg₀
  have hR := (norm_nonneg _).trans (hv g₀ hg₀ i hi)
  have hs' g (hg : g ∈ G) : |Real.log (W g) - (Real.log (M g) + L / 2)| ≤ L / 2 := by
    obtain ⟨hl, hu⟩ := rho g hg
    rw [Real.log_div (hW g hg).ne' (hM g hg).ne'] at hl hu
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  have between := mean_logit_change G ⟨g₀, hg₀⟩ _ _ c hD (show 0 ≤ L / 2 by positivity) hs' hd
  have scaled : attentionMean G (Real.exp ∘ (fun g => Real.log (M g) + L / 2)) c =
      attentionMean G M c := by
    rw [← attention_scale G M c (Real.exp_ne_zero (L / 2))]
    exact mean_weight_congr G c fun g hg => by
      simp [Real.exp_add, Real.exp_log (hM g hg), mul_comm]
  have trueWeights : attentionMean G (Real.exp ∘ (fun g => Real.log (W g))) c = attentionMean G W c :=
    mean_weight_congr G c fun g hg => Real.exp_log (hW g hg)
  rw [scaled, trueWeights, show L / 2 / 2 = L / 4 by ring] at between
  constructor
  · dsimp only [err, cert]
    rw [grouped_mean G C s v hne]
    exact (norm_sub_le_norm_sub_add_norm_sub _ (attentionMean G W c) _).trans <| by
      rw [add_comm]
      exact add_le_add between (mean_value_change G ⟨g₀, hg₀⟩ W V c hW
        (fun g hg => cluster_value_error (C g) (hne g hg) s v (hs g hg) (hv g hg)))
  · have hm : Real.tanh (L / 4) ≤ γ^2 / 8 :=
      (tanh_le_id (by positivity)).trans (by dsimp [L]; linarith [log_cosh_le hγ])
    dsimp only [cert]
    rw [mul_div_assoc]
    exact add_le_add (mul_le_mul_of_nonneg_left hm hD) (mul_le_mul_of_nonneg_left (tanh_le_id hγ) hR)

/-- Secant-midpoint estimate with a computable denominator and per-cluster score and value radii. -/
theorem secant_midpoint_certificate [NormedAddCommGroup E] [NormedSpace ℝ E]
    (G : Finset κ) (hG : G.Nonempty) (C : κ → Finset ι) (hne : ∀ g ∈ G, (C g).Nonempty)
    (s : ι → ℝ) (v : ι → E) (sBar γ R : κ → ℝ) (hγ : ∀ g ∈ G, 0 ≤ γ g)
    (hc : ∀ g ∈ G, ∑ i ∈ C g, (s i - sBar g) = 0)
    (hs : ∀ g ∈ G, ∀ i ∈ C g, |s i - sBar g| ≤ γ g)
    (hv : ∀ g ∈ G, ∀ i ∈ C g, ‖v i - centroid (C g) v‖ ≤ R g) :
    let M := fun g => ((C g).card : ℝ) * Real.exp (sBar g)
    let H := fun g => Real.cosh (γ g)
    let mid := attentionMean G (fun g => M g * ((1 + H g) / 2)) (fun g => centroid (C g) v)
    ‖fullAttention G C s v - mid‖ ≤
      (∑ g ∈ G, M g * ((H g - 1) / 2 * ‖centroid (C g) v - mid‖ + R g * Real.sinh (γ g))) /
        ∑ g ∈ G, M g := by
  intro M H mid
  let A g := M g * ((1 + H g) / 2)
  let W g := ∑ i ∈ C g, Real.exp (s i)
  let V g := attentionMean (C g) (Real.exp ∘ s) v
  let c g := centroid (C g) v
  have hM g (hg : g ∈ G) : 0 < M g := by
    have hm : 0 < ((C g).card : ℝ) := by exact_mod_cast (hne g hg).card_pos
    exact mul_pos hm (Real.exp_pos _)
  have hA g (hg : g ∈ G) : 0 < A g :=
    mul_pos (hM g hg) (half_pos (add_pos zero_lt_one (Real.cosh_pos _)))
  have hW g hg : 0 < W g := exp_sum_pos _ (hne g hg) _
  have mass g (hg : g ∈ G) : M g ≤ W g ∧ W g ≤ H g * M g := by
    have h := centered_mass_sandwich (C g) (hne g hg) s (hγ g hg) (hc g hg) (hs g hg)
    exact ⟨(one_le_div (hM g hg)).1 h.1, (div_le_iff₀ (hM g hg)).1 h.2⟩
  have hmid : (∑ g ∈ G, A g) • mid = ∑ g ∈ G, A g • c g := by
    dsimp only [mid, attentionMean]
    rw [smul_smul, mul_inv_cancel₀ (sum_pos hA hG).ne', one_smul]
  have cancel : (∑ g ∈ G, A g • (c g - mid)) = 0 := by
    simp only [smul_sub, sum_sub_distrib, ← sum_smul, hmid, sub_self]
  let residual g := (W g - A g) • (c g - mid) + W g • (V g - c g)
  have decomp : (∑ g ∈ G, W g • (V g - mid)) = ∑ g ∈ G, residual g := by
    rw [← sub_zero (∑ g ∈ G, W g • (V g - mid)), ← cancel, ← sum_sub_distrib]
    exact sum_congr rfl fun g _ => by dsimp [residual]; simp only [smul_sub, sub_smul]; abel
  have localBound g (hg : g ∈ G) : ‖residual g‖ ≤
      M g * ((H g - 1) / 2 * ‖c g - mid‖ + R g * Real.sinh (γ g)) := by
    obtain ⟨hl, hu⟩ := mass g hg
    have weight : |W g - A g| ≤ M g * ((H g - 1) / 2) := by
      dsimp [A]
      exact abs_le.mpr ⟨by linarith, by linarith⟩
    have value := cluster_value_error (C g) (hne g hg) s v (hs g hg) (hv g hg)
    change ‖V g - c g‖ ≤ R g * Real.tanh (γ g) at value
    have hn := (norm_nonneg _).trans value
    calc
      _ ≤ ‖(W g - A g) • (c g - mid)‖ + ‖W g • (V g - c g)‖ := norm_add_le ..
      _ ≤ (M g * ((H g - 1) / 2)) * ‖c g - mid‖ + (H g * M g) * (R g * Real.tanh (γ g)) := by
        simp only [norm_smul, Real.norm_eq_abs, abs_of_pos (hW g hg)]
        exact add_le_add (mul_le_mul_of_nonneg_right weight (norm_nonneg _))
          ((mul_le_mul_of_nonneg_left value (hW g hg).le).trans (mul_le_mul_of_nonneg_right hu hn))
      _ = _ := by
        dsimp only [H]
        rw [Real.tanh_eq_sinh_div_cosh]
        field_simp [(Real.cosh_pos (γ g)).ne']
  have hz := sum_pos hW hG
  have hzlo := sum_pos hM hG
  have hnorm := (norm_sum_le ..).trans (sum_le_sum localBound)
  rw [grouped_mean G C s v hne]
  change ‖attentionMean G W V - mid‖ ≤ _
  rw [← mean_sub_const G W V mid hz.ne']
  unfold attentionMean
  rw [decomp, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hz), ← div_eq_inv_mul]
  exact (div_le_div_of_nonneg_right hnorm hz.le).trans
    (div_le_div_of_nonneg_left ((norm_nonneg _).trans hnorm) hzlo
      (sum_le_sum fun g hg => (mass g hg).1))

/-! ## Temporal M-RoPE and invariant coordinates -/

/-- Squared displacement in the two physical coordinates of a rotary pair. -/
def pairDrift (δ x y : ℝ) : ℝ :=
  (Real.cos δ * x - Real.sin δ * y - x)^2 + (Real.sin δ * x + Real.cos δ * y - y)^2

/-- The energy multiplier for one pair is determined by the half angle. -/
theorem rotary_pair_drift (δ x y : ℝ) :
    pairDrift δ x y = 4 * Real.sin (δ / 2)^2 * (x^2 + y^2) := by
  have h := Real.cos_two_mul_eq_one_sub (δ / 2)
  rw [mul_div_cancel₀ _ (by norm_num : (2 : ℝ) ≠ 0)] at h
  calc
    _ = (Real.sin δ ^ 2 + Real.cos δ ^ 2 + 1 - 2 * Real.cos δ) * (x^2 + y^2) := by
      unfold pairDrift
      ring
    _ = _ := by rw [Real.sin_sq_add_cos_sq, h]; ring

/-- Every non-temporal pair has relative phase zero, including pairs of unchanged coordinates. -/
theorem mixed_axis_drift [DecidableEq ι] (P T : Finset ι) (hT : T ⊆ P)
    (ω x y : ι → ℝ) (dt : ℝ) :
    (∑ j ∈ P, pairDrift (if j ∈ T then ω j * dt else 0) (x j) (y j)) =
      4 * ∑ j ∈ T, Real.sin (ω j * dt / 2)^2 * ((x j)^2 + (y j)^2) := by
  rw [← sum_sdiff hT, mul_sum]
  have hz : (∑ j ∈ P \ T, pairDrift (if j ∈ T then ω j * dt else 0) (x j) (y j)) = 0 :=
    sum_eq_zero fun j hj => by simp [pairDrift, (mem_sdiff.mp hj).2]
  rw [hz, zero_add]
  exact sum_congr rfl fun j hj => by simp [hj, rotary_pair_drift, mul_assoc]

/-- Whole-key drift vanishes precisely when each temporal pair carrying energy has zero sine. -/
theorem zero_drift_iff [DecidableEq ι] (P T : Finset ι) (hT : T ⊆ P)
    (ω x y : ι → ℝ) (dt : ℝ) :
    (∑ j ∈ P, pairDrift (if j ∈ T then ω j * dt else 0) (x j) (y j)) = 0 ↔
      ∀ j ∈ T, (x j)^2 + (y j)^2 ≠ 0 → Real.sin (ω j * dt / 2) = 0 := by
  rw [mixed_axis_drift P T hT, mul_eq_zero, or_iff_right (by norm_num : (4 : ℝ) ≠ 0),
    sum_eq_zero_iff_of_nonneg (fun _ _ => by positivity)]
  constructor
  · intro h j hj he
    exact sq_eq_zero_iff.mp ((mul_eq_zero.mp (h j hj)).resolve_right he)
  · intro h j hj
    by_cases he : (x j)^2 + (y j)^2 = 0
    · simp [he]
    · simp [h j hj he]

/-- A half-turn negates the pair, quadruples its displacement energy, and reverses its self-dot. -/
theorem phase_reversal (x y : ℝ) :
    ProjectionAlgebraAndGauges.rot2 Real.pi *ᵥ ![x, y] = ![-x, -y] ∧
    pairDrift Real.pi x y = 4 * (x^2 + y^2) ∧
    Real.sqrt (pairDrift Real.pi x y) = 2 * Real.sqrt (x^2 + y^2) ∧
    ![x, y] ⬝ᵥ (ProjectionAlgebraAndGauges.rot2 Real.pi *ᵥ ![x, y]) = -(x^2 + y^2) := by
  have h : ProjectionAlgebraAndGauges.rot2 Real.pi *ᵥ ![x, y] = ![-x, -y] := by
    ext i
    fin_cases i <;> simp [ProjectionAlgebraAndGauges.rot2, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  have hd : pairDrift Real.pi x y = 4 * (x^2 + y^2) := by simp [pairDrift]; ring
  refine ⟨h, hd, ?_, ?_⟩
  · rw [hd, Real.sqrt_mul (by norm_num)]
    norm_num
  · rw [h]; simp [dotProduct, Fin.sum_univ_two]; ring

/-- The invariant slab contributes one common dot. A shared value needs one final scaling. -/
theorem split_invariant_attention [AddCommGroup E] [Module ℝ E] (F : Finset ι)
    {dI dT : ℕ} (qI kI : Fin dI → ℝ) (qT : Fin dT → ℝ) (kT : ι → Fin dT → ℝ) (v : E) :
    let c := qI ⬝ᵥ kI
    let τ := fun t => qT ⬝ᵥ kT t
    let mass := Real.exp c * ∑ t ∈ F, Real.exp (τ t)
    (∀ t ∈ F, (Fin.append qI qT) ⬝ᵥ (Fin.append kI (kT t)) = c + τ t) ∧
    (∑ t ∈ F, Real.exp (c + τ t)) = mass ∧
      (∑ t ∈ F, Real.exp (c + τ t) • v) = mass • v := by
  dsimp only
  constructor
  · intro t _
    simp [dotProduct, Fin.sum_univ_add]
  · simp only [Real.exp_add, ← mul_sum, ← sum_smul, and_self]

/-- Exact fraction of coordinate products saved under the fixed-spatial-phase assumption.
The three 16-frame fractions use the Qwen2-VL, Qwen3-VL and QFN head layouts in order. -/
def savedFraction (frames width invariant : ℕ) : ℝ :=
  1 - (invariant + frames * (width - invariant) : ℕ) / (frames * width : ℝ)

/-- Product accounting, including the QFN crossover at 65 frames. -/
theorem split_qk_product_counts {F d dI : ℕ} (hF : 0 < F) (hd : 0 < d) (hI : dI ≤ d) :
    savedFraction F d dI = (1 - 1 / (F : ℝ)) * dI / d ∧
    savedFraction 16 128 96 = 70.3125 / 100 ∧ savedFraction 16 128 80 = 58.59375 / 100 ∧
    savedFraction 16 256 234 = 85.693359375 / 100 ∧ savedFraction 65 256 234 = 90 / 100 := by
  constructor
  · simp only [savedFraction, Nat.cast_add, Nat.cast_mul, Nat.cast_sub hI]
    have hF' : (F : ℝ) ≠ 0 := by positivity
    have hd' : (d : ℝ) ≠ 0 := by positivity
    field_simp
    ring
  · norm_num [savedFraction]

/-- Exponentiating the mean of two opposite frame scores strictly undercounts their mass. -/
theorem phasor_averaging_witness :
    Real.exp 1 + Real.exp (-1) = 2 * Real.cosh 1 ∧
    2 * Real.cosh 1 > 2 * Real.exp ((1 + (-1)) / 2) := by
  have hp := Real.exp_pos 1
  have hgt : 1 < Real.exp 1 := Real.one_lt_exp_iff.mpr zero_lt_one
  have hs := sq_pos_of_pos (sub_pos.mpr hgt)
  rw [Real.cosh_eq]
  constructor
  · ring
  · norm_num only [add_neg_cancel, zero_div, Real.exp_zero, mul_one]
    rw [Real.exp_neg]
    field_simp
    nlinarith

/-- One prepared FP16 key and value of width 256 serve all sixteen matching occurrences. -/
theorem pre_rope_payload_bytes :
    KVSplitHadamardAndGQAValueSkip.fp16HeadBytes = 1024 ∧
    16 * KVSplitHadamardAndGQAValueSkip.fp16HeadBytes = 16384 ∧ 16384 / (1024 : ℕ) = 16 := by
  decide

/-! ## Two-stage service and tile order -/

/-- Completion time after each new tile becomes available at the end of its encoder call. -/
def pipeTime (a b : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => max (((n : ℝ) + 1) * a) (pipeTime a b n) + b

/-- Startup costs both stages, and every later tile costs the slower service time. -/
theorem pipeline_closed_form {a b : ℝ} (ha : 0 ≤ a) (T : ℕ) (hT : 0 < T) :
    pipeTime a b T = a + b + ((T : ℝ) - 1) * max a b := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hT.ne'
  induction n with
  | zero => simp [pipeTime, max_eq_left ha]
  | succ n ih =>
    rw [pipeTime, ih (by omega)]
    push_cast
    rcases le_total a b with h | h
    · have hstage : ((n : ℝ) + 1 + 1) * a ≤ a + b + (n + 1 - 1) * b := by
        nlinarith [mul_nonneg (Nat.cast_nonneg (α := ℝ) n) (sub_nonneg.mpr h)]
      rw [max_eq_right h, max_eq_right hstage]
      ring
    · rw [max_eq_left h, max_eq_left (by linarith : a + b + ((n : ℝ) + 1 - 1) * a ≤
        (n + 1 + 1) * a)]
      ring

/-- Completion at startup plus uninterrupted LLM service characterizes zero subsequent idle.
At equal positive service times the serial-to-overlapped ratio is exact. -/
theorem pipeline_idle_and_balanced_speedup {a b : ℝ} (ha : 0 ≤ a) {T : ℕ} (hT : 2 ≤ T) :
    (pipeTime a b T = a + T * b ↔ a ≤ b) ∧
    (0 < a → (T * (a + a)) / pipeTime a a T = 2 * T / (T + 1 : ℝ)) := by
  have ht : 0 < T := by omega
  have ht' : 1 < (T : ℝ) := by exact_mod_cast (show 1 < T by omega)
  rw [pipeline_closed_form ha T ht, pipeline_closed_form ha T ht, max_self]
  constructor
  · constructor
    · contrapose!
      intro h
      rw [max_eq_left h.le]
      nlinarith [mul_pos (sub_pos.mpr ht') (sub_pos.mpr h)]
    · intro h
      rw [max_eq_right h]; ring
  · intro hpos
    have hd : a + a + ((T : ℝ) - 1) * a = a * (T + 1) := by ring
    rw [hd]
    field_simp
    ring

/-- `U i` counts distinct effective encoder inputs through occurrence `i` (zero-based). -/
def dedupPipe (a b : ℝ) : {T : ℕ} → (Fin T → ℕ) → ℝ
  | 0, _ => 0
  | n + 1, U => max (a * U (Fin.last n)) (dedupPipe a b (fun i => U i.castSucc)) + b

/-- The critical occurrence maximizes its encoder-ready time plus the remaining LLM service. -/
theorem dedup_pipeline_closed_form {a b : ℝ} (ha : 0 ≤ a) {T : ℕ} (hT : 0 < T)
    (U : Fin T → ℕ) :
    dedupPipe a b U = univ.sup' ⟨⟨0, hT⟩, mem_univ _⟩
      (fun i : Fin T => a * U i + ((T : ℝ) - (i : ℕ)) * b) := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hT.ne'
  induction n with
  | zero =>
    simp [dedupPipe, Fin.last_zero, max_eq_left (mul_nonneg ha (Nat.cast_nonneg _))]
  | succ n ih =>
    let prev (i : Fin (n + 1)) := a * U i.castSucc + (((n : ℝ) + 1) - (i : ℕ)) * b
    let curr (i : Fin (n + 2)) := a * U i + (((n : ℝ) + 2) - (i : ℕ)) * b
    have last : curr (Fin.last (n + 1)) = a * U (Fin.last (n + 1)) + b := by
      simp [curr]; ring
    have step (i : Fin (n + 1)) : curr i.castSucc = prev i + b := by
      simp [prev, curr]; ring
    have ih' : dedupPipe a b (fun i : Fin (n + 1) => U i.castSucc) =
        univ.sup' univ_nonempty prev := by simpa [prev] using ih (by omega) (fun i => U i.castSucc)
    change max _ (dedupPipe a b (fun i : Fin (n + 1) => U i.castSucc)) + b = _
    rw [ih']
    have hc : ((n + 2 : ℕ) : ℝ) = (n : ℝ) + 2 := by push_cast; ring
    rw [hc]
    change max _ (univ.sup' univ_nonempty prev) + b = univ.sup' univ_nonempty curr
    obtain ⟨k, _, hk⟩ := univ.exists_mem_eq_sup' univ_nonempty prev
    apply le_antisymm
    · rw [← max_add_add_right, max_le_iff, ← last, hk, ← step]
      exact ⟨le_sup' curr (mem_univ _), le_sup' curr (mem_univ _)⟩
    · apply sup'_le
      intro i _
      refine Fin.lastCases ?_ (fun j => ?_) i
      · rw [last]
        gcongr
        exact le_max_left ..
      · rw [step]
        exact add_le_add_left ((le_sup' prev (mem_univ j)).trans (le_max_right ..)) b

/-- The number of distinct effective inputs in the inclusive prefix ending at `i`. -/
def prefixUnique {T : ℕ} [DecidableEq ι] (tiles : Fin T → ι) (i : Fin T) : ℕ :=
  ((univ.filter fun j => j ≤ i).image tiles).card

/-- First-occurrence counts are 1,1,2,2 for AABB and 1,2,2,2 for ABAB.
With a slower LLM the encoder savings can leave the completion time unchanged. -/
theorem dedup_order_witnesses :
    let aabb := prefixUnique ![false, false, true, true]
    let abab := prefixUnique ![false, true, false, true]
    pipeTime 5 1 4 = 21 ∧ dedupPipe 5 1 aabb = 12 ∧
    dedupPipe 5 1 abab = 13 ∧ pipeTime 1 5 4 = 21 ∧ dedupPipe 1 5 aabb = 21 := by
  have h₁ : prefixUnique ![false, false, true, true] = ![1, 1, 2, 2] := by decide
  have h₂ : prefixUnique ![false, true, false, true] = ![1, 2, 2, 2] := by decide
  norm_num [h₁, h₂, pipeTime, dedupPipe, Fin.last, max_def]

/-- Identical pixels with different validity masks have different masked means. -/
theorem masked_tile_cache_witness :
    let pixels : Fin 2 → ℝ := ![0, 2]
    let encode := fun mask : Fin 2 → ℝ => (∑ i, mask i * pixels i) / ∑ i, mask i
    encode ![1, 1] = 1 ∧ encode ![1, 0] = 0 := by
  norm_num [Fin.sum_univ_two]
end

end MLResearch.VLMTokenMergingAndMRoPE
