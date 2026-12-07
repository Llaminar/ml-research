/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# Exact rounding certificates for jointly omitted attention tiles

The attention means and gate are real-valued. A floating-point rounding contract identifies
the word returned throughout an open cell. The SingleQ8 payload carries the FP32 word itself
and uses its decoded value for all signed byte codes. Width ratios compare symmetric binade
cells at a common center. At other inputs the strict skip test uses each actual cell margin.
-/

namespace MLResearch.QSAExactQuantizedRoundingSkip

open Finset

noncomputable section

/-- Logistic gate applied to one attention coordinate. -/
def sigmoid (g : ℝ) : ℝ := (1 + Real.exp (-g))⁻¹

/-- Every finite gate is strictly positive. -/
theorem sigmoid_pos (g : ℝ) : 0 < sigmoid g := by
  unfold sigmoid
  positivity

/-- Every finite gate is strictly below one. -/
theorem sigmoid_lt_one (g : ℝ) : sigmoid g < 1 := by
  unfold sigmoid
  exact inv_lt_one_of_one_lt₀ (lt_add_of_pos_right _ (Real.exp_pos _))

/-- The logistic derivative factor is at most one quarter. -/
theorem sigmoid_deriv_bound (g : ℝ) : sigmoid g * (1 - sigmoid g) ≤ 1 / 4 := by
  nlinarith [sq_nonneg (1 / 2 - sigmoid g)]

private theorem exp_ratio_bound {h : ℝ} (hh : 0 ≤ h) :
    (Real.exp h - 1) / (Real.exp h + 1) ≤ h / 2 := by
  rw [div_le_iff₀ (by positivity : 0 < Real.exp h + 1)]
  by_cases h₂ : h < 2
  · have he := (le_div_iff₀ (by linarith : 0 < 2 - h)).mp
      (Real.exp_le_two_add_div_two_sub hh h₂)
    linarith
  · nlinarith [mul_nonneg (by linarith : 0 ≤ h - 2) (Real.exp_pos h).le]

private theorem sigmoid_diff_of_le {a b : ℝ} (hab : a ≤ b) :
    |sigmoid b - sigmoid a| ≤ 1 / 4 * |b - a| := by
  let h := (b - a) / 2
  let E := Real.exp h
  let z := Real.exp (-b)
  have hh : 0 ≤ h := by dsimp [h]; linarith
  have hE : 1 ≤ E := Real.one_le_exp hh
  have hz : 0 < z := Real.exp_pos _
  have heq : Real.exp (-a) = z * E ^ 2 := by
    dsimp [z, E]
    rw [sq, ← Real.exp_add, ← Real.exp_add]
    congr 1
    dsimp [h]
    ring
  have hd : 0 < (1 + z) * (1 + z * E ^ 2) := by positivity
  have hdiff : sigmoid b - sigmoid a = z * (E - 1) * (E + 1) /
      ((1 + z) * (1 + z * E ^ 2)) := by
    unfold sigmoid
    rw [heq]
    change (1 + z)⁻¹ - (1 + z * E ^ 2)⁻¹ = _
    field_simp
    ring
  rw [hdiff, abs_of_nonneg (div_nonneg
    (mul_nonneg (mul_nonneg hz.le (sub_nonneg.mpr hE)) (by positivity)) hd.le),
    abs_of_nonneg (sub_nonneg.mpr hab)]
  calc
    _ ≤ (E - 1) / (E + 1) := by
      rw [div_le_div_iff₀ hd (by positivity)]
      nlinarith only [mul_nonneg (sub_nonneg.mpr hE) (sq_nonneg (1 - z * E))]
    _ ≤ h / 2 := exp_ratio_bound hh
    _ = _ := by dsimp [h]; ring

/-- The logistic gate is globally Lipschitz with constant one quarter. -/
theorem sigmoid_lipschitz_quarter (g g' : ℝ) :
    |sigmoid g - sigmoid g'| ≤ (1 / 4) * |g - g'| := by
  rcases le_total g' g with h | h
  · exact sigmoid_diff_of_le h
  · rw [abs_sub_comm (sigmoid g), abs_sub_comm g]
    exact sigmoid_diff_of_le h

/-- A fixed gate multiplies the absolute perturbation by its exact gate value. -/
theorem gated_fixed_contraction (g a a' : ℝ) :
    |sigmoid g * a - sigmoid g * a'| = sigmoid g * |a - a'| := by
  rw [← mul_sub, abs_mul, abs_of_pos (sigmoid_pos g)]

/-- A fixed logistic gate is nonexpansive. -/
theorem gated_fixed_contraction_le (g a a' : ℝ) :
    |sigmoid g * a - sigmoid g * a'| ≤ |a - a'| := by
  rw [gated_fixed_contraction]
  exact mul_le_of_le_one_left (abs_nonneg _) (sigmoid_lt_one g).le

/-- A fixed finite gate strictly contracts every nonzero perturbation. -/
theorem gated_fixed_contraction_lt (g a a' : ℝ) (h : a ≠ a') :
    |sigmoid g * a - sigmoid g * a'| < |a - a'| := by
  rw [gated_fixed_contraction]
  exact mul_lt_of_lt_one_left (abs_pos.mpr (sub_ne_zero.mpr h)) (sigmoid_lt_one g)

/-- Simultaneous errors in the gate and the attention mean have this additive bound. -/
theorem gated_joint_perturbation (g g' a a' : ℝ) :
    |sigmoid g * a - sigmoid g' * a'| ≤
      sigmoid g * |a - a'| + (1 / 4) * |a'| * |g - g'| := by
  calc
    _ ≤ |sigmoid g * a - sigmoid g * a'| + |sigmoid g * a' - sigmoid g' * a'| :=
      abs_sub_le _ _ _
    _ = sigmoid g * |a - a'| + |sigmoid g - sigmoid g'| * |a'| := by
      rw [gated_fixed_contraction, ← sub_mul, abs_mul]
    _ ≤ _ := by
      linarith only [mul_le_mul_of_nonneg_right (sigmoid_lipschitz_quarter g g') (abs_nonneg a')]

variable {ι : Type*}

/-- Normalized scalar attention on the supplied finite set of tokens. -/
def attnMean (A : Finset ι) (w v : ι → ℝ) : ℝ :=
  (∑ i ∈ A, w i * v i) / (∑ i ∈ A, w i)

section Omission

variable [DecidableEq ι] {R U : Finset ι} {w v : ι → ℝ} {M W : ℝ}

/-- Restoring any disjoint union of omitted tiles changes the retained mean by at most
the omitted fraction of the total mass times the centered value radius. -/
theorem multiTile_omission_error_le (hRU : Disjoint R U) (hR : 0 < ∑ i ∈ R, w i)
    (hw : ∀ i ∈ U, 0 ≤ w i) (hv : ∀ i ∈ U, |v i - attnMean R w v| ≤ M) :
    |attnMean (R ∪ U) w v - attnMean R w v| ≤
      ((∑ i ∈ U, w i) / ((∑ i ∈ R, w i) + ∑ i ∈ U, w i)) * M := by
  let y := attnMean R w v
  have hz := add_pos_of_pos_of_nonneg hR (sum_nonneg hw)
  have hy : y * (∑ i ∈ R, w i) = ∑ i ∈ R, w i * v i := div_mul_cancel₀ _ hR.ne'
  have he : attnMean (R ∪ U) w v - y =
      (∑ i ∈ U, w i * (v i - y)) / ((∑ i ∈ R, w i) + ∑ i ∈ U, w i) := by
    rw [attnMean, sum_union hRU, sum_union hRU, div_sub' hz.ne']
    simp only [mul_sub, sum_sub_distrib, ← sum_mul]
    rw [add_mul, mul_comm (∑ i ∈ R, w i) y, hy]
    ring
  change |attnMean (R ∪ U) w v - y| ≤ _
  rw [he, abs_div, abs_of_pos hz, div_mul_eq_mul_div]
  apply div_le_div_of_nonneg_right _ hz.le
  rw [sum_mul]
  apply (abs_sum_le_sum_abs ..).trans
  apply sum_le_sum
  intro i hi
  rw [abs_mul, abs_of_nonneg (hw i hi)]
  exact mul_le_mul_of_nonneg_left (hv i hi) (hw i hi)

/-- A uniform value-magnitude bound also gives a centered omission certificate. -/
theorem multiTile_omission_uniform_bound {B : ℝ} (hRU : Disjoint R U)
    (hR : 0 < ∑ i ∈ R, w i) (hw : ∀ i ∈ U, 0 ≤ w i) (hv : ∀ i ∈ U, |v i| ≤ B) :
    |attnMean (R ∪ U) w v - attnMean R w v| ≤
      ((∑ i ∈ U, w i) / ((∑ i ∈ R, w i) + ∑ i ∈ U, w i)) * (|attnMean R w v| + B) := by
  apply multiTile_omission_error_le hRU hR hw
  intro i hi
  calc
    _ ≤ |v i| + |attnMean R w v| := abs_sub _ _
    _ ≤ _ := by linarith [hv i hi]

/-- Any upper bound on the total omitted mass can replace the exact mass in the
certificate for a nonnegative value radius, including when the omitted set is empty. -/
theorem multiTile_omission_weight_upper (hRU : Disjoint R U) (hR : 0 < ∑ i ∈ R, w i)
    (hw : ∀ i ∈ U, 0 ≤ w i) (hv : ∀ i ∈ U, |v i - attnMean R w v| ≤ M)
    (hM : 0 ≤ M) (hW : (∑ i ∈ U, w i) ≤ W) :
    |attnMean (R ∪ U) w v - attnMean R w v| ≤ (W / ((∑ i ∈ R, w i) + W)) * M := by
  apply (multiTile_omission_error_le hRU hR hw hv).trans
  apply mul_le_mul_of_nonneg_right _ hM
  have hU := sum_nonneg hw
  rw [div_le_div_iff₀ (add_pos_of_pos_of_nonneg hR hU) (add_pos_of_pos_of_nonneg hR (hU.trans hW))]
  linarith only [mul_le_mul_of_nonneg_right hW hR.le]

/-- Summing the token count times the exponential logit bound over disjoint tiles
provides an upper bound on the mass of their union. -/
theorem omitted_mass_le_tile_peaks {τ : Type*} (tiles : Finset τ) (tokens : τ → Finset ι)
    (logit : ι → ℝ) (peak : τ → ℝ) (shift : ℝ) (hd : (tiles : Set τ).PairwiseDisjoint tokens)
    (hpeak : ∀ t ∈ tiles, ∀ i ∈ tokens t, logit i ≤ peak t) :
    (∑ i ∈ tiles.biUnion tokens, Real.exp (logit i - shift)) ≤
      ∑ t ∈ tiles, ((tokens t).card : ℝ) * Real.exp (peak t - shift) := by
  rw [sum_biUnion hd]
  apply sum_le_sum
  intro t ht
  calc
    _ ≤ ∑ _i ∈ tokens t, Real.exp (peak t - shift) :=
      sum_le_sum fun i hi => Real.exp_le_exp.mpr (sub_le_sub_right (hpeak t ht i hi) _)
    _ = _ := by rw [sum_const, nsmul_eq_mul]

end Omission

/-- Distance to the closer of the two open-cell boundaries. -/
def cellMargin (x lo hi : ℝ) : ℝ := min (x - lo) (hi - x)

private theorem mem_of_pos_margin {x lo hi : ℝ} (h : 0 < cellMargin x lo hi) :
    x ∈ Set.Ioo lo hi := by
  obtain ⟨hl, hu⟩ := lt_min_iff.mp h
  exact ⟨by linarith, by linarith⟩

private theorem mem_of_lt_margin {x x' lo hi : ℝ} (h : |x' - x| < cellMargin x lo hi) :
    x' ∈ Set.Ioo lo hi := by
  obtain ⟨hl, hu⟩ := lt_min_iff.mp h
  obtain ⟨hl', _⟩ := abs_lt.mp hl
  obtain ⟨_, hu'⟩ := abs_lt.mp hu
  exact ⟨by linarith, by linarith⟩

/-- A displacement strictly smaller than the remaining cell margin preserves any
output that is constant on the open interval. -/
theorem const_on_cell_of_lt_margin {α : Type*} {Q : ℝ → α} {x x' lo hi : ℝ}
    (hQ : ∀ u v, lo < u → u < hi → lo < v → v < hi → Q u = Q v)
    (hl : lo < x) (hu : x < hi) (h : |x' - x| < cellMargin x lo hi) : Q x' = Q x := by
  have hx' := mem_of_lt_margin h
  exact hQ x' x hx'.1 hx'.2 hl hu

/-- A nearest candidate must be the center word strictly between its two midpoints.
The gap hypothesis puts every competing word at or beyond an adjacent representable value. -/
theorem nearest_word_on_float_cell {Word : Type*} (decode : Word → ℝ) {word center : Word}
    {x uLo uHi : ℝ} (hLo : 0 < uLo) (hHi : 0 < uHi)
    (hgap : word ≠ center →
      decode word ≤ decode center - uLo ∨ decode center + uHi ≤ decode word)
    (hnearest : |x - decode word| ≤ |x - decode center|)
    (hx : x ∈ Set.Ioo (decode center - uLo / 2) (decode center + uHi / 2)) : word = center := by
  by_contra h
  obtain ⟨hl, hu⟩ := hx
  rcases le_total x (decode center) with hc | hc
  · rw [abs_of_nonpos (sub_nonpos.mpr hc)] at hnearest
    obtain ⟨ha, hb⟩ := abs_le.mp hnearest
    rcases hgap h with hleft | hright <;> linarith
  · rw [abs_of_nonneg (sub_nonneg.mpr hc)] at hnearest
    obtain ⟨ha, hb⟩ := abs_le.mp hnearest
    rcases hgap h with hleft | hright <;> linarith

/-- For a precision-indexed rounding rule, a strict asymmetric half-ULP test preserves
membership, the original word, and the word of the representable center. -/
theorem float_cell_invariance {Word : Type*} (Q : ℕ → ℝ → Word) (p : ℕ)
    {word : Word} {x x' y uLo uHi : ℝ} (hLo : 0 < uLo) (hHi : 0 < uHi)
    (hQ : ∀ t ∈ Set.Ioo (y - uLo / 2) (y + uHi / 2), Q p t = word)
    (hx : x ∈ Set.Ioo (y - uLo / 2) (y + uHi / 2))
    (h : |x' - x| < cellMargin x (y - uLo / 2) (y + uHi / 2)) :
    x' ∈ Set.Ioo (y - uLo / 2) (y + uHi / 2) ∧ Q p x' = Q p x ∧ Q p x = Q p y := by
  have hx' := mem_of_lt_margin h
  have same u v (hul : y - uLo / 2 < u) (huu : u < y + uHi / 2)
      (hvl : y - uLo / 2 < v) (hvu : v < y + uHi / 2) :=
    (hQ u ⟨hul, huu⟩).trans (hQ v ⟨hvl, hvu⟩).symm
  exact ⟨hx', const_on_cell_of_lt_margin same hx.1 hx.2 h,
    same x y hx.1 hx.2 (by linarith) (by linarith)⟩

variable {D : ℕ}

/-- Real gated output vector for the given token set. -/
def gatedAttn (A : Finset ι) (w : ι → ℝ) (v : Fin D → ι → ℝ) (g : Fin D → ℝ)
    (d : Fin D) : ℝ := sigmoid (g d) * attnMean A w (v d)

/-- Per-coordinate error radius after gate contraction and joint mass estimation. -/
def gatedOmissionRadius (R : Finset ι) (w : ι → ℝ) (g M : Fin D → ℝ) (W : ℝ)
    (d : Fin D) : ℝ := sigmoid (g d) * (W / ((∑ i ∈ R, w i) + W)) * M d

/-- Evidence for one simultaneous omission shared by every output coordinate. -/
structure OmissionCertificate (R U : Finset ι) (w : ι → ℝ) (v : Fin D → ι → ℝ)
    (M : Fin D → ℝ) (W : ℝ) : Prop where
  /-- Assemble the disjointness, mass, and coordinate bounds. -/
  mk ::
  /-- Retained and omitted tokens are disjoint. -/
  disjoint : Disjoint R U
  /-- Retained mass is positive. -/
  retained_pos : 0 < ∑ i ∈ R, w i
  /-- Omitted weights are nonnegative. -/
  omitted_nonneg : ∀ i ∈ U, 0 ≤ w i
  /-- The proposed mass bound covers the entire omitted union. -/
  mass_le : (∑ i ∈ U, w i) ≤ W
  /-- Each coordinate radius is nonnegative, also for an empty omitted set. -/
  radius_nonneg : ∀ d, 0 ≤ M d
  /-- All omitted values lie within the radius around the retained mean. -/
  centered_le : ∀ d i, i ∈ U → |v d i - attnMean R w (v d)| ≤ M d

variable {R U : Finset ι} {w : ι → ℝ} {v : Fin D → ι → ℝ} {g M : Fin D → ℝ} {W : ℝ}

/-- The simultaneous omission certificate bounds every gated coordinate. -/
theorem gated_multiTile_error_le [DecidableEq ι] (h : OmissionCertificate R U w v M W)
    (g : Fin D → ℝ) (d : Fin D) :
    |gatedAttn (R ∪ U) w v g d - gatedAttn R w v g d| ≤ gatedOmissionRadius R w g M W d := by
  unfold gatedAttn gatedOmissionRadius
  rw [gated_fixed_contraction, mul_assoc]
  exact mul_le_mul_of_nonneg_left (multiTile_omission_weight_upper h.disjoint h.retained_pos
    h.omitted_nonneg (h.centered_le d) (h.radius_nonneg d) h.mass_le) (sigmoid_pos _).le

/-- Skipping the entire omitted union preserves the vector of rounded words at precision
`p`, including BF16 and FP16, when all retained coordinates pass their own cell tests. -/
theorem gated_float_vector_skip_exact [DecidableEq ι] {Word : Type*} (Q : ℕ → ℝ → Word)
    (p : ℕ) (h : OmissionCertificate R U w v M W) (y uLo uHi : Fin D → ℝ)
    (hLo : ∀ d, 0 < uLo d) (hHi : ∀ d, 0 < uHi d)
    (hQ : ∀ d t, t ∈ Set.Ioo (y d - uLo d / 2) (y d + uHi d / 2) → Q p t = Q p (y d))
    (hcell : ∀ d, gatedOmissionRadius R w g M W d <
      cellMargin (gatedAttn R w v g d) (y d - uLo d / 2) (y d + uHi d / 2)) :
    Q p ∘ gatedAttn (R ∪ U) w v g = Q p ∘ gatedAttn R w v g := by
  funext d
  have hd := (gated_multiTile_error_le h g d).trans_lt (hcell d)
  exact (float_cell_invariance Q p (hLo d) (hHi d) (hQ d)
    (mem_of_pos_margin ((abs_nonneg _).trans_lt hd)) hd).2.1

/-- Maximum absolute coordinate of a positive-dimensional vector. -/
def amax (hD : 0 < D) (x : Fin D → ℝ) : ℝ :=
  univ.sup' ⟨⟨0, hD⟩, mem_univ _⟩ (fun d => |x d|)

/-- The maximum absolute coordinate changes by at most the uniform coordinate error. -/
theorem abs_amax_sub_le (hD : 0 < D) {x x' : Fin D → ℝ} {δ : ℝ}
    (h : ∀ d, |x' d - x d| ≤ δ) : |amax hD x' - amax hD x| ≤ δ := by
  have aux (a b : Fin D → ℝ) (hab : ∀ d, |a d - b d| ≤ δ) : amax hD a ≤ amax hD b + δ := by
    apply sup'_le
    intro d _
    have hb : |b d| ≤ amax hD b := le_sup' (fun j => |b j|) (mem_univ d)
    linarith [(abs_sub_abs_le_abs_sub (a d) (b d)).trans (hab d)]
  apply abs_le.mpr
  have hrev := aux x x' (fun d => (abs_sub_comm (x d) (x' d)).le.trans (h d))
  exact ⟨by linarith, by linarith [aux x' x h]⟩

private theorem normalized_error {s a b δ : ℝ} (hs : 0 < s) (h : |a - b| ≤ δ) :
    |a / s - b / s| ≤ δ / s := by
  rw [← sub_div, abs_div, abs_of_pos hs]
  exact div_le_div_of_nonneg_right h hs.le

/-- Rounding the new maximum divided by 127 returns the same FP32 scale word.
The codomain can be the raw word, or its real value. -/
theorem singleQ8_scale_word_exact {Word : Type*} (hD : 0 < D) {Q : ℝ → Word}
    {x x' : Fin D → ℝ} {δ lo hi : ℝ} (h : ∀ d, |x' d - x d| ≤ δ)
    (hQ : ∀ u v, lo < u → u < hi → lo < v → v < hi → Q u = Q v)
    (hcell : δ / 127 < cellMargin (amax hD x / 127) lo hi) :
    Q (amax hD x' / 127) = Q (amax hD x / 127) := by
  have hd := (normalized_error (s := 127) (by norm_num) (abs_amax_sub_le hD h)).trans_lt hcell
  have hx := mem_of_pos_margin ((abs_nonneg _).trans_lt hd)
  exact const_on_cell_of_lt_margin hQ hx.1 hx.2 hd

/-- Round to the nearest integer, choosing the even neighbor at a half-integer. -/
def roundInt (t : ℝ) : ℤ :=
  let n := ⌊t⌋
  if t < (n : ℝ) + 1 / 2 ∨ (t = (n : ℝ) + 1 / 2 ∧ Even n) then n else n + 1

private theorem roundInt_error (t : ℝ) : |t - (roundInt t : ℝ)| ≤ 1 / 2 := by
  have hl := Int.floor_le t
  have hu := Int.lt_floor_add_one t
  dsimp only [roundInt]
  split_ifs with h
  · rcases h with h | ⟨h, _⟩ <;> exact abs_le.mpr ⟨by linarith, by linarith⟩
  · push_cast
    have hn : ¬ t < (⌊t⌋ : ℝ) + 1 / 2 := fun h' => h (Or.inl h')
    exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- Strictly inside the nearest-integer cell the rounded result is its center. -/
theorem roundInt_eq_of_mem {k : ℤ} {t : ℝ}
    (hl : (k : ℝ) - 1 / 2 < t) (hu : t < (k : ℝ) + 1 / 2) : roundInt t = k := by
  obtain ⟨ha, hb⟩ := abs_le.mp (roundInt_error t)
  have hlo : k - 1 < roundInt t := by exact_mod_cast (by linarith : (k : ℝ) - 1 < (roundInt t : ℝ))
  have hhi : roundInt t < k + 1 := by exact_mod_cast (by linarith : (roundInt t : ℝ) < (k : ℝ) + 1)
  omega

/-- Signed SingleQ8 code using the shared decoded scale and the symmetric int8 clamp. -/
def q8Code (s v : ℝ) : ℤ := max (-127) (min 127 (roundInt (v / s)))

/-- Above the normalized positive saturation threshold the emitted code is 127. -/
theorem q8Code_pos_sat {s v : ℝ} (h : 126 + 1 / 2 < v / s) : q8Code s v = 127 := by
  have he := (abs_le.mp (roundInt_error (v / s))).2
  have hk : (126 : ℤ) < roundInt (v / s) := by
    exact_mod_cast (by linarith : (126 : ℝ) < (roundInt (v / s) : ℝ))
  unfold q8Code
  omega

/-- Below the normalized negative saturation threshold the emitted code is −127. -/
theorem q8Code_neg_sat {s v : ℝ} (h : v / s < -(126 + 1 / 2)) : q8Code s v = -127 := by
  have he := (abs_le.mp (roundInt_error (v / s))).1
  have hk : roundInt (v / s) < (-126 : ℤ) := by
    exact_mod_cast (by linarith : (roundInt (v / s) : ℝ) < -126)
  unfold q8Code
  omega

/-- A normalized coordinate enclosure fits in one open integer cell or one clamped tail. -/
def Q8CodeCell (s v δ : ℝ) : Prop :=
  (∃ k : ℤ, (k : ℝ) - 1 / 2 < v / s ∧ v / s < (k : ℝ) + 1 / 2 ∧
    δ / s < cellMargin (v / s) ((k : ℝ) - 1 / 2) ((k : ℝ) + 1 / 2)) ∨
  126 + 1 / 2 < v / s - δ / s ∨ v / s + δ / s < -(126 + 1 / 2)

/-- Once the positive scale is fixed, an interior or saturation certificate preserves
the coordinate code for every displacement covered by its own radius. -/
theorem singleQ8_code_exact_of_same_scale {s v v' δ : ℝ} (hs : 0 < s)
    (h : |v' - v| ≤ δ) (hc : Q8CodeCell s v δ) : q8Code s v' = q8Code s v := by
  have hd := normalized_error hs h
  have hδ := (abs_nonneg _).trans hd
  obtain ⟨ha, hb⟩ := abs_le.mp hd
  rcases hc with ⟨k, hl, hu, hm⟩ | hp | hn
  · have hx' := mem_of_lt_margin (hd.trans_lt hm)
    simp only [q8Code, roundInt_eq_of_mem hx'.1 hx'.2, roundInt_eq_of_mem hl hu]
  · rw [q8Code_pos_sat (s := s) (v := v') (by linarith), q8Code_pos_sat (by linarith)]
  · rw [q8Code_neg_sat (s := s) (v := v') (by linarith), q8Code_neg_sat (by linarith)]

/-- The complete SingleQ8 payload consists of the rounded scale word and all signed
codes encoded in eight-bit two's complement. -/
def singleQ8Payload (hD : 0 < D) (Q : ℝ → BitVec 32) (decode : BitVec 32 → ℝ)
    (x : Fin D → ℝ) : BitVec 32 × (Fin D → BitVec 8) :=
  let word := Q (amax hD x / 127)
  (word, fun d => BitVec.ofInt 8 (q8Code (decode word) (x d)))

/-- Removing all certified tiles preserves the complete SingleQ8 payload. Both paths
compute their own scale word before producing their codes. -/
theorem singleQ8_full_payload_skip_exact [DecidableEq ι] (hD : 0 < D)
    (Q : ℝ → BitVec 32) (decode : BitVec 32 → ℝ) (h : OmissionCertificate R U w v M W)
    {δ lo hi : ℝ} (hδ : ∀ d, gatedOmissionRadius R w g M W d ≤ δ)
    (hQ : ∀ a b, lo < a → a < hi → lo < b → b < hi → Q a = Q b)
    (hscale : δ / 127 < cellMargin (amax hD (gatedAttn R w v g) / 127) lo hi)
    (hs : 0 < decode (Q (amax hD (gatedAttn R w v g) / 127)))
    (hc : ∀ d, Q8CodeCell (decode (Q (amax hD (gatedAttn R w v g) / 127)))
      (gatedAttn R w v g d) (gatedOmissionRadius R w g M W d)) :
    singleQ8Payload hD Q decode (gatedAttn (R ∪ U) w v g) =
      singleQ8Payload hD Q decode (gatedAttn R w v g) := by
  have he := gated_multiTile_error_le h g
  have hword := singleQ8_scale_word_exact hD (fun d => (he d).trans (hδ d)) hQ hscale
  dsimp only [singleQ8Payload]
  rw [hword, Prod.mk.injEq]
  refine ⟨rfl, ?_⟩
  funext d
  exact congrArg (BitVec.ofInt 8) (singleQ8_code_exact_of_same_scale hs (he d) (hc d))

/-- Half the uniform ULP within a normal binade of exponent `e` and precision `p`,
counting the leading significand bit. -/
def binadeHalfUlp (e : ℤ) (p : ℕ) : ℝ := (2 : ℝ) ^ (e - (p : ℤ))

/-- The center of a symmetric binade cell has the full half-ULP margin. -/
theorem centered_binade_margin (y : ℝ) (e : ℤ) (p : ℕ) :
    cellMargin y (y - binadeHalfUlp e p) (y + binadeHalfUlp e p) = binadeHalfUlp e p := by
  simp [cellMargin]

/-- Within a binade the BF16 half-ULP is 65536 times the FP32 half-ULP. -/
theorem bf16_halfUlp_ratio_f32 (e : ℤ) : binadeHalfUlp e 8 = 65536 * binadeHalfUlp e 24 := by
  unfold binadeHalfUlp
  rw [show e - (8 : ℕ) = 16 + (e - (24 : ℕ)) by omega, zpow_add₀ two_ne_zero]
  norm_num

/-- Within a binade the FP16 half-ULP is 8192 times the FP32 half-ULP. -/
theorem fp16_halfUlp_ratio_f32 (e : ℤ) : binadeHalfUlp e 11 = 8192 * binadeHalfUlp e 24 := by
  unfold binadeHalfUlp
  rw [show e - (11 : ℕ) = 13 + (e - (24 : ℕ)) by omega, zpow_add₀ two_ne_zero]
  norm_num

/-- Within a binade the BF16 half-ULP is eight times the FP16 half-ULP. -/
theorem bf16_halfUlp_ratio_fp16 (e : ℤ) : binadeHalfUlp e 8 = 8 * binadeHalfUlp e 11 := by
  unfold binadeHalfUlp
  rw [show e - (8 : ℕ) = 3 + (e - (11 : ℕ)) by omega, zpow_add₀ two_ne_zero]
  norm_num

/-- At a common center with symmetric cells, the sets of certified nonnegative radii
increase strictly from FP32 to FP16 to BF16. -/
theorem quantized_cert_dominates_f32 (e : ℤ) :
    Set.Ico 0 (binadeHalfUlp e 24) ⊂ Set.Ico 0 (binadeHalfUlp e 11) ∧
    Set.Ico 0 (binadeHalfUlp e 11) ⊂ Set.Ico 0 (binadeHalfUlp e 8) := by
  have hp (p : ℕ) : 0 < binadeHalfUlp e p := by unfold binadeHalfUlp; positivity
  have strict {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) : Set.Ico 0 a ⊂ Set.Ico 0 b := by
    apply (Set.ssubset_iff_of_subset (Set.Ico_subset_Ico le_rfl hab.le)).mpr
    exact ⟨a, ⟨ha, hab⟩, fun h => lt_irrefl a h.2⟩
  constructor
  · apply strict (hp 24).le
    rw [fp16_halfUlp_ratio_f32]
    linarith [hp 24]
  · apply strict (hp 11).le
    rw [bf16_halfUlp_ratio_fp16]
    linarith [hp 11]

/-- For every radius in a centered width gap, the coarser open-cell contract preserves
the output word while the FP32 margin test fails for that radius. -/
theorem float_word_exact_in_width_gap {Word : Type*} {Q : ℝ → Word} {e : ℤ} {p : ℕ}
    {y x' δ : ℝ} (hf : binadeHalfUlp e 24 < δ) (hc : δ < binadeHalfUlp e p)
    (h : |x' - y| ≤ δ)
    (hQ : ∀ t ∈ Set.Ioo (y - binadeHalfUlp e p) (y + binadeHalfUlp e p), Q t = Q y) :
    ¬ δ < cellMargin y (y - binadeHalfUlp e 24) (y + binadeHalfUlp e 24) ∧ Q x' = Q y := by
  refine ⟨by rw [centered_binade_margin]; exact hf.not_gt, hQ _ (mem_of_lt_margin (x := y) ?_)⟩
  rw [centered_binade_margin]
  exact h.trans_lt hc

/-- At actual ordered margins, inclusion of candidate skip sets is strict exactly when
at least one candidate's own joint error bound separates the tests. -/
theorem strict_skip_set_iff {τ : Type*} (candidates : Finset τ) (radius fine coarse : τ → ℝ)
    (hm : ∀ t ∈ candidates, fine t ≤ coarse t) :
    candidates.filter (fun t => radius t < fine t) ⊂ candidates.filter (fun t => radius t < coarse t)
      ↔ ∃ t ∈ candidates, fine t ≤ radius t ∧ radius t < coarse t := by
  have hsub : candidates.filter (fun t => radius t < fine t) ⊆
      candidates.filter (fun t => radius t < coarse t) := by
    intro t ht
    obtain ⟨ht, hf⟩ := mem_filter.mp ht
    exact mem_filter.mpr ⟨ht, hf.trans_le (hm t ht)⟩
  rw [Finset.ssubset_iff_of_subset hsub]
  constructor
  · rintro ⟨t, ht, hf⟩
    obtain ⟨ht, hc⟩ := mem_filter.mp ht
    exact ⟨t, ht, le_of_not_gt (fun h => hf (mem_filter.mpr ⟨ht, h⟩)), hc⟩
  · rintro ⟨t, ht, hf, hc⟩
    exact ⟨t, mem_filter.mpr ⟨ht, hc⟩, fun h => hf.not_gt (mem_filter.mp h).2⟩

/-- The FP32 cell centered at 257/256 straddles a BF16 midpoint. A nonzero displacement
passes the actual FP32 margin check and crosses the lower boundary of the BF16 cell. -/
theorem fp32_cell_crosses_bf16_boundary :
    let b : ℝ := 257 / 256
    let x := b + 2 ^ (-28 : ℤ)
    let x' := b - 2 ^ (-28 : ℤ)
    let f := binadeHalfUlp 0 24
    let hi := b + 2 ^ (-7 : ℤ)
    b < x ∧ x < hi ∧ |x' - x| < cellMargin x (b - f) (b + f) ∧
      cellMargin x b hi < |x' - x| ∧ x' < b := by
  norm_num [binadeHalfUlp, cellMargin, abs_of_neg, min_def]

/-- A joint certificate can skip a whole tile even when restoring it moves an output
by more than the FP32 half-ULP. The two equally weighted singleton tiles have gate one
half, retained output (127, 5/4), and a nonzero change in the second coordinate. -/
theorem singleQ8_strict_skip_witness (Q : ℝ → BitVec 32) (decode : BitVec 32 → ℝ)
    (hs : decode (Q 1) = 1)
    (hQ : ∀ t ∈ Set.Ioo (1 - 2 ^ (-25 : ℤ)) (1 + 2 ^ (-24 : ℤ)), Q t = Q 1) :
    ∃ v : Fin 2 → ℕ → ℝ,
      let x := gatedAttn {0} (fun _ => 1) v (fun _ => 0)
      let x' := gatedAttn ({0} ∪ {1}) (fun _ => 1) v (fun _ => 0)
      x 1 = 5 / 4 ∧ binadeHalfUlp 0 24 < |x' 1 - x 1| ∧
        singleQ8Payload (by decide) Q decode x' = singleQ8Payload (by decide) Q decode x := by
  let R : Finset ℕ := {0}
  let U : Finset ℕ := {1}
  let w (_ : ℕ) : ℝ := 1
  let g (_ : Fin 2) : ℝ := 0
  let M (_ : Fin 2) : ℝ := 1 / 262144
  let v (d : Fin 2) (i : ℕ) : ℝ :=
    if d = 0 then 254 else if i = 0 then 5 / 2 else 5 / 2 + 1 / 262144
  have hcert : OmissionCertificate R U w v M 1 := by
    refine ⟨by simp [R, U], by norm_num [R, w], by simp [w], by simp [U, w], ?_, ?_⟩
    · intro d
      norm_num [M]
    · intro d i hi
      obtain rfl : i = 1 := by simpa [U] using hi
      by_cases hd : d = 0 <;> norm_num [attnMean, R, w, M, v, hd]
  have hr (d : Fin 2) : gatedAttn R w v g d = if d = 0 then 127 else 5 / 4 := by
    by_cases hd : d = 0 <;> norm_num [gatedAttn, sigmoid, attnMean, R, w, g, v, hd]
  have hrad (d : Fin 2) : gatedOmissionRadius R w g M 1 d = 1 / 1048576 := by
    norm_num [gatedOmissionRadius, sigmoid, R, w, g, M]
  have hmax : amax (by decide) (gatedAttn R w v g) = 127 := by
    apply le_antisymm
    · apply sup'_le
      intro d _
      rw [hr]
      split <;> norm_num
    · calc
        (127 : ℝ) = |gatedAttn R w v g 0| := by rw [hr]; norm_num
        _ ≤ amax (by decide) (gatedAttn R w v g) :=
          le_sup' (fun d => |gatedAttn R w v g d|) (mem_univ (0 : Fin 2))
  refine ⟨v, ?_, ?_, ?_⟩
  · norm_num [gatedAttn, sigmoid, attnMean, v]
  · norm_num [gatedAttn, sigmoid, attnMean, v, binadeHalfUlp, sum_insert]
  · apply singleQ8_full_payload_skip_exact (by decide) Q decode hcert (δ := 1 / 1048576)
        (lo := 1 - 2 ^ (-25 : ℤ)) (hi := 1 + 2 ^ (-24 : ℤ)) (g := g)
    · exact fun d => (hrad d).le
    · exact fun a b hal hau hbl hbu => (hQ a ⟨hal, hau⟩).trans (hQ b ⟨hbl, hbu⟩).symm
    · norm_num [hmax, cellMargin, min_def]
    · norm_num [hmax, hs]
    · intro d
      rw [hmax, div_self (by norm_num), hs, hr, hrad]
      by_cases hd : d = 0
      · simp only [hd, ↓reduceIte]
        exact Or.inr (Or.inl (by norm_num))
      · simp only [hd, ↓reduceIte]
        exact Or.inl ⟨1, by norm_num, by norm_num, by norm_num [cellMargin]⟩

/-- A displacement inside one FP32 cell can cross an int8 rounding boundary at fixed
positive scale, even when the scale is exactly one. -/
theorem fp32_cell_crosses_q8_boundary :
    let y : ℝ := 3 / 2
    let x := y - 2 ^ (-28 : ℤ)
    let x' := y + 2 ^ (-28 : ℤ)
    let f := binadeHalfUlp 0 24
    |x' - x| < cellMargin x (y - f) (y + f) ∧ q8Code 1 x = 1 ∧ q8Code 1 x' = 2 := by
  dsimp only
  constructor
  · norm_num [cellMargin, binadeHalfUlp, min_def]
  · unfold q8Code
    rw [roundInt_eq_of_mem (k := 1) (t := ((3 : ℝ) / 2 - 2 ^ (-28 : ℤ)) / 1)
          (by norm_num) (by norm_num),
      roundInt_eq_of_mem (k := 2) (t := ((3 : ℝ) / 2 + 2 ^ (-28 : ℤ)) / 1)
          (by norm_num) (by norm_num)]
    norm_num

/-- Omitting disjoint whole tiles saves one tile visit per omitted tile and all of their
value loads and probability-times-value FMAs in an additive work model. -/
theorem skipped_tile_work {τ : Type*} [DecidableEq τ] (kept omitted : Finset τ)
    (hd : Disjoint kept omitted) (loads fmas : τ → ℕ) :
    (kept ∪ omitted).card - kept.card = omitted.card ∧
    (∑ t ∈ kept ∪ omitted, loads t) - (∑ t ∈ kept, loads t) = (∑ t ∈ omitted, loads t) ∧
    (∑ t ∈ kept ∪ omitted, fmas t) - (∑ t ∈ kept, fmas t) = (∑ t ∈ omitted, fmas t) := by
  simp [card_union_of_disjoint hd, sum_union hd]

end

end MLResearch.QSAExactQuantizedRoundingSkip
