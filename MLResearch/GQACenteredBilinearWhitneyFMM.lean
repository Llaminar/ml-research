/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GQAAnisotropicCoveringAndSketch
import MLResearch.GQAAdjacentFieldTransfers

/-!
# Gibbs-centered bilinear compression on causal Whitney tiles

A query anchor assigns each key a Gibbs weight. Centering the keys and values with those
weights cancels the linear term in the exponential secant and the constant term in the
centered value sum. The resulting mass and numerator bounds certify pooled output
coordinates, including at radius zero.

The work estimates count the sides of dyadic sibling rectangles and bound the reciprocal
distance weight of a general rectangle. Fixed-anchor prefix moments and shared sibling
readouts express the reductions that can be reused across positions and heads.
-/

namespace MLResearch.GQACenteredBilinearWhitneyFMM

open Finset GQACertifiedSecantMultipole GQAAnisotropicCoveringAndSketch
open scoped Matrix

variable {ι κ : Type*} {d r n : ℕ}

/-! ## Factorization and weighted cancellation -/

/-- The query displacement, key tilt and bilinear residual reconstruct the original logit. -/
theorem centered_dot (u k a b : V d) :
    dotProduct u k = dotProduct (u - a) b + dotProduct a k + dotProduct (u - a) (k - b) := by
  simp only [dotProduct_sub, sub_dotProduct]
  abel

/-- The exact kernel entry factors into a row weight, a key weight and a residual exponential. -/
theorem exp_factor (u k a b : V d) :
    Real.exp (dotProduct u k) = Real.exp (dotProduct (u - a) b) * Real.exp (dotProduct a k) *
      Real.exp (dotProduct (u - a) (k - b)) := by
  rw [centered_dot u k a b, Real.exp_add, Real.exp_add]

/-- A nonempty key block has strictly positive Gibbs mass. -/
theorem weight_pos (J : Finset ι) (hJ : J.Nonempty) (t : ι → ℝ) :
    0 < ∑ j ∈ J, Real.exp (t j) :=
  sum_pos (fun j _ => Real.exp_pos (t j)) hJ

/-- Subtraction of the weighted centroid cancels the first moment of a coordinate. -/
theorem centroid (J : Finset ι) (w t : ι → ℝ) (hw : (∑ j ∈ J, w j) ≠ 0) :
    ∑ j ∈ J, w j * (t j - (∑ k ∈ J, w k * t k) / ∑ k ∈ J, w k) = 0 := by
  simp only [mul_sub, sum_sub_distrib, ← sum_mul]
  rw [mul_div_cancel₀ _ hw, sub_self]

/-- Coordinatewise weighted cancellation gives zero weighted residual in every direction. -/
theorem dot_zero (J : Finset ι) (w : ι → ℝ) (z : ι → V d) (x : V d)
    (hz : ∀ i, ∑ j ∈ J, w j * z j i = 0) :
    ∑ j ∈ J, w j * dotProduct x (z j) = 0 := by
  calc
    _ = ∑ j ∈ J, ∑ i, x i * (w j * z j i) := by
      simp only [dotProduct, mul_sum, mul_left_comm]
    _ = ∑ i, x i * (∑ j ∈ J, w j * z j i) := by rw [sum_comm]; simp only [mul_sum]
    _ = 0 := by simp [hz]

/-! ## Mass, value and work estimates -/

/-- The exponential tangent bounds a block's mass below by the total centered weight. -/
theorem lower (J : Finset ι) (w x : ι → ℝ) (hw : ∀ j ∈ J, 0 ≤ w j)
    (hx : ∑ j ∈ J, w j * x j = 0) :
    ∑ j ∈ J, w j ≤ ∑ j ∈ J, w j * Real.exp (x j) := by
  calc
    _ = ∑ j ∈ J, w j * (x j + 1) := by simp [mul_add, sum_add_distrib, hx]
    _ ≤ _ := sum_le_sum fun j hj => mul_le_mul_of_nonneg_left (Real.add_one_le_exp _) (hw j hj)

/-- Weighted cancellation removes the slope of the exponential secant on the residual interval. -/
theorem upper (J : Finset ι) (w x : ι → ℝ) {g : ℝ} (hg : 0 ≤ g)
    (hw : ∀ j ∈ J, 0 ≤ w j) (hx : ∑ j ∈ J, w j * x j = 0)
    (hrad : ∀ j ∈ J, |x j| ≤ g) :
    ∑ j ∈ J, w j * Real.exp (x j) ≤ (∑ j ∈ J, w j) * coshR g := by
  rcases hg.eq_or_lt with rfl | hpos
  · have hz (j) (hj : j ∈ J) := abs_nonpos_iff.mp (hrad j hj)
    calc
      _ = ∑ j ∈ J, w j := sum_congr rfl fun j hj => by rw [hz j hj, Real.exp_zero, mul_one]
      _ ≤ _ := by simp [coshR]
  · calc
      _ ≤ ∑ j ∈ J, w j * (coshR g + (x j / g) * sinhR g) := by
        refine sum_le_sum fun j hj => mul_le_mul_of_nonneg_left ?_ (hw j hj)
        exact exp_secant_le hpos (abs_le.mp (hrad j hj)).1 (abs_le.mp (hrad j hj)).2
      _ = ∑ j ∈ J, (w j * coshR g + (w j * x j) * (sinhR g / g)) :=
        sum_congr rfl fun _ _ => by ring
      _ = _ := by rw [sum_add_distrib, ← sum_mul, ← sum_mul, hx, zero_mul, add_zero]

/-- The midpoint mass has absolute error at most half the width of the certified interval. -/
theorem midpoint {l Z g : ℝ} (hlo : l ≤ Z) (hhi : Z ≤ l * coshR g) :
    |Z - l * (1 + coshR g) / 2| ≤ l * (coshR g - 1) / 2 :=
  abs_le.mpr ⟨by linarith, by linarith⟩

/-- Centering one value coordinate gives a numerator error of at most total weight times
its deviation radius times the hyperbolic sine of the logit radius. -/
theorem value_bound (J : Finset ι) (w x v : ι → ℝ) {c D g : ℝ} (hg : 0 ≤ g)
    (hw : ∀ j ∈ J, 0 ≤ w j) (hc : ∑ j ∈ J, w j * (v j - c) = 0)
    (hx : ∀ j ∈ J, |x j| ≤ g) (hv : ∀ j ∈ J, |v j - c| ≤ D) :
    |∑ j ∈ J, w j * Real.exp (x j) * (v j - c)| ≤ (∑ j ∈ J, w j) * D * sinhR g := by
  have hs : 0 ≤ sinhR g := by
    unfold sinhR
    exact div_nonneg (sub_nonneg.mpr (Real.exp_le_exp.mpr (by linarith))) (by norm_num)
  have he (j) (hj : j ∈ J) : |Real.exp (x j) - coshR g| ≤ sinhR g := by
    obtain ⟨hl, hu⟩ := abs_le.mp (hx j hj)
    unfold coshR sinhR
    exact abs_le.mpr ⟨by linarith [Real.exp_le_exp.mpr hl], by linarith [Real.exp_le_exp.mpr hu]⟩
  calc
    _ = |∑ j ∈ J, w j * (Real.exp (x j) - coshR g) * (v j - c)| := by
      congr 1
      calc
        _ = (∑ j ∈ J, w j * Real.exp (x j) * (v j - c)) -
            (∑ j ∈ J, w j * (v j - c)) * coshR g := by rw [hc, zero_mul, sub_zero]
        _ = _ := by rw [sum_mul, ← sum_sub_distrib]; exact sum_congr rfl fun _ _ => by ring
    _ ≤ ∑ j ∈ J, w j * sinhR g * D := by
      refine (abs_sum_le_sum_abs ..).trans (sum_le_sum fun j hj => ?_)
      rw [abs_mul, abs_mul, abs_of_nonneg (hw j hj)]
      exact mul_le_mul (mul_le_mul_of_nonneg_left (he j hj) (hw j hj)) (hv j hj)
        (abs_nonneg _) (mul_nonneg (hw j hj) hs)
    _ = _ := by rw [← sum_mul, ← sum_mul]; ring

/-- A sixteenfold increase in positive radius increases the relative secant width
by a factor strictly greater than 256. -/
theorem gain16 {g : ℝ} (hg : 0 < g) : 256 * (coshR g - 1) < coshR (16 * g) - 1 := by
  have h := fourfold_secant_gain (show 0 < 4 * g by positivity)
  rw [show 4 * (4 * g) = 16 * g by ring] at h
  linarith [fourfold_secant_gain hg]

/-- With keys of opposite sign, arithmetic centering can overestimate the true mass of two. -/
theorem arithmetic_fails : 2 < Real.exp (Real.log 2) + Real.exp (-Real.log 2) := by
  rw [Real.exp_neg, Real.exp_log (by norm_num)]
  norm_num

/-- Twice the sum of the dyadic tile side lengths is the sequence length times its depth. -/
theorem side_work (L : ℕ) :
    2 * (∑ s ∈ range L, 2 ^ (L - 1 - s) * 2 ^ s) = 2 ^ L * L := by
  rw [mul_sum]
  calc
    _ = ∑ _s ∈ range L, 2 ^ L := by
      refine sum_congr rfl fun s hs => ?_
      have hs' := mem_range.mp hs
      rw [← pow_add, ← pow_succ', show L - 1 - s + s + 1 = L by omega]
    _ = _ := by simp [Nat.mul_comm]

/-- The row factor multiplies both endpoints of the Gibbs mass interval. -/
theorem scaled_mass (J : Finset ι) (w x : ι → ℝ) {α g : ℝ} (hα : 0 ≤ α) (hg : 0 ≤ g)
    (hw : ∀ j ∈ J, 0 ≤ w j) (hx : ∑ j ∈ J, w j * x j = 0)
    (hrad : ∀ j ∈ J, |x j| ≤ g) :
    α * (∑ j ∈ J, w j) ≤ ∑ j ∈ J, α * (w j * Real.exp (x j)) ∧
    ∑ j ∈ J, α * (w j * Real.exp (x j)) ≤ α * (∑ j ∈ J, w j) * coshR g := by
  rw [← mul_sum, mul_assoc]
  exact ⟨mul_le_mul_of_nonneg_left (lower J w x hw hx) hα,
    mul_le_mul_of_nonneg_left (upper J w x hg hw hx hrad) hα⟩

/-- The minimum of the ambient ball, ambient box and projected split bounds encloses
each centered key logit. -/
theorem guarded (Q : M r d) (hQ : Q * Q.transpose = 1) (x z B : V d) (Bp : V r)
    {R Rp Re : ℝ} (hR : len z ≤ R) (hB : ∀ i, |z i| ≤ B i)
    (hp : len (Q *ᵥ z) ≤ Rp) (he : len (remV Q z) ≤ Re) (hb : ∀ i, |(Q *ᵥ z) i| ≤ Bp i) :
    |dotProduct x z| ≤ min (len x * R) (min (box x B) (raw Q x Rp Re Bp)) :=
  le_min ((dot_cs x z).trans (mul_le_mul_of_nonneg_left hR (Real.sqrt_nonneg _)))
    (le_min (dot_box x z B hB) (split_encloses Q hQ x z Bp hp he hb))

/-- When every residual vanishes, the true mass and numerator use the same exact row factor. -/
theorem tile_exact (J : Finset ι) (u a b : V d) (k : ι → V d) (v : ι → ℝ)
    (hz : ∀ j ∈ J, dotProduct (u - a) (k j - b) = 0) :
    let α := Real.exp (dotProduct (u - a) b)
    let β j := Real.exp (dotProduct a (k j))
    (∑ j ∈ J, Real.exp (dotProduct u (k j))) = α * (∑ j ∈ J, β j) ∧
    (∑ j ∈ J, Real.exp (dotProduct u (k j)) * v j) = α * (∑ j ∈ J, β j * v j) := by
  intro α β
  have h (j) (hj : j ∈ J) : Real.exp (dotProduct u (k j)) = α * β j := by
    rw [exp_factor u (k j) a b, hz j hj, Real.exp_zero, mul_one]
  constructor
  · rw [mul_sum]
    exact sum_congr rfl h
  · rw [mul_sum]
    exact sum_congr rfl fun j hj => by rw [h j hj, mul_assoc]

/-- Summing local residual budgets against lower masses certifies the pooled output error
after division by the positive true mass. -/
theorem pooled_gate (F : Finset ι) (res lo : ι → ℝ) {Z ε : ℝ} (hZ : 0 < Z)
    (hε : 0 ≤ ε) (hm : ∑ b ∈ F, lo b ≤ Z) (hr : ∀ b ∈ F, |res b| ≤ lo b * ε) :
    |(∑ b ∈ F, res b) / Z| ≤ ε := by
  rw [abs_div, abs_of_pos hZ, div_le_iff₀ hZ, mul_comm ε]
  calc
    _ ≤ ∑ b ∈ F, |res b| := abs_sum_le_sum_abs ..
    _ ≤ ∑ b ∈ F, lo b * ε := sum_le_sum hr
    _ ≤ _ := by rw [← sum_mul]; exact mul_le_mul_of_nonneg_right hm hε

/-- A block contributes its centered numerator error plus its mass error times the
distance from its value centroid to the pooled estimate. -/
theorem local_residual {A Z z c y D S e : ℝ} (hA : |A - c * Z| ≤ D)
    (hc : |c - y| ≤ S) (hZ : |Z - z| ≤ e) :
    |(A - c * z) - y * (Z - z)| ≤ D + S * e := by
  rw [show (A - c * z) - y * (Z - z) = (A - c * Z) + (c - y) * (Z - z) by ring]
  refine (abs_add_le ..).trans (add_le_add hA ?_)
  rw [abs_mul]
  exact mul_le_mul hc hZ (abs_nonneg _) ((abs_nonneg _).trans hc)

/-! ## Arithmetic centering and obstructions -/

/-- Two arithmetically centered logit terms yield a cacheable secant bound at the
sum of their radii. -/
theorem plain_zero_pass (J : Finset ι) (x t : ι → ℝ) {g η α : ℝ}
    (hg : 0 ≤ g) (hη : 0 ≤ η) (hα : 0 < α)
    (hx : ∑ j ∈ J, x j = 0) (ht : ∑ j ∈ J, t j = 0)
    (hxr : ∀ j ∈ J, |x j| ≤ g) (htr : ∀ j ∈ J, |t j| ≤ η) :
    J.card * α ≤ ∑ j ∈ J, α * Real.exp (x j + t j) ∧
    ∑ j ∈ J, α * Real.exp (x j + t j) ≤ J.card * α * coshR (g + η) := by
  apply monopole_mass_sandwich J (fun j => x j + t j) hα (add_nonneg hg hη)
  · rw [sum_add_distrib, hx, ht, add_zero]
  · exact fun j hj => (abs_add_le ..).trans (add_le_add (hxr j hj) (htr j hj))

/-- If the largest weight is at most an exponential factor above the smallest, the
tilted mean of an arithmetically centered residual has magnitude at most `g * tanh η`. -/
theorem weighted_drift (J : Finset ι) (hJ : J.Nonempty) (w x : ι → ℝ) {m η g : ℝ}
    (hm : 0 < m) (hw : ∀ j ∈ J, m ≤ w j ∧ w j ≤ m * Real.exp (2 * η))
    (hx : ∑ j ∈ J, x j = 0) (hr : ∀ j ∈ J, |x j| ≤ g) :
    |(∑ j ∈ J, w j * x j) / (∑ j ∈ J, w j)| ≤ g * Real.tanh η := by
  let c := m * (1 + Real.tanh η)
  have balance : Real.exp (2 * η) * (1 - Real.tanh η) = 1 + Real.tanh η := by
    rw [Real.tanh_eq, Real.exp_neg, two_mul, Real.exp_add]
    field_simp
    ring
  have hc (j) (hj : j ∈ J) : |w j - c| ≤ w j * Real.tanh η := by
    obtain ⟨hl, hu⟩ := hw j hj
    have h₁ := mul_le_mul_of_nonneg_right hl (show 0 ≤ 1 + Real.tanh η by
      linarith [Real.neg_one_lt_tanh η])
    have h₂ := mul_le_mul_of_nonneg_right hu (sub_nonneg.mpr (Real.tanh_lt_one η).le)
    rw [mul_assoc, balance] at h₂
    dsimp [c]
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  have hW := sum_pos (fun j hj => hm.trans_le (hw j hj).1) hJ
  rw [abs_div, abs_of_pos hW, div_le_iff₀ hW]
  calc
    _ = |∑ j ∈ J, (w j - c) * x j| := by simp [sub_mul, sum_sub_distrib, ← mul_sum, hx]
    _ ≤ ∑ j ∈ J, (w j * Real.tanh η) * g := by
      refine (abs_sum_le_sum_abs ..).trans (sum_le_sum fun j hj => ?_)
      rw [abs_mul]
      exact mul_le_mul (hc j hj) (hr j hj) (abs_nonneg _) ((abs_nonneg _).trans (hc j hj))
    _ = _ := by rw [← sum_mul, ← sum_mul]; ring

/-- Two key lists with the same count, sum, extrema and radius have tilted masses
of nine halves and five at query `log 2`. -/
theorem plain_stats_insufficient :
    let k₁ : List ℝ := [-1, 0, 0, 1]
    let k₂ : List ℝ := [-1, -1, 1, 1]
    let weight := fun x : ℝ => Real.exp (Real.log 2 * x)
    k₁.length = k₂.length ∧ k₁.sum = k₂.sum ∧ k₁.min? = k₂.min? ∧ k₁.max? = k₂.max? ∧
      (k₁.map abs).max? = (k₂.map abs).max? ∧
      (k₁.map weight).sum = 9 / 2 ∧ (k₂.map weight).sum = 5 := by
  norm_num [List.sum_cons, List.min?_cons', List.max?_cons', Real.exp_neg, Real.exp_log]

/-- On the two alternating keys a stationary query of size `T` has arithmetic-centered
support `T`, while anchoring the query at itself makes every residual vanish. -/
theorem alternating_separation {T : ℝ} (hT : 0 ≤ T) (b k : ℝ) (hk : k = -1 ∨ k = 1) :
    |T * (k - 0)| = T ∧ (T - T) * (k - b) = 0 := by
  rcases hk with rfl | rfl <;> simp [abs_of_nonneg hT]

/-- Each member of an orthonormal family has squared Euclidean distance `1 - 1/n`
from the arithmetic mean of the family. -/
theorem orthogonal_mean_distance (u : Fin n → V d)
    (h : ∀ i j, dotProduct (u i) (u j) = if i = j then 1 else 0) (i : Fin n) :
    let a := (n : ℝ)⁻¹ • ∑ j, u j
    dotProduct (u i - a) (u i - a) = 1 - 1 / (n : ℝ) := by
  intro a
  have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt (Fin.pos i))
  have ha (j : Fin n) : dotProduct (u j) a = (n : ℝ)⁻¹ := by
    simp [a, dotProduct_smul, dotProduct_sum, h]
  have haa : dotProduct a a = (n : ℝ)⁻¹ := by
    change dotProduct ((n : ℝ)⁻¹ • ∑ j, u j) a = _
    rw [smul_dotProduct, sum_dotProduct]
    simp [ha, hn]
  rw [dotProduct_sub, sub_dotProduct, sub_dotProduct, dotProduct_comm a (u i), ha, haa, h]
  simp

/-- The mixed difference of query and key logits is independent of both anchors. -/
theorem mixed_difference (u₁ u₂ k₁ k₂ a b : V d) :
    dotProduct (u₁ - u₂) (k₁ - k₂) =
      dotProduct (u₁ - a) (k₁ - b) - dotProduct (u₁ - a) (k₂ - b) -
      dotProduct (u₂ - a) (k₁ - b) + dotProduct (u₂ - a) (k₂ - b) := by
  simp only [dotProduct_sub, sub_dotProduct]
  abel

/-- A common guard on the four centered logits bounds the mixed difference by four radii. -/
theorem mixed_guard (u₁ u₂ k₁ k₂ a b : V d) {g : ℝ}
    (h₁₁ : |dotProduct (u₁ - a) (k₁ - b)| ≤ g) (h₁₂ : |dotProduct (u₁ - a) (k₂ - b)| ≤ g)
    (h₂₁ : |dotProduct (u₂ - a) (k₁ - b)| ≤ g) (h₂₂ : |dotProduct (u₂ - a) (k₂ - b)| ≤ g) :
    |dotProduct (u₁ - u₂) (k₁ - k₂)| ≤ 4 * g := by
  rw [mixed_difference u₁ u₂ k₁ k₂ a b]
  rcases abs_le.mp h₁₁ with ⟨l₁, r₁⟩
  rcases abs_le.mp h₁₂ with ⟨l₂, r₂⟩
  rcases abs_le.mp h₂₁ with ⟨l₃, r₃⟩
  rcases abs_le.mp h₂₂ with ⟨l₄, r₄⟩
  exact abs_le.mpr ⟨by linarith, by linarith⟩

/-! ## Rectangle incidence and reuse -/

/-- A linear bound on the total side incidence bounds work with different per-position
costs on the query and key sides. -/
theorem merged_incidence (F : Finset ι) (a b : ι → ℕ) (q k C N : ℕ)
    (h : ∑ t ∈ F, (a t + b t) ≤ C * N) :
    ∑ t ∈ F, (q * a t + k * b t) ≤ max q k * (C * N) := by
  calc
    _ ≤ ∑ t ∈ F, max q k * (a t + b t) := by
      refine sum_le_sum fun t _ => ?_
      rw [mul_add]
      exact add_le_add (Nat.mul_le_mul_right _ (le_max_left ..))
        (Nat.mul_le_mul_right _ (le_max_right ..))
    _ ≤ _ := by rw [← mul_sum]; exact Nat.mul_le_mul_left _ h

private theorem harmonic_strip (p b : ℕ) (hb : b ≤ p + 1) :
    ∑ q ∈ range b, 1 / ((p : ℝ) + q + 1) ≤ 1 := by
  calc
    _ ≤ ∑ _q ∈ range b, 1 / ((p : ℝ) + 1) := by
      refine sum_le_sum fun q _ => one_div_le_one_div_of_le (by positivity) ?_
      have hq : 0 ≤ (q : ℝ) := by positivity
      linarith
    _ = b / ((p : ℝ) + 1) := by simp [div_eq_mul_inv]
    _ ≤ 1 := by
      rw [div_le_one (by positivity)]
      exact_mod_cast hb

/-- The sum of reciprocal distances across an unmasked rectangle is bounded by the sum
of its side lengths. Removing its shorter boundary strip costs at most one. -/
theorem harmonic_rectangle (a b : ℕ) :
    ∑ p ∈ range a, ∑ q ∈ range b, 1 / ((p : ℝ) + q + 1) ≤ (a : ℝ) + b := by
  induction a generalizing b with
  | zero => simp
  | succ a prevRow =>
    induction b with
    | zero => simp; positivity
    | succ b prevCol =>
      rcases le_total b a with h | h
      · rw [sum_range_succ]
        have hs := harmonic_strip a (b + 1) (Nat.succ_le_succ h)
        have hr := prevRow (b + 1)
        push_cast at hr ⊢
        linarith
      · simp only [sum_range_succ (n := b), sum_add_distrib]
        have hs := harmonic_strip b (a + 1) (Nat.succ_le_succ h)
        simp_rw [add_comm (b : ℝ) (_ : ℝ)] at hs
        push_cast at *
        linarith

/-- Inserting a fresh key adds one Gibbs-weighted term to a fixed-anchor prefix moment. -/
theorem prefix_moment [DecidableEq ι] {E : Type*} [AddCommMonoid E] [Module ℝ E]
    (J : Finset ι) (j : ι) (hj : j ∉ J) (a : V d) (k : ι → V d) (v : ι → E) :
    (∑ t ∈ insert j J, Real.exp (dotProduct a (k t)) • v t) =
      Real.exp (dotProduct a (k j)) • v j + ∑ t ∈ J, Real.exp (dotProduct a (k t)) • v t :=
  sum_insert hj

/-- Each sibling head uses its own row factor and the same key mass and value moment. -/
theorem shared_decode (J : Finset ι) (α : κ → ℝ) (β v : ι → ℝ) (h : κ) :
    (∑ j ∈ J, α h * β j) = α h * (∑ j ∈ J, β j) ∧
    (∑ j ∈ J, α h * β j * v j) = α h * (∑ j ∈ J, β j * v j) := by
  simp only [mul_sum, mul_assoc, and_self]

end MLResearch.GQACenteredBilinearWhitneyFMM
