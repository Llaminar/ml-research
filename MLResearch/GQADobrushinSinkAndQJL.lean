/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GQACertifiedSecantMultipole
import MLResearch.GQALandmarkNystromAndSharedProposal
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# Dobrushin contraction, shared GQA queries, and QJL

For finite attention rows of equal mass, `oriented_slack` measures the loss in the
total-variation bound coordinate by coordinate. The resulting oscillation inequality
gives a product bound for stochastic rollouts. Two-token examples show how an identity
skip can preserve a signal or cancel a swap. For grouped-query attention,
`group_cluster_cert` bounds the error of sharing a query on the content keys while
retaining each head's sink mass and sink value.

Google DeepMind's `formal-papers-2026` formalization of `arxiv/2610.05558` treats
attention rollout using the `PaperLib` modules `DobrushinSpan` and `DobrushinSpectral`.
The proofs here use finite row sums and oscillations directly. The audit of
`arxiv/2607.09683` follows the same collection's treatment of the Gaussian normalization
in one-bit QJL, the printed residual score, and the range of the two-coordinate error
metric. The Rademacher basis example enumerates four sign rows, and a continuous planar
curve realizes the full interval `[0, √5)`.
-/

namespace MLResearch.GQADobrushinSinkAndQJL

noncomputable section

open Finset

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-! ## Oscillation and row overlap -/

/-- The maximum coordinate of `v`. -/
def topV (v : ι → ℝ) := univ.sup' univ_nonempty v

/-- The minimum coordinate of `v`. -/
def botV (v : ι → ℝ) := univ.inf' univ_nonempty v

/-- The oscillation of `v`, its maximum minus its minimum. -/
def osc (v : ι → ℝ) := topV v - botV v

/-- The signed difference between the sums of `v` weighted by `p` and by `q`. -/
def gap (p q v : ι → ℝ) := ∑ j, (p j - q j) * v j

/-- The total variation distance, half the sum of the absolute coordinate differences. -/
def tv (p q : ι → ℝ) := (∑ j, |p j - q j|) / 2

/-- The positive part of `x`. -/
def pos (x : ℝ) := max x 0

omit [Nonempty ι] in
/-- A common shift in the values cancels when the two rows have equal mass. -/
theorem gap_shift (p q v : ι → ℝ) (c : ℝ) (h : ∑ j, p j = ∑ j, q j) :
    gap p q (fun j => v j + c) = gap p q v := by
  simp [gap, mul_add, sum_add_distrib, ← sum_mul, sum_sub_distrib, h]

omit [Nonempty ι] in
/-- For equal-mass rows, each sign of the row difference carries mass `tv p q`. -/
theorem signed_masses (p q : ι → ℝ) (h : ∑ j, p j = ∑ j, q j) :
    (∑ j, pos (p j - q j)) = tv p q ∧ (∑ j, pos (q j - p j)) = tv p q := by
  have hp (x : ℝ) : 2 * pos x = |x| + x := by
    rcases le_total x 0 with hx | hx
    · rw [pos, max_eq_right hx, abs_of_nonpos hx]; ring
    · rw [pos, max_eq_left hx, abs_of_nonneg hx]; ring
  have key (a b : ι → ℝ) (he : ∑ j, a j = ∑ j, b j) : 2 * (∑ j, pos (a j - b j)) = ∑ j, |a j - b j| := by
    simp_rw [mul_sum, hp, sum_add_distrib, sum_sub_distrib, he, sub_self, add_zero]
  constructor
  · unfold tv
    linarith [key p q h]
  · unfold tv
    simpa only [abs_sub_comm (q _) (p _)] using
      (show (∑ j, pos (q j - p j)) = (∑ j, |q j - p j|) / 2 by linarith [key q p h.symm])

/-- The contribution at `j` to the deficit in the total variation bound on the signed gap. -/
def slack (p q v : ι → ℝ) (j : ι) := pos (p j - q j) * (topV v - v j) + pos (q j - p j) * (v j - botV v)

/-- The deficit in the signed gap bound is the sum of the coordinatewise endpoint deficits. -/
theorem oriented_slack (p q v : ι → ℝ) (h : ∑ j, p j = ∑ j, q j) :
    tv p q * osc v - gap p q v = ∑ j, slack p q v j := by
  obtain ⟨hp, hn⟩ := signed_masses p q h
  have hj (j : ι) : p j - q j = pos (p j - q j) - pos (q j - p j) := by
    rcases le_total (p j) (q j) with h | h <;> simp [pos, sub_nonneg.mpr h, sub_nonpos.mpr h]
  have hd : gap p q v = ∑ j, (pos (p j - q j) * v j - pos (q j - p j) * v j) :=
    sum_congr rfl fun j _ => by rw [← sub_mul, ← hj]
  simp [slack, osc, hd, mul_sub, ← sum_mul, sum_add_distrib, sum_sub_distrib, hp, hn]
  ring

private theorem slack_nn (p q v : ι → ℝ) (j : ι) : 0 ≤ slack p q v j := by
  exact add_nonneg (mul_nonneg (le_max_right ..) (sub_nonneg.mpr (le_sup' v (mem_univ j))))
    (mul_nonneg (le_max_right ..) (sub_nonneg.mpr (inf'_le v (mem_univ j))))

omit [Nonempty ι] in
private theorem tv_symm (p q : ι → ℝ) : tv q p = tv p q := by simp only [tv, abs_sub_comm (q _) (p _)]

omit [Nonempty ι] in
private theorem gap_symm (p q v : ι → ℝ) : gap q p v = -gap p q v := by
  simp only [gap, ← sum_neg_distrib, ← neg_mul, neg_sub]

/-- Total variation times the value oscillation bounds the absolute output difference. -/
theorem gap_le_tv_osc (p q v : ι → ℝ) (h : ∑ j, p j = ∑ j, q j) :
    |gap p q v| ≤ tv p q * osc v := by
  have f (a b : ι → ℝ) (he : ∑ j, a j = ∑ j, b j) : gap a b v ≤ tv a b * osc v :=
    sub_nonneg.mp ((oriented_slack a b v he).symm ▸ sum_nonneg fun j _ => slack_nn a b v j)
  apply abs_le.mpr
  constructor
  · have hh := f q p h.symm
    rw [tv_symm p q, gap_symm p q v] at hh
    linarith
  · exact f p q h

/-- Positive row differences lie at the maximum value and negative differences at the minimum. -/
def ends (p q v : ι → ℝ) : Prop := ∀ j, (q j < p j → v j = topV v) ∧ (p j < q j → v j = botV v)

private theorem sign_eq (p q v : ι → ℝ) (h : ∑ j, p j = ∑ j, q j) :
    gap p q v = tv p q * osc v ↔ ends p q v := by
  have hz := oriented_slack p q v h
  constructor
  · intro he j
    have hs : ∑ k, slack p q v k = 0 := by linarith
    have hj := (sum_eq_zero_iff_of_nonneg (fun k _ => slack_nn p q v k)).mp hs j (mem_univ j)
    constructor
    · intro ht
      simp [slack, pos, sub_nonneg.mpr ht.le, sub_nonpos.mpr ht.le, ne_of_gt (sub_pos.mpr ht)] at hj
      linarith
    · intro ht
      simp [slack, pos, sub_nonneg.mpr ht.le, sub_nonpos.mpr ht.le, ne_of_gt (sub_pos.mpr ht)] at hj
      linarith
  · intro he
    have hj (j : ι) : slack p q v j = 0 := by
      rcases lt_trichotomy (p j) (q j) with hlt | heq | hgt
      · simp [slack, pos, sub_nonpos.mpr hlt.le, (he j).2 hlt]
      · simp [slack, pos, heq]
      · simp [slack, pos, sub_nonpos.mpr hgt.le, (he j).1 hgt]
    simp [hj] at hz
    linarith

/-- Equality holds exactly when one orientation of the row difference attains both endpoint
conditions. -/
theorem gap_eq_iff (p q v : ι → ℝ) (h : ∑ j, p j = ∑ j, q j) :
    |gap p q v| = tv p q * osc v ↔ ends p q v ∨ ends q p v := by
  have hp := sign_eq p q v h
  have hn := sign_eq q p v h.symm
  rw [tv_symm p q, gap_symm p q v] at hn
  have hnn := (abs_nonneg _).trans (gap_le_tv_osc p q v h)
  rw [← hp, ← hn]
  rcases le_total 0 (gap p q v) with ht | ht
  · rw [abs_of_nonneg ht]
    constructor
    · exact Or.inl
    · rintro (hh | hh) <;> linarith
  · rw [abs_of_nonpos ht]
    constructor
    · exact Or.inr
    · rintro (hh | hh) <;> linarith

omit [Nonempty ι] in
/-- Total variation of unit-mass rows equals one minus their common mass. -/
theorem tv_overlap (p q : ι → ℝ) (hp : ∑ j, p j = 1) (hq : ∑ j, q j = 1) :
    tv p q = 1 - ∑ j, min (p j) (q j) := by
  have hh (x y : ℝ) : |x - y| = x + y - 2 * min x y := by
    rcases le_total x y with h | h
    · rw [abs_of_nonpos (sub_nonpos.mpr h), min_eq_left h]; ring
    · rw [abs_of_nonneg (sub_nonneg.mpr h), min_eq_right h]; ring
  simp only [tv, hh, sum_sub_distrib, sum_add_distrib, ← mul_sum, hp, hq]
  ring

omit [Nonempty ι] in
/-- Overlap on a chosen sink set gives an upper bound on total variation. -/
theorem tv_sink (p q : ι → ℝ) (hp : ∑ j, p j = 1) (hq : ∑ j, q j = 1)
    (hn : ∀ j, 0 ≤ min (p j) (q j)) (S : Finset ι) : tv p q ≤ 1 - ∑ j ∈ S, min (p j) (q j) := by
  rw [tv_overlap p q hp hq]
  exact sub_le_sub_left (sum_le_sum_of_subset_of_nonneg (subset_univ S) fun j _ _ => hn j) 1

/-! ## Shared queries and sink mass -/

/-- Mix a sink value `s` of mass `a` with a content value `u`. -/
def mix (a s u : ℝ) := a * s + (1 - a) * u

/-- Split the output difference into a content term and a sink-mass term. -/
theorem mix_error (a b s u w : ℝ) : mix a s u - mix b s w =
    (1 - a) * (u - w) + (a - b) * (s - w) := by unfold mix; ring

private theorem mix_exact (a s u w : ℝ) (ha : a ≤ 1) :
    |mix a s u - mix a s w| = (1 - a) * |u - w| := by
  rw [mix_error, sub_self, zero_mul, add_zero, abs_mul, abs_of_nonneg (sub_nonneg.mpr ha)]

private theorem mix_bound (a b lo s u w ε : ℝ) (ha : a ≤ 1) (hl : lo ≤ a) (he : |u - w| ≤ ε) :
    |mix a s u - mix b s w| ≤ (1 - lo) * ε + |a - b| * |s - w| := by
  rw [mix_error]
  refine (abs_add_le ..).trans ?_
  rw [abs_mul, abs_mul, abs_of_nonneg (sub_nonneg.mpr ha)]
  exact add_le_add (mul_le_mul (sub_le_sub_left hl 1) he (abs_nonneg _) (by linarith)) le_rfl

/-- Equal sink masses scale content error exactly. Unequal masses add a term proportional to their
difference. -/
theorem mix_damping (a b lo s u w ε : ℝ) (ha : a ≤ 1) (hl : lo ≤ a) (he : |u - w| ≤ ε) :
    |mix a s u - mix a s w| = (1 - a) * |u - w| ∧
    |mix a s u - mix b s w| ≤ (1 - lo) * ε + |a - b| * |s - w| :=
  ⟨mix_exact a s u w ha, mix_bound a b lo s u w ε ha hl he⟩

/-- Changing only the content mass gives an explicit difference of normalized sink weights. -/
theorem mass_ratio (s t u : ℝ) (h : s + t ≠ 0) (h' : s + u ≠ 0) :
    s / (s + t) - s / (s + u) = s * (u - t) / ((s + t) * (s + u)) := by field_simp; ring

/-- Invert the sink-damped secant error bound to obtain the admissible radius. -/
theorem sink_secant_cutoff {a D n ε R : ℝ} (ha : a < 1) (hD : 0 < D) (hn : 0 < n) :
    (1 - a) * D * GQACertifiedSecantMultipole.sinhR (n * R) ≤ ε ↔
    R ≤ GQACertifiedSecantMultipole.arsinhR (ε / ((1 - a) * D)) / n :=
  GQACertifiedSecantMultipole.monopole_crossover_iff (mul_pos (sub_pos.mpr ha) hD) hn

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {m : ℕ}
open scoped InnerProductSpace

/-- Centering the key bounds the logit error by the query distance times the key radius. -/
theorem centered_logit (u w k b : E) (R g : ℝ) (hr : ‖k - b‖ ≤ R) (hg : ‖u - w‖ * R ≤ g) :
    |(⟪u, k⟫_ℝ - ⟪w, k⟫_ℝ) - ⟪u - w, b⟫_ℝ| ≤ g := by
  rw [← inner_sub_left, ← inner_sub_right]
  exact (abs_real_inner_le_norm _ _).trans ((mul_le_mul_of_nonneg_left hr (norm_nonneg _)).trans hg)

open GQALandmarkNystromAndSharedProposal

omit [Fintype ι] [Nonempty ι] in
/-- A uniform content-logit perturbation gives a softmax error bound scaled by the mass outside the
sink. -/
theorem cluster_cert (U : Finset ι) (hu : U.Nonempty) (z zc v : ι → ℝ) (a l s g A D : ℝ)
    (ha : a ≤ 1) (hl : l ≤ a) (hg : 0 ≤ g) (hD : 0 ≤ D)
    (hz : ∀ j ∈ U, |z j - zc j| ≤ g) (hv : ∀ j ∈ U, A ≤ v j ∧ v j ≤ A + D) :
    |mix a s (softmaxMean U z v) - mix a s (softmaxMean U zc v)| ≤ (1 - l) * (D * tanhR (g / 2)) := by
  rw [mix_exact a s _ _ ha]
  exact mul_le_mul (sub_le_sub_left hl 1) (softmax_log_perturbation_tanh U hu zc z v A D g hD hg hz hv)
    (abs_nonneg _) (by linarith)

omit [Fintype ι] [Nonempty ι] in
private theorem soft_shift (U : Finset ι) (z v : ι → ℝ) (c : ℝ) :
    softmaxMean U (fun j => z j + c) v = softmaxMean U z v := by
  have hf (j : ι) : Real.exp (z j) * Real.exp c * v j = Real.exp (z j) * v j * Real.exp c := by ring
  simp only [softmaxMean, weightedMean, Function.comp_apply, Real.exp_add, hf, ← sum_mul]
  field_simp

omit [Fintype ι] [Nonempty ι] in
/-- One representative query certifies every selected head using the same centered key radius. -/
theorem group_cluster_cert (U : Finset ι) (hU : U.Nonempty) (G : Finset (Fin 12))
    (u : Fin 12 → E) (w b : E) (k : ι → E) (v : ι → ℝ) (a s : Fin 12 → ℝ) (lo R g A D : ℝ)
    (ha : ∀ h ∈ G, lo ≤ a h ∧ a h ≤ 1) (hg : 0 ≤ g) (hD : 0 ≤ D)
    (hr : ∀ j ∈ U, ‖k j - b‖ ≤ R) (hu : ∀ h ∈ G, ‖u h - w‖ * R ≤ g)
    (hv : ∀ j ∈ U, A ≤ v j ∧ v j ≤ A + D) :
    ∀ h ∈ G, |mix (a h) (s h) (softmaxMean U (fun j => ⟪u h, k j⟫_ℝ) v) -
      mix (a h) (s h) (softmaxMean U (fun j => ⟪w, k j⟫_ℝ) v)| ≤ (1 - lo) * (D * tanhR (g / 2)) := by
  intro h hh
  let c := ⟪u h - w, b⟫_ℝ
  let z := fun j => ⟪u h, k j⟫_ℝ
  let zc := fun j => ⟪w, k j⟫_ℝ
  have hz (j) (hj : j ∈ U) : |(z j + -c) - zc j| ≤ g := by
    have ht := centered_logit (u h) w (k j) b R g (hr j hj) (hu h hh)
    dsimp [z, zc, c]
    convert ht using 2
    ring
  have ht := cluster_cert U hU (fun j => z j + -c) zc v (a h) lo (s h) g A D
    (ha h hh).2 (ha h hh).1 hg hD hz hv
  rwa [soft_shift] at ht

/-- The linear combination of reference directions `r` with coefficients `w`. -/
def coneVec (r : Fin m → E) (w : Fin m → ℝ) : E := ∑ i, w i • r i

/-- Nonnegative inner products with the reference directions give one-sided bounds on the query
score. -/
theorem sign_envelope (q e : E) (r : Fin m → E) (l u : Fin m → ℝ) (R : ℝ)
    (hr : ‖e‖ ≤ R) (hs : ∀ i, 0 ≤ ⟪r i, e⟫_ℝ)
    (hl : ∀ i, 0 ≤ l i) (hu : ∀ i, 0 ≤ u i) :
    -(‖q - coneVec r l‖ * R) ≤ ⟪q, e⟫_ℝ ∧ ⟪q, e⟫_ℝ ≤ ‖q + coneVec r u‖ * R := by
  have nn (w : Fin m → ℝ) (hw : ∀ i, 0 ≤ w i) : 0 ≤ ⟪coneVec r w, e⟫_ℝ := by
    simp only [coneVec, sum_inner, real_inner_smul_left]
    exact sum_nonneg fun i _ => mul_nonneg (hw i) (hs i)
  have bd (x : E) := (abs_real_inner_le_norm x e).trans (mul_le_mul_of_nonneg_left hr (norm_nonneg x))
  have left := (abs_le.mp (bd (q - coneVec r l))).1
  have right := (abs_le.mp (bd (q + coneVec r u))).2
  rw [inner_sub_left] at left
  rw [inner_add_left] at right
  constructor <;> linarith [nn l hl, nn u hu]

/-- Bounds on retained and discarded mass control the screening error. -/
theorem screen_mass (K E k u a b D : ℝ) (hk : 0 < K) (hk' : K ≤ k) (hu : 0 ≤ u) (he : u ≤ E)
    (hd : |a - b| ≤ D) : |mix (k / (k + u)) a b - a| ≤ E / (K + E) * D := by
  have hp : 0 < k + u := by linarith
  have hp' : 0 < K + E := by linarith
  have hmass : u / (k + u) ≤ E / (K + E) := by
    apply (div_le_div_iff₀ hp hp').mpr
    nlinarith [mul_le_mul hk' he hu (hk.le.trans hk')]
  have hid : mix (k / (k + u)) a b - a = (u / (k + u)) * (b - a) := by unfold mix; field_simp; ring
  rw [hid, abs_mul, abs_of_nonneg (div_nonneg hu hp.le), abs_sub_comm b a]
  exact mul_le_mul hmass hd (abs_nonneg _) (div_nonneg (hu.trans he) hp'.le)

/-- The sum of exponentiated logits over the index set `F`. -/
def Z (F : Finset ι) (z : ι → ℝ) : ℝ := ∑ j ∈ F, Real.exp (z j)

omit [Fintype ι] [Nonempty ι] in
/-- Per-head logit envelopes bound the cost of dropping the second block for every selected head. -/
theorem group_screen (A B : Finset ι) (ha : A.Nonempty) (G : Finset (Fin 12)) (z l u : Fin 12 → ι → ℝ)
    (a b : Fin 12 → ℝ) (D : ℝ) (hl : ∀ h ∈ G, ∀ j ∈ A, l h j ≤ z h j)
    (hu : ∀ h ∈ G, ∀ j ∈ B, z h j ≤ u h j) (hd : ∀ h ∈ G, |a h - b h| ≤ D) :
    ∀ h ∈ G, |mix (Z A (z h) / (Z A (z h) + Z B (z h))) (a h) (b h) - a h|
      ≤ Z B (u h) / (Z A (l h) + Z B (u h)) * D := by
  intro h hh
  apply screen_mass
  · exact sum_pos (fun _ _ => Real.exp_pos _) ha
  · exact sum_le_sum fun j hj => Real.exp_le_exp.mpr (hl h hh j hj)
  · exact sum_nonneg fun _ _ => (Real.exp_pos _).le
  · exact sum_le_sum fun j hj => Real.exp_le_exp.mpr (hu h hh j hj)
  · exact hd h hh

/-! ## Stochastic rollout and residual layers -/

section Kernel

variable [DecidableEq ι]

/-- Real square kernel matrices indexed by the state type `ι`. -/
abbrev Ker (ι : Type*) := Matrix ι ι ℝ

/-- Every row of `P` has nonnegative entries summing to one. -/
def Stoch (P : Ker ι) : Prop := ∀ i, (∀ j, 0 ≤ P i j) ∧ ∑ j, P i j = 1

/-- The Dobrushin coefficient, the largest total variation between two rows. -/
def tau (P : Ker ι) := topV (fun i : ι × ι => tv (P i.1) (P i.2))

omit [DecidableEq ι] in
private theorem row_le (P : Ker ι) (i j : ι) : tv (P i) (P j) ≤ tau P :=
  le_sup' (fun t : ι × ι => tv (P t.1) (P t.2)) (mem_univ (i, j))

omit [DecidableEq ι] in
private theorem tau_nn (P : Ker ι) : 0 ≤ tau P := by
  let i : ι := Classical.arbitrary ι
  exact le_trans (by unfold tv; positivity) (row_le P i i)

omit [DecidableEq ι] in
private theorem osc_le_of_sub_le (x : ι → ℝ) (b : ℝ) (h : ∀ i j, x i - x j ≤ b) : osc x ≤ b := by
  obtain ⟨i, _, hi⟩ := exists_mem_eq_sup' univ_nonempty x
  obtain ⟨j, _, hj⟩ := exists_mem_eq_inf' univ_nonempty x
  simpa [osc, topV, botV, hi, hj] using h i j

omit [DecidableEq ι] in
private theorem aval (x : ι → ℝ) : 0 ≤ osc x := by
  let i : ι := Classical.arbitrary ι
  exact sub_nonneg.mpr ((inf'_le x (mem_univ i)).trans (le_sup' x (mem_univ i)))

omit [Nonempty ι] [DecidableEq ι] in
private theorem gap_mv (P : Ker ι) (x : ι → ℝ) (i j : ι) :
    gap (P i) (P j) x = P.mulVec x i - P.mulVec x j := by
  simp [gap, Matrix.mulVec, dotProduct, sub_mul, sum_sub_distrib]

omit [DecidableEq ι] in
/-- Applying a stochastic kernel contracts oscillation by at most its Dobrushin coefficient. -/
theorem kernel_span (P : Ker ι) (hp : Stoch P) (x : ι → ℝ) :
    osc (P.mulVec x) ≤ tau P * osc x := by
  apply osc_le_of_sub_le
  intro i j
  rw [← gap_mv]
  exact (le_abs_self _).trans ((gap_le_tv_osc _ _ _ ((hp i).2.trans (hp j).2.symm)).trans
    (mul_le_mul_of_nonneg_right (row_le P i j) (aval x)))

omit [Nonempty ι] [DecidableEq ι] in
private theorem stoch_mul (P Q : Ker ι) (hp : Stoch P) (hq : Stoch Q) : Stoch (P * Q) := by
  intro i
  constructor
  · exact fun j => sum_nonneg fun k _ => mul_nonneg ((hp i).1 k) ((hq k).1 j)
  · simp only [Matrix.mul_apply]
    rw [sum_comm]
    simpa only [← mul_sum, fun k => (hq k).2, mul_one] using (hp i).2

omit [Nonempty ι] [DecidableEq ι] in
private theorem tv_witness (p q : ι → ℝ) (h : ∑ j, p j = ∑ j, q j) :
    tv p q = gap p q (fun j => if q j < p j then 1 else 0) := by
  rw [← (signed_masses p q h).1]
  refine sum_congr rfl fun j _ => ?_
  by_cases ht : q j < p j
  · simp [pos, ht, sub_nonneg.mpr ht.le]
  · simp [pos, ht, sub_nonpos.mpr (le_of_not_gt ht)]

omit [DecidableEq ι] in
/-- The Dobrushin coefficient is submultiplicative on stochastic kernels. -/
theorem kernel_mul (P Q : Ker ι) (hp : Stoch P) (hq : Stoch Q) : tau (P * Q) ≤ tau P * tau Q := by
  unfold tau topV
  rw [sup'_le_iff]
  rintro ⟨i, j⟩ _
  let C := P * Q
  let w : ι → ℝ := fun k => if C j k < C i k then 1 else 0
  have hc := stoch_mul P Q hp hq
  have hw : osc w ≤ 1 := by
    apply osc_le_of_sub_le
    intro k t
    dsimp [w]; split <;> split <;> norm_num
  calc
    tv (C i) (C j) = gap (C i) (C j) w := tv_witness _ _ ((hc i).2.trans (hc j).2.symm)
    _ = C.mulVec w i - C.mulVec w j := gap_mv C w i j
    _ ≤ osc (C.mulVec w) := sub_le_sub (le_sup' _ (mem_univ i)) (inf'_le _ (mem_univ j))
    _ = osc (P.mulVec (Q.mulVec w)) := by change osc ((P * Q).mulVec w) = _; rw [← Matrix.mulVec_mulVec]
    _ ≤ tau P * osc (Q.mulVec w) := kernel_span P hp _
    _ ≤ tau P * (tau Q * osc w) := mul_le_mul_of_nonneg_left (kernel_span Q hq w) (tau_nn P)
    _ ≤ tau P * tau Q := by
      rw [← mul_assoc]
      exact mul_le_of_le_one_right (mul_nonneg (tau_nn P) (tau_nn Q)) hw

omit [Nonempty ι] in
private theorem stoch_id : Stoch (1 : Ker ι) := by
  intro i
  constructor
  · intro j; rw [Matrix.one_apply]; split <;> norm_num
  · change (∑ j, (1 : Matrix ι ι ℝ) i j) = 1
    simp [Matrix.one_apply]

omit [DecidableEq ι] in
private theorem stochastic_tau_le_one (P : Ker ι) (hp : Stoch P) : tau P ≤ 1 := by
  unfold tau topV
  rw [sup'_le_iff]
  rintro ⟨i, j⟩ _
  rw [tv_overlap _ _ (hp i).2 (hp j).2]
  have hh := sum_nonneg (s := (univ : Finset ι)) (f := fun k => min (P i k) (P j k))
    (fun k _ => le_min ((hp i).1 k) ((hp j).1 k))
  linarith

/-- A finite rollout has coefficient at most the product of the layer coefficients. -/
theorem rollout (xs : List (Ker ι)) (hs : ∀ P ∈ xs, Stoch P) :
    tau xs.prod ≤ (xs.map tau).prod := by
  suffices h : Stoch xs.prod ∧ tau xs.prod ≤ (xs.map tau).prod from h.2
  induction xs with
  | nil => exact ⟨stoch_id, stochastic_tau_le_one _ stoch_id⟩
  | cons a as ih =>
    have ha := hs a (by simp)
    obtain ⟨hp, hb⟩ := ih fun p h => hs p (by simp [h])
    exact ⟨stoch_mul a as.prod ha hp,
      (kernel_mul a as.prod ha hp).trans (mul_le_mul_of_nonneg_left hb (tau_nn a))⟩

/-- The residual layer with kernel weight `b` and identity weight `1 - b`. -/
def res (b : ℝ) (P : Ker ι) : Ker ι := (1 - b) • (1 : Ker ι) + b • P

private theorem residual_le (P : Ker ι) (b : ℝ) (h0 : 0 ≤ b) (h1 : b ≤ 1) :
    tau (res b P) ≤ (1 - b) + b * tau P := by
  unfold tau topV
  rw [sup'_le_iff]
  rintro ⟨i, j⟩ _
  let I : Ker ι := 1
  have key (k : ι) : |res b P i k - res b P j k| ≤
      (1 - b) * |I i k - I j k| + b * |P i k - P j k| := by
    change |(1 - b) * I i k + b * P i k - ((1 - b) * I j k + b * P j k)| ≤ _
    rw [show (1 - b) * I i k + b * P i k - ((1 - b) * I j k + b * P j k) =
        (1 - b) * (I i k - I j k) + b * (P i k - P j k) by ring]
    simpa only [abs_mul, abs_of_nonneg (sub_nonneg.mpr h1), abs_of_nonneg h0] using
      (abs_add_le ((1 - b) * (I i k - I j k)) (b * (P i k - P j k)))
  have hI : tv (I i) (I j) ≤ 1 := (row_le I i j).trans (stochastic_tau_le_one I stoch_id)
  have ss := sum_le_sum (s := univ) (fun k _ => key k)
  simp only [sum_add_distrib, ← mul_sum] at ss
  have hab := mul_le_mul_of_nonneg_left hI (sub_nonneg.mpr h1)
  have hcd := mul_le_mul_of_nonneg_left (row_le P i j) h0
  change tv ((res b P) i) ((res b P) j) ≤ (1 - b) + b * tau P
  unfold tv at hab hcd ⊢
  linarith

omit [Nonempty ι] in
private theorem dirac_tv (P : Ker ι) (hp : Stoch P) (s i : ι)
    (hs : ∀ j, P s j = if s = j then 1 else 0) : tv (P s) (P i) = 1 - P i s := by
  rw [tv_overlap _ _ (hp s).2 (hp i).2]
  have h1 : P i s ≤ 1 :=
    (single_le_sum (f := P i) (fun k _ => (hp i).1 k) (mem_univ s)).trans_eq (hp i).2
  have hh (k : ι) : min (P s k) (P i k) = if s = k then P i s else 0 := by
    rw [hs]
    by_cases h : s = k
    · subst k; simp [min_eq_right h1]
    · simp [h, (hp i).1 k]
  simp [hh]

omit [Nonempty ι] in
private theorem stoch_res (P : Ker ι) (hp : Stoch P) (b : ℝ) (h0 : 0 ≤ b) (h1 : b ≤ 1) :
    Stoch (res b P) := by
  intro i
  have hI := (stoch_id (ι := ι) i)
  constructor
  · intro k
    exact add_nonneg (mul_nonneg (sub_nonneg.mpr h1) (hI.1 k)) (mul_nonneg h0 ((hp i).1 k))
  · change (∑ k, ((1 - b) * (1 : Ker ι) i k + b * P i k)) = 1
    rw [sum_add_distrib, ← mul_sum, ← mul_sum, hI.2, (hp i).2]
    ring

/-- The residual bound is exact when an absorbing state receives its minimum mass from a different
row. -/
theorem residual_law (P : Ker ι) (b : ℝ) (h0 : 0 ≤ b) (h1 : b ≤ 1) :
    tau (res b P) ≤ (1 - b) + b * tau P ∧
    (Stoch P → ∀ s i : ι, i ≠ s → (∀ j, P s j = if s = j then 1 else 0) →
      (∀ k, P i s ≤ P k s) → tau P = 1 - P i s ∧ tau (res b P) = (1 - b) + b * tau P) := by
  refine ⟨residual_le P b h0 h1, ?_⟩
  intro hp s i his hs hmin
  have he : tau P = 1 - P i s := by
    apply le_antisymm _ ((dirac_tv P hp s i hs) ▸ row_le P s i)
    unfold tau topV
    rw [sup'_le_iff]
    rintro ⟨j, k⟩ _
    rw [tv_overlap _ _ (hp j).2 (hp k).2]
    apply sub_le_sub_left
    exact (le_min (hmin j) (hmin k)).trans
      (single_le_sum (fun t _ => le_min ((hp j).1 t) ((hp k).1 t)) (mem_univ s))
  refine ⟨he, le_antisymm (residual_le P b h0 h1) ?_⟩
  have hs' (j : ι) : res b P s j = if s = j then 1 else 0 := by
    simp [res, hs, Matrix.one_apply]
    split <;> ring
  have hh := row_le (res b P) s i
  have hi : res b P i s = b * P i s := by simp [res, his]
  rw [dirac_tv _ (stoch_res P hp b h0 h1) s i hs', hi] at hh
  rw [he]
  linarith

end Kernel

private theorem tau2 (P : Ker (Fin 2)) : tau P = tv (P 0) (P 1) := by
  apply le_antisymm _ (row_le P 0 1)
  unfold tau topV
  rw [sup'_le_iff]
  rintro ⟨i, j⟩ _
  have hp : 0 ≤ tv (P 0) (P 1) := by unfold tv; positivity
  fin_cases i <;> fin_cases j <;>
    simp_all [tv, Fin.sum_univ_two, abs_sub_comm (P 1 0) (P 0 0), abs_sub_comm (P 1 1) (P 0 1)]

/-- The transition kernel that exchanges the two states. -/
def swap2 : Ker (Fin 2) := !![0, 1; 1, 0]

/-- The transition kernel that sends both states to state zero. -/
def sink2 : Ker (Fin 2) := !![1, 0; 1, 0]

/-- The indicator of state one in the two-state example. -/
def far2 : Fin 2 → ℝ := ![0, 1]

/-- Mixing the swap equally with the identity collapses its coefficient from one to zero. -/
theorem swap_half : tau swap2 = 1 ∧ tau (res (1 / 2) swap2) = 0 := by
  norm_num [tau2, tv, Fin.sum_univ_two, swap2, res, Matrix.one_apply]

/-- The rank-one sink has zero coefficient, yet the identity skip preserves a nonconstant signal. -/
theorem rank_one_skip (b : ℝ) (hb : b ≤ 1) : tau sink2 = 0 ∧ tau (res b sink2) = 1 - b ∧
    (res b sink2).mulVec far2 1 = 1 - b ∧ ((1 : Ker (Fin 2)) + sink2).mulVec far2 = far2 := by
  have hh : |1 - b| = 1 - b := abs_of_nonneg (sub_nonneg.mpr hb)
  constructor
  · norm_num [tau2, tv, sink2, Fin.sum_univ_two]
  constructor
  · simp [tau2, tv, res, sink2, Fin.sum_univ_two, Matrix.one_apply, hh]
    grind [abs_of_nonpos, abs_of_nonneg]
  constructor
  · simp [res, sink2, far2, Matrix.mulVec, dotProduct, Fin.sum_univ_two, Matrix.one_apply]
  · funext i
    fin_cases i <;> norm_num [sink2, far2, Matrix.mulVec, dotProduct, Fin.sum_univ_two, Matrix.one_apply]

/-! ## QJL normalization and the range of the two-coordinate error metric -/

/-- The real sign bit of `x`, with zero assigned `1`. -/
def epsBit (x : ℝ) := if 0 ≤ x then (1 : ℝ) else -1

/-- The real sign `1` for `true` and `-1` for `false`. -/
def coin (x : Bool) := if x then (1 : ℝ) else -1

/-- Gaussian-normalized one-bit QJL score for a basis vector and a two-coordinate sign row. -/
def radBasis (x _y : Bool) := Real.sqrt (Real.pi / 2) * coin x * epsBit (coin x)

/-- Averaging the four Rademacher outcomes gives `√(π / 2)`, which differs from the unit basis
score. -/
theorem rad2_basis : ((∑ x : Bool, ∑ y : Bool, radBasis x y) / 4 = Real.sqrt (Real.pi / 2)) ∧
    Real.sqrt (Real.pi / 2) ≠ 1 := by
  constructor
  · norm_num [radBasis, coin, epsBit]
    ring
  · have hh := Real.sq_sqrt (show 0 ≤ Real.pi / 2 by positivity)
    intro h
    rw [h] at hh
    have eq : Real.pi / 2 = 1 := by linarith
    have hc := Real.cos_pi_div_two
    rw [eq] at hc
    linarith [Real.cos_one_pos]

/-- Adding the mean residual correction to the original score recovers that score exactly when the
residual inner product vanishes. -/
theorem printed_bias (q z zh : E) (r : ℝ) (hr : r = ⟪q, z - zh⟫_ℝ) :
    ⟪q, z⟫_ℝ + r = 2 * ⟪q, z⟫_ℝ - ⟪q, zh⟫_ℝ ∧ (⟪q, z⟫_ℝ + r = ⟪q, z⟫_ℝ ↔ ⟪q, z - zh⟫_ℝ = 0) := by
  rw [hr, inner_sub_right]
  constructor
  · ring
  · constructor <;> intro hh <;> linarith

/-- The two-coordinate error metric for cosine similarity `c` and relative squared error `r`. -/
def metric2 (c r : ℝ) := Real.sqrt ((1 - c) ^ 2 + (r / (1 + r)) ^ 2)

/-- For valid cosine and error coordinates, the metric is nonnegative and strictly below `√5`. -/
theorem d2_range_bound (c r : ℝ) (hc : -1 ≤ c ∧ c ≤ 1) (hr : 0 ≤ r) :
    0 ≤ metric2 c r ∧ metric2 c r < Real.sqrt 5 := by
  refine ⟨Real.sqrt_nonneg _, Real.sqrt_lt_sqrt (by positivity) ?_⟩
  have h0 : 0 ≤ r / (1 + r) := by positivity
  have h1 : r / (1 + r) < 1 := (div_lt_one (by linarith)).mpr (by linarith)
  nlinarith [mul_nonneg (by linarith : 0 ≤ c + 1) (by linarith : 0 ≤ 3 - c),
    mul_pos (sub_pos.mpr h1) (by linarith : 0 < 1 + r / (1 + r))]

private theorem antipode_metric :
    metric2 (-1) 4 = 2 * Real.sqrt 29 / 5 ∧ Real.sqrt 2 < metric2 (-1) 4 := by
  have h := Real.sq_sqrt (show 0 ≤ (29 : ℝ) by norm_num)
  have h' := Real.sq_sqrt (show 0 ≤ ((1 - (-1 : ℝ)) ^ 2 + (4 / (1 + 4)) ^ 2) by norm_num)
  have h'' := Real.sq_sqrt (show 0 ≤ (2 : ℝ) by norm_num)
  unfold metric2
  constructor <;> nlinarith [Real.sqrt_nonneg 29, Real.sqrt_nonneg 2,
    Real.sqrt_nonneg ((1 - (-1 : ℝ)) ^ 2 + (4 / (1 + 4)) ^ 2)]

open Filter
open scoped Topology

private theorem metric_limit (c r : ℝ → ℝ) (hc : Tendsto c atTop (𝓝 (-1)))
    (hr : Tendsto r atTop atTop) :
    Tendsto (fun x => metric2 (c x) (r x)) atTop (𝓝 (Real.sqrt 5)) := by
  have hr1 : Tendsto (fun x => 1 + r x) atTop atTop := tendsto_const_nhds.add_atTop hr
  have hfrac : Tendsto (fun x => r x / (1 + r x)) atTop (𝓝 1) := by
    have hn : Tendsto (fun x => 1 - (1 + r x)⁻¹) atTop (𝓝 (1 - (0 : ℝ))) :=
      tendsto_const_nhds.sub hr1.inv_tendsto_atTop
    rw [sub_zero] at hn
    apply hn.congr'
    filter_upwards [hr.eventually_ge_atTop 0] with x hx
    have hh : 1 + r x ≠ 0 := by linarith
    field_simp; ring
  have hy : Tendsto (fun x => (1 - c x) ^ 2 + (r x / (1 + r x)) ^ 2) atTop
      (𝓝 ((1 - (-1 : ℝ)) ^ 2 + 1 ^ 2)) :=
    ((tendsto_const_nhds.sub hc).pow 2).add (hfrac.pow 2)
  norm_num at hy
  exact Real.continuous_sqrt.continuousAt.tendsto.comp hy

private theorem neg_ray_limit :
    Tendsto (fun t : ℝ => metric2 (-1) ((1 + t) ^ 2)) atTop (𝓝 (Real.sqrt 5)) := by
  apply metric_limit _ _ tendsto_const_nhds
  exact (tendsto_pow_atTop (by decide : 2 ≠ 0)).comp (tendsto_const_nhds.add_atTop tendsto_id)

/-- The antipodal example exceeds `√2`, and the negative ray approaches `√5`. -/
theorem antipode_test : (metric2 (-1) 4 = 2 * Real.sqrt 29 / 5 ∧ Real.sqrt 2 < metric2 (-1) 4) ∧
    Tendsto (fun t : ℝ => metric2 (-1) ((1 + t) ^ 2)) atTop (𝓝 (Real.sqrt 5)) :=
  ⟨antipode_metric, neg_ray_limit⟩

/-- The error coordinates of the planar vector `(1 - t², 2t)` relative to `(1, 0)`,
combined into a single score. -/
def curveScore (t : ℝ) := metric2 (2 / (1 + t ^ 2) - 1) (t ^ 4 + 4 * t ^ 2)

/-- The continuous planar score curve attains every value in the half-open interval `[0, √5)`. -/
theorem d2_plane_range : Set.range curveScore = Set.Ico 0 (Real.sqrt 5) := by
  have hh2 (x : ℝ) : 0 < 1 + x ^ 2 := by positivity
  have hhr (x : ℝ) : 0 ≤ x ^ 4 + 4 * x ^ 2 := by positivity
  have hb (x : ℝ) := d2_range_bound (2 / (1 + x ^ 2) - 1) (x ^ 4 + 4 * x ^ 2)
    (show -1 ≤ 2 / (1 + x ^ 2) - 1 ∧ 2 / (1 + x ^ 2) - 1 ≤ 1 from
      ⟨by
         have hp : 0 ≤ 2 / (1 + x ^ 2) := by positivity
         linarith,
       by
         have hu : 2 / (1 + x ^ 2) ≤ 2 := (div_le_iff₀ (hh2 x)).mpr (by nlinarith [sq_nonneg x])
         linarith⟩) (hhr x)
  ext y
  constructor
  · rintro ⟨x, rfl⟩
    exact hb x
  · rintro ⟨h0, hy⟩
    have h2 : Tendsto (fun t : ℝ => 1 + t ^ 2) atTop atTop :=
      tendsto_const_nhds.add_atTop (tendsto_pow_atTop (by decide))
    have hc : Tendsto (fun t : ℝ => 2 / (1 + t ^ 2) - 1) atTop (𝓝 (-1)) := by
      simpa only [Pi.inv_apply, div_eq_mul_inv, mul_zero, zero_sub] using
        (h2.inv_tendsto_atTop.const_mul 2).sub_const 1
    have hr : Tendsto (fun t : ℝ => t ^ 4 + 4 * t ^ 2) atTop atTop := by
      apply tendsto_atTop_mono _ (tendsto_pow_atTop (by decide : 4 ≠ 0))
      intro t; nlinarith [sq_nonneg t]
    have hl : Tendsto curveScore atTop (𝓝 (Real.sqrt 5)) := metric_limit _ _ hc hr
    obtain ⟨T, hT, hlarge⟩ := ((eventually_ge_atTop (0 : ℝ)).and (hl.eventually_const_lt hy)).exists
    have hct : Continuous curveScore := by
      unfold curveScore metric2
      fun_prop (disch := intros; positivity)
    have hz : curveScore 0 = 0 := by norm_num [curveScore, metric2]
    have hyIcc : y ∈ Set.Icc (curveScore 0) (curveScore T) := ⟨hz.trans_le h0, hlarge.le⟩
    obtain ⟨x, _, hx⟩ := intermediate_value_Icc hT hct.continuousOn hyIcc
    exact ⟨x, hx⟩

end

end MLResearch.GQADobrushinSinkAndQJL
