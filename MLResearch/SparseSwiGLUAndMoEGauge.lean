/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.ProjectionAlgebraAndGauges
import MLResearch.ProjectionGateAndRecurrenceCerts
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-!
# Certified sparse SwiGLU and mixture-of-experts gauges

All errors are in real arithmetic. The gate-first schedule evaluates the gate before
deciding which up rows and down columns to omit. A projection multiply-accumulate
counts as two FLOPs. Weight traffic counts one cold read of each stored weight.
-/

namespace MLResearch.SparseSwiGLUAndMoEGauge

open Finset Matrix
open GDNContractiveQuantAndDecay (sigmoid sigmoid_mem_unit)
open ProjectionAlgebraAndGauges (permMatrix)
open scoped RealInnerProductSpace

noncomputable section

/-! ## Scalar gate -/

/-- The sigmoid linear unit. -/
def silu (z : ℝ) : ℝ := z / (1 + Real.exp (-z))

/-- The derivative in terms of the gate probability. -/
def siluDeriv (z : ℝ) : ℝ := sigmoid z * (1 + z * (1 - sigmoid z))

private theorem silu_eq_mul (z : ℝ) : silu z = z * sigmoid z := by
  simp [silu, sigmoid, div_eq_mul_inv]

/-- SiLU contracts the absolute magnitude of a scalar. -/
theorem silu_abs_le (z : ℝ) : |silu z| ≤ |z| := by
  rw [silu_eq_mul, abs_mul, abs_of_pos (sigmoid_mem_unit z).1]
  exact mul_le_of_le_one_right (abs_nonneg _) (sigmoid_mem_unit z).2.le

/-- Both the gate and its derivative decay exponentially in the negative tail. -/
theorem silu_negative_tail {t : ℝ} (ht : 0 ≤ t) :
    |silu (-t)| ≤ t * Real.exp (-t) ∧ |siluDeriv (-t)| ≤ (1 + t) * Real.exp (-t) := by
  obtain ⟨hp, h1⟩ := sigmoid_mem_unit (-t)
  have htail : sigmoid (-t) ≤ Real.exp (-t) := by
    rw [sigmoid, neg_neg, Real.exp_neg, ← one_div]
    exact one_div_le_one_div_of_le (Real.exp_pos _) (by linarith)
  have hfactor : |1 + -t * (1 - sigmoid (-t))| ≤ 1 + t := by
    calc
      _ ≤ |(1 : ℝ)| + |-t * (1 - sigmoid (-t))| := abs_add_le ..
      _ ≤ 1 + t := by
        rw [abs_one, abs_mul, abs_neg, abs_of_nonneg ht, abs_of_nonneg (sub_nonneg.mpr h1.le)]
        gcongr
        exact mul_le_of_le_one_right ht (by linarith)
  rw [silu_eq_mul, abs_mul, abs_neg, abs_of_nonneg ht, abs_of_pos hp, siluDeriv, abs_mul,
    abs_of_pos hp, mul_comm (1 + t)]
  exact ⟨mul_le_mul_of_nonneg_left htail ht, mul_le_mul htail hfactor (abs_nonneg _) (by positivity)⟩

/-- A rational lower bound within one millionth of the global minimum. -/
theorem silu_rational_floor (z : ℝ) :
    -(278465 / 1000000 : ℝ) < silu z ∧ -(1 / 3 : ℝ) < silu z := by
  let r : ℝ := 278465 / 1000000
  have hr : 0 < r := by norm_num [r]
  have hseries := Real.sum_le_exp_of_nonneg (x := 1 + r) (by positivity) 13
  have he : 1 < r * Real.exp (1 + r) := by
    apply lt_of_lt_of_le _ (mul_le_mul_of_nonneg_left hseries hr.le)
    norm_num [r, sum_range_succ, Nat.factorial_succ]
  have ht := Real.add_one_le_exp (-z - (1 + r))
  have h := mul_lt_mul_of_pos_right he (Real.exp_pos (-z - (1 + r)))
  rw [mul_assoc, ← Real.exp_add, show 1 + r + (-z - (1 + r)) = -z by ring] at h
  have hfloor : -r < silu z := by
    rw [silu, lt_div_iff₀ (by positivity)]
    linarith
  exact ⟨hfloor, lt_trans (by norm_num [r]) hfloor⟩

/-- The analytic derivative agrees everywhere with the sigmoid expression. -/
theorem hasDerivAt_silu (z : ℝ) : HasDerivAt silu (siluDeriv z) z := by
  have h := (hasDerivAt_id z).div (((hasDerivAt_id z).neg.exp).const_add 1)
    (by dsimp; positivity)
  convert h using 1
  · rfl
  · dsimp [siluDeriv, sigmoid]
    field_simp
    ring

/-- Reflection of the derivative about the origin. -/
theorem silu_deriv_neg (z : ℝ) : siluDeriv (-z) = 1 - siluDeriv z := by
  have h : sigmoid (-z) = 1 - sigmoid z := by
    rw [sigmoid, neg_neg, sigmoid, Real.exp_neg]
    field_simp
    ring
  rw [siluDeriv, h, siluDeriv]
  ring

private theorem exp_witness_interval :
    11 < Real.exp (24 / 10) ∧ Real.exp (24 / 10) < 111 / 10 := by
  constructor
  · apply lt_of_lt_of_le _ (Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 24 / 10) 10)
    norm_num [sum_range_succ, Nat.factorial_succ]
  · have hu : Real.exp (4 / 5) ≤ 2227 / 1000 :=
      (Real.exp_bound' (x := 4 / 5) (by norm_num) (by norm_num) (n := 6) (by decide)).trans
        (by norm_num [sum_range_succ, Nat.factorial_succ])
    rw [show (24 / 10 : ℝ) = (3 : ℕ) * (4 / 5 : ℝ) by norm_num, Real.exp_nat_mul]
    exact (pow_le_pow_left₀ (Real.exp_pos _).le hu 3).trans_lt (by norm_num)

private theorem silu_deriv_ratio (z : ℝ) :
    siluDeriv z = Real.exp z * (1 + Real.exp z + z) / (1 + Real.exp z) ^ 2 := by
  rw [siluDeriv, sigmoid, Real.exp_neg]
  field_simp
  ring

/-- The tangent lines for exp at ±log 11 give a uniform strict derivative bound. -/
theorem silu_deriv_abs_lt (z : ℝ) : |siluDeriv z| < 11 / 10 := by
  have upper (x : ℝ) : siluDeriv x < 11 / 10 := by
    have hlog := (Real.log_lt_iff_lt_exp (by norm_num : (0 : ℝ) < 11)).mpr exp_witness_interval.1
    have h₁ := Real.add_one_le_exp (x - Real.log 11)
    have h₂ := Real.add_one_le_exp (Real.log 11 - x)
    rw [Real.exp_sub, Real.exp_log (by norm_num)] at h₁ h₂
    have ht : 10 * x < Real.exp x + 12 + 11 / Real.exp x := by linarith
    have hp := Real.exp_pos x
    have hm := mul_lt_mul_of_pos_right ht hp
    rw [add_mul, div_mul_cancel₀ _ hp.ne'] at hm
    rw [silu_deriv_ratio, div_lt_iff₀ (by positivity)]
    linarith
  have h := upper (-z)
  rw [silu_deriv_neg] at h
  exact abs_lt.mpr ⟨by linarith, upper z⟩

/-- The global two-input estimate follows by the mean value theorem. -/
theorem silu_lipschitz (x y : ℝ) : |silu x - silu y| ≤ 11 / 10 * |x - y| := by
  apply (convex_univ : Convex ℝ (Set.univ : Set ℝ)).norm_image_sub_le_of_norm_deriv_le
    (fun z _ => (hasDerivAt_silu z).differentiableAt) _ (Set.mem_univ y) (Set.mem_univ x)
  intro z _
  rw [(hasDerivAt_silu z).deriv, Real.norm_eq_abs]
  exact (silu_deriv_abs_lt z).le

/-- At 2.4 the derivative already exceeds the proposed bound involving exp 1. -/
theorem silu_deriv_lower_witness :
    1099 / 1000 < siluDeriv (24 / 10) ∧ 1 + 1 / (4 * Real.exp 1) < 1099 / 1000 := by
  obtain ⟨hl, hu⟩ := exp_witness_interval
  constructor
  · rw [silu_deriv_ratio, lt_div_iff₀ (by positivity)]
    nlinarith only [hl, hu, mul_nonneg (sub_nonneg.mpr hl.le) (sub_nonneg.mpr hu.le)]
  · have he := Real.sum_le_exp_of_nonneg (x := 1) (by norm_num) 4
    norm_num [sum_range_succ, Nat.factorial_succ] at he
    have : 1 / (4 * Real.exp 1) < 99 / 1000 := (div_lt_iff₀ (by positivity)).mpr (by linarith)
    linarith

/-! ## Gate-first omission -/

variable {ι V X : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
variable [NormedAddCommGroup X] [InnerProductSpace ℝ X]

/-- A single omitted neuron, in any real normed output space. -/
theorem neuron_omission_le (α g u U : ℝ) (d : V) (hu : |u| ≤ U) :
    ‖(α * silu g * u) • d‖ ≤ |α| * |silu g| * U * ‖d‖ := by
  rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_mul]
  gcongr

/-- Take the index to be an expert-neuron pair and α to be its expert's weight.
Euclidean output gives the L₂ certificate and ordinary finite real functions give L∞. -/
theorem budgeted_omission_le [DecidableEq ι] (T S : Finset ι) (hS : S ⊆ T)
    (α g u U : ι → ℝ) (d : ι → V) (hu : ∀ i ∈ S, |u i| ≤ U i) :
    let term := fun i => (α i * silu (g i) * u i) • d i
    ‖(∑ i ∈ T, term i) - ∑ i ∈ T \ S, term i‖ ≤
      ∑ i ∈ S, |α i| * |silu (g i)| * U i * ‖d i‖ := by
  intro term
  rw [← sum_sdiff hS (f := term), add_sub_cancel_left]
  exact (norm_sum_le ..).trans (sum_le_sum fun i hi => neuron_omission_le _ _ _ _ _ (hu i hi))

/-- The raw Cauchy–Schwarz and mean-shifted up-dot estimates may be intersected. -/
theorem up_dot_mean_split (w x x₀ : X) :
    |⟪w, x⟫| ≤ min (‖w‖ * ‖x‖) (|⟪w, x₀⟫| + ‖w‖ * ‖x - x₀‖) := by
  refine le_min (abs_real_inner_le_norm ..) ?_
  calc
    _ = |⟪w, x₀⟫ + ⟪w, x - x₀⟫| := by rw [← inner_add_right, add_sub_cancel]
    _ ≤ _ := (abs_add_le ..).trans (add_le_add_right (abs_real_inner_le_norm ..) _)

/-- Projected and residual dots add exactly since the mixed inner products vanish. -/
theorem up_dot_orthogonal_split (K : Submodule ℝ X) [K.HasOrthogonalProjection] (w x : X) :
    let P := K.starProjection
    |⟪w, x⟫| ≤ min (‖w‖ * ‖x‖)
      (|⟪P w, P x⟫| + ‖w - P w‖ * ‖x - P x‖) := by
  intro P
  have hw := K.starProjection_inner_eq_zero w (P x) (K.starProjection_apply_mem x)
  have hx := K.starProjection_inner_eq_zero x (P w) (K.starProjection_apply_mem w)
  rw [real_inner_comm] at hx
  refine le_min (abs_real_inner_le_norm ..) ?_
  calc
    _ = |⟪P w, P x⟫ + ⟪w - P w, x - P x⟫| := by
      congr 1
      change ⟪w - P w, P x⟫ = 0 at hw
      change ⟪P w, x - P x⟫ = 0 at hx
      rw [inner_sub_left] at hw
      rw [inner_sub_right] at hx
      simp only [inner_sub_left, inner_sub_right]
      linarith
    _ ≤ _ := (abs_add_le ..).trans (add_le_add_right (abs_real_inner_le_norm ..) _)

/-- A single set of complete 32-lane blocks can be dropped throughout a prefill tile
when its total charge fits each consuming row's budget. -/
theorem shared_k32_tile_omission [DecidableEq ι] {B : ℕ} (blocks dropped : Finset ι)
    (hs : dropped ⊆ blocks) (α g u U : Fin B → ι × Fin 32 → ℝ) (d : ι × Fin 32 → V)
    (ε : Fin B → ℝ) (hu : ∀ b i, i.1 ∈ dropped → |u b i| ≤ U b i)
    (hbudget : ∀ b, ∑ i ∈ dropped ×ˢ (univ : Finset (Fin 32)),
      |α b i| * |silu (g b i)| * U b i * ‖d i‖ ≤ ε b) :
    let T := blocks ×ˢ (univ : Finset (Fin 32))
    let S := dropped ×ˢ (univ : Finset (Fin 32))
    let term := fun b i => (α b i * silu (g b i) * u b i) • d i
    ∀ b, ‖(∑ i ∈ T, term b i) - ∑ i ∈ T \ S, term b i‖ ≤ ε b := by
  intro T S _ b
  exact (budgeted_omission_le T S (product_subset_product_left hs) (α b) (g b) (u b) (U b) d
    (fun i hi => hu b i (mem_product.mp hi).1)).trans (hbudget b)

/-- Keeping the full gate and shortening both other projections saves exactly four
FLOPs per omitted lane, input coordinate and tile row. Full omission attains two thirds. -/
theorem k32_projection_flops (B H k F J : ℕ) (hfit : 32 * J ≤ k * F) :
    let dense := 6 * B * H * (k * F)
    let gated := 2 * B * H * (k * F) + 4 * B * H * (k * F - 32 * J)
    dense - gated = 4 * B * H * (32 * J) ∧
      (4 * B * H * (32 * J) : ℝ) ≤ 2 / 3 * dense ∧
      (4 * B * H * (k * F) : ℝ) = 2 / 3 * dense := by
  dsimp only
  constructor
  · have he := Nat.sub_add_cancel hfit
    apply Nat.sub_eq_of_eq_add
    calc
      _ = 2 * B * H * (k * F) + 4 * B * H * (k * F) := by ring
      _ = _ := by nth_rw 2 [← he]; ring
  · push_cast
    have h : (32 * J : ℝ) ≤ k * F := by exact_mod_cast hfit
    constructor
    · calc
        _ ≤ (4 * B * H * (k * F) : ℝ) := by gcongr
        _ = _ := by ring
    · ring

/-- A scalar magnitude threshold of 0.01 can drop more than 2²⁹ of output
at unit input and route weight. The up and down weights are both 2²⁰. -/
theorem magnitude_threshold_counterexample :
    let g := (2 : ℝ) ^ (-10 : ℤ)
    let up := (2 : ℝ) ^ 20
    let down := (2 : ℝ) ^ 20
    0 < silu g ∧ silu g < 1 / 100 ∧ 2 ^ 29 < |1 * down * silu g * (up * 1)| := by
  intro g up down
  have hg : 0 < g := by norm_num [g]
  have hs : 0 < silu g := div_pos hg (by positivity)
  have hp : 1 / 2 < sigmoid g := by
    rw [show (1 / 2 : ℝ) = sigmoid 0 by norm_num [sigmoid]]
    exact ProjectionGateAndRecurrenceCerts.sigmoid_strict_mono hg
  have hlarge : 1 / 2048 < silu g := by
    rw [silu_eq_mul]
    exact lt_of_le_of_lt (by norm_num [g]) (mul_lt_mul_of_pos_left hp hg)
  refine ⟨hs, (le_abs_self _).trans_lt ((silu_abs_le _).trans_lt (by norm_num [g])), ?_⟩
  rw [abs_of_pos (by dsimp [up, down]; positivity)]
  norm_num [down, up]
  linarith

/-! ## Folded permutation and scale gauges -/

variable {F H O : ℕ}

private theorem perm_mul_vec (π : Equiv.Perm (Fin F)) (v : Fin F → ℝ) (i : Fin F) :
    (permMatrix π *ᵥ v) i = v (π.symm i) := by
  simp [permMatrix, mulVec, dotProduct, ← π.symm_apply_eq, ite_mul]

private theorem transpose_perm_mul_vec (π : Equiv.Perm (Fin F)) (v : Fin F → ℝ) (i : Fin F) :
    ((permMatrix π)ᵀ *ᵥ v) i = v (π i) := by
  simp [permMatrix, mulVec, dotProduct, ite_mul]

/-- Folding the three changes into the stored matrices preserves the entire expert output. -/
theorem swiglu_gauge_invariance (π : Equiv.Perm (Fin F)) (d : Fin F → ℝ) (hd : ∀ i, d i ≠ 0)
    (G U : Matrix (Fin F) (Fin H) ℝ) (A : Matrix (Fin O) (Fin F) ℝ) (x : Fin H → ℝ) :
    let P := permMatrix π
    let D := diagonal d
    let Di := diagonal fun i => (d i)⁻¹
    (A * Pᵀ * Di) *ᵥ ((silu ∘ ((P * G) *ᵥ x)) * ((D * P * U) *ᵥ x)) =
      A *ᵥ ((silu ∘ (G *ᵥ x)) * (U *ᵥ x)) := by
  dsimp only
  simp only [← mulVec_mulVec]
  apply congrArg (A *ᵥ ·)
  funext i
  simp only [transpose_perm_mul_vec, mulVec_diagonal, Pi.mul_apply, Function.comp_apply,
    perm_mul_vec, Equiv.symm_apply_apply]
  field_simp [hd]

/-- Scaling the up radius and inversely scaling the down column preserves each charge. -/
theorem diagonal_equalization_charge (α g U d : ℝ) (hd : d ≠ 0) (a : V) :
    |α| * |silu g| * (|d| * U) * ‖d⁻¹ • a‖ = |α| * |silu g| * U * ‖a‖ := by
  rw [norm_smul, Real.norm_eq_abs, abs_inv]
  field_simp

private theorem silu_one_ne_zero : silu 1 ≠ 0 := by
  rw [silu_eq_mul, one_mul]
  exact (sigmoid_mem_unit 1).1.ne'

private theorem silu_separates {i j : Fin F} (hij : i ≠ j) :
    ∃ g : Fin F → ℝ, silu (g i) ≠ silu (g j) := by
  refine ⟨Pi.single i 1, ?_⟩
  simpa [Pi.single_eq_of_ne hij.symm, show silu 0 = 0 by simp [silu]] using silu_one_ne_zero

/-- The centralizer of all attainable SiLU gate diagonals is precisely the diagonal algebra. -/
theorem silu_diagonal_centralizer (R : Matrix (Fin F) (Fin F) ℝ) :
    (∀ g : Fin F → ℝ, diagonal (silu ∘ g) * R = R * diagonal (silu ∘ g)) ↔
      ∀ i j, i ≠ j → R i j = 0 := by
  let gates := Set.range (fun g : Fin F → ℝ => silu ∘ g)
  have sep (i j : Fin F) (hij : i ≠ j) : ∃ g ∈ gates, g i ≠ g j := by
    obtain ⟨g, hg⟩ := silu_separates hij
    exact ⟨_, ⟨g, rfl⟩, hg⟩
  simpa [gates] using ProjectionAlgebraAndGauges.diagonal_gate_centralizer R gates sep

/-- Allowing new gate logits gives exactly the invertible monomial changes of basis. -/
theorem silu_monomial_normalizer (R S : Matrix (Fin F) (Fin F) ℝ) (hinv : R * S = 1) :
    (∀ g : Fin F → ℝ, ∃ g' : Fin F → ℝ, R * diagonal (silu ∘ g) = diagonal (silu ∘ g') * R) ↔
      ∃ (π : Equiv.Perm (Fin F)) (d : Fin F → ℝ), (∀ i, d i ≠ 0) ∧ R = diagonal d * permMatrix π := by
  constructor
  · intro transport
    apply (ProjectionAlgebraAndGauges.diagonal_gate_normalizer R S hinv).mp
    have live (i : Fin F) : ∃ j, R i j ≠ 0 := by
      by_contra! hz
      have he := congrFun (congrFun hinv i) i
      simp [mul_apply, hz] at he
    choose f hf using live
    have unique (i j : Fin F) (hj : R i j ≠ 0) : j = f i := by
      by_contra hne
      obtain ⟨g, hdiff⟩ := silu_separates hne
      obtain ⟨g', he⟩ := transport g
      have entry (k : Fin F) (hk : R i k ≠ 0) : silu (g k) = silu (g' i) := by
        have h := congrFun (congrFun he i) k
        rw [mul_diagonal, diagonal_mul, mul_comm (R i k)] at h
        exact mul_right_cancel₀ hk h
      exact hdiff ((entry j hj).trans (entry _ (hf i)).symm)
    intro g
    refine ⟨g ∘ f, ?_⟩
    ext i j
    by_cases hz : R i j = 0
    · simp [mul_diagonal, diagonal_mul, hz]
    · simp [mul_diagonal, diagonal_mul, unique i j hz, mul_comm]
  · rintro ⟨π, d, _, rfl⟩ g
    exact ⟨g ∘ π.symm, ProjectionAlgebraAndGauges.monomial_gate_transport π d (silu ∘ g)⟩

/-- Even unrestricted replacement gate logits cannot transport this two-channel Hadamard. -/
theorem hadamard_silu_obstruction (g' : Fin 2 → ℝ) :
    let M : Matrix (Fin 2) (Fin 2) ℝ := !![1, 1; 1, -1]
    M * diagonal (silu ∘ ![1, 0]) ≠ diagonal (silu ∘ g') * M := by
  intro M he
  have h₀ := congrFun (congrFun he 0) 0
  have h₁ := congrFun (congrFun he 0) 1
  simp [mul_diagonal, diagonal_mul, M, show silu 0 = 0 by simp [silu]] at h₀ h₁
  exact silu_one_ne_zero (h₀.trans h₁.symm)

/-! ## Whole experts -/

open WithLp (toLp)
open scoped Matrix.Norms.L2Operator

/-- Column-vector convention, with the Euclidean norm on the output coordinates. -/
def expertOutput (G U : Matrix (Fin F) (Fin H) ℝ) (A : Matrix (Fin O) (Fin F) ℝ)
    (x : EuclideanSpace ℝ (Fin H)) : EuclideanSpace ℝ (Fin O) :=
  toLp 2 (A *ᵥ ((silu ∘ (G *ᵥ x)) * (U *ᵥ x)))

/-- The Euclidean norm of the gated coordinate product is at most the product of lengths. -/
theorem gated_product_norm_le (g u : EuclideanSpace ℝ (Fin F)) :
    ‖toLp 2 (fun i => silu (g i) * u i)‖ ≤ ‖g‖ * ‖u‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (by positivity)).mp
  rw [EuclideanSpace.norm_sq_eq, mul_pow, EuclideanSpace.norm_sq_eq g, sum_mul]
  apply sum_le_sum
  intro i _
  change ‖silu (g i) * u i‖ ^ 2 ≤ _
  rw [Real.norm_eq_abs, abs_mul, mul_pow]
  exact mul_le_mul (pow_le_pow_left₀ (abs_nonneg _) (silu_abs_le _) 2)
    (pow_le_pow_left₀ (norm_nonneg _) (PiLp.norm_apply_le u i) 2) (sq_nonneg _) (sq_nonneg _)

/-- All three matrix norms are Euclidean operator norms and can be computed offline. -/
theorem whole_expert_operator_le (G U : Matrix (Fin F) (Fin H) ℝ)
    (A : Matrix (Fin O) (Fin F) ℝ) (x : EuclideanSpace ℝ (Fin H)) :
    ‖expertOutput G U A x‖ ≤ ‖A‖ * ‖G‖ * ‖U‖ * ‖x‖ ^ 2 := by
  let g := toLp 2 (G *ᵥ x)
  let u := toLp 2 (U *ᵥ x)
  calc
    _ ≤ ‖A‖ * ‖toLp 2 (fun i => silu (g i) * u i)‖ := A.l2_opNorm_mulVec _
    _ ≤ ‖A‖ * (‖g‖ * ‖u‖) := by gcongr; exact gated_product_norm_le g u
    _ ≤ ‖A‖ * ((‖G‖ * ‖x‖) * (‖U‖ * ‖x‖)) := by
      gcongr
      · exact G.l2_opNorm_mulVec x
      · exact U.l2_opNorm_mulVec x
    _ = _ := by ring

private theorem row_dot_le (M : Matrix (Fin F) (Fin H) ℝ) (x : EuclideanSpace ℝ (Fin H))
    (i : Fin F) : |(M *ᵥ x) i| ≤ ‖toLp 2 (M i)‖ * ‖x‖ := by
  calc
    _ = |⟪toLp 2 (M i), x⟫| := by simp [PiLp.inner_apply, mulVec, dotProduct, mul_comm]
    _ ≤ _ := abs_real_inner_le_norm ..

/-- The column expansion gives a second offline coefficient using the Euclidean
lengths of the down columns and of the two corresponding input rows. -/
theorem whole_expert_neuron_sum_le (G U : Matrix (Fin F) (Fin H) ℝ)
    (A : Matrix (Fin O) (Fin F) ℝ) (x : EuclideanSpace ℝ (Fin H)) :
    ‖expertOutput G U A x‖ ≤ ‖x‖ ^ 2 *
      ∑ i, ‖toLp 2 (Aᵀ i)‖ * ‖toLp 2 (G i)‖ * ‖toLp 2 (U i)‖ := by
  let term (i : Fin F) := (silu ((G *ᵥ x) i) * (U *ᵥ x) i) • toLp 2 (Aᵀ i)
  have he : expertOutput G U A x = ∑ i, term i := by
    apply WithLp.ofLp_injective
    ext j
    simp [expertOutput, term, WithLp.ofLp_sum, mulVec, dotProduct, mul_comm]
  rw [he, mul_sum]
  apply (norm_sum_le ..).trans
  apply sum_le_sum
  intro i _
  calc
    ‖term i‖ = |silu ((G *ᵥ x) i)| * |(U *ᵥ x) i| * ‖toLp 2 (Aᵀ i)‖ := by
      simp only [term, norm_smul, Real.norm_eq_abs, abs_mul]
    _ ≤ (‖toLp 2 (G i)‖ * ‖x‖) * (‖toLp 2 (U i)‖ * ‖x‖) * ‖toLp 2 (Aᵀ i)‖ := by
      gcongr
      · exact (silu_abs_le _).trans (row_dot_le G x i)
      · exact row_dot_le U x i
    _ = _ := by ring

/-- A shared expert scales the smaller of the two offline estimates by its scalar gate. -/
theorem shared_expert_bound (G U : Matrix (Fin F) (Fin H) ℝ) (A : Matrix (Fin O) (Fin F) ℝ)
    (w x : EuclideanSpace ℝ (Fin H)) :
    let β := sigmoid ⟪w, x⟫
    ‖β • expertOutput G U A x‖ ≤ β * min (‖A‖ * ‖G‖ * ‖U‖ * ‖x‖ ^ 2)
      (‖x‖ ^ 2 * ∑ i, ‖toLp 2 (Aᵀ i)‖ * ‖toLp 2 (G i)‖ * ‖toLp 2 (U i)‖) := by
  intro β
  have hb : 0 < β := (sigmoid_mem_unit _).1
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos hb]
  exact mul_le_mul_of_nonneg_left
    (le_min (whole_expert_operator_le ..) (whole_expert_neuron_sum_le ..)) hb.le

/-! ## Renormalization and traffic -/

/-- Exact squared-error difference for any coefficient, including zero skipped mass. -/
theorem renormalization_error_difference (c : ℝ) (yK yS : X) :
    ‖c • yK - yS‖ ^ 2 - ‖-yS‖ ^ 2 = c ^ 2 * ‖yK‖ ^ 2 - 2 * c * ⟪yK, yS⟫ := by
  rw [norm_sub_sq_real, norm_neg, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs,
    real_inner_smul_left]
  ring

/-- Renormalization strictly improves the norm precisely above the alignment threshold.
At equality the two errors tie, and below it renormalization strictly worsens the error. -/
theorem renormalization_sign {q : ℝ} (hq : 0 < q) (h1 : q < 1) (yK yS : X) :
    let c := q / (1 - q)
    (‖c • yK - yS‖ < ‖-yS‖ ↔ c * ‖yK‖ ^ 2 < 2 * ⟪yK, yS⟫) ∧
    (‖c • yK - yS‖ = ‖-yS‖ ↔ c * ‖yK‖ ^ 2 = 2 * ⟪yK, yS⟫) ∧
    (‖-yS‖ < ‖c • yK - yS‖ ↔ 2 * ⟪yK, yS⟫ < c * ‖yK‖ ^ 2) := by
  intro c
  have hc : 0 < c := div_pos hq (sub_pos.mpr h1)
  have h := renormalization_error_difference c yK yS
  have hn := norm_nonneg (c • yK - yS)
  have hs := norm_nonneg (-yS)
  rw [← sq_lt_sq₀ hn hs, ← sq_eq_sq₀ hn hs, ← sq_lt_sq₀ hs hn]
  constructor
  · conv_rhs => rw [← mul_lt_mul_iff_right₀ hc]
    constructor <;> intro hsign <;> linarith only [h, hsign]
  constructor
  · conv_rhs => rw [← mul_right_inj' hc.ne']
    constructor <;> intro hsign <;> linarith only [h, hsign]
  · conv_rhs => rw [← mul_lt_mul_iff_right₀ hc]
    constructor <;> intro hsign <;> linarith only [h, hsign]

/-- At one quarter skipped mass, the orthogonal example changes squared error from
one to two, while identical expert outputs change it from one to zero. -/
theorem renormalization_quarter_witnesses :
    let q : ℝ := 1 / 4
    let c := q / (1 - q)
    let e₁ : EuclideanSpace ℝ (Fin 2) := toLp 2 ![1, 0]
    let e₂ : EuclideanSpace ℝ (Fin 2) := toLp 2 ![0, 1]
    let yK := (3 : ℝ) • e₁
    ‖-e₂‖ ^ 2 = 1 ∧ ‖c • yK - e₂‖ ^ 2 = 2 ∧ ‖-e₁‖ ^ 2 = 1 ∧ ‖c • yK - e₁‖ ^ 2 = 0 := by
  norm_num [EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two]

/-- Under the cold-weight model, a packed INT4 gate plus one FP32 scale per 32
weights costs 5/8 byte per weight. Both measured skip fractions fall below crossover. -/
theorem int4_gate_traffic_cutoff (F H : ℕ) (hF : 0 < F) (hH : 0 < H) (p : ℝ) :
    (5 * F * H / 8 < 12 * p * F * H ↔ 5 / 96 < p) ∧
      (350 / 10000 : ℝ) < 5 / 96 ∧ (67 / 10000 : ℝ) < 5 / 96 := by
  have h : (0 : ℝ) < F * H := by positivity
  refine ⟨?_, by norm_num, by norm_num⟩
  calc
    _ ↔ (5 / 8 : ℝ) * (F * H) < (12 * p) * (F * H) := by ring_nf
    _ ↔ _ := (mul_lt_mul_iff_left₀ h).trans (by constructor <;> intro hp <;> linarith)

end

end MLResearch.SparseSwiGLUAndMoEGauge
