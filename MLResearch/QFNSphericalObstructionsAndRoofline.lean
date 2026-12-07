/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-! # Geometric certificate failures and the recalibrated two-stage roofline

A failed sufficient certificate forces replay under that policy. Stage times use decimal
milliseconds for twelve layers and 512 late-prefill rows. Scenarios are conditional.
-/

namespace MLResearch.QFNSphericalObstructionsAndRoofline

open Finset

/-- Any coordinate subset can align its entire box half-width with the query signs. -/
theorem box_penalty {ι : Type*} (S : Finset ι) (q r : ι → ℝ) {q₀ r₀ : ℝ}
    (hq : ∀ i ∈ S, |q i| = q₀) (hr : ∀ i ∈ S, r₀ ≤ r i) :
    S.card*q₀*r₀ ≤ ∑ i ∈ S, |q i| * r i := by
  calc
    _ = ∑ _i ∈ S, q₀*r₀ := by simp [mul_assoc]
    _ ≤ _ := sum_le_sum fun i hi => by
      rw [← hq i hi]
      exact mul_le_mul_of_nonneg_left (hr i hi) (abs_nonneg _)

/-- Euclidean norm of an equal-magnitude query. -/
theorem flat_query_norm {d : ℕ} (q : Fin d → ℝ) {q₀ : ℝ} (h0 : 0 ≤ q₀)
    (h : ∀ i, |q i| = q₀) : Real.sqrt (∑ i, (q i)^2) = Real.sqrt d*q₀ := by
  have hs i : (q i)^2 = q₀^2 := by rw [← h i, sq_abs]
  simp_rw [hs]
  simp [Real.sqrt_mul (Nat.cast_nonneg d), Real.sqrt_sq h0]

/-- Factor sqrt(d) relative to a ball of radius r₀ or an isotropic RMS projection. -/
theorem coherent_amplification {d : ℕ} (q : Fin d → ℝ) {q₀ : ℝ} (r₀ : ℝ)
    (h0 : 0 ≤ q₀) (h : ∀ i, |q i| = q₀) :
    (d : ℝ)*q₀*r₀ = Real.sqrt d * Real.sqrt (∑ i, (q i)^2) * r₀ := by
  rw [flat_query_norm q h0 h, ← mul_assoc, Real.mul_self_sqrt (Nat.cast_nonneg d)]

/-- A box corner at d=64 disproves an extra sqrt(d) against the circumscribing ball. -/
theorem ball_counterexample :
    (64 : ℝ) = Real.sqrt 64 * Real.sqrt 64 ∧ (64 : ℝ) < Real.sqrt 64 * Real.sqrt 64 * Real.sqrt 64 := by
  norm_num

/-- Removing rotary coordinates or relabeling clusters preserves the width hypothesis. -/
theorem cluster_subspace {ι κ : Type*} (S : Finset ι) (q : ι → ℝ) (width : κ → ι → ℝ)
    {q₀ r₀ : ℝ} (hq : ∀ i ∈ S, |q i| = q₀) (hr : ∀ c i, i ∈ S → r₀ ≤ width c i) (c : κ) :
    S.card*q₀*r₀ ≤ ∑ i ∈ S, |q i| * width c i := box_penalty S q _ hq (hr c)

/-- Exact NoPE factor and rational enclosure of the 128-dimensional factor. -/
theorem dimension_factors : Real.sqrt 64 = 8 ∧ 11.31 < Real.sqrt 128 ∧ Real.sqrt 128 < 11.32 := by
  constructor
  · norm_num
  constructor
  · exact (Real.lt_sqrt (by norm_num)).2 (by norm_num)
  · exact (Real.sqrt_lt' (by norm_num)).2 (by norm_num)

/-- Participation ratio of a finite covariance spectrum. -/
noncomputable def pr {ι : Type*} (A : Finset ι) (v : ι → ℝ) :=
  (∑ i ∈ A, v i)^2 / ∑ i ∈ A, (v i)^2

/-- Cauchy–Schwarz on any k eigenvalues, in particular the largest k. -/
theorem pr_energy {ι : Type*} (S A : Finset ι) (v : ι → ℝ) (hS : S ⊆ A)
    (ht : 0 < ∑ i ∈ A, v i) (hv : 0 < ∑ i ∈ A, (v i)^2) :
    ∑ i ∈ S, v i ≤ Real.sqrt (S.card/pr A v) * ∑ i ∈ A, v i := by
  have hcs := sum_mul_sq_le_sq_mul_sq S (fun _ => (1 : ℝ)) v
  simp only [one_mul, one_pow, sum_const, nsmul_eq_mul, mul_one] at hcs
  have hsq := sum_le_sum_of_subset_of_nonneg hS (fun i _ _ => sq_nonneg (v i))
  have hbound := hcs.trans (mul_le_mul_of_nonneg_left hsq (Nat.cast_nonneg S.card))
  have hp : 0 ≤ (S.card : ℝ)/pr A v := by unfold pr; positivity
  have he : (Real.sqrt (S.card/pr A v) * ∑ i ∈ A, v i)^2 = S.card * ∑ i ∈ A, (v i)^2 := by
    rw [mul_pow, Real.sq_sqrt hp, pr]
    field_simp
  exact le_of_pow_le_pow_left₀ (by decide : 2 ≠ 0) (by positivity) (by rw [he]; exact hbound)

/-- Residual fraction forced by the participation ratio. -/
theorem residual_floor {ι : Type*} (S A : Finset ι) (v : ι → ℝ) (hS : S ⊆ A)
    (ht : 0 < ∑ i ∈ A, v i) (hv : 0 < ∑ i ∈ A, (v i)^2) :
    1-Real.sqrt (S.card/pr A v) ≤ 1-(∑ i ∈ S, v i)/(∑ i ∈ A, v i) :=
  sub_le_sub_left ((div_le_iff₀ ht).2 (pr_energy S A v hS ht hv)) 1

/-- On the positive flat support the PR equals its size and k active entries capture exactly k/r. -/
theorem flat_pr {ι : Type*} (S A : Finset ι) (hS : S ⊆ A) (ha : A.Nonempty)
    (v : ι → ℝ) {c : ℝ} (hc : 0 < c) (h : ∀ i ∈ A, v i = c) :
    pr A v = A.card ∧ (∑ i ∈ S, v i) = (S.card/pr A v)*(∑ i ∈ A, v i) := by
  have hA : (A.card : ℝ) ≠ 0 := by exact_mod_cast ha.card_pos.ne'
  have ht : (∑ i ∈ A, v i) = A.card*c := by rw [sum_congr rfl h]; simp
  have hv : (∑ i ∈ A, (v i)^2) = A.card*c^2 := by
    rw [sum_congr rfl fun i hi => congrArg (·^2) (h i hi)]; simp
  have hp : pr A v = A.card := by rw [pr, ht, hv]; field_simp
  refine ⟨hp, ?_⟩
  rw [hp, ht, sum_congr rfl fun i hi => h i (hS hi)]
  simp
  field_simp

/-- Rounded PR endpoints constrain top-16 energy less tightly than the flat model. -/
theorem rank16_calibration :
    Real.sqrt (16/45) < 0.597 ∧ Real.sqrt (16/84) < 0.437 ∧
      (16/45 : ℚ) < 0.356 ∧ (16/84 : ℚ) = 4/21 := by
  refine ⟨(Real.sqrt_lt' (by norm_num)).2 (by norm_num), (Real.sqrt_lt' (by norm_num)).2 (by norm_num), ?_⟩
  norm_num

private theorem sinh_mono {x y : ℝ} (h : x ≤ y) : Real.sinh x ≤ Real.sinh y := by
  rw [Real.sinh_eq, Real.sinh_eq]
  linarith [Real.exp_le_exp.mpr h, Real.exp_le_exp.mpr (neg_le_neg h)]

/-- No block passes a secant budget when the minimum radius already exceeds it. -/
theorem sinh_replay {ι : Type*} (blocks : Finset ι) (ρ : ι → ℝ) {ρ₀ D ε : ℝ} (hd : 0 ≤ D)
    (hr : ∀ i ∈ blocks, ρ₀ ≤ ρ i) (h : ε < D*Real.sinh ρ₀) :
    ∀ i ∈ blocks, ¬ D*Real.sinh (ρ i) ≤ ε := fun i hi =>
  not_le_of_gt (h.trans_le (mul_le_mul_of_nonneg_left (sinh_mono (hr i hi)) hd))

/-- The symmetric partition-mass certificate has the analogous zero-acceptance threshold. -/
theorem cosh_replay {ι : Type*} (blocks : Finset ι) (ρ : ι → ℝ) {ρ₀ ε : ℝ} (h0 : 0 ≤ ρ₀)
    (hr : ∀ i ∈ blocks, ρ₀ ≤ ρ i) (h : ε < Real.cosh ρ₀-1) :
    ∀ i ∈ blocks, ¬ Real.cosh (ρ i)-1 ≤ ε := by
  intro i hi
  have hxy := Real.exp_le_exp.mpr (hr i hi)
  have hx := Real.one_le_exp_iff.mpr h0
  have hy := hx.trans hxy
  have hprod := mul_nonneg (sub_nonneg.mpr hxy) (sub_nonneg.mpr (one_le_mul_of_one_le_of_one_le hx hy))
  have hc : Real.cosh ρ₀ ≤ Real.cosh (ρ i) := by
    rw [Real.cosh_eq, Real.cosh_eq, Real.exp_neg, Real.exp_neg]
    field_simp
    nlinarith
  linarith

/-- A rational lower certificate for cosh 16. -/
theorem cosh_sixteen : 4000000 < Real.cosh 16 := by
  have h := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 2.71)
    (show (2.71 : ℝ) ≤ Real.exp 1 by linarith [Real.exp_one_gt_d9]) 16
  rw [← Real.exp_nat_mul] at h
  norm_num at h
  rw [Real.cosh_eq]
  linarith [Real.exp_pos (-16)]

/-- Square both sides and bound exp 9 by a rational ninth power. -/
theorem perp_distortion : 90 < Real.exp 4.5 := by
  have h := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 2.71828)
    (show (2.71828 : ℝ) ≤ Real.exp 1 by linarith [Real.exp_one_gt_d9]) 9
  rw [← Real.exp_nat_mul] at h
  norm_num at h
  have he : Real.exp 9 = Real.exp 4.5 ^ 2 := by rw [sq, ← Real.exp_add]; norm_num
  rw [he] at h
  nlinarith [Real.exp_pos 4.5]

/-- Even the small end of the rounded Whitney radius fails the linear lower test. -/
theorem whitney_replay {D g : ℝ} (hd : 2.25 ≤ D) (hg : 1.87 ≤ g) :
    0.001 < D*Real.sinh g := by
  have hs : 0.93 ≤ Real.sinh g := by
    rw [Real.sinh_eq]
    linarith [Real.add_one_le_exp g, Real.exp_le_one_iff.mpr (show -g ≤ 0 by linarith)]
  have h := mul_le_mul hd hs (by norm_num) (by linarith)
  linarith

/-- Removing m active modes from r equal nonzero modes removes exactly m/r of the energy. -/
theorem flat_peeling {r : ℕ} (m : Fin (r+1)) (c : ℝ) (hc : 0 < c) (hr : 0 < r) :
    ((m : ℕ)*c)/(r*c) = (m : ℕ)/(r : ℝ) := by
  have h : (r : ℝ) ≠ 0 := by exact_mod_cast hr.ne'
  field_simp

/-- Rounded PR-84 flat-spectrum example for four directions. -/
theorem peel_four : (4/84 : ℚ) = 1/21 ∧ (4/84 : ℚ) < 0.048 := by norm_num

/-- Rényi half-entropy certificate test for positive k and positive value diameter. -/
theorem entropy_vacuity {k D ε H : ℝ} (hk : 0 < k) (hd : 0 < D) :
    4*k*ε/D < Real.exp H ↔ ε/D < Real.exp H/(4*k) := by
  rw [div_lt_iff₀ hd, lt_div_iff₀ (by positivity : 0 < 4*k)]
  field_simp

/-- Rounded 16K entropy endpoints, retaining precision at both ends. -/
theorem entropy_endpoints : (0.139 : ℚ) < 1143/(4*2048) ∧ (2246/(4*2048) : ℚ) < 0.275 ∧
    (0.001/2.25 : ℚ) < 1143/(4*2048) := by norm_num

/-- Two sequential stage times, normalized to their original component sum. -/
def speed (index fa fi fv : ℚ) := (index+fa)/(index*fi+fa*fv)

/-- Late 16K component sums in milliseconds. -/
theorem baseline16 : (8.43+18.26 : ℚ) = 26.69 ∧ (8.43+46.14 : ℚ) = 54.57 := by norm_num

/-- At 64K the reported TP1 total is 0.01 ms below the sum of the printed components. -/
theorem baseline64 : (22.64+19.95 : ℚ) = 42.59 ∧ (22.64+47.68 : ℚ) = 70.32 ∧
    (22.64+47.68-70.31 : ℚ) = 0.01 := by norm_num

/-- Four times the indexer cost with the same sparse FA2 component. -/
theorem projection262 : (4*22.64 : ℚ) = 90.56 ∧ (90.56+19.95 : ℚ) = 110.51 ∧
    (90.56+47.68 : ℚ) = 138.24 := by norm_num

/-- A target gain is attained exactly when the weighted sum of stage fractions fits its budget. -/
theorem stacked_target {i f fi fv target : ℚ} (hp : 0 < i*fi+f*fv) :
    target ≤ speed i f fi fv ↔ target*(i*fi+f*fv) ≤ i+f := le_div_iff₀ hp

/-- Conditional 16K gains with aligned screen, one-quarter ambiguous union, effective 4x KV stage. -/
theorem stacked16 : (136/512+1/4 : ℚ) = 33/64 ∧ speed 8.43 18.26 (33/64) (1/4) = 10048/3355 ∧
    speed 8.43 46.14 (33/64) (1/4) = 6848/1993 := by norm_num [speed]

/-- Same hypotheses, 64K component sums. -/
theorem stacked64 : speed 22.64 19.95 (33/64) (1/4) = 34072/13329 ∧
    speed 22.64 47.68 (33/64) (1/4) = 56256/18875 ∧
    speed 22.64 19.95 0 1 = 4259/1995 ∧ speed 22.64 19.95 1 0 = 4259/2264 ∧
    speed 22.64 47.68 0 1 = 879/596 ∧ speed 22.64 47.68 1 0 = 879/283 := by norm_num [speed]

/-- Same hypotheses, 262K extrapolation. -/
theorem stacked262 : speed 90.56 19.95 (33/64) (1/4) = 44204/20673 ∧
    speed 90.56 47.68 (33/64) (1/4) = 27648/11723 := by norm_num [speed]

/-- Eliminating either stage gives the single-stage ceiling, attained at zero remaining fraction. -/
theorem amdahl_limits {i f t : ℚ} (hi : 0 < i) (hf : 0 < f) (ht : 0 ≤ t) :
    speed i f t 1 ≤ (i+f)/f ∧ speed i f 1 t ≤ (i+f)/i ∧
    speed i f 0 1 = (i+f)/f ∧ speed i f 1 0 = (i+f)/i := by
  simp only [speed, mul_one, mul_zero, zero_add, add_zero, and_true]
  constructor <;> apply div_le_div_of_nonneg_left (by positivity) (by positivity) <;> nlinarith

/-- Per-pool dense/screen+refine time ratio at Bq=32. BW in GB/s, FP32 rate in TF/s.
Assume a fourfold packed-dot instruction rate, a=1/10 and u=1/4; both stages pay their own ridge. -/
def tileGain (bw rate : ℚ) :=
  max (512/bw) (32768/(1000*rate)) /
    (max (136/bw) (8192/(1000*rate)) + max (128/bw) (32768/(10*1000*rate)))

/-- Conditional score-kernel speed ratios at the MI50, XTX and RTX 3090 read and scalar ceilings. -/
theorem hardware_ridges : tileGain 876.8 11.76 = 20/7 ∧
    tileGain 960 61.4 = 32768/16885 ∧ tileGain 873.8 37.3 = 279616/116529 := by
  norm_num [tileGain, max_def]

end MLResearch.QFNSphericalObstructionsAndRoofline
