/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Ring.GeomSum
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Trace

/-!
# Gated delta transitions with decay and state quantization

Energy and output bounds use real arithmetic. Quantization enters through the
additive error recurrence, except in the explicit binary32 rounding model.
-/

namespace MLResearch.GDNContractiveQuantAndDecay

open Finset

noncomputable section

variable {d v : ℕ}

/-- Dot product in key coordinates. -/
def dot (k x : Fin d → ℝ) : ℝ := ∑ i, k i * x i

/-- Squared Euclidean norm in coordinates. -/
def normSq (x : Fin d → ℝ) : ℝ := ∑ i, (x i) ^ 2

/-- The homogeneous error transition for a single value column. -/
def deltaOp (lam beta : ℝ) (k x : Fin d → ℝ) (i : Fin d) : ℝ :=
  lam * (x i - beta * dot k x * k i)

/-- The delta transition applied independently to each value column. -/
def deltaMat (lam beta : ℝ) (k : Fin d → ℝ) (E : Fin d → Fin v → ℝ)
    (i : Fin d) (j : Fin v) : ℝ := deltaOp lam beta k (fun a => E a j) i

/-- The sum of squared column norms of a state matrix. -/
def frobSq (E : Fin d → Fin v → ℝ) : ℝ := ∑ j, normSq (fun i => E i j)

private theorem normSq_nn (x : Fin d → ℝ) : 0 ≤ normSq x :=
  sum_nonneg fun i _ => sq_nonneg (x i)

private theorem frobSq_nn (E : Fin d → Fin v → ℝ) : 0 ≤ frobSq E :=
  sum_nonneg fun _ _ => normSq_nn _

/-- Exact energy lost in the active key direction under a scaled delta transition. -/
theorem deltaOp_normSq_eq (lam beta : ℝ) (k x : Fin d → ℝ) :
    normSq (deltaOp lam beta k x) =
      lam ^ 2 * (normSq x - beta * (2 - beta * normSq k) * (dot k x) ^ 2) := by
  let a := beta * dot k x
  calc
    _ = lam ^ 2 * (∑ i, ((x i) ^ 2 - (2 * a) * (k i * x i) + a ^ 2 * (k i) ^ 2)) := by
      rw [mul_sum]
      exact sum_congr rfl fun i _ => by dsimp [deltaOp, a]; ring
    _ = _ := by
      rw [sum_add_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum]
      change lam ^ 2 * (normSq x - 2 * a * dot k x + a ^ 2 * normSq k) = _
      dsimp [a]
      ring

/-- Under the spectral step condition the squared norm grows by at most the squared decay. -/
theorem deltaOp_normSq_le (lam beta : ℝ) (k x : Fin d → ℝ)
    (hb : 0 ≤ beta) (hk : beta * normSq k ≤ 2) :
    normSq (deltaOp lam beta k x) ≤ lam ^ 2 * normSq x := by
  rw [deltaOp_normSq_eq]
  exact mul_le_mul_of_nonneg_left (sub_le_self _ (mul_nonneg
    (mul_nonneg hb (sub_nonneg.mpr hk)) (sq_nonneg _))) (sq_nonneg _)

/-- A nonorthogonal error loses strictly more energy than decay alone. -/
theorem deltaOp_strict_damping (lam beta : ℝ) (k x : Fin d → ℝ)
    (hb : 0 < beta) (hk : beta * normSq k < 2) (hl : 0 < lam) (hx : dot k x ≠ 0) :
    normSq (deltaOp lam beta k x) < lam ^ 2 * normSq x := by
  rw [deltaOp_normSq_eq]
  exact mul_lt_mul_of_pos_left (sub_lt_self _ (mul_pos (mul_pos hb (sub_pos.mpr hk))
    (sq_pos_of_ne_zero hx))) (sq_pos_of_pos hl)

/-- The squared Frobenius contraction follows by summing the column estimates. -/
theorem deltaOp_frobSq_le (lam beta : ℝ) (k : Fin d → ℝ) (E : Fin d → Fin v → ℝ)
    (hb : 0 ≤ beta) (hk : beta * normSq k ≤ 2) :
    frobSq (deltaMat lam beta k E) ≤ lam ^ 2 * frobSq E := by
  unfold frobSq
  rw [mul_sum]
  exact sum_le_sum fun _ _ => deltaOp_normSq_le _ _ _ _ hb hk

/-- Frobenius norm contraction for nonnegative decay. -/
theorem deltaMat_frob_le (lam beta : ℝ) (k : Fin d → ℝ) (E : Fin d → Fin v → ℝ)
    (hl : 0 ≤ lam) (hb : 0 ≤ beta) (hk : beta * normSq k ≤ 2) :
    √(frobSq (deltaMat lam beta k E)) ≤ lam * √(frobSq E) := by
  simpa [Real.sqrt_mul (sq_nonneg lam), Real.sqrt_sq hl] using
    Real.sqrt_le_sqrt (deltaOp_frobSq_le lam beta k E hb hk)

/-- Each injected error acquires exactly the subsequent decay factors in the unrolled bound. -/
theorem error_recurrence_unroll (e lam δ : ℕ → ℝ) (hl : ∀ n, 0 ≤ lam n)
    (step : ∀ n, e (n + 1) ≤ lam n * e n + δ n) (t : ℕ) :
    e t ≤ (∏ i ∈ range t, lam i) * e 0 +
      ∑ j ∈ range t, δ j * ∏ i ∈ Ico (j + 1) t, lam i := by
  induction t with
  | zero => simp
  | succ t ih =>
    refine (step t).trans ((add_le_add_left (mul_le_mul_of_nonneg_left ih (hl t)) _).trans_eq ?_)
    rw [prod_range_succ, sum_range_succ]
    simp only [Ico_self, prod_empty, mul_one]
    rw [mul_add, mul_sum]
    rw [← add_assoc]
    congr 2
    · ring
    · exact sum_congr rfl fun j hj => by
        rw [prod_Ico_succ_top (mem_range.mp hj)]; ring

private theorem geometric_bound (e : ℕ → ℝ) {a b : ℝ} (ha : 0 ≤ a) (ha1 : a < 1)
    (step : ∀ n, e (n + 1) ≤ a * e n + b) (t : ℕ) :
    e t ≤ a ^ t * e 0 + b * (1 - a ^ t) / (1 - a) := by
  induction t with
  | zero => simp
  | succ t ih =>
    refine (step t).trans ((add_le_add_left (mul_le_mul_of_nonneg_left ih ha) _).trans_eq ?_)
    rw [pow_succ]
    field_simp [(sub_pos.mpr ha1).ne']
    ring

private theorem uniform_step (e lam noise : ℕ → ℝ) {a b : ℝ} (he : ∀ t, 0 ≤ e t)
    (hl : ∀ t, lam t ≤ a) (hn : ∀ t, noise t ≤ b)
    (step : ∀ t, e (t + 1) ≤ lam t * e t + noise t) (t : ℕ) :
    e (t + 1) ≤ a * e t + b :=
  (step t).trans (add_le_add (mul_le_mul_of_nonneg_right (hl t) (he t)) (hn t))

/-- Finite-time per-step error bound with a uniform decay and quantization budget. -/
theorem perStep_plateau_le (e lam noise : ℕ → ℝ) {a δ : ℝ} (he : ∀ t, 0 ≤ e t)
    (ha : 0 ≤ a) (ha1 : a < 1) (hl : ∀ t, lam t ≤ a) (hn : ∀ t, noise t ≤ δ)
    (step : ∀ t, e (t + 1) ≤ lam t * e t + noise t) (t : ℕ) :
    e t ≤ a ^ t * e 0 + δ * (1 - a ^ t) / (1 - a) :=
  geometric_bound e ha ha1 (uniform_step e lam noise he hl hn step) t

private theorem plateau_cap {a δ : ℝ} (ha : 0 ≤ a) (ha1 : a < 1) (hδ : 0 ≤ δ) (t : ℕ) :
    δ * (1 - a ^ t) / (1 - a) ≤ δ / (1 - a) := by
  apply div_le_div_of_nonneg_right _ (sub_pos.mpr ha1).le
  nlinarith [mul_nonneg hδ (pow_nonneg ha t)]

/-- The per-step geometric contribution is uniformly bounded at every context length. -/
theorem perStep_plateau_uniform (e lam noise : ℕ → ℝ) {a δ : ℝ} (he : ∀ t, 0 ≤ e t)
    (ha : 0 ≤ a) (ha1 : a < 1) (hδ : 0 ≤ δ) (hl : ∀ t, lam t ≤ a) (hn : ∀ t, noise t ≤ δ)
    (step : ∀ t, e (t + 1) ≤ lam t * e t + noise t) (t : ℕ) :
    e t ≤ a ^ t * e 0 + δ / (1 - a) :=
  (perStep_plateau_le e lam noise he ha ha1 hl hn step t).trans
    (add_le_add_right (plateau_cap ha ha1 hδ t) _)

/-- Quantizing only at positive multiples of the period gives one error injection per epoch. -/
theorem epochP_plateau_le (e lam noise : ℕ → ℝ) {a δ : ℝ} {P : ℕ} (hP : 0 < P)
    (he : ∀ t, 0 ≤ e t) (ha : 0 ≤ a) (ha1 : a < 1) (hl : ∀ t, lam t ≤ a)
    (hn : ∀ t, noise t ≤ δ) (quiet : ∀ t, (t + 1) % P ≠ 0 → noise t = 0)
    (step : ∀ t, e (t + 1) ≤ lam t * e t + noise t) (k : ℕ) :
    e (k * P) ≤ (a ^ P) ^ k * e 0 + δ * (1 - (a ^ P) ^ k) / (1 - a ^ P) := by
  have next (t : ℕ) : e (t + 1) ≤ a * e t + noise t :=
    (step t).trans (add_le_add_left (mul_le_mul_of_nonneg_right (hl t) (he t)) _)
  have block (n : ℕ) : e ((n + 1) * P) ≤ a ^ P * e (n * P) + δ := by
    have inside (r : ℕ) (hr : r < P) : e (n * P + r) ≤ a ^ r * e (n * P) := by
      induction r with
      | zero => simp
      | succ r ih =>
        have hmod : (n * P + r + 1) % P ≠ 0 := by
          rw [Nat.add_assoc, Nat.mul_comm n P, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hr]
          omega
        have h := next (n * P + r)
        rw [quiet _ hmod, add_zero] at h
        exact h.trans ((mul_le_mul_of_nonneg_left (ih (by omega)) ha).trans_eq (by
          rw [pow_succ']; ring))
    obtain ⟨s, hs⟩ := Nat.exists_eq_succ_of_ne_zero hP.ne'
    have last := uniform_step e lam noise he hl hn step (n * P + s)
    rw [Nat.add_mul, one_mul, show n * P + P = n * P + s + 1 by omega]
    refine last.trans ((add_le_add_left (mul_le_mul_of_nonneg_left (inside s (by omega)) ha) δ)
      |>.trans_eq ?_)
    rw [show a ^ P = a * a ^ s by rw [hs, pow_succ']]
    ring
  simpa using geometric_bound (fun n => e (n * P)) (pow_nonneg ha P)
    (pow_lt_one₀ ha ha1 hP.ne') block k

/-- Uniform epoch-boundary plateau with decay over all elapsed steps. -/
theorem epochP_plateau_uniform (e lam noise : ℕ → ℝ) {a δ : ℝ} {P : ℕ} (hP : 0 < P)
    (he : ∀ t, 0 ≤ e t) (ha : 0 ≤ a) (ha1 : a < 1) (hδ : 0 ≤ δ) (hl : ∀ t, lam t ≤ a)
    (hn : ∀ t, noise t ≤ δ) (quiet : ∀ t, (t + 1) % P ≠ 0 → noise t = 0)
    (step : ∀ t, e (t + 1) ≤ lam t * e t + noise t) (k : ℕ) :
    e (k * P) ≤ a ^ (k * P) * e 0 + δ / (1 - a ^ P) := by
  rw [Nat.mul_comm k P, pow_mul, Nat.mul_comm P k]
  exact (epochP_plateau_le e lam noise hP he ha ha1 hl hn quiet step k).trans
    (add_le_add_right (plateau_cap (pow_nonneg ha P) (pow_lt_one₀ ha ha1 hP.ne') hδ k) _)

/-- Exact geometric factor by which epoch quantization reduces the uniform plateau. -/
theorem epochP_strictly_beats_perStep (a δ : ℝ) (P : ℕ) :
    1 - a ^ P = (1 - a) * (∑ r ∈ range P, a ^ r) ∧
      δ / (1 - a ^ P) = (δ / (1 - a)) / (∑ r ∈ range P, a ^ r) := by
  have h := (mul_neg_geom_sum a P).symm
  exact ⟨h, by rw [h, div_div]⟩

/-- Every period of at least two strictly reduces a positive plateau for decay in (0,1). -/
theorem epochP_plateau_lt_perStep {a δ : ℝ} {P : ℕ} (ha : 0 < a) (ha1 : a < 1)
    (hδ : 0 < δ) (hP : 2 ≤ P) : δ / (1 - a ^ P) < δ / (1 - a) := by
  apply div_lt_div_of_pos_left hδ (sub_pos.mpr ha1)
  have h := pow_lt_pow_right_of_lt_one₀ ha ha1 (show 1 < P by omega)
  simpa using h

/-- Certified improvement factors at 0.99 decay for periods eight and sixty-four. -/
theorem epochP_factor_examples :
    7.72 < ∑ r ∈ range 8, (99 / 100 : ℝ) ^ r ∧
    47.4 < ∑ r ∈ range 64, (99 / 100 : ℝ) ^ r := by
  constructor <;> apply lt_of_mul_lt_mul_left (a := (1 - 99 / 100 : ℝ))
    <;> first | (rw [mul_neg_geom_sum]; norm_num) | norm_num

/-- Live bytes occupied by the unflushed key, correction, and decay records. -/
def pendingRecordBytes (P : ℕ) : ℕ := 1028 * (P - 1)

/-- Exact pending-byte ledger, including the net BF16 and INT8 savings at period eight. -/
theorem epochP_pending_bytes :
    pendingRecordBytes 8 = 7196 ∧ pendingRecordBytes 8 < 65536 ∧
    (10000 * pendingRecordBytes 8 + 32768) / 65536 = 1098 ∧
    65536 - (32768 + pendingRecordBytes 8) = 25572 ∧
    65536 - (16384 + pendingRecordBytes 8) = 41956 ∧
    pendingRecordBytes 64 = 64764 ∧ pendingRecordBytes 64 < 65536 := by
  decide

/-- GDN rollout with shared decay, key, learning rate, and target value at each time. -/
def gdnRollout (lam beta : ℕ → ℝ) (key : ℕ → Fin d → ℝ) (value : ℕ → Fin v → ℝ)
    (initial : Fin d → Fin v → ℝ) : ℕ → Fin d → Fin v → ℝ
  | 0 => initial
  | t + 1 => fun i j => deltaMat (lam t) (beta t) (key t)
      (gdnRollout lam beta key value initial t) i j + beta t * key t i * value t j

/-- Shared writes cancel, leaving exactly the homogeneous transition on rollout differences. -/
theorem rollout_difference_step (lam beta : ℕ → ℝ) (key : ℕ → Fin d → ℝ)
    (value : ℕ → Fin v → ℝ) (S R : Fin d → Fin v → ℝ) (t : ℕ) :
    gdnRollout lam beta key value S (t + 1) - gdnRollout lam beta key value R (t + 1) =
    deltaMat (lam t) (beta t) (key t)
      (gdnRollout lam beta key value S t - gdnRollout lam beta key value R t) := by
  funext i j
  simp only [Pi.sub_apply, gdnRollout, deltaMat, deltaOp, dot, mul_sub, sum_sub_distrib]
  ring

private theorem spectral_frob_le (lam beta : ℝ) (k : Fin d → ℝ) (E : Fin d → Fin v → ℝ)
    (hl : 0 ≤ lam) (h0 : 0 ≤ beta * normSq k) (h2 : beta * normSq k ≤ 2) :
    √(frobSq (deltaMat lam beta k E)) ≤ lam * √(frobSq E) := by
  by_cases hb : 0 ≤ beta
  · exact deltaMat_frob_le _ _ _ _ hl hb h2
  have hz : normSq k = 0 := by
    by_contra hn
    exact (not_lt_of_ge h0) (mul_neg_of_neg_of_pos (lt_of_not_ge hb)
      (lt_of_le_of_ne (normSq_nn k) (Ne.symm hn)))
  have hk (i : Fin d) : k i = 0 := by
    have h := single_le_sum (f := fun a => k a ^ 2) (fun a _ => sq_nonneg (k a)) (mem_univ i)
    change k i ^ 2 ≤ normSq k at h
    rw [hz] at h
    nlinarith [sq_nonneg (k i)]
  have heq : deltaMat lam beta k E = deltaMat lam 0 k E := by
    funext i j
    simp [deltaMat, deltaOp, hk i]
  rw [heq]
  exact deltaMat_frob_le _ _ _ _ hl le_rfl (by simp)

/-- Halo sensitivity is bounded by the product of decays times the incoming state norm. -/
theorem halo_decoupling_frob_le (lam beta : ℕ → ℝ) (key : ℕ → Fin d → ℝ)
    (value : ℕ → Fin v → ℝ) (S : Fin d → Fin v → ℝ) (hl : ∀ t, 0 ≤ lam t)
    (h0 : ∀ t, 0 ≤ beta t * normSq (key t)) (h2 : ∀ t, beta t * normSq (key t) ≤ 2)
    (W : ℕ) :
    √(frobSq (gdnRollout lam beta key value S W - gdnRollout lam beta key value 0 W)) ≤
      (∏ i ∈ range W, lam i) * √(frobSq S) := by
  induction W with
  | zero => simp [gdnRollout]
  | succ W ih =>
    rw [rollout_difference_step, prod_range_succ]
    refine (spectral_frob_le _ _ _ _ (hl W) (h0 W) (h2 W)).trans
      ((mul_le_mul_of_nonneg_left ih (hl W)).trans_eq ?_)
    ring

/-- Cauchy–Schwarz transports a state error to the Euclidean norm of its query readout. -/
theorem readout_error_le (E : Fin d → Fin v → ℝ) (q : Fin d → ℝ) :
    √(normSq (fun j => ∑ i, E i j * q i)) ≤ √(frobSq E) * √(normSq q) := by
  rw [← Real.sqrt_mul (frobSq_nn E)]
  apply Real.sqrt_le_sqrt
  unfold normSq frobSq
  rw [sum_mul]
  exact sum_le_sum fun j _ => sum_mul_sq_le_sq_mul_sq univ (fun i => E i j) q

private theorem normSq_sub_scaled (a b : ℝ) (x y : Fin d → ℝ) :
    normSq (fun i => a * x i - b * y i) =
      a ^ 2 * normSq x + b ^ 2 * normSq y - 2 * a * b * dot x y := by
  unfold normSq dot
  simp only [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  exact sum_congr rfl fun i _ => by ring

private theorem normSq_scale (a : ℝ) (x : Fin d → ℝ) :
    normSq (fun i => a * x i) = a ^ 2 * normSq x := by
  simp [normSq, mul_pow, mul_sum]

private theorem unit_normSq (x : Fin d → ℝ) (hx : 0 < √(normSq x)) :
    normSq (fun i => x i / √(normSq x)) = 1 := by
  simp only [normSq, div_pow, ← sum_div]
  exact div_eq_one_iff_eq (pow_ne_zero 2 hx.ne') |>.mpr (Real.sq_sqrt (normSq_nn x)).symm

/-- Spherical normalization is locally Lipschitz with denominator the larger input radius. -/
theorem normalize_lipschitz_le (x y : Fin d → ℝ)
    (hx : 0 < √(normSq x)) (hy : 0 < √(normSq y)) :
    √(normSq (fun i => x i / √(normSq x) - y i / √(normSq y))) ≤
      2 * √(normSq (fun i => x i - y i)) / max (√(normSq x)) (√(normSq y)) := by
  let a := √(normSq x)
  let b := √(normSq y)
  let u := fun i => x i / a
  let w := fun i => y i / b
  let L := normSq (fun i => u i - w i)
  let D := normSq (fun i => x i - y i)
  have hu : normSq u = 1 := unit_normSq x hx
  have hw : normSq w = 1 := unit_normSq y hy
  have hL : L = 2 - 2 * dot u w := by
    simpa [L, hu, hw, one_add_one_eq_two] using normSq_sub_scaled 1 1 u w
  have hD : D = a ^ 2 + b ^ 2 - 2 * a * b * dot u w := by
    have h := normSq_sub_scaled a b u w
    rw [hu, hw, mul_one, mul_one] at h
    have hax (i : Fin d) : a * u i = x i := mul_div_cancel₀ _ hx.ne'
    have hby (i : Fin d) : b * w i = y i := mul_div_cancel₀ _ hy.ne'
    simpa only [hax, hby] using h
  have h4 : L ≤ 4 := by
    have hn := normSq_nn (fun i => (1 : ℝ) * u i - (-1) * w i)
    rw [normSq_sub_scaled, hu, hw] at hn
    linarith
  -- The difference between these two sides is (a - b)² · (4 - L).
  have hsq : (a + b) ^ 2 * L ≤ 4 * D := by
    nlinarith only [mul_nonneg (sq_nonneg (a - b)) (sub_nonneg.mpr h4), hL, hD,
      congrArg (fun s => (4 * a * b) * s) hL]
  have hmax : max a b ≤ a + b := max_le (le_add_of_nonneg_right hy.le) (le_add_of_nonneg_left hx.le)
  apply (le_div_iff₀ (lt_max_of_lt_left hx)).mpr
  change √L * max a b ≤ 2 * √D
  refine (mul_le_mul_of_nonneg_left hmax (Real.sqrt_nonneg L)).trans ?_
  have hs := Real.sqrt_le_sqrt hsq
  rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (add_nonneg hx.le hy.le),
    Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4), show √(4 : ℝ) = 2 by norm_num] at hs
  rwa [mul_comm √L]

/-- Root mean square normalization with a strictly positive stabilizer in the bounds below. -/
def rmsNorm (eps : ℝ) (x : Fin d → ℝ) (i : Fin d) : ℝ :=
  x i / √(normSq x / (d : ℝ) + eps)

private theorem normSq_cons (h : ℝ) (x : Fin d → ℝ) :
    normSq (Fin.cons h x) = h ^ 2 + normSq x := by
  simp [normSq, Fin.sum_univ_succ]

/-- RMS normalization is locally Lipschitz with radii augmented by the stabilizing coordinate. -/
theorem rmsnorm_lipschitz_le (x y : Fin d → ℝ) {eps : ℝ} (he : 0 < eps) (hd : 0 < d) :
    √(normSq (fun i => rmsNorm eps x i - rmsNorm eps y i)) ≤
      (2 * √(d : ℝ) / max (√(normSq x + d * eps)) (√(normSq y + d * eps))) *
        √(normSq (fun i => x i - y i)) := by
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  let h := √((d : ℝ) * eps)
  let lift (z : Fin d → ℝ) : Fin (d + 1) → ℝ := Fin.cons h z
  let R (z : Fin d → ℝ) := √(normSq z + d * eps)
  have aug (z : Fin d → ℝ) : √(normSq (Fin.cons h z)) = R z := by
    rw [normSq_cons, show h ^ 2 = d * eps from Real.sq_sqrt (mul_nonneg hd'.le he.le), add_comm]
  have pos (z : Fin d → ℝ) : 0 < R z :=
    Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (normSq_nn z) (mul_pos hd' he))
  have transport := normalize_lipschitz_le (Fin.cons h x) (Fin.cons h y)
    ((aug x).symm ▸ pos x) ((aug y).symm ▸ pos y)
  rw [aug x, aug y] at transport
  let diff := fun i => x i / R x - y i / R y
  have proj : normSq diff ≤ normSq (fun i => lift x i / R x - lift y i / R y) := by
    simpa [normSq, Fin.sum_univ_succ, lift, diff] using
      (le_add_of_nonneg_left (sq_nonneg (h / R x - h / R y)) :
        normSq diff ≤ (h / R x - h / R y) ^ 2 + normSq diff)
  have hdist : normSq (fun i => lift x i - lift y i) =
      normSq (fun i => x i - y i) := by simp [normSq, lift, Fin.sum_univ_succ]
  rw [hdist] at transport
  have scale (z : Fin d → ℝ) (i : Fin d) : rmsNorm eps z i = √(d : ℝ) * (z i / R z) := by
    have heq : normSq z / d + eps = (normSq z + d * eps) / d := by field_simp
    rw [rmsNorm, heq, Real.sqrt_div' _ hd'.le]
    change z i / (R z / √(d : ℝ)) = _
    rw [div_div_eq_mul_div]
    ring
  simp_rw [scale, ← mul_sub]
  rw [normSq_scale, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (Real.sqrt_nonneg _)]
  refine (mul_le_mul_of_nonneg_left ((Real.sqrt_le_sqrt proj).trans transport)
    (Real.sqrt_nonneg _)).trans_eq ?_
  dsimp [R]
  ring

/-- The logistic gate used on each output coordinate. -/
def sigmoid (z : ℝ) : ℝ := 1 / (1 + Real.exp (-z))

/-- Every finite real logit yields a gate strictly between zero and one. -/
theorem sigmoid_mem_unit (z : ℝ) : 0 < sigmoid z ∧ sigmoid z < 1 := by
  have h := Real.exp_pos (-z)
  constructor
  · exact one_div_pos.mpr (by linarith)
  · exact (div_lt_one (by linarith : 0 < 1 + Real.exp (-z))).mpr (by linarith)

/-- A common coordinatewise sigmoid gate contracts the perturbation between RMS-normalized outputs. -/
theorem gated_rmsnorm_error_le (z x y : Fin d → ℝ) {eps : ℝ} (he : 0 < eps) (hd : 0 < d) :
    √(normSq (fun i => sigmoid (z i) * rmsNorm eps x i - sigmoid (z i) * rmsNorm eps y i)) ≤
      (2 * √(d : ℝ) / max (√(normSq x + d * eps)) (√(normSq y + d * eps))) *
        √(normSq (fun i => x i - y i)) := by
  refine le_trans (Real.sqrt_le_sqrt ?_) (rmsnorm_lipschitz_le x y he hd)
  apply sum_le_sum
  intro i _
  dsimp only
  rw [← mul_sub, mul_pow]
  obtain ⟨h0, h1⟩ := sigmoid_mem_unit (z i)
  exact mul_le_of_le_one_left (sq_nonneg _) (by nlinarith [mul_nonneg h0.le (sub_nonneg.mpr h1.le)])

/-- Query readout in value coordinates. -/
def readout (S : Fin d → Fin v → ℝ) (q : Fin d → ℝ) (j : Fin v) : ℝ :=
  ∑ i, S i j * q i

/-- RMS-normalized query readout with a shared logit vector. -/
def gatedReadout (eps : ℝ) (z : Fin v → ℝ) (S : Fin d → Fin v → ℝ)
    (q : Fin d → ℝ) (j : Fin v) : ℝ := sigmoid (z j) * rmsNorm eps (readout S q) j

/-- End-to-end transport from Frobenius state error to gated output error for a common query. -/
theorem gated_readout_error_le (S R : Fin d → Fin v → ℝ) (q : Fin d → ℝ) (z : Fin v → ℝ)
    {eps : ℝ} (he : 0 < eps) (hv : 0 < v) :
    √(normSq (gatedReadout eps z S q - gatedReadout eps z R q)) ≤
      (2 * √(v : ℝ) / max (√(normSq (readout S q) + v * eps))
        (√(normSq (readout R q) + v * eps))) * (√(frobSq (S - R)) * √(normSq q)) := by
  have hdiff : (fun j => readout S q j - readout R q j) = readout (S - R) q := by
    funext j
    simp [readout, sub_mul, sum_sub_distrib]
  have h := gated_rmsnorm_error_le z (readout S q) (readout R q) he hv
  rw [hdiff] at h
  exact h.trans (mul_le_mul_of_nonneg_left (readout_error_le (S - R) q) (by positivity))

/-- A certified output norm bound smaller than a common rounding-cell margin preserves every
output code. The cell hypothesis can describe a different quantizer at each coordinate. -/
theorem output_rounding_cell_eq {α : Type*} (encode : Fin v → ℝ → α) (x y : Fin v → ℝ)
    {bound margin : ℝ} (h : √(normSq (x - y)) ≤ bound) (hm : bound < margin)
    (cell : ∀ j u, |u - y j| < margin → encode j u = encode j (y j)) :
    (fun j => encode j (x j)) = fun j => encode j (y j) := by
  funext j
  apply cell
  have hsq : ((x - y) j) ^ 2 ≤ normSq (x - y) :=
    single_le_sum (fun i _ => sq_nonneg ((x - y) i)) (mem_univ j)
  exact ((Real.sqrt_sq_eq_abs _ ▸ Real.sqrt_le_sqrt hsq).trans h).trans_lt hm

/-- Least positive binary32 subnormal, in the gradual-underflow model. -/
def minSubnormal32 : ℝ := (2 : ℝ) ^ (-149 : ℤ)

/-- Midpoint between zero and the least positive binary32 subnormal. -/
def subnormalTie32 : ℝ := (2 : ℝ) ^ (-150 : ℤ)

/-- Binary32 round-to-nearest-even on the interval from minus to plus one minimum subnormal. -/
def roundF32Tiny (x : ℝ) : ℝ :=
  if |x| ≤ subnormalTie32 then 0 else if x > 0 then minSubnormal32 else -minSubnormal32

/-- Three-quarter decay fixes the minimum subnormal after binary32 rounding. -/
theorem subnormal32_fixed_point_trap :
    roundF32Tiny ((3 / 4 : ℝ) * minSubnormal32) = minSubnormal32 := by
  norm_num [roundF32Tiny, minSubnormal32, subnormalTie32]

/-- Arbitrarily many rounded decay steps leave the same nonzero binary32 value. -/
theorem subnormal32_trap_iterate (N : ℕ) :
    (fun x => roundF32Tiny ((3 / 4 : ℝ) * x))^[N] minSubnormal32 = minSubnormal32 ∧
      minSubnormal32 ≠ 0 := by
  constructor
  · induction N with
    | zero => rfl
    | succ N ih =>
      rw [Function.iterate_succ_apply']
      simpa only [ih] using subnormal32_fixed_point_trap
  · norm_num [minSubnormal32]

/-- The exact product crosses the normal cutoff after 304 steps while the rounded state survives. -/
theorem subnormal32_cutoff_304 :
    (3 / 4 : ℝ) ^ 304 < (2 : ℝ) ^ (-126 : ℤ) ∧
      (fun x => roundF32Tiny ((3 / 4 : ℝ) * x))^[304] minSubnormal32 ≠ 0 := by
  constructor
  · rw [show (304 : ℕ) = 152 + 152 by decide, pow_add]
    norm_num
  · rw [(subnormal32_trap_iterate 304).1]
    exact (subnormal32_trap_iterate 304).2

/-- A single multiplication at or below the midpoint rounds to zero, including the half-ulp tie. -/
theorem subnormal32_singleShot_flush :
    roundF32Tiny ((1 / 2 : ℝ) * minSubnormal32) = 0 ∧
      ∀ Λ x : ℝ, |Λ * x| ≤ subnormalTie32 → roundF32Tiny (Λ * x) = 0 := by
  exact ⟨by norm_num [roundF32Tiny, minSubnormal32, subnormalTie32],
    fun _ _ h => ite_eq_left h⟩

/-- Nonnegative decay at most one half flushes any state in the tiny binary32 interval. -/
theorem subnormal32_half_decay_flush {lam x : ℝ} (hl : 0 ≤ lam) (hh : lam ≤ 1 / 2)
    (hx : |x| ≤ minSubnormal32) : roundF32Tiny (lam * x) = 0 := by
  apply subnormal32_singleShot_flush.2
  rw [abs_mul, abs_of_nonneg hl]
  exact (mul_le_mul hh hx (abs_nonneg x) (by norm_num)).trans_eq
    (by norm_num [minSubnormal32, subnormalTie32])

/-- A repeated unit key writes the exact rank-one state with geometric saturation coefficient. -/
theorem repeatedKey_state (beta : ℝ) (k : Fin d → ℝ) (val : Fin v → ℝ) (hk : normSq k = 1)
    (T : ℕ) (i : Fin d) (j : Fin v) :
    gdnRollout (fun _ => 1) (fun _ => beta) (fun _ => k) (fun _ => val) 0 T i j =
      (1 - (1 - beta) ^ T) * k i * val j := by
  induction T generalizing i with
  | zero => simp [gdnRollout]
  | succ T ih =>
    simp only [gdnRollout, deltaMat, deltaOp, dot, ih, one_mul]
    let a := 1 - (1 - beta) ^ T
    have hd : (∑ x, k x * (a * k x * val j)) = a * val j := by
      calc
        _ = (a * val j) * normSq k := by
          rw [normSq, mul_sum]
          exact sum_congr rfl fun x _ => by ring
        _ = _ := by rw [hk, mul_one]
    simp only [a] at hd
    rw [hd, pow_succ]
    ring

/-- The coefficient of the exact state tends to one for every positive learning rate at most one. -/
theorem repeatedKey_tendsto_one {beta : ℝ} (hb : 0 < beta) (hb1 : beta ≤ 1) :
    Filter.Tendsto (fun T : ℕ => 1 - (1 - beta) ^ T) Filter.atTop (nhds 1) := by
  simpa using (tendsto_const_nhds (x := (1 : ℝ))).sub
    (tendsto_pow_atTop_nhds_zero_of_lt_one (sub_nonneg.mpr hb1) (by linarith : 1 - beta < 1))

/-- At any horizon where the residual coefficient is at most one half, skipping the
repeated unit-key writes incurs unit relative Frobenius error in any key dimension. -/
theorem beta_skip_relative_error {beta : ℝ} {T : ℕ} (hT : (1 - beta) ^ T ≤ 1 / 2)
    (k : Fin d → ℝ) (hk : normSq k = 1) :
    let state := fun b : ℝ =>
      gdnRollout (fun _ => 1) (fun _ => b) (fun _ => k) (fun (_ : ℕ) (_ : Fin 1) => 1) 0 T
    (1 / 2 ≤ 1 - (1 - beta) ^ T) ∧ state 0 = 0 ∧
      √(frobSq (state beta - state 0)) / √(frobSq (state beta)) = 1 := by
  intro state
  have zero_state : state 0 = 0 := by
    funext i j
    simp [state, repeatedKey_state _ _ _ hk]
  refine ⟨by linarith, zero_state, ?_⟩
  rw [zero_state, sub_zero]
  apply div_self
  apply (Real.sqrt_pos.mpr _).ne'
  have h : frobSq (state beta) = (1 - (1 - beta) ^ T) ^ 2 := by
    simp [state, frobSq, repeatedKey_state _ _ _ hk, normSq_scale, hk]
  rw [h]
  exact sq_pos_of_pos (by linarith)

/-- For any positive skip threshold, some eligible repeated update yields at least half a unit
of signal and unit relative error when all eligible writes are skipped. -/
theorem beta_skip_adversarial_error {ε : ℝ} (hε : 0 < ε) :
    ∃ beta : ℝ, 0 < beta ∧ beta ≤ ε ∧ ∃ T : ℕ, (1 - beta) ^ T ≤ 1 / 2 ∧
      ∀ k : Fin 1 → ℝ, normSq k = 1 →
        let state := fun b : ℝ =>
          gdnRollout (fun _ => 1) (fun _ => b) (fun _ => k) (fun (_ : ℕ) (_ : Fin 1) => 1) 0 T
        (1 / 2 ≤ 1 - (1 - beta) ^ T) ∧ state 0 = 0 ∧
        √(frobSq (state beta - state 0)) / √(frobSq (state beta)) = 1 := by
  let b := min ε 1
  have hb : 0 < b := lt_min hε zero_lt_one
  obtain ⟨T, hT⟩ := exists_pow_lt_of_lt_one (by norm_num : (0 : ℝ) < 1 / 2)
    (by linarith : 1 - b < 1)
  refine ⟨b, hb, min_le_left _ _, T, hT.le, ?_⟩
  exact fun k hk => beta_skip_relative_error hT.le k hk

/-- Time-indexed standard coordinate keys and values for writing a diagonal state. -/
def coordinateWrite (t : ℕ) (i : Fin d) : ℝ := if i.val = t then 1 else 0

/-- A pass over the orthogonal coordinate keys, targeting the same coordinate values,
constructs the scaled identity exactly. -/
theorem scaled_identity_reachable (c : ℝ) :
    gdnRollout (fun _ => 1) (fun _ => c) coordinateWrite coordinateWrite 0 d =
      c • (1 : Matrix (Fin d) (Fin d) ℝ) := by
  have partial_state (t : ℕ) (i j : Fin d) :
      gdnRollout (fun _ => 1) (fun _ => c) coordinateWrite coordinateWrite 0 t i j =
        if i.val < t ∧ i = j then c else 0 := by
    induction t generalizing i with
    | zero => simp [gdnRollout]
    | succ t ih =>
      simp only [gdnRollout, deltaMat, deltaOp, dot, ih]
      have unused : (∑ a : Fin d, coordinateWrite t a * (if a.val < t ∧ a = j then c else 0)) = 0 := by
        apply sum_eq_zero
        intro a _
        by_cases ha : a.val = t <;> simp [coordinateWrite, ha]
      rw [unused]
      by_cases hij : i = j
      · subst j
        simp [coordinateWrite]
        split_ifs <;> first | omega | ring
      · have hne : i.val ≠ j.val := fun h => hij (Fin.ext h)
        simp [coordinateWrite, hij]
        intro hj hi
        exact (hne (hi.trans hj.symm)).elim
  funext i j
  simp [partial_state, Matrix.smul_apply, Matrix.one_apply, i.isLt, smul_eq_mul, mul_ite]

open scoped Matrix

private theorem frobSq_trace (M : Matrix (Fin d) (Fin v) ℝ) :
    frobSq M = (M * Mᵀ).trace := by
  rw [Matrix.trace_mul_comm]
  simp [frobSq, normSq, Matrix.trace, Matrix.diag, Matrix.mul_apply, sq]

private theorem kernel_projection (A : Matrix (Fin d) (Fin d) ℝ) :
    ∃ P : Matrix (Fin d) (Fin d) ℝ, Pᵀ = P ∧ P * P = P ∧ A * P = 0 ∧
      P.trace = (Module.finrank ℝ (LinearMap.ker A.mulVecLin) : ℝ) := by
  let K := LinearMap.ker A.mulVecLin
  let b := Module.finBasis ℝ K
  let B : Matrix (Fin d) (Fin (Module.finrank ℝ K)) ℝ := fun i j => (b j : Fin d → ℝ) i
  let G := Bᵀ * B
  have hinj : Function.Injective B.mulVec :=
    Matrix.mulVec_injective_iff.mpr (b.linearIndependent.map' K.subtype (Submodule.ker_subtype K))
  have hG : IsUnit G.det := by
    apply G.isUnit_iff_isUnit_det.mp
    apply Matrix.mulVec_injective_iff_isUnit.mp
    change Function.Injective G.mulVecLin
    apply LinearMap.ker_eq_bot.mp
    change LinearMap.ker (Bᵀ * B).mulVecLin = ⊥
    rw [Matrix.ker_mulVecLin_transpose_mul_self]
    exact LinearMap.ker_eq_bot.mpr hinj
  have hsym : Gᵀ = G := by simp [G]
  have hAB : A * B = 0 := by
    ext i j
    exact congrFun (show A.mulVec (b j : Fin d → ℝ) = 0 from (b j).property) i
  -- The columns of B form a kernel basis. Its Gram inverse gives the orthogonal projector.
  let P := B * G⁻¹ * Bᵀ
  have hPB : P * B = B := by
    change (B * G⁻¹ * Bᵀ) * B = B
    rw [Matrix.mul_assoc _ Bᵀ B]
    exact G.nonsing_inv_mul_cancel_right B hG
  refine ⟨P, ?_, ?_, ?_, ?_⟩
  · simp [P, Matrix.transpose_mul, Matrix.transpose_nonsing_inv, hsym, Matrix.mul_assoc]
  · change P * (B * G⁻¹ * Bᵀ) = _
    rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, hPB]
  · change A * (B * G⁻¹ * Bᵀ) = 0
    rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, hAB, Matrix.zero_mul, Matrix.zero_mul]
  · change (B * G⁻¹ * Bᵀ).trace = _
    rw [Matrix.trace_mul_cycle]
    change (G * G⁻¹).trace = _
    simp [G.mul_nonsing_inv hG, K]

/-- Any rank-at-most-r approximation to a scaled identity loses at least one squared
singular value per missing dimension, irrespective of the orientation of its range. -/
theorem low_rank_identity_loss (c : ℝ) (A : Matrix (Fin d) (Fin d) ℝ) {r : ℕ}
    (hr : A.rank ≤ r) :
    ((d - r : ℕ) : ℝ) * c ^ 2 ≤ frobSq (c • (1 : Matrix (Fin d) (Fin d) ℝ) - A) := by
  obtain ⟨P, hs, hi, hA, ht⟩ := kernel_projection A
  let E := c • (1 : Matrix (Fin d) (Fin d) ℝ) - A
  have hEP : E * P = c • P := by simp [E, sub_mul, hA]
  have hPE : P * Eᵀ = c • P := by
    simpa only [Matrix.transpose_mul, Matrix.transpose_smul, hs] using congrArg Matrix.transpose hEP
  -- The component cP is orthogonal in Frobenius norm to the remaining error.
  have hres : (E - c • P) * (E - c • P)ᵀ = E * Eᵀ - (c * c) • P := by
    simp only [Matrix.transpose_sub, Matrix.transpose_smul, hs, sub_mul, mul_sub,
      Matrix.smul_mul, Matrix.mul_smul, hEP, hPE, hi, smul_smul]
    abel
  have hn := frobSq_nn (E - c • P)
  rw [frobSq_trace, hres, Matrix.trace_sub, Matrix.trace_smul, smul_eq_mul, ht] at hn
  have hdim : A.rank + Module.finrank ℝ (LinearMap.ker A.mulVecLin) = d := by
    simpa [Matrix.rank, Module.finrank_pi] using A.mulVecLin.finrank_range_add_finrank_ker
  have hle : ((d - r : ℕ) : ℝ) ≤ Module.finrank ℝ (LinearMap.ker A.mulVecLin) := by
    exact_mod_cast (show d - r ≤ Module.finrank ℝ (LinearMap.ker A.mulVecLin) by omega)
  refine (mul_le_mul_of_nonneg_right hle (sq_nonneg c)).trans ?_
  change _ ≤ frobSq E
  rw [frobSq_trace]
  linarith

/-- Squared Frobenius energy of a scaled identity of arbitrary dimension. -/
theorem scaled_identity_frobSq (d : ℕ) (c : ℝ) :
    frobSq (c • (1 : Matrix (Fin d) (Fin d) ℝ)) = d * c ^ 2 := by
  rw [frobSq_trace]
  simp [Matrix.transpose_smul, Matrix.trace_smul, smul_eq_mul]
  ring

/-- Coordinate truncation of a scaled identity to a chosen set of retained directions. -/
def retainedIdentity (c : ℝ) (keep : Finset (Fin d)) : Matrix (Fin d) (Fin d) ℝ :=
  Matrix.diagonal fun i => if i ∈ keep then c else 0

private theorem retained_energy (c : ℝ) (keep : Finset (Fin d)) :
    frobSq (retainedIdentity c keep) = keep.card * c ^ 2 := by
  simp [frobSq, normSq, retainedIdentity, Matrix.diagonal_apply, ite_pow]

/-- Coordinate truncation attains the rank lower bound. Both retained and discarded squared
energies are exactly the corresponding coordinate counts times the squared singular value. -/
theorem coordinate_truncation_exact {c : ℝ} (hc : c ≠ 0) (keep : Finset (Fin d)) :
    (retainedIdentity c keep).rank = keep.card ∧
    frobSq (retainedIdentity c keep) = keep.card * c ^ 2 ∧
    frobSq (c • (1 : Matrix (Fin d) (Fin d) ℝ) - retainedIdentity c keep) =
      ((d - keep.card : ℕ) : ℝ) * c ^ 2 := by
  have hdiff : c • (1 : Matrix (Fin d) (Fin d) ℝ) - retainedIdentity c keep =
      retainedIdentity c keepᶜ := by
    ext i j
    by_cases hij : i = j
    · subst j
      by_cases hi : i ∈ keep <;> simp [retainedIdentity, hi]
    · simp [retainedIdentity, hij]
  refine ⟨?_, retained_energy c keep, ?_⟩
  · simp [retainedIdentity, Matrix.rank_diagonal, Fintype.card_subtype, hc]
  · rw [hdiff, retained_energy, card_compl, Fintype.card_fin]

/-- Relative Frobenius error for any deficient-rank approximation of a positive scaled identity. -/
theorem low_rank_identity_relative {c : ℝ} (hc : 0 < c) (A : Matrix (Fin d) (Fin d) ℝ)
    {r : ℕ} (hr : A.rank ≤ r) (hd : r < d) :
    √(((d - r : ℕ) : ℝ) / d) ≤
      √(frobSq (c • (1 : Matrix (Fin d) (Fin d) ℝ) - A)) /
      √(frobSq (c • (1 : Matrix (Fin d) (Fin d) ℝ))) := by
  rw [scaled_identity_frobSq]
  have hd' : (0 : ℝ) < d := by exact_mod_cast (show 0 < d by omega)
  apply (le_div_iff₀ (Real.sqrt_pos.mpr (mul_pos hd' (sq_pos_of_pos hc)))).mpr
  rw [← Real.sqrt_mul (by positivity), ← mul_assoc, div_mul_cancel₀ _ hd'.ne']
  exact Real.sqrt_le_sqrt (low_rank_identity_loss c A hr)

/-- Every rank-at-most-32 approximation at dimension 128 loses over 86.6 percent in norm. -/
theorem low_rank_identity_128_32 {c : ℝ} (hc : 0 < c) (A : Matrix (Fin 128) (Fin 128) ℝ)
    (hr : A.rank ≤ 32) :
    0.866 < √(frobSq (c • (1 : Matrix (Fin 128) (Fin 128) ℝ) - A)) /
      √(frobSq (c • (1 : Matrix (Fin 128) (Fin 128) ℝ))) := by
  apply lt_of_lt_of_le _ (low_rank_identity_relative hc A hr (by decide))
  exact Real.lt_sqrt_of_sq_lt (by norm_num)

end

end MLResearch.GDNContractiveQuantAndDecay
