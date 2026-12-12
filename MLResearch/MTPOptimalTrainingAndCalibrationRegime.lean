/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic

/-!
# Batch 31, Track 107. Offline MTP training and calibration

The ledger describes depths 0 through 15. Statistical identities below use finite
weighted sums, with centering, second moments and orthogonality made explicit.
The decision results concern expected progress per unit cost in a specified law.
-/

namespace MLResearch.MTPOptimalTrainingAndCalibrationRegime

noncomputable section

open Finset

section Hardware

/-- Draft cost and verifier residuals in microseconds. -/
structure BucketCostParams where
  /-- Common marginal draft cost. -/
  c : ℝ
  /-- Serial residual. -/
  v1 : ℝ
  /-- Residual at depths 1 through 3. -/
  v4 : ℝ
  /-- Residual at depths 4 through 7. -/
  v8 : ℝ
  /-- Residual at depths 8 through 15. -/
  v16 : ℝ

/-- Physical bucket of the verifier including its base row. -/
def bucket (d : ℕ) : ℕ := if d = 0 then 1 else if d ≤ 3 then 4 else if d ≤ 7 then 8 else 16

/-- Intercept at a physical width. -/
def residual (p : BucketCostParams) (b : ℕ) : ℝ :=
  if b = 1 then p.v1 else if b = 4 then p.v4 else if b = 8 then p.v8 else p.v16

/-- Additive bucket prediction at logical draft depth d. -/
def predCost (p : BucketCostParams) (d : ℕ) : ℝ := d * p.c + residual p (bucket d)

/-- Use anchors 0, u, v, w and two slope endpoints, one shared with the anchors. -/
def invertLedger (T : ℕ → ℝ) (u v w i j : ℕ) : BucketCostParams :=
  let c := (T j - T i) / ((j : ℝ) - i)
  ⟨c, T 0, T u - u * c, T v - v * c, T w - w * c⟩

/-- Any common-bucket secant recovers the slope, so each anchor recovers its intercept. -/
theorem invert_exact (p : BucketCostParams) {u v w i j : ℕ}
    (hu : bucket u = 4) (hv : bucket v = 8) (hw : bucket w = 16)
    (hij : i < j) (hb : bucket i = bucket j) :
    invertLedger (predCost p) u v w i j = p := by
  have hs : (predCost p j - predCost p i) / ((j : ℝ) - i) = p.c := by
    apply (div_eq_iff (sub_ne_zero.mpr (ne_of_gt (by exact_mod_cast hij)))).mpr
    unfold predCost
    rw [hb]
    ring
  simp only [invertLedger, hs]
  simp [predCost, hu, hv, hw, residual, show bucket 0 = 1 from rfl]

/-- Uniqueness from the five coordinates of the widest-span design. -/
theorem five_point_unique {p q : BucketCostParams}
    (h : ∀ d ∈ ({0, 3, 7, 8, 15} : Finset ℕ), predCost p d = predCost q d) : p = q := by
  have inv (x) : invertLedger (predCost x) 3 7 15 8 15 = x :=
    invert_exact x rfl rfl rfl (by decide) rfl
  calc
    p = _ := (inv p).symm
    _ = invertLedger (predCost q) 3 7 15 8 15 := by
      unfold invertLedger
      rw [h 0 (by decide), h 3 (by decide), h 7 (by decide), h 8 (by decide), h 15 (by decide)]
    _ = q := inv q

/-- Coordinates of the hardware vector in draft-first order. -/
def unpack (x : Fin 5 → ℝ) : BucketCostParams := ⟨x 0, x 1, x 2, x 3, x 4⟩

/-- The design operator for any list of measured depths, including repeats. -/
def design {n : ℕ} (d : Fin n → ℕ) : (Fin 5 → ℝ) →ₗ[ℝ] (Fin n → ℝ) where
  toFun x k := predCost (unpack x) (d k)
  map_add' x y := by
    ext k
    simp only [predCost, residual, unpack, Pi.add_apply]
    split_ifs <;> ring
  map_smul' a x := by
    ext k
    simp only [predCost, residual, unpack, Pi.smul_apply, RingHom.id_apply, smul_eq_mul]
    split_ifs <;> ring

/-- The 16 by 5 design has rank exactly five. -/
theorem full_design_rank :
    Module.finrank ℝ (LinearMap.range (design (fun i : Fin 16 => i.val))) = 5 := by
  have hinj : Function.Injective (design (fun i : Fin 16 => i.val)) := by
    intro x y h
    have hp : unpack x = unpack y := by
      apply five_point_unique
      intro d hd
      have hl : d < 16 := by simp at hd; omega
      exact congrFun h ⟨d, hl⟩
    simp only [unpack, BucketCostParams.mk.injEq] at hp
    funext i
    fin_cases i <;> simp_all
  rw [LinearMap.finrank_range_of_inj hinj]
  simp

/-- Even a different collection of four scalar probes cannot identify the vector. -/
theorem five_necessary {n : ℕ} (d : Fin n → ℕ) (h : Function.Injective (design d)) :
    5 ≤ n := by
  simpa using LinearMap.finrank_le_finrank_of_injective h

variable {Ω : Type*} [Fintype Ω]

/-- Weighted second moment of an estimation error. -/
def moment (w e : Ω → ℝ) : ℝ := ∑ i, w i * e i ^ 2

/-- Equal second moments and zero cross moment suffice for a centered secant error. -/
theorem slope_variance (w a b : Ω → ℝ) (s v : ℝ)
    (ha : moment w a = v) (hb : moment w b = v)
    (hab : ∑ i, w i * a i * b i = 0) :
    moment w (fun i => (b i - a i) / s) = 2 * v / s ^ 2 := by
  have he : moment w (fun i => b i - a i) =
      moment w b + moment w a - 2 * ∑ i, w i * a i * b i := by
    unfold moment
    rw [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by ring
  simp only [moment, div_pow, ← mul_div_assoc, ← sum_div]
  unfold moment at he ha hb
  rw [he, ha, hb, hab]
  ring

/-- Saturated design after permuting the singleton buckets first, then the
duplicated bucket, with the draft column last. -/
def designMinor (x : Fin 3 → ℝ) (i j : ℝ) : Matrix (Fin 3 ⊕ Fin 2) (Fin 3 ⊕ Fin 2) ℝ :=
  Matrix.fromBlocks 1 (Matrix.of fun k l => if l = 0 then 0 else x k) 0 !![1, i; 1, j]

/-- Squared design volume equals squared span. The unique best ordered pair
under equal positive noise variance is 8 and 15, with the stated exact ratios. -/
theorem widest_span {i j : ℕ} (hij : i < j) (hj : j ≤ 15) (hb : bucket i = bucket j)
    {v : ℝ} (hv : 0 < v) :
    (∀ x, (designMinor x i j).det ^ 2 = ((j : ℝ) - i) ^ 2) ∧
    (i = 8 ∧ j = 15 ∨ 2 * v / 49 < 2 * v / ((j : ℝ) - i) ^ 2) ∧
    2 * v = 49 * (2 * v / 49) ∧
    2 * v / 9 = (49 / 9) * (2 * v / 49) ∧ 2 * v / 4 = (49 / 4) * (2 * v / 49) := by
  refine ⟨fun x => ?_, ?_, by ring, by ring, by ring⟩
  · rw [designMinor, Matrix.det_fromBlocks_zero₂₁, Matrix.det_one, Matrix.det_fin_two]
    simp
  by_cases h : i = 8 ∧ j = 15
  · exact Or.inl h
  right
  have hs : j < i + 7 := by
    unfold bucket at hb
    split_ifs at hb <;> omega
  have h₁ : (i : ℝ) < j := by exact_mod_cast hij
  have h₂ : (j : ℝ) < i + 7 := by exact_mod_cast hs
  exact div_lt_div_of_pos_left (by positivity) (pow_pos (sub_pos.mpr h₁) 2)
    (by nlinarith)

/-- Intercept variance with the covariance correction for a reused endpoint.
For an independent anchor the final term vanishes. -/
theorem intercept_variance (w e z : Ω → ℝ) (d v u k : ℝ)
    (he : moment w e = v) (hz : moment w z = u) (hk : ∑ i, w i * e i * z i = k) :
    moment w (fun i => e i - d * z i) = v + d ^ 2 * u - 2 * d * k ∧
    moment w (fun i => e i - d * z i) ≤ v + d ^ 2 * u + 2 * |d * k| := by
  have eq : moment w (fun i => e i - d * z i) = v + d ^ 2 * u - 2 * d * k := by
    rw [← he, ← hz, ← hk]
    unfold moment
    rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by ring
  exact ⟨eq, by rw [eq]; linarith [neg_le_abs (d * k)]⟩

/-- Relative cost drift bounds the loss from optimizing nominal throughput.
Only the selected and competing depths need one-sided bounds. -/
theorem transfer_regret {x y a b A B ε : ℝ} (hy : 0 < y) (ha : 0 < a) (hb : 0 < b)
    (hA : 0 < A) (hB : 0 < B) (he : 0 ≤ ε) (he' : ε < 1)
    (hopt : y / b ≤ x / a) (hsel : A ≤ (1 + ε) * a) (halt : (1 - ε) * b ≤ B) :
    1 - (x / A) / (y / B) ≤ 2 * ε / (1 + ε) := by
  have hn : 1 - ε ≠ 0 := by linarith
  have hx : 0 < x := (div_pos_iff_of_pos_right ha).mp ((div_pos hy hb).trans_le hopt)
  have h : (1 - ε) / (1 + ε) ≤ (x / A) / (y / B) := by
    apply (le_div_iff₀ (div_pos hy hB)).mpr
    calc
      _ ≤ (1 - ε) / (1 + ε) * (y / ((1 - ε) * b)) :=
        mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left hy.le (by positivity) halt)
          (by positivity)
      _ = (y / b) / (1 + ε) := by field_simp
      _ ≤ (x / a) / (1 + ε) := div_le_div_of_nonneg_right hopt (by positivity)
      _ = x / ((1 + ε) * a) := by field_simp
      _ ≤ _ := div_le_div_of_nonneg_left hx.le hA hsel
  have ht : (1 - ε) / (1 + ε) + 2 * ε / (1 + ε) = 1 := by field_simp; ring
  linarith

end Hardware

section Calibration

variable {ι Ω : Type*} [Fintype ι] [Fintype Ω]

/-- Loss grouped by confidence cell, with a finite conditional sample space. -/
def brier (w y : ι → Ω → ℝ) (f : ι → ℝ) : ℝ :=
  ∑ i, ∑ j, w i j * (y i j - f i) ^ 2

/-- Finite conditional expectation removes the cross term separately in each bin. -/
theorem brier_decomposition (w y : ι → Ω → ℝ) (μ f : ι → ℝ)
    (h : ∀ i, ∑ j, w i j * (y i j - μ i) = 0) :
    brier w y f = brier w y μ + ∑ i, (∑ j, w i j) * (μ i - f i) ^ 2 := by
  unfold brier
  rw [← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  calc
    _ = (∑ j, w i j * (y i j - μ i) ^ 2) + (∑ j, w i j) * (μ i - f i) ^ 2 +
        2 * (μ i - f i) * (∑ j, w i j * (y i j - μ i)) := by
      rw [sum_mul, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
      exact sum_congr rfl fun j _ => by ring
    _ = _ := by rw [h]; ring

/-- Positive bin mass makes the optimal predictor unique on every supported bin. -/
theorem brier_unique (w y : ι → Ω → ℝ) (μ f : ι → ℝ)
    (h : ∀ i, ∑ j, w i j * (y i j - μ i) = 0) (hw : ∀ i, 0 < ∑ j, w i j) :
    brier w y f ≤ brier w y μ ↔ f = μ := by
  refine ⟨fun hf => ?_, fun he => by rw [he]⟩
  rw [brier_decomposition w y μ f h] at hf
  have hn (i : ι) (_ : i ∈ univ) : 0 ≤ (∑ j, w i j) * (μ i - f i) ^ 2 :=
    mul_nonneg (hw i).le (sq_nonneg _)
  have hz := (sum_eq_zero_iff_of_nonneg hn).mp (le_antisymm (by linarith) (sum_nonneg hn))
  funext i
  exact (sub_eq_zero.mp (sq_eq_zero_iff.mp
    ((mul_eq_zero.mp (hz i (mem_univ _))).resolve_left (hw i).ne'))).symm

/-- Pool two adjacent fitted levels with their sample masses. -/
def pool (u v a b : ℝ) : ℝ := (u * a + v * b) / (u + v)

/-- Exact strict decrease, including the additional benefit of separated true means. -/
theorem pool_identity {u v a b x y : ℝ} (hu : 0 < u) (hv : 0 < v)
    (hab : b < a) (hxy : x ≤ y) :
    let m := pool u v a b
    let gain := u * (a - x) ^ 2 + v * (b - y) ^ 2 - (u * (m - x) ^ 2 + v * (m - y) ^ 2)
    gain = u * v / (u + v) * ((a - b) ^ 2 + 2 * (a - b) * (y - x)) ∧ 0 < gain := by
  dsimp only
  have he : u * (a - x) ^ 2 + v * (b - y) ^ 2 -
      (u * (pool u v a b - x) ^ 2 + v * (pool u v a b - y) ^ 2) =
      u * v / (u + v) * ((a - b) ^ 2 + 2 * (a - b) * (y - x)) := by
    unfold pool
    field_simp
    ring
  exact ⟨he, he.symm ▸ (by positivity : 0 < u * v / (u + v) *
    ((a - b) ^ 2 + 2 * (a - b) * (y - x)))⟩

/-- Weighted mean on a nonempty block. -/
def blockMean (s : Finset ι) (w f : ι → ℝ) : ℝ :=
  (∑ i ∈ s, w i * f i) / ∑ i ∈ s, w i

omit [Fintype ι] in
private theorem block_change (s : Finset ι) (w μ f g : ι → ℝ) (a m : ℝ)
    (hs : 0 < ∑ i ∈ s, w i) (hf : ∀ i ∈ s, f i = a) (hg : ∀ i ∈ s, g i = m) :
    ∑ i ∈ s, (w i * (f i - μ i) ^ 2 - w i * (g i - μ i) ^ 2) =
      (∑ i ∈ s, w i) * ((a - blockMean s w μ) ^ 2 - (m - blockMean s w μ) ^ 2) := by
  calc
    _ = (∑ i ∈ s, w i) * (a ^ 2 - m ^ 2) + (∑ i ∈ s, w i * μ i) * (2 * (m - a)) := by
      rw [sum_mul, sum_mul, ← sum_add_distrib]
      exact sum_congr rfl fun i hi => by rw [hf i hi, hg i hi]; ring
    _ = _ := by unfold blockMean; field_simp; ring

variable [LinearOrder ι]

/-- A violating pair of ordered blocks changes to a common level, leaving all other bins
untouched. Allowing gaps also covers merges of adjacent blocks in a partition. -/
def PoolStep (w f g : ι → ℝ) : Prop :=
  ∃ (s t : Finset ι) (a b : ℝ), s.Nonempty ∧ t.Nonempty ∧
    (∀ i ∈ s, ∀ j ∈ t, i < j) ∧ b < a ∧
    (∀ i ∈ s, f i = a) ∧ (∀ i ∈ t, f i = b) ∧
    (∀ i ∈ s ∪ t, g i = pool (∑ k ∈ s, w k) (∑ k ∈ t, w k) a b) ∧
    (∀ i ∉ s ∪ t, g i = f i)

/-- Arbitrary block sizes and nonconstant ordered targets still give strict contraction. -/
theorem block_merge_strict {w μ f g : ι → ℝ} (hw : ∀ i, 0 < w i) (hm : Monotone μ)
    (step : PoolStep w f g) :
    moment w (fun i => g i - μ i) < moment w (fun i => f i - μ i) := by
  obtain ⟨s, t, a, b, hs, ht, ho, hab, ha, hb, hg, he⟩ := step
  have hu := sum_pos (fun i _ => hw i) hs
  have hv := sum_pos (fun j _ => hw j) ht
  have hd : Disjoint s t :=
    disjoint_left.mpr fun {i} hi hj => lt_irrefl i (ho i hi i hj)
  have hxy : blockMean s w μ ≤ blockMean t w μ := by
    unfold blockMean
    rw [div_le_div_iff₀ hu hv, sum_mul, mul_sum]
    refine sum_le_sum fun i hi => ?_
    rw [mul_sum, sum_mul]
    exact sum_le_sum fun j hj => by
      have h := mul_le_mul_of_nonneg_left (hm (ho i hi j hj).le)
        (mul_pos (hw i) (hw j)).le
      nlinarith
  let m := pool (∑ k ∈ s, w k) (∑ k ∈ t, w k) a b
  apply sub_pos.mp
  unfold moment
  rw [← sum_sub_distrib, ← sum_subset (subset_univ (s ∪ t))
    (fun i _ hi => by simp [he i hi]), sum_union hd,
    block_change s w μ f g a m hu ha (fun i hi => hg i (mem_union_left _ hi)),
    block_change t w μ f g b m hv hb (fun i hi => hg i (mem_union_right _ hi))]
  have hp := (pool_identity hu hv hab hxy).2
  dsimp only [m]
  linarith

/-- Induction over the actual sequence of PAV steps, including an already sorted input. -/
theorem pav_contraction {w μ f g : ι → ℝ} (hw : ∀ i, 0 < w i) (hm : Monotone μ)
    (path : Relation.ReflTransGen (PoolStep w) f g) :
    moment w (fun i => g i - μ i) ≤ moment w (fun i => f i - μ i) := by
  induction path with
  | refl => exact le_rfl
  | tail _ h ih => exact (block_merge_strict hw hm h).le.trans ih

/-- A dual certificate for the monotone projection. Positive multipliers flow only
along tight increasing constraints. The squared distance to every competitor pays
at least the squared displacement from the raw data. -/
theorem pav_projection (w f g y : ι → ℝ) (flow : ι → ι → ℝ) (hy : Monotone y)
    (ht : ∀ i j, flow i j = 0 ∨ (0 < flow i j ∧ i ≤ j ∧ g i = g j))
    (hk : ∀ i, w i * (f i - g i) = ∑ j, (flow i j - flow j i)) :
    moment w (fun i => f i - g i) + moment w (fun i => g i - y i) ≤
      moment w (fun i => f i - y i) := by
  have hc : 0 ≤ ∑ i, w i * (f i - g i) * (g i - y i) := by
    simp_rw [hk, sum_mul, sub_mul, sum_sub_distrib]
    rw [sum_comm (f := fun i j => flow j i * (g i - y i)), ← sum_sub_distrib]
    refine sum_nonneg fun i _ => ?_
    rw [← sum_sub_distrib]
    refine sum_nonneg fun j _ => ?_
    rcases ht i j with h | ⟨h, hij, he⟩
    · simp [h]
    · rw [he, ← mul_sub]
      exact mul_nonneg h.le (by linarith [hy hij])
  unfold moment
  rw [← sum_add_distrib]
  have eq : (∑ i, w i * (f i - y i) ^ 2) =
      (∑ i, (w i * (f i - g i) ^ 2 + w i * (g i - y i) ^ 2)) +
        2 * ∑ i, w i * (f i - g i) * (g i - y i) := by
    rw [mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  linarith

end Calibration

section Samples

variable {Ω : Type*} [Fintype Ω] {n : ℕ}

/-- Orthogonal centered errors with common variance v give this exact MSE for
any linear estimator. Off-diagonal covariance would survive the double sum. -/
theorem linear_mse (w : Ω → ℝ) (e : Fin n → Ω → ℝ) (a : Fin n → ℝ) (v : ℝ)
    (h : ∀ i j, ∑ z, w z * e i z * e j z = if i = j then v else 0) :
    moment w (fun z => ∑ i, a i * e i z) = v * ∑ i, a i ^ 2 := by
  calc
    _ = ∑ i, ∑ j, (a i * a j) * ∑ z, w z * e i z * e j z := by
      simp only [moment, sq, sum_mul, mul_sum]
      rw [sum_comm]
      refine sum_congr rfl fun i _ => ?_
      rw [sum_comm]
      refine sum_congr rfl fun j _ => sum_congr rfl fun z _ => ?_
      ring
    _ = _ := by
      simp [h, mul_ite, sq, mul_comm v, sum_mul]

/-- The arithmetic mean attains the lower bound for all unbiased linear rules
on n uncorrelated prompt labels, independent of the prompt length. -/
theorem mean_efficiency (w : Ω → ℝ) (e : Fin n → Ω → ℝ) (a : Fin n → ℝ) (v : ℝ)
    (hn : 0 < n) (hv : 0 ≤ v) (ha : ∑ i, a i = 1)
    (h : ∀ i j, ∑ z, w z * e i z * e j z = if i = j then v else 0) :
    moment w (fun z => ∑ i, (1 / (n : ℝ)) * e i z) = v / n ∧
      v / n ≤ moment w (fun z => ∑ i, a i * e i z) := by
  rw [linear_mse w e _ v h, linear_mse w e a v h]
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  have hs : (∑ _ : Fin n, (1 / (n : ℝ)) ^ 2) = 1 / (n : ℝ) := by
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  rw [hs, ← mul_one_div v]
  refine ⟨rfl, mul_le_mul_of_nonneg_left ?_ hv⟩
  have hsq : 0 ≤ ∑ i, (a i ^ 2 - (2 / n) * a i + (1 / (n : ℝ)) ^ 2) := by
    refine sum_nonneg fun i _ => ?_
    convert! sq_nonneg (a i - 1 / (n : ℝ)) using 1
    ring
  rw [sum_add_distrib, sum_sub_distrib, ← mul_sum, ha, hs] at hsq
  rw [show (2 : ℝ) / n = 2 * (1 / (n : ℝ)) by ring] at hsq
  linarith

/-- m observations per cell in a balanced B-cell design give the M/B advantage. -/
theorem sample_separation {N M B m v : ℝ} (hN : 0 < N) (hB : 0 < B) (hv : 0 < v)
    (hM : B < M) (hbal : m * B = N * M) :
    v / m = B * v / (N * M) ∧ v / N = M / B * (v / m) ∧ v / m < v / N := by
  have hl : N < m := lt_of_mul_lt_mul_right (by rw [hbal]; gcongr) hB.le
  have hm := hN.trans hl
  have hp := hB.trans hM
  exact ⟨by rw [← hbal]; field_simp, by field_simp; nlinarith [congrArg (v * ·) hbal],
    div_lt_div_of_pos_left hv hN hl⟩

/-- Five prompts yield 160 samples per bin and a 32-fold gain over five labels. -/
theorem qfn_budget : 5 * 256 / 8 = (160 : ℕ) ∧
    ∀ v : ℝ, 8 * v / (5 * 256) = v / 160 ∧ v / 5 = 32 * (v / 160) :=
  ⟨by decide, fun _ => ⟨by ring, by ring⟩⟩

end Samples

section Startup

/-- Strict log concavity favors balanced rates at a fixed arithmetic mean. -/
theorem log_mix {x y t : ℝ} (hx : 0 < x) (hy : 0 < y) (hne : x ≠ y)
    (ht : 0 < t) (ht' : t < 1) :
    t * Real.log x + (1 - t) * Real.log y < Real.log (t * x + (1 - t) * y) :=
  strictConcaveOn_log_Ioi.2 hx hy hne ht (sub_pos.mpr ht') (by ring)

/-- Both bounds touch at unit throughput. -/
theorem log_sandwich {r : ℝ} (hr : 0 < r) :
    1 - r ≤ -Real.log r ∧ -Real.log r ≤ (1 - r) / r := by
  have hi := Real.log_le_sub_one_of_pos (inv_pos.mpr hr)
  rw [Real.log_inv] at hi
  rw [sub_div, div_self hr.ne', one_div]
  exact ⟨by linarith [Real.log_le_sub_one_of_pos hr], hi⟩

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- A finite rate floor over prompts. -/
def floorRate (r : ι → ℝ) : ℝ := univ.inf' univ_nonempty r

/-- Worst prompt regret. -/
def worst (r : ι → ℝ) : ℝ := univ.sup' univ_nonempty (fun i => 1 - r i)

private theorem worst_eq (r : ι → ℝ) : worst r = 1 - floorRate r := by
  obtain ⟨i, hi, h⟩ := exists_mem_eq_inf' univ_nonempty r
  exact le_antisymm (sup'_le _ _ fun j hj =>
    sub_le_sub_left (inf'_le _ hj) _) (by
      unfold floorRate
      rw [h]
      exact le_sup' (fun j => 1 - r j) hi)

/-- Optimizing the floor is equivalent to minimizing worst regret, including ties. -/
theorem minimax_iff {D : Type*} (r : D → ι → ℝ) (d : D) :
    (∀ k, worst (r d) ≤ worst (r k)) ↔ (∀ k, floorRate (r k) ≤ floorRate (r d)) := by
  simp only [worst_eq, sub_le_sub_iff_left]

/-- Sum of log losses dominates both total and worst regret. Dividing by prompt
count only bounds the mean directly. -/
theorem regret_vs_log (r : ι → ℝ) (h : ∀ i, 0 < r i ∧ r i ≤ 1) :
    worst r ≤ ∑ i, (1 - r i) ∧ ∑ i, (1 - r i) ≤ ∑ i, -Real.log (r i) := by
  exact ⟨sup'_le _ _ fun i hi =>
    single_le_sum (f := fun j => 1 - r j) (fun j _ => sub_nonneg.mpr (h j).2) hi,
    sum_le_sum fun i _ => (log_sandwich (h i).1).1⟩

/-- Normalized three-prompt witness. Each column has a unit-rate winner. -/
def witnessRates : Fin 3 → Fin 3 → ℝ :=
  ![![1, 1, 89/100], ![96/100, 96/100, 96/100], ![1/2, 1/2, 1]]

/-- The unique product winner loses 11 percent. The unique safest row loses four. -/
theorem startup_separation :
    (∀ d : Fin 3, d ≠ 0 → (∏ i, witnessRates d i) < ∏ i, witnessRates 0 i) ∧
    (∀ d : Fin 3, d ≠ 1 → worst (witnessRates 1) < worst (witnessRates d)) ∧
    1 / 10 < worst (witnessRates 0) ∧ worst (witnessRates 1) < 1 / 20 := by
  have hw (d : Fin 3) : worst (witnessRates d) =
      max (1 - witnessRates d 0) (max (1 - witnessRates d 1) (1 - witnessRates d 2)) := by
    unfold worst
    apply le_antisymm
    · refine sup'_le _ _ fun i _ => ?_
      fin_cases i
      · exact le_max_left _ _
      · exact (le_max_left _ _).trans (le_max_right _ _)
      · exact (le_max_right _ _).trans (le_max_right _ _)
    · exact max_le (le_sup' (fun i => 1 - witnessRates d i) (mem_univ 0))
        (max_le (le_sup' (fun i => 1 - witnessRates d i) (mem_univ 1)) (le_sup' (fun i => 1 - witnessRates d i) (mem_univ 2)))
  simp only [hw]
  norm_num [Fin.forall_fin_succ, Fin.prod_univ_succ, witnessRates, max_def]

/-- A high probe reveals all lower clipped outcomes. Its excess startup regret
must be covered by continuation savings. Equal fees preserve minimax ordering. -/
theorem start_high_coupling (r s : ι → ℝ) (a b : ℝ) (ha : 0 < a)
    (d H : ℕ) (hd : d ≤ H) :
    (∀ L : ℕ, min (min L H) d = min L d) ∧
    (∀ c : ℝ, (univ.sup' univ_nonempty fun i => a * (1 - r i) + b) ≤
      (univ.sup' univ_nonempty fun i => a * (1 - s i) + c) ↔
        a * (worst r - worst s) ≤ c - b) ∧
    ((univ.sup' univ_nonempty fun i => a * (1 - r i) + b) ≤
      (univ.sup' univ_nonempty fun i => a * (1 - s i) + b) ↔ worst r ≤ worst s) := by
  have eq (u : ι → ℝ) (b : ℝ) :
      (univ.sup' univ_nonempty fun i => a * (1 - u i) + b) = a * worst u + b := by
    obtain ⟨i, hi, he⟩ := exists_mem_eq_sup' univ_nonempty (fun j => 1 - u j)
    apply le_antisymm
    · exact sup'_le _ _ fun j hj => add_le_add_left
        (mul_le_mul_of_nonneg_left (le_sup' (fun k => 1 - u k) hj) ha.le) _
    · unfold worst
      rw [he]
      exact le_sup' (fun k => a * (1 - u k) + b) hi
  refine ⟨fun L => by rw [min_assoc, min_eq_right hd], fun c => ?_, by simp [eq, ha]⟩
  rw [eq, eq]
  constructor <;> intro h <;> linarith

end Startup

section Decisions

variable {Ω D : Type*} [Fintype Ω]

/-- Expected progress of a stopping rule on finite confidence paths. The factors
are conditional on survival to that hop. -/
def progress (w : Ω → ℝ) (p : Ω → ℕ → ℝ) (stop : Ω → ℕ) : ℝ :=
  ∑ z, w z * (1 + ∑ k ∈ range (stop z), ∏ j ∈ range (k + 1), p z j)

/-- Expected transaction time under the same rule and path weights. -/
def timeCost (w : Ω → ℝ) (T : ℕ → ℝ) (stop : Ω → ℕ) : ℝ :=
  ∑ z, w z * T (stop z)

/-- For a fixed law and feasible policy class, the true optimum is exactly the
zero-residual Dinkelbach certificate computed from the two factors. -/
theorem factorization (w : Ω → ℝ) (T : ℕ → ℝ) (p : Ω → ℕ → ℝ) (stop : D → Ω → ℕ)
    (R C : D → ℝ) (hC : ∀ d, 0 < C d)
    (hr : ∀ d, R d = progress w p (stop d)) (hc : ∀ d, C d = timeCost w T (stop d)) (a : D) :
    (∀ d, R d / C d ≤ R a / C a) ↔
      ∃ price : ℝ, progress w p (stop a) - price * timeCost w T (stop a) = 0 ∧
        ∀ d, progress w p (stop d) - price * timeCost w T (stop d) ≤ 0 := by
  simp_rw [← hr, ← hc]
  constructor
  · exact fun h => ⟨R a / C a, by rw [div_mul_cancel₀ _ (hC a).ne', sub_self],
      fun d => sub_nonpos.mpr ((div_le_iff₀ (hC d)).mp (h d))⟩
  · rintro ⟨price, he, h⟩ d
    rw [(div_eq_iff (hC a).ne').mpr (sub_eq_zero.mp he)]
    exact (div_le_iff₀ (hC d)).mpr (sub_nonpos.mp (h d))

/-- Surplus from drafting the next hop before observing its confidence. Index k
counts remaining hops after this one. Continuation can always be declined. -/
def advantage (w p : ℕ → Ω → ℝ) (charge : ℕ → ℝ) : ℕ → ℝ → ℝ
  | 0, x => (∑ z, w 0 z * (x * p 0 z)) - charge 0
  | k + 1, x => (∑ z, w (k+1) z * (x * p (k+1) z +
      max 0 (advantage w p charge k (x * p (k+1) z)))) - charge (k+1)

/-- Under exogenous hop laws the positive continuation region is an upper set in
prefix survival. On any finite grid this gives a single cut per hop. -/
theorem threshold_order (w p : ℕ → Ω → ℝ) (charge : ℕ → ℝ)
    (hw : ∀ k z, 0 ≤ w k z) (hp : ∀ k z, 0 ≤ p k z) (n : ℕ) :
    Monotone (advantage w p charge n) := by
  induction n with
  | zero =>
    intro x y h
    simp only [advantage]
    exact sub_le_sub_right (by
      exact sum_le_sum fun z _ =>
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h (hp 0 z)) (hw 0 z)) _
  | succ n ih =>
    intro x y h
    simp only [advantage]
    apply sub_le_sub_right
    refine sum_le_sum fun z _ => mul_le_mul_of_nonneg_left ?_ (hw _ z)
    have hm := mul_le_mul_of_nonneg_right h (hp (n+1) z)
    exact add_le_add hm (max_le_max le_rfl (ih hm))

end Decisions

section Gate

/-- Arbitrary training code sees a restriction to the frozen TRAIN indices.
Changing any other row cannot affect startup, thresholds or the selected model. -/
theorem train_only {ι Row Policy : Type*} (train : Set ι) (fit : (train → Row) → Policy)
    {x y : ι → Row} (h : Set.EqOn x y train) :
    fit (fun i => x i) = fit (fun i => y i) :=
  congrArg fit (funext fun i => h i.property)

/-- The inclusive economic test uses the unsmoothed best control. -/
theorem admissible_iff {best selected τ : ℝ} (hb : 0 < best) :
    1 - selected / best ≤ τ ↔ (1 - τ) * best ≤ selected := by
  rw [← le_div_iff₀ hb]
  constructor <;> intro h <;> linarith

/-- A matched loss bound and coverage give only a partial guarantee. The upper
endpoint charges every unsupported example its full unit loss. -/
theorem coverage_bounds {ι : Type*} [Fintype ι] (s : Finset ι)
    (loss : ι → ℝ) (τ : ℝ) (h : ∀ i, 0 ≤ loss i ∧ loss i ≤ 1)
    (hm : ∀ i ∈ s, loss i ≤ τ) :
    ∑ i ∈ s, loss i ≤ ∑ i, loss i ∧
    ∑ i, loss i ≤ s.card * τ + ((Fintype.card ι : ℝ) - s.card) := by
  classical
  have hc : (sᶜ.card : ℝ) = (Fintype.card ι : ℝ) - s.card := by
    rw [card_compl, Nat.cast_sub (card_le_univ _)]
  rw [← sum_add_sum_compl s]
  refine ⟨le_add_of_nonneg_right (sum_nonneg fun i _ => (h i).1), add_le_add ?_ ?_⟩
  · simpa using sum_le_sum hm
  · rw [← hc]
    simpa using sum_le_sum (s := sᶜ) (fun i _ => (h i).2)

/-- Two multiplicative economic comparisons compose with an exact cross term. -/
theorem compose_band {x y z a b : ℝ} (ha : a ≤ 1)
    (hx : (1 - a) * y ≤ x) (hy : (1 - b) * z ≤ y) :
    (1 - (a + b - a * b)) * z ≤ x := by
  calc
    _ = (1 - a) * ((1 - b) * z) := by ring
    _ ≤ _ := (mul_le_mul_of_nonneg_left hy (sub_nonneg.mpr ha)).trans hx

/-- Even two exact five-percent ties can lose 9.75 percent end to end. -/
theorem band_not_transitive :
    ∃ x y z : ℝ, 0 < x ∧ x ≤ y ∧ y ≤ z ∧
      (1 - 1/20) * y ≤ x ∧ (1 - 1/20) * z ≤ y ∧ x < (1 - 1/20) * z ∧
      1 - x / z = 39/400 :=
  ⟨361/400, 19/20, 1, by norm_num⟩

/-- Two equal-time windows with reversed action advantages. -/
def twoWindow (world first second : Bool) : ℝ :=
  (if first = world then 2 else 1) + (if second = world then 1 else 2)

/-- Fixed controls are identical in both worlds, yet the same switching policy
passes in one and fails in the other. Thus no fixed report certifies this gate. -/
theorem fixed_controls_insufficient :
    (∀ d, twoWindow true d d = 3 ∧ twoWindow false d d = 3) ∧
    1 - twoWindow true true false / 3 ≤ 1/20 ∧
    1/20 < 1 - twoWindow false true false / 3 := by
  norm_num [Bool.forall_bool, twoWindow]

end Gate

end

end MLResearch.MTPOptimalTrainingAndCalibrationRegime
