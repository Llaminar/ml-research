/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.InnerProductSpace.PiL2

/-! # Block, predictor and frequency-band certificates for individual pooled keys -/

namespace MLResearch.QFNSubByteDeltaAndBandCascade

open Finset
open scoped InnerProductSpace

/-- Prepared pooled key with 128 real coordinates. -/
abbrev Key := EuclideanSpace ℝ (Fin 128)

/-- K32 stores four consecutive 32-coordinate payloads. -/
theorem k32_energy (e : Key) : ‖e‖^2 =
    ∑ b : Fin 4, ∑ j : Fin 32, (e (finProdFinEquiv (b,j)))^2 := by
  rw [EuclideanSpace.real_norm_sq_eq, ← Equiv.sum_comp (finProdFinEquiv (m := 4) (n := 32)),
    Fintype.sum_prod_type]

/-- Squared half-step certificate with a separate error amplitude in each block. -/
theorem k32_certificate (e : Key) (w : Fin 4 → ℝ)
    (h : ∀ b (j : Fin 32), |e (finProdFinEquiv (b,j))| ≤ w b) :
    ‖e‖^2 ≤ ∑ b, 32*(w b)^2 := by
  rw [k32_energy]
  apply sum_le_sum
  intro b _
  calc
    _ ≤ ∑ _ : Fin 32, (w b)^2 := sum_le_sum fun j _ => by
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (h b j) 2
    _ = _ := by simp

/-- With three zero half-steps, the certified radius is exactly half the global one. -/
theorem one_hot_radius (w : ℝ) (hw : 0 < w) (hot : Fin 4) :
    Real.sqrt (128*w^2) = 2*Real.sqrt (∑ b : Fin 4, 32*(if b = hot then w else 0)^2) ∧
    0 < Real.sqrt (128*w^2) := by
  have hs : (∑ b : Fin 4, 32*(if b = hot then w else 0)^2) = 32*w^2 := by
    rw [sum_eq_single hot] <;> simp_all
  rw [hs]
  constructor
  · nlinarith [Real.sq_sqrt (show 0 ≤ 128*w^2 by positivity),
      Real.sq_sqrt (show 0 ≤ 32*w^2 by positivity), Real.sqrt_nonneg (128*w^2), Real.sqrt_nonneg (32*w^2)]
  · positivity

/-- Identical peaks produce identical decoded coordinates for any deterministic codec. -/
theorem equal_peak_reconstruction (decode : ℝ → ℝ → ℝ) (x : Fin 128 → ℝ)
    (peak : Fin 4 → ℝ) (p : ℝ) (h : ∀ b, peak b = p) :
    (fun j => x j - decode (peak (finProdFinEquiv.symm j : Fin 4 × Fin 32).1) (x j)) =
      fun j => x j - decode p (x j) := by simp [h]

/-- Actual INT4 half-up rounding witness. The hot block contains 14 and 1, each
cold block one 1. All other coordinates are zero. Four unit errors shrink to one. -/
theorem k32_actual_witness :
    let q := fun (step x : ℚ) => step * (⌊x/step+1/2⌋ : ℤ)
    let hot := (14-q 2 14)^2 + (1-q 2 1)^2
    hot + 3*(1-q 2 1)^2 = 4 ∧ hot + 3*(1-q (1/7) 1)^2 = 1 := by norm_num

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Least-squares lag-one predictor coefficient, using the available reference key. -/
noncomputable def coeff (x y : E) : ℝ := ⟪x,y⟫_ℝ / ‖y‖^2

/-- The quadratic cost difference is exactly the squared displacement from the optimum. -/
theorem predictor_optimum (x y : E) (hy : y ≠ 0) (a : ℝ) :
    ‖x-a • y‖^2 = ‖x-coeff x y • y‖^2 + (a-coeff x y)^2*‖y‖^2 := by
  simp only [norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, coeff]
  field_simp [norm_ne_zero_iff.mpr hy]
  ring

/-- The projection remainder is the exact sine component of the key. -/
theorem spherical_residual (x y : E) (hy : y ≠ 0) (c : ℝ)
    (hc : ⟪x,y⟫_ℝ = c*‖x‖*‖y‖) :
    ‖x-coeff x y • y‖^2 = (1-c^2)*‖x‖^2 := by
  simp only [norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, coeff, hc]
  field_simp [norm_ne_zero_iff.mpr hy]
  ring

/-- Exact rational squared endpoints. The upper norm factor rounds to 0.67. -/
theorem qfn_cosine_interval (c : ℝ) (lo : 74/100 ≤ c) (hi : c ≤ 82/100) :
    3276/10000 ≤ 1-c^2 ∧ 1-c^2 ≤ 4524/10000 := by
  constructor <;> nlinarith [mul_nonneg (sub_nonneg.mpr hi) (show 0 ≤ 82/100+c by linarith),
    mul_nonneg (sub_nonneg.mpr lo) (show 0 ≤ c+74/100 by linarith)]

/-- In feedback mode the encoder predicts from the decoder's reconstruction. -/
def closed (x : ℕ → E) (a : ℕ → ℝ) (Q : E → E) : ℕ → E
  | 0 => Q (x 0)
  | n+1 => let p := a n • closed x a Q n
           p + Q (x (n+1)-p)

/-- Feedback cancels the entire past reconstruction error algebraically. -/
theorem closed_local_error (x : ℕ → E) (a : ℕ → ℝ) (Q : E → E) (n : ℕ) :
    let r := x (n+1)-a n • closed x a Q n
    x (n+1)-closed x a Q (n+1) = r-Q r := by dsimp [closed]; abel

/-- A uniform one-step codec bound holds at every position independent of segment length. -/
theorem closed_uniform (x : ℕ → E) (a : ℕ → ℝ) (Q : E → E) (b : ℝ)
    (hb : ∀ z, ‖z-Q z‖ ≤ b) (n : ℕ) : ‖x n-closed x a Q n‖ ≤ b := by
  cases n with
  | zero => exact hb _
  | succ n => rw [closed_local_error]; exact hb _

/-- Open-loop prediction codes innovations against the true preceding key. -/
def openLoop (x : ℕ → E) (a : ℝ) (Q : E → E) : ℕ → E
  | 0 => Q (x 0)
  | n+1 => a • openLoop x a Q n + Q (x (n+1)-a • x n)

/-- Open-loop error recurrence retains the previous reconstruction error. -/
theorem open_recurrence (x : ℕ → E) (a : ℝ) (Q : E → E) (n : ℕ) :
    let r := x (n+1)-a • x n
    x (n+1)-openLoop x a Q (n+1) = a • (x n-openLoop x a Q n) + (r-Q r) := by
  dsimp only [openLoop]
  rw [smul_sub]
  abel

/-- Geometric convolution of the individual innovation errors, including anchor error. -/
theorem open_geometric (err innov : ℕ → E) (a : ℝ) (h0 : err 0 = innov 0)
    (hs : ∀ n, err (n+1) = a • err n + innov (n+1)) (n : ℕ) :
    ‖err n‖ ≤ ∑ i ∈ range (n+1), |a|^(n-i)*‖innov i‖ := by
  induction n with
  | zero => simp [h0]
  | succ n ih =>
    rw [hs, sum_range_succ]
    apply (norm_add_le ..).trans
    simp only [norm_smul, Real.norm_eq_abs, Nat.sub_self, pow_zero, one_mul]
    apply add_le_add_left
    apply (mul_le_mul_of_nonneg_left ih (abs_nonneg a)).trans
    rw [mul_sum]
    apply sum_le_sum
    intro i hi
    have h : n+1-i = n-i+1 := by have := mem_range.mp hi; omega
    rw [h, pow_succ]
    exact le_of_eq (by ring)

/-- An open-loop unit gain with aligned unit innovations incurs unbounded linear drift. -/
theorem open_drift (n : ℕ) :
    (n : ℝ)+1 - openLoop (fun i => (i:ℝ)+1) 1 (fun _ => 0) n = n+1 := by
  have h : openLoop (fun i => (i:ℝ)+1) 1 (fun _ => 0) n = 0 := by
    induction n with | zero => rfl | succ n ih => simp [openLoop, ih]
  simp [h]

/-- One full anchor and L-1 packed steps amortized over a complete segment. -/
theorem anchor_bytes (b metadata L : ℚ) (h : 0 < L) :
    let step := 128*b/8+metadata
    (512+(L-1)*step)/L = step+(512-step)/L := by dsimp; field_simp; ring

/-- Exact anchor break-even, including the step metadata. -/
theorem anchor_crossover (step L : ℚ) (h : 0 < L) :
    step+(512-step)/L < 134 ↔ 512-step < (134-step)*L := by
  rw [← lt_sub_iff_add_lt', div_lt_iff₀ h]

/-- INT5/INT6 with six metadata bytes require at least 9/13 keys per segment. -/
theorem anchor_lengths (L : ℕ) :
    (426 < 48*L ↔ 9 ≤ L) ∧ (410 < 32*L ↔ 13 ≤ L) := by omega

/-- Gather the 104 retained coordinates first and the 24 omitted ones last. -/
theorem band_decomposition (q k : Fin (104+24) → ℝ) :
    (∑ i, q i*k i) = (∑ i : Fin 104, q (Fin.castAdd 24 i)*k (Fin.castAdd 24 i)) +
      ∑ i : Fin 24, q (Fin.natAdd 104 i)*k (Fin.natAdd 104 i) := Fin.sum_univ_add ..

/-- Joint high-band skip radius for an arbitrary head mask. -/
theorem band_skip (q : Fin 4 → EuclideanSpace ℝ (Fin 24)) (k : EuclideanSpace ℝ (Fin 24))
    (s : Finset (Fin 4)) : |∑ i ∈ s, ⟪q i,k⟫_ℝ| ≤ ‖∑ i ∈ s, q i‖*‖k‖ := by
  rw [← sum_inner]; exact abs_real_inner_le_norm ..

/-- Parallel high-band vectors saturate the skip radius. -/
theorem band_aligned (v : E) : |⟪v,v⟫_ℝ| = ‖v‖*‖v‖ := by
  rw [real_inner_self_eq_norm_sq, abs_of_nonneg (sq_nonneg _), pow_two]

/-- At fixed total norm and query high norm the L3 radius is almost twice L23's. -/
theorem band_energy_obstruction :
    (19/10:ℝ)*Real.sqrt (4293/100000) < Real.sqrt (1656/10000) ∧
    Real.sqrt (1656/10000) < 2*Real.sqrt (4293/100000) := by
  have h := Real.sq_sqrt (show (0:ℝ) ≤ 4293/100000 by norm_num)
  have g := Real.sq_sqrt (show (0:ℝ) ≤ 1656/10000 by norm_num)
  constructor <;> nlinarith [Real.sqrt_nonneg (4293/100000), Real.sqrt_nonneg (1656/10000),
    sq_nonneg (Real.sqrt (1656/10000) - 19/10*Real.sqrt (4293/100000)),
    sq_nonneg (2*Real.sqrt (4293/100000) - Real.sqrt (1656/10000))]

/-- Bytes saved by fetching the high band conditionally. -/
theorem band_crossover (lo hi full p : ℚ) (hh : 0 < hi) :
    lo+p*hi < full ↔ p < (full-lo)/hi := by rw [lt_div_iff₀ hh]; constructor <;> intro h <;> linarith

/-- Replay fractions use the entire bank as denominator. -/
theorem cascade_bytes (n n₁ n₂ b₁ b₂ : ℚ) (hn : 0 < n) :
    (n*b₁+n₁*b₂+n₂*512)/n = b₁+(n₁/n)*b₂+(n₂/n)*512 := by field_simp

/-- Allowable excess replay over INT8, in absolute fractions of pools. -/
theorem bitwidth_crossover (a₅ a₆ a₈ : ℚ) :
    (86+512*a₅ < 134+512*a₈ ↔ a₅-a₈ < 3/32) ∧
    (102+512*a₆ < 134+512*a₈ ↔ a₆-a₈ < 1/16) := by
  constructor <;> constructor <;> intro h <;> linarith

open scoped Classical in
/-- Expanding a frozen score bank preserves every Kth-threshold lower certificate. -/
theorem horizon_threshold (u v : Finset ℕ) (hu : u ⊆ v) (s : ℕ → ℝ) (t t' : ℝ) (K : ℕ)
    (h : K ≤ (u.filter fun i => t ≤ s i).card)
    (h' : (v.filter fun i => t' < s i).card < K) : t ≤ t' := by
  by_contra! hlt
  have sub : (u.filter fun i => t ≤ s i) ⊆ v.filter fun i => t' < s i := by
    intro i hi
    obtain ⟨hi,hs⟩ := mem_filter.mp hi
    exact mem_filter.mpr ⟨hu hi, hlt.trans_le hs⟩
  exact (not_lt_of_ge (h.trans (card_le_card sub))) h'

open scoped Classical in
/-- For a fixed cohort and upper bounds, raising the threshold increases the resolved fraction. -/
theorem horizon_defout (u : Finset ℕ) (hi : ℕ → ℝ) (a b : ℝ) (h : a ≤ b) :
    ((u.filter fun i => hi i < a).card : ℚ)/u.card ≤ ((u.filter fun i => hi i < b).card : ℚ)/u.card := by
  apply div_le_div_of_nonneg_right _ (by positivity)
  have hsub : (u.filter fun i => hi i < a) ⊆ u.filter fun i => hi i < b := by
    intro i hi'
    exact mem_filter.mpr ⟨(mem_filter.mp hi').1, (mem_filter.mp hi').2.trans_le h⟩
  exact_mod_cast card_le_card hsub

/-- Extra pools can dilute a resolving fraction even when more old pools qualify. -/
theorem dilution_witness :
    let lo := fun i : ℕ => if i = 0 then 1 else if i = 1 then 0 else 2
    let hi := fun i : ℕ => if i < 2 then lo i else 3
    ((range 2).image lo).max' (by simp) = 1 ∧ ((range 8).image lo).max' (by simp) = 2 ∧
    ((range 2).filter (fun i => hi i < 1)).card = 1 ∧
    ((range 8).filter (fun i => hi i < 2)).card = 2 ∧ (2/8:ℚ) < 1/2 := by exact ⟨by decide, by decide, by decide, by decide, by norm_num⟩

/-- 16K, 64K and 262K have different selected tail masses. -/
theorem horizon_tail :
    (512/4096:ℚ) = 1/8 ∧ (512/16384:ℚ) = 1/32 ∧ (512/65536:ℚ) = 1/128 := by norm_num

/-- In integer replay counts the strict budget scales with horizon. -/
theorem horizon_bitwidth_budgets (r₅ r₆ r₈ : ℕ) :
    let cheaper := fun (n b r : ℕ) => b*n+512*r < 134*n+512*r₈
    (cheaper 4096 86 r₅ ↔ r₅ < r₈+384) ∧ (cheaper 4096 102 r₆ ↔ r₆ < r₈+256) ∧
    (cheaper 16384 86 r₅ ↔ r₅ < r₈+1536) ∧ (cheaper 16384 102 r₆ ↔ r₆ < r₈+1024) ∧
    (cheaper 65536 86 r₅ ↔ r₅ < r₈+6144) ∧ (cheaper 65536 102 r₆ ↔ r₆ < r₈+4096) := by
  dsimp only
  omega

end MLResearch.QFNSubByteDeltaAndBandCascade
