/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Exact rounding thresholds for softmax tile skipping

Binary16 weights use the uniform grid from zero through the smallest normal.
Binary32 denominator updates use the upper spacing of the accumulator's binade.
Both grids round to nearest with ties to an even significand. All exponentials
in the local-maximum output model are real exponentials.
-/

namespace MLResearch.QSAExactIEEEUnderflowAndAbsorption

noncomputable section

/-- The least positive binary16 subnormal, also the spacing of the subnormal grid. -/
def minSubnormal16 : ℝ := (2 : ℝ) ^ (-24 : ℤ)

/-- The midpoint between positive zero and the least positive binary16 subnormal. -/
def subnormalTie16 : ℝ := (2 : ℝ) ^ (-25 : ℤ)

/-- The least positive normal binary16 value. -/
def minNormal16 : ℝ := (2 : ℝ) ^ (-14 : ℤ)

/-- The midpoint between binary16 significands 1023 and 1024 on the subnormal grid. -/
def ftzTie16 : ℝ := (2 : ℝ) ^ (-14 : ℤ) - (2 : ℝ) ^ (-25 : ℤ)

/-- The classic power-of-two weight scale applied before binary16 conversion. -/
def classicScale16 : ℝ := (2 : ℝ) ^ (-7 : ℤ)

/-- The exact nonnegative rounding cell of binary16 positive zero. -/
def IsRN16Zero (x : ℝ) : Prop := 0 ≤ x ∧ x ≤ subnormalTie16

/-- The inputs which give positive zero after binary16 rounding and subnormal flushing. -/
def IsFTZAfterRN16Zero (x : ℝ) : Prop := 0 ≤ x ∧ x < ftzTie16

private def nearestEvenIndex (x : ℝ) : ℤ :=
  let k := ⌊x⌋
  if x < (k : ℝ) + 1 / 2 ∨ x = (k : ℝ) + 1 / 2 ∧ k % 2 = 0 then k else k + 1

/-- RN-even on the binary16 grid covering the interval from zero to the smallest normal. -/
def roundF16Subnormal (x : ℝ) : ℝ :=
  (nearestEvenIndex (x / minSubnormal16) : ℝ) * minSubnormal16

/-- Round on the nonnegative binary16 subnormal grid, then flush subnormal results to zero. -/
def roundF16SubnormalFTZ (x : ℝ) : ℝ :=
  let r := roundF16Subnormal x
  if r < minNormal16 then 0 else r

private theorem index_le_iff (x : ℝ) (k : ℤ) :
    nearestEvenIndex x ≤ k ↔ x < (k : ℝ) + 1 / 2 ∨ x = (k : ℝ) + 1 / 2 ∧ k % 2 = 0 := by
  rcases lt_trichotomy ⌊x⌋ k with h | h | h
  · have hx : x < (k : ℝ) := Int.floor_lt.mp h
    have hk : ⌊x⌋ + 1 ≤ k := by omega
    have hl : nearestEvenIndex x ≤ k := by
      simp only [nearestEvenIndex]
      split <;> omega
    exact ⟨fun _ => Or.inl (by linarith), fun _ => hl⟩
  · simp only [nearestEvenIndex, h]
    split <;> simp_all
  · have hk : k + 1 ≤ ⌊x⌋ := by omega
    have hx : (k : ℝ) + 1 ≤ x := by exact_mod_cast Int.le_floor.mp hk
    have hl : ¬ nearestEvenIndex x ≤ k := by
      simp only [nearestEvenIndex]
      split <;> omega
    constructor
    · exact fun hle => (hl hle).elim
    · rintro (hlt | ⟨heq, _⟩) <;> linarith

private theorem index_eq_of_cell {x : ℝ} {k : ℤ}
    (hlo : ¬ (x < ((k - 1 : ℤ) : ℝ) + 1 / 2 ∨
      x = ((k - 1 : ℤ) : ℝ) + 1 / 2 ∧ (k - 1) % 2 = 0))
    (hhi : x < (k : ℝ) + 1 / 2 ∨ x = (k : ℝ) + 1 / 2 ∧ k % 2 = 0) :
    nearestEvenIndex x = k := by
  have hl := mt (index_le_iff x (k - 1)).mp hlo
  have hu := (index_le_iff x k).mpr hhi
  omega

private theorem step16_pos : 0 < minSubnormal16 := by norm_num [minSubnormal16]

private theorem ftzTie16_pos : 0 < ftzTie16 := by norm_num [ftzTie16]

/-- The exact half-subnormal tie belongs to positive zero. -/
theorem roundF16Subnormal_eq_zero_iff {x : ℝ} (hx : 0 ≤ x) :
    roundF16Subnormal x = 0 ↔ IsRN16Zero x := by
  have hscaled := div_nonneg hx step16_pos.le
  have hnonneg : 0 ≤ nearestEvenIndex (x / minSubnormal16) := by
    have h := index_le_iff (x / minSubnormal16) (-1)
    norm_num at h
    have hn : ¬ nearestEvenIndex (x / minSubnormal16) ≤ -1 := by
      intro hle
      have := h.mp hle
      linarith
    omega
  have hle := index_le_iff (x / minSubnormal16) 0
  norm_num at hle
  rw [roundF16Subnormal, mul_eq_zero, or_iff_left step16_pos.ne', Int.cast_eq_zero,
    IsRN16Zero, and_iff_right hx]
  rw [le_antisymm_iff, and_iff_left hnonneg, hle, ← le_iff_lt_or_eq,
    div_le_iff₀ step16_pos]
  norm_num [minSubnormal16, subnormalTie16]

/-- Round-then-flush gives zero exactly below the upper midpoint, strictly. -/
theorem roundF16SubnormalFTZ_eq_zero_iff {x : ℝ} (hx : 0 ≤ x) :
    roundF16SubnormalFTZ x = 0 ↔ IsFTZAfterRN16Zero x := by
  have hr : roundF16Subnormal x < minNormal16 ↔
      nearestEvenIndex (x / minSubnormal16) ≤ 1023 := by
    rw [roundF16Subnormal, ← lt_div_iff₀ step16_pos]
    norm_num [minNormal16, minSubnormal16]
    exact_mod_cast (show ∀ j : ℤ, j < 1024 ↔ j ≤ 1023 by omega) _
  have hu := index_le_iff (x / minSubnormal16) 1023
  norm_num at hu
  rw [div_lt_iff₀ step16_pos] at hu
  have hboundary : roundF16Subnormal x < minNormal16 ↔ x < ftzTie16 := by
    rw [hr, hu]
    norm_num [minSubnormal16, ftzTie16]
  rw [IsFTZAfterRN16Zero, and_iff_right hx, ← hboundary, roundF16SubnormalFTZ]
  split
  · rename_i h
    exact iff_of_true rfl h
  · rename_i h
    have hn : 0 < minNormal16 := by norm_num [minNormal16]
    exact iff_of_false (ne_of_gt (hn.trans_le (le_of_not_gt h))) h

private theorem exp_int_log_two (k : ℤ) :
    Real.exp ((k : ℝ) * Real.log 2) = (2 : ℝ) ^ k := by
  rw [← Real.log_zpow, Real.exp_log (zpow_pos (by norm_num) _)]

private theorem exp_le_dyadic {g : ℝ} (k : ℤ) (hg : g ≤ (k : ℝ) * Real.log 2) :
    Real.exp g ≤ (2 : ℝ) ^ k :=
  (Real.exp_le_exp.mpr hg).trans_eq (exp_int_log_two k)

/-- A running-anchor gap of at most negative 25 log two reaches the binary16 zero cell. -/
theorem exp_le_subnormalTie16_of_gap {z m : ℝ} (hg : z - m ≤ -25 * Real.log 2) :
    Real.exp (z - m) ≤ (2 : ℝ) ^ (-25 : ℤ) :=
  exp_le_dyadic (-25) (by simpa only [Int.cast_neg, Int.cast_ofNat] using hg)

/-- Every rounded weight of a cold running-anchor tile is zero, so its PV sum is zero
for every real value vector. -/
theorem runningAnchor_pv_zero_of_tile_gap {n : ℕ} (z : Fin n → ℝ) {m_tile m_old : ℝ}
    (htile : ∀ i, z i ≤ m_tile) (hg : m_tile - m_old ≤ -25 * Real.log 2) :
    (∀ i, IsRN16Zero (Real.exp (z i - m_old))) ∧
    ∀ V : Fin n → ℝ, (∑ i, roundF16Subnormal (Real.exp (z i - m_old)) * V i) = 0 := by
  have hz (i : Fin n) : IsRN16Zero (Real.exp (z i - m_old)) :=
    ⟨(Real.exp_pos _).le, exp_le_subnormalTie16_of_gap ((sub_le_sub_right (htile i) _).trans hg)⟩
  refine ⟨hz, fun V => ?_⟩
  exact Finset.sum_eq_zero fun i _ => by
    rw [(roundF16Subnormal_eq_zero_iff (Real.exp_pos _).le).mpr (hz i), zero_mul]

/-- Scaling weights by two to the negative seventh moves the gradual-underflow
gap to negative 18 log two. -/
theorem exp_le_classic_subnormalTie16_of_gap {z m : ℝ} (hg : z - m ≤ -18 * Real.log 2) :
    classicScale16 * Real.exp (z - m) ≤ subnormalTie16 := by
  have h := exp_le_dyadic (-18) (by simpa only [Int.cast_neg, Int.cast_ofNat] using hg)
  calc
    _ ≤ classicScale16 * (2 : ℝ) ^ (-18 : ℤ) :=
      mul_le_mul_of_nonneg_left h (by norm_num [classicScale16])
    _ = _ := by norm_num [classicScale16, subnormalTie16]

/-- A strict logarithmic FTZ gap puts the exact exponential below the FTZ midpoint. -/
theorem exp_lt_ftzTie16_of_gap {z m : ℝ} (hg : z - m < Real.log ftzTie16) :
    Real.exp (z - m) < ftzTie16 :=
  (Real.lt_log_iff_exp_lt ftzTie16_pos).mp hg

/-- The logarithmic cutoffs characterize both zero results, including which
side owns the equality case in each rounding mode. -/
theorem exp_roundF16_zero_cutoffs (g : ℝ) :
    (roundF16Subnormal (Real.exp g) = 0 ↔ g ≤ -25 * Real.log 2) ∧
      (roundF16SubnormalFTZ (Real.exp g) = 0 ↔ g < Real.log ftzTie16) := by
  have he : Real.exp (-25 * Real.log 2) = subnormalTie16 := by
    simpa only [Int.cast_neg, Int.cast_ofNat, subnormalTie16] using exp_int_log_two (-25)
  rw [roundF16Subnormal_eq_zero_iff (Real.exp_pos g).le,
    roundF16SubnormalFTZ_eq_zero_iff (Real.exp_pos g).le, IsRN16Zero, IsFTZAfterRN16Zero,
    and_iff_right (Real.exp_pos g).le, and_iff_right (Real.exp_pos g).le, ← he]
  exact ⟨Real.exp_le_exp, (Real.lt_log_iff_exp_lt ftzTie16_pos).symm⟩

/-- One binary32 ulp above the half-subnormal tie already rounds to the least
binary16 subnormal, whereas the tie rounds to zero. -/
theorem next_binary32_above_subnormalTie16 :
    let x := (2 : ℝ) ^ (-25 : ℤ) + (2 : ℝ) ^ (-48 : ℤ)
    subnormalTie16 < x ∧ roundF16Subnormal subnormalTie16 = 0 ∧
      roundF16Subnormal x = minSubnormal16 ∧ minSubnormal16 ≠ 0 := by
  dsimp only
  refine ⟨by norm_num [subnormalTie16], ?_, ?_, step16_pos.ne'⟩
  · have h : 0 ≤ subnormalTie16 := by norm_num [subnormalTie16]
    exact (roundF16Subnormal_eq_zero_iff h).mpr ⟨h, le_rfl⟩
  · unfold roundF16Subnormal
    rw [index_eq_of_cell (k := 1) (by norm_num [minSubnormal16]) (by norm_num [minSubnormal16])]
    norm_num

private theorem roundF16_at_upper_cell {x : ℝ} (hl : ftzTie16 ≤ x) (hu : x ≤ minNormal16) :
    roundF16Subnormal x = minNormal16 := by
  have h := index_eq_of_cell (x := x / minSubnormal16) (k := 1024)
  norm_num [ftzTie16, minNormal16, minSubnormal16] at h hl hu
  have hk := h (by linarith) (Or.inl (by linarith))
  unfold roundF16Subnormal
  norm_num [minSubnormal16, minNormal16] at hk ⊢
  rw [hk]
  norm_num

/-- The FTZ midpoint itself rounds up. An explicit gap strictly below negative
14 log two also survives round-then-flush as the smallest normal. -/
theorem ftz_neg14_log2_fails :
    let g := Real.log (ftzTie16 + (2 : ℝ) ^ (-26 : ℤ))
    ftzTie16 < Real.exp (-14 * Real.log 2) ∧
      roundF16SubnormalFTZ ftzTie16 = minNormal16 ∧
      g < -14 * Real.log 2 ∧ ftzTie16 < Real.exp g ∧ Real.exp g < minNormal16 ∧
      roundF16SubnormalFTZ (Real.exp g) = minNormal16 ∧ minNormal16 ≠ 0 := by
  dsimp only
  let x := ftzTie16 + (2 : ℝ) ^ (-26 : ℤ)
  have hl : ftzTie16 < x := by norm_num [x, ftzTie16]
  have hu : x < minNormal16 := by norm_num [x, ftzTie16, minNormal16]
  have he : Real.exp (-14 * Real.log 2) = minNormal16 := by
    simpa only [Int.cast_neg, Int.cast_ofNat, minNormal16] using exp_int_log_two (-14)
  have hxt : 0 < x := ftzTie16_pos.trans hl
  have hround {y : ℝ} (hy : ftzTie16 ≤ y) (hy' : y ≤ minNormal16) :
      roundF16SubnormalFTZ y = minNormal16 := by
    simp [roundF16SubnormalFTZ, roundF16_at_upper_cell hy hy']
  change _ ∧ _ ∧ Real.log x < _ ∧ _ < Real.exp (Real.log x) ∧ _ ∧ _ ∧ _
  rw [Real.exp_log hxt, he]
  exact ⟨hl.trans hu, hround le_rfl (hl.trans hu).le,
    (Real.log_lt_iff_lt_exp hxt).mpr (he ▸ hu), hl, hu, hround hl.le hu.le,
    by norm_num [minNormal16]⟩

/-! ## Binary32 denominator absorption -/

/-- The upper spacing at a normal binary32 value in binade `e`. -/
def ulp32 (e : ℤ) : ℝ := (2 : ℝ) ^ (e - 23)

/-- Half the upper spacing at a normal binary32 value in binade `e`. -/
def halfUlp32 (e : ℤ) : ℝ := (2 : ℝ) ^ (e - 24)

/-- A nonnegative update strictly smaller than half an ulp at the indicated exponent.
A binary32 accumulator on this grid stays fixed under RN-even addition. -/
def AbsorbedByF32 (L D : ℝ) (e : ℤ) : Prop :=
  (2 : ℝ) ^ e ≤ L ∧ 0 ≤ D ∧ D < halfUlp32 e

/-- Round to nearest even on the significand grid of a specified normal binary32
binade. The grid includes the power of two at the upper boundary. -/
def roundF32InBinade (e : ℤ) (x : ℝ) : ℝ :=
  (nearestEvenIndex (x / ulp32 e) : ℝ) * ulp32 e

private theorem ulp32_pos (e : ℤ) : 0 < ulp32 e := zpow_pos (by norm_num) _

/-- The first binary32 grid point above the binary16 zero midpoint is exactly
one step of size `2^-48` above it. No intermediate significand exists. -/
theorem subnormalTie16_binary32_successor :
    let x := subnormalTie16 + (2 : ℝ) ^ (-48 : ℤ)
    x = ((2 : ℝ) ^ 23 + 1) * ulp32 (-25) ∧
      ∀ k : ℤ, subnormalTie16 < (k : ℝ) * ulp32 (-25) → x ≤ (k : ℝ) * ulp32 (-25) := by
  dsimp only
  have hbase : subnormalTie16 = ((2 ^ 23 : ℤ) : ℝ) * ulp32 (-25) := by
    norm_num [subnormalTie16, ulp32]
  have hstep : (2 : ℝ) ^ (-48 : ℤ) = ulp32 (-25) := by norm_num [ulp32]
  rw [hbase, hstep]
  constructor
  · push_cast
    ring
  · intro k hk
    have hi : (2 ^ 23 : ℤ) < k := by
      exact_mod_cast (mul_lt_mul_iff_left₀ (ulp32_pos (-25))).mp hk
    have hnext : (2 ^ 23 : ℤ) + 1 ≤ k := by omega
    have hc := (Int.cast_le (R := ℝ)).mpr hnext
    push_cast at hc ⊢
    rw [← add_one_mul]
    exact mul_le_mul_of_nonneg_right (by linarith) (ulp32_pos _).le

private theorem ulp32_eq_twice_half (e : ℤ) : ulp32 e = 2 * halfUlp32 e := by
  unfold ulp32 halfUlp32
  rw [show e - 23 = e - 24 + 1 by omega, zpow_add_one₀ (by norm_num : (2 : ℝ) ≠ 0)]
  ring

/-- Every nonnegative binade exponent has half an ulp at least two to the negative 24. -/
theorem halfUlp32_ge_of_nonneg {e : ℤ} (he : 0 ≤ e) :
    (2 : ℝ) ^ (-24 : ℤ) ≤ halfUlp32 e :=
  zpow_le_zpow_right₀ (by norm_num) (by omega : (-24 : ℤ) ≤ e - 24)

/-- At a representable accumulator, strict half-ulp absorption rounds the updated
sum to exactly the original significand, independently of its parity. -/
theorem roundF32_add_eq_of_absorbed {e : ℤ} {L D : ℝ} (h : AbsorbedByF32 L D e)
    (hgrid : ∃ k : ℤ, L = (k : ℝ) * ulp32 e) : roundF32InBinade e (L + D) = L := by
  obtain ⟨k, hk⟩ := hgrid
  have hs := ulp32_pos e
  have hd := div_nonneg h.2.1 hs.le
  have hu : D / ulp32 e < 1 / 2 := (div_lt_iff₀ hs).mpr (by
    rw [ulp32_eq_twice_half]
    linarith [h.2.2])
  have hx : (L + D) / ulp32 e = (k : ℝ) + D / ulp32 e := by
    rw [hk, add_div, mul_div_cancel_right₀ _ hs.ne']
  rw [roundF32InBinade, hx, index_eq_of_cell (k := k) ?_ (Or.inl (by linarith)), ← hk]
  push_cast
  rintro (hlt | ⟨heq, _⟩) <;> linarith

/-- A tile mass bounded by the error-inflated exponential sum is absorbed in every
nonnegative binade under the uniform tile bound. For at least two tokens, every
weight is strictly below the binary16 zero midpoint. This also covers empty tiles. -/
theorem full_tile_absorption_general {n : ℕ} {L D_hat ρ_exp ρ_sum m_tile m_old : ℝ}
    {e : ℤ} (z : Fin n → ℝ) (he : 0 ≤ e) (hL : (2 : ℝ) ^ e ≤ L)
    (hD₀ : 0 ≤ D_hat) (h_exp : 1 ≤ ρ_exp) (h_sum : 1 ≤ ρ_sum)
    (htile : ∀ i, z i ≤ m_tile)
    (hD : D_hat ≤ ρ_sum * ∑ i, ρ_exp * Real.exp (z i - m_old))
    (hgap : (n : ℝ) * ρ_sum * ρ_exp * Real.exp (m_tile - m_old) < (2 : ℝ) ^ (-24 : ℤ)) :
    AbsorbedByF32 L D_hat e ∧
      (2 ≤ n → ∀ i, Real.exp (z i - m_old) < subnormalTie16 ∧
        IsRN16Zero (Real.exp (z i - m_old))) := by
  have hw (i : Fin n) : Real.exp (z i - m_old) ≤ Real.exp (m_tile - m_old) :=
    Real.exp_le_exp.mpr (sub_le_sub_right (htile i) _)
  have hfactor : 0 ≤ ρ_exp := zero_le_one.trans h_exp
  have hsum : 0 ≤ ρ_sum := zero_le_one.trans h_sum
  have htotal : D_hat ≤ (n : ℝ) * ρ_sum * ρ_exp * Real.exp (m_tile - m_old) := calc
    D_hat ≤ ρ_sum * ∑ i, ρ_exp * Real.exp (z i - m_old) := hD
    _ ≤ ρ_sum * ∑ _i : Fin n, ρ_exp * Real.exp (m_tile - m_old) :=
      mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ =>
        mul_le_mul_of_nonneg_left (hw i) hfactor) hsum
    _ = _ := by simp; ring
  refine ⟨⟨hL, hD₀, (htotal.trans_lt hgap).trans_le (halfUlp32_ge_of_nonneg he)⟩, ?_⟩
  intro hn i
  have hcoeff : (2 : ℝ) ≤ (n : ℝ) * ρ_sum * ρ_exp := calc
    (2 : ℝ) ≤ n := by exact_mod_cast hn
    _ ≤ (n : ℝ) * ρ_sum := le_mul_of_one_le_right (by positivity) h_sum
    _ ≤ _ := le_mul_of_one_le_right (by positivity) h_exp
  have htwo := (mul_le_mul_of_nonneg_right hcoeff (Real.exp_pos (m_tile - m_old)).le).trans_lt hgap
  have hstrict : Real.exp (m_tile - m_old) < subnormalTie16 := by
    norm_num [subnormalTie16] at htwo ⊢
    linarith
  exact ⟨(hw i).trans_lt hstrict, (Real.exp_pos _).le, ((hw i).trans_lt hstrict).le⟩

/-- Seven factors of one plus two to the negative 22 fit inside a factor of two. -/
theorem seven_error_factors_lt_two : (1 + (2 : ℝ) ^ (-22 : ℤ)) ^ 7 < 2 := by
  norm_num

/-- At most negative 31 log two leaves a strict factor-of-two error budget on
a 64-token tile and places its maximum weight in the binary16 zero cell. -/
theorem full_tile_absorption_n64 {ρ_exp ρ_sum m_tile m_old : ℝ}
    (hρ : ρ_exp * ρ_sum < 2) (hg : m_tile - m_old ≤ -31 * Real.log 2) :
    64 * (ρ_exp * ρ_sum) * Real.exp (m_tile - m_old) < (2 : ℝ) ^ (-24 : ℤ) ∧
      Real.exp (m_tile - m_old) ≤ subnormalTie16 := by
  have hw := exp_le_dyadic (-31) (by simpa only [Int.cast_neg, Int.cast_ofNat] using hg)
  constructor
  · calc
      _ < 64 * 2 * Real.exp (m_tile - m_old) := by gcongr
      _ ≤ 64 * 2 * (2 : ℝ) ^ (-31 : ℤ) := by gcongr
      _ = _ := by norm_num
  · exact hw.trans (by norm_num [subnormalTie16])

/-- With a representable denominator, the 64-token cutoff preserves both the
rounded denominator and the entire rounded-weight PV contribution. -/
theorem full_tile_skip_n64 {L D_hat ρ_exp ρ_sum m_tile m_old : ℝ} {e : ℤ}
    (z : Fin 64 → ℝ) (he : 0 ≤ e) (hL : (2 : ℝ) ^ e ≤ L)
    (hgrid : ∃ k : ℤ, L = (k : ℝ) * ulp32 e)
    (hD₀ : 0 ≤ D_hat) (h_exp : 1 ≤ ρ_exp) (h_sum : 1 ≤ ρ_sum)
    (htile : ∀ i, z i ≤ m_tile)
    (hD : D_hat ≤ ρ_sum * ∑ i, ρ_exp * Real.exp (z i - m_old))
    (hρ : ρ_exp * ρ_sum < 2) (hg : m_tile - m_old ≤ -31 * Real.log 2) :
    roundF32InBinade e (L + D_hat) = L ∧
      ∀ V : Fin 64 → ℝ, (∑ i, roundF16Subnormal (Real.exp (z i - m_old)) * V i) = 0 := by
  have hbound := (full_tile_absorption_n64 hρ hg).1
  have h := full_tile_absorption_general z he hL hD₀ h_exp h_sum htile hD (by
    simpa only [Nat.cast_ofNat, mul_assoc, mul_left_comm, mul_comm] using hbound)
  refine ⟨roundF32_add_eq_of_absorbed h.1 hgrid, fun V => Finset.sum_eq_zero fun i _ => ?_⟩
  rw [(roundF16Subnormal_eq_zero_iff (Real.exp_pos _).le).mpr ((h.2 (by decide) i).2), zero_mul]

/-! ## Numerical cutoff comparisons -/

/-- Rational bounds on log two obtained from finite exponential series with a tail bound. -/
theorem log_two_bounds : (0.69 : ℝ) < Real.log 2 ∧ Real.log 2 < 0.6932 := by
  constructor
  · apply (Real.lt_log_iff_exp_lt (by norm_num : (0 : ℝ) < 2)).mpr
    exact (Real.exp_bound' (x := 0.69) (by norm_num) (by norm_num) (n := 6) (by decide)).trans_lt
      (by norm_num [Finset.sum_range_succ, Nat.factorial_succ])
  · apply (Real.log_lt_iff_lt_exp (by norm_num : (0 : ℝ) < 2)).mpr
    exact lt_of_lt_of_le (by norm_num [Finset.sum_range_succ, Nat.factorial_succ])
      (Real.sum_le_exp_of_nonneg (x := 0.6932) (by norm_num) 8)

/-- The decimal cutoffs negative 21.5, negative 17.33 and negative 9.71 are
strictly inside the full-tile, gradual-underflow and FTZ bounds respectively. -/
theorem decimal_gap_bounds :
    (-21.5 : ℝ) < -31 * Real.log 2 ∧ (-17.33 : ℝ) < -25 * Real.log 2 ∧
      (-9.71 : ℝ) < Real.log ftzTie16 := by
  have hlog := log_two_bounds.2
  refine ⟨by linarith, by linarith, ?_⟩
  have hf : ftzTie16 = (2 : ℝ) ^ (-14 : ℤ) * (2047 / 2048) := by norm_num [ftzTie16]
  rw [hf, Real.log_mul (by positivity) (by norm_num), Real.log_zpow]
  have hc := Real.one_sub_inv_le_log_of_pos (x := 2047 / 2048) (by norm_num)
  norm_num at hc ⊢
  linarith

/-- The full-tile, unscaled PV, scaled PV and FTZ thresholds strictly increase
from the baseline gap of negative forty. -/
theorem strict_threshold_ordering :
    (-40 : ℝ) < -31 * Real.log 2 ∧ -31 * Real.log 2 < -25 * Real.log 2 ∧
      -25 * Real.log 2 < -18 * Real.log 2 ∧ -18 * Real.log 2 < Real.log ftzTie16 := by
  obtain ⟨hl, hu⟩ := log_two_bounds
  refine ⟨by linarith, by linarith, by linarith, ?_⟩
  linarith [decimal_gap_bounds.2.2]

/-! ## ROCm local-maximum tiles -/

/-- Output after rescaling a one-token local-maximum tile into a retained
state with maximum `M`, denominator `L` and unnormalized numerator `O`. -/
def rocmLocalMaxOutput (M L O t v_cold : ℝ) : ℝ :=
  (O + Real.exp (t - M) * v_cold) / (L + Real.exp (t - M))

/-- The local maximum token enters its own tile's PV product with unit weight. -/
theorem rocm_localMax_weight_one (t : ℝ) : Real.exp (t - t) = 1 := by simp

private theorem rocm_zero_state_output_pos (t : ℝ) : 0 < rocmLocalMaxOutput 0 64 0 t 1 := by
  simp only [rocmLocalMaxOutput, sub_zero, mul_one, zero_add]
  positivity

/-- Every real cutoff has a strictly colder tile that changes the exact
local-maximum output of the retained state with maximum zero and denominator 64. -/
theorem rocm_localMax_wholeTile_skip_impossible (C : ℝ) :
    let t := -(max C 0 + 1)
    t - 0 < -C ∧ t < 0 ∧ (0 : ℝ) / 64 = 0 ∧ 0 < rocmLocalMaxOutput 0 64 0 t 1 := by
  dsimp only
  exact ⟨by linarith [le_max_left C 0], by linarith [le_max_right C 0], zero_div _,
    rocm_zero_state_output_pos _⟩

/-- The gap negative 22 gives positive output. Negative 23 and negative 41
give positive outputs strictly below the cutoffs negative 22 and negative 40. -/
theorem rocm_localMax_concrete_witnesses :
    0 < rocmLocalMaxOutput 0 64 0 (-22) 1 ∧
      ((-23 : ℝ) < -22 ∧ 0 < rocmLocalMaxOutput 0 64 0 (-23) 1) ∧
      ((-41 : ℝ) < -40 ∧ 0 < rocmLocalMaxOutput 0 64 0 (-41) 1) :=
  ⟨rocm_zero_state_output_pos _, ⟨by norm_num, rocm_zero_state_output_pos _⟩,
    by norm_num, rocm_zero_state_output_pos _⟩

private theorem exp_neg41_binade :
    (2 : ℝ) ^ (-60 : ℤ) < Real.exp (-41) ∧ Real.exp (-41) < (2 : ℝ) ^ (-59 : ℤ) := by
  rw [← exp_int_log_two, ← exp_int_log_two, Real.exp_lt_exp, Real.exp_lt_exp]
  norm_num
  obtain ⟨hl, hu⟩ := log_two_bounds
  constructor <;> linarith

private theorem index_mem_of_bounds {x : ℝ} {a b : ℤ} (ha : (a : ℝ) ≤ x) (hb : x ≤ (b : ℝ)) :
    a ≤ nearestEvenIndex x ∧ nearestEvenIndex x ≤ b := by
  refine ⟨?_, (index_le_iff x b).mpr (Or.inl (by linarith))⟩
  have hn : ¬ nearestEvenIndex x ≤ a - 1 := by
    intro h
    have h' := (index_le_iff x (a - 1)).mp h
    push_cast at h'
    rcases h' with hlt | ⟨heq, _⟩ <;> linarith
  omega

private theorem rounded_exp_neg41_binade :
    (2 : ℝ) ^ (-60 : ℤ) ≤ roundF32InBinade (-60) (Real.exp (-41)) ∧
      roundF32InBinade (-60) (Real.exp (-41)) ≤ (2 : ℝ) ^ (-59 : ℤ) := by
  obtain ⟨hl, hu⟩ := exp_neg41_binade
  have h := index_mem_of_bounds (x := Real.exp (-41) / ulp32 (-60)) (a := 2 ^ 23) (b := 2 ^ 24)
  norm_num [ulp32] at hl hu h
  obtain ⟨hlo, hhi⟩ := h (by linarith) (by linarith)
  norm_num [roundF32InBinade, ulp32]
  have hcl := (Int.cast_le (R := ℝ)).mpr hlo
  have hcu := (Int.cast_le (R := ℝ)).mpr hhi
  push_cast at hcl hcu
  constructor <;> linarith

/-- At gap negative 41, denominator 64 absorbs both the exact exponential and
its binary32 rounding at exponent negative 60. -/
theorem rocm_neg41_denominator_absorbed :
    let b := Real.exp (-41)
    AbsorbedByF32 64 b 6 ∧ roundF32InBinade 6 (64 + b) = 64 ∧
      roundF32InBinade 6 (64 + roundF32InBinade (-60) b) = 64 := by
  dsimp only
  have hgrid : ∃ k : ℤ, (64 : ℝ) = (k : ℝ) * ulp32 6 :=
    ⟨2 ^ 23, by norm_num [ulp32]⟩
  have hsmall : (2 : ℝ) ^ (-59 : ℤ) < halfUlp32 6 := by norm_num [halfUlp32]
  have hbase : (2 : ℝ) ^ (6 : ℤ) ≤ 64 := by norm_num
  have ha : AbsorbedByF32 64 (Real.exp (-41)) 6 :=
    ⟨hbase, (Real.exp_pos _).le, exp_neg41_binade.2.trans hsmall⟩
  obtain ⟨hl, hu⟩ := rounded_exp_neg41_binade
  exact ⟨ha, roundF32_add_eq_of_absorbed ha hgrid,
    roundF32_add_eq_of_absorbed ⟨hbase, (by positivity : 0 ≤ (2 : ℝ) ^ (-60 : ℤ)).trans hl,
      hu.trans_lt hsmall⟩ hgrid⟩

/-- The exact quotient at gap negative 41 exceeds the binary32 normal minimum.
Its binary32 rounding lies between two adjacent normal powers of two. Division
of the rounded numerator by the absorbed denominator 64 gives this same result. -/
theorem rocm_neg41_output_normal :
    let q := Real.exp (-41) / 64
    (2 : ℝ) ^ (-126 : ℤ) < q ∧
      (2 : ℝ) ^ (-66 : ℤ) ≤ roundF32InBinade (-66) q ∧
      roundF32InBinade (-66) q ≤ (2 : ℝ) ^ (-65 : ℤ) ∧
      roundF32InBinade (-66) q = roundF32InBinade (-60) (Real.exp (-41)) / 64 := by
  dsimp only
  have hscale : roundF32InBinade (-66) (Real.exp (-41) / 64) =
      roundF32InBinade (-60) (Real.exp (-41)) / 64 := by
    unfold roundF32InBinade
    rw [div_div, show 64 * ulp32 (-66) = ulp32 (-60) by norm_num [ulp32]]
    rw [show ulp32 (-66) = ulp32 (-60) / 64 by norm_num [ulp32]]
    ring
  obtain ⟨hl, hu⟩ := rounded_exp_neg41_binade
  have he := exp_neg41_binade.1
  rw [hscale]
  norm_num at he hl hu ⊢
  exact ⟨by linarith, by linarith, by linarith⟩

/-- An outlier inside a local-maximum tile rounds to binary16 zero when its
gap to the local maximum meets the gradual-underflow cutoff. -/
theorem rocm_withinTile_outlier_zero {n : ℕ} (z : Fin n → ℝ) (i : Fin n) {t : ℝ}
    (hg : z i - t ≤ -25 * Real.log 2) : IsRN16Zero (Real.exp (z i - t)) :=
  ⟨(Real.exp_pos _).le, exp_le_subnormalTie16_of_gap hg⟩

/-! ## How many tiles satisfy a gap cutoff -/

/-- The tiles whose gap is at most the specified threshold. -/
def skippedTiles {ι : Type*} (gaps : Finset ι) (thresh : ℝ) (g : ι → ℝ) : Finset ι :=
  gaps.filter fun i => g i ≤ thresh

/-- Increasing the threshold retains every previously skipped tile in the skip set. -/
theorem skippedTiles_mono {ι : Type*} (gaps : Finset ι) (g : ι → ℝ) {a b : ℝ} (hab : a ≤ b) :
    skippedTiles gaps a g ⊆ skippedTiles gaps b g := by
  intro i hi
  obtain ⟨hi, ha⟩ := Finset.mem_filter.mp hi
  exact Finset.mem_filter.mpr ⟨hi, ha.trans hab⟩

/-- A tile in the newly included half-open interval forces a strict increase in skip count. -/
theorem skippedTiles_card_strict_gt {ι : Type*} {gaps : Finset ι} {g : ι → ℝ} {a b : ℝ}
    (hw : ∃ i ∈ gaps, a < g i ∧ g i ≤ b) :
    (skippedTiles gaps a g).card < (skippedTiles gaps b g).card := by
  obtain ⟨i, hi, hia, hib⟩ := hw
  apply Finset.card_lt_card
  apply (Finset.ssubset_iff_of_subset (skippedTiles_mono gaps g (hia.le.trans hib))).mpr
  exact ⟨i, Finset.mem_filter.mpr ⟨hi, hib⟩, fun h => hia.not_ge (Finset.mem_filter.mp h).2⟩

/-- A witness above negative forty gives strict full-tile dominance. A witness
between the full-tile and PV cutoffs gives strict PV dominance over both cutoffs. -/
theorem skippedTiles_threshold_dominance {ι : Type*} (gaps : Finset ι) (g : ι → ℝ) :
    ((∃ i ∈ gaps, -40 < g i ∧ g i ≤ -31 * Real.log 2) →
      (skippedTiles gaps (-40) g).card < (skippedTiles gaps (-31 * Real.log 2) g).card) ∧
    ((∃ i ∈ gaps, -31 * Real.log 2 < g i ∧ g i ≤ -25 * Real.log 2) →
      (skippedTiles gaps (-31 * Real.log 2) g).card < (skippedTiles gaps (-25 * Real.log 2) g).card ∧
      (skippedTiles gaps (-40) g).card < (skippedTiles gaps (-25 * Real.log 2) g).card) := by
  refine ⟨skippedTiles_card_strict_gt, fun h => ⟨skippedTiles_card_strict_gt h, ?_⟩⟩
  obtain ⟨i, hi, hl, hu⟩ := h
  exact skippedTiles_card_strict_gt ⟨i, hi, strict_threshold_ordering.1.trans hl, hu⟩

end

end MLResearch.QSAExactIEEEUnderflowAndAbsorption
