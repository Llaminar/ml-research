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
# Certified secant-monopole attention

All value bounds apply to one output coordinate. The frontier may vary by query.
The FLOP counts refer to the tight 65,536-token control with twelve query heads.
-/

namespace MLResearch.GQACertifiedSecantMultipole

open Finset

variable {ι β α : Type*}

/-- The midpoint of the two endpoint exponentials at radius `x`. -/
noncomputable def coshR (x : ℝ) : ℝ := (Real.exp x + Real.exp (-x)) / 2

/-- The half-width of the two endpoint exponentials at radius `x`. -/
noncomputable def sinhR (x : ℝ) : ℝ := (Real.exp x - Real.exp (-x)) / 2

/-- Inverse hyperbolic sine in logarithmic form. -/
noncomputable def arsinhR (t : ℝ) : ℝ := Real.log (t + Real.sqrt (t ^ 2 + 1))

private theorem exp_tangent (x y : ℝ) : Real.exp x * (1 + (y - x)) ≤ Real.exp y := by
  calc Real.exp x * (1 + (y - x)) ≤ Real.exp x * Real.exp (y - x) := by
         gcongr
         linarith [Real.add_one_le_exp (y - x)]
       _ = Real.exp y := by rw [← Real.exp_add]; congr 1; ring

/-- On a symmetric interval the exponential lies below its endpoint secant. -/
theorem exp_secant_le {ρ x : ℝ} (hρ : 0 < ρ) (hl : -ρ ≤ x) (hu : x ≤ ρ) :
    Real.exp x ≤ coshR ρ + (x / ρ) * sinhR ρ := by
  have left := mul_le_mul_of_nonneg_left (exp_tangent x (-ρ)) (sub_nonneg.mpr hu)
  have right := mul_le_mul_of_nonneg_left (exp_tangent x ρ) (show 0 ≤ ρ + x by linarith)
  unfold coshR sinhR
  field_simp [hρ.ne']
  nlinarith only [left, right]

/-- Jensen's tangent gives the lower mass and the centered secant gives the upper mass. -/
theorem monopole_mass_sandwich (B : Finset ι) (x : ι → ℝ) {a ρ : ℝ}
    (ha : 0 < a) (hρ : 0 ≤ ρ) (hx : ∑ j ∈ B, x j = 0)
    (hrad : ∀ j ∈ B, |x j| ≤ ρ) :
    (B.card : ℝ) * a ≤ ∑ j ∈ B, a * Real.exp (x j) ∧
      ∑ j ∈ B, a * Real.exp (x j) ≤ (B.card : ℝ) * a * coshR ρ := by
  constructor
  · calc
      (B.card : ℝ) * a = ∑ j ∈ B, (a + a * x j) := by
        simp [sum_add_distrib, ← mul_sum, hx]
      _ ≤ _ := sum_le_sum fun j _ => by
        rw [← mul_one_add]
        gcongr
        linarith [Real.add_one_le_exp (x j)]
  · rcases hρ.eq_or_lt with h | h
    · subst ρ
      have hz (j) (hj : j ∈ B) : x j = 0 := abs_nonpos_iff.mp (hrad j hj)
      calc
        ∑ j ∈ B, a * Real.exp (x j) = ∑ _j ∈ B, a :=
          sum_congr rfl fun j hj => by rw [hz j hj, Real.exp_zero, mul_one]
        _ ≤ _ := by simp [coshR]
    · calc
        ∑ j ∈ B, a * Real.exp (x j) ≤
            ∑ j ∈ B, a * (coshR ρ + (x j / ρ) * sinhR ρ) := by
          refine sum_le_sum fun j hj => mul_le_mul_of_nonneg_left ?_ ha.le
          exact exp_secant_le h (abs_le.mp (hrad j hj)).1 (abs_le.mp (hrad j hj)).2
        _ = ∑ j ∈ B, (a * coshR ρ + (a * sinhR ρ / ρ) * x j) :=
          sum_congr rfl fun _ _ => by ring
        _ = _ := by simp [sum_add_distrib, ← mul_sum, hx, mul_assoc]

/-- The secant midpoint misses the true block mass by at most half the sandwich width. -/
theorem monopole_midpoint_mass_error (B : Finset ι) (x : ι → ℝ) {a ρ : ℝ}
    (ha : 0 < a) (hρ : 0 ≤ ρ) (hx : ∑ j ∈ B, x j = 0)
    (hrad : ∀ j ∈ B, |x j| ≤ ρ) :
    |(∑ j ∈ B, a * Real.exp (x j)) - (B.card : ℝ) * a * (1 + coshR ρ) / 2| ≤
      (B.card : ℝ) * a * (coshR ρ - 1) / 2 := by
  obtain ⟨hl, hu⟩ := monopole_mass_sandwich B x ha hρ hx hrad
  exact abs_le.mpr ⟨by linarith, by linarith⟩

private theorem abs_sum_bound (B : Finset ι) (f g : ι → ℝ)
    (h : ∀ j ∈ B, |f j| ≤ g j) : |∑ j ∈ B, f j| ≤ ∑ j ∈ B, g j :=
  (abs_sum_le_sum_abs _ _).trans (sum_le_sum h)

/-- Subtracting the midpoint weight cancels the constant part of each centered value sum. -/
theorem monopole_centered_value_error (B : Finset ι) (w v : ι → ℝ) {a ρ c D : ℝ}
    (ha : 0 < a) (hρ : 0 ≤ ρ) (_hD : 0 ≤ D)
    (hw : ∀ j ∈ B, a * Real.exp (-ρ) ≤ w j ∧ w j ≤ a * Real.exp ρ)
    (hc : ∑ j ∈ B, (v j - c) = 0) (hv : ∀ j ∈ B, |v j - c| ≤ D) :
    |∑ j ∈ B, w j * (v j - c)| ≤ (B.card : ℝ) * a * D * sinhR ρ := by
  have hs : 0 ≤ sinhR ρ := by
    unfold sinhR
    exact div_nonneg (sub_nonneg.mpr (Real.exp_le_exp.mpr (by linarith))) (by norm_num)
  calc
    _ = |∑ j ∈ B, (w j - a * coshR ρ) * (v j - c)| := by
      simp [sub_mul, sum_sub_distrib, ← mul_sum, hc]
    _ ≤ ∑ _j ∈ B, a * sinhR ρ * D := by
      refine abs_sum_bound _ _ _ fun j hj => ?_
      have hmid : |w j - a * coshR ρ| ≤ a * sinhR ρ := by
        unfold coshR sinhR
        obtain ⟨hl, hu⟩ := hw j hj
        exact abs_le.mpr ⟨by linarith, by linarith⟩
      rw [abs_mul]
      exact (mul_le_mul_of_nonneg_right hmid (abs_nonneg _)).trans
        (mul_le_mul_of_nonneg_left (hv j hj) (mul_nonneg ha.le hs))
    _ = _ := by simp; ring

/-- Exact normalized output over a finite frontier of blocks. -/
noncomputable def yTrue (F : Finset β) (zTrue aTrue : β → ℝ) : ℝ :=
  (∑ b ∈ F, aTrue b) / (∑ b ∈ F, zTrue b)

/-- Normalized estimate from a mass and a value centroid per accepted block. -/
noncomputable def yHat (F : Finset β) (zHat cVal : β → ℝ) : ℝ :=
  (∑ b ∈ F, cVal b * zHat b) / (∑ b ∈ F, zHat b)

/-- A disjoint cover of the causal prefix gives exactly its token-level normalized output. -/
theorem disjoint_frontier_output_eq [DecidableEq ι] (P : Finset ι) (F : Finset β)
    (block : β → Finset ι) (w v : ι → ℝ) (hcover : F.biUnion block = P)
    (hdisj : (F : Set β).PairwiseDisjoint block) :
    yTrue F (fun b => ∑ j ∈ block b, w j) (fun b => ∑ j ∈ block b, w j * v j) =
      (∑ j ∈ P, w j * v j) / (∑ j ∈ P, w j) := by
  simp only [yTrue, ← hcover, sum_biUnion hdisj]

/-- The certified absolute error of a frontier, normalized by its lower mass. -/
noncomputable def frontierError (F : Finset β) (zLo cVal errZ errR : β → ℝ) (y : ℝ) : ℝ :=
  (∑ b ∈ F, (|cVal b - y| * errZ b + errR b)) / (∑ b ∈ F, zLo b)

/-- Centering at the estimated output cancels its estimated residual over the whole frontier. -/
theorem adaptive_frontier_output_bound (F : Finset β) (zTrue aTrue zLo zHat cVal errZ errR : β → ℝ)
    (hl : ∀ b ∈ F, zLo b ≤ zTrue b) (hlo : 0 < ∑ b ∈ F, zLo b)
    (hh : (∑ b ∈ F, zHat b) ≠ 0)
    (hz : ∀ b ∈ F, |zTrue b - zHat b| ≤ errZ b)
    (hr : ∀ b ∈ F, |aTrue b - cVal b * zTrue b| ≤ errR b) :
    |yTrue F zTrue aTrue - yHat F zHat cVal| ≤
      frontierError F zLo cVal errZ errR (yHat F zHat cVal) := by
  let y := yHat F zHat cVal
  let r b := (cVal b - y) * (zTrue b - zHat b) + (aTrue b - cVal b * zTrue b)
  have hmass := sum_le_sum hl
  have ht := hlo.trans_le hmass
  have hcancel : y * (∑ b ∈ F, zHat b) = ∑ b ∈ F, cVal b * zHat b :=
    div_mul_cancel₀ _ hh
  have hsum : (∑ b ∈ F, aTrue b) - y * (∑ b ∈ F, zTrue b) = ∑ b ∈ F, r b := by
    calc
      _ = ∑ b ∈ F, (aTrue b - y * zTrue b - (cVal b * zHat b - y * zHat b)) := by
        simp only [sum_sub_distrib, ← mul_sum, hcancel, sub_self, sub_zero]
      _ = _ := sum_congr rfl fun _ _ => by dsimp [r]; ring
  have hbound : |∑ b ∈ F, r b| ≤ ∑ b ∈ F, (|cVal b - y| * errZ b + errR b) := by
    refine abs_sum_bound _ _ _ fun b hb => (abs_add_le ..).trans ?_
    rw [abs_mul]
    exact add_le_add (mul_le_mul_of_nonneg_left (hz b hb) (abs_nonneg _)) (hr b hb)
  change |(∑ b ∈ F, aTrue b) / (∑ b ∈ F, zTrue b) - y| ≤ _
  rw [div_sub' ht.ne', mul_comm _ y, hsum]
  unfold frontierError
  rw [abs_div, abs_of_pos ht]
  exact (div_le_div_of_nonneg_right hbound ht.le).trans
    (div_le_div_of_nonneg_left ((abs_nonneg _).trans hbound) hlo hmass)

/-- A quantizer constant on an open rounding cell gives identical bits for both outputs. -/
theorem adaptive_frontier_rounding_cell_exact (F : Finset β)
    (zTrue aTrue zLo zHat cVal errZ errR : β → ℝ) (Q : ℝ → α) {lo hi : ℝ}
    (hl : ∀ b ∈ F, zLo b ≤ zTrue b) (hlo : 0 < ∑ b ∈ F, zLo b)
    (hh : (∑ b ∈ F, zHat b) ≠ 0)
    (hz : ∀ b ∈ F, |zTrue b - zHat b| ≤ errZ b)
    (hr : ∀ b ∈ F, |aTrue b - cVal b * zTrue b| ≤ errR b)
    (hcell : ∀ s ∈ Set.Ioo lo hi, ∀ t ∈ Set.Ioo lo hi, Q s = Q t)
    (hin : yHat F zHat cVal ∈ Set.Ioo lo hi)
    (hmargin : frontierError F zLo cVal errZ errR (yHat F zHat cVal) <
      min (yHat F zHat cVal - lo) (hi - yHat F zHat cVal)) :
    Q (yTrue F zTrue aTrue) = Q (yHat F zHat cVal) := by
  have h := adaptive_frontier_output_bound F zTrue aTrue zLo zHat cVal errZ errR hl hlo hh hz hr
  obtain ⟨hleft, hright⟩ := lt_min_iff.mp (lt_of_le_of_lt h hmargin)
  exact hcell _ ⟨by linarith [(abs_lt.mp hleft).1], by linarith [(abs_lt.mp hright).2]⟩ _ hin

/-- The logarithmic formula is a right inverse of hyperbolic sine on all reals. -/
theorem sinhR_arsinhR (t : ℝ) : sinhR (arsinhR t) = t := by
  let s := Real.sqrt (t ^ 2 + 1)
  have hs : s ^ 2 = t ^ 2 + 1 := Real.sq_sqrt (by positivity)
  have hlt : |t| < s := by
    have hs0 : 0 ≤ s := Real.sqrt_nonneg _
    nlinarith [sq_abs t, abs_nonneg t, sq_nonneg (s - |t|)]
  have hp : 0 < t + s := by linarith [neg_le_abs t]
  unfold sinhR arsinhR
  rw [Real.exp_neg, Real.exp_log hp]
  change (t + s - (t + s)⁻¹) / 2 = t
  field_simp
  nlinarith

/-- Hyperbolic sine is strictly increasing on the whole real line. -/
theorem sinhR_strictMono : StrictMono sinhR := by
  intro x y h
  unfold sinhR
  linarith [Real.exp_lt_exp.mpr h, Real.exp_lt_exp.mpr (neg_lt_neg h)]

/-- The ideal centered-value acceptance test is equivalent to an exact radius cutoff. -/
theorem monopole_crossover_iff {D uNorm ε R : ℝ} (hD : 0 < D) (hu : 0 < uNorm) :
    D * sinhR (uNorm * R) ≤ ε ↔ R ≤ arsinhR (ε / D) / uNorm := by
  rw [mul_comm D, ← le_div_iff₀ hD, le_div_iff₀ hu, mul_comm R]
  conv_lhs => rhs; rw [← sinhR_arsinhR (ε / D)]
  exact sinhR_strictMono.le_iff_le

/-- FLOPs for two passes over the keys and values of disjoint rank-zero blocks.
Each token contributes to the means and radii, and each block finalizes its centroids and radius. -/
def secantBuildFlops (d tokens blocks : ℕ) : ℕ :=
  tokens * (6 * d + 3) + blocks * (2 * d + 2)

/-- Dense fused-scan FLOP model for the benchmark, including query scaling, the exponential
polynomial, weighted value accumulation and final normalization. -/
def denseScanFlops (d tokens heads : ℕ) : ℕ :=
  heads * (2 * d + 3 + tokens * (4 * d + 35))

/-- In the tight control, rank-zero evaluation and error accumulation cost `11*d + 138`
FLOPs per accepted block per head. All 32 blocks are accepted at both 10⁻³ and 10⁻⁴. -/
def tightQueryFlops (d blocks heads : ℕ) : ℕ :=
  heads * (6 * d + 14 + blocks * (11 * d + 138))

/-- Splitting one build among any positive number of heads recovers the shared total.
The 12-head tight control costs 342,295,024 FLOPs for BF16 and beats dense by more than
2.43 times. At both absolute tolerances the same accepted frontier beats dense by over 8 times. -/
theorem gqa_tree_amortized_work (buildFlops queryPerHead : ℝ) (g : ℕ) (hg : 0 < g) :
    (g : ℝ) * (buildFlops / g + queryPerHead) = buildFlops + g * queryPerHead ∧
    (12 : ℝ) * (buildFlops / 12) = buildFlops ∧
    secantBuildFlops 256 65536 32 = 100876352 ∧
    denseScanFlops 256 65536 12 = 832837668 ∧
    secantBuildFlops 256 65536 32 + 241418672 = 342295024 ∧
    (342295024 : ℕ) < 832837668 ∧
    (243 : ℕ) * 342295024 < 100 * 832837668 ∧
    tightQueryFlops 256 32 12 = 1152936 ∧
    8 * (secantBuildFlops 256 65536 32 + tightQueryFlops 256 32 12) <
      denseScanFlops 256 65536 12 := by
  have hg' : (g : ℝ) ≠ 0 := by positivity
  constructor
  · field_simp
  · norm_num [secantBuildFlops, denseScanFlops, tightQueryFlops]
    ring

open Filter
open scoped Topology

private theorem exp_partial_limit (x : ℝ) :
    Tendsto (fun k => ∑ i ∈ range k, x ^ i / (i.factorial : ℝ)) atTop (𝓝 (Real.exp x)) := by
  apply Filter.tendsto_ofReal_iff.mp
  push_cast
  rw [Complex.exp, Metric.tendsto_atTop]
  intro ε hε
  simp only [dist_eq_norm]
  exact (CauSeq.equiv_lim (Complex.exp' (x : ℂ))) ε hε

-- The factorial in the denominator is essential for the sharp constants 1/2 and 1/6.
private theorem exp_tail_bound (x : ℝ) (n : ℕ) :
    |Real.exp x - ∑ i ∈ range n, x ^ i / (i.factorial : ℝ)| ≤
      |x| ^ n / n.factorial * Real.exp |x| := by
  apply le_of_tendsto ((exp_partial_limit x).sub_const (∑ i ∈ range n, x ^ i / i.factorial)).abs
  filter_upwards [eventually_ge_atTop n] with k hk
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hk
  simp only [sum_range_add, add_sub_cancel_left]
  calc
    _ ≤ ∑ i ∈ range m, (|x| ^ n / n.factorial) * (|x| ^ i / i.factorial) := by
      refine abs_sum_bound _ _ _ fun i _ => ?_
      have hf : (n.factorial : ℝ) * i.factorial ≤ (n + i).factorial := by
        exact_mod_cast Nat.le_of_dvd (Nat.factorial_pos _)
          (Nat.factorial_mul_factorial_dvd_factorial_add n i)
      rw [abs_div, abs_pow, abs_of_nonneg (by positivity : 0 ≤ ((n + i).factorial : ℝ)),
        pow_add, div_mul_div_comm]
      gcongr
    _ = |x| ^ n / n.factorial * ∑ i ∈ range m, |x| ^ i / i.factorial := (mul_sum ..).symm
    _ ≤ _ := mul_le_mul_of_nonneg_left (Real.sum_le_exp_of_nonneg (abs_nonneg x) _) (by positivity)

/-- Uniform quadratic and linear Taylor remainder bounds on the closed symmetric interval. -/
theorem exp_taylor2_remainder {x ρ : ℝ} (hx : |x| ≤ ρ) :
    |Real.exp x - (1 + x + x ^ 2 / 2)| ≤ Real.exp ρ * |x| ^ 3 / 6 ∧
    |Real.exp x - (1 + x)| ≤ Real.exp ρ * x ^ 2 / 2 := by
  have h (n : ℕ) := (exp_tail_bound x n).trans
    (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hx) (by positivity))
  have h₃ := h 3
  have h₂ := h 2
  norm_num [sum_range_succ, Nat.factorial] at h₃ h₂
  constructor <;> linarith

/-- Summing the Taylor remainders gives mass and centered-value bounds in terms of the
unnormalized second logit moment `s2`. The second estimate retains the mixed first moment. -/
theorem second_order_moment_bounds (B : Finset ι) (x v : ι → ℝ) {a ρ c D : ℝ}
    (ha : 0 < a) (hx : ∑ j ∈ B, x j = 0) (hc : ∑ j ∈ B, (v j - c) = 0)
    (hrad : ∀ j ∈ B, |x j| ≤ ρ) (hv : ∀ j ∈ B, |v j - c| ≤ D) :
    let s2 := ∑ j ∈ B, x j ^ 2
    let Z := ∑ j ∈ B, a * Real.exp (x j)
    let A := ∑ j ∈ B, a * Real.exp (x j) * v j
    |Z - a * ((B.card : ℝ) + s2 / 2)| ≤ a * Real.exp ρ * ρ * s2 / 6 ∧
    |(A - c * Z) - a * ∑ j ∈ B, x j * (v j - c)| ≤ a * Real.exp ρ * D * s2 / 2 := by
  dsimp only
  have hm : (∑ j ∈ B, a * (1 + x j + x j ^ 2 / 2)) =
      a * ((B.card : ℝ) + (∑ j ∈ B, x j ^ 2) / 2) := by
    simp [← mul_sum, sum_add_distrib, ← sum_div, hx]
  have hvsum : (∑ j ∈ B, a * (Real.exp (x j) - (1 + x j)) * (v j - c)) =
      ((∑ j ∈ B, a * Real.exp (x j) * v j) - c * ∑ j ∈ B, a * Real.exp (x j)) -
        a * ∑ j ∈ B, x j * (v j - c) := by
    calc
      _ = ∑ j ∈ B, (a * Real.exp (x j) * v j - c * (a * Real.exp (x j)) -
            a * (x j * (v j - c)) - a * (v j - c)) := sum_congr rfl fun _ _ => by ring
      _ = _ := by simp only [sum_sub_distrib, ← mul_sum, hc, mul_zero, sub_zero]
  constructor
  · rw [← hm, ← sum_sub_distrib]
    calc
      _ ≤ ∑ j ∈ B, (a * Real.exp ρ * ρ / 6) * x j ^ 2 := by
        refine abs_sum_bound _ _ _ fun j hj => ?_
        rw [← mul_sub, abs_mul, abs_of_pos ha]
        have hj₃ := (exp_taylor2_remainder (hrad j hj)).1
        calc
          _ ≤ a * (Real.exp ρ * |x j| ^ 3 / 6) := mul_le_mul_of_nonneg_left hj₃ ha.le
          _ = (a * Real.exp ρ * x j ^ 2 / 6) * |x j| := by rw [pow_succ (|x j|) 2, sq_abs]; ring
          _ ≤ (a * Real.exp ρ * x j ^ 2 / 6) * ρ := by gcongr; exact hrad j hj
          _ = _ := by ring
      _ = _ := by rw [← mul_sum]; ring
  · rw [← hvsum]
    calc
      _ ≤ ∑ j ∈ B, (a * Real.exp ρ * D / 2) * x j ^ 2 := by
        refine abs_sum_bound _ _ _ fun j hj => ?_
        rw [abs_mul, abs_mul, abs_of_pos ha]
        have hj₂ := (exp_taylor2_remainder (hrad j hj)).2
        calc
          _ ≤ (a * (Real.exp ρ * x j ^ 2 / 2)) * D :=
            mul_le_mul (mul_le_mul_of_nonneg_left hj₂ ha.le) (hv j hj) (abs_nonneg _) (by positivity)
          _ = _ := by ring
      _ = _ := by rw [← mul_sum]; ring

/-- A 262,144-token profile with one nonzero entry at token zero. -/
noncomputable def needleEntry (spike : ℝ) (j : Fin 262144) : ℝ :=
  if j = 0 then spike else 0

/-- The needle has half the exact softmax mass despite empirical logit variance below
one thousandth. Every valid pair of logit and value radii rejects even a 0.499 tolerance. -/
theorem variance_only_needle_refutation :
    let l := needleEntry (Real.log 262143)
    let v := needleEntry 1
    let μ := (∑ j, l j) / 262144
    let σ2 := (∑ j, (l j - μ) ^ 2) / 262144
    let dense := (∑ j, Real.exp (l j) * v j) / (∑ j, Real.exp (l j))
    let centroid := (∑ j, v j) / 262144
    dense = 1 / 2 ∧ centroid = 1 / 262144 ∧
      |dense - centroid| = 131071 / 262144 ∧ 499 / 1000 < |dense - centroid| ∧
      σ2 = (262143 / 262144 ^ 2) * (Real.log 262143) ^ 2 ∧ σ2 < 1 / 1000 ∧
      ∀ ρ D : ℝ, (∀ j, |l j - μ| ≤ ρ) → (∀ j, |v j - centroid| ≤ D) →
        1 < ρ ∧ 499 / 1000 < D * sinhR ρ := by
  let L := Real.log 262143
  let l := needleEntry L
  let v := needleEntry 1
  have sumPair (f : ℝ → ℝ → ℝ) :
      (∑ j, f (l j) (v j)) = f L 1 + 262143 * f 0 0 := by
    rw [Fin.sum_univ_succ]
    simp [l, v, needleEntry]
  have he : Real.exp L = 262143 := Real.exp_log (by norm_num)
  have hz : (∑ j, Real.exp (l j)) = 524286 := by
    have h := sumPair (fun t _ => Real.exp t)
    norm_num [he] at h
    exact h
  have ha : (∑ j, Real.exp (l j) * v j) = 262143 := by
    simpa [he] using sumPair (fun t w => Real.exp t * w)
  have hv : (∑ j, v j) = 1 := by simpa using sumPair (fun _ w => w)
  have hl : (∑ j, l j) = L := by simpa using sumPair (fun t _ => t)
  have hvar : (∑ j, (l j - L / 262144) ^ 2) / 262144 =
      (262143 / 262144 ^ 2) * L ^ 2 := by
    have h := sumPair (fun t _ => (t - L / 262144) ^ 2)
    rw [h]
    ring
  have heLow : 8 / 3 ≤ Real.exp 1 := by
    have h := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 1) 4
    norm_num [sum_range_succ, Nat.factorial] at h
    linarith
  have heHigh : Real.exp 1 ≤ 3 := by
    have h := Real.exp_bound' (x := 1) (by norm_num) (by norm_num) (n := 2) (by decide)
    norm_num [sum_range_succ, Nat.factorial] at h
    linarith
  have hLlo : 2 < L := by
    apply (Real.lt_log_iff_exp_lt (by norm_num)).mpr
    calc
      Real.exp 2 = Real.exp 1 ^ (2 : ℕ) := by simp
      _ ≤ (3 : ℝ) ^ 2 := by gcongr
      _ < _ := by norm_num
  have hLhi : L < 13 := by
    apply (Real.log_lt_iff_lt_exp (by norm_num)).mpr
    calc
      (262143 : ℝ) < (8 / 3 : ℝ) ^ (13 : ℕ) := by norm_num
      _ ≤ Real.exp 1 ^ (13 : ℕ) := by gcongr
      _ = Real.exp 13 := by simp
  dsimp only
  change (∑ j, Real.exp (l j) * v j) / (∑ j, Real.exp (l j)) = _ ∧ _
  rw [hz, ha, hv, hl, hvar]
  refine ⟨by norm_num, rfl, by norm_num, by norm_num, rfl, ?_, ?_⟩
  · nlinarith [mul_pos (sub_pos.mpr hLhi) (show 0 < 13 + L by linarith)]
  · intro ρ D hρ hD
    have hρ0 := (le_abs_self _).trans (hρ 0)
    have hD0 := (le_abs_self _).trans (hD 0)
    change L - L / 262144 ≤ ρ at hρ0
    change 1 - 1 / 262144 ≤ D at hD0
    have hr : 1 < ρ := by linarith
    have hs : 5 / 6 ≤ sinhR 1 := by
      have hexp : Real.exp (-1) ≤ 1 := by simp
      unfold sinhR
      linarith
    have hsρ := hs.trans (sinhR_strictMono.monotone hr.le)
    refine ⟨hr, ?_⟩
    calc
      (499 / 1000 : ℝ) < (1 - 1 / 262144) * (5 / 6) := by norm_num
      _ ≤ D * sinhR ρ := mul_le_mul hD0 hsρ (by norm_num) (by linarith)

end MLResearch.GQACertifiedSecantMultipole
