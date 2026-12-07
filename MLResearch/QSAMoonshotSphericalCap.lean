/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# Spherical-cap certificates for the four-head QSA index

The unit cap determines a signed directional support. The two shell radii select the
radial endpoint attaining that support. For a solid cone, the origin supplies the
zero endpoint. All attainment arguments use explicit directions in the ambient space.
-/

namespace MLResearch.QSAMoonshotSphericalCap

open scoped InnerProductSpace
open Finset

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Directional bound for the unit cap about `v` with aperture `α`, attained when a unit
perpendicular to the axis is available. -/
noncomputable def capDir (v u : E) (α : ℝ) : ℝ :=
  let a := ⟪u, v⟫_ℝ
  let n := ‖u‖
  if n * Real.cos α ≤ a then n
  else a * Real.cos α + Real.sqrt (max 0 (n ^ 2 - a ^ 2)) * Real.sin α

/-- Signed shell bound, choosing the radial endpoint according to the directional bound's sign. -/
noncomputable def shellSupport (v u : E) (α rMin rMax : ℝ) : ℝ :=
  rMax * max (capDir v u α) 0 + rMin * min (capDir v u α) 0

/-- Directional upper bound from the ball enclosing the fixed-radius spherical cap. -/
noncomputable def ballCapUpper (v u : E) (α R : ℝ) : ℝ :=
  R * (⟪u, v⟫_ℝ * Real.cos α + ‖u‖ * Real.sin α)

private noncomputable def perp (v x : E) : E := x - ⟪x, v⟫_ℝ • v

private theorem perp_orth {v : E} (hv : ‖v‖ = 1) (x : E) : ⟪perp v x, v⟫_ℝ = 0 := by
  simp [perp, inner_sub_left, real_inner_smul_left, hv]

private theorem perp_energy {v : E} (hv : ‖v‖ = 1) (x : E) :
    ‖perp v x‖ ^ 2 = ‖x‖ ^ 2 - ⟪x, v⟫_ℝ ^ 2 := by
  rw [perp, norm_sub_sq_real, real_inner_smul_right, norm_smul, hv, mul_one,
    Real.norm_eq_abs, sq_abs]
  ring

private theorem perp_length {v : E} (hv : ‖v‖ = 1) (x : E) :
    Real.sqrt (max 0 (‖x‖ ^ 2 - ⟪x, v⟫_ℝ ^ 2)) = ‖perp v x‖ := by
  rw [← perp_energy hv, max_eq_right (sq_nonneg _), Real.sqrt_sq (norm_nonneg _)]

private theorem perp_score {v : E} (hv : ‖v‖ = 1) (u k : E) :
    ⟪u, k⟫_ℝ = ⟪u, v⟫_ℝ * ⟪k, v⟫_ℝ + ⟪perp v u, perp v k⟫_ℝ := by
  rw [show perp v k = k - ⟪k, v⟫_ℝ • v from rfl, inner_sub_right, real_inner_smul_right,
    perp_orth hv, perp, inner_sub_left, real_inner_smul_left, real_inner_comm k v]
  ring

private theorem polar {v x : E} (hv : ‖v‖ = 1) (hn : 0 < ‖x‖) :
    ∃ θ ∈ Set.Icc 0 Real.pi,
      ⟪x, v⟫_ℝ = ‖x‖ * Real.cos θ ∧ ‖perp v x‖ = ‖x‖ * Real.sin θ := by
  have hb : |⟪x, v⟫_ℝ| ≤ ‖x‖ := by simpa [hv] using abs_real_inner_le_norm x v
  obtain ⟨θ, hθ, hcos⟩ := Real.surjOn_cos (show ⟪x, v⟫_ℝ / ‖x‖ ∈ Set.Icc (-1) 1 from
    ⟨(le_div_iff₀ hn).2 (by linarith [(abs_le.mp hb).1]),
     (div_le_iff₀ hn).2 (by linarith [(abs_le.mp hb).2])⟩)
  have ha : ⟪x, v⟫_ℝ = ‖x‖ * Real.cos θ := by linarith [(eq_div_iff hn.ne').1 hcos]
  refine ⟨θ, hθ, ha, ?_⟩
  have he := perp_energy hv x
  rw [ha] at he
  have hs := Real.sin_nonneg_of_nonneg_of_le_pi hθ.1 hθ.2
  nlinarith only [he, mul_nonneg hn.le hs, norm_nonneg (perp v x),
    congrArg (fun z : ℝ => ‖x‖ ^ 2 * z) (Real.sin_sq_add_cos_sq θ)]

private theorem cap_polar {v u : E} {α θ : ℝ} (hv : ‖v‖ = 1) (hn : 0 < ‖u‖)
    (hα : α ∈ Set.Icc 0 (Real.pi / 2)) (hθ : θ ∈ Set.Icc 0 Real.pi)
    (ha : ⟪u, v⟫_ℝ = ‖u‖ * Real.cos θ) (hb : ‖perp v u‖ = ‖u‖ * Real.sin θ) :
    capDir v u α = ‖u‖ * Real.cos (max 0 (θ - α)) := by
  have hαπ : α ∈ Set.Icc 0 Real.pi := ⟨hα.1, by linarith [hα.2, Real.pi_pos]⟩
  unfold capDir
  dsimp only
  rw [perp_length hv, ha, hb]
  simp only [mul_le_mul_iff_right₀ hn, Real.strictAntiOn_cos.le_iff_ge hαπ hθ]
  split
  · rename_i hl
    rw [max_eq_left (sub_nonpos.mpr hl), Real.cos_zero, mul_one]
  · rename_i hl
    rw [max_eq_right (sub_nonneg.mpr (le_of_not_ge hl)), Real.cos_sub]
    ring

/-- Every unit key in the angular cap satisfies the signed directional bound. -/
theorem cap_dir_upper {v u k : E} {α : ℝ} (hv : ‖v‖ = 1)
    (hα : α ∈ Set.Icc 0 (Real.pi / 2)) (hk : ‖k‖ = 1) (hkv : Real.cos α ≤ ⟪k, v⟫_ℝ) :
    ⟪u, k⟫_ℝ ≤ capDir v u α := by
  by_cases hu : u = 0
  · simp [hu, capDir]
  have hn := norm_pos_iff.mpr hu
  obtain ⟨θ, hθ, ha, hb⟩ := polar hv hn
  obtain ⟨β, hβ, hd, he⟩ := polar hv (show 0 < ‖k‖ by rw [hk]; norm_num)
  rw [hk, one_mul] at hd he
  have hβα : β ≤ α := by
    rw [hd] at hkv
    exact (Real.strictAntiOn_cos.le_iff_ge
      ⟨hα.1, by linarith [hα.2, Real.pi_pos]⟩ hβ).1 hkv
  have hdif : max 0 (θ - α) ≤ |θ - β| :=
    max_le (abs_nonneg _) ((sub_le_sub_left hβα θ).trans (le_abs_self _))
  have hπ : |θ - β| ≤ Real.pi := abs_le.mpr
    ⟨by linarith [hθ.1, hβ.2], by linarith [hθ.2, hβ.1]⟩
  calc
    ⟪u, k⟫_ℝ ≤ ⟪u, v⟫_ℝ * ⟪k, v⟫_ℝ + ‖perp v u‖ * ‖perp v k‖ := by
      rw [perp_score hv u k]
      exact add_le_add_right (real_inner_le_norm _ _) _
    _ = ‖u‖ * Real.cos |θ - β| := by rw [ha, hb, hd, he, Real.cos_abs, Real.cos_sub]; ring
    _ ≤ ‖u‖ * Real.cos (max 0 (θ - α)) := mul_le_mul_of_nonneg_left
      (Real.cos_le_cos_of_nonneg_of_le_pi (le_max_left ..) hπ hdif) hn.le
    _ = capDir v u α := (cap_polar hv hn hα hθ ha hb).symm

private theorem norm_unit_scale {x : E} (hx : x ≠ 0) : ‖‖x‖⁻¹ • x‖ = 1 := by
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr (norm_nonneg _)),
    inv_mul_cancel₀ (norm_ne_zero_iff.mpr hx)]

private theorem rim_direction {v u w : E} (hv : ‖v‖ = 1) (hw : ‖w‖ = 1)
    (hwv : ⟪w, v⟫_ℝ = 0) :
    ∃ z : E, ‖z‖ = 1 ∧ ⟪z, v⟫_ℝ = 0 ∧ ⟪u, z⟫_ℝ = ‖perp v u‖ := by
  have hdot (z : E) (hz : ⟪z, v⟫_ℝ = 0) : ⟪u, z⟫_ℝ = ⟪perp v u, z⟫_ℝ := by
    rw [perp, inner_sub_left, real_inner_smul_left, real_inner_comm z v, hz, mul_zero, sub_zero]
  by_cases hp : perp v u = 0
  · exact ⟨w, hw, hwv, by rw [hdot w hwv, hp]; simp⟩
  · let z := ‖perp v u‖⁻¹ • perp v u
    have hz : ⟪z, v⟫_ℝ = 0 := by simp [z, real_inner_smul_left, perp_orth hv]
    refine ⟨z, norm_unit_scale hp, hz, ?_⟩
    rw [hdot z hz, show z = _ from rfl, real_inner_smul_right, real_inner_self_eq_norm_sq]
    field_simp [norm_ne_zero_iff.mpr hp]

/-- The normalized query or an explicit rim direction attains the unit-cap support.
A unit perpendicular supplies the rim direction for an axial query. -/
theorem cap_dir_attained {v u w : E} {α : ℝ} (hv : ‖v‖ = 1)
    (hα : α ∈ Set.Icc 0 (Real.pi / 2)) (hw : ‖w‖ = 1) (hwv : ⟪w, v⟫_ℝ = 0) :
    ∃ k : E, ‖k‖ = 1 ∧ Real.cos α ≤ ⟪k, v⟫_ℝ ∧ ⟪u, k⟫_ℝ = capDir v u α := by
  by_cases hu : u = 0
  · refine ⟨v, hv, ?_, by simp [hu, capDir]⟩
    simpa [real_inner_self_eq_norm_sq, hv] using Real.cos_le_one α
  have hn := norm_pos_iff.mpr hu
  by_cases hi : ‖u‖ * Real.cos α ≤ ⟪u, v⟫_ℝ
  · refine ⟨‖u‖⁻¹ • u, norm_unit_scale hu, ?_, ?_⟩
    · rw [real_inner_smul_left, ← div_eq_inv_mul]
      exact (le_div_iff₀ hn).2 (by linarith)
    · rw [capDir, ite_eq_left hi, real_inner_smul_right, real_inner_self_eq_norm_sq]
      field_simp [hn.ne']
  · obtain ⟨z, hz, hzv, huz⟩ := rim_direction (u := u) hv hw hwv
    have hvz : ⟪v, z⟫_ℝ = 0 := (real_inner_comm z v).trans hzv
    let k := Real.cos α • v + Real.sin α • z
    refine ⟨k, ?_, ?_, ?_⟩
    · have hc := Real.cos_nonneg_of_mem_Icc (show α ∈ Set.Icc (-(Real.pi / 2)) (Real.pi / 2)
          from ⟨by linarith [hα.1, Real.pi_pos], hα.2⟩)
      have hs := Real.sin_nonneg_of_nonneg_of_le_pi hα.1 (by linarith [hα.2, Real.pi_pos])
      have hkk : ‖k‖ ^ 2 = 1 := by
        dsimp only [k]
        rw [norm_add_sq_real, real_inner_smul_left, real_inner_smul_right, hvz]
        simp [norm_smul, hv, hz, abs_of_nonneg hc, abs_of_nonneg hs, Real.cos_sq_add_sin_sq]
      nlinarith [norm_nonneg k]
    · simp [k, inner_add_left, real_inner_smul_left, hv, hzv]
    · rw [capDir, ite_eq_right hi, perp_length hv]
      simp only [k, inner_add_right, real_inner_smul_right, huz]
      ring

private theorem radial_upper {g r lo hi : ℝ} (hl : lo ≤ r) (hh : r ≤ hi) :
    r * g ≤ hi * max g 0 + lo * min g 0 := by
  rcases le_total 0 g with hg | hg
  · simpa [max_eq_left hg, min_eq_right hg] using mul_le_mul_of_nonneg_right hh hg
  · simpa [max_eq_right hg, min_eq_left hg] using mul_le_mul_of_nonpos_right hl hg

/-- Every key in the shell satisfies its signed support bound, including a zero key. -/
theorem shell_support_upper {v u k : E} {α rMin rMax : ℝ} (hv : ‖v‖ = 1)
    (hα : α ∈ Set.Icc 0 (Real.pi / 2)) (hk : ‖k‖ ∈ Set.Icc rMin rMax)
    (hkv : ‖k‖ * Real.cos α ≤ ⟪k, v⟫_ℝ) : ⟪u, k⟫_ℝ ≤ shellSupport v u α rMin rMax := by
  apply le_trans _ (radial_upper hk.1 hk.2)
  by_cases hz : k = 0
  · simp [hz]
  have hn := norm_pos_iff.mpr hz
  have hd : Real.cos α ≤ ⟪‖k‖⁻¹ • k, v⟫_ℝ := by
    rw [real_inner_smul_left, ← div_eq_inv_mul]
    exact (le_div_iff₀ hn).2 (by linarith)
  have h := cap_dir_upper (u := u) hv hα (norm_unit_scale hz) hd
  rw [real_inner_smul_right, ← div_eq_inv_mul] at h
  simpa [mul_comm] using (div_le_iff₀ hn).1 h

/-- Scaling an attaining cap direction by the appropriate radial endpoint attains shell support. -/
theorem shell_support_attained {v u w : E} {α rMin rMax : ℝ} (hv : ‖v‖ = 1)
    (hα : α ∈ Set.Icc 0 (Real.pi / 2)) (hw : ‖w‖ = 1) (hwv : ⟪w, v⟫_ℝ = 0)
    (hr : 0 ≤ rMin) (hrr : rMin ≤ rMax) :
    ∃ k : E, ‖k‖ ∈ Set.Icc rMin rMax ∧ ‖k‖ * Real.cos α ≤ ⟪k, v⟫_ℝ ∧
      ⟪u, k⟫_ℝ = shellSupport v u α rMin rMax := by
  obtain ⟨d, hd, hdv, hud⟩ := cap_dir_attained (u := u) hv hα hw hwv
  obtain ⟨r, hrl, hrh, hrg⟩ : ∃ r, rMin ≤ r ∧ r ≤ rMax ∧
      r * capDir v u α = shellSupport v u α rMin rMax := by
    rcases le_total 0 (capDir v u α) with hg | hg
    · exact ⟨rMax, hrr, le_rfl, by simp [shellSupport, max_eq_left hg, min_eq_right hg]⟩
    · exact ⟨rMin, le_rfl, hrr, by simp [shellSupport, max_eq_right hg, min_eq_left hg]⟩
  have hr0 := hr.trans hrl
  have hk : ‖r • d‖ = r := by simp [norm_smul, abs_of_nonneg hr0, hd]
  refine ⟨r • d, ?_, ?_, ?_⟩
  · rw [hk]
    exact ⟨hrl, hrh⟩
  · rw [hk, real_inner_smul_left]
    exact mul_le_mul_of_nonneg_left hdv hr0
  · rw [real_inner_smul_right, hud, hrg]

/-- The origin clips negative support to zero in a solid truncated cone. -/
theorem solid_cap_support {v u : E} {α R : ℝ} (hv : ‖v‖ = 1)
    (hα : α ∈ Set.Icc 0 (Real.pi / 2)) (_hR : 0 ≤ R) :
    shellSupport v u α 0 R = R * max (capDir v u α) 0 ∧
    ∀ k : E, ‖k‖ ≤ R → ‖k‖ * Real.cos α ≤ ⟪k, v⟫_ℝ →
      ⟪u, k⟫_ℝ ≤ R * max (capDir v u α) 0 := by
  have h : shellSupport v u α 0 R = R * max (capDir v u α) 0 := by simp [shellSupport]
  refine ⟨h, fun k hk hkv => ?_⟩
  rw [← h]
  exact shell_support_upper hv hα ⟨norm_nonneg k, hk⟩ hkv

/-- At an interior aperture the fixed-radius cap improves the ball bound strictly
whenever the query has a nonzero axial component. -/
theorem cap_dominates_ball {v u : E} {α R : ℝ} (hv : ‖v‖ = 1)
    (hR : 0 < R) (hα : α ∈ Set.Ioo 0 (Real.pi / 2)) (hn : 0 < ‖u‖) :
    R * capDir v u α ≤ ballCapUpper v u α R ∧
    (⟪u, v⟫_ℝ ≠ 0 → R * capDir v u α < ballCapUpper v u α R) := by
  have hc := Real.cos_pos_of_mem_Ioo (show α ∈ Set.Ioo (-(Real.pi / 2)) (Real.pi / 2)
    from ⟨by linarith [hα.1, Real.pi_pos], hα.2⟩)
  have hs := Real.sin_pos_of_pos_of_lt_pi hα.1 (by linarith [hα.2, Real.pi_pos])
  have hs1 : Real.sin α < 1 := by
    simpa using Real.sin_lt_sin_of_lt_of_le_pi_div_two
      (show -(Real.pi / 2) ≤ α by linarith [Real.pi_pos, hα.1]) le_rfl hα.2
  unfold capDir ballCapUpper
  dsimp only
  split
  · rename_i hi
    have ht : 1 < Real.cos α ^ 2 + Real.sin α := by
      nlinarith [Real.sin_sq_add_cos_sq α, mul_pos hs (sub_pos.mpr hs1)]
    have h : ‖u‖ < ⟪u, v⟫_ℝ * Real.cos α + ‖u‖ * Real.sin α := by
      nlinarith only [mul_lt_mul_of_pos_left ht hn, mul_le_mul_of_nonneg_right hi hc.le]
    exact ⟨(mul_lt_mul_of_pos_left h hR).le, fun _ => mul_lt_mul_of_pos_left h hR⟩
  · rw [perp_length hv]
    have he := perp_energy hv u
    have hb : ‖perp v u‖ ≤ ‖u‖ := by nlinarith [sq_nonneg ⟪u, v⟫_ℝ, norm_nonneg u]
    constructor
    · exact mul_le_mul_of_nonneg_left (add_le_add_right (mul_le_mul_of_nonneg_right hb hs.le) _) hR.le
    · intro ha
      have hlt : ‖perp v u‖ < ‖u‖ := by nlinarith [sq_pos_of_ne_zero ha]
      exact mul_lt_mul_of_pos_left (add_lt_add_right (mul_lt_mul_of_pos_right hlt hs) _) hR

private theorem nonpositive_product {r x : ℝ} (hr : 0 < r) : r * x ≤ 0 ↔ x ≤ 0 := by
  simpa only [mul_zero] using (mul_le_mul_iff_right₀ (b := x) (c := 0) hr)

/-- For a nonzero query the sine threshold exactly characterizes zero after ReLU,
including both endpoint apertures. The test is independent of the positive radius. -/
theorem relu_zero_zone_cap {v u : E} {α : ℝ} (hv : ‖v‖ = 1)
    (hα : α ∈ Set.Icc 0 (Real.pi / 2)) (hn : 0 < ‖u‖) :
    capDir v u α ≤ 0 ↔ ⟪u, v⟫_ℝ ≤ -‖u‖ * Real.sin α := by
  obtain ⟨θ, hθ, ha, hb⟩ := polar hv hn
  have hπ2 : Real.pi / 2 ∈ Set.Icc 0 Real.pi := ⟨Real.pi_div_two_pos.le, by linarith [Real.pi_pos]⟩
  have hd : max 0 (θ - α) ∈ Set.Icc 0 Real.pi :=
    ⟨le_max_left .., max_le Real.pi_pos.le (by linarith [hθ.2, hα.1])⟩
  have hh : α + Real.pi / 2 ∈ Set.Icc 0 Real.pi :=
    ⟨by linarith [hα.1, Real.pi_pos], by linarith [hα.2]⟩
  rw [cap_polar hv hn hα hθ ha hb, nonpositive_product hn, ha,
    neg_mul, ← mul_neg, ← Real.cos_add_pi_div_two, mul_le_mul_iff_right₀ hn]
  calc
    Real.cos (max 0 (θ - α)) ≤ 0 ↔ Real.pi / 2 ≤ max 0 (θ - α) := by
      simpa only [Real.cos_pi_div_two] using Real.strictAntiOn_cos.le_iff_ge hd hπ2
    _ ↔ α + Real.pi / 2 ≤ θ := by rw [le_max_iff]; constructor <;> intro h <;> grind [Real.pi_pos]
    _ ↔ Real.cos θ ≤ Real.cos (α + Real.pi / 2) := (Real.strictAntiOn_cos.le_iff_ge hθ hh).symm

/-- At and above 45 degrees the raw ball needs the tangent threshold. Above 45 degrees
this is below the Cauchy–Schwarz lower bound, while the cap still certifies the sine zone. -/
theorem relu_zero_zone_ball_impossible_ge_45 {v u : E} {α R : ℝ} (hv : ‖v‖ = 1)
    (hR : 0 < R) (hα : α ∈ Set.Ico (Real.pi / 4) (Real.pi / 2)) (hn : 0 < ‖u‖) :
    (ballCapUpper v u α R ≤ 0 ↔ ⟪u, v⟫_ℝ ≤ -‖u‖ * Real.tan α) ∧
    (Real.pi / 4 < α → -‖u‖ * Real.tan α < -‖u‖ ∧ 0 < ballCapUpper v u α R) ∧
    (⟪u, v⟫_ℝ ≤ -‖u‖ * Real.sin α → capDir v u α ≤ 0) := by
  have h0 : 0 ≤ α := by linarith [hα.1, Real.pi_pos]
  have hc := Real.cos_pos_of_mem_Ioo (show α ∈ Set.Ioo (-(Real.pi / 2)) (Real.pi / 2)
    from ⟨by linarith [Real.pi_pos], hα.2⟩)
  have ht : ballCapUpper v u α R ≤ 0 ↔ ⟪u, v⟫_ℝ ≤ -‖u‖ * Real.tan α := by
    rw [ballCapUpper, nonpositive_product hR, Real.tan_eq_sin_div_cos, ← mul_div_assoc,
      le_div_iff₀ hc]
    constructor <;> intro h <;> linarith
  refine ⟨ht, fun h => ?_, (relu_zero_zone_cap hv ⟨h0, hα.2.le⟩ hn).2⟩
  have ht1 : 1 < Real.tan α := by
    simpa only [Real.tan_pi_div_four] using
      Real.tan_lt_tan_of_nonneg_of_lt_pi_div_two (by linarith [Real.pi_pos]) hα.2 h
  have hlt : -‖u‖ * Real.tan α < -‖u‖ := by nlinarith [mul_lt_mul_of_pos_left ht1 hn]
  have hlow : -‖u‖ ≤ ⟪u, v⟫_ℝ := by simpa [hv] using neg_le_of_abs_le (abs_real_inner_le_norm u v)
  exact ⟨hlt, lt_of_not_ge fun hball => (ht.1 hball).not_gt (hlt.trans_le hlow)⟩

/-- The anti-axial unit query certifies zero throughout the closed range of cap apertures. -/
theorem anti_axis_relu_zero {v : E} {α : ℝ} (hv : ‖v‖ = 1)
    (hα : α ∈ Set.Icc 0 (Real.pi / 2)) : capDir v (-v) α ≤ 0 := by
  apply (relu_zero_zone_cap hv hα (by simp [hv])).2
  simpa [inner_neg_left, hv] using Real.sin_le_one α

/-- At aperture π/6 the raw ball bound is negative for the anti-axial query,
yet the origin is a feasible key of score zero in the solid unit cone. -/
theorem raw_ball_unsound_for_solid_cone {v : E} (hv : ‖v‖ = 1) :
    ballCapUpper v (-v) (Real.pi / 6) 1 = -Real.sqrt 3 / 2 + 1 / 2 ∧
    -Real.sqrt 3 / 2 + 1 / 2 < 0 ∧
    ‖(0 : E)‖ ≤ 1 ∧ ‖(0 : E)‖ * Real.cos (Real.pi / 6) ≤ ⟪(0 : E), v⟫_ℝ ∧
    ⟪-v, (0 : E)⟫_ℝ = 0 := by
  refine ⟨?_, ?_, by simp, by simp, by simp⟩
  · simp [ballCapUpper, inner_neg_left, hv, Real.cos_pi_div_six, Real.sin_pi_div_six, neg_div]
  · nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3), Real.sqrt_nonneg 3]

/-- Four-head cap bound obtained by maximizing shell support over all sixteen head subsets. -/
noncomputable def qsaCapUpper (v : E) (q : Fin 4 → E) (α rMin rMax c : ℝ) : ℝ :=
  c * univ.sup' univ_nonempty fun A : Finset (Fin 4) =>
    max 0 (shellSupport v (∑ h ∈ A, q h) α rMin rMax)

/-- The subset of heads with positive inner product witnesses the four-head score bound. -/
theorem qsa_cap_score_upper {v k : E} (q : Fin 4 → E) {α rMin rMax c : ℝ}
    (hv : ‖v‖ = 1) (hα : α ∈ Set.Icc 0 (Real.pi / 2)) (hc : 0 ≤ c)
    (hk : ‖k‖ ∈ Set.Icc rMin rMax) (hkv : ‖k‖ * Real.cos α ≤ ⟪k, v⟫_ℝ) :
    c * ∑ h : Fin 4, max 0 ⟪q h, k⟫_ℝ ≤ qsaCapUpper v q α rMin rMax c := by
  let A := univ.filter fun h : Fin 4 => 0 < ⟪q h, k⟫_ℝ
  have ha : ∑ h : Fin 4, max 0 ⟪q h, k⟫_ℝ = ⟪∑ h ∈ A, q h, k⟫_ℝ := by
    simp only [A, sum_inner, sum_filter]
    apply sum_congr rfl
    intro h _
    split
    · rename_i hp
      exact max_eq_right hp.le
    · rename_i hp
      simpa only [inner_zero_left] using max_eq_left (le_of_not_gt hp)
  rw [ha, qsaCapUpper]
  apply mul_le_mul_of_nonneg_left _ hc
  exact (shell_support_upper hv hα hk hkv).trans ((le_max_right ..).trans
    (le_sup' (fun B : Finset (Fin 4) => max 0 (shellSupport v (∑ h ∈ B, q h) α rMin rMax))
      (mem_univ A)))

/-- Scanning live clusters preserves exactly the visible keys meeting the four-head threshold.
For a disjoint directory, the visit count beats a full scan exactly when skipped keys
outnumber the directory entries. -/
theorem cluster_directory_exact_and_work
    (clusters live U : Finset ℕ) (members : ℕ → Finset ℕ) (key axis : ℕ → E)
    (q : Fin 4 → E) (α rMin rMax : ℕ → ℝ) {c τ : ℝ}
    (hc : 0 ≤ c) (hU : U = clusters.biUnion members) (hlive : live ⊆ clusters)
    (hdis : (clusters : Set ℕ).PairwiseDisjoint members)
    (haxis : ∀ m ∈ clusters, ‖axis m‖ = 1)
    (hα : ∀ m ∈ clusters, α m ∈ Set.Icc 0 (Real.pi / 2))
    (hshell : ∀ m ∈ clusters, ∀ i ∈ members m, ‖key i‖ ∈ Set.Icc (rMin m) (rMax m) ∧
      ‖key i‖ * Real.cos (α m) ≤ ⟪key i, axis m⟫_ℝ)
    (hskip : ∀ m ∈ clusters, m ∉ live → qsaCapUpper (axis m) q (α m) (rMin m) (rMax m) c < τ) :
    (U.filter fun i => τ ≤ c * ∑ h : Fin 4, max 0 ⟪q h, key i⟫_ℝ) =
      ((live.biUnion members).filter fun i => τ ≤ c * ∑ h : Fin 4, max 0 ⟪q h, key i⟫_ℝ) ∧
    (clusters.card + ∑ m ∈ live, (members m).card < U.card ↔
      clusters.card < ∑ m ∈ clusters \ live, (members m).card) := by
  rw [hU]
  constructor
  · ext i
    simp only [mem_filter, mem_biUnion]
    constructor
    · rintro ⟨⟨m, hm, hi⟩, hscore⟩
      refine ⟨⟨m, ?_, hi⟩, hscore⟩
      by_contra hdead
      obtain ⟨hr, hv⟩ := hshell m hm i hi
      exact (hskip m hm hdead).not_ge (hscore.trans
        (qsa_cap_score_upper q (haxis m hm) (hα m hm) hc hr hv))
    · rintro ⟨⟨m, hm, hi⟩, hscore⟩
      exact ⟨⟨m, hlive hm, hi⟩, hscore⟩
  · rw [card_biUnion hdis, ← sum_sdiff hlive]
    omega

end MLResearch.QSAMoonshotSphericalCap
