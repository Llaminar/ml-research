/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Basic.Real.Basic
import Mathlib.Tactic

namespace MLResearch

/-!
Shared elementary algebraic and inequality helpers used across
`MLResearch` modules.
-/

/-- Squared error is nonnegative. -/
theorem sq_loss_nonneg (y yHat : ℝ) : 0 ≤ (y - yHat) ^ 2 :=
  sq_nonneg (y - yHat)

/-- Squared error vanishes if and only if the prediction matches the target. -/
theorem sq_loss_eq_zero_iff (y yHat : ℝ) : (y - yHat) ^ 2 = 0 ↔ y = yHat := by
  rw [sq_eq_zero_iff, sub_eq_zero]

/-- Squared error is symmetric in its arguments. -/
theorem sq_loss_symm (y yHat : ℝ) : (y - yHat) ^ 2 = (yHat - y) ^ 2 := by
  ring

/-- Relaxed triangle inequality for squared error. -/
theorem sq_loss_add_le (x y z : ℝ) :
    (x - z) ^ 2 ≤ 2 * (x - y) ^ 2 + 2 * (y - z) ^ 2 := by
  have h : 0 ≤ ((x - y) - (y - z)) ^ 2 := sq_nonneg _
  linarith

/-- Weighted Young's inequality for real scalars. -/
theorem young_sq_le {ε : ℝ} (hε : 0 < ε) (a b : ℝ) :
    2 * a * b ≤ ε * a ^ 2 + b ^ 2 / ε := by
  have h : 0 ≤ (ε * a - b) ^ 2 := sq_nonneg _
  have h1 : 2 * ε * a * b ≤ ε ^ 2 * a ^ 2 + b ^ 2 := by linarith
  have h2 : (2 * ε * a * b) / ε ≤ (ε ^ 2 * a ^ 2 + b ^ 2) / ε :=
    div_le_div_of_nonneg_right h1 hε.le
  have hε0 : ε ≠ 0 := hε.ne'
  have hlhs : (2 * ε * a * b) / ε = 2 * a * b := by field_simp
  have hrhs : (ε ^ 2 * a ^ 2 + b ^ 2) / ε = ε * a ^ 2 + b ^ 2 / ε := by field_simp
  linarith

/-- A convex combination of `a ≤ b` stays in `[a, b]`. -/
theorem convex_comb_mem_Icc {t a b : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) (hab : a ≤ b) :
    a ≤ (1 - t) * a + t * b ∧ (1 - t) * a + t * b ≤ b := by
  constructor <;> nlinarith

/-- Two-point Jensen inequality for the quadratic function `x ↦ x ^ 2`. -/
theorem sq_convex_comb_le {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) (a b : ℝ) :
    ((1 - t) * a + t * b) ^ 2 ≤ (1 - t) * a ^ 2 + t * b ^ 2 := by
  have h : (1 - t) * a ^ 2 + t * b ^ 2 - ((1 - t) * a + t * b) ^ 2 =
      t * (1 - t) * (a - b) ^ 2 := by ring
  have hnn : 0 ≤ t * (1 - t) * (a - b) ^ 2 := by
    positivity
  linarith

#print axioms sq_loss_nonneg
#print axioms sq_loss_eq_zero_iff
#print axioms sq_loss_add_le
#print axioms young_sq_le
#print axioms sq_convex_comb_le

end MLResearch
