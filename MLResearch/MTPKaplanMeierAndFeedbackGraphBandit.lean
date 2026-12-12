/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Batch 31, Track 105. Prefix feedback and renewal depth

Depth D has D + 1 possible accepted lengths. A factor at index i tests hop i + 1.
The empirical results use unclipped, nonterminal verified-state transactions.
-/

namespace MLResearch.MTPKaplanMeierAndFeedbackGraphBandit

open Finset

variable {D : ℕ}

section Histogram

/-- Number of runs reaching at least m accepted hops, including full accepts. -/
def histSurvival (h : Fin (D + 1) → ℕ) (m : ℕ) : ℕ :=
  ∑ j, if m ≤ j.val then h j else 0

/-- Total verified progress of the same runs truncated to depth k. -/
def histExpectedProgress (h : Fin (D + 1) → ℕ) (k : ℕ) : ℕ :=
  (∑ j, h j) + ∑ j, h j * min j.val k

variable (h : Fin (D + 1) → ℕ)

/-- Each additional hop contributes precisely the prefixes that passed it. -/
theorem hist_step (k : ℕ) :
    histExpectedProgress h (k + 1) = histExpectedProgress h k + histSurvival h (k + 1) := by
  unfold histExpectedProgress histSurvival
  rw [add_assoc]
  congr 1
  rw [← sum_add_distrib]
  apply sum_congr rfl
  intro j _
  by_cases hj : k + 1 ≤ j.val
  · rw [ite_eq_left hj, min_eq_right hj, min_eq_right (by omega), Nat.mul_succ]
  · rw [ite_eq_right hj, min_eq_left (by omega), min_eq_left (by omega), add_zero]

/-- Layer counting gives all counterfactual progress totals in one window. -/
theorem hist_double_sum (k : ℕ) :
    histExpectedProgress h k = (∑ j, h j) + ∑ i ∈ range k, histSurvival h (i + 1) := by
  induction k with
  | zero => simp [histExpectedProgress]
  | succ k ih => rw [hist_step, ih, sum_range_succ, add_assoc]

/-- Empirical survival counts decrease weakly with the threshold. -/
theorem hist_survival_antitone : Antitone (histSurvival h) := by
  intro i j hij
  unfold histSurvival
  apply sum_le_sum
  intro a _
  split_ifs <;> omega

/-- Truncated progress increases weakly with depth. -/
theorem hist_monotone : Monotone (histExpectedProgress h) := by
  apply monotone_nat_of_le_succ
  intro k
  rw [hist_step]
  omega

/-- Discrete concavity, including empty bins and the saturated suffix. -/
theorem hist_concave (k : ℕ) :
    histExpectedProgress h (k + 2) + histExpectedProgress h k ≤
      2 * histExpectedProgress h (k + 1) := by
  rw [hist_step h (k + 1), hist_step]
  have := hist_survival_antitone h (show k + 1 ≤ k + 1 + 1 by omega)
  omega

/-- The four-scalar interval for positive k ≤ d. At d = 2 the cap is zero. -/
def scoreBounds (d k r a z f : ℕ) : ℕ × ℕ :=
  let n := r - z - f
  let s := a - d * f
  let x := s - n
  if k = d then (r + a, r + a) else
    (r + k * f + n + x / (d - 2) * (k - 1) + min (x % (d - 2)) (k - 1),
     r + k * f + min s (k * n))

private def middle (j : Fin (D + 1)) : ℕ :=
  if j = 0 ∨ j = Fin.last D then 0 else h j

private theorem split_bins (k : ℕ) (hk : 1 ≤ k) (hd : k ≤ D) :
    (∑ j, h j * min j.val k) = k * h (Fin.last D) + (∑ j, middle h j) +
      ∑ j, middle h j * min (j.val - 1) (k - 1) := by
  have he : k * h (Fin.last D) =
      ∑ j, if j = Fin.last D then k * h j else 0 := by simp
  rw [he, ← sum_add_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intro j _
  by_cases hf : j = Fin.last D
  · subst j
    simp [middle, min_eq_right hd, mul_comm]
  by_cases hz : j = 0
  · subst j
    simp [hf, middle]
  have hj : j.val ≠ 0 := fun e => hz (Fin.ext e)
  have eq : min j.val k = 1 + min (j.val - 1) (k - 1) := by omega
  simp [middle, eq, hf, hz, mul_add]

-- At most a bins can spend their entire capacity c, the rest spend b in total.
private theorem packing (x c t a b : ℕ) (ht : t ≤ c) (hx : x ≤ a * c + b) :
    x / c * t + min (x % c) t ≤ a * t + b := by
  by_cases hq : a ≤ x / c
  · have hmul := Nat.mul_le_mul_left (x / c - a) ht
    rw [Nat.sub_mul, Nat.sub_mul] at hmul
    have he := Nat.div_add_mod x c
    rw [mul_comm c] at he
    have := Nat.mul_le_mul_right c hq
    omega
  · have := Nat.mul_le_mul_right t (show x / c + 1 ≤ a by omega)
    rw [Nat.succ_mul] at this
    omega

private theorem packed_lower {t : ℕ} (ht : t ≤ D - 2) :
    let x := ∑ j, middle h j * (j.val - 1)
    x / (D - 2) * t + min (x % (D - 2)) t ≤
      ∑ j, middle h j * min (j.val - 1) t := by
  let large := fun j : Fin (D + 1) => if t ≤ j.val - 1 then middle h j else 0
  let small := fun j : Fin (D + 1) => if t ≤ j.val - 1 then 0 else middle h j * (j.val - 1)
  apply le_trans (packing _ _ _ (∑ j, large j) (∑ j, small j) ht ?_)
  · rw [sum_mul, ← sum_add_distrib]
    apply sum_le_sum
    intro j _
    by_cases hj : t ≤ j.val - 1
    · simp [large, small, hj]
    · simp [large, small, hj, min_eq_left (by omega : j.val - 1 ≤ t)]
  · rw [sum_mul, ← sum_add_distrib]
    apply sum_le_sum
    intro j _
    by_cases hj : t ≤ j.val - 1
    · simp only [large, small, ite_eq_left hj, add_zero]
      by_cases hf : j = Fin.last D
      · simp [middle, hf]
      have : j.val ≠ D := fun e => hf (Fin.ext e)
      exact Nat.mul_le_mul_left _ (by omega)
    · simp [large, small, hj]

/-- Exact inclusion in the integer quotient/remainder bounds of the survival selector. -/
theorem hist_interval {k : ℕ} (hk : 1 ≤ k) (hd : k ≤ D) :
    let bounds := scoreBounds D k (∑ j, h j) (∑ j, h j * j.val) (h 0) (h (Fin.last D))
    bounds.1 ≤ histExpectedProgress h k ∧ histExpectedProgress h k ≤ bounds.2 := by
  have hr : (∑ j, h j) = h 0 + h (Fin.last D) + ∑ j, middle h j := by
    have e (i : Fin (D + 1)) : h i = ∑ j, if j = i then h j else 0 := by simp
    rw [e 0, e (Fin.last D), ← sum_add_distrib, ← sum_add_distrib]
    apply sum_congr rfl
    intro j _
    have hn : (0 : Fin (D + 1)) ≠ Fin.last D := by
      intro he
      have := congrArg Fin.val he
      simp at this
      omega
    by_cases hz : j = 0
    · subst j
      simp [middle, hn]
    by_cases hf : j = Fin.last D
    · subst j
      simp [middle, show D ≠ 0 by omega]
    · simp [middle, hz, hf]
  have ha := split_bins h D (by omega) le_rfl
  have hu (j : Fin (D + 1)) : j.val ≤ D := by omega
  simp only [min_eq_left (hu _), min_eq_left (Nat.sub_le_sub_right (hu _) 1)] at ha
  by_cases he : k = D
  · subst k
    simp [scoreBounds, histExpectedProgress, min_eq_left (hu _)]
  let n := ∑ j, middle h j
  let x := ∑ j, middle h j * (j.val - 1)
  let y := ∑ j, middle h j * min (j.val - 1) (k - 1)
  have hn : (∑ j, h j) - h 0 - h (Fin.last D) = n := by unfold n; omega
  have hs : (∑ j, h j * j.val) - D * h (Fin.last D) = n + x := by unfold n x; omega
  have hy : y ≤ x := sum_le_sum fun _ _ => Nat.mul_le_mul_left _ (min_le_left _ _)
  have hc : y ≤ n * (k - 1) := by
    unfold n
    rw [sum_mul]
    exact sum_le_sum fun _ _ => Nat.mul_le_mul_left _ (min_le_right _ _)
  have hl := packed_lower h (show k - 1 ≤ D - 2 by omega)
  have hm : k * n = n + n * (k - 1) := by
    rw [mul_comm, Nat.mul_sub, mul_one]
    have := Nat.mul_le_mul_left n hk
    omega
  simp only [scoreBounds, ite_eq_right he, hn, hs, Nat.add_sub_cancel_left, histExpectedProgress,
    split_bins h k hk hd, hm]
  change x / (D - 2) * (k - 1) + min (x % (D - 2)) (k - 1) ≤ y at hl
  dsimp [n, x, y] at *
  omega

/-- At depth four the same (2,4,0,0) straddles a 12/11 cost ratio at depth two. -/
theorem hist_strict_separation :
    let a : Fin 5 → ℕ := ![0, 1, 0, 1, 0]
    let b : Fin 5 → ℕ := ![0, 0, 2, 0, 0]
    let w := scoreBounds 4 2 2 4 0 0
    let c : Fin 5 → ℕ := ![0, 1, 2, 1, 0]
    let v := scoreBounds 4 2 4 8 0 0
    (∑ j, a j) = (∑ j, b j) ∧ a 0 = b 0 ∧ a 4 = b 4 ∧
    histExpectedProgress a 4 = 6 ∧ histExpectedProgress b 4 = 6 ∧
    w.1 = histExpectedProgress a 2 ∧ w.2 = histExpectedProgress b 2 ∧
    w.1 * 12 < 6 * 11 ∧ 6 * 11 < w.2 * 12 ∧
    v.1 < histExpectedProgress c 2 ∧ histExpectedProgress c 2 < v.2 ∧
    v.1 * 8 < histExpectedProgress c 4 * 7 ∧
    histExpectedProgress c 4 * 7 < histExpectedProgress c 2 * 8 := by
  simp [Fin.sum_univ_succ, histExpectedProgress, scoreBounds]

end Histogram


noncomputable section

section Risk

variable {ι : Type} [Fintype ι]

/-- Weighted histories. Index i is exposed by depth > i and prefix length ≥ i. -/
def atRisk (w d l : ι → ℕ) (i : ℕ) : ℕ :=
  ∑ j, if i < d j ∧ i ≤ l j then w j else 0

/-- Weighted passes of hop i + 1. -/
def passes (w d l : ι → ℕ) (i : ℕ) : ℕ :=
  ∑ j, if i < d j ∧ i < l j then w j else 0

/-- Only an uncensored end contributes a failure. Full prefixes contribute none. -/
theorem risk_decomposition (w d l : ι → ℕ) (i : ℕ) :
    atRisk w d l i = passes w d l i + ∑ j, if l j = i ∧ i < d j then w j else 0 := by
  unfold atRisk passes
  rw [← sum_add_distrib]
  apply sum_congr rfl
  intro j _
  split_ifs <;> omega

/-- Product-limit estimator. An empty risk set uses the zero convention here. -/
def kaplanMeier (n s : ℕ → ℕ) (k : ℕ) : ℝ :=
  ∏ i ∈ range k, (s i : ℝ) / n i

/-- The product telescopes even if the empirical survival hits zero before D. -/
theorem km_single_depth (h : Fin (D + 1) → ℕ) (hr : 0 < ∑ j, h j) {k : ℕ} (hk : k ≤ D) :
    kaplanMeier (atRisk h (fun _ => D) Fin.val) (passes h (fun _ => D) Fin.val) k =
      (histSurvival h k : ℝ) / ↑(∑ j, h j) := by
  unfold kaplanMeier
  induction k with
  | zero =>
    have hn : (↑(∑ j, h j) : ℝ) ≠ 0 := by positivity
    simp [histSurvival, -Nat.cast_sum, hn]
  | succ k ih =>
    have hd : k < D := hk
    have ha : atRisk h (fun _ => D) Fin.val k = histSurvival h k := by
      simp [atRisk, histSurvival, hd]
    have hs : passes h (fun _ => D) Fin.val k = histSurvival h (k + 1) := by
      simp [passes, histSurvival, hd]
    rw [prod_range_succ, ih hd.le, ha, hs]
    by_cases hz : histSurvival h k = 0
    · have hz' := hist_survival_antitone h (show k ≤ k + 1 by omega)
      simp [hz, show histSurvival h (k + 1) = 0 by omega]
    have hn : (histSurvival h k : ℝ) ≠ 0 := by exact_mod_cast hz
    field_simp

end Risk

section Likelihood

/-- One Bernoulli block with s successes from n trials. -/
def blockLL (n s q : ℝ) : ℝ := s * Real.log q + (n - s) * Real.log (1 - q)

/-- Strict Gibbs inequality for an interior Bernoulli law. -/
theorem gibbs_strict {p q : ℝ} (hp : 0 < p) (hp' : p < 1)
    (hq : 0 < q) (hq' : q < 1) (hne : q ≠ p) :
    0 < p * Real.log (p / q) + (1 - p) * Real.log ((1 - p) / (1 - q)) := by
  have a := sub_pos.mpr hp'
  have b := sub_pos.mpr hq'
  have h₁ := mul_lt_mul_of_pos_left (Real.log_lt_sub_one_of_pos (div_pos hq hp)
    (mt (div_eq_one_iff_eq hp.ne').mp hne)) hp
  have h₂ := mul_le_mul_of_nonneg_left
    (Real.log_le_sub_one_of_pos (div_pos b a)) a.le
  rw [mul_sub, mul_div_cancel₀ _ hp.ne', Real.log_div hq.ne' hp.ne'] at h₁
  rw [mul_sub, mul_div_cancel₀ _ a.ne', Real.log_div b.ne' a.ne'] at h₂
  rw [Real.log_div hp.ne' hq.ne', Real.log_div a.ne' b.ne']
  linarith

private theorem block_strict {n s q : ℝ} (hs : 0 < s) (hn : s < n)
    (hq : 0 < q) (hq' : q < 1) (hne : q ≠ s / n) :
    blockLL n s q < blockLL n s (s / n) := by
  have hn' := hs.trans hn
  have hp := div_pos hs hn'
  have hp' := (div_lt_one hn').mpr hn
  have h := mul_pos hn' (gibbs_strict hp hp' hq hq' hne)
  rw [Real.log_div hp.ne' hq.ne', Real.log_div (sub_pos.mpr hp').ne'
    (sub_pos.mpr hq').ne', mul_add, ← mul_assoc, mul_div_cancel₀ _ hn'.ne',
    ← mul_assoc n, mul_sub n, mul_div_cancel₀ _ hn'.ne'] at h
  unfold blockLL
  linarith

/-- Conditional log likelihood of all exposed hops, up to a data-only constant. -/
def logLikelihood (D : ℕ) (n s : ℕ → ℕ) (q : ℕ → ℝ) : ℝ :=
  ∑ i ∈ range D, blockLL (n i) (s i) (q i)

/-- The unconstrained product-limit factors maximize the joint likelihood uniquely
on the observed coordinates with interior counts. -/
theorem npmle_unique (n s : ℕ → ℕ) (q : ℕ → ℝ)
    (hc : ∀ i < D, 0 < s i ∧ s i < n i) (hq : ∀ i < D, 0 < q i ∧ q i < 1) :
    let p := fun i => (s i : ℝ) / n i
    logLikelihood D n s q ≤ logLikelihood D n s p ∧
    (logLikelihood D n s q = logLikelihood D n s p ↔ ∀ i < D, q i = p i) := by
  intro p
  have strict (i : ℕ) (hi : i ∈ range D) (hne : q i ≠ p i) :
      blockLL (n i) (s i) (q i) < blockLL (n i) (s i) (p i) := by
    have h := mem_range.mp hi
    exact block_strict (by exact_mod_cast (hc i h).1) (by exact_mod_cast (hc i h).2)
      (hq i h).1 (hq i h).2 hne
  have weak (i : ℕ) (hi : i ∈ range D) :
      blockLL (n i) (s i) (q i) ≤ blockLL (n i) (s i) (p i) := by
    by_cases he : q i = p i
    · rw [he]
    · exact (strict i hi he).le
  refine ⟨sum_le_sum weak, ?_, ?_⟩
  · intro he
    by_contra! h
    obtain ⟨i, hi, hne⟩ := h
    exact (sum_lt_sum weak ⟨i, mem_range.mpr hi, strict i (mem_range.mpr hi) hne⟩).ne he
  · intro he
    exact sum_congr rfl fun i hi => by rw [he i (mem_range.mp hi)]

end Likelihood


section Tail

/-- Removing the initial successes and final censoring gives tail passes and trials. -/
theorem tail_counts (h : Fin (D + 1) → ℕ) (hd : 0 < D) :
    let r := ∑ j, h j
    let a := ∑ j, h j * j.val
    (∑ i ∈ range (D - 1), histSurvival h (i + 2)) = a - (r - h 0) ∧
    (∑ i ∈ range (D - 1), histSurvival h (i + 1)) = a - h (Fin.last D) := by
  have h₁ : histSurvival h 1 + h 0 = ∑ j, h j := by
    have e : h 0 = ∑ j, if j = 0 then h j else 0 := by simp
    unfold histSurvival
    rw [e, ← sum_add_distrib]
    apply sum_congr rfl
    intro j _
    by_cases hj : j = 0
    · simp [hj]
    have : j.val ≠ 0 := fun eq => hj (Fin.ext eq)
    simp [hj, show 1 ≤ j.val by omega]
  have hD : histSurvival h D = h (Fin.last D) := by
    unfold histSurvival
    rw [sum_eq_single (Fin.last D)]
    · simp
    · intro j _ hj
      have : j.val ≠ D := fun eq => hj (Fin.ext eq)
      exact ite_eq_right (by omega)
    · simp
  have e := hist_double_sum h D
  have hu (j : Fin (D + 1)) : j.val ≤ D := by omega
  simp only [histExpectedProgress, min_eq_left (hu _), Nat.add_left_cancel_iff] at e
  have front := sum_range_succ' (fun i => histSurvival h (i + 1)) (D - 1)
  have back := sum_range_succ (fun i => histSurvival h (i + 1)) (D - 1)
  rw [Nat.sub_add_cancel hd, ← e] at front back
  rw [hD] at back
  dsimp
  simp only [Nat.add_assoc, one_add_one_eq_two, zero_add] at front
  omega

/-- Uniform-prior posterior mean after s passes in n trials. -/
def betaMean (n s : ℝ) : ℝ := (s + 1) / (n + 2)

/-- Pooling adds r initial trials with b successes. The posterior and raw offsets
have different reference rates. Substitute b = R − Z, n = A − F and s = A − b. -/
theorem pooling_gap {r b n s : ℝ} (hr : 0 < r) (hn : 0 < n) :
    betaMean (r + n) (b + s) - betaMean n s =
      r / (r + n + 2) * (b / r - betaMean n s) ∧
    (b + s) / (r + n) - s / n = r / (r + n) * (b / r - s / n) ∧
    betaMean (r + n) (b + s) - s / n =
      (r * (b / r - s / n) + (1 - 2 * (s / n))) / (r + n + 2) := by
  unfold betaMean
  refine ⟨?_, ?_, ?_⟩ <;> field_simp <;> ring

/-- The exact directional test compares the first hop to the conditional posterior. -/
theorem pooling_sign {r b n s : ℝ} (hr : 0 < r) (hn : 0 < n) :
    (betaMean n s < betaMean (r + n) (b + s) ↔ betaMean n s < b / r) ∧
    (betaMean (r + n) (b + s) < betaMean n s ↔ b / r < betaMean n s) := by
  have e := (pooling_gap (b := b) (s := s) hr hn).1
  have hp : 0 < r / (r + n + 2) := by positivity
  constructor
  · rw [← sub_pos, e, mul_pos_iff_of_pos_left hp, sub_pos]
  · rw [← sub_neg, e, mul_neg_iff, sub_neg, sub_pos]
    grind

/-- Depth-two windows (Z, middle, F) = (1,7,2) and (6,0,4) separate both ways.
Two depth-three examples reverse the raw sign after smoothing. The final
inequalities also test the pooled mean against the unsmoothed continuation. -/
theorem pooling_witnesses :
    (2 / 9 : ℝ) < 9 / 10 ∧ betaMean 9 2 < betaMean 19 11 ∧
    (4 / 10 : ℝ) < 4 / 4 ∧ betaMean 14 8 < betaMean 4 4 ∧
    (2 / 6 : ℝ) < 5 / 14 ∧ betaMean 20 7 < betaMean 6 2 ∧
    (3 / 4 : ℝ) < 4 / 5 ∧ betaMean 5 4 < betaMean 9 7 ∧
    betaMean 9 7 < 3 / 4 ∧ (4 / 17 : ℝ) < 1 / 4 ∧ (1 / 4 : ℝ) < betaMean 21 5 := by
  norm_num [betaMean]

/-- Survival through k hops using zero-based conditional probabilities. -/
def survival (p : ℕ → ℝ) (k : ℕ) : ℝ := ∏ i ∈ range k, p i

/-- For decreasing continuation, every unmeasured factor is at most the last one. -/
theorem ifr_envelope {p : ℕ → ℝ} (hp : ∀ i, 0 ≤ p i) (hi : Antitone p)
    {d m : ℕ} (hd : 0 < d) (hm : d ≤ m) :
    survival p m ≤ survival p d * p (d - 1) ^ (m - d) := by
  induction m, hm using Nat.le_induction with
  | base => simp
  | succ m hm ih =>
    have hs : 0 ≤ survival p m := prod_nonneg fun i _ => hp i
    rw [Nat.succ_sub hm, pow_succ, ← mul_assoc]
    unfold survival at *
    rw [prod_range_succ]
    exact (mul_le_mul_of_nonneg_left (hi (show d - 1 ≤ m by omega)) hs).trans
      (mul_le_mul_of_nonneg_right ih (hp _))

/-- Clamping indices to the last observation attains the envelope simultaneously. -/
theorem ifr_attained {p : ℕ → ℝ} (hi : Antitone p) {d m : ℕ} (hd : 0 < d) (hm : d ≤ m) :
    let q := fun i => p (min i (d - 1))
    Antitone q ∧ (∀ i < d, q i = p i) ∧
      survival q m = survival p d * p (d - 1) ^ (m - d) := by
  intro q
  have he (i : ℕ) (h : i < d) : q i = p i := by
    unfold q
    rw [min_eq_left (by omega)]
  refine ⟨fun _ _ h => hi (min_le_min_right _ h), he, ?_⟩
  unfold survival
  conv_lhs => rw [← Nat.add_sub_of_le hm, prod_range_add]
  congr 1
  · exact prod_congr rfl fun i h => he i (mem_range.mp h)
  · have e (i : ℕ) : q (d + i) = p (d - 1) := by
      unfold q
      rw [min_eq_right (by omega)]
    simp [e]

/-- Greedy TP4 costs in microseconds, including a dummy zero slot. -/
def greedyTime : Fin 16 → ℕ :=
  ![0, 33853, 38657, 44485, 50678, 54652, 59379, 64089,
    72849, 76018, 81652, 85536, 90843, 95966, 101074, 104359]

/-- At depth seven, one length six and four full runs give a fitted tail 29/30.
Scaled finite geometric sums certify the fitted winner 15 and the IFR winner 7. -/
theorem ifr_separation :
    let fit := fun k : ℕ => 31 * 30 ^ 15 - 30 * 29 ^ k * 30 ^ (15 - k)
    let cap := fun k : ℕ => if k ≤ 6 then (k + 1) * 5 ^ 9 else
      11 * 5 ^ 9 - 4 * 4 ^ (k - 6) * 5 ^ (15 - k)
    ∀ j : Fin 16, 0 < j.val →
      (j ≠ 15 → fit j.val * greedyTime 15 < fit 15 * greedyTime j) ∧
      (j ≠ 7 → cap j.val * greedyTime 7 < cap 7 * greedyTime j) := by
  decide

end Tail


section Feedback

/-- Uniform recovery by truncation holds exactly on the downward feedback edges. -/
theorem feedback_iff (d k : ℕ) :
    (∀ x : ℕ, min (min x d) k = min x k) ↔ k ≤ d := by
  constructor
  · intro h
    specialize h k
    omega
  · intro h x
    omega

/-- A policy limited to one upward step per completed phase needs the whole gap. -/
theorem crawl_lower_bound (arm : ℕ → ℕ) (step : ∀ i, arm (i + 1) ≤ arm i + 1)
    {n target : ℕ} (reached : target ≤ arm n) : target - arm 0 ≤ n := by
  have bound (i : ℕ) : arm i ≤ arm 0 + i := by
    induction i with
    | zero => simp
    | succ i ih => exact (step i).trans (Nat.succ_le_succ ih)
  have := bound n
  omega

/-- Excess service time relative to processing the same progress at the oracle rate. -/
def timeRegret (runs : ℕ) (time progress rate : ℝ) : ℝ :=
  runs * (time - progress / rate)

/-- Exact identification leaves only the probe's opportunity cost over N transactions. -/
theorem start_high_regret {ep eo tp t : ℝ} (he : 0 < eo) (ht : 0 < t)
    (more : eo ≤ ep) (opt : ep * t ≤ eo * tp) (r N : ℕ) :
    let loss := timeRegret r tp ep (eo / t) + timeRegret (N - r) t eo (eo / t)
    0 ≤ loss ∧ loss ≤ r * (tp - t) := by
  have e : eo / (eo / t) = t := by field_simp
  have h₁ : ep / (eo / t) ≤ tp := by
    rw [div_le_iff₀ (div_pos he ht), ← mul_div_assoc, le_div_iff₀ ht, mul_comm tp]
    exact opt
  have h₂ : t ≤ ep / (eo / t) := by
    exact e.ge.trans (div_le_div_of_nonneg_right more (div_pos he ht).le)
  simp only [timeRegret, e, sub_self, mul_zero, add_zero]
  exact ⟨mul_nonneg (by positivity) (sub_nonneg.mpr h₁),
    mul_le_mul_of_nonneg_left (by linarith) (by positivity)⟩

/-- Greedy TP4 price at a valid depth in the finite identification game. -/
def price (k : ℕ) : ℕ := greedyTime ⟨k % 16, Nat.mod_lt _ (by decide)⟩

/-- Whole-transaction cost with terminal clipping for a constant latent prefix l. -/
def fixedCost (budget l k : ℕ) : ℕ :=
  ((budget + min l k) / (1 + min l k)) * price k

/-- Four probes then commit to the best visible depth, min l p in this ledger. -/
def probeCost (l p : ℕ) : ℕ :=
  4 * price p + fixedCost (256 - 4 * (1 + min l p)) l (min l p)

/-- Four trials per depth through the first failure or depth seven, then commit. -/
def crawlCost (l : ℕ) : ℕ :=
  let phases := range (min (l + 1) 7)
  let used := 4 * ∑ i ∈ phases, (1 + min l (i + 1))
  4 * (∑ i ∈ phases, price (i + 1)) + fixedCost (256 - used) l l

/-- Exact minimax over deterministic single-probe depths against lengths 1 to 7.
Depth seven costs at most 120944 extra microseconds. The crawl peaks at 293659. -/
theorem minimax_256 :
    (∀ x : Fin 7, ∀ y : Fin 15, fixedCost 256 (x.val + 1) (x.val + 1) ≤
      fixedCost 256 (x.val + 1) (y.val + 1)) ∧
    (∀ x : Fin 7, ∀ y : Fin 15, let l := x.val + 1
      (1 + min l (y.val + 1)) * price l ≤ (1 + l) * price (y.val + 1)) ∧
    (∀ x : Fin 7, let l := x.val + 1
      probeCost l 7 ≤ fixedCost 256 l l + 120944 ∧
      crawlCost l ≤ fixedCost 256 l l + 293659) ∧
    (∀ y : Fin 15, ∃ x : Fin 7, let l := x.val + 1
      fixedCost 256 l l + 120944 ≤ probeCost l (y.val + 1)) ∧
    probeCost 1 7 = fixedCost 256 1 1 + 120944 ∧
    crawlCost 7 = fixedCost 256 7 7 + 293659 := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> decide

end Feedback

section Optimism

/-- Cap the conditional upper estimate at one and reuse the last exposed hop. -/
def upperHop (est rad : ℕ → ℝ) (d i : ℕ) : ℝ :=
  let j := min i (d - 1)
  min 1 (est j + rad j)

/-- Simultaneous observed-hop coverage propagates to all depths under IFR. -/
theorem ucb_survival {p est rad : ℕ → ℝ} {d : ℕ} (hd : 0 < d)
    (hp : ∀ i, 0 ≤ p i ∧ p i ≤ 1) (hi : Antitone p)
    (cover : ∀ i < d, p i ≤ est i + rad i) (k : ℕ) :
    survival p k ≤ survival (upperHop est rad d) k := by
  induction k with
  | zero => simp [survival]
  | succ k ih =>
    have h : p k ≤ upperHop est rad d k := by
      exact le_min (hp k).2 ((hi (min_le_left k (d - 1))).trans (cover _ (by omega)))
    have hs : 0 ≤ survival p k := prod_nonneg fun i _ => (hp i).1
    unfold survival at *
    rw [prod_range_succ, prod_range_succ]
    exact mul_le_mul ih h (hp k).1 (hs.trans ih)

/-- Expected verified progress from the survival curve S. -/
def yieldAt (S : ℕ → ℝ) (d : ℕ) : ℝ := 1 + ∑ i ∈ range d, S (i + 1)

/-- Maximizing optimistic throughput upper-bounds every feasible true rate. -/
theorem ucb_optimism {S U T : ℕ → ℝ} {a k : ℕ}
    (cover : ∀ i, 1 ≤ i → i ≤ D → S i ≤ U i)
    (best : ∀ j, 1 ≤ j → j ≤ D → yieldAt U j / T j ≤ yieldAt U a / T a)
    (hk : 1 ≤ k) (hd : k ≤ D) (ht : 0 < T k) :
    yieldAt S k / T k ≤ yieldAt U a / T a := by
  apply le_trans _ (best k hk hd)
  apply div_le_div_of_nonneg_right _ ht.le
  exact add_le_add le_rfl (sum_le_sum fun i hi => cover _ (by omega)
    (Nat.le_trans (mem_range.mp hi) hd))

/-- The Dinkelbach stopping certificate is equivalent to global rate dominance. -/
theorem dinkelbach_certificate {e t : ℕ → ℝ} (ht : ∀ i, 0 < t i) (a : ℕ) :
    (∀ k, e k / t k ≤ e a / t a) ↔ ∀ k, e k - e a / t a * t k ≤ 0 := by
  simp only [sub_nonpos, div_le_iff₀ (ht _)]

/-- Optimism alone permits permanent selection of a worse shallow arm.
Only the initial survival is inflated. -/
theorem optimism_counterexample :
    let S := fun i : ℕ => if i ≤ 2 then (4 / 5 : ℝ) ^ i else 0
    let U := fun i : ℕ => if i = 1 then (1 : ℝ) else S i
    (∀ i, S i ≤ U i) ∧
      yieldAt S 1 < yieldAt S 2 / (4 / 3) ∧
      yieldAt U 2 / (4 / 3) < yieldAt U 1 := by
  refine ⟨?_, ?_, ?_⟩
  · intro i
    dsimp
    split_ifs <;> subst_vars <;> norm_num
  · norm_num [yieldAt, sum_range_succ]
  · norm_num [yieldAt, sum_range_succ]

private theorem yield_sum (p : ℕ → ℝ) (k : ℕ) :
    yieldAt (survival p) k = ∑ i ∈ range (k + 1), survival p i := by
  rw [sum_range_succ', add_comm]
  simp [yieldAt, survival]

-- Each longer prefix benefits at least as much proportionally as any shorter one.
private theorem prefix_cross {p u : ℕ → ℝ} {j k : ℕ} (hjk : j ≤ k)
    (hp : ∀ i, 0 ≤ p i) (hu : ∀ i < k, p i ≤ u i) :
    survival u j * survival p k ≤ survival p j * survival u k := by
  induction k, hjk using Nat.le_induction with
  | base => rw [mul_comm]
  | succ k h ih =>
    have h' := ih fun i hi => hu i (by omega)
    have a : 0 ≤ survival p j := prod_nonneg fun i _ => hp i
    have b : 0 ≤ survival u k := prod_nonneg fun i hi =>
      (hp i).trans (hu i (by have := mem_range.mp hi; omega))
    unfold survival at *
    rw [prod_range_succ, prod_range_succ, ← mul_assoc, ← mul_assoc]
    exact mul_le_mul h' (hu k (by omega)) (hp k) (mul_nonneg a b)

private theorem yield_cross {p u : ℕ → ℝ} {a b : ℕ} (hab : a ≤ b)
    (hp : ∀ i, 0 ≤ p i) (hu : ∀ i < b, p i ≤ u i) :
    yieldAt (survival u) a * yieldAt (survival p) b ≤
    yieldAt (survival p) a * yieldAt (survival u) b := by
  induction b, hab using Nat.le_induction with
  | base => rw [mul_comm]
  | succ b h ih =>
    have prev := ih fun i hi => hu i (by omega)
    have extra : yieldAt (survival u) a * survival p (b + 1) ≤
        yieldAt (survival p) a * survival u (b + 1) := by
      rw [yield_sum, yield_sum, sum_mul, sum_mul]
      exact sum_le_sum fun j hj => prefix_cross (by have := mem_range.mp hj; omega) hp hu
    unfold yieldAt at *
    rw [sum_range_succ _ b, sum_range_succ _ b, ← add_assoc 1 _ (survival p _),
      ← add_assoc 1 _ (survival u _), mul_add _ _ (survival p _), mul_add _ _ (survival u _)]
    exact add_le_add prev extra

/-- Under conditional hop coverage, every strictly better deeper arm still beats
the shallow arm on optimistic rates. Hence the first true maximizer is observed
on every optimistic play, possibly as a truncation of a deeper choice. -/
theorem no_permanent_lockout {p u t : ℕ → ℝ} {a b : ℕ} (hab : a ≤ b)
    (hp : ∀ i, 0 ≤ p i) (hu : ∀ i < b, p i ≤ u i) (ha : 0 < t a) (hb : 0 < t b)
    (better : yieldAt (survival p) a / t a < yieldAt (survival p) b / t b) :
    yieldAt (survival u) a / t a < yieldAt (survival u) b / t b := by
  have pa : 0 < yieldAt (survival p) a :=
    add_pos_of_pos_of_nonneg zero_lt_one (sum_nonneg fun _ _ => prod_nonneg fun i _ => hp i)
  have ua : 0 < yieldAt (survival u) a := by
    apply add_pos_of_pos_of_nonneg zero_lt_one
    apply sum_nonneg
    intro i hi
    exact prod_nonneg fun j hj =>
      (hp j).trans (hu j (by have := mem_range.mp hi; have := mem_range.mp hj; omega))
  rw [div_lt_div_iff₀ ha hb] at better ⊢
  apply lt_of_mul_lt_mul_left _ pa.le
  have e := mul_lt_mul_of_pos_left better ua
  have f := mul_le_mul_of_nonneg_right (yield_cross hab hp hu) ha.le
  linarith

end Optimism

section Costs

/-- A bucketed verifier residual plus draft time. -/
def profileTime (c : ℝ) (v : ℕ → ℝ) (bucket : ℕ → ℕ) (d : ℕ) : ℝ :=
  d * c + v (bucket d)

/-- Relative bounds on the draft and verifier components pass through every cliff. -/
theorem profile_error {c c' ε : ℝ} {v v' : ℕ → ℝ} (bucket : ℕ → ℕ) (d : ℕ)
    (hc : (1 - ε) * c ≤ c' ∧ c' ≤ (1 + ε) * c)
    (hv : ∀ b, (1 - ε) * v b ≤ v' b ∧ v' b ≤ (1 + ε) * v b) :
    (1 - ε) * profileTime c v bucket d ≤ profileTime c' v' bucket d ∧
      profileTime c' v' bucket d ≤ (1 + ε) * profileTime c v bucket d := by
  unfold profileTime
  have hd : 0 ≤ (d : ℝ) := by positivity
  constructor
  · linarith [mul_le_mul_of_nonneg_left hc.1 hd, (hv (bucket d)).1]
  · linarith [mul_le_mul_of_nonneg_left hc.2 hd, (hv (bucket d)).2]

/-- Any maximizer under the perturbed prices achieves the sharp factor against
every true comparator, including a true optimum. -/
theorem cost_stability {ι : Type} {e t u : ι → ℝ} {ε : ℝ} (h₀ : 0 ≤ ε) (h₁ : ε < 1)
    (ht : ∀ i, 0 < t i) (he : ∀ i, 0 ≤ e i)
    (hu : ∀ i, (1 - ε) * t i ≤ u i ∧ u i ≤ (1 + ε) * t i)
    {a : ι} (best : ∀ i, e i / u i ≤ e a / u a) (k : ι) :
    (1 - ε) / (1 + ε) * (e k / t k) ≤ e a / t a := by
  have h := sub_pos.mpr h₁
  have g : 0 < 1 + ε := by positivity
  have pos (i : ι) := lt_of_lt_of_le (mul_pos h (ht i)) (hu i).1
  calc
    _ = (1 - ε) * (e k / ((1 + ε) * t k)) := by field_simp [ht k]
    _ ≤ (1 - ε) * (e k / u k) :=
      mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left (he k) (pos k) (hu k).2) h.le
    _ ≤ (1 - ε) * (e a / u a) := mul_le_mul_of_nonneg_left (best k) h.le
    _ ≤ (1 - ε) * (e a / ((1 - ε) * t a)) :=
      mul_le_mul_of_nonneg_left
        (div_le_div_of_nonneg_left (he a) (mul_pos h (ht a)) (hu a).1) h.le
    _ = e a / t a := by field_simp

/-- With unit yields, true times 1 + ε and 1 − ε can be estimated as the same
time. Breaking the resulting tie toward the slower arm attains equality. -/
theorem cost_tight {ε : ℝ} (h₀ : 0 ≤ ε) (h₁ : ε < 1) :
    1 / ((1 - ε) * (1 + ε)) = 1 / ((1 + ε) * (1 - ε)) ∧
    1 / (1 + ε) = (1 - ε) / (1 + ε) * (1 / (1 - ε)) ∧
    1 / (1 + ε) ≤ 1 / (1 - ε) := by
  have hm := sub_pos.mpr h₁
  refine ⟨by rw [mul_comm], by field_simp, ?_⟩
  exact one_div_le_one_div_of_le hm (by linarith)

/-- The exact 1.3 percent endpoint implies strictly less than 2.57 percent loss. -/
theorem cost_013 : (1 : ℝ) - (1 - 13 / 1000) / (1 + 13 / 1000) < 257 / 10000 := by
  norm_num

/-- EMA tracking after a fixed change with bounded additive update errors,
including round-to-nearest quantization. -/
theorem ema_tracking {x : ℕ → ℝ} {target ρ δ : ℝ} (hr : 0 ≤ ρ) (hr' : ρ < 1)
    (step : ∀ n, |x (n + 1) - (ρ * x n + (1 - ρ) * target)| ≤ δ) (n : ℕ) :
    |x n - target| ≤ ρ ^ n * |x 0 - target| + δ * (1 - ρ ^ n) / (1 - ρ) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h := sub_pos.mpr hr'
    calc
      _ = |(x (n + 1) - (ρ * x n + (1 - ρ) * target)) + ρ * (x n - target)| := by
        congr 1
        ring
      _ ≤ |x (n + 1) - (ρ * x n + (1 - ρ) * target)| + |ρ * (x n - target)| :=
        abs_add_le _ _
      _ ≤ δ + ρ * (ρ ^ n * |x 0 - target| + δ * (1 - ρ ^ n) / (1 - ρ)) := by
        rw [abs_mul, abs_of_nonneg hr]
        exact add_le_add (step n) (mul_le_mul_of_nonneg_left ih hr)
      _ = _ := by rw [pow_succ]; field_simp; ring

end Costs

end

end MLResearch.MTPKaplanMeierAndFeedbackGraphBandit
