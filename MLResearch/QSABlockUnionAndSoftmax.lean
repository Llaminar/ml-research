/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Data.Finset.Sort
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Order-preserving KV union and value-centered softmax bounds
-/

namespace MLResearch.QSABlockUnionAndSoftmax

open Finset

/-- Chronological subsequence of one sorted union consumed by a row. -/
def rowVisits (bank row : Finset ℕ) : List ℕ := bank.sort.filter fun b => b ∈ row

/-- Filtering the sorted union reproduces exactly the row's sorted sequence. -/
theorem union_order (bank row : Finset ℕ) (h : row ⊆ bank) : rowVisits bank row = row.sort := by
  let l := rowVisits bank row
  have hn : l.Nodup := (bank.sort_nodup _).filter _
  have hs : l.Pairwise (· ≤ ·) := (bank.pairwise_sort (· ≤ ·)).filter _
  have he : l.toFinset = row := by
    ext x
    simp [l, rowVisits, and_iff_right_of_imp (fun hx => h hx)]
  have hrow := (List.toFinset_sort (l := l) (· ≤ ·) hn).2 hs
  rw [he] at hrow
  exact hrow.symm

/-- Any deterministic state transition on the original chronological stream is preserved. -/
theorem union_fold {α : Type*} (step : α → ℕ → α) (init : α) (bank row : Finset ℕ)
    (h : row ⊆ bank) :
    (rowVisits bank row).foldl step init = row.sort.foldl step init := by rw [union_order _ _ h]

/-- Incremental change in distinct bank loads is the number of newly encountered IDs. -/
theorem new_block_loads (seen row : Finset ℕ) :
    (seen ∪ row).card = seen.card + (row \ seen).card := by
  simpa [union_comm, Nat.add_comm] using (card_sdiff_add_card row seen).symm

/-- All adjacent transitions introduce at most d fresh blocks relative to their predecessor. -/
def boundedChanges (d : ℕ) (prev : Finset ℕ) : List (Finset ℕ) → Prop
  | [] => True
  | r :: rs => (r \ prev).card ≤ d ∧ boundedChanges d r rs

/-- Summing adjacent differences bounds the union even when blocks return after an absence. -/
theorem union_traffic (seen prev : Finset ℕ) (rs : List (Finset ℕ)) (d : ℕ)
    (hp : prev ⊆ seen) (hc : boundedChanges d prev rs) :
    (rs.foldl (· ∪ ·) seen).card ≤ seen.card + rs.length*d := by
  induction rs generalizing seen prev with
  | nil => simp
  | cons r rs ih =>
    obtain ⟨hr, ht⟩ := hc
    have hg := ih (seen ∪ r) r (subset_union_right (s₁ := seen)) ht
    have hm : (r \ seen).card ≤ (r \ prev).card :=
      card_le_card (sdiff_subset_sdiff (Subset.refl _) hp)
    simp only [List.foldl_cons, List.length_cons, Nat.add_mul, one_mul]
    rw [new_block_loads] at hg
    omega

/-- Cardinalities for a four-row or sixteen-row target with bounded per-transition churn. -/
theorem overlap_examples :
    4*512 = 2048 ∧ 512+3*175 = 1037 ∧ 16*512 = 8192 ∧ 512+15*81 = 1727 := by decide

/-- Weight at a new anchor obtained by rescaling a weight at an older finite anchor. -/
theorem rescale_weight (x m t : ℝ) :
    Real.exp (m-t)*Real.exp (x-m) = Real.exp (x-t) := by
  rw [← Real.exp_add]
  congr 1
  ring

/-- At a shared maximum all maximum-attaining factors can use one exactly. -/
theorem rescale_unit_sum (parts : Finset ℕ) (m v : ℕ → ℝ) (t : ℝ) :
    (∑ i ∈ parts, (if m i = t then 1 else Real.exp (m i-t))*v i) =
      ∑ i ∈ parts, Real.exp (m i-t)*v i := by
  apply sum_congr rfl
  intro i _
  split <;> simp_all

/-- Skipping unit exponentials evaluates only nonmaximal factors. -/
theorem rescale_exp_count (parts : Finset ℕ) (m : ℕ → ℝ) (t : ℝ)
    (attained : ∃ i ∈ parts, m i = t) :
    (parts.filter fun i => m i ≠ t).card < parts.card := by
  classical
  obtain ⟨i, hi, hm⟩ := attained
  apply card_lt_card
  apply Finset.ssubset_iff_subset_ne.mpr
  refine ⟨filter_subset .., fun he => ?_⟩
  have h : i ∈ parts.filter fun j => m j ≠ t := by rwa [he]
  exact (mem_filter.mp h).2 hm

/-- A logit upper bounds omitted mass at a common real anchor. -/
theorem tile_mass (S : Finset ℕ) (logit : ℕ → ℝ) (b m : ℝ)
    (hb : ∀ i ∈ S, logit i ≤ b) :
    ∑ i ∈ S, Real.exp (logit i-m) ≤ S.card*Real.exp (b-m) := by
  calc
    _ ≤ ∑ _i ∈ S, Real.exp (b-m) := sum_le_sum fun i hi => Real.exp_le_exp.mpr (by linarith [hb i hi])
    _ = _ := by simp

/-- The coordinate error of an omitted collection uses its values relative to the retained mean. -/
theorem centered_omission (S : Finset ℕ) (w v : ℕ → ℝ) (z y H D : ℝ)
    (hz : 0 < z) (hw : ∀ i ∈ S, 0 ≤ w i) (hd : 0 ≤ D)
    (hv : ∀ i ∈ S, |v i-y| ≤ D) (hm : ∑ i ∈ S, w i ≤ H) :
    |(z*y + ∑ i ∈ S, w i*v i)/(z + ∑ i ∈ S, w i) - y| ≤ H/(z+H)*D := by
  let t := ∑ i ∈ S, w i
  have ht : 0 ≤ t := sum_nonneg hw
  have hH : t ≤ H := hm
  have hz' : 0 < z+t := by linarith
  have hzH : 0 < z+H := by linarith
  have hnum : |∑ i ∈ S, w i*(v i-y)| ≤ t*D := by
    calc
      _ ≤ ∑ i ∈ S, |w i*(v i-y)| := abs_sum_le_sum_abs ..
      _ ≤ ∑ i ∈ S, w i*D := by
        apply sum_le_sum
        intro i hi
        rw [abs_mul, abs_of_nonneg (hw i hi)]
        exact mul_le_mul_of_nonneg_left (hv i hi) (hw i hi)
      _ = _ := (sum_mul ..).symm
  change |(z*y + ∑ i ∈ S, w i*v i)/(z+t) - y| ≤ _
  rw [show (z*y + ∑ i ∈ S, w i*v i)/(z+t) - y = (∑ i ∈ S, w i*(v i-y))/(z+t) by
    simp_rw [mul_sub]
    rw [sum_sub_distrib, ← sum_mul]
    change _ = (_ - t*y)/(z+t)
    field_simp
    ring]
  rw [abs_div, abs_of_pos hz']
  calc
    _ ≤ t*D/(z+t) := div_le_div_of_nonneg_right hnum hz'.le
    _ = t/(z+t)*D := by ring
    _ ≤ _ := by
      apply mul_le_mul_of_nonneg_right _ hd
      apply (div_le_div_iff₀ hz' hzH).2
      nlinarith [mul_le_mul_of_nonneg_left hH hz.le]

/-- A certificate against real softmax composes with retained-program and reference errors. -/
theorem omission_budget (emitted reference realRetained realFull : ℝ) (a b c ε : ℝ)
    (ha : |emitted-realRetained| ≤ a) (hb : |realRetained-realFull| ≤ b)
    (hc : |realFull-reference| ≤ c) (h : a+b+c ≤ ε) : |emitted-reference| ≤ ε := by
  calc
    _ = |((emitted-realRetained)+(realRetained-realFull))+(realFull-reference)| := by ring_nf
    _ ≤ _ := (abs_add_le ..).trans (by linarith [abs_add_le (emitted-realRetained) (realRetained-realFull)])

/-- Omitted tokens save one value payload each when exclusion precedes its load. -/
theorem omission_work (n skipped bytes : ℕ) (ho : skipped ≤ n) (hp : 0 < skipped) (hb : 0 < bytes) :
    (n-skipped)*bytes < n*bytes ∧ n*bytes - (n-skipped)*bytes = skipped*bytes := by
  refine ⟨Nat.mul_lt_mul_of_pos_right (by omega) hb, ?_⟩
  rw [Nat.sub_mul]
  have hm := Nat.mul_le_mul_right bytes ho
  omega

/-- A block may contain a different number of logits and use its own local anchor. -/
theorem rescale_partition (parts : Finset ℕ) (members : ℕ → Finset ℕ)
    (x v : ℕ → ℕ → ℝ) (m : ℕ → ℝ) (t : ℝ) :
    (∑ j ∈ parts, Real.exp (m j-t)*
      (∑ i ∈ members j, Real.exp (x j i-m j)*v j i)) =
    ∑ j ∈ parts, ∑ i ∈ members j, Real.exp (x j i-t)*v j i := by
  apply sum_congr rfl
  intro j _
  rw [mul_sum]
  apply sum_congr rfl
  intro i _
  rw [← mul_assoc, rescale_weight]

/-- Centering is at least as tight as the range diameter when the retained mean lies in that range. -/
theorem centered_dominance (lo hi y : ℝ) (hy : lo ≤ y) (hh : y ≤ hi) :
    max |lo-y| |hi-y| ≤ hi-lo ∧
    (lo < y → y < hi → max |lo-y| |hi-y| < hi-lo) := by
  rw [abs_of_nonpos (sub_nonpos.mpr hy), abs_of_nonneg (sub_nonneg.mpr hh)]
  exact ⟨max_le (by linarith) (by linarith), fun hl hr =>
    max_lt (by linarith) (by linarith)⟩

/-- If the full-output enclosure lies in one rounding cell, skipping preserves the emitted word. -/
theorem same_rounding_cell {α : Type*} (encode : ℝ → α) (word : α) (lo hi y err full : ℝ)
    (h : |full-y| ≤ err) (hl : lo ≤ y-err) (hh : y+err ≤ hi)
    (cell : ∀ z ∈ Set.Icc lo hi, encode z = word) : encode full = word := by
  have hb := abs_le.mp h
  exact cell full ⟨by linarith [hb.1], by linarith [hb.2]⟩


/-- A resident union never uses more block loads than a sequence of independent traversals. -/
theorem union_le_independent (seen : Finset ℕ) (rs : List (Finset ℕ)) :
    (rs.foldl (· ∪ ·) seen).card ≤ seen.card + (rs.map Finset.card).sum := by
  induction rs generalizing seen with
  | nil => simp
  | cons r rs ih =>
    have h := ih (seen ∪ r)
    rw [new_block_loads] at h
    have hd := card_le_card (sdiff_subset (s := r) (t := seen))
    simp only [List.foldl_cons, List.map_cons, List.sum_cons]
    omega

/-- Certifying a positive retained mass floor and an interval for its value mean allows early admission. -/
theorem early_omission (z floor H d D : ℝ) (hf : 0 < floor) (hz : floor ≤ z)
    (hH : 0 ≤ H) (hd : 0 ≤ d) (hD : d ≤ D) :
    H/(z+H)*d ≤ H/(floor+H)*D := by
  have hz' : 0 < z+H := by linarith
  have hf' : 0 < floor+H := by linarith
  apply mul_le_mul _ hD hd (div_nonneg hH hf'.le)
  apply (div_le_div_iff₀ hz' hf').2
  nlinarith [mul_le_mul_of_nonneg_left hz hH]

/-- With logit and value pairs (0, 0) and (-41, 1), the FA2 cutoff drops the
second tile. The retained tile gives zero, so the cutoff incurs positive absolute error. -/
theorem fa2_cutoff_counterexample :
    let full := Real.exp (-41) / (Real.exp 0 + Real.exp (-41))
    let kept := Real.exp 0 * 0 / Real.exp 0
    (-41 : ℝ) < 0 - 40 ∧ 0 < full ∧
      (if (-41 : ℝ) < 0 - 40 then kept else full) = 0 ∧ 0 < |full - 0| := by
  dsimp only
  have hgap : (-41 : ℝ) < 0 - 40 := by norm_num
  have hfull : 0 < Real.exp (-41) / (Real.exp 0 + Real.exp (-41)) :=
    div_pos (Real.exp_pos _) (add_pos (Real.exp_pos _) (Real.exp_pos _))
  exact ⟨hgap, hfull, by simp only [ite_eq_left hgap, mul_zero, zero_div],
    by rwa [sub_zero, abs_of_pos hfull]⟩

/-- A logit gap calibrated to the tile size, retained mass, and value deviation
bounds the centered omission error by the prescribed tolerance. -/
theorem omission_threshold_sufficient (S : Finset ℕ) (z D ε m b : ℝ)
    (hS : 0 < S.card) (hz : 0 < z) (hD : 0 < D) (hε : 0 < ε)
    (hgap : b - m ≤ Real.log (ε * z / ((S.card : ℝ) * D))) :
    ((S.card : ℝ) * Real.exp (b - m)) / (z + (S.card : ℝ) * Real.exp (b - m)) * D ≤ ε := by
  have hcard : 0 < (S.card : ℝ) := by exact_mod_cast hS
  have hscale := mul_pos hcard hD
  have hexp := Real.exp_le_exp.mpr hgap
  rw [Real.exp_log (div_pos (mul_pos hε hz) hscale)] at hexp
  have hbudget : ((S.card : ℝ) * Real.exp (b - m)) * D ≤ ε * z := by
    calc
      _ = Real.exp (b - m) * ((S.card : ℝ) * D) := by ring
      _ ≤ ε * z := (le_div_iff₀ hscale).mp hexp
  rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
  exact hbudget.trans (mul_le_mul_of_nonneg_left (le_add_of_nonneg_right (by positivity)) hε.le)

end MLResearch.QSABlockUnionAndSoftmax
