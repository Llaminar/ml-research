/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GQAAnisotropicCoveringAndSketch

/-!
# Compact GQA nodes, coherent sibling traversal, and roofline costs

The compact-node certificate uses residuals about the true key mean. Rounding the key
centroid expands both mass endpoints, and rounding the value centroid adds a term
proportional to the mass. Block error budgets pool over a frontier with positive mass.

Sibling heads share visited records and retain individual acceptance masks. The traversal
cost model charges separately for a record access, an issued head-slot, and queue overhead.
The roofline and replay laws use the specified work and rate parameters.
-/

namespace MLResearch.GQAWarpCoherentCompactNodesAndRoofline

open Finset GQACertifiedSecantMultipole GQAAnisotropicCoveringAndSketch

variable {ι κ : Type*}

/-- Moving the center of a radius bound adds at most the distance between centers. -/
theorem radius_shift {x a b r d : ℝ} (hx : |x - a| ≤ r) (ha : |a - b| ≤ d) :
    |x - b| ≤ r + d :=
  (abs_sub_le x a b).trans (add_le_add hx ha)

/-- Projected centroid rounding and the discarded dot product both enter the logit error. -/
theorem projected_anchor {projected decoded discarded qNorm delta remNorm centerBound : ℝ}
    (hp : |projected - decoded| ≤ qNorm * delta)
    (hr : |discarded| ≤ remNorm * centerBound) :
    |projected + discarded - decoded| ≤ qNorm * delta + remNorm * centerBound := by
  rw [show projected + discarded - decoded = (projected - decoded) + discarded by ring]
  exact (abs_add_le ..).trans (add_le_add hp hr)

/-- A uniform shift of zero-sum residuals contributes one copy of the shift per key. -/
theorem sum_shift (s : Finset ι) (x : ι → ℝ) (t : ℝ) (hx : ∑ j ∈ s, x j = 0) :
    ∑ j ∈ s, (x j + t) = (s.card : ℝ) * t := by
  simp [sum_add_distrib, hx]

/-- The secant mass interval at a decoded anchor includes the error in the true mean logit. -/
theorem shifted_mass (s : Finset ι) (x : ι → ℝ) {z decoded η ρ : ℝ}
    (hz : |z - decoded| ≤ η) (hr : 0 ≤ ρ) (hx : ∑ j ∈ s, x j = 0)
    (hb : ∀ j ∈ s, |x j| ≤ ρ) :
    (s.card : ℝ) * Real.exp (decoded - η) ≤ ∑ j ∈ s, Real.exp (z + x j) ∧
      ∑ j ∈ s, Real.exp (z + x j) ≤ (s.card : ℝ) * Real.exp (decoded + η) * coshR ρ := by
  simp only [Real.exp_add z]
  obtain ⟨hl, hu⟩ := monopole_mass_sandwich s x (Real.exp_pos z) hr hx hb
  exact uncertain_center_mass hz (Nat.cast_nonneg _) (by unfold coshR; positivity) hl hu

/-- A decoded value centroid adds at most its coordinate error times the upper mass. -/
theorem value_shift {A c h Z U R d : ℝ} (hr : |A - c * Z| ≤ R) (hd : |c - h| ≤ d)
    (hz : 0 ≤ Z) (hu : Z ≤ U) : |A - h * Z| ≤ R + U * d := by
  apply radius_shift hr
  rw [← sub_mul, abs_mul, abs_of_nonneg hz, mul_comm U]
  exact mul_le_mul hd hu hz ((abs_nonneg _).trans hd)

/-- The midpoint of a mass interval has error at most half the interval width. -/
theorem midpoint {L Z U : ℝ} (hl : L ≤ Z) (hu : Z ≤ U) :
    |Z - (L + U) / 2| ≤ (U - L) / 2 :=
  abs_le.mpr ⟨by linarith, by linarith⟩

/-- Block residuals charged to lower masses certify the pooled, normalized residual. -/
theorem local_pool (s : Finset ι) (err L : ι → ℝ) {ε Z : ℝ}
    (hε : 0 ≤ ε) (hl : 0 < ∑ j ∈ s, L j) (hz : ∑ j ∈ s, L j ≤ Z)
    (he : ∀ j ∈ s, |err j| ≤ ε * L j) : |∑ j ∈ s, err j| / Z ≤ ε := by
  apply (div_le_iff₀ (hl.trans_le hz)).mpr
  calc
    |∑ j ∈ s, err j| ≤ ∑ j ∈ s, |err j| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ j ∈ s, ε * L j := sum_le_sum he
    _ = ε * ∑ j ∈ s, L j := (mul_sum ..).symm
    _ ≤ ε * Z := mul_le_mul_of_nonneg_left hz hε

/-- Decoding a ceiling code at a positive scale bounds the original scalar from above. -/
theorem outward_scale (x : ℝ) {a : ℝ} (ha : 0 < a) : x ≤ a * (⌈x / a⌉ : ℝ) := by
  rw [mul_comm]
  exact (div_le_iff₀ ha).mp (Int.le_ceil _)

/-- Packed byte counts for FP32 at ranks 8 and 16, packed half, and both INT8 centers. -/
theorem record_bytes :
    4 * (256 + 2 * 256 + 2 * 8 + 5) = 3156 ∧
    4 * (256 + 2 * 256 + 2 * 16 + 5) = 3220 ∧
    2 * (256 + 2 * 256 + 2 * 16) + 8 + 8 + 4 = 1620 ∧
    48 + 256 + 2 * 256 + 16 = 832 ∧
    48 + 16 + 2 * 256 + 16 = 592 := by decide

/-- Full and projected INT8 record capacities in 64 KiB and 48 KiB of shared memory. -/
theorem capacities :
    65536 / 832 = 78 ∧ 49152 / 832 = 59 ∧
    65536 / 592 = 110 ∧ 49152 / 592 = 83 := by decide

/-- Two full binary trees over 64-token leaves at 262,144 tokens need 16,382 records. -/
theorem tree_count : 2 * (2 * (262144 / 64) - 1) = 16382 := by decide

/-- A 96 MiB cache has room for one full-center layer and is smaller than twelve projected layers. -/
theorem cache_fit :
    16382 * 832 ≤ 96 * 1024 ^ 2 ∧ 96 * 1024 ^ 2 < 12 * 16382 * 592 := by decide

/-- Passing and failing sibling masks together cover all incoming heads. -/
theorem mask_partition [DecidableEq ι] (s : Finset ι) (pass : ι → Prop) [DecidablePred pass] :
    s.filter pass ∪ s.filter (fun h => ¬ pass h) = s := by
  ext h
  by_cases hp : pass h <;> simp [hp]

/-- Each incoming head can occur in at most one of the two outgoing masks. -/
theorem mask_disjoint (s : Finset ι) (pass : ι → Prop) [DecidablePred pass] :
    Disjoint (s.filter pass) (s.filter fun h => ¬ pass h) := by
  exact disjoint_left.mpr fun _ hp hf => (mem_filter.mp hf).2 (mem_filter.mp hp).2

/-- Sharing records across heads visits at most the sum of their individual node counts. -/
theorem union_upper [DecidableEq ι] (heads : Finset κ) (F : κ → Finset ι) :
    (heads.biUnion F).card ≤ ∑ h ∈ heads, (F h).card := card_biUnion_le

/-- The shared visit count covers the entire visited set of each participating head. -/
theorem union_lower [DecidableEq ι] (heads : Finset κ) (F : κ → Finset ι) {h : κ}
    (hh : h ∈ heads) : (F h).card ≤ (heads.biUnion F).card :=
  card_le_card (subset_biUnion_of_mem F hh)

/-- Twelve disjoint sets of visited nodes of equal size require twelve times that many loads. -/
theorem disjoint_twelve [DecidableEq ι] (F : Fin 12 → Finset ι) {v : ℕ}
    (hd : Pairwise fun h k => Disjoint (F h) (F k)) (hv : ∀ h, (F h).card = v) :
    (univ.biUnion F).card = 12 * v := by
  rw [card_biUnion (fun _ _ _ _ hne => hd hne)]
  simp [hv]

/-- The zero-based Eytzinger parent formula recovers the parent of either child. -/
theorem eytzinger (i : ℕ) : (2 * i + 1 - 1) / 2 = i ∧ (2 * i + 2 - 1) / 2 = i := by
  omega

/-- Group traversal wins exactly when saved record time exceeds extra issue and queue time. -/
theorem traversal_crossover (a d e U V K q : ℝ) :
    a * U + e * K + q < a * d * V + e * V ↔
      e * (K - V) + q < a * (d * V - U) := by
  constructor <;> intro h <;> linarith

/-- Splitting twelve fixed-width slots trades duplicate record loads for saved head-slots. -/
theorem split_crossover (groups : Finset κ) (width visits : κ → ℝ)
    (a e U qSplit qGroup : ℝ) :
    a * (∑ g ∈ groups, visits g) + e * (∑ g ∈ groups, width g * visits g) + qSplit <
        a * U + e * (12 * U) + qGroup ↔
      a * ((∑ g ∈ groups, visits g) - U) + (qSplit - qGroup) <
        e * (12 * U - ∑ g ∈ groups, width g * visits g) := by
  constructor <;> intro h <;> linarith

/-- Summing the last visible prefix of each complete query tile gives a scaled triangular number. -/
theorem tile_sum (B m : ℕ) :
    (∑ j ∈ range m, B * (j + 1)) = B * m * (m + 1) / 2 := by
  have twice : (∑ j ∈ range m, B * (j + 1)) * 2 = B * m * (m + 1) := by
    induction m with
    | zero => simp
    | succ m ih => rw [sum_range_succ, add_mul, ih]; ring
  rw [← twice, Nat.mul_div_cancel _ Nat.zero_lt_two]

/-- At positive rates the compute time dominates exactly at or above the roofline ridge. -/
theorem ridge {bytes bandwidth work rate : ℝ} (hb : 0 < bandwidth) (hr : 0 < rate) :
    bytes / bandwidth ≤ work / rate ↔ bytes * rate ≤ work * bandwidth :=
  div_le_div_iff₀ hb hr

/-- Multiplying the visibility-weighted replay fraction by dense pair count recovers replay work. -/
theorem weighted_work (rows heads : ℕ) (replay : Fin rows → Fin heads → ℝ)
    {pairs : ℝ} (hp : pairs ≠ 0) :
    ((∑ i, ∑ h, replay i h * ((i.val : ℝ) + 1)) / pairs) * pairs =
      ∑ i, ∑ h, replay i h * ((i.val : ℝ) + 1) := div_mul_cancel₀ _ hp

/-- Additive near work and a replay cost floor bound the total speedup by their reciprocal fraction. -/
theorem amdahl {dense near replay total f : ℝ} (hd : 0 < dense)
    (hp : 0 < near / dense + f) (hr : f * dense ≤ replay) (ht : near + replay ≤ total) :
    dense / total ≤ 1 / (near / dense + f) := by
  have hw : (near / dense + f) * dense ≤ total := by
    rw [add_mul, div_mul_cancel₀ _ hd.ne']
    linarith
  apply (div_le_div_iff₀ ((mul_pos hp hd).trans_le hw) hp).mpr
  simpa [mul_comm] using hw

/-- A strict speedup target leaves the reciprocal target minus near work for replay. -/
theorem fallback_target {a f S : ℝ} (hp : 0 < a + f) (hs : 0 < S) :
    S < 1 / (a + f) ↔ f < 1 / S - a := by
  rw [lt_sub_iff_add_lt, lt_div_iff₀ hp, lt_div_iff₀ hs]
  constructor <;> intro h <;> linarith

/-- The last m causal rows cost the triangular difference between the full and retained prefixes. -/
theorem last_rows (N m : ℕ) (hm : m ≤ N) :
    N * (N + 1) / 2 - (N - m) * (N - m + 1) / 2 = m * (2 * N - m + 1) / 2 := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hm
  rw [show m + k - m = k by omega, show 2 * (m + k) - m = m + 2 * k by omega]
  have expand : (m + k) * (m + k + 1) = k * (k + 1) + m * (m + 2 * k + 1) := by ring
  obtain ⟨t, ht⟩ := Nat.two_dvd_mul_add_one k
  rw [expand, ht]
  omega

/-- Strict savings repay the build above the real break-even point, first at its floor plus one. -/
theorem decode_threshold {build dense warm : ℝ} (hs : warm < dense) (steps : ℝ) :
    (build + steps * warm < steps * dense ↔ build / (dense - warm) < steps) ∧
    (∀ n : ℤ, build + n * warm < n * dense ↔ ⌊build / (dense - warm)⌋ + 1 ≤ n) := by
  have threshold (t : ℝ) : build + t * warm < t * dense ↔ build / (dense - warm) < t := by
    rw [div_lt_iff₀ (sub_pos.mpr hs), mul_sub]
    constructor <;> intro h <;> linarith
  refine ⟨threshold steps, fun n => ?_⟩
  rw [threshold, ← Int.floor_lt, Int.add_one_le_iff]

/-- Adding common layer cost brings a favorable core speedup closer to one. -/
theorem whole_layer {common dense near : ℝ} (hc : 0 ≤ common) (hn : 0 < near)
    (hd : near ≤ dense) : (common + dense) / (common + near) ≤ dense / near := by
  apply (div_le_div_iff₀ (add_pos_of_nonneg_of_pos hc hn) hn).mpr
  linarith [mul_le_mul_of_nonneg_left hd hc]

end MLResearch.GQAWarpCoherentCompactNodesAndRoofline
