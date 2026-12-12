/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Algebra.Order.Archimedean.Real.Basic

/-!
# Two-regime expert service and shared transfer resources

One transaction can reuse a weight image across all rows of one expert.
We compare a per-activation price with that model, exchange owners exactly,
and characterize the least time consistent with simultaneous resource bounds.
Dependent transactions still have separate critical paths.
-/

namespace MLResearch.OverlayTwoRegimeConcaveCostAndContention

noncomputable section

open Finset

variable {E P : ℕ} (o : Fin E → Fin P) (n : Fin E → ℕ) (p : Fin P)

/-- Expert IDs assigned to a physical participant. -/
def owned := univ.filter fun e => o e = p

/-- Distinct owned weight images read by this transaction. -/
def active := (owned o p).filter fun e => 0 < n e

/-- Routed slots on the participant, counting repeated rows. -/
def rows := ∑ e ∈ owned o p, n e

/-- The current transaction score before the participant maximum. -/
def linear (c : ℝ) := c * rows o n p

/-- One load per active image plus incremental row service, at this owner's prices. -/
def cost (W α : ℝ) := W * (active o n p).card + α * rows o n p

/-- The activation bit stored with a prepared count. -/
def bit (r : ℕ) : ℕ := if 0 < r then 1 else 0

/-- One expert's contribution when assigned to the endpoint quoting these prices. -/
def charge (W α : ℝ) (r : ℕ) := W * bit r + α * r

/-- The first marginal price is W + α and every subsequent one is α. -/
theorem marginal (W α : ℝ) (r : ℕ) :
    charge W α (r + 1) - charge W α r = if r = 0 then W + α else α := by
  cases r <;> simp [charge, bit]
  ring

/-- Discrete concavity is equivalent to a nonnegative weight floor. -/
theorem concave_iff (W α : ℝ) :
    Antitone (fun r : ℕ => charge W α (r + 1) - charge W α r) ↔ 0 ≤ W := by
  simp only [marginal]
  constructor
  · intro h
    simpa using h (show 0 ≤ (1 : ℕ) from Nat.zero_le _)
  · intro h i j hij
    dsimp only
    split_ifs <;> first | omega | linarith

/-- Summing the prepared bits recovers the exact support cardinality. -/
theorem active_count : (active o n p).card = ∑ e ∈ owned o p, bit (n e) := by
  simp [active, bit, sum_boole]

/-- Zero-count IDs can be omitted from the row sum. -/
theorem active_rows : ∑ e ∈ active o n p, n e = rows o n p := by
  apply sum_subset (filter_subset _ _)
  intro e he hn
  exact Nat.eq_zero_of_not_pos fun h => hn (mem_filter.mpr ⟨he, h⟩)

/-- The two counters price exactly the same work as a scan of nonempty groups. -/
theorem cost_eq_sum (W α : ℝ) :
    cost o n p W α = ∑ e ∈ active o n p, (W + α * n e) := by
  rw [cost, ← active_rows, Nat.cast_sum, sum_add_distrib, ← mul_sum, sum_const, nsmul_eq_mul,
    mul_comm W]

/-- Repeated activations after the first, in units of one saved load. -/
def reuse := ∑ e ∈ active o n p, (n e - 1)

/-- Each row is either a first touch or a reuse. -/
theorem rows_partition : rows o n p = (active o n p).card + reuse o n p := by
  have hc : (active o n p).card = ∑ _e ∈ active o n p, 1 := by simp
  rw [← active_rows, reuse, hc, ← sum_add_distrib]
  refine sum_congr rfl fun e he => ?_
  have := (mem_filter.mp he).2
  omega

/-- The exact error made by calibrating a linear price on singletons. -/
theorem reuse_savings (W α : ℝ) :
    linear o n p (W + α) - cost o n p W α = W * reuse o n p := by
  rw [linear, cost, rows_partition, Nat.cast_add]
  ring

/-- Exact decode equivalence if each selected ID occurs at most once. -/
theorem m1_exact_collapse (W α : ℝ) (h : ∀ e, n e ≤ 1) :
    cost o n p W α = linear o n p (W + α) := by
  have hz : reuse o n p = 0 := sum_eq_zero fun e _ => Nat.sub_eq_zero_of_le (h e)
  symm
  simpa [hz, sub_eq_zero] using reuse_savings o n p W α

/-- A repeated owned expert makes the singleton-calibrated overcharge strictly positive. -/
theorem batched_strict_overcharge {W : ℝ} (α : ℝ) (hW : 0 < W)
    (h : ∃ e, o e = p ∧ 2 ≤ n e) :
    linear o n p (W + α) - cost o n p W α = W * reuse o n p ∧
      0 < W * reuse o n p := by
  obtain ⟨e, he, hr⟩ := h
  refine ⟨reuse_savings .., mul_pos hW (Nat.cast_pos.mpr ?_)⟩
  exact sum_pos' (fun _ _ => Nat.zero_le _)
    ⟨e, by simp [active, owned, he, show 0 < n e by omega], by omega⟩

variable (m : Fin E → ℕ)

/-- Fusion saves one image for each owned expert in both supports. -/
theorem fusion_savings (W α : ℝ) :
    cost o n p W α + cost o m p W α - cost o (n + m) p W α =
      W * (active o n p ∩ active o m p).card := by
  have hs : active o (n + m) p = active o n p ∪ active o m p := by
    ext e
    simp only [active, mem_filter, mem_union, Pi.add_apply]
    rw [← and_or_left]
    exact and_congr_right fun _ => by omega
  have hc := congrArg (Nat.cast : ℕ → ℝ) (card_union_add_card_inter (active o n p) (active o m p))
  simp only [Nat.cast_add] at hc
  simp only [cost, hs, rows, Pi.add_apply, sum_add_distrib, Nat.cast_add]
  linear_combination -W * hc

/-- Batching under a fixed placement cannot raise the sum of participant times. -/
theorem two_regime_subadditive {W : ℝ} (α : ℝ) (hW : 0 ≤ W) :
    cost o (n + m) p W α ≤ cost o n p W α + cost o m p W α := by
  rw [← sub_nonneg, fusion_savings]
  positivity

/-- With positive load cost the gain is strict exactly on overlapping supports. -/
theorem fusion_strict_iff {W : ℝ} (α : ℝ) (hW : 0 < W) :
    cost o (n + m) p W α < cost o n p W α + cost o m p W α ↔
      ∃ e, o e = p ∧ 0 < n e ∧ 0 < m e := by
  rw [← sub_pos, fusion_savings, mul_pos_iff_of_pos_left hW, Nat.cast_pos, card_pos]
  simp [Finset.Nonempty, active, owned, and_assoc, and_left_comm]

variable (q : Fin P) {W α : ℝ}

/-- Inversion requires more rows whose extra cost is smaller than the saved loads. -/
theorem linear_vs_concave_inversion (hW : 0 < W) (hα : 0 ≤ α) :
    (linear o n q (W + α) < linear o n p (W + α) ∧ cost o n p W α < cost o n q W α) ↔
      rows o n q < rows o n p ∧
        α * ((rows o n p : ℝ) - rows o n q) <
          W * (((active o n q).card : ℝ) - (active o n p).card) := by
  rw [linear, linear, mul_lt_mul_iff_right₀ (by positivity : 0 < W + α), Nat.cast_lt]
  unfold cost
  constructor <;> rintro ⟨h, t⟩ <;> exact ⟨h, by linarith⟩

/-- At fixed row totals, packing p and spreading q gives a sharp upper bound. -/
theorem distortion_bound (hW : 0 < W) (hα : 0 ≤ α) (hp : 0 < rows o n p) :
    cost o n q W α / cost o n p W α ≤
      rows o n q * (W + α) / (W + α * rows o n p) := by
  have hs : 1 ≤ (active o n p).card := by
    by_contra! h
    have hz : active o n p = ∅ := card_eq_zero.mp (by omega)
    rw [← active_rows, hz, sum_empty] at hp
    exact (lt_irrefl _) hp
  have hi : (1 : ℝ) ≤ (active o n p).card := by exact_mod_cast hs
  apply div_le_div₀ (by positivity) _ (by positivity)
  · unfold cost
    nlinarith
  · have h := reuse_savings o n q W α
    unfold linear at h
    nlinarith [show 0 ≤ W * (reuse o n q : ℝ) by positivity]

/-- A single k-row expert against d singleton experts realizes the bound.
The reverse order is strict exactly below the indicated row-price threshold. -/
theorem hot_cold_extremizer (k d : ℕ) (hd : 1 < d) (hk : d < k)
    (hW : 0 < W) (hα : 0 ≤ α) :
    ∃ (owners : Fin (d + 1) → Fin 2) (counts : Fin (d + 1) → ℕ),
      rows owners counts 0 = k ∧ rows owners counts 1 = d ∧
      (active owners counts 0).card = 1 ∧ (active owners counts 1).card = d ∧
      linear owners counts 1 (W + α) < linear owners counts 0 (W + α) ∧
      cost owners counts 1 W α / cost owners counts 0 W α =
        d * (W + α) / (W + α * k) ∧
      (cost owners counts 0 W α < cost owners counts 1 W α ↔
        α * ((k : ℝ) - d) < W * ((d : ℝ) - 1)) := by
  let owners : Fin (d + 1) → Fin 2 := fun i => if i = 0 then 0 else 1
  let counts : Fin (d + 1) → ℕ := fun i => if i = 0 then k else 1
  have stats : rows owners counts 0 = k ∧ rows owners counts 1 = d ∧
      (active owners counts 0).card = 1 ∧ (active owners counts 1).card = d := by
    simp only [active_count, rows, owned, sum_filter, Fin.sum_univ_succ]
    simp [owners, counts, bit, show 0 < k by omega]
  obtain ⟨hp, hq, hu, hv⟩ := stats
  refine ⟨owners, counts, hp, hq, hu, hv, ?_, ?_, ?_⟩
  · rw [linear, linear, hp, hq, mul_lt_mul_iff_right₀ (by positivity : 0 < W + α), Nat.cast_lt]
    exact hk
  · rw [cost, cost, hp, hq, hu, hv, Nat.cast_one, mul_one, mul_add (d : ℝ), mul_comm W,
      mul_comm α (d : ℝ)]
  · rw [cost, cost, hp, hq, hu, hv, Nat.cast_one]
    constructor <;> intro h <;> linarith

/-- Owner map after exchanging two expert IDs. -/
def exchange (a b : Fin E) := o ∘ Equiv.swap a b

variable {o p q} {a b : Fin E}

private theorem exchange_sum (ha : o a = p) (hb : o b = q) (hne : p ≠ q)
    (f : Fin E → ℕ) :
    (∑ e ∈ owned (exchange o a b) p, f e) + f a = (∑ e ∈ owned o p, f e) + f b := by
  have hab : a ≠ b := fun h => hne (ha.symm.trans ((congrArg o h).trans hb))
  have point (e : Fin E) :
      (if exchange o a b e = p then f e else 0) + (if e = a then f e else 0) =
      (if o e = p then f e else 0) + (if e = b then f e else 0) := by
    by_cases ea : e = a
    · simp [ea, exchange, ha, hb, hne.symm, hab]
    by_cases eb : e = b
    · simp [eb, exchange, hb, hne.symm, hab.symm, ha]
    simp [exchange, Equiv.swap_apply_of_ne_of_ne ea eb, ea, eb]
  simpa [owned, sum_filter, sum_add_distrib] using sum_congr (s₁ := univ) rfl (fun e _ => point e)

/-- Two exact counter updates, written without truncated subtraction. -/
theorem swap_stats_exact (ha : o a = p) (hb : o b = q) (hne : p ≠ q) :
    (active (exchange o a b) n p).card + bit (n a) = (active o n p).card + bit (n b) ∧
    rows (exchange o a b) n p + n a = rows o n p + n b := by
  rw [active_count, active_count]
  exact ⟨exchange_sum ha hb hne (fun e => bit (n e)), exchange_sum ha hb hne n⟩

/-- Reprice the incoming expert at p's rates. Reverse a and b for the other endpoint. -/
theorem two_regime_swap_delta_exact (W α : ℝ) (ha : o a = p) (hb : o b = q) (hne : p ≠ q) :
    cost (exchange o a b) n p W α =
      cost o n p W α - charge W α (n a) + charge W α (n b) := by
  obtain ⟨hu, hr⟩ := swap_stats_exact n ha hb hne
  have u := congrArg (Nat.cast : ℕ → ℝ) hu
  have r := congrArg (Nat.cast : ℕ → ℝ) hr
  simp only [Nat.cast_add] at u r
  unfold cost charge
  linear_combination W * u + α * r

/-- Every other endpoint retains its exact work, even with heterogeneous prices. -/
theorem swap_unaffected (W α : ℝ) (ha : o a ≠ p) (hb : o b ≠ p) :
    cost (exchange o a b) n p W α = cost o n p W α := by
  have hs : owned (exchange o a b) p = owned o p := by
    ext e
    simp only [owned, mem_filter, mem_univ, true_and]
    unfold exchange
    simp only [Function.comp_apply]
    by_cases ea : e = a
    · simp [ea, ha, hb]
    by_cases eb : e = b
    · simp [eb, ha, hb]
    rw [Equiv.swap_apply_of_ne_of_ne ea eb]
  rw [cost, cost, active, active, rows, rows, hs]

/-- A strict linear improvement from 77 to 55 raises the true two-owner peak from 33 to 35. -/
theorem linear_swap_worsens_true_makespan :
    let owners : Fin 5 → Fin 2 := ![0, 0, 1, 1, 1]
    let counts : Fin 5 → ℕ := ![4, 3, 1, 1, 1]
    let after := exchange owners 1 2
    let L := fun x => max (linear x counts 0 11) (linear x counts 1 11)
    let T := fun x => max (cost x counts 0 10 1) (cost x counts 1 10 1)
    L after < L owners ∧ T owners < T after := by
  simp only [linear, cost, active_count, rows, owned, sum_filter, Fin.sum_univ_succ]
  norm_num [bit, exchange, Equiv.swap_apply_def, max_def]

section Resources

variable (owners : Fin E → Fin 4) (t : Fin 4 → ℝ) (w dmaAct dmaWeights D : ℝ)

/-- Isolated GPU pair and CPU pair running concurrently. -/
def isolated := max (max (t 0) (t 1)) (max (t 2) (t 3))

/-- One DDR domain serves CPU owners 2 and 3 and both kinds of DMA traffic. -/
def hostBytes :=
  w * ((active owners n 2).card + (active owners n 3).card : ℝ) + dmaAct + dmaWeights

/-- Least feasible time under endpoint and aggregate DDR constraints. -/
def cpuFloor := max (isolated t) (hostBytes n owners w dmaAct dmaWeights / D)

/-- Charging CPU slots as separate reads overstates traffic by exactly the reused images. -/
theorem ddr_excess :
    w * (rows owners n 2 + rows owners n 3 : ℝ) + dmaAct + dmaWeights -
      hostBytes n owners w dmaAct dmaWeights =
      w * (reuse owners n 2 + reuse owners n 3 : ℝ) := by
  rw [hostBytes, rows_partition, rows_partition, Nat.cast_add, Nat.cast_add]
  ring

/-- Conservation and four endpoint bounds are jointly equivalent to the CPU rig floor. -/
theorem cpu_floor_iff (T : ℝ) (hD : 0 < D) :
    cpuFloor n owners t w dmaAct dmaWeights D ≤ T ↔
      (∀ i, t i ≤ T) ∧ hostBytes n owners w dmaAct dmaWeights ≤ T * D := by
  simp only [cpuFloor, isolated, max_le_iff, div_le_iff₀ hD]
  constructor
  · rintro ⟨⟨⟨h0, h1⟩, h2, h3⟩, hd⟩
    refine ⟨fun i => ?_, hd⟩
    fin_cases i <;> assumption
  · exact fun ⟨h, hd⟩ => ⟨⟨⟨h 0, h 1⟩, h 2, h 3⟩, hd⟩

/-- The shared controller increases the peak exactly when isolated time cannot drain it. -/
theorem shared_ddr_tightens_strictly (hD : 0 < D) :
    isolated t < cpuFloor n owners t w dmaAct dmaWeights D ↔
      isolated t * D < hostBytes n owners w dmaAct dmaWeights := by
  rw [cpuFloor, lt_max_iff, lt_div_iff₀ hD]
  simp

/-- Exchange a used CPU expert with an idle GPU slot. Holding activation DMA fixed,
the DDR tally is unchanged exactly when the GPU streams one image. -/
theorem stream_preserves_read (extra : ℝ) (ha : owners a = 2) (hb : owners b = 0)
    (hu : 0 < n a) (hz : n b = 0) :
    hostBytes n (exchange owners a b) w dmaAct (dmaWeights + extra) =
      hostBytes n owners w dmaAct dmaWeights ↔ extra = w := by
  have hc := (swap_stats_exact n ha hb (by decide)).1
  simp [bit, hu, hz] at hc
  have hc' := congrArg (Nat.cast : ℕ → ℝ) hc
  push_cast at hc'
  have h3 := swap_unaffected (p := 3) n 1 0
    (show owners a ≠ 3 by simp [ha]) (show owners b ≠ 3 by simp [hb])
  simp only [cost, one_mul, zero_mul, add_zero] at h3
  rw [hostBytes, hostBytes, h3]
  constructor <;> intro h <;> linarith [congrArg (w * ·) hc']

/-- Mixed-vendor floor for x payload bytes crossing both uplinks.
Each staged byte is written once to host memory and read once from it. -/
def mixedFloor (cuda rocm x ddr cuLink roLink : ℝ) :=
  max (max cuda rocm) (max (2 * x / ddr) (max (x / cuLink) (x / roLink)))

/-- The two vendor peaks, host controller and both cuts must all fit the same interval. -/
theorem mixed_floor_iff (cuda rocm x C R T : ℝ) (hD : 0 < D) (hC : 0 < C) (hR : 0 < R) :
    mixedFloor cuda rocm x D C R ≤ T ↔
      cuda ≤ T ∧ rocm ≤ T ∧ 2 * x ≤ T * D ∧ x ≤ T * C ∧ x ≤ T * R := by
  simp only [mixedFloor, max_le_iff, div_le_iff₀ hD, div_le_iff₀ hC, div_le_iff₀ hR, and_assoc]

end Resources

section Crossover

variable (w B D bg f c g a : ℝ)

/-- CPU service includes one isolated load and the per-row activation round trip. -/
def fiddler (r : ℝ) := max ((bg + w) / D) (f + (c + a / B) * r)

/-- Streaming the same image leaves the common DDR floor in place. -/
def stream (r : ℝ) := max ((bg + w) / D) (w / B + g * r)

/-- The CPU path must exceed both the stream service and the shared floor. -/
def crossover :=
  max ((w / B - f) / (c + a / B - g)) (((bg + w) / D - f) / (c + a / B))

/-- Exact strict crossover with equal background traffic, including other CPU and DMA work. -/
theorem ddr_contention_aware_fiddler_vs_stream (r : ℝ)
    (hc : 0 < c + a / B) (hg : g < c + a / B) :
    stream w B D bg g r < fiddler w B D bg f c a r ↔ crossover w B D bg f c g a < r := by
  rw [stream, fiddler, lt_max_iff, crossover]
  simp only [max_lt_iff, lt_self_iff_false, false_and, false_or,
    div_lt_iff₀ (sub_pos.mpr hg), div_lt_iff₀ hc]
  constructor <;> rintro ⟨h, k⟩ <;> constructor <;> linarith

/-- For positive integer occupancy the first strict win is floor of the boundary plus one. -/
theorem first_stream_win (r : ℕ) (hr : 0 < r)
    (hc : 0 < c + a / B) (hg : g < c + a / B) :
    stream w B D bg g r < fiddler w B D bg f c a r ↔
      ⌊max 0 (crossover w B D bg f c g a)⌋₊ + 1 ≤ r := by
  rw [ddr_contention_aware_fiddler_vs_stream w B D bg f c g a r hc hg,
    Nat.succ_le_iff, Nat.floor_lt (le_max_left _ _), max_lt_iff, Nat.cast_pos, and_iff_right hr]

/-- A common increase in background reads can only delay the first strict win. -/
theorem contention_monotone {bg' : ℝ} (h : bg ≤ bg') (hD : 0 < D) (hc : 0 < c + a / B) :
    crossover w B D bg f c g a ≤ crossover w B D bg' f c g a := by
  exact max_le_max le_rfl (div_le_div_of_nonneg_right
    (sub_le_sub (div_le_div_of_nonneg_right (by linarith) hD.le) le_rfl) hc.le)

/-- If CPU activation DMA also disappears, its DDR time h is an additional way to win. -/
theorem cpu_only_dma (r h : ℝ) (hh : 0 < h) :
    stream w B D bg g r < max ((bg + w) / D + h) (f + (c + a / B) * r) ↔
      w / B + g * r < (bg + w) / D + h ∨ w / B - f < (c + a / B - g) * r := by
  rw [stream, max_lt_iff, and_iff_right (lt_max_of_lt_left (by linarith)), lt_max_iff]
  apply or_congr_right
  constructor <;> intro h' <;> linarith

/-- Resident ROCm weights pay local HBM time, while a cold CUDA stream adds a DDR read.
The staging rate in time per row combines the host and both uplink bounds. -/
theorem resident_hbm_vs_stream (H β stage r : ℝ)
    (hlink : w / D ≤ w / B + g * r) :
    max (w / D) (w / B + g * r) < max (w / H + β * r) (stage * r) ↔
      w / B - w / H < (β - g) * r ∨ w / B < (stage - g) * r := by
  rw [max_eq_right hlink, lt_max_iff]
  apply or_congr <;> constructor <;> intro h <;> linarith

/-- When all three staging slopes fit under CUDA row service, the first strict
win against one resident MI50 depends on the PCIe and HBM intercept difference. -/
theorem mixed_first_win (H β R : ℝ) (r : ℕ) (hw : 0 ≤ w / H) (hh : w / H ≤ w / B)
    (hd : w / D ≤ w / B) (hg : 0 ≤ g) (hb : g < β)
    (hs : max (2 * a / D) (max (a / B) (a / R)) ≤ g) :
    max (w / D) (w / B + g * r) < mixedFloor 0 (w / H + β * r) (a * r) D B R ↔
      ⌊(w / B - w / H) / (β - g)⌋₊ + 1 ≤ r := by
  have hr : (0 : ℝ) ≤ r := Nat.cast_nonneg r
  have hlink := hd.trans (le_add_of_nonneg_right (mul_nonneg hg hr))
  have hstage := mul_le_mul_of_nonneg_right hs hr
  have hβ : 0 ≤ β := hg.trans hb.le
  have hlocal := add_nonneg hw (mul_nonneg hβ hr)
  have stage : max (2 * (a * r) / D) (max (a * r / B) (a * r / R)) =
      max (2 * a / D) (max (a / B) (a / R)) * r := by
    rw [max_mul_of_nonneg _ _ hr, max_mul_of_nonneg _ _ hr]
    congr 1
    · ring
    · congr 1 <;> ring
  rw [mixedFloor, max_eq_right hlocal, stage]
  rw [resident_hbm_vs_stream w B D g H β _ _ hlink, Nat.succ_le_iff,
    Nat.floor_lt (div_nonneg (sub_nonneg.mpr hh) (sub_nonneg.mpr hb.le)),
    div_lt_iff₀ (sub_pos.mpr hb)]
  constructor
  · rintro (h | h) <;> linarith
  · intro h
    exact Or.inl (by linarith)

end Crossover

end

end MLResearch.OverlayTwoRegimeConcaveCostAndContention
