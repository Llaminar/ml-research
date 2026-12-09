/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.QFNMoEHotSetCachingAndBookendSchedule
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Finset.Powerset

/-! # Online expert residency under domain shifts -/

namespace MLResearch.QFNOnlineExpertOverlayCachingAndShift

open Finset
open QFNMoEHotSetCachingAndBookendSchedule (jaccard jaccard_novelty)

section Domains

/-- Target routing probability captured by a resident set. -/
def hitMass (q : ℕ → ℚ) (s : Finset ℕ) : ℚ := ∑ i ∈ s, q i

/-- Inverting the Jaccard of two nonempty equal-capacity sets recovers their intersection. -/
theorem intersection_from_jaccard (s t : Finset ℕ) (c : ℕ) (hc : 0 < c)
    (hs : s.card = c) (ht : t.card = c) :
    ((s ∩ t).card : ℚ) = 2 * c * jaccard s t / (1 + jaccard s t) := by
  have hn := jaccard_novelty s t c hc hs ht
  have h := card_sdiff_add_card_inter t s
  rw [inter_comm t s, ht] at h
  have h' : ((t \ s).card : ℚ) + (s ∩ t).card = c := by exact_mod_cast h
  have hj : 0 ≤ jaccard s t := by unfold jaccard; positivity
  have hd : 0 < 1 + jaccard s t := by linarith
  apply (eq_div_iff hd.ne').2
  nlinarith [(eq_div_iff hd.ne').1 hn, congrArg (· * jaccard s t) h']

/-- Transfer splits exactly into shared mass and mass outside the target set. -/
theorem transfer_decomposition (q : ℕ → ℚ) (s t : Finset ℕ) :
    hitMass q s = hitMass q (s ∩ t) + hitMass q (s \ t) :=
  (sum_inter_add_sum_sdiff s t q).symm

/-- The part unique to the source can capture at most the entire target tail. -/
theorem transfer_tail_bound (q : ℕ → ℚ) (u s t : Finset ℕ) (hs : s ⊆ u) (ht : t ⊆ u)
    (hq : ∀ i ∈ u, 0 ≤ q i) (hn : hitMass q u = 1) :
    hitMass q s ≤ hitMass q (s ∩ t) + (1 - hitMass q t) := by
  have h := transfer_decomposition q u t
  rw [inter_eq_right.mpr ht, hn] at h
  have hle : hitMass q (s \ t) ≤ hitMass q (u \ t) :=
    sum_le_sum_of_subset_of_nonneg (Finset.sdiff_subset_sdiff_left t hs)
      (fun i hi _ => hq i (mem_sdiff.mp hi).1)
  rw [transfer_decomposition q s t]
  linarith

/-- Incidences of a fixed expert among all uniform capacity-c subsets, by double counting. -/
theorem uniform_inclusion_count (u : Finset ℕ) (c i : ℕ) (hi : i ∈ u) (hc : 0 < c) :
    ((u.powersetCard c).filter (i ∈ ·)).card * u.card = (u.powersetCard c).card * c := by
  have h := card_filter_powersetCard_subset {i} u c (by simpa using hi) (by simpa only [card_singleton] using (show 1 ≤ c by omega))
  simp only [singleton_subset_iff, card_singleton] at h
  rw [h, card_powersetCard, Nat.mul_comm]
  have hu := card_pos.mpr ⟨i, hi⟩
  simpa only [Nat.sub_add_cancel (show 1 ≤ u.card by omega), Nat.sub_add_cancel hc] using
    Nat.add_one_mul_choose_eq (u.card - 1) (c - 1)

/-- Averaging intersections over the full uniform subset space gives c squared over E. -/
theorem uniform_expected_overlap (u s : Finset ℕ) (hs : s ⊆ u) (hc : 0 < s.card) :
    (∑ t ∈ u.powersetCard s.card, ((s ∩ t).card : ℚ)) / (u.powersetCard s.card).card =
      (s.card : ℚ) ^ 2 / u.card := by
  let pool := u.powersetCard s.card
  have hsum : (∑ t ∈ pool, (s ∩ t).card) * u.card = s.card * (pool.card * s.card) := by
    simp_rw [← filter_mem_eq_inter, card_filter (fun i => i ∈ _) s]
    rw [sum_comm, sum_mul]
    calc
      _ = ∑ i ∈ s, pool.card * s.card := by
        apply sum_congr rfl
        intro i hi
        rw [← card_filter]
        exact uniform_inclusion_count u _ i (hs hi) hc
      _ = _ := by simp
  have hu : (u.card : ℚ) ≠ 0 := by exact_mod_cast (hc.trans_le (card_le_card hs)).ne'
  have hp : ((u.powersetCard s.card).card : ℚ) ≠ 0 := by
    rw [card_powersetCard]
    exact_mod_cast (Nat.choose_pos (card_le_card hs)).ne'
  apply (div_eq_div_iff hp hu).2
  simpa [pool, pow_two, mul_left_comm, mul_comm, mul_assoc] using
    (show (∑ t ∈ pool, ((s ∩ t).card : ℚ)) * u.card = s.card * ((pool.card : ℚ) * s.card)
      by exact_mod_cast hsum)

/-- Ratio of mean intersection to mean union under the uniform fixed-size null. -/
theorem random_jaccard_baseline (c e : ℚ) (hc : 0 < c) (he : c ≤ e) :
    (c ^ 2 / e) / (2 * c - c ^ 2 / e) = c / (2 * e - c) := by
  have he' := hc.trans_le he
  have hd : 0 < 2 * e - c := by linarith
  have h : 2 * c - c ^ 2 / e = c * (2 * e - c) / e := by field_simp
  rw [h]
  field_simp

/-- Disjoint source residency can lose every slot, while a target-supported law hits fully. -/
theorem disjoint_domain_collapse (q : ℕ → ℚ) (u s t : Finset ℕ) (ht : t ⊆ u)
    (hd : Disjoint s t) (support : ∀ i, i ∉ t → q i = 0) (hn : hitMass q u = 1)
    (hq : ∀ i ∈ u, 0 ≤ q i) :
    hitMass q s = 0 ∧ hitMass q t = 1 ∧ ∀ a ⊆ u, hitMass q a ≤ hitMass q t := by
  have full : hitMass q t = hitMass q u := sum_subset ht fun i _ hi => support i hi
  refine ⟨sum_eq_zero (fun i hi => support i (disjoint_left.mp hd hi)), full.trans hn, ?_⟩
  intro a ha
  rw [full]
  exact sum_le_sum_of_subset_of_nonneg ha (fun i hi _ => hq i hi)

end Domains

section Admission

/-- The two-hit predicate uses current multiplicity or sightings in distinct windows. -/
abbrev eligible (rc windows : ℕ) : Prop := 2 ≤ rc ∨ 2 ≤ windows

/-- Per-ID uploads on a newest-first cold episode. The tail contains earlier uses. -/
def thresholdLoads (priorUses i : ℕ) : List ℕ → ℕ
  | [] => 0
  | e :: xs => thresholdLoads priorUses i xs + (if e = i ∧ xs.count i = priorUses then 1 else 0)

private lemma threshold_crossing (n i : ℕ) (xs : List ℕ) :
    thresholdLoads n i xs = if n < xs.count i then 1 else 0 := by
  induction xs with
  | nil => simp [thresholdLoads]
  | cons e xs ih =>
    by_cases h : e = i
    · subst e
      rw [thresholdLoads, ih, List.count_cons_self]
      simp only [true_and]
      split_ifs <;> omega
    · simp [thresholdLoads, ih, List.count_cons_of_ne h, h]

/-- For one initially cold episode per identity, eager first loads partition by multiplicity. -/
theorem eager_first_loads (xs : List ℕ) :
    ∑ i ∈ xs.toFinset, thresholdLoads 0 i xs = (xs.toFinset.filter (xs.count · = 1)).card +
      (xs.toFinset.filter (2 ≤ xs.count ·)).card := by
  have loads : ∑ i ∈ xs.toFinset, thresholdLoads 0 i xs = xs.toFinset.card := by
    rw [card_eq_sum_ones]
    exact sum_congr rfl fun i hi => by
      rw [threshold_crossing, ite_eq_left (List.count_pos_iff.mpr (List.mem_toFinset.mp hi))]
  rw [loads]
  have h := card_filter_add_card_filter_not (s := xs.toFinset) (xs.count · = 1)
  convert h.symm using 2
  apply congrArg Finset.card
  apply filter_congr
  intro i hi
  have hp := List.count_pos_iff.mpr (List.mem_toFinset.mp hi)
  omega

/-- Second-touch transfers count the recurring class exactly and skip every cold singleton. -/
theorem two_hit_first_loads (xs : List ℕ) :
    (∑ i ∈ xs.toFinset, thresholdLoads 1 i xs) = (xs.toFinset.filter (2 ≤ xs.count ·)).card ∧
      (∀ i, xs.count i = 1 → thresholdLoads 1 i xs = 0) ∧ ¬eligible 1 1 ∧ eligible 1 2 := by
  simp only [threshold_crossing]
  refine ⟨?_, fun i hi => by simp [hi], by decide, by decide⟩
  rw [card_filter]
  rfl

/-- Equal-size transfers cancel from the exact fraction of bytes saved in the cold cohort. -/
theorem singleton_traffic_saving (n₁ n₂ bytes : ℕ) (hn : 0 < n₁ + n₂) (hb : 0 < bytes) :
    (((n₁ + n₂ : ℕ) : ℚ) * bytes - n₂ * bytes) / (((n₁ + n₂ : ℕ) : ℚ) * bytes) =
      (n₁ : ℚ) / (n₁ + n₂) := by
  have h : (n₁ : ℚ) + n₂ ≠ 0 := by exact_mod_cast hn.ne'
  have b : (bytes : ℚ) ≠ 0 := by exact_mod_cast hb.ne'
  push_cast
  field_simp
  ring

/-- Full LRU stack after a newest-first history, with a supplied prior recency order. -/
def lruStack (prior : List ℕ) : List ℕ → List ℕ
  | [] => prior
  | e :: rest => e :: (lruStack prior rest).erase e

/-- A distinct cold burst of length at least capacity evicts the entire prior hot stack. -/
theorem burst_evicts_hot (prior burst : List ℕ) (c : ℕ) (hc : c ≤ burst.length)
    (hd : (burst ++ prior).Nodup) :
    (lruStack prior burst).take c = burst.take c ∧
      ∀ i ∈ prior, i ∉ (lruStack prior burst).take c := by
  have stack (xs : List ℕ) (h : (xs ++ prior).Nodup) : lruStack prior xs = xs ++ prior := by
    induction xs with
    | nil => rfl
    | cons e xs ih =>
      obtain ⟨hne, htail⟩ := List.nodup_cons.mp h
      rw [lruStack, ih htail, List.erase_of_not_mem (show e ∉ xs ++ prior from hne)]
      rfl
  rw [stack burst hd, List.take_append_of_le_length hc]
  refine ⟨rfl, fun i hi hx => ?_⟩
  exact (List.nodup_append.mp hd).2.2 i (List.mem_of_mem_take hx) i hi rfl

/-- Before immediate first or second admission, an episode has at most one extra cold miss. -/
theorem cold_miss_premium (uses : ℕ) :
    min uses 2 - min uses 1 = (if 2 ≤ uses then 1 else 0) := by split <;> omega

/-- Filling up to k eligible places trades the uncapped savings for at least as many saved loads. -/
theorem budgeted_load_saving (n₁ n₂ k : ℕ) :
    n₁ + n₂ - min k n₂ = n₁ + (n₂ - k) := by omega

/-- Two packed bits per identity suffice for 512 entries at 128 bytes per layer. -/
theorem packed_filter_size : (512 * 2 + 7) / 8 = (128 : ℕ) ∧ 48 * 128 = (6144 : ℕ) := by decide

end Admission

section Recovery

/-- Score after a constant-input phase of the unnormalized EWMA recurrence. -/
noncomputable def score (γ c initial : ℝ) : ℕ → ℝ
  | 0 => initial
  | t + 1 => γ * score γ c initial t + c

/-- The stale expert receives zero new counts. -/
theorem stale_score (γ s : ℝ) (t : ℕ) : score γ 0 s t = γ ^ t * s := by
  induction t with
  | zero => simp [score]
  | succ t ih => rw [score, ih, pow_succ]; ring

/-- A fresh expert receiving c counts per window accumulates a finite geometric series. -/
theorem rising_score (γ c : ℝ) (hγ : γ < 1) (t : ℕ) :
    score γ c 0 t = c * (1 - γ ^ t) / (1 - γ) := by
  have hd : 1 - γ ≠ 0 := by linarith
  induction t with
  | zero => simp [score]
  | succ t ih => rw [score, ih, pow_succ]; field_simp; ring

/-- Exact power threshold for the new score to catch the stale score, including a tie. -/
theorem recovery_power_iff (γ c s : ℝ) (hg : γ < 1) (hc : 0 < c) (hs : 0 ≤ s) (t : ℕ) :
    score γ 0 s t ≤ score γ c 0 t ↔ γ ^ t ≤ c / (c + (1 - γ) * s) := by
  have hd : 0 < 1 - γ := by linarith
  rw [stale_score, rising_score _ _ hg, le_div_iff₀ hd, le_div_iff₀ (by positivity)]
  constructor <;> intro h <;> linarith

/-- Integer crossing times for both tie-accepting and strictly improving replacements. -/
theorem recovery_window_iff (γ c s : ℝ) (hg₀ : 0 < γ) (hg : γ < 1)
    (hc : 0 < c) (hs : 0 ≤ s) (t : ℕ) :
    let z := Real.log (c / (c + (1 - γ) * s)) / Real.log γ
    (score γ 0 s t ≤ score γ c 0 t ↔ ⌈z⌉₊ ≤ t) ∧
      (score γ 0 s t < score γ c 0 t ↔ ⌊z⌋₊ < t) := by
  dsimp only
  have hd : 0 < 1 - γ := by linarith
  have htail := mul_nonneg hd.le hs
  have hden := add_pos_of_pos_of_nonneg hc htail
  have hq := div_pos hc hden
  have hq₁ : c / (c + (1 - γ) * s) ≤ 1 := (div_le_one hden).2 (by linarith)
  have hlog := Real.log_neg hg₀ hg
  constructor
  · rw [recovery_power_iff _ _ _ hg hc hs, Nat.ceil_le, div_le_iff_of_neg hlog,
      ← Real.log_pow, Real.log_le_log_iff (pow_pos hg₀ _) hq]
  · rw [Nat.floor_lt (div_nonneg_of_nonpos (Real.log_nonpos hq.le hq₁) hlog.le),
      div_lt_iff_of_neg hlog, ← Real.log_pow, Real.log_lt_log_iff (pow_pos hg₀ _) hq,
      stale_score, rising_score _ _ hg, lt_div_iff₀ hd, lt_div_iff₀ hden]
    constructor <;> intro h <;> linarith

/-- Plain LFU must collect the whole old count before catching up. -/
theorem plain_lfu_window_iff (c s : ℝ) (hc : 0 < c) (t : ℕ) :
    score 1 0 s t ≤ score 1 c 0 t ↔ ⌈s / c⌉₊ ≤ t := by
  have rise : score 1 c 0 t = t * c := by
    induction t with
    | zero => simp [score]
    | succ t ih => rw [score, ih]; push_cast; ring
  rw [rise, stale_score, one_pow, one_mul, Nat.ceil_le, div_le_iff₀ hc]

/-- Unfilled shadow slots after w publications, each completing up to k copies. -/
def pendingCopies (n k : ℕ) : ℕ → ℕ
  | 0 => n
  | w + 1 => pendingCopies n k w - k

/-- A work-conserving shadow finishes a fixed feasible target exactly at the ceiling window. -/
theorem shadow_warmup_iff (base pf : Finset ℕ) (k w : ℕ) (hk : 0 < k) :
    pendingCopies (pf \ base).card k w = 0 ↔ ⌈((pf \ base).card : ℚ) / k⌉₊ ≤ w := by
  have remaining (n : ℕ) : pendingCopies n k w = n - k * w := by
    induction w with
    | zero => simp [pendingCopies]
    | succ w ih => rw [pendingCopies, ih, Nat.sub_sub, Nat.mul_succ]
  rw [remaining, Nat.sub_eq_zero_iff_le, Nat.ceil_le, div_le_iff₀ (by exact_mod_cast hk), mul_comm]
  exact_mod_cast Iff.rfl

/-- Replay scatters per-slot words into their canonical order before performing the fold. -/
def replay {Slot Word : Type} (gpu cpu : Slot → Word) (resident : Slot → Bool)
    (combine : Word → Word → Word) (initial : Word) (slots : List Slot) : Word :=
  (slots.map fun s => if resident s then gpu s else cpu s).foldl combine initial

/-- Pointwise bit-identical kernels on the same slots give identical words for any placements. -/
theorem residency_word_invariance {Slot Word : Type} (gpu cpu : Slot → Word)
    (kernels : ∀ s, gpu s = cpu s) (old new : Slot → Bool)
    (combine : Word → Word → Word) (initial : Word) (slots : List Slot) :
    replay gpu cpu old combine initial slots = replay gpu cpu new combine initial slots := by
  simp [replay, kernels]

end Recovery

section Roofline

/-- Serial GPU hits, CPU misses and exposed migration time, per common work unit. -/
def netLatency (g b hit m cost : ℚ) : ℚ := hit * g + (1 - hit) * b + m * cost

/-- Baseline CPU time divided by total serial latency. -/
def speedup (g b hit m cost : ℚ) : ℚ := b / netLatency g b hit m cost

/-- Total time is the GPU floor plus the miss premium and exposed transfer charges. -/
theorem net_latency_law (g b h m cost : ℚ) :
    netLatency g b h m cost = g + (1 - h) * (b - g) + m * cost := by unfold netLatency; ring

/-- Strict break-even against a static base equates extra hit savings with migration cost. -/
theorem dynamic_beats_static_iff (g b hDyn hStat m cost : ℚ) :
    netLatency g b hDyn m cost < netLatency g b hStat 0 cost ↔
      m * cost < (hDyn - hStat) * (b - g) := by unfold netLatency; constructor <;> intro h <;> linarith

/-- A filter may surrender hits when its avoided migration time covers those extra misses. -/
theorem filtered_beats_lru_iff (g b hf hl mf ml cost : ℚ) :
    netLatency g b hf mf cost < netLatency g b hl ml cost ↔
      (hl - hf) * (b - g) < (ml - mf) * cost := by unfold netLatency; constructor <;> intro h <;> linarith

/-- On one transfer channel the exposed part of a shadow upload vanishes exactly when it fits. -/
theorem async_zero_stall_iff (k : ℕ) (pcie compute : ℚ) :
    max 0 (k * pcie - compute) = 0 ↔ k * pcie ≤ compute := by
  rw [max_eq_left_iff, sub_nonpos]

/-- With g as the unit of time, normalized cost and the CPU penalty determine the speedup. -/
theorem speedup_ratio (g r h m cost : ℚ) (hg : 0 < g) :
    speedup g (r * g) h m cost = r / (1 + (1 - h) * (r - 1) + m * cost / g) := by
  unfold speedup
  rw [net_latency_law]
  have hfac : g + (1 - h) * (r * g - g) + m * cost =
      (1 + (1 - h) * (r - 1) + m * cost / g) * g := by field_simp
  rw [hfac, mul_div_mul_right _ _ hg.ne']

/-- At capacities 50, 128 and 192, exact static ratios and filtered lower-hit endpoint models
at both CPU penalties. The exposed stall per routed slot is a free parameter. -/
theorem heldout_calibration (stall : ℚ) :
    let ratios := fun h => (speedup 1 4 h 0 0, speedup 1 10 h 0 0)
    let filtered := fun h => (speedup 1 4 h 1 stall, speedup 1 10 h 1 stall)
    ratios (254032 / 1000000) = (250000 / 202369, 625000 / 482107) ∧
    ratios (501008 / 1000000) = (250000 / 156061, 625000 / 343183) ∧
    ratios (620363 / 1000000) = (4000000 / 2138911, 10000000 / 4416733) ∧
    filtered (38/100) = (4 / (286/100 + stall), 10 / (658/100 + stall)) ∧
    filtered (684/1000) = (4 / (1948/1000 + stall), 10 / (3844/1000 + stall)) ∧
    filtered (795/1000) = (4 / (1615/1000 + stall), 10 / (2845/1000 + stall)) := by
  norm_num [speedup, netLatency]

/-- The ceiling is exact for recovering the transfer cost; one reuse may only tie or lose. -/
theorem reuse_payback_iff (b g cost : ℚ) (premium : g < b) (hc : 0 ≤ cost) (reuses : ℕ) :
    (cost ≤ reuses * (b - g) ↔ ⌈cost / (b - g)⌉₊ ≤ reuses) ∧
    (cost < reuses * (b - g) ↔ ⌊cost / (b - g)⌋₊ < reuses) ∧
    (b - g ≤ cost → b ≤ g + cost) := by
  have hd := sub_pos.mpr premium
  rw [Nat.ceil_le, div_le_iff₀ hd, Nat.floor_lt (div_nonneg hc hd.le), div_lt_iff₀ hd]
  exact ⟨Iff.rfl, Iff.rfl, by intro h; linarith⟩

end Roofline

end MLResearch.QFNOnlineExpertOverlayCachingAndShift
