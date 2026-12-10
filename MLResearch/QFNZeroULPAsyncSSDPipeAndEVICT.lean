/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.QFNZeroULPMTPDraftDietAndSuffix
import MLResearch.MTPTileAndThroughput

/-! # Batch 25, Track 81. Speculating across a publication boundary -/

namespace MLResearch.QFNZeroULPAsyncSSDPipeAndEVICT

open Finset QFNZeroULPMTPDraftDietAndSuffix

/-- Pure checkpoint-relative jobs. Entries hold materialized results. -/
def prepare {κ α : Type*} (keys : List κ) (job : κ → α) : List (κ × α) :=
  keys.map fun k => (k, job k)

private lemma prepared_lookup {κ α : Type*} [BEq κ] [LawfulBEq κ]
    (keys : List κ) (job : κ → α) (k : κ) :
    (prepare keys job).lookup k = (if keys.contains k then some (job k) else none) := by
  induction keys with
  | nil => simp [prepare]
  | cons a rest ih =>
    by_cases h : a = k
    · subst a
      simp [prepare]
    · simpa [prepare, List.lookup_cons, beq_eq_false_iff_ne.mpr (Ne.symm h), Ne.symm h] using ih

section SSD

/-- Accepted draft count and the published correction or bonus ID. -/
abbrev Outcome := ℕ × ℕ

/-- Prefix resumed after committing an accepted count and correction/bonus ID. -/ def resumePrefix (base proposals : List ℕ) (o : Outcome) :=
  base ++ proposals.take o.1 ++ [o.2]

/-- The fallback is evaluated only when the key is absent. -/
def nextDraft (keys : List Outcome) (job : Outcome → List ℕ) (o : Outcome) :=
  match (prepare keys job).lookup o with
  | some ds => ds
  | none => job o

theorem ssd_hit (keys : List Outcome) (job : Outcome → List ℕ) (o : Outcome) (h : o ∈ keys) :
    (prepare keys job).lookup o = some (job o) ∧ nextDraft keys job o = job o := by
  simp [nextDraft, prepared_lookup, h]

theorem ssd_miss (keys : List Outcome) (job : Outcome → List ℕ) (o : Outcome) (h : o ∉ keys) :
    (prepare keys job).lookup o = none ∧ nextDraft keys job o = job o := by
  simp [nextDraft, prepared_lookup, h]

/-- Equality covers all target IDs and UInt32 score words at the published prefix. -/
theorem ssd_target_words (t : Target) (base ds : List ℕ) (draft : List ℕ → List ℕ)
    (keys : List Outcome) (o : Outcome) :
    let s := resumePrefix base ds o
    verifyGreedy t s (nextDraft keys (draft ∘ resumePrefix base ds) o) =
      serial t s ((matched t s (draft s)).length + 1) := by
  by_cases h : o ∈ keys
  · rw [(ssd_hit _ _ _ h).2]
    exact strong_prefix_equivalence _ _ _
  · rw [(ssd_miss _ _ _ h).2]
    exact strong_prefix_equivalence _ _ _

/-- Index the distinct outcomes by decreasing mass. Every cache of F ranks is eligible. -/
theorem top_f_hit_optimal (mass : ℕ → ℚ) (sorted : Antitone mass) (F : ℕ) :
    IsGreatest {h | ∃ s : Finset ℕ, s.card = F ∧ h = ∑ i ∈ s, mass i}
      (∑ i ∈ range F, mass i) := by
  refine ⟨⟨range F, card_range F, rfl⟩, ?_⟩
  rintro _ ⟨s, hs, rfl⟩
  induction F generalizing s with
  | zero => simp [card_eq_zero.mp hs]
  | succ n ih =>
    have hn : s.Nonempty := card_pos.mp (by omega)
    let m := s.max' hn
    have hm : m ∈ s := s.max'_mem hn
    have hb : s ⊆ range (m + 1) := fun i hi => mem_range.mpr (Nat.lt_succ_of_le (s.le_max' i hi))
    have hc := card_le_card hb
    rw [card_range, hs] at hc
    have hsm : (s.erase m).card = n := by rw [card_erase_of_mem hm, hs]; omega
    rw [← sum_erase_add _ _ hm, sum_range_succ]
    exact add_le_add (ih _ hsm) (sorted (by omega))

/-- Square root of the capped geometric outcome mass, for reciprocal fan-out miss cost. -/
noncomputable def fanShape (a : ℝ) (D k : ℕ) :=
  (if k = D then 1 else Real.sqrt (1 - a)) * Real.sqrt a ^ k

theorem geometric_allocation_step (a : ℝ) (D k : ℕ) (ha : 0 ≤ a) (ha' : a ≤ 1) :
    (k + 1 < D → fanShape a D (k + 1) = fanShape a D k * Real.sqrt a) ∧
    (fanShape a D k) ^ 2 = (if k = D then a ^ k else (1 - a) * a ^ k) := by
  constructor
  · intro hk
    simp [fanShape, show k + 1 ≠ D by omega, show k ≠ D by omega, pow_succ, mul_assoc]
  · have hp : (Real.sqrt a ^ k) ^ 2 = a ^ k := by
      rw [← pow_mul, Nat.mul_comm, pow_mul, Real.sq_sqrt ha]
    by_cases h : k = D
    · subst k
      simpa [fanShape] using hp
    · simp [fanShape, h, mul_pow, hp, Real.sq_sqrt (sub_nonneg.mpr ha')]

/-- With conditional miss cost 1/f, the budget-normalized shape attains the global minimum
over positive real allocations with the same total budget. -/
theorem capped_geometric_budget (a B : ℝ) (D : ℕ) (ha : 0 < a) (ha' : a < 1) (hb : 0 < B)
    (alt : ℕ → ℝ) (halt : ∀ i ∈ range (D + 1), 0 < alt i) (budget : ∑ i ∈ range (D + 1), alt i = B) :
    let s := range (D + 1)
    let g := fanShape a D
    let Z := ∑ i ∈ s, g i
    let f := fun i => B * g i / Z
    (∑ i ∈ s, f i) = B ∧ (∑ i ∈ s, g i ^ 2 / f i) ≤ ∑ i ∈ s, g i ^ 2 / alt i := by
  intro s g Z f
  have hg (i : ℕ) : 0 < g i := by
    dsimp [g, fanShape]
    split <;> positivity
  have hz : 0 < Z := sum_pos (fun i _ => hg i) (by simp [s])
  constructor
  · dsimp [f]
    rw [← sum_div, ← mul_sum]
    exact mul_div_cancel_right₀ B hz.ne'
  · calc
      _ = ∑ i ∈ s, (Z * g i / B) := by
        apply sum_congr rfl
        intro i _
        dsimp [f]
        field_simp [(hg i).ne']
      _ = Z ^ 2 / B := by rw [← sum_div, ← mul_sum, sq]
      _ ≤ _ := by
        have h := sq_sum_div_le_sum_sq_div s g halt
        rwa [budget] at h

theorem effective_ssd_time (hit ver asyncTime fallback : ℚ) :
    hit * max ver asyncTime + (1 - hit) * (max ver asyncTime + fallback) =
      max ver asyncTime + (1 - hit) * fallback := by ring

end SSD

section PP

/-- Aggregate idle stage-time divided by installed stage-time for one balanced traversal. -/
theorem single_request_bubble (P : ℕ) (t : ℚ) (hP : 0 < P) (ht : 0 < t) :
    ((P : ℚ) * (P * t) - P * t) / (P * (P * t)) = (P - 1 : ℚ) / P := by
  have hp : (P : ℚ) ≠ 0 := by positivity
  field_simp

theorem two_four_bubble :
    (2 - 1 : ℚ) / 2 = 1 / 2 ∧ (4 - 1 : ℚ) / 4 = 3 / 4 := by norm_num

/-- K first-stage jobs fit exactly when their total service fits the other stages' window. -/
theorem hidden_roots_iff (P K : ℕ) (stage root : ℚ) (hr : 0 < root) :
    max 0 (K * root - (P - 1 : ℚ) * stage) = 0 ↔
      (K : ℚ) ≤ (P - 1 : ℚ) * stage / root := by
  rw [le_div_iff₀ hr]
  simp

/-- Filling the entire idle interval leaves zero idle time on stage zero. -/
theorem stage_zero_filled (P K : ℕ) (stage root : ℚ)
    (h : K * root = (P - 1 : ℚ) * stage) :
    max 0 ((P - 1 : ℚ) * stage - K * root) = 0 := by simp [h]

/-- Each candidate runs on the same complete stage checkpoint. Only the resolved root is read. -/
theorem stage_root_lookup {S : Type*} (step : S → ℕ → S) (checkpoint : S)
    (roots : List ℕ) (actual : ℕ) :
    (prepare roots (step checkpoint)).lookup actual =
      (if actual ∈ roots then some (step checkpoint actual) else none) := by
  simp [prepared_lookup]

/-- Full downstream publication (including state) factors through the selected stage image. -/
theorem rollback_safe_commit {S O : Type*} (step : S → ℕ → S) (publish : S → O)
    (checkpoint : S) (roots : List ℕ) (actual : ℕ) :
    publish (match (prepare roots (step checkpoint)).lookup actual with
      | some image => image
      | none => step checkpoint actual) =
      publish (step checkpoint actual) := by
  by_cases h : actual ∈ roots <;> simp [stage_root_lookup, h]

/-- rb is the unconditional expected per-attempt overhead, in time units. -/
theorem pp_break_even (base p stage rb : ℚ) (ht : 0 < stage) :
    base + rb - p * stage < base ↔ rb / stage < p := by
  rw [div_lt_iff₀ ht]
  constructor <;> intro h <;> linarith

end PP

section EVICT

/-- Marginal MoE verification latency increment from fresh distinct and newly cold experts. -/ def deltaMoE (base expert miss fresh cold : ℚ) := base + expert * fresh + miss * cold

/-- Charge each new distinct expert once and each newly cold expert one extra surcharge. -/
theorem union_marginal (base expert miss : ℚ) (u v hot : Finset ℕ) (hu : u ⊆ v) :
    base + expert * v.card + miss * (v \ hot).card - (expert * u.card + miss * (u \ hot).card) =
      deltaMoE base expert miss (v \ u).card ((v \ u) \ hot).card := by
  have hh : u \ hot ⊆ v \ hot := Finset.sdiff_subset_sdiff_left hot hu
  have hid : (v \ hot) \ (u \ hot) = (v \ u) \ hot := by ext; simp; tauto
  have h₁ := card_sdiff_add_card_eq_card hu
  have h₂ := card_sdiff_add_card_eq_card hh
  rw [hid] at h₂
  rw [← h₁, ← h₂, Nat.cast_add, Nat.cast_add, deltaMoE]
  ring

theorem keep_marginal_iff (acc cost rate : ℚ) (hc : 0 < cost) :
    rate ≤ acc / cost ↔ 0 ≤ acc - rate * cost := by
  rw [le_div_iff₀ hc, sub_nonneg]

/-- With a single crossing of marginal net reward, the cutoff maximizes prefix surplus. -/
theorem optimal_truncation (acc cost : ℕ → ℚ) (rate : ℚ) (d m : ℕ)
    (before : ∀ i < d, rate * cost i ≤ acc i) (after : ∀ i ≥ d, acc i ≤ rate * cost i) :
    (∑ i ∈ range m, (acc i - rate * cost i)) ≤ ∑ i ∈ range d, (acc i - rate * cost i) := by
  rcases le_total m d with h | h
  · exact sum_le_sum_of_subset_of_nonneg (range_mono h)
      fun i hi _ => sub_nonneg.mpr (before i (mem_range.mp hi))
  · exact sum_le_sum_of_subset_of_nonpos (range_mono h)
      fun i _ hi => sub_nonpos.mpr (after i (by simpa using hi))

theorem bucket_slots (bucket d branches : ℕ) (h : d + 1 ≤ bucket) :
    d + 1 + branches ≤ bucket ↔ branches ≤ bucket - (d + 1) := by omega

/-- Two uint32 successors per QFN vocabulary row in a direct-index recycling table. -/
theorem recycle_storage : 248320 * 2 * 4 = 1986560 ∧ 1986560 < (2000000 : ℕ) := by decide

/-- Inside a paid bucket, price the incremental MoE work at the incumbent throughput. -/
theorem profitable_slack_iff (E T gain base expert miss fresh cold : ℚ) (ht : 0 < T)
    (hnew : 0 < T + deltaMoE base expert miss fresh cold) :
    E / T < (E + gain) / (T + deltaMoE base expert miss fresh cold) ↔
      E / T * deltaMoE base expert miss fresh cold < gain := by
  rw [div_lt_div_iff₀ ht hnew, div_mul_eq_mul_div, div_lt_iff₀ ht]
  constructor <;> intro h <;> linarith

/-- A tree is queried only at the committed parent prefix. At exhaustion emit one bonus. -/
def verifyTree (t : Target) (children : List ℕ → Finset ℕ) (s : List ℕ) : ℕ → List Row
  | 0 => [t s]
  | n + 1 => if (t s).1 ∈ children s then
      t s :: verifyTree t children (s ++ [(t s).1]) n else [t s]

theorem verified_tree_words (t : Target) (children : List ℕ → Finset ℕ) (s : List ℕ) (n : ℕ) :
    verifyTree t children s n = serial t s (verifyTree t children s n).length := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    by_cases h : (t s).1 ∈ children s
    · simp only [verifyTree, ite_eq_left h, List.length_cons, serial, List.cons.injEq, true_and]
      exact ih _
    · simp [verifyTree, h, serial]

end EVICT

section Obstructions

theorem bandwidth_contention_iff (rho ver draft : ℚ) (hv : 0 < ver) :
    ver + draft < (1 + rho) * ver ↔ draft / ver < rho := by
  rw [div_lt_iff₀ hv]
  constructor <;> intro h <;> linarith

theorem contention_even_perfect_hits (ver draft fallback hit : ℚ) (rho : ℚ)
    (h : draft < rho * ver) (hf : 0 ≤ fallback) (hh : hit ≤ 1) :
    ver + draft < (1 + rho) * ver + (1 - hit) * fallback := by
  have hn := mul_nonneg (sub_nonneg.mpr hh) hf
  linarith

theorem rollback_no_gain (base p stage rb : ℚ) (ht : 0 < stage) (h : p ≤ rb / stage) :
    base ≤ base + rb - p * stage := by
  have hp := (le_div_iff₀ ht).mp h
  linarith

theorem rollback_loss_or_tie (base p stage rb : ℚ) (ht : 0 < stage) :
    (base < base + rb - p * stage ↔ p < rb / stage) ∧
    (base = base + rb - p * stage ↔ p = rb / stage) := by
  rw [lt_div_iff₀ ht, eq_div_iff ht.ne']
  constructor <;> constructor <;> intro h <;> linarith

/-- Each of five siblings adds 0.02 expected tokens and two disjoint cold experts. -/
theorem cold_recycled_branch_regresses :
    10 + 1 + 5 = (16 : ℕ) ∧ deltaMoE 100 200 1400 2 2 = 3300 ∧
    (4 + 0.02) / (64000 + deltaMoE 100 200 1400 2 2) < (4 / 64000 : ℚ) ∧
    (4 + 5 * 0.02) / (64000 + 5 * deltaMoE 100 200 1400 2 2) < (4 / 64000 : ℚ) := by
  norm_num [deltaMoE]

theorem train_cliff :
    MTPTileAndThroughput.mi50Greedy 7 - MTPTileAndThroughput.mi50Greedy 6 = 8760 := by decide

private def reward : ℕ → ℚ
  | 0 => 1
  | d + 1 => reward d + (9 / 10 : ℚ) ^ (d + 1)

private def overlay (dIndex : Fin 15) (unionMean : ℚ) :=
  MTPTileAndThroughput.mi50Greedy dIndex + 1400 * (1 - 0.310215) * (unionMean - 16.2218)

/-- Depths 5 and 7 reverse order under the C=64 held-out cold surcharge above the M=2 anchor. -/
theorem static_depth_misranking :
    reward 5 / MTPTileAndThroughput.mi50Greedy 4 < reward 7 / MTPTileAndThroughput.mi50Greedy 6 ∧
    reward 7 / overlay 6 40.1715 < reward 5 / overlay 4 ((25.3684 + 40.1715) / 2) := by
  norm_num [reward, overlay, MTPTileAndThroughput.mi50Greedy]

end Obstructions

end MLResearch.QFNZeroULPAsyncSSDPipeAndEVICT
