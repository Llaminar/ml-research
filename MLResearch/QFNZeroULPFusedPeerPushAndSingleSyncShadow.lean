/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.Real.Sqrt

/-! # Batch 25, Track 80. Tile mailboxes and shard-local shadow seeds -/

namespace MLResearch.QFNZeroULPFusedPeerPushAndSingleSyncShadow

open Finset

section Transport

/-- Arrival performs only an addressed copy into the local inbox for one destination/tile. -/
def publish {W : Type*} (src : ℕ → W) (arrival : List ℕ) (bank : ℕ → W) : ℕ → W :=
  arrival.foldl (fun b r => Function.update b r (src r)) bank

/-- Even repeated publications of an immutable epoch word are idempotent. -/
theorem epilogue_delivers_word {W : Type*} (src : ℕ → W) (arrival : List ℕ)
    (bank : ℕ → W) (r : ℕ) :
    publish src arrival bank r = if r ∈ arrival then src r else bank r := by
  induction arrival generalizing bank with
  | nil => simp [publish]
  | cons k tail ih =>
    change publish src tail (Function.update bank k (src k)) r = _
    rw [ih]
    by_cases ht : r ∈ tail <;> by_cases hk : r = k <;> simp_all [Function.update]

/-- The receiver starts from rank zero and consumes the other published words in order. -/
theorem prologue_rank_fold_exact {W : Type*} (add : W → W → W) (src bank : ℕ → W)
    (arrival : List ℕ) (peers : ℕ) (ready : ∀ r ≤ peers, r ∈ arrival) :
    let inbox := publish src arrival bank
    (((List.range peers).map fun r => inbox (r+1)).foldl add (inbox 0)) =
    (((List.range peers).map fun r => src (r+1)).foldl add (src 0)) := by
  dsimp only
  have read r (hr : r ≤ peers) : publish src arrival bank r = src r := by
    simp [epilogue_delivers_word, ready r hr]
  rw [read 0 (Nat.zero_le _)]
  congr 1
  exact List.map_congr_left fun r hr => read (r+1) (List.mem_range.mp hr)

/-- Composing the unchanged folded word with the next stage preserves all its output bits. -/
theorem adjacent_consumer_exact {W A : Type*} (add : W → W → W) (next : W → A)
    (src bank : ℕ → W) (arrival : List ℕ) (peers : ℕ) (ready : ∀ r ≤ peers, r ∈ arrival) :
    let inbox := publish src arrival bank
    next (((List.range peers).map fun r => inbox (r+1)).foldl add (inbox 0)) =
    next (((List.range peers).map fun r => src (r+1)).foldl add (src 0)) :=
  congrArg next (prologue_rank_fold_exact add src bank arrival peers ready)

/-- Monotone flags plus an exact epoch match and retirement before reuse delimit a read. -/
theorem release_acquire_epoch (flag : ℕ → ℕ) (mono : Monotone flag)
    {store release acquire retire reuse epoch : ℕ} (hs : store ≤ release)
    (hr : release ≤ acquire) (ha : acquire ≤ retire) (hb : retire < reuse)
    (he : flag release = epoch) (hn : flag retire = epoch) :
    store ≤ acquire ∧ flag acquire = epoch ∧ acquire < reuse ∧
      (∀ old < epoch, flag acquire ≠ old) := by
  have h := le_antisymm ((mono ha).trans_eq hn) (he ▸ mono hr)
  exact ⟨hs.trans hr, h, ha.trans_lt hb, fun _ ho => h ▸ ho.ne'⟩

/-- Reserving all runnable publisher CTAs leaves room beside any resident waiters. -/
theorem resident_cta_admission {waiters publishers capacity : ℕ}
    (fits : waiters + publishers ≤ capacity) (work : 0 < publishers) :
    waiters < capacity ∧ publishers ≤ capacity - waiters := by omega

/-- A pending publish can enter a reserved slot without waiting for a peer. Each such
step strictly reduces total unpublished work, until all peers can acquire after delivery. -/
theorem resident_publish_progress (ranks : Finset ℕ) (pending waiters capacity : ℕ → ℕ)
    (fits : ∀ r ∈ ranks, waiters r + pending r ≤ capacity r) :
    (∀ r ∈ ranks, pending r = 0) ∨ ∃ r ∈ ranks, waiters r < capacity r ∧
      (∑ i ∈ ranks, (if i = r then pending i - 1 else pending i)) < ∑ i ∈ ranks, pending i := by
  by_cases done_ : ∀ r ∈ ranks, pending r = 0
  · exact Or.inl done_
  push Not at done_
  obtain ⟨r, hr, hp⟩ := done_
  refine Or.inr ⟨r, hr, (resident_cta_admission (fits r hr) (Nat.pos_of_ne_zero hp)).1, ?_⟩
  apply sum_lt_sum
  · intro i _
    split <;> omega
  · exact ⟨r, hr, by simp; omega⟩

/-- Two equally spaced M1 tiles, service covered by half the producer window.
The in-kernel schedule pays zero additional launch setup on the exposed last tile. -/
theorem m1_overlap_rescue (halfWindow service setup : ℝ) (hs : 0 < setup)
    (covered : service + setup ≤ halfWindow) :
    max (2*halfWindow) (halfWindow + service) + service = 2*halfWindow + service ∧
    max (2*halfWindow) (halfWindow + service + setup) + service + setup >
      2*halfWindow + service := by
  rw [max_eq_left (by linarith : halfWindow + service ≤ 2*halfWindow),
      max_eq_left (by linarith : halfWindow + service + setup ≤ 2*halfWindow)]
  exact ⟨rfl, by linarith⟩

end Transport

section Boundaries

/-- One extra write and one cold read of the handoff tensor, over all eligible sites. -/
def handoffBytes (sites ranks rows wordBytes : ℕ) : ℕ := sites * ranks * 2 * rows * 2560 * wordBytes

theorem trunk_boundaries : (36 + 12 : ℕ) + 48 = 96 := by decide

/-- One standalone communication grid per boundary per participating device. -/
theorem peer_launch_saving (common ranks : ℕ) :
    (common + 96*ranks) - common = 96*ranks ∧ 96*2 = (192 : ℕ) ∧
    96*4 = (384 : ℕ) := by omega

/-- Producer → peer → consumer has two grid completion edges, adjacent grids one.
This counts only the net eliminated peer-grid drain on each device. -/
theorem grid_drain_saving (ranks : ℕ) :
    96*ranks*2 - 96*ranks = 96*ranks := by omega

theorem hbm_round_trip_factor (ranks rows wordBytes : ℕ) :
    handoffBytes 96 ranks rows wordBytes = 491520 * ranks * rows * wordBytes := by
  unfold handoffBytes
  ring

theorem tp2_fp32_handoff :
    [1, 8, 16].map (fun m => handoffBytes 96 2 m 4) = [3932160, 31457280, 62914560] := by
  decide

theorem tp4_fp32_handoff :
    [1, 8, 16].map (fun m => handoffBytes 96 4 m 4) = [7864320, 62914560, 125829120] := by
  decide

/-- A fallback site keeps its grid and handoff. Width and element size stay explicit. -/
theorem fallback_ledger (fallback ranks rows bytes : ℕ) (h : fallback ≤ 96) :
    handoffBytes (96-fallback) ranks rows bytes + handoffBytes fallback ranks rows bytes =
      handoffBytes 96 ranks rows bytes := by
  unfold handoffBytes
  rw [← Nat.add_mul, ← Nat.add_mul, ← Nat.add_mul, ← Nat.add_mul, ← Nat.add_mul,
      Nat.sub_add_cancel h]

end Boundaries

section Shadow

/-- Finite logits, global token ID ascending on ties. The returned word is looked up by ID. -/
def Dominates (score : ℕ → ℝ) (i j : ℕ) : Prop :=
  score j ≤ score i ∧ (score j = score i → i ≤ j)

/-- Predicate asserting `i` is the canonical tie-broken argmax over `rows`. -/ def Winner (score : ℕ → ℝ) (rows : Finset ℕ) (i : ℕ) : Prop :=
  i ∈ rows ∧ ∀ j ∈ rows, Dominates score i j

open scoped Classical in
/-- Rows whose certified upper bound reaches or exceeds the threshold `cut`. -/ noncomputable def survivors (rows : Finset ℕ) (ub cut : ℕ → ℝ) : Finset ℕ :=
  rows.filter fun i => cut i ≤ ub i

private lemma screen_winner_iff (rows : Finset ℕ) (score ub cut : ℕ → ℝ)
    (bound : ∀ i ∈ rows, score i ≤ ub i)
    (seed : ∀ i ∈ rows, ∃ s ∈ rows, cut i ≤ score s ∧ cut s ≤ score s) (w : ℕ) :
    Winner score (survivors rows ub cut) w ↔ Winner score rows w := by
  classical
  simp only [Winner, survivors, mem_filter]
  constructor
  · intro ⟨⟨hw, _⟩, best⟩
    refine ⟨hw, fun j hj => ?_⟩
    by_cases keep : cut j ≤ ub j
    · exact best j ⟨hj, keep⟩
    obtain ⟨s, hs, hc, hself⟩ := seed j hj
    have hlt := (bound j hj).trans_lt (lt_of_not_ge keep)
    have hsw := (best s ⟨hs, hself.trans (bound s hs)⟩).1
    exact ⟨by linarith, fun he => by linarith⟩
  · intro ⟨hw, best⟩
    obtain ⟨s, hs, hc, _⟩ := seed w hw
    exact ⟨⟨hw, hc.trans ((best s hs).1.trans (bound w hw))⟩, fun j hj => best j hj.1⟩

theorem local_seed_argmax (rows : Finset ℕ) (score ub tau : ℕ → ℝ) (rank : ℕ → ℕ)
    (bound : ∀ i ∈ rows, score i ≤ ub i)
    (seed : ∀ i ∈ rows, ∃ s ∈ rows, rank s = rank i ∧ tau (rank i) ≤ score s) (w : ℕ) :
    Winner score (survivors rows ub (tau ∘ rank)) w ↔ Winner score rows w := by
  apply screen_winner_iff _ _ _ _ bound
  intro i hi
  obtain ⟨s, hs, hr, ht⟩ := seed i hi
  exact ⟨s, hs, ht, by simpa [Function.comp, hr] using ht⟩

/-- Compare the winner of the 8-byte local records to global-seed Pass 2, including ties. -/
theorem one_gather_same_native_record {W : Type*} (rows ranks : Finset ℕ)
    (nonempty : ranks.Nonempty) (score ub tau : ℕ → ℝ) (rank pick : ℕ → ℕ) (word : ℕ → W)
    (cover : ∀ i ∈ rows, rank i ∈ ranks) (bound : ∀ i ∈ rows, score i ≤ ub i)
    (seed : ∀ r ∈ ranks, ∃ s ∈ rows, rank s = r ∧ tau r ≤ score s)
    (localBest : ∀ r ∈ ranks, Winner score (survivors (rows.filter (fun i => rank i = r))
      ub (tau ∘ rank)) (pick r)) {u v : ℕ} (one : Winner score (ranks.image pick) u)
    (two : Winner score (survivors rows ub (fun _ => ranks.sup' nonempty tau)) v) :
    (u, word u) = (v, word v) := by
  classical
  have full r (hr : r ∈ ranks) : Winner score (rows.filter (fun i => rank i = r)) (pick r) := by
    apply (local_seed_argmax _ _ _ _ _ (fun i hi => bound i (mem_filter.mp hi).1) ?_ _).mp
      (localBest r hr)
    intro i hi
    obtain ⟨s, hs, he, ht⟩ := seed r hr
    rw [(mem_filter.mp hi).2]
    exact ⟨s, mem_filter.mpr ⟨hs, he⟩, he, ht⟩
  obtain ⟨r, hr, hmax⟩ := exists_mem_eq_sup' nonempty tau
  obtain ⟨s, hs, _, hseed⟩ := seed r hr
  have hv := (screen_winner_iff rows score ub _ bound
    (fun _ _ => ⟨s, hs, hmax ▸ hseed, hmax ▸ hseed⟩) v).mp two
  obtain ⟨k, hk, hku⟩ := mem_image.mp one.1
  have hu := (mem_filter.mp (full k hk).1).1
  rw [hku] at hu
  have hrv := cover v hv.1
  have h1 := (full (rank v) hrv).2 v (mem_filter.mpr ⟨hv.1, rfl⟩)
  have h2 := one.2 _ (mem_image_of_mem _ hrv)
  have h3 := hv.2 u hu
  have he := le_antisymm (h1.1.trans h2.1) h3.1
  have hp := le_antisymm h2.1 (he ▸ h1.1)
  have huv := le_antisymm ((h2.2 hp).trans (h1.2 (he.trans hp.symm))) (h3.2 he.symm)
  rw [huv]

/-- Delta counts exactly the half-open band [local seed, global seed). -/
theorem excess_survivor_band (rows : Finset ℕ) (ub : ℕ → ℝ) {lo hi : ℝ} (h : lo ≤ hi) :
    (survivors rows ub (fun _ => lo)).card - (survivors rows ub (fun _ => hi)).card =
      (rows.filter (fun i => lo ≤ ub i ∧ ub i < hi)).card := by
  classical
  have sub : survivors rows ub (fun _ => hi) ⊆ survivors rows ub (fun _ => lo) := by
    intro i hi
    exact mem_filter.mpr ⟨(mem_filter.mp hi).1, h.trans (mem_filter.mp hi).2⟩
  rw [← card_sdiff_of_subset sub]
  congr 1
  ext i
  simp [survivors]
  tauto

/-- Equal baseline row counts on all ranks. The most-loaded rank pays exactly the
largest excess, even when the seed winner changes between hops. -/
theorem one_sync_break_even (ranks : Finset ℕ) (live : ranks.Nonempty) (excess : ℕ → ℕ)
    (baseRows : ℕ) (fixed cost rtt launch : ℝ) :
    fixed + cost * (↑(ranks.sup (fun r => baseRows + excess r) : ℕ) : ℝ) <
      fixed + cost * baseRows + rtt + launch ↔
    cost * (↑(ranks.sup excess : ℕ) : ℝ) < rtt + launch := by
  have balance : ranks.sup (fun r => baseRows + excess r) = baseRows + ranks.sup excess := by
    apply le_antisymm
    · exact Finset.sup_le fun _ hr => Nat.add_le_add_left (le_sup (f := excess) hr) baseRows
    · obtain ⟨r, hr, he⟩ := exists_mem_eq_sup ranks live excess
      rw [he]
      exact le_sup (f := fun i => baseRows + excess i) hr
  rw [balance, Nat.cast_add, mul_add]
  constructor <;> intro h <;> linarith

theorem draft_hop_syncs : (15*2 : ℕ) = 30 ∧ 15*1 = (15 : ℕ) ∧
    15*4 = (60 : ℕ) ∧ 15*3 = (45 : ℕ) ∧ 4+4 = (8 : ℕ) := by decide

theorem grouped_residual_radius {G : ℕ} (r a : Fin G → ℝ) :
    ∑ g, r g * a g ≤ Real.sqrt (∑ g, r g ^ 2) * Real.sqrt (∑ g, a g ^ 2) :=
  Real.sum_mul_le_sqrt_mul_sqrt univ r a

/-- On an arbitrary schedule the row-time difference compares the two rank maxima. -/
theorem unbalanced_break_even (ranks : Finset ℕ) (globalRows delta : ℕ → ℕ)
    (cost rtt launch : ℝ) :
    cost * (↑(ranks.sup (fun r => globalRows r + delta r) : ℕ) : ℝ) <
      cost * (↑(ranks.sup globalRows : ℕ) : ℝ) + rtt + launch ↔
    cost * ((↑(ranks.sup (fun r => globalRows r + delta r) : ℕ) : ℝ) -
      (↑(ranks.sup globalRows : ℕ) : ℝ)) < rtt + launch := by
  constructor <;> intro h <;> linarith

end Shadow

section Obstructions

/-- Integer slice of binary32 round-to-nearest-even on |x| ≤ 2^25. Above 2^24
the spacing is two, and an odd integer ties between adjacent even integers. -/
private def roundInteger32 (x : ℤ) : ℤ :=
  if x.natAbs ≤ 2^24 then x else 4 * ((x + 1) / 4) + (if x % 4 = 2 then 2 else 0)

/-- Encode an exactly representable integer in the witness range as sign/exponent/fraction. -/
private def integerWord (x : ℤ) : ℕ :=
  if x = 0 then 0 else
    let k := x.natAbs.log2
    let significand := x.natAbs * 2^23 / 2^k
    (if x < 0 then 2^31 else 0) + (127+k)*2^23 + (significand-2^23)

theorem arrival_order_changes_word :
    let add := fun a b : ℤ => roundInteger32 (a+b)
    integerWord ([1, -(2^24 : ℤ), 0].foldl add (2^24)) = 0x00000000 ∧
    integerWord ([-(2^24 : ℤ), 1, 0].foldl add (2^24)) = 0x3f800000 := by decide

/-- Both peers run their waiter first. A waiter exits on remote publication only;
a pending publisher enters only a free slot. Neither transition is enabled. -/
theorem oversubscribed_peer_deadlock :
    let capacity := fun _ : Bool => 1
    let waiting := fun _ : Bool => 1
    let published := fun _ : Bool => False
    (∀ r, capacity r < waiting r + 1) ∧
      ¬ ∃ r, waiting r < capacity r ∨ published (!r) := by decide

/-- Arbitrarily many tied rows on a losing shard; every upper bound is exact. -/
theorem flat_losing_shard (n : ℕ) :
    (survivors (range n) (fun _ => 0) (fun _ => 0)).card = n ∧
    (survivors (range n) (fun _ => 0) (fun _ => 1)).card = 0 := by
  classical
  simp [survivors]

theorem flat_margin_two_sync_wins :
    (1 : ℚ)/4 * max 1 0 + 8 + 2 < (1 : ℚ)/4 * max 1 4096 := by norm_num

theorem excess_max_can_overprice :
    max (100+0) (0+40) - max 100 0 = (0 : ℕ) ∧ max 0 40 = (40 : ℕ) := by decide

/-- A nonzero layer-1 per-layer embedding changes the input to a nonlinear consumer. -/
theorem ple_intervening_update : ((1+2 : ℝ)^2 ≠ 1^2) ∧ ((1+2 : ℝ)^2 ≠ 1^2+2) := by
  norm_num

/-- Same first channel, different unseen second channel. Positive epsilon keeps both
denominators defined. No function of the first channel alone returns both RMS outputs. -/
theorem rmsnorm_needs_other_tile :
    ¬ ∃ f : ℝ → ℝ, f 1 = 1 / Real.sqrt ((1^2 + 1^2)/2 + 1) ∧
      f 1 = 1 / Real.sqrt ((1^2 + 3^2)/2 + 1) := by
  rintro ⟨f, h₁, h₂⟩
  have he := h₁.symm.trans h₂
  norm_num at he

end Obstructions

end MLResearch.QFNZeroULPFusedPeerPushAndSingleSyncShadow
