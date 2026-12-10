/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Data.Finset.Sort
import Mathlib.Data.Nat.Periodic
import Mathlib.Data.Prod.Lex

/-! # Pool ownership, exact score-word selection and peer latency in QFN decode -/

namespace MLResearch.QFNDecodePoolShardedTPIndexer

open Finset

/-! ## A. Canonical distributed selection -/

/-- Comparison bits for a finite nonnegative binary32 score, including either zero encoding. -/
def magnitude (word : ℕ) : ℕ := if word = 0x80000000 then 0 else word

/-- Increasing priority means decreasing comparison bits, then increasing original pool ID. -/
def priority (word id : ℕ) : ℕᵒᵈ ×ₗ ℕ := toLex (OrderDual.toDual (magnitude word), id)

/-- The distinct first k keys of a finite totally ordered population. -/
def best {α : Type*} [LinearOrder α] (k : ℕ) (s : Finset α) : Finset α :=
  (s.sort.take k).toFinset

variable {α : Type*} [LinearOrder α] {s u v : Finset α} {k : ℕ} {x y : α}

private lemma best_sub : best k s ⊆ s := fun _ hx =>
  (mem_sort _).mp (List.mem_of_mem_take (List.mem_toFinset.mp hx))

private lemma best_card (k : ℕ) (s : Finset α) : (best k s).card = min k s.card := by
  simp [best, List.toFinset_card_of_nodup (s.sort_nodup _).take]

private lemma separated (hx : x ∈ best k s) (hy : y ∈ s) (hout : y ∉ best k s) : x < y := by
  have split := List.take_append_drop k s.sort
  have hm := (mem_sort (· ≤ ·)).mpr hy
  rw [← split, List.mem_append] at hm
  have le := (List.pairwise_append.mp (split.symm ▸ s.pairwise_sort (· ≤ ·))).2.2
    x (List.mem_toFinset.mp hx) y (hm.resolve_left fun h => hout (List.mem_toFinset.mpr h))
  exact lt_of_le_of_ne le fun he => hout (he ▸ hx)

/-- The strict key implements the native tie rule, with both zeros comparing identically. -/
theorem canonical_order (w z i j : ℕ) :
    (priority w i < priority z j ↔
      magnitude z < magnitude w ∨ magnitude w = magnitude z ∧ i < j) ∧
    priority 0x80000000 i = priority 0 i :=
  ⟨Prod.Lex.toLex_lt_toLex, rfl⟩

/-- A global winner cannot be displaced by k better records on its own shard. -/
theorem owner_keeps (hs : s ⊆ u) (hx : x ∈ s) (win : x ∈ best k u) : x ∈ best k s := by
  by_contra miss
  have small : (best k s).card < s.card :=
    card_lt_card (Finset.ssubset_iff_of_subset best_sub |>.2 ⟨x, hx, miss⟩)
  have sub : best k s ⊆ best k u := by
    intro y hy
    by_contra h
    exact lt_asymm (separated hy hx miss) (separated win (hs (best_sub hy)) h)
  have less := card_lt_card (Finset.ssubset_iff_of_subset sub |>.2 ⟨x, win, miss⟩)
  rw [best_card] at small
  simp only [best_card] at less
  omega

private lemma stabilize (hu : u ⊆ s) (keep : best k s ⊆ u) : best k u = best k s := by
  apply (eq_of_subset_of_card_le (fun x hx => owner_keeps hu (keep hx) hx) ?_).symm
  simpa only [best_card] using min_le_min_left k (card_le_card hu)

/-- Truncating every member of any finite cover preserves the global ordered selection. -/
theorem partition_merge {ι : Type*} (ranks : Finset ι) (shard : ι → Finset α) (k : ℕ) :
    best k (ranks.biUnion fun r => best k (shard r)) = best k (ranks.biUnion shard) := by
  apply stabilize
  · intro x hx
    obtain ⟨r, hr, hw⟩ := mem_biUnion.mp hx
    exact mem_biUnion.mpr ⟨r, hr, best_sub hw⟩
  · intro x hx
    obtain ⟨r, hr, hm⟩ := mem_biUnion.mp (best_sub hx)
    exact mem_biUnion.mpr ⟨r, hr, owner_keeps (subset_biUnion_of_mem shard hr) hm hx⟩

private lemma owned_merge (s : Finset α) (ranks : Finset ℕ) (owner : α → ℕ)
    (h : ∀ x ∈ s, owner x ∈ ranks) (k : ℕ) :
    best k (ranks.biUnion fun r => best k (s.filter fun x => owner x = r)) = best k s := by
  rw [partition_merge]
  congr 1
  ext x
  simp only [mem_biUnion, mem_filter]
  exact ⟨fun ⟨_, _, hx, _⟩ => hx, fun hx => ⟨_, h x hx, hx, rfl⟩⟩

/-- Striding by global ID preserves the same k keys for a partially filled last stripe. -/
theorem strided_merge (s : Finset α) (id : α → ℕ) (k p : ℕ) (hp : 0 < p) :
    best k ((range p).biUnion fun r => best k (s.filter fun x => id x % p = r)) = best k s :=
  owned_merge s _ _ (fun _ _ => mem_range.mpr (Nat.mod_lt _ hp)) k

/-- Consecutive blocks of width b, including a short final block, give the same winners. -/
theorem contiguous_merge (s : Finset α) (id : α → ℕ) (k p b : ℕ) (hb : 0 < b)
    (cover : ∀ x ∈ s, id x < p * b) :
    best k ((range p).biUnion fun r => best k (s.filter fun x => id x / b = r)) = best k s :=
  owned_merge s _ _ (fun x hx => mem_range.mpr ((Nat.div_lt_iff_lt_mul hb).mpr (cover x hx))) k

/-- A stripe address recovers the original ID. Mapping selected keys to raw words copies every bit. -/
theorem global_id_and_word {ι : Type*} (ranks : Finset ι) (shard : ι → Finset α)
    (k p id : ℕ) (raw : ℕ → UInt32) (gid : α → ℕ) :
    id % p + p * (id / p) = id ∧
    ((best k (ranks.biUnion fun r => best k (shard r))).sort.map
      (fun x => (gid x, raw (gid x)))) =
    ((best k (ranks.biUnion shard)).sort.map (fun x => (gid x, raw (gid x)))) :=
  ⟨Nat.mod_add_div .., by rw [partition_merge]⟩

private lemma absorb (s t : Finset α) (k : ℕ) :
    best k (best k s ∪ t) = best k (s ∪ t) := by
  apply stabilize (union_subset_union best_sub Subset.rfl)
  intro x hx
  rcases mem_union.mp (best_sub hx) with h | h
  · exact mem_union_left _ (owner_keeps subset_union_left h hx)
  · exact mem_union_right _ h

/-- Binary truncate-after-union is associative, so every reduction tree yields the same keys. -/
theorem merge_associative (a b c : Finset α) (k : ℕ) :
    best k (best k (a ∪ b) ∪ c) = best k (a ∪ best k (b ∪ c)) := by
  rw [absorb, union_comm a (best k (b ∪ c)), absorb, union_comm (b ∪ c) a, union_assoc]

/-! ## B. Residue balance, concentrated winners and cutoff inflation -/

/-- Number of absolute IDs in [a,a+length) owned by residue r. -/
def stripeCount (a length p r : ℕ) : ℕ :=
  ((Ico a (a + length)).filter fun i => i % p = r).card

private lemma full_period (a p r : ℕ) (hr : r < p) : stripeCount a p p r = 1 := by
  unfold stripeCount
  rw [Nat.filter_Ico_card_eq_of_periodic _ _ _ (fun i => by simp), Nat.count_eq_card_filter_range]
  have eq : ((range p).filter fun i => i % p = r) = {r} := by
    ext i
    simp only [mem_filter, mem_range, mem_singleton]
    exact ⟨fun ⟨hi, he⟩ => (Nat.mod_eq_of_lt hi).symm.trans he,
      fun h => by subst i; exact ⟨hr, Nat.mod_eq_of_lt hr⟩⟩
  simp [eq]

private lemma full_periods (a p r q : ℕ) (hr : r < p) : stripeCount a (q * p) p r = q := by
  induction q with
  | zero => simp [stripeCount]
  | succ q ih =>
    have piece := full_period (a + q * p) p r hr
    unfold stripeCount at *
    rw [Nat.succ_mul, ← Nat.add_assoc, ← Ico_union_Ico_eq_Ico (Nat.le_add_right ..)
      (Nat.le_add_right ..), filter_union, card_union_of_disjoint]
    · omega
    · exact (Ico_disjoint_Ico_consecutive ..).mono (filter_subset ..) (filter_subset ..)

private lemma count_mono (a p r : ℕ) {m n : ℕ} (h : m ≤ n) :
    stripeCount a m p r ≤ stripeCount a n p r :=
  card_le_card (filter_subset_filter _ (Ico_subset_Ico le_rfl (Nat.add_le_add_left h a)))

/-- On every contiguous run the count is between floor and ceiling of length / p. -/
theorem run_balance (a length p r : ℕ) (hr : r < p) :
    length / p ≤ stripeCount a length p r ∧
    stripeCount a length p r ≤ length / p + (if length % p = 0 then 0 else 1) := by
  have h := Nat.div_add_mod length p
  have hm := Nat.mod_lt length (by omega : 0 < p)
  constructor
  · rw [← full_periods a p r (length / p) hr]
    exact count_mono _ _ _ (by rw [Nat.mul_comm]; omega)
  · split_ifs with hz
    · rw [Nat.add_zero, ← full_periods a p r (length / p) hr]
      exact count_mono _ _ _ (by rw [Nat.mul_comm]; omega)
    · rw [← full_periods a p r (length / p + 1) hr]
      exact count_mono _ _ _ (by rw [Nat.succ_mul, Nat.mul_comm (length / p)]; omega)

/-- The physical shards of the prefix have sizes between the two integer roundings. -/
theorem prefix_balance (i p r : ℕ) (hr : r < p) :
    let n := ((range i).filter fun x => x % p = r).card
    i / p ≤ n ∧ n ≤ i / p + (if i % p = 0 then 0 else 1) := by
  simpa [stripeCount, Nat.Ico_zero_eq_range] using run_balance 0 i p r hr

/-- Two ranks differ by at most one winner on an arbitrarily offset winning run. -/
theorem winning_run_skew (a n p r t : ℕ) (hr : r < p) (ht : t < p) :
    stripeCount a n p r ≤ stripeCount a n p t + 1 := by
  have h := (run_balance a n p r hr).2
  have l := (run_balance a n p t ht).1
  split_ifs at h <;> omega

/-- A full local top-k outside the winning block emits k useless records. Its last key has
inclusive global rank at least 2k, hence a deficit of at least k places. -/
theorem concentrated_obstruction {block : Finset α} (hs : s ⊆ u) (hk : k ≤ s.card)
    (allWin : best k u ⊆ block) (apart : Disjoint block s)
    (hne : (best k s).Nonempty) :
    Disjoint (best k u) (best k s) ∧ (best k s).card = k ∧
    2 * k ≤ (u.filter fun x => x ≤ (best k s).max' hne).card := by
  have d := apart.mono allWin (best_sub : best k s ⊆ s)
  have hc : (best k s).card = k := (best_card ..).trans (min_eq_left hk)
  refine ⟨d, hc, ?_⟩
  let last := (best k s).max' hne
  have hl : last ∈ best k s := max'_mem ..
  have sub : best k u ∪ best k s ⊆ u.filter (· ≤ last) := by
    intro x hx
    rcases mem_union.mp hx with a | b
    · exact mem_filter.mpr ⟨best_sub a,
        (separated a (hs (best_sub hl)) (fun m => disjoint_left.mp d m hl)).le⟩
    · exact mem_filter.mpr ⟨hs (best_sub b), le_max' _ _ b⟩
  have bound := card_le_card sub
  rw [card_union_of_disjoint d, hc, best_card, min_eq_left (hk.trans (card_le_card hs))] at bound
  simpa only [two_mul] using bound

/-- At equal nonzero k the local worst retained key is no better than the global worst key. -/
theorem local_cutoff (hs : s ⊆ u) (hk : k ≤ s.card)
    (hl : (best k s).Nonempty) (hg : (best k u).Nonempty) :
    (best k u).max' hg ≤ (best k s).max' hl := by
  by_cases h : best k s ⊆ best k u
  · have eq := eq_of_subset_of_card_le h (by simp [best_card, min_eq_left hk])
    exact le_max' _ _ (eq.symm ▸ (max'_mem _ hg) : (best k u).max' hg ∈ best k s)
  · obtain ⟨x, hx, miss⟩ := not_subset.mp h
    exact (separated (max'_mem _ hg) (hs (best_sub hx)) miss).le.trans (le_max' _ _ hx)

/-- Under calibrated rates the local/replicated refinement-count ratio includes the horizon tax. -/
theorem refinement_ratio (p i localRate globalRate : ℚ) (hp : 0 < p)
    (hi : 0 < i) (hg : 0 < globalRate) :
    (localRate * (i / p)) / (globalRate * i) = (localRate / globalRate) / p ∧
    (localRate * (i / p) < globalRate * i ↔ localRate < p * globalRate) := by
  constructor
  · field_simp
  · rw [← mul_div_assoc, div_lt_iff₀ hp]
    rw [mul_right_comm globalRate, mul_comm globalRate p]
    exact mul_lt_mul_iff_left₀ hi

/-- A certified upper (worse) bound on the global kth priority permits an inclusive second round. -/
theorem threshold_survivors (seed : α) (cert : Finset α) (hs : cert ⊆ s)
    (hk : k ≤ cert.card) (bound : ∀ x ∈ cert, x ≤ seed) :
    best k (s.filter (· ≤ seed)) = best k s := by
  apply stabilize (filter_subset ..)
  intro x hx
  refine mem_filter.mpr ⟨best_sub hx, ?_⟩
  by_contra! bad
  have sub : cert ⊆ best k s := by
    intro y hy
    by_contra h
    exact (not_lt_of_ge (bound y hy)) (bad.trans (separated hx (hs hy) h))
  have eq := eq_of_subset_of_card_le sub ((best_card k s).le.trans ((min_le_left ..).trans hk))
  exact (not_lt_of_ge (bound x (eq ▸ hx))) bad

/-! ## C. Capacity and crossover in an explicit serial peer-exchange model -/

/-- Persistent bytes in the two index-key banks for n local pools across twelve layers. -/
def bankBytes (n : ℕ) : ℕ := 12 * (136 * n + 512 * n)

/-- Equal-size shards divide the entire replicated per-rank allocation by p exactly. -/
theorem storage_factor (p n : ℕ) (hp : 0 < p) :
    bankBytes (p * n) / p = bankBytes n ∧ bankBytes n = 12 * 648 * n := by
  have eq : bankBytes (p * n) = p * bankBytes n := by unfold bankBytes; ring
  exact ⟨by rw [eq, Nat.mul_div_cancel_left _ hp], by unfold bankBytes; ring⟩

/-- Exact TP4 savings in bytes at 262144 and 1048576 tokens and per-layer Q8 capacity checks. -/
theorem mi50_byte_receipts :
    bankBytes 65536 - bankBytes 16384 = 382205952 ∧
    bankBytes 262144 - bankBytes 65536 = 1528823808 ∧
    136 * 16384 = 2228224 ∧ 136 * 32768 = 4456448 ∧
    4 * (8388608 / 136) = (246720 : ℕ) ∧ 16 * (8388608 / 136) = (986880 : ℕ) := by
  decide

/-- For i complete pools the largest stripe fits exactly up to the aligned token bound. -/
theorem l2_residency (i p cap : ℕ) (hp : 0 < p) :
    136 * ((i + p - 1) / p) ≤ cap ↔ 4 * i ≤ 4 * p * (cap / 136) := by
  rw [Nat.mul_comm 136, ← Nat.le_div_iff_mul_le (by decide : 0 < 136),
    ← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hp, Nat.succ_mul, Nat.mul_comm (cap / 136),
    Nat.mul_assoc]
  omega

/-- Candidate packing is one uint32 ID and one binary32 word per row and per winner. -/
theorem mtp_payload (m : ℕ) :
    m * 512 * (4 + 4) = 4096 * m ∧
    8 * 512 * 8 = (32768 : ℕ) ∧ 16 * 512 * 8 = (65536 : ℕ) := by
  constructor
  · ring
  · decide

/-- Per-layer, critical-rank time with a serialized all-peer payload, in consistent units. -/
def oneRound (compute latency merge bw : ℚ) (m p k : ℕ) : ℚ :=
  compute + latency + (m * (p - 1) * (8 * k) : ℕ) / bw + merge

/-- One round wins precisely when its local compute margin pays startup, wire and merge. -/
theorem peer_crossover (rep shard latency merge bw : ℚ) (m p k : ℕ) :
    oneRound shard latency merge bw m p k < rep ↔
    latency + (m * (p - 1) * (8 * k) : ℕ) / bw + merge < rep - shard := by
  unfold oneRound
  constructor <;> intro h <;> linarith

/-- The exact open crossover in tokens for an affine local-time fit with a positive saved slope. -/
theorem affine_horizon (base slope n p overhead : ℚ) (h : 0 < slope * (1 - 1/p)) :
    base + slope * (n / p) + overhead < base + slope * n ↔
    overhead / (slope * (1 - 1/p)) < n := by
  rw [div_lt_iff₀ h]
  have eq : n * (slope * (1 - 1 / p)) = slope * n - slope * (n / p) := by ring
  rw [eq]
  constructor <;> intro h' <;> linarith

/-- Two rounds win exactly when saved refinement and wire pay the extra exchange and seed work. -/
theorem two_round_crossover (common latency alphaLocal alphaSeed pools cost wireOne wireTwo
    seedWork : ℚ) :
    common + 2 * latency + alphaSeed * pools * cost + wireTwo + seedWork <
      common + latency + alphaLocal * pools * cost + wireOne ↔
    latency + seedWork < (alphaLocal - alphaSeed) * pools * cost + (wireOne - wireTwo) := by
  constructor <;> intro h <;> linarith

/-! ## D. Synchronized critical path and information loss -/

/-- At or below the startup-only boundary a positive wire/merge cost makes sharding strictly slower. -/
theorem short_context_no_go (fixed scan p latency extra : ℚ)
    (h : (1 - 1/p) * scan ≤ latency) (he : 0 < extra) :
    fixed + scan < fixed + scan / p + latency + extra := by
  have eq : (1 - 1/p) * scan = scan - scan / p := by ring
  linarith

/-- The first time at which every rank has finished equals the maximum rank time. -/
theorem synchronized_finish {ι : Type*} (ranks : Finset ι) (h : ranks.Nonempty) (time : ι → ℚ) :
    IsLeast {t | ∀ r ∈ ranks, time r ≤ t} (ranks.sup' h time) :=
  ⟨fun _ hr => le_sup' time hr, fun _ ht => sup'_le h time ht⟩

/-- A strict imbalance makes total work strictly smaller than p copies of the bottleneck work. -/
theorem straggler_loss {ι : Type*} (ranks : Finset ι) (h : ranks.Nonempty) (load : ι → ℚ)
    (skew : ∃ r ∈ ranks, load r < ranks.sup' h load) :
    ∑ r ∈ ranks, load r < ranks.card * ranks.sup' h load := by
  simpa using sum_lt_sum (fun r hr => le_sup' load hr) skew

/-- For uniform refinement cost, speedup is serial work / worst rank and efficiency divides by p. -/
theorem refine_efficiency (serial worst p cost : ℚ) (hw : 0 < worst) (hc : 0 < cost)
    (hp : 0 < p) :
    (serial * cost) / (worst * cost) = serial / worst ∧
    (serial * cost) / (worst * cost) / p = serial / (p * worst) := by
  constructor <;> field_simp

/-- On tied words the winner flips from ID 1 to ID 512 when the second block uses its local ID 0. -/
theorem aliased_tie :
    min (priority 0 1) (priority 0x80000000 512) = priority 0 1 ∧
    min (priority 0 1) (priority 0x80000000 0) = priority 0x80000000 0 ∧
    priority 0 1 ≠ priority 0x80000000 0 := by
  decide

/-- No union of a capped local message and other owners can recover more local winners than the cap. -/
theorem under_k_loss (winners owner sent other : Finset α) (cap : ℕ)
    (many : cap < (winners ∩ owner).card) (budget : sent.card ≤ cap)
    (uniqueOwner : Disjoint owner other) :
    ¬ winners ⊆ sent ∪ other := by
  intro recover
  have sub : winners ∩ owner ⊆ sent := by
    intro x hx
    obtain ⟨win, own⟩ := mem_inter.mp hx
    exact (mem_union.mp (recover win)).resolve_right (disjoint_left.mp uniqueOwner own)
  exact (not_lt_of_ge ((card_le_card sub).trans budget)) many

/-- A run of 512 winners from ID 255 touches the first 512-wide TP4 block in exactly 257 places. -/
theorem lost_257th (sent other : Finset ℕ) (h : sent.card ≤ 256)
    (uniqueOwner : Disjoint (Ico 0 512) other) :
    (Ico 255 767 : Finset ℕ).card = 512 ∧
    ¬ Ico 255 767 ⊆ sent ∪ other := by
  refine ⟨by simp, under_k_loss _ (Ico 0 512) _ _ 256 ?_ h uniqueOwner⟩
  rw [Ico_inter_Ico, Nat.card_Ico]
  decide

end MLResearch.QFNDecodePoolShardedTPIndexer
