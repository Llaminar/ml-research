/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Data.Finset.Sort
import Mathlib.Data.List.Sort

/-!
# Sharded bounded selection and resident query-panel accounting
-/

namespace MLResearch.QSATiledDeepSelect

/-- Unsigned priority word, with signed zero already canonicalized by the producer. -/
def priority (bits id : ℕ) : ℕ := bits * 2^32 + (2^32-1-id)

/-- Sorting valid packed words implements the native tie rule. -/
theorem priority_lt {a b i j : ℕ} (hi : i < 2^32) (hj : j < 2^32) :
    priority a i < priority b j ↔ a < b ∨ (a = b ∧ j < i) := by
  unfold priority
  omega

private theorem take_merge_aux {α : Type*} (cmp : α → α → Bool) (k : ℕ)
    (xs ys : List α) (p q : ℕ) (hp : k ≤ p) (hq : k ≤ q) :
    (((xs.take p).merge (ys.take q) cmp).take k) = (xs.merge ys cmp).take k := by
  induction k generalizing xs ys p q with
  | zero => simp
  | succ k ih =>
    cases p with
    | zero => omega
    | succ p =>
      cases q with
      | zero => omega
      | succ q =>
        cases xs with
        | nil => simp [List.take_take, Nat.min_eq_left hq]
        | cons x xs =>
          cases ys with
          | nil => simp [List.take_take]; omega
          | cons y ys =>
            by_cases hc : cmp x y = true
            · simpa only [List.take_succ_cons, List.merge.eq_3, hc, ite_true,
                List.cons.injEq, true_and] using
                ih xs (y::ys) p (q+1) (by omega) (by omega)
            · simpa only [List.take_succ_cons, List.merge.eq_3, hc, Bool.false_eq_true, ite_false,
                List.cons.injEq, true_and] using
                ih (x::xs) ys (p+1) q (by omega) (by omega)

/-- A merge node may truncate both ranked children before performing its exact top-K merge. -/
theorem sharded_topk {α : Type*} (cmp : α → α → Bool) (k : ℕ) (xs ys : List α) :
    (((xs.take k).merge (ys.take k) cmp).take k) = (xs.merge ys cmp).take k :=
  take_merge_aux cmp k xs ys k k le_rfl le_rfl

/-- The global top-K state after consuming each new ranked run. -/
def stream {α : Type*} (cmp : α → α → Bool) (k : ℕ) (xs : List α)
    (runs : List (List α)) : List α :=
  runs.foldl (fun old new => ((old.take k).merge (new.take k) cmp).take k) xs

/-- Repeated bounded compaction produces the same prefix as merging all ranked runs. -/
theorem streaming_topk {α : Type*} (cmp : α → α → Bool) (k : ℕ)
    (xs : List α) (runs : List (List α)) :
    stream cmp k (xs.take k) runs = (runs.foldl (fun a b => a.merge b cmp) xs).take k := by
  induction runs generalizing xs with
  | nil => rfl
  | cons r rs ih =>
    change stream cmp k ((((xs.take k).take k).merge (r.take k) cmp).take k) rs = _
    rw [List.take_take, Nat.min_self, sharded_topk]
    exact ih (xs.merge r cmp)

/-- Source-level intermediate traffic removed per ranked pair by in-place consumption. -/
theorem score_bank_bytes (p : ℕ) :
    4*p + 33*(4*p) = 136*p ∧ (0 < p → 0 < 136*p) := by omega

/-- A resident key panel loaded once serves all active rows of a rectangular tile. -/
theorem tiled_key_reads (m n bytes : ℕ) :
    m*(n*bytes) = m*n*bytes ∧
    (1 < m → 0 < n → 0 < bytes → n*bytes < m*(n*bytes)) := by
  refine ⟨(Nat.mul_assoc ..).symm, ?_⟩
  intro hm hn hb
  simpa using Nat.mul_lt_mul_of_pos_right hm (Nat.mul_pos hn hb)

/-- With bounded local lists the global merge receives at most K records per shard. -/
theorem merge_payload {α : Type*} (s : Finset ℕ) (runs : ℕ → List α) (k : ℕ) :
    (∑ i ∈ s, ((runs i).take k).length) ≤ s.card*k := by
  calc
    _ ≤ ∑ _i ∈ s, k := Finset.sum_le_sum fun _ _ => by simp
    _ = _ := by simp

/-- Disjoint shards of these lengths can score a row with this maximum serial scan length. -/
theorem shard_span (rows step tail : ℕ) (ht : tail ≤ step) (hs : 1 < rows)
    (hp : 0 < step) : max step tail = step ∧ step < rows*step+tail := by
  have h := Nat.mul_lt_mul_of_pos_right hs hp
  exact ⟨max_eq_left ht, by omega⟩

/-- A causal tile sees nested pool prefixes. Loading their union once costs the longest prefix. -/
theorem panel_union (rows : Finset ℕ) (visible : ℕ → ℕ) :
    rows.biUnion (fun i => Finset.range (visible i)) = Finset.range (rows.sup visible) := by
  ext key
  simp [Finset.lt_sup_iff]

/-- Resident tiled key reads weakly improve the independent causal prefix sum. -/
theorem causal_panel_reads (rows : Finset ℕ) (visible : ℕ → ℕ) :
    (rows.biUnion (fun i => Finset.range (visible i))).card ≤ ∑ i ∈ rows, visible i := by
  rw [panel_union, Finset.card_range]
  apply Finset.sup_le
  intro i hi
  exact Finset.single_le_sum (f := visible) (fun _ _ => Nat.zero_le _) hi


/-- Arbitrary binary assignment of disjoint key ranges to merge nodes. -/
inductive Shards where
  /-- Unsorted native priority words in one worker's range. -/
  | leaf (keys : List ℕ)
  /-- Join results produced by two fixed child shards. -/
  | join (left right : Shards)

/-- All input words in range order. -/
def Shards.words : Shards → List ℕ
  | .leaf keys => keys
  | .join l r => l.words ++ r.words

/-- Descending sort for canonical finite score/ID words. -/
def ranked (xs : List ℕ) : List ℕ := xs.mergeSort (fun a b => decide (a ≥ b))

/-- Bottom-up selection keeps only the bounded list at each internal edge. -/
def Shards.select (k : ℕ) : Shards → List ℕ
  | .leaf xs => (ranked xs).take k
  | .join l r => ((l.select k).merge (r.select k) (fun a b => decide (a ≥ b))).take k

private theorem ranked_append (xs ys : List ℕ) :
    (ranked xs).merge (ranked ys) (fun a b => decide (a ≥ b)) = ranked (xs ++ ys) := by
  have hx := List.pairwise_mergeSort' (fun a b : ℕ => a ≥ b) xs
  have hy := List.pairwise_mergeSort' (fun a b : ℕ => a ≥ b) ys
  apply List.Perm.eq_of_pairwise' (r := (· ≥ ·)) (hx.merge hy) (List.pairwise_mergeSort' _ _)
  exact (List.merge_perm_append _).trans (((List.mergeSort_perm xs _).append
    (List.mergeSort_perm ys _)).trans (List.mergeSort_perm _ _).symm)

/-- Every merge topology gives the reference top-K, including undersized and empty shards. -/
theorem merge_tree_exact (tree : Shards) (k : ℕ) :
    tree.select k = (ranked tree.words).take k := by
  induction tree with
  | leaf => rfl
  | join a b ha hb => simp only [Shards.select, Shards.words, ha, hb, sharded_topk, ranked_append]

/-- Exact external record size after a merge tree has finished. -/
theorem output_size (tree : Shards) (k : ℕ) :
    (tree.select k).length = min k tree.words.length := by
  simp [merge_tree_exact, ranked]

/-- One-pass shard merge breaks even on intermediate traffic after charging both candidate transfers. -/
theorem merge_byte_budget (p records extra : ℕ) :
    8*records + 8*records + extra < 4*p + 132*p ↔ 16*records+extra < 136*p := by omega


/-- Expanding a chronological winning block into its four original logical tokens. -/
def expandBlocks : List ℕ → List ℕ
  | [] => []
  | b :: bs => [4*b, 4*b+1, 4*b+2, 4*b+3] ++ expandBlocks bs

/-- Emission appends the visible incomplete tail at its logical source offset. -/
def emit (visible : ℕ) (blocks : List ℕ) : List ℕ :=
  expandBlocks blocks ++ (List.range (visible%4)).map (fun r => 4*(visible/4)+r)

private theorem expand_length (blocks : List ℕ) : (expandBlocks blocks).length = 4*blocks.length := by
  induction blocks with
  | nil => rfl
  | cons b bs ih => simp [expandBlocks, ih]; omega

/-- The same chronological winners give the same token stream within the 2,051-token bound. -/
theorem emission_bound (v : ℕ) (blocks : List ℕ) (hk : blocks.length ≤ 512) :
    (emit v blocks).length = 4*blocks.length+v%4 ∧ (emit v blocks).length ≤ 2051 := by
  simp [emit, expand_length]
  omega

/-- M512 cold scores occupy a chunk buffer much smaller than cumulative traffic. -/
theorem score_capacity :
    512*65536*4 = 128*1024^2 ∧ 65536*128*4 = 32*1024^2 := by decide

/-- Number of compactions, including the first buffer of up to `k + slack` fresh keys. -/
def compactionCount (b k slack : ℕ) : ℕ :=
  1 + (b - (k + slack) + slack - 1) / slack

/-- Total keys processed, counting the retained winners again at each later compaction. -/
def compactedKeys (b k slack : ℕ) : ℕ :=
  b + k * (compactionCount b k slack - 1)

/-- The compactions cover all keys beyond the first `k`, with `k` winners
reprocessed for each additional (possibly partial) buffer of fresh keys. -/
theorem compaction_envelope (b k slack : ℕ) (hs : 0 < slack) (hb : k + slack ≤ b) :
    compactionCount b k slack * slack ≥ b - k ∧
      compactedKeys b k slack = b + k * ((b - (k + slack) + slack - 1) / slack) := by
  constructor
  · let n := b - (k + slack) + slack - 1
    have hn : n + 1 = b - k := by dsimp [n]; omega
    have hdiv := Nat.mod_add_div n slack
    rw [Nat.mul_comm slack (n / slack)] at hdiv
    have hrem := Nat.mod_lt n hs
    change b - k ≤ (1 + n / slack) * slack
    rw [Nat.add_mul, Nat.one_mul]
    omega
  · simp [compactedKeys, compactionCount, Nat.add_comm 1]

/-- At 65,536 blocks with 512 winners and 1,024 slack slots, even 22 times the
compacted key count is below the reads for Installed selection's 33 full passes. -/
theorem b1024_65536_work :
    compactionCount 65536 512 1024 = 64 ∧
      compactedKeys 65536 512 1024 = 97792 ∧
      compactedKeys 65536 512 1024 * 22 < 33 * 65536 := by decide

end MLResearch.QSATiledDeepSelect
