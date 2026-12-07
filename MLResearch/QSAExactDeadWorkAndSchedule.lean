/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Data.List.Sort
import Mathlib.Data.Prod.Lex
import Mathlib.Analysis.Real.Sqrt

/-!
# Exact work elimination and scheduling for Qwen sparse attention

The all-live branch at `llaminar@b175b9e5` uses only the active KV length and capacity.
For a single CPU query row (`M = 1`), pool shards compute independent scores. On the GPU,
sibling query heads share KV loads and preserve each head's token order. The ranked
selector and per-head arithmetic are parameters of the model.

The cost theorems count operations and bytes. The last section decodes binary32 words
and proves rounding results for two changes to the order of operations.
-/

namespace MLResearch.QSAExactDeadWorkAndSchedule

section IndexQuery

variable {Q : Type*}

/-- Active KV length at offset `r` of a chunk starting at position `p`. -/
def activeKV (p r : ℕ) : ℕ := p + r + 1

/-- Select every live token up to capacity, and call the ranked selector above capacity. -/
def selectTokens (K v : ℕ) (sel : Q → ℕ → Finset ℕ) (q : Q) (row : ℕ) : Finset ℕ :=
  if v ≤ K then Finset.range v else sel q row

/-- The all-live branch returns exactly the canonical token set for any index query. -/
theorem select_allLive_eq_range {K v : ℕ} (hv : v ≤ K) (sel : Q → ℕ → Finset ℕ)
    (q : Q) (row : ℕ) : selectTokens K v sel q row = Finset.range v := ite_eq_left hv

/-- Number of initial rows in a chunk whose KV length fits in the capacity. -/
def deadIndexRows (p n K : ℕ) : ℕ := min n (K - p)

/-- The dead prefix consists of exactly the in-chunk rows on the all-live branch. -/
theorem lt_deadIndexRows_iff (p n K r : ℕ) :
    r < deadIndexRows p n K ↔ r < n ∧ activeKV p r ≤ K := by
  unfold deadIndexRows activeKV
  omega

/-- On every dead row, using the computed query or a replacement gives the same selection. -/
theorem chunk_dead_rows_exact {p n K r : ℕ} (hr : r < deadIndexRows p n K)
    (sel : Q → ℕ → Finset ℕ) (computed skipped : Q) :
    selectTokens K (activeKV p r) sel computed r = selectTokens K (activeKV p r) sel skipped r := by
  simp [select_allLive_eq_range ((lt_deadIndexRows_iff ..).1 hr).2]

/-- Projection FLOPs saved at hidden width `H`. -/
def deadIndexQFlops (H p n K : ℕ) : ℕ := 1024 * H * deadIndexRows p n K

/-- Index-query buffer bytes saved. -/
def deadIndexQBytes (p n K : ℕ) : ℕ := 6144 * deadIndexRows p n K

/-- Index preparation operations saved. -/
def deadIndexPrepOps (p n K : ℕ) : ℕ := 2812 * deadIndexRows p n K

/-- Full-chunk costs decompose into the remaining ranked-row costs and the three savings. -/
theorem deadIndex_costs_exact (H p n K : ℕ) :
    let ranked := n - deadIndexRows p n K
    1024 * H * n = 1024 * H * ranked + deadIndexQFlops H p n K ∧
    6144 * n = 6144 * ranked + deadIndexQBytes p n K ∧
    2812 * n = 2812 * ranked + deadIndexPrepOps p n K := by
  have h : n - deadIndexRows p n K + deadIndexRows p n K = n :=
    Nat.sub_add_cancel (min_le_left ..)
  simp only [deadIndexQFlops, deadIndexQBytes, deadIndexPrepOps, ← Nat.mul_add, h, and_self]

/-- A nonempty chunk starting below capacity saves at least one row. -/
theorem deadIndexRows_pos_of_lt {p n K : ℕ} (hn : 0 < n) (hp : p < K) :
    0 < deadIndexRows p n K := (lt_deadIndexRows_iff ..).2 ⟨hn, by unfold activeKV; omega⟩

/-- All three savings are positive when the hidden width and the dead prefix are positive. -/
theorem deadIndex_savings_pos {H p n K : ℕ} (hH : 0 < H) (hn : 0 < n) (hp : p < K) :
    0 < deadIndexQFlops H p n K ∧ 0 < deadIndexQBytes p n K ∧ 0 < deadIndexPrepOps p n K := by
  have hd := deadIndexRows_pos_of_lt hn hp
  unfold deadIndexQFlops deadIndexQBytes deadIndexPrepOps
  exact ⟨by positivity, by positivity, by positivity⟩

/-- Exact early-prefill costs and the three dead rows in the chunk crossing capacity 2051. -/
theorem qfn_deadIndex :
    deadIndexRows 0 2051 2051 = 2051 ∧ deadIndexQFlops 2560 0 2051 2051 = 5376573440 ∧
    deadIndexQBytes 0 2051 2051 = 12601344 ∧ deadIndexPrepOps 0 2051 2051 = 5767412 ∧
    deadIndexRows 2048 64 2051 = 3 := by decide

end IndexQuery

section Sharding

/-- Independent scoring on any contiguous partition recovers the serial vector in order. -/
theorem shard_scores_eq {Score : Type*} (scoreFn : ℕ → Score) {B : ℕ}
    (shards : List (List ℕ)) (partition : shards.flatten = List.range B) :
    (shards.map (List.map scoreFn)).flatten = (List.range B).map scoreFn := by
  rw [← partition, List.map_flatten]

/-- Pool priority orders the score descending and the ID ascending. -/
abbrev Pool (Score : Type*) := Scoreᵒᵈ ×ₗ ℕ

/-- An entry in the canonical pool order. -/
def pool {Score : Type*} (score : Score) (id : ℕ) : Pool Score :=
  toLex (OrderDual.toDual score, id)

/-- Strict priority prefers a larger score and resolves an exact tie by smaller ID. -/
theorem pool_lt_iff {Score : Type*} [LinearOrder Score] (a b : Score) (i j : ℕ) :
    pool a i < pool b j ↔ b < a ∨ a = b ∧ i < j := Prod.Lex.toLex_lt_toLex

variable {Score : Type*} [LinearOrder Score]

/-- Merge two optional winners, treating an empty shard as the identity. -/
def mergeBest : Option (Pool Score) → Option (Pool Score) → Option (Pool Score)
  | none, y => y
  | x, none => x
  | some a, some b => some (min a b)

/-- Winner merging is associative, including empty shards. -/
theorem mergeBest_assoc (x y z : Option (Pool Score)) :
    mergeBest (mergeBest x y) z = mergeBest x (mergeBest y z) := by
  cases x <;> cases y <;> cases z <;> simp [mergeBest, min_assoc]

/-- Repeating a winner gives the same winner. -/
theorem mergeBest_idem (x : Option (Pool Score)) : mergeBest x x = x := by
  cases x <;> simp [mergeBest]

/-- Shard completion order cannot change the two-way winner. -/
theorem mergeBest_comm (x y : Option (Pool Score)) : mergeBest x y = mergeBest y x := by
  cases x <;> cases y <;> simp [mergeBest, min_comm]

/-- Scan a list of scored pools left to right from an optional incumbent. -/
def scanBest (xs : List (Pool Score)) (acc : Option (Pool Score) := none) : Option (Pool Score) :=
  xs.foldl (fun a x => mergeBest a (some x)) acc

/-- An incumbent can be merged before or after a shard scan. -/
private theorem scanBest_merge (xs : List (Pool Score)) (a b : Option (Pool Score)) :
    scanBest xs (mergeBest a b) = mergeBest a (scanBest xs b) := by
  induction xs generalizing b with
  | nil => rfl
  | cons x xs ih =>
    change scanBest xs (mergeBest (mergeBest a b) (some x)) = _
    rw [mergeBest_assoc, ih]
    rfl

/-- Folding shard winners reproduces the exact sequential scan from any incumbent. -/
theorem shard_winners_eq (shards : List (List (Pool Score))) (acc : Option (Pool Score)) :
    (shards.map (fun xs => scanBest xs)).foldl mergeBest acc = scanBest shards.flatten acc := by
  induction shards generalizing acc with
  | nil => rfl
  | cons xs shards ih =>
    simp only [List.map_cons, List.foldl_cons, List.flatten_cons, ih]
    have h : mergeBest acc none = acc := by cases acc <;> rfl
    rw [← scanBest_merge, h]
    simp [scanBest]

/-- A merge prefix only inspects that many entries of each input, even with repeated keys. -/
private theorem take_merge_prefix {α : Type*} (cmp : α → α → Bool) (k i j : ℕ)
    (hi : k ≤ i) (hj : k ≤ j) (xs ys : List α) :
    ((xs.take i).merge (ys.take j) cmp).take k = (xs.merge ys cmp).take k := by
  induction k generalizing i j xs ys with
  | zero => simp
  | succ k ih =>
    cases i with
    | zero => omega
    | succ i =>
      cases j with
      | zero => omega
      | succ j =>
        cases xs with
        | nil => simp [List.take_take, min_eq_left hj]
        | cons a xs =>
          cases ys with
          | nil => simp only [List.take_nil, List.merge_right, List.take_take, min_eq_left hi]
          | cons b ys =>
            by_cases hab : cmp a b
            · simp only [List.take_succ_cons, List.cons_merge_cons_pos _ _ _ hab, List.cons.injEq,
                true_and]
              exact ih i (j + 1) (by omega) (by omega) xs (b :: ys)
            · simp only [List.take_succ_cons, List.cons_merge_cons_neg _ _ _ hab, List.cons.injEq,
                true_and]
              exact ih (i + 1) j (by omega) (by omega) (a :: xs) ys

/-- Sort by canonical pool priority and take up to `k` entries. -/
def topPools (k : ℕ) (xs : List (Pool Score)) : List (Pool Score) :=
  (xs.mergeSort (· ≤ ·)).take k

/-- Merge two sorted shard summaries and retain the first `k` entries. -/
def mergeTopK (k : ℕ) (xs ys : List (Pool Score)) : List (Pool Score) :=
  (xs.merge ys (· ≤ ·)).take k

/-- Two sorted top-`k` summaries suffice for the exact top-`k` of the concatenation. -/
theorem topPools_append (k : ℕ) (xs ys : List (Pool Score)) :
    topPools k (xs ++ ys) = mergeTopK k (topPools k xs) (topPools k ys) := by
  let r : Pool Score → Pool Score → Prop := (· ≤ ·)
  have hx := List.pairwise_mergeSort' r xs
  have hy := List.pairwise_mergeSort' r ys
  have heq := List.Perm.eq_of_pairwise' (List.pairwise_mergeSort' r (xs ++ ys)) (hx.merge hy)
    ((List.mergeSort_perm _ _).trans
      ((List.Perm.trans (List.merge_perm_append _) ((List.mergeSort_perm xs _).append
        (List.mergeSort_perm ys _))).symm))
  unfold topPools mergeTopK
  rw [heq]
  exact (take_merge_prefix _ k k k le_rfl le_rfl _ _).symm

/-- Sorting concatenated shard top-`k` lists gives exactly the serial top-`k` list. -/
theorem shard_topK_eq (k : ℕ) (shards : List (List (Pool Score))) :
    topPools k (shards.map (topPools k)).flatten = topPools k shards.flatten := by
  have idem (xs : List (Pool Score)) : topPools k (topPools k xs) = topPools k xs := by
    unfold topPools
    rw [List.mergeSort_eq_self _ (List.pairwise_mergeSort' _ xs).take, List.take_take, min_self]
  induction shards with
  | nil => rfl
  | cons xs shards ih =>
    simp only [List.map_cons, List.flatten_cons, topPools_append, idem, ih]

/-- Even an arbitrary permutation of the pools across workers preserves both the winner
and the complete ordered top-`k` list. -/
theorem shard_reductions_eq_of_perm (k : ℕ) (shards : List (List (Pool Score)))
    (serial : List (Pool Score)) (partition : shards.flatten.Perm serial) :
    (shards.map (fun xs => scanBest xs)).foldl mergeBest none = scanBest serial ∧
    topPools k (shards.map (topPools k)).flatten = topPools k serial := by
  rw [shard_winners_eq, shard_topK_eq]
  constructor
  · apply partition.foldl_eq'
    intro x _ y _ z
    simp only [mergeBest_assoc]
    rw [mergeBest_comm (some x) (some y)]
  · apply congrArg (List.take k)
    apply List.Perm.eq_of_pairwise' (List.pairwise_mergeSort' _ _) (List.pairwise_mergeSort' _ _)
    exact (List.mergeSort_perm _ _).trans (partition.trans (List.mergeSort_perm _ _).symm)

/-- Ceiling pool count per worker for a balanced partition. -/
def shardWork (B P : ℕ) : ℕ := (B + P - 1) / P

/-- With a positive worker count, the ceiling load never exceeds the entire scan. -/
theorem shardWork_le_total (B P : ℕ) (hP : 1 ≤ P) : shardWork B P ≤ B := by
  apply Nat.le_of_lt_succ
  apply (Nat.div_lt_iff_lt_mul (by omega : 0 < P)).2
  rw [Nat.succ_mul]
  have h := Nat.mul_le_mul_left B hP
  simp only [Nat.mul_one] at h
  omega

/-- At least two pools and two workers strictly reduce the longest scan. -/
theorem shardWork_lt_total (B P : ℕ) (hP : 2 ≤ P) (hB : 2 ≤ B) : shardWork B P < B := by
  apply (Nat.div_lt_iff_lt_mul (by omega : 0 < P)).2
  obtain ⟨p, rfl⟩ := Nat.exists_eq_add_of_le hP
  obtain ⟨b, rfl⟩ := Nat.exists_eq_add_of_le hB
  simp only [Nat.add_mul, Nat.mul_add]
  omega

/-- The workers' aggregate capacity covers every pool, including a partial last shard. -/
theorem shardWork_covers (B P : ℕ) (hP : 1 ≤ P) : B ≤ P * shardWork B P := by
  unfold shardWork
  have he := Nat.mod_add_div (B + P - 1) P
  have hr := Nat.mod_lt (B + P - 1) (by omega : 0 < P)
  omega

/-- Give each worker the next contiguous block, up to the specified load. -/
def poolShards (load : ℕ) : ℕ → List ℕ → List (List ℕ)
  | 0, _ => []
  | workers + 1, ids => ids.take load :: poolShards load workers (ids.drop load)

/-- Sufficient capacity yields an ordered partition with one bounded block per worker. -/
private theorem poolShards_spec (load workers : ℕ) (ids : List ℕ) (cap : ids.length ≤ workers * load) :
    let shards := poolShards load workers ids
    shards.length = workers ∧ shards.flatten = ids ∧ ∀ s ∈ shards, s.length ≤ load := by
  induction workers generalizing ids with
  | zero =>
    have he : ids = [] := List.length_eq_zero_iff.mp (by simpa using cap)
    simp [he, poolShards]
  | succ workers ih =>
    rw [Nat.succ_mul] at cap
    have htail : (ids.drop load).length ≤ workers * load := by
      rw [List.length_drop]
      omega
    obtain ⟨hlen, hflat, hbound⟩ := ih (ids.drop load) htail
    simp only [poolShards, List.length_cons, hlen, List.flatten_cons, hflat, List.take_append_drop,
      List.mem_cons, forall_eq_or_imp, true_and]
    exact ⟨List.length_take_le .., hbound⟩

/-- The ceiling-load schedule realizes its bound and returns exactly the serial score vector. -/
theorem pool_schedule_exact {S : Type*} (scoreFn : ℕ → S) (B P : ℕ) (hP : 1 ≤ P) :
    let shards := poolShards (shardWork B P) P (List.range B)
    shards.length = P ∧ (∀ s ∈ shards, s.length ≤ shardWork B P) ∧
      (shards.map (List.map scoreFn)).flatten = (List.range B).map scoreFn := by
  obtain ⟨hlen, hflat, hbound⟩ := poolShards_spec (shardWork B P) P (List.range B)
    (by simpa using shardWork_covers B P hP)
  exact ⟨hlen, hbound, shard_scores_eq scoreFn _ hflat⟩

/-- At 64K and 262K context the work divides exactly among eight or sixteen workers. -/
theorem qfn_shard_work :
    shardWork 16384 8 = 2048 ∧ shardWork 16384 16 = 1024 ∧
    shardWork 65536 8 = 8192 ∧ shardWork 65536 16 = 4096 := by decide

end Sharding

section SharedKV

/-- Each sibling head sees exactly its independent recurrence, in the same token order. -/
theorem coop_gqa_fold_eq_per_head {g : ℕ} {τ σ : Type*} (step : Fin g → σ → τ → σ)
    (init : Fin g → σ) (toks : List τ) (h : Fin g) :
    (toks.foldl (fun states tok i => step i (states i) tok) init) h =
      toks.foldl (step h) (init h) := by
  induction toks generalizing init with
  | nil => rfl
  | cons t ts ih => exact ih (fun i => step i (init i) t)

/-- Sharing one positive KV load saves bytes whenever two or more heads use it. -/
theorem shared_kv_bytes_lt {g kvBytes : ℕ} (hg : 2 ≤ g) (hb : 0 < kvBytes) :
    kvBytes < g * kvBytes := by
  simpa using Nat.mul_lt_mul_of_pos_right (show 1 < g by omega) hb

/-- For twelve siblings, sharing K and V reduces 24 MiB to 2 MiB per KV head. -/
theorem qfn_shared_kv_bytes :
    let kvBytes := 2048 * 256 * 2 * 2
    kvBytes = 2097152 ∧ 12 * kvBytes = 25165824 ∧ 12 * kvBytes - kvBytes = 23068672 := by decide

/-- The explicit validation input of a head, using canonical token order on all-live rows. -/
def headTokens {H : ℕ} (K v : ℕ) (ranked : Fin H → List ℕ) (h : Fin H) : List ℕ :=
  if v ≤ K then List.range v else ranked h

/-- Every head consumes the identical sequence on an all-live row. -/
theorem allLive_headTokens {H K v : ℕ} (hv : v ≤ K) (ranked : Fin H → List ℕ) (h : Fin H) :
    headTokens K v ranked h = List.range v := ite_eq_left hv

/-- Evaluating any deterministic validator once gives the same result at every head. -/
theorem shared_validation_eq {H K v : ℕ} {σ : Type*} (hv : v ≤ K)
    (ranked : Fin H → List ℕ) (validate : List ℕ → σ) :
    (fun h => validate (headTokens K v ranked h)) = fun _ => validate (List.range v) := by
  funext h
  rw [allLive_headTokens hv]

/-- An implicit range passes the head's identity test without reading stored indices. -/
theorem implicit_validation_eq {H K v : ℕ} (hv : v ≤ K) (ranked : Fin H → List ℕ) (h : Fin H) :
    (headTokens K v ranked h == List.range v) = true := by simp [allLive_headTokens hv]

/-- Bytes read to validate `copies` explicit lists of four-byte indices. -/
def validationBytes (copies v : ℕ) : ℕ := copies * (4 * v)

/-- Hoisting gives an exact head-count factor, and implicit identity needs zero list bytes. -/
theorem validation_costs_exact (H v : ℕ) :
    validationBytes H v = H * validationBytes 1 v ∧
    validationBytes 1 v = 4 * v ∧ validationBytes 0 v = 0 := by simp [validationBytes]

/-- For multiple heads and a nonempty list, validating one copy strictly reduces traffic. -/
theorem shared_validation_bytes_lt {H v : ℕ} (hH : 2 ≤ H) (hv : 0 < v) :
    validationBytes 1 v < validationBytes H v := by
  simpa [validationBytes] using shared_kv_bytes_lt hH (by positivity : 0 < 4 * v)

end SharedKV

section Triangle

/-- Count the entries in increasing rows of lengths one through `n`. -/
def triangle (n : ℕ) : ℕ := ∑ i ∈ Finset.range n, (i + 1)

/-- Doubling the triangular row sum removes the division by two. -/
theorem twice_triangle (n : ℕ) : 2 * triangle n = n * (n + 1) := by
  induction n with
  | zero => simp [triangle]
  | succ n ih =>
    have hs : triangle (n + 1) = triangle n + (n + 1) := Finset.sum_range_succ _ _
    rw [hs, Nat.mul_add, ih]
    ring

/-- Total validation traffic for all live lengths from one through `n`. -/
theorem validation_sum (copies n : ℕ) :
    ∑ i ∈ Finset.range n, validationBytes copies (i + 1) = copies * (2 * n * (n + 1)) := by
  simp only [validationBytes, ← Finset.mul_sum]
  change copies * (4 * triangle n) = _
  rw [show 4 * triangle n = 2 * (2 * triangle n) by ring, twice_triangle]
  ring

/-- Exact cumulative traffic for one validator and for 24 validators up to length 2051. -/
theorem qfn_validation_sum :
    (∑ i ∈ Finset.range 2051, validationBytes 1 (i + 1)) = 8417304 ∧
    (∑ i ∈ Finset.range 2051, validationBytes 24 (i + 1)) = 202015296 := by
  rw [validation_sum, validation_sum]
  decide

/-- Dense QK evaluations in all tiles on or below the tile diagonal. -/
def tilePairs (B T : ℕ) : ℕ := B * B * triangle T

/-- Causally visible QK pairs, including the token diagonal. -/
def causalPairs (B T : ℕ) : ℕ := triangle (T * B)

/-- Strict upper-triangle entries in the `T` diagonal tiles. -/
def deadCausalPairs (B T : ℕ) : ℕ := T * triangle (B - 1)

/-- Closed form for evaluated QK pairs. -/
theorem tilePairs_eq (B T : ℕ) : tilePairs B T = B * B * T * (T + 1) / 2 := by
  have h : 2 * tilePairs B T = B * B * T * (T + 1) := by
    unfold tilePairs
    rw [Nat.mul_left_comm 2 (B * B), twice_triangle]
    ring
  omega

/-- Closed form for causally visible QK pairs. -/
theorem causalPairs_eq (B T : ℕ) : causalPairs B T = (T * B) * (T * B + 1) / 2 := by
  unfold causalPairs
  rw [← twice_triangle]
  omega

/-- Closed form for dead diagonal-tile evaluations, including zero-sized tiles. -/
theorem deadCausalPairs_eq (B T : ℕ) : deadCausalPairs B T = T * B * (B - 1) / 2 := by
  cases B with
  | zero => simp [deadCausalPairs, triangle]
  | succ b =>
    have h : 2 * deadCausalPairs (b + 1) T = T * (b + 1) * b := by
      simp only [deadCausalPairs, Nat.add_sub_cancel]
      calc
        2 * (T * triangle b) = T * (2 * triangle b) := by ring
        _ = _ := by rw [twice_triangle]; ring
    simp only [Nat.add_sub_cancel]
    omega

/-- The visible and dead counts partition every evaluated tile pair exactly. -/
theorem causalPairs_add_dead (B T : ℕ) : causalPairs B T + deadCausalPairs B T = tilePairs B T := by
  cases B with
  | zero => simp [causalPairs, deadCausalPairs, tilePairs, triangle]
  | succ b =>
    apply Nat.eq_of_mul_eq_mul_left (by decide : 0 < 2)
    unfold causalPairs deadCausalPairs tilePairs
    simp only [Nat.add_sub_cancel, Nat.mul_add 2, ← Nat.mul_left_comm T 2,
      ← Nat.mul_left_comm ((b + 1) * (b + 1)) 2, twice_triangle]
    ring

/-- In 32 tiles of side 64, 64,512 of the 2,162,688 evaluated pairs are dead. -/
theorem qfn_causal_counts :
    tilePairs 64 32 = 2162688 ∧ causalPairs 64 32 = 2098176 ∧ deadCausalPairs 64 32 = 64512 := by
  rw [tilePairs_eq, causalPairs_eq, deadCausalPairs_eq]
  decide

end Triangle

section Rounding

variable {R : Type*} [Field R] [LinearOrder R] [IsStrictOrderedRing R]

/-- Binary32 spacing at unbiased normal exponent `e`, with 23 stored fraction bits. -/
def f32Quantum (R : Type*) [DivisionRing R] (e : ℤ) : R := 2 ^ (e - 23)

/-- Membership in the binade with unbiased exponent `e`. -/
def inBinade (e : ℤ) (x : R) : Prop := 2 ^ e ≤ x ∧ x < 2 ^ (e + 1)

/-- Round on the binary32 grid of the supplied normal binade. Adding half a quantum
in grid units and taking the floor picks the nearest integer away from midpoints.
At a midpoint the upper integer is used if even, and its even predecessor otherwise. -/
def roundF32 [FloorRing R] (e : ℤ) (x : R) : R :=
  let q := f32Quantum R e
  let u := x / q + 1 / 2
  let upper := ⌊u⌋
  (if u = (upper : R) ∧ upper % 2 = 1 then ((upper - 1 : ℤ) : R) else (upper : R)) * q

/-- A strict half-ulp error identifies the unique rounded grid point. -/
theorem roundF32_of_interior [FloorRing R] (e n : ℤ) (x : R)
    (h : |x - (n : R) * f32Quantum R e| < f32Quantum R e / 2) :
    roundF32 e x = (n : R) * f32Quantum R e := by
  let q := f32Quantum R e
  have hq : 0 < q := by dsimp [q, f32Quantum]; positivity
  change |x - (n : R) * q| < q / 2 at h
  obtain ⟨hl, hu⟩ := abs_lt.mp h
  have hlo : (n : R) - 1 / 2 < x / q := (lt_div_iff₀ hq).2 (by linarith)
  have hhi : x / q < (n : R) + 1 / 2 := (div_lt_iff₀ hq).2 (by linarith)
  have hfloor : ⌊x / q + 1 / 2⌋ = n := Int.floor_eq_iff.2 ⟨by linarith, by linarith⟩
  have hne : x / q + 1 / 2 ≠ (n : R) := by linarith
  unfold roundF32
  change (if x / q + 1 / 2 = _ ∧ _ then _ else _) * q = _
  rw [hfloor, ite_eq_right (fun h => hne h.1)]

/-- At the midpoint immediately below grid index `n`, rounding picks the even index. -/
theorem roundF32_midpoint [FloorRing R] (e n : ℤ) :
    roundF32 e (((n : R) - 1 / 2) * f32Quantum R e) =
    (if n % 2 = 1 then ((n - 1 : ℤ) : R) else (n : R)) * f32Quantum R e := by
  have hq : f32Quantum R e ≠ 0 := by unfold f32Quantum; positivity
  simp [roundF32, hq]

/-- Exact rational decoding of a positive, finite, normal binary32 word.
The implicit leading bit accompanies the low 23 bits and the exponent bias is 127. -/
def normalF32Value (word : ℕ) : ℚ :=
  ((2 ^ 23 + word % 2 ^ 23 : ℕ) : ℚ) * f32Quantum ℚ ((word / 2 ^ 23 : ℕ) - (127 : ℤ))

local notation "scoreA" => normalF32Value 0x3fb504f7
local notation "scoreB" => normalF32Value 0x3fb504f8
local notation "scaleC" => normalF32Value 0x3db504f3
local notation "scaledY" => normalF32Value 0x3e000003
local notation "weightW" => normalF32Value 0x3eaaaaab
local notation "fourW" => normalF32Value 0x3faaaaab
local notation "earlyY" => normalF32Value 0x3fd55556
local notation "lateY" => normalF32Value 0x3fd55555

/-- Decode both input scores, the binary32 scale, and the common rounded product. -/
theorem index_scale_words :
    scoreA = (2 ^ 23 + 3474679) / 2 ^ 23 ∧ scoreB = (2 ^ 23 + 3474680) / 2 ^ 23 ∧
    scaleC = (2 ^ 23 + 3474675) / 2 ^ 27 ∧ scaledY = (2 ^ 23 + 3) / 2 ^ 26 := by
  norm_num [normalF32Value, f32Quantum]

/-- The exact real reciprocal square root lies in binade −4, strictly inside the
rounding cell of the specified binary32 scale. -/
theorem index_scale_sqrt_cell :
    inBinade (-4) (1 / Real.sqrt 128) ∧
    |1 / Real.sqrt 128 - (scaleC : ℝ)| < f32Quantum ℝ (-4) / 2 := by
  have hs : 1 / Real.sqrt 128 = Real.sqrt (1 / 128) := by
    rw [Real.sqrt_div (by norm_num), Real.sqrt_one]
  have hc : (scaleC : ℝ) = (11863283 : ℝ) / 134217728 := by
    rw [index_scale_words.2.2.1]
    norm_num
  rw [hs, hc]
  constructor
  · constructor
    · exact (Real.lt_sqrt_of_sq_lt (by norm_num)).le
    · exact (Real.sqrt_lt' (by norm_num)).2 (by norm_num)
  · rw [abs_lt]
    constructor
    · have h := Real.lt_sqrt_of_sq_lt (x := (11863283 : ℝ) / 134217728 -
          f32Quantum ℝ (-4) / 2) (y := 1 / 128) (by norm_num [f32Quantum])
      linarith
    · have h := (Real.sqrt_lt' (x := 1 / 128) (y := (11863283 : ℝ) / 134217728 +
          f32Quantum ℝ (-4) / 2) (by norm_num [f32Quantum])).2 (by norm_num [f32Quantum])
      linarith

/-- Rounding the mathematical scale `1 / √128` yields word 0x3db504f3. -/
theorem index_scale_is_rn :
    roundF32 (-4) (1 / Real.sqrt 128) = (scaleC : ℝ) := by
  have hc : (scaleC : ℝ) = (11863283 : ℤ) * f32Quantum ℝ (-4) := by
    rw [index_scale_words.2.2.1]
    norm_num [f32Quantum]
  rw [hc]
  apply roundF32_of_interior
  rw [← hc]
  exact index_scale_sqrt_cell.2

/-- Strict input order and strict half-ulp certificates for both products in binade −3. -/
theorem index_scale_product_cells :
    scoreA < scoreB ∧ inBinade (-3) (scaleC * scoreA) ∧ inBinade (-3) (scaleC * scoreB) ∧
    |scaleC * scoreA - scaledY| < f32Quantum ℚ (-3) / 2 ∧
    |scaleC * scoreB - scaledY| < f32Quantum ℚ (-3) / 2 := by
  norm_num [normalF32Value, f32Quantum, inBinade]

/-- Both exact products round to binary32 word 0x3e000003. -/
theorem index_scale_products_round :
    roundF32 (-3) (scaleC * scoreA) = scaledY ∧ roundF32 (-3) (scaleC * scoreB) = scaledY := by
  have hy : scaledY = (8388611 : ℤ) * f32Quantum ℚ (-3) := by
    norm_num [normalF32Value, f32Quantum]
  obtain ⟨_, _, _, ha, hb⟩ := index_scale_product_cells
  rw [hy] at ha hb ⊢
  exact ⟨roundF32_of_interior _ _ _ ha, roundF32_of_interior _ _ _ hb⟩

/-- Dropping the scale reverses the winner for any two IDs in increasing order. -/
theorem index_scale_winner_reversal {i j : ℕ} (hij : i < j) :
    mergeBest (some (pool scoreA i)) (some (pool scoreB j)) = some (pool scoreB j) ∧
    mergeBest (some (pool (roundF32 (-3) (scaleC * scoreA)) i))
      (some (pool (roundF32 (-3) (scaleC * scoreB)) j)) = some (pool scaledY i) := by
  rw [index_scale_products_round.1, index_scale_products_round.2]
  exact ⟨congrArg some (min_eq_right ((pool_lt_iff ..).2 (.inl index_scale_product_cells.1)).le),
    congrArg some (min_eq_left ((pool_lt_iff ..).2 (.inr ⟨rfl, hij⟩)).le)⟩

/-- Moving division by three past PV gives the same real value for V = (1, 0, 4). -/
theorem pv_real_exact :
    (1 / 3 : ℝ) * 1 + (1 / 3 : ℝ) * 0 + (1 / 3 : ℝ) * 4 = (1 + 0 + 4) / 3 ∧
    (1 + 0 + 4 : ℝ) / 3 = 5 / 3 := by norm_num

/-- Decode the stored weight, its exact quadruple, and the two final binary32 words. -/
theorem pv_words :
    weightW = (2 ^ 23 + 2796203) / 2 ^ 25 ∧ fourW = (2 ^ 23 + 2796203) / 2 ^ 23 ∧
    earlyY = (2 ^ 23 + 5592406) / 2 ^ 23 ∧ lateY = (2 ^ 23 + 5592405) / 2 ^ 23 := by
  norm_num [normalF32Value, f32Quantum]

/-- The weight and both final values are strictly inside their respective rounding cells. -/
theorem pv_rounding_cells :
    inBinade (-2) (1 / 3 : ℚ) ∧ inBinade 0 (5 * weightW) ∧ inBinade 0 (5 / 3 : ℚ) ∧
    |weightW - 1 / 3| < f32Quantum ℚ (-2) / 2 ∧
    |5 * weightW - earlyY| < f32Quantum ℚ 0 / 2 ∧
    |5 / 3 - lateY| < f32Quantum ℚ 0 / 2 := by
  norm_num [normalF32Value, f32Quantum, inBinade]

/-- The stored weight is the rounded third. Multiplication by one and four is exact. -/
theorem pv_weight_products :
    roundF32 (-2) (1 / 3 : ℚ) = weightW ∧ weightW * 1 = weightW ∧
    roundF32 (-2) (weightW * 1) = weightW ∧ weightW * 4 = fourW ∧
    roundF32 0 (weightW * 4) = fourW := by
  norm_num [normalF32Value, f32Quantum, roundF32]

/-- The early and deferred division schedules give distinct words one binary32 ulp apart. -/
theorem pv_one_ulp_divergence :
    roundF32 0 (weightW + 4 * weightW) = earlyY ∧ roundF32 0 (5 / 3 : ℚ) = lateY ∧
    earlyY - lateY = f32Quantum ℚ 0 ∧ earlyY ≠ lateY := by
  norm_num [normalF32Value, f32Quantum, roundF32]

/-- Substituting the rounded weight into the three-term PV recurrence gives the early
word, while one division after the exact integer sum gives the adjacent late word. -/
theorem pv_schedules_diverge :
    let w := roundF32 (-2) (1 / 3 : ℚ)
    let firstTwo := roundF32 (-2) (roundF32 (-2) (w * 1) + w * 0)
    roundF32 0 (firstTwo + roundF32 0 (w * 4)) ≠ roundF32 0 ((1 + 0 + 4 : ℚ) / 3) := by
  obtain ⟨hw, _, hprod, hfour, hround⟩ := pv_weight_products
  have hself : roundF32 (-2) weightW = weightW := by simpa using hprod
  have hsum : (1 + 0 + 4 : ℚ) / 3 = 5 / 3 := by norm_num
  dsimp only
  rw [hw, hprod, mul_zero, add_zero, hself, hround, ← hfour, mul_comm weightW 4, hsum,
    pv_one_ulp_divergence.1, pv_one_ulp_divergence.2.1]
  exact pv_one_ulp_divergence.2.2.2

end Rounding

end MLResearch.QSAExactDeadWorkAndSchedule
