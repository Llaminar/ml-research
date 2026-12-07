/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.MoERouterTilingAndSubspace
import MLResearch.ProjectionSubspaceBilinearAndMargin
import Mathlib.Analysis.Convex.Hull
import Mathlib.Analysis.InnerProductSpace.Projection.Basic
import Mathlib.Data.Finset.Sort
import Mathlib.Data.Prod.Lex

/-!
# Distributed vocabulary sampling and certified cluster bounds

Token IDs are global. Protocol identities use real arithmetic, except for the explicitly
rounded flat-row audit. The byte ledgers count payloads under the stated layouts.
-/

namespace MLResearch.DistributedSamplingAndVocabBounds

open Finset
open scoped RealInnerProductSpace

noncomputable section

/-- A larger key wins. The dual order makes a smaller ID win a score tie. -/
abbrev winnerKey := Lex (ℝ × OrderDual ℕ)

/-- The comparison key of a scored global token. -/
def tokenKey (score : ℝ) (v : ℕ) : winnerKey := toLex (score, OrderDual.toDual v)

/-- A missing winner is the identity for an empty shard. -/
def greedyWinner (x : ℕ → ℝ) (s : Finset ℕ) : WithBot winnerKey :=
  s.sup fun v => (tokenKey (x v) v : WithBot winnerKey)

/-- The strict comparison, and the three tree-reduction laws for winner records. -/
theorem greedy_order_and_max_laws (x y : ℝ) (i j : ℕ) (a b c : WithBot winnerKey) :
    (tokenKey x i < tokenKey y j ↔ x < y ∨ x = y ∧ j < i) ∧
    max (max a b) c = max a (max b c) ∧ max a b = max b a ∧ max a a = a :=
  ⟨Prod.Lex.toLex_lt_toLex, max_assoc .., max_comm .., max_self ..⟩

/-- Union reduction works for overlapping, disjoint, and empty shards alike. -/
theorem greedy_winner_union (x : ℕ → ℝ) (A B : Finset ℕ) :
    greedyWinner x (A ∪ B) = max (greedyWinner x A) (greedyWinner x B) ∧
    greedyWinner x ∅ = ⊥ :=
  ⟨sup_union, rfl⟩

/-- The tokens with fewer than `k` strict predecessors in score/ID order. -/
def topK (s : Finset ℕ) (x : ℕ → ℝ) (k : ℕ) : Finset ℕ :=
  s.filter fun v => (s.filter fun u => tokenKey (x v) v < tokenKey (x u) u).card < k

/-- Every local predecessor is global, so merging local top-k lists preserves every winner. -/
theorem topk_shard_union {ι : Type*} (P : Finset ι) (s : ι → Finset ℕ) (x : ℕ → ℝ) (k : ℕ) :
    let V := P.biUnion s
    (∀ p ∈ P, ∀ v ∈ s p, v ∉ topK (s p) x k →
      k ≤ (V.filter fun u => tokenKey (x v) v < tokenKey (x u) u).card) ∧
    topK V x k ⊆ P.biUnion (fun p => topK (s p) x k) := by
  intro V
  have mono (p) (hp : p ∈ P) (v : ℕ) :=
    card_le_card (filter_subset_filter (fun u => tokenKey (x v) v < tokenKey (x u) u)
      (subset_biUnion_of_mem s hp))
  constructor
  · intro p hp v hv h
    simp only [topK, mem_filter, hv, true_and, not_lt] at h
    exact h.trans (mono p hp v)
  · intro v hv
    obtain ⟨hvV, hk⟩ := mem_filter.mp hv
    obtain ⟨p, hp, hvp⟩ := mem_biUnion.mp hvV
    exact mem_biUnion.mpr ⟨p, hp, mem_filter.mpr ⟨hvp, (mono p hp v).trans_lt hk⟩⟩

/-- A tied shard truncated in the wrong order loses the winner even after any later
selection from the emitted IDs. The same tie defeats pruning at equality. -/
theorem tie_before_truncation (z : ℝ) :
    topK {0, 1} (fun _ => z) 1 = {0} ∧
    (∀ out : Finset ℕ, out ⊆ {1} → 0 ∉ out) ∧
    tokenKey z 1 < tokenKey z 0 := by
  have ltKey (i j : ℕ) : tokenKey z i < tokenKey z j ↔ j < i := by
    simp [tokenKey, Prod.Lex.toLex_lt_toLex]
  refine ⟨?_, fun out h hzero => (by simpa using h hzero : False), (ltKey 1 0).2 (by decide)⟩
  norm_num [topK, ltKey, filter_insert, filter_singleton]

/-- Merging two shifted summaries and undoing the common shift recovers the exact partition.
The identity also allows empty sets and arbitrary finite shift values. -/
theorem online_softmax_merge {ι : Type*} [DecidableEq ι] (A B : Finset ι) (hd : Disjoint A B)
    (x : ι → ℝ) (mA mB : ℝ) :
    let m := max mA mB
    let S := fun (s : Finset ι) (b : ℝ) => ∑ v ∈ s, Real.exp (x v - b)
    (S A mA * Real.exp (mA - m) + S B mB * Real.exp (mB - m)) * Real.exp m =
      ProjectionSubspaceBilinearAndMargin.eventWeight x (A ∪ B) := by
  dsimp only
  rw [ProjectionSubspaceBilinearAndMargin.eventWeight, sum_union hd, add_mul]
  congr 1 <;> simp_rw [sum_mul, ← Real.exp_add, sub_add_sub_cancel, sub_add_cancel]

/-- The positive denominator cancels, even at the inclusive min-p boundary. -/
theorem minp_log_cutoff (x m : ℝ) {α Z : ℝ} (hα : 0 < α) (hZ : 0 < Z) :
    α * (Real.exp m / Z) ≤ Real.exp x / Z ↔ Real.log α ≤ x - m := by
  rw [← mul_div_assoc, div_le_div_iff_of_pos_right hZ,
    ← Real.exp_le_exp (x := Real.log α) (y := x - m), Real.exp_log hα, Real.exp_sub, le_div_iff₀ (Real.exp_pos m)]

/-- Unnormalized mass at or above a score threshold on a finite shard. Use `univ` for
the full vocabulary and shifted exponentials for the weights. -/
def survMass {ι : Type*} (s : Finset ι) (x a : ι → ℝ) (t : ℝ) : ℝ :=
  ∑ v ∈ s, if t ≤ x v then a v else 0

/-- The two weight rows share both summary fields but require different second-phase masses. -/
theorem minp_two_phase_witness :
    let a : Fin 3 → ℝ := ![1, 2/5, 2/5]
    let b : Fin 3 → ℝ := ![1, 3/5, 1/5]
    univ.sup' univ_nonempty a = 1 ∧ univ.sup' univ_nonempty b = 1 ∧
    (∑ i, a i) = 9/5 ∧ (∑ i, b i) = 9/5 ∧
    survMass univ a a (1/2) = 1 ∧ survMass univ b b (1/2) = 8/5 := by
  dsimp only
  have peak (f : Fin 3 → ℝ) (h : ∀ i, f i ≤ 1) (hz : f 0 = 1) :
      univ.sup' univ_nonempty f = 1 :=
    le_antisymm (sup'_le _ _ fun i _ => h i) (hz ▸ le_sup' f (mem_univ 0))
  refine ⟨peak _ (by intro i; fin_cases i <;> norm_num) rfl,
    peak _ (by intro i; fin_cases i <;> norm_num) rfl, ?_⟩
  norm_num [survMass, Fin.sum_univ_succ]

/-- Threshold monotonicity and additivity of the predicate over disjoint shards. -/
theorem survival_mass_laws {ι : Type*} [DecidableEq ι] (A B : Finset ι) (x a : ι → ℝ)
    (ha : ∀ v ∈ A, 0 ≤ a v) (hd : Disjoint A B) :
    Antitone (survMass A x a) ∧ ∀ t,
      survMass (A ∪ B) x a t = survMass A x a t + survMass B x a t := by
  refine ⟨fun t u htu => sum_le_sum fun v hv => ?_, fun _ => sum_union hd⟩
  by_cases h : u ≤ x v
  · simp [h, htu.trans h]
  · simp only [h, ↓reduceIte]
    split <;> first | exact ha v hv | exact le_rfl

/-- Search an interval of width `2 ^ bits`. Each level evaluates its midpoint once.
The result records the largest passing key and the number of predicate calls. -/
def searchKey (pass : ℕ → Bool) : ℕ → ℕ → ℕ × ℕ
  | 0, lo => (lo, 0)
  | bits + 1, lo =>
    let mid := lo + 2 ^ bits
    let result := searchKey pass bits (if pass mid then mid else lo)
    (result.1, result.2 + 1)

private theorem search_key_correct (bits : ℕ) (pass : ℕ → Bool) (first : pass 0 = true)
    (hprefix : ∀ i j : Fin (2 ^ bits), i ≤ j → pass j = true → pass i = true) :
    let result := searchKey pass bits 0
    result.2 = bits ∧ result.1 < 2 ^ bits ∧ ∀ i < 2 ^ bits, pass i = true ↔ i ≤ result.1 := by
  obtain ⟨cut, hp⟩ : ∃ cut : Fin (2 ^ bits), ∀ i < 2 ^ bits, pass i = true ↔ i ≤ cut.val := by
    let good := univ.filter fun j : Fin (2 ^ bits) => pass j = true
    have nonempty : good.Nonempty := ⟨0, mem_filter.mpr ⟨mem_univ _, first⟩⟩
    let cut := good.max' nonempty
    refine ⟨cut, fun i hi => ?_⟩
    let key : Fin (2 ^ bits) := ⟨i, hi⟩
    exact ⟨fun h => good.le_max' key (mem_filter.mpr ⟨mem_univ _, h⟩),
      fun h => hprefix key cut h (mem_filter.mp (good.max'_mem nonempty)).2⟩
  have search (n lo : ℕ) (hl : lo ≤ cut.val) (hu : cut.val < lo + 2 ^ n)
      (hb : lo + 2 ^ n ≤ 2 ^ bits) : searchKey pass n lo = (cut.val, n) := by
    induction n generalizing lo with
    | zero => simp only [pow_zero] at hu; simp [searchKey, show lo = cut.val by omega]
    | succ n ih =>
      rw [pow_succ 2 n] at hu hb
      have pos := Nat.two_pow_pos n
      have hm := hp (lo + 2 ^ n) (by omega)
      by_cases h : pass (lo + 2 ^ n) = true
      · simp [searchKey, h, ih _ (hm.mp h) (by omega) (by omega)]
      · have hlt := lt_of_not_ge (mt hm.mpr h)
        simp [searchKey, h, ih _ hl hlt (by omega)]
  let correct (result : ℕ × ℕ) := result.2 = bits ∧ result.1 < 2 ^ bits ∧
    ∀ i < 2 ^ bits, pass i = true ↔ i ≤ result.1
  have found := search bits 0 (Nat.zero_le _) (by simpa only [Nat.zero_add] using cut.isLt)
    (by simp)
  exact (congrArg correct found).mpr ⟨rfl, cut.isLt, hp⟩

/-- For a nonempty passing prefix of the ordered 32-bit keys, bisection returns its
exact last key in 32 probes. The invariant holds for every power-of-two subinterval. -/
theorem binary_search_32 (pass : ℕ → Bool) (first : pass 0 = true)
    (hprefix : ∀ i j : Fin (2 ^ 32), i ≤ j → pass j = true → pass i = true) :
    let result := searchKey pass 32 0
    result.2 = 32 ∧ result.1 < 2 ^ 32 ∧ ∀ i < 2 ^ 32, pass i = true ↔ i ≤ result.1 :=
  search_key_correct 32 pass first hprefix

/-- The canonical ID prefix on a boundary tie. -/
def lowestIds (ties : Finset ℕ) (r : ℕ) : Finset ℕ := (ties.sort.take r).toFinset

private theorem lowest_ids_card (ties : Finset ℕ) (r : ℕ) (h : r ≤ ties.card) :
    (lowestIds ties r).card = r := by
  rw [lowestIds, List.toFinset_card_of_nodup ((ties.sort_nodup _).take),
    List.length_take, length_sort, min_eq_left h]

/-- At the crossing score, all strict winners plus the least sufficient prefix of
ascending tied IDs attain the target. Every shorter such prefix misses it. -/
theorem canonical_nucleus_tie_split (V : Finset ℕ) (x a : ℕ → ℝ) (t m ρ S : ℝ) :
    let strict := V.filter fun v => t < x v
    let ties := V.filter fun v => x v = t
    let A := ∑ v ∈ strict, a v
    let w := Real.exp (t - m)
    let mass := fun n => ∑ v ∈ strict ∪ lowestIds ties n, a v
    (∀ v ∈ strict, 0 ≤ a v) → (∀ v ∈ ties, a v = w) → A < ρ * S →
    ρ * S ≤ A + ties.card * w →
    (∀ U ⊆ strict, (∑ v ∈ U, a v) < ρ * S) ∧
    ∃! r : ℕ, 1 ≤ r ∧ r ≤ ties.card ∧ ρ * S ≤ A + r * w ∧
      A + (↑(r - 1 : ℕ) : ℝ) * w < ρ * S ∧ ρ * S ≤ mass r ∧ ∀ n < r, mass n < ρ * S := by
  intro strict ties A w mass hnonneg heq hA hfull
  refine ⟨fun U hU => (sum_le_sum_of_subset_of_nonneg hU (fun v hv _ => hnonneg v hv)).trans_lt hA,
    ?_⟩
  classical
  have formula (n) (hn : n ≤ ties.card) : mass n = A + n * w := by
    have sub : lowestIds ties n ⊆ ties := by
      intro i hi
      exact (mem_sort _).mp (List.mem_of_mem_take (List.mem_toFinset.mp hi))
    have dis : Disjoint strict (lowestIds ties n) := disjoint_left.mpr fun i hi hj =>
      (mem_filter.mp hi).2.ne' (mem_filter.mp (sub hj)).2
    dsimp only [mass]
    rw [sum_union dis, sum_congr rfl (fun i hi => heq i (sub hi)), sum_const,
      nsmul_eq_mul, lowest_ids_card _ _ hn]
  let P := fun n : ℕ => ρ * S ≤ A + n * w
  have hex : ∃ n, P n := ⟨ties.card, hfull⟩
  let r := Nat.find hex
  have hr : P r := Nat.find_spec hex
  have hc : r ≤ ties.card := Nat.find_min' hex hfull
  have hpos : 0 < r := by
    by_contra! h
    have hz : r = 0 := by omega
    simp [P, hz, not_le.mpr hA] at hr
  have small (n) (hn : n < r) : A + n * w < ρ * S := lt_of_not_ge (Nat.find_min hex hn)
  refine ⟨r, ⟨hpos, hc, hr, small _ (by omega), (formula _ hc).symm ▸ hr,
    fun n hn => (formula _ (hn.le.trans hc)).symm ▸ small n hn⟩, ?_⟩
  rintro n ⟨_, _, hn, _, _, hprev⟩
  apply le_antisymm _ (Nat.find_min' hex hn)
  by_contra! h
  exact (hprev r h).not_ge ((formula _ hc).symm ▸ hr)

/-- Two layouts with the same local tie counts need different quota assignments.
Taking both ties from the first interleaved shard emits IDs 0 and 2. On the flat
QFN row, the least sufficient prefix omits exactly 24,832 tied tokens. -/
theorem interleaved_and_flat_tie_witness :
    let evenIds : Finset ℕ := {0, 2}
    let oddIds : Finset ℕ := {1, 3}
    let low : Finset ℕ := {0, 1}
    let high : Finset ℕ := {2, 3}
    (evenIds.card, oddIds.card) = (low.card, high.card) ∧
    (low.card, high.card) = (2, 2) ∧ evenIds ∪ oddIds = low ∪ high ∧
    lowestIds (evenIds ∪ oddIds) 2 = low ∧ lowestIds evenIds 2 = evenIds ∧
    ((low ∩ evenIds).card, (low ∩ oddIds).card) = (1, 1) ∧
    ((low ∩ low).card, (low ∩ high).card) = (2, 0) ∧ low ≠ evenIds ∧
    (∀ n : ℕ, 9 * 248320 ≤ 10 * n ↔ 223488 ≤ n) ∧ 248320 - 223488 = (24832 : ℕ) := by
  have allIds : ({0, 2} ∪ {1, 3} : Finset ℕ) = range 4 := by decide
  have evens : ({0, 2} : Finset ℕ).sort = [0, 2] := by
    rw [sort_insert (· ≤ ·) (by simp) (by decide), sort_singleton]
  exact ⟨by decide, by decide, by decide, by rw [lowestIds, allIds, sort_range]; decide,
    by rw [lowestIds, evens]; decide, by decide, by decide, by decide, fun n => by omega,
    by decide⟩

/-- Shard choice followed by a conditional token draw gives the dense token law. -/
theorem shard_conditional_sampling (w M : ℝ) {Mp : ℝ} (hp : 0 < Mp) :
    (Mp / M) * (w / Mp) = w / M := by
  rw [div_mul_div_comm, mul_comm Mp, mul_div_mul_right _ _ hp.ne']

/-- Aligned, disjoint target/draft shards recover the complete target distribution.
Zero-mass residual branches contribute zero, including when the two laws coincide. -/
theorem distributed_rejection_law {ι κ : Type*} [DecidableEq ι] (J : Finset κ)
    (s : κ → Finset ι) (hd : Set.PairwiseDisjoint (↑J) s) (p q : ι → ℝ)
    (hp : ∑ v ∈ J.biUnion s, p v = 1) :
    let residual := fun v => max (p v - q v) 0
    let shard := fun j => ∑ v ∈ s j, residual v
    let R := ∑ j ∈ J, shard j
    R = 1 - ∑ v ∈ J.biUnion s, min (p v) (q v) ∧
    ∀ j ∈ J, ∀ v ∈ s j, min (p v) (q v) + R * (shard j / R) * (residual v / shard j) = p v := by
  intro residual shard R
  have splitMass (v) : min (p v) (q v) + residual v = p v := by
    dsimp [residual]
    rcases le_total (p v) (q v) with h | h
    · rw [min_eq_left h, max_eq_right (sub_nonpos.mpr h), add_zero]
    · rw [min_eq_right h, max_eq_left (sub_nonneg.mpr h), add_sub_cancel]
  have rn (v) : 0 ≤ residual v := le_max_right ..
  have sn (j) : 0 ≤ shard j := sum_nonneg fun v _ => rn v
  constructor
  · apply eq_sub_of_add_eq
    rw [← hp, add_comm]
    dsimp only [R, shard]
    rw [← sum_biUnion hd, ← sum_add_distrib]
    exact sum_congr rfl fun v _ => splitMass v
  · intro j hj v hv
    refine (congrArg (min (p v) (q v) + ·) ?_).trans (splitMass v)
    have hvj : residual v ≤ shard j := single_le_sum (fun u _ => rn u) hv
    have hjR : shard j ≤ R := single_le_sum (fun i _ => sn i) hj
    by_cases h : residual v = 0
    · simp [h]
    · have hs := lt_of_lt_of_le (lt_of_le_of_ne (rn v) (Ne.symm h)) hvj
      have ht := hs.trans_le hjR
      rw [mul_div_cancel₀ _ ht.ne', mul_div_cancel₀ _ hs.ne']

/-- Equal proposal probability and acceptance at ID zero leave opposite point masses
as the conditional rejection laws. -/
theorem full_draft_residual_witness :
    let p : Fin 3 → ℚ := ![1/5, 2/5, 2/5]
    let q₁ : Fin 3 → ℚ := ![3/5, 2/5, 0]
    let q₂ : Fin 3 → ℚ := ![3/5, 0, 2/5]
    let reject := fun (q : Fin 3 → ℚ) (i : Fin 3) =>
      max (p i - q i) 0 / (∑ j, max (p j - q j) 0)
    q₁ 0 = 3/5 ∧ q₂ 0 = 3/5 ∧ min 1 (p 0 / q₁ 0) = 1/3 ∧ min 1 (p 0 / q₂ 0) = 1/3 ∧
    (∀ i, reject q₁ i = if i = 2 then 1 else 0) ∧
    (∀ i, reject q₂ i = if i = 1 then 1 else 0) := by
  norm_num [Fin.sum_univ_succ, Fin.forall_fin_succ]

/-- Restriction to any shard commutes with a token-wise penalty using the global ID. -/
theorem local_penalty_commutes {V : ℕ} (s : Finset (Fin V)) (f : Fin V → ℝ → ℝ)
    (x : Fin V → ℝ) :
    (s : Set (Fin V)).domRestrict (fun v => f v (x v)) =
      fun i : s => f i (((s : Set (Fin V)).domRestrict x) i) := rfl

/-- Local logits, completed logits, aggregate ring sends, and per-rank greedy,
conditional acceptance and top-50 payloads, all in bytes. -/
def tpFourBytes (v rows : ℕ) : ℕ × ℕ × ℕ × ℕ × ℕ × ℕ :=
  let row := 4 * v
  (rows * (row / 4), rows * row, 3 * rows * row, rows * (4 + 4),
    rows * (3 * 4), rows * 50 * (4 + 4))

/-- QFN at one, four, eight and sixteen live rows and DeepSeek at one live row.
The two ratios compare a completed row with one rank's candidate contribution. -/
theorem tp4_communication_ledgers :
    tpFourBytes 248320 1 = (248320, 993280, 2979840, 8, 12, 400) ∧
    tpFourBytes 248320 4 = (993280, 3973120, 11919360, 32, 48, 1600) ∧
    tpFourBytes 248320 8 = (1986560, 7946240, 23838720, 64, 96, 3200) ∧
    tpFourBytes 248320 16 = (3973120, 15892480, 47677440, 128, 192, 6400) ∧
    tpFourBytes 129280 1 = (129280, 517120, 1551360, 8, 12, 400) ∧
    (993280 : ℚ) / 8 = 124160 ∧ (993280 : ℚ) / 400 = 12416/5 := by
  norm_num [tpFourBytes]

/-- Nearest integer to a nonnegative ratio with positive denominator, ties to even. -/
def roundRatio (n d : ℕ) : ℕ :=
  let q := n / d
  let rem := 2 * (n % d)
  if rem < d ∨ (rem = d ∧ q % 2 = 0) then q else q + 1

/-- In units of 2⁻²⁹, round a sum of stored flat-row probabilities to 24 significant bits. -/
def roundFlatSum (n : ℕ) : ℕ :=
  let spacing := 2 ^ (n.log2 - 23)
  spacing * roundRatio n spacing

/-- Flat-row binary32 prefix sums. The rounded weight 1/40 is in binade 2⁻⁶. -/
def flatCumulative : ℕ → ℕ
  | 0 => 0
  | n + 1 => roundFlatSum (flatCumulative n + roundRatio (2 ^ 29) 40)

/-- The b175b9e5 helper's disabled-k cap, first FP32 crossing, stale short-shard slot,
and explicit versus cumulative offset. In units of 2⁻²⁹ the threshold's spacing is 32. -/
theorem llaminar_audit_witnesses :
    let effective := fun k : ℤ => if k ≤ 0 then 40 else min k 256
    let threshold := 32 * roundRatio (9 * 2 ^ 24) 10
    let old : List (ℕ × ℕ) := [(20, 0), (19, 1), (18, 2)]
    let copied := [(0, 0)] ++ old.drop (min 3 1)
    let publish := fun (offset : ℕ) (slots : List (ℕ × ℕ)) =>
      slots.map fun (score, localId) => (score, offset + localId)
    (∀ k ≤ 0, effective k = 40) ∧
    (∀ i : Fin 37, flatCumulative i < threshold) ∧ threshold ≤ flatCumulative 37 ∧
    37 < (223488 : ℕ) ∧ min 3 1 = (1 : ℕ) ∧
    copied[1]? = some (19, 1) ∧ (publish 4 copied)[1]? = some (19, 5) ∧
    5 ∉ range (4 + 1) ∧ publish 2 [(20, 0)] = [(20, 2)] ∧
    publish 0 [(20, 0)] = [(20, 0)] ∧ (0 : ℕ) ≠ 2 := by
  exact ⟨fun _ h => by simp [h], by decide, by decide, by decide, by decide, by decide,
    by decide, by decide, by decide, by decide, by decide⟩

/-! ## Certified vocabulary cluster bounds -/

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A Euclidean ball encloses the scores of all its rows for this query. -/
theorem ball_score_interval (w c h : E) {R : ℝ} (hr : ‖w - c‖ ≤ R) :
    ⟪c, h⟫ - R * ‖h‖ ≤ ⟪w, h⟫ ∧ ⟪w, h⟫ ≤ ⟪c, h⟫ + R * ‖h‖ := by
  have bound := (abs_real_inner_le_norm (w - c) h).trans
    (mul_le_mul_of_nonneg_right hr (norm_nonneg h))
  rw [inner_sub_left, abs_le] at bound
  constructor <;> linarith

/-- The same orthogonal projector acts on the row residual and the query, so both
cross terms vanish. Each projected component has its own radius. -/
theorem projected_score_bound (K : Submodule ℝ E) [K.HasOrthogonalProjection]
    (w c h : E) (Rp Rq : ℝ) :
    let u := w - c
    let P := K.starProjection
    ‖P u‖ ≤ Rp → ‖u - P u‖ ≤ Rq →
      |⟪u, h⟫| ≤ Rp * ‖P h‖ + Rq * ‖h - P h‖ := by
  intro u P hp hq
  have cross₁ : ⟪u - P u, P h⟫ = 0 :=
    Submodule.starProjection_inner_eq_zero _ _ (K.starProjection_apply_mem h)
  have cross₂ : ⟪P u, h - P h⟫ = 0 := by
    rw [real_inner_comm]
    exact Submodule.starProjection_inner_eq_zero _ _ (K.starProjection_apply_mem u)
  have splitDot : ⟪u, h⟫ = ⟪P u, P h⟫ + ⟪u - P u, h - P h⟫ := by
    simp only [inner_sub_left, inner_sub_right] at cross₁ cross₂ ⊢
    linarith
  rw [splitDot]
  exact (abs_add_le ..).trans (add_le_add
    ((abs_real_inner_le_norm ..).trans (mul_le_mul_of_nonneg_right hp (norm_nonneg _)))
    ((abs_real_inner_le_norm ..).trans (mul_le_mul_of_nonneg_right hq (norm_nonneg _))))

omit [InnerProductSpace ℝ E] in
/-- A parent ball covers each child after paying for the center displacement. -/
theorem hierarchical_parent_radius (w child c : E) {R d : ℝ}
    (hw : ‖w - child‖ ≤ R) (hc : ‖child - c‖ ≤ d) : ‖w - c‖ ≤ d + R := by
  calc
    ‖w - c‖ = ‖(w - child) + (child - c)‖ := by rw [sub_add_sub_cancel]
    _ ≤ ‖w - child‖ + ‖child - c‖ := norm_add_le ..
    _ ≤ d + R := by linarith

/-- At least k evaluated scores reach the query's incumbent cutoff. Strict exclusion
of a whole cluster then preserves the global score/ID top-k. -/
theorem strict_cluster_topk_pruning (V C seeds : Finset ℕ) (x : ℕ → ℝ) (k : ℕ)
    (centerScore radius queryNorm τ : ℝ) (hs : seeds ⊆ V) (hk : k ≤ seeds.card)
    (hseed : ∀ i ∈ seeds, τ ≤ x i)
    (hcover : ∀ v ∈ C, x v ≤ centerScore + radius * queryNorm) :
    (centerScore + radius * queryNorm < τ ↔ radius * queryNorm < τ - centerScore) ∧
    (centerScore + radius * queryNorm < τ → Disjoint C (topK V x k)) := by
  refine ⟨by constructor <;> intro h <;> linarith, fun h => disjoint_left.mpr ?_⟩
  intro v hv htop
  have beats := MoERouterTilingAndSubspace.strict_topk_exclusion seeds x x
    (fun _ => centerScore + radius * queryNorm) v τ (hcover v hv) h hseed (fun _ _ => le_rfl)
  have sub : seeds ⊆ V.filter (fun i => tokenKey (x v) v < tokenKey (x i) i) :=
    fun i hi => mem_filter.mpr ⟨hs hi, Prod.Lex.toLex_lt_toLex.mpr (Or.inl (beats i hi))⟩
  exact (not_lt_of_ge (hk.trans (card_le_card sub))) (mem_filter.mp htop).2

/-- At equality a singleton can contain the true winner while the evaluated seed has
the same score. ID zero beats the seed at ID one. -/
theorem pruning_equality_witness (z : ℝ) :
    let C : Finset ℕ := {0}
    let seeds : Finset ℕ := {1}
    let x := fun _ : ℕ => z
    C.sup' (by simp [C]) x = seeds.sup' (by simp [seeds]) x ∧
      0 ∈ C ∩ topK (C ∪ seeds) x 1 := by
  have union : ({0} ∪ {1} : Finset ℕ) = {0, 1} := by decide
  simp [union, (tie_before_truncation z).1]

/-- Cold Q8_0 reads for 512 clusters with 485 rows apiece, charging original IDs,
FP32 centroids, radii and offsets. Both integer visit cutoffs are sharp. -/
theorem qfn_cluster_byte_cutoffs (opened : ℕ) :
    let base := 512 * (2560 * 4 + 4) + 513 * 4
    let row := (2560 / 32) * 34 + 4
    let bytes := fun n => base + row * 485 * n
    512 * 485 = (248320 : ℕ) ∧ base = 5246980 ∧ row = 2724 ∧
    bytes 47 = 67340560 ∧ bytes 48 = 68661700 ∧
    bytes 47 < 67543040 ∧ 67543040 < bytes 48 ∧
    (bytes opened < 675430400 / 10 ↔ opened ≤ 47) ∧
    (bytes opened < 67000000 ↔ opened ≤ 46) := by
  dsimp only
  omega

/-- The maximum distance of a cluster row to its center. -/
def clusterRadius {ι : Type*} (C : Finset ι) (hC : C.Nonempty) (w : ι → E) (c : E) : ℝ :=
  C.sup' hC fun i => ‖w i - c‖

/-- A separated pair forces a large radius. Convex-hull membership bounds the
center score from below. For a unit query the ball survives even the dense maximum. -/
theorem isotropic_ball_obstruction {ι : Type*} (V C : Finset ι) (hC : C.Nonempty)
    (sub : C ⊆ V) (w : ι → E) (c h : E) (unit : ‖h‖ = 1) (D L : ℝ)
    (pair : ∃ i ∈ C, ∃ j ∈ C, i ≠ j ∧ D ≤ ‖w i - w j‖)
    (scores : ∀ i ∈ V, |⟪w i, h⟫| ≤ L) (center : c ∈ convexHull ℝ (w '' (C : Set ι)))
    (sep : 2 * L ≤ D / 2) :
    let R := clusterRadius C hC w c
    let best := V.sup' (hC.mono sub) fun i => ⟪w i, h⟫
    D / 2 ≤ R ∧ -L ≤ ⟪c, h⟫ ∧ best ≤ L ∧ L ≤ ⟪c, h⟫ + R ∧
      ¬ ⟪c, h⟫ + R * ‖h‖ < best := by
  intro R best
  obtain ⟨i, hi, j, hj, _, hdist⟩ := pair
  have rad (k) (hk : k ∈ C) : ‖w k - c‖ ≤ R := le_sup' (fun v => ‖w v - c‖) hk
  have triangle := hierarchical_parent_radius (w i) c (w j) (rad i hi)
    (show ‖c - w j‖ ≤ R by rw [norm_sub_rev]; exact rad j hj)
  have hR : D / 2 ≤ R := by linarith
  have hhalf : Convex ℝ {y : E | -L ≤ ⟪y, h⟫} :=
    convex_halfSpace_ge (((innerₗ E).flip h).isLinear) _
  have lower : -L ≤ ⟪c, h⟫ := by
    refine convexHull_min ?_ hhalf center
    rintro _ ⟨k, hk, rfl⟩
    exact (abs_le.mp (scores k (sub hk))).1
  have upper : best ≤ L := sup'_le _ _ fun k hk => (abs_le.mp (scores k hk)).2
  have cover : L ≤ ⟪c, h⟫ + R := by linarith
  exact ⟨hR, lower, upper, cover, by rw [unit, mul_one]; exact (upper.trans cover).not_gt⟩

/-- For every 512-cluster QFN layout satisfying the deterministic separation hypotheses,
the union of strictly pruned clusters contains at most 512 rows. -/
theorem qfn_isotropic_surviving_rows (V : Finset ℕ) (size : V.card = 248320)
    (C : Fin 512 → Finset ℕ) (hC : ∀ j, (C j).Nonempty) (sub : ∀ j, C j ⊆ V)
    (w : ℕ → E) (c : Fin 512 → E) (h : E) (unit : ‖h‖ = 1) (D L : ℝ)
    (pairs : ∀ i ∈ V, ∀ k ∈ V, i ≠ k → D ≤ ‖w i - w k‖)
    (scores : ∀ i ∈ V, |⟪w i, h⟫| ≤ L)
    (centers : ∀ j, c j ∈ convexHull ℝ (w '' (C j : Set ℕ))) (sep : 2 * L ≤ D / 2) :
    let best := V.sup' ((hC 0).mono (sub 0)) fun i => ⟪w i, h⟫
    let skipped := univ.filter fun j => ⟪c j, h⟫ + clusterRadius (C j) (hC j) w (c j) * ‖h‖ < best
    let removed := skipped.biUnion C
    removed.card ≤ 512 ∧ 247808 ≤ (V \ removed).card ∧
      (99.7938 : ℚ) ≤ 100 * (V \ removed).card / 248320 := by
  intro best skipped removed
  have singleton (j) (hj : j ∈ skipped) : (C j).card ≤ 1 := by
    by_contra! hn
    obtain ⟨i, k, hi, hk, hne⟩ := one_lt_card_iff.mp hn
    have obs := isotropic_ball_obstruction V (C j) (hC j) (sub j) w (c j) h unit D L
      ⟨i, hi, k, hk, hne, pairs i (sub j hi) k (sub j hk) hne⟩ scores (centers j) sep
    exact obs.2.2.2.2 (mem_filter.mp hj).2
  have count : removed.card ≤ 512 := calc
    _ ≤ ∑ j ∈ skipped, (C j).card := card_biUnion_le
    _ ≤ ∑ _j ∈ skipped, 1 := sum_le_sum singleton
    _ ≤ 512 := by simpa using skipped.card_le_univ
  have left := le_card_sdiff removed V
  rw [size] at left
  have rows : 247808 ≤ (V \ removed).card := by omega
  refine ⟨count, rows, ?_⟩
  have fraction : (247808 : ℚ) ≤ (V \ removed).card := by exact_mod_cast rows
  linarith

/-- Exponentiating the unopened score intervals encloses the full partition at positive
temperature. Opened rows already contribute their exact unnormalized mass A. -/
theorem partition_function_enclosure {ι κ : Type*} (J : Finset κ) (C : κ → Finset ι)
    (x : ι → ℝ) (L U : κ → ℝ) (A : ℝ) {T : ℝ} (hT : 0 < T)
    (bounds : ∀ j ∈ J, ∀ v ∈ C j, L j ≤ x v ∧ x v ≤ U j) :
    let Z := A + ∑ j ∈ J, ∑ v ∈ C j, Real.exp (x v / T)
    A + (∑ j ∈ J, (C j).card * Real.exp (L j / T)) ≤ Z ∧
      Z ≤ A + ∑ j ∈ J, (C j).card * Real.exp (U j / T) := by
  intro Z
  have mono {a b : ℝ} (h : a ≤ b) := Real.exp_le_exp.mpr (div_le_div_of_nonneg_right h hT.le)
  constructor <;> apply add_le_add_right <;> apply sum_le_sum <;> intro j hj
  · simpa using sum_le_sum (s := C j) (fun v hv => mono (bounds j hj v hv).1)
  · simpa using sum_le_sum (s := C j) (fun v hv => mono (bounds j hj v hv).2)

/-- A uniform below the conservative opened-group probability selects that group. -/
theorem opened_group_early_exit {u A Z hi : ℝ} (hA : 0 ≤ A) (hZ : 0 < Z)
    (upper : Z ≤ hi) (test : u < A / hi) : u < A / Z :=
  test.trans_le (div_le_div_of_nonneg_left hA hZ upper)

/-- A fixed uniform selects this same half-open token interval for every enclosed partition. -/
theorem fixed_cdf_token_certificate {a b u lo Z hi : ℝ} (hu : 0 ≤ u) (hZ : 0 < Z)
    (lower : lo ≤ Z) (upper : Z ≤ hi) (left : a ≤ u * lo) (right : u * hi < b) :
    a / Z ≤ u ∧ u < b / Z :=
  ⟨(div_le_iff₀ hZ).2 (left.trans (mul_le_mul_of_nonneg_left lower hu)),
    (lt_div_iff₀ hZ).2 ((mul_le_mul_of_nonneg_left upper hu).trans_lt right)⟩

end

end MLResearch.DistributedSamplingAndVocabBounds
