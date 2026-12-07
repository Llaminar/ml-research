/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.DistributedSamplingAndVocabBounds
import MLResearch.GDNUndoLogAndSelfSpeculation
import MLResearch.ContinuousBatchingAndPLEPacking
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Data.List.MinMax

/-!
# Constrained token bridges and stopping parallel reasoning

A bridge certifies conditional token IDs at successive causal histories. Ranked pair
merges give executable witnesses for changing those histories at a byte boundary.
Plurality certificates quantify over all completions. Statistical certificates use a
finite product law and certify a population comparison. The wave model checks a
persistent lock at completed wave boundaries and resolves final ties at the horizon.
-/

namespace MLResearch.ConstrainedBridgesAndReasoningStop

open Finset

variable {α σ : Type*} {m : ℕ}

/-! ## Certified token bridges -/

/-- Conditional law on a legal token set, with explicit failure at zero mass. -/
noncomputable def maskedLaw [DecidableEq α] (p : α → ℝ) (A : Finset α) : Option (α → ℝ) :=
  let z := ∑ u ∈ A, p u
  if z = 0 then none else some fun v => if v ∈ A then p v / z else 0

/-- The whole conditional row, including every ID outside the singleton. -/
theorem singleton_mask_law [DecidableEq α] (p : α → ℝ) (a : α) (hp : 0 < p a) :
    maskedLaw p {a} = some (fun v => if v = a then 1 else 0) := by
  simp [maskedLaw, hp.ne']
  funext v
  by_cases h : v = a <;> simp [h, hp.ne']

/-- Each row may depend on the entire preceding history of this particular path. -/
theorem singleton_bridge_product [DecidableEq α] {k : ℕ} (p q : Fin k → α → ℝ)
    (a : Fin k → α) (hp : ∀ j, 0 < p j (a j))
    (hq : ∀ j, maskedLaw (p j) {a j} = some (q j)) : (∏ j, q j (a j)) = 1 := by
  apply prod_eq_one
  intro j _
  have h := Option.some.inj ((hq j).symm.trans (singleton_mask_law _ _ (hp j)))
  simpa using congrFun h (a j)

/-- Any block kernel with the empty and causal head equations refines serial decoding.
On a nonempty bridge, one block invocation saves exactly the length of the tail. -/
theorem causal_block_refinement (F : σ → α → σ) (blockStep : σ → List α → σ)
    (empty : ∀ s, blockStep s [] = s)
    (step : ∀ s a tail, blockStep s (a :: tail) = blockStep (F s a) tail)
    (s : σ) (toks : List α) :
    blockStep s toks = toks.foldl F s ∧
      (∀ a : α, (a :: toks).length - 1 = toks.length) := by
  refine ⟨?_, fun _ => rfl⟩
  induction toks generalizing s with
  | nil => exact empty s
  | cons a tail ih => exact (step s a tail).trans (ih _)

/-- Additive latency in units of one serial call. An empty bridge family costs zero. -/
theorem bridge_speedup_identity {T K f C : ℝ} (hT : 0 < T) (cover : K = f * T)
    (emptyCost : K = 0 → C = 0) :
    T / (T - K + C) = 1 / (1 - f + f * (C / K)) := by
  by_cases hK : K = 0
  · have hf : f = 0 := (mul_eq_zero.mp (cover.symm.trans hK)).resolve_right hT.ne'
    simp [hf, hK, emptyCost hK, hT.ne']
  have den : 1 - f + f * (C / K) = (T - K + C) / T := by
    field_simp [hK, hT.ne']
    rw [cover]
    ring
  rw [den, one_div_div]

/-- Five cheap blocks accelerate decoding. Two unequal-cost blocks save calls while
increasing total latency. Ratios use exact rational arithmetic. -/
theorem bridge_latency_examples :
    (100 : ℚ) / (100 - 5 * 8 + 5 * 2) = 10/7 ∧
    (16 : ℚ) / (16 - (2 + 6) + (1 + 9)) = 8/9 ∧
    (16 : ℚ) / (16 - (2 + 6) + 2) = 8/5 := by norm_num

/-! ## Ranked byte-pair merges -/

/-- One pass of a ranked rule, replacing disjoint adjacent pairs from the left. -/
def mergePair [DecidableEq α] (left right joined : α) : List α → List α
  | [] => []
  | [x] => [x]
  | x :: y :: rest =>
    if x = left ∧ y = right then joined :: mergePair left right joined rest
    else x :: mergePair left right joined (y :: rest)

/-- These two rules, in rank order, only create tokens inert for the earlier rule. -/
def abcEncode (bytes : List String) : List String :=
  mergePair "b" "c" "bc" (mergePair "a" "b" "ab" bytes)

/-- Leaves of the raw autoregressive tree, including the off-path last token. -/
def abcLeaves : List (List String × ℚ) :=
  [(["a", "bc"], 1/4 * (1/2)), (["a", "b", "c"], 1/4 * (1/2) * 1),
   (["ab", "c"], 3/4 * (2/3)), (["ab", "a"], 3/4 * (1/3))]

/-- Probability of a decidable event on the raw token histories. -/
def abcMass (event : List String → Bool) : ℚ :=
  (abcLeaves.map fun (path, mass) => if event path then mass else 0).sum

/-- Same bytes, different ranked encodings, raw path masses and next-marker laws.
The mixture conditions on the spelling event in the full normalized raw tree. -/
theorem bpe_boundary_probability_witness :
    let appendIds := abcEncode ["a"] ++ abcEncode ["b", "c"]
    let canonical := abcEncode ["a", "b", "c"]
    let splitIds := ["a", "b", "c"]
    let spells := fun path => String.join path == "abc"
    let marker := fun path => path == ["a", "bc"]
    let mass := fun ids => abcMass (· == ids)
    appendIds = ["a", "bc"] ∧ canonical = ["ab", "c"] ∧
    String.join appendIds = "abc" ∧ String.join canonical = "abc" ∧ String.join splitIds = "abc" ∧
    abcMass (fun _ => true) = 1 ∧ mass appendIds = 1/8 ∧ mass appendIds < mass canonical ∧
    mass canonical = 1/2 ∧ mass splitIds = 1/8 ∧ abcMass spells = 3/4 ∧
    abcMass (fun p => p == appendIds && marker p) / mass appendIds = 1 ∧
    abcMass (fun p => p == canonical && marker p) / mass canonical = 0 ∧
    abcMass (fun p => spells p && marker p) / abcMass spells = 1/6 := by decide +kernel

/-- The two base bytes are ASCII a and b. Each nonzero ID encodes an a-run ending in b. -/
def suffixBytes : ℕ → List UInt8
  | 0 => [97]
  | j+1 => List.replicate j 97 ++ [98]

/-- ID zero spells the byte a. ID j+1 spells j copies of a followed by the byte b.
Starting at rank j, apply k rules of the form (0,j+1) ↦ j+2 in increasing rank. -/
def suffixEncode (j : ℕ) : ℕ → List ℕ → List ℕ
  | 0, ids => ids
  | k + 1, ids => suffixEncode (j + 1) k (mergePair 0 (j + 1) (j + 2) ids)

private theorem merge_plain (j n : ℕ) :
    mergePair 0 (j+1) (j+2) (List.replicate n 0) = List.replicate n 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    cases n with
    | zero => rfl
    | succ n =>
      simpa only [List.replicate_succ, mergePair, Nat.zero_ne_add_one, and_false, ite_false]
        using congrArg (0 :: ·) ih

private theorem merge_last (j n : ℕ) :
    mergePair 0 (j+1) (j+2) (List.replicate (n+1) 0 ++ [j+1]) =
      List.replicate n 0 ++ [j+2] := by
  induction n with
  | zero => simp [List.replicate_succ, mergePair]
  | succ n ih =>
    simpa only [List.replicate_succ, List.cons_append, mergePair, Nat.zero_ne_add_one,
      and_false, ite_false] using congrArg (0 :: ·) ih

/-- A finite k-rule vocabulary over two base bytes loses all k committed IDs on
one appended byte. The old and new tokenizations have no common first ID. -/
theorem unbounded_bpe_rollback (k : ℕ) (hk : 1 ≤ k) :
    let old := List.replicate k 0
    suffixEncode 0 k old = old ∧ old.length = k ∧
    suffixEncode 0 k (old ++ [1]) = [k+1] ∧
    (suffixEncode 0 k (old ++ [1])).flatMap suffixBytes = old.flatMap suffixBytes ++ [98] ∧
    (suffixEncode 0 k old).head? ≠ (suffixEncode 0 k (old ++ [1])).head? := by
  have plain (n j count : ℕ) :
      suffixEncode j count (List.replicate n 0) = List.replicate n 0 := by
    induction count generalizing j with
    | zero => rfl
    | succ count ih => rw [suffixEncode, merge_plain, ih]
  have joined (n j : ℕ) :
      suffixEncode j n (List.replicate n 0 ++ [j+1]) = [j+n+1] := by
    induction n generalizing j with
    | zero => rfl
    | succ n ih =>
      rw [suffixEncode, merge_last, ih]
      congr 2
      omega
  dsimp only
  rw [plain, show 1 = 0 + 1 from rfl, joined, Nat.zero_add]
  refine ⟨rfl, List.length_replicate, rfl, ?_, ?_⟩
  · simp [List.flatMap_replicate, suffixBytes]
  obtain ⟨l, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : k ≠ 0)
  simp [List.replicate_succ]

/-! ## Shard-local grammar filtering -/

/-- Tokens with both grammar permission and positive model weight. -/
noncomputable def activeTokens (M : α → Prop) [DecidablePred M] (w : α → ℝ)
    (V : Finset α) : Finset α := V.filter fun v => M v ∧ 0 < w v

/-- Local filtering reconstructs the dense input to the distributed sampling laws
and preserves disjointness. Any exact reduction on disjoint shards therefore inherits
mask commutation, including the greedy, top-k, shifted-mass, min-p, nucleus and
rejection reductions with the same processing order. Each rank needs its own mask slice. -/
theorem active_tokens_shard_union [DecidableEq α] {ι : Type*} (M : α → Prop) [DecidablePred M]
    (w : α → ℝ) (A B : Finset α) (P : Finset ι) (shard : ι → Finset α) :
    activeTokens M w (A ∪ B) = activeTokens M w A ∪ activeTokens M w B ∧
    (Disjoint A B → Disjoint (activeTokens M w A) (activeTokens M w B)) ∧
    activeTokens M w (P.biUnion shard) = P.biUnion (fun p => activeTokens M w (shard p)) ∧
    (∀ {β : Type*} (dense : Finset α → β) (reduce : (ι → Finset α) → β),
      (∀ S, Set.PairwiseDisjoint (↑P) S → reduce S = dense (P.biUnion S)) →
      Set.PairwiseDisjoint (↑P) shard →
      reduce (fun p => activeTokens M w (shard p)) = dense (activeTokens M w (P.biUnion shard))) := by
  classical
  have unionEq : activeTokens M w (P.biUnion shard) =
      P.biUnion (fun p => activeTokens M w (shard p)) := by
    ext v
    simp [activeTokens, ← exists_and_right, and_assoc]
  refine ⟨filter_union _ _ _, fun h => h.mono (filter_subset ..) (filter_subset ..),
    unionEq, ?_⟩
  intro β dense reduce exactReduction disjointShards
  rw [unionEq]
  apply exactReduction
  intro i hi j hj hij
  exact (disjointShards hi hj hij).mono (filter_subset ..) (filter_subset ..)

/-- The cover may overlap. Nonnegativity makes a zero global normalizer equivalent
to a zero count of legal positive-weight IDs on every rank. -/
theorem masked_feasibility_iff {ι : Type*} [Fintype α] (M : α → Prop) [DecidablePred M]
    (w : α → ℝ) (hw : ∀ v, 0 ≤ w v) (shard : ι → Finset α)
    (cover : ∀ v, ∃ p, v ∈ shard p) :
    (∑ v, if M v then w v else 0) = 0 ↔ ∀ p, (activeTokens M w (shard p)).card = 0 := by
  rw [sum_eq_zero_iff_of_nonneg (fun v _ => by split <;> simp [hw])]
  constructor
  · intro h p
    apply card_eq_zero.mpr
    apply eq_empty_iff_forall_notMem.mpr
    intro v hv
    obtain ⟨_, hm, hp⟩ := mem_filter.mp hv
    exact hp.ne' (by simpa [hm] using h v (mem_univ v))
  · intro h v _
    split_ifs with hm
    · obtain ⟨p, hp⟩ := cover v
      apply le_antisymm _ (hw v)
      by_contra! pos
      have hv : v ∈ activeTokens M w (shard p) := mem_filter.mpr ⟨hp, hm, pos⟩
      simp [card_eq_zero.mp (h p)] at hv
    · rfl

/-- A legal singleton can have zero mass. Packed mask and count payloads are
per row, before collective transport overhead. -/
theorem qfn_mask_guard_and_bytes :
    let w : Bool → ℝ := fun b => if b then 0 else 1
    let A : Finset Bool := {true}
    A.Nonempty ∧ maskedLaw w A = none ∧ activeTokens (· ∈ A) w univ = ∅ ∧
    248320 / 8 = (31040 : ℕ) ∧ 248320 / 4 / 8 = (7760 : ℕ) ∧
    248320 / 8 / 8 = (3880 : ℕ) ∧ 248320 < 2^32 ∧ 32 / 8 = (4 : ℕ) := by
  refine ⟨⟨true, by simp⟩, by simp [maskedLaw], ?_, by decide, by decide, by decide,
    by decide, by decide⟩
  ext b
  cases b <;> simp [activeTokens]

/-- Take the shortest prefix covering the requested mass of a descending weight list. -/
def nucleusPrefix (w : α → ℚ) (need : ℚ) : List α → List α
  | [] => []
  | v :: vs => if need ≤ 0 then [] else v :: nucleusPrefix w (need - w v) vs

/-- Truncating before a grammar mask can remove every legal candidate. -/
theorem nucleus_mask_order_witness :
    let w : Fin 3 → ℚ := ![9, 2, 1]
    let legal := fun v : Fin 3 => v != 0
    let ids : List (Fin 3) := [0, 1, 2]
    let nucleus := fun xs : List (Fin 3) => nucleusPrefix w ((xs.map w).sum / 2) xs
    (nucleus ids).filter legal = [] ∧ nucleus (ids.filter legal) = [1] := by decide +kernel

/-- Both input laws sum to one. Restricting their positive difference and taking
the positive difference of their masked conditional laws give different residuals. -/
theorem rejection_mask_order_witness :
    let p : Fin 3 → ℚ := ![1/2, 1/3, 1/6]
    let q : Fin 3 → ℚ := ![1/4, 1/4, 1/2]
    let normalize := fun (s : Fin 3 → ℚ) i => s i / (s 0 + s 1)
    let residual := fun (s t : Fin 3 → ℚ) i => max (s i - t i) 0
    (∑ i, p i) = 1 ∧ (∑ i, q i) = 1 ∧
    (residual p q 0, residual p q 1) = (1/4, 1/12) ∧
    (residual (normalize p) (normalize q) 0, residual (normalize p) (normalize q) 1) =
      (1/10, 0) := by norm_num [Fin.sum_univ_succ]

/-! ## Deterministic plurality certificates -/

/-- All rivals lose even when given the entire remaining vote budget. -/
def strictLock (c : Fin m → ℕ) (a : Fin m) (r : ℕ) : Prop :=
  ∀ b ≠ a, c b + r < c a

/-- A worst-case tie suffices precisely against a rival with larger ID. -/
def canonicalLock (c : Fin m → ℕ) (a : Fin m) (r : ℕ) : Prop :=
  ∀ b ≠ a, c b + r < c a ∨ (c a = c b + r ∧ a.val < b.val)

private theorem votes_le_total (c : Fin m → ℕ) (a : Fin m) : c a ≤ ∑ b, c b :=
  single_le_sum (fun b _ => Nat.zero_le (c b)) (mem_univ a)

/-- Every completion has the same strict winner exactly when the worst rival loses. -/
theorem strict_plurality_lock_iff (c : Fin m → ℕ) (a : Fin m) (r : ℕ) :
    (∀ comp : Fin m → ℕ, ∑ i, comp i = r →
      ∀ b ≠ a, c b + comp b < c a + comp a) ↔ strictLock c a r := by
  constructor
  · intro h b hb
    simpa [Ne.symm hb] using h (fun i => if i = b then r else 0) (by simp) b hb
  · intro h comp total b hb
    have := (votes_le_total comp b).trans_eq total
    have := h b hb
    omega

/-- The extremal completion gives a separate necessary tie test for every rival. -/
theorem canonical_plurality_lock_iff (c : Fin m → ℕ) (a : Fin m) (r : ℕ) :
    (∀ comp : Fin m → ℕ, ∑ i, comp i = r → ∀ b ≠ a,
      c b + comp b < c a + comp a ∨ (c a + comp a = c b + comp b ∧ a.val < b.val)) ↔
    canonicalLock c a r := by
  constructor
  · intro h b hb
    simpa [Ne.symm hb] using h (fun i => if i = b then r else 0) (by simp) b hb
  · intro h comp total b hb
    have := (votes_le_total comp b).trans_eq total
    have := h b hb
    omega

/-- Tied runner-up IDs must all be considered. Both examples give explicit
adversarial completions and exhibit the winner after the tie is resolved. -/
theorem runner_up_and_binary_witness :
    let c : Fin 3 → ℕ := ![1, 3, 1]
    let d : Fin 3 → ℕ := ![2, 0, 0]
    let u : Fin 2 → ℕ := ![1, 2]
    c 1 = c 2 + 2 ∧ (1 : Fin 3) < 2 ∧ ¬canonicalLock c 1 2 ∧
    (∑ i, d i) = 2 ∧ c + d = ![3, 3, 1] ∧ canonicalLock (c + d) 0 0 ∧
    ¬canonicalLock u 1 1 ∧ ¬strictLock u 1 1 ∧
    canonicalLock (u + ![1, 0]) 0 0 := by
  dsimp only
  unfold canonicalLock strictLock
  decide +kernel

/-- Three identical votes lock plurality. If ties in reward favor earlier samples,
a final opposing answer can lose or win the reward comparison on the same votes. -/
theorem reward_ranked_witness :
    strictLock (![3, 0] : Fin 2 → ℕ) 0 1 ∧
    let observed := List.replicate 3 ((0 : Fin 2), (7 : ℕ))
    let winner := fun score : ℕ =>
      ((observed ++ [((1 : Fin 2), score)]).argmax Prod.snd).map Prod.fst
    winner 6 = some 0 ∧ winner 8 = some 1 := by
  unfold strictLock
  decide

/-- With at least two eligible answers, arbitrary counts cannot lock before the
half-horizon bounds. The total includes all observed votes. -/
theorem earliest_lock_bounds (hm : 2 ≤ m) (c : Fin m → ℕ) (a : Fin m) {n N : ℕ}
    (total : ∑ i, c i = n) (hn : n ≤ N) :
    (strictLock c a (N-n) → N / 2 + 1 ≤ n) ∧
    (canonicalLock c a (N-n) → (N+1) / 2 ≤ n) := by
  have : Nontrivial (Fin m) := Fintype.one_lt_card_iff_nontrivial.mp (by simpa using (show 1 < m from hm))
  obtain ⟨b, hb⟩ := exists_ne a
  have := (votes_le_total c a).trans_eq total
  exact ⟨fun h => by have := h b hb; omega, fun h => by have := h b hb; omega⟩

/-- Unanimous votes for ID zero attain both bounds for any number of rivals. -/
theorem unanimous_lock_attainment (hm : 2 ≤ m) {n N : ℕ} (hn : n ≤ N) :
    let a : Fin m := ⟨0, by omega⟩
    let c := fun b : Fin m => if b = a then n else 0
    (strictLock c a (N-n) ↔ N / 2 + 1 ≤ n) ∧
    (canonicalLock c a (N-n) ↔ (N+1) / 2 ≤ n) := by
  intro a c
  obtain ⟨hs, hc⟩ := earliest_lock_bounds hm c a (by simp [c]) hn
  refine ⟨⟨hs, fun h b hb => ?_⟩, ⟨hc, fun h b hb => ?_⟩⟩
  · simp [c, hb]
    omega
  · have hpos : a.val < b.val := by
      change 0 < b.val
      have hne : b.val ≠ 0 := fun e => hb (Fin.ext e)
      omega
    simp [c, hb]
    omega

/-- On the half-and-half path, canonical stopping first fires at 32. Strict
stopping reaches the horizon fallback at 64 with a tied final tally. -/
theorem panel64_ceiling_and_tie_path :
    let c := fun n : ℕ => (![min n 32, n-32] : Fin 2 → ℕ)
    64 / 2 + 1 = (33 : ℕ) ∧ (64+1) / 2 = (32 : ℕ) ∧
    (64-33 : ℚ) / 64 = 31/64 ∧ (31 : ℚ) / 64 * 100 = 48.4375 ∧
    (64-32 : ℚ) / 64 * 100 = 50 ∧
    (∀ n ≤ 64, canonicalLock (c n) 0 (64-n) ↔ 32 ≤ n) ∧
    (∀ n ≤ 64, ∀ a, ¬strictLock (c n) a (64-n)) ∧ c 64 = ![32, 32] := by
  refine ⟨by decide, by decide, by norm_num, by norm_num, by norm_num, ?_, ?_, rfl⟩
  · intro n hn
    simp [canonicalLock, Fin.forall_fin_two]
    omega
  · intro n hn a
    fin_cases a <;> simp [strictLock, Fin.forall_fin_two] <;> omega

/-! ## Statistical certificates on finite sample spaces -/

private theorem cosh_gaussian_bound (t : ℝ) : Real.cosh t ≤ Real.exp (t^2/2) := by
  have series (x : ℝ) : HasSum (fun k : ℕ => x^k / k.factorial) (Real.exp x) := by
    rw [Real.exp_eq_exp_ℝ]
    exact NormedSpace.expSeries_div_hasSum_exp x
  let term := fun k : ℕ => (t^k / k.factorial + (-t)^k / k.factorial) / 2
  have total : HasSum term (Real.cosh t) := by
    rw [Real.cosh_eq]
    exact ((series t).add (series (-t))).div_const 2
  have even : Summable (fun k => term (2*k)) :=
    total.summable.comp_injective (fun a b h => by omega)
  have odd (k : ℕ) : term (2*k+1) = 0 := by simp [term, pow_succ, pow_mul, neg_div]
  have splitSum := tsum_even_add_odd (f := term) even (by simp [odd])
  rw [total.tsum_eq, show (∑' k, term (2*k+1)) = 0 by simp [odd], add_zero] at splitSum
  rw [← splitSum, ← (series (t^2/2)).tsum_eq]
  apply even.tsum_le_tsum _ (series _).summable
  intro k
  have fac : (2 : ℝ)^k * k.factorial ≤ (2*k).factorial := by
    exact_mod_cast Nat.two_pow_mul_factorial_le_factorial_two_mul k
  calc
    term (2*k) = (t^2)^k / (2*k).factorial := by simp [term, pow_mul]
    _ ≤ (t^2)^k / (2^k * k.factorial) := by gcongr
    _ = (t^2/2)^k / k.factorial := by rw [div_pow, div_div]

/-- Hoeffding's one-sided MGF under a nonpositive mean. The chord of the exponential
on the entire interval also covers the zero outcomes of multiclass comparisons. -/
theorem bounded_null_mgf [Fintype α] (p X : α → ℝ) (hp : ∀ i, 0 ≤ p i)
    (unitMass : ∑ i, p i = 1) (bounded : ∀ i, |X i| ≤ 1) (nullMean : ∑ i, p i * X i ≤ 0)
    {t : ℝ} (ht : 0 ≤ t) : (∑ i, p i * Real.exp (X i * t)) ≤ Real.exp (t^2/2) := by
  have hs : 0 ≤ Real.sinh t := by
    rw [Real.sinh_eq]
    exact div_nonneg (sub_nonneg.mpr (Real.exp_le_exp.mpr (by linarith))) (by norm_num)
  calc
    _ ≤ ∑ i, p i * (Real.cosh t + X i * Real.sinh t) :=
      sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
        (Real.exp_mul_le_cosh_add_mul_sinh (bounded i) t) (hp i)
    _ = Real.cosh t + (∑ i, p i * X i) * Real.sinh t := by
      simp_rw [mul_add, ← mul_assoc, sum_add_distrib, ← sum_mul, unitMass, one_mul]
    _ ≤ Real.cosh t := by linarith [mul_nonpos_of_nonpos_of_nonneg nullMean hs]
    _ ≤ _ := cosh_gaussian_bound t

/-- Under independent draws from the finite null law, sum the *actual path masses*
of all upper-tail histories. Exponential Markov at t/n gives the stated exponent. -/
theorem independent_vote_hoeffding_tail [Fintype α] (p X : α → ℝ) (hp : ∀ i, 0 ≤ p i)
    (unitMass : ∑ i, p i = 1) (bounded : ∀ i, |X i| ≤ 1) (nullMean : ∑ i, p i * X i ≤ 0)
    {n : ℕ} (hn : 0 < n) {t : ℝ} (ht : 0 ≤ t) :
    (∑ path : Fin n → α, if t ≤ ∑ i, X (path i) then ∏ i, p (path i) else 0) ≤
      Real.exp (-(t^2) / (2*n)) := by
  classical
  let s := t / n
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hs : 0 ≤ s := div_nonneg ht hn'.le
  have tilt := bounded_null_mgf p X hp unitMass bounded nullMean hs
  apply (le_of_mul_le_mul_right _ (Real.exp_pos (s*t)))
  calc
    _ ≤ ∑ path : Fin n → α, ∏ i, (p (path i) * Real.exp (X (path i) * s)) := by
      rw [sum_mul]
      apply sum_le_sum
      intro path _
      rw [prod_mul_distrib, ← Real.exp_sum, ← sum_mul]
      split_ifs with crosses
      · exact mul_le_mul_of_nonneg_left
          (Real.exp_le_exp.mpr (by simpa [mul_comm s] using mul_le_mul_of_nonneg_right crosses hs))
          (prod_nonneg fun i _ => hp (path i))
      · rw [zero_mul]
        exact mul_nonneg (prod_nonneg fun i _ => hp (path i)) (Real.exp_pos _).le
    _ = (∑ i, p i * Real.exp (X i * s)) ^ n := (Fintype.sum_pow (fun i => p i * Real.exp (X i * s)) n).symm
    _ ≤ (Real.exp (s^2/2))^n :=
      pow_le_pow_left₀ (sum_nonneg fun i _ => mul_nonneg (hp i) (Real.exp_pos _).le) tilt _
    _ = Real.exp (-(t^2) / (2*n)) * Real.exp (s*t) := by
      rw [← Real.exp_nat_mul, ← Real.exp_add]
      congr 1
      dsimp [s]
      field_simp
      ring

/-- A nonnegative observed lead crosses the square-root boundary exactly when its
exponential tail bound fits the per-test budget. K may be 2, 2N or m(m−1)N. -/
theorem hoeffding_threshold_iff {n D K δ : ℝ} (hn : 0 < n) (hD : 0 ≤ D)
    (hK : 0 < K) (hδ : 0 < δ) :
    Real.sqrt (2*n*Real.log (K/δ)) ≤ D ↔ Real.exp (-(D^2)/(2*n)) ≤ δ/K := by
  rw [Real.sqrt_le_iff, and_iff_right hD, ← Real.log_le_log_iff (Real.exp_pos _) (div_pos hδ hK),
    Real.log_exp, Real.log_div hδ.ne' hK.ne', Real.log_div hK.ne' hδ.ne',
    div_le_iff₀ (by positivity : 0 < 2*n)]
  constructor <;> intro h <;> linarith

/-- Union budget on a common path space. The tests may share every draw, as in
repeated looks or ordered rival comparisons of a data-selected winner. -/
private theorem finite_union_budget {ι : Type*} [DecidableEq α] (tests : Finset ι)
    (bad : ι → Finset α) (mass : α → ℝ) (hm : ∀ x, 0 ≤ mass x) {δ : ℝ} (hδ : 0 ≤ δ)
    (perTest : ∀ i ∈ tests, ∑ x ∈ bad i, mass x ≤ δ / tests.card) :
    ∑ x ∈ tests.biUnion bad, mass x ≤ δ := by
  classical
  have unionBound (s : Finset ι) :
      ∑ x ∈ s.biUnion bad, mass x ≤ ∑ i ∈ s, ∑ x ∈ bad i, mass x := by
    induction s using Finset.induction_on with
    | empty => simp
    | @insert i s hi ih =>
      rw [biUnion_insert, sum_insert hi]
      have h := sum_union_inter (s₁ := bad i) (s₂ := s.biUnion bad) (f := mass)
      linarith [sum_nonneg (s := bad i ∩ s.biUnion bad) (fun x _ => hm x)]
  apply (unionBound tests).trans
  calc
    _ ≤ ∑ _i ∈ tests, δ / tests.card := sum_le_sum perTest
    _ ≤ δ := by
      by_cases h : tests.card = 0
      · simpa [h] using hδ
      · rw [sum_const, nsmul_eq_mul, mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr h)]

/-- Every ordered pair of distinct answers is tested at each allowed look. -/
def voteTests (m looks : ℕ) : Finset ((Fin m × Fin m) × Fin looks) :=
  (univ : Finset (Fin m)).offDiag ×ˢ univ

/-- A simultaneous bound on the mass of paths issuing any false declaration.
One binary look costs two tests, a binary horizon costs twice its length, and
a multiclass horizon counts every ordered pair at every look. -/
theorem false_declaration_union_bound [DecidableEq α] (m looks : ℕ)
    (bad : (Fin m × Fin m) × Fin looks → Finset α) (mass : α → ℝ)
    (hm : ∀ x, 0 ≤ mass x) {δ : ℝ} (hδ : 0 ≤ δ)
    (perTest : ∀ i ∈ voteTests m looks, ∑ x ∈ bad i, mass x ≤ δ / (m * (m-1) * looks : ℕ)) :
    (voteTests 2 1).card = 2 ∧ (voteTests 2 looks).card = 2 * looks ∧
    (voteTests m looks).card = m * (m-1) * looks ∧
    ∑ x ∈ (voteTests m looks).biUnion bad, mass x ≤ δ := by
  have count (a L : ℕ) : (voteTests a L).card = a * (a-1) * L := by
    simp [voteTests, offDiag_card, Nat.mul_sub]
  refine ⟨by rw [count], by rw [count], count _ _, ?_⟩
  exact finite_union_budget _ bad mass hm hδ (by rwa [count])

/-- The binary likelihood ratio has nonnegative factors and contracts in one step
under the null. The fair null has equality. Five unanimous draws miss the
two-direction threshold at the specified alternative, and six exceed it. -/
theorem ville_step_and_six_votes {p q : ℝ} (hp : 0 ≤ p) (hn : p ≤ 1/2)
    (hq : 1/2 < q) (hu : q ≤ 1) :
    let factor := fun (p q : ℝ) => p*(2*q) + (1-p)*(2*(1-q))
    0 ≤ 2*q ∧ 0 ≤ 2*(1-q) ∧ 0 ≤ factor p q ∧ factor p q ≤ 1 ∧ factor (1/2) q = 1 ∧
    (2*(19/20 : ℝ))^5 < 2/(1/20) ∧ 2/(1/20 : ℝ) = 40 ∧ 40 < (19/10 : ℝ)^6 := by
  dsimp only
  refine ⟨by linarith, by linarith, ?_, ?_, by ring, by norm_num, by norm_num, by norm_num⟩
  · exact add_nonneg (mul_nonneg hp (by linarith)) (mul_nonneg (by linarith) (by linarith))
  · nlinarith [mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hn) (sub_nonneg.mpr hq.le)]

/-! ## Shared prefixes and completed waves -/

/-- A shared prompt has the same folded state in every branch. For any positive
prompt FLOP cost the independent/shared ratio is N, even for a nonlinear cost
function. Sharing removes one logical prompt copy per additional branch. -/
theorem shared_prefix_compute_and_slots (F : σ → α → σ) (initial : σ) (prompt : List α)
    (suffix : ℕ → List α) (N gen : ℕ) (hN : 1 ≤ N) (flops : ℕ → ℝ)
    (hf : 0 < flops prompt.length) :
    (∀ i < N, (prompt ++ suffix i).foldl F initial =
      (suffix i).foldl F (prompt.foldl F initial)) ∧
    (N * flops prompt.length) / flops prompt.length = N ∧
    N * (prompt.length + gen) - (prompt.length + N*gen) = (N-1)*prompt.length := by
  refine ⟨fun _ _ => List.foldl_append, mul_div_cancel_right₀ _ hf.ne', ?_⟩
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : N ≠ 0)
  simp only [Nat.succ_mul, Nat.mul_add, Nat.succ_sub_one]
  omega

/-- With a quartet-aligned shared prompt, each active branch reserves a private
QSA tail. GDN states are fully materialized, with an optional extra retained root. -/
theorem qfn_shared_hybrid_memory :
    let image := 36*48*128*128*4 + 3*(36*(16+16+48)*128*4)
    let prompt := 4096
    let gen := 256
    let shared := fun W => W * image + 24576 * (prompt + W*gen) +
      6144 * (prompt/4 + W * MTPTileAndThroughput.passes gen 4) + 24576*W
    image = 117669888 ∧ 63 * image = 7413202944 ∧
    64 * image = 7530872832 ∧ 8 * image = 941359104 ∧ (8+1)*image = 1059028992 ∧
    64 * prompt = 262144 ∧ 64*(prompt+gen) = 278528 ∧ prompt+64*gen = 20480 ∧
    8 * ContinuousBatchingAndPLEPacking.requestBytes image 24576 (prompt+gen) = 1850671104 ∧
    shared 8 = 1101987840 ∧ shared 64 = 8067219456 := by
  exact ⟨GDNUndoLogAndSelfSpeculation.qfn_snapshot_and_undo_bytes.2.2.2.1, by decide⟩

/-- Total completed chains after rounding the sequential stop to a wave boundary. -/
def waveCost (N W τ : ℕ) : ℕ := min N (W * MTPTileAndThroughput.passes τ W)

/-- The rounded cost is the *first* eligible checkpoint, including the final short
wave, and completes at most W−1 extra chains. -/
theorem wave_stopping_rounding {τ N W : ℕ} (hτ : 1 ≤ τ) (cap : τ ≤ N) (width : 1 ≤ W) :
    IsLeast {c : ℕ | τ ≤ c ∧ c ≤ N ∧ (c = N ∨ W ∣ c)} (waveCost N W τ) ∧
    τ ≤ waveCost N W τ ∧ waveCost N W τ ≤ min N (τ+W-1) := by
  obtain ⟨before, cover⟩ := MTPTileAndThroughput.passes_spec τ W hτ width
  rw [Nat.sub_mul, one_mul, Nat.mul_comm _ W] at before
  rw [Nat.mul_comm] at cover
  have lower : τ ≤ waveCost N W τ := le_min cap cover
  refine ⟨⟨⟨lower, min_le_left .., ?_⟩, ?_⟩, lower, le_min (min_le_left ..) ?_⟩
  · rcases le_total N (W * MTPTileAndThroughput.passes τ W) with h | h
    · exact Or.inl (min_eq_left h)
    · right
      rw [waveCost, min_eq_right h]
      exact dvd_mul_right W _
  · rintro c ⟨hc, _, rfl | ⟨j, rfl⟩⟩
    · exact min_le_left ..
    · apply (min_le_right ..).trans
      apply Nat.mul_le_mul_left
      exact (MTPTileAndThroughput.passes_le_iff _ _ _ width).mpr (by simpa [mul_comm] using hc)
  · apply (min_le_right ..).trans
    omega

/-- A strict 64-panel lock or horizon fallback always launches both width-32 waves.
The earliest unanimous strict lock launches five width-eight waves. -/
theorem wave32_no_saving :
    (∀ τ : ℕ, 33 ≤ τ → τ ≤ 64 → waveCost 64 32 τ = 64) ∧
    (∀ (c : Fin m → ℕ) (a : Fin m) (τ : ℕ), 2 ≤ m → τ ≤ 64 → ∑ i, c i = τ →
      (strictLock c a (64-τ) ∨ τ = 64) → waveCost 64 32 τ = 64) ∧
    waveCost 64 8 33 = 40 := by
  have full (τ : ℕ) (h : 33 ≤ τ) (cap : τ ≤ 64) : waveCost 64 32 τ = 64 := by
    unfold waveCost MTPTileAndThroughput.passes
    omega
  refine ⟨full, ?_, rfl⟩
  intro c a τ hm cap total stop
  rcases stop with h | rfl
  · exact full τ ((earliest_lock_bounds hm c a total cap).1 h) cap
  · rfl

end MLResearch.ConstrainedBridgesAndReasoningStop
