/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.MTPPrefixTree
import MLResearch.GDNUndoLogAndSelfSpeculation

/-!
# Jacobi decoding, multi-draft verification, and path allocation

A causal window has a unique serial solution. Independent passes, independent
draft proposals, and independent physical paths are modeled separately below.
Probability tables use lexicographic token order, with rows indexed by the first token.
-/

namespace MLResearch.JacobiDecodingAndMultiDraftOT

open Finset
open scoped Topology

noncomputable section

variable {K V : ℕ} {Tok : Type*}

/-- The update at a position can inspect exactly its strict predecessors. -/
abbrev causalRule (K : ℕ) (Tok : Type*) :=
  ∀ j : Fin K, (∀ i : Fin K, i.val < j.val → Tok) → Tok

/-- Serial autoregressive evaluation, by recursion on the position. -/
def yStar (f : causalRule K Tok) (j : Fin K) : Tok :=
  f j fun i _ => yStar f i
termination_by j.val

/-- One simultaneous pass reads all predecessor tokens from the old window. -/
def jacobiStep (f : causalRule K Tok) (y : Fin K → Tok) (j : Fin K) : Tok :=
  f j fun i _ => y i

/-- Agreement on the first `n` positions, truncated by the window. -/
def agreePrefix (n : ℕ) (u v : Fin K → Tok) : Prop :=
  ∀ i : Fin K, i.val < n → u i = v i

/-- A simultaneous pass fixes at least the next coordinate of the serial solution. -/
theorem jacobi_prefix_fixation (f : causalRule K Tok) {n : ℕ} {y : Fin K → Tok}
    (h : agreePrefix n y (yStar f)) :
    agreePrefix (min K (n + 1)) (jacobiStep f y) (yStar f) := by
  intro j hj
  rw [yStar]
  apply congrArg (f j)
  funext i hi
  exact h i (by omega)

/-- Each additional pass extends any initially certified prefix. -/
theorem jacobi_iterate_prefix (f : causalRule K Tok) {n : ℕ} {y : Fin K → Tok}
    (h : agreePrefix n y (yStar f)) (s : ℕ) :
    agreePrefix (min K (n + s)) ((jacobiStep f)^[s] y) (yStar f) := by
  induction s with
  | zero => exact fun i hi => h i (by omega)
  | succ s ih =>
    rw [Function.iterate_succ_apply']
    exact fun i hi => jacobi_prefix_fixation f ih i (by omega)

/-- Every starting window reaches the serial trajectory by pass `K`. -/
theorem jacobi_converges (f : causalRule K Tok) (y : Fin K → Tok) :
    (jacobiStep f)^[K] y = yStar f := by
  have h : agreePrefix 0 y (yStar f) := fun i hi => (Nat.not_lt_zero i.val hi).elim
  exact funext fun i => jacobi_iterate_prefix f h K i (by simp [i.isLt])

/-- Two consecutive equal windows certify the unique fixed point. -/
theorem jacobi_fixed_iff (f : causalRule K Tok) (y : Fin K → Tok) :
    jacobiStep f y = y ↔ y = yStar f := by
  constructor
  · intro h
    exact (Function.iterate_fixed h K).symm.trans (jacobi_converges f y)
  · rintro rfl
    exact funext fun j => (yStar.eq_1 f j).symm

/-- Consecutive lucky matches extend the prefix available to the next pass. -/
theorem jacobi_lucky_matches (f : causalRule K Tok) (r l : ℕ) {y : Fin K → Tok}
    (h : agreePrefix (r + l) y (yStar f)) :
    agreePrefix (min K (r + l + 1)) (jacobiStep f y) (yStar f) :=
  jacobi_prefix_fixation f h

/-- Serial and parallel sampling agree for each realized per-position noise array. -/
theorem frozen_noise_pathwise {Noise : Type*} (g : Fin K → Noise)
    (sample : ∀ j : Fin K, Noise → (∀ i : Fin K, i.val < j.val → Tok) → Tok)
    (y : Fin K → Tok) :
    (jacobiStep (fun j => sample j (g j)))^[K] y = yStar (fun j => sample j (g j)) :=
  jacobi_converges _ _

/-- In serial-token time units, all executed passes together must cost less than the window. -/
theorem jacobi_speedup_iff (K m : ℕ) (c : ℝ) (hm : 0 < m) (hc : 0 < c) :
    1 < K / (m * c) ↔ m * c < K := by
  rw [lt_div_iff₀ (by positivity), one_mul]

/-- Token zero is forced at the head and each later position copies its predecessor. -/
def copyChain (K : ℕ) : causalRule K ℕ := fun j read =>
  if h : j.val = 0 then 0 else read ⟨j.val - 1, by omega⟩ (by simp; omega)

/-- The advancing zero prefix gives an exact worst case, including the empty window. -/
theorem copy_chain_sharp (K : ℕ) :
    (∀ s (j : Fin K), (jacobiStep (copyChain K))^[s] (fun _ => 1) j =
      if j.val < s then 0 else 1) ∧
    (∀ s, (jacobiStep (copyChain K))^[s] (fun _ => 1) = yStar (copyChain K) ↔ K ≤ s) := by
  have wave (s : ℕ) (j : Fin K) : (jacobiStep (copyChain K))^[s] (fun _ => 1) j =
      if j.val < s then 0 else 1 := by
    induction s generalizing j with
    | zero => simp
    | succ s ih =>
      rw [Function.iterate_succ_apply', jacobiStep, copyChain]
      split
      · rename_i h
        simp [h]
      · rw [ih]
        change (if j.val - 1 < s then 0 else 1) = _
        split_ifs <;> omega
  have serial (j : Fin K) : yStar (copyChain K) j = 0 := by
    rw [← jacobi_converges (copyChain K) (fun _ => 1), wave, ite_eq_left j.isLt]
  refine ⟨wave, fun s => ⟨?_, ?_⟩⟩
  · intro h
    by_contra! hs
    have e := congrFun h ⟨s, hs⟩
    simp [wave, serial] at e
  · intro hs
    exact funext fun j => by rw [wave, serial, ite_eq_left (lt_of_lt_of_le j.isLt hs)]

/-- Longest agreeing length, including zero as a possible answer. -/
def lcp (u v : Fin K → Tok) : ℕ := by
  classical
  exact ((range (K + 1)).filter fun n => agreePrefix n u v).sup id

/-- Teacher-forced checks along a candidate's own ancestors. -/
def verifiedLength (f : causalRule K Tok) (w : Fin K → Tok) : ℕ := lcp w (jacobiStep f w)

/-- Verification computes the exact common prefix, and retaining extra candidates is monotone. -/
theorem lookahead_pool_sound (f : causalRule K Tok) :
    (∀ w, verifiedLength f w = lcp w (yStar f)) ∧
    Monotone (fun pool : Finset (Fin K → Tok) => pool.sup (verifiedLength f)) := by
  refine ⟨fun w => ?_, monotone_sup _⟩
  have eqv (n : ℕ) : agreePrefix n w (jacobiStep f w) ↔ agreePrefix n w (yStar f) := by
    constructor
    · intro h i
      induction i using (measure (fun j : Fin K => j.val)).wf.induction with
      | h j ih =>
        intro hj
        rw [h j hj, yStar]
        apply congrArg (f j)
        funext k hk
        exact ih k hk (hk.trans hj)
    · intro h i hi
      exact (h i hi).trans (jacobi_prefix_fixation f h i (by have := i.isLt; omega)).symm
  classical
  simp only [verifiedLength, lcp, eqv]

/-! ## Fresh pass noise and stopping times -/

/-- First-token probabilities in the two-position example. -/
def firstLaw : Fin 2 → ℝ := ![3/4, 1/4]

/-- Second-token kernel with copy probability `c` and complementary flip probability. -/
def copyKernel (c : ℝ) (x y : Fin 2) : ℝ := if x = y then c else 1 - c

/-- The serial joint distribution uses the newly drawn first token. -/
def serialLaw (c : ℝ) (x y : Fin 2) : ℝ := firstLaw x * copyKernel c x y

/-- A fresh first draw is independent of the second update based on the old first token. -/
def freshPass (c : ℝ) (μ : Matrix (Fin 2) (Fin 2) ℝ) : Matrix (Fin 2) (Fin 2) ℝ := fun x y =>
  firstLaw x * ∑ i, (∑ j, μ i j) * copyKernel c i y

/-- Explicit joint table for two binary tokens. -/
def jointTable (a b c d : ℝ) : Matrix (Fin 2) (Fin 2) ℝ := !![a, b; c, d]

private theorem fresh_two (c : ℝ) (μ : Matrix (Fin 2) (Fin 2) ℝ)
    (hμ : ∑ i, ∑ j, μ i j = 1) (x y : Fin 2) :
    freshPass c (freshPass c μ) x y = firstLaw x * ∑ i, firstLaw i * copyKernel c i y := by
  have row (i : Fin 2) : ∑ j, freshPass c μ i j = firstLaw i := by
    simp only [Fin.sum_univ_two] at hμ ⊢
    fin_cases i <;> simp [freshPass, Fin.sum_univ_two, copyKernel, firstLaw] <;> linarith
  change firstLaw x * ∑ i, (∑ j, freshPass c μ i j) * copyKernel c i y = _
  simp only [row]

/-- With fresh noise, every fixed pass from the second onward has the same incorrect product law. -/
theorem fresh_copy_fixed_pass (μ : Matrix (Fin 2) (Fin 2) ℝ) (hμ : ∑ i, ∑ j, μ i j = 1)
    {s : ℕ} (hs : 2 ≤ s) :
    serialLaw 1 = jointTable (3/4) 0 0 (1/4) ∧
    (freshPass 1)^[s] μ = jointTable (9/16) (3/16) (3/16) (1/16) ∧
    (freshPass 1)^[s] μ ≠ serialLaw 1 := by
  have ar : serialLaw 1 = jointTable (3/4) 0 0 (1/4) := by
    funext x y
    fin_cases x <;> fin_cases y <;> norm_num [serialLaw, copyKernel, firstLaw, jointTable]
  have pass : (freshPass 1)^[s] μ = jointTable (9/16) (3/16) (3/16) (1/16) := by
    induction s, hs using Nat.le_induction with
    | base =>
      funext x y
      change freshPass 1 (freshPass 1 μ) x y = _
      rw [fresh_two _ _ hμ]
      fin_cases x <;> fin_cases y <;> norm_num [Fin.sum_univ_two, copyKernel, firstLaw, jointTable]
    | succ n _ ih =>
      rw [Function.iterate_succ_apply', ih]
      funext x y
      fin_cases x <;> fin_cases y <;> norm_num [freshPass, Fin.sum_univ_two, copyKernel,
        firstLaw, jointTable]
  refine ⟨ar, pass, ?_⟩
  rw [pass, ar]
  intro e
  have := congrFun (congrFun e 0) 0
  norm_num [jointTable] at this

/-- Stop at the first pass if the initial window repeats, otherwise return the second pass. -/
def cappedCopy (u v x y : Fin 2) : ℝ :=
  ∑ i, ∑ j, firstLaw i * firstLaw j *
    (if (if (i, u) = (u, v) then (i, u) else (j, i)) = (x, y) then 1 else 0)

/-- Starting at 00, the repeat-or-two rule also changes the serial law. -/
theorem fresh_copy_capped :
    cappedCopy 0 0 = jointTable (3/4) (3/16) 0 (1/16) ∧ cappedCopy 0 0 ≠ serialLaw 1 := by
  constructor
  · funext x y
    fin_cases x <;> fin_cases y <;> norm_num [cappedCopy, firstLaw, jointTable, Fin.sum_univ_two]
  · intro e
    have := congrFun (congrFun e 0) 1
    norm_num [cappedCopy, firstLaw, copyKernel, serialLaw, Fin.sum_univ_two] at this


/-- First-step equations for a first repeat of 00. From 00 a zero draw succeeds
immediately. From 11 a one draw stops with failure. The other transitions continue. -/
def repeatBellman (h : Fin 4 → ℝ) : Fin 4 → ℝ :=
  ![(3 + h 2)/4, (3*h 0 + h 2)/4, (3*h 1 + h 3)/4, 3*h 1/4]

/-- Probability of a successful first repeat by a finite pass horizon. -/
def repeatBy : ℕ → Fin 4 → ℝ
  | 0 => fun _ => 0
  | n + 1 => repeatBellman (repeatBy n)

/-- Probability of ever stopping at 00, the increasing union over finite horizons. -/
def repeatHit (i : Fin 4) : ℝ := ⨆ n, repeatBy n i

/-- The uncapped hitting law solves the first-step system and gives a biased probability at 00. -/
theorem fresh_copy_uncapped :
    repeatBellman repeatHit = repeatHit ∧ repeatHit 0 = 147/151 ∧ repeatHit 0 ≠ 3/4 := by
  have mono : Monotone repeatBellman := by
    intro u v huv i
    fin_cases i <;> simp [repeatBellman] <;> linarith [huv 0, huv 1, huv 2, huv 3]
  have grows : Monotone repeatBy := by
    apply monotone_nat_of_le_succ
    intro n
    induction n with
    | zero => intro i; fin_cases i <;> norm_num [repeatBy, repeatBellman]
    | succ n ih => exact mono ih
  have bound (n : ℕ) : repeatBy n ≤ fun _ => 1 := by
    induction n with
    | zero => intro i; norm_num [repeatBy]
    | succ n ih =>
      apply (mono ih).trans
      intro i
      fin_cases i <;> norm_num [repeatBellman]
  have lim : Filter.Tendsto repeatBy Filter.atTop (𝓝 repeatHit) := by
    apply tendsto_pi_nhds.mpr
    intro i
    exact tendsto_atTop_ciSup (fun _ _ h => grows h i)
      ⟨1, fun _ ⟨n, hn⟩ => hn ▸ bound n i⟩
  have continuousB : Continuous repeatBellman := by
    apply continuous_pi
    intro i
    fin_cases i <;> simp [repeatBellman] <;> fun_prop
  have fixed : repeatBellman repeatHit = repeatHit :=
    tendsto_nhds_unique (continuousB.continuousAt.tendsto.comp lim)
      (lim.comp (Filter.tendsto_add_atTop_nat 1))
  have eqn (i : Fin 4) := congrFun fixed i
  have e0 := eqn 0
  have e1 := eqn 1
  have e2 := eqn 2
  have e3 := eqn 3
  simp [repeatBellman] at e0 e1 e2 e3
  exact ⟨fixed, by linarith, by intro e; linarith⟩

/-- Even strictly positive conditional probabilities give distinct serial and pass-two laws. -/
theorem fresh_positive_conditional (μ : Matrix (Fin 2) (Fin 2) ℝ) (hμ : ∑ i, ∑ j, μ i j = 1) :
    (∀ i j, 0 < copyKernel (3/4) i j) ∧
    serialLaw (3/4) = jointTable (9/16) (3/16) (1/16) (3/16) ∧
    freshPass (3/4) (freshPass (3/4) μ) = jointTable (15/32) (9/32) (5/32) (3/32) ∧
    freshPass (3/4) (freshPass (3/4) μ) ≠ serialLaw (3/4) := by
  refine ⟨fun i j => by unfold copyKernel; split <;> norm_num, ?_, ?_, ?_⟩
  · funext x y
    fin_cases x <;> fin_cases y <;> norm_num [serialLaw, copyKernel, firstLaw, jointTable]
  · funext x y
    rw [fresh_two _ _ hμ]
    fin_cases x <;> fin_cases y <;> norm_num [copyKernel, firstLaw, jointTable, Fin.sum_univ_two]
  · intro e
    have := congrFun (congrFun e 0) 0
    rw [fresh_two _ _ hμ] at this
    norm_num [Fin.sum_univ_two, copyKernel, serialLaw, firstLaw] at this

/-! ## Sequential residual verification -/

/-- Accepted mass and remaining mass, with the proposal scaled by the probability of reaching it. -/
def seqStep (r q : Fin V → ℝ) : (Fin V → ℝ) × (Fin V → ℝ) :=
  (fun x => min (r x) ((∑ i, r i) * q x), fun x => max (r x - (∑ i, r i) * q x) 0)

/-- Unnormalized mass after rejecting the first `M` independent proposals. -/
def residual (p : Fin V → ℝ) (q : ℕ → Fin V → ℝ) : ℕ → Fin V → ℝ
  | 0 => p
  | j + 1 => (seqStep (residual p q j) (q j)).2

/-- Unconditional mass accepted by the zero-indexed proposal. -/
def accepted (p : Fin V → ℝ) (q : ℕ → Fin V → ℝ) (j : ℕ) : Fin V → ℝ :=
  (seqStep (residual p q j) (q j)).1

/-- One stage conserves each coordinate and always returns a nonnegative residual. -/
theorem seq_step_conservation (r q : Fin V → ℝ) (x : Fin V) :
    (seqStep r q).1 x + (seqStep r q).2 x = r x ∧ 0 ≤ (seqStep r q).2 x := by
  refine ⟨?_, le_max_right ..⟩
  dsimp [seqStep]
  rcases le_total (r x) ((∑ i, r i) * q x) with h | h
  · simp [min_eq_left h, max_eq_right (sub_nonpos.mpr h)]
  · simp [min_eq_right h, max_eq_left (sub_nonneg.mpr h)]

/-- Summing all accepted masses and then emitting the terminal residual recovers the target. -/
theorem seq_target_preservation (p : Fin V → ℝ) (q : ℕ → Fin V → ℝ) (M : ℕ) (x : Fin V) :
    (∑ j : Fin M, accepted p q j.val x) + residual p q M x = p x ∧
      (0 ≤ p x → 0 ≤ residual p q M x) := by
  induction M with
  | zero => simp [residual]
  | succ n ih =>
    refine ⟨?_, fun _ => (seq_step_conservation (residual p q n) (q n) x).2⟩
    rw [Fin.sum_univ_castSucc, add_assoc]
    exact (congrArg ((∑ j : Fin n, accepted p q j.val x) + ·)
      (seq_step_conservation (residual p q n) (q n) x).1).trans ih.1

/-- Total probability of acceptance before the fallback. -/
def seqAcceptance (p : Fin V → ℝ) (q : ℕ → Fin V → ℝ) (M : ℕ) : ℝ :=
  ∑ x, ∑ j : Fin M, accepted p q j.val x

/-- The unspent target mass is exactly the all-rejected probability. -/
theorem seq_total_acceptance (p : Fin V → ℝ) (q : ℕ → Fin V → ℝ) (hp : ∑ x, p x = 1) (M : ℕ) :
    seqAcceptance p q M = 1 - ∑ x, residual p q M x := by
  apply eq_sub_of_add_eq
  simpa only [seqAcceptance, ← sum_add_distrib, hp] using
    sum_congr (s₁ := univ) rfl (fun x _ => (seq_target_preservation p q M x).1)

/-- The sum of earlier reach probabilities is the exact scalar coverage for i.i.d. proposals. -/
theorem iid_residual_coverage (p q : Fin V → ℝ) (hp : ∀ x, 0 ≤ p x) (hq : ∀ x, 0 ≤ q x)
    (M : ℕ) (x : Fin V) :
    residual p (fun _ => q) M x =
      max (p x - (∑ j ∈ range M, ∑ i, residual p (fun _ => q) j i) * q x) 0 := by
  induction M with
  | zero => simp [residual, hp]
  | succ n ih =>
    have hr (i : Fin V) := (seq_target_preservation p (fun _ => q) n i).2 (hp i)
    have hn : 0 ≤ (∑ i, residual p (fun _ => q) n i) * q x :=
      mul_nonneg (sum_nonneg fun i _ => hr i) (hq x)
    rw [residual, seqStep, sum_range_succ, add_mul]
    dsimp only
    rw [ih]
    simp only [max_def]
    split_ifs <;> linarith

/-- Conditional probability of accepting the proposed token at one reached stage. -/
def testRate (r q : Fin V → ℝ) (x : Fin V) : ℝ :=
  (seqStep r q).1 x / ((∑ i, r i) * q x)

/-- Two marginal tests applied to the very same proposal, including the actual fallback mass. -/
def duplicatedOutput (p q : Fin V → ℝ) (x : Fin V) : ℝ :=
  let r := (seqStep p q).2
  let s := (seqStep r q).2
  let reject := fun i => (1 - testRate p q i) * (1 - testRate r q i)
  q x * (1 - reject x) + (∑ i, q i * reject i) * (s x / ∑ i, s i)

/-- Reusing the first proposal while testing against its marginal changes the output law. -/
theorem correlated_draft_failure :
    let p : Fin 3 → ℝ := ![1/2, 1/4, 1/4]
    let q : Fin 3 → ℝ := ![1/4, 0, 3/4]
    duplicatedOutput p q = ![5/12, 1/3, 1/4] ∧ duplicatedOutput p q ≠ p := by
  dsimp only
  have law : duplicatedOutput ![1/2, 1/4, 1/4] ![1/4, 0, 3/4] = ![5/12, 1/3, 1/4] := by
    funext x
    fin_cases x <;> norm_num [duplicatedOutput, testRate, seqStep, Fin.sum_univ_three]
  refine ⟨law, ?_⟩
  rw [law]
  intro e
  have := congrFun e 0
  norm_num at this


/-! ## Couplings between a target token and a finite space of draft tuples -/

variable {Tuple : Type*} [Fintype Tuple]

/-- A nonnegative joint table with the prescribed row and column marginals. -/
structure coupling (p : Fin V → ℝ) (P : Tuple → ℝ) (π : Fin V × Tuple → ℝ) : Prop where
  /-- All entries are joint probability masses. -/
  nonneg : ∀ x t, 0 ≤ π (x, t)
  /-- Summing over tuples recovers the target. -/
  row : ∀ x, ∑ t, π (x, t) = p x
  /-- Summing over target tokens recovers the draft tuple law. -/
  col : ∀ t, ∑ x, π (x, t) = P t

/-- Joint mass of accepted tuples in one target row. -/
def matchedRow (offer : Tuple → Finset (Fin V)) (π : Fin V × Tuple → ℝ) (x : Fin V) : ℝ :=
  ∑ t, if x ∈ offer t then π (x, t) else 0

/-- Probability that the output appears among the drafts. -/
def membershipMass (offer : Tuple → Finset (Fin V)) (π : Fin V × Tuple → ℝ) : ℝ :=
  ∑ x, matchedRow offer π x

/-- Probability that at least one offered token belongs to a specified set. -/
def hitProbability (offer : Tuple → Finset (Fin V)) (P : Tuple → ℝ) (A : Finset (Fin V)) : ℝ :=
  ∑ t, if ∃ x ∈ A, x ∈ offer t then P t else 0

private theorem matched_row_le {p : Fin V → ℝ} {P : Tuple → ℝ} {π : Fin V × Tuple → ℝ}
    (h : coupling p P π) (offer : Tuple → Finset (Fin V)) (x : Fin V) :
    matchedRow offer π x ≤ p x := by
  rw [← h.row]
  exact sum_le_sum fun t _ => by split <;> simp [h.nonneg]

private theorem matched_set_le {p : Fin V → ℝ} {P : Tuple → ℝ} {π : Fin V × Tuple → ℝ}
    (h : coupling p P π) (offer : Tuple → Finset (Fin V)) (A : Finset (Fin V)) :
    (∑ x ∈ A, matchedRow offer π x) ≤ hitProbability offer P A := by
  unfold matchedRow hitProbability
  rw [sum_comm]
  apply sum_le_sum
  intro t _
  split
  · rw [← h.col]
    calc
      _ ≤ ∑ x ∈ A, π (x, t) := sum_le_sum fun x _ => by split <;> simp [h.nonneg]
      _ ≤ ∑ x, π (x, t) := sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun x _ _ => h.nonneg x t)
  · rename_i hempty
    apply le_of_eq
    exact sum_eq_zero fun x hx => ite_eq_right (fun hx' => hempty ⟨x, hx, hx'⟩)

/-- Any subset deficit forces at least that much probability of missing every draft. -/
theorem ot_subset_upper_bound {p : Fin V → ℝ} {P : Tuple → ℝ} {π : Fin V × Tuple → ℝ}
    (h : coupling p P π) (hp : ∑ x, p x = 1) (offer : Tuple → Finset (Fin V))
    (A : Finset (Fin V)) :
    membershipMass offer π ≤ 1 - ((∑ x ∈ A, p x) - hitProbability offer P A) := by
  have inside := matched_set_le h offer A
  have outside := sum_le_sum (s := Aᶜ) (fun x _ => matched_row_le h offer x)
  have total := sum_add_sum_compl A p
  rw [hp] at total
  unfold membershipMass
  rw [← sum_add_sum_compl A]
  linarith

/-- Each target row can use at most its own mass and its singleton hit capacity. -/
theorem ot_singleton_upper_bound {p : Fin V → ℝ} {P : Tuple → ℝ} {π : Fin V × Tuple → ℝ}
    (h : coupling p P π) (offer : Tuple → Finset (Fin V)) :
    membershipMass offer π ≤ ∑ x, min (p x) (hitProbability offer P {x}) := by
  exact sum_le_sum fun x _ => le_min (matched_row_le h offer x)
    (by simpa using matched_set_le h offer {x})

/-- Fair binary target. -/
def binaryTarget : Fin 2 → ℝ := ![1/2, 1/2]

/-- Binary proposal favoring token one. -/
def binaryDraft : Fin 2 → ℝ := ![1/4, 3/4]

/-- The binary residual after the first rejection is concentrated at zero.
The index `n` counts additional proposals after the first. -/
theorem binary_sequential_rate (n : ℕ) :
    seqAcceptance binaryTarget (fun _ => binaryDraft) (n + 1) = 1 - (1/4) * (3/4)^n ∧
    GDNUndoLogAndSelfSpeculation.acceptRate binaryTarget binaryDraft = 12/16 ∧
    seqAcceptance binaryTarget (fun _ => binaryDraft) 2 = 13/16 := by
  have res (m : ℕ) : residual binaryTarget (fun _ => binaryDraft) (m + 1) =
      ![(1/4) * (3/4)^m, 0] := by
    induction m with
    | zero =>
      funext x
      fin_cases x <;> norm_num [residual, seqStep, binaryTarget, binaryDraft, Fin.sum_univ_two]
    | succ m ih =>
      rw [residual, ih, pow_succ]
      have h : 0 < (3/4 : ℝ)^m := by positivity
      funext x
      fin_cases x <;> simp only [seqStep, binaryDraft, Fin.sum_univ_two, Matrix.cons_val_zero,
        Matrix.cons_val_one, add_zero]
      · change max (1/4 * (3/4)^m - 1/4 * (3/4)^m * (1/4)) 0 = 1/4 * ((3/4)^m * (3/4))
        rw [max_eq_left (by linarith)]
        ring
      · change max (0 - 1/4 * (3/4)^m * (3/4)) 0 = 0
        exact max_eq_right (by linarith)
  have rate (m : ℕ) := seq_total_acceptance binaryTarget (fun _ => binaryDraft)
    (by norm_num [binaryTarget, Fin.sum_univ_two]) (m + 1)
  simp only [res, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
    add_zero] at rate
  exact ⟨rate n, by norm_num [GDNUndoLogAndSelfSpeculation.acceptRate, binaryTarget,
    binaryDraft, Fin.sum_univ_two], by norm_num [rate 1]⟩

/-- Two ordered draws offer the set of their distinct token values. -/
def pairOffer (t : Fin V × Fin V) : Finset (Fin V) := {t.1, t.2}

/-- Probability of an ordered pair of independent draws. -/
def pairLaw (q : Fin V → ℝ) (t : Fin V × Fin V) : ℝ := q t.1 * q t.2

/-- Joint table for ordered independent keep tests and a fallback after both rejections. -/
def testedPairPlan (q keep fallback : Fin V → ℝ) (z : Fin V × (Fin V × Fin V)) : ℝ :=
  let (x, i, j) := z
  pairLaw q (i, j) * ((if x = i then keep i else 0) +
    (1 - keep i) * ((if x = j then keep j else 0) + (1 - keep j) * fallback x))

/-- The binary K-SEQ envelope tests both proposals in order. Its residual emits zero. -/
def binaryEnvelopePlan (ρ : ℝ) : Fin 2 × (Fin 2 × Fin 2) → ℝ :=
  testedPairPlan binaryDraft (fun x => min 1 (binaryTarget x / (ρ * binaryDraft x))) ![1, 0]

/-- Per-proposal keep probability in K-SEQ with target envelope parameter `ρ`. -/
def kSeqBeta (p q : Fin V → ℝ) (ρ : ℝ) : ℝ := ∑ x, min (q x) (p x / ρ)

/-- K-SEQ's exact parameter, balancing equation, and strict position among the four rates. -/
theorem kseq_four_way_separation :
    let ρ := (7 + Real.sqrt 17) / 8
    let β := kSeqBeta binaryTarget binaryDraft ρ
    β = 1/4 + 1/(2*ρ) ∧ 1 - (1 - β)^2 = ρ * β ∧
    1 - (1 - β)^2 = (23 + Real.sqrt 17)/32 ∧
    (12/16 : ℝ) = 3/4 ∧ (12/16 : ℝ) < 13/16 ∧
    13/16 < (23 + Real.sqrt 17)/32 ∧ (23 + Real.sqrt 17)/32 < 15/16 ∧
    coupling binaryTarget (pairLaw binaryDraft) (binaryEnvelopePlan ρ) ∧
    membershipMass pairOffer (binaryEnvelopePlan ρ) = (23 + Real.sqrt 17)/32 := by
  dsimp only
  let ρ := (7 + Real.sqrt 17) / 8
  have sq := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 17)
  have hs := Real.sqrt_nonneg 17
  have lo : 4 < Real.sqrt 17 := by nlinarith
  have hi : Real.sqrt 17 < 5 := by nlinarith
  have pos : 0 < ρ := by dsimp [ρ]; positivity
  have h0 : 1/4 ≤ (1/2 : ℝ) / ρ := (le_div_iff₀ pos).2 (by dsimp [ρ]; linarith)
  have h1 : (1/2 : ℝ) / ρ ≤ 3/4 := (div_le_iff₀ pos).2 (by dsimp [ρ]; linarith)
  have beta : kSeqBeta binaryTarget binaryDraft ρ = 2 - ρ := by
    rw [kSeqBeta, Fin.sum_univ_two]
    change min (1/4) ((1/2)/ρ) + min (3/4) ((1/2)/ρ) = _
    rw [min_eq_left h0, min_eq_right h1]
    field_simp [pos.ne']
    dsimp [ρ]
    nlinarith
  change kSeqBeta _ _ ρ = _ ∧ _
  rw [beta]
  refine ⟨?_, ?_, ?_, by norm_num, by norm_num, by linarith, by linarith, ?_⟩
  · field_simp
    dsimp [ρ]
    nlinarith
  · ring
  · dsimp [ρ]
    nlinarith

  · have keep : (fun x => min 1 (binaryTarget x / (ρ * binaryDraft x))) =
        ![1, (7 - 4*ρ)/3] := by
      funext x
      fin_cases x
      · change min 1 ((1/2)/(ρ*(1/4))) = 1
        exact min_eq_left ((le_div_iff₀ (by positivity)).2 (by dsimp [ρ]; linarith))
      · change min 1 ((1/2)/(ρ*(3/4))) = (7 - 4*ρ)/3
        rw [min_eq_right ((div_le_iff₀ (by positivity)).2 (by dsimp [ρ]; linarith))]
        field_simp
        dsimp [ρ]
        nlinarith
    have rule : binaryEnvelopePlan ρ = testedPairPlan binaryDraft ![1, (7 - 4*ρ)/3] ![1, 0] := by
      rw [binaryEnvelopePlan, keep]
    change coupling _ _ (binaryEnvelopePlan ρ) ∧ membershipMass _ (binaryEnvelopePlan ρ) = _
    rw [rule]
    have hu : 0 ≤ (7 - 4*ρ)/3 := by dsimp [ρ]; linarith
    have hv : 0 ≤ 1 - (7 - 4*ρ)/3 := by dsimp [ρ]; linarith
    refine ⟨⟨?_, ?_, ?_⟩, ?_⟩
    · rintro x ⟨i,j⟩
      fin_cases x <;> fin_cases i <;> fin_cases j <;>
        norm_num [testedPairPlan, pairLaw, binaryDraft] <;> first | positivity | nlinarith
    · intro x
      fin_cases x <;> norm_num [testedPairPlan, pairLaw, binaryTarget, binaryDraft,
        Fintype.sum_prod_type, Fin.sum_univ_two, ρ] <;> nlinarith
    · rintro ⟨i,j⟩
      fin_cases i <;> fin_cases j <;> norm_num [testedPairPlan, pairLaw, binaryDraft,
        Fin.sum_univ_two] <;> ring
    · norm_num [membershipMass, matchedRow, testedPairPlan, pairLaw, pairOffer,
        binaryDraft, Fintype.sum_prod_type, Fin.sum_univ_two, ρ]
      nlinarith

/-- All pairs containing zero emit zero. Pair 11 splits its mass between the two outputs. -/
def binaryPlan (z : Fin 2 × (Fin 2 × Fin 2)) : ℝ :=
  if z.2 = (1, 1) then (if z.1 = 0 then 1/16 else 8/16)
  else if z.1 = 0 then pairLaw binaryDraft z.2 else 0

/-- Three ordered drafts. -/
def tripleOffer (t : Fin V × Fin V × Fin V) : Finset (Fin V) := {t.1, t.2.1, t.2.2}

/-- Independent triple law. -/
def tripleLaw (q : Fin V → ℝ) (t : Fin V × Fin V × Fin V) : ℝ :=
  q t.1 * q t.2.1 * q t.2.2

/-- Triple 111 emits one, 110 contributes five more units of 1/64 to one,
and the remaining mass emits zero. Every output occurs in its triple. -/
def binaryTriplePlan (z : Fin 2 × (Fin 2 × Fin 2 × Fin 2)) : ℝ :=
  if z.2 = (1, 1, 1) then (if z.1 = 1 then 27/64 else 0)
  else if z.2 = (1, 1, 0) then (if z.1 = 1 then 5/64 else 4/64)
  else if z.1 = 0 then tripleLaw binaryDraft z.2 else 0


local macro "binaryTableCalc" : tactic => `(tactic|
  norm_num [membershipMass, matchedRow, hitProbability, pairOffer, pairLaw, binaryPlan,
    tripleOffer, tripleLaw, binaryTriplePlan, binaryTarget, binaryDraft, Fintype.sum_prod_type,
    Fin.sum_univ_two])

/-- The pair plan saturates the zero-token cut, and the triple plan has certain membership. -/
theorem binary_transport_optima :
    coupling binaryTarget (pairLaw binaryDraft) binaryPlan ∧
    membershipMass pairOffer binaryPlan = 15/16 ∧
    (∀ π, coupling binaryTarget (pairLaw binaryDraft) π → membershipMass pairOffer π ≤ 15/16) ∧
    coupling binaryTarget (tripleLaw binaryDraft) binaryTriplePlan ∧
    membershipMass tripleOffer binaryTriplePlan = 1 := by
  refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_, ⟨?_, ?_, ?_⟩, ?_⟩
  · rintro x ⟨i,j⟩
    fin_cases x <;> fin_cases i <;> fin_cases j <;> binaryTableCalc
  · intro x
    fin_cases x <;> binaryTableCalc
  · rintro ⟨i,j⟩
    fin_cases i <;> fin_cases j <;> binaryTableCalc
  · binaryTableCalc
  · intro π hπ
    have cut := ot_subset_upper_bound hπ (by binaryTableCalc) pairOffer {0}
    convert cut using 1
    binaryTableCalc
  · rintro x ⟨i,j,k⟩
    fin_cases x <;> fin_cases i <;> fin_cases j <;> fin_cases k <;> binaryTableCalc
  · intro x
    fin_cases x <;> binaryTableCalc
  · rintro ⟨i,j,k⟩
    fin_cases i <;> fin_cases j <;> fin_cases k <;> binaryTableCalc
  · binaryTableCalc

/-- Target and proposal for the deficient two-token subset. -/
def ternaryTarget : Fin 3 → ℝ := ![2/5, 2/5, 1/5]

/-- The proposal gives half its mass to token two. -/
def ternaryDraft : Fin 3 → ℝ := ![1/4, 1/4, 1/2]

/-- A pair other than 22 emits its first non-two token. Pair 22 contributes
1/40 to each of the first two rows and 1/5 to the third. -/
def ternaryPlan (z : Fin 3 × (Fin 3 × Fin 3)) : ℝ :=
  if z.2 = (2, 2) then (if z.1 = 2 then 1/5 else 1/40)
  else if z.1 = (if z.2.1 = 2 then z.2.2 else z.2.1) then pairLaw ternaryDraft z.2 else 0

local macro "ternaryTableCalc" : tactic => `(tactic|
  norm_num [membershipMass, matchedRow, hitProbability, pairOffer, pairLaw, ternaryPlan,
    ternaryTarget, ternaryDraft, Fintype.sum_prod_type, Fin.sum_univ_three, Fin.sum_univ_two,
    seqAcceptance, accepted, residual, seqStep, GDNUndoLogAndSelfSpeculation.acceptRate])

/-- Every singleton has enough capacity, yet the joint cut for tokens zero and one is tight.
The coupling realizes this cut and beats both sequential and single-draft verification. -/
theorem singleton_bound_strictly_loose :
    (∑ x, min (ternaryTarget x) (hitProbability pairOffer (pairLaw ternaryDraft) {x})) = 1 ∧
    (∀ π, coupling ternaryTarget (pairLaw ternaryDraft) π → membershipMass pairOffer π ≤ 19/20) ∧
    coupling ternaryTarget (pairLaw ternaryDraft) ternaryPlan ∧
    membershipMass pairOffer ternaryPlan = 19/20 ∧
    seqAcceptance ternaryTarget (fun _ => ternaryDraft) 2 = 17/20 ∧
    GDNUndoLogAndSelfSpeculation.acceptRate ternaryTarget ternaryDraft = 7/10 ∧
    (7/10 : ℝ) < 17/20 ∧ (17/20 : ℝ) < 19/20 ∧ (19/20 : ℝ) < 1 := by
  refine ⟨?_, ?_, ⟨?_, ?_, ?_⟩, ?_, ?_, ?_, by norm_num, by norm_num, by norm_num⟩
  · ternaryTableCalc
  · intro π hπ
    have cut := ot_subset_upper_bound hπ (by ternaryTableCalc) pairOffer {0, 1}
    convert cut using 1
    ternaryTableCalc
  · rintro x ⟨i,j⟩
    fin_cases x <;> fin_cases i <;> fin_cases j <;> ternaryTableCalc
  · intro x
    fin_cases x <;> ternaryTableCalc
  · rintro ⟨i,j⟩
    fin_cases i <;> fin_cases j <;> ternaryTableCalc
  · ternaryTableCalc
  · ternaryTableCalc
  · ternaryTableCalc

/-- Row mass of a miss, which emits a block of length one for single-token drafts. -/
def missRow (offer : Tuple → Finset (Fin V)) (π : Fin V × Tuple → ℝ) (x : Fin V) : ℝ :=
  ∑ t, if x ∈ offer t then 0 else π (x, t)

/-- Conditioning on a length-one block in the optimal pair plan reveals token zero. -/
theorem block_length_conditioning_trap :
    let miss := missRow pairOffer binaryPlan
    (∑ x, miss x) = 1/16 ∧ miss 0 / (∑ x, miss x) = 1 ∧
      miss 0 / (∑ x, miss x) ≠ binaryTarget 0 := by
  dsimp only
  unfold missRow
  binaryTableCalc


/-! ## Two physical paths at the row budget of a double-depth chain -/

/-- Expected output of a chain, including its bonus or correction token. -/
def chainLength (a : ℝ) (D : ℕ) : ℝ := ∑ d ∈ range (D + 1), a^d

/-- Each path reaches level `d` with probability `a^d`. Both independent paths must miss
that level for the verifier to miss it. -/
def twoPathLength (a : ℝ) (D : ℕ) : ℝ :=
  1 + ∑ d ∈ range D, (1 - (1 - a^(d+1))^2)

private theorem chain_split (a : ℝ) (D : ℕ) :
    chainLength a (2*D) = 1 + (1 + a^D) * ∑ d ∈ range D, a^(d+1) := by
  rw [chainLength, sum_range_succ', two_mul, sum_range_add]
  simp only [Nat.add_assoc, pow_add a D, ← mul_sum, pow_zero]
  ring

private theorem sum_squared_levels (a : ℝ) (D : ℕ) :
    (1+a) * (∑ d ∈ range D, (a^(d+1))^2) = a * (chainLength a (2*D) - 1) := by
  unfold chainLength
  induction D with
  | zero => simp
  | succ d ih =>
    rw [sum_range_succ, show 2*(d+1)+1 = ((2*d+1)+1)+1 by omega,
      sum_range_succ _ ((2*d+1)+1), sum_range_succ _ (2*d+1)]
    simp only [pow_succ, show 2*d = d*2 by omega, pow_mul] at ih ⊢
    linear_combination ih

/-- The factorization holds without division, including at unit accuracy and depth zero. -/
theorem physical_path_chain_identity (a : ℝ) (D : ℕ) :
    (1+a) * (twoPathLength a D - chainLength a (2*D)) =
      (∑ d ∈ range D, a^(d+1)) * (1 - (1+2*a)*a^D) := by
  have sq := sum_squared_levels a D
  rw [chain_split] at sq ⊢
  have expand (x : ℝ) : 1 - (1-x)^2 = 2*x - x^2 := by ring
  simp only [twoPathLength, expand, sum_sub_distrib, ← mul_sum]
  linear_combination -sq

/-- At positive depth and accuracy, the bracket decides strict speedup in expected tokens.
At one level, independent paths and a fork offering both distinct children have different cutoffs. -/
theorem physical_path_crossover {a : ℝ} (ha : 0 < a) {D : ℕ} (hD : 0 < D) :
    (chainLength a (2*D) < twoPathLength a D ↔ (1+2*a)*a^D < 1) ∧
    (chainLength a 2 < twoPathLength a 1 ↔ a < 1/2) ∧
    (a + a^2 < 1 ↔ a < (Real.sqrt 5 - 1)/2) := by
  have criterion (n : ℕ) (hn : 0 < n) :
      chainLength a (2*n) < twoPathLength a n ↔ (1+2*a)*a^n < 1 := by
    have pref : 0 < ∑ d ∈ range n, a^(d+1) :=
      sum_pos (fun d _ => pow_pos ha _) ⟨0, mem_range.mpr hn⟩
    rw [← sub_pos, ← mul_pos_iff_of_pos_left (show 0 < 1+a by linarith),
      physical_path_chain_identity, mul_pos_iff_of_pos_left pref, sub_pos]
  refine ⟨criterion D hD, ?_, (MTPPrefixTree.golden_cut ha.le).1⟩
  rw [show 2 = 2*1 by rfl, criterion 1 (by decide), pow_one]
  have factor : 1 - (1+2*a)*a = (1+a)*(1-2*a) := by ring
  rw [← sub_pos, factor, mul_pos_iff_of_pos_left (by linarith : 0 < 1+a)]
  constructor <;> intro h <;> linarith

/-- Average the probability of hitting a target prefix over its i.i.d. binary tokens.
The argument `z` is the probability that one draft has matched the prefix seen so far. -/
def binaryPathHit (p q : Fin 2 → ℝ) : ℕ → ℝ → ℝ
  | 0, z => 1 - (1-z)^2
  | d+1, z => ∑ x, p x * binaryPathHit p q d (z*q x)

/-- Tail-sum expectation for two independent paths and an independent i.i.d. binary target. -/
def binaryPathLength (p q : Fin 2 → ℝ) (D : ℕ) : ℝ :=
  1 + ∑ d ∈ range D, binaryPathHit p q (d+1) 1

/-- Swapping a point law and a fair law preserves the single-draft rate but reverses
the best layout at four draft rows. Both widths average over actual shared target prefixes. -/
theorem single_rate_layout_reversal :
    let fair := binaryTarget
    let point : Fin 2 → ℝ := ![1, 0]
    let α := GDNUndoLogAndSelfSpeculation.acceptRate
    α point fair = 1/2 ∧ α fair point = 1/2 ∧
    binaryPathLength point fair 2 = 35/16 ∧ chainLength (α point fair) 4 = 31/16 ∧
    binaryPathLength fair point 2 = 7/4 ∧ chainLength (α fair point) 4 = 31/16 ∧
    chainLength (α point fair) 4 < binaryPathLength point fair 2 ∧
    binaryPathLength fair point 2 < chainLength (α fair point) 4 := by
  norm_num [binaryTarget, GDNUndoLogAndSelfSpeculation.acceptRate, Fin.sum_univ_two,
    binaryPathLength, binaryPathHit, chainLength, sum_range_succ]

end

end MLResearch.JacobiDecodingAndMultiDraftOT
