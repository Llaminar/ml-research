/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.QFNStartupLMHeadCertifiedShadowScreen

/-! # Draft-seeded greedy verification with an inclusive correction or bonus position -/

namespace MLResearch.QFNZeroULPVerifierLMHeadEarlyStop

open Finset
open MLResearch.QFNStartupLMHeadCertifiedShadowScreen (dominates)

section Screening

variable (R : Finset ℕ) (z u : ℕ → ℝ) (d : ℕ)

/-- A canonical maximum among the active global IDs. -/
def Winner (rows : Finset ℕ) (score : ℕ → ℝ) (w : ℕ) : Prop :=
  w ∈ rows ∧ ∀ i ∈ rows, dominates score w i

/-- Upper endpoint loses to the exact incumbent, including global-ID precedence. -/
def DefOut (upper cutoff : ℝ) (i seed : ℕ) : Prop :=
  upper < cutoff ∨ upper = cutoff ∧ seed < i

/-- Charged native reads under a fixed draft cutoff, including the incumbent itself. -/
noncomputable def survivors : Finset ℕ := by
  classical
  exact R.filter fun i => i = d ∨ ¬ DefOut (u i) (z d) i d

/-- Score descending and ID ascending define a transitive, antisymmetric total comparison. -/
theorem native_order (a b c : ℕ) :
    (dominates z a b → dominates z b c → dominates z a c) ∧
    (dominates z a b → dominates z b a → a = b) ∧ (dominates z a b ∨ dominates z b a) := by
  unfold dominates
  grind

/-- A sound upper endpoint eliminated at the draft cutoff is dominated by the native draft. -/
theorem draft_defOut {i : ℕ} (hu : z i ≤ u i) (h : DefOut (u i) (z d) i d) :
    dominates z d i := by
  unfold DefOut at h
  unfold dominates
  grind

/-- The exhaustive winner belongs to the charged set, even if the draft loses. -/
theorem winner_survives {w : ℕ} (hd : d ∈ R) (hu : ∀ i ∈ R, z i ≤ u i)
    (hw : Winner R z w) : w ∈ survivors R z u d := by
  classical
  apply mem_filter.mpr
  refine ⟨hw.1, or_iff_not_imp_left.mpr fun hne hout => ?_⟩
  exact hne ((native_order z w d w).2.1 (hw.2 d hd) (draft_defOut z u d (hu w hw.1) hout))

/-- An isolated incumbent wins globally and the entire native read set is a singleton. -/
theorem one_read_accept (hd : d ∈ R) (hu : ∀ i ∈ R, z i ≤ u i)
    (h : ∀ i ∈ R, i ≠ d → DefOut (u i) (z d) i d) :
    Winner R z d ∧ survivors R z u d = {d} ∧ (survivors R z u d).card = 1 := by
  classical
  have hs : survivors R z u d = {d} := by
    ext i
    simp only [survivors, mem_filter, mem_singleton]
    grind
  refine ⟨⟨hd, fun i hi => ?_⟩, hs, by simp [hs]⟩
  by_cases he : i = d
  · simp [he, dominates]
  · exact draft_defOut z u d (hu i hi) (h i hi he)

/-- Maximizing over the surviving IDs is equivalent to maximizing over the vocabulary. -/
theorem refine_iff {w : ℕ} (hd : d ∈ R) (hu : ∀ i ∈ R, z i ≤ u i) :
    Winner (survivors R z u d) z w ↔ Winner R z w := by
  classical
  have sub := filter_subset (fun i => i = d ∨ ¬ DefOut (u i) (z d) i d) R
  constructor
  · intro hw
    refine ⟨sub hw.1, fun i hi => ?_⟩
    by_cases hs : i ∈ survivors R z u d
    · exact hw.2 i hs
    · have hout : DefOut (u i) (z d) i d := by
        by_contra hn
        exact hs (mem_filter.mpr ⟨hi, Or.inr hn⟩)
      exact (native_order z w d i).1 (hw.2 d (mem_filter.mpr ⟨hd, Or.inl rfl⟩))
        (draft_defOut z u d (hu i hi) hout)
  · exact fun hw => ⟨winner_survives R z u d hd hu hw, fun i hi => hw.2 i (sub hi)⟩

/-- Native replay returns the exhaustive ID and original binary32 word on either branch. -/
theorem refine_native_word {w g : ℕ} (word replay : ℕ → UInt32) (hd : d ∈ R)
    (hu : ∀ i ∈ R, z i ≤ u i) (hg : Winner R z g) (hw : Winner (survivors R z u d) z w)
    (hr : ∀ i ∈ survivors R z u d, replay i = word i) : (w, replay w) = (g, word g) := by
  have h := (refine_iff R z u d hd hu).mp hw
  have he := (native_order z w g w).2.1 (h.2 g hg.1) (hg.2 w h.1)
  rw [hr w hw.1, he]

/-- With an accepted draft the exact incumbent already dominates every surviving challenger. -/
theorem accepted_incumbent (hd : Winner R z d) :
    Winner (survivors R z u d) z d := by
  classical
  exact ⟨mem_filter.mpr ⟨hd.1, Or.inl rfl⟩, fun i hi => hd.2 i (mem_filter.mp hi).1⟩

end Screening

/-- Returned global ID and its verbatim native word. -/
abbrev Result := ℕ × UInt32

/-- The absent draft at the bonus index makes the first mismatch well defined for every list. -/
def firstMismatch (draft : List ℕ) (x : ℕ → Result) : ℕ :=
  Nat.find (show ∃ t, draft[t]? ≠ some (x t).1 from
    ⟨draft.length, by simp⟩)

/-- Emitted results include exactly one correction or bonus following the accepted draft IDs. -/
def emitted (draft : List ℕ) (x : ℕ → Result) : List Result :=
  List.ofFn fun t : Fin (firstMismatch draft x + 1) => x t

/-- The first nonmatching ID or the end sentinel follows an entirely matching prefix. -/
theorem mismatch_spec (draft : List ℕ) (x : ℕ → Result) :
    let a := firstMismatch draft x
    a ≤ draft.length ∧ draft[a]? ≠ some (x a).1 ∧ ∀ t < a, draft[t]? = some (x t).1 := by
  unfold firstMismatch
  let H : ∃ t, draft[t]? ≠ some (x t).1 := ⟨draft.length, by simp⟩
  exact ⟨Nat.find_min' H (by simp), Nat.find_spec H, fun _ ht => not_not.mp (Nat.find_min H ht)⟩

/-- Every emitted position carries the original word, including the terminal result. -/
theorem emitted_spec (draft : List ℕ) (x : ℕ → Result) :
    (emitted draft x).length = firstMismatch draft x + 1 ∧
    ∀ t, (emitted draft x)[t]? = if t ≤ firstMismatch draft x then some (x t) else none := by
  constructor
  · exact List.length_ofFn
  · intro t
    simp only [emitted, List.getElem?_ofFn, Nat.lt_succ_iff]
    split <;> simp_all

/-- Any total completion of an omitted suffix gives identical acceptance and emitted words. -/
theorem causal_noninterference (draft : List ℕ) (x y : ℕ → Result)
    (h : ∀ t ≤ firstMismatch draft x, y t = x t) :
    firstMismatch draft y = firstMismatch draft x ∧ emitted draft y = emitted draft x := by
  obtain ⟨_, hx, hbefore⟩ := mismatch_spec draft x
  have hle : firstMismatch draft y ≤ firstMismatch draft x :=
    Nat.find_min' _ (by rwa [h _ le_rfl])
  have he := le_antisymm hle (le_of_not_gt fun hlt =>
    (mismatch_spec draft y).2.1 (by rw [h _ hle]; exact hbefore _ hlt))
  refine ⟨he, ?_⟩
  ext t
  rw [(emitted_spec draft y).2, (emitted_spec draft x).2, he]
  split_ifs with ht
  · rw [h _ ht]
  · rfl

/-- Distinct native weights needed through the inclusive position a. -/
def rowUnion (S : ℕ → Finset ℕ) (a : ℕ) := (range (a+1)).biUnion S

/-- Causal truncation can only shrink the charged union for the same per-position rule. -/
theorem union_contraction (S : ℕ → Finset ℕ) {a D : ℕ} (h : a ≤ D) :
    rowUnion S a ⊆ rowUnion S D ∧ (rowUnion S a).card ≤ (rowUnion S D).card := by
  have sub : rowUnion S a ⊆ rowUnion S D := by
    intro i hi
    obtain ⟨t, ht, hit⟩ := mem_biUnion.mp hi
    exact mem_biUnion.mpr ⟨t, mem_range.mpr (by have := mem_range.mp ht; omega), hit⟩
  exact ⟨sub, card_le_card sub⟩

/-- A single new row in the skipped suffix suffices for a strict reduction. -/
theorem union_strict (S : ℕ → Finset ℕ) {a D t i : ℕ} (hat : a < t) (ht : t ≤ D)
    (hi : i ∈ S t) (hf : i ∉ rowUnion S a) : (rowUnion S a).card < (rowUnion S D).card := by
  apply card_lt_card (Finset.ssubset_iff_subset_ne.mpr ⟨(union_contraction S (by omega : a ≤ D)).1, ?_⟩)
  intro he
  exact hf (he ▸ mem_biUnion.mpr ⟨t, mem_range.mpr (by omega), hi⟩)

/-- Expectation under first-rejection masses and the all-accept atom equals the tail sum. -/
theorem expected_positions (D : ℕ) (p : ℝ) (hp : p < 1) :
    (∑ t ∈ range D, (t+1 : ℝ) * p^t * (1-p)) + (D+1 : ℝ)*p^D =
      ∑ t ∈ range (D+1), p^t ∧
    (∑ t ∈ range (D+1), p^t) = (1-p^(D+1))/(1-p) := by
  constructor
  · induction D with
    | zero => simp
    | succ D ih =>
      rw [sum_range_succ _ (D+1), sum_range_succ _ D, ← ih]
      push_cast
      rw [pow_succ]
      ring
  · exact eq_div_of_mul_eq (by linarith) (by
      have h := geom_sum_mul p (D+1)
      linarith)

/-- Fraction of the full tile refined in expectation and its geometric upper bound. -/
theorem expected_fraction (D : ℕ) (p : ℝ) (h₀ : 0 ≤ p) (h₁ : p < 1) :
    (∑ t ∈ range (D+1), p^t) / (D+1 : ℝ) = (1-p^(D+1))/((D+1 : ℝ)*(1-p)) ∧
    (1-p^(D+1))/((D+1 : ℝ)*(1-p)) ≤ 1/((D+1 : ℝ)*(1-p)) := by
  constructor
  · rw [(expected_positions D p h₁).2, div_div, mul_comm (1-p)]
  · exact div_le_div_of_nonneg_right (by linarith [pow_nonneg h₀ (D+1)])
      (mul_nonneg (by positivity) (by linarith))

/-- One shadow and metadata sweep plus a native fetch per distinct touched ID. -/
def bytes (V s m n : ℕ) (U : Finset ℕ) := V*(s+m) + ∑ _i ∈ U, n

/-- Both the prefix and full ledgers price one cold native fetch per union member. -/
theorem verifier_bytes (S : ℕ → Finset ℕ) (a D V s m n : ℕ) :
    bytes V s m n (rowUnion S a) = V*(s+m) + (rowUnion S a).card*n ∧
    bytes V s m n (rowUnion S D) = V*(s+m) + (rowUnion S D).card*n := by
  simp [bytes]

/-- The saved bytes count precisely the full-union rows first used after rejection. -/
theorem bytes_saved (S : ℕ → Finset ℕ) {a D : ℕ} (h : a ≤ D) (V s m n : ℕ) :
    bytes V s m n (rowUnion S D) - bytes V s m n (rowUnion S a) =
      ((rowUnion S D).card - (rowUnion S a).card)*n := by
  have hcard := (union_contraction S h).2
  obtain ⟨extra, he⟩ := Nat.exists_eq_add_of_le hcard
  simp [bytes, he, Nat.add_mul, ← Nat.add_assoc]

/-- A later position fetches only its new IDs. Summing all position sizes bounds the union. -/
theorem dedup_bound (S : ℕ → Finset ℕ) (a : ℕ) :
    (rowUnion S a).card ≤ ∑ t ∈ range (a+1), (S t).card ∧
    (S (a+1) \ rowUnion S a).card + (rowUnion S a).card = (rowUnion S (a+1)).card := by
  refine ⟨card_biUnion_le, ?_⟩
  rw [card_sdiff_add_card]
  unfold rowUnion
  conv_rhs => rw [range_add_one, biUnion_insert]

/-- For one position, retaining the ordinary certified fallback and also reading any hint
costs at most one extra native row, even when the hint loses. -/
theorem single_hint (R baseline : Finset ℕ) (z : ℕ → ℝ) {d g w : ℕ} (hd : d ∈ R)
    (hb : baseline ⊆ R) (hg : Winner R z g) (hkeep : g ∈ baseline)
    (hw : Winner (insert d baseline) z w) (word replay : ℕ → UInt32)
    (hr : ∀ i ∈ insert d baseline, replay i = word i) :
    (w, replay w) = (g, word g) ∧ (insert d baseline).card ≤ baseline.card+1 := by
  have he := (native_order z w g w).2.1 (hw.2 g (mem_insert_of_mem hkeep))
    (hg.2 w ((insert_subset hd hb) hw.1))
  exact ⟨by rw [hr w hw.1, he], card_insert_le ..⟩

/-- Each rank duplicates the global seed as a fallback and scores its own surviving rows. -/
noncomputable def localRows (R : Finset ℕ) (z u : ℕ → ℝ) (d : ℕ) (owner : ℕ → ℕ) (p : ℕ) :=
  insert d ((survivors R z u d).filter fun i => owner i = p)

/-- A broadcast of the owner's exact value gives each shard the global screen on its IDs. -/
theorem broadcast_screen (R : Finset ℕ) (z u : ℕ → ℝ) (d : ℕ) (owner : ℕ → ℕ)
    (received : ℕ → ℝ) (wire : ∀ p, received p = z d) {i : ℕ} (hi : i ∈ R) (hne : i ≠ d) :
    i ∈ localRows R z u d owner (owner i) ↔ ¬ DefOut (u i) (received (owner i)) i d := by
  classical
  simp [localRows, survivors, hi, hne, wire]

/-- Local maxima with a replicated incumbent compose to the exhaustive ID and native word. -/
theorem tp_argmax (R ranks : Finset ℕ) (z u : ℕ → ℝ) (owner best : ℕ → ℕ) {d g w : ℕ}
    (hd : d ∈ R) (hu : ∀ i ∈ R, z i ≤ u i) (coverage : ∀ i ∈ R, owner i ∈ ranks)
    (hl : ∀ p ∈ ranks, Winner (localRows R z u d owner p) z (best p))
    (hg : Winner R z g) (hw : Winner (ranks.image best) z w) (word : ℕ → UInt32) :
    (w, word w) = (g, word g) := by
  classical
  have hmem : ∀ p ∈ ranks, best p ∈ R := by
    intro p hp
    rcases mem_insert.mp (hl p hp).1 with he | hm
    · rwa [he]
    · exact (mem_filter.mp (mem_filter.mp hm).1).1
  obtain ⟨p, hp, he⟩ := mem_image.mp hw.1
  have hr := coverage g hg.1
  have hs := winner_survives R z u d hd hu hg
  have hloc := (hl (owner g) hr).2 g (mem_insert_of_mem (mem_filter.mpr ⟨hs, rfl⟩))
  have hdom := (native_order z w (best (owner g)) g).1
    (hw.2 _ (mem_image_of_mem best hr)) hloc
  rw [(native_order z w g w).2.1 hdom (hg.2 w (he ▸ hmem p hp))]

/-- Logical bytes for D binary32 seed broadcasts and one word/ID pair per rank per result. -/
theorem tp_payload (D P reached : ℕ) :
    (∑ _t ∈ range (min reached D), 4) = 4 * min reached D ∧
    (∑ _t ∈ range D, 4) = 4*D ∧ (∑ _t ∈ range reached, ∑ _p ∈ range P, (4+4)) =
      reached*P*8 ∧ 4*15 = 60 := by simp [Nat.mul_comm, Nat.mul_assoc, Nat.mul_left_comm]

/-- All proposals accepted implies that the next reached slot has no draft seed. -/
theorem bonus_no_draft (draft : List ℕ) (x : ℕ → Result)
    (h : ∀ t < draft.length, draft[t]? = some (x t).1) :
    firstMismatch draft x = draft.length ∧ draft[firstMismatch draft x]? = none := by
  obtain ⟨hle, hne, _⟩ := mismatch_spec draft x
  have he := le_antisymm hle (le_of_not_gt fun ht => hne (h _ ht))
  simp [he]

/-- Reading the native word of the shadow-center winner supplies a valid bonus seed. -/
theorem bonus_shadow_seed (R : Finset ℕ) (z center u : ℕ → ℝ) {b w : ℕ}
    (hb : Winner R center b) (hu : ∀ i ∈ R, z i ≤ u i) :
    Winner (survivors R z u b) z w ↔ Winner R z w := refine_iff R z u b hb.1 hu

/-- Arbitrarily guessing a cutoff before reading a witness can prune even the sole winner. -/
theorem unwitnessed_cutoff (guess : ℝ) :
    let z := fun _ : ℕ => guess-1
    Winner {0} z 0 ∧ DefOut (z 0) guess 0 0 := by
  simp [Winner, dominates, DefOut]

/-- A strictly higher native challenger suffices to disprove draft acceptance. -/
theorem reject_challenger (R : Finset ℕ) (z : ℕ → ℝ) {d c : ℕ}
    (hc : c ∈ R) (h : z d < z c) : ¬ Winner R z d := by
  intro hd
  have hb := hd.2 c hc
  unfold dominates at hb
  grind

/-- Both completions agree on seed and first challenger and share valid upper endpoints.
The unexamined survivor decides which correction word must be returned. -/
theorem third_survivor :
    let R : Finset ℕ := {0,1,2}
    let z := fun i : ℕ => if i = 0 then (0:ℝ) else if i = 1 then 1 else 2
    let z' := fun i : ℕ => if i = 1 then (1:ℝ) else 0
    z 1 > z 0 ∧ z 2 > z 1 ∧ z 0 = z' 0 ∧ z 1 = z' 1 ∧
    (∀ i ∈ R, z' i ≤ z i) ∧ 2 ∈ survivors R z z 0 ∧
    Winner R z 2 ∧ Winner R z' 1 := by
  classical
  norm_num [Winner, dominates, survivors, DefOut, Finset.mem_insert, Finset.mem_singleton]

/-- At positive temperature every finite logit contributes strictly positive mass.
Erasing a different row strictly increases the retained draft's normalized probability. -/
theorem partition_barrier (R : Finset ℕ) (z : ℕ → ℝ) {d i : ℕ} (hd : d ∈ R)
    (hi : i ∈ R) (hne : d ≠ i) (T : ℝ) (_hT : 0 < T) :
    let mass := fun j => Real.exp (z j / T)
    let Z := ∑ j ∈ R, mass j
    let Z' := ∑ j ∈ R.erase i, mass j
    Z' < Z ∧ mass d / Z < mass d / Z' := by
  intro mass Z Z'
  have hpos : ∀ j, 0 < mass j := fun j => Real.exp_pos _
  have hsum : Z' + mass i = Z := R.sum_erase_add mass hi
  have hlt : Z' < Z := by linarith [hpos i]
  have hsmall : 0 < Z' := sum_pos' (fun j _ => (hpos j).le) ⟨d, mem_erase.mpr ⟨hne, hd⟩, hpos d⟩
  exact ⟨hlt, div_lt_div_of_pos_left (hpos d) hsmall hlt⟩

/-- With a point-mass proposer the rejection sampler accepts with the target probability.
At logits log 2 and 0, removing a certified greedy loser changes that probability. -/
theorem stochastic_witness :
    let w := Real.exp (Real.log 2)
    let l := Real.exp 0
    DefOut 0 (Real.log 2) 1 0 ∧ w+l = 3 ∧ w = 2 ∧
    min 1 ((w/(w+l))/1) = (2/3:ℝ) ∧ min 1 ((w/w)/1) = 1 := by
  dsimp only
  rw [Real.exp_log (by norm_num), Real.exp_zero]
  norm_num [DefOut, Real.log_pos (by norm_num : (1:ℝ) < 2)]

end MLResearch.QFNZeroULPVerifierLMHeadEarlyStop
