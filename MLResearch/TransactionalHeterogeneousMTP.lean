/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.JacobiDecodingAndMultiDraftOT
import MLResearch.ConstrainedBridgesAndReasoningStop
import MLResearch.MoEPrefetchAndExactSuperaccumulators

/-!
# Transactional heterogeneous multi-token prediction

Offers and verifier rows are indexed by token-ID paths. A successful walk records
the selected state after each token, including the teacher-forced correction.
A finite serving trace projects these records through slot changes and retirement.
Instantiating the state with `ReqState (Fin V)` compares the entire readable image at
each logical token position.
The cost and streaming models use finite laws and explicit physical panel widths.
-/

namespace MLResearch.TransactionalHeterogeneousMTP

open Finset MTPPrefixTree

variable {Tok S Src : Type*}

/-- A recycled external request ID receives a new generation. -/
abbrev Incarnation := ℕ × ℕ

/-- Canonical readable state in logical order. The KV payload contains every
reachable word, including live locations that a speculative ring write might overwrite. -/
structure ReqState (Tok : Type*) where
  /-- Committed token IDs in causal order. -/
  tokens : List Tok
  /-- Recurrent GDN words. -/
  gdn : List (BitVec 32)
  /-- Ordered convolution history. -/
  taps : List (BitVec 32)
  /-- Logical position of the next KV append. -/
  kvCursor : ℕ
  /-- Reachable keys and values in canonical order. -/
  kvPayload : List (BitVec 16)
  /-- Completed sparse-attention index pools. -/
  pools : List (BitVec 32)
  /-- Number of complete pools valid for ranking. -/
  validFrontier : ℕ
  /-- Raw members of the incomplete pool. -/
  quartet : List (BitVec 32)
  /-- Resolved request-local seed. -/
  seed : ℕ
  /-- Next logical target sampling position. -/
  rngPosition : ℕ
  /-- Current grammar automaton state. -/
  grammar : ℕ
  /-- An emitted token awaiting physical consumption. -/
  pending : Option Tok
  /-- Remaining sampler, model and history words. -/
  otherReadable : List (BitVec 32)

/-! ## Offer fusion and local verification -/

/-- Prefixes from one offer, truncated before insertion. -/
def offerNodes [DecidableEq Tok] (D : ℕ) (w : List Tok) : Finset (List Tok) :=
  (((w.take D).inits.toFinset).erase [])

/-- Fuse token-ID continuations supplied by prompt matches, suffix occurrences,
singleton grammar steps, or learned MTP. Repeated paths occupy one node. -/
def fused [Fintype Src] [DecidableEq Tok] (D : ℕ) (offers : Src → Finset (List Tok)) :=
  univ.biUnion fun s => (offers s).biUnion (offerNodes D)

private theorem fused_spec [Fintype Src] [DecidableEq Tok] {D : ℕ}
    {offers : Src → Finset (List Tok)} {v : List Tok} :
    v ∈ fused D offers ↔ v ≠ [] ∧ ∃ s, ∃ w ∈ offers s, v <+: w.take D := by
  simp [fused, offerNodes, List.mem_inits]
  aesop

/-- The fused trie contains exactly the supplied nonempty prefixes, with one
node per path and all its nonempty ancestors present even at the depth cap. -/
theorem fused_mem_ideal [Fintype Src] [DecidableEq Tok] (D : ℕ)
    (offers : Src → Finset (List Tok)) :
    (∀ v, v ∈ fused D offers ↔ v ≠ [] ∧ ∃ s, ∃ w ∈ offers s, v <+: w.take D) ∧
    Ideal (fused D offers) (fused D offers) ∧ ∀ v ∈ fused D offers, v.length ≤ D := by
  refine ⟨fun _ => fused_spec, ⟨Subset.rfl, fun h => (fused_spec.mp h).1 rfl, ?_⟩, ?_⟩
  · intro v hv u hu hp
    obtain ⟨_, s, w, hw, h⟩ := fused_spec.mp hv
    exact fused_spec.mpr ⟨hu, s, w, hw, hp.trans h⟩
  · intro v hv
    obtain ⟨_, s, w, hw, h⟩ := fused_spec.mp hv
    exact h.length_le.trans (by simp)

/-- The path is offered by this source, possibly as a prefix of a longer offer. -/
def Supplies (D : ℕ) (offers : Src → Finset (List Tok)) (v : List Tok) (s : Src) : Prop :=
  ∃ w ∈ offers s, v <+: w.take D

/-- Minimum-priority supplier of a path. -/
def IsOwner [LE Src] (D : ℕ) (offers : Src → Finset (List Tok)) (v : List Tok) (s : Src) : Prop :=
  Supplies D offers v s ∧ ∀ t, Supplies D offers v t → s ≤ t

/-- Sources are ordered by their distinct stable priorities. The least supplier
depends only on the membership of the offers, including for permuted or repeated inputs. -/
theorem fused_owner_canonical [Fintype Src] [LinearOrder Src] [DecidableEq Tok]
    (D : ℕ) (offers : Src → Finset (List Tok)) {v : List Tok} (hv : v ∈ fused D offers) :
    (∃! s, IsOwner D offers v s) ∧
    (∀ (raw : Src → List (List Tok)), (∀ s w, w ∈ raw s ↔ w ∈ offers s) →
      ∀ s, IsOwner D (fun t => (raw t).toFinset) v s ↔ IsOwner D offers v s) := by
  classical
  let suppliers := univ.filter fun s => ∃ w ∈ offers s, v <+: w.take D
  obtain ⟨_, s, hs⟩ := fused_spec.mp hv
  have hn : suppliers.Nonempty := ⟨s, mem_filter.mpr ⟨mem_univ _, hs⟩⟩
  have hm := (mem_filter.mp (suppliers.min'_mem hn)).2
  have least (t) (ht : ∃ w ∈ offers t, v <+: w.take D) : suppliers.min' hn ≤ t :=
    suppliers.min'_le _ (mem_filter.mpr ⟨mem_univ _, ht⟩)
  refine ⟨⟨_, ⟨hm, least⟩, fun t ht => le_antisymm (ht.2 _ hm) (least t ht.1)⟩, ?_⟩
  intro raw same s
  have eq : (fun t => (raw t).toFinset) = offers := by
    funext t
    ext w
    simpa using same t w
  rw [eq]

/-- Prediction rows read the earlier speculative depths in ascending order.
Padding has no owner or token path. -/
def predictionRows (ρ : Incarnation) (v : List Tok) : List (Option (Incarnation × List Tok)) :=
  (List.range (v.length - 1)).map fun j => some (ρ, v.take (j+1))

/-- A prediction sees exactly one ancestor at each strictly earlier positive
depth, with the same owner. The row for the edge itself is excluded. -/
theorem prediction_mask_iff_strict_ancestor (ρ σ : Incarnation) (u v : List Tok) :
    (some (σ,u) ∈ predictionRows ρ v ↔ σ = ρ ∧ u ≠ [] ∧ u <+: v ∧ u.length < v.length) ∧
    (∀ d, 0 < d → d < v.length →
      ∃! w : List Tok, some (ρ,w) ∈ predictionRows ρ v ∧ w.length = d) ∧
    none ∉ predictionRows ρ v := by
  have spec (i : Incarnation) (w : List Tok) :
      some (i,w) ∈ predictionRows ρ v ↔ i = ρ ∧ w ≠ [] ∧ w <+: v ∧ w.length < v.length := by
    constructor
    · intro h
      obtain ⟨j, hj, eq⟩ := List.mem_map.mp h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj eq)
      have hj' := List.mem_range.mp hj
      have len : (v.take (j+1)).length = j+1 := by simp [show j+1 ≤ v.length by omega]
      exact ⟨rfl, List.length_pos_iff.mp (by omega), List.take_prefix .., by omega⟩
    · rintro ⟨rfl, hn, hp, hl⟩
      have := List.length_pos_iff.mpr hn
      exact List.mem_map.mpr ⟨w.length-1, List.mem_range.mpr (by omega),
        by simp [show w.length - 1 + 1 = w.length by omega, ← List.prefix_iff_eq_take.mp hp]⟩
  refine ⟨spec _ _, ?_, by simp [predictionRows]⟩
  intro d hd hv
  have len : (v.take d).length = d := by simp [hv.le]
  exact ⟨v.take d, ⟨(spec _ _).mpr ⟨rfl, List.length_pos_iff.mp (by omega),
    List.take_prefix .., by omega⟩, len⟩, fun w hw => by
      simpa [hw.2] using List.prefix_iff_eq_take.mp ((spec _ _).mp hw.1).2.2.1⟩

/-- Backend refinement obligations are local to a row and its unique parent.
The state and logits types may both be vectors of machine words. -/
structure Verifier {L : Type*} (F : Finset (List Tok)) (base : S)
    (consume : S → Tok → S) (logits : S → L) where
  /-- Private snapshot addressed by the logical token path. -/
  snap : List Tok → S
  /-- Bit-valued readout of a row. -/
  rowLogits : List Tok → L
  /-- The empty path addresses the immutable entry image. -/
  root : snap [] = base
  /-- A legal child performs the serial local state update. -/
  edge : ∀ p x, p ++ [x] ∈ F → snap (p ++ [x]) = consume (snap p) x
  /-- A legal row implements the same readout as serial M1. -/
  readout : ∀ p, p ∈ F → rowLogits p = logits (snap p)

/-- Row-local bit refinements compose along the path from the entry snapshot. -/
theorem verifier_node_refines_teacher_force {L : Type*} {F : Finset (List Tok)} {base : S}
    {consume : S → Tok → S} {logits : S → L} (ideal : Ideal F F)
    (V : Verifier F base consume logits) {v : List Tok} (hv : v ∈ F) :
    V.snap v = v.foldl consume base ∧ V.rowLogits v = logits (V.snap v) := by
  refine ⟨?_, V.readout _ hv⟩
  induction v using List.reverseRecOn with
  | nil => exact V.root
  | append_singleton p x ih =>
    rw [V.edge _ _ hv, List.foldl_append]
    by_cases hp : p = []
    · simp [hp, V.root]
    · rw [ih (ideal.closed hv hp ⟨[x], rfl⟩)]
      rfl

/-! ## Serial steps, verified bursts and publication -/

/-- The target pick returns an empty option at a terminal state. -/
def serialLog (pick : S → Option Tok) (consume : S → Tok → S) (s : S) :
    ℕ → List (Tok × S)
  | 0 => []
  | n+1 => match pick s with
    | none => []
    | some x => (x, consume s x) :: serialLog pick consume (consume s x) n

/-- Last observable state at a frontier, including the empty frontier. -/
def post (s : S) (rows : List (Tok × S)) : S := (rows.getLast?.map Prod.snd).getD s

/-- A per-token transition certificate carries the complete post-state. -/
inductive Steps (pick : S → Option Tok) (consume : S → Tok → S) :
    S → List (Tok × S) → S → Prop
  | nil (s) : Steps pick consume s [] s
  | cons {s x xs z} : pick s = some x → Steps pick consume (consume s x) xs z →
      Steps pick consume s ((x,consume s x) :: xs) z

private theorem steps_append {p : S → Option Tok} {c : S → Tok → S} {s t z a b}
    (h : Steps p c s a t) (k : Steps p c t b z) : Steps p c s (a ++ b) z := by
  induction h with
  | nil => exact k
  | cons hx _ ih => exact .cons hx (ih k)

private theorem steps_serial {p : S → Option Tok} {c : S → Tok → S} {s xs z}
    (h : Steps p c s xs z) :
    (∀ n ≤ xs.length, xs.take n = serialLog p c s n) ∧ post s xs = z ∧
      (xs.map Prod.fst).foldl c s = z := by
  induction h with
  | nil => simp [post, serialLog]
  | @cons s x xs z hx _ ih =>
    refine ⟨?_, ?_, ih.2.2⟩
    · intro n hn
      cases n with
      | zero => rfl
      | succ n => simp [serialLog, hx, ih.1 n (by simpa using hn)]
    · have eq := ih.2.1
      simp only [post, List.getLast?_cons] at eq ⊢
      cases he : xs.getLast? <;> simpa [he] using eq

private theorem steps_take {p : S → Option Tok} {c : S → Tok → S} {s xs z}
    (h : Steps p c s xs z) (n : ℕ) :
    Steps p c s (xs.take n) (post s (xs.take n)) := by
  induction h generalizing n with
  | nil => simp [post, Steps.nil]
  | @cons s x xs z hx _ ih =>
    cases n with
    | zero => exact .nil _
    | succ n =>
      have h := Steps.cons hx (ih n)
      exact (steps_serial h).2.1 ▸ h

/-- A matched path is built by following the target pick at the parent. Each
record reads the private snapshot at its own child address. -/
inductive Accepted (F : Finset (List Tok)) (snap : List Tok → S) (pick : S → Option Tok) :
    List (Tok × S) → Prop
  | root : Accepted F snap pick []
  | hit {rows x} : Accepted F snap pick rows → pick (snap (rows.map Prod.fst)) = some x →
      (rows.map Prod.fst ++ [x]) ∈ F →
      Accepted F snap pick (rows ++ [(x, snap (rows.map Prod.fst ++ [x]))])

private theorem accepted_steps {L : Type*} {F : Finset (List Tok)} {base : S}
    {c : S → Tok → S} {logits : S → L} (V : Verifier F base c logits) {p rows}
    (a : Accepted F V.snap p rows) :
    Steps p c base rows (V.snap (rows.map Prod.fst)) ∧
    (rows = [] ∨ rows.map Prod.fst ∈ F) := by
  induction a with
  | root => exact ⟨by simpa [V.root] using Steps.nil (Tok := Tok) (consume := c) (pick := p) base,
      Or.inl rfl⟩
  | @hit rows x _ hx hm ih =>
    simp only [List.map_append, List.map_cons, List.map_nil]
    refine ⟨?_, Or.inr hm⟩
    rw [V.edge _ _ hm]
    exact steps_append ih.1 (.cons hx (.nil _))

private theorem steps_finish {p : S → Option Tok} {c : S → Tok → S} {s xs z}
    (h : Steps p c s xs z) (n : ℕ) (cap : xs.length ≤ n)
    (done : xs.length = n ∨ p z = none) : xs = serialLog p c s n := by
  induction h generalizing n with
  | nil =>
    cases n with
    | zero => rfl
    | succ n => simp_all [serialLog]
  | cons hx _ ih =>
    cases n with
    | zero => simp at cap
    | succ n => simp [serialLog, hx, ← ih n (by simpa using cap) (by simpa using done)]

private theorem steps_prefix {p : S → Option Tok} {c : S → Tok → S} {s xs z}
    (h : Steps p c s xs z) {n} (hn : xs.length ≤ n) : xs <+: serialLog p c s n := by
  induction h generalizing n with
  | nil => simp
  | cons hx _ ih =>
    cases n with
    | zero => simp at hn
    | succ n => simpa [serialLog, hx] using ih (n := n) (by simpa using hn)

/-- A maximal target-guided walk emits its accepted path and the first missing
child (also the bonus at the depth cap). Its records are the serial prefix. -/
private theorem maximal_walk_prefix {L : Type*} [DecidableEq Tok] {F : Finset (List Tok)}
    {base : S} {c : S → Tok → S} {logits : S → L} (V : Verifier F base c logits)
    (ideal : Ideal F F) {D : ℕ} (depth : ∀ v ∈ F, v.length ≤ D)
    {p rows x} (a : Accepted F V.snap p rows) (pick : p (V.snap (rows.map Prod.fst)) = some x)
    (miss : rows.map Prod.fst ++ [x] ∉ F) :
    let out := rows ++ [(x, c (V.snap (rows.map Prod.fst)) x)]
    let target := serialLog p c base (D+1)
    matched F (target.map Prod.fst) = rows.length ∧
      out = target.take (rows.length+1) ∧ rows.length ≤ D := by
  intro out target
  obtain ⟨valid, path⟩ := accepted_steps V a
  have step : Steps p c base out _ := steps_append valid (.cons pick (.nil _))
  have bound : rows.length ≤ D := by
    rcases path with rfl | hm
    · simp
    · simpa using depth _ hm
  have initial : out <+: target := steps_prefix step (by simp [out, bound])
  have ids := initial.map Prod.fst
  have plen : out.length = rows.length+1 := by simp [out]
  refine ⟨?_, by simpa [plen] using List.prefix_iff_eq_take.mp initial, bound⟩
  rw [matched_eq_deepest ideal]
  apply le_antisymm
  · apply Finset.sup_le
    intro v hv
    obtain ⟨mem, hp⟩ := mem_filter.mp hv
    by_contra! longer
    have short : out.map Prod.fst <+: v :=
      (List.prefix_iff_eq_take.mpr (by
        rw [List.prefix_iff_eq_take.mp hp, List.take_take, List.length_map, plen,
          Nat.min_eq_left (by omega)]
        simpa [plen] using List.prefix_iff_eq_take.mp ids))
    exact miss (by simpa [out] using ideal.closed mem (by simp [out]) short)
  · rcases path with rfl | hm
    · simp
    · have hp : rows.map Prod.fst <+: target.map Prod.fst :=
        (show rows <+: out from ⟨_, rfl⟩).map Prod.fst |>.trans ids
      simpa using le_sup (f := List.length) (mem_filter.mpr ⟨hm, hp⟩)

/-- Follow matching children from the current path. At the depth boundary the
next target pick is the bonus, and a terminal pick ends the walk without a bonus. -/
def walkFrom [DecidableEq Tok] (F : Finset (List Tok)) (snap : List Tok → S) (p : S → Option Tok)
    (rows : List (Tok × S)) : ℕ → List (Tok × S) × Option Tok
  | 0 => (rows, p (snap (rows.map Prod.fst)))
  | n+1 =>
    match p (snap (rows.map Prod.fst)) with
    | none => (rows, none)
    | some x =>
      let child := rows.map Prod.fst ++ [x]
      if child ∈ F then walkFrom F snap p (rows ++ [(x,snap child)]) n else (rows,some x)

private def WalkResult (F : Finset (List Tok)) (snap : List Tok → S) (p : S → Option Tok)
    (result : List (Tok × S) × Option Tok) : Prop :=
  Accepted F snap p result.1 ∧ p (snap (result.1.map Prod.fst)) = result.2 ∧
    ∀ x ∈ result.2, result.1.map Prod.fst ++ [x] ∉ F

private theorem walkFrom_spec [DecidableEq Tok] {F : Finset (List Tok)} {snap : List Tok → S}
    {p : S → Option Tok} {rows : List (Tok × S)} (a : Accepted F snap p rows) (fuel : ℕ)
    (depth : ∀ v ∈ F, v.length ≤ rows.length+fuel) :
    WalkResult F snap p (walkFrom F snap p rows fuel) := by
  unfold WalkResult
  induction fuel generalizing rows with
  | zero =>
    refine ⟨a, rfl, fun x _ mem => ?_⟩
    simpa [walkFrom] using depth _ mem
  | succ n ih =>
    cases hx : p (snap (rows.map Prod.fst)) with
    | none => simp [walkFrom, hx, a]
    | some x =>
      by_cases hm : rows.map Prod.fst ++ [x] ∈ F
      · simp only [walkFrom, hx, hm, ↓reduceIte]
        apply ih (.hit a hx hm)
        intro v hv
        have cap := depth v hv
        simp only [List.length_append, List.length_cons, List.length_nil]
        omega
      · simp [walkFrom, hx, hm, a]

/-- Running the verifier from the root determines its own acceptance count.
On a live horizon the selected records and the correction or bonus coincide
with the serial prefix. Singleton grammar shortcuts require positive mass at
every causal prefix. -/
theorem verified_walk_eq_serial_prefix {L : Type*} [DecidableEq Tok] {F : Finset (List Tok)}
    {base : S} {c : S → Tok → S} {logits : S → L} (V : Verifier F base c logits)
    (ideal : Ideal F F) {D : ℕ} (depth : ∀ v ∈ F, v.length ≤ D)
    (p : S → Option Tok) (live : (serialLog p c base (D+1)).length = D+1) :
    let w := walkFrom F V.snap p [] D
    let target := serialLog p c base (D+1)
    (∃ x, w.2 = some x ∧ matched F (target.map Prod.fst) = w.1.length ∧
      w.1 ++ [(x,c (V.snap (w.1.map Prod.fst)) x)] = target.take (w.1.length+1) ∧
      w.1.length ≤ D) ∧
    (∀ k (mass law : Fin k → Tok → ℝ) (idAt : Fin k → Tok),
      (∀ j, 0 < mass j (idAt j)) →
      (∀ j, ConstrainedBridgesAndReasoningStop.maskedLaw (mass j) {idAt j} = some (law j)) →
      (∏ j, law j (idAt j)) = 1) := by
  intro w target
  have spec := walkFrom_spec (Accepted.root (F := F) (snap := V.snap) (pick := p)) D
    (by simpa using depth)
  change Accepted F V.snap p w.1 ∧ _ at spec
  obtain ⟨a, pick, missing⟩ := spec
  refine ⟨?_, fun _ mass law ids => ConstrainedBridgesAndReasoningStop.singleton_bridge_product mass law ids⟩
  cases hx : w.2 with
  | some x => exact ⟨x, rfl, maximal_walk_prefix V ideal depth a (pick.trans hx) (missing x hx)⟩
  | none =>
    obtain ⟨valid, path⟩ := accepted_steps V a
    have cap : w.1.length ≤ D := by
      rcases path with empty | hm
      · simp [empty]
      · simpa using depth _ hm
    have stop := steps_finish valid (D+1) (by omega) (Or.inr (pick.trans hx))
    have len := congrArg List.length stop
    omega

/-- An optional final target token is consumed exactly once. A stopped walk may
end at an accepted snapshot. -/
def burst (rows : List (Tok × S)) (s : S) (c : S → Tok → S) (last : Option Tok) :=
  rows ++ last.toList.map fun x => (x, c s x)

private theorem burst_steps {L : Type*} {F : Finset (List Tok)} {base : S}
    {c : S → Tok → S} {logits : S → L} (V : Verifier F base c logits) {p rows last}
    (a : Accepted F V.snap p rows)
    (ok : ∀ x ∈ last, p (V.snap (rows.map Prod.fst)) = some x) :
    Steps p c base (burst rows (V.snap (rows.map Prod.fst)) c last)
      (post base (burst rows (V.snap (rows.map Prod.fst)) c last)) := by
  have h := (accepted_steps V a).1
  cases last with
  | none => simpa [burst, (steps_serial h).2.1] using h
  | some x =>
    have step := steps_append h (.cons (ok x rfl) (.nil _))
    simpa [burst, post] using step

/-- Owner, generation, and entry version must match at publication. -/
abbrev Binding := Incarnation × ℕ

/-- Private writes only reach the live projection through this checked cut. -/
def publish (entry live : Binding) (abort : Bool) (current : S) (rows : List (Tok × S))
    (cut : ℕ) : List (Tok × S) × S :=
  if !abort && decide (entry = live) then (rows.take cut, post current (rows.take cut))
  else ([], current)

/-- Materialize the one outstanding token and clear its pending marker. -/
def materialize (c : S → Tok → S) (image : S × Option Tok) : S × Option Tok :=
  (image.2.elim image.1 (c image.1), none)

/-- Publishing any cut restores the complete serial state there. Aborted and
stale transactions preserve the current live state, even if their entry differs. -/
theorem commit_rollback_exact {L : Type*} {F : Finset (List Tok)} {base : S}
    {c : S → Tok → S} {logits : S → L} (V : Verifier F base c logits) {p rows last}
    (a : Accepted F V.snap p rows) (ok : ∀ x ∈ last, p (V.snap (rows.map Prod.fst)) = some x)
    (entry live : Binding) (cut : ℕ) :
    let records := burst rows (V.snap (rows.map Prod.fst)) c last
    let out := publish entry entry false base records cut
    Steps p c base out.1 out.2 ∧ out.2 = (out.1.map Prod.fst).foldl c base ∧
    (∀ current, publish entry live true current records cut = ([],current)) ∧
    (entry ≠ live → ∀ current, publish entry live false current records cut = ([],current)) ∧
    (let ready := materialize c (V.snap (rows.map Prod.fst), last)
     ready.1 = post base records ∧ materialize c ready = ready) := by
  have h := steps_take (burst_steps V a ok) cut
  refine ⟨by simpa [publish] using h, by simpa [publish] using (steps_serial h).2.2.symm,
    by simp [publish], fun ne _ => by simp [publish, ne], ?_⟩
  have entryState := (steps_serial (accepted_steps V a).1).2.1
  cases last with
  | none => simpa [materialize, burst] using entryState.symm
  | some x => simp [materialize, burst, post]

/-- Two policies agree on IDs and complete state at every common frontier.
Completion uses a shared cap or the first state with no target pick. -/
theorem proposal_independent_at_frontier {p : S → Option Tok} {c : S → Tok → S} {s a b u v}
    (left : Steps p c s a u) (right : Steps p c s b v) (budget : ℕ) :
    (∀ n ≤ min a.length b.length, a.take n = serialLog p c s n ∧
      b.take n = serialLog p c s n ∧ post s (a.take n) = post s (b.take n)) ∧
    (a.length ≤ budget → b.length ≤ budget → (a.length = budget ∨ p u = none) →
      (b.length = budget ∨ p v = none) → a = b ∧ u = v) := by
  constructor
  · intro n hn
    have hl := (steps_serial left).1 n (le_min_iff.mp hn).1
    have hr := (steps_serial right).1 n (le_min_iff.mp hn).2
    exact ⟨hl, hr, by rw [hl, hr]⟩
  · intro ha hb da db
    have eq := (steps_finish left _ ha da).trans (steps_finish right _ hb db).symm
    exact ⟨eq, by rw [← (steps_serial left).2.1, ← (steps_serial right).2.1, eq]⟩

/-- All target decisions use a common purpose and subindex at each logical
position. Arbitrary lane metadata and proposal draws can vary across executions. -/
theorem position_keyed_rng_noninterference {Noise Meta : Type*} {K : ℕ}
    (draw : ℕ → ℕ → ℕ → ℕ → Noise) (seed pos purpose : ℕ)
    (words : Meta → ℕ → ℕ → Noise)
    (keyed : ∀ env position subindex, words env position subindex = draw seed position purpose subindex)
    (position : S → ℕ) (pick : S → (ℕ → Noise) → Option Tok) (consume : S → Tok → S)
    (sample : ∀ j : Fin K, (ℕ → Noise) → (∀ i : Fin K, i.val < j.val → Tok) → Tok)
    (initial : Meta → Fin K → Tok) (a b : Meta) :
    let target := fun env s => pick s (words env (position s))
    let rule := fun env (j : Fin K) => sample j (words env (pos+j.val))
    (∀ k subindex, words a k subindex = words b k subindex) ∧
    (∀ s n, serialLog (target a) consume s n = serialLog (target b) consume s n) ∧
    (JacobiDecodingAndMultiDraftOT.jacobiStep (rule a))^[K] (initial a) =
      (JacobiDecodingAndMultiDraftOT.jacobiStep (rule b))^[K] (initial b) := by
  intro target rule
  have eq : words a = words b := funext fun k => funext fun j =>
    (keyed a k j).trans (keyed b k j).symm
  refine ⟨fun k j => congrFun (congrFun eq k) j, ?_, ?_⟩
  · intro s n
    simp [target, eq]
  · have path (env : Meta) := JacobiDecodingAndMultiDraftOT.frozen_noise_pathwise
      (fun j : Fin K => words env (pos+j.val)) sample (initial env)
    rw [path a, path b]
    simp [eq]

/-! ## Ownership and projected event histories -/

/-- Owner lookup and physical storage for a finite set of live incarnations. -/
structure Layout (cap : ℕ) (S : Type*) where
  /-- Incarnations resident in the current allocation. -/
  active : Finset Incarnation
  /-- Physical slot assigned to an owner. -/
  slot : Incarnation → Fin cap
  /-- Live owners have distinct physical addresses. -/
  distinct : Set.InjOn slot active
  /-- Readable words and request-local metadata in each slot. -/
  memory : Fin cap → S

/-- Read a live incarnation through its current slot. -/
def Layout.lookup {cap : ℕ} (l : Layout cap S) (i : Incarnation) :=
  if i ∈ l.active then some (l.memory (l.slot i)) else none

/-- Compaction transports all owner fields by the same slot permutation. A fresh
arrival occupies a free slot. Departure saves the observation before erasing ownership. -/
theorem lifecycle_projection_frame {cap : ℕ} (l : Layout cap S) (perm : Equiv.Perm (Fin cap))
    (fresh gone : Incarnation) (hf : fresh ∉ l.active) (hg : gone ∈ l.active)
    (slot : Fin cap) (free : ∀ i ∈ l.active, l.slot i ≠ slot) (prefill : S) :
    let moved : Layout cap S := ⟨l.active, perm ∘ l.slot, perm.injective.comp_injOn l.distinct,
      l.memory ∘ perm.symm⟩
    let arrive := fun i => if i ∈ insert fresh l.active then
      some (Function.update l.memory slot prefill (if i = fresh then slot else l.slot i)) else none
    let depart := fun i => if i ∈ l.active.erase gone then some (l.memory (l.slot i)) else none
    moved.lookup = l.lookup ∧ arrive = Function.update l.lookup fresh (some prefill) ∧
      depart = Function.update l.lookup gone none ∧ l.lookup gone = some (l.memory (l.slot gone)) ∧
      (∀ oldVersion newVersion, ((gone,oldVersion) : Binding) ≠ (fresh,newVersion)) := by
  dsimp only
  refine ⟨by funext i; simp [Layout.lookup], ?_, ?_, by simp [Layout.lookup, hg], ?_⟩
  · funext i
    by_cases eq : i = fresh
    · simp [eq]
    · by_cases hi : i ∈ l.active <;> simp_all [Layout.lookup, Function.update]
  · funext i
    by_cases eq : i = gone <;> simp [eq, Layout.lookup, Function.update]
  · intro _ _ e
    exact hf ((Prod.mk.inj e).1 ▸ hg)

/-- Logical projection retains the last state when a request departs. -/
inductive Lane (S : Type*) where
  | unborn
  | live (version : ℕ) (state : S)
  | retired (state : S)
  deriving DecidableEq

/-- State at an observation, including the prefill convention for an empty log. -/
def Lane.observe (initial : S) : Lane S → S
  | .unborn => initial
  | .live _ s | .retired s => s

/-- A physical row map is encapsulated by the private snapshot lookup. Each
owner supplies its own matched path, final token and budget or terminal cut. -/
structure Transaction (Tok S : Type*) where
  /-- Incarnation and version captured at entry. -/
  entry : Binding
  /-- Immutable logical state captured at entry. -/
  base : S
  /-- Paths retained for this owner. -/
  tree : Finset (List Tok)
  /-- Size of the captured physical bank, including padding and the entry row. -/
  rowCount : ℕ
  /-- Request-local translation from token paths to physical restore addresses. -/
  row : List Tok → Fin rowCount
  /-- Immutable physical row contents during verification and publication. -/
  privateRows : Fin rowCount → S
  /-- Ordered accepted tokens and their selected post-states. -/
  accepted : List (Tok × S)
  /-- Correction or bonus when emitted. -/
  finalToken : Option Tok
  /-- Maximum number of records published at this boundary. -/
  cut : ℕ

/-- Access the captured physical snapshot through its logical row address. -/
def Transaction.snap (t : Transaction Tok S) (v : List Tok) : S := t.privateRows (t.row v)

/-- Records selected by the request-local restore address. -/
def Transaction.records (t : Transaction Tok S) (c : S → Tok → S) :=
  (burst t.accepted (t.snap (t.accepted.map Prod.fst)) c t.finalToken).take t.cut

/-- Local obligations on private row computations and the target-guided walk. -/
structure Transaction.Certified (t : Transaction Tok S) (p : S → Option Tok)
    (c : S → Tok → S) : Prop where
  /-- The entry snapshot has the captured bits. -/
  root : t.snap [] = t.base
  /-- Private child writes refine the local teacher-forced transition. -/
  edge : ∀ v x, v ++ [x] ∈ t.tree → t.snap (v ++ [x]) = c (t.snap v) x
  /-- Every accepted edge matches the target decision at its parent. -/
  path : Accepted t.tree t.snap p t.accepted
  /-- The correction or bonus uses the target decision after the accepted path. -/
  lastPick : ∀ x ∈ t.finalToken, p (t.snap (t.accepted.map Prod.fst)) = some x

private theorem transaction_steps {t : Transaction Tok S} {p c} (h : t.Certified p c) :
    Steps p c t.base (t.records c) (post t.base (t.records c)) := by
  let V : Verifier t.tree t.base c (id : S → S) :=
    ⟨t.snap, t.snap, h.root, h.edge, fun _ _ => rfl⟩
  exact steps_take (burst_steps V h.path h.lastPick) _

/-- Candidate writes are immutable between validation and atomic publication. -/
def replacement (t : Transaction Tok S) (c : S → Tok → S) :=
  Lane.live (t.entry.2 + 1) (post t.base (t.records c))

/-- Every version and incarnation must validate in the same entry image. -/
def BatchValid (owners : Finset Incarnation) (tx : Incarnation → Transaction Tok S)
    (before : Incarnation → Lane S) : Prop :=
  ∀ i ∈ owners, (tx i).entry.1 = i ∧ before i = .live (tx i).entry.2 (tx i).base

/-- Simultaneous publication on disjoint logical owners. -/
def batchWrite (owners : Finset Incarnation) (write before : Incarnation → Lane S) :=
  fun i => if i ∈ owners then write i else before i

private theorem ordered_write (order : List Incarnation) (write before : Incarnation → Lane S) :
    order.foldl (fun m i => Function.update m i (write i)) before =
      batchWrite order.toFinset write before := by
  induction order generalizing before with
  | nil => funext j; simp [batchWrite]
  | cons i order ih =>
    rw [List.foldl_cons, ih]
    funext j
    by_cases hi : j = i <;> by_cases hj : j ∈ order <;> simp_all [batchWrite, Function.update]

/-- Each successful lane publishes its own clipped serial records. All other
lanes stutter. Every enumeration gives the same simultaneous write. -/
theorem heterogeneous_batch_step_projects (owners : Finset Incarnation)
    (tx : Incarnation → Transaction Tok S) (before : Incarnation → Lane S)
    (p : Incarnation → S → Option Tok) (c : Incarnation → S → Tok → S)
    (valid : BatchValid owners tx before) (cert : ∀ i ∈ owners, (tx i).Certified (p i) (c i)) :
    let write := fun i => replacement (tx i) (c i)
    let after := batchWrite owners write before
    (∀ i ∈ owners, before i = .live (tx i).entry.2 (tx i).base ∧ after i = write i ∧
      Steps (p i) (c i) (tx i).base ((tx i).records (c i)) (post (tx i).base ((tx i).records (c i)))) ∧
    (∀ i ∉ owners, after i = before i) ∧
    ∀ order : List Incarnation, order.toFinset = owners →
      order.foldl (fun m i => Function.update m i (write i)) before = after := by
  refine ⟨fun i hi => ⟨(valid i hi).2, ite_eq_left hi, transaction_steps (cert i hi)⟩,
    fun _ hi => ite_eq_right hi, ?_⟩
  intro order eq
  rw [ordered_write, eq]

/-- Events with no committed records include private verification, aborts and
owner-preserving migrations. Batches use one entry image for every check. -/
inductive Event (Tok S : Type*) where
  | stutter
  | arrive (i : Incarnation)
  | depart (i : Incarnation)
  | batch (owners : Finset Incarnation) (tx : Incarnation → Transaction Tok S)

/-- A legal batch has certified verifier rows. Stale bindings can occur in a legal trace. -/
def Event.Legal (p : Incarnation → S → Option Tok) (c : Incarnation → S → Tok → S) :
    Event Tok S → Prop
  | .batch owners tx => ∀ i ∈ owners, (tx i).Certified (p i) (c i)
  | _ => True

/-- Operational transition and emitted records, read at one logical owner. -/
noncomputable def Event.apply (e : Event Tok S) (prefill : Incarnation → S)
    (c : Incarnation → S → Tok → S) (before : Incarnation → Lane S) (i : Incarnation) :
    Lane S × List (Tok × S) := by
  classical
  exact match e with
  | .stutter => (before i, [])
  | .arrive j => (if j = i then match before i with
      | .unborn => .live 0 (prefill i)
      | l => l else before i, [])
  | .depart j => (if j = i then match before i with
      | .live _ s => .retired s
      | l => l else before i, [])
  | .batch owners tx =>
    if BatchValid owners tx before ∧ i ∈ owners then
      (replacement (tx i) (c i), (tx i).records (c i)) else (before i, [])

private theorem event_steps (e : Event Tok S) (prefill : Incarnation → S)
    (p : Incarnation → S → Option Tok) (c : Incarnation → S → Tok → S)
    (legal : e.Legal p c) (before : Incarnation → Lane S) (i : Incarnation) :
    let out := e.apply prefill c before i
    Steps (p i) (c i) ((before i).observe (prefill i)) out.2 (out.1.observe (prefill i)) := by
  classical
  cases e with
  | stutter => exact .nil _
  | arrive j =>
    by_cases eq : j = i <;> cases h : before i <;> simp [Event.apply, eq, h, Lane.observe, Steps.nil]
  | depart j =>
    by_cases eq : j = i <;> cases h : before i <;> simp [Event.apply, eq, h, Lane.observe, Steps.nil]
  | batch owners tx =>
    by_cases h : BatchValid owners tx before ∧ i ∈ owners
    · have lane := (heterogeneous_batch_step_projects owners tx before p c h.1 legal).1 i h.2
      simpa [Event.apply, h, lane.1, replacement, Lane.observe] using lane.2.2
    · simp [Event.apply, h, Steps.nil]

/-- Replay events in time order, retaining retired observations and concatenating
only the records actually emitted by the specified incarnation. -/
noncomputable def replay (prefill : Incarnation → S) (c : Incarnation → S → Tok → S)
    (before : Incarnation → Lane S) : List (Event Tok S) → Incarnation → Lane S × List (Tok × S)
  | [], i => (before i, [])
  | e :: es, i =>
    let out := e.apply prefill c before
    let rest := replay prefill c (fun j => (out j).1) es i
    (rest.1, (out i).2 ++ rest.2)

/-- Committed IDs and post-states of one incarnation in event order. -/
noncomputable def projectCommits (prefill : Incarnation → S) (c : Incarnation → S → Tok → S)
    (events : List (Event Tok S)) (ρ : Incarnation) :=
  (replay prefill c (fun _ => .unborn) events ρ).2

/-- The per-token log commutes with projection of any finite serving history.
The final live or retired observation is the last post-state, or prefill at length zero. -/
theorem request_trace_eq_serialM1 (prefill : Incarnation → S)
    (p : Incarnation → S → Option Tok) (c : Incarnation → S → Tok → S)
    (events : List (Event Tok S)) (legal : ∀ e ∈ events, e.Legal p c) (ρ : Incarnation) :
    let result := replay prefill c (fun _ => .unborn) events ρ
    let log := projectCommits prefill c events ρ
    log = serialLog (p ρ) (c ρ) (prefill ρ) log.length ∧
      result.1.observe (prefill ρ) = post (prefill ρ) log := by
  have history (before : Incarnation → Lane S) :
      let r := replay prefill c before events ρ
      Steps (p ρ) (c ρ) ((before ρ).observe (prefill ρ)) r.2 (r.1.observe (prefill ρ)) := by
    induction events generalizing before with
    | nil => exact .nil _
    | cons e es ih =>
      exact steps_append (event_steps _ _ _ _ (legal e List.mem_cons_self) before ρ)
        (ih (fun f hf => legal f (List.mem_cons_of_mem _ hf)) (fun j => (e.apply prefill c before j).1))
  have h := steps_serial (history (fun _ => .unborn))
  exact ⟨by simpa [projectCommits, Lane.observe] using h.1 _ le_rfl, h.2.1.symm⟩

/-- With linked outgoing and incoming debt, all interior boundary terms cancel.
The boundary formula also applies to an empty accounting window. -/
theorem publication_debt_telescope (n : ℕ) (output published debt : ℕ → ℤ)
    (carry : ∀ j < n, debt (j+1) = output j - published j) :
    let newly := fun j => output j - debt j
    (∀ j < n, published j = newly j + debt j - debt (j+1)) ∧
    (∑ j ∈ range n, published j) - (∑ j ∈ range n, newly j) = debt 0 - debt n ∧
    ∀ j < n, ∀ A : ℕ, published j = 1 + A → newly j = 1 + A + debt (j+1) - debt j := by
  dsimp only
  refine ⟨fun j hj => by rw [carry j hj]; ring, ?_, fun j hj A h => by
    rw [carry j hj, h]; ring⟩
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, sum_range_succ]
    have := ih (fun j hj => carry j (by omega))
    linarith [carry n (by omega)]


/-! ## Expected yield and physical work -/

variable {Ω : Type*}

/-- A normalized law on a finite outcome space. Outcomes can jointly encode
the proposals, target path, runtime and number of emitted tokens. -/
structure RoundLaw (Ω : Type*) [Fintype Ω] where
  /-- Mass assigned to each joint outcome. -/
  mass : Ω → ℝ
  /-- Every outcome has nonnegative mass. -/
  nonneg : ∀ w, 0 ≤ mass w
  /-- Total round mass is one. -/
  total : ∑ w, mass w = 1

/-- Expectation under the round law. -/
noncomputable def RoundLaw.mean [Fintype Ω] (P : RoundLaw Ω) (f : Ω → ℝ) := ∑ w, P.mass w * f w

/-- Probability that at least the first j edges survive. -/
noncomputable def survival [Fintype Ω] (P : RoundLaw Ω) (A : Ω → ℕ) (j : ℕ) :=
  P.mean fun w => if j ≤ A w then 1 else 0

/-- Summing finite tail indicators gives the eager yield. Conditional hazards
are multiplied only along the surviving path. For a fixed trie this equals one plus gain. -/
theorem expected_emissions_survival [Fintype Ω] (P : RoundLaw Ω) (A : Ω → ℕ) (D : ℕ)
    (cap : ∀ w, A w ≤ D) (a : ℕ → ℝ)
    (hazard : ∀ j < D, survival P A (j+1) = survival P A j * a (j+1)) :
    P.mean (fun w => 1 + A w) = 1 + ∑ j ∈ range D, survival P A (j+1) ∧
    P.mean (fun w => 1 + A w) = 1 + ∑ j ∈ range D, ∏ k ∈ range (j+1), a (k+1) ∧
    ∀ (law : Law Tok) [DecidableEq Tok] (F : Finset (List Tok)),
      (∑ x ∈ law.paths, law.weight x * (1 + matched F x)) = 1 + gain law F := by
  have indicators (w) : (A w : ℝ) = ∑ j ∈ range D, if j+1 ≤ A w then (1 : ℝ) else 0 := by
    have eq : (range D).filter (fun j => j+1 ≤ A w) = range (A w) := by
      ext j
      simp only [mem_filter, mem_range]
      have := cap w
      omega
    simp only [sum_boole, eq, card_range]
  have sumTail : P.mean (fun w => 1 + A w) = 1 + ∑ j ∈ range D, survival P A (j+1) := by
    simp only [RoundLaw.mean, mul_add, mul_one, sum_add_distrib, P.total, survival]
    conv_lhs => enter [2, 2, w, 2]; rw [indicators w]
    simp_rw [mul_sum]
    rw [sum_comm]
  have chain (n) (hn : n ≤ D) : survival P A n = ∏ k ∈ range n, a (k+1) := by
    induction n with
    | zero => simp [survival, RoundLaw.mean, P.total]
    | succ n ih => rw [hazard n (by omega), ih (by omega), prod_range_succ]
  refine ⟨sumTail, sumTail.trans (congrArg (1 + ·) (sum_congr rfl fun j hj =>
    chain _ (mem_range.mp hj))), ?_⟩
  intro law _ F
  simp only [mul_add, mul_one, sum_add_distrib, law.total, expected_length_eq_gain]

/-- Savings count only displaced learned calls. The TPOT identities use mean
savings over rounds and charge all additional work to the new policy. -/
theorem fusion_savings_and_tpot (N F : ℕ) (hf : F ≤ N) (cd cf t saved h μ μ' : ℚ)
    (yieldPos : 0 < μ) (newPos : 0 < μ') :
    N*cd - ((N-F : ℕ)*cd + F*cf) = F*(cd-cf) ∧
    (0 < N → F*(cd-cf) = N*((F : ℚ)/N)*(cd-cf)) ∧
    t/μ - (t-saved+h)/μ = (saved-h)/μ ∧
    ((t-saved+h)/μ' < t/μ ↔ (t-saved+h)*μ < t*μ') ∧
    6*(4-1/4 : ℚ) = 45/2 ∧ (45/2 : ℚ)/5 = 9/2 := by
  refine ⟨by rw [Nat.cast_sub hf]; ring, ?_, by ring, div_lt_div_iff₀ newPos yieldPos,
    by norm_num, by norm_num⟩
  intro hn
  field_simp

open MTPTileAndThroughput

/-- Packed dense and expert schedules attain their respective lower bounds.
One visit per distinct expert is exact precisely when every hit count fits. -/
theorem physical_panel_cost {E : Type*} [DecidableEq E] [Fintype E] (M P : ℕ) (hP : 0 < P)
    (rows : List (Finset E)) (width : E → ℕ) (hw : ∀ e, 0 < width e) :
    IsLeast {n | ∃ tiles, AdmissibleTiles M P tiles ∧ tiles.length = n} (passes M P) ∧
    IsLeast {n | ∃ t : E → List ℕ, (∀ e, AdmissibleTiles (hits rows e) (width e) (t e)) ∧
      (∑ e, (t e).length) = n} (panelWork rows width (fun _ => 1)) ∧
    (panelWork rows width (fun _ => 1) = (seen rows).card ↔ ∀ e, hits rows e ≤ width e) ∧
    passes 8 8 = 1 ∧ passes 9 8 = 2 := by
  have support : (∑ e : E, if 0 < hits rows e then 1 else 0) = (seen rows).card := by
    simp only [← mem_seen_iff, sum_boole, filter_mem_eq_inter, univ_inter, Nat.cast_id]
  let active := fun e => if 0 < hits rows e then 1 else 0
  have lower (e) : active e ≤ passes (hits rows e) (width e) := by
    dsimp [active]
    split_ifs with h
    · have := (passes_le_iff (hits rows e) (width e) 0 (hw e)).not.mpr (by simpa using h.ne')
      omega
    · exact Nat.zero_le _
  have work : panelWork rows width (fun _ => 1) = ∑ e, passes (hits rows e) (width e) := by
    simp [panelWork]
  obtain ⟨t, ht, count⟩ := panelWork_attained rows width (fun _ => 1) hw
  refine ⟨⟨⟨_, packedTiles_spec M P hP⟩, ?_⟩, ⟨⟨t, ht, by simpa using count⟩, ?_⟩, ?_, rfl, rfl⟩
  · rintro _ ⟨tiles, legal, rfl⟩
    exact passes_le_schedule hP legal
  · rintro _ ⟨tiles, legal, rfl⟩
    simpa using panelWork_le_schedule rows width (fun _ => 1) tiles hw legal
  · rw [work, ← support, eq_comm, sum_eq_sum_iff_of_le (fun e _ => lower e)]
    constructor
    · intro h e
      have eq := h e (mem_univ e)
      apply (show passes (hits rows e) (width e) ≤ 1 ↔ _ by simpa using passes_le_iff _ _ 1 (hw e)).mp
      rw [← eq]
      dsimp [active]
      split_ifs <;> omega
    · intro h e _
      by_cases pos : 0 < hits rows e
      · apply le_antisymm (lower e)
        simpa [active, pos] using (passes_le_iff _ _ 1 (hw e)).mpr (by simpa using h e)
      · simp [active, Nat.eq_zero_of_not_pos pos, passes_zero _ (hw e)]

/-- Uniform product space of m independently chosen k-subsets. -/
def routeSpace (E k m : ℕ) : Finset (Fin m → Finset (Fin E)) :=
  Fintype.piFinset fun _ => (univ : Finset (Fin E)).powersetCard k

/-- Counting absent paths on the product space derives the marginal and the
mean union without assuming independence among experts within one route. -/
theorem expected_expert_union (E k m : ℕ) (positive : 0 < E) (hk : k ≤ E) :
    let paths := routeSpace E k m
    let unionOf := fun f : Fin m → Finset (Fin E) => univ.biUnion f
    let probHit := fun e => ((paths.filter fun f => e ∈ unionOf f).card : ℝ) / paths.card
    ((∑ f ∈ paths, ((unionOf f).card : ℝ)) / paths.card = ∑ e, probHit e) ∧
      (∑ e, probHit e) = MoEPrefetchAndExactSuperaccumulators.expectedOccupancy
        (fun _ : Fin E => (k : ℝ)/E) m ∧
      (∑ e, probHit e) = E * (1-(1-(k : ℝ)/E)^m) := by
  intro paths unionOf hit
  have total : paths.card = (E.choose k)^m := by simp [paths, routeSpace, Fintype.card_piFinset, card_powersetCard]
  have denom : (0 : ℝ) < E.choose k := by exact_mod_cast Nat.choose_pos hk
  have ratio : (((E-1).choose k : ℕ) : ℝ) / E.choose k = 1 - (k : ℝ)/E := by
    obtain ⟨d, rfl⟩ := Nat.exists_eq_succ_of_ne_zero positive.ne'
    have eq := Nat.choose_mul_succ_eq d k
    have realEq := congrArg (fun n : ℕ => (n : ℝ)) eq
    push_cast [Nat.cast_sub hk] at realEq
    simp only [Nat.succ_sub_one, Nat.cast_succ]
    field_simp
    linarith
  have point (e : Fin E) : hit e = 1 - (1-(k : ℝ)/E)^m := by
    have absent : paths.filter (fun f => e ∉ unionOf f) =
        Fintype.piFinset (fun _ : Fin m => (univ.erase e).powersetCard k) := by
      ext f
      simp only [paths, routeSpace, mem_filter, Fintype.mem_piFinset, mem_powersetCard,
        subset_univ, true_and, unionOf, mem_biUnion, mem_univ, not_exists, subset_erase]
      aesop
    have both := paths.card_filter_add_card_filter_not (fun f => e ∈ unionOf f)
    rw [absent, total] at both
    simp only [Fintype.card_piFinset, card_powersetCard, card_erase_of_mem (mem_univ e),
      card_univ, Fintype.card_fin, prod_const] at both
    have eq : (((paths.filter fun f => e ∈ unionOf f).card : ℕ) : ℝ) +
        ((E-1).choose k : ℝ)^m = (E.choose k : ℝ)^m := by exact_mod_cast both
    dsimp [hit]
    rw [total, Nat.cast_pow, ← ratio, div_pow]
    field_simp
    linarith
  refine ⟨?_, by simp [point, MoEPrefetchAndExactSuperaccumulators.expectedOccupancy],
    by simp [point, mul_sub]⟩
  simp only [hit, ← sum_div]
  congr 1
  have card (s : Finset (Fin E)) : (s.card : ℝ) = ∑ e : Fin E, if e ∈ s then 1 else 0 := by simp
  simp_rw [card (unionOf _)]
  rw [sum_comm]
  simp

/-- Rational calibration of survival, expert reuse, and the one-panel dense case. -/
theorem qfn_exact_calibrations :
    let yield := fun D => 1 + ∑ j ∈ range D, (9/10 : ℚ)^(j+1)
    let occupancy := 512*(1-(1-10/512 : ℚ)^8)
    yield 7 = 56953279/10000000 ∧ yield 8 = 612579511/100000000 ∧
    occupancy = 2692782861895299615/36028797018963968 ∧
    80/occupancy = 576460752303423488/538556572379059923 ∧
    (8 : ℚ)/passes 8 8 = 8 := by decide +kernel

/-- Additive elapsed time for one non-overlapping ledger. Expert prices and
widths may vary, and rows include all padding that actually executes. -/
def roundTime {E : Type*} [Fintype E] (fixed draft dense publishCost rollback other : ℚ)
    (M P : ℕ) (hits width : E → ℕ) (price : E → ℚ) : ℚ :=
  fixed + draft + dense*passes M P + (∑ e, price e * passes (hits e) (width e)) +
    publishCost + rollback + other

/-- The TPOT comparison applies to an additive physical ledger, a measured
critical path, and finite totals. Yield counts the tokens of the population
whose elapsed time is being priced. -/
theorem round_tpot_win_iff [Fintype Ω] {E : Type*} [Fintype E] (P : RoundLaw Ω)
    (fixed draft dense publishCost rollback other : Ω → ℚ) (rows width : Ω → ℕ)
    (hits expertWidth : Ω → E → ℕ) (price : Ω → E → ℚ)
    (Y : Ω → ℝ) (m1 : ℝ) (positive : 0 < P.mean Y) :
    let ledger := fun w => (roundTime (fixed w) (draft w) (dense w) (publishCost w) (rollback w)
      (other w) (rows w) (width w) (hits w) (expertWidth w) (price w) : ℝ)
    (P.mean ledger / P.mean Y < m1 ↔ P.mean ledger < m1 * P.mean Y) ∧
    (∀ T, P.mean T / P.mean Y < m1 ↔ P.mean T < m1 * P.mean Y) ∧
    ∀ t y : ℝ, 0 < y → (t/y < m1 ↔ t < m1*y) :=
  ⟨div_lt_iff₀ positive, fun _ => div_lt_iff₀ positive, fun _ _ hy => div_lt_iff₀ hy⟩

/-- The exact marginal comparison and the extra survival term for a nested
extension whose earlier level probabilities are preserved. -/
theorem depth_marginal_tpot_iff (t h μ g : ℝ) (oldPos : 0 < μ) (newPos : 0 < μ+g)
    (s a : ℕ → ℝ) (D : ℕ) (next : s (D+1) = s D * a (D+1)) :
    ((t+h)/(μ+g) < t/μ ↔ h*μ < t*g) ∧
    (1 + ∑ j ∈ range (D+1), s (j+1)) - (1 + ∑ j ∈ range D, s (j+1)) = s D*a (D+1) := by
  refine ⟨?_, by rw [sum_range_succ, next]; ring⟩
  rw [div_lt_div_iff₀ newPos oldPos]
  constructor <;> intro hlt <;> linarith


/-! ## Client delivery gaps -/

/-- A continuous-service burst delivers its first token and all extra tokens at completion. -/
structure BurstTiming where
  /-- Elapsed time since the preceding burst boundary. -/
  duration : ℝ
  /-- Each continuously served round takes positive time. -/
  positive : 0 < duration
  /-- Tokens delivered simultaneously with the first token. -/
  extra : ℕ

/-- Actual delivery timestamps, relative to the previous burst boundary. -/
noncomputable def timestamps (start : ℝ) : List BurstTiming → List ℝ
  | [] => []
  | b :: bs => List.replicate (b.extra+1) (start+b.duration) ++ timestamps (start+b.duration) bs

/-- Consecutive client gaps, including the gap from the previous boundary. -/
noncomputable def gapsFrom (start : ℝ) : List ℝ → List ℝ
  | [] => []
  | t :: ts => (t-start) :: gapsFrom t ts

private theorem equal_time_gaps (t : ℝ) (n : ℕ) (rest : List ℝ) :
    gapsFrom t (List.replicate n t ++ rest) = List.replicate n 0 ++ gapsFrom t rest := by
  induction n with
  | zero => simp
  | succ n ih => simp [List.replicate_succ, gapsFrom, ih]

private theorem gaps_perm (start : ℝ) (bs : List BurstTiming) :
    (gapsFrom start (timestamps start bs)).Perm
      (bs.map BurstTiming.duration ++ List.replicate (bs.map BurstTiming.extra).sum 0) := by
  induction bs generalizing start with
  | nil => simp [timestamps, gapsFrom]
  | cons b bs ih =>
    simp only [timestamps, List.replicate_succ, List.cons_append, gapsFrom, add_sub_cancel_left,
      equal_time_gaps, List.map_cons, List.sum_cons, List.replicate_add]
    apply List.Perm.cons
    exact ((ih _).append_left _).trans (List.perm_append_comm_assoc ..)

/-- The gap multiset consists of one duration per burst and one zero per extra
token. For a nonempty trace its greatest gap is its greatest round duration. -/
theorem burst_gap_multiset (start : ℝ) (bs : List BurstTiming) :
    let gaps := gapsFrom start (timestamps start bs)
    let times := bs.map BurstTiming.duration
    let extra := (bs.map BurstTiming.extra).sum
    gaps.Perm (times ++ List.replicate extra 0) ∧
    gaps.length = (bs.map (fun b => b.extra+1)).sum ∧
    gaps.sum / gaps.length = times.sum / ((bs.map (fun b => b.extra+1)).sum : ℕ) ∧
    (bs ≠ [] → ∀ t, IsGreatest {x | x ∈ gaps} t ↔ IsGreatest {x | x ∈ times} t) := by
  intro gaps times extra
  have perm := gaps_perm start bs
  have count : (bs.map (fun b => b.extra+1)).sum = bs.length + extra := by
    change (bs.map (fun b => b.extra+1)).sum = bs.length + (bs.map BurstTiming.extra).sum
    clear perm gaps times extra
    induction bs with
    | nil => simp
    | cons b bs ih => simp only [List.map_cons, List.sum_cons, List.length_cons]; omega
  have len : gaps.length = (bs.map (fun b => b.extra+1)).sum := by
    simpa [count, extra] using perm.length_eq
  have sum : gaps.sum = times.sum := by simpa [times] using perm.sum_eq
  refine ⟨perm, len, by rw [sum, len], ?_⟩
  intro nonempty t
  obtain ⟨b, hb⟩ := List.exists_mem_of_ne_nil bs nonempty
  have member (x : ℝ) : x ∈ gaps ↔ x ∈ times ∨ x ∈ List.replicate extra 0 := by
    rw [perm.mem_iff, List.mem_append]
  have hb' : b.duration ∈ times := List.mem_map.mpr ⟨b, hb, rfl⟩
  constructor
  · rintro ⟨ht, upper⟩
    have pos := b.positive.trans_le (upper ((member _).mpr (Or.inl hb')))
    exact ⟨((member _).mp ht).resolve_right (fun hz => pos.ne' (List.eq_of_mem_replicate hz)),
      fun x hx => upper ((member x).mpr (Or.inl hx))⟩
  · rintro ⟨ht, upper⟩
    refine ⟨(member _).mpr (Or.inl ht), fun x hx => ?_⟩
    rcases (member x).mp hx with h | h
    · exact upper h
    · rw [List.eq_of_mem_replicate h]
      exact b.positive.le.trans (upper hb')

/-- Round and token CDFs use the same round masses. Each gap within a burst
contributes separately to the numerator of the token-weighted CDF. -/
noncomputable def timeCDF [Fintype Ω] (P : RoundLaw Ω) (b : Ω → BurstTiming) (x : ℝ) :=
  P.mean fun w => if (b w).duration ≤ x then 1 else 0

/-- The token-gap CDF counts delivery gaps at or below the threshold. -/
noncomputable def gapCDF [Fintype Ω] (P : RoundLaw Ω) (b : Ω → BurstTiming) (x : ℝ) :=
  (P.mean fun w => (((b w).duration :: List.replicate (b w).extra (0 : ℝ)).countP
    (fun t => decide (t ≤ x)) : ℝ)) / P.mean (fun w => (b w).extra + 1)

/-- Lower quantiles are the first thresholds attaining the specified mass. -/
def IsLowerQuantile (cdf : ℝ → ℝ) (level x : ℝ) := IsLeast {t | level ≤ cdf t} x

/-- Gap values carried by positive-mass outcomes. -/
def gapSupport [Fintype Ω] (P : RoundLaw Ω) (b : Ω → BurstTiming) : Set ℝ :=
  {x | ∃ w, 0 < P.mass w ∧ x ∈ (b w).duration :: List.replicate (b w).extra 0}

/-- The finite token-weighted CDF determines the exact lower p99, including
the equality case at mean yield 100. Variable round times shift the round quantile level. -/
theorem burst_gap_cdf_p99 [Fintype Ω] (P : RoundLaw Ω) (b : Ω → BurstTiming) :
    let μ := P.mean fun w => (b w).extra + 1
    (∀ x ≥ 0, gapCDF P b x = 1 - (P.mean fun w => if x < (b w).duration then 1 else 0)/μ) ∧
    (μ < 100 → ∀ q, IsLowerQuantile (gapCDF P b) (99/100) q ↔
      IsLowerQuantile (timeCDF P b) (1-μ/100) q) ∧
    (∀ t, 0 < t → (∀ w, (b w).duration = t) →
      IsLowerQuantile (gapCDF P b) (99/100) (if μ < 100 then t else 0)) ∧
    (∀ t, IsGreatest (gapSupport P b) t ↔
      IsGreatest {x | ∃ w, 0 < P.mass w ∧ (b w).duration = x} t) := by
  intro μ
  have meanOne : P.mean (fun _ => 1) = 1 := by simp [RoundLaw.mean, P.total]
  have hμ : 1 ≤ μ := by
    rw [← meanOne]
    exact sum_le_sum fun w _ => mul_le_mul_of_nonneg_left (by simp : (1 : ℝ) ≤ (b w).extra + 1) (P.nonneg w)
  have pos : 0 < μ := by linarith
  let tail := fun x => P.mean fun w => if x < (b w).duration then 1 else 0
  have cdf (x : ℝ) (hx : 0 ≤ x) : gapCDF P b x = 1 - tail x / μ := by
    change _ / μ = _
    rw [div_eq_iff pos.ne']
    field_simp
    dsimp [RoundLaw.mean, μ, tail]
    rw [← sum_sub_distrib]
    apply sum_congr rfl
    intro w _
    by_cases ht : (b w).duration ≤ x <;>
      simp [List.countP_replicate, hx, ht, not_lt.mpr, mul_add]
    grind
  have neg (x : ℝ) (hx : x < 0) : gapCDF P b x = 0 ∧ timeCDF P b x = 0 := by
    have small (w) := (hx.trans (b w).positive).not_ge
    simp [gapCDF, timeCDF, RoundLaw.mean, List.countP_replicate,
      hx.not_ge, small]
  have complement (x : ℝ) : timeCDF P b x + tail x = 1 := by
    rw [← P.total]
    unfold timeCDF tail RoundLaw.mean
    rw [← sum_add_distrib]
    apply sum_congr rfl
    intro w _
    by_cases h : (b w).duration ≤ x <;> simp_all
  have level (x : ℝ) (hx : 0 ≤ x) :
      99/100 ≤ gapCDF P b x ↔ 1-μ/100 ≤ timeCDF P b x := by
    rw [cdf x hx]
    have eq := complement x
    constructor
    · intro h
      have bound : tail x / μ ≤ 1/100 := by linarith
      have := (div_le_iff₀ pos).mp bound
      linarith
    · intro h
      have bound := (div_le_iff₀ pos).mpr (show tail x ≤ (1/100)*μ by linarith)
      linarith
  refine ⟨cdf, ?_, ?_, ?_⟩
  · intro hm q
    have eq : {x | 99/100 ≤ gapCDF P b x} = {x | 1-μ/100 ≤ timeCDF P b x} := by
      ext x
      by_cases hx : 0 ≤ x
      · exact level x hx
      · obtain ⟨g,r⟩ := neg x (lt_of_not_ge hx)
        simp only [Set.mem_ofPred_eq, g, r]
        constructor <;> intro h <;> linarith
    simp [IsLowerQuantile, eq]
  · intro t ht constant
    have time (x : ℝ) : timeCDF P b x = if t ≤ x then 1 else 0 := by
      by_cases h : t ≤ x <;> simp [timeCDF, constant, h, RoundLaw.mean, P.total]
    have threshold (x : ℝ) :
        99/100 ≤ gapCDF P b x ↔ (if μ < 100 then t else 0) ≤ x := by
      by_cases hx : 0 ≤ x
      · rw [level _ hx, time]
        split_ifs <;> constructor <;> intro h <;> linarith
      · rw [(neg _ (lt_of_not_ge hx)).1]
        split_ifs <;> constructor <;> intro h <;> linarith
    exact ⟨(threshold _).mpr le_rfl, fun x hx => (threshold x).mp hx⟩
  · intro t
    have included (w) (hw : 0 < P.mass w) : (b w).duration ∈ gapSupport P b :=
      ⟨w, hw, List.mem_cons_self⟩
    constructor
    · rintro ⟨⟨w, hw, ht⟩, upper⟩
      have pos := (b w).positive.trans_le (upper (included w hw))
      have eq := (List.mem_cons.mp ht).resolve_right fun h => pos.ne' (List.eq_of_mem_replicate h)
      exact ⟨⟨w, hw, eq.symm⟩, fun _ ⟨v, hv, eq⟩ => eq ▸ upper (included v hv)⟩
    · rintro ⟨⟨w, hw, rfl⟩, upper⟩
      refine ⟨included w hw, fun x ⟨v, hv, hx⟩ => ?_⟩
      rcases List.mem_cons.mp hx with rfl | hz
      · exact upper ⟨v, hv, rfl⟩
      · rw [List.eq_of_mem_replicate hz]
        exact (b w).positive.le

/-- For deterministic times the strict joint improvement interval is open at
both ends. The p99 also rises precisely while the new mean yield is below 100. -/
theorem deeper_faster_mean_slower_stream (t h μ g : ℝ) (ht : 0 < t) (hμ : 0 < μ) (hg : 0 ≤ g) :
    let p99 := fun t μ : ℝ => if μ < 100 then t else 0
    (((t+h)/(μ+g) < t/μ ∧ t < t+h) ↔ 0 < h ∧ h < t*g/μ) ∧
    ((0 < h ∧ h < t*g/μ) → (p99 t μ < p99 (t+h) (μ+g) ↔ μ+g < 100)) ∧
    (let y := fun D => 1 + ∑ j ∈ range D, (9/10 : ℚ)^(j+1)
     (10.5 : ℚ)/y 8 < 10/y 7 ∧ y 7 < 100 ∧ y 8 < 100 ∧ (10 : ℚ) < 10.5) := by
  refine ⟨?_, ?_, by decide +kernel⟩
  · rw [div_lt_div_iff₀ (by positivity) hμ, lt_div_iff₀ hμ]
    constructor <;> rintro ⟨a,b⟩ <;> constructor <;> linarith
  · rintro ⟨pos, _⟩
    dsimp only
    split_ifs <;> constructor <;> intro h <;> linarith


/-! ## Counterexamples at the implementation interfaces -/

/-- With equal key scores, attention is the mean of the visible values. -/
def equalScoreAttention (v : List ℚ) := v.sum / v.length

/-- Flattening gives the second owner a longer visible ring and the first
owner's previous convolution tap. Both scalar outputs differ from serial. -/
theorem flattened_requests_leak_history :
    let visible := fun prefixLen row : ℕ => prefixLen + row + 1
    let ringWrite := fun cursor row : ℕ => (cursor+row)%4
    let shift := fun taps : ℚ × ℚ × ℚ => fun x : ℚ => (taps.2.1, taps.2.2, x)
    let preSiLU := fun taps : ℚ × ℚ × ℚ => taps.2.2
    visible 0 1 = 2 ∧ visible 0 0 = 1 ∧ ringWrite 0 1 = 1 ∧ ringWrite 0 0 = 0 ∧
    equalScoreAttention ([1,0].take (visible 0 1)) = 1/2 ∧
    equalScoreAttention ([0].take (visible 0 0)) = 0 ∧
    preSiLU (shift (0,0,0) 1) = 1 ∧ preSiLU (0,0,0) = 0 := by decide +kernel

/-- At the first overflow there is one unselected pool. Equal scores prefer the lower ID. -/
def topPools (score : ℕ → ℚ) (selected : Finset ℕ) : Prop :=
  selected ⊆ range 513 ∧ selected.card = 512 ∧
    ∀ i ∈ selected, ∀ j ∈ range 513, j ∉ selected →
      score j < score i ∨ (score j = score i ∧ i < j)

/-- Readout gives all four members of the last pool unit value. -/
def poolReadout (selected : Finset ℕ) : ℚ :=
  (∑ i ∈ selected, if i = 512 then 4 else 0) / (4 * selected.card)

/-- Observable and private results of closing a partial quartet on rejection. -/
structure PoolBoundary where
  /-- Committed correction IDs. -/
  emitted : List ℕ
  /-- Next logical KV position. -/
  cursor : ℕ
  /-- Raw keys retained for the next incomplete quartet. -/
  tail : List ℚ
  /-- Index score of the newly complete pool. -/
  score : ℚ

/-- The faulty restore keeps the private completion. Exact restore rebuilds
the complete pool with the correction's raw key. -/
def rejectFourth (cursor : ℕ) (tail : List ℚ) (proposalKey correctionKey : ℚ)
    (correction : ℕ) (keepPrivate : Bool) : PoolBoundary :=
  let complete := fun key => (tail ++ [key]).sum / 4
  ⟨[correction], cursor+1, [], if keepPrivate then complete proposalKey else complete correctionKey⟩

/-- Rebuilding or retaining the speculative quartet gives the same correction
and cursor, then different top-512 selections, attention coordinates, and greedy IDs. -/
theorem quartet_reject_same_now_different_next :
    let repaired := rejectFourth 2051 [0,0,0] 1 0 0 false
    let faulty := rejectFourth 2051 [0,0,0] 1 0 0 true
    let scores := fun (state : PoolBoundary) (i : ℕ) => if i = 512 then state.score else 0
    let next := fun h : ℚ => if 1/1024 < h then 1 else (0 : ℕ)
    2051 / 4 = 512 ∧ 2051 % 4 = 3 ∧
    repaired.emitted = [0] ∧ repaired.emitted = faulty.emitted ∧
    repaired.cursor = faulty.cursor ∧ repaired.tail = faulty.tail ∧
    topPools (scores repaired) (range 512) ∧ topPools (scores faulty) (insert 512 (range 511)) ∧
    poolReadout (range 512) = 0 ∧ poolReadout (insert 512 (range 511)) = 1/512 ∧
    next (poolReadout (range 512)) = 0 ∧ next (poolReadout (insert 512 (range 511))) = 1 := by
  dsimp only
  have freshTop : topPools (fun i : ℕ => if i = 512 then (0+0+0+0 : ℚ)/4 else 0) (range 512) := by
    refine ⟨range_mono (by decide), by simp, ?_⟩
    intro i hi j _ hj
    simp only [mem_range] at hi hj
    exact Or.inr ⟨by norm_num, by omega⟩
  have wrongTop : topPools (fun i : ℕ => if i = 512 then (0+0+0+1 : ℚ)/4 else 0)
      (insert 512 (range 511)) := by
    refine ⟨?_, by simp, ?_⟩
    · intro i hi
      simp only [mem_insert, mem_range] at hi ⊢
      omega
    · intro i hi j hj absent
      simp only [mem_insert, mem_range] at hi hj absent
      rcases hi with rfl | hi
      · left
        norm_num [show j ≠ 512 by omega]
      · right
        exact ⟨by simp [show i ≠ 512 by omega, show j ≠ 512 by omega], by omega⟩
  have readA : poolReadout (range 512) = 0 := by norm_num [poolReadout]
  have readB : poolReadout (insert 512 (range 511)) = 1/512 := by norm_num [poolReadout]
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, by simpa [rejectFourth] using freshTop,
    by simpa [rejectFourth] using wrongTop, readA, readB,
    by norm_num [readA], by norm_num [readB]⟩

/-- Finite binary32 value with the sign bit retained at zero. -/
structure Signed32 where
  /-- Exact rational value represented by the finite word. -/
  value : ℚ
  /-- Sign bit when the rational value is zero. -/
  minusZero : Bool := false
  deriving DecidableEq

/-- Sign bit of a finite value. -/
def Signed32.sign (x : Signed32) := decide (x.value < 0) || (decide (x.value = 0) && x.minusZero)

/-- Round once to binary32. A tiny negative exact value underflows with its sign.
The extra input gives the sign when the exact operation itself produced zero. -/
def signedRound (value : ℚ) (negativeExactZero : Bool) : Signed32 :=
  let r := MoEPrefetchAndExactSuperaccumulators.roundBinary32 value
  ⟨r, decide (r = 0) && (decide (value < 0) || (decide (value = 0) && negativeExactZero))⟩

/-- For RN-even, exact cancellation yields positive zero. Summing two negative
zeros yields negative zero. All operations here have finite operands. -/
def signedFma (x y acc : Signed32) : Signed32 :=
  signedRound (x.value*y.value + acc.value)
    (decide (x.value*y.value = 0) && decide (acc.value = 0) &&
      (x.sign ^^ y.sign) && acc.sign)

/-- Encode a signed zero at the attention-value boundary. -/
def zeroEncoding (x : Signed32) : Option (BitVec 32) :=
  if x.value = 0 then some (if x.minusZero then 0x80000000 else 0) else none

/-- One finite attention partial before rescaling to the common maximum. -/
structure PartialFold where
  /-- Maximum score of the nonempty part. -/
  maximum : ℚ
  /-- Local softmax denominator. -/
  denominator : ℚ
  /-- One coordinate of the local weighted numerator. -/
  weighted : Signed32

/-- Fold nonempty metadata. The supplied exponential table is queried at the
difference between the local maximum and the common maximum. -/
def foldPart (expScale : ℚ → ℚ) (maximum : ℚ) (acc : ℚ × Signed32)
    (part : Option PartialFold) : ℚ × Signed32 :=
  match part with
  | none => acc
  | some p =>
    let scale := expScale (p.maximum-maximum)
    (MoEPrefetchAndExactSuperaccumulators.roundBinary32 (scale*p.denominator + acc.1),
      signedFma ⟨scale,false⟩ p.weighted acc.2)

/-- Finite normal binary32 scale decoded from its positive word. -/
def normalScale (word : ℕ) : ℚ :=
  ((2^23 + word % 2^23 : ℕ) : ℚ) * 2^((word / 2^23 % 256 : ℕ) - 127 - 23 : ℤ)

/-- At the fold-input interface the final negative FMA underflows. Skipping
empty parts preserves its sign, while either one or two positive-zero padding
FMAs change the sign. Positive division and gating preserve the resulting words. -/
theorem qsa_fold_signed_zero_witness :
    let scale := normalScale 0x28642328
    let expScale := fun u : ℚ => if u = 0 then 1 else scale
    let zero : Signed32 := ⟨0,false⟩
    let active : List (Option PartialFold) :=
      List.replicate 7 (some ⟨0,1,zero⟩) ++ [some ⟨-32,1,⟨-(2:ℚ)^(-126:ℤ),false⟩⟩]
    let grouped := (active ++ List.replicate 25 none).foldl (foldPart expScale 0) (0,zero)
    let retained := active.foldl (foldPart expScale 0) (0,zero)
    let pad := signedFma zero zero
    let finish := fun (x : Signed32) (denom : ℚ) =>
      let divided := signedRound (x.value/denom) x.sign
      zeroEncoding (signedRound (divided.value*(1/2)) divided.sign)
    0 < scale ∧ scale < (2:ℚ)^(-24:ℤ) ∧
    -(2:ℚ)^(-150:ℤ) < scale * (-(2:ℚ)^(-126:ℤ)) ∧ scale * (-(2:ℚ)^(-126:ℤ)) < 0 ∧
    active.length = 8 ∧ (active ++ List.replicate 25 none).length = 33 ∧
    grouped.1 = 7 ∧ retained.1 = 7 ∧ zeroEncoding grouped.2 = some 0x80000000 ∧
    zeroEncoding (pad retained.2) = some 0 ∧ finish grouped.2 grouped.1 = some 0x80000000 ∧
    finish (pad retained.2) retained.1 = some 0 ∧
    finish (pad (pad retained.2)) retained.1 = some 0 := by decide +kernel

/-- Observable outcomes of the denominator guard. -/
inductive FoldResult where
  | trap
  | value (bits : BitVec 32)
  deriving DecidableEq

/-- Both retained storage widths trap before division on empty metadata. The
grouped path skips the empty parts and returns the zero word. -/
theorem qsa_fold_zero_denominator_witness :
    let empty := fun n => (List.replicate n (none : Option PartialFold)).foldl
      (foldPart (fun _ => 1) 0) (0,⟨0,false⟩)
    let grouped := fun (d : ℚ) (divide : Unit → BitVec 32) =>
      FoldResult.value (if 0 < d then divide () else 0)
    let retained := fun (d : ℚ) (divide : Unit → BitVec 32) =>
      if 0 < d then FoldResult.value (divide ()) else .trap
    ∀ divide, grouped (empty 33).1 divide = .value 0 ∧
      retained (empty 33).1 divide = .trap ∧ retained (empty 8).1 divide = .trap ∧
      grouped (empty 33).1 divide ≠ retained (empty 8).1 divide := by
  intro empty grouped retained divide
  exact ⟨rfl, rfl, rfl, fun eq => FoldResult.noConfusion eq⟩

/-- Each preceding lane or discarded proposal consumes one entry of the shared tape. -/
theorem shared_host_rng_schedule_witness :
    let tape : List ℚ := [1/4,3/4]
    let pickA := fun (earlier : List Incarnation) =>
      if tape[earlier.length]?.getD 0 < 1/2 then 0 else (1 : ℕ)
    pickA [] = 0 ∧ pickA [(1,0)] = 1 ∧ pickA [(0,0)] = 1 := by decide +kernel

/-- First-lane IDs, total count, and even per-lane counts conceal a different
second-lane projection. -/
theorem request_zero_observation_noninjective :
    let obs := fun batch : List (List ℕ) => (batch.head?, (batch.map List.length).sum)
    let a : List (List ℕ) := [[7],[8]]
    let b : List (List ℕ) := [[7],[9]]
    obs a = obs b ∧ a.map List.length = b.map List.length ∧ a[1]? ≠ b[1]? ∧ a ≠ b := by decide

end MLResearch.TransactionalHeterogeneousMTP
