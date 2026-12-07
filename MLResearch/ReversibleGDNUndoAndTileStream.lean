/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GDNUndoLogAndSelfSpeculation
import MLResearch.LosslessWeightEntropyAndAllocation
import MLResearch.MoEPrefetchAndExactSuperaccumulators
import Mathlib.Data.Nat.Log
import Mathlib.Data.BitVec
import Mathlib.Data.FinEnum

/-!
# Reversible GDN undo and native tile streaming

A residual permutation recovers the predecessor from any reproducible predictor.
The tile codec operates on raw bits, with a literal escape and a separately
framed bitmap. The cost models count stored bytes and reconstructed bytes at
their respective rates. The finite arithmetic witnesses use nearest-even binary32.
-/

namespace MLResearch.ReversibleGDNUndoAndTileStream

open Finset
open LosslessWeightEntropyAndAllocation (logBase entropy_le_kraft_length)
open MoEPrefetchAndExactSuperaccumulators (roundBinary32 nearestEven)

/-- All raw bit patterns of a fixed width. -/
abbrev Word := BitVec

/-- A fixed number of lanes in increasing index order. -/
abbrev Tile (T w : ℕ) := Fin T → Word w

/-- Predecessors consistent with the complete observation, including any endogenous log. -/
abbrev Fibre {A X Y : Type*} (F : A → X → Y) (a : A) (y : Y) := {x // F a x = y}

/-- A reversible word transform for each possible predictor. -/
abbrev ResidualFamily (X : Type*) := X → (X ≃ X)

/-- Both directions of finite fibre indexing, including the empty fibre. -/
theorem fibre_index_roundtrip {A X Y : Type*} [Fintype X] [DecidableEq Y]
    (F : A → X → Y) (a : A) (y : Y) :
    ∃ e : Fibre F a y ≃ Fin (Fintype.card (Fibre F a y)),
      (∀ x, e.symm (e x) = x) ∧ ∀ i, e (e.symm i) = i :=
  ⟨Fintype.equivFin _, Equiv.symm_apply_apply _, Equiv.apply_symm_apply _⟩

/-- The encoded pair ranges over exactly the observations and residuals that agree
when decoded. Both encoder and decoder use the predictor of the observed successor. -/
theorem residual_recovery_equiv {A X Y : Type*} (F : A → X → Y) (P : A → Y → X)
    (E : ResidualFamily X) (a : A) :
    (∀ x, (E (P a (F a x))).symm (E (P a (F a x)) x) = x) ∧
    ∃ e : X ≃ {z : Y × X // F a ((E (P a z.1)).symm z.2) = z.1},
      (∀ x, (e x).val = (F a x, E (P a (F a x)) x)) ∧
      ∀ z, e.symm z = (E (P a z.val.1)).symm z.val.2 := by
  refine ⟨fun _ => Equiv.symm_apply_apply .., ⟨⟨fun x => ⟨(F a x, E (P a (F a x)) x), by simp⟩,
    fun z => (E (P a z.val.1)).symm z.val.2, fun _ => Equiv.symm_apply_apply .., ?_⟩,
    fun _ => rfl, fun _ => rfl⟩⟩
  rintro ⟨⟨y, r⟩, h⟩
  apply Subtype.ext
  change (F a ((E (P a y)).symm r), E (P a (F a ((E (P a y)).symm r))) ((E (P a y)).symm r)) = _
  simp [h]

/-- XOR undo and the exact test for a zero residual at any word width. -/
theorem xor_residual_roundtrip {w : ℕ} (x p : Word w) :
    p ^^^ (x ^^^ p) = x ∧ (x ^^^ p = 0 ↔ x = p) := by
  constructor
  · rw [BitVec.xor_comm x p, ← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
  · exact BitVec.xor_eq_zero_iff

/-- Sign-dependent permutation of the binary32 encodings. -/
def orderedKey (x : Word 32) := if x.msb then ~~~x else x ^^^ 0x80000000

/-- Recover the original encoding from an ordered key. -/
def inverseKey (u : Word 32) := if u.msb then u ^^^ 0x80000000 else ~~~u

/-- The key permutations invert in both directions and modular subtraction recovers
every predecessor. A zero ordered delta marks precisely the XOR zero lanes. -/
theorem ordered_delta_roundtrip (x p : Word 32) :
    inverseKey (orderedKey x) = x ∧ orderedKey (inverseKey x) = x ∧
    inverseKey (orderedKey p + (orderedKey x - orderedKey p)) = x ∧
    (orderedKey x - orderedKey p = 0 ↔ x ^^^ p = 0) := by
  have sign : (0x80000000#32).msb = true := rfl
  have left (v : Word 32) : inverseKey (orderedKey v) = v := by
    cases h : v.msb <;> simp [orderedKey, inverseKey, h, sign, BitVec.xor_assoc]
  have right (v : Word 32) : orderedKey (inverseKey v) = v := by
    cases h : v.msb <;> simp [orderedKey, inverseKey, h, sign, BitVec.xor_assoc]
  refine ⟨left x, right x, ?_, ?_⟩
  · rw [add_comm, sub_add_cancel, left]
  · rw [sub_eq_zero, (xor_residual_roundtrip x p).2]
    exact (Function.LeftInverse.injective left).eq_iff

/-- XOR residual permutation used by the tile codec. -/
def xorFamily {w : ℕ} : ResidualFamily (Word w) := fun p =>
  ⟨fun x => x ^^^ p, fun r => p ^^^ r, fun x => (xor_residual_roundtrip x p).1,
    fun r => by
      change (p ^^^ r) ^^^ p = r
      rw [BitVec.xor_comm p r, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]⟩

/-- Modular ordered-key residual permutation used by the tile codec. -/
def orderedFamily : ResidualFamily (Word 32) := fun p =>
  ⟨fun x => orderedKey x - orderedKey p, fun r => inverseKey (orderedKey p + r),
    fun x => (ordered_delta_roundtrip x p).2.2.1, fun r => by
      change orderedKey (inverseKey (orderedKey p + r)) - orderedKey p = r
      rw [(ordered_delta_roundtrip (orderedKey p + r) p).2.1, add_sub_cancel_left]⟩

/-! ## Framed, bit-packed tiles -/

/-- Serialize least significant bit first. -/
def wordBits {w : ℕ} (x : Word w) : List Bool := List.ofFn fun i : Fin w => x[i.val]

/-- Split off exactly one word, failing if the input ends inside it. -/
def readWord (w : ℕ) (s : List Bool) : Option (Word w × List Bool) :=
  if w ≤ s.length then some ((BitVec.ofBoolListLE (s.take w)).setWidth w, s.drop w) else none

private theorem read_word_bits {w : ℕ} (x : Word w) (s : List Bool) :
    readWord w (wordBits x ++ s) = some (x, s) := by
  have len : (wordBits x).length = w := List.length_ofFn
  have take := List.take_left (l₁ := wordBits x) (l₂ := s)
  have drop := List.drop_left (l₁ := wordBits x) (l₂ := s)
  rw [len] at take drop
  simp only [readWord, List.length_append, len, Nat.le_add_right, ↓reduceIte, drop,
    Option.some.injEq, Prod.mk.injEq, and_true]
  refine (congrArg (fun bits : List Bool => (BitVec.ofBoolListLE bits).setWidth w) take).trans ?_
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_setWidth, BitVec.getLsbD_ofBoolListLE, hi, decide_true, Bool.true_and]
  simp [wordBits, List.getD_eq_getElem?_getD, hi]

/-- Consume one word at each set bit, leaving the remaining stream available.
Sparse set bits must carry nonzero values. -/
def readLanes (w : ℕ) (sparse : Bool) : List Bool → List Bool → Option (List (Word w) × List Bool)
  | [], s => some ([], s)
  | b :: bs, s => do
    let (x, rest) ← if b then readWord w s else some (0, s)
    if sparse && b && x == 0 then none else
      let (xs, tailBits) ← readLanes w sparse bs rest
      return (x :: xs, tailBits)

/-- The bitmap and its tightly packed set-bit payload use the same lane order. -/
def bitmap {w : ℕ} (r : List (Word w)) := r.map fun x => decide (x ≠ 0)

/-- Set-bit payload in increasing lane order. -/
def nonzeros {w : ℕ} (r : List (Word w)) := r.filter fun x => x ≠ 0

private theorem read_sparse {w : ℕ} (r : List (Word w)) (s : List Bool) :
    readLanes w true (bitmap r) ((nonzeros r).flatMap wordBits ++ s) = some (r, s) := by
  induction r with
  | nil => rfl
  | cons x xs ih =>
    change readLanes w true (decide (x ≠ 0) :: bitmap xs) _ = _
    by_cases h : x = 0
    · subst x
      have hn : nonzeros (0 :: xs) = nonzeros xs := by simp [nonzeros]
      rw [hn]
      simp [readLanes, ih]
    · have hn : nonzeros (x :: xs) = x :: nonzeros xs := List.filter_cons_of_pos (by simpa using h)
      rw [hn]
      have hx : x ≠ 0#w := h
      simp [readLanes, hx, List.append_assoc, read_word_bits, ih]

private theorem read_literals {w : ℕ} (xs : List (Word w)) (s : List Bool) :
    readLanes w false (List.replicate xs.length true) (xs.flatMap wordBits ++ s) = some (xs, s) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp [List.replicate_succ, readLanes, List.append_assoc, read_word_bits, ih]

/-- Charge one bitmap bit per lane and one whole word per nonzero residual.
Literal mode wins ties. -/
def useSparse (T w k : ℕ) : Prop := T + k * w < T * w

instance (T w k : ℕ) : Decidable (useSparse T w k) := inferInstanceAs (Decidable (_ < _))

/-- Encode the actual tile, choosing between the bitmap and the literal predecessor. -/
def encodeTile {T w : ℕ} (E : ResidualFamily (Word w)) (p x : Tile T w) : List Bool :=
  let r := List.ofFn fun i => E (p i) (x i)
  if useSparse T w (nonzeros r).length then true :: (bitmap r ++ (nonzeros r).flatMap wordBits)
  else false :: (List.ofFn x).flatMap wordBits

/-- Parse a single framed record relative to the predictor tile. -/
def parseTile {T w : ℕ} (E : ResidualFamily (Word w)) (p : Tile T w) :
    List Bool → Option (List (Word w) × List Bool)
  | [] => none
  | false :: s => readLanes w false (List.replicate T true) s
  | true :: s => do
    guard (T ≤ s.length)
    let (r, rest) ← readLanes w true (s.take T) (s.drop T)
    return (List.zipWith (fun q z => (E q).symm z) (List.ofFn p) r, rest)

/-- Standalone records must exhaust their bounded extent. -/
def parseBounded {T w : ℕ} (E : ResidualFamily (Word w)) (p : Tile T w) (s : List Bool) :
    Option (List (Word w)) := do
  let (xs, rest) ← parseTile E p s
  guard rest.isEmpty
  return xs

/-- One valid record consumes precisely its own bits for every following suffix. -/
theorem bitmap_literal_decode_exact {T w : ℕ} (E : ResidualFamily (Word w)) (p x : Tile T w)
    (s : List Bool) : parseTile E p (encodeTile E p x ++ s) = some (List.ofFn x, s) ∧
    parseBounded E p (encodeTile E p x) = some (List.ofFn x) ∧
    (s ≠ [] → parseBounded E p (encodeTile E p x ++ s) = none) := by
  have parse (tailBits : List Bool) : parseTile E p (encodeTile E p x ++ tailBits) =
      some (List.ofFn x, tailBits) := by
    let r := List.ofFn fun i => E (p i) (x i)
    have len : (bitmap r).length = T := by simp [bitmap, r]
    simp only [encodeTile]
    split_ifs
    · change parseTile E p (true :: ((bitmap r ++ (nonzeros r).flatMap wordBits) ++ tailBits)) = _
      rw [List.append_assoc]
      have zip : List.zipWith (fun q z => (E q).symm z) (List.ofFn p) r = List.ofFn x := by
        apply List.ext_getElem <;> simp [r]
      simp only [parseTile, List.length_append, len, Nat.le_add_right, List.take_left' len,
        List.drop_left' len, guard, ↓reduceIte, pure_bind, read_sparse]
      simp [zip]
    · simpa only [List.cons_append, parseTile, List.length_ofFn] using read_literals (List.ofFn x) tailBits
  have h := parse []
  rw [List.append_nil] at h
  exact ⟨parse s, by simp [parseBounded, h], fun hs => by simp [parseBounded, parse s, hs]⟩

private theorem payload_length {w : ℕ} (xs : List (Word w)) :
    (xs.flatMap wordBits).length = xs.length * w := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [ih, wordBits, Nat.succ_mul, Nat.add_comm]

/-- Exact encoded length, worst-case expansion, and the strict sparse crossover.
At width and tile size 32 one zero is a tie and two zeros select the bitmap. -/
theorem bitmap_literal_length {T w : ℕ} (E : ResidualFamily (Word w)) (p x : Tile T w) :
    let k := (nonzeros (List.ofFn fun i => E (p i) (x i))).length
    (encodeTile E p x).length = 1 + min (T * w) (T + k * w) ∧
    (encodeTile E p x).length ≤ 1 + T * w ∧ (useSparse T w k ↔ w * (T - k) > T) ∧
    useSparse 32 32 30 ∧ 32 + 31 * 32 = 32 * 32 ∧ ¬useSparse 32 32 31 ∧ ¬useSparse 32 32 32 := by
  intro k
  have hk : k ≤ T := List.length_ofFn (f := fun i => E (p i) (x i)) ▸ List.length_filter_le ..
  have len : (encodeTile E p x).length = 1 + min (T * w) (T + k * w) := by
    change List.length (if useSparse T w k then _ else _) = _
    split_ifs with h
    · simp only [List.length_cons, List.length_append, bitmap, List.length_map, List.length_ofFn,
        payload_length, min_eq_right (le_of_lt h), Nat.add_comm 1, k]
    · simp only [List.length_cons, payload_length, List.length_ofFn, min_eq_left (le_of_not_gt h), Nat.add_comm 1]
  refine ⟨len, len ▸ Nat.add_le_add_left (min_le_left ..) 1, ?_, by decide⟩
  unfold useSparse
  rw [Nat.mul_sub, Nat.mul_comm w T, Nat.mul_comm w k]
  have := Nat.mul_le_mul_right w hk
  omega

/-! ## Reverse execution and tile delivery -/

/-- Undo a chronological interval, starting from its last successor. -/
def reverseSuffix {S : Type*} (undo : ℕ → S → S) (j : ℕ) : ℕ → S → S
  | 0, s => s
  | n + 1, s => reverseSuffix undo j n (undo (j + n) s)

/-- Each inverse predicts from the current successor and its original operand.
The evicted row and the two surviving rows restore the convolution history. -/
theorem rollback_rejected_suffix_exact {A X R : Type*} (E : ResidualFamily X)
    (P : A → X → X) (operand : ℕ → A) (x : ℕ → X) (history : ℕ → R × R × R)
    (newRow : ℕ → R) (D j : ℕ) (hj : j ≤ D)
    (shift : ∀ t < D, history (t + 1) = ((history t).2.1, (history t).2.2, newRow t)) :
    let log := fun t => (E (P (operand t) (x (t + 1))) (x t), (history t).1)
    let undo := fun t (s : X × (R × R × R)) =>
      ((E (P (operand t) s.1)).symm (log t).1, (log t).2, s.2.1, s.2.2.1)
    reverseSuffix undo j (D - j) (x D, history D) = (x j, history j) := by
  intro log undo
  have recover (n : ℕ) (hn : j + n ≤ D) :
      reverseSuffix undo j n (x (j + n), history (j + n)) = (x j, history j) := by
    induction n with
    | zero => rfl
    | succ n ih =>
      rw [reverseSuffix, Nat.add_succ, shift (j + n) (by omega)]
      simpa [undo, log] using ih (by omega)
  simpa [Nat.add_sub_of_le hj] using recover (D - j) (by omega)

/-- Prepared operands include their exact representation and all specified padding. -/
structure PreparedFragment where
  /-- Starting position of each prepared plane. -/
  planeOffsets : List ℕ
  /-- Bit phase of the first packed operand. -/
  subBytePhase : ℕ
  /-- Exact prepared operand bits. -/
  payload : List Bool
  /-- Primary scale or codebook bits in consumer order. -/
  primaryMetadata : List Bool
  /-- Auxiliary metadata presented to the consumer. -/
  secondaryMetadata : List Bool
  /-- All padding bits covered by the fragment contract. -/
  padding : List Bool

/-- A restartable directory entry locates a bounded record in the packed stream. -/
structure DirectoryEntry (Desc Restart : Type*) where
  /-- Start bit of the indexed record. -/
  offset : ℕ
  /-- Number of bits allocated to this record. -/
  extent : ℕ
  /-- Physical layout and codec descriptor. -/
  descriptor : Desc
  /-- Decoder state at this independent entry point. -/
  restart : Restart

/-- Read one directory entry, check its extent, then parse and decode its fragment. -/
def loadEncoded {I Desc Restart Record : Type*} (archive : List Bool)
    (dir : I → DirectoryEntry Desc Restart) (parse : Desc → Restart → List Bool → Option Record)
    (decode : Desc → Restart → Record → PreparedFragment) (i : I) : Option PreparedFragment :=
  let e := dir i
  if e.offset + e.extent ≤ archive.length then
    (parse e.descriptor e.restart ((archive.drop e.offset).take e.extent)).map
      (decode e.descriptor e.restart)
  else none

/-- Bounded local parsing and a fragment left inverse give exact indexed loads
and exact lists of loads, including repeated and out-of-order requests. -/
theorem native_tile_seek_roundtrip {I Desc Restart Record : Type*} (archive : List Bool)
    (dir : I → DirectoryEntry Desc Restart) (prepared : I → PreparedFragment)
    (encode : Desc → Restart → PreparedFragment → Record)
    (parse : Desc → Restart → List Bool → Option Record)
    (decode : Desc → Restart → Record → PreparedFragment)
    (bounds : ∀ i, (dir i).offset + (dir i).extent ≤ archive.length)
    (localParse : ∀ i, let e := dir i
      parse e.descriptor e.restart ((archive.drop e.offset).take e.extent) =
        some (encode e.descriptor e.restart (prepared i)))
    (inverse : ∀ d s, Function.LeftInverse (decode d s) (encode d s)) :
    (∀ i, loadEncoded archive dir parse decode i = some (prepared i)) ∧
    ∀ order : List I, order.map (loadEncoded archive dir parse decode) =
      order.map (fun i => some (prepared i)) := by
  have point (i : I) : loadEncoded archive dir parse decode i = some (prepared i) := by
    simp [loadEncoded, bounds, localParse i, inverse _ _ (prepared i)]
  exact ⟨point, fun order => congrArg (fun load => order.map load) (funext point)⟩

/-- One observable arithmetic instruction after operand delivery. -/
structure ArithmeticEvent (Op W : Type*) where
  /-- Arithmetic operation performed. -/
  opcode : Op
  /-- Raw input words in operand order. -/
  inputs : List W
  /-- Raw words produced by the operation. -/
  results : List W

/-- External inputs and machine state determine the fragment requested at each step. -/
def runTrace {I S U Op W : Type*} (load : I → PreparedFragment) (select : S → U → I)
    (step : S → U → PreparedFragment → ArithmeticEvent Op W × S) :
    S → List U → List (ArithmeticEvent Op W) × S
  | s, [] => ([], s)
  | s, u :: us =>
    let (event, next) := step s u (load (select s u))
    let (events, finalState) := runTrace load select step next us
    (event :: events, finalState)

/-- Equal fragment loads preserve the ordered arithmetic trace and final machine state. -/
theorem arithmetic_trace_loader_congr {I S U Op W : Type*} (l₁ l₂ : I → PreparedFragment)
    (select : S → U → I) (step : S → U → PreparedFragment → ArithmeticEvent Op W × S)
    (h : ∀ i, l₁ i = l₂ i) (s : S) (inputs : List U) :
    runTrace l₁ select step s inputs = runTrace l₂ select step s inputs := by
  rw [funext h]

/-! ## Fixed width and conditional entropy -/

/-- A partial decoder can reject unused tags, including every tag of an empty fibre. -/
def LosslessTag (X : Type*) (b : ℕ) : Prop :=
  ∃ (enc : X → Fin (2 ^ b)) (dec : Fin (2 ^ b) → Option X), ∀ x, dec (enc x) = some x

/-- A fixed-width tag suffices exactly when the tag space covers the entire fibre. -/
theorem fixed_undo_width_iff (S : Type*) [Fintype S] (b : ℕ) :
    (LosslessTag S b ↔ Fintype.card S ≤ 2 ^ b) ∧
    (Fintype.card S ≤ 2 ^ b ↔ Nat.clog 2 (Fintype.card S) ≤ b) := by
  refine ⟨⟨?_, ?_⟩, (Nat.clog_le_iff_le_pow (by decide)).symm⟩
  · rintro ⟨enc, dec, h⟩
    have inj : Function.Injective enc := fun x y he =>
      Option.some.inj ((h x).symm.trans ((congrArg dec he).trans (h y)))
    simpa using Fintype.card_le_of_injective enc inj
  · intro fits
    let e := Fintype.equivFin S
    exact ⟨fun x => Fin.castLE fits (e x), fun t =>
      if h : t.val < Fintype.card S then some (e.symm ⟨t.val, h⟩) else none,
      fun x => by simp [(e x).isLt]⟩

/-- Count disjoint extensions of the codewords up to their maximum length. -/
private theorem prefix_kraft {I : Type*} [Fintype I] (code : I → List Bool)
    (free : ∀ i j, code i <+: code j → i = j) :
    ∑ i, (2 : ℝ) ^ (-((code i).length : ℝ)) ≤ 1 := by
  classical
  let N := univ.sup fun i => (code i).length
  have bound (i : I) : (code i).length ≤ N := le_sup (f := fun i => (code i).length) (mem_univ i)
  let extend (z : Σ i, List.Vector Bool (N - (code i).length)) : List.Vector Bool N :=
    ⟨code z.1 ++ z.2.val, by simp [z.2.property, Nat.add_sub_of_le (bound _)]⟩
  have inj : Function.Injective extend := by
    rintro ⟨i, a⟩ ⟨j, b⟩ he
    have h : code i ++ a.val = code j ++ b.val := congrArg Subtype.val he
    have hi : code i <+: code j ++ b.val := ⟨a.val, h⟩
    have hj : code j <+: code j ++ b.val := ⟨_, rfl⟩
    obtain rfl : i = j := (List.prefix_or_prefix_of_prefix hi hj).elim (free i j)
      (fun hp => (free j i hp).symm)
    obtain rfl : a = b := Subtype.ext (List.append_cancel_left h)
    rfl
  have count := Fintype.card_le_of_injective extend inj
  simp only [Fintype.card_sigma, card_vector, Fintype.card_bool] at count
  have realCount : ∑ i, (2 : ℝ) ^ (N - (code i).length) ≤ 2 ^ N := by exact_mod_cast count
  apply le_of_mul_le_mul_right (a := (2 : ℝ)^N) _ (by positivity)
  rw [one_mul, sum_mul]
  convert realCount using 1
  apply sum_congr rfl
  intro i _
  rw [← Real.rpow_natCast, ← Real.rpow_add (by norm_num), ← Real.rpow_natCast,
    Nat.cast_sub (bound i)]
  ring_nf

/-- Positive-support entropy in a context. Missing atoms have zero contribution. -/
noncomputable def entropy {X : Type*} [Fintype X] (p : X → ℝ) : ℝ :=
  ∑ x, p x * (-logBase 2 (p x))

private theorem supported_bound {X : Type*} [Fintype X] (p L : X → ℝ)
    (hp : ∀ x, 0 ≤ p x) (mass : ∑ x, p x = 1)
    (kraft : ∑ x ∈ univ.filter (fun x => 0 < p x), (2 : ℝ) ^ (-L x) ≤ 1) :
    entropy p ≤ ∑ x, p x * L x := by
  classical
  let s := univ.filter fun x => 0 < p x
  let e := (Fintype.equivFin s).symm
  have reindex (f : X → ℝ) : (∑ i, f (e i).val) = ∑ x ∈ s, f x :=
    (e.sum_comp (fun x : s => f x.val)).trans (sum_coe_sort s f)
  have full (g : X → ℝ) : (∑ i, p (e i).val * g (e i).val) = ∑ x, p x * g x := by
    rw [reindex (fun x => p x * g x), sum_subset (filter_subset ..)]
    intro x _ hx
    have hz : p x = 0 := le_antisymm (by simpa [s] using hx) (hp x)
    simp [hz]
  have pos (i) : 0 < p (e i).val := (mem_filter.mp (e i).property).2
  have mass' := full (fun _ => 1)
  simp only [mul_one, mass] at mass'
  have h := entropy_le_kraft_length (fun i => p (e i).val) (fun i => L (e i).val) pos mass'
    ((reindex (fun x => (2 : ℝ) ^ (-L x))).trans_le kraft)
  simpa only [entropy, full (fun x => -logBase 2 (p x)), full L] using h

/-- For contexts such as the operand and joint observation, sum the conditional
Kraft bounds with their masses. Prefix-free bitstrings supply such lengths. -/
theorem conditional_entropy_le_undo_length {C X : Type*} [Fintype C] [Fintype X]
    (q : C → ℝ) (p L : C → X → ℝ) (hq : ∀ c, 0 ≤ q c)
    (hp : ∀ c x, 0 ≤ p c x) (mass : ∀ c, 0 < q c → ∑ x, p c x = 1) :
    let bound := fun (lengths : C → X → ℝ) =>
      (∑ c, q c * entropy (p c)) ≤ ∑ c, q c * ∑ x, p c x * lengths c x
    ((∀ c, 0 < q c → ∑ x ∈ univ.filter (fun x => 0 < p c x), (2 : ℝ) ^ (-L c x) ≤ 1) →
      bound L) ∧
    ∀ code : C → X → List Bool,
      (∀ c, 0 < q c → ∀ i j, 0 < p c i → 0 < p c j → code c i <+: code c j → i = j) →
        bound (fun c x => ((code c x).length : ℝ)) := by
  classical
  intro bound
  have weighted (lengths : C → X → ℝ) (h : ∀ c, 0 < q c →
      ∑ x ∈ univ.filter (fun x => 0 < p c x), (2 : ℝ) ^ (-lengths c x) ≤ 1) : bound lengths := by
    apply sum_le_sum
    intro c _
    rcases (hq c).eq_or_lt with hz | pos
    · simp [← hz]
    · exact mul_le_mul_of_nonneg_left (supported_bound _ _ (hp c) (mass c pos) (h c pos)) pos.le
  refine ⟨weighted L, fun code free => weighted _ fun c hc => ?_⟩
  let s := univ.filter fun x => 0 < p c x
  have kraft := prefix_kraft (fun x : s => code c x.val) (fun i j h =>
    Subtype.ext (free c hc _ _ (mem_filter.mp i.property).2 (mem_filter.mp j.property).2 h))
  exact (sum_coe_sort s (fun x => (2 : ℝ) ^ (-((code c x).length : ℝ)))).symm.trans_le kraft

/-- Conditional on the observation, pushing the predecessor distribution through
the residual permutation only reindexes its entropy sum. -/
theorem conditional_residual_entropy_eq {C X : Type*} [Fintype C] [Fintype X]
    (q : C → ℝ) (p : C → X → ℝ) (P : C → X) (E : ResidualFamily X) :
    (∑ c, q c * entropy (fun r => p c ((E (P c)).symm r))) = ∑ c, q c * entropy (p c) := by
  apply sum_congr rfl
  intro c _
  exact congrArg (q c * ·) ((E (P c)).symm.sum_comp (fun x => p c x * (-logBase 2 (p c x))))

/-- The two residuals agree on every set bit of the lane bitmap, so the fixed-width
bitmap codec charges both transforms equally even at exponent boundaries. -/
example {T : ℕ} (p x : Tile T 32) :
    bitmap (List.ofFn fun i => xorFamily (p i) (x i)) =
      bitmap (List.ofFn fun i => orderedFamily (p i) (x i)) ∧
    (encodeTile xorFamily p x).length = (encodeTile orderedFamily p x).length := by
  have bits : bitmap (List.ofFn fun i => xorFamily (p i) (x i)) =
      bitmap (List.ofFn fun i => orderedFamily (p i) (x i)) := by
    apply List.ext_getElem
    · simp [bitmap]
    · intro i hi hj
      simp only [bitmap, List.getElem_map, List.getElem_ofFn]
      exact decide_eq_decide.mpr (not_congr (ordered_delta_roundtrip _ _).2.2.2.symm)
  have count (rs : List (Word 32)) : (nonzeros rs).length = (bitmap rs).count true := by
    induction rs with
    | nil => rfl
    | cons r rs ih =>
      by_cases hr : r = 0#32 <;> simp_all [bitmap, nonzeros]
  rw [(bitmap_literal_length xorFamily p x).1, (bitmap_literal_length orderedFamily p x).1,
    count, count, bits]
  exact ⟨rfl, rfl⟩

/-! ## Checkpoint and undo traffic -/

/-- Single-bank GPU checkpoint and shared-key incremental log, in bytes. -/
theorem qfn_single_bank_and_shared_log_bytes :
    let dense : ℕ := 48 * 128 * 128 * 4
    let row := (16 + 16 + 48) * 128 * 4
    let operands := (16 * 128 + 48 * (128 + 1)) * 4
    dense = 3145728 ∧ 36 * dense = 113246208 ∧ row = 40960 ∧ 36 * row = 1474560 ∧
    3 * row = 122880 ∧ 36 * (3 * row) = 4423680 ∧
    dense + 3 * row = 3268608 ∧ 36 * (dense + 3 * row) = 117669888 ∧
    operands = 32960 ∧ 36 * operands = 1186560 ∧
    row + operands = 73920 ∧ 36 * (row + operands) = 2661120 := by decide

/-- Step indices are zero-based. Every record is written, and only the suffix
starting at the accepted prefix length is read. Sizes may depend on the trace. -/
theorem expected_variable_undo_traffic {Ω : Type*} [Fintype Ω] {D : ℕ} (q : Ω → ℝ)
    (J : Ω → Fin (D + 1)) (B : Ω → Fin D → ℝ) :
    (∑ o, q o * ((∑ i, B o i) + ∑ i ∈ univ.filter (fun i : Fin D => (J o).val ≤ i.val), B o i)) =
    (∑ o, q o * ∑ i, B o i) + ∑ i, ∑ o, q o * (if (J o).val ≤ i.val then B o i else 0) := by
  simp only [mul_add, sum_add_distrib, sum_filter, mul_sum]
  rw [sum_comm (f := fun o (i : Fin D) => q o * (if (J o).val ≤ i.val then B o i else 0))]

/-- Separate full acceptance from all shorter prefixes. Neither the cost nor
the unconditional replay and rollback counts require division by rejection probability. -/
theorem checkpoint_undo_expected_costs (D : ℕ) (π : ℕ → ℝ)
    (prob : ∑ j ∈ range (D + 1), π j = 1) (nonneg : ∀ j < D, 0 ≤ π j)
    (Cw Cr f v h r G : ℝ) :
    let p := 1 - π D
    let A := ∑ j ∈ range D, π j * j
    let B := ∑ j ∈ range D, π j * (D - (j : ℝ))
    let record := h + r * G
    A + B = D * p ∧
    (π D * Cw + ∑ j ∈ range D, π j * (Cw + Cr + j * f)) = Cw + p * Cr + A * f ∧
    (π D * (D * record) + ∑ j ∈ range D, π j * (D * record + (D - (j : ℝ)) * (record + v))) =
      (D + B) * record + B * v ∧
    (p = 0 → A = 0 ∧ B = 0) ∧
    (0 < p → let mean := ∑ j ∈ range D, (π j / p) * j
      A = p * mean ∧ B = p * (D - mean)) := by
  intro p A B record
  rw [sum_range_succ] at prob
  have mass : ∑ j ∈ range D, π j = p := by dsimp [p]; linarith
  have splitCount : A + B = D * p := by
    dsimp [A, B]
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, mass]
    ring
  refine ⟨splitCount, ?_, ?_, ?_, ?_⟩
  · dsimp [A]
    simp only [mul_add, ← mul_assoc, sum_add_distrib, ← sum_mul, mass]
    dsimp [p]
    ring
  · dsimp [B]
    simp only [mul_add, ← mul_assoc, sum_add_distrib, ← sum_mul, mass]
    dsimp [p]
    ring
  · intro hz
    have a : 0 ≤ A := sum_nonneg fun j hj => mul_nonneg (nonneg j (mem_range.mp hj)) (Nat.cast_nonneg j)
    have b : 0 ≤ B := sum_nonneg fun j hj => mul_nonneg (nonneg j (mem_range.mp hj))
      (sub_nonneg.mpr (by exact_mod_cast (mem_range.mp hj).le))
    rw [hz, mul_zero] at splitCount
    constructor <;> linarith
  · intro hp mean
    have a : A = p * mean := by
      dsimp [A, mean]
      rw [mul_sum]
      apply sum_congr rfl
      intro j _
      field_simp
    exact ⟨a, by linarith only [a, splitCount]⟩

/-- Residual ratio at which constructing and replaying a checkpoint ties with undo. -/
noncomputable def undoThreshold (cp D B v h G : ℝ) :=
  ((cp - B * v) / (D + B) - h) / G

/-- The stored-to-raw residual ratio has a strict crossover, with a tie at equality. -/
theorem undo_ratio_crossover_iff {D B G : ℝ} (hD : 0 < D) (hB : 0 ≤ B) (hG : 0 < G)
    (Cw Cr p A f v h r : ℝ) :
    let cp := Cw + p * Cr + A * f
    let undo := (D + B) * (h + r * G) + B * v
    let threshold := undoThreshold cp D B v h G
    (undo < cp ↔ r < threshold) ∧ (undo = cp ↔ r = threshold) ∧
      (threshold ≤ 0 → 0 ≤ r → ¬undo < cp) := by
  intro cp undo threshold
  have pos := add_pos_of_pos_of_nonneg hD hB
  have strict : undo < cp ↔ r < threshold := by
    dsimp [threshold, undoThreshold, undo]
    rw [lt_div_iff₀ hG, lt_sub_iff_add_lt, lt_div_iff₀ pos]
    constructor <;> intro hlt <;> linarith only [hlt]
  refine ⟨strict, ?_, fun ht hr win => (strict.mp win).not_ge (ht.trans hr)⟩
  dsimp [threshold, undoThreshold, undo]
  rw [eq_div_iff hG.ne', eq_sub_iff_add_eq, eq_div_iff pos.ne']
  constructor <;> intro he <;> linarith only [he]

/-- Full acceptance at depths four, eight and sixteen, followed by the depth-four
control with a two-step suffix on one quarter of the rounds. -/
example :
    let G : ℝ := 113246208
    let C : ℝ := 117669888
    let h : ℝ := 2661120
    let cp := C + C / 4 + (1 / 2) * (2 * G)
    let r := undoThreshold cp 4 (1/2) (2 * G) h G
    let undo := fun ratio : ℝ => (4 + 1/2) * (h + ratio * G) + (1/2) * (2 * G)
    undoThreshold C 4 0 0 h G = 3871/16384 ∧ undoThreshold C 8 0 0 h G = 1743/16384 ∧
    undoThreshold C 16 0 0 h G = 679/16384 ∧ r = 39095/147456 ∧ r * G = 30024960 ∧
    cp - undo (1/4) = 7710336 ∧ undo (3/10) - cp = 177700608/10 := by
  norm_num [undoThreshold]

/-! ## Ideal overlapped streaming and cache residency -/

/-- Read time, reconstructed-byte decoder time, and downstream math overlap. -/
noncomputable def streamTime (U β r d M : ℝ) := max (r * U / β) (max (U / d) M)

/-- The three resource capacity constraints give a lower bound on elapsed time. -/
theorem stream_time_lower_bound {U β r d M T : ℝ} (hb : 0 < β) (hd : 0 < d)
    (bytes : r * U ≤ β * T) (decode : U ≤ d * T) (math : M ≤ T) :
    streamTime U β r d M ≤ T :=
  max_le ((div_le_iff₀ hb).2 (mul_comm β T ▸ bytes))
    (max_le ((div_le_iff₀ hd).2 (mul_comm d T ▸ decode)) math)

/-- The read time is attained exactly at sufficient decoder throughput and math budget. -/
theorem stream_full_bandwidth_iff {U β r d M : ℝ} (hU : 0 < U) (hb : 0 < β)
    (hr : 0 < r) (hd : 0 < d) :
    streamTime U β r d M = r * U / β ↔ β / r ≤ d ∧ M ≤ r * U / β := by
  rw [streamTime, max_eq_left_iff, max_le_iff, div_le_div_iff₀ hd hb, div_le_iff₀ hr]
  rw [show r * U * d = U * (d * r) by ring, mul_le_mul_iff_right₀ hU]

/-- A partial speedup over a raw read only requires decoding faster than raw bandwidth. -/
theorem stream_beats_raw_read_iff {U β r d M : ℝ} (hU : 0 < U) (hb : 0 < β) (hd : 0 < d) :
    streamTime U β r d M < U / β ↔ r < 1 ∧ β < d ∧ M < U / β := by
  simp only [streamTime, max_lt_iff, div_lt_div_iff_of_pos_right hb, div_lt_div_iff₀ hd hb,
    mul_lt_mul_iff_right₀ hU, mul_lt_iff_lt_one_left hU]

/-- Integer cache-line footprints give the exact tile count, including the boundary
where every compressed tile and the hot state fit but their raw counterparts do not. -/
theorem equal_capacity_residency_iff {C H : ℕ} (hot : H ≤ C) (n : ℕ) :
    (∀ s : ℕ, 0 < s → (n * s + H ≤ C ↔ n ≤ (C - H) / s)) ∧
    ∀ sc su : ℕ, 0 < sc → sc < su →
      ((n ≤ (C - H) / sc ∧ (C - H) / su < n) ↔ n * sc + H ≤ C ∧ C < n * su + H) := by
  have fit (s : ℕ) (hs : 0 < s) : n * s + H ≤ C ↔ n ≤ (C - H) / s := by
    rw [Nat.le_div_iff_mul_le hs]
    omega
  refine ⟨fit, fun sc su hc hcu => ?_⟩
  rw [← fit sc hc, ← not_le, ← fit su (hc.trans hcu), not_le]

/-- Saved weight fills must pay for collateral traffic. An overlapped wall-time
win separately requires the read, decode, cache-service and math times to fit. -/
theorem cache_pin_crossover_with_evictions (Wu Wc Eu Ec β decode cache math Tu : ℝ) :
    (Wc + Ec < Wu + Eu ↔ Ec - Eu < Wu - Wc) ∧
    (max ((Wc + Ec) / β) (max decode (max cache math)) < Tu ↔
      (Wc + Ec) / β < Tu ∧ decode < Tu ∧ cache < Tu ∧ math < Tu) := by
  exact ⟨by constructor <;> intro h <;> linarith, by simp only [max_lt_iff]⟩

/-- Additive GFX9 service model for L1-enabled streaming and bypass. -/
theorem gfx9_reuse_policy_crossover {β : ℝ} (hb : 0 < β) (n m line E₂ E₃ t₂ t₃ : ℝ) :
    (m * line + E₂) / β + t₂ < (n * line + E₃) / β + t₃ ↔
      E₂ - E₃ + β * (t₂ - t₃) < (n - m) * line := by
  rw [← mul_lt_mul_iff_left₀ hb]
  field_simp
  constructor <;> intro h <;> linarith

/-! ## Binary32 observation fibres and counterexamples -/

/-- Binary32 biased exponent and fraction, extracted before any arithmetic. -/
def exponentField (x : Word 32) : ℕ := x.toNat / 2^23 % 256

/-- The low 23 fraction bits as an unsigned integer. -/
def fractionField (x : Word 32) : ℕ := x.toNat % 2^23

/-- Rational value of a finite encoding. Exponent zero uses gradual underflow. -/
def finiteValue (x : Word 32) : ℚ :=
  let e := exponentField x
  let f : ℚ := fractionField x
  let mag := if e = 0 then f / 2^149 else (1 + f / 2^23) * (2 : ℚ)^((e : ℤ) - 127)
  if x.msb then -mag else mag

/-- Rounded state and logged correction for the scalar unit-key, unit-gate update.
The fused final add has one rounding. Special input encodings are excluded. -/
def fastObservation (x : Word 32) : Option (ℚ × ℚ) :=
  if exponentField x = 255 then none else
    let d := roundBinary32 ((2 : ℚ)^(-149 : ℤ) * finiteValue x)
    let δ := roundBinary32 (1 - d)
    some (roundBinary32 (1 * δ + d), δ)

/-- The binade computation used by the rational binary32 model. -/
private def binade (x : ℚ) : ℤ :=
  let g : ℤ := (x.num.natAbs.log2 : ℤ) - x.den.log2
  if |x| < (2 : ℚ)^g then g - 1 else g

private theorem binade_spec {x : ℚ} (hx : x ≠ 0) :
    (2 : ℚ)^(binade x) ≤ |x| ∧ |x| < (2 : ℚ)^(binade x + 1) := by
  let n := x.num.natAbs
  let d := x.den
  have hn : n ≠ 0 := Int.natAbs_ne_zero.mpr (Rat.num_ne_zero.mpr hx)
  have hd : d ≠ 0 := x.den_ne_zero
  have ratio : |x| = (n : ℚ) / d := by
    conv_lhs => rw [← x.num_div_den, abs_div]
    simp [n, d]
  have bounds (k : ℕ) (hk : k ≠ 0) :
      (2 : ℚ)^k.log2 ≤ k ∧ (k : ℚ) < 2^k.log2 * 2 := by
    constructor
    · exact_mod_cast (Nat.le_log2 hk).mp (le_refl k.log2)
    · exact_mod_cast (show k < 2^k.log2 * 2 by
        rw [← pow_succ]; exact (Nat.log2_lt hk).mp (Nat.lt_succ_self _))
  obtain ⟨nl, nu⟩ := bounds n hn
  obtain ⟨dl, du⟩ := bounds d hd
  let g : ℤ := (n.log2 : ℤ) - d.log2
  have gpow : (2 : ℚ)^g = (2 : ℚ)^n.log2 / 2^d.log2 := by simp [g, zpow_sub₀]
  have dp : (0 : ℚ) < d := by exact_mod_cast Nat.pos_of_ne_zero hd
  have ppos : (0 : ℚ) < 2^d.log2 := by positivity
  have np : (0 : ℚ) < 2^n.log2 := by positivity
  have lower : (2 : ℚ)^(g - 1) < |x| := by
    rw [zpow_sub₀ (by norm_num), zpow_one, gpow, ratio, div_div, div_lt_div_iff₀ (by positivity) dp]
    exact (mul_lt_mul_of_pos_left du np).trans_le (mul_le_mul_of_nonneg_right nl (by positivity))
  have upper : |x| < (2 : ℚ)^(g + 1) := by
    rw [zpow_add₀ (by norm_num), zpow_one, gpow, ratio, div_mul_eq_mul_div, div_lt_div_iff₀ dp ppos]
    exact (mul_lt_mul_of_pos_right nu ppos).trans_le (mul_le_mul_of_nonneg_left dl (by positivity))
  change (2 : ℚ)^(if |x| < (2 : ℚ)^g then g - 1 else g) ≤ |x| ∧
    |x| < (2 : ℚ)^((if |x| < (2 : ℚ)^g then g - 1 else g) + 1)
  split_ifs with h
  · simpa only [sub_add_cancel] using And.intro lower.le h
  · exact ⟨le_of_not_gt h, upper⟩

private theorem nearest_error (x : ℚ) :
    |(nearestEven x : ℚ) - x| ≤ 1/2 := by
  have lo := Int.floor_le x
  have hi := Int.lt_floor_add_one x
  change (x.floor : ℚ) ≤ x at lo
  change x < (x.floor : ℚ) + 1 at hi
  simp only [nearestEven]
  split_ifs with h
  · rcases h with h | ⟨h, _⟩ <;> rw [abs_le] <;> constructor <;> linarith
  · push Not at h
    rw [Int.cast_add, Int.cast_one, abs_le]
    constructor <;> linarith [h.1]

private theorem nearest_interval (x : ℚ) (N : ℕ) (lo : -(N : ℚ) ≤ x) (hi : x ≤ N) :
    -(N : ℚ) ≤ nearestEven x ∧ (nearestEven x : ℚ) ≤ N := by
  obtain ⟨l, u⟩ := abs_le.mp (nearest_error x)
  have a : -(N : ℤ) - 1 < nearestEven x := by
    exact_mod_cast (show -(N : ℚ) - 1 < nearestEven x by linarith)
  have b : nearestEven x < (N : ℤ) + 1 := by
    exact_mod_cast (show (nearestEven x : ℚ) < N + 1 by linarith)
  exact ⟨by exact_mod_cast (show -(N : ℤ) ≤ nearestEven x by omega),
    by exact_mod_cast (show nearestEven x ≤ (N : ℤ) by omega)⟩

/-- Both dyadic endpoints lie on the rounding grid at every smaller binade. -/
private theorem rounded_tiny {x : ℚ} (hx : |x| < (2 : ℚ)^(-29 : ℤ)) :
    |roundBinary32 x| ≤ (2 : ℚ)^(-29 : ℤ) := by
  by_cases hz : x = 0
  · subst x
    decide +kernel
  let e := max (-149 : ℤ) (binade x - 23)
  have hb := (zpow_lt_zpow_iff_right₀ (by norm_num : 1 < (2 : ℚ))).mp ((binade_spec hz).1.trans_lt hx)
  have he : e ≤ -29 := by dsimp [e]; omega
  let N : ℕ := 2 ^ (-29 - e).toNat
  let u := (2 : ℚ)^e
  have pos : 0 < u := by dsimp [u]; positivity
  have endpoint : (N : ℚ) * u = (2 : ℚ)^(-29 : ℤ) := by
    dsimp [N, u]
    rw [Nat.cast_pow, Nat.cast_ofNat, ← zpow_natCast, Int.toNat_of_nonneg (by omega),
      ← zpow_add₀ (by norm_num)]
    congr 1
    omega
  rw [← endpoint, abs_lt] at hx
  have h := nearest_interval (x / u) N ((le_div_iff₀ pos).mpr (by linarith [hx.1]))
    ((div_le_iff₀ pos).mpr hx.2.le)
  change |u * (nearestEven (x / u) : ℚ)| ≤ _
  rw [← endpoint, abs_mul, abs_of_pos pos, mul_comm u]
  exact mul_le_mul_of_nonneg_right (abs_le.mpr h) pos.le

/-- Both neighboring binades around one round this narrow interval to one. -/
private theorem round_near_one {x : ℚ} (h : |x - 1| ≤ (2 : ℚ)^(-29 : ℤ)) :
    roundBinary32 x = 1 := by
  obtain ⟨lo, hi⟩ := abs_le.mp h
  norm_num at lo hi
  have pos : 0 < x := by linarith
  obtain ⟨bl, bu⟩ := binade_spec pos.ne'
  rw [abs_of_pos pos] at bl bu
  have lb : (-1 : ℤ) < binade x + 1 :=
    (zpow_lt_zpow_iff_right₀ (by norm_num : 1 < (2 : ℚ))).mp
      ((show (2 : ℚ)^(-1 : ℤ) < x by norm_num; linarith).trans bu)
  have ub : binade x < (1 : ℤ) :=
    (zpow_lt_zpow_iff_right₀ (by norm_num : 1 < (2 : ℚ))).mp
      (bl.trans_lt (by norm_num; linarith))
  have cell (k : ℤ) (z : ℚ) (low : (k : ℚ) - 1/2 < z) (high : z < k + 1/2) :
      nearestEven z = k := by
    obtain ⟨l, u⟩ := abs_le.mp (nearest_error z)
    have h₁ : k - 1 < nearestEven z := by exact_mod_cast (show (k : ℚ) - 1 < nearestEven z by linarith)
    have h₂ : nearestEven z < k + 1 := by exact_mod_cast (show (nearestEven z : ℚ) < k + 1 by linarith)
    omega
  change (2 : ℚ) ^ max (-149 : ℤ) (binade x - 23) * (nearestEven (x / (2 : ℚ) ^ max (-149 : ℤ) (binade x - 23)) : ℚ) = 1
  rcases (show binade x = -1 ∨ binade x = 0 by omega) with b | b
  · rw [b]
    norm_num
    rw [cell 16777216 _ (by norm_num; linarith) (by norm_num; linarith)]
    norm_num
  · rw [b]
    norm_num
    rw [cell 8388608 _ (by norm_num; linarith) (by norm_num; linarith)]
    norm_num

private abbrev FastFields := Fin 2 × Fin 247 × Fin (2^23)
private abbrev FastWords := {x : Word 32 // exponentField x < 247}

private def packFields (z : FastFields) : Word 32 :=
  BitVec.ofNat 32 (z.1.val * 2^31 + z.2.1.val * 2^23 + z.2.2.val)

private theorem packed_fields (z : FastFields) :
    (packFields z).toNat / 2^31 = z.1.val ∧ exponentField (packFields z) = z.2.1.val ∧
    fractionField (packFields z) = z.2.2.val := by
  obtain ⟨s, e, f⟩ := z
  have hs := s.isLt
  have he := e.isLt
  have hf := f.isLt
  norm_num [packFields, exponentField, fractionField, BitVec.toNat_ofNat] at *
  omega

private def unpackFields (x : FastWords) : FastFields :=
  (⟨x.val.toNat / 2^31, (Nat.div_lt_iff_lt_mul (by decide : 0 < 2^31)).mpr x.val.isLt⟩,
    ⟨exponentField x.val, x.property⟩, ⟨fractionField x.val, Nat.mod_lt _ (by decide : 0 < 2^23)⟩)

private theorem reassemble_fields (n m k : ℕ) :
    n / (m * k) * (m * k) + n / m % k * m + n % m = n := by
  calc
    _ = (n / m / k * k + n / m % k) * m + n % m := by
      rw [Nat.div_div_eq_div_mul n m k]
      ring
    _ = n := by rw [Nat.div_add_mod', Nat.div_add_mod']

private def fieldsEquiv : FastFields ≃ FastWords where
  toFun z := ⟨packFields z, (packed_fields z).2.1.trans_lt z.2.1.isLt⟩
  invFun := unpackFields
  left_inv z := by
    obtain ⟨hs, he, hf⟩ := packed_fields z
    exact Prod.ext (Fin.ext hs) (Prod.ext (Fin.ext he) (Fin.ext hf))
  right_inv x := by
    apply Subtype.ext
    apply BitVec.eq_of_toNat_eq
    simp only [packFields, unpackFields, exponentField, fractionField, BitVec.toNat_ofNat]
    have h := reassemble_fields x.val.toNat (2^23) 256
    norm_num only [Nat.reducePow, Nat.reduceMul] at h ⊢
    rw [h, Nat.mod_eq_of_lt x.val.isLt]

private theorem fast_value_bound (x : FastWords) : |finiteValue x.val| < (2 : ℚ)^120 := by
  have frac : (fractionField x.val : ℚ) < 2^23 := by
    exact_mod_cast (Nat.mod_lt x.val.toNat (by decide : 0 < 2^23))
  have fpos : (0 : ℚ) ≤ fractionField x.val := Nat.cast_nonneg _
  have eb : (exponentField x.val : ℤ) - 127 ≤ 119 := by have := x.property; omega
  have scale := (zpow_le_zpow_iff_right₀ (by norm_num : 1 < (2 : ℚ))).mpr eb
  have mag : (1 + (fractionField x.val : ℚ) / 2^23) * (2 : ℚ)^((exponentField x.val : ℤ) - 127) <
      (2 : ℚ)^120 := by
    calc
      _ < 2 * (2 : ℚ)^((exponentField x.val : ℤ) - 127) :=
        mul_lt_mul_of_pos_right (by linarith) (by positivity)
      _ ≤ 2 * (2 : ℚ)^(119 : ℤ) := mul_le_mul_of_nonneg_left scale (by norm_num)
      _ = _ := by norm_num
  unfold finiteValue
  split <;> simp only [abs_neg] <;> split_ifs
  all_goals first
    | rwa [abs_of_nonneg (by positivity)]
    | rw [abs_of_nonneg (by positivity)]; linarith

private theorem fast_pair (x : FastWords) : fastObservation x.val = some (1, 1) := by
  let d := roundBinary32 ((2 : ℚ)^(-149 : ℤ) * finiteValue x.val)
  have h : |d| ≤ (2 : ℚ)^(-29 : ℤ) := by
    apply rounded_tiny
    rw [abs_mul, abs_of_pos (by positivity : 0 < (2 : ℚ)^(-149 : ℤ))]
    calc
      _ < (2 : ℚ)^(-149 : ℤ) * 2^120 := mul_lt_mul_of_pos_left (fast_value_bound x) (by positivity)
      _ = _ := by norm_num
  have minus : roundBinary32 (1 - d) = 1 := round_near_one (by simpa using h)
  have plus : roundBinary32 (1 + d) = 1 := round_near_one (by simpa using h)
  have finite : exponentField x.val ≠ 255 := by have := x.property; omega
  simp only [fastObservation, finite, ↓reduceIte]
  change some (roundBinary32 (1 * roundBinary32 (1 - d) + d), roundBinary32 (1 - d)) = _
  rw [minus, one_mul, plus]

/-- With positive subnormal decay, both observations equal one on all signs,
fractions and biased exponents through 246. This forces exactly 32 fixed bits
on the joint fibre. Its uniform witness law has entropy log₂(4143972352). -/
theorem positive_fast_decay_forces_word_width :
    let S := {x : Word 32 // fastObservation x = some (1, 1)}
    (∀ x : Word 32, exponentField x < 247 → fastObservation x = some (1, 1)) ∧
    Fintype.card {x : Word 32 // exponentField x < 247} = 4143972352 ∧
    2^31 < 4143972352 ∧ 4143972352 ≤ Fintype.card S ∧
    (∀ b, LosslessTag S b ↔ 32 ≤ b) ∧
    entropy (fun _ : {x : Word 32 // exponentField x < 247} => (4143972352 : ℝ)⁻¹) =
      logBase 2 4143972352 := by
  intro S
  have card : Fintype.card FastWords = 4143972352 := by
    rw [← Fintype.card_congr fieldsEquiv]
    simp only [FastFields, Fintype.card_prod, Fintype.card_fin]
    decide
  let includeWord (x : FastWords) : S := ⟨x.val, fast_pair x⟩
  have inj : Function.Injective includeWord := fun _ _ he => Subtype.ext (congrArg (fun x : S => x.val) he)
  have lower := Fintype.card_le_of_injective includeWord inj
  rw [card] at lower
  have upper : Fintype.card S ≤ 2^32 := by
    calc
      _ ≤ Fintype.card (Word 32) := Fintype.card_le_of_injective Subtype.val Subtype.val_injective
      _ = _ := Fintype.card_congr BitVec.equivFin.toEquiv |>.trans (Fintype.card_fin _)
  refine ⟨fun x hx => fast_pair ⟨x, hx⟩, card, by decide, lower, fun b => ?_, ?_⟩
  · rw [(fixed_undo_width_iff S b).1]
    constructor
    · intro fits
      by_contra! small
      have le := Nat.pow_le_pow_right (by decide : 0 < 2) (show b ≤ 31 by omega)
      omega
    · exact fun hb => upper.trans (Nat.pow_le_pow_right (by decide) hb)
  · simp only [entropy, sum_const, card_univ, nsmul_eq_mul, card, logBase, Real.log_inv]
    ring

/-- Across the binade boundary the adjacent words have 24 XOR bits set and
ordered delta one. Gamma lengths differ, while both nonzero literals occupy 32 bits. -/
theorem exponent_boundary_residual_witness :
    let p : Word 32 := 0x3f7fffff
    let x : Word 32 := 0x3f800000
    let xor := x ^^^ p
    let delta := orderedKey x - orderedKey p
    let gamma := fun r : Word 32 => 2 * (r.toNat + 1).log2 + 1
    let payload := fun r : Word 32 => if r = 0 then 0 else 32
    |finiteValue x - finiteValue p| = (2 : ℚ)^(-24 : ℤ) ∧ xor = 0x00ffffff ∧ xor.cpop = 24 ∧
    delta = 1 ∧ gamma xor = 49 ∧ gamma delta = 3 ∧ payload xor = 32 ∧ payload delta = 32 := by
  decide +kernel

/-- One HBM write and reread of the materialized tile add twice its raw size. -/
theorem materialise_to_hbm_traffic {U r : ℝ} (hU : 0 < U) (hr : 0 ≤ r) :
    r * U + U + U = (r + 2) * U ∧ U < (r + 2) * U :=
  ⟨by ring, by nlinarith [mul_nonneg hr hU.le]⟩

/-- A smaller format reverses the runtime comparison exactly when its decoder
exceeds the first format's entire time. The two decoder controls give opposite outcomes. -/
theorem smaller_format_valu_reversal_iff {U β r₁ r₂ : ℝ} (hU : 0 < U) (hb : 0 < β)
    (hr : r₂ < r₁) (d₁ d₂ M : ℝ) :
    (streamTime U β r₁ d₁ M < streamTime U β r₂ d₂ M ↔ streamTime U β r₁ d₁ M < U / d₂) ∧
    streamTime 1 1 1 4 0 = 1 ∧ streamTime 1 1 (1/2) (3/2) 0 = 2/3 ∧
    streamTime 1 1 (1/2) (4/5) 0 = 5/4 := by
  have read := (div_lt_div_iff_of_pos_right hb).mpr (mul_lt_mul_of_pos_right hr hU)
  have enough : r₂ * U / β ≤ streamTime U β r₁ d₁ M := read.le.trans (le_max_left ..)
  have math : M ≤ streamTime U β r₁ d₁ M := (le_max_right ..).trans (le_max_right ..)
  refine ⟨?_, by norm_num [streamTime], by norm_num [streamTime], by norm_num [streamTime]⟩
  change (_ < max _ (max _ _) ↔ _)
  rw [lt_max_iff, lt_max_iff]
  simp [enough.not_gt, math.not_gt]

/-- Full-capture MI50 measurements, with fetch sizes in eighths of KiB and
median times in nanoseconds. Packed bytes fall to 13/18 as latency rises. -/
theorem mi50_smaller_packed_slower_witness :
    let rawBytes : ℕ := 12165120
    let smallBytes := 8785920
    let rawNs := 125483
    let smallNs := 153555
    smallBytes < rawBytes ∧ 18 * smallBytes = 13 * rawBytes ∧
    18139 * 8 + 4 < 21419 * 8 + 5 ∧ 2970741 < 3572982 ∧
    rawNs < smallNs ∧ smallNs - rawNs = 28072 ∧
    223705 * rawNs < 1000000 * (smallNs - rawNs) ∧ 1000000 * (smallNs - rawNs) < 223715 * rawNs := by
  decide

/-- Identical scalar experts distribute exactly over the reals. The rounded
per-expert products and the rounded shared product give distinct binary32 words. -/
theorem shared_centroid_fp32_counterexample :
    let x₁ : ℚ := 1 + 2^(-23 : ℤ)
    let x₂ : ℚ := -1
    let separate := roundBinary32 (roundBinary32 (3 * x₁) + roundBinary32 (3 * x₂))
    let shared := roundBinary32 (3 * roundBinary32 (x₁ + x₂))
    (3 : ℝ) * x₁ + 3 * x₂ = 3 * (x₁ + x₂) ∧
    separate = (2 : ℚ)^(-21 : ℤ) ∧ shared = 3 * (2 : ℚ)^(-23 : ℤ) ∧
    separate = finiteValue 0x35000000 ∧ shared = finiteValue 0x34c00000 ∧ separate ≠ shared := by
  refine ⟨by push_cast; ring, ?_⟩
  decide +kernel

end MLResearch.ReversibleGDNUndoAndTileStream
