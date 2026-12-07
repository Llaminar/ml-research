/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.DisaggregatedPDAndDeepEP
import MLResearch.DistributedSamplingAndVocabBounds
import MLResearch.TPCollectiveHadamardAndParallelHC

/-!
# Stripe-level collective overlap and canonical peer transport

Tickets name immutable publications in a finite execution. Slots and generations describe
their physical reuse. Arithmetic is parameterized by word operations, so the accuracy results
also cover rounded, order-sensitive accumulators. Times are in a separate FIFO service model.
-/

namespace MLResearch.StripeCollectiveOverlapAndPeer

open Finset

noncomputable section

/-- Start of stripe `s`; distribute the remainder to the first stripes. -/
def cut (H n s : ℕ) : ℕ := s * (H / n) + min s (H % n)

/-- Whole-row coordinates owned by a stripe. -/
def Stripe (H n : ℕ) (s : Fin n) := {j : Fin H // cut H n s ≤ j.val ∧ j.val < cut H n (s + 1 : ℕ)}

private theorem cut_mono (H n : ℕ) : Monotone (cut H n) := fun _ _ h =>
  Nat.add_le_add (Nat.mul_le_mul_right _ h) (min_le_min_right _ h)

/-- Adjacent cuts cover the row exactly once, with one extra word in each remainder stripe. -/
theorem stripe_partition {H n : ℕ} (hn : 0 < n) (hnH : n ≤ H) :
    cut H n 0 = 0 ∧ cut H n n = H ∧
    (∀ s : Fin n, cut H n (s + 1 : ℕ) - cut H n s =
      H / n + (if s.val < H % n then 1 else 0) ∧ cut H n s < cut H n (s + 1 : ℕ)) ∧
    ∀ j : Fin H, ∃! s : Fin n, cut H n s ≤ j.val ∧ j.val < cut H n (s + 1 : ℕ) := by
  have last : cut H n n = H := by simp [cut, min_eq_right (Nat.mod_lt H hn).le, Nat.div_add_mod]
  have first : cut H n 0 = 0 := by simp [cut]
  refine ⟨first, last, fun s => ?_, fun j => ?_⟩
  · have := Nat.div_pos hnH hn
    simp only [cut, Nat.add_mul, one_mul]
    split_ifs <;> omega
  · have ex : ∃ k, j.val < cut H n k := ⟨n, (by rw [last]; exact j.isLt)⟩
    let k := Nat.find ex
    have hk : j.val < cut H n k := Nat.find_spec ex
    have hkn : k ≤ n := Nat.find_min' ex ((by rw [last]; exact j.isLt))
    have hk0 : k ≠ 0 := by intro h; rw [h, first] at hk; omega
    let s : Fin n := ⟨k - 1, by omega⟩
    have hs : s.val + 1 = k := by dsimp [s]; omega
    have hlo : cut H n s ≤ j.val := le_of_not_gt (Nat.find_min ex (by omega : s.val < k))
    refine ⟨s, ⟨hlo, hs ▸ hk⟩, fun t ht => Fin.ext ?_⟩
    rcases lt_trichotomy t.val s.val with h | h | h
    · have := cut_mono H n (show t.val + 1 ≤ s.val by omega)
      omega
    · exact h
    · have := cut_mono H n (show k ≤ t.val by omega)
      omega

/-- The three conversion and arithmetic operations are fixed for the logical call. -/
structure Policy (W A : Type*) where
  /-- Convert one input word to accumulator precision. -/
  seed : W → A
  /-- Add a converted operand to the previous prefix with the specified rounding. -/
  add : A → A → A
  /-- Convert the completed accumulator to a stored word. -/
  finish : A → W

variable {W A X Y : Type*} {N P R Q : ℕ}

/-- Rank zero initializes the accumulator directly. -/
def Policy.step (π : Policy W A) (acc : Option A) (w : W) : Option A :=
  some (acc.elim (π.seed w) (fun a => π.add a (π.seed w)))

/-- Fold ranks in their supplied order at all coordinates. -/
def foldRanks (π : Policy W A) (x : Fin P → X → W) (rs : List (Fin P))
    (init : X → Option A) : X → Option A :=
  rs.foldl (fun acc r j => π.step (acc j) (x r j)) init

/-- Restriction along any coordinate map commutes with every rank prefix and initial state. -/
theorem restrict_canonical_fold (π : Policy W A) (x : Fin P → X → W) (rs : List (Fin P))
    (index : Y → X) (init : X → Option A) :
    foldRanks π x rs init ∘ index = foldRanks π (fun r => x r ∘ index) rs (init ∘ index) := by
  induction rs generalizing init with
  | nil => rfl
  | cons r rs ih => exact ih _

/-- Events within a ticket. Delivery, folding and consumption are receiver-local. -/
inductive Phase (P R : ℕ)
  | admission
  | write (r : Fin (P + 1))
  | deliver (v : Fin R) (r : Fin (P + 1))
  | fold (v : Fin R) (r : Fin (P + 1))
  | consume (v : Fin R)
  | retire
  deriving DecidableEq, Fintype

/-- A finite workload has one instance of each phase per ticket. -/
abbrev Event (N P R : ℕ) := Fin N × Phase P R

/-- Local dependencies, ordered admission and drain, and the ring's reuse dependency. -/
inductive Pred (Q : ℕ) : Event N P R → Event N P R → Prop
  | write (i r) : Pred Q (i, .admission) (i, .write r)
  | deliver (i v r) : Pred Q (i, .write r) (i, .deliver v r)
  | fold (i v r) : Pred Q (i, .deliver v r) (i, .fold v r)
  | next (i v) (r : Fin P) : Pred Q (i, .fold v r.castSucc) (i, .fold v r.succ)
  | consume (i v) : Pred Q (i, .fold v (Fin.last P)) (i, .consume v)
  | retire (i v) : Pred Q (i, .consume v) (i, .retire)
  | admission (i j : Fin N) (h : i.val + 1 = j.val) : Pred Q (i, .admission) (j, .admission)
  | drain (i j : Fin N) (h : i.val + 1 = j.val) : Pred Q (i, .retire) (j, .retire)
  | reuse (i j : Fin N) (h : i.val + Q = j.val) : Pred Q (i, .retire) (j, .admission)

/-- A legal history lists the most recent firing first. -/
inductive Legal (Q : ℕ) : List (Event N P R) → Prop
  | nil : Legal Q []
  | fire {t e} (past : Legal Q t) (fresh : e ∉ t)
      (ready : ∀ d, Pred Q d e → d ∈ t) : Legal Q (e :: t)

private theorem history_nodup {t : List (Event N P R)} (h : Legal Q t) : t.Nodup := by
  induction h with
  | nil => simp
  | fire _ fresh _ ih => exact List.nodup_cons.mpr ⟨fresh, ih⟩

private theorem closed {t : List (Event N P R)} (h : Legal Q t) {d e} (edge : Pred Q d e)
    (he : e ∈ t) : d ∈ t := by
  induction h with
  | nil => simp at he
  | fire _ _ ready ih =>
    rcases List.mem_cons.mp he with rfl | he
    · exact List.mem_cons_of_mem _ (ready _ edge)
    · exact List.mem_cons_of_mem _ (ih he)

private theorem earlier_admission {t : List (Event N P R)} (ht : Legal Q t) (i j : Fin N)
    (hij : i ≤ j) (h : (j, .admission) ∈ t) : (i, .admission) ∈ t := by
  obtain ⟨n, hn⟩ := j
  induction n with
  | zero =>
    have he : i = ⟨0, hn⟩ := Fin.ext (by exact Nat.le_zero.mp hij)
    simpa [he] using h
  | succ n ih =>
    by_cases he : i = ⟨n + 1, hn⟩
    · simpa [he] using h
    · let k : Fin N := ⟨n, by omega⟩
      apply ih k.isLt (show i ≤ k by
        change i.val ≤ n
        have := lt_of_le_of_ne hij he
        exact Nat.le_of_lt_succ this)
      exact closed ht (.admission k _ rfl) h

/-- A ticket is live from admission until retirement. -/
def live (t : List (Event N P R)) : Finset (Fin N) :=
  univ.filter fun i => (i, .admission) ∈ t ∧ (i, .retire) ∉ t

/-- Unbounded logical generation of a ticket in a ring. -/
def generation (Q i : ℕ) := 1 + i / Q

private theorem ticket_eq {i j Q : ℕ} (slot : i % Q = j % Q)
    (tag : generation Q i = generation Q j) : i = j := by
  have q : i / Q = j / Q := Nat.add_left_cancel tag
  have h := Nat.div_add_mod i Q
  rw [q, slot, Nat.div_add_mod] at h
  exact h.symm

/-- Poll an immutable publication from the specified slot and generation. -/
def readEpoch (Q wanted origin : ℕ) (bytes : W) : Option W :=
  if origin % Q = wanted % Q ∧ generation Q origin = generation Q wanted then some bytes else none

private theorem accepted_origin {i j : Fin N} {bytes value : W}
    (h : readEpoch Q i j bytes = some value) : j = i ∧ bytes = value := by
  unfold readEpoch at h
  split at h
  · rename_i tag
    exact ⟨Fin.ext (ticket_eq tag.1 tag.2), Option.some.inj h⟩
  · contradiction

/-- A receiver checks the slot and generation of an immutable publication. Each delivery
fires at most once, and the live tickets inject into the physical slots. -/
theorem epoch_single_publication {t : List (Event N P R)} (ht : Legal Q t) (hQ : 0 < Q)
    (payload : Fin N → Fin (P + 1) → W) :
    (∀ i v r, t.count (i, .deliver v r) ≤ 1) ∧
    (∀ (i j : Fin N) r value, readEpoch Q i j (payload j r) = some value →
      j = i ∧ value = payload i r) ∧ (live t).card ≤ Q := by
  refine ⟨fun _ _ _ => List.nodup_iff_count_le_one.mp (history_nodup ht) _,
    fun i j r value h => ?_, ?_⟩
  · obtain ⟨rfl, eq⟩ := accepted_origin (i := i) (j := j) h
    exact ⟨rfl, eq.symm⟩

  have apart (i j : Fin N) (hi : i ∈ live t) (hj : j ∈ live t) (hlt : i.val < j.val)
      (hs : i.val % Q = j.val % Q) : False := by
    have hd : i.val / Q < j.val / Q := lt_of_le_of_ne (Nat.div_le_div_right hlt.le) (by
      intro he
      exact hlt.ne (ticket_eq hs (congrArg (1 + ·) he)))
    have hmul := Nat.mul_le_mul_left Q (show i.val / Q + 1 ≤ j.val / Q from hd)
    rw [Nat.mul_add, Nat.mul_one] at hmul
    have bound : i.val + Q ≤ j.val := by
      have := Nat.div_add_mod i.val Q
      have := Nat.div_add_mod j.val Q
      omega
    let k : Fin N := ⟨i.val + Q, bound.trans_lt j.isLt⟩
    have ha := earlier_admission ht k j bound (mem_filter.mp hj).2.1
    exact (mem_filter.mp hi).2.2 (closed ht (.reuse i k rfl) ha)
  rw [← card_range Q]
  apply card_le_card_of_injOn (fun i : Fin N => i.val % Q) (fun _ _ => mem_range.mpr (Nat.mod_lt _ hQ))
  intro i hi j hj hs
  rcases lt_trichotomy i.val j.val with h | h | h
  · exact (apart i j hi hj h hs).elim
  · exact Fin.ext h
  · exact (apart j i hj hi h hs.symm).elim

/-- Local dataflow equations for fired events. A delivery carries the producer's immutable
word, and a consumer can inspect its own stripe. Unfired events have unconstrained values. -/
structure Execution (Q : ℕ) (π : Policy W A) (X : Fin N → Type*) (x : (i : Fin N) → Fin (P + 1) → X i → W)
    (kernel : (i : Fin N) → (X i → W) → X i → W) (t : List (Event N P R)) where
  legal : Legal Q t
  /-- Words written by each producer. -/
  produced : (i : Fin N) → Fin (P + 1) → X i → W
  /-- Immutable words delivered to each receiver, indexed by their original ticket. -/
  published : (i : Fin N) → Fin R → Fin (P + 1) → X i → W
  /-- Words accepted by a receiver for a fold. -/
  packet : (i : Fin N) → Fin R → Fin (P + 1) → X i → W
  /-- Accumulator after the indicated inclusive rank prefix. -/
  acc : (i : Fin N) → Fin R → Fin (P + 1) → X i → A
  /-- Stripe-local consumer result. -/
  output : (i : Fin N) → Fin R → X i → W
  write_eq : ∀ i r, (i, .write r) ∈ t → produced i r = x i r
  deliver_eq : ∀ i v r, (i, .deliver v r) ∈ t → published i v r = produced i r
  /-- A fired fold acquired a previously delivered payload from a matching slot and
  generation. The heterogeneous equality accommodates different stripe widths on reuse. -/
  acquired : ∀ i v r, (i, .fold v r) ∈ t → ∃ origin : Fin N,
    (origin, .deliver v r) ∈ t ∧ readEpoch Q i origin (published origin v r) =
      some (published origin v r) ∧ HEq (packet i v r) (published origin v r)
  seed_eq : ∀ i v, (i, .fold v 0) ∈ t → acc i v 0 = π.seed ∘ packet i v 0
  add_eq : ∀ i v (r : Fin P), (i, .fold v r.succ) ∈ t →
    ∀ j, acc i v r.succ j = π.add (acc i v r.castSucc j) (π.seed (packet i v r.succ j))
  consume_eq : ∀ i v, (i, .consume v) ∈ t →
    output i v = kernel i (π.finish ∘ acc i v (Fin.last P))

private theorem fold_snoc (π : Policy W A) (x : Fin (P + 1) → X → W) (r : Fin (P + 1)) (j : X) :
    foldRanks π x ((List.finRange (P + 1)).take (r.val + 1)) (fun _ => none) j =
    π.step (foldRanks π x ((List.finRange (P + 1)).take r.val) (fun _ => none) j) (x r j) := by
  rw [List.take_succ_eq_append_getElem (by simpa using r.isLt)]
  simp [foldRanks, List.foldl_append]

/-- Each fired fold agrees with the inclusive prefix of the logical rank list. -/
theorem stripe_fold_prefix_exact {π : Policy W A} {X x kernel t}
    (run : Execution (N := N) (P := P) (R := R) Q π X x kernel t)
    (i : Fin N) (v : Fin R) (r : Fin (P + 1)) (h : (i, .fold v r) ∈ t) (j : X i) :
    some (run.acc i v r j) =
      foldRanks π (x i) ((List.finRange (P + 1)).take (r.val + 1)) (fun _ => none) j := by
  have word (k : Fin (P + 1)) (hk : (i, .fold v k) ∈ t) : run.packet i v k = x i k := by
    obtain ⟨origin, hd, tag, data⟩ := run.acquired i v k hk
    obtain ⟨rfl, _⟩ := accepted_origin (i := i) (j := origin) tag
    rw [eq_of_heq data, run.deliver_eq _ _ _ hd, run.write_eq _ _ (closed run.legal (.deliver _ v k) hd)]
  induction r using Fin.induction with
  | zero => rw [fold_snoc, run.seed_eq _ _ h, word _ h]; rfl
  | succ r ih =>
    rw [fold_snoc, run.add_eq _ _ r h, word _ h]
    change _ = π.step (foldRanks π (x i) ((List.finRange _).take (r.val + 1)) _ j) _
    have prev := ih (closed run.legal (.next i v r) h)
    simp only [Fin.val_castSucc] at prev
    rw [← prev]
    rfl

/-- Convert the final accumulator to a stored word. The fallback makes the function total;
a nonempty rank list always supplies a seed. -/
def reference (π : Policy W A) (x : Fin (P + 1) → X → W) (j : X) : W :=
  π.finish ((foldRanks π x (List.finRange _) (fun _ => none) j).getD (π.seed (x 0 j)))

/-- Published reductions and completed consumers refine the whole row at every prefix.
At completion, assembling the disjoint stripe outputs gives equality of whole-row functions. -/
theorem async_stripes_refine_whole_tensor {H n : ℕ} (hn : 0 < n) (hnH : n ≤ H)
    (π : Policy W A) (x : Fin (P + 1) → Fin H → W) (kernel : (s : Fin n) →
      (Stripe H n s → W) → Stripe H n s → W) {t : List (Event n P R)}
    (run : Execution Q π (Stripe H n) (fun _ r j => x r j.val) kernel t) (v : Fin R) :
    let owner := fun j => ((stripe_partition hn hnH).2.2.2 j).exists.choose
    let atOwner := fun j => (⟨j, ((stripe_partition hn hnH).2.2.2 j).exists.choose_spec⟩ :
      Stripe H n (owner j))
    (∀ s, (s, .fold v (Fin.last P)) ∈ t →
      π.finish ∘ run.acc s v (Fin.last P) = reference π x ∘ Subtype.val) ∧
    (∀ s, (s, .consume v) ∈ t → run.output s v = kernel s (reference π x ∘ Subtype.val)) ∧
    ((∀ s, (s, .fold v (Fin.last P)) ∈ t) →
      (fun j => π.finish (run.acc (owner j) v (Fin.last P) (atOwner j))) = reference π x) ∧
    ((∀ s, (s, .consume v) ∈ t) → (fun j => run.output (owner j) v (atOwner j)) =
      fun j => kernel (owner j) (reference π x ∘ Subtype.val) (atOwner j)) := by
  intro owner atOwner
  have pub (s : Fin n) (h : (s, .fold v (Fin.last P)) ∈ t) :
      π.finish ∘ run.acc s v (Fin.last P) = reference π x ∘ Subtype.val := by
    funext j
    have hf := stripe_fold_prefix_exact run s v (Fin.last P) h j
    have hr := congrFun (restrict_canonical_fold π x (List.finRange _) (Subtype.val : Stripe H n s → _)
      (fun _ => none)) j
    simp only [Fin.val_last, List.take_of_length_le (by simp : (List.finRange (P + 1)).length ≤ P + 1)] at hf
    change π.finish _ = π.finish ((foldRanks π x _ _ j.val).getD _)
    rw [show foldRanks π x _ _ j.val = some (run.acc s v (Fin.last P) j) from hr.trans hf.symm]
    rfl
  have consume s (h : (s, .consume v) ∈ t) := (run.consume_eq _ _ h).trans
    (congrArg (kernel s) (pub s (closed run.legal (.consume s v) h)))
  exact ⟨pub, consume, fun h => funext fun j => congrFun (pub _ (h _)) (atOwner j),
    fun h => funext fun j => congrFun (consume _ (h _)) (atOwner j)⟩

private def position : Phase P R → ℕ
  | .admission => 0
  | .write _ => 1
  | .deliver _ _ => 2
  | .fold _ r => 3 + r.val
  | .consume _ => 4 + P
  | .retire => 5 + P

private def orderKey (e : Event N P R) := e.1.val * (P + 6) + position e.2

private theorem pred_lt (hQ : 0 < Q) {d e : Event N P R} (h : Pred Q d e) :
    orderKey d < orderKey e := by
  cases h <;> simp [orderKey, position, Fin.val_last] <;> first | omega | nlinarith

/-- The least pending event can fire, including when the ring has a single slot. -/
theorem bounded_stripe_progress {t : List (Event N P R)} (ht : Legal Q t) (hQ : 0 < Q)
    (pending : ∃ e, e ∉ t) : ∃ e, e ∉ t ∧ Legal Q (e :: t) := by
  classical
  have ex : ∃ k, ∃ e ∉ t, orderKey e = k := by obtain ⟨e, he⟩ := pending; exact ⟨_, e, he, rfl⟩
  obtain ⟨e, he, hk⟩ := Nat.find_spec ex
  refine ⟨e, he, .fire ht he (fun d hd => ?_)⟩
  by_contra h
  exact Nat.find_min ex (hk ▸ pred_lt hQ hd) ⟨d, h, rfl⟩

/-- A finite workload bounds the length of every non-stuttering history. Maximality is
equivalent to completion, and each firing consumes one of the remaining event credits. -/
theorem maximal_stripe_trace_completes {t : List (Event N P R)} (ht : Legal Q t) (hQ : 0 < Q) :
    t.length ≤ Fintype.card (Event N P R) ∧
    ((¬ ∃ e, Legal Q (e :: t)) ↔ ∀ e, e ∈ t) ∧
    ∀ e, Legal Q (e :: t) → Fintype.card (Event N P R) - (e :: t).length + 1 =
      Fintype.card (Event N P R) - t.length := by
  refine ⟨(history_nodup ht).length_le_card, ⟨fun hm e => ?_, fun hc => ?_⟩, fun e he => ?_⟩
  · by_contra h
    obtain ⟨d, _, hd⟩ := bounded_stripe_progress ht hQ ⟨e, h⟩
    exact hm ⟨d, hd⟩
  · rintro ⟨e, he⟩
    exact (List.nodup_cons.mp (history_nodup he)).1 (hc e)
  · have := (history_nodup he).length_le_card
    simp only [List.length_cons] at *
    omega

/-! ## FIFO schedules and stripe counts -/

/-- Finish times at producer, link and consumer, in that order. -/
abbrev Times := ℝ × ℝ × ℝ

/-- Finish a stripe once its producer and the two FIFO servers are available. -/
def downstream (b c p : ℝ) (prev : Times) : Times :=
  let l := max p prev.2.1 + b
  (p, l, max l prev.2.2 + c)

/-- Earliest unbounded schedule after the given number of stripes. -/
def earliest (a b c : ℝ) : ℕ → Times
  | 0 => (0, 0, 0)
  | n + 1 => downstream b c ((earliest a b c n).1 + a) (earliest a b c n)

/-- A feasible schedule respects all three servers and the within-stripe dependencies. -/
def Feasible (a b c : ℝ) (s : ℕ → Times) : Prop :=
  (0, 0, 0) ≤ s 0 ∧ ∀ n, (s n).1 + a ≤ (s (n + 1)).1 ∧
    max (s (n + 1)).1 (s n).2.1 + b ≤ (s (n + 1)).2.1 ∧
    max (s (n + 1)).2.1 (s n).2.2 + c ≤ (s (n + 1)).2.2

/-- The earliest recurrence attains the componentwise lower bound on all feasible schedules. -/
theorem three_stage_earliest_finish (a b c : ℝ) :
    Feasible a b c (earliest a b c) ∧ ∀ s, Feasible a b c s → ∀ n, earliest a b c n ≤ s n := by
  refine ⟨⟨le_rfl, fun _ => ⟨le_rfl, le_rfl, le_rfl⟩⟩, fun s hs n => ?_⟩
  induction n with
  | zero => exact hs.1
  | succ n ih =>
    obtain ⟨hp, hl, hf⟩ := hs.2 n
    have p := (add_le_add_left ih.1 a).trans hp
    have l := (add_le_add_left (max_le_max p ih.2.1) b).trans hl
    exact ⟨p, l, (add_le_add_left (max_le_max l ih.2.2) c).trans hf⟩

private theorem bottleneck_step (z u v : ℝ) (k : ℕ) :
    max (z + (k + 1) * u) (z + v + k * max u v) = z + (k + 1) * max u v := by
  rcases le_total u v with h | h
  · rw [max_eq_right h, max_eq_right (by nlinarith [mul_le_mul_of_nonneg_left h (Nat.cast_nonneg k)] :
      z + (k + 1) * u ≤ z + v + k * v)]
    ring
  · rw [max_eq_left h, max_eq_left (by linarith : z + v + k * u ≤ z + (k + 1) * u)]

/-- Exact finish times for the first stripe followed by `k` further uniform stripes. -/
theorem uniform_three_stage_makespan {a b c : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (k : ℕ) :
    earliest a b c (k + 1) =
      (((k : ℝ) + 1) * a, a + b + k * max a b, a + b + c + k * max (max a b) c) := by
  induction k with
  | zero => simp [earliest, downstream, max_eq_left ha, max_eq_left (add_nonneg ha hb)]
  | succ k ih =>
    rw [earliest, ih]
    simp only [downstream, Nat.cast_succ]
    rw [show ((k : ℝ) + 1) * a + a = a + (k + 1) * a by ring, bottleneck_step a a b k,
      show a + ((k : ℝ) + 1) * max a b + b = (a + b) + (k + 1) * max a b by ring,
      bottleneck_step (a + b) (max a b) c k]
    apply Prod.ext
    · dsimp; ring
    · apply Prod.ext
      · rfl
      · dsimp
        ring

/-- Makespan branch for a compute bottleneck. -/
def computeCost (D E α x : ℝ) := α + D + E / x

/-- Makespan branch for a link bottleneck. -/
def linkCost (B K α x : ℝ) := B + α * x + K / x

/-- Makespan extended to real stripe counts at least one. -/
def objective (A B C α x : ℝ) :=
  max (computeCost (max A C) (A + B + C - max A C) α x) (linkCost B (A + C) α x)

private theorem residual_nonneg {A B C : ℝ} (ha : 0 ≤ A) (hb : 0 ≤ B) (hc : 0 ≤ C) :
    0 ≤ A + B + C - max A C := by rcases max_cases A C with h | h <;> rw [h.1] <;> linarith

private theorem branch_diff (A B C α : ℝ) {x : ℝ} (hx : 0 < x) :
    computeCost (max A C) (A + B + C - max A C) α x - linkCost B (A + C) α x =
      ((x - 1) / x) * (max A C - (B + α * x)) := by
  unfold computeCost linkCost
  field_simp
  ring

private theorem branch_cases (A B C α : ℝ) {x : ℝ} (hx : 1 ≤ x) :
    (B + α * x ≤ max A C → objective A B C α x = computeCost (max A C) (A + B + C - max A C) α x) ∧
    (max A C ≤ B + α * x → objective A B C α x = linkCost B (A + C) α x) := by
  have h := branch_diff A B C α (by linarith : 0 < x)
  have hn : 0 ≤ (x - 1) / x := by positivity
  exact ⟨fun hb => max_eq_left (by linarith [mul_nonneg hn (sub_nonneg.mpr hb)]),
    fun hb => max_eq_right (by linarith [mul_nonpos_of_nonneg_of_nonpos hn (sub_nonpos.mpr hb)])⟩

private theorem link_diff (B K α : ℝ) {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    linkCost B K α y - linkCost B K α x = (y - x) * (α - K / (x * y)) := by
  unfold linkCost
  field_simp
  ring

private theorem cost_convex (B K α : ℝ) (hK : 0 ≤ K) :
    ConvexOn ℝ (Set.Ici 1) (linkCost B K α) := by
  apply convexOn_of_slope_mono_adjacent (convex_Ici _)
  intro x y z hx _ hxy hyz
  have px : 0 < x := lt_of_lt_of_le zero_lt_one hx
  have py := px.trans hxy
  have pz := py.trans hyz
  rw [link_diff B K α px py, link_diff B K α py pz, mul_div_cancel_left₀ _ (sub_ne_zero.mpr hxy.ne'),
    mul_div_cancel_left₀ _ (sub_ne_zero.mpr hyz.ne')]
  apply sub_le_sub_left
  exact div_le_div_of_nonneg_left hK (mul_pos px py) (by nlinarith [mul_lt_mul_of_pos_right (hxy.trans hyz) py])

/-- The uniform-service expression is the maximum of two convex branches. The active
branch changes when total link service crosses the slower compute stage. -/
theorem stripe_objective_branches_convex {A B C : ℝ} (ha : 0 ≤ A) (hb : 0 ≤ B) (hc : 0 ≤ C)
    (α : ℝ) {x : ℝ} (hx : 1 ≤ x) :
    let D := max A C
    let E := A + B + C - D
    let K := A + C
    let M := objective A B C α
    (A / x + (α + B / x) + C / x + (x - 1) * max (max (A / x) (α + B / x)) (C / x) = M x) ∧
    (B + α * x ≤ D → M x = computeCost D E α x) ∧ (D ≤ B + α * x → M x = linkCost B K α x) ∧
    computeCost D E α 1 = linkCost B K α 1 ∧ ConvexOn ℝ (Set.Ici 1) (computeCost D E α) ∧
    ConvexOn ℝ (Set.Ici 1) (linkCost B K α) ∧ ConvexOn ℝ (Set.Ici 1) M ∧
    ∀ n : ℕ, 1 ≤ n → 2 * M (n + 1) ≤ M n + M (n + 2) := by
  intro D E K M
  have px : 0 < x := by linarith
  obtain ⟨left, right⟩ := branch_cases A B C α hx
  have cv : ConvexOn ℝ (Set.Ici 1) (computeCost D E α) := by
    rw [show computeCost D E α = linkCost (α + D) E 0 by funext y; simp [computeCost, linkCost]]
    exact cost_convex (α + D) E 0 (residual_nonneg ha hb hc)
  have cl := cost_convex B K α (add_nonneg ha hc)
  have cm : ConvexOn ℝ (Set.Ici 1) M := cv.sup cl
  refine ⟨?_, left, right, by dsimp [D, E, K, computeCost, linkCost]; ring, cv, cl, cm, fun n hn => ?_⟩
  · have combine : max (max (A / x) (α + B / x)) (C / x) = max (D / x) ((B + α * x) / x) := by
      rw [max_right_comm, ← max_div_div_right px.le, add_div, mul_div_cancel_right₀ _ px.ne', add_comm α]
    rw [combine]
    rcases le_total (B + α * x) D with h | h
    · rw [max_eq_left (div_le_div_of_nonneg_right h px.le), show M x = _ from left h]
      dsimp [computeCost, D]
      field_simp
      ring
    · rw [max_eq_right (div_le_div_of_nonneg_right h px.le), show M x = _ from right h]
      dsimp [linkCost]
      field_simp
      ring
  · have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
    have hs := cm.slope_mono_adjacent (x := (n : ℝ)) (y := n + 1) (z := n + 2) hn'
      (by change 1 ≤ (n : ℝ) + 2; linarith) (by linarith) (by linarith)
    ring_nf at hs ⊢
    linarith

/-- Continuous minimizer used to bracket integer counts. -/
def optimum (A B C α : ℝ) := max 1 (max ((max A C - B) / α) (Real.sqrt ((A + C) / α)))

private theorem cost_monotonicity {A B C α : ℝ} (ha : 0 ≤ A) (hb : 0 ≤ B) (hc : 0 ≤ C)
    (hα : 0 < α) :
    AntitoneOn (objective A B C α) (Set.Icc 1 (optimum A B C α)) ∧
    MonotoneOn (objective A B C α) (Set.Ici (optimum A B C α)) := by
  let D := max A C
  let K := A + C
  let t := (D - B) / α
  let z := Real.sqrt (K / α)
  have kz : z ^ 2 = K / α := Real.sq_sqrt (div_nonneg (add_nonneg ha hc) hα.le)
  have eqK : z ^ 2 * α = K := (eq_div_iff hα.ne').mp kz
  have computeAnti {x y : ℝ} (px : 0 < x) (h : x ≤ y) :
      computeCost D (A + B + C - D) α y ≤ computeCost D (A + B + C - D) α x :=
    add_le_add_right (div_le_div_of_nonneg_left (residual_nonneg ha hb hc) px h) _
  have left {x : ℝ} (hx : 1 ≤ x) (h : x ≤ t) := (branch_cases A B C α hx).1
    (show B + α * x ≤ D by have := (le_div_iff₀ hα).mp h; linarith)
  have right {x : ℝ} (hx : 1 ≤ x) (h : t ≤ x) := (branch_cases A B C α hx).2
    (show D ≤ B + α * x by have := (div_le_iff₀ hα).mp h; linarith)
  constructor
  · intro x hx y hy hxy
    have px : 0 < x := zero_lt_one.trans_le hx.1
    have py := px.trans_le hxy
    have upper : y ≤ max 1 (max t z) := hy.2
    rcases le_max_iff.mp upper with h | h
    · have he := le_antisymm (hxy.trans h) hx.1
      have he' := le_antisymm h hy.1
      simp [he, he']
    rcases le_max_iff.mp h with ht | hz
    · rw [left hx.1 (hxy.trans ht), left hy.1 ht]
      exact computeAnti px hxy
    · apply max_le_max (computeAnti px hxy)
      have hs : x * y ≤ z ^ 2 := by rw [sq]; exact mul_le_mul (hxy.trans hz) hz py.le (py.le.trans hz)
      have bound : α ≤ K / (x * y) := (le_div_iff₀ (mul_pos px py)).mpr (by
        nlinarith [mul_le_mul_of_nonneg_right hs hα.le])
      linarith [link_diff B K α px py, mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr hxy)
        (sub_nonpos.mpr bound)]
  · intro x hx y _ hxy
    have hh : max 1 (max t z) ≤ x := hx
    obtain ⟨h1, ht, hz⟩ := (max_le_iff.mp hh).imp_right max_le_iff.mp
    have px := zero_lt_one.trans_le h1
    have py := px.trans_le hxy
    rw [right h1 ht, right (h1.trans hxy) (ht.trans hxy)]
    have hs : z ^ 2 ≤ x * y := by
      rw [sq]; exact mul_le_mul hz (hz.trans hxy) (Real.sqrt_nonneg _) px.le
    have bound : K / (x * y) ≤ α := (div_le_iff₀ (mul_pos px py)).mpr (by
      nlinarith [mul_le_mul_of_nonneg_right hs hα.le])
    linarith [link_diff B K α px py, mul_nonneg (sub_nonneg.mpr hxy) (sub_nonneg.mpr bound)]

/-- Clamp each side to the opposite endpoint if the feasible set lies entirely on one side. -/
def feasibleBracket (s : Finset ℕ) (hs : s.Nonempty) (z : ℝ) : ℕ × ℕ :=
  let l := s.filter fun k : ℕ => (k : ℝ) ≤ z
  let r := s.filter fun k : ℕ => z ≤ (k : ℝ)
  (if h : l.Nonempty then l.max' h else s.min' hs,
   if h : r.Nonempty then r.min' h else s.max' hs)

/-- The lower-cost floor or ceiling minimizes the objective. The neighbor test includes
all ties. The finite-set version also applies to equal-width divisors and capped counts. -/
theorem optimal_integer_stripe_count {A B C α : ℝ} (ha : 0 ≤ A) (hb : 0 ≤ B) (hc : 0 ≤ C)
    (hα : 0 < α) :
    let M := fun k : ℕ => objective A B C α k
    let z := optimum A B C α
    let pick := fun l h => if M l ≤ M h then l else h
    (1 ≤ pick ⌊z⌋₊ ⌈z⌉₊ ∧ ∀ k, 1 ≤ k → M (pick ⌊z⌋₊ ⌈z⌉₊) ≤ M k) ∧
    (∀ k, 1 ≤ k → ((∀ j, 1 ≤ j → M k ≤ M j) ↔
      (1 < k → M k ≤ M (k - 1)) ∧ M k ≤ M (k + 1))) ∧
    ∀ (s : Finset ℕ) (hs : s.Nonempty), (∀ k ∈ s, 1 ≤ k) →
      let b := feasibleBracket s hs z
      pick b.1 b.2 ∈ s ∧ ∀ k ∈ s, M (pick b.1 b.2) ≤ M k := by
  intro M z pick
  obtain ⟨anti, mono⟩ := cost_monotonicity ha hb hc hα
  have hz : 1 ≤ z := le_max_left ..
  have picked (l h : ℕ) : M (pick l h) = min (M l) (M h) := by simp [pick, min_def]; split <;> rfl
  have hl : 1 ≤ ⌊z⌋₊ := Nat.le_floor (by simpa using hz)
  have hh : 1 ≤ ⌈z⌉₊ := hl.trans (Nat.floor_le_ceil _)
  have left {k l : ℕ} (hk : 1 ≤ k) (h : k ≤ l) (hz' : (l : ℝ) ≤ z) : M l ≤ M k := by
    have hk' : (1 : ℝ) ≤ k := by exact_mod_cast hk
    have h' : (k : ℝ) ≤ l := by exact_mod_cast h
    exact anti ⟨hk', h'.trans hz'⟩ ⟨hk'.trans h', hz'⟩ h'
  have right {k l : ℕ} (h : l ≤ k) (hz' : z ≤ (l : ℝ)) : M l ≤ M k := by
    have h' : (l : ℝ) ≤ k := by exact_mod_cast h
    exact mono hz' (hz'.trans h') h'
  refine ⟨⟨by dsimp [pick]; split <;> assumption, fun k hk => ?_⟩, fun k hk => ?_, fun s hs pos => ?_⟩
  · rw [picked]
    rcases le_total (k : ℝ) z with h | h
    · exact (min_le_left ..).trans (left hk (Nat.le_floor h) (Nat.floor_le (by linarith)))
    · exact (min_le_right ..).trans (right (Nat.ceil_le.mpr h) (Nat.le_ceil _))
  · constructor
    · exact fun h => ⟨fun h' => h _ (by omega), h _ (by omega)⟩
    rintro ⟨hloc, hnext⟩ j hj
    have cv := (stripe_objective_branches_convex ha hb hc α (x := 1) le_rfl).2.2.2.2.2.2.1
    have slope {l m r : ℕ} (hl' : 1 ≤ l) (hlm : l < m) (hmr : m < r) :
        (M m - M l) / ((m : ℝ) - l) ≤ (M r - M m) / ((r : ℝ) - m) :=
      cv.slope_mono_adjacent (by exact_mod_cast hl' : (1 : ℝ) ≤ l)
        (by exact_mod_cast (hl'.trans (hlm.trans hmr).le) : (1 : ℝ) ≤ r)
        (by exact_mod_cast hlm) (by exact_mod_cast hmr)
    rcases lt_trichotomy j k with h | rfl | h
    · have u := hloc (by omega)
      rcases eq_or_lt_of_le (show j ≤ k - 1 by omega) with he | lt
      · simpa [he] using u
      · have ks : k - 1 < k := by omega
        have hs' := slope hj lt ks
        have p : (0 : ℝ) < (k - 1 : ℕ) - (j : ℝ) := sub_pos.mpr (by exact_mod_cast lt)
        have q : (0 : ℝ) < k - ((k - 1 : ℕ) : ℝ) := sub_pos.mpr (by exact_mod_cast ks)
        have := (div_le_iff₀ p).mp (hs'.trans (div_nonpos_of_nonpos_of_nonneg (by linarith) q.le))
        linarith
    · rfl
    · rcases eq_or_lt_of_le (show k + 1 ≤ j by omega) with he | lt
      · simpa [← he] using hnext
      · have hs' := slope hk (Nat.lt_succ_self k) lt
        have q : (0 : ℝ) < (j : ℝ) - ((k + 1 : ℕ) : ℝ) := sub_pos.mpr (by exact_mod_cast lt)
        have := (le_div_iff₀ q).mp ((div_nonneg (sub_nonneg.mpr hnext)
          (sub_nonneg.mpr (by exact_mod_cast (Nat.le_succ k)))).trans hs')
        linarith
  · let l := s.filter fun k : ℕ => (k : ℝ) ≤ z
    let r := s.filter fun k : ℕ => z ≤ (k : ℝ)
    let b := feasibleBracket s hs z
    have bl : b.1 ∈ s := by
      dsimp [b, feasibleBracket]; split
      · exact (mem_filter.mp (max'_mem _ _)).1
      · exact min'_mem _ _
    have br : b.2 ∈ s := by
      dsimp [b, feasibleBracket]; split
      · exact (mem_filter.mp (min'_mem _ _)).1
      · exact max'_mem _ _
    refine ⟨by change pick b.1 b.2 ∈ s; dsimp [pick]; split <;> assumption, fun k hk => ?_⟩
    rw [picked]
    rcases le_total (k : ℝ) z with h | h
    · have mem : k ∈ l := mem_filter.mpr ⟨hk, h⟩
      have ne : l.Nonempty := ⟨_, mem⟩
      apply (min_le_left ..).trans
      change M (if h : l.Nonempty then l.max' h else _) ≤ M k
      rw [dite_eq_left ne]
      exact left (pos k hk) (le_max' _ _ mem) (mem_filter.mp (max'_mem l ne)).2
    · have mem : k ∈ r := mem_filter.mpr ⟨hk, h⟩
      have ne : r.Nonempty := ⟨_, mem⟩
      apply (min_le_right ..).trans
      change M (if h : r.Nonempty then r.min' h else _) ≤ M k
      rw [dite_eq_left ne]
      exact right (min'_le _ _ mem) (mem_filter.mp (min'_mem r ne)).2

/-- The link branch has an exact forward difference, including its tie and eventual increase. -/
theorem startup_wall_exact {A B C α : ℝ} (hα : 0 < α) :
    let M := objective A B C α
    (∀ n : ℕ, 1 ≤ n → max A C ≤ B + α * n →
      M (n + 1) - M n = α - (A + C) / (n * (n + 1)) ∧
      (M n < M (n + 1) ↔ A + C < α * n * (n + 1)) ∧ (M n = M (n + 1) ↔ A + C = α * n * (n + 1))) ∧
    ∃ N : ℕ, ∀ n : ℕ, N ≤ n → M n < M (n + 1) := by
  intro M
  have step (n : ℕ) (hn : 1 ≤ n) (h : max A C ≤ B + α * n) := by
    have hx : (1 : ℝ) ≤ n := by exact_mod_cast hn
    have px := zero_lt_one.trans_le hx
    have py : (0 : ℝ) < n + 1 := by linarith
    have bound : max A C ≤ B + α * (n + 1) := by linarith
    have d : M (n + 1) - M n = α - (A + C) / (n * (n + 1)) := by
      dsimp only [M]
      rw [(branch_cases A B C α hx).2 h, (branch_cases A B C α (by linarith : (1 : ℝ) ≤ n + 1)).2 bound,
        link_diff B (A + C) α px py]
      ring
    have p := mul_pos px py
    exact And.intro d (And.intro
      (show M n < M (n + 1) ↔ A + C < α * n * (n + 1) by
        rw [← sub_pos, d, sub_pos, div_lt_iff₀ p, mul_assoc])
      (show M n = M (n + 1) ↔ A + C = α * n * (n + 1) by
        rw [eq_comm, ← sub_eq_zero, d, sub_eq_zero, eq_comm, div_eq_iff p.ne', mul_assoc]))
  refine ⟨step, ?_⟩
  obtain ⟨N, hN⟩ := exists_nat_gt (max 1 (max ((max A C - B) / α) ((A + C) / α)))
  refine ⟨N, fun n hn => ?_⟩
  have h := hN.trans_le (show (N : ℝ) ≤ n by exact_mod_cast hn)
  obtain ⟨h1, h2, h3⟩ := (max_lt_iff.mp h).imp_right max_lt_iff.mp
  have b := (div_lt_iff₀ hα).mp h2
  have k := (div_lt_iff₀ hα).mp h3
  apply (step n (by exact_mod_cast h1.le) (by linarith)).2.1.mpr
  nlinarith [mul_nonneg (mul_nonneg hα.le (Nat.cast_nonneg n)) (Nat.cast_nonneg n)]

/-! ## Slots retained through consumer completion -/

/-- Zero-based entry `k` records the finishes of stripe number `k+1`. On reuse the
publication waits until the old consumer finishes, plus the slot acquisition delay. -/
def buffered (a b c lag : ℝ) (Q : ℕ) : ℕ → Times
  | 0 => (a, a + b, a + b + c)
  | k + 1 =>
    let prev := buffered a b c lag Q k
    let p := if _ : 0 < Q ∧ Q ≤ k + 1 then
      max (prev.1 + a) ((buffered a b c lag Q (k + 1 - Q)).2.2 + lag) else prev.1 + a
    downstream b c p prev
termination_by k => k

private theorem unbounded_le_buffered {a b c : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (lag : ℝ)
    (Q k : ℕ) : earliest a b c (k + 1) ≤ buffered a b c lag Q k := by
  induction k with
  | zero => rw [uniform_three_stage_makespan ha hb]; simp [buffered]
  | succ k ih =>
    rw [earliest, buffered]
    have hp : (earliest a b c (k + 1)).1 + a ≤
        (if _ : 0 < Q ∧ Q ≤ k + 1 then max ((buffered a b c lag Q k).1 + a)
          ((buffered a b c lag Q (k + 1 - Q)).2.2 + lag) else (buffered a b c lag Q k).1 + a) := by
      split
      · exact (add_le_add_left ih.1 a).trans (le_max_left ..)
      · exact add_le_add_left ih.1 a
    have hl := add_le_add_left (max_le_max hp ih.2.1) b
    exact ⟨hp, hl, add_le_add_left (max_le_max hl ih.2.2) c⟩

/-- Every full group of slot reuses adds exactly the positive feedback excess. Setting
`lag = a` reserves before production; `lag = 0` reserves at publication. -/
theorem finite_buffer_makespan_exact {a b c : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (lag : ℝ)
    {Q : ℕ} (hQ : 0 < Q) (k : ℕ) :
    let m := max (max a b) c
    (buffered a b c lag Q k).2.2 = a + b + c + k * m + (k / Q : ℕ) * max 0 (lag + b + c - Q * m) := by
  intro m
  let δ := max 0 (lag + b + c - Q * m)
  let off := fun j : ℕ => (j : ℝ) * m + (j / Q : ℕ) * δ
  let T := buffered a b c lag Q
  have ma : a ≤ m := (le_max_left a b).trans (le_max_left ..)
  have mb : b ≤ m := (le_max_right a b).trans (le_max_left ..)
  have mc : c ≤ m := le_max_right ..
  have hδ : 0 ≤ δ := le_max_left ..
  have advance (j : ℕ) : off j + m ≤ off (j + 1) := by
    have leq : (j / Q : ℕ) ≤ (j + 1) / Q := Nat.div_le_div_right (Nat.le_succ j)
    have quot : ((j / Q : ℕ) : ℝ) ≤ (((j + 1) / Q : ℕ) : ℝ) := by exact_mod_cast leq
    have hh := mul_le_mul_of_nonneg_right quot hδ
    dsimp [off]
    push_cast
    linarith
  have feedback (j : ℕ) (bound : Q ≤ j) : off j = off (j - Q) + Q * m + δ := by
    have q : j / Q = (j - Q) / Q + 1 := by
      conv_lhs => rw [← Nat.sub_add_cancel bound]
      exact Nat.add_div_right _ hQ
    simp only [off, q, Nat.cast_add, Nat.cast_one, Nat.cast_sub bound]
    ring
  have all (j : ℕ) : (T j).1 ≤ a + off j ∧ (T j).2.1 ≤ a + b + off j ∧ (T j).2.2 = a + b + c + off j := by
    induction j using Nat.strong_induction_on with
    | h j ih =>
      cases j with
      | zero => simp [T, buffered, off]
      | succ k =>
        obtain ⟨p, l, f⟩ := ih k (by omega)
        have adv := advance k
        let next := if _ : 0 < Q ∧ Q ≤ k + 1 then max ((T k).1 + a) ((T (k + 1 - Q)).2.2 + lag) else (T k).1 + a
        have eqn : T (k + 1) = downstream b c next (T k) := by rw [show T (k + 1) = _ from buffered.eq_2 ..]
        have hp : next ≤ a + off (k + 1) := by
          dsimp only [next]
          split
          · rename_i bound
            have prev := (ih (k + 1 - Q) (by omega)).2.2
            have fb := feedback _ bound.2
            have gain : lag + b + c - Q * m ≤ δ := le_max_right ..
            exact max_le (by linarith) (by linarith)
          · linarith
        let link := max next (T k).2.1 + b
        have hl : link ≤ a + b + off (k + 1) := by
          dsimp [link]; rw [max_add]; exact max_le (by linarith) (by linarith)
        have hf : max link (T k).2.2 + c ≤ a + b + c + off (k + 1) := by
          rw [max_add]; exact max_le (by linarith) (by linarith)
        refine ⟨eqn ▸ hp, eqn ▸ hl, le_antisymm (eqn ▸ hf) ?_⟩
        have base := (unbounded_le_buffered (c := c) ha hb lag Q (k + 1)).2.2
        rw [uniform_three_stage_makespan ha hb] at base
        change a + b + c + ((k + 1 : ℕ) : ℝ) * m ≤ (T (k + 1)).2.2 at base
        by_cases reuse : Q ≤ k + 1
        · by_cases slow : 0 < lag + b + c - Q * m
          · have eqδ : δ = lag + b + c - Q * m := max_eq_right slow.le
            have prev := (ih (k + 1 - Q) (by omega)).2.2
            have nx : (T (k + 1 - Q)).2.2 + lag ≤ next := by
              dsimp [next]; rw [ite_eq_left ⟨hQ, reuse⟩]; exact le_max_right ..
            rw [eqn]
            change _ ≤ max link (T k).2.2 + c
            have hlink : next + b ≤ link := add_le_add_left (le_max_left ..) b
            linarith [le_max_left link (T k).2.2, feedback _ reuse]
          · have eqδ : δ = 0 := max_eq_left (le_of_not_gt slow)
            simpa [off, eqδ] using base
        · simpa [off, Nat.div_eq_of_lt (lt_of_not_ge reuse)] using base
  have := (all k).2.2
  simpa only [T, off, δ, add_assoc] using this

/-- Exact strict penalty, the producer-bottleneck ceiling test for publication-time slots,
and the two slot-lifetime counterexamples. -/
theorem finite_buffer_penalty_iff {a b c : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (lag : ℝ)
    {Q : ℕ} (hQ : 0 < Q) (k : ℕ) :
    let m := max (max a b) c
    let late := fun d => (earliest a b c (k + 1)).2.2 < (buffered a b c d Q k).2.2
    (late lag ↔ Q < k + 1 ∧ Q * m < lag + b + c) ∧
    (a = m → 0 < a → Q < k + 1 → (late 0 ↔ Q < ⌈(b + c) / a⌉₊)) ∧
    (2 < ⌈((4 + 1) / 1 : ℝ)⌉₊ ∧ (earliest 1 4 1 8).2.2 = 34 ∧
      (buffered 1 4 1 1 2 7).2.2 = 34 ∧ (buffered 1 4 1 0 2 7).2.2 = 34 ∧
      (buffered 1 4 1 1 1 7).2.2 = 48 ∧ (buffered 1 4 1 0 1 7).2.2 = 41) := by
  intro m late
  have test (d : ℝ) : late d ↔ Q < k + 1 ∧ Q * m < d + b + c := by
    dsimp only [late]
    rw [finite_buffer_makespan_exact ha hb d hQ, uniform_three_stage_makespan ha hb]
    rw [lt_add_iff_pos_right, mul_pos_iff,
      Nat.cast_pos, Nat.div_pos_iff, lt_max_iff]
    simp [hQ, m, sub_pos]
  refine ⟨test lag, fun he hp hr => ?_, ?_⟩
  · rw [test, and_iff_right hr, ← he, Nat.lt_ceil, lt_div_iff₀ hp, zero_add]
  · norm_num [buffered, earliest, downstream]

/-! ## Independent expert branches and the tensor-parallel barrier -/

/-- Receive one finished branch into its designated slot. -/
def storeBranch (slots : Option W × Option A) : W ⊕ A → Option W × Option A
  | .inl w => (some w, slots.2)
  | .inr a => (slots.1, some a)

/-- The weighted join can publish after both logical operands are present. -/
def joinBranches (join : W → A → W) (slots : Option W × Option A) : Option W :=
  slots.1.bind fun w => slots.2.map (join w)

/-- Evaluate each branch in its logical operand slot before the ordered join. Both arrival
orders give the serial word, and their overlap saves the shorter branch duration. -/
theorem shared_routed_join_exact (shared : X → W) (routed : Y → A) (join : W → A → W)
    (x : X) (y : Y) (S R J : ℝ) :
    let serial := join (shared x) (routed y)
    let arrivals : List (W ⊕ A) := if S ≤ R then [.inl (shared x), .inr (routed y)]
      else [.inr (routed y), .inl (shared x)]
    let tPar := max S R + J
    let tSer := S + R + J
    joinBranches join (arrivals.foldl storeBranch (none, none)) = some serial ∧
      IsLeast {t : ℝ | S + J ≤ t ∧ R + J ≤ t} tPar ∧ tSer - tPar = min S R := by
  refine ⟨?_, ⟨⟨add_le_add_left (le_max_left ..) _, add_le_add_left (le_max_right ..) _⟩,
    fun t ht => by rw [max_add, max_le_iff]; exact ht⟩, ?_⟩
  · split <;> rfl
  · rcases le_total S R with h | h <;> simp [h]

/-- Decreasing a nonmaximal rank's service time preserves the rendezvous time. -/
theorem nonstraggler_barrier_invariant (t : Fin (P + 1) → ℝ) (r : Fin (P + 1)) {u : ℝ}
    (hu : u ≤ t r) (h : t r < univ.sup' univ_nonempty t) :
    univ.sup' univ_nonempty (Function.update t r u) = univ.sup' univ_nonempty t := by
  obtain ⟨j, hj, he⟩ := exists_mem_eq_sup' univ_nonempty t
  have ne : j ≠ r := by intro eq; subst j; linarith
  apply le_antisymm
  · apply sup'_le
    intro i hi
    by_cases eq : i = r
    · simpa [eq] using hu.trans h.le
    · simpa only [Function.update_of_ne eq] using (le_sup' t hi)
  · rw [he]
    simpa only [Function.update_of_ne ne] using le_sup' (Function.update t r u) hj

/-! ## Packet framing, independent request prefixes and vocabulary placement -/

/-- Precision decision size for the entire logical operation. -/
def decision (e H : ℕ) := if H = 0 ∨ e ≤ H ∨ e % H ≠ 0 then e else H

/-- A complete nonempty collection of rows selects its logical width; an empty bank selects zero. -/
theorem decision_elements_complete_rows {H : ℕ} (hH : 0 < H) :
    decision 0 H = 0 ∧ ∀ m : ℕ, 1 ≤ m → decision (m * H) H = H := by
  refine ⟨by simp [decision], fun m hm => ?_⟩
  have hle : H ≤ m * H := by simpa using Nat.mul_le_mul_right H hm
  by_cases le : m * H ≤ H
  · simp [decision, le_antisymm le hle]
  · simp [decision, hH.ne', le]

/-- Little-endian packing in base `b`, with one digit per word. -/
def pack {b : ℕ} : List (Fin b) → ℕ
  | [] => 0
  | w :: ws => w.val + b * pack ws

/-- Project a base-`b` digit from a packed integer. -/
def lane (b : ℕ) (packet : ℕ) : ℕ → ℕ
  | 0 => packet % b
  | j + 1 => lane b (packet / b) j

private theorem unpack {b : ℕ} (ws : List (Fin b)) (j : ℕ) (hj : j < ws.length) :
    lane b (pack ws) j = ws[j].val := by
  induction ws generalizing j with
  | nil => simp at hj
  | cons w ws ih =>
    cases j with
    | zero => simp [pack, lane, Nat.mod_eq_of_lt w.isLt]
    | succ j =>
      have hb := Nat.zero_lt_of_lt w.isLt
      simp [pack, lane, Nat.add_mul_div_left _ _ hb, Nat.div_eq_of_lt w.isLt, ih j (by simpa using hj)]

/-- A stored 32-bit word as an unsigned bit pattern. -/
abbrev Word32 := Fin (2 ^ 32)

/-- Unused lanes in a short packet are zero-filled. -/
def maskedPacket {b n : ℕ} [NeZero b] (liveLanes : ℕ) (w : Fin n → Fin b) :=
  pack (List.ofFn fun j => if j.val < liveLanes then w j else 0)

private theorem masked_lane {b n : ℕ} [NeZero b] (m : ℕ) (w : Fin n → Fin b)
    (j : Fin n) (hj : j.val < m) : lane b (maskedPacket m w) j = (w j).val := by
  unfold maskedPacket
  rw [unpack _ _ (by simp)]
  simp [hj]

/-- LL64 recovers both fields; four 32-bit lanes and paired 16-bit lanes round-trip
at every valid index, including the last partially filled packet. -/
theorem packet_lane_roundtrip (g w : Word32) (m : ℕ) :
    let ll := g.val * 2 ^ 32 + w.val
    (ll / 2 ^ 32, ll%2 ^ 32) = (g.val, w.val) ∧
    (∀ (ws : Fin 4 → Word32) (j : Fin 4), j.val < m → lane (2 ^ 32) (maskedPacket m ws) j = ws j) ∧
    (∀ (ws : Fin 2 → Fin (2 ^ 16)) (j : Fin 2), j.val < m → lane (2 ^ 16) (maskedPacket m ws) j = ws j) := by
  refine ⟨?_, masked_lane m, masked_lane m⟩
  rw [Nat.mul_comm, Nat.mul_add_div (by decide), Nat.mul_add_mod,
    Nat.div_eq_of_lt w.isLt, Nat.mod_eq_of_lt w.isLt, Nat.add_zero]

/-- Supported peer publication and gather paths. -/
inductive Path | ll64 | bulk128 | directPush | gatherFold
  deriving DecidableEq

/-- Read the successfully acquired packet at a logical row coordinate. The bulk path masks
the tail relative to the current packet's start. Direct and gather read logical rank storage. -/
def readPath (path : Path) (tag : Word32) (H : ℕ) (words : ℕ → Word32) (j : ℕ) : Word32 :=
  match path with
  | .ll64 => ⟨(tag.val * 2 ^ 32 + (words j).val) % 2 ^ 32, Nat.mod_lt _ (by decide)⟩
  | .bulk128 =>
    let start := 4 * (j / 4)
    let data := maskedPacket (H - start) (fun l : Fin 4 => words (start + l.val))
    Fin.ofNat (2 ^ 32) (lane (2 ^ 32) data (j%4))
  | .directPush | .gatherFold => words j

private theorem read_word (path : Path) (tag : Word32) (H : ℕ) (words : ℕ → Word32)
    (j : Fin H) : readPath path tag H words j = words j := by
  cases path with
  | directPush | gatherFold => rfl
  | ll64 => exact Fin.ext (congrArg Prod.snd (packet_lane_roundtrip tag (words j) 0).1)
  | bulk128 =>
    let l : Fin 4 := ⟨j.val%4, Nat.mod_lt _ (by decide)⟩
    have coord : 4 * (j.val / 4) + l.val = j.val := Nat.div_add_mod _ _
    have ok : l.val < H - 4 * (j.val / 4) := by have := j.isLt; omega
    change Fin.ofNat _ (lane _ (maskedPacket _ _) l.val) = _
    rw [masked_lane _ _ l ok]
    simp [coord]

/-- Changing the participant-agreed transport selector preserves every acquired operand
and the final converted rank-ordered word. The selector may inspect the live extent. -/
theorem canonical_transport_switch_exact {H : ℕ} (π : Policy Word32 A) (select : ℕ → Path)
    (extent : ℕ) (tag : Word32) (words : Fin (P + 1) → ℕ → Word32) :
    let received := fun r (j : Fin H) => readPath (select extent) tag H (words r) j
    let source := fun r (j : Fin H) => words r j
    received = source ∧ reference π received = reference π source := by
  intro received source
  have h : received = source := funext fun r => funext (read_word _ _ _ (words r))
  exact ⟨h, congrArg (reference π) h⟩

/-- One request bank. Its row index starts at its own origin, even when its prefix is empty. -/
structure Bank (P H : ℕ) where
  /-- Physical rows reserved in this bank. -/
  capacity : ℕ
  /-- Current live prefix, measured from the bank origin. -/
  count : ℕ
  fits : count ≤ capacity
  /-- Input words indexed by physical row, logical rank and row coordinate. -/
  words : Fin capacity → Fin (P + 1) → ℕ → Word32
  /-- Destination contents immediately before this call. -/
  old : Fin capacity → Fin H → Word32

/-- Apply the agreed selector to this bank, preserving all inactive destination rows. -/
def bankOutput {H : ℕ} (policy : ℕ → Policy Word32 A) (select : ℕ → Path) (tag : Word32)
    (bank : Bank P H) (i : Fin bank.capacity) : Fin H → Word32 :=
  if i.val < bank.count then
    reference (policy (decision (bank.count * H) H))
      (fun r j => readPath (select bank.count) tag H (bank.words i r) j.val)
  else bank.old i

/-- In the multi-request contract, every active row agrees with its singleton call and
inactive words are framed. Retained rows may be compared across arbitrary bank families,
including relabelings, independent counts, and different transport selections. -/
theorem request_bank_refines_singleton {H : ℕ} (hH : 0 < H) (policy : ℕ → Policy Word32 A)
    (select : ℕ → Path) (tag : Word32) {ι κ : Type*} (banks : ι → Bank P H) :
    let singleton := fun (w : Fin (P + 1) → ℕ → Word32) =>
      reference (policy H) (fun r (j : Fin H) => w r j)
    (∀ k (i : Fin (banks k).capacity), bankOutput policy select tag (banks k) i =
      if i.val < (banks k).count then singleton ((banks k).words i) else (banks k).old i) ∧
    ∀ (other : κ → Bank P H) (select' : ℕ → Path) (tag' : Word32) k l
      (i : Fin (banks k).capacity) (j : Fin (other l).capacity), i.val < (banks k).count →
      j.val < (other l).count → (banks k).words i = (other l).words j →
      bankOutput policy select tag (banks k) i = bankOutput policy select' tag' (other l) j := by
  intro singleton
  have row (b : Bank P H) (i : Fin b.capacity) (s : ℕ → Path) (g : Word32) :
      bankOutput policy s g b i = if i.val < b.count then singleton (b.words i) else b.old i := by
    by_cases h : i.val < b.count
    · simp only [bankOutput, ite_eq_left h, (decision_elements_complete_rows hH).2 b.count (by omega)]
      exact (canonical_transport_switch_exact (H := H) (policy H) s b.count g (b.words i)).2
    · simp [bankOutput, h]
  refine ⟨fun k i => row _ i _ _, fun other s g k l i j hi hj he => ?_⟩
  rw [row, row, ite_eq_left hi, ite_eq_left hj, he]

/-- Flatten the destination row and the pair of shard owner and local column. -/
def destAddr {C P w : ℕ} (i : Fin C) (r : Fin P) (j : Fin w) : Fin (C * (P * w)) :=
  finProdFinEquiv (i, finProdFinEquiv (r, j))

/-- Flatten a rank-major staging buffer with physical capacity as its row stride. -/
def scratchAddr {C P w : ℕ} (i : Fin C) (r : Fin P) (j : Fin w) : Fin ((P * C) * w) :=
  finProdFinEquiv (finProdFinEquiv (r, i), j)

/-- Place shard words in the complete destination, using the bank's live write bound. -/
def place {C P w : ℕ} (m : ℕ) (old : Fin (C * (P * w)) → W)
    (source : Fin C → Fin P → Fin w → W) (d : Fin (C * (P * w))) : W :=
  let (i, col) := finProdFinEquiv.symm d
  let (r, j) := finProdFinEquiv.symm col
  if i.val < m then source i r j else old d

/-- Direct placement and assembly from capacity-strided scratch agree on the entire array.
The destination column decodes by quotient and remainder, including ragged live prefixes. -/
theorem direct_vocab_placement_exact {C P w : ℕ} (m : Fin (C + 1))
    (old : Fin (C * (P * w)) → W) (src : Fin C → Fin P → Fin w → W) :
    let scratch := fun a : Fin ((P * C) * w) =>
      let (ri, j) := finProdFinEquiv.symm a
      let (r, i) := finProdFinEquiv.symm ri
      src i r j
    let staged := place m old (fun i r j => scratch (scratchAddr i r j))
    let direct := place m old src
    staged = direct ∧ ∀ i r j,
      (scratchAddr i r j).val = (r.val * C + i.val) * w + j.val ∧
      (destAddr i r j).val = i.val * (P * w) + r.val * w + j.val ∧
      ((r.val * w + j.val) / w, (r.val * w + j.val)%w) = (r.val, j.val) ∧
      direct (destAddr i r j) = if i.val < m.val then src i r j else old (destAddr i r j) := by
  intro scratch staged direct
  refine ⟨?_, fun i r j => ?_⟩
  · change place _ _ _ = place _ _ _
    congr 1
    funext i r j
    simp only [scratch, scratchAddr, Equiv.symm_apply_apply]
  · have hw := Nat.zero_lt_of_lt j.isLt
    refine ⟨?_, ?_, ?_, ?_⟩
    · change j.val + w * (i.val + C * r.val) = _
      ring
    · change (j.val + w * r.val) + (P * w) * i.val = _
      ring
    · rw [Nat.mul_comm r.val, Nat.mul_add_div hw, Nat.mul_add_mod, Nat.div_eq_of_lt j.isLt,
        Nat.mod_eq_of_lt j.isLt, Nat.add_zero]
    · simp [direct, place, destAddr]

/-- Logical traffic saved per receiver is one staging write and one read per live word
whenever the physical row count selects staging. MB is decimal. -/
theorem direct_vocab_copy_bytes_exact (C m V bytes : ℕ) :
    let payload := m * V * bytes
    (if 1 < C then payload + payload else 0) = (if 1 < C then 1 else 0) * 2 * m * V * bytes ∧
    (∀ m : ℕ, (if 1 < (1 : ℕ) then 2 * m * V * bytes else 0) = 0) ∧
    2 * 1 * 248320 * 4 = (1986560 : ℕ) ∧ (1986560 / 1000000 : ℝ) = 1.986560 ∧
    2 * 8 * 248320 * 4 = (15892480 : ℕ) := by
  dsimp only
  split <;> norm_num
  ring

/-! ## Counterexamples and last-stripe dependencies -/

/-- Sixteen equal nonempty stripes on a width-sixteen row more than quadruple makespan. -/
theorem sixteen_stripes_startup_blowup :
    (∀ n : ℕ, 1 ≤ n → objective 1 1 1 1 n = 1 + n + 2 / (n : ℝ)) ∧
    objective 1 1 1 1 1 = 4 ∧ objective 1 1 1 1 16 = 137 / 8 ∧
    (137 / 8 : ℝ) = 17.125 ∧ ∀ s : Fin 16, cut 16 16 (s + 1 : ℕ) - cut 16 16 s = 1 := by
  refine ⟨fun n hn => ?_, by norm_num [objective, computeCost, linkCost],
    by norm_num [objective, computeCost, linkCost], by norm_num, fun s => ?_⟩
  · have h : (1 : ℝ) ≤ n := by exact_mod_cast hn
    rw [(branch_cases 1 1 1 1 h).2 (by simp)]
    norm_num [linkCost]
  · simp [cut]

/-- Device state is (worker resident, compute published). Compute launches cooperatively
and a resident worker holds its reservation until it observes publication. -/
inductive CoopStep (S r : ℕ) : Bool × Bool → Bool × Bool → Prop
  | launchWorker (p : Bool) (h : r ≤ S) : CoopStep S r (false, p) (true, p)
  | compute (w : Bool) (h : S ≤ S - (if w then r else 0)) : CoopStep S r (w, false) (w, true)
  | release : CoopStep S r (true, true) (false, true)

/-- Launching the communication worker first reaches an unfinished state with no transition. -/
theorem cooperative_full_residency_stall {S r : ℕ} (hr : 0 < r) (hS : r ≤ S) :
    CoopStep S r (false, false) (true, false) ∧ ¬ ∃ next, CoopStep S r (true, false) next := by
  refine ⟨.launchWorker _ hS, ?_⟩
  rintro ⟨_, step⟩
  cases step with
  | compute _ h => simp only [ite_true] at h; omega

/-- With proportional ordinary-grid service, the exposed reservation cost must be
compared with the actual hidden link time. -/
theorem reservation_slowdown_iff {S r : ℝ} (h : r < S) (A L hidden : ℝ) :
    let scaled := A * S / (S - r)
    scaled - A = A * r / (S - r) ∧ (A + L < scaled + L - hidden ↔ hidden < A * r / (S - r)) ∧
    (12 + 4 : ℝ) = 16 ∧ 12 * 8 / (8 - 2) + 4 - (3 : ℝ) = 17 := by
  intro scaled
  have diff : scaled - A = A * r / (S - r) := by dsimp [scaled]; field_simp [(sub_pos.mpr h).ne']; ring
  exact ⟨diff, by rw [← diff]; constructor <;> intro hh <;> linarith, by norm_num, by norm_num⟩

/-- Diagnostic arithmetic for the witness in units of 2⁻¹¹. In the binade [1,2) an FP16
ulp is two units and an FP32 ulp is 1/4096 unit. The second rank contributes positive zero. -/
def diagnosticPolicy (elements : ℕ) : Policy ℕ ℕ where
  seed n := if 4096 ≤ elements then 2 * DistributedSamplingAndVocabBounds.roundRatio n 2 else n
  add := Nat.add
  finish n := if n = 0 then 0 else 0x3f800000 + (n - 2048) * 4096

/-- A configurable aggregate precision threshold changes a retained row's FP32 bits.
Freezing the complete-row decision gives the same word in both batches. -/
theorem aggregate_precision_breaks_batch_invariance :
    let operands := fun (r : Fin 2) (row : ℕ) => if r = 0 ∧ row = 0 then 2049 else 0
    let word := fun e => reference (diagnosticPolicy e) operands
    (2049 / 2048 : ℝ) = 1 + 1 / 2 ^ 11 ∧ DistributedSamplingAndVocabBounds.roundRatio 2049 2 = 1024 ∧
    2560 < (4096 : ℕ) ∧ (4096 : ℕ) ≤ 8 * 2560 ∧
    word 2560 0 = 0x3f801000 ∧ word (8 * 2560) 0 = 0x3f800000 ∧
    word 2560 0 ≠ word (8 * 2560) 0 ∧ (∀ row, 0 < row → word (8 * 2560) row = 0) ∧
    word (decision 2560 2560) = word (decision (8 * 2560) 2560) := by
  intro operands word
  refine ⟨by norm_num, by decide, by decide, by decide, by decide, by decide, by decide, ?_, rfl⟩
  intro row hr
  have ne : row ≠ 0 := Nat.ne_of_gt hr
  simp [word, operands, reference, foldRanks, List.finRange_succ, Policy.step, diagnosticPolicy,
    ne, DistributedSamplingAndVocabBounds.roundRatio]

private theorem indistinguishable (obs : X → Y) (f : X → W) {x y : X}
    (same : obs x = obs y) (diff : f x ≠ f y) : ¬ ∃ g : Y → W, ∀ z, g (obs z) = f z := by
  rintro ⟨g, hg⟩
  exact diff ((hg x).symm.trans ((congrArg g same).trans (hg y)))

/-- Indistinguishable completions rule out exact publication. If each still-pending
stripe admits such a pair, every correct fixed publication time bounds the latest readiness. -/
theorem unseen_coordinate_precludes_publication (obs : X → Y) (f : X → W) {x y : X}
    (same : obs x = obs y) (diff : f x ≠ f y) :
    (¬ ∃ g : Y → W, ∀ z, g (obs z) = f z) ∧
    ∀ (ready : Fin (N + 1) → ℝ) (time : ℝ) (visible : X → Y),
      (∀ s, time < ready s → ∃ a b, visible a = visible b ∧ f a ≠ f b) →
      (∃ g : Y → W, ∀ z, g (visible z) = f z) → univ.sup' univ_nonempty ready ≤ time := by
  refine ⟨indistinguishable obs f same diff, fun ready time visible witnesses exactAt => ?_⟩
  apply sup'_le
  intro s _
  by_contra! late
  obtain ⟨a, b, eq, ne⟩ := witnesses s late
  exact indistinguishable visible f eq ne exactAt

/-- Unit-gain RMS normalization at one output coordinate. -/
def rms {H : ℕ} (ε : ℝ) (i : Fin H) (x : Fin H → ℝ) :=
  x i / Real.sqrt ((∑ k, x k ^ 2) / H + ε)

/-- Whole-row softmax at one output coordinate. -/
def softmax {H : ℕ} (i : Fin H) (x : Fin H → ℝ) :=
  Real.exp (x i) / ∑ k, Real.exp (x k)

/-- Altering one missing coordinate changes both outputs at an already observed coordinate.
The four closed forms certify that neither output can be published from these observations. -/
theorem rmsnorm_softmax_last_stripe {H : ℕ} (hH : 2 ≤ H) {ε : ℝ} (hε : 0 < ε)
    (U : Set (Fin H)) (i j : Fin H) (hi : i ∈ U) (hj : j ∉ U) :
    let x := fun _ : Fin H => (1 : ℝ)
    let y := Function.update x j 2
    let obs := fun row : Fin H → ℝ => row ∘ (Subtype.val : U → Fin H)
    obs x = obs y ∧ rms ε i x = 1 / Real.sqrt (1 + ε) ∧ rms ε i y = 1 / Real.sqrt (1 + 3 / H + ε) ∧
    rms ε i y < rms ε i x ∧ softmax i x = 1 / H ∧ softmax i y = 1 / (H - 1 + Real.exp 1) ∧
    softmax i y < softmax i x ∧ (¬ ∃ g : (U → ℝ) → ℝ, ∀ z, g (obs z) = rms ε i z) ∧
      (¬ ∃ g : (U → ℝ) → ℝ, ∀ z, g (obs z) = softmax i z) := by
  intro x y obs
  have pH : (0 : ℝ) < H := by exact_mod_cast (show 0 < H by omega)
  have obsEq : obs x = obs y := by
    funext k
    have ne : k.val ≠ j := fun he => hj (he ▸ k.property)
    exact (Function.update_of_ne ne (2 : ℝ) x).symm
  have ne : i ≠ j := fun he => hj (he ▸ hi)
  have yi : y i = 1 := Function.update_of_ne ne 2 x
  have total (g : ℝ → ℝ) : (∑ k, g (y k)) = g 2 + ((H : ℝ) - 1) * g 1 := by
    have eqn : (fun k => g (y k)) = Function.update (fun _ => g 1) j (g 2) := by
      funext k
      by_cases eq : k = j <;> simp [y, x, eq, Function.update_of_ne]
    rw [eqn, sum_update_of_mem (mem_univ j)]
    simp [Finset.card_sdiff_of_subset (subset_univ _), Nat.cast_sub (show 1 ≤ H by omega)]
  have rx : rms ε i x = 1 / Real.sqrt (1 + ε) := by simp [rms, x, pH.ne']
  have ry : rms ε i y = 1 / Real.sqrt (1 + 3 / H + ε) := by
    rw [rms, yi, total (· ^ 2)]
    congr 3
    field_simp
    ring
  have dr : rms ε i y < rms ε i x := by
    rw [ry, rx]
    apply one_div_lt_one_div_of_lt (Real.sqrt_pos.mpr (by linarith))
    apply Real.sqrt_lt_sqrt (by linarith)
    linarith [div_pos (by norm_num : (0 : ℝ)<3) pH]
  have pe := Real.exp_pos (1 : ℝ)
  have ex := Real.one_lt_exp_iff.mpr (zero_lt_one : (0 : ℝ)<1)
  have sx : softmax i x = 1 / H := by simp [softmax, x]; field_simp
  have sy : softmax i y = 1 / (H - 1 + Real.exp 1) := by
    rw [softmax, yi, total Real.exp, show (2 : ℝ) = 1 + 1 by norm_num, Real.exp_add]
    have denom : 0 < (H : ℝ) - 1 + Real.exp 1 := by linarith
    rw [show Real.exp 1 * Real.exp 1 + ((H : ℝ) - 1) * Real.exp 1 =
      ((H : ℝ) - 1 + Real.exp 1) * Real.exp 1 by ring]
    field_simp
  have ds : softmax i y < softmax i x := by
    rw [sy, sx]
    exact one_div_lt_one_div_of_lt pH (by linarith)
  exact ⟨obsEq, rx, ry, dr, sx, sy, ds, (unseen_coordinate_precludes_publication (N := 0)
    obs (rms ε i) obsEq dr.ne').1, (unseen_coordinate_precludes_publication (N := 0)
    obs (softmax i) obsEq ds.ne').1⟩

end

end MLResearch.StripeCollectiveOverlapAndPeer
