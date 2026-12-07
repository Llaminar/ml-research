/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Algebra.Order.Floor.Div
import MLResearch.StripeCollectiveOverlapAndPeer

/-!
# MI50 SDMA microbatches and split barriers

Rows, chunks, rank banks and causal caches carry exact word values. A finite event graph
separates ordered operand ports from distinct readiness notifications. Timing models use
independent FIFO compute and copy servers and charge receiver work at its actual stage.
All service, residency, visibility and physical fetch assumptions are explicit model inputs.
-/

namespace MLResearch.MI50SDMAMicrobatchAndBarriers

open Finset
open MLResearch.StripeCollectiveOverlapAndPeer

noncomputable section

variable {C L : ℕ} {W A S X Y E : Type*}

/-- Consecutive positive-length fragments covering the live rows. -/
structure Partition (C L : ℕ) where
  /-- Number of live rows in each fragment. -/
  len : Fin C → ℕ
  positive : ∀ c, 0 < len c
  total : ∑ c, len c = L

/-- Absolute start of a fragment. -/
def Partition.start (p : Partition C L) (c : Fin C) : ℕ :=
  ∑ i : Fin c.val, p.len (Fin.castLE c.isLt.le i)

/-- Concatenate local row coordinates in fragment order. -/
def Partition.rows (p : Partition C L) : (Σ c, Fin (p.len c)) ≃ Fin L :=
  finSigmaFinEquiv.trans (finCongr p.total)

/-- The row equivalence has the prefix-sum formula, the stated half-open image,
and a left inverse on every row tensor. -/
theorem sequence_partition_reindex (p : Partition C L) :
    (∀ c k, (p.rows ⟨c, k⟩).val = p.start c + k.val) ∧
    (∀ c (r : Fin L), (∃ k, p.rows ⟨c, k⟩ = r) ↔
      p.start c ≤ r.val ∧ r.val < p.start c + p.len c) ∧
    ∀ x : Fin L → W, (x ∘ p.rows) ∘ p.rows.symm = x := by
  have formula (c : Fin C) (k : Fin (p.len c)) :
      (p.rows ⟨c, k⟩).val = p.start c + k.val := finSigmaFinEquiv_apply _
  refine ⟨formula, fun c r => ⟨?_, ?_⟩, fun x => funext fun r => by simp⟩
  · rintro ⟨k, rfl⟩
    rw [formula]
    exact ⟨Nat.le_add_right _ _, Nat.add_lt_add_left k.isLt _⟩
  · rintro ⟨lo, hi⟩
    exact ⟨⟨r.val - p.start c, by omega⟩, Fin.ext (by rw [formula]; dsimp; omega)⟩

/-- A word expression retains operand order and the exact operation at each node. -/
inductive Program (I W : Type*)
  | input (i : I)
  | constant (word : W)
  | binary (op : W → W → W) (left right : Program I W)

/-- Evaluate the frozen instruction tree with the supplied row operands. -/
def Program.run {I : Type*} (env : I → W) : Program I W → W
  | .input i => env i
  | .constant w => w
  | .binary op l r => op (l.run env) (r.run env)

/-- Restricting a frozen per-row program preserves every output port, including sidebands. -/
theorem frozen_row_program_restrict {I O : Type*} (p : Partition C L)
    (prog : Fin L → O → Program I W) (env : Fin L → I → W)
    (localEnv : (c : Fin C) → Fin (p.len c) → I → W)
    (same : ∀ c k i, localEnv c k i = env (p.rows ⟨c, k⟩) i) (c k o) :
    (prog (p.rows ⟨c, k⟩) o).run (localEnv c k) =
      (prog (p.rows ⟨c, k⟩) o).run (env (p.rows ⟨c, k⟩)) := by
  rw [show localEnv c k = env (p.rows ⟨c, k⟩) from funext (same c k)]

/-- The four acquired banks are indexed by logical rank. Every completed fold, assembled
through the row equivalence, agrees with the full ordered reduction at every column. -/
theorem tp4_microbatch_peer_fold_exact {Q R : ℕ} (p : Partition C L) (π : Policy W A)
    (x : Fin 4 → Fin L × X → W) {t : List (Event C 3 R)}
    (run : Execution Q π (fun c => Fin (p.len c) × X)
      (fun c r z => x r (p.rows ⟨c, z.1⟩, z.2)) (fun _ => id) t)
    (v : Fin R) (complete : ∀ c, (c, .fold v (Fin.last 3)) ∈ t) (row : Fin L) (j : X) :
    let ck := p.rows.symm row
    let word := fun r => π.seed (x r (row, j))
    π.finish (run.acc ck.1 v (Fin.last 3) (ck.2, j)) = reference π x (row, j) ∧
    reference π x (row, j) = π.finish (π.add (π.add (π.add (word 0) (word 1)) (word 2)) (word 3)) := by
  intro ck word
  let index := fun z : Fin (p.len ck.1) × X => (p.rows ⟨ck.1, z.1⟩, z.2)
  have hf := stripe_fold_prefix_exact run ck.1 v (Fin.last 3) (complete ck.1) (ck.2, j)
  simp only [Fin.val_last, List.take_of_length_le (by decide : (List.finRange 4).length ≤ 4)] at hf
  have restrict := congrFun (restrict_canonical_fold π x (List.finRange 4) index (fun _ => none)) (ck.2, j)
  have absRow : index (ck.2, j) = (row, j) := Prod.ext (p.rows.apply_symm_apply row) rfl
  have eq : foldRanks π x (List.finRange 4) (fun _ => none) (row, j) =
      some (run.acc ck.1 v (Fin.last 3) (ck.2, j)) := by
    rw [← absRow]
    exact restrict.trans hf.symm
  exact ⟨by unfold reference; rw [eq]; rfl, rfl⟩

/-- A WY chunk stores its absolute origin, live length and ordered words. -/
def chunks (word : ℕ → W) (start n : ℕ) : List (ℕ × ℕ × List W) :=
  if n = 0 then [] else
    (start, min 64 n, (List.range' start (min 64 n)).map word) ::
      chunks word (start + 64) (n - 64)
termination_by n

private theorem chunks_split (w : ℕ → W) (q s n : ℕ) :
    chunks w s (64 * q + n) = chunks w s (64 * q) ++ chunks w (s + 64 * q) n := by
  induction q generalizing s with
  | zero => simp only [Nat.mul_zero, Nat.zero_add, Nat.add_zero, chunks.eq_1 w s 0, ite_true, List.nil_append]
  | succ q ih =>
    rw [Nat.mul_succ, chunks, ite_eq_right (by omega), chunks.eq_1 w s (64 * q + 64), ite_eq_right (by omega)]
    simp only [min_eq_left (show 64 ≤ 64 * q + 64 + n by omega),
      min_eq_left (show 64 ≤ 64 * q + 64 by omega), List.cons_append, List.cons.injEq, true_and]
    rw [show 64 * q + 64 + n - 64 = 64 * q + n by omega, ih]
    simp [show s + 64 + 64 * q = s + (64 * q + 64) by omega]

/-- A legal sequence of lengths has positive fragments and only whole-chunk interior cuts. -/
inductive Aligned : List ℕ → Prop
  | last {n} (pos : 0 < n) : Aligned [n]
  | more {n ns} (pos : 0 < n) (whole : 64 ∣ n) (tail : Aligned ns) : Aligned (n :: ns)

/-- Absolute chunk lists as submitted by each microbatch. -/
def chunkGroups (w : ℕ → W) (s : ℕ) : List ℕ → List (List (ℕ × ℕ × List W))
  | [] => []
  | n :: ns => chunks w s n :: chunkGroups w (s + n) ns

private theorem aligned_budget {ns : List ℕ} (h : Aligned ns) :
    64 * ns.length < ns.sum + 64 := by
  induction h with
  | last pos => simpa using pos
  | more pos whole _ ih =>
    have := Nat.le_of_dvd pos whole
    simp only [List.length_cons, Nat.mul_succ, List.sum_cons]
    omega

/-- Interior cuts preserve all absolute chunk records. At 595 rows the tenth record has
19 live rows and every such partition has at most ten fragments. -/
theorem wy_chunks_partition_with_terminal_tail (w : ℕ → W) (s : ℕ) {ns : List ℕ}
    (h : Aligned ns) :
    (chunkGroups w s ns).flatten = chunks w s ns.sum ∧
    ((∀ n ∈ ns, 64 ∣ n) → ∀ r ∈ chunks w s ns.sum, r.2.1 = 64) ∧
    (ns.sum = 595 → ns.length ≤ 10) ∧
    (chunks w s 595).map (fun r => r.2.1) = List.replicate 9 64 ++ [19] := by
  refine ⟨?_, ?_, fun hsum => by have := aligned_budget h; omega, ?_⟩
  · induction h generalizing s with
    | last => simp [chunkGroups]
    | more _ whole _ ih =>
      obtain ⟨q, rfl⟩ := whole
      rw [chunkGroups, List.flatten_cons, ih, List.sum_cons, chunks_split]
  · intro whole
    obtain ⟨q, hq⟩ := List.dvd_sum whole
    rw [hq]
    clear hq h whole ns
    induction q generalizing s with
    | zero => simp [chunks]
    | succ q ih =>
      rw [Nat.mul_succ, chunks, ite_eq_right (by omega)]
      simp only [min_eq_left (show 64 ≤ 64 * q + 64 by omega), Nat.add_sub_cancel, List.forall_mem_cons]
      exact ⟨trivial, ih _⟩
  · simp [chunks, List.replicate_succ]

/-- Scan a word transition, retaining both the output and the post-state at each step. -/
def scan (step : S → X → S × Y) (s : S) : List X → S × List (S × Y)
  | [] => (s, [])
  | x :: xs =>
    let v := step s x
    let tail := scan step v.1 xs
    (tail.1, v :: tail.2)

/-- Run fragments with the previous fragment's endpoint as the next initial state. -/
def scanFragments (step : S → X → S × Y) (s : S) : List (List X) → S × List (S × Y)
  | [] => (s, [])
  | xs :: rest =>
    let v := scan step s xs
    let tail := scanFragments step v.1 rest
    (tail.1, v.2 ++ tail.2)

private theorem scan_append (step : S → X → S × Y) (s : S) (a b : List X) :
    scan step s (a ++ b) =
      ((scan step (scan step s a).1 b).1, (scan step s a).2 ++ (scan step (scan step s a).1 b).2) := by
  induction a generalizing s with
  | nil => simp [scan]
  | cons x a ih => simp [scan, ih]

private theorem scan_fragments_exact (step : S → X → S × Y) (s : S)
    (fragments : List (List X)) (full : List X) (aligned : fragments.flatten = full) :
    scanFragments step s fragments = scan step s full := by
  subst full
  induction fragments generalizing s with
  | nil => rfl
  | cons xs fs ih => simp [scanFragments, ih, scan_append]

/-- Threading the reference WY state through aligned restarts preserves every boundary
state, every output and the durable endpoint. Four or more fragments at 595 rows force
a short fragment, so the frozen WY step also applies below the dispatch threshold. -/
theorem wy_state_threaded_prefill_exact (w : ℕ → W) (origin : ℕ) {ns : List ℕ} (h : Aligned ns)
    (step : S → (ℕ × ℕ × List W) → S × Y) (s : S) :
    scanFragments step s (chunkGroups w origin ns) = scan step s (chunks w origin ns.sum) ∧
    (ns.sum = 595 → 4 ≤ ns.length → ∃ n ∈ ns, n < 192) := by
  refine ⟨scan_fragments_exact _ _ _ _ (wy_chunks_partition_with_terminal_tail w origin h).1, fun total count => ?_⟩
  by_contra! allLong
  have lower (ls : List ℕ) (long : ∀ n ∈ ls, 192 ≤ n) : 192 * ls.length ≤ ls.sum := by
    induction ls with
    | nil => simp
    | cons x xs ih =>
      have first := long x List.mem_cons_self
      have rest := ih (fun y hy => long y (List.mem_cons_of_mem _ hy))
      simp only [List.length_cons, Nat.mul_succ, List.sum_cons]
      omega
  have := lower ns allLong
  omega

/-- Commit a causal row before querying. The state can include absolute position, ring
mapping, indexer words and partially evaluated attention blocks. -/
def causalStep (commit : S → X → S) (query : S → X → W) (s : S) (x : X) : S × W :=
  (commit s x, query (commit s x) x)

/-- All query words and the final logical cache agree. For any prefix ending at the
fragment entry or inside it, the next query sees precisely the inclusive cache. -/
theorem qsa_causal_prefix_microbatch_exact (commit : S → X → S) (query : S → X → W)
    (s : S) (fs : List (List X)) :
    scanFragments (causalStep commit query) s fs = scan (causalStep commit query) s fs.flatten ∧
    ∀ (pre : List X) (x : X) (post : List X), fs.flatten = pre ++ x :: post →
      ((scanFragments (causalStep commit query) s fs).2)[pre.length]? =
        some (commit (pre.foldl commit s) x, query (commit (pre.foldl commit s) x) x) := by
  have equal := scan_fragments_exact (causalStep commit query) s fs _ rfl
  refine ⟨equal, fun pre x post h => ?_⟩
  rw [equal, h]
  clear equal h fs
  induction pre generalizing s with
  | nil => rfl
  | cons a pre ih => exact ih (commit s a)

/-- Edges include data ports and all state, visibility and storage lifetime hazards. -/
structure Graph (E : Type*) where
  /-- Distinct predecessors required for readiness. -/
  deps : E → Finset E
  /-- Operand producers in arithmetic order, including repeated uses. -/
  ports : E → List E
  covered : ∀ e d, d ∈ ports e → d ∈ deps e
  /-- Topological rank of each event. -/
  rank : E → ℕ
  earlier : ∀ e d, d ∈ deps e → rank d < rank e

/-- Local stage certificates compose in every completed schedule. Ordered ports may
repeat the same predecessor. Observations can select live words and durable state. -/
theorem prefill_microbatch_graph_exact (g : Graph E) (op : E → List W → W)
    (ref actual : E → W) (baseline : ∀ e, ref e = op e ((g.ports e).map ref))
    (fired : ∀ e, actual e = op e ((g.ports e).map actual)) (observe : (E → W) → X) :
    actual = ref ∧ observe actual = observe ref := by
  have same : actual = ref := by
    funext e
    induction e using (measure g.rank).wf.induction with
    | h e ih =>
      rw [fired, baseline]
      exact congrArg (op e) (List.map_congr_left fun d hd => ih d (g.earlier e d (g.covered e d hd)))
  exact ⟨same, congrArg observe same⟩

/-- A generation-local cumulative release chain. A notification follows the visible
copy completion, accepts a fresh producer, and acquires the previous release. -/
inductive Publications [DecidableEq E] (deps : Finset E) (hb : X → X → Prop)
    (epoch : ℕ) (visible : ℕ → E → X) : Finset E → ℕ → X → Prop
  | init (t) : Publications deps hb epoch visible ∅ 0 t
  | publish {seen count old} (past : Publications deps hb epoch visible seen count old)
      (d t) (needed : d ∈ deps) (fresh : d ∉ seen) (copyDone : hb (visible epoch d) t)
      (chain : hb old t) : Publications deps hb epoch visible (insert d seen) (count + 1) t

/-- In a matching generation full count is equivalent to publication of every distinct
dependency. A cumulative acquire then sees every payload, also for empty readiness sets. -/
theorem tile_epoch_ready_iff_dependencies_visible [DecidableEq E] {deps seen : Finset E}
    {epoch count : ℕ} {hb : X → X → Prop} (trans : ∀ {a b c}, hb a b → hb b c → hb a c)
    {visible : ℕ → E → X} {release acquire : X}
    (pub : Publications deps hb epoch visible seen count release) (poll : hb release acquire) :
    (count = deps.card ↔ ∀ d ∈ deps, d ∈ seen) ∧
    (count = deps.card → ∀ d ∈ deps, hb (visible epoch d) acquire) := by
  have inv : count = seen.card ∧ seen ⊆ deps ∧ ∀ d ∈ seen, hb (visible epoch d) release := by
    clear poll
    induction pub with
    | init => simp
    | publish _ d t needed fresh copied chain ih =>
      refine ⟨by rw [ih.1, card_insert_of_notMem fresh], insert_subset needed ih.2.1, ?_⟩
      intro i hi
      rcases mem_insert.mp hi with rfl | hi
      · exact copied
      · exact trans (ih.2.2 i hi) chain
  have eqv : count = deps.card ↔ deps ⊆ seen := by
    rw [inv.1]
    exact ⟨fun h => (eq_of_subset_of_card_le inv.2.1 h.ge).ge,
      fun h => congrArg card (Subset.antisymm inv.2.1 h)⟩
  exact ⟨eqv, fun h d hd => trans (inv.2.2 d (eqv.mp h hd)) poll⟩

/-- Acquiring each consumer's own dependency set supplies its canonical ordered tuple.
The graph includes conflicting writes, scratch retirement, and any cross-rank hazards. -/
theorem split_barrier_refines_global [DecidableEq E] (g : Graph E) (op : E → List W → W)
    (barrier split : E → W) (load : E → E → W)
    (baseline : ∀ e, barrier e = op e ((g.ports e).map barrier))
    (fired : ∀ e, split e = op e ((g.ports e).map (load e)))
    (hb : X → X → Prop) (trans : ∀ {a b c}, hb a b → hb b c → hb a c) (epoch : E → ℕ)
    (visible : ℕ → E → X) (acquire : E → X)
    (ready : ∀ e, ∃ seen t, Publications (g.deps e) hb (epoch e) visible seen (g.deps e).card t ∧
      hb t (acquire e))
    (immutable : ∀ e d, d ∈ g.deps e → hb (visible (epoch e) d) (acquire e) → load e d = split d)
    (observe : (E → W) → Y) : observe split = observe barrier := by
  apply (prefill_microbatch_graph_exact g op barrier split baseline ?_ observe).2
  intro e
  obtain ⟨seen, t, pub, poll⟩ := ready e
  have allVisible := (tile_epoch_ready_iff_dependencies_visible (hb := hb) (visible := visible) (release := t)
    (acquire := acquire e) @trans pub poll).2 rfl
  rw [fired]
  exact congrArg (op e) (List.map_congr_left fun d hd =>
    immutable e d (g.covered e d hd) (allVisible d (g.covered e d hd)))

/-- Productive scheduler transitions. A running ready task can finish in finite service. -/
inductive ReadyStep [DecidableEq E] (g : Graph E) (slots : ℕ) :
    Finset E × Finset E → Finset E × Finset E → Prop
  | dispatch {done running e} (space : running.card < slots) (fresh : e ∉ done)
      (idle : e ∉ running) (ready : g.deps e ⊆ done) :
      ReadyStep g slots (done, running) (done, insert e running)
  | finish {done running e} (resident : e ∈ running) (fresh : e ∉ done) :
      ReadyStep g slots (done, running) (insert e done, running.erase e)

/-- Every productive transition increases a bounded work counter. A maximal ready-only
execution therefore ends with the entire finite workload completed. -/
theorem ready_admission_maximal_run_completes [Fintype E] [DecidableEq E] (g : Graph E)
    {slots : ℕ} (capacity : 0 < slots) (done running : Finset E) (disjoint : Disjoint done running) :
    ((¬ ∃ next, ReadyStep g slots (done, running) next) ↔ done = univ) ∧
    2 * done.card + running.card ≤ 2 * Fintype.card E ∧
    WellFounded (fun next prev => ReadyStep g slots prev next) ∧
    ∀ next, ReadyStep g slots (done, running) next → Disjoint next.1 next.2 := by
  classical
  have bound := card_le_univ (done ∪ running)
  rw [card_union_of_disjoint disjoint] at bound
  refine ⟨⟨fun maximal => ?_, fun full => ?_⟩, by omega, ?_, ?_⟩
  · by_contra missing
    have unfinished : (univ \ done).Nonempty := nonempty_iff_ne_empty.mpr (by simpa using missing)
    by_cases resident : running.Nonempty
    · obtain ⟨e, he⟩ := resident
      exact maximal ⟨_, .finish he (fun hd => Finset.disjoint_left.mp disjoint hd he)⟩
    · obtain ⟨e, he, least⟩ := exists_min_image (univ \ done) g.rank unfinished
      have empty := not_nonempty_iff_eq_empty.mp resident
      subst running
      apply maximal
      refine ⟨_, .dispatch (by simpa using capacity) (mem_sdiff.mp he).2 (by simp) ?_⟩
      intro d hd
      by_contra pending
      exact (g.earlier e d hd).not_ge (least d (by simp [pending]))
  · subst done
    rintro ⟨_, h⟩
    cases h <;> simp_all
  · let remaining := fun s : Finset E × Finset E =>
      3 * Fintype.card E - (2 * s.1.card + s.2.card)
    apply Subrelation.wf _ (measure remaining).wf
    intro next prev step
    have bound₁ := card_le_univ next.1
    have bound₂ := card_le_univ next.2
    change remaining next < remaining prev
    cases step with
    | dispatch _ _ idle _ =>
      simp only [remaining, card_insert_of_notMem idle] at *
      omega
    | finish resident fresh =>
      simp only [remaining, card_insert_of_notMem fresh, card_erase_of_mem resident] at *
      omega
  · intro next h
    cases h with
    | dispatch _ fresh _ _ => exact disjoint_insert_right.mpr ⟨fresh, disjoint⟩
    | finish => exact disjoint_insert_left.mpr ⟨notMem_erase _ _, disjoint.mono_right (erase_subset ..)⟩

/-! ## Compute and SDMA service -/

/-- Cumulative service of the first `n` batches on one FIFO server. -/
def work (a : ℕ → ℝ) (n : ℕ) := ∑ i ∈ range n, a i

private theorem work_succ (a : ℕ → ℝ) (n : ℕ) : work a (n + 1) = work a n + a n :=
  sum_range_succ ..

/-- Copy completion after compute publication and release of the FIFO copy engine. -/
def wire (a b : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => max (work a (n + 1)) (wire a b n) + b n

/-- Independent servers with available buffers and inputs. -/
def FIFOFeasible (a b p q : ℕ → ℝ) : Prop :=
  0 ≤ p 0 ∧ 0 ≤ q 0 ∧ ∀ i, p i + a i ≤ p (i + 1) ∧ max (p (i + 1)) (q i) + b i ≤ q (i + 1)

/-- At cut `k` a critical path changes from compute to transfer (both include batch `k`). -/
def cutTime (a b : ℕ → ℝ) (n k : ℕ) := work a (k + 1) + (work b n - work b k)

/-- Ragged FIFO recurrence, componentwise earliest schedule, critical cut and final backlog. -/
theorem offcu_fifo_earliest_ragged (a b : ℕ → ℝ) (ha : 0 ≤ a 0) (n : ℕ) :
    FIFOFeasible a b (work a) (wire a b) ∧
    (∀ p q, FIFOFeasible a b p q → ∀ i, work a i ≤ p i ∧ wire a b i ≤ q i) ∧
    IsGreatest (cutTime a b (n + 1) '' Set.Iio (n + 1)) (wire a b (n + 1)) ∧
    wire a b (n + 1) - work a (n + 1) = b n + max 0 (wire a b n - work a (n + 1)) := by
  refine ⟨⟨by simp [work], le_rfl, fun i => ⟨(work_succ a i).ge, le_rfl⟩⟩, ?_, ?_, ?_⟩
  · intro p q h i
    induction i with
    | zero => exact ⟨by simpa [work] using h.1, h.2.1⟩
    | succ i ih =>
      have hp := (add_le_add_left ih.1 (a i)).trans (h.2.2 i).1
      rw [← work_succ] at hp
      exact ⟨hp, (add_le_add_left (max_le_max hp ih.2) _).trans (h.2.2 i).2⟩
  · induction n with
    | zero =>
      have eq : wire a b 1 = cutTime a b 1 0 := by simp [wire, cutTime, work, max_eq_left ha]
      refine ⟨⟨0, by decide, eq.symm⟩, ?_⟩
      rintro _ ⟨k, hk, rfl⟩
      have : k = 0 := Nat.lt_one_iff.mp hk
      simp [this, eq]
    | succ n ih =>
      obtain ⟨⟨k, hk, hkval⟩, upper⟩ := ih
      have last : cutTime a b (n + 2) (n + 1) = work a (n + 2) + b (n + 1) := by
        unfold cutTime
        rw [work_succ b (n + 1)]
        ring
      have extend (j) : cutTime a b (n + 2) j = cutTime a b (n + 1) j + b (n + 1) := by
        simp only [cutTime, work_succ b (n + 1)]
        ring
      rw [wire, ← max_add_add_right]
      constructor
      · rcases le_total (work a (n + 2) + b (n + 1)) (wire a b (n + 1) + b (n + 1)) with h | h
        · exact ⟨k, Nat.lt_succ_of_lt hk, by rw [max_eq_right h, extend, hkval]⟩
        · exact ⟨n + 1, Nat.lt_succ_self _, by rw [max_eq_left h, last]⟩
      · rintro _ ⟨j, hj, rfl⟩
        rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hj) with h | rfl
        · exact (extend j).le.trans ((add_le_add_left (upper ⟨j, h, rfl⟩) _).trans (le_max_right ..))
        · exact last.le.trans (le_max_left ..)
  · rw [wire]
    rcases le_total (wire a b n) (work a (n + 1)) with h | h
    · rw [max_eq_left h, max_eq_left (sub_nonpos.mpr h)]
      ring
    · rw [max_eq_right h, max_eq_right (sub_nonneg.mpr h)]
      ring

/-- Only later launches pay the extra compute service. -/
def computeStage (a g : ℝ) (i : ℕ) := if i = 0 then a else a + g

private theorem uniform_work (a g : ℝ) (k : ℕ) :
    work (computeStage a g) (k + 1) = a + k * (a + g) := by
  induction k with
  | zero => simp [work, computeStage]
  | succ k ih => rw [work_succ, ih]; simp [computeStage]; ring

/-- Delivered-byte finish for a uniform split with a free first launch. -/
def uniformFinish (T W α g : ℝ) (n : ℕ) :=
  wire (computeStage (T / n) g) (fun _ => α + W / n) n

private theorem uniform_wire {a : ℝ} (ha : 0 ≤ a) (b g : ℝ) (k : ℕ) :
    wire (computeStage a g) (fun _ => b) (k + 1) = a + b + k * max (a + g) b := by
  induction k with
  | zero => simp [wire, uniform_work, max_eq_left ha]
  | succ k ih =>
    rw [wire, uniform_work, ih, Nat.cast_succ]
    rcases le_total b (a + g) with h | h
    · rw [max_eq_left h, max_eq_left (by linarith : a + b + k * (a + g) ≤ a + (k + 1) * (a + g))]
      ring
    · rw [max_eq_right h, max_eq_right (by
        nlinarith [mul_le_mul_of_nonneg_left h (Nat.cast_nonneg k)] :
        a + (k + 1) * (a + g) ≤ a + b + k * b)]
      ring

/-- Exact uniform makespan, including the one-batch endpoint. Charging the first
launch too shifts the entire schedule by its extra cost. -/
theorem uniform_offcu_pipeline_makespan {T : ℝ} (hT : 0 ≤ T) (W α g : ℝ) {n : ℕ} (hn : 0 < n) :
    uniformFinish T W α g n = T / n + (α + W / n) + (n - 1 : ℝ) * max (T / n + g) (α + W / n) ∧
    uniformFinish T W α g 1 = T + α + W ∧
    (0 ≤ T / n + g → wire (fun _ => T / n + g) (fun _ => α + W / n) n =
      uniformFinish T W α g n + g) := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn.ne'
  refine ⟨?_, ?_, fun charged => ?_⟩
  · rw [uniformFinish, uniform_wire (div_nonneg hT (by positivity))]
    push_cast
    ring
  · rw [uniformFinish, uniform_wire (div_nonneg hT (by positivity))]
    push_cast
    ring
  · let a := T / (k + 1 : ℕ)
    let b := α + W / (k + 1 : ℕ)
    have constant : computeStage (a + g) 0 = fun _ => a + g := by
      funext i
      simp [computeStage]
    change wire (fun _ => a + g) (fun _ => b) (k + 1) = wire (computeStage a g) (fun _ => b) (k + 1) + g
    rw [← constant, uniform_wire charged, uniform_wire (show 0 ≤ a from div_nonneg hT (by positivity)), add_zero]
    ring

private theorem compute_guard (T W α g : ℝ) {n : ℕ} (hn : 0 < n) :
    α + W / n ≤ T / n + g ↔ W + n * (α - g) ≤ T := by
  have pos : (0 : ℝ) < n := by exact_mod_cast hn
  constructor <;> intro h <;> field_simp [pos] at * <;> linarith

private theorem compute_value {T : ℝ} (hT : 0 ≤ T) (W α g : ℝ) {n : ℕ} (hn : 0 < n)
    (h : α + W / n ≤ T / n + g) :
    uniformFinish T W α g n = T + (n - 1 : ℝ) * g + α + W / n := by
  rw [(uniform_offcu_pipeline_makespan hT W α g hn).1, max_eq_left h]
  field_simp
  ring

/-- On the compute branch exactly the last startup and payload remain exposed. -/
theorem compute_bound_exposes_one_transfer {T : ℝ} (hT : 0 ≤ T) (W α γ : ℝ) {n : ℕ} (hn : 0 < n) :
    (α + W / n ≤ T / n + γ ↔ W + n * (α - γ) ≤ T) ∧
    (W + n * (α - γ) ≤ T → uniformFinish T W α γ n = T + (n - 1 : ℝ) * γ + α + W / n ∧
      uniformFinish T W α γ n - (T + (n - 1 : ℝ) * γ) = α + W / n) := by
  refine ⟨compute_guard _ _ _ _ hn, fun h => ?_⟩
  rw [compute_value hT W α γ hn ((compute_guard _ _ _ _ hn).mpr h)]
  exact ⟨rfl, by ring⟩

private theorem wire_value {T : ℝ} (hT : 0 ≤ T) (W α g : ℝ) {n : ℕ} (hn : 0 < n)
    (h : T / n + g ≤ α + W / n) : uniformFinish T W α g n = W + n * α + T / n := by
  rw [(uniform_offcu_pipeline_makespan hT W α g hn).1, max_eq_right h]
  field_simp
  ring

/-- All wire startups count on the wire branch. On the compute branch the matched
one-batch gain deducts every extra launch. -/
theorem wire_bound_exposure_and_net_gain {T : ℝ} (hT : 0 ≤ T) (W α γ : ℝ) {n : ℕ} (hn : 0 < n) :
    (T / n + γ ≤ α + W / n → uniformFinish T W α γ n = W + n * α + T / n) ∧
    (α + W / n ≤ T / n + γ → uniformFinish T W α γ 1 - uniformFinish T W α γ n =
      W * (1 - 1 / n) - (n - 1 : ℝ) * γ) := by
  refine ⟨wire_value hT W α γ hn, fun h => ?_⟩
  rw [(uniform_offcu_pipeline_makespan hT W α γ hn).2.1, compute_value hT W α γ hn h]
  ring

/-- Objective with CU-side overhead `g` and separately serialized overhead `u`. -/
def priced (T W α g u : ℝ) (n : ℕ) := uniformFinish T W α g n + (n - 1 : ℝ) * u

/-- The two branch costs of a CU-side price `v` and a serialized price `u`. -/
theorem priced_microbatch_objective_exact {T : ℝ} (hT : 0 ≤ T) (W α γ v u : ℝ) {n : ℕ} (hn : 0 < n) :
    priced T W α (γ + v) u n = max
      (T + α + W / n + (n - 1 : ℝ) * (γ + v + u))
      (W + T / n + n * α + (n - 1 : ℝ) * u) := by
  have pos : (0 : ℝ) < n := by exact_mod_cast hn
  have one : (1 : ℝ) ≤ n := by exact_mod_cast hn
  rw [priced, (uniform_offcu_pipeline_makespan hT W α (γ + v) hn).1,
    mul_max_of_nonneg _ _ (sub_nonneg.mpr one), add_max, ← max_add_add_right]
  congr 1 <;> field_simp <;> ring

/-- The first count whose next admissible neighbor passes the branch test. The last
count passes vacuously. Empty sides contribute no candidate. -/
def crossings (s : Finset ℕ) (d b : ℝ) : Finset ℕ :=
  s.filter fun x => ∀ y ∈ s, x < y → (∀ z ∈ s, x < z → y ≤ z) → b ≤ d * x * y

/-- Select the least crossing. -/
def branchCandidate (s : Finset ℕ) (d b : ℝ) : Finset ℕ :=
  let t := crossings s d b
  if h : t.Nonempty then {t.min' h} else ∅

private theorem crosses_iff (s : Finset ℕ) {d b : ℝ} (hd : 0 ≤ d) (x : ℕ) :
    x ∈ crossings s d b ↔ x ∈ s ∧ ∀ y ∈ s, x < y → b ≤ d * x * y := by
  rw [crossings, mem_filter]
  refine and_congr_right fun _ => ⟨fun test y hy hxy => ?_, fun test y hy hxy _ => test y hy hxy⟩
  let later := s.filter (x < ·)
  have mem : y ∈ later := mem_filter.mpr ⟨hy, hxy⟩
  let z := later.min' ⟨y, mem⟩
  have hz := mem_filter.mp (later.min'_mem ⟨y, mem⟩)
  have least (j) (hj : j ∈ s) (hlt : x < j) : z ≤ j := min'_le _ _ (mem_filter.mpr ⟨hj, hlt⟩)
  exact (test z hz.1 hz.2 least).trans (mul_le_mul_of_nonneg_left (by exact_mod_cast least y hy hxy)
    (mul_nonneg hd (Nat.cast_nonneg x)))

private theorem increment_test (c d b : ℝ) {x y : ℕ} (hx : 0 < x) (hxy : x < y) :
    c + d * x + b / x ≤ c + d * y + b / y ↔ b ≤ d * x * y := by
  have xp : (0 : ℝ) < x := by exact_mod_cast hx
  have yp : (0 : ℝ) < y := by exact_mod_cast hx.trans hxy
  have diff : (0 : ℝ) < y - x := sub_pos.mpr (by exact_mod_cast hxy)
  rw [← sub_nonneg (a := c + d * (y : ℝ) + b / y) (b := c + d * (x : ℝ) + b / x)]
  have eq : c + d * y + b / y - (c + d * x + b / x) =
      ((y - x : ℝ) / (x * y)) * (d * x * y - b) := by field_simp; ring
  rw [eq, mul_nonneg_iff_of_pos_left (div_pos diff (mul_pos xp yp)), sub_nonneg]

private theorem candidate_spec (s : Finset ℕ) (f : ℕ → ℝ) (c d b : ℝ) (hd : 0 ≤ d)
    (pos : ∀ x ∈ s, 0 < x) (cost : ∀ x ∈ s, f x = c + d * x + b / x) :
    branchCandidate s d b ⊆ s ∧ (branchCandidate s d b).card ≤ 1 ∧
    ∀ x ∈ s, ∃ m ∈ branchCandidate s d b, toLex (f m, m) ≤ toLex (f x, x) := by
  classical
  by_cases hs : s.Nonempty
  · obtain ⟨m, hm, best⟩ := exists_min_image s (fun x => toLex (f x, x)) hs
    have inc (x y) (hx : x ∈ s) (hy : y ∈ s) (hxy : x < y) :
        f x ≤ f y ↔ b ≤ d * x * y := by
      rw [cost x hx, cost y hy, increment_test _ _ _ (pos x hx) hxy]
    have pass : m ∈ crossings s d b := (crosses_iff s hd m).mpr ⟨hm, fun y hy hmy =>
      (inc m y hm hy hmy).mp (Prod.Lex.toLex_le_toLex'.mp (best y hy)).1⟩
    have first : (crossings s d b).min' ⟨m, pass⟩ = m := by
      apply le_antisymm (min'_le _ _ pass)
      by_contra! lt
      obtain ⟨hz, allLater⟩ := (crosses_iff s hd _).mp ((crossings s d b).min'_mem ⟨m, pass⟩)
      have rev := (inc _ m hz hm lt).mpr (allLater m hm lt)
      obtain ⟨lower, tie⟩ := Prod.Lex.toLex_le_toLex'.mp (best _ hz)
      exact lt.not_ge (tie (le_antisymm lower rev))
    rw [branchCandidate, dite_eq_left ⟨m, pass⟩, first]
    exact ⟨singleton_subset_iff.mpr hm, by simp, fun x hx => ⟨m, mem_singleton_self _, best x hx⟩⟩
  · simp [not_nonempty_iff_eq_empty.mp hs, branchCandidate, crossings]

/-- At most two adjacent-test candidates suffice on any finite positive domain.
Lexicographic comparison of (wall time, count) returns the least global minimizer. -/
theorem optimal_uniform_microbatch_count {T W α g u : ℝ} (hT : 0 ≤ T) (hc : 0 ≤ g + u)
    (hw : 0 ≤ α + u) (s : Finset ℕ) (hs : s.Nonempty) (pos : ∀ x ∈ s, 0 < x) :
    let compute := s.filter fun (x : ℕ) => W + x * (α - g) ≤ T
    let link := s \ compute
    let cand := branchCandidate compute (g + u) W ∪ branchCandidate link (α + u) T
    let key := fun x => toLex (priced T W α g u x, x)
    cand.card ≤ 2 ∧ cand ⊆ s ∧ cand.Nonempty ∧
      ∀ m ∈ cand, (∀ x ∈ cand, key m ≤ key x) ↔ ∀ x ∈ s, key m ≤ key x := by
  intro compute link cand key
  have cp := candidate_spec compute (priced T W α g u) (T + α - (g + u)) (g + u) W hc
    (fun x hx => pos x (mem_filter.mp hx).1) (by
      intro x hx
      obtain ⟨hsx, side⟩ := mem_filter.mp hx
      rw [priced, compute_value hT _ _ _ (pos x hsx) ((compute_guard _ _ _ _ (pos x hsx)).mpr side)]
      ring)
  have lp := candidate_spec link (priced T W α g u) (W - u) (α + u) T hw
    (fun x hx => pos x (mem_sdiff.mp hx).1) (by
      intro x hx
      obtain ⟨hsx, outside⟩ := mem_sdiff.mp hx
      have h : ¬ α + W / x ≤ T / x + g := fun le => outside (mem_filter.mpr
        ⟨hsx, (compute_guard _ _ _ _ (pos x hsx)).mp le⟩)
      rw [priced, wire_value hT _ _ _ (pos x hsx) (le_of_not_ge h)]
      ring)
  have sub : cand ⊆ s := union_subset (cp.1.trans (filter_subset ..)) (lp.1.trans sdiff_subset)
  have cover (x) (hx : x ∈ s) : ∃ m ∈ cand, key m ≤ key x := by
    by_cases side : x ∈ compute
    · obtain ⟨m, hm, le⟩ := cp.2.2 x side
      exact ⟨m, mem_union_left _ hm, le⟩
    · obtain ⟨m, hm, le⟩ := lp.2.2 x (mem_sdiff.mpr ⟨hx, side⟩)
      exact ⟨m, mem_union_right _ hm, le⟩
  obtain ⟨x, hx⟩ := hs
  obtain ⟨m, hm, _⟩ := cover x hx
  refine ⟨(card_union_le ..).trans (Nat.add_le_add cp.2.1 lp.2.1), sub, ⟨m, hm⟩, fun k _ => ⟨?_, ?_⟩⟩
  · intro best y hy
    obtain ⟨z, hz, le⟩ := cover y hy
    exact (best z hz).trans le
  · exact fun best y hy => best y (sub hy)

/-- A DP entry carries its wire finish and the cuts in reverse order for traceback. -/
abbrev Entry := ℝ × List ℕ

/-- Select a least-time reachable entry. -/
def bestEntry (s : Finset Entry) : Option Entry :=
  if h : s.Nonempty then some (exists_min_image s Prod.fst h).choose else none

/-- Sound traceback and domination of every feasible path, including empty cells. -/
def OptimalEntry (o : Option Entry) (feasible : Entry → Prop) : Prop :=
  (∀ e ∈ o.toFinset, feasible e) ∧ ∀ e, feasible e → ∃ w ∈ o.toFinset, w.1 ≤ e.1

private theorem bestEntry_spec (s : Finset Entry) : OptimalEntry (bestEntry s) (· ∈ s) := by
  classical
  by_cases h : s.Nonempty
  · obtain ⟨hm, lower⟩ := (exists_min_image s Prod.fst h).choose_spec
    simpa [OptimalEntry, bestEntry, h] using And.intro hm lower
  · simp [OptimalEntry, bestEntry, not_nonempty_iff_eq_empty.mp h]

/-- Extend a path ending at absolute row `h` to endpoint `j`. The first `i` batches
have already launched, so the new compute finish contains exactly `i` extra charges. -/
def extendCut (T W α g : ℝ) (L i h j : ℕ) (e : Entry) : Entry :=
  (max e.1 (T * j / L + i * g) + α + W * (j - h : ℝ) / L, j :: e.2)

/-- Feasible chunk paths. Legal edges encode aligned endpoints, the terminal tail and
any additional restrictions on fragment shapes. -/
inductive CutPath (T W α g : ℝ) (L : ℕ) (legal : ℕ → ℕ → Bool) : ℕ → ℕ → Entry → Prop
  | start : CutPath T W α g L legal 0 0 (0, [])
  | next {i h j e} (past : CutPath T W α g L legal i h e) (lt : h < j) (edge : legal h j) :
      CutPath T W α g L legal (i + 1) j (extendCut T W α g L i h j e)

/-- Bellman recurrence over earlier legal endpoints. Unreachable entries are absent. -/
def cutDP (T W α g : ℝ) (L : ℕ) (legal : ℕ → ℕ → Bool) : ℕ → ℕ → Option Entry
  | 0, j => if j = 0 then some (0, []) else none
  | i + 1, j => bestEntry ((range j).biUnion fun h => if legal h j then
      (cutDP T W α g L legal i h).toFinset.image (extendCut T W α g L i h j) else ∅)

private theorem cell_spec (T W α g : ℝ) (L : ℕ) (legal : ℕ → ℕ → Bool) (i j : ℕ) :
    OptimalEntry (cutDP T W α g L legal i j) (CutPath T W α g L legal i j) := by
  induction i generalizing j with
  | zero =>
    constructor
    · intro e he
      by_cases h : j = 0 <;> simp_all [cutDP]
      exact .start
    · intro e h
      cases h
      exact ⟨_, by simp [cutDP], le_rfl⟩
  | succ i ih =>
    unfold cutDP
    generalize hs : (range j).biUnion (fun h => if legal h j then
      (cutDP T W α g L legal i h).toFinset.image (extendCut T W α g L i h j) else ∅) = s
    obtain ⟨sound, best⟩ := bestEntry_spec s
    have member (e : Entry) : e ∈ s ↔ ∃ h < j, legal h j = true ∧
        ∃ p ∈ (cutDP T W α g L legal i h).toFinset, extendCut T W α g L i h j p = e := by
      rw [← hs]
      simp only [mem_biUnion, mem_range, mem_ite, mem_image, notMem_empty]
      grind
    constructor
    · intro e he
      obtain ⟨h, lt, edge, p, hp, rfl⟩ := (member e).mp (sound e he)
      exact .next ((ih h).1 p hp) lt edge
    · intro e path
      cases path with
      | next past lt edge =>
        obtain ⟨p, hp, le⟩ := (ih _).2 _ past
        obtain ⟨w, hw, low⟩ := best _ ((member _).mpr ⟨_, lt, edge, p, hp, rfl⟩)
        exact ⟨w, hw, low.trans (by dsimp [extendCut]; gcongr)⟩

/-- Replay a traceback on independent FIFO servers using each fragment's row count.
The result records the last endpoint, the compute finish and the copy finish. -/
def replayCuts (T W α g : ℝ) (L : ℕ) : List ℕ → ℕ × ℝ × ℝ
  | [] => (0, 0, 0)
  | j :: earlier =>
    let (h, p, q) := replayCuts T W α g L earlier
    let rows := (j - h : ℝ)
    let compute := p + T * rows / L + (if earlier.length = 0 then 0 else g)
    (j, compute, max q compute + α + W * rows / L)

private theorem replay_path {T W α g : ℝ} {L i j : ℕ} {legal : ℕ → ℕ → Bool} {e : Entry}
    (path : CutPath T W α g L legal i j e) :
    e.2.length = i ∧ replayCuts T W α g L e.2 = (j, T * j / L + ((i - 1 : ℕ) : ℝ) * g, e.1) := by
  induction path with
  | start => simp [replayCuts]
  | @next i h j e _ _ _ ih =>
    refine ⟨by simp [extendCut, ih.1], ?_⟩
    simp only [extendCut, replayCuts, ih.2, ih.1, Nat.add_sub_cancel]
    have calcTime : T * h / L + ((i - 1 : ℕ) : ℝ) * g + T * (j - h : ℝ) / L +
        (if i = 0 then 0 else g) = T * j / L + i * g := by
      cases i <;> simp <;> ring
    rw [calcTime]

/-- Charging the serialized per-batch price affects only the final comparison. -/
def pricePath (u : ℝ) (i : ℕ) (p : Entry) : Entry := (p.1 + (i - 1 : ℝ) * u, p.2)

/-- Minimization over admissible final counts and all legal cuts. The returned path
attains the optimum, and the result is absent exactly when no such path exists. -/
theorem optimal_chunk_aligned_microbatch_schedule (T W α g u : ℝ) (L : ℕ)
    (legal : ℕ → ℕ → Bool) (counts : Finset ℕ) :
    (∀ i j e, CutPath T W α g L legal i j e →
      replayCuts T W α g L e.2 = (j, T * j / L + ((i - 1 : ℕ) : ℝ) * g, e.1)) ∧
    (∀ i j, OptimalEntry (cutDP T W α g L legal i j) (CutPath T W α g L legal i j)) ∧
    OptimalEntry (bestEntry ((counts.erase 0).biUnion fun i =>
      (cutDP T W α g L legal i L).toFinset.image (pricePath u i)))
      (fun e => ∃ i ∈ counts.erase 0, ∃ p, CutPath T W α g L legal i L p ∧ pricePath u i p = e) := by
  refine ⟨fun _ _ _ h => (replay_path h).2, cell_spec T W α g L legal, ?_⟩
  obtain ⟨sound, best⟩ := bestEntry_spec ((counts.erase 0).biUnion fun i =>
    (cutDP T W α g L legal i L).toFinset.image (pricePath u i))
  constructor
  · intro e he
    obtain ⟨i, hi, h⟩ := mem_biUnion.mp (sound e he)
    obtain ⟨p, hp, rfl⟩ := mem_image.mp h
    exact ⟨i, hi, p, (cell_spec ..).1 p hp, rfl⟩
  · rintro _ ⟨i, hi, p, path, rfl⟩
    obtain ⟨v, hv, le⟩ := (cell_spec ..).2 p path
    obtain ⟨e, he, low⟩ := best _ (mem_biUnion.mpr ⟨i, hi, mem_image_of_mem _ hv⟩)
    exact ⟨e, he, low.trans (add_le_add_left le _)⟩

/-- Number of fetch events charged to a physical block. -/
def fetchCount {B : Type*} (events : Finset E) (block : E → B) (b : B) : ℕ := by
  classical
  exact (events.filter fun e => block e = b).card

/-- Count physical fetch events by block across the entire scheduled layer order.
Cold batches fetch each block once per batch. Baseline strip multiplicities and
expert-specific active-batch counts are instances of the same accounting identity. -/
theorem weight_reads_by_microbatch_strip_and_layer_order {B : Type*} [Fintype B]
    (events : Finset E) (block : E → B) (bytes : B → ℕ) (n : ℕ) (baseline : B → ℕ)
    (active : B → Finset (Fin n)) :
    let m := fetchCount events block
    let traffic := ∑ e ∈ events, bytes (block e)
    traffic = ∑ b, bytes b * m b ∧
    ((∀ b, m b = n) → traffic = n * ∑ b, bytes b) ∧
    ((∀ b, m b = baseline b) → traffic = ∑ b, bytes b * baseline b) ∧
    ((∀ b, m b = (active b).card) → traffic = ∑ b, bytes b * (active b).card) := by
  classical
  intro m traffic
  have eq : traffic = ∑ b, bytes b * m b := by
    simpa [traffic, m, fetchCount, mul_comm] using (sum_fiberwise' events block bytes).symm
  refine ⟨eq, fun cold => ?_, fun strips => by simp [eq, strips], fun routed => by simp [eq, routed]⟩
  simp [eq, cold, mul_sum, mul_comm]

/-- A fully exposed reload gives a sharp crossover, including its tie. Taking minima
over each policy's own nonempty legal domain gives the best-policy comparison. -/
theorem sequence_vs_output_strip_crossover (Bμ Bs : ℕ → ℝ) (w : ℝ) {n : ℕ} (hn : 1 < n) (k : ℕ)
    (batches strips : Finset ℕ) (hb : batches.Nonempty) (hs : strips.Nonempty) :
    let μ := fun x : ℕ => Bμ x + w * (x - 1 : ℝ)
    (Bs k < μ n ↔ (Bs k - Bμ n) / (n - 1 : ℝ) < w) ∧
    (Bs k = μ n ↔ (Bs k - Bμ n) / (n - 1 : ℝ) = w) ∧
    (strips.inf' hs Bs < batches.inf' hb μ ↔ ∃ j ∈ strips, ∀ i ∈ batches, Bs j < μ i) := by
  intro μ
  have pos : 0 < (n - 1 : ℝ) := sub_pos.mpr (by exact_mod_cast hn)
  refine ⟨by rw [div_lt_iff₀ pos]; dsimp [μ]; constructor <;> intro h <;> linarith,
    by rw [div_eq_iff pos.ne']; dsimp [μ]; constructor <;> intro h <;> linarith, ?_⟩
  obtain ⟨j, hj, ej⟩ := exists_mem_eq_inf' hs Bs
  obtain ⟨i, hi, ei⟩ := exists_mem_eq_inf' hb μ
  exact ⟨fun h => ⟨j, hj, fun l hl => ej ▸ h.trans_le (inf'_le _ hl)⟩,
    fun ⟨l, hl, h⟩ => ei ▸ (inf'_le _ hl).trans_lt (h i hi)⟩

/-- Last visible producer completion, with zero for an empty readiness set. -/
def dependencyFinish (deps : Finset E) (t : E → ℝ) : ℝ :=
  if h : deps.Nonempty then deps.sup' h t else 0

private theorem peak_shift (s : Finset E) (hs : s.Nonempty) (f : E → ℝ) (z : ℝ) :
    s.sup' hs (fun e => z + f e) = z + s.sup' hs f := by
  obtain ⟨j, hj, eq⟩ := exists_mem_eq_sup' hs f
  exact le_antisymm (sup'_le _ _ fun e he => add_le_add_right (le_sup' f he) z)
    (by rw [eq]; exact le_sup' (fun e => z + f e) hj)

/-- Earliest global and split boundary finishes with sufficient consumer capacity. Each
consumer starts as soon as its own notification/acquire delay has elapsed. -/
theorem split_boundary_finish_exact (producers consumers : Finset E)
    (hp : producers.Nonempty) (hc : consumers.Nonempty) (t c δ : E → ℝ) (deps : E → Finset E)
    (β : ℝ) (globalStart splitStart : E → ℝ)
    (barrier : ∀ j ∈ consumers, globalStart j = producers.sup' hp t + β)
    (ready : ∀ j ∈ consumers, splitStart j = dependencyFinish (deps j) t + δ j) :
    consumers.sup' hc (fun j => globalStart j + c j) = producers.sup' hp t + β + consumers.sup' hc c ∧
    consumers.sup' hc (fun j => splitStart j + c j) =
      consumers.sup' hc (fun j => dependencyFinish (deps j) t + δ j + c j) := by
  constructor
  · rw [← peak_shift consumers hc c]
    apply sup'_congr hc rfl
    intro j hj
    rw [barrier j hj]
  · apply sup'_congr hc rfl
    intro j hj
    rw [ready j hj]

/-- Skew saves time precisely when no consumer attains both component maxima. A
constant notification latency subtracts once from the matched boundary gain. -/
theorem split_straggler_gain_iff (producers consumers : Finset E) (hp : producers.Nonempty)
    (hc : consumers.Nonempty) (t c : E → ℝ) (deps : E → Finset E)
    (inside : ∀ j ∈ consumers, deps j ⊆ producers) (nonneg : ∀ i ∈ producers, 0 ≤ t i) (β δ : ℝ) :
    let p := producers.sup' hp t
    let q := consumers.sup' hc c
    let d := fun j => dependencyFinish (deps j) t
    let finish := consumers.sup' hc (fun j => d j + c j)
    let H := p + q - finish
    0 ≤ H ∧ (0 < H ↔ ¬ ∃ j ∈ consumers, c j = q ∧ d j = p) ∧
    p + β + q - consumers.sup' hc (fun j => δ + (d j + c j)) = β + H - δ := by
  intro p q d finish H
  have zero : 0 ≤ p := (nonneg hp.choose hp.choose_spec).trans (le_sup' t hp.choose_spec)
  have bound (j) (hj : j ∈ consumers) : d j ≤ p := by
    dsimp only [d, dependencyFinish]
    split
    · exact sup'_le _ _ fun i hi => le_sup' t (inside j hj hi)
    · exact zero
  obtain ⟨j, hj, eq⟩ := exists_mem_eq_sup' hc (fun j => d j + c j)
  have peak : finish = d j + c j := eq
  have dc := bound j hj
  have cc : c j ≤ q := le_sup' c hj
  dsimp only [H]
  refine ⟨by linarith, ⟨?_, ?_⟩, ?_⟩
  · rintro gain ⟨i, hi, ci, di⟩
    have le : d i + c i ≤ finish := le_sup' (fun j => d j + c j) hi
    linarith
  · intro miss
    by_contra! h
    exact miss ⟨j, hj, by linarith, by linarith⟩
  · rw [peak_shift]
    change p + β + q - (δ + finish) = _
    ring

/-- Summing matched serial windows separates gross barrier time, hidden skew and
notification/scheduling cost. Microseconds are converted to milliseconds. -/
theorem barrier_floor_and_skew_ledger (windows : Finset E) (G S β hidden overhead : E → ℝ)
    (matched : ∀ i ∈ windows, G i - S i = β i + hidden i - overhead i) :
    (∑ i ∈ windows, G i) - (∑ i ∈ windows, S i) = ∑ i ∈ windows, (G i - S i) ∧
    (∑ i ∈ windows, G i) - (∑ i ∈ windows, S i) =
      (∑ i ∈ windows, β i) + (∑ i ∈ windows, hidden i) - ∑ i ∈ windows, overhead i ∧
    (1632 * 2.5 / 1000 : ℝ) = 4.08 := by
  rw [← sum_sub_distrib]
  refine ⟨rfl, ?_, by norm_num⟩
  rw [← sum_add_distrib, ← sum_sub_distrib]
  exact sum_congr rfl matched

/-- Exact MI50 wire-only ledger in milliseconds. Each tuple gives payload tail,
hidden payload, tail with startup, and savings against the wire-only reference. -/
theorem mi50_reference_wire_arithmetic :
    let ledger := fun n : ℚ =>
      let tail := 20.30 / n
      (tail, 20.30 - tail, 0.05 + tail, 20.30 - (0.05 + tail))
    ledger 4 = (5.075, 15.225, 5.125, 15.175) ∧
    ledger 8 = (2.5375, 17.7625, 2.5875, 17.7125) := by
  norm_num

/-! ## Counterexamples and lower bounds -/

/-- Sizes from consecutive balanced floor cuts, including the terminal row. -/
def floorBatches (L n : ℕ) := (List.range n).map fun i => (i + 1) * L / n - i * L / n

/-- Sixteen cold sweeps can reverse the overlap benefit. The lower bound holds for
ragged services and any split of each extra reload between the CU and serialized wall. -/
theorem small_m_cold_reload_reversal (T W α v u : ℝ) (a b : ℕ → ℝ)
    (cold : T + 15 * v ≤ work a 16) (startup : α ≤ b 15) :
    let sizes := floorBatches 595 16
    let loss := wire a b 16 + 15 * u - (T + α + W)
    sizes.length = 16 ∧ sizes.count 37 = 13 ∧ sizes.count 38 = 3 ∧
    15 * (v + u) - W ≤ loss ∧ (W < 15 * (v + u) → 0 < loss) ∧
    (20.30 / 15 : ℚ) = 203 / 150 := by
  intro sizes loss
  have le : work a 16 ≤ max (work a 16) (wire a b 15) := le_max_left ..
  have bound : 15 * (v + u) - W ≤ loss := by
    change _ ≤ max (work a 16) (wire a b 15) + b 15 + 15 * u - (T + α + W)
    linarith
  exact ⟨by decide, by decide, by decide, bound, fun h => by linarith, by norm_num⟩

/-- With four column tiles and sixty slots, independent ragged launches require
sixteen waves versus two for the full run. -/
theorem small_m_tile_wave_collapse_witness :
    let tiles := fun rows : ℕ => rows ⌈/⌉ 32
    let ctas := fun rows => 4 * tiles rows
    let waves := fun rows => ctas rows ⌈/⌉ 60
    let sizes := floorBatches 595 16
    (tiles 595, ctas 595, waves 595) = (19, 76, 2) ∧
    (tiles 37, ctas 37, waves 37) = (2, 8, 1) ∧
    (tiles 38, ctas 38, waves 38) = (2, 8, 1) ∧
    (sizes.map waves).sum = 16 ∧ (sizes.map tiles).sum = 32 := by
  decide

/-- A carry-dependent slice pays all its serial durations. Identical local operands
cannot determine the correction when two reachable incoming states give different words. -/
theorem gdn_carry_chain_obstruction (start finish duration : ℕ → ℝ) (n : ℕ)
    (service : ∀ i ≤ n, start i + duration i ≤ finish i)
    (carry : ∀ i < n, finish i ≤ start (i + 1)) (correct : S → X → W)
    (s₁ s₂ : S) (localInput : X) (different : correct s₁ localInput ≠ correct s₂ localInput) :
    work duration (n + 1) ≤ finish n - start 0 ∧
    ¬ ∃ f : X → W, f localInput = correct s₁ localInput ∧ f localInput = correct s₂ localInput := by
  refine ⟨?_, fun ⟨_, h₁, h₂⟩ => different (h₁.symm.trans h₂)⟩
  induction n with
  | zero => simpa [work, le_sub_iff_add_le, add_comm] using service 0 le_rfl
  | succ n ih =>
    have prev := ih (fun i hi => service i (Nat.le_succ_of_le hi)) (fun i hi => carry i (Nat.lt_succ_of_lt hi))
    rw [work_succ]
    linarith [service (n + 1) le_rfl, carry n (Nat.lt_succ_self n)]

/-- Count the two payloads that traverse a given directed cut. -/
def cutBytes (D : ℝ) (first second : Bool) := (if first then D else 0) + (if second then D else 0)

/-- A shared directed cut doubles the joint finish. Equal sharing and disjoint
opposite-direction flows exhibit the bounds, while an avoided edge carries zero bytes. -/
theorem pex_shared_directed_cut_halving {D B : ℝ} (bytes : 0 < D) (capacity : 0 < B) :
    (∀ t, cutBytes D true true ≤ B * t → 2 * D / B ≤ t) ∧
    (B / 2 + B / 2 = B ∧ B / 2 * (2 * D / B) = D) ∧
    (B * (D / B) = cutBytes D true false ∧ B * (D / B) = cutBytes D false true) ∧
    cutBytes D false false = 0 ∧ 2 * D / B = 2 * (D / B) ∧ D / B < 2 * D / B := by
  refine ⟨fun t h => (div_le_iff₀ capacity).mpr (by simp [cutBytes] at h; linarith),
    ⟨by ring, by field_simp⟩, ⟨?_, ?_⟩, by simp [cutBytes], by ring, ?_⟩
  · simp [cutBytes]
    field_simp
  · simp [cutBytes]
    field_simp
  · apply (div_lt_div_iff_of_pos_right capacity).mpr
    linarith

/-- The single producer is queued, resident, or has published epoch one and retired. -/
inductive Producer | queued | resident | published

/-- Resident consumers hold slots while polling. -/
structure CTAState where
  /-- Current publication and residency state of the producer. -/
  producer : Producer
  /-- Consumers currently holding slots. -/
  waiting : ℕ
  /-- Consumers that have acquired the payload and released their slots. -/
  retired : ℕ

/-- Physical dispatch, release publication and consumer retirement. -/
inductive CTAStep (slots consumers : ℕ) : CTAState → CTAState → Prop
  | consumer {p w r} (queued : w + r < consumers)
      (space : w + (if p matches .resident then 1 else 0) < slots) :
      CTAStep slots consumers ⟨p, w, r⟩ ⟨p, w + 1, r⟩
  | producer {w r} (space : w < slots) : CTAStep slots consumers ⟨.queued, w, r⟩ ⟨.resident, w, r⟩
  | publish {w r} : CTAStep slots consumers ⟨.resident, w, r⟩ ⟨.published, w, r⟩
  | retire {w r} : CTAStep slots consumers ⟨.published, w + 1, r⟩ ⟨.published, w, r + 1⟩

/-- The producer is still queued and no productive transition exists at the reached state. -/
def ConsumerStall (slots : ℕ) : Prop :=
  Relation.ReflTransGen (CTAStep slots slots) ⟨.queued, 0, 0⟩ ⟨.queued, slots, 0⟩ ∧
    ¬ ∃ next, CTAStep slots slots ⟨.queued, slots, 0⟩ next

/-- Consumer-first dispatch can exhaust one slot with one waiter or sixty slots with
sixty waiters. In both traces the sole producer remains unable to publish. -/
theorem persistent_consumer_first_deadlock :
    (∀ slots, ConsumerStall slots) ∧ ConsumerStall 1 ∧ ConsumerStall 60 := by
  have stall (slots) : ConsumerStall slots := by
    have reach (w) (le : w ≤ slots) :
        Relation.ReflTransGen (CTAStep slots slots) ⟨.queued, 0, 0⟩ ⟨.queued, w, 0⟩ := by
      induction w with
      | zero => exact .refl
      | succ w ih => exact (ih (by omega)).tail (.consumer (by omega) (by simpa using le))
    refine ⟨reach slots le_rfl, ?_⟩
    rintro ⟨_, h⟩
    cases h <;> omega
  exact ⟨stall, stall 1, stall 60⟩

end

end MLResearch.MI50SDMAMicrobatchAndBarriers
