/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.StreamKPipelineAndLatticeLUT
import MLResearch.MoEPrefetchAndExactSuperaccumulators

/-!
# Canonical decode DAGs and exact expert grouping

Gate labels fix the primitive word operations and the order of their operands. Node order,
cut placement and physical row placement are execution choices. Integer packet fields support
the additional freedom of changing their reduction trees within a sharp signed capacity.
-/

namespace MLResearch.CanonicalDecodeDAGAndExactMoE

open Finset
open MTPTileAndThroughput (passes passes_le_iff passes_zero)
open StreamKPipelineAndLatticeLUT (waveEfficiency)
open MoEPrefetchAndExactSuperaccumulators (integer_partial_sum_bound roundBinary32)

variable {I U O α β ι : Type*} {n m : ℕ}

/-- Ordered syntax for one canonical output. -/
inductive RedTree (I U O : Type*) where
  | leaf (i : I)
  | un (u : U) (child : RedTree I U O)
  | bin (o : O) (left right : RedTree I U O)

/-- An interpretation can distinguish every rounding boundary and operand port. -/
structure Algebra (I U O α : Type*) where
  /-- Word read at a labeled input. -/
  input : I → α
  /-- Semantics of each unary word primitive. -/
  unary : U → α → α
  /-- Semantics of each binary word primitive with ordered ports. -/
  binary : O → α → α → α

/-- Interpret a fixed tree from its leaves to its root. -/
def eval (A : Algebra I U O α) : RedTree I U O → α
  | .leaf i => A.input i
  | .un u t => A.unary u (eval A t)
  | .bin o l r => A.binary o (eval A l) (eval A r)

/-- A gate's arguments are producer IDs in operand order. -/
inductive Gate (I U O V : Type*) where
  | leaf (i : I)
  | un (u : U) (child : V)
  | bin (o : O) (left right : V)

/-- Rename all producer references while preserving operand order. -/
def Gate.map {V V' : Type*} (f : V → V') : Gate I U O V → Gate I U O V'
  | .leaf i => .leaf i
  | .un u v => .un u (f v)
  | .bin o l r => .bin o (f l) (f r)

/-- Producer IDs in port order, with repeated references retained. -/
def Gate.inputs : Gate I U O ι → List ι
  | .leaf _ => []
  | .un _ v => [v]
  | .bin _ l r => [l, r]

/-- Substitute an ordered term at each producer reference. -/
def Gate.term (g : Gate I U O ι) (f : ι → RedTree I U O) : RedTree I U O :=
  match g with
  | .leaf i => .leaf i
  | .un u v => .un u (f v)
  | .bin o l r => .bin o (f l) (f r)

/-- An absent producer stalls the gate. Left and right are separately addressed reads. -/
def Gate.fire (A : Algebra I U O α) (f : ι → Option α) : Gate I U O ι → Option α
  | .leaf i => some (A.input i)
  | .un u v => (f v).map (A.unary u)
  | .bin o l r => return A.binary o (← f l) (← f r)

/-- Snoc numbering makes every operand strictly older than its consumer. -/
inductive DAG (I U O : Type*) : ℕ → Type _
  | empty : DAG I U O 0
  | snoc {n : ℕ} (prior : DAG I U O n) (gate : Gate I U O (Fin n)) : DAG I U O (n+1)

/-- Fetch an instruction with its operands embedded in the full node ID space. -/
def DAG.gate : {k : ℕ} → DAG I U O k → Fin k → Gate I U O (Fin k)
  | _, .empty => Fin.elim0
  | _, .snoc G g => Fin.lastCases (g.map Fin.castSucc) (fun v => (G.gate v).map Fin.castSucc)

/-- Expand each producer occurrence recursively, including repeated uses of a shared node. -/
def unfoldAt : {k : ℕ} → DAG I U O k → Fin k → RedTree I U O
  | _, .empty => Fin.elim0
  | _, .snoc G g => Fin.lastCases (g.term (unfoldAt G)) (unfoldAt G)

private theorem term_map {V V' : Type*} (g : Gate I U O V) (f : V → V') (h : V' → RedTree I U O) :
    (g.map f).term h = g.term (h ∘ f) := by cases g <;> rfl

private theorem unfold_gate (G : DAG I U O n) (v : Fin n) :
    (G.gate v).term (unfoldAt G) = unfoldAt G v := by
  induction G with
  | empty => exact Fin.elim0 v
  | @snoc k G g ih =>
    induction v using Fin.lastCases with
    | last => simp [DAG.gate, unfoldAt, term_map, Function.comp_def]
    | cast v => simpa [DAG.gate, unfoldAt, term_map, Function.comp_def] using ih v

private theorem inputs_map {V V' : Type*} (g : Gate I U O V) (f : V → V') :
    (g.map f).inputs = g.inputs.map f := by cases g <;> rfl

private theorem earlier (G : DAG I U O n) (v j : Fin n) (h : j ∈ (G.gate v).inputs) : j < v := by
  induction G with
  | empty => exact Fin.elim0 v
  | @snoc k G g ih =>
    induction v using Fin.lastCases with
    | last =>
      simp only [DAG.gate, Fin.lastCases_last, inputs_map, List.mem_map] at h
      obtain ⟨p, _, rfl⟩ := h
      exact p.isLt
    | cast v =>
      simp only [DAG.gate, Fin.lastCases_castSucc, inputs_map, List.mem_map] at h
      obtain ⟨p, hp, rfl⟩ := h
      exact ih v p hp

/-- Postorder assembly remembers old references when a subtree extends the program. -/
structure Assembly (G : DAG I U O n) (t : RedTree I U O) where
  /-- Number of nodes after appending the tree. -/
  size : ℕ
  /-- Extended program with all prior nodes retained. -/
  graph : DAG I U O size
  /-- Reference to an old node in the extended program. -/
  lift : Fin n → Fin size
  /-- Reference to the newly compiled root. -/
  root : Fin size
  /-- Old references still unfold to their original terms. -/
  keeps : ∀ v, unfoldAt graph (lift v) = unfoldAt G v
  /-- The new root unfolds to its source tree. -/
  denotes : unfoldAt graph root = t

/-- Append the instructions for a tree to an existing DAG in postorder. -/
def assemble {n : ℕ} (G : DAG I U O n) (t : RedTree I U O) : Assembly G t :=
  match t with
  | .leaf i => ⟨_, G.snoc (.leaf i), Fin.castSucc, Fin.last _,
      fun _ => by simp [unfoldAt], by simp [unfoldAt, Gate.term]⟩
  | .un u child =>
    let a := assemble G child
    ⟨_, a.graph.snoc (.un u a.root), fun v => (a.lift v).castSucc, Fin.last _,
      fun v => by simpa [unfoldAt] using a.keeps v, by simp [unfoldAt, Gate.term, a.denotes]⟩
  | .bin o l r =>
    let a := assemble G l
    let b := assemble a.graph r
    ⟨_, b.graph.snoc (.bin o (b.lift a.root) b.root),
      fun v => (b.lift (a.lift v)).castSucc, Fin.last _,
      fun v => by simpa [unfoldAt, b.keeps] using a.keeps v,
      by simp [unfoldAt, Gate.term, b.keeps, a.denotes, b.denotes]⟩

/-- Assemble a standalone tree starting with an empty program. -/
def compile (t : RedTree I U O) := assemble .empty t

/-- Compiling in postorder recovers the exact syntax and hence its interpreted word. -/
theorem compile_root_eq (t : RedTree I U O) (A : Algebra I U O α) :
    unfoldAt (compile t).graph (compile t).root = t ∧
    eval A (unfoldAt (compile t).graph (compile t).root) = eval A t :=
  ⟨(compile t).denotes, congrArg (eval A) (compile t).denotes⟩

/-- Execution history, newest first. A fresh slot is written only after all reads succeed. -/
inductive Run (G : DAG I U O n) (A : Algebra I U O α) :
    List (Fin n) → (Fin n → Option α) → Prop
  | empty : Run G A [] (fun _ => none)
  | step {vs s v x} : Run G A vs s → s v = none → (G.gate v).fire A s = some x →
      Run G A (v :: vs) (Function.update s v (some x))

private theorem fire_sound (g : Gate I U O ι) (A : Algebra I U O α) (s : ι → Option α)
    (t : ι → RedTree I U O) (h : ∀ v x, s v = some x → x = eval A (t v)) {x : α}
    (hx : g.fire A s = some x) : x = eval A (g.term t) := by
  cases g with
  | leaf => simpa [Gate.fire, Gate.term, eval] using hx.symm
  | un u v =>
    cases hv : s v <;> simp_all [Gate.fire, Gate.term, eval]
    grind
  | bin o l r =>
    cases hl : s l <;> cases hr : s r <;> simp_all [Gate.fire, Gate.term, eval]
    grind

/-- The store after any legal prefix is exactly the canonical valuation on its executed IDs. -/
theorem legal_prefix_store {G : DAG I U O n} {A : Algebra I U O α} {vs s}
    (h : Run G A vs s) (v : Fin n) :
    s v = if v ∈ vs then some (eval A (unfoldAt G v)) else none := by
  induction h generalizing v with
  | empty => simp
  | @step vs s j x _ _ hx ih =>
    have he := fire_sound (G.gate j) A s (unfoldAt G) (by
      intro p y hy
      rw [ih p] at hy
      split at hy <;> simp_all) hx
    rw [unfold_gate] at he
    by_cases hv : v = j
    · subst v
      simp [he]
    · simp [hv, ih]

/-- Pure precedence and freshness constraints on an issue order (newest first). -/
inductive Topological (G : DAG I U O n) : List (Fin n) → Prop
  | nil : Topological G []
  | push {v vs} : Topological G vs → v ∉ vs →
      (∀ p ∈ (G.gate v).inputs, p ∈ vs) → Topological G (v :: vs)

private theorem ready_fire (g : Gate I U O ι) (A : Algebra I U O α) (s : ι → Option α)
    (h : ∀ v ∈ g.inputs, ∃ x, s v = some x) : ∃ x, g.fire A s = some x := by
  cases g with
  | leaf => exact ⟨_, rfl⟩
  | un u v =>
    obtain ⟨x, hx⟩ := h v (by simp [Gate.inputs])
    simp [Gate.fire, hx]
  | bin o l r =>
    obtain ⟨x, hx⟩ := h l (by simp [Gate.inputs])
    obtain ⟨y, hy⟩ := h r (by simp [Gate.inputs])
    simp [Gate.fire, hx, hy]

private theorem run_exists (G : DAG I U O n) (A : Algebra I U O α) {vs}
    (h : Topological G vs) : ∃ s, Run G A vs s := by
  induction h with
  | nil => exact ⟨_, .empty⟩
  | @push v vs _ fresh ready ih =>
    obtain ⟨s, hs⟩ := ih
    obtain ⟨x, hx⟩ := ready_fire (G.gate v) A s fun p hp =>
      ⟨eval A (unfoldAt G p), by simp [legal_prefix_store hs, ready p hp]⟩
    exact ⟨_, .step hs (by simp [legal_prefix_store hs, fresh]) hx⟩

private theorem increasing (G : DAG I U O n) (k : ℕ) (hk : k ≤ n) :
    ∃ vs, Topological G vs ∧ ∀ v, v ∈ vs ↔ v.val < k := by
  induction k with
  | zero => exact ⟨[], .nil, by simp⟩
  | succ k ih =>
    obtain ⟨vs, hvs, mem⟩ := ih (by omega)
    let v : Fin n := ⟨k, by omega⟩
    refine ⟨v :: vs, .push hvs (by simp [mem, v]) (fun p hp => (mem p).2 (earlier G v p hp)), ?_⟩
    intro p
    simp [mem, v, Fin.ext_iff]
    omega

/-- Every complete topological order runs. Increasing ID order always supplies such an order. -/
theorem topological_run_eq (G : DAG I U O n) (A : Algebra I U O α) :
    (∃ vs, Topological G vs ∧ ∀ v, v ∈ vs) ∧
    ∀ vs, Topological G vs → (∀ v, v ∈ vs) →
      ∃ s, Run G A vs s ∧ ∀ v, s v = some (eval A (unfoldAt G v)) := by
  obtain ⟨vs, ht, hm⟩ := increasing G n le_rfl
  refine ⟨⟨vs, ht, fun v => (hm v).2 v.isLt⟩, ?_⟩
  intro order ho full
  obtain ⟨s, hs⟩ := run_exists G A ho
  exact ⟨s, hs, fun v => by simp [legal_prefix_store hs, full]⟩

/-- A cut mask has one independent bit for each incoming operand occurrence. -/
inductive CutMask : RedTree I U O → Type _
  | leaf (i : I) : CutMask (.leaf i)
  | un (u : U) {t} (cut : Bool) (child : CutMask t) : CutMask (.un u t)
  | bin (o : O) {l r} (cl cr : Bool) (left : CutMask l) (right : CutMask r) :
      CutMask (.bin o l r)

/-- Number of marked operand occurrences in the tree. -/
def CutMask.card {t : RedTree I U O} : CutMask t → ℕ
  | .leaf _ => 0
  | .un _ b c => c.card + b.toNat
  | .bin _ b d l r => l.card + r.card + b.toNat + d.toNat

/-- A fragment has ordinary leaves and holes named by their producer's occurrence path. -/
abbrev Fragment (I U O : Type*) := RedTree (I ⊕ List Bool) U O

/-- Detach the child component at a cut, leaving its named port in the parent. -/
def detach (b : Bool) (path : List Bool) (f : Fragment I U O × List (List Bool × Fragment I U O)) :=
  if b then (RedTree.leaf (Sum.inr path), (path, f.1) :: f.2) else f

/-- Split at each marked port and record each detached fragment with its publication address. -/
def components {t : RedTree I U O} (c : CutMask t) (path : List Bool) :
    Fragment I U O × List (List Bool × Fragment I U O) :=
  match c with
  | .leaf i => (.leaf (.inl i), [])
  | .un u b a =>
    let f := detach b (false :: path) (components a (false :: path))
    (.un u f.1, f.2)
  | .bin o b d a e =>
    let l := detach b (false :: path) (components a (false :: path))
    let r := detach d (true :: path) (components e (true :: path))
    (.bin o l.1 r.1, l.2 ++ r.2)

private theorem component_count {t : RedTree I U O} (c : CutMask t) (path : List Bool) :
    (components c path).2.length = c.card := by
  induction c generalizing path with
  | leaf => rfl
  | un u b c ih => cases b <;> simp [components, detach, CutMask.card, ih]
  | bin o b d a e il ir => cases b <;> cases d <;>
      simp [components, detach, CutMask.card, il, ir] <;> omega

/-- Materializing and reading a cut port may use a port-specific storage representation. -/
structure Codec (α β : Type*) where
  /-- Store a published word in its transfer representation. -/
  encode : α → β
  /-- Read a word from its transfer representation. -/
  decode : β → α
  /-- A stored publication reconstructs its original word. -/
  roundTrip : ∀ x, decode (encode x) = x

/-- Fragment execution decodes the stored representation at each incoming hole. -/
def fragmentWord (A : Algebra I U O α) (codec : List Bool → Codec α β) (slots : List Bool → β) :=
  eval (Algebra.mk (Sum.elim A.input (fun p => (codec p).decode (slots p))) A.unary A.binary)

/-- The observed publication at a component port is the encoded result of executing
its local fragment with the observed incoming words. -/
def Published (A : Algebra I U O α) (codec : List Bool → Codec α β) (slots : List Bool → β)
    (entry : List Bool × Fragment I U O) : Prop :=
  slots entry.1 = (codec entry.1).encode (fragmentWord A codec slots entry.2)

private theorem detach_subst (A : Algebra I U O α) (codec : List Bool → Codec α β)
    (slots : List Bool → β) (b : Bool) (p : List Bool)
    (f : Fragment I U O × List (List Bool × Fragment I U O))
    (written : ∀ e ∈ (detach b p f).2, Published A codec slots e) :
    fragmentWord A codec slots (detach b p f).1 = fragmentWord A codec slots f.1 ∧
    ∀ e ∈ f.2, Published A codec slots e := by
  cases b with
  | false => exact ⟨rfl, written⟩
  | true =>
    have h := written (p, f.1) (by simp [detach])
    change slots p = _ at h
    exact ⟨by simp [detach, fragmentWord, eval, h, Codec.roundTrip],
      fun e he => written e (by simp [detach, he])⟩

private theorem fragment_subst (A : Algebra I U O α) (codec : List Bool → Codec α β)
    (slots : List Bool → β) {t : RedTree I U O} (c : CutMask t) (p : List Bool)
    (written : ∀ e ∈ (components c p).2, Published A codec slots e) :
    fragmentWord A codec slots (components c p).1 = eval A t := by
  induction c generalizing p with
  | leaf => rfl
  | un u b child ih =>
    obtain ⟨val, pubs⟩ := detach_subst A codec slots b (false :: p) (components child _) written
    exact congrArg (A.unary u) (val.trans (ih _ pubs))
  | bin o b d l r il ir =>
    obtain ⟨lv, lp⟩ := detach_subst A codec slots b (false :: p) (components l _)
      (fun e he => written e (List.mem_append_left _ he))
    obtain ⟨rv, rp⟩ := detach_subst A codec slots d (true :: p) (components r _)
      (fun e he => written e (List.mem_append_right _ he))
    exact congrArg₂ (A.binary o) (lv.trans (il _ lp)) (rv.trans (ir _ rp))

/-- The transport is selected by consumer and port, independently of the producer ID. -/
def cutFire (A : Algebra I U O α) (port : Bool → Option (Codec α β))
    (s : ι → Option α) (g : Gate I U O ι) : Option α :=
  let read := fun p j => match port p with
    | none => s j
    | some c => (s j).map fun x => c.decode (c.encode x)
  match g with
  | .leaf i => some (A.input i)
  | .un u v => (read false v).map (A.unary u)
  | .bin o l r => return A.binary o (← read false l) (← read true r)

/-- The slot store denotes each publication through its last read. The choice of codec
may depend on the producer's and consumer's assigned workers. -/
inductive CutRun (G : DAG I U O n) (A : Algebra I U O α)
    (ports : Fin n → Bool → Option (Codec α β)) : List (Fin n) → (Fin n → Option α) → Prop
  | empty : CutRun G A ports [] (fun _ => none)
  | step {vs s v x} : CutRun G A ports vs s → s v = none →
      cutFire A (ports v) s (G.gate v) = some x →
      CutRun G A ports (v :: vs) (Function.update s v (some x))

private theorem cut_fire_eq (g : Gate I U O ι) (A : Algebra I U O α) (s : ι → Option α)
    (p : Bool → Option (Codec α β)) : cutFire A p s g = g.fire A s := by
  cases g <;> cases h : p false <;> cases k : p true <;>
    simp_all [cutFire, Gate.fire, Codec.roundTrip]

/-- Deleting occurrence edges partitions the tree into the root fragment and one fragment
per cut. Any complete dependency-respecting issue order materializes the canonical values,
also for shared DAGs and independently chosen transports on repeated operands. -/
theorem edge_cut_schedule_eq {t : RedTree I U O} (c : CutMask t) (G : DAG I U O n)
    (A : Algebra I U O α) (ports : Fin n → Bool → Option (Codec α β))
    {vs} (order : Topological G vs) (full : ∀ v, v ∈ vs) :
    (([], (components c []).1) :: (components c []).2).length = c.card + 1 ∧
    (∀ codec (slots : List Bool → β), (∀ e ∈ (components c []).2, Published A codec slots e) →
      fragmentWord A codec slots (components c []).1 = eval A t) ∧
    (∃ s, CutRun G A ports vs s) ∧
    ∀ s, CutRun G A ports vs s → ∀ v, s v = some (eval A (unfoldAt G v)) := by
  have equiv (xs s) : CutRun G A ports xs s ↔ Run G A xs s := by
    constructor
    · intro h
      induction h with
      | empty => exact .empty
      | step _ fresh fire ih => exact .step ih fresh (by rwa [cut_fire_eq] at fire)
    · intro h
      induction h with
      | empty => exact .empty
      | step _ fresh fire ih => exact .step ih fresh (by rwa [cut_fire_eq])
  obtain ⟨s, hs⟩ := run_exists G A order
  exact ⟨by simp [component_count], fun codec slots => fragment_subst A codec slots c [],
    ⟨s, (equiv _ _).2 hs⟩,
    fun s h v => by simp [legal_prefix_store ((equiv _ _).1 h), full]⟩

universe u v w

private theorem free_eval (t : RedTree I U O) :
    eval ⟨RedTree.leaf, RedTree.un, RedTree.bin⟩ t = t := by
  induction t <;> simp_all [eval]

/-- The free constructor algebra distinguishes every pair of different ordered programs. -/
theorem universal_eq_iff_unfold_eq {I : Type u} {U : Type v} {O : Type w}
    (G : DAG I U O n) (H : DAG I U O m) (v : Fin n) (w : Fin m) :
    (∀ (X : Type (max u v w)) (A : Algebra I U O X), eval A (unfoldAt G v) = eval A (unfoldAt H w)) ↔
      unfoldAt G v = unfoldAt H w := by
  refine ⟨fun h => ?_, fun h _ _ => congrArg _ h⟩
  simpa only [free_eval] using h (RedTree I U O) ⟨RedTree.leaf, RedTree.un, RedTree.bin⟩

/-- The live unfolded programs carry logical input labels, history and numerical policy.
Other roots may implement arbitrary padded work. -/
theorem batch_embedding_eq_m1 {B P : ℕ} {Col : Type*} (row : Fin B ↪ Fin P)
    (G : DAG I U O n) (A : Algebra I U O α) (root : Fin P → Col → Fin n)
    (m1 : Fin B → Col → RedTree I U O)
    (live : ∀ r c, unfoldAt G (root (row r) c) = m1 r c)
    {vs s} (run : Run G A vs s) (full : ∀ r c, root (row r) c ∈ vs) (r : Fin B) (c : Col) :
    s (root (row r) c) = some (eval A (m1 r c)) := by
  simp [legal_prefix_store run, full, live]

/-! ## Paired integer reductions and signed machine evaluation -/

/-- The support index enforces unique paired leaves at every join. -/
inductive DotTree {K : ℕ} : Finset (Fin K) → Type
  | zero : DotTree ∅
  | one (i : Fin K) : DotTree {i}
  | join {L R} (disjoint : Disjoint L R) (left : DotTree L) (right : DotTree R) : DotTree (L ∪ R)

variable {K w Ma Mb : ℕ} {J : Finset (Fin K)}

/-- Unbounded signed product at a leaf and exact integer addition at a join. -/
def DotTree.value (a b : Fin K → ℤ) : {J : Finset (Fin K)} → DotTree J → ℤ
  | _, .zero => 0
  | _, .one i => a i * b i
  | _, .join _ l r => l.value a b + r.value a b

/-- Form the exact leaf product before narrowing, then perform every join at width `w`. -/
def DotTree.machine (w : ℕ) (a b : Fin K → ℤ) : {J : Finset (Fin K)} → DotTree J → BitVec w
  | _, .zero => 0
  | _, .one i => BitVec.ofInt w (a i * b i)
  | _, .join _ l r => l.machine w a b + r.machine w a b

/-- Disjoint child supports make every node the sum of its paired products. -/
theorem int_tree_node_sum (t : DotTree J) (a b : Fin K → ℤ) :
    t.value a b = ∑ i ∈ J, a i * b i := by
  induction t with
  | zero => simp [DotTree.value]
  | one => simp [DotTree.value]
  | join h _ _ il ir => rw [DotTree.value, il, ir, sum_union h]

private theorem machine_mod (t : DotTree J) (a b : Fin K → ℤ) :
    t.machine w a b = BitVec.ofInt w (t.value a b) := by
  induction t with
  | zero => simp [DotTree.machine, DotTree.value]
  | one => rfl
  | join _ _ _ il ir => rw [DotTree.machine, il, ir, DotTree.value, BitVec.ofInt_add]

/-- Half-open signed range of a two’s-complement word of positive width. -/
def Fits (w : ℕ) (z : ℤ) : Prop := -(2 : ℤ) ^ (w-1) ≤ z ∧ z < 2 ^ (w-1)

/-- Pointwise magnitude bounds for both operands of every paired product. -/
def Bounded (a b : Fin K → ℤ) (Ma Mb : ℕ) : Prop := ∀ i, |a i| ≤ Ma ∧ |b i| ≤ Mb

/-- Both the local support and the whole dot bound the magnitude. Under the strict
positive-endpoint test the signed machine result decodes to the mathematical value. -/
theorem int_tree_node_fits (t : DotTree J) (a b : Fin K → ℤ) (h : Bounded a b Ma Mb) :
    |t.value a b| ≤ (J.card * Ma * Mb : ℕ) ∧ J.card * Ma * Mb ≤ K * Ma * Mb ∧
    (0 < w → K * Ma * Mb < 2 ^ (w-1) →
      Fits w (t.value a b) ∧ (t.machine w a b).toInt = t.value a b) := by
  have localBound := integer_partial_sum_bound J a b Ma Mb (fun i _ => h i)
  rw [← int_tree_node_sum t] at localBound
  have count : J.card ≤ K := by simpa using J.card_le_univ
  have total := Nat.mul_le_mul_right Mb (Nat.mul_le_mul_right Ma count)
  refine ⟨by exact_mod_cast localBound, total, ?_⟩
  intro hw cap
  have lim : |t.value a b| < (2 : ℤ) ^ (w-1) :=
    localBound.trans_lt (by exact_mod_cast total.trans_lt cap)
  obtain ⟨l, u⟩ := abs_lt.mp lim
  exact ⟨⟨l.le, u⟩, by rw [machine_mod, BitVec.toInt_ofInt_eq_self hw l.le u]⟩

/-- Any partial tree can be used as a subtree of a complete paired reduction. -/
def SafeAll (w K Ma Mb : ℕ) : Prop :=
  ∀ (a b : Fin K → ℤ), Bounded a b Ma Mb → ∀ (J : Finset (Fin K)) (t : DotTree J),
    Fits w (t.value a b) ∧ (t.machine w a b).toInt = t.value a b

private theorem tree_exists (s : Finset (Fin K)) : Nonempty (DotTree s) := by
  induction s using Finset.induction_on with
  | empty => exact ⟨.zero⟩
  | insert i s hi ih =>
    obtain ⟨t⟩ := ih
    simpa using (show Nonempty (DotTree ({i} ∪ s)) from ⟨.join (by simpa using hi) (.one i) t⟩)

/-- Constant maximum-magnitude pairs attain the positive endpoint, including the empty sum. -/
theorem safe_all_products_iff (hw : 0 < w) : SafeAll w K Ma Mb ↔ K * Ma * Mb < 2 ^ (w-1) := by
  refine ⟨fun h => ?_, fun cap a b hb _ t => (int_tree_node_fits t a b hb).2.2 hw cap⟩
  obtain ⟨t⟩ := tree_exists (univ : Finset (Fin K))
  have pos := (h (fun _ => Ma) (fun _ => Mb) (by intro i; simp) _ t).1.2
  rw [int_tree_node_sum] at pos
  have hi : (K : ℤ) * Ma * Mb < 2 ^ (w-1) := by simpa [mul_assoc] using pos
  exact_mod_cast hi

/-- Least signed bit width for the symmetric interval with magnitude bound `N`. -/
def signedWidth (N : ℕ) := 1 + Nat.clog 2 (N+1)

/-- The least positive two's-complement width, including one bit for zero. -/
theorem least_signed_width (hw : 0 < w) :
    SafeAll w K Ma Mb ↔ signedWidth (K * Ma * Mb) ≤ w := by
  rw [safe_all_products_iff hw]
  unfold signedWidth
  have h := Nat.clog_le_iff_le_pow (by decide : 1 < 2) (x := K * Ma * Mb + 1) (y := w-1)
  omega

private theorem exact_integer_grid (z : ℤ) (d : ℕ) :
    (2:ℚ)^(-(d:ℤ)) * MoEPrefetchAndExactSuperaccumulators.nearestEven
      ((z:ℚ) / (2:ℚ)^(-(d:ℤ))) = z := by
  rw [zpow_neg, zpow_natCast, div_inv_eq_mul]
  have scaled : (z:ℚ) * 2^d = ((z * (2:ℤ)^d : ℤ) : ℚ) := by push_cast; rfl
  have integral (a : ℤ) : MoEPrefetchAndExactSuperaccumulators.nearestEven (a:ℚ) = a := by
    simp [MoEPrefetchAndExactSuperaccumulators.nearestEven, Rat.floor_intCast]
  rw [scaled, integral, ← scaled]
  field_simp

private theorem k32_conversion (z : ℤ) (hz : z.natAbs ≤ 524288) : roundBinary32 z = z := by
  have small : z.natAbs.log2 < 20 := by
    by_cases h : z.natAbs = 0
    · simp [h]
    · exact (Nat.log2_lt h).2 (hz.trans_lt (by decide))
  unfold roundBinary32
  simp only [Rat.num_intCast, Rat.den_intCast, show (1:ℕ).log2 = 0 by decide, Nat.cast_zero, sub_zero]
  generalize he : (if |(z:ℚ)| < 2 ^ (z.natAbs.log2 : ℤ) then
    (z.natAbs.log2 : ℤ) - 1 else (z.natAbs.log2 : ℤ)) = e
  have hn : max (-149 : ℤ) (e-23) ≤ 0 := by split at he <;> omega
  have hd : max (-149 : ℤ) (e-23) = -(((-(max (-149 : ℤ) (e-23))).toNat : ℕ) : ℤ) := by omega
  conv_lhs => rw [hd]
  exact exact_integer_grid z _

/-- Full signed bytes attain the positive product at the pair of negative endpoints.
Both dots fit in INT32, and the K32 bound lies in the exact integer range of binary32. -/
theorem signed_int8_dot_widths :
    signedWidth (32 * 128^2) = 21 ∧ signedWidth (2560 * 128^2) = 27 ∧
    (-128 : ℤ) * (-128) = 128^2 ∧ 32 * 128^2 = (524288 : ℕ) ∧
    2560 * 128^2 = (41943040 : ℕ) ∧ 41943040 < (2^31 : ℕ) ∧ 524288 ≤ (2^24 : ℕ) ∧
    ∀ z : ℤ, z.natAbs ≤ 524288 → roundBinary32 z = z := by
  exact ⟨by decide +kernel, by decide +kernel, by decide, by decide, by decide, by decide,
    by decide, k32_conversion⟩

/-- A format with precision `f+1` and normal exponent interval `[emin, emin+span]`.
The sign is carried separately, so both zero encodings are present. -/
inductive Magnitude (f span : ℕ) where
  | subnormal (fraction : Fin (2^f))
  | normal (shift : Fin (span+1)) (fraction : Fin (2^f))

/-- Largest finite significand shifted to the largest normal exponent. -/
def maximumCoeff (f span : ℕ) := (2^(f+1) - 1) * 2^span

/-- Spacing between adjacent subnormal values, also the common operand quantum. -/
def quantum (f : ℕ) (emin : ℤ) : ℚ := 2 ^ (emin - f)

/-- Integer magnitude measured in units of the least positive subnormal. -/
def Magnitude.coeff {f span : ℕ} : Magnitude f span → ℕ
  | .subnormal a => a.val
  | .normal e a => (2^f + a.val) * 2^e.val

/-- Decode the unsigned operand from its exponent and explicit fraction bits. -/
def Magnitude.value {f span : ℕ} (emin : ℤ) : Magnitude f span → ℚ
  | .subnormal a => a.val * quantum f emin
  | .normal e a => ((2:ℚ)^f + a.val) * 2 ^ (emin + e.val - f)

/-- Apply the stored sign to the exact rational operand value. -/
def signedValue {f span : ℕ} (emin : ℤ) (x : Bool × Magnitude f span) :=
  if x.1 then -(x.2.value emin) else x.2.value emin

private theorem mag_lattice {f span : ℕ} (emin : ℤ) (x : Magnitude f span) :
    x.value emin = quantum f emin * x.coeff ∧ x.coeff ≤ maximumCoeff f span := by
  have powpos : 0 < 2^f := by positivity
  cases x with
  | subnormal a =>
    refine ⟨by simp [Magnitude.value, Magnitude.coeff, mul_comm], ?_⟩
    have h₁ : a.val ≤ 2^(f+1)-1 := by rw [pow_succ]; omega
    exact h₁.trans (Nat.le_mul_of_pos_right _ (by positivity))
  | normal e a =>
    constructor
    · simp only [Magnitude.value, Magnitude.coeff, quantum, Nat.cast_mul, Nat.cast_add,
        Nat.cast_pow, Nat.cast_ofNat]
      rw [show emin + ↑e.val - ↑f = (emin - ↑f) + ↑e.val by ring, zpow_add₀ (by norm_num : (2:ℚ) ≠ 0),
        zpow_natCast]
      ring
    · apply Nat.mul_le_mul _ (Nat.pow_le_pow_right (by decide : 0 < 2) (show e.val ≤ span by omega))
      rw [pow_succ]
      omega

private theorem one_mag (f span : ℕ) : ∃ x : Magnitude f span, x.coeff = 1 := by
  cases f with
  | zero => exact ⟨.normal 0 0, by simp [Magnitude.coeff]⟩
  | succ f => exact ⟨.subnormal ⟨1, by
        rw [pow_succ]
        have : 0 < 2^f := by positivity
        omega⟩, rfl⟩

private theorem max_mag (f span : ℕ) : ∃ x : Magnitude f span, x.coeff = maximumCoeff f span := by
  have h : 0 < 2^f := by positivity
  refine ⟨.normal (Fin.last span) ⟨2^f-1, by omega⟩, ?_⟩
  simp only [Magnitude.coeff, Fin.val_last, maximumCoeff, pow_succ]
  congr 1
  omega

/-- All finite signed operands and products lie on their respective integer lattices.
The smallest positive quantum and largest positive product coefficient are both realized. -/
theorem finite_format_product_lattice (f span : ℕ) (emin : ℤ) :
    (∀ x : Bool × Magnitude f span, ∃ z : ℤ,
      signedValue emin x = quantum f emin * z ∧ |z| ≤ maximumCoeff f span) ∧
    (∀ x y : Bool × Magnitude f span, ∃ z : ℤ,
      signedValue emin x * signedValue emin y = quantum f emin ^ 2 * z ∧
      |z| ≤ (maximumCoeff f span : ℤ)^2) ∧
    ∃ lo hi : Bool × Magnitude f span, signedValue emin lo = quantum f emin ∧
      signedValue emin hi = quantum f emin * maximumCoeff f span ∧
      signedValue emin lo ^ 2 = quantum f emin ^ 2 ∧
      signedValue emin hi ^ 2 = quantum f emin ^ 2 * (maximumCoeff f span : ℚ)^2 := by
  have operand (x : Bool × Magnitude f span) : ∃ z : ℤ,
      signedValue emin x = quantum f emin * z ∧ |z| ≤ maximumCoeff f span := by
    obtain ⟨b, a⟩ := x
    obtain ⟨hv, hb⟩ := mag_lattice emin a
    cases b
    · exact ⟨a.coeff, by simpa [signedValue] using hv, by simpa using hb⟩
    · exact ⟨-(a.coeff : ℤ), by simp [signedValue, hv], by simpa using hb⟩
  obtain ⟨lo, hl⟩ := one_mag f span
  obtain ⟨hi, hh⟩ := max_mag f span
  refine ⟨operand, ?_, ⟨false, lo⟩, ⟨false, hi⟩, ?_, ?_, ?_, ?_⟩
  · intro x y
    obtain ⟨i, hi, bi⟩ := operand x
    obtain ⟨j, hj, bj⟩ := operand y
    exact ⟨i*j, by rw [hi, hj, Int.cast_mul]; ring, by
      rw [abs_mul, sq]; exact mul_le_mul bi bj (abs_nonneg _) (by positivity)⟩
  · simp [signedValue, (mag_lattice emin lo).1, hl]
  · simp [signedValue, (mag_lattice emin hi).1, hh]
  · simp [signedValue, (mag_lattice emin lo).1, hl]
  · simp [signedValue, (mag_lattice emin hi).1, hh, mul_pow]

/-- Minimum widths of full-range binary16, BF16 and binary32 fixed-quantum product sums. -/
theorem k2560_ieee_dot_widths :
    signedWidth (2560 * maximumCoeff 10 29 ^ 2) = 93 ∧
    signedWidth (2560 * maximumCoeff 7 253 ^ 2) = 535 ∧
    signedWidth (2560 * maximumCoeff 23 253 ^ 2) = 567 := by decide +kernel

/-! ## Expert packets, projection stages and the original-slot ledger -/

/-- A decoded packet field specifies both byte operands and its own K32 support.
For an activation sum the second operand is one. -/
structure BlockField where
  /-- K positions contributing to this particular output field. -/
  support : Finset (Fin 32)
  /-- Decoded signed byte or coefficient at the first operand port. -/
  a : Fin 32 → ℤ
  /-- Decoded signed byte or coefficient at the second operand port. -/
  b : Fin 32 → ℤ
  /-- Both decoded magnitudes fit the full signed-byte magnitude budget. -/
  bytes : Bounded a b 128 128

/-- An integer engine selects a reduction tree on the declared support of each field. -/
abbrev Engine := (f : BlockField) → DotTree f.support

/-- Canonical unbounded sum of the declared paired byte products. -/
def scalarField (f : BlockField) := ∑ i ∈ f.support, f.a i * f.b i

/-- Signed INT32 word returned by the selected engine for a single field. -/
def engineField (e : Engine) (f : BlockField) := ((e f).machine 32 f.a f.b).toInt

/-- Every integer engine covering each field's paired support exactly once returns the
canonical packet, including half dots and correction subtotals with distinct supports. -/
theorem grouped_block_terms_eq (e : Engine) (fields : ι → BlockField) :
    engineField e ∘ fields = scalarField ∘ fields := by
  funext i
  let f := fields i
  exact ((int_tree_node_fits (e f) f.a f.b f.bytes).2.2 (by decide : 0 < 32)
    (by decide)).2.trans (int_tree_node_sum (e f) f.a f.b)

/-- A route's fixed projection program. Fields include block, partition and codebook
positions. The down descriptor depends on the quantized activation, including scale bits. -/
structure Expert (Field Word Quant : Type*) where
  /-- Integer packet descriptors for the gate projection. -/
  gateFields : Field → BlockField
  /-- Integer packet descriptors for the up projection. -/
  upFields : Field → BlockField
  /-- Interpret gate packets using the fixed contribution and partition tree. -/
  gate : (Field → ℤ) → Word
  /-- Interpret up packets using their fixed contribution and partition tree. -/
  up : (Field → ℤ) → Word
  /-- Fixed word implementation combining gate and up outputs. -/
  swiglu : Word → Word → Word
  /-- Publish the activation codes and scale words for the down projection. -/
  quantize : Word → Quant
  /-- Select down packet descriptors using the published quantized activation. -/
  downFields : Quant → Field → BlockField
  /-- Evaluate the down contribution tree in its prescribed order. -/
  down : Quant → (Field → ℤ) → Word

/-- Word observations made at the five boundaries of an expert projection. -/
structure Stages (Word Quant : Type*) where
  /-- Output of the gate projection. -/
  gate : Word
  /-- Output of the up projection. -/
  up : Word
  /-- Output of the SwiGLU primitive. -/
  activation : Word
  /-- Published quantized activation codes and scales. -/
  quantized : Quant
  /-- Output of the down projection. -/
  output : Word

variable {F W Q Col : Type*}

/-- Run one fixed expert program with the supplied integer packet producer. -/
def project (p : Expert F W Q) (producer : BlockField → ℤ) : Stages W Q :=
  let gate := p.gate (producer ∘ p.gateFields)
  let up := p.up (producer ∘ p.upFields)
  let act := p.swiglu gate up
  let q := p.quantize act
  ⟨gate, up, act, q, p.down q (producer ∘ p.downFields q)⟩

/-- Equality of integer producers propagates through the fixed contribution, merge,
activation, Q8 publication and down programs. The equality includes every stage word. -/
theorem expert_projection_pipeline_eq (p : Expert F W Q) (e : Engine) :
    project p (engineField e) = project p scalarField := by
  have h : engineField e = scalarField := grouped_block_terms_eq e id
  rw [h]

/-- Physical entries enumerate exactly the selected (row, original slot) keys.
The inverse enumeration locates the unique scatter writer at a consumed address. -/
def scatter {Key Entry : Type*} (live : Key → Prop) [DecidablePred live]
    (bucket : Entry ≃ {k // live k}) (write : Entry → Col → W) (masked : Key → Col → W)
    (k : Key) (c : Col) : W :=
  if h : live k then write (bucket.symm ⟨k, h⟩) c else masked k c

/-- Consume slots in increasing original slot order, starting from the serial initial word. -/
def slotFold {B S : ℕ} (step : W → W → W) (init : W)
    (ledger : Fin B × Fin S → Col → W) (r : Fin B) (c : Col) : W :=
  (List.finRange S).foldl (fun acc s => step acc (ledger (r,s) c)) init

/-- Unique scatter preserves the entire ledger, and an ascending original-slot fold
therefore preserves the serial result for every row and output column. -/
theorem scatter_slot_fold_eq {B S : ℕ} {Entry : Type*} (live : Fin B × Fin S → Prop)
    [DecidablePred live] (bucket : Entry ≃ {k // live k}) (write : Entry → Col → W)
    (masked serial : Fin B × Fin S → Col → W)
    (hw : ∀ e c, write e c = serial (bucket e).val c)
    (hm : ∀ k, ¬ live k → ∀ c, masked k c = serial k c) (step : W → W → W) (init : W) :
    scatter live bucket write masked = serial ∧
    slotFold step init (scatter live bucket write masked) = slotFold step init serial := by
  have eqn : scatter live bucket write masked = serial := by
    funext k c
    by_cases h : live k <;> simp [scatter, h, hw, hm]
  exact ⟨eqn, congrArg (slotFold step init) eqn⟩

/-- Addresses read by the final row program, including the separate shared expert. -/
inductive RowSource (P S : ℕ) (Col : Type*) where
  | zero
  | slot (row : Fin P) (s : Fin S) (col : Col)
  | shared (row : Fin P) (col : Col)

/-- The actual ordered addition tree followed by the shared-expert add and final publication. -/
def rowTerm {P S : ℕ} (r : Fin P) (c : Col) : RedTree (RowSource P S Col) Unit Unit :=
  let routed := (List.finRange S).foldl
    (fun acc s => RedTree.bin () acc (.leaf (.slot r s c))) (.leaf .zero)
  .un () (.bin () routed (.leaf (.shared r c)))

/-- The embedding selects live physical slots. All other physical positions may contain
arbitrary words, both for routed and for shared contributions. -/
noncomputable def rowAlgebra {B P S : ℕ} (row : Fin B ↪ Fin P)
    (ledger : Fin B × Fin S → Col → W) (shared : Fin B → Col → W)
    (padding : Fin P → Fin S → Col → W) (padShared : Fin P → Col → W)
    (zero : W) (add : W → W → W) (publish : W → W) : Algebra (RowSource P S Col) Unit Unit W where
  input
    | .zero => zero
    | .slot r s c => Function.extend row (fun j => ledger (j,s) c) (fun j => padding j s c) r
    | .shared r c => Function.extend row (fun j => shared j c) (fun j => padShared j c) r
  unary _ := publish
  binary _ := add

private theorem row_word {B P S : ℕ} (row : Fin B ↪ Fin P) (r : Fin B) (c : Col)
    (ledger : Fin B × Fin S → Col → W) (shared : Fin B → Col → W)
    (padding : Fin P → Fin S → Col → W) (padShared : Fin P → Col → W)
    (zero : W) (add : W → W → W) (publish : W → W) :
    eval (rowAlgebra row ledger shared padding padShared zero add publish) (rowTerm (row r) c) =
      publish (add (slotFold add zero ledger r c) (shared r c)) := by
  let A := rowAlgebra row ledger shared padding padShared zero add publish
  have fold := List.foldl_hom (eval A)
    (g₁ := fun acc (s : Fin S) => RedTree.bin () acc (.leaf (.slot (row r) s c)))
    (g₂ := fun acc s => add acc (ledger (r,s) c)) (l := List.finRange S) (init := .leaf .zero)
    (by intro a s; simp [eval, A, rowAlgebra, row.injective.extend_apply])
  change publish (add (eval A _) (A.input (.shared (row r) c))) = _
  rw [← fold]
  simp [A, rowAlgebra, eval, slotFold, row.injective.extend_apply]

/-- Any complete legal execution of the live row trees gathers the serial output word.
Expert buckets may choose different packet engines, the embedding may permute rows,
and both the masked-slot values and the physical padding are explicit. -/
theorem moe_grouped_eq_m1 {B P S : ℕ} {Entry : Type*} (row : Fin B ↪ Fin P)
    (live : Fin B × Fin S → Bool) (bucket : Entry ≃ {k // live k = true})
    (route : Fin B × Fin S → Col → Expert F W Q) (engine : Entry → Engine)
    (weight : Fin B × Fin S → W → W) (masked : Fin B × Fin S → Col → W)
    (shared : Fin B → Col → W) (padding : Fin P → Fin S → Col → W) (padShared : Fin P → Col → W)
    (add : W → W → W) (zero : W) (publish : W → W)
    (G : DAG (RowSource P S Col) Unit Unit n) (root : Fin P → Col → Fin n)
    (layout : ∀ r c, unfoldAt G (root (row r) c) = rowTerm (row r) c)
    (vs : List (Fin n)) (s : Fin n → Option W) (full : ∀ r c, root (row r) c ∈ vs) :
    let write := fun e c => weight (bucket e).val ((project (route (bucket e).val c)
      (engineField (engine e))).output)
    let serial := fun k c => if live k then weight k ((project (route k c) scalarField).output)
      else masked k c
    let ledger := scatter (fun k => live k = true) bucket write masked
    Run G (rowAlgebra row ledger shared padding padShared zero add publish) vs s →
    ∀ r c, s (root (row r) c) = some (publish (add (slotFold add zero serial r c) (shared r c))) := by
  intro write serial ledger run r c
  have he := scatter_slot_fold_eq (fun k => live k = true) bucket write masked serial (by
    intro e c
    simp [write, serial, (bucket e).property, expert_projection_pipeline_eq]) (by
    intro k hk c
    simp [serial, hk]) add zero
  rw [batch_embedding_eq_m1 row G _ root _ layout run full, row_word, show ledger = serial from he.1]

/-! ## Worker time, dependency paths and frontier costs -/

/-- Fraction of available wave slots occupied by jobs, defined for nonempty batches. -/
def utilization (N S : ℕ) : Option ℚ := if N = 0 then none else some (waveEfficiency N S)

/-- Quotient and remainder place the jobs injectively in the minimum number of waves.
The time and utilization use elapsed worker slots, with an empty utilization for zero jobs. -/
theorem equal_job_wave_law (N S : ℕ) (hS : 0 < S) (τ : ℝ) (ht : 0 < τ) :
    (∃ pack : Fin N ↪ Fin (passes N S) × Fin S,
      ∀ i, ((pack i).1.val, (pack i).2.val) = (i.val / S, i.val % S)) ∧
    (∀ q, Nonempty (Fin N ↪ Fin q × Fin S) → (passes N S : ℝ)*τ ≤ q*τ) ∧
    (N = 0 → (passes N S : ℝ)*τ = 0 ∧ utilization N S = none) ∧
    (0 < N → utilization N S = some (N / ((S:ℚ) * passes N S)) ∧
      (N:ℝ)*τ / (S*((passes N S : ℝ)*τ)) = (waveEfficiency N S : ℝ)) := by
  have cap := (passes_le_iff N S (passes N S) hS).1 le_rfl
  let pack (i : Fin N) : Fin (passes N S) × Fin S :=
    (⟨i.val/S, (Nat.div_lt_iff_lt_mul hS).2 (i.isLt.trans_le cap)⟩, ⟨_, Nat.mod_lt i.val hS⟩)
  have inj : Function.Injective pack := by
    intro i j h
    have hq := congrArg (fun p : Fin (passes N S) × Fin S => p.1.val) h
    have hr := congrArg (fun p : Fin (passes N S) × Fin S => p.2.val) h
    apply Fin.ext
    calc
      _ = S * (i.val/S) + i.val%S := (Nat.div_add_mod ..).symm
      _ = S * (j.val/S) + j.val%S := congrArg₂ (fun q r => S*q+r) hq hr
      _ = _ := Nat.div_add_mod ..
  refine ⟨⟨⟨pack, inj⟩, fun _ => rfl⟩, ?_, ?_, ?_⟩
  · rintro q ⟨e⟩
    apply mul_le_mul_of_nonneg_right _ ht.le
    exact_mod_cast (passes_le_iff N S q hS).2 (by simpa using Fintype.card_le_of_embedding e)
  · rintro rfl
    simp [passes_zero _ hS, utilization]
  · intro h
    refine ⟨by simp [utilization, h.ne', waveEfficiency], ?_⟩
    have pw : 0 < passes N S := by
      by_contra! hz
      simp [Nat.eq_zero_of_le_zero hz] at cap
      omega
    have posW : (0:ℝ) < passes N S := by exact_mod_cast pw
    have posS : (0:ℝ) < S := by exact_mod_cast hS
    simp only [waveEfficiency, Rat.cast_div, Rat.cast_mul, Rat.cast_natCast]
    field_simp

/-- A nonpreemptive schedule in event coordinates. The real length of each interval
between consecutive events is arbitrary and positive. All jobs occupy contiguous intervals. -/
structure Schedule (Job : Type*) [Fintype Job] (workers horizon : ℕ) where
  /-- Index of the event at which a job begins. -/
  start : Job → ℕ
  /-- Index of the event at which a job finishes. -/
  stop : Job → ℕ
  /-- Every job occupies at least one event interval. -/
  length_pos : ∀ v, start v < stop v
  /-- All completion events lie inside the horizon. -/
  within : ∀ v, stop v ≤ horizon
  /-- A nonempty horizon ends at a job completion. -/
  last : horizon = 0 ∨ ∃ v, stop v = horizon
  /-- Immediate dependency predecessors of a job. -/
  pred : Job → Finset Job
  /-- Every predecessor finishes before or at the consumer’s start. -/
  precedes : ∀ v u, u ∈ pred v → stop u ≤ start v
  /-- Real time separating event index `i` from its successor. -/
  delta : ℕ → ℝ
  /-- Distinct successive events enclose a positive duration. -/
  positive : ∀ i, 0 < delta i
  /-- At every time the number of running jobs fits the worker pool. -/
  capacity : ∀ i, (univ.filter (fun v => start v ≤ i ∧ i < stop v)).card ≤ workers

variable {Job : Type*} [Fintype Job] [DecidableEq Job] {S H : ℕ}

/-- Jobs in a set that occupy the half-open event interval beginning at index `i`. -/
def Schedule.busy (s : Schedule Job S H) (C : Finset Job) (i : ℕ) :=
  C.filter fun v => s.start v ≤ i ∧ i < s.stop v

/-- Sum of real interval lengths while a job runs. -/
noncomputable def Schedule.duration (s : Schedule Job S H) (v : Job) :=
  ∑ i ∈ range H, if s.start v ≤ i ∧ i < s.stop v then s.delta i else 0

/-- Total running time summed over the chosen jobs. -/
noncomputable def Schedule.work (s : Schedule Job S H) (C : Finset Job) := ∑ v ∈ C, s.duration v

/-- Sum of all event intervals from time zero through the last completion. -/
noncomputable def Schedule.elapsed (s : Schedule Job S H) := ∑ i ∈ range H, s.delta i

/-- Dependency paths, with an optional final vertex to include the empty path. -/
inductive Chain (s : Schedule Job S H) : Option Job → Finset Job → Prop
  | nil : Chain s none ∅
  | one (v : Job) : Chain s (some v) {v}
  | next {u v C} : Chain s (some u) C → u ∈ s.pred v → Chain s (some v) (insert v C)

private noncomputable def paths (s : Schedule Job S H) : Finset (Finset Job) := by
  classical
  exact univ.filter fun C => ∃ last, Chain s last C

private theorem mem_paths (s : Schedule Job S H) (C : Finset Job) :
    C ∈ paths s ↔ ∃ last, Chain s last C := by classical simp [paths]

private theorem paths_nonempty (s : Schedule Job S H) : (paths s).Nonempty :=
  ⟨∅, (mem_paths s _).2 ⟨none, .nil⟩⟩

/-- Maximum weighted path length of the dependency DAG, including the zero-length path. -/
noncomputable def Schedule.span (s : Schedule Job S H) :=
  (paths s).sup' (paths_nonempty s) s.work

/-- A ready job waiting to start implies every worker is busy. -/
def WorkConserving (s : Schedule Job S H) : Prop :=
  ∀ i v, i < s.start v → (∀ u ∈ s.pred v, s.stop u ≤ i) → (s.busy univ i).card = S

omit [DecidableEq Job] in
private theorem work_by_slot (s : Schedule Job S H) (C : Finset Job) :
    s.work C = ∑ i ∈ range H, ((s.busy C i).card : ℝ) * s.delta i := by
  unfold Schedule.work Schedule.duration
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  rw [← sum_filter]
  simp [Schedule.busy]

private theorem path_slots {s : Schedule Job S H} {last : Option Job} {C}
    (h : Chain s last C) :
    (∀ v ∈ C, ∀ u, last = some u → s.stop v ≤ s.stop u) ∧ ∀ i, (s.busy C i).card ≤ 1 := by
  induction h with
  | nil => simp [Schedule.busy]
  | one v =>
    refine ⟨by simp, fun i => ?_⟩
    exact (card_filter_le ..).trans (by simp)
  | @next u v C _ edge ih =>
    have before (j) (hj : j ∈ C) := (ih.1 j hj u rfl).trans (s.precedes v u edge)
    constructor
    · intro j hj k hk
      cases hk
      rcases mem_insert.mp hj with rfl | hj
      · exact le_rfl
      · exact (before j hj).trans (s.length_pos v).le
    · intro i
      by_cases hv : s.start v ≤ i ∧ i < s.stop v
      · apply card_le_one_iff.2
        have only (x) (hx : x ∈ s.busy (insert v C) i) : x = v := by
          obtain ⟨hm, _, hi⟩ := mem_filter.mp hx
          exact (mem_insert.mp hm).resolve_right fun h => (hi.trans_le (before x h)).not_ge hv.1
        intro a b ha hb
        exact (only a ha).trans (only b hb).symm
      · simpa [Schedule.busy, filter_insert, hv] using ih.2 i

/-- Worker capacity and nonoverlap along every dependency path lower-bound elapsed time. -/
theorem precedence_work_span_lower (s : Schedule Job S H) (hS : 0 < S) :
    s.work univ / S ≤ s.elapsed ∧ s.span ≤ s.elapsed := by
  have positiveS : (0:ℝ) < S := by exact_mod_cast hS
  constructor
  · rw [div_le_iff₀ positiveS, work_by_slot, Schedule.elapsed, sum_mul]
    exact sum_le_sum fun i _ => by
      rw [mul_comm (s.delta i)]
      exact mul_le_mul_of_nonneg_right (by exact_mod_cast s.capacity i) (s.positive i).le
  · apply Finset.sup'_le
    intro C hc
    obtain ⟨_, h⟩ := (mem_paths s C).1 hc
    rw [work_by_slot]
    exact sum_le_sum fun i _ => by
      simpa using mul_le_mul_of_nonneg_right (show ((s.busy C i).card : ℝ) ≤ 1 by
        exact_mod_cast (path_slots h).2 i) (s.positive i).le

private theorem chain_cover (s : Schedule Job S H) (wc : WorkConserving s) (v : Job) :
    ∃ C, Chain s (some v) C ∧ ∀ i < s.stop v,
      (s.busy univ i).card < S → (s.busy C i).Nonempty := by
  have running (C : Finset Job) (hv : v ∈ C) (i : ℕ) (lo : s.start v ≤ i) (hi : i < s.stop v) :
      (s.busy C i).Nonempty := ⟨v, mem_filter.mpr ⟨hv, lo, hi⟩⟩
  by_cases hp : (s.pred v).Nonempty
  · obtain ⟨u, hu, latest⟩ := (s.pred v).exists_max_image s.stop hp
    have earlierStop := (s.precedes v u hu).trans_lt (s.length_pos v)
    obtain ⟨C, chain, cover⟩ := chain_cover s wc u
    refine ⟨insert v C, .next chain hu, fun i hi idle => ?_⟩
    by_cases now : s.start v ≤ i
    · exact running _ (mem_insert_self ..) i now hi
    · have prior : i < s.stop u := by
        by_contra! h
        exact idle.ne (wc i v (by omega) (fun j hj => (latest j hj).trans h))
      obtain ⟨j, hj⟩ := cover i prior idle
      exact ⟨j, filter_subset_filter _ (subset_insert _ _) hj⟩
  · refine ⟨{v}, .one v, fun i hi idle => ?_⟩
    apply running _ (mem_singleton_self _) _ _ hi
    by_contra! wait
    exact idle.ne (wc i v wait (fun j hj => (hp ⟨j, hj⟩).elim))
termination_by s.stop v

/-- Tracing a last finisher through latest-finishing predecessors gives a single dependency
path covering every interval with an idle worker. Its running time pays for all idle slots. -/
theorem list_idle_time_charge (s : Schedule Job S H) (wc : WorkConserving s) (hS : 0 < S) :
    ∃ last C, Chain s last C ∧ (S:ℝ) * s.elapsed - s.work univ ≤ (S-1:ℝ) * s.work C := by
  have cover : ∃ last C, Chain s last C ∧ ∀ i < H,
      (s.busy univ i).card < S → (s.busy C i).Nonempty := by
    rcases s.last with hz | ⟨v, hv⟩
    · exact ⟨none, ∅, .nil, fun i hi => by omega⟩
    · obtain ⟨C, hc, h⟩ := chain_cover s wc v
      exact ⟨some v, C, hc, by simpa [hv] using h⟩
  obtain ⟨last, C, hc, hit⟩ := cover
  refine ⟨last, C, hc, ?_⟩
  rw [Schedule.elapsed, work_by_slot, work_by_slot, mul_sum, mul_sum, ← sum_sub_distrib]
  apply sum_le_sum
  intro i hi
  rw [← sub_mul, ← mul_assoc]
  apply mul_le_mul_of_nonneg_right _ (s.positive i).le
  have cap := s.capacity i
  change (s.busy univ i).card ≤ S at cap
  have hs : (0:ℝ) ≤ S-1 := sub_nonneg.mpr (by exact_mod_cast hS)
  rcases cap.eq_or_lt with eqn | lt
  · rw [eqn, sub_self]
    positivity
  · have nonempty := hit i (mem_range.mp hi) lt
    have one : (1:ℝ) ≤ (s.busy C i).card := by exact_mod_cast nonempty.card_pos
    have full : 1 ≤ (s.busy univ i).card :=
      nonempty.card_pos.trans_le (card_le_card (filter_subset_filter _ (subset_univ C)))
    have full' : (1:ℝ) ≤ (s.busy univ i).card := by exact_mod_cast full
    linarith [mul_le_mul_of_nonneg_left one hs]

/-- For `k+1` workers, the unit jobs have a wave and worker index. The final job
occupies the last event interval on its own and has duration `k+1`. -/
abbrev SharpJob (k : ℕ) := Option (Fin k × Fin (k+1))

private def sharpStart (k : ℕ) : SharpJob k → ℕ
  | none => k
  | some (wave, _) => wave.val

private theorem sharp_load (k i : ℕ) :
    ((univ : Finset (SharpJob k)).filter fun v =>
      sharpStart k v ≤ i ∧ i < sharpStart k v + 1).card =
      if i < k then k+1 else if i = k then 1 else 0 := by
  by_cases h : i < k
  · rw [ite_eq_left h]
    trans (univ : Finset (Fin (k+1))).card
    · apply card_bij' (fun (v : SharpJob k) _ => (v.map Prod.snd).getD 0)
        (fun j _ => some ((⟨i,h⟩ : Fin k), j))
      · simp
      · simp [sharpStart]
      · intro v hv
        cases v with
        | none => simp [sharpStart, h.not_ge] at hv
        | some p =>
          obtain ⟨w, j⟩ := p
          have eqval : i = w.val := by
            obtain ⟨_, hlo, hhi⟩ := mem_filter.mp hv
            change w.val ≤ i at hlo
            change i < w.val + 1 at hhi
            omega
          have eqw : (⟨i,h⟩ : Fin k) = w := Fin.ext eqval
          simp [eqw]
      · simp
    · simp
  · rw [ite_eq_right h]
    by_cases hi : i = k
    · subst i
      have eqn : (univ.filter fun v : SharpJob k =>
          sharpStart k v ≤ k ∧ k < sharpStart k v + 1) = {none} := by
        ext v
        cases v with
        | none => simp [sharpStart]
        | some p => simp [sharpStart, p.1.isLt.not_ge]
      rw [eqn]; simp
    · rw [ite_eq_right hi, card_eq_zero]
      apply eq_empty_iff_forall_notMem.mpr
      intro v
      cases v with
      | none => simp [sharpStart]; omega
      | some p => simp [sharpStart]; omega

/-- Schedule all independent unit jobs in full waves before starting the long job. -/
noncomputable def sharpSchedule (k : ℕ) : Schedule (SharpJob k) (k+1) (k+1) where
  start := sharpStart k
  stop v := sharpStart k v + 1
  length_pos _ := Nat.lt_succ_self _
  within v := by cases v with
                 | none => rfl
                 | some p => exact Nat.succ_le_succ p.1.isLt.le
  last := .inr ⟨none, rfl⟩
  pred _ := ∅
  precedes _ _ := by simp
  delta i := if i < k then 1 else k+1
  positive i := by split <;> positivity
  capacity i := by rw [sharp_load]; split_ifs <;> omega

private theorem sharp_conserves (k : ℕ) : WorkConserving (sharpSchedule k) := by
  intro i v hi _
  have bound : sharpStart k v ≤ k := by cases v with
                                        | none => exact le_rfl
                                        | some p => exact p.1.isLt.le
  exact (sharp_load k i).trans (ite_eq_left (hi.trans_le bound))

private theorem sharp_times (k : ℕ) :
    (sharpSchedule k).work univ = ((k:ℝ)+1)^2 ∧ (sharpSchedule k).span = k+1 ∧
    (sharpSchedule k).elapsed = 2*((k:ℝ)+1)-1 := by
  let s := sharpSchedule k
  have dur (v : SharpJob k) : s.duration v = s.delta (s.start v) := by
    have mem : s.start v ∈ range (k+1) := mem_range.mpr ((s.length_pos v).trans_le (s.within v))
    unfold Schedule.duration
    have test (i) : (s.start v ≤ i ∧ i < s.stop v) ↔ s.start v = i := by
      change (sharpStart k v ≤ i ∧ i < sharpStart k v + 1) ↔ sharpStart k v = i
      omega
    simp [test, mem]
  have w : s.work univ = ((k:ℝ)+1)^2 := by
    simp only [Schedule.work, dur, Fintype.sum_option]
    simp [s, sharpSchedule, sharpStart, sq]
    ring
  have hlen {last C} (path : Chain s last C) : s.work C ≤ k+1 := by
    cases path with
    | nil => simp [Schedule.work]; positivity
    | one v =>
      simp only [Schedule.work, sum_singleton, dur]
      change (if sharpStart k v < k then (1:ℝ) else k+1) ≤ k+1
      split <;> simp
    | next _ edge => simp [s, sharpSchedule] at edge
  have longest : s.work {none} = k+1 := by
    rw [Schedule.work, sum_singleton, dur]
    simp [s, sharpSchedule, sharpStart]
  have d : s.span = k+1 := by
    apply le_antisymm
    · apply sup'_le
      intro C h
      obtain ⟨last, path⟩ := (mem_paths s C).1 h
      exact hlen path
    · rw [← longest]
      exact le_sup' s.work ((mem_paths s _).2 ⟨some none, .one none⟩)
  refine ⟨w, d, ?_⟩
  simp only [Schedule.elapsed, sum_range_succ, sharpSchedule, lt_irrefl, ite_false]
  rw [sum_congr rfl (g := fun _ => (1:ℝ)) (fun i hi => ite_eq_left (mem_range.mp hi))]
  simp
  ring

/-- Graham's two lower bounds and list-schedule upper bound. For every positive worker
count the unit waves followed by one long ready job attain the upper bound. -/
theorem graham_list_makespan (s : Schedule Job S H) (wc : WorkConserving s) (hS : 0 < S) :
    max (s.work univ / S) s.span ≤ s.elapsed ∧
    s.elapsed ≤ s.work univ / S + (1-1/(S:ℝ))*s.span ∧
    ∀ k : ℕ, WorkConserving (sharpSchedule k) ∧
      (sharpSchedule k).work univ = ((k:ℝ)+1)^2 ∧ (sharpSchedule k).span = k+1 ∧
      (sharpSchedule k).elapsed = 2*((k:ℝ)+1)-1 := by
  obtain ⟨lo, span⟩ := precedence_work_span_lower s hS
  obtain ⟨last, C, hc, charge⟩ := list_idle_time_charge s wc hS
  have upper : s.work C ≤ s.span := le_sup' s.work ((mem_paths s C).2 ⟨last, hc⟩)
  have pos : (0:ℝ) < S := by exact_mod_cast hS
  have coeff : (0:ℝ) ≤ S-1 := sub_nonneg.mpr (by exact_mod_cast hS)
  refine ⟨max_le lo span, ?_, fun k => ⟨sharp_conserves k, sharp_times k⟩⟩
  apply (le_of_mul_le_mul_left (a := (S:ℝ)) _ pos)
  field_simp
  nlinarith [mul_le_mul_of_nonneg_left upper coeff]

/-- Exact strict and tie tests after cancellation of the common join waves. -/
theorem frontier_split_crossover (B k S : ℕ) (hS : 0 < S) (τ J cut sync : ℝ) :
    let overhead := ((k-1 : ℕ):ℝ)*cut + sync
    let owner := (passes B S : ℝ)*(k*τ+J)
    let split := (passes (B*k) S : ℝ)*τ + (passes B S : ℝ)*J + overhead
    let saved := k * passes B S - passes (B*k) S
    (split < owner ↔ overhead < τ*saved) ∧ (split = owner ↔ overhead = τ*saved) ∧
    saved = k*(S*passes B S-B)/S := by
  dsimp only
  obtain ⟨hle, heq⟩ := StreamKPipelineAndLatticeLUT.stream_savings B k hS
  simp only [StreamKPipelineAndLatticeLUT.streamTime, StreamKPipelineAndLatticeLUT.dpTime,
    Nat.mul_comm (passes B S) k] at hle heq
  rw [Nat.cast_sub hle, Nat.cast_mul]
  exact ⟨by constructor <;> intro h <;> linarith, by constructor <;> intro h <;> linarith,
    by simpa [Nat.mul_comm k] using heq⟩

/-- Original and split utilization, ready jobs, split waves, and saved frontier waves. -/
def frontierCase (B S : ℕ) : ℚ × ℕ × ℕ × ℚ × ℕ :=
  (waveEfficiency B S, 16*B, passes (16*B) S, waveEfficiency (16*B) S,
    16*passes B S - passes (16*B) S)

/-- The six hardware cases for a 16-way canonical frontier. The last coordinate is the
strict crossover in units of one frontier job's duration. -/
theorem hardware_frontier_cases :
    frontierCase 1 82 = (1/82,16,1,8/41,15) ∧ frontierCase 8 82 = (4/41,128,2,32/41,14) ∧
    frontierCase 1 60 = (1/60,16,1,4/15,15) ∧ frontierCase 8 60 = (2/15,128,3,32/45,13) ∧
    frontierCase 1 132 = (1/132,16,1,4/33,15) ∧ frontierCase 8 132 = (2/33,128,1,32/33,15) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide +kernel

/-! ## Binary32 and exceptional-word counterexamples -/

/-- Finite binary32 round-to-nearest with its positive exact-cancellation zero encoded
as a word. Only finite, in-range arguments occur in the witnesses below. -/
def rnWord (x : ℚ) : BitVec 32 :=
  let y := roundBinary32 x
  if y = 0 then 0 else
    let guess : ℤ := (y.num.natAbs.log2 : ℤ) - y.den.log2
    let e := if |y| < (2:ℚ)^guess then guess-1 else guess
    let significand := ⌊|y| / (2:ℚ)^(max (-149 : ℤ) (e-23))⌋₊
    let mag := if e < -126 then significand else (e+127).toNat * 2^23 + (significand-2^23)
    BitVec.ofNat 32 ((if y < 0 then 2^31 else 0) + mag)

/-- One binary32 round-to-nearest, ties-to-even addition. -/
def rnAdd (x y : ℚ) := roundBinary32 (x+y)

/-- Ordered binary32 additions beginning at positive zero. -/
def rnFold (xs : List ℚ) := xs.foldl rnAdd 0

/-- Restarting an FMA suffix from zero drops the live accumulator. The exact suffix
falls below the spacing-two binade, changing the final binary32 word. -/
theorem midchain_zero_restart_counterexample :
    let h : ℚ := 2^24
    let fma1 := fun x acc => roundBinary32 (1*x + acc)
    let serial := fma1 (-h) (fma1 1 (fma1 h 0))
    let suffix := fma1 (-h) (fma1 1 0)
    [rnWord h, rnWord 1, rnWord (-h)] = [0x4b800000, 0x3f800000, 0xcb800000] ∧
    suffix = -16777215 ∧ rnWord serial = 0 ∧ rnWord (rnAdd (fma1 h 0) suffix) = 0x3f800000 := by
  decide +kernel

/-- Contiguous ceiling-sized K32 partitions, each initialized at zero, followed by the
ascending zero-initialized merge. Surplus partitions contribute zero. -/
def partitionFold (p : ℕ) (blocks : List ℚ) : ℚ :=
  let width := passes blocks.length p
  rnFold ((List.range p).map fun j => rnFold (((blocks.drop (j*width)).take width)))

/-- Twenty K32 contributions with the three nonzeros in blocks 0, 10 and 12. -/
def tpBlocks : List ℚ := (List.range 20).map fun i =>
  if i = 0 then 2^24 else if i = 10 then 1 else if i = 12 then -(2^24) else 0

/-- One 640-wide call and two 320-wide calls use different partition resets and merges
on the very same twenty block contributions. -/
theorem tp_640_vs_two_320_counterexample :
    let full := partitionFold 16 tpBlocks
    let left := partitionFold 10 (tpBlocks.take 10)
    let right := partitionFold 10 (tpBlocks.drop 10)
    left = 2^24 ∧ right = -16777215 ∧ rnWord full = 0 ∧ rnWord (rnAdd left right) = 0x3f800000 := by
  decide +kernel

/-- Swapping two atomic arrivals preserves every weighted route and changes the result word. -/
theorem floating_atomic_route_order_counterexample :
    let h : ℚ := 2^24
    [h, 1, -h].Perm [h, -h, 1] ∧
    rnWord (rnFold [h, 1, -h]) = 0 ∧ rnWord (rnFold [h, -h, 1]) = 0x3f800000 := by
  exact ⟨.cons _ (.swap ..), by decide +kernel, by decide +kernel⟩

/-- A finite signed binary16 operand with ten fraction bits and thirty normal exponents. -/
abbrev Half := Bool × Magnitude 10 29

/-- Exact rational products of a tile’s signed binary16 operand pairs. -/
def mmaProducts (tile : List (Half × Half)) : List ℚ :=
  tile.map fun (a,b) => signedValue (-14) a * signedValue (-14) b

/-- The result relation permits any permutation of the exact products before the rounded fold. -/
def PermittedMMA (tile : List (Half × Half)) (word : BitVec 32) : Prop :=
  ∃ order, order.Perm (mmaProducts tile) ∧ rnWord (rnFold order) = word

/-- One sixteen-lane tile with three nonzero products and thirteen zero products. -/
def halfTile : List (Half × Half) :=
  let large : Half := (false, .normal 26 0)
  let negLarge : Half := (true, .normal 26 0)
  let one : Half := (false, .normal 14 0)
  let zero : Half := (false, .subnormal 0)
  [(large, large), (one, one), (negLarge, large)] ++ List.replicate 13 (zero,zero)

/-- On the same sixteen binary16 operand pairs the permissive relation allows two
distinct binary32 outputs, even with exact products and fixed ties-to-even rounding. -/
theorem floating_mma_order_underspecified :
    halfTile.length = 16 ∧ PermittedMMA halfTile 0 ∧ PermittedMMA halfTile 0x3f800000 ∧
    (0 : BitVec 32) ≠ 0x3f800000 := by
  let h : ℚ := 2^24
  let zeros := List.replicate 13 (0:ℚ)
  have words : mmaProducts halfTile = h :: 1 :: (-h) :: zeros := by decide +kernel
  refine ⟨by decide, ⟨_, List.Perm.refl _, by rw [words]; decide +kernel⟩, ?_, by decide⟩
  exact ⟨h :: (-h) :: 1 :: zeros, by rw [words]; exact .cons _ (.swap ..), by decide +kernel⟩

/-- Numerical maximum distinguishes signaling and quiet NaNs before selecting a number. -/
inductive MaxClass where
  | signaling
  | quiet
  | number (n : ℕ)
  deriving DecidableEq

/-- Quiet a signaling input, prefer a number to a quiet NaN, and compare ordinary magnitudes. -/
def numericalMax : MaxClass → MaxClass → MaxClass
  | .signaling, _ | _, .signaling => .quiet
  | .quiet, x | x, .quiet => x
  | .number x, .number y => .number (max x y)

/-- Classify a nonnegative binary32 NaN by its exponent, payload and quiet bit. -/
def nanClass (word : BitVec 32) : Option MaxClass :=
  if word.toNat / 2^23 % 256 = 255 ∧ word.toNat % 2^23 ≠ 0 then
    some (if word.toNat % 2^23 < 2^22 then .signaling else .quiet)
  else none

/-- The signaling payload changes the result under reassociation. Appending 29 zero
magnitudes embeds both roots in a K32 reduction and gives different rounded Q8 scales. -/
theorem exceptional_max_reassociation_counterexample :
    let M := numericalMax
    let s := MaxClass.signaling
    let l := M (M (.number 254) s) (.number 127)
    let r := M (.number 254) (M s (.number 127))
    let pad := fun x => (List.replicate 29 (MaxClass.number 0)).foldl M x
    let scale := fun x : ℚ => rnWord (x * roundBinary32 (1/127))
    nanClass 0x7f800001 = some s ∧ l = .number 127 ∧ r = .number 254 ∧
    pad l = .number 127 ∧ pad r = .number 254 ∧ scale 127 = 0x3f800000 ∧ scale 254 = 0x40000000 := by
  decide +kernel

end MLResearch.CanonicalDecodeDAGAndExactMoE
