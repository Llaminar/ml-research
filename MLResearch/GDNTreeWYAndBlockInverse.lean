/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Data.Matrix.Block
import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Nat.Choose.Basic

/-!
# Tree-WY verification and block inversion for gated delta networks

The tree solve projects the initial state once and reconstructs only the accepted path.
The inverse identities hold in exact arithmetic. Separate theorems bound binary32 storage
error and evaluate rounded FMA schedules on exactly representable coherent inputs.
-/

namespace MLResearch.GDNTreeWYAndBlockInverse

open scoped BigOperators

/-! ## Exact tree recurrence and path reconstruction -/

/-- Topologically numbered speculative nodes with their GDN inputs. -/
structure Tree (B d : ℕ) where
  /-- Construct a tree from a parent map, its order proof, and node inputs. -/
  mk ::
  /-- A missing parent denotes the common initial state. -/
  parent : Fin B → Option (Fin B)
  /-- Every parent precedes its child in the numbering. -/
  earlier : ∀ {u p}, parent u = some p → p.val < u.val
  /-- Per-node multiplicative state decay. -/
  lam : Fin B → ℝ
  /-- Per-node residual gate. -/
  beta : Fin B → ℝ
  /-- Key vector at each node. -/
  k : Fin B → Fin d → ℝ
  /-- Value vector at each node. -/
  v : Fin B → Fin d → ℝ
  /-- Readout query at each node. -/
  q : Fin B → Fin d → ℝ

variable {B d : ℕ}

/-- A head state indexed by key and value coordinates, respectively. -/
abbrev State (d : ℕ) := Fin d → Fin d → ℝ

/-- Fold one root-to-node path in topological order. -/
def pathFold {α : Type*} (T : Tree B d) (base : α) (f : Fin B → α → α) (u : Fin B) : α :=
  match _h : T.parent u with
  | none => f u base
  | some p => f u (pathFold T base f p)
termination_by u.val
decreasing_by exact T.earlier _h

/-- Read the parent's value, with a specified value before the first node. -/
def inherited {α : Type*} (T : Tree B d) (base : α) (f : Fin B → α) (u : Fin B) : α :=
  (T.parent u).elim base f

private theorem fold_step {α : Type*} (T : Tree B d) (base : α) (f : Fin B → α → α)
    (u : Fin B) : pathFold T base f u = f u (inherited T base (pathFold T base f) u) := by
  rw [pathFold]
  cases h : T.parent u <;> simp [inherited, h]

private theorem path_induction (T : Tree B d) {P : Fin B → Prop}
    (step : ∀ u, (∀ p, T.parent u = some p → P p) → P u) (u : Fin B) : P u :=
  step u fun p _h => path_induction T step p
termination_by u.val
decreasing_by exact T.earlier _h

/-- Inclusive ancestor set of a node. -/
def ancFinset (T : Tree B d) : Fin B → Finset (Fin B) :=
  pathFold T ∅ insert

/-- Ancestors inherited from the parent, excluding the current node. -/
def priorAnc (T : Tree B d) := inherited T ∅ (ancFinset T)

/-- The second node lies on the first node's path, including its endpoint. -/
def IsAnc (T : Tree B d) (u v : Fin B) : Prop := v ∈ ancFinset T u

/-- The second node is an ancestor distinct from the endpoint. -/
def StrictAnc (T : Tree B d) (u v : Fin B) : Prop := IsAnc T u v ∧ v ≠ u

private theorem anc_step (T : Tree B d) (u : Fin B) :
    ancFinset T u = insert u (priorAnc T u) := fold_step T _ _ u

private theorem anc_le (T : Tree B d) (u : Fin B) :
    ∀ x ∈ ancFinset T u, x.val ≤ u.val := by
  apply path_induction T _ u
  intro w ih x hx
  rw [anc_step, Finset.mem_insert] at hx
  rcases hx with rfl | hx
  · exact le_rfl
  · cases h : T.parent w with
    | none => simp [priorAnc, inherited, h] at hx
    | some p =>
      exact (ih p h x (by simpa [priorAnc, inherited, h] using hx)).trans (T.earlier h).le

private theorem prior_lt (T : Tree B d) {u x : Fin B} (hx : x ∈ priorAnc T u) :
    x.val < u.val := by
  cases h : T.parent u with
  | none => simp [priorAnc, inherited, h] at hx
  | some p =>
    exact lt_of_le_of_lt (anc_le T p x (by simpa [priorAnc, inherited, h] using hx)) (T.earlier h)

private theorem strict_iff (T : Tree B d) (u x : Fin B) :
    StrictAnc T u x ↔ x ∈ priorAnc T u := by
  simp only [StrictAnc, IsAnc, anc_step, Finset.mem_insert]
  constructor
  · rintro ⟨h, hn⟩
    exact h.resolve_left hn
  · intro h
    exact ⟨Or.inr h, fun e => (prior_lt T h).ne (congrArg Fin.val e)⟩

/-- Decide strict ancestry by testing finite path membership. -/
instance (T : Tree B d) (u v : Fin B) : Decidable (StrictAnc T u v) :=
  inferInstanceAs (Decidable (v ∈ ancFinset T u ∧ v ≠ u))

/-- Product of decays on the full path, including the first node. -/
noncomputable def cumDecay (T : Tree B d) := pathFold T 1 (fun u a => T.lam u * a)

/-- Product of decays strictly after the ancestor up to the endpoint, zero off the path. -/
noncomputable def pathDecay (T : Tree B d) (v : Fin B) :=
  pathFold T (0 : ℝ) (fun w a => if v = w then 1 else T.lam w * a)

/-- Finite-dimensional real dot product. -/
noncomputable def dot {n : ℕ} (x y : Fin n → ℝ) := ∑ i, x i * y i

/-- Gated residual after decaying the incoming state. -/
noncomputable def correction (lam beta : ℝ) (k v : Fin d → ℝ) (S : State d) (j : Fin d) :=
  beta * (v j - ∑ i, (lam * S i j) * k i)

/-- One gated delta update, with the key coordinate first. -/
noncomputable def stepGDN (lam beta : ℝ) (k v : Fin d → ℝ) (S : State d) : State d :=
  fun i j => lam * S i j + k i * correction lam beta k v S j

/-- Exact recurrent state after processing the node. -/
noncomputable def nodeState (T : Tree B d) (S0 : State d) :=
  pathFold T S0 (fun u => stepGDN (T.lam u) (T.beta u) (T.k u) (T.v u))

/-- Effective pseudo-value, the exact gated correction at the node. -/
noncomputable def uEff (T : Tree B d) (S0 : State d) (u : Fin B) :=
  correction (T.lam u) (T.beta u) (T.k u) (T.v u) (inherited T S0 (nodeState T S0) u)

/-- Dense recurrent readout of a node. -/
noncomputable def nodeOutput (T : Tree B d) (S0 : State d) (u : Fin B) (j : Fin d) :=
  ∑ i, nodeState T S0 u i j * T.q u i

/-- Strictly tree-causal WY coupling coefficient. -/
noncomputable def treeLower (T : Tree B d) (u v : Fin B) : ℝ :=
  if v ∈ priorAnc T u then T.beta u * pathDecay T v u * dot (T.k u) (T.k v) else 0

/-- The WY coefficient vanishes outside the strict ancestor relation. -/
theorem L_T_eq (T : Tree B d) (u v : Fin B) :
    treeLower T u v = if StrictAnc T u v then T.beta u * pathDecay T v u * dot (T.k u) (T.k v)
      else 0 := by
  classical
  simp [treeLower, strict_iff]

private theorem scaled_parent (T : Tree B d) (S0 : State d) (u : Fin B)
    (ih : ∀ p, T.parent u = some p → ∀ i j, nodeState T S0 p i j =
      cumDecay T p * S0 i j + ∑ x ∈ ancFinset T p, pathDecay T x p * T.k x i * uEff T S0 x j)
    (i j : Fin d) :
    T.lam u * inherited T S0 (nodeState T S0) u i j =
      cumDecay T u * S0 i j + ∑ x ∈ priorAnc T u, pathDecay T x u * T.k x i * uEff T S0 x j := by
  unfold cumDecay
  rw [fold_step]
  cases h : T.parent u with
  | none => simp [priorAnc, inherited, h]
  | some p =>
    simp only [priorAnc, inherited, h, Option.elim_some]
    rw [ih p h i j, mul_add, Finset.mul_sum]
    congr 1
    · simp [cumDecay, mul_assoc]
    · apply Finset.sum_congr rfl
      intro x hx
      have hne : x ≠ u := fun e => (lt_of_le_of_lt (anc_le T p x hx) (T.earlier h)).ne
        (congrArg Fin.val e)
      conv_rhs => rw [pathDecay, fold_step]
      simp [hne, inherited, h, pathDecay, mul_assoc]

/-- Exact recurrent state as a sum of rank-one writes on the accepted path. -/
theorem treeWY_state_eq (T : Tree B d) (S0 : State d) (u : Fin B) : ∀ i j,
    nodeState T S0 u i j = cumDecay T u * S0 i j +
      ∑ x ∈ ancFinset T u, pathDecay T x u * T.k x i * uEff T S0 x j := by
  apply path_induction T _ u
  intro w ih i j
  have hself : w ∉ priorAnc T w := fun h => (prior_lt T h).false
  have hd : pathDecay T w w = 1 := by rw [pathDecay, fold_step]; simp
  rw [anc_step, Finset.sum_insert hself, hd, one_mul]
  change (pathFold T S0 _ w) i j = _
  rw [fold_step]
  change T.lam w * inherited T S0 (nodeState T S0) w i j +
    T.k w i * uEff T S0 w j = _
  rw [scaled_parent T S0 w ih]
  ring

private theorem project_sum (a : ℝ) (S : State d) (s : Finset (Fin B))
    (weight val : Fin B → ℝ) (k : Fin B → Fin d → ℝ) (q : Fin d → ℝ) (j : Fin d) :
    (∑ i, (a * S i j + ∑ x ∈ s, weight x * k x i * val x) * q i) =
      a * (∑ i, S i j * q i) + ∑ x ∈ s, weight x * dot q (k x) * val x := by
  simp only [add_mul, Finset.sum_add_distrib, Finset.sum_mul]
  congr 1
  · rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  · rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro x _
    simp only [dot, Finset.mul_sum, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro i _
    ring

/-- The gated corrections solve the unit lower-triangular Tree-WY system. -/
theorem treeWY_triangular_eq (T : Tree B d) (S0 : State d) (u : Fin B) (j : Fin d) :
    uEff T S0 u j + ∑ x, treeLower T u x * uEff T S0 x j =
      T.beta u * (T.v u j - cumDecay T u * ∑ i, S0 i j * T.k u i) := by
  have pred := project_sum (cumDecay T u) S0 (priorAnc T u) (fun x => pathDecay T x u)
    (fun x => uEff T S0 x j) T.k (T.k u) j
  simp_rw [← scaled_parent T S0 u (fun p _ => treeWY_state_eq T S0 p)] at pred
  have terms : (∑ x, treeLower T u x * uEff T S0 x j) =
      T.beta u * ∑ x ∈ priorAnc T u, pathDecay T x u * dot (T.k u) (T.k x) * uEff T S0 x j := by
    simp only [treeLower, ite_mul, zero_mul, ← Finset.sum_filter, Finset.filter_mem_eq_inter,
      Finset.univ_inter, Finset.mul_sum, mul_assoc]
  change T.beta u * (T.v u j - _) + _ = _
  rw [pred, terms]
  ring

/-- Fused readout uses the initial-state projection and ancestor dot products. -/
theorem treeWY_output_eq (T : Tree B d) (S0 : State d) (u : Fin B) (j : Fin d) :
    nodeOutput T S0 u j = cumDecay T u * (∑ i, S0 i j * T.q u i) +
      ∑ x ∈ ancFinset T u, pathDecay T x u * dot (T.q u) (T.k x) * uEff T S0 x j := by
  unfold nodeOutput
  simp_rw [treeWY_state_eq]
  apply project_sum

/-- Reconstruct a single committed state from stored pseudo-values on the winning path. -/
noncomputable def commitState (T : Tree B d) (S0 : State d) (U : Fin B → Fin d → ℝ)
    (win : Fin B) : State d := fun i j =>
  cumDecay T win * S0 i j + ∑ x ∈ ancFinset T win, pathDecay T x win * T.k x i * U x j

/-- Agreement of stored pseudo-values on the winning path suffices for exact commit. -/
theorem treeWY_commit_reconstruction_eq (T : Tree B d) (S0 : State d)
    (U : Fin B → Fin d → ℝ) (win : Fin B) (h : ∀ x ∈ ancFinset T win, U x = uEff T S0 x) :
    commitState T S0 U win = nodeState T S0 win := by
  funext i j
  rw [treeWY_state_eq]
  unfold commitState
  congr 1
  exact Finset.sum_congr rfl fun x hx => by rw [h x hx]

/-! ## Forward substitution and fused output -/

/-- Stack every key and query into the rows of one matrix product with the initial state. -/
noncomputable def initialProjections (T : Tree B d) (S0 : State d) :
    Matrix (Fin B ⊕ Fin B) (Fin d) ℝ :=
  (Matrix.of (Sum.elim T.k T.q)) * Matrix.of S0

/-- Forward substitution using the precomputed key projections and earlier pseudo-values. -/
noncomputable def treeWYSolve (T : Tree B d) (keyProj : Fin B → Fin d → ℝ)
    (u : Fin B) (j : Fin d) : ℝ :=
  T.beta u * (T.v u j - cumDecay T u * keyProj u j) -
    ∑ x ∈ (priorAnc T u).attach, treeLower T u x.val * treeWYSolve T keyProj x.val j
termination_by u.val
decreasing_by exact prior_lt T x.property

/-- The state-free triangular solve returns the same corrections as the dense recurrence. -/
theorem treeWYSolve_eq (T : Tree B d) (S0 : State d) (u : Fin B) (j : Fin d) :
    treeWYSolve T (fun x => initialProjections T S0 (.inl x)) u j = uEff T S0 u j := by
  induction u using (wellFounded_lt.induction (α := Fin B)) with
  | h u ih =>
    rw [treeWYSolve]
    have hs : (∑ x ∈ (priorAnc T u).attach,
        treeLower T u x.val * treeWYSolve T (fun w => initialProjections T S0 (.inl w)) x.val j) =
        ∑ x, treeLower T u x * uEff T S0 x j := by
      calc
        _ = ∑ x ∈ (priorAnc T u).attach, treeLower T u x.val * uEff T S0 x.val j := by
          apply Finset.sum_congr rfl
          intro x _
          rw [ih x.val (prior_lt T x.property)]
        _ = ∑ x ∈ priorAnc T u, treeLower T u x * uEff T S0 x j :=
          (priorAnc T u).sum_attach (fun x => treeLower T u x * uEff T S0 x j)
        _ = _ := Finset.sum_subset (Finset.subset_univ _) fun x _ hx => by simp [treeLower, hx]
    rw [hs, sub_eq_iff_eq_add]
    simpa only [initialProjections, Matrix.mul_apply, Matrix.of_apply, Sum.elim_inl, mul_comm]
      using (treeWY_triangular_eq T S0 u j).symm

/-- All node outputs can be obtained with a single stacked initial-state projection,
a triangular vector solve, and dot products on each path. -/
theorem treeWY_fused_readout_eq (T : Tree B d) (S0 : State d) :
    let P := initialProjections T S0
    let U := treeWYSolve T (fun x => P (.inl x))
    ∀ u j, nodeOutput T S0 u j = cumDecay T u * P (.inr u) j +
      ∑ x ∈ ancFinset T u, pathDecay T x u * dot (T.q u) (T.k x) * U x j := by
  dsimp only
  intro u j
  simp_rw [treeWYSolve_eq]
  simpa only [initialProjections, Matrix.mul_apply, Matrix.of_apply, Sum.elim_inr, mul_comm]
    using treeWY_output_eq T S0 u j

/-! ## State writes per head -/

/-- Dense writes for node snapshots, including eager copies for extra leaves. -/
def snapshotBytes (nodes leaves : ℕ) := (nodes + (leaves - 1)) * 65536

/-- Compact chain verifier traffic for a 128-wide head. -/
def compactBytes (length : ℕ) := 65536 * (1 + length / 8) + 1028 * length

/-- One dense commit and one FP32 pseudo-value vector per speculative node. -/
def treeWYBytes (nodes : ℕ) := 65536 + nodes * (4 * 128)

/-- Write traffic for a tree with the specified counts of internal nodes and leaves. -/
theorem snapshot_write_bytes {nodes leaves : ℕ} (h : leaves ≤ nodes) :
    snapshotBytes nodes leaves =
      ((nodes - leaves) + leaves) * 65536 + (leaves - 1) * 65536 := by
  simp [snapshotBytes, Nat.sub_add_cancel h, Nat.add_mul]

/-- From two nodes onward one commit plus pseudo-values beats even copy-free snapshots. -/
theorem treeWY_writes_lt_snapshot {nodes : ℕ} (h : 2 ≤ nodes) (leaves : ℕ) :
    treeWYBytes nodes < snapshotBytes nodes leaves := by
  unfold treeWYBytes snapshotBytes
  omega

/-- Exact chain byte counts and bounds certifying the rounded 2.89-fold reduction. -/
theorem chain_write_bytes :
    treeWYBytes 16 = 73728 ∧ compactBytes 16 = 213056 ∧
    2889 * treeWYBytes 16 < 1000 * compactBytes 16 ∧
    1000 * compactBytes 16 < 2890 * treeWYBytes 16 := by decide

/-- At 16 nodes all feasible leaf counts give between 14.2 and 28 times the WY traffic. -/
theorem snapshot_write_ratio_16 {leaves : ℕ} (h : leaves ≤ 16) :
    142 * treeWYBytes 16 < 10 * snapshotBytes 16 leaves ∧
    snapshotBytes 16 leaves < 28 * treeWYBytes 16 ∧
    snapshotBytes 16 1 = 1048576 ∧ snapshotBytes 16 16 = 2031616 := by
  unfold treeWYBytes snapshotBytes
  omega

/-! ## Block inversion, scheduled FMA counts and dyadic inversion -/

/-- Two-sided inverse of a lower block-triangular matrix over any ring. -/
theorem block_lower_tri_inv {R ι κ : Type*} [Ring R] [Fintype ι] [Fintype κ]
    [DecidableEq ι] [DecidableEq κ] (A Ai : Matrix ι ι R) (B Bi : Matrix κ κ R)
    (C : Matrix κ ι R) (ha : A * Ai = 1) (ha' : Ai * A = 1)
    (hb : B * Bi = 1) (hb' : Bi * B = 1) :
    let M := Matrix.fromBlocks A 0 C B
    let N := Matrix.fromBlocks Ai 0 (-Bi * C * Ai) Bi
    M * N = 1 ∧ N * M = 1 := by
  dsimp only
  constructor
  · simp [Matrix.fromBlocks_multiply, ha, hb, ← Matrix.mul_assoc]
  · simp [Matrix.fromBlocks_multiply, ha', hb', Matrix.mul_assoc]

/-- Scheduled scalar products for two lower triangles with minimum gaps a and b.
The two slack gaps and the starting column enumerate triples by stars and bars. -/
def gapFMAs (n a b : ℕ) := (n + 2 - a - b).choose 3

/-- Ordinary Neumann products for successive powers, through degree terms minus one. -/
def neumannFMAs (n terms : ℕ) := ∑ t ∈ Finset.range (terms - 2), gapFMAs n (t + 1) 1

/-- Dyadic stages square the power and multiply it by the current strict inverse part. -/
def doublingFMAs (n stages : ℕ) := ∑ t ∈ Finset.range stages,
  (gapFMAs n (2 ^ t) (2 ^ t) + gapFMAs n (2 ^ (t + 1)) 1)

/-- Four 16-row solves, two unpadded 16-wide merges and one pair-padded 32-wide merge.
Each unpadded half-merge uses triangular inner loops. Pair padding adds one inner
iteration on half the indices in each 32-wide half-merge. -/
def retainedFMAs : ℕ :=
  4 * Nat.choose 16 3 + 2 * (16 * 16 * 17) + 32 * 32 * (33 + 1)

/-- Exact scheduled FMA counts and strict comparisons for the 64-row inverse. -/
theorem inverse_fma_counts :
    retainedFMAs = 45760 ∧ neumannFMAs 64 4 = 81375 ∧ neumannFMAs 64 8 = 221914 ∧
    doublingFMAs 64 5 = 264765 ∧ retainedFMAs < neumannFMAs 64 4 ∧
    retainedFMAs < neumannFMAs 64 8 ∧ 578 * retainedFMAs < 100 * doublingFMAs 64 5 := by
  have hr : retainedFMAs = 45760 := by
    unfold retainedFMAs
    rw [Nat.choose_eq_descFactorial_div_factorial]
    decide
  have hn4 : neumannFMAs 64 4 = 81375 := by
    unfold neumannFMAs
    change (∑ t ∈ Finset.range 2, gapFMAs 64 (t + 1) 1) = _
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, gapFMAs,
      Nat.choose_eq_descFactorial_div_factorial]
    decide
  have hn8 : neumannFMAs 64 8 = 221914 := by
    unfold neumannFMAs
    change (∑ t ∈ Finset.range 6, gapFMAs 64 (t + 1) 1) = _
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, gapFMAs,
      Nat.choose_eq_descFactorial_div_factorial]
    decide
  have hd : doublingFMAs 64 5 = 264765 := by
    simp only [doublingFMAs, Finset.sum_range_succ, Finset.sum_range_zero, gapFMAs,
      Nat.choose_eq_descFactorial_div_factorial]
    decide
  rw [hr, hn4, hn8, hd]
  decide

/-- Dyadic product beginning with the signed linear factor. -/
def doublingProd {R : Type*} [Ring R] (L : R) : ℕ → R
  | 0 => 1 - L
  | m + 1 => doublingProd L m * (1 + L ^ (2 ^ (m + 1)))

private theorem difference_squares {R : Type*} [Ring R] (x : R) :
    (1 - x) * (1 + x) = 1 - x ^ 2 := by noncomm_ring

/-- Telescoping dyadic product identity in an arbitrary, possibly noncommutative ring. -/
theorem nilpotent_doubling_inv {R : Type*} [Ring R] (L : R) (m : ℕ) :
    (1 + L) * doublingProd L m = 1 - L ^ (2 ^ (m + 1)) := by
  induction m with
  | zero => simp only [doublingProd]; norm_num; noncomm_ring
  | succ m ih =>
    rw [doublingProd, ← mul_assoc, ih, difference_squares, ← pow_mul, ← Nat.pow_succ]

/-- At a nilpotent cutoff the dyadic product is a two-sided exact inverse. -/
theorem doubling_inverse_of_nilpotent {R : Type*} [Ring R] (L : R) (m : ℕ)
    (h : L ^ (2 ^ (m + 1)) = 0) :
    (1 + L) * doublingProd L m = 1 ∧ doublingProd L m * (1 + L) = 1 := by
  have hc : Commute L (doublingProd L m) := by
    clear h
    induction m with
    | zero => exact (Commute.one_right L).sub_right (Commute.refl L)
    | succ m ih => exact ih.mul_right ((Commute.one_right L).add_right ((Commute.refl L).pow_right _))
  have eq := nilpotent_doubling_inv L m
  rw [h, sub_zero] at eq
  exact ⟨eq, ((Commute.one_left _).add_left hc).eq.symm.trans eq⟩

/-! ## Nilpotence from tree height -/

/-- Number of real nodes in the inclusive path, so a child of the initial state has depth one. -/
def nodeDepth (T : Tree B d) := pathFold T 0 (fun _ a => a + 1)

private theorem depth_step (T : Tree B d) (u : Fin B) :
    nodeDepth T u = inherited T 0 (nodeDepth T) u + 1 := fold_step T _ _ _

private theorem parent_depth (T : Tree B d) {u p : Fin B} (h : T.parent u = some p) :
    nodeDepth T u = nodeDepth T p + 1 := by rw [depth_step]; simp [inherited, h]

private theorem anc_depth_le (T : Tree B d) (u : Fin B) :
    ∀ x ∈ ancFinset T u, nodeDepth T x ≤ nodeDepth T u := by
  apply path_induction T _ u
  intro w ih x hx
  rw [anc_step, Finset.mem_insert] at hx
  rcases hx with rfl | hx
  · exact le_rfl
  · cases h : T.parent w with
    | none => simp [priorAnc, inherited, h] at hx
    | some p =>
      rw [parent_depth T h]
      exact Nat.le_succ_of_le (ih p h x (by simpa [priorAnc, inherited, h] using hx))

private theorem prior_depth_lt (T : Tree B d) {u x : Fin B} (hx : x ∈ priorAnc T u) :
    nodeDepth T x < nodeDepth T u := by
  cases h : T.parent u with
  | none => simp [priorAnc, inherited, h] at hx
  | some p =>
    rw [parent_depth T h]
    exact Nat.lt_succ_of_le (anc_depth_le T p x (by simpa [priorAnc, inherited, h] using hx))

private theorem tree_pow_entry_zero (T : Tree B d) (n : ℕ) (u v : Fin B)
    (h : nodeDepth T u < n + nodeDepth T v) : ((Matrix.of (treeLower T)) ^ n) u v = 0 := by
  induction n generalizing u with
  | zero =>
    have hn : u ≠ v := by rintro rfl; simp at h
    simp [hn]
  | succ n ih =>
    rw [pow_succ', Matrix.mul_apply]
    apply Finset.sum_eq_zero
    intro x _
    by_cases hx : x ∈ priorAnc T u
    · have hd := prior_depth_lt T hx
      rw [ih x (by omega), mul_zero]
    · simp [treeLower, hx]

/-- Bounding the height of the tree bounds the nilpotence index of its WY matrix. -/
theorem treeWY_nilpotent_of_height (T : Tree B d) {H : ℕ} (height : ∀ u, nodeDepth T u ≤ H) :
    (Matrix.of (treeLower T)) ^ H = 0 := by
  ext u v
  have hu := height u
  have hv : 0 < nodeDepth T v := by rw [depth_step]; omega
  exact tree_pow_entry_zero T H u v (by omega)

/-! ## Coherent-key inverse and matrix powers -/

/-- Coherent-key coupling on a chain, indexed by its dimension. -/
noncomputable def cohLower (C : ℕ) (β decay : ℝ) : Matrix (Fin C) (Fin C) ℝ :=
  fun i j => if j.val < i.val then β * decay ^ (i.val - j.val) else 0

/-- Closed inverse for the coherent-key chain. -/
noncomputable def cohInv (C : ℕ) (β decay : ℝ) : Matrix (Fin C) (Fin C) ℝ :=
  fun i j => if i = j then 1 else if j.val < i.val then
    -β * decay ^ (i.val - j.val) * (1 - β) ^ (i.val - j.val - 1) else 0

private theorem coh_row_succ {n : ℕ} (β decay : ℝ) (i : Fin n) (k : Fin (n + 1)) :
    cohLower _ β decay i.succ k = decay * cohLower _ β decay i.castSucc k +
      if k = i.castSucc then β * decay else 0 := by
  simp only [cohLower, Fin.val_succ, Fin.val_castSucc]
  rcases lt_trichotomy k.val i.val with h | h | h
  · have hn : k ≠ i.castSucc := fun e => h.ne (congrArg Fin.val e)
    have he : i.val + 1 - k.val = (i.val - k.val) + 1 := by omega
    simp [h, show k.val < i.val + 1 by omega, hn, he, pow_succ, mul_left_comm, mul_comm]
  · have he : k = i.castSucc := Fin.ext h
    simp [he]
  · have hn : k ≠ i.castSucc := fun e => h.ne (congrArg Fin.val e).symm
    simp [hn, show ¬ k.val < i.val + 1 by omega, h.not_gt]

private theorem coh_mul_zero {n : ℕ} (β decay : ℝ) (X : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ)
    (j : Fin (n + 1)) : (cohLower (n + 1) β decay * X) 0 j = 0 := by
  simp [Matrix.mul_apply, cohLower]

private theorem coh_mul_succ {n : ℕ} (β decay : ℝ) (X : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ)
    (i : Fin n) (j : Fin (n + 1)) : (cohLower (n + 1) β decay * X) i.succ j =
      decay * (cohLower (n + 1) β decay * X) i.castSucc j + β * decay * X i.castSucc j := by
  simp only [Matrix.mul_apply, coh_row_succ, add_mul, Finset.sum_add_distrib, ite_mul,
    zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true, Finset.mul_sum, mul_assoc]

private theorem inv_entry_step {n : ℕ} (β decay : ℝ) (i : Fin n) (j : Fin (n + 1)) :
    (1 : Matrix (Fin (n + 1)) _ ℝ) i.succ j - cohInv _ β decay i.succ j =
      decay * ((1 : Matrix (Fin (n + 1)) _ ℝ) i.castSucc j - cohInv _ β decay i.castSucc j) +
      β * decay * cohInv _ β decay i.castSucc j := by
  simp only [Matrix.one_apply, cohInv, Fin.val_succ, Fin.val_castSucc, Fin.ext_iff]
  rcases lt_trichotomy j.val i.val with h | h | h
  · have he : i.val + 1 - j.val = (i.val - j.val) + 1 := by omega
    have hp : i.val - j.val = (i.val - j.val - 1) + 1 := by omega
    simp only [show i.val + 1 ≠ j.val by omega, h.ne', ite_false, h, ite_true,
      show j.val < i.val + 1 by omega, he, Nat.add_sub_cancel, pow_succ]
    conv_lhs => arg 2; arg 2; rw [hp, pow_succ]
    ring
  · simp [h]
  · simp [h.not_gt, h.ne, show ¬ j.val < i.val + 1 by omega]

/-- For every chain length the coherent closed form is an exact inverse on the right. -/
theorem coherent_inv_exact (C : ℕ) (β decay : ℝ) :
    (1 + cohLower C β decay) * cohInv C β decay = 1 := by
  rw [add_mul, one_mul]
  ext i j
  change cohInv C β decay i j + (cohLower C β decay * cohInv C β decay) i j = _
  suffices h : (cohLower C β decay * cohInv C β decay) i j =
      (1 : Matrix (Fin C) _ ℝ) i j - cohInv C β decay i j by rw [h]; ring
  cases C with
  | zero => exact Fin.elim0 i
  | succ n =>
    induction i using Fin.induction with
    | zero => simp [coh_mul_zero, cohInv, Matrix.one_apply]
    | succ i ih => rw [coh_mul_succ, ih, inv_entry_step]

/-- Coherent inverse entries below the diagonal stay in the unit interval with negative sign. -/
theorem coherent_inv_bounded {C : ℕ} {β decay : ℝ} (hb : 0 ≤ β) (hb' : β ≤ 1)
    (hl : 0 ≤ decay) (hl' : decay ≤ 1) {i j : Fin C} (h : j < i) :
    -1 ≤ cohInv C β decay i j ∧ cohInv C β decay i j ≤ 0 := by
  have ha : decay ^ (i.val - j.val) ≤ 1 := pow_le_one₀ hl hl'
  have hb0 : 0 ≤ 1 - β := sub_nonneg.mpr hb'
  have hc : (1 - β) ^ (i.val - j.val - 1) ≤ 1 := pow_le_one₀ hb0 (by linarith)
  have hab : β * decay ^ (i.val - j.val) ≤ 1 :=
    (mul_le_mul_of_nonneg_right hb' (pow_nonneg hl _)).trans (by simpa using ha)
  have hp : β * decay ^ (i.val - j.val) * (1 - β) ^ (i.val - j.val - 1) ≤ 1 :=
    (mul_le_mul_of_nonneg_right hab (pow_nonneg hb0 _)).trans (by simpa using hc)
  simp only [cohInv, h.ne', ite_false, show j.val < i.val from h, ite_true, neg_mul]
  exact ⟨neg_le_neg hp, neg_nonpos.mpr (by positivity)⟩

private noncomputable def powerEntry (β decay : ℝ) (m i j : ℕ) : ℝ :=
  if j < i then β ^ (m + 1) * decay ^ (i - j) * ((i - j - 1).choose m : ℝ) else 0

private theorem power_entry_step (β decay : ℝ) (m i j : ℕ) :
    powerEntry β decay (m + 1) (i + 1) j =
      decay * powerEntry β decay (m + 1) i j + β * decay * powerEntry β decay m i j := by
  rcases lt_trichotomy j i with h | rfl | h
  · have he : i + 1 - j = (i - j) + 1 := by omega
    simp only [powerEntry, h, show j < i + 1 by omega, ite_true, he, Nat.add_sub_cancel]
    rw [Nat.choose_eq_choose_pred_add (by omega : 0 < i - j) (Nat.succ_pos m), Nat.cast_add]
    simp only [Nat.succ_sub_one, pow_succ]
    ring
  · simp [powerEntry]
  · simp [powerEntry, h.not_gt, show ¬ j < i + 1 by omega]

private theorem power_entry_eq (C : ℕ) (β decay : ℝ) (m : ℕ) (i j : Fin C) :
    (cohLower C β decay ^ (m + 1)) i j = powerEntry β decay m i.val j.val := by
  induction m generalizing i j with
  | zero => simp [powerEntry, cohLower]
  | succ m ih =>
    cases C with
    | zero => exact Fin.elim0 i
    | succ n =>
      induction i using Fin.induction with
      | zero => rw [pow_succ', coh_mul_zero]; simp [powerEntry]
      | succ i hi =>
        rw [pow_succ', coh_mul_succ, ← pow_succ', hi, ih, Fin.val_succ, Fin.val_castSucc,
          power_entry_step]

/-- Every positive power counts the choices of intermediate chain vertices. -/
theorem coherent_pow_exact {C m : ℕ} (β decay : ℝ) (hm : 1 ≤ m) (i j : Fin C) :
    (cohLower C β decay ^ m) i j =
      if j.val + m ≤ i.val then β ^ m * decay ^ (i.val - j.val) *
        ((i.val - j.val - 1).choose (m - 1) : ℝ) else 0 := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : m ≠ 0)
  rw [power_entry_eq]
  by_cases h : j.val + (m + 1) ≤ i.val
  · simp [powerEntry, h, show j.val < i.val by omega]
  · by_cases hj : j.val < i.val
    · simp [powerEntry, h, hj, Nat.choose_eq_zero_of_lt (by omega : i.val - j.val - 1 < m)]
    · simp [powerEntry, h, hj]

/-- Once the dyadic cutoff covers the chain, the product returns the bounded closed inverse. -/
theorem coherent_doubling_exact {C m : ℕ} (β decay : ℝ) (h : C ≤ 2 ^ (m + 1)) :
    doublingProd (cohLower C β decay) m = cohInv C β decay := by
  have hn : cohLower C β decay ^ (2 ^ (m + 1)) = 0 := by
    ext i j
    rw [coherent_pow_exact _ _ (Nat.one_le_two_pow)]
    have hi := i.isLt
    simp [show ¬ j.val + 2 ^ (m + 1) ≤ i.val by omega]
  have hd := (doubling_inverse_of_nilpotent _ m hn).2
  calc
    _ = doublingProd (cohLower C β decay) m * ((1 + cohLower C β decay) * cohInv C β decay) := by
      rw [coherent_inv_exact, mul_one]
    _ = cohInv C β decay := by rw [← mul_assoc, hd, one_mul]

/-! ## Coherent-key cancellation and binary32 witnesses -/

/-- The central binomial coefficient in the 64-row power witness. -/
theorem coherent_choose_62_31 : Nat.choose 62 31 = 465428353255261088 := by
  rw [Nat.choose_eq_descFactorial_div_factorial]
  decide

/-- The actual power entry exceeds both a quadrillion and 100 million times 2^24. -/
theorem coherent_pow_explosion :
    let P := (cohLower 64 (9 / 10) (99 / 100) ^ 32) 63 0
    P = (9 / 10 : ℝ) ^ 32 * (99 / 100 : ℝ) ^ 63 * (Nat.choose 62 31 : ℝ) ∧
      10 ^ 15 < P ∧ (10 : ℝ) ^ 8 * 2 ^ 24 < P := by
  dsimp only
  rw [coherent_pow_exact _ _ (by decide : 1 ≤ 32)]
  norm_num [coherent_choose_62_31, Fin.val_ofNat]

/-- Real values of finite binary32 numbers, including both signs, zero and subnormals.
The integer significand may be unnormalized, so this representation need not be unique. -/
def IsFiniteBinary32 (x : ℝ) : Prop :=
  ∃ s e : ℤ, |s| < 2 ^ 24 ∧ -149 ≤ e ∧ e ≤ 104 ∧ x = (s : ℝ) * (2 : ℝ) ^ e

/-- Storing the power witness in any finite binary32 value incurs more than 231 million
absolute error. In its binade the spacing of consecutive representable values is 2^29. -/
theorem coherent_pow_binary32_error (x : ℝ) (hx : IsFiniteBinary32 x) :
    (231000000 : ℝ) < |(cohLower 64 (9 / 10) (99 / 100) ^ 32) 63 0 - x| := by
  let P := (cohLower 64 (9 / 10) (99 / 100) ^ 32) 63 0
  change 231000000 < |P - x|
  have bounds : (15803763 : ℝ) * 2 ^ 29 + 231000000 < P ∧
      P < 15803764 * 2 ^ 29 - 231000000 := by
    rw [show P = _ from coherent_pow_explosion.1, coherent_choose_62_31]
    norm_num
  obtain ⟨s, e, hs, _, _, rfl⟩ := hx
  by_cases he : e < 29
  · have hpow : (2 : ℝ) ^ e ≤ (2 : ℝ) ^ (28 : ℤ) :=
      zpow_le_zpow_right₀ (by norm_num) (by omega)
    have hs' : (s : ℝ) ≤ 2 ^ 24 := by
      exact_mod_cast (le_abs_self s).trans hs.le
    have hsmall := mul_le_mul hs' hpow (by positivity) (by positivity)
    norm_num at hsmall bounds
    exact lt_of_lt_of_le (by linarith [bounds.1] : 231000000 < P - s * (2 : ℝ) ^ e)
      (le_abs_self _)
  · obtain ⟨k, hk⟩ := Int.eq_ofNat_of_zero_le (show 0 ≤ e - 29 by omega)
    have heq : e = (k : ℤ) + 29 := by omega
    let z : ℤ := s * 2 ^ k
    have grid : (s : ℝ) * (2 : ℝ) ^ e = (z : ℝ) * 2 ^ 29 := by
      rw [heq, zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0)]
      simp [z, mul_assoc]
    rw [grid]
    norm_num at bounds ⊢
    by_cases hz : z ≤ 15803763
    · have hz' : (z : ℝ) ≤ 15803763 := by exact_mod_cast hz
      exact lt_of_lt_of_le (by linarith [bounds.1]) (le_abs_self _)
    · have hz' : (15803764 : ℝ) ≤ z := by exact_mod_cast (show 15803764 ≤ z by omega)
      exact lt_of_lt_of_le (by linarith [bounds.2]) (neg_le_abs _)

/-- Round an integer numerator to 24 significant binary digits, nearest with ties to even.
For a dyadic denominator this rounds its represented value with the same denominator,
provided the result is in the normal binary32 exponent range. -/
def roundBinary32Numerator (z : ℤ) : ℤ :=
  let spacing : ℤ := 2 ^ (z.natAbs.log2 - 23)
  let lower := z / spacing
  let twiceRemainder := 2 * (z % spacing)
  if twiceRemainder < spacing ∨ twiceRemainder = spacing ∧ lower % 2 = 0 then
    lower * spacing
  else (lower + 1) * spacing

/-- Rounded computations at row 3, column 0 on coherent keys with decay one and
gate b/2^p. The three numerators, over the common denominator 2^(3p), are the
four-term Neumann sum, the dyadic update, and the retained tile's row solve.
Every call to the rounding function represents one store of an addition or FMA result. -/
def roundedCoherentRow3 (b : ℤ) (p : ℕ) : ℤ × ℤ × ℤ :=
  let scale : ℤ := 2 ^ p
  -- L²[3,1] and L²[3,0], in units of 1/scale².
  let square := roundBinary32Numerator (b * b)
  let squareSum := roundBinary32Numerator (b * b + square)
  let quadratic := roundBinary32Numerator (squareSum - b * scale)
  -- Ordinary powers store the cubic term before adding. Doubling fuses the product.
  let neumann := roundBinary32Numerator
    (quadratic * scale + roundBinary32Numerator (-square * b))
  let doubling := roundBinary32Numerator (quadratic * scale - square * b)
  -- The first row-3 FMA also gives the solved row-2 entry used by the second FMA.
  let row2 := roundBinary32Numerator (b * b - b * scale)
  let tile := roundBinary32Numerator (row2 * scale - b * row2)
  (neumann, doubling, tile)

/-- With exactly representable inputs, the complete four-term polynomial rounds to zero
at (3,0), doubling gives over twice the true magnitude, and the retained diagonal tile
computes the exact entry. All three results use the denominator 8192³. -/
theorem coherent_binary32_final_witness :
    roundedCoherentRow3 8191 13 = (0, -16384, -8191) ∧
    cohInv 4 (8191 / 8192) 1 3 0 = -(8191 : ℝ) / 8192 ^ 3 ∧
    2 * |cohInv 4 (8191 / 8192) 1 3 0| < |-(16384 : ℝ) / 8192 ^ 3| := by
  constructor
  · decide +kernel
  · norm_num [cohInv, Fin.val_ofNat, Fin.ext_iff]

/-- The four-term Neumann entry has magnitude above 100 while the inverse entry is below one. -/
theorem coherent_neumann_four_error :
    let L := cohLower 64 (9 / 10) (99 / 100)
    let N := ∑ m ∈ Finset.range 4, (-L) ^ m
    100 < |N 63 0| ∧ |cohInv 64 (9 / 10) (99 / 100) 63 0| < 1 := by
  dsimp only
  have two (A : Matrix (Fin 64) (Fin 64) ℝ) : (-A) ^ 2 = A ^ 2 := by noncomm_ring
  have three (A : Matrix (Fin 64) (Fin 64) ℝ) : (-A) ^ 3 = -(A ^ 3) := by noncomm_ring
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, pow_zero, zero_add, pow_one, two,
    three, Matrix.add_apply, Matrix.neg_apply]
  rw [coherent_pow_exact _ _ (by decide : 1 ≤ 2), coherent_pow_exact _ _ (by decide : 1 ≤ 3)]
  norm_num [cohLower, cohInv, Matrix.one_apply, Fin.val_ofNat, Nat.choose_two_right, Fin.ext_iff]

/-! ## Cross-warp read/write conflict in CUDARetainedPrefillGDN.cuh, lines 536–549 -/

/-- Sequential row 33 of the CUDA solve. The earlier rows already contain inverse
entries. The input row contains the 33 strict-lower coefficients. -/
def specRow33 (row : Fin 33 → ℚ) (prev : Fin 33 → Fin 33 → ℚ) (j : Fin 33) : ℚ :=
  -row j - ∑ p, if j < p then row p * prev p j else 0

/-- A legal warp schedule in which lane 32 publishes its result before warp 0 reads. -/
def racedRow33 (row : Fin 33 → ℚ) (prev : Fin 33 → Fin 33 → ℚ) (j : Fin 33) : ℚ :=
  let written := specRow33 row prev 32
  if j = 32 then written else specRow33 (Function.update row 32 written) prev j

private def publishRow (initial results : Fin 33 → ℚ) : List (Fin 33) → Fin 33 → ℚ
  | [] => initial
  | j :: order => Function.update (publishRow initial results order) j (results j)

/-- Two-phase solve. Every lane reads the same row snapshot, then the lanes publish
their private answers in the supplied order (listed last store first). -/
def fixedRow33 (row : Fin 33 → ℚ) (prev : Fin 33 → Fin 33 → ℚ) (order : List (Fin 33)) :=
  publishRow row (specRow33 row prev) order

private theorem published_eq (initial results : Fin 33 → ℚ) (order : List (Fin 33))
    (j : Fin 33) (hj : j ∈ order) : publishRow initial results order j = results j := by
  induction order with
  | nil => simp at hj
  | cons k ks ih =>
    by_cases he : j = k
    · subst j
      simp [publishRow]
    · simp only [publishRow, Function.update_of_ne he]
      exact ih ((List.mem_cons.mp hj).resolve_left he)

/-- Every complete publication order produces the entire sequentially specified row. -/
theorem fixedRow33_eq_spec (row : Fin 33 → ℚ) (prev : Fin 33 → Fin 33 → ℚ)
    (order : List (Fin 33)) (complete : ∀ j, j ∈ order) :
    fixedRow33 row prev order = specRow33 row prev := by
  funext j
  exact published_eq _ _ _ j (complete j)

private theorem last_lane (row : Fin 33 → ℚ) (prev : Fin 33 → Fin 33 → ℚ) :
    specRow33 row prev 32 = -row 32 := by
  have hn (p : Fin 33) : ¬ (32 : Fin 33) < p := by
    change ¬ 32 < p.val
    omega
  simp [specRow33, hn]

/-- For any earlier lane, the premature store changes just the contribution of column 32. -/
theorem racedRow33_error (row : Fin 33 → ℚ) (prev : Fin 33 → Fin 33 → ℚ) (j : Fin 33)
    (hj : j < 32) :
    racedRow33 row prev j - specRow33 row prev j = 2 * row 32 * prev 32 j := by
  simp only [racedRow33, hj.ne, ite_false, last_lane]
  simp only [specRow33, Function.update_of_ne hj.ne]
  have decomp (f : Fin 33 → ℚ) :
      (∑ p, if j < p then f p * prev p j else 0) =
      (∑ p ∈ Finset.univ.erase (32 : Fin 33), if j < p then f p * prev p j else 0) +
        f 32 * prev 32 j := by
    have he := Finset.sum_erase_add (f := fun p => if j < p then f p * prev p j else 0)
      Finset.univ (Finset.mem_univ (32 : Fin 33))
    simp only [hj, ite_true] at he
    exact he.symm
  rw [decomp, decomp row, Function.update_self]
  have same : (∑ p ∈ Finset.univ.erase (32 : Fin 33),
      if j < p then Function.update row 32 (-row 32) p * prev p j else 0) =
      ∑ p ∈ Finset.univ.erase (32 : Fin 33), if j < p then row p * prev p j else 0 := by
    apply Finset.sum_congr rfl
    intro p hp
    rw [Function.update_of_ne (Finset.mem_erase.mp hp).1]
  rw [same]
  ring

/-- Exactly binary-representable inputs for which the premature store reverses the sign. -/
theorem racedRow33_sign_flip_witness :
    ∃ (row : Fin 33 → ℚ) (prev : Fin 33 → Fin 33 → ℚ),
      specRow33 row prev 0 = 9 / 32 ∧ racedRow33 row prev 0 = -(9 / 32) ∧
      racedRow33 row prev ≠ specRow33 row prev := by
  let row : Fin 33 → ℚ := fun p => if p = 32 then 3 / 4 else 0
  let prev : Fin 33 → Fin 33 → ℚ := fun p j =>
    if p = j then 1 else if p = 32 ∧ j = 0 then -(3 / 8) else 0
  have hs : specRow33 row prev 0 = 9 / 32 := by
    unfold specRow33
    rw [Finset.sum_eq_single (32 : Fin 33)]
    · norm_num [row, prev]
    · intro p _ hp
      simp [row, hp]
    · simp
  have he := racedRow33_error row prev 0 (by decide)
  have hr : racedRow33 row prev 0 = -(9 / 32) := by
    rw [hs] at he
    norm_num [row, prev] at he
    linarith
  refine ⟨row, prev, hs, hr, fun e => ?_⟩
  rw [e, hs] at hr
  norm_num at hr

end MLResearch.GDNTreeWYAndBlockInverse
