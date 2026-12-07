/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Nat.ModEq
import Mathlib.Tactic

/-!
# GDN state and predictor work below one shared condition

The roots of a speculative forest have depth one. The condition supplies their common state,
phase and round zero. Dense-image and predictor counts exclude the condition. Eager copies
include its fork, and the epoch traversal counts completed boundaries even at terminal nodes.
-/

namespace MLResearch.MTPGdnEpochTree

mutual
  /-- One speculative node with an ordered forest of children. -/
  inductive Rose where
    /-- Form a node from its immediate children. -/
    | node (children : Forest)

  /-- Siblings that all inherit the same parent state. -/
  inductive Forest where
    /-- The parent has no children. -/
    | nil
    /-- Add one sibling ahead of the remaining siblings. -/
    | cons (tree : Rose) (rest : Forest)
end

/-- Number of immediate children of the parent. -/
def arity : Forest → ℕ
  | .nil => 0
  | .cons _ rest => arity rest + 1

/-- Total number of speculative nodes below the parent. -/
def nodes : Forest → ℕ
  | .nil => 0
  | .cons (.node c) r => 1 + nodes c + nodes r

/-- Number of terminal speculative nodes. -/
def leaves : Forest → ℕ
  | .nil => 0
  | .cons (.node c) r => (if arity c = 0 then 1 else 0) + leaves c + leaves r

/-- Number of speculative nodes with at least one child. -/
def internal : Forest → ℕ
  | .nil => 0
  | .cons (.node c) r => (if arity c = 0 then 0 else 1) + internal c + internal r

/-- Maximum number of speculative hops on a path from the parent. -/
def height : Forest → ℕ
  | .nil => 0
  | .cons (.node c) r => max (height c + 1) (height r)

/-- Every speculative node contributes exactly once, either as an internal node or as a leaf. -/
theorem internal_add_leaves_eq_nodes : ∀ f : Forest, internal f + leaves f = nodes f
  | .nil => rfl
  | .cons (.node c) r => by
    have hc := internal_add_leaves_eq_nodes c
    have hr := internal_add_leaves_eq_nodes r
    simp only [internal, leaves, nodes]
    split <;> omega

/-- The dense-internal evaluator persists one image at every node that has a subtree consumer. -/
def persistentWrites (f : Forest) : ℕ := internal f

/-- Suppressing the persistent leaf store saves exactly one image per leaf. -/
theorem persistentWrites_eq_nodes_sub_leaves (f : Forest) :
    persistentWrites f = nodes f - leaves f := by
  unfold persistentWrites
  have := internal_add_leaves_eq_nodes f
  omega

/-- Copies below the speculative nodes, excluding the fork at their common parent. -/
def forestCopies : Forest → ℕ
  | .nil => 0
  | .cons (.node c) r => (arity c - 1) + forestCopies c + forestCopies r

/-- An eager fork reuses one parent image and copies it for each additional child. -/
def eagerCopies : Rose → ℕ
  | .node c => (arity c - 1) + forestCopies c

/-- Each speculative root starts with one image, and each copy creates one more leaf image. -/
theorem forestCopies_add_arity_eq_leaves : ∀ f : Forest, forestCopies f + arity f = leaves f
  | .nil => rfl
  | .cons (.node c) r => by
    have hc := forestCopies_add_arity_eq_leaves c
    have hr := forestCopies_add_arity_eq_leaves r
    simp only [forestCopies, arity, leaves]
    split <;> omega

/-- Number of terminal nodes in a rooted tree, including the root if it has no children. -/
def roseLeaves : Rose → ℕ
  | .node c => (if arity c = 0 then 1 else 0) + leaves c

/-- A rooted traversal uses exactly one initial image in addition to its eager copies. -/
theorem eagerCopies_add_one_eq_leaves (t : Rose) : eagerCopies t + 1 = roseLeaves t := by
  cases t with
  | node c =>
    have := forestCopies_add_arity_eq_leaves c
    simp only [eagerCopies, roseLeaves]
    split <;> omega

/-- Eager copies for the whole offer, including the fork at the shared condition. -/
def copies (f : Forest) : ℕ := eagerCopies (.node f)

/-- For a nonempty offer the first terminal image is free and every other leaf costs a copy. -/
theorem copies_eq_leaves_sub_one (f : Forest) (hne : f ≠ .nil) : copies f = leaves f - 1 := by
  cases f with
  | nil => exact (hne rfl).elim
  | cons t r =>
    have h := eagerCopies_add_one_eq_leaves (.node (.cons t r))
    simpa [copies, roseLeaves, arity] using congrArg (fun n : ℕ => n - 1) h

/-- An empty offer never forks the condition. -/
theorem copies_empty : copies .nil = 0 := rfl

section Readout

variable {R : Type*} [CommRing R] {dk dv : ℕ}

/-- Contract the key axis of a key-by-value state with a query. -/
def action (S : Fin dk → Fin dv → R) (x : Fin dk → R) (j : Fin dv) : R :=
  ∑ i, S i j * x i

/-- Contraction is additive in the state. -/
theorem action_add_state (S T : Fin dk → Fin dv → R) (x : Fin dk → R) (j : Fin dv) :
    action (fun i a => S i a + T i a) x j = action S x j + action T x j := by
  simp [action, add_mul, Finset.sum_add_distrib]

/-- Scaling the state scales its contraction. -/
theorem action_scale_state (s : R) (S : Fin dk → Fin dv → R) (x : Fin dk → R) (j : Fin dv) :
    action (fun i a => s * S i a) x j = s * action S x j := by
  simp [action, mul_assoc, Finset.mul_sum]

/-- Contraction is additive in the query. -/
theorem action_add_query (S : Fin dk → Fin dv → R) (x y : Fin dk → R) (j : Fin dv) :
    action S (fun i => x i + y i) j = action S x j + action S y j := by
  simp [action, mul_add, Finset.sum_add_distrib]

/-- Scaling the query scales its contraction. -/
theorem action_scale_query (s : R) (S : Fin dk → Fin dv → R) (x : Fin dk → R) (j : Fin dv) :
    action S (fun i => s * x i) j = s * action S x j := by
  simp [action, Finset.mul_sum, mul_left_comm]

/-- A rank-one update contracts to a dot product times its value-side vector. -/
theorem action_outer (k x : Fin dk → R) (v : Fin dv → R) (j : Fin dv) :
    action (fun i a => k i * v a) x j = (∑ i, k i * x i) * v j := by
  simp [action, Finset.sum_mul, mul_right_comm]

/-- Raw operands retained at a speculative node for later replay. -/
structure RawUpdate (R : Type*) (dk dv : ℕ) where
  /-- Multiplicative state decay. -/
  decay : R
  /-- Delta-rule gate. -/
  beta : R
  /-- Key coordinates. -/
  key : Fin dk → R
  /-- Target value coordinates. -/
  value : Fin dv → R

/-- Gated correction of the prediction from the decayed parent state. -/
def corr (S : Fin dk → Fin dv → R) (u : RawUpdate R dk dv) (j : Fin dv) : R :=
  u.beta * (u.value j - u.decay * action S u.key j)

/-- Serial dense delta-rule update. -/
def step (S : Fin dk → Fin dv → R) (u : RawUpdate R dk dv) (i : Fin dk) (j : Fin dv) : R :=
  u.decay * S i j + u.key i * corr S u j

/-- Gated key-query inner product. -/
def eta (u : RawUpdate R dk dv) (q : Fin dk → R) : R := u.beta * ∑ i, u.key i * q i

/-- Push the query into the parent and add the value contribution of the current node. -/
def leafReadout (parent : (Fin dk → R) → Fin dv → R) (u : RawUpdate R dk dv)
    (q : Fin dk → R) (j : Fin dv) : R :=
  parent (fun i => u.decay * (q i - eta u q * u.key i)) j + eta u q * u.value j

/-- In exact arithmetic a leaf can emit the dense readout directly from its parent. -/
theorem leaf_readout_eq_dense (S : Fin dk → Fin dv → R) (u : RawUpdate R dk dv)
    (q : Fin dk → R) (j : Fin dv) : action (step S u) q j = leafReadout (action S) u q j := by
  change action (fun i a => u.decay * S i a + u.key i * corr S u a) q j = _
  rw [action_add_state, action_scale_state, action_outer, leafReadout, action_scale_query]
  have hsub : action S (fun i => q i - eta u q * u.key i) j =
      action S q j - eta u q * action S u.key j := by
    simp [action, mul_sub, Finset.sum_sub_distrib, Finset.mul_sum, mul_left_comm]
  rw [hsub, corr, eta]
  ring

/-- Replay a chronological list of retained updates starting at the committed checkpoint. -/
def densePath (S : Fin dk → Fin dv → R) : List (RawUpdate R dk dv) → Fin dk → Fin dv → R
  | [] => S
  | u :: us => densePath (step S u) us

/-- Compose the adjusted-query readouts along the same chronological path. -/
def projectPath (parent : (Fin dk → R) → Fin dv → R) :
    List (RawUpdate R dk dv) → (Fin dk → R) → Fin dv → R
  | [] => parent
  | u :: us => projectPath (leafReadout parent u) us

/-- Raw updates from any parent reconstruct every dense descendant readout on the chosen path. -/
theorem descendant_path_reconstruction (S : Fin dk → Fin dv → R) (us : List (RawUpdate R dk dv)) :
    projectPath (action S) us = action (densePath S us) := by
  induction us generalizing S with
  | nil => rfl
  | cons u us ih =>
    have hu : leafReadout (action S) u = action (step S u) := by
      funext q j
      exact (leaf_readout_eq_dense S u q j).symm
    simpa only [densePath, projectPath, hu] using ih (step S u)

/-- Basis queries recover individual dense entries if the winning descendant is materialized. -/
theorem reconstruct_entry (S : Fin dk → Fin dv → R) (us : List (RawUpdate R dk dv))
    (i : Fin dk) (j : Fin dv) :
    projectPath (action S) us (fun a => if a = i then 1 else 0) j = densePath S us i j := by
  rw [descendant_path_reconstruction]
  simp [action, mul_ite]

end Readout

/-- Depth-first enumeration of speculative depths when the parent is at depth `d`. -/
def depthsFrom (d : ℕ) : Forest → List ℕ
  | .nil => []
  | .cons (.node c) r => (d + 1) :: (depthsFrom (d + 1) c ++ depthsFrom d r)

/-- Multiplicity of a depth in the speculative forest. The condition contributes no entry. -/
def levelWidth (f : Forest) (j : ℕ) : ℕ := (depthsFrom 0 f).count j

private theorem mem_depthsFrom (d j : ℕ) : ∀ f : Forest,
    j ∈ depthsFrom d f ↔ d < j ∧ j ≤ d + height f
  | .nil => by simp [depthsFrom, height]
  | .cons (.node c) r => by
    rw [depthsFrom, List.mem_cons, List.mem_append, mem_depthsFrom (d + 1) j c,
      mem_depthsFrom d j r, height]
    omega

/-- Exactly the positive depths through the height are present, including the deepest level. -/
theorem level_present_to_height (f : Forest) (j : ℕ) :
    0 < levelWidth f j ↔ 0 < j ∧ j ≤ height f := by
  simpa [levelWidth, List.count_pos_iff] using mem_depthsFrom 0 j f

/-- Phase after processing one node with this incoming phase. -/
def advance (P s : ℕ) : ℕ := (s + 1) % P

/-- Operational progression along a path of `j` speculative nodes. -/
def exitPhase (P φ : ℕ) : ℕ → ℕ
  | 0 => φ
  | j + 1 => advance P (exitPhase P φ j)

/-- Along any depth-`j` path, repeated increments give the canonical phase. -/
theorem exitPhase_depth {P φ : ℕ} (hφ : φ < P) (j : ℕ) :
    exitPhase P φ j = (φ + j) % P := by
  induction j with
  | zero => simp [exitPhase, Nat.mod_eq_of_lt hφ]
  | succ j ih =>
    rw [exitPhase, advance, ih]
    exact Nat.mod_add_mod (φ + j) P 1

/-- Execute each root from phase `s`, passing its exit phase to its children and charging a
dense flush on every wrap. Siblings inherit the same phase from their common parent. -/
def epochCount (P s : ℕ) : Forest → ℕ
  | .nil => 0
  | .cons (.node c) r =>
    let next := advance P s
    (if next = 0 then 1 else 0) + epochCount P next c + epochCount P s r

private theorem epochCount_depths (P φ d : ℕ) : ∀ f : Forest,
    epochCount P ((φ + d) % P) f =
      (depthsFrom d f).countP (fun j => (φ + j) % P == 0)
  | .nil => rfl
  | .cons (.node c) r => by
    have hnext : advance P ((φ + d) % P) = (φ + (d + 1)) % P := by
      simp only [advance, Nat.mod_add_mod, Nat.add_assoc]
    rw [epochCount, hnext, epochCount_depths P φ (d + 1) c, epochCount_depths P φ d r,
      depthsFrom, List.countP_cons, List.countP_append]
    simp only [beq_iff_eq]
    omega

private theorem boundary_mul {P φ k : ℕ} (hφ : φ < P) (hk : 1 ≤ k) :
    φ + (k * P - φ) = k * P := by
  have h : 1 * P ≤ k * P := Nat.mul_le_mul_right P hk
  simp only [one_mul] at h
  omega

/-- For a valid depth, a wrap has exactly one epoch index, the quotient at that depth. -/
private theorem wrap_indicator {P φ H j : ℕ} (hP : 0 < P) (hφ : φ < P)
    (hj : 0 < j) (hjH : j ≤ H) :
    (if (φ + j) % P = 0 then 1 else 0) =
      ∑ k ∈ Finset.Icc 1 ((φ + H) / P), (if j = k * P - φ then 1 else 0 : ℕ) := by
  have index {k : ℕ} (hk : 1 ≤ k) (heq : j = k * P - φ) : φ + j = k * P := by
    rw [heq, boundary_mul hφ hk]
  by_cases hw : (φ + j) % P = 0
  · let k := (φ + j) / P
    have hmul : k * P = φ + j := Nat.div_mul_cancel (Nat.dvd_iff_mod_eq_zero.mpr hw)
    have hk : k ∈ Finset.Icc 1 ((φ + H) / P) := by
      apply Finset.mem_Icc.mpr
      constructor
      · apply Nat.pos_of_ne_zero
        intro hz
        rw [hz, zero_mul] at hmul
        omega
      · exact Nat.div_le_div_right (Nat.add_le_add_left hjH φ)
    have hmatch : j = k * P - φ := by omega
    rw [ite_eq_left hw, Finset.sum_eq_single k, ite_eq_left hmatch]
    · intro m hm hmk
      apply ite_eq_right
      intro heq
      have hm' := index (Finset.mem_Icc.mp hm).1 heq
      exact hmk (by rw [← Nat.mul_div_cancel m hP, ← hm'])
    · exact fun h => (h hk).elim
  · rw [ite_eq_right hw]
    symm
    apply Finset.sum_eq_zero
    intro k hk
    apply ite_eq_right
    intro heq
    exact hw (by rw [index (Finset.mem_Icc.mp hk).1 heq, Nat.mul_mod_left])

private theorem count_wraps {P φ H : ℕ} (hP : 0 < P) (hφ : φ < P)
    (ds : List ℕ) (hds : ∀ j ∈ ds, 0 < j ∧ j ≤ H) :
    ds.countP (fun j => (φ + j) % P == 0) =
      ∑ k ∈ Finset.Icc 1 ((φ + H) / P), ds.count (k * P - φ) := by
  induction ds with
  | nil => simp
  | cons j ds ih =>
    obtain ⟨hj, hjH⟩ := hds j List.mem_cons_self
    simp only [List.countP_cons, List.count_cons, beq_iff_eq, Finset.sum_add_distrib]
    rw [ih (fun i hi => hds i (List.mem_cons_of_mem _ hi)), wrap_indicator hP hφ hj hjH]

/-- Executing **all** speculative nodes, including terminal boundaries, charges the full
width at precisely the depths `k * P - φ`, with `φ` taken after the shared condition. -/
theorem epochCount_eq_levels {P φ : ℕ} (hP : 0 < P) (hφ : φ < P) (f : Forest) :
    epochCount P φ f =
      ∑ k ∈ Finset.Icc 1 ((φ + height f) / P), levelWidth f (k * P - φ) := by
  have hd := epochCount_depths P φ 0 f
  simp only [Nat.add_zero, Nat.mod_eq_of_lt hφ] at hd
  rw [hd]
  apply count_wraps hP hφ
  intro j hj
  simpa using (mem_depthsFrom 0 j f).mp hj

/-- The traversal has no dense flush exactly when the first boundary lies above its height. -/
theorem no_flush_iff {P φ : ℕ} (hP : 0 < P) (hφ : φ < P) (f : Forest) :
    epochCount P φ f = 0 ↔ height f < P - φ := by
  rw [epochCount_eq_levels hP hφ]
  constructor
  · intro hz
    by_contra! hcross
    have hwidth := (level_present_to_height f (P - φ)).mpr ⟨by omega, hcross⟩
    have hk : 1 ∈ Finset.Icc 1 ((φ + height f) / P) := by
      simp only [Finset.mem_Icc, le_refl, true_and, Nat.le_div_iff_mul_le hP, one_mul]
      omega
    have hle := Finset.single_le_sum (f := fun k => levelWidth f (k * P - φ))
      (fun _ _ => Nat.zero_le _) hk
    rw [hz, one_mul] at hle
    omega
  · intro h
    have hdiv := Nat.div_eq_of_lt (show φ + height f < P by omega)
    simp [hdiv]

/-- With one boundary, including a boundary on the last level, its width is the entire charge. -/
theorem one_boundary {P φ : ℕ} (hP : 0 < P) (hφ : φ < P) (f : Forest)
    (hfirst : P - φ ≤ height f) (hsecond : height f < P - φ + P) :
    epochCount P φ f = levelWidth f (P - φ) := by
  have hdiv : (φ + height f) / P = 1 := Nat.div_eq_of_lt_le (by omega) (by omega)
  simp [epochCount_eq_levels hP hφ, hdiv]

/-- For equal budgets in the single-boundary regime, a width-one neck saves exactly
`q - 1` dense flushes compared with width `q > 1`. -/
theorem neck_fanout_dominates {P φ q : ℕ} (hP : 0 < P) (hφ : φ < P) (neck fan : Forest)
    (_budget : nodes neck = nodes fan) (hn : P - φ ≤ height neck)
    (hn' : height neck < P - φ + P) (hf : P - φ ≤ height fan)
    (hf' : height fan < P - φ + P) (wn : levelWidth neck (P - φ) = 1)
    (wf : levelWidth fan (P - φ) = q) (hq : 1 < q) :
    epochCount P φ neck < epochCount P φ fan ∧
      epochCount P φ fan - epochCount P φ neck = q - 1 := by
  rw [one_boundary hP hφ neck hn hn', one_boundary hP hφ fan hf hf', wn, wf]
  exact ⟨hq, rfl⟩

/-- With several boundaries, weakly reducing the width at every crossing suffices. -/
theorem epochCount_le_of_widths {P φ : ℕ} (hP : 0 < P) (hφ : φ < P) (a b : Forest)
    (hh : height a = height b)
    (hw : ∀ k ∈ Finset.Icc 1 ((φ + height b) / P),
      levelWidth a (k * P - φ) ≤ levelWidth b (k * P - φ)) :
    epochCount P φ a ≤ epochCount P φ b := by
  rw [epochCount_eq_levels hP hφ, epochCount_eq_levels hP hφ, hh]
  exact Finset.sum_le_sum hw

/-- A single winning path, or a serial speculative offer, of length `h`. -/
def chain : ℕ → Forest
  | 0 => .nil
  | h + 1 => .cons (.node (chain h)) .nil

/-- A chain has one node for each hop. -/
theorem nodes_chain (h : ℕ) : nodes (chain h) = h := by
  induction h with
  | zero => rfl
  | succ h ih => simp [chain, nodes, ih, Nat.add_comm]

/-- A chain uses its entire node budget on its deepest path. -/
theorem height_chain (h : ℕ) : height (chain h) = h := by
  induction h with
  | zero => rfl
  | succ h ih => simp [chain, height, ih]

private theorem depthsFrom_chain (p h : ℕ) : depthsFrom p (chain h) = List.range' (p + 1) h := by
  induction h generalizing p with
  | zero => rfl
  | succ h ih => simp [chain, depthsFrom, ih, List.range'_succ]

/-- A winning path alone flushes exactly the number of epochs completed in its committed
length. This count includes the last committed node if it is on a boundary. -/
theorem winning_path_flushes {P φ : ℕ} (hP : 0 < P) (hφ : φ < P) (h : ℕ) :
    epochCount P φ (chain h) = (φ + h) / P := by
  rw [epochCount_eq_levels hP hφ, height_chain]
  have hw (k : ℕ) (hk : k ∈ Finset.Icc 1 ((φ + h) / P)) :
      levelWidth (chain h) (k * P - φ) = 1 := by
    obtain ⟨hlo, hhi⟩ := Finset.mem_Icc.mp hk
    have hmul := (Nat.le_div_iff_mul_le hP).mp hhi
    have hlow : P ≤ k * P := by simpa using Nat.mul_le_mul_right P hlo
    have hmem : k * P - φ ∈ depthsFrom 0 (chain h) := by
      rw [mem_depthsFrom, height_chain]
      omega
    have hnodup : (depthsFrom 0 (chain h)).Nodup := by
      rw [depthsFrom_chain]
      exact List.nodup_range' 1
    exact List.count_eq_one_of_mem hnodup hmem
  calc
    _ = ∑ _k ∈ Finset.Icc 1 ((φ + h) / P), 1 := Finset.sum_congr rfl hw
    _ = _ := by simp [Nat.card_Icc]

/-- Any committed prefix of at most `h` hops flushes at most this many dense checkpoints. -/
theorem winning_path_flush_bound {P φ a h : ℕ} (hP : 0 < P) (hφ : φ < P) (hle : a ≤ h) :
    epochCount P φ (chain a) ≤ (φ + h) / P := by
  rw [winning_path_flushes hP hφ]
  exact Nat.div_le_div_right (Nat.add_le_add_left hle φ)

/-- A leaf in the seven-node examples. -/
private def tip : Rose := .node .nil

/-- The common three terminal grandchildren in the examples. -/
private def triple : Forest := .cons tip (.cons tip (.cons tip .nil))

/-- The early fork has roots `a,b,c`, a child `ax`, and children `axu,axv,axw` of `ax`. -/
def earlyFork : Forest :=
  .cons (.node (.cons (.node triple) .nil)) (.cons tip (.cons tip .nil))

/-- The delayed fork has root `a`, children `ax,ay,az`, and children `axu,axv,axw` of `ax`. -/
def delayedFork : Forest :=
  .cons (.node (.cons (.node triple) (.cons tip (.cons tip .nil)))) .nil

/-- Both seven-node offers have two internal nodes, five leaves and four eager copies. -/
theorem seven_node_counts :
    (nodes earlyFork, internal earlyFork, leaves earlyFork, copies earlyFork) = (7, 2, 5, 4) ∧
    (nodes delayedFork, internal delayedFork, leaves delayedFork, copies delayedFork) =
      (7, 2, 5, 4) := by decide

/-- Moving the root fork down one hop exchanges the first two widths. -/
theorem seven_node_widths :
    (height earlyFork, levelWidth earlyFork 1, levelWidth earlyFork 2, levelWidth earlyFork 3) =
      (3, 3, 1, 3) ∧
    (height delayedFork, levelWidth delayedFork 1, levelWidth delayedFork 2,
      levelWidth delayedFork 3) = (3, 1, 3, 3) := by decide

/-- At period eight, the phase-six and phase-seven boundaries favor opposite fork positions. -/
theorem seven_node_flush_pairs :
    (epochCount 8 0 earlyFork, epochCount 8 0 delayedFork) = (0, 0) ∧
    (epochCount 8 6 earlyFork, epochCount 8 6 delayedFork) = (1, 3) ∧
    (epochCount 8 7 earlyFork, epochCount 8 7 delayedFork) = (3, 1) := by decide

/-- An empty offer has no flush even at phase seven. A terminal wrap counts, and a second
wrap eight hops later also counts on a serial path. -/
theorem terminal_boundaries :
    epochCount 8 7 .nil = 0 ∧ epochCount 8 0 (chain 8) = 1 ∧
    epochCount 8 7 (chain 1) = 1 ∧ epochCount 8 7 (chain 9) = 2 := by decide

/-- A witness assigns a round to every speculative node. The parent ran at `p` and all
assigned rounds must be at most `cap`. Separate branches may run in the same round. -/
inductive RoundSchedule : Forest → ℕ → ℕ → Type where
  /-- An empty sibling list requires no assignment. -/
  | nil {p cap : ℕ} : RoundSchedule .nil p cap
  /-- Choose a strictly later round for one root. Its children inherit that round and the
  remaining siblings still depend directly on the original parent. -/
  | cons {c r : Forest} {p cap : ℕ} (round : ℕ) (afterParent : p < round) (within : round ≤ cap)
      (children : RoundSchedule c round cap) (siblings : RoundSchedule r p cap) :
      RoundSchedule (.cons (.node c) r) p cap

/-- Following a deepest branch lower-bounds the last possible round of every legal schedule. -/
theorem schedule_height_le {f : Forest} {p cap : ℕ} (s : RoundSchedule f p cap)
    (hp : p ≤ cap) : p + height f ≤ cap := by
  induction s with
  | nil => simpa [height] using hp
  | cons round later within _ _ ihc ihr =>
    have hc := ihc within
    have hr := ihr hp
    simp only [height]
    omega

/-- Assign absolute depth as the round, attaining the height bound for any incoming round. -/
def depthSchedule (p cap : ℕ) : (f : Forest) → p + height f ≤ cap → RoundSchedule f p cap
  | .nil, _ => .nil
  | .cons (.node c) r, h =>
    have hc : p + 1 + height c ≤ cap := by
      simp only [height] at h
      omega
    have hr : p + height r ≤ cap := by
      simp only [height] at h
      omega
    .cons (p + 1) (by omega) (by omega) (depthSchedule (p + 1) cap c hc)
      (depthSchedule p cap r hr)

private theorem exists_schedule (f : Forest) : ∃ cap, Nonempty (RoundSchedule f 0 cap) :=
  ⟨height f, ⟨depthSchedule 0 (height f) f (by simp)⟩⟩

/-- Least number of sequential predictor rounds for a forest below the round-zero condition. -/
noncomputable def span (f : Forest) : ℕ := by
  classical
  exact Nat.find (exists_schedule f)

/-- The minimum sequential predictor span equals the height under unrestricted sibling parallelism. -/
theorem span_eq_height (f : Forest) : span f = height f := by
  classical
  apply Nat.le_antisymm
  · exact Nat.find_min' (exists_schedule f) ⟨depthSchedule 0 (height f) f (by simp)⟩
  · obtain ⟨s⟩ := Nat.find_spec (exists_schedule f)
    simpa only [Nat.zero_add, span] using schedule_height_le s (Nat.zero_le _)

/-- A serial offer requires one predictor round per speculative node. -/
theorem span_chain (h : ℕ) : span (chain h) = nodes (chain h) := by
  rw [span_eq_height, height_chain, nodes_chain]

/-- At budget seven, both three-level trees use three predictor rounds and the chain uses seven. -/
theorem seven_node_spans : span earlyFork = 3 ∧ span delayedFork = 3 ∧ span (chain 7) = 7 := by
  simp only [span_eq_height, height_chain]
  decide

end MLResearch.MTPGdnEpochTree
