/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common

/-!
# Simultaneous multicast placement and exact sparse GQA replay

Each net carries one immutable payload. Uncrossing its pinned minimum cuts
gives a single placement attaining every edge bound on a compute tree.
This optimizes prescribed transfers with unrestricted task capacity. The
numerical contract separately fixes the entire row-local transition program.
-/

namespace MLResearch.GQATreePlacementAndNativeReplay

open Finset

noncomputable section

/-- The vertex set includes both fixed terminals and movable computations. -/
structure Hypergraph (V ι : Type) where
  /-- Producer and all consumers of one payload. -/
  net : ι → Finset V
  /-- Bytes charged once on each traversed link. -/
  bytes : ι → ℕ

variable {V ι : Type} [DecidableEq V]

/-- A net has at least one endpoint on each side. -/
def Crosses (e X : Finset V) : Prop :=
  (∃ a ∈ e, a ∈ X) ∧ ∃ b ∈ e, b ∉ X

/-- Crossing can be tested on the endpoints alone. -/
instance crossesDecidable (e X : Finset V) : Decidable (Crosses e X) := by
  unfold Crosses
  infer_instance

/-- One charge for a shared net, independent of fan-out. -/
def indicator (e X : Finset V) : ℕ := if Crosses e X then 1 else 0

/-- If both uncrossed cuts split the net, each original cut splits it too. -/
theorem single_net_submodular (e X Y : Finset V) :
    indicator e (X ∩ Y) + indicator e (X ∪ Y) ≤ indicator e X + indicator e Y := by
  have hi : Crosses e (X ∩ Y) → Crosses e X ∨ Crosses e Y := by
    rintro ⟨⟨a, ha, h⟩, b, hb, k⟩
    obtain ⟨hx, hy⟩ := mem_inter.mp h
    by_cases hbx : b ∈ X
    · exact .inr ⟨⟨a, ha, hy⟩, b, hb, fun hby => k (mem_inter.mpr ⟨hbx, hby⟩)⟩
    · exact .inl ⟨⟨a, ha, hx⟩, b, hb, hbx⟩
  have hu : Crosses e (X ∪ Y) → Crosses e X ∨ Crosses e Y := by
    rintro ⟨⟨a, ha, h⟩, b, hb, k⟩
    rcases mem_union.mp h with hx | hy
    · exact .inl ⟨⟨a, ha, hx⟩, b, hb, fun t => k (mem_union_left _ t)⟩
    · exact .inr ⟨⟨a, ha, hy⟩, b, hb, fun t => k (mem_union_right _ t)⟩
  have both : Crosses e (X ∩ Y) → Crosses e (X ∪ Y) → Crosses e X ∧ Crosses e Y := by
    rintro ⟨⟨a, ha, h⟩, _⟩ ⟨_, b, hb, k⟩
    obtain ⟨hx, hy⟩ := mem_inter.mp h
    exact ⟨⟨⟨a, ha, hx⟩, b, hb, fun t => k (mem_union_left _ t)⟩,
      ⟨⟨a, ha, hy⟩, b, hb, fun t => k (mem_union_right _ t)⟩⟩
  unfold indicator
  grind

variable [Fintype ι] (G : Hypergraph V ι)

/-- Total multicast bytes crossing a vertex cut. -/
def cut (X : Finset V) : ℕ := ∑ i, G.bytes i * indicator (G.net i) X

/-- Nonnegative weighting and summation preserve the single-net inequality. -/
theorem shared_net_cut_submodular (X Y : Finset V) :
    cut G (X ∩ Y) + cut G (X ∪ Y) ≤ cut G X + cut G Y := by
  unfold cut
  rw [← sum_add_distrib, ← sum_add_distrib]
  refine sum_le_sum fun i _ => ?_
  rw [← Nat.left_distrib, ← Nat.left_distrib]
  exact Nat.mul_le_mul_left _ (single_net_submodular _ _ _)

/-- Reversing a cut leaves its traffic unchanged. -/
theorem shared_net_cut_symm [Fintype V] (X : Finset V) : cut G Xᶜ = cut G X := by
  apply sum_congr rfl
  intro i _
  have h : Crosses (G.net i) Xᶜ ↔ Crosses (G.net i) X := by
    simp only [Crosses, mem_compl, not_not, and_comm]
  simp only [indicator, h]

section Pins

variable [Finite V]

/-- Complement the second argument of submodularity and flip the union. -/
theorem shared_net_cut_posimodular (X Y : Finset V) :
    cut G (X \ Y) + cut G (Y \ X) ≤ cut G X + cut G Y := by
  let := Fintype.ofFinite V
  have h := shared_net_cut_submodular G X Yᶜ
  rw [shared_net_cut_symm, ← shared_net_cut_symm G (X ∪ Yᶜ), compl_union, compl_compl,
    inter_comm Xᶜ] at h
  rwa [sdiff_eq_inter_compl, sdiff_eq_inter_compl]

/-- Membership on terminals T is fixed exactly by the requested side A. -/
def Feasible (T A X : Finset V) : Prop := ∀ v ∈ T, v ∈ X ↔ v ∈ A

/-- Optimality among all extensions of the terminal partition. -/
def Optimal (T A X : Finset V) : Prop :=
  Feasible T A X ∧ ∀ Y, Feasible T A Y → cut G X ≤ cut G Y

private theorem optimal_exists (T A : Finset V) : ∃ X, Optimal G T A X := by
  classical
  let := Fintype.ofFinite V
  let F := univ.filter (Feasible T A)
  have mem (X) : X ∈ F ↔ Feasible T A X := by simp [F]
  obtain ⟨X, hx, hmin⟩ := exists_min_image F (cut G) ⟨A, (mem A).mpr fun _ _ => Iff.rfl⟩
  exact ⟨X, (mem X).mp hx, fun Y hy => hmin Y ((mem Y).mpr hy)⟩

omit [Finite V] in
private theorem uncross {T A B X Y U W : Finset V}
    (hx : Optimal G T A X) (hy : Optimal G T B Y)
    (hu : Feasible T A U) (hw : Feasible T B W)
    (h : cut G U + cut G W ≤ cut G X + cut G Y) : Optimal G T A U := by
  have hle := hy.2 W hw
  exact ⟨hu, fun Z hz => le_trans (by omega : cut G U ≤ cut G X) (hx.2 Z hz)⟩

omit [Finite V] in
private theorem optimal_inter {T A B X Y : Finset V} (hab : A ⊆ B)
    (hx : Optimal G T A X) (hy : Optimal G T B Y) : Optimal G T A (X ∩ Y) := by
  refine uncross G hx hy ?_ ?_ (shared_net_cut_submodular G X Y)
  · intro v hv
    rw [mem_inter, hx.1 v hv, hy.1 v hv]
    exact and_iff_left_of_imp fun h => hab h
  · intro v hv
    rw [mem_union, hx.1 v hv, hy.1 v hv]
    exact or_iff_right_of_imp fun h => hab h

omit [Finite V] in
/-- Every nonempty finite intersection of optima is optimal. -/
theorem optimal_pinned_intersection (T A : Finset V) (S : Finset (Finset V)) (hs : S.Nonempty)
    (h : ∀ X ∈ S, Optimal G T A X) : Optimal G T A (S.inf' hs id) :=
  inf'_induction hs id (fun _ hx _ hy => optimal_inter G (Subset.refl _) hx hy) h

/-- Intersecting all optima gives the unique least optimum, even for trivial partitions. -/
theorem minimal_pinned_cut_exists (T A : Finset V) :
    ∃! X, Optimal G T A X ∧ ∀ Y, Optimal G T A Y → X ⊆ Y := by
  classical
  let := Fintype.ofFinite V
  let S := univ.filter (Optimal G T A)
  have mem (X) : X ∈ S ↔ Optimal G T A X := by simp [S]
  obtain ⟨Z, hz⟩ := optimal_exists G T A
  have hs : S.Nonempty := ⟨Z, (mem Z).mpr hz⟩
  have opt := optimal_pinned_intersection G T A S hs fun X hx => (mem X).mp hx
  have least : ∀ Y, Optimal G T A Y → S.inf' hs id ⊆ Y :=
    fun Y hy => inf'_le id ((mem Y).mpr hy)
  exact ⟨_, ⟨opt, least⟩, fun Y hy => Subset.antisymm (hy.2 _ opt) (least Y hy.1)⟩

/-- Canonical source side, with all ties broken by inclusion. -/
def minSide (T A : Finset V) : Finset V :=
  (minimal_pinned_cut_exists G T A).exists.choose

/-- Minimum bytes for the prescribed terminal cut. -/
def minBytes (T A : Finset V) : ℕ := cut G (minSide G T A)

/-- The chosen side is optimal and lies inside every optimum. -/
theorem minSide_spec (T A : Finset V) :
    Optimal G T A (minSide G T A) ∧ ∀ Y, Optimal G T A Y → minSide G T A ⊆ Y :=
  (minimal_pinned_cut_exists G T A).exists.choose_spec

/-- Nested terminal sets give nested canonical cuts by intersection and union. -/
theorem nested_terminal_min_cuts {T A B : Finset V} (hab : A ⊆ B) :
    minSide G T A ⊆ minSide G T B := by
  have ha := minSide_spec G T A
  have hb := minSide_spec G T B
  exact Subset.trans (ha.2 _ (optimal_inter G hab ha.1 hb.1)) inter_subset_right

omit [Finite V] in
private theorem feasible_diff {T A B X Y : Finset V} (hd : Disjoint A B)
    (hx : Feasible T A X) (hy : Feasible T B Y) : Feasible T A (X \ Y) := by
  intro v hv
  rw [mem_sdiff, hx v hv, hy v hv]
  exact and_iff_left_of_imp fun h => disjoint_left.mp hd h

/-- For disjoint terminals posimodularity makes the first difference optimal. -/
theorem disjoint_terminal_min_cuts {T A B : Finset V} (hd : Disjoint A B) :
    Disjoint (minSide G T A) (minSide G T B) := by
  obtain ⟨ha, least⟩ := minSide_spec G T A
  have hb := (minSide_spec G T B).1
  have h := uncross G ha hb (feasible_diff hd ha.1 hb.1) (feasible_diff hd.symm hb.1 ha.1)
    (shared_net_cut_posimodular G _ _)
  exact disjoint_left.mpr fun _ hx => (mem_sdiff.mp (least _ h hx)).2

end Pins

variable [Fintype V]

/-! ## Rooted device trees -/

/-- A finite tree in ancestor order. Each nonroot vertex names its parent edge.
The ancestors of any one vertex form a chain. -/
structure RootedTree (D : Type) where
  /-- The one vertex without a parent edge. -/
  root : D
  /-- Descendant devices, including the vertex itself. -/
  desc : D → Finset D
  /-- All sites are reachable from the root. -/
  top : ∀ d, d ∈ desc root
  /-- Reflexivity of descent. -/
  self : ∀ d, d ∈ desc d
  /-- Descent is transitive. -/
  down : ∀ {u v}, v ∈ desc u → desc v ⊆ desc u
  /-- Distinct sites have distinct positions in the order. -/
  sep : ∀ {u v}, v ∈ desc u → u ∈ desc v → u = v
  /-- Two subtrees meeting at a site are nested. -/
  chain : ∀ {u v w}, w ∈ desc u → w ∈ desc v → u ∈ desc v ∨ v ∈ desc u

variable {D : Type} [Fintype D] [DecidableEq D]

/-- A star, including the one-link two-device instance. -/
def starTree (r : D) : RootedTree D where
  root := r
  desc u := if u = r then univ else {u}
  top := by simp
  self := by intro d; split <;> simp
  down := by
    intro u v h
    by_cases hu : u = r
    · simp [hu]
    · have : v = u := by simpa [hu] using h
      rw [this]
  sep := by
    intro u v h k
    split at h <;> split at k <;> simp_all
  chain := by
    intro u v w h k
    split at h <;> split at k <;> simp_all

/-- A chain rooted at zero, with one edge for each positive index. -/
def pathTree (n : ℕ) : RootedTree (Fin (n + 1)) where
  root := 0
  desc u := univ.filter (u ≤ ·)
  top := by simp
  self := by simp
  down := by
    intro u v h w hw
    simp only [mem_filter, mem_univ, true_and] at *
    exact le_trans h hw
  sep := by
    intro u v h k
    exact le_antisymm (mem_filter.mp h).2 (mem_filter.mp k).2
  chain := by
    intro u v _ _ _
    simpa using le_total v u

variable (t : RootedTree D) (p : D ↪ V)

/-- Parent edges indexed by their child. -/
def edges := univ.erase t.root

/-- Device terminals below a vertex. -/
def terminals (u : D) : Finset V := (t.desc u).image p

/-- The least optimum on each descendant partition. -/
def side (u : D) : Finset V := minSide G (univ.image p) (terminals t p u)

/-- Required traffic on each edge, before applying link prices. -/
def demand (u : D) : ℕ := minBytes G (univ.image p) (terminals t p u)

/-- All vertices whose cuts contain the task, with the root always available. -/
def candidates (v : V) := univ.filter fun u => u = t.root ∨ v ∈ side G t p u

private theorem deepest_exists (v : V) :
    ∃ u ∈ candidates G t p v, ∀ w ∈ candidates G t p v, (t.desc u).card ≤ (t.desc w).card :=
  exists_min_image _ (fun u => (t.desc u).card)
    ⟨t.root, mem_filter.mpr ⟨mem_univ _, .inl rfl⟩⟩

/-- Smallest descendant set on the task's chain, defaulting to the root. -/
def placement (v : V) : D := (deepest_exists G t p v).choose

/-- Inverse image of a device subtree under an assignment. -/
def preimageSide (x : V → D) (u : D) : Finset V := univ.filter fun v => x v ∈ t.desc u

private theorem comparable {v : V} {u w : D}
    (hu : u ∈ candidates G t p v) (hw : w ∈ candidates G t p v) :
    u ∈ t.desc w ∨ w ∈ t.desc u := by
  rcases (mem_filter.mp hu).2 with rfl | h
  · exact .inr (t.top _)
  rcases (mem_filter.mp hw).2 with rfl | k
  · exact .inl (t.top _)
  by_contra hn
  have hd : Disjoint (terminals t p u) (terminals t p w) := by
    apply disjoint_left.mpr
    intro a ha hb
    obtain ⟨i, hi, rfl⟩ := mem_image.mp ha
    exact hn (t.chain hi (p.injective.mem_finset_image.mp hb))
  exact disjoint_left.mp (disjoint_terminal_min_cuts G (T := univ.image p) hd) h k

/-- The placement realizes the entire family of canonical cuts simultaneously. -/
theorem laminar_cut_placement (u : D) (hu : u ≠ t.root) :
    preimageSide t (placement G t p) u = side G t p u := by
  ext v
  rw [preimageSide, mem_filter, and_iff_right (mem_univ v)]
  have hm : placement G t p v ∈ candidates G t p v := (deepest_exists G t p v).choose_spec.1
  constructor
  · intro h
    rcases (mem_filter.mp hm).2 with hr | hv
    · rw [hr] at h
      exact (hu (t.sep h (t.top _))).elim
    · exact nested_terminal_min_cuts G (image_subset_image (t.down h)) hv
  · intro hv
    have h : u ∈ candidates G t p v := mem_filter.mpr ⟨mem_univ _, .inr hv⟩
    rcases comparable G t p hm h with hle | hge
    · exact hle
    · have he := eq_of_subset_of_card_le (t.down hge) ((deepest_exists G t p v).choose_spec.2 u h)
      exact (show t.desc u = t.desc (placement G t p v) from he) ▸ t.self (placement G t p v)

/-- Terminals really are fixed, including the root terminal. -/
theorem placement_pinned (d : D) : placement G t p (p d) = d := by
  have h (u : D) : placement G t p (p d) ∈ t.desc u ↔ d ∈ t.desc u := by
    by_cases hu : u = t.root
    · simp [hu, t.top]
    have hv : p d ∈ preimageSide t (placement G t p) u ↔ d ∈ t.desc u := by
      rw [laminar_cut_placement G t p u hu]
      exact ((minSide_spec G _ _).1.1 _ (mem_image_of_mem p (mem_univ d))).trans
        p.injective.mem_finset_image
    simpa [preimageSide] using hv
  exact t.sep ((h _).mp (t.self _)) ((h d).mpr (t.self d))

/-- Every assignment respecting the pins pays the individual lower bound. -/
theorem edge_lower_bound (x : V → D) (hx : ∀ d, x (p d) = d) (u : D) :
    demand G t p u ≤ cut G (preimageSide t x u) := by
  apply (minSide_spec G (univ.image p) (terminals t p u)).1.2
  intro v hv
  obtain ⟨d, _, rfl⟩ := mem_image.mp hv
  simp [preimageSide, hx, terminals, p.injective.mem_finset_image]

/-- Even edges priced at zero carry the minimum traffic. -/
theorem edge_optimal (u : D) (hu : u ≠ t.root) :
    cut G (preimageSide t (placement G t p) u) = demand G t p u := by
  rw [laminar_cut_placement G t p u hu]
  rfl

/-! ## Unique-path multicast and Proposition 5 -/

/-- The root-to-site path consists of the nonroot ancestors of the site. -/
def rootPath (a : D) := (edges t).filter fun u => a ∈ t.desc u

/-- Delete the common prefix of the two root paths. -/
def route (a b : D) := symmDiff (rootPath t a) (rootPath t b)

/-- Union of all paths connecting placed endpoints of a net. -/
def multicastSpan (x : V → D) (e : Finset V) : Finset D :=
  e.biUnion fun a => e.biUnion fun b => route t (x a) (x b)

omit [Fintype V] [DecidableEq V] in
/-- This is the least edge set connecting all pairs, including for empty nets. -/
theorem multicast_span_least (x : V → D) (e : Finset V) (S : Finset D) :
    multicastSpan t x e ⊆ S ↔ ∀ a ∈ e, ∀ b ∈ e, route t (x a) (x b) ⊆ S := by
  simp only [multicastSpan, biUnion_subset_iff_forall_subset]

omit [DecidableEq V] in
/-- An edge of the minimal subtree is used precisely when the net crosses it. -/
theorem span_edge_iff (x : V → D) (e : Finset V) {u : D} (hu : u ∈ edges t) :
    u ∈ multicastSpan t x e ↔ Crosses e (preimageSide t x u) := by
  simp only [multicastSpan, mem_biUnion, route, mem_symmDiff, rootPath, mem_filter, hu,
    true_and, Crosses, preimageSide, mem_univ]
  constructor
  · rintro ⟨a, ha, b, hb, ⟨hi, ho⟩ | ⟨hi, ho⟩⟩
    · exact ⟨⟨a, ha, hi⟩, b, hb, ho⟩
    · exact ⟨⟨b, hb, hi⟩, a, ha, ho⟩
  · rintro ⟨⟨a, ha, hi⟩, b, hb, ho⟩
    exact ⟨a, ha, b, hb, .inl ⟨hi, ho⟩⟩

variable (price : D → ℝ)

/-- Equation (23), summing each payload's byte price over its spanning subtree. -/
def treeCost (x : V → D) : ℝ :=
  ∑ i, (G.bytes i : ℝ) * ∑ u ∈ multicastSpan t x (G.net i), price u

private theorem span_price (x : V → D) (e : Finset V) :
    ∑ u ∈ multicastSpan t x e, price u =
      ∑ u ∈ edges t, price u * (indicator e (preimageSide t x u) : ℝ) := by
  have sub : multicastSpan t x e ⊆ edges t := by
    apply (multicast_span_least t x e _).mpr
    intro a _ b _ u hu
    rcases mem_symmDiff.mp hu with h | h <;> exact (mem_filter.mp h.1).1
  rw [← sum_subset sub (f := fun u => price u * (indicator e (preimageSide t x u) : ℝ))]
  · refine sum_congr rfl fun u hu => ?_
    simp [indicator, (span_edge_iff t x e (sub hu)).mp hu]
  · intro u hu h
    simp [indicator, mt (span_edge_iff t x e hu).mpr h]

/-- Exchange the edge and net sums to obtain exactly the weighted cut objective. -/
theorem tree_multicast_cut_cost (x : V → D) :
    treeCost G t price x =
      ∑ u ∈ edges t, price u * (cut G (preimageSide t x u) : ℝ) := by
  simp only [treeCost, span_price, cut, Nat.cast_sum, Nat.cast_mul, mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => mul_left_comm _ _ _

/-- Equation (24). The same pinned assignment attains every component of the
lower bound, hence works for every nonnegative system of link prices. -/
theorem tree_assignment_optimal (hp : ∀ u, 0 ≤ price u) :
    (∀ d, placement G t p (p d) = d) ∧
    (∀ u ∈ edges t, cut G (preimageSide t (placement G t p) u) = demand G t p u) ∧
    treeCost G t price (placement G t p) =
      ∑ u ∈ edges t, price u * (demand G t p u : ℝ) ∧
    ∀ x : V → D, (∀ d, x (p d) = d) →
      ∑ u ∈ edges t, price u * (demand G t p u : ℝ) ≤ treeCost G t price x := by
  have h := fun u (hu : u ∈ edges t) => edge_optimal G t p u (mem_erase.mp hu).1
  refine ⟨placement_pinned G t p, h, ?_, ?_⟩
  · rw [tree_multicast_cut_cost]
    exact sum_congr rfl fun u hu => by rw [h u hu]
  · intro x hx
    rw [tree_multicast_cut_cost]
    exact sum_le_sum fun u _ => mul_le_mul_of_nonneg_left
      (Nat.cast_le.mpr (edge_lower_bound G t p x hx u)) (hp u)

/-! ## Independent payloads -/

/-- A tuple of independent crossing labels. Unsplit nets have a singleton factor. -/
abbrev SharedLabels (X : Finset V) :=
  (i : ι) → Fin (2 ^ (8 * (G.bytes i * indicator (G.net i) X)))

/-- On consistent local copies the ATG flattening tests equality of all shared
labels. The two local-only label spaces duplicate rows and columns freely. -/
def copyMatrix (A L R : Type) [DecidableEq A] : Matrix (A × L) (A × R) ℚ :=
  (1 : Matrix A A ℚ).submatrix Prod.fst Prod.fst

/-- Retain one copy of each row and column to recover the identity minor. -/
theorem copy_matrix_rank (A L R : Type) [Fintype A] [DecidableEq A] [Fintype R]
    (l : L) (r : R) : (copyMatrix A L R).rank = Fintype.card A := by
  rw [← Matrix.rank_one (R := ℚ)]
  apply le_antisymm (Matrix.rank_submatrix_le _ _ _)
  have h := (copyMatrix A L R).rank_submatrix_le (fun a => (a, l)) (fun a => (a, r))
  exact h

omit [Fintype D] in
/-- Base-two log cut rank is eight bits per crossing byte on each edge. -/
theorem tree_edge_cut_rank [DecidableEq ι] (x : V → D) (u : D)
    (L R : Type) [Fintype R] (l : L) (r : R) :
    Nat.log 2 (copyMatrix (SharedLabels G (preimageSide t x u)) L R).rank =
      8 * cut G (preimageSide t x u) := by
  rw [copy_matrix_rank _ _ _ l r]
  simp only [SharedLabels, Fintype.card_pi, Fintype.card_fin, prod_pow_eq_pow_sum,
    Nat.log_pow (by decide : 1 < 2), cut, mul_sum]

/-! ## Exact native replay -/

/-- Ordered token identity (including any causal tail), tile and split slot. -/
abbrev Slot := ℕ × ℕ × ℕ

/-- State after a finite prefix of the fixed program. The step number selects
the native operation, including lane order, casts and final reductions. -/
def rowState {S B : Type} (F : ℕ → S → Slot → B → S) (initial : S)
    (order : ℕ → Slot) (payload : ℕ → B) : ℕ → S
  | 0 => initial
  | r + 1 => F r (rowState F initial order payload r) (order r) (payload r)

/-- ULP distance between ordered floating-point codes. -/
def ulpDistance (a b : ℕ) := (a - b) + (b - a)

/-- Every prefix agrees under identical delivery. For any output lane's ordered
bit encoding the distance between final codes is therefore zero ULP. -/
theorem native_row_replay {S B : Type} (F : ℕ → S → Slot → B → S) (initial : S)
    (ref sched : ℕ → Slot) (input copy : ℕ → B) (n : ℕ) (code : S → ℕ)
    (order : ∀ r < n, sched r = ref r) (bits : ∀ r < n, copy r = input r) :
    (∀ r ≤ n, rowState F initial sched copy r = rowState F initial ref input r) ∧
    ulpDistance (code (rowState F initial sched copy n))
      (code (rowState F initial ref input n)) = 0 := by
  have same (r : ℕ) (hr : r ≤ n) :
      rowState F initial sched copy r = rowState F initial ref input r := by
    induction r with
    | zero => rfl
    | succ r ih =>
      rw [rowState, rowState, ih (by omega), order r hr, bits r hr]
  exact ⟨same, by simp only [same n le_rfl, ulpDistance, Nat.sub_self, add_zero]⟩

/-! ## Arithmetic and logical bytes -/

/-- Bytes in one token's key and value. -/
def kvBytes (a c bK bV : ℕ) := a * bK + c * bV

/-- The query and returned output of all g siblings. -/
def rowBytes (g a c bQ bO : ℕ) := g * (a * bQ + c * bO)

/-- Equation (25) per head. Subsequent tiles always rescale the old state. -/
def arithmetic (a c z t : ℕ) := 2 * (a + c) * z + 2 * z - 1 + (c + 2) * (t - 1)

/-- Scaled dots, score shifts, denominator adds, PV, final divides, then
one scale subtraction and c+1 multiplications for every later tile. -/
theorem arithmetic_count (a c z t : ℕ) (ha : 0 < a) (hz : 0 < z) :
    z * (a + (a - 1) + 1) + z + (z - 1) + c * (z + (z - 1)) + c +
      (t - 1) * (1 + (c + 1)) = arithmetic a c z t := by
  unfold arithmetic
  rw [add_assoc a, Nat.sub_add_cancel ha]
  have h : c * (z - 1) + c = c * z := by
    simpa only [mul_add, mul_one] using congrArg (c * ·) (Nat.sub_add_cancel (show 1 ≤ z from hz))
  rw [Nat.mul_add c z]
  have h₁ : 2 * (a + c) * z = z * (a + a) + c * z + c * z := by ring
  rw [h₁, mul_comm (t - 1), show 1 + (c + 1) = c + 2 by omega]
  omega

/-- Equations (25)–(26) for nonempty tiled rows. Return leading QK+PV,
arithmetic, exponentials, maximum comparisons and logical row-kernel bytes.
Each sibling group fetches each selected KV once, with no cross-row reuse. -/
def accounting {m : ℕ} (g a c bQ bO bK bV bID : ℕ) (z tiles ids : Fin m → ℕ) :=
  (g * ∑ i, 2 * (a + c) * z i,
   g * ∑ i, arithmetic a c (z i) (tiles i),
   g * ∑ i, (z i + tiles i - 1),
   g * ∑ i, (z i - 1),
   ∑ i, (rowBytes g a c bQ bO + z i * kvBytes a c bK bV + bID * ids i))

/-- Equation (27) charges one sender read and one receiver write per transmitted byte. -/
theorem optimal_mailbox_hbm (kernels planner : ℕ) :
    kernels + (∑ u ∈ edges t, cut G (preimageSide t (placement G t p) u)) +
      (∑ u ∈ edges t, cut G (preimageSide t (placement G t p) u)) + planner =
      kernels + 2 * (∑ u ∈ edges t, demand G t p u) + planner := by
  have h : (∑ u ∈ edges t, cut G (preimageSide t (placement G t p) u)) =
      ∑ u ∈ edges t, demand G t p u :=
    sum_congr rfl fun u hu => edge_optimal G t p u (mem_erase.mp hu).1
  rw [h, two_mul, ← add_assoc]

/-- Optional broadcast of four-byte pool IDs from the root to every site. -/
theorem id_broadcast_bytes {m : ℕ} (ids : Fin m → ℕ) :
    (∑ _u ∈ edges t, 4 * ∑ i, ids i) = 4 * (Fintype.card D - 1) * ∑ i, ids i := by
  simp only [sum_const, edges, card_erase_of_mem (mem_univ _), card_univ, smul_eq_mul]
  ring

/-- A four-token QFN pool with 256 FP16 coordinates in each of K and V. -/
def poolBytes := 4 * kvBytes 256 256 2 2

/-- Four complete K/V records occupy exactly 4 KiB. -/
theorem qfn_pool_bytes : poolBytes = 4096 := rfl

/-- FP32 round trips at twelve and six siblings, then FP16 Q with FP32 O. -/
theorem qfn_row_move_threshold :
    rowBytes 12 256 256 4 4 = 24576 ∧ rowBytes 12 256 256 4 4 = 6 * poolBytes ∧
    rowBytes 6 256 256 4 4 = 3 * poolBytes ∧ rowBytes 12 256 256 2 4 = 18432 ∧
    2 * rowBytes 12 256 256 2 4 = 9 * poolBytes := by decide

/-- Strict byte savings, assuming relocation adds no remote KV at the destination. -/
theorem qfn_relocation_saves (saved : ℕ) :
    (rowBytes 12 256 256 4 4 < saved * poolBytes ↔ 6 < saved) ∧
    (rowBytes 6 256 256 4 4 < saved * poolBytes ↔ 3 < saved) ∧
    (rowBytes 12 256 256 2 4 < saved * poolBytes ↔ 9 < 2 * saved) := by
  norm_num [rowBytes, qfn_pool_bytes]
  omega

/-- The 32 aligned rows use 32 tiles of 64 tokens and 512 four-byte IDs each. -/
theorem qfn_accounting :
    accounting (m := 32) 12 256 256 4 4 2 2 4 (fun _ => 2048) (fun _ => 32) (fun _ => 512) =
      (805306368, 809950080, 798336, 786048, 67960832) ∧
    67960832 + 2 * (512 * poolBytes) = 72155136 ∧
    67960832 + 2 * (97 * poolBytes) = 68755456 := by
  simp only [accounting, sum_const, card_fin, smul_eq_mul]
  decide

/-! ## The two-device witness -/

/-- False denotes A and true denotes B. The two groups each have sixteen rows. -/
def mixed (i : Fin 32) : Bool := decide (16 ≤ i.val)

/-- Consumers of the 511 exclusive pools on a given device. -/
def groupRows (b : Bool) := univ.filter fun i => mixed i = b

/-- One terminal per GPU and one movable vertex per row. -/
abbrev QVertex := Bool ⊕ Fin 32

/-- Two sets of 511 pools, one shared pool and 32 query/output pairs. -/
abbrev QPayload := (Bool × Fin 511) ⊕ Unit ⊕ Fin 32

/-- The source terminal and all requesting rows. -/
def fan (b : Bool) (rows : Finset (Fin 32)) : Finset QVertex :=
  insert (.inl b) (rows.image Sum.inr)

/-- The common B pool has every row as a consumer. Q and O have the same
two endpoints and combine into one undirected net per row. -/
def qfnGraph : Hypergraph QVertex QPayload where
  net
    | .inl (b, _) => fan b (groupRows b)
    | .inr (.inl _) => fan true univ
    | .inr (.inr i) => fan false {i}
  bytes
    | .inl _ | .inr (.inl _) => poolBytes
    | .inr (.inr _) => rowBytes 12 256 256 4 4

/-- B's side of the physical link, including precisely its own terminal. -/
def atB (x : Fin 32 → Bool) : Finset QVertex :=
  univ.filter (fun v => Sum.elim id x v = true)

/-- A single remote consumer suffices, and further consumers are free. -/
def remote (x : Fin 32 → Bool) (b : Bool) (rows : Finset (Fin 32)) : ℕ :=
  if ∃ i ∈ rows, x i ≠ b then 1 else 0

/-- Exact cost in pool equivalents, with each distinct pool counted at most once. -/
def qfnPools (x : Fin 32 → Bool) :=
  511 * remote x false (groupRows false) + 511 * remote x true (groupRows true) +
    remote x true univ + 6 * (univ.filter fun i => x i = true).card

private theorem fan_indicator (x : Fin 32 → Bool) (b : Bool) (rows : Finset (Fin 32)) :
    indicator (fan b rows) (atB x) = remote x b rows := by
  have hit : Crosses (fan b rows) (atB x) ↔ ∃ i ∈ rows, x i ≠ b := by
    cases b <;> simp [Crosses, fan, atB]
  simp only [indicator, remote, hit]

/-- Evaluate the actual weighted cut, including both 511-fold multiplicities. -/
theorem qfn_cut_bytes (x : Fin 32 → Bool) :
    cut qfnGraph (atB x) = qfnPools x * poolBytes := by
  have pair (i : Fin 32) : remote x false {i} = if x i = true then 1 else 0 := by
    simp [remote]
  rw [cut, Fintype.sum_sum_type, Fintype.sum_prod_type, Fintype.sum_bool,
    Fintype.sum_sum_type]
  simp only [qfnGraph, fan_indicator, pair, sum_const, card_univ, Fintype.card_fin,
    Fintype.card_unit, smul_eq_mul, ← mul_sum, ← card_filter, qfnPools,
    show rowBytes 12 256 256 4 4 = 6 * poolBytes from rfl]
  ring

private theorem mixed_cost : qfnPools mixed = 97 := by decide

/-- Any other assignment sends at least one entire exclusive set across the link. -/
theorem qfn_alternative_lower_bound (x : Fin 32 → Bool) (h : x ≠ mixed) :
    511 ≤ qfnPools x := by
  obtain ⟨i, hi⟩ := Function.ne_iff.mp h
  have hr : remote x (mixed i) (groupRows (mixed i)) = 1 := by
    exact ite_eq_left ⟨i, mem_filter.mpr ⟨mem_univ _, rfl⟩, hi⟩
  unfold qfnPools
  cases e : mixed i <;> rw [e] at hr <;> omega

/-- The unique mixed optimum beats the better uniform policy by more than
5.278× in interconnect bytes. The quantifier covers all 2^32 assignments. -/
theorem qfn_mixed_placement_witness :
    qfnPools (fun _ => false) = 512 ∧ qfnPools (fun _ => true) = 703 ∧
    qfnPools mixed = 97 ∧ (∀ x, 97 ≤ qfnPools x) ∧
    cut qfnGraph (atB fun _ => false) = 2097152 ∧
    cut qfnGraph (atB fun _ => true) = 2879488 ∧
    cut qfnGraph (atB mixed) = 397312 ∧
    5278 / 1000 < (512 : ℚ) / 97 := by
  have ha : qfnPools (fun _ => false) = 512 := by decide
  have hb : qfnPools (fun _ => true) = 703 := by decide
  refine ⟨ha, hb, mixed_cost, ?_, ?_, ?_, ?_, by norm_num⟩
  · intro x
    by_cases h : x = mixed
    · rw [h, mixed_cost]
    · exact le_trans (by decide) (qfn_alternative_lower_bound x h)
  · rw [qfn_cut_bytes, ha, qfn_pool_bytes]
  · rw [qfn_cut_bytes, hb, qfn_pool_bytes]
  · rw [qfn_cut_bytes, mixed_cost, qfn_pool_bytes]

end

end MLResearch.GQATreePlacementAndNativeReplay
