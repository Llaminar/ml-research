/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Data.Finset.Sort
import Mathlib.Data.List.TakeDrop
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic

/-!
# Finite prefix trees for multi-token verification

Budgets count nonempty words. A law gives probabilities to complete continuations,
so all node scores, including those of overlapping cylinders, come from one law.
-/

namespace MLResearch.MTPPrefixTree

open Finset
open scoped BigOperators

variable {α : Type*}

/-- A word records the tokens following the shared condition. -/
abbrev Word (α : Type*) := List α

/-- A probability law on finitely many words of a common horizon. -/
structure Law (α : Type*) where
  /-- Number of tokens in every outcome. -/
  horizon : ℕ
  /-- Finite outcome space, which may include null histories. -/
  paths : Finset (Word α)
  /-- Probability assigned to an outcome. -/
  weight : Word α → ℝ
  /-- All outcomes reach the specified horizon. -/
  length_eq : ∀ x ∈ paths, x.length = horizon
  /-- Outcome probabilities are nonnegative. -/
  nonneg : ∀ x ∈ paths, 0 ≤ weight x
  /-- Total probability is one. -/
  total : ∑ x ∈ paths, weight x = 1

/-- Normalization forces the finite outcome space to be nonempty. -/
theorem Law.paths_nonempty (P : Law α) : P.paths.Nonempty := by
  by_contra! h
  have ht := P.total
  simp [h] at ht

/-- An offer or selection contains the nonempty ancestors of each of its nodes. -/
structure Ideal (U T : Finset (Word α)) : Prop where
  /-- Every selected node was offered. -/
  subset : T ⊆ U
  /-- The shared condition is free. -/
  root : [] ∉ T
  /-- Every nonempty prefix is retained. -/
  closed : ∀ {v}, v ∈ T → ∀ {u}, u ≠ [] → u <+: v → u ∈ T

/-- Nodes at one depth. -/
def level (T : Finset (Word α)) (d : ℕ) := T.filter fun u => u.length = d

variable [DecidableEq α]

/-- Probability of an extension of the given word. -/
noncomputable def cylinderMass (P : Law α) (u : Word α) : ℝ :=
  ∑ x ∈ P.paths with u <+: x, P.weight x

/-- Number of retained prefixes visited by an outcome. -/
def matched (T : Finset (Word α)) (x : Word α) : ℕ := (T.filter (· <+: x)).card

/-- Expected number of speculative edges credited by a selection. -/
noncomputable def gain (P : Law α) (T : Finset (Word α)) := ∑ u ∈ T, cylinderMass P u

/-- Counting visited nodes is summation of their prefix indicators. -/
theorem prefix_indicator_sum (T : Finset (Word α)) (x : Word α) :
    matched T x = ∑ u ∈ T, if u <+: x then 1 else 0 := by
  simp [matched]

/-- Along a closed tree the visited positive lengths fill the interval up to the deepest hit. -/
theorem matched_eq_deepest {U T : Finset (Word α)} (hT : Ideal U T) (x : Word α) :
    matched T x = (T.filter (· <+: x)).sup List.length := by
  let s := T.filter (· <+: x)
  change s.card = s.sup List.length
  by_cases hs : s.Nonempty
  · obtain ⟨v, hv, he⟩ := s.sup_mem_of_nonempty (f := List.length) hs
    have hv' := mem_filter.mp hv
    rw [← he]
    suffices s.card = (Ioc 0 v.length).card by simpa using this
    apply card_bij fun u _ => u.length
    · intro u hu
      have hu' := mem_filter.mp hu
      exact mem_Ioc.mpr ⟨List.length_pos_iff.mpr (fun h => hT.root (h ▸ hu'.1)),
        he ▸ le_sup (f := List.length) hu⟩
    · intro a ha b hb hab
      calc
        a = x.take a.length := List.prefix_iff_eq_take.mp (mem_filter.mp ha).2
        _ = x.take b.length := by rw [hab]
        _ = b := (List.prefix_iff_eq_take.mp (mem_filter.mp hb).2).symm
    · intro d hd
      obtain ⟨hd0, hdv⟩ := mem_Ioc.mp hd
      have hl : (v.take d).length = d := by simp [List.length_take, hdv]
      have hn : v.take d ≠ [] := by
        intro h
        simp [h] at hl
        omega
      exact ⟨v.take d, mem_filter.mpr ⟨hT.closed hv'.1 hn (List.take_prefix ..),
        (List.take_prefix ..).trans hv'.2⟩, hl⟩
  · simp [not_nonempty_iff_eq_empty.mp hs]

/-- Exchanging the path and node sums identifies expected matched length with gain. -/
theorem expected_length_eq_gain (P : Law α) (T : Finset (Word α)) :
    ∑ x ∈ P.paths, P.weight x * (matched T x : ℝ) = gain P T := by
  simp only [prefix_indicator_sum, Nat.cast_sum, Nat.cast_ite, Nat.cast_one, Nat.cast_zero,
    mul_sum, mul_ite, mul_one, mul_zero, gain, cylinderMass, sum_filter]
  rw [sum_comm]

/-- The positive levels partition the gain of a root-free selection of height at most H. -/
theorem gain_partition_levels (P : Law α) {T : Finset (Word α)} {H : ℕ}
    (h : ∀ u ∈ T, u.length ∈ Icc 1 H) :
    gain P T = ∑ d ∈ Icc 1 H, gain P (level T d) :=
  (sum_fiberwise_of_maps_to h (cylinderMass P)).symm

/-- Gain is a modular function of the selected nodes. -/
theorem gain_modular (P : Law α) (S T : Finset (Word α)) :
    gain P S + gain P T = gain P (S ∪ T) + gain P (S ∩ T) :=
  sum_union_inter.symm

/-- Cylinder events shrink along every ancestor-to-descendant path. -/
theorem child_mass_le_parent (P : Law α) {u v : Word α} (h : u <+: v) :
    cylinderMass P v ≤ cylinderMass P u := by
  apply sum_le_sum_of_subset_of_nonneg
  · intro x hx
    exact mem_filter.mpr ⟨(mem_filter.mp hx).1, h.trans (mem_filter.mp hx).2⟩
  · exact fun x hx _ => P.nonneg x (mem_filter.mp hx).1

/-- A cutoff separating the exchanged nodes certifies optimality for equal-sized sets. -/
theorem mass_cut_optimal {ι : Type*} [DecidableEq ι] (m : ι → ℝ) {S T : Finset ι}
    (hc : S.card = T.card) (c : ℝ) (hs : ∀ x ∈ S \ T, m x ≤ c)
    (ht : ∀ x ∈ T \ S, c ≤ m x) : ∑ x ∈ S, m x ≤ ∑ x ∈ T, m x := by
  have ha := sum_le_sum hs
  have hb := sum_le_sum ht
  simp only [sum_const, nsmul_eq_mul, card_sdiff_comm hc] at ha hb
  have he := sum_sdiff_sub_sum_sdiff (s₁ := T) (s₂ := S) (f := m)
  linarith

private theorem separated_optimal {ι : Type*} [DecidableEq ι] (m : ι → ℝ) {S T : Finset ι}
    (hc : S.card = T.card) (h : ∀ x ∈ S \ T, ∀ y ∈ T, m x ≤ m y) :
    ∑ x ∈ S, m x ≤ ∑ x ∈ T, m x := by
  by_cases ht : T.Nonempty
  · obtain ⟨y, hy, hm⟩ := T.exists_min_image m ht
    exact mass_cut_optimal m hc (m y) (fun x hx => h x hx y hy)
      (fun z hz => hm z (mem_sdiff.mp hz).1)
  · simp_all [not_nonempty_iff_eq_empty.mp ht]


private noncomputable def key (P : Law α) (offer : List (Word α)) (u : Word α) :
    Lex (ℝ × Lex (ℕ × ℕ)) := toLex (-cylinderMass P u, toLex (u.length, offer.idxOf u))

/-- Sort an enumeration by decreasing mass, increasing depth, then original index. -/
noncomputable def ranked (P : Law α) (offer : List (Word α)) :=
  offer.mergeSort fun u v => decide (key P offer u ≤ key P offer v)

/-- Retain the first B words of the ranking. -/
noncomputable def topB (P : Law α) (offer : List (Word α)) (B : ℕ) :=
  ((ranked P offer).take B).toFinset

private theorem rank_perm (P : Law α) (L : List (Word α)) : (ranked P L).Perm L :=
  List.mergeSort_perm ..

private theorem before_cut (P : Law α) {L : List (Word α)} {B : ℕ} {u v : Word α}
    (hu : u ∈ topB P L B) (hv : v ∈ L) (hv' : v ∉ topB P L B) :
    key P L u ≤ key P L v := by
  have hpair : (ranked P L).Pairwise (fun a b => key P L a ≤ key P L b) := by
    simpa only [ranked, decide_eq_true_eq] using
      (List.pairwise_mergeSort (le := fun a b => decide (key P L a ≤ key P L b))
        (by simpa using fun a b c => @le_trans _ _ (key P L a) (key P L b) (key P L c))
        (by simpa using fun a b => le_total (key P L a) (key P L b)) L)
  have hmem := (rank_perm P L).mem_iff.mpr hv
  rw [← List.take_append_drop B (ranked P L), List.pairwise_append] at hpair
  rw [← List.take_append_drop B (ranked P L), List.mem_append] at hmem
  exact hpair.2.2 _ (List.mem_toFinset.mp hu) _
    (hmem.resolve_left fun h => hv' (List.mem_toFinset.mpr h))

/-- The top of the ranking contains all nonempty ancestors, even across a mass tie. -/
theorem ranked_take_closed (P : Law α) {L : List (Word α)} (hU : Ideal L.toFinset L.toFinset)
    (B : ℕ) : Ideal L.toFinset (topB P L B) := by
  have hs : topB P L B ⊆ L.toFinset := fun _ hu => List.mem_toFinset.mpr
    ((rank_perm P L).mem_iff.mp (List.mem_of_mem_take (List.mem_toFinset.mp hu)))
  refine ⟨hs, fun hr => hU.root (hs hr), ?_⟩
  intro v hv u hn hp
  by_contra h
  have hm := before_cut P hv (List.mem_toFinset.mp (hU.closed (hs hv) hn hp)) h
  have hle := child_mass_le_parent P hp
  rcases Prod.Lex.toLex_le_toLex.mp hm with hh | ⟨_, hh⟩
  · change -cylinderMass P v < -cylinderMass P u at hh
    linarith
  · rcases Prod.Lex.toLex_le_toLex.mp hh with hl | ⟨hl, _⟩
    · exact h (hp.eq_of_length_le hl.le ▸ hv)
    · exact h (hp.eq_of_length hl.symm ▸ hv)

/-- Rewards attainable by feasible selections of the given size. -/
def scores (P : Law α) (U : Finset (Word α)) (B : ℕ) : Set ℝ :=
  {r | ∃ T, Ideal U T ∧ T.card = B ∧ gain P T = r}

/-- The ranked prefix attains the greatest feasible reward at its budget. -/
theorem topB_isGreatest (P : Law α) {L : List (Word α)} (hn : L.Nodup)
    (hU : Ideal L.toFinset L.toFinset) {B : ℕ} (hB : B ≤ L.length) :
    IsGreatest (scores P L.toFinset B) (gain P (topB P L B)) := by
  have hc : (topB P L B).card = B := by
    rw [topB, List.toFinset_card_of_nodup
      (List.Nodup.sublist (List.take_sublist ..) ((rank_perm P L).nodup_iff.mpr hn)),
      List.length_take, (rank_perm P L).length_eq, min_eq_left hB]
  refine ⟨⟨_, ranked_take_closed P hU B, hc, rfl⟩, ?_⟩
  rintro _ ⟨S, hS, hs, rfl⟩
  apply separated_optimal _ (hs.trans hc.symm)
  intro x hx y hy
  obtain ⟨hxS, hxT⟩ := mem_sdiff.mp hx
  have h := Prod.Lex.toLex_le_toLex.mp
    (before_cut P hy (List.mem_toFinset.mp (hS.subset hxS)) hxT)
  change -cylinderMass P y < -cylinderMass P x ∨ -cylinderMass P y = -cylinderMass P x ∧ _ at h
  rcases h with h | ⟨h, _⟩ <;> linarith

/-- In particular, the optimal tree weakly dominates every feasible path of B nodes. -/
theorem weak_chain_dominance (P : Law α) {L : List (Word α)} (hn : L.Nodup)
    (hU : Ideal L.toFinset L.toFinset) {B : ℕ} (hB : B ≤ L.length)
    {x : Word α} {C : Finset (Word α)} (hC : Ideal L.toFinset C)
    (hc : (C.filter (· <+: x)).card = B) :
    gain P (C.filter (· <+: x)) ≤ gain P (topB P L B) := by
  apply (topB_isGreatest P hn hU hB).2
  refine ⟨_, ⟨fun _ h => hC.subset (mem_filter.mp h).1,
    fun h => hC.root (mem_filter.mp h).1, ?_⟩, hc, rfl⟩
  intro v hv u hu hp
  exact mem_filter.mpr ⟨hC.closed (mem_filter.mp hv).1 hu hp, hp.trans (mem_filter.mp hv).2⟩

/-- A retained node with no proper retained extension. -/
structure Leaf (T : Finset (Word α)) (u : Word α) : Prop where
  /-- The leaf is retained. -/
  mem : u ∈ T
  /-- Every retained extension is the node itself. -/
  maximal : ∀ {v}, v ∈ T → u <+: v → u = v

/-- An offered missing node whose nonempty proper ancestors are all retained. -/
structure Frontier (U T : Finset (Word α)) (u : Word α) : Prop where
  /-- The frontier node is offered. -/
  mem : u ∈ U
  /-- The frontier node is missing. -/
  missing : u ∉ T
  /-- Every nonempty proper prefix is already available. -/
  ancestors : ∀ {v}, v ≠ [] → v <+: u → v ≠ u → v ∈ T

omit [DecidableEq α] in
/-- A longest retained extension gives a leaf below any retained node. -/
theorem leaf_below {T : Finset (Word α)} {u : Word α} (hu : u ∈ T) :
    ∃ l, Leaf T l ∧ u <+: l := by
  classical
  obtain ⟨v, hv, hm⟩ := (T.filter (u <+: ·)).exists_max_image List.length
    ⟨u, mem_filter.mpr ⟨hu, List.prefix_refl u⟩⟩
  obtain ⟨hvT, huv⟩ := mem_filter.mp hv
  exact ⟨v, ⟨hvT, fun hw hp => hp.eq_of_length_le
    (hm _ (mem_filter.mpr ⟨hw, huv.trans hp⟩))⟩, huv⟩

omit [DecidableEq α] in
/-- The shortest missing offered prefix of an outside node belongs to the frontier. -/
theorem frontier_above {U T : Finset (Word α)} (hU : Ideal U U) {u : Word α}
    (hu : u ∈ U) (ht : u ∉ T) : ∃ v, Frontier U T v ∧ v <+: u := by
  classical
  let s := U.filter fun x => x ∉ T ∧ x <+: u
  obtain ⟨v, hv, hm⟩ := s.exists_min_image List.length
    ⟨u, mem_filter.mpr ⟨hu, ht, List.prefix_refl u⟩⟩
  obtain ⟨hvU, hvT, hvu⟩ := mem_filter.mp hv
  refine ⟨v, ⟨hvU, hvT, ?_⟩, hvu⟩
  intro x hx hp hn
  by_contra h
  exact hn (hp.eq_of_length_le (hm x (mem_filter.mpr ⟨hU.closed hvU hx hp, h, hp.trans hvu⟩)))

/-- A profitable boundary exchange preserves closure and size and has its exact mass increment. -/
theorem boundary_exchange (P : Law α) {U T : Finset (Word α)} (hU : Ideal U U)
    (hT : Ideal U T) {l v : Word α} (hl : Leaf T l) (hv : Frontier U T v)
    (hm : cylinderMass P l < cylinderMass P v) :
    let S := insert v (T.erase l)
    Ideal U S ∧ S.card = T.card ∧ gain P S = gain P T + cylinderMass P v - cylinderMass P l := by
  have hn : v ∉ T.erase l := fun h => hv.missing (mem_of_mem_erase h)
  have hp : ¬ l <+: v := fun h => hm.not_ge (child_mass_le_parent P h)
  refine ⟨⟨insert_subset hv.mem (fun _ hx => hT.subset (mem_of_mem_erase hx)),
    fun h => hU.root (insert_subset hv.mem (fun _ hx => hT.subset (mem_of_mem_erase hx)) h), ?_⟩,
    (card_insert_of_notMem hn).trans (card_erase_add_one hl.mem), ?_⟩
  · intro w hw a ha haw
    rcases mem_insert.mp hw with rfl | hw
    · by_cases hav : a = w
      · exact mem_insert.mpr (Or.inl hav)
      · exact mem_insert_of_mem (mem_erase.mpr ⟨fun e => hp (e ▸ haw), hv.ancestors ha haw hav⟩)
    · obtain ⟨hwl, hwT⟩ := mem_erase.mp hw
      exact mem_insert_of_mem (mem_erase.mpr ⟨fun e => hwl (hl.maximal hwT (e ▸ haw)).symm,
        hT.closed hwT ha haw⟩)
  · dsimp [gain]
    rw [sum_insert hn]
    linarith [T.sum_erase_add (cylinderMass P) hl.mem]

/-- Suboptimality is equivalent to a strictly profitable leaf/frontier exchange. -/
theorem swap_iff_suboptimal (P : Law α) {U T : Finset (Word α)}
    (hU : Ideal U U) (hT : Ideal U T) :
    (∃ S, Ideal U S ∧ S.card = T.card ∧ gain P T < gain P S) ↔
      ∃ l v, Leaf T l ∧ Frontier U T v ∧ cylinderMass P l < cylinderMass P v := by
  constructor
  · rintro ⟨S, hS, hc, hg⟩
    by_contra! h
    apply hg.not_ge
    apply separated_optimal _ hc
    intro x hx y hy
    obtain ⟨l, hl, hyl⟩ := leaf_below hy
    obtain ⟨v, hv, hvx⟩ := frontier_above hU (hS.subset (mem_sdiff.mp hx).1) (mem_sdiff.mp hx).2
    exact (child_mass_le_parent P hvx).trans ((h l v hl hv).trans (child_mass_le_parent P hyl))
  · rintro ⟨l, v, hl, hv, hm⟩
    obtain ⟨hs, hc, hg⟩ := boundary_exchange P hU hT hl hv hm
    exact ⟨_, hs, hc, by linarith⟩

/-- For nonempty boundaries the lightest leaf and heaviest frontier node exist.
Their comparison certifies optimality, with equality included. -/
theorem boundary_extrema (P : Law α) {U T : Finset (Word α)} (hU : Ideal U U)
    (hT : Ideal U T) (hn : T.Nonempty) (ho : (U \ T).Nonempty) :
    ∃ l v, Leaf T l ∧ Frontier U T v ∧
      (∀ x ∈ T, cylinderMass P l ≤ cylinderMass P x) ∧
      (∀ x ∈ U \ T, cylinderMass P x ≤ cylinderMass P v) ∧
      (IsGreatest (scores P U T.card) (gain P T) ↔ cylinderMass P v ≤ cylinderMass P l) := by
  classical
  obtain ⟨x, hx⟩ := hn
  obtain ⟨y, hy⟩ := ho
  obtain ⟨a, ha, _⟩ := leaf_below hx
  obtain ⟨b, hb, _⟩ := frontier_above hU (mem_sdiff.mp hy).1 (mem_sdiff.mp hy).2
  obtain ⟨l, hl, hmin⟩ := (T.filter (Leaf T)).exists_min_image (cylinderMass P)
    ⟨a, mem_filter.mpr ⟨ha.mem, ha⟩⟩
  obtain ⟨v, hv, hmax⟩ := (U.filter (Frontier U T)).exists_max_image (cylinderMass P)
    ⟨b, mem_filter.mpr ⟨hb.mem, hb⟩⟩
  have hleaf := (mem_filter.mp hl).2
  have hfront := (mem_filter.mp hv).2
  have inside (w : Word α) (hw : w ∈ T) : cylinderMass P l ≤ cylinderMass P w := by
    obtain ⟨z, hz, hp⟩ := leaf_below hw
    exact (hmin z (mem_filter.mpr ⟨hz.mem, hz⟩)).trans (child_mass_le_parent P hp)
  have outside (w : Word α) (hw : w ∈ U \ T) : cylinderMass P w ≤ cylinderMass P v := by
    obtain ⟨z, hz, hp⟩ := frontier_above hU (mem_sdiff.mp hw).1 (mem_sdiff.mp hw).2
    exact (child_mass_le_parent P hp).trans (hmax z (mem_filter.mpr ⟨hz.mem, hz⟩))
  refine ⟨l, v, hleaf, hfront, inside, outside, ?_⟩
  constructor
  · intro hg
    by_contra! h
    obtain ⟨S, hS, hc, hgain⟩ := (swap_iff_suboptimal P hU hT).2 ⟨_, _, hleaf, hfront, h⟩
    exact hgain.not_ge (hg.2 ⟨S, hS, hc, rfl⟩)
  · intro h
    refine ⟨⟨T, hT, rfl, rfl⟩, ?_⟩
    rintro _ ⟨S, hS, hc, rfl⟩
    apply separated_optimal _ hc
    intro u hu w hw
    obtain ⟨huS, huT⟩ := mem_sdiff.mp hu
    exact (outside u (mem_sdiff.mpr ⟨hS.subset huS, huT⟩)).trans (h.trans (inside w hw))

omit [DecidableEq α] in
/-- Empty frontier means that every offered node is already selected. -/
theorem exhausted_frontier {U T : Finset (Word α)} (hU : Ideal U U) (hT : Ideal U T)
    (h : ∀ v, ¬ Frontier U T v) : T = U := by
  apply Subset.antisymm hT.subset
  intro x hx
  by_contra hn
  obtain ⟨v, hv, _⟩ := frontier_above hU hx hn
  exact h v hv

/-- All selections at zero budget have zero gain. -/
theorem zero_budget (P : Law α) {T : Finset (Word α)} (hc : T.card = 0) : gain P T = 0 := by
  simp [card_eq_zero.mp hc, gain]

/-- The single-letter chain through depth B. -/
def chain (a : α) (B : ℕ) : Finset (Word α) :=
  (Icc 1 B).image fun j => List.replicate j a

private theorem mem_chain {a : α} {B : ℕ} {x : Word α} :
    x ∈ chain a B ↔ x.length ∈ Icc 1 B ∧ x = List.replicate x.length a := by
  constructor
  · rintro hx
    obtain ⟨j, hj, rfl⟩ := mem_image.mp hx
    simpa using And.intro hj (rfl : List.replicate j a = List.replicate j a)
  · rintro ⟨hj, h⟩
    exact mem_image.mpr ⟨_, hj, h.symm⟩

/-- There is exactly one chain node per positive depth through the budget. -/
theorem chain_card (a : α) (B : ℕ) : (chain a B).card = B := by
  rw [chain, card_image_of_injOn]
  · simp
  · intro i _ j _ h
    simpa using congrArg List.length h

private theorem chain_ideal {a : α} {B : ℕ} {U : Finset (Word α)}
    (hs : chain a B ⊆ U) : Ideal U (chain a B) := by
  refine ⟨hs, by simp [mem_chain], ?_⟩
  intro v hv u hn hp
  obtain ⟨hl, he⟩ := mem_chain.mp hv
  have hle := hp.length_le
  rw [he, List.prefix_replicate_iff] at hp
  exact mem_chain.mpr ⟨mem_Icc.mpr ⟨List.length_pos_iff.mpr hn,
    hle.trans (mem_Icc.mp hl).2⟩, hp.2⟩

/-- Product of the Bernoulli token probabilities along a prefix, with true the likely letter. -/
noncomputable def binaryMass (p : ℝ) : Word Bool → ℝ
  | [] => 1
  | b :: w => (if b then p else 1 - p) * binaryMass p w

private theorem binary_replicate (p : ℝ) (j : ℕ) :
    binaryMass p (List.replicate j true) = p ^ j := by
  induction j with
  | zero => simp [binaryMass]
  | succ j ih => simp [List.replicate_succ, binaryMass, ih, pow_succ, mul_comm]

private theorem binary_le_one {p : ℝ} (h₀ : 0 ≤ p) (h₁ : p ≤ 1) (w : Word Bool) :
    binaryMass p w ≤ 1 := by
  induction w with
  | nil => rfl
  | cons b w ih =>
    cases b <;> simp [binaryMass] <;>
      nlinarith [mul_nonneg h₀ (sub_nonneg.mpr ih),
        mul_nonneg (sub_nonneg.mpr h₁) (sub_nonneg.mpr ih)]

private theorem binary_divergence {p : ℝ} (h₀ : 0 ≤ p) (h₁ : p ≤ 1) (w : Word Bool)
    (hn : w ≠ List.replicate w.length true) : binaryMass p w ≤ 1 - p := by
  induction w with
  | nil => exact (hn rfl).elim
  | cons b w ih =>
    cases b with
    | false =>
      simpa [binaryMass] using mul_le_mul_of_nonneg_left (binary_le_one h₀ h₁ w) (sub_nonneg.mpr h₁)
    | true =>
      have hw := ih (fun e => hn (congrArg (true :: ·) e))
      simp only [binaryMass, ↓reduceIte]
      calc p * binaryMass p w ≤ p * (1 - p) := by gcongr
           _ ≤ 1 - p := mul_le_of_le_one_left (sub_nonneg.mpr h₁) h₁

/-- For an i.i.d. binary offer containing the likely chain and the other root child,
the chain is optimal precisely when its last mass covers the largest differing prefix. -/
theorem iid_chain_cut (P : Law Bool) {U : Finset (Word Bool)} (hU : Ideal U U)
    {B : ℕ} (hB : 1 ≤ B) (hs : chain true B ⊆ U) (hb : [false] ∈ U)
    {p : ℝ} (h₀ : 0 ≤ p) (h₁ : p ≤ 1)
    (hiid : ∀ x ∈ U, cylinderMass P x = binaryMass p x) :
    IsGreatest (scores P U B) (gain P (chain true B)) ↔ 1 - p ≤ p ^ B := by
  let C := chain true B
  have hC : Ideal U C := chain_ideal hs
  have hc : C.card = B := chain_card true B
  have hl : List.replicate B true ∈ C := mem_image.mpr ⟨B, mem_Icc.mpr ⟨hB, le_rfl⟩, rfl⟩
  constructor
  · intro hg
    by_contra! h
    have leaf : Leaf C (List.replicate B true) := by
      refine ⟨hl, fun {v} hv hp => hp.eq_of_length_le ?_⟩
      simpa using (mem_Icc.mp (mem_chain.mp hv).1).2
    have missing : [false] ∉ C := by simp [C, mem_chain]
    have front : Frontier U C [false] := by
      refine ⟨hb, missing, ?_⟩
      intro w hn hp he
      exact (he (hp.eq_of_length_le (List.length_pos_iff.mpr hn))).elim
    have hm : cylinderMass P (List.replicate B true) < cylinderMass P [false] := by
      simpa [hiid _ (hs hl), hiid _ hb, binary_replicate, binaryMass] using h
    obtain ⟨S, hS, hcard, hgain⟩ := (swap_iff_suboptimal P hU hC).2 ⟨_, _, leaf, front, hm⟩
    exact hgain.not_ge (hg.2 ⟨S, hS, hcard.trans hc, rfl⟩)
  · intro hcut
    refine ⟨⟨C, hC, hc, rfl⟩, ?_⟩
    rintro _ ⟨S, hS, hcard, rfl⟩
    apply mass_cut_optimal _ (hcard.trans hc.symm) (p ^ B)
    · intro x hx
      obtain ⟨hxS, hxC⟩ := mem_sdiff.mp hx
      rw [hiid _ (hS.subset hxS)]
      by_cases he : x = List.replicate x.length true
      · have hn := List.length_pos_iff.mpr (fun e => hU.root (e ▸ hS.subset hxS))
        have hd : B ≤ x.length := by
          by_contra! h
          exact hxC (mem_chain.mpr ⟨mem_Icc.mpr ⟨hn, h.le⟩, he⟩)
        calc binaryMass p x = p ^ x.length := (congrArg (binaryMass p) he).trans (binary_replicate ..)
             _ ≤ _ := pow_le_pow_of_le_one h₀ h₁ hd
      · exact (binary_divergence h₀ h₁ x he).trans hcut
    · intro y hy
      have hyC := (mem_sdiff.mp hy).1
      obtain ⟨hd, he⟩ := mem_chain.mp hyC
      rw [hiid _ (hs hyC)]
      calc p ^ B ≤ p ^ y.length := pow_le_pow_of_le_one h₀ h₁ (mem_Icc.mp hd).2
           _ = _ := ((congrArg (binaryMass p) he).trans (binary_replicate ..)).symm

/-- The four two-token binary outcomes. -/
def binaryPaths : Finset (Word Bool) := {[true,true], [true,false], [false,true], [false,false]}

/-- Concrete horizon-two Bernoulli law, including null outcomes at the endpoints. -/
noncomputable def binaryLaw (p : ℝ) (h₀ : 0 ≤ p) (h₁ : p ≤ 1) : Law Bool where
  horizon := 2
  paths := binaryPaths
  weight := binaryMass p
  length_eq := by simp [binaryPaths]
  nonneg := by
    intro x hx
    simp only [binaryPaths, mem_insert, mem_singleton] at hx
    rcases hx with rfl | rfl | rfl | rfl <;> simp [binaryMass] <;> positivity
  total := by simp [binaryPaths, binaryMass]; ring

/-- The likely branch and its likely grandchild. -/
def binaryChain : Finset (Word Bool) := {[true], [true,true]}

/-- Both children of the condition. -/
def binaryFork : Finset (Word Bool) := {[true], [false]}

/-- Exact speculative rewards of the two binary offers. -/
theorem binary_chain_fork {p : ℝ} (h₀ : 0 ≤ p) (h₁ : p ≤ 1) :
    gain (binaryLaw p h₀ h₁) binaryChain = p + p ^ 2 ∧
      gain (binaryLaw p h₀ h₁) binaryFork = 1 := by
  simp [gain, binaryChain, binaryFork, cylinderMass, sum_filter, binaryLaw, binaryPaths,
    List.cons_prefix_cons, binaryMass]
  constructor <;> ring

/-- Both strict comparisons and the tie at the golden-ratio crossover. -/
theorem golden_cut {p : ℝ} (hp : 0 ≤ p) :
    (p + p ^ 2 < 1 ↔ p < (Real.sqrt 5 - 1) / 2) ∧
    (p + p ^ 2 = 1 ↔ p = (Real.sqrt 5 - 1) / 2) ∧
    (1 < p + p ^ 2 ↔ (Real.sqrt 5 - 1) / 2 < p) := by
  have hs := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 5)
  have ha : 0 ≤ 2 * p + 1 := by linarith
  have hb := Real.sqrt_nonneg 5
  have hl := sq_lt_sq₀ ha hb
  have hr := sq_lt_sq₀ hb ha
  have he := sq_eq_sq₀ ha hb
  constructor
  · constructor
    · intro h
      nlinarith [hl.mp (by nlinarith)]
    · intro h
      nlinarith [hl.mpr (by linarith)]
  constructor
  · constructor
    · intro h
      nlinarith [he.mp (by nlinarith)]
    · intro h
      nlinarith [he.mpr (by linarith)]
  · constructor
    · intro h
      nlinarith [hr.mp (by nlinarith)]
    · intro h
      nlinarith [hr.mpr (by linarith)]

/-- At three fifths the fork wins and at five eighths the chain wins. -/
theorem binary_cut_examples :
    (3 / 5 : ℝ) + (3 / 5) ^ 2 < 1 ∧ 1 < (5 / 8 : ℝ) + (5 / 8) ^ 2 := by norm_num

/-- Including the condition gives the fair chain and fork rewards 7/4 and 2. -/
theorem fair_binary_rewards :
    let P := binaryLaw (1/2) (by norm_num) (by norm_num)
    1 + gain P binaryChain = 7/4 ∧ 1 + gain P binaryFork = 2 := by
  obtain ⟨hc, hf⟩ := binary_chain_fork (by norm_num : (0 : ℝ) ≤ 1/2) (by norm_num)
  dsimp only
  rw [hc, hf]
  norm_num

private theorem mem_fork {x : Word Bool} : x ∈ binaryFork ↔ x.length = 1 := by
  cases x with
  | nil => simp [binaryFork]
  | cons b w => cases b <;> simp [binaryFork]

/-- The full two-level binary offer. -/
def binaryOffer := binaryFork ∪ binaryPaths

private theorem mem_binaryOffer {w : Word Bool} : w ∈ binaryOffer ↔ w.length ∈ Icc 1 2 := by
  cases w with
  | nil => decide
  | cons a w =>
    cases w with
    | nil => cases a <;> decide
    | cons b w =>
      cases w with
      | nil => cases a <;> cases b <;> decide
      | cons c w => simp [binaryOffer, binaryFork, binaryPaths]

private theorem binary_offer_ideal : Ideal binaryOffer binaryOffer := by
  refine ⟨Subset.rfl, by decide, ?_⟩
  intro v hv u hu hp
  exact mem_binaryOffer.mpr (mem_Icc.mpr ⟨List.length_pos_iff.mpr hu,
    hp.length_le.trans (mem_Icc.mp (mem_binaryOffer.mp hv)).2⟩)

private theorem binary_offer_mass {p : ℝ} (h₀ : 0 ≤ p) (h₁ : p ≤ 1)
    (w : Word Bool) (hw : w ∈ binaryOffer) :
    cylinderMass (binaryLaw p h₀ h₁) w = binaryMass p w := by
  simp only [binaryOffer, binaryFork, binaryPaths, mem_union, mem_insert, mem_singleton] at hw
  rcases hw with (rfl | rfl) | (rfl | rfl | rfl | rfl) <;>
    simp [cylinderMass, sum_filter, binaryLaw, binaryPaths, List.cons_prefix_cons, binaryMass] <;> ring

/-- In the full binary trie the larger of the chain and fork rewards is the global
two-node optimum for a likely-letter probability of at least one half. -/
theorem binary_two_node_optimum {p : ℝ} (hp : 1/2 ≤ p) (h₁ : p ≤ 1) :
    IsGreatest (scores (binaryLaw p (by linarith) h₁) binaryOffer 2) (max 1 (p + p^2)) := by
  have h₀ : 0 ≤ p := by linarith
  let P := binaryLaw p h₀ h₁
  obtain ⟨hc, hf⟩ := binary_chain_fork h₀ h₁
  change IsGreatest (scores P binaryOffer 2) (max 1 (p+p^2))
  change gain P binaryChain = p+p^2 at hc
  change gain P binaryFork = 1 at hf
  by_cases h : 1 - p ≤ p^2
  · rw [max_eq_right (by linarith : 1 ≤ p+p^2), ← hc,
      show binaryChain = chain true 2 by decide]
    exact (iid_chain_cut P binary_offer_ideal (by decide) (by decide) (by decide) h₀ h₁
      (binary_offer_mass h₀ h₁)).2 h
  · rw [max_eq_left (by linarith : p+p^2 ≤ 1), ← hf]
    have hF : Ideal binaryOffer binaryFork := by
      refine ⟨subset_union_left, by decide, ?_⟩
      intro v hv u hu huv
      apply mem_fork.mpr
      have hlen := huv.length_le
      rw [mem_fork.mp hv] at hlen
      exact le_antisymm hlen (List.length_pos_iff.mpr hu)
    refine ⟨⟨binaryFork, hF, by decide, rfl⟩, ?_⟩
    rintro _ ⟨S, hS, hs, rfl⟩
    apply mass_cut_optimal _ (hs.trans (by decide : 2 = binaryFork.card)) (1-p)
    · intro x hx
      obtain ⟨hxS, hxF⟩ := mem_sdiff.mp hx
      have hw := hS.subset hxS
      rw [binary_offer_mass h₀ h₁ _ hw]
      have hxP := (mem_union.mp hw).resolve_left hxF
      simp only [binaryPaths, mem_insert, mem_singleton] at hxP
      rcases hxP with rfl | rfl | rfl | rfl <;> simp [binaryMass] <;>
        nlinarith [mul_nonneg (sub_nonneg.mpr h₁) (sub_nonneg.mpr h₁),
          mul_nonneg h₀ (sub_nonneg.mpr h₁)]
    · intro x hx
      have hxF := (mem_sdiff.mp hx).1
      rw [binary_offer_mass h₀ h₁ _ (hF.subset hxF)]
      simp only [binaryFork, mem_insert, mem_singleton] at hxF
      rcases hxF with rfl | rfl <;> simp [binaryMass]
      linarith

/-- Concrete binary laws on opposite sides of the exact algebraic threshold. -/
theorem binary_law_cut_examples :
    let P := binaryLaw (3/5) (by norm_num) (by norm_num)
    let Q := binaryLaw (5/8) (by norm_num) (by norm_num)
    gain P binaryChain < gain P binaryFork ∧ gain Q binaryFork < gain Q binaryChain ∧
      (3/5 : ℝ) < (Real.sqrt 5 - 1)/2 ∧ (Real.sqrt 5 - 1)/2 < 5/8 := by
  obtain ⟨hc, hf⟩ := binary_chain_fork (by norm_num : (0 : ℝ) ≤ 3/5) (by norm_num)
  obtain ⟨hc', hf'⟩ := binary_chain_fork (by norm_num : (0 : ℝ) ≤ 5/8) (by norm_num)
  dsimp only
  rw [hc, hf, hc', hf']
  obtain ⟨ha, hb⟩ := binary_cut_examples
  exact ⟨ha, hb, (golden_cut (by norm_num)).1.mp ha, (golden_cut (by norm_num)).2.2.mp hb⟩

/-- Prefix atoms of the entire path space, including prefixes omitted by the offer. -/
def atoms (P : Law α) (d : ℕ) : Finset (Word α) := P.paths.image (List.take d)

/-- Both laws' prefix atoms, extending each distribution by zero. -/
def commonAtoms (P Q : Law α) (d : ℕ) := atoms P d ∪ atoms Q d

private theorem atoms_length (P : Law α) {d : ℕ} (hd : d ≤ P.horizon)
    {x : Word α} (hx : x ∈ atoms P d) : x.length = d := by
  obtain ⟨w, hw, rfl⟩ := mem_image.mp hx
  simp [List.length_take, P.length_eq w hw, hd]

private theorem mass_fiber (P : Law α) {u : Word α} {d : ℕ} (hu : u.length = d) :
    cylinderMass P u = ∑ w ∈ P.paths with w.take d = u, P.weight w := by
  unfold cylinderMass
  congr 1
  ext w
  simp only [mem_filter]
  rw [List.prefix_iff_eq_take, hu, eq_comm (a := u)]

private theorem mass_outside (P : Law α) {u : Word α} {d : ℕ}
    (hd : u.length = d) (hu : u ∉ atoms P d) : cylinderMass P u = 0 := by
  rw [mass_fiber P hd]
  apply sum_eq_zero
  intro w hw
  exact (hu (mem_image.mpr ⟨w, (mem_filter.mp hw).1, (mem_filter.mp hw).2⟩)).elim

/-- Nonnegative outcome weights give nonnegative prefix masses. -/
theorem cylinderMass_nonneg (P : Law α) (u : Word α) : 0 ≤ cylinderMass P u :=
  sum_nonneg fun w hw => P.nonneg w (mem_filter.mp hw).1

private theorem gain_nonneg (P : Law α) (T : Finset (Word α)) : 0 ≤ gain P T :=
  sum_nonneg fun x _ => cylinderMass_nonneg P x

private theorem total_on (P : Law α) {A : Finset (Word α)} {d : ℕ} (hs : atoms P d ⊆ A)
    (hl : ∀ a ∈ A, a.length = d) : ∑ a ∈ A, cylinderMass P a = 1 := by
  calc ∑ a ∈ A, cylinderMass P a =
      ∑ a ∈ A, ∑ w ∈ P.paths with w.take d = a, P.weight w :=
        sum_congr rfl fun a ha => mass_fiber P (hl a ha)
    _ = ∑ w ∈ P.paths, P.weight w :=
      sum_fiberwise_of_maps_to (fun w hw => hs (mem_image_of_mem (List.take d) hw)) _
    _ = 1 := P.total

private theorem restrict_level (P : Law α) (T : Finset (Word α)) {d : ℕ}
    {A : Finset (Word α)} (hs : atoms P d ⊆ A) :
    gain P (level T d ∩ A) = gain P (level T d) := by
  apply sum_subset inter_subset_left
  intro x hx hn
  exact mass_outside P (mem_filter.mp hx).2 (fun ha => hn (mem_inter.mpr ⟨hx, hs ha⟩))

/-- Collision probability of the full joint prefix distribution at depth d. -/
noncomputable def collision (P : Law α) (d : ℕ) := ∑ x ∈ atoms P d, cylinderMass P x ^ 2

/-- Finite Cauchy–Schwarz bounds selected mass squared by width times full collision mass. -/
theorem level_mass_sq_le (P : Law α) (T : Finset (Word α)) (d : ℕ) :
    gain P (level T d) ^ 2 ≤ ((level T d).card : ℝ) * collision P d := by
  let s := level T d ∩ atoms P d
  have h : gain P s ^ 2 ≤ (s.card : ℝ) * ∑ x ∈ s, cylinderMass P x ^ 2 := by
    simpa [gain] using sum_mul_sq_le_sq_mul_sq s (fun _ => (1 : ℝ)) (cylinderMass P)
  rw [← restrict_level P T (A := atoms P d) (Subset.rfl)]
  apply h.trans
  exact mul_le_mul (Nat.cast_le.mpr (card_le_card inter_subset_left))
    (sum_le_sum_of_subset_of_nonneg inter_subset_right fun x _ _ => sq_nonneg _)
    (sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _)

/-- Each level is bounded by both unit probability and the collision ceiling. -/
theorem collision_level_cap (P : Law α) (T : Finset (Word α)) {d : ℕ} (hd : d ≤ P.horizon) :
    gain P (level T d) ≤ min 1 (Real.sqrt ((level T d).card * collision P d)) := by
  apply le_min _ (Real.le_sqrt_of_sq_le (level_mass_sq_le P T d))
  rw [← restrict_level P T (A := atoms P d) Subset.rfl,
    ← total_on P (A := atoms P d) Subset.rfl (fun _ hx => atoms_length P hd hx)]
  exact sum_le_sum_of_subset_of_nonneg inter_subset_right fun x _ _ => cylinderMass_nonneg P x

/-- Summing the level caps gives a ceiling that accounts for the individual level widths. -/
theorem collision_width_cap (P : Law α) {T : Finset (Word α)} {H : ℕ}
    (hT : ∀ u ∈ T, u.length ∈ Icc 1 H) (hH : H ≤ P.horizon) :
    gain P T ≤ ∑ d ∈ Icc 1 H, min 1 (Real.sqrt ((level T d).card * collision P d)) := by
  rw [gain_partition_levels P hT]
  exact sum_le_sum fun _ hd => collision_level_cap P T ((mem_Icc.mp hd).2.trans hH)

/-- A second Cauchy–Schwarz across depth gives the budget-only squared gain bound. -/
theorem collision_budget_cap (P : Law α) {T : Finset (Word α)} {H : ℕ}
    (hT : ∀ u ∈ T, u.length ∈ Icc 1 H) :
    gain P T ^ 2 ≤ (T.card : ℝ) * ∑ d ∈ Icc 1 H, collision P d := by
  let n (d : ℕ) : ℝ := (level T d).card
  have hc (d : ℕ) : 0 ≤ collision P d := sum_nonneg fun _ _ => sq_nonneg _
  have hn (d : ℕ) : 0 ≤ n d := Nat.cast_nonneg _
  have hle : gain P T ≤ ∑ d ∈ Icc 1 H, Real.sqrt (n d) * Real.sqrt (collision P d) := by
    rw [gain_partition_levels P hT]
    apply sum_le_sum
    intro d _
    rw [← Real.sqrt_mul (hn d)]
    exact Real.le_sqrt_of_sq_le (level_mass_sq_le P T d)
  have hcard : (T.card : ℝ) = ∑ d ∈ Icc 1 H, n d := by
    dsimp [n, level]
    exact_mod_cast card_eq_sum_card_fiberwise (f := List.length) hT
  have hcs := sum_mul_sq_le_sq_mul_sq (Icc 1 H) (fun d => Real.sqrt (n d))
    (fun d => Real.sqrt (collision P d))
  simp only [Real.sq_sqrt (hn _), Real.sq_sqrt (hc _), ← hcard] at hcs
  exact (pow_le_pow_left₀ (gain_nonneg P T) hle 2).trans hcs

/-- Half the L¹ distance of two finite atom distributions. -/
noncomputable def tv {ι : Type*} (A : Finset ι) (p q : ι → ℝ) :=
  (∑ a ∈ A, |p a - q a|) / 2

/-- Joint prefix total variation on the union of the two laws' atom spaces. -/
noncomputable def prefixTV (P Q : Law α) (d : ℕ) :=
  tv (commonAtoms P Q d) (cylinderMass P) (cylinderMass Q)

/-- The oscillation times TV bounds the change in expectation of any finite payoff.
The endpoints may be its actual minimum and maximum or any enclosing interval. -/
theorem weighted_event_discrepancy {ι : Type*} (A : Finset ι) (p q f : ι → ℝ)
    (ht : ∑ x ∈ A, p x = ∑ x ∈ A, q x) {lo hi : ℝ}
    (hb : ∀ x ∈ A, lo ≤ f x ∧ f x ≤ hi) :
    |(∑ x ∈ A, p x * f x) - ∑ x ∈ A, q x * f x| ≤ (hi - lo) * tv A p q := by
  let c := (lo + hi) / 2
  have hz : ∑ x ∈ A, (p x - q x) = 0 := by rw [sum_sub_distrib, ht, sub_self]
  have he : (∑ x ∈ A, p x * f x) - ∑ x ∈ A, q x * f x =
      ∑ x ∈ A, (p x - q x) * (f x - c) := by
    simp_rw [mul_sub, sub_mul (p _) (q _) (f _)]
    rw [sum_sub_distrib, sum_sub_distrib, ← sum_mul, hz, zero_mul, sub_zero]
  rw [he]
  apply (abs_sum_le_sum_abs _ _).trans
  calc ∑ x ∈ A, |(p x - q x) * (f x - c)| ≤
      ∑ x ∈ A, |p x - q x| * ((hi - lo) / 2) := by
        apply sum_le_sum
        intro x hx
        rw [abs_mul]
        apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
        obtain ⟨hl, hu⟩ := hb x hx
        dsimp [c]
        exact abs_le.mpr ⟨by linarith, by linarith⟩
    _ = _ := by rw [← sum_mul]; unfold tv; ring

/-- An event indicator has oscillation at most one. -/
theorem event_discrepancy_le_tv {ι : Type*} {A E : Finset ι}
    (p q : ι → ℝ) (ht : ∑ x ∈ A, p x = ∑ x ∈ A, q x) (hs : E ⊆ A) :
    |(∑ x ∈ E, p x) - ∑ x ∈ E, q x| ≤ tv A p q := by
  classical
  have he : A ∩ E = E := inter_eq_right.mpr hs
  have h := weighted_event_discrepancy A p q (fun x => if x ∈ E then 1 else 0) ht
    (lo := 0) (hi := 1) (fun x _ => by split <;> norm_num)
  simpa [mul_ite, ← sum_filter, he] using h

private theorem common_length (P Q : Law α) {d : ℕ} (hp : d ≤ P.horizon)
    (hq : d ≤ Q.horizon) {x : Word α} (hx : x ∈ commonAtoms P Q d) : x.length = d :=
  (mem_union.mp hx).elim (atoms_length P hp) (atoms_length Q hq)

private theorem common_total (P Q : Law α) {d : ℕ} (hp : d ≤ P.horizon) (hq : d ≤ Q.horizon) :
    ∑ x ∈ commonAtoms P Q d, cylinderMass P x = ∑ x ∈ commonAtoms P Q d, cylinderMass Q x := by
  have hl := fun x hx => @common_length _ _ P Q d hp hq x hx
  exact (total_on P subset_union_left hl).trans (total_on Q subset_union_right hl).symm

private theorem level_discrepancy (P Q : Law α) (T : Finset (Word α)) {d : ℕ}
    (hp : d ≤ P.horizon) (hq : d ≤ Q.horizon) :
    |gain P (level T d) - gain Q (level T d)| ≤ prefixTV P Q d := by
  rw [← restrict_level P T (A := commonAtoms P Q d) subset_union_left,
    ← restrict_level Q T (A := commonAtoms P Q d) subset_union_right]
  exact event_discrepancy_le_tv _ _ (common_total P Q hp hq) inter_subset_right

/-- The discrepancy of tree gains is at most the sum of joint prefix TVs through its height. -/
theorem tree_discrepancy (P Q : Law α) {T : Finset (Word α)} {H : ℕ}
    (hT : ∀ u ∈ T, u.length ∈ Icc 1 H) (hp : H ≤ P.horizon) (hq : H ≤ Q.horizon) :
    |gain P T - gain Q T| ≤ ∑ d ∈ Icc 1 H, prefixTV P Q d := by
  rw [gain_partition_levels P hT, gain_partition_levels Q hT, ← sum_sub_distrib]
  apply (abs_sum_le_sum_abs _ _).trans
  exact sum_le_sum fun d hd => level_discrepancy P Q T ((mem_Icc.mp hd).2.trans hp)
    ((mem_Icc.mp hd).2.trans hq)

/-- A draft optimizer loses at most twice the cumulative prefix TV against any comparator
of the same bounded height. An additive search loss passes through unchanged. -/
theorem draft_regret_with_loss (P Q : Law α) {S T : Finset (Word α)} {H : ℕ}
    (hS : ∀ u ∈ S, u.length ∈ Icc 1 H) (hT : ∀ u ∈ T, u.length ∈ Icc 1 H)
    (hp : H ≤ P.horizon) (hq : H ≤ Q.horizon) {ε : ℝ} (hg : gain Q S ≤ gain Q T + ε) :
    gain P S - gain P T ≤ 2 * ∑ d ∈ Icc 1 H, prefixTV P Q d + ε := by
  linarith [(abs_le.mp (tree_discrepancy P Q hS hp hq)).2,
    (abs_le.mp (tree_discrepancy P Q hT hp hq)).1]

/-- Exact search on the shared feasible family incurs at most twice the sum of prefix TVs. -/
theorem draft_regret (P Q : Law α) {S T : Finset (Word α)} {H : ℕ}
    (hS : ∀ u ∈ S, u.length ∈ Icc 1 H) (hT : ∀ u ∈ T, u.length ∈ Icc 1 H)
    (hp : H ≤ P.horizon) (hq : H ≤ Q.horizon) (hg : gain Q S ≤ gain Q T) :
    gain P S - gain P T ≤ 2 * ∑ d ∈ Icc 1 H, prefixTV P Q d := by
  simpa using draft_regret_with_loss P Q hS hT hp hq (ε := 0) (by simpa using hg)

/-- The regret bound for a draft maximizer over a shared feasible family. -/
theorem draft_optimal_regret (P Q : Law α) (family : Set (Finset (Word α)))
    {S T : Finset (Word α)} {H : ℕ} (hs : S ∈ family) (ht : T ∈ family)
    (height : ∀ V ∈ family, ∀ u ∈ V, u.length ∈ Icc 1 H)
    (hp : H ≤ P.horizon) (hq : H ≤ Q.horizon)
    (opt : IsGreatest (gain Q '' family) (gain Q T)) :
    gain P S - gain P T ≤ 2 * ∑ d ∈ Icc 1 H, prefixTV P Q d :=
  draft_regret P Q (height _ hs) (height _ ht) hp hq (opt.2 ⟨_, hs, rfl⟩)

private theorem weighted_atoms (P : Law α) {A : Finset (Word α)} {d : ℕ}
    (hs : atoms P d ⊆ A) (hl : ∀ a ∈ A, a.length = d) (f : Word α → ℝ) :
    ∑ a ∈ A, cylinderMass P a * f a = ∑ w ∈ P.paths, P.weight w * f (w.take d) := by
  rw [← sum_fiberwise_of_maps_to (fun w hw => hs (mem_image_of_mem (List.take d) hw))
    (fun w => P.weight w * f (w.take d))]
  apply sum_congr rfl
  intro a ha
  rw [mass_fiber P (hl a ha), sum_mul]
  exact sum_congr rfl fun _ hw => by rw [(mem_filter.mp hw).2]

private theorem mass_children (P : Law α) {A : Finset (Word α)} {d : ℕ}
    (hs : atoms P (d+1) ⊆ A) (hl : ∀ a ∈ A, a.length = d+1) {u : Word α} (hu : u.length = d) :
    cylinderMass P u = ∑ v ∈ A with v.take d = u, cylinderMass P v := by
  have h := weighted_atoms P hs hl (fun v => if v.take d = u then 1 else 0)
  simp only [mul_ite, mul_one, mul_zero, List.take_take, Nat.min_eq_left (Nat.le_succ d)] at h
  rw [mass_fiber P hu, sum_filter, sum_filter]
  exact h.symm

private theorem take_maps (P Q : Law α) (d : ℕ) {v : Word α}
    (hv : v ∈ commonAtoms P Q (d+1)) : v.take d ∈ commonAtoms P Q d := by
  have step (L : Law α) (h : v ∈ atoms L (d+1)) : v.take d ∈ atoms L d := by
    obtain ⟨w, hw, rfl⟩ := mem_image.mp h
    rw [List.take_take, Nat.min_eq_left (Nat.le_succ d)]
    exact mem_image_of_mem (List.take d) hw
  exact (mem_union.mp hv).elim (fun h => mem_union_left _ (step P h))
    (fun h => mem_union_right _ (step Q h))

/-- Truncation of a continuation contracts TV, so prefix TV is nondecreasing in depth. -/
theorem prefix_tv_le_next (P Q : Law α) {d : ℕ} (hp : d+1 ≤ P.horizon) (hq : d+1 ≤ Q.horizon) :
    prefixTV P Q d ≤ prefixTV P Q (d+1) := by
  let A := commonAtoms P Q (d+1)
  have hl : ∀ a ∈ A, a.length = d+1 := fun _ ha => common_length P Q hp hq ha
  unfold prefixTV tv
  apply div_le_div_of_nonneg_right _ (by norm_num)
  rw [← sum_fiberwise_of_maps_to (fun _ hv => take_maps P Q d hv)
    (fun v => |cylinderMass P v - cylinderMass Q v|)]
  apply sum_le_sum
  intro u hu
  have hul := common_length P Q (Nat.le_of_succ_le hp) (Nat.le_of_succ_le hq) hu
  rw [mass_children P subset_union_left hl hul, mass_children Q subset_union_right hl hul,
    ← sum_sub_distrib]
  exact abs_sum_le_sum_abs ..

/-- Child atoms of a given parent in the two laws' common prefix space. -/
def children (P Q : Law α) (d : ℕ) (u : Word α) :=
  (commonAtoms P Q (d+1)).filter fun v => v.take d = u

/-- A conditional law at depth d, specified on children in the common atom space.
A kernel may place additional mass outside this space at a null parent. -/
structure KernelStep (P Q : Law α) (d : ℕ) where
  /-- Target conditional probabilities of individual child atoms. -/
  target : Word α → ℝ
  /-- Draft conditional probabilities of individual child atoms. -/
  draft : Word α → ℝ
  /-- Factorization of target cylinder probabilities. -/
  target_joint : ∀ v ∈ commonAtoms P Q (d+1),
    cylinderMass P v = cylinderMass P (v.take d) * target v
  /-- Factorization of draft cylinder probabilities. -/
  draft_joint : ∀ v ∈ commonAtoms P Q (d+1),
    cylinderMass Q v = cylinderMass Q (v.take d) * draft v
  /-- Draft probabilities are nonnegative, also at null parents. -/
  draft_nonneg : ∀ v ∈ commonAtoms P Q (d+1), 0 ≤ draft v
  /-- The common atom space contains at most a full conditional distribution. -/
  draft_sum : ∀ u ∈ commonAtoms P Q d, ∑ v ∈ children P Q d u, draft v ≤ 1

/-- A next-token kernel evaluated on a word's last step from depth d. -/
noncomputable def tokenWeight (k : Word α → α → ℝ) (d : ℕ) (v : Word α) : ℝ :=
  if h : d < v.length then k (v.take d) v[d] else 0

omit [DecidableEq α] in
private theorem tokenWeight_append (k : Word α → α → ℝ) {u : Word α} {d : ℕ}
    (hu : u.length = d) (a : α) : tokenWeight k d (u ++ [a]) = k u a := by
  subst d
  simp [tokenWeight]

private theorem child_append (P Q : Law α) {d : ℕ} (hp : d+1 ≤ P.horizon) (hq : d+1 ≤ Q.horizon)
    {v : Word α} (hv : v ∈ commonAtoms P Q (d+1)) :
    ∃ a, v = v.take d ++ [a] := by
  have hl := common_length P Q hp hq hv
  have he := List.take_succ_eq_append_getElem (l := v) (i := d) (by omega)
  rw [← hl, List.take_length] at he
  exact ⟨_, he⟩

private theorem sum_children_tokens [Fintype α] (P Q : Law α) {d : ℕ}
    (hp : d+1 ≤ P.horizon) (hq : d+1 ≤ Q.horizon) {u : Word α} (hu : u.length = d)
    (f : Word α → ℝ) :
    (∑ v ∈ children P Q d u, f v) =
      ∑ a : α with u ++ [a] ∈ commonAtoms P Q (d+1), f (u ++ [a]) := by
  let A := univ.filter fun a => u ++ [a] ∈ commonAtoms P Q (d+1)
  have he : children P Q d u = A.image (fun a => u ++ [a]) := by
    ext v
    constructor
    · intro hv
      obtain ⟨hvA, hvu⟩ := mem_filter.mp hv
      obtain ⟨a, ha⟩ := child_append P Q hp hq hvA
      rw [hvu] at ha
      exact mem_image.mpr ⟨a, mem_filter.mpr ⟨mem_univ _, ha ▸ hvA⟩, ha.symm⟩
    · intro hv
      obtain ⟨a, ha, rfl⟩ := mem_image.mp hv
      exact mem_filter.mpr ⟨(mem_filter.mp ha).2, by simp [← hu]⟩
  rw [he, sum_image]
  intro a _ b _ hab
  simpa using hab

/-- Ordinary conditional next-token distributions induce a step on the common prefix atoms.
The factorization is stated even at zero-mass histories. -/
noncomputable def KernelStep.ofTokens [Fintype α] (P Q : Law α) {d : ℕ}
    (hp : d+1 ≤ P.horizon) (hq : d+1 ≤ Q.horizon)
    (k j : Word α → α → ℝ)
    (hk : ∀ u, u.length = d → ∀ a, cylinderMass P (u ++ [a]) = cylinderMass P u * k u a)
    (hj : ∀ u, u.length = d → ∀ a, cylinderMass Q (u ++ [a]) = cylinderMass Q u * j u a)
    (hj₀ : ∀ u a, 0 ≤ j u a) (hj₁ : ∀ u, ∑ a, j u a = 1) : KernelStep P Q d := by
  have factor (L : Law α) (f : Word α → α → ℝ)
      (hf : ∀ u, u.length = d → ∀ a, cylinderMass L (u ++ [a]) = cylinderMass L u * f u a)
      (v : Word α) (hv : v ∈ commonAtoms P Q (d+1)) :
      cylinderMass L v = cylinderMass L (v.take d) * tokenWeight f d v := by
    obtain ⟨a, ha⟩ := child_append P Q hp hq hv
    have hl : (v.take d).length = d := by simp [List.length_take, common_length P Q hp hq hv]
    have ht := tokenWeight_append f hl a
    rw [← ha] at ht
    exact ((congrArg (cylinderMass L) ha).trans (hf _ hl a)).trans (by rw [ht])
  refine ⟨tokenWeight k d, tokenWeight j d, factor P k hk, factor Q j hj, ?_, ?_⟩
  · intro v _
    unfold tokenWeight
    split <;> first | exact hj₀ .. | exact le_rfl
  · intro u hu
    have hl := common_length P Q (Nat.le_of_succ_le hp) (Nat.le_of_succ_le hq) hu
    rw [sum_children_tokens P Q hp hq hl]
    simp only [tokenWeight_append j hl]
    exact (sum_le_univ_sum_of_nonneg (hj₀ u)).trans_eq (hj₁ u)

/-- The conditional variation on common children is bounded by TV on the full token alphabet,
also for kernels chosen at null histories. -/
theorem token_tv_dominates [Fintype α] (P Q : Law α) {d : ℕ}
    (hp : d+1 ≤ P.horizon) (hq : d+1 ≤ Q.horizon) (k j : Word α → α → ℝ)
    {u : Word α} (hu : u ∈ commonAtoms P Q d) :
    tv (children P Q d u) (tokenWeight k d) (tokenWeight j d) ≤ tv univ (k u) (j u) := by
  have hl := common_length P Q (Nat.le_of_succ_le hp) (Nat.le_of_succ_le hq) hu
  unfold tv
  rw [sum_children_tokens P Q hp hq hl]
  simp only [tokenWeight_append _ hl]
  exact div_le_div_of_nonneg_right (sum_le_univ_sum_of_nonneg (fun _ => abs_nonneg _)) (by norm_num)

/-- One extension adds at most the target-parent-weighted conditional TV error. -/
theorem next_tv_le_prev_add (P Q : Law α) {d : ℕ} (K : KernelStep P Q d) :
    prefixTV P Q (d+1) ≤ prefixTV P Q d +
      ∑ u ∈ commonAtoms P Q d, cylinderMass P u * tv (children P Q d u) K.target K.draft := by
  let p := cylinderMass P
  let q := cylinderMass Q
  have h (u : Word α) (hu : u ∈ commonAtoms P Q d) :
      (∑ v ∈ children P Q d u, |p v - q v|) ≤ |p u - q u| +
        p u * ∑ v ∈ children P Q d u, |K.target v - K.draft v| := by
    calc (∑ v ∈ children P Q d u, |p v - q v|) ≤
        ∑ v ∈ children P Q d u, (|p u - q u| * K.draft v + p u * |K.target v - K.draft v|) := by
          apply sum_le_sum
          intro v hv
          obtain ⟨hvA, hvu⟩ := mem_filter.mp hv
          have h₁ := K.target_joint v hvA
          have h₂ := K.draft_joint v hvA
          change p v = p _ * _ at h₁
          change q v = q _ * _ at h₂
          rw [hvu] at h₁ h₂
          rw [h₁, h₂]
          have htri := abs_sub_le (p u * K.target v) (p u * K.draft v) (q u * K.draft v)
          rw [← mul_sub, ← sub_mul, abs_mul, abs_mul,
            abs_of_nonneg (cylinderMass_nonneg P u), abs_of_nonneg (K.draft_nonneg v hvA)] at htri
          linarith
      _ ≤ _ := by
        rw [sum_add_distrib, ← mul_sum, ← mul_sum]
        exact add_le_add_left (mul_le_of_le_one_right (abs_nonneg _) (K.draft_sum u hu)) _
  have hs := sum_le_sum h
  simp only [sum_add_distrib] at hs
  unfold prefixTV tv
  rw [← sum_fiberwise_of_maps_to (fun _ hv => take_maps P Q d hv)
    (fun v => |cylinderMass P v - cylinderMass Q v|)]
  simp_rw [← mul_div_assoc, ← sum_div]
  dsimp only [children, p, q] at hs ⊢
  linarith

/-- At depth zero both laws assign all their probability to the free condition. -/
theorem prefixTV_zero (P Q : Law α) : prefixTV P Q 0 = 0 := by
  unfold prefixTV tv
  have h (L : Law α) : cylinderMass L [] = 1 := by simpa [cylinderMass] using L.total
  apply div_eq_zero_iff.mpr (Or.inl ?_)
  apply sum_eq_zero
  intro x hx
  have hx0 := List.length_eq_zero_iff.mp (common_length P Q (Nat.zero_le _) (Nat.zero_le _) hx)
  simp [hx0, h]

/-- Joint TV saturates at one for normalized laws. -/
theorem prefixTV_le_one (P Q : Law α) {d : ℕ} (hp : d ≤ P.horizon) (hq : d ≤ Q.horizon) :
    prefixTV P Q d ≤ 1 := by
  have hl := fun x hx => @common_length _ _ P Q d hp hq x hx
  have h := sum_le_sum (s := commonAtoms P Q d) (fun x _ => abs_sub (cylinderMass P x) (cylinderMass Q x))
  simp only [abs_of_nonneg (cylinderMass_nonneg _ _), sum_add_distrib] at h
  have hP := total_on P subset_union_left hl
  have hQ := total_on Q subset_union_right hl
  unfold prefixTV tv
  change (∑ x ∈ commonAtoms P Q d, cylinderMass P x) = 1 at hP
  change (∑ x ∈ commonAtoms P Q d, cylinderMass Q x) = 1 at hQ
  linarith

private theorem sum_triangle (e : ℕ → ℝ) (H : ℕ) :
    (∑ d ∈ Icc 1 H, ∑ i ∈ Icc 1 d, e i) =
      ∑ i ∈ Icc 1 H, ((H : ℝ) - i + 1) * e i := by
  induction H with
  | zero => simp
  | succ H ih =>
    rw [sum_Icc_succ_top (by omega : 1 ≤ H+1), ih, sum_Icc_succ_top (by omega : 1 ≤ H+1),
      sum_Icc_succ_top (by omega : 1 ≤ H+1)]
    simp only [Nat.cast_succ, sub_self, zero_add, one_mul]
    rw [← add_assoc, ← sum_add_distrib]
    congr 1
    apply sum_congr rfl
    intro i _
    ring

/-- Uniform one-step conditional bounds accumulate to the lesser of one and the prefix sum. -/
theorem cumulative_prefix_tv (P Q : Law α) {H : ℕ} (hp : H ≤ P.horizon) (hq : H ≤ Q.horizon)
    (e : ℕ → ℝ) (K : ∀ d < H, KernelStep P Q d)
    (he : ∀ d (hd : d < H), ∀ u ∈ commonAtoms P Q d,
      tv (children P Q d u) (K d hd).target (K d hd).draft ≤ e (d+1))
    {j : ℕ} (hj : j ≤ H) : prefixTV P Q j ≤ min 1 (∑ i ∈ Icc 1 j, e i) := by
  apply le_min (prefixTV_le_one P Q (hj.trans hp) (hj.trans hq))
  induction j with
  | zero => simp [prefixTV_zero]
  | succ j ih =>
    have hj' : j < H := by omega
    have hl := fun x hx => @common_length _ _ P Q j (hj'.le.trans hp) (hj'.le.trans hq) x hx
    have h := sum_le_sum (fun u hu =>
      mul_le_mul_of_nonneg_left (he j hj' u hu) (cylinderMass_nonneg P u))
    rw [← sum_mul, total_on P (A := commonAtoms P Q j) subset_union_left hl, one_mul] at h
    rw [sum_Icc_succ_top (by omega : 1 ≤ j+1)]
    exact (next_tv_le_prev_add P Q (K j hj')).trans (add_le_add (ih hj'.le) h)

/-- Conditional errors at step i can affect every later depth through H, giving weights H-i+1. -/
theorem regret_depth_compounds (P Q : Law α) {S T : Finset (Word α)} {H : ℕ}
    (hS : ∀ u ∈ S, u.length ∈ Icc 1 H) (hT : ∀ u ∈ T, u.length ∈ Icc 1 H)
    (hp : H ≤ P.horizon) (hq : H ≤ Q.horizon) (hg : gain Q S ≤ gain Q T)
    (e : ℕ → ℝ) (K : ∀ d < H, KernelStep P Q d)
    (he : ∀ d (hd : d < H), ∀ u ∈ commonAtoms P Q d,
      tv (children P Q d u) (K d hd).target (K d hd).draft ≤ e (d+1)) :
    gain P S - gain P T ≤ 2 * ∑ i ∈ Icc 1 H, ((H : ℝ) - i + 1) * e i := by
  rw [← sum_triangle]
  apply (draft_regret P Q hS hT hp hq hg).trans
  apply mul_le_mul_of_nonneg_left _ (by norm_num)
  exact sum_le_sum fun j hj => (cumulative_prefix_tv P Q hp hq e K he (mem_Icc.mp hj).2).trans
    (min_le_right ..)

/-- A depth-independent conditional TV bound gives the quadratic horizon bound H(H+1)e. -/
theorem uniform_depth_regret (P Q : Law α) {S T : Finset (Word α)} {H : ℕ}
    (hS : ∀ u ∈ S, u.length ∈ Icc 1 H) (hT : ∀ u ∈ T, u.length ∈ Icc 1 H)
    (hp : H ≤ P.horizon) (hq : H ≤ Q.horizon) (hg : gain Q S ≤ gain Q T)
    (e : ℝ) (K : ∀ d < H, KernelStep P Q d)
    (he : ∀ d (hd : d < H), ∀ u ∈ commonAtoms P Q d,
      tv (children P Q d u) (K d hd).target (K d hd).draft ≤ e) :
    gain P S - gain P T ≤ H * (H + 1 : ℝ) * e := by
  have h := regret_depth_compounds P Q hS hT hp hq hg (fun _ => e) K he
  rw [← sum_triangle] at h
  have total (n : ℕ) : 2 * (∑ d ∈ Icc 1 n, ∑ _ ∈ Icc 1 d, e) = n * (n+1 : ℝ) * e := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_Icc_succ_top (by omega : 1 ≤ n+1), mul_add, ih]
      simp only [sum_const, Nat.card_Icc, Nat.add_sub_cancel, nsmul_eq_mul, Nat.cast_succ]
      ring
  exact h.trans_eq (total H)

/-- Price-adjusted payoff of a node in the two candidate trees. -/
noncomputable def pricedPayoff (ρ : ℝ) (S T : Finset (Word α)) (x : Word α) : ℝ :=
  (if x ∈ S then 1 else 0) - ρ * (if x ∈ T then 1 else 0)

/-- Condition-inclusive progress margin at price ratio ρ. -/
noncomputable def margin (P : Law α) (ρ : ℝ) (S T : Finset (Word α)) :=
  (1 + gain P S) - ρ * (1 + gain P T)

private theorem event_expectation (P : Law α) (S : Finset (Word α)) {d : ℕ}
    {A : Finset (Word α)} (hs : atoms P d ⊆ A) (hl : ∀ x ∈ A, x.length = d) :
    (∑ x ∈ A, cylinderMass P x * (if x ∈ S then 1 else 0)) = gain P (level S d) := by
  have he : A.filter (· ∈ S) = level S d ∩ A := by
    ext x
    simp only [mem_filter, mem_inter, level]
    exact ⟨fun ⟨ha, hx⟩ => ⟨⟨hx, hl x ha⟩, ha⟩, fun ⟨⟨hx, _⟩, ha⟩ => ⟨ha, hx⟩⟩
  simp only [mul_ite, mul_one, mul_zero, ← sum_filter, he]
  exact restrict_level P S hs

private theorem payoff_expectation (P : Law α) (ρ : ℝ) (S T : Finset (Word α)) {d : ℕ}
    {A : Finset (Word α)} (hs : atoms P d ⊆ A) (hl : ∀ x ∈ A, x.length = d) :
    (∑ x ∈ A, cylinderMass P x * pricedPayoff ρ S T x) =
      gain P (level S d) - ρ * gain P (level T d) := by
  simp only [pricedPayoff, mul_sub, mul_left_comm (cylinderMass P _) ρ, sum_sub_distrib,
    ← mul_sum, event_expectation P _ hs hl]

/-- Summed payoff oscillations bound the perturbation of the full price-adjusted margin. -/
theorem margin_discrepancy (P Q : Law α) (ρ : ℝ) {S T : Finset (Word α)} {H : ℕ}
    (hS : ∀ u ∈ S, u.length ∈ Icc 1 H) (hT : ∀ u ∈ T, u.length ∈ Icc 1 H)
    (hp : H ≤ P.horizon) (hq : H ≤ Q.horizon) (lo hi : ℕ → ℝ)
    (hb : ∀ d ∈ Icc 1 H, ∀ x ∈ commonAtoms P Q d,
      lo d ≤ pricedPayoff ρ S T x ∧ pricedPayoff ρ S T x ≤ hi d) :
    |margin P ρ S T - margin Q ρ S T| ≤ ∑ d ∈ Icc 1 H, (hi d - lo d) * prefixTV P Q d := by
  let g (L : Law α) (d : ℕ) := gain L (level S d) - ρ * gain L (level T d)
  have hm (L : Law α) : margin L ρ S T = 1 - ρ + ∑ d ∈ Icc 1 H, g L d := by
    dsimp [margin, g]
    rw [sum_sub_distrib, ← mul_sum, ← gain_partition_levels L hS, ← gain_partition_levels L hT]
    ring
  rw [hm, hm, add_sub_add_left_eq_sub, ← sum_sub_distrib]
  apply (abs_sum_le_sum_abs _ _).trans
  apply sum_le_sum
  intro d hd
  have hp' := (mem_Icc.mp hd).2.trans hp
  have hq' := (mem_Icc.mp hd).2.trans hq
  have hl := fun x hx => @common_length _ _ P Q d hp' hq' x hx
  have h := weighted_event_discrepancy _ _ _ _ (common_total P Q hp' hq') (hb d hd)
  rw [payoff_expectation P ρ S T (A := commonAtoms P Q d) subset_union_left hl,
    payoff_expectation Q ρ S T (A := commonAtoms P Q d) subset_union_right hl] at h
  exact h

/-- A strictly positive conservative margin certifies strictly higher progress per unit time. -/
theorem conservative_rate (P Q : Law α) {ρ τS τT : ℝ} {S T : Finset (Word α)} {H : ℕ}
    (hS : ∀ u ∈ S, u.length ∈ Icc 1 H) (hT : ∀ u ∈ T, u.length ∈ Icc 1 H)
    (hp : H ≤ P.horizon) (hq : H ≤ Q.horizon) (lo hi : ℕ → ℝ)
    (hb : ∀ d ∈ Icc 1 H, ∀ x ∈ commonAtoms P Q d,
      lo d ≤ pricedPayoff ρ S T x ∧ pricedPayoff ρ S T x ≤ hi d)
    (hs : 0 < τS) (ht : 0 < τT) (hprice : τS ≤ ρ * τT)
    (hmargin : (∑ d ∈ Icc 1 H, (hi d - lo d) * prefixTV P Q d) < margin Q ρ S T) :
    (1 + gain P T) / τT < (1 + gain P S) / τS := by
  have h := (abs_le.mp (margin_discrepancy P Q ρ hS hT hp hq lo hi hb)).1
  have hpos : ρ * (1 + gain P T) < 1 + gain P S := by unfold margin at h hmargin; linarith
  rw [div_lt_div_iff₀ ht hs]
  calc (1 + gain P T) * τS ≤ (1 + gain P T) * (ρ * τT) :=
         mul_le_mul_of_nonneg_left hprice (by linarith [gain_nonneg P T])
       _ = ρ * (1 + gain P T) * τT := by ring
       _ < _ := mul_lt_mul_of_pos_right hpos ht

/-- Fair binary reference law on all four length-two continuations. -/
noncomputable def fairBinary := binaryLaw (1/2) (by norm_num) (by norm_num)

/-- With a ten percent price premium the fair fork's reference margin is three fortieths. -/
theorem fair_price_margin : margin fairBinary (11/10) binaryFork binaryChain = 3/40 := by
  obtain ⟨hc, hf⟩ := fair_binary_rewards
  change 1 + gain fairBinary binaryChain = 7/4 at hc
  change 1 + gain fairBinary binaryFork = 2 at hf
  rw [margin, hc, hf]
  norm_num

/-- Under any binary target, the fair fork tolerates ten percent extra time when
the sum of the first two joint prefix TVs is strictly below three forty-fourths. -/
theorem fair_conservative_rate (P : Law Bool) (hP : 2 ≤ P.horizon) {τS τT : ℝ}
    (hs : 0 < τS) (ht : 0 < τT) (hprice : τS ≤ 11/10 * τT)
    (herr : prefixTV P fairBinary 1 + prefixTV P fairBinary 2 < 3/44) :
    (1 + gain P binaryChain) / τT < (1 + gain P binaryFork) / τS := by
  let lo (d : ℕ) : ℝ := if d = 1 then 1 - 11/10 else -(11/10)
  let hi (d : ℕ) : ℝ := if d = 1 then 1 else 0
  have hQ : 2 ≤ fairBinary.horizon := by decide
  apply conservative_rate P fairBinary (H := 2) _ _ hP hQ lo hi _ hs ht hprice
  · rw [fair_price_margin, show Icc 1 2 = ({1,2} : Finset ℕ) by decide]
    norm_num [lo, hi]
    linarith
  · intro x hx
    simp [mem_fork.mp hx]
  · intro x hx
    simp only [binaryChain, mem_insert, mem_singleton] at hx
    rcases hx with rfl | rfl <;> decide
  · intro d hd x hx
    have hl := common_length P fairBinary ((mem_Icc.mp hd).2.trans hP) ((mem_Icc.mp hd).2.trans hQ) hx
    simp only [lo, hi, pricedPayoff, mem_fork, hl]
    by_cases hd1 : d = 1 <;> by_cases hxC : x ∈ binaryChain <;> norm_num [hd1, hxC]

/-- A point-mass law on one continuation. -/
noncomputable def pointLaw (x : Word α) : Law α where
  horizon := x.length
  paths := {x}
  weight := fun _ => 1
  length_eq := by simp
  nonneg := by simp
  total := by simp

/-- A point mass gives exactly unit mass to every ancestor of its path. -/
theorem point_cylinder (x u : Word α) :
    cylinderMass (pointLaw x) u = if u <+: x then 1 else 0 := by
  simp only [cylinderMass, sum_filter, pointLaw, sum_singleton]

/-- Deterministic continuation makes the matching chain optimal for every feasible budget. -/
theorem deterministic_chain (a : α) {B H : ℕ} (hB : B ≤ H) {U : Finset (Word α)}
    (hs : chain a B ⊆ U) :
    let P := pointLaw (List.replicate H a)
    gain P (chain a B) = B ∧ IsGreatest (scores P U B) (gain P (chain a B)) := by
  let P := pointLaw (List.replicate H a)
  have hm (u : Word α) (hu : u ∈ chain a B) : cylinderMass P u = 1 := by
    obtain ⟨hd, he⟩ := mem_chain.mp hu
    have hpre : u <+: List.replicate H a := List.prefix_replicate_iff.mpr
      ⟨(mem_Icc.mp hd).2.trans hB, he⟩
    simp [P, point_cylinder, hpre]
  have hg : gain P (chain a B) = B := by
    unfold gain
    rw [sum_congr rfl hm]
    simp [chain_card]
  refine ⟨hg, ⟨_, chain_ideal hs, chain_card .., rfl⟩, ?_⟩
  rintro _ ⟨S, _, hc, rfl⟩
  change gain P S ≤ gain P (chain a B)
  rw [hg]
  calc gain P S ≤ ∑ _ ∈ S, (1 : ℝ) := by
         apply sum_le_sum
         intro x _
         rw [show cylinderMass P x = _ from point_cylinder ..]
         split <;> norm_num
       _ = _ := by simp [hc]

/-- An ancestor and descendant can tie at positive mass while an offered leaf has zero mass. -/
theorem tied_and_zero_leaves :
    let P := pointLaw [true,true]
    cylinderMass P [true] = cylinderMass P [true,true] ∧
      Leaf binaryFork [false] ∧ cylinderMass P [false] = 0 ∧
      (∀ l, Leaf binaryFork l → cylinderMass P [false] ≤ cylinderMass P l) := by
  dsimp only
  have hz : cylinderMass (pointLaw [true,true]) [false] = 0 := by
    simp [point_cylinder, List.cons_prefix_cons]
  refine ⟨by simp [point_cylinder, List.cons_prefix_cons], ⟨by simp [binaryFork], ?_⟩, hz,
    fun l _ => hz ▸ cylinderMass_nonneg _ l⟩
  intro v hv hp
  exact hp.eq_of_length ((mem_fork.mp hv).symm)

omit [DecidableEq α] in
/-- If level one is empty, closure forces the entire selection to be empty. -/
theorem empty_first_level {U T : Finset (Word α)} (hT : Ideal U T) (h : level T 1 = ∅) : T = ∅ := by
  apply eq_empty_iff_forall_notMem.mpr
  intro x hx
  cases x with
  | nil => exact hT.root hx
  | cons a w =>
    have ha : [a] ∈ level T 1 := mem_filter.mpr ⟨hT.closed hx (by simp)
      (List.cons_prefix_cons.mpr ⟨rfl, List.nil_prefix⟩), rfl⟩
    simp [h] at ha

end MLResearch.MTPPrefixTree
