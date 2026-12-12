/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.Real.Sqrt

/-!
# Transaction barriers, co-routing cuts and shared-label dispatch

One row gives the activation multiplicities of a transaction. For multicast the row is
one token. With grouped rows the compute maximum belongs to the whole transaction,
while each token retains its own dispatch label. All participants have equal service
prices here. The final section models the separate marginal ownership selector.
-/

namespace MLResearch.OverlayCoRoutingPhaseDualityAndBarrier

open Finset

variable {E P T k : ℕ}

/-- Expert IDs assigned to participant p. -/
def owned (o : Fin E → Fin P) (p : Fin P) : Finset (Fin E) :=
  univ.filter fun e => o e = p

/-- Total multiplicity at one participant for one transaction. -/
def load (x : Fin E → ℕ) (o : Fin E → Fin P) (p : Fin P) : ℕ :=
  ∑ e ∈ owned o p, x e

/-- The marginal histogram aggregated by owner over a window. -/
def window (n : Fin T → Fin E → ℕ) (o : Fin E → Fin P) (p : Fin P) : ℕ :=
  ∑ t, load (n t) o p

/-- The critical participant's work, zero on an empty row. -/
def peak (x : Fin E → ℕ) (o : Fin E → Fin P) : ℕ :=
  univ.sup (load x o)

/-- Sequential transactions pay a separate barrier at every step. -/
def makespan (n : Fin T → Fin E → ℕ) (o : Fin E → Fin P) : ℕ :=
  ∑ t, peak (n t) o

/-- Repartitioning experts cannot change the total row work. -/
theorem load_conservation (x : Fin E → ℕ) (o : Fin E → Fin P) :
    ∑ p, load x o p = ∑ e, x e :=
  sum_fiberwise univ o x

/-- The entire window statistic factors through one scalar per expert. -/
theorem window_from_marginals (n : Fin T → Fin E → ℕ) (o : Fin E → Fin P) (p : Fin P) :
    window n o p = ∑ e ∈ owned o p, ∑ t, n t e :=
  sum_comm

/-- Every window load is a lower bound on the sum of transaction maxima. -/
theorem window_le_makespan (n : Fin T → Fin E → ℕ) (o : Fin E → Fin P) (p : Fin P) :
    window n o p ≤ makespan n o :=
  sum_le_sum fun _ _ => le_sup (f := load _ o) (mem_univ p)

/-- Distinct expert IDs requested by one token. -/
def active (x : Fin E → ℕ) : Finset (Fin E) := univ.filter fun e => x e ≠ 0

/-- Number of destinations when each token label is sent once per consuming owner. -/
def fanout (s : Finset (Fin E)) (o : Fin E → Fin P) : ℕ := (s.image o).card

/-- A nonempty label has minimum fan-out exactly when all its experts share one owner. -/
theorem fanout_bounds_and_clustering_optimum {s : Finset (Fin E)} (hs : s.Nonempty)
    (o : Fin E → Fin P) :
    1 ≤ fanout s o ∧ fanout s o ≤ min s.card P ∧
      (fanout s o = 1 ↔ ∃ p, ∀ e ∈ s, o e = p) := by
  have h := card_pos.mpr (hs.image o)
  refine ⟨h, le_min card_image_le (by simpa [fanout] using card_le_univ (s.image o)), ?_⟩
  rw [fanout, card_eq_one]
  constructor
  · rintro ⟨p, hp⟩
    exact ⟨p, fun e he => mem_singleton.mp (hp ▸ mem_image_of_mem o he : o e ∈ {p})⟩
  · rintro ⟨p, hp⟩
    obtain ⟨e, he⟩ := hs
    refine ⟨p, Subset.antisymm (image_subset_iff.mpr fun i hi => ?_)
      (singleton_subset_iff.mpr (mem_image.mpr ⟨e, he, hp e he⟩))⟩
    exact mem_singleton.mpr (hp i hi)

/-- Full separation maximizes fan-out up to capacity. Above P, hitting every owner suffices. -/
theorem fanout_maximum_iff (s : Finset (Fin E)) (o : Fin E → Fin P) :
    fanout s o = min s.card P ↔
      if s.card ≤ P then Set.InjOn o ↑s else s.image o = univ := by
  unfold fanout
  split
  next h => rw [min_eq_left h, card_image_iff]
  next h =>
    rw [min_eq_right (le_of_not_ge h)]
    simpa using card_eq_iff_eq_univ (s.image o)

/-- Both extrema are attainable for an individual nonempty label without slot constraints. -/
theorem fanout_extrema_attained (P : ℕ) [NeZero P] {s : Finset (Fin E)} (hs : s.Nonempty) :
    ∃ c a : Fin E → Fin P, fanout s c = 1 ∧ fanout s a = min s.card P := by
  let idx := Fintype.equivFinOfCardEq (Fintype.card_coe s)
  let a : Fin E → Fin P := fun e =>
    if h : e ∈ s then ⟨(idx ⟨e, h⟩).val % P, Nat.mod_lt _ (NeZero.pos _)⟩ else 0
  refine ⟨fun _ => 0, a, (fanout_bounds_and_clustering_optimum hs _).2.2.mpr
    ⟨0, fun _ _ => rfl⟩, (fanout_maximum_iff s a).mpr ?_⟩
  split
  next h =>
    intro i hi j hj he
    have hi' : i ∈ s := hi
    have hj' : j ∈ s := hj
    have hv := congrArg Fin.val he
    simp only [a, dite_eq_left hi', dite_eq_left hj', Nat.mod_eq_of_lt
      (lt_of_lt_of_le (idx ⟨i, hi'⟩).isLt h), Nat.mod_eq_of_lt
      (lt_of_lt_of_le (idx ⟨j, hj'⟩).isLt h)] at hv
    exact congrArg Subtype.val (idx.injective (Fin.ext hv))
  next h =>
    apply univ_subset_iff.mp
    intro p _
    obtain ⟨i, hi⟩ := idx.surjective ⟨p.val, by omega⟩
    refine mem_image.mpr ⟨i.val, i.property, Fin.ext ?_⟩
    simp [a, i.property, hi, Nat.mod_eq_of_lt p.isLt]

/-- Expert (t,j) is active exactly once, in the k-clique of transaction t. -/
def clique (P k : ℕ) (t : Fin P) (e : Fin (P * k)) : ℕ :=
  if (finProdFinEquiv.symm e : Fin P × Fin k).1 = t then 1 else 0

/-- Co-locate each clique on its row index. -/
def clustered (P k : ℕ) (e : Fin (P * k)) : Fin P :=
  (finProdFinEquiv.symm e : Fin P × Fin k).1

/-- Cyclically shift column j by j, preserving the number of experts per participant. -/
def separated (hk : k ≤ P) (e : Fin (P * k)) : Fin P :=
  let z : Fin P × Fin k := finProdFinEquiv.symm e
  z.1 + Fin.castLE hk z.2

private theorem clique_load (o : Fin (P * k) → Fin P) (t p : Fin P) :
    load (clique P k t) o p =
      ∑ j : Fin k, if o (finProdFinEquiv (t, j)) = p then 1 else 0 := by
  rw [load, owned, sum_filter, ← Equiv.sum_comp (finProdFinEquiv (m := P) (n := k)),
    Fintype.sum_prod_type, sum_eq_single_of_mem t (mem_univ _)]
  · simp [clique]
  · intro i _ hi
    simp [clique, hi]

private theorem clique_active (t : Fin P) :
    active (clique P k t) =
      univ.image (fun j : Fin k => finProdFinEquiv (t, j)) := by
  apply Finset.ext
  intro e
  obtain ⟨⟨i,j⟩, rfl⟩ := (finProdFinEquiv (m := P) (n := k)).surjective e
  rw [active, mem_filter, clique, Equiv.symm_apply_apply]
  simp [eq_comm]

/-- Each row has exactly k distinct unit activations. -/
theorem clique_geometry (t : Fin P) :
    (active (clique P k t)).card = k ∧ ∀ e, clique P k t e ≤ 1 := by
  rw [clique_active, card_image_of_injective]
  · simp [clique]
    intro e
    split <;> simp
  · intro i j h
    exact congrArg Prod.snd (finProdFinEquiv.injective h)

private theorem clique_window (o : Fin (P * k) → Fin P) (p : Fin P) :
    window (clique P k) o p = (owned o p).card := by
  rw [window_from_marginals]
  simp [clique]

private theorem spread_inj (hk : k ≤ P) (t : Fin P) :
    Function.Injective (fun j : Fin k => t + Fin.castLE hk j) :=
  fun _ _ h => Fin.castLE_injective hk (add_left_cancel h)

/-- Both placements have k physical slots and k routed activations on every participant. -/
theorem clique_balance (hk : k ≤ P) (p : Fin P) :
    (owned (clustered P k) p).card = k ∧ (owned (separated hk) p).card = k ∧
    window (clique P k) (clustered P k) p = k ∧ window (clique P k) (separated hk) p = k := by
  let _ : NeZero P := ⟨(Nat.zero_lt_of_lt p.isLt).ne'⟩
  have hc : window (clique P k) (clustered P k) p = k := by
    unfold window
    simp_rw [clique_load]
    rw [sum_comm]
    simp [clustered]
  have ha : window (clique P k) (separated hk) p = k := by
    unfold window
    simp_rw [clique_load]
    rw [sum_comm]
    have one (j : Fin k) : (∑ t : Fin P, if t + Fin.castLE hk j = p then 1 else 0) = 1 := by
      simpa [-sum_boole] using! (Equiv.sum_comp (Equiv.addRight (Fin.castLE hk j))
        (fun i => if i = p then (1 : ℕ) else 0))
    simp [separated, one]
  exact ⟨(clique_window _ _).symm.trans hc, (clique_window _ _).symm.trans ha, hc, ha⟩

/-- Per-row compute and multicast costs exchange their values on the two placements. -/
theorem clique_endpoints (hk : k ≤ P) (h : 1 ≤ k) (t : Fin P) :
    peak (clique P k t) (clustered P k) = k ∧
    peak (clique P k t) (separated hk) = 1 ∧
    fanout (active (clique P k t)) (clustered P k) = 1 ∧
    fanout (active (clique P k t)) (separated hk) = k := by
  let j : Fin k := ⟨0, h⟩
  let _ : NeZero k := ⟨by omega⟩
  refine ⟨le_antisymm (Finset.sup_le ?_) ?_, le_antisymm (Finset.sup_le ?_) ?_, ?_, ?_⟩
  · intro p _
    rw [clique_load]
    simp [clustered, sum_ite_irrel]
    split <;> simp
  · apply le_trans _ (le_sup (f := load _ _) (mem_univ t))
    simp [clique_load, clustered]
  · intro p _
    rw [clique_load, sum_boole, Nat.cast_id, card_le_one]
    intro a ha b hb
    apply spread_inj hk t
    simpa [separated] using (mem_filter.mp ha).2.trans (mem_filter.mp hb).2.symm
  · apply le_trans _ (le_sup (f := load _ _) (mem_univ (t + Fin.castLE hk j)))
    rw [clique_load, sum_boole, Nat.cast_id]
    exact card_pos.mpr ⟨j, by simp [separated]⟩
  · simp [fanout, clique_active, image_image, Function.comp_def, clustered, image_const, univ_nonempty]
  · simp only [fanout, clique_active, image_image, Function.comp_def, separated,
      Equiv.symm_apply_apply]
    rw [card_image_of_injective _ (spread_inj hk t), card_univ, Fintype.card_fin]

/-- Balanced marginals hide a factor k in sequential makespan, with a positive baseline. -/
theorem marginal_blindness_exact_gap (hP : 2 ≤ P) (h : 1 ≤ k) (hk : k ≤ P) :
    ∃ c a : Fin (P * k) → Fin P,
      (∀ p, (owned c p).card = k ∧ (owned a p).card = k ∧
        window (clique P k) c p = k ∧ window (clique P k) a p = k) ∧
      makespan (clique P k) a = P ∧ 0 < makespan (clique P k) a ∧
      makespan (clique P k) c = k * makespan (clique P k) a := by
  refine ⟨clustered P k, separated hk, clique_balance hk, ?_⟩
  simp [makespan, fun t => (clique_endpoints hk h t).1,
    fun t => (clique_endpoints hk h t).2.1, mul_comm, show 0 < P by omega]


noncomputable section

/-- Additive service model for one independently dispatched label per transaction. -/
def cost (c d : ℝ) (n : Fin T → Fin E → ℕ) (o : Fin E → Fin P) : ℝ :=
  ∑ t, (c * peak (n t) o + d * fanout (active (n t)) o)

/-- Exact cost difference between the endpoints, retaining the number of barriers. -/
theorem clique_cost_gap (hk : k ≤ P) (h : 1 ≤ k) (c d : ℝ) :
    cost c d (clique P k) (clustered P k) - cost c d (clique P k) (separated hk) =
      (P : ℝ) * (k - 1 : ℝ) * (c - d) := by
  simp [cost, fun t => (clique_endpoints hk h t).1, fun t => (clique_endpoints hk h t).2.1,
    fun t => (clique_endpoints hk h t).2.2.1, fun t => (clique_endpoints hk h t).2.2.2]
  ring

/-- For k at least two the preferred endpoint changes exactly at equal unit prices. -/
theorem exact_phase_duality_crossover [NeZero P] (hk : k ≤ P) (h : 2 ≤ k) (c d : ℝ) :
    let A := cost c d (clique P k) (separated hk)
    let B := cost c d (clique P k) (clustered P k)
    (A < B ↔ d < c) ∧ (B < A ↔ c < d) ∧ (A = B ↔ d = c) := by
  dsimp only
  have h₁ : (1 : ℝ) < k := by exact_mod_cast (show 1 < k from h)
  have hp : 0 < (P : ℝ) * (k - 1 : ℝ) := mul_pos (by exact_mod_cast NeZero.pos P) (sub_pos.mpr h₁)
  have gap := clique_cost_gap hk (by omega) c d
  constructor
  · rw [← sub_pos, gap, mul_pos_iff_of_pos_left hp, sub_pos]
  constructor
  · rw [← sub_neg, gap, ← neg_pos, ← mul_neg, mul_pos_iff_of_pos_left hp, neg_pos, sub_neg]
  · rw [eq_comm, ← sub_eq_zero, gap, mul_eq_zero, or_iff_right hp.ne', sub_eq_zero, eq_comm]

end

/-- Symmetric co-routing matrix, counting multiplicities even on grouped rows. -/
def corouting (n : Fin T → Fin E → ℕ) (a b : Fin E) : ℕ :=
  ∑ t, n t a * n t b

/-- Either orientation of a pair has the same weight. -/
theorem corouting_symm (n : Fin T → Fin E → ℕ) (a b : Fin E) :
    corouting n a b = corouting n b a :=
  sum_congr rfl fun _ _ => Nat.mul_comm _ _

/-- Quadratic participant work summed over all barriers. -/
def energy (n : Fin T → Fin E → ℕ) (o : Fin E → Fin P) : ℕ :=
  ∑ t, ∑ p, load (n t) o p ^ 2

/-- Internal ordered pairs, with the diagonal excluded. -/
def internalWeight (n : Fin T → Fin E → ℕ) (o : Fin E → Fin P) : ℕ :=
  ∑ p, ∑ a ∈ owned o p, ∑ b ∈ (owned o p).erase a, corouting n a b

/-- Directed cut weight. Each separated unordered pair contributes twice. -/
def cutWeight (n : Fin T → Fin E → ℕ) (o : Fin E → Fin P) : ℕ :=
  ∑ a, ∑ b ∈ (owned o (o a))ᶜ, corouting n a b

private theorem energy_pairs (n : Fin T → Fin E → ℕ) (o : Fin E → Fin P) :
    energy n o = ∑ p, ∑ a ∈ owned o p, ∑ b ∈ owned o p, corouting n a b := by
  rw [energy, sum_comm]
  refine sum_congr rfl fun p _ => ?_
  simp only [load, sq, sum_mul]
  simp only [mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_comm

/-- The only placement-dependent summand is the off-diagonal internal weight. -/
theorem corouting_second_moment_identity (n : Fin T → Fin E → ℕ) (o : Fin E → Fin P) :
    energy n o = (∑ e, corouting n e e) + internalWeight n o := by
  rw [energy_pairs, ← sum_fiberwise univ o (fun e => corouting n e e), internalWeight,
    ← sum_add_distrib]
  refine sum_congr rfl fun p _ => ?_
  unfold owned
  rw [← sum_add_distrib]
  exact sum_congr rfl fun _ ha => (add_sum_erase _ _ ha).symm

/-- The ordered cut complements the full energy, including all self-loops. -/
theorem energy_add_cut (n : Fin T → Fin E → ℕ) (o : Fin E → Fin P) :
    energy n o + cutWeight n o = ∑ a, ∑ b, corouting n a b := by
  have h : energy n o = ∑ a, ∑ b ∈ owned o (o a), corouting n a b := by
    rw [energy_pairs, ← sum_fiberwise univ o (fun a => ∑ b ∈ owned o (o a), corouting n a b)]
    refine sum_congr rfl fun p _ => sum_congr rfl fun a ha => ?_
    rw [(mem_filter.mp ha).2]
  rw [h, cutWeight, ← sum_add_distrib]
  exact sum_congr rfl fun _ _ => sum_add_sum_compl _ _

/-- On any common feasible set, including balanced capacities, minimizing energy is Max-P-Cut. -/
theorem energy_order_iff (n : Fin T → Fin E → ℕ) (o u : Fin E → Fin P) :
    (energy n o ≤ energy n u ↔ internalWeight n o ≤ internalWeight n u) ∧
    (energy n o ≤ energy n u ↔ cutWeight n u ≤ cutWeight n o) := by
  constructor
  · rw [corouting_second_moment_identity, corouting_second_moment_identity, add_le_add_iff_left]
  · have ho := energy_add_cut n o
    have hu := energy_add_cut n u
    omega


/-- A row's energy divided by its work and its Euclidean norm bracket the barrier.
The empty row uses real division by zero, yielding zero on both sides. -/
theorem second_moment_brackets_makespan [NeZero P] (x : Fin E → ℕ) (o : Fin E → Fin P) :
    (∑ p, (load x o p : ℝ) ^ 2) / (∑ e, (x e : ℝ)) ≤ peak x o ∧
    (peak x o : ℝ) ≤ Real.sqrt (∑ p, (load x o p : ℝ) ^ 2) := by
  have h : (∑ e, (x e : ℝ)) = ∑ p, (load x o p : ℝ) := by
    exact_mod_cast (load_conservation x o).symm
  rw [h]
  constructor
  · rcases (show 0 ≤ ∑ p, (load x o p : ℝ) by positivity).eq_or_lt with h0 | h0
    · rw [← h0, div_zero]
      positivity
    rw [div_le_iff₀ h0, mul_sum]
    refine sum_le_sum fun p _ => ?_
    rw [sq]
    apply mul_le_mul_of_nonneg_right _ (by positivity)
    exact_mod_cast (le_sup (f := load x o) (mem_univ p))
  · obtain ⟨p, hp, he⟩ := exists_mem_eq_sup univ univ_nonempty (load x o)
    apply Real.le_sqrt_of_sq_le
    rw [peak, he]
    exact single_le_sum (f := fun i => (load x o i : ℝ) ^ 2) (fun _ _ => sq_nonneg _) hp

noncomputable section

/-- Mean participant work for this row. -/
def meanLoad (x : Fin E → ℕ) (o : Fin E → Fin P) : ℝ :=
  (∑ p, (load x o p : ℝ)) / P

/-- Population variance across participants, including idle owners. -/
def variance (x : Fin E → ℕ) (o : Fin E → Fin P) : ℝ :=
  (∑ p, ((load x o p : ℝ) - meanLoad x o) ^ 2) / P

/-- The peak dominates the mean, with equality exactly for equal loads. -/
theorem mean_le_peak_iff_balanced [NeZero P] (x : Fin E → ℕ) (o : Fin E → Fin P) :
    meanLoad x o ≤ peak x o ∧
    (meanLoad x o = peak x o ↔ ∀ p q, load x o p = load x o q) := by
  have hp : (0 : ℝ) < P := by exact_mod_cast NeZero.pos P
  have hle (p : Fin P) (_ : p ∈ univ) : (load x o p : ℝ) ≤ peak x o := by
    exact_mod_cast (le_sup (f := load x o) (mem_univ p))
  have hsum : (peak x o : ℝ) * P = ∑ _ : Fin P, (peak x o : ℝ) := by simp [mul_comm]
  rw [meanLoad, div_le_iff₀ hp, div_eq_iff hp.ne', hsum]
  refine ⟨sum_le_sum hle, ?_⟩
  rw [sum_eq_sum_iff_of_le hle]
  constructor
  · intro h p q
    exact_mod_cast (h p (mem_univ p)).trans (h q (mem_univ q)).symm
  · intro h p _
    obtain ⟨q, _, he⟩ := exists_mem_eq_sup univ univ_nonempty (load x o)
    rw [peak, he, h p q]

/-- Vanishing variance is equivalent to attaining the mean lower bound. -/
theorem variance_zero_iff [NeZero P] (x : Fin E → ℕ) (o : Fin E → Fin P) :
    variance x o = 0 ↔ meanLoad x o = peak x o := by
  have hp : (P : ℝ) ≠ 0 := by exact_mod_cast NeZero.ne P
  rw [variance, div_eq_zero_iff, or_iff_left hp,
    sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)]
  simp only [sq_eq_zero_iff, sub_eq_zero, mem_univ, forall_true_left]
  constructor
  · intro h
    obtain ⟨p, _, he⟩ := exists_mem_eq_sup univ univ_nonempty (load x o)
    rw [peak, he, h p]
  · intro h p
    obtain ⟨q, _, he⟩ := exists_mem_eq_sup univ univ_nonempty (load x o)
    rw [h, peak, he, (mean_le_peak_iff_balanced x o).2.mp h p q]

end

/-- A zero internal edge forbids both endpoints from firing together in any row. -/
theorem corouting_zero_iff (n : Fin T → Fin E → ℕ) (a b : Fin E) :
    corouting n a b = 0 ↔ ∀ t, n t a = 0 ∨ n t b = 0 := by
  simp [corouting, sum_eq_zero_iff, mul_eq_zero]

/-- With binary routes and zero internal co-routing every barrier is globally minimal,
even compared with placements unconstrained by capacity. Empty rows are allowed. -/
theorem zero_internal_optimal (n : Fin T → Fin E → ℕ) (o : Fin E → Fin P)
    (binary : ∀ t e, n t e ≤ 1)
    (zero : ∀ a b, a ≠ b → o a = o b → corouting n a b = 0)
    (u : Fin E → Fin P) (t : Fin T) :
    peak (n t) o ≤ min 1 (peak (n t) u) := by
  apply Finset.sup_le
  intro p _
  by_cases h : ∃ a ∈ owned o p, n t a ≠ 0
  · obtain ⟨a, ha, hn⟩ := h
    have hu : a ∈ owned u (u a) := mem_filter.mpr ⟨mem_univ _, rfl⟩
    rw [load, sum_eq_single_of_mem a ha]
    · refine le_min (binary t a) ?_
      exact le_trans (single_le_sum (f := n t) (fun _ _ => Nat.zero_le _) hu)
        (le_sup (f := load (n t) u) (mem_univ _))
    · intro b hb hba
      have he := (mem_filter.mp hb).2.trans (mem_filter.mp ha).2.symm
      exact ((corouting_zero_iff n b a).mp (zero b a hba he) t).resolve_right hn
  · push Not at h
    rw [load, sum_eq_zero h]
    exact Nat.zero_le _

/-- Summing the pointwise optima gives the optimal sequential makespan. -/
theorem zero_internal_makespan (n : Fin T → Fin E → ℕ) (o : Fin E → Fin P)
    (binary : ∀ t e, n t e ≤ 1)
    (zero : ∀ a b, a ≠ b → o a = o b → corouting n a b = 0)
    (u : Fin E → Fin P) :
    makespan n o ≤ makespan n u :=
  sum_le_sum fun t _ => (zero_internal_optimal n o binary zero u t).trans (min_le_right _ _)


/-- An exchange permutes IDs and preserves every owner's slot count. -/
theorem swap_preserves_capacity (o : Fin E → Fin P) (a b : Fin E) (p : Fin P) :
    (owned (o ∘ Equiv.swap a b) p).card = (owned o p).card := by
  have h := Equiv.sum_comp (Equiv.swap a b) (fun e => if o e = p then (1 : ℕ) else 0)
  simpa [owned, Function.comp_def, sum_boole] using h

private def blockWeight (n : Fin T → Fin E → ℕ) (s : Finset (Fin E)) : ℕ :=
  ∑ i ∈ s, ∑ j ∈ s, corouting n i j

private theorem block_insert (n : Fin T → Fin E → ℕ) (a : Fin E) (s : Finset (Fin E))
    (ha : a ∉ s) :
    blockWeight n (insert a s) =
      corouting n a a + 2 * (∑ e ∈ s, corouting n a e) + blockWeight n s := by
  unfold blockWeight
  simp only [sum_insert ha, sum_add_distrib]
  rw [show (∑ i ∈ s, corouting n i a) = ∑ i ∈ s, corouting n a i from
    sum_congr rfl fun _ _ => corouting_symm _ _ _]
  ring

private theorem exchanged_block (o : Fin E → Fin P) {a b : Fin E} (h : o a ≠ o b) :
    owned (o ∘ Equiv.swap a b) (o a) = insert b ((owned o (o a)).erase a) := by
  have hab : a ≠ b := fun e => h (congrArg o e)
  ext e
  by_cases ea : e = a
  · simp [ea, owned, hab, h.symm]
  by_cases eb : e = b
  · simp [eb, owned]
  simp [owned, Equiv.swap_apply_of_ne_of_ne ea eb, ea, eb]

private theorem endpoint_change (n : Fin T → Fin E → ℕ) (o : Fin E → Fin P)
    {a b : Fin E} (h : o a ≠ o b) :
    let s := (owned o (o a)).erase a
    (blockWeight n (owned (o ∘ Equiv.swap a b) (o a)) : ℤ) -
      blockWeight n (owned o (o a)) =
    (corouting n b b : ℤ) - corouting n a a +
      2 * ((∑ e ∈ s, (corouting n b e : ℤ)) - ∑ e ∈ s, (corouting n a e : ℤ)) := by
  dsimp only
  have ha : a ∈ owned o (o a) := by simp [owned]
  have hb : b ∉ (owned o (o a)).erase a := by simp [owned, h.symm]
  have old := block_insert n a _ (notMem_erase a (owned o (o a)))
  rw [insert_erase ha] at old
  rw [exchanged_block o h, block_insert n b _ hb, old]
  push_cast
  ring

private theorem sum_two_changes (f : Fin P → ℤ) (p q : Fin P) (hpq : p ≠ q)
    (hz : ∀ i, i ≠ p → i ≠ q → f i = 0) :
    ∑ i, f i = f p + f q := by
  rw [← add_sum_erase _ f (mem_univ p),
    sum_eq_single_of_mem q (mem_erase.mpr ⟨hpq.symm, mem_univ _⟩)]
  exact fun i hi => hz i (mem_erase.mp hi).1

/-- Signed new-minus-old energy. Only the two incident co-routing rows are needed.
The exchanged pair itself stays separated and both diagonal terms cancel. -/
theorem corouting_swap_delta_exact (n : Fin T → Fin E → ℕ) (o : Fin E → Fin P)
    (a b : Fin E) (h : o a ≠ o b) :
    let A := (owned o (o a)).erase a
    let B := (owned o (o b)).erase b
    (energy n (o ∘ Equiv.swap a b) : ℤ) - energy n o =
      2 * ((∑ e ∈ B, (corouting n a e : ℤ)) + (∑ e ∈ A, (corouting n b e : ℤ)) -
        (∑ e ∈ A, (corouting n a e : ℤ)) - ∑ e ∈ B, (corouting n b e : ℤ)) := by
  dsimp only
  have expand (u : Fin E → Fin P) :
      (energy n u : ℤ) = ∑ p, (blockWeight n (owned u p) : ℤ) := by
    rw [energy_pairs, Nat.cast_sum]
    rfl
  rw [expand, expand, ← sum_sub_distrib, sum_two_changes _ _ _ h, endpoint_change n o h,
    Equiv.swap_comm a b, endpoint_change n o h.symm]
  · ring
  · intro i ha hb
    have eq : owned (o ∘ Equiv.swap a b) i = owned o i := by
      ext e
      by_cases ea : e = a
      · simp [owned, ea, ha.symm, hb.symm]
      by_cases eb : e = b
      · simp [owned, eb, ha.symm, hb.symm]
      simp [owned, Equiv.swap_apply_of_ne_of_ne ea eb]
    rw [eq, sub_self]


/-! ## Marginal exchanges

The selector sees a rectangular table of expert counts, indexed by owner then slot.
A slot is a payload position, so an exchange never changes the number of resident IDs.
Threshold comparisons use unbounded integers and assume valid input and no overflow.
-/

/-- One aggregate per participant in a fixed-capacity placement. -/
def totals (w : Fin P → Fin k → ℕ) (p : Fin P) : ℕ := ∑ i, w p i

/-- First maximum and first minimum, matching strict comparisons in the ascending scan. -/
def FirstExtrema (v : Fin P → ℕ) (p q : Fin P) : Prop :=
  ∀ r, v r ≤ v p ∧ v q ≤ v r ∧ (v r = v p → p ≤ r) ∧ (v r = v q → q ≤ r)

/-- Window loads after exchanging the specified heavy and light slots. -/
def exchanged (w : Fin P → Fin k → ℕ) (p q : Fin P) (i j : Fin k) (r : Fin P) : ℕ :=
  if r = p then totals w p - w p i + w q j
  else if r = q then totals w q - w q j + w p i
  else totals w r

/-- Ratio improvement including the zero-minimum branch and the per-mille floor. -/
def RatioImproves (hi lo hi' lo' gain : ℕ) : Prop :=
  if lo = 0 then 0 < lo' ∨ hi' < hi
  else 0 < hi ∧ 0 < lo' ∧
    if gain = 0 then hi' * lo < hi * lo'
    else hi' * lo * 1000 ≤ hi * lo' * (1000 - gain)

/-- Candidate admission for valid arrays. The evidence covers the whole routed layer.
The slot predicate includes both departure checks and any active capacity checks. -/
def SwapAllowed [NeZero P] (w : Fin P → Fin k → ℕ) (p q : Fin P) (i j : Fin k)
    (routed minimum threshold gain : ℕ) (slotsOK : Prop) : Prop :=
  let v := totals w
  let u := exchanged w p q i j
  FirstExtrema v p q ∧ p ≠ q ∧ minimum ≤ routed ∧ 0 < v p ∧
    (v q = 0 ∨ v q * threshold ≤ v p * 1000) ∧ slotsOK ∧ w q j < w p i ∧
    RatioImproves (v p) (v q) (univ.sup u) (univ.inf' univ_nonempty u) gain

/-- With positive old minimum every accepted ratio is strictly better, at any floor. -/
theorem finite_ratio_strict {hi lo hi' lo' gain : ℕ} (hl : 0 < lo)
    (h : RatioImproves hi lo hi' lo' gain) :
    0 < lo' ∧ hi' * lo < hi * lo' := by
  rw [RatioImproves, ite_eq_right hl.ne'] at h
  refine ⟨h.2.1, ?_⟩
  split at h
  · exact h.2.2
  next hg =>
    have hlt := Nat.mul_lt_mul_of_pos_left (show 1000 - gain < 1000 by omega)
      (Nat.mul_pos h.1 h.2.1)
    exact Nat.lt_of_mul_lt_mul_right (h.2.2.trans_lt hlt)

/-- Ties select the same ID at both ends, so no payload choice can pass. -/
theorem balanced_no_swap [NeZero P] (w : Fin P → Fin k → ℕ)
    (flat : ∀ p q, totals w p = totals w q) (p q : Fin P) (i j : Fin k)
    (routed minimum threshold gain : ℕ) (slotsOK : Prop) :
    ¬SwapAllowed w p q i j routed minimum threshold gain slotsOK := by
  intro h
  exact h.2.1 (le_antisymm ((h.1 q).2.2.1 (flat q p)) ((h.1 p).2.2.2 (flat p q)))

/-- Rotate the first slot along p to q to r to p, leaving all other slots fixed. -/
def rotateFirst (w : Fin P → Fin 2 → ℕ) (p q r x : Fin P) (j : Fin 2) : ℕ :=
  if j = 0 then w (((Equiv.swap p r).trans (Equiv.swap p q)) x) j else w x j

/-- Every slot column is permuted, preserving the multiset of payloads with multiplicity. -/
theorem rotation_preserves_payloads (w : Fin P → Fin 2 → ℕ) (p q r : Fin P)
    (j : Fin 2) (f : ℕ → ℕ) :
    ∑ x, f (rotateFirst w p q r x j) = ∑ x, f (w x j) := by
  by_cases h : j = 0
  · simp only [rotateFirst, ite_eq_left h]
    exact Equiv.sum_comp _ (fun x => f (w x j))
  · simp [rotateFirst, h]

/-- With distinct participants the three incoming payloads have the claimed sources. -/
theorem rotation_direction (w : Fin P → Fin 2 → ℕ) {p q r : Fin P}
    (hpq : p ≠ q) (hqr : q ≠ r) (hrp : r ≠ p) :
    rotateFirst w p q r q 0 = w p 0 ∧ rotateFirst w p q r r 0 = w q 0 ∧
      rotateFirst w p q r p 0 = w r 0 := by
  simp [rotateFirst, Equiv.swap_apply_of_ne_of_ne hpq.symm hqr,
    Equiv.swap_apply_of_ne_of_ne hrp hqr.symm]

/-- Every endpoint exchange leaves both extrema unchanged. The rotation lowers
the maximum, spread and positive-denominator ratio simultaneously. -/
def CycleEscape [NeZero P] (w : Fin P → Fin 2 → ℕ) (p q r : Fin P) : Prop :=
  let v := totals w
  let u := totals (rotateFirst w p q r)
  let hi := univ.sup u
  let lo := univ.inf' univ_nonempty u
  FirstExtrema v p r ∧ p ≠ q ∧ q ≠ r ∧ r ≠ p ∧ 0 < v r ∧
    (∃ i j, w r j < w p i) ∧
    (∀ i j, univ.sup (exchanged w p r i j) = v p ∧
      univ.inf' univ_nonempty (exchanged w p r i j) = v r) ∧
    0 < lo ∧ hi < v p ∧ hi - lo < v p - v r ∧ hi * v r < v p * lo

/-- The obstruction persists with sufficient evidence, free slots and zero policy floors. -/
theorem cycle_escape_blocks_swaps [NeZero P] {w : Fin P → Fin 2 → ℕ} {p q r : Fin P}
    (h : CycleEscape w p q r) (i j : Fin 2) (routed minimum threshold gain : ℕ)
    (slotsOK : Prop) : ¬SwapAllowed w p r i j routed minimum threshold gain slotsOK := by
  intro ha
  obtain ⟨_, _, _, _, hmin, _, he, _⟩ := h
  have hs := (finite_ratio_strict hmin ha.2.2.2.2.2.2.2).2
  rw [(he i j).1, (he i j).2] at hs
  exact lt_irrefl _ hs

/-- Three participants go from (8,6,5) to (5,7,7). A fourth participant at 6
does not change the obstruction. The neighborhood here is the selected extrema only. -/
theorem two_swap_local_optimum_three_cycle_escapes :
    CycleEscape ![![4,4], ![3,3], ![1,4]] 0 1 2 ∧
    CycleEscape ![![4,4], ![3,3], ![1,4], ![3,3]] 0 1 2 := by
  unfold CycleEscape FirstExtrema
  decide

end MLResearch.OverlayCoRoutingPhaseDualityAndBarrier
