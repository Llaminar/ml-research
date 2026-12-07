/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Topology.MetricSpace.HausdorffDistance

/-!
# Masked tile supports and directed zonotope drift
-/

namespace MLResearch.QSAGeometricZonotopePruning

open Finset
open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Unscaled four-head support score. -/
noncomputable def score (q : Fin 4 → E) (k : E) : ℝ := ∑ i, max 0 ⟪q i,k⟫_ℝ

/-- A generator endpoint for a subset of the four heads. -/
noncomputable def vertex (q : Fin 4 → E) (A : Finset (Fin 4)) : E := ∑ i ∈ A, q i

/-- All fractional combinations of the four generators. -/
def zono (q : Fin 4 → E) : Set E :=
  {z | ∃ w : Fin 4 → ℝ, (∀ i, w i ∈ Set.Icc 0 1) ∧ z = ∑ i, w i • q i}

/-- Largest of the sixteen subset bounds. -/
noncomputable def peak (f : Finset (Fin 4) → ℝ) : ℝ := univ.sup' univ_nonempty f

/-- Directed distance from current generator endpoints to the reference zonotope. -/
noncomputable def deltaZ (q p : Fin 4 → E) : ℝ :=
  peak fun A => Metric.infDist (vertex q A) (zono p)

/-- Same-subset drift length. -/
noncomputable def delta16 (q p : Fin 4 → E) : ℝ :=
  peak fun A => dist (vertex q A) (vertex p A)

/-- Sum of independent generator drift lengths. -/
noncomputable def delta1 (q p : Fin 4 → E) : ℝ := ∑ i, ‖q i - p i‖

private theorem at_peak (f : Finset (Fin 4) → ℝ) (A : Finset (Fin 4)) : f A ≤ peak f :=
  le_sup' f (mem_univ A)

private theorem vertex_mem (p : Fin 4 → E) (A : Finset (Fin 4)) : vertex p A ∈ zono p := by
  refine ⟨fun i => if i ∈ A then 1 else 0, fun i => by by_cases hi : i ∈ A <;> simp [hi], ?_⟩
  simp [vertex, ite_smul]

private theorem score_support (p : Fin 4 → E) (z k : E) (hz : z ∈ zono p) :
    ⟪z,k⟫_ℝ ≤ score p k := by
  obtain ⟨w, hw, rfl⟩ := hz
  rw [sum_inner]
  apply sum_le_sum
  intro i _
  rw [real_inner_smul_left]
  rcases le_total 0 ⟪p i,k⟫_ℝ with hp | hp
  · rw [max_eq_right hp]
    simpa using mul_le_mul_of_nonneg_right (hw i).2 hp
  · rw [max_eq_left hp]
    exact mul_nonpos_of_nonneg_of_nonpos (hw i).1 hp

private theorem attaining (p : Fin 4 → E) (k : E) :
    ∃ A, score p k = ⟪vertex p A,k⟫_ℝ := by
  classical
  refine ⟨univ.filter fun i => 0 < ⟪p i,k⟫_ℝ, ?_⟩
  simp only [score, vertex, sum_inner, sum_filter]
  apply sum_congr rfl
  intro i _
  split <;> rename_i h
  · exact max_eq_right h.le
  · simpa using max_eq_left (le_of_not_gt h)

/-- Every key has a one-sided score increase bounded by directed distance times key norm. -/
theorem zonotope_upward (q p : Fin 4 → E) (k : E) :
    score q k - score p k ≤ deltaZ q p * ‖k‖ := by
  by_cases hk : k = 0
  · simp [hk, score]
  have hp := norm_pos_iff.mpr hk
  obtain ⟨A, ha⟩ := attaining q k
  have hs : (score q k-score p k)/‖k‖ ≤ Metric.infDist (vertex q A) (zono p) := by
    apply (Metric.le_infDist ⟨vertex p ∅, vertex_mem p ∅⟩).2
    intro z hz
    apply (div_le_iff₀ hp).2
    have h := real_inner_le_norm (vertex q A - z) k
    rw [inner_sub_left] at h
    rw [dist_eq_norm, ha]
    linarith [score_support p z k hz]
  exact (div_le_iff₀ hp).1 (hs.trans (at_peak (fun T => Metric.infDist (vertex q T) (zono p)) A))

/-- The tighter certificate weakly dominates the sixteen pairings and the headwise bound. -/
theorem drift_dominance (q p : Fin 4 → E) :
    deltaZ q p ≤ delta16 q p ∧ delta16 q p ≤ delta1 q p := by
  unfold deltaZ delta16 delta1 peak
  constructor
  · apply sup'_le
    intro A _
    exact (Metric.infDist_le_dist_of_mem (vertex_mem p A)).trans (at_peak (fun T => dist (vertex q T) (vertex p T)) A)
  · apply sup'_le
    intro A _
    rw [dist_eq_norm, vertex, vertex, ← sum_sub_distrib]
    exact (norm_sum_le ..).trans
      (sum_le_sum_of_subset_of_nonneg (subset_univ A) fun i _ _ => norm_nonneg (q i - p i))

/-- A head permutation carries every endpoint into the old zonotope, giving zero drift. -/
theorem permutation_zero (p : Fin 4 → E) (σ : Equiv.Perm (Fin 4)) :
    deltaZ (p ∘ σ) p = 0 := by
  have hm (A : Finset (Fin 4)) : vertex (p ∘ σ) A ∈ zono p := by
    have h : vertex (p ∘ σ) A = vertex p (A.map σ.toEmbedding) := by simp [vertex]
    exact h ▸ vertex_mem p _
  unfold deltaZ peak
  simp [Metric.infDist_zero_of_mem, hm]

/-- Coordinate half-widths bound directional displacement from the node center. -/
theorem box_support {d : ℕ} (u k c w : Fin d → ℝ) (hb : ∀ i, |k i-c i| ≤ w i) :
    ∑ i, u i*k i ≤ (∑ i, u i*c i) + ∑ i, |u i| * w i := by
  rw [← sum_add_distrib]
  apply sum_le_sum
  intro i _
  have h : u i*(k i-c i) ≤ |u i| * w i := (le_abs_self (u i*(k i-c i))).trans (by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left (hb i) (abs_nonneg (u i)))
  linarith

/-- Projected support plus a certified orthogonal residual bounds the key support. -/
theorem subspace_support (u uPerp c p e : E) (b r : ℝ)
    (hp : ⟪u,p⟫_ℝ ≤ b) (he : ‖e‖ ≤ r) (ho : ⟪u,e⟫_ℝ = ⟪uPerp,e⟫_ℝ) :
    ⟪u,c+p+e⟫_ℝ ≤ ⟪u,c⟫_ℝ + b + ‖uPerp‖*r := by
  simp only [inner_add_right, ho]
  linarith [real_inner_le_norm uPerp e, mul_le_mul_of_nonneg_left he (norm_nonneg uPerp)]

/-- Intersecting three certified supports always improves or matches the ball. -/
theorem support_dominance (s ball box sub : ℝ) (h₁ : s ≤ ball) (h₂ : s ≤ box) (h₃ : s ≤ sub) :
    s ≤ min ball (min box sub) ∧ min ball (min box sub) ≤ ball ∧
    (box < ball → min ball (min box sub) < ball) :=
  ⟨le_min h₁ (le_min h₂ h₃), min_le_left ..,
    fun h => lt_of_le_of_lt ((min_le_right ..).trans (min_le_left ..)) h⟩

/-- Rows left on a causal tile after testing their own score bounds. -/
noncomputable def live (rows : Finset ℕ) (upper cut : ℕ → ℝ) : Finset ℕ :=
  rows.filter fun i => cut i ≤ upper i

/-- Every visible score on a masked-off row is strictly below its certified cutoff. -/
theorem mask_sound (rows : Finset ℕ) (upper cut : ℕ → ℝ) {i : ℕ} (hi : i ∈ rows)
    (hm : i ∉ live rows upper cut) {s : ℝ} (hs : s ≤ upper i) : s < cut i := by
  exact lt_of_le_of_lt hs (lt_of_not_ge fun h => hm (mem_filter.mpr ⟨hi,h⟩))

/-- On a mixed tile a row mask strictly reduces active pairs versus retaining all rows. -/
theorem mixed_tile_work (rows : Finset ℕ) (upper cut : ℕ → ℝ) {n i j : ℕ} (hn : 0 < n)
    (hi : i ∈ rows) (hit : upper i < cut i) (hj : j ∈ live rows upper cut) :
    0 < (live rows upper cut).card*n ∧ (live rows upper cut).card*n < rows.card*n := by
  have hsub : live rows upper cut ⊂ rows := by
    refine Finset.ssubset_iff_subset_ne.mpr ⟨filter_subset .., fun he => ?_⟩
    have hx : i ∈ live rows upper cut := by rwa [he]
    exact hit.not_ge (mem_filter.mp hx).2
  exact ⟨Nat.mul_pos (card_pos.mpr ⟨j,hj⟩) hn, Nat.mul_lt_mul_of_pos_right (card_lt_card hsub) hn⟩

/-- A changed labeled endpoint witnesses strict improvement of the permutation certificate. -/
theorem permutation_strict (p : Fin 4 → E) (σ : Equiv.Perm (Fin 4)) (A : Finset (Fin 4))
    (hne : vertex (p ∘ σ) A ≠ vertex p A) :
    deltaZ (p ∘ σ) p < delta16 (p ∘ σ) p := by
  rw [permutation_zero]
  exact (dist_pos.mpr hne).trans_le
    (at_peak (fun T => dist (vertex (p ∘ σ) T) (vertex p T)) A)

/-- Feasible coefficients give a computable directed-distance upper at every current endpoint. -/
theorem feasible_drift (q p : Fin 4 → E) (w : Finset (Fin 4) → Fin 4 → ℝ) (r : ℝ)
    (hw : ∀ A i, w A i ∈ Set.Icc 0 1)
    (hr : ∀ A, dist (vertex q A) (∑ i, w A i • p i) ≤ r) : deltaZ q p ≤ r := by
  unfold deltaZ peak
  apply sup'_le
  intro A _
  have hz : (∑ i, w A i • p i) ∈ zono p := ⟨w A, hw A, rfl⟩
  exact (Metric.infDist_le_dist_of_mem hz).trans (hr A)

/-- Reusing an old native boundary pays both endpoint score errors. -/
theorem native_temporal (q p : Fin 4 → E) (k : E) (c old new eo en : ℝ) (hc : 0 ≤ c)
    (ho : |old-c*score p k| ≤ eo) (hn : |new-c*score q k| ≤ en) :
    new ≤ old+eo+c*(deltaZ q p*‖k‖)+en := by
  have h := mul_le_mul_of_nonneg_left (zonotope_upward q p k) hc
  linarith [(abs_le.mp ho).1, (abs_le.mp hn).2]

/-- A row mask may issue zero work even when max-upper versus min-cut cannot clear the tile. -/
theorem independent_cuts_example :
    live {0,1} (fun i => if i = 0 then 7 else 2) (fun i => if i = 0 then 8 else 3) = ∅ ∧
    ¬ max (7 : ℝ) 2 < min 8 3 := by
  constructor
  · ext i
    by_cases hi : i = 0 <;> simp [live, hi] <;> norm_num
  · norm_num

end MLResearch.QSAGeometricZonotopePruning
