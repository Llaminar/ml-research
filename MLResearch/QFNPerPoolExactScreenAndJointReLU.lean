/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.QSACertifiedQuantizedIndex
import Mathlib.Analysis.InnerProductSpace.PiL2

/-! # Per-pool index screening for four ReLU heads -/

namespace MLResearch.QFNPerPoolExactScreenAndJointReLU

open Finset
open scoped InnerProductSpace
open QSACertifiedQuantizedIndex (gpuProgram gpu_program_enclosure)

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Expanding on the true query and reconstructed key has no mixed residual term. -/
theorem bilinear_true_query (q k u v : E) :
    |⟪q,k⟫_ℝ - ⟪u,v⟫_ℝ| ≤ ‖q‖ * ‖k-v‖ + ‖q-u‖ * ‖v‖ := by
  rw [show ⟪q,k⟫_ℝ - ⟪u,v⟫_ℝ = ⟪q,k-v⟫_ℝ + ⟪q-u,v⟫_ℝ by
    rw [inner_sub_right, inner_sub_left]; ring]
  exact (abs_add_le ..).trans (add_le_add (abs_real_inner_le_norm ..) (abs_real_inner_le_norm ..))

/-- The other expansion may be the tighter one. -/
theorem bilinear_true_key (q k u v : E) :
    |⟪q,k⟫_ℝ - ⟪u,v⟫_ℝ| ≤ ‖u‖ * ‖k-v‖ + ‖q-u‖ * ‖k‖ := by
  rw [show ⟪q,k⟫_ℝ - ⟪u,v⟫_ℝ = ⟪u,k-v⟫_ℝ + ⟪q-u,k⟫_ℝ by
    rw [inner_sub_right, inner_sub_left]; ring]
  exact (abs_add_le ..).trans (add_le_add (abs_real_inner_le_norm ..) (abs_real_inner_le_norm ..))

omit [InnerProductSpace ℝ E] in
/-- Charging the cross term on top of a mixed-endpoint cap is strictly wasteful.
Against the proxy-centered three-term cap the triangle comparison can be an equality. -/
theorem redundant_cross_term (u v : E) {e f : E} (he : e ≠ 0) (hf : f ≠ 0) :
    let b := ‖u+e‖*‖f‖ + ‖e‖*‖v‖
    b < b + ‖e‖*‖f‖ ∧ b ≤ ‖u‖*‖f‖ + ‖e‖*‖v‖ + ‖e‖*‖f‖ := by
  dsimp only
  constructor
  · exact lt_add_of_pos_right _ (mul_pos (norm_pos_iff.mpr he) (norm_pos_iff.mpr hf))
  · linarith [mul_le_mul_of_nonneg_right (norm_add_le u e) (norm_nonneg f)]

/-- Every partial dot obeys the same limit, including the full signed-byte alphabet. -/
theorem int32_partial_dots (q k : Fin 128 → ℤ) (s : Finset (Fin 128)) (m : ℤ)
    (hq : ∀ i, |q i| ≤ m) (hk : ∀ i, |k i| ≤ m) :
    |∑ i ∈ s, q i * k i| ≤ 128*m*m ∧
    (128*127*127 : ℤ) = 2064512 ∧ (128*128*128 : ℤ) < 2^31 := by
  refine ⟨?_, by norm_num, by norm_num⟩
  calc
    _ ≤ ∑ i ∈ s, |q i * k i| := abs_sum_le_sum_abs ..
    _ ≤ ∑ _i ∈ s, m*m := sum_le_sum fun i _ => by
      rw [abs_mul]; exact mul_le_mul (hq i) (hk i) (abs_nonneg _) ((abs_nonneg _).trans (hq i))
    _ ≤ 128*m*m := by
      have h : (s.card : ℤ) ≤ 128 := by exact_mod_cast (card_le_univ s)
      simpa [mul_assoc] using mul_le_mul_of_nonneg_right h (mul_self_nonneg m)

/-- Dequantizing an exact integer dot once equals summing real scaled products. -/
theorem integer_dot_scales (a b : ℝ) (q k : Fin 128 → ℤ) :
    (∑ i, (a * q i) * (b * k i)) = a*b*(∑ i, q i*k i : ℤ) := by
  push_cast
  rw [mul_sum]
  exact sum_congr rfl fun _ _ => by ring

/-- Least-squares scale for a single stored direction. -/
noncomputable def fit (k v : E) : ℝ := ⟪k,v⟫_ℝ / ‖v‖^2

/-- Projection leaves a perpendicular residual. -/
theorem fit_orthogonal (k v : E) (hv : v ≠ 0) : ⟪k - fit k v • v,v⟫_ℝ = 0 := by
  rw [inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq, fit]
  field_simp [norm_ne_zero_iff.mpr hv]
  ring

/-- Exact excess MSE certifies uniqueness for a nonzero proxy. -/
theorem fit_minimum (k v : E) (hv : v ≠ 0) (a : ℝ) :
    ‖k-a • v‖^2 = ‖k-fit k v • v‖^2 + (a-fit k v)^2 * ‖v‖^2 ∧
    ‖k-fit k v • v‖^2 ≤ ‖k-a • v‖^2 ∧
    (a ≠ fit k v → ‖k-fit k v • v‖^2 < ‖k-a • v‖^2) := by
  have e : ‖k-a • v‖^2 = ‖k-fit k v • v‖^2 + (a-fit k v)^2 * ‖v‖^2 := by
    have eqn : k-a • v = (k-fit k v • v) - (a-fit k v) • v := by rw [sub_smul]; abel
    rw [eqn, norm_sub_sq_real, real_inner_smul_right, fit_orthogonal k v hv,
      norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
    ring
  refine ⟨e, by rw [e]; exact le_add_of_nonneg_right (by positivity), fun h => ?_⟩
  rw [e]
  exact lt_add_of_pos_right _ (mul_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr h))
    (sq_pos_of_ne_zero (norm_ne_zero_iff.mpr hv)))

/-- Indexer head subset. -/
abbrev Mask := Finset (Fin 4)
/-- One prepared QFN index vector. -/
abbrev Vec := EuclideanSpace ℝ (Fin 128)

/-- Maximum over the sixteen subsets, including the empty mask. -/
noncomputable def best (f : Mask → ℝ) : ℝ := univ.sup' univ_nonempty f

private theorem best_mono {f g : Mask → ℝ} (h : ∀ s, f s ≤ g s) : best f ≤ best g :=
  sup'_le _ _ fun s _ => (h s).trans (le_sup' g (mem_univ s))

private theorem best_const_le {f : Mask → ℝ} {b : ℝ} (h : ∀ s, f s ≤ b) : best f ≤ b :=
  sup'_le _ _ fun s _ => h s

/-- The positive-head mask attains the subset maximum. -/
theorem relu_subset_max (a : Fin 4 → ℝ) :
    (∑ h, max 0 (a h)) = best (fun s => ∑ h ∈ s, a h) := by
  classical
  obtain ⟨s, _, he, hle⟩ := QSACertifiedQuantizedIndex.sign_filtered_max a a a
    (fun _ => le_rfl) (fun _ => le_rfl)
  have iden (t : Mask) : QSACertifiedQuantizedIndex.subsetDot t a = ∑ i ∈ t, a i := by
    simp [QSACertifiedQuantizedIndex.subsetDot]
  apply le_antisymm
  · change QSACertifiedQuantizedIndex.reluSum a ≤ _
    rw [← he, iden]
    exact le_sup' (fun t : Mask => ∑ i ∈ t, a i) (mem_univ s)
  · exact best_const_le fun t => (iden t).symm.le.trans (hle t)

/-- Intersection of the L2 ball and half-step coordinate certificates. -/
noncomputable def cap (v e : Vec) (half : ℝ) : ℝ :=
  min (‖v‖ * ‖e‖) (half * ∑ j, |v j|)

/-- Both radius certificates apply to the same residual. -/
theorem dot_cap (v e : Vec) (half : ℝ) (h : ∀ j, |e j| ≤ half) :
    |⟪v,e⟫_ℝ| ≤ cap v e half := by
  apply le_min (abs_real_inner_le_norm ..)
  rw [PiLp.inner_apply, mul_sum]
  apply (abs_sum_le_sum_abs ..).trans
  apply sum_le_sum
  intro j _
  simpa [Real.inner_apply, abs_mul] using mul_le_mul_of_nonneg_right (h j) (abs_nonneg (v j))

/-- One key residual serves the whole subset, at its summed query. -/
theorem joint_error (q : Fin 4 → Vec) (s : Mask) (k v : Vec) (half : ℝ)
    (h : ∀ j, |(k-v) j| ≤ half) :
    let x := ∑ i ∈ s, q i
    |(∑ i ∈ s, ⟪q i,k⟫_ℝ) - ∑ i ∈ s, ⟪q i,v⟫_ℝ| ≤ cap x (k-v) half ∧
      ∀ u : Fin 4 → Vec, let y := ∑ i ∈ s, u i
        |(∑ i ∈ s, ⟪q i,k⟫_ℝ) - ∑ i ∈ s, ⟪u i,v⟫_ℝ| ≤
          min (cap x (k-v) half + ‖x-y‖*‖v‖) (cap y (k-v) half + ‖x-y‖*‖k‖) := by
  intro x
  constructor
  · rw [← sum_inner, ← sum_inner, ← inner_sub_right]
    exact dot_cap _ _ _ h
  · intro u y
    rw [← sum_inner, ← sum_inner]
    change |⟪x,k⟫_ℝ - ⟪y,v⟫_ℝ| ≤ _
    apply le_min
    · rw [show ⟪x,k⟫_ℝ - ⟪y,v⟫_ℝ = ⟪x,k-v⟫_ℝ + ⟪x-y,v⟫_ℝ by
        rw [inner_sub_right, inner_sub_left]; ring]
      exact (abs_add_le ..).trans (add_le_add (dot_cap _ _ _ h) (abs_real_inner_le_norm ..))
    · rw [show ⟪x,k⟫_ℝ - ⟪y,v⟫_ℝ = ⟪y,k-v⟫_ℝ + ⟪x-y,k⟫_ℝ by
        rw [inner_sub_right, inner_sub_left]; ring]
      exact (abs_add_le ..).trans (add_le_add (dot_cap _ _ _ h) (abs_real_inner_le_norm ..))

/-- Each side maximizes its own subset objective. -/
theorem joint_envelope (q : Fin 4 → Vec) (k v : Vec) (half : ℝ)
    (h : ∀ j, |(k-v) j| ≤ half) :
    let c := fun s : Mask => ∑ i ∈ s, ⟪q i,v⟫_ℝ
    let r := fun s : Mask => cap (∑ i ∈ s, q i) (k-v) half
    let score := ∑ i, max 0 ⟪q i,k⟫_ℝ
    ∀ scale : ℝ, 0 ≤ scale →
      scale * best (fun s => c s-r s) ≤ scale * score ∧
      scale * score ≤ scale * best (fun s => c s+r s) := by
  dsimp only
  intro scale hscale
  rw [relu_subset_max]
  constructor <;> apply mul_le_mul_of_nonneg_left _ hscale <;> apply best_mono <;> intro s <;>
    have hb := abs_le.mp (joint_error q s k v half h).1 <;> linarith [hb.1, hb.2]

omit [InnerProductSpace ℝ E] in
/-- Summing the query before taking its norm can only reduce this radius. -/
theorem subset_triangle (q : Fin 4 → E) (s : Mask) : ‖∑ i ∈ s, q i‖ ≤ ∑ i ∈ s, ‖q i‖ :=
  norm_sum_le ..

/-- The joint upper envelope is bounded by independent L2 head supports. -/
theorem joint_dominates (q : Fin 4 → Vec) (v e : Vec) (half : ℝ) :
    best (fun s => (∑ i ∈ s, ⟪q i,v⟫_ℝ) + cap (∑ i ∈ s, q i) e half) ≤
      ∑ i, max 0 (⟪q i,v⟫_ℝ + ‖q i‖*‖e‖) := by
  rw [relu_subset_max]
  apply best_mono
  intro s
  rw [sum_add_distrib, ← sum_mul]
  exact add_le_add_right ((min_le_left ..).trans
    (mul_le_mul_of_nonneg_right (subset_triangle q s) (norm_nonneg e))) _

/-- Orthogonal equal-norm heads give a square-root cardinality radius on every mask. -/
theorem orthogonal_subset (q : Fin 4 → E) (n : ℝ) (hn : ∀ i, ‖q i‖ = n)
    (ho : ∀ i j, i ≠ j → ⟪q i,q j⟫_ℝ = 0) (s : Mask) :
    ‖∑ i ∈ s, q i‖^2 = s.card*n^2 := by
  rw [← real_inner_self_eq_norm_sq, sum_inner]
  calc
    _ = ∑ _i ∈ s, n^2 := by
      apply sum_congr rfl
      intro i hi
      rw [inner_sum, sum_eq_single_of_mem i hi (fun j _ hj => ho i j hj.symm),
        real_inner_self_eq_norm_sq, hn]
    _ = _ := by simp

/-- On the full mask the independent radius coefficient is exactly twice the joint one. -/
theorem orthogonal_four (q : Fin 4 → E) (n : ℝ) (hn : ∀ i, ‖q i‖ = n)
    (ho : ∀ i j, i ≠ j → ⟪q i,q j⟫_ℝ = 0) :
    ‖∑ i, q i‖ = 2*n ∧ (∑ i, ‖q i‖) = 4*n := by
  have h := orthogonal_subset q n hn ho univ
  simp at h
  have nn := (hn 0) ▸ norm_nonneg (q 0)
  exact ⟨by nlinarith [norm_nonneg (∑ i, q i)], by simp [hn]⟩

/-- Identical heads at zero proxy attain the independent bound whenever the full-mask
coordinate branch is slack (for example, take the same unit coordinate for v and e). -/
theorem collinear_four (v e : Vec) (half : ℝ)
    (slack : ‖∑ _ : Fin 4, v‖*‖e‖ ≤ half*∑ j, |(∑ _ : Fin 4, v) j|) :
    best (fun s => cap (∑ _ ∈ s, v) e half) = 4*‖v‖*‖e‖ := by
  have upper := joint_dominates (fun _ => v) 0 e half
  have lower := le_sup' (fun s : Mask => cap (∑ _ ∈ s, v) e half) (mem_univ (univ : Mask))
  have full : ‖∑ _ : Fin 4, v‖ = 4*‖v‖ := by simp [← Nat.cast_smul_eq_nsmul ℝ, norm_smul]
  change cap (∑ _ : Fin 4, v) e half ≤ best _ at lower
  rw [cap, min_eq_left slack, full] at lower
  refine le_antisymm ?_ lower
  simpa [max_eq_right (mul_nonneg (norm_nonneg v) (norm_nonneg e)), mul_assoc] using upper

/-- A dead head may be erased if its individual radius bounds the joint cap increment. -/
theorem erase_dead (a : Fin 4 → ℝ) (r : Mask → ℝ) (s : Mask) (i : Fin 4) (hi : i ∈ s)
    (d : ℝ) (hd : a i+d ≤ 0) (hr : r s ≤ r (s.erase i)+d) :
    (∑ h ∈ s, a h) + r s ≤ (∑ h ∈ s.erase i, a h) + r (s.erase i) := by
  linarith [sum_erase_add s a hi]

/-- Pruning preserves the maximum when each deletion is non-increasing in reverse.
Only the active powerset needs evaluation. -/
theorem active_masks (f : Mask → ℝ) (a : Mask)
    (h : ∀ s i, i ∈ s → i ∉ a → f s ≤ f (s.erase i)) :
    best f = a.powerset.sup' ⟨∅, mem_powerset.mpr (empty_subset _)⟩ f ∧
      a.powerset.card = 2^a.card := by
  have bound (s : Mask) : f s ≤ a.powerset.sup' ⟨∅, mem_powerset.mpr (empty_subset _)⟩ f := by
    induction s using Finset.strongInductionOn with | _ s ih =>
    by_cases hs : s ⊆ a
    · exact le_sup' f (mem_powerset.mpr hs)
    · obtain ⟨i, hi, ha⟩ := not_subset.mp hs
      exact (h s i hi ha).trans (ih _ (erase_ssubset hi))
  exact ⟨le_antisymm (best_const_le bound) (sup'_le _ _ fun s _ => le_sup' f (mem_univ s)), card_powerset _⟩

/-- A common increment bound for both branches permits exact dead-head erasure
even if the minimizing branch changes after deletion. -/
theorem cap_erase_increment (q : Fin 4 → Vec) (s : Mask) (i : Fin 4) (hi : i ∈ s)
    (e : Vec) (half : ℝ) (hh : 0 ≤ half) :
    cap (∑ j ∈ s, q j) e half ≤ cap (∑ j ∈ s.erase i, q j) e half +
      max (‖q i‖*‖e‖) (half*∑ j, |q i j|) := by
  let v := ∑ j ∈ s.erase i, q j
  change cap (∑ j ∈ s, q j) e half ≤ cap v e half + _
  rw [← sum_erase_add s q hi]
  change cap (v+q i) e half ≤ cap v e half + _
  unfold cap
  rw [← min_add_add_right]
  apply le_min
  · apply (min_le_left ..).trans
    apply le_trans (mul_le_mul_of_nonneg_right (norm_add_le ..) (norm_nonneg e))
    rw [add_mul]
    exact add_le_add_right (le_max_left ..) _
  · apply (min_le_right ..).trans
    have h : (∑ j, |(v+q i) j|) ≤ (∑ j, |v j|) + ∑ j, |q i j| := by
      rw [← sum_add_distrib]
      exact sum_le_sum fun j _ => abs_add_le (v j) (q i j)
    apply (mul_le_mul_of_nonneg_left h hh).trans
    rw [mul_add]
    exact add_le_add_right (le_max_right ..) _

/-- Widen the real interval with the depth-14 native schedule's absolute error budget. -/
theorem gamma14_band (R : ℝ → ℝ) (p : ℕ → ℕ → ℝ) (c l u : ℝ) (hc : 0 ≤ c)
    (hr : ∀ z, |R z-z| ≤ ((2:ℝ)⁻¹^24)*|z|)
    (hl : l ≤ (gpuProgram R p c).ideal) (hu : (gpuProgram R p c).ideal ≤ u) :
    let x := gpuProgram R p c
    let margin := (14*((2:ℝ)⁻¹^24)/(1-14*((2:ℝ)⁻¹^24)))*x.mass
    l-margin ≤ x.native ∧ x.native ≤ u+margin := by
  have h := abs_le.mp (gpu_program_enclosure R p c hc hr)
  dsimp only
  constructor <;> linarith [h.1,h.2]

/-- Native-score priority with deterministic smallest ID on a tie. -/
def precedes (s : ℕ → ℝ) (j i : ℕ) : Prop := s i < s j ∨ (s i = s j ∧ j < i)

open scoped Classical in
/-- Number of visible IDs strictly ahead of this candidate. -/
noncomputable def rank (u : Finset ℕ) (s : ℕ → ℝ) (i : ℕ) : ℕ :=
  (u.filter fun j => precedes s j i).card

open scoped Classical in
/-- At least K widened lower bounds reach the cutoff. -/
theorem definite_out (u : Finset ℕ) (s lo : ℕ → ℝ) (hi margin t : ℝ) (i K : ℕ)
    (hl : ∀ j ∈ u, lo j ≤ s j) (hs : s i ≤ hi+margin) (cut : hi+margin < t)
    (ht : K ≤ (u.filter fun j => t ≤ lo j).card) : K ≤ rank u s i := by
  apply ht.trans (card_le_card ?_)
  intro j hj
  obtain ⟨hu,hj⟩ := mem_filter.mp hj
  exact mem_filter.mpr ⟨hu, Or.inl ((hs.trans_lt cut).trans_le (hj.trans (hl j hu)))⟩

open scoped Classical in
/-- Fewer than K widened upper bounds strictly exceed the upper cutoff. -/
theorem definite_in (u : Finset ℕ) (s hi : ℕ → ℝ) (lo margin t : ℝ) (i K : ℕ)
    (hh : ∀ j ∈ u, s j ≤ hi j) (hs : lo-margin ≤ s i) (cut : t < lo-margin)
    (ht : (u.filter fun j => t < hi j).card < K) : rank u s i < K := by
  apply lt_of_le_of_lt (card_le_card ?_) ht
  intro j hj
  obtain ⟨hu,hj⟩ := mem_filter.mp hj
  have le : s i ≤ s j := hj.elim LT.lt.le (fun h => h.1.le)
  exact mem_filter.mpr ⟨hu, ((cut.trans_le hs).trans_le le).trans_le (hh j hu)⟩

/-- Equal native scores compare solely by ID. -/
theorem tie_low_id (s : ℕ → ℝ) (i j : ℕ) (h : s i = s j) : precedes s j i ↔ j < i := by
  simp [precedes, h]

/-- Filling the free slots using native comparisons only on ambiguous IDs gives the
same IDs as the reference K-cut. Sorting these IDs chronologically therefore also agrees. -/
theorem recover_ambiguous (u inside outside ref picked : Finset ℕ) (s : ℕ → ℝ)
    (hr : ref ⊆ u) (hp : picked ⊆ u) (hi : inside ⊆ ref) (hip : inside ⊆ picked)
    (ho : Disjoint outside ref) (hop : Disjoint outside picked) (size : picked.card = ref.card)
    (refCut : ∀ i ∈ ref, ∀ j ∈ u, j ∉ ref → precedes s i j)
    (ambCut : ∀ i ∈ picked \ (inside ∪ outside), ∀ j ∈ u \ (inside ∪ outside ∪ picked), precedes s i j) :
    picked = ref := by
  apply eq_of_subset_of_card_le _ size.ge
  intro i hpi
  by_contra hri
  have hn : ¬ ref ⊆ picked := fun h => hri ((eq_of_subset_of_card_le h size.le) ▸ hpi)
  obtain ⟨j, hrj, hpj⟩ := not_subset.mp hn
  have a := refCut j hrj i (hp hpi) hri
  have b := ambCut i (mem_sdiff.mpr ⟨hpi, fun h => (mem_union.mp h).elim (fun h => hri (hi h)) (fun h => disjoint_left.mp hop h hpi)⟩) j (mem_sdiff.mpr
    ⟨hr hrj, by simpa only [mem_union, not_or] using
                And.intro (And.intro (fun h => hpj (hip h)) (fun h => disjoint_left.mp ho h hrj)) hpj⟩)
  rcases a with a | ⟨a, aj⟩ <;> rcases b with b | ⟨b, bj⟩ <;> linarith

/-- Byte crossover against a 512-byte FP32 key. -/
theorem byte_crossover (b a : ℚ) : b+a*512 < 512 ↔ a < (512-b)/512 := by constructor <;> intro h <;> linarith

/-- Exact arithmetic on published, two-decimal percentages. -/
theorem int8_calibration :
    let gain := fun a : ℚ => 512/(134+a*512/10000)
    2925/1000 < gain 796 ∧ gain 796 < 2935/1000 ∧
    2525/1000 < gain 1328 ∧ gain 1328 < 2535/1000 ∧
    2545/1000 < gain 1311 ∧ gain 1311 < 2555/1000 := by norm_num

/-- Uniform-width bands are all unresolved if both tails fit within two half-widths
of the Kth center. Flat or two-level scores realize this obstruction for any K. -/
theorem all_ambiguous (s t w : ℝ) (low : t-s < 2*w) (high : s-t < 2*w) :
    ¬ (s+w < t-w) ∧ ¬ (t+w ≤ s-w) := by constructor <;> linarith

/-- Strict envelope improvement is attained at zero proxy by orthogonal nonzero heads
and a nonzero residual, even after intersecting with coordinate caps. -/
theorem joint_strict_witness (q : Fin 4 → Vec) (e : Vec) (n half : ℝ)
    (hn : ∀ i, ‖q i‖ = n) (hnpos : 0 < n) (he : e ≠ 0)
    (ho : ∀ i j, i ≠ j → ⟪q i,q j⟫_ℝ = 0) :
    best (fun s => cap (∑ i ∈ s, q i) e half) < ∑ i, max 0 (‖q i‖*‖e‖) := by
  have h : best (fun s => cap (∑ i ∈ s, q i) e half) ≤ 2*n*‖e‖ := by
    apply best_const_le
    intro s
    apply (min_le_left ..).trans
    apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
    have hc : (s.card : ℝ) ≤ 4 := by exact_mod_cast (card_le_univ s)
    have hs := orthogonal_subset q n hn ho s
    nlinarith [mul_le_mul_of_nonneg_right hc (sq_nonneg n), norm_nonneg (∑ i ∈ s, q i)]
  apply h.trans_lt
  simp [hn, max_eq_right (mul_nonneg hnpos.le (norm_nonneg e))]
  nlinarith [mul_pos hnpos (norm_pos_iff.mpr he)]

end MLResearch.QFNPerPoolExactScreenAndJointReLU
