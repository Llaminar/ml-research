/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Complex.Trigonometric

/-!
# Sharp substitution of a tile with unknown mass

A zero-sum constraint on the centered values yields a sharp residual bound even
for odd tile sizes. The scalar witnesses also realize the two extreme outputs
needed for minimax optimality.
-/

namespace MLResearch.QSAMoonshotMinimaxTile

open scoped BigOperators InnerProductSpace

/-- Sharp unit-radius residual at total mass `T` in the weight box `[a,b]`. -/
noncomputable def mFunc (n : ℕ) (a b T : ℝ) : ℝ :=
  min (min (T - n * a) (n * b - T)) ((n / 2 : ℕ) * (b - a))

private theorem mass_bounds {n : ℕ} {a b : ℝ} {w : Fin n → ℝ}
    (hw : ∀ i, a ≤ w i ∧ w i ≤ b) :
    n * a ≤ ∑ i, w i ∧ ∑ i, w i ≤ n * b := by
  constructor
  · simpa using Finset.sum_le_sum (s := Finset.univ) (fun i _ => (hw i).1)
  · simpa using Finset.sum_le_sum (s := Finset.univ) (fun i _ => (hw i).2)

private theorem scalar_upper {n : ℕ} {w z : Fin n → ℝ} {a b H : ℝ}
    (hab : a ≤ b) (hH : 0 ≤ H) (hw : ∀ i, a ≤ w i ∧ w i ≤ b)
    (hz : ∀ i, |z i| ≤ H) (hs : ∑ i, z i = 0) :
    ∑ i, w i * z i ≤ H * mFunc n a b (∑ i, w i) := by
  classical
  let pos := Finset.univ.filter fun i => 0 < z i
  let rest := Finset.univ.filter fun i => ¬ 0 < z i
  have hcounts : pos.card + rest.card = n := by
    simpa [pos, rest] using Finset.univ.card_filter_add_card_filter_not (fun i => 0 < z i)
  have hsplit : (∑ i ∈ pos, z i) + (∑ i ∈ rest, z i) = 0 :=
    (Finset.sum_filter_add_sum_filter_not _ _ _).trans hs
  have hpos : ∑ i ∈ pos, z i ≤ H * (n / 2 : ℕ) := by
    rcases (show pos.card ≤ n / 2 ∨ rest.card ≤ n / 2 by omega) with h | h
    · calc
        ∑ i ∈ pos, z i ≤ ∑ _i ∈ pos, H :=
          Finset.sum_le_sum fun i _ => (abs_le.mp (hz i)).2
        _ ≤ H * (n / 2 : ℕ) := by
          simp only [Finset.sum_const, nsmul_eq_mul, mul_comm H]
          gcongr
    · have hrest := Finset.sum_le_sum (s := rest) (fun i _ => (abs_le.mp (hz i)).1)
      have hc : (rest.card : ℝ) * H ≤ (n / 2 : ℕ) * H := by
        gcongr
      simp only [Finset.sum_const, nsmul_eq_mul] at hrest
      linarith
  have shift (c : ℝ) : ∑ i, (w i - c) * z i = ∑ i, w i * z i := by
    simp [sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum, hs]
  have hlo : ∑ i, w i * z i ≤ H * ((∑ i, w i) - n * a) := by
    rw [← shift a]
    calc
      _ ≤ ∑ i, (w i - a) * H :=
        Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
          (abs_le.mp (hz i)).2 (sub_nonneg.mpr (hw i).1)
      _ = _ := by simp [← Finset.sum_mul, Finset.sum_sub_distrib, mul_comm H]
  have hhi : ∑ i, w i * z i ≤ H * (n * b - ∑ i, w i) := by
    rw [← shift b]
    calc
      _ ≤ ∑ i, (w i - b) * (-H) :=
        Finset.sum_le_sum fun i _ => mul_le_mul_of_nonpos_left
          (abs_le.mp (hz i)).1 (sub_nonpos.mpr (hw i).2)
      _ = _ := by simp [← Finset.sum_mul, Finset.sum_sub_distrib]; ring
  have hcap : ∑ i, w i * z i ≤ H * ((n / 2 : ℕ) * (b - a)) := by
    rw [← shift a]
    calc
      _ ≤ ∑ i, (if 0 < z i then (b - a) * z i else 0) := by
        refine Finset.sum_le_sum fun i _ => ?_
        split_ifs with hi
        · exact mul_le_mul_of_nonneg_right (sub_le_sub_right (hw i).2 _) hi.le
        · exact mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr (hw i).1) (le_of_not_gt hi)
      _ = (b - a) * ∑ i ∈ pos, z i := by simp only [pos, Finset.mul_sum, Finset.sum_filter, mul_ite, mul_zero]
      _ ≤ (b - a) * (H * (n / 2 : ℕ)) := mul_le_mul_of_nonneg_left hpos (sub_nonneg.mpr hab)
      _ = _ := by ring
  unfold mFunc
  simp only [min_def]
  split_ifs <;> assumption

/-- The absolute scalar residual obeys both mass margins and the floor-half cardinality cap. -/
theorem mean_zero_half_card_scalar {n : ℕ} {a b T : ℝ} (w z : Fin n → ℝ)
    (hab : a ≤ b) (hw : ∀ i, a ≤ w i ∧ w i ≤ b) (hz : ∀ i, |z i| ≤ 1)
    (hs : ∑ i, z i = 0) (hT : T = ∑ i, w i) :
    |∑ i, w i * z i| ≤ mFunc n a b T := by
  subst T
  have hp := scalar_upper hab zero_le_one hw hz hs
  have hn := scalar_upper (z := fun i => -z i) hab zero_le_one hw
    (by simpa using hz) (by simp [hs])
  simp only [mul_neg, Finset.sum_neg_distrib, one_mul] at hn hp
  exact abs_le.mpr ⟨by linarith, hp⟩

/-- The same sharp bound holds for centered values in any real inner product space. -/
theorem mean_zero_half_card_vector {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {n : ℕ} {a b D : ℝ} (w : Fin n → ℝ) (V : Fin n → E) (μ : E)
    (hab : a ≤ b) (hD : 0 ≤ D) (hw : ∀ i, a ≤ w i ∧ w i ≤ b)
    (hs : ∑ i, (V i - μ) = 0) (hv : ∀ i, ‖V i - μ‖ ≤ D) :
    ‖∑ i, w i • (V i - μ)‖ ≤ D * mFunc n a b (∑ i, w i) := by
  let x := ∑ i, w i • (V i - μ)
  change ‖x‖ ≤ _
  have hproj := scalar_upper (z := fun i => ⟪V i - μ, x⟫_ℝ) hab
    (mul_nonneg hD (norm_nonneg x)) hw
    (fun i => (abs_real_inner_le_norm _ _).trans
      (mul_le_mul_of_nonneg_right (hv i) (norm_nonneg x)))
    (by simp [← sum_inner, hs])
  have hx : ∑ i, w i * ⟪V i - μ, x⟫_ℝ = ‖x‖ ^ 2 := by
    simpa only [x, sum_inner, real_inner_smul_left] using real_inner_self_eq_norm_sq x
  rw [hx] at hproj
  by_cases h : 0 < ‖x‖
  · apply le_of_mul_le_mul_right (b := ‖x‖) _ h
    linarith only [hproj]
  · have hmass := mass_bounds hw
    have hm : 0 ≤ mFunc n a b (∑ i, w i) := by
      exact le_min (le_min (sub_nonneg.mpr hmass.1) (sub_nonneg.mpr hmass.2))
        (mul_nonneg (Nat.cast_nonneg _) (sub_nonneg.mpr hab))
    exact (le_of_not_gt h).trans (mul_nonneg hD hm)


private theorem block_weight (k : ℕ) {a b u : ℝ} (hab : a ≤ b)
    (hu : 0 ≤ u) (hcap : u ≤ k * (b - a)) :
    ∃ c : ℝ, (a ≤ c ∧ c ≤ b) ∧ k * c = k * a + u := by
  by_cases hk : k = 0
  · subst k
    simp at hcap
    exact ⟨a, ⟨le_rfl, hab⟩, by simp [le_antisymm hcap hu]⟩
  · have hk' : (0 : ℝ) < k := by exact_mod_cast Nat.pos_of_ne_zero hk
    refine ⟨a + u / k, ⟨by linarith [div_nonneg hu hk'.le], ?_⟩, ?_⟩
    · have := (div_le_iff₀ hk').mpr (by linarith only [hcap] : u ≤ (b - a) * k)
      linarith
    · field_simp

private def blocks (p q : ℕ) (x y z : ℝ) : Fin ((p + q) + p) → ℝ :=
  Fin.append (Fin.append (fun _ : Fin p => x) (fun _ : Fin q => y)) (fun _ : Fin p => z)

private theorem blocks_realize {n p q : ℕ} (hn : n = p + q + p) {a b D x y z : ℝ}
    (hx : a ≤ x ∧ x ≤ b) (hy : a ≤ y ∧ y ≤ b) (hz : a ≤ z ∧ z ≤ b) (hD : 0 ≤ D) :
    ∃ w v : Fin n → ℝ, (∀ i, a ≤ w i ∧ w i ≤ b) ∧
      (∑ i, w i) = p * x + q * y + p * z ∧ (∀ i, |v i| ≤ D) ∧
      (∑ i, v i) = 0 ∧ (∑ i, w i * v i) = D * (p * x - p * z) := by
  subst n
  refine ⟨blocks p q x y z, blocks p q D 0 (-D), ?_, ?_, ?_, ?_, ?_⟩
  · simp [blocks, Fin.forall_fin_add, hx, hy, hz]
  · simp [blocks, Fin.sum_univ_add]
  · simp [blocks, Fin.forall_fin_add, abs_of_nonneg hD, hD]
  · simp [blocks, Fin.sum_univ_add]
  · simp [blocks, Fin.sum_univ_add]
    ring

/-- At every feasible mass, filling the positive, zero, and negative blocks in order
attains the sharp residual, including for a singleton or a degenerate weight box. -/
theorem mean_zero_half_card_attained {n : ℕ} {a b D T : ℝ}
    (hab : a ≤ b) (hD : 0 ≤ D) (hl : n * a ≤ T) (hr : T ≤ n * b) :
    ∃ w z : Fin n → ℝ, (∀ i, a ≤ w i ∧ w i ≤ b) ∧ (∑ i, w i) = T ∧
      (∀ i, |z i| ≤ D) ∧ (∑ i, z i) = 0 ∧ (∑ i, w i * z i) = D * mFunc n a b T := by
  let p := n / 2
  let q := n % 2
  have hn : n = p + q + p := by dsimp [p, q]; omega
  have hcast : (n : ℝ) = p + (q : ℝ) + p := by exact_mod_cast hn
  let c : ℝ := p * (b - a)
  let k : ℝ := q * (b - a)
  let u := T - n * a
  have hc : 0 ≤ c := mul_nonneg (Nat.cast_nonneg _) (sub_nonneg.mpr hab)
  have hk : 0 ≤ k := mul_nonneg (Nat.cast_nonneg _) (sub_nonneg.mpr hab)
  have hu : 0 ≤ u := sub_nonneg.mpr hl
  have htotal : n * b - T = c + k + c - u := by dsimp [c, k, u]; rw [hcast]; ring
  have hroom : u ≤ c + k + c := by linarith
  let first := min u c
  let middle := min (u - first) k
  let last := u - first - middle
  have hf : 0 ≤ first := le_min hu hc
  have hfc : first ≤ c := min_le_right ..
  have hm : 0 ≤ middle := le_min (sub_nonneg.mpr (min_le_left ..)) hk
  have hmk : middle ≤ k := min_le_right ..
  have he : 0 ≤ last := sub_nonneg.mpr (min_le_left ..)
  have hec : last ≤ c := by
    dsimp [last, middle, first]
    simp only [min_def]
    split_ifs <;> linarith
  have hsharp : first - last = mFunc n a b T := by
    change first - last = min (min u (n * b - T)) c
    rw [htotal]
    dsimp [last, middle, first]
    simp only [min_def]
    split_ifs <;> linarith
  obtain ⟨x, hx, hpx⟩ := block_weight p hab hf hfc
  obtain ⟨y, hy, hqy⟩ := block_weight q hab hm hmk
  obtain ⟨z, hz, hpz⟩ := block_weight p hab he hec
  obtain ⟨w, v, hw, hmass, hv, hzero, hres⟩ := blocks_realize hn hx hy hz hD
  refine ⟨w, v, hw, ?_, hv, hzero, ?_⟩
  · rw [hmass, hpx, hqy, hpz]
    dsimp [last, u]
    rw [hcast]
    ring
  · rw [hres, hpx, hpz, ← hsharp]
    ring


/-- Fraction of the combined mass contributed by the tile. -/
noncomputable def lam (Z T : ℝ) : ℝ := T / (Z + T)

/-- Fixed-mass normalized residual radius. -/
noncomputable def radius (Z D : ℝ) (n : ℕ) (a b T : ℝ) : ℝ :=
  D * mFunc n a b T / (Z + T)

/-- Fixed-mass worst error for an emitted mixing coefficient. -/
noncomputable def worstAt (Z D L : ℝ) (n : ℕ) (a b lamHat T : ℝ) : ℝ :=
  radius Z D n a b T + L * |lam Z T - lamHat|

/-- Substituting the tile mean at any coefficient obeys the fixed-mass error bound. -/
theorem tile_substitution_error {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {n : ℕ} {Z a b D T : ℝ} (w : Fin n → ℝ) (V : Fin n → E) (yR μ : E) (lamHat : ℝ)
    (hZ : 0 < Z) (ha : 0 ≤ a) (hab : a ≤ b) (hD : 0 ≤ D)
    (hw : ∀ i, a ≤ w i ∧ w i ≤ b) (hT : T = ∑ i, w i)
    (hs : ∑ i, (V i - μ) = 0) (hv : ∀ i, ‖V i - μ‖ ≤ D) :
    ‖(Z + T)⁻¹ • (Z • yR + ∑ i, w i • V i) - ((1 - lamHat) • yR + lamHat • μ)‖ ≤
      worstAt Z D ‖μ - yR‖ n a b lamHat T := by
  have hden : 0 < Z + T := by
    rw [hT]
    exact add_pos_of_pos_of_nonneg hZ (Finset.sum_nonneg fun i _ => ha.trans (hw i).1)
  let R := ∑ i, w i • (V i - μ)
  have hR : R = (∑ i, w i • V i) - T • μ := by
    simp [R, smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, hT]
  have hid : (Z + T)⁻¹ • (Z • yR + ∑ i, w i • V i) - ((1 - lamHat) • yR + lamHat • μ) =
      (Z + T)⁻¹ • R + (lam Z T - lamHat) • (μ - yR) := by
    rw [hR, lam]
    match_scalars <;> field_simp [hden.ne'] <;> ring
  have hb := mean_zero_half_card_vector w V μ hab hD hw hs hv
  rw [← hT] at hb
  rw [hid]
  refine (norm_add_le _ _).trans ?_
  simp only [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hden.le)]
  calc
    _ ≤ (Z + T)⁻¹ * (D * mFunc n a b T) + |lam Z T - lamHat| * ‖μ - yR‖ := by
      gcongr
    _ = _ := by unfold worstAt radius; ring

/-- A linear-fractional function with positive denominator is bounded by its endpoint maximum. -/
theorem linear_frac_endpoint_max {Z t₁ t₂ T : ℝ} (α β : ℝ) (hZ : 0 < Z)
    (h₁ : 0 ≤ t₁) (hl : t₁ ≤ T) (hr : T ≤ t₂) :
    (α * T + β) / (Z + T) ≤
      max ((α * t₁ + β) / (Z + t₁)) ((α * t₂ + β) / (Z + t₂)) := by
  have hd : 0 < Z + T := by linarith
  by_cases hs : 0 ≤ α * Z - β
  · apply le_max_of_le_right
    apply (div_le_div_iff₀ hd (by linarith)).mpr
    linarith only [mul_nonneg (sub_nonneg.mpr hr) hs]
  · apply le_max_of_le_left
    apply (div_le_div_iff₀ hd (by linarith)).mpr
    linarith only [mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr hl) (le_of_not_ge hs)]

/-- Evaluate a scalar objective at both endpoints and both shoulders of the residual plateau. -/
noncomputable def breakpointMax (n : ℕ) (a b : ℝ) (f : ℝ → ℝ) : ℝ :=
  let c := (n / 2 : ℕ) * (b - a)
  max (max (f (n * a)) (f (n * a + c))) (max (f (n * b - c)) (f (n * b)))

private theorem worst_eq_max {Z D L a b e t : ℝ} {n : ℕ} (hL : 0 ≤ L) :
    worstAt Z D L n a b e t =
      max (radius Z D n a b t + L * (lam Z t - e))
          (radius Z D n a b t + (-L) * (lam Z t - e)) := by
  unfold worstAt
  rcases le_total 0 (lam Z t - e) with h | h
  · rw [abs_of_nonneg h, max_eq_left]
    linarith only [mul_nonneg hL h]
  · rw [abs_of_nonpos h, max_eq_right]
    · ring
    · linarith only [mul_nonpos_of_nonneg_of_nonpos hL h]

private theorem piece_endpoint_max {Z D L a b e l r T s c : ℝ} {n : ℕ}
    (hZ : 0 < Z) (hL : 0 ≤ L) (h0 : 0 ≤ l) (hl : l ≤ T) (hr : T ≤ r)
    (hpiece : ∀ t, l ≤ t → t ≤ r → mFunc n a b t = s * t + c) :
    worstAt Z D L n a b e T ≤ max (worstAt Z D L n a b e l) (worstAt Z D L n a b e r) := by
  let f (k t : ℝ) := radius Z D n a b t + k * (lam Z t - e)
  have frac (k t : ℝ) (htl : l ≤ t) (htr : t ≤ r) :
      f k t = ((D * s + k - k * e) * t + (D * c - k * e * Z)) / (Z + t) := by
    dsimp [f, radius, lam]
    rw [hpiece t htl htr]
    field_simp [show Z + t ≠ 0 by linarith]
    ring
  have ends (k : ℝ) : f k T ≤ max (f k l) (f k r) := by
    rw [frac k T hl hr, frac k l le_rfl (hl.trans hr), frac k r (hl.trans hr) le_rfl]
    exact linear_frac_endpoint_max _ _ hZ h0 hl hr
  simp only [worst_eq_max hL]
  change max (f L T) (f (-L) T) ≤ max (max (f L l) (f (-L) l)) (max (f L r) (f (-L) r))
  exact max_le ((ends L).trans (max_le_max (le_max_left ..) (le_max_left ..)))
    ((ends (-L)).trans (max_le_max (le_max_right ..) (le_max_right ..)))

private theorem shoulders_order (n : ℕ) {a b : ℝ} (hab : a ≤ b) :
    n * a + (n / 2 : ℕ) * (b - a) ≤ n * b - (n / 2 : ℕ) * (b - a) := by
  have h : 2 * ((n / 2 : ℕ) : ℝ) ≤ n := by exact_mod_cast (show 2 * (n / 2) ≤ n by omega)
  linarith only [mul_nonneg (sub_nonneg.mpr h) (sub_nonneg.mpr hab)]

/-- For every feasible mass the fixed-mass worst error is bounded by four explicit evaluations. -/
theorem four_point_minimax_reduction {Z D L a b e T : ℝ} {n : ℕ}
    (hZ : 0 < Z) (hL : 0 ≤ L) (ha : 0 ≤ a) (hab : a ≤ b)
    (hl : n * a ≤ T) (hr : T ≤ n * b) :
    worstAt Z D L n a b e T ≤ breakpointMax n a b (worstAt Z D L n a b e) := by
  let c : ℝ := (n / 2 : ℕ) * (b - a)
  have hc : 0 ≤ c := mul_nonneg (Nat.cast_nonneg _) (sub_nonneg.mpr hab)
  have ho : n * a + c ≤ n * b - c := shoulders_order n hab
  have h0 : 0 ≤ (n : ℝ) * a := mul_nonneg (Nat.cast_nonneg _) ha
  by_cases hleft : T ≤ n * a + c
  · apply le_max_of_le_left
    apply piece_endpoint_max (s := 1) (c := -(n * a)) hZ hL h0 hl hleft
    intro t ht ht'
    change min (min (t - n * a) (n * b - t)) c = _
    rw [min_eq_left (by linarith : t - n * a ≤ n * b - t), min_eq_left (by linarith)]
    ring
  by_cases hright : n * b - c ≤ T
  · apply le_max_of_le_right
    apply piece_endpoint_max (s := -1) (c := n * b) hZ hL (by linarith) hright hr
    intro t ht ht'
    change min (min (t - n * a) (n * b - t)) c = _
    rw [min_eq_right (by linarith : n * b - t ≤ t - n * a), min_eq_left (by linarith)]
    ring
  · have hmid := piece_endpoint_max (Z := Z) (D := D) (e := e) (n := n) (a := a) (b := b)
        (s := 0) (c := c) hZ hL (by linarith : 0 ≤ n * a + c)
        (le_of_not_ge hleft) (le_of_not_ge hright) (by
          intro t ht ht'
          change min (min (t - n * a) (n * b - t)) c = _
          rw [min_eq_right (le_min (by linarith) (by linarith))]
          ring)
    exact hmid.trans (max_le_max (le_max_right ..) (le_max_left ..))

/-- For an even tile, including a quartet, the inner two candidate masses coincide. -/
theorem even_tile_three_points {n : ℕ} (hn : Even n) (a b : ℝ) :
    n * a + (n / 2 : ℕ) * (b - a) = n * b - (n / 2 : ℕ) * (b - a) := by
  obtain ⟨k, rfl⟩ := hn
  rw [show (k + k) / 2 = k by omega, Nat.cast_add]
  ring


/-- Largest feasible displacement in the positive direction, measured from the retained output. -/
noncomputable def upperEnvelope (Z D L : ℝ) (n : ℕ) (a b : ℝ) : ℝ :=
  breakpointMax n a b fun t => radius Z D n a b t + L * lam Z t

/-- Largest feasible displacement in the negative direction, measured from the retained output. -/
noncomputable def lowerEnvelope (Z D L : ℝ) (n : ℕ) (a b : ℝ) : ℝ :=
  breakpointMax n a b fun t => radius Z D n a b t - L * lam Z t

/-- Mixing coefficient of the midpoint of the two extreme feasible outputs for positive separation. -/
noncomputable def lamStar (Z D L : ℝ) (n : ℕ) (a b : ℝ) : ℝ :=
  (upperEnvelope Z D L n a b - lowerEnvelope Z D L n a b) / (2 * L)

/-- Minimax error, equal to half the distance between the two extreme feasible outputs. -/
noncomputable def eStar (Z D L : ℝ) (n : ℕ) (a b : ℝ) : ℝ :=
  (upperEnvelope Z D L n a b + lowerEnvelope Z D L n a b) / 2

private theorem breakpoint_max_pair (n : ℕ) (a b : ℝ) (f g : ℝ → ℝ) :
    (breakpointMax n a b fun t => max (f t) (g t)) =
      max (breakpointMax n a b f) (breakpointMax n a b g) := by
  dsimp only [breakpointMax]
  ac_rfl

private theorem envelope_error {Z D L a b e : ℝ} {n : ℕ} (hL : 0 ≤ L) :
    breakpointMax n a b (worstAt Z D L n a b e) =
      max (upperEnvelope Z D L n a b - L * e) (lowerEnvelope Z D L n a b + L * e) := by
  have h (t : ℝ) : worstAt Z D L n a b e t =
      max ((radius Z D n a b t + L * lam Z t) - L * e)
          ((radius Z D n a b t - L * lam Z t) + L * e) := by
    rw [worst_eq_max hL]
    congr 1 <;> ring
  simp_rw [show worstAt Z D L n a b e = _ from funext h]
  rw [breakpoint_max_pair]
  simp only [upperEnvelope, lowerEnvelope, breakpointMax, max_sub_sub_right, max_add_add_right]

/-- The closed-form midpoint covers every feasible mass, and every other coefficient
has worst error at least its radius on the four breakpoint masses alone. -/
theorem minimax_optimal_lambda {Z D L a b : ℝ} {n : ℕ}
    (hZ : 0 < Z) (hL : 0 < L) (ha : 0 ≤ a) (hab : a ≤ b) :
    (∀ T, n * a ≤ T → T ≤ n * b →
      worstAt Z D L n a b (lamStar Z D L n a b) T ≤ eStar Z D L n a b) ∧
    (∀ e : ℝ, eStar Z D L n a b ≤ breakpointMax n a b (worstAt Z D L n a b e)) := by
  constructor
  · intro T hl hr
    refine (four_point_minimax_reduction hZ hL.le ha hab hl hr).trans ?_
    rw [envelope_error hL.le, max_le_iff]
    unfold lamStar eStar
    constructor <;> apply le_of_eq <;> field_simp [hL.ne'] <;> ring
  · intro e
    rw [envelope_error hL.le, eStar]
    linarith only [le_max_left (upperEnvelope Z D L n a b - L * e)
      (lowerEnvelope Z D L n a b + L * e), le_max_right (upperEnvelope Z D L n a b - L * e)
      (lowerEnvelope Z D L n a b + L * e)]

private theorem breakpoint_witness (n : ℕ) {a b : ℝ} (hab : a ≤ b) (f : ℝ → ℝ) :
    ∃ t, (n * a ≤ t ∧ t ≤ n * b) ∧ f t = breakpointMax n a b f := by
  let c : ℝ := (n / 2 : ℕ) * (b - a)
  have hc : 0 ≤ c := mul_nonneg (Nat.cast_nonneg _) (sub_nonneg.mpr hab)
  have ho : n * a + c ≤ n * b - c := shoulders_order n hab
  have pick (x y : ℝ) (hx : ∃ t, (n * a ≤ t ∧ t ≤ n * b) ∧ f t = x)
      (hy : ∃ t, (n * a ≤ t ∧ t ≤ n * b) ∧ f t = y) :
      ∃ t, (n * a ≤ t ∧ t ≤ n * b) ∧ f t = max x y := by
    rcases le_total x y with h | h
    · rwa [max_eq_right h]
    · rwa [max_eq_left h]
  apply pick
  · apply pick
    · exact ⟨n * a, ⟨le_rfl, by linarith⟩, rfl⟩
    · exact ⟨n * a + c, ⟨by linarith, by linarith⟩, rfl⟩
  · apply pick
    · exact ⟨n * b - c, ⟨by linarith, by linarith⟩, rfl⟩
    · exact ⟨n * b, ⟨by linarith, le_rfl⟩, rfl⟩

/-- In one dimension with retained output zero and tile mean `L`, opposite centered
value lists realize the two extreme outputs at the same mass and with identical weights. -/
theorem scalar_extreme_outputs {Z D L a b T : ℝ} {n : ℕ}
    (hab : a ≤ b) (hD : 0 ≤ D) (hl : n * a ≤ T) (hr : T ≤ n * b) :
    ∃ w v : Fin n → ℝ, (∀ i, a ≤ w i ∧ w i ≤ b) ∧ (∑ i, w i) = T ∧
      (∀ i, |v i| ≤ D) ∧ (∑ i, v i) = 0 ∧
      (∑ i, w i * (L + v i)) / (Z + T) = L * lam Z T + radius Z D n a b T ∧
      (∑ i, w i * (L - v i)) / (Z + T) = L * lam Z T - radius Z D n a b T := by
  obtain ⟨w, v, hw, hm, hv, hs, hres⟩ := mean_zero_half_card_attained hab hD hl hr
  refine ⟨w, v, hw, hm, hv, hs, ?_, ?_⟩ <;>
    simp [mul_add, mul_sub, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul,
      hm, hres, lam, radius] <;> ring

/-- For any chosen coefficient, a one-dimensional tile realizes the full four-point
maximum. Its retained output is zero and its arithmetic mean is `L`. -/
theorem scalar_breakpoint_error_attained {Z D L a b : ℝ} {n : ℕ} (e : ℝ)
    (hZ : 0 < Z) (hL : 0 ≤ L) (ha : 0 ≤ a) (hab : a ≤ b) (hD : 0 ≤ D) :
    ∃ w V : Fin n → ℝ, (∀ i, a ≤ w i ∧ w i ≤ b) ∧ (∀ i, |V i - L| ≤ D) ∧
      (∑ i, (V i - L)) = 0 ∧
      |(∑ i, w i * V i) / (Z + ∑ i, w i) - L * e| =
        breakpointMax n a b (worstAt Z D L n a b e) := by
  obtain ⟨T, ⟨hl, hr⟩, ht⟩ := breakpoint_witness n hab (worstAt Z D L n a b e)
  obtain ⟨w, v, hw, hm, hv, hs, hp, hn⟩ := scalar_extreme_outputs (Z := Z) (L := L) hab hD hl hr
  have hm0 : 0 ≤ mFunc n a b T :=
    le_min (le_min (sub_nonneg.mpr hl) (sub_nonneg.mpr hr))
      (mul_nonneg (Nat.cast_nonneg _) (sub_nonneg.mpr hab))
  have hT : 0 ≤ T := (mul_nonneg (Nat.cast_nonneg _) ha).trans hl
  have hr0 : 0 ≤ radius Z D n a b T :=
    div_nonneg (mul_nonneg hD hm0) (add_nonneg hZ.le hT)
  rcases le_total 0 (lam Z T - e) with h | h
  · refine ⟨w, fun i => L + v i, hw, by simpa using hv, by simpa using hs, ?_⟩
    rw [hm, hp, ← ht, worstAt, abs_of_nonneg h,
      abs_of_nonneg (by linarith only [hr0, mul_nonneg hL h])]
    ring
  · refine ⟨w, fun i => L - v i, hw, by simpa using hv, ?_, ?_⟩
    · simpa using congrArg Neg.neg hs
    · rw [hm, hn, ← ht, worstAt, abs_of_nonpos h,
        abs_of_nonpos (by linarith only [hr0, mul_nonpos_of_nonneg_of_nonpos hL h])]
      ring

/-- No arbitrary emitted scalar improves the minimax radius. An admissible tile with
the stated arithmetic mean realizes at least that error against each proposed output. -/
theorem arbitrary_scalar_minimax_lower_bound {Z D L a b : ℝ} {n : ℕ} (yHat : ℝ)
    (hZ : 0 < Z) (hL : 0 < L) (ha : 0 ≤ a) (hab : a ≤ b) (hD : 0 ≤ D) :
    ∃ w V : Fin n → ℝ, (∀ i, a ≤ w i ∧ w i ≤ b) ∧ (∀ i, |V i - L| ≤ D) ∧
      (∑ i, (V i - L)) = 0 ∧
      eStar Z D L n a b ≤ |(∑ i, w i * V i) / (Z + ∑ i, w i) - yHat| := by
  let e := yHat / L
  have he : L * e = yHat := by dsimp [e]; field_simp
  obtain ⟨w, V, hw, hv, hs, herr⟩ :=
    scalar_breakpoint_error_attained (n := n) e hZ hL.le ha hab hD
  refine ⟨w, V, hw, hv, hs, ?_⟩
  rw [← he, herr]
  exact (minimax_optimal_lambda hZ hL ha hab).2 e


/-- Exact row-wide compensation identity. The true and substituted outputs have the
same retained numerator and use their respective total masses for normalization. -/
theorem multi_tile_compensation_identity {ι κ E : Type*} [AddCommGroup E] [Module ℝ E]
    (tiles : Finset ι) (mem : ι → Finset κ) (w : ι → κ → ℝ) (V : ι → κ → E)
    (μ : ι → E) (T That : ι → ℝ) (Z : ℝ) (core y yc : E)
    (hT : ∀ P ∈ tiles, T P = ∑ j ∈ mem P, w P j)
    (hy : (Z + ∑ P ∈ tiles, T P) • y = core + ∑ P ∈ tiles, ∑ j ∈ mem P, w P j • V P j)
    (hyc : (Z + ∑ P ∈ tiles, That P) • yc = core + ∑ P ∈ tiles, That P • μ P) :
    (Z + ∑ P ∈ tiles, T P) • (y - yc) =
      ∑ P ∈ tiles, ((∑ j ∈ mem P, w P j • (V P j - μ P)) + (T P - That P) • (μ P - yc)) := by
  have hc : core = (Z + ∑ P ∈ tiles, That P) • yc - ∑ P ∈ tiles, That P • μ P :=
    eq_sub_of_add_eq hyc.symm
  have center : ∀ P ∈ tiles, (∑ j ∈ mem P, w P j • (V P j - μ P)) =
      (∑ j ∈ mem P, w P j • V P j) - T P • μ P := by
    intro P hP
    simp only [hT P hP, smul_sub, Finset.sum_sub_distrib, Finset.sum_smul]
  rw [smul_sub, hy, hc]
  apply Eq.trans _ (Finset.sum_congr rfl (fun P hP => congrArg (· + _) (center P hP).symm))
  simp only [smul_sub, sub_smul, add_smul, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    Finset.sum_smul]
  abel

private theorem exp_secant {g x : ℝ} (hx : |x| ≤ g) :
    (2 * g) * Real.exp x ≤ 2 * g * Real.cosh g + (Real.exp g - Real.exp (-g)) * x := by
  have tangent (t : ℝ) : Real.exp x * ((t - x) + 1) ≤ Real.exp t := by
    calc
      _ ≤ Real.exp x * Real.exp (t - x) :=
        mul_le_mul_of_nonneg_left (Real.add_one_le_exp _) (Real.exp_pos _).le
      _ = _ := by rw [← Real.exp_add]; congr 1; ring
  obtain ⟨hl, hr⟩ := abs_le.mp hx
  rw [Real.cosh_eq]
  linarith only [mul_le_mul_of_nonneg_left (tangent g) (show 0 ≤ g + x by linarith),
    mul_le_mul_of_nonneg_left (tangent (-g)) (sub_nonneg.mpr hr)]

/-- A tile's mean logit gives a lower mass bound. A symmetric spread bound multiplies
that estimate by at most `cosh g`, because the linear term of the secant sums to zero. -/
theorem cosh_mass_enclosure {ι : Type*} (P : Finset ι) (hP : P.Nonempty)
    (l : ι → ℝ) (lbar m g : ℝ) (hbar : lbar = (∑ j ∈ P, l j) / P.card)
    (hg : ∀ j ∈ P, |l j - lbar| ≤ g) :
    P.card * Real.exp (lbar - m) ≤ ∑ j ∈ P, Real.exp (l j - m) ∧
      (∑ j ∈ P, Real.exp (l j - m)) ≤ P.card * Real.exp (lbar - m) * Real.cosh g := by
  have hcard : (0 : ℝ) < P.card := by exact_mod_cast Finset.card_pos.mpr hP
  have hsum : ∑ j ∈ P, (l j - lbar) = 0 := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
    linarith only [(eq_div_iff hcard.ne').mp hbar]
  have hlo : (P.card : ℝ) ≤ ∑ j ∈ P, Real.exp (l j - lbar) := by
    simpa [Finset.sum_add_distrib, hsum] using
      Finset.sum_le_sum (s := P) (fun j _ => Real.add_one_le_exp (l j - lbar))
  obtain ⟨j, hj⟩ := hP
  have hg0 := (abs_nonneg _).trans (hg j hj)
  have hhi : (∑ j ∈ P, Real.exp (l j - lbar)) ≤ P.card * Real.cosh g := by
    rcases hg0.eq_or_lt with h | h
    · have hz (i : ι) (hi : i ∈ P) : l i - lbar = 0 := abs_nonpos_iff.mp (h ▸ hg i hi)
      rw [← h, Real.cosh_zero, mul_one]
      calc
        _ = ∑ _i ∈ P, (1 : ℝ) := Finset.sum_congr rfl fun i hi => by rw [hz i hi, Real.exp_zero]
        _ ≤ (P.card : ℝ) := by simp
    · have hb := Finset.sum_le_sum fun i hi => exp_secant (hg i hi)
      simp only [Finset.sum_add_distrib, ← Finset.mul_sum, hsum, mul_zero, add_zero,
        Finset.sum_const, nsmul_eq_mul] at hb
      apply le_of_mul_le_mul_left (a := 2 * g) _ (by linarith : 0 < 2 * g)
      linarith only [hb]
  have factor : (∑ j ∈ P, Real.exp (l j - m)) =
      (∑ j ∈ P, Real.exp (l j - lbar)) * Real.exp (lbar - m) := by
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by rw [← Real.exp_add]; congr 1; ring
  rw [factor]
  constructor
  · exact mul_le_mul_of_nonneg_right hlo (Real.exp_pos _).le
  · calc
      _ ≤ P.card * Real.cosh g * Real.exp (lbar - m) :=
        mul_le_mul_of_nonneg_right hhi (Real.exp_pos _).le
      _ = _ := by ring

/-- Applying the cosh mass enclosures to the common-denominator identity gives a
row-wide error certificate computed from estimated masses, spreads, and value radii. -/
theorem multi_tile_online_certificate {ι κ E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (tiles : Finset ι) (mem : ι → Finset κ) (w : ι → κ → ℝ) (V : ι → κ → E)
    (μ : ι → E) (T That g σ : ι → ℝ) (Z : ℝ) (core y yc : E) (hZ : 0 < Z)
    (hw : ∀ P ∈ tiles, ∀ j ∈ mem P, 0 ≤ w P j)
    (hv : ∀ P ∈ tiles, ∀ j ∈ mem P, ‖V P j - μ P‖ ≤ σ P)
    (hσ : ∀ P ∈ tiles, 0 ≤ σ P) (hThat : ∀ P ∈ tiles, 0 ≤ That P)
    (henc : ∀ P ∈ tiles, That P ≤ T P ∧ T P ≤ That P * Real.cosh (g P))
    (hT : ∀ P ∈ tiles, T P = ∑ j ∈ mem P, w P j)
    (hy : (Z + ∑ P ∈ tiles, T P) • y = core + ∑ P ∈ tiles, ∑ j ∈ mem P, w P j • V P j)
    (hyc : (Z + ∑ P ∈ tiles, That P) • yc = core + ∑ P ∈ tiles, That P • μ P) :
    ‖y - yc‖ ≤ (∑ P ∈ tiles, That P *
      (Real.cosh (g P) * σ P + (Real.cosh (g P) - 1) * ‖μ P - yc‖)) /
      (Z + ∑ P ∈ tiles, That P) := by
  have hd := add_pos_of_pos_of_nonneg hZ (Finset.sum_nonneg hThat)
  have hden : Z + ∑ P ∈ tiles, That P ≤ Z + ∑ P ∈ tiles, T P :=
    add_le_add_right (Finset.sum_le_sum fun P hP => (henc P hP).1) Z
  have tile (P : ι) (hP : P ∈ tiles) :
      ‖(∑ j ∈ mem P, w P j • (V P j - μ P)) + (T P - That P) • (μ P - yc)‖ ≤
        That P * (Real.cosh (g P) * σ P + (Real.cosh (g P) - 1) * ‖μ P - yc‖) := by
    have hres : ‖∑ j ∈ mem P, w P j • (V P j - μ P)‖ ≤ T P * σ P := by
      apply (norm_sum_le _ _).trans
      rw [hT P hP, Finset.sum_mul]
      refine Finset.sum_le_sum fun j hj => ?_
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hw P hP j hj)]
      exact mul_le_mul_of_nonneg_left (hv P hP j hj) (hw P hP j hj)
    refine (norm_add_le _ _).trans ?_
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr (henc P hP).1)]
    linarith only [hres, mul_le_mul_of_nonneg_right (henc P hP).2 (hσ P hP),
      mul_le_mul_of_nonneg_right (henc P hP).2 (norm_nonneg (μ P - yc))]
  apply (le_div_iff₀ hd).mpr
  calc
    _ ≤ (Z + ∑ P ∈ tiles, T P) * ‖y - yc‖ := by
      rw [mul_comm]
      exact mul_le_mul_of_nonneg_right hden (norm_nonneg _)
    _ = ‖(Z + ∑ P ∈ tiles, T P) • (y - yc)‖ := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hd.le.trans hden)]
    _ = _ := congrArg norm (multi_tile_compensation_identity tiles mem w V μ T That Z core y yc
      hT hy hyc)
    _ ≤ _ := (norm_sum_le _ _).trans (Finset.sum_le_sum tile)

/-- The quartet emits five from its summaries. Its exact worst error is `5/199`,
whereas with unit weights omission has error five for every tile of mean ten. -/
theorem quartet_beats_omission :
    let cert := breakpointMax 4 (99/100) (101/100) (worstAt 4 1 10 4 (99/100) (101/100) (1/2))
    ((1 - 1/2 : ℝ) * 0 + (1/2) * 10 = 5) ∧ cert = 5/199 ∧ cert < 26/1000 ∧
      190 * cert < 5 ∧ ∀ V : Fin 4 → ℝ, (∑ i, (V i - 10)) = 0 →
        |(4 * 0 + ∑ i, (1 : ℝ) * V i) / (4 + ∑ _i : Fin 4, (1 : ℝ)) - 0| = 5 := by
  have hcert : breakpointMax 4 (99/100) (101/100) (worstAt 4 1 10 4 (99/100) (101/100) (1/2)) =
      5/199 := by norm_num [breakpointMax, worstAt, radius, mFunc, lam, min_def, max_def]
  dsimp only
  rw [hcert]
  refine ⟨by norm_num, rfl, by norm_num, by norm_num, ?_⟩
  intro V hV
  have hsum : (∑ i, V i) = 40 := by
    simp [Finset.sum_sub_distrib] at hV
    linarith
  norm_num [hsum]

end MLResearch.QSAMoonshotMinimaxTile
