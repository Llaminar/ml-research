/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GQAAnisotropicCoveringAndSketch
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.NumberTheory.Padics.PadicVal.Basic

/-!
# Outlier peeling, value dipoles, and streaming GQA

Peeling partitions token IDs into exact outliers and a core whose logits are
recentered before applying the secant mass bound. A fitted value dipole contracts a
mixed key moment with the query. Centering its fitted and residual terms bounds each
by half the range of its exponential weight. For streaming prefixes, binary digit
sums count the roots and the two-adic valuation counts the merges at each append.
-/

namespace MLResearch.GQAOutlierPeelDipoleAndStreamingTree

noncomputable section

open Finset Matrix GQAAnisotropicCoveringAndSketch GQACertifiedSecantMultipole
open GQALandmarkNystromAndSharedProposal
open scoped Matrix

variable {ι : Type*} {d k : ℕ}

/-! ## Exact outliers and the recentered core -/

/-- The first `m` ranked eligible IDs and the remaining suffix partition the list's IDs.
Every selected score is at least every score in the suffix. -/
theorem topm_partition [DecidableEq ι] (xs : List ι) (score : ι → ℝ) (m : ℕ)
    (hn : xs.Nodup) (hs : xs.Pairwise (fun i j => score j ≤ score i)) :
    let O := (xs.take m).toFinset
    let C := (xs.drop m).toFinset
    O.card = min m xs.length ∧ Disjoint O C ∧ O ∪ C = xs.toFinset ∧
      ∀ i ∈ O, ∀ j ∈ C, score j ≤ score i := by
  have parts := List.take_append_drop m xs
  rw [← parts] at hn hs
  obtain ⟨ht, _, hd⟩ := List.nodup_append'.mp hn
  refine ⟨(List.toFinset_card_of_nodup ht).trans (List.length_take ..),
    List.disjoint_toFinset_iff_disjoint.mpr hd, ?_, ?_⟩
  · simpa only [List.toFinset_append] using congrArg List.toFinset parts
  · intro i hi j hj
    exact (List.pairwise_append.mp hs).2.2 i (List.mem_toFinset.mp hi) j (List.mem_toFinset.mp hj)

/-- The core and the exact outliers account for both mass and weighted value. -/
theorem peel_sums [DecidableEq ι] (B O : Finset ι) (hO : O ⊆ B) (w v : ι → ℝ) :
    (∑ j ∈ B, w j) = (∑ j ∈ B \ O, w j) + ∑ j ∈ O, w j ∧
    (∑ j ∈ B, w j * v j) = (∑ j ∈ B \ O, w j * v j) + ∑ j ∈ O, w j * v j :=
  ⟨(sum_sdiff hO).symm, (sum_sdiff hO).symm⟩

/-- Subtracting a nonempty core's own arithmetic mean centers each coordinate. -/
theorem recenter (C : Finset ι) (hC : C.Nonempty) (x : ι → ℝ) :
    ∑ j ∈ C, (x j - (∑ i ∈ C, x i) / C.card) = 0 := by
  have hn : (C.card : ℝ) ≠ 0 := by exact_mod_cast hC.card_pos.ne'
  rw [sum_sub_distrib, sum_const, nsmul_eq_mul]
  field_simp
  ring

/-- The ambient ball, ambient box and projected-plus-residual bound each enclose the logit. -/
theorem peel_guard (Q : M k d) (hQ : Q * Qᵀ = 1) (u x ba : V d) (bp : V k)
    {R r s : ℝ} (hR : len x ≤ R) (ha : ∀ i, |x i| ≤ ba i)
    (hr : len (Q *ᵥ x) ≤ r) (hs : len (remV Q x) ≤ s) (hp : ∀ i, |(Q *ᵥ x) i| ≤ bp i) :
    |dotProduct u x| ≤ min (min (len u * R) (box u ba)) (raw Q u r s bp) :=
  le_min (le_min ((dot_cs u x).trans (mul_le_mul_of_nonneg_left hR (Real.sqrt_nonneg _)))
    (dot_box u x ba ha)) (split_encloses Q hQ u x bp hr hs hp)

/-- Adding the exact outlier mass translates both endpoints of the core secant interval. -/
theorem peel_mass (C : Finset ι) (t : ι → ℝ) (Zout : ℝ) {a ρ : ℝ}
    (ha : 0 < a) (hρ : 0 ≤ ρ) (hc : ∑ j ∈ C, t j = 0) (ht : ∀ j ∈ C, |t j| ≤ ρ) :
    Zout + C.card * a ≤ Zout + ∑ j ∈ C, a * Real.exp (t j) ∧
    Zout + ∑ j ∈ C, a * Real.exp (t j) ≤ Zout + C.card * a * coshR ρ := by
  obtain ⟨hl, hu⟩ := monopole_mass_sandwich C t ha hρ hc ht
  exact ⟨add_le_add_right hl _, add_le_add_right hu _⟩

/-- Each selected ID contributes at least the squared threshold to the block energy. -/
theorem threshold_count (B O : Finset ι) (hO : O ⊆ B) (r : ι → ℝ) {θ : ℝ}
    (hθ : 0 < θ) (hr : ∀ j ∈ O, θ ≤ r j) :
    (O.card : ℝ) ≤ (∑ j ∈ B, r j ^ 2) / θ ^ 2 := by
  apply (le_div_iff₀ (sq_pos_of_pos hθ)).mpr
  calc
    _ = ∑ _j ∈ O, θ ^ 2 := by simp
    _ ≤ ∑ j ∈ O, r j ^ 2 := sum_le_sum fun j hj => by gcongr; exact hr j hj
    _ ≤ _ := sum_le_sum_of_subset_of_nonneg hO fun j _ _ => sq_nonneg (r j)

/-- Summing the orthogonal energy decomposition splits the total block energy. -/
theorem parseval_sum (B : Finset ι) (Q : M k d) (hQ : Q * Qᵀ = 1) (x : ι → V d) :
    (∑ j ∈ B, normSq (x j)) =
      (∑ j ∈ B, normSq (Q *ᵥ x j)) + ∑ j ∈ B, normSq (remV Q (x j)) := by
  rw [← sum_add_distrib]
  exact sum_congr rfl fun j _ => energy_split Q hQ (x j)

/-- Peeling the third key of `(0,0,3)` leaves a stale centered sum of `-2`.
The old mass floor exceeds the true mass of the two surviving keys. -/
theorem stale_center :
    let x : V 3 := ![0, 0, 3]
    let μ := (∑ i, x i) / 3
    let C : Finset (Fin 3) := {0, 1}
    μ = 1 ∧ (∑ i ∈ C, (x i - μ)) = -2 ∧ (∑ i ∈ C, Real.exp (x i)) = 2 ∧
      (∑ i ∈ C, Real.exp (x i)) < C.card * Real.exp μ := by
  norm_num [Fin.sum_univ_succ, Real.one_lt_exp_iff]

/-- A peel of at most `m` IDs leaves both a zero and a needle from two families of size
`m+1`. Their logits force a radius of at least two about every center. -/
theorem needle_survivor (m : ℕ) (O : Finset (Bool × Fin (m + 1))) (hm : O.card ≤ m)
    (a : ℝ) :
    (∃ i, (false, i) ∉ O) ∧ (∃ i, (true, i) ∉ O) ∧ 2 ≤ max |0 - a| |4 - a| := by
  have survives (b : Bool) : ∃ i, (b, i) ∉ O := by
    by_contra! h
    have hc := card_le_card_of_injOn (s := (univ : Finset (Fin (m + 1)))) (t := O)
      (fun i => (b, i)) (fun i _ => h i) (fun _ _ _ _ eq => congrArg Prod.snd eq)
    simp only [card_univ, Fintype.card_fin] at hc
    omega
  refine ⟨survives false, survives true, ?_⟩
  rcases le_total a 2 with ha | ha
  · exact le_max_of_le_right (by linarith [le_abs_self (4-a)])
  · exact le_max_of_le_left (by linarith [neg_le_abs (0-a)])

/-! ## Fitted value dipoles -/

/-- Subtracting a centered fit from centered values leaves centered residuals. -/
theorem residual_mean (B : Finset ι) (v g : ι → ℝ) {c : ℝ}
    (hv : ∑ j ∈ B, (v j - c) = 0) (hg : ∑ j ∈ B, g j = 0) :
    ∑ j ∈ B, (v j - c - g j) = 0 := by
  rw [sum_sub_distrib, hv, hg, sub_zero]

/-- The remainder after subtracting the exponential's tangent at zero. -/
def expRem (t : ℝ) : ℝ := Real.exp t - 1 - t

/-- The exact centered numerator separates into the mixed first moment, the fitted
remainder, and the exponentially weighted residual. -/
theorem dipole_identity (B : Finset ι) (t v g e : ι → ℝ) {c : ℝ}
    (hv : ∀ j ∈ B, v j - c = g j + e j)
    (hg : ∑ j ∈ B, g j = 0) (he : ∑ j ∈ B, e j = 0) :
    (∑ j ∈ B, Real.exp (t j) * (v j - c)) = (∑ j ∈ B, t j * g j) +
      (∑ j ∈ B, expRem (t j) * g j) + ∑ j ∈ B, (Real.exp (t j) - 1) * e j := by
  calc
    _ = ∑ j ∈ B, (t j * g j + expRem (t j) * g j + (Real.exp (t j) - 1) * e j +
        g j + e j) := by
      refine sum_congr rfl fun j hj => ?_
      rw [hv j hj, expRem]
      ring
    _ = _ := by simp only [sum_add_distrib, hg, he, add_zero]

private theorem weighted_dot (B : Finset ι) (f : ι → ℝ) (x : ι → V d) (u : V d) :
    (∑ j ∈ B, f j * dotProduct (x j) u) = dotProduct (fun l => ∑ j ∈ B, f j * x j l) u := by
  simp only [dotProduct, mul_sum, sum_mul, mul_assoc]
  rw [sum_comm]

/-- A slope row applied to the projected-to-ambient mixed moment gives the same
correction as summing the product of the fitted value and the query logit. -/
theorem mixed_contract (B : Finset ι) (p : ι → V k) (x : ι → V d) (w : V k) (u : V d) :
    (∑ j ∈ B, dotProduct w (p j) * dotProduct (x j) u) =
      dotProduct w (((fun i l => ∑ j ∈ B, p j i * x j l) : M k d) *ᵥ u) := by
  unfold dotProduct mulVec
  simp only [sum_mul]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  calc
    _ = w i * ∑ j ∈ B, p j i * dotProduct (x j) u := by rw [mul_sum]; simp [dotProduct, mul_assoc]
    _ = _ := by rw [weighted_dot]

/-- For a rank-one slope, one ambient vector suffices for every output coefficient. -/
theorem rank_one_fold (B : Finset ι) (p : ι → V k) (x : ι → V d) (w : V k) (u : V d)
    (a : ℝ) :
    (∑ j ∈ B, (a * dotProduct w (p j)) * dotProduct (x j) u) =
      a * dotProduct (fun l => ∑ j ∈ B, dotProduct w (p j) * x j l) u := by
  simp_rw [mul_assoc, ← mul_sum]
  rw [weighted_dot]

/-- On a positive-radius interval the exponential remainder lies between zero and its
endpoint chord, with equality in the upper bound at both endpoints. -/
theorem remainder_chord {r t : ℝ} (hr : 0 < r) (ht : |t| ≤ r) :
    let chord := fun x => coshR r - 1 + (sinhR r / r - 1) * x
    0 ≤ expRem t ∧ expRem t ≤ chord t ∧ expRem (-r) = chord (-r) ∧ expRem r = chord r := by
  dsimp only
  have h := exp_secant_le hr (abs_le.mp ht).1 (abs_le.mp ht).2
  refine ⟨by unfold expRem; linarith [Real.add_one_le_exp t], ?_, ?_, ?_⟩
  · unfold expRem
    rw [div_eq_mul_inv] at h ⊢
    linarith only [h]
  all_goals
    unfold expRem coshR sinhR
    field_simp
    ring

/-- The derivative of the hyperbolic sine is at least one, so it dominates the
identity on the nonnegative half-line. -/
theorem sinh_ge {r : ℝ} (hr : 0 ≤ r) : r ≤ sinhR r := by
  have deriv (x : ℝ) : HasDerivAt (fun z => sinhR z - z) (coshR x - 1) x := by
    have h := (((Real.hasDerivAt_exp x).sub ((hasDerivAt_id x).neg.exp)).div_const 2).sub
      (hasDerivAt_id x)
    simpa [sinhR, coshR, id, Function.comp_def, Pi.sub_def] using h
  have mono := monotone_of_hasDerivAt_nonneg deriv (fun x => by
    change 0 ≤ coshR x - 1
    unfold coshR
    linarith [Real.add_one_le_exp x, Real.add_one_le_exp (-x)])
  have h := mono hr
  simpa [sinhR] using h

/-- The absolute remainder on a symmetric interval is bounded by its value at the
right endpoint, including the interval of radius zero. -/
theorem sharp_rem {r t : ℝ} (ht : |t| ≤ r) : |expRem t| ≤ Real.exp r - 1 - r := by
  rcases (abs_nonneg t |>.trans ht).eq_or_lt with hz | hr
  · subst r
    rw [abs_nonpos_iff.mp ht]
    simp [expRem]
  obtain ⟨hn, hu, _, hright⟩ := remainder_chord hr ht
  rw [abs_of_nonneg hn]
  change expRem t ≤ expRem r
  rw [hright]
  refine hu.trans (add_le_add_right (mul_le_mul_of_nonneg_left (abs_le.mp ht).2 ?_) _)
  exact sub_nonneg.mpr ((one_le_div hr).mpr (sinh_ge hr.le))

/-- Centering the multiplier lets its weighted sum pay only half the weight range. -/
theorem zero_sum_half_range (B : Finset ι) (w b : ι → ℝ) {L U D : ℝ}
    (hc : ∑ j ∈ B, b j = 0) (hb : ∀ j ∈ B, |b j| ≤ D)
    (hw : ∀ j ∈ B, L ≤ w j ∧ w j ≤ U) :
    |∑ j ∈ B, w j * b j| ≤ B.card * D * (U - L) / 2 := by
  let mid := (L + U) / 2
  calc
    _ = |∑ j ∈ B, (w j - mid) * b j| := by
      simp only [sub_mul, sum_sub_distrib, ← mul_sum, hc, mul_zero, sub_zero]
    _ ≤ ∑ j ∈ B, |(w j - mid) * b j| := abs_sum_le_sum_abs ..
    _ ≤ ∑ _j ∈ B, ((U - L) / 2) * D := by
      refine sum_le_sum fun j hj => ?_
      obtain ⟨hl, hu⟩ := hw j hj
      have hm : |w j - mid| ≤ (U - L) / 2 := by
        unfold mid
        exact abs_le.mpr ⟨by linarith, by linarith⟩
      rw [abs_mul]
      exact mul_le_mul hm (hb j hj) (abs_nonneg _) (by linarith)
    _ = _ := by simp; ring

/-- After the mixed correction, the fitted component pays half the sharp remainder
and the residual pays the hyperbolic sine, both scaled by the block mass floor. -/
theorem dipole_error (B : Finset ι) (t v g e : ι → ℝ) {c a ρ G F : ℝ}
    (ha : 0 ≤ a) (hv : ∀ j ∈ B, v j - c = g j + e j)
    (hg : ∑ j ∈ B, g j = 0) (he : ∑ j ∈ B, e j = 0)
    (ht : ∀ j ∈ B, |t j| ≤ ρ) (hG : ∀ j ∈ B, |g j| ≤ G) (hF : ∀ j ∈ B, |e j| ≤ F) :
    |(∑ j ∈ B, a * Real.exp (t j) * v j) - c * (∑ j ∈ B, a * Real.exp (t j)) -
      a * (∑ j ∈ B, t j * g j)| ≤ B.card * a * (G * expRem ρ / 2 + F * sinhR ρ) := by
  have hfit := zero_sum_half_range B (fun j => expRem (t j)) g (L := 0) (U := expRem ρ)
    hg hG (fun j hj => ⟨by unfold expRem; linarith [Real.add_one_le_exp (t j)],
      (le_abs_self _).trans (sharp_rem (ht j hj))⟩)
  have hres := zero_sum_half_range B (fun j => Real.exp (t j) - 1) e he hF (fun j hj =>
    ⟨sub_le_sub_right (Real.exp_le_exp.mpr (abs_le.mp (ht j hj)).1) 1,
     sub_le_sub_right (Real.exp_le_exp.mpr (abs_le.mp (ht j hj)).2) 1⟩)
  have centered : (∑ j ∈ B, a * Real.exp (t j) * v j) - c * (∑ j ∈ B, a * Real.exp (t j)) =
      a * ∑ j ∈ B, Real.exp (t j) * (v j - c) := by
    simp only [mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by ring
  rw [centered, dipole_identity B t v g e hv hg he, ← mul_sub, add_assoc, add_sub_cancel_left,
    abs_mul, abs_of_nonneg ha]
  calc
    _ ≤ a * (_ + _) := mul_le_mul_of_nonneg_left (abs_add_le ..) ha
    _ ≤ _ := by
      have h := mul_le_mul_of_nonneg_left (add_le_add hfit hres) ha
      unfold sinhR
      linarith only [h]

/-- Summing blockwise mass and dipole errors around the true output certifies the
normalized candidate whenever its mass covers the positive sum of local floors. -/
theorem pooled_dipole_gate (B : Finset ι) (A Z aHat zHat c lo errR errZ : ι → ℝ)
    {y S ε : ℝ} (hS : 0 ≤ S) (hε : 0 ≤ ε)
    (hy : (∑ j ∈ B, A j) = (∑ j ∈ B, Z j) * y)
    (hc : ∀ j ∈ B, |c j - y| ≤ S)
    (hr : ∀ j ∈ B, |(aHat j - A j) - c j * (zHat j - Z j)| ≤ errR j)
    (hz : ∀ j ∈ B, |zHat j - Z j| ≤ errZ j)
    (hgate : ∀ j ∈ B, errR j + S * errZ j ≤ ε * lo j)
    (hpos : 0 < ∑ j ∈ B, lo j) (hfloor : (∑ j ∈ B, lo j) ≤ ∑ j ∈ B, zHat j) :
    |(∑ j ∈ B, aHat j) / (∑ j ∈ B, zHat j) - y| ≤ ε := by
  let residual := fun j => (aHat j - A j) - y * (zHat j - Z j)
  have local_bound (j) (hj : j ∈ B) : |residual j| ≤ ε * lo j := by
    have split : residual j = ((aHat j - A j) - c j * (zHat j - Z j)) +
        (c j - y) * (zHat j - Z j) := by unfold residual; ring
    rw [split]
    refine (abs_add_le ..).trans ((add_le_add (hr j hj) ?_).trans (hgate j hj))
    rw [abs_mul]
    exact mul_le_mul (hc j hj) (hz j hj) (abs_nonneg _) hS
  have total : (∑ j ∈ B, residual j) = (∑ j ∈ B, aHat j) - (∑ j ∈ B, zHat j) * y := by
    simp only [residual, sum_sub_distrib, ← mul_sum, hy]
    ring
  have hp := hpos.trans_le hfloor
  rw [div_sub' hp.ne', abs_div, abs_of_pos hp, div_le_iff₀ hp, ← total]
  calc
    _ ≤ ∑ j ∈ B, |residual j| := abs_sum_le_sum_abs ..
    _ ≤ ∑ j ∈ B, ε * lo j := sum_le_sum local_bound
    _ ≤ _ := by rw [← mul_sum]; exact mul_le_mul_of_nonneg_left hfloor hε

/-- The three centered samples have zero mixed moment and key energy two, while
their exact exponential numerator is twice the hyperbolic cosine gap. -/
theorem zero_cov_witness (u : ℝ) :
    let x : V 3 := ![-1, 0, 1]
    let v : V 3 := ![1, -2, 1]
    (∑ i, x i) = 0 ∧ (∑ i, v i) = 0 ∧ (∑ i, x i * v i) = 0 ∧
      (∑ i, x i ^ 2) = 2 ∧ (∑ i, Real.exp (u * x i) * v i) = 2 * (coshR u - 1) := by
  norm_num [Fin.sum_univ_three, coshR]
  ring

/-! ## Dyadic merges and decode horizons -/

/-- Two adjacent dyadic tiles are disjoint, have equal cardinality, and cover the parent. -/
theorem merge_tiles (l j : ℕ) :
    let L := Ico l (l + 2 ^ j)
    let R := Ico (l + 2 ^ j) (l + 2 ^ (j + 1))
    Disjoint L R ∧ L.card = 2 ^ j ∧ R.card = 2 ^ j ∧ L ∪ R = Ico l (l + 2 ^ (j + 1)) := by
  dsimp only
  rw [pow_succ]
  have hw := Nat.zero_le (2 ^ j)
  refine ⟨Ico_disjoint_Ico_consecutive .., ?_, ?_, Ico_union_Ico_eq_Ico (by omega) (by omega)⟩ <;>
    rw [Nat.card_Ico] <;> omega

/-- The population count of a natural number is the sum of its base-two digits. -/
def pc (n : ℕ) : ℕ := (Nat.digits 2 n).sum

/-- Binary Legendre expresses the valuation of a factorial in terms of the population count. -/
theorem legendre2 (n : ℕ) : padicValNat 2 n.factorial + pc n = n := by
  have h := sub_one_mul_padicValNat_factorial (p := 2) n
  simpa [pc, Nat.sub_add_cancel (Nat.digit_sum_le 2 n)] using
    congrArg (· + (Nat.digits 2 n).sum) h

/-- Appending one singleton adds a root, and every binary carry consumes one root. -/
theorem carry_step (n : ℕ) : padicValNat 2 (n + 1) + pc (n + 1) = pc n + 1 := by
  have h := legendre2 (n + 1)
  rw [Nat.factorial_succ, padicValNat.mul (Nat.succ_ne_zero _) (Nat.factorial_ne_zero _),
    Nat.succ_eq_add_one] at h
  have := legendre2 n
  omega

/-- The total number of merges plus the final root count equals the number of appends
plus the initial root count. -/
theorem carry_total (N T : ℕ) :
    (∑ i ∈ range T, padicValNat 2 (N + i + 1)) + pc (N + T) = T + pc N := by
  induction T with
  | zero => simp
  | succ T ih =>
    rw [sum_range_succ]
    change _ + padicValNat 2 (N + T + 1) + pc (N + T + 1) = T + 1 + pc N
    have := carry_step (N + T)
    omega

/-- A binary number with `pc n` set bits is at least `2^(pc n) - 1`. -/
theorem pop_lower_value (n : ℕ) : 2 ^ pc n ≤ n + 1 := by
  induction n using Nat.strong_induction_on with
  | h n ih =>
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp [pc]
    have hq := ih (n / 2) (Nat.div_lt_self hn (by decide))
    have hd : pc n = n % 2 + pc (n / 2) := by
      unfold pc
      rw [Nat.digits_eq_cons_digits_div (by decide) hn.ne', List.sum_cons]
    rw [hd]
    rcases Nat.mod_two_eq_zero_or_one n with hb | hb
    · rw [hb, zero_add]
      omega
    · rw [hb, pow_add, pow_one]
      omega

/-- Over any positive horizon the carry count is strictly below the number of appends
plus the binary logarithm of the final prefix length. -/
theorem strict_merges (N T : ℕ) (hT : 0 < T) :
    (∑ i ∈ range T, padicValNat 2 (N + i + 1)) < T + Nat.log 2 (N + T) := by
  have hlog : pc N ≤ Nat.log 2 (N + T) :=
    Nat.le_log_of_pow_le (by decide) ((pop_lower_value N).trans (by omega))
  have hn : N + T ≠ 0 := by omega
  have hval := padicValNat_factorial_lt_of_ne_zero 2 hn
  have hleg := legendre2 (N + T)
  have hsum := carry_total N T
  omega

/-- At fixed step costs, streaming costs less exactly when the horizon exceeds the
build cost divided by the per-step savings. -/
theorem horizon (B S D T : ℝ) (h : S < D) :
    B + T * S < T * D ↔ B / (D - S) < T := by
  rw [div_lt_iff₀ (sub_pos.mpr h), mul_sub]
  constructor <;> intro hlt <;> linarith

/-- For changing step costs, the cumulative savings must strictly exceed the build cost. -/
theorem growing_horizon (T : ℕ) (B : ℝ) (D S : ℕ → ℝ) :
    B + (∑ i ∈ range T, S i) < (∑ i ∈ range T, D i) ↔ B < ∑ i ∈ range T, (D i - S i) := by
  rw [sum_sub_distrib, lt_sub_iff_add_lt]

end

end MLResearch.GQAOutlierPeelDipoleAndStreamingTree
