/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GQAAdjacentFieldTransfers
import MLResearch.GQAChebyshevRankAndDFT
import Mathlib.Algebra.Polynomial.Eval.SMul
import Mathlib.Analysis.Calculus.Deriv.Polynomial
import Mathlib.Analysis.MeanInequalities
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.FieldTheory.Galois.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.RingTheory.Int.Basic
import Mathlib.RingTheory.Localization.Integral
import Mathlib.RingTheory.Polynomial.Eisenstein.Basic
import Mathlib.RingTheory.Polynomial.GaussLemma
import Mathlib.RingTheory.PowerBasis
import Mathlib.Topology.Algebra.Polynomial

/-!
# Rotary band splitting and exponential kernels for grouped-query attention

A split logit gives a product of weights on the same key. We track its effect
on normalization, distinguish continuous from token-sampled phase drift, and
bound the cost of freezing or expanding rotary pairs. The remaining results
treat feature counts, numerical rank and certification on visible rectangles.
-/

namespace MLResearch.GQARoPEBandSplitAndSubExpKernel

noncomputable section

open Finset GQAChebyshevRankAndDFT
open scoped Matrix

/-- Splitting the coordinates gives two exponential factors for each key. -/
theorem split_exp_dot {r s : ℕ} (u k : Vec (r + s)) :
    Real.exp (dot u k) =
      Real.exp (∑ i : Fin r, u (Fin.castAdd s i) * k (Fin.castAdd s i)) *
      Real.exp (∑ j : Fin s, u (Fin.natAdd r j) * k (Fin.natAdd r j)) := by
  rw [dot, Fin.sum_univ_add, Real.exp_add]

/-- Relative errors of two nonnegative weights compose with a mixed error term. -/
theorem product_relative {a b A B e f : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hA : |A - a| ≤ e * a) (hB : |B - b| ≤ f * b) :
    |A * B - a * b| ≤ (e + f + e * f) * a * b := by
  rw [show A * B - a * b = (A - a) * b + a * (B - b) + (A - a) * (B - b) by ring]
  calc _ ≤ (|(A - a) * b| + |a * (B - b)|) + |(A - a) * (B - b)| :=
            (abs_add_le ..).trans (add_le_add_left (abs_add_le ..) _)
       _ ≤ e * a * b + a * (f * b) + (e * a) * (f * b) := by
          simp only [abs_mul, abs_of_nonneg ha, abs_of_nonneg hb]
          exact add_le_add (add_le_add (mul_le_mul_of_nonneg_right hA hb)
            (mul_le_mul_of_nonneg_left hB ha)) (mul_le_mul hA hB (abs_nonneg _)
              ((abs_nonneg _).trans hA))
       _ = _ := by ring

/-- Choosing both upper endpoints realizes the full product error. -/
theorem product_relative_attained {a b e f : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (he : 0 ≤ e) (hf : 0 ≤ f) :
    |((1 + e) * a) * ((1 + f) * b) - a * b| = (e + f + e * f) * a * b := by
  rw [show ((1 + e) * a) * ((1 + f) * b) - a * b = (e + f + e * f) * a * b by ring, abs_of_nonneg (by positivity)]

/-- Ratios multiply on each shared key. The resulting normalized-mean constant is sharp. -/
theorem band_ratio_mean {n : ℕ} (hn : 0 < n) (a b A B v : Vec n)
    {l h s t u w : ℝ} (hl : 0 < l) (hs : 0 < s) (hh : l ≤ h) (ht : s ≤ t)
    (ha : ∀ j, 0 < a j) (hb : ∀ j, 0 < b j)
    (hA : ∀ j, l * a j ≤ A j ∧ A j ≤ h * a j) (hB : ∀ j, s * b j ≤ B j ∧ B j ≤ t * b j)
    (hv : ∀ j, u ≤ v j ∧ v j ≤ w) :
    |mean (fun j => A j * B j) v - mean (fun j => a j * b j) v| ≤
      (w - u) * tau (l * s) (h * t) ∧
    ∃ p q z : Vec 2, (∀ j, 0 < p j ∧ (l * s) * p j ≤ q j ∧ q j ≤ (h * t) * p j ∧
      0 ≤ z j ∧ z j ≤ 1) ∧ |mean q z - mean p z| = tau (l * s) (h * t) := by
  have lo := mul_pos hl hs
  have hi := mul_le_mul hh ht hs.le (hl.le.trans hh)
  refine ⟨ratio_mean hn _ _ v lo hi (fun j => mul_pos (ha j) (hb j)) ?_ hv,
    ratio_attained lo hi⟩
  intro j
  rw [mul_mul_mul_comm l s, mul_mul_mul_comm h t]
  exact ⟨mul_le_mul (hA j).1 (hB j).1 (mul_nonneg hs.le (hb j).le) ((mul_pos hl (ha j)).le.trans (hA j).1),
    mul_le_mul (hA j).2 (hB j).2 ((mul_pos hs (hb j)).le.trans (hB j).1)
      (mul_nonneg (hl.le.trans hh) (ha j).le)⟩

/-- The midpoint bounds every angular offset by half the interval width times the frequency. -/
theorem midpoint_drift {a b j ω : ℝ} (hj : j ∈ Set.Icc a b) (hω : 0 ≤ ω) :
    |(j - (a + b) / 2) * ω| ≤ (b - a) / 2 * ω := by
  rw [abs_mul, abs_of_nonneg hω]
  exact mul_le_mul_of_nonneg_right (abs_le.mpr ⟨by linarith [hj.1], by linarith [hj.2]⟩) hω

private theorem sin_linear (x : ℝ) : |Real.sin x| ≤ |x| := by
  by_cases h : |x| ≤ 1
  · have hp : |x| ≤ Real.pi := h.trans (by linarith [Real.two_le_pi])
    rw [Real.abs_sin_eq_sin_abs_of_abs_le_pi hp]
    have b := le_of_abs_le (Real.sin_bound (x := |x|) (by simpa using h))
    rw [abs_abs] at b
    have p := pow_le_pow_of_le_one (abs_nonneg x) h (by decide : 3 ≤ 5)
    linarith [pow_nonneg (abs_nonneg x) 3]
  · exact (Real.abs_sin_le_one x).trans (le_of_not_ge h)

/-- Rotation of one pair has exact chord length and a linear angular upper bound. -/
theorem rotary_chord_linear (x : ℝ) (v : ℂ) :
    ‖Complex.exp (Complex.I * x) * v - v‖ = 2 * |Real.sin (x / 2)| * ‖v‖ ∧
    ‖Complex.exp (Complex.I * x) * v - v‖ ≤ |x| * ‖v‖ := by
  rw [← sub_one_mul, norm_mul]
  constructor
  · simp [Complex.norm_exp_I_mul_ofReal_sub_one, Real.norm_eq_abs]
  · rw [Complex.norm_exp_I_mul_ofReal_sub_one, Real.norm_eq_abs, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
    have h := sin_linear (x / 2)
    rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)] at h
    linarith

/-- Chord displacement for a unit rotary pair at angle `x`. -/
def chord (x : ℝ) : ℝ := 2 * |Real.sin (x / 2)|

private theorem chord_small {x α : ℝ} (hx : |x| ≤ α) (hα : α ≤ Real.pi) :
    chord x ≤ 2 * Real.sin (α / 2) := by
  have h0 : 0 ≤ |x| / 2 := by positivity
  have hp : |x / 2| ≤ Real.pi := by rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]; linarith [Real.pi_pos]
  have h : |Real.sin (x / 2)| = Real.sin (|x| / 2) := by
    simpa only [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)] using
      Real.abs_sin_eq_sin_abs_of_abs_le_pi hp
  unfold chord
  rw [h]
  gcongr
  exact Real.sin_le_sin_of_le_of_le_pi_div_two (by linarith [Real.pi_pos]) (by linarith) (by linarith)

private theorem chord_fails {α x : ℝ} (hα : 0 ≤ α) (hx : α < x)
    (hupper : x < 2 * Real.pi - α) : 2 * Real.sin (α / 2) < chord x := by
  have h0 : 0 ≤ x / 2 := by linarith
  have hp : x / 2 ≤ Real.pi := by linarith
  rw [chord, abs_of_nonneg (Real.sin_nonneg_of_nonneg_of_le_pi h0 hp)]
  by_cases h : x ≤ Real.pi
  · exact mul_lt_mul_of_pos_left (Real.sin_lt_sin_of_lt_of_le_pi_div_two
        (by linarith [Real.pi_pos]) (by linarith) (by linarith)) zero_lt_two
  · rw [← Real.sin_pi_sub (x / 2)]
    exact mul_lt_mul_of_pos_left (Real.sin_lt_sin_of_lt_of_le_pi_div_two
        (by linarith [Real.pi_pos]) (by linarith) (by linarith)) zero_lt_two

private theorem arc_bounds {η : ℝ} (hη : 0 < η) (h₂ : η < 2) :
    0 < 2 * Real.arcsin (η / 2) ∧ 2 * Real.arcsin (η / 2) < Real.pi ∧
    2 * Real.sin ((2 * Real.arcsin (η / 2)) / 2) = η := by
  have h : 0 < Real.arcsin (η / 2) := Real.arcsin_pos.mpr (by linarith)
  have h' : Real.arcsin (η / 2) < Real.pi / 2 := Real.arcsin_lt_pi_div_two.mpr (by linarith)
  refine ⟨by linarith, by linarith, ?_⟩
  rw [mul_div_cancel_left₀ _ (by norm_num : (2 : ℝ) ≠ 0), Real.sin_arcsin (by linarith) (by linarith)]
  ring

/-- First passing frequency index in the 32-pair continuous certificate.
The value 32 represents the empty suffix. -/
def firstSlow (H β η : ℝ) : ℕ :=
  min 32 ⌈32 * Real.log (H / (2 * Real.arcsin (η / 2))) / Real.log β⌉₊

private theorem continuous_test {H β η : ℝ} (hH : 0 < H) (hβ : 1 < β)
    (hη : 0 < η) (h₂ : η < 2) (t : Fin 32) :
    let α := 2 * Real.arcsin (η / 2)
    let A := H * β ^ (-(t.val : ℝ) / 32)
    ((∀ x : ℝ, |x| ≤ A → chord x ≤ η) ↔ A ≤ α) ∧
      (A ≤ α ↔ firstSlow H β η ≤ t.val) := by
  intro α A
  obtain ⟨ha, hp, he⟩ := arc_bounds hη h₂
  change 0 < α at ha
  change α < Real.pi at hp
  change 2 * Real.sin (α / 2) = η at he
  constructor
  · refine ⟨fun h => ?_, fun h x hx => (chord_small (hx.trans h) hp.le).trans_eq he⟩
    by_contra! bad
    let x := min A Real.pi
    have hx : α < x := lt_min bad hp
    have fail := chord_fails ha.le hx (by dsimp [x]; linarith [min_le_right A Real.pi])
    exact (not_lt_of_ge (h x (by rw [abs_of_pos (ha.trans hx)]; exact min_le_left ..)))
      (he ▸ fail)
  · change A ≤ α ↔ min 32 ⌈32 * Real.log (H / α) / Real.log β⌉₊ ≤ t.val
    rw [min_le_iff, or_iff_right (Nat.not_le.mpr t.isLt), Nat.ceil_le]
    have hb := zero_lt_one.trans hβ
    have hl := Real.log_pos hβ
    rw [div_le_iff₀ hl, Real.log_div hH.ne' ha.ne', ← Real.log_le_log_iff (by
      dsimp [A]; positivity) ha, Real.log_mul hH.ne' (Real.rpow_pos_of_pos hb _).ne',
      Real.log_rpow hb]
    constructor <;> intro h <;> linarith

private theorem tenth_cutoff {H β : ℝ} (hH : 0 < H) (hβ : 1 < β) (k : ℕ)
    (hk : 0 < k) (hcap : k ≤ 32)
    (hl : (101 / 1000 : ℝ) ^ 32 * β ^ (k - 1) < H ^ 32)
    (hu : k = 32 ∨ H ^ 32 ≤ (1 / 10 : ℝ) ^ 32 * β ^ k) : firstSlow H β (1 / 10) = k := by
  let α := 2 * Real.arcsin ((1 / 10 : ℝ) / 2)
  have hb := zero_lt_one.trans hβ
  have ha := arc_bounds (by norm_num : (0 : ℝ) < 1 / 10) (by norm_num : (1 / 10 : ℝ) < 2)
  have low : 1 / 10 ≤ α := by
    have h := sin_linear (α / 2)
    rw [abs_of_nonneg (by dsimp [α]; linarith [ha.1] : 0 ≤ α / 2)] at h
    have hs : 2 * Real.sin (α / 2) = 1 / 10 := ha.2.2
    linarith [le_abs_self (Real.sin (α / 2))]
  have high : α ≤ 101 / 1000 := by
    have h := Real.sin_bound (x := 101 / 2000) (by norm_num)
    norm_num at h
    have hs : (1 / 10 : ℝ) / 2 ≤ Real.sin (101 / 2000) := by linarith [(abs_le.mp h).1]
    have := (Real.arcsin_le_iff_le_sin (by norm_num : (1 / 10 : ℝ) / 2 ∈ Set.Icc (-1) 1)
      (by constructor <;> linarith [Real.two_le_pi] :
        (101 / 2000 : ℝ) ∈ Set.Icc (-(Real.pi / 2)) (Real.pi / 2))).mpr hs
    dsimp [α]; linarith
  have pass (t : Fin 32) : firstSlow H β (1 / 10) ≤ t.val ↔ H ^ 32 ≤ α ^ 32 * β ^ t.val := by
    rw [← (continuous_test hH hβ (by norm_num : (0 : ℝ) < 1 / 10) (by norm_num) t).2]
    change H * β ^ (-(t.val : ℝ) / 32) ≤ α ↔ _
    rw [← pow_le_pow_iff_left₀ (by positivity) (by linarith : 0 ≤ α) (by decide : 32 ≠ 0),
      mul_pow, ← Real.rpow_natCast (β ^ (-(t.val : ℝ) / 32)) 32, ← Real.rpow_mul hb.le]
    norm_num only [Nat.cast_ofNat]
    rw [show -(t.val : ℝ) / 32 * 32 = -(t.val : ℝ) by ring, Real.rpow_neg hb.le, Real.rpow_natCast,
      ← div_eq_mul_inv, div_le_iff₀ (pow_pos hb _)]
  have miss : ¬ firstSlow H β (1 / 10) ≤ k - 1 := by
    rw [pass ⟨k - 1, by omega⟩]
    exact not_le.mpr (lt_of_le_of_lt (mul_le_mul_of_nonneg_right
      (pow_le_pow_left₀ (by linarith : 0 ≤ α) high 32) (pow_nonneg hb.le _)) hl)
  apply le_antisymm _ (by omega)
  rcases hu with rfl | hu
  · exact min_le_left ..
  · rcases hcap.eq_or_lt with rfl | hlt
    · exact min_le_left ..
    · exact (pass ⟨k, hlt⟩).mpr (hu.trans (mul_le_mul_of_nonneg_right
        (pow_le_pow_left₀ (by norm_num) low 32) (pow_nonneg hb.le _)))

/-- The arcsine and clipped logarithmic cutoffs are equivalent to passing on
the entire angular interval. At ten percent tolerance the two reference
schedules give the listed indices at lengths 64, 512 and 4096. -/
theorem continuous_band_cutoff {H β η : ℝ} (hH : 0 < H) (hβ : 1 < β)
    (hη : 0 < η) (h₂ : η < 2) (t : Fin 32) :
    let α := 2 * Real.arcsin (η / 2)
    let A := H * β ^ (-(t.val : ℝ) / 32)
    ((∀ x : ℝ, |x| ≤ A → chord x ≤ η) ↔ A ≤ α) ∧
    (A ≤ α ↔ firstSlow H β η ≤ t.val) ∧
    (let cuts := fun b : ℝ => [firstSlow (63 / 2) b (1 / 10), firstSlow (511 / 2) b (1 / 10),
      firstSlow (4095 / 2) b (1 / 10)]
     cuts 10000 = [20, 28, 32] ∧ cuts 10000000 = [12, 16, 20]) := by
  have h := continuous_test hH hβ hη h₂ t
  refine ⟨h.1, h.2, ?_⟩
  dsimp only
  constructor <;> simp only [List.cons.injEq, and_true] <;> refine ⟨?_, ?_, ?_⟩
  all_goals apply tenth_cutoff <;> norm_num

/-- Largest sampled chord on the inclusive grid of tokens from zero to `N`. -/
def sampledDrift (N : ℕ) (ω : ℝ) : ℝ :=
  univ.sup' univ_nonempty
    (fun j : Fin (N + 1) => chord (((j.val : ℝ) - N / 2) * ω))

/-- Below the aliasing threshold, a grid of spacing at most one passes precisely
when its endpoint angle passes the continuous test. -/
theorem sampled_band_cutoff (N : ℕ) {ω η : ℝ} (hω : 0 < ω) (h₁ : ω ≤ 1)
    (hη : 0 < η) (h₂ : η < 2) (hs : 2 * Real.arcsin (η / 2) < Real.pi - 1 / 2) :
    sampledDrift N ω ≤ η ↔ (N : ℝ) / 2 * ω ≤ 2 * Real.arcsin (η / 2) := by
  let α := 2 * Real.arcsin (η / 2)
  obtain ⟨ha, hp, he⟩ := arc_bounds hη h₂
  change 0 < α at ha
  change α < Real.pi at hp
  change α < Real.pi - 1 / 2 at hs
  change 2 * Real.sin (α / 2) = η at he
  rw [sampledDrift, sup'_le_iff]
  constructor
  · intro pass
    by_contra! bad
    let s := (N : ℝ) / 2 + α / ω
    have hs0 : 0 ≤ s := by dsimp [s]; positivity
    have hsN : s < N := by
      dsimp [s]
      have := (div_lt_iff₀ hω).mpr bad
      linarith
    let j : Fin (N + 1) := ⟨⌊s⌋₊+1, by
      have := (Nat.floor_lt hs0).mpr hsN
      omega⟩
    have lo : s < (j.val : ℝ) := by simpa [j] using Nat.lt_floor_add_one s
    have hi : (j.val : ℝ) ≤ s + 1 := by simpa [j] using add_le_add_right (Nat.floor_le hs0) 1
    let x := ((j.val : ℝ) - N / 2) * ω
    have xl : α < x := (div_lt_iff₀ hω).mp (by dsimp [s] at lo; linarith)
    have xu : x < 2 * Real.pi - α := by
      have := (le_div_iff₀ hω).mp (show (j.val : ℝ) - N / 2 - 1 ≤ α / ω by dsimp [s] at hi; linarith)
      dsimp [x]
      linarith
    exact (not_lt_of_ge (pass j (mem_univ _))) (he ▸ chord_fails ha.le xl xu)
  · intro h j _
    have hj : (j.val : ℝ) ≤ N := by exact_mod_cast Nat.le_of_lt_succ j.isLt
    apply (chord_small (le_trans ?_ h) hp.le).trans_eq he
    rw [abs_mul, abs_of_pos hω]
    exact mul_le_mul_of_nonneg_right (abs_le.mpr ⟨by linarith [Nat.cast_nonneg (α := ℝ) j.val],
      by linarith⟩) hω.le

/-- The real part of the complex Hermitian product is the planar pair dot. -/
def pairDot (u k : ℂ) : ℝ := ((star u) * k).re

/-- Multiplying both prepared pairs by the inverse center phase gives their
relative phases and preserves their dot product. -/
theorem center_demodulation (i j c ω : ℝ) (u k : ℂ) :
    let R := fun x : ℝ => Complex.exp (Complex.I * (x : ℂ))
    pairDot (R (i * ω) * u) (R (j * ω) * k) =
      pairDot (R ((i - c) * ω) * u) (R ((j - c) * ω) * k) := by
  intro R
  have shift (s : ℝ) : R ((s - c) * ω) = R (-c * ω) * R (s * ω) := by
    dsimp [R]
    rw [← Complex.exp_add]
    congr 1
    push_cast
    ring
  have unit : star (R (-c * ω)) * R (-c * ω) = 1 := by
    rw [Complex.star_def, Complex.conj_mul']
    have hn : ‖R (-c * ω)‖ = 1 := by
      change ‖Complex.exp (Complex.I * ((-c * ω : ℝ) : ℂ))‖ = 1
      rw [mul_comm Complex.I, Complex.norm_exp_ofReal_mul_I]
    rw [hn]; norm_num
  rw [shift i, shift j]
  unfold pairDot
  congr 1
  rw [mul_assoc _ _ u, mul_assoc _ _ k, star_mul (R (-c * ω))]
  calc
    _ = 1 * (star (R (i * ω) * u) * (R (j * ω) * k)) := (one_mul _).symm
    _ = _ := by rw [← unit]; ac_rfl

/-- On a frozen band the chord budget controls squared key displacement,
logit error and the enlargement of a key cluster. -/
theorem freeze_band_logit {n : ℕ} (u k δ : Fin n → ℂ) (d : Vec n)
    {η ρ K : ℝ} (hη : 0 ≤ η) (hd : ∀ j, ‖δ j‖ ≤ d j * ‖k j‖) (hmax : ∀ j, d j ≤ η)
    (hK : √(∑ j, ‖k j‖ ^ 2) ≤ K) {distOld distNew : ℝ} (hr : distOld ≤ ρ)
    (htri : distNew ≤ distOld + √(∑ j, ‖δ j‖ ^ 2)) :
    (∑ j, ‖δ j‖ ^ 2) ≤ ∑ j, (d j) ^ 2 * ‖k j‖ ^ 2 ∧
    |∑ j, pairDot (u j) (δ j)| ≤ ∑ j, d j * ‖u j‖ * ‖k j‖ ∧
    (∑ j, ‖δ j‖ ^ 2) ≤ η ^ 2 * (∑ j, ‖k j‖ ^ 2) ∧
    |∑ j, pairDot (u j) (δ j)| ≤ η * √(∑ j, ‖u j‖ ^ 2) * √(∑ j, ‖k j‖ ^ 2) ∧
    distNew ≤ ρ + η * K := by
  have sqPair (j : Fin n) {b : ℝ} (hb : ‖δ j‖ ≤ b * ‖k j‖) : ‖δ j‖ ^ 2 ≤ b ^ 2 * ‖k j‖ ^ 2 :=
    (pow_le_pow_left₀ (norm_nonneg _) hb 2).trans_eq (mul_pow ..)
  have sqBound : (∑ j, ‖δ j‖ ^ 2) ≤ η ^ 2 * (∑ j, ‖k j‖ ^ 2) := by
    rw [mul_sum]
    exact sum_le_sum fun j _ => sqPair j ((hd j).trans
      (mul_le_mul_of_nonneg_right (hmax j) (norm_nonneg _)))
  have key := Real.sqrt_le_sqrt sqBound
  rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hη] at key
  have logit : |∑ j, pairDot (u j) (δ j)| ≤ ∑ j, d j * ‖u j‖ * ‖k j‖ := by
    apply (abs_sum_le_sum_abs ..).trans
    apply sum_le_sum
    intro j _
    apply (Complex.abs_re_le_norm _).trans
    rw [norm_mul, norm_star, mul_comm (d j), mul_assoc]
    exact mul_le_mul_of_nonneg_left (hd j) (norm_nonneg _)
  refine ⟨sum_le_sum (fun j _ => sqPair j (hd j)), logit, sqBound, logit.trans ?_, htri.trans
    (add_le_add hr (key.trans (mul_le_mul_of_nonneg_left hK hη)))⟩
  calc ∑ j, d j * ‖u j‖ * ‖k j‖ ≤ ∑ j, η * (‖u j‖ * ‖k j‖) := by
         simp only [mul_assoc]
         exact sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (hmax j) (by positivity)
       _ ≤ _ := by rw [← mul_sum, mul_assoc]; gcongr; exact Real.sum_mul_le_sqrt_mul_sqrt ..

/-- Truncated harmonics on one pair satisfy the Bernstein ellipse bound. -/
theorem harmonic_ellipse (M : ℕ) {r ρ : ℝ} (hr : 0 ≤ r) (hρ : 1 < ρ) (x : ℝ) :
    |Real.exp (r * Real.cos x) - ((∑ m ∈ range (M + 1),
      2 * besselI r m * Real.cos (m * x)) - besselI r 0)| ≤
      2 * Real.exp (r * (ρ + ρ⁻¹) / 2) / (ρ ^ M * (ρ - 1)) := by
  simpa [Cpoly, Polynomial.eval_finsetSum, Polynomial.Chebyshev.T_real_cos] using
    (exp_cheb_ellipse M hr hρ).2 (Real.cos x) ⟨Real.neg_one_le_cos _, Real.cos_le_one _⟩

private def expTerm (a : ℝ) (k : ℕ) := a ^ k / k.factorial

private theorem coeff_sum {r : ℝ} (hr : 0 ≤ r) (n : ℕ) :
    HasSum (fun k => expTerm (r / 2) (k + n) * expTerm (r / 2) k) (besselI r n) := by
  have h : Summable (expTerm (r / 2)) := NormedSpace.expSeries_div_summable _
  have pos k : 0 ≤ expTerm (r / 2) k := by dsimp [expTerm]; positivity
  exact ((h.mul_of_nonneg h pos pos).comp_injective (i := fun k : ℕ => (k + n, k))
    (fun _ _ eqn => congrArg Prod.snd eqn)).hasSum

private theorem coeff_nn {r : ℝ} (hr : 0 ≤ r) (n : ℕ) : 0 ≤ besselI r n :=
  (coeff_sum hr n).nonneg (fun k => by dsimp [expTerm]; positivity)

private theorem coeff_pos {r : ℝ} (hr : 0 < r) (n : ℕ) : 0 < besselI r n := by
  have h := coeff_sum hr.le n
  have low := h.summable.le_tsum 0 (fun k _ => show 0 ≤ expTerm (r / 2) (k + n) * expTerm (r / 2) k by
    dsimp [expTerm]; positivity)
  rw [h.tsum_eq] at low
  exact lt_of_lt_of_le (by dsimp [expTerm]; positivity) low

private theorem coeff_ratio {r : ℝ} (hr : 0 ≤ r) (m : ℕ) :
    besselI r (m + 1) ≤ (r / 2 / (m + 1)) * besselI r m := by
  apply hasSum_le _ (coeff_sum hr _) ((coeff_sum hr m).mul_left _)
  intro k
  rw [← mul_assoc]
  apply mul_le_mul_of_nonneg_right _ (by dsimp [expTerm]; positivity)
  dsimp [expTerm]
  rw [← Nat.add_assoc, pow_succ, Nat.factorial_succ]
  push_cast
  have hk : 0 < (k : ℝ) + m + 1 := by positivity
  have hm : 0 < (m : ℝ) + 1 := by positivity
  field_simp
  nlinarith only [mul_nonneg (Nat.cast_nonneg (α := ℝ) k)
    (mul_nonneg (pow_nonneg (show 0 ≤ r / 2 by positivity) (k + m)) hr)]

private theorem factorial_growth (n k : ℕ) :
    n.factorial * (n + 1) ^ k ≤ (k + n).factorial := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Nat.succ_add, Nat.factorial_succ, pow_succ, ← Nat.mul_assoc, Nat.mul_comm (k + n + 1)]
    exact Nat.mul_le_mul ih (by omega)

private theorem coeff_first {r : ℝ} (hr : 0 ≤ r) (n : ℕ) :
    besselI r n ≤ expTerm (r / 2) n * Real.exp ((r / 2) ^ 2 / (n + 1)) := by
  let a := r / 2
  have ha : 0 ≤ a := by dsimp [a]; positivity
  have hs := (NormedSpace.expSeries_div_hasSum_exp (a ^ 2 / (n + 1))).mul_left (expTerm a n)
  rw [← Real.exp_eq_exp_ℝ] at hs
  apply hasSum_le _ (coeff_sum hr n) hs
  intro k
  change expTerm a (k + n) * expTerm a k ≤ expTerm a n * ((a ^ 2 / (n + 1)) ^ k / k.factorial)
  have hfac : (n.factorial : ℝ) * ((n : ℝ) + 1) ^ k ≤ (k + n).factorial := by exact_mod_cast factorial_growth n k
  dsimp [expTerm]
  rw [pow_add, div_pow (a ^ 2), pow_right_comm a 2, sq]
  calc _ = (a ^ n * a ^ k * a ^ k / k.factorial) / (k + n).factorial := by ring
       _ ≤ (a ^ n * a ^ k * a ^ k / k.factorial) / (n.factorial * ((n : ℝ) + 1) ^ k) :=
         div_le_div_of_nonneg_left (by positivity) (by positivity) hfac
       _ = _ := by ring

open Filter
open scoped Topology

private theorem trunc_limit {r : ℝ} (hr : 0 ≤ r) (x : ℝ) :
    Tendsto (fun M => (Cpoly r M).eval (Real.cos x)) atTop (𝓝 (Real.exp (r * Real.cos x))) := by
  let c := 2 * Real.exp (r * (2 + (2 : ℝ)⁻¹) / 2)
  have lim := (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num : (0 : ℝ) ≤ 2⁻¹)
    (by norm_num : (2 : ℝ)⁻¹ < 1)).const_mul c
  rw [mul_zero] at lim
  apply tendsto_iff_norm_sub_tendsto_zero.mpr
  apply squeeze_zero (fun _ => norm_nonneg _) _ lim
  intro M
  have h := (exp_cheb_ellipse M hr (by norm_num : (1 : ℝ) < 2)).2 (Real.cos x)
    ⟨Real.neg_one_le_cos _, Real.cos_le_one _⟩
  rw [Real.norm_eq_abs, abs_sub_comm]
  simpa [c, div_eq_mul_inv, show (2 : ℝ) - 1 = 1 by norm_num] using h

/-- The first omitted Bessel coefficient controls a geometric tail. Its exact
uniform absolute error occurs at phase zero and satisfies the factorial bound. -/
theorem bessel_tail_factorial (M : ℕ) {r : ℝ} (hr : 0 ≤ r)
    (hsmall : r < 2 * ((M : ℝ) + 2)) :
    let n := M + 1
    let q := r / 2 / ((n : ℝ) + 1)
    let tail := ∑' k : ℕ, 2 * besselI r (n + k)
    (∀ m : ℕ, besselI r (m + 1) ≤ (r / 2 / (m + 1)) * besselI r m) ∧
    besselI r n ≤ (r / 2) ^ n / n.factorial * Real.exp ((r / 2) ^ 2 / (n + 1)) ∧
    (∀ x, |Real.exp (r * Real.cos x) - (Cpoly r M).eval (Real.cos x)| ≤ tail) ∧
    Real.exp r - (Cpoly r M).eval 1 = tail ∧
    tail ≤ 2 * (r / 2) ^ n / n.factorial * Real.exp ((r / 2) ^ 2 / (n + 1)) / (1 - q) := by
  intro n q tail
  have hq : 0 ≤ q := by dsimp [q]; positivity
  have hq₁ : q < 1 := by
    apply (div_lt_one (by positivity : (0 : ℝ) < n + 1)).mpr
    dsimp [n]; push_cast; linarith
  have geom := (hasSum_geometric_of_lt_one hq hq₁).mul_left (2 * besselI r n)
  have major (k : ℕ) : besselI r (n + k) ≤ besselI r n * q ^ k := by
    induction k with
    | zero => simp
    | succ k ih =>
      apply (coeff_ratio hr (n + k)).trans
      rw [pow_succ, ← mul_assoc, mul_comm _ q]
      exact mul_le_mul (div_le_div_of_nonneg_left (show 0 ≤ r / 2 by positivity) (by positivity)
        (by push_cast; linarith [Nat.cast_nonneg (α := ℝ) k])) ih (coeff_nn hr _) hq
  have maj k : 2 * besselI r (n + k) ≤ 2 * besselI r n * q ^ k := by linarith only [major k]
  have nn k : 0 ≤ 2 * besselI r (n + k) := by linarith [coeff_nn hr (n + k)]
  have summ := Summable.of_nonneg_of_le nn maj geom.summable
  have termBound (x : ℝ) (k : ℕ) : ‖2 * besselI r (n + k) * Real.cos ((n + k : ℕ) * x)‖ ≤ 2 * besselI r (n + k) := by
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (nn k)]
    exact mul_le_of_le_one_right (nn _) (Real.abs_cos_le_one _)
  have rem (x : ℝ) :
      HasSum (fun k => 2 * besselI r (n + k) * Real.cos ((n + k : ℕ) * x))
        (Real.exp (r * Real.cos x) - (Cpoly r M).eval (Real.cos x)) := by
    apply (summ.of_norm_bounded (termBound x)).hasSum_iff_tendsto_nat.mpr
    have lim := ((trunc_limit hr x).comp (tendsto_add_atTop_nat M)).sub_const
      ((Cpoly r M).eval (Real.cos x))
    apply lim.congr
    intro k
    simp only [Function.comp_apply, Cpoly, Polynomial.eval_sub, Polynomial.eval_finsetSum,
      Polynomial.eval_mul, Polynomial.eval_C, Polynomial.Chebyshev.T_real_cos, Int.cast_natCast]
    rw [show k + M + 1 = (M + 1) + k by omega, sum_range_add]
    dsimp [n]
    ring
  refine ⟨coeff_ratio hr, coeff_first hr n, fun x => ?_, ?_, ?_⟩
  · exact (rem x).norm_le_of_bounded summ.hasSum (termBound x)
  · simpa [tail] using (rem 0).tsum_eq.symm
  · apply (hasSum_le maj summ.hasSum geom).trans
    rw [← div_eq_mul_inv]
    apply div_le_div_of_nonneg_right _ (by linarith)
    have h := coeff_first hr n
    dsimp only [expTerm] at h
    calc 2 * besselI r n ≤ 2 * ((r / 2) ^ n / n.factorial * Real.exp ((r / 2) ^ 2 / (n + 1))) :=
           mul_le_mul_of_nonneg_left h (by norm_num)
         _ = _ := by ring

/-! ## Oscillators and product spectra -/

/-- Direct oscillatory convolution over an inclusive prefix. -/
def oscillator (z : ℂ) (x : ℕ → ℂ) (i : ℕ) : ℂ :=
  ∑ j ∈ range (i + 1), z ^ (i - j) * x j

/-- Advancing the oscillator multiplies the previous state and adds the new payload. -/
theorem oscillator_prefix_succ (z : ℂ) (x : ℕ → ℂ) (i : ℕ) :
    oscillator z x (i + 1) = z * oscillator z x i + x (i + 1) := by
  simp only [oscillator, sum_range_succ (n := i + 1), Nat.sub_self, pow_zero, one_mul, mul_sum]
  congr 1
  apply sum_congr rfl
  intro j hj
  rw [show i + 1 - j = (i - j) + 1 by have := mem_range.mp hj; omega, pow_succ']
  ring

/-- The matrix of a product kernel on a Cartesian grid. -/
def gridProduct {J d : ℕ} {R : Type*} [CommMonoid R]
    (K : Fin J → Matrix (Fin d) (Fin d) R) :
    Matrix (Fin J → Fin d) (Fin J → Fin d) R := Matrix.of fun x y => ∏ t, K t (x t) (y t)

private theorem grid_mul {J d : ℕ} {R : Type*} [CommSemiring R]
    (A B : Fin J → Matrix (Fin d) (Fin d) R) :
    gridProduct A * gridProduct B = gridProduct (fun t => A t * B t) := by
  ext x y
  simp only [gridProduct, Matrix.of_apply, Matrix.mul_apply, ← prod_mul_distrib]
  exact (Fintype.prod_sum (fun t j => A t (x t) j * B t j (y t))).symm

private theorem grid_diagonal {J d : ℕ} {R : Type*} [CommSemiring R] (a : Fin J → Fin d → R) :
    gridProduct (fun t => Matrix.diagonal (a t)) = Matrix.diagonal (fun x => ∏ t, a t (x t)) := by
  ext x y
  simp only [gridProduct, Matrix.of_apply, Matrix.diagonal_apply, prod_ite_zero,
    mem_univ, forall_const, ← funext_iff]

private theorem grid_unit {J d : ℕ} {R : Type*} [Field R]
    (A : Fin J → Matrix (Fin d) (Fin d) R) (h : ∀ t, IsUnit (A t)) :
    IsUnit (gridProduct A) := by
  apply isUnit_iff_exists_inv.mpr
  refine ⟨gridProduct (fun t => (A t)⁻¹), ?_⟩
  rw [grid_mul]
  simp_rw [Matrix.mul_nonsing_inv _ ((A _).isUnit_iff_isUnit_det.mp (h _))]
  simpa using grid_diagonal (R := R) (J := J) (d := d) (fun _ _ => 1)

/-- The signed Fourier character matrix on the roots of unity with orders
running from `-M` through `M`. -/
def signedFourier (M : ℕ) : Matrix (Fin (2 * M + 1)) (Fin (2 * M + 1)) ℂ :=
  let ζ := Complex.exp (2 * Real.pi * Complex.I / (2 * M + 1 : ℕ))
  Matrix.of fun i k => (ζ ^ i.val) ^ ((k.val : ℤ) - (M : ℤ))

private theorem fourier_unit (M : ℕ) : IsUnit (signedFourier M) := by
  let d := 2 * M + 1
  let ζ := Complex.exp (2 * Real.pi * Complex.I / (d : ℂ))
  let z := fun i : Fin d => ζ ^ i.val
  have hz (i : Fin d) : z i ≠ 0 := pow_ne_zero _ (Complex.exp_ne_zero _)
  have inj : Function.Injective z := fun i j h => Fin.ext
    ((Complex.isPrimitiveRoot_exp d (by dsimp [d]; omega)).injOn_pow
      (mem_range.mpr i.isLt) (mem_range.mpr j.isLt) h)
  let D := Matrix.diagonal (fun i => (z i ^ M)⁻¹)
  have eqn : signedFourier M = D * Matrix.vandermonde z := by
    ext i k
    rw [Matrix.diagonal_mul]
    change (z i) ^ ((k.val : ℤ) - (M : ℤ)) = _ * z i ^ k.val
    rw [zpow_sub₀ (hz i)]
    simp [div_eq_mul_inv, mul_comm]
  rw [eqn]
  apply IsUnit.mul
  · apply D.isUnit_iff_isUnit_det.mpr
    simp [D, Matrix.det_diagonal, isUnit_iff_ne_zero, prod_ne_zero_iff, hz]
  · exact (Matrix.vandermonde z).isUnit_iff_isUnit_det.mpr
      (isUnit_iff_ne_zero.mpr (Matrix.det_vandermonde_ne_zero_iff.mpr inj))

/-- The product of the finite, signed harmonic expansions evaluated at query
and key phases on a torus. -/
def torusKernel {J : ℕ} (M : ℕ) (r : Vec J) (x y : Fin J → ℂ) : ℂ :=
  ∏ t, ∑ k : Fin (2 * M + 1), x t ^ ((k.val : ℤ) - M) *
    (besselI (r t) ((k.val : ℤ) - M).natAbs : ℂ) * star (y t ^ ((k.val : ℤ) - M))

/-- Feature widths giving exact separation on all unit phases. -/
def torusWidths {J : ℕ} (M : ℕ) (r : Vec J) : Set ℕ :=
  {n | ∃ Q K : (Fin J → ℂ) → Fin n → ℂ, ∀ x y,
    (∀ t, ‖x t‖ = 1) → (∀ t, ‖y t‖ = 1) →
    torusKernel M r x y = ∑ i, Q x i * K y i}

/-- The torus kernel has one necessary and sufficient feature for each signed
multi-index. A grid of roots of unity realizes the same rank on a finite matrix. -/
theorem product_torus_rank {J : ℕ} (M : ℕ) (r : Vec J) (hr : ∀ t, 0 < r t) :
    let F := signedFourier M
    let D := fun t => Matrix.diagonal (fun k : Fin (2 * M + 1) =>
      (besselI (r t) ((k.val : ℤ) - (M : ℤ)).natAbs : ℂ))
    let K := gridProduct (fun t => F * D t * Fᴴ)
    K = gridProduct (fun _ : Fin J => F) * gridProduct D * gridProduct (fun _ : Fin J => Fᴴ) ∧
    K.rank = (2 * M + 1) ^ J ∧ IsLeast (torusWidths M r) ((2 * M + 1) ^ J) := by
  intro F D K
  refine ⟨by rw [grid_mul, grid_mul], ?_⟩
  have unitF := fourier_unit M
  have hD (t : Fin J) : IsUnit (D t) := by
    apply (D t).isUnit_iff_isUnit_det.mpr
    rw [isUnit_iff_ne_zero, Matrix.det_diagonal]
    exact prod_ne_zero_iff.mpr fun k _ => Complex.ofReal_ne_zero.mpr (coeff_pos (hr t) _).ne'
  have rankK : K.rank = (2 * M + 1) ^ J := by
    rw [Matrix.rank_of_isUnit K (grid_unit _ (fun t => (unitF.mul (hD t)).mul
      (F.isUnit_conjTranspose.mpr unitF)))]
    simp
  let d := 2 * M + 1
  let e := Fintype.equivFinOfCardEq (show Fintype.card (Fin J → Fin d) = d ^ J by simp)
  let Q (x : Fin J → ℂ) (v : Fin J → Fin d) :=
    ∏ t, x t ^ (((v t).val : ℤ) - M) * (besselI (r t) (((v t).val : ℤ) - M).natAbs : ℂ)
  let B (y : Fin J → ℂ) (v : Fin J → Fin d) := ∏ t, star (y t ^ (((v t).val : ℤ) - M))
  refine ⟨rankK, ⟨⟨fun x i => Q x (e.symm i), fun y i => B y (e.symm i), ?_⟩, ?_⟩⟩
  · intro x y _ _
    rw [e.symm.sum_comp (fun v => Q x v * B y v), torusKernel, Fintype.prod_sum]
    exact sum_congr rfl fun _ _ => prod_mul_distrib
  · rintro n ⟨q, b, fac⟩
    let ζ := Complex.exp (2 * Real.pi * Complex.I / (d : ℂ))
    let point (x : Fin J → Fin d) (t : Fin J) := ζ ^ (x t).val
    have normζ : ‖ζ‖ = 1 := by
      change ‖Complex.exp (2 * Real.pi * Complex.I / (d : ℂ))‖ = 1
      have arg : 2 * (Real.pi : ℂ) * Complex.I / (d : ℂ) = ((2 * Real.pi / (d : ℝ) : ℝ) : ℂ) * Complex.I := by
        push_cast; ring
      rw [arg, Complex.norm_exp_ofReal_mul_I]
    have unit (x : Fin J → Fin d) (t : Fin J) : ‖point x t‖ = 1 := by simp [point, normζ]
    let L := Matrix.of fun x i => q (point x) i
    let R := Matrix.of fun i y => b (point y) i
    have hK : K = L * R := by
      ext x y
      apply Eq.trans _ (fac (point x) (point y) (unit x) (unit y))
      change (∏ t, (F * D t * Fᴴ) (x t) (y t)) = _
      apply prod_congr rfl
      intro t _
      rw [Matrix.mul_apply]
      simp only [D, Matrix.mul_diagonal, Matrix.conjTranspose_apply, F, signedFourier,
        Matrix.of_apply, point, ζ, d]
    rw [← rankK, hK]
    exact (Matrix.rank_mul_le_left ..).trans (by simpa using L.rank_le_card_width)

/-- Base-ten digit sums after translating each signed digit by the same budget.
One recursion step appends the least significant digit. -/
def decimalSums (M : ℕ) : ℕ → Finset ℕ
  | 0 => {0}
  | q + 1 => ((decimalSums M q) ×ˢ range (2 * M + 1)).image (fun p => 10 * p.1 + p.2)

private def repunit (q : ℕ) := ∑ i ∈ range q, 10 ^ i

private theorem rep_succ (q : ℕ) : repunit (q + 1) = 10 * repunit q + 1 := by
  unfold repunit
  rw [sum_range_succ', mul_sum]
  simp only [pow_zero, pow_succ']

private theorem small_digits {M : ℕ} (hM : M ≤ 4) (q : ℕ) :
    (decimalSums M q).card = (2 * M + 1) ^ q := by
  induction q with
  | zero => simp [decimalSums]
  | succ q ih =>
    rw [decimalSums, card_image_iff.mpr ?_, card_product, card_range, ih, pow_succ]
    rintro ⟨a, b⟩ hab ⟨c, d⟩ hcd eqn
    have hb := mem_range.mp (mem_product.mp hab).2
    have hd := mem_range.mp (mem_product.mp hcd).2
    change 10 * a + b = 10 * c + d at eqn
    exact Prod.ext (by dsimp; omega) (by dsimp; omega)

private theorem large_digits {M : ℕ} (hM : 5 ≤ M) (q : ℕ) :
    decimalSums M q = range (2 * M * repunit q + 1) := by
  induction q with
  | zero => simp [decimalSums, repunit]
  | succ q ih =>
    ext a
    rw [decimalSums, ih, rep_succ, mem_image, mem_range]
    let top := 2 * M * repunit q
    have step : 2 * M * (10 * repunit q + 1) = 10 * top + 2 * M := by dsimp [top]; ring
    rw [step]
    constructor
    · rintro ⟨⟨x, y⟩, h, rfl⟩
      obtain ⟨hx, hy⟩ := mem_product.mp h
      change x ∈ range (top + 1) at hx
      simp only [mem_range] at hx hy
      dsimp; omega
    · intro ha
      let x := min (a / 10) top
      refine ⟨(x, a - 10 * x), mem_product.mpr ⟨mem_range.mpr (Nat.lt_succ_of_le (min_le_right ..)),
        mem_range.mpr ?_⟩, ?_⟩
      · dsimp [x]
        omega
      · dsimp [x]
        omega

private theorem decimal_count (M q : ℕ) : (decimalSums M q).card =
    if M ≤ 4 then (2 * M + 1) ^ q else 1 + 2 * M * ((10 ^ q - 1) / 9) := by
  split_ifs with h
  · exact small_digits h q
  · rw [large_digits (by omega : 5 ≤ M), card_range, Nat.add_comm _ 1]
    simp [repunit, Nat.geomSum_eq (by decide : 2 ≤ 10)]

private theorem ten_basis {y : ℝ} (hy : y ^ 8 = 10) :
    LinearIndependent ℚ (fun a : Fin 8 => y ^ a.val) := by
  let f : Polynomial ℤ := Polynomial.X ^ 8 - Polynomial.C 10
  let P : Ideal ℤ := Ideal.span {2}
  have hp : P.IsPrime := (Ideal.span_singleton_prime (by norm_num)).mpr Int.prime_two
  have hm : f.Monic := Polynomial.monic_X_pow_sub_C _ (by decide)
  have hd : f.natDegree = 8 := Polynomial.natDegree_X_pow_sub_C
  have eisen := hm.isEisensteinAt_of_mem_of_notMem hp.ne_top (by
    intro n hn
    rw [hd] at hn
    by_cases h : n = 0
    · subst n; norm_num [f, P, Ideal.mem_span_singleton]
    · simp only [f, Polynomial.coeff_sub, Polynomial.coeff_X_pow, Polynomial.coeff_C,
        ite_eq_right (Nat.ne_of_lt hn), ite_eq_right h,
        sub_zero, Ideal.zero_mem]) (by
    norm_num [f, P, Ideal.span_singleton_pow, Ideal.mem_span_singleton])
  have ir := (Polynomial.IsPrimitive.Int.irreducible_iff_irreducible_map_cast hm.isPrimitive).mp
    (eisen.irreducible hp hm.isPrimitive (by omega))
  have ir' : Irreducible ((Polynomial.X:Polynomial ℚ) ^ 8 - Polynomial.C 10) := by
    convert ir using 1
    simp [f]
    exact map_natCast (Polynomial.C : ℚ →+* Polynomial ℚ) 10
  have hmin := minpoly.eq_of_irreducible_of_monic (x := y) ir' (by simp [hy])
    (Polynomial.monic_X_pow_sub_C _ (by decide))
  have dim : (minpoly ℚ y).natDegree = 8 := by rw [← hmin, Polynomial.natDegree_X_pow_sub_C]
  exact (linearIndependent_pow (K := ℚ) y).comp (Fin.cast dim.symm) (Fin.cast_injective _)

/-- Angular frequency represented by eight translated decimal sums. Class
`a` contains `q a` pairs with indices `a, a+8, ...` and first frequency
`y^(-a)`, where `y` is the positive eighth root of ten. -/
def groupedAngle (y : ℝ) (q : Fin 8 → ℕ) (M : ℕ) (u : Fin 8 → ℕ) : ℝ :=
  (∑ a : Fin 8, (((u a : ℚ) - M * repunit (q a)) / 10 ^ (q a - 1) : ℚ) • y ^ (7 - a.val)) / y ^ 7

private theorem group_inj {y : ℝ} (hy : y ^ 8 = 10) (q : Fin 8 → ℕ) (M : ℕ) :
    Function.Injective (groupedAngle y q M) := by
  have hy0 : y ≠ 0 := by rintro rfl; norm_num at hy
  let d (u : Fin 8 → ℕ) (a : Fin 8) : ℚ := ((u a : ℚ) - M * repunit (q a)) / 10 ^ (q a - 1)
  have lin : LinearIndependent ℚ (fun a : Fin 8 => y ^ (7 - a.val)) :=
    by
      convert (ten_basis hy).comp Fin.rev Fin.rev_injective using 1
      funext a
      change y ^ (7 - a.val) = y ^ (8 - (a.val + 1))
      congr 1; omega
  intro u v eqn
  have h : ∑ a, d u a • y ^ (7 - a.val) = ∑ a, d v a • y ^ (7 - a.val) :=
    (div_left_inj' (pow_ne_zero 7 hy0)).mp eqn
  funext a
  have eqd := Fintype.linearIndependent_iffₛ.mp lin (d u) (d v) h a
  dsimp only [d] at eqd
  have eqn' := (div_left_inj' (by positivity : (10 : ℚ) ^ (q a - 1) ≠ 0)).mp eqd
  exact_mod_cast (sub_left_inj.mp eqn')

private theorem integral_angle {y : ℝ} (hy : y ^ 8 = 10) (q : Fin 8 → ℕ) (M : ℕ)
    (u : Fin 8 → ℕ) : IsIntegral ℚ (groupedAngle y q M u) := by
  have hyI : IsIntegral ℚ y := IsIntegral.of_pow (by decide : 0 < 8)
    (hy ▸ (show IsIntegral ℚ (10 : ℝ) from isIntegral_algebraMap (x := (10 : ℚ))))
  have hy0 : y ≠ 0 := by rintro rfl; norm_num at hy
  have inv : (y ^ 7)⁻¹ = (1 / 10 : ℚ) • y := by
    simp only [Rat.smul_def, Rat.cast_div, Rat.cast_one, Rat.cast_ofNat]
    field_simp
    linarith only [hy]
  rw [groupedAngle, div_eq_mul_inv, inv]
  apply IsIntegral.mul _ (IsIntegral.smul _ hyI)
  apply (integralClosure ℚ ℝ).sum_mem
  intro a _
  exact IsIntegral.smul _ (hyI.pow _)

/-! ## The period exclusion for sampled modes

The Hermite approximation uses proofs from Mathlib, copyright (c) 2022
Yuyang Zhao, released under the Apache 2.0 license, from `Algebra.Polynomial.SumIteratedDerivative` and
`NumberTheory.Transcendental.Lindemann.AnalyticalPart`. Summing over subsets
of Galois conjugates turns a putative algebraic period into a nonzero integer
whose absolute value tends to zero.
-/

namespace Period

open Polynomial
open scoped Nat

variable {R S : Type*}

section Semiring

variable [Semiring R] [Semiring S]

private def sumIDeriv : R[X] →ₗ[R] R[X] :=
  Finsupp.lsum ℕ (fun _ ↦ LinearMap.id) ∘ₗ derivativeFinsupp

private theorem sumIDeriv_apply (p : R[X]) :
    sumIDeriv p = ∑ i ∈ range (p.natDegree + 1), derivative^[i] p := by
  dsimp [sumIDeriv]
  exact Finsupp.sum_of_support_subset _ (by simp) _ (by simp)

private theorem sumIDeriv_apply_of_le {p : R[X]} {n : ℕ} (hn : p.natDegree ≤ n) :
    sumIDeriv p = ∑ i ∈ range (n + 1), derivative^[i] p := by
  dsimp [sumIDeriv]
  exact Finsupp.sum_of_support_subset _ (by simp [hn]) _ (by simp)

private theorem sumIDeriv_map (p : R[X]) (f : R →+* S) :
    sumIDeriv (p.map f) = (sumIDeriv p).map f := by
  let n := max (p.map f).natDegree p.natDegree
  rw [sumIDeriv_apply_of_le (le_max_left _ _ : _ ≤ n)]
  rw [sumIDeriv_apply_of_le (le_max_right _ _ : _ ≤ n)]
  simp_rw [Polynomial.map_sum, iterate_derivative_map p f]

private theorem sumIDeriv_eq_self_add (p : R[X]) : sumIDeriv p = p + derivative (sumIDeriv p) := by
  rw [sumIDeriv_apply, derivative_sum, sum_range_succ', sum_range_succ,
    add_comm, ← add_zero (Finset.sum _ _)]
  simp_rw [← Function.iterate_succ_apply' derivative, Nat.succ_eq_add_one,
    Function.iterate_zero_apply, iterate_derivative_eq_zero (Nat.lt_succ_self _)]

private theorem exists_iterate_derivative_eq_factorial_smul (p : R[X]) (k : ℕ) :
    ∃ gp : R[X], gp.natDegree ≤ p.natDegree - k ∧ derivative^[k] p = k ! • gp := by
  refine ⟨_, (natDegree_sum_le _ _).trans ?_, iterate_derivative_eq_factorial_smul_sum p k⟩
  rw [fold_max_le]
  refine ⟨Nat.zero_le _, fun i hi => ?_⟩
  dsimp only [Function.comp]
  exact (natDegree_C_mul_le _ _).trans <| (natDegree_X_pow_le _).trans <|
    (le_natDegree_of_mem_supp _ hi).trans <| natDegree_iterate_derivative _ _

end Semiring

section CommSemiring

variable [CommSemiring R] {A : Type*} [CommRing A] [Algebra R A]

private theorem aeval_iterate_derivative_of_lt (p : R[X]) (q : ℕ) (r : A) {p' : A[X]}
    (hp : p.map (algebraMap R A) = (X - C r) ^ q * p') {k : ℕ} (hk : k < q) :
    aeval r (derivative^[k] p) = 0 := by
  have h (x) : (X - C r) ^ (q - (k - x)) = (X - C r) ^ 1 * (X - C r) ^ (q - (k - x) - 1) := by
    rw [← pow_add, add_tsub_cancel_of_le]
    rw [Nat.lt_iff_add_one_le] at hk
    exact (le_tsub_of_add_le_left hk).trans (tsub_le_tsub_left (tsub_le_self : _ ≤ k) _)
  rw [aeval_def, eval₂_eq_eval_map, ← iterate_derivative_map]
  simp_rw [hp, iterate_derivative_mul, iterate_derivative_X_sub_pow, ← smul_mul_assoc, smul_smul,
    h, ← mul_smul_comm, mul_assoc, ← mul_sum, eval_mul, pow_one, eval_sub, eval_X, eval_C, sub_self,
    zero_mul]

private theorem aeval_iterate_derivative_self (p : R[X]) (q : ℕ) (r : A) {p' : A[X]}
    (hp : p.map (algebraMap R A) = (X - C r) ^ q * p') :
    aeval r (derivative^[q] p) = q ! • p'.eval r := by
  have h (x) (h : 1 ≤ x) (h' : x ≤ q) :
      (X - C r) ^ (q - (q - x)) = (X - C r) ^ 1 * (X - C r) ^ (q - (q - x) - 1) := by
    rw [← pow_add, add_tsub_cancel_of_le]
    rwa [tsub_tsub_cancel_of_le h']
  rw [aeval_def, eval₂_eq_eval_map, ← iterate_derivative_map]
  simp_rw [hp, iterate_derivative_mul, iterate_derivative_X_sub_pow, ← smul_mul_assoc, smul_smul]
  rw [sum_range_succ', Nat.choose_zero_right, one_mul, tsub_zero, Nat.descFactorial_self, tsub_self,
    pow_zero, smul_mul_assoc, one_mul, Function.iterate_zero_apply, eval_add, eval_smul]
  convert! zero_add _
  rw [eval_finsetSum]
  apply sum_eq_zero
  intro x hx
  rw [h (x + 1) le_add_self (Nat.add_one_le_iff.mpr (mem_range.mp hx)), pow_one,
    eval_mul, eval_smul, eval_mul, eval_sub, eval_X, eval_C, sub_self, zero_mul,
    smul_zero, zero_mul]

variable (A)

private theorem aeval_iterate_derivative_of_ge (p : R[X]) (q : ℕ) {k : ℕ} (hk : q ≤ k) :
    ∃ gp : R[X], gp.natDegree ≤ p.natDegree - k ∧
      ∀ r : A, aeval r (derivative^[k] p) = q ! • aeval r gp := by
  obtain ⟨p', p'_le, hp'⟩ := exists_iterate_derivative_eq_factorial_smul p k
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hk
  refine ⟨((q + k).descFactorial k : R[X]) * p', (natDegree_C_mul_le _ _).trans p'_le, fun r => ?_⟩
  simp_rw [hp', nsmul_eq_mul, map_mul, map_natCast, ← mul_assoc, ← Nat.cast_mul,
    Nat.add_descFactorial_eq_ascFactorial, Nat.factorial_mul_ascFactorial]

private theorem aeval_sumIDeriv_eq_eval (p : R[X]) (r : A) :
    aeval r (sumIDeriv p) = eval r (sumIDeriv (map (algebraMap R A) p)) := by
  rw [aeval_def, eval, sumIDeriv_map, eval₂_map, RingHom.id_comp]

private theorem aeval_sumIDeriv (p : R[X]) (q : ℕ) :
    ∃ gp : R[X], gp.natDegree ≤ p.natDegree - q ∧
      ∀ (r : A), (X - C r) ^ q ∣ p.map (algebraMap R A) →
        aeval r (sumIDeriv p) = q ! • aeval r gp := by
  have h (k) :
      ∃ gp : R[X], gp.natDegree ≤ p.natDegree - q ∧
        ∀ (r : A), (X - C r) ^ q ∣ p.map (algebraMap R A) →
          aeval r (derivative^[k] p) = q ! • aeval r gp := by
    cases lt_or_ge k q with
    | inl hk =>
      use 0
      rw [natDegree_zero]
      use Nat.zero_le _
      intro r ⟨p', hp⟩
      rw [map_zero, smul_zero, aeval_iterate_derivative_of_lt p q r hp hk]
    | inr hk =>
      obtain ⟨gp, gp_le, h⟩ := aeval_iterate_derivative_of_ge A p q hk
      exact ⟨gp, gp_le.trans (tsub_le_tsub_left hk _), fun r _ => h r⟩
  choose c h using h
  choose c_le hc using h
  refine ⟨(range (p.natDegree + 1)).sum c, ?_, ?_⟩
  · refine (natDegree_sum_le _ _).trans ?_
    rw [fold_max_le]
    exact ⟨Nat.zero_le _, fun i _ => c_le i⟩
  intro r ⟨p', hp⟩
  rw [sumIDeriv_apply, map_sum]; simp_rw [hc _ r ⟨_, hp⟩, map_sum, smul_sum]

private theorem aeval_sumIDeriv_of_pos [Nontrivial A] [NoZeroDivisors A] (p : R[X]) {q : ℕ} (hq : 0 < q)
    (inj_amap : Function.Injective (algebraMap R A)) :
    ∃ gp : R[X], gp.natDegree ≤ p.natDegree - q ∧
      ∀ (r : A) {p' : A[X]},
        p.map (algebraMap R A) = (X - C r) ^ (q - 1) * p' →
        aeval r (sumIDeriv p) = (q - 1)! • p'.eval r + q ! • aeval r gp := by
  rcases eq_or_ne p 0 with (rfl | p0)
  · use 0
    rw [natDegree_zero]
    use Nat.zero_le _
    intro r p' hp
    rw [map_zero, map_zero, smul_zero, add_zero]
    rw [Polynomial.map_zero] at hp
    replace hp := (mul_eq_zero.mp hp.symm).resolve_left ?_
    · rw [hp, eval_zero, smul_zero]
    exact fun h => X_sub_C_ne_zero r (eq_zero_of_pow_eq_zero h)
  let c k := if hk : q ≤ k then (aeval_iterate_derivative_of_ge A p q hk).choose else 0
  have c_le (k) : (c k).natDegree ≤ p.natDegree - k := by
    dsimp only [c]
    split_ifs with h
    · exact (aeval_iterate_derivative_of_ge A p q h).choose_spec.1
    · rw [natDegree_zero]; exact Nat.zero_le _
  have hc (k) (hk : q ≤ k) : ∀ (r : A), aeval r (derivative^[k] p) = q ! • aeval r (c k) := by
    simp_rw [c, dite_eq_left hk]
    exact (aeval_iterate_derivative_of_ge A p q hk).choose_spec.2
  refine ⟨∑ x ∈ Ico q (p.natDegree + 1), c x, ?_, ?_⟩
  · refine (natDegree_sum_le _ _).trans ?_
    rw [fold_max_le]
    exact ⟨Nat.zero_le _, fun i hi => (c_le i).trans (tsub_le_tsub_left (mem_Ico.mp hi).1 _)⟩
  intro r p' hp
  have : range (p.natDegree + 1) = range q ∪ Ico q (p.natDegree + 1) := by
    rw [range_eq_Ico, range_eq_Ico, Ico_union_Ico_eq_Ico hq.le]
    rw [← tsub_le_iff_right]
    calc
      q - 1 ≤ q - 1 + p'.natDegree := le_self_add
      _ = (p.map <| algebraMap R A).natDegree := by
        rw [hp, natDegree_mul, natDegree_pow, natDegree_X_sub_C, mul_one,
          ← Nat.sub_add_comm (Nat.one_le_of_lt hq)]
        · exact pow_ne_zero _ (X_sub_C_ne_zero r)
        · rintro rfl
          rw [mul_zero, Polynomial.map_eq_zero_iff inj_amap] at hp
          exact p0 hp
      _ ≤ p.natDegree := natDegree_map_le
  rw [← zero_add ((q - 1)! • p'.eval r)]
  rw [sumIDeriv_apply, map_sum, map_sum, this]
  have : range q = range (q - 1 + 1) := by rw [tsub_add_cancel_of_le (Nat.one_le_of_lt hq)]
  rw [sum_union, this, sum_range_succ]
  · congr 2
    · apply sum_eq_zero
      exact fun x hx => aeval_iterate_derivative_of_lt p _ r hp (mem_range.mp hx)
    · rw [← aeval_iterate_derivative_self _ _ _ hp]
    · rw [smul_sum, sum_congr rfl]
      intro k hk
      exact hc k (mem_Ico.mp hk).1 r
  · rw [range_eq_Ico, disjoint_iff_inter_eq_empty, eq_empty_iff_forall_notMem]
    intro x hx
    rw [mem_inter, mem_Ico, mem_Ico] at hx
    exact hx.1.2.not_ge hx.2.1

end CommSemiring

private theorem eval_sumIDeriv_of_pos
    [CommRing R] [Nontrivial R] [NoZeroDivisors R] (p : R[X]) {q : ℕ} (hq : 0 < q) :
    ∃ gp : R[X], gp.natDegree ≤ p.natDegree - q ∧
      ∀ (r : R) {p' : R[X]},
        p = ((X : R[X]) - C r) ^ (q - 1) * p' →
        eval r (sumIDeriv p) = (q - 1)! • p'.eval r + q ! • eval r gp := by
  simpa using aeval_sumIDeriv_of_pos R p hq Function.injective_id


open Complex

private theorem hasDerivAt_cexp_mul_sumIDeriv (p : ℂ[X]) (s : ℂ) (x : ℝ) :
    HasDerivAt (fun x : ℝ ↦ -(cexp (-(x • s)) * (sumIDeriv p).eval (x • s)))
      (s * (cexp (-(x • s)) * p.eval (x • s))) x := by
  have h₀ := (hasDerivAt_id' x).smul_const s
  have h₁ := h₀.fun_neg.cexp
  have h₂ := ((sumIDeriv p).hasDerivAt (x • s)).comp x h₀
  convert! (h₁.mul h₂).fun_neg using 1
  nth_rw 1 [sumIDeriv_eq_self_add p]
  simp only [one_smul, eval_add, Function.comp_apply]
  ring

private theorem integral_exp_mul_eval (p : ℂ[X]) (s : ℂ) :
    s * ∫ x in 0..1, exp (-(x • s)) * p.eval (x • s) =
      -(exp (-s) * (sumIDeriv p).eval s) + (sumIDeriv p).eval 0 := by
  rw [← intervalIntegral.integral_const_mul,
    intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun x hx => hasDerivAt_cexp_mul_sumIDeriv p s x)
      (ContinuousOn.intervalIntegrable (by fun_prop))]
  simp

private def P (f : ℂ[X]) (s : ℂ) :=
  exp s * (sumIDeriv f).eval 0 - (sumIDeriv f).eval s

private theorem P_eq_integral_exp_mul_eval (f : ℂ[X]) (s : ℂ) :
    P f s = exp s * (s * ∫ x in 0..1, exp (-(x • s)) * f.eval (x • s)) := by
  rw [integral_exp_mul_eval, mul_add, mul_neg, exp_neg, mul_inv_cancel_left₀ (exp_ne_zero s),
    neg_add_eq_sub, P]

private theorem P_algebraMap (f : ℤ[X]) (s : ℂ) :
    P (f.map <| algebraMap ℤ ℂ) s = exp s * (sumIDeriv f).eval 0 - (sumIDeriv f).aeval s := by
  simp [P, aeval_sumIDeriv_eq_eval, sumIDeriv_map]

private theorem P_le_aux (f : ℕ → ℂ[X]) (s : ℂ) (c : ℝ)
    (hc : ∀ p : ℕ, ∀ x ∈ Set.Ioc (0 : ℝ) 1, ‖(f p).eval (x • s)‖ ≤ c ^ p) :
    ∃ c' ≥ 0, ∀ p : ℕ,
      ‖P (f p) s‖ ≤
        Real.exp s.re * (Real.exp ‖s‖ * c' ^ p * ‖s‖) := by
  refine ⟨|c|, abs_nonneg _, fun p => ?_⟩
  rw [P_eq_integral_exp_mul_eval (f p) s, mul_comm s, norm_mul, norm_mul, norm_exp]
  gcongr
  rw [intervalIntegral.integral_of_le zero_le_one, ← mul_one (_ * _)]
  convert! MeasureTheory.norm_setIntegral_le_of_norm_le_const _ _
  · rw [Real.volume_real_Ioc_of_le zero_le_one, sub_zero]
  · rw [Real.volume_Ioc, sub_zero]; exact ENNReal.ofReal_lt_top
  intro x hx
  rw [norm_mul, norm_exp]
  gcongr
  · simp only [Set.mem_Ioc] at hx
    apply (re_le_norm _).trans
    rw [norm_neg, norm_smul, Real.norm_of_nonneg hx.1.le]
    exact mul_le_of_le_one_left (norm_nonneg _) hx.2
  · rw [← abs_pow]
    exact (hc p x hx).trans (le_abs_self _)

private theorem P_le (f : ℕ → ℂ[X]) (s : ℂ) (c : ℝ)
    (hc : ∀ p : ℕ, ∀ x ∈ Set.Ioc (0 : ℝ) 1, ‖(f p).eval (x • s)‖ ≤ c ^ p) :
    ∃ c' ≥ 0, ∀ p ≠ 0, ‖P (f p) s‖ ≤ c' ^ p := by
  obtain ⟨c', hc', h'⟩ := P_le_aux f s c hc; clear c hc
  let c₁ := max (Real.exp s.re) 1
  let c₂ := max (Real.exp ‖s‖) 1
  let c₃ := max ‖s‖ 1
  use c₁ * (c₂ * c' * c₃), by positivity
  intro p hp
  refine (h' p).trans ?_
  simp_rw [mul_pow]
  have le_max_one_pow {x : ℝ} : x ≤ max x 1 ^ p :=
    (max_cases x 1).elim (fun h ↦ h.1.symm ▸ le_self_pow₀ h.2 hp)
      fun h ↦ by rw [h.1, one_pow]; exact h.2.le
  gcongr <;> exact le_max_one_pow

private theorem exp_polynomial_approx_aux (f : ℤ[X]) (s : ℂ) :
    ∃ c ≥ 0, ∀ p ≠ 0, ‖P (map (algebraMap ℤ ℂ) (X ^ (p - 1) * f ^ p)) s‖ ≤ c ^ p := by
  have : Bornology.IsBounded
      ((fun x : ℝ ↦ max (x * ‖s‖) 1 * ‖aeval (x * s) f‖) '' Set.Ioc 0 1) := by
    have h :
      (fun x : ℝ ↦ max (x * ‖s‖) 1 * ‖aeval (x * s) f‖) '' Set.Ioc 0 1 ⊆
        (fun x : ℝ ↦ max (x * ‖s‖) 1 * ‖aeval (x * s) f‖) '' Set.Icc 0 1 :=
      Set.image_mono Set.Ioc_subset_Icc_self
    refine (IsCompact.image isCompact_Icc ?_).isBounded.subset h
    fun_prop
  obtain ⟨c, h⟩ := this.exists_norm_le
  simp_rw [Real.norm_eq_abs] at h
  refine P_le _ s c (fun p x hx => ?_)
  specialize h (max (x * ‖s‖) 1 * ‖aeval (x * s) f‖) (Set.mem_image_of_mem _ hx)
  grw [← h]
  simp_rw [Polynomial.map_mul, Polynomial.map_pow, map_X, eval_mul, eval_pow, eval_X, norm_mul,
    Complex.norm_pow, real_smul, norm_mul, norm_real, eval_map_algebraMap, abs_mul,
    abs_norm, mul_pow, Real.norm_of_nonneg hx.1.le]
  refine mul_le_mul_of_nonneg_right ?_ (pow_nonneg (norm_nonneg _) _)
  rw [← mul_pow, abs_of_nonneg (by positivity), max_def]
  split_ifs with hx1
  · rw [one_pow]
    exact pow_le_one₀ (mul_nonneg hx.1.le (norm_nonneg _)) hx1
  · push Not at hx1
    exact pow_le_pow_right₀ hx1.le (Nat.sub_le _ _)

private theorem exp_polynomial_approx (f : ℤ[X]) (hf : f.eval 0 ≠ 0) :
    ∃ c,
      ∀ p > (eval 0 f).natAbs, p.Prime →
        ∃ nₚ : ℤ, ¬ ↑p ∣ nₚ ∧ ∃ gₚ : ℤ[X], gₚ.natDegree ≤ p * f.natDegree - 1 ∧
          ∀ {r : ℂ}, r ∈ f.aroots ℂ →
            ‖nₚ • exp r - p • aeval r gₚ‖ ≤ c ^ p / (p - 1)! := by
  simp_rw [nsmul_eq_mul, zsmul_eq_mul]
  choose c' c'0 abs_P_le using exp_polynomial_approx_aux f
  by_cases h : f.aroots ℂ = 0
  · refine ⟨0, fun p _ pp => ⟨p + 1, ?_, 0, ?_⟩⟩ <;> simp [pp.ne_one, Int.natCast_dvd, h]
  replace h : ((f.aroots ℂ).map c').toFinset.Nonempty := by simpa
  refine ⟨((f.aroots ℂ).map c').toFinset.max' h, fun p p_gt prime_p => ?_⟩
  let h := X ^ (p - 1) * f ^ p
  obtain ⟨gₚ', -, gₚ'_eq⟩ := eval_sumIDeriv_of_pos h prime_p.pos
  refine ⟨f.eval 0 ^ p + p * gₚ'.eval 0, ?_, ?_⟩
  · rw [dvd_add_left (dvd_mul_right _ _)]
    contrapose! p_gt with h
    exact Nat.le_of_dvd (Int.natAbs_pos.mpr hf) (Int.natCast_dvd.mp (Int.Prime.dvd_pow' prime_p h))
  obtain ⟨gₚ, gₚ_le, gₚ_eq⟩ := aeval_sumIDeriv ℂ h p
  refine ⟨gₚ, ?_, ?_⟩
  · refine gₚ_le.trans ((tsub_le_tsub_right natDegree_mul_le p).trans ?_)
    rw [natDegree_X_pow, natDegree_pow, tsub_add_eq_add_tsub prime_p.one_le, tsub_right_comm,
      add_tsub_cancel_left]
  intro r hr
  rw [le_div_iff₀' (Nat.cast_pos.mpr (Nat.factorial_pos _) : (0 : ℝ) < _)]
  calc ↑(p - 1)! * ‖↑(eval 0 f ^ p + ↑p * eval 0 gₚ') * cexp r - ↑p * (aeval r) gₚ‖
    _ = ‖↑(p - 1)! * (↑(eval 0 f ^ p + ↑p * eval 0 gₚ') * cexp r - ↑p * (aeval r) gₚ)‖ := ?_
    _ = ‖(↑(p - 1)! * eval 0 f ^ p + ↑p ! * eval 0 gₚ') * cexp r - ↑p ! * (aeval r) gₚ‖ := ?_
    _ = ‖P (map (algebraMap ℤ ℂ) h) r‖ := ?_
    _ ≤ c' r ^ p := abs_P_le r p prime_p.ne_zero
    _ ≤ _ := pow_le_pow_left₀ (c'0 r) ?_ _
  · rw [norm_mul, norm_natCast]
  · rw [← Nat.mul_factorial_pred prime_p.ne_zero]
    push_cast
    ring_nf
  · specialize gₚ_eq r _
    · rw [mem_roots'] at hr
      rw [Polynomial.map_mul, f.map_pow]
      exact dvd_mul_of_dvd_right (pow_dvd_pow_of_dvd (dvd_iff_isRoot.mpr hr.2) _) _
    specialize gₚ'_eq 0 (by rw [C_0, sub_zero])
    simp_rw [nsmul_eq_mul] at gₚ_eq gₚ'_eq
    rw [P_algebraMap, gₚ_eq, gₚ'_eq, eval_pow]
    push_cast
    ring_nf
  · apply Finset.le_max'
    simpa using Multiset.mem_map_of_mem _ hr


private theorem small_prime_error (C N : ℝ) (B : ℕ) :
    ∃ p : ℕ, B < p ∧ p.Prime ∧ N * C ^ p / (p - 1).factorial < 1 := by
  have ht := (NormedSpace.expSeries_div_summable C).tendsto_atTop_zero.const_mul (N * C)
  rw [mul_zero] at ht
  obtain ⟨k, hk⟩ := eventually_atTop.mp (ht.eventually_lt_const (by norm_num : (0 : ℝ) < 1))
  obtain ⟨p, hle, hp⟩ := Nat.exists_infinite_primes (max B k + 1)
  refine ⟨p, by omega, hp, ?_⟩
  specialize hk (p - 1) (by omega)
  obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hp.ne_zero
  simpa only [Nat.succ_sub_one, pow_succ, mul_div_assoc, mul_left_comm, mul_assoc, mul_comm] using hk

private theorem no_negative_exp_sum {ι : Type*} (S : Finset ι) (z : ι → ℂ)
    (f : ℤ[X]) (hf : f.eval 0 ≠ 0) (roots : ∀ i ∈ S, z i ∈ f.aroots ℂ)
    (D : ℤ) (hD : D ≠ 0) (mass : ℕ) (hm : 0 < mass)
    (clearDenom : ∀ (g : ℤ[X]) (d : ℕ), g.natDegree ≤ d →
      ∃ b : ℤ, (D : ℂ) ^ d * ∑ i ∈ S, aeval (z i) g = b)
    (zeroSum : (∑ i ∈ S, exp (z i)) = -(mass : ℂ)) : False := by
  obtain ⟨c, hc⟩ := exp_polynomial_approx f hf
  let X := |(D : ℝ)| ^ f.natDegree * |c|
  obtain ⟨p, hp, hprime, hsmall⟩ := small_prime_error X S.card
    (max mass (max D.natAbs (f.eval 0).natAbs))
  obtain ⟨u, hpu, g, hg, happrox⟩ := hc p (by omega) hprime
  let d := p * f.natDegree
  obtain ⟨v, hv⟩ := clearDenom g d (hg.trans (Nat.sub_le ..))
  let n : ℤ := -(D ^ d * u * mass) - p * v
  have hn : n ≠ 0 := by
    intro h
    have hdvd : (p : ℤ) ∣ D ^ d * u * mass := by
      use -v
      dsimp [n] at h
      linarith only [h]
    have pp : Prime (p : ℤ) := Int.prime_iff_natAbs_prime.mpr (by simpa using hprime)
    rcases pp.dvd_mul.mp hdvd with hab | hm'
    · rcases pp.dvd_mul.mp hab with h | h
      · have := Nat.le_of_dvd (Int.natAbs_pos.mpr hD) (Int.natCast_dvd.mp (pp.dvd_of_dvd_pow h))
        omega
      · exact hpu h
    · have := Nat.le_of_dvd hm (Int.natCast_dvd_natCast.mp hm')
      omega
  let err i := (u : ℂ) * exp (z i) - (p : ℂ) * aeval (z i) g
  have eqn : (D : ℂ) ^ d * (∑ i ∈ S, err i) = n := by
    simp only [err, sum_sub_distrib, ← mul_sum, zeroSum, n, Int.cast_sub, Int.cast_neg,
      Int.cast_mul, Int.cast_pow, Int.cast_natCast]
    rw [← hv]
    ring
  have bound : ‖∑ i ∈ S, err i‖ ≤ S.card * (|c| ^ p / (p - 1).factorial) := by
    apply (norm_sum_le ..).trans
    have per i (hi : i ∈ S) : ‖err i‖ ≤ |c| ^ p / (p - 1).factorial := by
      have ha := happrox (roots i hi)
      simp only [zsmul_eq_mul, nsmul_eq_mul] at ha
      apply ha.trans
      apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
      rw [← abs_pow]
      exact le_abs_self _
    simpa using sum_le_sum per
  have low : (1 : ℝ) ≤ ‖(n : ℂ)‖ := by rw [Complex.norm_intCast]; exact_mod_cast Int.one_le_abs hn
  rw [← eqn, norm_mul, norm_pow, Complex.norm_intCast] at low
  have bad := low.trans (mul_le_mul_of_nonneg_left bound (pow_nonneg (abs_nonneg _) d))
  apply hsmall.not_ge
  apply bad.trans_eq
  dsimp [X, d]
  rw [mul_pow, Nat.mul_comm p, pow_mul]
  ring

private theorem scaled_integral {K : Type*} [Field K]
    {D : ℤ} {z : K} (hz : IsIntegral ℤ ((D:K) * z)) (g : ℤ[X]) {d : ℕ} (hd : g.natDegree ≤ d) :
    IsIntegral ℤ ((D:K) ^ d * aeval z g) := by
  rw [aeval_eq_sum_range' (Nat.lt_succ_of_le hd), mul_sum]
  apply (integralClosure ℤ K).sum_mem
  intro i hi
  have hle : i ≤ d := Nat.le_of_lt_succ (mem_range.mp hi)
  have h := ((isIntegral_intCast (R := ℤ) (B := K) (g.coeff i)).mul
    ((isIntegral_intCast D).pow (d - i))).mul (hz.pow i)
  rw [mul_pow] at h
  rw [zsmul_eq_mul, ← Nat.sub_add_cancel hle, pow_add]
  change IsIntegral ℤ _
  convert h using 1; ring

private theorem galois_exp_ne_neg_one (K : IntermediateField ℚ ℂ)
    [FiniteDimensional ℚ K] [IsGalois ℚ K] (x : K) (hx : exp (x : ℂ) = -1) : False := by
  classical
  let G := K ≃ₐ[ℚ] K
  let z (S : Finset G) : K := ∑ σ ∈ S, σ x
  let Z := univ.filter (fun S => z S = 0)
  let H := Zᶜ
  have hZ : 0 < Z.card := card_pos.mpr ⟨∅, by simp [Z, z]⟩
  have memH (S : Finset G) : S ∈ H ↔ z S ≠ 0 := by simp [H, Z]
  have sumExp : ∑ S : Finset G, exp ((z S:K) : ℂ) = 0 := by
    have prod0 : (∏ σ : G, (exp ((σ x:K) : ℂ) + 1)) = 0 :=
      prod_eq_zero (mem_univ (1:G)) (by change exp (x : ℂ) + 1 = 0; rw [hx]; ring)
    rw [prod_add_one, powerset_univ] at prod0
    simpa only [z, AddSubmonoidClass.coe_finsetSum, Complex.exp_sum] using prod0
  have zeroSum : (∑ S ∈ H, exp ((z S:K) : ℂ)) = -(Z.card : ℂ) := by
    rw [← sum_compl_add_sum Z] at sumExp
    have zeroTerms : (∑ S ∈ Z, exp ((z S:K) : ℂ)) = Z.card := by
      calc _ = ∑ _S ∈ Z, (1 : ℂ) := sum_congr rfl fun S hS => by rw [(mem_filter.mp hS).2]; simp
           _ = _ := by simp
    rw [zeroTerms] at sumExp
    exact eq_neg_of_add_eq_zero_left sumExp
  have ann (S : H) : ∃ g : ℤ[X], g.eval 0 ≠ 0 ∧ aeval (z S) g = 0 := by
    have alg := (IsFractionRing.isAlgebraic_iff ℤ ℚ K).mpr (Algebra.IsAlgebraic.isAlgebraic (z S))
    simpa only [Polynomial.coeff_zero_eq_eval_zero] using
      alg.exists_nonzero_coeff_and_aeval_eq_zero (mem_nonZeroDivisors_of_ne_zero ((memH _).mp S.2))
  choose g g0 gz using ann
  let f := ∏ S : H, g S
  have f0 : f.eval 0 ≠ 0 := by
    rw [show f.eval 0 = ∏ S : H, (g S).eval 0 from eval_prod ..]
    exact prod_ne_zero_iff.mpr fun i _ => g0 i
  have fn : f ≠ 0 := by rintro he; exact f0 (by rw [he]; simp)
  have root (S : Finset G) (hS : S ∈ H) : aeval (z S) f = 0 := by
    rw [show aeval (z S) f = ∏ j : H, aeval (z S) (g j) from map_prod ..]
    exact prod_eq_zero (mem_univ (⟨S, hS⟩ : H)) (gz ⟨S, hS⟩)
  let D := f.leadingCoeff
  apply no_negative_exp_sum H (fun S => (z S : ℂ)) f f0 _ D (Polynomial.leadingCoeff_ne_zero.mpr fn)
    Z.card hZ _ zeroSum
  · intro S hS
    apply mem_aroots.mpr
    refine ⟨fn, ?_⟩
    have h := congrArg (fun k : K => (k : ℂ)) (root S hS)
    exact (aeval_algHom_apply (K.val.restrictScalars ℤ) (z S) f).trans h
  · intro g d hd
    let b : K := (D:K) ^ d * ∑ S ∈ H, aeval (z S) g
    have integral : IsIntegral ℤ b := by
      dsimp only [b]; rw [mul_sum]
      apply (integralClosure ℤ K).sum_mem
      intro S hS
      apply scaled_integral _ g hd
      simpa only [zsmul_eq_mul] using isIntegral_leadingCoeff_smul f (z S) (root S hS)
    have fixed (τ : G) : τ b = b := by
      let e := (Equiv.mulLeft τ).finsetCongr
      have perm (S : Finset G) : z (e S) = τ (z S) := by
        simp only [e, Equiv.finsetCongr_apply, z, sum_map, map_sum]
        rfl
      dsimp only [b]; rw [map_mul, map_pow, map_intCast, map_sum]
      congr 1
      apply sum_equiv e
      · intro S
        rw [memH, memH, perm, EmbeddingLike.map_ne_zero_iff]
      · intro S _
        rw [perm]
        exact (aeval_algHom_apply (τ.restrictScalars ℤ) (z S) g).symm
    obtain ⟨q, hq⟩ := (IsGalois.mem_range_algebraMap_iff_fixed b).mpr fixed
    have hqi := isIntegral_algebraMap_iff.mp (hq ▸ integral : IsIntegral ℤ ((algebraMap ℚ K) q))
    obtain ⟨m, hm⟩ := IsIntegrallyClosed.isIntegral_iff.mp hqi
    use m
    have eqn : b = (m:K) := by rw [← hq, ← hm]; norm_cast
    have h := congrArg (K.val.restrictScalars ℤ) eqn
    change K.val b = K.val (m:K) at h
    simp only [b, map_mul, map_pow, map_intCast, map_sum] at h
    convert h using 2
    exact sum_congr rfl fun S _ => aeval_algHom_apply (K.val.restrictScalars ℤ) (z S) g

private theorem pi_transcendental : Transcendental ℚ Real.pi := by
  intro alg
  let z : ℂ := (Real.pi : ℂ) * Complex.I
  have hi : IsIntegral ℚ Complex.I := IsIntegral.of_pow (by decide : 0 < 2)
    (by rw [Complex.I_sq]; exact (isIntegral_one.neg : IsIntegral ℚ (-1 : ℂ)))
  have hz : IsIntegral ℚ z := (alg.isIntegral.algebraMap (B := ℂ)).mul hi
  let f := minpoly ℚ z
  let K := IntermediateField.adjoin ℚ (f.rootSet ℂ)
  let _ : IsSplittingField ℚ K f := IntermediateField.adjoin_rootSet_isSplittingField (IsAlgClosed.splits _)
  let _ := IsSplittingField.finiteDimensional K f
  let _ : IsGalois ℚ K := IsGalois.of_separable_splitting_field ((minpoly.irreducible hz).separable)
  have hzK : z ∈ K := IntermediateField.subset_adjoin ℚ _ (mem_rootSet.mpr
    ⟨minpoly.ne_zero hz, minpoly.aeval ℚ z⟩)
  exact galois_exp_ne_neg_one K ⟨z, hzK⟩ Complex.exp_pi_mul_I

end Period


/-- The frequency of a signed harmonic word on the base-ten rotary schedule.
The two indices give the residue modulo eight and the position within its class. -/
def wordAngle (y : ℝ) (q : Fin 8 → ℕ) (M : ℕ)
    (w : (a : Fin 8) → Fin (q a) → Fin (2 * M + 1)) : ℝ :=
  ∑ a, ∑ j, ((w a j).val - M : ℝ) * (y⁻¹) ^ (a.val + 8 * j.val)

private def wordValue {M : ℕ} : {q : ℕ} → (Fin q → Fin (2 * M + 1)) → ℕ
  | 0, _ => 0
  | q + 1, w => 10 * wordValue (Fin.init w) + (w (Fin.last q)).val

private theorem word_range (M q : ℕ) (v : ℕ) :
    v ∈ decimalSums M q ↔ ∃ w : Fin q → Fin (2 * M + 1), wordValue w = v := by
  induction q generalizing v with
  | zero =>
    simp [decimalSums, wordValue, eq_comm]
  | succ q ih =>
    constructor
    · rintro hv
      obtain ⟨⟨n, d⟩, h, rfl⟩ := mem_image.mp hv
      obtain ⟨w, hw⟩ := (ih n).mp (mem_product.mp h).1
      refine ⟨Fin.snoc w ⟨d, mem_range.mp (mem_product.mp h).2⟩, ?_⟩
      simp [wordValue, hw]
    · rintro ⟨w, rfl⟩
      exact mem_image.mpr ⟨(wordValue (Fin.init w), (w (Fin.last q)).val),
        mem_product.mpr ⟨(ih _).mpr ⟨_, rfl⟩, mem_range.mpr (w _).isLt⟩, rfl⟩

private theorem word_sum {M q : ℕ} (w : Fin q → Fin (2 * M + 1)) :
    ((wordValue w : ℚ) - M * repunit q) / 10 ^ (q - 1) =
      ∑ j, ((w j).val - M : ℚ) / 10 ^ j.val := by
  induction q with
  | zero => simp [wordValue, repunit]
  | succ q ih =>
    rw [Fin.sum_univ_castSucc, wordValue, rep_succ]
    simp only [Nat.cast_add, Nat.cast_mul, Nat.cast_one, Nat.cast_ofNat, Nat.succ_sub_one,
      Fin.val_castSucc, Fin.val_last]
    rw [show (∑ j : Fin q, ((w j.castSucc).val - M : ℚ) / 10 ^ j.val) =
      ((wordValue (Fin.init w) : ℚ) - M * repunit q) / 10 ^ (q - 1) from (ih (Fin.init w)).symm]
    cases q with
    | zero => simp [wordValue, repunit]
    | succ k => rw [Nat.succ_sub_one, pow_succ]; ring

private theorem word_angle_eq {y : ℝ} (hy : y ^ 8 = 10) (q : Fin 8 → ℕ) (M : ℕ)
    (w : (a : Fin 8) → Fin (q a) → Fin (2 * M + 1)) :
    groupedAngle y q M (fun a => wordValue (w a)) = wordAngle y q M w := by
  have hy0 : y ≠ 0 := by rintro rfl; norm_num at hy
  rw [groupedAngle, sum_div]
  apply sum_congr rfl
  intro a _
  rw [word_sum, Rat.smul_def]
  push_cast
  rw [sum_mul, sum_div]
  apply sum_congr rfl
  intro j _
  have hp : y ^ (7 - a.val) * y ^ a.val = y ^ 7 := by rw [← pow_add]; congr 1; have := a.isLt; omega
  rw [pow_add, pow_mul, inv_pow y 8, hy, inv_pow, inv_pow]
  field_simp
  linear_combination ((w a j).val - (M : ℝ)) * hp

/-- Grouping the decimal digits counts distinct angular frequencies. Sampling
maps them to unit complex phases, with the period exclusion following from the
transcendence of π. Each class may have its own prefix length, including zero. -/
theorem sampled_product_modes {y : ℝ} (hy : y ^ 8 = 10) (M : ℕ) (q : Fin 8 → ℕ) :
    let S := Fintype.piFinset (fun a => decimalSums M (q a))
    let N := ∏ a, if M ≤ 4 then (2 * M + 1) ^ (q a) else 1 + 2 * M * ((10 ^ (q a) - 1) / 9)
    let angles := S.image (groupedAngle y q M)
    let modes := angles.image (fun x : ℝ => Complex.exp (Complex.I * (x : ℂ)))
    let phase := fun w => Complex.exp (Complex.I * (wordAngle y q M w : ℂ))
    (∀ t : ℕ, 10 * (y⁻¹) ^ (t + 8) = (y⁻¹) ^ t) ∧ angles = univ.image (wordAngle y q M) ∧
      angles.card = N ∧
      modes.card = N ∧ ∀ (c : ((a : Fin 8) → Fin (q a) → Fin (2 * M + 1)) → ℂ) (lag : ℕ),
        (∑ w, c w * phase w ^ lag) =
          ∑ z ∈ modes, (∑ w ∈ univ with phase w = z, c w) * z ^ lag := by
  intro S N angles modes phase
  have count : angles.card = N := by
    rw [card_image_of_injective _ (group_inj hy q M), Fintype.card_piFinset]
    exact prod_congr rfl fun a _ => decimal_count M (q a)
  have words : angles = univ.image (wordAngle y q M) := by
    ext θ
    constructor
    · rintro h
      obtain ⟨u, hu, rfl⟩ := mem_image.mp h
      choose w hw using fun a => (word_range M (q a) (u a)).mp ((Fintype.mem_piFinset.mp hu) a)
      exact mem_image.mpr ⟨w, mem_univ _, (word_angle_eq hy q M w).symm.trans
        (congrArg (groupedAngle y q M) (funext hw))⟩
    · rintro h
      obtain ⟨w, _, rfl⟩ := mem_image.mp h
      exact mem_image.mpr ⟨_, Fintype.mem_piFinset.mpr (fun a => (word_range ..).mpr ⟨w a, rfl⟩),
        word_angle_eq hy q M w⟩
  have groupSum (c : ((a : Fin 8) → Fin (q a) → Fin (2 * M + 1)) → ℂ) (lag : ℕ) :
      (∑ w, c w * phase w ^ lag) =
        ∑ z ∈ modes, (∑ w ∈ univ with phase w = z, c w) * z ^ lag := by
    have maps : ∀ w ∈ univ, phase w ∈ modes := by
      intro w _
      apply mem_image.mpr
      exact ⟨wordAngle y q M w, words ▸ mem_image_of_mem _ (mem_univ w), rfl⟩
    rw [← sum_fiberwise_of_maps_to maps (fun w => c w * phase w ^ lag)]
    apply sum_congr rfl
    intro z _
    rw [sum_mul]
    exact sum_congr rfl fun w hw => by rw [(mem_filter.mp hw).2]
  refine ⟨fun t => by rw [pow_add, inv_pow y 8, hy]; ring, words, count, ?_, groupSum⟩
  dsimp only [modes]
  rw [← count, card_image_iff]
  intro x hx z hz eqn
  obtain ⟨u, _, rfl⟩ := mem_image.mp hx
  obtain ⟨v, _, rfl⟩ := mem_image.mp hz
  obtain ⟨k, hk⟩ := Complex.exp_eq_exp_iff_exists_int.mp eqn
  have eqr := congrArg Complex.im hk
  simp [Complex.mul_im, Complex.mul_re] at eqr
  by_cases h : k = 0
  · simpa [h] using eqr
  · exfalso
    apply Period.pi_transcendental
    have h' : (k : ℝ) ≠ 0 := by exact_mod_cast h
    have hsum := (integral_angle hy q M u).sub (integral_angle hy q M v)
    have p : ((2 * (k : ℚ))⁻¹) • (groupedAngle y q M u - groupedAngle y q M v) = Real.pi := by
      simp only [Rat.smul_def, Rat.cast_inv, Rat.cast_mul, Rat.cast_ofNat, Rat.cast_intCast]
      field_simp
      linarith
    rw [← p]
    exact (IsIntegral.smul _ hsum).isAlgebraic

/-! ## Additive and projected features -/

/-- The missing two-coordinate interaction factors into the two exponential increments. -/
theorem additive_cross_term (x y : ℝ) :
    Real.exp (x + y) - Real.exp x - Real.exp y + 1 = (Real.exp x - 1) * (Real.exp y - 1) := by
  rw [Real.exp_add]
  ring

/-- On a box, four corners force the minimax additive error and the centered
product realizes it throughout the box. -/
theorem additive_minimax_box {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    let E := (Real.exp a - 1) * (Real.exp b - 1) / 4
    (∀ (f g : ℝ → ℝ) (e : ℝ),
      (∀ x ∈ Set.Icc 0 a, ∀ y ∈ Set.Icc 0 b, |Real.exp (x + y) - (f x + g y)| ≤ e) → E ≤ e) ∧
    ∃ f g : ℝ → ℝ, ∀ x ∈ Set.Icc 0 a, ∀ y ∈ Set.Icc 0 b,
      |Real.exp (x + y) - (f x + g y)| ≤ E := by
  intro E
  have hA := Real.one_le_exp ha
  have hB := Real.one_le_exp hb
  constructor
  · intro f g e h
    have h₀ := abs_le.mp (h 0 ⟨le_rfl, ha⟩ 0 ⟨le_rfl, hb⟩)
    have h₁ := abs_le.mp (h a ⟨ha, le_rfl⟩ 0 ⟨le_rfl, hb⟩)
    have h₂ := abs_le.mp (h 0 ⟨le_rfl, ha⟩ b ⟨hb, le_rfl⟩)
    have h₃ := abs_le.mp (h a ⟨ha, le_rfl⟩ b ⟨hb, le_rfl⟩)
    simp only [add_zero, zero_add, Real.exp_zero, Real.exp_add] at h₀ h₁ h₂ h₃
    dsimp [E]
    linarith
  · let A := (1 + Real.exp a) / 2
    let B := (1 + Real.exp b) / 2
    refine ⟨fun x => B * Real.exp x, fun y => A * Real.exp y - A * B, ?_⟩
    intro x hx y hy
    rw [Real.exp_add, show Real.exp x * Real.exp y - (B * Real.exp x + (A * Real.exp y - A * B)) =
      (Real.exp x - A) * (Real.exp y - B) by ring, abs_mul]
    have bound {c z : ℝ} (hz : z ∈ Set.Icc 0 c) :
        |Real.exp z - (1 + Real.exp c) / 2| ≤ (Real.exp c - 1) / 2 := by
      exact abs_le.mpr ⟨by linarith [Real.one_le_exp hz.1], by linarith [Real.exp_le_exp.mpr hz.2]⟩
    exact (mul_le_mul (bound hx) (bound hy) (abs_nonneg _) (by linarith)).trans_eq (by dsimp [E]; ring)

private theorem mixed_power {r : ℕ} (k : ℕ) (z : Vec r) :
    |(∑ i, z i) ^ (k + 1)-∑ i, (z i) ^ (k + 1)| ≤
      (∑ i, |z i|) ^ (k + 1)-∑ i, |z i| ^ (k + 1) := by
  let const := fun i : Fin r => fun _ : Fin (k + 1) => i
  have inj : Function.Injective const := fun _ _ h => congrFun h 0
  let S := univ.image const
  have expand (v : Vec r) : (∑ i, v i) ^ (k + 1)-∑ i, (v i) ^ (k + 1) =
      ∑ f ∈ Sᶜ, ∏ j, v (f j) := by
    rw [Fintype.sum_pow, ← sum_compl_add_sum S]
    dsimp only [S]
    rw [sum_image inj.injOn]
    simp [const]
  rw [expand, expand]
  simpa only [abs_prod] using abs_sum_le_sum_abs (fun f => ∏ j, z (f j)) Sᶜ

private theorem mixed_uniform {r : ℕ} (hr : 0 < r) (k : ℕ) (z : Vec r)
    {B : ℝ} (hz : ∑ i, |z i| ≤ B) :
    |(∑ i, z i) ^ (k + 1)-∑ i, (z i) ^ (k + 1)| ≤ B ^ (k + 1) - r * (B / r) ^ (k + 1) := by
  let T := ∑ i, |z i|
  have hT : 0 ≤ T := sum_nonneg fun _ _ => abs_nonneg _
  have hr' : (0 : ℝ) < r := by exact_mod_cast hr
  have w : (∑ _ : Fin r, (r : ℝ)⁻¹) = 1 := by simp [hr'.ne']
  have jensen := (convexOn_pow (𝕜 := ℝ) (k + 1)).map_sum_le (fun _ _ => inv_nonneg.mpr hr'.le)
    w (fun i _ => show 0 ≤ |z i| from abs_nonneg (z i))
  simp only [smul_eq_mul, ← mul_sum] at jensen
  have lower : (r : ℝ) * (T / r) ^ (k + 1) ≤ ∑ i, |z i| ^ (k + 1) := by
    rw [div_eq_inv_mul]
    apply (mul_le_mul_of_nonneg_left jensen hr'.le).trans_eq
    rw [← mul_assoc, mul_inv_cancel₀ hr'.ne', one_mul]
  have factor (x : ℝ) : x ^ (k + 1) - r * (x / r) ^ (k + 1) = x ^ (k + 1) * (1 - r * ((r : ℝ)⁻¹) ^ (k + 1)) := by
    rw [div_eq_mul_inv, mul_pow]; ring
  have h1 : 1 ≤ (r : ℝ) := by exact_mod_cast hr
  have hi := inv_le_one_of_one_le₀ h1
  have hc : 0 ≤ 1 - (r : ℝ) * ((r : ℝ)⁻¹) ^ (k + 1) := by
    rw [pow_succ, mul_left_comm, mul_inv_cancel₀ hr'.ne', mul_one]
    exact sub_nonneg.mpr (pow_le_one₀ (inv_nonneg.mpr hr'.le) hi)
  apply (mixed_power k z).trans
  calc T ^ (k + 1)-∑ i, |z i| ^ (k + 1) ≤ T ^ (k + 1) - r * (T / r) ^ (k + 1) := sub_le_sub_left lower _
       _ ≤ _ := by rw [factor, factor]; exact mul_le_mul_of_nonneg_right
                       (pow_le_pow_left₀ hT hz _) hc

/-- Additive Taylor approximant retaining the constant and the pure powers in each coordinate. -/
def pureTaylor {r : ℕ} (p : ℕ) (z : Vec r) : ℝ :=
  1 + ∑ k ∈ range p, (∑ i, (z i) ^ (k + 1)) / (k + 1).factorial

private def pureRemainder {r : ℕ} (p k : ℕ) (z : Vec r) : ℝ :=
  ((∑ i, z i) ^ (k + 1) - if k < p then ∑ i, (z i) ^ (k + 1) else 0) / (k + 1).factorial

private theorem pure_sum {r : ℕ} (p : ℕ) (z : Vec r) :
    HasSum (fun k => pureRemainder p k z) (Real.exp (∑ i, z i) - pureTaylor p z) := by
  let f := fun k => if k < p then (∑ i, (z i) ^ (k + 1)) / (k + 1).factorial else 0
  have fin : HasSum f (∑ k ∈ range p, (∑ i, (z i) ^ (k + 1)) / (k + 1).factorial) := by
    have h : HasSum f (∑ k ∈ range p, f k) := hasSum_sum_of_ne_finset_zero
      (fun k hk => by simp [f, mem_range.mpr.mt hk])
    convert h using 1
    exact sum_congr rfl fun k hk => by simp [f, mem_range.mp hk]
  have h := (hasSum_nat_add_iff' 1).mpr (NormedSpace.expSeries_div_hasSum_exp (∑ i, z i))
  rw [← Real.exp_eq_exp_ℝ] at h
  convert h.sub fin using 1
  · funext k
    by_cases hk : k < p <;> simp [pureRemainder, f, hk, sub_div]
  · simp [pureTaylor]; ring

/-- The pure features have sharp uniform error on the coordinate ℓ₁ ball.
The constant term and all coordinate-degree pairs index the features. -/
theorem additive_pure_power_error {r : ℕ} (hr : 0 < r) (p : ℕ) {B : ℝ} (hB : 0 ≤ B) :
    let E := Real.exp B - 1 - r * (∑ k ∈ range p, (B / r) ^ (k + 1) / (k + 1).factorial)
    Fintype.card (Option (Fin r × Fin p)) = 1 + r * p ∧
    (∀ z : Vec r, (∑ i, |z i|) ≤ B → |Real.exp (∑ i, z i) - pureTaylor p z| ≤ E) ∧
    let z : Vec r := fun _ => B / r
    (∑ i, |z i|) = B ∧ Real.exp (∑ i, z i) - pureTaylor p z = E := by
  intro E
  let u : Vec r := fun _ => B / r
  have hr' : (0 : ℝ) < r := by exact_mod_cast hr
  have us : ∑ i, u i = B := by simp [u, hr'.ne', mul_div_cancel₀]
  have eqn : Real.exp (∑ i, u i) - pureTaylor p u = E := by
    rw [us]
    simp only [pureTaylor, u, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, E, mul_sum,
      mul_div_assoc]
    ring
  refine ⟨by simp [Nat.add_comm], fun z hz => ?_, ?_⟩
  · rw [← eqn, ← Real.norm_eq_abs]
    apply (pure_sum p z).norm_le_of_bounded (pure_sum p u)
    intro k
    simp only [pureRemainder, Real.norm_eq_abs, abs_div, abs_of_nonneg (Nat.cast_nonneg (α := ℝ) (k + 1).factorial), us]
    apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
    by_cases hk : k < p
    · simpa [hk, u] using mixed_uniform hr k z hz
    · simp only [hk, ite_false, sub_zero, abs_pow]
      exact pow_le_pow_left₀ (abs_nonneg _) ((abs_sum_le_sum_abs ..).trans hz) _
  · refine ⟨?_, eqn⟩
    simpa [u, abs_of_nonneg (div_nonneg hB hr'.le)] using us

/-- A basis expansion moves the projection from each query to the shared key. -/
theorem query_span_contract {r s : ℕ} (U : Fin s → Vec r) (a : Vec s) (k : Vec r) :
    dot (fun j => ∑ t, a t * U t j) k = dot a (fun t => dot (U t) k) := by
  simp only [dot, sum_mul, mul_sum, mul_assoc]
  exact sum_comm

/-- On a query span, a shifted polynomial on a rectangle factors through at
most the number of monomials in the span coordinates. -/
theorem projected_polynomial_rank {m n r s p : ℕ} (U : Fin s → Vec r)
    (a : Fin m → Vec s) (k : Fin n → Vec r) (P : Polynomial ℝ)
    (hp : P.natDegree ≤ p) (c : ℝ) :
    let A := Matrix.of (fun i j => P.eval (dot (fun d => ∑ t, a i t * U t d) (k j) - c))
    (∃ (L : Matrix (Fin m) (Fin ((s + p).choose p)) ℝ)
      (K : Matrix (Fin ((s + p).choose p)) (Fin n) ℝ), A = L * K) ∧
      A.rank ≤ min ((s + p).choose p) (min m n) := by
  intro A
  obtain ⟨F, hF⟩ := separate_shifted_poly s p
  obtain ⟨Q, hQ⟩ := hF P hp c
  let L := Matrix.of fun i d => Q (a i) d
  let K := Matrix.of fun d j => F (fun t => dot (U t) (k j)) d
  have fac : A = L * K := by
    ext i j
    exact (congrArg (fun x => P.eval (x - c)) (query_span_contract U (a i) (k j))).trans (hQ ..)
  refine ⟨⟨L, K, fac⟩, le_min ?_ (le_min (by simpa using A.rank_le_card_height)
    (by simpa using A.rank_le_card_width))⟩
  rw [fac]
  exact (Matrix.rank_mul_le_left ..).trans (by simpa using L.rank_le_card_width)

/-- Even a scalar logit factorization can give exponential matrices of arbitrary full rank. -/
theorem rank_one_logit_full_exp {n : ℕ} (k : Vec n) (hk : Function.Injective k) :
    (Matrix.of (fun i (j : Fin n) => Real.exp ((j.val : ℝ) * k i))).rank = n := by
  let V := Matrix.vandermonde fun i => Real.exp (k i)
  have eqn : Matrix.of (fun i (j : Fin n) => Real.exp ((j.val : ℝ) * k i)) = V :=
    Matrix.ext (fun i j => Real.exp_nat_mul _ _)
  have hd : V.det ≠ 0 := Matrix.det_vandermonde_ne_zero_iff.mpr (Real.exp_injective.comp hk)
  rw [eqn, Matrix.rank_of_det_ne_zero hd, Fintype.card_fin]

/-- One direction costs one feature per degree, including degree zero. A
bounded logit perturbation rescales both ratio endpoints. -/
theorem directional_relative (p : ℕ) {l h z δ γ w : ℝ} (hl : 0 ≤ l)
    (hlo : l ≤ w / Real.exp z) (hhi : w / Real.exp z ≤ h) (hd : |δ| ≤ γ) :
    (1 + p).choose p = p + 1 ∧
    Real.exp (-γ) * l ≤ w / Real.exp (z + δ) ∧ w / Real.exp (z + δ) ≤ Real.exp γ * h := by
  have eqn : w / Real.exp (z + δ) = Real.exp (-δ) * (w / Real.exp z) := by
    rw [Real.exp_add, Real.exp_neg]; ring
  rw [eqn]
  obtain ⟨d₁, d₂⟩ := abs_le.mp hd
  refine ⟨by rw [Nat.add_comm, Nat.choose_succ_self_right], ?_, ?_⟩
  · exact mul_le_mul (Real.exp_le_exp.mpr (by linarith)) hlo hl (Real.exp_pos _).le
  · exact mul_le_mul (Real.exp_le_exp.mpr (by linarith)) hhi (hl.trans hlo) (Real.exp_pos _).le

/-- Raising a uniform approximant by its error gives positive weights and a
normalized output bound even when the original polynomial changes sign. -/
theorem positive_lift_output {n : ℕ} (hn : 0 < n) (z P v : Vec n) {B d a b : ℝ}
    (hd : 0 ≤ d) (hz : ∀ j, -B ≤ z j) (hP : ∀ j, |P j - Real.exp (z j)| ≤ d)
    (hv : ∀ j, a ≤ v j ∧ v j ≤ b) :
    let H := 1 + 2 * Real.exp B * d
    (∀ j, 1 ≤ (P j + d) / Real.exp (z j) ∧ (P j + d) / Real.exp (z j) ≤ H) ∧
    |mean (fun j => P j + d) v - mean (fun j => Real.exp (z j)) v| ≤
      (b - a) * (2 * Real.exp B * d) / (1 + √H) ^ 2 := by
  intro H
  have hH : 1 ≤ H := by dsimp [H]; linarith [mul_nonneg (Real.exp_pos B).le hd]
  have env (j : Fin n) : 1 * Real.exp (z j) ≤ P j + d ∧ P j + d ≤ H * Real.exp (z j) := by
    have h := abs_le.mp (hP j)
    have h₁ := Real.one_le_exp (show 0 ≤ B + z j by linarith [hz j])
    rw [Real.exp_add] at h₁
    dsimp [H]
    constructor <;> nlinarith [mul_le_mul_of_nonneg_right h₁ hd]
  refine ⟨fun j => ⟨(le_div_iff₀ (Real.exp_pos _)).mpr (env j).1,
    (div_le_iff₀ (Real.exp_pos _)).mpr (env j).2⟩, ?_⟩
  apply (ratio_mean hn _ _ v zero_lt_one hH (fun j => Real.exp_pos _) env hv).trans_eq
  rw [tau, Real.sqrt_one]
  have hp := Real.sqrt_nonneg H
  have hsq := Real.sq_sqrt (zero_le_one.trans hH)
  have h : (√H - 1) * (√H + 1) = 2 * Real.exp B * d := by dsimp [H] at *; nlinarith only [hsq]
  rw [← h]
  field_simp
  ring

/-- Packed FP32 value-and-mass storage determines the two device capacities
and the number of complete directional states that fit. -/
theorem packed_state_limits :
    (2 + 8).choose 8 = 45 ∧ (16 + 8).choose 8 = 735471 ∧
    45 * 1028 = 46260 ∧ 735471 * 1028 = 756064188 ∧
    65536 / 1028 = 63 ∧ 49152 / 1028 = 47 ∧
    (1 + 16).choose 16 = 17 ∧ 49152 / (17 * 1028) = 2 ∧ 65536 / (17 * 1028) = 3 := by
  norm_num [Nat.choose]

/-! ## Rectangular approximations and row certificates -/

/-- The pivot update eliminates its row and column. An invertible minor of
full matrix rank reconstructs every entry of the rectangular skeleton. -/
theorem aca_cross_skeleton {m n s : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (i : Fin m) (j : Fin n) (hp : A i j ≠ 0) (I : Fin s → Fin m) (J : Fin s → Fin n) :
    let R := fun a b => A a b - A a j * A i b / A i j
    (∀ b, R i b = 0) ∧ (∀ a, R a j = 0) ∧
    (IsUnit (A.submatrix I J) → A.rank ≤ s →
      A = A.submatrix id J * (A.submatrix I J)⁻¹ * A.submatrix I id) := by
  intro R
  refine ⟨fun b => by dsimp [R]; field_simp; ring, fun a => by dsimp [R]; field_simp; ring, ?_⟩
  intro hminor hr
  let C := A.submatrix id J
  let D := A.submatrix I J
  have hc : D.rank ≤ C.rank := C.rank_submatrix_le I id
  rw [Matrix.rank_of_isUnit D hminor, Fintype.card_fin] at hc
  have inc : C.mulVecLin.range ≤ A.mulVecLin.range := by
    rw [Matrix.range_mulVecLin, Matrix.range_mulVecLin]
    exact Submodule.span_mono (by rintro _ ⟨t, rfl⟩; exact ⟨J t, rfl⟩)
  have eqr := Submodule.eq_of_le_of_finrank_le inc (hr.trans hc)
  have col (b : Fin n) : A.col b ∈ C.mulVecLin.range := by
    rw [eqr, Matrix.range_mulVecLin]
    exact Submodule.subset_span ⟨b, rfl⟩
  choose x hx using col
  let X := Matrix.of fun t b => x b t
  have fac : C * X = A := Matrix.ext fun a b => congrFun (hx b) a
  have rows : A.submatrix I id = D * X := by
    rw [← fac]
    rfl
  rw [rows, Matrix.mul_assoc, ← Matrix.mul_assoc D⁻¹, Matrix.nonsing_inv_mul D
    (D.isUnit_iff_isUnit_det.mp hminor), Matrix.one_mul]
  exact fac.symm

open scoped Matrix.Norms.L2Operator

private theorem entry_le_opNorm {m n : ℕ} (R : Matrix (Fin m) (Fin n) ℝ)
    (i : Fin m) (j : Fin n) : |R i j| ≤ ‖R‖ := by
  let e := EuclideanSpace.single j (1 : ℝ)
  let y := (EuclideanSpace.equiv (Fin m) ℝ).symm (R *ᵥ e)
  have h := (PiLp.norm_apply_le y i).trans (R.l2_opNorm_mulVec e)
  change ‖(R *ᵥ Pi.single j 1) i‖ ≤ ‖R‖ * ‖EuclideanSpace.single j (1 : ℝ)‖ at h
  simpa [Matrix.mulVec_single_one, PiLp.norm_single, Real.norm_eq_abs] using h

/-- Either a relative entry scan or a spectral bound with an entry floor
certifies every normalized row of a positive rectangle. -/
theorem tile_residual_certificate {m n : ℕ} (hn : 0 < n) (A H : Matrix (Fin m) (Fin n) ℝ)
    (v : Vec n) {e d a b : ℝ} (he : 0 ≤ e) (he₁ : e < 1) (hd : 0 < d)
    (hA : ∀ i j, d ≤ A i j)
    (check : (∀ i j, |H i j - A i j| ≤ e * A i j) ∨ ‖H - A‖ ≤ e * d)
    (hv : ∀ j, a ≤ v j ∧ v j ≤ b) (i : Fin m) :
    |mean (H i) v - mean (A i) v| ≤ (b - a) * tau (1 - e) (1 + e) := by
  apply ratio_mean hn _ _ v (by linarith) (by linarith) (fun j => hd.trans_le (hA i j)) _ hv
  intro j
  have h : |H i j - A i j| ≤ e * A i j := check.elim (fun h => h i j) (fun h =>
    (entry_le_opNorm (H - A) i j).trans (h.trans (mul_le_mul_of_nonneg_left (hA i j) he)))
  obtain ⟨lo, hi⟩ := abs_le.mp h
  constructor <;> linarith

private def energy {ι : Type*} [Fintype ι] (A : Matrix ι ι ℝ) :=
  ∑ i, ∑ j, (A i j) ^ 2

private theorem energy_trace {ι : Type*} [Fintype ι] (A : Matrix ι ι ℝ) :
    energy A = (A * Aᵀ).trace := by
  simp [energy, Matrix.trace, Matrix.diag, Matrix.mul_apply, sq]

private theorem identity_loss {ι : Type*} [Fintype ι] [DecidableEq ι] (A : Matrix ι ι ℝ) :
    (Fintype.card ι : ℝ) - A.rank ≤ energy (1 - A) := by
  let e := (Fintype.equivFin ι).symm
  let B := A.submatrix e e
  have h := GDNContractiveQuantAndDecay.low_rank_identity_loss 1 B (le_refl B.rank)
  have hr : B.rank ≤ Fintype.card ι := by simpa using B.rank_le_card_width
  rw [Nat.cast_sub hr, Matrix.rank_submatrix A e e, one_pow, mul_one, one_smul] at h
  apply h.trans_eq
  dsimp only [GDNContractiveQuantAndDecay.frobSq, GDNContractiveQuantAndDecay.normSq, energy]
  rw [sum_comm]
  apply Fintype.sum_equiv e
  intro i
  apply Fintype.sum_equiv e
  intro j
  simp [B, Matrix.one_apply]

private theorem diagonal_floor {ι : Type*} [Fintype ι] [DecidableEq ι]
    (s : ι → ℝ) (A : Matrix ι ι ℝ) {θ : ℝ} (hθ : 0 ≤ θ) :
    ∑ i, min ((s i) ^ 2) θ ≤ energy (Matrix.diagonal s - A) + θ * A.rank := by
  let L := fun i => ∑ j, ((Matrix.diagonal s - A) i j) ^ 2
  let b := fun i => if L i < (s i) ^ 2 then (s i)⁻¹ else 0
  let C := Matrix.diagonal b * A
  let t := fun i => ∑ j, ((1 - C) i j) ^ 2
  have t0 i : 0 ≤ t i := sum_nonneg fun _ _ => sq_nonneg _
  have loss (i : ι) : t i ≤ 1 ∧ (s i) ^ 2 * t i ≤ L i := by
    by_cases hi : L i < (s i) ^ 2
    · have hs : s i ≠ 0 := by
        intro h
        have := sum_nonneg (s := univ) (fun j _ => sq_nonneg ((Matrix.diagonal s - A) i j))
        rw [h, zero_pow (by decide : 2 ≠ 0)] at hi
        exact hi.not_ge this
      have eqn : (s i) ^ 2 * t i = L i := by
        dsimp only [L, t]
        rw [mul_sum]
        apply sum_congr rfl
        intro j _
        simp only [Matrix.sub_apply, Matrix.diagonal_mul, C, b, hi, ite_true,
          Matrix.diagonal_apply, Matrix.one_apply, ← mul_pow]
        by_cases hij : i = j
        · subst j; simp [hs, mul_sub]
        · simp [hij, hs]
      exact ⟨(mul_le_mul_iff_right₀ (sq_pos_of_ne_zero hs)).mp (by linarith), eqn.le⟩
    · have eqn : t i = 1 := by
        simp [t, C, Matrix.diagonal_mul, b, hi, Matrix.one_apply, ite_pow]
      exact ⟨eqn.le, by rw [eqn, mul_one]; exact le_of_not_gt hi⟩
  have per (i : ι) : min ((s i) ^ 2) θ ≤ L i + θ * (1 - t i) := by
    calc _ = min ((s i) ^ 2) θ * t i + min ((s i) ^ 2) θ * (1 - t i) := by ring
         _ ≤ _ := add_le_add ((mul_le_mul_of_nonneg_right (min_le_left ..) (t0 i)).trans
           (loss i).2) (mul_le_mul_of_nonneg_right (min_le_right ..) (sub_nonneg.mpr (loss i).1))
  have traceBound : (∑ i, (1 - t i)) ≤ (A.rank : ℝ) := by
    have rk : (C.rank : ℝ) ≤ A.rank := by exact_mod_cast Matrix.rank_mul_le_right (Matrix.diagonal b) A
    have ht : (Fintype.card ι : ℝ) - C.rank ≤ ∑ i, t i := identity_loss C
    simp only [sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, mul_one]
    linarith
  apply (sum_le_sum (s := univ) fun i _ => per i).trans
  rw [sum_add_distrib, ← mul_sum]
  exact add_le_add_right (mul_le_mul_of_nonneg_left traceBound hθ) _

private def supportEquiv (r : ℕ) : (Fin r → Fin 2) ≃ Finset (Fin r) where
  toFun x := univ.filter fun i => x i ≠ 0
  invFun S i := if i ∈ S then 1 else 0
  left_inv x := by
    funext i
    by_cases h : x i = 0
    · simp [h]
    · have h₁ : x i = 1 := by omega
      simp [h₁]
  right_inv S := by ext i; by_cases h : i ∈ S <;> simp [h]

private theorem cube_sum {r : ℕ} (f : ℕ → ℝ) :
    (∑ x : Fin r → Fin 2, f ((supportEquiv r x).card)) =
      ∑ k ∈ range (r + 1), (r.choose k : ℝ) * f k := by
  rw [(supportEquiv r).sum_comp (fun S => f S.card)]
  simpa using sum_powerset_apply_card (x := (univ : Finset (Fin r))) f

/-- Exponential kernel on the sign cube with per-coordinate logit magnitude `a`. -/
def cubeKernel (r : ℕ) (a : ℝ) := gridProduct (fun _ : Fin r => (!![Real.exp a, Real.exp (-a);
      Real.exp (-a), Real.exp a] : Matrix (Fin 2) (Fin 2) ℝ))

private theorem cube_spectrum (r : ℕ) (a : ℝ) (A : Matrix (Fin r → Fin 2) (Fin r → Fin 2) ℝ)
    (e : ℝ) (θ : ℝ) (hθ : 0 ≤ θ) :
    let K := cubeKernel r a
    let s := fun k => (Real.exp a + Real.exp (-a)) ^ (r - k) * (Real.exp a - Real.exp (-a)) ^ k
    (∃ W : Matrix (Fin r → Fin 2) (Fin r → Fin 2) ℝ, Wᵀ = W ∧ W * W = 1 ∧
      W * K * W = Matrix.diagonal (fun x => s ((univ.filter fun i => x i ≠ 0).card))) ∧
    ((∀ i j, |K i j - A i j| ≤ e * K i j) →
      (∑ k ∈ range (r + 1), (r.choose k : ℝ) * min ((s k) ^ 2) θ) ≤
        e ^ 2 * (∑ k ∈ range (r + 1), (r.choose k : ℝ) * (s k) ^ 2) + θ * A.rank) := by
  intro K s
  let b : ℝ := √(1 / 2)
  have hb : b ^ 2 = 1 / 2 := Real.sq_sqrt (by norm_num)
  let U : Matrix (Fin 2) (Fin 2) ℝ := !![b, b;b, -b]
  let T : Matrix (Fin 2) (Fin 2) ℝ := !![Real.exp a, Real.exp (-a);Real.exp (-a), Real.exp a]
  let d := fun i : Fin 2 => if i = 0 then Real.exp a + Real.exp (-a) else Real.exp a - Real.exp (-a)
  have hU : U * U = 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [U, Matrix.mul_apply, Fin.sum_univ_two] <;>
      nlinarith only [hb]
  have hT : U * T * U = Matrix.diagonal d := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [U, T, d, Matrix.mul_apply, Fin.sum_univ_two] <;> nlinarith only [congrArg (·*Real.exp a) hb,
        congrArg (·*Real.exp (-a)) hb]
  let W := gridProduct (fun _ : Fin r => U)
  have sym : Wᵀ = W := by
    have hu : Uᵀ = U := by ext i j; fin_cases i <;> fin_cases j <;> rfl
    ext x y
    change (∏ i, U (y i) (x i)) = ∏ i, U (x i) (y i)
    exact prod_congr rfl (fun i _ => congrFun (congrFun hu (x i)) (y i))
  have inv : W * W = 1 := by
    rw [grid_mul]
    simp_rw [hU]
    simpa using grid_diagonal (J := r) (d := 2) (R := ℝ) (fun _ _ => 1)
  let v := fun x : Fin r → Fin 2 => s ((supportEquiv r x).card)
  have diag : W * K * W = Matrix.diagonal v := by
    change gridProduct _ * gridProduct (fun _ : Fin r => T) * gridProduct _ = _
    rw [grid_mul, grid_mul]
    simp_rw [hT]
    rw [grid_diagonal]
    congr 1
    funext x
    dsimp [v, s, d, supportEquiv]
    rw [prod_ite]
    simp only [prod_const]
    congr 2
    have hc : (univ.filter fun i => x i = 0) = (univ.filter fun i => x i ≠ 0)ᶜ := by ext; simp
    rw [hc, card_compl, Fintype.card_fin]
  refine ⟨⟨W, sym, inv, diag⟩, fun h => ?_⟩
  have iso (M : Matrix (Fin r → Fin 2) (Fin r → Fin 2) ℝ) : energy (W * M * W) = energy M := by
    rw [energy_trace, energy_trace, Matrix.transpose_mul, Matrix.transpose_mul, sym]
    simp only [Matrix.mul_assoc, ← Matrix.mul_assoc W W, inv, Matrix.one_mul]
    rw [Matrix.trace_mul_comm W]
    simp [Matrix.mul_assoc, inv]
  have ed : energy K = ∑ x, (v x) ^ 2 := by
    rw [← iso K, diag]
    simp [energy, Matrix.diagonal_apply, ite_pow]
  have eb : energy (K - A) ≤ e ^ 2 * energy K := by
    simp only [energy, mul_sum]
    apply sum_le_sum
    intro i _
    apply sum_le_sum
    intro j _
    rw [← mul_pow]
    exact sq_le_sq' (abs_le.mp (h i j)).1 (abs_le.mp (h i j)).2
  have rk : ((W * A * W).rank : ℝ) ≤ A.rank := by
    exact_mod_cast (Matrix.rank_mul_le_left (W * A) W).trans (Matrix.rank_mul_le_right W A)
  have bound := diagonal_floor v (W * A * W) hθ
  rw [← diag, ← sub_mul, ← mul_sub, iso] at bound
  rw [ed] at eb
  have left := cube_sum (r := r) (fun k => min ((s k) ^ 2) θ)
  have right := cube_sum (r := r) (fun k => (s k) ^ 2)
  rw [← left, ← right]
  exact bound.trans (add_le_add eb (mul_le_mul_of_nonneg_left rk hθ))

/-- Necessary ranks at relative entry error one thousandth. Each triple stores
the logit dimension, the logit bound and the rank floor. -/
def cubeRankFloors : List (ℕ × ℕ × ℕ) :=
  [(8, 1, 145), (8, 2, 219), (8, 3, 251), (8, 4, 255),
   (16, 1, 687), (16, 2, 5566), (16, 3, 14257), (16, 4, 26240)]

private def rankTest (r B m j v : ℕ) : Prop :=
  let l : ℝ := v / 10 ^ 7
  let u : ℝ := ((v : ℝ) + 1) / 10 ^ 7
  let x : ℝ := 2 * (B : ℝ) / (r : ℝ)
  let p : ℝ := ∑ k ∈ range 12, x ^ k / (k.factorial : ℝ)
  let h : ℝ := p + x ^ 12 * 13 / ((Nat.factorial 12 : ℝ) * 12)
  l < 1 ∧ u ≤ 1 ∧ 1 + l ≤ p * (1 - l) ∧ h * (1 - u) ≤ 1 + u ∧
  (1 / 1000 : ℝ) ^ 2 * (∑ k ∈ range (r + 1), (r.choose k : ℝ) * u ^ (2 * k)) + ((m - 1 : ℕ) : ℝ) * l ^ (2 * j) <
    ∑ k ∈ range (r + 1), (r.choose k : ℝ) * l ^ (2 * max k j)

private theorem table_witness {r B m : ℕ} (h : (r, B, m) ∈ cubeRankFloors) :
    0 < r ∧ 2 * B ≤ r ∧ ∃ j v, rankTest r B m j v := by
  simp only [cubeRankFloors, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at h
  rcases h with h|h|h|h|h|h|h|h <;> rcases h with ⟨rfl, rfl, rfl⟩
  · exact ⟨by decide, by decide, 4, 1243530, by norm_num [rankTest, sum_range_succ, Nat.factorial, Nat.choose]⟩
  · exact ⟨by decide, by decide, 5, 2449186, by norm_num [rankTest, sum_range_succ, Nat.factorial, Nat.choose]⟩
  · exact ⟨by decide, by decide, 7, 3583573, by norm_num [rankTest, sum_range_succ, Nat.factorial, Nat.choose]⟩
  · exact ⟨by decide, by decide, 7, 4621171, by norm_num [rankTest, sum_range_succ, Nat.factorial, Nat.choose]⟩
  · exact ⟨by decide, by decide, 3, 624187, by norm_num [rankTest, sum_range_succ, Nat.factorial, Nat.choose]⟩
  · exact ⟨by decide, by decide, 5, 1243530, by norm_num [rankTest, sum_range_succ, Nat.factorial, Nat.choose]⟩
  · exact ⟨by decide, by decide, 6, 1853331, by norm_num [rankTest, sum_range_succ, Nat.factorial, Nat.choose]⟩
  · exact ⟨by decide, by decide, 7, 2449186, by norm_num [rankTest, sum_range_succ, Nat.factorial, Nat.choose]⟩

private theorem table_floor {r B m : ℕ} (ht : (r, B, m) ∈ cubeRankFloors)
    (A : Matrix (Fin r → Fin 2) (Fin r → Fin 2) ℝ)
    (herr : ∀ x y, |cubeKernel r (B / r) x y - A x y| ≤ (1 / 1000) * cubeKernel r (B / r) x y) :
    m ≤ A.rank := by
  obtain ⟨hr, hB, j, v, check⟩ := table_witness ht
  let l : ℝ := v / 10 ^ 7
  let u : ℝ := ((v : ℝ) + 1) / 10 ^ 7
  let a : ℝ := (B : ℝ) / r
  let P := Real.exp a + Real.exp (-a)
  let t := (Real.exp a - Real.exp (-a)) / P
  let x : ℝ := 2 * B / r
  let poly : ℝ := ∑ k ∈ range 12, x ^ k / k.factorial
  have hP : 0 < P := by dsimp [P]; positivity
  have hl : 0 ≤ l := by dsimp [l]; positivity
  have hx : 0 ≤ x := by dsimp [x]; positivity
  have hx1 : x ≤ 1 := by
    apply (div_le_iff₀ (by exact_mod_cast hr : (0 : ℝ) < r)).mpr
    simpa only [one_mul] using (show 2 * (B : ℝ) ≤ r by exact_mod_cast hB)
  obtain ⟨hl₁, hu₁, hlo, hhi, hgap⟩ := check
  change l < 1 at hl₁
  change u ≤ 1 at hu₁
  have expL : poly ≤ Real.exp x := Real.sum_le_exp_of_nonneg hx _
  have expH : Real.exp x ≤ poly + x ^ 12 * 13 / ((Nat.factorial 12 : ℝ) * 12) := by
    simpa only [Nat.cast_ofNat, show (12 : ℝ) + 1 = 13 by norm_num] using
      Real.exp_bound' hx hx1 (by decide : 0 < 12)
  have tx : t = (Real.exp x - 1) / (Real.exp x + 1) := by
    have eqx : x = a + a := by dsimp [x, a]; ring
    dsimp [t, P]
    rw [eqx, Real.exp_add, Real.exp_neg]
    field_simp
  have den : 0 < Real.exp x + 1 := by positivity
  have lt' : l ≤ t := by
    rw [tx, le_div_iff₀ den]
    have h := mul_le_mul_of_nonneg_right expL (sub_nonneg.mpr (le_of_lt hl₁))
    change 1 + l ≤ poly * (1 - l) at hlo
    linarith only [h, hlo]
  have tu : t ≤ u := by
    rw [tx, div_le_iff₀ den]
    have h := mul_le_mul_of_nonneg_right expH (sub_nonneg.mpr hu₁)
    change (poly + x ^ 12 * 13 / ((Nat.factorial 12 : ℝ) * 12)) * (1 - u) ≤ 1 + u at hhi
    linarith only [h, hhi]
  let s := fun k => P ^ (r - k) * (Real.exp a - Real.exp (-a)) ^ k
  let S := (P ^ r) ^ 2
  have hS : 0 < S := by dsimp [S]; positivity
  have spec k (hk : k ≤ r) : (s k) ^ 2 = S * t ^ (2 * k) := by
    have ht : Real.exp a - Real.exp (-a) = P * t := by dsimp [t]; field_simp
    dsimp [s, S]
    rw [ht, mul_pow P t, ← mul_assoc, ← pow_add, Nat.sub_add_cancel hk, mul_pow, Nat.mul_comm 2, pow_mul]
  have lo (k : ℕ) (hk : k ≤ r) :
      S * l ^ (2 * max k j) ≤ min ((s k) ^ 2) (S * l ^ (2 * j)) := by
    rw [spec k hk]
    apply le_min
    · apply mul_le_mul_of_nonneg_left _ hS.le
      exact (pow_le_pow_of_le_one hl hl₁.le (Nat.mul_le_mul_left 2 (le_max_left k j))).trans
        (pow_le_pow_left₀ hl lt' _)
    · exact mul_le_mul_of_nonneg_left (pow_le_pow_of_le_one hl hl₁.le
        (Nat.mul_le_mul_left 2 (le_max_right k j))) hS.le
  have hi k (hk : k ≤ r) : (s k) ^ 2 ≤ S * u ^ (2 * k) := by
    rw [spec k hk]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (hl.trans lt') tu _) hS.le
  let total := fun f : ℕ → ℝ => ∑ k ∈ range (r + 1), (r.choose k : ℝ) * f k
  have mono {f g : ℕ → ℝ} (h : ∀ k, k ≤ r → f k ≤ g k) : total f ≤ total g :=
    sum_le_sum fun k hk => mul_le_mul_of_nonneg_left (h _ (Nat.le_of_lt_succ (mem_range.mp hk)))
      (Nat.cast_nonneg _)
  have scale (f : ℕ → ℝ) : total (fun k => S * f k) = S * total f := by
    dsimp [total]; rw [mul_sum]; exact sum_congr rfl fun _ _ => mul_left_comm ..
  have low := mono lo
  have high := mono hi
  rw [scale] at low high
  let e : ℝ := 1 / 1000
  have bound := (cube_spectrum r a A e (S * l ^ (2 * j)) (by positivity)).2 herr
  change total (fun k => min ((s k) ^ 2) (S * l ^ (2 * j))) ≤ e ^ 2 * total (fun k => (s k) ^ 2) + _ at bound
  change e ^ 2 * total (fun k => u ^ (2 * k)) + ((m - 1 : ℕ) : ℝ) * l ^ (2 * j) < total (fun k => l ^ (2 * max k j)) at hgap
  by_contra! h
  have rk : (A.rank : ℝ) ≤ (m - 1 : ℕ) := by exact_mod_cast (show A.rank ≤ m - 1 by omega)
  have hscaled := mul_lt_mul_of_pos_left hgap hS
  linarith only [low.trans bound, mul_le_mul_of_nonneg_left high (sq_nonneg e),
    mul_le_mul_of_nonneg_right rk (show 0 ≤ S * l ^ (2 * j) by positivity), hscaled]

/-- The two-point factors diagonalize in the Walsh basis, with binomial spectral
multiplicities. Clipping their squared spectrum certifies a necessary relative
entrywise rank, including all eight floors at tolerance one thousandth. -/
theorem hypercube_rank_floor (r : ℕ) (a : ℝ) (A : Matrix (Fin r → Fin 2) (Fin r → Fin 2) ℝ)
    (e : ℝ) (θ : ℝ) (hθ : 0 ≤ θ) :
    let K := cubeKernel r a
    let s := fun k => (Real.exp a + Real.exp (-a)) ^ (r - k) * (Real.exp a - Real.exp (-a)) ^ k
    (∃ W : Matrix (Fin r → Fin 2) (Fin r → Fin 2) ℝ, Wᵀ = W ∧ W * W = 1 ∧
      W * K * W = Matrix.diagonal (fun x => s ((univ.filter fun i => x i ≠ 0).card))) ∧
    ((∀ i j, |K i j - A i j| ≤ e * K i j) →
      (∑ k ∈ range (r + 1), (r.choose k : ℝ) * min ((s k) ^ 2) θ) ≤
        e ^ 2 * (∑ k ∈ range (r + 1), (r.choose k : ℝ) * (s k) ^ 2) + θ * A.rank) ∧
    (∀ B m : ℕ, (r, B, m) ∈ cubeRankFloors → a = B / r →
      (∀ i j, |K i j - A i j| ≤ (1 / 1000) * K i j) → m ≤ A.rank) := by
  have h := cube_spectrum r a A e θ hθ
  refine ⟨h.1, h.2, ?_⟩
  rintro B m ht rfl herr
  exact table_floor ht A herr

/-- Restoring a positive scale on each disjoint key block certifies the merged
row. Construction and verification costs add to the dyadic contraction cost. -/
theorem whitney_band_output {n k : ℕ} (hn : 0 < n) (block : Fin n → Fin k)
    (scale : Vec k) (w h v : Vec n) {l u a b : ℝ} (hl : 0 < l) (hu : l ≤ u)
    (hs : ∀ t, 0 < scale t) (hw : ∀ j, 0 < w j)
    (hh : ∀ j, l * w j ≤ h j ∧ h j ≤ u * w j) (hv : ∀ j, a ≤ v j ∧ v j ≤ b)
    (L : ℕ) (r : ℕ → ℝ) (R build verify C V : ℝ)
    (hr : ∀ s < L, r s ≤ R) (hc : build ≤ C) (hvf : verify ≤ V) :
    let merge := fun z : Vec n => ∑ t, scale t * ∑ j ∈ univ with block j = t, h j * z j
    |merge v / merge (fun _ => 1) - mean (fun j => scale (block j) * w j) v| ≤ (b - a) * tau l u ∧
      build + verify + GQAAdjacentFieldTransfers.work L r ≤ C + V + 2 ^ L * L * R := by
  intro merge
  have eqn (z : Vec n) : merge z = ∑ j, (scale (block j) * h j) * z j := by
    dsimp [merge]
    rw [← sum_fiberwise univ block (fun j => scale (block j) * h j * z j)]
    apply sum_congr rfl
    intro t _
    rw [mul_sum]
    exact sum_congr rfl fun j hj => by rw [(mem_filter.mp hj).2, mul_assoc]
  rw [eqn, eqn]
  simp only [mul_one]
  refine ⟨ratio_mean hn _ _ v hl hu (fun j => mul_pos (hs _) (hw j)) (fun j => ?_) hv,
    add_le_add (add_le_add hc hvf) ((GQAAdjacentFieldTransfers.whitney_work L r R 0).2.1 hr)⟩
  simpa only [mul_left_comm l, mul_left_comm u] using
    And.intro (mul_le_mul_of_nonneg_left (hh j).1 (hs (block j)).le)
      (mul_le_mul_of_nonneg_left (hh j).2 (hs (block j)).le)

end

end MLResearch.GQARoPEBandSplitAndSubExpKernel
