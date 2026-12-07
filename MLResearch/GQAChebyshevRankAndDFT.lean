/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GDNContractiveQuantAndDecay
import MLResearch.GQALandmarkNystromAndSharedProposal
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Chebyshev.Extremal
import Mathlib.Data.Nat.Choose.Bounds
import Mathlib.Data.Nat.Choose.Multinomial
import Mathlib.Data.Sym.Card

/-!
# Chebyshev features, retrieval rank, and Fourier costs for grouped-query attention

In QFN's 12:1 GQA geometry, twelve queries read one key/value prefix state.
A polynomial in a shifted logit separates into shared monomials. Relative
weight bounds then control the normalized output. Rank obstructions concern
fully visible blocks, where the factorization survives the causal mask.

Google DeepMind's PaperLib developments `ApproximateRankBounds` and
`BernsteinEllipse` motivate the entrywise power bounds and exponential
Chebyshev truncation. The dyadic recurrence records the arithmetic-cost
transfer from OpenAI's `openai/math` Result 130. The residual estimate uses
the numerical-range inequality of Result 325 as an explicit hypothesis at the given matrix.
-/

namespace MLResearch.GQAChebyshevRankAndDFT

noncomputable section

open Finset
open scoped Matrix

/-- Real coordinate vectors of dimension `n`. -/
abbrev Vec (n : ℕ) := Fin n → ℝ
/-- Real square matrices of size `n`. -/
abbrev Mat (n : ℕ) := Matrix (Fin n) (Fin n) ℝ
/-- Complex square matrices of size `n`. -/
abbrev Cm (n : ℕ) := Matrix (Fin n) (Fin n) ℂ

/-- The coordinate dot product of two real vectors. -/
def dot {n : ℕ} (u v : Vec n) : ℝ := ∑ j, u j * v j

/-- The weighted mean of the values `v` with weights `w`. -/
def mean {n : ℕ} (w v : Vec n) : ℝ := dot w v / ∑ j, w j

/-- The sum of value-weighted key features in coordinate `t` over the first `n` tokens. -/
def state {R : ℕ} (F : ℕ → Vec R) (v : ℕ → ℝ) (n : ℕ) (t : Fin R) : ℝ :=
  ∑ j ∈ range n, F j t * v j

/-- The sharp normalized-mean error factor for weight ratios between positive bounds `l` and `u`. -/
def tau (l u : ℝ) : ℝ := (√u - √l) / (√u + √l)

/-- The squared Frobenius norm of `A`. -/
def E2 {n : ℕ} (A : Mat n) : ℝ := ∑ i, ∑ j, A i j ^ 2

/-- Corresponding entries of `A` and `P` differ by at most `e` in absolute value. -/
def close {n : ℕ} (A P : Mat n) (e : ℝ) : Prop := ∀ i j, |A i j - P i j| ≤ e

/-! ## Polynomial approximation and shared features -/

/-- A common shift cancels from the normalized exponential row. -/
theorem shift_mean {n : ℕ} (x v : Vec n) (c : ℝ) :
    mean (fun j => Real.exp (x j - c)) v = mean (fun j => Real.exp (x j)) v := by
  simp only [mean, dot, sub_eq_add_neg, Real.exp_add]
  simp_rw [mul_right_comm (Real.exp _) (Real.exp (-c)), ← sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_ne_zero _)

open Polynomial

private theorem cheb_abs (m : ℕ) {x : ℝ} (hx : x ∈ Set.Icc (-1) 1) :
    |(Chebyshev.T ℝ m).eval x| ≤ 1 := by
  rw [← Real.cos_arccos hx.1 hx.2, Chebyshev.T_real_cos]
  exact abs_le.mpr ⟨Real.neg_one_le_cos _, Real.cos_le_one _⟩

/-! ## Exponential Chebyshev coefficients

Multiplying the two exponential series gives a sum over pairs of natural
numbers. The signed difference indexes the Laurent power, and the smaller
index runs through the defining series of its Bessel coefficient.
-/

private def latticeDiag : ℤ × ℕ ≃ ℕ × ℕ where
  toFun x := (x.2 + x.1.toNat, x.2 + (-x.1).toNat)
  invFun x := ((x.1 : ℤ) - x.2, min x.1 x.2)
  left_inv := by rintro ⟨i, j⟩; apply Prod.ext <;> dsimp <;> omega
  right_inv := by rintro ⟨i, j⟩; apply Prod.ext <;> dsimp <;> omega

private def seriesTerm (x : ℝ) (j : ℕ) := x ^ j / j.factorial

/-- The modified Bessel coefficient of order `m`, written as a product of
two exponential-series terms to retain the factorials of both indices. -/
def besselI (B : ℝ) (m : ℕ) : ℝ :=
  ∑' j, seriesTerm (B / 2) (j + m) * seriesTerm (B / 2) j

private theorem bessel_nonneg {B : ℝ} (hB : 0 ≤ B) (m : ℕ) : 0 ≤ besselI B m :=
  tsum_nonneg fun j => by dsimp [seriesTerm]; positivity

private theorem bessel_sum {B : ℝ} (hB : 0 ≤ B) (m : ℕ) :
    HasSum (fun j => seriesTerm (B / 2) (j + m) * seriesTerm (B / 2) j) (besselI B m) := by
  have hs : Summable (seriesTerm (B / 2)) := NormedSpace.expSeries_div_summable _
  have hnn j : 0 ≤ seriesTerm (B / 2) j := by dsimp [seriesTerm]; positivity
  exact ((hs.mul_of_nonneg hs hnn hnn).comp_injective
    (i := fun j : ℕ => (j + m, j)) (fun _ _ h => congrArg Prod.snd h)).hasSum

private theorem laurent_sum {B : ℝ} (hB : 0 ≤ B) (z : ℂ) (hz : z ≠ 0) :
    HasSum (fun i : ℤ => (besselI B i.natAbs : ℂ) * z ^ i)
      (Complex.exp ((B / 2 : ℝ) * (z + z⁻¹))) := by
  let a : ℂ := (B / 2 : ℝ)
  let term (w : ℂ) (j : ℕ) := w ^ j / (j.factorial : ℂ)
  have hs (w : ℂ) : HasSum (term w) (Complex.exp w) := by
    rw [Complex.exp_eq_exp_ℂ]
    exact NormedSpace.expSeries_div_hasSum_exp _
  have hn (w : ℂ) : Summable fun j => ‖term w j‖ := by
    simpa [term, norm_div, norm_pow] using NormedSpace.expSeries_div_summable ‖w‖
  have both := (hs (a * z)).mul (hs (a * z⁻¹))
    (summable_mul_of_summable_norm (hn _) (hn _))
  rw [← Complex.exp_add, ← mul_add] at both
  apply (latticeDiag.hasSum_iff.mpr both).prod_fiberwise
  intro i
  apply ((Complex.hasSum_ofReal.mpr (bessel_sum hB i.natAbs)).mul_right (z ^ i)).congr_fun
  intro j
  cases i with
  | ofNat m =>
    simp [latticeDiag, term, seriesTerm, a, mul_pow, pow_add, inv_pow]
    field_simp [hz]
  | negSucc m =>
    simp [latticeDiag, term, seriesTerm, a, mul_pow, zpow_negSucc, pow_add, inv_pow]
    field_simp [hz]

private theorem angle_pair (θ : ℝ) (m : ℕ) :
    let z := Complex.exp ((θ : ℂ) * Complex.I)
    z ^ (m : ℤ) + z ^ (-(m : ℤ)) = 2 * ((Real.cos (m * θ) : ℝ) : ℂ) := by
  intro z
  simp only [z, ← Complex.exp_int_mul, Int.cast_natCast, Int.cast_neg, Complex.ofReal_cos,
    Complex.ofReal_mul, Complex.ofReal_natCast, Complex.cos]
  rw [← mul_assoc, ← mul_assoc, neg_mul]
  ring

private theorem cheb_sum {B : ℝ} (hB : 0 ≤ B) {t : ℝ} (ht : t ∈ Set.Icc (-1) 1) :
    HasSum (fun m : ℕ => 2 * besselI B m * (Chebyshev.T ℝ m).eval t)
      (Real.exp (B * t) + besselI B 0) := by
  let θ := Real.arccos t
  let z := Complex.exp ((θ : ℂ) * Complex.I)
  have ht' : Real.cos θ = t := Real.cos_arccos ht.1 ht.2
  have pair (m : ℕ) : z ^ (m : ℤ) + z ^ (-(m : ℤ)) = 2 * ((Real.cos (m * θ) : ℝ) : ℂ) := angle_pair θ m
  have hz : z + z⁻¹ = 2 * (t : ℂ) := by simpa [ht'] using pair 1
  have l := (laurent_sum hB z (Complex.exp_ne_zero _)).nat_add_neg
  rw [hz] at l
  have arg : ((B / 2 : ℝ) : ℂ) * (2 * (t : ℂ)) = ((B * t : ℝ) : ℂ) := by push_cast; ring
  rw [arg, ← Complex.ofReal_exp] at l
  apply Complex.hasSum_ofReal.mp
  rw [Complex.ofReal_add]
  simp only [Int.natAbs_zero, zpow_zero, mul_one] at l
  apply l.congr_fun
  intro m
  simp only [Int.natAbs_neg, Int.natAbs_natCast, ← mul_add, pair, ← ht', Chebyshev.T_real_cos,
    Int.cast_natCast, Complex.ofReal_mul, Complex.ofReal_ofNat]
  ring

private theorem bessel_ellipse {B ρ : ℝ} (hB : 0 ≤ B) (hρ : 0 < ρ) (m : ℕ) :
    besselI B m ≤ Real.exp (B * (ρ + ρ⁻¹) / 2) / ρ ^ m := by
  have hs : HasSum (fun i : ℤ => besselI B i.natAbs * ρ ^ i) (Real.exp (B * (ρ + ρ⁻¹) / 2)) := by
    apply Complex.hasSum_ofReal.mp
    push_cast
    convert laurent_sum hB (ρ : ℂ) (by exact_mod_cast hρ.ne') using 2
    push_cast
    ring
  have bound := hs.summable.le_tsum (m : ℤ) (fun i _ => mul_nonneg (bessel_nonneg hB _) (zpow_nonneg hρ.le i))
  rw [hs.tsum_eq] at bound
  exact (le_div_iff₀ (pow_pos hρ m)).mpr (by simpa using bound)

/-- Degree-`p` truncation. Subtracting one copy of the constant coefficient
leaves weight one at degree zero and weight two at each positive degree. -/
def Cpoly (B : ℝ) (p : ℕ) : Polynomial ℝ :=
  (∑ m ∈ range (p + 1), C (2 * besselI B m) * Chebyshev.T ℝ m) - C (besselI B 0)

/-- The Bernstein ellipse with parameter `ρ` bounds the truncation error on the unit interval. -/
theorem exp_cheb_ellipse (p : ℕ) {B ρ : ℝ} (hB : 0 ≤ B) (hρ : 1 < ρ) :
    (Cpoly B p).natDegree ≤ p ∧ ∀ t ∈ Set.Icc (-1) 1,
      |Real.exp (B * t) - (Cpoly B p).eval t| ≤
        2 * Real.exp (B * (ρ + ρ⁻¹) / 2) / (ρ ^ p * (ρ - 1)) := by
  constructor
  · refine (natDegree_sub_le ..).trans (max_le (natDegree_sum_le_of_forall_le _ _ ?_) (by simp))
    intro m hm
    apply (natDegree_C_mul_le ..).trans
    simpa using Nat.le_of_lt_succ (mem_range.mp hm)
  · intro t ht
    let f (m : ℕ) := 2 * besselI B m * (Chebyshev.T ℝ m).eval t
    let M := Real.exp (B * (ρ + ρ⁻¹) / 2)
    have hρ0 : 0 < ρ := by linarith
    have hs : HasSum f (Real.exp (B * t) + besselI B 0) := cheb_sum hB ht
    have split := hs.summable.sum_add_tsum_nat_add (p + 1)
    rw [hs.tsum_eq] at split
    have tail : Real.exp (B * t) - (Cpoly B p).eval t = ∑' i, f (i + (p + 1)) := by
      simp only [Cpoly, eval_sub, eval_finsetSum, eval_mul, eval_C]
      linarith only [split]
    let scale := 2 * M / ρ ^ (p + 1)
    have geom := (hasSum_geometric_of_lt_one (inv_nonneg.mpr hρ0.le) (inv_lt_one_of_one_lt₀ hρ)).mul_left scale
    have bound (i : ℕ) : |f (i + (p + 1))| ≤ scale * ρ⁻¹ ^ i := by
      let m := i + (p + 1)
      change |2 * besselI B m * (Chebyshev.T ℝ m).eval t| ≤ _
      rw [abs_mul, abs_of_nonneg (mul_nonneg (by norm_num) (bessel_nonneg hB m))]
      calc _ ≤ (2 * (M / ρ ^ m)) * 1 := mul_le_mul
               (mul_le_mul_of_nonneg_left (bessel_ellipse hB hρ0 m) (by norm_num))
               (cheb_abs m ht) (abs_nonneg _) (by dsimp [M]; positivity)
           _ = _ := by dsimp [m, scale]; rw [pow_add, inv_pow]; ring
    have habs := ((summable_nat_add_iff (p + 1)).mpr hs.summable).norm
    rw [tail]
    calc _ ≤ ∑' i, ‖f (i + (p + 1))‖ := norm_tsum_le_tsum_norm habs
         _ ≤ _ := hasSum_le bound habs.hasSum geom
         _ = _ := by
           dsimp [scale, M]
           rw [pow_succ]
           field_simp

/-- The scaled Chebyshev residual attains the optimal uniform error for a monic power. -/
theorem monic_minimax {p : ℕ} (hp : 0 < p) {B : ℝ} (hB : 0 < B) :
    let m := B ^ p / 2 ^ (p - 1)
    (∃ Q : Polynomial ℝ, Q.natDegree < p ∧
      ∀ x ∈ Set.Icc (-B) B, |x ^ p - Q.eval x| ≤ m) ∧
    ∀ Q : Polynomial ℝ, Q.natDegree < p → ∀ d : ℝ,
      (∀ x ∈ Set.Icc (-B) B, |x ^ p - Q.eval x| ≤ d) → m ≤ d := by
  intro m
  have hm : 0 < m := by dsimp [m]; positivity
  let T := Chebyshev.T ℝ (p : ℤ)
  let S := T.comp (C B⁻¹ * X)
  have nd : S.natDegree = p := by simp [S, T, natDegree_comp, natDegree_C_mul_X _ (inv_ne_zero hB.ne')]
  have lead : S.coeff p = 2 ^ (p - 1) * B⁻¹ ^ p := by
    rw [← nd, coeff_natDegree, nd]
    simp [S, T, leadingCoeff_comp, natDegree_C_mul_X _ (inv_ne_zero hB.ne')]
  constructor
  · refine ⟨X ^ p - C m * S, ?_, fun x hx => ?_⟩
    · have le : (X ^ p - C m * S).natDegree ≤ p := by
        apply (natDegree_sub_le ..).trans
        simp [natDegree_C_mul hm.ne', nd]
      have cf : (X ^ p - C m * S).coeff p = 0 := by
        rw [coeff_sub, coeff_X_pow_self, coeff_C_mul, lead]
        dsimp [m]
        rw [inv_pow]
        field_simp
        ring
      have := natDegree_le_pred le cf
      omega
    · have hx' : B⁻¹ * x ∈ Set.Icc (-1) 1 := by
        rw [inv_mul_eq_div]
        exact ⟨(le_div_iff₀ hB).mpr (by linarith [hx.1]), (div_le_iff₀ hB).mpr (by linarith [hx.2])⟩
      simp only [eval_sub, eval_pow, eval_X, eval_mul, eval_C, sub_sub_cancel, abs_mul,
        abs_of_pos hm, S, eval_comp]
      simpa only [mul_one] using mul_le_mul_of_nonneg_left (cheb_abs p hx') hm.le
  · intro Q hQ d hd
    by_contra! bad
    let D := (d + m) / 2
    have d0 := (abs_nonneg _).trans (hd 0 ⟨by linarith, hB.le⟩)
    have hD : 0 < D := by dsimp [D]; linarith
    let q := Q.comp (C B * X)
    have qdeg : q.natDegree < p := by simpa [q, natDegree_comp, natDegree_C_mul_X _ hB.ne'] using hQ
    let f := C D⁻¹ * (C (B ^ p) * X ^ p - q)
    have fdeg : f.natDegree ≤ p := by
      rw [natDegree_C_mul (inv_ne_zero hD.ne')]
      apply (natDegree_sub_le ..).trans
      rw [natDegree_C_mul (pow_ne_zero _ hB.ne'), natDegree_X_pow]
      exact max_le (le_refl _) qdeg.le
    have bound := Chebyshev.coeff_le_of_forall_abs_le_one (degree_le_of_natDegree_le fdeg)
      (fun x hx => by
        have hx' : B * x ∈ Set.Icc (-B) B :=
          ⟨by nlinarith [mul_le_mul_of_nonneg_left hx.1 hB.le],
           by nlinarith [mul_le_mul_of_nonneg_left hx.2 hB.le]⟩
        simp only [f, q, eval_mul, eval_C, eval_sub, eval_pow, eval_X, eval_comp,
          ← mul_pow, inv_mul_eq_div, abs_div, abs_of_pos hD]
        apply (div_le_iff₀ hD).mpr
        dsimp [D]
        linarith [hd (B * x) hx'])
    simp only [f, coeff_C_mul, coeff_sub, coeff_X_pow_self, mul_one, coeff_eq_zero_of_natDegree_lt qdeg,
      sub_zero, inv_mul_eq_div] at bound
    have hh := (div_le_iff₀ hD).mp bound
    have : m ≤ D := (div_le_iff₀ (by positivity)).mpr (by linarith only [hh])
    dsimp [D] at this
    linarith

/-- Padding unused degree with `none` counts the monomials of total degree at most `p`. -/
theorem feature_card (r p : ℕ) :
    Fintype.card (Sym (Option (Fin r)) p) = (r + p).choose p := by
  simp [Sym.card_sym_eq_choose, Nat.succ_add]

private def monomialFeature {r m : ℕ} (x : Vec r) (s : Sym (Fin r) m) : ℝ :=
  (s.val.map x).prod

private theorem homogeneous {r : ℕ} (q k : Vec r) (m : ℕ) :
    dot q k ^ m = ∑ s : Sym (Fin r) m,
      (s.val.countPerms : ℝ) * monomialFeature q s * monomialFeature k s := by
  rw [dot, Finset.sum_pow, sym_univ]
  simp only [Multiset.prod_map_mul, monomialFeature, mul_assoc]

private theorem degrees_card (r p : ℕ) :
    Fintype.card (Σ i : Fin (p + 1), Sym (Fin r) i.val) = Fintype.card (Sym (Option (Fin r)) p) := by
  simp only [Fintype.card_sigma]
  induction p with
  | zero => simp
  | succ p ih =>
    rw [Fin.sum_univ_castSucc, Fintype.card_congr symOptionSuccEquiv, Fintype.card_sum]
    exact congrArg (· + _) ih

/-- One key feature map works for every polynomial and center at the given degree. -/
theorem separate_shifted_poly (r p : ℕ) :
    ∃ F : Vec r → Vec ((r + p).choose p), ∀ (P : Polynomial ℝ), P.natDegree ≤ p →
      ∀ c : ℝ, ∃ U : Vec r → Vec ((r + p).choose p),
        ∀ q k, P.eval (dot q k - c) = dot (U q) (F k) := by
  classical
  let e := Fintype.equivFinOfCardEq ((degrees_card r p).trans (feature_card r p))
  refine ⟨fun k i => monomialFeature k (e.symm i).2, ?_⟩
  intro P hP c
  let Q := P.comp (X - C c)
  have deg : Q.natDegree < p + 1 := by simpa [Q, natDegree_comp] using Nat.lt_succ_of_le hP
  let coeff (q : Vec r) (s : Σ i : Fin (p + 1), Sym (Fin r) i.val) :=
    Q.coeff s.1 * s.2.val.countPerms * monomialFeature q s.2
  refine ⟨fun q i => coeff q (e.symm i), fun q k => ?_⟩
  change _ = ∑ i, coeff q (e.symm i) * monomialFeature k (e.symm i).2
  rw [e.symm.sum_comp (fun s => coeff q s * monomialFeature k s.2), Fintype.sum_sigma]
  have ev : P.eval (dot q k - c) = Q.eval (dot q k) := by simp [Q]
  rw [ev, eval_eq_sum_range' deg, ← Fin.sum_univ_eq_sum_range]
  apply sum_congr rfl
  intro m _
  rw [homogeneous, mul_sum]
  exact sum_congr rfl fun s _ => by dsimp [coeff]; ring

/-! ## Causal prefix evaluation and normalized row error -/

/-- Including the current token adds its weighted key features to the prefix state. -/
theorem state_succ (R i : ℕ) (F : ℕ → Vec R) (v : ℕ → ℝ) (t : Fin R) :
    state F v (i + 1) t = state F v i t + F i t * v i := sum_range_succ ..

/-- Contracting a prefix state equals the dense sum over its visible tokens. -/
theorem prefix_contract (R i : ℕ) (F : ℕ → Vec R) (u : Vec R) (v : ℕ → ℝ) :
    dot u (state F v i) = ∑ j ∈ range i, dot u (F j) * v j := by
  simp only [dot, state, mul_sum, sum_mul, mul_assoc]
  exact sum_comm

/-- Twelve independent states incur twelve copies of the storage and update costs. -/
theorem twelve_state_cost (R d N : ℕ) :
    (∑ _ : Fin 12, R * (d + 1)) = 12 * (R * (d + 1)) ∧
    (∑ _ : Fin 12, N * R * (d + 1)) = 12 * (N * R * (d + 1)) := by simp

/-- Strict crossover when each token costs one shared build and one readout per query head. -/
theorem group_break_even {G N : ℝ} (R : ℝ) (hG : 0 < G) (hN : 0 < N) :
    (G + 1) * N * R < G * N * (N + 1) / 2 ↔ 2 * (G + 1) * R / G < N + 1 := by
  rw [div_lt_iff₀ hG, lt_div_iff₀ (by norm_num : (0 : ℝ) < 2)]
  constructor <;> intro h
  · apply (mul_lt_mul_iff_left₀ hN).mp
    linarith only [h]
  · nlinarith only [mul_lt_mul_of_pos_right h hN]

/-- An additive error below the exponential floor gives positive weights and a lower bound on total mass. -/
theorem positive_relative_mass {n : ℕ} (x w : Vec n) (_hn : 0 < n) {B d : ℝ}
    (hd : 0 ≤ d) (hlt : d < Real.exp (-B)) (hx : ∀ j, -B ≤ x j)
    (hw : ∀ j, |w j - Real.exp (x j)| ≤ d) :
    (∀ j, 0 < w j ∧ |w j / Real.exp (x j) - 1| ≤ d * Real.exp B) ∧
      n * (Real.exp (-B) - d) ≤ ∑ j, w j := by
  have lower j : Real.exp (-B) - d ≤ w j := by
    linarith [(abs_le.mp (hw j)).1, Real.exp_le_exp.mpr (hx j)]
  refine ⟨fun j => ⟨by linarith [lower j], ?_⟩, ?_⟩
  · rw [div_sub_one (Real.exp_ne_zero _), abs_div, abs_of_pos (Real.exp_pos _), div_eq_mul_inv,
      ← Real.exp_neg]
    exact mul_le_mul (hw j) (Real.exp_le_exp.mpr (by linarith [hx j])) (Real.exp_pos _).le hd
  · simpa only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] using
      sum_le_sum (s := univ) (fun j _ => lower j)

open GQALandmarkNystromAndSharedProposal (softmaxMean weightedMean tanhR softmax_log_perturbation_tanh)

/-- A multiplicative envelope on positive weights controls the normalized value error. -/
theorem ratio_mean {n : ℕ} (hn : 0 < n) (w h v : Vec n) {l u a b : ℝ}
    (hl : 0 < l) (hlu : l ≤ u) (hw : ∀ j, 0 < w j)
    (hh : ∀ j, l * w j ≤ h j ∧ h j ≤ u * w j) (hv : ∀ j, a ≤ v j ∧ v j ≤ b) :
    |mean h v - mean w v| ≤ (b - a) * tau l u := by
  let c := (Real.log u + Real.log l) / 2
  let γ := (Real.log u - Real.log l) / 2
  have hu := hl.trans_le hlu
  have hhpos j := (mul_pos hl (hw j)).trans_le (hh j).1
  have hab := (hv ⟨0, hn⟩).1.trans (hv ⟨0, hn⟩).2
  have hg : 0 ≤ γ := by dsimp [γ]; linarith [Real.log_le_log hl hlu]
  have perturb := softmax_log_perturbation_tanh univ ⟨⟨0, hn⟩, mem_univ _⟩
    (fun j => Real.log (w j)) (fun j => Real.log (h j) - c) v a (b - a) γ
    (sub_nonneg.mpr hab) hg (by
      intro j _
      have low := Real.log_le_log (mul_pos hl (hw j)) (hh j).1
      have high := Real.log_le_log (hhpos j) (hh j).2
      rw [Real.log_mul hl.ne' (hw j).ne'] at low
      rw [Real.log_mul hu.ne' (hw j).ne'] at high
      dsimp [c, γ]
      exact abs_le.mpr ⟨by linarith, by linarith⟩)
    (fun j _ => ⟨(hv j).1, by linarith [(hv j).2]⟩)
  change |mean (fun j => Real.exp (Real.log (h j) - c)) v -
      mean (fun j => Real.exp (Real.log (w j))) v| ≤ _ at perturb
  rw [shift_mean] at perturb
  simp only [Real.exp_log (hw _), Real.exp_log (hhpos _)] at perturb
  have root (x : ℝ) (hx : 0 < x) : Real.exp (Real.log x / 2) = √x := by
    rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos hx]
    congr 1
    ring
  have heg : Real.exp γ = √u / √l := by
    rw [show γ = Real.log u / 2 - Real.log l / 2 by dsimp [γ]; ring,
      Real.exp_sub, root u hu, root l hl]
  have hsq : Real.exp (γ / 2) * Real.exp (γ / 2) = √u / √l := by
    rw [← Real.exp_add, show γ / 2 + γ / 2 = γ by ring, heg]
  have ht : tanhR (γ / 2) = tau l u := by
    rw [tanhR, Real.exp_neg, tau]
    have hmul := (eq_div_iff (Real.sqrt_pos.mpr hl).ne').mp hsq
    field_simp
    nlinarith only [hmul]
  rwa [ht] at perturb

/-- Two tokens with values zero and one attain the square-root ratio bound. -/
theorem ratio_attained {l u : ℝ} (hl : 0 < l) (hlu : l ≤ u) :
    ∃ w h v : Vec 2, (∀ j, 0 < w j ∧ l * w j ≤ h j ∧ h j ≤ u * w j ∧
      0 ≤ v j ∧ v j ≤ 1) ∧ |mean h v - mean w v| = tau l u := by
  have hu := hl.trans_le hlu
  have sl := Real.sqrt_pos.mpr hl
  have su := Real.sqrt_pos.mpr hu
  refine ⟨![√u, √l], ![l * √u, u * √l], ![0, 1], ?_, ?_⟩
  · intro j
    fin_cases j <;> simp [sl, su, hlu]
  · simp only [mean, dot, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
      mul_zero, mul_one, zero_add]
    have eqn : u * √l / (l * √u + u * √l) - √l / (√u + √l) = tau l u := by
      unfold tau
      field_simp
      nlinarith only [Real.sq_sqrt hl.le, Real.sq_sqrt hu.le,
        congrArg (fun x : ℝ => x * √u * √l) (Real.sq_sqrt hl.le),
        congrArg (fun x : ℝ => x * √u * √l) (Real.sq_sqrt hu.le)]
    rw [eqn, tau, abs_of_nonneg (div_nonneg (sub_nonneg.mpr (Real.sqrt_le_sqrt hlu)) (by positivity))]

/-! ## Retrieval on fully visible blocks -/

/-- The preferred-token probability condition is equivalent to a logit margin threshold. -/
theorem retrieval_gap {n : ℕ} (hn : 2 ≤ n) {e W : ℝ} (he : 0 < e) (he1 : e < 1) :
    1 - e ≤ Real.exp W / (Real.exp W + n - 1) ↔
      Real.log (((n : ℝ) - 1) * (1 - e) / e) ≤ W := by
  have hn' : (2 : ℝ) ≤ n := by exact_mod_cast hn
  have hpos : 0 < ((n : ℝ) - 1) * (1 - e) / e := div_pos (mul_pos (by linarith) (by linarith)) he
  rw [Real.log_le_iff_le_exp hpos, div_le_iff₀ he,
    le_div_iff₀ (by linarith [Real.exp_pos W] : 0 < Real.exp W + n - 1)]
  constructor <;> intro h <;> linarith only [h]

private theorem energy_trace {n : ℕ} (A : Mat n) : E2 A = (A * Aᵀ).trace := by
  simp [E2, Matrix.trace, Matrix.diag, Matrix.mul_apply, sq]

private theorem scaled_loss {n : ℕ} (A : Mat n) (c : ℝ) :
    ((n : ℝ) - A.rank) * c ^ 2 ≤ E2 (c • (1 : Mat n) - A) := by
  have hr : A.rank ≤ n := by simpa using A.rank_le_card_width
  have h := GDNContractiveQuantAndDecay.low_rank_identity_loss c A (le_refl A.rank)
  rw [Nat.cast_sub hr] at h
  exact h.trans_eq (sum_comm)

/-- The squared trace is bounded by rank times squared Frobenius norm for every real square matrix. -/
theorem trace_frobenius (n : ℕ) (A : Mat n) : A.trace ^ 2 ≤ (A.rank : ℝ) * E2 A := by
  have quadratic (c : ℝ) : 0 ≤ (A.rank : ℝ) * (c * c) + (-2 * A.trace) * c + E2 A := by
    have loss := scaled_loss A c
    rw [energy_trace] at loss
    simp only [Matrix.transpose_sub, Matrix.transpose_smul, Matrix.transpose_one, sub_mul, mul_sub,
      Matrix.smul_mul, Matrix.mul_smul] at loss
    simp only [Matrix.one_mul, Matrix.mul_one, Matrix.trace_sub, Matrix.trace_smul,
      smul_eq_mul, Matrix.trace_one, Fintype.card_fin, Matrix.trace_transpose, ← energy_trace] at loss
    linarith only [loss]
  have h := discrim_le_zero quadratic
  unfold discrim at h
  linarith only [h]

private theorem energy_entries {n : ℕ} (hn : 0 < n) (A : Mat n) (d t : ℝ)
    (hd : ∀ i, A i i ^ 2 ≤ d) (ht : ∀ i j, i ≠ j → A i j ^ 2 ≤ t) :
    E2 A ≤ n * (d + ((n : ℝ) - 1) * t) := by
  have row (i : Fin n) : ∑ j, A i j ^ 2 ≤ d + ((n : ℝ) - 1) * t := by
    rw [← sum_erase_add univ _ (mem_univ i), add_comm d]
    apply add_le_add _ (hd i)
    have b := sum_le_sum (s := univ.erase i) fun j hj => ht i j (ne_of_mem_erase hj).symm
    simpa [card_erase_of_mem, Nat.cast_sub hn] using b
  simpa only [E2, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] using
    sum_le_sum (s := univ) (fun i _ => row i)

/-- Composing two entrywise error budgets gives a trace-based rank bound near the identity. -/
theorem identity_rank {n : ℕ} (P A : Mat n) (hn : 0 < n) {e h : ℝ}
    (_he : 0 ≤ e) (_hh : 0 ≤ h) (ht : e + h < 1) (hP : close P 1 e) (hA : close A P h) :
    n * (1 - (e + h)) ^ 2 ≤ (A.rank : ℝ) * ((1 + (e + h)) ^ 2 + ((n : ℝ) - 1) * (e + h) ^ 2) := by
  let t := e + h
  have near (i j : Fin n) : |A i j - (1 : Mat n) i j| ≤ t := by
    exact (abs_sub_le (A i j) (P i j) _).trans (by linarith [hP i j, hA i j])
  have diag (i : Fin n) : |A i i - 1| ≤ t := by simpa using near i i
  have tr : n * (1 - t) ≤ A.trace := by
    have hsum := sum_le_sum (s := univ) (fun i _ => show 1 - t ≤ A i i by linarith [(abs_le.mp (diag i)).1])
    simpa only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, Matrix.trace, Matrix.diag] using hsum
  have bound := energy_entries hn A ((1 + t) ^ 2) (t ^ 2) (fun i => by
    apply sq_le_sq' <;> linarith [(abs_le.mp (diag i)).1, (abs_le.mp (diag i)).2]) (fun i j hij => by
    have hbound : |A i j| ≤ t := by simpa [Matrix.one_apply, hij] using near i j
    exact sq_le_sq' (abs_le.mp hbound).1 (abs_le.mp hbound).2)
  have npos : (0 : ℝ) < n := by exact_mod_cast hn
  have sqtr := pow_le_pow_left₀ (mul_nonneg npos.le (sub_nonneg.mpr ht.le)) tr 2
  have hprod := mul_le_mul_of_nonneg_left bound (Nat.cast_nonneg A.rank)
  apply (mul_le_mul_iff_right₀ npos).mp
  nlinarith only [sqtr, trace_frobenius n A, hprod]

private theorem rank_factor {n : ℕ} (A : Mat n) :
    ∃ U F : Fin n → Vec A.rank, ∀ i j, A i j = dot (U i) (F j) := by
  let V := A.mulVecLin.range
  let b := Module.finBasis ℝ V
  let col (j : Fin n) : V := ⟨A.col j, by
    dsimp [V]
    rw [Matrix.range_mulVecLin]
    exact Submodule.subset_span ⟨j, rfl⟩⟩
  refine ⟨fun i s => (b s).val i, fun j s => b.repr (col j) s, fun i j => ?_⟩
  have h := congrArg (fun v : V => v.val i) (b.sum_repr (col j))
  simp only [AddSubmonoidClass.coe_finsetSum, SetLike.val_smul, Finset.sum_apply, Pi.smul_apply,
    smul_eq_mul] at h
  exact h.symm.trans (sum_congr rfl fun _ _ => mul_comm ..)

/-- An entrywise power gives a finite Alon inequality for each positive power. -/
theorem alon_power {n k : ℕ} (A : Mat n) (hn : 0 < n) (_hk : 0 < k) {u : ℝ}
    (_hu : 0 ≤ u) (hd : ∀ i, A i i = 1) (ho : ∀ i j, i ≠ j → |A i j| ≤ u) :
    (n : ℝ) ≤ ((A.rank + k - 1).choose k : ℝ) * (1 + ((n : ℝ) - 1) * u ^ (2 * k)) := by
  let B := Matrix.of (fun i j => A i j ^ k)
  obtain ⟨U, F, fac⟩ := rank_factor A
  let L := Matrix.of (fun i (s : Sym (Fin A.rank) k) =>
    (s.val.countPerms : ℝ) * monomialFeature (U i) s)
  let K := Matrix.of (fun (s : Sym (Fin A.rank) k) j => monomialFeature (F j) s)
  have eqn : B = L * K := by ext i j; exact (congrArg (·^k) (fac i j)).trans (homogeneous ..)
  have rank : B.rank ≤ (A.rank + k - 1).choose k := by
    rw [eqn]
    exact (Matrix.rank_mul_le_left _ _).trans (by simpa [Sym.card_sym_eq_choose] using L.rank_le_card_width)
  have energy := energy_entries hn B 1 (u ^ (2 * k)) (by simp [B, hd]) (fun i j hij => by
    change (A i j ^ k) ^ 2 ≤ _
    rw [← sq_abs, abs_pow, ← pow_mul, Nat.mul_comm k 2]
    exact pow_le_pow_left₀ (abs_nonneg _) (ho i j hij) _)
  have tr : B.trace = n := by simp [Matrix.trace, Matrix.diag, B, hd]
  have rank' : (B.rank : ℝ) ≤ (A.rank + k - 1).choose k := by exact_mod_cast rank
  have ht := (trace_frobenius n B).trans (mul_le_mul rank' energy
    (sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _))
  rw [tr] at ht
  apply (mul_le_mul_iff_right₀ (show (0 : ℝ) < n by exact_mod_cast hn)).mp
  linarith only [ht]

private theorem choose_upper (m k : ℕ) (hk : 0 < k) :
    (m.choose k : ℝ) ≤ (3 * m / k) ^ k := by
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  have term := Real.pow_div_factorial_le_exp k hk'.le k
  have expk : Real.exp k ≤ (3 : ℝ) ^ k := by
    rw [← mul_one (k : ℝ), Real.exp_nat_mul]
    exact pow_le_pow_left₀ (Real.exp_pos _).le Real.exp_one_lt_three.le _
  calc (m.choose k : ℝ) ≤ (m : ℝ) ^ k / k.factorial := Nat.choose_le_pow_div k m
       _ = ((m : ℝ) / k) ^ k * ((k : ℝ) ^ k / k.factorial) := by rw [div_pow]; field_simp
       _ ≤ ((m : ℝ) / k) ^ k * 3 ^ k := mul_le_mul_of_nonneg_left (term.trans expk) (by positivity)
       _ = _ := by rw [← mul_pow]; congr 1; ring

/-- Choosing the power from the log ratio yields an explicit logarithmic rank bound. -/
theorem alon_log {n : ℕ} (A : Mat n) (hn : 0 < n) {u : ℝ} (hu : 0 < u)
    (hs : (√(n : ℝ))⁻¹ ≤ u) (hu4 : u ≤ 1 / 4) (hd : ∀ i, A i i = 1)
    (ho : ∀ i j, i ≠ j → |A i j| ≤ u) :
    Real.log n / (40 * u ^ 2 * Real.log (1 / u)) ≤ A.rank := by
  let L := Real.log (1 / u)
  have hL : 0 < L := Real.log_pos ((one_lt_div hu).mpr (by linarith))
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hlog : 2 * L ≤ Real.log n := by
    have h := Real.log_le_log (inv_pos.mpr (Real.sqrt_pos.mpr hn')) hs
    dsimp [L]
    rw [Real.log_inv, Real.log_sqrt hn'.le] at h
    rw [one_div, Real.log_inv]
    linarith
  let x := Real.log n / (2 * L)
  let k := ⌊x⌋₊
  have one : 1 ≤ x := (le_div_iff₀ (by positivity)).mpr (by linarith)
  have hk : 1 ≤ k := (Nat.one_le_floor_iff x).mpr one
  have hk' : (1 : ℝ) ≤ k := by exact_mod_cast hk
  have kle : (k : ℝ) ≤ x := Nat.floor_le (by linarith)
  have xle : x ≤ 2 * k := by linarith [Nat.lt_floor_add_one x]
  have logu : Real.log u = -L := by simp [L]
  have powBound : 1 ≤ (n : ℝ) * u ^ (2 * k) := by
    apply Real.log_nonneg_iff (by positivity) |>.mp
    rw [Real.log_mul hn'.ne' (pow_ne_zero _ hu.ne'), Real.log_pow, logu]
    push_cast
    have := (le_div_iff₀ (by positivity : 0 < 2 * L)).mp kle
    linarith
  let m := A.rank + k - 1
  let Ck : ℝ := m.choose k
  have hC : 0 ≤ Ck := Nat.cast_nonneg _
  have finite : (n : ℝ) ≤ Ck * (1 + ((n : ℝ) - 1) * u ^ (2 * k)) := alon_power A hn hk hu.le hd ho
  have lower : 1 ≤ 2 * Ck * u ^ (2 * k) := by
    apply (mul_le_mul_iff_right₀ hn').mp
    have enlarge : 1 + ((n : ℝ) - 1) * u ^ (2 * k) ≤ 2 * ((n : ℝ) * u ^ (2 * k)) := by
      linarith [pow_nonneg hu.le (2 * k)]
    linarith only [finite.trans (mul_le_mul_of_nonneg_left enlarge hC)]
  have two : (2 : ℝ) ≤ 2 ^ k := by simpa using
    (pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2) hk)
  have powLe : 1 ≤ (6 * (m : ℝ) / k * u ^ 2) ^ k := by
    calc 1 ≤ _ := lower
         _ ≤ (2 : ℝ) ^ k * (3 * (m : ℝ) / k) ^ k * u ^ (2 * k) := by
           gcongr
           exact choose_upper m k hk
         _ = _ := by rw [pow_mul, ← mul_pow, ← mul_pow]; congr 1; ring
  have base := (one_le_pow_iff_of_nonneg (by positivity) (Nat.ne_of_gt hk)).mp powLe
  rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity : (0 : ℝ) < k)] at base
  have mle : (m : ℝ) ≤ (A.rank : ℝ) + k := by exact_mod_cast Nat.sub_le (A.rank + k) 1
  have u2 : u ^ 2 ≤ 1 / 16 := by nlinarith [mul_self_le_mul_self hu.le hu4]
  have kbound : (k : ℝ) ≤ 10 * (A.rank : ℝ) * u ^ 2 := by
    nlinarith only [base, mul_le_mul_of_nonneg_right mle (sq_nonneg u),
      mul_le_mul_of_nonneg_left u2 (show (0 : ℝ) ≤ k by positivity)]
  have final := (div_le_iff₀ (by positivity : 0 < 2 * L)).mp xle
  apply (div_le_iff₀ (by change 0 < 40 * u ^ 2 * L; positivity)).mpr
  change Real.log n ≤ _ * (40 * u ^ 2 * L)
  linarith only [final, mul_le_mul_of_nonneg_right kbound hL.le]

/-- Each missing rank dimension costs at least `n` units of squared Frobenius error. -/
theorem hadamard_residual {n : ℕ} (H A : Mat n) (hH : H * Hᵀ = (n : ℝ) • 1) :
    n * ((n : ℝ) - A.rank) ≤ E2 (H - A) := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [E2]
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have inv : H * ((n : ℝ)⁻¹ • Hᵀ) = 1 := by simp [hH, smul_smul, hn'.ne']
  have rev := mul_eq_one_comm.mp inv
  have rev' := congrArg (fun M : Mat n => (n : ℝ) • M) rev
  have gram : Hᵀ * H = (n : ℝ) • 1 := by simpa [Matrix.smul_mul, smul_smul, hn'.ne'] using rev'
  let E := H - A
  have calcE : E2 (Hᵀ * E) = n * E2 E := by
    rw [energy_trace, Matrix.transpose_mul, Matrix.transpose_transpose, ← Matrix.mul_assoc,
      Matrix.trace_mul_cycle, ← Matrix.mul_assoc, hH]
    simp [Matrix.trace_smul, energy_trace, smul_eq_mul]
  have loss := scaled_loss (Hᵀ * A) n
  have factor : (n : ℝ) • (1 : Mat n) - Hᵀ * A = Hᵀ * E := by rw [← gram, ← mul_sub]
  rw [factor, calcE] at loss
  have rank : ((Hᵀ * A).rank : ℝ) ≤ A.rank := by exact_mod_cast Matrix.rank_mul_le_right Hᵀ A
  apply (mul_le_mul_iff_right₀ hn').mp
  nlinarith only [loss, mul_le_mul_of_nonneg_right rank (sq_nonneg (n : ℝ))]

/-- Undoing the positive row normalization transfers the Hadamard obstruction with one extra rank. -/
theorem hadamard_softmax {n : ℕ} (H P A : Mat n) (hn : 0 < n)
    (hH : H * Hᵀ = (n : ℝ) • 1) (z : Vec n) {β η M : ℝ} (hβ : 0 < β) (_hη : 0 ≤ η)
    (hz : ∀ i, 0 < z i ∧ z i ≤ M) (enc : ∀ i j, z i * P i j = 1 + β * H i j)
    (hc : close A P η) : n * (1 - (M * η / β) ^ 2) ≤ (A.rank : ℝ) + 1 := by
  let L := Matrix.diagonal fun i => z i / β
  let O : Mat n := Matrix.vecMulVec (fun _ => -(1 / β)) (fun _ => 1)
  let B := L * A + O
  have rank : B.rank ≤ A.rank + 1 := by
    have hO : O.rank ≤ 1 := Matrix.rank_vecMulVec_le _ _
    apply le_trans _ (Nat.add_le_add (Matrix.rank_mul_le_right L A) hO)
    change Module.finrank ℝ (L * A + O).mulVecLin.range ≤ _
    rw [Matrix.mulVecLin_add]
    exact (Submodule.finrank_mono (LinearMap.range_add_le ..)).trans
      (Submodule.finrank_add_le_finrank_add_finrank ..)
  have entry (i j : Fin n) : |(H - B) i j| ≤ M * η / β := by
    have eqn : (H - B) i j = (z i * (P i j - A i j)) / β := by
      simp only [B, L, O, Matrix.sub_apply, Matrix.add_apply, Matrix.diagonal_mul,
        Matrix.vecMulVec_apply, mul_one]
      field_simp
      linarith only [enc i j]
    rw [eqn, abs_div, abs_mul, abs_of_pos (hz i).1, abs_of_pos hβ, abs_sub_comm]
    apply div_le_div_of_nonneg_right _ hβ.le
    exact mul_le_mul (hz i).2 (hc i j) (abs_nonneg _) ((hz i).1.le.trans (hz i).2)
  have row (i : Fin n) : ∑ j, (H - B) i j ^ 2 ≤ n * (M * η / β) ^ 2 := by
    have h := sum_le_sum (s := univ) (fun j _ =>
      sq_le_sq' (abs_le.mp (entry i j)).1 (abs_le.mp (entry i j)).2)
    simpa only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] using h
  have hsum := sum_le_sum (s := univ) (fun i _ => row i)
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
  have loss := hadamard_residual H B hH
  have rk : (B.rank : ℝ) ≤ (A.rank : ℝ) + 1 := by exact_mod_cast rank
  apply le_trans _ rk
  apply (mul_le_mul_iff_right₀ (show (0 : ℝ) < n by exact_mod_cast hn)).mp
  unfold E2 at loss
  linarith only [loss, hsum]

/-- On a fully visible block, row normalization preserves the feature-width upper bound. -/
theorem visible_block_rank {n R : ℕ} (U F : Fin n → Vec R) (z : Vec n) :
    (Matrix.of (fun i j => dot (U i) (F j) / z i)).rank ≤ R := by
  let L := Matrix.of (fun i t => U i t / z i)
  let K := Matrix.of (fun t j => F j t)
  have eqn : Matrix.of (fun i j => dot (U i) (F j) / z i) = L * K := by
    ext i j
    simp [L, K, Matrix.mul_apply, dot, div_eq_mul_inv, sum_mul, mul_right_comm]
  rw [eqn]
  exact (Matrix.rank_mul_le_left _ _).trans (by simpa using L.rank_le_card_width)

/-- The causal matrix of geometric weights `t ^ j`, normalized over the visible prefix of each
row. -/
def geo (n : ℕ) (t : ℝ) : Mat n := Matrix.of fun i j =>
  if j ≤ i then t ^ j.val / ∑ k ∈ range (i.val + 1), t ^ k else 0

/-- Causal geometric weights have full matrix rank and diagonal probability above `1 - 1 / t`. -/
theorem causal_geom (n : ℕ) {t : ℝ} (ht : 1 < t) :
    (geo n t).rank = n ∧ ∀ i, 1 - 1 / t < geo n t i i := by
  have ht0 : 0 < t := by linarith
  have mass (i : Fin n) : 0 < ∑ k ∈ range (i.val + 1), t ^ k :=
    sum_pos (fun _ _ => pow_pos ht0 _) ⟨0, mem_range.mpr (Nat.succ_pos _)⟩
  constructor
  · rw [Matrix.rank_of_det_ne_zero, Fintype.card_fin]
    rw [Matrix.det_of_isLowerTriangular]
    · apply prod_ne_zero_iff.mpr
      intro i _
      simp [geo, (mass i).ne', ht0.ne']
    · intro i j hij
      change i < j at hij
      simp [geo, not_le.mpr hij]
  · intro i
    simp only [geo, Matrix.of_apply, le_refl, ite_true]
    rw [lt_div_iff₀ (mass i), sub_mul, one_mul, div_mul_eq_mul_div, one_mul,
      sub_lt_iff_lt_add, ← sub_lt_iff_lt_add', lt_div_iff₀ ht0]
    have h := geom_sum_mul t (i.val + 1)
    rw [pow_succ] at h
    linarith only [h]

/-! ## Convolution costs and polynomial functions of a matrix -/

/-- Accumulating the work over dyadic levels adds one power of the level index. -/
theorem dyadic_charge (T : ℕ → ℝ) {C α : ℝ} (hC : 0 ≤ C) (hα : 0 ≤ α) (h0 : T 0 = 0)
    (hs : ∀ k : ℕ, T (k + 1) ≤ 2 * T k + C * 2 ^ k * ((k : ℝ) + 1) ^ α) (k : ℕ) :
    T k ≤ (C / 2) * 2 ^ k * k * (k : ℝ) ^ α := by
  induction k with
  | zero => simp [h0]
  | succ k ih =>
    have hm := Real.rpow_le_rpow (Nat.cast_nonneg k : (0 : ℝ) ≤ k)
      (show (k : ℝ) ≤ k + 1 by linarith) hα
    calc T (k + 1) ≤ _ := hs k
         _ ≤ 2 * ((C / 2) * 2 ^ k * k * ((k : ℝ) + 1) ^ α) + C * 2 ^ k * ((k : ℝ) + 1) ^ α := by
           gcongr
           exact ih.trans (mul_le_mul_of_nonneg_left hm (by positivity))
         _ = _ := by push_cast; rw [pow_succ]; ring

/-- The causal lag sum reads coefficient `i` of the linear convolution. -/
theorem toeplitz_prefix {n : ℕ} (h v : Vec n) (i : Fin n) :
    (∑ j ∈ Iic i, h ⟨i.val - j.val, (Nat.sub_le ..).trans_lt i.isLt⟩ * v j) =
      ∑ j : Fin n, ∑ k : Fin n, if j.val + k.val = i.val then v j * h k else 0 := by
  rw [← filter_univ_mem (Iic i), sum_filter]
  apply sum_congr rfl
  intro j _
  by_cases hj : j ≤ i
  · let k : Fin n := ⟨i.val - j.val, (Nat.sub_le ..).trans_lt i.isLt⟩
    have eqk (a : Fin n) : j.val + a.val = i.val ↔ a = k := by
      change j.val ≤ i.val at hj
      constructor
      · intro ha
        apply Fin.ext
        dsimp [k]
        omega
      · rintro rfl
        dsimp [k]
        omega
    simp [hj, eqk, k, mul_comm]
  · have none (a : Fin n) : j.val + a.val ≠ i.val := by
      change ¬ j.val ≤ i.val at hj
      omega
    simp [hj, none]

/-- A factor-two overhead gives an exact crossover for the exponent saving in Result 130. -/
theorem fourier_threshold {k : ℝ} (hk : 0 < k) :
    2 < k ^ (1 / (10 ^ 13 : ℝ)) ↔ (2 : ℝ) ^ (10 ^ 13 : ℕ) < k := by
  have hd : (0 : ℝ) < 10 ^ 13 := by positivity
  rw [← Real.rpow_natCast (x := (2 : ℝ)) (10 ^ 13), Nat.cast_pow, Nat.cast_ofNat]
  rw [← Real.rpow_lt_rpow_iff (by norm_num : (0 : ℝ) ≤ 2) (Real.rpow_nonneg hk.le _) hd,
    ← Real.rpow_mul hk.le, one_div_mul_cancel hd.ne', Real.rpow_one]

open scoped Matrix.Norms.L2Operator

/-- Numerical range in Euclidean coordinates on the complex unit sphere. -/
def wr {n : ℕ} (A : Cm n) : Set ℂ :=
  {z | ∃ x : Fin n → ℂ, (∑ i, ‖x i‖ ^ 2) = 1 ∧
    (∑ i, star (x i) * (A.mulVec x) i) = z}

/-- The constant-two Crouzeix bound for polynomials of `A` on its numerical range. -/
def hC2 {n : ℕ} (A : Cm n) : Prop :=
  ∀ (P : Polynomial ℂ) (e : ℝ), 0 ≤ e → (∀ z ∈ wr A, ‖P.eval z‖ ≤ e) →
    ‖Polynomial.aeval A P‖ ≤ 2 * e

/-- The numerical-range inequality applied to the residual polynomial bounds its operator norm. -/
theorem crouzeix_residual {n : ℕ} (A : Cm n) (P Q : Polynomial ℂ) {e : ℝ}
    (he : 0 ≤ e) (hc : hC2 A) (hb : ∀ z ∈ wr A, ‖P.eval z - Q.eval z‖ ≤ e) :
    ‖Polynomial.aeval A P - Polynomial.aeval A Q‖ ≤ 2 * e := by
  simpa using hc (P - Q) e he (by simpa using hb)

/-- The two-dimensional nilpotent shift with a single one on the subdiagonal. -/
def J : Cm 2 := !![0, 0;1, 0]

/-- The two-dimensional causal shift has operator norm one and numerical radius exactly one half. -/
theorem jordan_witness :
    J ^ 2 = 0 ∧ ‖J‖ = 1 ∧ (∀ z ∈ wr J, ‖z‖ ≤ 1 / 2) ∧ (1 / 2 : ℂ) ∈ wr J := by
  have gram : Jᴴ * J = Matrix.diagonal (Pi.single (M := fun _ : Fin 2 => ℂ) 0 1) := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [J, Matrix.mul_apply, Fin.sum_univ_two]
  have hn := Matrix.l2_opNorm_conjTranspose_mul_self J
  rw [gram, Matrix.l2_opNorm_diagonal, Pi.norm_single, norm_one] at hn
  have form (x : Fin 2 → ℂ) : (∑ i, star (x i) * J.mulVec x i) = star (x 1) * x 0 := by
    simp [J, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  refine ⟨?_, by nlinarith [norm_nonneg J], ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [J, sq, Matrix.mul_apply, Fin.sum_univ_two]
  · rintro _ ⟨x, hx, rfl⟩
    rw [form, norm_mul, norm_star]
    rw [Fin.sum_univ_two] at hx
    nlinarith [sq_nonneg (‖x 0‖ - ‖x 1‖)]
  · let a : ℝ := √(1 / 2)
    have ha : a ^ 2 = 1 / 2 := Real.sq_sqrt (by norm_num)
    refine ⟨fun _ => (a : ℂ), ?_, ?_⟩
    · simp only [Fin.sum_univ_two, Complex.norm_real, Real.norm_eq_abs, sq_abs, ha]
      norm_num
    · rw [form]
      simp only [Complex.star_def, Complex.conj_ofReal, ← Complex.ofReal_mul]
      rw [show a * a = 1 / 2 by linarith only [ha]]
      norm_num

/-! ## Prefix and hybrid output certificates -/

/-- Contracting the value and mass states gives a certified approximation to the exponential mean. -/
theorem certified_prefix {n R : ℕ} (hn : 0 < n) (u : Vec R) (F : ℕ → Vec R)
    (v : ℕ → ℝ) (x : Vec n) {l h a b : ℝ} (hl : 0 < l) (hlh : l ≤ h)
    (hw : ∀ j : Fin n, l * Real.exp (x j) ≤ dot u (F j) ∧ dot u (F j) ≤ h * Real.exp (x j))
    (hv : ∀ j : Fin n, a ≤ v j ∧ v j ≤ b) :
    |dot u (state F v n) / dot u (state F (fun _ => 1) n) -
      mean (fun j => Real.exp (x j)) (fun j => v j)| ≤ (b - a) * tau l h := by
  rw [prefix_contract, prefix_contract, ← Fin.sum_univ_eq_sum_range,
    ← Fin.sum_univ_eq_sum_range]
  simpa only [mean, dot, mul_one] using
    ratio_mean hn (fun j => Real.exp (x j)) (fun j => dot u (F j)) (fun j => v j)
      hl hlh (fun _ => Real.exp_pos _) hw hv

/-- Correcting every heavy token leaves an error proportional to the true mass on its complement. -/
theorem hybrid_tail_mass {n : ℕ} (H : Finset (Fin n)) (w h v : Vec n) {a b e : ℝ}
    (hw : ∀ j, 0 ≤ w j) (hh : ∀ j, 0 ≤ h j) (hW : 0 < ∑ j, w j)
    (hH : 0 < ∑ j, h j) (hv : ∀ j, a ≤ v j ∧ v j ≤ b) (he : 0 ≤ e)
    (hex : ∀ j ∈ H, h j = w j) (ht : ∀ j ∉ H, |h j - w j| ≤ e * w j) :
    |mean h v - mean w v| ≤ (b - a) * e * (∑ j ∈ Hᶜ, w j) / ∑ j, w j := by
  let y := mean h v
  have hy : y * (∑ j, h j) = dot h v := div_mul_cancel₀ _ hH.ne'
  have lo : a ≤ y := by
    apply (le_div_iff₀ hH).mpr
    rw [mul_sum]
    exact sum_le_sum fun j _ => by simpa [mul_comm a] using mul_le_mul_of_nonneg_left (hv j).1 (hh j)
  have hi : y ≤ b := by
    apply (div_le_iff₀ hH).mpr
    rw [mul_sum]
    exact sum_le_sum fun j _ => by simpa [mul_comm b] using mul_le_mul_of_nonneg_left (hv j).2 (hh j)
  have center : ∑ j, (h j - w j) * (v j - y) = y * (∑ j, w j) - dot w v := by
    simp only [sub_mul, mul_sub, sum_sub_distrib, ← sum_mul, dot]
    unfold dot at hy
    linarith only [hy]
  have bound : ∑ j, |(h j - w j) * (v j - y)| ≤ (b - a) * e * (∑ j ∈ Hᶜ, w j) := by
    rw [← sum_compl_add_sum H, sum_eq_zero (s := H) (fun j hj => by simp [hex j hj]),
      add_zero, mul_sum]
    apply sum_le_sum
    intro j hj
    rw [abs_mul]
    calc _ ≤ (e * w j) * (b - a) := mul_le_mul (ht j (mem_compl.mp hj))
                   (abs_le.mpr ⟨by linarith [(hv j).1], by linarith [(hv j).2]⟩)
                   (abs_nonneg _) (mul_nonneg he (hw j))
         _ = _ := by ring
  change |y - dot w v / _| ≤ _
  rw [sub_div' hW.ne', abs_div, abs_of_pos hW, ← center]
  exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs ..).trans bound) hW.le

end

end MLResearch.GQAChebyshevRankAndDFT
