/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import MLResearch.QSACertifiedQuantizedIndex
import Mathlib.LinearAlgebra.Matrix.HadamardMatrix
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.Normed.Group.Constructions

/-!
# Signed Hadamard rotation and certified quantization

All scores and residual certificates below use real arithmetic. The norm of a
function on `Fin d` is its maximum absolute coordinate. Euclidean energies are
written as sums of squares.
-/

namespace MLResearch.QSAMoonshotHadamardQuant

open Finset Matrix
open scoped Kronecker

variable {d : ℕ}

private def seed : Matrix (Fin 2) (Fin 2) ℝ := !![1, 1; 1, -1]

private theorem seed_ok : seed.IsHadamard := by
  constructor
  · intro i j
    apply Unitary.mem_iff_eq_one_or_eq_neg_one.mpr
    fin_cases i <;> fin_cases j <;> norm_num [seed]
  · ext i j
    fin_cases i <;> fin_cases j <;> norm_num [seed, Matrix.mul_apply, Fin.sum_univ_two,
      Matrix.one_apply]
  · ext i j
    fin_cases i <;> fin_cases j <;> norm_num [seed, Matrix.mul_apply, Fin.sum_univ_two,
      Matrix.one_apply]

private def doubleIndex (m : ℕ) : Fin 2 × Fin (2 ^ m) ≃ Fin (2 ^ (m + 1)) :=
  finProdFinEquiv.trans (finCongr (by rw [pow_succ, Nat.mul_comm]))

/-- The Sylvester matrix in binary index order, obtained by iterating the two-point
Hadamard butterfly starting at the one-dimensional identity. -/
def sylvester : (m : ℕ) → Matrix (Fin (2 ^ m)) (Fin (2 ^ m)) ℝ
  | 0 => 1
  | m + 1 => Matrix.reindex (doubleIndex m) (doubleIndex m) (seed ⊗ₖ sylvester m)

/-- Every recursively constructed Sylvester matrix satisfies both Hadamard Gram identities. -/
theorem sylvester_isHadamard (m : ℕ) : (sylvester m).IsHadamard := by
  induction m with
  | zero =>
    constructor
    · intro i j
      have h : i = j := Fin.ext (by have := i.isLt; have := j.isLt; norm_num at *)
      simp [sylvester, Matrix.one_apply, h]
    · simp [sylvester]
    · simp [sylvester]
  | succ m ih => exact (seed_ok.kronecker ih).reindex _ _

private theorem entry_sq {W : Matrix (Fin d) (Fin d) ℝ} (hW : W.IsHadamard)
    (i j : Fin d) : W i j ^ 2 = 1 := by
  rcases Unitary.mem_iff_eq_one_or_eq_neg_one.mp (hW.apply_mem i j) with h | h <;> simp [h]

/-- Every power-of-two order has an explicit real sign matrix with Gram matrix
equal to its order times the identity. -/
theorem hadamard_exists_pow2 (m : ℕ) :
    ∃ W : Matrix (Fin (2 ^ m)) (Fin (2 ^ m)) ℝ,
      W.IsHadamard ∧ (∀ i j, W i j = 1 ∨ W i j = -1) ∧
      Wᵀ * W = (2 : ℝ) ^ m • 1 := by
  have h := sylvester_isHadamard m
  exact ⟨_, h, fun i j => Unitary.mem_iff_eq_one_or_eq_neg_one.mp (h.apply_mem i j),
    by simpa using h.conjTranspose_mul⟩

/-- Divide every entry of the unnormalized matrix by the square root of its order. -/
noncomputable def normalized (W : Matrix (Fin d) (Fin d) ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  (√(d : ℝ))⁻¹ • W

private theorem abs_of_sq_one {a : ℝ} (h : a^2 = 1) : |a| = 1 := by
  rcases sq_eq_one_iff.mp h with h | h <;> simp [h]

/-- Every entry of a normalized real Hadamard matrix has the same absolute value. -/
theorem normalized_flat (W : Matrix (Fin d) (Fin d) ℝ) (hW : W.IsHadamard)
    (i j : Fin d) : |normalized W i j| = 1 / √(d : ℝ) := by
  change |(√(d : ℝ))⁻¹ * W i j| = _
  rw [abs_mul, abs_of_sq_one (entry_sq hW i j), mul_one, abs_of_nonneg (by positivity), one_div]

/-- The common rotation of keys and queries, with a diagonal sign change before the butterfly. -/
noncomputable def transform (W : Matrix (Fin d) (Fin d) ℝ) (σ k : Fin d → ℝ) : Fin d → ℝ :=
  normalized W *ᵥ (σ * k)

private theorem transform_apply (W : Matrix (Fin d) (Fin d) ℝ) (σ k : Fin d → ℝ) (i : Fin d) :
    transform W σ k i = (∑ j, W i j * (σ j * k j)) / √(d : ℝ) := by
  simp [transform, normalized, Matrix.mulVec, dotProduct, div_eq_inv_mul, mul_sum, mul_assoc]

/-- A scaled column Gram identity suffices for exact preservation of every signed query-key dot. -/
theorem hadamard_inner_eq (W : Matrix (Fin d) (Fin d) ℝ) (hW : Wᵀ * W = (d : ℝ) • 1)
    (σ : Fin d → ℝ) (hσ : ∀ j, σ j ^ 2 = 1) (q k : Fin d → ℝ) :
    transform W σ q ⬝ᵥ transform W σ k = q ⬝ᵥ k := by
  rcases Nat.eq_zero_or_pos d with rfl | hd
  · simp [dotProduct]
  have hGram (x y : Fin d → ℝ) : (W *ᵥ x) ⬝ᵥ (W *ᵥ y) = (d : ℝ) * (x ⬝ᵥ y) := by
    rw [← dotProduct_transpose_mulVec, mulVec_mulVec, hW, smul_mulVec, one_mulVec,
      dotProduct_smul, smul_eq_mul, dotProduct_comm y x]
  have hs : (σ * q) ⬝ᵥ (σ * k) = q ⬝ᵥ k := by
    apply sum_congr rfl
    intro j _
    change σ j * q j * (σ j * k j) = _
    linear_combination q j * k j * hσ j
  simp only [transform, normalized, smul_mulVec, smul_dotProduct, dotProduct_smul,
    smul_eq_mul, hGram, hs]
  have hp : 0 < (d : ℝ) := by exact_mod_cast hd
  field_simp [Real.sqrt_ne_zero'.mpr hp]
  rw [Real.sq_sqrt hp.le]

/-- The common rotation preserves Euclidean energy. -/
theorem hadamard_norm_sq_eq (W : Matrix (Fin d) (Fin d) ℝ) (hW : Wᵀ * W = (d : ℝ) • 1)
    (σ : Fin d → ℝ) (hσ : ∀ j, σ j ^ 2 = 1) (k : Fin d → ℝ) :
    ∑ i, (transform W σ k i) ^ 2 = ∑ i, (k i) ^ 2 := by
  simpa only [dotProduct, sq] using hadamard_inner_eq W hW σ hσ k k

/-- Rotating both operands preserves the complete four-head QSA ReLU score. -/
theorem hadamard_relu4_eq (W : Matrix (Fin d) (Fin d) ℝ) (hW : Wᵀ * W = (d : ℝ) • 1)
    (σ : Fin d → ℝ) (hσ : ∀ j, σ j ^ 2 = 1) (q : Fin 4 → Fin d → ℝ) (k : Fin d → ℝ) :
    (∑ h, max 0 (transform W σ (q h) ⬝ᵥ transform W σ k)) =
      ∑ h, max 0 (q h ⬝ᵥ k) := by
  simp only [hadamard_inner_eq W hW σ hσ]

/-- On any flat normalized row, the squared crest is bounded by the support size,
for every choice of input signs and every placement of the nonzero coordinates. -/
theorem sparse_crest_collapse (H : Matrix (Fin d) (Fin d) ℝ) (i : Fin d)
    (hH : ∀ j, |H i j| = 1 / √(d : ℝ)) (σ k : Fin d → ℝ)
    (hσ : ∀ j, σ j ^ 2 = 1) (S : Finset (Fin d)) (hk : ∀ j ∉ S, k j = 0) :
    (d : ℝ) * ((H *ᵥ (σ * k)) i) ^ 2 ≤ S.card * ∑ j, (k j) ^ 2 := by
  have hd : 0 < (d : ℝ) := by exact_mod_cast (Nat.zero_lt_of_lt i.isLt)
  have flat (j) : (H i j * σ j) ^ 2 = 1 / (d : ℝ) := by
    rw [mul_pow, hσ, mul_one, ← sq_abs, hH, div_pow, one_pow, Real.sq_sqrt hd.le]
  have hs : (H *ᵥ (σ * k)) i = ∑ j ∈ S, (H i j * σ j) * k j := by
    change (∑ j, H i j * (σ j * k j)) = _
    simp_rw [← mul_assoc]
    exact (sum_subset (subset_univ S) (fun j _ hj => by simp [hk j hj])).symm
  have he : ∑ j ∈ S, (k j) ^ 2 = ∑ j, (k j) ^ 2 :=
    sum_subset (subset_univ S) (fun j _ hj => by simp [hk j hj])
  have h := sum_mul_sq_le_sq_mul_sq S (fun j => H i j * σ j) k
  simp only [flat, sum_const, nsmul_eq_mul, he] at h
  rw [hs]
  calc
    _ ≤ (d : ℝ) * ((S.card * (1 / (d : ℝ))) * ∑ j, (k j) ^ 2) :=
      mul_le_mul_of_nonneg_left h hd.le
    _ = _ := by field_simp

/-- Boolean Rademacher signs, with true denoting the positive sign. -/
def sign (b : Bool) : ℝ := if b then 1 else -1

private theorem sign_sq (b : Bool) : sign b ^ 2 = 1 := by cases b <;> norm_num [sign]

private def signedSum (a : Fin d → ℝ) (σ : Fin d → Bool) : ℝ :=
  ∑ j, sign (σ j) * a j

private theorem split_sign_sum (a : Fin (d + 1) → ℝ) (f : ℝ → ℝ) :
    ∑ σ, f (signedSum a σ) =
      ∑ τ : Fin d → Bool, (f (signedSum (fun i => a i.succ) τ + a 0) +
        f (signedSum (fun i => a i.succ) τ - a 0)) := by
  rw [← (Fin.consEquiv (fun _ : Fin (d + 1) => Bool)).sum_comp (fun σ => f (signedSum a σ)),
    Fintype.sum_prod_type_right]
  apply sum_congr rfl
  intro τ _
  rw [Fintype.sum_bool]
  simp only [Fin.consEquiv_apply, signedSum, Fin.sum_univ_succ, Fin.cons_zero, Fin.cons_succ,
    sign, ite_true, Bool.false_eq_true, ite_false, neg_one_mul, one_mul]
  simp only [add_comm (a 0), sub_eq_add_neg, add_comm (-(a 0))]

private theorem joint_moments (n : ℕ) (a : Fin n → ℝ) :
    (∑ σ, signedSum a σ ^ 2) = (2 : ℝ) ^ n * ∑ j, a j ^ 2 ∧
    (∑ σ, signedSum a σ ^ 4) =
      (2 : ℝ) ^ n * (3 * (∑ j, a j ^ 2) ^ 2 - 2 * ∑ j, a j ^ 4) := by
  induction n with
  | zero => simp [signedSum]
  | succ n ih =>
    let t := fun j : Fin n => a j.succ
    obtain ⟨h₂, h₄⟩ := ih t
    have pair₂ (x y : ℝ) : (x+y)^2 + (x-y)^2 = 2*x^2 + 2*y^2 := by ring
    have pair₄ (x y : ℝ) : (x+y)^4 + (x-y)^4 = 2*x^4 + (12*y^2)*x^2 + 2*y^4 := by ring
    constructor
    · rw [split_sign_sum a (· ^ 2), Fin.sum_univ_succ]
      simp only [pair₂, sum_add_distrib, ← mul_sum, sum_const, card_univ, Fintype.card_fun,
        Fintype.card_bool, Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat]
      change 2 * (∑ σ, signedSum t σ ^ 2) + _ = _
      rw [h₂, pow_succ]
      dsimp [t]
      ring
    · rw [split_sign_sum a (· ^ 4), Fin.sum_univ_succ, Fin.sum_univ_succ (f := fun j => a j ^ 4)]
      simp only [pair₄, sum_add_distrib, ← mul_sum, sum_const, card_univ, Fintype.card_fun,
        Fintype.card_bool, Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat]
      change 2 * (∑ σ, signedSum t σ ^ 4) + (12 * a 0 ^ 2) * (∑ σ, signedSum t σ ^ 2) + _ = _
      rw [h₄, h₂, pow_succ]
      dsimp [t]
      ring

/-- Exact unnormalized fourth moment over the entire Boolean sign cube. -/
theorem rademacher_fourth_moment (a : Fin d → ℝ) :
    (∑ σ : Fin d → Bool, (∑ j, sign (σ j) * a j) ^ 4) =
      (2 : ℝ) ^ d * (3 * (∑ j, a j ^ 2) ^ 2 - 2 * ∑ j, a j ^ 4) :=
  (joint_moments d a).2

private theorem peak_at (hd : 0 < d) (x : Fin d → ℝ) : ∃ i, ‖x‖ = |x i| := by
  have hu : (univ : Finset (Fin d)).Nonempty := ⟨⟨0, hd⟩, mem_univ _⟩
  obtain ⟨i, _, hi⟩ := exists_max_image univ (fun j => |x j|) hu
  refine ⟨i, le_antisymm ((pi_norm_le_iff_of_nonneg (abs_nonneg _)).2 (fun j => ?_)) ?_⟩
  · simpa only [Real.norm_eq_abs] using hi j (mem_univ j)
  · simpa only [Real.norm_eq_abs] using norm_le_pi_norm x i

/-- Fourth power of the crest, using the actual infinity norm and Euclidean energy. -/
noncomputable def crestFourth (x : Fin d → ℝ) : ℝ :=
  (d : ℝ) ^ 2 * ‖x‖ ^ 4 / (∑ j, x j ^ 2) ^ 2

private theorem scaled_row_moment (W : Matrix (Fin d) (Fin d) ℝ) (hW : W.IsHadamard)
    (x : Fin d → ℝ) (i : Fin d) :
    (∑ σ : Fin d → Bool, (d : ℝ)^2 * (transform W (sign ∘ σ) x i)^4) =
      (2 : ℝ)^d * (3 * (∑ j, x j ^ 2)^2 - 2 * ∑ j, x j ^ 4) := by
  have hd : 0 < (d : ℝ) := by exact_mod_cast Nat.zero_lt_of_lt i.isLt
  have hroot : (√(d : ℝ))^4 = (d : ℝ)^2 := by
    rw [show (4 : ℕ) = 2 * 2 by decide, pow_mul, Real.sq_sqrt hd.le]
  have h₂ (j) : (W i j * x j)^2 = x j ^ 2 := by rw [mul_pow, entry_sq hW, one_mul]
  have h₄ (j) : (W i j * x j)^4 = x j ^ 4 := by
    rw [show (4 : ℕ) = 2 * 2 by decide, pow_mul, h₂, ← pow_mul]
  calc
    _ = ∑ σ : Fin d → Bool, (∑ j, sign (σ j) * (W i j * x j))^4 := by
      apply sum_congr rfl
      intro σ _
      rw [transform_apply, div_pow, hroot]
      simp only [Function.comp_apply, mul_left_comm (W i _)]
      field_simp
    _ = _ := by simpa only [h₂, h₄] using rademacher_fourth_moment (fun j => W i j * x j)

private theorem crest_sum_le (hd : 0 < d) (W : Matrix (Fin d) (Fin d) ℝ) (hW : W.IsHadamard)
    (x : Fin d → ℝ) (hx : 0 < ∑ j, x j ^ 2) :
    (∑ σ : Fin d → Bool, crestFourth (transform W (sign ∘ σ) x)) ≤
      (2 : ℝ)^d * (3 * d - 2) := by
  let E := ∑ j, x j ^ 2
  let Q := ∑ j, x j ^ 4
  let T := fun σ : Fin d → Bool => transform W (sign ∘ σ) x
  have hE (σ) : ∑ j, T σ j ^ 2 = E :=
    hadamard_norm_sq_eq W (by simpa using hW.conjTranspose_mul) _ (fun j => sign_sq (σ j)) x
  have epos : 0 < E^2 := sq_pos_of_pos hx
  have sumBound (σ) : crestFourth (T σ) ≤ (∑ i, (d : ℝ)^2 * (T σ i)^4) / E^2 := by
    obtain ⟨i, hi⟩ := peak_at hd (T σ)
    rw [crestFourth, hE, hi, pow_abs, abs_of_nonneg (by positivity : 0 ≤ T σ i ^ 4)]
    apply div_le_div_of_nonneg_right _ epos.le
    exact single_le_sum (f := fun i => (d : ℝ)^2 * (T σ i)^4) (fun _ _ => by positivity)
      (mem_univ i)
  have energy : E^2 ≤ (d : ℝ) * Q := by
    have h := sum_mul_sq_le_sq_mul_sq univ (fun _ : Fin d => (1 : ℝ)) (fun j => x j ^ 2)
    simpa [E, Q, ← pow_mul] using h
  change (∑ σ, crestFourth (T σ)) ≤ _
  calc
    _ ≤ ∑ σ, (∑ i, (d : ℝ)^2 * (T σ i)^4) / E^2 := sum_le_sum (fun σ _ => sumBound σ)
    _ = ((d : ℝ) * ((2 : ℝ)^d * (3 * E^2 - 2 * Q))) / E^2 := by
      rw [← sum_div, sum_comm]
      simp [T, scaled_row_moment W hW, E, Q]
    _ ≤ _ := by
      apply (div_le_iff₀ epos).2
      nlinarith [mul_le_mul_of_nonneg_left energy (by positivity : 0 ≤ (2 : ℝ)^d)]

/-- One sign pattern controls the bank mean of the actual fourth-power crests.
For orders at least four this same mean is strictly below the worst-case crest to the fourth. -/
theorem bank_fourth_moment_exists {ι : Type*} (K : Finset ι) (hK : K.Nonempty)
    (k : ι → Fin d → ℝ) (hk : ∀ b ∈ K, 0 < ∑ j, (k b j)^2)
    (W : Matrix (Fin d) (Fin d) ℝ) (hW : W.IsHadamard) :
    ∃ σ : Fin d → Bool,
      let avg := (∑ b ∈ K, crestFourth (transform W (sign ∘ σ) (k b))) / K.card
      avg ≤ 3 * d - 2 ∧ (4 ≤ d → avg < (d : ℝ)^2) := by
  have hd : 0 < d := by
    obtain ⟨b, hb⟩ := hK
    have h := hk b hb
    by_contra! hz
    obtain rfl : d = 0 := by omega
    simp at h
  let f := fun (σ : Fin d → Bool) b => crestFourth (transform W (sign ∘ σ) (k b))
  have hall : (∑ σ, ∑ b ∈ K, f σ b) ≤
      ∑ _σ : Fin d → Bool, (K.card : ℝ) * (3 * d - 2) := by
    rw [sum_comm]
    calc
      _ ≤ ∑ _b ∈ K, (2 : ℝ)^d * (3 * d - 2) :=
        sum_le_sum fun b hb => crest_sum_le hd W hW (k b) (hk b hb)
      _ = _ := by simp; ring
  obtain ⟨σ, _, hσ⟩ := exists_le_of_sum_le univ_nonempty hall
  have havg : (∑ b ∈ K, f σ b) / K.card ≤ 3 * d - 2 := by
    apply (div_le_iff₀ (by exact_mod_cast hK.card_pos : 0 < (K.card : ℝ))).2
    simpa only [mul_comm (K.card : ℝ)] using hσ
  refine ⟨σ, havg, fun h => havg.trans_lt ?_⟩
  have hd4 : (4 : ℝ) ≤ d := by exact_mod_cast h
  nlinarith [sq_nonneg ((d : ℝ) - 4)]

/-- For every shared signing, a sign-valued key aligns exactly with any prescribed row.
Its rotated peak is the square root of the order and its fourth-power crest is maximal. -/
theorem shared_sign_uniform_counterexample (W : Matrix (Fin d) (Fin d) ℝ) (hW : W.IsHadamard)
    (σ : Fin d → Bool) (i : Fin d) :
    ∃ k : Fin d → ℝ, (∀ j, k j = 1 ∨ k j = -1) ∧
      (∑ j, k j ^ 2) = (d : ℝ) ∧ transform W (sign ∘ σ) k i = √(d : ℝ) ∧
      ‖transform W (sign ∘ σ) k‖ = √(d : ℝ) ∧ crestFourth (transform W (sign ∘ σ) k) = (d : ℝ)^2 := by
  let k := fun j => W i j * sign (σ j)
  have hs (j) : (k j)^2 = 1 := by simp [k, mul_pow, entry_sq hW, sign_sq]
  have hd : 0 < (d : ℝ) := by exact_mod_cast Nat.zero_lt_of_lt i.isLt
  let x := transform W (sign ∘ σ) k
  have he : ∑ j, k j ^ 2 = (d : ℝ) := by simp [hs]
  have hx : ∑ j, x j ^ 2 = (d : ℝ) :=
    (hadamard_norm_sq_eq W (by simpa using hW.conjTranspose_mul) _ (fun j => sign_sq (σ j)) k).trans he
  have hcoord : transform W (sign ∘ σ) k i = √(d : ℝ) := by
    have hterm (j) : W i j * ((sign ∘ σ) j * k j) = 1 := by
      change W i j * (sign (σ j) * (W i j * sign (σ j))) = 1
      linear_combination (sign (σ j))^2 * entry_sq hW i j + sign_sq (σ j)
    rw [transform_apply]
    simp only [hterm, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    apply (div_eq_iff (Real.sqrt_ne_zero'.mpr hd)).2
    simpa only [← sq] using (Real.sq_sqrt hd.le).symm
  have hpeak : ‖x‖ = √(d : ℝ) := by
    apply le_antisymm
    · apply (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).2
      intro j
      rw [Real.norm_eq_abs]
      apply Real.abs_le_sqrt
      exact (single_le_sum (f := fun l => x l ^ 2) (fun l _ => sq_nonneg _) (mem_univ j)).trans_eq hx
    · calc
        _ = x i := hcoord.symm
        _ ≤ |x i| := le_abs_self _
        _ ≤ _ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm x i
  refine ⟨k, fun j => sq_eq_one_iff.mp (hs j), he, hcoord, hpeak, ?_⟩
  change (d : ℝ)^2 * ‖x‖^4 / (∑ j, x j ^ 2)^2 = _
  rw [hx, hpeak, show (4 : ℕ) = 2 * 2 by decide, pow_mul, Real.sq_sqrt hd.le]
  field_simp

private theorem exists_orientation (x : ℝ) : ∃ a : ℝ, a ^ 2 = 1 ∧ a * x = |x| := by
  rcases le_total 0 x with h | h
  · exact ⟨1, by norm_num, by simp [abs_of_nonneg h]⟩
  · exact ⟨-1, by norm_num, by simp [abs_of_nonpos h]⟩

private def basisSum (p : Fin d) (a b : ℝ) (row : Fin d → ℝ) (j : Fin d) : ℝ :=
  (if j = p then a else 0) + b * row j

private theorem basis_dot (p : Fin d) (a b : ℝ) (row k : Fin d → ℝ) :
    basisSum p a b row ⬝ᵥ k = a * k p + b * (row ⬝ᵥ k) := by
  simp [basisSum, dotProduct, add_mul, sum_add_distrib, ite_mul, mul_assoc, mul_sum]

private theorem basis_energy (p : Fin d) (a b : ℝ) (row : Fin d → ℝ) :
    (∑ j, basisSum p a b row j ^ 2) =
      a ^ 2 + 2 * a * b * row p + b ^ 2 * ∑ j, row j ^ 2 := by
  simp [basisSum, add_sq, ite_pow, mul_ite, ite_mul, mul_pow, sum_add_distrib, mul_sum,
    mul_assoc, add_assoc]

private theorem row_energy (row : Fin d → ℝ) (hd : 0 < d)
    (h : ∀ j, |row j| = 1 / √(d : ℝ)) : ∑ j, row j ^ 2 = 1 := by
  have hd' : 0 < (d : ℝ) := by exact_mod_cast hd
  have hsq (j) : row j ^ 2 = 1 / (d : ℝ) := by
    rw [← sq_abs, h, div_pow, one_pow, Real.sq_sqrt hd'.le]
  simp [hsq, hd'.ne']

/-- The better of the coordinate and normalized Hadamard bases obeys the sharp
two-basis peak bound. Only flatness of the rows is needed. -/
theorem two_basis_crest_bound (hd : 0 < d) (H : Matrix (Fin d) (Fin d) ℝ)
    (hH : ∀ i j, |H i j| = 1 / √(d : ℝ)) (k : Fin d → ℝ) :
    2 * min ‖k‖ ‖H *ᵥ k‖ ≤ √(∑ j, k j ^ 2) * √(2 + 2 / √(d : ℝ)) := by
  obtain ⟨p, hp⟩ := peak_at hd k
  obtain ⟨i, hi⟩ := peak_at hd (H *ᵥ k)
  obtain ⟨a, ha, hak⟩ := exists_orientation (k p)
  obtain ⟨b, hb, hbk⟩ := exists_orientation ((H *ᵥ k) i)
  let v := basisSum p a b (H i)
  have he : ∑ j, v j ^ 2 ≤ 2 + 2 / √(d : ℝ) := by
    have hab : a * b * H i p ≤ 1 / √(d : ℝ) := calc
      _ ≤ |a * b * H i p| := le_abs_self _
      _ = _ := by rw [abs_mul, abs_mul, abs_of_sq_one ha, abs_of_sq_one hb, hH]; ring
    rw [basis_energy, ha, hb, row_energy _ hd (hH i)]
    simp only [div_eq_mul_inv] at hab ⊢
    linarith only [hab]
  have hv : v ⬝ᵥ k = ‖k‖ + ‖H *ᵥ k‖ := by
    rw [basis_dot, hp, hi, hak]
    exact congrArg (|k p| + ·) hbk
  calc
    _ ≤ ‖k‖ + ‖H *ᵥ k‖ := by linarith [min_le_left ‖k‖ ‖H *ᵥ k‖, min_le_right ‖k‖ ‖H *ᵥ k‖]
    _ = v ⬝ᵥ k := hv.symm
    _ ≤ √(∑ j, v j ^ 2) * √(∑ j, k j ^ 2) := Real.sum_mul_le_sqrt_mul_sqrt univ v k
    _ ≤ _ := by
      rw [mul_comm]
      exact mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt he) (Real.sqrt_nonneg _)

/-- An oriented coordinate vector plus a flat row gives a nonzero equality witness
for every positive order and every normalized Hadamard matrix. -/
theorem two_basis_crest_attained (hd : 0 < d) (H : Matrix (Fin d) (Fin d) ℝ)
    (hH : ∀ i j, |H i j| = 1 / √(d : ℝ)) :
    ∃ k : Fin d → ℝ, 0 < ∑ j, k j ^ 2 ∧
      2 * min ‖k‖ ‖H *ᵥ k‖ = √(∑ j, k j ^ 2) * √(2 + 2 / √(d : ℝ)) := by
  let p : Fin d := ⟨0, hd⟩
  let μ := 1 / √(d : ℝ)
  obtain ⟨a, ha, halign⟩ := exists_orientation (H p p)
  have hal : a * H p p = μ := halign.trans (hH p p)
  let k := basisSum p a 1 (H p)
  have he : ∑ j, k j ^ 2 = 2 + 2 / √(d : ℝ) := by
    rw [basis_energy, ha, row_energy _ hd (hH p)]
    dsimp [μ] at hal
    simp only [div_eq_mul_inv] at hal ⊢
    linarith only [hal]
  have hkp : a * k p = 1 + μ := by
    simp [k, basisSum, mul_add, ← sq, ha, hal]
  have hp : 1 + μ ≤ ‖k‖ := calc
    _ ≤ |a * k p| := hkp ▸ le_abs_self _
    _ = |k p| := by rw [abs_mul, abs_of_sq_one ha, one_mul]
    _ ≤ _ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm k p
  have hr : (H *ᵥ k) p = 1 + μ := by
    change H p ⬝ᵥ k = _
    rw [dotProduct_comm, basis_dot, hal]
    have hself : H p ⬝ᵥ H p = 1 := by simpa only [dotProduct, ← sq] using row_energy _ hd (hH p)
    rw [hself]
    ring
  have hp' : 1 + μ ≤ ‖H *ᵥ k‖ := calc
    _ = (H *ᵥ k) p := hr.symm
    _ ≤ |(H *ᵥ k) p| := le_abs_self _
    _ ≤ _ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm (H *ᵥ k) p
  refine ⟨k, by rw [he]; positivity, le_antisymm (two_basis_crest_bound hd H hH k) ?_⟩
  rw [he, ← sq, Real.sq_sqrt (by positivity)]
  have hmin := le_min hp hp'
  dsimp [μ] at hmin
  simp only [div_eq_mul_inv] at hmin ⊢
  linarith only [hmin]

private theorem signed_product (s u y : ℝ) (hs : s ^ 2 = 1) :
    (s * u) * (s * y) = u * y := by linear_combination u * y * hs

/-- Exact support upper bound for a known sign orthant intersected with a closed Euclidean ball. -/
theorem orthant_sphere_upper (s u y : Fin d → ℝ) (hs : ∀ j, s j ^ 2 = 1)
    (R : ℝ) (hR : 0 ≤ R) (hy : ∀ j, 0 ≤ s j * y j) (he : ∑ j, y j ^ 2 ≤ R ^ 2) :
    (∑ j, u j * y j) ≤ R * √(∑ j, (max 0 (s j * u j)) ^ 2) := by
  let p := fun j => max 0 (s j * u j)
  have hnorm : √(∑ j, (s j * y j)^2) ≤ R := by
    apply (Real.sqrt_le_iff).2
    simpa only [mul_pow, hs, one_mul] using And.intro hR he
  calc
    _ ≤ ∑ j, p j * (s j * y j) := by
      apply sum_le_sum
      intro j _
      rw [← signed_product _ _ _ (hs j)]
      exact mul_le_mul_of_nonneg_right (le_max_right _ _) (hy j)
    _ ≤ √(∑ j, p j ^ 2) * √(∑ j, (s j * y j)^2) :=
      Real.sum_mul_le_sqrt_mul_sqrt univ p _
    _ ≤ _ := by simpa only [mul_comm R] using
                  mul_le_mul_of_nonneg_left hnorm (Real.sqrt_nonneg (∑ j, p j ^ 2))

/-- The orthant support is attained by the signed positive part of the query,
scaled to the radius. The zero vector attains the zero-support case. -/
theorem orthant_sphere_attained (s u : Fin d → ℝ) (hs : ∀ j, s j ^ 2 = 1)
    (R : ℝ) (hR : 0 ≤ R) :
    ∃ y : Fin d → ℝ, (∀ j, 0 ≤ s j * y j) ∧ (∑ j, y j ^ 2) ≤ R ^ 2 ∧
      (∑ j, u j * y j) = R * √(∑ j, (max 0 (s j * u j)) ^ 2) := by
  let p := fun j => max 0 (s j * u j)
  let n := √(∑ j, p j ^ 2)
  have hn : n ^ 2 = ∑ j, p j ^ 2 := Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)
  by_cases hz : n = 0
  · refine ⟨0, by simp, by simpa using sq_nonneg R, ?_⟩
    change (∑ j, u j * 0) = R * n
    simp [hz]
  let t := R / n
  have ht : 0 ≤ t := div_nonneg hR (Real.sqrt_nonneg _)
  have hprod (j) : (s j * u j) * p j = p j ^ 2 := by
    rcases le_total 0 (s j * u j) with h | h
    · simp [p, max_eq_right h, sq]
    · simp [p, max_eq_left h]
  refine ⟨fun j => s j * (t * p j), ?_, ?_, ?_⟩
  · intro j
    rw [← mul_assoc, ← sq, hs, one_mul]
    exact mul_nonneg ht (le_max_left _ _)
  · simp only [mul_pow, hs, one_mul, ← mul_sum, ← hn]
    exact le_of_eq (by dsimp [t]; field_simp)
  · change (∑ j, u j * (s j * (t * p j))) = R * n
    calc
      _ = t * ∑ j, p j ^ 2 := by
        rw [mul_sum]
        apply sum_congr rfl
        intro j _
        rw [← hprod]
        ring
      _ = _ := by rw [← hn]; dsimp [t]; field_simp

/-- The two opposite orthant supports split the query energy exactly. -/
theorem orthant_pythagoras (s u : Fin d → ℝ) (hs : ∀ j, s j ^ 2 = 1) :
    (∑ j, (max 0 (s j * u j)) ^ 2) + (∑ j, (max 0 (-(s j * u j))) ^ 2) =
      ∑ j, u j ^ 2 := by
  rw [← sum_add_distrib]
  apply sum_congr rfl
  intro j _
  rcases le_total 0 (s j * u j) with h | h
  · simp [max_eq_right h, max_eq_left (neg_nonpos.mpr h), mul_pow, hs]
  · simp [max_eq_left h, max_eq_right (neg_nonneg.mpr h), mul_pow, hs]

/-- Subtracting a nonnegative coordinatewise floor releases at least the floor's energy. -/
theorem floor_residual_energy (a x : Fin d → ℝ) (ha : ∀ j, 0 ≤ a j) (hx : ∀ j, a j ≤ x j) :
    (∑ j, (x j - a j)^2) ≤ (∑ j, x j ^ 2) - ∑ j, a j ^ 2 := by
  rw [le_sub_iff_add_le, ← sum_add_distrib]
  exact sum_le_sum fun j _ => by nlinarith [mul_nonneg (ha j) (sub_nonneg.mpr (hx j))]

/-- A clipped positive multiplier that exhausts the radius gives a feasible optimizer
of the linear objective over the box intersected with the Euclidean ball. -/
theorem waterfill_box_ball_optimal (c w : Fin d → ℝ) (hc : ∀ j, 0 ≤ c j)
    (hw : ∀ j, 0 ≤ w j) (r scale : ℝ) (_hr : 0 ≤ r) (hscale : 0 < scale) :
    let best := fun j => min (w j) (scale * c j)
    (∑ j, best j ^ 2) = r ^ 2 →
      (∀ j, 0 ≤ best j ∧ best j ≤ w j) ∧
      ∀ z : Fin d → ℝ, (∀ j, 0 ≤ z j ∧ z j ≤ w j) → (∑ j, z j ^ 2) ≤ r ^ 2 →
        (∑ j, c j * z j) ≤ ∑ j, c j * best j := by
  intro best he
  refine ⟨fun j => ⟨le_min (hw j) (mul_nonneg hscale.le (hc j)), min_le_left _ _⟩, ?_⟩
  intro z hz hball
  have hcoord (j) : (2 * scale) * (c j * z j - c j * best j) ≤ z j ^ 2 - best j ^ 2 := by
    have hclip : (scale * c j - best j) * (z j - best j) ≤ 0 := by
      rcases le_total (w j) (scale * c j) with h | h
      · simpa only [best, min_eq_left h] using
          mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr h) (sub_nonpos.mpr (hz j).2)
      · simp [best, min_eq_right h]
    nlinarith [sq_nonneg (z j - best j)]
  have h := sum_le_sum (s := univ) (fun j _ => hcoord j)
  rw [← mul_sum, sum_sub_distrib, sum_sub_distrib, he] at h
  exact sub_nonpos.mp (nonpos_of_mul_nonpos_right (h.trans (sub_nonpos.mpr hball))
    (by positivity : 0 < 2 * scale))

/-- In dimension two the feasible point (1, 3/4) attains 15/4 for weights (3, 1),
strictly improving both the box support 4 and the ball support 5√10/4. -/
theorem waterfill_strictly_beats_min_box_ball :
    let c : Fin 2 → ℝ := ![3, 1]
    let w : Fin 2 → ℝ := ![1, 1]
    let best : Fin 2 → ℝ := ![1, 3/4]
    (∀ j, 0 ≤ best j ∧ best j ≤ w j) ∧ (∑ j, best j ^ 2) = (5/4 : ℝ)^2 ∧
      (∑ j, c j * best j) = 15/4 ∧
      (∀ z : Fin 2 → ℝ, (∀ j, 0 ≤ z j ∧ z j ≤ w j) → (∑ j, z j ^ 2) ≤ (5/4 : ℝ)^2 →
        (∑ j, c j * z j) ≤ 15/4) ∧
      (∑ j, c j * w j) = 4 ∧ (∑ j, c j ^ 2) = 10 ∧
      (15/4 : ℝ) < 4 ∧ (15/4 : ℝ) < (5/4) * √10 := by
  intro c w best
  have hbest (j) : min (w j) ((3/4 : ℝ) * c j) = best j := by
    fin_cases j <;> norm_num [c, w, best]
  have he : (∑ j, best j ^ 2) = (5/4 : ℝ)^2 := by norm_num [Fin.sum_univ_two, best]
  have hval : (∑ j, c j * best j) = 15/4 := by norm_num [Fin.sum_univ_two, c, best]
  have hop := waterfill_box_ball_optimal c w (by intro j; fin_cases j <;> norm_num [c])
    (by intro j; fin_cases j <;> norm_num [w]) (5/4) (3/4) (by norm_num) (by norm_num)
  simp only [hbest, he, hval, true_implies] at hop
  refine ⟨hop.1, he, hval, hop.2, by norm_num [Fin.sum_univ_two, c, w],
    by norm_num [Fin.sum_univ_two, c], by norm_num, ?_⟩
  nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 10), Real.sqrt_nonneg 10]

/-- Worst-case relative INT4 radius obtained by summing the squared half-step bound
for a symmetric per-key scale with seven positive levels. -/
noncomputable def int4RelativeRadius (x : Fin d → ℝ) : ℝ :=
  √(d : ℝ) * ‖x‖ / (14 * √(∑ j, x j ^ 2))

/-- The unrotated one-sparse unit outlier in dimension 128 has a half-step certificate
larger than 0.80, and hence larger than the 0.68 page benchmark. -/
theorem unrotated_outlier_int4 :
    let x := fun j : Fin 128 => if j = 0 then (1 : ℝ) else 0
    (∑ j, x j ^ 2) = 1 ∧ ‖x‖ = 1 ∧ int4RelativeRadius x = √128 / 14 ∧
      (0.68 : ℝ) < 0.80 ∧ (0.80 : ℝ) < int4RelativeRadius x := by
  intro x
  have he : ∑ j, x j ^ 2 = 1 := by simp [x, ite_pow]
  have hp : ‖x‖ = 1 := by
    apply le_antisymm
    · apply (pi_norm_le_iff_of_nonneg zero_le_one).2
      intro j
      by_cases h : j = 0 <;> simp [x, h]
    · simpa [x] using norm_le_pi_norm x (0 : Fin 128)
  have hr : int4RelativeRadius x = √128 / 14 := by simp [int4RelativeRadius, hp, he]
  refine ⟨he, hp, hr, by norm_num, ?_⟩
  rw [hr]
  nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 128), Real.sqrt_nonneg 128]

/-- For a key supported on at most four coordinates, the rotated INT4 half-step
model bounds the actual residual norm by one seventh of the original norm.
The relative bound is below 0.15 and beats the 0.68 page radius by more than 4.5 times. -/
theorem hadamard_sparse_quant_beats_page_ball (hd : 0 < d)
    (W : Matrix (Fin d) (Fin d) ℝ) (hW : W.IsHadamard) (σ k : Fin d → ℝ)
    (hσ : ∀ j, σ j ^ 2 = 1) (S : Finset (Fin d)) (hs : S.card ≤ 4)
    (hk : ∀ j ∉ S, k j = 0) (e : Fin d → ℝ)
    (herr : ∀ j, |e j| ≤ ‖transform W σ k‖ / 14) :
    √(∑ j, e j ^ 2) ≤ (1/7 : ℝ) * √(∑ j, k j ^ 2) ∧
      (1/7 : ℝ) < 0.15 ∧ (4.5 : ℝ) * (1/7) < 0.68 := by
  let x := transform W σ k
  obtain ⟨i, hi⟩ := peak_at hd x
  have energy := hadamard_norm_sq_eq W (by simpa using hW.conjTranspose_mul) σ hσ k
  have hcrest : (d : ℝ) * ‖x‖ ^ 2 ≤ (2 : ℝ)^2 * ∑ j, x j ^ 2 := by
    rw [hi, sq_abs]
    change (d : ℝ) * (transform W σ k i)^2 ≤ (2 : ℝ)^2 * ∑ j, (transform W σ k j)^2
    rw [energy]
    apply (sparse_crest_collapse (normalized W) i (normalized_flat W hW i) σ k hσ S hk).trans
    exact mul_le_mul_of_nonneg_right (by norm_num; exact_mod_cast hs)
      (sum_nonneg fun _ _ => sq_nonneg _)
  have h := QSACertifiedQuantizedIndex.quant_residual_l2_bound hd x e 2 ‖x‖ 7
    (by norm_num) (norm_nonneg _) (by norm_num)
    (fun j => by simpa only [Real.norm_eq_abs] using norm_le_pi_norm x j)
    hcrest (by norm_num [x]; exact herr)
  change (∑ j, e j ^ 2) ≤ (2 / (2 * 7 : ℝ))^2 * ∑ j, (transform W σ k j)^2 at h
  rw [energy] at h
  have hsqrt := Real.sqrt_le_sqrt h
  rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (by norm_num)] at hsqrt
  exact ⟨by norm_num at hsqrt ⊢; exact hsqrt, by norm_num, by norm_num⟩

end MLResearch.QSAMoonshotHadamardQuant
