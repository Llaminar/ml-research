/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.LinearAlgebra.Vandermonde

/-!
# Orthogonal vectors, sparse mass capture, and causal attention on affine lattices

The OV reduction uses the database, sentinel, and all visible query tokens in each softmax.
The purity estimates apply to any selection rule. For affine-lattice keys the causal sums
are prefix polynomials, with one shared polynomial per cross-half multipoint evaluation.
The work recurrence counts those evaluations in units of the assumed field-operation cost.
-/

namespace MLResearch.GQANearLinearBarriersAndLattice

open Finset

section OrthogonalVectors

variable {n d : ℕ}

/-- Number of coordinates at which both Boolean vectors are true. -/
def boolDot (a b : Fin d → Bool) : ℕ :=
  (univ.filter (fun m => a m && b m)).card

/-- Total unnormalized weight of the database tokens in one query row. -/
noncomputable def dbMass (L : ℝ) (a : Fin d → Bool) (B : Fin n → Fin d → Bool) : ℝ :=
  ∑ j, Real.exp (-(L * (boolDot a (B j) : ℝ)))

/-- Full causal softmax with database values one and sentinel and query values zero. -/
noncomputable def ovCausalOutput (L : ℝ) (a : Fin d → Bool) (B : Fin n → Fin d → Bool)
    (m : ℕ) : ℝ :=
  dbMass L a B / (dbMass L a B + 1 + (m : ℝ) * Real.exp (-L))

/-- The OV query in d + 1 real coordinates, with one extra constant feature. -/
def ovQuery (a : Fin d → Bool) : Option (Fin d) → ℝ
  | none => 1
  | some t => if a t then 1 else 0

/-- Keys for the visible stream. A database key uses only the Boolean features, the sentinel
is zero, and each visible query token uses only the extra coordinate. -/
noncomputable def ovKey {m : ℕ} (L : ℝ) (B : Fin n → Fin d → Bool) :
    Fin n ⊕ Option (Fin m) → Option (Fin d) → ℝ
  | .inl j, some t => if B j t then -L else 0
  | .inr (some _), none => -L
  | _, _ => 0

/-- Database tokens have value one and all remaining visible tokens have value zero. -/
def ovValue {n m : ℕ} : Fin n ⊕ Option (Fin m) → ℝ
  | .inl _ => 1
  | .inr _ => 0

/-- The Boolean overlap logit is the ordinary real dot product of the query and database key. -/
theorem causal_ov_database_logit {m : ℕ} (L : ℝ) (a : Fin d → Bool)
    (B : Fin n → Fin d → Bool) (j : Fin n) :
    ∑ s, ovQuery a s * ovKey (m := m) L B (.inl j) s = -(L * (boolDot a (B j) : ℝ)) := by
  rw [Fintype.sum_option]
  simp only [ovQuery, ovKey, mul_zero, zero_add]
  calc
    _ = ∑ t : Fin d, -L * (if a t && B j t then (1 : ℝ) else 0) := by
      apply sum_congr rfl
      intro t _
      cases a t <;> cases B j t <;> simp
    _ = _ := by rw [← mul_sum, sum_boole, neg_mul]; rfl

/-- The explicit row formula equals dense dot-product softmax over the whole causal prefix. -/
theorem causal_ov_dense_softmax (L : ℝ) (a : Fin d → Bool) (B : Fin n → Fin d → Bool) (m : ℕ) :
    let w := fun j : Fin n ⊕ Option (Fin m) => Real.exp (∑ s, ovQuery a s * ovKey L B j s)
    (∑ j, w j * ovValue j) / (∑ j, w j) = ovCausalOutput L a B m := by
  intro w
  have hdb (j : Fin n) : w (.inl j) = Real.exp (-(L * (boolDot a (B j) : ℝ))) :=
    congrArg Real.exp (causal_ov_database_logit L a B j)
  have hs : w (.inr none) = 1 := by simp [w, ovKey, ovQuery]
  have hq (j : Fin m) : w (.inr (some j)) = Real.exp (-L) := by
    simp [w, Fintype.sum_option, ovKey, ovQuery]
  simp only [Fintype.sum_sum_type, Fintype.sum_option, hdb, hs, hq,
    ovValue, mul_one, mul_zero, sum_const_zero, add_zero, sum_const,
    card_univ, Fintype.card_fin, nsmul_eq_mul, ovCausalOutput, dbMass, add_assoc]

/-- A logarithmic logit scale suffices for the exponential weight bound. -/
theorem causal_ov_log_scale {L : ℝ} (hn : 1 ≤ n) (hL : Real.log (8 * (n : ℝ)) ≤ L) :
    Real.exp (-L) ≤ 1 / (8 * (n : ℝ)) := by
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hpos : 0 < 8 * (n : ℝ) := by linarith
  rw [Real.exp_neg, ← one_div]
  exact one_div_le_one_div_of_le hpos ((Real.log_le_iff_le_exp hpos).mp hL)

variable {L : ℝ} {a : Fin d → Bool} {B : Fin n → Fin d → Bool} {m : ℕ}

private theorem dbMass_nonneg : 0 ≤ dbMass L a B :=
  sum_nonneg fun _ _ => (Real.exp_pos _).le

private theorem ov_den_pos : 0 < dbMass L a B + 1 + (m : ℝ) * Real.exp (-L) := by
  have := dbMass_nonneg (L := L) (a := a) (B := B)
  positivity

/-- The visible query tokens have total unnormalized weight at most one eighth. -/
theorem causal_ov_query_mass_le (hn : 1 ≤ n) (hm : m ≤ n)
    (hL : Real.exp (-L) ≤ 1 / (8 * (n : ℝ))) : (m : ℝ) * Real.exp (-L) ≤ 1 / 8 := by
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hpos : 0 < 8 * (n : ℝ) := by linarith
  calc
    (m : ℝ) * Real.exp (-L) ≤ (n : ℝ) * Real.exp (-L) :=
      mul_le_mul_of_nonneg_right (by exact_mod_cast hm) (Real.exp_pos _).le
    _ ≤ 1 / 8 := by linarith [(le_div_iff₀ hpos).mp hL]

/-- Without an orthogonal vector every database weight is at most the query-token weight. -/
theorem causal_ov_no_witness_mass_le (hn : 1 ≤ n)
    (hL : Real.exp (-L) ≤ 1 / (8 * (n : ℝ))) (hno : ∀ j, 1 ≤ boolDot a (B j)) :
    dbMass L a B ≤ 1 / 8 := by
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hpos : 0 < 8 * (n : ℝ) := by linarith
  have hsmall : Real.exp (-L) ≤ 1 :=
    hL.trans ((div_le_iff₀ hpos).mpr (by linarith))
  have hL0 : 0 ≤ L := by linarith [Real.exp_le_one_iff.mp hsmall]
  calc
    dbMass L a B ≤ ∑ _j : Fin n, Real.exp (-L) := by
      apply sum_le_sum
      intro j _
      have hj : (1 : ℝ) ≤ boolDot a (B j) := by exact_mod_cast hno j
      exact Real.exp_le_exp.mpr (by nlinarith [mul_le_mul_of_nonneg_left hj hL0])
    _ = (n : ℝ) * Real.exp (-L) := by simp
    _ ≤ 1 / 8 := causal_ov_query_mass_le hn le_rfl hL

/-- The sentinel sharpens the no-witness softmax upper bound to one ninth. -/
theorem causal_ov_no_witness_le_ninth (hn : 1 ≤ n)
    (hL : Real.exp (-L) ≤ 1 / (8 * (n : ℝ))) (hno : ∀ j, 1 ≤ boolDot a (B j)) :
    ovCausalOutput L a B m ≤ 1 / 9 := by
  apply (div_le_iff₀ ov_den_pos).mpr
  have hq : 0 ≤ (m : ℝ) * Real.exp (-L) := by positivity
  linarith [causal_ov_no_witness_mass_le hn hL hno]

/-- With no orthogonal database vector the full causal output is at most one eighth. -/
theorem causal_ov_no_witness_le (hn : 1 ≤ n)
    (hL : Real.exp (-L) ≤ 1 / (8 * (n : ℝ))) (hno : ∀ j, 1 ≤ boolDot a (B j)) :
    ovCausalOutput L a B m ≤ 1 / 8 :=
  (causal_ov_no_witness_le_ninth hn hL hno).trans (by norm_num)

/-- An orthogonal database token contributes a full unit of weight by itself. -/
theorem causal_ov_witness_mass_ge (hw : ∃ j, boolDot a (B j) = 0) : 1 ≤ dbMass L a B := by
  obtain ⟨j, hj⟩ := hw
  have h := single_le_sum (f := fun t => Real.exp (-(L * (boolDot a (B t) : ℝ))))
    (fun _ _ => (Real.exp_pos _).le) (mem_univ j)
  simpa only [hj, Nat.cast_zero, mul_zero, neg_zero, Real.exp_zero, dbMass] using h

/-- With an orthogonal witness the full causal output is at least eight seventeenths. -/
theorem causal_ov_witness_ge (hn : 1 ≤ n) (hm : m ≤ n)
    (hL : Real.exp (-L) ≤ 1 / (8 * (n : ℝ))) (hw : ∃ j, boolDot a (B j) = 0) :
    8 / 17 ≤ ovCausalOutput L a B m := by
  apply (le_div_iff₀ ov_den_pos).mpr
  linarith [causal_ov_witness_mass_ge (L := L) hw, causal_ov_query_mass_le hn hm hL]

/-- Exact separation margins before and after allowing one tenth of error on each side. -/
theorem causal_ov_gap_constants :
    (8 / 17 - 1 / 8 : ℝ) = 47 / 136 ∧
    (47 / 136 - 2 / 10 : ℝ) = 99 / 680 ∧ (0 : ℝ) < 99 / 680 := by
  norm_num

/-- Thresholding any tenth-accurate answer strictly decides both OV alternatives. -/
theorem causal_ov_gap_decides (hn : 1 ≤ n) (hm : m ≤ n)
    (hL : Real.exp (-L) ≤ 1 / (8 * (n : ℝ))) {yHat : ℝ}
    (herr : |yHat - ovCausalOutput L a B m| ≤ 1 / 10) :
    (yHat < 3 / 10 ↔ ¬ ∃ j, boolDot a (B j) = 0) ∧
    (3 / 10 < yHat ↔ ∃ j, boolDot a (B j) = 0) := by
  obtain ⟨hlo, hhi⟩ := abs_le.mp herr
  by_cases hw : ∃ j, boolDot a (B j) = 0
  · have hy : 3 / 10 < yHat := by linarith [causal_ov_witness_ge hn hm hL hw]
    simp [hw, hy, hy.not_gt]
  · have hno (j) : 1 ≤ boolDot a (B j) := Nat.one_le_iff_ne_zero.mpr (fun h => hw ⟨j, h⟩)
    have hy : yHat < 3 / 10 := by linarith [causal_ov_no_witness_le (m := m) hn hL hno]
    simp [hw, hy, hy.not_gt]

/-- One dense causal pass over all query vectors decides the two-set OV instance. -/
theorem causal_ov_batch_decides (hn : 1 ≤ n) (hL : Real.exp (-L) ≤ 1 / (8 * (n : ℝ)))
    (A : Fin n → Fin d → Bool) (yHat : Fin n → ℝ)
    (herr : ∀ i, |yHat i - ovCausalOutput L (A i) B (i.val + 1)| ≤ 1 / 10) :
    (∃ i, 3 / 10 < yHat i) ↔ ∃ i j, boolDot (A i) (B j) = 0 :=
  exists_congr fun i => (causal_ov_gap_decides hn i.isLt hL (herr i)).2

/-- Query heads in one GQA group all read the same database, sentinel, and query tokens. -/
noncomputable def gqaCausalOutput {g : ℕ} (L : ℝ) (q : Fin g → Fin d → Bool)
    (B : Fin n → Fin d → Bool) (m : ℕ) (h : Fin g) : ℝ :=
  ovCausalOutput L (q h) B m

/-- Replicating the OV query on any number of heads, including twelve, preserves both decisions. -/
theorem causal_ov_gqa_replication {g : ℕ} (hn : 1 ≤ n) (hm : m ≤ n)
    (hL : Real.exp (-L) ≤ 1 / (8 * (n : ℝ))) (yHat : Fin g → ℝ)
    (herr : ∀ h, |yHat h - gqaCausalOutput L (fun _ => a) B m h| ≤ 1 / 10) (h : Fin g) :
    gqaCausalOutput L (fun _ : Fin g => a) B m h = ovCausalOutput L a B m ∧
    (yHat h < 3 / 10 ↔ ¬ ∃ j, boolDot a (B j) = 0) ∧
    (3 / 10 < yHat h ↔ ∃ j, boolDot a (B j) = 0) :=
  ⟨rfl, causal_ov_gap_decides hn hm hL (herr h)⟩

end OrthogonalVectors

section Purity

variable {ι : Type*}

/-- Sum of squared weights over a finite support. -/
noncomputable def purity (s : Finset ι) (p : ι → ℝ) : ℝ := ∑ i ∈ s, (p i) ^ 2

/-- Cauchy–Schwarz bounds the squared mass of a subset by its size times ambient purity. -/
theorem purity_captured_mass_le {S U : Finset ι} (hSU : S ⊆ U) (p : ι → ℝ) :
    (∑ i ∈ S, p i) ^ 2 ≤ (S.card : ℝ) * purity U p := by
  calc
    (∑ i ∈ S, p i) ^ 2 ≤ (S.card : ℝ) * purity S p := by
      simpa [purity] using sum_mul_sq_le_sq_mul_sq S (fun _ => (1 : ℝ)) p
    _ ≤ (S.card : ℝ) * purity U p := by
      exact mul_le_mul_of_nonneg_left
        (sum_le_sum_of_subset_of_nonneg hSU fun i _ _ => sq_nonneg (p i)) (Nat.cast_nonneg _)

/-- Square-root form of the captured-mass bound, in particular for probability weights. -/
theorem purity_captured_mass_le_sqrt {S U : Finset ι} (hSU : S ⊆ U) (p : ι → ℝ) :
    ∑ i ∈ S, p i ≤ Real.sqrt ((S.card : ℝ) * purity U p) :=
  Real.le_sqrt_of_sq_le (purity_captured_mass_le hSU p)

/-- Capturing at least a prescribed nonnegative mass requires this many tokens. -/
theorem sparse_capture_card_lower {S U : Finset ι} (hSU : S ⊆ U) {p : ι → ℝ} {α : ℝ}
    (hp : 0 < purity U p) (hα : α ≤ 1) (hc : 1 - α ≤ ∑ i ∈ S, p i) :
    (1 - α) ^ 2 / purity U p ≤ (S.card : ℝ) :=
  (div_le_iff₀ hp).mpr ((pow_le_pow_left₀ (sub_nonneg.mpr hα) hc 2).trans
    (purity_captured_mass_le hSU p))

/-- For uniform attention any selected 64 tokens can have value one and all others minus one.
The renormalized sparse output then incurs an absolute error of exactly 1.96875. -/
theorem diffuse_top64_failure (S : Finset (Fin 4096)) (hS : S.card = 64) :
    let p := fun _ : Fin 4096 => (1 / 4096 : ℝ)
    let v := fun i => if i ∈ S then (1 : ℝ) else -1
    let dense := ∑ i, p i * v i
    let sparse := (∑ i ∈ S, p i * v i) / ∑ i ∈ S, p i
    purity univ p = 1 / 4096 ∧ (∑ i ∈ S, p i) = 1 / 64 ∧
      dense = -31 / 32 ∧ sparse = 1 ∧ |sparse - dense| = 63 / 32 ∧ (63 / 32 : ℝ) = 1.96875 ∧
      (∑ i, p i) = 1 ∧ (∀ i, 0 ≤ p i) ∧ (∀ i, |v i| = 1) := by
  dsimp only
  let v (i : Fin 4096) : ℝ := if i ∈ S then 1 else -1
  have hin : ∑ i ∈ S, (1 / 4096 : ℝ) * v i = 64 / 4096 := by
    calc
      _ = ∑ _i ∈ S, (1 / 4096 : ℝ) := sum_congr rfl fun i hi => by simp [v, hi]
      _ = _ := by rw [sum_const, hS, nsmul_eq_mul]; norm_num
  have hout : ∑ i ∈ Sᶜ, (1 / 4096 : ℝ) * v i = -(4032 / 4096) := by
    calc
      _ = ∑ _i ∈ Sᶜ, -(1 / 4096 : ℝ) :=
        sum_congr rfl fun i hi => by simp [v, mem_compl.mp hi]
      _ = _ := by rw [sum_const, card_compl, Fintype.card_fin, hS, nsmul_eq_mul]; norm_num
  have hdense : ∑ i, (1 / 4096 : ℝ) * v i = -31 / 32 := by
    rw [← S.sum_add_sum_compl, hin, hout]
    norm_num
  have hmass : ∑ _i ∈ S, (1 / 4096 : ℝ) = 1 / 64 := by
    rw [sum_const, hS, nsmul_eq_mul]
    norm_num
  have hsparse : (∑ i ∈ S, (1 / 4096 : ℝ) * v i) / (∑ _i ∈ S, (1 / 4096 : ℝ)) = 1 := by
    rw [hin, hmass]
    norm_num
  refine ⟨?_, hmass, hdense, hsparse, ?_, by norm_num, ?_, fun _ => by norm_num, ?_⟩
  · rw [purity, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    norm_num
  · change |(∑ i ∈ S, (1 / 4096 : ℝ) * v i) / _ - ∑ i, (1 / 4096 : ℝ) * v i| = _
    rw [hsparse, hdense]
    norm_num
  · rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    norm_num
  · intro i
    split <;> norm_num

end Purity

section AffineLattice

variable {d : ℕ}

/-- Real dot product over the feature coordinates. -/
noncomputable def dot (u b : Fin d → ℝ) : ℝ := ∑ m, u m * b m

/-- Evaluate a contiguous coefficient block using powers relative to its left endpoint. -/
noncomputable def blockPoly (v : ℕ → ℝ) (ℓ len : ℕ) (X : ℝ) : ℝ :=
  ∑ t ∈ range len, v (ℓ + t) * X ^ t

/-- Dense causal numerator on the affine lattice of keys with shift μ and step b. -/
noncomputable def affineNum (u μ b : Fin d → ℝ) (v : ℕ → ℝ) (i : ℕ) : ℝ :=
  ∑ j ∈ range (i + 1), Real.exp (dot u (fun m => μ m + (j : ℝ) * b m)) * v j

/-- Dense causal partition function on the same affine lattice. -/
noncomputable def affineDen (u μ b : Fin d → ℝ) (i : ℕ) : ℝ :=
  ∑ j ∈ range (i + 1), Real.exp (dot u (fun m => μ m + (j : ℝ) * b m))

/-- Every affine-lattice weight factors into a positive shift and a geometric power. -/
theorem affine_exp_factor (u μ b : Fin d → ℝ) (j : ℕ) :
    Real.exp (dot u (fun m => μ m + (j : ℝ) * b m)) =
      Real.exp (dot u μ) * (Real.exp (dot u b)) ^ j := by
  rw [← Real.exp_nat_mul, ← Real.exp_add]
  apply congrArg Real.exp
  simp only [dot, mul_add, sum_add_distrib, mul_sum]
  exact congrArg₂ (· + ·) rfl (sum_congr rfl fun _ _ => by ring)

/-- Each causal row includes a positive diagonal weight, so normalization is well-defined. -/
theorem affine_den_pos (u μ b : Fin d → ℝ) (i : ℕ) : 0 < affineDen u μ b i :=
  sum_pos (fun _ _ => Real.exp_pos _) ⟨i, self_mem_range_succ i⟩

/-- Normalizing cancels the common shift and leaves a quotient of prefix polynomials. -/
theorem affine_shift_cancels (u μ b : Fin d → ℝ) (v : ℕ → ℝ) (i : ℕ) :
    affineNum u μ b v i / affineDen u μ b i =
      blockPoly v 0 (i + 1) (Real.exp (dot u b)) /
      blockPoly (fun _ => 1) 0 (i + 1) (Real.exp (dot u b)) := by
  have hnum : affineNum u μ b v i =
      Real.exp (dot u μ) * blockPoly v 0 (i + 1) (Real.exp (dot u b)) := by
    simp only [affineNum, affine_exp_factor, blockPoly, Nat.zero_add, mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  have hden : affineDen u μ b i =
      Real.exp (dot u μ) * blockPoly (fun _ => 1) 0 (i + 1) (Real.exp (dot u b)) := by
    simp only [affineDen, affine_exp_factor, blockPoly, one_mul, mul_sum]
  rw [hnum, hden, mul_div_mul_left _ _ (Real.exp_ne_zero _)]

/-- Splitting a block shifts all powers of its right subblock by the left length. -/
theorem blockPoly_split (v : ℕ → ℝ) (ℓ m r : ℕ) (X : ℝ) :
    blockPoly v ℓ (m + r) X = blockPoly v ℓ m X + X ^ m * blockPoly v (ℓ + m) r X := by
  simp only [blockPoly, sum_range_add, mul_sum, pow_add, Nat.add_assoc]
  exact congrArg₂ (· + ·) rfl (sum_congr rfl fun _ _ => by ring)

/-- The single coefficient polynomial shared by all queries across a block boundary. -/
noncomputable def blockPolynomial (v : ℕ → ℝ) (ℓ len : ℕ) : Polynomial ℝ :=
  ∑ t ∈ range len, Polynomial.monomial t (v (ℓ + t))

/-- Evaluating the shared polynomial gives the scalar block sum. -/
theorem blockPolynomial_eval (v : ℕ → ℝ) (ℓ len : ℕ) (X : ℝ) :
    (blockPolynomial v ℓ len).eval X = blockPoly v ℓ len X := by
  simp only [blockPolynomial, blockPoly, Polynomial.eval_finsetSum, Polynomial.eval_monomial]

/-- A nonempty block of length m has polynomial degree strictly less than m. -/
theorem blockPolynomial_degree_lt (v : ℕ → ℝ) (ℓ : ℕ) {len : ℕ} (hlen : 0 < len) :
    (blockPolynomial v ℓ len).natDegree < len := by
  have hdeg : (blockPolynomial v ℓ len).natDegree ≤ len - 1 := by
    apply Polynomial.natDegree_sum_le_of_forall_le
    intro t ht
    exact (Polynomial.natDegree_monomial_le _).trans (by have := mem_range.mp ht; omega)
  omega

/-- Evaluate one polynomial at the entire array of points in a cross-half query batch. -/
noncomputable def multipointEval {m : ℕ} (P : Polynomial ℝ) (xs : Fin m → ℝ) : Fin m → ℝ :=
  fun j => P.eval (xs j)

private def rightHalfIndex {k : ℕ} (i : Fin (2 ^ (k + 1))) : Fin (2 ^ k) :=
  ⟨i.val - 2 ^ k, by
    have hi : i.val < 2 ^ k * 2 := i.isLt.trans_eq (pow_succ 2 k)
    omega⟩

/-- Evaluate all causal prefixes of a dyadic block. The right half shares one multipoint
evaluation of the left polynomial and adds its own recursively evaluated prefixes. -/
noncomputable def dyadicCausalEval (v X : ℕ → ℝ) (ℓ k : ℕ) : Fin (2 ^ k) → ℝ :=
  match k with
  | 0 => fun _ => v ℓ
  | t + 1 =>
    let left := dyadicCausalEval v X ℓ t
    let right := dyadicCausalEval v X (ℓ + 2 ^ t) t
    let xs (j : Fin (2 ^ t)) := X (ℓ + 2 ^ t + j.val)
    let cross := multipointEval (blockPolynomial v ℓ (2 ^ t)) xs
    fun i => if hi : i.val < 2 ^ t then left ⟨i.val, hi⟩ else
      let j := rightHalfIndex i
      cross j + (xs j) ^ (2 ^ t) * right j
termination_by structural k

/-- At every row and offset, the recursion computes precisely that row's prefix polynomial. -/
theorem dyadic_causal_eval_exact (v X : ℕ → ℝ) (ℓ k : ℕ) (i : Fin (2 ^ k)) :
    dyadicCausalEval v X ℓ k i = blockPoly v ℓ (i.val + 1) (X (ℓ + i.val)) := by
  induction k generalizing ℓ with
  | zero => simp [dyadicCausalEval, blockPoly]
  | succ k ih =>
    rw [dyadicCausalEval]
    by_cases hi : i.val < 2 ^ k
    · simp only [dite_eq_left hi]
      exact ih ℓ ⟨i.val, hi⟩
    · simp only [dite_eq_right hi]
      let j := rightHalfIndex i
      have hj : 2 ^ k + j.val = i.val := Nat.add_sub_of_le (Nat.le_of_not_gt hi)
      have hrow : ℓ + 2 ^ k + j.val = ℓ + i.val := by omega
      change (blockPolynomial v ℓ (2 ^ k)).eval (X (ℓ + 2 ^ k + j.val)) +
        X (ℓ + 2 ^ k + j.val) ^ (2 ^ k) * dyadicCausalEval v X (ℓ + 2 ^ k) k j = _
      rw [blockPolynomial_eval, ih, hrow, ← blockPoly_split]
      rw [show 2 ^ k + (j.val + 1) = i.val + 1 by omega]

/-- Two dyadic evaluations, with value and unit coefficients, recover every exact normalized
causal softmax row for an arbitrary sequence of queries on the shared affine-lattice keys. -/
theorem dyadic_full_causal_softmax_exact (u : ℕ → Fin d → ℝ) (μ b : Fin d → ℝ)
    (v : ℕ → ℝ) (k : ℕ) (i : Fin (2 ^ k)) :
    let X := fun j => Real.exp (dot (u j) b)
    dyadicCausalEval v X 0 k i / dyadicCausalEval (fun _ => 1) X 0 k i =
      affineNum (u i.val) μ b v i.val / affineDen (u i.val) μ b i.val := by
  simp only [dyadic_causal_eval_exact, Nat.zero_add, affine_shift_cancels]

/-- The two-column kernel with rows (1, x₀) and (1, x₁) has full rank at distinct bases. -/
theorem vandermonde_2x2_det_ne_zero (x₀ x₁ : ℝ) (hx : x₀ ≠ x₁) :
    (!![1, x₀; 1, x₁] : Matrix (Fin 2) (Fin 2) ℝ).det ≠ 0 := by
  simpa [Matrix.det_fin_two] using sub_ne_zero.mpr hx.symm

/-- In every dimension, distinct projected queries yield a nonsingular dense exponential
kernel on the affine lattice, including its row-dependent positive shifts. -/
theorem affine_kernel_det_ne_zero {n : ℕ} (u : Fin n → Fin d → ℝ) (μ b : Fin d → ℝ)
    (hu : Function.Injective (fun i => dot (u i) b)) :
    (Matrix.of fun (i j : Fin n) => Real.exp (dot (u i) (fun m => μ m + (j.val : ℝ) * b m))).det
      ≠ 0 := by
  simp only [affine_exp_factor]
  change (Matrix.of fun (i j : Fin n) => Real.exp (dot (u i) μ) *
    (Matrix.vandermonde (fun t => Real.exp (dot (u t) b))) i j).det ≠ 0
  rw [Matrix.det_mul_column]
  exact mul_ne_zero (prod_ne_zero_iff.mpr fun _ _ => Real.exp_ne_zero _)
    (Matrix.det_vandermonde_ne_zero_iff.mpr (Real.exp_injective.comp hu))

end AffineLattice

section Work

/-- Normalized cross-evaluation work. A half-block of size 2^k is charged 2^k (k+1)²
for one multipoint evaluation, in addition to the two recursive subproblems. -/
def dyadicCrossWork : ℕ → ℕ
  | 0 => 0
  | k + 1 => 2 * dyadicCrossWork k + 2 ^ k * (k + 1) ^ 2

/-- The normalized recurrence uses at most N (log₂ N)³ operations for N = 2^k. -/
theorem dyadic_cross_work_le (k : ℕ) : dyadicCrossWork k ≤ 2 ^ k * k ^ 3 := by
  induction k with
  | zero => simp [dyadicCrossWork]
  | succ k ih =>
    calc
      dyadicCrossWork (k + 1) ≤ 2 * (2 ^ k * k ^ 3) + 2 ^ k * (k + 1) ^ 2 :=
        Nat.add_le_add_right (Nat.mul_le_mul_left _ ih) _
      _ = 2 ^ k * (2 * k ^ 3 + (k + 1) ^ 2) := by ring
      _ ≤ 2 ^ k * (2 * (k + 1) ^ 3) := Nat.mul_le_mul_left _ (by ring_nf; omega)
      _ = 2 ^ (k + 1) * (k + 1) ^ 3 := by rw [pow_succ]; ring

/-- A field-operation charge with any constant c scales the normalized recurrence by c. -/
theorem dyadic_cross_work_scaled (c : ℕ) (W : ℕ → ℕ) (hzero : W 0 = 0)
    (hstep : ∀ k, W (k + 1) ≤ 2 * W k + c * 2 ^ k * (k + 1) ^ 2) (k : ℕ) :
    W k ≤ c * dyadicCrossWork k ∧ W k ≤ c * (2 ^ k * k ^ 3) := by
  have h : W k ≤ c * dyadicCrossWork k := by
    induction k with
    | zero => simp [hzero, dyadicCrossWork]
    | succ k ih =>
      calc
        W (k + 1) ≤ _ := hstep k
        _ ≤ 2 * (c * dyadicCrossWork k) + c * 2 ^ k * (k + 1) ^ 2 :=
          Nat.add_le_add_right (Nat.mul_le_mul_left _ ih) _
        _ = c * dyadicCrossWork (k + 1) := by rw [dyadicCrossWork]; ring
  exact ⟨h, h.trans (Nat.mul_le_mul_left _ (dyadic_cross_work_le k))⟩

/-- From 1,024 rows onward even the normalized cubic-log upper bound is strictly subquadratic. -/
theorem dyadic_cross_work_lt_quadratic {k : ℕ} (hk : 10 ≤ k) :
    2 ^ k * k ^ 3 < (2 ^ k) ^ 2 ∧ dyadicCrossWork k < (2 ^ k) ^ 2 := by
  have hc : k ^ 3 < 2 ^ k := by
    induction k, hk using Nat.le_induction with
    | base => norm_num
    | succ k hk ih =>
      have hg : (k + 1) ^ 3 ≤ 2 * k ^ 3 := by
        obtain ⟨t, rfl⟩ := Nat.exists_eq_add_of_le hk
        ring_nf
        omega
      rw [pow_succ 2 k]
      omega
  have h : 2 ^ k * k ^ 3 < (2 ^ k) ^ 2 := by
    rw [sq]
    exact Nat.mul_lt_mul_of_pos_left hc (by positivity)
  exact ⟨h, (dyadic_cross_work_le k).trans_lt h⟩

/-- At 2^18 rows the quadratic count exceeds the normalized upper bound by a factor
between 44.9 and 45. -/
theorem dyadic_work_examples :
    (2 ^ 10 : ℕ) = 1024 ∧ 1024 * 10 ^ 3 < 1024 ^ 2 ∧ (2 ^ 18 : ℕ) = 262144 ∧
    (18 ^ 3 : ℕ) = 5832 ∧ (44.9 : ℝ) < (262144 : ℝ) / 5832 ∧ (262144 : ℝ) / 5832 < 45 := by
  norm_num

end Work

end MLResearch.GQANearLinearBarriersAndLattice
