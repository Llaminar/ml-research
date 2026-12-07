/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.LinearAlgebra.Vandermonde
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# Acquisition barriers and exact QFN causal work counts
-/

namespace MLResearch.QSAComplexityAndScaling

open Finset
open scoped BigOperators

/-- Number of simultaneously set coordinates of two bit vectors. -/
def overlap {d : ℕ} (a b : Fin d → Bool) : ℕ :=
  ∑ i, if a i && b i then 1 else 0

/-- The augmented dot of (1,-a) and (1,b), with three inactive heads. -/
def ovScore {d : ℕ} (a b : Fin d → Bool) : ℤ :=
  max 0 (1 - (overlap a b : ℤ))

/-- Orthogonal pairs alone score one. -/
theorem ov_indicator {d : ℕ} (a b : Fin d → Bool) :
    ovScore a b = if overlap a b = 0 then 1 else 0 := by
  unfold ovScore
  split <;> rename_i h <;> omega

/-- Checking one maximizing ID decides the existential OV query. -/
theorem ov_witness {d : ℕ} (a : Fin d → Bool) (b : ℕ → Fin d → Bool)
    (S : Finset ℕ) (j : ℕ) (hj : j ∈ S)
    (hm : ∀ i ∈ S, ovScore a (b i) ≤ ovScore a (b j)) :
    (∃ i ∈ S, overlap a (b i) = 0) ↔ overlap a (b j) = 0 := by
  constructor
  · rintro ⟨i, hi, h⟩
    by_contra hn
    simpa [ov_indicator, h, hn] using hm i hi
  · exact fun h => ⟨j, hj, h⟩

/-- A transcript sufficient to recover an arbitrary table sum must query every address. -/
theorem oracle_all_addresses {α : Type*} [Fintype α]
    (read : Finset α)
    (correct : ∀ f : α → ℕ, (∀ i ∈ read, f i = 0) → ∑ i, f i = 0) :
    read = univ := by
  classical
  apply eq_univ_of_forall
  intro j
  by_contra hj
  have h := correct (fun i => if j = i then 1 else 0) (by
    intro i hi
    have : j ≠ i := fun e => hj (e ▸ hi)
    simp [this])
  simp at h

/-- Boolean coordinates interpreted as signed integer dot factors. -/
def bit (b : Bool) : ℤ := if b then 1 else 0

/-- Bias is the none coordinate, with negative query and positive key bit coordinates. -/
theorem augmented_dot {d : ℕ} (a b : Fin d → Bool) :
    (∑ i : Option (Fin d), (i.elim 1 (fun j => -bit (a j))) *
      (i.elim 1 (fun j => bit (b j)))) = 1 - (overlap a b : ℤ) := by
  rw [Fintype.sum_option]
  simp only [Option.elim_none, Option.elim_some, one_mul, overlap, Nat.cast_sum]
  rw [sub_eq_add_neg, ← sum_neg_distrib]
  congr 1
  apply sum_congr rfl
  intro i _
  cases ha : a i <;> cases hb : b i <;> simp [bit]

/-- Arbitrary node-table addresses are functions on K−1 incident edges of D possible labels. -/
theorem oracle_probe_count (D K : ℕ) (read : Finset (Fin (K-1) → Fin D))
    (ok : ∀ f : (Fin (K-1) → Fin D) → ℕ, (∀ i ∈ read, f i = 0) → ∑ i, f i = 0) :
    read.card = D^(K-1) := by
  rw [oracle_all_addresses read ok]
  simp

/-- Uniform preprocessing and per-row selection are charged once and N times, respectively. -/
theorem ov_work (n prep query k d : ℕ) :
    prep + n*(query + k*d) = prep + n*query + n*k*d := by ring


/-- In log2 units a sublinear overhead cannot mask an address exponent. -/
theorem oracle_exponent (K : ℕ) (e : ℝ)
    (price : ∀ δ : ℝ, 0 < δ → ∃ n : ℕ, 0 < n ∧
      ((K : ℝ) - 1) * n ≤ e * K ^ 2 * n + δ * n) :
    (K : ℝ) - 1 ≤ e * K ^ 2 := by
  by_contra! h
  obtain ⟨n, hn, hp⟩ := price (((K : ℝ) - 1 - e * K ^ 2) / 2) (by linarith)
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  nlinarith [mul_pos (sub_pos.mpr h) hn']

/-- A nonzero logit outer product has rank exactly one. -/
theorem logit_rank_one {n : ℕ} (q k : Fin n → ℝ) (i j : Fin n)
    (hn : q i*k j ≠ 0) : (Matrix.vecMulVec q k).rank = 1 := by
  apply le_antisymm (Matrix.rank_vecMulVec_le ..)
  let A := Matrix.vecMulVec q k
  let B := A.submatrix (fun _ : Fin 1 => i) (fun _ : Fin 1 => j)
  have hb : IsUnit B := by
    rw [Matrix.isUnit_iff_isUnit_det, Matrix.det_fin_one]
    exact isUnit_iff_ne_zero.2 hn
  have h := Matrix.rank_submatrix_le A (fun _ : Fin 1 => i) (fun _ : Fin 1 => j)
  change B.rank ≤ A.rank at h
  simpa [Matrix.rank_of_isUnit B hb] using h

/-- Full rank forces the inner dimension of every separated factorization to be at least N. -/
theorem feature_width {n r : ℕ} (U : Matrix (Fin n) (Fin r) ℝ)
    (V : Matrix (Fin r) (Fin n) ℝ) (h : (U*V).rank = n) : n ≤ r := by
  rw [← h]
  exact (Matrix.rank_mul_le_left U V).trans (by simpa using Matrix.rank_le_card_width U)


/-- The exponential of these scalar-product logits is an invertible Vandermonde. -/
theorem vandermonde_barrier {n : ℕ} (x : Fin n → ℝ) (hx : Function.Injective x) :
    (Matrix.of (fun i (j : Fin n) => Real.exp (x i * j.val))).rank = n := by
  have he : Matrix.of (fun i (j : Fin n) => Real.exp (x i * j.val)) =
      Matrix.vandermonde (fun i => Real.exp (x i)) := by
    ext i j
    simp [Matrix.vandermonde_apply, mul_comm (x i), Real.exp_nat_mul]
  rw [he, Matrix.rank_of_isUnit]
  · simp
  · apply (Matrix.isUnit_iff_isUnit_det _).2
    exact isUnit_iff_ne_zero.2 (Matrix.det_vandermonde_ne_zero_iff.2
      (fun _ _ h => hx (Real.exp_injective h)))

/-- Positive row normalization preserves full rank of an invertible kernel. -/
theorem normalized_full_rank {n : ℕ} (M : Matrix (Fin n) (Fin n) ℝ)
    (hM : IsUnit M) (z : Fin n → ℝ) (hz : ∀ i, 0 < z i) :
    (Matrix.diagonal (fun i => (z i)⁻¹) * M).rank = n := by
  rw [Matrix.rank_of_isUnit]
  · simp
  · apply IsUnit.mul _ hM
    rw [Matrix.isUnit_iff_isUnit_det, Matrix.det_diagonal]
    exact isUnit_iff_ne_zero.2 (Finset.prod_ne_zero_iff.2 fun i _ => inv_ne_zero (hz i).ne')

/-- Inclusive ranked pool visits for a row, in unbounded integer arithmetic. -/
def pools (v : ℕ) : ℤ := if v < 2052 then 0 else (v / 4 : ℕ)

/-- Selected token visits in a causal row. -/
def tokens (v : ℕ) : ℤ := if v < 2052 then v else 2048 + (v % 4 : ℕ)

/-- Inclusive cold-prefix sum. The zero row contributes zero for both costs. -/
def prefixSum (f : ℕ → ℤ) (n : ℕ) : ℤ := ∑ v ∈ range (n + 1), f v

/-- Floor sum at quotient q and remainder r. -/
def floorPoly (q r : ℤ) : ℤ := q * (2*q - 1 + r)

/-- Twice the triangular number avoids division in integer certificates. -/
def twiceTri (v : ℤ) : ℤ := v * (v + 1)

/-- Ranked pairs after subtracting the identity prefix. -/
def pairs (v : ℕ) : ℤ :=
  if v < 2052 then 0 else floorPoly (v / 4 : ℕ) (v % 4 : ℕ) - floorPoly 512 3

/-- Twice the selected visit count, with four rows per full mature period. -/
def twiceAtt (v : ℕ) : ℤ :=
  let q : ℤ := (v / 4 : ℕ)
  let r : ℤ := (v % 4 : ℕ)
  if v < 2052 then twiceTri v else
    twiceTri 2051 + 16396*(q-513) + 4096*(r+1) + twiceTri r

private theorem increment (n : ℕ) :
    pairs (n+1) = pairs n + pools (n+1) ∧
    twiceAtt (n+1) = twiceAtt n + 2*tokens (n+1) := by
  by_cases h : n + 1 < 2052
  · have h' : n < 2052 := by omega
    simp [pairs, twiceAtt, pools, tokens, h, h', twiceTri]
    ring
  by_cases hb : n = 2051
  · subst n
    decide
  have h' : ¬ n < 2052 := by omega
  simp only [pairs, twiceAtt, pools, tokens, h, h', ite_false, floorPoly, twiceTri]
  by_cases hr : n % 4 = 3
  · have hq : (n+1)/4 = n/4+1 := by omega
    have hs : (n+1)%4 = 0 := by omega
    constructor <;> simp [hq, hs, hr] <;> ring
  · have hq : (n+1)/4 = n/4 := by omega
    have hs : (n+1)%4 = n%4+1 := by omega
    constructor <;> simp [hq, hs] <;> ring

/-- Both closed forms equal the inclusive causal sums at every alignment. -/
theorem cold_prefix (n : ℕ) :
    prefixSum pools n = pairs n ∧ 2 * prefixSum tokens n = twiceAtt n := by
  induction n with
  | zero => decide
  | succ n ih =>
    have h := increment n
    simp only [prefixSum, sum_range_succ] at *
    omega

/-- Terminal pair counts and source-level bytes in one cold layer. -/
theorem cold_262k :
    pairs 262144 = 8589343744 ∧ twiceAtt 262144 = 2*535164928 ∧
    4*pairs 262144 = 34357374976 ∧ 132*pairs 262144 = 1133793374208 := by
  decide

/-- First strict crossing in a row work metric. -/
def First (f g : ℕ → ℤ) (h t : ℕ) : Prop :=
  (h : ℤ)*g t < f t ∧ ∀ v < t, f v ≤ (h : ℤ)*g v

/-- Marginal first crossings in each of the three tensor-parallel geometries. -/
theorem marginal_crossings :
    First pools tokens 6 49156 ∧ First pools tokens 12 98308 ∧
    First pools tokens 24 196612 := by
  unfold First
  refine ⟨⟨by decide, ?_⟩, ⟨by decide, ?_⟩, ⟨by decide, ?_⟩⟩ <;>
    intro v hv <;> unfold pools tokens <;> split <;> omega

private theorem cumulativeFirst (h t : ℕ) (hcase :
    (h = 6 ∧ t = 97387) ∨ (h = 12 ∧ t = 195746) ∨ (h = 24 ∧ t = 392490)) :
    First (fun v => 2 * pairs v) twiceAtt h t := by
  constructor
  · rcases hcase with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ <;> decide
  intro v hv
  by_cases he : v < 2052
  · simp [pairs, twiceAtt, he, twiceTri]
    positivity
  have hq : (513 : ℤ) ≤ (v / 4 : ℕ) := by omega
  have hr : v % 4 < 4 := Nat.mod_lt _ (by decide)
  simp only [pairs, twiceAtt, he, ite_false, floorPoly, twiceTri]
  rcases hcase with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ <;>
    interval_cases r : v % 4 <;> simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one]
  all_goals
    have rangeProduct (b : ℤ) (hb : ((v/4 : ℕ) : ℤ) ≤ b) :=
      mul_nonneg (sub_nonneg.mpr hq) (sub_nonneg.mpr hb)
    first
    | nlinarith only [hq, rangeProduct 24345 (by omega), show ((v/4 : ℕ) : ℤ) ≤ 24345 by omega]
    | nlinarith only [hq, rangeProduct 24346 (by omega), show ((v/4 : ℕ) : ℤ) ≤ 24346 by omega]
    | nlinarith only [hq, rangeProduct 48935 (by omega), show ((v/4 : ℕ) : ℤ) ≤ 48935 by omega]
    | nlinarith only [hq, rangeProduct 48936 (by omega), show ((v/4 : ℕ) : ℤ) ≤ 48936 by omega]
    | nlinarith only [hq, rangeProduct 98121 (by omega), show ((v/4 : ℕ) : ℤ) ≤ 98121 by omega]
    | nlinarith only [hq, rangeProduct 98122 (by omega), show ((v/4 : ℕ) : ℤ) ≤ 98122 by omega]

/-- First strict cumulative crossings, counting all four causal alignments. -/
theorem cumulative_crossings :
    First (fun v => 2*pairs v) twiceAtt 6 97387 ∧
    First (fun v => 2*pairs v) twiceAtt 12 195746 ∧
    First (fun v => 2*pairs v) twiceAtt 24 392490 :=
  ⟨cumulativeFirst _ _ (by decide), cumulativeFirst _ _ (by decide),
    cumulativeFirst _ _ (by decide)⟩

/-- A fixed polynomial overhead cannot absorb a positive gap in the clique address exponent. -/
theorem oracle_polynomial_exponent (K p : ℕ) (e C : ℝ) (hC : 0 < C)
    (cost : ∀ n : ℕ, 0 < n →
      Real.exp (Real.log 2 * ((K : ℝ)-1-e*K^2)) ^ n ≤ C*(n : ℝ)^p) :
    (K : ℝ)-1 ≤ e*K^2 := by
  by_contra! h
  let r := Real.exp (Real.log 2 * ((K : ℝ)-1-e*K^2))
  have hr : 1 < r := Real.one_lt_exp_iff.2
    (mul_pos (Real.log_pos (by norm_num)) (sub_pos.mpr h))
  obtain ⟨N, hN⟩ : ∃ N : ℕ, ∀ n ≥ N, (n : ℝ)^p/r^n < C⁻¹ :=
    Filter.eventually_atTop.1 ((tendsto_pow_const_div_const_pow_of_one_lt p hr).eventually
      (gt_mem_nhds (inv_pos.mpr hC)))
  have hn := hN (N+1) (by omega)
  have hpow : 0 < r^(N+1) := pow_pos (by linarith) _
  rw [div_lt_iff₀ hpow, ← div_eq_inv_mul, lt_div_iff₀ hC] at hn
  have hc : r^(N+1) ≤ C*((N+1 : ℕ) : ℝ)^p := cost _ (by omega)
  linarith

end MLResearch.QSAComplexityAndScaling
