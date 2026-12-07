/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.ProjectionAlgebraAndGauges
import Mathlib.Analysis.MeanInequalities
import Mathlib.Analysis.InnerProductSpace.Basic

/-!
# Four-branch trunk replay and differential coding

The algebra is over the reals. The QFN byte counts use four branches and width 2560.
Replay assumes that the decoder has the base trunk and the actual sequence of gates and
outputs. The coding model uses positive mode variances and unrestricted real bit rates.
-/

namespace MLResearch.HCDeltaTrunkAndBranchCoding

open Finset Matrix
open GDNContractiveQuantAndDecay (normSq)

noncomputable section

/-- A four-branch trunk with one feature vector in each row. -/
abbrev trunk (H : ℕ) := Matrix (Fin 4) (Fin H) ℝ

variable {H : ℕ}

/-! ## Additive writes and QFN ledgers -/

/-- Add a gated copy of the shared output to each branch. -/
def trunkWrite (T : trunk H) (j : Fin 4 → ℝ) (o : Fin H → ℝ) : trunk H :=
  of fun b i => T b i + j b * o i

/-- The write factors as one outer product, including when either factor vanishes. -/
theorem trunk_write_delta (T : trunk H) (j : Fin 4 → ℝ) (o : Fin H → ℝ) :
    trunkWrite T j o = T + vecMulVec j o ∧
    (∀ b i, trunkWrite T j o b i - T b i = j b * o i) ∧
    (trunkWrite T j o - T).rank ≤ 1 := by
  refine ⟨rfl, fun b i => add_sub_cancel_left _ _, ?_⟩
  rw [show trunkWrite T j o = T + vecMulVec j o from rfl, add_sub_cancel_left]
  exact rank_vecMulVec_le j o

/-- With two nonzero factors the delta attains rank one. A nonzero output coordinate
selects a column containing a nonzero multiple of a live gate. -/
theorem trunk_write_rank_one (T : trunk H) {j : Fin 4 → ℝ} {o : Fin H → ℝ}
    (hj : j ≠ 0) (ho : o ≠ 0) : (trunkWrite T j o - T).rank = 1 := by
  rw [(trunk_write_delta T j o).1, add_sub_cancel_left]
  apply le_antisymm (rank_vecMulVec_le j o)
  obtain ⟨b, hb⟩ := Function.ne_iff.mp hj
  obtain ⟨i, hi⟩ := Function.ne_iff.mp ho
  change 0 < (vecMulVec j o).rank
  rw [rank_eq_finrank_span_cols, Module.finrank_pos_iff_exists_ne_zero]
  refine ⟨⟨(vecMulVec j o).col i, Submodule.subset_span ⟨i, rfl⟩⟩, ?_⟩
  intro h
  exact mul_ne_zero hb hi (congrArg (fun v => (v : Fin 4 → ℝ) b) (congrArg Subtype.val h))

/-- Additive replay in chronological order, including the empty log. -/
theorem additive_replay (T : ℕ → trunk H) (j : ℕ → Fin 4 → ℝ) (o : ℕ → Fin H → ℝ)
    (step : ∀ s, T (s + 1) = trunkWrite (T s) (j s) (o s)) (k : ℕ) (b : Fin 4) (i : Fin H) :
    T k b i = T 0 b i + ∑ s : Fin k, j s b * o s i := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [step, Fin.sum_univ_castSucc]
    change T k b i + j k b * o k i = _
    rw [ih, add_assoc]
    rfl

/-- FP32 and mixed BF16-output/FP32-gate packet sizes and strict compression ratios. -/
theorem single_packet_bytes :
    4 * (2560 + 4) = 10256 ∧ 4 * 4 * 2560 = 40960 ∧ 40960 - 10256 = 30704 ∧
    (40960 : ℚ) / 10256 > 3.993 ∧
    2 * 2560 + 4 * 4 = 5136 ∧ 2 * 4 * 2560 = 20480 ∧ (20480 : ℚ) / 5136 > 3.987 := by
  norm_num

/-- Three FP32 packets still fit strictly below a trunk. Four exceed it by 64 bytes. -/
theorem lazy_log_break_even (k : ℕ) :
    (k * (2560 + 4) < 4 * 2560 ↔ k ≤ 3) ∧
    4 * 10256 = 41024 ∧ 41024 = 40960 + 64 := by omega

/-- Of the 96 sublayer writes, only write 1 (Layer 0 FFN) reaches Layer 1 PLE before
the next HC read. The final write feeds the terminal HC read. Counts are logical bytes. -/
theorem direct_boundary_read_bytes :
    (univ.erase (1 : Fin (48 * 2))).card = 95 ∧ 95 * 40960 = 3891200 := by
  simp

/-- Generators after k writes from a replicated embedding, with the embedding at index zero. -/
def branchSpan (e : Fin H → ℝ) (o : ℕ → Fin H → ℝ) (k : ℕ) : Submodule ℝ (Fin H → ℝ) :=
  Submodule.span ℝ (Set.range (Fin.cons e (fun s : Fin k => o s)))

/-- Each row belongs to the span of the embedding and the first k shared outputs. Its
dimension bounds the trunk rank and is strictly below four through the second write. -/
theorem replicated_branch_span (T : ℕ → trunk H) (e : Fin H → ℝ)
    (j : ℕ → Fin 4 → ℝ) (o : ℕ → Fin H → ℝ) (initial : ∀ b, T 0 b = e)
    (step : ∀ s, T (s + 1) = trunkWrite (T s) (j s) (o s)) (k : ℕ) :
    (∀ b, T k b ∈ branchSpan e o k) ∧ (T k).rank ≤ Module.finrank ℝ (branchSpan e o k) ∧
    Module.finrank ℝ (branchSpan e o k) ≤ k + 1 ∧ (k ≤ 2 → (T k).rank < 4) := by
  have rows (b : Fin 4) : T k b ∈ branchSpan e o k := by
    have repr : T k b = e + ∑ s : Fin k, j s b • o s := by
      funext i
      simpa [initial, Finset.sum_apply] using additive_replay T j o step k b i
    rw [repr]
    apply Submodule.add_mem
    · exact Submodule.subset_span ⟨0, rfl⟩
    · exact Submodule.sum_mem _ fun s _ => Submodule.smul_mem _ _ (Submodule.subset_span ⟨s.succ, rfl⟩)
  have rankLe : (T k).rank ≤ Module.finrank ℝ (branchSpan e o k) := by
    rw [rank_eq_finrank_span_row]
    exact Submodule.finrank_mono (Submodule.span_le.mpr (Set.range_subset_iff.mpr rows))
  have dimLe : Module.finrank ℝ (branchSpan e o k) ≤ k + 1 := by
    unfold branchSpan
    exact (finrank_range_le_card (R := ℝ) (Fin.cons e (fun s : Fin k => o s))).trans_eq
      (Fintype.card_fin _)
  exact ⟨rows, rankLe, dimLe, by omega⟩

/-- Exact real polarization. Catastrophic cancellation in FP32 can make this expanded
expression negative when the updated vector is tiny. -/
theorem trunk_norm_polarization (t o : Fin H → ℝ) (j : ℝ) :
    (∑ i, (t i + j * o i) ^ 2) =
      (∑ i, t i ^ 2) + 2 * j * (∑ i, t i * o i) + j ^ 2 * (∑ i, o i ^ 2) := by
  simp only [mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/-! ## Residual mixing and the four-cycle counterexample -/

/-- Ordered product of the residual mixers from start (inclusive) to stop (exclusive).
Each new mixer multiplies on the left. Empty intervals give the identity. -/
def transport (A : ℕ → trunk 4) (start : ℕ) : ℕ → trunk 4
  | 0 => 1
  | n + 1 => if start ≤ n then A n * transport A start n else 1

/-- Each packet's gate passes through exactly the mixers strictly after its write. -/
theorem transported_replay (T : ℕ → trunk H) (A : ℕ → trunk 4)
    (j : ℕ → Fin 4 → ℝ) (o : ℕ → Fin H → ℝ)
    (step : ∀ s, T (s + 1) = A s * T s + vecMulVec (j s) (o s)) (k : ℕ) :
    T k = transport A 0 k * T 0 +
      ∑ s : Fin k, vecMulVec (transport A (s.val + 1) k *ᵥ j s) (o s) := by
  induction k with
  | zero => simp [transport]
  | succ k ih =>
    rw [step, ih, Fin.sum_univ_castSucc, Matrix.mul_add, Matrix.mul_sum]
    simp only [transport, Nat.zero_le, ite_true, Fin.val_last, Nat.not_succ_le_self, ite_false,
      one_mulVec, Fin.val_castSucc, Matrix.mul_assoc, ← mulVec_mulVec, ← mul_vecMulVec,
      ite_eq_left (Nat.succ_le_of_lt (Fin.isLt _)), add_assoc]

/-- Cyclic shift of four branch coordinates. -/
def p4 : trunk 4 := !![0, 1, 0, 0; 0, 0, 1, 0; 0, 0, 0, 1; 1, 0, 0, 0]

/-- The four-cycle has nonnegative entries, unit row sums and unit column sums. -/
theorem four_cycle_doubly_stochastic :
    (∀ i j, 0 ≤ p4 i j) ∧ (∀ i, ∑ j, p4 i j = 1) ∧ ∀ j, ∑ i, p4 i j = 1 := by
  refine ⟨?_, ?_, ?_⟩
  · intro i j
    fin_cases i <;> fin_cases j <;> norm_num [p4]
  · intro i
    fin_cases i <;> norm_num [p4, Fin.sum_univ_four]
  · intro j
    fin_cases j <;> norm_num [p4, Fin.sum_univ_four]

/-- With identity trunk and zero injection, the full mHC delta has rank three.
The only vectors fixed by the cycle are constant across the branches. -/
theorem four_cycle_delta_rank :
    LinearMap.ker (p4 - 1).mulVecLin = Submodule.span ℝ {(1 : Fin 4 → ℝ)} ∧
    (p4 - 1).rank = 3 ∧ 1 < (p4 - 1).rank ∧
    ∀ j o : Fin 4 → ℝ, p4 - 1 ≠ vecMulVec j o := by
  have kernel : LinearMap.ker (p4 - 1).mulVecLin = Submodule.span ℝ {(1 : Fin 4 → ℝ)} := by
    ext v
    rw [LinearMap.mem_ker, Submodule.mem_span_singleton]
    change (p4 - 1) *ᵥ v = 0 ↔ _
    rw [sub_mulVec, one_mulVec, sub_eq_zero]
    constructor
    · intro h
      have hrow (i : Fin 4) := congrFun h i
      have h₀ := hrow 0
      have h₁ := hrow 1
      have h₂ := hrow 2
      simp [p4, mulVec, dotProduct, Fin.sum_univ_four] at h₀ h₁ h₂
      refine ⟨v 0, ?_⟩
      funext i
      fin_cases i <;> simp [h₀, h₁, h₂]
    · rintro ⟨c, rfl⟩
      rw [mulVec_smul]
      congr 1
      funext i
      simpa [mulVec, dotProduct] using four_cycle_doubly_stochastic.2.1 i
  have hn := (p4 - 1).mulVecLin.finrank_range_add_finrank_ker
  rw [kernel, finrank_span_singleton (by simp : (1 : Fin 4 → ℝ) ≠ 0),
    Module.finrank_pi, Fintype.card_fin] at hn
  change (p4 - 1).rank + 1 = 4 at hn
  refine ⟨kernel, by omega, by omega, ?_⟩
  intro j o factor
  have bound := rank_vecMulVec_le j o
  rw [← factor] at bound
  omega

/-- The row and column sum constraints alone preserve the constant vector and the
zero-sum subspace. This applies in particular to every doubly stochastic mixer. -/
theorem stochastic_mode_invariance (A : trunk 4) (rows : ∀ i, ∑ j, A i j = 1)
    (cols : ∀ j, ∑ i, A i j = 1) :
    A *ᵥ 1 = 1 ∧ ∀ v : Fin 4 → ℝ, (∑ b, v b) = 0 → (∑ b, (A *ᵥ v) b) = 0 := by
  constructor
  · funext i
    simpa [mulVec, dotProduct] using rows i
  · intro v hv
    simp only [mulVec, dotProduct]
    rw [sum_comm]
    simpa [← Finset.sum_mul, cols] using hv

/-! ## Walsh–Hadamard branch coordinates -/

/-- The normalized order-four Walsh–Hadamard matrix in common-mode-first order. -/
def q4 : trunk 4 := (1 / 2 : ℝ) • !![1, 1, 1, 1; 1, -1, 1, -1; 1, 1, -1, -1; 1, -1, -1, 1]

/-- Symmetry, orthogonality and exact inversion by the same transform. -/
theorem hadamard_orthogonal : q4ᵀ = q4 ∧ q4ᵀ * q4 = 1 ∧ q4 * q4 = 1 := by
  have symm : q4ᵀ = q4 := by
    ext i j
    fin_cases i <;> fin_cases j <;> rfl
  have inv : q4 * q4 = 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;> norm_num [q4, mul_apply, Fin.sum_univ_four, one_apply]
  exact ⟨symm, by rw [symm]; exact inv, inv⟩

/-- The four transformed branch coordinates preserve squared Euclidean length. -/
theorem hadamard_parseval (v : Fin 4 → ℝ) :
    (∑ b, (q4 *ᵥ v) b ^ 2) = ∑ b, v b ^ 2 := by
  simp only [sq]
  change (q4 *ᵥ v) ⬝ᵥ (q4 *ᵥ v) = v ⬝ᵥ v
  rw [dotProduct_mulVec, vecMul_mulVec, hadamard_orthogonal.2.1, vecMul_one]

/-- Summing Parseval over the feature columns gives Frobenius energy conservation. -/
theorem hadamard_frobenius (T : trunk H) :
    (∑ b, ∑ i, (q4 * T) b i ^ 2) = ∑ b, ∑ i, T b i ^ 2 := by
  rw [sum_comm, sum_comm (f := fun b i => T b i ^ 2)]
  exact sum_congr rfl fun i _ => hadamard_parseval (T.col i)

/-- In mode coordinates only the gate changes in a rank-one update. -/
theorem hadamard_write (T : trunk H) (j : Fin 4 → ℝ) (o : Fin H → ℝ) (b : Fin 4) (i : Fin H) :
    (q4 * (T + vecMulVec j o)) b i = (q4 * T) b i + (q4 *ᵥ j) b * o i := by
  rw [Matrix.mul_add, mul_vecMulVec]
  rfl

/-- The common coefficient is twice the branch mean. All three differential rows
have zero sum and annihilate every constant branch signal. -/
theorem hadamard_common_and_differential (v : Fin 4 → ℝ) :
    (q4 *ᵥ v) 0 = (1 / 2 : ℝ) * ∑ b, v b ∧
    ∀ b : Fin 4, b ≠ 0 → (∑ a, q4 b a) = 0 ∧ ∀ c : ℝ, (q4 *ᵥ (c • 1)) b = 0 := by
  constructor
  · simp [q4, mulVec, dotProduct, Fin.sum_univ_four]
    ring
  · intro b hb
    have hr : ∑ a, q4 b a = 0 := by
      fin_cases b <;> norm_num [q4, Fin.sum_univ_four] at *
    refine ⟨hr, fun c => ?_⟩
    simp [mulVec, dotProduct, ← Finset.sum_mul, hr]

/-- Covariance with common marginal variance s and pairwise correlation ρ. -/
def equicovariance (s ρ : ℝ) : trunk 4 :=
  s • ((1 - ρ) • (1 : trunk 4) + ρ • vecMulVec (1 : Fin 4 → ℝ) 1)

/-- The common eigenvalue occurs once and the differential eigenvalue three times. -/
def modeVariances (s ρ : ℝ) : Fin 4 → ℝ :=
  ![s * (1 + 3 * ρ), s * (1 - ρ), s * (1 - ρ), s * (1 - ρ)]

/-- Diagonalizing the equicovariance splits its common and differential variances. -/
theorem equicovariance_diagonalization (s ρ : ℝ) :
    q4 * equicovariance s ρ * q4ᵀ = diagonal (modeVariances s ρ) := by
  have common : q4 *ᵥ 1 = ![2, 0, 0, 0] := by
    funext i
    fin_cases i <;> norm_num [q4, mulVec, dotProduct, Fin.sum_univ_four]
  simp only [equicovariance, Matrix.mul_smul, Matrix.mul_add, Matrix.mul_one, mul_vecMulVec,
    Matrix.smul_mul, Matrix.add_mul, hadamard_orthogonal.2.2, vecMulVec_mul,
    ← mulVec_transpose, hadamard_orthogonal.1, common]
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [modeVariances, vecMulVec_apply, diagonal_apply, one_apply]
  ring_nf
  simp

/-- Common-to-differential variance ratios at the three reported correlations. -/
theorem variance_concentration_ratios :
    let ratio := fun ρ : ℝ => (1 + 3 * ρ) / (1 - ρ)
    ratio (9 / 10) = 37 ∧ ratio (19 / 20) = 77 ∧ ratio (49 / 50) = 197 := by
  norm_num

/-! ## Fixed-average-rate distortion -/

/-- Geometric mean of the four mode variances. -/
def geometricVariance (v : Fin 4 → ℝ) : ℝ := (∏ i, v i) ^ (1 / 4 : ℝ)

/-- Mean of the four modeled distortions, with the common quantizer constant set to one. -/
def codingMse (v b : Fin 4 → ℝ) : ℝ := (1 / 4 : ℝ) * ∑ i, v i * (4 : ℝ) ^ (-b i)

/-- Continuous allocation at mean rate r, writing the base-two logarithm by change of base. -/
def optimalBits (v : Fin 4 → ℝ) (r : ℝ) (i : Fin 4) : ℝ :=
  r + (1 / 2) * (Real.log (v i / geometricVariance v) / Real.log 2)

/-- AM–GM gives the sharp lower bound at every real allocation with the specified rate sum. -/
theorem coding_mse_lower_bound (v b : Fin 4 → ℝ) (r : ℝ) (hv : ∀ i, 0 < v i)
    (budget : ∑ i, b i = 4 * r) :
    geometricVariance v * (4 : ℝ) ^ (-r) ≤ codingMse v b := by
  let d := fun i => v i * (4 : ℝ) ^ (-b i)
  have hd (i : Fin 4) : 0 < d i := mul_pos (hv i) (Real.rpow_pos_of_pos (by norm_num) _)
  have amgm := Real.geom_mean_le_arith_mean_weighted univ (fun _ : Fin 4 => (1 / 4 : ℝ)) d
    (by norm_num) (by norm_num) (fun i _ => (hd i).le)
  rw [Real.finsetProd_rpow _ _ (fun i _ => (hd i).le), ← mul_sum] at amgm
  have product : ∏ i, d i = (∏ i, v i) * (4 : ℝ) ^ (-(4 * r)) := by
    simp only [d, prod_mul_distrib, ← Real.rpow_sum_of_pos (by norm_num : (0 : ℝ) < 4),
      sum_neg_distrib, budget]
  rw [product, Real.mul_rpow (prod_nonneg fun i _ => (hv i).le) (by positivity),
    ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 4), show -(4 * r) * (1 / 4) = -r by ring] at amgm
  exact amgm

/-- The logarithmic allocation spends exactly the budget and equalizes all four
distortions, attaining the AM–GM lower bound. -/
theorem optimal_bits_attain (v : Fin 4 → ℝ) (r : ℝ) (hv : ∀ i, 0 < v i) :
    (∑ i, optimalBits v r i) = 4 * r ∧
    (∀ i, v i * (4 : ℝ) ^ (-optimalBits v r i) = geometricVariance v * (4 : ℝ) ^ (-r)) ∧
    codingMse v (optimalBits v r) = geometricVariance v * (4 : ℝ) ^ (-r) := by
  have hp : 0 < ∏ i, v i := prod_pos fun i _ => hv i
  have hg : 0 < geometricVariance v := Real.rpow_pos_of_pos hp _
  have logG : Real.log (geometricVariance v) = (1 / 4 : ℝ) * ∑ i, Real.log (v i) := by
    rw [geometricVariance, Real.log_rpow hp, Real.log_prod fun i _ => (hv i).ne']
  have logFour : Real.log 4 = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
    norm_num
  have logTwo : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num : (1 : ℝ) < 2)).ne'
  have equalized (i : Fin 4) :
      v i * (4 : ℝ) ^ (-optimalBits v r i) = geometricVariance v * (4 : ℝ) ^ (-r) := by
    apply Real.log_injOn_pos (mul_pos (hv i) (by positivity)) (mul_pos hg (by positivity))
    rw [Real.log_mul (hv i).ne' (by positivity), Real.log_mul hg.ne' (by positivity),
      Real.log_rpow (by norm_num), Real.log_rpow (by norm_num), optimalBits,
      Real.log_div (hv i).ne' hg.ne', logFour]
    field_simp
    ring
  refine ⟨?_, equalized, ?_⟩
  · simp only [optimalBits, Real.log_div (hv _).ne' hg.ne', sum_add_distrib, ← mul_sum,
      ← sum_div, sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, logG]
    ring
  · simp [codingMse, equalized]

/-- Ratio of uniform to optimal distortion for the equicovariant spectrum with positive modes. -/
def equicovarianceGain (ρ : ℝ) : ℝ :=
  1 / ((1 + 3 * ρ) ^ (1 / 4 : ℝ) * (1 - ρ) ^ (3 / 4 : ℝ))

/-- At a common mean rate, the actual ratio of the two modeled MSEs is independent
of both the marginal variance and the rate. The hypotheses give positive eigenvalues. -/
theorem equicovariance_mse_gain (s ρ r : ℝ) (hs : 0 < s)
    (hc : 0 < 1 + 3 * ρ) (hd : 0 < 1 - ρ) :
    codingMse (modeVariances s ρ) (fun _ => r) /
      codingMse (modeVariances s ρ) (optimalBits (modeVariances s ρ) r) = equicovarianceGain ρ := by
  let c := 1 + 3 * ρ
  let d := 1 - ρ
  have hv (i : Fin 4) : 0 < modeVariances s ρ i := by
    fin_cases i <;> simp [modeVariances, hs, hc, hd]
  have uniform : codingMse (modeVariances s ρ) (fun _ => r) = s * (4 : ℝ) ^ (-r) := by
    simp [codingMse, modeVariances, Fin.sum_univ_four]
    ring
  have product : (∏ i, modeVariances s ρ i) = s ^ 4 * c * d ^ 3 := by
    simp [modeVariances, Fin.prod_univ_four, c, d]
    ring
  have geom : geometricVariance (modeVariances s ρ) =
      s * c ^ (1 / 4 : ℝ) * d ^ (3 / 4 : ℝ) := by
    rw [geometricVariance, product,
      Real.mul_rpow (mul_nonneg (by positivity) hc.le) (pow_nonneg hd.le _),
      Real.mul_rpow (by positivity) hc.le, ← Real.rpow_natCast_mul hs.le,
      ← Real.rpow_natCast_mul hd.le]
    norm_num [c, d]
  rw [uniform, (optimal_bits_attain _ r hv).2.2, geom]
  change _ = 1 / (c ^ (1 / 4 : ℝ) * d ^ (3 / 4 : ℝ))
  have pc := Real.rpow_pos_of_pos hc (1 / 4 : ℝ)
  have pd := Real.rpow_pos_of_pos hd (3 / 4 : ℝ)
  have pr := Real.rpow_pos_of_pos (by norm_num : 0 < (4 : ℝ)) (-r)
  field_simp

private theorem gain_fourth_power {ρ : ℝ} (hc : 0 < 1 + 3 * ρ) (hd : 0 < 1 - ρ) :
    equicovarianceGain ρ ^ 4 = 1 / ((1 + 3 * ρ) * (1 - ρ) ^ 3) := by
  rw [equicovarianceGain, div_pow, mul_pow, ← Real.rpow_mul_natCast hc.le,
    ← Real.rpow_mul_natCast hd.le]
  norm_num

/-- Rational enclosures for the gains. Comparing fourth powers certifies both
strict thresholds and the reported decimal precision. -/
theorem equicovariance_gain_bounds :
    4 < equicovarianceGain (9 / 10) ∧ 13 < equicovarianceGain (49 / 50) ∧
    equicovarianceGain (9 / 10) ∈ Set.Ioo 4.05461 4.05462 ∧
    equicovarianceGain (49 / 50) ∈ Set.Ioo 13.34607 13.34608 := by
  have enclose (ρ lo hi : ℝ) (hc : 0 < 1 + 3 * ρ) (hd : 0 < 1 - ρ) (hh : 0 ≤ hi)
      (hl : lo ^ 4 < 1 / ((1 + 3 * ρ) * (1 - ρ) ^ 3))
      (hu : 1 / ((1 + 3 * ρ) * (1 - ρ) ^ 3) < hi ^ 4) :
      equicovarianceGain ρ ∈ Set.Ioo lo hi := by
    rw [← gain_fourth_power hc hd] at hl hu
    exact ⟨lt_of_pow_lt_pow_left₀ 4 (by unfold equicovarianceGain; positivity) hl,
      lt_of_pow_lt_pow_left₀ 4 hh hu⟩
  have a := enclose (9 / 10) 4.05461 4.05462 (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num)
  have b := enclose (49 / 50) 13.34607 13.34608 (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num)
  exact ⟨lt_trans (by norm_num) a.1, lt_trans (by norm_num) b.1, a, b⟩

/-! ## Packed trunks and counterexamples -/

/-- One eight-bit mode, three four-bit modes and eighty four-byte scales. -/
theorem packed_hadamard_bytes :
    2560 + 3 * 1280 + 4 * 80 = 6720 ∧
    (40960 : ℚ) / 6720 > 6.09 ∧ (20480 : ℚ) / 6720 > 3.04 := by norm_num

/-- The 9/6/6/5 operating point compared with four Q8 modes at the same scale overhead.
This ledger accounts for bytes at the measured operating point. -/
theorem matching_int8_bytes :
    (9 + 6 + 6 + 5) * 2560 / 8 + 4 * 80 = 8640 ∧ 4 * 2560 + 4 * 80 = 10560 ∧
    10560 - 8640 = 1920 ∧ (1920 : ℚ) / 10560 = 2 / 11 := by norm_num

/-- A temporal residual shrinks squared energy exactly when the cross term covers
the previous token's energy. -/
theorem temporal_delta_break_even (x y : Fin H → ℝ) :
    (∑ i, (x i - y i) ^ 2) < (∑ i, x i ^ 2) ↔ 2 * (∑ i, x i * y i) > ∑ i, y i ^ 2 := by
  have expansion := trunk_norm_polarization x y (-1)
  simp only [neg_one_mul, ← sub_eq_add_neg] at expansion
  constructor <;> intro h <;> linarith

/-- For equal positive lengths the normalized inner product is cosine similarity.
Orthogonal tokens give exactly twice the original squared energy. -/
theorem temporal_delta_equal_norm {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (x y : E) (he : ‖x‖ = ‖y‖) (hp : 0 < ‖x‖) :
    (‖x - y‖ ^ 2 < ‖x‖ ^ 2 ↔ 1 / 2 < inner ℝ x y / (‖x‖ * ‖y‖)) ∧
    (inner ℝ x y = 0 → ‖x - y‖ ^ 2 = 2 * ‖x‖ ^ 2) := by
  rw [norm_sub_sq_real, ← he, lt_div_iff₀ (mul_pos hp hp)]
  constructor
  · constructor <;> intro h' <;> nlinarith
  · intro h
    rw [h]
    ring

/-- Average dot product over the six unordered pairs of distinct branches. -/
def meanPairInner (T : trunk H) : ℝ :=
  (∑ a : Fin 4, ∑ b : Fin 4, if a < b then T a ⬝ᵥ T b else 0) / 6

/-- A single shared write with strictly positive gates produces antiparallel pairs.
Their mean dot product is exactly minus one twelfth of the embedding energy. -/
theorem antiparallel_branch_witness (e : Fin H → ℝ) (he : 0 < normSq e) :
    let j : Fin 4 → ℝ := ![1 / 2, 1 / 2, 3 / 2, 3 / 2]
    let T := trunkWrite (of fun _ i => e i) j (-e)
    (∀ b, 0 < j b) ∧
    T = of ![(1 / 2 : ℝ) • e, (1 / 2 : ℝ) • e, (-1 / 2 : ℝ) • e, (-1 / 2 : ℝ) • e] ∧
    meanPairInner T = -normSq e / 12 ∧ meanPairInner T < 0 := by
  intro j T
  have rows : T = of ![(1 / 2 : ℝ) • e, (1 / 2 : ℝ) • e, (-1 / 2 : ℝ) • e, (-1 / 2 : ℝ) • e] := by
    ext b i
    fin_cases b <;> norm_num [T, j, trunkWrite] <;> ring
  have avg : meanPairInner T = -normSq e / 12 := by
    let w : Fin 4 → ℝ := ![1 / 2, 1 / 2, -1 / 2, -1 / 2]
    have scale (b : Fin 4) : T b = w b • e := by
      rw [rows]
      fin_cases b <;> rfl
    have self : e ⬝ᵥ e = normSq e := by simp [dotProduct, normSq, sq]
    simp only [meanPairInner, scale, smul_dotProduct, dotProduct_smul, smul_eq_mul, self]
    norm_num [Fin.sum_univ_four, w]
    ring
  refine ⟨?_, rows, avg, ?_⟩
  · intro b
    fin_cases b <;> norm_num [j]
  · rw [avg]
    linarith

end

end MLResearch.HCDeltaTrunkAndBranchCoding
