/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Algebra.Order.Floor.Div
import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.Matrix.Normed
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fintype.Powerset
import Mathlib.Data.Nat.Choose.Sum
import Mathlib.FieldTheory.Finiteness
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Trace
import Mathlib.Logic.Equiv.Fintype
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Recall cuts, causal graph codes and key binding

Positions are zero based. A cut at j separates positions below j from positions
at least j. The spectral input for ordinary error and the line-cut evaluation
are local hypotheses. All dimensions, distances and Bayes optima are derived.
-/

namespace MLResearch.ATGRecallCutSeparation

noncomputable section

open Finset
open scoped Matrix Matrix.Norms.Frobenius RealInnerProductSpace

/-- Base-two logarithm for cut costs. -/
def bits (x : ℝ) := Real.log x / Real.log 2

/-- Row i reads coordinate p(i). -/
def permMatrix {ι : Type*} [DecidableEq ι] (p : Equiv.Perm ι) : Matrix ι ι ℝ :=
  (1 : Matrix ι ι ℝ).submatrix p (Equiv.refl ι)

/-- Payload assignments indexed first by key, then by channel. -/
abbrev Payload (K C α : Type*) := K → C → α

/-- The suffix requests the keys in public order π. -/
def service {K : Type*} (C α : Type*) (π : Equiv.Perm K) : Equiv.Perm (Payload K C α) where
  toFun x i := x (π i)
  invFun x i := x (π.symm i)
  left_inv x := by funext i; simp
  right_inv x := by funext i; simp

/-- One-hot service table, with prefix assignments indexing the rows. -/
def serviceMatrix {K : Type*} (C α : Type*) [DecidableEq (Payload K C α)] (π : Equiv.Perm K) :=
  permMatrix (service C α π)

section Recall

variable {K C α S : Type*}

private theorem perm_inverse {ι : Type*} [Fintype ι] [DecidableEq ι] (p : Equiv.Perm ι) :
    permMatrix p * permMatrix p.symm = 1 := by
  ext i j
  rw [Matrix.mul_apply, sum_eq_single (p i)]
  · simp [permMatrix, Matrix.one_apply]
  · intro b _ hb
    simp [permMatrix, Matrix.one_apply, Ne.symm hb]
  · simp

theorem service_invertible [Fintype K] [Fintype C] [Fintype α] [DecidableEq K] [DecidableEq C]
    [DecidableEq (Payload K C α)] (π : Equiv.Perm K) : IsUnit (serviceMatrix C α π) := by
  let p := service C α π
  exact ⟨⟨permMatrix p, permMatrix p.symm, perm_inverse p, perm_inverse p.symm⟩, rfl⟩

theorem service_rank [Fintype K] [Fintype C] [Fintype α] [DecidableEq K] [DecidableEq C]
    [DecidableEq (Payload K C α)] (π : Equiv.Perm K) :
    (serviceMatrix C α π).rank = Fintype.card α ^ (Fintype.card K * Fintype.card C) := by
  rw [Matrix.rank_of_isUnit _ (service_invertible π)]
  simp [Payload, ← pow_mul, Nat.mul_comm]

/-- Correct decoding separates every pair of distinct assignments. -/
theorem state_card_ge [Fintype K] [Fintype C] [Fintype α] [Fintype S]
    (π : Equiv.Perm K) (encode : Payload K C α → S) (decode : S → Payload K C α)
    (h : ∀ x, decode (encode x) = service C α π x) :
    Fintype.card α ^ (Fintype.card K * Fintype.card C) ≤ Fintype.card S := by
  classical
  have inj : Function.Injective encode := fun x y e =>
    (service C α π).injective ((h x).symm.trans ((congrArg decode e).trans (h y)))
  simpa [Payload, ← pow_mul, Nat.mul_comm] using
    Fintype.card_le_of_injective encode inj

theorem state_width_ge [Fintype K] [Fintype C] [Fintype α] {s : ℕ}
    (hq : 2 ≤ Fintype.card α) (π : Equiv.Perm K)
    (encode : Payload K C α → Fin s → α) (decode : (Fin s → α) → Payload K C α)
    (h : ∀ x, decode (encode x) = service C α π x) :
    Fintype.card K * Fintype.card C ≤ s := by
  apply (Nat.pow_le_pow_iff_right hq).mp
  simpa only [Fintype.card_fun, Fintype.card_fin] using state_card_ge π encode decode h

/-- Linear encoder and decoder in the standard bases of the record and state spaces. -/
theorem linear_state_width_ge [Fintype K] [Fintype C] [DecidableEq K] [DecidableEq C]
    {s : ℕ} (p : Equiv.Perm (K × C)) (E : Matrix (Fin s) (K × C) ℝ)
    (D : Matrix (K × C) (Fin s) ℝ) (h : D * E = permMatrix p) :
    Fintype.card K * Fintype.card C ≤ s := by
  have hr := (Matrix.rank_mul_le_left D E).trans (Matrix.rank_le_card_width D)
  rw [h, permMatrix, Matrix.rank_submatrix, Matrix.rank_one, Fintype.card_prod,
    Fintype.card_fin] at hr
  exact hr

end Recall

section Robust

variable {ι : Type*} [Fintype ι]

private theorem frob_sq (X : Matrix ι ι ℝ) : ‖X‖ ^ 2 = ∑ i, ∑ j, X i j ^ 2 := by
  simp only [Matrix.frobenius_norm_def, Real.rpow_two, Real.norm_eq_abs, sq_abs,
    ← Real.sqrt_eq_rpow]
  exact Real.sq_sqrt (by positivity)

private theorem frob_trace (X : Matrix ι ι ℝ) : ‖X‖ ^ 2 = (Xᵀ * X).trace := by
  rw [frob_sq, sum_comm]
  simp [Matrix.trace, Matrix.diag, Matrix.mul_apply, sq]

/-- Matrix of the orthogonal projection onto the column space. -/
def imageProjection (X : Matrix ι ι ℝ) : Matrix ι ι ℝ := by
  classical
  exact Matrix.toEuclideanLin.symm (LinearMap.range X.toEuclideanLin).starProjection.toLinearMap

theorem projection_certificate (X : Matrix ι ι ℝ) :
    let P := imageProjection X
    Pᵀ = P ∧ P * P = P ∧ P * X = X ∧ P.trace = X.rank := by
  classical
  let b := (EuclideanSpace.basisFun ι ℝ).toBasis
  let U := LinearMap.range X.toEuclideanLin
  let P := imageProjection X
  have hp : P.toEuclideanLin = U.starProjection.toLinearMap :=
    Matrix.toEuclideanLin.apply_symm_apply _
  have proj : LinearMap.IsProj U P.toEuclideanLin := by
    rw [hp]
    exact ⟨U.starProjection_apply_mem, fun _ hx => U.starProjection_eq_self_iff.mpr hx⟩
  have fix (B : Matrix ι ι ℝ) (hB : ∀ x, B.toEuclideanLin x ∈ U) : P * B = B := by
    apply (Matrix.toLin b b).injective
    apply LinearMap.ext
    intro x
    rw [Matrix.toLin_mul_apply b b b]
    exact proj.map_id _ (hB x)
  refine ⟨?_, fix P proj.map_mem, fix X (fun x => ⟨x, rfl⟩), ?_⟩
  · apply Matrix.toEuclideanLin.injective
    rw [← Matrix.conjTranspose_eq_transpose_of_trivial,
      Matrix.toEuclideanLin_conjTranspose_eq_adjoint, hp]
    exact U.starProjection_isSymmetric.adjoint_eq
  · have ht := proj.trace
    rw [LinearMap.trace_eq_matrix_trace ℝ b] at ht
    change (LinearMap.toMatrix b b (Matrix.toLin b b P)).trace = _ at ht
    rw [LinearMap.toMatrix_toLin] at ht
    rw [Matrix.rank_eq_finrank_range_toLin X b b]
    exact ht

variable [DecidableEq ι]

/-- Pythagorean decomposition. Each missing dimension costs one unit of energy. -/
theorem identity_residual (X : Matrix ι ι ℝ) :
    ‖X - 1‖ ^ 2 = (Fintype.card ι : ℝ) - X.rank + ‖X - imageProjection X‖ ^ 2 := by
  obtain ⟨ht, hi, hx, hr⟩ := projection_certificate X
  have hxt := congrArg Matrix.transpose hx
  rw [Matrix.transpose_mul, ht] at hxt
  simp only [frob_trace, Matrix.transpose_sub, Matrix.transpose_one, ht, sub_mul, mul_sub,
    Matrix.one_mul, Matrix.mul_one, hi, hx, hxt, Matrix.trace_sub, Matrix.trace_one,
    Matrix.trace_transpose, hr]
  ring

theorem robust_identity_rank (X : Matrix ι ι ℝ) {s : ℕ} {δ : ℝ} (hs : X.rank ≤ s)
    (he : ‖X - 1‖ ^ 2 ≤ δ ^ 2 * Fintype.card ι) :
    (1 - δ ^ 2) * Fintype.card ι ≤ (s : ℝ) := by
  rw [identity_residual] at he
  linarith only [he, sq_nonneg ‖X - imageProjection X‖, (Nat.cast_le (α := ℝ)).mpr hs]

theorem robust_permutation_rank (p : Equiv.Perm ι) (X : Matrix ι ι ℝ) {s : ℕ} {δ : ℝ}
    (hs : X.rank ≤ s) (he : ‖X - permMatrix p‖ ^ 2 ≤ δ ^ 2 * Fintype.card ι) :
    (1 - δ ^ 2) * Fintype.card ι ≤ (s : ℝ) := by
  apply robust_identity_rank (X.submatrix p.symm (Equiv.refl ι))
    ((Matrix.rank_submatrix X _ _).trans_le hs)
  rw [frob_sq] at he ⊢
  rw [← Equiv.sum_comp p.symm (fun i => ∑ j, (X - permMatrix p) i j ^ 2)] at he
  refine le_trans (le_of_eq ?_) he
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  change (X (p.symm i) j - (1 : Matrix ι ι ℝ) i j) ^ 2 =
    (X (p.symm i) j - (1 : Matrix ι ι ℝ) (p (p.symm i)) j) ^ 2
  rw [p.apply_symm_apply]

/-- Retain precisely the diagonal entries in T. -/
def truncation (T : Finset ι) : Matrix ι ι ℝ :=
  Matrix.diagonal fun i => if i ∈ T then 1 else 0

theorem truncation_exact (T : Finset ι) :
    (truncation T).rank = T.card ∧
      ‖truncation T - 1‖ ^ 2 = (1 - (T.card : ℝ) / Fintype.card ι) * Fintype.card ι := by
  classical
  have hid : truncation T * truncation T = truncation T := by
    unfold truncation
    rw [Matrix.diagonal_mul_diagonal]
    congr 1
    funext i
    split <;> simp
  have ht : (truncation T).trace = T.card := by
    simp [truncation, Matrix.trace, Matrix.diag]
  constructor
  · simp [truncation, Matrix.rank_diagonal, Fintype.card_subtype]
  · have hsym : (truncation T)ᵀ = truncation T := Matrix.diagonal_transpose _
    rw [frob_trace, Matrix.transpose_sub, Matrix.transpose_one, hsym, sub_mul, mul_sub,
      Matrix.one_mul, Matrix.mul_one, hid, sub_self, Matrix.trace_sub, Matrix.trace_zero,
      Matrix.trace_sub, ht, Matrix.trace_one]
    by_cases h : Fintype.card ι = 0
    · have hz := (card_le_univ T).trans h.le
      simp [h, Nat.eq_zero_of_le_zero hz]
    · field_simp
      ring

/-- A finite bottleneck bounds even a real-valued approximation to the one-hot table. -/
theorem robust_service_capacity {K C α : Type*} [Fintype K] [Fintype C] [Fintype α]
    [DecidableEq K] [DecidableEq C] [DecidableEq (Payload K C α)]
    (π : Equiv.Perm K) {s : ℕ} {δ : ℝ}
    (A : Matrix (Payload K C α) (Fin s → α) ℝ) (B : Matrix (Fin s → α) (Payload K C α) ℝ)
    (he : ‖A * B - serviceMatrix C α π‖ ^ 2 ≤ δ ^ 2 * Fintype.card (Payload K C α)) :
    (1 - δ ^ 2) * (Fintype.card α : ℝ) ^ (Fintype.card K * Fintype.card C) ≤
      (Fintype.card α : ℝ) ^ s := by
  have h := robust_permutation_rank (service C α π) (A * B)
    ((Matrix.rank_mul_le_left A B).trans (Matrix.rank_le_card_width A)) he
  simpa [Payload, ← pow_mul, Nat.mul_comm] using h

end Robust

section Correlation

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Squared absolute cosine in the real tensor space with its Euclidean metric. -/
def gammaSq (X Y : E) := ⟪X, Y⟫ ^ 2 / (‖X‖ ^ 2 * ‖Y‖ ^ 2)

/-- Completing the square removes the error parallel to X. -/
theorem projection_cosine {X Y : E} {δ : ℝ} (hy : Y ≠ 0) (hd : 0 ≤ δ) (hu : δ < 1)
    (he : ‖X - Y‖ ≤ δ * ‖Y‖) : 0 < gammaSq X Y ∧ 1 - gammaSq X Y ≤ δ ^ 2 := by
  have py := norm_pos_iff.mpr hy
  have px : 0 < ‖X‖ := by
    apply norm_pos_iff.mpr
    rintro rfl
    simp only [zero_sub, norm_neg] at he
    exact (mul_lt_of_lt_one_left py hu).not_ge he
  have hs := pow_le_pow_left₀ (norm_nonneg _) he 2
  rw [norm_sub_sq_real, mul_pow] at hs
  have h : 1 - δ ^ 2 ≤ gammaSq X Y := by
    apply (le_div_iff₀ (by positivity : 0 < ‖X‖ ^ 2 * ‖Y‖ ^ 2)).mpr
    nlinarith only [mul_le_mul_of_nonneg_left hs (sq_nonneg ‖X‖),
      sq_nonneg (‖X‖ ^ 2 - ⟪X, Y⟫)]
  exact ⟨lt_of_lt_of_le (by nlinarith) h, by linarith only [h]⟩

/-- ATG §8, specialized only at the given nonzero target and approximation. -/
theorem correlation_deficit {X Y : E} {δ Δ w : ℝ} (P : E → ℝ) (hy : Y ≠ 0)
    (hd : 0 ≤ δ) (hu : δ < 1) (he : ‖X - Y‖ ≤ δ * ‖Y‖) (hΔ : 0 ≤ Δ)
    (correlation_lower : 0 < gammaSq X Y → w ≤ P X + Δ * bits (1 / gammaSq X Y)) :
    w + Δ * bits (1 - δ ^ 2) ≤ P X := by
  obtain ⟨hp, h⟩ := projection_cosine hy hd hu he
  have hw := correlation_lower hp
  have hm : bits (1 - δ ^ 2) ≤ bits (gammaSq X Y) :=
    div_le_div_of_nonneg_right (Real.log_le_log (by nlinarith) (by linarith only [h]))
      (Real.log_pos (by norm_num)).le
  rw [one_div, bits, Real.log_inv, neg_div, ← bits, mul_neg] at hw
  linarith only [hw, mul_le_mul_of_nonneg_left hm hΔ]

end Correlation

section Codes

variable {F : Type*} [Field F] {m n : ℕ}

/-- The missing upper-right block enforces causality at the chosen cut. -/
structure Causal (F : Type*) [Field F] (m n : ℕ) where
  /-- Prefix-to-prefix linear block. -/
  pre : (Fin m → F) →ₗ[F] (Fin m → F)
  /-- Prefix-to-suffix cross-cut linear block. -/
  cross : (Fin m → F) →ₗ[F] (Fin n → F)
  /-- Suffix-to-suffix local linear block. -/
  post : (Fin n → F) →ₗ[F] (Fin n → F)

/-- Input-output graph code of a causal linear operator split across a cut. -/
def graphCode (A : Causal F m n) :=
  Set.range fun x : (Fin m → F) × (Fin n → F) =>
    ((x.1, A.pre x.1), (x.2, A.cross x.1 + A.post x.2))

/-- Dimension of the prefix-to-suffix image across the cut. -/
def crossRank (A : Causal F m n) := Module.finrank F (LinearMap.range A.cross)

/-- Independent coordinates for a suffix projection. The inverse subtracts
the local response, so even an invertible local block adds no extra rank. -/
def suffixEquiv (A : Causal F m n) :
    (Prod.snd '' graphCode A) ≃ ((Fin n → F) × LinearMap.range A.cross) where
  toFun z := (z.val.1, ⟨z.val.2 - A.post z.val.1, by
    obtain ⟨z, _, ⟨x, rfl⟩, rfl⟩ := z
    exact ⟨x.1, (add_sub_cancel_right _ _).symm⟩⟩)
  invFun y := ⟨(y.1, y.2.val + A.post y.1), by
    obtain ⟨u, hu⟩ := y.2.property
    exact ⟨_, ⟨(u, y.1), rfl⟩, Prod.ext rfl (congrArg (· + A.post y.1) hu)⟩⟩
  left_inv z := Subtype.ext (Prod.ext rfl (sub_add_cancel _ _))
  right_inv y := Prod.ext rfl (Subtype.ext (add_sub_cancel_right _ _))

variable [Fintype F]

theorem graph_card (A : Causal F m n) :
    Nat.card (graphCode A) = Fintype.card F ^ (m + n) := by
  unfold graphCode
  rw [Nat.card_range_of_injective, Nat.card_prod, Nat.card_fun, Nat.card_fun, pow_add]
  · simp [Nat.card_eq_fintype_card]
  · intro x y h
    exact Prod.ext (congrArg (fun z => z.1.1) h) (congrArg (fun z => z.2.1) h)

theorem prefix_graph_card (A : Causal F m n) :
    Nat.card (Prod.fst '' graphCode A) = Fintype.card F ^ m := by
  have h : Prod.fst '' graphCode A = Set.range (fun x => (x, A.pre x)) := by
    ext z
    constructor
    · rintro ⟨_, ⟨x, rfl⟩, rfl⟩
      exact ⟨x.1, rfl⟩
    · rintro ⟨x, rfl⟩
      exact ⟨_, ⟨(x, 0), rfl⟩, rfl⟩
  rw [h, Nat.card_range_of_injective (fun _ _ e => congrArg Prod.fst e), Nat.card_fun]
  simp [Nat.card_eq_fintype_card]

theorem suffix_graph_card (A : Causal F m n) :
    Nat.card (Prod.snd '' graphCode A) = Fintype.card F ^ (n + crossRank A) := by
  rw [Nat.card_congr (suffixEquiv A), Nat.card_prod, Nat.card_fun,
    Module.natCard_eq_pow_finrank (K := F) (V := LinearMap.range A.cross), pow_add]
  simp [Nat.card_eq_fintype_card, crossRank]

/-- State count in the quotient formula of ATG Appendix A. -/
def cutStates (A : Causal F m n) :=
  Nat.card (Prod.fst '' graphCode A) * Nat.card (Prod.snd '' graphCode A) /
    Nat.card (graphCode A)

theorem graph_cut_states (A : Causal F m n) :
    cutStates A = Fintype.card F ^ crossRank A := by
  rw [cutStates, prefix_graph_card, suffix_graph_card, graph_card, ← pow_add, ← add_assoc,
    pow_add _ (m + n), Nat.mul_comm, Nat.mul_div_cancel _ (by positivity)]

theorem graph_cut_bits (A : Causal F m n) :
    bits (cutStates A) = (crossRank A : ℝ) * bits (Fintype.card F) := by
  rw [graph_cut_states, Nat.cast_pow, bits, Real.log_pow, bits, mul_div_assoc]

/-- Equation (2), given the unit-line evaluation on these splits of the map. -/
theorem prefix_price {N : ℕ} (A : ∀ j, Causal F j (N - j)) {w : ℝ}
    (line_cut : w = ∑ j ∈ Ico 1 N, bits (cutStates (A j))) :
    w = bits (Fintype.card F) * ↑(∑ j ∈ Ico 1 N, crossRank (A j)) := by
  rw [line_cut, Nat.cast_sum, mul_comm, sum_mul]
  exact sum_congr rfl fun j _ => graph_cut_bits (A j)

end Codes

section Scan

variable {F : Type*} [Field F] {m n : ℕ}

/-- At a cut after m tokens, suffix row u has absolute index m+u. -/
def scanBlock (m n : ℕ) (ρ gain : F) : Matrix (Fin n) (Fin m) F :=
  Matrix.of fun u i => ρ ^ (m + u.val - i.val) * gain

theorem scan_factorization (m n : ℕ) (ρ gain : F) :
    scanBlock m n ρ gain = Matrix.vecMulVec
      (fun u : Fin n => ρ ^ (u.val + 1) * gain) (fun i : Fin m => ρ ^ (m - (i.val + 1))) := by
  ext u i
  simp only [scanBlock, Matrix.of_apply, Matrix.vecMulVec_apply]
  rw [show m + u.val - i.val = u.val + 1 + (m - (i.val + 1)) by omega, pow_add]
  ring

theorem scan_rank_one (hm : 0 < m) (hn : 0 < n) {ρ gain : F} (hr : ρ ≠ 0) (hg : gain ≠ 0) :
    (scanBlock m n ρ gain).rank = 1 := by
  apply le_antisymm
  · rw [scan_factorization]
    exact Matrix.rank_vecMulVec_le _ _
  · by_contra! h
    have hz : (scanBlock m n ρ gain).rank = 0 := by omega
    rw [Matrix.rank, Submodule.finrank_eq_zero, LinearMap.range_eq_bot,
      ← Matrix.toLin'_apply'] at hz
    have h0 := Matrix.toLin'.injective (hz.trans (map_zero Matrix.toLin').symm)
    have e := congrArg (fun B : Matrix (Fin n) (Fin m) F => B ⟨0, hn⟩ ⟨0, hm⟩) h0
    exact (mul_ne_zero (pow_ne_zero _ hr) hg) e

/-- The maximal rectangular rank profile summed over all internal cuts. -/
theorem full_rank_sum (N : ℕ) :
    ∑ j ∈ Ico 1 N, min j (N - j) = N ^ 2 / 4 := by
  induction N using Nat.twoStepInduction with
  | zero => simp
  | one => simp
  | more n ih _ =>
    have shift := sum_Ico_add' (fun j => min j (n + 2 - j)) 0 (n + 1) 1
    rw [zero_add, Nat.Ico_zero_eq_range] at shift
    rw [← shift]
    have term (i : ℕ) (hi : i ∈ range (n + 1)) :
        min (i + 1) (n + 2 - (i + 1)) = min i (n - i) + 1 := by
      simp only [mem_range] at hi
      omega
    rw [sum_congr rfl term, sum_add_distrib, sum_const, card_range, smul_eq_mul, mul_one,
      sum_range_succ]
    have h : ∑ i ∈ range n, min i (n - i) = n ^ 2 / 4 := by
      cases n with
      | zero => simp
      | succ k =>
        rw [← sum_range_add_sum_Ico _ (Nat.succ_pos k), ih]
        simp
    rw [h, show (n + 2) ^ 2 = n ^ 2 + 4 * (n + 1) by ring]
    omega

end Scan

section Controller

variable {V : Type*} [DecidableEq V] (x : ℕ → V) {N t r : ℕ}

/-- Table entry for token a immediately before position t. -/
def lastSeen (a : V) : ℕ → Option ℕ
  | 0 => none
  | t + 1 => if x t = a then some t else lastSeen a t

theorem lastSeen_spec (a : V) :
    lastSeen x a t = some r ↔ r < t ∧ x r = a ∧ ∀ u, r < u → u < t → x u ≠ a := by
  induction t with
  | zero => simp [lastSeen]
  | succ t ih =>
    rw [lastSeen]
    split
    next h =>
      rw [Option.some.injEq]
      constructor
      · rintro rfl
        exact ⟨by omega, h, fun u hu hv => by omega⟩
      · rintro ⟨hr, _, hn⟩
        by_contra he
        exact hn t (by omega) (by omega) h
    next h =>
      rw [ih]
      constructor
      · rintro ⟨hr, he, hn⟩
        refine ⟨by omega, he, fun u hu hv => ?_⟩
        by_cases e : u = t
        · exact e ▸ h
        · exact hn u hu (by omega)
      · rintro ⟨hr, he, hn⟩
        have : r ≠ t := fun e => h (e ▸ he)
        exact ⟨by omega, he, fun u hu hv => hn u hu (by omega)⟩

/-- A miss is encoded by t itself and is never routed. -/
def source (t : ℕ) : ℕ :=
  match lastSeen x (x t) t with
  | some r => if r + 1 < t then r + 1 else t
  | none => t

/-- Set of positions in `[0, N)` that trigger a strictly causal induction route. -/
def hits (N : ℕ) := (range N).filter fun t => source x t ≠ t

/-- Exact recovery of the earlier successor, including the exclusion of adjacent repeats. -/
theorem source_spec :
    source x t = r + 1 ∧ source x t ≠ t ↔
      r + 1 < t ∧ x r = x t ∧ ∀ u, r < u → u < t → x u ≠ x t := by
  constructor
  · unfold source
    split
    next s e =>
      split
      next h =>
        rintro ⟨he, _⟩
        obtain rfl := Nat.succ.inj he
        exact ⟨h, ((lastSeen_spec x _).mp e).2⟩
      next => simp
    next => simp
  · rintro ⟨hr, he, hn⟩
    rw [source, (lastSeen_spec x (x t)).mpr ⟨show r < t by omega, he, hn⟩]
    simp [hr, hr.ne]

private theorem hit_witness (ht : t ∈ hits x N) :
    ∃ r, source x t = r + 1 ∧ r + 1 < t ∧ x r = x t ∧ ∀ u, r < u → u < t → x u ≠ x t := by
  have h := (mem_filter.mp ht).2
  have hp : 0 < source x t := by
    unfold source at h ⊢
    cases he : lastSeen x (x t) t <;> simp [he] at h ⊢
    split <;> omega
  obtain ⟨r, hr⟩ := Nat.exists_eq_succ_of_ne_zero hp.ne'
  exact ⟨r, hr, (source_spec x).mp ⟨hr, h⟩⟩

theorem source_strict (ht : t ∈ hits x N) : source x t < t := by
  obtain ⟨_, he, h, _⟩ := hit_witness x ht
  exact he.trans_lt h

/-- Two hits of the same ID have disjoint intervals, in temporal order. -/
private theorem intervals_ordered {u : ℕ} (hu : u ∈ hits x N) (ht : t < u) (he : x t = x u) :
    t < source x u := by
  obtain ⟨r, hr, _, _, hn⟩ := hit_witness x hu
  by_contra! h
  exact hn t (by omega) ht he

theorem source_injective (N : ℕ) : Set.InjOn (source x) ↑(hits x N) := by
  intro t ht u hu he
  obtain ⟨r, er, hr, xr, _⟩ := hit_witness x ht
  obtain ⟨s, es, hs, xs, _⟩ := hit_witness x hu
  have e : r = s := by omega
  have hx := xr.symm.trans ((congrArg x e).trans xs)
  rcases lt_trichotomy t u with h | h | h
  · have := intervals_ordered x hu h hx
    omega
  · exact h
  · have := intervals_ordered x ht h hx.symm
    omega

/-- Set of routed hits in `[0, N)` whose source-to-target arc crosses cut `j`. -/
def crossing (N j : ℕ) := (hits x N).filter fun t => source x t < j ∧ j ≤ t

/-- Total routed wire span summed over all induction hits in `[0, N)`. -/
def distance (N : ℕ) := ∑ t ∈ hits x N, (t - source x t)

/-- Count incidences between routes and internal cuts in either order. -/
theorem crossing_sum (N : ℕ) :
    ∑ j ∈ Ico 1 N, (crossing x N j).card = distance x N := by
  unfold crossing distance
  simp_rw [card_filter]
  rw [sum_comm]
  refine sum_congr rfl fun t ht => ?_
  have htN := mem_range.mp (mem_filter.mp ht).1
  have cuts : (Ico 1 N).filter (fun j => source x t < j ∧ j ≤ t) =
      Ico (source x t + 1) (t + 1) := by
    ext j
    simp only [mem_filter, mem_Ico]
    omega
  rw [← card_filter, cuts, Nat.card_Ico]
  omega

/-- At each cut there is at most one open interval of each token. -/
theorem vocabulary_bound [Fintype V] (N : ℕ) :
    distance x N ≤ Fintype.card V * (N - 1) := by
  rw [← crossing_sum, mul_comm, ← Nat.card_Ico, ← smul_eq_mul]
  apply sum_le_card_nsmul
  intro j _
  rw [← card_univ]
  apply card_le_card_of_injOn x (fun _ _ => mem_univ _)
  intro t ht u hu he
  obtain ⟨ht, h1, h2⟩ := mem_filter.mp ht
  obtain ⟨hu, h3, h4⟩ := mem_filter.mp hu
  rcases lt_trichotomy t u with h | h | h
  · have := intervals_ordered x hu h he
    omega
  · exact h
  · have := intervals_ordered x ht h he.symm
    omega

/-- Equation (3) for s scan lanes and c independent coordinates per routed record. -/
theorem service_wire_price (N s c : ℕ) (q : ℝ) :
    (∑ j ∈ Ico 1 N, bits q * ↑(s + c * (crossing x N j).card)) =
      bits q * ↑(s * (N - 1) + c * distance x N) := by
  rw [← mul_sum, ← Nat.cast_sum, sum_add_distrib, ← mul_sum, crossing_sum, sum_const,
    Nat.card_Ico, smul_eq_mul, Nat.mul_comm (N - 1)]

/-- The cycle starts with J misses. Each remaining route has length J−1. -/
theorem cycle_distance (N J : ℕ) (hJ : 2 ≤ J) :
    distance (fun i => i % J) N = (N - J) * (J - 1) := by
  let y := fun i => i % J
  have gap {u t : ℕ} (hu : u < t) (he : y u = y t) : J ≤ t - u :=
    Nat.le_of_dvd (by omega) ((Nat.modEq_iff_dvd' hu.le).mp he)
  have step (t : ℕ) (ht : J ≤ t) : source y t = t - J + 1 ∧ source y t ≠ t := by
    apply (source_spec y).mpr
    refine ⟨by omega, ?_, fun u hu hut e => ?_⟩
    · exact (Nat.modEq_iff_dvd' (Nat.sub_le t J)).mpr (by rw [Nat.sub_sub_self ht])
    · have := gap hut e
      omega
  have hh : hits y N = Ico J N := by
    ext t
    constructor
    · intro h
      obtain ⟨r, _, hr, he, _⟩ := hit_witness y h
      have := gap (by omega : r < t) he
      exact mem_Ico.mpr ⟨by omega, mem_range.mp (mem_filter.mp h).1⟩
    · intro h
      exact mem_filter.mpr ⟨mem_range.mpr (mem_Ico.mp h).2, (step t (mem_Ico.mp h).1).2⟩
  change distance y N = _
  rw [distance, hh]
  calc
    _ = ∑ _t ∈ Ico J N, (J - 1) := by
      refine sum_congr rfl fun t ht => ?_
      have h := (mem_Ico.mp ht).1
      rw [(step t h).1]
      omega
    _ = _ := by rw [sum_const, Nat.card_Ico, smul_eq_mul]

end Controller

section Layers

/-- A causal Jacobian with the upper-right zero block implicit. -/
structure Layer (m n : ℕ) where
  /-- Prefix-to-prefix block of the layer Jacobian. -/
  left : Matrix (Fin m) (Fin m) ℝ
  /-- Prefix-to-suffix bridge block of the layer Jacobian. -/
  bridge : Matrix (Fin n) (Fin m) ℝ
  /-- Suffix-to-suffix block of the layer Jacobian. -/
  right : Matrix (Fin n) (Fin n) ℝ

variable {m n : ℕ}

/-- Full block-lower-triangular matrix representation of a causal layer. -/
def Layer.matrix (A : Layer m n) := Matrix.fromBlocks A.left 0 A.bridge A.right

/-- Causal composition of layer `B` after layer `A`. -/
def Layer.after (B A : Layer m n) : Layer m n :=
  ⟨B.left * A.left, B.bridge * A.left + B.right * A.bridge, B.right * A.right⟩

private theorem rank_sum_le (X Y : Matrix (Fin n) (Fin m) ℝ) :
    (X + Y).rank ≤ X.rank + Y.rank := by
  have h := Submodule.finrank_mono (LinearMap.range_add_le X.mulVecLin Y.mulVecLin)
  rw [Matrix.rank, Matrix.mulVecLin_add]
  exact h.trans ((Nat.le_add_right _ _).trans_eq
    (Submodule.finrank_sup_add_finrank_inf_eq (LinearMap.range X.mulVecLin)
      (LinearMap.range Y.mulVecLin)))

theorem causal_composition (B A : Layer m n) :
    (B.after A).matrix = B.matrix * A.matrix ∧
      (B.after A).bridge.rank ≤ B.bridge.rank + A.bridge.rank := by
  constructor
  · simp [Layer.matrix, Layer.after, Matrix.fromBlocks_multiply]
  · exact (rank_sum_le _ _).trans (Nat.add_le_add (Matrix.rank_mul_le_left _ _)
      (Matrix.rank_mul_le_right _ _))

/-- List order is matrix product order, with the outermost layer first. -/
def stack : List (Layer m n) → Layer m n
  | [] => ⟨1, 0, 1⟩
  | B :: As => B.after (stack As)

theorem stack_rank_sum (As : List (Layer m n)) :
    (stack As).matrix = (As.map Layer.matrix).prod ∧
      (stack As).bridge.rank ≤ (As.map fun A => A.bridge.rank).sum := by
  induction As with
  | nil => simp [stack, Layer.matrix, Matrix.fromBlocks_one]
  | cons B As ih =>
    obtain ⟨he, hr⟩ := causal_composition B (stack As)
    rw [stack, List.map_cons, List.prod_cons, List.map_cons, List.sum_cons]
    exact ⟨he.trans (congrArg (B.matrix * ·) ih.1), hr.trans (Nat.add_le_add_left ih.2 _)⟩

theorem depth_bound (As : List (Layer m n)) {R r : ℕ} (hr : 0 < r)
    (hl : ∀ A ∈ As, A.bridge.rank ≤ r) (ht : R ≤ (stack As).bridge.rank) :
    (stack As).bridge.rank ≤ As.length * r ∧ R ⌈/⌉ r ≤ As.length := by
  have h : (stack As).bridge.rank ≤ As.length * r := by
    refine (stack_rank_sum As).2.trans ?_
    have hs := List.sum_le_length_nsmul (As.map fun A => A.bridge.rank) r (by
      intro v hv
      obtain ⟨A, ha, rfl⟩ := List.mem_map.mp hv
      exact hl A ha)
    simpa only [List.length_map, smul_eq_mul] using hs
  exact ⟨h, (ceilDiv_le_iff_le_mul hr).mpr ((ht.trans h).trans_eq (Nat.mul_comm _ _))⟩

end Layers

section Binding

/-- A binary assignment is the set of keys whose payload is one. -/
abbrev Assignment (k : ℕ) := Finset (Fin k)

variable {k : ℕ} {β : Type*}

/-- Permuting payloads across the stored keys cannot change the prediction.
A queried key may be fixed externally. -/
def KeyBlind (g : Assignment k → β) : Prop :=
  ∀ x (p : Equiv.Perm (Fin k)), g (x.map p.toEmbedding) = g x

/-- Exact success probability under independent fair bits. -/
def accuracy [DecidableEq β] (truth g : Assignment k → β) : ℚ :=
  (∑ x, if truth x = g x then (1 : ℚ) else 0) / 2 ^ k

/-- Exact key-blind Bayes accuracy ceiling for a single queried binary payload among `k` keys. -/
def tokenBayes (k : ℕ) : ℚ :=
  (∑ j ∈ range (k + 1), (k.choose j : ℚ) * ↑(max j (k - j)) / k) / 2 ^ k

private theorem weight_exists (k j : ℕ) :
    ∃ x : Assignment k, x.card = min j k := by
  obtain ⟨x, _, hx⟩ := exists_subset_card_eq (s := (univ : Assignment k))
    (show min j k ≤ _ by simp)
  exact ⟨x, hx⟩

private def representative (k j : ℕ) := (weight_exists k j).choose

private theorem representative_card {j : ℕ} (hj : j ≤ k) :
    (representative k j).card = j :=
  (weight_exists k j).choose_spec.trans (min_eq_left hj)

private theorem by_weight [DecidableEq β] (truth g : Assignment k → β) (hg : KeyBlind g) :
    accuracy truth g =
      (∑ j ∈ range (k + 1), ∑ x ∈ powersetCard j (univ : Assignment k),
        if truth x = g (representative k j) then (1 : ℚ) else 0) / 2 ^ k := by
  unfold accuracy
  rw [← powerset_univ, sum_powerset, card_univ, Fintype.card_fin]
  congr 1
  refine sum_congr rfl fun j hj => sum_congr rfl fun x hx => ?_
  have he : x.card = (representative k j).card :=
    (mem_powersetCard.mp hx).2.trans (representative_card (Nat.le_of_lt_succ
      (mem_range.mp hj))).symm
  obtain ⟨p, hp⟩ := Equiv.Perm.exists_map_finset_eq x _ he
  rw [← hp, hg x p]

/-- Count the assignments in a weight class that agree with a fixed guess.
Erasing the queried key counts the zero payloads. The rest are ones. -/
private theorem token_class (i : Fin k) {j : ℕ} (hj : j ≤ k) (b : Bool) :
    (∑ x ∈ powersetCard j (univ : Assignment k),
      if decide (i ∈ x) = b then (1 : ℚ) else 0) =
      (k.choose j : ℚ) * ↑(if b then j else k - j) / k := by
  let W := powersetCard j (univ : Assignment k)
  have hk : 0 < k := Nat.zero_lt_of_lt i.isLt
  have hw : W.card = k.choose j := by simp [W, card_powersetCard]
  have miss : (W.filter (fun x => i ∉ x)).card * k = k.choose j * (k - j) := by
    have he : W.filter (fun x => i ∉ x) = powersetCard j (univ.erase i) := by
      ext x
      simp [W, mem_powersetCard, subset_erase, and_comm]
    rw [he, card_powersetCard, card_erase_of_mem (mem_univ i), card_univ, Fintype.card_fin]
    simpa only [Nat.sub_add_cancel hk] using Nat.choose_mul_succ_eq (k - 1) j
  have present : (W.filter (fun x => i ∈ x)).card * k = k.choose j * j := by
    have h := congrArg (· * k) (card_filter_add_card_filter_not (s := W) (fun x => i ∈ x))
    rw [Nat.add_mul, miss, hw] at h
    apply Nat.add_right_cancel (m := k.choose j * (k - j))
    rw [h, ← Nat.left_distrib, Nat.add_sub_of_le hj]
  apply (eq_div_iff (by positivity : (k : ℚ) ≠ 0)).mpr
  rw [sum_boole]
  cases b with
  | false =>
    simp only [decide_eq_false_iff_not, Bool.false_eq_true, ↓reduceIte]
    exact_mod_cast miss
  | true =>
    simp only [decide_eq_true_eq, ↓reduceIte]
    exact_mod_cast present

private theorem token_score (i : Fin k) (g : Assignment k → Bool) (hg : KeyBlind g) :
    accuracy (fun x => decide (i ∈ x)) g =
      (∑ j ∈ range (k + 1), (k.choose j : ℚ) *
        ↑(if g (representative k j) then j else k - j) / k) / 2 ^ k := by
  rw [by_weight _ _ hg]
  congr 1
  exact sum_congr rfl fun _ hj => token_class i (Nat.le_of_lt_succ (mem_range.mp hj)) _

/-- For every fixed query the majority decision attains the exact Bayes ceiling. -/
theorem key_blind_token (i : Fin k) :
    IsGreatest {p : ℚ | ∃ g : Assignment k → Bool, KeyBlind g ∧
      accuracy (fun x => decide (i ∈ x)) g = p} (tokenBayes k) := by
  let g := fun x : Assignment k => decide (k - x.card ≤ x.card)
  have hg : KeyBlind g := by intro x p; simp [g]
  constructor
  · refine ⟨g, hg, ?_⟩
    rw [token_score i g hg, tokenBayes]
    congr 1
    refine sum_congr rfl fun j hj => ?_
    simp only [g, representative_card (Nat.le_of_lt_succ (mem_range.mp hj)),
      decide_eq_true_eq]
    split
    next h => rw [max_eq_left h]
    next h => rw [max_eq_right (le_of_not_ge h)]
  · rintro _ ⟨f, hf, rfl⟩
    rw [token_score i f hf, tokenBayes]
    apply div_le_div_of_nonneg_right _ (by positivity)
    refine sum_le_sum fun j _ => div_le_div_of_nonneg_right
      (mul_le_mul_of_nonneg_left (Nat.cast_le.mpr ?_) (by positivity)) (by positivity)
    split
    · exact le_max_left _ _
    · exact le_max_right _ _

/-- One assignment can be recovered per orbit, and a representative realizes the bound. -/
theorem key_blind_sequence (k : ℕ) :
    IsGreatest {p : ℚ | ∃ g : Assignment k → Assignment k, KeyBlind g ∧
      accuracy id g = p} (((k : ℚ) + 1) / 2 ^ k) ∧
    (∑ j ∈ range (k + 1), (k.choose j : ℚ) / (2 ^ k * (k.choose j : ℚ))) =
      ((k : ℚ) + 1) / 2 ^ k := by
  have ones : (∑ _j ∈ range (k + 1), (1 : ℚ)) = (k : ℚ) + 1 := by simp
  constructor
  · constructor
    · let g := fun x : Assignment k => representative k x.card
      have hg : KeyBlind g := by intro x p; simp [g]
      refine ⟨g, hg, ?_⟩
      rw [by_weight _ _ hg, ← ones]
      congr 1
      refine sum_congr rfl fun j hj => ?_
      have hr := representative_card (Nat.le_of_lt_succ (mem_range.mp hj))
      have hm : representative k j ∈ powersetCard j univ :=
        mem_powersetCard.mpr ⟨subset_univ _, hr⟩
      simp [g, hr, hm]
    · rintro _ ⟨f, hf, rfl⟩
      rw [by_weight _ _ hf, ← ones]
      apply div_le_div_of_nonneg_right _ (by positivity)
      refine sum_le_sum fun j _ => ?_
      simp only [id_eq, sum_ite_eq']
      split <;> norm_num
  · rw [← ones, sum_div]
    refine sum_congr rfl fun j hj => ?_
    have hp := Nat.choose_pos (Nat.le_of_lt_succ (mem_range.mp hj))
    field_simp

theorem eight_key_accuracies :
    tokenBayes 8 = 163 / 256 ∧ ((8 : ℚ) + 1) / 2 ^ 8 = 9 / 256 := by
  norm_num [tokenBayes, sum_range_succ, Nat.choose, max_def]

end Binding

end

end MLResearch.ATGRecallCutSeparation
