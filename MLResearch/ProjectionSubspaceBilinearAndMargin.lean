/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Analysis.InnerProductSpace.Orthonormal
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.LinearAlgebra.Matrix.Rank

/-!
# Certified projection, bilinear compression and softmax margins

The FLOP model counts two operations per multiply-accumulate. Row and logit
certificates use real arithmetic. All finite softmax events use the same
visible row before and after perturbation.
-/

namespace MLResearch.ProjectionSubspaceBilinearAndMargin

open Finset Matrix
open scoped RealInnerProductSpace

noncomputable section

variable {ι κ μ ν : Type*}

/-! ## Certified prefill projection -/

/-- The residual certificate applies to reconstructed rows. Promotion returns the dense image. -/
theorem prefill_row_certificate {E F : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    [SeminormedAddCommGroup F] [NormedSpace ℝ F] (W : E →L[ℝ] F) (x cQ e : E)
    (C : ℝ) (he : e = x - cQ) (hC : ‖W e‖ ≤ C * ‖e‖) (promote : Bool) :
    ‖W x - W cQ‖ ≤ C * ‖e‖ ∧
      ‖W x - (if promote then W x else W cQ)‖ = if promote then 0 else ‖W e‖ := by
  rw [he, map_sub] at hC
  subst e
  refine ⟨hC, ?_⟩
  cases promote <;> simp [map_sub]

/-- Basis and coefficient cost of pivoted modified Gram–Schmidt. -/
def mgsFlops (B n r : ℝ) : ℝ := 2 * B * n + r * (6 * B * n + n + 1)

/-- Pack the basis and promoted rows together, then reconstruct accepted rows. -/
def prefillFlops (B m n r s : ℝ) : ℝ :=
  mgsFlops B n r + 2 * (r + s) * m * n + 2 * (B - s) * m * r

/-- Exact normalized break-even, including basis construction. -/
theorem priced_mgs_break_even {B m n : ℝ} (r s : ℝ) (hB : 0 < B) (hm : 0 < m) (hn : 0 < n) :
    prefillFlops B m n r s < 2 * B * m * n ↔
      mgsFlops B n r / (2 * B * m * n) + (r + s) / B + (1 - s / B) * (r / n) < 1 := by
  unfold prefillFlops
  field_simp

/-- Strict speedups for QFN QSA, GDN, output projection and standard GQA QKV, in order. -/
theorem prefill_flop_speedups :
    let faster := fun (m n factor : ℝ) => factor * prefillFlops 128 m n 8 4 < 2 * 128 * m * n
    faster 13952 2560 10 ∧ faster 16480 2560 10 ∧
      faster 2560 6144 (19 / 2) ∧ faster 6144 4096 10 := by
  norm_num [prefillFlops, mgsFlops]

/-- Projection onto the directions of an orthonormal family. -/
def basisProjection {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {r : ℕ} (q : Fin r → E) (x : E) : E := ∑ k, ⟪x, q k⟫ • q k

/-- Bessel's inequality prices the accepted orthonormal rows against the dimension of the
projection. At zero tolerance the basis and promoted rows exhaust a dense batch. -/
theorem isotropic_prefill_decode_obstruction {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] {B r s : ℕ} (x : Fin B → E) (q : Fin r → E)
    (hx : Orthonormal ℝ x) (hq : Orthonormal ℝ q) (accepted : Finset (Fin B))
    (hcount : accepted.card + s = B) {ε : ℝ}
    (hres : ∀ i ∈ accepted, ‖x i - basisProjection q (x i)‖ ≤ ε) :
    ((B : ℝ) - s) * (1 - ε ^ 2) ≤ r ∧ (ε = 0 → B ≤ r + s) := by
  let energy (i : Fin B) := ∑ k, ⟪x i, q k⟫ ^ 2
  have pyth (i) : ‖x i - basisProjection q (x i)‖ ^ 2 = 1 - energy i := by
    have normP : ‖basisProjection q (x i)‖ ^ 2 = energy i := by
      rw [← real_inner_self_eq_norm_sq]
      simpa [basisProjection, energy, sq] using
        hq.inner_sum (fun k => ⟪x i, q k⟫) (fun k => ⟪x i, q k⟫) univ
    have dotP : ⟪x i, basisProjection q (x i)⟫ = energy i := by
      simp [basisProjection, energy, inner_sum, real_inner_smul_right, sq]
    rw [norm_sub_sq_real, hx.norm_eq_one, dotP, normP]
    ring
  have bound : ∑ i ∈ accepted, energy i ≤ (r : ℝ) := by
    unfold energy
    rw [sum_comm]
    calc
      _ ≤ ∑ _k : Fin r, (1 : ℝ) := sum_le_sum fun k _ => by
        simpa [hq.norm_eq_one] using hx.sum_inner_products_le (s := accepted) (q k)
      _ = _ := by simp
  have hcard : (accepted.card : ℝ) + s = B := by exact_mod_cast hcount
  have h : ((B : ℝ) - s) * (1 - ε ^ 2) ≤ r := calc
    _ = ∑ _i ∈ accepted, (1 - ε ^ 2) := by simp; rw [← hcard]; ring
    _ ≤ ∑ i ∈ accepted, energy i := sum_le_sum fun i hi => by
      linarith [pyth i, pow_le_pow_left₀ (norm_nonneg _) (hres i hi) 2]
    _ ≤ _ := bound
  refine ⟨h, fun hz => ?_⟩
  rw [hz] at h
  exact_mod_cast (show (B : ℝ) ≤ r + s by linarith)

/-- Two rows can share a projected value precisely when their difference lies in the kernel. -/
theorem duplicate_row_kernel_iff [Fintype ν] (W : Matrix μ ν ℝ) (x y : ν → ℝ) :
    W *ᵥ x = W *ᵥ y ↔ W *ᵥ (x - y) = 0 := by
  rw [Matrix.mulVec_sub, sub_eq_zero]

/-! ## Coupled products and the whitened loss -/

/-- Squared Frobenius norm, expressed in real coordinates. -/
def frobeniusSq [Fintype μ] [Fintype ν] (A : Matrix μ ν ℝ) : ℝ := ∑ i, ∑ j, A i j ^ 2

/-- A two-channel diagonal operator. -/
def diagTwo (p q : ℝ) : Matrix (Fin 2) (Fin 2) ℝ := diagonal ![p, q]

private theorem diag_ranks : (diagTwo 2 0).rank = 1 ∧ (diagTwo 0 1).rank = 1 := by
  classical
  simp [diagTwo, rank_diagonal, Fintype.card_subtype, univ_fin2, filter_insert, filter_singleton]

/-- Independent leading components annihilate the whole signal. The coupled product itself
has rank one and squared Frobenius error zero. The squared relative independent error is one.
Taking the left factor as a transposed query map gives the same unrotated Q–K witness. -/
theorem coupled_bilinear_separation :
    let V := diagTwo 2 1
    let O := diagTwo 0 1
    let V₁ := diagTwo 2 0
    let O₁ := O
    O₁ * V₁ = 0 ∧ O * V = O ∧ O.rank = 1 ∧
      frobeniusSq (O * V - O₁ * V₁) / frobeniusSq (O * V) = 1 ∧
      frobeniusSq (O * V - O) = 0 := by
  dsimp only
  have hz : diagTwo 0 1 * diagTwo 2 0 = 0 := by
    ext i j
    fin_cases i <;> fin_cases j <;> norm_num [diagTwo, mul_apply, Fin.sum_univ_two, diagonal_apply]
  have he : diagTwo 0 1 * diagTwo 2 1 = diagTwo 0 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;> norm_num [diagTwo, mul_apply, Fin.sum_univ_two, diagonal_apply]
  exact ⟨hz, he, diag_ranks.2, by norm_num [he, hz, frobeniusSq, diagTwo, Fin.sum_univ_two,
    diagonal_apply], by simp [he, frobeniusSq]⟩

/-- Two identity value heads attending to different scalar values invalidate global folding. -/
theorem global_output_folding_counterexample {v₁ v₂ : ℝ} (hv : v₁ ≠ v₂) :
    (1 : ℝ) + (-1) = 0 ∧ 1 * v₁ + (-1) * v₂ ≠ 0 := by
  exact ⟨by norm_num, by simpa [sub_eq_add_neg] using sub_ne_zero.mpr hv⟩

/-- Projection-only crossovers for independent and group-shared factors, together with the
independent cache crossover. The QFN integer thresholds use 24 query heads and two KV heads. -/
theorem gqa_factor_crossovers {b H q g d r : ℝ} (hb : 0 < b) (hH : 0 < H)
    (hq : 0 < q) (hg : 0 ≤ g) (k : ℕ) :
    (2 * b * H * (2 * q * r) < 2 * b * H * (d * (q + g)) ↔ 2 * q * r < d * (q + g)) ∧
    (2 * b * H * (r * (q + g)) < 2 * b * H * (d * (q + g)) ↔ r < d) ∧
    (q * r > g * d ↔ r > g * d / q) ∧
    (2 * 24 * r < 256 * (24 + 2) ↔ r < 416 / 3) ∧
    (2 * 24 * r < 192 * (24 + 2) ↔ r < 104) ∧
    (2 * 24 * k < 256 * (24 + 2) ↔ k ≤ 138) ∧
    (2 * 24 * k < 192 * (24 + 2) ↔ k ≤ 103) ∧ (2 * 256 < 24 * k ↔ 22 ≤ k) := by
  have h : 0 < 2 * b * H := by positivity
  refine ⟨mul_lt_mul_iff_right₀ h, ?_, ?_, by constructor <;> intro h <;> linarith,
    by constructor <;> intro h <;> linarith, by omega, by omega, by omega⟩
  · rw [mul_lt_mul_iff_right₀ h, mul_lt_mul_iff_left₀ (add_pos_of_pos_of_nonneg hq hg)]
  · change g * d < q * r ↔ g * d / q < r
    rw [div_lt_iff₀ hq, mul_comm r q]

/-- The second-moment trace, the squared errors on the whitened basis columns, and the
squared Frobenius norm coincide. The covariance factor may be rectangular or singular. -/
theorem whitened_trace_frobenius [Fintype μ] [Fintype ν] [Fintype κ] [DecidableEq κ]
    (W What : Matrix μ ν ℝ) (L : Matrix ν κ ℝ) (cov : Matrix ν ν ℝ) (hcov : cov = L * Lᵀ) :
    let D := W - What
    (D * cov * Dᵀ).trace = frobeniusSq (D * L) ∧
      (∑ j, ∑ i, (D *ᵥ (L *ᵥ Pi.single j 1)) i ^ 2) = frobeniusSq (D * L) := by
  intro D
  constructor
  · rw [hcov, ← Matrix.mul_assoc D L, Matrix.mul_assoc, ← transpose_mul]
    change (∑ i, ∑ j, (D * L) i j * (D * L) i j) = _
    simp only [frobeniusSq, sq]
  · simp_rw [mulVec_mulVec, mulVec_single_one, col_apply]
    exact sum_comm

private theorem det_zero_of_rank_one (A : Matrix (Fin 2) (Fin 2) ℝ) (hr : A.rank ≤ 1) :
    A 0 0 * A 1 1 = A 0 1 * A 1 0 := by
  by_contra h
  have := rank_of_det_ne_zero (A := A) (by rwa [det_fin_two, sub_ne_zero])
  simp at this
  omega

/-- The smaller diagonal entry gives a lower bound for every rank-one approximation. -/
private theorem diagonal_loss_lower {p q a b c d : ℝ} (hq : 0 ≤ q) (hp : q ≤ p)
    (hdet : a * d = b * c) :
    q ^ 2 ≤ (p - a) ^ 2 + b ^ 2 + c ^ 2 + (q - d) ^ 2 := by
  by_cases hd : 0 ≤ d
  · nlinarith only [sq_nonneg (a + d - p), sq_nonneg (b - c),
      mul_nonneg (sub_nonneg.mpr hp) hd, hdet]
  · nlinarith only [sq_nonneg (p - a), sq_nonneg b, sq_nonneg c, sq_nonneg d,
      mul_nonpos_of_nonneg_of_nonpos hq (le_of_not_ge hd)]

/-- Unweighted rank-one SVD keeps the first channel, while the Mahalanobis optimum keeps
the second. The universal inequalities compare against every real rank-at-most-one matrix. -/
theorem whitened_rank_one_separation {t : ℝ} (ht : 2 < t) :
    let W := diagTwo 2 1
    let L := fun u => diagTwo 1 u
    let keep₁ := diagTwo 2 0
    let keep₂ := diagTwo 0 1
    let loss := fun u A => frobeniusSq ((W - A) * L u)
    keep₁.rank = 1 ∧ keep₂.rank = 1 ∧ frobeniusSq (W - keep₁) = 1 ∧
      loss t keep₁ = t ^ 2 ∧ loss t keep₂ = 4 ∧
      (∀ A, A.rank ≤ 1 → 1 ≤ frobeniusSq (W - A) ∧ 4 ≤ loss t A) ∧
      1 < t ^ 2 / 4 ∧ (t = 10000 → loss t keep₁ = 100000000 ∧ loss t keep₂ = 4) ∧
      (∀ factor : ℝ, ∃ T : ℝ, 2 < T ∧ ∀ u ≥ T, factor < loss u keep₁ / loss u keep₂) := by
  intro W L keep₁ keep₂ loss
  have expand (u : ℝ) (A : Matrix (Fin 2) (Fin 2) ℝ) :
      frobeniusSq (W - A) = (2 - A 0 0)^2 + (A 0 1)^2 + (A 1 0)^2 + (1 - A 1 1)^2 ∧
      loss u A = (u - A 1 1 * u)^2 + (A 1 0)^2 + (A 0 1 * u)^2 + (2 - A 0 0)^2 := by
    constructor <;> simp [loss, W, L, frobeniusSq, Fin.sum_univ_two, diagTwo, diagonal_apply,
      mul_apply] <;> ring
  have l₁ (u : ℝ) : loss u keep₁ = u^2 := by simp [(expand u _).2, keep₁, diagTwo]
  have l₂ (u : ℝ) : loss u keep₂ = 4 := by norm_num [(expand u _).2, keep₂, diagTwo, diagonal_apply]
  refine ⟨diag_ranks.1, diag_ranks.2, ?_, l₁ t, l₂ t, ?_, by nlinarith, ?_, ?_⟩
  · norm_num [(expand t _).1, keep₁, diagTwo, diagonal_apply]
  · intro A hA
    have hdet := det_zero_of_rank_one A hA
    rw [(expand t A).1, (expand t A).2]
    constructor
    · simpa using diagonal_loss_lower (by norm_num : (0 : ℝ) ≤ 1) (by norm_num : (1 : ℝ) ≤ 2) hdet
    · have h := diagonal_loss_lower (by norm_num : (0 : ℝ) ≤ 2) ht.le
            (show A 1 1 * t * A 0 0 = A 1 0 * (A 0 1 * t) by linear_combination t * hdet)
      linarith only [h]
  · intro h
    norm_num [l₁, l₂, h]
  · intro factor
    let T := 2 * (|factor| + 2)
    have hT : 2 < T := by dsimp [T]; linarith [abs_nonneg factor]
    refine ⟨T, hT, fun u hu => ?_⟩
    rw [l₁, l₂]
    have hs := pow_le_pow_left₀ (by linarith : 0 ≤ T) hu 2
    dsimp [T] at hs
    nlinarith [sq_nonneg |factor|, le_abs_self factor, abs_nonneg factor]

/-! ## The sharp event-mass law -/

/-- Largest possible increase of an event of coarse mass `a` under an odds multiplier `K`. -/
def marginBound (K a : ℝ) : ℝ := (K - 1) * a * (1 - a) / (1 + (K - 1) * a)

/-- Coarse event mass attaining the unrestricted peak. -/
def aStar (K : ℝ) : ℝ := 1 / (1 + √K)

private theorem margin_den {K a : ℝ} (hK : 1 ≤ K) (ha : 0 ≤ a) :
    0 < 1 + (K - 1) * a := by linarith [mul_nonneg (sub_nonneg.mpr hK) ha]

/-- Applying the endpoint odds multiplier and subtracting the initial mass. -/
theorem event_mass_shift_identity {K a : ℝ} (hK : 1 ≤ K) (ha : 0 ≤ a) :
    K * a / (1 - a + K * a) - a = marginBound K a := by
  rw [show 1 - a + K * a = 1 + (K - 1) * a by ring, marginBound, div_sub' (margin_den hK ha).ne']
  congr 1
  ring

private theorem peak_value {K : ℝ} (hK : 0 < K) :
    marginBound K (aStar K) = (√K - 1) / (√K + 1) := by
  have hs := Real.sq_sqrt hK.le
  have hspos := Real.sqrt_pos.mpr hK
  have hd : 1 + (K - 1) * (1 / (1 + √K)) = √K := by
    field_simp
    nlinarith only [hs]
  rw [marginBound, aStar, hd]
  field_simp
  linear_combination -(√K + (√K)^2) * hs

/-- The deficit from the unrestricted peak has the sign of a square. -/
theorem margin_bound_peak {K a : ℝ} (hK : 1 ≤ K) (ha : 0 ≤ a) :
    marginBound K a ≤ marginBound K (aStar K) := by
  have hK0 : 0 ≤ K := by linarith
  have hs : 1 ≤ √K := by simpa using Real.sqrt_le_sqrt hK
  rw [peak_value (by linarith : 0 < K), marginBound,
    div_le_div_iff₀ (margin_den hK ha) (by positivity)]
  rw [← Real.sq_sqrt hK0, Real.sqrt_sq (Real.sqrt_nonneg _)]
  nlinarith only [mul_nonneg (sub_nonneg.mpr hs) (sq_nonneg ((√K + 1) * a - 1))]

/-- With a two-sided logit budget the peak equals the hyperbolic tangent law. -/
theorem margin_peak_eq_tanh (γ : ℝ) :
    marginBound (Real.exp (2 * γ)) (aStar (Real.exp (2 * γ))) = Real.tanh (γ / 2) := by
  rw [peak_value (Real.exp_pos _), two_mul, Real.exp_add, ← sq, Real.sqrt_sq (Real.exp_pos γ).le,
    Real.tanh_eq]
  have hg : Real.exp γ = Real.exp (γ / 2) ^ 2 := by
    rw [sq, ← Real.exp_add]
    congr 1
    ring
  rw [hg, Real.exp_neg]
  field_simp

private theorem peak_balance {K : ℝ} (hK : 1 ≤ K) :
    aStar K + aStar K + (K - 1) * aStar K * aStar K = 1 := by
  have hs := Real.sq_sqrt (show 0 ≤ K by linarith)
  unfold aStar
  field_simp
  nlinarith only [hs]

/-- Monotonicity on the entire interval ending at the peak. -/
theorem margin_bound_monotone {K : ℝ} (hK : 1 ≤ K) :
    MonotoneOn (marginBound K) (Set.Icc 0 (aStar K)) := by
  intro a ha b hb hab
  have hk := sub_nonneg.mpr hK
  have h : a + b + (K - 1) * a * b ≤ aStar K + aStar K + (K - 1) * aStar K * aStar K := by
    gcongr <;> first | exact ha.1 | exact hb.1 | exact ha.2 | exact hb.2
                     | exact mul_nonneg hk (ha.1.trans ha.2)
  rw [peak_balance hK] at h
  unfold marginBound
  apply (div_le_div_iff₀ (margin_den hK ha.1) (margin_den hK hb.1)).2
  nlinarith only [mul_nonneg (mul_nonneg hk (sub_nonneg.mpr hab)) (sub_nonneg.mpr h)]

/-- Of two complementary masses, the smaller allows the greater increase. -/
theorem margin_bound_complement {K a : ℝ} (hK : 1 ≤ K) (ha : 0 ≤ a) (half : a ≤ 1 / 2) :
    marginBound K (1 - a) ≤ marginBound K a := by
  have hb : 0 ≤ 1 - a := by linarith
  unfold marginBound
  rw [sub_sub_cancel, mul_right_comm (K - 1) (1 - a) a]
  apply div_le_div_of_nonneg_left (mul_nonneg (mul_nonneg (sub_nonneg.mpr hK) ha) hb)
    (margin_den hK ha)
  gcongr
  linarith

/-- Closed form obtained by substituting tail odds `z`. -/
theorem margin_bound_tail_odds {K z : ℝ} (hK : 1 ≤ K) (hz : 0 ≤ z) :
    marginBound K (z / (1 + z)) = (K - 1) * z / ((1 + z) * (1 + K * z)) := by
  have hK0 : 0 ≤ K := by linarith
  have hd := margin_den hK (div_nonneg hz (by positivity : 0 ≤ 1 + z))
  unfold marginBound
  apply (div_eq_div_iff hd.ne' (by positivity)).2
  field_simp
  ring

/-- Unnormalized softmax weight of a finite event. -/
def eventWeight (z : ι → ℝ) (A : Finset ι) : ℝ := ∑ i ∈ A, Real.exp (z i)

/-- Softmax probability of an event in the full visible row. -/
def eventMass [Fintype ι] (z : ι → ℝ) (A : Finset ι) : ℝ := eventWeight z A / eventWeight z univ

private theorem weight_nn (z : ι → ℝ) (A : Finset ι) : 0 ≤ eventWeight z A :=
  sum_nonneg fun i _ => (Real.exp_pos (z i)).le

private theorem total_pos [Fintype ι] [Nonempty ι] (z : ι → ℝ) : 0 < eventWeight z univ :=
  sum_pos (fun i _ => Real.exp_pos (z i)) univ_nonempty

private theorem weight_split [Fintype ι] [DecidableEq ι] (z : ι → ℝ) (A : Finset ι) :
    eventWeight z A + eventWeight z Aᶜ = eventWeight z univ := sum_add_sum_compl ..

private theorem mass_mono [Fintype ι] (z : ι → ℝ) {A B : Finset ι} (h : A ⊆ B) :
    eventMass z A ≤ eventMass z B :=
  div_le_div_of_nonneg_right (sum_le_sum_of_subset_of_nonneg h (by intros; positivity))
    (weight_nn z univ)

private theorem odds_mono : MonotoneOn (fun z : ℝ => z / (1 + z)) (Set.Ici 0) := by
  intro x hx y hy h
  apply (div_le_div_iff₀ (by linarith [hx.out]) (by linarith [hy.out])).2
  linarith

/-- A winning logit separated by at least Δ bounds the total softmax mass of all other keys. -/
theorem top_one_softmax_tail [Fintype ι] [DecidableEq ι] (z : ι → ℝ) (w : ι) (Δ : ℝ)
    (hgap : ∀ i, i ≠ w → z i ≤ z w - Δ) :
    let Z := ((Fintype.card ι - 1 : ℕ) : ℝ) * Real.exp (-Δ)
    eventMass z {w}ᶜ ≤ Z / (1 + Z) := by
  intro Z
  let _ : Nonempty ι := ⟨w⟩
  have hw := Real.exp_pos (z w)
  have hZ : 0 ≤ Z := by dsimp [Z]; positivity
  have htail : eventWeight z {w}ᶜ ≤ Z * Real.exp (z w) := calc
    _ ≤ ∑ _i ∈ ({w} : Finset ι)ᶜ, Real.exp (z w - Δ) := sum_le_sum fun i hi =>
      Real.exp_le_exp.mpr (hgap i (by simpa using hi))
    _ = _ := by simp [Z, card_compl, sub_eq_add_neg, Real.exp_add]; ring
  have hs := weight_split z {w}
  have htotal : eventWeight z univ = Real.exp (z w) + eventWeight z {w}ᶜ := by
    simpa [eventWeight] using hs.symm
  apply (div_le_div_iff₀ (total_pos z) (by linarith : 0 < 1 + Z)).2
  rw [htotal]
  linarith only [htail]

private theorem fixed_event_bound [Fintype ι] [Nonempty ι]
    (z z' : ι → ℝ) (A : Finset ι) {γ : ℝ} (hγ : 0 ≤ γ) (h : ∀ i, |z' i - z i| ≤ γ) :
    eventMass z' A - eventMass z A ≤ marginBound (Real.exp (2 * γ)) (eventMass z A) := by
  classical
  let K := Real.exp (2 * γ)
  let a := eventMass z A
  have ha : 0 ≤ a := div_nonneg (weight_nn z A) (total_pos z).le
  have hK : 1 ≤ K := Real.one_le_exp (by linarith)
  have tilt (f g : ι → ℝ) (S : Finset ι) (hg : ∀ i, f i ≤ γ + g i) :
      eventWeight f S ≤ Real.exp γ * eventWeight g S := by
    unfold eventWeight
    rw [mul_sum]
    exact sum_le_sum fun i _ => (Real.exp_le_exp.mpr (hg i)).trans_eq (Real.exp_add ..)
  have cross : eventWeight z' A * eventWeight z Aᶜ ≤ K * eventWeight z A * eventWeight z' Aᶜ :=
    calc
      _ ≤ (Real.exp γ * eventWeight z A) * (Real.exp γ * eventWeight z' Aᶜ) :=
        mul_le_mul (tilt z' z A fun i => by linarith [(abs_le.mp (h i)).2])
          (tilt z z' Aᶜ fun i => by linarith [(abs_le.mp (h i)).1]) (weight_nn ..)
          (mul_nonneg (Real.exp_pos _).le (weight_nn ..))
      _ = _ := by dsimp [K]; rw [two_mul, Real.exp_add]; ring
  have hsplit := weight_split z A
  have hsplit' := weight_split z' A
  have haeq : a * eventWeight z univ = eventWeight z A := div_mul_cancel₀ _ (total_pos z).ne'
  have ho : eventWeight z' A * (1 - a) ≤ K * a * eventWeight z' Aᶜ := by
    apply (mul_le_mul_iff_left₀ (total_pos z)).1
    calc
      _ = eventWeight z' A * eventWeight z Aᶜ := by
        linear_combination -eventWeight z' A * (haeq + hsplit)
      _ ≤ _ := cross
      _ = _ := by linear_combination -(K * eventWeight z' Aᶜ) * haeq
  change eventMass z' A - a ≤ marginBound K a
  rw [← event_mass_shift_identity hK ha]
  apply sub_le_sub_right
  apply (div_le_div_iff₀ (total_pos z') (by linarith [margin_den hK ha] : 0 < 1 - a + K * a)).2
  rw [← hsplit']
  linarith only [ho]

/-- For every event, independent bounded logit perturbations obey the capped top-one law.
An event missing the winner, or the complement of an event containing it, fits in the tail. -/
theorem top_one_event_certificate [Fintype ι] (z z' : ι → ℝ) (A : Finset ι)
    (w : ι) (Δ γ : ℝ) (hγ : 0 ≤ γ) (hgap : ∀ i, i ≠ w → z i ≤ z w - Δ)
    (hpert : ∀ i, |z' i - z i| ≤ γ) :
    let Z := ((Fintype.card ι - 1 : ℕ) : ℝ) * Real.exp (-Δ)
    let K := Real.exp (2 * γ)
    eventMass z' A - eventMass z A ≤ marginBound K (min (Z / (1 + Z)) (aStar K)) := by
  classical
  intro Z K
  let _ : Nonempty ι := ⟨w⟩
  let a := eventMass z A
  let t := Z / (1 + Z)
  have hK : 1 ≤ K := Real.one_le_exp (by linarith)
  have ha : 0 ≤ a := div_nonneg (weight_nn ..) (total_pos z).le
  have hc : eventMass z Aᶜ = 1 - a := by
    change _ / _ = 1 - _ / _
    field_simp [(total_pos z).ne']
    linarith only [weight_split z A]
  have hac : 0 ≤ 1 - a := hc ▸ div_nonneg (weight_nn ..) (total_pos z).le
  have htail := top_one_softmax_tail z w Δ hgap
  have hmin : min a (1 - a) ≤ t := by
    by_cases hw : w ∈ A
    · exact (min_le_right ..).trans ((hc ▸ mass_mono z (subset_compl_singleton.mpr
        (show w ∉ Aᶜ by simpa using hw))).trans htail)
    · exact (min_le_left ..).trans ((mass_mono z (subset_compl_singleton.mpr hw)).trans htail)
  refine (fixed_event_bound z z' A hγ hpert).trans ?_
  by_cases h : t ≤ aStar K
  · rw [min_eq_left h]
    have small : marginBound K a ≤ marginBound K (min a (1 - a)) := by
      rcases le_total a (1 - a) with h | h
      · rw [min_eq_left h]
      · rw [min_eq_right h]
        simpa using margin_bound_complement hK hac (by linarith : 1 - a ≤ 1 / 2)
    exact small.trans (margin_bound_monotone hK
      ⟨le_min ha hac, hmin.trans h⟩ ⟨(le_min ha hac).trans hmin, h⟩ hmin)
  · rw [min_eq_right (le_of_not_ge h)]
    exact margin_bound_peak hK ha

/-- A winning logit on `none` and a common loser logit on the other `m` keys. -/
def equalMarginLogits (m : ℕ) (winner loser : ℝ) : Option (Fin m) → ℝ :=
  Option.elim' winner (fun _ => loser)

private theorem equal_margin_mass (m : ℕ) (w l : ℝ) :
    eventMass (equalMarginLogits m w l) {none}ᶜ =
      (m * Real.exp l) / (Real.exp w + m * Real.exp l) := by
  have hs := weight_split (equalMarginLogits m w l) {none}
  have htot : eventWeight (equalMarginLogits m w l) univ = Real.exp w + m * Real.exp l := by
    simp [eventWeight, Fintype.sum_option, equalMarginLogits]
  have hw : eventWeight (equalMarginLogits m w l) {none} = Real.exp w := by
    simp [eventWeight, equalMarginLogits]
  unfold eventMass
  rw [hw, htot] at hs
  rw [htot, show eventWeight (equalMarginLogits m w l) {none}ᶜ = m * Real.exp l by linarith]

/-- One winner and `m` equal losers attain the capped bound for every gap lower bound.
When the tail cap is active, the constructed logits have exactly the specified gap. -/
theorem top_one_margin_attained (m : ℕ) (hm : 0 < m) (Δ γ : ℝ) (hγ : 0 ≤ γ) :
    let Z := (m : ℝ) * Real.exp (-Δ)
    let K := Real.exp (2 * γ)
    ∃ l : ℝ, l ≤ -Δ ∧ (Z / (1 + Z) ≤ aStar K → l = -Δ) ∧
      let z := equalMarginLogits m 0 l
      let z' := equalMarginLogits m (-γ) (l + γ)
      (∀ i, |z' i - z i| = γ) ∧
        eventMass z' {none}ᶜ - eventMass z {none}ᶜ = marginBound K (min (Z / (1 + Z)) (aStar K)) := by
  intro Z K
  have hm' : 0 < (m : ℝ) := by exact_mod_cast hm
  have hZ : 0 < Z := mul_pos hm' (Real.exp_pos _)
  let v := Real.exp (-γ)
  have hv : 0 < v := Real.exp_pos _
  let x := min Z v
  have hx : 0 < x := lt_min hZ hv
  have hK : 1 ≤ K := Real.one_le_exp (by linarith)
  have hKv : K = Real.exp γ * Real.exp γ := by simp [K, two_mul, Real.exp_add]
  have peak : v / (1 + v) = aStar K := by
    rw [aStar, hKv, ← sq, Real.sqrt_sq (Real.exp_pos γ).le]
    dsimp [v]
    rw [Real.exp_neg]
    field_simp
    ring
  have hcap : x / (1 + x) = min (Z / (1 + Z)) (aStar K) := by
    rw [← peak]
    rcases le_total Z v with h | h
    · rw [min_eq_left (odds_mono hZ.le hv.le h)]
      simp [x, min_eq_left h]
    · rw [min_eq_right (odds_mono hv.le hZ.le h)]
      simp [x, min_eq_right h]
  let l := Real.log (x / m)
  have hexp : Real.exp l = x / m := Real.exp_log (div_pos hx hm')
  have hex : (m : ℝ) * Real.exp l = x := by rw [hexp]; field_simp
  refine ⟨l, Real.exp_le_exp.mp ?_, ?_, ?_, ?_⟩
  · rw [hexp, div_le_iff₀ hm', mul_comm]
    exact min_le_left .. 
  · intro h
    rw [← peak, div_le_div_iff₀ (by positivity) (by positivity)] at h
    have hle : Z ≤ v := by linarith
    apply Real.exp_injective
    rw [hexp, div_eq_iff hm'.ne', show x = Z from min_eq_left hle]
    exact mul_comm ..
  · rintro (_ | i) <;> simp [equalMarginLogits, abs_of_nonneg hγ]
  · simp only [equal_margin_mass, Real.exp_zero, Real.exp_add, ← mul_assoc, hex]
    rw [← hcap, margin_bound_tail_odds hK hx.le, hKv, Real.exp_neg]
    have hg := Real.exp_pos γ
    have hd : 0 < (Real.exp γ)⁻¹ + x * Real.exp γ := by positivity
    have hd' : 0 < 1 + Real.exp γ * Real.exp γ * x := by positivity
    field_simp
    ring

open scoped Topology in
/-- Two tied active logits shift mass internally under opposite perturbations by a strictly
positive amount. With a third logit at negative M, the shift converges to the same value. -/
theorem top_two_internal_shift {γ : ℝ} (hγ : 0 < γ) :
    let z : Fin 2 → ℝ := ![0, 0]
    let z' : Fin 2 → ℝ := ![γ, -γ]
    eventMass z {0} = 1 / 2 ∧
      eventMass z' {0} = Real.exp γ / (Real.exp γ + Real.exp (-γ)) ∧
      eventMass z' {0} - eventMass z {0} = (1 / 2) * Real.tanh γ ∧ 0 < (1 / 2) * Real.tanh γ ∧
      Filter.Tendsto (fun M : ℝ => eventMass (![γ, -γ, -M] : Fin 3 → ℝ) {0} -
        eventMass (![0, 0, -M] : Fin 3 → ℝ) {0}) Filter.atTop (𝓝 ((1 / 2) * Real.tanh γ)) := by
  intro z z'
  have h₀ : eventMass z {0} = 1 / 2 := by
    norm_num [eventMass, eventWeight, z, Fin.sum_univ_two]
  have h₁ : eventMass z' {0} = Real.exp γ / (Real.exp γ + Real.exp (-γ)) := by
    simp [eventMass, eventWeight, z', Fin.sum_univ_two]
  have hshift : eventMass z' {0} - eventMass z {0} = (1 / 2) * Real.tanh γ := by
    rw [h₀, h₁, Real.tanh_eq]
    field_simp
    ring
  refine ⟨h₀, h₁, hshift, ?_, ?_⟩
  · rw [Real.tanh_eq]
    exact mul_pos (by norm_num) (div_pos (sub_pos.mpr (Real.exp_lt_exp.mpr (by linarith))) (by positivity))
  · have drop (s t : ℝ) :
        Filter.Tendsto (fun M : ℝ => eventMass (![s, t, -M] : Fin 3 → ℝ) {0})
          Filter.atTop (𝓝 (Real.exp s / (Real.exp s + Real.exp t))) := by
      have h := Filter.Tendsto.div (tendsto_const_nhds (x := Real.exp s))
        ((tendsto_const_nhds (x := Real.exp s + Real.exp t)).add
          Real.tendsto_exp_neg_atTop_nhds_zero) (by positivity)
      change Filter.Tendsto (fun M : ℝ => Real.exp s /
        ((Real.exp s + Real.exp t) + Real.exp (-M))) _ _ at h
      simpa [eventMass, eventWeight, Fin.sum_univ_succ, add_assoc] using h
    have h := (drop γ (-γ)).sub (drop 0 0)
    rw [← hshift, h₁, h₀]
    simpa [one_add_one_eq_two] using h

/-! ## Prepared queries and index selection -/

/-- The stabilized radial normalization has Lipschitz factor at most the reciprocal
of the smaller augmented radius. The identity in the proof retains the radial slack. -/
private theorem radial_error {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (x y : E) {c a b R : ℝ} (hc : 0 ≤ c) (hR : 0 < R) (hRa : R ≤ a) (hRb : R ≤ b)
    (ha : a ^ 2 = ‖x‖ ^ 2 + c) (hb : b ^ 2 = ‖y‖ ^ 2 + c) :
    ‖a⁻¹ • x - b⁻¹ • y‖ ≤ ‖x - y‖ / R := by
  have ha0 := hR.trans_le hRa
  have hb0 := hR.trans_le hRb
  have hid : ‖a⁻¹ • x - b⁻¹ • y‖ ^ 2 * (a*b) + (a-b)^2 * (1 + c/(a*b)) = ‖x-y‖^2 := by
    simp only [norm_sub_sq_real, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr ha0),
      abs_of_pos (inv_pos.mpr hb0), mul_pow, real_inner_smul_left, real_inner_smul_right]
    rw [show ‖x‖ ^ 2 = a^2 - c by linarith, show ‖y‖ ^ 2 = b^2 - c by linarith]
    field_simp
    ring
  have hprod : R * R ≤ a * b := mul_le_mul hRa hRb hR.le ha0.le
  have hr := mul_le_mul_of_nonneg_left hprod (sq_nonneg ‖a⁻¹ • x - b⁻¹ • y‖)
  apply (le_div_iff₀ hR).2
  nlinarith only [hr, hid, mul_nonneg (sq_nonneg (a-b)) (show 0 ≤ 1 + c/(a*b) by positivity),
    norm_nonneg (x-y), mul_nonneg (norm_nonneg (a⁻¹ • x - b⁻¹ • y)) hR.le]

/-- RMS normalization with a gain operator. A diagonal gain has operator norm equal to
its largest absolute gain. An orthogonal preparation can be included in the operator. -/
def preparedQuery {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup F]
    [NormedSpace ℝ F] (gain : E →L[ℝ] F) (d : ℕ) (ε : ℝ) (x : E) : F :=
  √(d : ℝ) • gain ((√(‖x‖ ^ 2 + d * ε))⁻¹ • x)

/-- A raw query ball bounds the prepared query error and each scaled dot against an exact key. -/
theorem prepared_rmsnorm_radius {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F] (gain : E →L[ℝ] F) (x z : E) (key : F)
    {d : ℕ} (hd : 0 < d) {ε η : ℝ} (he : 0 < ε) (herr : ‖x - z‖ ≤ η) :
    let R := √((max (‖z‖ - η) 0) ^ 2 + d * ε)
    let radius := ‖gain‖ * √(d : ℝ) * η / R
    let q := preparedQuery gain d ε
    ‖q x - q z‖ ≤ radius ∧
      |⟪q x, key⟫ / √(d : ℝ) - ⟪q z, key⟫ / √(d : ℝ)| ≤ radius * ‖key‖ / √(d : ℝ) := by
  intro R radius q
  have hd' : 0 < (d : ℝ) := by exact_mod_cast hd
  have hη := (norm_nonneg _).trans herr
  have hR : 0 < R := Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (sq_nonneg _) (mul_pos hd' he))
  have hl : max (‖z‖ - η) 0 ≤ ‖x‖ := by
    apply max_le _ (norm_nonneg x)
    linarith [norm_sub_norm_le z x, norm_sub_rev z x]
  have hz : max (‖z‖ - η) 0 ≤ ‖z‖ := max_le (by linarith) (norm_nonneg _)
  let rad (v : E) := √(‖v‖^2 + d * ε)
  have low (v : E) (hv : max (‖z‖ - η) 0 ≤ ‖v‖) : R ≤ rad v :=
    Real.sqrt_le_sqrt (add_le_add_left (pow_le_pow_left₀ (le_max_right ..) hv 2) _)
  have hsq (v : E) : rad v ^ 2 = ‖v‖ ^ 2 + d * ε := Real.sq_sqrt (by positivity)
  have hrad := radial_error x z (mul_pos hd' he).le hR (low x hl) (low z hz) (hsq x) (hsq z)
  have hq : ‖q x - q z‖ ≤ radius := calc
    _ = √(d : ℝ) * ‖gain ((rad x)⁻¹ • x - (rad z)⁻¹ • z)‖ := by
      simp only [q, preparedQuery, ← smul_sub, map_sub, norm_smul, Real.norm_eq_abs,
        abs_of_nonneg (Real.sqrt_nonneg _), rad]
    _ ≤ √(d : ℝ) * (‖gain‖ * (η / R)) := by
      gcongr
      exact (gain.le_opNorm _).trans (mul_le_mul_of_nonneg_left
        (hrad.trans (div_le_div_of_nonneg_right herr hR.le)) (norm_nonneg _))
    _ = _ := by dsimp [radius]; ring
  refine ⟨hq, ?_⟩
  rw [← sub_div, ← inner_sub_left, abs_div, abs_of_nonneg (Real.sqrt_nonneg _)]
  exact div_le_div_of_nonneg_right ((abs_real_inner_le_norm ..).trans
    (mul_le_mul_of_nonneg_right hq (norm_nonneg key))) (Real.sqrt_nonneg _)

/-- A nonnegatively scaled sum of rectified head dots for pool `j`. -/
def reluScore [Fintype κ] (scale : ℝ) (dot : κ → ι → ℝ) (j : ι) : ℝ :=
  scale * ∑ h, max (dot h j) 0

/-- Enclose every index score, then certify all selected/unselected comparisons by strict
separation of the lower and upper scores. The pairwise form also covers empty sides. -/
theorem relu_indexer_topk [Fintype κ] [Fintype ι] [DecidableEq ι] (S : Finset ι) (scale : ℝ) (hs : 0 ≤ scale)
    (dot coarse radius : κ → ι → ℝ) (h : ∀ h j, |dot h j - coarse h j| ≤ radius h j) :
    let L := reluScore scale (fun h j => coarse h j - radius h j)
    let U := reluScore scale (fun h j => coarse h j + radius h j)
    let score := reluScore scale dot
    (∀ j, L j ≤ score j ∧ score j ≤ U j) ∧
      ((∀ i ∈ S, ∀ j ∉ S, U j < L i) → ∀ i ∈ S, ∀ j ∉ S, score j < score i) ∧
      (∀ (hin : S.Nonempty) (hout : Sᶜ.Nonempty), Sᶜ.sup' hout U < S.inf' hin L →
        ∀ i ∈ S, ∀ j ∉ S, score j < score i) := by
  intro L U score
  have bounds (j) : L j ≤ score j ∧ score j ≤ U j := by
    constructor <;> apply mul_le_mul_of_nonneg_left _ hs <;> apply sum_le_sum <;> intro k _
    · apply max_le_max_right
      change coarse k j - radius k j ≤ dot k j
      linarith [(abs_le.mp (h k j)).1]
    · apply max_le_max_right
      change dot k j ≤ coarse k j + radius k j
      linarith [(abs_le.mp (h k j)).2]
  have separate (sep : ∀ i ∈ S, ∀ j ∉ S, U j < L i) (i) (hi : i ∈ S) (j) (hj : j ∉ S) :=
    (bounds j).2.trans_lt ((sep i hi j hj).trans_le (bounds i).1)
  refine ⟨bounds, separate, fun _ _ gap => separate ?_⟩
  intro i hi j hj
  exact (le_sup' U (mem_compl.mpr hj)).trans_lt (gap.trans_le (inf'_le L hi))

/-! ## Post-gate centroid factoring and structured matrices -/

/-- Apply a group's precomputed matrix sum to its common anchor, then correct each residual. -/
theorem centroid_group_identity [Fintype ν] (heads : Finset ι) (O : ι → Matrix μ ν ℝ)
    (u : ι → ν → ℝ) (a : ν → ℝ) :
    (∑ h ∈ heads, O h *ᵥ u h) =
      (∑ h ∈ heads, O h) *ᵥ a + ∑ h ∈ heads, O h *ᵥ (u h - a) := by
  rw [sum_mulVec, ← sum_add_distrib]
  exact sum_congr rfl fun h _ => by rw [mulVec_sub, add_sub_cancel]

/-- The difference between the full and retained sums is exactly the omitted output.
Its norm is certified by the sum of head operator radii, allowing a different anchor per group. -/
theorem centroid_omitted_error {E F : Type*}
    [SeminormedAddCommGroup E] [NormedSpace ℝ E] [SeminormedAddCommGroup F] [NormedSpace ℝ F]
    (heads J : Finset ι) (hJ : J ⊆ heads) (O : ι → E →L[ℝ] F) (u a : ι → E) :
    let full := ∑ h ∈ heads, O h (u h)
    let kept := open scoped Classical in (∑ h ∈ heads, O h (a h)) + ∑ h ∈ heads \ J, O h (u h - a h)
    full - kept = ∑ h ∈ J, O h (u h - a h) ∧
      ‖full - kept‖ ≤ ∑ h ∈ J, ‖O h‖ * ‖u h - a h‖ := by
  classical
  intro full kept
  have split := sum_sdiff hJ (f := fun h => O h (u h - a h))
  have fullSplit : full = (∑ h ∈ heads, O h (a h)) + ∑ h ∈ heads, O h (u h - a h) := by
    rw [← sum_add_distrib]
    exact sum_congr rfl fun h _ => by rw [map_sub, add_sub_cancel]
  have herr : full - kept = ∑ h ∈ J, O h (u h - a h) := by
    rw [fullSplit, ← split]
    dsimp only [kept]
    abel
  exact ⟨herr, herr ▸ (norm_sum_le ..).trans (sum_le_sum fun h _ => (O h).le_opNorm _)⟩

/-- Two groups of twelve, each with one anchor block and one block per exception.
Any common positive block price gives the same FLOP or same-width payload ratios. -/
theorem centroid_block_ratios {price : ℝ} (hp : 0 < price) :
    let cost := fun (matched : ℕ) => (2 * (1 + (12 - matched)) : ℕ) * price
    cost 10 = 6 * price ∧ cost 9 = 8 * price ∧
      24 * price / cost 10 = 4 ∧ 24 * price / cost 9 = 3 ∧
      2 * price / (24 * price) = 1 / 12 := by
  dsimp
  norm_num
  field_simp
  norm_num

/-- The gate discrepancy survives exact pre-gate sink collapse. Gates one half and one
quarter applied to the same unit scalar give a post-gate error of one quarter. -/
theorem gate_residual_and_sink_counterexample {E F : Type*} [AddCommGroup E] [Module ℝ E]
    [AddCommGroup F] [Module ℝ F] (G Gstar : E →ₗ[ℝ] F) (c v : E) :
    G c - Gstar v = G (c - v) + (G - Gstar) v ∧
      (1 / 2 : ℝ) * 1 - (1 / 4) * 1 = 1 / 4 ∧ (1 / 4 : ℝ) ≠ 0 := by
  refine ⟨?_, by norm_num, by norm_num⟩
  rw [map_sub, LinearMap.sub_apply]
  abel

/-- Seven precomputed Strassen weight blocks versus four dense blocks of equal size. -/
theorem strassen_payload_blowup {block : ℝ} (hb : 0 < block) :
    4 * block < 7 * block ∧ 7 * block / (4 * block) = 7 / 4 := by
  exact ⟨by linarith, by field_simp⟩

/-- Rearrange the two within-factor index pairs into one row index and one column index. -/
def rearrange (W : Matrix (ι × μ) (κ × ν) ℝ) : Matrix (ι × κ) (μ × ν) ℝ :=
  fun i j => W (i.1, j.1) (i.2, j.2)

/-- Every minor of size two in a rearranged single Kronecker product vanishes.
Any specified nonzero minor therefore excludes all choices of the two factors. -/
theorem kronecker_minor_obstruction (W : Matrix (ι × μ) (κ × ν) ℝ)
    (rows : Fin 2 → ι × κ) (cols : Fin 2 → μ × ν)
    (hminor : ((rearrange W).submatrix rows cols).det ≠ 0) :
    ¬ ∃ (A : Matrix ι κ ℝ) (B : Matrix μ ν ℝ), W = Matrix.kronecker A B := by
  rintro ⟨A, B, rfl⟩
  apply hminor
  rw [det_fin_two]
  simp only [submatrix_apply, rearrange, Matrix.kronecker, kronecker_apply]
  ring

end

end MLResearch.ProjectionSubspaceBilinearAndMargin
