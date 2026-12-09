/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.HCDeltaTrunkAndBranchCoding
import Mathlib.LinearAlgebra.Matrix.Charpoly.Eigs
import Mathlib.Analysis.Normed.Algebra.Spectrum
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow

/-! # Identity propagation, dynamic gates and block-scale error on QFN

All matrix energies use real Euclidean coordinates. Quantization budgets describe an
independent error box or a constant second moment per squared step. Occupied blocks
and extracted coordinates are separate finite sets. -/

namespace MLResearch.QFNIdentityTrunkHCAndSuperChannelQuant

open Finset Matrix Filter
open scoped Topology RealInnerProductSpace
open GDNContractiveQuantAndDecay (normSq frobSq)
open HCDeltaTrunkAndBranchCoding (trunk)

noncomputable section

variable {d : ℕ}

/-- Signed effective stream Jacobian in the branch read/write model. -/
def jacobian (a : ℝ) (u v : Fin 4 → ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  1 + vecMulVec (a • u) v

/-- Guardrail 1. Both marginal defects vanish, all entries are nonnegative, and
the Euclidean identity and its inverse have operator-norm product one. Any operator
that propagates every trunk identically equals the identity (test on the basis). -/
theorem identity_trunk_laws (M : Matrix (Fin 4) (Fin 4) ℝ) :
    (∀ i : Fin 4, (∑ j, (1 : Matrix (Fin 4) (Fin 4) ℝ) i j) - 1 = 0 ∧
      (∑ j, (1 : Matrix (Fin 4) (Fin 4) ℝ) j i) - 1 = 0) ∧
    (∀ i j : Fin 4, 0 ≤ (1 : Matrix (Fin 4) (Fin 4) ℝ) i j) ∧
    (let e := LinearIsometryEquiv.refl ℝ (EuclideanSpace ℝ (Fin 4))
     ‖e.toContinuousLinearEquiv.toContinuousLinearMap‖ *
       ‖e.symm.toContinuousLinearEquiv.toContinuousLinearMap‖ = 1) ∧
    ((∀ X : Matrix (Fin 4) (Fin 4) ℝ, M * X = X) ↔ M = 1) := by
  refine ⟨fun i => by simp [Matrix.one_apply], fun i j => by
    simp only [Matrix.one_apply]; split <;> norm_num, ?_, ?_⟩
  · change ‖ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin 4))‖ *
        ‖ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin 4))‖ = 1
    simp
  · exact ⟨fun h => by simpa using h 1, fun h X => by simp [h]⟩

/-- Exact accumulated matrix write on any interval of identity propagation. -/
theorem telescope (H : ℕ → trunk d) (w : ℕ → Fin 4 → ℝ) (v : ℕ → Fin d → ℝ)
    (step : ∀ l, H (l+1) = H l + vecMulVec (w l) (v l)) (L : ℕ) :
    H L = H 0 + ∑ l ∈ range L, vecMulVec (w l) (v l) := by
  induction L with
  | zero => simp
  | succ l ih => rw [step, ih, sum_range_succ, add_assoc]

/-- Expansion of a nonzero token has rank one. Each shared branch write can add at most one. -/
theorem expansion_and_write_rank (H : trunk d) (u : Fin 4 → ℝ) (v : Fin d → ℝ) :
    (v ≠ 0 → (vecMulVec (1 : Fin 4 → ℝ) v).rank = 1) ∧ (H + vecMulVec u v).rank ≤ H.rank + 1 := by
  refine ⟨?_, ?_⟩
  · intro hv
    simpa [HCDeltaTrunkAndBranchCoding.trunkWrite, vecMulVec] using
      HCDeltaTrunkAndBranchCoding.trunk_write_rank_one (0 : trunk d) (j := 1) one_ne_zero hv
  · apply le_trans _ (Nat.add_le_add_left (Matrix.rank_vecMulVec_le u v) H.rank)
    change Module.finrank ℝ (H + vecMulVec u v).mulVecLin.range ≤ _
    rw [Matrix.mulVecLin_add]
    exact (Submodule.finrank_mono (LinearMap.range_add_le ..)).trans
      (Submodule.finrank_add_le_finrank_add_finrank ..)

/-- Exact eigen-actions on the read kernel and the write direction, including degenerate gates. -/
theorem jacobian_actions (a : ℝ) (u v : Fin 4 → ℝ) :
    (∀ x, v ⬝ᵥ x = 0 → jacobian a u v *ᵥ x = x) ∧
    jacobian a u v *ᵥ u = (1 + a * (v ⬝ᵥ u)) • u := by
  have action (x : Fin 4 → ℝ) (i : Fin 4) :
      (jacobian a u v *ᵥ x) i = x i + a * (v ⬝ᵥ x) * u i := by
    simp [jacobian, add_mulVec, vecMulVec_mulVec, smul_mulVec, mul_comm, mul_left_comm]
  exact ⟨fun x hx => funext fun i => by simp [action, hx],
    funext fun i => by rw [action]; simp [add_mul]⟩

/-- The complete real spectrum and spectral radius, including the repeated-eigenvalue case. -/
theorem jacobian_spectrum (a : ℝ) (u v : Fin 4 → ℝ) :
    spectrum ℝ (jacobian a u v) = {1, 1 + a * (v ⬝ᵥ u)} ∧
    spectralRadius ℝ (jacobian a u v) = max 1 (‖1 + a * (v ⬝ᵥ u)‖₊ : ENNReal) := by
  have spec : spectrum ℝ (jacobian a u v) = {1, 1 + a * (v ⬝ᵥ u)} := by
    ext x
    have shift := spectrum.add_mem_add_iff (a := vecMulVec (a • u) v) (r := x - 1) (s := (1 : ℝ))
    rw [sub_add_cancel, map_one] at shift
    rw [jacobian, shift, Matrix.mem_spectrum_iff_isRoot_charpoly, charpoly_vecMulVec]
    simp only [Polynomial.IsRoot, Polynomial.eval_sub, Polynomial.eval_pow, Polynomial.eval_X,
      Polynomial.smul_eq_C_mul, Polynomial.eval_mul, Polynomial.eval_C, Fintype.card_fin,
      smul_dotProduct, smul_eq_mul, dotProduct_comm u v, Set.mem_insert_iff, Set.mem_singleton_iff]
    norm_num
    constructor
    · intro h
      have hf : (x - 1)^3 * (x - (1 + a * (v ⬝ᵥ u))) = 0 := by linarith only [h]
      rcases mul_eq_zero.mp hf with h₁ | h₂
      · left; exact sub_eq_zero.mp (pow_eq_zero_iff (by decide : 3 ≠ 0) |>.mp h₁)
      · exact Or.inr (sub_eq_zero.mp h₂)
    · rintro (rfl | rfl) <;> ring
  refine ⟨spec, ?_⟩
  rw [spectralRadius_eq_of_unital, spec, _root_.iSup_insert, _root_.iSup_singleton]
  simp

private lemma scaled_energy {n : ℕ} (a : ℝ) (x : Fin n → ℝ) :
    normSq (a • x) = a ^ 2 * normSq x := by
  simp [normSq, mul_pow, mul_sum]

private lemma outer_energy {n k : ℕ} (u : Fin n → ℝ) (v : Fin k → ℝ) :
    frobSq (vecMulVec u v) = normSq u * normSq v := by
  simp [frobSq, normSq, vecMulVec_apply, mul_pow, ← sum_mul, mul_sum]

/-- Exact Frobenius defect of the effective Jacobian, with either sign of the response. -/
theorem jacobian_frobenius (a : ℝ) (u v : Fin 4 → ℝ) :
    √(frobSq (jacobian a u v - 1)) = |a| * √(normSq u) * √(normSq v) := by
  have eqn : jacobian a u v - 1 = vecMulVec (a • u) v := add_sub_cancel_left ..
  apply Eq.trans (congrArg (fun A : Matrix (Fin 4) (Fin 4) ℝ => √(frobSq A)) eqn)
  rw [outer_energy, scaled_energy]
  have hu : 0 ≤ normSq u := sum_nonneg fun _ _ => sq_nonneg _
  rw [Real.sqrt_mul (mul_nonneg (sq_nonneg _) hu),
    Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs]

/-- A write gate bounded by η off the dominant stream gives exact rowwise isolation. -/
theorem sparse_isolation (H : trunk d) (u : Fin 4 → ℝ) (v : Fin d → ℝ)
    (b : Fin 4) (η : ℝ) (h : ∀ i ≠ b, |u i| ≤ η) (i : Fin 4) (hi : i ≠ b) :
    √(normSq ((H + vecMulVec u v) i - H i)) ≤ η * √(normSq v) := by
  have row : (H + vecMulVec u v) i - H i = u i • v := by ext j; simp [vecMulVec_apply]
  rw [row, scaled_energy, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs]
  exact mul_le_mul_of_nonneg_right (h i hi) (Real.sqrt_nonneg _)

/-- Frobenius inner product of the trunk with its full gated update. -/
def writeInner (H : trunk d) (u : Fin 4 → ℝ) (v : Fin d → ℝ) :=
  ∑ j, ∑ i, H i j * (u i * v j)

/-- Exact squared trunk norm after a rank-one write. -/
theorem write_energy (H : trunk d) (u : Fin 4 → ℝ) (v : Fin d → ℝ) :
    frobSq (H + vecMulVec u v) =
      frobSq H + 2 * writeInner H u v + normSq u * normSq v := by
  rw [← outer_energy]
  simp only [frobSq, normSq, writeInner, Matrix.add_apply, vecMulVec_apply, add_sq,
    sum_add_distrib, mul_sum, mul_assoc]

/-- A negative full-trunk inner product contracts precisely when it exceeds half the
squared step in magnitude. Branch-read cosine alone supplies no such certificate. -/
theorem contraction_iff (H : trunk d) (u : Fin 4 → ℝ) (v : Fin d → ℝ) :
    frobSq (H + vecMulVec u v) < frobSq H ↔
      writeInner H u v < -(normSq u * normSq v) / 2 := by
  rw [write_energy]; constructor <;> intro h <;> linarith

/-- For positive reference norms, equality of relative Frobenius steps fixes the gate-norm ratio. -/
theorem compensation_ratio {wm wa dm da hm ha : ℝ}
    (hw : 0 < wa) (hd : 0 < dm) (hm' : 0 < hm) (ha' : 0 < ha) :
    wm * dm / hm = wa * da / ha ↔ wm / wa = da * hm / (dm * ha) := by
  constructor <;> intro h <;> field_simp at * <;> linarith

/-- Finite token SSE splits into within-token-population variance and static-gate bias,
coordinatewise. Summing over gate channels gives the vector identity. -/
theorem static_bias_variance {n : ℕ} (x : Fin n → ℝ) (μ c : ℝ)
    (center : ∑ t, (x t - μ) = 0) :
    ∑ t, (x t - c)^2 = (∑ t, (x t - μ)^2) + n * (μ - c)^2 := by
  calc ∑ t, (x t - c)^2 = ∑ t, ((x t - μ)^2 + (2 * (μ-c)) * (x t-μ) + (μ-c)^2) :=
         sum_congr rfl fun _ _ => by ring
       _ = _ := by simp [sum_add_distrib, ← mul_sum, center]

/-- Positive empirical variance forces irreducible SSE for every constant. -/
theorem static_gate_floor {n : ℕ} (x : Fin n → ℝ) (μ c : ℝ) (center : ∑ t, (x t - μ) = 0)
    (variance : 0 < ∑ t, (x t - μ)^2) :
    0 < ∑ t, (x t - c)^2 ∧ (∑ t, (x t - μ)^2) ≤ ∑ t, (x t - c)^2 := by
  rw [static_bias_variance x μ c center]
  constructor <;> nlinarith [mul_nonneg (Nat.cast_nonneg (α := ℝ) n) (sq_nonneg (μ-c))]

/-- Frobenius Eckart–Young lower bound in singular coordinates. The images of the
competitor's right singular-frame inputs may point anywhere in a common subspace V.
The kept modes lie above a separating squared-singular-value threshold. -/
theorem eckart_young_tail {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [FiniteDimensional ℝ E] (u : Fin d → E) (hu : Orthonormal ℝ u) (σ : Fin d → ℝ)
    (V : Submodule ℝ E) (y : Fin d → V) (keep : Finset (Fin d))
    (hr : Module.finrank ℝ V ≤ keep.card) (t : ℝ) (ht : 0 ≤ t)
    (top : ∀ i ∈ keep, t ≤ σ i ^ 2) (tail : ∀ i ∉ keep, σ i ^ 2 ≤ t) :
    ∑ i ∈ keepᶜ, σ i ^ 2 ≤ ∑ i, ‖σ i • u i - (y i : E)‖ ^ 2 := by
  classical
  let p (i : Fin d) := ‖V.orthogonalProjectionOnto (u i)‖ ^ 2
  let b := stdOrthonormalBasis ℝ V
  have budget : ∑ i, p i ≤ (keep.card : ℝ) := calc
    ∑ i, p i = ∑ j, ∑ i, ‖inner ℝ (u i) (b j : E)‖ ^ 2 := by
      rw [sum_comm]
      apply sum_congr rfl
      intro i _
      simpa [p] using (b.sum_sq_norm_inner_left (V.orthogonalProjectionOnto (u i))).symm
    _ ≤ ∑ j, ‖(b j : E)‖ ^ 2 := sum_le_sum fun j _ => hu.sum_inner_products_le _
    _ ≤ keep.card := by
      have units (j) : ‖(b j : E)‖ = 1 := b.orthonormal.norm_eq_one j
      simpa [units] using (show (Module.finrank ℝ V : ℝ) ≤ keep.card by exact_mod_cast hr)
  have lost (i : Fin d) : 1 - p i = ‖Vᗮ.starProjection (u i)‖ ^ 2 := by
    have h := V.norm_sq_eq_add_norm_sq_starProjection (u i)
    rw [hu.norm_eq_one, one_pow] at h
    change 1 - ‖V.starProjection (u i)‖ ^ 2 = _
    linarith
  have residual (i : Fin d) : σ i ^ 2 * (1 - p i) ≤ ‖σ i • u i - (y i : E)‖ ^ 2 := by
    have h := Vᗮ.norm_starProjection_apply_le (σ i • u i - (y i : E))
    rw [map_sub, map_smul, V.starProjection_orthogonal_apply_eq_zero (y i).property,
      sub_zero, norm_smul] at h
    simpa [lost, mul_pow, Real.norm_eq_abs] using
      pow_le_pow_left₀ (by positivity : 0 ≤ ‖σ i‖ * ‖Vᗮ.starProjection (u i)‖) h 2
  have localBound (i : Fin d) :
      (if i ∈ keep then 0 else σ i ^ 2) ≤ σ i ^ 2 * (1 - p i) +
        t * (p i - (if i ∈ keep then 1 else 0)) := by
    by_cases hi : i ∈ keep
    · simp only [hi, ite_true]
      nlinarith only [mul_nonneg (sub_nonneg.mpr (top i hi)) (show 0 ≤ 1-p i by rw [lost]; positivity)]
    · simp only [hi, ite_false, sub_zero]
      nlinarith only [mul_nonneg (sub_nonneg.mpr (tail i hi)) (sq_nonneg ‖V.orthogonalProjectionOnto (u i)‖)]
  have bound := sum_le_sum (s := univ) fun i _ => localBound i
  simp only [sum_add_distrib, ← mul_sum, sum_sub_distrib] at bound
  have compl : univ.filter (fun i => i ∉ keep) = keepᶜ := by ext; simp
  simp [sum_ite, compl] at bound
  apply le_trans _ (sum_le_sum (s := univ) fun i _ => residual i)
  linarith only [bound, mul_nonpos_of_nonneg_of_nonpos ht (sub_nonpos.mpr budget)]

/-- Keeping the selected singular directions attains exactly the tail energy. -/
theorem truncated_svd_error {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (u : Fin d → E) (unit : ∀ i, ‖u i‖ = 1) (σ : Fin d → ℝ) (keep : Finset (Fin d)) :
    ∑ i, ‖σ i • u i - (if i ∈ keep then σ i • u i else 0)‖ ^ 2 = ∑ i ∈ keepᶜ, σ i ^ 2 := by
  classical
  rw [← sum_add_sum_compl keep (fun i => ‖σ i • u i - (if i ∈ keep then σ i • u i else 0)‖ ^ 2)]
  simp +contextual
  apply sum_congr rfl
  intro i hi
  simp [mem_compl.mp hi, norm_smul, unit, Real.norm_eq_abs]

/-- Sum of squared scale magnitudes for two classes of coordinates. Here s counts
coordinates belonging to occupied blocks, and may exceed the number of spikes. -/
def blockBudget (d s M m : ℝ) := s * M^2 + (d-s) * m^2

/-- Global-to-local power ratio after cancelling a common error coefficient. -/
def gain (d s M m : ℝ) := d * M^2 / blockBudget d s M m

/-- Summing over actual blocks and lanes gives the closed form with exact occupancy. -/
theorem block_ledger {G B : ℕ} (hot : Finset (Fin G)) (M m : ℝ) :
    (∑ g : Fin G, ∑ _ : Fin B, (if g ∈ hot then M else m)^2) =
      blockBudget (G * B) (hot.card * B) M m := by
  classical
  rw [← sum_add_sum_compl hot]
  have cold := sum_congr (s₁ := hotᶜ) rfl fun g hg =>
    show (∑ _ : Fin B, (if g ∈ hot then M else m)^2) = (B:ℝ)*m^2 by simp [mem_compl.mp hg]
  rw [cold]
  simp +contextual [blockBudget, card_compl, Nat.cast_sub (show hot.card ≤ G by simpa using hot.card_le_univ)]
  ring

/-- Sharp worst-case squared error of a fixed-scale box. Every corner realizes the
sum of squared half-steps when the errors are free to vary independently. -/
theorem sharp_error_box {n : ℕ} (h : Fin n → ℝ) (hh : ∀ i, 0 ≤ h i) :
    IsGreatest {s : ℝ | ∃ e : Fin n → ℝ, (∀ i, |e i| ≤ h i) ∧ s = normSq e} (normSq h) := by
  refine ⟨⟨h, fun i => (abs_of_nonneg (hh i)).le, rfl⟩, ?_⟩
  rintro _ ⟨e, he, rfl⟩
  exact sum_le_sum fun i _ => sq_le_sq' (abs_le.mp (he i)).1 (abs_le.mp (he i)).2

/-- A uniform error on a step of width h has second moment h²/12. Summing this
coefficient or the box coefficient against the block ledger gives the same ratio. -/
theorem quant_error_ratio {G B : ℕ} (hot : Finset (Fin G)) (M m : ℝ) :
    (∀ h : ℝ, 0 < h → (∫ x in -(h/2)..h/2, x^2) / h = h^2 / 12) ∧
    (∀ c : ℝ, 0 < c →
      (c * ((G:ℝ)*B*M^2)) / (∑ g : Fin G, ∑ _ : Fin B, c*(if g ∈ hot then M else m)^2) =
        gain (G*B) (hot.card*B) M m) := by
  constructor
  · intro h hh
    have deriv (x : ℝ) : HasDerivAt (fun z : ℝ => z^3 / 3) (x^2) x := by
      convert ((hasDerivAt_pow 3 x).div_const (3:ℝ)) using 1; ring
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => deriv x)
      ((continuous_id.pow 2).intervalIntegrable _ _)]
    field_simp
    ring
  · intro c hc
    simp only [← mul_sum, block_ledger, gain]
    exact mul_div_mul_left _ _ hc.ne'

/-- Collisions of spikes in a block can only reduce its two-scale error budget.
The K-distinct-block ledger is exact at equality of occupancies. -/
theorem occupancy_bound {G B : ℕ} (spikes : Finset (Fin G × Fin B)) {M m : ℝ}
    (hm : 0 ≤ m) (hc : m ≤ M) (scale : Fin G → ℝ) (hs : ∀ g, 0 ≤ scale g)
    (cap : ∀ g, scale g ≤ if g ∈ spikes.image Prod.fst then M else m) :
    (∑ g, ∑ _ : Fin B, scale g ^ 2) ≤ blockBudget (G*B) (spikes.card*B) M m := by
  let hot := spikes.image Prod.fst
  calc
    _ ≤ ∑ g, ∑ _ : Fin B, (if g ∈ hot then M else m)^2 :=
      sum_le_sum fun g _ => sum_le_sum fun _ _ => pow_le_pow_left₀ (hs g) (cap g) 2
    _ = _ := block_ledger hot M m
    _ ≤ _ := by
      have hk : (hot.card : ℝ) ≤ spikes.card := by exact_mod_cast card_image_le
      unfold blockBudget
      nlinarith only [mul_nonneg (mul_nonneg (sub_nonneg.mpr hk) (Nat.cast_nonneg (α := ℝ) B))
        (sub_nonneg.mpr (pow_le_pow_left₀ hm hc 2))]

/-- With a positive background and some cold lanes, increasing normalized contrast
strictly improves the modeled power ratio. Contrast is measured in units of m. -/
theorem contrast_strictMono {d s : ℝ} (hs : 0 < s) (hd : s < d) :
    StrictMonoOn (fun r => gain d s r 1) (Set.Ioi 0) := by
  intro x hx y hy hxy
  change 0 < x at hx
  change 0 < y at hy
  have den (z : ℝ) : 0 < s*z^2 + (d-s)*1^2 := by nlinarith [mul_nonneg hs.le (sq_nonneg z)]
  unfold gain blockBudget
  rw [div_lt_div_iff₀ (den _) (den _)]
  nlinarith only [mul_pos (mul_pos (hs.trans hd) (sub_pos.mpr hd))
    (sub_pos.mpr (pow_lt_pow_left₀ hxy hx.le (by decide : 2 ≠ 0)))]

/-- The exact high-contrast limit is d/s; the same value bounds the entire curve. -/
theorem contrast_ceiling {d s : ℝ} (hs : 0 < s) (hd : s ≤ d) :
    (∀ r : ℝ, 0 < r → gain d s r 1 ≤ d/s) ∧
    Tendsto (fun r : ℝ => gain d s r 1) atTop (𝓝 (d/s)) := by
  have normalize (r : ℝ) (hr : r ≠ 0) : gain d s r 1 = d / (s + (d-s)*(r⁻¹)^2) := by
    unfold gain blockBudget
    field_simp
  refine ⟨fun r hr => ?_, ?_⟩
  · rw [normalize _ hr.ne']
    exact div_le_div_of_nonneg_left (hs.le.trans hd) hs (by nlinarith [mul_nonneg (sub_nonneg.mpr hd) (sq_nonneg r⁻¹)])
  · have lim := (tendsto_const_nhds (x := d)).div
        ((tendsto_const_nhds (x := s)).add ((tendsto_const_nhds (x := d-s)).mul
        ((tendsto_inv_atTop_zero (𝕜 := ℝ)).pow 2))) (by simpa using hs.ne')
    apply Tendsto.congr' _ (by simpa using lim)
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with r hr using (by simpa [inv_pow] using (normalize r hr.ne').symm)

/-- Flat nonzero scales give unit gain. A single hot block at width 2560 has ceiling 80. -/
theorem flat_and_block32 {d M : ℝ} (hd : 0 < d) (hM : M ≠ 0) (s : ℝ) :
    gain d s M M = 1 ∧ (2560 : ℝ) / (1*32) = 80 := by
  constructor
  · unfold gain blockBudget
    rw [show s * M^2 + (d-s)*M^2 = d*M^2 by ring, div_self (mul_ne_zero hd.ne' (pow_ne_zero _ hM))]
  · norm_num

/-- Exact bypass on the extracted coordinates leaves only the complement's error.
Equality holds at a background box corner, after recalibrating the background scale. -/
theorem split_error {n : ℕ} (S : Finset (Fin n)) (h : ℝ) (hh : 0 ≤ h) :
    IsGreatest {s : ℝ | ∃ e : Fin n → ℝ, (∀ i ∈ S, e i = 0) ∧
      (∀ i ∉ S, |e i| ≤ h) ∧ s = normSq e} ((n - S.card : ℕ) * h^2 : ℝ) := by
  classical
  let caps (i : Fin n) := if i ∈ S then 0 else h
  have val : normSq caps = ((n - S.card : ℕ) : ℝ) * h^2 := by
    unfold normSq
    rw [← sum_add_sum_compl S]
    have cold := sum_congr (s₁ := Sᶜ) rfl fun i hi => show caps i ^ 2 = h^2 by simp [caps, mem_compl.mp hi]
    rw [cold]
    simp +contextual [caps, card_compl]
  rw [← val]
  refine ⟨⟨caps, fun i hi => by simp [caps, hi], fun i hi => by simp [caps, hi, abs_of_nonneg hh], rfl⟩, ?_⟩
  rintro _ ⟨e, he, hb, rfl⟩
  apply (sharp_error_box caps (fun i => by dsimp [caps]; split <;> positivity)).2
  refine ⟨e, fun i => ?_, rfl⟩
  by_cases hi : i ∈ S <;> simp [caps, hi, he, hb]

/-- Exact reduction in the scale ledger from splitting K representable spikes.
The first term removes hot-block inflation, the second removes the K background slots. -/
theorem split_savings (d K B M m : ℝ) :
    blockBudget d (K*B) M m - (d-K)*m^2 = K*B*(M^2-m^2) + K*m^2 := by
  unfold blockBudget; ring

/-- Extra split recovery over block scaling composes multiplicatively with the block gain. -/
theorem split_recovery {d s K M m : ℝ} (hb : blockBudget d s M m ≠ 0) :
    gain d s M m * (blockBudget d s M m / ((d-K)*m^2)) = d*M^2 / ((d-K)*m^2) := by
  unfold gain; field_simp

/-- With fixed outlier indices and a common payload, compare wide values to two scale bytes
per block. Equalities are the two exact break-even points. -/
theorem scale_byte_crossover (G K : ℕ) :
    (2*K < 2*G ↔ K < G) ∧ (4*K < 2*G ↔ 2*K < G) ∧
    (2*K = 2*G ↔ K = G) ∧ (4*K = 2*G ↔ 2*K = G) := by omega

/-- Cauchy–Schwarz on the top-energy set gives a dimension-free normalized fourth-moment floor. -/
theorem top_energy_fourth {n : ℕ} (x : Fin n → ℝ) (S : Finset (Fin n))
    (hS : 0 < S.card) (hx : 0 < normSq x) :
    ((∑ i ∈ S, x i ^ 2) / normSq x)^2 / S.card ≤ (∑ i, x i^4) / (normSq x)^2 := by
  have cs := sum_mul_sq_le_sq_mul_sq S (fun _ => (1 : ℝ)) (fun i => x i^2)
  have total := sum_le_sum_of_subset_of_nonneg (subset_univ S)
    (fun (i : Fin n) _ _ => show 0 ≤ x i ^ 4 by positivity)
  simp [← pow_mul] at cs
  have hs : (0 : ℝ) < S.card := by exact_mod_cast hS
  rw [div_pow, div_right_comm, div_le_div_iff_of_pos_right (sq_pos_of_pos hx), div_le_iff₀ hs]
  nlinarith only [cs, mul_le_mul_of_nonneg_left total hs.le]

/-- A single full-stream PLE injection appears exactly once in the trajectory after L1.
Here the time index counts layers, with the ordinary writes for each layer grouped in W. -/
theorem single_ple_replay (H W : ℕ → trunk d) (P : trunk d)
    (step : ∀ l, H (l+1) = H l + W l + (if l = 1 then P else 0)) (L : ℕ) :
    H L = H 0 + (∑ l ∈ range L, W l) + (if 1 < L then P else 0) := by
  induction L with
  | zero => simp
  | succ l ih =>
    rw [step, ih, sum_range_succ]
    rcases lt_trichotomy l 1 with h | rfl | h
    · have hz : l = 0 := by omega
      simp [hz]
    · simp [add_assoc]
    · simp [h, Nat.lt_succ_of_lt h, Nat.ne_of_gt h]; abel

/-- Numerical PLE specialization for one vector with at least 59.2 percent of
energy in eight channels. This is the raw (or mean-zero centered) excess moment. -/
theorem ple_raw_excess (x : Fin 10240 → ℝ) (S : Finset (Fin 10240)) (hs : S.card = 8)
    (hx : 0 < normSq x) (he : 0.592 ≤ (∑ i ∈ S, x i^2) / normSq x) :
    445.59392 ≤ 10240 * ((∑ i, x i^4) / (normSq x)^2) - 3 := by
  have h := top_energy_fourth x S (by omega) hx
  rw [hs] at h
  norm_num at h
  nlinarith only [h, pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 0.592) he 2]

end
end MLResearch.QFNIdentityTrunkHCAndSuperChannelQuant
