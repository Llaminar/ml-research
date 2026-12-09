/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.QFNRouterCascadeAndAmplificationBudget
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse

/-! # Track 67. Directional conditioning, router parity and collective precision

The normalization model holds its gate fixed and uses zero stabilizer.
Singular coordinates include zero singular values on the input null space.
Router budgets use a specified transfer to router noise units. -/

namespace MLResearch.QFNInteriorWOPrecisionAndRouterParity

open Finset
open scoped RealInnerProductSpace

noncomputable section

/-- Real channel vectors with the Euclidean norm. -/
abbrev Channels (d : ℕ) := EuclideanSpace ℝ (Fin d)

variable {d : ℕ}

/-- Channelwise multiplication by fixed weights, including any frozen gate. -/
def diagonal (w : Fin d → ℝ) : Channels d →L[ℝ] Channels d :=
  (EuclideanSpace.equiv (Fin d) ℝ).symm.toContinuousLinearMap.comp
    (ContinuousLinearMap.pi fun i => w i • EuclideanSpace.proj i)

private lemma diag_apply (w : Fin d → ℝ) (x : Channels d) (i : Fin d) :
    diagonal w x i = w i * x i := rfl

/-- Reciprocal RMS, expressed as the dimension factor divided by the signal norm. -/
def invRms (y : Channels d) : ℝ := Real.sqrt d / ‖y‖

/-- Weighted normalization with no additive stabilizer. -/
def gatedNorm (w : Fin d → ℝ) (y : Channels d) := invRms y • diagonal w y

/-- Component of the error perpendicular to the signal. -/
def tangent (y e : Channels d) := e - (⟪y, e⟫ / ‖y‖ ^ 2) • y

/-- Linearized weighted output at fixed signal. -/
def directional (w : Fin d → ℝ) (y e : Channels d) :=
  invRms y • diagonal w (tangent y e)

/-- Ratio of relative directional output error to relative input error. -/
def gamma (w : Fin d → ℝ) (y e : Channels d) :=
  (‖directional w y e‖ / ‖gatedNorm w y‖) / (‖e‖ / ‖y‖)

/-- Effective channel weight in the signal direction, homogeneous of degree zero. -/
def effective (w : Fin d → ℝ) (y : Channels d) := ‖diagonal w y‖ / ‖y‖

/-! ## A. Exact relative directional Jacobian -/

/-- The stated linearization is the analytic derivative along the error line. -/
theorem gated_derivative (w : Fin d → ℝ) {y : Channels d} (hy : y ≠ 0) (e : Channels d) :
    HasDerivAt (fun t : ℝ => gatedNorm w (y + t • e)) (directional w y e) 0 := by
  have h := QFNRouterCascadeAndAmplificationBudget.rms_directional_derivative
    y e (Real.sqrt d) 0 (by simpa using sq_pos_of_pos (norm_pos_iff.mpr hy))
  simp only [zero_add, Real.sqrt_sq (norm_nonneg _)] at h
  simpa only [Function.comp_def, map_smul, gatedNorm, directional, tangent, invRms] using
    (diagonal w).hasFDerivAt.comp_hasDerivAt 0 h

/-- The entire reciprocal RMS cancels in relative units before bounding the gate. -/
theorem cancel_rms (w : Fin d → ℝ) {y : Channels d} (e : Channels d)
    (hr : invRms y ≠ 0) :
    gamma w y e = (‖diagonal w (tangent y e)‖ / ‖diagonal w y‖) / (‖e‖ / ‖y‖) := by
  simp only [gamma, gatedNorm, directional, norm_smul, mul_div_mul_left _ _ (norm_ne_zero_iff.mpr hr)]

/-- Positive signal rescaling preserves relative conditioning and divides the forward gain by c. -/
theorem signal_rescale (w : Fin d → ℝ) {y : Channels d} (e : Channels d)
    (hr : invRms y ≠ 0) {c : ℝ} (hc : 0 < c) :
    gamma w (c • y) e = gamma w y e ∧
    ‖gatedNorm w (c • y)‖ / ‖c • y‖ = (‖gatedNorm w y‖ / ‖y‖) / c := by
  have cn : ‖c‖ = c := abs_of_pos hc
  have hn : invRms (c • y) = invRms y / c := by
    simp only [invRms, norm_smul, cn]; ring
  have ht : tangent (c • y) e = tangent y e := by
    unfold tangent
    rw [real_inner_smul_left, norm_smul, cn, smul_smul]
    congr 2
    simp [field]
  constructor
  · rw [cancel_rms w e (by rw [hn]; exact div_ne_zero hr hc.ne'), cancel_rms w e hr, ht]
    simp only [map_smul, norm_smul, cn]
    simp [field]
  · simp only [gatedNorm, hn, map_smul, smul_smul, div_mul_cancel₀ _ hc.ne', norm_smul, cn]
    ring

/-- Purely radial perturbations vanish, including their relative directional gain. -/
theorem radial_zero (w : Fin d → ℝ) {y : Channels d} (hy : y ≠ 0) (a : ℝ) :
    directional w y (a • y) = 0 ∧ gamma w y (a • y) = 0 := by
  have h : tangent y (a • y) = 0 := by
    simp [tangent, real_inner_smul_right, norm_ne_zero_iff.mpr hy]
  simp [gamma, directional, h]

/-- A nonzero uniform weight preserves relative orthogonal errors exactly. -/
theorem uniform_orthogonal {g : ℝ} (hg : g ≠ 0) {y e : Channels d} (hy : y ≠ 0)
    (he : e ≠ 0) (hr : invRms y ≠ 0) (hp : ⟪y, e⟫ = 0) :
    gamma (fun _ => g) y e = 1 := by
  have hg' (x : Channels d) : diagonal (fun _ => g) x = g • x := by ext i; rfl
  rw [cancel_rms _ _ hr]
  simp [tangent, hp, hg', norm_smul, field]

private lemma perp_sine {y e : Channels d} (hy : y ≠ 0) (he : e ≠ 0) :
    ‖tangent y e‖ / ‖e‖ = Real.sin (Real.arccos (⟪y, e⟫ / (‖y‖ * ‖e‖))) := by
  rw [Real.sin_arccos, ← Real.sqrt_sq (by positivity : 0 ≤ ‖tangent y e‖ / ‖e‖)]
  congr 1
  rw [div_pow, tangent, norm_sub_sq_real, real_inner_smul_right, real_inner_comm e y,
    norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  field_simp [norm_ne_zero_iff.mpr he, norm_ne_zero_iff.mpr hy]
  ring

private lemma diag_bound (w : Fin d → ℝ) {K : ℝ} (hk : 0 ≤ K)
    (h : ∀ i, |w i| ≤ K) (x : Channels d) : ‖diagonal w x‖ ≤ K * ‖x‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hk (norm_nonneg _))).mp
  rw [mul_pow, EuclideanSpace.real_norm_sq_eq, EuclideanSpace.real_norm_sq_eq, mul_sum]
  apply sum_le_sum
  intro i _
  rw [diag_apply, mul_pow]
  apply mul_le_mul_of_nonneg_right _ (sq_nonneg _)
  simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (h i) 2

/-- Anisotropy times the sine of the signal-error angle bounds relative gain. -/
theorem anisotropic_angle_bound (w : Fin d → ℝ) {y e : Channels d} (hy : y ≠ 0) (he : e ≠ 0)
    (hr : invRms y ≠ 0) (hw : diagonal w y ≠ 0) {K : ℝ} (hk : 0 ≤ K) (h : ∀ i, |w i| ≤ K) :
    gamma w y e ≤ K / effective w y * Real.sin (Real.arccos (⟪y, e⟫ / (‖y‖ * ‖e‖))) := by
  rw [cancel_rms _ _ hr, ← perp_sine hy he, effective]
  calc
    _ ≤ (K * ‖tangent y e‖ / ‖diagonal w y‖) / (‖e‖ / ‖y‖) := by
      gcongr; exact diag_bound w hk h _
    _ = _ := by field_simp [norm_ne_zero_iff.mpr hy, norm_ne_zero_iff.mpr he,
                  norm_ne_zero_iff.mpr hw]

/-- Two orthogonal coordinate axes attain a relative gain of eight. -/
theorem anisotropic_witness :
    ∃ (w : Fin 2 → ℝ) (y e : Channels 2), gamma w y e = 8 ∧ 6 < gamma w y e := by
  let w : Fin 2 → ℝ := ![1, 8]
  let y : Channels 2 := EuclideanSpace.single 0 1
  let e : Channels 2 := EuclideanSpace.single 1 1
  have dy : diagonal w y = y := by ext i; fin_cases i <;> norm_num [diag_apply, w, y, PiLp.single_apply]
  have de : diagonal w e = (8 : ℝ) • e := by
    ext i; fin_cases i <;> norm_num [diag_apply, w, e, PiLp.single_apply, PiLp.smul_apply]
  have hp : ⟪y, e⟫ = 0 := by simp [y, e, EuclideanSpace.inner_single_left]
  have yn : ‖y‖ = 1 := by simp [y]
  have en : ‖e‖ = 1 := by simp [e]
  have hr : invRms y ≠ 0 := by unfold invRms; rw [yn]; positivity
  refine ⟨w, y, e, ?_⟩
  rw [cancel_rms _ _ hr]
  norm_num [tangent, hp, dy, de, yn, en, norm_smul]

/-! ## B. Singular coordinates and activation budgets -/

/-- RMS singular stretch in input dimension d, including null directions. -/
def sigmaRms (σ : Fin d → ℝ) := Real.sqrt ((∑ i, σ i ^ 2) / d)

/-- The singular-basis Rayleigh quotient gives both directional stretches in the
relative amplification. Isometric changes of singular basis preserve all four norms. -/
theorem singular_gain (σ : Fin d → ℝ) (y e : Channels d) :
    (‖diagonal σ e‖ / ‖diagonal σ y‖) / (‖e‖ / ‖y‖) = effective σ e / effective σ y ∧
    (∀ x : Channels d, effective σ x ^ 2 = (∑ i, σ i ^ 2 * x i ^ 2) / (∑ i, x i ^ 2)) ∧
    ∀ K : ℝ, 0 ≤ K → (∀ i, |σ i| ≤ K) → y ≠ 0 →
      ‖diagonal σ (y + e) - diagonal σ y‖ / ‖diagonal σ y‖ ≤
        K / effective σ y * (‖e‖ / ‖y‖) := by
  constructor
  · unfold effective; ring
  constructor
  · intro x
    simp only [effective, div_pow, EuclideanSpace.real_norm_sq_eq, diag_apply, mul_pow]
  · intro K hk h hy
    rw [map_add, add_sub_cancel_left]
    calc
      _ ≤ (K * ‖e‖) / ‖diagonal σ y‖ :=
        div_le_div_of_nonneg_right (diag_bound σ hk h e) (norm_nonneg _)
      _ = _ := by simp [effective, field]

/-- Equal positive coordinate second moments in the right singular basis suffice for
the exact ratio of expected energies. The finite distribution may have dependent coordinates. -/
theorem isotropic_energy {n : ℕ} (p : Fin n → ℝ) (x : Fin n → Channels d)
    (σ : Fin d → ℝ) {q : ℝ} (hq : 0 < q) (hd : 0 < d)
    (iso : ∀ i, ∑ j, p j * (x j i) ^ 2 = q) :
    (∑ j, p j * ‖diagonal σ (x j)‖ ^ 2) / (∑ j, p j * ‖x j‖ ^ 2) = sigmaRms σ ^ 2 := by
  have h (w : Fin d → ℝ) : (∑ j, p j * ‖diagonal w (x j)‖ ^ 2) = (∑ i, w i ^ 2) * q := by
    simp only [EuclideanSpace.real_norm_sq_eq, diag_apply, mul_pow, mul_sum]
    rw [sum_comm, sum_mul]
    apply sum_congr rfl
    intro i _
    rw [← iso i, mul_sum]
    apply sum_congr rfl
    intro j _
    ring
  have hi : (∑ j, p j * ‖x j‖ ^ 2) = d * q := by
    simp only [EuclideanSpace.real_norm_sq_eq, mul_sum]
    rw [sum_comm]
    simp [iso]
  rw [h, hi, sigmaRms, Real.sq_sqrt (by positivity)]
  field_simp

/-- Frobenius energy above dimension makes the RMS stretch super-unit. An attenuated
signal then has RMS relative amplification strictly greater than one. -/
theorem frobenius_crossover (σ : Fin d → ℝ) (hd : 0 < d)
    (hf : Real.sqrt d < Real.sqrt (∑ i, σ i ^ 2)) {c : ℝ} (hc : 0 < c)
    (atten : c < sigmaRms σ) : 1 < sigmaRms σ ∧ 1 < sigmaRms σ / c := by
  have hdim : (0 : ℝ) < d := by exact_mod_cast hd
  have hs : (d : ℝ) < ∑ i, σ i ^ 2 := (Real.sqrt_lt_sqrt_iff hdim.le).mp hf
  have hv : (1 : ℝ) < (∑ i, σ i ^ 2) / d := (one_lt_div hdim).mpr hs
  exact ⟨by simpa [sigmaRms] using Real.sqrt_lt_sqrt (by norm_num : (0 : ℝ) ≤ 1) hv,
    (one_lt_div hc).mpr atten⟩

/-- Exactly the errors with super-unit stretch beat the reciprocal signal-gain benchmark. -/
theorem beat_reciprocal {s c : ℝ} (hc : 0 < c) : 1 / c < s / c ↔ 1 < s :=
  div_lt_div_iff_of_pos_right hc

/-- The local PF budget in router-noise units, with an explicit transfer coefficient. -/
def pfBudget (transfer outputError : ℝ) := 203.7 * transfer * outputError

/-- Exact admissible input error for a given gain and positive transfer in the linear budget. -/
theorem input_crossover {transfer gain ε target : ℝ} (ht : 0 < transfer) (hg : 0 < gain) :
    pfBudget transfer (gain * ε) ≤ target ↔ ε ≤ target / (203.7 * transfer * gain) := by
  rw [le_div_iff₀ (by positivity)]
  unfold pfBudget
  ring_nf

/-- At fixed positive coupling, two formats exchange budget order precisely when their
input-error ratio crosses the inverse ratio of realized gains. -/
theorem format_crossover {t ga gb a b : ℝ} (ht : 0 < t) (hga : 0 < ga) (hb : 0 < b) :
    pfBudget t (ga * a) ≤ pfBudget t (gb * b) ↔ a / b ≤ gb / ga := by
  unfold pfBudget
  rw [mul_le_mul_iff_right₀ (by positivity : 0 < 203.7 * t), div_le_div_iff₀ hb hga]
  ring_nf

/-- Held-out PF post-gate output-error medians in order L15,19,...,43. -/
def interiorFP16 : Fin 8 → ℝ :=
  ![0.000889273, 0.000677047, 0.000856585, 0.00100388,
    0.00130373, 0.00082357, 0.000713035, 0.00100787]

/-- Held-out PF block-Q8 output-error medians in the same layer order. -/
def interiorQ8 : Fin 8 → ℝ :=
  ![0.0190051, 0.0178279, 0.0209275, 0.0256324, 0.0275825, 0.0224489, 0.0212862, 0.0229566]

/-- For all eight measured medians the binding layer is L31. The unchanged FP32 input
has zero incremental cast budget. Each formula concerns separate single-layer injections. -/
theorem eight_layer_crossover {t target : ℝ} (ht : 0 ≤ t) :
    ((∀ i, pfBudget t (interiorFP16 i) ≤ target) ↔ t ≤ target / (203.7 * 0.00130373)) ∧
    ((∀ i, pfBudget t (interiorQ8 i) ≤ target) ↔ t ≤ target / (203.7 * 0.0275825)) ∧
    pfBudget t 0 = 0 := by
  have worst (f : Fin 8 → ℝ) (v : ℝ) (hv : 0 < v) (hit : f 4 = v) (cap : ∀ i, f i ≤ v) :
      (∀ i, pfBudget t (f i) ≤ target) ↔ t ≤ target / (203.7 * v) := by
    rw [le_div_iff₀ (by positivity)]
    have eq : t * (203.7 * v) = pfBudget t v := by unfold pfBudget; ring
    rw [eq]
    constructor
    · intro h; simpa only [← hit] using h 4
    · intro h i
      exact le_trans (mul_le_mul_of_nonneg_left (cap i) (by positivity : 0 ≤ 203.7 * t)) h
  exact ⟨worst _ _ (by norm_num) (by rfl) (by intro i; fin_cases i <;> norm_num [interiorFP16]),
    worst _ _ (by norm_num) (by rfl) (by intro i; fin_cases i <;> norm_num [interiorQ8]),
    by simp [pfBudget]⟩

/-! ## C. Shared exponent window and decode router -/

/-- Value of a signed integer significand with f explicit fraction bits. -/
def dyadic (f m e : ℤ) : ℝ := m * (2 : ℝ) ^ (e - f)

/-- Shifting the significand three places preserves the dyadic value exactly. -/
theorem dyadic_shift (m e : ℤ) : dyadic 7 m e = dyadic 10 (8 * m) e := by
  unfold dyadic
  rw [show e - 7 = (e - 10) + 3 by omega, zpow_add₀ (by norm_num)]
  push_cast
  ring

/-- Every signed BF16 significand in the shared exponent window has an FP16
encoding at the same exponent with exactly zero absolute rounding error. -/
theorem bf16_embedding {m e : ℤ} (hm : |m| < 2 ^ 8) (he : -14 ≤ e ∧ e ≤ 15) :
    ∃ k : ℤ, |k| < 2 ^ 11 ∧ e ∈ Set.Icc (-14 : ℤ) 15 ∧
      |dyadic 10 k e - dyadic 7 m e| = 0 := by
  refine ⟨8 * m, ?_, he, by rw [dyadic_shift, sub_self, abs_zero]⟩
  rw [abs_mul]; norm_num at hm ⊢; omega

/-- Nearest rounding within a normal binade costs at most half a spacing, hence
at most one FP16 unit roundoff times the magnitude. -/
theorem activation_cast {x z : ℝ} (e : ℤ) (hx : (2 : ℝ) ^ e ≤ |x|)
    (nearest : |z - x| ≤ (2 : ℝ) ^ (e - 10) / 2) :
    |z - x| ≤ (1 / 2048 : ℝ) * |x| := by
  apply nearest.trans
  rw [zpow_sub₀ (by norm_num)]
  norm_num
  linarith

/-- Identical activation values and embedded weights give the same real dot and the same
result under any shared deterministic accumulation policy, including a rounded FP32 fold. -/
theorem router_dot_embedding (x : Fin d → ℝ) (m e : Fin d → ℤ) :
    (∑ i, x i * dyadic 10 (8 * m i) (e i)) - (∑ i, x i * dyadic 7 (m i) (e i)) = 0 ∧
    ∀ kernel : (Fin d → ℝ) → (Fin d → ℝ) → ℝ,
      kernel x (fun i => dyadic 10 (8 * m i) (e i)) = kernel x (fun i => dyadic 7 (m i) (e i)) := by
  simp only [← dyadic_shift, sub_self, forall_const, and_self]

/-- Casting activations perturbs the exact dot by at most u times the absolute
product sum, including ill-conditioned dots near zero. -/
theorem router_cast_dot {u : ℝ} (x z w : Fin d → ℝ) (h : ∀ i, |z i - x i| ≤ u * |x i|) :
    |(∑ i, z i * w i) - ∑ i, x i * w i| ≤ u * ∑ i, |x i| * |w i| := by
  rw [← sum_sub_distrib, mul_sum]
  calc
    _ ≤ ∑ i, |z i * w i - x i * w i| := abs_sum_le_sum_abs _ _
    _ ≤ _ := by
      apply sum_le_sum
      intro i _
      rw [← sub_mul, abs_mul, ← mul_assoc]
      exact mul_le_mul_of_nonneg_right (h i) (abs_nonneg _)

/-- A strict top-k boundary survives perturbations bounded by half its gap on each side. -/
theorem router_margin {a b ea eb η : ℝ} (ha : |ea| ≤ η) (hb : |eb| ≤ η)
    (gap : 2 * η < a - b) : b + eb < a + ea := by
  linarith [(abs_le.mp ha).1, (abs_le.mp hb).2]

/-- Changing activation width preserves weight traffic for the same count of W16 fetches. -/
theorem decode_weight_traffic (fetches : ℕ) :
    let traffic := fun (_activationBytes weightBytes : ℕ) => fetches * weightBytes
    traffic 4 2 = traffic 2 2 ∧ traffic 4 2 - traffic 2 2 = 0 := by simp

/-! ## D. Binary reductions and wire budgets -/

/-- A binary reduction over rank contributions. A serial fold is a one-sided tree. -/
inductive Reduction where
  /-- One already represented input value. -/
  | leaf (value : ℝ)
  /-- One rounded addition of the two subtree results. -/
  | join (left right : Reduction)

/-- Number of additions, equal to the number of rank inputs minus one. -/
def Reduction.adds : Reduction → ℕ
  | .leaf _ => 0
  | .join l r => l.adds + r.adds + 1

/-- Number of contributing leaves. -/
def Reduction.ranks : Reduction → ℕ
  | .leaf _ => 1
  | .join l r => l.ranks + r.ranks

/-- Exact sum of the absolute rank contributions, the forward-error reference scale. -/
def Reduction.mass : Reduction → ℝ
  | .leaf x => |x|
  | .join l r => l.mass + r.mass

/-- Evaluate the same tree with a supplied scalar rounding function at each internal node. -/
def Reduction.fold (rnd : ℝ → ℝ) : Reduction → ℝ
  | .leaf x => x
  | .join l r => rnd (l.fold rnd + r.fold rnd)

/-- Local nearest-addition contract. Both represented operands compete with the nearest
result, so the absolute residual is also bounded by the smaller operand magnitude. -/
def Reduction.valid (rnd : ℝ → ℝ) (u : ℝ) : Reduction → Prop
  | .leaf _ => True
  | .join l r =>
    let a := l.fold rnd
    let b := r.fold rnd
    |rnd (a + b) - (a + b)| ≤ min (u * |a + b|) (min |a| |b|) ∧
      l.valid rnd u ∧ r.valid rnd u

private lemma mass_bounds (t : Reduction) : |t.fold id| ≤ t.mass ∧ 0 ≤ t.mass := by
  induction t with
  | leaf x => exact ⟨le_rfl, abs_nonneg _⟩
  | join l r hl hr =>
    exact ⟨(abs_add_le _ _).trans (add_le_add hl.1 hr.1), add_nonneg hl.2 hr.2⟩

private lemma local_merge {u m n A B a b δ : ℝ} (hu : 0 ≤ u) (hu' : u ≤ 1)
    (hm : 0 ≤ m) (hn : 0 ≤ n) (hA : 0 ≤ A) (hB : 0 ≤ B)
    (ha : |a| ≤ A + m * u * A) (hb : |b| ≤ B + n * u * B)
    (err : δ ≤ min (u * |a + b|) (min |a| |b|)) :
    δ ≤ (n + 1) * u * A + (m + 1) * u * B := by
  obtain ⟨hr, ha', hb'⟩ := le_min_iff.mp err |>.imp_right le_min_iff.mp
  by_cases h : B ≤ u * A
  · have ba : B ≤ A := h.trans (mul_le_of_le_one_left hA hu')
    nlinarith [hb'.trans hb, mul_le_mul_of_nonneg_left ba (mul_nonneg hn hu),
      mul_nonneg (mul_nonneg hm hu) hB, mul_nonneg hu hB]
  by_cases k : A ≤ u * B
  · have ab : A ≤ B := k.trans (mul_le_of_le_one_left hB hu')
    nlinarith [ha'.trans ha, mul_le_mul_of_nonneg_left ab (mul_nonneg hm hu),
      mul_nonneg (mul_nonneg hn hu) hA, mul_nonneg hu hA]
  have hs := (abs_add_le a b).trans (add_le_add ha hb)
  have eq := hr.trans (mul_le_mul_of_nonneg_left hs hu)
  nlinarith [mul_le_mul_of_nonneg_left (le_of_not_ge h) (mul_nonneg hm hu),
    mul_le_mul_of_nonneg_left (le_of_not_ge k) (mul_nonneg hn hu)]

/-- Any P-rank binary tree or ring fold of represented inputs has absolute addition
error at most (P−1)u times the sum of input magnitudes, even with cancellation. -/
theorem reduction_roundoff (t : Reduction) (rnd : ℝ → ℝ) {u : ℝ} (hu : 0 ≤ u) (hu' : u ≤ 1)
    (valid : t.valid rnd u) :
    |t.fold rnd - t.fold id| ≤ ((t.ranks : ℝ) - 1) * u * t.mass := by
  have count (v : Reduction) : v.ranks = v.adds + 1 := by
    induction v with
    | leaf => rfl
    | join l r hl hr => simp only [Reduction.ranks, Reduction.adds, hl, hr]; omega
  suffices h : |t.fold rnd - t.fold id| ≤ t.adds * u * t.mass by simpa [count] using h
  induction t with
  | leaf x => simp [Reduction.fold, Reduction.adds]
  | join l r hl hr =>
    obtain ⟨near, vl, vr⟩ := valid
    have el := hl vl
    have er := hr vr
    have bound (v : Reduction) (h : |v.fold rnd - v.fold id| ≤ v.adds * u * v.mass) :
        |v.fold rnd| ≤ v.mass + v.adds * u * v.mass := by
      calc
        _ = |v.fold id + (v.fold rnd - v.fold id)| := by ring_nf
        _ ≤ _ := (abs_add_le _ _).trans (add_le_add (mass_bounds v).1 h)
    have loc := local_merge hu hu' (Nat.cast_nonneg l.adds) (Nat.cast_nonneg r.adds)
      (mass_bounds l).2 (mass_bounds r).2 (bound l el) (bound r er) near
    let a := l.fold rnd
    let b := r.fold rnd
    change |rnd (a + b) - (l.fold id + r.fold id)| ≤ _
    calc
      _ = |(rnd (a + b) - (a + b)) + ((a - l.fold id) + (b - r.fold id))| := by ring_nf
      _ ≤ _ := (abs_add_le _ _).trans (add_le_add loc ((abs_add_le _ _).trans (add_le_add el er)))
      _ = _ := by simp only [Reduction.adds, Reduction.mass, Nat.cast_add, Nat.cast_one]; ring

/-- Identical reduction topology and reference mass give an 8192-fold smaller
forward-error envelope at FP32 round-to-nearest precision. -/
theorem reduction_precision_ratio (P : ℕ) (mass : ℝ) :
    ((P : ℝ) - 1) * (2 : ℝ) ^ (-24 : ℤ) * mass =
    (((P : ℝ) - 1) * (2 : ℝ) ^ (-11 : ℤ) * mass) / 8192 := by norm_num; ring

/-- Transport 96 local addition errors to one common scale and add by triangle
inequality. Gains may differ by boundary and may include downstream amplification. -/
theorem cascade_96 (P : ℕ) (u : ℝ) (gain mass err : Fin 96 → ℝ)
    (he : ∀ i, |err i| ≤ ((P : ℝ) - 1) * u * mass i) :
    |∑ i, gain i * err i| ≤ ((P : ℝ) - 1) * u * ∑ i, |gain i| * mass i := by
  rw [mul_sum]
  apply (abs_sum_le_sum_abs _ _).trans
  apply sum_le_sum
  intro i _
  rw [abs_mul, ← mul_left_comm]
  exact mul_le_mul_of_nonneg_left (he i) (abs_nonneg _)

/-- Independent equal layer hazards compose with the held-out small-noise slope.
The empirical single-hop frequency also has an exact equivalent linear-budget input. -/
theorem peer_router_budget (P : ℕ) (u : ℝ) (gain mass err : Fin 96 → ℝ)
    (he : ∀ i, |err i| ≤ ((P : ℝ) - 1) * u * mass i) :
    let ε := |∑ i, gain i * err i|
    ((203.7 / 48) * ε ≤ 1 → 1 - (1 - (203.7 / 48) * ε) ^ 48 ≤
      203.7 * (((P : ℝ) - 1) * u * ∑ i, |gain i| * mass i)) ∧
    pfBudget 1 ((36 / 554) / 203.7) = 36 / 554 := by
  dsimp only
  constructor
  · intro small
    have b := (QFNRouterCascadeAndAmplificationBudget.compound_sandwich 48
      (by positivity : 0 ≤ (203.7 / 48) * |∑ i, gain i * err i|) small).2
    have bound := cascade_96 P u gain mass err he
    linarith
  · norm_num [pfBudget]

/-- Payload bytes per full-width message for one token and a 595-row batch. -/
theorem peer_wire_payloads :
    (2560 * 2 = 5 * 1024 ∧ 2560 * 4 = 10 * 1024 ∧
     595 * 2560 * 2 = 3046400 ∧ 595 * 2560 * 4 = 6092800 : Prop) := by norm_num

/-- In L plus serialization time, the fractional penalty of doubling the payload
is at most δ exactly past this latency crossover. With zero startup the ratio is two. -/
theorem wire_crossover {L b δ : ℝ} (hl : 0 ≤ L) (hb : 0 < b) (hδ : 0 < δ) :
    ((L + 2 * b) / (L + b) ≤ 1 + δ ↔ b * (1 - δ) / δ ≤ L) ∧
    (2 * b) / b = 2 := by
  constructor
  · rw [div_le_iff₀ (by positivity), div_le_iff₀ hδ]; constructor <;> intro h <;> nlinarith
  · field_simp

/-- Upgrading k of 96 equal-cost, equal-exposure sites exchanges k serializations
for k precision savings. The target selects the minimum feasible upgrade count. -/
theorem boundary_frontier (k : ℕ) (hk : k ≤ 96) {b L a target : ℝ} (ha : 0 < a) :
    let slots := ((96 - k : ℕ) : ℝ)
    let cost := slots * (L + b) + k * (L + 2 * b)
    let budget := slots * a + k * (a / 8192)
    cost = 96 * (L + b) + k * b ∧
      (budget ≤ target ↔ (96 * a - target) / (a - a / 8192) ≤ k) := by
  dsimp only
  rw [Nat.cast_sub hk]
  norm_num
  constructor
  · ring
  · rw [div_le_iff₀ (by linarith : 0 < a - a / 8192)]
    constructor <;> intro h <;> linarith only [h]

end

end MLResearch.QFNInteriorWOPrecisionAndRouterParity
