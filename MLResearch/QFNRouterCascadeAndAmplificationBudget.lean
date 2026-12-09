/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Tactic

/-!
# Hard routing and precision budgets

Gaps are incumbent minus challenger. Strict crossings exclude ties. Probability bounds
refer to the stated noise, margin and dependence models. All norms in a relative gain
must use compatible reference scales. The measured forward gains are calibration data.
-/

namespace MLResearch.QFNRouterCascadeAndAmplificationBudget

open Finset MeasureTheory
open scoped RealInnerProductSpace

variable {ι E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

/-! ## A. Boundary crossings and compounding -/

/-- A challenger overtakes precisely when its directional advantage exceeds its deficit. -/
theorem pair_crossing (a b x v : E) :
    ⟪b, x + v⟫ < ⟪a, x + v⟫ ↔ ⟪b, x⟫ - ⟪a, x⟫ < ⟪a - b, v⟫ := by
  simp only [inner_add_right, inner_sub_left]
  constructor <;> intro h <;> linarith

/-- A selected set loses weak top-k order exactly when some outsider strictly overtakes
some insider. On tie-free logits weak order determines the unique set of that size. -/
theorem topk_flip_iff (S : Finset ι) (w : ι → E) (x v : E) :
    (¬ ∀ b ∈ S, ∀ a ∉ S, ⟪w a, x + v⟫ ≤ ⟪w b, x + v⟫) ↔
      ∃ b ∈ S, ∃ a ∉ S, ⟪w b, x⟫ - ⟪w a, x⟫ < ⟪w a - w b, v⟫ := by
  simp only [← pair_crossing]
  push Not
  rfl

/-- Integrate a CDF envelope for the positive part of a signed normal gap displacement.
The slack pays for truncating a local density model, including its Gaussian tail.
The first-moment hypothesis specifies the one-sided normal normalization. -/
theorem positive_gap_envelope (μ : Measure ℝ) (Fgap slack : ℝ → ℝ) (lo hi ε σ : ℝ)
    (moment : (∫ x, max x 0 ∂μ) = σ / Real.sqrt (2 * Real.pi))
    (hpos : Integrable (fun x : ℝ => max x 0) μ) (hs : Integrable slack μ)
    (hf : Integrable (fun x : ℝ => Fgap (ε * max x 0)) μ)
    (band : ∀ x : ℝ, lo * ε * max x 0 - slack x ≤ Fgap (ε * max x 0) ∧
      Fgap (ε * max x 0) ≤ hi * ε * max x 0 + slack x) :
    lo * ε * (σ / Real.sqrt (2 * Real.pi)) - ∫ x, slack x ∂μ ≤
      ∫ x, Fgap (ε * max x 0) ∂μ ∧ (∫ x, Fgap (ε * max x 0) ∂μ) ≤
        hi * ε * (σ / Real.sqrt (2 * Real.pi)) + ∫ x, slack x ∂μ := by
  constructor
  · have h := integral_mono ((hpos.const_mul (lo * ε)).sub hs) hf (fun x => (band x).1)
    simpa only [Pi.sub_apply, integral_sub (hpos.const_mul _) hs, integral_const_mul, moment] using h
  · have h := integral_mono hf ((hpos.const_mul (hi * ε)).add hs) (fun x => (band x).2)
    simpa only [Pi.add_apply, integral_add (hpos.const_mul _) hs, integral_const_mul, moment] using h

/-- Equal independent hazards have the first two Bonferroni coefficients at every depth. -/
theorem compound_sandwich (L : ℕ) {p : ℝ} (hp : 0 ≤ p) (hp' : p ≤ 1) :
    L * p - L * ((L : ℝ) - 1) * p ^ 2 / 2 ≤ 1 - (1 - p) ^ L ∧
      1 - (1 - p) ^ L ≤ L * p := by
  induction L with
  | zero => simp
  | succ n ih =>
    push_cast
    rw [pow_succ (1 - p) n]
    constructor
    · nlinarith [ih.1, mul_le_mul_of_nonneg_right ih.2 hp]
    · nlinarith [ih.2, mul_nonneg hp (sub_nonneg.mpr (pow_le_one₀ (sub_nonneg.mpr hp') (sub_le_self 1 hp) (n := n)))]

private theorem pi_bracket : 3.138 < Real.pi ∧ Real.pi < 3.147 := by
  have box (x : ℝ) (hx : 0 ≤ x) (hx' : x ≤ 1) :
      x ∈ Set.Icc (-(Real.pi / 2)) (Real.pi / 2) := by
    constructor <;> linarith [Real.two_le_pi]
  have mid : Real.pi / 6 ∈ Set.Icc (-(Real.pi / 2)) (Real.pi / 2) := by
    constructor <;> linarith [Real.pi_pos]
  have lo := (abs_le.mp (Real.sin_bound (x := 0.523) (by norm_num))).2
  have hi := (abs_le.mp (Real.sin_bound (x := 0.5245) (by norm_num))).1
  norm_num at lo hi
  have a := (Real.strictMonoOn_sin.lt_iff_lt (box 0.523 (by norm_num) (by norm_num)) mid).mp
    (by rw [Real.sin_pi_div_six]; linarith)
  have b := (Real.strictMonoOn_sin.lt_iff_lt mid (box 0.5245 (by norm_num) (by norm_num))).mp
    (by rw [Real.sin_pi_div_six]; linarith)
  constructor <;> linarith

/-- Rational enclosures for the slope calculated from the displayed PF inputs. -/
theorem qfn_slope_bounds :
    let c := 15.707 * 0.5693 / Real.sqrt (2 * Real.pi)
    3.56 < c ∧ c < 3.58 ∧ 171 < 48 * c ∧ 48 * c < 171.4 := by
  dsimp
  have h := Real.sq_sqrt (show 0 ≤ 2 * Real.pi by positivity)
  have h1 : 2.505 < Real.sqrt (2 * Real.pi) := by
    nlinarith [pi_bracket.1, Real.sqrt_nonneg (2 * Real.pi)]
  have h2 : Real.sqrt (2 * Real.pi) < 2.509 := by nlinarith [pi_bracket.2]
  have pos : 0 < Real.sqrt (2 * Real.pi) := by positivity
  have lo : 171 / 48 < 15.707 * 0.5693 / Real.sqrt (2 * Real.pi) := by
    apply (lt_div_iff₀ pos).2
    linarith
  have hi : 15.707 * 0.5693 / Real.sqrt (2 * Real.pi) < 171.4 / 48 := by
    apply (div_lt_iff₀ pos).2
    linarith
  exact ⟨by linarith, by linarith, by linarith, by linarith⟩

/-- KL of softmax rows (0,-u) and (0,-v), in log-partition form. -/
noncomputable def binaryKL (u v : ℝ) : ℝ :=
  Real.log (1 + Real.exp (-v)) - Real.log (1 + Real.exp (-u)) +
    (v - u) * (Real.exp (-u) / (1 + Real.exp (-u)))

/-- Keeping the reference probabilities (2/3,1/3), suppressing token two by t
costs at least t/3 minus one half nat. -/
theorem softmax_kl_lower (t : ℝ) :
    t / 3 - 1 / 2 ≤ binaryKL (Real.log 2) (Real.log 2 + t) := by
  unfold binaryKL
  rw [Real.exp_neg (Real.log 2), Real.exp_log (by norm_num)]
  have h := Real.log_nonneg (show 1 ≤ 1 + Real.exp (-(Real.log 2 + t)) by linarith [Real.exp_pos (-(Real.log 2 + t))])
  have k := Real.log_le_sub_one_of_pos (show (0 : ℝ) < 1 + (2 : ℝ)⁻¹ by norm_num)
  linarith

/-- Scores for nine leaders, two competing rows and 501 inactive rows in a binary32 witness. -/
def witnessScore (x : ℚ) (i : Fin 512) : ℚ :=
  if i.val < 9 then 2 else if i.val = 9 then 5 / 8388608
  else if i.val = 10 then 2 * (x - 1) else -1

/-- Round to the binary32 lattice of the binade [1,2) with nearest-even tie breaking. -/
def roundBinadeOne (q : ℚ) : ℚ :=
  let u := 8388608 * q
  let n : ℤ := ⌊u⌋
  if u - n < 1 / 2 ∨ (u - n = 1 / 2 ∧ n % 2 = 0) then n / 8388608
  else (n + 1 : ℚ) / 8388608

/-- The two adjacent binary32 outputs select different tenth experts. Assigning the
challenger a 300-nat shift gives identical greedy IDs and more than 99 nats of KL. -/
theorem one_ulp_top_ten :
    let s := (Finset.range 10)
    let t := insert 10 (Finset.range 9)
    let x : ℚ := 1 + 2 / 8388608
    let y : ℚ := 1 + 3 / 8388608
    let a : ℚ := 1 + 1 / 8388608
    let c : ℚ := 1 / 16777216
    roundBinadeOne (roundBinadeOne (a * a) + c) = x ∧ roundBinadeOne (a * a + c) = y ∧
      s.card = 10 ∧ t.card = 10 ∧ (10 ∉ s ∧ 10 ∈ t) ∧ y - x = 1 / 8388608 ∧
      (∀ i j : Fin 512, i.val ∈ s → j.val ∉ s → witnessScore x j < witnessScore x i) ∧
      (∀ i j : Fin 512, i.val ∈ t → j.val ∉ t → witnessScore y j < witnessScore y i) ∧
      (let gap := fun S : Finset ℕ => Real.log 2 + if 10 ∈ S then 300 else 0
       0 < gap s ∧ 0 < gap t ∧ 99 < binaryKL (gap s) (gap t)) := by
  dsimp
  refine ⟨by norm_num [roundBinadeOne], by norm_num [roundBinadeOne],
    by decide, by decide, ⟨by decide, by decide⟩, by norm_num, ?_, ?_, ?_⟩
  · intro i j hi hj
    simp only [mem_range, not_lt] at hi hj
    unfold witnessScore
    split_ifs <;> first | omega | norm_num
  · intro i j hi hj
    simp only [mem_insert, mem_range, not_or, not_lt] at hi hj
    unfold witnessScore
    split_ifs <;> first | omega | norm_num
  · norm_num
    have h := softmax_kl_lower 300
    have hp := Real.log_pos (show (1 : ℝ) < 2 by norm_num)
    exact ⟨hp, by linarith, by linarith⟩

/-! ## B. Terminal margin and comparison scales -/

/-- The smallest displacement reaching a positive pair gap has norm gap/row-distance. -/
theorem pair_tie_radius (w : E) {Δ : ℝ} (hΔ : 0 ≤ Δ) (hw : w ≠ 0) :
    (∀ v : E, Δ ≤ ⟪w, v⟫ → Δ / ‖w‖ ≤ ‖v‖) ∧
      ∃ v : E, ⟪w, v⟫ = Δ ∧ ‖v‖ = Δ / ‖w‖ := by
  have hp := norm_pos_iff.mpr hw
  refine ⟨fun v hv => (div_le_iff₀ hp).2 (by linarith [real_inner_le_norm w v]), ?_⟩
  refine ⟨(Δ / ‖w‖ ^ 2) • w, ?_, ?_⟩
  · rw [real_inner_smul_right, real_inner_self_eq_norm_sq]
    field_simp
  · rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg hΔ (sq_nonneg _))]
    field_simp

/-- Isotropic one-sigma radius is sqrt(d) times the pair's adversarial relative radius. -/
theorem one_sigma_radius {Δ row hidden d : ℝ} (hr : 0 < row) (hh : 0 < hidden) (hd : 0 < d) :
    Δ / (row * hidden / Real.sqrt d) = Real.sqrt d * (Δ / (row * hidden)) := by
  have := Real.sqrt_pos.2 hd
  field_simp

/-- A uniform logit error below half the smallest winning margin protects every vocabulary row. -/
theorem vocabulary_stability (z e : ι → ℝ) (winner : ι) {Δ r : ℝ}
    (gap : ∀ j, j ≠ winner → Δ ≤ z winner - z j) (err : ∀ j, |e j| ≤ r)
    (budget : 2 * r < Δ) (j : ι) (hj : j ≠ winner) :
    z j + e j < z winner + e winner := by
  linarith [(abs_le.mp (err j)).2, (abs_le.mp (err winner)).1, gap j hj]

/-- An exact bracket for the half-risk radius of the calibrated 48-router curve. -/
theorem router_half_risk :
    (∃ ε : ℝ, 3.5676 * ε ≤ 1 ∧ 1 - (1 - 3.5676 * ε) ^ 48 = 1 / 2) ∧
    ∀ ε : ℝ, 3.5676 * ε ≤ 1 → 1 - (1 - 3.5676 * ε) ^ 48 = 1 / 2 → 0.004 < ε ∧ ε < 0.0041 := by
  constructor
  · let f := fun ε : ℝ => 1 - (1 - 3.5676 * ε) ^ 48
    have h := intermediate_value_Icc (f := f) (by norm_num : (0 : ℝ) ≤ 0.01)
      (by dsimp [f]; fun_prop)
    obtain ⟨ε, hε, hhalf⟩ := h (show 1 / 2 ∈ Set.Icc (f 0) (f 0.01) by constructor <;> norm_num [f])
    exact ⟨ε, by linarith [hε.2], hhalf⟩
  intro ε valid half
  constructor
  · by_contra! h
    have hpow := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 1 - 3.5676 * 0.004)
      (show 1 - 3.5676 * 0.004 ≤ 1 - 3.5676 * ε by linarith) 48
    norm_num at hpow
    linarith
  · by_contra! h
    have hpow := pow_le_pow_left₀ (sub_nonneg.mpr valid)
      (show 1 - 3.5676 * ε ≤ 1 - 3.5676 * 0.0041 by linarith) 48
    norm_num at hpow
    linarith

/-- Exact range test comparing a terminal margin divided by its unit gap deviation
with a specified router radius. -/
theorem sensitivity_band_iff {Δ σ r : ℝ} (hσ : 0 < σ) (hr : 0 < r) :
    (100 ≤ (Δ / σ) / r ∧ (Δ / σ) / r ≤ 500) ↔
      (100 * r * σ ≤ Δ ∧ Δ ≤ 500 * r * σ) := by
  rw [le_div_iff₀ hr, div_le_iff₀ hr, le_div_iff₀ hσ, div_le_iff₀ hσ]

/-- The recorded median lies inside the 100–500 band at half cascade risk.
The minimum and maximum recorded head thresholds lie on opposite sides of the band. -/
theorem qfn_threshold_separation {r : ℝ} (valid : 3.5676 * r ≤ 1)
    (half : 1 - (1 - 3.5676 * r) ^ 48 = 1 / 2) :
    196 < 0.803939 / r ∧ 0.803939 / r < 201 ∧
      0.0290303 / r < 100 ∧ 500 < 12.2917 / r := by
  obtain ⟨lo, hi⟩ := router_half_risk.2 r valid half
  have hr : 0 < r := by linarith
  simp only [lt_div_iff₀ hr, div_lt_iff₀ hr]
  exact ⟨by linarith, by linarith, by linarith, by linarith⟩

/-- Second-moment upper bound on a terminal pair crossing for a finite noise ensemble. -/
theorem pair_tail_budget (S : Finset ι) (mass gap : ι → ℝ) {Δ : ℝ}
    (hm : ∀ i ∈ S, 0 ≤ mass i) (hd : 0 < Δ) :
    (∑ i ∈ S, if Δ ≤ gap i then mass i else 0) ≤ (∑ i ∈ S, mass i * gap i ^ 2) / Δ ^ 2 := by
  apply (le_div_iff₀ (sq_pos_of_pos hd)).2
  rw [sum_mul]
  apply sum_le_sum
  intro i hi
  split_ifs with h
  · exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hd.le h 2) (hm i hi)
  · simpa using mul_nonneg (hm i hi) (sq_nonneg (gap i))

/-! ## C. Directional gains and mixture geometry -/

/-- Directional derivative along y+t v of regularized normalization k y/sqrt(b+‖y‖²).
For RMS normalization k = sqrt(d) and b = d times the stabilizer. -/
theorem rms_directional_derivative (y v : E) (k b : ℝ) (hp : 0 < b + ‖y‖ ^ 2) :
    let D := b + ‖y‖ ^ 2
    HasDerivAt (fun t : ℝ => (k / Real.sqrt (b + ‖y + t • v‖ ^ 2)) • (y + t • v))
      ((k / Real.sqrt D) • (v - (⟪y, v⟫ / D) • y)) 0 := by
  dsimp only
  have line : HasDerivAt (fun t : ℝ => y + t • v) v 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const v).const_add y
  have sqr := line.norm_sq.const_add b
  simp only [zero_smul, add_zero] at sqr
  have hroot := HasDerivAt.sqrt sqr (by simpa using hp.ne')
  have hquot := (hasDerivAt_const (0 : ℝ) k).div hroot (by simpa using (Real.sqrt_pos.2 hp).ne')
  apply (hquot.smul line).congr_deriv
  simp only [Pi.div_apply, zero_smul, add_zero, zero_mul, zero_sub]
  rw [smul_sub, smul_smul, sub_eq_add_neg, ← neg_smul]
  apply congrArg (fun z : ℝ => (k / Real.sqrt (b + ‖y‖ ^ 2)) • v + z • y)
  rw [Real.sq_sqrt hp.le]
  field_simp

/-- A fixed gate/channel map G multiplies the absolute directional gain by at most
its operator norm. k/sqrt(D) is the reciprocal regularized RMS. -/
theorem rms_directional_bound (G : E →L[ℝ] F) (y v : E) {D gain : ℝ}
    (hd : 0 < D) (hy : ‖y‖ ^ 2 ≤ D) (hg : 0 ≤ gain) :
    let Jv := G (gain • (v - (⟪y, v⟫ / D) • y))
    ‖Jv‖ ≤ (‖G‖ * gain) * ‖v‖ ∧
      (∀ ref > 0, y ≠ 0 → ‖Jv‖ / ref ≤ (‖G‖ * gain * ‖y‖ / ref) * (‖v‖ / ‖y‖)) := by
  dsimp only
  let a := ⟪y, v⟫ / D
  have ha : a * D = ⟪y, v⟫ := div_mul_cancel₀ _ hd.ne'
  have contract : ‖v - a • y‖ ≤ ‖v‖ := by
    have eq := norm_sub_sq_real v (a • y)
    rw [real_inner_smul_right, real_inner_comm y v, norm_smul, Real.norm_eq_abs,
      mul_pow, sq_abs] at eq
    nlinarith [mul_nonneg (sq_nonneg a) (sub_nonneg.mpr hy),
      congrArg (fun z => a * z) ha, norm_nonneg v]
  have bound : ‖G (gain • (v - a • y))‖ ≤ (‖G‖ * gain) * ‖v‖ := calc
    _ ≤ ‖G‖ * ‖gain • (v - a • y)‖ := G.le_opNorm _
    _ ≤ _ := by rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hg, mul_assoc]; gcongr
  refine ⟨bound, ?_⟩
  intro ref href hne
  convert div_le_div_of_nonneg_right bound href.le using 1
  field_simp [norm_ne_zero_iff.mpr hne]

/-- Linear projection converts relative error exactly by the ratio of directional
stretch to signal stretch, with no isometry assumption. -/
theorem projection_relative_gain (W : E →ₗ[ℝ] F) (y e : E) (hy : y ≠ 0) (he : e ≠ 0)
    (hw : W y ≠ 0) :
    ‖W (y + e) - W y‖ / ‖W y‖ =
      ((‖W e‖ / ‖e‖) / (‖W y‖ / ‖y‖)) * (‖e‖ / ‖y‖) := by
  rw [map_add, add_sub_cancel_left]
  field_simp [norm_ne_zero_iff.mpr hy, norm_ne_zero_iff.mpr he, norm_ne_zero_iff.mpr hw]

/-- Coordinate projection of a Euclidean unit signal of stretch 0.189 and a unit
error on the surviving axis realizes the reciprocal gain exactly. -/
theorem qsa_projection_witness :
    ∃ y e : EuclideanSpace ℝ (Fin 2), ‖y‖ = 1 ∧ ‖e‖ = 1 ∧ |y 0| = 0.189 ∧
      |e 0| = 1 ∧ (|e 0| / |y 0|) / (‖e‖ / ‖y‖) = 1000 / 189 := by
  let y : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![0.189, Real.sqrt (1 - 0.189 ^ 2)]
  let e : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![1, 0]
  have unitY : ‖y‖ = 1 := by
    have h := EuclideanSpace.real_norm_sq_eq y
    simp [y, Fin.sum_univ_two, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 1 - 0.189 ^ 2)] at h
    rcases h with h | h
    · exact h
    · change ‖y‖ = -1 at h
      linarith [norm_nonneg y]
  have unitE : ‖e‖ = 1 := by
    have h := EuclideanSpace.real_norm_sq_eq e
    simp [e, Fin.sum_univ_two] at h
    rcases h with h | h
    · exact h
    · change ‖e‖ = -1 at h
      linarith [norm_nonneg e]
  refine ⟨y, e, unitY, unitE, by norm_num [y], by norm_num [e], ?_⟩
  rw [unitY, unitE]
  norm_num [y, e]

/-- Pythagoras for a weighted family of pairwise orthogonal routed outputs. -/
theorem orthogonal_expert_energy (S : Finset ι) (w : ι → ℝ) (y : ι → E)
    (orth : ∀ i ∈ S, ∀ j ∈ S, i ≠ j → ⟪y i, y j⟫ = 0) :
    ‖∑ i ∈ S, w i • y i‖ ^ 2 = ∑ i ∈ S, w i ^ 2 * ‖y i‖ ^ 2 := by
  classical
  rw [← real_inner_self_eq_norm_sq, sum_inner]
  apply sum_congr rfl
  intro i hi
  rw [inner_sum, sum_eq_single i]
  · rw [real_inner_smul_left, real_inner_smul_right, real_inner_self_eq_norm_sq]; ring
  · intro j hj hji
    simp [real_inner_smul_left, real_inner_smul_right, orth i hi j hj hji.symm]
  · simp [hi]

/-- Equal-norm orthogonal signals cancel by the weight L2 norm. A common unit bias
is amplified by its reciprocal, while orthogonal unit noise has exactly unit relative
gain. The same identity in the RMS Hilbert space covers zero cross moments. -/
theorem expert_bias_vs_noise (S : Finset ι) (w : ι → ℝ) (y noise : ι → E) (bias : E)
    (hb : ‖bias‖ = 1) (hw : ∑ i ∈ S, w i = 1) (pos : 0 < ∑ i ∈ S, w i ^ 2)
    (unit : ∀ i ∈ S, ‖y i‖ = 1 ∧ ‖noise i‖ = 1)
    (orth : ∀ i ∈ S, ∀ j ∈ S, i ≠ j → ⟪y i, y j⟫ = 0 ∧ ⟪noise i, noise j⟫ = 0) :
    ‖∑ i ∈ S, w i • bias‖ / ‖∑ i ∈ S, w i • y i‖ = 1 / Real.sqrt (∑ i ∈ S, w i ^ 2) ∧
    ‖∑ i ∈ S, w i • noise i‖ / ‖∑ i ∈ S, w i • y i‖ = 1 := by
  have magnitude (z : ι → E) (hu : ∀ i ∈ S, ‖z i‖ = 1)
      (ho : ∀ i ∈ S, ∀ j ∈ S, i ≠ j → ⟪z i, z j⟫ = 0) :
      ‖∑ i ∈ S, w i • z i‖ = Real.sqrt (∑ i ∈ S, w i ^ 2) := by
    rw [← Real.sqrt_sq (norm_nonneg _), orthogonal_expert_energy S w z ho]
    congr 1
    exact sum_congr rfl fun i hi => by rw [hu i hi]; ring
  rw [← sum_smul, hw, one_smul, hb,
    magnitude y (fun i hi => (unit i hi).1) (fun i hi j hj h => (orth i hi j hj h).1),
    magnitude noise (fun i hi => (unit i hi).2) (fun i hi j hj h => (orth i hi j hj h).2),
    div_self (Real.sqrt_pos.2 pos).ne']
  exact ⟨rfl, rfl⟩

/-- Along an actual serial path, local error gains multiply in propagation order. -/
theorem path_gain_chain {x y z u A B C : ℝ} (hA : y ≤ A * x)
    (hB : z ≤ B * y) (hC : u ≤ C * z) (b : 0 ≤ B) (c : 0 ≤ C) :
    u ≤ C * B * A * x := by
  calc
    u ≤ C * (B * (A * x)) := hC.trans (mul_le_mul_of_nonneg_left
      (hB.trans (mul_le_mul_of_nonneg_left hA b)) c)
    _ = _ := by ring

/-! ## D. Stage allocation and obstructions -/

omit [InnerProductSpace ℝ E] in
/-- A sum of propagated errors meets the target whenever the weighted ledger fits. -/
theorem propagated_error_budget (S : Finset ι) (e : ι → E) (A ε : ι → ℝ) {target : ℝ}
    (site : ∀ i ∈ S, ‖e i‖ ≤ A i * ε i) (budget : ∑ i ∈ S, A i * ε i ≤ target) :
    ‖∑ i ∈ S, e i‖ ≤ target := (norm_sum_le ..).trans ((sum_le_sum site).trans budget)

/-- Positive cost scales give dual weighted quadratic budgets on gains and precision. -/
theorem weighted_quadratic_budget (S : Finset ι) (A ε scale : ι → ℝ)
    (hs : ∀ i ∈ S, 0 < scale i) :
    ∑ i ∈ S, A i * ε i ≤ Real.sqrt (∑ i ∈ S, (A i / scale i) ^ 2) *
      Real.sqrt (∑ i ∈ S, (scale i * ε i) ^ 2) := by
  calc
    _ = ∑ i ∈ S, (A i / scale i) * (scale i * ε i) :=
      sum_congr rfl fun i hi => by field_simp [(hs i hi).ne']
    _ ≤ _ := Real.sum_mul_le_sqrt_mul_sqrt _ _ _

/-- Assign fractions of a common target inversely to positive site gains. -/
theorem linear_budget_split (S : Finset ι) (A ε share : ι → ℝ) {target : ℝ} (ht : 0 ≤ target)
    (ha : ∀ i ∈ S, 0 < A i) (total : ∑ i ∈ S, share i ≤ 1)
    (split : ∀ i ∈ S, ε i ≤ share i * target / A i) : ∑ i ∈ S, A i * ε i ≤ target := by
  calc
    _ ≤ ∑ i ∈ S, share i * target := sum_le_sum fun i hi => by
      simpa [mul_comm (A i)] using (le_div_iff₀ (ha i hi)).mp (split i hi)
    _ = (∑ i ∈ S, share i) * target := (sum_mul ..).symm
    _ ≤ _ := by simpa using mul_le_mul_of_nonneg_right total ht

private theorem risk_caps {ε cap τ : ℝ} (hε : 0 ≤ ε) (hc : ε ≤ cap)
    (hτ : 0.029 ≤ τ) (valid : 3.5676 * ε ≤ 1) :
    1 - (1 - 3.5676 * ε) ^ 48 ≤ min 1 (171.2448 * cap) ∧
      (ε / τ) ^ 2 ≤ (cap / 0.029) ^ 2 := by
  have h := (compound_sandwich 48 (mul_nonneg (by norm_num : (0 : ℝ) ≤ 3.5676) hε) valid).2
  norm_num at h
  constructor
  · exact le_min (by linarith [sq_nonneg ((1 - 3.5676 * ε) ^ 24), pow_mul (1 - 3.5676 * ε) 24 2])
      (by linarith)
  · apply pow_le_pow_left₀ (div_nonneg hε (by linarith))
    exact div_le_div₀ (by linarith) hc (by norm_num) hτ

/-- FP16 at a router-input relative-error cap 0.000208 and a terminal pair threshold
of at least 0.029. The two bounds use the calibrated cascade and the second moment. -/
theorem fp16_risk {ε τ : ℝ} (h : 0 ≤ ε) (cap : ε ≤ 0.000208) (head : 0.029 ≤ τ) :
    1 - (1 - 3.5676 * ε) ^ 48 ≤ 0.0357 ∧ (ε / τ) ^ 2 ≤ 0.000052 := by
  have b := risk_caps h cap head (by linarith)
  norm_num at b
  constructor <;> linarith

/-- BF16 at a relative-error cap 0.00167 under the same two models. -/
theorem bf16_risk {ε τ : ℝ} (h : 0 ≤ ε) (cap : ε ≤ 0.00167) (head : 0.029 ≤ τ) :
    1 - (1 - 3.5676 * ε) ^ 48 ≤ 0.286 ∧ (ε / τ) ^ 2 ≤ 0.00332 := by
  have b := risk_caps h cap head (by linarith)
  norm_num at b
  constructor <;> linarith

/-- Q8 at 44 dB or better, rounded up to a 0.00631 error cap. Use monotonicity of
the exact compound because the linear upper bound already exceeds one. -/
theorem q8_risk {ε τ : ℝ} (h : 0 ≤ ε) (cap : ε ≤ 0.00631) (head : 0.029 ≤ τ) :
    1 - (1 - 3.5676 * ε) ^ 48 ≤ 0.666 ∧ (ε / τ) ^ 2 ≤ 0.0474 := by
  have b := risk_caps h cap head (by linarith)
  have hp := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 1 - 3.5676 * 0.00631)
    (show 1 - 3.5676 * 0.00631 ≤ 1 - 3.5676 * ε by linarith) 48
  norm_num at b hp
  constructor <;> linarith

/-- For any KL target there are positive greedy gaps exceeding it in divergence, and
two deterministic streams with 64 matching IDs, followed by alternation versus an absorbing ID. -/
theorem finite_greedy_obstruction (K : ℝ) :
    (∃ u v, 0 < u ∧ 0 < v ∧ K < binaryKL u v) ∧
    ∃ a b : ℕ → ℕ, (∀ n < 64, a n = b n) ∧
      (∀ n ≥ 64, a n ≠ b n ∧ a (n + 1) ≠ a n ∧ b n = 0 ∧ b (n + 1) = 0) := by
  have hp := Real.log_pos (show (1 : ℝ) < 2 by norm_num)
  refine ⟨⟨Real.log 2, Real.log 2 + 3 * (|K| + 1), hp, by positivity, ?_⟩,
    ⟨fun n => n % 2 + 1, fun n => if n < 64 then n % 2 + 1 else 0, ?_, ?_⟩⟩
  · linarith [softmax_kl_lower (3 * (|K| + 1)), le_abs_self K]
  · intro n hn
    simp [hn]
  · intro n hn
    have hn' : ¬ n + 1 < 64 := by omega
    simp [Nat.not_lt.mpr hn, hn']
    omega

end MLResearch.QFNRouterCascadeAndAmplificationBudget
