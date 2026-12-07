/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.SparseSwiGLUAndMoEGauge
import MLResearch.HyperConnectionAndTerminalPrefill

/-!
# Four-branch HC projection bounds and Llaminar traffic

The projection and sensitivity identities use real arithmetic. Branch centering takes
place after RMS normalization and before learned gains. The byte ledgers use the
ordinary execution path and weight formats specified in the audit of Llaminar
revision `b175b9e5`. Operand traffic, weight footprint, and allocation extent have
distinct units of accounting.
-/

namespace MLResearch.HCCentroidAndRMSNormBounds

open Finset Matrix
open WithLp (toLp)
open GDNContractiveQuantAndDecay (sigmoid)
open HyperConnectionAndTerminalPrefill (hcMix hc_mix_global_sensitivity)
open SparseSwiGLUAndMoEGauge (silu silu_lipschitz)
open scoped Matrix.Norms.L2Operator

noncomputable section

variable {H R : ℕ} {ι : Type*}

/-- Euclidean length of a finite family of real coordinates. -/
def l2Norm [Fintype ι] (x : ι → ℝ) : ℝ := ‖toLp 2 x‖

private theorem l2_nonneg [Fintype ι] (x : ι → ℝ) : 0 ≤ l2Norm x := norm_nonneg _

private theorem l2_sq [Fintype ι] (x : ι → ℝ) : l2Norm x ^ 2 = ∑ i, x i ^ 2 :=
  EuclideanSpace.real_norm_sq_eq (toLp 2 x)

/-- Denominator of branch RMS normalization at width `H`. -/
def rmsRadius (ε : ℝ) (x : Fin H → ℝ) : ℝ := √((∑ i, x i ^ 2) / H + ε)

/-- Gain-free, independently normalized branch coordinates. -/
def normVec (ε : ℝ) (x : Fin H → ℝ) (i : Fin H) : ℝ := x i / rmsRadius ε x

/-- Mean of the four normalized branches. -/
def centroid (h : Fin 4 → Fin H → ℝ) : Fin H → ℝ := (1 / 4 : ℝ) • ∑ b, h b

/-- Departure of one normalized branch from the common centroid. -/
def residual (h : Fin 4 → Fin H → ℝ) (b : Fin 4) : Fin H → ℝ := h b - centroid h

/-- A projection block with its branch gain folded into the columns. -/
def foldedWeight (D : Matrix (Fin R) (Fin H) ℝ) (γ : Fin H → ℝ) := D * diagonal γ

/-- Offline column scaling implements the original gain-then-project operation. -/
theorem gain_fold_mul_vec (D : Matrix (Fin R) (Fin H) ℝ) (γ h : Fin H → ℝ) :
    D *ᵥ (fun i => γ i * h i) = foldedWeight D γ *ᵥ h := by
  rw [foldedWeight, ← mulVec_mulVec]
  congr 1
  funext i
  exact (mulVec_diagonal γ h i).symm

/-- The four residuals have zero sum at every feature. -/
theorem centroid_residual_sum (h : Fin 4 → Fin H → ℝ) : ∑ b, residual h b = 0 := by
  ext i
  simp [residual, centroid, Finset.sum_sub_distrib, Finset.sum_apply]

/-- This identity applies independently to the HC down and injection projection banks. -/
theorem centroid_projection_decomposition (D : Fin 4 → Matrix (Fin R) (Fin H) ℝ)
    (γ h : Fin 4 → Fin H → ℝ) :
    (∑ b, D b *ᵥ (fun i => γ b i * h b i)) =
      (∑ b, foldedWeight (D b) (γ b)) *ᵥ centroid h +
        ∑ b, foldedWeight (D b) (γ b) *ᵥ residual h b := by
  simp_rw [gain_fold_mul_vec, residual, mulVec_sub]
  rw [sum_mulVec, sum_sub_distrib, add_sub_cancel]

/-- Replicated layer-zero embeddings give one projection input even with unequal gains. -/
theorem layer_zero_projection_collapse (D : Fin 4 → Matrix (Fin R) (Fin H) ℝ)
    (γ t : Fin 4 → Fin H → ℝ) (e : Fin H → ℝ) (ε : ℝ) (ht : ∀ b, t b = e) :
    let h := fun b => normVec ε (t b)
    (∀ b, h b = h 0) ∧ (∀ b, residual h b = 0) ∧
      (∑ b, D b *ᵥ (fun i => γ b i * h b i)) =
        (∑ b, foldedWeight (D b) (γ b)) *ᵥ h 0 := by
  dsimp only
  have he : t = fun _ => e := funext ht
  subst t
  refine ⟨fun _ => rfl, fun b => ?_, ?_⟩
  · ext i
    simp [residual, centroid]
  · simp_rw [gain_fold_mul_vec, sum_mulVec]

/-- Dense and collapsed D plus J cost two FLOPs per MAC and four bytes per FP32 weight. -/
theorem layer_zero_projection_ledger :
    2 * (320 + 4) * (4 * 2560) = 6635520 ∧ 2 * (320 + 4) * 2560 = 1658880 ∧
    4 * (320 + 4) * (4 * 2560) = 13271040 ∧ 4 * (320 + 4) * 2560 = 3317760 ∧
    4 * 1658880 = 6635520 ∧ 4 * 3317760 = 13271040 := by decide

/-- A sum of per-block bounds certifies the Euclidean error of any omitted subset. -/
theorem omitted_branch_l2_bound (S : Finset (Fin 4)) (W : Fin 4 → Matrix (Fin R) (Fin H) ℝ)
    (δ : Fin 4 → Fin H → ℝ) (C : Fin 4 → ℝ)
    (hC : ∀ b ∈ S, ∀ v, l2Norm (W b *ᵥ v) ≤ C b * l2Norm v) :
    l2Norm (∑ b ∈ S, W b *ᵥ δ b) ≤ ∑ b ∈ S, C b * l2Norm (δ b) := by
  unfold l2Norm
  rw [WithLp.toLp_sum]
  exact (norm_sum_le ..).trans (sum_le_sum fun b hb => hC b hb _)

/-- A test against the computed output certifies error relative to the true output.
The inequality also holds when the true output is zero. -/
theorem relative_error_certificate {V : Type*} [SeminormedAddCommGroup V] (y yTilde : V)
    {E τ : ℝ} (hτ : 0 ≤ τ) (herr : ‖y - yTilde‖ ≤ E)
    (htest : (1 + τ) * E ≤ τ * ‖yTilde‖) : ‖y - yTilde‖ ≤ τ * ‖y‖ := by
  have htri : ‖yTilde‖ ≤ ‖y‖ + E := by
    calc
      _ ≤ ‖yTilde - y‖ + ‖y‖ := by simpa using norm_add_le (yTilde - y) y
      _ ≤ _ := by rw [norm_sub_rev]; linarith
  linarith only [herr, htest, mul_le_mul_of_nonneg_left htri hτ]

/-! ## The RMS lift -/

/-- Length of the lifted vector obtained by appending the common coordinate `√(H ε)`. -/
def liftedRadius (ε : ℝ) (x : Fin H → ℝ) : ℝ := √((∑ i, x i ^ 2) + H * ε)

private theorem lifted_pos {ε : ℝ} (hH : 0 < H) (hε : 0 < ε) (x : Fin H → ℝ) :
    0 < liftedRadius ε x := by
  unfold liftedRadius
  positivity

/-- Exact squared distance split into the radial difference and the angular term in
the lifted space. The last square is the contribution of the appended coordinate. -/
theorem lifted_rms_identity {ε : ℝ} (hH : 0 < H) (hε : 0 < ε) (x y : Fin H → ℝ) :
    let a := liftedRadius ε x
    let b := liftedRadius ε y
    let c := √((H : ℝ) * ε)
    (∑ i, (x i - y i) ^ 2) = (a - b) ^ 2 +
      a * b * ((∑ i, (x i / a - y i / b) ^ 2) + (c / a - c / b) ^ 2) := by
  intro a b c
  have ha := (lifted_pos hH hε x).ne'
  have hb := (lifted_pos hH hε y).ne'
  have hc : c ^ 2 = H * ε := Real.sq_sqrt (by positivity)
  have hax : a ^ 2 = (∑ i, x i ^ 2) + H * ε := Real.sq_sqrt (by positivity)
  have hby : b ^ 2 = (∑ i, y i ^ 2) + H * ε := Real.sq_sqrt (by positivity)
  have coord (u v : ℝ) : a * b * (u / a - v / b) ^ 2 =
      (u - v) ^ 2 + (b / a - 1) * u ^ 2 + (a / b - 1) * v ^ 2 := by
    change a ≠ 0 at ha
    change b ≠ 0 at hb
    field_simp
    ring
  rw [mul_add, mul_sum]
  simp_rw [coord, sum_add_distrib, ← mul_sum]
  rw [sub_self, zero_pow (by decide : 2 ≠ 0), zero_add, hc]
  have hrad : (a - b) ^ 2 + (b / a - 1) * a ^ 2 + (a / b - 1) * b ^ 2 = 0 := by
    field_simp [show a ≠ 0 from ha, show b ≠ 0 from hb]
    ring
  rw [hax, hby] at hrad
  linarith only [hrad]

private theorem lift_scale (ε : ℝ) (hH : 0 < H) (x : Fin H → ℝ) :
    liftedRadius ε x = √(H : ℝ) * rmsRadius ε x := by
  rw [liftedRadius, rmsRadius, ← Real.sqrt_mul (by positivity)]
  congr 1
  field_simp [show (H : ℝ) ≠ 0 by positivity]

/-- Dropping the radial square and the appended coordinate gives the two-radius
bound. The epsilon floor then gives the uniform Lipschitz constant. -/
theorem rms_norm_lipschitz {ε : ℝ} (hH : 0 < H) (hε : 0 < ε) (x y : Fin H → ℝ) :
    let d := √(∑ i, (x i - y i) ^ 2)
    √(∑ i, (normVec ε x i - normVec ε y i) ^ 2) ≤ d / √(rmsRadius ε x * rmsRadius ε y) ∧
      d / √(rmsRadius ε x * rmsRadius ε y) ≤ d / √ε := by
  intro d
  let a := liftedRadius ε x
  let b := liftedRadius ε y
  let c := √((H : ℝ) * ε)
  have ha : 0 < a := lifted_pos hH hε x
  have hb : 0 < b := lifted_pos hH hε y
  have floor (v : Fin H → ℝ) : √ε ≤ rmsRadius ε v := by
    apply Real.sqrt_le_sqrt
    exact le_add_of_nonneg_left (by positivity)
  have hr (v : Fin H → ℝ) : 0 < rmsRadius ε v := (Real.sqrt_pos.2 hε).trans_le (floor v)
  have scale (v : Fin H → ℝ) (i : Fin H) :
      normVec ε v i = √(H : ℝ) * (v i / liftedRadius ε v) := by
    rw [normVec, lift_scale ε hH]
    field_simp [show √(H : ℝ) ≠ 0 by positivity, (hr v).ne']
  have coeff : rmsRadius ε x * rmsRadius ε y * √(H : ℝ) ^ 2 = a * b := by
    rw [show a = _ from lift_scale ε hH x, show b = _ from lift_scale ε hH y]
    ring
  have energy : (rmsRadius ε x * rmsRadius ε y) * (∑ i, (normVec ε x i - normVec ε y i) ^ 2) =
      a * b * ∑ i, (x i / a - y i / b) ^ 2 := by
    simp_rw [scale, ← mul_sub, mul_pow, ← mul_sum]
    rw [← mul_assoc, coeff]
  have angular : a * b * (∑ i, (x i / a - y i / b) ^ 2) ≤ ∑ i, (x i - y i) ^ 2 := by
    have hi := lifted_rms_identity hH hε x y
    change _ = (a - b) ^ 2 + a * b * (_ + (c / a - c / b) ^ 2) at hi
    linarith only [hi, sq_nonneg (a - b), mul_nonneg (mul_pos ha hb).le (sq_nonneg (c / a - c / b))]
  constructor
  · apply (le_div_iff₀ (Real.sqrt_pos.2 (mul_pos (hr x) (hr y)))).2
    rw [mul_comm, ← Real.sqrt_mul (mul_pos (hr x) (hr y)).le, energy]
    exact Real.sqrt_le_sqrt angular
  · apply div_le_div_of_nonneg_left (Real.sqrt_nonneg _) (Real.sqrt_pos.2 hε)
    apply Real.sqrt_le_sqrt
    calc
      ε = √ε * √ε := (Real.mul_self_sqrt hε.le).symm
      _ ≤ _ := mul_le_mul (floor x) (floor y) (Real.sqrt_nonneg _) (hr x).le

/-! ## Propagating projection error through the HC gates -/

private theorem l2_le_of_coord [Fintype ι] {f g : ι → ℝ} {C : ℝ} (hC : 0 ≤ C)
    (h : ∀ i, |f i| ≤ C * |g i|) : l2Norm f ≤ C * l2Norm g := by
  apply (sq_le_sq₀ (l2_nonneg _) (mul_nonneg hC (l2_nonneg _))).mp
  rw [l2_sq, mul_pow, l2_sq, mul_sum]
  exact sum_le_sum fun i _ => by
    simpa only [mul_pow, sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (h i) 2

/-- Injection gate on one unscaled projection logit. -/
def injectGate (z : ℝ) : ℝ := 2 * sigmoid (z / 4)

/-- Input division by four and output doubling give the scalar injection constant. -/
theorem inject_gate_lipschitz (z z₀ : ℝ) :
    |injectGate z - injectGate z₀| ≤ (1 / 8) * |z - z₀| := by
  have h : |sigmoid (z / 4) - sigmoid (z₀ / 4)| ≤ (1 / 4) * |z / 4 - z₀ / 4| := by
    simpa only [sigmoid, one_div, QSAExactQuantizedRoundingSkip.sigmoid] using
      QSAExactQuantizedRoundingSkip.sigmoid_lipschitz_quarter (z / 4) (z₀ / 4)
  rw [← sub_div, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 4)] at h
  rw [injectGate, injectGate, ← mul_sub, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  linarith only [h]

/-- The same injection constant holds for the whole four-branch gate vector. -/
theorem inject_l2_lipschitz (z z₀ : Fin 4 → ℝ) :
    l2Norm (fun b => injectGate (z b) - injectGate (z₀ b)) ≤ (1 / 8) * l2Norm (z - z₀) :=
  l2_le_of_coord (by norm_num) fun b => inject_gate_lipschitz (z b) (z₀ b)

/-- At fixed output the write difference is an outer product. Its Frobenius norm
is the Euclidean length of its branch-by-feature entries. -/
theorem fixed_output_write_bound (o : Fin H → ℝ) (z z₀ : Fin 4 → ℝ) :
    l2Norm (fun p : Fin 4 × Fin H => injectGate (z p.1) * o p.2 - injectGate (z₀ p.1) * o p.2) ≤
      l2Norm o * (1 / 8) * l2Norm (z - z₀) := by
  let Δ := fun b => injectGate (z b) - injectGate (z₀ b)
  calc
    _ = l2Norm Δ * l2Norm o := by
      apply (sq_eq_sq₀ (l2_nonneg _) (mul_nonneg (l2_nonneg _) (l2_nonneg _))).mp
      rw [l2_sq, mul_pow, l2_sq, l2_sq, Fintype.sum_prod_type]
      simp only [← sub_mul, mul_pow, ← mul_sum, ← sum_mul, Δ]
    _ ≤ ((1 / 8) * l2Norm (z - z₀)) * l2Norm o :=
      mul_le_mul_of_nonneg_right (inject_l2_lipschitz z z₀) (norm_nonneg _)
    _ = _ := by ring

/-- Each feature reads the four fixed normalized inputs using its four up-projection logits. -/
def hcRead (n : Fin H → Fin 4 → ℝ) (U : Matrix (Fin H × Fin 4) (Fin R) ℝ)
    (d : Fin R → ℝ) (i : Fin H) : ℝ :=
  hcMix (n i) (fun b => (U *ᵥ (fun k => silu (d k / 4))) (i, b))

private theorem mix_l2_bound (n z w : Fin 4 → ℝ) :
    |hcMix n z - hcMix n w| ≤ (1 / 16) * (l2Norm n * l2Norm (z - w)) := by
  apply (hc_mix_global_sensitivity n z w).trans
  apply mul_le_mul_of_nonneg_left _ (by norm_num)
  have cs := Real.sum_mul_le_sqrt_mul_sqrt univ (fun b => |n b|) (fun b => |(z - w) b|)
  simp only [sq_abs, ← l2_sq, Real.sqrt_sq (l2_nonneg _)] at cs
  simpa only [Pi.sub_apply] using cs

private theorem row_lengths_eq (v : Fin H × Fin 4 → ℝ) :
    l2Norm (fun i => l2Norm (fun b => v (i, b))) = l2Norm v := by
  apply (sq_eq_sq₀ (l2_nonneg _) (l2_nonneg _)).mp
  simp only [l2_sq, Fintype.sum_prod_type]

/-- Euclidean error of the complete HC read at fixed normalized inputs. Each feature's
four inputs have length at most `M`, and `‖U‖` is the Euclidean operator norm. -/
theorem hc_down_to_read_bound (n : Fin H → Fin 4 → ℝ) (U : Matrix (Fin H × Fin 4) (Fin R) ℝ)
    (d d₀ : Fin R → ℝ) {M E : ℝ} (hM : 0 ≤ M) (henv : ∀ i, l2Norm (n i) ≤ M)
    (hd : l2Norm (d - d₀) ≤ E) :
    l2Norm (hcRead n U d - hcRead n U d₀) ≤ (M / 16) * ‖U‖ * (11 / 10) * (E / 4) := by
  let act (v : Fin R → ℝ) := fun k => silu (v k / 4)
  let logits (v : Fin R → ℝ) := U *ᵥ act v
  let diff := logits d - logits d₀
  have hact : l2Norm (act d - act d₀) ≤ ((11 / 10) / 4) * l2Norm (d - d₀) := by
    apply l2_le_of_coord (by norm_num)
    intro k
    have h := silu_lipschitz (d k / 4) (d₀ k / 4)
    rw [← sub_div, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 4)] at h
    change |silu (d k / 4) - silu (d₀ k / 4)| ≤ _ * |d k - d₀ k|
    linarith only [h]
  have hup : l2Norm diff ≤ ‖U‖ * l2Norm (act d - act d₀) := by
    change l2Norm (U *ᵥ act d - U *ᵥ act d₀) ≤ _
    rw [← mulVec_sub]
    exact U.l2_opNorm_mulVec (toLp 2 _)
  calc
    _ ≤ (M / 16) * l2Norm (fun i => l2Norm (fun b => diff (i, b))) := by
      apply l2_le_of_coord (by positivity)
      intro i
      rw [abs_of_nonneg (l2_nonneg (fun b => diff (i, b)))]
      calc
        _ ≤ (1 / 16) * (l2Norm (n i) * l2Norm (fun b => diff (i, b))) :=
          mix_l2_bound (n i) (fun b => logits d (i, b)) (fun b => logits d₀ (i, b))
        _ ≤ (1 / 16) * (M * l2Norm (fun b => diff (i, b))) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (henv i) (l2_nonneg _)) (by norm_num)
        _ = _ := by ring
    _ = (M / 16) * l2Norm diff := by rw [row_lengths_eq]
    _ ≤ (M / 16) * (‖U‖ * (((11 / 10) / 4) * E)) := by
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      exact hup.trans (mul_le_mul_of_nonneg_left
        (hact.trans (mul_le_mul_of_nonneg_left hd (by norm_num))) (norm_nonneg _))
    _ = _ := by ring

/-! ## Reuse across different projections -/

/-- Updating a cached attention projection with its own delta leaves exactly the
attention-minus-FFN matrix mismatch on the next input. -/
theorem cross_sublayer_delta_error (A F : Matrix (Fin R) (Fin H) ℝ) (n nNext : Fin H → ℝ) :
    A *ᵥ n + A *ᵥ (nNext - n) - F *ᵥ nNext = (A - F) *ᵥ nNext := by
  rw [mulVec_sub, sub_mulVec, add_sub_cancel]

/-- Zero attention and identity FFN projection give nonzero error for every nonzero next input. -/
theorem cross_sublayer_delta_counterexample (n nNext : Fin H → ℝ) (hn : nNext ≠ 0) :
    (0 : Matrix (Fin H) (Fin H) ℝ) *ᵥ n + (0 : Matrix (Fin H) (Fin H) ℝ) *ᵥ (nNext - n) -
      (1 : Matrix (Fin H) (Fin H) ℝ) *ᵥ nNext ≠ 0 := by
  simpa using hn

/-! ## Ordinary-path byte ledgers for revision `b175b9e5` -/

/-- Logical HC operand bytes per sublayer, terminal row, token per rank, and token at TP4. -/
theorem ordinary_hc_operand_ledger :
    9 * 40960 + 4 * 1280 + 2 * 10240 + 2 * 16 = 394272 ∧
    6 * 40960 + 4 * 1280 + 10240 = 261120 ∧
    96 * 394272 + 261120 = 38111232 ∧ 4 * 38111232 = 152444928 := by decide

/-- The 96 standalone writes read and write the trunk. The 97 readers scan it once or twice. -/
theorem ordinary_trunk_ledger :
    2 * 96 + 97 = 289 ∧ 289 * 40960 = 11837440 ∧
    2 * 96 + 2 * 97 = 386 ∧ 386 * 40960 = 15810560 := by decide

/-- Ordinary PLE bank, two copies, ownership-swap saving, and one-row ring payload saving. -/
theorem ple_history_commit_ledger :
    9 * 40960 + 8 = 368648 ∧ 4 * 368648 = 1474592 ∧ 1474592 - 2 * 368648 = 737296 ∧
    40960 + 4 = 40964 ∧ 1474592 - 2 * 40964 = 1392664 := by decide

/-- Q8_0 down/up use 34 bytes per 32 weights. Gains and injection use FP32.
The model has 96 ordinary sublayers and one terminal reader without injection. -/
theorem replicated_hc_weight_ledger :
    2 * (320 * 10240 / 32) * 34 + 4 * 10240 = 7004160 ∧
    7004160 + 4 * (4 * 10240) = 7168000 ∧
    96 * 7168000 + 7004160 = 695132160 ∧ (4 - 1) * 695132160 = 2085396480 := by decide

/-- Reserved GDN output partials at capacity 512, with the row cap of 128. -/
theorem dead_gdn_scratch_ledger : 2 * min 512 128 * 10240 = 2621440 := by decide

/-- Selecting the last terminal row before ordinary HC saves the other rows' operand bytes. -/
theorem terminal_row_trim_saving (m : ℕ) :
    m * 261120 - 261120 = (m - 1) * 261120 := by rw [Nat.sub_mul, one_mul]

/-- One FP32 row submitted by the grouped AllReduce costs twice its BF16 ledger entry. -/
theorem bf16_allreduce_pricing_ledger :
    2560 * 4 = 10240 ∧ 2560 * 2 = 5120 ∧ 10240 = 2 * 5120 := by decide

/-- Static QSA output-projection allocation and two-plane extent, in row units. -/
theorem qsa_split_extent_witness :
    3 * min 1024 256 = 768 ∧ 1024 + 1 = 1025 ∧ 3 * min 1024 256 < 1024 + 1 := by decide

/-- Static router allocation and seven-plane extent, in row units. The last plane
contains 128 live rows at a capacity stride of 512. -/
theorem hcffn_split_extent_witness :
    max (5 * 512) (20 * min 512 128) = 2560 ∧ 6 * 512 + 128 = 3200 ∧
    max (5 * 512) (20 * min 512 128) < 6 * 512 + 128 := by decide

end

end MLResearch.HCCentroidAndRMSNormBounds
