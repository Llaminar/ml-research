/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.QFNGQASharedKVAndCalibratedCompression
import MLResearch.MoEPrefetchAndExactSuperaccumulators
import MLResearch.QSAMoonshotHadamardQuant

/-! # Per-owner value shifts on a fixed selected attention row -/

namespace MLResearch.QFNValueMeanCenteringAndCompression

open Finset
open VLMTokenMergingAndMRoPE (attentionMean)
open MoEPrefetchAndExactSuperaccumulators (roundBinary32)

variable {ι β E : Type*} {n : ℕ}

section Recovery

variable [AddCommGroup E] [Module ℝ E]

/-- Unit total weight suffices, even for signed weights. -/
theorem normalized_shift (s : Finset ι) (p : ι → ℝ) (v : ι → E) (μ : E)
    (hp : ∑ j ∈ s, p j = 1) :
    ∑ j ∈ s, p j • v j = μ + ∑ j ∈ s, p j • (v j - μ) := by
  simp [smul_sub, sum_sub_distrib, ← sum_smul, hp]

/-- Restore a static owner mean after the online row's final normalization. -/
theorem online_shift (s : Finset ι) (w : ι → ℝ) (v : ι → E) (μ : E)
    (hz : 0 < ∑ j ∈ s, w j) :
    (∑ j ∈ s, w j)⁻¹ • (∑ j ∈ s, w j • (v j - μ)) + μ =
      (∑ j ∈ s, w j)⁻¹ • (∑ j ∈ s, w j • v j) := by
  simp [smul_sub, sum_sub_distrib, ← sum_smul, smul_smul, hz.ne']

/-- Each token belongs to its own block fiber. Weights may already include a causal mask. -/
theorem block_mass_recovery (blocks : Finset β) (ids : β → Finset ι)
    (w : β → ι → ℝ) (v : β → ι → E) (μ : β → E) :
    let Z := ∑ b ∈ blocks, ∑ j ∈ ids b, w b j
    Z⁻¹ • (∑ b ∈ blocks, ∑ j ∈ ids b, w b j • v b j) =
      Z⁻¹ • ((∑ b ∈ blocks, (∑ j ∈ ids b, w b j) • μ b) +
        ∑ b ∈ blocks, ∑ j ∈ ids b, w b j • (v b j - μ b)) := by
  simp [smul_sub, sum_sub_distrib, ← sum_smul]

end Recovery

/-- PV scan on values already in the cache's coordinate system. Counts scalar arithmetic
in a fixed-schedule row. Both runs use the same update and cost per visited token. -/
def countedPV {σ : Type*} (step : σ → E → σ) (cost : ℕ) (s : σ × ℕ) : List E → σ × ℕ
  | [] => s
  | x :: xs => countedPV step cost (step s.1 x, s.2 + cost) xs

private theorem scan_cost {σ : Type*} (step : σ → E → σ) (cost : ℕ) (s : σ × ℕ) (xs : List E) :
    (countedPV step cost s xs).2 = s.2 + xs.length * cost := by
  induction xs generalizing s with
  | nil => simp [countedPV]
  | cons x xs ih => simp [countedPV, ih, Nat.add_mul]; omega

/-- Finish a row of width d by adding the stored offset to the normalized PV result. -/
def restorePV {σ : Type*} {d : ℕ} (normalize : σ → Fin d → ℝ) (μ : Fin d → ℝ)
    (scan : σ × ℕ) : (Fin d → ℝ) × ℕ :=
  (normalize scan.1 + μ, scan.2 + d)

/-- Precentered cache: equal inner counts, one scalar add per output lane after division,
and one stored half per lane per owner. Codec packing/unpacking is outside this count. -/
theorem static_epilogue_cost {σ : Type*} (step : σ → E → σ) (cost d : ℕ) (s : σ × ℕ)
    (normalize : σ → Fin d → ℝ) (μ : Fin d → ℝ) (raw residual : List E) (h : residual.length = raw.length) :
    let inner := (countedPV step cost s raw).2
    let shifted := countedPV step cost s residual
    shifted.2 = inner ∧ (restorePV normalize μ shifted).2 - inner = d ∧
    (restorePV normalize μ shifted).1 = normalize shifted.1 + μ ∧
    256 * 2 = 512 ∧ 2 * 512 = 1024 := by
  simp [restorePV, scan_cost, h]

section Geometry

variable [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Empirical mean value vector across `n` tokens for one KV owner. -/
noncomputable def ownerMean (v : Fin n → E) : E := (n : ℝ)⁻¹ • ∑ i, v i

/-- Empirical mean squared residual norm of `v` centered at shift vector `a`. -/
noncomputable def energyAt (v : Fin n → E) (a : E) : ℝ := (∑ i, ‖v i - a‖ ^ 2) / n

private theorem energy_expand (hn : n ≠ 0) (v : Fin n → E) (a : E) :
    energyAt v a = energyAt v 0 - 2 * inner ℝ (ownerMean v) a + ‖a‖ ^ 2 := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  simp only [energyAt, sub_zero, norm_sub_sq_real, sum_add_distrib, sum_sub_distrib,
    ← mul_sum, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ownerMean,
    real_inner_smul_left, sum_inner]
  field_simp

/-- Pythagorean decomposition for the empirical probability measure on the tokens. -/
theorem centered_variance (hn : n ≠ 0) (v : Fin n → E) :
    energyAt v (ownerMean v) = energyAt v 0 - ‖ownerMean v‖ ^ 2 := by
  rw [energy_expand hn, real_inner_self_eq_norm_sq]
  ring

/-- Ordered all-pairs Gram average, including the diagonal. -/
theorem mean_energy_gram (v : Fin n → E) :
    ‖ownerMean v‖ ^ 2 = (∑ i, ∑ j, inner ℝ (v i) (v j)) / (n : ℝ) ^ 2 := by
  calc
    _ = (n : ℝ)⁻¹ ^ 2 * inner ℝ (∑ i, v i) (∑ i, v i) := by
      rw [← real_inner_self_eq_norm_sq]
      simp only [ownerMean, real_inner_smul_left, real_inner_smul_right]
      ring
    _ = _ := by simp_rw [sum_inner, inner_sum]; ring

/-- With common positive norm R, the Gram average divided by R² is the all-pairs cosine. -/
theorem equal_norm_rms (hn : n ≠ 0) (v : Fin n → E) {R c : ℝ} (hR : 0 < R)
    (hv : ∀ i, ‖v i‖ = R)
    (hc : (∑ i, ∑ j, inner ℝ (v i) (v j)) / (n : ℝ) ^ 2 / R ^ 2 = c) :
    Real.sqrt (energyAt v (ownerMean v)) = Real.sqrt (1 - c) * R := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  have hμ := (div_eq_iff (pow_ne_zero 2 hR.ne')).mp hc
  rw [← mean_energy_gram] at hμ
  have he : energyAt v 0 = R ^ 2 := by simp [energyAt, hv, hn']
  rw [centered_variance hn, he, hμ, ← one_sub_mul, Real.sqrt_mul' _ (sq_nonneg R),
    Real.sqrt_sq hR.le]

/-- Upper bound on the RMS factor and lower bound on its reciprocal, without rounding roots. -/
def ProxyBound (c energy upper gain : ℝ) : Prop :=
  1 - c = energy ∧ Real.sqrt energy < upper ∧ gain * Real.sqrt energy < 1

private theorem proxy_of_squares {c e u g : ℝ} (he : 1 - c = e) (hu : 0 < u) (hg : 0 < g)
    (h1 : e < u ^ 2) (h2 : e < (1 / g) ^ 2) : ProxyBound c e u g := by
  refine ⟨he, (Real.sqrt_lt' hu).mpr h1, ?_⟩
  rw [mul_comm, ← lt_div_iff₀ hg]
  exact (Real.sqrt_lt' (by positivity)).mpr h2

/-- Rounded lag-64 proxies, conditional on substituting them for the all-pairs statistic. -/
theorem layer_cosine_proxies :
    ProxyBound 0.733 0.267 0.517 1.93 ∧ ProxyBound 0.666 0.334 0.578 1.73 ∧
    ProxyBound 0.308 0.692 0.832 1.20 := by
  refine ⟨?_, ?_, ?_⟩ <;> apply proxy_of_squares <;> norm_num

/-- Out-of-prompt transfer pays the squared displacement between centroids. -/
theorem calibration_variance (hn : n ≠ 0) (v : Fin n → E) (cal : E) :
    energyAt v cal = energyAt v (ownerMean v) + ‖ownerMean v - cal‖ ^ 2 := by
  rw [centered_variance hn, energy_expand hn v cal, norm_sub_sq_real]
  ring

/-- Equivalent geometric and energy tests for a strictly beneficial static shift. -/
theorem strict_calibration_benefit (hn : n ≠ 0) (v : Fin n → E) (cal : E) :
    (energyAt v cal < energyAt v 0 ↔ ‖ownerMean v - cal‖ < ‖ownerMean v‖) ∧
    (‖ownerMean v - cal‖ < ‖ownerMean v‖ ↔ ‖cal‖ ^ 2 < 2 * inner ℝ (ownerMean v) cal) := by
  rw [← sq_lt_sq₀ (norm_nonneg _) (norm_nonneg _), norm_sub_sq_real, energy_expand hn v cal]
  constructor <;> constructor <;> intro h <;> linarith

/-- An anti-aligned calibration mean adds three times the nonzero mean energy. -/
theorem antialigned_prompt (hn : n ≠ 0) (v : Fin n → E) (hμ : ownerMean v ≠ 0) :
    energyAt v (-ownerMean v) = energyAt v 0 + 3 * ‖ownerMean v‖ ^ 2 ∧
    energyAt v 0 < energyAt v (-ownerMean v) := by
  rw [energy_expand hn, inner_neg_right, real_inner_self_eq_norm_sq, norm_neg]
  constructor
  · ring
  · nlinarith [sq_pos_of_pos (norm_pos_iff.mpr hμ)]

end Geometry

/-- One 256-dimensional KV owner value vector grouped into four 64-lane blocks. -/
abbrev OwnerValue := EuclideanSpace ℝ (Fin 4 × Fin 64)

/-- Apply the normalized 64-lane Sylvester transform separately to four coordinate groups. -/
noncomputable def ownerH64 (x : OwnerValue) : OwnerValue :=
  WithLp.toLp 2 fun i => QSAMoonshotHadamardQuant.transform (QSAMoonshotHadamardQuant.sylvester 6)
    (fun _ => 1) (fun j => x (i.1, j)) i.2

private theorem ownerH64_norm (x : OwnerValue) : ‖ownerH64 x‖ = ‖x‖ := by
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  simp only [EuclideanSpace.real_norm_sq_eq, Fintype.sum_prod_type]
  apply sum_congr rfl
  intro b _
  exact QSAMoonshotHadamardQuant.hadamard_norm_sq_eq (QSAMoonshotHadamardQuant.sylvester 6)
    (by simpa using (QSAMoonshotHadamardQuant.sylvester_isHadamard 6).conjTranspose_mul)
    (fun _ => 1) (by simp) (fun j => x (b, j))

/-- Four H64 groups preserve each token's norm exactly. The cosine factor applies across
tokens and requires only common whole-token norms. -/
theorem rotated_residual_rms (hn : n ≠ 0) (v : Fin n → OwnerValue)
    {R c : ℝ} (hR : 0 < R) (hv : ∀ i, ‖v i‖ = R)
    (hc : (∑ i, ∑ j, inner ℝ (v i) (v j)) / (n : ℝ) ^ 2 / R ^ 2 = c) :
    (∀ x, ‖ownerH64 x‖ = ‖x‖) ∧
    Real.sqrt ((∑ i, ‖ownerH64 (v i - ownerMean v)‖ ^ 2) / n) = Real.sqrt (1 - c) * R := by
  refine ⟨ownerH64_norm, ?_⟩
  simpa only [ownerH64_norm, energyAt] using equal_norm_rms hn v hR hv hc

/-- Isotropic noise model with residual noise energy scaled by a². A unit projection then
has a times the baseline RMS. The covariance assumption is explicit at width 64. -/
theorem isotropic_noise_scaling {Ω : Type*} [Fintype Ω] (ρ : Ω → ℝ)
    (noise : Fin 64 → Ω → ℝ) (w : Fin 64 → ℝ) {a e : ℝ} (ha : 0 ≤ a) (he : 0 ≤ e)
    (hw : ∑ i, (w i) ^ 2 = 1) (cov : ∀ i j, ∑ s, ρ s * (noise i s * noise j s) =
      if i = j then (a * e / Real.sqrt 64) ^ 2 else 0) :
    Real.sqrt (KVSplitHadamardAndGQAValueSkip.linearNoiseVariance ρ noise w) = a * (e / 8) := by
  rw [QFNGQASharedKVAndCalibratedCompression.isotropic_rms ρ noise w (a * e)
    (mul_nonneg ha he) hw cov]
  norm_num
  ring

/-- A token/group peak is bounded by the translated box. An aligned lane attains both
peak bounds. Without that lane the actual adaptive scales can be strictly smaller. -/
theorem symmetric_peak_box (s : Finset ι) (hs : s.Nonempty) (x μ : ι → ℝ) {M δ : ℝ}
    (hm : ∀ j ∈ s, |μ j| ≤ M) (hx : ∀ j ∈ s, |x j - μ j| ≤ δ) :
    let raw := s.sup' hs (fun j => |x j|)
    let residual := s.sup' hs (fun j => |x j - μ j|)
    raw ≤ M + δ ∧ residual ≤ δ ∧
    ((∃ j ∈ s, μ j = M ∧ x j = M + δ) → raw = M + δ ∧ residual = δ) := by
  intro raw residual
  have hr : raw ≤ M + δ := sup'_le hs _ fun j hj => calc
    |x j| = |μ j + (x j - μ j)| := by ring_nf
    _ ≤ |μ j| + |x j - μ j| := abs_add_le ..
    _ ≤ M + δ := add_le_add (hm j hj) (hx j hj)
  have he : residual ≤ δ := sup'_le hs _ hx
  refine ⟨hr, he, ?_⟩
  rintro ⟨j, hj, hμ, hpeak⟩
  refine ⟨hr.antisymm ?_, he.antisymm ?_⟩
  · exact hpeak ▸ (le_abs_self (x j)).trans (le_sup' (fun i => |x i|) hj)
  · have hδ : x j - μ j = δ := by rw [hpeak, hμ]; ring
    exact hδ ▸ (le_abs_self (x j - μ j)).trans (le_sup' (fun i => |x i - μ i|) hj)

/-- An exact positive nearest-grid step has worst-cell error step/2, attained at its
first midpoint. Within the signed codec range no clipping is needed. -/
def HalfStepBound (step : ℝ) : Prop :=
  (∀ x : ℝ, |x - step * round (x / step)| ≤ step / 2) ∧
    |step / 2 - step * round ((step / 2) / step)| = step / 2

private theorem half_step {step : ℝ} (hs : 0 < step) : HalfStepBound step := by
  constructor
  · intro x
    have hid : x - step * round (x / step) = step * (x / step - round (x / step)) := by
      rw [mul_sub, mul_div_cancel₀ _ hs.ne']
    rw [hid, abs_mul, abs_of_pos hs, div_eq_mul_one_div step]
    exact mul_le_mul_of_nonneg_left (abs_sub_round _) hs.le
  · rw [show step / 2 / step = (1 / 2 : ℝ) by field_simp]
    norm_num [round]
    rw [abs_of_nonpos] <;> linarith

/-- Sharp peak envelopes imply the same contraction of steps and nearest-grid half-steps. -/
theorem symmetric_step_contraction {M δ Q : ℝ} (hm : 0 < M) (hd : 0 < δ) (hq : 0 < Q) :
    HalfStepBound ((M + δ) / Q) ∧ HalfStepBound (δ / Q) ∧
    ((M + δ) / Q) / (δ / Q) = (M + δ) / δ ∧
    ((M + δ) / Q / 2) / (δ / Q / 2) = (M + δ) / δ ∧ 1 < (M + δ) / δ := by
  refine ⟨half_step (by positivity), half_step (by positivity), by field_simp, by field_simp, ?_⟩
  rw [lt_div_iff₀ hd]
  linarith

/-- With fixed normalized weights, any norm bounds value-only output drift with constant one. -/
theorem value_only_bound [NormedAddCommGroup E] [NormedSpace ℝ E] (s : Finset ι)
    (p : ι → ℝ) (v rec : ι → E) {ε : ℝ} (hp : ∀ j ∈ s, 0 ≤ p j) (h1 : ∑ j ∈ s, p j = 1)
    (he : ∀ j ∈ s, ‖v j - rec j‖ ≤ ε) :
    ‖(∑ j ∈ s, p j • v j) - ∑ j ∈ s, p j • rec j‖ ≤ ε := by
  simp_rw [← sum_sub_distrib, ← smul_sub]
  calc
    _ ≤ ∑ j ∈ s, ‖p j • (v j - rec j)‖ := norm_sum_le ..
    _ ≤ ∑ j ∈ s, p j * ε := sum_le_sum fun j hj => by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hp j hj)]
      exact mul_le_mul_of_nonneg_left (he j hj) (hp j hj)
    _ = ε := by rw [← sum_mul, h1, one_mul]

/-- A selected-row diameter D and logit error γ suffice with a centered residual codec. -/
theorem joint_key_value_bound [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (s : Finset ι) (hs : s.Nonempty) (z t : ι → ℝ) (v res : ι → E) (μ : E)
    {D γ ε : ℝ} (hd : 0 ≤ D) (hg : 0 ≤ γ) (hz : ∀ i ∈ s, |z i - t i| ≤ γ)
    (hv : ∀ i ∈ s, ∀ j ∈ s, ‖v i - v j‖ ≤ D)
    (he : ∀ i ∈ s, ‖(v i - μ) - res i‖ ≤ ε) :
    ‖attentionMean s (Real.exp ∘ z) v -
      attentionMean s (Real.exp ∘ t) (fun i => μ + res i)‖ ≤ D * Real.tanh (γ / 2) + ε := by
  apply QFNGQASharedKVAndCalibratedCompression.softmax_l2 s hs z t _ _ hd hg hz hv
  intro i hi
  rw [← sub_sub]
  exact he i hi

/-- The translated extrema lose precisely the same offset in a given coordinate. -/
theorem coordinate_span_shift (s : Finset ι) (hs : s.Nonempty) (x : ι → ℝ) (μ : ℝ) :
    s.sup' hs (fun j => x j - μ) - s.inf' hs (fun j => x j - μ) =
      s.sup' hs x - s.inf' hs x := by
  have hi := map_finset_inf' (OrderIso.addRight (-μ)) hs x
  change s.inf' hs x + -μ = s.inf' hs (fun j => x j + -μ) at hi
  simp only [sub_eq_add_neg, ← sup'_add, ← hi]
  abel

/-- Recomputing the mean after translation preserves even the maximum block deviation. -/
theorem block_deviation_shift (s : Finset ι) (hs : s.Nonempty) (x : ι → ℝ) (μ : ℝ) :
    let mean := fun f : ι → ℝ => (∑ j ∈ s, f j) / s.card
    s.sup' hs (fun j => |(x j - μ) - mean (fun k => x k - μ)|) =
      s.sup' hs (fun j => |x j - mean x|) := by
  have hc : (s.card : ℝ) ≠ 0 := by exact_mod_cast hs.card_pos.ne'
  intro mean
  have hm : mean (fun k => x k - μ) = mean x - μ := by
    simp [mean, sum_sub_distrib, sub_div, hc]
  simp [hm]

/-- Binary16-representable v and μ. One token, unit weight and unit denominator suffice:
binary32 rounding of the residual loses v, and restoration cancels exactly to zero.
A second row has exact stored residuals and differs by one binary32 word after division. -/
theorem fp32_cancellation :
    let v : ℚ := 1 / 16384
    let μ : ℚ := -2048
    roundBinary32 v = v ∧ roundBinary32 (v - μ) = 2048 ∧
    roundBinary32 (μ + roundBinary32 (v - μ)) = 0 ∧
    roundBinary32 (μ + roundBinary32 (v - μ)) ≠ roundBinary32 v ∧
    let w : ℚ := 1 / 8192
    let r : ℚ := -1 / 2048
    let Z := roundBinary32 (1 + w)
    roundBinary32 (roundBinary32 (1 + w * (1 + r)) / Z) = 1 ∧
    roundBinary32 (1 + roundBinary32 (roundBinary32 (w * r) / Z)) = 1 - 1 / 2^24 := by
  decide +kernel

/-- Four 64-lane groups per token and owner, one binary16 scale per coded group. -/
def codecBytes (keyBits valueBits scaledBanks : ℕ) : ℕ :=
  256 * (keyBits + valueBits) / 8 + 4 * 2 * scaledBanks

theorem fp16_q8_bytes : codecBytes 16 16 0 = 1024 ∧ codecBytes 16 8 1 = 776 ∧
    (1024 / (codecBytes 16 8 1 : ℚ)) = 128 / 97 := by norm_num [codecBytes]

theorem q8_q8_bytes : codecBytes 8 8 2 = 528 ∧
    (1024 / (codecBytes 8 8 2 : ℚ)) = 64 / 33 := by norm_num [codecBytes]

theorem q8_h64q4_bytes : codecBytes 8 4 2 = 400 ∧
    (1024 / (codecBytes 8 4 2 : ℚ)) = 64 / 25 := by norm_num [codecBytes]

/-- One binary16 centroid per full 64-token block. Tax uses the static layout as denominator. -/
theorem causal_block_bytes : 256 * 2 / 64 = 8 ∧
    [776, 528, 400].map (· + 8) = [784, 536, 408] ∧
    (8 / 776 : ℚ) < 0.02 ∧ (8 / 528 : ℚ) < 0.02 ∧ (8 / 400 : ℚ) = 0.02 ∧
    (8 / 408 : ℚ) < 0.02 := by norm_num

/-- Ideal FA2 byte scaling, holding the other measured QSA work fixed. -/
def idealMs (total fa bytes : ℚ) : ℚ := total - fa + fa * bytes / 1024

/-- Only a fraction f of FA2 may scale. Any nonnegative added time raises the ideal floor. -/
theorem amdahl_floor {total fa bytes f overhead : ℚ} (hfa : 0 ≤ fa)
    (hb : bytes ≤ 1024) (hf : f ≤ 1) (ho : 0 ≤ overhead) :
    idealMs total fa bytes ≤ total - fa + fa * (1 - f + f * bytes / 1024) + overhead := by
  unfold idealMs
  nlinarith [mul_nonneg (mul_nonneg hfa (sub_nonneg.mpr hf)) (sub_nonneg.mpr hb)]

theorem tp4_ceilings :
    [776, 528, 400, 784, 536, 408].map (idealMs 42.59 19.95) =
      [37.758359375, 32.92671875, 30.43296875, 37.91421875, 33.082578125, 30.588828125] ∧
    42.59 / idealMs 42.59 19.95 0 = 4259 / 2264 := by norm_num [idealMs]

theorem tp1_ceilings :
    [776, 528, 400, 784, 536, 408].map (idealMs 70.31 47.68) =
      [58.7625, 47.215, 41.255, 59.135, 47.5875, 41.6275] ∧
    70.31 / idealMs 70.31 47.68 0 = 7031 / 2263 := by norm_num [idealMs]

/-- Effective requested KV payload in decimal GB/s, with one/two local owners at TP4/TP1. -/
theorem effective_bandwidth :
    let bytes : ℚ := 12 * 512 * 2048 * 1024
    645.5 < bytes / (19.95 * 10^6) ∧ bytes / (19.95 * 10^6) < 646.5 ∧
    539.5 < 2 * bytes / (47.68 * 10^6) ∧ 2 * bytes / (47.68 * 10^6) < 540.5 := by norm_num

end MLResearch.QFNValueMeanCenteringAndCompression
