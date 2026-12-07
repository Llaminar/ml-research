/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.VLMTokenMergingAndMRoPE
import MLResearch.QSABlockUnionAndSoftmax
import MLResearch.KVSplitHadamardAndGQAValueSkip

/-! # Physical KV loads, perturbation of normalized rows, and native selected mass

Sharing counts use a common bank, a fixed per-ID payload, and a single load per union ID.
Compression changes numerical inputs. Mass recall concerns exact normalized weights.
-/

namespace MLResearch.QFNGQASharedKVAndCalibratedCompression

open Finset VLMTokenMergingAndMRoPE
open scoped Topology

/-- Ratio to independent per-head, per-row reads of the same selected IDs. -/
theorem shared_payload (rows : Finset ℕ) (ids : ℕ → Finset ℕ) (K : ℕ)
    (hk : ∀ r ∈ rows, (ids r).card = K) (hu : (rows.biUnion ids).Nonempty)
    (G bytes : ℚ) (hb : bytes ≠ 0) :
    (G*(∑ r ∈ rows, ((ids r).card : ℚ))*bytes) / ((rows.biUnion ids).card*bytes) =
      G*(rows.card*K/((rows.biUnion ids).card : ℚ)) := by
  have hn : ((rows.biUnion ids).card : ℚ) ≠ 0 := by exact_mod_cast hu.card_pos.ne'
  rw [sum_congr rfl (fun r hr => congrArg (Nat.cast : ℕ → ℚ) (hk r hr))]
  simp only [sum_const, nsmul_eq_mul]
  field_simp

/-- Twelve-way reuse doubles the six-way payload factor. -/
theorem group_scaling (R : ℚ) : 12*R = 2*(6*R) ∧ 12*R = 12*(1*R) := by constructor <;> ring

/-- Register ceiling in the per-SIMD budget model. -/
theorem four_wave_cliff (v : ℕ) (hv : 0 < v) : 4 ≤ 256/v ↔ v ≤ 64 := by
  rw [Nat.le_div_iff_mul_le hv]
  omega

/-- Wave slots after rounding per-lane allocation to a multiple of four. -/
theorem sparse_register_slots (v : ℕ) (lo : 56 ≤ v) (hi : v ≤ 63) :
    256 / ((v+3)/4*4) = 4 := by interval_cases v <;> decide

/-- Rounded 45 VGPR allocation allows five waves/SIMD, but two G12 blocks exceed LDS. -/
theorem g12_residency : 256 / ((45+3)/4*4) = 5 ∧ 4*5 ≥ 12 ∧
    (∀ lds : ℕ, 40*1024 ≤ lds → lds ≤ 41*1024 → 65536/lds = 1) := by
  refine ⟨by decide, by decide, ?_⟩
  intro lds hlo hhi
  apply Nat.div_eq_of_lt_le <;> omega

/-- Per-SIMD wave slots across four SIMDs permit four four-wave blocks before other limits. -/
theorem sparse_cta_slots : 4*4/4 = 4 ∧ 256/68 = 3 ∧ 4*3/4 = 3 := by decide

/-- Heavy-ID union sandwich for the twelve sibling masks of size K. -/
theorem heavy_sandwich (H : ℕ → Finset ℕ) (K : ℕ) (hk : ∀ h < 12, (H h).card = K) :
    K ≤ ((range 12).biUnion H).card ∧ ((range 12).biUnion H).card ≤ 12*K := by
  constructor
  · rw [← hk 0 (by decide)]
    exact card_le_card (subset_biUnion_of_mem H (mem_range.mpr (by decide : 0 < 12)))
  · calc
      _ ≤ ∑ h ∈ range 12, (H h).card := card_biUnion_le
      _ = _ := by rw [sum_congr rfl (fun h hh => hk h (mem_range.mp hh))]; simp

private theorem chain_budget (H : ℕ → Finset ℕ) (n : ℕ) :
    ((range (n+1)).biUnion H).card + ∑ j ∈ range n, (H j ∩ H (j+1)).card ≤
      ∑ j ∈ range (n+1), (H j).card := by
  induction n with
  | zero => simp
  | succ n ih =>
    let seen := (range (n+1)).biUnion H
    have hsub : H n ⊆ seen := subset_biUnion_of_mem H (mem_range.mpr (Nat.lt_succ_self n))
    have h := card_le_card (inter_subset_inter hsub (Subset.refl (H (n+1))))
    have hu := card_union_add_card_inter seen (H (n+1))
    change seen.card + _ ≤ _ at ih
    rw [(range_add_one : range (n+1+1) = _), biUnion_insert, sum_insert notMem_range_self, sum_range_succ]
    change (H (n+1) ∪ seen).card + _ ≤ _
    rw [union_comm]
    omega

/-- Subtracting adjacent intersections is valid even with triple overlaps. -/
theorem heavy_adjacent (H : ℕ → Finset ℕ) (K : ℕ) (hk : ∀ h < 12, (H h).card = K) :
    ((range 12).biUnion H).card ≤ 12*K - ∑ j ∈ range 11, (H j ∩ H (j+1)).card := by
  have ht := chain_budget H 11
  change _ ≤ ∑ j ∈ range 12, (H j).card at ht
  rw [sum_congr rfl (fun j hj => hk j (mem_range.mp hj))] at ht
  simp only [sum_const, card_range, smul_eq_mul] at ht
  change ((range 12).biUnion H).card + _ ≤ 12*K at ht
  omega

/-- A physical value fetch can be suppressed exactly when all consumers skip it. -/
theorem skip_intersection (skip : Fin 12 → Finset ℕ) (p : ℕ) :
    (¬ ∃ h, p ∉ skip h) ↔ ∀ h, p ∈ skip h := by simp

/-- On equal baseline bytes, a uniform union saving eventually beats a vanishing joint skip rate. -/
theorem sharing_dominates (f skip : ℕ → ℝ) {upper : ℝ} (hu : upper < 1) (hf : ∀ n, f n ≤ upper)
    (hs : Filter.Tendsto skip Filter.atTop (𝓝 0)) :
    ∀ᶠ n in Filter.atTop, f n < 1-skip n := by
  have h := hs.eventually (Iio_mem_nhds (sub_pos.mpr hu))
  exact h.mono fun n hn => by
    change skip n < 1-upper at hn
    linarith [hf n]

/-- Rounded heavy-union envelope converted to reciprocal savings. -/
theorem heavy_reuse_range {f : ℚ} (lo : 0.27 ≤ f) (hi : f ≤ 0.51) :
    100/51 ≤ 1/f ∧ 1/f ≤ 100/27 := by
  have hp : 0 < f := by linarith
  constructor
  · rw [le_div_iff₀ hp]; linarith
  · rw [div_le_iff₀ hp]; linarith

/-- Sharp deterministic K+V error for any Euclidean value space, including L2 vectors. -/
theorem softmax_l2 {ι E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U : Finset ι) (hne : U.Nonempty) (z t : ι → ℝ) (v w : ι → E) {D γ e : ℝ}
    (hd : 0 ≤ D) (hg : 0 ≤ γ) (hz : ∀ i ∈ U, |z i-t i| ≤ γ)
    (hv : ∀ i ∈ U, ∀ j ∈ U, ‖v i-v j‖ ≤ D) (he : ∀ i ∈ U, ‖v i-w i‖ ≤ e) :
    ‖attentionMean U (Real.exp ∘ z) v - attentionMean U (Real.exp ∘ t) w‖ ≤ D*Real.tanh (γ/2)+e :=
  attention_perturbation_bound U hne z t v w hd hg hz hv he

/-- Coordinatewise diameters give the induced infinity-norm estimate. -/
theorem softmax_linf {ι : Type*} {d : ℕ} [NeZero d] (U : Finset ι) (hne : U.Nonempty)
    (z t : ι → ℝ) (v w : Fin d → ι → ℝ) {D γ e : ℝ} (hd : 0 ≤ D) (hg : 0 ≤ γ)
    (hz : ∀ i ∈ U, |z i-t i| ≤ γ) (hv : ∀ c i, i ∈ U → ∀ j ∈ U, |v c i-v c j| ≤ D)
    (he : ∀ c i, i ∈ U → |v c i-w c i| ≤ e) :
    ‖fun c => attentionMean U (Real.exp ∘ z) (v c) - attentionMean U (Real.exp ∘ t) (w c)‖ ≤
      D*Real.tanh (γ/2)+e := by
  apply (pi_norm_le_iff_of_nonempty _).mpr
  intro c
  exact softmax_l2 U hne z t _ _ hd hg hz (hv c) (he c)

/-- Payload-only ratio and a concrete four-FP16-scales-per-bank overhead. -/
theorem int8_payload : 256 = 4*64 ∧ 2*2*256 = 1024 ∧ 2*256 = 512 ∧
    (1024/512 : ℚ) = 2 ∧ (1024/(512+2*4*2) : ℚ) = 64/33 := by norm_num

/-- With ideal fixed HBM bandwidth the stage time scales by the charged byte count. -/
theorem hbm_contraction {bw : ℚ} (hb : bw ≠ 0) :
    (1024/bw)/(512/bw) = 2 := by field_simp; ring

/-- Eight units of Euclidean error per unit coordinate bound in a width-64 block. -/
theorem block_key_error (δ : Fin 64 → ℝ) {step : ℝ} (hs : 0 ≤ step)
    (he : ∀ j, |δ j| ≤ step/2) : Real.sqrt (∑ j, (δ j)^2) ≤ 4*step := by
  apply Real.sqrt_le_iff.mpr
  constructor
  · positivity
  · calc
      _ ≤ ∑ _j : Fin 64, (step/2)^2 := sum_le_sum fun j _ => by
            simpa using pow_le_pow_left₀ (abs_nonneg _) (he j) 2
      _ = _ := by simp; ring

/-- An affine coordinate grid across tokens has half-step S/(2L) for L intervals. -/
theorem calibrated_levels : (9.92 / (2*255) : ℚ) < 0.01946 ∧
    (9.92 / (2*15) : ℚ) > 0.3306 ∧ (6.06 / (2*15) : ℚ) = 0.202 := by norm_num

/-- Coherent inverse-transform errors attain the full H64 row L1 norm. -/
theorem hadamard_worst (h : Fin 64 → ℝ) (flat : ∀ j, |h j| = 1/8) (δ : ℝ) :
    ∑ j, h j * (if 0 ≤ h j then δ else -δ) = 8*δ := by
  calc
    _ = ∑ _j : Fin 64, (1/8 : ℝ)*δ := sum_congr rfl fun j _ => by
      split_ifs with hj
      · rw [← flat j, abs_of_nonneg hj]
      · rw [← flat j, abs_of_neg (lt_of_not_ge hj)]; ring
    _ = _ := by simp; ring

/-- Centered isotropic errors of total second moment E² lose a factor sqrt(d) in RMS per projection. -/
theorem isotropic_rms {d : ℕ} {Ω : Type*} [Fintype Ω] (ρ : Ω → ℝ) (noise : Fin d → Ω → ℝ)
    (w : Fin d → ℝ) (E : ℝ) (he : 0 ≤ E) (hw : ∑ i, (w i)^2 = 1)
    (cov : ∀ i j, ∑ s, ρ s*(noise i s*noise j s) =
      if i = j then (E/Real.sqrt d)^2 else 0) :
    Real.sqrt (KVSplitHadamardAndGQAValueSkip.linearNoiseVariance ρ noise w) = E/Real.sqrt d := by
  rw [KVSplitHadamardAndGQAValueSkip.uncorrelated_linear_variance _ _ _ _ cov, hw, one_mul,
    Real.sqrt_sq (by positivity)]

/-- L2 logit radius from the actual query norm and reconstructed-key residual. -/
theorem calibrated_logit {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (u k recon : E) {U e : ℝ} (hu : ‖u‖ ≤ U) (hk : ‖k-recon‖ ≤ e) :
    |inner ℝ u k - inner ℝ u recon| ≤ U*e := by
  rw [← inner_sub_right]
  exact (abs_real_inner_le_norm ..).trans (mul_le_mul hu hk (norm_nonneg _) ((norm_nonneg _).trans hu))

/-- Combining four block radii in quadrature retains the individual block scales. -/
theorem four_block_radius (step errSq : Fin 4 → ℝ)
    (bound : ∀ b, errSq b ≤ (4*step b)^2) :
    Real.sqrt (∑ b, errSq b) ≤ 4*Real.sqrt (∑ b, (step b)^2) := by
  calc
    _ ≤ Real.sqrt (∑ b, (4*step b)^2) := Real.sqrt_le_sqrt (sum_le_sum fun b _ => bound b)
    _ = _ := by simp_rw [mul_pow, ← mul_sum]; rw [Real.sqrt_mul (by norm_num)]; norm_num

/-- Upper median Q8 norm budgets and an attainable H64-Q4 midpoint loss at global span 9.92.
In the transformed block one lane has amplitude A and 63 lanes are at half-step A/14.
Rounding ties to even keeps the peak and zeros the other lanes. Use both signs of the block. -/
theorem codec_calibration : (1.34*4*24/127 : ℚ) < 1.013 ∧ (8.5/(2*127) : ℚ) < 0.0335 ∧
    let A : ℚ := 8*9.92/11
    2*((A+63*(A/14))/8) = 9.92 ∧ 4.05 < (63*(A/14))/8 := by norm_num

variable {ι E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

private theorem cancel_mean (S : Finset ι) (p : ι → ℝ) (v : ι → E) (hp : ∀ i, 0 ≤ p i) :
    (∑ i ∈ S, p i) • attentionMean S p v = ∑ i ∈ S, p i • v i := by
  unfold attentionMean
  by_cases hz : (∑ i ∈ S, p i) = 0
  · have h := (sum_eq_zero_iff_of_nonneg (fun i _ => hp i)).mp hz
    rw [hz, zero_smul]
    exact (sum_eq_zero (fun i hi => by rw [h i hi, zero_smul])).symm
  · rw [smul_smul, mul_inv_cancel₀ hz, one_smul]

/-- Exact mass decomposition, with the zero-weight tail convention at M=1. -/
theorem mass_decomposition [Fintype ι] [DecidableEq ι] (S : Finset ι) (p : ι → ℝ) (v : ι → E)
    (hp : ∀ i, 0 ≤ p i) (h1 : ∑ i, p i = 1) :
    (∑ i, p i • v i) - attentionMean S p v =
      (1-∑ i ∈ S, p i) • (attentionMean Sᶜ p v - attentionMean S p v) := by
  have ht := S.sum_add_sum_compl p
  rw [h1] at ht
  rw [smul_sub, sub_smul (1 : ℝ) _ (attentionMean S p v), one_smul, cancel_mean S p v hp,
    show 1-∑ i ∈ S, p i = ∑ i ∈ Sᶜ, p i by linarith, cancel_mean _ p v hp,
    ← S.sum_add_sum_compl (fun i => p i • v i)]
  abel

private theorem mean_ball (S : Finset ι) (p : ι → ℝ) (v : ι → E) (c : E) {D : ℝ}
    (hp : ∀ i, 0 ≤ p i) (hM : 0 < ∑ i ∈ S, p i) (hv : ∀ i ∈ S, ‖v i-c‖ ≤ D) :
    ‖attentionMean S p v-c‖ ≤ D := by
  have he : attentionMean S p v-c = (∑ i ∈ S, p i)⁻¹ • (∑ i ∈ S, p i • (v i-c)) := by
    simp [attentionMean, smul_sub, sum_sub_distrib, ← sum_smul, smul_smul, hM.ne']
  rw [he, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hM), inv_mul_le_iff₀ hM]
  calc
    _ ≤ ∑ i ∈ S, ‖p i • (v i-c)‖ := norm_sum_le ..
    _ ≤ ∑ i ∈ S, p i * D := sum_le_sum fun i hi => by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hp i)]
      exact mul_le_mul_of_nonneg_left (hv i hi) (hp i)
    _ = _ := (sum_mul ..).symm

/-- Output error for any positive captured mass, with the actual diameter of all values. -/
theorem mass_diameter [Fintype ι] (S : Finset ι) (p : ι → ℝ) (v : ι → E)
    (hp : ∀ i, 0 ≤ p i) (h1 : ∑ i, p i = 1) (hM : 0 < ∑ i ∈ S, p i)
    {D : ℝ} (hd : ∀ i j, ‖v i-v j‖ ≤ D) :
    ‖(∑ i, p i • v i)-attentionMean S p v‖ ≤ (1-∑ i ∈ S, p i)*D := by
  classical
  rw [mass_decomposition S p v hp h1, norm_smul, Real.norm_eq_abs]
  have ht := S.sum_add_sum_compl p
  rw [h1] at ht
  rw [show 1-∑ i ∈ S, p i = ∑ i ∈ Sᶜ, p i by linarith, abs_of_nonneg (sum_nonneg fun i _ => hp i)]
  rcases (sum_nonneg (s := Sᶜ) (fun i _ => hp i)).eq_or_lt with h | h
  · simp [← h]
  · apply mul_le_mul_of_nonneg_left _ h.le
    apply mean_ball _ _ _ _ hp h
    intro i _
    rw [norm_sub_rev]
    exact mean_ball S p v _ hp hM (fun j _ => hd j i)

/-- Two endpoints of a segment attain the entire tail-mass bound for every M in (0,1]. -/
theorem mass_attained (M D : ℝ) (hm : 0 < M) (h1 : M ≤ 1) (hd : 0 ≤ D) :
    let p := ![M,1-M]
    let v := ![0,D]
    ‖(∑ i : Fin 2, p i • v i) - attentionMean {0} p v‖ = (1-M)*D ∧
      (∑ i ∈ ({0} : Finset (Fin 2)), p i) = M ∧ 0 < p 0 := by
  simp [attentionMean, Fin.sum_univ_two, Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr h1),
    abs_of_nonneg hd, hm]

/-- Equal values yield zero truncation error even with a positive missing mass. -/
theorem no_mass_floor (M c : ℝ) (hm : 0 < M) :
    M*c+(1-M)*c-attentionMean ({0} : Finset (Fin 2)) ![M,1-M] (fun _ => c) = 0 := by
  simp [attentionMean, smul_eq_mul, hm.ne']
  ring

/-- Rounded median recall calibrates the multiplier on a valid diameter. -/
theorem recall_factors :
    [0.869,0.891,0.831,0.954,0.960,0.970].map (fun m : ℚ => 1-m) =
      [0.131,0.109,0.169,0.046,0.040,0.030] := by norm_num

/-- Exact replay preserves any downstream word-valued consumer of the selected row. -/
theorem replay_contract {α β : Type*} (emit : α → β) (step : α → ℕ → α) (init : α)
    (bank selected : Finset ℕ) (h : selected ⊆ bank) :
    emit ((QSABlockUnionAndSoftmax.rowVisits bank selected).foldl step init) =
      emit (selected.sort.foldl step init) :=
  congrArg emit (QSABlockUnionAndSoftmax.union_fold _ _ _ _ h)

end MLResearch.QFNGQASharedKVAndCalibratedCompression
