/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GDNContractiveQuantAndDecay
import MLResearch.QSAExactQuantizedRoundingSkip
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Finset.Sort

/-!
# Projection gate and recurrence certificates

For QSA, each output row has a sharp omission bound computable from a box of
gate and value radii. BF16 gate thresholds use the real sigmoid and the
round-to-nearest-even midpoints with gradual underflow.

For GDN, the RMSNorm sphere controls the gated readout. Separate recurrence
laws describe deleting a state write and deleting a pure readout. All allocation
bounds use additive errors and benefits.
-/

namespace MLResearch.ProjectionGateAndRecurrenceCerts

open Finset
open GDNContractiveQuantAndDecay (dot normSq rmsNorm sigmoid)
open QSAExactQuantizedRoundingSkip (amax binadeHalfUlp cellMargin roundInt)

noncomputable section

variable {ι : Type*} {d : ℕ}

/-! ## Pre-attention bounds for a single output row -/

/-- Every attention mean lies in the value envelope, for any normalized
nonnegative weights on the visible tokens. -/
theorem attention_convex_hull_box (tokens : Finset ι) (p v : ι → ℝ) {m : ℝ}
    (hp : ∀ j ∈ tokens, 0 ≤ p j) (hmass : ∑ j ∈ tokens, p j = 1)
    (hv : ∀ j ∈ tokens, |v j| ≤ m) : |∑ j ∈ tokens, p j * v j| ≤ m := by
  calc
    _ ≤ ∑ j ∈ tokens, |p j * v j| := abs_sum_le_sum_abs ..
    _ ≤ ∑ j ∈ tokens, p j * m := sum_le_sum fun j hj => by
      rw [abs_mul, abs_of_nonneg (hp j hj)]
      exact mul_le_mul_of_nonneg_left (hv j hj) (hp j hj)
    _ = m := by rw [← sum_mul, hmass, one_mul]

/-- Removing one channel from a row leaves the other channels' contribution
`kept`. An offline column maximum can serve as the weight bound `w`. -/
theorem channel_omission_le (kept : ℝ) {weight g a w s m : ℝ}
    (hw : |weight| ≤ w) (hg : |g| ≤ s) (ha : |a| ≤ m) :
    |(kept + weight * g * a) - kept| ≤ w * s * m := by
  rw [add_sub_cancel_left, abs_mul, abs_mul]
  exact mul_le_mul (mul_le_mul hw hg (abs_nonneg _) ((abs_nonneg _).trans hw))
    ha (abs_nonneg _) (mul_nonneg ((abs_nonneg _).trans hw) ((abs_nonneg _).trans hg))

/-- The support bound for an entire head with channelwise gate and value radii. -/
theorem head_box_le (w g a s m : Fin d → ℝ)
    (hg : ∀ c, |g c| ≤ s c) (ha : ∀ c, |a c| ≤ m c) :
    |∑ c, w c * g c * a c| ≤ ∑ c, |w c| * s c * m c := by
  apply (abs_sum_le_sum_abs ..).trans
  exact sum_le_sum fun c _ => by
    simpa using channel_omission_le 0 (le_refl |w c|) (hg c) (ha c)

/-- For each fixed row, take every gate at its positive radius and choose
the value signs from the row. This corner attains the bound exactly. -/
theorem head_box_attained (w s m : Fin d → ℝ) (hs : ∀ c, 0 ≤ s c) (hm : ∀ c, 0 ≤ m c) :
    ∃ g a : Fin d → ℝ, (∀ c, |g c| ≤ s c) ∧ (∀ c, |a c| ≤ m c) ∧
      (∑ c, w c * g c * a c) = ∑ c, |w c| * s c * m c := by
  refine ⟨s, fun c => if 0 ≤ w c then m c else -m c, fun c => (abs_of_nonneg (hs c)).le, ?_, ?_⟩
  · intro c
    dsimp only
    split <;> simp [abs_of_nonneg (hm c)]
  · apply sum_congr rfl
    intro c _
    dsimp only
    split_ifs with h
    · rw [abs_of_nonneg h]
    · rw [abs_of_neg (lt_of_not_ge h)]
      ring

/-- The row's absolute sum can be stored offline. Only the largest product of
the current gate and value radii is needed online. -/
theorem head_box_offline_le (hd : 0 < d) (w s m : Fin d → ℝ) :
    (∑ c, |w c| * s c * m c) ≤
      (∑ c, |w c|) * univ.sup' ⟨⟨0, hd⟩, mem_univ _⟩ (fun c => s c * m c) := by
  rw [sum_mul]
  apply sum_le_sum
  intro c hc
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left (le_sup' (fun i => s i * m i) hc) (abs_nonneg _)

/-! ## Gate thresholds and residual rounding -/

/-- Strict order of the exact pre-rounding sigmoid. -/
theorem sigmoid_strict_mono : StrictMono sigmoid := by
  intro a b hab
  unfold sigmoid
  apply one_div_lt_one_div_of_lt (by positivity)
  exact add_lt_add_right (Real.exp_lt_exp.mpr (neg_lt_neg hab)) _

private theorem sigmoid_log_odds {τ : ℝ} (h₀ : 0 < τ) (h₁ : τ < 1) :
    sigmoid (Real.log (τ / (1 - τ))) = τ := by
  have h := sub_pos.mpr h₁
  rw [sigmoid, Real.exp_neg, Real.exp_log (div_pos h₀ h), inv_div]
  field_simp
  ring

/-- The real gate is below a supplied interior threshold exactly up to its log odds. -/
theorem sigmoid_le_iff_log_odds {z τ : ℝ} (h₀ : 0 < τ) (h₁ : τ < 1) :
    sigmoid z ≤ τ ↔ z ≤ Real.log (τ / (1 - τ)) := by
  calc
    sigmoid z ≤ τ ↔ sigmoid z ≤ sigmoid (Real.log (τ / (1 - τ))) := by rw [sigmoid_log_odds h₀ h₁]
    _ ↔ _ := sigmoid_strict_mono.le_iff_le

/-- The midpoint between the BF16 predecessor of one and one belongs to the unit cell. -/
theorem sigmoid_bf16_unit_iff (z : ℝ) : 511 / 512 ≤ sigmoid z ↔ Real.log 511 ≤ z := by
  have h := sigmoid_log_odds (τ := 511 / 512) (by norm_num) (by norm_num)
  norm_num at h
  rw [← h, sigmoid_strict_mono.le_iff_le]

/-- The midpoint of zero and the least positive BF16 subnormal belongs to the zero cell. -/
theorem sigmoid_bf16_zero_iff (z : ℝ) :
    sigmoid z ≤ 1 / (2 ^ 134 : ℝ) ↔ z ≤ -Real.log ((2 ^ 134 : ℝ) - 1) := by
  rw [sigmoid_le_iff_log_odds (by norm_num) (by norm_num), ← Real.log_inv]
  norm_num

/-- At logit negative eight the real gate exceeds the zero midpoint strictly. -/
theorem sigmoid_neg_eight_above_zero_midpoint :
    1 / (2 ^ 134 : ℝ) < 1 / 3000 ∧ 1 / 3000 < sigmoid (-8) := by
  have he : Real.exp 1 ≤ 2.72 := (Real.exp_bound' (x := 1) (by norm_num) le_rfl
    (n := 6) (by decide)).trans (by norm_num [sum_range_succ, Nat.factorial_succ])
  have hpow := pow_le_pow_left₀ (Real.exp_pos 1).le he 8
  have h8 : Real.exp 8 = Real.exp 1 ^ 8 := by simp [← Real.exp_nat_mul]
  refine ⟨by norm_num, ?_⟩
  rw [sigmoid, neg_neg, h8]
  apply one_div_lt_one_div_of_lt (by positivity)
  linarith only [hpow]

/-- Transport a certified dot-product error through both endpoints of the coarse gate. -/
theorem sigmoid_coarse_interval (w coarse x : Fin d → ℝ) {r : ℝ}
    (herr : |dot w x - dot coarse x| ≤ r) :
    sigmoid (dot w x) ∈ Set.Icc (sigmoid (dot coarse x - r)) (sigmoid (dot coarse x + r)) := by
  obtain ⟨hl, hu⟩ := abs_le.mp herr
  exact ⟨sigmoid_strict_mono.monotone (by linarith), sigmoid_strict_mono.monotone (by linarith)⟩

/-- A strict perturbation fits inside the actual retained sum's rounding cell.
Only the open interior matters, for either convention at the endpoints. -/
theorem residual_cell_absorption {α : Type*} (encode : ℝ → α) (res kept δ lo hi : ℝ)
    (cell : ∀ x y, lo < x → x < hi → lo < y → y < hi → encode x = encode y)
    (hδ : |δ| < cellMargin (res + kept) lo hi) :
    encode (res + kept + δ) = encode (res + kept) := by
  obtain ⟨hl, hu⟩ := lt_min_iff.mp ((abs_nonneg δ).trans_lt hδ)
  apply QSAExactQuantizedRoundingSkip.const_on_cell_of_lt_margin cell (by linarith) (by linarith)
  simpa using hδ

/-- BF16 has different spacings on either side of one. The displacement is
smaller than half the upper spacing but rounds to the predecessor on the lower grid. -/
theorem bf16_binade_boundary_refutation :
    let δ : ℝ := -3 / 1024
    let halfUp := binadeHalfUlp 0 8
    2 * halfUp = 1 / 128 ∧ halfUp = 1 / 256 ∧
      (1 + 255 / 256 : ℝ) / 2 = 1 - 1 / 512 ∧ (1 - 1 / 512 : ℝ) = 511 / 512 ∧
      |δ| = 3 / 1024 ∧ |δ| < halfUp ∧ 1 + δ = 1021 / 1024 ∧ 1 + δ < 511 / 512 ∧
      (roundInt ((1 + δ) * 256) : ℝ) / 256 = 255 / 256 := by
  have h := QSAExactQuantizedRoundingSkip.roundInt_eq_of_mem (k := 255)
    (t := (1 + -3 / 1024) * 256) (by norm_num) (by norm_num)
  dsimp only
  rw [h]
  norm_num [binadeHalfUlp]

/-! ## RMSNorm sphere and GDN readout -/

/-- Squared RMSNorm length has an exact energy formula and a dimension-only upper bound. -/
theorem rmsnorm_sphere (u : Fin d → ℝ) {e : ℝ} (hd : 0 < d) (he : 0 ≤ e)
    (hden : 0 < normSq u + d * e) :
    normSq (rmsNorm e u) = d * normSq u / (normSq u + d * e) ∧ normSq (rmsNorm e u) ≤ d := by
  have hd' : 0 < (d : ℝ) := by exact_mod_cast hd
  have hscale : normSq u / d + e = (normSq u + d * e) / d := by field_simp
  have hpos : 0 < normSq u / d + e := hscale ▸ div_pos hden hd'
  have henergy : normSq (rmsNorm e u) = d * normSq u / (normSq u + d * e) := calc
    _ = normSq u / (normSq u / d + e) := by
      change (∑ i, (u i / √(normSq u / d + e)) ^ 2) = (∑ i, u i ^ 2) / _
      simp only [div_pow, Real.sq_sqrt hpos.le, sum_div]
    _ = _ := by rw [hscale, div_div_eq_mul_div, mul_comm (normSq u)]
  refine ⟨henergy, henergy.trans_le ?_⟩
  rw [div_le_iff₀ hden]
  exact mul_le_mul_of_nonneg_left (le_add_of_nonneg_right (mul_nonneg hd'.le he)) hd'.le

/-- The sphere gives a uniform gain-weighted coordinate bound. -/
theorem rmsnorm_coordinate_le (u γ : Fin d → ℝ) (c : Fin d) {e : ℝ} (hd : 0 < d)
    (he : 0 ≤ e) (hden : 0 < normSq u + d * e) :
    |γ c * rmsNorm e u c| ≤ √(d : ℝ) * |γ c| := by
  have hc : (rmsNorm e u c) ^ 2 ≤ normSq (rmsNorm e u) :=
    single_le_sum (f := fun i => (rmsNorm e u i) ^ 2) (fun i _ => sq_nonneg _) (mem_univ c)
  have h := Real.sqrt_le_sqrt (hc.trans (rmsnorm_sphere u hd he hden).2)
  rw [Real.sqrt_sq_eq_abs] at h
  rw [abs_mul, mul_comm]
  exact mul_le_mul_of_nonneg_right h (abs_nonneg _)

/-- Cauchy–Schwarz bounds the full gated row by the RMS sphere radius times
the Euclidean length of its effective weights. -/
theorem rmsnorm_head_le (w γ s u : Fin d → ℝ) {e : ℝ} (hd : 0 < d)
    (he : 0 ≤ e) (hden : 0 < normSq u + d * e) :
    |∑ c, w c * γ c * s c * rmsNorm e u c| ≤ √(d : ℝ) * √(∑ c, (w c * γ c * s c) ^ 2) := by
  let b := fun c => w c * γ c * s c
  have hcs := Real.sqrt_le_sqrt (sum_mul_sq_le_sq_mul_sq univ b (rmsNorm e u))
  rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul (sum_nonneg fun i _ => sq_nonneg (b i)), mul_comm] at hcs
  exact hcs.trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt (rmsnorm_sphere u hd he hden).2)
    (Real.sqrt_nonneg _))

/-- At zero stabilizer, taking the input along any nonzero effective weight row
attains its sphere bound. -/
theorem rmsnorm_head_attained (b : Fin d → ℝ) (hd : 0 < d) (hb : 0 < normSq b) :
    normSq (rmsNorm 0 b) = d ∧ (∑ c, b c * rmsNorm 0 b c) = √(d : ℝ) * √(normSq b) := by
  refine ⟨?_, ?_⟩
  · have h := (rmsnorm_sphere b hd le_rfl (e := 0) (by simpa using hb)).1
    simpa [hb.ne'] using h
  calc
    _ = normSq b / √(normSq b / d) := by
      simp only [rmsNorm, add_zero, ← mul_div_assoc, ← sq, ← sum_div, normSq]
    _ = _ := by
      rw [Real.sqrt_div hb.le, div_div_eq_mul_div, div_eq_iff (Real.sqrt_pos.mpr hb).ne']
      rw [mul_assoc, ← sq, Real.sq_sqrt hb.le, mul_comm]

/-- Offline row lengths can absorb the RMS gains, leaving only the maximum
gate magnitude to compute online. -/
theorem rmsnorm_head_factorized_le (w γ s u : Fin d → ℝ) {e : ℝ} (hd : 0 < d)
    (he : 0 ≤ e) (hden : 0 < normSq u + d * e) :
    |∑ c, w c * γ c * s c * rmsNorm e u c| ≤
      √(d : ℝ) * √(∑ c, (w c * γ c) ^ 2) * amax hd s := by
  have hmax (c : Fin d) : |s c| ≤ amax hd s := le_sup' (fun i => |s i|) (mem_univ c)
  have hm : 0 ≤ amax hd s := (abs_nonneg (s ⟨0, hd⟩)).trans (hmax _)
  have hsq : (∑ c, (w c * γ c * s c) ^ 2) ≤ (∑ c, (w c * γ c) ^ 2) * amax hd s ^ 2 := by
    rw [sum_mul]
    apply sum_le_sum
    intro c _
    rw [mul_pow]
    exact mul_le_mul_of_nonneg_left (by simpa using pow_le_pow_left₀ (abs_nonneg _) (hmax c) 2)
      (sq_nonneg _)
  have hroot := Real.sqrt_le_sqrt hsq
  rw [Real.sqrt_mul (sum_nonneg fun c _ => sq_nonneg _), Real.sqrt_sq hm] at hroot
  rw [mul_assoc]
  exact (rmsnorm_head_le w γ s u hd he hden).trans
    (mul_le_mul_of_nonneg_left hroot (Real.sqrt_nonneg _))

/-! ## State writes, pure readouts and convolution history -/

/-- Scalar gated delta transition with decay, key, value and delta-rule step size. -/
def scalarGdnStep (decay β k v state : ℝ) : ℝ :=
  decay * (1 - β * k ^ 2) * state + β * k * v

/-- Scalar GDN states from zero, with one-based token indices. Enabling every
write gives the exact recurrence for arbitrary decay, step size, key and value streams. -/
def scalarGdnState (decay β k v : ℕ → ℝ) (write : ℕ → Bool) : ℕ → ℝ
  | 0 => 0
  | n + 1 =>
    let prev := scalarGdnState decay β k v write n
    if write (n + 1) then scalarGdnStep (decay (n + 1)) (β (n + 1)) (k (n + 1)) (v (n + 1)) prev
    else prev

/-- The witness's decay for steps two and later. -/
def witnessDecay (t : ℕ) : ℝ := 1 - 1 / (t : ℝ) ^ 2

/-- Both runs use the same streams. Only the first write can be disabled. -/
def witnessState (writeFirst : Bool) (M : ℝ) : ℕ → ℝ :=
  scalarGdnState (fun t => if t = 1 then 1 else witnessDecay t) (fun _ => 1 / 2)
    (fun t => if t = 1 then 1 / 2 else 0) (fun t => if t = 1 then 4 * M else 0)
    (fun t => if t = 1 then writeFirst else true)

/-- The SiLU output gate applied to the token's logit. -/
def silu (z : ℝ) : ℝ := z * sigmoid z

private theorem witness_state_later (writeFirst : Bool) (M : ℝ) {n : ℕ} (hn : 1 ≤ n) :
    witnessState writeFirst M (n + 1) = witnessDecay (n + 1) * witnessState writeFirst M n := by
  have h : n ≠ 0 := by omega
  unfold witnessState
  rw [scalarGdnState]
  simp [h, scalarGdnStep]

/-- Every subsequent decay in the witness is strictly between zero and one. -/
theorem witness_decay_strict {t : ℕ} (ht : 2 ≤ t) : 0 < witnessDecay t ∧ witnessDecay t < 1 := by
  have ht' : (2 : ℝ) ≤ t := by exact_mod_cast ht
  have ht2 : 1 < (t : ℝ) ^ 2 := by nlinarith
  unfold witnessDecay
  exact ⟨sub_pos.mpr ((div_lt_one (by linarith)).mpr ht2), sub_lt_self _ (by positivity)⟩

/-- The exact trajectory after the first write is the telescoping product in closed form. -/
theorem written_state_telescopes (M : ℝ) {n : ℕ} (hn : 1 ≤ n) :
    witnessState true M n = M * ((n : ℝ) + 1) / (2 * n) := by
  induction n, hn using Nat.le_induction with
  | base => norm_num [witnessState, scalarGdnState, scalarGdnStep]; ring
  | succ n hn ih =>
    have hn' : 0 < (n : ℝ) := by exact_mod_cast (show 0 < n by omega)
    rw [witness_state_later true M hn, ih, witnessDecay, Nat.cast_succ]
    field_simp
    ring

/-- At the first token SiLU is exactly zero. Deleting that write keeps the
skipped state at zero forever and leaves a discrepancy of at least half of any positive `M`. -/
theorem closed_gate_permanent_state_error {M : ℝ} (hM : 0 < M) :
    silu 0 = 0 ∧ (∀ n, witnessState false M n = 0) ∧
      ∀ n ≥ 1, M / 2 ≤ |witnessState true M n - witnessState false M n| := by
  have hskip (n : ℕ) : witnessState false M n = 0 := by
    induction n with
    | zero => rfl
    | succ n ih =>
      cases n with
      | zero => rfl
      | succ n => rw [witness_state_later false M (Nat.succ_pos n), ih, mul_zero]
  refine ⟨zero_mul _, hskip, ?_⟩
  intro n hn
  have hn' : 0 < (n : ℝ) := by exact_mod_cast (show 0 < n by omega)
  rw [written_state_telescopes M hn, hskip, sub_zero, abs_of_nonneg (by positivity),
    le_div_iff₀ (by positivity)]
  linarith

/-- One transition per input, followed by an optional observation of the updated state. -/
def runWithReadout {σ ι ο : Type*} (nextState : σ → ι → σ) (readout : σ → ι → ο)
    (initial : σ) (input : ℕ → ι) (enabled : ℕ → Bool) : ℕ → σ × Option ο
  | 0 => (initial, none)
  | n + 1 =>
    let state := nextState (runWithReadout nextState readout initial input enabled n).1 (input n)
    (state, if enabled n then some (readout state (input n)) else none)

/-- Any two readout schedules produce identical states at every step for
identical transitions, inputs and initial state. -/
theorem pure_readout_state_invariance {σ ι ο : Type*} (nextState : σ → ι → σ)
    (readout : σ → ι → ο) (initial : σ) (input : ℕ → ι) (a b : ℕ → Bool) (n : ℕ) :
    (runWithReadout nextState readout initial input a n).1 =
      (runWithReadout nextState readout initial input b n).1 := by
  induction n with
  | zero => rfl
  | succ n ih => exact congrArg (fun state => nextState state (input n)) ih

/-- A width-four causal convolution at time `t`, with integer-indexed raw query history. -/
def causalConvFour (tap : Fin 4 → ℝ) (raw : ℤ → ℝ) (t : ℤ) : ℝ :=
  ∑ j, tap j * raw (t - (j.val : ℤ))

/-- A unit lag-one tap reads the closed token's raw query at the next token.
Deleting its projection changes the convolved query by exactly two. -/
theorem causal_conv_lag_one_witness (t : ℤ) :
    let tap : Fin 4 → ℝ := fun j => if j = 1 then 1 else 0
    let raw : ℤ → ℝ := fun i => if i = t then 2 else 0
    let skipped := Function.update raw t 0
    silu 0 = 0 ∧ raw t = 2 ∧
      causalConvFour tap raw (t + 1) - causalConvFour tap skipped (t + 1) = 2 := by
  simp [silu, causalConvFour, Fin.sum_univ_four]

/-! ## Allocating an additive error budget -/

private theorem index_le_embedding {k n : ℕ} (f : Fin k ↪o Fin n) (j : ℕ) (hj : j < k) :
    j ≤ (f ⟨j, hj⟩).val := by
  induction j with
  | zero => exact Nat.zero_le _
  | succ j ih =>
    have hj' : j < k := by omega
    exact Nat.succ_le_of_lt ((ih hj').trans_lt
      (f.strictMono (show (⟨j, hj'⟩ : Fin k) < ⟨j + 1, hj⟩ from Nat.lt_succ_self j)))

/-- In sorted order, the prefix bounds sum to at most the bounds of any
equally large subset. This includes the empty prefix and the full prefix. -/
theorem sorted_prefix_minimizes_sum {k n : ℕ} (B : Fin n → ℝ) (hB : Monotone B)
    (hk : k ≤ n) (S : Finset (Fin n)) (hS : S.card = k) :
    (∑ j : Fin k, B (j.castLE hk)) ≤ ∑ i ∈ S, B i := by
  let f := S.orderEmbOfFin hS
  calc
    _ ≤ ∑ j : Fin k, B (f j) := sum_le_sum fun j _ => hB (index_le_embedding f j j.isLt)
    _ = ∑ i ∈ univ.map f.toEmbedding, B i := (sum_map ..).symm
    _ = _ := by rw [map_orderEmbOfFin_univ S hS]

/-- Move error budget δ from the second fraction to the first. Capacity and
budget are preserved, and a positive transfer at strictly better ratio earns strictly more. -/
theorem fractional_ratio_exchange {B₁ B₂ c₁ c₂ x y δ : ℝ}
    (hB₁ : 0 < B₁) (hB₂ : 0 < B₂) (hc₁ : 0 < c₁) (hc₂ : 0 < c₂)
    (hr : B₁ / c₁ ≤ B₂ / c₂) (hx : x ∈ Set.Icc 0 1) (hy : y ∈ Set.Icc 0 1)
    (hδ : 0 ≤ δ) (hroom : δ ≤ (1 - x) * B₁) (hfrom : δ ≤ y * B₂) :
    let x' := x + δ / B₁
    let y' := y - δ / B₂
    x' ∈ Set.Icc 0 1 ∧ y' ∈ Set.Icc 0 1 ∧ x' * B₁ + y' * B₂ = x * B₁ + y * B₂ ∧
      x * c₁ + y * c₂ ≤ x' * c₁ + y' * c₂ ∧
      (0 < δ → B₁ / c₁ < B₂ / c₂ → x * c₁ + y * c₂ < x' * c₁ + y' * c₂) := by
  dsimp only
  have hrates : c₂ / B₂ ≤ c₁ / B₁ := (div_le_div_iff₀ hB₂ hB₁).mpr (by
    linarith only [(div_le_div_iff₀ hc₁ hc₂).mp hr])
  have hgain : (x + δ / B₁) * c₁ + (y - δ / B₂) * c₂ =
      x * c₁ + y * c₂ + δ * (c₁ / B₁ - c₂ / B₂) := by ring
  rw [hgain]
  refine ⟨⟨add_nonneg hx.1 (div_nonneg hδ hB₁.le), ?_⟩,
    ⟨sub_nonneg.mpr ((div_le_iff₀ hB₂).mpr hfrom), (sub_le_self _ (div_nonneg hδ hB₂.le)).trans hy.2⟩,
    ?_, le_add_of_nonneg_right (mul_nonneg hδ (sub_nonneg.mpr hrates)), ?_⟩
  · linarith only [(div_le_iff₀ hB₁).mpr hroom]
  · rw [add_mul, sub_mul, div_mul_cancel₀ _ hB₁.ne', div_mul_cancel₀ _ hB₂.ne']
    ring
  · intro hpos hstrict
    apply lt_add_of_pos_right _ (mul_pos hpos (sub_pos.mpr ?_))
    apply (div_lt_div_iff₀ hB₂ hB₁).mpr
    linarith only [(div_lt_div_iff₀ hc₁ hc₂).mp hstrict]

/-- Scan a supplied ratio ordering, taking each whole item if its error fits. -/
def takeFittingItems (bound : ι → ℕ) : ℕ → List ι → List ι
  | _, [] => []
  | budget, i :: items =>
    if bound i ≤ budget then i :: takeFittingItems bound (budget - bound i) items
    else takeFittingItems bound budget items

/-- On three indivisible items the sorted ratio scan earns 160. The feasible
pair earning 220 is also optimal among all feasible subsets. -/
theorem indivisible_ratio_greedy_counterexample :
    let B : Fin 3 → ℕ := ![10, 20, 30]
    let c : Fin 3 → ℕ := ![60, 100, 120]
    let greedy := takeFittingItems B 50 [0, 1, 2]
    let best : Finset (Fin 3) := {1, 2}
    (B 0 : ℚ) / c 0 < B 1 / (c 1 : ℚ) ∧ (B 1 : ℚ) / c 1 < B 2 / (c 2 : ℚ) ∧
      greedy = [0, 1] ∧ (greedy.map B).sum + B 2 = 60 ∧ 50 < (greedy.map B).sum + B 2 ∧
      (greedy.map c).sum = 160 ∧ (∑ i ∈ best, B i) = 50 ∧ (∑ i ∈ best, c i) = 220 ∧
      (greedy.map c).sum < ∑ i ∈ best, c i ∧
      ∀ S : Finset (Fin 3), (∑ i ∈ S, B i) ≤ 50 → (∑ i ∈ S, c i) ≤ 220 := by
  decide +kernel

end

end MLResearch.ProjectionGateAndRecurrenceCerts
