/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GDNContractiveQuantAndDecay
import MLResearch.ProjectionSubspaceBilinearAndMargin
import MLResearch.QSAExactIEEEUnderflowAndAbsorption
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Logged GDN rollback and certified self-speculation

The state has separate key and value dimensions. Rollback uses the correction
captured during the forward step. Local defects are added after each inverse
step, so their weights involve only strictly earlier chronological decays.

Speculative decoding uses the full processed proposal and target distributions.
The cost model counts one verified output plus the accepted draft prefix.
-/

namespace MLResearch.GDNUndoLogAndSelfSpeculation

open Finset Matrix
open GDNContractiveQuantAndDecay (normSq)
open ProjectionSubspaceBilinearAndMargin (eventMass eventWeight)

noncomputable section

variable {d h V : ℕ}

/-- Rectangular key-by-value state of one head. -/
abbrev headState (d h : ℕ) := Matrix (Fin d) (Fin h) ℝ

/-- The stored value correction, computed from the incoming state. -/
def loggedDelta (lam beta : ℝ) (k : Fin d → ℝ) (v : Fin h → ℝ) (S : headState d h) :=
  beta • (v - lam • (Sᵀ *ᵥ k))

/-- The forward transition in homogeneous matrix form plus its target write. -/
def gdnStep (lam beta : ℝ) (k : Fin d → ℝ) (v : Fin h → ℝ) (S : headState d h) :=
  lam • ((1 - beta • vecMulVec k k) * S) + beta • vecMulVec k v

/-- Factoring the read and write leaves one outer product with the stored correction. -/
theorem gdn_step_rank_one (lam beta : ℝ) (k : Fin d → ℝ) (v : Fin h → ℝ) (S : headState d h) :
    gdnStep lam beta k v S = lam • S + vecMulVec k (loggedDelta lam beta k v S) := by
  rw [gdnStep, Matrix.sub_mul, Matrix.one_mul, Matrix.smul_mul, vecMulVec_mul, loggedDelta, mulVec_transpose]
  ext i j
  simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul,
    vecMulVec_apply, Pi.smul_apply, Pi.sub_apply]
  ring

/-- Logged inversion has no restriction on the gate or key norm. -/
theorem logged_undo_exact {lam : ℝ} (hl : lam ≠ 0) (beta : ℝ) (k : Fin d → ℝ)
    (v : Fin h → ℝ) (S : headState d h) :
    S = lam⁻¹ • (gdnStep lam beta k v S - vecMulVec k (loggedDelta lam beta k v S)) := by
  rw [gdn_step_rank_one, add_sub_cancel_right, inv_smul_smul₀ hl]

private theorem outer_product_mul (k : Fin d → ℝ) (a : Fin h → ℝ) :
    vecMulVec k k * vecMulVec k a = normSq k • vecMulVec k a := by
  rw [vecMulVec_mul_vecMulVec, vecMulVec_smul]
  simp only [dotProduct, normSq, sq]

/-- Sherman–Morrison left inverse of the unscaled homogeneous update. -/
theorem no_log_sherman_morrison {beta : ℝ} (k : Fin d → ℝ) (hn : 1 - beta * normSq k ≠ 0) :
    (1 + (beta / (1 - beta * normSq k)) • vecMulVec k k) *
      (1 - beta • vecMulVec k k) = 1 := by
  rw [add_mul, one_mul, mul_sub, mul_one, mul_smul_comm, smul_mul_assoc, outer_product_mul]
  ext i j
  simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
  field_simp
  ring

/-- Away from singularity the target write and homogeneous inverse suffice for recovery. -/
theorem no_log_recovery {lam beta : ℝ} (hl : lam ≠ 0) (k : Fin d → ℝ)
    (v : Fin h → ℝ) (S : headState d h) (hn : 1 - beta * normSq k ≠ 0) :
    lam⁻¹ • ((1 + (beta / (1 - beta * normSq k)) • vecMulVec k k) *
      (gdnStep lam beta k v S - beta • vecMulVec k v)) = S := by
  rw [gdnStep, add_sub_cancel_right, Matrix.mul_smul, inv_smul_smul₀ hl, ← Matrix.mul_assoc,
    no_log_sherman_morrison k hn, Matrix.one_mul]

/-- At the singular gate the entire key direction is invisible. Nonzero value
directions give distinct predecessors, including for rectangular states. -/
theorem singular_update_collision {beta : ℝ} (lam : ℝ) (k : Fin d → ℝ) (v a : Fin h → ℝ)
    (S : headState d h) (hs : beta * normSq k = 1) :
    gdnStep lam beta k v (S + vecMulVec k a) = gdnStep lam beta k v S ∧
      (a ≠ 0 → S + vecMulVec k a ≠ S) := by
  constructor
  · have kill : (1 - beta • vecMulVec k k) * vecMulVec k a = 0 := by
      rw [Matrix.sub_mul, Matrix.one_mul, Matrix.smul_mul, outer_product_mul, smul_smul, hs,
        one_smul, sub_self]
    simp [gdnStep, Matrix.mul_add, kill]
  · intro ha heq
    have hk : k ≠ 0 := by
      rintro rfl
      simp [normSq] at hs
    obtain ⟨i, hi⟩ := Function.ne_iff.mp hk
    obtain ⟨j, hj⟩ := Function.ne_iff.mp ha
    have hz := congrArg (fun T : headState d h => T i j) heq
    exact mul_ne_zero hi hj (by simpa only [Matrix.add_apply, add_eq_left, vecMulVec_apply] using hz)

/-- Zero decay erases the predecessor from both outputs. Replaying from zero
therefore gives exactly the same next state. -/
theorem zero_decay_replay (beta : ℝ) (k : Fin d → ℝ) (v : Fin h → ℝ) (S : headState d h) :
    loggedDelta 0 beta k v S = beta • v ∧
    gdnStep 0 beta k v S = beta • vecMulVec k v ∧
    gdnStep 0 beta k v 0 = gdnStep 0 beta k v S := by
  simp [loggedDelta, gdnStep]

/-- Undo the last step first. The chronological entry at time t records the
outer product written there. A local arithmetic defect enters after division. -/
def rollback (lam : ℕ → ℝ) (write defect : ℕ → headState d h) :
    ℕ → headState d h → headState d h
  | 0, terminal => terminal
  | t + 1, terminal => rollback lam write defect t
      ((lam t)⁻¹ • (terminal - write t) + defect t)

/-- Exact expansion of terminal and local errors relative to the forward trajectory. -/
theorem rollback_error_expansion (lam : ℕ → ℝ) (write defect S : ℕ → headState d h) (r : ℕ)
    (hl : ∀ t < r, lam t ≠ 0) (step : ∀ t < r, S (t + 1) = lam t • S t + write t)
    (E : headState d h) :
    rollback lam write defect r (S r + E) = S 0 + (∏ t ∈ range r, (lam t)⁻¹) • E +
      ∑ j ∈ range r, (∏ i ∈ range j, (lam i)⁻¹) • defect j := by
  induction r generalizing E with
  | zero => simp [rollback]
  | succ r ih =>
    rw [rollback, step r (by omega)]
    rw [show lam r • S r + write r + E - write r = lam r • S r + E by abel,
      smul_add, inv_smul_smul₀ (hl r (by omega)), add_assoc,
      ih (fun t ht => hl t (by omega)) (fun t ht => step t (by omega)),
      prod_range_succ, sum_range_succ, smul_add, smul_smul]
    abel

/-- With fixed logs the terminal perturbation is amplified by exactly the reciprocal
decay product. In particular the unperturbed terminal state rolls back exactly. -/
theorem rollback_terminal_perturbation (lam : ℕ → ℝ) (write S : ℕ → headState d h) (r : ℕ)
    (hl : ∀ t < r, 0 < lam t) (step : ∀ t < r, S (t + 1) = lam t • S t + write t)
    (E : headState d h) :
    rollback lam write 0 r (S r) = S 0 ∧
    rollback lam write 0 r (S r + E) - S 0 = (∏ t ∈ range r, (lam t)⁻¹) • E := by
  have exactAt := rollback_error_expansion lam write 0 S r (fun t ht => (hl t ht).ne') step
  exact ⟨by simpa using exactAt 0, by simp [exactAt]⟩

/-! ## Balance between backward undo and forward replay -/

/-- Decay at which the two error budgets meet. -/
def lamStar (A B r W : ℝ) : ℝ := (A / B) ^ (1 / (r + W))

/-- Worst-case value of the smaller of the two budgets over admissible decays. -/
def tMin (A B r W : ℝ) : ℝ := A ^ (W / (r + W)) * B ^ (r / (r + W))

/-- The crossing is admissible and both budgets attain the same value there. -/
theorem decay_balance {A B r W : ℝ} (hA : 0 < A) (hAB : A ≤ B) (hr : 0 < r) (hW : 0 < W) :
    let s := lamStar A B r W
    s ∈ Set.Ioc 0 1 ∧ A * s ^ (-r) = tMin A B r W ∧ B * s ^ W = tMin A B r W := by
  intro s
  have hB := hA.trans_le hAB
  have hs : 0 < s := Real.rpow_pos_of_pos (div_pos hA hB) _
  have hsum := add_pos hr hW
  have hlog : Real.log s = (1 / (r + W)) * (Real.log A - Real.log B) := by
    rw [show s = (A / B) ^ (1 / (r + W)) from rfl, Real.log_rpow (div_pos hA hB),
      Real.log_div hA.ne' hB.ne']
  refine ⟨⟨hs, Real.rpow_le_one (div_pos hA hB).le ((div_le_one hB).2 hAB)
    (one_div_pos.mpr hsum).le⟩, ?_, ?_⟩ <;> unfold tMin
  all_goals
    apply Real.log_injOn_pos (Set.mem_Ioi.mpr (by positivity)) (Set.mem_Ioi.mpr (by positivity))
    rw [Real.log_mul (by positivity) (by positivity), Real.log_mul (by positivity) (by positivity),
      Real.log_rpow hs, Real.log_rpow hA, Real.log_rpow hB, hlog]
    field_simp
    ring

/-- On each side of the crossing its corresponding budget controls the minimum.
The bound in fact holds for every positive decay. -/
theorem decay_minimax {A B r W lam : ℝ} (hA : 0 < A) (hAB : A ≤ B) (hr : 0 < r)
    (hW : 0 < W) (hl : 0 < lam) :
    let s := lamStar A B r W
    let T := tMin A B r W
    (s ≤ lam → A * lam ^ (-r) ≤ T) ∧ (lam ≤ s → B * lam ^ W ≤ T) ∧
      min (A * lam ^ (-r)) (B * lam ^ W) ≤ T := by
  intro s T
  obtain ⟨hs, ha, hb⟩ := decay_balance hA hAB hr hW
  have slow (h : s ≤ lam) : A * lam ^ (-r) ≤ T :=
    (mul_le_mul_of_nonneg_left
      (Real.rpow_le_rpow_of_nonpos hs.1 h (neg_nonpos.mpr hr.le)) hA.le).trans_eq ha
  have fast (h : lam ≤ s) : B * lam ^ W ≤ T :=
    (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow hl.le h hW.le) (hA.le.trans hAB)).trans_eq hb
  exact ⟨slow, fast, (le_total s lam).elim (fun h => (min_le_left ..).trans (slow h))
    (fun h => (min_le_right ..).trans (fast h))⟩

/-- At the 64-step crossing both certificates exceed the tolerance. The open
interval between the two threshold decays is exactly the region of joint failure. -/
theorem decay_gap_witness :
    let A := (10 : ℝ) ^ (-7 : ℝ)
    let s := lamStar A 1 64 64
    let tol := (10 : ℝ) ^ (-4 : ℝ)
    let lo := (10 : ℝ) ^ (-4 / 64 : ℝ)
    let hi := (10 : ℝ) ^ (-3 / 64 : ℝ)
    tMin A 1 64 64 = (10 : ℝ) ^ (-7 / 2 : ℝ) ∧ tol < tMin A 1 64 64 ∧
      s ∈ Set.Ioc 0 1 ∧ tol < A * s ^ (-64 : ℝ) ∧ tol < (1 : ℝ) * s ^ (64 : ℝ) ∧
      ∀ lam : ℝ, 0 < lam → (lam ∈ Set.Ioo lo hi ↔
        tol < A * lam ^ (-64 : ℝ) ∧ tol < lam ^ (64 : ℝ)) := by
  intro A s tol lo hi
  have hA : 0 < A := Real.rpow_pos_of_pos (by norm_num) _
  have hAB : A ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos (by norm_num) (by norm_num)
  obtain ⟨hs, ha, hb⟩ := decay_balance hA hAB (r := 64) (W := 64) (by norm_num) (by norm_num)
  have ht : tMin A 1 64 64 = (10 : ℝ) ^ (-7 / 2 : ℝ) := by
    rw [tMin, Real.one_rpow, mul_one, show A = (10 : ℝ) ^ (-7 : ℝ) from rfl,
      ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 10)]
    congr 1
    norm_num
  have hgap : tol < tMin A 1 64 64 :=
    ht ▸ Real.rpow_lt_rpow_of_exponent_lt (by norm_num) (by norm_num)
  refine ⟨ht, hgap, hs, ha.symm ▸ hgap, hb.symm ▸ hgap, fun lam hl => ?_⟩
  have loEq : lo ^ (64 : ℝ) = tol := by
    dsimp [lo, tol]
    rw [← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 10)]
    norm_num
  have hiEq : A * hi ^ (-64 : ℝ) = tol := by
    dsimp [hi, A, tol]
    rw [← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 10), ← Real.rpow_add (by norm_num : (0 : ℝ) < 10)]
    norm_num
  have slow : tol < A * lam ^ (-64 : ℝ) ↔ lam < hi := by
    rw [← hiEq, mul_lt_mul_iff_right₀ hA]
    exact Real.rpow_lt_rpow_iff_of_neg (Real.rpow_pos_of_pos (by norm_num) _) hl (by norm_num)
  have fast : tol < lam ^ (64 : ℝ) ↔ lo < lam := by
    rw [← loEq]
    exact Real.rpow_lt_rpow_iff (Real.rpow_nonneg (by norm_num) _) hl.le (by norm_num)
  rw [slow, fast, Set.mem_Ioo, and_comm]

/-- The snapshot includes three convolution rows. Each incremental ledger includes
one evicted row. Shared keys are stored once per key head, with a gate per value head. -/
theorem qfn_snapshot_and_undo_bytes :
    let dense := 36 * 48 * 128 * 128 * 4
    let row := 36 * (16 + 16 + 48) * 128 * 4
    let image := dense + 3 * row
    let packed := row + 36 * 48 * (128 + 128 + 1) * 4
    let shared := row + 36 * (16 * 128 + 48 * (128 + 1)) * 4
    let aligned := row + 36 * 48 * (((257 * 4 + 63) / 64) * 64)
    dense = 113246208 ∧ row = 1474560 ∧ 3 * row = 4423680 ∧ image = 117669888 ∧
      packed = 3250944 ∧ 36 * packed < image ∧ image < 37 * packed ∧
      shared = 2661120 ∧ 44 * shared < image ∧ image < 45 * shared ∧
      aligned = 3354624 ∧ 35 * aligned < image ∧ image < 36 * aligned := by
  decide

/-- Native recurrence retention at capacity sixteen charges a header, three dense
checkpoints and sixteen aligned records per head. -/
theorem qfn_native_retention_bytes :
    let cap : ℕ := 16
    let stride := ((257 * 4 + 63) / 64) * 64
    36 * 48 * (64 + (1 + cap / 8) * (128 * 128 * 4) + cap * stride) = 369930240 := by
  decide

/-! ## Maximal coupling and logit perturbations -/

/-- Total variation on a finite vocabulary. -/
def tv (p q : Fin V → ℝ) : ℝ := (1 / 2) * ∑ x, |p x - q x|

/-- Unconditional probability of keeping the proposal. -/
def acceptRate (p q : Fin V → ℝ) : ℝ := ∑ x, min (p x) (q x)

private theorem token_mass (p q : ℝ) : min p q + max (p - q) 0 = p := by
  rcases le_total p q with h | h
  · rw [min_eq_left h, max_eq_right (sub_nonpos.mpr h), add_zero]
  · rw [min_eq_right h, max_eq_left (sub_nonneg.mpr h)]
    ring

/-- The rejected mass is the positive residual, and acceptance is one minus TV.
Only the unit sums are needed for these identities. -/
theorem coupling_mass_identities (p q : Fin V → ℝ) (hp : ∑ i, p i = 1) (hq : ∑ i, q i = 1) :
    (∑ i, max (p i - q i) 0) = tv p q ∧ acceptRate p q = 1 - tv p q := by
  have twice (x : ℝ) : 2 * max x 0 = |x| + x := by
    rcases le_total x 0 with h | h
    · rw [max_eq_right h, abs_of_nonpos h]
      ring
    · rw [max_eq_left h, abs_of_nonneg h]
      ring
  have hd : 2 * (∑ i, max (p i - q i) 0) = ∑ i, |p i - q i| := by
    simp only [mul_sum, twice, sum_add_distrib, sum_sub_distrib, hp, hq, sub_self, add_zero]
  have ha : acceptRate p q + (∑ i, max (p i - q i) 0) = 1 := by
    simpa only [acceptRate, ← sum_add_distrib, token_mass] using hp
  unfold tv
  constructor <;> linarith

/-- On rejection the normalized residual is a probability law. Mixing it with
the accepted mass gives the exact target probability at every token. -/
theorem speculative_output_exact (p q : Fin V → ℝ) (hp : ∑ i, p i = 1) (hq : ∑ i, q i = 1)
    (ht : 0 < tv p q) :
    (∀ i, 0 ≤ max (p i - q i) 0 / tv p q) ∧
    (∑ i, max (p i - q i) 0 / tv p q) = 1 ∧
    ∀ i, min (p i) (q i) + tv p q * (max (p i - q i) 0 / tv p q) = p i := by
  refine ⟨fun i => div_nonneg (le_max_right ..) ht.le, ?_, fun i => ?_⟩
  · rw [← sum_div, (coupling_mass_identities p q hp hq).1, div_self ht.ne']
  · rw [mul_div_cancel₀ _ ht.ne', token_mass]

/-- With zero total variation the proposal equals the target and every draw is accepted. -/
theorem zero_tv_full_acceptance (p q : Fin V → ℝ) (hp : ∑ i, p i = 1) (ht : tv p q = 0) :
    p = q ∧ acceptRate p q = 1 := by
  have hz : ∑ i, |p i - q i| = 0 := by unfold tv at ht; linarith
  have heq : p = q := funext fun i => sub_eq_zero.mp (abs_eq_zero.mp
    ((sum_eq_zero_iff_of_nonneg fun j _ => abs_nonneg (p j - q j)).mp hz i (mem_univ i)))
  exact ⟨heq, by simpa [heq, acceptRate] using hp⟩

/-- Any joint law with these marginals has agreement probability at most the
overlap used by speculative sampling. -/
theorem coupling_agreement_le (p q : Fin V → ℝ) (joint : Fin V → Fin V → ℝ)
    (hn : ∀ i j, 0 ≤ joint i j) (row : ∀ i, ∑ j, joint i j = p i)
    (col : ∀ j, ∑ i, joint i j = q j) : (∑ i, joint i i) ≤ acceptRate p q := by
  apply sum_le_sum
  intro i _
  apply le_min
  · rw [← row]
    exact single_le_sum (fun j _ => hn i j) (mem_univ i)
  · rw [← col]
    exact single_le_sum (fun j _ => hn j i) (mem_univ i)

/-- Individual softmax probability with the same partition as the event certificate. -/
def softmax (z : Fin V → ℝ) (i : Fin V) : ℝ := Real.exp (z i) / eventWeight z univ

private theorem softmax_sum [Nonempty (Fin V)] (z : Fin V → ℝ) : ∑ i, softmax z i = 1 := by
  have h : 0 < eventWeight z univ := sum_pos (fun i _ => Real.exp_pos (z i)) univ_nonempty
  simp only [softmax, ← sum_div]
  exact div_self h.ne'

private theorem softmax_tv_event [Nonempty (Fin V)] (z w : Fin V → ℝ) :
    let A := univ.filter fun i => softmax w i ≤ softmax z i
    tv (softmax z) (softmax w) = eventMass z A - eventMass w A := by
  intro A
  rw [← (coupling_mass_identities _ _ (softmax_sum z) (softmax_sum w)).1]
  have mass (x : Fin V → ℝ) : eventMass x A = ∑ i ∈ A, softmax x i := by
    simp only [eventMass, softmax, ← sum_div, eventWeight]
  rw [mass, mass, ← sum_sub_distrib, Finset.sum_filter]
  apply sum_congr rfl
  intro i _
  split_ifs with h
  · exact max_eq_left (sub_nonneg.mpr h)
  · exact max_eq_right (sub_nonpos.mpr (le_of_not_ge h))

private theorem tanh_half_eq (x : ℝ) :
    Real.tanh (x / 2) = (Real.exp x - 1) / (Real.exp x + 1) := by
  rw [Real.tanh_eq, Real.exp_neg, show Real.exp x = Real.exp (x / 2) ^ 2 by
    rw [sq, ← Real.exp_add]; congr 1; ring]
  field_simp

/-- The sharp coordinatewise perturbation bound, obtained on the event of positive
probability difference. It also holds for the empty vocabulary. -/
theorem softmax_tv_linf (z w : Fin V → ℝ) {ε : ℝ} (he : 0 ≤ ε)
    (h : ∀ i, |z i - w i| ≤ ε) : tv (softmax z) (softmax w) ≤ Real.tanh (ε / 2) := by
  classical
  cases isEmpty_or_nonempty (Fin V) with
  | inl empty =>
    simp only [tv, sum_of_isEmpty, mul_zero, tanh_half_eq]
    exact div_nonneg (sub_nonneg.mpr (Real.one_le_exp he)) (by positivity)
  | inr nonempty =>
    obtain ⟨j, _, hj⟩ := exists_max_image univ w univ_nonempty
    let A := univ.filter fun i => softmax w i ≤ softmax z i
    let Z := ((Fintype.card (Fin V) - 1 : ℕ) : ℝ) * Real.exp (- (0 : ℝ))
    let K := Real.exp (2 * ε)
    have bound := ProjectionSubspaceBilinearAndMargin.top_one_event_certificate w z A j 0 ε he
      (fun i _ => by simpa using hj i (mem_univ i)) h
    have ha : 0 ≤ min (Z / (1 + Z)) (ProjectionSubspaceBilinearAndMargin.aStar K) := by
      dsimp [Z, K, ProjectionSubspaceBilinearAndMargin.aStar]
      positivity
    rw [softmax_tv_event]
    exact (bound.trans (ProjectionSubspaceBilinearAndMargin.margin_bound_peak
      (Real.one_le_exp (by linarith : 0 ≤ 2 * ε)) ha)).trans_eq
      (ProjectionSubspaceBilinearAndMargin.margin_peak_eq_tanh ε)

/-- Swapped binary logits attain the bound. Their Euclidean distance is exactly
√2 times their coordinatewise distance, giving sharpness for both norms. -/
theorem binary_softmax_attainment {ε : ℝ} (he : 0 ≤ ε) :
    let z : Fin 2 → ℝ := ![ε, 0]
    let w : Fin 2 → ℝ := ![0, ε]
    tv (softmax z) (softmax w) = Real.tanh (ε / 2) ∧
      √(∑ i, (z i - w i) ^ 2) = √2 * ε := by
  intro z w
  have h := Real.one_le_exp he
  constructor
  · simp [tv, softmax, eventWeight, z, w, Fin.sum_univ_two, tanh_half_eq,
      add_comm 1 (Real.exp ε), ← sub_div, abs_div, abs_of_nonneg (sub_nonneg.mpr h),
      abs_of_nonpos (sub_nonpos.mpr h), abs_of_pos (show 0 < Real.exp ε + 1 by positivity)]
    ring
  · simp only [z, w, Fin.sum_univ_two, cons_val_zero, cons_val_one, sub_zero,
      zero_sub, neg_sq]
    rw [← two_mul, Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2), Real.sqrt_sq he]

/-- The diameter of the coordinate perturbations is at most √2 times the
Euclidean radius. Distinct coordinates consume separate squared-norm terms. -/
theorem logit_spread_le_l2 (z w : Fin V → ℝ) {ε : ℝ} (he : 0 ≤ ε)
    (h : ∑ k, (z k - w k) ^ 2 ≤ ε ^ 2) (i j : Fin V) :
    (z i - w i) - (z j - w j) ≤ √2 * ε := by
  by_cases hij : i = j
  · subst j
    simp [mul_nonneg (Real.sqrt_nonneg _) he]
  have hp : (z i - w i) ^ 2 + (z j - w j) ^ 2 ≤ ε ^ 2 := by
    refine le_trans ?_ h
    rw [← sum_pair (f := fun k => (z k - w k) ^ 2) hij]
    exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun _ _ _ => sq_nonneg _
  have hsq : ((z i - w i) - (z j - w j)) ^ 2 ≤ (√2 * ε) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
    nlinarith only [hp, sq_nonneg ((z i - w i) + (z j - w j))]
  exact le_of_sq_le_sq hsq (mul_nonneg (Real.sqrt_nonneg _) he)

private theorem softmax_shift (z : Fin V → ℝ) (c : ℝ) :
    softmax (fun i => z i - c) = softmax z := by
  funext i
  simp only [softmax, eventWeight, Real.exp_sub, ← sum_div]
  rw [div_div_div_cancel_right₀ (Real.exp_pos c).ne']

/-- Centering at the midpoint of the extremal perturbations gives the sharp
Euclidean certificate for every finite vocabulary. -/
theorem softmax_tv_l2 (z w : Fin V → ℝ) {ε : ℝ} (he : 0 ≤ ε)
    (h : ∑ k, (z k - w k) ^ 2 ≤ ε ^ 2) :
    tv (softmax z) (softmax w) ≤ Real.tanh (ε / (2 * √2)) := by
  have hr : 0 ≤ ε / √2 := by positivity
  rw [mul_comm 2, ← div_div]
  cases isEmpty_or_nonempty (Fin V) with
  | inl empty => exact softmax_tv_linf _ _ hr fun i => isEmptyElim i
  | inr nonempty =>
    let D := fun i => z i - w i
    obtain ⟨hi, _, hhi⟩ := exists_max_image univ D univ_nonempty
    obtain ⟨lo, _, hlo⟩ := exists_min_image univ D univ_nonempty
    let c := (D hi + D lo) / 2
    rw [← softmax_shift z c]
    apply softmax_tv_linf _ _ hr
    intro i
    have hd := logit_spread_le_l2 z w he h hi lo
    have hs : ε / √2 = (√2 * ε) / 2 := by
      field_simp
      nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
    rw [hs, abs_le]
    dsimp [c, D] at *
    constructor <;> linarith [hhi i (mem_univ i), hlo i (mem_univ i)]

/-- Certified lower bound on the probability of accepting the proposal. -/
theorem softmax_acceptance_floor [Nonempty (Fin V)] (z w : Fin V → ℝ) {ε : ℝ} (he : 0 ≤ ε)
    (h : ∀ i, |z i - w i| ≤ ε) :
    1 - Real.tanh (ε / 2) ≤ acceptRate (softmax z) (softmax w) := by
  rw [(coupling_mass_identities _ _ (softmax_sum z) (softmax_sum w)).2]
  exact sub_le_sub_left (softmax_tv_linf z w he h) _

/-! ## Accepted prefix length, partition certificates and communication -/

/-- With constant conditional acceptance α, the first rejection after j accepted
drafts has mass αʲ(1−α). The cap contributes its entire remaining mass αᴷ.
The expectation includes one verified output even for an empty draft. -/
theorem expected_tokens_geometric (α : ℝ) (K : ℕ) :
    (∑ j ∈ range K, (j + 1 : ℝ) * (α ^ j * (1 - α))) + (K + 1 : ℝ) * α ^ K =
      ∑ i ∈ range (K + 1), α ^ i ∧
    (1 - α) * (∑ i ∈ range (K + 1), α ^ i) = 1 - α ^ (K + 1) := by
  refine ⟨?_, mul_neg_geom_sum α (K + 1)⟩
  induction K with
  | zero => simp
  | succ K ih =>
    rw [sum_range_succ (fun j : ℕ => (j + 1 : ℝ) * (α ^ j * (1 - α))),
      sum_range_succ (fun i => α ^ i) (K + 1), ← ih, pow_succ]
    push_cast
    ring

/-- Strict speedup compares the expected accepted prefix with the total draft cost.
In particular the first-position acceptance must exceed the per-token cost. -/
theorem wall_clock_speedup {α c : ℝ} {K : ℕ} (hK : 0 < K) (ha : α ∈ Set.Icc 0 1) :
    let gain := K * c + 1 < ∑ i ∈ range (K + 1), α ^ i
    (gain ↔ K * c < ∑ i ∈ range K, α ^ (i + 1)) ∧ (gain → c < α) := by
  intro gain
  have iffGain : gain ↔ K * c < ∑ i ∈ range K, α ^ (i + 1) := by
    dsimp [gain]
    rw [sum_range_succ']
    simp only [pow_zero, add_lt_add_iff_right]
  refine ⟨iffGain, fun hg => ?_⟩
  have bound : (∑ i ∈ range K, α ^ (i + 1)) ≤ K * α := calc
    _ ≤ ∑ _i ∈ range K, α := sum_le_sum fun i _ => by
      rw [pow_succ]
      exact mul_le_of_le_one_left ha.1 (pow_le_one₀ ha.1 ha.2)
    _ = _ := by simp
  exact (mul_lt_mul_iff_right₀ (Nat.cast_pos.mpr hK)).mp ((iffGain.mp hg).trans_le bound)

/-- A one-token draft ties at equal cost and acceptance. With acceptance one half
and cost two fifths the two-token draft strictly loses. -/
theorem speedup_boundary_examples (α : ℝ) :
    (∑ i ∈ range (1 + 1), α ^ i) = 1 * α + 1 ∧
    (2 / 5 : ℝ) < 1 / 2 ∧
    (∑ i ∈ range (2 + 1), (1 / 2 : ℝ) ^ i) < 2 * (2 / 5) + 1 := by
  norm_num [sum_range_succ, add_comm]

/-- Upper partition bounds certify acceptance, including equality. Lower bounds
certify strict rejection under the same comparison convention. -/
theorem partition_decision_certificates {lo Z hi u qx : ℝ} (z : ℝ)
    (hl : 0 < lo) (hlZ : lo ≤ Z) (hZh : Z ≤ hi) (huq : 0 ≤ u * qx) :
    (u * qx * hi ≤ Real.exp z → u * qx ≤ Real.exp z / Z) ∧
    (Real.exp z < u * qx * lo → Real.exp z / Z < u * qx) := by
  have hZ := hl.trans_le hlZ
  exact ⟨fun h => (le_div_iff₀ hZ).2 ((mul_le_mul_of_nonneg_left hZh huq).trans h),
    fun h => (div_lt_iff₀ hZ).2 (h.trans_le (mul_le_mul_of_nonneg_left hlZ huq))⟩

/-- The exact partition of logits (0,−20) strictly rejects at threshold one.
Round-to-nearest-even binary32 addition yields exactly one on the unit binade. -/
theorem fp32_partition_rounding_trap :
    let Z := 1 + Real.exp (-20)
    1 < Z ∧ 1 / Z < 1 ∧ QSAExactIEEEUnderflowAndAbsorption.roundF32InBinade 0 Z = 1 := by
  intro Z
  have hp := Real.exp_pos (-20)
  have hZ : 1 < Z := lt_add_of_pos_right 1 hp
  refine ⟨hZ, (div_lt_one (zero_lt_one.trans hZ)).2 hZ, ?_⟩
  apply QSAExactIEEEUnderflowAndAbsorption.roundF32_add_eq_of_absorbed
  · refine ⟨by norm_num, hp.le, ?_⟩
    have h1 : (5 / 2 : ℝ) ≤ Real.exp 1 := by
      linarith [Real.quadratic_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 1)]
    have h20 : (2 : ℝ) ^ 24 < Real.exp 20 := calc
      _ < (5 / 2 : ℝ) ^ 20 := by norm_num
      _ ≤ Real.exp 1 ^ 20 := pow_le_pow_left₀ (by norm_num) h1 _
      _ = _ := by rw [← Real.exp_nat_mul]; norm_num
    rw [Real.exp_neg]
    norm_num [QSAExactIEEEUnderflowAndAbsorption.halfUlp32] at ⊢ h20
    rw [one_div]
    exact (inv_lt_inv₀ (Real.exp_pos 20) (by norm_num : (0 : ℝ) < 16777216)).2 h20
  · exact ⟨8388608, by norm_num [QSAExactIEEEUnderflowAndAbsorption.ulp32]⟩

/-- For sixteen rows, each rank contributes twelve summary bytes per row.
Ring AllGather transmits each contributed byte to the other P−1 ranks. Both
wire ratios compare aggregate traffic over the same ranks and rows. -/
theorem tp_ring_wire_ledger :
    let rows : ℕ := 16
    let denseRow := 248320 * 4
    let payload := fun (p : ℕ) => rows * p * 12
    let summaryWire := fun p => payload p * (p - 1)
    let denseWire := fun (p : ℕ) => rows * denseRow * (p - 1)
    denseRow = 993280 ∧ payload 4 = 768 ∧ payload 8 = 1536 ∧
      summaryWire 4 = 2304 ∧ summaryWire 8 = 10752 ∧
      denseWire 4 = 47677440 ∧ denseWire 8 = 111247360 ∧
      (denseWire 4 : ℚ) / summaryWire 4 = 20693 + 1 / 3 ∧
      (denseWire 8 : ℚ) / summaryWire 8 = 10346 + 2 / 3 := by
  norm_num

end

end MLResearch.GDNUndoLogAndSelfSpeculation
