/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.QFNRegimeStratifiedGDNStateAndStationarity

/-! # Batched GDN state storage, dynamic excursions and precision

Times use common units within each formula. Byte floors count payload only.
Orthogonal writes are paired unit key/value writes at learning rate one.
The precision model describes normal finite states and rounded storage.
-/

namespace MLResearch.QFNBatchedFP16GDNStateDominance

open Finset GDNContractiveQuantAndDecay QFNRegimeStratifiedGDNStateAndStationarity
noncomputable section

section Roofline

/-- Ideal time to execute work with given sustainable arithmetic rate and bandwidth. -/
def roof (work bytes rate bw : ℝ) := max (work / rate) (bytes / bw)

/-- Counting two FP32 factors or one full FP32 square gives the oracle payload fraction. -/
theorem stratified_payload (f m s rf rm d : ℝ) (hd : 0 < d) (hn : f + m + s = 1) :
    (4 * (s*d^2 + m*(2*rm*d) + f*(2*rf*d))) / (4*d^2) = budget f m s rf rm d := by
  have h := stratified_bytes f m s rf rm d hd (by linarith)
  rw [hn] at h
  simp only [one_mul, div_one] at h
  convert h using 1
  ring

/-- Halving word width halves both resident storage and read-plus-write traffic. -/
theorem dense_half_payload {n : ℝ} (hn : 0 < n) :
    (2*n)/(4*n) = 1/2 ∧ (2*(2*n))/(2*(4*n)) = 1/2 := by
  constructor <;> field_simp <;> ring

/-- Necessary and sufficient byte and pure streaming time comparison against free factor updates. -/
theorem strict_zero_svd_oracle {bytes bw F : ℝ} (hb : 0 < bytes) (hw : 0 < bw) :
    (bytes/2 < bytes*F ↔ 1/2 < F) ∧ (bytes/2/bw < bytes*F/bw ↔ 1/2 < F) := by
  have h : bytes/2 < bytes*F ↔ 1/2 < F := by
    rw [div_eq_mul_one_div bytes, mul_lt_mul_iff_right₀ hb]
  exact ⟨h, (div_lt_div_iff_of_pos_right hw).trans h⟩

/-- The audited ranks exceed the half-width floor, and the B=64 oracle loses by 401 µs. -/
theorem qfn_oracle_separation :
    budget (266/1728) (758/1728) (704/1728) 2 32 128 = 17461/27648 ∧
    (1/2 : ℝ) < 17461/27648 ∧ (9.255 : ℝ) - 8.854 = 0.401 := by
  exact ⟨qfn_budget.1, by norm_num, by norm_num⟩

/-- Below the ridge the bandwidth term attains the roofline time. -/
theorem memory_roof {w b p v : ℝ} (hb : 0 < b) (hp : 0 < p) (hv : 0 < v)
    (h : w/b ≤ p/v) : roof w b p v = b/v := by
  apply max_eq_right
  exact (div_le_div_iff₀ hp hv).2 (by linarith [(div_le_div_iff₀ hb hv).1 h])

/-- Above the ridge only the arithmetic term attains the maximum. -/
theorem compute_roof {w b p v : ℝ} (hb : 0 < b) (hp : 0 < p) (hv : 0 < v)
    (h : p/v < w/b) : roof w b p v = w/p ∧ b/v < w/p := by
  have ht : b/v < w/p := (div_lt_div_iff₀ hv hp).2 (by linarith [(div_lt_div_iff₀ hv hb).1 h])
  exact ⟨max_eq_left ht.le, ht⟩

/-- Across a ridge crossing the time ratio is the work multiple times dense AI / ridge AI. -/
theorem brand_roof_ratio {w b ws bs p v k : ℝ} (hw : 0 < w) (hb : 0 < b)
    (hs : 0 < bs) (hp : 0 < p) (hv : 0 < v) (hd : w/b ≤ p/v) (hc : p/v < ws/bs)
    (hk : k ≤ ws/w) :
    roof ws bs p v / roof w b p v = (ws/w) * (w/b) / (p/v) ∧
    k * (w/b) / (p/v) ≤ roof ws bs p v / roof w b p v ∧
    (114688 : ℝ)/131072 = 7/8 := by
  rw [(compute_roof hs hp hv hc).1, memory_roof hb hp hv hd]
  have he : ws/p/(b/v) = (ws/w)*(w/b)/(p/v) := by field_simp
  exact ⟨he, he ▸ div_le_div_of_nonneg_right
    (mul_le_mul_of_nonneg_right hk (by positivity)) (by positivity), by norm_num⟩

end Roofline

section Excursions

variable {d r : ℕ}

/-- Diagonal coefficients after coordinate writes. A fresh paired unit write resets its axis. -/
def axisState (a : ℕ → ℝ) (slot : ℕ → Fin d) (initial : Fin d → ℝ) :
    ℕ → Fin d → ℝ
  | 0 => initial
  | t+1 => fun i => if i = slot t then 1 else a t * axisState a slot initial t i

/-- Exact reduction of the GDN delta recurrence to independent retained singular coordinates. -/
theorem orthogonal_write_rollout (a : ℕ → ℝ) (slot : ℕ → Fin d) (initial : Fin d → ℝ) (W : ℕ) :
    let key := fun t (i : Fin d) => if i = slot t then (1 : ℝ) else 0
    gdnRollout a (fun _ => 1) key key (Matrix.diagonal initial) W =
      Matrix.diagonal (axisState a slot initial W) := by
  intro key
  induction W with
  | zero => rfl
  | succ t ih =>
    funext i j
    simp only [gdnRollout, ih, deltaMat, deltaOp, dot, key, axisState, Matrix.diagonal_apply]
    by_cases hi : i = slot t <;> by_cases hj : j = slot t <;> by_cases hij : i = j <;>
      simp_all

/-- A write at time t retains at least the product floor hi^age throughout a high-decay window. -/
theorem excursion_retention (a : ℕ → ℝ) (slot : ℕ → Fin d) (initial : Fin d → ℝ)
    {hi : ℝ} (h0 : 0 ≤ hi) (h1 : hi ≤ 1) (t age : ℕ)
    (h : ∀ k < age, hi ≤ a (t+1+k)) :
    hi^age ≤ axisState a slot initial (t+1+age) (slot t) := by
  induction age with
  | zero => simp [axisState]
  | succ n ih =>
    change hi^(n+1) ≤ if slot t = slot (t+1+n) then 1 else _
    split_ifs
    · exact pow_le_one₀ h0 h1
    · rw [pow_succ']
      exact mul_le_mul (h n (by omega)) (ih fun k hk => h k (by omega))
        (pow_nonneg h0 _) (h0.trans (h n (by omega)))

private lemma sum_emb_le {n : ℕ} (e : Fin n ↪ Fin d) (f : Fin d → ℝ) (hf : ∀ i, 0 ≤ f i) :
    ∑ i, f (e i) ≤ ∑ j, f j := by
  rw [← sum_map univ e f]
  exact sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun i _ _ => hf i)

private lemma sum_extend_zero {n : ℕ} (e : Fin n ↪ Fin d) (q : Fin n → ℝ)
    (f : Fin d → ℝ → ℝ) (hf : ∀ i, f i 0 = 0) :
    ∑ i, f i (Function.extend e q 0 i) = ∑ j, f (e j) (q j) := by
  rw [← sum_subset (s₁ := univ.map e) (subset_univ _) (fun i _ hi => by
    rw [Function.extend_apply' (f := e) q (0 : Fin d → ℝ) i (by simpa using hi)]
    exact hf i), sum_map]
  simp [e.injective.extend_apply]

/-- Euclidean directional gain of an error matrix on a nonzero probe. -/
def gainAt (D : State d d) (q : Fin d → ℝ) := √(normSq (D.mulVec q)) / √(normSq q)

/-- In singular coordinates any rank-r competitor misses a direction in every (r+1)-block.
The least magnitude in that block bounds both a directional gain and the full Frobenius error. -/
theorem singular_block_obstruction (s : Fin d → ℝ) (e : Fin (r+1) ↪ Fin d) (A : State d d)
    (hr : A.rank ≤ r) {σ : ℝ} (h0 : 0 ≤ σ) (hs : ∀ i, σ ≤ |s (e i)|) :
    (∃ x, 0 < normSq x ∧ σ ≤ gainAt (Matrix.diagonal s - A) x) ∧
    σ ≤ √(frobSq (Matrix.diagonal s - A)) := by
  let C := A.submatrix e e
  have hc := (A.rank_submatrix_le e e).trans hr
  have hz : C.det = 0 := by
    by_contra hn
    have hfull := Matrix.rank_of_det_ne_zero hn
    change C.rank ≤ r at hc
    simp only [Fintype.card_fin] at hfull
    omega
  obtain ⟨q, hq, hker⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hz
  have hpos : 0 < normSq q := by
    obtain ⟨i, hi⟩ : ∃ i, q i ≠ 0 := by simpa [funext_iff] using hq
    exact sum_pos' (fun _ _ => sq_nonneg _) ⟨i, mem_univ _, sq_pos_of_ne_zero hi⟩
  let E := (Matrix.diagonal s - A).submatrix e e
  have hact : ∀ i, (∑ j, E i j * q j) = s (e i) * q i := by
    intro i
    have h := congrFun hker i
    change ∑ j, A (e i) (e j) * q j = 0 at h
    simp [E, Matrix.submatrix_apply, Matrix.diagonal_apply, sub_mul, sum_sub_distrib,
      e.injective.eq_iff, ite_mul, h]
  have hbound : σ^2 * normSq q ≤ normSq (fun i => s (e i)*q i) := by
    unfold normSq
    rw [mul_sum]
    apply sum_le_sum
    intro i _
    rw [mul_pow]
    exact mul_le_mul_of_nonneg_right (by simpa using pow_le_pow_left₀ h0 (hs i) 2)
      (sq_nonneg _)
  let D := Matrix.diagonal s - A
  let x := Function.extend e q (0 : Fin d → ℝ)
  have hx : normSq x = normSq q := sum_extend_zero e q (fun _ z => z^2) (by simp)
  have hDx (i : Fin (r+1)) : D.mulVec x (e i) = s (e i)*q i :=
    (sum_extend_zero e q (fun j z => D (e i) j * z) (by simp)).trans (hact i)
  have hrows := sum_emb_le e (fun j => (D.mulVec x j)^2) (fun _ => sq_nonneg _)
  simp only [hDx] at hrows
  have hlow := Real.sqrt_le_sqrt (hbound.trans hrows)
  rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq h0, ← hx] at hlow
  have hxp := Real.sqrt_pos.2 (hx.trans_gt hpos)
  refine ⟨⟨x, hx.trans_gt hpos, (le_div_iff₀ hxp).2 hlow⟩, ?_⟩
  have hup := readout_error_le D.transpose x
  change √(normSq (D.mulVec x)) ≤ _ at hup
  have htrans : frobSq D.transpose = frobSq D := sum_comm
  rw [htrans] at hup
  exact le_of_mul_le_mul_right (hlow.trans hup) hxp

/-- In ordered SVD coordinates the obstruction is exactly indexed by the first discarded value. -/
theorem first_discarded_singular_value {s : Fin d → ℝ} (hrd : r < d)
    (hs : Antitone s) (hn : ∀ i, 0 ≤ s i) (A : State d d) (hr : A.rank ≤ r) :
    (∃ x, 0 < normSq x ∧ s ⟨r, hrd⟩ ≤ gainAt (Matrix.diagonal s - A) x) ∧
    s ⟨r, hrd⟩ ≤ √(frobSq (Matrix.diagonal s - A)) := by
  apply singular_block_obstruction s (Fin.castLEEmb hrd) A hr (hn _)
  intro i
  rw [abs_of_nonneg (hn _)]
  exact hs (show i.val ≤ r by omega)

/-- W high-decay tokens containing r+1 distinct paired writes force a positive tail for any cap r. -/
theorem dynamic_excursion_obstruction (a : ℕ → ℝ) (slot : ℕ → Fin d) (initial : Fin d → ℝ)
    (W : ℕ) (e : Fin (r+1) ↪ Fin d) (hit : ∀ i, ∃ t < W, slot t = e i)
    {hi : ℝ} (h0 : 0 < hi) (h1 : hi ≤ 1) (high : ∀ t < W, hi ≤ a t)
    (A : State d d) (hr : A.rank ≤ r) :
    0 < hi^(W-1) ∧
      (∃ x, 0 < normSq x ∧ hi^(W-1) ≤ gainAt (Matrix.diagonal (axisState a slot initial W) - A) x) ∧
      hi^(W-1) ≤ √(frobSq (Matrix.diagonal (axisState a slot initial W) - A)) := by
  refine ⟨pow_pos h0 _, singular_block_obstruction _ e A hr (pow_nonneg h0.le _) ?_⟩
  intro i
  obtain ⟨t, ht, he⟩ := hit i
  have h := excursion_retention a slot initial h0.le h1 t (W-1-t) (fun k hk => high _ (by omega))
  rw [show t+1+(W-1-t) = W by omega, he] at h
  exact ((pow_le_pow_of_le_one h0.le h1 (Nat.sub_le _ _)).trans h).trans (le_abs_self _)

/-- A full-width projection preserves every stored state after any rounding and can hold rank 128. -/
theorem dense_full_width (stored : ℕ → State 128 128) (t : ℕ) :
    frobSq (stored t - 1 * stored t : State 128 128) = 0 ∧ (1 : State 128 128).rank = 128 := by
  constructor
  · rw [Matrix.one_mul, sub_self]
    simp [frobSq, normSq]
  · simp [Matrix.rank_one]

/-- Cross-prompt medians agree above 94%, yet over three quarters of heads visit the slow band. -/
theorem qfn_excursion_counts :
    (0.943 : ℝ) < (237+711+682)/1728 ∧ (0.77 : ℝ) ≤ 1331/1728 ∧
    (67/1728 : ℝ) < 0.039 ∧ (0.806 : ℝ) < 611/758 ∧ (0.041 : ℝ) < 11/266 := by
  norm_num

end Excursions

section Precision

/-- Unit roundoff at p significant bits under rounding to nearest. -/
def unitRoundoff (p : ℕ) : ℝ := (2^p)⁻¹

/-- FP16 has eleven significant bits and BF16 has eight. -/
theorem bf16_fp16_gap : unitRoundoff 8 = 8 * unitRoundoff 11 := by norm_num [unitRoundoff]

/-- FP32 has thirteen additional significant bits relative to FP16. -/
theorem fp16_fp32_gap : unitRoundoff 11 = 8192 * unitRoundoff 24 := by norm_num [unitRoundoff]

/-- Steady envelope when each step contributes at most u in normalized error units. -/
def steady (u a : ℝ) := u / (1-a)

/-- The constant-forcing recurrence converges to the steady envelope from any starting value. -/
theorem steady_limit (E : ℕ → ℝ) {a u : ℝ} (ha : 0 ≤ a) (h1 : a < 1)
    (step : ∀ t, E (t+1) = a * E t + u) :
    Filter.Tendsto E Filter.atTop (nhds (steady u a)) := by
  have hfix : a * steady u a + u = steady u a := by
    unfold steady
    field_simp [sub_ne_zero.mpr h1.ne']
    ring
  have hE : ∀ t, E t = steady u a + a^t * (E 0 - steady u a) := by
    intro t
    induction t with
    | zero => ring
    | succ t ih =>
      rw [step, ih, pow_succ]
      linarith only [hfix]
  simpa only [← hE, zero_mul, add_zero] using
    (tendsto_const_nhds (x := steady u a)).add
      ((tendsto_pow_atTop_nhds_zero_of_lt_one ha h1).mul_const (E 0 - steady u a))

/-- The eightfold steady separation holds throughout the contractive range. The envelope
is invariant even if the local perturbation changes sign at every step. -/
theorem steady_precision_separation {a : ℝ} (ha : 0 ≤ a) (h1 : a < 1) :
    steady (unitRoundoff 8) a = 8 * steady (unitRoundoff 11) a ∧
    ∀ (p : ℕ) (E : ℕ → ℝ), |E 0| ≤ steady (unitRoundoff p) a →
      (∀ t, |E (t+1) - a * E t| ≤ unitRoundoff p) →
      ∀ t, |E t| ≤ steady (unitRoundoff p) a := by
  constructor
  · rw [bf16_fp16_gap]
    unfold steady
    ring
  · intro p E init localBound t
    induction t with
    | zero => exact init
    | succ t ih =>
      calc
        |E (t+1)| = |(E (t+1)-a*E t) + a*E t| := by rw [sub_add_cancel]
        _ ≤ |E (t+1)-a*E t| + |a*E t| := abs_add_le _ _
        _ ≤ unitRoundoff p + a * steady (unitRoundoff p) a := by
          rw [abs_mul, abs_of_nonneg ha]
          exact add_le_add (localBound t) (mul_le_mul_of_nonneg_left ih ha)
        _ = _ := by unfold steady; field_simp [sub_ne_zero.mpr h1.ne']; ring

/-- Relative sufficient stagnation band, sharp on the inward side of a normal power of two. -/
def stagnationBand (u S : ℝ) := (u/2)*|S|

/-- The BF16 band is eight times wider. In a normal binade [b,2b) the relative band fits
inside half the smaller adjacent spacing, including the inward spacing at its lower endpoint. -/
theorem stagnation_separation (S : ℝ) :
    stagnationBand (unitRoundoff 8) S = 8 * stagnationBand (unitRoundoff 11) S ∧
    ∀ b u : ℝ, 0 < u → b ≤ |S| → |S| < 2*b →
      stagnationBand u S ≤ (if |S| = b then u*b else 2*u*b)/2 := by
  constructor
  · rw [bf16_fp16_gap]
    unfold stagnationBand
    ring
  · intro b u hu _ h2
    unfold stagnationBand
    split_ifs with h
    · rw [h]
      linarith
    · nlinarith [mul_lt_mul_of_pos_left h2 hu]

/-- For a positive normal power of two with normal predecessor S-u*S, crossing its inward
midpoint changes the nearest neighbor. Strict inequalities exclude the tie. -/
theorem inward_stagnation {S u δ : ℝ} (hS : 0 < S) (hδ : 0 ≤ δ)
    (hstep : δ ≤ u*S) :
    |(S-δ)-S| < |(S-δ)-(S-u*S)| ↔ |δ| < stagnationBand u S := by
  rw [show S-δ-S = -δ by ring, abs_neg, abs_of_nonneg hδ,
    abs_of_nonneg (show 0 ≤ S-δ-(S-u*S) by linarith)]
  simp only [stagnationBand, abs_of_pos hS]
  constructor <;> intro h <;> linarith

/-- Exact nearest-even storage on the normal binade [1/2,1], including its upper endpoint. -/
def roundBelowOne (p : ℕ) (x : ℚ) : ℚ :=
  let scaled := x * 2^p
  let lo : ℤ := ⌊scaled⌋
  let rem := scaled-lo
  let keep := rem < 1/2 ∨ (rem = 1/2 ∧ lo % 2 = 0)
  (if keep then (lo : ℚ) else lo+1) / 2^p

/-- On the normal binade [1/2,1], 1-2⁻¹⁰ is exactly two FP16 grid steps below one,
yet closer to one than to the adjacent BF16 predecessor. -/
theorem binary_update_witness :
    let x : ℝ := 1 - 1/1024
    x = 1 - 2*unitRoundoff 11 ∧ |x-1| < |x-(1-unitRoundoff 8)| ∧
    stagnationBand (unitRoundoff 11) 1 < |x-1| ∧ |x-1| < stagnationBand (unitRoundoff 8) 1 ∧
    roundBelowOne 11 (1-1/1024) = 1-1/1024 ∧ roundBelowOne 8 (1-1/1024) = 1 := by
  norm_num [unitRoundoff, stagnationBand, roundBelowOne]

end Precision

section Serving

/-- Resident or streamed fraction when p of the heads receive full-width storage. -/
def adaptiveFraction (p : ℝ) := (1+p)/2

/-- Counting full words on protected heads and half words elsewhere gives the mixed byte law. -/
theorem adaptive_bytes (s : ℝ) {n : ℝ} (hn : 0 < n) :
    (s*n*4 + (1-s)*n*2)/(4*n) = adaptiveFraction s := by
  unfold adaptiveFraction
  field_simp
  ring

/-- Under common bandwidth, read-plus-write time and resident capacity scale by the same fraction. -/
theorem adaptive_time_capacity {bytes bw : ℝ} (hb : 0 < bytes) (hw : 0 < bw)
    {s : ℝ} (hs : 0 ≤ s) :
    (2*(bytes*adaptiveFraction s)/bw)/(2*bytes/bw) = adaptiveFraction s ∧
    bytes/(bytes*adaptiveFraction s) = 1/adaptiveFraction s := by
  have hf : 0 < adaptiveFraction s := by unfold adaptiveFraction; positivity
  constructor <;> field_simp

/-- A permanently protected head follows the FP32 reference through each identical update. -/
theorem protected_slow_trajectory {X : Type*} (ref mix : ℕ → X) (step : ℕ → X → X)
    (store : ℕ → X → X) (init : mix 0 = ref 0) (same : ∀ t x, store t x = x)
    (hm : ∀ t, mix (t+1) = store t (step t (mix t))) (hr : ∀ t, ref (t+1) = step t (ref t))
    (t : ℕ) : mix t = ref t := by
  induction t with
  | zero => exact init
  | succ t ih => rw [hm, hr, same, ih]

/-- Among mixed-width policies protecting all slow heads, extra protection strictly costs bytes.
The reference mix occupies 19/27 of dense storage. -/
theorem adaptive_pareto_knee (s p : ℝ) (cover : s ≤ p) :
    adaptiveFraction s ≤ adaptiveFraction p ∧ (adaptiveFraction p = adaptiveFraction s ↔ p = s) ∧
    adaptiveFraction (704/1728) = 19/27 ∧ 1/adaptiveFraction (704/1728) = 27/19 := by
  unfold adaptiveFraction
  exact ⟨by linarith, by constructor <;> intro h <;> linarith, by norm_num, by norm_num⟩

/-- For affine baseline time and linear savings, the integer ceiling is the exact first batch
meeting a fixed saving plus a fraction of total step time, including conversion overhead. -/
theorem amdahl_batch_gate (B : ℕ) (base slope gain overhead fixed share : ℝ)
    (hm : 0 < gain-share*slope) :
    let old := base+B*slope
    let newTime := old-B*gain+overhead+fixed
    let first := ⌈(fixed + share*base + overhead)/(gain-share*slope)⌉₊
    (fixed + share*old ≤ B*gain-overhead ↔ first ≤ B) ∧
      (0 < newTime → share < 1 → (1/(1-share) ≤ old/newTime ↔ first ≤ B)) := by
  dsimp only
  have gate : fixed + share*(base+B*slope) ≤ B*gain-overhead ↔
      ⌈(fixed + share*base + overhead)/(gain-share*slope)⌉₊ ≤ B := by
    rw [Nat.ceil_le, div_le_iff₀ hm]
    constructor <;> intro h <;> linarith
  refine ⟨gate, fun ht hs => ?_⟩
  rw [← gate, div_le_div_iff₀ (sub_pos.mpr hs) ht]
  constructor <;> intro h <;> linarith

/-- A one-ms state-saving target at the measured FP16 B64 slope first clears at eight.
Single-request CUDA deltas and the audited TP4 whole-step ceiling are much smaller. -/
theorem qfn_batch_gate (B : ℕ) :
    ((1 : ℝ) ≤ B*((17.463-8.854)/64) ↔ 8 ≤ B) ∧
    (0.137 : ℝ)-0.071 = 0.066 ∧ (0.273 : ℝ)-0.140 = 0.133 ∧
    (0.120 : ℝ)/6.70 < 0.018 := by
  have h := amdahl_batch_gate B 0 0 ((17.463-8.854)/64) 0 1 0 (by norm_num)
  have hc : ⌈((1+0*0+0)/(((17.463-8.854)/64)-0*0) : ℝ)⌉₊ = 8 :=
    (Nat.ceil_eq_iff (by decide)).2 (by norm_num)
  dsimp only at h
  rw [hc] at h
  exact ⟨by simpa only [zero_mul, add_zero, sub_zero] using h.1, by norm_num, by norm_num,
    by norm_num⟩

/-- B64 state speedups, absolute savings and the relative discrepancy against ideal mixing. -/
theorem qfn_b64_savings :
    (17.463 : ℝ)-8.854 = 8.609 ∧ (17.463 : ℝ)-12.357 = 5.106 ∧
    (1.972 : ℝ) < 17.463/8.854 ∧ (1.413 : ℝ) < 17.463/12.357 ∧
    (0.0055 : ℝ) < 1-(17.463/12.357)/(27/19) ∧ 1-(17.463/12.357)/(27/19 : ℝ) < 0.0056 ∧
    (64*1728*128^2*(4-2) : ℕ) = 3623878656 := by norm_num

end Serving
end
end MLResearch.QFNBatchedFP16GDNStateDominance
