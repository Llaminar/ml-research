/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Data.ZMod.Basic

/-!
# Batch 30, Track 101. Placement forecasts across a routing change

Counts are per expert and window. All traces start before observation zero.
The exact reference starts at the same scaled state as the integer forecast.
The statistical model uses centered innovations orthogonal to the past.
-/

namespace MLResearch.RebalancerFixedPointEMAAndRegimeShift

open Filter Topology

variable {h c Q s n : ℕ}

section Nearest

/-- Half-up integer update in the placement candidate histogram. -/
def smoothCount (h c prev curr : ℕ) : ℕ :=
  (h * prev + c * curr + (h + c) / 2) / (h + c)

/-- Under silence a tie at half a count preserves the old value. -/
theorem smooth_ghost_iff (hc : 0 < c) :
    smoothCount h c s 0 = s ↔ c * s ≤ (h + c) / 2 := by
  rw [smoothCount, Nat.div_eq_iff (show 0 < h + c by omega), mul_zero, add_zero,
    mul_comm s, add_mul]
  omega

/-- From zero a tie rounds up, so the upper endpoint of this interval is open. -/
theorem smooth_dead_zone_iff (hc : 0 < c) :
    smoothCount h c 0 n = 0 ↔ c * n + (h + c) / 2 < h + c := by
  rw [smoothCount, mul_zero, zero_add, Nat.div_eq_zero_iff]
  omega

/-- The default weights retain two different idle states and discard a first hit. -/
theorem smooth_default_examples :
    smoothCount 3 1 2 0 = 2 ∧ smoothCount 3 1 1 0 = 1 ∧ smoothCount 3 1 0 1 = 0 := by
  decide

/-- Every default forecast at or above two stays at or above two indefinitely. -/
theorem smooth_ghost_floor (hs : 2 ≤ s) (k : ℕ) :
    2 ≤ (fun x => smoothCount 3 1 x 0)^[k] s := by
  induction k with
  | zero => exact hs
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    unfold smoothCount at *
    omega

/-- Even one activation in every window leaves a cold default counter at zero. -/
theorem smooth_blind_forever (k : ℕ) :
    (fun x => smoothCount 3 1 x 1)^[k] 0 = 0 :=
  Function.iterate_fixed (f := fun x => smoothCount 3 1 x 1) smooth_default_examples.2.2 k

/-- Both idle states outrank the continuously active expert at every horizon. -/
theorem smooth_rank_inversion (k : ℕ) :
    (fun x => smoothCount 3 1 x 0)^[k] 2 = 2 ∧
    (fun x => smoothCount 3 1 x 0)^[k] 1 = 1 ∧
    (fun x => smoothCount 3 1 x 1)^[k] 0 < (fun x => smoothCount 3 1 x 0)^[k] 1 ∧
    (fun x => smoothCount 3 1 x 1)^[k] 0 < (fun x => smoothCount 3 1 x 0)^[k] 2 := by
  rw [Function.iterate_fixed (f := fun x => smoothCount 3 1 x 0) smooth_default_examples.1,
    Function.iterate_fixed (f := fun x => smoothCount 3 1 x 0) smooth_default_examples.2.1,
    smooth_blind_forever]
  decide

end Nearest

/-- Floor the weighted sum once, retaining the result in units of 1/Q hits. -/
def qemaStep (h c Q s n : ℕ) : ℕ :=
  (h * s + c * Q * n) / (h + c)

/-- The scaled seed is followed by the first t unscaled observations. -/
def qema (h c Q s : ℕ) (x : ℕ → ℕ) : ℕ → ℕ
  | 0 => s
  | t + 1 => qemaStep h c Q (qema h c Q s x t) (x t)

section Integer

/-- Each idle step removes at least one unit from a positive scaled forecast. -/
theorem qema_strict_decay (hc : 0 < c) (hs : 0 < s) : qemaStep h c Q s 0 < s := by
  rw [qemaStep, Nat.div_lt_iff_lt_mul (show 0 < h + c by omega),
    mul_zero, add_zero, mul_comm s, add_mul]
  exact Nat.lt_add_of_pos_right (Nat.mul_pos hc hs)

/-- A coarse integer countdown guarantees extinction for every later idle horizon. -/
theorem qema_extinction (hc : 0 < c) {k : ℕ} (hk : s ≤ k) :
    qema h c Q s (fun _ => 0) k = 0 := by
  suffices qema h c Q s (fun _ => 0) k ≤ s - k by omega
  clear hk
  induction k with
  | zero => simp [qema]
  | succ k ih =>
    rw [qema]
    by_cases hx : qema h c Q s (fun _ => 0) k = 0
    · simp [hx, qemaStep]
    · have := qema_strict_decay (h := h) (Q := Q) hc (Nat.pos_of_ne_zero hx)
      omega

/-- The geometric envelope often gives a much earlier extinction certificate. -/
theorem qema_geometric (hc : 0 < c) (k : ℕ) :
    (qema h c Q s (fun _ => 0) k : ℝ) ≤ (h / ((h : ℝ) + c)) ^ k * s := by
  induction k with
  | zero => simp [qema]
  | succ k ih =>
    let v := qema h c Q s (fun _ => 0) k
    have hb : qemaStep h c Q v 0 * (h + c) ≤ h * v := by
      simpa [qemaStep] using Nat.div_mul_le_self (h * v) (h + c)
    rw [qema, pow_succ', mul_assoc]
    refine le_trans ?_ (mul_le_mul_of_nonneg_left ih (by positivity))
    rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
    exact_mod_cast hb

/-- A single hit is visible whenever the current weight times the scale covers the divisor. -/
theorem qema_first_hit (hc : 0 < c) (hq : h + c ≤ c * Q) (hn : 1 ≤ n) :
    1 ≤ qemaStep h c Q 0 n := by
  rw [qemaStep, Nat.le_div_iff_mul_le (by omega), one_mul, mul_zero, zero_add]
  exact hq.trans (Nat.le_mul_of_pos_right _ hn)

private theorem numerator_bound {b : ℕ} (hs : s ≤ b) (hn : Q * n ≤ b) :
    h * s + c * Q * n ≤ (h + c) * b := by
  rw [add_mul, mul_assoc c]
  exact Nat.add_le_add (Nat.mul_le_mul_left _ hs) (Nat.mul_le_mul_left _ hn)

/-- The same scaled capacity bounds the entire trace, including the seed. -/
theorem qema_capacity {N : ℕ} (hs : s ≤ Q * N) {x : ℕ → ℕ} (hx : ∀ t, x t ≤ N) (t : ℕ) :
    qema h c Q s x t ≤ Q * N := by
  induction t with
  | zero => exact hs
  | succ t ih =>
    exact Nat.div_le_of_le_mul (numerator_bound ih (Nat.mul_le_mul_left Q (hx t)))

/-- Explicit state and wide intermediate limits for the bounded Q16 policy. -/
theorem q16_word_bounds (hw : h + c ≤ 2 ^ 32) (hs : s ≤ 65536 * 2 ^ 32)
    (hn : n ≤ 2 ^ 32) :
    s < 2 ^ 64 ∧ h * s + c * 65536 * n ≤ 2 ^ 80 ∧
      h * s + c * 65536 * n < 2 ^ 128 ∧ qemaStep h c 65536 s n < 2 ^ 64 := by
  have hb := numerator_bound (h := h) (c := c) hs (Nat.mul_le_mul_left 65536 hn)
  have hu := hb.trans (Nat.mul_le_mul_right _ hw)
  have hv : qemaStep h c 65536 s n ≤ 65536 * 2 ^ 32 := Nat.div_le_of_le_mul hb
  omega

end Integer

section Constant

private theorem between_step {a b : ℕ} (hc : 0 < c)
    (ha : a ≤ s) (ha' : a ≤ Q * n) (hb : s ≤ b) (hb' : Q * n ≤ b) :
    a ≤ qemaStep h c Q s n ∧ qemaStep h c Q s n ≤ b := by
  refine ⟨?_, Nat.div_le_of_le_mul (numerator_bound hb hb')⟩
  rw [qemaStep, Nat.le_div_iff_mul_le (by omega), mul_comm a, add_mul, mul_assoc c]
  exact Nat.add_le_add (Nat.mul_le_mul_left _ ha) (Nat.mul_le_mul_left _ ha')

/-- A constant stream moves monotonically toward its scaled target from either side. -/
theorem qema_constant_monotone (hc : 0 < c) (m : ℕ) :
    let f := qema h c Q s (fun _ => m)
    (s ≤ Q * m → Monotone f ∧ ∀ t, f t ≤ Q * m) ∧
    (Q * m ≤ s → Antitone f ∧ ∀ t, Q * m ≤ f t) := by
  intro f
  constructor
  · intro hs
    have bound := qema_capacity (h := h) (c := c) hs (x := fun _ => m) (fun _ => le_rfl)
    exact ⟨monotone_nat_of_le_succ fun t =>
      (between_step hc le_rfl (bound t) (bound t) le_rfl).1, bound⟩
  · intro hs
    have bound (t : ℕ) : Q * m ≤ f t := by
      induction t with
      | zero => exact hs
      | succ t ih => exact (between_step hc ih le_rfl le_rfl ih).1
    exact ⟨antitone_nat_of_succ_le fun t =>
      (between_step hc (bound t) le_rfl le_rfl (bound t)).2, bound⟩

/-- The limit is attained in finite time. Its integer deficit is at most floor((h+c-1)/c). -/
theorem qema_constant_limit (hc : 0 < c) (m : ℕ) :
    ∃ v k : ℕ, v ≤ Q * m ∧ Q * m - v ≤ (h + c - 1) / c ∧
      ∀ t ≥ k, qema h c Q s (fun _ => m) t = v := by
  let f := qema h c Q s (fun _ => m)
  have order := qema_constant_monotone (s := s) (h := h) (Q := Q) hc m
  have stable : ∃ k, ∀ t ≥ k, f t = f k := by
    rcases le_total s (Q * m) with hs | hs
    · obtain ⟨mono, bound⟩ := order.1 hs
      have ub : BddAbove (Set.range f) := ⟨Q * m, Set.forall_mem_range.mpr bound⟩
      obtain ⟨k, hk⟩ := Nat.sSup_mem (Set.range_nonempty f) ub
      refine ⟨k, fun t ht => le_antisymm ?_ (mono ht)⟩
      rw [hk]
      exact le_csSup ub (Set.mem_range_self t)
    · obtain ⟨k, hk⟩ := Nat.sInf_mem (Set.range_nonempty f)
      refine ⟨k, fun t ht => le_antisymm ((order.2 hs).1 ht) ?_⟩
      rw [hk]
      exact Nat.sInf_le (Set.mem_range_self t)
  obtain ⟨k, hk⟩ := stable
  have fix : qemaStep h c Q (f k) m = f k := hk (k + 1) (by omega)
  rw [qemaStep, Nat.div_eq_iff (by omega), mul_comm (f k), add_mul, mul_assoc c] at fix
  refine ⟨f k, k, Nat.le_of_mul_le_mul_left (by omega) hc, ?_, hk⟩
  rw [Nat.le_div_iff_mul_le hc, mul_comm, Nat.mul_sub]
  omega

end Constant

noncomputable section

/-- Exact count in hits after t samples, initialized from the same Q-scaled seed. -/
def exactEMA (h c Q s : ℕ) (x : ℕ → ℕ) : ℕ → ℝ
  | 0 => (s : ℝ) / Q
  | t + 1 => (h * exactEMA h c Q s x t + c * (x t : ℝ)) / (h + (c : ℝ))

/-- Signed error measured in hits. Positive means the floor lost mass. -/
def truncation (h c Q s : ℕ) (x : ℕ → ℕ) (t : ℕ) : ℝ :=
  exactEMA h c Q s x t - (qema h c Q s x t : ℝ) / Q

/-- Remainder discarded by one floor division. -/
def residue (h c Q s n : ℕ) : ℕ := (h * s + c * Q * n) % (h + c)

private theorem residue_le (hc : 0 < c) :
    residue h c Q s n ≤ h + c - h.gcd c := by
  have hd : h.gcd c ∣ h + c := dvd_add (Nat.gcd_dvd_left ..) (Nat.gcd_dvd_right ..)
  have hr : h.gcd c ∣ residue h c Q s n :=
    (Nat.dvd_mod_iff hd).mpr (dvd_add (dvd_mul_of_dvd_left (Nat.gcd_dvd_left ..) _)
      (dvd_mul_of_dvd_left (dvd_mul_of_dvd_left (Nat.gcd_dvd_right ..) _) _))
  have ht : residue h c Q s n < h + c := Nat.mod_lt _ (by omega)
  have := Nat.le_of_dvd (Nat.sub_pos_of_lt ht) (Nat.dvd_sub hd hr)
  omega

private theorem error_step (hc : 0 < c) (hq : 0 < Q) (x : ℕ → ℕ) (t : ℕ) :
    truncation h c Q s x (t + 1) =
      (h / ((h : ℝ) + c)) * truncation h c Q s x t +
      residue h c Q (qema h c Q s x t) (x t) / (((h : ℝ) + c) * Q) := by
  let v := qema h c Q s x t
  have hd : ((h : ℝ) + c) * qemaStep h c Q v (x t) + residue h c Q v (x t) =
      (h : ℝ) * v + c * (Q : ℝ) * x t := by
    exact_mod_cast Nat.div_add_mod (h * v + c * Q * x t) (h + c)
  unfold truncation
  rw [exactEMA, qema]
  field_simp
  dsimp [v] at hd
  linarith

/-- Finite geometric sum of the largest possible per-step remainder, in hits. -/
def errorEnvelope (h c Q t : ℕ) : ℝ :=
  (1 - (h / ((h : ℝ) + c)) ^ t) * ((h + c - h.gcd c : ℕ) / ((c : ℝ) * Q))

private theorem envelope_succ (hc : 0 < c) (hq : 0 < Q) (t : ℕ) :
    errorEnvelope h c Q (t + 1) =
      (h / ((h : ℝ) + c)) * errorEnvelope h c Q t +
      (h + c - h.gcd c : ℕ) / (((h : ℝ) + c) * Q) := by
  unfold errorEnvelope
  rw [pow_succ]
  field_simp
  ring

/-- Any observation sequence has one-sided error below the finite geometric sum. -/
theorem qema_error_envelope (hc : 0 < c) (hq : 0 < Q) (x : ℕ → ℕ) (t : ℕ) :
    0 ≤ truncation h c Q s x t ∧ truncation h c Q s x t ≤ errorEnvelope h c Q t := by
  induction t with
  | zero => simp [truncation, exactEMA, qema, errorEnvelope]
  | succ t ih =>
    rw [error_step hc hq, envelope_succ hc hq]
    exact ⟨add_nonneg (mul_nonneg (by positivity) ih.1) (by positivity),
      add_le_add (mul_le_mul_of_nonneg_left ih.2 (by positivity))
        (div_le_div_of_nonneg_right (Nat.cast_le.mpr (residue_le hc)) (by positivity))⟩

/-- Uniform bound in real hits, with no restriction on the size or law of observations. -/
theorem qema_uniform_error (hc : 0 < c) (hq : 0 < Q) (x : ℕ → ℕ) (t : ℕ) :
    0 ≤ truncation h c Q s x t ∧
    truncation h c Q s x t ≤ ((h : ℝ) + c - 1) / (c * (Q : ℝ)) := by
  obtain ⟨lo, hi⟩ := qema_error_envelope (h := h) (s := s) hc hq x t
  refine ⟨lo, hi.trans ?_⟩
  unfold errorEnvelope
  refine le_trans (mul_le_of_le_one_left (by positivity) (sub_le_self _ (by positivity))) ?_
  apply div_le_div_of_nonneg_right _ (by positivity)
  rw [Nat.cast_sub (by have := Nat.gcd_le_right h hc; omega), Nat.cast_add]
  exact sub_le_sub_left (by exact_mod_cast Nat.gcd_pos_of_pos_right h hc) _

/-- Summing forecasts loses at most one uniform error budget per expert. -/
theorem qema_mass_bound {E : ℕ} (hc : 0 < c) (hq : 0 < Q)
    (seed : Fin E → ℕ) (x : Fin E → ℕ → ℕ) (t : ℕ) :
    let loss := (∑ i, exactEMA h c Q (seed i) (x i) t) -
      ∑ i, (qema h c Q (seed i) (x i) t : ℝ) / Q
    0 ≤ loss ∧ loss ≤ E * (((h : ℝ) + c - 1) / (c * (Q : ℝ))) := by
  dsimp only
  rw [← Finset.sum_sub_distrib]
  have e (i : Fin E) := qema_uniform_error (h := h) (s := seed i) hc hq (x i) t
  refine ⟨Finset.sum_nonneg fun i _ => (e i).1, ?_⟩
  simpa [truncation] using Finset.sum_le_sum (s := Finset.univ) (fun i _ => (e i).2)

section Sharpness

-- With reduced weights, divisibility by D^k forces k successive maximal remainders.
private theorem max_path {t : ℕ} (hc : 0 < c) (hd : (h + c) ^ t ∣ c * s + (h + c - 1)) :
    ∀ i < t, residue h c Q (qema h c Q s (fun _ => 0) i) 0 = h + c - 1 := by
  induction t generalizing s with
  | zero => simp
  | succ k ih =>
    have hp : 0 < h + c := by omega
    obtain ⟨j, hj⟩ := hd
    rw [pow_succ', mul_assoc] at hj
    have hm : c * s + h * s ≡ c * s + (h + c - 1) [MOD h + c] := by
      rw [hj, add_comm (c * s) (h * s), ← add_mul]
      exact (Nat.modEq_zero_iff_dvd.mpr (dvd_mul_right _ _)).trans
        (Nat.modEq_zero_iff_dvd.mpr (dvd_mul_right _ _)).symm
    have hr : h * s % (h + c) = h + c - 1 :=
      Eq.trans (Nat.ModEq.add_left_cancel (Nat.ModEq.refl _) hm)
        (Nat.mod_eq_of_lt (show h + c - 1 < h + c by omega))
    let v := qemaStep h c Q s 0
    have hv : (h + c) * v + (h + c - 1) = h * s := by
      simpa [v, qemaStep, hr] using Nat.div_add_mod (h * s) (h + c)
    have hd' : (h + c) ^ k ∣ c * v + (h + c - 1) := by
      refine ⟨h * j, Nat.eq_of_mul_eq_mul_left hp ?_⟩
      nlinarith only [congrArg (c * ·) hv, congrArg (h * ·) hj]
    rintro (_ | i) hi
    · simpa [qema, residue] using hr
    · have shift (l : ℕ) : qema h c Q s (fun _ => 0) (l + 1) =
          qema h c Q v (fun _ => 0) l := by
        induction l with
        | zero => rfl
        | succ l hl => rw [qema, hl, qema]
      rw [shift]
      exact ih hd' i (by omega)

private theorem max_seed (hc : 0 < c) (t : ℕ) :
    ∃ z, ∀ i < t, residue h c Q (qema h c Q z (fun _ => 0) i) 0 = h + c - h.gcd c := by
  obtain ⟨a, b, cop, ha, hb⟩ := Nat.exists_coprime h c
  let g := h.gcd c
  have hg : 0 < g := Nat.gcd_pos_of_pos_right h hc
  have hpos : 0 < b := Nat.pos_of_ne_zero (fun e => by simp [e] at hb; omega)
  let D := a + b
  have hp : 0 < D := by unfold D; omega
  have : NeZero (D ^ t) := ⟨(pow_pos hp t).ne'⟩
  have inv := ZMod.coe_mul_inv_eq_one b ((Nat.coprime_add_self_right.mpr cop.symm).pow_right t)
  let z := ((b : ZMod (D ^ t))⁻¹ * (-(↑(D - 1) : ZMod (D ^ t)))).val
  have hd : D ^ t ∣ b * z + (D - 1) := by
    rw [← ZMod.natCast_eq_zero_iff, Nat.cast_add, Nat.cast_mul]
    unfold z
    rw [ZMod.natCast_zmod_val, ← mul_assoc, inv, one_mul, neg_add_cancel]
  have ha' : h = g * a := by rw [mul_comm]; exact ha
  have hb' : c = g * b := by rw [mul_comm]; exact hb
  have scale (i : ℕ) : qema h c Q z (fun _ => 0) i = qema a b Q z (fun _ => 0) i := by
    induction i with
    | zero => rfl
    | succ i ih =>
      rw [qema, ih, qema, qemaStep, qemaStep, ha', hb']
      simp only [mul_zero, add_zero, ← mul_add, mul_assoc, Nat.mul_div_mul_left _ _ hg]
  refine ⟨z, fun i hi => ?_⟩
  have hr := max_path (Q := Q) (h := a) hpos hd i hi
  simp only [residue, mul_zero, add_zero] at hr
  change _ = h + c - g
  rw [scale, residue, mul_zero, add_zero, ha', hb', ← mul_add, mul_assoc,
    Nat.mul_mod_mul_left, hr, Nat.mul_sub, mul_one]

/-- The geometric envelope is the attained maximum for each horizon over all scaled
seeds and streams. Even the all-zero stream suffices if its seed can vary with t. -/
theorem qema_error_sharp (hc : 0 < c) (hq : 0 < Q) (t : ℕ) :
    ∃ z, truncation h c Q z (fun _ => 0) t = errorEnvelope h c Q t := by
  obtain ⟨z, hz⟩ := max_seed (h := h) (Q := Q) hc t
  refine ⟨z, ?_⟩
  induction t with
  | zero => simp [truncation, exactEMA, qema, errorEnvelope]
  | succ t ih =>
    rw [error_step hc hq, envelope_succ hc hq, hz t (by omega), ih (fun i hi => hz i (by omega))]

end Sharpness

/-- Least uniform bound over arbitrary scaled seeds, times and input streams. -/
theorem qema_best_bound (hc : 0 < c) (hq : 0 < Q) (B : ℝ) :
    (∀ z x t, truncation h c Q z x t ≤ B) ↔
      (h + c - h.gcd c : ℕ) / ((c : ℝ) * Q) ≤ B := by
  constructor
  · intro bound
    have hr : h / ((h : ℝ) + c) < 1 := by
      rw [div_lt_one (by positivity)]
      exact lt_add_of_pos_right _ (by positivity)
    have lim := tendsto_pow_atTop_nhds_zero_of_lt_one (by positivity) hr
    have he : Tendsto (errorEnvelope h c Q) atTop
        (𝓝 ((h + c - h.gcd c : ℕ) / ((c : ℝ) * Q))) := by
      unfold errorEnvelope
      simpa using (lim.const_sub 1).mul_const
        ((h + c - h.gcd c : ℕ) / ((c : ℝ) * Q))
    apply le_of_tendsto he
    apply Eventually.of_forall
    intro t
    obtain ⟨z, hz⟩ := qema_error_sharp (h := h) hc hq t
    rw [← hz]
    exact bound z _ t
  · intro hb z x t
    refine (qema_error_envelope hc hq x t).2.trans (le_trans ?_ hb)
    exact mul_le_of_le_one_left (by positivity) (sub_le_self _ (by positivity))

section Moments

variable {α β : ℝ} {Ω : Type*} [Fintype Ω]

/-- Weighted second moment of a centered variable on a finite ensemble. -/
def second (w x : Ω → ℝ) : ℝ := ∑ i, w i * x i ^ 2

/-- Orthogonality of the new centered sample to the old centered estimate suffices
for the variance recurrence. Independence with zero mean is a special case. -/
theorem variance_step (α : ℝ) (w x y : Ω → ℝ) (orth : ∑ i, w i * x i * y i = 0) :
    second w (fun i => (1 - α) * x i + α * y i) =
      (1 - α) ^ 2 * second w x + α ^ 2 * second w y := by
  calc
    _ = (1 - α) ^ 2 * second w x + α ^ 2 * second w y +
        2 * (1 - α) * α * ∑ i, w i * x i * y i := by
      simp only [second, Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl (fun i _ => by ring)
    _ = _ := by rw [orth, mul_zero, add_zero]

/-- Variance recursion for samples of common variance v and initial variance u. -/
def emaVariance (α v u : ℝ) : ℕ → ℝ
  | 0 => u
  | t + 1 => (1 - α) ^ 2 * emaVariance α v u t + α ^ 2 * v

/-- Fraction of the innovation variance carried in equilibrium. -/
def varianceFactor (α : ℝ) : ℝ := α / (2 - α)

/-- Exact transient from arbitrary initial variance, including a first-window seed. -/
theorem ema_variance_closed (ha : α ≤ 1) (v u : ℝ) (k : ℕ) :
    emaVariance α v u k = varianceFactor α * v +
      ((1 - α) ^ 2) ^ k * (u - varianceFactor α * v) := by
  have hd : 0 < 2 - α := by linarith
  induction k with
  | zero => simp [emaVariance]
  | succ k ih =>
    rw [emaVariance, ih, pow_succ]
    unfold varianceFactor
    field_simp
    ring

/-- A positive gain through one has the stated asymptotic variance. -/
theorem ema_variance_limit (ha : 0 < α) (hb : α ≤ 1) (v u : ℝ) :
    Tendsto (emaVariance α v u) atTop (𝓝 (varianceFactor α * v)) := by
  have hr : (1 - α) ^ 2 < 1 := by nlinarith
  have lim := tendsto_pow_atTop_nhds_zero_of_lt_one (sq_nonneg _) hr
  have eq := funext (ema_variance_closed hb v u)
  rw [eq]
  simpa using (lim.mul_const (u - varianceFactor α * v)).const_add (varianceFactor α * v)

/-- Every interior gain gives strict stationary variance reduction. -/
theorem variance_reduction (ha : 0 < α) (hb : α < 1) :
    0 < varianceFactor α ∧ varianceFactor α < 1 := by
  have hd : 0 < 2 - α := by linarith
  exact ⟨div_pos ha hd, (div_lt_one hd).mpr (by linarith)⟩

/-- Default first hit and variance factors. The remaining bias first passes below
one tenth on update nine, just missing the cutoff on update eight. -/
theorem default_rates :
    qemaStep 3 1 65536 0 1 = 16384 ∧ varianceFactor (1 / 4) = 1 / 7 ∧
    varianceFactor 1 = 1 ∧ (1 - 1 / 4 : ℝ) ^ 8 > 1 / 10 ∧
    (1 - 1 / 4 : ℝ) ^ 9 < 1 / 10 := by
  norm_num [qemaStep, varianceFactor]

/-- Increasing a fixed gain strictly increases the variance factor and strictly
decreases the remaining bias fraction at every positive horizon. -/
theorem gain_tradeoff (ha : 0 < α) (hab : α < β) (hb : β ≤ 1) {k : ℕ} (hk : 0 < k) :
    varianceFactor α < varianceFactor β ∧ (1 - β) ^ k < (1 - α) ^ k := by
  constructor
  · unfold varianceFactor
    rw [div_lt_div_iff₀ (by linarith) (by linarith)]
    nlinarith
  · exact pow_lt_pow_left₀ (by linarith) (by linarith) hk.ne'

/-- Mean trajectory after shifting the target from zero to Δ. -/
def shiftMean (α Δ : ℝ) : ℕ → ℝ
  | 0 => 0
  | k + 1 => (1 - α) * shiftMean α Δ k + α * Δ

/-- Signed lag relative to the new target after k updates. -/
theorem shift_bias (α Δ : ℝ) (k : ℕ) : Δ - shiftMean α Δ k = (1 - α) ^ k * Δ := by
  induction k with
  | zero => simp [shiftMean]
  | succ k ih => rw [shiftMean, pow_succ', mul_assoc, ← ih]; ring

/-- Mean squared error after a mean shift with unchanged stationary noise variance. -/
def shiftMSE (α Δ v : ℝ) (k : ℕ) : ℝ :=
  (Δ - shiftMean α Δ k) ^ 2 + emaVariance α v (varianceFactor α * v) k

private theorem shift_mse_formula (ha : α ≤ 1) (Δ v : ℝ) (k : ℕ) :
    shiftMSE α Δ v k = (1 - α) ^ (2 * k) * Δ ^ 2 + varianceFactor α * v := by
  rw [shiftMSE, shift_bias, mul_pow, ← pow_mul, mul_comm k 2, ema_variance_closed ha]
  ring

/-- Expanding the actual weighted loss against the shifted target gives bias squared
plus stationary variance for any ensemble with the specified first two moments. -/
theorem shift_mse (ha : α ≤ 1) (Δ v : ℝ) (k : ℕ) (w y : Ω → ℝ)
    (mass : ∑ i, w i = 1) (center : ∑ i, w i * y i = 0)
    (var : second w y = emaVariance α v (varianceFactor α * v) k) :
    second w (fun i => shiftMean α Δ k + y i - Δ) =
      (1 - α) ^ (2 * k) * Δ ^ 2 + varianceFactor α * v := by
  rw [← shift_mse_formula ha, shiftMSE, ← var]
  calc
    _ = (Δ - shiftMean α Δ k) ^ 2 * (∑ i, w i) + second w y -
        2 * (Δ - shiftMean α Δ k) * ∑ i, w i * y i := by
      simp only [second, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl (fun i _ => by ring)
    _ = _ := by rw [mass, center, mul_one, mul_zero, sub_zero]

/-- Scaling a centered estimate to H tokens multiplies variance by the squared ratio. -/
theorem horizon_variance (w x : Ω → ℝ) (H W : ℝ) :
    second w (fun i => H / W * x i) = (H / W) ^ 2 * second w x ∧
    second w (fun i => 256 / 16 * x i) = 256 * second w x := by
  have scale (r : ℝ) : second w (fun i => r * x i) = r ^ 2 * second w x := by
    unfold second
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun i _ => by ring)
  exact ⟨scale _, by rw [scale]; norm_num⟩

end Moments

section Detection

/-- One-sided reflected cumulative excess, before testing the alarm threshold. -/
def cusumStep (δ C d : ℝ) : ℝ := max 0 (C + d - δ)

/-- Uninterrupted statistic from zero. Each restart begins a new trace. -/
def cusumTrace (δ : ℝ) (d : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => cusumStep δ (cusumTrace δ d t) (d t)

variable {δ γ ε : ℝ} {d : ℕ → ℝ}

/-- Pointwise bounded stationary divergence leaves the detector at zero forever. -/
theorem cusum_no_false_alarm (quiet : ∀ t, d t ≤ δ) (k : ℕ) : cusumTrace δ d k = 0 := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [cusumTrace, ih, cusumStep, zero_add, max_eq_left (sub_nonpos.mpr (quiet k))]

/-- An arbitrary prehistory cannot delay growth during k consecutive excesses. -/
theorem cusum_growth (start k : ℕ) (shift : ∀ i < k, δ + ε ≤ d (start + i)) :
    k * ε ≤ cusumTrace δ d (start + k) := by
  induction k with
  | zero =>
    simp only [Nat.cast_zero, zero_mul, add_zero]
    cases start with
    | zero => exact le_rfl
    | succ t => exact le_max_left _ _
  | succ k ih =>
    rw [← Nat.add_assoc, cusumTrace, cusumStep, Nat.cast_succ]
    refine le_trans ?_ (le_max_right _ _)
    linarith [ih (fun i hi => shift i (by omega)), shift k (by omega)]

/-- The ceiling is the least guaranteed delay for an inclusive alarm, even allowing
an arbitrary change time. Constant excess from a quiet history attains it. -/
theorem cusum_delay_iff (he : 0 < ε) (start k : ℕ) :
    (∀ y : ℕ → ℝ, (∀ i < k, δ + ε ≤ y (start + i)) → γ ≤ cusumTrace δ y (start + k)) ↔
    ⌈γ / ε⌉₊ ≤ k := by
  rw [Nat.ceil_le, div_le_iff₀ he]
  constructor
  · intro bound
    let y := fun i : ℕ => if i < start then δ else δ + ε
    have quiet (t : ℕ) (ht : t ≤ start) : cusumTrace δ y t = 0 := by
      induction t with
      | zero => rfl
      | succ t ih =>
        rw [cusumTrace, ih (by omega)]
        simp [cusumStep, y, show t < start by omega]
    have path (j : ℕ) : cusumTrace δ y (start + j) = j * ε := by
      induction j with
      | zero => simp [quiet start le_rfl]
      | succ j ih =>
        rw [← Nat.add_assoc, cusumTrace, ih, cusumStep, Nat.cast_succ]
        have hy : y (start + j) = δ + ε := by simp [y]
        rw [hy, show (j : ℝ) * ε + (δ + ε) - δ = (j + 1 : ℝ) * ε by ring,
          max_eq_right (by positivity)]
    rw [← path]
    exact bound y (fun i _ => by simp [y])
  · exact fun hk y shift => hk.trans (cusum_growth start k shift)

/-- At a fixed post-shift horizon, a fresh unbiased sample of variance v wins
exactly when the slow forecast's squared lag exceeds the added variance. -/
theorem reset_dominance_iff {α : ℝ} (ha : α ≤ 1) (Δ v : ℝ) (k : ℕ) :
    v < shiftMSE α Δ v k ↔
      (1 - varianceFactor α) * v < (1 - α) ^ (2 * k) * Δ ^ 2 := by
  rw [shift_mse_formula ha]
  constructor <;> intro hlt <;> linarith

end Detection

end

end MLResearch.RebalancerFixedPointEMAAndRegimeShift
