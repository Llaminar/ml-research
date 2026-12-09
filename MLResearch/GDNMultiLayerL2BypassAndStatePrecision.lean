/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GDNContractiveQuantAndDecay
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Track 61 · Shared-cache scans and decay-conditioned GDN storage

Cache capacities and footprints are in equal-sized lines. Streams use fresh, disjoint
addresses. A forward scan starts with reusable lines in consecutive recency (LRU)
or insertion (FIFO) order, oldest first. Bypass sends each stream read to memory.
The state model uses exact compute, with an additive error at each storage boundary.
-/

namespace MLResearch.GDNMultiLayerL2BypassAndStatePrecision

open Finset GDNContractiveQuantAndDecay

/-- Replacement order for a fully associative cache. -/
inductive Policy where
  /-- Evict the least recently accessed line. -/
  | lru
  /-- Evict the least recently inserted line. -/
  | fifo
deriving DecidableEq

/-- Misses through the first n lines of an ordered rescan of u lines after s admissions.
For line i, u-1-i younger lines precede the stream. Under LRU each of the i
earlier revisits is a distinct access. Under FIFO only the misses are admissions. -/
def scanMisses (p : Policy) (c u s : ℕ) : ℕ → ℕ
  | 0 => 0
  | i + 1 =>
    let misses := scanMisses p c u s i
    let age := u - 1 - i + s + (if p = .lru then i else misses)
    misses + (if c ≤ age then 1 else 0)

/-- On a forward overflowing rescan every revisit misses, even for a one-line overflow. -/
theorem forward_scan_full (p : Policy) {c u s n : ℕ} (exceeds : c < u + s) (hn : n ≤ u) :
    scanMisses p c u s n = n := by
  induction n with
  | zero => rfl
  | succ i ih =>
    rw [scanMisses, ih (by omega), ite_self, ite_eq_left (by omega)]

/-- An initially ordered cohort and a fresh stream that fit have zero rescan misses. -/
theorem forward_scan_fit (p : Policy) {c u s n : ℕ} (fit : u + s ≤ c) (hn : n ≤ u) :
    scanMisses p c u s n = 0 := by
  induction n with
  | zero => rfl
  | succ i ih =>
    rw [scanMisses, ih (by omega)]
    cases p <;> simp [show ¬ c ≤ u - 1 - i + s + i by omega,
      show ¬ c ≤ u - 1 - i + s by omega]

/-- Direct line-by-line load-miss count, with newest line first and hits promoted only by LRU. -/
def traceMisses (p : Policy) (c : ℕ) (lines : List ℕ) : List ℕ → ℕ
  | [] => 0
  | x :: xs =>
    if x ∈ lines then
      traceMisses p c (if p = .lru then x :: lines.erase x else lines) xs
    else 1 + traceMisses p c ((x :: lines).take c) xs

/-- C=3, u=3, s=1. Reversing the revisit order costs only one reusable-line refill. -/
theorem footprint_only_counterexample (p : Policy) :
    traceMisses p 3 [2, 1, 0] [3, 2, 1, 0] = 2 ∧
    traceMisses p 3 [2, 1, 0] [3, 0, 1, 2] = 4 := by
  cases p <;> decide

/-- Refill lines across L warm-entry layers. After the first rescan, each of the m
additional immediate scans sees the whole reusable cohort resident. -/
def reuseRefills (p : Policy) (L m c u s : ℕ) : ℕ :=
  L * (scanMisses p c u s u + m * scanMisses p c u 0 u)

/-- One stream pass saves exactly L times the reusable bytes, strictly for positive sizes. -/
theorem single_pass_pollution (p : Policy) {L m c u s b : ℕ}
    (fit : u ≤ c) (exceeds : c < u + s) (hL : 0 < L) (hu : 0 < u) (hb : 0 < b) :
    b * reuseRefills p L m c u s = b * reuseRefills p L m c u 0 + L * (u * b) ∧
      0 < L * (u * b) := by
  simp [reuseRefills, forward_scan_full p exceeds le_rfl,
    forward_scan_fit p (s := 0) (by omega : u + 0 ≤ c) le_rfl, hL, hu, hb, mul_comm,
    mul_left_comm]

/-- Ordinary loads fetch s fresh lines once, followed by k consecutive weight rescans. -/
def weightLoads (p : Policy) (c s k : ℕ) : ℕ := s + k * scanMisses p c s 0 s

/-- r=1+k passes on a fitting fresh weight matrix incur exactly k*s extra bypass loads. -/
theorem repeated_weight_reloads (p : Policy) {c s : ℕ} (k : ℕ) (fit : s ≤ c) :
    (1 + k) * s = weightLoads p c s k + k * s := by
  simp [weightLoads, forward_scan_fit p (s := 0) (by omega : s + 0 ≤ c) le_rfl, add_mul]

/-- If both cohorts fit separately and their union overflows, bypass wins iff u > k*s. -/
theorem batch_crossover (p : Policy) {c u s : ℕ} (k : ℕ) (hu : u ≤ c)
    (hs : s ≤ c) (exceeds : c < u + s) :
    ((1 + k) * s + scanMisses p c u 0 u < weightLoads p c s k + scanMisses p c u s u)
      ↔ k * s < u := by
  rw [repeated_weight_reloads p k hs, forward_scan_full p exceeds le_rfl,
    forward_scan_fit p (s := 0) (by omega : u + 0 ≤ c) le_rfl]
  omega

/-- At a live boundary protecting v lines, the excess weight reloads give strict loss or a tie. -/
theorem bypass_loss_or_tie (p : Policy) {c s : ℕ} (k v : ℕ) (hs : s ≤ c) :
    (weightLoads p c s k + v < (1 + k) * s ↔ v < k * s) ∧
    (weightLoads p c s k + v = (1 + k) * s ↔ v = k * s) := by
  rw [repeated_weight_reloads p k hs]
  omega

/-- With L=n+1 cold-entry layers, isolated flushes charge both paths every time.
Live baseline pays every time and live bypass pays just the first common fill. -/
theorem cold_flush_hidden_gain (n u delta : ℕ) :
    (delta + (n + 1) * u) - (n + 1) * u = delta ∧
    (delta + (n + 1) * u) - u = delta + n * u := by
  rw [Nat.add_mul, Nat.one_mul]
  omega

/-- Live-to-local amplification for n=L-1 surviving boundaries, unbounded as n grows. -/
theorem amplification_ratio (n : ℕ) {u delta : ℝ} (hu : 0 < u) (hd : 0 < delta) :
    (delta + n * u) / delta = 1 + n * u / delta ∧
    ∀ K : ℝ, ∃ boundaries : ℕ, K < (delta + boundaries * u) / delta := by
  refine ⟨by rw [add_div, div_self hd.ne'], ?_⟩
  intro K
  obtain ⟨j, hj⟩ := exists_nat_gt (K * delta / u)
  exact ⟨j, (lt_div_iff₀ hd).2 (by linarith [(div_lt_iff₀ hu).1 hj])⟩

/-- A polluted probe can save u lines while a common eviction or a fitting warm phase
saves zero. This compares one weight pass and includes precisely the common compulsory fills. -/
theorem phantom_single_pass (p : Policy) {probe live u s : ℕ} (hu : 0 < u)
    (hp : u ≤ probe) (exceeds : probe < u + s) (fit : u + s ≤ live) :
    scanMisses p probe u 0 u < scanMisses p probe u s u ∧
    scanMisses p probe u (s + probe) u = scanMisses p probe u probe u ∧
    scanMisses p live u s u = scanMisses p live u 0 u := by
  rw [forward_scan_full p exceeds le_rfl, forward_scan_fit p (s := 0) (by omega : u + 0 ≤ probe) le_rfl,
    forward_scan_full p (by omega : probe < u + (s + probe)) le_rfl,
    forward_scan_full p (by omega : probe < u + probe) le_rfl, forward_scan_fit p fit le_rfl,
    forward_scan_fit p (s := 0) (by omega : u + 0 ≤ live) le_rfl]
  omega

noncomputable section

variable {d v : ℕ}

/-- Frobenius norm of a key-by-value state matrix. -/
def stateNorm (S : Fin d → Fin v → ℝ) : ℝ := √(frobSq S)

private lemma state_triangle (S E : Fin d → Fin v → ℝ) :
    stateNorm (S + E) ≤ stateNorm S + stateNorm E := by
  let flat (A : Fin d → Fin v → ℝ) : EuclideanSpace ℝ (Fin v × Fin d) :=
    WithLp.toLp 2 fun ij => A ij.2 ij.1
  have hn (A : Fin d → Fin v → ℝ) : ‖flat A‖ = stateNorm A := by
    simp [flat, EuclideanSpace.norm_eq, stateNorm, frobSq, normSq, Fintype.sum_prod_type]
  rw [← hn, ← hn, ← hn]
  exact norm_add_le (flat S) (flat E)

/-- For a shared affine GDN write, a post-step perturbation of norm at most eps adds
at most eps to the contracted state difference, including the zero-key case. -/
theorem noisy_gdn_step (lam beta eps : ℝ) (k : Fin d → ℝ) (D E : Fin d → Fin v → ℝ)
    (hl : 0 ≤ lam) (h0 : 0 ≤ beta * normSq k) (h2 : beta * normSq k ≤ 2)
    (he : stateNorm E ≤ eps) :
    stateNorm (deltaMat lam beta k D + E) ≤ lam * stateNorm D + eps := by
  have hc := halo_decoupling_frob_le (fun _ => lam) (fun _ => beta) (fun _ => k)
    (fun _ _ => (0 : ℝ)) D (fun _ => hl) (fun _ => h0) (fun _ => h2) 1
  have contract : stateNorm (deltaMat lam beta k D) ≤ lam * stateNorm D := by
    rw [rollout_difference_step] at hc
    simpa [gdnRollout, stateNorm] using hc
  exact (state_triangle _ _).trans (add_le_add contract he)

/-- Finite exact-real error envelope from equal initial states and bounded storage noise. -/
theorem finite_noise_envelope {lam eps : ℝ} (hl : 0 ≤ lam) (h1 : lam < 1)
    (beta : ℕ → ℝ) (key : ℕ → Fin d → ℝ) (D E : ℕ → Fin d → Fin v → ℝ)
    (init : D 0 = 0) (h0 : ∀ t, 0 ≤ beta t * normSq (key t))
    (h2 : ∀ t, beta t * normSq (key t) ≤ 2) (he : ∀ t, stateNorm (E t) ≤ eps)
    (step : ∀ t, D (t+1) = deltaMat lam (beta t) (key t) (D t) + E t) (T : ℕ) :
    stateNorm (D T) ≤ eps * (1 - lam ^ T) / (1 - lam) := by
  induction T with
  | zero => simp [init, stateNorm, frobSq, normSq]
  | succ T ih =>
    rw [step]
    refine (noisy_gdn_step _ _ _ _ _ _ hl (h0 T) (h2 T) (he T)).trans
      ((add_le_add_left (mul_le_mul_of_nonneg_left ih hl) eps).trans_eq ?_)
    rw [pow_succ]
    field_simp [(sub_pos.mpr h1).ne']
    ring

/-- Exact scalar recurrence in a common direction with an aligned additive injection. -/
def aligned (lam eps : ℝ) : ℕ → ℝ
  | 0 => 0
  | n+1 => lam * aligned lam eps n + eps

/-- At beta=0 even a one-coordinate GDN attains the finite envelope for aligned noise. -/
theorem aligned_sharp {lam : ℝ} (eps : ℝ) (h1 : lam < 1) (T : ℕ) :
    deltaMat lam 0 (fun _ : Fin 1 => 1) (fun _ _ : Fin 1 => aligned lam eps T) 0 0 + eps =
      aligned lam eps (T+1) ∧ aligned lam eps T = eps * (1 - lam ^ T) / (1 - lam) := by
  constructor
  · simp [deltaMat, deltaOp, aligned]
  · induction T with
    | zero => simp [aligned]
    | succ T ih =>
      rw [aligned, ih, pow_succ]
      field_simp [(sub_pos.mpr h1).ne']
      ring

/-- The sharp finite envelope tends to the equilibrium. Strictness requires eps*lam^T > 0. -/
theorem equilibrium_and_strictness {lam eps : ℝ} (hl : 0 ≤ lam) (h1 : lam < 1) (T : ℕ) :
    Filter.Tendsto (aligned lam eps) Filter.atTop (nhds (eps / (1 - lam))) ∧
    (aligned lam eps T < eps / (1 - lam) ↔ 0 < eps * lam ^ T) := by
  have h := tendsto_pow_atTop_nhds_zero_of_lt_one hl h1
  constructor
  · have eqn := funext fun t => (aligned_sharp eps h1 t).2
    rw [eqn]
    simpa using ((tendsto_const_nhds (x := eps)).mul
      ((tendsto_const_nhds (x := (1 : ℝ))).sub h)).div_const (1 - lam)
  · rw [(aligned_sharp eps h1 T).2, div_lt_div_iff_of_pos_right (sub_pos.mpr h1)]
    constructor <;> intro hlt <;> linarith

/-- Worst-case uniform gain on the per-step storage error. -/
def gain (lam : ℝ) : ℝ := 1 / (1 - lam)

/-- Numerical fast-head caps and slow-head gains for the four decay thresholds. -/
theorem gain_dichotomy (lam : ℝ) :
    (lam ≤ 0.5 → gain lam ≤ 2) ∧ (lam ≤ 0.9 → gain lam ≤ 10) ∧
    gain 0.999 = 1000 ∧ gain 0.9999 = 10000 := by
  unfold gain
  refine ⟨fun h => (div_le_iff₀ (by linarith)).2 (by linarith),
    fun h => (div_le_iff₀ (by linarith)).2 (by linarith), by norm_num, by norm_num⟩

/-- The per-step error budget that certifies a target absolute plateau. -/
theorem precision_budget {lam eps tolerance : ℝ} (h1 : lam < 1) :
    eps * gain lam ≤ tolerance ↔ eps ≤ tolerance * (1 - lam) := by
  rw [gain, mul_one_div]
  exact div_le_iff₀ (sub_pos.mpr h1)

/-- Squared-error weight for unit-scale per-step amplitude proportional to 2^(-bits). -/
def sensitivity (lam : ℝ) : ℝ := gain lam ^ 2

/-- Continuous bits per scalar needed for weighted squared error x with weight w. -/
def bits (w x : ℝ) : ℝ := (Real.log w - Real.log x) / (2 * Real.log 2)

/-- Inverting the high-rate model realizes each positive squared-error allocation exactly. -/
theorem bits_realize_distortion {w x : ℝ} (hw : 0 < w) (hx : 0 < x) :
    w * Real.exp (-(2 * Real.log 2) * bits w x) = x := by
  have hlog : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have heq : -(2 * Real.log 2) * bits w x = Real.log x - Real.log w := by
    unfold bits
    field_simp
    ring
  rw [heq, Real.exp_sub, Real.exp_log hw, Real.exp_log hx]
  field_simp

private lemma log_budget (x : Fin 32 → ℝ) {c : ℝ} (hc : 0 < c)
    (hx : ∀ i, 0 < x i) (budget : ∑ i, x i ≤ 32 * c) :
    (∑ i, Real.log (x i / c)) ≤ 0 ∧
    ((∃ i, x i ≠ c) → (∑ i, Real.log (x i / c)) < 0) := by
  have cap : (∑ i, (x i / c - 1)) ≤ 0 := by
    rw [sum_sub_distrib, ← sum_div]
    simpa using sub_nonpos.mpr ((div_le_iff₀ hc).2 budget)
  have le (i : Fin 32) := Real.log_le_sub_one_of_pos (div_pos (hx i) hc)
  refine ⟨(sum_le_sum fun i _ => le i).trans cap, ?_⟩
  rintro ⟨i, hi⟩
  apply lt_of_lt_of_le _ cap
  exact sum_lt_sum (fun j _ => le j) ⟨i, mem_univ i,
    Real.log_lt_sub_one_of_pos (div_pos (hx i) hc)
      (fun h => hi ((div_eq_one_iff_eq hc.ne').1 h))⟩

private lemma bits_gap (w x : Fin 32 → ℝ) {c : ℝ} (hc : 0 < c) (hx : ∀ i, 0 < x i) :
    (∑ i, bits (w i) c) - (∑ i, bits (w i) (x i)) =
      (∑ i, Real.log (x i / c)) / (2 * Real.log 2) := by
  rw [← sum_sub_distrib, sum_div]
  apply sum_congr rfl
  intro i _
  rw [Real.log_div (hx i).ne' hc.ne']
  unfold bits
  ring

/-- For a total budget 32*c the minimizing allocation gives each head distortion c.
Every other feasible allocation has strictly higher total continuous rate. -/
theorem optimal_rate_allocation (w x : Fin 32 → ℝ) {c : ℝ} (hc : 0 < c)
    (hx : ∀ i, 0 < x i) (budget : ∑ i, x i ≤ 32 * c) :
    (∑ i, bits (w i) c) ≤ ∑ i, bits (w i) (x i) ∧
    ((∃ i, x i ≠ c) → (∑ i, bits (w i) c) < ∑ i, bits (w i) (x i)) := by
  have den : 0 < 2 * Real.log 2 := mul_pos (by norm_num) (Real.log_pos (by norm_num))
  have h := log_budget x hc hx budget
  constructor
  · apply sub_nonpos.mp
    rw [bits_gap w x hc hx]
    exact div_nonpos_of_nonpos_of_nonneg h.1 den.le
  · intro different
    apply sub_neg.mp
    rw [bits_gap w x hc hx]
    exact div_neg_of_neg_of_pos (h.2 different) den

/-- Uniform bits give a common unweighted variance q. At its exact total distortion
every heterogeneous spectrum admits a strictly cheaper continuous allocation. -/
theorem heterogeneous_beats_uniform (lam : Fin 32 → ℝ) (valid : ∀ i, lam i < 1)
    {q : ℝ} (hq : 0 < q) (mixed : ∃ i j, lam i < lam j) :
    let w := fun i => sensitivity (lam i)
    let c := (∑ i, w i * q) / 32
    (∑ i, bits (w i) c) < 32 * (-Real.log q / (2 * Real.log 2)) := by
  intro w c
  have hp (i : Fin 32) : 0 < gain (lam i) := one_div_pos.2 (sub_pos.mpr (valid i))
  have hw (i : Fin 32) : 0 < w i := sq_pos_of_pos (hp i)
  have hx (i : Fin 32) := mul_pos (hw i) hq
  have hc : 0 < c := div_pos (sum_pos (fun i _ => hx i) univ_nonempty) (by norm_num)
  have budget : (∑ i, w i * q) ≤ 32 * c := by dsimp [c]; linarith
  obtain ⟨i, j, hij⟩ := mixed
  have hgain : gain (lam i) < gain (lam j) :=
    one_div_lt_one_div_of_lt (sub_pos.mpr (valid j)) (by linarith)
  have hdiff : w i * q < w j * q :=
    mul_lt_mul_of_pos_right (sq_lt_sq' (by linarith [hp i, hp j]) hgain) hq
  have diff : ∃ k, w k * q ≠ c := by
    by_contra! h
    linarith [h i, h j]
  have h := (optimal_rate_allocation w _ hc hx budget).2 diff
  have uniform (k : Fin 32) : bits (w k) (w k * q) = -Real.log q / (2 * Real.log 2) := by
    simp [bits, Real.log_mul (hw k).ne' hq.ne']
  simpa [uniform] using h

/-- One binary mebibyte. -/
def MiB : ℕ := 2 ^ 20

/-- Bytes per layer from counts of FP32, 16-bit, and 32-value Q8_0 value heads. -/
def layerBytes (full half block : ℕ) : ℕ :=
  128 * 128 * (4 * full + 2 * half) + (128 * 128 / 32) * 34 * block

/-- Absolute geometry, including the exact 34:128 packed ratio and 36-layer inventory. -/
theorem state_footprint :
    layerBytes 32 0 0 = 2 * MiB ∧ 36 * layerBytes 32 0 0 = 75497472 ∧
    75497472 = 72 * MiB ∧ layerBytes 0 32 0 = MiB ∧
    128 * layerBytes 0 0 32 = 34 * layerBytes 32 0 0 := by decide

/-- Exact capacity threshold for k entire layer states alongside a reserved live set a. -/
theorem residency_threshold {c a s k : ℕ} (ha : a ≤ c) (hs : 0 < s) :
    a + k * s ≤ c ↔ k ≤ (c - a) / s := by
  rw [Nat.le_div_iff_mul_le hs]
  omega

/-- At most eight full heads give a 1.25 MiB ceiling in a full/half mix. With one MiB
reserved, the capacity counts below are in FP32, 8-full/24-half, and all-half order. -/
theorem residency_examples (h : ℕ) (hh : h ≤ 32) :
    (4 * layerBytes h (32-h) 0 ≤ 5*MiB ↔ h ≤ 8) ∧
    ((8*MiB-MiB) / layerBytes 32 0 0, (8*MiB-MiB) / layerBytes 8 24 0,
      (8*MiB-MiB) / layerBytes 0 32 0) = (3, 5, 7) ∧
    ((6*MiB-MiB) / layerBytes 32 0 0, (6*MiB-MiB) / layerBytes 8 24 0,
      (6*MiB-MiB) / layerBytes 0 32 0) = (2, 4, 5) := by
  constructor
  · simp only [layerBytes, MiB]
    omega
  · decide

/-- Logical TP1 bytes per token for one whole-state read and write in each GDN layer. -/
def traffic (full half block : ℕ) : ℕ := 2 * 36 * layerBytes full half block

/-- Exact traffic and balanced TP4 savings for representative head mixes. -/
theorem traffic_examples :
    traffic 32 0 0 = 144*MiB ∧ traffic 0 32 0 = 72*MiB ∧
    24 * layerBytes 12 20 0 + 12 * layerBytes 8 24 0 = 48*MiB ∧
    traffic 8 24 0 = 90*MiB ∧ traffic 16 16 0 = 108*MiB ∧
    (traffic 32 0 0 - traffic 8 24 0) / 4 = 54*MiB/4 ∧
    (traffic 32 0 0 - traffic 16 16 0) / 4 = 9*MiB ∧
    (traffic 32 0 0 - traffic 0 32 0) / 4 = 18*MiB := by decide

/-- Fast heads eligible for 16-bit storage under a chosen decay cap. -/
def fastHeads (lam : Fin 32 → ℝ) (cap : ℝ) : Finset (Fin 32) :=
  univ.filter fun i => lam i ≤ cap

/-- An all-slow spectrum leaves the full footprint and saves zero bytes under the fast-head rule. -/
theorem all_slow_obstruction (lam : Fin 32 → ℝ) {cap : ℝ} (hcap : cap < 0.999)
    (slow : ∀ i, 0.999 ≤ lam i) :
    (fastHeads lam cap).card = 0 ∧
      traffic (32 - (fastHeads lam cap).card) (fastHeads lam cap).card 0 = traffic 32 0 0 := by
  have hempty : fastHeads lam cap = ∅ := by
    apply filter_eq_empty_iff.2
    intro i _
    exact (hcap.trans_le (slow i)).not_ge
  simp [hempty]

/-- Real reference input, the least positive gradual-underflow binary32 subnormal. -/
def tiny : ℝ := (2 : ℝ) ^ (-149 : ℤ)

/-- Nearest-even on the signed subnormal lattice of spacing s, valid in the subnormal
range including both zero-cell ties. Only the positive witness input is visited. -/
def roundSubnormal (s x : ℝ) : ℝ :=
  let units := |x| / s
  let n := ⌊units⌋₊
  let frac := units - n
  let code := if frac < 1/2 ∨ (frac = 1/2 ∧ n % 2 = 0) then n else n+1
  (if x < 0 then -s else s) * code

/-- The witness input is strictly inside both IEEE zero cells with subnormals enabled. -/
theorem two_zero_cells :
    0 < tiny ∧ tiny < (2 : ℝ)^(-24 : ℤ) / 2 ∧ tiny < (2 : ℝ)^(-133 : ℤ) / 2 := by
  norm_num [tiny]

/-- From zero, the same positive binary32 input is lost at every FP16 and BF16 store. -/
theorem rounded_stagnation (T : ℕ) :
    (fun x => roundSubnormal ((2 : ℝ)^(-24 : ℤ)) (0.999*x + tiny))^[T] 0 = 0 ∧
    (fun x => roundSubnormal ((2 : ℝ)^(-133 : ℤ)) (0.999*x + tiny))^[T] 0 = 0 := by
  have zero_iter (s : ℝ) (hs : roundSubnormal s tiny = 0) :
      (fun x => roundSubnormal s (0.999*x + tiny))^[T] 0 = 0 := by
    induction T with
    | zero => rfl
    | succ t ih => simp [Function.iterate_succ_apply', ih, hs]
  have cell (s : ℝ) (hs : 0 < s) (h : tiny < s / 2) : roundSubnormal s tiny = 0 := by
    have hr : tiny / s < 1/2 := (div_lt_iff₀ hs).2 (by linarith)
    have hf : ⌊tiny / s⌋₊ = 0 := Nat.floor_eq_zero.2 (by linarith)
    simp only [roundSubnormal, abs_of_pos two_zero_cells.1, hf, Nat.cast_zero, sub_zero, hr,
      true_or, ite_true, mul_zero]
  exact ⟨zero_iter _ (cell _ (by positivity) two_zero_cells.2.1),
    zero_iter _ (cell _ (by positivity) two_zero_cells.2.2)⟩

/-- Exact arithmetic tends to 1000 inputs. Every positive-time zero output has unit relative error. -/
theorem stagnation_relative_error (T : ℕ) :
    Filter.Tendsto (aligned 0.999 tiny) Filter.atTop (nhds (1000 * tiny)) ∧
    |0 - aligned 0.999 tiny (T+1)| / |aligned 0.999 tiny (T+1)| = 1 := by
  have h := (equilibrium_and_strictness (eps := tiny) (by norm_num : (0:ℝ) ≤ 0.999)
    (by norm_num) T).1
  have pos (n : ℕ) : 0 ≤ aligned 0.999 tiny n := by
    induction n with
    | zero => exact le_rfl
    | succ n ih => exact add_nonneg (mul_nonneg (by norm_num) ih) two_zero_cells.1.le
  have hp : 0 < aligned 0.999 tiny (T+1) :=
    add_pos_of_nonneg_of_pos (mul_nonneg (by norm_num) (pos T)) two_zero_cells.1
  refine ⟨?_, by simp [hp.ne']⟩
  convert h using 2
  norm_num
  ring

/-- Round a nonnegative rational to integer units, nearest with ties to even. -/
def nearestEven (a b : ℕ) : ℕ :=
  let q := a / b
  let r := 2 * (a % b)
  if r < b ∨ (r = b ∧ q % 2 = 0) then q else q+1

/-- Binary32 fused step in minimum-subnormal units at the witness, with 0.999
rounded to its binary32 significand. All reachable outputs are subnormal. -/
def subnormalStep (n : ℕ) : ℕ := nearestEven (16760439*n + 16777216) 16777216

/-- Actual binary32 with gradual underflow stalls at 501 input units for this fused update. -/
theorem binary32_stagnation_witness (T : ℕ) :
    subnormalStep^[T] 0 = min T 501 := by
  have next (n : ℕ) (hn : n ≤ 500) : subnormalStep n = n+1 := by
    by_cases hz : n = 0
    · subst n
      decide
    have quotient : (16760439*n + 16777216) / 16777216 = n :=
      Nat.div_eq_of_lt_le (by omega) (by omega)
    have above : 16777216 < 2 * ((16760439*n + 16777216) % 16777216) := by
      rw [Nat.mod_eq_sub_mul_div, quotient]
      omega
    simp only [subnormalStep, nearestEven, above.not_gt, above.ne', false_and, or_self,
      ite_false, quotient]
  induction T with
  | zero => rfl
  | succ T ih =>
    rw [Function.iterate_succ_apply', ih]
    by_cases ht : T ≤ 500
    · rw [Nat.min_eq_left (by omega), next T ht, Nat.min_eq_left (by omega)]
    · rw [Nat.min_eq_right (by omega), Nat.min_eq_right (by omega)]
      decide

end

end MLResearch.GDNMultiLayerL2BypassAndStatePrecision
