/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.MTPTileAndThroughput
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Continuous batching and PLE page packing

The single-pass roofline charges the larger of weight time and compute time. Expert
unions use independent token draws with fixed inclusion marginals. The capacity ledger
counts the recurrent state, main KV, pooled index and reserved raw tail per request.
The PLE ledgers count whole-page transfers from a cold cache.
-/

namespace MLResearch.ContinuousBatchingAndPLEPacking

open Finset Filter Topology
open MTPTileAndThroughput (passes)

noncomputable section

/-- Batch size where memory and compute times coincide. -/
def ridge (b F M : ℝ) : ℝ := b * F / (2 * M)

/-- Time for one weight pass over a matrix of `P` parameters and `B` token rows. -/
def stepTime (b P F M B : ℝ) : ℝ := max (b * P / M) (2 * B * P / F)

private theorem step_scale {b P F M : ℝ} (hP : 0 < P) (hF : 0 < F) (hM : 0 < M) (B : ℝ) :
    stepTime b P F M B = (2 * P / F) * max (ridge b F M) B := by
  rw [mul_max_of_nonneg _ _ (by positivity), stepTime, ridge]
  congr 1 <;> field_simp

/-- Both regimes include the ridge itself. -/
theorem dense_roofline_regimes {b P F M : ℝ} (hP : 0 < P) (hF : 0 < F) (hM : 0 < M) (B : ℝ) :
    (stepTime b P F M B = b * P / M ↔ B ≤ ridge b F M) ∧
    (stepTime b P F M B = 2 * B * P / F ↔ ridge b F M ≤ B) := by
  unfold stepTime ridge
  rw [max_eq_left_iff, max_eq_right_iff, div_le_div_iff₀ hF hM, div_le_div_iff₀ hM hF,
    le_div_iff₀ (by positivity), div_le_iff₀ (by positivity)]
  constructor <;> constructor <;> intro h
  · apply le_of_mul_le_mul_left (a := P) _ hP
    linarith
  · nlinarith [mul_le_mul_of_nonneg_left h hP.le]
  · apply le_of_mul_le_mul_left (a := P) _ hP
    linarith
  · nlinarith [mul_le_mul_of_nonneg_left h hP.le]

/-- The entire positive integer compute regime starts at the clamped ceiling. -/
theorem first_dense_compute_batch {b P F M : ℝ} (hP : 0 < P) (hF : 0 < F) (hM : 0 < M) (B : ℕ) :
    max 1 ⌈ridge b F M⌉₊ ≤ B ↔ 0 < B ∧ stepTime b P F M B = 2 * B * P / F := by
  rw [max_le_iff, Nat.ceil_le, (dense_roofline_regimes hP hF hM B).2]
  rfl

/-- Expected distinct experts visited by independent token rows. -/
def expertUnion {E : ℕ} (p : Fin E → ℝ) (B : ℕ) : ℝ := ∑ e, (1 - (1 - p e) ^ B)

/-- Expected arithmetic intensity with a common byte price across the expert bank. -/
def moeIntensity {E : ℕ} (p : Fin E → ℝ) (B : ℕ) (k b : ℝ) : ℝ :=
  2 * B * k / (b * expertUnion p B)

/-- For a nonempty batch, the positive total route mass justifies clearing the union denominator. -/
theorem moe_ridge_iff {E B : ℕ} {p : Fin E → ℝ} {k b F M : ℝ} (hB : 0 < B)
    (hp : ∀ e, p e ∈ Set.Icc 0 1) (hs : ∑ e, p e = k) (hk : 0 < k)
    (hb : 0 < b) (hM : 0 < M) :
    F / M ≤ moeIntensity p B k b ↔ ridge b F M * expertUnion p B ≤ B * k := by
  have hU : k ≤ expertUnion p B := by
    rw [← hs, expertUnion]
    apply sum_le_sum
    intro e _
    have h := pow_le_pow_of_le_one (sub_nonneg.mpr (hp e).2)
      (sub_le_self 1 (hp e).1) (show 1 ≤ B from hB)
    rw [pow_one] at h
    linarith
  rw [moeIntensity, div_le_div_iff₀ hM (mul_pos hb (hk.trans_le hU)), ridge,
    div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
  constructor <;> intro h <;> linarith

/-- If every expert has positive route mass, the bank saturates in the limit. Substituting
the full bank into the crossing test gives the exact saturated-model multiplier. -/
theorem saturated_expert_knee {E : ℕ} {p : Fin E → ℝ} (hp : ∀ e, p e ∈ Set.Ioc 0 1)
    {k : ℝ} (hk : 0 < k) (t B : ℝ) :
    Tendsto (expertUnion p) atTop (𝓝 (E : ℝ)) ∧
    Tendsto (fun n => expertUnion p n / k * t) atTop (𝓝 (E / k * t)) ∧
    (t * E ≤ B * k ↔ E / k * t ≤ B) := by
  have h (e : Fin E) : Tendsto (fun n : ℕ => 1 - (1 - p e) ^ n) atTop (𝓝 1) := by
    simpa using (tendsto_const_nhds (x := (1 : ℝ))).sub
      (tendsto_pow_atTop_nhds_zero_of_lt_one (sub_nonneg.mpr (hp e).2) (by linarith [(hp e).1]))
  have hU : Tendsto (expertUnion p) atTop (𝓝 (E : ℝ)) := by
    unfold expertUnion
    simpa using tendsto_finsetSum univ (fun e _ => h e)
  refine ⟨hU, (hU.div_const k).mul_const t, ?_⟩
  rw [div_mul_eq_mul_div, div_le_iff₀ hk, mul_comm (E : ℝ)]

/-- Exact mean expert bytes per parameter for the supplied byte and parameter counts. -/
def bankBytes : ℝ := 77017907200 / 120795955200

/-- At a common machine ridge the byte-price ratio scales the continuous knee. -/
theorem qfn_saturated_knee_factors (F M : ℝ) :
    (512 / 10 : ℝ) = 51.2 ∧ bankBytes = 1469 / 2304 ∧
    bankBytes / (34 / 32) = 1469 / 2448 ∧
    ridge bankBytes F M = bankBytes / (34 / 32) * ridge (34 / 32) F M := by
  norm_num [bankBytes, ridge, div_eq_mul_inv]
  ring

/-- A positive batch crossing the uniform-bank threshold stays across it. The
next unseen fraction is bounded by the mean of all preceding unseen fractions. -/
private theorem uniform_crossing_persists {q s : ℝ} (hq : q ∈ Set.Icc 0 1) (hs : 0 ≤ s)
    {n m : ℕ} (hn : 0 < n) (hnm : n ≤ m) (h : s * (1 - q ^ n) ≤ n) :
    s * (1 - q ^ m) ≤ m := by
  induction m, hnm using Nat.le_induction with
  | base => exact h
  | succ j hj ih =>
    have hmean : (j : ℝ) * q ^ j ≤ ∑ i ∈ range j, q ^ i := by
      simpa using sum_le_sum (s := range j) (f := fun _ => q ^ j) fun i hi =>
        pow_le_pow_of_le_one hq.1 hq.2 (mem_range.mp hi).le
    have hinc := mul_le_mul_of_nonneg_left hmean (mul_nonneg hs (sub_nonneg.mpr hq.2))
    rw [mul_assoc s (1 - q) (∑ i ∈ range j, q ^ i), mul_neg_geom_sum] at hinc
    have hjpos : (0 : ℝ) < j := by exact_mod_cast (hn.trans_le hj)
    have hone : s * (1 - q) * q ^ j ≤ 1 := by
      apply le_of_mul_le_mul_left (a := (j : ℝ)) _ hjpos
      linarith
    rw [pow_succ, Nat.cast_succ]
    linarith

private theorem uniform_threshold {s : ℝ} {n : ℕ} (hs : 0 ≤ s) (hupper : s ≤ n + 1)
    (hprev : (n : ℝ) < s * (1 - (251 / 256 : ℝ) ^ n)) {B : ℕ} (hB : 0 < B) :
    (s * (1 - (251 / 256 : ℝ) ^ B) ≤ B ↔ n + 1 ≤ B) := by
  constructor
  · intro h
    by_contra! hsmall
    exact hprev.not_ge (uniform_crossing_persists (by norm_num [Set.mem_Icc]) hs hB
      (by omega) h)
  · intro h
    have hBn : (n : ℝ) + 1 ≤ B := by exact_mod_cast h
    exact (mul_le_of_le_one_right hs (sub_le_self _ (by positivity))).trans
      (hupper.trans hBn)

/-- Dense Q8 and both uniform-routing thresholds for one machine, in TF/s and TB/s. -/
def hardwareKnees (F M : ℝ) (dense q8 bank : ℕ) : Prop :=
  max 1 ⌈ridge (34 / 32) F M⌉₊ = dense ∧ ∀ B : ℕ, 0 < B →
    (ridge (34 / 32) F M * expertUnion (fun _ : Fin 512 => 10 / 512) B ≤ B * 10 ↔ q8 ≤ B) ∧
    (ridge bankBytes F M * expertUnion (fun _ : Fin 512 => 10 / 512) B ≤ B * 10 ↔ bank ≤ B)

private theorem uniform_qfn_test (t : ℝ) (B : ℕ) :
    (t * expertUnion (fun _ : Fin 512 => 10 / 512) B ≤ B * 10) ↔
      (512 / 10 * t) * (1 - (251 / 256 : ℝ) ^ B) ≤ B := by
  simp [expertUnion, show (1 - 10 / 512 : ℝ) = 251 / 256 by norm_num]
  constructor <;> intro h <;> linarith

private theorem uniform_tail_bound (j n : ℕ) (hn : 50 * j ≤ n) :
    (251 / 256 : ℝ) ^ n ≤ (3 / 8 : ℝ) ^ j := by
  refine (pow_le_pow_of_le_one (by norm_num) (by norm_num) hn).trans ?_
  rw [pow_mul]
  exact pow_le_pow_left₀ (by positivity) (by norm_num) j

/-- First positive crossings for MI50, RTX 3090 and H100 SXM BF16, using the finite
uniform union at each batch, including its unsaturated tail. -/
theorem qfn_hardware_knees :
    hardwareKnees 26.8 1 15 729 438 ∧ hardwareKnees 142 0.936 81 4127 2477 ∧
    hardwareKnees 989 3.35 157 8031 4819 := by
  have small (n : ℕ) (h : 400 ≤ n) : (251 / 256 : ℝ) ^ n ≤ 1 / 2000 :=
    (uniform_tail_bound 8 n h).trans (by norm_num)
  have large (n : ℕ) (h : 700 ≤ n) : (251 / 256 : ℝ) ^ n ≤ 1 / 100000 :=
    (uniform_tail_bound 14 n h).trans (by norm_num)
  have ledger (F M : ℝ) (d x y : ℕ)
      (hd : max 1 ⌈ridge (34 / 32) F M⌉₊ = d)
      (hx : 0 ≤ 512 / 10 * ridge (34 / 32) F M)
      (hy : 0 ≤ 512 / 10 * ridge bankBytes F M)
      (ux : 512 / 10 * ridge (34 / 32) F M ≤ x + 1)
      (uy : 512 / 10 * ridge bankBytes F M ≤ y + 1)
      (lx : (x : ℝ) < (512 / 10 * ridge (34 / 32) F M) * (1 - (251 / 256 : ℝ) ^ x))
      (ly : (y : ℝ) < (512 / 10 * ridge bankBytes F M) * (1 - (251 / 256 : ℝ) ^ y)) :
      hardwareKnees F M d (x + 1) (y + 1) := by
    refine ⟨hd, fun B hB => ?_⟩
    rw [uniform_qfn_test, uniform_qfn_test]
    exact ⟨uniform_threshold hx ux lx hB, uniform_threshold hy uy ly hB⟩
  have lower (s : ℝ) (n : ℕ) (bound : ℝ) (hs : 0 ≤ s) (ht : (251 / 256 : ℝ) ^ n ≤ bound)
      (hc : (n : ℝ) < s * (1 - bound)) : (n : ℝ) < s * (1 - (251 / 256 : ℝ) ^ n) :=
    hc.trans_le (mul_le_mul_of_nonneg_left (sub_le_sub_left ht _) hs)
  refine ⟨ledger _ _ _ 728 437 ?_ ?_ ?_ ?_ ?_ ?_ ?_,
    ledger _ _ _ 4126 2476 ?_ ?_ ?_ ?_ ?_ ?_ ?_, ledger _ _ _ 8030 4818 ?_ ?_ ?_ ?_ ?_ ?_ ?_⟩
  all_goals first
    | exact lower _ _ _ (by norm_num [ridge, bankBytes]) (large _ (by decide))
        (by norm_num [ridge, bankBytes])
    | exact lower _ _ _ (by norm_num [ridge, bankBytes]) (small _ (by decide))
        (by norm_num [ridge, bankBytes])
    | norm_num [ridge, bankBytes, Nat.ceil_eq_iff]

/-- Decode work uses up the memory-bound slack before adding compute time. -/
theorem dense_free_ride_marginal {b P F M : ℝ} (hP : 0 < P) (hF : 0 < F) (hM : 0 < M)
    (C : ℝ) {D : ℝ} (hD : 0 ≤ D) :
    stepTime b P F M (C + D) - stepTime b P F M C =
      (2 * P / F) * max 0 (D - max 0 (ridge b F M - C)) := by
  rw [step_scale hP hF hM, step_scale hP hF hM, ← mul_sub]
  congr 1
  simp only [max_def]
  split_ifs <;> linarith

/-- A mixed step below the knee has exactly the prefill-only latency. -/
theorem dense_free_ride {b P F M C D : ℝ} (hP : 0 < P) (hF : 0 < F) (hM : 0 < M)
    (hD : 0 ≤ D) (h : C + D ≤ ridge b F M) : stepTime b P F M (C + D) = stepTime b P F M C :=
  ((dense_roofline_regimes hP hF hM _).1.mpr h).trans
    ((dense_roofline_regimes hP hF hM _).1.mpr (by linarith)).symm

/-- Expected new experts from appending decode rows to a chunk. -/
def deltaU {E : ℕ} (p : Fin E → ℝ) (C D : ℕ) : ℝ := expertUnion p (C + D) - expertUnion p C

/-- Each new expert must be missed by the chunk and visited by the decode batch. -/
theorem delta_union_factorization {E : ℕ} (p : Fin E → ℝ) (C D : ℕ) :
    deltaU p C D = ∑ e, (1 - p e) ^ C * (1 - (1 - p e) ^ D) := by
  rw [deltaU, expertUnion, expertUnion, ← sum_sub_distrib]
  exact sum_congr rfl fun e _ => by rw [pow_add]; ring

/-- Extending the prefill chunk can only reduce the marginal decode union. -/
theorem delta_union_antitone {E : ℕ} {p : Fin E → ℝ} (hp : ∀ e, p e ∈ Set.Icc 0 1)
    (D : ℕ) : Antitone (fun C => deltaU p C D) := by
  intro C₁ C₂ h
  change deltaU p C₂ D ≤ deltaU p C₁ D
  rw [delta_union_factorization, delta_union_factorization]
  apply sum_le_sum
  intro e _
  have hlo := sub_nonneg.mpr (hp e).2
  have hhi := sub_le_self 1 (hp e).1
  exact mul_le_mul_of_nonneg_right (pow_le_pow_of_le_one hlo hhi h) (sub_nonneg.mpr (pow_le_one₀ hlo hhi))

/-- A common lower inclusion probability gives a geometric envelope for all decode batches. -/
theorem delta_union_exponential_bound {E : ℕ} {p : Fin E → ℝ} {pMin : ℝ}
    (hp : ∀ e, p e ∈ Set.Icc 0 1) (hl : ∀ e, pMin ≤ p e) (C D : ℕ) :
    deltaU p C D ≤ (1 - pMin) ^ C * expertUnion p D := by
  rw [delta_union_factorization, expertUnion, mul_sum]
  apply sum_le_sum
  intro e _
  have hlo := sub_nonneg.mpr (hp e).2
  exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hlo (sub_le_sub_left (hl e) 1) C)
    (sub_nonneg.mpr (pow_le_one₀ hlo (sub_le_self 1 (hp e).1)))

/-- Mixing saves time precisely when a separate step lies strictly below the knee.
If the sum fits below the knee, the saving equals one complete weight pass. -/
theorem mixed_step_pareto {b P F M C D : ℝ} (hb : 0 < b) (hP : 0 < P) (hF : 0 < F)
    (hM : 0 < M) (hC : 0 ≤ C) (hD : 0 ≤ D) :
    let mix := stepTime b P F M (C + D)
    let separate := stepTime b P F M C + stepTime b P F M D
    mix ≤ separate ∧ (mix < separate ↔ C < ridge b F M ∨ D < ridge b F M) ∧
      (C + D ≤ ridge b F M → separate - mix = b * P / M) := by
  dsimp only
  constructor
  · simp only [step_scale hP hF hM, ← mul_add, mul_le_mul_iff_right₀ (by positivity : 0 < 2 * P / F)]
    have ht : 0 < ridge b F M := by unfold ridge; positivity
    simp only [max_def]
    split_ifs <;> linarith
  constructor
  · simp only [step_scale hP hF hM, ← mul_add, mul_lt_mul_iff_right₀ (by positivity : 0 < 2 * P / F)]
    have ht : 0 < ridge b F M := by unfold ridge; positivity
    simp only [max_def]
    split_ifs <;> grind
  · intro h
    have mem := fun B => (dense_roofline_regimes (b := b) hP hF hM B).1.mpr
    rw [mem (C + D) h, mem C (by linarith), mem D (by linarith)]
    ring

/-- An additive KV read time leaves a residual SLO for the weight pass and the chunk.
Taking the KV time to be zero gives the dense-only chunk limit. -/
theorem mixed_chunk_slo {b P F M : ℝ} (hP : 0 < P) (hF : 0 < F) (hM : 0 < M)
    (C D kv slo : ℝ) :
    (kv + stepTime b P F M (C + D) ≤ slo ↔
      kv + b * P / M ≤ slo ∧ C ≤ F * (slo - kv) / (2 * P) - D) ∧
    (ridge b F M ≤ C + D → (stepTime b P F M (C + D) ≤ slo ↔ C ≤ F * slo / (2 * P) - D)) := by
  have cap (s : ℝ) : 2 * (C + D) * P / F ≤ s ↔ C ≤ F * s / (2 * P) - D := by
    rw [div_le_iff₀ hF, le_sub_iff_add_le, le_div_iff₀ (by positivity)]
    constructor <;> intro h <;> linarith
  constructor
  · rw [← le_sub_iff_add_le', stepTime, max_le_iff, cap, le_sub_iff_add_le']
  · intro h
    rw [(dense_roofline_regimes hP hF hM _).2.mpr h, cap]

/-- The slope advantage pays the recurrent floor exactly above the continuous crossover. -/
theorem hybrid_memory_crossover {q dense : ℝ} (h : q < dense) (g L : ℝ) :
    (g + L * q < L * dense ↔ g < L * (dense - q)) ∧
    (g + L * q < L * dense ↔ g / (dense - q) < L) := by
  rw [div_lt_iff₀ (sub_pos.mpr h), mul_sub]
  constructor <;> constructor <;> intro hi <;> linarith

/-- Allocated per-request bytes with twelve FP32 index heads pooled in quartets
and four raw slots per layer. The main-cache cost is per token across all layers. -/
def requestBytes (g main L : ℕ) : ℕ := g + main * L + 6144 * passes L 4 + 24576

/-- The linear FP16 boundary, the allocated FP16 boundary, and the epoch-eight/H64
boundary hold at every integer context length. -/
theorem qfn_capacity_crossovers (L : ℕ) :
    (117669888 / (98304 - 26112) : ℚ) = 76608 / 47 ∧
    (117669888 + 26112 * L < 98304 * L ↔ 1630 ≤ L) ∧
    (requestBytes 117669888 24576 L < 98304 * L ↔ 1631 ≤ L) ∧
    (requestBytes (4423680 + 1728 * (16896 + 1028 * 7)) 6912 L < 98304 * L ↔ 513 ≤ L) ∧
    6912 + 6144 / 4 = 8448 ∧ 24576 + 6144 / 4 = 26112 := by
  refine ⟨by norm_num, by omega, ?_, ?_, rfl, rfl⟩ <;> unfold requestBytes passes <;> omega

/-- Shrinking the recurrent state and the per-token KV payload increases the
floor-rounded concurrency budget weakly at every context length. -/
theorem concurrent_requests_mono (free L : ℕ) {g g' main main' : ℕ}
    (hg : g' ≤ g) (hm : main' ≤ main) :
    free / requestBytes g main L ≤ free / requestBytes g' main' L := by
  apply Nat.div_le_div_left
  · unfold requestBytes
    have h := Nat.mul_le_mul_right L hm
    omega
  · unfold requestBytes
    omega

/-! ## PLE layout and cold page traffic -/

/-- Whole rows that fit without overlap on one page. -/
def rowsPerPage (page row : ℕ) : ℕ := page / row

/-- A fixed token and predecessor with 46 distinct trigram outcomes cannot place
all of them in distinct whole-row slots of one page. -/
theorem hashed_trigram_obstruction {Row : Type*} (query : Fin 46 → Row)
    (distinct : Function.Injective query) :
    45 * 90 ≤ 4096 ∧ 4096 < 46 * 90 ∧ rowsPerPage 4096 90 = 45 ∧
    ¬ ∃ slot : Fin (rowsPerPage 4096 90) → Row, ∀ ctx, ∃ j, slot j = query ctx := by
  refine ⟨by decide, by decide, rfl, ?_⟩
  rintro ⟨slot, cover⟩
  choose assign ha using cover
  have hinj : Function.Injective assign := fun i j hij =>
    distinct ((ha i).symm.trans ((congrArg slot hij).trans (ha j)))
  have hc := Fintype.card_le_of_injective _ hinj
  change 46 ≤ 45 at hc
  omega

/-- Page transfers for a positive-length contiguous record beginning at byte `start`. -/
def pagesTouched (page row start : ℕ) : ℕ := 1 + (start % page + row - 1) / page

/-- Byte address of row `i` after grouping whole rows into pages. -/
def packedStart (page row i : ℕ) : ℕ :=
  page * (i / rowsPerPage page row) + (i % rowsPerPage page row) * row

/-- Every packed row touches one page. For any positive number of full pages,
allocated bytes divided by payload bytes gives the stated storage factor. -/
theorem aligned_packing {P r : ℕ} (hr : 0 < r) (hfit : r ≤ P) (i n : ℕ) (hn : 0 < n) :
    rowsPerPage P r * r ≤ P ∧ P < (rowsPerPage P r + 1) * r ∧
    pagesTouched P r (packedStart P r i) = 1 ∧
    ((n : ℚ) * P) / (n * rowsPerPage P r * r) = (P : ℚ) / (rowsPerPage P r * r) := by
  have hq : 0 < rowsPerPage P r := Nat.div_pos hfit hr
  have hslot := Nat.mod_lt i hq
  have hbound := (Nat.mul_le_mul_right r (Nat.succ_le_of_lt hslot)).trans (Nat.div_mul_le_self P r)
  rw [Nat.succ_mul] at hbound
  refine ⟨Nat.div_mul_le_self .., (Nat.div_lt_iff_lt_mul hr).mp (Nat.lt_succ_self _), ?_⟩
  constructor
  · rw [pagesTouched, packedStart, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt (by omega),
      Nat.div_eq_of_lt (by omega), Nat.add_zero]
  · have hn' : (n : ℚ) ≠ 0 := by positivity
    rw [mul_assoc, mul_div_mul_left _ _ hn']

/-- Offsets sampled at multiples of `stride` whose row extends past the end of a page. -/
def straddleOffsets (P r stride : ℕ) : Finset ℕ :=
  (range (P / stride)).filter fun j => P < j * stride + r

private theorem pages_at_offset {P r o : ℕ} (hr : 0 < r) (hfit : r ≤ P) (ho : o < P) :
    pagesTouched P r o = 1 + if P < o + r then 1 else 0 := by
  rw [pagesTouched, Nat.mod_eq_of_lt ho]
  by_cases h : P < o + r
  · rw [ite_eq_left h, Nat.div_eq_of_lt_le (k := 1) (by omega) (by omega)]
  · rw [ite_eq_right h, Nat.div_eq_of_lt (by omega)]

/-- Exact straddle criterion and number of crossing offsets when any byte start is possible. -/
theorem unaligned_straddles {P r : ℕ} (hr : 0 < r) (hfit : r ≤ P) (o : Fin P) :
    (pagesTouched P r o = 2 ↔ P < o.val + r) ∧ (straddleOffsets P r 1).card = r - 1 := by
  constructor
  · rw [pages_at_offset hr hfit o.isLt]
    split_ifs <;> simp_all
  · have heq : straddleOffsets P r 1 = Ico (P - r + 1) P := by
      ext j
      simp [straddleOffsets]
      omega
    rw [heq, Nat.card_Ico]
    omega

/-- Mean of the actual page counts over a uniform grid of byte offsets. -/
def meanPageReads (P r stride : ℕ) : ℚ :=
  ((∑ j ∈ range (P / stride), pagesTouched P r (j * stride) : ℕ) : ℚ) / (P / stride : ℕ)

private theorem mean_page_reads_eq {P r stride : ℕ} (hr : 0 < r) (hfit : r ≤ P)
    (hs : 0 < stride) (hstride : stride ≤ P) :
    meanPageReads P r stride = 1 + ((straddleOffsets P r stride).card : ℚ) / (P / stride : ℕ) := by
  have counts := sum_congr (s₁ := range (P / stride)) rfl fun j hj =>
    pages_at_offset hr hfit ((Nat.mul_lt_mul_of_pos_right (mem_range.mp hj) hs).trans_le
      (Nat.div_mul_le_self P stride))
  have nonzero : ((P / stride : ℕ) : ℚ) ≠ 0 := by exact_mod_cast (Nat.div_pos hstride hs).ne'
  rw [meanPageReads, counts, sum_add_distrib, sum_boole]
  simp [straddleOffsets, add_div, nonzero]

/-- Byte-uniform starts, even starts of compact 90-byte rows, and the 32-byte grid of
compact 1440-byte records have different straddle frequencies. Both compact ledgers
save 1408 bytes per token after packing. -/
theorem qfn_page_packing_ledger :
    (4096 : ℚ) / (rowsPerPage 4096 90 * 90) = 2048 / 2025 ∧
    (2048 / 2025 - 1 : ℚ) = 23 / 2025 ∧
    (straddleOffsets 4096 90 1).card = 89 ∧ meanPageReads 4096 90 1 = 4185 / 4096 ∧
    16 * 4096 * meanPageReads 4096 90 1 = 66960 ∧
    Nat.gcd 4096 90 = 2 ∧ Nat.gcd 4096 1440 = 32 ∧
    16 * 4096 * meanPageReads 4096 90 2 = 66944 ∧ 16 * 4096 = 65536 ∧
    66944 - 65536 = 1408 ∧ 4096 * meanPageReads 4096 1440 32 = 5504 ∧ 5504 - 4096 = 1408 := by
  have hc := (unaligned_straddles (r := 90) (by decide) (by decide) (0 : Fin 4096)).2
  have heven : straddleOffsets 4096 90 2 = Ico 2004 2048 := by
    ext j
    simp [straddleOffsets]
    omega
  have hrecord : straddleOffsets 4096 1440 32 = Ico 84 128 := by
    ext j
    simp [straddleOffsets]
    omega
  rw [mean_page_reads_eq (r := 90) (stride := 1) (by decide) (by decide) (by decide) (by decide),
    mean_page_reads_eq (r := 90) (stride := 2) (by decide) (by decide) (by decide) (by decide),
    mean_page_reads_eq (r := 1440) (stride := 32) (by decide) (by decide) (by decide) (by decide)]
  norm_num [rowsPerPage, hc, heven, hrecord, Nat.card_Ico]

/-- Popularity order maximizes resident mass at every capacity, allowing ties and signed weights. -/
theorem popularity_sorted_top_k {N : ℕ} {p : Fin N → ℝ} (hp : Antitone p)
    (σ : Equiv.Perm (Fin N)) (K : ℕ) :
    ∑ i ∈ univ.filter (fun i : Fin N => i.val < K), p (σ i) ≤
      ∑ i ∈ univ.filter (fun i : Fin N => i.val < K), p i := by
  by_cases hK : K < N
  · let s := univ.filter fun i : Fin N => i.val < K
    let cut := p ⟨K, hK⟩
    let excess := fun i => max 0 (p i - cut)
    have hsum : ∑ i ∈ s, (p (σ i) - cut) ≤ ∑ i ∈ s, (p i - cut) := calc
      _ ≤ ∑ i ∈ s, excess (σ i) := sum_le_sum fun _ _ => le_max_right _ _
      _ ≤ ∑ i, excess (σ i) := sum_le_univ_sum_of_nonneg fun _ => le_max_left _ _
      _ = ∑ i, excess i := Equiv.sum_comp σ excess
      _ = _ := by
        symm
        apply sum_subset_zero_on_sdiff (subset_univ _)
        · intro i hi
          have hout : K ≤ i.val := by simpa [s] using (mem_sdiff.mp hi).2
          exact max_eq_left (sub_nonpos.mpr (hp (show (⟨K, hK⟩ : Fin N) ≤ i from hout)))
        · intro i hi
          have hin : i.val < K := (mem_filter.mp hi).2
          exact (max_eq_right (sub_nonneg.mpr (hp (show i ≤ ⟨K, hK⟩ from hin.le)))).symm
    simpa only [sum_sub_distrib, sub_le_sub_iff_right, s] using hsum
  · have hall (i : Fin N) : i.val < K := lt_of_lt_of_le i.isLt (le_of_not_gt hK)
    simpa [hall] using (Equiv.sum_comp σ p).le

/-! ## Four-item co-occurrence workloads -/

/-- The six candidate pairs over items A, B, C and D. Each forces the remaining page. -/
inductive rowPair where
  | ab | ac | ad | bc | bd | cd
  deriving DecidableEq

/-- Counts on the four observed edges, plus possible singleton C and singleton D windows. -/
structure pairWorkload where
  /-- Windows containing A and B. -/
  ab : ℕ
  /-- Windows containing A and C. -/
  ac : ℕ
  /-- Windows containing B and D. -/
  bd : ℕ
  /-- Windows containing C and D. -/
  cd : ℕ
  /-- Windows containing only C. -/
  singleC : ℕ
  /-- Windows containing only D. -/
  singleD : ℕ

/-- Number of two-item windows. -/
def pairWindows (w : pairWorkload) : ℕ := w.ab + w.ac + w.bd + w.cd

/-- Total windows, including singletons. -/
def windowCount (w : pairWorkload) : ℕ := pairWindows w + w.singleC + w.singleD

/-- Joint frequency divided by the product of the marginal frequencies. PMI is the
logarithm on observed pairs. Unobserved pairs receive zero lift. -/
def pairLift (w : pairWorkload) (e : rowPair) : ℚ :=
  let a := w.ab + w.ac
  let b := w.ab + w.bd
  let c := w.ac + w.cd + w.singleC
  let d := w.bd + w.cd + w.singleD
  let (joint, left, right) := match e with
    | .ab => (w.ab, a, b)
    | .ac => (w.ac, a, c)
    | .bd => (w.bd, b, d)
    | .cd => (w.cd, c, d)
    | .ad => (0, a, d)
    | .bc => (0, b, c)
  (joint : ℚ) * windowCount w / (left * right)

/-- Each window costs one read plus one more for each pair split across the two pages. -/
def pairingReads (w : pairWorkload) (first : rowPair) : ℕ :=
  windowCount w + match first with
  | .ab | .cd => w.ac + w.bd
  | .ac | .bd => w.ab + w.cd
  | .ad | .bc => pairWindows w

/-- Comparing AB to AC cancels the marginal for A. Comparing the costs of the two
completed packings depends only on the sums of their joint counts. -/
theorem pmi_pairing_criterion {W a b c ab ac : ℝ} (hW : 0 < W) (ha : 0 < a)
    (hb : 0 < b) (hc : 0 < c) (hab : 0 < ab) (hac : 0 < ac) (bd cd base : ℝ) :
    (Real.log (ac * W / (a * c)) < Real.log (ab * W / (a * b)) ↔ ac * b < ab * c) ∧
    (base - (ac + bd) < base - (ab + cd) ↔ ab + cd < ac + bd) := by
  rw [Real.log_lt_log_iff (by positivity) (by positivity), div_lt_div_iff₀ (by positivity) (by positivity)]
  constructor
  · simpa only [mul_comm, mul_left_comm, mul_assoc] using
      (mul_lt_mul_iff_right₀ (mul_pos ha hW) : a * W * (ac * b) < a * W * (ab * c) ↔ _)
  · constructor <;> intro h <;> linarith

/-- In R15's 141 two-row windows, either maximum-PMI first pair forces 242 reads.
The optimal complete pairing takes 181 reads and the third packing takes 282. -/
theorem r15_pmi_counterexample :
    let w : pairWorkload := ⟨100, 20, 20, 1, 0, 0⟩
    windowCount w = 141 ∧ pairingReads w .ab = 181 ∧ pairingReads w .ac = 242 ∧
      pairingReads w .ad = 282 ∧ 181 < 242 ∧
      ∀ e, 181 ≤ pairingReads w e ∧ pairLift w e ≤ pairLift w .ac ∧
        (pairLift w e = pairLift w .ac → pairingReads w e = 242) := by
  refine ⟨rfl, rfl, rfl, rfl, by decide, ?_⟩
  intro e
  cases e <;> norm_num [pairingReads, pairLift, windowCount, pairWindows]

/-- With singleton padding, AB uniquely maximizes PMI and costs forty extra page reads. -/
theorem singleton_pmi_counterexample :
    let w : pairWorkload := ⟨20, 30, 30, 0, 50, 50⟩
    windowCount w = 180 ∧ pairingReads w .ab = 240 ∧ pairingReads w .ac = 200 ∧
      240 - 200 = 40 ∧ ∀ e, 200 ≤ pairingReads w e ∧ (e ≠ .ab → pairLift w e < pairLift w .ab) := by
  refine ⟨rfl, rfl, rfl, rfl, ?_⟩
  intro e
  cases e <;> norm_num [pairingReads, pairLift, windowCount, pairWindows]

/-! ## Layer-zero prefetch overlap -/

/-- One asynchronous wave pays one latency and serializes its total payload at the I/O rate. -/
theorem zero_stall_iff {bw : ℝ} (hbw : 0 < bw) (lat win N P : ℝ) :
    lat + N * (P / bw) ≤ win ↔ N * P ≤ (win - lat) * bw := by
  rw [← mul_div_assoc, ← le_sub_iff_add_le', div_le_iff₀ hbw]

/-- The issue window is 200 microseconds with 80 microseconds latency. Bandwidths
are in bytes per microsecond. Each bound includes its last hit and first miss. -/
theorem layer_zero_page_budgets :
    let fits := fun (rate n : ℕ) => n * 4096 ≤ (200 - 80) * rate
    fits 3000 87 ∧ ¬ fits 3000 88 ∧ fits 7000 205 ∧ ¬ fits 7000 206 ∧
    fits 13170 385 ∧ ¬ fits 13170 386 ∧ fits 25000 732 ∧ ¬ fits 25000 733 := by decide

end

end MLResearch.ContinuousBatchingAndPLEPacking
