/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.MoERouterTilingAndSubspace
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecificLimits.Basic

/-!
# Stream-K scheduling, circular pipelines, lattice quantization and lookup tables

The scheduling model balances equal-cost MAC iterations. The pipeline permits overlapping
loads and releases a slot at compute completion. The lattice calculation integrates the
64 congruent sectors of the 24-cell by exact polynomial antiderivatives. The lookup model
charges construction once per group and use once per row.
-/

namespace MLResearch.StreamKPipelineAndLatticeLUT

open Finset
open MLResearch.MTPTileAndThroughput (passes passes_le_iff passes_spec passes_eq_full_add_tail)
open MLResearch.MoERouterTilingAndSubspace (single_tile_padding)

/-! ## Stream-K and wave quantization -/

/-- Whole-tile wave time and balanced Stream-K time are measured in MAC iterations. -/
def dpTime (M K S : ℕ) : ℕ := passes M S * K

/-- Maximum iteration count of a balanced partition across the SMs. -/
def streamTime (M K S : ℕ) : ℕ := passes (M * K) S

/-- Exact savings, including empty workloads. -/
theorem stream_savings (M K : ℕ) {S : ℕ} (hS : 0 < S) :
    streamTime M K S ≤ dpTime M K S ∧
      dpTime M K S - streamTime M K S = (S * passes M S - M) * K / S := by
  obtain ⟨hM, _⟩ := single_tile_padding (n := M) hS
  obtain ⟨hlo, hhi⟩ := single_tile_padding (n := M * K) hS
  have hcap := Nat.mul_le_mul_right K hM
  have hle : streamTime M K S ≤ dpTime M K S := (passes_le_iff _ _ _ hS).2 (by
    simpa [dpTime, Nat.mul_right_comm, Nat.mul_comm S] using hcap)
  refine ⟨hle, Eq.symm (Nat.div_eq_of_lt_le ?_ ?_)⟩
  all_goals
    unfold dpTime streamTime at *
    simp only [Nat.add_mul, Nat.one_mul, Nat.sub_mul]
    simp only [Nat.mul_right_comm _ K S, Nat.mul_comm _ S]
    omega

/-- Boundary before worker `j`, in the flattened iteration space. -/
def boundary (M K S j : ℕ) : ℕ := j * (M * K) / S

private theorem load_choices (n j : ℕ) {S : ℕ} (hS : 0 < S) :
    let load := (j + 1) * n / S - j * n / S
    load = n / S ∨ load = passes n S := by
  simp only [Nat.succ_mul, Nat.add_div hS, passes_eq_full_add_tail _ _ hS]
  have h := Nat.mod_lt (j * n) hS
  generalize n / S = q
  split_ifs <;> omega

/-- Each worker receives a floor or a ceiling share. Any two loads differ by at most one. -/
theorem balanced_partition (M K : ℕ) {S : ℕ} (hS : 0 < S) :
    let load := fun j => boundary M K S (j + 1) - boundary M K S j
    boundary M K S 0 = 0 ∧ boundary M K S S = M * K ∧
    (∀ j < S, load j = M * K / S ∨ load j = streamTime M K S) ∧
    ∀ i j : Fin S, load i ≤ load j + 1 := by
  dsimp only
  refine ⟨by simp [boundary], by simp [boundary, hS.ne'], fun j _ => load_choices _ j hS, ?_⟩
  intro i j
  have hi := load_choices (M * K) i hS
  have hj := load_choices (M * K) j hS
  simp only [boundary, passes_eq_full_add_tail _ _ hS] at *
  split_ifs at * <;> omega

/-- The last wave's empty slots determine the first inner length giving a strict gain. -/
theorem first_strict_gain {M S : ℕ} (K : ℕ) (hS : 0 < S) (hr : 0 < M % S) :
    (streamTime M K S < dpTime M K S ↔ passes S (S - M % S) ≤ K) ∧
    streamTime 7 3 4 = dpTime 7 3 4 ∧ streamTime 7 4 4 + 1 = dpTime 7 4 4 := by
  refine ⟨?_, rfl, rfl⟩
  have hmod := Nat.mod_lt M hS
  have hdiv := Nat.div_add_mod M S
  have hslack : S * passes M S - M = S - M % S := by
    rw [passes_eq_full_add_tail _ _ hS, ite_eq_right hr.ne', Nat.mul_succ]
    omega
  have he := (stream_savings M K hS).2
  rw [hslack] at he
  rw [passes_le_iff _ _ _ (by omega), Nat.mul_comm K, ← Nat.sub_pos_iff_lt, he,
    Nat.div_pos_iff, and_iff_right hS]

/-- Fraction of the allocated DP wave slots that execute useful work. -/
def waveEfficiency (M S : ℕ) : ℚ := M / ((S : ℚ) * passes M S)

private theorem one_wave {M S : ℕ} (hM : 0 < M) (hMS : M ≤ S) :
    passes M S = 1 := by
  have hS := hM.trans_le hMS
  have h := (passes_le_iff M S 1 hS).2 (by simpa using hMS)
  have hn := (passes_le_iff M S 0 hS).not.mpr (by simpa using hM.ne')
  omega

/-- Both lower bounds are sharp. The second applies as soon as there is one full wave. -/
theorem wave_efficiency_minima {M S : ℕ} (hM : 0 < M) (hS : 0 < S) :
    1 / (S : ℚ) ≤ waveEfficiency M S ∧ waveEfficiency 1 S = 1 / (S : ℚ) ∧
    (S ≤ M → ((S : ℚ) + 1) / (2 * S) ≤ waveEfficiency M S) ∧
    waveEfficiency (S + 1) S = ((S : ℚ) + 1) / (2 * S) := by
  let w := passes M S
  have hwpos : 0 < w := Nat.pos_of_ne_zero fun hz => by
    have := (passes_le_iff M S 0 hS).1 (show passes M S ≤ 0 by exact hz.le)
    omega
  have hwM : w ≤ M := (passes_le_iff _ _ _ hS).2 (Nat.le_mul_of_pos_right M hS)
  have hpad := (single_tile_padding (n := M) hS).2
  change S * w ≤ M + (S - 1) at hpad
  have hS' : (0 : ℚ) < S := by exact_mod_cast hS
  have hw' : (0 : ℚ) < w := by exact_mod_cast hwpos
  change 1 / (S : ℚ) ≤ M / ((S : ℚ) * w) ∧ _
  refine ⟨(div_le_div_iff₀ hS' (mul_pos hS' hw')).2 ?_, ?_, ?_, ?_⟩
  · have h : (w : ℚ) ≤ M := by exact_mod_cast hwM
    nlinarith [mul_le_mul_of_nonneg_left h hS'.le]
  · simp [waveEfficiency, one_wave (by decide : 0 < 1) hS]
  · intro hSM
    have hnum : (S + 1) * w ≤ 2 * M := by
      by_cases h : w = 1
      · rw [h, Nat.mul_one]
        omega
      · have hprod := Nat.mul_le_mul_left (S - 1) (show 2 ≤ w by omega)
        rw [Nat.sub_mul, Nat.sub_mul, Nat.one_mul, Nat.one_mul] at hprod
        have h₁ := Nat.le_mul_of_pos_left w hS
        have h₂ := Nat.le_mul_of_pos_left 2 hS
        rw [Nat.succ_mul]
        omega
    change ((S : ℚ) + 1) / (2 * S) ≤ M / ((S : ℚ) * w)
    apply (div_le_div_iff₀ (by positivity) (mul_pos hS' hw')).2
    have h : ((S : ℚ) + 1) * w ≤ 2 * M := by exact_mod_cast hnum
    nlinarith only [mul_le_mul_of_nonneg_left h hS'.le]
  · have h₂ : passes (S + 1) S = 2 := by
      have hu := (passes_le_iff (S + 1) S 2 hS).2 (by omega)
      have hl := (passes_le_iff (S + 1) S 1 hS).not.mpr (by omega)
      omega
    simp [waveEfficiency, h₂, mul_comm]

/-- Minima after the first full wave for 132, 82 and 60 SMs respectively. -/
theorem hardware_wave_minima :
    waveEfficiency 133 132 = 133 / 264 ∧ waveEfficiency 83 82 = 83 / 164 ∧
      waveEfficiency 61 60 = 61 / 120 := by norm_num [waveEfficiency, passes]

/-- Padded Split-K waste separates idle wave slots from padded inner iterations.
For the unpadded example the SM loads are `[2], [2], [1,1]`; total work also forces two steps. -/
theorem padded_split_work (M K : ℕ) {P S : ℕ} (hP : 0 < P) (hS : 0 < S) :
    let u := passes (M * P) S
    let v := passes K P
    let assignment : List (List ℕ) := [[2], [2], [1, 1]]
    S * u * v - M * K = (S * u - M * P) * v + M * (P * v - K) ∧
    assignment.flatten.Perm [2, 1, 2, 1] ∧ (assignment.map List.sum).foldl max 0 = 2 ∧
    streamTime 2 3 3 = 2 ∧
      passes (2 * 2) 3 * passes 3 2 = 4 := by
  dsimp only
  refine ⟨?_, by decide, rfl, rfl, rfl⟩
  have h₁ := Nat.mul_le_mul_right (passes K P) ((single_tile_padding (n := M * P) hS).1)
  have h₂ := Nat.mul_le_mul_left M ((single_tile_padding (n := K) hP).1)
  rw [Nat.sub_mul, Nat.mul_sub, ← Nat.mul_assoc] at *
  omega

/-- Distinct output tiles containing a strictly interior partition boundary.
Worker `i + 1` contributes its tile exactly when its start is off a tile boundary. -/
def splitTiles (M K S : ℕ) : Finset ℕ :=
  ((range (S - 1)).filter (fun i => boundary M K S (i + 1) % K ≠ 0)).image
    (fun i => boundary M K S (i + 1) / K)

/-- Counting distinct affected tiles bounds fixups by both the tile count and the boundary count. -/
theorem split_tiles_bound (M : ℕ) {K S : ℕ} (hK : 0 < K) (hS : 0 < S) :
    (splitTiles M K S).card ≤ min M (S - 1) := by
  apply le_min
  · apply (Finset.card_le_card (t := range M) ?_).trans_eq (card_range _)
    intro t ht
    obtain ⟨i, hi, rfl⟩ := mem_image.mp ht
    obtain ⟨hr, hmod⟩ := mem_filter.mp hi
    apply mem_range.mpr
    apply (Nat.div_lt_iff_lt_mul hK).2
    have hpos : 0 < M * K := by
      by_contra! hz
      simp [boundary, Nat.eq_zero_of_le_zero hz] at hmod
    unfold boundary
    apply (Nat.div_lt_iff_lt_mul hS).2
    rw [Nat.mul_comm (M * K) S]
    exact Nat.mul_lt_mul_of_pos_right (by have := mem_range.mp hr; omega) hpos
  · exact card_image_le.trans ((card_le_card (filter_subset ..)).trans_eq (card_range _))

/-- An aligned tile count or a unit inner length eliminates both interior cuts and savings. -/
theorem aligned_no_cuts_or_savings {M K S : ℕ} (hS : 0 < S) (h : S ∣ M ∨ K = 1) :
    splitTiles M K S = ∅ ∧ dpTime M K S - streamTime M K S = 0 := by
  obtain ⟨q, rfl⟩ | rfl := h
  · have hb (j) : boundary (S * q) K S j = (j * q) * K := by
      rw [boundary, show j * (S * q * K) = (j * q * K) * S by ring,
        Nat.mul_div_cancel _ hS]
    constructor
    · simp [splitTiles, hb, Nat.mul_mod_left]
    · simp [dpTime, streamTime, passes_eq_full_add_tail _ _ hS, Nat.mul_assoc, hS.ne']
  · simp [splitTiles, dpTime, streamTime, Nat.mod_one]

/-- Every boundary splits a different tile when there is one fewer tile than SMs. -/
theorem split_tiles_sharp {S : ℕ} (hS : 0 < S) :
    splitTiles (S - 1) S S = range (S - 1) := by
  have hb {i : ℕ} (hi : i < S - 1) :
      boundary (S - 1) S S (i + 1) = i * S + (S - (i + 1)) := by
    rw [boundary, ← Nat.mul_assoc, Nat.mul_div_cancel _ hS, Nat.mul_sub, Nat.mul_one,
      Nat.succ_mul]
    omega
  have hs {i : ℕ} (hi : i ∈ range (S - 1)) :
      boundary (S - 1) S S (i + 1) % S ≠ 0 ∧ boundary (S - 1) S S (i + 1) / S = i := by
    have hi' := mem_range.mp hi
    rw [hb hi', Nat.mul_add_mod_self_right, Nat.mul_comm i S, Nat.mul_add_div hS,
      Nat.mod_eq_of_lt (by omega), Nat.div_eq_of_lt (by omega)]
    omega
  ext t
  constructor
  · intro ht
    obtain ⟨i, h, rfl⟩ := mem_image.mp ht
    have hi := (mem_filter.mp h).1
    rw [(hs hi).2]
    exact hi
  · intro ht
    exact mem_image.mpr ⟨t, mem_filter.mpr ⟨ht, (hs ht).1⟩, (hs ht).2⟩

/-- Exposed fixup time gives a strict crossover. Unit MAC cost realizes all three outcomes. -/
theorem fixup_crossover (M K : ℕ) {S : ℕ} (hS : 0 < S) (t fixup : ℚ) :
    ((streamTime M K S : ℚ) * t + fixup < dpTime M K S * t ↔
      fixup < ((dpTime M K S - streamTime M K S : ℕ) : ℚ) * t) ∧
    streamTime 3 4 2 + 1 < dpTime 3 4 2 ∧ streamTime 3 4 2 + 2 = dpTime 3 4 2 ∧
    dpTime 3 4 2 < streamTime 3 4 2 + 3 := by
  refine ⟨?_, by decide, rfl, by decide⟩
  rw [Nat.cast_sub (stream_savings M K hS).1, sub_mul]
  constructor <;> intro h <;> linarith

/-! ## Circular-buffer compute starts and resident CTAs -/

noncomputable section

/-- Compute start for tile `i`. A reused slot can start loading at its previous compute completion. -/
def startTime (L c : ℝ) (d : ℕ) (hd : 0 < d) (i : ℕ) : ℝ :=
  if _h : i < d then L + i * c
  else max (startTime L c d hd (i - 1) + c) (startTime L c d hd (i - d) + c + L)
termination_by i
decreasing_by all_goals omega

/-- Exact solution of the circular-buffer recurrence at every tile, including the initial fill. -/
theorem pipeline_closed_form (L c : ℝ) {d : ℕ} (hd : 0 < d) (i : ℕ) :
    startTime L c d hd i =
      L + i * c + (i / d : ℕ) * max 0 (L - ((d : ℝ) - 1) * c) := by
  induction i using Nat.strong_induction_on with
  | h i ih =>
    rw [startTime]
    split
    · rename_i h
      simp [Nat.div_eq_of_lt h]
    · rename_i h
      have hdi : d ≤ i := by omega
      have hi : 1 ≤ i := by omega
      rw [ih (i - 1) (by omega), ih (i - d) (by omega), Nat.cast_sub hi, Nat.cast_one,
        Nat.cast_sub hdi]
      have hq : ((i / d : ℕ) : ℝ) = ((i - d) / d : ℕ) + (1 : ℝ) := by
        exact_mod_cast Nat.div_eq_sub_div hd hdi
      by_cases hs : L ≤ ((d : ℝ) - 1) * c
      · rw [max_eq_left (sub_nonpos.mpr hs)]
        simp only [mul_zero, add_zero]
        rw [max_eq_left (by linarith)]
        ring
      · rw [max_eq_right (by linarith : 0 ≤ L - ((d : ℝ) - 1) * c)]
        have hle : (((i - 1) / d : ℕ) : ℝ) ≤ (i / d : ℕ) := by
          exact_mod_cast Nat.div_le_div_right (Nat.sub_le i 1)
        have ht := mul_le_mul_of_nonneg_right hle (by linarith : 0 ≤ L - ((d : ℝ) - 1) * c)
        rw [hq] at ht ⊢
        rw [max_eq_right (by linarith)]
        ring

/-- Steady-state cycles per tile for one CTA. -/
def cycleTime (L c : ℝ) (d : ℕ) : ℝ := max c ((L + c) / d)

/-- Every full turn of the buffer, at every initial offset, has exactly this mean cycle time. -/
private theorem block_cycle_time (L c : ℝ) {d : ℕ} (hd : 0 < d) (i : ℕ) :
    (startTime L c d hd (i + d) - startTime L c d hd i) / d = cycleTime L c d := by
  rw [pipeline_closed_form, pipeline_closed_form, Nat.add_div_right _ hd]
  push_cast
  rw [cycleTime]
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  by_cases hs : L ≤ ((d : ℝ) - 1) * c
  · rw [max_eq_left (sub_nonpos.mpr hs), max_eq_left ((div_le_iff₀ hd').2 (by linarith))]
    apply (div_eq_iff hd'.ne').2
    ring
  · rw [max_eq_right (by linarith : 0 ≤ L - ((d : ℝ) - 1) * c),
      max_eq_right ((le_div_iff₀ hd').2 (by linarith))]
    congr 1
    ring

open Filter Topology in
/-- The mean cycle time is exact over every complete turn of the buffer. It is also the
limit of elapsed compute-start time per tile along the full sequence of starts. -/
theorem pipeline_cycle_time (L c : ℝ) {d : ℕ} (hd : 0 < d) (i : ℕ) :
    (startTime L c d hd (i + d) - startTime L c d hd i) / d = cycleTime L c d ∧
    Tendsto (fun n : ℕ => startTime L c d hd n / n) atTop (𝓝 (cycleTime L c d)) := by
  refine ⟨block_cycle_time L c hd i, ?_⟩
  let stall := max 0 (L - ((d : ℝ) - 1) * c)
  have hfloor : Tendsto (fun n : ℕ => ((n / d : ℕ) : ℝ) / n) atTop (𝓝 (d : ℝ)⁻¹) := by
    have h := (tendsto_nat_floor_mul_div_atTop (inv_nonneg.mpr (Nat.cast_nonneg d : (0 : ℝ) ≤ d))).comp
      (tendsto_natCast_atTop_atTop (R := ℝ))
    have roundDown (n : ℕ) : ⌊(n : ℝ) / d⌋₊ = n / d := by
      rw [Nat.floor_eq_iff (by positivity), le_div_iff₀ (by positivity), div_lt_iff₀ (by positivity)]
      exact ⟨by exact_mod_cast Nat.div_mul_le_self n d,
        by exact_mod_cast (Nat.div_lt_iff_lt_mul hd).1 (Nat.lt_succ_self (n / d))⟩
    simpa only [Function.comp_def, ← div_eq_inv_mul, roundDown] using h
  have hmean : c + (d : ℝ)⁻¹ * stall = cycleTime L c d := by
    have h := block_cycle_time L c hd 0
    simp [pipeline_closed_form, Nat.div_self hd] at h
    rw [← h]
    dsimp only [stall]
    field_simp [show (d : ℝ) ≠ 0 by exact_mod_cast hd.ne']
    ring
  rw [← hmean]
  have h := ((tendsto_const_div_atTop_nhds_zero_nat L).add_const c).add (hfloor.mul_const stall)
  rw [zero_add] at h
  apply h.congr'
  filter_upwards [eventually_gt_atTop 0] with n hn
  rw [pipeline_closed_form]
  dsimp only [stall]
  field_simp [show (n : ℝ) ≠ 0 by exact_mod_cast hn.ne']

/-- First depth that hides all load latency for integer cycle counts. -/
def stallFreeDepth (L c : ℕ) : ℕ := 1 + passes L c

/-- Exact depth threshold, equivalently zero stall in the cycle-time formula. -/
theorem zero_stall_threshold (L : ℕ) {c d : ℕ} (hc : 0 < c) (hd : 0 < d) :
    (stallFreeDepth L c ≤ d ↔ L ≤ (d - 1) * c) ∧
    (cycleTime L c d = c ↔ stallFreeDepth L c ≤ d) := by
  have h : stallFreeDepth L c ≤ d ↔ L ≤ (d - 1) * c := by
    rw [← passes_le_iff _ _ _ hc, stallFreeDepth]
    omega
  refine ⟨h, ?_⟩
  rw [cycleTime, max_eq_left_iff, div_le_iff₀ (by exact_mod_cast hd), h]
  have hcast : ((d - 1 : ℕ) : ℝ) = d - 1 := by rw [Nat.cast_sub hd, Nat.cast_one]
  rw [← Nat.cast_le (α := ℝ), Nat.cast_mul, hcast]
  constructor <;> intro H <;> linarith

/-- Resident CTAs for a fixed SRAM allocation and architectural cap. -/
def residency (H base stage cap d : ℕ) : ℕ := min cap (H / (base + d * stage))

/-- SRAM and architectural limits must both accommodate the requested number of CTAs. -/
theorem residency_iff (H base stage cap d j : ℕ) (hb : 0 < base + d * stage) :
    j ≤ residency H base stage cap d ↔ j ≤ cap ∧ j * (base + d * stage) ≤ H := by
  rw [residency, le_min_iff, Nat.le_div_iff_mul_le hb]

/-- Deepest depth for `j` residents, clipped at the first stall-free depth. -/
def candidateDepth (H base stage L c j : ℕ) : ℕ :=
  min ((H / j - base) / stage) (stallFreeDepth L c)

/-- Aggregate rate when resident CTAs have independent compute resources. -/
def independentRate (H base stage cap L c d : ℕ) : ℝ :=
  residency H base stage cap d / cycleTime L c d

/-- Aggregate rate when all resident CTAs share a single MMA resource. -/
def sharedRate (H base stage cap L c d : ℕ) : ℝ :=
  min (1 / (c : ℝ)) ((residency H base stage cap d : ℝ) * d / ((L : ℝ) + c))

private theorem depth_fits {H base stage j d : ℕ} (hj : 0 < j) (hs : 0 < stage)
    (hd : 0 < d) :
    d ≤ (H / j - base) / stage ↔ j * (base + d * stage) ≤ H := by
  rw [Nat.le_div_iff_mul_le hs, Nat.mul_comm j, ← Nat.le_div_iff_mul_le hj]
  have h := Nat.mul_pos hd hs
  omega

/-- Maximizing over the feasible resident counts attains the global maximum over all positive
depths, including depths where occupancy is zero. Feasibility means one CTA fits at depth one. -/
theorem finite_pipeline_optimizer (H base stage cap L c : ℕ)
    (hs : 0 < stage) (hc : 0 < c) (hcap : 0 < cap) (hfit : base + stage ≤ H) :
    let depth := candidateDepth H base stage L c
    let rate := independentRate H base stage cap L c
    ∃ j ∈ Icc 1 cap, j * (base + stage) ≤ H ∧ 0 < depth j ∧
      ∀ d : ℕ, 0 < d → rate d ≤ rate (depth j) := by
  intro depth rate
  let J := (Icc 1 cap).filter (fun j => j * (base + stage) ≤ H)
  have hJ : 1 ∈ J := mem_filter.mpr ⟨mem_Icc.mpr ⟨le_rfl, hcap⟩, by simpa⟩
  obtain ⟨best, hbest, hmax⟩ := J.exists_max_image (fun j => rate (depth j)) ⟨1, hJ⟩
  have star : 0 < stallFreeDepth L c := by simp [stallFreeDepth]
  have depthPos {j : ℕ} (hj : j ∈ J) : 0 < depth j := by
    obtain ⟨hmem, hbytes⟩ := mem_filter.mp hj
    apply lt_min _ star
    exact (depth_fits (mem_Icc.mp hmem).1 hs (by decide : 0 < 1)).2 (by simpa using hbytes)
  have hbest' := mem_filter.mp hbest
  refine ⟨best, hbest'.1, hbest'.2, depthPos hbest, ?_⟩
  intro d hd
  let j := residency H base stage cap d
  have hpos (n : ℕ) : 0 < cycleTime L c n :=
    (show 0 < (c : ℝ) by exact_mod_cast hc).trans_le (le_max_left ..)
  change (j : ℝ) / cycleTime L c d ≤ _
  by_cases hj : 0 < j
  · have hb : 0 < base + d * stage := by positivity
    obtain ⟨hjcap, hbytes⟩ := (residency_iff H base stage cap d j hb).1 le_rfl
    have hjJ : j ∈ J := mem_filter.mpr ⟨mem_Icc.mpr ⟨hj, hjcap⟩, (Nat.mul_le_mul_left j
      (Nat.add_le_add_left (Nat.le_mul_of_pos_left stage hd) base)).trans hbytes⟩
    have hu := (depth_fits hj hs hd).2 hbytes
    have hdj := depthPos hjJ
    have hres : j ≤ residency H base stage cap (depth j) :=
      (residency_iff _ _ _ _ _ _ (by positivity)).2
        ⟨hjcap, (depth_fits hj hs hdj).1 (min_le_left ..)⟩
    apply le_trans _ (hmax j hjJ)
    change (j : ℝ) / cycleTime L c d ≤ (residency H base stage cap (depth j) : ℝ) / _
    apply div_le_div₀ (by positivity) (by exact_mod_cast hres) (hpos _) _
    by_cases h : stallFreeDepth L c ≤ (H / j - base) / stage
    · have he : depth j = stallFreeDepth L c := min_eq_right h
      rw [he, (zero_stall_threshold L hc star).2.mpr le_rfl]
      exact le_max_left ..
    · have he : depth j = (H / j - base) / stage := min_eq_left (le_of_not_ge h)
      apply max_le_max_left
      apply div_le_div_of_nonneg_left (by positivity) (by exact_mod_cast hd)
      exact_mod_cast he.symm ▸ hu
  · rw [show j = 0 by omega, Nat.cast_zero, zero_div]
    change 0 ≤ (residency H base stage cap (depth best) : ℝ) / _
    exact div_nonneg (by positivity) (hpos _).le

/-- Depth four halves residency. Independent throughput drops while the shared MMA stays saturated. -/
theorem occupancy_cliff :
    residency 100 0 16 2 3 = 2 ∧ residency 100 0 16 2 4 = 1 ∧
    independentRate 100 0 16 2 9 4 3 = 6 / 13 ∧ independentRate 100 0 16 2 9 4 4 = 1 / 4 ∧
    (1 / 4 : ℝ) < 6 / 13 ∧ sharedRate 100 0 16 2 9 4 3 = 1 / 4 ∧
    sharedRate 100 0 16 2 9 4 4 = 1 / 4 := by
  norm_num [residency, independentRate, cycleTime, sharedRate]

end

/-! ## The 24-cell and the parity decoder -/

/-- Definite integral by antiderivative for integrands with a global real primitive.
Only polynomial integrands occur below. -/
noncomputable def primitiveIntegral (f : ℝ → ℝ) (a b : ℝ) : ℝ :=
  let F := Classical.epsilon (fun F : ℝ → ℝ => ∀ x, HasDerivAt F (f x) x)
  F b - F a

private theorem integrate_primitive {f F : ℝ → ℝ} (hF : ∀ x, HasDerivAt F (f x) x)
    (a b : ℝ) : primitiveIntegral f a b = F b - F a := by
  let G := Classical.epsilon (fun G : ℝ → ℝ => ∀ x, HasDerivAt G (f x) x)
  have hG : ∀ x, HasDerivAt G (f x) x :=
    Classical.epsilon_spec (p := fun G : ℝ → ℝ => ∀ x, HasDerivAt G (f x) x) ⟨F, hF⟩
  have h (x : ℝ) : HasDerivAt (G - F) 0 x := by simpa using (hG x).sub (hF x)
  have he := is_const_of_deriv_eq_zero (fun x => (h x).differentiableAt) (fun x => (h x).deriv) b a
  change G b - F b = G a - F a at he
  change G b - G a = F b - F a
  linarith

private theorem power_deriv {f : ℝ → ℝ} {x t : ℝ} (h : HasDerivAt f t x) (n : ℕ) :
    HasDerivAt (fun y => f y ^ (n + 1)) (((n : ℝ) + 1) * f x ^ n * t) x := by
  induction n with
  | zero => simpa using h
  | succ n ih =>
    convert! ih.mul h using 1
    simp only [Nat.cast_succ, pow_succ]
    ring

/-- The largest absolute coordinate is `a`. Each of the other three ranges from zero
to `min a (1-a)`. Summing their slice volumes over the 64 sectors gives volume two. -/
theorem cell_volume :
    64 * (primitiveIntegral (fun a => a ^ 3) 0 (1 / 2) +
      primitiveIntegral (fun a => (1 - a) ^ 3) (1 / 2) 1) = 2 := by
  have left (a : ℝ) : HasDerivAt (fun x : ℝ => x ^ 4 / 4) (a ^ 3) a := by
    convert! (power_deriv (hasDerivAt_id a) 3).div_const 4 using 1
    norm_num
  have right (a : ℝ) : HasDerivAt (fun x : ℝ => (1 - x) ^ 4 / (-4)) ((1 - a) ^ 3) a := by
    convert! (power_deriv ((hasDerivAt_const a (1 : ℝ)).sub (hasDerivAt_id a)) 3).div_const
      (-4) using 1
    norm_num
  rw [integrate_primitive left, integrate_primitive right]
  norm_num

/-- In a slice of width `u` the largest coordinate contributes `a²u³`. The other three
contribute `u⁵` together. The exact integral of their sum is the radial second moment. -/
theorem cell_second_moment :
    64 * (primitiveIntegral (fun a => a ^ 2 * a ^ 3 + a ^ 5) 0 (1 / 2) +
      primitiveIntegral (fun a => a ^ 2 * (1 - a) ^ 3 + (1 - a) ^ 5) (1 / 2) 1) = 13 / 15 := by
  have left (a : ℝ) : HasDerivAt (fun x : ℝ => x ^ 6 / 3) (a ^ 2 * a ^ 3 + a ^ 5) a := by
    convert! (power_deriv (hasDerivAt_id a) 5).div_const 3 using 1
    norm_num
    ring
  let u := fun x : ℝ => 1 - x
  have right (a : ℝ) : HasDerivAt
      (fun x => u x ^ 4 / (-4) + 2 / 5 * u x ^ 5 - u x ^ 6 / 3)
      (a ^ 2 * (1 - a) ^ 3 + (1 - a) ^ 5) a := by
    have hu : HasDerivAt u (-1) a := by
      convert! (hasDerivAt_const a (1 : ℝ)).sub (hasDerivAt_id a) using 1
      norm_num
    convert! (((power_deriv hu 3).div_const (-4)).add ((power_deriv hu 4).const_mul
      (2 / 5))).sub ((power_deriv hu 5).div_const 3) using 1
    dsimp [u]
    ring
  rw [integrate_primitive left, integrate_primitive right]
  norm_num [u]

/-- Four-dimensional volume normalization of the evaluated sector integrals. -/
theorem cell_normalized_moment :
    let V := 64 * (primitiveIntegral (fun a => a ^ 3) 0 (1 / 2) +
      primitiveIntegral (fun a => (1 - a) ^ 3) (1 / 2) 1)
    let I := 64 * (primitiveIntegral (fun a => a ^ 2 * a ^ 3 + a ^ 5) 0 (1 / 2) +
      primitiveIntegral (fun a => a ^ 2 * (1 - a) ^ 3 + (1 - a) ^ 5) (1 / 2) 1)
    I / (4 * V * Real.sqrt V) = (13 / 15) / (4 * 2 * Real.sqrt 2) ∧
      I / (4 * V * Real.sqrt V) = 13 / (120 * Real.sqrt 2) := by
  dsimp only
  rw [cell_volume, cell_second_moment]
  constructor
  · rfl
  · ring

private theorem radical_bounds :
    (1414 / 1000 : ℝ) < √2 ∧ √2 < 1415 / 1000 ∧
    (1732 / 1000 : ℝ) < √3 ∧ √3 < 1733 / 1000 := by
  refine ⟨Real.lt_sqrt_of_sq_lt ?_, (Real.sqrt_lt' (by norm_num)).2 ?_,
    Real.lt_sqrt_of_sq_lt ?_, (Real.sqrt_lt' (by norm_num)).2 ?_⟩ <;> norm_num

/-- Strict ordering of the E₈, D₄, A₂ and cubic normalized second moments. -/
theorem lattice_moment_order :
    (929 / 12960 : ℝ) < 13 / (120 * √2) ∧
    13 / (120 * √2) < 5 / (36 * √3) ∧ 5 / (36 * √3) < 1 / 12 := by
  obtain ⟨hl₂, hu₂, hl₃, hu₃⟩ := radical_bounds
  repeat' constructor
  all_goals
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    linarith

/-- Relative high-rate MSE reductions measured against the cubic baseline. -/
theorem lattice_mse_reductions :
    1 - (929 / 12960 : ℝ) / (1 / 12) = 151 / 1080 ∧
    8 / 100 < 1 - (13 / (120 * √2)) / (1 / 12) ∧
    37 / 1000 < 1 - (5 / (36 * √3)) / (1 / 12) := by
  obtain ⟨hl₂, _, hl₃, _⟩ := radical_bounds
  refine ⟨by norm_num, ?_, ?_⟩
  all_goals
    rw [lt_sub_iff_add_lt, ← lt_sub_iff_add_lt', div_lt_iff₀ (by norm_num),
      div_lt_iff₀ (by positivity)]
    linarith

/-- Signed unit correction toward the input, breaking a zero-residual tie upward. -/
noncomputable def flipStep (r : ℝ) : ℤ := if 0 ≤ r then 1 else -1

/-- Increment in squared distance when moving the rounded coordinate by an integer. -/
def distanceChange (r : ℝ) (z : ℤ) : ℝ := (r - z) ^ 2 - r ^ 2

/-- Exact toward and away costs, including the nonnegative cost at a rounding tie. -/
theorem parity_flip_cost {r : ℝ} (hr : |r| ≤ 1 / 2) :
    distanceChange r (flipStep r) = 1 - 2 * |r| ∧ 0 ≤ distanceChange r (flipStep r) ∧
    distanceChange r (-(flipStep r)) = 1 + 2 * |r| := by
  by_cases h : 0 ≤ r
  · rw [abs_of_nonneg h] at *
    simp [distanceChange, flipStep, h]
    refine ⟨?_, ?_, ?_⟩ <;> nlinarith
  · rw [abs_of_neg (lt_of_not_ge h)] at *
    simp [distanceChange, flipStep, h]
    refine ⟨?_, ?_, ?_⟩ <;> nlinarith

/-- A largest absolute residual minimizes the unit correction. Strict improvement
over another toward flip or an away flip has the exact tie conditions below. -/
theorem optimal_single_flip {n : ℕ} (r : Fin n → ℝ) (hr : ∀ i, |r i| ≤ 1 / 2)
    (best : Fin n) (hm : ∀ i, |r i| ≤ |r best|) (i : Fin n) :
    let cost := distanceChange (r best) (flipStep (r best))
    cost ≤ distanceChange (r i) (flipStep (r i)) ∧
    (cost < distanceChange (r i) (flipStep (r i)) ↔ |r i| < |r best|) ∧
    cost ≤ distanceChange (r i) (-(flipStep (r i))) ∧
    (cost < distanceChange (r i) (-(flipStep (r i))) ↔ 0 < |r best|) := by
  dsimp only
  rw [(parity_flip_cost (hr best)).1, (parity_flip_cost (hr i)).1, (parity_flip_cost (hr i)).2.2]
  have := hm i
  have := abs_nonneg (r i)
  constructor
  · linarith
  constructor
  · constructor <;> intro h <;> linarith
  constructor
  · linarith
  · constructor <;> intro h <;> linarith

private theorem nonzero_displacement {r : ℝ} (hr : |r| ≤ 1 / 2) {z : ℤ} (hz : z ≠ 0) :
    1 - 2 * |r| ≤ distanceChange r z := by
  have h₁ : 1 ≤ |(z : ℝ)| := by exact_mod_cast Int.one_le_abs hz
  have h₂ := le_abs_self (r * z)
  rw [abs_mul] at h₂
  have h₃ := mul_nonneg (sub_nonneg.mpr h₁) (show 0 ≤ |(z : ℝ)| + 1 - 2 * |r| by linarith)
  unfold distanceChange
  nlinarith only [h₂, h₃, sq_abs (z : ℝ)]

/-- Relative to an odd-sum rounded vector, the even-sum lattice consists exactly of odd-sum
integer displacements. The chosen unit correction attains the minimum over this whole coset. -/
theorem nearest_parity_correction {n : ℕ} (r : Fin n → ℝ) (hr : ∀ i, |r i| ≤ 1 / 2)
    (best : Fin n) (hm : ∀ i, |r i| ≤ |r best|) :
    let step := fun i : Fin n => if i = best then flipStep (r best) else 0
    Odd (∑ i, step i) ∧
    ∀ z : Fin n → ℤ, Odd (∑ i, z i) → ∑ i, (r i - step i) ^ 2 ≤ ∑ i, (r i - z i) ^ 2 := by
  intro step
  constructor
  · simp [step, flipStep]
    split <;> decide
  · intro z hz
    obtain ⟨j, hj⟩ : ∃ j, z j ≠ 0 := by
      by_contra! he
      simp [he] at hz
    have hn (i : Fin n) : 0 ≤ distanceChange (r i) (z i) := by
      by_cases h : z i = 0
      · simp [distanceChange, h]
      · exact (by linarith [hr i] : 0 ≤ 1 - 2 * |r i|).trans (nonzero_displacement (hr i) h)
    have lower := (nonzero_displacement (hr j) hj).trans
      (single_le_sum (s := univ) (fun i _ => hn i) (mem_univ j))
    have hstep : (∑ i, distanceChange (r i) (step i)) = distanceChange (r best) (flipStep (r best)) := by
      rw [sum_eq_single best]
      · simp [step]
      · intro i _ h
        simp [step, h, distanceChange]
      · simp
    rw [(parity_flip_cost (hr best)).1] at hstep
    simp only [distanceChange, sum_sub_distrib] at hstep lower
    linarith [hm j]

/-! ## Sign-paired lookup tables -/

/-- Number of representatives after pairing a Cartesian group code with its sign reversal. -/
def tableEntries (g b : ℕ) : ℕ := 2 ^ (g * b - 1)

/-- In a complement-ordered symmetric alphabet, sign reversal complements every code bit.
The smaller member of each pair is exactly a code in the lower half of the range. -/
theorem sign_paired_table (g b : ℕ) (hg : 0 < g) (hb : 0 < b) :
    let codes := (2 ^ b) ^ g
    let reps := (range codes).filter (fun x => x < codes - 1 - x)
    reps = range (tableEntries g b) ∧ reps.card = tableEntries g b ∧
    ∀ x < codes, (x < tableEntries g b ↔ tableEntries g b ≤ codes - 1 - x) ∧
      codes - 1 - (codes - 1 - x) = x := by
  intro codes reps
  have hbits := Nat.mul_pos hg hb
  have hsize : codes = tableEntries g b * 2 := by
    dsimp [codes, tableEntries]
    rw [← pow_mul, Nat.mul_comm b, ← pow_succ, Nat.sub_add_cancel hbits]
  have he : reps = range (tableEntries g b) := by
    ext x
    simp only [reps, mem_filter, mem_range, hsize]
    omega
  refine ⟨he, he ▸ card_range _, ?_⟩
  intro x hx
  rw [hsize] at *
  omega

/-- Operation break-even at arbitrary prices, and simultaneous SRAM capacity for replicated
live tables. The second equivalence counts how many full tables fit after the base allocation. -/
theorem lut_break_even (g : ℕ) (hg : 0 < g) (p u f N : ℚ)
    (H base replicas live bytes E : ℕ) (hsize : 0 < replicas * bytes * E) :
    ((p + N * u) / g < N * f ↔ p < N * (g * f - u)) ∧
    (base + replicas * live * bytes * E ≤ H ↔
      base ≤ H ∧ live ≤ (H - base) / (replicas * bytes * E)) := by
  constructor
  · rw [div_lt_iff₀ (by exact_mod_cast hg)]
    constructor <;> intro h <;> linarith
  · rw [Nat.le_div_iff_mul_le hsize,
      show replicas * live * bytes * E = live * (replicas * bytes * E) by ring]
    omega

/-- With unit build cost per entry, unit use cost and unit scalar FMA cost, strict break-even
occurs at the successor of a floor quotient. The per-coordinate prices use rational division. -/
theorem unit_lut_threshold (E N : ℕ) {g : ℕ} (hg : 1 < g) :
    ((E : ℚ) + N) / g < N ↔ E / (g - 1) + 1 ≤ N := by
  rw [div_lt_iff₀ (by exact_mod_cast (show 0 < g by omega)), Nat.succ_le_iff,
    Nat.div_lt_iff_lt_mul (by omega)]
  have h₁ : ((g - 1 : ℕ) : ℚ) = g - 1 := by rw [Nat.cast_sub (by omega), Nat.cast_one]
  rw [← Nat.cast_lt (α := ℚ), Nat.cast_mul, h₁]
  constructor <;> intro h <;> linarith

/-- Exact FP16 footprints and first winning row counts. The two-bit example includes the
first winning ledger and a separately charged add. Each binary bit plane uses the same table. -/
theorem lut_break_even_table :
    tableEntries 4 2 = 128 ∧ 2 * tableEntries 4 2 = 256 ∧
    (∀ N : ℕ, tableEntries 4 2 + N < 4 * N ↔ 43 ≤ N) ∧
    tableEntries 4 2 + 43 = 171 ∧ 171 < (172 : ℕ) ∧ 4 * 43 = (172 : ℕ) ∧
    (∀ N : ℕ, tableEntries 4 2 + 2 * N < 4 * N ↔ 65 ≤ N) ∧
    tableEntries 4 4 = 32768 ∧ 2 * tableEntries 4 4 = 65536 ∧
    (∀ N : ℕ, tableEntries 4 4 + N < 4 * N ↔ 10923 ≤ N) ∧
    tableEntries 2 4 = 128 ∧ 2 * tableEntries 2 4 = 256 ∧
    (∀ N : ℕ, tableEntries 2 4 + N < 2 * N ↔ 129 ≤ N) ∧
    (∀ g : ℕ, tableEntries g 1 = 2 ^ (g - 1)) ∧
    tableEntries 4 1 = 8 ∧ 2 * tableEntries 4 1 = 16 := by
  norm_num [tableEntries]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> intro N <;> omega

end MLResearch.StreamKPipelineAndLatticeLUT
