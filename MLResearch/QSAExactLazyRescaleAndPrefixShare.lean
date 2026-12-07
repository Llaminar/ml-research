/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Exact lazy rescaling and reuse in attention

The online and cascade identities use real arithmetic. The ordered sharing results
quantify over the accumulator and its operations, so they also apply to states
represented by machine words. Traffic is measured in KV bytes, and evaluation
counts charge one QK score and one exponential per evaluated key.
-/

namespace MLResearch.QSAExactLazyRescaleAndPrefixShare

open scoped BigOperators

/-- A tile in stream order with its attained maximum logit. -/
structure AttentionTile where
  /-- Construct a tile from its tokens and a certified maximum. -/
  mk ::
  /-- Logits paired with their scalar value coordinates, in evaluation order. -/
  tokens : List (ℝ × ℝ)
  /-- Largest logit among the tokens. -/
  tileMax : ℝ
  /-- Every token's logit is bounded by the maximum. -/
  le_tileMax : ∀ p ∈ tokens, p.1 ≤ tileMax
  /-- A token attains the maximum, so each tile has positive softmax mass. -/
  max_mem : ∃ v, (tileMax, v) ∈ tokens

/-- Sum of exponential weights measured at anchor `A`. -/
noncomputable def tileSumExp (A : ℝ) (toks : List (ℝ × ℝ)) : ℝ :=
  (toks.map (fun p => Real.exp (p.1 - A))).sum

/-- Sum of weighted values measured at anchor `A`. -/
noncomputable def tileSumExpVal (A : ℝ) (toks : List (ℝ × ℝ)) : ℝ :=
  (toks.map (fun p => Real.exp (p.1 - A) * p.2)).sum

/-- The unshifted, normalized real attention output for one value coordinate. -/
noncomputable def exactRealSoftmax (toks : List (ℝ × ℝ)) : ℝ :=
  (toks.map (fun p => Real.exp p.1 * p.2)).sum / (toks.map (fun p => Real.exp p.1)).sum

/-- The online sums at their current anchor and the number of rescale operations charged. -/
structure LazyState where
  /-- Construct an online state with its running rescale count. -/
  mk ::
  /-- Reference logit used by the running sums. -/
  anchor : ℝ
  /-- Accumulated exponential weight. -/
  denom : ℝ
  /-- Accumulated exponentially weighted value. -/
  numer : ℝ
  /-- Number of rescale operations since the first tile. -/
  rescales : ℕ

/-- Initialize both sums at the first tile's maximum without charging a rescale. -/
noncomputable def lazyInit (t0 : AttentionTile) : LazyState :=
  ⟨t0.tileMax, tileSumExp t0.tileMax t0.tokens, tileSumExpVal t0.tileMax t0.tokens, 0⟩

/-- Keep the old anchor within the slack window, otherwise rescale both old sums once. -/
noncomputable def lazyStep (τ : ℝ) (st : LazyState) (t : AttentionTile) : LazyState :=
  if t.tileMax ≤ st.anchor + τ then
    { st with denom := st.denom + tileSumExp st.anchor t.tokens,
              numer := st.numer + tileSumExpVal st.anchor t.tokens }
  else
    let α := Real.exp (st.anchor - t.tileMax)
    ⟨t.tileMax, α * st.denom + tileSumExp t.tileMax t.tokens,
      α * st.numer + tileSumExpVal t.tileMax t.tokens, st.rescales + 1⟩

/-- Process the tiles from left to right, starting at the first tile's maximum. -/
noncomputable def lazyRun (τ : ℝ) (t0 : AttentionTile) (rest : List AttentionTile) : LazyState :=
  rest.foldl (lazyStep τ) (lazyInit t0)

/-- All processed tokens in their original tile and within-tile order. -/
def processedTokens (t0 : AttentionTile) (rest : List AttentionTile) : List (ℝ × ℝ) :=
  t0.tokens ++ rest.flatMap AttentionTile.tokens

private theorem sums_reanchor (a b : ℝ) (xs : List (ℝ × ℝ)) :
    Real.exp (a - b) * tileSumExp a xs = tileSumExp b xs ∧
    Real.exp (a - b) * tileSumExpVal a xs = tileSumExpVal b xs := by
  have weight (z : ℝ) : Real.exp (a - b) * Real.exp (z - a) = Real.exp (z - b) := by
    rw [← Real.exp_add]
    congr 1
    ring
  induction xs with
  | nil => simp [tileSumExp, tileSumExpVal]
  | cons p xs ih =>
    change _ * (Real.exp (p.1 - a) + tileSumExp a xs) = _ + tileSumExp b xs ∧
      _ * (Real.exp (p.1 - a) * p.2 + tileSumExpVal a xs) = _ + tileSumExpVal b xs
    simp only [mul_add, ← mul_assoc, weight, ih.1, ih.2, and_self]

private theorem normalized_sums (a : ℝ) (xs : List (ℝ × ℝ)) :
    tileSumExpVal a xs / tileSumExp a xs = exactRealSoftmax xs := by
  obtain ⟨hd, hn⟩ := sums_reanchor 0 a xs
  rw [← hd, ← hn, mul_div_mul_left _ _ (Real.exp_ne_zero _)]
  simp [tileSumExpVal, tileSumExp, exactRealSoftmax]

private theorem run_append_tile (τ : ℝ) (t0 : AttentionTile) (rest : List AttentionTile)
    (t : AttentionTile) :
    lazyRun τ t0 (rest ++ [t]) = lazyStep τ (lazyRun τ t0 rest) t := by
  simp [lazyRun, List.foldl_append]

/-- At every tile boundary both accumulators equal the full processed sums at the current anchor. -/
theorem lazyRun_sums (τ : ℝ) (t0 : AttentionTile) (rest : List AttentionTile) :
    let st := lazyRun τ t0 rest
    st.denom = tileSumExp st.anchor (processedTokens t0 rest) ∧
    st.numer = tileSumExpVal st.anchor (processedTokens t0 rest) := by
  induction rest using List.reverseRecOn with
  | nil => simp [lazyRun, lazyInit, processedTokens]
  | append_singleton rest t ih =>
    obtain ⟨hd, hn⟩ := ih
    have happ : processedTokens t0 (rest ++ [t]) = processedTokens t0 rest ++ t.tokens := by
      simp [processedTokens, List.append_assoc]
    rw [run_append_tile, happ]
    obtain ⟨rd, rn⟩ := sums_reanchor (lazyRun τ t0 rest).anchor t.tileMax (processedTokens t0 rest)
    by_cases h : t.tileMax ≤ (lazyRun τ t0 rest).anchor + τ
    · simp [lazyStep, h, hd, hn, tileSumExp, tileSumExpVal]
    · simp only [lazyStep, h, ↓reduceIte, hd, hn, rd, rn]
      simp [tileSumExp, tileSumExpVal]

/-- The first tile contributes at least one strictly positive weight at the final anchor. -/
theorem lazyRun_denom_pos (τ : ℝ) (t0 : AttentionTile) (rest : List AttentionTile) :
    0 < (lazyRun τ t0 rest).denom := by
  rw [(lazyRun_sums τ t0 rest).1]
  apply List.sum_pos
  · intro x hx
    obtain ⟨p, _, rfl⟩ := List.mem_map.mp hx
    exact Real.exp_pos _
  · obtain ⟨v, hv⟩ := t0.max_mem
    have hm : (t0.tileMax, v) ∈ processedTokens t0 rest := List.mem_append_left _ hv
    exact List.ne_nil_of_mem (List.mem_map_of_mem hm)

/-- Any real slack gives exactly the unshifted softmax of every token in the stream. -/
theorem lazyRun_exact_real_softmax (τ : ℝ) (t0 : AttentionTile) (rest : List AttentionTile) :
    (lazyRun τ t0 rest).numer / (lazyRun τ t0 rest).denom =
      exactRealSoftmax (processedTokens t0 rest) := by
  obtain ⟨hd, hn⟩ := lazyRun_sums τ t0 rest
  rw [hn, hd]
  exact normalized_sums _ _

/-- With nonnegative slack, each new token's selected exponent argument and weight
are bounded by the slack and its exponential, respectively. -/
theorem lazyStep_exponent_le_tau (τ : ℝ) (hτ : 0 ≤ τ) (st : LazyState) (t : AttentionTile)
    (p : ℝ × ℝ) (hp : p ∈ t.tokens) :
    let a := (lazyStep τ st t).anchor
    p.1 - a ≤ τ ∧ Real.exp (p.1 - a) ≤ Real.exp τ := by
  have h : p.1 - (lazyStep τ st t).anchor ≤ τ := by
    have hm := t.le_tileMax p hp
    by_cases keep : t.tileMax ≤ st.anchor + τ
    · simp only [lazyStep, keep, ↓reduceIte]
      linarith
    · simp only [lazyStep, keep, ↓reduceIte]
      linarith
  exact ⟨h, Real.exp_le_exp.mpr h⟩

/-- Eight base-two units give weight 256, and eight natural units give weight below
`3 ^ 8`. Both bounds fit under the largest finite binary16 value. -/
theorem fa4_tau_fp16_safe :
    Real.exp (8 * Real.log 2) = 256 ∧ (256 : ℝ) ≤ 65504 ∧
    Real.exp 8 < (3 : ℝ) ^ 8 ∧ Real.exp 8 ≤ 65504 := by
  have hbase : Real.exp (8 * Real.log 2) = 256 := by
    convert Real.exp_nat_mul (Real.log 2) 8 using 1
    norm_num [Real.exp_log]
  have he : Real.exp 1 < 3 :=
    lt_of_le_of_lt (Real.exp_bound' (x := 1) (n := 2) (by norm_num) le_rfl (by decide))
      (by norm_num [Finset.sum_range_succ, Nat.factorial])
  have hnat : Real.exp 8 = (Real.exp 1) ^ 8 := by simp
  have hp : Real.exp 8 < (3 : ℝ) ^ 8 := by
    rw [hnat]
    exact pow_lt_pow_left₀ he (Real.exp_pos _).le (by decide)
  exact ⟨hbase, by norm_num, hp, hp.le.trans (by norm_num)⟩

/-- Maximum tile logit over the first tile and all later tiles. -/
noncomputable def maxTileMax (t0 : AttentionTile) (rest : List AttentionTile) : ℝ :=
  rest.foldl (fun m t => max m t.tileMax) t0.tileMax

private theorem max_append_tile (t0 : AttentionTile) (rest : List AttentionTile) (t : AttentionTile) :
    maxTileMax t0 (rest ++ [t]) = max (maxTileMax t0 rest) t.tileMax := by
  simp [maxTileMax, List.foldl_append]

/-- Each charged step advances the anchor by strictly more than the slack. The anchor
is bounded by the observed maximum, and each later tile incurs at most one charge. -/
theorem lazyRun_rescale_invariant (τ : ℝ) (t0 : AttentionTile) (rest : List AttentionTile) :
    let st := lazyRun τ t0 rest
    t0.tileMax + (st.rescales : ℝ) * τ ≤ st.anchor ∧
    (0 < st.rescales → t0.tileMax + (st.rescales : ℝ) * τ < st.anchor) ∧
    st.rescales ≤ rest.length ∧ st.anchor ≤ maxTileMax t0 rest := by
  induction rest using List.reverseRecOn with
  | nil => simp [lazyRun, lazyInit, maxTileMax]
  | append_singleton rest t ih =>
    obtain ⟨hlo, hstrict, hlen, hmax⟩ := ih
    rw [run_append_tile, max_append_tile]
    by_cases h : t.tileMax ≤ (lazyRun τ t0 rest).anchor + τ
    · simp only [lazyStep, h, ↓reduceIte, List.length_append, List.length_singleton]
      exact ⟨hlo, hstrict, by omega, hmax.trans (le_max_left ..)⟩
    · simp only [lazyStep, h, ↓reduceIte, Nat.cast_add, Nat.cast_one, add_mul, one_mul,
        List.length_append, List.length_singleton]
      have advance := lt_of_not_ge h
      exact ⟨by linarith, fun _ => by linarith, by omega, le_max_right ..⟩

/-- For positive slack the logit span bounds the count times the slack, strictly
when a rescale occurs. Its floor and the number of later tiles jointly bound the count. -/
theorem lazyRun_rescales_le (τ : ℝ) (hτ : 0 < τ) (t0 : AttentionTile) (rest : List AttentionTile) :
    let n := (lazyRun τ t0 rest).rescales
    let W := maxTileMax t0 rest - t0.tileMax
    0 ≤ W ∧ n ≤ rest.length ∧ (n : ℝ) * τ ≤ W ∧ (0 < n → (n : ℝ) * τ < W) ∧
    n ≤ min rest.length ⌊W / τ⌋₊ ∧ (⌊W / τ⌋₊ < rest.length → n < rest.length) := by
  obtain ⟨hlo, hstrict, hlen, hmax⟩ := lazyRun_rescale_invariant τ t0 rest
  let n := (lazyRun τ t0 rest).rescales
  let W := maxTileMax t0 rest - t0.tileMax
  have hspan : (n : ℝ) * τ ≤ W := by dsimp [n, W]; linarith
  have hfloor : n ≤ ⌊W / τ⌋₊ := Nat.le_floor ((le_div_iff₀ hτ).mpr hspan)
  refine ⟨(mul_nonneg (Nat.cast_nonneg n) hτ.le).trans hspan, hlen, hspan, ?_,
    le_min hlen hfloor, fun h => lt_of_le_of_lt hfloor h⟩
  intro h
  have := hstrict h
  linarith

/-- Starting with a globally maximal tile attains the minimum possible rescale count of zero. -/
theorem lazyRun_maxFirst_zero_rescales (τ : ℝ) (hτ : 0 ≤ τ) (t0 : AttentionTile)
    (rest : List AttentionTile) (hfirst : ∀ t ∈ rest, t.tileMax ≤ t0.tileMax) :
    (lazyRun τ t0 rest).rescales = 0 := by
  have hm : maxTileMax t0 rest ≤ t0.tileMax := by
    induction rest using List.reverseRecOn with
    | nil => exact le_rfl
    | append_singleton rest t ih =>
      rw [max_append_tile]
      exact max_le (ih fun u hu => hfirst u (List.mem_append_left _ hu)) (hfirst t (by simp))
  obtain ⟨_, hstrict, _, hmax⟩ := lazyRun_rescale_invariant τ t0 rest
  by_contra! h
  have hs := hstrict (Nat.pos_of_ne_zero h)
  have hz := mul_nonneg (Nat.cast_nonneg (α := ℝ) (lazyRun τ t0 rest).rescales) hτ
  linarith

/-- Tied maxima give a unit exponential and leave the two unscaled additions exactly unchanged. -/
theorem rocm_tie_elision_exact (mOld mTile O PV L D : ℝ) (htie : mOld = mTile) :
    Real.exp (mOld - mTile) = 1 ∧
    Real.exp (mOld - mTile) * O + PV = O + PV ∧
    Real.exp (mOld - mTile) * L + D = L + D := by
  simp [htie]

/-- For a word representation whose tied exponential is one and whose unit multiplication
preserves the accumulator words, elision preserves every output lane and the denominator. -/
theorem rocm_tie_elision_words {Word : Type*} {d : ℕ} (one tiedExp : Word)
    (mul add : Word → Word → Word) (O PV : Fin d → Word) (L D : Word)
    (htie : tiedExp = one) (hO : ∀ j, mul one (O j) = O j) (hL : mul one L = L) :
    (fun j => add (mul tiedExp (O j)) (PV j)) = (fun j => add (O j) (PV j)) ∧
    add (mul tiedExp L) D = add L D := by
  simp [htie, hO, hL]

/-- A single evaluation of the sinking tile weight can feed both updates with
identical results for arbitrary deterministic weight and update operations. For a real
sinking tile the weight function is `fun t => Real.exp (t - M)`. -/
theorem rocm_cached_weight_exact {X W D V : Type*} (weight : X → W) (x : X)
    (updateDenom : W → D) (updateNumer : W → V) :
    (let b := weight x; (updateDenom b, updateNumer b)) =
      (updateDenom (weight x), updateNumer (weight x)) := rfl

/-- Skipping the zero exponential argument and the unit multiplier removes one exponential
and 256 output-lane multiplies on a tie. Computing each distinct sinking-tile argument
once removes one further exponential from the denominator and numerator updates together. -/
theorem rocm_elision_work (mOld mTile t M : ℝ) (htie : mOld = mTile) :
    let tieArgs := [mOld - mTile]
    let lanes := Finset.univ (α := Fin 256)
    let sinkArgs := [t - M, t - M]
    tieArgs.length - (tieArgs.filter (fun x => x ≠ 0)).length = 1 ∧
    lanes.card - (lanes.filter (fun _ => Real.exp (mOld - mTile) ≠ 1)).card = 256 ∧
    sinkArgs.length - sinkArgs.toFinset.card = 1 := by
  simp [htie]

/-! ## Ordered prefix sharing and cascade merge -/

/-- Stream each common token once and apply the branch-specific recurrence to every branch state. -/
def sharedPrefixState {B : ℕ} {σ κ : Type*} (step : Fin B → σ → κ → σ)
    (init : Fin B → σ) (pref : List κ) : Fin B → σ :=
  pref.foldl (fun states token b => step b (states b) token) init

/-- A shared ordered prefix stream followed by each private suffix gives exactly the
independent branch state, including when the state is a floating-point bit pattern. -/
theorem ordered_prefix_share_exact {B : ℕ} {σ κ : Type*} (step : Fin B → σ → κ → σ)
    (init : Fin B → σ) (pref : List κ) (suff : Fin B → List κ) (b : Fin B) :
    (suff b).foldl (step b) (sharedPrefixState step init pref b) =
      (pref ++ suff b).foldl (step b) (init b) := by
  have h : sharedPrefixState step init pref b = pref.foldl (step b) (init b) := by
    induction pref generalizing init with
    | nil => rfl
    | cons t ts ih => exact ih (fun j => step j (init j) t)
  rw [h, List.foldl_append]

/-- Independent KV bytes for `B` branches, a common prefix of `P` bytes, and total suffix bytes `U`. -/
def indepTraffic (B P U : ℕ) : ℕ := B * P + U

/-- KV bytes for a single shared prefix load and all private suffix loads. -/
def sharedTraffic (P U : ℕ) : ℕ := P + U

/-- Sharing saves one prefix load per additional branch, strictly reducing traffic
when at least two branches share a positive number of bytes. -/
theorem ordered_prefix_share_traffic (B P U : ℕ) :
    indepTraffic B P U - sharedTraffic P U = (B - 1) * P ∧
    (2 ≤ B → 0 < P → sharedTraffic P U < indepTraffic B P U) := by
  constructor
  · simp [indepTraffic, sharedTraffic, Nat.sub_mul]
    omega
  · intro hb hp
    have h : 1 * P < B * P := Nat.mul_lt_mul_of_pos_right (by omega) hp
    simpa [indepTraffic, sharedTraffic] using Nat.add_lt_add_right h U

/-- The percentage of independent bytes saved, including private suffix traffic. -/
def trafficSavedPercent (B P U : ℕ) : ℚ :=
  100 * ((indepTraffic B P U - sharedTraffic P U : ℕ) : ℚ) / (indepTraffic B P U : ℚ)

/-- The total saving percentage uses all independent bytes as its denominator. -/
theorem ordered_prefix_share_percentage (B P U : ℕ) :
    trafficSavedPercent B P U = 100 * ((B - 1 : ℕ) : ℚ) * P / ((B : ℚ) * P + U) := by
  rw [trafficSavedPercent, (ordered_prefix_share_traffic B P U).1]
  push_cast [indepTraffic]
  ring

/-- On prefix bytes alone, the exact percentages saved are 50, 75, 87.5, 93.75
and 96.875 for 2, 4, 8, 16 and 32 branches, respectively. -/
theorem ordered_prefix_share_percentages (P : ℕ) (hp : 0 < P) :
    trafficSavedPercent 2 P 0 = 50 ∧ trafficSavedPercent 4 P 0 = 75 ∧
    trafficSavedPercent 8 P 0 = 87.5 ∧ trafficSavedPercent 16 P 0 = 93.75 ∧
    trafficSavedPercent 32 P 0 = 96.875 := by
  have hP : (P : ℚ) ≠ 0 := by exact_mod_cast hp.ne'
  norm_num [ordered_prefix_share_percentage]
  field_simp
  norm_num

/-- Rebasing the two summaries at their common maximum gives the concatenated
denominator, numerator, and normalized unshifted real softmax. -/
theorem cascade_merge_exact_real (mP mS : ℝ) (pref suff : List (ℝ × ℝ)) :
    let m := max mP mS
    let L := Real.exp (mP - m) * tileSumExp mP pref + Real.exp (mS - m) * tileSumExp mS suff
    let O := Real.exp (mP - m) * tileSumExpVal mP pref + Real.exp (mS - m) * tileSumExpVal mS suff
    L = tileSumExp m (pref ++ suff) ∧ O = tileSumExpVal m (pref ++ suff) ∧
      O / L = exactRealSoftmax (pref ++ suff) := by
  let m := max mP mS
  obtain ⟨pd, pn⟩ := sums_reanchor mP m pref
  obtain ⟨sd, sn⟩ := sums_reanchor mS m suff
  have hd : tileSumExp m (pref ++ suff) = tileSumExp m pref + tileSumExp m suff := by
    simp [tileSumExp]
  have hn : tileSumExpVal m (pref ++ suff) = tileSumExpVal m pref + tileSumExpVal m suff := by
    simp [tileSumExpVal]
  dsimp only
  change _ = tileSumExp m _ ∧ _ = tileSumExpVal m _ ∧ _ = _
  rw [pd, pn, sd, sn, ← hd, ← hn]
  exact ⟨rfl, rfl, normalized_sums _ _⟩

/-! ## Exact key-fibre collapsing and ordered score memoization -/

/-- Number of original tokens assigned to representative `c`. -/
def fibreCount {N r : ℕ} (fibre : Fin N → Fin r) (c : Fin r) : ℕ :=
  (Finset.univ.filter (fun i => fibre i = c)).card

/-- Sum of the original scalar values assigned to representative `c`. -/
noncomputable def fibreValSum {N r : ℕ} (fibre : Fin N → Fin r) (val : Fin N → ℝ)
    (c : Fin r) : ℝ := ∑ i ∈ Finset.univ.filter (fun i => fibre i = c), val i

/-- One exponential per representative gives the exact denominator and numerator
after weighting by fibre multiplicity and summed value, respectively. -/
theorem keyFibre_collapse_exact_real {N r : ℕ} {K : Type*} (fibre : Fin N → Fin r)
    (key : Fin N → K) (repKey : Fin r → K) (hkey : ∀ i, key i = repKey (fibre i))
    (val : Fin N → ℝ) (score : K → ℝ) (A : ℝ) :
    (∑ i, Real.exp (score (key i) - A)) =
      ∑ c, (fibreCount fibre c : ℝ) * Real.exp (score (repKey c) - A) ∧
    (∑ i, Real.exp (score (key i) - A) * val i) =
      ∑ c, Real.exp (score (repKey c) - A) * fibreValSum fibre val c := by
  let w (c : Fin r) := Real.exp (score (repKey c) - A)
  simp only [hkey]
  change (∑ i, w (fibre i)) = ∑ c, (fibreCount fibre c : ℝ) * w c ∧
    (∑ i, w (fibre i) * val i) = ∑ c, w c * fibreValSum fibre val c
  constructor
  · simpa [fibreCount] using (Finset.sum_fiberwise' Finset.univ fibre w).symm
  · rw [← Finset.sum_fiberwise Finset.univ fibre (fun i => w (fibre i) * val i)]
    apply Finset.sum_congr rfl
    intro c _
    rw [fibreValSum, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i hi => by rw [(Finset.mem_filter.mp hi).2]

/-- A nonempty fibre's multiplicity can be absorbed into its logit by adding its log-count. -/
theorem keyFibre_shifted_logit {N r : ℕ} (fibre : Fin N → Fin r) (c : Fin r)
    (hc : 0 < fibreCount fibre c) (s A : ℝ) :
    (fibreCount fibre c : ℝ) * Real.exp (s - A) =
      Real.exp ((s + Real.log (fibreCount fibre c)) - A) := by
  have hp : (0 : ℝ) < fibreCount fibre c := by exact_mod_cast hc
  rw [show s + Real.log (fibreCount fibre c) - A = Real.log (fibreCount fibre c) + (s - A) by ring,
    Real.exp_add, Real.exp_log hp]

/-- Cached scores give the same ordered weight sequence and the same sequential PV
fold for any token order, word representation, rounding operation, and initial state.
Taking `score` to include exponentiation and `weight := id` caches the final weights. -/
theorem keyFibre_ordered_memo_exact {N r : ℕ} {K S W σ : Type*} (fibre : Fin N → Fin r)
    (key : Fin N → K) (repKey : Fin r → K) (hkey : ∀ i, key i = repKey (fibre i))
    (score : K → S) (memo : Fin r → S) (hmemo : ∀ c, memo c = score (repKey c))
    (weight : S → W) (order : List (Fin N)) (step : σ → Fin N → W → σ) (init : σ) :
    order.map (fun i => weight (memo (fibre i))) = order.map (fun i => weight (score (key i))) ∧
    order.foldl (fun st i => step st i (weight (memo (fibre i)))) init =
      order.foldl (fun st i => step st i (weight (score (key i)))) init := by
  simp only [hmemo, hkey, and_self]

/-- Evaluating each token or representative once gives counts `N` and `r` for each
of QK and exp. The saved count is positive exactly when there are fewer representatives. -/
theorem keyFibre_eval_savings (N r : ℕ) :
    let direct := (Finset.univ : Finset (Fin N)).card
    let cached := (Finset.univ : Finset (Fin r)).card
    direct = N ∧ cached = r ∧ direct - cached = N - r ∧ (0 < direct - cached ↔ r < N) := by
  simp

/-- Forty representatives for 160 tokens save 120 QK calls and 120 exponential
calls, or exactly 75 percent of each original count. -/
theorem keyFibre_eval_savings_example :
    (160 - 40 : ℕ) = 120 ∧ (100 : ℚ) * (160 - 40) / 160 = 75 := by norm_num

end MLResearch.QSAExactLazyRescaleAndPrefixShare
