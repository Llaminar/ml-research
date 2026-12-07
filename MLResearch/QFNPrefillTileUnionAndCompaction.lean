/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.KVMTPCrossRowUnionAndPrefill
import MLResearch.QSAExactIEEEUnderflowAndAbsorption

/-! # Incidence, arithmetic order and rooflines for prefill query tiles -/

namespace MLResearch.QFNPrefillTileUnionAndCompaction

open Finset
open KVMTPCrossRowUnionAndPrefill
open QSAExactIEEEUnderflowAndAbsorption (roundF16Subnormal exp_roundF16_zero_cutoffs)

variable {M : ℕ}

/-- Rows that consume a given physical pool. -/
def active (sel : Fin M → Finset ℕ) (p : ℕ) : Finset (Fin M) :=
  univ.filter fun r => p ∈ sel r

/-- An individual row fits in the union and every union member has a source row. -/
theorem union_bounds (sel : Fin M → Finset ℕ) (K : ℕ) (h : ∀ r, (sel r).card = K)
    (r : Fin M) : K ≤ (unionPools sel).card ∧ (unionPools sel).card ≤ M*K := by
  constructor
  · rw [← h r]
    exact card_le_card (subset_biUnion_of_mem sel (mem_univ r))
  · simpa [h] using mtp_union_card_le sel

/-- Double-count the actual row-pool incidences. -/
theorem active_evaluations (sel : Fin M → Finset ℕ) (K : ℕ) (h : ∀ r, (sel r).card = K) :
    (∑ p ∈ unionPools sel, (active sel p).card) = M*K := by
  simp only [active, card_filter]
  rw [sum_comm]
  have row (r : Fin M) : (unionPools sel).filter (fun p => p ∈ sel r) = sel r := by
    ext p
    exact ⟨fun hp => (mem_filter.mp hp).2, fun hp => mem_filter.mpr
      ⟨mem_biUnion.mpr ⟨r, mem_univ r, hp⟩, hp⟩⟩
  simp only [← card_filter, row, h, sum_const, card_univ, Fintype.card_fin, smul_eq_mul]

/-- Per-tile fetch reuse and mean row-mask population coincide. -/
theorem reuse_mean (sel : Fin M → Finset ℕ) (K : ℕ) (h : ∀ r, (sel r).card = K) :
    ((∑ p ∈ unionPools sel, (active sel p).card : ℕ) : ℚ)/(unionPools sel).card =
      (M:ℚ)*K/(unionPools sel).card := by rw [active_evaluations sel K h]; norm_cast

/-- Fraction of the dense M-by-U rectangle occupied by active row-pool pairs. -/
theorem active_density (m k u : ℚ) (hm : 0 < m) (hu : 0 < u) :
    m*k/(m*u) = k/u := by field_simp

/-- Reciprocal density is dense-masked work relative to the independent rows. -/
theorem dense_blowup (m k u : ℚ) (hm : 0 < m) (hk : 0 < k) (hu : 0 < u) :
    (m*u)/(m*k) = u/k ∧ u/k = m/(m*k/u) := by constructor <;> field_simp

/-- Aggregate reuse applied to the published, rounded L3 mean union sizes.
The extractor separately publishes the arithmetic mean of the individual reuse ratios. -/
theorem union_calibration :
    (4*512/(8782/10):ℚ) = 10240/4391 ∧ (8*512/(11599/10):ℚ) = 40960/11599 ∧
    (16*512/(15364/10):ℚ) = 20480/3841 ∧ (32*512/(19538/10):ℚ) = 81920/9769 := by norm_num

/-- Shared dispatch handles the high-popcount pools. -/
def core (sel : Fin M → Finset ℕ) (t : ℕ) :=
  (unionPools sel).filter fun p => t ≤ (active sel p).card

/-- Low-popcount pools go to the residual dispatch. -/
def tail (sel : Fin M → Finset ℕ) (t : ℕ) :=
  (unionPools sel).filter fun p => ¬ t ≤ (active sel p).card

/-- Every pool has a unique destination. -/
theorem core_tail_partition (sel : Fin M → Finset ℕ) (t : ℕ) :
    Disjoint (core sel t) (tail sel t) ∧ core sel t ∪ tail sel t = unionPools sel :=
  ⟨disjoint_filter_filter_not .., filter_union_filter_not_eq ..⟩

/-- Core and residual dispatches together perform exactly the reference MAC work. -/
theorem core_tail_evaluations (sel : Fin M → Finset ℕ) (t K : ℕ) (h : ∀ r, (sel r).card = K) :
    (∑ p ∈ core sel t, (active sel p).card) + (∑ p ∈ tail sel t, (active sel p).card) = M*K :=
  (sum_filter_add_sum_filter_not ..).trans (active_evaluations sel K h)

/-- One physical fetch per visited pool gives the reciprocal-reuse byte ratio. -/
theorem fetch_fraction (sel : Fin M → Finset ℕ) (K : ℕ) (b : ℚ) (hb : 0 < b)
    (hm : 0 < M) (hk : 0 < K) (hu : 0 < (unionPools sel).card) :
    (unionOrder sel).length*b/(M*K*b) = 1/((M:ℚ)*K/(unionPools sel).card) := by
  simp only [unionOrder, length_sort]
  field_simp

/-- Each core pool saves its repeated reads, at one descriptor/scatter charge.
Tail pools cost one independent read per active row. -/
theorem threshold_break_even (sel : Fin M → Finset ℕ) (t : ℕ) (b : ℚ) (d : ℕ → ℚ) :
    (∑ p ∈ core sel t, (b+d p)) + (∑ p ∈ tail sel t, (active sel p).card*b) <
      (∑ p ∈ unionPools sel, (active sel p).card*b) ↔
    (∑ p ∈ core sel t, d p) < ∑ p ∈ core sel t, (((active sel p).card:ℚ)-1)*b := by
  have hs := sum_filter_add_sum_filter_not (unionPools sel)
    (fun p => t ≤ (active sel p).card) (fun p => ((active sel p).card:ℚ)*b)
  change (∑ p ∈ core sel t, _) + (∑ p ∈ tail sel t, _) = _ at hs
  simp_rw [sub_mul, one_mul]
  rw [← hs, sum_add_distrib, sum_sub_distrib]
  constructor <;> intro h <;> linarith

/-- At threshold two, all direct-stream pools are singletons. -/
theorem singleton_tail (sel : Fin M → Finset ℕ) (p : ℕ) :
    p ∈ tail sel 2 ↔ p ∈ unionPools sel ∧ (active sel p).card = 1 := by
  constructor
  · intro hp
    obtain ⟨hu, ht⟩ := mem_filter.mp hp
    obtain ⟨r, _, hr⟩ := mem_biUnion.mp hu
    have hn : (active sel p).Nonempty := ⟨r, mem_filter.mpr ⟨mem_univ _, hr⟩⟩
    have := card_pos.mpr hn
    exact ⟨hu, by omega⟩
  · rintro ⟨hu,h⟩
    exact mem_filter.mpr ⟨hu, by omega⟩

/-- For a single pool the exact dispatch budget is the avoided duplicate payload. -/
theorem share_if_profitable (m bytes dispatch : ℚ) :
    bytes+dispatch < m*bytes ↔ dispatch < (m-1)*bytes := by
  rw [sub_mul, one_mul]; constructor <;> intro h <;> linarith

/-- Every local 16-pool group can be gathered in reference order. -/
theorem row_microtile (sel : Fin M → Finset ℕ) (r : Fin M) (tile : ℕ) :
    (((unionOrder sel).filter (memMask sel · r)).drop (16*tile)).take 16 =
      (((sel r).sort (· ≤ ·)).drop (16*tile)).take 16 := by rw [unionOrder_filter_eq_rowOrder]

/-- Increment the local ordinal only on a row's active visits. -/
def ordinalStep {σ κ : Type*} (consume : ℕ → ℕ → σ → κ → σ) (st : ℕ × σ) (v : κ) : ℕ × σ :=
  (st.1+1, consume (st.1/16) (st.1%16) st.2 v)

/-- Scatter a single shared load only to the row IDs in the compacted mask. -/
def scatter {σ : Type*} (rows : List (Fin M)) (base : Fin M → σ) (update : Fin M → σ) :
    Fin M → σ :=
  rows.foldl (fun st r => Function.update st r (update r)) base

private theorem scatter_at {σ : Type*} (rows : List (Fin M)) (base update : Fin M → σ)
    (r : Fin M) : scatter rows base update r = if r ∈ rows then update r else base r := by
  induction rows generalizing base with
  | nil => simp [scatter]
  | cons i rows ih =>
    change scatter rows (Function.update base i (update i)) update r = _
    rw [ih]
    by_cases hr : r ∈ rows <;> by_cases hi : r = i <;> simp_all [Function.update]

/-- Each physical pool is visited once, with one update per compacted row ID. -/
def compactFold {σ κ : Type*} (sel : Fin M → Finset ℕ) (initial : Fin M → σ)
    (step : Fin M → σ → κ → σ) (fetch : ℕ → κ) : Fin M → σ :=
  (unionOrder sel).foldl (init := initial) fun st p =>
    let v := fetch p
    scatter ((active sel p).sort (· ≤ ·)) st (fun r => step r (st r) v)

/-- Arbitrary deterministic bit-level operations see identical tile and lane ordinals,
including the final partial tile. State can hold local maxima, pending payload and bytes. -/
theorem compact_bits {κ : Type*} (sel : Fin M → Finset ℕ) (r : Fin M) (fetch : ℕ → κ)
    (initial : Fin M → ByteArray) (consume : Fin M → ℕ → ℕ → ByteArray → κ → ByteArray) :
    compactFold sel (fun i => (0, initial i)) (fun i => ordinalStep (consume i)) fetch r =
      (((sel r).sort (· ≤ ·)).map fetch).foldl (ordinalStep (consume r)) (0, initial r) := by
  have parity (st : Fin M → ℕ × ByteArray) (step : Fin M → ℕ × ByteArray → κ → ℕ × ByteArray) :
      compactFold sel st step fetch = maskedUnionFold sel st step fetch := by
    unfold compactFold maskedUnionFold
    congr 1
    funext before p i
    simp [scatter_at, active, memMask]
  rw [parity]
  exact mtp_union_fold_exact ..

/-- Four tokens per pool send each token to the same local 64-token tile. -/
theorem token_tile (p lane : ℕ) (hl : lane < 4) : (4*p+lane)/64 = p/16 := by omega

/-- One preceding foreign pool moves a row's sixteenth pool across a tile boundary.
A score of one at that pool and zeros at the earlier pools changes the first tile maximum. -/
theorem ordinal_shift :
    (15/16:ℕ) = 0 ∧ (16/16:ℕ) = 1 ∧
    ((range 16).image (fun j => if j = 15 then 1 else 0)).max' (by simp) = 1 ∧
    ((range 15).image (fun j => if j = 15 then 1 else 0)).max' (by simp) = 0 := by decide

/-- Exact arithmetic permits a different common max for the same masked row. -/
theorem masked_softmax (a : Finset ℕ) (s v : ℕ → ℝ) (row shared : ℝ) :
    (∑ i ∈ a, Real.exp (s i-shared)*v i)/(∑ i ∈ a, Real.exp (s i-shared)) =
      (∑ i ∈ a, Real.exp (s i-row)*v i)/(∑ i ∈ a, Real.exp (s i-row)) := by
  have shift (i : ℕ) : Real.exp (s i-shared) = Real.exp (row-shared)*Real.exp (s i-row) := by
    rw [← Real.exp_add]; congr 1; ring
  simp_rw [shift, mul_assoc]
  rw [← mul_sum, ← mul_sum]
  exact mul_div_mul_left _ _ (Real.exp_ne_zero _)

/-- The real scale cancels but a cold binary16 weight enters the zero rounding cell
under a higher max. The row-local unit weight is exactly representable. -/
theorem fp16_shift :
    let shared := 25*Real.log 2
    0 < shared ∧ Real.exp (0-0) = 1 ∧ roundF16Subnormal (Real.exp (0-shared)) = 0 := by
  dsimp only
  refine ⟨by positivity, by simp, (exp_roundF16_zero_cutoffs _).1.mpr (by ring_nf; rfl)⟩

/-- Absolute numerator and denominator perturbations give a conditional output budget. -/
theorem retile_error {n d n' d' a b : ℝ} (hd : 0 < d) (hd' : 0 < d')
    (hn : |n'-n| ≤ a) (he : |d'-d| ≤ b) :
    |n'/d'-n/d| ≤ (a+|n/d| * b)/d' := by
  have h : n'/d'-n/d = ((n'-n)-(n/d)*(d'-d))/d' := by field_simp; ring
  rw [h, abs_div, abs_of_pos hd']
  apply div_le_div_of_nonneg_right _ hd'.le
  exact (abs_sub ..).trans (add_le_add hn (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left he (abs_nonneg _)))

/-- HBM time for one union load pass and unchanged compacted compute plus dispatch. -/
def tileTime (h v extra reuse : ℚ) := max (h/reuse) (v+extra)

/-- Compute-limited baseline bounds the best possible union speedup. -/
theorem valu_bound (h v extra reuse : ℚ) (hv : 0 < v) (hh : h ≤ v) (he : 0 ≤ extra) :
    max h v/tileTime h v extra reuse ≤ 1 := by
  have hle : v ≤ tileTime h v extra reuse := (le_add_of_nonneg_right he).trans (le_max_right ..)
  rw [max_eq_right hh, div_le_one (hv.trans_le hle)]
  exact hle

/-- Positive dispatch overhead strictly regresses a compute-limited baseline. -/
theorem valu_regression (h v extra reuse : ℚ) (hv : 0 < v) (hh : h ≤ v) (he : 0 < extra) :
    max h v/tileTime h v extra reuse < 1 := by
  have hlt : v < tileTime h v extra reuse := (lt_add_of_pos_right _ he).trans_le (le_max_right ..)
  rw [max_eq_right hh, div_lt_one (hv.trans hlt)]
  exact hlt

/-- HBM-bound speedup equals the smaller of reuse and residual compute headroom. -/
theorem hbm_speedup (h v extra reuse : ℚ) (hh : v < h) (hp : 0 < h) (hr : 0 < reuse)
    (hc : 0 < v+extra) : max h v/tileTime h v extra reuse = min reuse (h/(v+extra)) := by
  rw [max_eq_left hh.le, tileTime]
  by_cases hb : h/reuse ≤ v+extra
  · rw [max_eq_right hb, min_eq_right]
    apply (div_le_iff₀ hc).mpr
    simpa [mul_comm] using (div_le_iff₀ hr).mp hb
  · have hb' := le_of_lt (lt_of_not_ge hb)
    rw [max_eq_left hb', min_eq_left]
    · field_simp
    · apply (le_div_iff₀ hc).mpr
      simpa [mul_comm] using (le_div_iff₀ hr).mp hb'

/-- Dense-masked compute alone can exceed the entire HBM-limited baseline. -/
theorem dense_regression (h v mem blowup : ℚ) (hh : v ≤ h) (hd : h < blowup*v) :
    max h v < max mem (blowup*v) := by rw [max_eq_left hh]; exact hd.trans_le (le_max_right ..)

/-- Both bandwidth and dispatch must clear the original HBM time. -/
theorem prefill_crossover (h v extra reuse : ℚ) (hh : 0 < h) (hr : 0 < reuse) :
    tileTime h v extra reuse < h ↔ 1 < reuse ∧ extra < h-v := by
  rw [tileTime, max_lt_iff, div_lt_iff₀ hr]
  constructor <;> rintro ⟨a,b⟩
  · exact ⟨by simpa using (mul_lt_mul_iff_right₀ hh).mp (show h*1 < h*reuse by simpa using a),
      by linarith⟩
  · exact ⟨by nlinarith [mul_pos hh (sub_pos.mpr a)], by linarith⟩

/-- Published per-component times are independently rounded to hundredths of a ms. -/
theorem mi50_totals :
    (2264/100+1995/100:ℚ) = 4259/100 ∧
    |(2264/100+4768/100:ℚ)-7031/100| = 1/100 ∧
    (5579:ℕ) < 5651 ∧ (5579:ℕ) < 6056 ∧
    (6455/10:ℚ) < (12*512*2048*1024)/(1995/100000*10^9) ∧
    (12*512*2048*1024:ℚ)/(1995/100000*10^9) < 6465/10 ∧
    (5395/10:ℚ) < (12*512*2048*2048)/(4768/100000*10^9) ∧
    (12*512*2048*2048:ℚ)/(4768/100000*10^9) < 5405/10 := by norm_num

/-- Reading all shared payloads does not save traffic on disjoint one-use pools. -/
theorem singleton_no_gain (sel : Fin M → Finset ℕ) (K : ℕ) (h : ∀ r, (sel r).card = K)
    (one : ∀ p ∈ unionPools sel, (active sel p).card = 1) : (unionPools sel).card = M*K := by
  have hs := active_evaluations sel K h
  simpa [sum_congr rfl one] using hs

/-- When every row selects the same bank, exactly K distinct loads serve all rows. -/
theorem common_bank (p : Finset ℕ) (r : Fin M) :
    unionPools (fun _ : Fin M => p) = p := by
  ext i
  exact ⟨fun h => (mem_biUnion.mp h).choose_spec.2, fun h => mem_biUnion.mpr ⟨r, mem_univ _, h⟩⟩

/-- Diverting more pools to direct streaming cannot increase the shared core. -/
theorem core_antitone (sel : Fin M → Finset ℕ) (a b : ℕ) (h : a ≤ b) : core sel b ⊆ core sel a := by
  intro p hp
  obtain ⟨hu,hn⟩ := mem_filter.mp hp
  exact mem_filter.mpr ⟨hu,h.trans hn⟩

end MLResearch.QFNPrefillTileUnionAndCompaction
