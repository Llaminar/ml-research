/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.QFNGQASharedKVAndCalibratedCompression
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Data.Nat.ModEq

/-! # Track 59. Window residency, channel congruences and hybrid selected KV
All bytes refer to one owner. Cache slots and LRU stack distances are idealized.
The attention certificates compare real arithmetic on the same selected ordinals.
-/

namespace MLResearch.QFNLongContextL2SchedulingAndAQ8

open Finset
open scoped InnerProductSpace

/-- Count missed token references, retaining the resident set while space is available.
The overflow policy is a bypass. The residency proof never reaches an overflowing miss. -/
def misses (slots : ℕ) (warm : Finset ℕ) : List ℕ → ℕ
  | [] => 0
  | x :: xs =>
    if x ∈ warm then misses slots warm xs
    else 1 + misses slots (if warm.card < slots then insert x warm else warm) xs

/-- Within capacity every initially absent distinct ID incurs exactly one fill. -/
theorem resident_miss_accounting (slots : ℕ) (xs : List ℕ) (warm : Finset ℕ)
    (fit : (warm ∪ xs.toFinset).card ≤ slots) :
    misses slots warm xs + warm.card = (warm ∪ xs.toFinset).card := by
  induction xs generalizing warm with
  | nil => simp [misses]
  | cons x xs ih =>
    rw [List.toFinset_cons, union_insert] at fit ⊢
    by_cases hx : x ∈ warm
    · have hm : x ∈ warm ∪ xs.toFinset := mem_union_left _ hx
      simpa [misses, hx, insert_eq_of_mem hm] using ih warm (by simpa [hm] using fit)
    · have hsub : insert x warm ⊆ insert x (warm ∪ xs.toFinset) :=
        insert_subset_insert _ subset_union_left
      have hlt : warm.card < slots := by
        have h := (card_le_card hsub).trans fit
        simpa [card_insert_of_notMem hx, Nat.succ_le_iff] using h
      have h := ih (insert x warm) (by simpa only [insert_union] using fit)
      rw [insert_union, card_insert_of_notMem hx] at h
      simp only [misses, ite_eq_right hx, ite_eq_left hlt]
      omega

/-- Byte bound and hit floor for a W-by-K trace. The cold payload ratio is exact. -/
theorem passive_hit_and_reuse (xs : List ℕ) (warm : Finset ℕ) (W K b C : ℕ)
    (len : xs.length = W*K) (hlen : 0 < xs.length) (hb : 0 < b)
    (hw : warm ⊆ xs.toFinset) (fit : xs.toFinset.card*b ≤ C) :
    let u := xs.toFinset.card
    let m := misses (C/b) warm xs
    m*b ≤ u*b ∧ 1 - (u : ℚ)/(W*K) ≤ 1 - (m : ℚ)/(W*K) ∧
      ((xs.length*b : ℕ) : ℚ) / (misses (C/b) ∅ xs * (b : ℚ)) = (W*K : ℚ)/u := by
  dsimp only
  have hs := (Nat.le_div_iff_mul_le hb).2 fit
  have h := resident_miss_accounting (C/b) xs warm (by simpa [union_eq_right.mpr hw] using hs)
  rw [union_eq_right.mpr hw] at h
  have hm : misses (C/b) warm xs ≤ xs.toFinset.card := by omega
  have hc := resident_miss_accounting (C/b) xs ∅ (by simpa using hs)
  simp only [card_empty, add_zero, empty_union] at hc
  have hu : 0 < xs.toFinset.card := by
    cases xs with
    | nil => simp at hlen
    | cons x xs => simp
  refine ⟨Nat.mul_le_mul_right _ hm, sub_le_sub_left (by gcongr) _, ?_⟩
  rw [hc, len]
  push_cast
  field_simp

/-- A permutation of independent row programs preserves the per-row word and both work totals. -/
theorem schedule_invariance {W : ℕ} (issue : Equiv.Perm (Fin W))
    (word : Fin W → BitVec 32) (flops barriers : Fin W → ℕ) :
    (∀ r, word (issue (issue.symm r)) ^^^ word r = 0) ∧
      (∑ i, flops (issue i)) = ∑ i, flops i ∧
      (∑ i, barriers (issue i)) = ∑ i, barriers i := by
  exact ⟨by simp, Equiv.sum_comp issue flops, Equiv.sum_comp issue barriers⟩

/-- Request tags make the physical union a disjoint sum, even for identical local IDs. -/
theorem tagged_working_set {B : ℕ} (pieces : Fin B → Finset ℕ) :
    (univ.sigma pieces).card = ∑ i, (pieces i).card := card_sigma _ _

/-- For matched row groups, forgetting request tags can only save IDs, by at most B-fold. -/
theorem contiguous_union_envelope {B : ℕ} (pieces : Fin B → Finset ℕ) :
    let u := (univ.biUnion pieces).card
    u ≤ (univ.sigma pieces).card ∧ (univ.sigma pieces).card ≤ B*u := by
  dsimp only
  rw [tagged_working_set]
  refine ⟨card_biUnion_le, ?_⟩
  calc
    _ ≤ ∑ _ : Fin B, (univ.biUnion pieces).card :=
      sum_le_sum fun i _ => card_le_card (subset_biUnion_of_mem pieces (mem_univ i))
    _ = _ := by simp

/-- LRU hit indicator for a repeated reference after d distinct intervening equal-size units. -/
def reuseHit (slots d : ℕ) : ℕ := if d < slots then 1 else 0

/-- Equal-sized subwindows fit separately. On cyclic scans the next use hits in each isolated
request and misses in the interleaved scan as soon as the summed footprint crosses capacity. -/
theorem interleaved_capacity_cliff {B u b C : ℕ} (pieces : Fin B → Finset ℕ)
    (size : ∀ i, (pieces i).card = u) (hu : 0 < u) (hb : 0 < b) (fit : u*b ≤ C) :
    (∀ i, (pieces i).card*b ≤ C) ∧
    (C < (univ.sigma pieces).card*b ↔ C < B*u*b) ∧
    (C < B*u*b → reuseHit (C/b) (u-1) = 1 ∧ reuseHit (C/b) (B*u-1) = 0) := by
  have hs := (Nat.le_div_iff_mul_le hb).2 fit
  refine ⟨fun i => by rw [size]; exact fit, by simp [size], fun spill => ?_⟩
  have hm : ¬ B*u ≤ C/b := fun h => spill.not_ge ((Nat.le_div_iff_mul_le hb).1 h)
  simp [reuseHit, show u-1 < C/b by omega, show ¬ B*u-1 < C/b by omega]

/-- A monotone footprint crosses capacity once. Intersect its feasible interval with occupancy. -/
theorem persistent_grid_envelope {cost : ℕ → ℕ} (mono : Monotone cost)
    {w lo hi C : ℕ} (fit : cost hi ≤ C) (spill : C < cost (hi+1)) :
    (lo ≤ w ∧ cost w ≤ C) ↔ lo ≤ w ∧ w ≤ hi := by
  refine and_congr_right fun _ => ⟨fun hw => ?_, fun hw => (mono hw).trans fit⟩
  by_contra! h
  exact (not_lt_of_ge hw) (spill.trans_le (mono h))

/-- Shrinking a nested row window saves or ties space but misses a higher concurrency floor. -/
theorem underfilled_window (rows : ℕ → Finset ℕ) {w lo : ℕ} (small : w < lo) :
    ((range w).biUnion rows).card ≤ ((range lo).biUnion rows).card ∧ ¬ lo ≤ w :=
  ⟨card_le_card (biUnion_subset_biUnion_of_subset_left rows (range_subset_range.mpr small.le)),
    Nat.not_le_of_lt small⟩

/-- A cold line followed by its other half beyond the LRU limit costs two full transfers. -/
theorem half_line_overfetch (distance : ℕ) (evict : 16*1024/64 ≤ distance) :
    (1 + (1 - reuseHit (16*1024/64) distance))*64 = 128 ∧ 128 = 2*(32+32) := by
  simp [reuseHit, Nat.not_lt.mpr evict]

/-- Equal useful K and V traffic with only K doubled has inflation 3/2 and saving 1/3. -/
theorem combined_traffic (payload : ℚ) (hp : 0 < payload) :
    (2*payload+payload)/(payload+payload) = 3/2 ∧
      1 - (payload+payload)/(2*payload+payload) = 1/3 := by
  constructor <;> field_simp <;> ring

/-- Channel of tile offset x in a run starting at s for fixed transverse coordinate y. -/
def channel (n c y s x : ℕ) : ℕ := (y+c*(s+x)) % n

/-- Two offsets collide exactly when congruent modulo the reduced period. -/
theorem channel_collision {n : ℕ} (hn : 0 < n) (c y s a b : ℕ) :
    channel n c y s a = channel n c y s b ↔ a ≡ b [MOD n / n.gcd c] := by
  change y+c*(s+a) ≡ y+c*(s+b) [MOD n] ↔ _
  rw [Nat.ModEq.add_iff_left Nat.ModEq.rfl, Nat.mul_add, Nat.mul_add,
    Nat.ModEq.add_iff_left Nat.ModEq.rfl]
  refine ⟨Nat.ModEq.cancel_left_div_gcd hn, fun h => ?_⟩
  have h' := (h.mul_left (c / n.gcd c)).mul_left' (n.gcd c)
  simpa only [← Nat.mul_assoc, Nat.mul_div_cancel' (Nat.gcd_dvd_right n c),
    Nat.mul_div_cancel' (Nat.gcd_dvd_left n c)] using h'

/-- A full run reaches precisely N/gcd(N,c) distinct physical channel residues. -/
theorem channel_image_card {n : ℕ} (hn : 0 < n) (c y s : ℕ) :
    ((range n).image (channel n c y s)).card = n / n.gcd c := by
  let p := n / n.gcd c
  have hp : 0 < p := Nat.div_pos (Nat.gcd_le_left c hn) (Nat.gcd_pos_of_pos_left c hn)
  have ple : p ≤ n := Nat.div_le_self ..
  have him : (range n).image (channel n c y s) = (range p).image (channel n c y s) := by
    apply Subset.antisymm _ (image_subset_image (range_subset_range.mpr ple))
    intro v hv
    obtain ⟨a, _, rfl⟩ := mem_image.mp hv
    exact mem_image.mpr ⟨a%p, mem_range.mpr (Nat.mod_lt _ hp),
      (channel_collision hn ..).2 (Nat.mod_modEq ..)⟩
  rw [him, card_image_of_injOn, card_range]
  intro a ha b hb hab
  exact ((channel_collision hn ..).1 hab).eq_of_lt_of_lt (mem_range.mp ha) (mem_range.mp hb)

/-- Collision freedom on any full run is equivalent to coprimality. Its image is then all channels. -/
theorem channel_bijection_iff {n : ℕ} (hn : 0 < n) (c y s : ℕ) :
    (Set.InjOn (channel n c y s) (range n) ∧
      (range n).image (channel n c y s) = range n) ↔ Nat.Coprime c n := by
  have hc := channel_image_card hn c y s
  have sub : (range n).image (channel n c y s) ⊆ range n := by
    intro v hv
    obtain ⟨a, _, rfl⟩ := mem_image.mp hv
    exact mem_range.mpr (Nat.mod_lt _ hn)
  change _ ↔ c.gcd n = 1
  rw [Nat.gcd_comm c n]
  constructor
  · rintro ⟨_, h⟩
    rw [h, card_range] at hc
    have hg := Nat.gcd_pos_of_pos_left c hn
    by_contra! hne
    have hlt := Nat.div_lt_self hn (show 1 < n.gcd c by omega)
    omega
  · intro hg
    rw [hg, Nat.div_one] at hc
    exact ⟨card_image_iff.mp (hc.trans (card_range n).symm),
      eq_of_subset_of_card_le sub (by simpa using hc.ge)⟩

/-- By pigeonhole a reached channel must service at least gcd(N,c) of the N tiles. -/
theorem channel_serialization {n : ℕ} (hn : 0 < n) (c y s : ℕ) :
    ∃ v ∈ (range n).image (channel n c y s),
      n.gcd c ≤ ((range n).filter fun x => channel n c y s x = v).card := by
  let p := n / n.gcd c
  have hp : 0 < p := Nat.div_pos (Nat.gcd_le_left c hn) (Nat.gcd_pos_of_pos_left c hn)
  have prod : n.gcd c * p = n := Nat.mul_div_cancel' (Nat.gcd_dvd_left ..)
  refine ⟨channel n c y s 0, mem_image_of_mem _ (mem_range.mpr hn), ?_⟩
  have sub : ((range (n.gcd c)).image (· * p)) ⊆
      ((range n).filter fun x => channel n c y s x = channel n c y s 0) := by
    intro a ha
    obtain ⟨i, hi, rfl⟩ := mem_image.mp ha
    refine mem_filter.mpr ⟨mem_range.mpr ((Nat.mul_lt_mul_of_pos_right (mem_range.mp hi) hp).trans_eq prod),
      (channel_collision hn ..).2 ?_⟩
    change i*p % p = 0 % p
    simp
  have h := card_le_card sub
  rwa [card_image_of_injective _ (fun _ _ e => Nat.eq_of_mul_eq_mul_right hp e), card_range] at h

/-- Odd stride seven covers both channel counts. Stride two reaches only half. -/
theorem channel_examples (y s : ℕ) :
    Nat.Coprime 7 16 ∧ Nat.Coprime 7 32 ∧
    ((range 16).image (channel 16 2 y s)).card = 8 ∧
    ((range 32).image (channel 32 2 y s)).card = 16 := by
  rw [channel_image_card (by decide), channel_image_card (by decide)]
  decide

/-- Hybrid record layouts. Eight bytes cover four FP16 fields or an aligned metadata slot. -/
theorem owner_payloads :
    256*2 + 256*2 = 1024 ∧ 256*2 + (256+8) = 776 ∧
    64*2 + 192+8 = 328 ∧ 328+(256+8) = 592 ∧
    256+4 = 260 ∧ 260+(256+8) = 524 ∧ (256+8)+(256/2+8) = 400 := by decide

/-- Exact rational payload ratios relative to FP16. -/
theorem payload_ratios :
    (1024/776 : ℚ) = 128/97 ∧ (1024/592 : ℚ) = 64/37 ∧
    (1024/524 : ℚ) = 256/131 ∧ (1024/400 : ℚ) = 64/25 := by norm_num

/-- Token slots at FP16 and AQ8+INT8 widths in the three shared-cache budgets. -/
theorem device_capacities :
    (8*2^20)/1024 = 8192 ∧ (8*2^20)/524 = 16008 ∧
    (6*2^20)/1024 = 6144 ∧ (6*2^20)/524 = 12006 ∧
    (96*2^20)/1024 = 98304 ∧ (96*2^20)/524 = 192105 := by decide

/-- Compression scales the unrounded capacity and only then takes the floor. -/
theorem amplified_capacity (C b : ℕ) (hb : 0 < b) (smaller : b < 1024) :
    1 < 1024/(b : ℚ) ∧ C/1024 ≤ C/b ∧
      ⌊(1024/(b : ℚ)) * C / 1024⌋ = (C/b : ℕ) := by
  have hp : (0 : ℚ) < b := by exact_mod_cast hb
  refine ⟨(lt_div_iff₀ hp).2 (by exact_mod_cast (by omega : 1*b < 1024)),
    Nat.div_le_div_left smaller.le hb, ?_⟩
  rw [show 1024/(b : ℚ)*C/1024 = C/b by ring]
  exact Rat.floor_natCast_div_natCast C b

/-- The cliff is an interval for the original working-set bytes with an open lower endpoint. -/
theorem compression_cliff_interval (C u b : ℕ) (hb : 0 < b) :
    (C < u*1024 ∧ u*b ≤ C) ↔
      ((C : ℚ) < u*1024 ∧ (u : ℚ)*1024 ≤ (1024/(b : ℚ))*C) := by
  have hp : (0 : ℚ) < b := by exact_mod_cast hb
  rw [div_mul_eq_mul_div, le_div_iff₀ hp]
  constructor
  · rintro ⟨hl, hu⟩
    exact ⟨by exact_mod_cast hl, by linarith [show (u : ℚ)*b ≤ C by exact_mod_cast hu]⟩
  · rintro ⟨hl, hu⟩
    refine ⟨by exact_mod_cast hl, ?_⟩
    exact_mod_cast (show (u : ℚ)*b ≤ C by linarith)

/-- HBM bytes for a cold cyclic scan and r further scans in fully associative LRU.
Successive uses of each token have stack distance u-1. -/
def scanBytes (C b u r : ℕ) : ℕ :=
  u*b*(1+r*(1-reuseHit (C/b) (u-1)))

/-- Across the cliff the HBM byte factor is the payload factor times the number of passes. -/
theorem superlinear_cliff (C b u r : ℕ) (hb : 0 < b) (repeatPass : 0 < r)
    (spill : C < u*1024) (fit : u*b ≤ C) :
    ((scanBytes C 1024 u r : ℕ) : ℚ) / scanBytes C b u r =
      (1024/(b : ℚ))*(1+r) ∧
      1024/(b : ℚ) < ((scanBytes C 1024 u r : ℕ) : ℚ) / scanBytes C b u r := by
  have hu : 0 < u := by omega
  have h0 : ¬ u-1 < C/1024 := by omega
  have h1 : u-1 < C/b := by have := (Nat.le_div_iff_mul_le hb).2 fit; omega
  have pos : 0 < 1024/(b : ℚ) := by positivity
  have eqn : ((scanBytes C 1024 u r : ℕ) : ℚ) / scanBytes C b u r =
      (1024/(b : ℚ))*(1+r) := by
    simp [scanBytes, reuseHit, h0, h1]
    field_simp
  rw [eqn]
  exact ⟨rfl, lt_mul_of_one_lt_right pos (by exact_mod_cast (by omega : 1 < 1+r))⟩

/-- Once the FP16 working set fits, both scan costs contain only compulsory bytes. -/
theorem resident_no_cliff_bonus (C b u r : ℕ) (hb : 0 < b) (small : b ≤ 1024)
    (fit : u*1024 ≤ C) : scanBytes C 1024 u r = u*1024 ∧ scanBytes C b u r = u*b := by
  by_cases h : u = 0
  · simp [scanBytes, h]
  have h₁ : u ≤ C/1024 := (Nat.le_div_iff_mul_le (by decide)).2 fit
  have h₂ := (Nat.le_div_iff_mul_le hb).2 ((Nat.mul_le_mul_left u small).trans fit)
  simp [scanBytes, reuseHit, show u-1 < C/1024 by omega, show u-1 < C/b by omega]

/-- Real Euclidean coordinates after loading a stored band. -/
abbrev Band (d : ℕ) := EuclideanSpace ℝ (Fin d)

/-- Scaled selected logit from the rotary and non-rotary dot products. -/
noncomputable def score (qr : Band 64) (qn : Band 192) (kr : Band 64) (kn : Band 192) : ℝ :=
  (⟪qr,kr⟫_ℝ + ⟪qn,kn⟫_ℝ)/16

/-- Copying the stored rotary band preserves it through the same rotary transform and dot. -/
theorem rotary_exact (rotate : Band 64 → Band 64) (q k stored : Band 64) (copy : stored = k) :
    rotate stored = rotate k ∧ |⟪q,rotate stored⟫_ℝ - ⟪q,rotate k⟫_ℝ| = 0 := by simp [copy]

/-- With equal rotary words the only logit error is the projected non-rotary residual. -/
theorem split_logit (qr kr : Band 64) (qn k t : Band 192) :
    |score qr qn kr k - score qr qn kr t| ≤ ‖qn‖*‖k-t‖/16 := by
  rw [show score qr qn kr k - score qr qn kr t = ⟪qn,k-t⟫_ℝ/16 by
    simp only [score, inner_sub_right]; ring, abs_div, abs_of_pos (by norm_num : (0:ℝ)<16)]
  gcongr
  exact abs_real_inner_le_norm ..

/-- A full-band anchor cancels in the residual difference, but has no rotary-copy guarantee. -/
theorem aq8_logit (q k anchor residual : Band 256) :
    |⟪q,k⟫_ℝ/16 - ⟪q,anchor+residual⟫_ℝ/16| ≤ ‖q‖*‖(k-anchor)-residual‖/16 := by
  rw [← sub_div, ← inner_sub_right, ← sub_sub, abs_div, abs_of_pos (by norm_num : (0:ℝ)<16)]
  gcongr
  exact abs_real_inner_le_norm ..

open VLMTokenMergingAndMRoPE (attentionMean)

/-- Uniform split-band key error and per-token value error control the selected-row vector output. -/
theorem split_output {ι E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (ids : Finset ι) (hne : ids.Nonempty) (qr : Band 64) (qn : Band 192)
    (kr : ι → Band 64) (kn kt : ι → Band 192) (v vt : ι → E) {D e ε : ℝ}
    (hd : 0 ≤ D) (he : 0 ≤ e) (key : ∀ i ∈ ids, ‖kn i-kt i‖ ≤ e)
    (diam : ∀ i ∈ ids, ∀ j ∈ ids, ‖v i-v j‖ ≤ D) (value : ∀ i ∈ ids, ‖v i-vt i‖ ≤ ε) :
    let z := fun i => score qr qn (kr i) (kn i)
    let t := fun i => score qr qn (kr i) (kt i)
    ‖attentionMean ids (Real.exp ∘ z) v - attentionMean ids (Real.exp ∘ t) vt‖ ≤
      D*Real.tanh ((‖qn‖*e/16)/2)+ε := by
  apply QFNGQASharedKVAndCalibratedCompression.softmax_l2 ids hne _ _ _ _ hd (by positivity) _ diam value
  intro i hi
  exact (split_logit qr (kr i) qn (kn i) (kt i)).trans (by gcongr; exact key i hi)

/-- A smaller codebook cannot preserve every distinguishable FP32 observation with a fixed decoder.
An observation may be a family of probes (query and output coordinate). -/
theorem lossy_bit_obstruction {A Code Probe : Type*} [Fintype A] [Fintype Code]
    (compress : A → Code) (observe : A → Probe → BitVec 32) (separates : Function.Injective observe)
    (smaller : Fintype.card Code < Fintype.card A) (readout : Code → Probe → BitVec 32) :
    ∃ a p, readout (compress a) p ≠ observe a p := by
  by_contra! allEqual
  apply Fintype.not_injective_of_card_lt compress smaller
  intro a b hab
  apply separates
  funext p
  rw [← allEqual a p, hab, allEqual b p]

/-- Selected unions can cross even at 16K, or stay small at 262K. Context alone cannot gate KV. -/
theorem context_obstruction :
    10000 ≤ 16384 ∧ 8*2^20 < 10000*1024 ∧ 10000*524 ≤ 8*2^20 ∧
    2048 ≤ 262144 ∧ 2048*1024 ≤ 8*2^20 ∧ 2*2048*1024 ≤ 8*2^20 := by decide

end MLResearch.QFNLongContextL2SchedulingAndAQ8
