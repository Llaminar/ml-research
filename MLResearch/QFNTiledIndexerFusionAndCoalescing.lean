/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.QSACertifiedQuantizedIndex
import MLResearch.QSABlockUnionAndSoftmax
import Mathlib.Analysis.InnerProductSpace.Basic

/-! # Phase 2A on a tile of prepared four-head queries

Costs count one staging pass per record and one native load per distinct unresolved ID.
Instruction counts and traffic are separate resources. Classifier bands enclose native
packed priorities, including rounding and the ID tie break.
-/

namespace MLResearch.QFNTiledIndexerFusionAndCoalescing

open Finset QSACertifiedQuantizedIndex

/-- Single-buffer pool slots after staging four Q8 heads per row. -/
def slots (bytes rows stride : ℕ) := (bytes - rows * 4 * 128) / stride

/-- Number of nonempty staging rounds. -/
def rounds (pools capacity : ℕ) := (pools + capacity - 1) / capacity

/-- Packed payload, aligned stride and query footprints, excluding scratch. -/
theorem layout : 128 + 4 + 2 = 134 ∧ (134 + 7) / 8 * 8 = 136 ∧
    16 * 4 * 128 = 8192 ∧ 32 * 4 * 128 = 16384 := by decide

/-- Width ratios before the integer floor. -/
theorem packing_ratio : (512 / 134 : ℚ) = 256/67 ∧ (512 / 136 : ℚ) = 64/17 := by norm_num

/-- MI50 and XTX using a 64 KiB budget and sixteen rows. -/
theorem lds16 : [512,134,136].map (slots 65536 16) = [112,427,421] := by decide

/-- MI50 and XTX using a 64 KiB budget and thirty-two rows. -/
theorem lds32 : [512,134,136].map (slots 65536 32) = [96,366,361] := by decide

/-- RTX 3090 using the 48 KiB CTA budget and sixteen rows. -/
theorem smem16 : [512,134,136].map (slots 49152 16) = [80,305,301] := by decide

/-- RTX 3090 using the 48 KiB CTA budget and thirty-two rows. -/
theorem smem32 : [512,134,136].map (slots 49152 32) = [64,244,240] := by decide

/-- With the same barriers per stage these are the exact 64K sweep round counts. -/
theorem barrier_rounds :
    [112,427,421,96,366,361,80,305,301,64,244,240].map (rounds 16384) =
      [147,39,39,171,45,46,205,54,55,256,68,69] := by decide

/-- Small scans can have identical synchronization counts. -/
theorem barrier_plateau : rounds 64 64 = rounds 64 244 := by decide

/-- All rows use the same visible bank here. A causal implementation can mark invisible IDs definite out. -/
def unresolved (rows bank : Finset ℕ) (B : ℕ → Bands) (k : ℕ) :=
  rows.biUnion fun r => Ambig bank (B r) k

/-- A bank ID costs no refinement exactly when every resident row has decided it. -/
theorem zero_read_iff (rows bank : Finset ℕ) (B : ℕ → Bands) (k p : ℕ) (hp : p ∈ bank) :
    p ∉ unresolved rows bank B k ↔
      ∀ r ∈ rows, p ∈ DefOut bank (B r) k ∪ DefIn bank (B r) k := by
  simp [unresolved, Ambig, hp, or_comm]
  constructor
  · intro h r hr
    exact or_iff_not_imp_left.mpr (h r hr)
  · intro h r hr
    exact or_iff_not_imp_left.mp (h r hr)

/-- Each ambiguous row can address its native record in the single staged union. -/
theorem covers_row (rows bank : Finset ℕ) (B : ℕ → Bands) (k r : ℕ) (hr : r ∈ rows) :
    Ambig bank (B r) k ⊆ unresolved rows bank B k :=
  subset_biUnion_of_mem (fun j => Ambig bank (B j) k) hr

/-- Sum the per-record charge over the bank, including the single coalesced load. -/
theorem refinement_bytes (bank unionIDs : Finset ℕ) (stride : ℕ) (h : unionIDs ⊆ bank) :
    (∑ p ∈ bank, (stride + if p ∈ unionIDs then 512 else 0)) =
      bank.card * stride + unionIDs.card * 512 := by
  rw [sum_add_distrib, ← sum_filter]
  have he : bank.filter (· ∈ unionIDs) = unionIDs := by ext i; simp; exact @h i
  simp [he]

/-- The normalization here is per row per visible pool. -/
theorem amortized_bytes {i b : ℚ} (hi : i ≠ 0) (hb : b ≠ 0) (s u : ℚ) :
    (i*s + u*512)/(b*i) = s/b + u/(b*i)*512 := by field_simp

/-- A one-row screen covers the entire tile when all ambiguity sets coincide. -/
theorem identical_rows (rows A : Finset ℕ) (hr : rows.Nonempty) :
    (rows.biUnion fun _ => A) = A := by
  ext p
  simp
  exact fun _ => hr

/-- Exact sum of predecessor-relative additions in a sequence of row masks. -/
def churn (prev : Finset ℕ) : List (Finset ℕ) → ℕ
  | [] => 0
  | r :: rs => (r \ prev).card + churn r rs

/-- Returning IDs can make the predecessor bound strict. -/
theorem adjacent_union (seen prev : Finset ℕ) (rs : List (Finset ℕ)) (hp : prev ⊆ seen) :
    (rs.foldl (· ∪ ·) seen).card ≤ seen.card + churn prev rs := by
  induction rs generalizing seen prev with
  | nil => simp [churn]
  | cons r rs ih =>
    have ht := ih (seen ∪ r) r subset_union_right
    have hm := card_le_card (sdiff_subset_sdiff (Subset.refl r) hp)
    rw [QSABlockUnionAndSoftmax.new_block_loads] at ht
    simp only [List.foldl_cons, churn]
    omega

/-- Sufficient measured ambiguity-churn budget for a strict byte win. -/
theorem churn_crossover (first : Finset ℕ) (rs : List (Finset ℕ)) (i stride : ℕ)
    (h : i*stride + (first.card + churn first rs)*512 < i*512) :
    i*stride + (rs.foldl (· ∪ ·) first).card*512 < i*512 := by
  exact lt_of_le_of_lt (Nat.add_le_add_left (Nat.mul_le_mul_right 512
    (adjacent_union first first rs (Subset.refl _))) _) h

/-- Under independent row hits, conditional survival multiplies by the same miss rate. -/
theorem independent_miss (miss : ℕ → ℚ) (a : ℚ) (h0 : miss 0 = 1)
    (hind : ∀ n, miss (n+1) = miss n * (1-a)) (n : ℕ) : miss n = (1-a)^n := by
  induction n with
  | zero => simpa using h0
  | succ n ih => rw [hind, ih, pow_succ]

/-- Linearity of expectation on a finite ensemble. Only per-pool misses factor over rows. -/
private theorem expected_cardinal {Ω : Type*} [Fintype Ω] (w : Ω → ℚ) (hw : ∑ t, w t = 1)
    (i n : ℕ) (a : ℚ) (U : Ω → Finset (Fin i))
    (miss : ∀ p, (∑ t, if p ∉ U t then w t else 0) = (1-a)^n) :
    ∑ t, w t * ((U t).card : ℚ) = i * (1-(1-a)^n) := by
  classical
  have point (p : Fin i) : (∑ t, if p ∈ U t then w t else 0) = 1-(1-a)^n := by
    rw [← miss p, ← hw, ← sum_sub_distrib]
    exact sum_congr rfl fun t _ => by by_cases h : p ∈ U t <;> simp [h]
  calc
    _ = ∑ t, ∑ p : Fin i, if p ∈ U t then w t else 0 := by
      apply sum_congr rfl
      intro t _
      rw [← sum_filter]
      simp [mul_comm]
    _ = _ := by rw [sum_comm]; simp [point]; ring

/-- Expected *fraction* of IDs loaded. Joint misses factor across requests for each fixed ID;
different IDs in the same request may be arbitrarily dependent. -/
theorem expected_union {Ω : Type*} [Fintype Ω] (w : Ω → ℚ) (hw : ∑ t, w t = 1)
    {i : ℕ} (hi : 0 < i) (n : ℕ) (a : ℚ) (A : Ω → ℕ → Finset (Fin i))
    (marginal : ∀ p r, r < n → (∑ t, if p ∉ A t r then w t else 0) = 1-a)
    (indep : ∀ p, (∑ t, if p ∉ (range n).biUnion (A t) then w t else 0) =
      ∏ r ∈ range n, (∑ t, if p ∉ A t r then w t else 0)) :
    (∑ t, w t * (((range n).biUnion (A t)).card : ℚ))/i = 1-(1-a)^n := by
  have miss (p : Fin i) : (∑ t, if p ∉ (range n).biUnion (A t) then w t else 0) = (1-a)^n := by
    rw [indep p, prod_congr rfl (fun r hr => marginal p r (mem_range.mp hr))]
    simp
  rw [expected_cardinal w hw i n a _ miss]
  have hn : (i : ℚ) ≠ 0 := by exact_mod_cast hi.ne'
  field_simp

/-- Exact rational comparisons at the endpoints of the rounded ambiguity band. -/
theorem independent_endpoints :
    0.930 < 1-(1-(0.08 : ℚ))^32 ∧ 0.989 < 1-(1-(0.133 : ℚ))^32 := by norm_num

/-- The lower-end obstruction applies throughout the entire interval. -/
theorem independent_collapse {a : ℚ} (lo : 0.08 ≤ a) (hi : a ≤ 1) :
    0.930 < 1-(1-a)^32 := by
  have h := pow_le_pow_left₀ (sub_nonneg.mpr hi) (sub_le_sub_left lo 1) 32
  linarith [independent_endpoints.1]

/-- Normalized HBM cost under one charged screen pass and union fraction u. -/
theorem hbm_break_even (s u : ℚ) : s/512 + u < 1 ↔ u < 1-s/512 := by constructor <;> intro <;> linarith

/-- Exact union thresholds for packed and aligned records. -/
theorem byte_thresholds : 1-(134/512 : ℚ) = 189/256 ∧ 1-(136/512 : ℚ) = 47/64 := by norm_num

/-- Four integer lanes per issued dot, plus a native dot on each ambiguous pair. -/
theorem dot4_break_even (a : ℚ) : 1/4+a < 1 ↔ a < 3/4 := by constructor <;> intro <;> linarith

/-- Fused roofline with ideal overlap of traffic and arithmetic and additive overhead. -/
theorem roofline_crossover (mem alu s u a overhead : ℚ) :
    max (mem*(s/512+u)) (alu*(1/4+a)) + overhead < max mem alu ↔
    mem*(s/512+u) < max mem alu-overhead ∧ alu*(1/4+a) < max mem alu-overhead := by
  rw [← lt_sub_iff_add_lt, max_lt_iff]

/-- For sequential screen and refine stages each stage pays its own ridge. -/
theorem staged_crossover {mem : ℚ} (hm : 0 < mem) (alu s u a overhead : ℚ) :
    max (mem*(s/512)) (alu/4) + max (mem*u) (alu*a) + overhead < max mem alu ↔
      let budget := max mem alu - overhead - max (mem*(s/512)) (alu/4)
      u < budget/mem ∧ alu*a < budget := by
  dsimp only
  rw [lt_div_iff₀ hm, mul_comm u mem, ← max_lt_iff]
  constructor <;> intro <;> linarith

/-- Independent requests can lose even on ideal coalesced HBM traffic. -/
theorem independent_byte_loss {a : ℚ} (lo : 0.08 ≤ a) (hi : a ≤ 1) :
    1 < 134/512 + (1-(1-a)^32) := by linarith [independent_collapse lo hi]

/-- Screened membership and refinement on ambiguous packed priorities recover native IDs. -/
theorem exact_selection (bank outIDs : Finset ℕ) (B : Bands) (s : ℕ → ℕ) (k : ℕ)
    (hl : ∀ p ∈ bank, B.lo p ≤ s p) (hh : ∀ p ∈ bank, s p ≤ B.hi p)
    (ht : outIDs ⊆ bank) (hin : DefIn bank B k ⊆ outIDs) (hout : Disjoint (DefOut bank B k) outIDs)
    (size : outIDs.card = (winners bank s k).card)
    (refCut : ∀ x ∈ winners bank s k, ∀ y ∈ bank, y ∉ winners bank s k → s y < s x)
    (ambCut : ∀ x ∈ outIDs, x ∈ Ambig bank B k → ∀ y ∈ Ambig bank B k, y ∉ outIDs → s y < s x) :
    outIDs = winners bank s k := by
  obtain ⟨hi, ho⟩ := definite_sound bank B s k hl hh
  exact recover_partition _ _ _ _ _ _ s rfl (filter_subset ..) ht hi hin ho hout size refCut ambCut

/-- Same native IDs and chronological ordinal transitions give identical output words. -/
theorem output_words {α : Type*} (step : α → ℕ → α) (init : α) (staged picked native : Finset ℕ)
    (hp : picked = native) (hc : picked ⊆ staged) :
    (QSABlockUnionAndSoftmax.rowVisits staged picked).foldl step init = native.sort.foldl step init := by
  rw [QSABlockUnionAndSoftmax.union_fold _ _ _ _ hc, hp]

/-- The Q8×K8 proxy uses both residuals. Native FP evaluation can add a separate rounding guard. -/
theorem dual_dot_enclosure {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (q k q8 k8 : E) {eqr ekr : ℝ} (hq : ‖q-q8‖ ≤ eqr) (hk : ‖k-k8‖ ≤ ekr) :
    |inner ℝ q k-inner ℝ q8 k8| ≤ ‖q‖*ekr + eqr*‖k8‖ := by
  calc
    _ = |inner ℝ q (k-k8) + inner ℝ (q-q8) k8| := by rw [inner_sub_right, inner_sub_left]; ring_nf
    _ ≤ _ := (abs_add_le ..).trans (add_le_add
      ((abs_real_inner_le_norm ..).trans (mul_le_mul_of_nonneg_left hk (norm_nonneg _)))
      ((abs_real_inner_le_norm ..).trans (mul_le_mul_of_nonneg_right hq (norm_nonneg _))))

end MLResearch.QFNTiledIndexerFusionAndCoalescing
