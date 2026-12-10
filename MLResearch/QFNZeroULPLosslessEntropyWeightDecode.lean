/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.LosslessWeightEntropyAndAllocation

/-! # Batch 25, Track 83 · Lossless weight streams and conditional fused rooflines

The float code uses three bitmap bits per lane and seven consecutive exponents.
All rates and byte counts below refer to a single rank. Work on a shared issue
resource must be expressed in the units of its calibrated rate.
-/

namespace MLResearch.QFNZeroULPLosslessEntropyWeightDecode

open Finset LosslessWeightEntropyAndAllocation

section TripleBitmap

/-- Three boolean bitmap planes encoding a 3-bit TCA-TBE exponent tag. -/ abbrev Planes := Bool × Bool × Bool

/-- Encode a 3-bit exponent tag into its three TCA-TBE boolean planes. -/ def planes (t : Fin 8) : Planes :=
  (t.val.testBit 0, t.val.testBit 1, t.val.testBit 2)

/-- Reconstruct the 3-bit integer tag from its three TCA-TBE boolean planes. -/ def readPlanes (b : Planes) : ℕ :=
  b.1.toNat + 2 * b.2.1.toNat + 4 * b.2.2.toNat

theorem planes_inverse (t : Fin 8) : readPlanes (planes t) = t.val := by
  exact (by decide : ∀ i : Fin 8, readPlanes (planes i) = i.val) t

/-- A lane projection of three masks and the selected payload stream.
`m` is the mantissa radix, `first` the first hot exponent. -/
def encodeFloat (m : ℕ) (first : Fin 250) (w : Fin ((2 * 256) * m)) : Planes × ℕ :=
  let f := exponentSplit 256 m w
  if h : first.val ≤ f.1.val ∧ f.1.val < first.val + 7 then
    (planes ⟨f.1.val - first.val + 1, by omega⟩, f.2.val)
  else (planes 0, w.val)

/-- Reconstruct the original IEEE-754 floating-point bit pattern from a TCA-TBE packet. -/ def decodeFloat (m : ℕ) (first : Fin 250) (packet : Planes × ℕ) : ℕ :=
  let t := readPlanes packet.1
  let v := packet.2
  if t = 0 then v else v % m + m * (first.val + t - 1 + 256 * (v / m))

private lemma float_inverse (m : ℕ) (hm : 0 < m) (first : Fin 250)
    (w : Fin ((2 * 256) * m)) : decodeFloat m first (encodeFloat m first w) = w.val := by
  unfold encodeFloat
  dsimp only
  split
  · rename_i h
    simp only [decodeFloat, planes_inverse, Nat.add_one_ne_zero, ite_false]
    obtain ⟨he, hv⟩ := exponent_split_fields 256 m w
    have hd : first.val + ((exponentSplit 256 m w).1.val - first.val + 1) - 1 =
        (exponentSplit 256 m w).1.val := by omega
    rw [hd, he, hv, Nat.add_mul_mod_self_left, Nat.add_mul_div_left _ _ hm,
      Nat.div_eq_of_lt (Nat.mod_lt _ hm), Nat.zero_add, Nat.mod_mod]
    rw [Nat.mod_add_div, Nat.mod_add_div]
  · simp [decodeFloat, planes_inverse]

theorem bf16_zero_ulp (first : Fin 250) (w : Fin (2^16)) :
    decodeFloat 128 first (encodeFloat 128 first w) = w.val :=
  float_inverse 128 (by decide) first w

theorem f32_zero_ulp (first : Fin 250) (w : Fin ((2 * 256) * (2^23))) :
    decodeFloat (2^23) first (encodeFloat (2^23) first w) = w.val :=
  float_inverse (2^23) (by decide) first w

/-- Three bitmaps, sign/mantissa on hits, complete native words on misses. -/
def tbeBits (width p : ℝ) : ℝ := 3 + (width - 8) * p + width * (1 - p)

private lemma tbe_affine (width p : ℝ) : tbeBits width p = width + 3 - 8 * p := by
  unfold tbeBits
  ring

/-- Counting a fragment's physical masks and its two payload streams gives
the affine law at the empirical hit rate. Shape and window metadata are external. -/
theorem tbe_width_law {n : ℕ} (hn : 0 < n) (width : ℝ) (tags : Fin n → Planes) :
    let hits := univ.filter fun i => readPlanes (tags i) ≠ 0
    let p := (hits.card : ℝ) / n
    (∑ i, (3 + if readPlanes (tags i) = 0 then width else width - 8)) / n = tbeBits width p ∧
    tbeBits width p = width + 3 - 8 * p := by
  intro hits p
  refine ⟨?_, tbe_affine _ _⟩
  have term (i : Fin n) : (3 + if readPlanes (tags i) = 0 then width else width - 8) =
      width + 3 - 8 * (if i ∈ hits then 1 else 0) := by
    by_cases h : readPlanes (tags i) = 0 <;> simp [hits, h] <;> ring
  simp only [term, sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul,
    ← mul_sum, sum_ite_mem, univ_inter, mul_one, tbe_affine, p]
  field_simp [show (n : ℝ) ≠ 0 by exact_mod_cast hn.ne']

theorem tbe_break_even (width p : ℝ) : tbeBits width p < width ↔ 3 / 8 < p := by
  rw [tbe_affine]
  constructor <;> intro h <;> linarith

theorem concentrated_bf16 (p : ℝ) (lo : 0.96 ≤ p) (hi : p ≤ 1) :
    let b := tbeBits 16 p
    11 ≤ b ∧ b ≤ 11.32 ∧ 0.2925 ≤ 1 - b / 16 ∧ 1 - b / 16 ≤ 0.3125 ∧
    400 / 283 ≤ 16 / b ∧ 16 / b ≤ 16 / 11 := by
  dsimp only
  rw [tbe_affine]
  have pos : 0 < (16 : ℝ) + 3 - 8 * p := by linarith
  rw [le_div_iff₀ pos, div_le_iff₀ pos]
  exact ⟨by linarith, by linarith, by linarith, by linarith, by linarith, by linarith⟩

/-- On the positive support, exponent code lengths are 3 for hits and 11 for
escapes. Their Kraft sum bounds the entropy even if some symbols never occur. -/
theorem shannon_gap {n : ℕ} (hn : n ≤ 256) (s : Finset (Fin n)) (hs : s.card ≤ 7)
    (p : Fin n → ℝ) (hp : ∀ i, 0 < p i) (mass : ∑ i, p i = 1) :
    let hit := ∑ i ∈ s, p i
    let H := ∑ i, p i * (-logBase 2 (p i))
    0 ≤ tbeBits 16 hit - (8 + H) ∧ tbeBits 16 hit - (8 + H) = 11 - 8 * hit - H := by
  classical
  let L (i : Fin n) : ℝ := if i ∈ s then 3 else 11
  have kraft : ∑ i, (2 : ℝ) ^ (-L i) ≤ 1 := by
    have term (i : Fin n) : (2 : ℝ) ^ (-L i) ≤
        (if i ∈ s then (1 : ℝ) / 8 else 0) + 1 / 2048 := by
      by_cases h : i ∈ s <;> norm_num [L, h]
    apply (sum_le_sum fun i _ => term i).trans
    simp only [sum_add_distrib, sum_ite_mem, univ_inter, sum_const, nsmul_eq_mul,
      card_univ, Fintype.card_fin]
    have hn' : (n : ℝ) ≤ 256 := by exact_mod_cast hn
    have hs' : (s.card : ℝ) ≤ 7 := by exact_mod_cast hs
    linarith
  have term (i : Fin n) : p i * L i = 11 * p i - 8 * (if i ∈ s then p i else 0) := by
    by_cases h : i ∈ s <;> simp [L, h] <;> ring
  have bound := entropy_le_kraft_length p L hp mass kraft
  simp only [term, sum_sub_distrib, ← mul_sum, sum_ite_mem, univ_inter, mass, mul_one] at bound
  dsimp only
  rw [tbe_affine]
  constructor <;> linarith

end TripleBitmap

section NarrowLanes

/-- All lanes contribute their low planes. A set overflow bit selects a literal byte. -/
def encodeLane (m : ℕ) (x : Int8) : BitVec m × Option Int8 :=
  let low := BitVec.ofInt m x.toInt
  (low, if low.toInt = x.toInt then none else some x)

/-- Reconstruct a signed integer lane from its `m`-bit low plane and optional overflow byte. -/ def decodeLane {m : ℕ} (packet : BitVec m × Option Int8) : ℤ :=
  match packet.2 with
  | none => packet.1.toInt
  | some x => x.toInt

theorem int8_zero_ulp (m : ℕ) (x : Int8) : decodeLane (encodeLane m x) = x.toInt := by
  by_cases h : (BitVec.ofInt m x.toInt).toInt = x.toInt
  · simp only [encodeLane, h, ite_true, decodeLane]
  · simp only [encodeLane, h, ite_false, decodeLane]

theorem narrow_fits {m : ℕ} (hm : 0 < m) (x : Int8) :
    (encodeLane m x).2 = none ↔ -2 ^ (m - 1) ≤ x.toInt ∧ x.toInt < 2 ^ (m - 1) := by
  constructor
  · intro h
    have eq := int8_zero_ulp m x
    change (match (encodeLane m x).2 with
      | none => (BitVec.ofInt m x.toInt).toInt
      | some v => v.toInt) = x.toInt at eq
    rw [h] at eq
    rw [← eq]
    exact ⟨BitVec.le_toInt _, BitVec.toInt_lt⟩
  · rintro ⟨lo, hi⟩
    simp [encodeLane, BitVec.toInt_ofInt_eq_self hm lo hi]

/-- Any ordered block consumer, including a rounded dot, sees the same scale and lanes. -/
theorem k32_consumer_identity {α : Type*} (consume : BitVec 16 → (Fin 32 → ℤ) → α)
    (scale : BitVec 16) (xs : Fin 32 → Int8) (m : ℕ) :
    consume scale (fun i => decodeLane (encodeLane m (xs i))) =
      consume scale (fun i => (xs i).toInt) := by simp only [int8_zero_ulp]

/-- Wire byte footprint per K32 block at narrow width `m` and narrow-hit fraction `q`. -/ def blockBytes (m q : ℝ) : ℝ := 2 + 4 * m + 4 + 32 * (1 - q)

theorem k32_wire_bytes (m : ℕ) (xs : Fin 32 → Int8) :
    let misses := (univ.filter fun i => ((encodeLane m (xs i)).2).isSome).card
    blockBytes m ((32 - (misses : ℝ)) / 32) = 2 + 4 * (m : ℝ) + 4 + misses := by
  dsimp only [blockBytes]
  ring

theorem narrow_break_even (m q : ℝ) : blockBytes m q < 34 ↔ (m + 1) / 8 < q := by
  unfold blockBytes
  constructor <;> intro h <;> linarith

theorem four_five_bit_gates (q : ℝ) :
    (blockBytes 4 q < 34 ↔ 5 / 8 < q) ∧ (blockBytes 5 q < 34 ↔ 3 / 4 < q) := by
  norm_num [narrow_break_even]

theorem heavy_tail_band (q : ℝ) :
    (0.15 ≤ 1 - blockBytes 4 q / 34 ∧ 1 - blockBytes 4 q / 34 ≤ 0.28) ↔
      0.784375 ≤ q ∧ q ≤ 0.9225 := by
  unfold blockBytes
  constructor <;> rintro ⟨lo, hi⟩ <;> constructor <;> linarith

end NarrowLanes

section FusedRoofline

/-- Perfect overlap, register consumption, one shared compute service budget. -/
noncomputable def fused (bytes bw g d rate : ℝ) : ℝ := max (bytes / bw) ((g + d) / rate)

/-- Spare compute operations per weight available under memory bandwidth `bw`. -/ noncomputable def spare (bytes bw g rate : ℝ) : ℝ := bytes / bw * rate - g

theorem hide_iff (bytes bw g d rate : ℝ) (hr : 0 < rate) :
    fused bytes bw g d rate = bytes / bw ↔ d ≤ spare bytes bw g rate := by
  rw [fused, max_eq_left_iff, div_le_iff₀ hr, spare]
  constructor <;> intro h <;> linarith

theorem beat_raw_memory_iff (raw bytes bw g d rate : ℝ) (hb : 0 < bw) (hr : 0 < rate) :
    fused bytes bw g d rate < raw / bw ↔ bytes < raw ∧ d < spare raw bw g rate := by
  rw [fused, max_lt_iff, div_lt_div_iff_of_pos_right hb, div_lt_iff₀ hr, spare]
  constructor <;> rintro ⟨a, b⟩ <;> exact ⟨a, by linarith⟩

/-- At p = 39/40 a weight costs 1.4 B. A fully eligible 12.50 ms stream takes 8.75 ms. -/
theorem sm86_bf16_budget (d : ℝ) :
    (fused (tbeBits 16 (39/40) / 8) 875.3 2 d 37300 = 1.4 / 875.3 ↔
      d ≤ 504694 / 8753) ∧ (12.50 : ℝ) * (tbeBits 16 (39/40) / 16) = 8.75 := by
  norm_num [tbeBits, fused, max_eq_left_iff, div_le_iff₀]
  constructor <;> intro h <;> linarith

theorem f32_router_budgets (d : ℝ) :
    let bytes := tbeBits 32 (39/40) / 8
    (fused bytes 875.3 2 d 37300 = bytes / 875.3 ↔ d ≤ 1250694 / 8753) ∧
    (fused bytes 806.7 2 d 11760 = bytes / 806.7 ↔ d ≤ 127902 / 2689) := by
  dsimp only
  rw [hide_iff _ _ _ _ _ (by norm_num), hide_iff _ _ _ _ _ (by norm_num)]
  norm_num [spare, tbeBits]

/-- Physical footprint of two indexers per layer and of the entire PLE table. -/
theorem bf16_indexer_ple_footprints :
    let bytes := tbeBits 16 (39/40) / 8
    (2 * 12 * 640 * 2560 : ℝ) * bytes = 55050240 ∧
    (320001536 * 160 : ℝ) * 2 = 102400491520 ∧
    (320001536 * 160 : ℝ) * bytes = 71680344064 ∧
    spare bytes 875.3 0 37300 = 522200 / 8753 ∧
    spare bytes 806.7 2 11760 = 49502 / 2689 := by
  norm_num [spare, tbeBits]

/-- 28 hits in 32 lanes at m=4 give 26 B. A shared decode is paid once over M rows. -/
theorem sm86_q8_m1_to_m8 (M d : ℝ) (lo : 1 ≤ M) (hi : M ≤ 8) :
    let bytes := blockBytes 4 (28/32) / 32
    let budget := spare bytes 875.3 (2*M) 77500
    (fused bytes 875.3 (2*M) d 77500 = bytes / 875.3 ↔ d ≤ budget) ∧
    979279 / 17506 ≤ budget ∧ budget ≤ 979279 / 17506 + 14 := by
  dsimp only
  refine ⟨hide_iff _ _ _ _ _ (by norm_num), ?_, ?_⟩ <;>
    unfold spare blockBytes <;> linarith

theorem gfx906_q8_and_ple_budgets (d : ℝ) :
    (fused (26/32) 806.7 16 d 47030 = (26/32) / 806.7 ↔ d ≤ 1012187 / 32268) ∧
    (fused 1.4 806.7 0 d 11760 = 1.4 / 806.7 ↔ d ≤ 54880 / 2689) ∧
    spare 26 806.7 (1 + 11 * 1) (91.85 * 64 * 0.28) = 8278588 / 201675 ∧
    spare 26 806.7 (1 + 11 * 8) (91.85 * 64 * 0.55) = 613241 / 40335 := by
  rw [hide_iff _ _ _ _ _ (by norm_num), hide_iff _ _ _ _ _ (by norm_num)]
  norm_num [spare]

end FusedRoofline

section Obstructions

theorem spread_expands (p : ℝ) : 16 < tbeBits 16 p ↔ p < 3 / 8 := by
  rw [tbe_affine]
  constructor <;> intro h <;> linarith

theorem uniform_exponents :
    tbeBits 16 (7/256) = 601/32 ∧ (tbeBits 16 (7/256) - 16) / 16 = 89/512 := by
  norm_num [tbeBits]

theorem all_escape_worst (p : ℝ) (h : 0 ≤ p) :
    tbeBits 16 p ≤ tbeBits 16 0 ∧ tbeBits 16 0 = 19 ∧ tbeBits 16 0 / 16 - 1 = 0.1875 := by
  simp only [tbe_affine]
  exact ⟨by linarith, by norm_num, by norm_num⟩

/-- In a one-bit-per-step SIMT traversal, a long lane keeps the warp active. -/
theorem huffman_warp_waste (short long : ℕ) (h : short < long) :
    32 * max short long - (31 * short + long) = 31 * (long - short) ∧
    0 < 32 * max short long - (31 * short + long) := by
  rw [max_eq_right h.le]
  omega

theorem huffman_table_obstruction (n raw mean tableBits : ℝ) :
    n * raw ≤ n * mean + tableBits ↔ n * (raw - mean) ≤ tableBits := by
  rw [mul_sub]
  constructor <;> intro h <;> linarith

theorem low_crest_boundary (q : ℝ) :
    (34 < blockBytes 4 q ↔ q < 5/8) ∧ blockBytes 4 (5/8) = 34 := by
  unfold blockBytes
  constructor
  · constructor <;> intro h <;> linarith
  · norm_num

/-- Any positive net charge on the saturated VALU regresses, even with zero new bytes. -/
theorem gfx906_valu_regression (raw bytes bw g d rate : ℝ) (hr : 0 < rate)
    (saturated : raw / bw ≤ g / rate) (extra : 0 < d) :
    fused raw bw g 0 rate < fused bytes bw g d rate ∧
    (let r : ℝ := 91.85 * 64 * 0.55
     fused 18 806.7 (57 + 11*8) 0 r < fused (0.7*18) 806.7 (57 + 11*8) 1 r ∧
     fused 26.25 806.7 (28 + 14*8) 0 r < fused (0.7*26.25) 806.7 (28 + 14*8) 1 r) := by
  constructor
  · simp only [fused, add_zero, max_eq_right saturated]
    exact lt_of_lt_of_le ((div_lt_div_iff_of_pos_right hr).2 (by linarith)) (le_max_right _ _)
  · norm_num [fused, max_def]

end Obstructions

end MLResearch.QFNZeroULPLosslessEntropyWeightDecode
