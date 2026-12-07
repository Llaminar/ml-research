/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.MI50UnpackAmortizationAndSlab
import Batteries.Tactic.OpenPrivate

/-!
# Bit-exact codebook grid decoding

Track 36 compares register programs for the five magnitude grids and the signed IQ1 grid
at Llaminar revision `b175b9e5`. The scalar reference, wide table literals, and device
contribution program come from the MI50 module. The compact IQ1 and sign ROM literals
come independently from `IQQuantTables.h`.
-/

namespace MLResearch.CodebookGridVQOpt

open Finset
open MI50UnpackAmortizationAndSlab
open private iq2sBytes iq2xsBytes iq2xxsBytes iq3sBytes iq3xxsBytes iq1sBytes
  Chunk gridByte chunkByte lookupByte signedLane signByte field restoreParity byteAt unpack_pack commitWord
  from MLResearch.MI50UnpackAmortizationAndSlab

/-- One unsigned byte of a packed grid word. -/
abbrev Byte := BitVec 8

/-- Little-endian base-256 expansion of four natural digits. -/
def radix (d : Fin 4 → ℕ) := d 0 + 256*d 1 + 65536*d 2 + 16777216*d 3

/-- Pack four bytes into a little-endian 32-bit register. -/
def pack (d : Fin 4 → Byte) : Word := d 3 ++ d 2 ++ d 1 ++ d 0

private theorem lane_pack (d : Fin 4 → Byte) (j : Fin 4) : byteAt (pack d) j = d j :=
  unpack_pack (fun b => Int8.ofBitVec (d b)) j

private theorem pack_nat (d : Fin 4 → Byte) : (pack d).toNat = radix (fun j => (d j).toNat) := by
  have step {n : ℕ} (a : BitVec n) (b : Byte) :
      (a ++ b).toNat = a.toNat*256 + b.toNat := by
    rw [BitVec.toNat_append, ← Nat.shiftLeft_add_eq_or_of_lt b.isLt, Nat.shiftLeft_eq]
  simp only [pack, step, radix]
  ring

/-- Pack four unsigned magnitudes in the range 0 through 127. -/
def mag (v : Fin 4 → Fin 128) := pack fun j => BitVec.ofNat 8 (v j)
/-- Expand four boolean signs to the corresponding all-zero or all-one byte masks. -/
def flags (s : Fin 4 → Bool) := pack fun j => if s j then 255 else 0
/-- Bitwise selection with the first word as mask. -/
def mux (m y x : Word) := (m &&& y) ||| (~~~m &&& x)
/-- Packed zero-safe negation with one guard bit in each byte. -/
def guardNeg (x : Word) := (0x80808080 - x) ^^^ 0x80808080
/-- Select between the input word and its guarded negation. -/
def sneg (x m : Word) := mux m (guardNeg x) x
private def signed (v : Fin 4 → Fin 128) (s : Fin 4 → Bool) (j : Fin 4) : ℤ :=
  if s j then -(v j).val else (v j).val

/-- Every base-256 subtraction digit fits, including the guard digit for zero. -/
theorem guard_digits (v : Fin 4 → Fin 128) :
    0x80808080 - radix (fun j => (v j).val) = radix (fun j => 128-(v j).val) ∧
    ∀ j, 1 ≤ 128-(v j).val ∧ 128-(v j).val ≤ 128 ∧ ((v j).val = 0 → 128-(v j).val = 128) := by
  constructor
  · dsimp only [radix]
    have := (v 0).isLt
    have := (v 1).isLt
    have := (v 2).isLt
    have := (v 3).isLt
    omega
  · intro j
    have := (v j).isLt
    omega

private theorem nat_mag (v : Fin 4 → Fin 128) : (mag v).toNat = radix (fun j => (v j).val) := by
  rw [mag, pack_nat]
  congr 1
  funext j
  exact Nat.mod_eq_of_lt (lt_trans (v j).isLt (by decide))

/-- The whole-word guard/XOR delivers four independent modular byte negations. -/
theorem guard_neg_word (v : Fin 4 → Fin 128) :
    guardNeg (mag v) = pack (fun j => BitVec.ofInt 8 (-(v j).val : ℤ)) := by
  let d (j : Fin 4) := BitVec.ofNat 8 (128-(v j).val)
  have h : 0x80808080 - mag v = pack d := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_sub, nat_mag, pack_nat]
    have hd (j : Fin 4) : (d j).toNat = 128-(v j).val := Nat.mod_eq_of_lt (by omega)
    simp only [hd, ← (guard_digits v).1]
    have := (v 0).isLt
    have := (v 1).isLt
    have := (v 2).isLt
    have := (v 3).isLt
    change (4294967296 - radix _ + 2155905152) % 4294967296 = _
    dsimp only [radix]
    omega
  have hb : ∀ u : Fin 128, BitVec.ofNat 8 (128-u.val) ^^^ 128 = BitVec.ofInt 8 (-(u.val : ℤ)) := by
    decide +kernel
  rw [guardNeg, h, show (0x80808080 : Word) = pack (fun _ => 128) from rfl]
  unfold pack
  repeat rw [BitVec.xor_append]
  simp only [d, hb]

private theorem mux_pack (s : Fin 4 → Bool) (y x : Fin 4 → Byte) :
    mux (flags s) (pack y) (pack x) = pack (fun j => if s j then y j else x j) := by
  have byteMux (b : Bool) (a c : Byte) :
      ((if b then 255 else 0) &&& a) ||| (~~~(if b then 255 else 0) &&& c) =
      if b then a else c := by cases b <;> simp <;> exact BitVec.allOnes_and
  unfold mux flags pack
  repeat rw [BitVec.not_append]
  repeat rw [BitVec.and_append]
  repeat rw [BitVec.or_append]
  simp only [byteMux]

/-- Selecting the guard complement with byte masks gives signed two's-complement lanes. -/
theorem sneg_signed (v : Fin 4 → Fin 128) (s : Fin 4 → Bool) :
    sneg (mag v) (flags s) = pack (fun j => BitVec.ofInt 8 (signed v s j)) ∧
    ∀ j, (byteAt (sneg (mag v) (flags s)) j).toInt = signed v s j := by
  have h : sneg (mag v) (flags s) = pack (fun j => BitVec.ofInt 8 (signed v s j)) := by
    rw [sneg, guard_neg_word, mag, mux_pack]
    congr 1
    funext j
    cases hs : s j <;> simp [signed, hs]
  refine ⟨h, fun j => ?_⟩
  rw [h, lane_pack]
  have := (v j).isLt
  apply BitVec.toInt_ofInt_eq_self (by decide) <;> unfold signed <;> split <;> omega

/-- With strictly positive digits the biased subtraction alone forms the complement. -/
theorem positive_neg_word (v : Fin 4 → Fin 128) (pos : ∀ j, 0 < (v j).val) (s : Fin 4 → Bool) :
    0x01010100 - mag v = pack (fun j => BitVec.ofNat 8 (256-(v j).val)) ∧
    mux (flags s) (0x01010100 - mag v) (mag v) = sneg (mag v) (flags s) := by
  have h : 0x01010100 - mag v = pack (fun j => BitVec.ofNat 8 (256-(v j).val)) := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_sub, nat_mag, pack_nat]
    have hd (j : Fin 4) : (BitVec.ofNat 8 (256-(v j).val)).toNat = 256-(v j).val :=
      Nat.mod_eq_of_lt (by have := pos j; omega)
    simp only [hd]
    change (4294967296 - radix _ + 16843008) % 4294967296 = _
    dsimp only [radix]
    have := pos 0
    have := pos 1
    have := pos 2
    have := pos 3
    have := (v 0).isLt
    have := (v 1).isLt
    have := (v 2).isLt
    have := (v 3).isLt
    omega
  have hb : ∀ u : Fin 128, BitVec.ofNat 8 (256-u.val) = BitVec.ofInt 8 (-(u.val : ℤ)) := by
    decide +kernel
  exact ⟨h, by simp only [sneg, guard_neg_word, h, hb]⟩

private def spread (s : Fin 16) : Word := (BitVec.ofNat 32 s * 0x00204081) &&& 0x01010101
private def nibbleSigns (s : Fin 16) (j : Fin 4) := s.val.testBit j.val

/-- Both selector instructions on the operands used here, with byte-zero first. -/
private def amdPerm (d : Word) := pack fun j =>
  ((0x0000ff00 : Word).extractLsb' (8*(byteAt d j).toNat) 8)
private def smPrmt (t : Word) := pack fun j =>
  let selector := field 0xba98 (4*j.val) 4
  if t.getLsbD (8*(selector%8)+7) then 255 else 0

/-- Multiply/scatter places the nibble in byte-low bits. AMD byte selection and
generic PTX sign replication yield the same four full-byte predicates. -/
theorem nibble_mask_programs (s : Fin 16) :
    (∀ j, byteAt (spread s) j = (BitVec.ofBool (nibbleSigns s j)).setWidth 8) ∧
    255 * spread s = flags (nibbleSigns s) ∧ amdPerm (spread s) = flags (nibbleSigns s) ∧
    smPrmt (BitVec.ofNat 32 s * 0x10204080) = flags (nibbleSigns s) := by
  decide +revert +kernel

private def dot (w a : Word) := ∑ j : Fin 4, (byteAt w j).toInt * (byteAt a j).toInt

private theorem sum_bound {n : ℕ} (w a : Fin n → ℤ) (hw : ∀ j, |w j| ≤ 127)
    (ha : ∀ j, |a j| ≤ 128) : ∑ j, |w j * a j| ≤ (n : ℤ)*16256 := by
  calc
    _ ≤ ∑ _ : Fin n, (127*128 : ℤ) := sum_le_sum fun j _ => by
      rw [abs_mul]
      exact mul_le_mul (hw j) (ha j) (abs_nonneg _) (by decide)
    _ = _ := by simp

/-- The two masked dots subtract exactly, including with a modular initial accumulator.
The absolute product budgets cover every partial sum in K4 and K32. -/
theorem dot4_sign_split_exact (v : Fin 4 → Fin 128) (s : Fin 4 → Bool) (a acc : Word) :
    let x := mag v
    let m := flags s
    let p := dot (x &&& ~~~m) a
    let n := dot (x &&& m) a
    dot (sneg x m) a = p-n ∧
    acc + BitVec.ofInt 32 (dot (sneg x m) a) = acc + BitVec.ofInt 32 p - BitVec.ofInt 32 n ∧
    ∑ j, |signed v s j * (byteAt a j).toInt| ≤ 65024 ∧
    (∀ w b : Fin 32 → ℤ, (∀ j, |w j| ≤ 127) → (∀ j, |b j| ≤ 128) →
      ∑ j, |w j * b j| ≤ 520192) ∧ 520192 < (2^31 : ℤ) := by
  intro x m p n
  have z : pack (fun _ => 0) = 0#32 := rfl
  have pm : x &&& ~~~m = pack (fun j => if s j then 0 else BitVec.ofNat 8 (v j)) := by
    have he := mux_pack s (fun _ => 0) (fun j => BitVec.ofNat 8 (v j))
    rw [mux, z, BitVec.and_zero (x := flags s), BitVec.zero_or, BitVec.and_comm] at he
    exact he
  have nm : x &&& m = pack (fun j => if s j then BitVec.ofNat 8 (v j) else 0) := by
    have he := mux_pack s (fun j => BitVec.ofNat 8 (v j)) (fun _ => 0)
    rw [mux, z, BitVec.and_zero (x := ~~~flags s), BitVec.or_zero, BitVec.and_comm] at he
    exact he
  have val : ∀ u : Fin 128, (BitVec.ofNat 8 u).toInt = (u.val : ℤ) := by decide +kernel
  have he : dot (sneg x m) a = p-n := by
    simp only [p, n, dot, pm, nm, lane_pack, ← sum_sub_distrib]
    apply sum_congr rfl
    intro j _
    rw [(sneg_signed v s).2]
    cases hs : s j <;> simp [signed, hs, val]
  refine ⟨he, by rw [he, sub_eq_add_neg p n, BitVec.ofInt_add, BitVec.ofInt_neg, BitVec.sub_eq_add_neg, BitVec.add_assoc], ?_, fun w b => sum_bound w b,
    by decide⟩
  apply sum_bound
  · intro j
    have := (v j).isLt
    rw [abs_le]
    unfold signed
    split <;> omega
  · intro j
    exact abs_le.mpr ⟨(byteAt a j).le_toInt, by have := (byteAt a j).toInt_lt; omega⟩

private def rom (i : Fin 128) : Byte := BitVec.ofNat 8
  (0xff7e7dfc7bfaf97877f6f574f37271f06feeed6ceb6a69e8e76665e463e2e1605fdedd5cdb5a59d8d75655d453d2d150cf4e4dcc4bcac94847c6c544c34241c03fbebd3cbb3a39b8b73635b433b2b130af2e2dac2baaa92827a6a524a32221a09f1e1d9c1b9a991817969514931211900f8e8d0c8b0a09888706058403828100 >>> (8*i.val))

/-- Restore even parity from the low seven selector bits. -/
def restore (z : Byte) :=
  let low := z &&& 127
  low ||| ((low.cpop &&& 1) <<< 7)

/-- Authentication of the literal 128-byte sign ROM by even parity synthesis. -/
theorem parity_rom (i : Fin 128) : rom i = restore (BitVec.ofNat 8 i) := by decide +revert +kernel

private def foldBits {n : ℕ} (low : BitVec n) :=
  let p := low ^^^ (low >>> 4)
  let q := p ^^^ (p >>> 2)
  q ^^^ (q >>> 1)

private def packedPred (w : Word) := foldBits (w &&& 0x7f7f7f7f) &&& 0x01010101

private theorem fold_lane (w : Word) (j : Fin 4) :
    (packedPred w).getLsbD (8*j.val) = (foldBits (byteAt w j &&& 127)).getLsbD 0 := by
  fin_cases j <;>
    simp only [packedPred, foldBits, byteAt, BitVec.getLsbD_and, BitVec.getLsbD_xor,
      BitVec.getLsbD_ushiftRight, BitVec.getLsbD_extractLsb'] <;>
    simp +decide

private def restoredWord (w : Word) := pack fun j =>
  (byteAt w j &&& 127) ||| (if (packedPred w).getLsbD (8*j.val) then 128 else 0)

private theorem word_eta (w : Word) : pack (byteAt w) = w := by
  unfold pack byteAt
  rw [BitVec.extractLsb'_append_extractLsb'_eq_extractLsb' (by decide),
    BitVec.extractLsb'_append_extractLsb'_eq_extractLsb' (by decide),
    BitVec.extractLsb'_append_extractLsb'_eq_extractLsb' (by decide)]
  exact BitVec.extractLsb'_eq_self

/-- Scalar parity completion is unique and idempotent. The packed XOR fold obtains
the same predicates in parallel, and a byte mask preserves unselected metadata. -/
theorem restore_parity_unique (z : Byte) (w : Word) (s : Fin 4 → Bool) :
    (restore z).cpop.toNat % 2 = 0 ∧ (restore z &&& 127) = (z &&& 127) ∧
    (∀ y : Byte, y.cpop.toNat % 2 = 0 → y &&& 127 = z &&& 127 → y = restore z) ∧
    restore (restore z) = restore z ∧
    (∀ j, (packedPred w).getLsbD (8*j.val) = ((byteAt w j &&& 127).cpop.getLsbD 0)) ∧
    ∀ j, byteAt (mux (flags s) (restoredWord w) w) j =
      if s j then restore (byteAt w j) else byteAt w j := by
  have scalar : ∀ x : Byte, (restore x).cpop.toNat % 2 = 0 ∧
      restore x &&& 127 = x &&& 127 ∧ restore (restore x) = restore x ∧
      (foldBits (x &&& 127)).getLsbD 0 = (x &&& 127).cpop.getLsbD 0 ∧
      (x &&& 127 ||| (if (x &&& 127).cpop.getLsbD 0 then 128 else 0)) = restore x := by decide +kernel
  have fixed : ∀ y : Byte, y.cpop.toNat % 2 = 0 → restore y = y := by decide +kernel
  have pred (j : Fin 4) := (fold_lane w j).trans (scalar _).2.2.2.1
  refine ⟨(scalar z).1, (scalar z).2.1, ?_, (scalar z).2.2.1, pred, ?_⟩
  · intro y hy hlow
    rw [← fixed y hy, restore, hlow]
    rfl
  · intro j
    conv_lhs => arg 1; arg 3; rw [← word_eta w]
    rw [restoredWord, mux_pack, lane_pack, pred, (scalar _).2.2.2.2]

/-! Sixteen adjacent compact entries occupy one literal, little-endian. -/

private def entryField (c : ℕ) (row : ℕ) := BitVec.ofNat 16 (c >>> (16*row))
private def twoBits (c : ℕ) (row j : ℕ) := (entryField c row).extractLsb' (2*j) 2

private structure MirrorChunk where
  compact : ℕ
  wide : Chunk [0,1,255]
  lanes : ∀ row : Fin 16, ∀ j : Fin 8,
    let t := twoBits compact row j
    t ≠ 2 ∧ t.signExtend 8 = BitVec.ofNat 8 (chunkByte wide.val ⟨8*row.val+j.val, by omega⟩)

private def chunks : Array MirrorChunk := #[
  ⟨0xff10ff01ff03ff0cff30ffd5ffd7ffddffdfffc0ffccfff5fff7fff0fffdffff,
   ⟨0xffffffff00010000ffffffff00000001ffffffff000000ffffffffff0000ff00ffffffff00ff0000ffffffffff010101ffffffffff0101ffffffffffff01ff01ffffffffff01ffffffffffffff000000ffffffffff00ff00ffffffffffff0101ffffffffffff01ffffffffffffff0000ffffffffffffff01ffffffffffffffff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xfcc5fcc4fcc1fcc3fcccfcf0fcf3ff55ff57ff5dff5fff40ff75ff77ff7dff7f,
   ⟨0xffffff00ff000101ffffff00ff000100ffffff00ff000001ffffff00ff0000ffffffff00ff00ff00ffffff00ffff0000ffffff00ffff00ffffffffff01010101ffffffff010101ffffffffff0101ff01ffffffff0101ffffffffffff01000000ffffffff01ff0101ffffffff01ff01ffffffffff01ffff01ffffffff01ffffff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xfc50fc41fc43fc4cfc70fc17fc11fc13fc1cfc05fc00fc0dfc34fc31fc3cfcd0,
   ⟨0xffffff0001010000ffffff0001000001ffffff00010000ffffffff000100ff00ffffff0001ff0000ffffff00000101ffffffff0000010001ffffff00000100ffffffff000001ff00ffffff0000000101ffffff0000000000ffffff000000ff01ffffff0000ff0100ffffff0000ff0001ffffff0000ffff00ffffff00ff010000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xfd7dfd7ffd14fd13fd04fd0cfd30fdd5fdd7fdddfddffdc0fdf5fdf7fdfdfdff,
   ⟨0xffffff0101ffff01ffffff0101ffffffffffff0100010100ffffff01000100ffffffff0100000100ffffff010000ff00ffffff0100ff0000ffffff01ff010101ffffff01ff0101ffffffff01ff01ff01ffffff01ff01ffffffffff01ff000000ffffff01ffff0101ffffff01ffff01ffffffff01ffffff01ffffff01ffffffff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xf300f334f33cf3d0f3c1f3c3f3ccfd55fd57fd5dfd5ffd44fd40fd4cfd75fd77,
   ⟨0xffff00ff00000000ffff00ff00ff0100ffff00ff00ffff00ffff00ffff010000ffff00ffff000001ffff00ffff0000ffffff00ffff00ff00ffffff0101010101ffffff01010101ffffffff010101ff01ffffff010101ffffffffff0101000100ffffff0101000000ffffff010100ff00ffffff0101ff0101ffffff0101ff01ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xf030f03ff0d4f0c5f0c7f0c0f0f1f0f0f0f3f0fcf350f344f34cf310f313f305,
   ⟨0xffff000000ff0000ffff000000ffffffffff0000ff010100ffff0000ff000101ffff0000ff0001ffffff0000ff000000ffff0000ffff0001ffff0000ffff0000ffff0000ffff00ffffff0000ffffff00ffff00ff01010000ffff00ff01000100ffff00ff0100ff00ffff00ff00010000ffff00ff000100ffffff00ff00000101, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xf047f040f04cf07cf015f017f010f01df01ff004f001f000f003f00cf00ff035,
   ⟨0xffff0000010001ffffff000001000000ffff00000100ff00ffff000001ffff00ffff000000010101ffff0000000101ffffff000000010000ffff00000001ff01ffff00000001ffffffff000000000100ffff000000000001ffff000000000000ffff0000000000ffffff00000000ff00ffff00000000ffffffff000000ff0101, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xf11cf11ff107f100f10df10ff133f13cf1c4f1c3f054f051f050f053f05cf045,
   ⟨0xffff00010001ff00ffff00010001ffffffff0001000001ffffff000100000000ffff00010000ff01ffff00010000ffffffff000100ff00ffffff000100ffff00ffff0001ff000100ffff0001ff0000ffffff000001010100ffff000001010001ffff000001010000ffff0000010100ffffff00000101ff00ffff000001000101, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xf730f7d5f7d7f7ddf7dff7c0f7f5f7f7f7fdf7fff144f143f14cf170f114f111,
   ⟨0xffff01ff00ff0000ffff01ffff010101ffff01ffff0101ffffff01ffff01ff01ffff01ffff01ffffffff01ffff000000ffff01ffffff0101ffff01ffffff01ffffff01ffffffff01ffff01ffffffffffffff000101000100ffff0001010000ffffff00010100ff00ffff000101ff0000ffff000100010100ffff000100010001, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xf4c4f4c3f4ccf4f0f755f757f75df75ff740f775f777f77df77ff710f701f70c,
   ⟨0xffff0100ff000100ffff0100ff0000ffffff0100ff00ff00ffff0100ffff0000ffff01ff01010101ffff01ff010101ffffff01ff0101ff01ffff01ff0101ffffffff01ff01000000ffff01ff01ff0101ffff01ff01ff01ffffff01ff01ffff01ffff01ff01ffffffffff01ff00010000ffff01ff00000001ffff01ff0000ff00, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xf5fdf5fff450f444f441f443f44cf414f413f41cf400f40cf40ff43cf4d0f4d3,
   ⟨0xffff0101ffffff01ffff0101ffffffffffff010001010000ffff010001000100ffff010001000001ffff0100010000ffffff01000100ff00ffff010000010100ffff0100000100ffffff01000001ff00ffff010000000000ffff01000000ff00ffff01000000ffffffff010000ffff00ffff0100ff010000ffff0100ff0100ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xf577f570f57df57ff510f51cf504f50cf530f5d5f5d7f5ddf5dff5c0f5f5f5f7,
   ⟨0xffff010101ff01ffffff010101ff0000ffff010101ffff01ffff010101ffffffffff010100010000ffff01010001ff00ffff010100000100ffff01010000ff00ffff010100ff0000ffff0101ff010101ffff0101ff0101ffffff0101ff01ff01ffff0101ff01ffffffff0101ff000000ffff0101ffff0101ffff0101ffff01ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xcf00cf0fcf33cf3ccfd0cfd3cfc4cfc3cfcccfcff555f557f55df55ff540f575,
   ⟨0xff00ffff00000000ff00ffff0000ffffff00ffff00ff00ffff00ffff00ffff00ff00ffffff010000ff00ffffff0100ffff00ffffff000100ff00ffffff0000ffff00ffffff00ff00ff00ffffff00ffffffff010101010101ffff0101010101ffffff01010101ff01ffff01010101ffffffff010101000000ffff010101ff0101, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xcccdcccfccf4ccf1ccf3ccfccf50cf5ccf41cf43cf4ccf14cf10cf13cf1ccf07,
   ⟨0xff00ff00ff00ff01ff00ff00ff00ffffff00ff00ffff0100ff00ff00ffff0001ff00ff00ffff00ffff00ff00ffffff00ff00ffff01010000ff00ffff0101ff00ff00ffff01000001ff00ffff010000ffff00ffff0100ff00ff00ffff00010100ff00ffff00010000ff00ffff000100ffff00ffff0001ff00ff00ffff000001ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xcc10cc1fcc04cc01cc00cc03cc0dcc0ccc0fcc35cc30ccd4ccd3ccdcccc7ccc0,
   ⟨0xff00ff0000010000ff00ff000001ffffff00ff0000000100ff00ff0000000001ff00ff0000000000ff00ff00000000ffff00ff000000ff01ff00ff000000ff00ff00ff000000ffffff00ff0000ff0101ff00ff0000ff0000ff00ff00ff010100ff00ff00ff0100ffff00ff00ff01ff00ff00ff00ff0001ffff00ff00ff000000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xcd05cd07cd00cd0dcd34cd31cd3fcdd0cdc1cdc3cdcccc53cc5ccc40cc4dcc73,
   ⟨0xff00ff0100000101ff00ff01000001ffff00ff0100000000ff00ff010000ff01ff00ff0100ff0100ff00ff0100ff0001ff00ff0100ffffffff00ff01ff010000ff00ff01ff000001ff00ff01ff0000ffff00ff01ff00ff00ff00ff00010100ffff00ff000101ff00ff00ff0001000000ff00ff000100ff01ff00ff0001ff00ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xc3d1c3dcc3c4c3c7c3c0c3c3c3f4c3f1c3fccd50cd41cd43cd4ccd70cd11cd13,
   ⟨0xff0000ffff010001ff0000ffff01ff00ff0000ffff000100ff0000ffff0001ffff0000ffff000000ff0000ffff0000ffff0000ffffff0100ff0000ffffff0001ff0000ffffffff00ff00ff0101010000ff00ff0101000001ff00ff01010000ffff00ff010100ff00ff00ff0101ff0000ff00ff0100010001ff00ff01000100ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xc34fc374c373c317c310c31dc304c301c300c303c30cc335c337c331c330c33c,
   ⟨0xff0000ff0100ffffff0000ff01ff0100ff0000ff01ff00ffff0000ff000101ffff0000ff00010000ff0000ff0001ff01ff0000ff00000100ff0000ff00000001ff0000ff00000000ff0000ff000000ffff0000ff0000ff00ff0000ff00ff0101ff0000ff00ff01ffff0000ff00ff0001ff0000ff00ff0000ff0000ff00ffff00, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xc0c1c0c0c0c3c0ccc0f5c0f0c0fdc354c350c353c35cc345c344c347c340c343,
   ⟨0xff000000ff000001ff000000ff000000ff000000ff0000ffff000000ff00ff00ff000000ffff0101ff000000ffff0000ff000000ffffff01ff0000ff01010100ff0000ff01010000ff0000ff010100ffff0000ff0101ff00ff0000ff01000101ff0000ff01000100ff0000ff010001ffff0000ff01000000ff0000ff010000ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xc004c001c000c003c00dc00cc031c030c033c03cc0d5c0d7c0d0c0ddc0dfc0c4,
   ⟨0xff00000000000100ff00000000000001ff00000000000000ff000000000000ffff0000000000ff01ff0000000000ff00ff00000000ff0001ff00000000ff0000ff00000000ff00ffff00000000ffff00ff000000ff010101ff000000ff0101ffff000000ff010000ff000000ff01ff01ff000000ff01ffffff000000ff000100, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xc040c043c04cc04fc075c077c070c073c07dc07fc014c011c010c013c01cc005,
   ⟨0xff00000001000000ff000000010000ffff0000000100ff00ff0000000100ffffff00000001ff0101ff00000001ff01ffff00000001ff0000ff00000001ff00ffff00000001ffff01ff00000001ffffffff00000000010100ff00000000010001ff00000000010000ff000000000100ffff0000000001ff00ff00000000000101, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xc1d1c1dcc1c5c1c7c1c1c1c0c1f1c1f0c1f3c1fcc050c05dc05fc045c044c041,
   ⟨0xff000001ff010001ff000001ff01ff00ff000001ff000101ff000001ff0001ffff000001ff000001ff000001ff000000ff000001ffff0001ff000001ffff0000ff000001ffff00ffff000001ffffff00ff00000001010000ff0000000101ff01ff0000000101ffffff00000001000101ff00000001000100ff00000001000001, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xc114c117c110c113c11cc104c107c101c100c10cc135c137c130c133c13dc13f,
   ⟨0xff00000100010100ff000001000101ffff00000100010000ff000001000100ffff0000010001ff00ff00000100000100ff000001000001ffff00000100000001ff00000100000000ff0000010000ff00ff00000100ff0101ff00000100ff01ffff00000100ff0000ff00000100ff00ffff00000100ffff01ff00000100ffffff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xc700c70fc734c731c733c73cc7d0c7c1c7ccc154c153c140c14dc175c171c115,
   ⟨0xff0001ff00000000ff0001ff0000ffffff0001ff00ff0100ff0001ff00ff0001ff0001ff00ff00ffff0001ff00ffff00ff0001ffff010000ff0001ffff000001ff0001ffff00ff00ff00000101010100ff000001010100ffff00000101000000ff0000010100ff01ff00000101ff0101ff00000101ff0001ff00000100010101, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xc4dcc4c5c4c0c4cdc4cfc750c743c74cc770c714c711c713c71cc71fc705c707,
   ⟨0xff000100ff01ff00ff000100ff000101ff000100ff000000ff000100ff00ff01ff000100ff00ffffff0001ff01010000ff0001ff010000ffff0001ff0100ff00ff0001ff01ff0000ff0001ff00010100ff0001ff00010001ff0001ff000100ffff0001ff0001ff00ff0001ff0001ffffff0001ff00000101ff0001ff000001ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xc44cc474c415c410c41fc405c404c401c400c403c40cc437c430c433c43dc4d0,
   ⟨0xff0001000100ff00ff00010001ff0100ff00010000010101ff00010000010000ff0001000001ffffff00010000000101ff00010000000100ff00010000000001ff00010000000000ff000100000000ffff0001000000ff00ff00010000ff01ffff00010000ff0000ff00010000ff00ffff00010000ffff01ff000100ff010000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xc500c50dc50fc534c531c533c5d1c5d3c5c1c5f4c454c451c45cc447c440c44d,
   ⟨0xff00010100000000ff0001010000ff01ff0001010000ffffff00010100ff0100ff00010100ff0001ff00010100ff00ffff000101ff010001ff000101ff0100ffff000101ff000001ff000101ffff0100ff00010001010100ff00010001010001ff0001000101ff00ff000100010001ffff00010001000000ff0001000100ff01, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xdfd0dfdddfdfdfc0dff5dff7dffddfffc545c541c54cc570c514c511c51cc507,
   ⟨0xff01ffffff010000ff01ffffff01ff01ff01ffffff01ffffff01ffffff000000ff01ffffffff0101ff01ffffffff01ffff01ffffffffff01ff01ffffffffffffff00010101000101ff00010101000001ff0001010100ff00ff00010101ff0000ff00010100010100ff00010100010001ff0001010001ff00ff000101000001ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xdf57df50df5ddf5fdf40df75df77df7ddf7fdf10df1cdf04df0cdf30dfd5dfd7,
   ⟨0xff01ffff010101ffff01ffff01010000ff01ffff0101ff01ff01ffff0101ffffff01ffff01000000ff01ffff01ff0101ff01ffff01ff01ffff01ffff01ffff01ff01ffff01ffffffff01ffff00010000ff01ffff0001ff00ff01ffff00000100ff01ffff0000ff00ff01ffff00ff0000ff01ffffff010101ff01ffffff0101ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xdc11dc10dc13dc1cdc05dc07dc00dc34dc33dc3ddcd0dcc4dcc3dcccdcf0df55,
   ⟨0xff01ff0000010001ff01ff0000010000ff01ff00000100ffff01ff000001ff00ff01ff0000000101ff01ff00000001ffff01ff0000000000ff01ff0000ff0100ff01ff0000ff00ffff01ff0000ffff01ff01ff00ff010000ff01ff00ff000100ff01ff00ff0000ffff01ff00ff00ff00ff01ff00ffff0000ff01ffff01010101, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xdd0cdd30ddd5ddd7dddddddfddc0ddccddf5ddf7ddfcdc50dc44dc41dc4fdc70,
   ⟨0xff01ff010000ff00ff01ff0100ff0000ff01ff01ff010101ff01ff01ff0101ffff01ff01ff01ff01ff01ff01ff01ffffff01ff01ff000000ff01ff01ff00ff00ff01ff01ffff0101ff01ff01ffff01ffff01ff01ffffff00ff01ff0001010000ff01ff0001000100ff01ff0001000001ff01ff000100ffffff01ff0001ff0000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xd3c4d3c1d3c3d3f0dd55dd57dd5ddd5fdd40dd4cdd75dd77dd7cdd10dd04dd01,
   ⟨0xff0100ffff000100ff0100ffff000001ff0100ffff0000ffff0100ffffff0000ff01ff0101010101ff01ff01010101ffff01ff010101ff01ff01ff010101ffffff01ff0101000000ff01ff010100ff00ff01ff0101ff0101ff01ff0101ff01ffff01ff0101ffff00ff01ff0100010000ff01ff0100000100ff01ff0100000001, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xd350d35cd344d343d34cd370d311d305d307d300d30dd334d331d330d333d3d0,
   ⟨0xff0100ff01010000ff0100ff0101ff00ff0100ff01000100ff0100ff010000ffff0100ff0100ff00ff0100ff01ff0000ff0100ff00010001ff0100ff00000101ff0100ff000001ffff0100ff00000000ff0100ff0000ff01ff0100ff00ff0100ff0100ff00ff0001ff0100ff00ff0000ff0100ff00ff00ffff0100ffff010000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xd04fd074d017d010d01dd004d000d003d00cd037d030d03fd0d4d0dcd0c0d0f4,
   ⟨0xff0100000100ffffff01000001ff0100ff010000000101ffff01000000010000ff0100000001ff01ff01000000000100ff01000000000000ff010000000000ffff0100000000ff00ff01000000ff01ffff01000000ff0000ff01000000ffffffff010000ff010100ff010000ff01ff00ff010000ff000000ff010000ffff0100, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xd100d134d13cd1d0d1c4d1cdd1cfd1f0d054d051d053d05cd045d047d040d043,
   ⟨0xff01000100000000ff01000100ff0100ff01000100ffff00ff010001ff010000ff010001ff000100ff010001ff00ff01ff010001ff00ffffff010001ffff0000ff01000001010100ff01000001010001ff010000010100ffff0100000101ff00ff01000001000101ff010000010001ffff01000001000000ff010000010000ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xd7d5d7d7d7ddd7dfd7c0d7f5d7f7d7fdd7ffd145d14fd171d173d114d11cd11f,
   ⟨0xff0101ffff010101ff0101ffff0101ffff0101ffff01ff01ff0101ffff01ffffff0101ffff000000ff0101ffffff0101ff0101ffffff01ffff0101ffffffff01ff0101ffffffffffff01000101000101ff0100010100ffffff01000101ff0001ff01000101ff00ffff01000100010100ff0100010001ff00ff0100010001ffff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xd4c4d4c3d4ccd4f4d755d757d75dd75fd775d777d77dd77fd710d703d70cd730,
   ⟨0xff010100ff000100ff010100ff0000ffff010100ff00ff00ff010100ffff0100ff0101ff01010101ff0101ff010101ffff0101ff0101ff01ff0101ff0101ffffff0101ff01ff0101ff0101ff01ff01ffff0101ff01ffff01ff0101ff01ffffffff0101ff00010000ff0101ff000000ffff0101ff0000ff00ff0101ff00ff0000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xd5ffd450d453d444d441d44fd470d414d411d413d41cd400d40dd434d431d4d0,
   ⟨0xff010101ffffffffff01010001010000ff010100010100ffff01010001000100ff01010001000001ff0101000100ffffff01010001ff0000ff01010000010100ff01010000010001ff010100000100ffff0101000001ff00ff01010000000000ff0101000000ff01ff01010000ff0100ff01010000ff0001ff010100ff010000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xd575d577d57dd57fd510d504d501d50cd530d5d5d5d7d5ddd5dfd5f5d5f7d5fd,
   ⟨0xff01010101ff0101ff01010101ff01ffff01010101ffff01ff01010101ffffffff01010100010000ff01010100000100ff01010100000001ff0101010000ff00ff01010100ff0000ff010101ff010101ff010101ff0101ffff010101ff01ff01ff010101ff01ffffff010101ffff0101ff010101ffff01ffff010101ffffff01, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x3f133f1c3f053f073f003f0d3f343fd03fc13fcc3ff0d555d557d55dd55fd540,
   ⟨0x00ffffff000100ff00ffffff0001ff0000ffffff0000010100ffffff000001ff00ffffff0000000000ffffff0000ff0100ffffff00ff010000ffffffff01000000ffffffff00000100ffffffff00ff0000ffffffffff0000ff01010101010101ff010101010101ffff0101010101ff01ff0101010101ffffff01010101000000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x3cdc3cc53cc73cc13cc03ccd3cf43cf13cf33cfc3cff3f513f5c3f443f433f11,
   ⟨0x00ffff00ff01ff0000ffff00ff00010100ffff00ff0001ff00ffff00ff00000100ffff00ff00000000ffff00ff00ff0100ffff00ffff010000ffff00ffff000100ffff00ffff00ff00ffff00ffffff0000ffff00ffffffff00ffffff0101000100ffffff0101ff0000ffffff0100010000ffffff010000ff00ffffff00010001, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x3c733c7c3c153c173c103c053c043c013c003c033c0c3c353c373c303cd43cd1,
   ⟨0x00ffff0001ff00ff00ffff0001ffff0000ffff000001010100ffff00000101ff00ffff000001000000ffff000000010100ffff000000010000ffff000000000100ffff000000000000ffff00000000ff00ffff000000ff0000ffff0000ff010100ffff0000ff01ff00ffff0000ff000000ffff00ff01010000ffff00ff010001, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x3d053d003d0d3d3c3dd03dc13dc33dcc3df03c5d3c5c3c5f3c403c4d3c4f3c71,
   ⟨0x00ffff010000010100ffff010000000000ffff010000ff0100ffff0100ffff0000ffff01ff01000000ffff01ff00000100ffff01ff0000ff00ffff01ff00ff0000ffff01ffff000000ffff000101ff0100ffff000101ff0000ffff000101ffff00ffff000100000000ffff000100ff0100ffff000100ffff00ffff0001ff0001, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x330133003303330c33353337333033d433c433c033fc3d503d433d743d143d13,
   ⟨0x00ff00ff0000000100ff00ff0000000000ff00ff000000ff00ff00ff0000ff0000ff00ff00ff010100ff00ff00ff01ff00ff00ff00ff000000ff00ffff01010000ff00ffff00010000ff00ffff00000000ff00ffffffff0000ffff010101000000ffff01010000ff00ffff0101ff010000ffff010001010000ffff01000100ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x30fd30fc3354335c335f3340334d334f33743371337c331533173310331d331c,
   ⟨0x00ff0000ffffff0100ff0000ffffff0000ff00ff0101010000ff00ff0101ff0000ff00ff0101ffff00ff00ff0100000000ff00ff0100ff0100ff00ff0100ffff00ff00ff01ff010000ff00ff01ff000100ff00ff01ffff0000ff00ff0001010100ff00ff000101ff00ff00ff0001000000ff00ff0001ff0100ff00ff0001ff00, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x300f3034303130303033303c30d530d030df30c430c130c030c330cc30f530f0,
   ⟨0x00ff00000000ffff00ff000000ff010000ff000000ff000100ff000000ff000000ff000000ff00ff00ff000000ffff0000ff0000ff01010100ff0000ff01000000ff0000ff01ffff00ff0000ff00010000ff0000ff00000100ff0000ff00000000ff0000ff0000ff00ff0000ff00ff0000ff0000ffff010100ff0000ffff0000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x304c307730703073307d3014301130103013301c30043007300130003003300c,
   ⟨0x00ff00000100ff0000ff000001ff01ff00ff000001ff000000ff000001ff00ff00ff000001ffff0100ff00000001010000ff00000001000100ff00000001000000ff0000000100ff00ff00000001ff0000ff00000000010000ff0000000001ff00ff00000000000100ff00000000000000ff0000000000ff00ff00000000ff00, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x31dc31c531c731c031c331f431f031fc30553057305030453044304130403043,
   ⟨0x00ff0001ff01ff0000ff0001ff00010100ff0001ff0001ff00ff0001ff00000000ff0001ff0000ff00ff0001ffff010000ff0001ffff000000ff0001ffffff0000ff00000101010100ff0000010101ff00ff00000101000000ff00000100010100ff00000100010000ff00000100000100ff00000100000000ff0000010000ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x317c31173110311d310431013100310d310c310f31373130313d313f31d431d3,
   ⟨0x00ff000101ffff0000ff0001000101ff00ff00010001000000ff00010001ff0100ff00010000010000ff00010000000100ff00010000000000ff00010000ff0100ff00010000ff0000ff00010000ffff00ff000100ff01ff00ff000100ff000000ff000100ffff0100ff000100ffffff00ff0001ff01010000ff0001ff0100ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x3700370f3734373d37d037c537c037cc37f031513153315c3140314331753170,
   ⟨0x00ff01ff0000000000ff01ff0000ffff00ff01ff00ff010000ff01ff00ffff0100ff01ffff01000000ff01ffff00010100ff01ffff00000000ff01ffff00ff0000ff01ffffff000000ff00010101000100ff0001010100ff00ff00010101ff0000ff00010100000000ff0001010000ff00ff000101ff010100ff000101ff0000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x34cf34f534f134f034fc3750374437413743374c3770371437113713371c3707,
   ⟨0x00ff0100ff00ffff00ff0100ffff010100ff0100ffff000100ff0100ffff000000ff0100ffffff0000ff01ff0101000000ff01ff0100010000ff01ff0100000100ff01ff010000ff00ff01ff0100ff0000ff01ff01ff000000ff01ff0001010000ff01ff0001000100ff01ff000100ff00ff01ff0001ff0000ff01ff000001ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x341f3404340134003403340d340c34353430343f34d134d334dc34c734c034c3,
   ⟨0x00ff01000001ffff00ff01000000010000ff01000000000100ff01000000000000ff0100000000ff00ff01000000ff0100ff01000000ff0000ff010000ff010100ff010000ff000000ff010000ffffff00ff0100ff01000100ff0100ff0100ff00ff0100ff01ff0000ff0100ff0001ff00ff0100ff00000000ff0100ff0000ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x353335c1345434513453345c344734413440344d34743471341534113410341d,
   ⟨0x00ff010100ff00ff00ff0101ff00000100ff01000101010000ff01000101000100ff0100010100ff00ff01000101ff0000ff0100010001ff00ff01000100000100ff01000100000000ff01000100ff0100ff010001ff010000ff010001ff000100ff01000001010100ff01000001000100ff01000001000000ff01000001ff01, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xfc00fcd0ff40ff10ff00ff30ffc355035433514351335053507350035343531,
   ⟨0x0000ffffff0000000000ffffff00ff010000ffffffff01000000ffffffff00010000ffffffff00000000ffffffff00ff0000ffffffffff0000ff01010101000000ff0101010000ff00ff01010001010000ff0101000100ff00ff01010000010100ff0101000001ff00ff01010000000000ff010100ff010000ff010100ff0001, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xf740f710f170f100f040f010f000f030f0c0f370f300f3f0fd40fd30fdc0fc5,
   ⟨0x0000ffff01ff01000000ffff01ff00010000ffff000101ff0000ffff000100000000ffff000001000000ffff000000010000ffff000000000000ffff000000ff0000ffff0000ff000000ffff00ff01ff0000ffff00ff00000000ffff00ffffff0000ffffff0101000000ffffff0100ff0000ffffff01ff000000ffffff000101, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xcc40cc70cc10cc00cc30ccc0cf50cf40cf70cf00f540f510f5c0f5f0f470f40,
   ⟨0x0000ff00ff0001000000ff00ff0001ff0000ff00ff0000010000ff00ff0000000000ff00ff0000ff0000ff00ff00ff000000ff00ffff01010000ff00ffff01000000ff00ffff01ff0000ff00ffff00000000ffff010101000000ffff010100010000ffff0101ff000000ffff0101ffff0000ffff010001ff0000ffff01000000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xc010c000c030c0d0c0c0c0f0c340c310c300c330c3c0cd50cd70cd10cd00cdf,
   ⟨0x0000ff00000000010000ff00000000000000ff00000000ff0000ff000000ff010000ff000000ff000000ff000000ffff0000ff0000ff01000000ff0000ff00010000ff0000ff00000000ff0000ff00ff0000ff0000ffff000000ff00ff0101010000ff00ff0101ff0000ff00ff0100010000ff00ff0100000000ff00ff01ffff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xc5f0c440c410c400c430c4c0c700c7d0c140c110c100c130c1c0c050c040c07,
   ⟨0x0000ff000101ffff0000ff00010001000000ff00010000010000ff00010000000000ff00010000ff0000ff000100ff000000ff0001ff00000000ff0001ffff010000ff00000101000000ff00000100010000ff00000100000000ff00000100ff0000ff000001ff000000ff00000001010000ff00000001000000ff00000001ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xd010d000d030d0c0d350d300d3d0dd30ddc0dc50dc00dcd0df10dfc0c550c50,
   ⟨0x0000ff01000000010000ff01000000000000ff01000000ff0000ff010000ff000000ff0100ff01010000ff0100ff00000000ff0100ffff010000ff01ff0100ff0000ff01ff01ff000000ff01ff0001010000ff01ff0000000000ff01ff00ff010000ff01ffff00010000ff01ffffff000000ff00010101010000ff0001010000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x3c103c003c303cc03f003f30d530d450d440d400d4d0d4f0d700d100d1d0d04,
   ⟨0x000000ffff000001000000ffff000000000000ffff0000ff000000ffff00ff00000000ffffff0000000000ffffff00ff0000ff01010100ff0000ff01010001010000ff01010001000000ff01010000000000ff010100ff010000ff010100ffff0000ff0101ff00000000ff01000100000000ff010001ff010000ff0100000100, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x3000303030c030f03350334033103300333033c03d503d703d003dc03c403c7,
   ⟨0x000000ff00000000000000ff000000ff000000ff0000ff00000000ff0000ffff000000ff00ff0101000000ff00ff0100000000ff00ff0001000000ff00ff0000000000ff00ff00ff000000ff00ffff00000000ffff010101000000ffff0101ff000000ffff010000000000ffff01ff00000000ffff000100000000ffff0001ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x3400343034c03750377037f0314031103100313031d031c0305030403070301,
   ⟨0x000000ff01000000000000ff010000ff000000ff0100ff00000000ff01ff0101000000ff01ff01ff000000ff01ffffff000000ff00010100000000ff00010001000000ff00010000000000ff000100ff000000ff0001ff01000000ff0001ff00000000ff00000101000000ff00000100000000ff000001ff000000ff00000001, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0xc300cd00cc00cf00f400f100f000f300fd00fc035503500353035c03440341,
   ⟨0x00000000ff0000ff00000000ff00ff0100000000ff00ff0000000000ff00ffff00000000ffff010000000000ffff000100000000ffff000000000000ffff00ff00000000ffffff0100000000ffffff00000000ff01010101000000ff01010000000000ff010100ff000000ff0101ff00000000ff01000100000000ff01000001, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x37003100300033003d003c003f00d400d100d000d300dc00c500c400c100c0,
   ⟨0x0000000000ff01ff0000000000ff00010000000000ff00000000000000ff00ff0000000000ffff010000000000ffff000000000000ffffff00000000ff01010000000000ff01000100000000ff01000000000000ff0100ff00000000ff01ff0000000000ff00010100000000ff00010000000000ff00000100000000ff000000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x17001100100013001c001f000500040007000100000003000d000c000f0034,
   ⟨0x00000000000101ff0000000000010001000000000001000000000000000100ff000000000001ff00000000000001ffff0000000000000101000000000000010000000000000001ff0000000000000001000000000000000000000000000000ff000000000000ff01000000000000ff00000000000000ffff0000000000ff0100, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x53005c00440047004100400043004c004f0075007400700073007c00150014,
   ⟨0x00000000010100ff000000000101ff00000000000100010000000000010001ff0000000001000001000000000100000000000000010000ff000000000100ff00000000000100ffff0000000001ff01010000000001ff01000000000001ff00000000000001ff00ff0000000001ffff0000000000000101010000000000010100, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x1df01c401c701c001c301cc01f401f701f101f301fd01fc01ff005400510050,
   ⟨0x00000001ff01ffff00000001ff00010000000001ff0001ff00000001ff00000000000001ff0000ff00000001ff00ff0000000001ffff010000000001ffff01ff00000001ffff000100000001ffff00ff00000001ffffff0100000001ffffff0000000001ffffffff000000000101010000000000010100010000000001010000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x10d010c010f01350134013701310130013c01d401d701d101d001d301dd01dc,
   ⟨0x000000010000ff01000000010000ff00000000010000ffff0000000100ff01010000000100ff01000000000100ff01ff0000000100ff00010000000100ff00000000000100ffff0000000001ff01010000000001ff0101ff00000001ff01000100000001ff01000000000001ff0100ff00000001ff01ff0100000001ff01ff00, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x1750174017701710170017d011401100113011c010501040107010101000103,
   ⟨0x0000000101ff01010000000101ff01000000000101ff01ff0000000101ff00010000000101ff00000000000101ffff010000000100010100000000010001000000000001000100ff000000010001ff000000000100000101000000010000010000000001000001ff0000000100000001000000010000000000000001000000ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x7dc07c707c007cf07f407f107f007f30154015701510150015d01450140014c,
   ⟨0x000001ffff01ff00000001ffff0001ff000001ffff000000000001ffff00ffff000001ffffff0100000001ffffff0001000001ffffff0000000001ffffff00ff000000010101010000000001010101ff00000001010100010000000101010000000000010101ff0100000001010001010000000101000000000000010100ff00, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x774077d07100713071d071f07040707070107000703070c07350737073007d5,
   ⟨0x000001ff01ff0100000001ff01ffff01000001ff00010000000001ff000100ff000001ff0001ff01000001ff0001ffff000001ff00000100000001ff000001ff000001ff00000001000001ff00000000000001ff000000ff000001ff0000ff00000001ff00ff0101000001ff00ff01ff000001ff00ff0000000001ffff010101, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x4d004c404c104c004c304cc04f504f004fd04fc0754075c07470740074d074f,
   ⟨0x00000100ff01000000000100ff00010000000100ff00000100000100ff00000000000100ff0000ff00000100ff00ff0000000100ffff010100000100ffff000000000100ffffff0100000100ffffff00000001ff01010100000001ff0101ff00000001ff010001ff000001ff01000000000001ff0100ff01000001ff0100ffff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x413041c040504040407040104000403040d040c040f0434043104300433043c,
   ⟨0x00000100000100ff000001000001ff000000010000000101000001000000010000000100000001ff0000010000000001000001000000000000000100000000ff000001000000ff01000001000000ff00000001000000ffff0000010000ff01000000010000ff00010000010000ff00000000010000ff00ff0000010000ffff00, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x5c005f705f3045004440447044104400443044c04740470047c041404110410,
   ⟨0x00000101ff00000000000101ffff01ff00000101ffff00ff0000010001010000000001000100010000000100010001ff0000010001000001000001000100000000000100010000ff000001000100ff000000010001ff01000000010001ff00000000010001ffff00000001000001010000000100000100010000010000010000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x5170510051d0504050705010500050c05340537053005d405d105d005df05c5,
   ⟨0x00000101000101ff0000010100010000000001010001ff01000001010000010000000101000001ff00000101000000010000010100000000000001010000ff000000010100ff01000000010100ff01ff0000010100ff000000000101ff01010000000101ff01000100000101ff01000000000101ff01ffff00000101ff000101, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x1f0f1f331fd01fc41fc11fc31ff0055c0545054705410540054d0575057c0515,
   ⟨0x0001ffff0000ffff0001ffff00ff00ff0001ffffff0100000001ffffff0001000001ffffff0000010001ffffff0000ff0001ffffffff0000000001010101ff00000001010100010100000101010001ff00000101010000010000010101000000000001010100ff010000010101ff01010000010101ffff000000010100010101, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x1ccd1cf41cf11cf31cfc1f501f411f7c1f141f111f131f1c1f051f071f011f00,
   ⟨0x0001ff00ff00ff010001ff00ffff01000001ff00ffff00010001ff00ffff00ff0001ff00ffffff000001ffff010100000001ffff010000010001ffff01ffff000001ffff000101000001ffff000100010001ffff000100ff0001ffff0001ff000001ffff000001010001ffff000001ff0001ffff000000010001ffff00000000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x1c751c731c151c111c101c041c011c001c0c1c341c301cd41cd11cdd1cdc1cc0,
   ⟨0x0001ff0001ff01010001ff0001ff00ff0001ff00000101010001ff00000100010001ff00000100000001ff00000001000001ff00000000010001ff00000000000001ff000000ff000001ff0000ff01000001ff0000ff00000001ff00ff0101000001ff00ff0100010001ff00ff01ff010001ff00ff01ff000001ff00ff000000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x1d701d1f1d071d011d001d311d3c1d3f1dc41dc11dcc1c541c511c5c1c401c4d,
   ⟨0x0001ff0101ff00000001ff010001ffff0001ff01000001ff0001ff01000000010001ff01000000000001ff0100ff00010001ff0100ffff000001ff0100ffffff0001ff01ff0001000001ff01ff0000010001ff01ff00ff000001ff00010101000001ff00010100010001ff000101ff000001ff00010000000001ff000100ff01, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x133513371330133d133f13d413d113dc13c513c113c013cd13cc1d501d411d4c,
   ⟨0x000100ff00ff0101000100ff00ff01ff000100ff00ff0000000100ff00ffff01000100ff00ffffff000100ffff010100000100ffff010001000100ffff01ff00000100ffff000101000100ffff000001000100ffff000000000100ffff00ff01000100ffff00ff000001ff01010100000001ff01010000010001ff010100ff00, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x13401343134d134f1374137013731310131d131f13051304130113001303130c,
   ⟨0x000100ff01000000000100ff010000ff000100ff0100ff01000100ff0100ffff000100ff01ff0100000100ff01ff0000000100ff01ff00ff000100ff00010000000100ff0001ff01000100ff0001ffff000100ff00000101000100ff00000100000100ff00000001000100ff00000000000100ff000000ff000100ff0000ff00, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x10311030103310c410c110c010cc10f510f710f013541353135c134513471341,
   ⟨0x0001000000ff00010001000000ff00000001000000ff00ff00010000ff00010000010000ff00000100010000ff00000000010000ff00ff0000010000ffff010100010000ffff01ff00010000ffff0000000100ff01010100000100ff010100ff000100ff0101ff00000100ff01000101000100ff010001ff000100ff01000001, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x104c1075107410711014101110101013101c1004100110001003100c100f1034,
   ⟨0x000100000100ff000001000001ff01010001000001ff01000001000001ff000100010000000101000001000000010001000100000001000000010000000100ff000100000001ff0000010000000001000001000000000001000100000000000000010000000000ff000100000000ff00000100000000ffff0001000000ff0100, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x113f11d411d711d111df11c011f411fd105710511050105d1045104410411040,
   ⟨0x0001000100ffffff00010001ff01010000010001ff0101ff00010001ff01000100010001ff01ffff00010001ff00000000010001ffff010000010001ffffff0100010000010101ff00010000010100010001000001010000000100000101ff010001000001000101000100000100010000010000010000010001000001000000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x11751170117d117f11171110111f11051107110111001103110c113511371130,
   ⟨0x0001000101ff01010001000101ff00000001000101ffff010001000101ffffff00010001000101ff0001000100010000000100010001ffff000100010000010100010001000001ff0001000100000001000100010000000000010001000000ff000100010000ff000001000100ff01010001000100ff01ff0001000100ff0000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x171c17051700170d173c17d017c417c1115511511153115f1144114711411143,
   ⟨0x000101ff0001ff00000101ff00000101000101ff00000000000101ff0000ff01000101ff00ffff00000101ffff010000000101ffff000100000101ffff0000010001000101010101000100010101000100010001010100ff000100010101ffff000100010100010000010001010001ff000100010100000100010001010000ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x1430143c143f14d414d114d314dc14c014cf14f314fc17511747174c17701714,
   ⟨0x0001010000ff00000001010000ffff000001010000ffffff00010100ff01010000010100ff01000100010100ff0100ff00010100ff01ff0000010100ff00000000010100ff00ffff00010100ffff00ff00010100ffffff00000101ff01010001000101ff010001ff000101ff0100ff00000101ff01ff0000000101ff00010100, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x1453145c144014751473147d14151410141f1404140114001403140c14371431,
   ⟨0x00010100010100ff000101000101ff0000010100010000000001010001ff01010001010001ff00ff0001010001ffff0100010100000101010001010000010000000101000001ffff00010100000001000001010000000001000101000000000000010100000000ff000101000000ff000001010000ff01ff0001010000ff0001, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x1571151415101513150515071500150f15341533153c15c715c115cc14541450,
   ⟨0x0001010101ff00010001010100010100000101010001000000010101000100ff000101010000010100010101000001ff0001010100000000000101010000ffff0001010100ff01000001010100ff00ff0001010100ffff0000010101ff0001ff00010101ff00000100010101ff00ff0000010100010101000001010001010000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x7f037f0c7f0f7f307fd57fd77fdd7fdf7ff57ff77ffd7fff1551154515471543,
   ⟨0x01ffffff000000ff01ffffff0000ff0001ffffff0000ffff01ffffff00ff000001ffffffff01010101ffffffff0101ff01ffffffff01ff0101ffffffff01ffff01ffffffffff010101ffffffffff01ff01ffffffffffff0101ffffffffffffff0001010101010001000101010100010100010101010001ff00010101010000ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x7cc17cc37ccc7cf07f557f577f5d7f5f7f407f757f777f7d7f7f7f107f047f01,
   ⟨0x01ffff00ff00000101ffff00ff0000ff01ffff00ff00ff0001ffff00ffff000001ffffff0101010101ffffff010101ff01ffffff0101ff0101ffffff0101ffff01ffffff0100000001ffffff01ff010101ffffff01ff01ff01ffffff01ffff0101ffffff01ffffff01ffffff0001000001ffffff0000010001ffffff00000001, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x7c747c707c147c117c137c047c077c017c007c0d7c0f7c347c337c3c7cd07cc4,
   ⟨0x01ffff0001ff010001ffff0001ff000001ffff000001010001ffff000001000101ffff00000100ff01ffff000000010001ffff00000001ff01ffff000000000101ffff000000000001ffff000000ff0101ffff000000ffff01ffff0000ff010001ffff0000ff00ff01ffff0000ffff0001ffff00ff01000001ffff00ff000100, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x7d047d037d0c7dd57dd77ddd7ddf7dc07df57df77dfd7dff7c507c447c417c43,
   ⟨0x01ffff010000010001ffff01000000ff01ffff010000ff0001ffff01ff01010101ffff01ff0101ff01ffff01ff01ff0101ffff01ff01ffff01ffff01ff00000001ffff01ffff010101ffff01ffff01ff01ffff01ffffff0101ffff01ffffffff01ffff000101000001ffff000100010001ffff000100000101ffff00010000ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x7300730c7333733c73c473c37d557d577d5d7d5f7d407d757d777d7d7d7f7d10,
   ⟨0x01ff00ff0000000001ff00ff0000ff0001ff00ff00ff00ff01ff00ff00ffff0001ff00ffff00010001ff00ffff0000ff01ffff010101010101ffff01010101ff01ffff010101ff0101ffff010101ffff01ffff010100000001ffff0101ff010101ffff0101ff01ff01ffff0101ffff0101ffff0101ffffff01ffff0100010000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x7030703c703f70d470d170c570c070cd70f470fc7344734373147313731c7305,
   ⟨0x01ff000000ff000001ff000000ffff0001ff000000ffffff01ff0000ff01010001ff0000ff01000101ff0000ff00010101ff0000ff00000001ff0000ff00ff0101ff0000ffff010001ff0000ffffff0001ff00ff0100010001ff00ff010000ff01ff00ff0001010001ff00ff000100ff01ff00ff0001ff0001ff00ff00000101, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x704f707470717073707c701570177011701070057004700170007003700c7037,
   ⟨0x01ff00000100ffff01ff000001ff010001ff000001ff000101ff000001ff00ff01ff000001ffff0001ff00000001010101ff0000000101ff01ff00000001000101ff00000001000001ff00000000010101ff00000000010001ff00000000000101ff00000000000001ff0000000000ff01ff00000000ff0001ff000000ff01ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x710571047100710f713571347133713c71d071c471c171cc705170477040704d,
   ⟨0x01ff00010000010101ff00010000010001ff00010000000001ff00010000ffff01ff000100ff010101ff000100ff010001ff000100ff00ff01ff000100ffff0001ff0001ff01000001ff0001ff00010001ff0001ff00000101ff0001ff00ff0001ff00000101000101ff0000010001ff01ff00000100000001ff00000100ff01, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x77d577d777dd77df77c077f577f777fd77ff71537145714c717071157111711c,
   ⟨0x01ff01ffff01010101ff01ffff0101ff01ff01ffff01ff0101ff01ffff01ffff01ff01ffff00000001ff01ffffff010101ff01ffffff01ff01ff01ffffffff0101ff01ffffffffff01ff0001010100ff01ff00010100010101ff00010100ff0001ff000101ff000001ff00010001010101ff00010001000101ff00010001ff00, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x77557757775d775f774077757777777d777f7714771077047703770c7730773c,
   ⟨0x01ff01ff0101010101ff01ff010101ff01ff01ff0101ff0101ff01ff0101ffff01ff01ff0100000001ff01ff01ff010101ff01ff01ff01ff01ff01ff01ffff0101ff01ff01ffffff01ff01ff0001010001ff01ff0001000001ff01ff0000010001ff01ff000000ff01ff01ff0000ff0001ff01ff00ff000001ff01ff00ffff00, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x7413741c74057400740d740f743474317433743c74d074c174c374cc74f174f0,
   ⟨0x01ff0100000100ff01ff01000001ff0001ff01000000010101ff01000000000001ff01000000ff0101ff01000000ffff01ff010000ff010001ff010000ff000101ff010000ff00ff01ff010000ffff0001ff0100ff01000001ff0100ff00000101ff0100ff0000ff01ff0100ff00ff0001ff0100ffff000101ff0100ffff0000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x7503750c753075d575d775dd75df75c075f575f775fd75ff7450744474417470,
   ⟨0x01ff0101000000ff01ff01010000ff0001ff010100ff000001ff0101ff01010101ff0101ff0101ff01ff0101ff01ff0101ff0101ff01ffff01ff0101ff00000001ff0101ffff010101ff0101ffff01ff01ff0101ffffff0101ff0101ffffffff01ff01000101000001ff01000100010001ff01000100000101ff010001ff0000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x4fd04fc44fc74fc14fcc4ff075557557755d755f754075757577757d757f7501,
   ⟨0x0100ffffff0100000100ffffff0001000100ffffff0001ff0100ffffff0000010100ffffff00ff000100ffffffff000001ff01010101010101ff0101010101ff01ff01010101ff0101ff01010101ffff01ff01010100000001ff010101ff010101ff010101ff01ff01ff010101ffff0101ff010101ffffff01ff010100000001, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x4cf34cfc4f504f444f414f434f4c4f704f154f144f054f074f004f344f314f3c,
   ⟨0x0100ff00ffff00ff0100ff00ffffff000100ffff010100000100ffff010001000100ffff010000010100ffff010000ff0100ffff0100ff000100ffff01ff00000100ffff000101010100ffff000101000100ffff000001010100ffff000001ff0100ffff000000000100ffff00ff01000100ffff00ff00010100ffff00ffff00, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x4c004c034c0c4c0f4c304c3f4cd44cd14cd34cdc4cc54cc74cc04ccf4cf44cf1,
   ⟨0x0100ff00000000000100ff00000000ff0100ff000000ff000100ff000000ffff0100ff0000ff00000100ff0000ffffff0100ff00ff0101000100ff00ff0100010100ff00ff0100ff0100ff00ff01ff000100ff00ff0001010100ff00ff0001ff0100ff00ff0000000100ff00ff00ffff0100ff00ffff01000100ff00ffff0001, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x4dc34dcc4df04c544c514c534c5c4c474c404c4d4c714c734c104c1d4c044c01,
   ⟨0x0100ff01ff0000ff0100ff01ff00ff000100ff01ffff00000100ff00010101000100ff00010100010100ff00010100ff0100ff000101ff000100ff00010001ff0100ff00010000000100ff000100ff010100ff0001ff00010100ff0001ff00ff0100ff00000100000100ff000001ff010100ff00000001000100ff0000000001, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x43fc4d544d414d434d704d144d114d074d004d0d4d0f4d344d314d334dd04dc4,
   ⟨0x010000ffffffff000100ff01010101000100ff01010000010100ff01010000ff0100ff0101ff00000100ff01000101000100ff01000100010100ff01000001ff0100ff01000000000100ff010000ff010100ff010000ffff0100ff0100ff01000100ff0100ff00010100ff0100ff00ff0100ff01ff0100000100ff01ff000100, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x431c431f43044307430143004303430c4335433f43d143c743c043cf43f143f3,
   ⟨0x010000ff0001ff00010000ff0001ffff010000ff00000100010000ff000001ff010000ff00000001010000ff00000000010000ff000000ff010000ff0000ff00010000ff00ff0101010000ff00ffffff010000ffff010001010000ffff0001ff010000ffff000000010000ffff00ffff010000ffffff0001010000ffffff00ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x40cc40cf40f540f740f040ff4354435c434743404343434d437143734310431d,
   ⟨0x01000000ff00ff0001000000ff00ffff01000000ffff010101000000ffff01ff01000000ffff000001000000ffffffff010000ff01010100010000ff0101ff00010000ff010001ff010000ff01000000010000ff010000ff010000ff0100ff01010000ff01ff0001010000ff01ff00ff010000ff00010000010000ff0001ff01, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x400d400c400f4034403140304033403c40d540d440d040dc40c440c140c040c3,
   ⟨0x010000000000ff01010000000000ff00010000000000ffff0100000000ff01000100000000ff00010100000000ff00000100000000ff00ff0100000000ffff0001000000ff01010101000000ff01010001000000ff01000001000000ff01ff0001000000ff00010001000000ff00000101000000ff00000001000000ff0000ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x404d404c40774070407c4014401140104013401c400540044007400140004003,
   ⟨0x010000000100ff01010000000100ff000100000001ff01ff0100000001ff00000100000001ffff0001000000000101000100000000010001010000000001000001000000000100ff010000000001ff000100000000000101010000000000010001000000000001ff0100000000000001010000000000000001000000000000ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x41df41c441c041cf41f341fc405540574050405d405f40454044404140404043,
   ⟨0x01000001ff01ffff01000001ff00010001000001ff00000001000001ff00ffff01000001ffff00ff01000001ffffff00010000000101010101000000010101ff0100000001010000010000000101ff01010000000101ffff010000000100010101000000010001000100000001000001010000000100000001000000010000ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x417541744173417d41174110410441014100410d410c41344137413041d441d1,
   ⟨0x0100000101ff01010100000101ff01000100000101ff00ff0100000101ffff0101000001000101ff0100000100010000010000010000010001000001000000010100000100000000010000010000ff01010000010000ff000100000100ff01000100000100ff01ff0100000100ff000001000001ff01010001000001ff010001, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x47014700470d470f4731473c47d047c447c147f041544151415341404143414d,
   ⟨0x010001ff00000001010001ff00000000010001ff0000ff01010001ff0000ffff010001ff00ff0001010001ff00ffff00010001ffff010000010001ffff000100010001ffff000001010001ffffff00000100000101010100010000010101000101000001010100ff010000010100000001000001010000ff010000010100ff01, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x44c544c744c044cd44cf44f444f144f3475047444741474c4770471047134705,
   ⟨0x01000100ff00010101000100ff0001ff01000100ff00000001000100ff00ff0101000100ff00ffff01000100ffff010001000100ffff000101000100ffff00ff010001ff01010000010001ff01000100010001ff01000001010001ff0100ff00010001ff01ff0000010001ff00010000010001ff000100ff010001ff00000101, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x4410441d4404440144004403440c443544374430443d443f44d144d344dc44df,
   ⟨0x0100010000010000010001000001ff0101000100000001000100010000000001010001000000000001000100000000ff010001000000ff000100010000ff01010100010000ff01ff0100010000ff00000100010000ffff010100010000ffffff01000100ff01000101000100ff0100ff01000100ff01ff0001000100ff01ffff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x45344531453345d045c045f04451445c44454440444d444f4473447c44154411,
   ⟨0x0100010100ff01000100010100ff00010100010100ff00ff01000101ff01000001000101ff00000001000101ffff00000100010001010001010001000101ff0001000100010001010100010001000000010001000100ff01010001000100ffff0100010001ff00ff0100010001ffff0001000100000101010100010000010001, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x5fdd5fdf5fc05ff55ff75ffd5fff454145404543454c4570451c45074500450f,
   ⟨0x0101ffffff01ff010101ffffff01ffff0101ffffff0000000101ffffffff01010101ffffffff01ff0101ffffffffff010101ffffffffffff0100010101000001010001010100000001000101010000ff010001010100ff000100010101ff0000010001010001ff0001000101000001ff0100010100000000010001010000ffff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x5f555f575f5d5f5f5f405f755f775f7d5f7f5f045f015f035f0c5f305fd55fd7,
   ⟨0x0101ffff010101010101ffff010101ff0101ffff0101ff010101ffff0101ffff0101ffff010000000101ffff01ff01010101ffff01ff01ff0101ffff01ffff010101ffff01ffffff0101ffff000001000101ffff000000010101ffff000000ff0101ffff0000ff000101ffff00ff00000101ffffff0101010101ffffff0101ff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x5c705c135c1c5c055c075c005c0c5c345c315cc55cc45cc15cc35ccc5cf45cf0,
   ⟨0x0101ff0001ff00000101ff00000100ff0101ff000001ff000101ff00000001010101ff00000001ff0101ff00000000000101ff000000ff000101ff0000ff01000101ff0000ff00010101ff00ff0001010101ff00ff0001000101ff00ff0000010101ff00ff0000ff0101ff00ff00ff000101ff00ffff01000101ff00ffff0000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x5d045d015d0c5d305dd55dd75ddd5dc45dcf5df55df75dfd5c445c415c4d5c4f,
   ⟨0x0101ff01000001000101ff01000000010101ff010000ff000101ff0100ff00000101ff01ff0101010101ff01ff0101ff0101ff01ff01ff010101ff01ff0001000101ff01ff00ffff0101ff01ffff01010101ff01ffff01ff0101ff01ffffff010101ff00010001000101ff00010000010101ff000100ff010101ff000100ffff, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x5303530f5333533c53d053c45d555d575d5d5d5f5d405d755d775d7d5d7f5d10,
   ⟨0x010100ff000000ff010100ff0000ffff010100ff00ff00ff010100ff00ffff00010100ffff010000010100ffff0001000101ff01010101010101ff01010101ff0101ff010101ff010101ff010101ffff0101ff01010000000101ff0101ff01010101ff0101ff01ff0101ff0101ffff010101ff0101ffffff0101ff0100010000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x50d150c750c050cd50cf50f450f153705314531753115310531c530553075300,
   ⟨0x01010000ff01000101010000ff0001ff01010000ff00000001010000ff00ff0101010000ff00ffff01010000ffff010001010000ffff0001010100ff01ff0000010100ff00010100010100ff000101ff010100ff00010001010100ff00010000010100ff0001ff00010100ff00000101010100ff000001ff010100ff00000000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x504d5074507150705073507c501550105004500150005003500c5030503d50d4,
   ⟨0x010100000100ff010101000001ff01000101000001ff00010101000001ff00000101000001ff00ff0101000001ffff000101000000010101010100000001000001010000000001000101000000000001010100000000000001010000000000ff010100000000ff000101000000ff00000101000000ffff0101010000ff010100, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x511f510751015100510d51355131513351d051dc51c551c151cc51f050475040,
   ⟨0x010100010001ffff01010001000001ff01010001000000010101000100000000010100010000ff010101000100ff01010101000100ff00010101000100ff00ff01010001ff01000001010001ff01ff0001010001ff00010101010001ff00000101010001ff00ff0001010001ffff000001010000010001ff0101000001000000, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x57d757dd57df57f557f757fd57ff51515153515c514451415140514f5171511d,
   ⟨0x010101ffff0101ff010101ffff01ff01010101ffff01ffff010101ffffff0101010101ffffff01ff010101ffffffff01010101ffffffffff010100010101000101010001010100ff010100010101ff00010100010100010001010001010000010101000101000000010100010100ffff0101000101ff0001010100010001ff01, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x54c354f057555757575d575f574057755777577d577f570457015703570c57d5,
   ⟨0x01010100ff0000ff01010100ffff0000010101ff01010101010101ff010101ff010101ff0101ff01010101ff0101ffff010101ff01000000010101ff01ff0101010101ff01ff01ff010101ff01ffff01010101ff01ffffff010101ff00000100010101ff00000001010101ff000000ff010101ff0000ff00010101ffff010101, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x55f555f755fd55ff5441544f54145411541c54055400540f543c54d054dc54c4,
   ⟨0x01010101ffff010101010101ffff01ff01010101ffffff0101010101ffffffff0101010001000001010101000100ffff01010100000101000101010000010001010101000001ff0001010100000001010101010000000000010101000000ffff0101010000ffff0001010100ff01000001010100ff01ff0001010100ff000100, by decide +kernel⟩, by decide +kernel⟩,
  ⟨0x55555557555d555f554055755577557d557f55015503550c55d555d755dd55df,
   ⟨0x010101010101010101010101010101ff010101010101ff01010101010101ffff01010101010000000101010101ff01010101010101ff01ff0101010101ffff010101010101ffffff010101010000000101010101000000ff010101010000ff0001010101ff01010101010101ff0101ff01010101ff01ff0101010101ff01ffff, by decide +kernel⟩, by decide +kernel⟩]

private def emptyChunk : MirrorChunk := ⟨0, ⟨0, by decide +kernel⟩, by decide +kernel⟩

private def indexedChunk (i : ℕ) := chunks.getD (i/16) emptyChunk
/-- Read a little-endian two-bit field from the compact IQ1 table. -/
def symbol (i j : ℕ) := twoBits (indexedChunk i).compact (i%16) j
/-- Sign-extend one compact IQ1 field to its eight-bit lane representation. -/
def ternary (i j : ℕ) := (symbol i j).signExtend 8
/-- Read the corresponding lane from the canonical wide IQ1 table. -/
def wideByte (i j : ℕ) := BitVec.ofNat 8 (iq1sBytes (8*i+j)).val
private def halfEntry (read : ℕ → Byte) (h : ℕ) := pack (fun j => read (4*h+j.val))

private theorem wide_table (n : ℕ) :
    iq1sBytes n = gridByte (chunks.map MirrorChunk.wide) emptyChunk.wide n := by
  unfold iq1sBytes
  apply congrArg (fun a => gridByte a emptyChunk.wide n)
  decide +kernel

private theorem mapped_get {α β : Type} (a : Array α) (f : α → β) (i : ℕ) (d : α) :
    (a.map f).getD i (f d) = f (a.getD i d) := by
  by_cases h : i < a.size <;> simp [Array.getD, h]

private theorem grid_byte_mapped (cs : Array MirrorChunk) (d : MirrorChunk) (i : ℕ) (j : Fin 8) :
    (gridByte (cs.map MirrorChunk.wide) d.wide (8*i+j.val)).val =
      chunkByte (cs.getD (i/16) d).wide.val ⟨8*(i%16)+j.val, by omega⟩ := by
  unfold gridByte
  dsimp only
  rw [mapped_get cs MirrorChunk.wide _ d, show (8*i+j.val)/128 = i/16 by omega]
  congr 1
  apply Fin.ext
  change (8*i+j.val)%128 = 8*(i%16)+j.val
  omega

private theorem chunk_bridge (cs : Array MirrorChunk) (d : MirrorChunk)
    (reference : ℕ → {b : ℕ // b ∈ ([0,1,255] : List ℕ)})
    (tables : ∀ n, reference n = gridByte (cs.map MirrorChunk.wide) d.wide n)
    (i : ℕ) (j : Fin 8) :
    let t := twoBits (cs.getD (i/16) d).compact (i%16) j
    t ≠ 2 ∧ t.signExtend 8 = BitVec.ofNat 8 (reference (8*i+j.val)).val := by
  rw [tables, grid_byte_mapped]
  exact (cs.getD (i/16) d).lanes ⟨i%16, by omega⟩ j

private theorem mirror_lane (i : ℕ) (j : Fin 8) :
    symbol i j ≠ 2 ∧ ternary i j = wideByte i j := by
  unfold ternary wideByte symbol indexedChunk
  exact chunk_bridge chunks emptyChunk iq1sBytes wide_table i j

/-- The reserved two-bit value never occurs. Sign extension reconstructs both packed
halves of every wide IQ1 entry, with the low half in the low 32 bits. -/
theorem iq1_ternary_mirror (i : Fin 2048) :
    (∀ j : Fin 8, symbol i j ≠ 2 ∧ ternary i j = wideByte i j) ∧
    halfEntry (ternary i) 1 ++ halfEntry (ternary i) 0 =
      halfEntry (wideByte i) 1 ++ halfEntry (wideByte i) 0 := by
  have lanes (j : Fin 8) := mirror_lane i.val j
  have halves (h : Fin 2) : halfEntry (ternary i) h = halfEntry (wideByte i) h := by
    apply congrArg pack
    funext j
    exact (lanes ⟨4*h.val+j.val, by omega⟩).2
  exact ⟨lanes, congrArg₂ (· ++ ·) (halves 1) (halves 0)⟩

/-- The integer coefficient of a delta sign bit. -/
def unitSign (neg : Bool) : ℤ := if neg then -1 else 1

/-- A common sign factors out of any group. Two K8 corrections factor through their
ordinary half sum for every activation exactly when their signs agree. -/
theorem iq1_delta_group_fold {n : ℕ} (t a : Fin n → ℤ) (s u : Bool) :
    (∑ j, (8*t j + unitSign s)*a j) = 8*(∑ j, t j*a j) + unitSign s*(∑ j, a j) ∧
    (∀ (T A : Fin 4 → Fin 8 → ℤ) (neg : Fin 4 → Bool) (h : Fin 2),
      let lo : Fin 4 := ⟨2*h.val, by omega⟩
      let hi : Fin 4 := ⟨2*h.val+1, by omega⟩
      (∑ j, (8*T lo j + unitSign (neg lo))*A lo j) +
        (∑ j, (8*T hi j + unitSign (neg hi))*A hi j) =
        8*((∑ j, T lo j*A lo j) + ∑ j, T hi j*A hi j) +
        (unitSign (neg lo)*(∑ j, A lo j) + unitSign (neg hi)*(∑ j, A hi j))) ∧
    ((∃ e : Bool, ∀ A B : ℤ, unitSign s*A + unitSign u*B = unitSign e*(A+B)) ↔ s = u) := by
  have group {k : ℕ} (w b : Fin k → ℤ) (e : Bool) :
      (∑ j, (8*w j + unitSign e)*b j) = 8*(∑ j, w j*b j) + unitSign e*(∑ j, b j) := by
    simp [add_mul, mul_assoc, sum_add_distrib, mul_sum]
  refine ⟨group t a s, ?_, ?_⟩
  · intro T A neg h lo hi
    rw [group (T lo) (A lo), group (T hi) (A hi)]
    ring
  constructor
  · rintro ⟨e, h⟩
    have h₀ := h 1 0
    have h₁ := h 0 1
    clear h
    cases s <;> cases u <;> cases e <;> simp_all [unitSign]
  · rintro rfl
    exact ⟨s, fun A B => (mul_add ..).symm⟩

open MoEPrefetchAndExactSuperaccumulators (roundBinary32 nearestEven)
open CanonicalDecodeDAGAndExactMoE (rnWord)

private theorem round_eighth (z : ℤ) (hz : z.natAbs ≤ 2048) :
    roundBinary32 ((z : ℚ)/8) = (z : ℚ)/8 := by
  let x := (z : ℚ)/8
  have divides : x.num ∣ z := by
    have hx : Rat.divInt z 8 = x := (Rat.intCast_div_eq_divInt z 8).symm
    obtain ⟨m, _, h, _⟩ := Rat.divInt_num_den (by decide : (8 : ℤ) ≠ 0) hx
    exact ⟨m, h⟩
  have small : x.num.natAbs.log2 < 12 := by
    by_cases h : x.num = 0
    · simp [h]
    have hz' : z ≠ 0 := by
      rintro rfl
      simp [x] at h
    apply (Nat.log2_lt (by simpa using h)).2
    exact (Nat.le_of_dvd (Int.natAbs_pos.mpr hz') (Int.natAbs_dvd_natAbs.mpr divides)).trans_lt
      (hz.trans_lt (by decide))
  change roundBinary32 x = x
  dsimp only [roundBinary32]
  generalize he : (if |x| < (2:ℚ)^((x.num.natAbs.log2 : ℤ)-x.den.log2) then
      (x.num.natAbs.log2 : ℤ)-x.den.log2-1 else (x.num.natAbs.log2 : ℤ)-x.den.log2) = e
  have hb : max (-149 : ℤ) (e-23) ≤ -3 := by split at he <;> omega
  let k := (-(max (-149 : ℤ) (e-23))-3).toNat
  have hk : max (-149 : ℤ) (e-23) = -(k : ℤ)-3 := by dsimp [k]; omega
  rw [hk, zpow_sub₀ (by decide : (2:ℚ) ≠ 0), zpow_neg, zpow_natCast]
  have scaled : x / (((2:ℚ)^k)⁻¹ / (2^ (3:ℤ))) = ((z*2^k : ℤ) : ℚ) := by
    dsimp [x]
    push_cast
    field_simp
  rw [scaled]
  have integral (a : ℤ) : nearestEven (a : ℚ) = a := by simp [nearestEven, Rat.floor_intCast]
  rw [integral, ← scaled]
  field_simp

private structure SignedValue where
  value : ℚ
  negativeZero : Bool

private def fpBits (x : SignedValue) : Word :=
  if x.value = 0 ∧ x.negativeZero then 0x80000000 else rnWord x.value

private def deltaProduct (s : Bool) (a : ℤ) : SignedValue :=
  ⟨roundBinary32 (((unitSign s : ℚ)/8)*a), s && decide (a = 0)⟩

private def fpAdd (a b : SignedValue) : SignedValue :=
  ⟨roundBinary32 (a.value+b.value), decide (a.value = 0 ∧ b.value = 0) && a.negativeZero && b.negativeZero⟩

/-- Exact products and exact addition of two signed K8 eighths. IEEE addition retains
negative zero only when both zero products have their sign bit set. -/
theorem iq1m_dyadic_subtotal_bits (s t : Bool) (a b : ℤ)
    (ha : -1024 ≤ a ∧ a ≤ 1016) (hb : -1024 ≤ b ∧ b ≤ 1016) :
    let z := unitSign s*a + unitSign t*b
    let u := deltaProduct s a
    let v := deltaProduct t b
    u.value = ((unitSign s*a : ℤ) : ℚ)/8 ∧ v.value = ((unitSign t*b : ℤ) : ℚ)/8 ∧
    (fpAdd u v).value = (z : ℚ)/8 ∧
    fpBits (fpAdd u v) = if z = 0 ∧ a = 0 ∧ b = 0 ∧ s ∧ t then 0x80000000 else rnWord ((z : ℚ)/8) := by
  intro z u v
  have prod (q : Bool) (n : ℤ) (hn : -1024 ≤ n ∧ n ≤ 1016) :
      (deltaProduct q n).value = ((unitSign q*n : ℤ) : ℚ)/8 := by
    unfold deltaProduct
    rw [div_mul_eq_mul_div, ← Int.cast_mul]
    apply round_eighth (unitSign q*n)
    cases q <;> simp [unitSign] <;> omega
  have hu := prod s a ha
  have hv := prod t b hb
  have hz : z.natAbs ≤ 2048 := by
    cases s <;> cases t <;> simp [z, unitSign] <;> omega
  have he : (fpAdd u v).value = (z : ℚ)/8 := by
    change roundBinary32 ((deltaProduct s a).value + (deltaProduct t b).value) = _
    rw [hu, hv, ← add_div, ← Int.cast_add, round_eighth _ hz]
  refine ⟨hu, hv, he, ?_⟩
  simp only [fpBits, he]
  by_cases h : a = 0 ∧ b = 0
  · obtain ⟨rfl, rfl⟩ := h
    cases s <;> cases t <;> decide +kernel
  · have hn : (fpAdd u v).negativeZero = false := by
      simp [fpAdd, u, v, deltaProduct, Bool.and_assoc]
      aesop
    have no : ¬(z = 0 ∧ a = 0 ∧ b = 0 ∧ s ∧ t) := fun h' => h ⟨h'.2.1, h'.2.2.1⟩
    simp [hn, no]


/-! ## Prepared packets and their integer words -/

/-- The five formats whose canonical grid entries contain strictly positive magnitudes. -/
inductive Magnitudes where
  | iq3s | iq3xxs | iq2s | iq2xs | iq2xxs
  deriving DecidableEq

/-- The scalar reference format for a magnitude grid. -/
def Magnitudes.format : Magnitudes → Lookup
  | .iq3s => .iq3_S | .iq3xxs => .iq3_XXS | .iq2s => .iq2_S
  | .iq2xs => .iq2_XS | .iq2xxs => .iq2_XXS

private abbrev Digit := {n : ℕ // 0 < n ∧ n < 128}

private def certified {vs : List ℕ} (b : {n // n ∈ vs})
    (h : ∀ n ∈ vs, 0 < n ∧ n < 128) : Digit := ⟨b.val, h _ b.property⟩

private def gridDigit (f : Magnitudes) (address : ℕ) : Digit :=
  match f with
  | .iq3s => certified (iq3sBytes address) (by simp)
  | .iq3xxs => certified (iq3xxsBytes address) (by simp)
  | .iq2s => certified (iq2sBytes address) (by simp)
  | .iq2xs => certified (iq2xsBytes address) (by simp)
  | .iq2xxs => certified (iq2xxsBytes address) (by simp)

private def wordBase (f : Magnitudes) (p : Raw) (w : ℕ) :=
  let g := w/2
  let half := 4*(w%2)
  match f with
  | .iq3s => 4*((p w).val+256*field (p 8) w 1)
  | .iq3xxs => 4*(p w).val
  | .iq2s => 8*((p g).val+256*field (p 4) (2*g) 2)+half
  | .iq2xs => 8*((p g).val+256*field (p 4) g 1)+half
  | .iq2xxs => 8*(p g).val+half

private def completed (z : Fin 256) := (restore (BitVec.ofNat 8 z)).toNat
private theorem completion_eq (z : Fin 256) : completed z = restoreParity z := by decide +revert +kernel

private def signsAt (f : Magnitudes) (p : Raw) (g : ℕ) :=
  match f with
  | .iq3s => (p (9+g)).val | .iq3xxs => completed (p (8+g))
  | .iq2s => (p (5+g)).val | .iq2xs => completed (p (5+g)) | .iq2xxs => completed (p (4+g))

private def nib (z w : ℕ) : Fin 16 := ⟨field z (4*(w%2)) 4, Nat.mod_lt _ (by decide)⟩

/-- Decode a four-byte output word using the positive complement and a scattered sign nibble. -/
def optMagnitude (f : Magnitudes) (p : Raw) (w : Fin 8) :=
  let x := pack fun j => BitVec.ofNat 8 (gridDigit f (wordBase f p w+j.val)).val
  let m := amdPerm (spread (nib (signsAt f p (w.val/2)) w))
  mux m (0x01010100-x) x

private def slot (i : Fin 32) : Fin 8 := ⟨i.val/4, by omega⟩
private def lane (i : Fin 32) : Fin 4 := ⟨i.val%4, by omega⟩
/-- Read one signed little-endian lane from the eight K32 register words. -/
def readLane (words : Fin 8 → Word) (i : Fin 32) := (byteAt (words (slot i)) (lane i)).toInt

private theorem magnitude_lane (f : Magnitudes) (p : Raw) (i : Fin 32) :
    readLane (optMagnitude f p) i = lookupLane f.format p i := by
  let w := slot i
  let d (j : Fin 4) := gridDigit f (wordBase f p w+j.val)
  let v (j : Fin 4) : Fin 128 := ⟨(d j).val, (d j).property.2⟩
  let n := nib (signsAt f p (w.val/2)) w
  change (byteAt (mux (amdPerm (spread n)) (0x01010100-mag v) (mag v)) (lane i)).toInt = _
  rw [(nibble_mask_programs n).2.2.1, (positive_neg_word v (fun j => (d j).property.1) _).2,
      (sneg_signed v _).2]
  have group : w.val/2 = i.val/8 := by dsimp [w, slot]; omega
  have offset : 4*(w.val%2)+(lane i).val = i.val%8 := by dsimp [w, slot, lane]; omega
  have bits (z : ℕ) : nibbleSigns (nib z w) (lane i) = z.testBit (i.val%8) := by
    change ((z / 2^(4*(w.val%2))) % 2^4).testBit (lane i).val = _
    rw [← Nat.shiftRight_eq_div_pow, Nat.testBit_mod_two_pow, Nat.testBit_shiftRight, offset]
    simp [(lane i).isLt]
  unfold signed
  dsimp only [n, v, d]
  rw [bits]
  cases f <;>
    simp only [wordBase, signsAt, Magnitudes.format, lookupLane, signedLane, lookupByte, signByte,
      gridDigit, certified, group, completion_eq, Nat.add_assoc, offset] <;> rfl

private def iq1Index (mobile : Bool) (p : Raw) (g : ℕ) :=
  let hi := if mobile then field (p (4+g/2)) (4*(g%2)) 3
    else field ((p 4).val+256*(p 5).val) (3*g) 3
  (p g).val+256*hi

/-- Decode a compact IQ1_S or IQ1_M grid word. The mobile flag selects IQ1_M indexing. -/
def optIQ1 (mobile : Bool) (p : Raw) (w : Fin 8) :=
  halfEntry (ternary (iq1Index mobile p (w.val/2))) (w.val%2)

private theorem iq1_lane (mobile : Bool) (p : Raw) (i : Fin 32) :
    readLane (optIQ1 mobile p) i = lookupLane (if mobile then .iq1_M else .iq1_S) p i := by
  unfold readLane optIQ1 halfEntry
  rw [lane_pack, show (slot i).val/2 = i.val/8 by dsimp [slot]; omega,
      show 4*((slot i).val%2)+(lane i).val = i.val%8 by dsimp [slot, lane]; omega]
  let ix := iq1Index mobile p (i.val/8)
  have ixBound : ix < 2048 := by
    have hh (x k : ℕ) : field x k 3 < 8 := Nat.mod_lt _ (by decide)
    dsimp [ix, iq1Index]
    have := hh (p (4+i.val/8/2)) (4*(i.val/8%2))
    have := hh ((p 4).val+256*(p 5).val) (3*(i.val/8))
    split <;> omega
  rw [((iq1_ternary_mirror ⟨ix, ixBound⟩).1 ⟨i.val%8, by omega⟩).2]
  let b := iq1sBytes (8*ix+i.val%8)
  have hb : (BitVec.ofNat 8 b.val).toInt = if b.val < 128 then (b.val : ℤ) else (b.val : ℤ)-256 := by
    have h := b.property
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with h | h | h <;> rw [h] <;> decide
  cases mobile <;> exact hb

/-- A prepared packet whose type fixes its physical byte length. -/
abbrev Packet (size : ℕ) := Fin size → Fin 256
/-- View a fixed-length physical packet as the byte reader used by the scalar reference. -/
def bytes {size : ℕ} (p : Packet size) : Raw := fun k => if h : k < size then p ⟨k,h⟩ else 0

/-- IQ3_S uses a ninth index bit and direct signs. -/
theorem iq3s_words_exact (p : Packet 13) (i : Fin 32) :
    readLane (optMagnitude .iq3s (bytes p)) i = lookupLane .iq3_S (bytes p) i :=
  magnitude_lane .iq3s _ _

/-- Adjacent IQ3_XXS entries use opposite nibbles of the same restored sign byte. -/
theorem iq3xxs_words_exact (p : Packet 12) (i : Fin 32) :
    readLane (optMagnitude .iq3xxs (bytes p)) i = lookupLane .iq3_XXS (bytes p) i :=
  magnitude_lane .iq3xxs _ _

/-- IQ2_S uses two high bits per entry and reads its low word first. -/
theorem iq2s_words_exact (p : Packet 9) (i : Fin 32) :
    readLane (optMagnitude .iq2s (bytes p)) i = lookupLane .iq2_S (bytes p) i :=
  magnitude_lane .iq2s _ _

/-- IQ2_XS uses four low index-extension bits and four parity-coded signs. -/
theorem iq2xs_words_exact (p : Packet 9) (i : Fin 32) :
    readLane (optMagnitude .iq2xs (bytes p)) i = lookupLane .iq2_XS (bytes p) i :=
  magnitude_lane .iq2xs _ _

/-- Both IQ2_XXS output words come from the same eight-byte grid entry. -/
theorem iq2xxs_words_exact (p : Packet 8) (i : Fin 32) :
    readLane (optMagnitude .iq2xxs (bytes p)) i = lookupLane .iq2_XXS (bytes p) i :=
  magnitude_lane .iq2xxs _ _

/-- IQ1_S consumes only the low twelve index-extension bits of its control word. -/
theorem iq1s_words_exact (p : Packet 6) (i : Fin 32) :
    readLane (optIQ1 false (bytes p)) i = lookupLane .iq1_S (bytes p) i ∧
    ∀ (x : Fin 4096) (metadataBits : Fin 16) (g : Fin 4),
      field (x.val+4096*metadataBits.val) (3*g.val) 3 = field x.val (3*g.val) 3 := by
  refine ⟨iq1_lane false _ _, ?_⟩
  intro x metadataBits g
  fin_cases g <;> dsimp [field] <;> omega

private def deltaByte (x : Fin 256) (d : Fin 4) : Fin 256 :=
  Fin.ofNat 256 (x.val ^^^ ((d.val%2)*8 + (d.val/2)*128))

private def toggle (p : Raw) (d : Fin 2 → Fin 4) : Raw := fun k =>
  if k = 4 then deltaByte (p 4) (d 0) else if k = 5 then deltaByte (p 5) (d 1) else p k

/-- Any subset of the four IQ1_M delta flags may change without changing integer words. -/
theorem iq1m_words_exact (p : Packet 6) (i : Fin 32) :
    readLane (optIQ1 true (bytes p)) i = lookupLane .iq1_M (bytes p) i ∧
    ∀ d, optIQ1 true (toggle (bytes p) d) = optIQ1 true (bytes p) := by
  refine ⟨iq1_lane true _ _, ?_⟩
  have keep : ∀ (x : Fin 256) (d : Fin 4) (j : Fin 2),
      field (deltaByte x d) (4*j.val) 3 = field x (4*j.val) 3 := by decide +kernel
  intro d
  funext w
  unfold optIQ1
  congr 2
  fin_cases w <;> simp [iq1Index, toggle] <;> first | exact keep _ _ 0 | exact keep _ _ 1

/-- The seven grid formats in the contribution and placement certificates. -/
inductive Grid where
  | mag (f : Magnitudes) | iq1s | iq1m
/-- The scalar reference format for any of the seven grids. -/
def Grid.format : Grid → Lookup
  | .mag f => f.format | .iq1s => .iq1_S | .iq1m => .iq1_M
/-- The eight optimized register words for a complete prepared block. -/
def Grid.words : Grid → Raw → Fin 8 → Word
  | .mag f => optMagnitude f | .iq1s => optIQ1 false | .iq1m => optIQ1 true

private def refPayload (f : Grid) (p : Raw) : Payload := fun i => Int8.ofInt (lookupLane f.format p i)
private def optPayload (f : Grid) (p : Raw) : Payload := fun i => Int8.ofInt (readLane (f.words p) i)

private theorem words_roundtrip (ws : Fin 8 → Word) (w : Fin 8) :
    ws w = pack (fun j => (Int8.ofInt (readLane ws ⟨4*w.val+j.val, by omega⟩)).toBitVec) := by
  calc
    ws w = pack (byteAt (ws w)) := (word_eta _).symm
    _ = _ := by
      apply congrArg pack
      funext j
      let i : Fin 32 := ⟨4*w.val+j.val, by omega⟩
      have hw : slot i = w := Fin.ext (by dsimp [slot, i]; omega)
      have hj : lane i = j := Fin.ext (by dsimp [lane, i]; omega)
      change _ = (Int8.ofInt (readLane ws i)).toBitVec
      simp [readLane, hw, hj]

private theorem grid_lane (f : Grid) (p : Raw) (i : Fin 32) :
    readLane (f.words p) i = lookupLane f.format p i := by
  cases f with
  | mag m => exact magnitude_lane m _ _
  | iq1s => exact iq1_lane false _ _
  | iq1m => exact iq1_lane true _ _

/-- Word substitution preserves the packed words, K16 and K32 dots, and the actual
ordered contribution and commit. Both metadata layouts supply the same live planes
to each arm, including IQ1_S's additive half and IQ1_M's four K8 flags. -/
theorem all_seven_contribution_bits (f : Grid) (p : Raw) (layout : Layout) (pitch k c : ℕ)
    (op : Device) (a : Payload) (scale acc : Word) (order : Commit) :
    let src : Source := .inr f.format
    let metadataBits := (decodeEntry (f := src) ⟨pitch, fun _ => p, layout⟩ k c).2
    let ref := refPayload f p
    let opt := optPayload f p
    let parts := contributionParts (f := src) op scale a metadataBits
    let u := parts (machineHalf a opt 0) (machineHalf a opt 1)
    let v := parts (mathHalf a ref 0) (mathHalf a ref 1)
    (∀ w, f.words p w = pack (fun j => (ref ⟨4*w.val+j.val, by omega⟩).toBitVec)) ∧
    (∀ h, machineHalf a opt h = mathHalf a ref h) ∧
    machineHalf a opt 0 + machineHalf a opt 1 = ∑ i, (a i).toInt*(ref i).toInt ∧
    u = v ∧ commitWord op order acc u.1 u.2 = commitWord op order acc v.1 v.2 := by
  intro src metadataBits ref opt parts u v
  have payload : opt = ref := funext fun i => congrArg Int8.ofInt (grid_lane f p i)
  have halves (h : Fin 2) : machineHalf a opt h = mathHalf a ref h := by
    exact (congrArg (fun x => machineHalf a x h) payload).trans ((packed_dot4_halves_exact a ref).1 h)
  have full := (congrArg (fun x => machineHalf a x 0 + machineHalf a x 1) payload).trans
    (packed_dot4_halves_exact a ref).2.1
  have hu : u = v := congrArg₂ parts (halves 0) (halves 1)
  refine ⟨?_, halves, full, hu, congrArg (fun q : Word × Option Word => commitWord op order acc q.1 q.2) hu⟩
  intro w
  calc
    f.words p w = pack (fun j => (opt ⟨4*w.val+j.val, by omega⟩).toBitVec) := words_roundtrip _ _
    _ = _ := congrArg (fun x : Payload => pack (fun j => (x ⟨4*w.val+j.val, by omega⟩).toBitVec)) payload

/-! ## Instruction and memory-reference counts -/

private inductive Target where | gfx906 | gfx1100 | sm86
  deriving DecidableEq
private inductive Mode where | guard | positive | xad
  deriving DecidableEq
private inductive Op where
  | sub | xor | selectBits | xad | mul | mask | perm | pop | insertBits | extract | shift
  | lop3 | iadd3 | lds32 | lds64 | global | waitcnt | harness | romRead
  deriving DecidableEq

private def signOps (t : Target) (m : Mode) : List Op :=
  match t, m with
  | .sm86, .guard => [.iadd3,.lop3,.lop3]
  | .sm86, _ => [.iadd3,.lop3]
  | _, .guard => [.sub,.xor,.selectBits]
  | _, .positive => [.sub,.selectBits]
  | _, .xad => [.xad]

private def expandOps (t : Target) : List Op :=
  if t = .sm86 then [.mul,.perm] else [.mul,.mask,.perm]

private def gridOrder : List Grid :=
  [.mag .iq3s,.mag .iq3xxs,.mag .iq2s,.mag .iq2xs,.mag .iq2xxs,.iq1s,.iq1m]

private def reads : Grid → ℕ
  | .mag .iq3s | .mag .iq3xxs => 8 | _ => 4

private def coded : Grid → Bool
  | .mag .iq3xxs | .mag .iq2xs | .mag .iq2xxs => true | _ => false

private def highIndex : Grid → Bool
  | .mag .iq3xxs | .mag .iq2xxs => false | _ => true

private def times (n : ℕ) (ops : List Op) := (List.replicate n ops).flatten

private def amdProgram (t : Target) (f : Grid) (m : Mode) : List Op :=
  let read := if reads f = 8 then Op.lds32 else Op.lds64
  let index := [Op.extract] ++ (if highIndex f then [.extract,.insertBits] else []) ++ [.shift, read]
  times (reads f) index ++ [.waitcnt] ++
    (if coded f then [.mask] ++ times 3 [.shift,.xor] ++ [.mask,.insertBits] else []) ++
    match f with
    | .mag _ => times 8 ([.extract] ++ expandOps t ++ signOps t m)
    | _ => []

/-- The non-sign instructions in the SM86 normalized-packet harness, including I/O. -/
private def smOther : Grid → ℕ
  | .mag .iq3s => 95 | .mag .iq3xxs => 80 | .mag .iq2s => 67
  | .mag .iq2xs => 75 | .mag .iq2xxs => 65 | .iq1s | .iq1m => 37

private def smProgram (f : Grid) (m : Mode) :=
  List.replicate (smOther f) Op.harness ++ match f with
    | .mag _ => times 8 (signOps .sm86 m)
    | _ => []

private def countOps (pred : Op → Bool) (ops : List Op) :=
  ops.foldl (fun n op => n + if pred op then 1 else 0) 0

private def isLds (x : Op) := x == .lds32 || x == .lds64
private def valu (x : Op) := !(isLds x || x == .waitcnt)

/-- Static issued instructions at the stated operand boundaries. The AMD slices return
registers after one wait. The SM86 census includes the harness up to EXIT. -/
theorem register_decode_instruction_ledger :
    (∀ t : Target, ((signOps t .guard).length, (signOps t .positive).length) = (3,2)) ∧
    (∀ t ∈ [Target.gfx906,.gfx1100], (signOps t .xad).length = 1 ∧
      [Mode.guard,.positive,.xad].map (fun m => (expandOps t ++ signOps t m).length) = [6,5,4] ∧
      [Mode.guard,.positive,.xad].map (fun m => gridOrder.map (fun f => countOps valu (amdProgram t f m))) =
        [[88,81,72,81,73,16,16],[80,73,64,73,65,16,16],[72,65,56,65,57,16,16]] ∧
      (∀ m ∈ [Mode.guard,.positive,.xad],
        gridOrder.map (fun f => countOps isLds (amdProgram t f m)) = [8,8,4,4,4,4,4] ∧
        gridOrder.map (fun f => countOps (· == .waitcnt) (amdProgram t f m)) = List.replicate 7 1)) ∧
    (expandOps .sm86).length = 2 ∧
    [Mode.guard,.positive].map (fun m => gridOrder.map (fun f => (smProgram f m).length)) =
      [[119,104,91,99,89,37,37],[111,96,83,91,81,37,37]] ∧
    ([Op.pop,.mask,.insertBits] : List Op).length = 3 := by
  refine ⟨fun t => ?_, by decide +kernel, rfl, by decide +kernel, rfl⟩
  cases t <;> rfl

private def signTrace (useRom : Bool) :=
  times 4 (if useRom then [Op.romRead] else [.pop,.mask,.insertBits])

/-- Four repacker references disappear. Both hot parity-restoring traces already issue zero. -/
theorem ksigns_reference_delta (indices : Fin 4 → Fin 128) :
    (fun j => rom (indices j)) = (fun j => restore (BitVec.ofNat 8 (indices j))) ∧
    (countOps (· == .romRead) (signTrace true), countOps (· == .romRead) (signTrace false)) = (4,0) ∧
    (countOps (· == .romRead) (signTrace false), countOps (· == .romRead) (signTrace false)) = (0,0) :=
  ⟨funext fun j => parity_rom (indices j), rfl, rfl⟩

private inductive Table where | iq3s | iq3xxs | iq2s | iq2xs | iq2xxs | iq1
  deriving DecidableEq
private def table : Grid → Table
  | .mag .iq3s => .iq3s | .mag .iq3xxs => .iq3xxs | .mag .iq2s => .iq2s
  | .mag .iq2xs => .iq2xs | .mag .iq2xxs => .iq2xxs | _ => .iq1
private def entries : Table → ℕ
  | .iq3s | .iq2xs => 512 | .iq3xxs | .iq2xxs => 256 | .iq2s => 1024 | .iq1 => 2048
private def entryBytes : Table → ℕ
  | .iq3s | .iq3xxs => 4 | _ => 8
private def readProgram (f : Grid) (staged : Bool) :=
  List.replicate (reads f) (if staged then if reads f = 8 then Op.lds32 else .lds64 else .global)

/-- Six canonical allocations serve seven formats. Direct placement exchanges each
grid LDS reference for a global one. Compact IQ1 transfers eight bytes per K32. -/
theorem grid_bytes_and_reads :
    gridOrder.map (fun f => entries (table f)*entryBytes (table f)) = [2048,1024,8192,4096,2048,16384,16384] ∧
    table .iq1s = table .iq1m ∧ gridOrder.map reads = [8,8,4,4,4,4,4] ∧
    (∀ f ∈ gridOrder, reads f*entryBytes (table f) = 32 ∧
      (countOps isLds (readProgram f true), countOps (· == .global) (readProgram f true)) = (reads f,0) ∧
      (countOps isLds (readProgram f false), countOps (· == .global) (readProgram f false)) = (0,reads f)) ∧
    entries .iq1*2 = 4096 ∧ reads .iq1s*2 = 8 := by decide +kernel

private def requested (indices : Finset ℕ) (base : ℕ) :=
  indices.biUnion fun i => {base+2*i,base+2*i+1}
private def bankLoad (indices : Finset ℕ) (base bank : ℕ) :=
  ((requested indices base).filter (fun addr => addr%32 = bank)).card
private def residueCount (indices : Finset ℕ) (r : ℕ) :=
  (indices.filter (fun i => i%16 = r)).card

private theorem bank_count (indices : Finset ℕ) (base : ℕ) (r : Fin 16) (h : Fin 2) :
    bankLoad indices base ((base+2*r.val+h.val)%32) = residueCount indices r := by
  let addr (i : ℕ) := base+2*i+h.val
  have eqs : (requested indices base).filter (fun w => w%32 = (base+2*r.val+h.val)%32) =
      (indices.filter (fun i => i%16 = r.val)).image addr := by
    ext w
    simp only [requested, mem_filter, mem_biUnion, mem_insert, mem_singleton, mem_image, addr]
    constructor
    · rintro ⟨⟨i, hi, hw | hw⟩, hb⟩ <;> exact ⟨i, ⟨hi, by omega⟩, by omega⟩
    · rintro ⟨i, ⟨hi, hr⟩, rfl⟩
      exact ⟨⟨i, hi, by omega⟩, by omega⟩
  have inj : Function.Injective addr := fun a b eq => by dsimp [addr] at eq; omega
  rw [bankLoad, eqs, card_image_of_injective _ inj, residueCount]

/-- In each service phase broadcasts deduplicate by address. Base offsets rotate the
32 banks. The maximum counts distinct indices in one residue class modulo sixteen. -/
theorem aligned_grid_bank_multiplicity {n : ℕ} (phase : Finset (Fin n)) (index : Fin n → ℕ) (base : ℕ) :
    let indices := phase.image index
    (∀ (r : Fin 16) (h : Fin 2), bankLoad indices base ((base+2*r.val+h.val)%32) =
      residueCount indices r) ∧
    (range 32).sup (bankLoad indices base) = (range 16).sup (residueCount indices) ∧
    (∀ b : Fin 32, bankLoad (range 64) 0 b = 4) ∧
    (∀ b : Fin 32, bankLoad ((range 64).image (16*·)) 0 b = if b.val < 2 then 64 else 0) ∧
    (∀ i : ℕ, bankLoad {i} base ((base+2*i)%32) = 1 ∧ bankLoad {i} base ((base+2*i+1)%32) = 1) := by
  intro indices
  refine ⟨bank_count indices base, le_antisymm ?_ ?_, by decide +kernel, by decide +kernel, ?_⟩
  · apply Finset.sup_le
    intro b hb
    have hb' := mem_range.mp hb
    let k := (b+32-base%32)%32
    let r : Fin 16 := ⟨k/2, by dsimp [k]; omega⟩
    let h : Fin 2 := ⟨k%2, by omega⟩
    have eqb : (base+2*r.val+h.val)%32 = b := by dsimp [h,r,k]; omega
    rw [← eqb, bank_count]
    exact le_sup (f := residueCount indices) (mem_range.mpr r.isLt)
  · apply Finset.sup_le
    intro r hr
    let j : Fin 16 := ⟨r, mem_range.mp hr⟩
    rw [← bank_count indices base j 0]
    exact le_sup (f := bankLoad indices base) (mem_range.mpr (Nat.mod_lt _ (by decide)))
  · intro i
    let r : Fin 16 := ⟨i%16, by omega⟩
    have one : residueCount {i} r = 1 := by simp [residueCount, r, filter_singleton]
    constructor
    · convert (bank_count {i} base r 0).trans one using 2
      dsimp [r]
      omega
    · convert (bank_count {i} base r 1).trans one using 2
      dsimp [r]
      omega

/-- Staging pays for copying and residency exactly when it saves more exposed read time.
A nonempty finite feasible set attains its optimum. -/
theorem grid_placement_crossover {ι : Type*} (feasible : Finset ι) (hne : feasible.Nonempty)
    (cost : ι → ℚ) (R : ℕ) (F P cG cS : ℚ) (g s : Fin R → ℚ) :
    (F+P+R*cS < R*cG ↔ F+P < R*(cG-cS)) ∧
    (F+P+∑ k, s k < ∑ k, g k ↔ F+P < ∑ k, (g k-s k)) ∧
    ∃ p ∈ feasible, ∀ q ∈ feasible, cost p ≤ cost q := by
  rw [mul_sub, sum_sub_distrib]
  exact ⟨by constructor <;> intro h <;> linarith, by constructor <;> intro h <;> linarith,
    exists_min_image feasible cost hne⟩


private def lowPred (s : Fin 4 → Bool) := pack fun j => if s j then 1 else 0
private def naive (x : Word) (s : Fin 4 → Bool) := (x ^^^ flags s) + lowPred s

private theorem xor_pack (a b : Fin 4 → Byte) :
    pack a ^^^ pack b = pack (fun j => a j ^^^ b j) := by
  unfold pack
  repeat rw [BitVec.xor_append]

private theorem naive_exact (v : Fin 4 → Fin 128) (s : Fin 4 → Bool) :
    naive (mag v) s = sneg (mag v) (flags s) ↔
      ∀ j : Fin 3, s j.castSucc = true → (v j.castSucc).val ≠ 0 := by
  let err (j : Fin 4) : ℕ := if s j = true ∧ (v j).val = 0 then 1 else 0
  let a (j : Fin 4) := (BitVec.ofNat 8 (v j) ^^^ (if s j then 255 else 0)).toNat
  let d (j : Fin 4) := ((if s j then 1 else 0) : Byte).toNat
  let b (j : Fin 4) := (BitVec.ofInt 8 (signed v s j)).toNat
  have localSum : ∀ (x : Fin 128) (neg : Bool),
      (BitVec.ofNat 8 x ^^^ (if neg then 255 else 0)).toNat + ((if neg then 1 else 0) : Byte).toNat =
      (BitVec.ofInt 8 (if neg then -(x.val : ℤ) else x.val)).toNat +
        256*(if neg = true ∧ x.val = 0 then 1 else 0) := by decide +kernel
  have he (j : Fin 4) : a j + d j = b j + 256*err j := localSum _ _
  have exactSum : radix a + radix d = radix b + 256*radix err := by
    unfold radix
    linarith only [he 0, he 1, he 2, he 3]
  have bounded : radix b < 4294967296 := by
    rw [show radix b = (pack (fun j => BitVec.ofInt 8 (signed v s j))).toNat from (pack_nat _).symm]
    exact BitVec.isLt _
  have e (j : Fin 4) : err j ≤ 1 := by dsimp [err]; split <;> decide
  have criterion : (radix b + 256*radix err)%4294967296 = radix b ↔
      err 0 = 0 ∧ err 1 = 0 ∧ err 2 = 0 := by
    dsimp only [radix] at bounded ⊢
    have := e 0
    have := e 1
    have := e 2
    have := e 3
    omega
  rw [← BitVec.toNat_inj, naive, BitVec.toNat_add, (sneg_signed v s).1, mag, flags, xor_pack, lowPred,
    pack_nat, pack_nat, pack_nat]
  change (radix a + radix d)%4294967296 = radix b ↔ _
  rw [exactSum, criterion]
  have no (j : Fin 4) : err j = 0 ↔ (s j = true → (v j).val ≠ 0) := by simp [err]
  rw [no, no, no]
  constructor
  · rintro ⟨h₀,h₁,h₂⟩ j
    fin_cases j <;> assumption
  · exact fun h => ⟨h 0,h 1,h 2⟩

/-- A selected zero below the top byte produces an observable carry. IQ1 entry 1029
is all zero, and the five magnitude alphabets exclude zero at every address. -/
theorem naive_zero_carry_counterexample (v : Fin 4 → Fin 128) (s : Fin 4 → Bool) :
    ((0x00000100 ^^^ 0x000000ff : Word) + 1) = 0x00000200 ∧
    sneg 0x00000100 0x000000ff = 0x00000100 ∧
    (naive (mag v) s = sneg (mag v) (flags s) ↔
      ∀ j : Fin 3, s j.castSucc = true → (v j.castSucc).val ≠ 0) ∧
    (∀ j : Fin 8, wideByte 1029 j = 0) ∧ ∀ f i, 0 < (gridDigit f i).val :=
  ⟨rfl, rfl, naive_exact v s, by decide +kernel, fun f i => (gridDigit f i).property.1⟩

/-- Doubling the dot issues is exact for a fixed tile. A dominating memory floor
can erase the elapsed-time difference even when issue counts differ. -/
theorem split_dot_crossover (N : ℕ) (hN : 0 < N) (Us Up d J : ℚ) :
    N+N = 2*N ∧ N < 2*N ∧
    (Us+N*d < Up+2*N*d+J ↔ Us-Up < N*d+J) ∧
    (∀ M : ℕ, 0 < M → 3+M < 2+3*M) ∧ (3+1,2+3*1) = (4,(5 : ℕ)) ∧
    max 100 (3+2) = max 100 (2+3*2 : ℕ) := by
  exact ⟨by omega, by omega, by constructor <;> intro h <;> linarith, by omega, rfl, rfl⟩

private def residentBlocks (cap reserve user threads regs arch : ℕ) :=
  min (cap/(user+reserve)) (min threads (min regs arch))

/-- LDS/shared-memory ceilings in KiB, including the per-block SM86 reservation.
All other resource ceilings jointly constrain residency. -/
theorem grid_residency_cliffs (cap reserve user threads regs arch k : ℕ) (hu : 0 < user+reserve) :
    (k ≤ residentBlocks cap reserve user threads regs arch ↔
      k*(user+reserve) ≤ cap ∧ k ≤ threads ∧ k ≤ regs ∧ k ≤ arch) ∧
    [24,24+16,24+4].map (fun u => 64/u) = [2,1,2] ∧
    [36,36+16,36+4,32+16].map (fun u => 100/(u+1)) = [2,1,2,2] ∧
    48 < 36+16 ∧ 32+16 = (48 : ℕ) ∧ 2*(32+16+1) ≤ (100 : ℕ) := by
  exact ⟨by simp [residentBlocks, Nat.le_div_iff_mul_le hu],
    by decide, by decide, by decide, rfl, by decide⟩

private def probe (dense : Bool) (i : Fin 32) : ℤ :=
  if dense then (if i.val < 16 then 1 else -1) else if i.val = 0 then 1 else if i.val = 16 then -1 else 0

private def probeHalf (weight : Fin 32 → ℤ) (dense : Bool) (h : Fin 2) : ℤ :=
  ∑ j : Fin 16, let i : Fin 32 := ⟨16*h.val+j.val, by omega⟩; weight i * probe dense i

private def iq2Probe (f : Lookup) := lookupLane f (fun _ => 0)
private def iq1Probe (mobile ones : Bool) : Fin 32 → ℤ :=
  let p : Raw := fun k => if k < 4 then (if ones then 255 else 5)
    else if mobile then 0x77 else if k = 4 then 0x24 else 0x09
  lookupLane (if mobile then .iq1_M else .iq1_S) p

private def twoScale (l h : ℤ) : ℚ := (l : ℚ) + 3*h
private def withDelta (l h al ah : ℤ) : ℚ := twoScale l h + twoScale al ah / 8

/-- One opposite activation per half cancels the ordinary dot and sum. Separate
scales and delta statistics distinguish the outputs. Dense opposite halves give
sixteen times the sparse values. IQ1_S also retains its separately narrowed offset. -/
theorem scale_and_offset_information_witnesses :
    (8*((1/2 : ℚ)+0)/4, 8*((1/2 : ℚ)+1)/4) = (1,3) ∧
    (∀ f ∈ [Lookup.iq2_S,.iq2_XS],
      let w := iq2Probe f
      probeHalf w false 0 + probeHalf w false 1 = 0 ∧
      twoScale (probeHalf w false 0) (probeHalf w false 1) = -16 ∧
      twoScale (probeHalf w true 0) (probeHalf w true 1) = -256) ∧
    (let w := iq1Probe true true
     let A := probeHalf (fun _ => 1)
     probeHalf w false 0 + probeHalf w false 1 = 0 ∧ A false 0 + A false 1 = 0 ∧
     withDelta (probeHalf w false 0) (probeHalf w false 1) (A false 0) (A false 1) = -9/4 ∧
     withDelta (probeHalf w true 0) (probeHalf w true 1) (A true 0) (A true 1) = -36) ∧
    (∀ i, iq1Probe false false i = 0) ∧
    (let w := iq1Probe false false 0
     (w : ℚ)*0 + 0/8 = 0 ∧ (w : ℚ)*1 + 1/8 = 1/8) ∧
    (let base := (2:ℚ)^(-24:ℤ)
     nearestEven (base/base) = 1 ∧ nearestEven ((base/8)/base) = 0 ∧
       rnWord (base/8) = 0x32000000 ∧ rnWord (base/8) ≠ rnWord 0) ∧
    (1 + (-1) = (0 : ℤ) ∧ (1/8 : ℚ)*1 + (-1/8)*(-1) = 1/4) := by
  decide +kernel

end MLResearch.CodebookGridVQOpt

