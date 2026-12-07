/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.MI50UnpackAmortizationAndSlab

/-!
# Uniform packed integer decoding

Words are little-endian. A packet contains 32 lanes. Integer transformations take place
before the caller's first rounded operation. Instruction counts describe the isolated
one-lane unpack programs in Track 33 at revision b175b9e5. The instruction model uses
normalized dataflow with explicit sharing and fused Boolean operations. Its certificates
compare register semantics and opcode counts with the reported isolated probes.
-/

namespace MLResearch.CodebookUniformPackedOpt

open Finset
open CanonicalDecodeDAGAndExactMoE (rnWord RedTree eval)
open MoEPrefetchAndExactSuperaccumulators (nearestEven roundBinary32)
open MI50UnpackAmortizationAndSlab (Payload machineHalf mathHalf packed_dot4_halves_exact)
open MTPTileAndThroughput (passes)

/-- Unsigned payload bits. Each decoder chooses its signed or unsigned interpretation. -/
abbrev Byte := BitVec 8
/-- A 32-bit register or published FP32 bit pattern. -/
abbrev Word := BitVec 32
/-- The 16 bits of one persisted FP16 metadata field. -/
abbrev Half := BitVec 16

/-- Pack four bytes in increasing lane order, least significant byte first. -/
def pack (b : Fin 4 → Byte) : Word := b 3 ++ b 2 ++ b 1 ++ b 0

/-- Read byte j of a packed register. -/
def byte (w : Word) (j : Fin 4) := w.extractLsb' (8*j.val) 8

private theorem byte_pack (b : Fin 4 → Byte) (j : Fin 4) : byte (pack b) j = b j := by
  fin_cases j <;> norm_num [byte, pack, BitVec.extractLsb'_append_eq_ite]

/-- Source formats sharing the signed-byte execution decoder. -/
inductive Q8Source where
  | q80 | q81 | q8k
  deriving DecidableEq

/-- Number of K32 packets in one source block. -/
def slices : Q8Source → ℕ
  | .q8k => 8
  | _ => 1

/-- Source weight sums omitted from the prepared packet. -/
def Aux : Q8Source → Type
  | .q80 => Unit
  | .q81 => BitVec 16
  | .q8k => Fin 16 → BitVec 16

/-- Copied half scale for ordinary blocks and source FP32 scale for a superblock. -/
def Q8Scale : Q8Source → Type
  | .q8k => Word
  | _ => Half

/-- Apply the device half conversion only at the computed-scale boundary. -/
def prepareScale (narrow : Word → Half) : (f : Q8Source) → Q8Scale f → Half
  | .q80, d | .q81, d => d
  | .q8k, d => narrow d

/-- Form the execution ID, scale and eight packed words for one valid K32 slice. -/
def prepareQ8 (narrow : Word → Half) (f : Q8Source) (d : Q8Scale f) (_ : Aux f)
    (p : Fin (32*slices f) → Byte) (s : Fin (slices f)) : ℕ × Half × (Fin 8 → Word) :=
  (19, prepareScale narrow f d, fun g =>
    pack fun j => p ⟨32*s.val+4*g.val+j.val, by omega⟩)

/-- Finite binary16 rounding, with positive zero at exact or rounded zero. -/
def roundHalfValue (x : ℚ) : ℚ :=
  let guess : ℤ := (x.num.natAbs.log2 : ℤ) - x.den.log2
  let e := if |x| < (2 : ℚ)^guess then guess-1 else guess
  let step : ℚ := 2 ^ max (-24 : ℤ) (e-10)
  step * nearestEven (x / step)

/-- The integer payload survives every Q8 repacker. Only Q8_K narrows its scale. -/
theorem q8_prepare_exact (narrow : Word → Half) (f : Q8Source) (d : Q8Scale f) (x y : Aux f)
    (p : Fin (32*slices f) → Byte) (s : Fin (slices f)) :
    let packet := prepareQ8 narrow f d x p s
    packet.1 = 19 ∧ packet.2.1 = prepareScale narrow f d ∧
    (∀ g j, byte (packet.2.2 g) j = p ⟨32*s.val+4*g.val+j.val, by omega⟩) ∧
    packet = prepareQ8 narrow f d y p s ∧
    (let v : ℚ := 1 + 1/2048
     rnWord v = 0x3f801000 ∧ roundHalfValue v = 1 ∧ rnWord (roundHalfValue v) = 0x3f800000) := by
  exact ⟨rfl, rfl, fun g j => byte_pack (fun l => p ⟨32*s.val+4*g.val+l.val, by omega⟩) j, rfl, by decide +kernel⟩

/-- Shift a field into position and mask parallel lanes. -/
def project (w : Word) (shift : ℕ) (mask : Word) := (w >>> shift) &&& mask

/-- Bias each unsigned nibble by 120 and flip the sign bit of each byte. -/
def center4 (x : Word) := (x + 0x78787878) ^^^ 0x80808080

/-- Scalar four-bit reference for byte j in the selected half. -/
def nibble (w : Word) (h : Fin 2) (j : Fin 4) := w.extractLsb' (8*j.val+4*h.val) 4

private theorem project_bits (w mask : Word) (s : ℕ) (j : Fin 4) (i : ℕ) (hi : i < 8) :
    (byte (project w s mask) j).getLsbD i =
      (w.getLsbD (s+(8*j.val+i)) && mask.getLsbD (8*j.val+i)) := by
  simp [byte, project, hi, Nat.add_comm]

private theorem project_nibble (w : Word) (h : Fin 2) (j : Fin 4) :
    byte (project w (4*h.val) 0x0f0f0f0f) j = (nibble w h j).setWidth 8 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have mask : ∀ (j : Fin 4) (i : Fin 8),
      (0x0f0f0f0f : Word).getLsbD (8*j.val+i.val) = decide (i.val < 4) := by decide +kernel
  rw [project_bits _ _ _ _ _ hi, mask j ⟨i, hi⟩]
  simp [nibble, hi, Bool.and_comm, Nat.add_left_comm, Nat.add_assoc]

private def digit (n : ℕ) : ℕ → ℕ
  | 0 => n%256
  | k+1 => digit (n/256) k

private theorem digit_div (n k : ℕ) : digit n k = n / 256^k % 256 := by
  induction k generalizing n with
  | zero => simp [digit]
  | succ k ih => rw [digit, ih, Nat.div_div_eq_div_mul, pow_succ']

private theorem digit_add (n m k : ℕ) (h : ∀ i ≤ k, digit n i + digit m i < 256) :
    digit (n+m) k = digit n k + digit m k := by
  have lo := h 0 (Nat.zero_le _)
  change n%256 + m%256 < 256 at lo
  induction k generalizing n m with
  | zero => change (n+m)%256 = n%256+m%256; omega
  | succ k ih =>
    have carry : (n+m)/256 = n/256+m/256 := by omega
    simp only [digit, carry]
    apply ih
    · exact fun i hi => h (i+1) (Nat.succ_le_succ hi)
    · exact h 1 (by omega)

private theorem byte_digit (w : Word) (j : Fin 4) : (byte w j).toNat = digit w.toNat j.val := by
  rw [digit_div]
  simp [byte, Nat.shiftRight_eq_div_pow, pow_mul]

private theorem center_byte (w : Word) (small : ∀ j, (byte w j).toNat < 16) (j : Fin 4) :
    (byte (center4 w) j).toInt = (byte w j).toNat - (8 : ℤ) := by
  have digits (i : Fin 4) : digit w.toNat i.val < 16 := byte_digit w i ▸ small i
  have imm : ∀ i : Fin 4, digit 0x78787878 i.val = 120 := by decide +kernel
  have top := digits 3
  rw [digit_div] at top
  change w.toNat / 16777216 % 256 < 16 at top
  have bound := w.isLt
  have nowrap : w.toNat+0x78787878 < 2^32 := by omega
  have addByte : byte (w + 0x78787878) j = byte w j + 120 := by
    apply BitVec.eq_of_toNat_eq
    rw [byte_digit, BitVec.toNat_add, show (0x78787878 : Word).toNat = 0x78787878 by rfl, Nat.mod_eq_of_lt nowrap, digit_add, imm j,
      BitVec.toNat_add, byte_digit, show (120 : Byte).toNat = 120 by rfl]
    · have := digits j
      omega
    · intro i hi
      let k : Fin 4 := ⟨i, by omega⟩
      have h := digits k
      have d := imm k
      change digit w.toNat k.val + digit 0x78787878 k.val < 256
      omega
  have flip : (0x80808080 : Word).extractLsb' (8*j.val) 8 = 128 := by fin_cases j <;> rfl
  have localCenter : ∀ b : Fin 16,
      (((BitVec.ofNat 8 b.val + 120) ^^^ 128).toInt) = (b.val : ℤ)-8 := by decide +kernel
  unfold center4 byte
  rw [BitVec.extractLsb'_xor, flip, ← byte, addByte]
  simpa only [BitVec.ofNat_toNat, BitVec.setWidth_eq, byte] using localCenter ⟨_, small j⟩

/-- Word g supplies lanes 4g+j and 16+4g+j through the low and high projections. -/
theorem q4_swar_exact (p : Fin 4 → Word) (g : Fin 4) (h : Fin 2) (j : Fin 4) :
    let x := project (p g) (4*h.val) 0x0f0f0f0f
    let q := nibble (p g) h j
    byte x j = q.setWidth 8 ∧ (byte (center4 x) j).toInt = (q.toNat : ℤ)-8 := by
  dsimp only
  have small (k : Fin 4) : (byte (project (p g) (4*h.val) 0x0f0f0f0f) k).toNat < 16 := by
    rw [project_nibble, BitVec.toNat_setWidth]
    have := (nibble (p g) h k).isLt
    omega
  refine ⟨project_nibble .., ?_⟩
  rw [center_byte _ small, project_nibble, BitVec.toNat_setWidth]
  have := (nibble (p g) h j).isLt
  omega

/-- Place the four two-bit fields of the low input byte in separate byte lanes. -/
def scatter (v : Word) := (v &&& 3) ||| ((v &&& 12) <<< 6) |||
  ((v &&& 48) <<< 12) ||| ((v &&& 192) <<< 18)

/-- Center each scattered Q2 code by subtracting one in its byte lane. -/
def center2 (v : Word) := (v + 0x7f7f7f7f) ^^^ 0x80808080

/-- Place the four lookup indices in the low two bits of four selector nibbles. -/
def prmtSelectors (v : Word) :=
  let pairs := (v ||| (v <<< 4)) &&& 0x0f0f
  (pairs ||| (pairs <<< 2)) &&& 0x3333

/-- A PRMT selector in 0…3 selects a byte of its first register. -/
def lookupQ2 (v : Word) (j : Fin 4) : Byte :=
  (0x020100ff : Word).extractLsb' (8*((prmtSelectors v).extractLsb' (4*j.val) 4).toNat) 8

/-- Both implementations produce the centered signed two-bit code in each byte. -/
theorem q20_scatter_prmt_exact : ∀ (b : Fin 256) (j : Fin 4),
    let v := BitVec.ofNat 32 b.val
    let q : ℤ := (b.val / 2^(2*j.val)) % 4
    (byte (center2 (scatter v)) j).toInt = q-1 ∧ (lookupQ2 v j).toInt = q-1 := by
  decide +kernel

/-- Extract one two-bit field from all four bytes in parallel. -/
def plane (w : Word) (t : Fin 4) := project w (2*t.val) 0x03030303

/-- Scalar field t of little-endian byte j. -/
def pairField (w : Word) (j t : Fin 4) := w.extractLsb' (8*j.val+2*t.val) 2

private theorem plane_byte (w : Word) (t j : Fin 4) :
    byte (plane w t) j = (pairField w j t).setWidth 8 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have mask : ∀ (j : Fin 4) (i : Fin 8),
      (0x03030303 : Word).getLsbD (8*j.val+i.val) = decide (i.val < 2) := by decide +kernel
  rw [plane, project_bits _ _ _ _ _ hi, mask j ⟨i, hi⟩]
  simp [pairField, hi, Bool.and_comm, Nat.add_left_comm, Nat.add_assoc]

/-- Canonical K32 index of a half, group and byte. -/
def lane (h : Fin 2) (t j : Fin 4) : Fin 32 := ⟨16*h.val+4*t.val+j.val, by omega⟩

/-- Pack four strided source codes per byte of a prepared Q2_K half. -/
def repackQ2 (q : Fin 32 → BitVec 2) (h : Fin 2) : Word :=
  pack fun j => q (lane h 3 j) ++ q (lane h 2 j) ++ q (lane h 1 j) ++ q (lane h 0 j)

private theorem field_byte (w : Word) (j t : Fin 4) :
    pairField w j t = (byte w j).extractLsb' (2*t.val) 2 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have hin : 2*t.val+i < 8 := by omega
  simp [pairField, byte, hi, hin, Nat.add_assoc]

/-- Extract a K32 slice from the original 64-byte Q2_K superblock payload. -/
def q2kSource (p : Fin 64 → Byte) (sub : Fin 8) (i : Fin 32) : BitVec 2 :=
  let k := 32*sub.val+i.val
  (p ⟨32*(k/128)+k%32, by dsimp [k]; omega⟩).extractLsb' (2*(k%128/32)) 2

/-- Transposed payload planes extract the prepared bytes and invert source-code repacking. -/
theorem q2k_planes_exact (w : Fin 2 → Word) (q : Fin 32 → BitVec 2) (h : Fin 2) (t j : Fin 4) :
    byte (plane (w h) t) j = (pairField (w h) j t).setWidth 8 ∧
    byte (plane (repackQ2 q h) t) j = (q (lane h t j)).setWidth 8 ∧
    ∀ p sub, byte (plane (repackQ2 (q2kSource p sub) h) t) j =
      (q2kSource p sub (lane h t j)).setWidth 8 := by
  have unpacked (codes : Fin 32 → BitVec 2) :
      byte (plane (repackQ2 codes h) t) j = (codes (lane h t j)).setWidth 8 := by
    rw [plane_byte, field_byte, repackQ2, byte_pack]
    fin_cases t <;> norm_num [BitVec.extractLsb'_append_eq_ite]
  exact ⟨plane_byte .., unpacked q, fun p sub => unpacked (q2kSource p sub)⟩

/-- Swap masked disjoint pairs of fields separated by s bits. -/
def exchange (w : Word) (s : ℕ) (m : Word) :=
  let t := (w ^^^ (w >>> s)) &&& m
  w ^^^ t ^^^ (t <<< s)

/-- Transpose the four-by-four array of two-bit fields in a register. -/
def transpose2 (w : Word) := exchange (exchange w 6 0x00cc00cc) 12 0x0000f0f0

private def exchangedIndex (s : ℕ) (m : Word) (i : ℕ) :=
  if m.getLsbD i then i+s else if s ≤ i && m.getLsbD (i-s) then i-s else i

private theorem exchange_bit (w m : Word) (s i : ℕ) (hi : i < 32)
    (disjoint : ¬(m.getLsbD i = true ∧ s ≤ i ∧ m.getLsbD (i-s) = true)) :
    (exchange w s m).getLsbD i = w.getLsbD (exchangedIndex s m i) := by
  simp only [exchange, BitVec.getLsbD_xor, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_and,
    BitVec.getLsbD_ushiftRight, hi, decide_true, Bool.true_and, exchangedIndex]
  by_cases hs : s ≤ i <;> cases hm : m.getLsbD i <;> cases hl : m.getLsbD (i-s) <;>
    simp_all [Nat.add_comm, Nat.not_lt_of_ge, Nat.not_le_of_gt]
  grind

private theorem transpose_field (w : Word) (j t : Fin 4) :
    pairField (transpose2 w) j t = pairField w t j := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  let a := 8*j.val+2*t.val+i
  let b := exchangedIndex 12 0x0000f0f0 a
  have cert : ∀ (j t : Fin 4) (i : Fin 2),
      let a := 8*j.val+2*t.val+i.val
      let b := exchangedIndex 12 0x0000f0f0 a
      a < 32 ∧ ¬((0x0000f0f0 : Word).getLsbD a ∧ 12 ≤ a ∧ (0x0000f0f0 : Word).getLsbD (a-12)) ∧
      b < 32 ∧ ¬((0x00cc00cc : Word).getLsbD b ∧ 6 ≤ b ∧ (0x00cc00cc : Word).getLsbD (b-6)) ∧
      exchangedIndex 6 0x00cc00cc b = 8*t.val+2*j.val+i.val := by decide +kernel
  obtain ⟨ha, da, hb, db, perm⟩ := cert j t ⟨i, hi⟩
  simp only [pairField, BitVec.getLsbD_extractLsb', hi, decide_true, Bool.true_and, transpose2]
  rw [exchange_bit _ _ _ _ ha da, exchange_bit _ _ _ _ hb db, perm]

/-- Exchange the group and byte coordinates within each K16 half. -/
def transposeLane (i : Fin 32) : Fin 32 :=
  ⟨16*(i.val/16)+4*(i.val%4)+i.val/4%4, by omega⟩

private def transposeEquiv : Fin 32 ≃ Fin 32 where
  toFun := transposeLane
  invFun := transposeLane
  left_inv := by decide +kernel
  right_inv := by decide +kernel

/-- Ordinary Q2_0 stores successive groups in successive bytes of each half. -/
def ordinaryQ20 (p : Fin 2 → Word) (i : Fin 32) : BitVec 2 :=
  pairField (p ⟨i.val/16, by omega⟩) ⟨i.val/4%4, by omega⟩ ⟨i.val%4, by omega⟩

private theorem ordinary_lane (p : Fin 2 → Word) (h : Fin 2) (t j : Fin 4) :
    ordinaryQ20 p (lane h t j) = pairField (p h) t j := by
  unfold ordinaryQ20 lane
  congr 2 <;> first | (apply Fin.ext; dsimp; omega) | (dsimp; omega)

private theorem transpose_lane (h : Fin 2) (t j : Fin 4) :
    transposeLane (lane h t j) = lane h j t := by
  exact (by decide +kernel : ∀ h t j, transposeLane (lane h t j) = lane h j t) h t j

/-- Either transpose the two weight words or permute both operands within each half. -/
theorem q20_transpose_or_permute (p : Fin 2 → Word) (h : Fin 2) (t j : Fin 4)
    (q a : Fin 32 → ℤ) :
    byte (plane (transpose2 (p h)) t) j = (ordinaryQ20 p (lane h t j)).setWidth 8 ∧
    byte (plane (p h) t) j = (ordinaryQ20 p (transposeLane (lane h t j))).setWidth 8 ∧
    (∑ i, q (transposeLane i)*a (transposeLane i)) = (∑ i, q i*a i) ∧
    (∑ t, ∑ j, a (transposeLane (lane h t j))) = ∑ t, ∑ j, a (lane h t j) := by
  refine ⟨by rw [plane_byte, transpose_field, ordinary_lane],
    by rw [plane_byte, transpose_lane, ordinary_lane],
    Equiv.sum_comp transposeEquiv (fun i => q i*a i), ?_⟩
  simp only [transpose_lane]
  exact sum_comm

/-! ## Staged metadata and integer arithmetic -/

open MI50UnpackAmortizationAndSlab (Device Staged)

/-- A field of a little-endian bit stream. Surrounding fields may contain any bits. -/
def storeField (lo hi bit width code : ℕ) :=
  lo % 2^bit + 2^bit * (code + 2^width * hi)

/-- Read a fixed-width unsigned code at a bit address. -/
def readField (stream bit width : ℕ) := stream / 2^bit % 2^width

private theorem read_store (lo hi bit width code : ℕ) (h : code < 2^width) :
    readField (storeField lo hi bit width code) bit width = code := by
  simp [readField, storeField, Nat.add_mul_div_left, Nat.div_eq_of_lt (Nat.mod_lt lo (Nat.two_pow_pos bit)),
    Nat.mod_eq_of_lt h]

/-- Multiply a widened base by its integer coefficient and round to the stored half. -/
def scaledHalf (d : Device) (base : Word) (coeff : ℕ) :=
  d.narrow (d.mul base (d.integer coeff))

/-- Stage the primary scale and the signed effective minimum of a Q4_K packet. -/
def q4Meta (d : Device) (base : Half × Half) (s m : ℕ) : Staged :=
  ⟨scaledHalf d (d.widen base.1) s, scaledHalf d (d.widen base.2 ^^^ 0x80000000) m, 0⟩

/-- Stage both half-block scales and pack both signed effective minima in one word. -/
def q2Meta (d : Device) (base : Half × Half) (s₀ m₀ s₁ m₁ : ℕ) : Staged :=
  let scale := scaledHalf d (d.widen base.1)
  let emin := scaledHalf d (d.widen base.2 ^^^ 0x80000000)
  ⟨scale s₀, scale s₁, emin m₁ ++ emin m₀⟩

/-- Copy the original Q4_1 scale and minimum as half-word bit patterns. -/
def copiedQ41 (scale minimum : Half) : Staged := ⟨scale, minimum, 0⟩

/-- A slice may start at any superblock phase and bit offset. The adjacent stream bits
are arbitrary. Both paths give the same operands to every rounded device primitive. -/
theorem staged_metadata_exact (d : Device) (bases : ℕ → Half × Half) (phase shift : Fin 8)
    (k pitch : ℕ) (col : Fin pitch) (lo hi : ℕ)
    (coeff4 : Fin 8 → Fin 64 × Fin 64) (coeff2 : Fin 8 → Fin 256 × Fin 256) (s m : Half) :
    let base := bases ((k+phase.val)/8*pitch+col.val)
    let sub := Fin.ofNat 8 (k+phase.val)
    let (u,v) := coeff4 sub
    let (a,b) := coeff2 sub
    let address := fun width => shift.val + (k*pitch+col.val)*width
    let get := fun width code => readField (storeField lo hi (address width) width code)
      (address width) width
    let c := get 12 (u.val+64*v.val)
    let e := get 16 (a.val+256*b.val)
    q4Meta d base (c%64) (c/64) = q4Meta d base u.val v.val ∧
    q2Meta d base (e%16) (e/16%16) (e/256%16) (e/4096%16) =
      q2Meta d base (a.val%16) (a.val/16) (b.val%16) (b.val/16) ∧
    (copiedQ41 s m).primary = s ∧ (copiedQ41 s m).secondary = m := by
  dsimp only
  generalize coeff4 _ = uv
  generalize coeff2 _ = ab
  obtain ⟨u,v⟩ := uv
  obtain ⟨a,b⟩ := ab
  dsimp only
  rw [read_store _ _ _ 12 _ (by omega), read_store _ _ _ 16 _ (by omega)]
  refine ⟨?_, ?_, rfl, rfl⟩ <;> congr 1 <;> omega

/-- Subtract the zero point once, in the integer accumulator. -/
theorem fold_integer (q a : Fin 32 → ℤ) (c : ℤ) :
    (∑ i, (q i-c)*a i) = (∑ i, q i*a i) - c*∑ i, a i := by
  simp only [sub_mul, sum_sub_distrib, mul_sum]

/-- Integer accumulator after visiting exactly the lanes in I. -/
def seeded (q a : Fin 32 → ℤ) (c : ℤ) (I : Finset (Fin 32)) :=
  -c*(∑ i, a i) + ∑ i ∈ I, q i*a i

private theorem packet_bound (f : Fin 32 → ℤ) (b : ℤ) (hf : ∀ i, |f i| ≤ b) :
    |∑ i, f i| ≤ 32*b := (abs_sum_le_sum_abs ..).trans (calc
      _ ≤ ∑ _ : Fin 32, b := sum_le_sum fun i _ => hf i
      _ = _ := by simp)

private theorem fitsWord {z : ℤ} (h : |z| ≤ 524288) : (BitVec.ofInt 32 z).toInt = z := by
  obtain ⟨lo,hi⟩ := abs_le.mp h
  apply BitVec.toInt_ofInt_eq_self (by decide +kernel) <;> omega

private theorem prefix_bound (q a : Fin 32 → ℤ) (c limit r : ℤ) (I : Finset (Fin 32))
    (hc : |c| ≤ r) (hq : ∀ i, 0 ≤ q i ∧ q i ≤ limit) (ha : ∀ i, |a i| ≤ 128)
    (lo : -r ≤ -c) (hi : limit-c ≤ r) :
    |seeded q a c I| ≤ 32*(r*128) := by
  let term := fun i => (if i ∈ I then q i-c else -c)*a i
  have eqn : seeded q a c I = ∑ i, term i := by
    rw [seeded, ← sum_add_sum_compl I term]
    rw [sum_congr (s₁ := I) (f := term) rfl (g := fun i => (q i-c)*a i) (fun i h => by simp [term,h]),
      sum_congr (s₁ := Iᶜ) (f := term) rfl (g := fun i => -c*a i) (fun i h => by simp [term,mem_compl.mp h])]
    simp only [sub_mul, sum_sub_distrib, neg_mul, sum_neg_distrib, ← mul_sum]
    rw [← sum_add_sum_compl I a, mul_add]
    ring
  rw [eqn]
  apply packet_bound
  intro i
  rw [abs_mul]
  apply mul_le_mul _ (ha i) (abs_nonneg _) ((abs_nonneg c).trans hc)
  split
  · exact abs_le.mpr ⟨by have := (hq i).1; omega, by have := (hq i).2; omega⟩
  · simpa using hc

/-- Any subset can be the completed part of a dot chain, including the empty and full
subsets. All bounds concern mathematical integers, with an explicit signed word readback. -/
theorem seeded_dot_prefix_exact (q a : Fin 32 → ℤ) (c : ℤ) (I : Finset (Fin 32))
    (ha : ∀ i, |a i| ≤ 128) :
    seeded q a c I = (∑ i ∈ I, (q i-c)*a i) + ∑ i ∈ Iᶜ, -c*a i ∧
    |∑ i, a i| ≤ 4096 ∧
    (∀ (limit center radius raw : ℤ), (limit,center,radius,raw) ∈
        [(15,8,32768,61440),(3,1,8192,12288)] → (∀ i, 0 ≤ q i ∧ q i ≤ limit) →
      |seeded q a center I| ≤ radius ∧ |∑ i, q i*a i| ≤ raw ∧
      (BitVec.ofInt 32 (seeded q a center I)).toInt = seeded q a center I ∧
      (BitVec.ofInt 32 (∑ i, q i*a i)).toInt = ∑ i, q i*a i) ∧
    (∀ order : List (Fin 32), order.Nodup → order.toFinset = I →
      order.foldl (fun acc i => acc + BitVec.ofInt 32 (q i*a i))
        (BitVec.ofInt 32 (-c*∑ i, a i)) = BitVec.ofInt 32 (seeded q a c I)) := by
  refine ⟨?_, packet_bound a 128 ha, ?_, ?_⟩
  · simp only [seeded, sub_mul, sum_sub_distrib, neg_mul, sum_neg_distrib, ← mul_sum]
    rw [← sum_add_sum_compl I a, mul_add]
    ring
  · intro limit center radius raw cases hq
    have rawBound := packet_bound (fun i => q i*a i) (limit*128) fun i => by
      rw [abs_mul, abs_of_nonneg (hq i).1]
      exact mul_le_mul (hq i).2 (ha i) (abs_nonneg _) ((hq i).1.trans (hq i).2)
    simp only [List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at cases
    rcases cases with ⟨rfl,rfl,rfl,rfl⟩ | ⟨rfl,rfl,rfl,rfl⟩
    · have h := prefix_bound q a 8 15 8 I (by decide) hq ha (by decide) (by decide)
      exact ⟨h, rawBound, fitsWord (by omega), fitsWord (by omega)⟩
    · have h := prefix_bound q a 1 3 2 I (by decide) hq ha (by decide) (by decide)
      exact ⟨h, rawBound, fitsWord (by omega), fitsWord (by omega)⟩

  · rintro order nodup rfl
    rw [seeded, List.sum_toFinset _ nodup]
    generalize -c * ∑ i, a i = seed
    induction order generalizing seed with
    | nil => simp
    | cons x xs ih =>
      simp only [List.foldl_cons, ← BitVec.ofInt_add, List.map_cons, List.sum_cons]
      rw [ih nodup.of_cons, add_assoc]

/-- The eight four-lane integer dot products in a K32 packet. -/
def dotGroups (q a : Fin 32 → ℤ) :=
  ∑ g : Fin 8, ∑ j : Fin 4, q (finProdFinEquiv (g,j))*a (finProdFinEquiv (g,j))

private theorem groups_eq (q a : Fin 32 → ℤ) : dotGroups q a = ∑ i, q i*a i := by
  unfold dotGroups
  rw [← Fintype.sum_prod_type (fun z : Fin 8 × Fin 4 => q (finProdFinEquiv z)*a (finProdFinEquiv z))]
  exact Equiv.sum_comp (finProdFinEquiv (m := 8) (n := 4)) (fun i => q i*a i)

private theorem byteBound (x : Int8) : |x.toInt| ≤ 128 :=
  abs_le.mpr ⟨x.le_toInt, by have := x.toInt_lt; omega⟩

/-- Both weight extension modes recover the small unsigned code. Eight dot4 groups
cover K32, and even full-range signed weights fit the unsaturated accumulator. -/
theorem signed_byte_dot_exact (q : Fin 32 → Fin 16) (w a : Payload) :
    let b := fun i => BitVec.ofNat 8 (q i).val
    (∀ i, (b i).toInt = (q i).val ∧ (b i).toNat = (q i).val) ∧
    dotGroups (fun i => (b i).toInt) (fun i => (a i).toInt) =
      dotGroups (fun i => (b i).toNat) (fun i => (a i).toInt) ∧
    dotGroups (fun i => (b i).toInt) (fun i => (a i).toInt) = ∑ i, (q i).val*(a i).toInt ∧
    (let smallWeights := fun i => Int8.ofBitVec (b i)
     machineHalf smallWeights a 0 + machineHalf smallWeights a 1 =
       dotGroups (fun i => (b i).toNat) (fun i => (a i).toInt)) ∧
    (let z := ∑ i, (w i).toInt*(a i).toInt
     |z| ≤ 524288 ∧ (BitVec.ofInt 32 z).toInt = z ∧
     machineHalf w a 0 + machineHalf w a 1 = z) := by
  have small : ∀ x : Fin 16, (BitVec.ofNat 8 x.val).toInt = x.val ∧
      (BitVec.ofNat 8 x.val).toNat = x.val := by decide +kernel
  have h := packet_bound (fun i => (w i).toInt*(a i).toInt) (128*128) fun i => by
    rw [abs_mul]
    exact mul_le_mul (byteBound _) (byteBound _) (abs_nonneg _) (by decide)
  dsimp only
  simp only [(small _).1, (small _).2]
  refine ⟨fun _ => ⟨trivial,trivial⟩, trivial, groups_eq .., ?_, h, fitsWord h,
    (packed_dot4_halves_exact w a).2.1⟩
  rw [(packed_dot4_halves_exact ..).2.1, groups_eq]
  simp only [Int8.toInt_ofBitVec, (small _).1]

/-- K32 matrix output with the weights outside half h set to zero. -/
def maskedDot (w a : Payload) (h : Fin 2) :=
  ∑ i : Fin 32, (if i.val/16 = h.val then (w i).toInt else 0)*(a i).toInt

private theorem masked_half (w a : Payload) (h : Fin 2) : maskedDot w a h = mathHalf w a h := by
  unfold maskedDot mathHalf
  rw [← Equiv.sum_comp (finProdFinEquiv (m := 2) (n := 16)),
    Fintype.sum_prod_type, Fin.sum_univ_two]
  fin_cases h <;> simp [finProdFinEquiv, Nat.div_eq_of_lt, Nat.add_comm]

/-- Per matrix output, two K16 products and complementary masked K32 products give
the same independent dots. Dotting byte ones recovers the two correction sums. -/
theorem dual_half_terms_exact (w a : Payload) :
    (∀ h, machineHalf w a h = mathHalf w a h ∧ maskedDot w a h = mathHalf w a h ∧
      machineHalf (fun _ => 1) a h = ∑ j : Fin 16, (a ⟨16*h.val+j.val, by omega⟩).toInt) ∧
    machineHalf w a 0 + machineHalf w a 1 = ∑ i, (w i).toInt*(a i).toInt := by
  refine ⟨fun h => ⟨(packed_dot4_halves_exact w a).1 h, masked_half w a h, ?_⟩,
    (packed_dot4_halves_exact w a).2.1⟩
  rw [(packed_dot4_halves_exact ..).1]
  simp [mathHalf]

/-- Each packet contributes integer leaves, metadata leaves and its activation scale
to the caller's ordered expression, including partial reductions and the epilogue. -/
inductive Input (K M : Type*) where
  | integer (k : K)
  | metadata (m : M)
  | activation (k : K)

/-- Evaluate the ordered caller tree at its integer, metadata and activation leaves. -/
def publication {K M U O : Type*} (tree : RedTree (Input K M) U O)
    (castInt : ℤ → Word) (unary : U → Word → Word) (binary : O → Word → Word → Word)
    (z : K → ℤ) (metadata : M → Word) (scale : K → Word) : Word :=
  eval ⟨(fun | .integer k => castInt (z k) | .metadata m => metadata m | .activation k => scale k),
    unary, binary⟩ tree

/-- Equality of all input words substitutes through every fixed backend operation and
every ordered K merge. The second conclusion instantiates the substitution for folding. -/
theorem publication_substitution {K M U O : Type*} (tree : RedTree (Input K M) U O)
    (castInt : ℤ → Word) (unary : U → Word → Word) (binary : O → Word → Word → Word)
    (z z' : K → ℤ) (metadata metadata' : M → Word) (scale scale' : K → Word)
    (hz : ∀ k, z k = z' k) (hm : ∀ m, metadata m = metadata' m) (hs : ∀ k, scale k = scale' k)
    (q a : K → Fin 32 → ℤ) (c : K → ℤ) :
    let run := publication tree castInt unary binary
    run z metadata scale = run z' metadata' scale' ∧
    run (fun k => ∑ i, (q k i-c k)*a k i) metadata scale =
      run (fun k => (∑ i, q k i*a k i) - c k*∑ i, a k i) metadata' scale' := by
  rw [funext hz, funext hm, funext hs]
  exact ⟨rfl, by simp only [fold_integer]⟩

/-! ## Isolated instruction programs -/

/-- Direct packed-field projection families. -/
inductive Projection where
  | identity | nibble | twoBit
  deriving DecidableEq

/-- Number of source words and number of projected fields per word. -/
def projectionShape : Projection → ℕ × ℕ
  | .identity => (8,1)
  | .nibble => (4,2)
  | .twoBit => (2,4)

/-- Required masks and shifts in a direct projection with a free identity path. -/
def required (f : Projection) : ℕ × ℕ :=
  let (inputs, fields) := projectionShape f
  (if fields = 1 then 0 else inputs*fields, inputs*(fields-1))

/-- Each output mask and each nonzero offset has an owner. Extra operations can only
increase the cost in this normal form. -/
theorem projection_normal_form_cost (f : Projection) :
    IsLeast {n : ℕ | ∃ masks shifts, (required f).1 ≤ masks ∧ (required f).2 ≤ shifts ∧
      n = masks+shifts} ((required f).1+(required f).2) ∧
    [Projection.identity, .nibble, .twoBit].map (fun p => (required p).1+(required p).2) =
      [0,12,14] := by
  refine ⟨⟨⟨_,_,le_rfl,le_rfl,rfl⟩, ?_⟩, rfl⟩
  rintro _ ⟨_,_,hm,hs,rfl⟩
  exact Nat.add_le_add hm hs

/-- Targets of the three isolated unpack instruction ledgers. -/
inductive GPU where
  | gfx906 | gfx1100 | sm86
  deriving DecidableEq

/-- Integer opcode classes used in the unpack and scalar-dot ledgers. -/
inductive Op where
  | mask | lshr | lshl | bitOr | or3 | andOr | shlOr | add | xor | xor3 | bfi | lop3 | shf | dot4
  deriving DecidableEq

/-- A logical shift on Ampere uses SHF, and Boolean functions use LOP3. -/
def lowerOp (gpu : GPU) (op : Op) : Op :=
  match gpu, op with
  | .sm86, .lshr | .sm86, .lshl => .shf
  | .sm86, .mask | .sm86, .bitOr | .sm86, .andOr | .sm86, .xor | .sm86, .xor3 => .lop3
  | _, _ => op

/-- A straight-line bit-routing expression. Composition binds its argument once.
Fused nodes each issue one machine instruction. -/
inductive Route where
  | src
  | mask (x : Route) (m : Word)
  | left (x : Route) (s : ℕ)
  | right (x : Route) (s : ℕ)
  | join (x y : Route)
  | or3 (x y z : Route)
  | andOr (x : Route) (m : Word) (y : Route)
  | shlOr (x : Route) (n : ℕ) (y : Route)
  | bindWord (arg body : Route)

/-- Evaluate an instruction expression on an arbitrary input register. -/
def Route.run (w : Word) : Route → Word
  | .src => w
  | .mask x m => x.run w &&& m
  | .left x s => x.run w <<< s
  | .right x s => x.run w >>> s
  | .join x y => x.run w ||| y.run w
  | .or3 x y z => x.run w ||| y.run w ||| z.run w
  | .andOr x m y => (x.run w &&& m) ||| y.run w
  | .shlOr x n y => (x.run w <<< n) ||| y.run w
  | .bindWord x body => body.run (x.run w)

/-- Emit the instruction classes in dependency order, preserving shared inputs. -/
def Route.ops : Route → List Op
  | .src => []
  | .mask x _ => x.ops ++ [.mask]
  | .left x _ => x.ops ++ [.lshl]
  | .right x _ => x.ops ++ [.lshr]
  | .join x y => x.ops ++ y.ops ++ [.bitOr]
  | .or3 x y z => x.ops ++ y.ops ++ z.ops ++ [.or3]
  | .andOr x _ y => x.ops ++ y.ops ++ [.andOr]
  | .shlOr x _ y => x.ops ++ y.ops ++ [.shlOr]
  | .bindWord x body => x.ops ++ body.ops

private def leftBits (f : ℕ → List ℕ) (s i : ℕ) :=
  if decide (i < 32) && !decide (i < s) then f (i-s) else []

/-- Input bit positions whose disjunction supplies output bit i. -/
private def Route.bits : Route → ℕ → List ℕ
  | .src, i => if i < 32 then [i] else []
  | .mask x m, i => if m.getLsbD i then x.bits i else []
  | .left x s, i => leftBits x.bits s i
  | .right x s, i => x.bits (s+i)
  | .join x y, i => x.bits i ++ y.bits i
  | .or3 x y z, i => x.bits i ++ y.bits i ++ z.bits i
  | .andOr x m y, i => (if m.getLsbD i then x.bits i else []) ++ y.bits i
  | .shlOr x s y, i => leftBits x.bits s i ++ y.bits i
  | .bindWord x body, i => (body.bits i).flatMap x.bits

private theorem leftBits_any (f : ℕ → List ℕ) (p : ℕ → Bool) (s i : ℕ) :
    (leftBits f s i).any p = (decide (i < 32) && !decide (i < s) && (f (i-s)).any p) := by
  unfold leftBits
  generalize (decide (i < 32) && !decide (i < s)) = b
  cases b <;> simp

private theorem Route.bit_semantics (r : Route) (w : Word) (i : ℕ) :
    (r.run w).getLsbD i = (r.bits i).any w.getLsbD := by
  induction r generalizing w i with
  | src =>
    by_cases h : i < 32
    · simp [Route.run, Route.bits, h]
    · simp [Route.run, Route.bits, h, BitVec.getLsbD_of_ge _ _ (by omega : 32 ≤ i)]
  | bindWord x body hx hb =>
    simp only [Route.run, Route.bits, hb, List.any_flatMap]
    exact congrArg (body.bits i |>.any) (funext (hx w))
  | mask x m hx | andOr x m _ hx _ =>
    cases h : m.getLsbD i <;> simp_all [Route.run, Route.bits]
  | _ => simp_all [Route.run, Route.bits, leftBits_any, Bool.or_assoc, Bool.and_assoc]

private theorem route_eq {r s : Route} (h : ∀ i : Fin 32, r.bits i = s.bits i) (w : Word) :
    r.run w = s.run w := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [Route.bit_semantics, Route.bit_semantics, h ⟨i,hi⟩]

private def shifted (s : ℤ) : Route :=
  if 0 < s then .left .src s.toNat else if s < 0 then .right .src (-s).toNat else .src

private def scalarScatter : Route :=
  .join (.join (.join (.mask .src 3) (.left (.mask .src 12) 6))
    (.left (.mask .src 48) 12)) (.left (.mask .src 192) 18)

private def scatterSpec (g : Fin 4) : Route :=
  .bindWord (.mask (.right .src (8*g.val)) 255) scalarScatter

/-- AMD's first byte uses three masked shifts. Later bytes form the bottom two
fields together, mask the upper fields separately, and finish with OR3. -/
private def amdScatter (g : Fin 4) : Route :=
  if g = 0 then
    .or3 (.andOr .src 3 (.left (.mask .src 12) 6))
      (.left (.mask .src 48) 12) (.left (.mask .src 192) 18)
  else
    let bottom := if g = 3 then Route.shlOr .src 6 .src else .andOr .src 3 (.left .src 6)
    .or3 (.bindWord (.right .src (8*g.val)) (.mask bottom 0x303))
      (.mask (shifted (12-8*(g.val : ℤ))) 0x30000)
      (.mask (shifted (18-8*(g.val : ℤ))) 0x3000000)

/-- Boolean/shift normal forms for the Ampere scatter. The last byte can be split
in two stages because the right shift already zero-extends it. -/
private def smScatter (g : Fin 4) : Route :=
  if g = 3 then
    let spread := fun (s : ℕ) (m : Word) => Route.mask (.join .src (.left .src s)) m
    .bindWord (.right .src 24) (.bindWord (spread 12 0x000f000f) (spread 6 0x03030303))
  else
    let field := fun j => shifted (6*j - 8*(g.val : ℤ))
    .andOr (field 3) 0x3000000 (.andOr (field 2) 0x30000
      (.andOr (field 1) 0x300 (.mask (field 0) 3)))

private theorem scatter_routes (g : Fin 4) (w : Word) :
    (amdScatter g).run w = scatter ((byte w g).setWidth 32) ∧
    (smScatter g).run w = scatter ((byte w g).setWidth 32) := by
  have checks : ∀ (g : Fin 4) (i : Fin 32),
      (amdScatter g).bits i = (scatterSpec g).bits i ∧
      (smScatter g).bits i = (scatterSpec g).bits i := by decide +kernel
  have spec : (scatterSpec g).run w = scatter ((byte w g).setWidth 32) := by
    have b : (w >>> (8*g.val)) &&& (255 : Word) = (byte w g).setWidth 32 := by
      apply BitVec.eq_of_toNat_eq
      simp [byte, Nat.and_two_pow_sub_one_eq_mod (n := 8)]
      omega
    change scatter ((w >>> (8*g.val)) &&& 255) = _
    rw [b]
  exact ⟨(route_eq (fun i => (checks g i).1) w).trans spec,
    (route_eq (fun i => (checks g i).2) w).trans spec⟩

/-- A computed value with the straight-line instructions issued to produce it. -/
structure Block (α : Type) where
  /-- Registers produced by the program. -/
  value : α
  /-- Instructions in issue order. -/
  ops : List Op

instance : Monad Block where
  pure x := ⟨x, []⟩
  bind x f := let y := f x.value; ⟨y.value, x.ops ++ y.ops⟩

private def step (op : Op) (value : Word) : Block Word := ⟨value,[op]⟩

private def exchangeBlock (gpu : GPU) (w : Word) (s : ℕ) (m : Word) : Block Word := do
  let y ← step .lshr (w >>> s)
  let z ← step .xor (w ^^^ y)
  let t ← step .mask (z &&& m)
  let u ← step .lshl (t <<< s)
  if gpu = .gfx906 then
    let v ← step .bfi ((y &&& m) ||| (w &&& ~~~m))
    step .xor (v ^^^ u)
  else step .xor3 (w ^^^ t ^^^ u)

private theorem exchangeBlock_value (gpu : GPU) (w : Word) (s : ℕ) (m : Word) :
    (exchangeBlock gpu w s m).value = exchange w s m := by
  have select : ((w >>> s) &&& m) ||| (w &&& ~~~m) = w ^^^ ((w ^^^ (w >>> s)) &&& m) := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_not, BitVec.getLsbD_xor,
      hi, decide_true, Bool.true_and]
    cases w.getLsbD i <;> cases (w >>> s).getLsbD i <;> cases m.getLsbD i <;> decide
  cases gpu
  · change _ ^^^ _ = _
    dsimp only [step]
    rw [select]
    rfl
  · rfl
  · rfl

private def projectionBlock (w : Word) (s : ℕ) (m : Word) : Block Word := do
  let v ← if s = 0 then pure w else step .lshr (w >>> s)
  step .mask (v &&& m)

private def centerBlock (w bias : Word) : Block Word := do
  let v ← step .add (w+bias)
  step .xor (v ^^^ 0x80808080)

/-- Isolated unpack programs in the order used by the measurement table. -/
inductive Probe where
  | q8 | q4 | q4Centered | planes | scatterCentered | transpose
  deriving DecidableEq

private def four (f : Fin 4 → Block Word) : Block (List Word) := do
  let a ← f 0
  let b ← f 1
  let c ← f 2
  let d ← f 3
  pure [a,b,c,d]

private def planeBlock (w : Word) := four fun t => projectionBlock w (2*t.val) 0x03030303

/-- One input register's outputs. Q4's two ports go to the low and high K16 groups. -/
def unpack (gpu : GPU) (probe : Probe) (w : Word) : Block (List Word) := do
  match probe with
  | .q8 => pure [w]
  | .q4 | .q4Centered =>
    let one : ℕ → Block Word := fun h => do
      let x ← projectionBlock w h 0x0f0f0f0f
      if probe = .q4Centered then centerBlock x 0x78787878 else pure x
    let lo ← one 0
    let hi ← one 4
    pure [lo,hi]
  | .planes => planeBlock w
  | .scatterCentered =>
    four fun g => do
      let r := if gpu = .sm86 then smScatter g else amdScatter g
      let v ← (⟨r.run w,r.ops⟩ : Block Word)
      centerBlock v 0x7f7f7f7f
  | .transpose =>
    let a ← exchangeBlock gpu w 6 0x00cc00cc
    let b ← exchangeBlock gpu a 12 0x0000f0f0
    planeBlock b

/-- Reference register outputs of one probe on one input word. -/
def expected (p : Probe) (w : Word) : List Word :=
  let q4 := [project w 0 0x0f0f0f0f, project w 4 0x0f0f0f0f]
  let planes := fun v => [plane v 0,plane v 1,plane v 2,plane v 3]
  match p with
  | .q8 => [w]
  | .q4 => q4
  | .q4Centered => q4.map center4
  | .planes => planes w
  | .scatterCentered => [0,1,2,3].map fun j => center2 (scatter ((byte w j).setWidth 32))
  | .transpose => planes (transpose2 w)

private theorem unpack_value (gpu : GPU) (p : Probe) (w : Word) :
    (unpack gpu p w).value = expected p w := by
  cases p
  case scatterCentered =>
    have route (g : Fin 4) : (if gpu = .sm86 then smScatter g else amdScatter g).run w =
        scatter ((byte w g).setWidth 32) := by
      split
      · exact (scatter_routes g w).2
      · exact (scatter_routes g w).1
    change [_,_,_,_] = [_,_,_,_]
    simp only [route]
    rfl
  case transpose =>
    change (planeBlock (exchangeBlock gpu (exchangeBlock gpu w 6 0x00cc00cc).value
      12 0x0000f0f0).value).value = _
    rw [exchangeBlock_value, exchangeBlock_value]
    rfl
  all_goals rfl

/-- Input registers consumed by one complete K32 unpack. -/
def inputWords : Probe → ℕ
  | .q8 => 8
  | .q4 | .q4Centered => 4
  | _ => 2

/-- Static instructions in one K32 unpack, before the eight scalar dot instructions. -/
def trace (gpu : GPU) (p : Probe) :=
  (List.replicate (inputWords p) ((unpack gpu p 0).ops.map (lowerOp gpu))).flatten

/-- Register results and the emitted trace of a complete packet, for arbitrary input bits. -/
def UnpackExact (gpu : GPU) : Prop :=
  (∀ p w, (unpack gpu p w).value = expected p w) ∧
  ∀ p (payload : Fin (inputWords p) → Word),
    ((List.ofFn fun i => (unpack gpu p (payload i)).ops.map (lowerOp gpu))).flatten = trace gpu p

private theorem bind_ops {α β : Type} (x : Block α) (f : α → Block β) :
    (x >>= f).ops = x.ops ++ (f x.value).ops := rfl

private theorem pure_ops {α : Type} (x : α) : (pure x : Block α).ops = [] := rfl

private theorem unpack_exact (gpu : GPU) : UnpackExact gpu := by
  refine ⟨unpack_value gpu, ?_⟩
  intro p payload
  have fixed (w : Word) : (unpack gpu p w).ops = (unpack gpu p 0).ops := by
    cases gpu <;> cases p <;>
      simp +decide [unpack, four, planeBlock, projectionBlock, centerBlock, exchangeBlock, step,
        bind_ops, pure_ops]
  simp only [fixed, List.ofFn_const, trace]

/-- Data-transform instruction counts for all six K32 probes. -/
def counts (gpu : GPU) := [Probe.q8,.q4,.q4Centered,.planes,.scatterCentered,.transpose].map
  (fun p => (trace gpu p).length)

/-- MI50 isolated unpack counts and the separate eight dot4 issues per K32. -/
theorem gfx906_unpack_trace :
    UnpackExact .gfx906 ∧
    counts .gfx906 = [0,12,28,14,84,38] ∧
    (trace .gfx906 .q4).count .mask = 8 ∧ (trace .gfx906 .q4).count .lshr = 4 ∧
    (trace .gfx906 .q4Centered).count .add = 8 ∧ (trace .gfx906 .q4Centered).count .xor = 8 ∧
    (List.replicate (Fintype.card (Fin 8)) Op.dot4).count .dot4 = 8 := by
  exact ⟨unpack_exact _, by decide +kernel⟩

/-- Restricted RDNA3 dual-issue table for this unpack's opcode alphabet. -/
def vopdPair (otherX otherY : Op → Bool) (wave : ℕ) (x y : Op) : Bool :=
  let xSlot := match x with | .mask | .lshr => false | op => otherX op
  let ySlot := match y with | .mask => true | .lshr => false | op => otherY op
  wave == 32 && xSlot && ySlot

/-- Neither ordering supplies an X-slot opcode. Native wave64 has no VOPD pairs. -/
theorem gfx1100_unpack_and_pairing :
    UnpackExact .gfx1100 ∧
    counts .gfx1100 = [0,12,28,14,84,34] ∧
    (∀ X Y, ((trace .gfx1100 .q4).flatMap fun x =>
      (trace .gfx1100 .q4).filter (vopdPair X Y 32 x)).length = 0) ∧
    (∀ X Y x y, vopdPair X Y 64 x y = false) := by
  exact ⟨unpack_exact _, by decide +kernel, fun _ _ => rfl, fun _ _ _ _ => rfl⟩

/-- Machine Boolean and shift issues for the isolated portable program. The counts
exclude PTX matrix instructions and the separate CUDA source intrinsic. -/
theorem sm86_unpack_trace :
    UnpackExact .sm86 ∧
    counts .sm86 = [0,12,28,14,76,34] ∧
    ((trace .sm86 .q4).count .lop3, (trace .sm86 .q4).count .shf) = (8,4) ∧
    ((trace .sm86 .planes).count .lop3, (trace .sm86 .planes).count .shf) = (8,6) := by
  exact ⟨unpack_exact _, by decide +kernel⟩

/-! ## Tile ownership, fragments and schedule comparisons -/

open MI50UnpackAmortizationAndSlab (slabTime fusedTime additive_slab_win_iff)

/-- The tile owner count, useful scalar instructions and the saving after charging
one slab producer per live packet. All time debits use the same additive units. -/
theorem mi50_tile_or_slab (M N K T U : ℕ) (hT : 0 < T)
    (unitTime write read residency sync fusedCompute slabCompute : ℚ) :
    let J := N*(K/32)
    let t := passes M T
    let owners := Fintype.card (Fin J × Fin t)
    let slabs := if M = 0 then 0 else J
    owners*U = J*t*U ∧ 8*Fintype.card (Fin J × Fin M) = 8*J*M ∧
    owners*U-slabs*U = J*(t-1)*U ∧
    (0 < M → (slabs*U*unitTime + write + read + residency + sync + slabCompute <
      owners*U*unitTime + fusedCompute ↔
      write+read+residency+sync+(slabCompute-fusedCompute) < (J*(t-1)*U : ℕ)*unitTime)) ∧
    (∀ (Q : ℕ) (d R miss Cf Vf P Vp H Cs Vs : ℚ),
      slabTime M Q d R P Vp (write+residency+sync) H Cs Vs read <
        fusedTime M T d R miss U Cf Vf ↔
      0 < M ∧ P/Vp+(write+residency+sync)+miss*d/R <
        t*((U : ℚ)/Vf+miss*d/R) - passes M Q*(H/Vs+read) + M*(Cf/Vf-Cs/Vs)) := by
  dsimp only
  simp only [Fintype.card_prod, Fintype.card_fin]
  refine ⟨trivial, by ring, ?_, ?_, fun Q d R miss Cf Vf P Vp H Cs Vs =>
    additive_slab_win_iff M T Q d R miss U Cf Vf P Vp (write+residency+sync) H Cs Vs read⟩
  · by_cases hm : M = 0
    · simp [hm, MTPTileAndThroughput.passes_zero _ hT]
    · simp [hm, Nat.mul_sub, Nat.sub_mul]
  · intro hm
    have ht : 1 ≤ passes M T := by
      obtain ⟨_,cap⟩ := MTPTileAndThroughput.passes_spec M T hm hT
      by_contra! h
      rw [show passes M T = 0 by omega] at cap
      simp_all
    simp only [hm.ne', ↓reduceIte, Nat.cast_mul, Nat.cast_sub ht, Nat.cast_one]
    constructor <;> intro h <;> linarith only [h]

/-- RDNA3 WMMA wave sizes. -/
inductive Wave where
  | wave32 | wave64
  deriving DecidableEq

/-- Number of lanes supplying identical input fragments per row or column. -/
def Wave.copies : Wave → ℕ | .wave32 => 2 | .wave64 => 4
/-- Number of accumulator elements held by each lane. -/
def Wave.elements : Wave → ℕ | .wave32 => 8 | .wave64 => 4

private def wmmaCoord (v : Wave) (x : Fin (16*v.copies) × Fin v.elements) : Fin 16 × Fin 16 :=
  (⟨v.copies*x.2.val+x.1.val/16, by
      cases v <;> have := x.1.isLt <;> have := x.2.isLt <;> simp [Wave.copies, Wave.elements] at * <;> omega⟩,
   ⟨x.1.val%16, Nat.mod_lt _ (by decide)⟩)

private def wmmaOwner (v : Wave) (rc : Fin 16 × Fin 16) : Fin (16*v.copies) × Fin v.elements :=
  (⟨16*(rc.1.val%v.copies)+rc.2.val, by cases v <;> simp [Wave.copies] <;> omega⟩,
   ⟨rc.1.val/v.copies, by cases v <;> simp [Wave.elements, Wave.copies] <;> omega⟩)

/-- Bijection from lane and accumulator element to matrix output coordinates. -/
def wmmaOutputs (v : Wave) : (Fin (16*v.copies) × Fin v.elements) ≃ (Fin 16 × Fin 16) where
  toFun := wmmaCoord v
  invFun := wmmaOwner v
  left_inv := by cases v <;> decide +kernel
  right_inv := by cases v <;> decide +kernel

/-- Number a wave lane by input replica and matrix row or column. -/
def wmmaInputs (v : Wave) : (Fin v.copies × Fin 16) ≃ Fin (16*v.copies) :=
  finProdFinEquiv.trans (finCongr (Nat.mul_comm _ _))

/-- Read one four-byte VGPR of a row or a column for a K16 WMMA. -/
def wmmaOperand (v : Wave) (rows : Fin 16 → Fin 16 → Byte)
    (l : Fin (16*v.copies)) (reg : Fin 4) : Word :=
  pack fun j => rows ⟨l.val%16, Nat.mod_lt _ (by decide)⟩ (finProdFinEquiv (reg,j))

/-- A and column-major B each replicate their four contiguous input registers across
the wave. The inverse output map identifies the unique lane and accumulator element. -/
theorem rdna3_wmma_fragment_exact (v : Wave) (A B : Fin 16 → Fin 16 → Byte)
    (rep : Fin v.copies) (rc : Fin 16) (reg j : Fin 4) (w a : Payload) :
    Function.Bijective (wmmaOutputs v) ∧
    (∀ l e, ((wmmaOutputs v (l,e)).1.val, (wmmaOutputs v (l,e)).2.val) =
      (v.copies*e.val+l.val/16,l.val%16)) ∧
    Function.Bijective (wmmaInputs v) ∧
    (∀ X ∈ [A,B], byte (wmmaOperand v X (wmmaInputs v (rep,rc)) reg) j =
      X rc ⟨4*reg.val+j.val, by omega⟩) ∧
    (∀ h, maskedDot w a h = mathHalf w a h) ∧
    machineHalf w a 0 + machineHalf w a 1 = ∑ i, (w i).toInt*(a i).toInt := by
  refine ⟨(wmmaOutputs v).bijective, fun _ _ => rfl, (wmmaInputs v).bijective, ?_,
    fun h => (dual_half_terms_exact w a).1 h |>.2.1, (dual_half_terms_exact w a).2⟩
  intro X _
  rw [wmmaOperand, byte_pack]
  congr 1
  · apply Fin.ext
    change (rc.val+16*rep.val)%16 = rc.val
    simp [Nat.mod_eq_of_lt rc.isLt]
  · apply Fin.ext
    exact Nat.add_comm _ _

/-- Ampere maps register bytes to B's K-by-column coordinates. -/
def ampereB : (Fin 32 × Fin 2 × Fin 4) ≃ (Fin 32 × Fin 8) where
  toFun := fun (l,r,j) => (⟨16*r.val+4*(l.val%4)+j.val, by omega⟩, ⟨l.val/4, by omega⟩)
  invFun := fun (k,p) => (⟨4*p.val+k.val%16/4, by omega⟩, ⟨k.val/16, by omega⟩, ⟨k.val%4, by omega⟩)
  left_inv := by decide +kernel
  right_inv := by decide +kernel

/-- Ampere maps register bytes to A's row-by-K coordinates. -/
def ampereA : (Fin 32 × Fin 4 × Fin 4) ≃ (Fin 16 × Fin 32) where
  toFun := fun (l,r,j) =>
    (⟨l.val/4+8*(r.val%2), by omega⟩, ⟨16*(r.val/2)+4*(l.val%4)+j.val, by omega⟩)
  invFun := fun (i,k) =>
    (⟨4*(i.val%8)+k.val%16/4, by omega⟩, ⟨2*(k.val/16)+i.val/8, by omega⟩, ⟨k.val%4, by omega⟩)
  left_inv := by decide +kernel
  right_inv := by decide +kernel

/-- Ampere accumulator register ownership for a 16-by-8 output tile. -/
def ampereC : (Fin 32 × Fin 4) ≃ (Fin 16 × Fin 8) where
  toFun := fun (l,e) => (⟨l.val/4+8*(e.val/2), by omega⟩, ⟨2*(l.val%4)+e.val%2, by omega⟩)
  invFun := fun (i,p) => (⟨4*(i.val%8)+p.val/2, by omega⟩, ⟨2*(i.val/8)+p.val%2, by omega⟩)
  left_inv := by decide +kernel
  right_inv := by decide +kernel

/-- Decode the selected low or high nibble word directly into a B register. -/
def directB (p : Fin 8 → Fin 4 → Word) (valid : Fin 8 → Bool) (l : Fin 32) (r : Fin 2) :=
  let col : Fin 8 := ⟨l.val/4, by omega⟩
  if valid col then project (p col ⟨l.val%4, by omega⟩) (4*r.val) 0x0f0f0f0f else 0

/-- Scalar reference for one B matrix coordinate, including zeroed column tails. -/
def scalarB (p : Fin 8 → Fin 4 → Word) (valid : Fin 8 → Bool) (k : Fin 32) (col : Fin 8) : Byte :=
  if valid col then (nibble (p col ⟨k.val%16/4, by omega⟩)
    ⟨k.val/16, by omega⟩ ⟨k.val%4, by omega⟩).setWidth 8 else 0

/-- Every fragment coordinate has multiplicity one. The two direct Q4 B registers
agree bytewise with a scalar read at the hardware coordinate, including column tails. -/
theorem ampere_mma_fragment_exact (p : Fin 8 → Fin 4 → Word) (valid : Fin 8 → Bool)
    (l : Fin 32) (r : Fin 2) (j : Fin 4) :
    Function.Bijective ampereB ∧ Function.Bijective ampereA ∧ Function.Bijective ampereC ∧
    (Fintype.card (Fin 32 × Fin 8), Fintype.card (Fin 16 × Fin 32), Fintype.card (Fin 16 × Fin 8)) =
      (256,512,128) ∧
    byte (directB p valid l r) j = scalarB p valid (ampereB (l,r,j)).1 (ampereB (l,r,j)).2 := by
  refine ⟨ampereB.bijective, ampereA.bijective, ampereC.bijective, by decide +kernel, ?_⟩
  simp only [directB, scalarB, ampereB, Equiv.coe_fn_mk]
  by_cases live : valid ⟨l.val/4, by omega⟩ = true
  · simp only [live, ite_true, project_nibble]
    congr 3 <;> apply Fin.ext <;> dsimp <;> omega
  · simp [live, byte]

/-- A fixed tile schedule issues one instruction for each tile, depth and half-pass
coordinate. Expert routing rounds the row count separately for each expert. -/
theorem tile_instruction_count {E : Type*} [Fintype E] (M N K : ℕ) (align : 32 ∣ K)
    (dual : Bool) (rows : E → ℕ) :
    let B := K/32
    let u := if dual then 2 else 1
    let tiles := fun m width => Fin B × Fin (passes m 16) × Fin (passes N width)
    Fintype.card (Fin 2 × tiles M 16) = 2*B*passes M 16*passes N 16 ∧
    Fintype.card (Fin u × tiles M 8) = u*B*passes M 16*passes N 8 ∧
    2*M*N*(32*B) = 2*M*N*K ∧
    (∑ e, Fintype.card (Fin 2 × tiles (rows e) 16)) = 2*B*(∑ e, passes (rows e) 16)*passes N 16 ∧
    (∑ e, Fintype.card (Fin u × tiles (rows e) 8)) = u*B*(∑ e, passes (rows e) 16)*passes N 8 := by
  dsimp only
  simp [Nat.mul_div_cancel' align, Nat.mul_assoc, sum_mul, mul_sum]

/-- Incremental sum production, permutation and delivery are charged in common units. -/
theorem fold_amortization_iff (M N T : ℕ) (old new A F E common : ℚ) :
    let t : ℚ := passes M T
    common + N*t*new + M*A + M*N*F + E < common + N*t*old ↔
      M*A + M*N*F + E < N*t*(old-new) := by
  dsimp only
  constructor <;> intro h <;> linarith only [h]

/-- Each resource term uses total demand on that resource. The fastest-time conclusion
requires certified bounds on elapsed time for every competing legal schedule. -/
theorem roofline_dispatch_certificate {P J : Type*} (legal : Finset P) (resources : Finset J)
    (hp : legal.Nonempty) (hj : resources.Nonempty) (rate : J → ℚ) (demand : P → J → ℚ)
    (pos : ∀ j ∈ resources, 0 < rate j) (bw : J) (hbw : bw ∈ resources)
    (elapsed upper : P → ℚ) :
    let L := fun p => resources.sup' hj (fun j => demand p j / rate j)
    (∀ p, demand p bw / rate bw = L p ↔
      ∀ j ∈ resources, demand p j * rate bw ≤ demand p bw * rate j) ∧
    IsLeast (L '' (legal : Set P)) (legal.inf' hp L) ∧
    (∀ p ∈ legal, (∀ q ∈ legal, L q ≤ elapsed q) → elapsed p ≤ upper p →
      (∀ q ∈ legal, q ≠ p → upper p < L q) → ∀ q ∈ legal, q ≠ p → elapsed p < elapsed q) := by
  intro L
  refine ⟨?_, ?_, fun p _ lower bound sep q hq ne => bound.trans_lt ((sep q hq ne).trans_le (lower q hq))⟩
  · intro p
    have hpos := pos bw hbw
    constructor
    · intro h j hj'
      apply (div_le_div_iff₀ (pos j hj') hpos).mp
      exact h ▸ le_sup' (fun j => demand p j/rate j) hj'
    · intro h
      exact le_antisymm (le_sup' (fun j => demand p j / rate j) hbw) (sup'_le _ _ fun j hj' =>
        (div_le_div_iff₀ (pos j hj') hpos).mpr (h j hj'))
  · obtain ⟨p,hp',he⟩ := exists_mem_eq_inf' hp L
    exact ⟨⟨p,hp',he.symm⟩, fun _ ⟨q,hq,eqn⟩ => eqn ▸ inf'_le L hq⟩

/-! ## Sharp witnesses -/

/-- Moving the centering subtraction across the rounded products changes one ULP. -/
theorem postscale_ulp :
    let a := fun i : Fin 32 => if i = 0 then (1 : ℤ) else 0
    let q := fun i : Fin 32 => if i = 0 then (13 : ℤ) else 0
    let raw := ∑ i, q i*a i
    let S := ∑ i, a i
    let z := ∑ i, (q i-8)*a i
    let d : ℚ := roundBinary32 ((1 + 1/2^23)*1)
    (raw,S,z) = (13,1,5) ∧ rnWord (d*z) = 0x40a00001 ∧
    rnWord (d*raw) = 0x41500002 ∧ rnWord (d*(8*S)) = 0x41000001 ∧
    rnWord (roundBinary32 (d*raw)-roundBinary32 (d*(8*S))) = 0x40a00002 := by
  decide +kernel

/-- Full-range signed bytes and a Q4 raw code both have explicit long-dot overflow
witnesses. Centering the Q4 weight before the long reduction keeps this witness in range. -/
theorem long_dot_overflows :
    let signed := (131072 : ℤ)*(-128)*(-128)
    let raw := (1127296 : ℤ)*15*127
    let centered := (1127296 : ℤ)*(15-8)*127
    signed = 2^31 ∧ (BitVec.ofInt 32 signed).toInt = -(2^31) ∧
    raw = 2147498880 ∧ (BitVec.ofInt 32 raw).toInt = -2147468416 ∧
    centered = 1002166144 ∧ (BitVec.ofInt 32 centered).toInt = centered := by
  decide +kernel

/-- Flipping the nibble's sign bit centers a signed four-bit result. Byte extension
and activation signedness both change observable products. -/
theorem plain_xor_fails :
    ((0 : Byte) ^^^ 8).toInt = 8 ∧ (0 : ℤ)-8 = -8 ∧
    (∀ q : Fin 16, ((BitVec.ofNat 4 q.val) ^^^ 8).toInt = (q.val : ℤ)-8) ∧
    1*(0xff : Byte).toInt = -1 ∧ 1*(0xff : Byte).toNat = 255 := by
  decide +kernel

/-- Unit activation in one half. The other half contributes zero at both FP joins. -/
def dualProbe (s₀ s₁ e₀ e₁ : ℚ) (high : Bool) (q : ℚ) : Word :=
  let mul := fun x y => roundBinary32 (x*y)
  let add := fun x y => roundBinary32 (x+y)
  let term := fun u v x => mul 1 (add (mul u (if high then 0 else x)) (mul v (if high then x else 0)))
  rnWord (add (term s₀ s₁ q) (term e₀ e₁ 1))

/-- Probes with the same code disagree across halves. Even an arbitrary function of
that code cannot represent the four results. With zero minima the scales alone disagree. -/
theorem q2k_no_single_pair :
    ((0xc200 : Half) ++ (0xbc00 : Half)) = (0xc200bc00 : Word) ∧
    (let probe := dualProbe 1 2 (-1) (-3)
     [probe false 0,probe false 1,probe true 0,probe true 1] =
      [0xbf800000,0,0xc0400000,0xbf800000] ∧
     ¬∃ single : ℚ → Word, ∀ h : Bool, ∀ q ∈ ([0,1] : List ℚ), single q = probe h q) ∧
    dualProbe 1 2 0 0 false 1 = 0x3f800000 ∧ dualProbe 1 2 0 0 true 1 = 0x40000000 := by
  refine ⟨rfl, ⟨by decide +kernel, ?_⟩, by decide +kernel⟩
  rintro ⟨single, h⟩
  have bad := (h false 0 (by decide)).symm.trans (h true 0 (by decide))
  exact (by decide +kernel : dualProbe 1 2 (-1) (-3) false 0 ≠ dualProbe 1 2 (-1) (-3) true 0) bad

/-- A one-digit lane encoding cannot recover the signed product by one on all 256
inputs. The usual low-nibble encoding already collides on zero and sixteen. -/
theorem one_nibble_activation_impossible (f : Fin 256 → Fin 16) :
    (¬∃ decode : Fin 16 → ℤ, ∀ a, decode (f a) = 1*(BitVec.ofFin a : Byte).toInt) ∧
    (0 : ℕ)%16 = 16%16 ∧ 1*(0 : Byte).toInt = 0 ∧ 1*(16 : Byte).toInt = 16 := by
  refine ⟨?_, by decide⟩
  rintro ⟨decode, h⟩
  have inj : Function.Injective f := by
    intro a b eqn
    have equal := (h a).symm.trans ((congrArg decode eqn).trans (h b))
    simp only [one_mul, BitVec.toInt_inj] at equal
    exact congrArg BitVec.toFin equal
  have small := Fintype.card_le_of_injective f inj
  simp at small

/-- Euclidean high and low digits for signed bytes, with the correction for a
signed-only low pass. Both identities operate before the scale publication. -/
theorem signed_split {ι : Type*} [Fintype ι] (w a : ι → ℤ) (ha : ∀ i, -128 ≤ a i ∧ a i ≤ 127) :
    let high := fun i => a i / 16
    let low := fun i => a i % 16
    (∀ i, -8 ≤ high i ∧ high i ≤ 7 ∧ 0 ≤ low i ∧ low i ≤ 15 ∧
      -8 ≤ low i-8 ∧ low i-8 ≤ 7 ∧ a i = 16*high i+low i) ∧
    (∑ i, w i*a i) = 16*(∑ i, w i*high i) + ∑ i, w i*low i ∧
    (∑ i, w i*a i) = 16*(∑ i, w i*high i) + (∑ i, w i*(low i-8)) + 8*∑ i, w i ∧
    (0xf : BitVec 4).toInt = -1 ∧ (15 : ℤ)%16 = 15 := by
  dsimp only
  have digits (i : ι) : a i = 16*(a i/16)+a i%16 := by omega
  have mixed : (∑ i, w i*a i) = 16*(∑ i, w i*(a i/16)) + ∑ i, w i*(a i%16) := by
    rw [mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by conv_lhs => rw [digits i]
                                      ring
  refine ⟨fun i => by have := ha i; omega, mixed, ?_, by decide⟩
  rw [mixed, mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/-- Product issues at equal issue rate, the full-precision time ratio, and the strict
crossover after charging both unpack ledgers. A true four-bit input needs one pass. -/
theorem split_ceiling_is_conditional (width K : ℕ) (hw : 0 < width) (aligned : 2*width ∣ K)
    (issue common H U₈ U₄ : ℚ) (hi : 0 < issue) (hc : 0 ≤ common) (hh : 0 ≤ H) :
    let bytes := K/width
    let digits := K/(2*width)
    let byteTime := bytes*issue + common
    let splitTime := (2*digits : ℕ)*issue + common + H
    bytes = 2*digits ∧ byteTime ≤ splitTime ∧ byteTime/splitTime ≤ 1 ∧
    (splitTime+U₄ < byteTime+U₈ ↔ U₄+H < U₈) ∧
    (0 < K → (bytes : ℚ)/digits = 2) := by
  obtain ⟨n,rfl⟩ := aligned
  have pos : 0 < 2*width := by omega
  have bytes : 2*width*n/width = 2*n := by
    rw [show 2*width*n = width*(2*n) by ring, Nat.mul_div_cancel_left _ hw]
  dsimp only
  rw [bytes, Nat.mul_div_cancel_left _ pos]
  push_cast
  have base : 0 ≤ 2*(n : ℚ)*issue+common := by positivity
  refine ⟨rfl, by linarith, ?_, by constructor <;> intro h <;> linarith, ?_⟩
  · by_cases h : 2*(n : ℚ)*issue+common+H = 0
    · simp [h]
    · exact (div_le_one (lt_of_le_of_ne (by linarith) (Ne.symm h))).mpr (by linarith)
  · intro h
    have hn : n ≠ 0 := by rintro rfl; simp at h
    field_simp

end MLResearch.CodebookUniformPackedOpt
