/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Data.Int.Log
import MLResearch.MI50UnpackAmortizationAndSlab

/-!
# Bit-exact nibble lookup for IQ4_NL, IQ4_XS and MXFP4

Lane zero occupies the least significant bits of each register. Instruction counts refer
to straight-line K32 decoder bodies or to an explicitly identified whole-entry certificate.
Device operations retain their operand order and rounding boundaries.
-/

namespace MLResearch.CodebookNibbleLUTOpt

open Finset
open MI50UnpackAmortizationAndSlab (Device)
open CanonicalDecodeDAGAndExactMoE (rnWord)
open MoEPrefetchAndExactSuperaccumulators (nearestEven)

/-- Unsigned machine registers and their little-endian lane types. -/
abbrev Word := BitVec 32
/-- One unsigned register lane. Signed dot products interpret it in two's complement. -/
abbrev Byte := BitVec 8
/-- Four-bit source code. -/
abbrev Code := BitVec 4
/-- Four independent source codes in output-lane order. -/
abbrev Quartet := Fin 4 → Code
/-- Sixteen byte values indexed by the complete nibble. -/
abbrev Table := Fin 16 → Byte
/-- Four resident 32-bit table words, or four words of K32 input. -/
abbrev Bank := Fin 4 → Word

/-- Four base-256 digits, least significant first. -/
def digits (x : Fin 4 → ℕ) := x 0 + 256*x 1 + 65536*x 2 + 16777216*x 3

/-- Pack four bytes into one little-endian register. -/
def pack (x : Fin 4 → Byte) : Word := BitVec.ofNat 32 (digits fun i => (x i).toNat)
/-- Read a byte from a 32-bit register. -/
def byte (w : Word) (i : Fin 4) : Byte := w.extractLsb' (8*i.val) 8
/-- Read a nibble at its little-endian index. -/
def nib {n : ℕ} (w : BitVec n) (i : ℕ) : Code := w.extractLsb' (4*i) 4

private theorem field_nat {w : ℕ} (x : BitVec w) (a b : ℕ) :
    (x.extractLsb' a b).toNat = x.toNat / 2^a % 2^b := by
  change (x.toNat >>> a) % 2^b = _
  rw [Nat.shiftRight_eq_div_pow]

private theorem pack_nat (x : Fin 4 → Byte) : (pack x).toNat = digits (fun i => (x i).toNat) := by
  apply Nat.mod_eq_of_lt
  have a := (x 0).isLt
  have b := (x 1).isLt
  have c := (x 2).isLt
  have d := (x 3).isLt
  dsimp only [digits]
  omega

private theorem byte_pack (x : Fin 4 → Byte) (i : Fin 4) : byte (pack x) i = x i := by
  apply BitVec.eq_of_toNat_eq
  simp only [byte, field_nat, pack_nat, digits]
  have a := (x 0).isLt
  have b := (x 1).isLt
  have c := (x 2).isLt
  have d := (x 3).isLt
  fin_cases i
  · change _ / 1 % 256 = (x 0).toNat
    omega
  · change _ / 256 % 256 = (x 1).toNat
    omega
  · change _ / 65536 % 256 = (x 2).toNat
    omega
  · change _ / 16777216 % 256 = (x 3).toNat
    omega

private theorem pack_byte (w : Word) : pack (byte w) = w := by
  apply BitVec.eq_of_toNat_eq
  rw [pack_nat]
  simp only [digits, byte, field_nat]
  have := w.isLt
  change w.toNat / 1 % 256 + 256*(w.toNat/256%256) + 65536*(w.toNat/65536%256) +
    16777216*(w.toNat/16777216%256) = w.toNat
  omega

private theorem word_ext {v w : Word} (h : ∀ i, byte v i = byte w i) : v = w := by
  simpa only [pack_byte] using congrArg pack (funext h)

/-- Partition a literal table into four consecutive groups of four bytes. -/
def tableWords (t : Table) : Bank := fun g => pack fun i => t ⟨4*g.val+i.val, by omega⟩
/-- Recover a table entry by quotient and remainder of its byte index. -/
def unpackTable (w : Bank) : Table := fun j =>
  byte (w ⟨j.val/4, by omega⟩) ⟨j.val%4, by omega⟩

/-- Literal packing is invertible. An injective encoding of every byte table needs four words. -/
theorem table_words_equiv :
    (∃ e : Table ≃ Bank, e.toFun = tableWords ∧ e.invFun = unpackTable) ∧
    ∀ (r : ℕ) (encode : Table → Fin r → Word), Function.Injective encode → 4 ≤ r := by
  constructor
  · refine ⟨⟨tableWords, unpackTable, ?_, ?_⟩, rfl, rfl⟩
    · intro t
      funext j
      simp only [unpackTable, tableWords, byte_pack]
      congr 1
      apply Fin.ext
      dsimp
      omega
    · intro w
      funext g
      apply word_ext
      intro i
      simp only [tableWords, byte_pack, unpackTable]
      congr 2 <;> first | (apply Fin.ext; dsimp; omega) | omega
  · intro r encode hinj
    let e (n : ℕ) : BitVec n ≃ Fin (2^n) := ⟨BitVec.toFin, BitVec.ofFin, fun _ => rfl, fun _ => rfl⟩
    let (n : ℕ) : Fintype (BitVec n) := Fintype.ofEquiv _ (e n).symm
    have h := Fintype.card_le_of_injective encode hinj
    have card (n : ℕ) : Fintype.card (BitVec n) = 2^n :=
      (Fintype.card_congr (e n)).trans
        (Fintype.card_fin _)
    simp only [Table, Word, Byte, Fintype.card_fun, Fintype.card_fin, card] at h
    clear hinj encode
    by_contra! small
    interval_cases r <;> norm_num at h

/-- Index the concatenation of two words with the first operand in the low four slots. -/
def pick (lo hi : Word) (j : ℕ) : Byte :=
  byte (if j % 8 < 4 then lo else hi) ⟨j%4, by omega⟩

/-- Replicate the most significant bit into all eight bits. -/
def signByte (x : Byte) : Byte := if x.toNat < 128 then 0 else 255

/-- Decode an AMD selector byte, including sign replication and the constant selectors. -/
def amdLane (a b : Word) (c : Byte) : Byte :=
  if c.toNat < 8 then pick b a c.toNat
  else if c.toNat < 12 then signByte (pick b a (2*(c.toNat-8)+1))
  else if c.toNat = 12 then 0 else 255

/-- Generic PTX selector. Bit three requests sign replication of the indexed byte. -/
def ptxLane (a b : Word) (s : Code) : Byte :=
  let x := pick a b s.toNat
  if s.toNat < 8 then x else signByte x

/-- Four-lane v_perm_b32 in instruction operand order. -/
def amd (a b c : Word) := pack fun i => amdLane a b (byte c i)
/-- Four-lane generic prmt.b32 with four adjacent selector nibbles. -/
def ptx (a b : Word) (s : BitVec 16) := pack fun i => ptxLane a b (nib s i)
/-- CUDA byte_perm copies bytes using the low three bits of each nibble. -/
def cudaBytePerm (a b : Word) (s : BitVec 16) := pack fun i => pick a b (nib s i).toNat

private theorem nib_and (s t : BitVec 16) (i : Fin 4) :
    nib (s &&& t) i = nib s i &&& nib t i := BitVec.extractLsb'_and
private theorem byte_and (s t : Word) (i : Fin 4) :
    byte (s &&& t) i = byte s i &&& byte t i := BitVec.extractLsb'_and
private theorem byte_or (s t : Word) (i : Fin 4) :
    byte (s ||| t) i = byte s i ||| byte t i := BitVec.extractLsb'_or
private theorem byte_xor (s t : Word) (i : Fin 4) :
    byte (s ^^^ t) i = byte s i ^^^ byte t i := BitVec.extractLsb'_xor

private theorem ptx_masked (a b : Word) (q : Code) :
    ptxLane a b (q &&& 7) = pick a b q.toNat := by
  have eqn : ∀ k : Fin 16, ((BitVec.ofFin k &&& (7 : Code)).toNat) = k.val % 8 := by decide +kernel
  rw [ptxLane, eqn q.toFin, ite_eq_left (Nat.mod_lt _ (by decide))]
  simp [pick, Nat.mod_mod_of_dvd _ (by decide : 4 ∣ 8)]

/-- Byte-index and sign semantics of AMD PERM, generic PTX PRMT and CUDA byte_perm. -/
theorem permute_lane_semantics (a b c : Word) (s : BitVec 16) (i : Fin 4) :
    byte (amd a b c) i = amdLane a b (byte c i) ∧
    byte (ptx a b s) i = ptxLane a b (nib s i) ∧
    cudaBytePerm a b s = ptx a b (s &&& 0x7777) := by
  refine ⟨byte_pack .., byte_pack .., congrArg pack (funext fun j => ?_)⟩
  rw [nib_and, show nib (0x7777 : BitVec 16) j = 7 by fin_cases j <;> rfl, ptx_masked]

/-- Direct table lookup in payload nibble order. -/
def adjacent (t : Table) (s : BitVec 16) := pack fun i => t (nib s i).toFin
/-- One decoded quartet from the low or high nibbles of four source bytes. -/
def plane (t : Table) (w : Word) (h : Fin 2) := pack fun i => t (nib w (2*i.val+h.val)).toFin
/-- Reorder the two adjacent results with the consumer's planar PRMT selector. -/
def adjacentPlane (t : Table) (w : Word) (h : Fin 2) :=
  ptx (adjacent t (w.extractLsb' 0 16)) (adjacent t (w.extractLsb' 16 16))
    (if h = 0 then 0x6420 else 0x7531)

/-- The two PRMT lane reorderings put all four source words into the two logical K16 planes. -/
theorem payload_plane_order (t : Table) (raw : Bank) (g : Fin 4) (h : Fin 2) (i : Fin 4) :
    adjacentPlane t (raw g) h = plane t (raw g) h ∧
    byte (plane t (raw g) h) i = t ((raw g).extractLsb' (8*i.val+4*h.val) 4).toFin := by
  constructor
  · apply word_ext
    intro j
    fin_cases h <;> fin_cases j <;>
      simp only [adjacentPlane, ptx, plane, byte_pack] <;>
      change byte (adjacent t _) _ = _ <;> rw [adjacent, byte_pack] <;>
      apply congrArg t <;> apply congrArg BitVec.toFin <;> ext k hk <;>
      simp only [nib, BitVec.getElem_extractLsb', BitVec.getLsbD_extractLsb'] <;>
      interval_cases k <;> rfl
  · rw [plane, byte_pack]
    rw [nib, show 4*(2*i.val+h.val) = 8*i.val+4*h.val by omega]

/-- Replicate a byte into each of the four register lanes. -/
def splat (b : Byte) := pack fun _ => b
/-- Read the low nibble of each byte in a register. -/
def spaced (n : Word) (i : Fin 4) : Code := (byte n i).setWidth 4
/-- Scalar lookup specification for four output bytes. -/
def reference (t : Table) (q : Quartet) := pack fun i => t (q i).toFin

private theorem masked_shift {w k : ℕ} (x : BitVec w) (a d : ℕ) (mask : BitVec k)
    (hm : ∀ j < k, k ≤ j+d → mask.getLsbD j = false) :
    (x >>> d).extractLsb' a k &&& mask = ((x.extractLsb' a k) >>> d) &&& mask := by
  ext j hj
  rw [← BitVec.getLsbD_eq_getElem, ← BitVec.getLsbD_eq_getElem]
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_extractLsb', BitVec.getLsbD_ushiftRight]
  by_cases h : j+d < k
  · simp [hj, show d+j < k by omega, Nat.add_left_comm d a]
  · simp [hm j hj (by omega)]

private theorem lowIndex (t : Table) (x : Byte) (high : Bool) :
    amdLane (tableWords t (if high then 3 else 1)) (tableWords t (if high then 2 else 0))
        (x &&& 7) = t ⟨(if high then 8 else 0) + x.toNat%8, by cases high <;> dsimp <;> omega⟩ := by
  have m : (x &&& 7).toNat = x.toNat%8 :=
    (by decide +kernel : ∀ k : Fin 256, (BitVec.ofFin k &&& (7:Byte)).toNat = k.val%8) x.toFin
  simp only [amdLane, m, Nat.mod_lt _ (by decide : 0 < 8), ↓reduceIte, pick, Nat.mod_mod]
  split <;> rw [tableWords, byte_pack] <;> congr 1 <;> apply Fin.ext <;> cases high <;> dsimp <;> omega

/-- Look up the three-bit index in either eight-byte half. -/
def amdHalf (t : Table) (n : Word) (high : Bool) :=
  amd (tableWords t (if high then 3 else 1)) (tableWords t (if high then 2 else 0))
    (n &&& splat 7)

private theorem half_lane (t : Table) (n : Word) (h : Bool) (i : Fin 4) :
    byte (amdHalf t n h) i =
      t ⟨(if h then 8 else 0) + (byte n i).toNat%8, by cases h <;> dsimp <;> omega⟩ := by
  simp only [amdHalf, amd, byte_pack, byte_and, splat, lowIndex]

/-- Combine the output lane number and its table-half bit in each selector byte. -/
def identitySel (n : Word) := (0x03020100 : Word) ||| ((n >>> 1) &&& splat 4)
/-- Select each byte from the corresponding position in one of two words. -/
def identityMux (lo hi n : Word) := amd hi lo (identitySel n)
/-- Two half lookups followed by the incumbent register mux. -/
def amdIdentity (t : Table) (n : Word) := identityMux (amdHalf t n false) (amdHalf t n true) n

private theorem identity_byte (n : Word) (i : Fin 4) :
    (byte (identitySel n) i).toNat = i.val + (if (spaced n i).toNat < 8 then 0 else 4) := by
  simp only [identitySel, byte_or, byte_and, splat, byte_pack]
  rw [show byte (n >>> 1) i &&& (4:Byte) = (byte n i >>> 1) &&& (4:Byte) from
    masked_shift n _ 1 4 (by intro j hj h; rw [show j = 7 by omega]; rfl)]
  exact (by decide +kernel : ∀ (j : Fin 4) (k : Fin 256),
    (byte 0x03020100 j ||| ((BitVec.ofFin k >>> 1) &&& 4)).toNat =
    j.val + (if ((BitVec.ofFin k : Byte).setWidth 4).toNat < 8 then 0 else 4)) i (byte n i).toFin

private theorem mux_lane (lo hi n : Word) (i : Fin 4) :
    byte (identityMux lo hi n) i = byte (if (spaced n i).toNat < 8 then lo else hi) i := by
  simp only [identityMux, amd, byte_pack, amdLane, identity_byte, pick]
  split_ifs <;> first | rfl | (congr 1; apply Fin.ext; dsimp; omega) | omega

private theorem halves_select (t : Table) (n : Word) (i : Fin 4) :
    byte (if (spaced n i).toNat < 8 then amdHalf t n false else amdHalf t n true) i =
      t (spaced n i).toFin := by
  simp only [spaced, BitVec.toNat_setWidth]
  split <;> rw [half_lane] <;> congr 1 <;> apply Fin.ext <;> simp <;> omega

/-- The third PERM uses the lane identity plus the source half's four-byte offset. -/
theorem amd_identity_mux_exact (t : Table) (n : Word) :
    amdIdentity t n = reference t (spaced n) ∧
    ∀ i, (byte (identitySel n) i).toNat = i.val + (if (spaced n i).toNat < 8 then 0 else 4) := by
  refine ⟨word_ext fun i => ?_, identity_byte n⟩
  rw [amdIdentity, mux_lane, halves_select, reference, byte_pack]

/-- Broadcast the nibble's high bit to bit zero of each byte. -/
def flags (n : Word) := (n >>> 3) &&& splat 1
/-- Map selectors zero and eight to all-zero and all-one bytes. -/
def selectMask (n : Word) := amd 0 0x8000 (n &&& splat 8)
/-- Scalar all-bits mask for the upper table half. -/
def maskByte (q : Code) : Byte := if q.toNat < 8 then 0 else 255

private theorem flag_lane (n : Word) (i : Fin 4) :
    byte (flags n) i = (byte n i >>> 3) &&& 1 := by
  rw [flags, byte_and, splat, byte_pack]
  exact masked_shift n _ 3 1 (by intro j hj h; interval_cases j <;> first | omega | rfl)

private theorem flags_bits (n : Word) (i : Fin 4) :
    (byte (flags n) i).toNat = if (spaced n i).toNat < 8 then 0 else 1 := by
  rw [flag_lane]
  exact (by decide +kernel : ∀ k : Fin 256, ((BitVec.ofFin k >>> 3) &&& (1:Byte)).toNat =
    if ((BitVec.ofFin k : Byte).setWidth 4).toNat < 8 then 0 else 1) (byte n i).toFin

private theorem mask_lane (n : Word) (i : Fin 4) : byte (selectMask n) i = maskByte (spaced n i) := by
  rw [selectMask, amd, byte_pack, byte_and, splat, byte_pack]
  exact (by decide +kernel : ∀ k : Fin 256, amdLane 0 0x8000 (BitVec.ofFin k &&& 8) =
    maskByte ((BitVec.ofFin k : Byte).setWidth 4)) (byte n i).toFin

private theorem mask_digit (n : Word) (i : Fin 4) :
    (byte (selectMask n) i).toNat = 255 * (byte (flags n) i).toNat := by
  rw [mask_lane, flags_bits, maskByte]
  split <;> rfl

/-- Four ways to broadcast bit three, including wraparound in the highest byte. -/
theorem bit3_mask_four_ways (n : Word) :
    255 * flags n = selectMask n ∧ ((flags n <<< 8) - flags n) = selectMask n ∧
    amd 0xffffffff 0 ((n >>> 1) &&& splat 4) = selectMask n ∧
    ∀ i, byte (selectMask n) i = maskByte (spaced n i) := by
  have scaled : (selectMask n).toNat = 255*(flags n).toNat := by
    conv_lhs => rw [← pack_byte (selectMask n), pack_nat]
    conv_rhs => rw [← pack_byte (flags n), pack_nat]
    simp only [digits, mask_digit]
    ring
  refine ⟨?_, ?_, word_ext fun i => ?_, mask_lane n⟩
  · apply BitVec.eq_of_toNat_eq
    change (255*(flags n).toNat)%4294967296 = _
    rw [← scaled, Nat.mod_eq_of_lt (selectMask n).isLt]
  · apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_sub, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
    have := (selectMask n).isLt
    omega
  · rw [amd, byte_pack, byte_and, splat, byte_pack, mask_lane]
    rw [show byte (n >>> 1) i &&& (4:Byte) = (byte n i >>> 1) &&& (4:Byte) from
      masked_shift n _ 1 4 (by intro j hj h; rw [show j = 7 by omega]; rfl)]
    exact (by decide +kernel : ∀ k : Fin 256, amdLane 0xffffffff 0 ((BitVec.ofFin k >>> 1) &&& 4) =
      maskByte ((BitVec.ofFin k : Byte).setWidth 4)) (byte n i).toFin

/-- Bitwise BFI and LOP3 with truth table 0xca both implement this mux. -/
def blend (mask hi lo : Word) := lo ^^^ (mask &&& (hi ^^^ lo))

private theorem blend_lane (mask hi lo : Word) (i : Fin 4) (q : Code)
    (h : byte mask i = maskByte q) :
    byte (blend mask hi lo) i = byte (if q.toNat < 8 then lo else hi) i := by
  simp only [blend, byte_xor, byte_and, h, maskByte]
  split
  · simp
  · ext j hj
    have one : (255 : Byte)[j] = true := by
      exact BitVec.getElem_allOnes j hj
    simp only [BitVec.getElem_xor, BitVec.getElem_and, one, Bool.true_and]
    cases (byte lo i)[j] <;> cases (byte hi i)[j] <;> rfl

/-- Arithmetic and permute opcodes counted within an AMD register body. -/
inductive Opcode where
  | andOp | shr | perm | bfi | orOp | andOr | lutRead
  deriving DecidableEq
/-- Resident AMD selector schedules. -/
inductive AmdProgram where
  | selector8 | identity | fused
  deriving DecidableEq

/-- Scheduled core instructions per byte-spaced quartet. -/
def amdQuartet : AmdProgram → List Opcode
  | .selector8 => [.andOp,.perm,.perm,.andOp,.perm,.bfi]
  | .identity => [.andOp,.perm,.perm,.shr,.andOp,.orOp,.perm]
  | .fused => [.andOp,.perm,.perm,.shr,.andOr,.perm]

/-- Decode four raw words, shifting once for each upper plane. -/
def amdTrace (p : AmdProgram) := (List.replicate 4 (amdQuartet p ++ [.shr] ++ amdQuartet p)).flatten

/-- AMD register decoder with a selector-eight mask and a bitwise select. -/
def amdBFI (t : Table) (n : Word) := blend (selectMask n) (amdHalf t n true) (amdHalf t n false)

/-- With resident table operands, all accesses are register selections. Both raw planes
allow arbitrary unrelated bits above the selected nibble. -/
theorem amd_selector8_bfi_exact (t : Table) (w : Word) (h : Fin 2) :
    amdBFI t (w >>> (4*h.val)) = plane t w h ∧ (amdQuartet .selector8).count .lutRead = 0 := by
  refine ⟨?_, rfl⟩
  apply word_ext
  intro i
  rw [amdBFI, blend_lane _ _ _ _ _ (mask_lane ..), halves_select, plane, byte_pack]
  apply congrArg t
  apply congrArg BitVec.toFin
  ext j hj
  simp [spaced, byte, nib, show j < 8 by omega]
  congr 1
  omega

/-- Mask off the sign-replication request before an ordinary table-half lookup. -/
def ptxHalf (t : Table) (s : BitVec 16) (h : Bool) :=
  ptx (tableWords t (if h then 2 else 0)) (tableWords t (if h then 3 else 1)) (s &&& 0x7777)

private theorem pick_table (t : Table) (q : Code) (h : Bool) :
    pick (tableWords t (if h then 2 else 0)) (tableWords t (if h then 3 else 1)) q.toNat =
      t ⟨(if h then 8 else 0) + q.toNat%8, by cases h <;> dsimp <;> omega⟩ := by
  unfold pick
  split <;> rw [tableWords, byte_pack] <;> congr 1 <;> apply Fin.ext <;> cases h <;> dsimp <;> omega

private theorem ptx_half_lane (t : Table) (s : BitVec 16) (h : Bool) (i : Fin 4) :
    byte (ptxHalf t s h) i = t ⟨(if h then 8 else 0) + (nib s i).toNat%8,
      by cases h <;> dsimp <;> omega⟩ := by
  rw [ptxHalf, ptx, byte_pack, nib_and, show nib (0x7777 : BitVec 16) i = 7 by fin_cases i <;> rfl,
    ptx_masked, pick_table]

/-- PTX lane identity with a four-byte offset for upper-half codes. -/
def ptxIdentitySel (s : BitVec 16) := 0x3210 ||| ((s >>> 1) &&& (0x4444 : BitVec 16))
/-- Two generic half lookups and a copy-only PRMT mux. -/
def ptxIdentity (t : Table) (s : BitVec 16) :=
  ptx (ptxHalf t s false) (ptxHalf t s true) (ptxIdentitySel s)
/-- Generate four mask bytes from constant words and the shifted selector. -/
def ptxMask (s : BitVec 16) := ptx 0 0xffffffff (s >>> 1)
/-- Combine the two PTX half lookups with a LOP3 mux. -/
def ptxBlend (t : Table) (s : BitVec 16) := blend (ptxMask s) (ptxHalf t s true) (ptxHalf t s false)

private theorem shifted_nib (s : BitVec 16) (i : Fin 4) :
    (nib (s >>> 1) i).toNat%8 = (nib s i).toNat/2 := by
  simp only [nib, field_nat, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  fin_cases i <;> norm_num <;> omega

private theorem ptx_mask_lane (s : BitVec 16) (i : Fin 4) :
    byte (ptxMask s) i = maskByte (nib s i) := by
  rw [ptxMask, ptx, byte_pack]
  exact (by decide +kernel : ∀ a b : Fin 16, a.val%8 = b.val/2 →
    ptxLane 0 0xffffffff (BitVec.ofFin a) = maskByte (BitVec.ofFin b))
    _ _ (shifted_nib s i)

private theorem ptx_identity_sel (s : BitVec 16) (i : Fin 4) :
    (nib (ptxIdentitySel s) i).toNat = i.val + (if (nib s i).toNat < 8 then 0 else 4) := by
  change ((0x3210 ||| ((s >>> 1) &&& (0x4444 : BitVec 16))).extractLsb' _ 4).toNat = _
  rw [BitVec.extractLsb'_or, BitVec.extractLsb'_and]
  exact (by decide +kernel : ∀ (j : Fin 4) (a b : Fin 16), a.val%8 = b.val/2 →
    (nib (0x3210 : BitVec 16) j ||| (BitVec.ofFin a &&& nib (0x4444 : BitVec 16) j)).toNat =
    j.val + (if b.val < 8 then 0 else 4)) i _ _ (shifted_nib s i)

/-- Both generic PRMT decoders implement arbitrary tables, including an unmasked mask PRMT. -/
theorem ptx_register_lut_exact (t : Table) (s : BitVec 16) :
    ptxIdentity t s = adjacent t s ∧ ptxBlend t s = adjacent t s := by
  have select (i : Fin 4) :
      byte (if (nib s i).toNat < 8 then ptxHalf t s false else ptxHalf t s true) i =
        byte (adjacent t s) i := by
    rw [adjacent, byte_pack]
    have := (nib s i).isLt
    split <;> rw [ptx_half_lane] <;> congr 1 <;> apply Fin.ext <;> dsimp <;> omega
  constructor <;> apply word_ext <;> intro i
  · rw [← select, ptxIdentity, ptx, byte_pack, ptxLane, ptx_identity_sel, pick]
    split_ifs <;> first | rfl | (congr 1; apply Fin.ext; dsimp; omega) | omega
  · rw [ptxBlend, blend_lane _ _ _ _ _ (ptx_mask_lane ..), select]

/-- A straight-line binary PERM circuit. A binding introduces a reusable register at
`none` and retains every older register at `some`. Selectors depend only on the query. -/
inductive Circuit : Type → Type 1 where
  | output {V : Type} (reg : V) : Circuit V
  | bind {V : Type} (a b : V) (selector : Word) (rest : Circuit (Option V)) : Circuit V

/-- Evaluate a straight-line circuit on the supplied register contents. -/
def Circuit.run {V : Type} (p : Circuit V) (regs : V → Word) : Word :=
  match p with
  | .output v => regs v
  | .bind a b s rest => rest.run (Option.elim' (amd (regs a) (regs b) s) regs)

/-- Count data-producing PERM instructions, allowing fan-out. -/
def Circuit.size {V : Type} : Circuit V → ℕ
  | .output _ => 0
  | .bind _ _ _ rest => rest.size + 1

private noncomputable def support {V : Type} (p : Circuit V) : Finset V := by
  classical
  exact match p with
  | .output v => {v}
  | .bind a b _ rest =>
    if none ∈ support rest then insert a (insert b (support rest).eraseNone) else (support rest).eraseNone

private theorem support_size {V : Type} (p : Circuit V) : (support p).card ≤ p.size + 1 := by
  classical
  induction p with
  | output => simp [support, Circuit.size]
  | bind a b s rest ih =>
    simp only [support, Circuit.size]
    split
    next h =>
      have := card_insert_le a (insert b (support rest).eraseNone)
      have := card_insert_le b (support rest).eraseNone
      rw [card_eraseNone_of_mem h] at this
      omega
    next => exact (card_eraseNone_le _).trans (by omega)

private theorem run_congr {V : Type} (p : Circuit V) (x y : V → Word)
    (h : ∀ v ∈ support p, x v = y v) : p.run x = p.run y := by
  classical
  induction p with
  | output v => exact h v (by simp [support])
  | bind a b s rest ih =>
    apply ih
    intro v hv
    cases v with
    | none => simp [Option.elim', h a (by simp [support, hv]), h b (by simp [support, hv])]
    | some v =>
      apply h
      simp only [support]
      split <;> simp [mem_eraseNone, hv]

/-- The three-gate circuit with table-independent selectors for one query. -/
def identityCircuit (n : Word) : Circuit (Fin 4) :=
  .bind 1 0 (n &&& splat 7) <|
    .bind (some 3) (some 2) (n &&& splat 7) <|
      .bind none (some none) (identitySel n) (.output none)

/-- A shared binary register circuit can reach at most one more original word than its
gate count. The query with codes 0, 4, 8 and 12 observes every original word. -/
theorem three_data_permutes_minimal :
    (∀ p : Circuit (Fin 4), (∀ w : Bank, p.run w = pack fun i => byte (w i) 0) → 3 ≤ p.size) ∧
    ∀ n, (identityCircuit n).size = 3 ∧
      ∀ t, (identityCircuit n).run (tableWords t) = reference t (spaced n) := by
  constructor
  · intro p correct
    have full : support p = univ := eq_univ_iff_forall.mpr fun i => by
      by_contra absent
      let x : Bank := fun _ => 0
      let y : Bank := fun j => if j = i then 1 else 0
      have eqn := run_congr p x y (fun j hj => by
        have ne : j ≠ i := fun eq => absent (eq ▸ hj)
        simp [x, y, ne])
      rw [correct, correct] at eqn
      have byteEq := congrArg (fun w => byte w i) eqn
      simp only [byte_pack, x, y, ite_true] at byteEq
      exact (by decide : byte 0 0 ≠ byte 1 0) byteEq
    have := support_size p
    rw [full, card_univ, Fintype.card_fin] at this
    omega
  · exact fun n => ⟨rfl, fun t => (amd_identity_mux_exact t n).1⟩

/-! ## Guarded byte arithmetic and doubled E2M1 -/

private theorem word_digits (w : Word) : w.toNat = digits (fun i => (byte w i).toNat) := by
  conv_lhs => rw [← pack_byte w, pack_nat]

private theorem add_bytes (a b : Word) (h : ∀ i, (byte a i).toNat + (byte b i).toNat < 256)
    (i : Fin 4) : byte (a+b) i = byte a i + byte b i := by
  have eqn : a+b = pack (fun j => byte a j + byte b j) := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_add, word_digits a, word_digits b, pack_nat]
    have eqd : digits (fun i => (byte a i).toNat) + digits (fun i => (byte b i).toNat) =
        digits (fun i => (byte a i + byte b i).toNat) := by
      simp only [digits, BitVec.toNat_add_of_lt (h _)]
      ring
    rw [eqd, ← pack_nat, Nat.mod_eq_of_lt (pack _).isLt]
  rw [eqn, byte_pack]

private theorem sub_bytes (a b : Word) (h : ∀ i, (byte b i).toNat ≤ (byte a i).toNat)
    (i : Fin 4) : byte (a-b) i = byte a i - byte b i := by
  let d := pack fun j => byte a j - byte b j
  have hd (j : Fin 4) : (byte d j).toNat = (byte a j).toNat - (byte b j).toNat := by
    rw [show byte d j = _ from byte_pack _ j, BitVec.toNat_sub_of_le (h j)]
  have eqn : d + b = a := by
    apply word_ext
    intro j
    rw [add_bytes d b (fun k => by have := (byte a k).isLt; rw [hd]; have := h k; omega)]
    change byte (pack _) j + _ = _
    rw [byte_pack, BitVec.sub_add_cancel]
  have : a-b = d := by rw [← eqn, BitVec.add_sub_cancel]
  rw [this, byte_pack]

/-- Compute four signed differences using a per-byte bias of 128. -/
def guarded (p n : Word) := (splat 128 + p - n) ^^^ splat 128

private theorem guarded_lane (p n : Word) (hp : ∀ i, (byte p i).toNat < 128)
    (hn : ∀ i, (byte n i).toNat < 128) (i : Fin 4) :
    byte (guarded p n) i = ((128 + byte p i - byte n i) ^^^ 128) := by
  have sum (j : Fin 4) : byte (splat 128+p) j = 128 + byte p j := by
    rw [add_bytes, splat, byte_pack]
    intro k
    rw [splat, byte_pack]
    change 128 + _ < 256
    have := hp k
    omega
  rw [guarded, byte_xor, sub_bytes, sum, splat, byte_pack]
  intro k
  rw [sum, BitVec.toNat_add]
  change _ ≤ (128 + _)%256
  have := hp k
  have := hn k
  omega

/-- Use opposite sign-replication gates on two magnitude lookups. -/
def gated (mag : Table) (lowNeg : Bool) (s : BitVec 16) : Word :=
  let w := tableWords mag
  let u := ptx (w 0) (w 1) s
  let v := ptx (w 2) (w 3) (s ^^^ 0x8888)
  if lowNeg then guarded v u else guarded u v

/-- Apply the prescribed sign of each table half to its magnitudes. -/
def withSign (mag : Table) (lowNeg : Bool) : Table := fun j =>
  if (decide (j.val < 8)) == lowNeg then -mag j else mag j

/-- Absolute values of the IQ4_NL and IQ4_XS table entries. -/
def iqMagnitude : Table := unpackTable ![0x4153687f, 0x0a162331, 0x26190d01, 0x71594535]
/-- Doubled E2M1 magnitudes, repeated in the upper half. -/
def mxMagnitude : Table := unpackTable ![0x03020100, 0x0c080604, 0x03020100, 0x0c080604]
/-- Literal signed IQ4_NL and IQ4_XS table words. -/
def iqTable : Table := unpackTable ![0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535]
/-- Literal signed MXFP4 table words in doubled E2M1 units. -/
def mxTable : Table := unpackTable ![0x03020100, 0x0c080604, 0xfdfeff00, 0xf4f8fafc]

private theorem gated_halves (mag : Table) (hm : ∀ j, (mag j).toNat < 128)
    (s : BitVec 16) (i : Fin 4) :
    byte (ptx (tableWords mag 0) (tableWords mag 1) s) i =
        (if (nib s i).toNat < 8 then mag (nib s i).toFin else 0) ∧
    byte (ptx (tableWords mag 2) (tableWords mag 3) (s ^^^ 0x8888)) i =
        (if (nib s i).toNat < 8 then 0 else mag (nib s i).toFin) := by
  simp only [ptx, byte_pack, ptxLane]
  have toggle : nib (s ^^^ 0x8888) i = nib s i ^^^ 8 := by
    unfold nib
    rw [BitVec.extractLsb'_xor]
    congr 1
    fin_cases i <;> rfl
  rw [toggle]
  generalize nib s i = q
  have hlo := pick_table mag q false
  have hhi := pick_table mag (q ^^^ 8) true
  change pick (tableWords mag 0) (tableWords mag 1) q.toNat =
    mag ⟨0+q.toNat%8, by omega⟩ at hlo
  change pick (tableWords mag 2) (tableWords mag 3) (q ^^^ 8).toNat =
    mag ⟨8+(q ^^^ 8).toNat%8, by omega⟩ at hhi
  rw [hlo, hhi]
  obtain ⟨j⟩ := q
  fin_cases j <;> dsimp [signByte] <;> simp [hm]
  rfl

private theorem gated_exact (mag : Table) (hm : ∀ j, (mag j).toNat < 128)
    (lowNeg : Bool) (s : BitVec 16) : gated mag lowNeg s = adjacent (withSign mag lowNeg) s := by
  let u := ptx (tableWords mag 0) (tableWords mag 1) s
  let v := ptx (tableWords mag 2) (tableWords mag 3) (s ^^^ 0x8888)
  have hu (i : Fin 4) : (byte u i).toNat < 128 := by
    rw [(gated_halves mag hm s i).1]; split <;> first | exact hm _ | decide
  have hv (i : Fin 4) : (byte v i).toNat < 128 := by
    rw [(gated_halves mag hm s i).2]; split <;> first | exact hm _ | decide
  apply word_ext
  intro i
  have pos (x : Byte) : ((128+x-0) ^^^ 128) = x :=
    (by decide +kernel : ∀ k : Fin 256, (128 + (BitVec.ofFin k : Byte) - 0) ^^^ 128 = BitVec.ofFin k) _
  have neg (x : Byte) : ((128+0-x) ^^^ 128) = -x :=
    (by decide +kernel : ∀ k : Fin 256, (128 + 0 - (BitVec.ofFin k : Byte)) ^^^ 128 = -BitVec.ofFin k) _
  cases lowNeg <;> first | change byte (guarded u v) i = _ | change byte (guarded v u) i = _
  all_goals
    rw [guarded_lane _ _ (by assumption) (by assumption), adjacent, byte_pack,
      (gated_halves mag hm s i).1, (gated_halves mag hm s i).2]
    unfold withSign
    change _ = if (decide ((nib s i).toNat < 8) == _) then _ else _
    by_cases h : (nib s i).toNat < 8 <;> simp only [h, ↓reduceIte] <;> first | apply pos | apply neg

/-- Opposite-signed halves with seven-bit magnitudes allow two sign-gated PRMTs.
The biased difference is a byte in every lane, including for both zero codes. -/
theorem ptx_sign_gated_halves_exact (mag : Table) (hm : ∀ j, (mag j).toNat < 128)
    (lowNeg : Bool) (s : BitVec 16) :
    gated mag lowNeg s = adjacent (withSign mag lowNeg) s ∧
    gated iqMagnitude true s = adjacent iqTable s ∧ gated mxMagnitude false s = adjacent mxTable s ∧
    ∀ p n : Fin 128, 0 ≤ 128 + (p.val : ℤ) - n.val ∧ 128 + (p.val : ℤ) - n.val < 256 := by
  refine ⟨gated_exact mag hm lowNeg s, ?_, ?_, fun p n => by omega⟩
  · rw [gated_exact iqMagnitude (by decide +kernel)]
    exact congrArg (fun t => adjacent t s) (funext (by decide +kernel))
  · rw [gated_exact mxMagnitude (by decide +kernel)]
    exact congrArg (fun t => adjacent t s) (funext (by decide +kernel))

/-- Doubled E2M1 magnitude indexed by the three magnitude bits. -/
def magnitude (k : Fin 8) : ℕ := ![0,1,2,3,4,6,8,12] k
/-- Low two magnitude bits when bit two is set, zero otherwise. -/
def correctionInput (k : Fin 8) := if 4 ≤ k.val then k.val%4 else 0

/-- The scalar SWAR polynomial and the independent E2M1 exponent/fraction definition. -/
theorem e2m1_doubled_magnitude (k : Fin 8) :
    magnitude k = k.val + correctionInput k + (if correctionInput k = 3 then 2 else 0) ∧
    magnitude k = (if k.val/2 = 0 then k.val%2 else (2+k.val%2)*2^(k.val/2-1)) := by
  fin_cases k <;> decide +kernel

/-- Gate two low bits in each byte by subtracting shifted bit-two masks. -/
def swarT (n : Word) : Word :=
  let b := n &&& splat 4
  (n &&& splat 3) &&& (b - (b >>> 2))

/-- Four doubled E2M1 magnitudes using packed integer arithmetic. -/
def swarMag (n : Word) : Word :=
  let t := swarT n
  (n &&& splat 7) + t + ((t <<< 1) &&& t &&& splat 2)

/-- Apply four independent signs to the SWAR magnitude word. -/
def swarSigned (n : Word) := blend (255*flags n) (guarded 0 (swarMag n)) (swarMag n)
/-- Extract the lower three bits as an E2M1 magnitude index. -/
def magIndex (x : Byte) : Fin 8 := ⟨x.toNat%8, by omega⟩

private theorem b_shift (n : Word) (i : Fin 4) :
    byte ((n &&& splat 4) >>> 2) i = (byte n i &&& 4) >>> 2 := by
  have div4 (x : Byte) : (x &&& 4).toNat = 4*((x &&& 4) >>> 2).toNat :=
    (by decide +kernel : ∀ k : Fin 256, ((BitVec.ofFin k : Byte) &&& 4).toNat =
      4*(((BitVec.ofFin k : Byte) &&& 4) >>> 2).toNat) _
  have eqn : (n &&& splat 4) >>> 2 = pack (fun j => (byte n j &&& 4) >>> 2) := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, word_digits, pack_nat]
    simp only [digits, byte_and, splat, byte_pack]
    rw [div4 (byte n 0), div4 (byte n 1), div4 (byte n 2), div4 (byte n 3)]
    omega
  rw [eqn, byte_pack]

private theorem t_lane (n : Word) (i : Fin 4) :
    byte (swarT n) i = BitVec.ofNat 8 (correctionInput (magIndex (byte n i))) := by
  unfold swarT
  rw [byte_and, sub_bytes, b_shift, byte_and, byte_and]
  · simp only [splat, byte_pack]
    exact (by decide +kernel : ∀ k : Fin 256, let x : Byte := BitVec.ofFin k
      (x &&& 3) &&& ((x &&& 4) - ((x &&& 4) >>> 2)) =
        BitVec.ofNat 8 (correctionInput (magIndex x))) _
  · intro j
    rw [b_shift, byte_and, splat, byte_pack]
    exact (by decide +kernel : ∀ k : Fin 256, let b := (BitVec.ofFin k : Byte) &&& 4
      (b >>> 2).toNat ≤ b.toNat) _

private theorem mag_lane (n : Word) (i : Fin 4) :
    let t := swarT n
    byte ((t <<< 1) &&& t &&& splat 2) i = (if byte t i = 3 then 2 else 0) ∧
      byte (swarMag n) i = BitVec.ofNat 8 (magnitude (magIndex (byte n i))) := by
  dsimp only
  let t := swarT n
  have tb (j : Fin 4) : (byte t j).toNat ≤ 3 := by
    rw [t_lane]
    exact (by decide +kernel : ∀ k : Fin 8, (BitVec.ofNat 8 (correctionInput k)).toNat ≤ 3) _
  have sh : t <<< 1 = t+t := by
    apply BitVec.eq_of_toNat_eq
    simp [Nat.shiftLeft_eq, mul_two]
  have twice (j : Fin 4) : byte (t <<< 1) j = byte t j + byte t j := by
    rw [sh, add_bytes _ _ (fun k => by have := tb k; omega)]
  have kb (j : Fin 4) : (byte (n &&& splat 7) j).toNat ≤ 7 := by
    rw [byte_and, splat, byte_pack]
    exact (by decide +kernel : ∀ k : Fin 256, ((BitVec.ofFin k : Byte) &&& 7).toNat ≤ 7) _
  have firstAdd (j : Fin 4) := add_bytes (n &&& splat 7) t (fun k => by
    have := tb k; have := kb k; omega) j
  have cb (j : Fin 4) : (byte ((t <<< 1) &&& t &&& splat 2) j).toNat ≤ 2 := by
    rw [byte_and, splat, byte_pack]
    exact (by decide +kernel : ∀ k : Fin 256, ((BitVec.ofFin k : Byte) &&& 2).toNat ≤ 2) _
  constructor
  · change byte ((t <<< 1) &&& t &&& splat 2) i = (if byte t i = 3 then 2 else 0)
    simp only [byte_and, twice, splat, byte_pack]
    exact (by decide +kernel : ∀ j : Fin 256, let x : Byte := BitVec.ofFin j
      x.toNat ≤ 3 → ((x+x) &&& x &&& 2) = (if x = 3 then 2 else 0)) (byte t i).toFin (tb i)
  change byte (((n &&& splat 7)+t) + ((t <<< 1) &&& t &&& splat 2)) i = _
  rw [add_bytes _ _ (fun k => by
    rw [firstAdd, BitVec.toNat_add]; have := kb k; have := tb k; have := cb k; omega), firstAdd]
  simp only [byte_and, twice, splat, byte_pack]
  simp only [t, t_lane]
  exact (by decide +kernel : ∀ j : Fin 256, let x : Byte := BitVec.ofFin j
    let u := BitVec.ofNat 8 (correctionInput (magIndex x))
    (x &&& 7) + u + ((u+u) &&& u &&& 2) = BitVec.ofNat 8 (magnitude (magIndex x))) (byte n i).toFin

private theorem neg_lane (a : Word) (ha : ∀ i, (byte a i).toNat < 128) (i : Fin 4) :
    byte (guarded 0 a) i = -byte a i := by
  rw [guarded_lane _ _ (fun j => by fin_cases j <;> decide) ha]
  rw [show byte 0 i = 0 by fin_cases i <;> rfl]
  exact (by decide +kernel : ∀ k : Fin 256, ((128 + 0 - (BitVec.ofFin k : Byte)) ^^^ 128) =
    -BitVec.ofFin k) _

/-- Every intermediate polynomial digit fits its byte. The sign step preserves both MX zeros. -/
theorem swar_e2m1_four_exact (n : Word) :
    (∀ i, let k := magIndex (byte n i)
      (byte (swarT n) i).toNat ≤ 3 ∧ magnitude k ≤ 12 ∧
      (let t := swarT n
       byte ((t <<< 1) &&& t &&& splat 2) i = (if byte t i = 3 then 2 else 0)) ∧
      byte (swarMag n) i = BitVec.ofNat 8 (magnitude k)) ∧
    swarSigned n = reference mxTable (spaced n) := by
  refine ⟨fun i => ⟨?_, (by decide +kernel : ∀ k, magnitude k ≤ 12) _, mag_lane ..⟩, ?_⟩
  · rw [t_lane]
    exact (by decide +kernel : ∀ k, (BitVec.ofNat 8 (correctionInput k)).toNat ≤ 3) _
  · apply word_ext
    intro i
    rw [swarSigned, (bit3_mask_four_ways n).1, blend_lane _ _ _ _ _ (mask_lane ..),
      reference, byte_pack]
    have bound (j : Fin 4) : (byte (swarMag n) j).toNat < 128 := by
      rw [(mag_lane n j).2]; exact (by decide +kernel : ∀ k, (BitVec.ofNat 8 (magnitude k)).toNat < 128) _
    split <;> first | rw [neg_lane _ bound, (mag_lane n i).2] | rw [(mag_lane n i).2]
    all_goals
      revert ‹_›
      unfold spaced
      generalize byte n i = x
      obtain ⟨j⟩ := x
      revert j
      decide +kernel

/-- AMD MXFP4 decoder using only the two low-half words. -/
def mxTwo (n : Word) := let m := amdHalf mxTable n false; identityMux m (guarded 0 m) n

/-- The negated upper half includes negative zero's integer zero. Both target programs
can reuse the two low magnitude words for the whole table. -/
theorem mxfp4_two_word_exact (n : Word) (s : BitVec 16) :
    (∀ k : Fin 8, mxTable ⟨8+k.val, by omega⟩ = -mxTable ⟨k.val, by omega⟩) ∧
    mxTwo n = amdIdentity mxTable n ∧
    tableWords mxMagnitude 0 = tableWords mxMagnitude 2 ∧
    tableWords mxMagnitude 1 = tableWords mxMagnitude 3 ∧ gated mxMagnitude false s = adjacent mxTable s := by
  refine ⟨by decide +kernel, ?_, rfl, rfl, (ptx_sign_gated_halves_exact mxMagnitude
    (by decide +kernel) false s).2.2.1⟩
  rw [(amd_identity_mux_exact ..).1]
  apply word_ext
  intro i
  change byte (identityMux _ _ n) i = _
  rw [mux_lane, reference, byte_pack]
  have bound (j : Fin 4) : (byte (amdHalf mxTable n false) j).toNat < 128 := by
    rw [half_lane]
    simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
    have small (k : Fin 8) : (mxTable ⟨k.val, k.isLt.trans (by decide)⟩).toNat < 128 := by
      fin_cases k <;> decide
    exact small ⟨(byte n j).toNat%8, by omega⟩
  have values : ∀ j : Fin 256, let x : Byte := BitVec.ofFin j
      let m := mxTable ⟨j.val%8, by omega⟩
      (if (x.setWidth 4).toNat < 8 then m else -m) = mxTable (x.setWidth 4).toFin := by
    decide +kernel
  have value := values (byte n i).toFin
  change (if (spaced n i).toNat < 8 then mxTable ⟨(byte n i).toNat%8, by omega⟩
    else -mxTable ⟨(byte n i).toNat%8, by omega⟩) = mxTable (spaced n i).toFin at value
  split
  next h =>
    rw [half_lane]
    simpa only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add, ite_eq_left h] using value
  next h =>
    rw [neg_lane _ bound, half_lane]
    simpa only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add, ite_eq_right h] using value

/-! ## Scale metadata and format preparation -/

/-- Join two bits of scales_h to the selected nibble of scales_l. -/
def xsField (lo : Fin 4 → Byte) (hi : BitVec 16) (j : Fin 8) : BitVec 6 :=
  (hi.extractLsb' (2*j.val) 2) ++ ((lo ⟨j.val/2, by omega⟩).extractLsb' (4*(j.val%2)) 4)

/-- The ten reserved bits of a plain XS coefficient word must all be clear. -/
def xsValid (raw : BitVec 16) := raw.toNat/64 = 0

/-- A readable little-endian window at the addressed byte may contain arbitrary
surrounding bits. The base comes from the phased superblock containing this K32. -/
theorem xs_source_tuple_reconstruct (lo : Fin 4 → Byte) (hi : BitVec 16) (j phase : Fin 8)
    (block super start prefixBits before after : ℕ) (position : phase.val+block = 8*super+j.val)
    (bases : ℕ → BitVec 16) (raw : BitVec 16) :
    let bitAddress := start + 6*block
    let off := bitAddress%8
    let stride := 256^(bitAddress/8)
    let ls := xsField lo hi j
    let stream := prefixBits%stride + stride*(before%2^off + 2^off*(ls.toNat + 64*after))
    let window := BitVec.ofNat 16 (stream/stride)
    (bases ((phase.val+block)/8), (window.extractLsb' off 6).setWidth 16) =
      (bases super, ls.setWidth 16) ∧ (xsValid raw ↔ raw.toNat < 64) := by
  dsimp only
  have stridePos : 0 < 256^((start+6*block)/8) := by positivity
  rw [Nat.add_mul_div_left _ _ stridePos, Nat.div_eq_of_lt (Nat.mod_lt _ stridePos), Nat.zero_add,
    show (phase.val+block)/8 = super by omega]
  constructor
  · congr 2
    apply BitVec.eq_of_toNat_eq
    simp only [field_nat, BitVec.toNat_ofNat]
    have := (xsField lo hi j).isLt
    generalize h : (start+6*block)%8 = o
    have ho : o < 8 := h ▸ Nat.mod_lt _ (by decide)
    interval_cases o <;> norm_num <;> omega
  · unfold xsValid
    omega

/-- Separate sign and magnitude preserve the sign of a zero result. -/
abbrev SignedMag := Bool × ℚ
/-- Stored binary16 exponent field. -/
def halfExponent (d : BitVec 16) := d.toNat/1024%32
/-- Unsigned integer significand including the implicit normal bit. -/
def halfMantissa (d : BitVec 16) :=
  d.toNat%1024 + (if halfExponent d = 0 then 0 else 1024)
/-- Power-of-two exponent of one significand unit, including subnormals. -/
def halfQuantum (d : BitVec 16) : ℤ := (max 1 (halfExponent d) : ℕ) - (25 : ℤ)
/-- Center the six-bit XS coefficient at 32. -/
def xsCoeff (ls : Fin 64) := (ls.val : ℤ)-32
/-- Unsigned rational value of a finite half word. -/
def halfMagnitude (d : BitVec 16) : ℚ := halfMantissa d * (2:ℚ)^halfQuantum d
/-- Exact XS scale product with the sign of IEEE multiplication. -/
def xsProduct (d : BitVec 16) (ls : Fin 64) : SignedMag :=
  (d.msb ^^ decide (xsCoeff ls < 0), halfMagnitude d * (xsCoeff ls).natAbs)

private theorem xs_dyadic (d : BitVec 16) (ls : Fin 64) :
    (xsProduct d ls).2 = ((halfMantissa d * (xsCoeff ls).natAbs : ℕ) : ℚ)*2^halfQuantum d := by
  simp [xsProduct, halfMagnitude]
  ring

/-- RN-even on the normal or subnormal grid. A carry beyond the largest binade
returns infinity, represented here by `none`. -/
def roundMagnitude (frac : ℕ) (emin emax : ℤ) (x : ℚ) : Option ℚ :=
  let step := (2:ℚ)^max (emin-frac) (Int.log 2 x-frac)
  let y := step * nearestEven (x/step)
  if y < (2:ℚ)^(emax+1) then some y else none

/-- Round an unsigned magnitude and restore its sign, including at zero. -/
def roundSigned (frac : ℕ) (emin emax : ℤ) (x : SignedMag) :=
  (roundMagnitude frac emin emax x.2).map fun y => (x.1,y)

private theorem dyadic_binade (u : ℕ) (hu : 0 < u) (q : ℤ) :
    Int.log 2 ((u:ℚ)*2^q) = (u.log2 : ℤ)+q := by
  have hp : (0:ℚ) < u := by exact_mod_cast hu
  have hx : (0:ℚ) < u*2^q := by positivity
  have huLog : Int.log 2 (u:ℚ) = u.log2 := by rw [Int.log_natCast, Nat.log2_eq_log_two]
  have lo := Int.zpow_log_le_self (by decide : 1 < 2) hp
  have hi := Int.lt_zpow_succ_log_self (by decide : 1 < 2) (u:ℚ)
  rw [huLog] at lo hi
  have lower : (u.log2 : ℤ)+q ≤ Int.log 2 ((u:ℚ)*2^q) := by
    apply (Int.zpow_le_iff_le_log (by decide : 1 < 2) hx).1
    change (2:ℚ)^(_+q) ≤ _
    rw [zpow_add₀ (by norm_num : (2:ℚ) ≠ 0)]
    exact mul_le_mul_of_nonneg_right lo (by positivity)
  have upper : Int.log 2 ((u:ℚ)*2^q) < (u.log2 : ℤ)+q+1 := by
    apply (Int.lt_zpow_iff_log_lt (by decide : 1 < 2) hx).1
    change _ < (2:ℚ)^((u.log2:ℤ)+q+1)
    rw [show (u.log2 : ℤ)+q+1 = (u.log2+1:ℤ)+q by ring, zpow_add₀ (by norm_num : (2:ℚ) ≠ 0)]
    exact mul_lt_mul_of_pos_right hi (by positivity)
  omega

private theorem grid_exact (u : ℕ) (q step : ℤ) (h : step ≤ q) :
    (2:ℚ)^step * nearestEven ((u*2^q : ℚ)/2^step) = (u:ℚ)*2^q := by
  let k := (q-step).toNat
  have eqn : q = (k:ℤ)+step := by dsimp [k]; omega
  rw [eqn, zpow_add₀ (by norm_num : (2:ℚ) ≠ 0), zpow_natCast, ← mul_assoc,
    mul_div_cancel_right₀ _ (by positivity)]
  have cast : (u:ℚ)*2^k = ((u*2^k : ℕ) : ℚ) := by push_cast; rfl
  have intGrid (z : ℤ) : nearestEven (z : ℚ) = z := by simp [nearestEven, Rat.floor_intCast]
  have integral (n : ℕ) : nearestEven (n : ℚ) = n := intGrid n
  rw [cast, integral]
  push_cast
  ring

private theorem round_dyadic (u : ℕ) (hu : 0 < u) (q : ℤ) (f : ℕ) (emin emax : ℤ)
    (hp : u.log2 ≤ f) (hq : emin-f ≤ q) (he : (u.log2 : ℤ)+q ≤ emax) :
    roundMagnitude f emin emax ((u:ℚ)*2^q) = some ((u:ℚ)*2^q) := by
  dsimp only [roundMagnitude]
  rw [dyadic_binade u hu, grid_exact u q _ (by omega)]
  apply ite_eq_left
  apply (Int.lt_zpow_iff_log_lt (by decide : 1 < 2) (by positivity)).2
  rw [dyadic_binade u hu]
  omega

/-- Every finite half times a six-bit XS coefficient rounds exactly in binary32.
The sign is the device multiplication sign even when either magnitude is zero. -/
theorem xs_scale_fp32_exact (d : BitVec 16) (hd : halfExponent d < 31) (ls : Fin 64) :
    roundSigned 23 (-126) 127 (xsProduct d ls) = some (xsProduct d ls) ∧
    (xsProduct d ls).1 = (d.msb ^^ decide (xsCoeff ls < 0)) := by
  refine ⟨?_, rfl⟩
  let u := halfMantissa d * (xsCoeff ls).natAbs
  have hu : u < 65536 := by
    have m : halfMantissa d ≤ 2047 := by unfold halfMantissa; split <;> omega
    have c : (xsCoeff ls).natAbs ≤ 32 := by unfold xsCoeff; omega
    exact (Nat.mul_le_mul m c).trans_lt (by decide)
  have mag : (xsProduct d ls).2 = (u:ℚ)*2^halfQuantum d := xs_dyadic d ls
  unfold roundSigned
  rw [mag]
  have rounded : roundMagnitude 23 (-126) 127 ((u:ℚ)*2^halfQuantum d) = some ((u:ℚ)*2^halfQuantum d) := by
    by_cases hz : u = 0
    · rw [hz]; simp only [Nat.cast_zero, zero_mul]; decide +kernel
    · have bits := (Nat.log2_lt hz).mpr (show u < 2^16 from hu)
      apply round_dyadic _ (by omega)
      · omega
      · unfold halfQuantum; omega
      · unfold halfQuantum; omega
  rw [rounded]
  simp [← mag]

/-- Both magnitude fields of every source byte are zero. -/
def zeroBlock (p : Fin 16 → Byte) : Bool := decide (∀ j, p j &&& 0x77 = 0)
/-- Binary16 encoding of the power of two for an in-range MX exponent. -/
def halfBits (e : ℕ) : BitVec 16 :=
  if e < 114 then BitVec.ofNat 16 (2^(e-104)) else BitVec.ofNat 16 ((e-113)*1024)

/-- Prepare a half scale or reject the block. -/
def prepareHalf (e : Byte) (z : Bool) : Option (BitVec 16) :=
  if 104 ≤ e.toNat ∧ e.toNat ≤ 143 then some (halfBits e.toNat) else if z then some 0 else none

/-- Prepare the one-byte native scale or reject the block. -/
def prepareNative (e : Byte) (z : Bool) : Option Byte :=
  if 2 ≤ e.toNat ∧ e.toNat ≤ 252 then some e else if z then some 0 else none

/-- Subtract one from the stored exponent and place it into the BF16 exponent field. -/
def stageNative (b : Byte) : BitVec 16 := BitVec.ofNat 16 ((b.toNat-1)*128)
/-- Widen the staged BF16 power of two into binary32 by bit placement. -/
def widenNative (w : BitVec 16) : Word := w.setWidth 32 <<< 16

/-- In-range half preparation retains its power of two even on an all-zero block. -/
theorem mxfp4_half_prepare_iff (e : Byte) (p : Fin 16 → Byte) :
    let z := zeroBlock p
    let r := 104 ≤ e.toNat ∧ e.toNat ≤ 143
    ((prepareHalf e z).isSome ↔ z ∨ r) ∧
    (r → prepareHalf e z = some (halfBits e.toNat)) ∧
    (¬r → z → prepareHalf e z = some 0) := by
  dsimp only
  unfold prepareHalf
  split <;> cases zeroBlock p <;> simp_all

/-- The one-byte plane stages a BF16 power of two before widening by bit placement. -/
theorem mxfp4_native_prepare_iff (e : Byte) (p : Fin 16 → Byte) :
    let z := zeroBlock p
    let r := 2 ≤ e.toNat ∧ e.toNat ≤ 252
    ((prepareNative e z).isSome ↔ z ∨ r) ∧
    (r → prepareNative e z = some e ∧ (stageNative e).toNat = (e.toNat-1)*128 ∧
      (widenNative (stageNative e)).toNat = (e.toNat-1)*2^23) ∧
    (¬r → z → prepareNative e z = some 0 ∧ widenNative (stageNative 0) = 0) := by
  have bits : ∀ b : Fin 256, let x : Byte := BitVec.ofFin b
      (stageNative x).toNat = (b.val-1)*128 ∧
      (widenNative (stageNative x)).toNat = (b.val-1)*2^23 := by decide +kernel
  dsimp only
  unfold prepareNative
  split <;> cases zeroBlock p <;> simp_all [bits e.toFin]
  rfl

/-! ## K32 consumers and whole-block observations -/

/-- Source formats sharing the nibble decoder interface. -/
inductive Format where
  | iqNL | iqXS | mx
  deriving DecidableEq

/-- Select the IQ or doubled E2M1 value table. -/
def Format.table : Format → Table
  | .iqNL | .iqXS => iqTable
  | .mx => mxTable

/-- Maximum absolute value of a decoded byte. -/
def Format.bound : Format → ℤ
  | .iqNL | .iqXS => 127
  | .mx => 12

/-- Exact signed integer dot on a K32 payload. -/
def dot (a b : Fin 32 → Byte) : ℤ := ∑ i, (a i).toInt * (b i).toInt

/-- The device rounds the scale product, multiplies by the integer dot and adds to the accumulator. -/
def contribution (d : Device) (acc act weight : Word) (z : ℤ) :=
  d.add acc (d.mul (d.mul act weight) (d.integer z))

/-- Substitution and a common reordering preserve the integer dot and the ordered
device contribution, including its rounded scale product and outer addition. -/
theorem k32_contribution_word_congr (f : Format) (q : Fin 32 → Code) (a decoded : Fin 32 → Byte)
    (hexact : ∀ i, decoded i = f.table (q i).toFin) (π : Equiv.Perm (Fin 32))
    (d : Device) (acc act weight : Word) :
    let ref := fun i => f.table (q i).toFin
    let z := dot (a ∘ π) (decoded ∘ π)
    z = dot a ref ∧ contribution d acc act weight z = contribution d acc act weight (dot a ref) ∧
    ∀ J : Finset (Fin 32), |∑ i ∈ J, (a i).toInt*(decoded i).toInt| ≤
      (if f = .mx then 49152 else 520192) := by
  dsimp only
  have eqn : dot (a ∘ π) (decoded ∘ π) = dot a (fun i => f.table (q i).toFin) := by
    simpa only [dot, Function.comp_apply, hexact] using
      Equiv.sum_comp π (fun i => (a i).toInt*(f.table (q i).toFin).toInt)
  refine ⟨eqn, congrArg _ eqn, fun J => ?_⟩
  have bound (i : Fin 32) : |(a i).toInt| ≤ 128 ∧ |(decoded i).toInt| ≤ f.bound := by
    rw [hexact]
    refine ⟨(by decide +kernel : ∀ j : Fin 256, |(BitVec.ofFin j : Byte).toInt| ≤ 128) (a i).toFin, ?_⟩
    have hb : ∀ j : Fin 16, |(f.table j).toInt| ≤ f.bound := by cases f <;> decide +kernel
    exact hb _
  have hb := MoEPrefetchAndExactSuperaccumulators.integer_partial_sum_bound J _ _ _ _ (fun i _ => bound i)
  have card : J.card ≤ 32 := le_trans (card_le_univ J) (by decide)
  cases f <;> dsimp [Format.bound] at hb ⊢ <;> omega

/-- Either sign of an E2M1 zero. -/
def mxZero (q : Code) : Bool := decide (q.toNat%8 = 0)
/-- Both preparation results together with the entire integer payload. -/
def blockObservation (e : Byte) (z : Bool) (payload : List Byte) :=
  (prepareHalf e z, prepareNative e z, payload)

/-- Recomputing the whole-block zero predicate after register decoding preserves both
preparation results, including rejection, and every output byte for any other 28 codes. -/
theorem word_scale_product_equivalence (s : BitVec 16) (e : Byte) (rest : Fin 28 → Code)
    (decode : BitVec 16 → Word) (exactDecode : ∀ q, decode q = adjacent mxTable q) :
    let q := fun i : Fin 4 => nib s i
    let tailCodes := List.ofFn rest
    let src := List.ofFn q ++ tailCodes
    let out := List.ofFn (byte (decode s)) ++ tailCodes.map (fun k => mxTable k.toFin)
    (∀ p : Fin 16 → Byte, zeroBlock p = decide (∀ i, mxZero (nib (p i) 0) ∧ mxZero (nib (p i) 1))) ∧
    blockObservation e (out.all (· == 0)) out =
      blockObservation e (src.all mxZero) (src.map (fun k => mxTable k.toFin)) := by
  dsimp only
  constructor
  · intro p
    have check (b : Byte) : b &&& 0x77 = 0 ↔ mxZero (nib b 0) ∧ mxZero (nib b 1) :=
      (by decide +kernel : ∀ j : Fin 256, let x : Byte := BitVec.ofFin j
        x &&& 0x77 = 0 ↔ mxZero (nib x 0) ∧ mxZero (nib x 1)) b.toFin
    simp only [zeroBlock, check]

  · have eqn (k : Code) : (mxTable k.toFin == 0) = mxZero k :=
      (by decide +kernel : ∀ j : Fin 16, (mxTable j == 0) = mxZero (BitVec.ofFin j)) _
    have lanes : byte (decode s) = fun i : Fin 4 => mxTable (nib s i).toFin :=
      funext fun i => by rw [exactDecode, adjacent, byte_pack]
    let src := List.ofFn (fun i : Fin 4 => nib s i) ++ List.ofFn rest
    let look := fun k : Code => mxTable k.toFin
    have payload : List.ofFn (byte (decode s)) ++ (List.ofFn rest).map look = src.map look := by
      simp only [src, look, lanes, List.map_append, List.map_ofFn, Function.comp_def]
    change blockObservation e ((List.ofFn (byte (decode s)) ++ (List.ofFn rest).map look).all _) _ =
      blockObservation e (src.all mxZero) (src.map look)
    rw [payload, List.all_map]
    exact congrArg (fun z => blockObservation e (src.all z) (src.map look)) (funext eqn)

/-! ## Instruction traces and shape selection -/

/-- Four payload words generate eight quartets. The selector-8 mix is shared by both
AMD targets. On gfx906 the identity count depends on AND-OR fusion. -/
theorem amd_k32_trace_counts :
    let t := amdTrace .selector8
    (t.count .andOp, t.count .shr, t.count .perm, t.count .bfi) = (16,4,24,8) ∧
    t.length = 52 ∧ (amdTrace .identity).length = 60 ∧ (amdTrace .fused).length = 52 := by
  decide +kernel

/-- Programs in the matched NVIDIA sign-gating comparison. -/
inductive NvProgram where
  | identity | iqGated | mxGated
  deriving DecidableEq

/-- Data permutes for eight adjacent quartets and any requested planar rearrangement. -/
def prmtTrace (p : NvProgram) (planar : Bool) :=
  (List.replicate 4 (List.replicate (if p = .identity then 6 else 4) Opcode.perm ++
    (if planar then [.perm,.perm] else []))).flatten

/-- Whole-entry receipts for PTX compiler API 13.0, PTX 7.4, sm_86, -O3.
Each pair counts adjacent-entry instructions through EXIT and the planar increment. -/
def sassReceipt : NvProgram → ℕ × ℕ
  | .identity => (75,8)
  | .iqGated => (72,8)
  | .mxGated => (70,8)

/-- Sum the observed whole-entry charges for the requested output layout. -/
def sassCount (p : NvProgram) (planar : Bool) := [(sassReceipt p).1, if planar then (sassReceipt p).2 else 0].sum

/-- Data PRMT counts and matched whole-entry SASS receipts have distinct boundaries. -/
theorem sm86_layout_trace_counts :
    (∀ p : NvProgram, (prmtTrace p false).count .perm = (if p = .identity then 24 else 16) ∧
      (prmtTrace p true).count .perm = (if p = .identity then 32 else 24)) ∧
    [.identity,.iqGated,.mxGated].map (sassCount · true) = [83,80,78] ∧
    [.identity,.iqGated,.mxGated].map (sassCount · false) = [75,72,70] := by
  exact ⟨fun p => by cases p <;> decide, by decide, by decide⟩

/-- The last equivalence charges the common seven-unit XS surcharge explicitly. -/
theorem roofline_budget_iff (o : ℕ) :
    (52+o < 57 ↔ o ≤ 4) ∧ (52+o < 64 ↔ o ≤ 11) ∧ (52+o+7 < 64 ↔ o ≤ 4) := by omega

/-- Fixed and per-reuse charges use common units, including metadata, slab traffic,
synchronization and occupancy. The second test uses discrete row tiles. -/
theorem reuse_crossover_iff (A B u v : ℚ) (r M T : ℕ) (hT : 0 < T) :
    (B+r*v < A+r*u ↔ B-A < r*(u-v)) ∧
    (A ≤ B → v < u → (B + (MTPTileAndThroughput.passes M T : ℚ)*v <
      A + (MTPTileAndThroughput.passes M T : ℚ)*u ↔ T*⌊(B-A)/(u-v)⌋₊+1 ≤ M)) := by
  constructor
  · constructor <;> intro h <;> linarith
  · intro fixed rate
    rw [← (MI50UnpackAmortizationAndSlab.equal_tile_strict_crossover hT M (sub_nonneg.mpr fixed)).2
      (sub_pos.mpr rate)]
    constructor <;> intro h <;> linarith

/-- Targets of the codebook decoder probes. -/
inductive GPU where
  | gfx906 | gfx1100 | sm86
  deriving DecidableEq
/-- Signed dot and matrix consumers for K32 tiles. -/
inductive Consumer where
  | dot4 | wmma | mma
  deriving DecidableEq
/-- Output order required by the activation or fragment mapping. -/
inductive Layout where
  | planar | adjacent
  deriving DecidableEq
/-- Register decoders and alternatives that stage a lookup table or decoded slab. -/
inductive Method where
  | identity | selector8 | gated | twoWord | algebra | sharedLUT | slab
  deriving DecidableEq

/-- A decoder and consumer with declared resource requirements. -/
structure Candidate where
  /-- Decoder producing the signed weights. -/
  method : Method
  /-- Instruction family consuming those weights. -/
  consumer : Consumer
  /-- Lane order shared by the decoder and consumer. -/
  layout : Layout
  /-- Registers charged on the shape's allocation boundary. -/
  regs : ℕ
  /-- Shared-memory allocation in bytes on the same launch shape. -/
  sharedBytes : ℕ
  deriving DecidableEq

/-- Rows, columns, inner width and instruction multiplicity for a signed K32 result tile. -/
def tile : Consumer → ℕ × ℕ × ℕ × ℕ
  | .dot4 => (1,1,4,8)
  | .wmma => (16,16,16,2)
  | .mma => (16,8,32,1)

/-- Filter by target, value table, tile extent, fragment order and resource budget. -/
def legal (gpu : GPU) (f : Format) (m n regs sharedBytes : ℕ) (layout : Layout)
    (c : Candidate) : Bool :=
  let (rows, cols, _, _) := tile c.consumer
  decide (rows ≤ m ∧ cols ≤ n ∧ c.regs ≤ regs ∧ c.sharedBytes ≤ sharedBytes ∧ c.layout = layout ∧
    (c.consumer = .wmma → gpu = .gfx1100) ∧ (c.consumer = .mma → gpu = .sm86) ∧
    (c.method = .selector8 → gpu ≠ .sm86) ∧ (c.method = .gated → gpu = .sm86) ∧
    (c.method = .twoWord ∨ c.method = .algebra → f = .mx))

/-- Minimize calibrated cost over the legal implementations of this shape. Costs can
depend on output multiplicity, utilization, reuse and fragment layout. -/
theorem shape_dispatch_minimum (gpu : GPU) (f : Format) (m n regs sharedBytes : ℕ) (layout : Layout)
    (pool : Finset Candidate) (cost : Candidate → ℚ) (c : Candidate)
    (hc : c ∈ pool.filter (legal gpu f m n regs sharedBytes layout ·)) :
    let candidates := pool.filter (legal gpu f m n regs sharedBytes layout ·)
    (cost c = candidates.inf' ⟨c,hc⟩ cost ↔ ∀ x ∈ candidates, cost c ≤ cost x) ∧
    [Consumer.dot4,.wmma,.mma].map tile = [(1,1,4,8),(16,16,16,2),(16,8,32,1)] := by
  dsimp only
  refine ⟨⟨fun h x hx => h ▸ inf'_le cost hx, fun h =>
    le_antisymm (le_inf' _ _ h) (inf'_le cost hc)⟩, rfl⟩

/-- IQ4_NL and IQ4_XS share the literal table but violate MX's odd-half symmetry. -/
theorem iq4_odd_shortcut_fails :
    (∀ f : Format, f = .iqNL ∨ f = .iqXS → (f.table 8).toInt = 1 ∧ -(f.table 0).toInt = 127 ∧
      f.table 8 ≠ -f.table 0) ∧
    tableWords iqTable = ![0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535] := by
  refine ⟨fun f h => ?_, funext (by decide +kernel)⟩
  rcases h with rfl | rfl <;> decide

/-- In the quarter-rate multiply model replacing k ordinary operations adds 3k issue
units. Dropping the high byte for a 24-bit multiply loses its mask digit. -/
theorem gfx906_mul_issue_penalty (C k : ℕ) :
    C+4*k = (C+k)+3*k ∧
    (0 < C+k → ((C+4*k : ℕ) : ℚ)/(C+k) = 1+3*k/(C+k)) ∧
    (255*(0x01000000 : Word) = 0xff000000) ∧
    255*((0x01000000 : Word) &&& 0x00ffffff) = 0 := by
  refine ⟨by omega, fun h => ?_, rfl, rfl⟩
  have hn : (0:ℚ) < C+k := by exact_mod_cast h
  push_cast
  field_simp
  ring

/-- Direct scalar provider query, defined only for a participating source lane. -/
def shuffle (providers : Fin 32 → Byte) (active : Finset (Fin 32)) (src : Fin 32) :=
  if src ∈ active then some (providers src) else none

/-- The per-thread trace has 32 participating scalar replies. Changing a different
provider leaves one reply fixed and changes a four-code request. -/
theorem scalar_shuffle_trace_and_scope (active : Finset (Fin 32)) (providers : Fin 32 → Byte)
    (query : Fin 32 → Fin 32) (participates : ∀ i, query i ∈ active) :
    (List.ofFn query).length = 32 ∧
    (∀ i, shuffle providers active (query i) = some (providers (query i))) ∧
    ∀ src : Fin 4, ∃ a b : Fin 4 → Byte, a src = b src ∧ pack a ≠ pack b := by
  refine ⟨List.length_ofFn, fun i => by simp [shuffle, participates], fun src => ?_⟩
  obtain ⟨j, hj⟩ := exists_ne src
  refine ⟨fun _ => 0, fun i => if i = j then 1 else 0, by simp [hj.symm], ?_⟩
  intro eqn
  have := congrArg (fun w => byte w j) eqn
  exact (by decide : (0:Byte) ≠ 1) (by simpa only [byte_pack, ite_true] using this)

/-- The VGPR-only four-to-three wave cliff for four additional live registers. -/
theorem gfx906_four_register_cliff_iff (r : ℕ) (lo : 1 ≤ r) (hi : r ≤ 256) :
    (MI50UnpackAmortizationAndSlab.waves r = 4 ∧ MI50UnpackAmortizationAndSlab.waves (r+4) = 3) ↔
    61 ≤ r ∧ r ≤ 64 := by
  exact (by decide +kernel : ∀ k : Fin 257, 1 ≤ k.val →
    ((MI50UnpackAmortizationAndSlab.waves k.val = 4 ∧ MI50UnpackAmortizationAndSlab.waves (k.val+4) = 3) ↔
      61 ≤ k.val ∧ k.val ≤ 64)) ⟨r,by omega⟩ lo

private theorem odd_grid (u : ℕ) (odd : Odd u) (q k : ℤ) (z : ℤ)
    (eqn : (2:ℚ)^k * z = (u:ℚ)*2^q) : k ≤ q := by
  by_contra! gt
  let n := (k-q-1).toNat
  have exp : k = q+((n:ℤ)+1) := by dsimp [n]; omega
  rw [exp, zpow_add₀ (by norm_num : (2:ℚ) ≠ 0), zpow_add_one₀ (by norm_num : (2:ℚ) ≠ 0),
    zpow_natCast] at eqn
  have eqQ : (2:ℚ)*(2^n*z) = u := by
    apply mul_left_cancel₀ (by positivity : (2:ℚ)^q ≠ 0)
    calc
      _ = ((2:ℚ)^q*(2^n*2))*z := by ring
      _ = _ := eqn.trans (mul_comm ..)
  have eqZ : (2:ℤ)*(2^n*z) = u := by exact_mod_cast eqQ
  obtain ⟨t, ht⟩ := odd
  omega

private theorem half_criterion (u : ℕ) (odd : Odd u) (q : ℤ) :
    roundMagnitude 10 (-14) 15 ((u:ℚ)*2^q) = some ((u:ℚ)*2^q) ↔
    u < 2048 ∧ -24 ≤ q ∧ (u.log2 : ℤ)+q ≤ 15 := by
  have hu : u ≠ 0 := by obtain ⟨a, ha⟩ := odd; omega
  have hx : (0:ℚ) < u*2^q := by have : 0 < u := Nat.pos_of_ne_zero hu; positivity
  have bin := dyadic_binade u (Nat.pos_of_ne_zero hu) q
  constructor
  · dsimp only [roundMagnitude]
    rw [bin]
    split
    next small =>
      intro eqn
      have fixed := Option.some.inj eqn
      have h := odd_grid u odd q _ _ fixed
      rw [fixed] at small
      have hi := (Int.lt_zpow_iff_log_lt (by decide : 1 < 2) hx).1 small
      rw [bin] at hi
      refine ⟨(Nat.log2_lt hu).1 (show u.log2 < 11 by omega), by omega, by omega⟩
    next => simp
  · rintro ⟨small,low,high⟩
    exact round_dyadic _ (Nat.pos_of_ne_zero hu) _ _ _ _
      (by have := (Nat.log2_lt hu).2 (show u < 2^11 from small); omega) low high

/-- The two RN32 multiplies of a single-scale contribution before accumulation.
Keeping the sign separate also distinguishes the two unit probes of signed zero. -/
def scaleProbe (activation weight : SignedMag) (z : ℤ) : Option SignedMag := do
  let p ← roundSigned 23 (-126) 127 (activation.1 ^^ weight.1, activation.2 * weight.2)
  roundSigned 23 (-126) 127 (p.1 ^^ decide (z < 0), p.2 * z.natAbs)

private theorem unit_probe (x : SignedMag) (hx : roundSigned 23 (-126) 127 x = some x) :
    scaleProbe (false,1) x 1 = some x := by
  rcases x with ⟨sign,mag⟩
  simp [scaleProbe, hx]

/-- Probing a prepared scale by a unit activation scale and a unit dot returns its
signed magnitude. For a nonzero product the odd mantissa and its exponent give the
precision, subnormal and overflow tests. Code 8 realizes the unit-dot witness. -/
theorem xs_half_collapse_iff_and_witness (d : BitVec 16) (ls : Fin 64) :
    ((xsProduct d ls).2 ≠ 0 → ∃ (u : ℕ) (q : ℤ), Odd u ∧ (xsProduct d ls).2 = u*(2:ℚ)^q) ∧
    (∀ (u : ℕ) (q : ℤ), Odd u → (xsProduct d ls).2 = u*(2:ℚ)^q →
      (roundSigned 10 (-14) 15 (xsProduct d ls) = some (xsProduct d ls) ↔
        u < 2048 ∧ -24 ≤ q ∧ (u.log2 : ℤ)+q ≤ 15)) ∧
    (∀ sign, roundSigned 10 (-14) 15 (sign,0) = some (sign,0)) ∧
    (∀ x y : SignedMag, roundSigned 23 (-126) 127 x = some x →
      roundSigned 23 (-126) 127 y = some y →
      ((∀ a z, scaleProbe a x z = scaleProbe a y z) ↔ x = y)) ∧
    (xsProduct 0x3c01 35).2 = 3075/1024 ∧
    roundSigned 10 (-14) 15 (xsProduct 0x3c01 35) = some (false,3076/1024) ∧
    rnWord (3075/1024) = 0x40403000 ∧ rnWord (3076/1024) = 0x40404000 ∧
    dot (fun i => if i = 0 then 1 else 0) (fun _ => iqTable 8) = 1 := by
  refine ⟨?_, ?_, ?_, ?_, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, ?_⟩
  · intro nonzero
    rw [xs_dyadic] at nonzero ⊢
    have hn : halfMantissa d * (xsCoeff ls).natAbs ≠ 0 := by
      intro h
      simp [h] at nonzero
    obtain ⟨k,u,odd,eqn⟩ := Nat.exists_eq_two_pow_mul_odd hn
    refine ⟨u, (k:ℤ)+halfQuantum d, odd, ?_⟩
    rw [eqn, zpow_add₀ (by norm_num : (2:ℚ) ≠ 0), zpow_natCast]
    push_cast
    ring
  · intro u q odd repr
    rcases h : xsProduct d ls with ⟨sg,m⟩
    rw [h] at repr
    change m = _ at repr
    subst m
    unfold roundSigned
    simp only [Option.map_eq_some_iff, Prod.mk.injEq, true_and]
    simpa using half_criterion u odd q
  · intro sg
    change (roundMagnitude 10 (-14) 15 0).map _ = _
    rw [show roundMagnitude 10 (-14) 15 0 = some 0 by decide +kernel]
    rfl
  · intro x y hx hy
    refine ⟨fun h => ?_, fun h _ _ => by rw [h]⟩
    exact Option.some.inj ((unit_probe x hx).symm.trans ((h (false,1) 1).trans (unit_probe y hy)))
  · simp [dot, apply_ite BitVec.toInt, show (iqTable 8).toInt = 1 by rfl]

end MLResearch.CodebookNibbleLUTOpt
