/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.MI50UnpackAmortizationAndSlab

/-!
# Bit-exact split-bitplane decoding

The scatter oracle deposits four independent fields in little-endian byte order.
Prepared K32 addresses, signed-byte corrections and the integer inputs to publication
are modeled separately. Issue counts refer to the specified register schedules.
-/

namespace MLResearch.CodebookBitplaneOpt

open Finset

/-- Packed arithmetic wraps at 32 bits. -/
abbrev Word := BitVec 32

/-- Little-endian packing, with lane zero in the least significant byte. -/
def pack (q : Fin 4 → BitVec 8) : Word := q 3 ++ q 2 ++ q 1 ++ q 0

/-- Extract byte `j` from a packed word. -/
def byte (x : Word) (j : ℕ) := x.extractLsb' (8 * j) 8

/-- Zero-extend an isolated source nibble or byte. -/
def input {n : ℕ} (m : Fin n) : Word := BitVec.ofNat 32 m.val

/-- Extract each field by division and deposit it at the requested bit of its byte. -/
def scatter (width bit m : ℕ) : Word :=
  let field := fun j => m / 2 ^ (width * j) % 2 ^ width
  let deposit := fun j => field j * 2 ^ (8 * j + bit)
  BitVec.ofNat 32 (deposit 0 + deposit 1 + deposit 2 + deposit 3)

/-- Direct Q5 scatter into bit four of four bytes. -/
theorem q5_scatter : ∀ m : Fin 16,
    input m * 0x02040810 &&& 0x10101010 = scatter 1 4 m := by decide +kernel

/-- Direct Q3 scatter into bit two of four bytes. -/
theorem q3_scatter : ∀ m : Fin 16,
    input m * 0x00810204 &&& 0x04040404 = scatter 1 2 m := by decide +kernel

/-- Product for the even Q6 lanes. -/
def evenPairs (m : Word) := m * 0x00010010 &&& 0x00300030

/-- Product for the odd Q6 lanes. -/
def oddPairs (m : Word) := m * 0x00400400 &&& 0x30003000

/-- The two-product Q6 decoder accepts both a full byte and the two premasked inputs. -/
theorem q6_two_products : ∀ m : Fin 256,
    let x := input m
    (evenPairs x ||| oddPairs x) = scatter 2 4 m ∧
      (evenPairs (x &&& 0x33) ||| oddPairs (x &&& 0xcc)) = scatter 2 4 m := by
  decide +kernel

/-- Both staged multiply and shift/OR dilation implement the scalar field deposit. -/
theorem q6_staged : ∀ m : Fin 256,
    let x := input m
    let a := x * 0x1001 &&& 0x000f000f
    let d := (x ||| (x <<< 12)) &&& 0x000f000f
    (a * 0x410 &&& 0x30303030) = scatter 2 4 m ∧
      (((d ||| (d <<< 6)) &&& 0x03030303) <<< 4) = scatter 2 4 m := by
  decide +kernel

/-- One product supplies three bytes, while the original input supplies lane two. -/
theorem q6_bypass : ∀ m : Fin 256,
    let x := input m
    let t := x * 0x00401004
    let routed : Word := byte t 3 ++ byte x 0 ++ byte t 0 ++ byte t 1
    routed &&& 0x30303030 = scatter 2 4 m := by decide +kernel

/-- Physical bit offset of bit `b` of logical lane `i` in the prepared K32 packet. -/
def address (w i b : ℕ) : ℕ :=
  if w = 3 then
    if b < 2 then 8 * (4 * (i / 16) + i % 4) + 2 * (i % 16 / 4) + b else 64 + i
  else if b < 4 then 8 * (i % 16) + 4 * (i / 16) + b
  else 128 + (w - 4) * i + b - 4

/-- Logical lane-major bit offset decoded from a physical bit address. -/
def logicalBit (w p : ℕ) : ℕ :=
  if w = 3 then
    if p < 64 then 3 * (16 * (p / 32) + p / 8 % 4 + 4 * (p % 8 / 2)) + p % 2
    else 3 * (p - 64) + 2
  else if p < 128 then w * (p / 8 + 16 * (p % 8 / 4)) + p % 4
  else w * ((p - 128) / (w - 4)) + 4 + (p - 128) % (w - 4)

/-- Each prepared bit is in range and decodes back to its original lane and bit. -/
theorem prepared_layout (w : ℕ) (hw : w = 3 ∨ w = 5 ∨ w = 6) :
    ∀ (i : Fin 32) (b : Fin w),
      address w i b < 32 * w ∧ logicalBit w (address w i b) = w * i + b := by
  rcases hw with rfl | rfl | rfl <;> decide +kernel

/-- Byte selected from the four already-centered Q6 high fields. -/
def tableByte (p : ℕ) := byte 0x1000f0e0 p

/-- The register table centers all four lanes and merging each low nibble gives its signed code. -/
theorem signed_q6_lut :
    (∀ m : Fin 256, (pack fun j => tableByte (m.val / 4 ^ j.val % 4)) =
      (scatter 2 4 m + 0x60606060) ^^^ 0x80808080) ∧
    ∀ (p : Fin 4) (l : Fin 16), (tableByte p ||| BitVec.ofNat 8 l.val).toInt =
      (l.val : ℤ) + 16 * p.val - 32 := by
  exact ⟨by decide +kernel, by decide +kernel⟩

/-- A shifted nibble spread is the union of four disjoint copies, including discarded bits. -/
theorem nibble_no_carry : ∀ (m : Fin 16) (s : Fin 5),
    let x := input m
    x * (0x00204081 <<< s.val) =
      (x <<< s.val) ||| (x <<< (s.val + 7)) ||| (x <<< (s.val + 14)) ||| (x <<< (s.val + 21)) := by
  decide +kernel

/-! ## Independent byte offsets -/

/-- Flipping the sign bit is addition modulo 256. Setting a clear sign bit adds 128. -/
theorem byte_sign_bridge (x : BitVec 8) :
    (x ^^^ 128).toNat = (x.toNat + 128) % 256 ∧
    (x.toNat < 128 → (x ||| 128).toNat = x.toNat + 128) := by
  exact (by decide +kernel : ∀ i : Fin 256, let b : BitVec 8 := BitVec.ofFin i
    (b ^^^ 128).toNat = (b.toNat + 128) % 256 ∧
      (b.toNat < 128 → (b ||| 128).toNat = b.toNat + 128)) x.toFin

/-- Broadcast an unsigned offset with a 32-bit multiply. -/
def broadcast (c : ℕ) : Word := 0x01010101 * BitVec.ofNat 32 c

/-- Integer value of four base-256 digits. -/
private def radix (v : Fin 4 → ℕ) : ℕ :=
  ((v 3 * 256 + v 2) * 256 + v 1) * 256 + v 0

private theorem append_value {n : ℕ} (hi : BitVec n) (lo : BitVec 8) :
    (hi ++ lo).toNat = hi.toNat * 256 + lo.toNat := by
  rw [BitVec.toNat_append, ← Nat.shiftLeft_add_eq_or_of_lt lo.isLt, Nat.shiftLeft_eq]

private theorem pack_value (q : Fin 4 → BitVec 8) : (pack q).toNat = radix (fun j => (q j).toNat) := by
  simp only [pack, append_value, radix]

/-- The four unsigned low codes as independent bytes. -/
def lowBytes (q : Fin 4 → Fin 128) (j : Fin 4) := BitVec.ofNat 8 (q j).val

private def biased (q : Fin 4 → Fin 128) (c : Fin 129) (j : Fin 4) :=
  BitVec.ofNat 8 ((q j).val + 128 - c.val)

/-- Lane-wise modular subtraction, calculated independently in each byte. -/
def offsetBytes (q : Fin 4 → Fin 128) (c : Fin 129) : Word :=
  pack fun j => BitVec.ofInt 8 ((q j).val - (c.val : ℤ))

private theorem low_value (q : Fin 4 → Fin 128) (j : Fin 4) :
    (lowBytes q j).toNat = (q j).val := Nat.mod_eq_of_lt (by have := (q j).isLt; omega)

private theorem biased_value (q : Fin 4 → Fin 128) (c : Fin 129) (j : Fin 4) :
    (biased q c j).toNat = (q j).val + 128 - c.val :=
  Nat.mod_eq_of_lt (by have := (q j).isLt; omega)

private theorem broadcast_value {c : ℕ} (hc : c ≤ 128) :
    (broadcast c).toNat = 0x01010101 * c := by
  change (0x01010101 * (c % 2^32)) % 2^32 = _
  omega

private theorem guard_value (q : Fin 4 → Fin 128) :
    (pack (lowBytes q) ||| 0x80808080).toNat = radix (fun j => (q j).val + 128) := by
  change (pack (lowBytes q) ||| pack (fun _ => 128)).toNat = _
  have digits (j : Fin 4) : (lowBytes q j ||| 128).toNat = (q j).val + 128 := by
    rw [(byte_sign_bridge _).2 (by rw [low_value]; exact (q j).isLt), low_value]
  unfold pack
  rw [BitVec.or_append, BitVec.or_append, BitVec.or_append]
  simp only [append_value, digits, radix]

private theorem flip_biased (q : Fin 4 → Fin 128) (c : Fin 129) :
    pack (biased q c) ^^^ 0x80808080 = offsetBytes q c := by
  have digit (j : Fin 4) :
      biased q c j ^^^ 128 = BitVec.ofInt 8 ((q j).val - (c.val : ℤ)) := by
    apply BitVec.eq_of_toNat_eq
    rw [(byte_sign_bridge _).1, biased_value, BitVec.toNat_ofInt]
    have := c.isLt
    omega
  change (pack (biased q c) ^^^ pack (fun _ => 128)) = _
  unfold offsetBytes pack
  rw [BitVec.xor_append, BitVec.xor_append, BitVec.xor_append]
  simp only [digit]

/-- A guard in each lane prevents an inter-byte borrow for every offset through 128. -/
theorem guard_offset (q : Fin 4 → Fin 128) (c : Fin 129) :
    ((pack (lowBytes q) ||| 0x80808080) - broadcast c) ^^^ 0x80808080 = offsetBytes q c := by
  rw [← flip_biased]
  apply congrArg (· ^^^ (0x80808080 : Word))
  apply BitVec.eq_of_toNat_eq
  have hc := c.isLt
  have bound := (pack (biased q c)).isLt
  simp only [pack_value, biased_value, radix] at bound
  rw [BitVec.toNat_sub, guard_value, broadcast_value (by omega), pack_value]
  simp only [biased_value, radix]
  omega

/-- Adding a broadcast bias then flipping sign bits centers all four bytes in two word operations. -/
theorem add_offset (q : Fin 4 → Fin 128) (c : Fin 129) :
    (pack (lowBytes q) + broadcast (128 - c.val)) ^^^ 0x80808080 = offsetBytes q c := by
  rw [← flip_biased]
  apply congrArg (· ^^^ (0x80808080 : Word))
  apply BitVec.eq_of_toNat_eq
  have hc := c.isLt
  have bound := (pack (biased q c)).isLt
  simp only [pack_value, biased_value, radix] at bound
  rw [BitVec.toNat_add, broadcast_value (by omega), pack_value, pack_value]
  simp only [low_value, biased_value, radix]
  omega

/-! ## Integer inputs to publication -/

/-- Exact integer dot of one scale group. -/
def dot {n : ℕ} (x a : Fin n → ℤ) := ∑ i, x i * a i

/-- Activation sum consumed by an offset or an additive minimum. -/
def activationSum {n : ℕ} (a : Fin n → ℤ) := ∑ i, a i

/-- Split the dot into its two planes and one integer offset correction. -/
theorem dot_factor {n : ℕ} (l h a : Fin n → ℤ) (s c : ℤ) :
    dot (fun i => l i + s * h i - c) a =
      dot l a + s * dot h a - c * activationSum a := by
  simp only [dot, activationSum, sub_mul, add_mul, sum_sub_distrib, sum_add_distrib,
    mul_assoc, mul_sum]

/-- Q5_0 centers a whole K32 dot with one activation sum. -/
theorem q50_fold (l h a : Fin 32 → ℤ) :
    dot (fun i => l i + 16 * h i - 16) a =
      dot l a + 16 * dot h a - 16 * activationSum a := dot_factor l h a 16 16

/-- Q5_1 and Q5_K pass the factored unsigned dot and the original sum to the minimum correction. -/
theorem q51_q5k_dot (l h a : Fin 32 → ℤ) :
    (dot (fun i => l i + 16 * h i) a, activationSum a) =
      (dot l a + 16 * dot h a, activationSum a) := by
  have eqn := dot_factor l h a 16 0
  simpa using congrArg (fun d => (d, activationSum a)) eqn

/-- Select the contiguous K16 controlled by scale coefficient `j`. -/
def half (x : Fin 32 → ℤ) (j : Fin 2) (k : Fin 16) : ℤ :=
  x ⟨16 * j.val + k.val, by omega⟩

/-- Integer inputs after factoring the planes of one K16. -/
def factoredHalf (l h a : Fin 32 → ℤ) (s c : ℤ) (j : Fin 2) :=
  dot (half l j) (half a j) + s * dot (half h j) (half a j) - c * activationSum (half a j)

/-- Both halves factor independently, with scale/offset pairs (16,32) for Q6 and (4,4) for Q3. -/
theorem dual16_terms (l h a : Fin 32 → ℤ) (s c : ℤ) (j : Fin 2) :
    dot (half (fun i => l i + s * h i - c) j) (half a j) = factoredHalf l h a s c j :=
  dot_factor (half l j) (half h j) (half a j) s c

/-- The deterministic publisher receives exactly the original two integer dots and metadata. -/
theorem canonical_publish {Metadata Result : Type*} (pub : ℤ → ℤ → Metadata → Result)
    (metadata : Metadata) (l h a : Fin 32 → ℤ) (s c : ℤ) :
    let decoded := fun i => l i + s * h i - c
    pub (dot (half decoded 0) (half a 0)) (dot (half decoded 1) (half a 1)) metadata =
      pub (factoredHalf l h a s c 0) (factoredHalf l h a s c 1) metadata := by
  dsimp only
  rw [dual16_terms, dual16_terms]

/-- Every prefix up to 32 signed-byte products fits in the signed word. -/
theorem k32_i32 {n : ℕ} (hn : n ≤ 32) (p : Fin n → ℤ) (hp : ∀ i, |p i| ≤ 128^2) :
    |∑ i, p i| ≤ 524288 ∧ (BitVec.ofInt 32 (∑ i, p i)).toInt = ∑ i, p i := by
  have bound : |∑ i, p i| ≤ 524288 := (abs_sum_le_sum_abs ..).trans (calc
    _ ≤ ∑ _ : Fin n, (128:ℤ)^2 := sum_le_sum fun i _ => hp i
    _ ≤ 524288 := by simp; omega)
  obtain ⟨lo, hi⟩ := abs_le.mp bound
  exact ⟨bound, BitVec.toInt_ofInt_eq_self (by decide +kernel) (by omega) (by omega)⟩

/-! ## Instruction counts for fixed schedules -/

/-- The register scatters differ in their deposition and byte-routing operations. -/
inductive Decoder where
  | q5 | q3 | q6Routed | q6Staged
  deriving DecidableEq

/-- High-plane issue types under the single-instruction masked-merge assumption. -/
inductive Issue where
  | multiply | permute | mask | maskedMerge | tableRead
  deriving DecidableEq

/-- Ordered high-plane program with isolated input, resident constants and prepared low word. -/
def scatterProgram : Decoder → List Issue
  | .q5 | .q3 => [.multiply, .maskedMerge]
  | .q6Routed => [.multiply, .permute, .maskedMerge]
  | .q6Staged => [.multiply, .mask, .multiply, .maskedMerge]

/-- Arithmetic issues and indexed table reads per four weights. -/
def scatterCost (d : Decoder) : ℕ × ℕ :=
  let ops := scatterProgram d
  let reads := ops.count .tableRead
  (ops.length - reads, reads)

/-- All four high-plane programs have zero table reads. -/
theorem scatter_ledger :
    scatterCost .q5 = (2, 0) ∧ scatterCost .q3 = (2, 0) ∧
    scatterCost .q6Routed = (3, 0) ∧ scatterCost .q6Staged = (4, 0) := by decide +kernel

/-- Eight high extracts, eight low masks, the layout's low shifts and eight word scatters.
Each centered word adds a bias and flips sign bits. -/
def k32Cost (d : Decoder) (center : Bool) : ℕ :=
  let shifts := if d = .q3 then 6 else 4
  8 + 8 + shifts + 8 * (scatterCost d).1 + (if center then 8 * 2 else 0)

/-- Unsigned and centered arithmetic issue totals in the fixed K32 schedule. -/
theorem k32_ledger :
    let both := fun d => (k32Cost d false, k32Cost d true)
    both .q5 = (36, 52) ∧ both .q3 = (38, 54) ∧
    both .q6Staged = (52, 68) ∧ both .q6Routed = (44, 60) := by decide +kernel

/-- Additive issue-cost crossover against eight table reads and both Q5 roofline differences. -/
theorem incumbent_threshold (x v r : ℝ) :
    (x * v < 28 * v + 8 * r ↔ (x - 28) * v < 8 * r) ∧
    46 * v - 36 * v = 10 * v ∧ 36 * v - 34 * v = 2 * v := by
  rw [sub_mul]
  exact ⟨by constructor <;> intro h <;> linarith, by ring, by ring⟩

/-- Merging pays when its extra preparation costs less than the repeated split-dot work. -/
theorem merge_threshold (p m s : ℝ) (rows : ℕ) (d e : ℝ) :
    p + m + 8 * rows * d < p + s + 16 * rows * d + e ↔ m - s < 8 * rows * d + e := by
  constructor <;> intro h <;> linarith

/-- One dot4 covers four elements, one WMMA covers K16 and one MMA covers K32.
Dual-scale MMA issues each plane with two complementary fragment masks. -/
def fragmentIssues (planes : ℕ) : ℕ × ℕ × ℕ × ℕ :=
  (planes * (32 / 4), planes * (32 / 16), planes * (32 / 32), planes * (32 / 32) * 2)

/-- Scalar issues per output, gfx1100 WMMA per tile, and single/dual sm_86 MMA per tile. -/
theorem fragment_ledger :
    fragmentIssues 1 = (8, 2, 1, 2) ∧ fragmentIssues 2 = (16, 4, 2, 4) := by decide +kernel

/-- A shared bandwidth floor fixes both modeled times when it dominates both compute costs. -/
theorem bandwidth_tie (H x y : ℝ) (hx : x ≤ H) (hy : y ≤ H) : max H x = max H y := by
  rw [max_eq_left hx, max_eq_left hy]

/-! ## Counterexamples and deletion certificates -/

/-- The single-bit-test multiplier corrupts the second byte at input 0x43. -/
theorem bad_magic :
    let actual := ((0x43 : Word) * 0x00410410) &&& 0x30303030
    let expected := scatter 2 4 0x43
    actual = 0x10001030 ∧ expected = 0x10000030 ∧ byte actual 1 ≠ byte expected 1 := by
  decide +kernel

/-- A fixed route chooses one of the four bytes of the product or the original input. -/
def selectByte (k : Word) (product : Bool) (j : Fin 4) (m : Fin 256) :=
  byte (if product then input m * k else input m) j

private theorem field_value (x : Word) (j : ℕ) :
    (x.extractLsb' j 2).toNat = x.toNat / 2^j % 4 := by
  simp [Nat.shiftRight_eq_div_pow]

private theorem masked_field (x : Word) (j : ℕ) (hj : j = 4 ∨ j = 12) :
    (x &&& 0x30303030).extractLsb' j 2 = x.extractLsb' j 2 := by
  rw [BitVec.extractLsb'_and]
  have full : (0x30303030 : Word).extractLsb' j 2 = BitVec.allOnes 2 := by
    rcases hj with rfl | rfl <;> decide +kernel
  rw [full, BitVec.and_allOnes]

private theorem direct_fails (k : Word) :
    (input (1 : Fin 256) * k &&& 0x30303030) ≠ scatter 2 4 1 ∨
    (input (255 : Fin 256) * k &&& 0x30303030) ≠ scatter 2 4 255 := by
  by_contra! ok
  obtain ⟨one, last⟩ := ok
  change ((1 : Word) * k &&& 0x30303030) = 0x10 at one
  rw [show (1 : Word) * k = k from BitVec.one_mul k] at one
  change ((255 : Word) * k &&& 0x30303030) = 0x30303030 at last
  have pick (x y : Word) (eqn : x &&& 0x30303030 = y) (j : ℕ) (hj : j = 4 ∨ j = 12) :
      x.toNat / 2^j % 4 = (y.extractLsb' j 2).toNat := by
    rw [← field_value, ← masked_field x j hj, eqn]
  have lo := pick _ _ one 4 (.inl rfl)
  have hi := pick _ _ one 12 (.inr rfl)
  have required := pick _ _ last 12 (.inr rfl)
  change k.toNat / 16 % 4 = 1 at lo
  change k.toNat / 4096 % 4 = 0 at hi
  change (255 * k.toNat % 2^32) / 4096 % 4 = 3 at required
  -- The low 14 bits of 255*k are (256*x-y) modulo 16384.
  let x := k.toNat % 64
  let y := k.toNat % 16384
  rw [← Nat.mod_mul_right_div_self] at lo hi required
  change x / 16 = 1 at lo
  change y / 4096 = 0 at hi
  change (255 * k.toNat % 2^32 % 16384) / 4096 = 3 at required
  rw [Nat.mod_mod_of_dvd _ (by decide : 16384 ∣ 2^32)] at required
  have hx : 16 ≤ x ∧ x ≤ 31 := by omega
  have hy : y ≤ 4095 := by omega
  have residue : (255 * k.toNat) % 16384 = (256 * x - y) % 16384 := by
    have balance : 255 * k.toNat + y + 16384 * (k.toNat / 16384) =
        16384 * (k.toNat / 64) + 256 * x := by dsimp [x, y]; omega
    omega
  rw [residue, Nat.mod_eq_of_lt (by omega)] at required
  omega

private theorem unmasked_fails (k : Word) (product : Bool) (j : Fin 4) :
    ¬ (selectByte k product j 1 = byte (scatter 2 4 1) 0 ∧
       selectByte k product j 4 = byte (scatter 2 4 4) 0) := by
  rintro ⟨h₁, h₄⟩
  cases product with
  | false =>
    exact (by decide +kernel : ∀ j : Fin 4, byte (input (1 : Fin 256)) j ≠ 16) j h₁
  | true =>
    change byte ((1 : Word) * k) j = 16 at h₁
    rw [show (1 : Word) * k = k from BitVec.one_mul k] at h₁
    change byte ((4 : Word) * k) j = 0 at h₄
    have shifted : (4 : Word) * k = k <<< 2 := BitVec.twoPow_mul_eq_shiftLeft k 2
    have bit : (byte ((4 : Word) * k) j).getLsbD 6 = (byte k j).getLsbD 4 := by
      rw [shifted]
      have inWord : 8 * j.val + 6 < 32 := by omega
      simp [byte, inWord, BitVec.getLsbD_eq_getElem (show 8 * j.val + 4 < 32 by omega)]
    rw [h₄, h₁] at bit
    exact Bool.noConfusion (show false = true from bit)

/-- Deleting the byte selection fails for every multiplier on one of two fixed inputs.
Deleting the final mask fails for any fixed byte route. Deleting the multiply leaves
every available source byte without the required bit four on input one. -/
theorem no_single_mul (k : Word) :
    (∃ m : Fin 256, (m = 1 ∨ m = 255) ∧
      (input m * k &&& 0x30303030) ≠ scatter 2 4 m) ∧
    (∀ (product : Bool) (j : Fin 4), ¬ (selectByte k product j 1 = byte (scatter 2 4 1) 0 ∧
      selectByte k product j 4 = byte (scatter 2 4 4) 0)) ∧
    (∀ j : Fin 4, (byte (input (1 : Fin 256)) j).getLsbD 4 = false) ∧
      (scatter 2 4 1).getLsbD 4 = true := by
  refine ⟨?_, unmasked_fails k, by decide +kernel, by decide +kernel⟩
  rcases direct_fails k with h | h
  · exact ⟨1, .inl rfl, h⟩
  · exact ⟨255, .inr rfl, h⟩

/-- Unguarded word subtraction propagates inner borrows. A borrow confined to the
top byte drops out of the word, as witnessed by the second input. -/
theorem unsafe_sub :
    let independent := fun x : Word => pack fun j => byte x j - 32
    (0 : Word) - 0x20202020 = 0xdfdfdfe0 ∧ independent 0 = 0xe0e0e0e0 ∧
    (0x00202020 : Word) - 0x20202020 = 0xe0000000 ∧ independent 0x00202020 = 0xe0000000 := by
  decide +kernel

/-- For a nonzero offset, a function of the whole sum recovers a weighted pair of sums
for every input exactly when the two coefficients agree. -/
theorem total_iff (c d₀ d₁ : ℤ) (hc : c ≠ 0) :
    (∃ f : ℤ → ℤ, ∀ x y, f (x + y) = c * (d₀ * x + d₁ * y)) ↔ d₀ = d₁ := by
  constructor
  · rintro ⟨f, hf⟩
    have first := hf 1 0
    have second := hf 0 1
    simp only [mul_one, mul_zero, add_zero, zero_add] at first second
    exact mul_left_cancel₀ hc (first.symm.trans second)
  · rintro rfl
    exact ⟨fun z => c * (d₀ * z), fun x y => by dsimp only; ring⟩

/-- With zero unsigned codes, a unit activation moves between scale groups one and two.
The full sum stays one and each of the four weighted results is exact in binary32. -/
theorem half_counterexamples :
    let spike := fun (p i : Fin 32) => if i = p then (1 : ℤ) else 0
    let weighted := fun c (a : Fin 32 → ℤ) =>
      let centered := fun _ : Fin 32 => (0 : ℤ) - c
      1 * dot (half centered 0) (half a 0) + 2 * dot (half centered 1) (half a 1)
    activationSum (spike 0) = 1 ∧ activationSum (spike 16) = 1 ∧
    weighted 32 (spike 0) = -32 ∧ weighted 32 (spike 16) = -64 ∧
    weighted 4 (spike 0) = -4 ∧ weighted 4 (spike 16) = -8 ∧
    ∀ z ∈ ([0, 1, 2, 4, 16, 32, -32, -64, -4, -8] : List ℚ),
      MoEPrefetchAndExactSuperaccumulators.roundBinary32 z = z := by
  dsimp only
  refine ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel, ?_⟩
  intro z hz
  fin_cases hz <;> decide +kernel

end MLResearch.CodebookBitplaneOpt
