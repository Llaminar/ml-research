/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.MI50UnpackAmortizationAndSlab

/-!
# Cross-architecture codebook decode and dispatch

The static dispatch slice is ordinary dense M1 and M512 at N12288/K5120, revision
b175b9e5. Physical format, source provenance, policy inheritance and FP reduction
order are independent inputs. All rates and times in the cost models are rational.
-/

namespace MLResearch.CrossArchCodebookDispatch

open Finset MI50UnpackAmortizationAndSlab
open MTPTileAndThroughput (passes passes_le_iff)
open CanonicalDecodeDAGAndExactMoE (partitionFold rnWord)
open MoEPrefetchAndExactSuperaccumulators (roundBinary32 nearestEven)

instance : Fintype Linear := ⟨{.q8_0, .q8_1, .q4_0, .q4_1, .q5_0, .q5_1, .q6_K, .q2_K, .q5_K, .q3_K, .q4_K, .q8_K, .q2_0},
  fun x => by cases x <;> decide⟩
instance : Fintype Lookup := ⟨{.iq4_NL, .iq4_XS, .iq2_XXS, .iq2_XS, .iq3_XXS, .iq2_S, .iq3_S, .iq1_S, .iq1_M, .mxfp4},
  fun x => by cases x <;> decide⟩

/-- Raw catalog ID paired with the superblock provenance bit. -/
def sourceKey : Source → ℕ × Bool
  | .inr .iq4_NL => (4, false)
  | .inl .q8_0 => (19, false)
  | .inl .q8_1 => (20, false)
  | .inl .q4_0 => (0, false)
  | .inl .q4_1 => (5, false)
  | .inl .q5_0 => (6, false)
  | .inl .q5_1 => (7, false)
  | .inl .q6_K => (8, true)
  | .inl .q2_K => (10, true)
  | .inl .q5_K => (7, true)
  | .inl .q3_K => (9, true)
  | .inl .q4_K => (5, true)
  | .inl .q8_K => (21, true)
  | .inr .iq4_XS => (4, true)
  | .inr .iq2_XXS => (15, true)
  | .inr .iq2_XS => (14, true)
  | .inr .iq3_XXS => (12, true)
  | .inr .iq2_S => (13, true)
  | .inr .iq3_S => (11, true)
  | .inr .iq1_S => (16, true)
  | .inr .iq1_M => (17, true)
  | .inr .mxfp4 => (25, false)
  | .inl .q2_0 => (26, false)

/-- The admissible keys before physical canonicalization. -/
def catalogKeys : Finset (ℕ × Bool) :=
  {(4, false), (19, false), (20, false), (0, false), (5, false), (6, false), (7, false), (8, true), (10, true), (7, true), (9, true), (5, true), (21, true), (4, true), (15, true), (14, true), (12, true), (13, true), (11, true), (16, true), (17, true), (25, false), (26, false)}

/-- Inverse catalog lookup, including the three ID collisions. -/
def lookupKey : ℕ × Bool → Option Source
  | (4, false) => some (.inr .iq4_NL)
  | (19, false) => some (.inl .q8_0)
  | (20, false) => some (.inl .q8_1)
  | (0, false) => some (.inl .q4_0)
  | (5, false) => some (.inl .q4_1)
  | (6, false) => some (.inl .q5_0)
  | (7, false) => some (.inl .q5_1)
  | (8, true) => some (.inl .q6_K)
  | (10, true) => some (.inl .q2_K)
  | (7, true) => some (.inl .q5_K)
  | (9, true) => some (.inl .q3_K)
  | (5, true) => some (.inl .q4_K)
  | (21, true) => some (.inl .q8_K)
  | (4, true) => some (.inr .iq4_XS)
  | (15, true) => some (.inr .iq2_XXS)
  | (14, true) => some (.inr .iq2_XS)
  | (12, true) => some (.inr .iq3_XXS)
  | (13, true) => some (.inr .iq2_S)
  | (11, true) => some (.inr .iq3_S)
  | (16, true) => some (.inr .iq1_S)
  | (17, true) => some (.inr .iq1_M)
  | (25, false) => some (.inr .mxfp4)
  | (26, false) => some (.inl .q2_0)
  | _ => none

/-- The 23 keys classify sources, and exhaustive inverse lookup gives both round trips. -/
theorem sourceIdentityEquiv :
    Function.Injective sourceKey ∧ catalogKeys.card = 23 ∧
    ∃ e : Source ≃ ↥catalogKeys, (∀ s, (e s).val = sourceKey s) ∧
      ∀ k, lookupKey k.val = some (e.symm k) := by
  have mem : ∀ s, sourceKey s ∈ catalogKeys := by decide +kernel
  have left : ∀ s, lookupKey (sourceKey s) = some s := by decide +kernel
  have right : ∀ k ∈ catalogKeys, ∃ s, lookupKey k = some s ∧ sourceKey s = k := by decide +kernel
  let inv (k : ↥catalogKeys) := (lookupKey k.val).getD (.inl .q8_0)
  have back (k : ↥catalogKeys) : lookupKey k.val = some (inv k) ∧ sourceKey (inv k) = k.val := by
    obtain ⟨s, h, hs⟩ := right _ k.property
    simp [inv, h, hs]
  exact ⟨fun {s t} h => Option.some.inj ((left s).symm.trans ((congrArg lookupKey h).trans (left t))),
    by decide +kernel, ⟨fun s => ⟨_, mem s⟩, inv, fun s => by simp [inv, left],
      fun k => Subtype.ext (back k).2⟩, fun _ => rfl, fun k => (back k).1⟩

/-- Lookup key used only by the CUDA launch policy. -/
def policy : ℕ → ℕ
  | 24 | 25 => 4
  | 26 => 0
  | p => p

/-- All sources sharing a physical decoder. -/
def fibre (p : ℕ) := univ.filter fun s : Source => physical s = p

/-- The image and the complete exceptional fibres of physical canonicalization. -/
theorem physicalFibresExact :
    univ.image physical = {0,4,5,6,7,8,9,10,11,12,13,14,15,16,17,19,24,25,26} ∧
    (univ.image physical).card = 19 ∧
    fibre 19 = {.inl .q8_0, .inl .q8_1, .inl .q8_K} ∧
    fibre 5 = {.inl .q4_1, .inl .q4_K} ∧ fibre 7 = {.inl .q5_1, .inl .q5_K} ∧
    (∀ p ∈ univ.image physical, p ∉ ([19,5,7] : List ℕ) → (fibre p).card = 1) ∧
    (∀ p ∈ univ.image physical, policy p = if p = 24 ∨ p = 25 then 4 else if p = 26 then 0 else p) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide +kernel

/-- Integer decoding strategies S0 through S4. -/
inductive Base where
  | direct | uniform | split | lut | grid
  deriving DecidableEq

instance : Fintype Base := ⟨{.direct, .uniform, .split, .lut, .grid},
  fun x => by cases x <;> decide⟩

/-- Schedule choice is independent of the algebraic decoder. -/
inductive Schedule where
  | fused (base : Base) | slabUnpackOnce (base : Base)
  deriving DecidableEq

/-- Base decoder attached to each physical format. -/
def base (s : Source) : Base :=
  match physical s with
  | 19 => .direct
  | 0 | 5 | 10 | 26 => .uniform
  | 6 | 7 | 8 | 9 => .split
  | 4 | 24 | 25 => .lut
  | _ => .grid

/-- The four algebraic families, merging S0 and S1. -/
inductive Family where
  | uniformPacked | split | lut | grid
  deriving DecidableEq

instance : Fintype Family := ⟨{.uniformPacked, .split, .lut, .grid},
  fun x => by cases x <;> decide⟩

/-- Algebraic family of a source. -/
def family (s : Source) : Family :=
  match base s with
  | .direct | .uniform => .uniformPacked
  | .split => .split
  | .lut => .lut
  | .grid => .grid

/-- Sources in a specified algebraic family. -/
def members (f : Family) := univ.filter fun s => family s = f

/-- Exact cardinalities and disjoint cover, with S5 wrapping any of the five base decoders. -/
theorem decodeFamilyPartition :
    [Family.uniformPacked, .split, .lut, .grid].map (fun f => (members f).card) = [8,5,3,7] ∧
    [Base.direct, .uniform, .split, .lut, .grid].map
      (fun b => (univ.filter fun s => base s = b).card) = [3,5,5,3,7] ∧
    univ.biUnion members = univ ∧ ∀ f g, f ≠ g → Disjoint (members f) (members g) := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> decide +kernel

/-- Hardware and dense operation axes. -/
inductive Arch where
  | mi50 | xtx | rtx3090
  deriving DecidableEq

instance : Fintype Arch := ⟨{.mi50, .xtx, .rtx3090},
  fun x => by cases x <;> decide⟩

/-- M1 decode and dense prefill. -/
inductive Regime where
  | gemv | prefill
  deriving DecidableEq

instance : Fintype Regime := ⟨{.gemv, .prefill},
  fun x => by cases x <;> decide⟩

/-- Partition order for M1, or the source-owned dense reduction program. -/
inductive TreeId where
  | contiguous (parts : ℕ)
  | dense (arch : Arch) (decoder : ℕ)
  deriving DecidableEq

/-- Ordered final operations and their published FP32 operands. -/
structure Epilogue where
  /-- Multiplier on the projection. -/
  alpha : Word
  /-- Multiplier on the existing destination. -/
  beta : Word
  /-- Optional additive bias. -/
  bias : Option Word
  /-- Apply alpha to partition partials before the ordered merge. -/
  alphaBeforeMerge : Bool
  deriving DecidableEq

/-- Inputs that can change selection or the required row word. -/
structure Case where
  /-- Native source identity, including superblock provenance. -/
  source : Source
  /-- Target device. -/
  arch : Arch
  /-- Dense operation class. -/
  regime : Regime
  /-- Number of activation rows. -/
  m : ℕ
  /-- Number of output columns. -/
  n : ℕ
  /-- Reduction width in scalar lanes. -/
  k : ℕ
  /-- Use bulk-coded superblock metadata. -/
  coded : Bool
  /-- Publish a separate activation scale per K32. -/
  blockwise : Bool
  /-- Operands satisfy the prepared alignment contract. -/
  aligned : Bool
  /-- Select captured CUDA policy. -/
  captured : Bool
  /-- Available temporary bytes. -/
  workspace : ℕ
  /-- Required partition and reduction order. -/
  tree : TreeId
  /-- Required ordered output operations. -/
  epilogue : Epilogue
  deriving DecidableEq

/-- The five installed BK64 IMMA tile IDs and their exact warp geometries. -/
inductive Tile where
  | t0 | t2 | t3 | t4 | t5
  deriving DecidableEq

/-- Block M/N and warp M/N. -/
def Tile.geometry : Tile → ℕ × ℕ × ℕ × ℕ
  | .t0 => (64,64,2,2)
  | .t2 => (64,128,4,2)
  | .t3 => (64,128,2,4)
  | .t4 => (128,128,4,2)
  | .t5 => (128,128,4,4)

/-- Staging selected by the captured dense overlay. -/
inductive Staging where
  | register | asyncAll
  deriving DecidableEq

/-- Kernel specializations for the fixed slice. Ordinary/fused CUDA M1 uses TN32/CPT1,
ROCm ordinary TN128/CPT1, grid TN256, Q8/Q6 TN32/64 with 16 partitions.
Cooperative uses NT128, WMMA uses wave64/MT64, IMMA uses BK64. -/
inductive Kernel where
  | dot | iqLds | q8Fused | q6Fused | direct64
  | coop (mt minBlocks mPerThread : ℕ)
  | wmma (nt : ℕ)
  | fusedKpar (parts : ℕ)
  | imma (tile : Tile) (staging : Staging)
  deriving DecidableEq

/-- The selected board, physical template and its launch specialization. -/
structure Leaf where
  /-- Target board. -/
  arch : Arch
  /-- Physical decoder template ID. -/
  decoder : ℕ
  /-- Specialized launch family and parameters. -/
  kernel : Kernel
  deriving DecidableEq

/-- Structural failure in an exact overlay, or a case outside the audited slice. -/
inductive Reject where
  | payload (physical bytes : ℕ) (tile : Tile) (staging : Staging)
  | outsideSlice
  deriving DecidableEq

/-- Prepared payload bytes, excluding metadata planes. -/
def payloadBytes : ℕ → ℕ
  | 19 => 32
  | 8 => 24
  | 6 | 7 => 20
  | 0 | 4 | 5 | 24 | 25 => 16
  | 11 => 13
  | 9 | 12 => 12
  | 13 | 14 => 9
  | 10 | 15 | 26 => 8
  | _ => 6

/-- Exact CUDA rows at M512, indexed by the inherited policy ID. -/
def overlay : ℕ → Tile × Staging
  | 0 | 5 => (.t3, .asyncAll)
  | 4 => (.t4, .asyncAll)
  | 7 => (.t5, .asyncAll)
  | 10 => (.t0, .register)
  | 9 | 14 | 17 => (.t2, .register)
  | 16 => (.t3, .register)
  | _ => (.t5, .register)

/-- Captured TN32 partitions for the policy key at M1. -/
def cudaParts : ℕ → ℕ
  | 19 => 4
  | 11 => 7
  | 0 | 6 | 8 | 12 => 8
  | _ => 9

/-- Immediate ROCm specialization at the audited projection. -/
def rocmKernel (a : Arch) (r : Regime) (p : ℕ) : Kernel := match r with
  | .gemv =>
    if p = 19 then .q8Fused else if p = 8 then .q6Fused else
    if 11 ≤ p ∧ p ≤ 17 ∧ passes 12288 256 ≥ 60/2 then .iqLds else .dot
  | .prefill =>
    if a = .xtx ∧ p ≠ 25 ∧ p ≠ 26 then
      .wmma (if p ∈ ([9,11,13,14,24] : List ℕ) then 64 else 128)
    else if p = 19 then .direct64
    else .coop (if p = 10 then 16 else 32) (if p = 8 then 1 else 2) (if p = 7 then 2 else 4)

/-- Check non-register staging against the physical template after policy lookup. -/
def denseAdmission (p : ℕ) (t : Tile) (s : Staging) : Except Reject Leaf :=
  if s = .register ∨ payloadBytes p = 16 ∨ payloadBytes p = 20 then
    .ok ⟨.rtx3090, p, .imma t s⟩
  else .error (.payload p (payloadBytes p) t s)

/-- The pinned case uses per-block prepared planes, immediate ROCm or captured CUDA,
with workspace for the partition partials and a unit-alpha, zero-beta epilogue. -/
def pinned (s : Source) (a : Arch) (r : Regime) : Case :=
  ⟨s, a, r, if r = .gemv then 1 else 512, 12288, 5120, false, true, true,
    a == .rtx3090, 16 * 12288 * 4,
    if r = .gemv then .contiguous (if a = .rtx3090 then cudaParts (policy (physical s)) else 16)
      else .dense a (physical s),
    ⟨0x3f800000, 0, none, a == .rtx3090 && r == .gemv⟩⟩

/-- Static selection restricted to the pinned geometry and launch assumptions. -/
def dispatch (c : Case) : Except Reject Leaf :=
  if c ≠ pinned c.source c.arch c.regime then .error .outsideSlice else
  let p := physical c.source
  match c.arch, c.regime with
  | .rtx3090, .gemv => .ok ⟨c.arch, p, .fusedKpar (cudaParts (policy p))⟩
  | .rtx3090, .prefill =>
    let row := overlay (policy p)
    denseAdmission p row.1 row.2
  | a, r => .ok ⟨a, p, rocmKernel a r p⟩

/-- Literal audit row in MI50 V/G, XTX V/G and RTX 3090 V/G order. -/
structure ManifestRow where
  /-- Expected physical template ID for every cell of this row. -/
  decoder : ℕ
  /-- MI50 M1 selection. -/
  miV : Kernel
  /-- MI50 M512 selection. -/
  miG : Kernel
  /-- XTX M1 selection. -/
  xtxV : Kernel
  /-- XTX M512 selection. -/
  xtxG : Kernel
  /-- RTX 3090 captured M1 selection. -/
  cudaV : Kernel
  /-- RTX 3090 dense M512 selection or structural failure. -/
  cudaG : Except Reject Kernel

/-- Source-indexed manifest, transcribed independently of the physical policy branches. -/
def manifest : Source → ManifestRow
  | .inr .iq4_NL => ⟨4, .dot, .coop 32 2 4, .dot, .wmma 128, .fusedKpar 9, .ok (.imma .t4 .asyncAll)⟩
  | .inl .q8_0 => ⟨19, .q8Fused, .direct64, .q8Fused, .wmma 128, .fusedKpar 4, .ok (.imma .t5 .register)⟩
  | .inl .q8_1 => ⟨19, .q8Fused, .direct64, .q8Fused, .wmma 128, .fusedKpar 4, .ok (.imma .t5 .register)⟩
  | .inl .q4_0 => ⟨0, .dot, .coop 32 2 4, .dot, .wmma 128, .fusedKpar 8, .ok (.imma .t3 .asyncAll)⟩
  | .inl .q4_1 => ⟨5, .dot, .coop 32 2 4, .dot, .wmma 128, .fusedKpar 9, .ok (.imma .t3 .asyncAll)⟩
  | .inl .q5_0 => ⟨6, .dot, .coop 32 2 4, .dot, .wmma 128, .fusedKpar 8, .ok (.imma .t5 .register)⟩
  | .inl .q5_1 => ⟨7, .dot, .coop 32 2 2, .dot, .wmma 128, .fusedKpar 9, .ok (.imma .t5 .asyncAll)⟩
  | .inl .q6_K => ⟨8, .q6Fused, .coop 32 1 4, .q6Fused, .wmma 128, .fusedKpar 8, .ok (.imma .t5 .register)⟩
  | .inl .q2_K => ⟨10, .dot, .coop 16 2 4, .dot, .wmma 128, .fusedKpar 9, .ok (.imma .t0 .register)⟩
  | .inl .q5_K => ⟨7, .dot, .coop 32 2 2, .dot, .wmma 128, .fusedKpar 9, .ok (.imma .t5 .asyncAll)⟩
  | .inl .q3_K => ⟨9, .dot, .coop 32 2 4, .dot, .wmma 64, .fusedKpar 9, .ok (.imma .t2 .register)⟩
  | .inl .q4_K => ⟨5, .dot, .coop 32 2 4, .dot, .wmma 128, .fusedKpar 9, .ok (.imma .t3 .asyncAll)⟩
  | .inl .q8_K => ⟨19, .q8Fused, .direct64, .q8Fused, .wmma 128, .fusedKpar 4, .ok (.imma .t5 .register)⟩
  | .inr .iq4_XS => ⟨24, .dot, .coop 32 2 4, .dot, .wmma 64, .fusedKpar 9, .ok (.imma .t4 .asyncAll)⟩
  | .inr .iq2_XXS => ⟨15, .iqLds, .coop 32 2 4, .iqLds, .wmma 128, .fusedKpar 9, .ok (.imma .t5 .register)⟩
  | .inr .iq2_XS => ⟨14, .iqLds, .coop 32 2 4, .iqLds, .wmma 64, .fusedKpar 9, .ok (.imma .t2 .register)⟩
  | .inr .iq3_XXS => ⟨12, .iqLds, .coop 32 2 4, .iqLds, .wmma 128, .fusedKpar 8, .ok (.imma .t5 .register)⟩
  | .inr .iq2_S => ⟨13, .iqLds, .coop 32 2 4, .iqLds, .wmma 64, .fusedKpar 9, .ok (.imma .t5 .register)⟩
  | .inr .iq3_S => ⟨11, .iqLds, .coop 32 2 4, .iqLds, .wmma 64, .fusedKpar 7, .ok (.imma .t5 .register)⟩
  | .inr .iq1_S => ⟨16, .iqLds, .coop 32 2 4, .iqLds, .wmma 128, .fusedKpar 9, .ok (.imma .t3 .register)⟩
  | .inr .iq1_M => ⟨17, .iqLds, .coop 32 2 4, .iqLds, .wmma 128, .fusedKpar 9, .ok (.imma .t2 .register)⟩
  | .inr .mxfp4 => ⟨25, .dot, .coop 32 2 4, .dot, .coop 32 2 4, .fusedKpar 9, .ok (.imma .t4 .asyncAll)⟩
  | .inl .q2_0 => ⟨26, .dot, .coop 32 2 4, .dot, .coop 32 2 4, .fusedKpar 8, .error (.payload 26 8 .t3 .asyncAll)⟩

/-- Interpret a manifest cell at full leaf identity. -/
def manifestCell (s : Source) (a : Arch) (r : Regime) : Except Reject Leaf :=
  let row := manifest s
  let k : Except Reject Kernel := match a, r with
    | .mi50, .gemv => .ok row.miV
    | .mi50, .prefill => .ok row.miG
    | .xtx, .gemv => .ok row.xtxV
    | .xtx, .prefill => .ok row.xtxG
    | .rtx3090, .gemv => .ok row.cudaV
    | .rtx3090, .prefill => row.cudaG
  k.map (Leaf.mk a row.decoder)

/-- Each of the 138 keyed cells matches its independent manifest. Exactly one rejects. -/
theorem auditedDispatchMatrix :
    Fintype.card (Source × Arch × Regime) = 138 ∧
    (∀ s a r, dispatch (pinned s a r) = manifestCell s a r) ∧
    ∀ s a r, (dispatch (pinned s a r)).isOk = false ↔
      s = .inl .q2_0 ∧ a = .rtx3090 ∧ r = .prefill := by
  refine ⟨by decide +kernel, ?_, ?_⟩ <;> intro s <;> rcases s with f | f <;>
    cases f <;> decide +kernel

/-! ## Integer synthesis and source-word preservation -/

/-- Little-endian concatenation of four lane bytes. -/
def packBytes (a b c d : BitVec 8) : Word := d ++ c ++ b ++ a

private theorem append_value {n : ℕ} (x : BitVec n) (y : BitVec 8) :
    (x ++ y).toNat = x.toNat * 256 + y.toNat := by
  rw [BitVec.toNat_append, ← Nat.shiftLeft_add_eq_or_of_lt y.isLt, Nat.shiftLeft_eq]

private theorem pack_value (a b c d : BitVec 8) :
    (packBytes a b c d).toNat = ((d.toNat * 256 + c.toNat) * 256 + b.toNat) * 256 + a.toNat := by
  simp only [packBytes, append_value]

private def byte (n : ℕ) := BitVec.ofNat 8 n

private def encode4 (v : Fin 4 → ℕ) :=
  ((v 3 * 256 + v 2) * 256 + v 1) * 256 + v 0

private theorem encode_pack (v : Fin 4 → ℕ) (h : ∀ i, v i < 256) :
    packBytes (byte (v 0)) (byte (v 1)) (byte (v 2)) (byte (v 3)) = BitVec.ofNat 32 (encode4 v) := by
  let w := packBytes (byte (v 0)) (byte (v 1)) (byte (v 2)) (byte (v 3))
  calc
    w = BitVec.ofNat 32 w.toNat := by simp
    _ = _ := by
      unfold w
      simp only [pack_value, byte, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (h _), encode4]

private theorem no_borrow (v : Fin 4 → Fin 128) (c : Fin 129) :
    let marked := fun i => 128 + (v i).val
    let after := fun i => marked i - c.val
    BitVec.ofNat 32 (encode4 marked) - BitVec.ofNat 32 c * 0x01010101 =
      BitVec.ofNat 32 (encode4 after) := by
  intro marked after
  have add (y : Fin 4 → ℕ) : encode4 (fun i => c.val + y i) = encode4 y + c.val*0x01010101 := by
    unfold encode4
    ring
  have eqn : marked = fun i => c.val + after i := by
    funext i
    dsimp [marked, after]
    have := c.isLt
    omega
  rw [show encode4 marked = encode4 after + c.val*0x01010101 from (congrArg encode4 eqn).trans (add after)]
  simp only [BitVec.ofNat_add, BitVec.ofNat_mul]
  exact BitVec.add_sub_cancel ..

private theorem packed_center (x : Fin 4 → Fin 128) (c : Fin 129) :
    let w := packBytes (byte (x 0)) (byte (x 1)) (byte (x 2)) (byte (x 3))
    let out := fun j => byte (x j) - byte c
    ((w ||| 0x80808080) - BitVec.ofNat 32 c * 0x01010101) ^^^ 0x80808080 =
      packBytes (out 0) (out 1) (out 2) (out 3) := by
  intro w out
  let guard (j : Fin 4) := byte (128 + (x j).val - c.val)
  have mark : ∀ b : Fin 128, byte b ||| 128 = byte (128 + b.val) := by decide +kernel
  have unmark : ∀ b : Fin 256, (byte b ^^^ 128) = byte b - 128 := by decide +kernel
  have bound (j : Fin 4) : 128 + (x j).val - c.val < 256 := by have := (x j).isLt; omega
  have unguard (j) : guard j ^^^ 128 = out j := by
    rw [show guard j = byte (⟨_, bound j⟩ : Fin 256) from rfl, unmark]
    apply BitVec.eq_of_toNat_eq
    have := (x j).isLt
    have := c.isLt
    simp only [out, byte, BitVec.toNat_sub, BitVec.toNat_ofNat]
    change (256 - 128 + (128 + (x j).val - c.val) % 256) % 256 =
      (256 - c.val % 256 + (x j).val % 256) % 256
    omega
  have sub : (w ||| 0x80808080) - BitVec.ofNat 32 c * 0x01010101 =
      packBytes (guard 0) (guard 1) (guard 2) (guard 3) := by
    change (w ||| packBytes 128 128 128 128) - _ = _
    unfold w packBytes
    rw [@BitVec.or_append 24 8, @BitVec.or_append 16 8, @BitVec.or_append 8 8]
    simp only [mark]
    have markLt (j : Fin 4) : 128+(x j).val < 256 := by have := (x j).isLt; omega
    change packBytes _ _ _ _ - _ = packBytes _ _ _ _
    rw [encode_pack _ markLt, encode_pack _ bound]
    exact no_borrow x c
  rw [sub]
  change packBytes _ _ _ _ ^^^ packBytes 128 128 128 128 = _
  unfold packBytes
  rw [@BitVec.xor_append 24 8, @BitVec.xor_append 16 8, @BitVec.xor_append 8 8]
  simp only [unguard]

/-- Unsigned fields and center, in the prepared source's lane order. -/
def uniformField (f : Linear) (p : Raw) (i : Fin 32) : ℕ × ℕ :=
  let n := i.val
  let nib := (p (n%16)).val / 2^(4*(n/16)) % 16
  match f with
  | .q2_0 => ((p (n/4)).val / 2^(2*(n%4)) % 4, 1)
  | .q2_K => ((p (4*(n/16)+n%4)).val / 2^(2*(n/4%4)) % 4, 0)
  | .q4_0 => (nib, 8)
  | _ => (nib, 0)

private theorem sum_bound (v : Fin 32 → ℤ) (s : Finset (Fin 32)) (B : ℕ)
    (h : ∀ i, |v i| ≤ B) : |∑ i ∈ s, v i| ≤ 32 * B := by
  refine (abs_sum_le_sum_abs ..).trans ((sum_le_sum fun i _ => h i).trans ?_)
  have hc : s.card ≤ 32 := (card_le_card (subset_univ s)).trans_eq (by simp)
  simpa using mul_le_mul_of_nonneg_right (show (s.card : ℤ) ≤ 32 by exact_mod_cast hc)
    (Nat.cast_nonneg (α := ℤ) B)

private def activationTotal (a : Payload) :=
  let q := fun g : Fin 4 => ∑ j : Fin 8, (a ⟨8*g.val+j.val, by omega⟩).toInt
  (q 0+q 1)+(q 2+q 3)

/-- S0 signed loads, S1 field order, borrow-free four-byte centering, and exact integer
compensation before the separately rounded contribution and minimum correction. Bounds apply
also to partial sums over any set of live lanes. -/
theorem directAndUniformDecodeExact (p : Raw) (i : Fin 32) (x : Fin 4 → Fin 128) (c : Fin 129)
    (a : Payload) (u : Fin 32 → Fin 128) (s : Finset (Fin 32))
    (d : Device) (scale : Word) (m : Meta (.inl .q4_1)) (lo hi : ℤ) :
    contributionParts d scale a m lo hi = (d.mul (d.mul scale (d.widen m.1.primary)) (d.integer (lo+hi)),
      some (d.mul (d.mul scale (d.widen m.1.secondary)) (d.integer (activationTotal a)))) ∧
    (∀ f : Linear, base (.inl f) = .direct → linearLane f p i = (byte (p i)).toInt) ∧
    (∀ f : Linear, base (.inl f) = .uniform →
      linearLane f p i = ((uniformField f p i).1 : ℤ) - (uniformField f p i).2) ∧
    (let w := packBytes (byte (x 0)) (byte (x 1)) (byte (x 2)) (byte (x 3))
     let out := fun j => byte (x j) - byte c
     ((w ||| 0x80808080) - BitVec.ofNat 32 c * 0x01010101) ^^^ 0x80808080 =
       packBytes (out 0) (out 1) (out 2) (out 3)) ∧
    (∀ j, (byte (x j) - byte c).toInt = (x j : ℤ) - c) ∧
    (∑ j ∈ s, (a j).toInt * ((u j : ℤ) - c)) =
      (∑ j ∈ s, (a j).toInt * (u j : ℤ)) - (c : ℤ) * ∑ j ∈ s, (a j).toInt ∧
    |∑ j ∈ s, (a j).toInt * (u j : ℤ)| ≤ 524288 ∧
    |(c : ℤ) * ∑ j ∈ s, (a j).toInt| ≤ 524288 ∧
    |∑ j ∈ s, (a j).toInt * ((u j : ℤ) - c)| ≤ 524288 := by
  have ha (j) : |(a j).toInt| ≤ 128 := abs_le.mpr ⟨(a j).le_toInt, by have := (a j).toInt_lt; omega⟩
  have hc : (c : ℤ) ≤ 128 := by have := c.isLt; omega
  have hu (j) : |(u j : ℤ)| ≤ 128 := by have := (u j).isLt; rw [abs_of_nonneg (by positivity)]; omega
  have prod (v : Fin 32 → ℤ) (hv : ∀ j, |v j| ≤ 128) : |∑ j ∈ s, (a j).toInt*v j| ≤ 524288 :=
    sum_bound _ s 16384 fun j => (abs_mul ..).trans_le
      (mul_le_mul (ha j) (hv j) (abs_nonneg _) (by decide))
  refine ⟨rfl, ?_, ?_, packed_center x c, ?_, ?_, prod _ hu, ?_, prod _ (fun j => ?_)⟩
  · have signed : ∀ b : Fin 256, (if b.val < 128 then (b.val : ℤ) else b.val-256) = (byte b).toInt := by
      decide +kernel
    intro f hf
    cases f <;> simp [base, physical] at hf <;> exact signed (p i)
  · intro f hf
    cases f <;> simp [base, physical] at hf <;> rfl
  · intro j
    have hx := (x j).isLt
    have repr : byte (x j) - byte c = BitVec.ofInt 8 ((x j : ℤ) - c) := by
      rw [BitVec.sub_eq_add_neg, Int.sub_eq_add_neg, BitVec.ofInt_add, BitVec.ofInt_neg]
      rfl
    rw [repr]
    apply BitVec.toInt_ofInt_eq_self (by decide) <;> norm_num <;> omega
  · simp only [mul_sub, sum_sub_distrib, mul_sum]
    congr 1
    exact sum_congr rfl fun j _ => mul_comm ..
  · rw [abs_mul, abs_of_nonneg (by positivity : 0 ≤ (c : ℤ))]
    exact mul_le_mul hc (sum_bound _ s 128 ha) (abs_nonneg _) (by decide)
  · have := (u j).isLt
    exact abs_le.mpr ⟨by omega, by omega⟩

/-- Byte deposits of the four one-bit and four two-bit high planes. -/
def scatter5 (h : ℕ) := ((h &&& 15) * 0x02040810) &&& 0x10101010

/-- Four consecutive two-bit fields in the low two bits of successive bytes. -/
def scatter6 (h : ℕ) :=
  let y := (h ||| (h <<< 12)) &&& 0x000f000f
  (y ||| (y <<< 6)) &&& 0x03030303

private def byteN (w j : ℕ) := (w >>> (8*j)) % 256

private def highNib (b : Fin 256) (n : Fin 32) : Fin 16 :=
  Fin.ofNat 16 (b.val / 2^(4*(n.val/4%2)))

/-- S2 scatters reconstruct the physical high planes in both halves. Q3 adds its set-bit
offset before subtracting four. Q6 preserves two independently scaled signed K16 dots. -/
theorem splitBitplaneDecodeExact (p : Raw) (i : Fin 32) (d : Device) (a : Payload)
    (scale : Word) (m : Meta (.inl .q6_K)) (lo hi : ℤ) :
    (∀ h : Fin 16, ∀ j : Fin 4, byteN (scatter5 h) j = 16*(h.val / 2^j.val % 2)) ∧
    (∀ h : Fin 256, ∀ j : Fin 4, byteN (scatter6 h) j = h.val / 2^(2*j.val) % 4) ∧
    (∀ l : Fin 16, ∀ h : Fin 4, l.val ||| (h.val <<< 4) = l.val + 16*h.val) ∧
    (let n := i.val
     let low := (p (n%16)).val / 2^(4*(n/16)) % 16
     let high := fun off => byteN (scatter5 (highNib (p (off+n/8)) i)) (n%4)
     linearLane .q5_0 p i = (low : ℤ) + high 16 - 16 ∧
     linearLane .q5_1 p i = (low : ℤ) + high 16 ∧ linearLane .q5_K p i = (low : ℤ) + high 16 ∧
     linearLane .q3_K p i = ((p (4*(n/16)+n%4)).val / 2^(2*(n/4%4)) % 4 : ℕ) +
       ((high 8 / 4 : ℕ) : ℤ) - 4 ∧
     linearLane .q6_K p i = (low : ℤ) + 16*byteN (scatter6 (p (16+n/4))) (n%4) - 32 ∧
     16*(n/16) + 4*(n/4%4) + n%4 = n) ∧
    contributionParts d scale a m lo hi =
      (d.mul scale (d.add (d.mul (d.mul (d.widen m.1.primary)
        (d.integer (m.1.secondary.extractLsb' 0 8).toInt)) (d.integer lo))
        (d.mul (d.mul (d.widen m.1.primary) (d.integer (m.1.secondary.extractLsb' 8 8).toInt))
        (d.integer hi))), none) := by
  have five : ∀ h : Fin 16, ∀ j : Fin 4, byteN (scatter5 h) j = 16*(h.val / 2^j.val % 2) := by
    decide +kernel
  have six : ∀ h : Fin 256, ∀ j : Fin 4, byteN (scatter6 h) j = h.val / 2^(2*j.val) % 4 := by
    decide +kernel
  have sel : ∀ r : Fin 8, ∀ b : Fin 256,
      (b.val / 2^(4*(r.val/4%2)) % 16) / 2^(r.val%4) % 2 = b.val / 2^r.val % 2 := by
    decide +kernel
  have hb (off : ℕ) : byteN (scatter5 (highNib (p (off+i.val/8)) i)) (i.val%4) =
      16*((p (off+i.val/8)).val / 2^(i.val%8) % 2) := by
    rw [five _ (⟨i.val%4, by omega⟩ : Fin 4)]
    have h := sel ⟨i.val%8, by omega⟩ (p (off+i.val/8))
    simpa only [highNib, Fin.ofNat, show i.val%8/4%2 = i.val/4%2 by omega,
      show i.val%8%4 = i.val%4 by omega] using congrArg (16 * ·) h
  refine ⟨five, six, by decide +kernel, ?_, rfl⟩
  dsimp only
  rw [hb 16, hb 8, six _ (⟨i.val%4, by omega⟩ : Fin 4)]
  let low := (p (i.val%16)).val / 2^(4*(i.val/16)) % 16
  let bit := (p (16+i.val/8)).val / 2^(i.val%8) % 2
  have castSum : ((low + 16*bit : ℕ) : ℤ) = (low : ℤ) + ↑(16*bit : ℕ) := Nat.cast_add ..
  refine ⟨congrArg (· - 16) castSum, castSum, castSum, ?_, rfl, by omega⟩
  let b := (p (8+i.val/8)).val / 2^(i.val%8) % 2
  have eqBit : 4*(b : ℤ) = ((16*b/4 : ℕ) : ℤ) := by omega
  exact congrArg (fun v : ℤ => ((_ : ℕ) : ℤ) + v - 4) eqBit

/-- The three register-LUT sources. -/
inductive Lut where
  | iq4NL | iq4XS | mxfp4
  deriving DecidableEq

/-- Source indexing the scale contract as well as the nibble interpretation. -/
def Lut.format : Lut → Lookup
  | .iq4NL => .iq4_NL
  | .iq4XS => .iq4_XS
  | .mxfp4 => .mxfp4

/-- Four little-endian constant registers. -/
def lutWords (f : Lut) : Fin 4 → ℕ :=
  if f = .mxfp4 then ![0x03020100,0x0c080604,0xfdfeff00,0xf4f8fafc]
  else ![0xbfad9881,0xf6eaddcf,0x26190d01,0x71594535]

/-- Table in signed source nibble order, including both MXFP4 zero codes. -/
def lutValue (f : Lut) : Fin 16 → ℤ :=
  if f = .mxfp4 then ![0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12]
  else ![-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]

private def digits (radix : ℕ) (v : Fin 4 → ℕ) :=
  v 0 + radix*(v 1 + radix*(v 2 + radix*v 3))

private theorem digit_at {r : ℕ} (hr : 0 < r) (v : Fin 4 → ℕ) (hv : ∀ j, v j < r) (j : Fin 4) :
    digits r v / r^j.val % r = v j := by
  have pop (x y : ℕ) (h : x < r) : (x + r*y)/r = y := by simp [Nat.add_mul_div_left _ _ hr, Nat.div_eq_of_lt h]
  fin_cases j <;> simp [digits, pow_succ, ← Nat.div_div_eq_div_mul, pop _ _ (hv _), Nat.mod_eq_of_lt (hv _)]

/-- AMD numbers bytes of the second source first and consumes one selector byte per lane.
CUDA byte_perm numbers the first operand first and consumes a selector nibble per lane. -/
inductive PermISA where
  | amd | nvidia
  deriving DecidableEq

private def radix : PermISA → ℕ
  | .amd => 256
  | .nvidia => 16

private def permIndex (isa : PermISA) (v : Fin 4 → ℕ) (j : Fin 4) :=
  digits (radix isa) v / (radix isa)^j.val % (radix isa) % 8

private def mux (isa : PermISA) (x y : Fin 4 → ℕ) (idx : ℕ) :=
  let j := Fin.ofNat 4 idx
  match isa with
  | .amd => if idx < 4 then y j else x j
  | .nvidia => if idx < 4 then x j else y j

private def permute (isa : PermISA) (lo hi sel : Fin 4 → ℕ) (j : Fin 4) :=
  let idx := permIndex isa sel j
  match isa with
  | .amd => mux .amd hi lo idx
  | .nvidia => mux .nvidia lo hi idx

/-- Look up both eight-entry banks, then select a bank in each output lane. -/
def lutNetwork (isa : PermISA) (f : Lut) (codes : Fin 4 → Fin 16) (j : Fin 4) : ℤ :=
  let bytes := fun w (l : Fin 4) => byteN (lutWords f w) l
  let bank := fun a b => permute isa (bytes a) (bytes b) (fun l => (codes l).val % 8)
  (byte (permute isa (bank 0 1) (bank 2 3) (fun l => l.val + 4*((codes l).val/8)) j)).toInt

private theorem perm_at (isa : PermISA) (lo hi sel : Fin 4 → ℕ) (hs : ∀ i, sel i < 8) (j : Fin 4) :
    permute isa lo hi sel j = (if sel j < 4 then lo else hi) (Fin.ofNat 4 (sel j)) := by
  have idx : permIndex isa sel j = sel j := by
    have hr : 8 ≤ radix isa := by cases isa <;> decide
    rw [permIndex, digit_at (by omega) _ (fun i => (hs i).trans_le hr), Nat.mod_eq_of_lt (hs j)]
  cases isa <;> simp only [permute, mux, idx] <;> split <;> rfl

private def nibCode (p : Raw) (i : Fin 32) :=
  Fin.ofNat 16 ((p (i.val%16)).val / 2^(4*(i.val/16)) % 16)

/-- Both selector encodings implement the source table, at every lane simultaneously.
The contribution graph retains the IQ4_XS coefficient and the native MXFP4 scale word. -/
theorem registerPermutationLUTExact (f : Lut) (codes : Fin 4 → Fin 16) (p : Raw) (i : Fin 32)
    (d : Device) (s : Word) (a : Payload) (xs : Meta (.inr .iq4_XS)) (mx : Meta (.inr .mxfp4))
    (lo hi : ℤ) :
    (∀ isa j, lutNetwork isa f codes j = lutValue f (codes j)) ∧
    lookupLane f.format p i = lutValue f (nibCode p i) ∧
    contributionParts d s a xs lo hi =
      (d.mul (d.mul s (d.mul (d.widen xs.1.primary)
        (d.integer (((xs.1.secondary.toNat % 64 : ℕ) : ℤ)-32)))) (d.integer (lo+hi)), none) ∧
    contributionParts d s a mx lo hi =
      (d.mul (d.mul s (mx.1.primary ++ (0 : BitVec 16))) (d.integer (lo+hi)), none) := by
  refine ⟨?_, ?_, rfl, rfl⟩
  · intro isa j
    have hs (l : Fin 4) : l.val + 4*((codes l).val/8) < 8 := by have := (codes l).isLt; omega
    have same : Fin.ofNat 4 (j.val + 4*((codes j).val/8)) = j := Fin.ext (by simp [Fin.ofNat])
    simp only [lutNetwork, perm_at _ _ _ _ hs, same]
    have check : ∀ n : Fin 16, ∀ l : Fin 4,
        let b := fun u v : Fin 4 => byteN (lutWords f (if n.val%8 < 4 then u else v)) (n.val%8%4)
        (byte (if l.val+4*(n.val/8) < 4 then b 0 1 else b 2 3)).toInt = lutValue f n := by
      cases f <;> decide +kernel
    have result := check (codes j) j
    dsimp only at result
    split <;> rename_i h <;> simp only [h, ↓reduceIte] at result <;>
      rw [perm_at _ _ _ _ (fun l => Nat.mod_lt _ (by decide))] <;>
      split <;> rename_i hb <;> simpa only [hb, ↓reduceIte, Fin.ofNat] using result
  · let n := nibCode p i
    have table (w : ℕ) (g : Fin 16 → ℤ) (h : ∀ k : Fin 16,
        (let b := byteN w (k.val%16); if b < 128 then (b : ℤ) else b-256) = g k) :=
      h n
    cases f
    · exact table 0x7159453526190d01f6eaddcfbfad9881 _ (by decide +kernel)
    · exact table 0x7159453526190d01f6eaddcfbfad9881 _ (by decide +kernel)
    · exact table 0xf4f8fafcfdfeff000c08060403020100 _ (by decide +kernel)

/-- Grid sign representation, selected before table placement. -/
inductive SignRule where
  | parity | explicit | signedGrid
  deriving DecidableEq

/-- The seven S4 sources use three distinct sign conventions. -/
def gridRule : Lookup → Option SignRule
  | .iq3_XXS | .iq2_XS | .iq2_XXS => some .parity
  | .iq3_S | .iq2_S => some .explicit
  | .iq1_S | .iq1_M => some .signedGrid
  | _ => none

/-- Restore bit seven by folding the low seven bits with XOR. -/
def parityMask (s : Fin 256) :=
  let a := s.val % 128
  let b := a ^^^ (a >>> 4)
  let c := b ^^^ (b >>> 2)
  a + 128*((c ^^^ (c >>> 1)) % 2)

private def pop8 (s : ℕ) := (List.range 8).countP s.testBit

/-- Bytewise modular sign selection. Signed IQ1 grid bytes pass through unchanged. -/
def gridLane (rule : SignRule) (b : BitVec 8) (s : Fin 256) (i : Fin 8) : BitVec 8 :=
  let neg := match rule with
    | .parity => (parityMask s).testBit i
    | .explicit => s.val.testBit i
    | .signedGrid => false
  if neg then 0-b else b

/-- Register, shared-memory and cache-backed readers of legal table addresses. -/
inductive Placement where
  | registers | shared | cache
  deriving DecidableEq

/-- Grid families with independently sized dictionaries. -/
inductive Grid where
  | iq3XXS | iq3S | iq2XXS | iq2XS | iq2S | iq1S | iq1M

/-- Lookup source owning the dictionary. -/
def Grid.format : Grid → Lookup
  | .iq3XXS => .iq3_XXS
  | .iq3S => .iq3_S
  | .iq2XXS => .iq2_XXS
  | .iq2XS => .iq2_XS
  | .iq2S => .iq2_S
  | .iq1S => .iq1_S
  | .iq1M => .iq1_M

/-- Byte extent of the physical dictionary. IQ1_M shares the IQ1_S dictionary. -/
def Grid.bytes : Grid → ℕ
  | .iq3XXS => 1024
  | .iq3S | .iq2XXS => 2048
  | .iq2XS => 4096
  | .iq2S => 8192
  | .iq1S | .iq1M => 16384

/-- Linear byte address within a four- or eight-lane codeword. -/
def Grid.address (g : Grid) (p : Raw) (i : Fin 32) :=
  let n := i.val
  let j := n/8
  let a := (p j).val
  let bits := fun (x s w : ℕ) => x / 2^s % 2^w
  match g with
  | .iq3XXS => 4*(p (n/4)).val + n%4
  | .iq3S => 4*((p (n/4)).val + 256*bits (p 8) (n/4) 1) + n%4
  | .iq2XXS => 8*a+n%8
  | .iq2XS => 8*(a+256*bits (p 4) j 1)+n%8
  | .iq2S => 8*(a+256*bits (p 4) (2*j) 2)+n%8
  | .iq1S => 8*(a+256*bits ((p 4).val + 256*(p 5).val) (3*j) 3)+n%8
  | .iq1M => 8*(a+256*bits (p (4+j/2)) (4*(j%2)) 3)+n%8

private theorem address_lt (g : Grid) (p : Raw) (i : Fin 32) : g.address p i < g.bytes := by
  have := (p (i.val/8)).isLt
  have := (p (i.val/4)).isLt
  cases g <;> simp only [Grid.address, Grid.bytes] <;> omega

section GridSources

open private iq3xxsBytes iq3sBytes iq2xxsBytes iq2xsBytes iq2sBytes iq1sBytes
  lookupByte rawValues signedLane signByte from MLResearch.MI50UnpackAmortizationAndSlab

/-- Canonical dictionary byte from the checked native tables. -/
def Grid.table (g : Grid) (k : ℕ) : ℕ := match g with
  | .iq3XXS => (iq3xxsBytes k).val
  | .iq3S => (iq3sBytes k).val
  | .iq2XXS => (iq2xxsBytes k).val
  | .iq2XS => (iq2xsBytes k).val
  | .iq2S => (iq2sBytes k).val
  | .iq1S | .iq1M => (iq1sBytes k).val

/-- Stored sign byte before parity reconstruction, or zero for a signed grid. -/
def Grid.signs (g : Grid) (p : Raw) (i : Fin 32) : Fin 256 := match g with
  | .iq3XXS => p (8+i.val/8)
  | .iq3S => p (9+i.val/8)
  | .iq2XXS => p (4+i.val/8)
  | .iq2XS | .iq2S => p (5+i.val/8)
  | .iq1S | .iq1M => 0

private theorem grid_reference (g : Grid) (p : Raw) (i : Fin 32) :
    (gridLane ((gridRule g.format).getD .signedGrid) (byte (g.table (g.address p i)))
      (g.signs p i) ⟨i.val%8, by omega⟩).toInt = lookupLane g.format p i := by
  let b := lookupByte g.format p i
  have stored : g.table (g.address p i) = b.val := by cases g <;> rfl
  have signed : ∀ x ∈ rawValues g.format, ∀ v : Bool,
      (if (gridRule g.format).getD .signedGrid = .signedGrid then byte x
       else if v then 0-byte x else byte x).toInt = signedLane g.format x v := by
    cases g <;> decide +kernel
  have hv := signed _ b.property ((signByte g.format p (i.val/8)).testBit (i.val%8))
  rw [stored]
  cases g <;> exact hv

end GridSources

/-- Correct readers agree for every legal address. The sign proof is byte-local, including
even parity and explicit signs. IQ1_M keeps the four signed subgroup sums and their qh flags. -/
theorem gridSignAndPlacementExact (g : Grid) (p : Raw) (i : Fin 32)
    (read : Placement → ℕ → BitVec 8) (hr : ∀ t k, k < g.bytes → read t k = byte (g.table k))
    (s : Fin 256) (d : Device)
    (a : Payload) (m : Meta (.inr .iq1_M)) (scale : Word) (lo hi : ℤ) :
    g.address p i < g.bytes ∧
    (∀ t, (gridLane ((gridRule g.format).getD .signedGrid) (read t (g.address p i))
      (g.signs p i) ⟨i.val%8, by omega⟩).toInt = lookupLane g.format p i) ∧
    parityMask s % 128 = s.val % 128 ∧ pop8 (parityMask s) % 2 = 0 ∧
    (∀ x : Fin 128, (0 - byte x).toInt = -(x : ℤ)) ∧
    (let q := fun g : Fin 4 => ∑ l : Fin 8, (a ⟨8*g.val+l.val, by omega⟩).toInt
     let flags : BitVec 16 := m.2
     let term := fun g : Fin 4 => d.mul (if flags.getLsbD (4*g.val+3) then 0xbe000000 else 0x3e000000)
       (d.integer (q g))
     (contributionParts d scale a m lo hi).2 = some (d.mul scale (d.add
       (d.mul (d.add (term 0) (term 1)) (d.widen m.1.primary))
       (d.mul (d.add (term 2) (term 3)) (d.widen m.1.secondary))))) := by
  have parity : ∀ v : Fin 256, parityMask v % 128 = v.val % 128 ∧ pop8 (parityMask v) % 2 = 0 := by
    decide +kernel
  exact ⟨address_lt .., fun t => by rw [hr _ _ (address_lt ..)]; exact grid_reference ..,
    (parity s).1, (parity s).2, by decide +kernel, rfl⟩

/-- Strip addresses form a bijection at any positive width. Loading a live entry preserves
its typed metadata, its payload and the reference integer interpretation of every byte. -/
theorem slabRoundTripAllSources {f : Source} (mat : Matrix f) (start k : ℕ) {width : ℕ}
    (c : Fin width) :
    (∃ e : ℕ × Fin width ≃ ℕ, ∀ b j, e (b,j) = b*width + j.val) ∧
    published mat start width (k*width+c) = decodeEntry mat k (start+c) ∧
    ∀ i, ((published mat start width (k*width+c)).1 i).toInt =
      decodeLane f (mat.payload (k*mat.pitch+(start+c))) i := by
  have hw := Nat.zero_lt_of_lt c.isLt
  refine ⟨⟨⟨fun p => p.1*width+p.2.val, fun v => (v/width, ⟨v%width, Nat.mod_lt _ hw⟩),
    ?_, fun v => Nat.div_add_mod' ..⟩, fun _ _ => rfl⟩, prepared_slab_load_eq_decode ..⟩
  rintro ⟨b,j⟩
  apply Prod.ext
  · simp [Nat.mul_comm b width, Nat.mul_add_div hw, Nat.div_eq_of_lt j.isLt]
  · exact Fin.ext (by simp [Nat.mod_eq_of_lt j.isLt])

/-- Wave64 accumulator words cover the 16 by 16 result tile exactly once. -/
def wmmaCoord : Fin 64 × Fin 4 ≃ Fin 16 × Fin 16 where
  toFun | (l,e) => (⟨4*e.val+l.val/16, by omega⟩, ⟨l.val%16, by omega⟩)
  invFun | (r,c) => (⟨16*(r.val%4)+c.val, by omega⟩, ⟨r.val/4, by omega⟩)
  left_inv := by rintro ⟨l,e⟩; apply Prod.ext <;> apply Fin.ext <;> dsimp <;> omega
  right_inv := by rintro ⟨r,c⟩; apply Prod.ext <;> apply Fin.ext <;> dsimp <;> omega

/-- Warp32 accumulator words cover the 16 by 8 result tile exactly once. -/
def mmaCoord : Fin 32 × Fin 4 ≃ Fin 16 × Fin 8 where
  toFun | (l,e) => (⟨8*(e.val/2)+l.val/4, by omega⟩, ⟨2*(l.val%4)+e.val%2, by omega⟩)
  invFun | (r,c) => (⟨4*(r.val%8)+c.val/2, by omega⟩, ⟨2*(r.val/8)+c.val%2, by omega⟩)
  left_inv := by rintro ⟨l,e⟩; apply Prod.ext <;> apply Fin.ext <;> dsimp <;> omega
  right_inv := by rintro ⟨r,c⟩; apply Prod.ext <;> apply Fin.ext <;> dsimp <;> omega

/-- The signed K32 MMA with the other sixteen weight bytes zeroed. -/
def maskedMma (a b : Payload) (h : Fin 2) :=
  ∑ i : Fin 32, (a i).toInt * (if i.val/16 = h.val then (b i).toInt else 0)

/-- One signed byte in the wave64 LDS tile, viewed at its swizzled physical address. -/
def wmmaByte (rows : ℕ → Payload) (stage address bank : ℕ) (j : Fin 16) : Int8 :=
  let row := address ^^^ stage
  let half := (bank ^^^ (row/4%2))%2
  rows row ⟨16*half+j.val, by dsimp [half]; omega⟩

/-- Signed WMMA K16 with zero initial accumulator, reading both swizzled operands. -/
def wmmaHalf (a b : ℕ → Payload) (stage row col : ℕ) (h : Fin 2) :=
  let load := fun rows k j => wmmaByte rows stage (k ^^^ stage) (h.val ^^^ (k/4%2)) j
  (0 : ℤ) + ∑ j, (load a row j).toInt * (load b col j).toInt

private theorem wmma_half_eq (a b : ℕ → Payload) (stage row col : ℕ) (h : Fin 2) :
    wmmaHalf a b stage row col h = mathHalf (a row) (b col) h := by
  simp only [wmmaHalf, wmmaByte, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero, Nat.mod_eq_of_lt h.isLt,
    zero_add, mathHalf]

/-- Two fresh K16 accumulators or two zero-masked K32 fragments retain both halves.
The coordinate permutations assign each result one owner. All intermediate integer trees fit. -/
theorem integerEngineK32Exact (a b : Payload) :
    Function.Bijective wmmaCoord ∧ Function.Bijective mmaCoord ∧
    (∀ A B stage r c h, wmmaHalf A B stage r c h = mathHalf (A r) (B c) h) ∧
    (∀ h, machineHalf a b h = mathHalf a b h ∧ maskedMma a b h = mathHalf a b h) ∧
    machineHalf a b 0 + machineHalf a b 1 = ∑ i, (a i).toInt*(b i).toInt ∧
    ∀ (s : Finset (Fin 32)) (t : CanonicalDecodeDAGAndExactMoE.DotTree s),
      let v := t.value (fun i => (a i).toInt) (fun i => (b i).toInt)
      |v| ≤ 524288 ∧ (t.machine 32 (fun i => (a i).toInt) (fun i => (b i).toInt)).toInt = v := by
  obtain ⟨half,full,bound⟩ := packed_dot4_halves_exact a b
  refine ⟨wmmaCoord.bijective, mmaCoord.bijective, wmma_half_eq, fun h => ⟨half h, ?_⟩, full,
    fun s t => ⟨(bound s t).1, (bound s t).2.1⟩⟩
  unfold maskedMma
  rw [Fin.sum_univ_add (a := 16) (b := 16)]
  have low (i : Fin 16) : i.val/16 = 0 := Nat.div_eq_of_lt i.isLt
  fin_cases h <;> simp [low, mathHalf, Fin.castAdd, Fin.castLE, Fin.addNat, Nat.add_comm 16]

/-- Congruence of both rounded words at the published operation boundaries, for every
source and both commit orders. A slab and packed-dot implementation realizes the premises. -/
theorem contributionWordCongruence {f : Source} {d e : Device} {s t : Word} {a b : Payload}
    {m n : Meta f} {lo hi lo' hi' : ℤ} (ops : d = e) (scales : s = t) (lanes : ∀ j, a j = b j)
    (metadataEq : m = n) (left : lo = lo') (right : hi = hi') (v : Visit f) (acc : Word) :
    contributionParts d s a m lo hi = contributionParts e t b n lo' hi' ∧
    visitParts d true v = visitParts d false v ∧ visitWord d true v acc = visitWord d false v acc := by
  exact ⟨by rw [ops, scales, funext lanes, metadataEq, left, right], contribution_words_eq ..⟩

/-- An injective write address rules out interference. At each live destination, inverse
placement restores the serial row program, including its seed, merges and epilogue. -/
theorem batchGatherRowWordExact {f : Source} {rows batch cols : ℕ} (d : Device)
    (row : Fin batch → Fin rows) (place : Fin batch ≃ Fin batch)
    (serial : Fin rows → Fin cols → Program f) (gathered : Fin batch → Fin cols → Program f)
    (same : ∀ i j, gathered i j = serial (row i) j) :
    Function.Injective (fun k : Fin batch × Fin cols => (place k.1,k.2)) ∧
    ∀ i j, (gathered (place.symm (place i)) j).run d true = (serial (row i) j).run d false := by
  refine ⟨?_, ?_⟩
  · rintro ⟨i,j⟩ ⟨k,l⟩ h
    change (place i,j) = (place k,l) at h
    exact Prod.ext (place.injective (Prod.mk.inj h).1) (Prod.mk.inj h).2
  intro i j
  rw [place.symm_apply_apply, same, exact_slab_substitution]

/-- Q8 fixture bytes. The extrema 127 occupy different lanes in the two operands. -/
def witnessActivation : Payload := fun i => if i = 0 then 1 else if i = 1 then 127 else 0

private def q8Raw (z : ℤ) : Raw := fun i =>
  if i = 0 then Fin.ofNat 256 (z % 256).toNat else if i = 2 then 127 else 0

private def q8Dot (z : ℤ) := ∑ i, (witnessActivation i).toInt * linearLane .q8_0 (q8Raw z) i

private def q8Term (weightScale actScale : ℚ) (dot : ℤ) :=
  roundBinary32 (roundBinary32 (actScale * weightScale) * (dot : ℚ))

/-- The common 160 contribution values; both evaluations use unit alpha, zero beta and no bias. -/
def q8Blocks : List ℚ := (List.range 160).map fun i =>
  if i = 0 then 2^24 else if i = 10 then 1 else if i = 11 then -(2^24) else 0

/-- Replay a prepared row directly from its signed lane vectors and per-block scales. -/
private def realizedQ8 (i : ℕ) :=
  if i = 0 then q8Term 32768 512 (q8Dot 1)
  else if i = 10 then q8Term 1 1 (q8Dot 1)
  else if i = 11 then q8Term 32768 512 (q8Dot (-1)) else q8Term 1 1 (q8Dot 0)

/-- One legal Q8_0 projection has equal signed dots and block words but two final words. -/
theorem pinnedQ8RowTreesDisagree :
    q8Dot 1 = 1 ∧ q8Dot (-1) = -1 ∧ q8Dot 0 = 0 ∧
    q8Term 32768 512 (q8Dot 1) = 2^24 ∧ q8Term 1 1 (q8Dot 1) = 1 ∧
    q8Term 32768 512 (q8Dot (-1)) = -(2^24) ∧ q8Term 1 1 (q8Dot 0) = 0 ∧
    q8Blocks = (List.range (5120/32)).map realizedQ8 ∧
    CanonicalDecodeDAGAndExactMoE.signedValue (-14)
      ((false, .normal 29 0) : CanonicalDecodeDAGAndExactMoE.Half) = 32768 ∧
    q8Blocks.length = 5120/32 ∧
    (pinned (.inl .q8_0) .mi50 .gemv).tree = .contiguous 16 ∧
    (pinned (.inl .q8_0) .rtx3090 .gemv).tree = .contiguous 4 ∧
    passes 160 16 = 10 ∧ passes 160 4 = 40 ∧
    CanonicalDecodeDAGAndExactMoE.rnFold ((q8Blocks.drop 10).take 10) = -16777215 ∧
    rnWord (partitionFold 16 q8Blocks) = 0x3f800000 ∧ rnWord (partitionFold 4 q8Blocks) = 0 := by
  repeat' apply And.intro
  all_goals decide +kernel

/-! ## Certified finite dispatch -/

/-- Integer execution and fragment layout of a candidate. -/
inductive Engine where
  | reference | dot4 | wmma | mma
  deriving DecidableEq

/-- Static plan requirements, including its stable tie-break key. -/
structure Plan where
  /-- Fused or slab schedule with its base decoder. -/
  schedule : Schedule
  /-- Signed integer execution engine. -/
  engine : Engine
  /-- Output rows per full tile. -/
  mt : ℕ
  /-- Output columns per full tile. -/
  nt : ℕ
  /-- Engine whose fragment layout the plan implements. -/
  layout : Engine
  /-- Storage supplying any grid lookups. -/
  table : Placement
  /-- Weight staging schedule. -/
  staging : Staging
  /-- Required temporary bytes. -/
  workspace : ℕ
  /-- Reduction tree implemented by the plan. -/
  orderedTree : TreeId
  /-- Final operations implemented by the plan. -/
  epilogue : Epilogue
  /-- Stable secondary ordering key. -/
  stableId : ℕ
  deriving DecidableEq

/-- Scalar interpreter plan with one output per tile and no temporary allocation. -/
def reference (c : Case) : Plan :=
  ⟨.fused (base c.source), .reference, 1, 1, .reference, .cache, .register, 0, c.tree, c.epilogue, 0⟩

/-- Physical qualification for full tiles, a compatible ISA/layout and a bounded workspace. -/
def Qualified (c : Case) (p : Plan) : Prop :=
  (p.schedule = .fused (base c.source) ∨ p.schedule = .slabUnpackOnce (base c.source)) ∧
  (p.engine = .wmma → c.arch = .xtx) ∧ (p.engine = .mma → c.arch = .rtx3090) ∧
  p.layout = p.engine ∧ 0 < p.mt ∧ 0 < p.nt ∧ p.mt ∣ c.m ∧ p.nt ∣ c.n ∧
  p.workspace ≤ c.workspace ∧ p.orderedTree = c.tree ∧ p.epilogue = c.epilogue

/-- Plan execution observed at every input of the case's numerical contract. -/
def execute {α : Type*} (ref : α → Word) (impl : Plan → α → Word) (p : Plan) :=
  if p.engine = .reference then ref else impl p

/-- Filter a finite search space by physical qualification and word equality. The built-in
reference guarantees a minimum of (cost, stable ID) even when every optimized plan fails. -/
theorem certifiedDispatchTotalSoundOptimal {α : Type*} (c : Case) (candidates : Finset Plan)
    (d : Device) (program : α → Program c.source) (impl : Plan → α → Word) (cost : Plan → ℚ)
    (resourceCheck : Case → Plan → Prop) (bounded : resourceCheck c (reference c)) :
    let ref := fun input => (program input).run d false
    ∃ p ∈ insert (reference c) candidates, Qualified c p ∧ resourceCheck c p ∧ execute ref impl p = ref ∧
      ∀ q ∈ insert (reference c) candidates, Qualified c q → resourceCheck c q → execute ref impl q = ref →
        toLex (cost p,p.stableId) ≤ toLex (cost q,q.stableId) := by
  classical
  intro ref
  let feasible := (insert (reference c) candidates).filter
    fun p => Qualified c p ∧ resourceCheck c p ∧ execute ref impl p = ref
  have hr : reference c ∈ feasible := mem_filter.mpr ⟨mem_insert_self ..,
    by simp [Qualified, reference], bounded, by simp [reference, execute]⟩
  obtain ⟨p, hp, best⟩ := feasible.exists_min_image (fun q => toLex (cost q,q.stableId)) ⟨_,hr⟩
  obtain ⟨mem, qual, physicalOK, sound⟩ := mem_filter.mp hp
  exact ⟨p, mem, qual, physicalOK, sound,
    fun q h qh physicalQ qs => best q (mem_filter.mpr ⟨h,qh,physicalQ,qs⟩)⟩

/-- The public success flag propagates the exact-overlay failure. Register staging at the
physical ID passes this guard and remains subject to the plan's separate word certificate. -/
theorem pinnedQ20DenseAdmissionFailure :
    physical (.inl .q2_0) = 26 ∧ payloadBytes 26 = 8 ∧ policy 26 = 0 ∧
    overlay (policy 26) = (.t3,.asyncAll) ∧
    dispatch (pinned (.inl .q2_0) .rtx3090 .prefill) = .error (.payload 26 8 .t3 .asyncAll) ∧
    (dispatch (pinned (.inl .q2_0) .rtx3090 .prefill)).isOk = false ∧
    denseAdmission 26 .t3 .register = .ok ⟨.rtx3090,26,.imma .t3 .register⟩ := by
  decide +kernel

/-! ## Resource times and integer crossovers -/

/-- Independently priced resources in one phase. -/
inductive Resource where
  | memory | cache | vector | matrix | shared
  deriving DecidableEq

instance : Fintype Resource := ⟨{.memory,.cache,.vector,.matrix,.shared}, fun r => by cases r <;> decide⟩

/-- Work debits before division by effective rates. Dot and unpack share vector issue. -/
structure Work where
  /-- Off-chip memory traffic in bytes. -/
  externalBytes : ℚ
  /-- Cache traffic in bytes. -/
  cacheBytes : ℚ
  /-- Vector issue demand from dot operations. -/
  dot : ℚ
  /-- Vector issue demand from lane decoding. -/
  unpack : ℚ
  /-- Matrix issue demand. -/
  matrix : ℚ
  /-- LDS or SMEM service demand. -/
  shared : ℚ

/-- Work charged to each physical service. -/
def Work.demand (w : Work) : Resource → ℚ
  | .memory => w.externalBytes
  | .cache => w.cacheBytes
  | .vector => w.dot + w.unpack
  | .matrix => w.matrix
  | .shared => w.shared

private theorem resourcesLive : (univ : Finset Resource).Nonempty := ⟨.memory, mem_univ _⟩

/-- Wall time of one phase, assuming overlap across resources. -/
def phaseMax (time : Resource → ℚ) := univ.sup' resourcesLive time

/-- Keep every resource attaining the phase wall time. -/
def bottlenecks (time : Resource → ℚ) := univ.filter fun r => time r = phaseMax time

private theorem label_iff (time : Resource → ℚ) (r : Resource) :
    r ∈ bottlenecks time ↔ ∀ q, time q ≤ time r := by
  simp only [bottlenecks, mem_filter, mem_univ, true_and]
  exact ⟨fun h q => h ▸ le_sup' time (mem_univ q),
    fun h => le_antisymm (le_sup' time (mem_univ r)) (sup'_le _ _ fun q _ => h q)⟩

/-- Serial phases add their individual maxima to the fixed overhead. -/
def phaseModel (h : ℚ) (work : List Work) (rate : Resource → ℚ) :=
  h + (work.map fun w => phaseMax fun r => w.demand r / rate r).sum

/-- All phase labels are attained. Strict separation of interval bounds singles out one
resource. Changing only unpack demand can exchange memory and vector as unique maximizers. -/
theorem resourceBottleneckCertificate (h : ℚ) (work : List Work) (rate : Resource → ℚ)
    (positive : ∀ r, 0 < rate r) (w : Work) (low high : Resource → ℚ)
    (bounds : ∀ r, low r ≤ w.demand r / rate r ∧ w.demand r / rate r ≤ high r) :
    let time := fun r => w.demand r / rate r
    phaseModel h work rate = h + (work.map fun v => phaseMax fun r => v.demand r / rate r).sum ∧
    (∀ r, r ∈ bottlenecks time ↔ ∀ q, w.demand q * rate r ≤ w.demand r * rate q) ∧
    (bottlenecks time).Nonempty ∧
    (∀ r, (∀ q, q ≠ r → high q < low r) → bottlenecks time = {r}) ∧
    (let light : Work := ⟨2,0,1,0,1,0⟩
     let heavy := {light with unpack := 3}
     bottlenecks light.demand = {.memory} ∧ bottlenecks heavy.demand = {.vector}) := by
  intro time
  obtain ⟨m, _, hm⟩ := univ.exists_max_image time resourcesLive
  refine ⟨rfl, fun r => (label_iff time r).trans (forall_congr' fun q =>
    div_le_div_iff₀ (positive q) (positive r)), ⟨m,(label_iff ..).2 (fun q => hm q (mem_univ q))⟩, ?_,
    by decide +kernel⟩
  intro r sep
  have wins (q) (ne : q ≠ r) : time q < time r :=
    ((bounds q).2.trans_lt (sep q ne)).trans_le (bounds r).1
  ext q
  rw [label_iff, mem_singleton]
  exact ⟨fun largest => by by_contra ne; exact (wins q ne).not_ge (largest r),
    fun eqn t => by
      subst q
      by_cases ht : t = r
      · rw [ht]
      · exact (wins t ht).le⟩

/-- Prepared-plane and bulk-coded bytes per K32, including weight metadata. -/
def weightBytes : Source → ℚ × ℚ
  | .inr .iq4_NL => (18, 18)
  | .inl .q8_0 => (34, 34)
  | .inl .q8_1 => (34, 34)
  | .inl .q4_0 => (18, 18)
  | .inl .q4_1 => (20, 20)
  | .inl .q5_0 => (22, 22)
  | .inl .q5_1 => (24, 24)
  | .inl .q6_K => (28, 26.25)
  | .inl .q2_K => (16, 10.5)
  | .inl .q5_K => (24, 22)
  | .inl .q3_K => (16, 13.75)
  | .inl .q4_K => (20, 18)
  | .inl .q8_K => (34, 34)
  | .inr .iq4_XS => (20, 17)
  | .inr .iq2_XXS => (10, 8.25)
  | .inr .iq2_XS => (13, 9.25)
  | .inr .iq3_XXS => (14, 12.25)
  | .inr .iq2_S => (13, 10.25)
  | .inr .iq3_S => (17, 13.75)
  | .inr .iq1_S => (10, 6.25)
  | .inr .iq1_M => (10, 7)
  | .inr .mxfp4 => (17, 17)
  | .inl .q2_0 => (10, 10)

/-- Raw arithmetic GOP/s and read-heavy GB/s for the two-resource weight-only model. -/
def rates : Arch → ℚ × ℚ
  | .mi50 => (47030,806.7)
  | .xtx => (123000,960)
  | .rtx3090 => (327600,873.8)

/-- First positive compute-side multiplicity. -/
def ridge (P B β : ℚ) := max 1 ⌈P*B/(64*β)⌉₊

/-- Literal last column of the audit matrix in MI50/XTX/3090 order. -/
def ridgeManifest : Source → ℕ × ℕ × ℕ
  | .inr .iq4_NL => (17, 37, 106)
  | .inl .q8_0 => (31, 69, 200)
  | .inl .q8_1 => (31, 69, 200)
  | .inl .q4_0 => (17, 37, 106)
  | .inl .q4_1 => (19, 41, 118)
  | .inl .q5_0 => (21, 45, 129)
  | .inl .q5_1 => (22, 49, 141)
  | .inl .q6_K => (24, 53, 154)
  | .inl .q2_K => (10, 22, 62)
  | .inl .q5_K => (21, 45, 129)
  | .inl .q3_K => (13, 28, 81)
  | .inl .q4_K => (17, 37, 106)
  | .inl .q8_K => (31, 69, 200)
  | .inr .iq4_XS => (16, 35, 100)
  | .inr .iq2_XXS => (8, 17, 49)
  | .inr .iq2_XS => (9, 19, 55)
  | .inr .iq3_XXS => (12, 25, 72)
  | .inr .iq2_S => (10, 21, 61)
  | .inr .iq3_S => (13, 28, 81)
  | .inr .iq1_S => (6, 13, 37)
  | .inr .iq1_M => (7, 15, 42)
  | .inr .mxfp4 => (16, 35, 100)
  | .inl .q2_0 => (10, 21, 59)

/-- Entry point of a rising affine competitor in a closed legal tile interval. -/
def tileEntry (l : ℕ) (a b c d : ℚ) := max l (max 1 ⌈(a-c)/(d-b)⌉₊)

/-- Earliest entry among all competing affine tile intervals with a live crossover. -/
def FirstWindow (windows : Finset (ℕ × ℕ)) : Prop :=
  let live := windows.filter fun w => w.1 ≤ w.2
  ∀ h : live.Nonempty, IsLeast {m | ∃ w ∈ windows, w.1 ≤ m ∧ m ≤ w.2}
    ((live.image Prod.fst).min' (h.image _))

private theorem first_window (windows : Finset (ℕ × ℕ)) : FirstWindow windows := by
  let live := windows.filter fun w => w.1 ≤ w.2
  intro h
  let entries := live.image Prod.fst
  let first := entries.min' (h.image _)
  obtain ⟨w,hw,eqn⟩ := mem_image.mp (entries.min'_mem (h.image _))
  have hw' := mem_filter.mp hw
  refine ⟨⟨w,hw'.1,eqn.le,eqn ▸ hw'.2⟩, ?_⟩
  rintro m ⟨v,hv,lo,hi⟩
  exact (entries.min'_le _ (mem_image.mpr ⟨v,mem_filter.mpr ⟨hv,lo.trans hi⟩,rfl⟩)).trans lo

/-- Exact weight-only and affine weak crossover tests, with both slope directions, equal
slopes, and clipping to live tiles. All 69 numeric ridges use bulk-coded bytes. -/
theorem ridgeFirstInteger (P B β a b c d : ℚ) (hP : 0 < P) (hβ : 0 < β) (m l u : ℕ) :
    Fintype.card (Source × Arch) = 69 ∧ (∀ windows, FirstWindow windows) ∧
    (ridge P B β ≤ m ↔ 1 ≤ m ∧ B/β ≤ 64*m/P) ∧
    (b < d → (max 1 ⌈(a-c)/(d-b)⌉₊ ≤ m ↔ 1 ≤ m ∧ a+b*m ≤ c+d*m)) ∧
    (b = d → (a+b*m ≤ c+d*m ↔ a ≤ c)) ∧
    (d < b → (a+b*m ≤ c+d*m ↔ (m : ℚ) ≤ (c-a)/(b-d))) ∧
    (b < d → (tileEntry l a b c d ≤ m ∧ m ≤ u ↔
      l ≤ m ∧ m ≤ u ∧ 1 ≤ m ∧ a+b*m ≤ c+d*m)) ∧
    (∀ s, (ridge (rates .mi50).1 (weightBytes s).2 (rates .mi50).2,
      ridge (rates .xtx).1 (weightBytes s).2 (rates .xtx).2,
      ridge (rates .rtx3090).1 (weightBytes s).2 (rates .rtx3090).2) = ridgeManifest s) ∧
    (∀ s g, 1 < ridge (rates g).1 (weightBytes s).2 (rates g).2 ∧
      ridge (rates g).1 (weightBytes s).2 (rates g).2 ≤ 512) := by
  have rising (h : b < d) : max 1 ⌈(a-c)/(d-b)⌉₊ ≤ m ↔ 1 ≤ m ∧ a+b*m ≤ c+d*m := by
    rw [max_le_iff, Nat.ceil_le, div_le_iff₀ (sub_pos.mpr h)]
    exact and_congr_right' (by constructor <;> intro e <;> linarith)
  refine ⟨by decide +kernel, first_window, ?_, rising, ?_, ?_, ?_, ?_, ?_⟩
  · rw [ridge, max_le_iff, Nat.ceil_le, div_le_iff₀ (by positivity), div_le_div_iff₀ hβ hP]
    exact and_congr_right' (by constructor <;> intro e <;> linarith)
  · rintro rfl
    exact add_le_add_iff_right _
  · intro h
    rw [le_div_iff₀ (sub_pos.mpr h)]
    constructor <;> intro e <;> linarith
  · intro h
    rw [tileEntry, max_le_iff, rising h]
    tauto
  · intro s
    rcases s with f | f <;> cases f <;> decide +kernel
  · intro s g
    rcases s with f | f <;> cases f <;> cases g <;> decide +kernel

/-- Intercept components within one tile residue. -/
structure Setup where
  /-- Fixed staging time. -/
  staging : ℚ
  /-- Fragment preparation time. -/
  fragments : ℚ
  /-- Mandatory half-dot setup. -/
  halfDots : ℚ
  /-- Fixed tail handling. -/
  tail : ℚ
  /-- Fixed epilogue time. -/
  epilogue : ℚ

/-- Fixed time on a given residue. -/
def Setup.total (x : Setup) := x.staging+x.fragments+x.halfDots+x.tail+x.epilogue

/-- Strict matrix crossover, including ties at integer roots and the first positive win. -/
theorem dotMatrixCrossover (dot matrix : Setup) (c d : ℚ) (h : d < c) (m : ℕ) :
    let x := (matrix.total-dot.total)/(c-d)
    (matrix.total+d*m < dot.total+c*m ↔ x < m) ∧
    (max 1 (⌊x⌋+1).toNat ≤ m ↔ 1 ≤ m ∧ matrix.total+d*m < dot.total+c*m) ∧
    ∀ (j k L : ℕ), 0 < L →
      (matrix.total+d*(j+k*L) < dot.total+c*(j+k*L) ↔ (x-j)/L < k) := by
  intro x
  have compareAt (n : ℚ) : matrix.total+d*n < dot.total+c*n ↔ x < n := by
    dsimp [x]
    rw [div_lt_iff₀ (sub_pos.mpr h)]
    constructor <;> intro e <;> linarith
  rw [max_le_iff, Int.toNat_le, compareAt]
  refine ⟨Iff.rfl, and_congr_right' ?_, ?_⟩
  · calc
      ⌊x⌋+1 ≤ (m : ℤ) ↔ ⌊x⌋ < (m : ℤ) := by omega
      _ ↔ x < (m : ℚ) := by exact_mod_cast (Int.floor_lt (a := x) (z := (m : ℤ)))
  · intro j k L hL
    rw [compareAt, div_lt_iff₀ (by exact_mod_cast hL : (0 : ℚ) < L)]
    constructor <;> intro e <;> linarith

/-- Serial unpack fraction using matching time units. -/
def unpackShare (u w R : ℚ) := u/(u+w/R)

/-- Increasing core speed strictly amplifies unpack's share. The MT64 fixture is one
thirty-third, even with a sixteenfold speedup of the core. -/
theorem unpackAmplificationAndMajority {u w R S : ℚ} (hu : 0 < u) (hw : 0 < w)
    (hr : 0 < R) (hs : R < S) :
    unpackShare u w R < unpackShare u w S ∧ (1/2 < unpackShare u w R ↔ w < u*R) ∧
    unpackShare 1 (64*8) 16 = 1/33 := by
  have pos := hr.trans hs
  have ratio (r : ℚ) (p : 0 < r) : unpackShare u w r = (u*r)/(u*r+w) := by
    unfold unpackShare
    field_simp
  rw [ratio R hr, ratio S pos, div_lt_div_iff₀ (by positivity) (by positivity),
    lt_div_iff₀ (by positivity)]
  exact ⟨by nlinarith [mul_pos (mul_pos hu hw) (sub_pos.mpr hs)],
    by constructor <;> intro h <;> linarith, by decide +kernel⟩

/-- The saved repeated unpack exactly pays the slab overhead at the stated first strict
win. With different tiles and rates, the common-period residue law also gives first and
permanent thresholds. -/
theorem slabWinByTileResidue {T Q : ℕ} (hT : 0 < T) (hQ : 0 < Q) (m : ℕ)
    {u H : ℚ} (hu : 0 < u) (hH : 0 ≤ H) (common A B D J : ℚ) :
    (common+u+H < common+passes m T*u ↔ H < ((passes m T : ℚ)-1)*u) ∧
    (H < ((passes m T : ℚ)-1)*u ↔ T*(⌊H/u⌋₊+1)+1 ≤ m) ∧
    (let L := T.lcm Q
     let adv := fun n : ℕ => passes n T*A-passes n Q*B+n*D-J
     GlobalThresholds (fun n => 0 < adv n) L ∧
       ∀ j k : ℕ, adv (j+k*L) = adv j + k*((L/T : ℕ)*A-(L/Q : ℕ)*B+L*D)) := by
  have h := (equal_tile_strict_crossover hT m (a := u) (add_nonneg hH hu.le)).2 hu
  rw [add_div, div_self hu.ne', Nat.floor_add_one (div_nonneg hH hu.le)] at h
  obtain ⟨global, _, residues⟩ := mixed_tile_crossover_by_residue hT hQ A B D J
  exact ⟨by constructor <;> intro e <;> linarith,
    (by constructor <;> intro e <;> linarith : H < ((passes m T : ℚ)-1)*u ↔ H+u < u*passes m T).trans h,
    global, fun j k => (residues j k).1⟩

/-- Maximum number of full column quanta after clipping to available columns. -/
def quanta (C E N q b s : ℕ) := min (N/q) ((C-E)/(q*(b*s)))

/-- The full-quanta bound is exact and a permitted short tile is charged at its actual
width. The capacity examples use binary MiB and include all 34 bytes per K32. -/
theorem residentStripCapacityExact (C E N q K s k tail : ℕ) (hE : E ≤ C) (hq : 0 < q)
    (hs : 0 < passes K 32*s) :
    let b := passes K 32
    (k ≤ quanta C E N q b s ↔ k*q ≤ N ∧ E+k*q*b*s ≤ C) ∧
    (q*quanta C E N q b s = min (q*(N/q)) (q*((C-E)/(q*(b*s))))) ∧
    (E+tail*b*s ≤ C ↔ tail ≤ (C-E)/(b*s)) ∧
    [2^22/(passes 2560 32*34),6*2^20/(passes 2560 32*34),96*2^20/(passes 2560 32*34)] =
      [1542,2313,37008] ∧
    2560*passes 2560 32*34 = 6963200 ∧ (6963200/2^20 : ℚ) = 6.640625 ∧
    96*2^20/6963200 = (14 : ℕ) ∧ 96*2^20 = 24*(2^22 : ℕ) := by
  dsimp only
  refine ⟨?_, (Nat.mul_min_mul_left ..).symm, ?_, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel⟩
  · rw [quanta, le_min_iff, Nat.le_div_iff_mul_le hq, Nat.le_div_iff_mul_le (Nat.mul_pos hq hs)]
    simp only [Nat.mul_assoc]
    omega
  · rw [Nat.le_div_iff_mul_le hs, Nat.mul_assoc]
    omega

/-- Per-set headroom proof with a time-varying number of ways occupied by other users.
Each element records the slab event and the competing occupancy in its addressed set. -/
inductive Lifetime (index : ℕ → ℕ) (ways : ℕ) : Finset ℕ → List (Event × ℕ) → Prop where
  | nil (live) : Lifetime index ways live []
  | store {live l others tr} :
      ((insert l live).filter fun k => index k = index l).card + others ≤ ways →
      Lifetime index ways (insert l live) tr → Lifetime index ways live ((.store l,others)::tr)
  | read {live l others tr} : l ∈ live →
      (live.filter fun k => index k = index l).card + others ≤ ways →
      Lifetime index ways live tr → Lifetime index ways live ((.read l,others)::tr)
  | retire {live l others tr} : l ∈ live → Lifetime index ways (live.erase l) tr →
      Lifetime index ways live ((.retire l,others)::tr)

private theorem lifetime_resident {index ways live tr} (h : Lifetime index ways live tr) :
    Resident index ways live (tr.map Prod.fst) := by
  induction h with
  | nil => exact .nil _
  | store fit _ ih => exact .store (by omega) ih
  | read hit _ _ ih => exact .read hit ih
  | retire dirty _ ih => exact .retire dirty ih

/-- After full-line population, reads hit throughout the certified lifetime. Discard avoids
dirty writes, while ordinary retirement can write a full line even in a one-line example. -/
theorem residentTrafficRequiresLifetime {index : ℕ → ℕ} {ways : ℕ} {live : Finset ℕ}
    {tr : List (Event × ℕ)} (h : Lifetime index ways live tr) (lineBytes : ℕ) (hline : 0 < lineBytes) :
    let events := tr.map Prod.fst
    (traffic false live events).1 * lineBytes = 0 ∧ traffic true live events = (0,0) ∧
    (let dirty := [Event.store 0,.read 0,.retire 0]
     Resident (fun _ => 0) 1 ∅ dirty ∧ traffic false ∅ dirty = (0,1) ∧
       0 < (traffic false ∅ dirty).2 * lineBytes) ∧
    2560*80*34 + 10*3*(320*80*34) = (33075200 : ℕ) ∧ 33075200 ≤ (96*2^20 : ℕ) := by
  obtain ⟨discard, wb⟩ := resident_strip_hbm_traffic (lifetime_resident h)
  exact ⟨by simp [wb], discard,
    ⟨.store (by decide) (.read (by decide) (.retire (by decide) (.nil _))),
      by decide, by simpa [traffic] using hline⟩, by decide, by decide⟩

/-- A weak memory maximum completely hides an unpack improvement. MI50 M1's Q8
and Q4_K calibration points sit on opposite sides of the combined vector comparison. -/
theorem hiddenUnpackZeroGain (b u u' c l t : ℚ) (hu : u' ≤ u) (hc : u+c ≤ b)
    (hl : l ≤ b) (ht : t ≤ b) :
    max (max (max b (u'+c)) l) t = max (max (max b (u+c)) l) t ∧
    max (max (max b (u+c)) l) t = b ∧
    (1+11)/(5878.4*0.28) < (34/876.8 : ℚ) ∧
    (18/876.8 : ℚ) < (24+12)/(5878.4*0.28) := by
  simp only [max_eq_left (show u'+c ≤ b by linarith), max_eq_left hc, max_eq_left hl,
    max_eq_left ht, true_and]
  decide +kernel

/-- A smaller encoding loses exactly when its competing resource exceeds the entire
larger-format time. The last three receipts use same-card M512 ratios and a mixed MI50 M1 run. -/
theorem smallerEncodingCanLose {b₁ b₂ : ℚ} (hb : b₁ < b₂) (x₁ x₂ : ℚ) :
    (max b₂ x₂ < max b₁ x₁ ↔ max b₂ x₂ < x₁) ∧
    (10.25/876.8 : ℚ) < 34/876.8 ∧
    (34/876.8 : ℚ) < 66/1645.952 ∧
    max (34/876.8 : ℚ) ((1+11)/1645.952) < max (10.25/876.8) ((66+14)/1645.952) ∧
    (⌊1000*(36.13/35.32 : ℚ) + 1/2⌋ = 1023 ∧ ⌊1000*(16.28/13.11 : ℚ) + 1/2⌋ = 1242) ∧
    (8785920 < (10076160 : ℕ) ∧ (145.717 : ℚ) < 153.555) := by
  refine ⟨?_, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩
  rw [lt_max_iff]
  simp [(hb.le.trans (le_max_left b₂ x₂)).not_gt]

/-! ## Architecture separation and numerical incompatibility -/

/-- Exact optimizers among a board's feasible plans. -/
def optimizers {P : Type*} (feasible : Arch → Set P) (time : Arch → P → ℚ) (g : Arch) :=
  {p ∈ feasible g | ∀ q ∈ feasible g, time g p ≤ time g q}

/-- Common optimality is intersection of the three optimizer sets. Distinct strict
minimizers preclude it. The IQ4_NL fixture establishes three distinct incumbent choices. -/
theorem architectureSeparationCriterion {P : Type*} (feasible : Arch → Set P)
    (time : Arch → P → ℚ) :
    ((∃ p, ∀ g, p ∈ feasible g ∧ ∀ q ∈ feasible g, time g p ≤ time g q) ↔
      (⋂ g, optimizers feasible time g).Nonempty) ∧
    (∀ winner : Arch → P, Function.Injective winner → (∀ g, winner g ∈ feasible g) →
      (∀ g q, q ∈ feasible g → q ≠ winner g → time g (winner g) < time g q) →
      ¬ (⋂ g, optimizers feasible time g).Nonempty) ∧
    (let s : Source := .inr .iq4_NL
     base s = .lut ∧ dispatch (pinned s .mi50 .prefill) = .ok ⟨.mi50,4,.coop 32 2 4⟩ ∧
       dispatch (pinned s .xtx .prefill) = .ok ⟨.xtx,4,.wmma 128⟩ ∧
       dispatch (pinned s .rtx3090 .prefill) = .ok ⟨.rtx3090,4,.imma .t4 .asyncAll⟩) := by
  refine ⟨by simp [Set.Nonempty, optimizers], ?_, by decide +kernel⟩
  rintro winner inj mem strict ⟨p, hp⟩
  have same (g) : p = winner g := by
    obtain ⟨ok, best⟩ := Set.mem_iInter.mp hp g
    by_contra ne
    exact (strict g p ok ne).not_ge (best _ (mem g))
  exact (by decide : Arch.mi50 ≠ .xtx) (inj ((same .mi50).symm.trans (same .xtx)))

/-- Captured grouped Q8 verifier rows at N12288/K5120. The parameter is the verifier tile. -/
inductive Grouped where
  | tensorCoreMma16 (rows : ℕ) | dp4aRows (rows : ℕ)
  deriving DecidableEq

/-- Sparse lookup of the two grouped verifier records. -/
def groupedRow : ℕ → ℕ → ℕ → ℕ → Option Grouped
  | 19, 12288, 5120, 15 => some (.tensorCoreMma16 16)
  | 19, 12288, 5120, 16 => some (.dp4aRows 8)
  | _, _, _, _ => none

/-- Reported Q8 cooperative MT choices at N320, indexed by board and row count. -/
def measuredQ8Tile : Arch → ℕ → Option ℕ
  | .mi50, 64 | .mi50, 448 | .xtx, 64 => some 16
  | .xtx, 448 => some 32
  | _, _ => none

/-- The M15 and M16 rows contradict monotone use of MMA. Two bracket observations
on XTX cannot distinguish even the two extreme first-change thresholds. -/
theorem incumbentMatrixUseNonmonotone :
    let row := groupedRow 19 12288 5120
    row 15 = some (.tensorCoreMma16 16) ∧ row 16 = some (.dp4aRows 8) ∧
    ¬ (∀ i j : ℕ, i ≤ j → row i = some (.tensorCoreMma16 16) → row j = some (.tensorCoreMma16 16)) ∧
    (measuredQ8Tile .mi50 64, measuredQ8Tile .mi50 448,
      measuredQ8Tile .xtx 64, measuredQ8Tile .xtx 448) = (some 16,some 16,some 16,some 32) ∧
    (let mt := fun (first m : ℕ) => if m < first then 16 else 32
     mt 65 64 = mt 448 64 ∧ mt 65 448 = mt 448 448 ∧ mt 65 65 ≠ mt 448 65) := by
  exact ⟨rfl, rfl, fun h => (by decide : groupedRow 19 12288 5120 16 ≠ some (.tensorCoreMma16 16))
    (h 15 16 (by decide) rfl), rfl, by decide⟩

private def q4Witness : Raw := fun j => if j = 1 then 0x89 else 0x88

private def halfActivation (i : Fin 32) : CanonicalDecodeDAGAndExactMoE.Half :=
  (false, if i = 0 then .normal 20 1008 else if i = 1 then .normal 12 0 else .subnormal 0)

private def activationValue (i : Fin 32) := CanonicalDecodeDAGAndExactMoE.signedValue (-14) (halfActivation i)

private def publicationScale (amax : ℚ) := roundBinary32 (amax * roundBinary32 (1/127))

private def publishByte (scale value : ℚ) :=
  max (-127) (min 127 (nearestEven (roundBinary32 (value * roundBinary32 (1/scale)))))

/-- Exact FP16 activations 127 and one quarter share a Q8 scale of one. Keeping the
second activation in half precision changes the K32 contribution word at unit weight scale. -/
theorem fp16ActivationContractCounterexample :
    (∀ i, linearLane .q4_0 q4Witness i = if i = 1 then 1 else 0) ∧
    (∀ i, activationValue i = if i = 0 then 127 else if i = 1 then 1/4 else 0) ∧
    (univ.sup' (show (univ : Finset (Fin 32)).Nonempty from ⟨0,mem_univ _⟩) fun i => |activationValue i|) = 127 ∧
    publicationScale 127 = 1 ∧ publishByte 1 (1/4) = 0 ∧
    rnWord (q8Term 1 (publicationScale 127)
      (∑ i, linearLane .q4_0 q4Witness i * publishByte (publicationScale 127) (activationValue i))) = 0 ∧
    rnWord (∑ i, (linearLane .q4_0 q4Witness i : ℚ) * activationValue i) = 0x3e800000 := by
  repeat' apply And.intro
  all_goals decide +kernel

/-- Ratio only when an incumbent launch returned a leaf and therefore has a latency. -/
def speedup (result : Except Reject Leaf) (latency : Leaf → ℚ) (candidate : ℚ) : Option ℚ :=
  match result with
  | .error _ => none
  | .ok leaf => some (latency leaf / candidate)

/-- Positive independent intervals give sharp endpoints and an exact strict-gain
certificate. Including a sound incumbent ensures a weak model gain. The rejected cell has
no incumbent ratio. -/
theorem incumbentSpeedupEnvelope (L₀ T₀ U₀ L₁ T₁ U₁ : ℚ) (p₀ : 0 < L₀) (p₁ : 0 < L₁)
    (h₀ : L₀ ≤ T₀ ∧ T₀ ≤ U₀) (h₁ : L₁ ≤ T₁ ∧ T₁ ≤ U₁) :
    L₀/U₁ ≤ T₀/T₁ ∧ T₀/T₁ ≤ U₀/L₁ ∧
    (∃ a ∈ Set.Icc L₀ U₀, ∃ b ∈ Set.Icc L₁ U₁, a/b = L₀/U₁) ∧
    (∃ a ∈ Set.Icc L₀ U₀, ∃ b ∈ Set.Icc L₁ U₁, a/b = U₀/L₁) ∧
    ((∀ a ∈ Set.Icc L₀ U₀, ∀ b ∈ Set.Icc L₁ U₁, 1 < a/b) ↔ U₁ < L₀) ∧
    (∀ (plans : Finset Plan) (time : Plan → ℚ) (inc best : Plan), inc ∈ plans →
      (∀ q ∈ plans, time best ≤ time q) → 0 < time best → 1 ≤ time inc/time best) ∧
    (T₁ ≤ T₀ → 1 ≤ T₀/T₁) ∧
    (∀ latency, speedup (dispatch (pinned (.inl .q2_0) .rtx3090 .prefill)) latency T₁ = none) := by
  have hL := h₀.1.trans h₀.2
  have hR := h₁.1.trans h₁.2
  have pt := p₁.trans_le h₁.1
  have pu := pt.trans_le h₁.2
  refine ⟨div_le_div₀ (p₀.trans_le h₀.1).le h₀.1 pt h₁.2, div_le_div₀ (p₀.trans_le hL).le h₀.2 p₁ h₁.1,
    ⟨L₀,⟨le_rfl,hL⟩,U₁,⟨hR,le_rfl⟩,rfl⟩, ⟨U₀,⟨hL,le_rfl⟩,L₁,⟨le_rfl,hR⟩,rfl⟩,
    ⟨fun h => (one_lt_div pu).mp (h _ ⟨le_rfl,hL⟩ _ ⟨hR,le_rfl⟩), ?_⟩,
    fun _ _ inc _ mem best pos => (one_le_div pos).2 (best inc mem),
    fun h => (one_le_div pt).2 h, fun _ => rfl⟩
  intro sep a ha b hb
  exact (one_lt_div (p₁.trans_le hb.1)).2 ((hb.2.trans_lt sep).trans_le ha.1)

end MLResearch.CrossArchCodebookDispatch
