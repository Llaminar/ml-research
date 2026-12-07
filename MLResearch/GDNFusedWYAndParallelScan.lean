/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Nat.Log

/-!
# Gated DeltaNet chunk carry, Gram reuse, and prefix-scan costs

The streaming result compares executions of the same two functions on arbitrary data,
including arrays of machine words. The triangular and affine identities use exact scalar
algebra. Traffic counts cover state-matrix transfers at the specified HBM boundary.
Scan work counts dense carry FMAs on a power-of-two inclusive Brent–Kung network.
-/

namespace MLResearch.GDNFusedWYAndParallelScan

section Streaming

variable {σ Chunk Out : Type*}

/-- Pass one records each incoming state in chunk order and returns the final state. -/
def stagedCarry (step : σ → Chunk → σ) (s : σ) : List Chunk → List σ × σ
  | [] => ([], s)
  | c :: cs =>
    let tail := stagedCarry step (step s c) cs
    (s :: tail.1, tail.2)

/-- Pass two pairs each saved incoming state with its chunk for readout. -/
def stagedReadout (readout : σ → Chunk → Out) (history : List σ) (chunks : List Chunk) :
    List Out :=
  List.zipWith readout history chunks

/-- Pass one records exactly one matrix for every chunk, including the first. -/
theorem stagedCarry_history_length (step : σ → Chunk → σ) (s : σ) (cs : List Chunk) :
    (stagedCarry step s cs).1.length = cs.length := by
  induction cs generalizing s with
  | nil => rfl
  | cons c cs ih => simp [stagedCarry, ih]

private def stream (step : σ → Chunk → σ) (readout : σ → Chunk → Out)
    (s : σ) (revOut : List Out) : List Chunk → List Out × σ
  | [] => (revOut.reverse, s)
  | c :: cs =>
    let out := readout s c
    stream step readout (step s c) (out :: revOut) cs

/-- A single pass emits from the resident incoming state and carries only its successor.
The accumulator stores outputs in reverse order. -/
def fusedCarryReadout (step : σ → Chunk → σ) (readout : σ → Chunk → Out)
    (s : σ) (cs : List Chunk) : List Out × σ :=
  stream step readout s [] cs

private theorem stream_eq_staged (step : σ → Chunk → σ) (readout : σ → Chunk → Out)
    (s : σ) (revOut : List Out) (cs : List Chunk) :
    stream step readout s revOut cs =
      (revOut.reverse ++ stagedReadout readout (stagedCarry step s cs).1 cs,
        (stagedCarry step s cs).2) := by
  induction cs generalizing s revOut with
  | nil => simp [stream, stagedCarry, stagedReadout]
  | cons c cs ih => simp [stream, ih, stagedCarry, stagedReadout, List.append_assoc]

/-- Fusion preserves the entire ordered output and the final state, including when
states and outputs are arrays of bit patterns. -/
theorem fusedCarryReadout_eq_staged (step : σ → Chunk → σ) (readout : σ → Chunk → Out)
    (s0 : σ) (chunks : List Chunk) :
    fusedCarryReadout step readout s0 chunks =
      (stagedReadout readout (stagedCarry step s0 chunks).1 chunks,
        (stagedCarry step s0 chunks).2) := by
  simpa [fusedCarryReadout] using stream_eq_staged step readout s0 [] chunks

end Streaming

section Traffic

/-- Staged bytes for the two endpoints and one history write and read per chunk. -/
def stagedMatrixBytes (K stateBytes : ℕ) : ℕ := (2 + 2 * K) * stateBytes

/-- Fused bytes for the initial read and final write of the state matrix. -/
def fusedMatrixBytes (stateBytes : ℕ) : ℕ := 2 * stateBytes

/-- Fusion eliminates precisely the history writes and reads. -/
theorem matrixBytes_saved (K stateBytes : ℕ) :
    stagedMatrixBytes K stateBytes - fusedMatrixBytes stateBytes = 2 * K * stateBytes := by
  simp [stagedMatrixBytes, fusedMatrixBytes, add_mul]

/-- A nonempty history of positive-size states strictly increases state traffic. -/
theorem fusedMatrixBytes_lt_staged {K stateBytes : ℕ} (hK : 1 ≤ K) (hs : 0 < stateBytes) :
    fusedMatrixBytes stateBytes < stagedMatrixBytes K stateBytes := by
  unfold stagedMatrixBytes fusedMatrixBytes
  exact Nat.mul_lt_mul_of_pos_right (by omega) hs

/-- The staged pipeline transfers exactly one plus the chunk count times the fused bytes. -/
theorem matrixBytes_factor (K stateBytes : ℕ) :
    stagedMatrixBytes K stateBytes = (1 + K) * fusedMatrixBytes stateBytes := by
  unfold stagedMatrixBytes fusedMatrixBytes
  ring

/-- Bytes in one state endpoint across the 36 QFN layers and 48 value heads per layer. -/
def qfnStateBytes : ℕ := 36 * 48 * 65536

/-- A QFN endpoint pass transfers 108 MiB, giving 216 MiB for both endpoints. -/
theorem qfn_endpoint_bytes :
    qfnStateBytes = 113246208 ∧ qfnStateBytes = 108 * 2^20 ∧
    fusedMatrixBytes qfnStateBytes = 216 * 2^20 := by decide

/-- Eight 64-token chunks per forward give a ninefold ratio and save 1,728 MiB. -/
theorem qfn_forward_traffic :
    let staged := stagedMatrixBytes 8 qfnStateBytes
    let fused := fusedMatrixBytes qfnStateBytes
    512 / 64 = (8 : ℕ) ∧ staged = 2038431744 ∧ staged = 1944 * 2^20 ∧
    fused = 226492416 ∧ fused = 216 * 2^20 ∧ staged - fused = 1811939328 ∧
    staged - fused = 1728 * 2^20 ∧ staged = 9 * fused := by decide

/-- Cold prefill retains 108 GiB of endpoints and eliminates 864 GiB of history traffic. -/
theorem qfn_prefill_traffic :
    let staged := 512 * stagedMatrixBytes 8 qfnStateBytes
    let fused := 512 * fusedMatrixBytes qfnStateBytes
    262144 / 512 = (512 : ℕ) ∧ staged = 972 * 2^30 ∧ fused = 108 * 2^30 ∧
    512 * (2 * 8 * qfnStateBytes) = 864 * 2^30 ∧
    staged = fused + 864 * 2^30 ∧ staged - fused = 927712935936 := by decide

end Traffic

section Grams

variable {R : Type*} {g Hk C d : ℕ}

/-- The unweighted KK and QK dot products for one token pair of one head. -/
def gramPair [Semiring R] (Q K : Fin C → Fin d → R) (i j : Fin C) : R × R :=
  (dotProduct (K i) (K j), dotProduct (Q i) (K j))

/-- Expand any per-key-head table to value heads by gathering at the head index modulo `Hk`. -/
def expandSharedHeads {α : Type*} (g : ℕ) (table : Fin Hk → α) (h : Fin (g * Hk)) : α :=
  table h.modNat

/-- Form both dense unweighted Grams separately at each head of the input tensors. -/
def headGrams [Semiring R] {H : ℕ} (Q K : Fin H → Fin C → Fin d → R) (h : Fin H) :
    Fin C → Fin C → R × R :=
  gramPair (Q h) (K h)

/-- Computing each pair after expanding Q and K to value heads gives the same table
as gathering from the per-key-head Gram table at the value-head index modulo `Hk`. -/
theorem sharedK_gram_eq [Semiring R] (g : ℕ) (Q K : Fin Hk → Fin C → Fin d → R) :
    headGrams (expandSharedHeads g Q) (expandSharedHeads g K) =
      expandSharedHeads g (headGrams Q K) := rfl

/-- Siblings with the same key-head remainder share both entire unweighted Grams. -/
theorem sharedK_sibling_gram_eq [Semiring R] (Q K : Fin Hk → Fin C → Fin d → R)
    (a b : Fin (g * Hk)) (h : a.modNat = b.modNat) :
    gramPair (Q a.modNat) (K a.modNat) = gramPair (Q b.modNat) (K b.modNat) := by rw [h]

/-- Exchanging token indices preserves the KK Gram over commutative scalars. -/
theorem kkGram_symmetric [CommSemiring R] (K : Fin C → Fin d → R) (i j : Fin C) :
    dotProduct (K i) (K j) = dotProduct (K j) (K i) := dotProduct_comm ..

/-- WY unit lower matrix with a value-head-specific weight on each strict-lower entry. -/
def wyUnitLower [Semiring R] (weight kk : Matrix (Fin C) (Fin C) R) :
    Matrix (Fin C) (Fin C) R :=
  Matrix.of fun i j => if j < i then weight i j * kk i j else if i = j then 1 else 0

/-- A cache correct on the strict lower triangle suffices for the entire weighted `I + L`. -/
theorem wyUnitLower_eq_of_strictLower [Semiring R] (weight kk cached : Matrix (Fin C) (Fin C) R)
    (h : ∀ i j, j < i → cached i j = kk i j) :
    wyUnitLower weight cached = wyUnitLower weight kk := by
  ext i j
  by_cases hij : j < i
  · simp [wyUnitLower, hij, h i j hij]
  · simp [wyUnitLower, hij]

/-- Dense KK entries computed separately at every value head. -/
def naiveGramEntries (g Hk C : ℕ) : ℕ := g * Hk * C * C

/-- Dense KK entries computed once at each key head. -/
def sharedGramEntries (Hk C : ℕ) : ℕ := Hk * C * C

/-- Strict-lower KK entries computed once at each key head. -/
def sharedLowerGramEntries (Hk C : ℕ) : ℕ := Hk * (C * (C - 1) / 2)

/-- Sharing dense KK work removes exactly the multiplicity of each key head. -/
theorem sharedGram_factor (g Hk C : ℕ) :
    naiveGramEntries g Hk C = g * sharedGramEntries Hk C := by
  simp [naiveGramEntries, sharedGramEntries, Nat.mul_assoc]

/-- Even two copies of the strict lower triangle use fewer entries than a nonempty square. -/
theorem twice_strictLower_lt_square {C : ℕ} (hC : 1 ≤ C) :
    2 * (C * (C - 1) / 2) < C * C := by
  rw [Nat.mul_div_cancel' (Nat.two_dvd_mul_sub_one C)]
  exact Nat.mul_lt_mul_of_pos_left (by omega) hC

/-- With three value heads per key head, strict-lower sharing saves more than a factor
of six whenever the head count and the chunk size are positive. -/
theorem six_sharedLower_lt_naive {Hk C : ℕ} (hH : 0 < Hk) (hC : 1 ≤ C) :
    6 * sharedLowerGramEntries Hk C < naiveGramEntries 3 Hk C := by
  calc
    6 * sharedLowerGramEntries Hk C = (3 * Hk) * (2 * (C * (C - 1) / 2)) := by
      unfold sharedLowerGramEntries
      ring
    _ < (3 * Hk) * (C * C) :=
      Nat.mul_lt_mul_of_pos_left (twice_strictLower_lt_square hC) (by positivity)
    _ = naiveGramEntries 3 Hk C := by unfold naiveGramEntries; ring

/-- For 64 tokens, QFN shares 48 value heads three ways and Qwen3-Next shares 32 two ways.
The QFN dense-to-strict-lower ratio is exactly 128/21. -/
theorem sharedK_concrete_counts :
    3 * 16 = (48 : ℕ) ∧ 2 * 16 = (32 : ℕ) ∧ naiveGramEntries 3 16 64 = 196608 ∧
    naiveGramEntries 2 16 64 = 131072 ∧ sharedGramEntries 16 64 = 65536 ∧
    sharedLowerGramEntries 16 64 = 32256 ∧ naiveGramEntries 3 1 64 = 12288 ∧
    sharedLowerGramEntries 1 64 = 2016 ∧
    21 * naiveGramEntries 3 16 64 = 128 * sharedLowerGramEntries 16 64 := by decide

/-- A lower-triangular matrix times a value column sums only the prefix through the row. -/
theorem lowerTriangular_mul_eq_prefix [Semiring R] {V : ℕ} (M : Matrix (Fin C) (Fin C) R)
    (U : Matrix (Fin C) (Fin V) R) (hM : ∀ i j, i < j → M i j = 0) (i : Fin C) (v : Fin V) :
    (∑ j, M i j * U j v) = ∑ j ∈ Finset.univ.filter (· ≤ i), M i j * U j v := by
  symm
  apply Finset.sum_subset (Finset.filter_subset ..)
  intro j hj hout
  have hij : i < j := lt_of_not_ge fun h => hout (Finset.mem_filter.mpr ⟨hj, h⟩)
  rw [hM i j hij, zero_mul]

/-- Summing the omitted upper-triangle products row by row gives the saving per value column. -/
theorem deadProducts_per_column (C : ℕ) :
    (∑ i ∈ Finset.range C, (C - 1 - i)) = C * (C - 1) / 2 :=
  (Finset.sum_range_reflect (fun j => j) C).trans (Finset.sum_range_id C)

/-- The retained inclusive triangle and the omitted strict triangle partition the square. -/
theorem triangle_entries_partition (C : ℕ) :
    C * (C + 1) / 2 + C * (C - 1) / 2 = C * C := by
  have hu := Nat.mul_div_cancel' (Nat.two_dvd_mul_add_one C)
  have hl := Nat.mul_div_cancel' (Nat.two_dvd_mul_sub_one C)
  have h : C * (C + 1) + C * (C - 1) = 2 * (C * C) := by
    cases C with
    | zero => rfl
    | succ n => simp only [Nat.add_one_sub_one]; ring
  omega

/-- In a 64-square, ten whole 16-square tiles retain 544 excess KK entries.
Keeping the diagonal elementwise retains 2,080 products for a triangular multiply.
The omitted strict triangle is exactly 63/128 of the dense square. -/
theorem rocm_triangle_counts :
    let tile := 16
    let tiled := (6 + 4) * tile * tile
    let strict := sharedLowerGramEntries 1 64
    let inclusive := 64 * (64 + 1) / 2
    (4 * (4 + 1) / 2 : ℕ) = 10 ∧ tiled = 2560 ∧
    strict = 6 * tile^2 + 4 * (tile * (tile - 1) / 2) ∧ strict = 2016 ∧
    tiled - strict = 544 ∧ tiled - strict = 4 * (tile * (tile + 1) / 2) ∧
    inclusive = 6 * tile^2 + 4 * (tile * (tile + 1) / 2) ∧ inclusive = 2080 ∧
    inclusive - strict = 64 ∧ 128 * strict = 63 * (64 * 64) := by decide

end Grams

section Affine

/-- A chunk acts on a square state matrix by left multiplication and additive injection. -/
structure ChunkMap (d : ℕ) (R : Type*) where
  /-- Construct a chunk map from its transition and injection matrices. -/
  mk ::
  /-- Transition multiplying the incoming state. -/
  A : Matrix (Fin d) (Fin d) R
  /-- State injected by the chunk. -/
  B : Matrix (Fin d) (Fin d) R

variable {d : ℕ} {R : Type*} [Ring R]

/-- Evaluate a chunk on its incoming state. -/
def apply (m : ChunkMap d R) (S : Matrix (Fin d) (Fin d) R) : Matrix (Fin d) (Fin d) R :=
  m.A * S + m.B

/-- Compose a later chunk `m₂` after an earlier chunk `m₁`. -/
def comp (m₂ m₁ : ChunkMap d R) : ChunkMap d R :=
  ⟨m₂.A * m₁.A, m₂.A * m₁.B + m₂.B⟩

/-- Identity summary of an empty run of chunks. -/
def idMap : ChunkMap d R := ⟨1, 0⟩

/-- Applying a composed summary gives exactly the two successive state updates. -/
theorem chunkMap_apply_comp (m₂ m₁ : ChunkMap d R) (S : Matrix (Fin d) (Fin d) R) :
    apply (comp m₂ m₁) S = apply m₂ (apply m₁ S) := by
  simp [apply, comp, mul_add, mul_assoc, add_assoc]

/-- Regrouping three chronological summaries preserves both affine coefficients. -/
theorem chunkMap_comp_assoc (m₃ m₂ m₁ : ChunkMap d R) :
    comp (comp m₃ m₂) m₁ = comp m₃ (comp m₂ m₁) := by
  simp [comp, mul_add, mul_assoc, add_assoc]

/-- The empty summary preserves the incoming state. -/
theorem chunkMap_apply_id (S : Matrix (Fin d) (Fin d) R) : apply idMap S = S := by
  simp [apply, idMap]

/-- An empty run after a chunk preserves its summary. -/
theorem chunkMap_id_comp (m : ChunkMap d R) : comp idMap m = m := by simp [comp, idMap]

/-- An empty run before a chunk preserves its summary. -/
theorem chunkMap_comp_id (m : ChunkMap d R) : comp m idMap = m := by simp [comp, idMap]

/-- The monoid of chunk summaries uses later-after-earlier multiplication. -/
instance chunkMapMonoid : Monoid (ChunkMap d R) where
  mul := comp
  one := idMap
  mul_assoc := chunkMap_comp_assoc
  one_mul := chunkMap_id_comp
  mul_one := chunkMap_comp_id

/-- Summary of a list stored in chronological order. -/
def chunkSummary : List (ChunkMap d R) → ChunkMap d R
  | [] => idMap
  | m :: ms => comp (chunkSummary ms) m

/-- Concatenation composes the second block's summary after the first block's summary. -/
theorem chunkSummary_append (cs₁ cs₂ : List (ChunkMap d R)) :
    chunkSummary (cs₁ ++ cs₂) = comp (chunkSummary cs₂) (chunkSummary cs₁) := by
  induction cs₁ with
  | nil => simp [chunkSummary, chunkMap_comp_id]
  | cons m ms ih => simp [chunkSummary, ih, chunkMap_comp_assoc]

/-- Applying a list summary agrees with sequential left-to-right execution. -/
theorem chunkSummary_apply (cs : List (ChunkMap d R)) (S : Matrix (Fin d) (Fin d) R) :
    apply (chunkSummary cs) S = cs.foldl (fun state m => apply m state) S := by
  induction cs generalizing S with
  | nil => simp [chunkSummary, chunkMap_apply_id]
  | cons m ms ih => simp [chunkSummary, chunkMap_apply_comp, ih]

/-- Any split point, including either endpoint, gives the sequential final state. -/
theorem chunkMap_fold_split (cs₁ cs₂ : List (ChunkMap d R)) (S : Matrix (Fin d) (Fin d) R) :
    apply (comp (chunkSummary cs₂) (chunkSummary cs₁)) S =
      (cs₁ ++ cs₂).foldl (fun state m => apply m state) S := by
  rw [← chunkSummary_append, chunkSummary_apply]

end Affine

section ScanCosts

/-- Sequential carry has one dependent update per chunk. -/
def seqDepth (K : ℕ) : ℕ := K

/-- Binary scan depth budget allowing one upsweep and one downsweep per tree level. -/
def parDepth (K : ℕ) : ℕ := 2 * Nat.clog 2 K

/-- On a power of two the two-sweep depth budget is twice the exponent. -/
theorem parDepth_pow_two (levels : ℕ) : parDepth (2^levels) = 2 * levels := by
  rw [parDepth, Nat.clog_pow 2 levels (by decide)]

/-- At 4,096 chunks the 24-stage budget is over 170 times shorter than the serial chain. -/
theorem scan_depth_4096 :
    parDepth 4096 = 24 ∧ seqDepth 4096 = 4096 ∧ parDepth 4096 < seqDepth 4096 ∧
    170 * parDepth 4096 < seqDepth 4096 ∧ 512 * parDepth 4096 = 3 * seqDepth 4096 := by
  rw [show 4096 = 2^12 by decide, parDepth_pow_two]
  decide

/-- FMAs for the two rectangular products of a single sequential chunk carry. -/
def chunkCarryFMAs (C d : ℕ) : ℕ := 2 * C * d * d

/-- FMAs for the two square matrix products of one affine merge. -/
def affineMergeFMAs (d : ℕ) : ℕ := 2 * d * d * d

/-- An affine merge costs twice one chunk carry when the state width is twice the chunk size. -/
theorem affineMerge_double_chunk (C : ℕ) :
    affineMergeFMAs (2 * C) = 2 * chunkCarryFMAs C (2 * C) := by
  unfold affineMergeFMAs chunkCarryFMAs
  ring

/-- The 64-token, width-128 carry costs 2,097,152 FMAs and a merge costs 4,194,304. -/
theorem qfn_chunk_merge_fmas :
    chunkCarryFMAs 64 128 = 2097152 ∧ affineMergeFMAs 128 = 4194304 ∧
    affineMergeFMAs 128 = 2 * chunkCarryFMAs 64 128 := by decide

/-- Inclusive Brent–Kung merges for `2^levels` chunks. To double a network, pair
the inputs, scan the pair summaries recursively, and fill the remaining interior prefixes. -/
def brentKungMerges : ℕ → ℕ
  | 0 => 0
  | n + 1 => 2^n + brentKungMerges n + (2^n - 1)

/-- Exact Brent–Kung merge count, with both the pair-reduction and prefix-fill work. -/
theorem brentKungMerges_eq (levels : ℕ) :
    brentKungMerges levels = 2 * 2^levels - levels - 2 := by
  suffices h : brentKungMerges levels + levels + 2 = 2 * 2^levels by omega
  induction levels with
  | zero => rfl
  | succ n ih =>
    have hp : 0 < 2^n := by positivity
    rw [brentKungMerges, pow_succ]
    omega

/-- Total dense carry FMAs for the sequential chunk recurrence. -/
def seqCarryWork (K C d : ℕ) : ℕ := K * chunkCarryFMAs C d

/-- Dense composition FMAs for the inclusive prefix network, given its leaf maps.
Constructing leaf maps, applying prefixes to a state, and readout are outside this count. -/
def brentKungWork (levels d : ℕ) : ℕ := brentKungMerges levels * affineMergeFMAs d

/-- Cancelling the common rectangular dimensions gives the exact criterion for fewer FMAs. -/
theorem brentKung_work_lt_iff (levels C d : ℕ) (hd : 0 < d) :
    brentKungWork levels d < seqCarryWork (2^levels) C d ↔
      brentKungMerges levels * d < 2^levels * C := by
  have h₁ : brentKungWork levels d = (brentKungMerges levels * d) * (2 * d * d) := by
    unfold brentKungWork affineMergeFMAs
    ring
  have h₂ : seqCarryWork (2^levels) C d = (2^levels * C) * (2 * d * d) := by
    unfold seqCarryWork chunkCarryFMAs
    ring
  rw [h₁, h₂, Nat.mul_lt_mul_right (by positivity : 0 < 2 * d * d)]

/-- At 4,096 chunks the 8,178 merges consume exactly 4,089/1,024 times the sequential FMAs. -/
theorem brentKung_work_4096 :
    brentKungMerges 12 = 8178 ∧ brentKungWork 12 128 = 34301018112 ∧
    seqCarryWork 4096 64 128 = 8589934592 ∧
    1024 * brentKungWork 12 128 = 4089 * seqCarryWork 4096 64 128 ∧
    seqCarryWork 4096 64 128 < brentKungWork 12 128 := by decide

/-- In the carry-only time model `FMAs / achieved rate`, the scan wins precisely
when its effective throughput exceeds 4,089/1,024 times the sequential throughput. -/
theorem brentKung_time_lt_iff (seqRate scanRate : ℚ) (hs : 0 < seqRate) (hp : 0 < scanRate) :
    (brentKungWork 12 128 : ℚ) / scanRate < (seqCarryWork 4096 64 128 : ℚ) / seqRate ↔
      4089 * seqRate < 1024 * scanRate := by
  rw [div_lt_div_iff₀ hp hs, brentKung_work_4096.2.1, brentKung_work_4096.2.2.1]
  push_cast
  constructor <;> intro h <;> linarith

end ScanCosts

end MLResearch.GDNFusedWYAndParallelScan
