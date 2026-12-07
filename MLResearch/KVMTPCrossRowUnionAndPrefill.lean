/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Data.Finset.Sort
import Mathlib.Data.Matrix.Basic
import Mathlib.LinearAlgebra.Matrix.Notation

/-!
# Cross-row KV streaming and retained prefill

Pool identifiers increase in chronological order. Equality of row states, score arrays
and encoded ring rows uses the same operations on the same inputs in the same order.
The rotation results use exact real arithmetic. Traffic counts use bytes, with binary
MiB and GiB in the concrete QFN examples.
-/

namespace MLResearch.KVMTPCrossRowUnionAndPrefill

open scoped BigOperators

section Verifier

variable {M : ℕ} {σ κ γ : Type*}

/-- Physical pools selected by at least one verifier row. -/
def unionPools (sel : Fin M → Finset ℕ) : Finset ℕ :=
  Finset.univ.biUnion sel

/-- Chronological schedule containing each selected physical pool exactly once. -/
def unionOrder (sel : Fin M → Finset ℕ) : List ℕ :=
  (unionPools sel).sort (· ≤ ·)

/-- Bit for verifier row `r` in the descriptor of pool `p`. -/
def memMask (sel : Fin M → Finset ℕ) (p : ℕ) (r : Fin M) : Bool :=
  decide (p ∈ sel r)

/-- Fetch each union pool once and update precisely the rows named by its mask. -/
def maskedUnionFold (sel : Fin M → Finset ℕ) (init : Fin M → σ)
    (step : Fin M → σ → κ → σ) (fetch : ℕ → κ) : Fin M → σ :=
  (unionOrder sel).foldl (init := init) fun st p =>
    let kv := fetch p
    fun r => if memMask sel p r then step r (st r) kv else st r

/-- Filtering the union schedule by a row bit recovers the entire ordered row trace. -/
theorem unionOrder_filter_eq_rowOrder (sel : Fin M → Finset ℕ) (r : Fin M) :
    (unionOrder sel).filter (fun p => memMask sel p r) = (sel r).sort (· ≤ ·) := by
  apply List.Pairwise.eq_of_mem_iff
    ((unionPools sel).sortedLT_sort.pairwise.filter _) (sel r).sortedLT_sort.pairwise
  intro p
  simp only [List.mem_filter, Finset.mem_sort, memMask, decide_eq_true_eq]
  exact ⟨And.right, fun hp => ⟨Finset.mem_biUnion.mpr ⟨r, Finset.mem_univ r, hp⟩, hp⟩⟩

/-- Each masked row finishes in its independent fold state, even for order-sensitive steps. -/
theorem mtp_union_fold_exact (sel : Fin M → Finset ℕ) (init : Fin M → σ)
    (step : Fin M → σ → κ → σ) (fetch : ℕ → κ) (r : Fin M) :
    maskedUnionFold sel init step fetch r =
      (((sel r).sort (· ≤ ·)).map fetch).foldl (step r) (init r) := by
  rw [← unionOrder_filter_eq_rowOrder sel r, List.foldl_map, List.foldl_filter]
  exact (List.foldl_hom (fun st : Fin M → σ => st r) (fun _ _ => rfl)).symm

/-- Scan the bank in pool order, appending a score to every row from the shared load. -/
def tiledIndexerScores (bank : List ℕ) (fetch : ℕ → κ) (score : Fin M → κ → γ) :
    Fin M → Array γ :=
  bank.foldl (init := fun _ => #[]) fun scores p =>
    let pool := fetch p
    fun r => (scores r).push (score r pool)

/-- The complete tiled score array of each row equals its independent bank scan. -/
theorem mtp_indexer_multirow_exact (bank : List ℕ) (fetch : ℕ → κ)
    (score : Fin M → κ → γ) (r : Fin M) :
    tiledIndexerScores bank fetch score r = (bank.map (fun p => score r (fetch p))).toArray := by
  let appendScore := fun (a : Array γ) p => a.push (score r (fetch p))
  have project : tiledIndexerScores bank fetch score r = bank.foldl appendScore #[] :=
    (List.foldl_hom (fun a : Fin M → Array γ => a r) (fun _ _ => rfl)).symm
  have scan (ps : List ℕ) (a : Array γ) :
      ps.foldl appendScore a = (a.toList ++ ps.map (fun p => score r (fetch p))).toArray := by
    induction ps generalizing a with
    | nil => simp
    | cons p ps ih => simp [ih, appendScore]
  rw [project, scan]
  simp

/-- Reading one indexer bank saves the bytes for the other `M - 1` scans. -/
theorem mtp_indexer_savings (M I : ℕ) : M * I - I = (M - 1) * I := by
  rw [Nat.sub_mul, one_mul]

/-- With at least two rows and a nonempty bank, one scan strictly reduces traffic. -/
theorem mtp_indexer_traffic_lt {M I : ℕ} (hM : 2 ≤ M) (hI : 0 < I) : I < M * I := by
  simpa using Nat.mul_lt_mul_of_pos_right (show 1 < M by omega) hI

/-- Each physical union pool accounts for at least one independent visit. -/
theorem mtp_union_card_le (sel : Fin M → Finset ℕ) :
    (unionPools sel).card ≤ ∑ r : Fin M, (sel r).card :=
  Finset.card_biUnion_le

/-- Bytes for the pool reads and the descriptors in the single union pass. -/
def unionKVBytes (sel : Fin M → Finset ℕ) (poolBytes maskBytes : ℕ) : ℕ :=
  (unionOrder sel).length * poolBytes + (unionOrder sel).length * maskBytes

/-- Pool bytes read by all row-local KV scans. -/
def independentKVBytes (sel : Fin M → Finset ℕ) (poolBytes : ℕ) : ℕ :=
  ∑ r : Fin M, ((sel r).sort (· ≤ ·)).length * poolBytes

/-- Exact break-even test charging one descriptor per distinct pool. -/
theorem mtp_union_traffic_lt_iff (sel : Fin M → Finset ℕ) (poolBytes maskBytes : ℕ) :
    unionKVBytes sel poolBytes maskBytes < independentKVBytes sel poolBytes ↔
      (unionPools sel).card * (poolBytes + maskBytes) <
        (∑ r : Fin M, (sel r).card) * poolBytes := by
  simp only [unionKVBytes, independentKVBytes, unionOrder, Finset.length_sort, Nat.mul_add,
    Finset.sum_mul]

/-- QFN's 16 rows use 384 MiB of indexer reads in place of 6144 MiB. The pool and
descriptor bytes save over a factor of four per layer, and the combined traffic
over twelve layers saves over a factor of twelve. -/
theorem qfn_mtp_traffic :
    16 * 384 = 6144 ∧ 4 * 2048 = 8192 ∧ 8192 + 8 = 8200 ∧
    2021 * 8200 < 8192 * 8192 ∧ 4 * (2021 * 8200) < 8192 * 8192 ∧
    12 * (384 * 2^20 + 12 * (2021 * 8200)) <
      6144 * 2^20 + 12 * (8192 * 8192) := by decide

end Verifier

section Prefill

variable {τ κ ν α β : Type*}

/-- Materialize the projected K,V scratch rows, rewrite normalized keys, and encode ring rows. -/
def stagedPrefillRing (tokens : List τ) (project : τ → κ × ν) (normalize : κ → κ)
    (pack : κ × ν → ByteArray) : List ByteArray :=
  ((tokens.map project).map (fun kv => (normalize kv.1, kv.2))).map pack

/-- Project, normalize and pack each token directly into its ring bytes. -/
def fusedPrefillRing (tokens : List τ) (project : τ → κ × ν) (normalize : κ → κ)
    (pack : κ × ν → ByteArray) : List ByteArray :=
  tokens.map fun token =>
    let kv := project token
    pack (normalize kv.1, kv.2)

/-- Retained prefill fusion preserves every encoded byte and the order of the ring rows. -/
theorem prefill_staging_fusion (tokens : List τ) (project : τ → κ × ν) (normalize : κ → κ)
    (pack : κ × ν → ByteArray) :
    stagedPrefillRing tokens project normalize pack =
      fusedPrefillRing tokens project normalize pack := by
  simp [stagedPrefillRing, fusedPrefillRing, List.map_map, Function.comp_def]

/-- The fused store saves five sixths of staging traffic, or 30 GiB for 262144 tokens
across twelve layers. -/
theorem qfn_prefill_staging_traffic :
    4096 + 4096 + 2048 + 2048 = 12288 ∧ 12288 = 6 * 2048 ∧
    12288 - 2048 = 10240 ∧ 6 * 10240 = 5 * 12288 ∧
    262144 * 12 * 12288 = 36 * 2^30 ∧ 262144 * 12 * 2048 = 6 * 2^30 ∧
    262144 * 12 * 10240 = 30 * 2^30 ∧ 30 * 2^30 = 32212254720 := by decide

/-- Install the live rows over an arbitrary backing buffer. The bounded cursor permits
both an empty prefix and a completely full ring. -/
def installLivePrefix {C : ℕ} (liveLen : Fin (C + 1)) (live : Fin liveLen.val → α)
    (backing : Fin C → α) (i : Fin C) : α :=
  if h : i.val < liveLen.val then live ⟨i.val, h⟩ else backing i

/-- A reader confined to live rows gives identical output with cleared or arbitrary backing. -/
theorem cursor_bounded_no_zero_init {C : ℕ} (liveLen : Fin (C + 1))
    (read : (Fin C → α) → β)
    (hread : ∀ b₁ b₂, (∀ i : Fin C, i.val < liveLen.val → b₁ i = b₂ i) →
      read b₁ = read b₂)
    (live : Fin liveLen.val → α) (cleared uninitialized : Fin C → α) :
    read (installLivePrefix liveLen live cleared) =
      read (installLivePrefix liveLen live uninitialized) := by
  apply hread
  intro i hi
  simp [installLivePrefix, hi]

/-- Omitting all capacity-slot initialization writes saves one row write per slot. -/
theorem cursor_init_write_savings (C rowBytes : ℕ) :
    (∑ _ : Fin C, rowBytes) - 0 = C * rowBytes := by simp

/-- Skipping initialization of the twelve QFN FP16 rings saves exactly 6 GiB of writes. -/
theorem qfn_cursor_init_savings :
    12 * (262144 * 2048) = 6 * 2^30 ∧ 6 * 2^30 = 6442450944 := by decide

end Prefill

section Rotation

variable {d : ℕ}

/-- Real column-vector multiplication by the stored rotation. -/
noncomputable def matVec (R : Matrix (Fin d) (Fin d) ℝ) (x : Fin d → ℝ) : Fin d → ℝ :=
  R.mulVec x

/-- Real column-vector multiplication by the transpose rotation. -/
noncomputable def matTVec (R : Matrix (Fin d) (Fin d) ℝ) (y : Fin d → ℝ) : Fin d → ℝ :=
  R.transpose.mulVec y

/-- Exact attention logit before scaling. -/
noncomputable def dot (q k : Fin d → ℝ) : ℝ := dotProduct q k

/-- Column orthogonality written entrywise as the Gram identity. -/
def Orthogonal (R : Matrix (Fin d) (Fin d) ℝ) : Prop :=
  ∀ i j, ∑ m, R m i * R m j = if i = j then 1 else 0

private theorem gram_eq_one {R : Matrix (Fin d) (Fin d) ℝ} (hR : Orthogonal R) :
    R.transpose * R = 1 := by
  ext i j
  simpa only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using hR i j

/-- Rotating both queries and keys preserves logits. Transpose-decoding the weighted
sum of rotated values recovers the full original output for arbitrary weights. -/
theorem orthogonal_kv_symmetric_exact {R : Matrix (Fin d) (Fin d) ℝ} (hR : Orthogonal R)
    (q k : Fin d → ℝ) {T : Type*} [Fintype T] (w : T → ℝ) (v : T → Fin d → ℝ) :
    dot (matVec R q) (matVec R k) = dot q k ∧
    matTVec R (∑ t, w t • matVec R (v t)) = ∑ t, w t • v t := by
  constructor
  · simp only [dot, matVec, Matrix.dotProduct_mulVec, Matrix.vecMul_mulVec, gram_eq_one hR,
      Matrix.vecMul_one]
  · simp only [matTVec, matVec, Matrix.mulVec_sum, Matrix.mulVec_smul, Matrix.mulVec_mulVec,
      gram_eq_one hR, Matrix.one_mulVec]

/-- The real four-point normalized Hadamard transform with rational entries. -/
noncomputable def hadamard4 : Matrix (Fin 4) (Fin 4) ℝ :=
  !![1/2,  1/2,  1/2,  1/2;
     1/2, -1/2,  1/2, -1/2;
     1/2,  1/2, -1/2, -1/2;
     1/2, -1/2, -1/2,  1/2]

/-- The four Hadamard columns have unit norm and pairwise zero inner product. -/
theorem hadamard4_orthogonal : Orthogonal hadamard4 := by
  intro i j
  fin_cases i <;> fin_cases j <;> norm_num [hadamard4, Fin.sum_univ_four]

/-- A one-key, unit-weight example for the CPU `q16_1` rotation convention at
`InferenceRunnerFactory.cpp:3337` and `CPUQwenSparseNativeCodec.h:101`.
Using the first coordinate vector for Q, K and V, symmetric processing preserves the
unit logit and the output. Rotating only stored K and V halves the logit and changes
the returned value vector. -/
theorem asymmetric_hadamard_corrupts :
    let e : Fin 4 → ℝ := ![1, 0, 0, 0]
    dot e e = 1 ∧ dot (matVec hadamard4 e) (matVec hadamard4 e) = 1 ∧
    matTVec hadamard4 (matVec hadamard4 e) = e ∧
    dot e (matVec hadamard4 e) = 1 / 2 ∧ dot e (matVec hadamard4 e) ≠ dot e e ∧
    matVec hadamard4 e ≠ e := by
  intro e
  have unit : dot e e = 1 := by norm_num [dot, dotProduct, e, Fin.sum_univ_four]
  have symm := orthogonal_kv_symmetric_exact hadamard4_orthogonal e e
    (fun _ : Unit => (1 : ℝ)) (fun _ => e)
  have first : matVec hadamard4 e 0 = 1 / 2 := by
    norm_num [matVec, Matrix.mulVec, dotProduct, hadamard4, e, Fin.sum_univ_four]
  have logit : dot e (matVec hadamard4 e) = 1 / 2 := by
    simpa [dot, dotProduct, e, Fin.sum_univ_four] using first
  refine ⟨unit, symm.1.trans unit, by simpa using symm.2, logit, ?_, ?_⟩
  · rw [logit, unit]
    norm_num
  · intro h
    have h₀ := congrFun h 0
    rw [first] at h₀
    norm_num [e] at h₀

end Rotation

section Chunks

/-- Number of causal source offsets through row `r` of a chunk, including the row itself. -/
def maxSelfInChunk (_B r : ℕ) : ℕ := r + 1

/-- Sum of the row ceilings over all rows of all full aligned chunks. -/
def maxTotalSelf (Q B : ℕ) : ℕ :=
  ∑ _ : Fin Q, ∑ r : Fin B, maxSelfInChunk B r

/-- The full causal prefix lengths in a chunk sum to the triangular number. -/
theorem same_chunk_triangular (B : ℕ) :
    ∑ r : Fin B, maxSelfInChunk B r = B * (B + 1) / 2 := by
  rw [show (∑ r : Fin B, maxSelfInChunk B r) = ∑ r ∈ Finset.range B, (r + 1) from
    Fin.sum_univ_eq_sum_range (fun r => r + 1) B]
  have shift := Finset.sum_range_succ' (fun r : ℕ => r) B
  simpa [Finset.sum_range_id, Nat.mul_comm] using shift.symm

/-- Exact same-chunk ceiling for the `Q * B` token positions in aligned chunks. -/
theorem maxTotalSelf_eq (Q B : ℕ) : maxTotalSelf Q B = Q * (B * (B + 1) / 2) := by
  simp [maxTotalSelf, same_chunk_triangular]

/-- Among all choices of distinct causal source offsets for each row, the ceiling
is the greatest attainable visit count. Selecting every prefix attains it. -/
theorem same_chunk_forwarding_tight (Q B : ℕ) :
    IsGreatest {n : ℕ | ∃ selected : Fin Q → Fin B → Finset ℕ,
      (∀ c r, selected c r ⊆ Finset.range (r.val + 1)) ∧
      n = ∑ c, ∑ r, (selected c r).card} (maxTotalSelf Q B) := by
  constructor
  · refine ⟨fun _ r => Finset.range (r.val + 1), fun _ _ => Finset.Subset.rfl, ?_⟩
    simp [maxTotalSelf, maxSelfInChunk]
  · rintro n ⟨selected, causal, rfl⟩
    apply Finset.sum_le_sum
    intro c _
    apply Finset.sum_le_sum
    intro r _
    simpa [maxSelfInChunk] using Finset.card_le_card (causal c r)

/-- The byte denominator for 535164928 selected visits per layer across twelve layers. -/
theorem qfn_selected_visit_bytes :
    12 * 2048 = 24576 ∧ 24576 * 535164928 = 13152213270528 := by decide

/-- At width 64 the byte ceiling is below 1.60 percent, rounding to 1.592 percent. -/
theorem qfn_same_chunk_64 :
    4096 * 64 = 262144 ∧ maxTotalSelf 4096 64 = 8519680 ∧
    24576 * maxTotalSelf 4096 64 = 209379655680 ∧
    1000 * 209379655680 < 16 * 13152213270528 ∧
    (100000 * 8519680 + 535164928 / 2) / 535164928 = 1592 := by
  rw [maxTotalSelf_eq]
  decide

/-- At width 512 the byte ceiling is below 12.6 percent, rounding to 12.564 percent. -/
theorem qfn_same_chunk_512 :
    512 * 512 = 262144 ∧ maxTotalSelf 512 512 = 67239936 ∧
    24576 * maxTotalSelf 512 512 = 1652488667136 ∧
    1000 * 1652488667136 < 126 * 13152213270528 ∧
    (100000 * 67239936 + 535164928 / 2) / 535164928 = 12564 := by
  rw [maxTotalSelf_eq]
  decide

end Chunks

end MLResearch.KVMTPCrossRowUnionAndPrefill
