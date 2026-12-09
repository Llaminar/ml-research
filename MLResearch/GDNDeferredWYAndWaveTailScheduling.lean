/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GDNFusedWYAndParallelScan
import MLResearch.GDNTreeWYAndBlockInverse
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.Analysis.Matrix.Normed
import Mathlib.Algebra.Order.Floor.Div

/-!
# Deferred WY verification, paired Grams and persistent prefill scheduling

All states have key rows and value columns. The finite verifier projects a read-only
base once, solves for the gated residuals, and selects a prefix after verification.
The resource and time models specify their accounting boundaries explicitly.
-/

namespace MLResearch.GDNDeferredWYAndWaveTailScheduling

open scoped BigOperators Matrix.Norms.Operator
open MLResearch.GDNTreeWYAndBlockInverse (State dot stepGDN roundBinary32Numerator)
open MLResearch.GDNFusedWYAndParallelScan (gramPair)

variable {M a d : ℕ}

/-- A unit lower-triangular system has determinant one, including the empty system. -/
theorem unitLower_det (L : Matrix (Fin M) (Fin M) ℝ) (h : ∀ i j, i ≤ j → L i j = 0) :
    (1 + L).det = 1 := by
  have ht : (1 + L).IsLowerTriangular := Matrix.blockTriangular_one.add
    (fun i j hij => h i j (le_of_lt hij))
  rw [Matrix.det_of_isLowerTriangular _ ht]
  simp [h]

/-- Restriction of the nonsingular inverse to any principal prefix commutes with inversion. -/
theorem principal_prefix_inverse (L : Matrix (Fin M) (Fin M) ℝ) (h : ∀ i j, i ≤ j → L i j = 0)
    (ha : a ≤ M) :
    ((1 + L)⁻¹).submatrix (Fin.castLE ha) (Fin.castLE ha) =
      (1 + L.submatrix (Fin.castLE ha) (Fin.castLE ha))⁻¹ := by
  let e := Fin.castLE ha
  let A := 1 + L
  have he : Function.Injective e := fun _ _ heq => Fin.ext (congrArg (Fin.val : Fin M → ℕ) heq)
  have hp : 1 + L.submatrix e e = A.submatrix e e := by
    ext i j
    simp [A, Matrix.one_apply, he.eq_iff]
  change A⁻¹.submatrix e e = _
  rw [hp]
  symm
  apply Matrix.inv_eq_right_inv
  have hi := Matrix.mul_nonsing_inv A (by simp [A, unitLower_det L h])
  ext i j
  calc
    _ = (A * A⁻¹) (e i) (e j) := by
      simp only [Matrix.mul_apply, Matrix.submatrix_apply]
      apply Fintype.sum_of_injective e he _ (fun k => A (e i) k * A⁻¹ k (e j)) _ (fun _ => rfl)
      intro k hk
      have hka : a ≤ k.val := by
        by_contra! hh
        exact hk ⟨⟨k.val, hh⟩, Fin.ext rfl⟩
      have hj : e i < k := show i.val < k.val from lt_of_lt_of_le i.isLt hka
      simp [A, hj.ne, h _ _ hj.le]
    _ = _ := by simp [hi, Matrix.one_apply, he.eq_iff]

/-- Inputs of one chronological token. Only the first M tokens of the stream are sampled. -/
structure Token (d : ℕ) where
  /-- Bundle the five inputs of a serial step. -/
  mk ::
  /-- State decay. -/
  lam : ℝ
  /-- Residual gate. -/
  beta : ℝ
  /-- Key, also the left WY write vector. -/
  k : Fin d → ℝ
  /-- Value to predict. -/
  v : Fin d → ℝ
  /-- Post-update query. -/
  q : Fin d → ℝ

/-- Product of the decays at token indices in [lo, hi). -/
noncomputable def decay (x : ℕ → Token d) (lo hi : ℕ) : ℝ :=
  ∏ t ∈ Finset.Ico lo hi, (x t).lam

/-- The suffix-product form extends the cumulative-decay quotient through zero gates. -/
theorem decay_quotient (x : ℕ → Token d) {b n : ℕ} (hb : b ≤ n) (hn : decay x 0 b ≠ 0) :
    decay x b n = decay x 0 n / decay x 0 b := by
  apply (eq_div_iff hn).2
  rw [mul_comm]
  exact Finset.prod_Ico_consecutive _ (Nat.zero_le b) hb

/-- Token rows included in an accepted prefix of length n. -/
def prior (M n : ℕ) := Finset.univ.filter (fun t : Fin M => t.val < n)

/-- One column sweep broadcasts each base-state scalar across the stacked K and Q rows. -/
noncomputable def projections (x : ℕ → Token d) (S : State d) (j : Fin d) :
    (Fin M ⊕ Fin M) → ℝ :=
  ∑ i : Fin d, let s := S i j
               fun r => Sum.elim (fun t : Fin M => (x t).k i) (fun t : Fin M => (x t).q i) r * s

/-- Strict lower WY coupling for a decayed incoming state. -/
noncomputable def coupling (x : ℕ → Token d) : Matrix (Fin M) (Fin M) ℝ :=
  fun i t => if t < i then
    (x i).beta * (x i).lam * decay x (t.val + 1) i * dot (x i).k (x t).k else 0

/-- Solve all pseudo-value columns from the stacked projections. -/
noncomputable def solve (x : ℕ → Token d) (P : Fin d → (Fin M ⊕ Fin M) → ℝ) :
    Matrix (Fin M) (Fin d) ℝ :=
  (1 + coupling x)⁻¹ * Matrix.of (fun (i : Fin M) j =>
    (x i).beta * ((x i).v j - decay x 0 (i.val + 1) * P j (.inl i)))

/-- A single state reconstruction from the first n key and pseudo-value pairs. -/
noncomputable def commit (x : ℕ → Token d) (S : State d) (U : Matrix (Fin M) (Fin d) ℝ)
    (n : ℕ) : State d := fun i j =>
  decay x 0 n * S i j + ∑ t ∈ prior M n, decay x (t.val + 1) n * (x t).k i * U t j

/-- Evaluate a projected state from one cached base projection and the compact log. -/
noncomputable def readLog (x : ℕ → Token d) (U : Matrix (Fin M) (Fin d) ℝ)
    (n : ℕ) (z : Fin d → ℝ) (p : ℝ) (j : Fin d) : ℝ :=
  decay x 0 n * p + ∑ t ∈ prior M n, decay x (t.val + 1) n * dot z (x t).k * U t j

/-- Serial reference with a decay, prediction, gated residual, and key outer product per token. -/
noncomputable def serial (x : ℕ → Token d) (S : State d) : ℕ → State d
  | 0 => S
  | n + 1 => stepGDN (x n).lam (x n).beta (x n).k (x n).v (serial x S n)

/-- Projecting a reconstructed state is equivalent to using only dot products and the log. -/
theorem project_commit (x : ℕ → Token d) (S : State d) (U : Matrix (Fin M) (Fin d) ℝ)
    (n : ℕ) (z : Fin d → ℝ) (j : Fin d) :
    (∑ i, z i * commit x S U n i j) = readLog x U n z (∑ i, z i * S i j) j := by
  simp only [commit, readLog, mul_add, Finset.mul_sum, Finset.sum_add_distrib]
  congr 1
  · apply Finset.sum_congr rfl
    intros
    ring
  · rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro t _
    simp only [dot, Finset.mul_sum, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intros
    ring

private theorem decay_succ (x : ℕ → Token d) {b n : ℕ} (h : b ≤ n) :
    decay x b (n + 1) = decay x b n * (x n).lam := Finset.prod_Ico_succ_top h _

private theorem prior_succ (i : Fin M) : prior M (i.val + 1) = insert i (prior M i.val) := by
  ext t
  simp only [prior, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Fin.ext_iff]
  omega

private theorem commit_succ (x : ℕ → Token d) (S : State d) (U : Matrix (Fin M) (Fin d) ℝ)
    (t : Fin M) (i j : Fin d) :
    commit x S U (t.val + 1) i j = (x t).lam * commit x S U t.val i j + (x t).k i * U t j := by
  unfold commit
  rw [prior_succ, Finset.sum_insert (by simp [prior]), decay_succ x t.val.zero_le]
  simp only [decay, Finset.Ico_self, Finset.prod_empty, one_mul, mul_add, Finset.mul_sum]
  suffices eq : (∑ s ∈ prior M t.val, (∏ r ∈ Finset.Ico (s.val+1) (t.val+1), (x r).lam) *
      (x s).k i * U s j) = ∑ s ∈ prior M t.val, (x t).lam *
        ((∏ r ∈ Finset.Ico (s.val+1) t.val, (x r).lam) * (x s).k i * U s j) by rw [eq]; ring
  apply Finset.sum_congr rfl
  intro s hs
  rw [Finset.prod_Ico_succ_top (Finset.mem_filter.mp hs).2]
  ring

/-- Each solved row is the gated serial residual evaluated on the corresponding prefix. -/
theorem solved_residual (x : ℕ → Token d) (S : State d) (t : Fin M) (j : Fin d) :
    let P := projections (M := M) x S
    let U := solve x P
    U t j = (x t).beta * ((x t).v j -
      ∑ i, ((x t).lam * commit x S U t.val i j) * (x t).k i) := by
  intro P U
  let L : Matrix (Fin M) (Fin M) ℝ := coupling x
  have hd := unitLower_det L (fun i s hs => by simp [L, coupling, hs.not_gt])
  have eq := Matrix.mul_nonsing_inv (1 + L) (by simp [hd])
  have sys : (1 + L) * U = Matrix.of (fun (i : Fin M) j =>
      (x i).beta * ((x i).v j - decay x 0 (i.val + 1) * P j (.inl i))) := by
    dsimp only [U, solve]
    rw [← Matrix.mul_assoc, eq, Matrix.one_mul]
  rw [Matrix.add_mul, Matrix.one_mul] at sys
  have row := congrArg (fun A : Matrix (Fin M) (Fin d) ℝ => A t j) sys
  have lower : (L * U) t j = (x t).beta * (x t).lam *
      ∑ s ∈ prior M t.val, decay x (s.val + 1) t.val * dot (x t).k (x s).k * U s j := by
    simp only [Matrix.mul_apply, L, coupling, ite_mul, zero_mul, ← Finset.sum_filter,
      prior, Finset.mul_sum, mul_assoc]
    rfl
  have pred : (∑ i, ((x t).lam * commit x S U t.val i j) * (x t).k i) =
      (x t).lam * readLog x U t.val (x t).k (P j (.inl t)) j := by
    simp only [P, projections, Finset.sum_apply, Sum.elim_inl]
    rw [← project_commit x S U t.val (x t).k j]
    simp only [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intros
    ring
  change U t j + (L * U) t j = _ at row
  rw [lower] at row
  simp only [Matrix.of_apply, decay_succ x t.val.zero_le] at row
  rw [pred]
  unfold readLog
  linear_combination row

/-- Committing any accepted length, including zero and M, gives the exact serial state. -/
theorem deferred_commit_eq_serial (x : ℕ → Token d) (S : State d) (ha : a ≤ M) :
    commit x S (solve x (projections (M := M) x S)) a = serial x S a := by
  induction a with
  | zero => funext i j; simp [commit, decay, prior, serial]
  | succ n ih =>
    let t : Fin M := ⟨n, ha⟩
    funext i j
    rw [commit_succ x S _ t, solved_residual x S t j]
    simp only [t, ih (by omega), serial, stepGDN, GDNTreeWYAndBlockInverse.correction]

/-- All M post-update readouts share one stacked projection of the untouched initial state. -/
theorem readonly_verify (x : ℕ → Token d) (S : State d) :
    let P := projections (M := M) x S
    let U := solve x P
    ∀ (t : Fin M) (j : Fin d), readLog x U (t.val + 1) (x t).q (P j (.inr t)) j =
      ∑ i, (x t).q i * serial x S (t.val + 1) i j := by
  intro P U t j
  rw [← deferred_commit_eq_serial x S (M := M) t.isLt, project_commit]
  simp only [P, U, projections, Finset.sum_apply, Sum.elim_inr]

/-- At most a independent rank-one corrections are published at acceptance. -/
theorem commit_rank_le (x : ℕ → Token d) (S : State d) (U : Matrix (Fin M) (Fin d) ℝ)
    (ha : a ≤ M) :
    (Matrix.of (commit x S U a) - decay x 0 a • Matrix.of S).rank ≤ a := by
  let e := Fin.castLE ha
  let W : Matrix (Fin d) (Fin a) ℝ := fun i t => decay x (t.val + 1) a * (x t).k i
  let V : Matrix (Fin a) (Fin d) ℝ := fun t j => U (e t) j
  have eq : Matrix.of (commit x S U a) - decay x 0 a • Matrix.of S = W * V := by
    ext i j
    simp only [Matrix.sub_apply, Matrix.of_apply, Matrix.smul_apply, smul_eq_mul, commit,
      add_sub_cancel_left, Matrix.mul_apply, prior, Finset.sum_filter]
    symm
    apply Fintype.sum_of_injective e (fun _ _ h => Fin.ext (congrArg (Fin.val : Fin M → ℕ) h))
    · intro t ht
      have hn : ¬ t.val < a := fun h => ht ⟨⟨_, h⟩, Fin.ext rfl⟩
      simp [hn]
    · intro t
      simp [W, V, e, t.isLt]
  rw [eq]
  exact (W.rank_mul_le_left V).trans W.rank_le_width

/-- Retain the base with a verifier result of any type. The verifier has no state-write output. -/
def verifyBase {σ α : Type*} (verify : σ → α) (s : σ) := (s, verify s)

/-- Replaying the selected prefix on the retained base works even for machine-word operations. -/
theorem replay_prefix {σ τ α : Type*} (step : σ → τ → σ) (verify : σ → α) (s : σ)
    (draft : List τ) (n : ℕ) :
    (draft.take n).foldl step (verifyBase verify s).1 = (draft.take n).foldl step s ∧
    (draft.drop n).foldl step ((draft.take n).foldl step (verifyBase verify s).1) =
      draft.foldl step s := by
  refine ⟨rfl, ?_⟩
  rw [← List.foldl_append, List.take_append_drop]
  rfl

/-- Payload of M pairs of width-d FP32 vectors, excluding gates and scratch. -/
def logBytes (M d : ℕ) := 2 * M * d * 4

/-- Payload of M full FP32 square state snapshots. -/
def snapshotBytes (M d : ℕ) := M * d^2 * 4

/-- At width 128 every nonempty log is 64 times smaller than the corresponding snapshot stack. -/
theorem storage_economy (m : ℕ) :
    2 * snapshotBytes m d = d * logBytes m d ∧
    snapshotBytes m 128 = 64 * logBytes m 128 ∧
    (logBytes 8 128, snapshotBytes 8 128) = (8192, 524288) ∧
    (logBytes 16 128, snapshotBytes 16 128) = (16384, 1048576) := by
  unfold logBytes snapshotBytes
  constructor
  · ring
  constructor
  · ring
  decide

/-- Copying a displaced state back on rejection reads and writes the entire endpoint. -/
def rollbackBytes (displaced : Bool) (accepted draft bytes : ℕ) :=
  if displaced && decide (accepted < draft) then 2 * bytes else 0

/-- Restore traffic on partial rejection for an eagerly overwritten and a retained endpoint. -/
theorem rollback_traffic {n m : ℕ} (h : n < m) (bytes : ℕ) :
    rollbackBytes true n m bytes = 2 * bytes ∧ rollbackBytes false n m bytes = 0 ∧
    128^2 * 4 = 64 * 1024 ∧ 32 * 65536 = 2 * 2^20 ∧ 36 * (32 * 65536) = 72 * 2^20 := by
  simp [rollbackBytes, h]

/-- Normalized intensity counts one unit of state work per serial endpoint byte per token.
A resident block transfers two endpoints. A separate cold commit rereads the base. -/
theorem normalized_state_intensity (m bytes : ℝ) (hm : 0 < m) (hb : 0 < bytes) :
    (m * (2 * bytes)) / (m * (2 * bytes)) = 1 ∧
    (m * (2 * bytes)) / (2 * bytes) = m ∧ (m * (2 * bytes)) / (3 * bytes) = 2*m/3 := by
  constructor
  · field_simp
  constructor <;> field_simp

/-- Two zero-key updates with base (2^23+1)/2^23 and both decays 3/4.
The common output denominator is 2^27 and one ULP is 8 numerator units. -/
theorem binary32_deferred_witness :
    let s : ℤ := 2^23 + 1
    let serialNum := roundBinary32Numerator (roundBinary32Numerator (s * 3) * 3)
    let deferredNum := roundBinary32Numerator (s * roundBinary32Numerator (3 * 3))
    serialNum = 75497488 ∧ deferredNum = 75497480 ∧ serialNum - deferredNum = 8 := by decide

/-- For residual r = A Ũ - B, the exact solve error is T r. The induced infinity norm
gives the amplification bound for all errors accumulated in forming the residual. -/
theorem inverse_residual_error (A T : Matrix (Fin M) (Fin M) ℝ)
    (B U : Matrix (Fin M) (Fin d) ℝ) (h : T * A = 1) :
    U - T * B = T * (A * U - B) ∧
    ‖U - T * B‖ ≤ ‖T‖ * ‖A * U - B‖ ∧
    ∀ H : Matrix (Fin d) (Fin M) ℝ, ‖H * (U - T * B)‖ ≤ ‖H‖ * ‖T‖ * ‖A * U - B‖ := by
  have eq : T * (A * U - B) = U - T * B := by
    rw [Matrix.mul_sub, ← Matrix.mul_assoc, h, Matrix.one_mul]
  have bound := eq ▸ Matrix.linfty_opNorm_mul T (A * U - B)
  refine ⟨eq.symm, bound, fun H => ?_⟩
  rw [mul_assoc]
  exact (Matrix.linfty_opNorm_mul H _).trans (mul_le_mul_of_nonneg_left bound (norm_nonneg H))

/-- Adjacent-pair head layout. -/
def keyHead (v : Fin 32) : Fin 16 := ⟨v.val / 2, by omega⟩

/-- The supplied 32-head geometry gathers both full raw Gram tables independently of gates. -/
theorem paired_grams {C : ℕ} (q k : Fin 16 → Fin C → Fin d → ℝ) (h : Fin 16) :
    let left : Fin 32 := ⟨2*h.val, by omega⟩
    let right : Fin 32 := ⟨2*h.val+1, by omega⟩
    keyHead left = h ∧ keyHead right = h ∧
    gramPair (q (keyHead left)) (k (keyHead left)) =
      gramPair (q (keyHead right)) (k (keyHead right)) := by
  intro left right
  have hl : keyHead left = h := Fin.ext (by dsimp [left, keyHead]; omega)
  have hr : keyHead right = h := Fin.ext (by dsimp [right, keyHead]; omega)
  simp [hl, hr]

/-- One staging of both input panels and one construction of each dense Gram per pair. -/
theorem paired_work (C d : ℕ) :
    32 * (2*C*d) = 2 * (16 * (2*C*d)) ∧
    32*C^2*d - 16*C^2*d = 16*C^2*d ∧
    2 * (16*64^2*128) = (16777216 : ℕ) := by
  constructor
  · ring
  constructor
  · exact Nat.sub_eq_of_eq_add (by ring)
  decide

/-- Last readout for unit scalar keys/query, base zero, value-head B decay 1/2,
and right-hand side (1,0), when the supplied inverse is used for both residuals. -/
noncomputable def twoReadout (T : Matrix (Fin 2) (Fin 2) ℝ) := (1/2) * T 0 0 + T 1 0

/-- Distinct gates can change the inverse and give a 3/4 readout error on shared unit keys. -/
theorem divergent_inverse_witness :
    let A := (1 + GDNTreeWYAndBlockInverse.cohLower 2 1 1)⁻¹
    let B := (1 + GDNTreeWYAndBlockInverse.cohLower 2 (1/2) (1/2))⁻¹
    A ≠ B ∧ twoReadout B = 1/4 ∧ twoReadout A = -(1/2) ∧
      |twoReadout A - twoReadout B| = 3/4 := by
  dsimp only
  simp_rw [Matrix.inv_eq_right_inv (GDNTreeWYAndBlockInverse.coherent_inv_exact ..)]
  have ha : twoReadout (GDNTreeWYAndBlockInverse.cohInv 2 1 1) = -(1/2) := by
    norm_num [twoReadout, GDNTreeWYAndBlockInverse.cohInv, Fin.val_ofNat]
  have hb : twoReadout (GDNTreeWYAndBlockInverse.cohInv 2 (1/2) (1/2)) = 1/4 := by
    norm_num [twoReadout, GDNTreeWYAndBlockInverse.cohInv, Fin.val_ofNat]
  refine ⟨fun h => ?_, hb, ha, ?_⟩
  · rw [h, hb] at ha
    norm_num at ha
  · norm_num [ha, hb]

/-- One wave64 owns 16 key rows and b value columns per head, evenly striped across lanes.
Reserving 32 other registers leaves 32 accumulator registers under the four-wave budget. -/
theorem paired_vgpr_budget (b : ℕ) :
    (2 * 16 * b ≤ (64-32) * 64 ↔ b ≤ 64) ∧
    32 + 16*128/64 = (64 : ℕ) ∧ 32 + 2*16*128/64 = (96 : ℕ) ∧
    32 + 2*16*64/64 = (64 : ℕ) ∧ 4*64*64*4 = (65536 : ℕ) := by
  omega

/-- Single-buffer BF16 K,Q,V panels for C=64, with both full-width K,Q shared.
The static 48 KiB cap fixes the maximum paired V width. Full slabs fit the opt-in cap. -/
theorem paired_smem_budget (b : ℕ) :
    (2*64*128*2 + 2*64*b*2 ≤ 48*1024 ↔ b ≤ 64) ∧
    2*64*128*2 + 2*64*128*2 = (64*1024 : ℕ) ∧ 64*1024 ≤ (99*1024 : ℕ) ∧
    2*(48+1)*1024 ≤ (100*1024 : ℕ) ∧ 3*48 > (100 : ℕ) ∧
    2*48 > (64 : ℕ) ∧ 2*128*128*4 > (99*1024 : ℕ) := by
  omega

/-- Worker t mod G receives tile t in round t / G. A wave budget covers all tiles
exactly when it reaches the natural ceiling, including when the tile set is empty. -/
theorem static_modulo_waves {G : ℕ} (hg : 0 < G) (T w : ℕ) :
    (∀ t, t = t % G + G * (t / G)) ∧
    ((∀ t < T, t / G < w) ↔ T ⌈/⌉ G ≤ w) := by
  refine ⟨fun t => (Nat.mod_add_div t G).symm, ?_⟩
  rw [ceilDiv_le_iff_le_mul hg, Nat.mul_comm G w]
  simp_rw [Nat.div_lt_iff_lt_mul hg]
  constructor
  · intro h
    exact le_of_not_gt (fun hlt => (lt_irrefl _ (h _ hlt)))
  · exact fun h _ ht => ht.trans_le h

/-- In the two-wave regime precisely the workers indexed below T-G get a second tile. -/
theorem second_wave_tail {G T : ℕ} (h₁ : G < T) (h₂ : T < 2*G) :
    T ⌈/⌉ G = 2 ∧ (∀ b : Fin G, b.val + G < T ↔ b.val < T-G) ∧
    (T : ℝ) / (G * (T ⌈/⌉ G : ℕ)) = T / (2 * G) := by
  have hg : 0 < G := by omega
  have hh : T ⌈/⌉ G = 2 := by
    have hu : T ⌈/⌉ G ≤ 2 := (ceilDiv_le_iff_le_mul hg).2 (by omega)
    have hl : ¬ T ⌈/⌉ G ≤ 1 := fun he => by
      have := (ceilDiv_le_iff_le_mul hg).1 he
      omega
    omega
  refine ⟨hh, fun b => by omega, ?_⟩
  rw [hh]
  push_cast
  ring

/-- Exact tail size, idle count, useful fraction, and model latency cliff at 192/180. -/
theorem cliff_192_180 :
    (180 : ℕ) ⌈/⌉ 180 = 1 ∧ (192 : ℕ) ⌈/⌉ 180 = 2 ∧
    (Finset.univ.filter (fun b : Fin 180 => b.val + 180 < 192)).card = 12 ∧
    180 - 12 = (168 : ℕ) ∧ (192 : ℚ)/(2*180) = 8/15 := by
  refine ⟨by decide, by decide, ?_, by decide, by norm_num⟩
  have h : (Finset.univ.filter (fun b : Fin 180 => b.val + 180 < 192)) = Finset.Iio 12 := by
    ext b
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_Iio, Fin.lt_def]
    change _ ↔ b.val < 12
    omega
  simp [h]

/-- A linearized atomic dequeue assigns the next independent job to a least-loaded worker.
The list stores completed assignments in reverse dequeue order. -/
inductive ListQueue (G : ℕ) : List ℝ → (Fin G → ℝ) → Prop
  /-- All workers begin idle. -/
  | empty : ListQueue G [] (fun _ => 0)
  /-- Dispatch one nonnegative duration on any worker tied for the earliest finish. -/
  | dispatch {jobs loads} (prev : ListQueue G jobs loads) (worker : Fin G) (p : ℝ)
      (hp : 0 ≤ p) (least : ∀ i, loads worker ≤ loads i) :
      ListQueue G (p :: jobs) (Function.update loads worker (loads worker + p))

private theorem queue_work {G jobs loads} (q : ListQueue G jobs loads) :
    ∑ i, loads i = jobs.sum := by
  induction q with
  | empty => simp
  | @dispatch jobs loads _ w p _ _ ih =>
    rw [Finset.sum_update_of_mem (Finset.mem_univ w), List.sum_cons, ← ih]
    have he := Finset.add_sum_erase Finset.univ loads (Finset.mem_univ w)
    rw [Finset.sdiff_singleton_eq_erase]
    linarith

/-- Graham's load bound holds for every worker, including the one that finishes last.
The sharper coefficient implies the coarser average-plus-longest-job bound. -/
theorem graham_queue_bound {G jobs loads} (hg : 0 < G) (q : ListQueue G jobs loads)
    (D : ℝ) (hD : 0 ≤ D) (hmax : ∀ p ∈ jobs, p ≤ D) (i : Fin G) :
    loads i ≤ jobs.sum / G + (1 - 1/(G : ℝ))*D ∧ loads i ≤ jobs.sum / G + D := by
  have hg' : (0 : ℝ) < G := by exact_mod_cast hg
  have hg1 : (1 : ℝ) ≤ G := by exact_mod_cast hg
  have coef : 0 ≤ 1 - 1/(G : ℝ) := sub_nonneg.mpr ((div_le_one hg').2 hg1)
  suffices hl : loads i ≤ jobs.sum / G + (1 - 1/(G : ℝ))*D by
    refine ⟨hl, hl.trans (add_le_add_right ?_ _)⟩
    exact mul_le_of_le_one_left hD (by linarith [one_div_nonneg.mpr hg'.le])
  induction q generalizing i with
  | empty => simpa using mul_nonneg coef hD
  | @dispatch jobs loads prev w p hp least ih =>
    have hd := hmax p (by simp)
    have hW : (G : ℝ) * loads w ≤ jobs.sum := by
      simpa [queue_work prev] using Finset.sum_le_sum (s := Finset.univ) (fun j _ => least j)
    have hw : loads w ≤ jobs.sum / G := (le_div_iff₀ hg').2 (by linarith)
    simp only [List.sum_cons, add_div]
    by_cases hi : i = w
    · subst i
      rw [Function.update_self]
      have hc := mul_le_mul_of_nonneg_left hd coef
      linarith only [hw, hc, show (1 - 1/(G : ℝ))*p + p/G = p by ring]
    · rw [Function.update_of_ne hi]
      have hi' := ih (fun p h => hmax p (List.mem_cons_of_mem _ h)) i
      linarith [div_nonneg hp hg'.le]

/-- A single job of positive duration attains the sharper bound for every finite grid.
The looser average-plus-longest bound has strictly positive slack D/G here. -/
theorem graham_sharp {G : ℕ} (w : Fin G) (D : ℝ) (hd : 0 < D) :
    ∃ loads, ListQueue G [D] loads ∧ loads w = D/G + (1 - 1/(G : ℝ))*D ∧ loads w < D/G + D := by
  let loads := Function.update (fun _ : Fin G => (0 : ℝ)) w (0 + D)
  refine ⟨loads, ListQueue.dispatch ListQueue.empty w D hd.le (fun _ => le_rfl), ?_, ?_⟩
  · simp [loads]
    ring
  · have hg : (0 : ℝ) < G := by exact_mod_cast w.pos
    simp [loads, div_pos hd hg]

private theorem unit_job_loads {G jobs loads} (q : ListQueue G jobs loads)
    (units : ∀ p ∈ jobs, p = 1) (i : Fin G) : ∃ n : ℕ, loads i = n := by
  induction q generalizing i with
  | empty => exact ⟨0, by simp⟩
  | @dispatch jobs loads _ w p _ _ ih =>
    obtain ⟨n, hn⟩ := ih (fun p h => units p (List.mem_cons_of_mem _ h)) i
    by_cases hi : i = w
    · subst i
      exact ⟨n+1, by simp [hn, units p (by simp)]⟩
    · exact ⟨n, by simpa [hi] using hn⟩

private theorem equal_queue_budget {G n w : ℕ} (hg : 0 < G) {loads}
    (q : ListQueue G (List.replicate n 1) loads) :
    (∀ i, loads i ≤ (w : ℝ)) ↔ n ⌈/⌉ G ≤ w := by
  rw [ceilDiv_le_iff_le_mul hg]
  have total : (List.replicate n (1 : ℝ)).sum = n := by simp [List.sum_replicate]
  constructor
  · intro h
    have eq := (queue_work q).trans total
    have bound := Finset.sum_le_sum (s := Finset.univ) (fun i _ => h i)
    simp only [eq, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at bound
    exact_mod_cast bound
  · intro h i
    obtain ⟨b, hb⟩ := unit_job_loads q (fun _ hp => List.eq_of_mem_replicate hp) i
    have hg' : (0 : ℝ) < G := by exact_mod_cast hg
    have avg : (n : ℝ)/G ≤ w := (div_le_iff₀ hg').2 (by exact_mod_cast (Nat.mul_comm G w ▸ h))
    have bound := (graham_queue_bound hg q 1 zero_le_one
      (fun _ hp => (List.eq_of_mem_replicate hp).le) i).1
    rw [total, hb, mul_one] at bound
    have lt : (b : ℝ) < (w : ℝ) + 1 := by linarith [one_div_pos.mpr hg']
    have lt' : b < w + 1 := by exact_mod_cast lt
    rw [hb]
    exact_mod_cast Nat.le_of_lt_succ lt'

/-- Equal subtiles take 1/k tile times each. Both modulo dispatch and any least-load
queue have the same least wave budget. At 192/180 a full last wave requires 15 ∣ k. -/
theorem split_tile_waves {G k : ℕ} (hg : 0 < G) (T w : ℕ) :
    ((∀ t < k*T, t / G < w) ↔ (k*T) ⌈/⌉ G ≤ w) ∧
    (∀ loads, ListQueue G (List.replicate (k*T) 1) loads →
      ((∀ i, loads i ≤ (w : ℝ)) ↔ (k*T) ⌈/⌉ G ≤ w)) ∧
    (↑((2*192 : ℕ) ⌈/⌉ 180)/2 = (3/2 : ℚ) ∧ ↑((3*192 : ℕ) ⌈/⌉ 180)/3 = (4/3 : ℚ) ∧
      ↑((4*192 : ℕ) ⌈/⌉ 180)/4 = (5/4 : ℚ)) ∧ (180 ∣ 192*k ↔ 15 ∣ k) := by
  refine ⟨(static_modulo_waves hg _ _).2, fun _ q => equal_queue_budget hg q,
    by norm_num [Nat.ceilDiv_eq_add_pred_div], ?_⟩
  omega

/-- Break-even for an ideally balanced queue charging one serialized overhead per original tile. -/
theorem ideal_queue_break_even (T G : ℕ) (o tile : ℝ) :
    (T/G : ℝ)*tile + o*T < (T ⌈/⌉ G : ℕ)*tile ↔
      o*T < ((T ⌈/⌉ G : ℕ) - (T/G : ℝ))*tile := by
  constructor <;> intro h <;> linarith

/-- Actual subdivision pays k*T dequeues and the rounded number of subtile waves. -/
theorem split_queue_break_even {T G k : ℕ} (hn : 0 < k*T) (o tile : ℝ) :
    (((k*T) ⌈/⌉ G : ℕ) / (k : ℝ))*tile + o*(k*T) < (T ⌈/⌉ G : ℕ)*tile ↔
      o < (((T ⌈/⌉ G : ℕ) - ((k*T) ⌈/⌉ G : ℕ)/(k : ℝ))*tile) / (k*T) := by
  have hp : (0 : ℝ) < k*T := by exact_mod_cast hn
  rw [lt_div_iff₀ hp]
  constructor <;> intro h <;> linarith

/-- Exact serialized cost thresholds in units of one tile time at the 192/180 cliff. -/
theorem cliff_atomic_thresholds (tile o : ℝ) :
    ((192/180 : ℝ)*tile + 192*o < 2*tile ↔ o < (7/1440)*tile) ∧
    (3/2*tile + 384*o < 2*tile ↔ o < tile/768) ∧
    (4/3*tile + 576*o < 2*tile ↔ o < tile/864) ∧
    (5/4*tile + 768*o < 2*tile ↔ o < tile/1024) := by
  repeat' apply And.intro
  all_goals constructor <;> intro h <;> linarith

end MLResearch.GDNDeferredWYAndWaveTailScheduling
