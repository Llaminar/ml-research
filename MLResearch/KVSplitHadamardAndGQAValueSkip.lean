/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import MLResearch.QSAMoonshotHadamardQuant
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# Split Hadamard KV transforms and shared value-tile omission

The split is physical: RoPE acts on 32 coordinate pairs and each remaining block
has width 64. Byte counts below concern KV payloads and explicitly listed overheads.
Softmax error bounds hold deterministically. Variance comparisons assume centered,
uncorrelated coordinate noise and an additive mean-square-error model.
-/

namespace MLResearch.KVSplitHadamardAndGQAValueSkip

open Finset Matrix

/-- A query or key has 64 positional and 192 non-positional coordinates. -/
structure KeyVec where
  /-- Assemble the positional slab and the three non-positional blocks. -/
  mk ::
  /-- The slab on which the 32 RoPE rotations act. -/
  rope : Fin 64 → ℝ
  /-- The three blocks on which the key Hadamard transform acts. -/
  nope : Fin 3 → Fin 64 → ℝ

/-- A value head consists of four blocks of 64 coordinates. -/
abbrev ValVec := Fin 4 → Fin 64 → ℝ

/-- Matrix type of a single block transform. -/
abbrev BlockMatrix := Matrix (Fin 64) (Fin 64) ℝ

/-- Apply a single 64-dimensional block matrix. -/
noncomputable def matVec (H : BlockMatrix) (x : Fin 64 → ℝ) := H *ᵥ x

/-- Euclidean dot product across all 256 key coordinates. -/
noncomputable def keyDot (q k : KeyVec) : ℝ :=
  q.rope ⬝ᵥ k.rope + ∑ b, q.nope b ⬝ᵥ k.nope b

/-- Change basis independently in each non-positional key block. -/
noncomputable def splitKeyTransform (H : BlockMatrix) (x : KeyVec) : KeyVec :=
  ⟨x.rope, fun b => matVec H (x.nope b)⟩

/-- Change basis independently in all four value blocks. -/
noncomputable def splitValTransform (H : BlockMatrix) (v : ValVec) : ValVec :=
  fun b => matVec H (v b)

/-- Rotate positional coordinates indexed by i and i + 32 through angle θ i. -/
private noncomputable def rotatePairs (θ : Fin 32 → ℝ) (x : Fin 64 → ℝ) : Fin 64 → ℝ :=
  Fin.addCases (motive := fun _ : Fin (32 + 32) => ℝ)
    (fun i => Real.cos (θ i) * x (i.castAdd 32) - Real.sin (θ i) * x (i.natAdd 32))
    (fun i => Real.sin (θ i) * x (i.castAdd 32) + Real.cos (θ i) * x (i.natAdd 32))

/-- Apply the paired RoPE rotations to the positional slab, retaining all NoPE blocks. -/
noncomputable def applyRoPE (θ : Fin 32 → ℝ) (x : KeyVec) : KeyVec :=
  ⟨rotatePairs θ x.rope, x.nope⟩

/-- Applying the same orthogonal block transform to query and key preserves the full dot. -/
theorem splitKeyTransform_inner_eq (H : BlockMatrix) (hH : Hᵀ * H = 1) (q k : KeyVec) :
    keyDot (splitKeyTransform H q) (splitKeyTransform H k) = keyDot q k := by
  have block (x y : Fin 64 → ℝ) : (H *ᵥ x) ⬝ᵥ (H *ᵥ y) = x ⬝ᵥ y := by
    rw [← dotProduct_transpose_mulVec, mulVec_mulVec, hH, one_mulVec, dotProduct_comm y x]
  simp only [keyDot, splitKeyTransform, matVec, block]

/-- Arbitrary position-dependent RoPE rotations commute exactly with the split transform. -/
theorem splitKeyTransform_commutes_rope (H : BlockMatrix) (θ : Fin 32 → ℝ) (k : KeyVec) :
    splitKeyTransform H (applyRoPE θ k) = applyRoPE θ (splitKeyTransform H k) := by
  simp only [splitKeyTransform, applyRoPE]

/-- A symmetric orthogonal value transform decodes an arbitrary weighted sum in one pass. -/
theorem splitValTransform_linear_inv {ι : Type*} [Fintype ι] (H : BlockMatrix)
    (hH : Hᵀ * H = 1) (hs : Hᵀ = H) (w : ι → ℝ) (v : ι → ValVec) :
    splitValTransform H (∑ t, w t • splitValTransform H (v t)) = ∑ t, w t • v t := by
  rw [hs] at hH
  funext b
  simp only [splitValTransform, matVec, Finset.sum_apply, Pi.smul_apply, mulVec_sum,
    mulVec_smul, mulVec_mulVec, hH, one_mulVec]

/-- Every output of a flat normalized block on a spike of amplitude c has magnitude |c|/8. -/
theorem nope_block_sparse_crest_collapse (H : BlockMatrix) (flat : ∀ i j, |H i j| = 1 / 8)
    (c : ℝ) (i j : Fin 64) :
    |matVec H (fun k => if k = j then c else 0) i| = |c| / 8 := by
  simp [matVec, mulVec, dotProduct, mul_ite, abs_mul, flat, div_eq_inv_mul]

private theorem sylvester_symmetric (m : ℕ) :
    (QSAMoonshotHadamardQuant.sylvester m)ᵀ = QSAMoonshotHadamardQuant.sylvester m := by
  induction m with
  | zero => simp [QSAMoonshotHadamardQuant.sylvester]
  | succ m ih =>
    rw [QSAMoonshotHadamardQuant.sylvester, transpose_reindex, ← kroneckerMap_transpose, ih]
    congr 2
    ext i j
    fin_cases i <;> fin_cases j <;> rfl

/-- The normalized order-64 Sylvester matrix specified by six fixed doublings. -/
noncomputable def sylvester64 : BlockMatrix := (1 / 8 : ℝ) • QSAMoonshotHadamardQuant.sylvester 6

/-- The generated transform is orthogonal, symmetric, and has rational entry magnitude 1/8. -/
theorem sylvester64_spec : sylvester64ᵀ * sylvester64 = 1 ∧ sylvester64ᵀ = sylvester64 ∧
    ∀ i j, |sylvester64 i j| = 1 / 8 := by
  let W := QSAMoonshotHadamardQuant.sylvester 6
  have hw := QSAMoonshotHadamardQuant.sylvester_isHadamard 6
  have gram : Wᵀ * W = (64 : ℝ) • 1 := by
    simpa [W] using hw.conjTranspose_mul
  constructor
  · change ((1 / 8 : ℝ) • W)ᵀ * ((1 / 8 : ℝ) • W) = 1
    rw [transpose_smul, smul_mul_assoc, Matrix.mul_smul, gram, smul_smul, smul_smul]
    norm_num
  constructor
  · rw [sylvester64, transpose_smul, sylvester_symmetric]
  · intro i j
    change |(1 / 8 : ℝ) * W i j| = _
    rcases Unitary.mem_iff_eq_one_or_eq_neg_one.mp (hw.apply_mem i j) with h | h <;>
      norm_num [W, h]

private def halfIndex (m : ℕ) : Fin 2 × Fin (2 ^ m) ≃ Fin (2 ^ (m + 1)) :=
  finProdFinEquiv.trans (finCongr (by rw [pow_succ, Nat.mul_comm]))

private theorem doubled_entry (m : ℕ) (a b : Fin 2) (i j : Fin (2 ^ m)) :
    QSAMoonshotHadamardQuant.sylvester (m + 1) (halfIndex m (a, i)) (halfIndex m (b, j)) =
      (!![1, 1; 1, -1] : Matrix (Fin 2) (Fin 2) ℝ) a b * QSAMoonshotHadamardQuant.sylvester m i j := by
  let I := (halfIndex m).symm (halfIndex m (a, i))
  let J := (halfIndex m).symm (halfIndex m (b, j))
  change (!![1, 1; 1, -1] : Matrix (Fin 2) (Fin 2) ℝ) I.1 J.1 *
    QSAMoonshotHadamardQuant.sylvester m I.2 J.2 = _
  simp [I, J]

/-- Unnormalized Walsh-Hadamard butterfly. Each stage adds or subtracts the two
transformed halves. The only input data are the vector coordinates. -/
noncomputable def butterfly : (m : ℕ) → (Fin (2 ^ m) → ℝ) → (Fin (2 ^ m) → ℝ)
  | 0, x => x
  | m + 1, x =>
    let left := butterfly m (fun j => x (halfIndex m (0, j)))
    let right := butterfly m (fun j => x (halfIndex m (1, j)))
    fun k =>
      let (a, i) := (halfIndex m).symm k
      if a = 0 then left i + right i else left i - right i

private theorem butterfly_correct (m : ℕ) (x : Fin (2 ^ m) → ℝ) :
    butterfly m x = QSAMoonshotHadamardQuant.sylvester m *ᵥ x := by
  induction m with
  | zero => simp [butterfly, QSAMoonshotHadamardQuant.sylvester]
  | succ m ih =>
    funext k
    obtain ⟨⟨a, i⟩, rfl⟩ := (halfIndex m).surjective k
    rw [butterfly]
    simp only [Equiv.symm_apply_apply, ih, mulVec, dotProduct]
    rw [← (halfIndex m).sum_comp (fun j =>
      QSAMoonshotHadamardQuant.sylvester (m + 1) (halfIndex m (a, i)) j * x j),
      Fintype.sum_prod_type, Fin.sum_univ_two]
    simp_rw [doubled_entry]
    fin_cases a <;> simp [sub_eq_add_neg]

/-- Six butterfly stages followed by division by eight implement the dense
normalized block transform without storing any rotation-matrix entries. -/
theorem sylvester64_matrix_free (x : Fin 64 → ℝ) :
    matVec sylvester64 x = fun i => butterfly 6 x i / 8 := by
  rw [butterfly_correct]
  funext i
  simp only [matVec, sylvester64, smul_mulVec, Pi.smul_apply, smul_eq_mul]
  ring

/-! ## Byte accounting -/

/-- Rotation-table bytes for a specified number of dense FP32 square matrices. -/
def rotationTableBytes (tables width : ℕ) : ℕ := tables * width * width * 4

/-- A generated transform stores zero dense tables. A dense matrix and its transpose
occupy 512 KiB per head and layer, or 12 MiB for the 24 head-layer pairs. -/
theorem rotation_matrix_storage :
    rotationTableBytes 0 256 = 0 ∧ rotationTableBytes 2 256 = 524288 ∧
    rotationTableBytes 2 256 = 512 * 1024 ∧
    12 * 2 * rotationTableBytes 2 256 = 12 * 1024 ^ 2 := by decide

/-- Combined key and value bytes per head in the stated INT4 layout, including scales. -/
def packedHeadBytes : ℕ := (2 * 256 * 4) / 8 + 32

/-- Combined key and value bytes per head in FP16. -/
def fp16HeadBytes : ℕ := 2 * 256 * 2

/-- With two KV heads the payload is 576 versus 2048 bytes per token per layer.
Packing retains 9/32 of the bytes, saving 23/32 or 71.875 percent. -/
theorem packed_kv_traffic_capacity :
    packedHeadBytes = 288 ∧ fp16HeadBytes = 1024 ∧ 2 * packedHeadBytes = 576 ∧
    2 * fp16HeadBytes = 2048 ∧
    (packedHeadBytes : ℝ) / fp16HeadBytes = 9 / 32 ∧
    1 - (packedHeadBytes : ℝ) / fp16HeadBytes = 23 / 32 ∧
    (23 / 32 : ℝ) * 100 = 71.875 ∧ (fp16HeadBytes : ℝ) / packedHeadBytes = 32 / 9 := by
  norm_num [packedHeadBytes, fp16HeadBytes]

/-- Exact bytes for 262144 tokens, two KV heads, and the stated number of layer reads. -/
def cacheBytes (layers headBytes : ℕ) : ℕ := 262144 * 2 * layers * headBytes

/-- The twelve-layer trunk falls from 6144 to 1728 MiB, saving 4416 MiB. -/
theorem trunk_kv_capacity :
    cacheBytes 12 fp16HeadBytes = 6144 * 1024 ^ 2 ∧
    cacheBytes 12 packedHeadBytes = 1728 * 1024 ^ 2 ∧
    cacheBytes 12 fp16HeadBytes - cacheBytes 12 packedHeadBytes = 4416 * 1024 ^ 2 := by decide

/-- A Dense0 FP16 hop exceeds all twelve QSA layers' 48 + 384 MiB row traffic.
Eight predictor hops fall from 4096 to 1152 MiB, saving 2944 MiB. -/
theorem dense0_predictor_dominance :
    cacheBytes 1 fp16HeadBytes = 512 * 1024 ^ 2 ∧ cacheBytes 1 packedHeadBytes = 144 * 1024 ^ 2 ∧
    (48 + 384 : ℕ) = 432 ∧ (48 + 384) * 1024 ^ 2 < cacheBytes 1 fp16HeadBytes ∧
    8 * cacheBytes 1 fp16HeadBytes = 4096 * 1024 ^ 2 ∧
    8 * cacheBytes 1 packedHeadBytes = 1152 * 1024 ^ 2 ∧
    8 * (cacheBytes 1 fp16HeadBytes - cacheBytes 1 packedHeadBytes) = 2944 * 1024 ^ 2 := by decide

/-! ## Deterministic softmax perturbations -/

variable {N : ℕ}

private noncomputable def partition (z : Fin N → ℝ) : ℝ := ∑ i, Real.exp (z i)

/-- Normalized exponential weight of a token. The perturbation theorems assume a nonempty row. -/
noncomputable def softmaxWeight (z : Fin N → ℝ) (i : Fin N) : ℝ := Real.exp (z i) / partition z

/-- One coordinate of a softmax-weighted value output. -/
noncomputable def softmaxMean (z v : Fin N → ℝ) : ℝ := ∑ i, softmaxWeight z i * v i

private theorem partition_pos [NeZero N] (z : Fin N → ℝ) : 0 < partition z :=
  sum_pos (fun i _ => Real.exp_pos (z i)) univ_nonempty

private theorem weight_nonneg [NeZero N] (z : Fin N → ℝ) (i : Fin N) : 0 ≤ softmaxWeight z i :=
  div_nonneg (Real.exp_pos _).le (partition_pos z).le

private theorem weight_sum [NeZero N] (z : Fin N → ℝ) : ∑ i, softmaxWeight z i = 1 := by
  simp only [softmaxWeight, ← sum_div]
  exact div_self (partition_pos z).ne'

/-- Every perturbed token retains at least exp(-2ε) times its original probability. -/
theorem softmax_weight_floor [NeZero N] {z z' : Fin N → ℝ} {ε : ℝ}
    (hz : ∀ i, |z' i - z i| ≤ ε) (i : Fin N) :
    Real.exp (-(2 * ε)) * softmaxWeight z i ≤ softmaxWeight z' i := by
  have hZ : partition z' ≤ Real.exp ε * partition z := by
    unfold partition
    rw [mul_sum]
    apply sum_le_sum
    intro j _
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith [(abs_le.mp (hz j)).2])
  have hlo : Real.exp (z i - ε) ≤ Real.exp (z' i) :=
    Real.exp_le_exp.mpr (by linarith [(abs_le.mp (hz i)).1])
  calc
    _ = Real.exp (z i - ε) / (Real.exp ε * partition z) := by
      rw [show -(2 * ε) = -ε - ε by ring, Real.exp_sub, Real.exp_neg, Real.exp_sub]
      unfold softmaxWeight
      ring
    _ ≤ _ := div_le_div₀ (Real.exp_pos _).le hlo (partition_pos z') hZ

/-- Two-sided pointwise likelihood-ratio bounds for a perturbed softmax row. -/
theorem softmax_weight_sandwich [NeZero N] {z z' : Fin N → ℝ} {ε : ℝ}
    (hz : ∀ i, |z' i - z i| ≤ ε) (i : Fin N) :
    Real.exp (-(2 * ε)) * softmaxWeight z i ≤ softmaxWeight z' i ∧
    softmaxWeight z' i ≤ Real.exp (2 * ε) * softmaxWeight z i := by
  refine ⟨softmax_weight_floor hz i, ?_⟩
  have rev := softmax_weight_floor (z := z') (z' := z)
    (fun j => (abs_sub_comm (z j) (z' j)).le.trans (hz j)) i
  have h := mul_le_mul_of_nonneg_left rev (Real.exp_pos (2 * ε)).le
  rwa [← mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, one_mul] at h

/-- The L¹ distance of the two probability rows is at most twice their residual mass
after subtracting the common floor, hence at most 4ε. Total variation is half this distance. -/
theorem softmax_weight_l1_le [NeZero N] {z z' : Fin N → ℝ} {ε : ℝ}
    (hz : ∀ i, |z' i - z i| ≤ ε) :
    (∑ i, |softmaxWeight z' i - softmaxWeight z i|) ≤ 2 * (1 - Real.exp (-(2 * ε))) ∧
    2 * (1 - Real.exp (-(2 * ε))) ≤ 4 * ε := by
  let α := Real.exp (-(2 * ε))
  have hε := (abs_nonneg _).trans (hz 0)
  have hα : 0 ≤ 1 - α := sub_nonneg.mpr (Real.exp_le_one_iff.mpr (by linarith))
  have point (i) : |softmaxWeight z' i - softmaxWeight z i| ≤
      (softmaxWeight z' i - α * softmaxWeight z i) + (1 - α) * softmaxWeight z i := by
    have ha : 0 ≤ softmaxWeight z' i - α * softmaxWeight z i := sub_nonneg.mpr (softmax_weight_floor hz i)
    have hb := mul_nonneg hα (weight_nonneg z i)
    apply abs_le.mpr
    constructor <;> linarith only [ha, hb]
  constructor
  · calc
      _ ≤ _ := sum_le_sum fun i _ => point i
      _ = _ := by
        simp only [sum_add_distrib, sum_sub_distrib, ← mul_sum, weight_sum, mul_one, α]
        ring
  · linarith [Real.add_one_le_exp (-(2 * ε))]

private theorem weighted_abs_le {ι : Type*} [Fintype ι] (p x : ι → ℝ) (R : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hx : ∀ i, |x i| ≤ R) :
    |∑ i, p i * x i| ≤ (∑ i, p i) * R := by
  refine (abs_sum_le_sum_abs ..).trans ?_
  rw [sum_mul]
  exact sum_le_sum fun i _ => by
    rw [abs_mul, abs_of_nonneg (hp i)]
    exact mul_le_mul_of_nonneg_left (hx i) (hp i)

private theorem value_change_le [NeZero N] (z v v' : Fin N → ℝ) {ε : ℝ}
    (hv : ∀ i, |v' i - v i| ≤ ε) : |softmaxMean z v' - softmaxMean z v| ≤ ε := by
  have h := weighted_abs_le (softmaxWeight z) (fun i => v' i - v i) ε (weight_nonneg z) hv
  simpa only [mul_sub, sum_sub_distrib, weight_sum, one_mul, softmaxMean] using h

/-- Globally, the logit perturbation costs at most the centered value radius times
1 - exp(-2εK). The residual probability after removing the common floor has this mass. -/
theorem softmax_kv_perturbation_floor_le [NeZero N] {z z' v v' : Fin N → ℝ} {εK εV R : ℝ}
    (hz : ∀ i, |z' i - z i| ≤ εK) (hv : ∀ i, |v' i - v i| ≤ εV)
    (hR : ∀ i, |v i - softmaxMean z v| ≤ R) :
    |softmaxMean z' v' - softmaxMean z v| ≤ (1 - Real.exp (-(2 * εK))) * R + εV := by
  let α := Real.exp (-(2 * εK))
  let r i := softmaxWeight z' i - α * softmaxWeight z i
  have hr i : 0 ≤ r i := sub_nonneg.mpr (softmax_weight_floor hz i)
  have mass : ∑ i, r i = 1 - α := by simp only [r, sum_sub_distrib, ← mul_sum, weight_sum, mul_one]
  have residual : ∑ i, r i * (v i - softmaxMean z v) = softmaxMean z' v - softmaxMean z v := by
    simp only [r, sub_mul, mul_sub, mul_assoc, sum_sub_distrib, ← sum_mul, ← mul_sum, weight_sum,
      one_mul, softmaxMean]
    ring
  have bound := weighted_abs_le r (fun i => v i - softmaxMean z v) R hr hR
  rw [residual, mass] at bound
  calc
    _ ≤ |softmaxMean z' v' - softmaxMean z' v| + |softmaxMean z' v - softmaxMean z v| :=
      abs_sub_le _ _ _
    _ ≤ _ := by simpa only [add_comm εV] using add_le_add (value_change_le z' v v' hv) bound

/-- The exponential worst-case K+V bound in terms of the exact row's centered radius. -/
theorem softmax_kv_perturbation_le [NeZero N] {z z' v v' : Fin N → ℝ} {εK εV R : ℝ}
    (hz : ∀ i, |z' i - z i| ≤ εK) (hv : ∀ i, |v' i - v i| ≤ εV)
    (hR : ∀ i, |v i - softmaxMean z v| ≤ R) :
    |softmaxMean z' v' - softmaxMean z v| ≤ (Real.exp (2 * εK) - 1) * R + εV := by
  apply (softmax_kv_perturbation_floor_le hz hv hR).trans
  apply add_le_add (mul_le_mul_of_nonneg_right _ ((abs_nonneg _).trans (hR 0))) le_rfl
  linarith [Real.add_one_le_exp (-(2 * εK)), Real.add_one_le_exp (2 * εK)]

/-- Values in [a,b] give both a saturating global diameter bound and its linear
corollary 2 εK (b-a) + εV, with no small-perturbation assumption. -/
theorem softmax_kv_perturbation_diameter_le [NeZero N] {z z' v v' : Fin N → ℝ} {εK εV a b : ℝ}
    (hz : ∀ i, |z' i - z i| ≤ εK) (hv : ∀ i, |v' i - v i| ≤ εV)
    (hab : ∀ i, a ≤ v i ∧ v i ≤ b) :
    |softmaxMean z' v' - softmaxMean z v| ≤ (1 - Real.exp (-(2 * εK))) * (b - a) + εV ∧
    (1 - Real.exp (-(2 * εK))) * (b - a) + εV ≤ 2 * εK * (b - a) + εV := by
  have avg_const (c : ℝ) : (∑ i, softmaxWeight z i * c) = c := by rw [← sum_mul, weight_sum, one_mul]
  have hlo : a ≤ softmaxMean z v := (avg_const a).symm.le.trans
    (sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hab i).1 (weight_nonneg z i))
  have hhi : softmaxMean z v ≤ b := (sum_le_sum fun i _ =>
    mul_le_mul_of_nonneg_left (hab i).2 (weight_nonneg z i)).trans (avg_const b).le
  constructor
  · apply softmax_kv_perturbation_floor_le hz hv
    intro i
    exact abs_le.mpr ⟨by linarith [(hab i).1], by linarith [(hab i).2]⟩
  · exact add_le_add_left (mul_le_mul_of_nonneg_right (by linarith [Real.add_one_le_exp (-(2 * εK))])
      (sub_nonneg.mpr (hlo.trans hhi))) _

/-- Global linear K+V perturbation bound for any value interval of width b - a. -/
theorem softmax_kv_perturbation_linear_le [NeZero N] {z z' v v' : Fin N → ℝ} {εK εV a b : ℝ}
    (hz : ∀ i, |z' i - z i| ≤ εK) (hv : ∀ i, |v' i - v i| ≤ εV)
    (hab : ∀ i, a ≤ v i ∧ v i ≤ b) :
    |softmaxMean z' v' - softmaxMean z v| ≤ 2 * εK * (b - a) + εV := by
  obtain ⟨hfloor, hlinear⟩ := softmax_kv_perturbation_diameter_le hz hv hab
  exact hfloor.trans hlinear

/-! ## Variance of centered, uncorrelated quantization errors -/

/-- Second moment of a weighted sum of centered coordinate errors over a finite ensemble.
For probability masses ρ and centered errors e, this is the output variance. -/
noncomputable def linearNoiseVariance {ι Ω : Type*} [Fintype ι] [Fintype Ω]
    (ρ : Ω → ℝ) (e : ι → Ω → ℝ) (w : ι → ℝ) : ℝ :=
  ∑ s, ρ s * (∑ i, w i * e i s) ^ 2

/-- Diagonal covariance with common variance σ² gives the exact weighted output variance. -/
theorem uncorrelated_linear_variance {ι Ω : Type*} [Fintype ι] [DecidableEq ι] [Fintype Ω]
    (ρ : Ω → ℝ) (e : ι → Ω → ℝ) (w : ι → ℝ) (σ : ℝ)
    (cov : ∀ i j, ∑ s, ρ s * (e i s * e j s) = if i = j then σ ^ 2 else 0) :
    linearNoiseVariance ρ e w = (∑ i, w i ^ 2) * σ ^ 2 := by
  have expand (s : Ω) : ρ s * (∑ i, w i * e i s) ^ 2 =
      ∑ i, ∑ j, (w i * w j) * (ρ s * (e i s * e j s)) := by
    rw [sq, sum_mul_sum]
    simp only [mul_sum]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  unfold linearNoiseVariance
  simp_rw [expand]
  rw [sum_comm]
  conv_lhs => congr; rfl; ext i; rw [sum_comm]
  simp only [← mul_sum, cov, mul_ite, mul_zero, sum_ite_eq, mem_univ, ite_true, sum_mul, sq]

/-- A token of mass at least c forces a squared-weight gain of at least c².
The same gain multiplies V variance under diagonal token-noise covariance. -/
theorem sharp_attention_v_variance_law {Ω : Type*} [Fintype Ω] (p : Fin N → ℝ) (i : Fin N)
    {c : ℝ} (hc : 0 ≤ c) (hi : c ≤ p i) (ρ : Ω → ℝ) (e : Fin N → Ω → ℝ) (σV : ℝ)
    (cov : ∀ j k, ∑ s, ρ s * (e j s * e k s) = if j = k then σV ^ 2 else 0) :
    c ^ 2 ≤ ∑ j, p j ^ 2 ∧ linearNoiseVariance ρ e p = (∑ j, p j ^ 2) * σV ^ 2 := by
  exact ⟨(pow_le_pow_left₀ hc hi 2).trans (single_le_sum (fun j _ => sq_nonneg (p j)) (mem_univ i)),
    uncorrelated_linear_variance ρ e p σV cov⟩

/-- In a probability row with a unit-mass token the V-noise variance gain is exactly one. -/
theorem sharp_attention_unit_gain (p : Fin N → ℝ) (hp : ∀ j, 0 ≤ p j) (mass : ∑ j, p j = 1)
    (i : Fin N) (hi : p i = 1) : ∑ j, p j ^ 2 = 1 := by
  apply le_antisymm
  · apply le_trans _ mass.le
    apply sum_le_sum
    intro j _
    have hj := (single_le_sum (f := p) (fun k _ => hp k) (mem_univ j)).trans_eq mass
    nlinarith [mul_nonneg (hp j) (sub_nonneg.mpr hj)]
  · simpa only [hi, one_pow] using single_le_sum (fun j _ => sq_nonneg (p j)) (mem_univ i)

/-- Scaling each query coordinate by 1/√d gives logit variance ‖q‖₂² σK² / d. -/
theorem scaled_logit_variance {d : ℕ} (hd : 0 < d) {Ω : Type*} [Fintype Ω]
    (ρ : Ω → ℝ) (e : Fin d → Ω → ℝ) (q : Fin d → ℝ) (σK : ℝ)
    (cov : ∀ j k, ∑ s, ρ s * (e j s * e k s) = if j = k then σK ^ 2 else 0) :
    linearNoiseVariance ρ e (fun j => q j / √(d : ℝ)) = ((∑ j, q j ^ 2) / d) * σK ^ 2 := by
  rw [uncorrelated_linear_variance ρ e _ σK cov]
  simp only [div_pow, Real.sq_sqrt (show (0 : ℝ) ≤ d by exact_mod_cast hd.le), ← sum_div]

/-- At width 256 the scaled dot uses 1/16. Unit RMS yields unit variance gain,
whereas a unit Euclidean query yields a variance gain of 1/256. -/
theorem qfn_logit_variance {Ω : Type*} [Fintype Ω] (ρ : Ω → ℝ) (e : Fin 256 → Ω → ℝ)
    (q : Fin 256 → ℝ) (σK : ℝ)
    (cov : ∀ j k, ∑ s, ρ s * (e j s * e k s) = if j = k then σK ^ 2 else 0) :
    ((∑ j, q j ^ 2) = 256 → linearNoiseVariance ρ e (fun j => q j / 16) = σK ^ 2) ∧
    ((∑ j, q j ^ 2) = 1 → linearNoiseVariance ρ e (fun j => q j / 16) = σK ^ 2 / 256) := by
  have h := scaled_logit_variance (by decide : 0 < 256) ρ e q σK cov
  norm_num at h
  constructor <;> intro energy <;> rw [h, energy] <;> ring

/-- In an additive MSE budget, doubling V's noise amplitude worsens total MSE
exactly when the extra V variance exceeds the modeled key-side saving K_gain/d. -/
theorem sharp_attention_mse_tradeoff {d : ℕ} (p : Fin N → ℝ) (σV keyMSE keyGain : ℝ) :
    keyMSE + (∑ i, p i ^ 2) * σV ^ 2 <
        (keyMSE - keyGain / d) + (∑ i, p i ^ 2) * (2 * σV) ^ 2 ↔
      keyGain / d < (∑ i, p i ^ 2) * 3 * σV ^ 2 := by
  constructor <;> intro h <;> linarith only [h]

/-! ## Shared physical value tiles -/

variable {ι : Type*} [Fintype ι] {T g : ℕ}

/-- Total attention weight of all tokens assigned to a physical tile. -/
noncomputable def tileMass (p : ι → ℝ) (tile : ι → Fin T) (t : Fin T) : ℝ :=
  ∑ i ∈ univ.filter (fun i => tile i = t), p i

/-- Radius-weighted mass budget for replacing all omitted tiles by their centers. -/
noncomputable def tileBudget (p : ι → ℝ) (tile : ι → Fin T) (r : Fin T → ℝ)
    (U : Finset (Fin T)) : ℝ := ∑ t ∈ U, tileMass p tile t * r t

/-- One output coordinate after replacing the values of omitted tiles by their stored centers. -/
noncomputable def tileApprox (p v : ι → ℝ) (tile : ι → Fin T) (μ : Fin T → ℝ)
    (U : Finset (Fin T)) : ℝ := ∑ i, p i * (if tile i ∈ U then μ (tile i) else v i)

/-- Center replacement costs at most the sum of tile masses times radii. The proof applies
to every nonnegative row, including normalized softmax rows and empty omission sets. -/
theorem v_tile_center_omission_le (p v : ι → ℝ) (tile : ι → Fin T) (μ r : Fin T → ℝ)
    (U : Finset (Fin T)) (hp : ∀ i, 0 ≤ p i) (hv : ∀ i, |v i - μ (tile i)| ≤ r (tile i)) :
    |(∑ i, p i * v i) - tileApprox p v tile μ U| ≤ tileBudget p tile r U := by
  let S := univ.filter (fun i => tile i ∈ U)
  have err : (∑ i, p i * v i) - tileApprox p v tile μ U = ∑ i ∈ S, p i * (v i - μ (tile i)) := by
    rw [tileApprox, ← sum_sub_distrib, sum_filter]
    apply sum_congr rfl
    intro i _
    by_cases h : tile i ∈ U <;> simp [h, mul_sub]
  rw [err]
  calc
    _ ≤ ∑ i ∈ S, |p i * (v i - μ (tile i))| := abs_sum_le_sum_abs ..
    _ ≤ ∑ i ∈ S, p i * r (tile i) := sum_le_sum fun i _ => by
      rw [abs_mul, abs_of_nonneg (hp i)]
      exact mul_le_mul_of_nonneg_left (hv i) (hp i)
    _ = ∑ t ∈ U, ∑ i ∈ univ.filter (fun i => tile i = t), p i * r (tile i) :=
      (sum_fiberwise_eq_sum_filter univ U tile _).symm
    _ = _ := by
      unfold tileBudget tileMass
      apply sum_congr rfl
      intro t _
      rw [sum_mul]
      exact sum_congr rfl fun i hi => by rw [(mem_filter.mp hi).2]

/-- Physical tiles skippable by every sibling head. For zero heads the intersection is universal. -/
def sharedSkip (admissible : Fin g → Finset (Fin T)) : Finset (Fin T) :=
  univ.filter fun t => ∀ h, t ∈ admissible h

/-- A physical tile can be omitted exactly when every sibling permits its omission. -/
theorem mem_sharedSkip {admissible : Fin g → Finset (Fin T)} {t : Fin T} :
    t ∈ sharedSkip admissible ↔ ∀ h, t ∈ admissible h := by simp [sharedSkip]

/-- For a nonempty group the consumer intersection is the finite lattice infimum. -/
theorem sharedSkip_eq_inf' (admissible : Fin g → Finset (Fin T)) (hg : (univ : Finset (Fin g)).Nonempty) :
    sharedSkip admissible = univ.inf' hg admissible := by
  ext t
  simp [mem_sharedSkip]

/-- Physical omission can save no more tiles than any single head's certificate permits. -/
theorem gqa_intersection_le_min (admissible : Fin g → Finset (Fin T)) (h : Fin g) :
    (sharedSkip admissible).card ≤ (admissible h).card :=
  card_le_card (fun _ ht => mem_sharedSkip.mp ht h)

/-- A shared physical omission respects each sibling's individual error tolerance. -/
theorem gqa_v_skip_intersection_sound (p : Fin g → ι → ℝ) (v : ι → ℝ) (tile : ι → Fin T)
    (μ r : Fin T → ℝ) (admissible : Fin g → Finset (Fin T)) (tol : Fin g → ℝ)
    (hp : ∀ h i, 0 ≤ p h i) (hr : ∀ t, 0 ≤ r t) (hv : ∀ i, |v i - μ (tile i)| ≤ r (tile i))
    (cert : ∀ h, tileBudget (p h) tile r (admissible h) ≤ tol h) (h : Fin g) :
    |(∑ i, p h i * v i) - tileApprox (p h) v tile μ (sharedSkip admissible)| ≤ tol h := by
  apply (v_tile_center_omission_le _ _ _ _ _ _ (hp h) hv).trans
  apply le_trans _ (cert h)
  exact sum_le_sum_of_subset_of_nonneg (fun _ ht => mem_sharedSkip.mp ht h)
    (fun t _ _ => mul_nonneg (sum_nonneg fun i _ => hp h i) (hr t))

/-- If each exact output's tolerance interval encodes to the same bits, skipping the
intersection gives exactly the original encoded output for every sibling head. -/
theorem gqa_v_skip_rounding_eq {Bits : Type*} (encode : ℝ → Bits) (p : Fin g → ι → ℝ)
    (v : ι → ℝ) (tile : ι → Fin T) (μ r : Fin T → ℝ) (admissible : Fin g → Finset (Fin T))
    (tol : Fin g → ℝ) (hp : ∀ h i, 0 ≤ p h i) (hr : ∀ t, 0 ≤ r t)
    (hv : ∀ i, |v i - μ (tile i)| ≤ r (tile i))
    (cert : ∀ h, tileBudget (p h) tile r (admissible h) ≤ tol h)
    (cell : ∀ h x, |(∑ i, p h i * v i) - x| ≤ tol h → encode x = encode (∑ i, p h i * v i))
    (h : Fin g) :
    encode (tileApprox (p h) v tile μ (sharedSkip admissible)) = encode (∑ i, p h i * v i) :=
  cell h _ (gqa_v_skip_intersection_sound p v tile μ r admissible tol hp hr hv cert h)

/-- Head h fetches private pair h among tiles 0–23 and one of the local pairs in tiles
24–31. The parameter counts the distinct local pairs for the examples below. -/
def divergentSkips (localPairs : ℕ) (h : Fin 12) : Finset (Fin 32) :=
  univ.filter fun t => t.val / 2 ≠ h.val ∧ t.val / 2 ≠ 12 + h.val % localPairs

/-- Two globally shared hot tiles plus two distinct hot tiles per head cover 26 tiles.
With two or four distinct local pairs, the same 28/32 individual skip counts yield
only four or zero physical skips respectively. -/
theorem gqa_divergent_collapse_witness :
    (∀ h, (divergentSkips 1 h).card = 28 ∧ (divergentSkips 2 h).card = 28 ∧
      (divergentSkips 4 h).card = 28) ∧
    (sharedSkip (divergentSkips 1)).card = 6 ∧
    (sharedSkip (divergentSkips 2)).card = 4 ∧
    (sharedSkip (divergentSkips 4)).card = 0 := by
  decide

/-! ## Main-KV traffic and the break-even point -/

/-- Bytes read by a full pass over the key and value tiles. -/
def baseBytes (T kTileBytes vTileBytes : ℕ) : ℕ := T * (kTileBytes + vTileBytes)

/-- QK-first bytes include every key, fetched values, metadata, and spills. -/
def qkFirstBytes (T skipped kTileBytes vTileBytes metaBytes spillBytes : ℕ) : ℕ :=
  T * kTileBytes + (T - skipped) * vTileBytes + metaBytes + spillBytes

/-- Strict traffic savings occur exactly when the avoided V traffic exceeds all overhead. -/
theorem qk_first_v_skip_breakeven (T skipped k v metaBytes spill : ℕ) (hs : skipped ≤ T) :
    qkFirstBytes T skipped k v metaBytes spill < baseBytes T k v ↔ metaBytes + spill < skipped * v := by
  have h : (T - skipped) * v + skipped * v = T * v := by
    rw [← Nat.add_mul, Nat.sub_add_cancel hs]
  unfold qkFirstBytes baseBytes
  rw [Nat.mul_add]
  omega

/-- For positive equal-sized tiles and zero overhead, the traffic fraction depends
only on the fetched tile count. Fetching even one V tile keeps it strictly above one half. -/
theorem qk_first_equal_size_ceiling (T skipped bytes : ℕ) (hT : 0 < T) (hb : 0 < bytes)
    (hs : skipped ≤ T) :
    (qkFirstBytes T skipped bytes bytes 0 0 : ℝ) / baseBytes T bytes bytes =
      ((T : ℝ) + (T - skipped : ℕ)) / (2 * T) ∧
    ((1 / 2 : ℝ) < (qkFirstBytes T skipped bytes bytes 0 0 : ℝ) / baseBytes T bytes bytes ↔
      skipped < T) := by
  have ht : 0 < (T : ℝ) := by exact_mod_cast hT
  have hb' : 0 < (bytes : ℝ) := by exact_mod_cast hb
  have ratio : (qkFirstBytes T skipped bytes bytes 0 0 : ℝ) / baseBytes T bytes bytes =
      ((T : ℝ) + (T - skipped : ℕ)) / (2 * T) := by
    simp only [qkFirstBytes, baseBytes, add_zero, Nat.cast_add, Nat.cast_mul]
    field_simp
    ring
  refine ⟨ratio, ?_⟩
  rw [ratio, lt_div_iff₀ (by positivity), Nat.cast_sub hs]
  exact_mod_cast (show (1 / 2 : ℝ) * (2 * T) < T + (T - (skipped : ℝ)) ↔ (skipped : ℝ) < T by
    constructor <;> intro h <;> linarith)

end MLResearch.KVSplitHadamardAndGQAValueSkip
