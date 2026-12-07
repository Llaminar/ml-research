/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.KVSplitHadamardAndGQAValueSkip
import MLResearch.GDNContractiveQuantAndDecay
import Mathlib.Data.List.Dedup
import Mathlib.Data.Nat.Log

/-!
# Tensor-parallel reductions and hyper-connections

The algebra uses real-valued partials. Wire volumes count bytes sent per rank
under balanced exchanges. Codec equality is equality of whole records, including
their scales. A byte rounds up only after all bits in its stream have been counted.
-/

namespace MLResearch.TPCollectiveHadamardAndParallelHC

open Finset Matrix
open KVSplitHadamardAndGQAValueSkip (sylvester64 sylvester64_spec)

noncomputable section

variable {ρ ι κ : Type*}

/-! ## H4. Orthogonal folding and peak-scaled transport -/

/-- Folding a common output transform into every projection preserves the decoded weighted sum. -/
theorem folded_allreduce_weighted [Fintype ρ] [Fintype ι] [DecidableEq ι] [Fintype κ]
    (Q : Matrix ι ι ℝ) (hQ : Qᵀ * Q = 1) (W : ρ → Matrix ι κ ℝ)
    (u : ρ → κ → ℝ) (α : ρ → ℝ) :
    Qᵀ *ᵥ (∑ p, α p • ((Q * W p) *ᵥ u p)) = ∑ p, α p • (W p *ᵥ u p) := by
  simp only [mulVec_sum, mulVec_smul, mulVec_mulVec, ← Matrix.mul_assoc, hQ, Matrix.one_mul]

/-- Both the folded and online rotations decode the exact unweighted sum. -/
theorem folded_online_allreduce [Fintype ρ] [Fintype ι] [DecidableEq ι] [Fintype κ]
    (Q : Matrix ι ι ℝ) (hQ : Qᵀ * Q = 1) (W : ρ → Matrix ι κ ℝ) (u : ρ → κ → ℝ) :
    Qᵀ *ᵥ (∑ p, (Q * W p) *ᵥ u p) = ∑ p, W p *ᵥ u p ∧
    Qᵀ *ᵥ (∑ p, Q *ᵥ (W p *ᵥ u p)) = ∑ p, W p *ᵥ u p := by
  have h := folded_allreduce_weighted Q hQ W u (fun _ => 1)
  simpa only [one_smul, mulVec_mulVec] using And.intro h h

/-- Requantizing the stored weights contributes exactly the decoded sum of their residuals.
The inverse rotation preserves the squared energy of that sum. -/
theorem folded_weight_residual [Fintype ρ] [Fintype ι] [DecidableEq ι] [Fintype κ]
    (Q : Matrix ι ι ℝ) (hQ : Qᵀ * Q = 1) (W stored E : ρ → Matrix ι κ ℝ)
    (u : ρ → κ → ℝ) (h : ∀ p, stored p = Q * W p + E p) :
    let δ := Qᵀ *ᵥ (∑ p, stored p *ᵥ u p) - ∑ p, W p *ᵥ u p
    let v := ∑ p, E p *ᵥ u p
    δ = Qᵀ *ᵥ v ∧ (∑ i, δ i ^ 2) = ∑ i, v i ^ 2 := by
  intro δ v
  have residual : δ = Qᵀ *ᵥ v := by
    dsimp only [δ, v]
    simp_rw [h, add_mulVec]
    rw [sum_add_distrib, mulVec_add, (folded_online_allreduce Q hQ W u).1, add_sub_cancel_left]
  refine ⟨residual, ?_⟩
  rw [residual]
  simp only [sq]
  change (Qᵀ *ᵥ v) ⬝ᵥ (Qᵀ *ᵥ v) = v ⬝ᵥ v
  rw [dotProduct_transpose_mulVec, mulVec_mulVec, mul_eq_one_comm.mp hQ, one_mulVec]

/-- One six-stage online butterfly, relative to the dense and ideally sharded projections. -/
theorem online_butterfly_fraction {P : ℝ} (hP : 0 < P) :
    6 * 2560 / (2 * 2560 * 6144 : ℝ) = 1 / 2048 ∧
    6 * 2560 / (2 * 2560 * 6144 / P) = P / 2048 ∧
    100 * (1 / 2048 : ℝ) = 0.048828125 := by
  exact ⟨by norm_num, by field_simp; ring, by norm_num⟩

/-- One exact endpoint removes one half-cell error term. Saturating the other cells attains it. -/
theorem peak_block_bound_sharp (e : Fin 64 → ℝ) (j : Fin 64) (M L : ℝ)
    (hj : e j = 0) (h : ∀ i, i ≠ j → |e i| ≤ M / (2 * L)) :
    (∑ i, e i ^ 2) ≤ 63 * (M / (2 * L)) ^ 2 ∧
    ((∀ i, i ≠ j → e i = M / (2 * L)) → (∑ i, e i ^ 2) = 63 * (M / (2 * L)) ^ 2) := by
  have split := sum_erase_add (s := univ) (f := fun i => e i ^ 2) (mem_univ j)
  rw [hj] at split
  simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, add_zero] at split
  rw [← split]
  have cost : (∑ _i ∈ (univ.erase j), (M / (2 * L)) ^ 2) = 63 * (M / (2 * L)) ^ 2 := by
    simp [card_erase_of_mem]
  rw [← cost]
  refine ⟨sum_le_sum fun i hi => ?_, fun he => sum_congr rfl fun i hi => ?_⟩
  · simpa using pow_le_pow_left₀ (abs_nonneg _) (h i (mem_erase.mp hi).1) 2
  · rw [he i (mem_erase.mp hi).1]

/-- Every output sees exactly one eighth of a lone spike, plus at most one eighth of the
noise's ℓ¹ mass. -/
theorem near_one_hot_envelope (M : ℝ) (hM : 0 ≤ M) (η : Fin 64 → ℝ) (j i : Fin 64) :
    |(sylvester64 *ᵥ Pi.single j M) i| = M / 8 ∧
    |(sylvester64 *ᵥ (Pi.single j M + η)) i| ≤ (M + ∑ k, |η k|) / 8 := by
  have spike : |(sylvester64 *ᵥ Pi.single j M) i| = M / 8 := by
    simp [mulVec_single, abs_mul, sylvester64_spec.2.2, abs_of_nonneg hM, div_eq_mul_inv, mul_comm]
  have noise : |(sylvester64 *ᵥ η) i| ≤ (1 / 8) * ∑ k, |η k| := calc
    _ ≤ ∑ k, |sylvester64 i k * η k| := abs_sum_le_sum_abs ..
    _ = _ := by simp only [abs_mul, sylvester64_spec.2.2, mul_sum]
  refine ⟨spike, ?_⟩
  rw [mulVec_add, Pi.add_apply]
  linarith only [abs_add_le ((sylvester64 *ᵥ Pi.single j M) i) ((sylvester64 *ᵥ η) i), spike, noise]

private def halves (m : ℕ) : Fin 2 × Fin (2 ^ m) ≃ Fin (2 ^ (m + 1)) :=
  finProdFinEquiv.trans (finCongr (by rw [pow_succ, Nat.mul_comm]))

private theorem sylvester_step (m : ℕ) (a b : Fin 2) (i j : Fin (2 ^ m)) :
    QSAMoonshotHadamardQuant.sylvester (m + 1) (halves m (a, i)) (halves m (b, j)) =
      (!![1, 1; 1, -1] : Matrix (Fin 2) (Fin 2) ℝ) a b *
        QSAMoonshotHadamardQuant.sylvester m i j := by
  let I := (halves m).symm (halves m (a, i))
  let J := (halves m).symm (halves m (b, j))
  change (!![1, 1; 1, -1] : Matrix (Fin 2) (Fin 2) ℝ) I.1 J.1 *
    QSAMoonshotHadamardQuant.sylvester m I.2 J.2 = _
  simp [I, J]

private theorem sylvester_dc (m : ℕ) (j : Fin (2 ^ m)) :
    QSAMoonshotHadamardQuant.sylvester m 0 j = 1 := by
  induction m with
  | zero =>
    have hj : j = 0 := Fin.ext (by have := j.isLt; norm_num at *)
    rw [hj]
    simp [QSAMoonshotHadamardQuant.sylvester]
  | succ m ih =>
    obtain ⟨⟨b, k⟩, rfl⟩ := (halves m).surjective j
    change QSAMoonshotHadamardQuant.sylvester (m + 1) (halves m (0, 0)) _ = _
    rw [sylvester_step, ih]
    fin_cases b <;> norm_num

private theorem dc_row (i : Fin 64) : sylvester64 0 i = 1 / 8 := by
  change (1 / 8 : ℝ) * QSAMoonshotHadamardQuant.sylvester 6 0 i = _
  rw [sylvester_dc, mul_one]

/-- Exact representability by a symmetric integer code at the supplied block peak. -/
def onPeakGrid (levels : ℕ) (peak x : ℝ) : Prop :=
  ∃ k : ℤ, |k| ≤ (levels : ℤ) ∧ x = peak * k / levels

private theorem no_seventh_quarter : ¬ onPeakGrid 7 (31 / 4) (1 / 4) ∧
    ¬ onPeakGrid 7 (31 / 4) (-(1 / 4)) := by
  constructor <;> rintro ⟨k, _, hk⟩
  · have h : 31 * (k : ℝ) = 7 := by linarith
    exact (show ¬ 31 * k = 7 by omega) (by exact_mod_cast h)
  · have h : 31 * (k : ℝ) = -7 := by linarith
    exact (show ¬ 31 * k = -7 by omega) (by exact_mod_cast h)

/-- Flipping one of 64 unit entries gives an exact raw INT4 block. The rotated block has
one peak of 31/4 and 63 magnitudes of 1/4, all off the integer grid. -/
theorem hadamard_int4_counterexample (j : Fin 64) :
    let x := fun k : Fin 64 => if k = j then (-1 : ℝ) else 1
    let y := sylvester64 *ᵥ x
    (∀ k, onPeakGrid 7 1 (x k)) ∧ y 0 = 31 / 4 ∧
      ∀ i, i ≠ 0 → |y i| = 1 / 4 ∧ ¬ onPeakGrid 7 (31 / 4) (y i) := by
  intro x y
  have dc : sylvester64 *ᵥ Pi.single 0 (8 : ℝ) = fun _ => 1 := by
    rw [← sylvester64_spec.2.1, mulVec_single]
    funext i
    change sylvester64 0 i * 8 = _
    rw [dc_row]
    norm_num
  have hx : x = sylvester64 *ᵥ Pi.single 0 (8 : ℝ) - Pi.single j 2 := by
    rw [dc]
    funext i
    by_cases h : i = j <;> norm_num [x, h]
  have hy : y = Pi.single 0 8 - sylvester64 *ᵥ Pi.single j 2 := by
    dsimp only [y]
    have gram := sylvester64_spec.1
    rw [sylvester64_spec.2.1] at gram
    rw [hx, mulVec_sub, mulVec_mulVec, gram, one_mulVec]
  refine ⟨fun k => ?_, ?_, fun i hi => ?_⟩
  · by_cases h : k = j
    · exact ⟨-7, by decide, by norm_num [x, h]⟩
    · exact ⟨7, by decide, by norm_num [x, h]⟩
  · norm_num [hy, mulVec_single, dc_row]
  · have mag : |y i| = 1 / 4 := by
      simp [hy, hi, mulVec_single, abs_mul, sylvester64_spec.2.2]
      norm_num
    refine ⟨mag, ?_⟩
    rcases eq_or_eq_neg_of_abs_eq mag with h | h
    · rw [h]; exact no_seventh_quarter.1
    · rw [h]; exact no_seventh_quarter.2

/-- Expansion by unordered rank pairs, including the deterministic orthogonal-error case. -/
theorem rank_error_decomposition [Fintype ι] (e : ℕ → ι → ℝ) (P : ℕ) :
    let energy := ∑ p ∈ range P, ∑ i, e p i ^ 2
    let cross := fun p q => ∑ i, e p i * e q i
    (∑ i, (∑ p ∈ range P, e p i) ^ 2) =
      energy + 2 * ∑ q ∈ range P, ∑ p ∈ range q, cross p q ∧
    ((∀ q < P, ∀ p < q, cross p q = 0) →
      (∑ i, (∑ p ∈ range P, e p i) ^ 2) = energy) := by
  dsimp only
  have expand (n : ℕ) : (∑ i, (∑ p ∈ range n, e p i) ^ 2) =
      (∑ p ∈ range n, ∑ i, e p i ^ 2) +
      2 * ∑ q ∈ range n, ∑ p ∈ range q, ∑ i, e p i * e q i := by
    induction n with
    | zero => simp
    | succ n ih =>
      simp only [sum_range_succ, add_sq, sum_add_distrib]
      simp_rw [mul_assoc, sum_mul, ← mul_sum]
      rw [ih, sum_comm (s := univ) (t := range n)]
      ring
  refine ⟨expand P, fun h => ?_⟩
  rw [expand]
  have hz : (∑ q ∈ range P, ∑ p ∈ range q, ∑ i, e p i * e q i) = 0 :=
    sum_eq_zero fun q hq => sum_eq_zero fun p hp => h q (mem_range.mp hq) p (mem_range.mp hp)
  simp [hz]

/-- A common norm budget gives the sharp linear worst case, attained by aligned equal errors. -/
theorem rank_error_triangle_sharp {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (P : ℕ) (e : Fin P → E) (ε : ℝ) (h : ∀ p, ‖e p‖ ≤ ε) (v : E) :
    ‖∑ p, e p‖ ≤ P * ε ∧ ‖∑ _p : Fin P, v‖ = P * ‖v‖ := by
  refine ⟨(norm_sum_le ..).trans ?_, ?_⟩
  · simpa using sum_le_sum (s := univ) (fun p _ => h p)
  · simp [← Nat.cast_smul_eq_nsmul ℝ, norm_smul]

/-- Any finite law with zero pairwise cross moments has additive mean squared error.
The identity is homogeneous in the outcome weights, so normalization is optional. -/
theorem additive_rounding_mse {Ω : Type*} [Fintype Ω] [Fintype ι] (μ : Ω → ℝ)
    (e : Ω → ℕ → ι → ℝ) (P : ℕ)
    (h : ∀ q < P, ∀ p < q, (∑ w, μ w * ∑ i, e w p i * e w q i) = 0) :
    (∑ w, μ w * ∑ i, (∑ p ∈ range P, e w p i) ^ 2) =
      ∑ p ∈ range P, ∑ w, μ w * ∑ i, e w p i ^ 2 := by
  simp_rw [(rank_error_decomposition _ P).1, mul_add, sum_add_distrib]
  have cross : (∑ w, μ w * (2 * ∑ q ∈ range P, ∑ p ∈ range q, ∑ i, e w p i * e w q i)) = 0 := by
    simp_rw [show ∀ x y : ℝ, x * (2 * y) = 2 * (x * y) by intros; ring, ← mul_sum]
    suffices (∑ w, μ w * ∑ q ∈ range P, ∑ p ∈ range q, ∑ i, e w p i * e w q i) = 0 by
      simp [this]
    simp_rw [mul_sum (s := range _)]
    rw [sum_comm]
    apply sum_eq_zero
    intro q hq
    rw [sum_comm]
    exact sum_eq_zero fun p hp => h q (mem_range.mp hq) p (mem_range.mp hp)
  rw [cross, add_zero]
  simp_rw [mul_sum (s := range P)]
  exact sum_comm

/-- Independent rank draws use the product of their finite laws. Centering each coordinate
removes every cross term and leaves the sum of the single-rank marginal errors. -/
theorem independent_centered_rounding_mse {Ω : Type*} [Fintype ρ] [DecidableEq ρ] [Fintype Ω]
    [Fintype ι] (μ : ρ → Ω → ℝ) (e : ρ → Ω → ι → ℝ)
    (mass : ∀ p, ∑ a, μ p a = 1) (centered : ∀ p i, ∑ a, μ p a * e p a i = 0) :
    (∑ ω : ρ → Ω, (∏ p, μ p (ω p)) * ∑ i, (∑ p, e p (ω p) i) ^ 2) =
    ∑ p, ∑ a, μ p a * ∑ i, e p a i ^ 2 := by
  classical
  let expect (f : (ρ → Ω) → ℝ) := ∑ ω, (∏ p, μ p (ω p)) * f ω
  have product (f : ρ → Ω → ℝ) :
      expect (fun ω => ∏ p, f p (ω p)) = ∏ p, ∑ a, μ p a * f p a := by
    simp only [expect, ← prod_mul_distrib]
    rw [Fintype.prod_sum]
  let atRank (p : ρ) (f : Ω → ℝ) (r : ρ) (a : Ω) := if r = p then f a else 1
  have marginal (p : ρ) (f : Ω → ℝ) :
      expect (fun ω => f (ω p)) = ∑ a, μ p a * f a := by
    have h := product (atRank p f)
    simpa [atRank, mul_ite, sum_ite_irrel, mass] using h
  have cross (p q : ρ) (hpq : p ≠ q) (i : ι) :
      expect (fun ω => e p (ω p) i * e q (ω q) i) = 0 := by
    let f := fun r a => atRank p (fun b => e p b i) r a * atRank q (fun b => e q b i) r a
    have term : (∑ a, μ p a * f p a) = 0 := by simp [f, atRank, hpq, centered]
    have h := (product f).trans (prod_eq_zero (mem_univ p) term)
    simp only [f, prod_mul_distrib] at h
    simpa [atRank] using h
  have expand (ω : ρ → Ω) (i : ι) :
      (∑ p, e p (ω p) i) ^ 2 = ∑ p, ∑ q, e p (ω p) i * e q (ω q) i := by
    simp only [sq, sum_mul, mul_sum]
    exact sum_comm
  have collapse (i : ι) (p : ρ) :
      (∑ q, expect (fun ω => e p (ω p) i * e q (ω q) i)) = ∑ a, μ p a * e p a i ^ 2 := by
    rw [sum_eq_single p]
    · simp_rw [← sq]
      exact marginal p (fun a => e p a i ^ 2)
    · exact fun q _ hq => cross p q hq.symm i
    · simp
  calc
    _ = ∑ i, ∑ p, ∑ q, expect (fun ω => e p (ω p) i * e q (ω q) i) := by
      simp only [expect, expand, mul_sum]
      rw [sum_comm]
      apply sum_congr rfl
      intro i _
      rw [sum_comm]
      exact sum_congr rfl fun _ _ => sum_comm
    _ = _ := by
      simp_rw [collapse, mul_sum]
      rw [sum_comm]
      exact sum_congr rfl fun _ _ => sum_comm

/-- Fixed write gains propagate the output error as an outer product. -/
theorem downstream_hc_write_energy [Fintype ρ] [Fintype ι] (s : ρ → ℝ) (e : ι → ℝ)
    (ΔT : ρ → ι → ℝ) (h : ∀ b i, ΔT b i = s b * e i) :
    (∑ b, ∑ i, ΔT b i ^ 2) = (∑ b, s b ^ 2) * (∑ i, e i ^ 2) := by
  simp_rw [h, mul_pow, ← mul_sum, ← sum_mul]

/-- Count remote peers times shard sizes in each exchange. The middle protocol returns
completed FP32 shards, and the last protocol re-encodes them at the owner. -/
theorem collective_wire_laws {P : ℝ} (hP : 1 < P) (C F : ℝ) :
    let a := (P - 1) / P
    (P - 1) * (C / P) + (P - 1) * (F / P) = a * (C + F) ∧
    (P - 1) * (C / P) + (P - 1) * (C / P) = 2 * a * C ∧
    ((P - 1) * C < 2 * a * F ↔ P * C < 2 * F) ∧
    (0 < C → (2 * a * F) / (2 * a * C) = F / C) ∧
    (P - 1) * (P * (C / P)) = (P - 1) * C := by
  intro a
  have hp : 0 < P := by linarith
  have hm : 0 < P - 1 := by linarith
  refine ⟨by dsimp [a]; ring, by dsimp [a]; ring, ?_, fun hc => ?_, by field_simp⟩
  · change _ < 2 * ((P - 1) / P) * F ↔ _
    rw [show 2 * ((P - 1) / P) * F = (P - 1) * (2 * F / P) by ring,
      mul_lt_mul_iff_right₀ hm, lt_div_iff₀ hp, mul_comm C P]
  · dsimp [a]
    field_simp

/-- The TP8 scaled-INT8 gather exceeds FP32 ring traffic. Two compressed legs keep the
full format ratio at both precisions. -/
theorem tp8_wire_ledger :
    (8 - 1) * 68 = (476 : ℕ) ∧ 2 * (7 / 8 : ℝ) * 256 = 448 ∧ (448 : ℕ) < 476 ∧
    (2 * (7 / 8 : ℝ) * 256) / (2 * (7 / 8) * 68) = 64 / 17 ∧
    (256 / 68 : ℝ) = 64 / 17 ∧ (3.76 : ℝ) < 64 / 17 ∧
    (256 / 36 : ℝ) = 64 / 9 ∧ (7.11 : ℝ) < 64 / 9 := by
  norm_num

/-! ## H5. Row ownership, branch ownership and serial latency -/

/-- Gathering owner-local applications of any row kernel restores token order. The two
collective legs conserve wire volume and balanced row ownership divides trunk residency. -/
theorem sequence_parallel_conservation {τ υ σ : Type*} (layout : τ ≃ ρ × ι)
    (x : τ → υ) (kernel : υ → σ) (a B Fh : ℝ) {P : ℝ} (hP : 0 < P) :
    (fun t => kernel (x (layout.symm (layout t)))) = kernel ∘ x ∧
    a * B * Fh + a * B * Fh = 2 * a * B * Fh ∧
    (40960 * (B / P)) * P = 40960 * B ∧ 40960 * (B / P) = 40960 * B / P ∧
    (40960 * 4096 : ℕ) = 160 * 2 ^ 20 ∧ (40960 * 4096 / 4 : ℕ) = 40 * 2 ^ 20 := by
  exact ⟨by simp [Function.comp_def], by ring, by field_simp, by ring, by decide, by decide⟩

/-- Reduce branch contributions to both preactivations before computing gates. Any gate
function of the two completed reductions then gives the identical mixed read at each feature. -/
theorem branch_parallel_equivalence [Fintype ρ] [DecidableEq ρ] [Fintype ι]
    (owner : Fin 4 → ρ) (D : Fin 4 → Matrix κ ι ℝ) (J : Fin 4 → Matrix (Fin 4) ι ℝ)
    (n : Fin 4 → ι → ℝ) (gate : (κ → ℝ) → (Fin 4 → ℝ) → Fin 4 → ι → ℝ) :
    let ds := ∑ b, D b *ᵥ n b
    let js := ∑ b, J b *ᵥ n b
    let dp := ∑ p, ∑ b ∈ univ.filter (owner · = p), D b *ᵥ n b
    let jp := ∑ p, ∑ b ∈ univ.filter (owner · = p), J b *ᵥ n b
    dp = ds ∧ jp = js ∧ ∀ i,
      (∑ p, (1 / 4 : ℝ) * ∑ b ∈ univ.filter (owner · = p), gate dp jp b i * n b i) =
      (1 / 4 : ℝ) * ∑ b, gate ds js b i * n b i := by
  intro ds js dp jp
  have hd : dp = ds := sum_fiberwise_of_maps_to (fun b _ => mem_univ (owner b)) _
  have hj : jp = js := sum_fiberwise_of_maps_to (fun b _ => mem_univ (owner b)) _
  refine ⟨hd, hj, fun i => ?_⟩
  rw [hd, hj, ← mul_sum, sum_fiberwise_of_maps_to (fun b _ => mem_univ (owner b))]

/-- QFN FP32 branch collectives carry the joint bottleneck/logits and the mixed read. -/
theorem branch_payload_ledger :
    320 * 4 + 4 * 4 = (1296 : ℕ) ∧ (40960 / 1296 : ℝ) > 31.6 ∧
    2560 * 4 = (10240 : ℕ) ∧ 1296 + 10240 = (11536 : ℕ) := by norm_num

/-- Replicated mixer latency with aggregate ring startup A. -/
def tR (P W B S Fh D L A : ℝ) : ℝ :=
  (W + B * S) / D + 2 * ((P - 1) / P) * B * Fh / L + A

/-- Branch-sharded mixer latency with three collective calls. -/
def tB (P W B S Fh Ch D L A : ℝ) : ℝ :=
  (W + B * S) / (P * D) + 2 * ((P - 1) / P) * B * (Fh + Ch) / L + 3 * A

/-- Sequence-sharded mixer latency with a second call overhead. -/
def tS (P W B S Fh D L A lam : ℝ) : ℝ :=
  (W + B * S / P) / D + 2 * ((P - 1) / P) * B * Fh / L + A + lam

/-- All pairwise strict crossovers of the three latency models, including startup. -/
theorem latency_crossovers {P D L : ℝ} (hP : 1 < P) (hD : 0 < D) (hL : 0 < L)
    (W B S Fh Ch A lam : ℝ) :
    let a := (P - 1) / P
    let R := tR P W B S Fh D L A
    let T := tB P W B S Fh Ch D L A
    let U := tS P W B S Fh D L A lam
    (T < R ↔ a * (W + B * S) / D > 2 * a * B * Ch / L + 2 * A) ∧
    (T < U ↔ a * W / D > 2 * a * B * Ch / L + 2 * A - lam) ∧
    (U < R ↔ a * B * S / D > lam) := by
  have hp : 0 < P := by linarith
  dsimp [tR, tB, tS]
  constructor
  · field_simp
    constructor <;> intro h <;> linarith only [h]
  constructor
  · field_simp
    constructor <;> intro h <;> linarith only [h]
  · have cancel (x y z t : ℝ) : x + z + A + t < y + z + A ↔ x + t < y := by
      constructor <;> intro h <;> linarith
    rw [cancel]
    field_simp
    constructor <;> intro h <;> linarith only [h]

/-- Warm weights and zero startup leave a strict link-to-HBM bandwidth threshold. -/
theorem warm_weight_crossover {P D L B S : ℝ} (hP : 1 < P) (hD : 0 < D) (hL : 0 < L)
    (hB : 0 < B) (hS : 0 < S) (Fh Ch : ℝ) :
    (tB P 0 B S Fh Ch D L 0 < tR P 0 B S Fh D L 0 ↔ L / D > 2 * Ch / S) ∧
    (2 * 11536 / 122880 : ℝ) = 23072 / 122880 ∧
    (18.7755 : ℝ) < 100 * (23072 / 122880) ∧ 100 * (23072 / 122880 : ℝ) < 18.7765 := by
  refine ⟨?_, by norm_num, by norm_num, by norm_num⟩
  rw [(latency_crossovers hP hD hL 0 B S Fh Ch 0 0).1]
  have hp : 0 < P := by linarith
  have ha : 0 < ((P - 1) / P) * B := mul_pos (div_pos (by linarith) hp) hB
  simp only [zero_add, mul_zero, add_zero]
  change 2 * _ * B * Ch / L < _ * (B * S) / D ↔ 2 * Ch / S < L / D
  rw [show 2 * ((P - 1) / P) * B * Ch / L = (((P - 1) / P) * B) * (2 * Ch / L) by ring,
    show (P - 1) / P * (B * S) / D = (((P - 1) / P) * B) * (S / D) by ring,
    mul_lt_mul_iff_right₀ ha, div_lt_div_iff₀ hL hD, div_lt_div_iff₀ hS hD, mul_comm S L]

/-! ## H6. Factor transport and disjoint subspaces -/

/-- Fresh coefficients plus a fresh basis, in equal-width words. Independent factor gathers
pay for every remote rank. The integer QFN cutoff includes the strict boundary. -/
theorem fresh_factor_crossovers {P : ℝ} (hP : 1 < P) (B H r : ℕ) :
    (B * r + r * H < B * H ↔ r * (B + H) < B * H) ∧
    ((P - 1) * (B * r + r * H : ℝ) < 2 * ((P - 1) / P) * (B * H : ℝ) ↔
      P * r * (B + H) < 2 * B * H) ∧
    (0 < r → ¬ r * (1 + H) < H) ∧
    (r * (128 + 2560) < 128 * 2560 ↔ r ≤ 121) ∧
    128 * 2560 < (122 : ℕ) * (128 + 2560) := by
  refine ⟨by rw [Nat.mul_add, Nat.mul_comm r B], ?_, ?_, by omega, by decide⟩
  · rw [(collective_wire_laws hP _ _).2.2.1]
    ring_nf
  · intro hr
    have h := Nat.mul_le_mul_right (1 + H) hr
    omega

/-- Shared-basis reduction is exact precisely when the summed residual vanishes.
For orthonormal columns the residual factor is the complementary orthogonal projector. -/
theorem shared_basis_exact_iff [Fintype ρ] [Fintype ι] [DecidableEq ι] [Fintype κ]
    {β : Type*} (X : ρ → Matrix β ι ℝ) (V : Matrix ι κ ℝ) :
    (∑ p, (X p * V) * Vᵀ) = ∑ p, X p ↔ (∑ p, X p) * (1 - V * Vᵀ) = 0 := by
  rw [Matrix.mul_sub, Matrix.mul_one, sub_eq_zero, ← Matrix.sum_mul, ← Matrix.sum_mul,
    Matrix.mul_assoc, eq_comm]

/-- Coordinates owned by one of four equal rank-r partials. -/
def blockIndices {r : ℕ} (p : Fin 4) : Finset (Fin (4 * r)) :=
  univ.map ⟨fun k : Fin r => finProdFinEquiv (p, k),
    fun _ _ h => congrArg Prod.snd (finProdFinEquiv.injective h)⟩

private theorem mem_block_iff {r : ℕ} (i : Fin (4 * r)) (p : Fin 4) :
    i ∈ blockIndices p ↔ p = (finProdFinEquiv.symm i : Fin 4 × Fin r).1 := by
  obtain ⟨⟨q,k⟩, rfl⟩ := finProdFinEquiv.surjective i
  simp only [blockIndices, mem_map, mem_univ, true_and, Equiv.symm_apply_apply]
  change (∃ a, finProdFinEquiv (p, a) = finProdFinEquiv (q, k)) ↔ p = q
  simp [Prod.ext_iff]

/-- Four disjoint coordinate partials each have rank r and energy r. Their sum is the
identity in dimension 4r. Keeping one block attains the sharp lower bound for every
rank-at-most-r approximation, including approximations mixing all four blocks. -/
theorem four_disjoint_rank_loss {r : ℕ} (hr : 0 < r) :
    let X := fun p : Fin 4 => GDNContractiveQuantAndDecay.retainedIdentity 1 (blockIndices (r := r) p)
    let T : Matrix (Fin (4 * r)) (Fin (4 * r)) ℝ := ∑ p, X p
    let loss := fun (A : Matrix (Fin (4 * r)) (Fin (4 * r)) ℝ) =>
      GDNContractiveQuantAndDecay.frobSq (T - A) / GDNContractiveQuantAndDecay.frobSq T
    (∀ p, (X p).rank = r ∧ GDNContractiveQuantAndDecay.frobSq (X p) = r) ∧
    T = 1 ∧ (∀ A, A.rank ≤ r → 3 / 4 ≤ loss A) ∧ loss (X 0) = 3 / 4 := by
  intro X T loss
  have card (p : Fin 4) : (blockIndices (r := r) p).card = r := by simp [blockIndices]
  have specs (p : Fin 4) :=
    GDNContractiveQuantAndDecay.coordinate_truncation_exact (by norm_num : (1 : ℝ) ≠ 0)
      (blockIndices (r := r) p)
  have ht : T = 1 := by
    ext i j
    by_cases h : i = j
    · subst j
      simp [T, X, GDNContractiveQuantAndDecay.retainedIdentity, Matrix.sum_apply, mem_block_iff]
    · simp [T, X, GDNContractiveQuantAndDecay.retainedIdentity, Matrix.sum_apply, h]
  have energy : GDNContractiveQuantAndDecay.frobSq T = 4 * (r : ℝ) := by
    simpa [ht] using GDNContractiveQuantAndDecay.scaled_identity_frobSq (4 * r) 1
  have diff : 4 * r - r = 3 * r := by omega
  have pos : (0 : ℝ) < 4 * r := by positivity
  refine ⟨fun p => ⟨(specs p).1.trans (card p), by simpa [card, X] using (specs p).2.1⟩,
    ht, fun A hA => ?_, ?_⟩
  · dsimp only [loss]
    rw [energy, le_div_iff₀ pos, ht]
    have h := GDNContractiveQuantAndDecay.low_rank_identity_loss 1 A hA
    simpa only [diff, Nat.cast_mul, Nat.cast_ofNat, one_pow, mul_one, one_smul,
      show (3 / 4 : ℝ) * (4 * r) = 3 * r by ring] using h
  · dsimp only [loss]
    rw [energy, div_eq_iff pos.ne', ht]
    have h := (specs 0).2.2
    simpa [X, card, diff, show (3 / 4 : ℝ) * (4 * r) = 3 * r by ring] using h

/-! ## H6. Sparse exceptions versus rotated integer grids -/

/-- Two exactly specified nonzero coordinates in a K64 block. -/
def twoSpikes (a b : ℝ) : Fin 64 → ℝ := Pi.single 0 a + Pi.single 32 b

private theorem two_spikes_half (a b : ℝ) (p : Fin 2) (k : Fin 32) :
    (sylvester64 *ᵥ twoSpikes a b) (halves 5 (p, k)) =
      if p = 0 then (a + b) / 8 else (a - b) / 8 := by
  rw [twoSpikes, mulVec_add, Pi.add_apply, ← sylvester64_spec.2.1, mulVec_single, mulVec_single]
  change sylvester64 0 _ * a + ((1 / 8 : ℝ) *
    QSAMoonshotHadamardQuant.sylvester 6 (halves 5 (1, 0)) (halves 5 (p, k))) * b = _
  rw [dc_row, sylvester_step, sylvester_dc]
  fin_cases p <;> norm_num <;> ring

/-- A tail with a single common integer scale and a budget of exact literals.
Allowing arbitrary scales strengthens the impossibility result for peak-scaled tails. -/
def exceptionGrid (budget levels : ℕ) (x : Fin 64 → ℝ) : Prop :=
  ∃ (exceptions : Finset (Fin 64)) (peak : ℝ), exceptions.card ≤ budget ∧
    ∀ i ∉ exceptions, onPeakGrid levels peak (x i)

private theorem outside_half (E : Finset (Fin 64)) (h : E.card ≤ 14) (p : Fin 2) :
    ∃ k : Fin 32, halves 5 (p,k) ∉ E := by
  by_contra! hall
  let emb : Fin 32 ↪ Fin 64 := ⟨fun k => halves 5 (p,k),
    fun _ _ he => congrArg Prod.snd ((halves 5).injective he)⟩
  have sub : univ.map emb ⊆ E := by
    intro i hi
    obtain ⟨k, _, rfl⟩ := mem_map.mp hi
    exact hall k
  have hc := card_le_card sub
  simp at hc
  omega

/-- At the 68-byte K64 budget each codec wins on an explicit input. Two FP16-exact spikes
need only two literals, but rotate to the off-grid ratio 1/3. Conversely, rotating the INT8
codes (127,1) back leaves 32 copies each of 16 and 63/4. Fourteen exceptions cannot remove
either value, and no seven-level scale represents both. -/
theorem sparse_hadamard_non_dominance :
    let x := twoSpikes 1 (1 / 2)
    let y := twoSpikes 127 1
    let z := sylvester64 *ᵥ y
    exceptionGrid 14 7 x ∧
    (∀ i, (sylvester64 *ᵥ x) i = 3 / 16 ∨ (sylvester64 *ᵥ x) i = 1 / 16) ∧
    (∃ i, (sylvester64 *ᵥ x) i = 3 / 16) ∧
    (∃ i, ¬ onPeakGrid 127 (3 / 16) ((sylvester64 *ᵥ x) i)) ∧
    sylvester64 *ᵥ z = y ∧ (∀ i, onPeakGrid 127 127 (y i)) ∧ ¬ exceptionGrid 14 7 z ∧
    (14 * (6 + 16) + 50 * 4 + 32 + 7) / 8 = (68 : ℕ) := by
  intro x y z
  refine ⟨⟨{0,32}, 0, by decide, fun i hi => ?_⟩, fun i => ?_, ⟨halves 5 (0,0), ?_⟩,
    ⟨halves 5 (1,0), ?_⟩, ?_, fun i => ?_, ?_, by decide⟩
  · have hh : i ≠ 0 ∧ i ≠ 32 := by simpa using hi
    exact ⟨0, by decide, by simp [x, twoSpikes, hh.1, hh.2]⟩
  · obtain ⟨⟨p,k⟩, rfl⟩ := (halves 5).surjective i
    fin_cases p <;> norm_num [x, two_spikes_half]
  · norm_num [x, two_spikes_half]
  · rintro ⟨c, _, hc⟩
    norm_num [x, two_spikes_half] at hc
    have h : 3 * (c : ℝ) = 127 := by linarith
    exact (show ¬ 3 * c = 127 by omega) (by exact_mod_cast h)
  · have gram := sylvester64_spec.1
    rw [sylvester64_spec.2.1] at gram
    rw [show z = sylvester64 *ᵥ y from rfl, mulVec_mulVec, gram, one_mulVec]
  · by_cases h : i = 0
    · exact ⟨127, by decide, by norm_num [y, twoSpikes, h, Pi.single_apply]⟩
    by_cases h' : i = 32
    · exact ⟨1, by decide, by norm_num [y, twoSpikes, h', Pi.single_apply]⟩
    · exact ⟨0, by decide, by simp [y, twoSpikes, h, h']⟩
  · rintro ⟨E, peak, hE, codes⟩
    obtain ⟨k, hk⟩ := outside_half E hE 0
    obtain ⟨j, hj⟩ := outside_half E hE 1
    obtain ⟨c, hc, he⟩ := codes _ hk
    obtain ⟨d, _, hf⟩ := codes _ hj
    norm_num [z, y, two_spikes_half] at he hf
    have ratio : 64 * (d : ℝ) = 63 * c := by linear_combination 4 * d * he - 4 * c * hf
    have hi : 64 * d = 63 * c := by exact_mod_cast ratio
    have hh := abs_le.mp hc
    have cz : c = 0 := by omega
    norm_num [cz] at he

/-! ## H6. Lossless pipeline codecs -/

variable {α : Type*}

/-- One bit per record marks canonical zeros. The literal stream preserves input order. -/
def bitmapEncode [DecidableEq α] (zero : α) (xs : List α) : List Bool × List α :=
  (xs.map (fun x => decide (x = zero)), xs.filter (fun x => !decide (x = zero)))

/-- Consume a literal for each clear bit. Reject missing and trailing literals. -/
def bitmapDecode (zero : α) : List Bool → List α → Option (List α)
  | [], [] => some []
  | [], _ :: _ => none
  | true :: bits, literals => (bitmapDecode zero bits literals).map (zero :: ·)
  | false :: _, [] => none
  | false :: bits, x :: literals => (bitmapDecode zero bits literals).map (x :: ·)

/-- The decoder recovers every record and the encoder emits one literal per nonzero record. -/
theorem bitmap_round_trip [DecidableEq α] (zero : α) (xs : List α) :
    let packet := bitmapEncode zero xs
    bitmapDecode zero packet.1 packet.2 = some xs ∧ packet.1.length = xs.length ∧
    packet.2.length + xs.count zero = xs.length := by
  induction xs with
  | nil => simp [bitmapEncode, bitmapDecode]
  | cons x xs ih =>
    dsimp only [bitmapEncode] at ih ⊢
    rcases ih with ⟨decode, _, literals⟩
    by_cases hx : x = zero
    · subst x
      simp [bitmapDecode, decode]
      omega
    · simp [hx, bitmapDecode, decode, Nat.succ_add, literals]

/-- Bytes occupied by a packed bitstream, rounding up the final partial byte. -/
def packedBytes (bits : ℕ) : ℕ := (bits + 7) / 8

/-- The size of the encoded streams equals the bitmap-plus-literals formula. -/
theorem bitmap_size_break_even (zero : α) (xs : List α) (w : ℕ) :
    open scoped Classical in
    let packet := bitmapEncode zero xs
    let N := xs.length
    let Z := xs.count zero
    let size := packedBytes packet.1.length + packet.2.length * w
    size = packedBytes N + (N - Z) * w ∧ (size < N * w ↔ packedBytes N < Z * w) := by
  classical
  intro packet N Z size
  obtain ⟨_, bits, literals⟩ := bitmap_round_trip zero xs
  change packet.1.length = N at bits
  change packet.2.length + Z = N at literals
  have split := congrArg (· * w) literals
  rw [Nat.add_mul] at split
  dsimp only [size]
  rw [bits]
  exact ⟨by rw [← literals, Nat.add_sub_cancel], by omega⟩

/-- Store each distinct full record once, followed by an in-range index for every occurrence. -/
def dictionaryEncode [DecidableEq α] (xs : List α) : (table : List α) × List (Fin table.length) :=
  ⟨xs.dedup, xs.attach.map fun x =>
    ⟨xs.dedup.idxOf x.val, List.idxOf_lt_length_of_mem (List.mem_dedup.mpr x.property)⟩⟩

/-- Expand dictionary indices in the transmitted order. -/
def dictionaryDecode (packet : (table : List α) × List (Fin table.length)) : List α :=
  packet.2.map packet.1.get

/-- Dictionary lookup inverts encoding. The table contains exactly the distinct input
records, and the index stream has the original record count. -/
theorem dictionary_round_trip [DecidableEq α] (xs : List α) :
    let packet := dictionaryEncode xs
    dictionaryDecode packet = xs ∧ packet.1.Nodup ∧ packet.1.toFinset = xs.toFinset ∧
      packet.2.length = xs.length := by
  dsimp [dictionaryDecode, dictionaryEncode]
  refine ⟨?_, List.nodup_dedup _, by ext x; simp, by simp⟩
  rw [List.map_map]
  simp [Function.comp_def, List.get_eq_getElem, List.getElem_idxOf]

/-- Fixed four-byte header, whole-record dictionary and one packed index stream. -/
def dictionaryBytes (N U w : ℕ) : ℕ := 4 + U * w + packedBytes (N * Nat.clog 2 U)

/-- A dictionary wins exactly when the omitted duplicate literals pay for header and indices. -/
theorem dictionary_size_break_even (xs : List α) (w : ℕ) :
    open scoped Classical in
    let packet := dictionaryEncode xs
    let N := xs.length
    let U := xs.toFinset.card
    dictionaryBytes packet.2.length packet.1.length w = dictionaryBytes N U w ∧
    (dictionaryBytes N U w < N * w ↔ 4 + packedBytes (N * Nat.clog 2 U) < (N - U) * w) := by
  classical
  intro packet N U
  obtain ⟨_, nodup, table, indices⟩ := dictionary_round_trip xs
  have hu : packet.1.length = U :=
    (List.toFinset_card_of_nodup nodup).symm.trans (congrArg card table)
  have hn : U ≤ N := List.toFinset_card_le xs
  have split := congrArg (· * w) (Nat.sub_add_cancel hn)
  rw [Nat.add_mul] at split
  exact ⟨by rw [show packet.2.length = N from indices, hu], by unfold dictionaryBytes; omega⟩

/-- Q8_0 trunk ledger. One canonical zero is insufficient, two suffice, half zeros use
5,480 bytes, and a four-entry dictionary uses 220 bytes including its header. -/
theorem qfn_codec_ledger :
    320 * 34 = (10880 : ℕ) ∧ packedBytes 320 = 40 ∧ 1 * 34 ≤ packedBytes 320 ∧
    packedBytes 320 < 2 * 34 ∧ packedBytes 320 + (320 - 2) * 34 = 10852 ∧
    packedBytes 320 + (320 - 160) * 34 = 5480 ∧ dictionaryBytes 320 4 34 = 220 := by
  decide

end

end MLResearch.TPCollectiveHadamardAndParallelHC
