/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import MLResearch.GDNContractiveQuantAndDecay
import MLResearch.QSAExactDeadWorkAndSchedule
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.LinearAlgebra.Matrix.Rank

/-!
# Projection factorization, gauge changes and dead projections

The algebra uses real weights and activations. A dense multiply-accumulate costs two
operations. Weight traffic counts one cold payload traversal. Spill traffic includes both
the write and the read of the intermediate. The Llaminar counts use the TP1 dimensions
at revision `b175b9e5`.
-/

namespace MLResearch.ProjectionAlgebraAndGauges

open Finset Matrix
open GDNContractiveQuantAndDecay (rmsNorm normSq)

noncomputable section

variable {m n d : ℕ}

/-! ## Dense and shared-input factorizations -/

/-- Exact strict break-even for a matrix with positive total input and output width. -/
theorem factor_break_even (m n r : ℕ) (h : 0 < m + n) :
    r * (m + n) < m * n ↔ (r : ℝ) < (m * n : ℝ) / (m + n) := by
  rw [lt_div_iff₀ (by exact_mod_cast h : (0 : ℝ) < m + n)]
  exact_mod_cast Iff.rfl

/-- Positive batch size and equal positive weight precision give the same strict crossover. -/
theorem factor_flops_and_bytes (m n r b sw : ℕ) (hb : 0 < b) (hw : 0 < sw) :
    (2 * b * r * (m + n) < 2 * b * m * n ↔ r * (m + n) < m * n) ∧
    (sw * r * (m + n) < sw * m * n ↔ r * (m + n) < m * n) := by
  simp only [Nat.mul_assoc]
  constructor
  · exact Nat.mul_lt_mul_left (by decide) |>.trans (Nat.mul_lt_mul_left hb)
  · exact Nat.mul_lt_mul_left hw

/-- With an unfused intermediate, the denominator gains two activation transfers per token. -/
theorem intermediate_spill_break_even (m n r sw sa b : ℕ) (hw : 0 < sw) (h : 0 < m + n) :
    sw * r * (m + n) + 2 * sa * b * r < sw * m * n ↔
      (r : ℝ) < (sw * m * n : ℝ) / (sw * (m + n) + 2 * sa * b) := by
  have hp : (0 : ℝ) < sw * (m + n) + 2 * sa * b := by
    exact_mod_cast Nat.add_pos_left (Nat.mul_pos hw h) (2 * sa * b)
  rw [lt_div_iff₀ hp]
  exact_mod_cast (show _ ↔ r * (sw * (m + n) + 2 * sa * b) < sw * m * n by
    ring_nf)

/-- QFN Q and O have the same costs by transposition. Width 1807 saves 1024 BF16 bytes.
The next width costs strictly more than dense. -/
theorem qfn_qo_rank_cutoff (r : ℕ) :
    (r * (6144 + 2560) < 6144 * 2560 ↔ r ≤ 1807) ∧
    2 * 1807 * (6144 + 2560) + 1024 = (2 * 6144 * 2560 : ℕ) ∧
    (6144 * 2560 : ℕ) < 1808 * (6144 + 2560) := by omega

/-- Sharp integer cutoffs and strict losses one step later for the QSA, GDN and GQA stacks. -/
theorem shared_fanout_rank_cutoffs (r : ℕ) :
    (r * (13952 + 2560) < 13952 * 2560 ↔ r ≤ 2163) ∧
    (13952 * 2560 : ℕ) < 2164 * (13952 + 2560) ∧
    (r * (16480 + 2560) < 16480 * 2560 ↔ r ≤ 2215) ∧
    (16480 * 2560 : ℕ) < 2216 * (16480 + 2560) ∧
    (r * (6144 + 4096) < 6144 * 4096 ↔ r ≤ 2457) ∧
    (6144 * 4096 : ℕ) < 2458 * (6144 + 4096) := by omega

/-- A common input factor for all rows of a stacked matrix has minimum width exactly its rank.
The realizing input factor has a basis of the stacked row space as its rows. -/
theorem stacked_rank_is_minimum_width (W : Matrix (Fin m) (Fin n) ℝ) :
    IsLeast {r : ℕ | ∃ (A : Matrix (Fin m) (Fin r) ℝ) (C : Matrix (Fin r) (Fin n) ℝ),
      W = A * C} W.rank := by
  let S := Submodule.span ℝ (Set.range W.row)
  let basis := Module.finBasisOfFinrankEq ℝ S W.rank_eq_finrank_span_row.symm
  let row (i : Fin m) : S := ⟨W.row i, Submodule.subset_span ⟨i, rfl⟩⟩
  constructor
  · refine ⟨of fun i k => basis.repr (row i) k, of fun k j => (basis k).val j, ?_⟩
    ext i j
    simpa only [mul_apply, of_apply, Submodule.coe_sum, Submodule.coe_smul, Finset.sum_apply,
      Pi.smul_apply, smul_eq_mul, row, Matrix.row_apply] using
      (congrArg (fun v : S => v.val j) (basis.sum_repr (row i))).symm
  · rintro r ⟨A, C, rfl⟩
    exact (rank_mul_le_left A C).trans A.rank_le_width

/-- Rank-nullity for QFN O, including the exact kernel dimension at full row rank. -/
theorem qfn_output_nullity (W : Matrix (Fin 2560) (Fin 6144) ℝ) :
    3584 ≤ Module.finrank ℝ (LinearMap.ker W.mulVecLin) ∧
    (Module.finrank ℝ (LinearMap.ker W.mulVecLin) = 3584 ↔ W.rank = 2560) ∧
    (3584 : ℝ) / 6144 = 7 / 12 := by
  have h := W.mulVecLin.finrank_range_add_finrank_ker
  rw [Module.finrank_pi, Fintype.card_fin] at h
  change W.rank + _ = 6144 at h
  have := W.rank_le_height
  exact ⟨by omega, by omega, by norm_num⟩

/-- The coordinate sum onto the real line has a two-dimensional kernel containing none of
the three standard basis vectors. All three columns contribute to the projection. -/
theorem nullity_without_coordinate_axes :
    let W : Matrix (Fin 1) (Fin 3) ℝ := of fun _ _ => 1
    Function.Surjective W.mulVecLin ∧ Module.finrank ℝ (LinearMap.ker W.mulVecLin) = 2 ∧
      ∀ j, Pi.single j 1 ∉ LinearMap.ker W.mulVecLin := by
  intro W
  have hs : Function.Surjective W.mulVecLin := by
    intro y
    refine ⟨Pi.single 0 (y 0), ?_⟩
    ext i
    fin_cases i
    simp [W, mulVec, dotProduct, Pi.single_apply]
  refine ⟨hs, ?_, ?_⟩
  · have h := W.mulVecLin.finrank_range_add_finrank_ker
    rw [LinearMap.range_eq_top.mpr hs, finrank_top, Module.finrank_pi, Module.finrank_pi] at h
    simp only [Fintype.card_fin] at h
    omega
  · intro j hj
    have h := congrFun (LinearMap.mem_ker.mp hj) 0
    simp [W] at h

/-! ## Value gauges and diagonal gates -/

variable {ι κ : Type*}

/-- A shared value basis and its inverse fold into the two projections. Taking `s = 1`
gives the ungated identity, and each consuming head may choose its own scalar. The last
identity evaluates a weighted value sum with both changes folded into the stored matrices. -/
theorem value_gauge_invariance [Fintype ι] [DecidableEq ι]
    (W : Matrix κ ι ℝ) (R Rinv : Matrix ι ι ℝ) (hR : R * Rinv = 1) (a : ι → ℝ) (s : ℝ) :
    (W * Rinv) *ᵥ (s • (R *ᵥ a)) = W *ᵥ (s • a) ∧
    (W * Rinv) *ᵥ (R *ᵥ a) = W *ᵥ a ∧
    (∀ (m n : ℕ) (V : Matrix ι (Fin n) ℝ) (x : Fin m → Fin n → ℝ) (p : Fin m → ℝ),
      (W * Rinv) *ᵥ (s • ∑ j, p j • ((R * V) *ᵥ x j)) =
        W *ᵥ (s • ∑ j, p j • (V *ᵥ x j))) := by
  have hleft : Rinv * R = 1 := mul_eq_one_comm.mp hR
  have cancel {k : ℕ} (V : Matrix ι (Fin k) ℝ) : Rinv * (R * V) = V := by
    rw [← Matrix.mul_assoc, hleft, Matrix.one_mul]
  simp [mulVec_smul, mulVec_sum, mulVec_mulVec, Matrix.mul_assoc, hleft, cancel]

/-- For pair-separating gates, commuting with every gate is equivalent to diagonal support. -/
theorem diagonal_gate_centralizer [Fintype ι] [DecidableEq ι] (R : Matrix ι ι ℝ)
    (G : Set (ι → ℝ)) (hsep : ∀ i j, i ≠ j → ∃ g ∈ G, g i ≠ g j) :
    (∀ g ∈ G, diagonal g * R = R * diagonal g) ↔ ∀ i j, i ≠ j → R i j = 0 := by
  constructor
  · intro h i j hij
    obtain ⟨g, hg, hdiff⟩ := hsep i j hij
    have he := congrFun (congrFun (h g hg) i) j
    rw [diagonal_mul, mul_diagonal] at he
    exact (mul_eq_zero.mp (show (g i - g j) * R i j = 0 by linarith)).resolve_left
      (sub_ne_zero.mpr hdiff)
  · intro h g _hg
    ext i j
    by_cases hij : i = j
    · subst j
      simp [diagonal_mul, mul_diagonal, mul_comm]
    · simp [diagonal_mul, mul_diagonal, h i j hij]

/-- Column-vector convention for a permutation matrix, sending coordinate `j` to `π j`. -/
def permMatrix [DecidableEq ι] (π : Equiv.Perm ι) : Matrix ι ι ℝ :=
  of fun i j => if i = π j then 1 else 0

/-- A row scaling and coordinate permutation transport each gate by the inverse permutation. -/
theorem monomial_gate_transport [Fintype ι] [DecidableEq ι] (π : Equiv.Perm ι) (d g : ι → ℝ) :
    let R := diagonal d * permMatrix π
    R * diagonal g = diagonal (g ∘ π.symm) * R := by
  dsimp only
  ext i j
  by_cases hij : i = π j
  · subst i
    simp [diagonal_mul, mul_diagonal, permMatrix, mul_comm]
  · simp [diagonal_mul, mul_diagonal, permMatrix, hij]

/-- For an invertible change of basis, allowing arbitrary new diagonal gates yields exactly
the scaled permutations with nonzero scales. -/
theorem diagonal_gate_normalizer [Fintype ι] [DecidableEq ι]
    (R S : Matrix ι ι ℝ) (hinv : R * S = 1) :
    (∀ g : ι → ℝ, ∃ g' : ι → ℝ, R * diagonal g = diagonal g' * R) ↔
    ∃ (π : Equiv.Perm ι) (d : ι → ℝ), (∀ i, d i ≠ 0) ∧ R = diagonal d * permMatrix π := by
  constructor
  · intro gates
    have liveRow (i : ι) : ∃ j, R i j ≠ 0 := by
      by_contra! hz
      have he := congrFun (congrFun hinv i) i
      simp [mul_apply, hz] at he
    choose f hf using liveRow
    have unique (i j : ι) (hij : R i j ≠ 0) : j = f i := by
      by_contra hne
      obtain ⟨g', hg⟩ := gates (Pi.single (f i) 1)
      have entry (k : ι) := congrFun (congrFun hg i) k
      simp only [mul_diagonal, diagonal_mul] at entry
      have h0 := entry j
      rw [Pi.single_eq_of_ne hne, mul_zero] at h0
      have h1 := entry (f i)
      rw [Pi.single_eq_same, mul_one, (mul_eq_zero.mp h0.symm).resolve_right hij, zero_mul] at h1
      exact hf i h1
    have onto (j : ι) : ∃ i, f i = j := by
      by_contra! hn
      have hz (i : ι) : R i j = 0 := by
        by_contra h
        exact hn i (unique i j h).symm
      have hleft : S * R = 1 := mul_eq_one_comm.mp hinv
      have he := congrFun (congrFun hleft j) j
      simp [mul_apply, hz] at he
    let σ := Equiv.ofBijective f ⟨Finite.injective_iff_surjective.mpr onto, onto⟩
    refine ⟨σ.symm, fun i => R i (f i), hf, ?_⟩
    ext i j
    have hiff : i = σ.symm j ↔ f i = j := σ.eq_symm_apply
    by_cases h : f i = j
    · rw [diagonal_mul]
      simp only [permMatrix, of_apply, ite_eq_left (hiff.mpr h), mul_one, h]
    · have hz : R i j = 0 := by
        by_contra hR
        exact h (unique i j hR).symm
      simp [diagonal_mul, permMatrix, hiff, h, hz]
  · rintro ⟨π, d, _, rfl⟩ g
    exact ⟨_, monomial_gate_transport π d g⟩

/-- The unnormalized order-two Hadamard fails even if the two output gates may be chosen freely. -/
theorem hadamard_two_gate_obstruction (g' : Fin 2 → ℝ) :
    let H : Matrix (Fin 2) (Fin 2) ℝ := !![1, 1; 1, -1]
    H * diagonal ![1, 0] ≠ diagonal g' * H := by
  intro H h
  have h₀ := congrFun (congrFun h 0) 0
  have h₁ := congrFun (congrFun h 0) 1
  simp [mul_diagonal, diagonal_mul, H] at h₀ h₁
  linarith

/-! ## Partial RoPE -/

/-- Folding key gains into query gains on NoPE coordinates saves 192 multiplies per KV head. -/
theorem nope_gain_fold (gq gk qbar kbar : ℝ) :
    (gq * qbar) * (gk * kbar) = ((gq * gk) * qbar) * kbar ∧
    (192 : ℝ) / 256 = 3 / 4 ∧ (2 * 192 : ℕ) = 384 := ⟨by ring, by norm_num, rfl⟩

/-- Relative rotation on one pair of rotary coordinates. -/
def rot2 (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![Real.cos θ, -Real.sin θ; Real.sin θ, Real.cos θ]

/-- Gain matrix on a single rotary pair. -/
def diag2 (a b : ℝ) : Matrix (Fin 2) (Fin 2) ℝ := diagonal ![a, b]

/-- Exchange the two coordinates of a rotary pair. -/
def swap2 : Matrix (Fin 2) (Fin 2) ℝ := !![0, 1; 1, 0]

/-- The commutator records gain anisotropy times the sine of the relative rotation. -/
theorem rope_gain_commutator (θ a b : ℝ) :
    rot2 θ * diag2 a b - diag2 a b * rot2 θ = ((a - b) * Real.sin θ) • swap2 := by
  ext i j
  simp only [diag2, Matrix.sub_apply, mul_diagonal, diagonal_mul, Matrix.smul_apply, smul_eq_mul]
  fin_cases i <;> fin_cases j <;> simp [rot2, swap2] <;> ring

/-- At a relative angle with nonzero sine, exactly the isotropic gains commute. -/
theorem rope_gain_commutes_iff {θ : ℝ} (hθ : Real.sin θ ≠ 0) (a b : ℝ) :
    rot2 θ * diag2 a b = diag2 a b * rot2 θ ↔ a = b := by
  rw [← sub_eq_zero, rope_gain_commutator]
  constructor
  · intro h
    have he := congrFun (congrFun h 0) 1
    simp [swap2] at he
    exact sub_eq_zero.mp (he.resolve_right hθ)
  · rintro rfl
    simp

/-! ## RMS divisor transport and directional error -/

private theorem energy_nonneg (u : Fin d → ℝ) : 0 ≤ normSq u :=
  sum_nonneg fun i _ => sq_nonneg (u i)

/-- A positive input divisor transports to the square of that divisor in the stabilizer. -/
theorem rms_divisor_transport (u : Fin d → ℝ) {r e : ℝ} (hr : 0 < r) (he : 0 ≤ e) (i : Fin d) :
    rmsNorm e (fun j => u j / r) i = rmsNorm (r ^ 2 * e) u i := by
  have hn : normSq (fun j => u j / r) = normSq u / r ^ 2 := by
    simp only [normSq, div_pow, sum_div]
  have hs : 0 ≤ normSq u / d + r ^ 2 * e :=
    add_nonneg (div_nonneg (energy_nonneg u) (Nat.cast_nonneg _)) (mul_nonneg (sq_nonneg _) he)
  have hrad : normSq u / r ^ 2 / d + e = (normSq u / d + r ^ 2 * e) / r ^ 2 := by
    rw [div_right_comm, add_div, mul_div_cancel_left₀ _ (pow_ne_zero 2 hr.ne')]
  rw [rmsNorm, rmsNorm, hn, hrad, Real.sqrt_div hs, Real.sqrt_sq hr.le]
  exact div_div_div_cancel_right₀ hr.ne' _ _

/-- Zero stabilization cancels every positive divisor. -/
theorem rms_divisor_cancel (u : Fin d → ℝ) {r : ℝ} (hr : 0 < r) :
    rmsNorm 0 (fun j => u j / r) = rmsNorm 0 u := by
  funext i
  simpa using rms_divisor_transport u hr (le_refl 0) i

/-- With a unit input and stabilizer, dividing by two gives a strictly smaller normalized value. -/
theorem rms_positive_epsilon_witness :
    let u : Fin 1 → ℝ := fun _ => 1
    rmsNorm 1 (fun i => u i / 2) 0 = 1 / √5 ∧ rmsNorm 1 u 0 = 1 / √2 ∧
      (1 : ℝ) / √5 < 1 / √2 := by
  intro u
  rw [rms_divisor_transport u (by norm_num : (0 : ℝ) < 2) (by norm_num : (0 : ℝ) ≤ 1)]
  refine ⟨?_, ?_, div_lt_div_of_pos_left (by norm_num) (by positivity)
    (Real.sqrt_lt_sqrt (by norm_num) (by norm_num))⟩ <;> norm_num [u, rmsNorm, normSq]

/-- Exact Euclidean drift after learned coordinate gains and a common upper bound obtained
from the smaller radicand. The cube of its square root is its three-halves power. -/
theorem rms_epsilon_drift (γ u : Fin d → ℝ) {r e : ℝ} (hr : 0 < r) (he : 0 < e) :
    let s := normSq u / d
    let A := √(s + e)
    let B := √(s + r ^ 2 * e)
    let C := √(s + min 1 (r ^ 2) * e)
    let numerator := √(normSq (fun i => γ i * u i)) * |r ^ 2 - 1| * e
    √(normSq (fun i => γ i * (rmsNorm e u i - rmsNorm (r ^ 2 * e) u i))) =
        numerator / (A * B * (A + B)) ∧
      numerator / (A * B * (A + B)) ≤ numerator / (2 * C ^ 3) := by
  intro s A B C numerator
  have hs : 0 ≤ s := div_nonneg (energy_nonneg u) (Nat.cast_nonneg _)
  have ha : 0 < A := Real.sqrt_pos.mpr (by positivity)
  have hb : 0 < B := Real.sqrt_pos.mpr (by positivity)
  have hc : 0 < C := Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos hs
    (mul_pos (lt_min (by norm_num) (sq_pos_of_pos hr)) he))
  have ha2 : A ^ 2 = s + e := Real.sq_sqrt (by positivity)
  have hb2 : B ^ 2 = s + r ^ 2 * e := Real.sq_sqrt (by positivity)
  have hsum : 0 < A + B := add_pos ha hb
  have hprod : 0 < A * B * (A + B) := by positivity
  have hdiff : 1 / A - 1 / B = ((r ^ 2 - 1) * e) / (A * B * (A + B)) := by
    field_simp
    linarith only [ha2, hb2]
  constructor
  · have hcoord (i : Fin d) :
        γ i * (rmsNorm e u i - rmsNorm (r ^ 2 * e) u i) =
          (1 / A - 1 / B) * (γ i * u i) := by
      change γ i * (u i / A - u i / B) = _
      ring
    simp only [hcoord, normSq, mul_pow, ← mul_sum, Real.sqrt_mul (sq_nonneg _),
      Real.sqrt_sq_eq_abs, hdiff, abs_div, abs_mul, abs_of_pos he, abs_of_pos hprod]
    dsimp only [numerator, normSq]
    ring_nf
  · have hca : C ≤ A := Real.sqrt_le_sqrt (by
      have h := mul_le_mul_of_nonneg_right (min_le_left 1 (r ^ 2)) he.le
      linarith)
    have hcb : C ≤ B := Real.sqrt_le_sqrt (by
      gcongr
      exact min_le_right ..)
    have hden : 2 * C ^ 3 ≤ A * B * (A + B) := calc
      2 * C ^ 3 = C * C * (C + C) := by ring
      _ ≤ A * B * (A + B) := by gcongr
    exact div_le_div_of_nonneg_left (by dsimp [numerator]; positivity) (by positivity) hden

/-- A positive radial rescaling is annihilated exactly by zero-epsilon QK normalization. -/
theorem rms_radial_invariance (q : Fin d → ℝ) {a : ℝ} (ha : 0 < a) :
    rmsNorm 0 (a • q) = rmsNorm 0 q := by
  simpa [div_eq_mul_inv, mul_comm, Pi.smul_def, smul_eq_mul] using
    rms_divisor_cancel q (inv_pos.mpr ha)

private theorem orthogonal_energy (q t : Fin d → ℝ) (h : ∑ i, q i * t i = 0) (b c : ℝ) :
    normSq (fun i => b * q i + c * t i) = b ^ 2 * normSq q + c ^ 2 * normSq t := by
  calc
    _ = ∑ i, (b ^ 2 * q i ^ 2 + c ^ 2 * t i ^ 2 + (2 * b * c) * (q i * t i)) :=
      sum_congr rfl fun i _ => by ring
    _ = _ := by simp only [normSq, sum_add_distrib, ← mul_sum, h, mul_zero, add_zero]

/-- The finite radial/tangential decomposition gives both the coordinate error and its exact
squared Euclidean norm. Here `ρ` and `L` are the original and perturbed Euclidean lengths. -/
theorem rms_finite_perturbation (q t : Fin d → ℝ) (hq : q ≠ 0) {a : ℝ} (ha : 0 < a)
    (hortho : ∑ i, q i * t i = 0) :
    let ρ := √(normSq q)
    let L := √(a ^ 2 * ρ ^ 2 + normSq t)
    let δ := fun i => rmsNorm 0 (a • q + t) i - rmsNorm 0 q i
    (∀ i, δ i = √(d : ℝ) * (t i / L + (a * ρ / L - 1) * (q i / ρ))) ∧
      ∑ i, (δ i) ^ 2 = 2 * d * (1 - a * ρ / L) := by
  intro ρ L δ
  have hqpos : 0 < normSq q := (energy_nonneg q).lt_of_ne' fun hz =>
    hq (funext fun i => (sum_sq_eq_zero_iff univ q).mp hz i (mem_univ i))
  have hρ : 0 < ρ := Real.sqrt_pos.mpr hqpos
  have hρ2 : ρ ^ 2 = normSq q := Real.sq_sqrt hqpos.le
  have ht := energy_nonneg t
  have hL : 0 < L := Real.sqrt_pos.mpr (by positivity)
  have hL2 : L ^ 2 = a ^ 2 * ρ ^ 2 + normSq t := Real.sq_sqrt (by positivity)
  have henergy : normSq (a • q + t) = a ^ 2 * ρ ^ 2 + normSq t := by
    rw [hρ2]
    change normSq (fun i => a * q i + t i) = _
    simpa using orthogonal_energy q t hortho a 1
  let D := √(d : ℝ)
  have hD : D ^ 2 = d := Real.sq_sqrt (Nat.cast_nonneg _)
  have normal (x : Fin d → ℝ) (i : Fin d) :
      rmsNorm 0 x i = D * x i / √(normSq x) := by
    simp only [rmsNorm, add_zero, Real.sqrt_div (energy_nonneg x), D, div_div_eq_mul_div]
    ring
  have diff (i : Fin d) : δ i = (a * D / L - D / ρ) * q i + (D / L) * t i := by
    dsimp only [δ]
    rw [normal, normal, henergy]
    change D * (a * q i + t i) / L - D * q i / ρ = _
    ring
  constructor
  · intro i
    rw [diff]
    change _ = D * _
    field_simp
    ring
  · change normSq δ = _
    simp_rw [show δ = _ from funext diff, orthogonal_energy q t hortho]
    rw [← hρ2, show normSq t = L ^ 2 - a ^ 2 * ρ ^ 2 by linarith only [hL2], ← hD]
    field_simp
    ring

/-! ## Linear projection reuse and final-layer observability -/

/-- An index-key projection can follow the four-token mean. One 128-by-2560 projection then
serves a complete pool. Normalization and rotation follow pooling in both schedules. -/
theorem qsa_prepool_linearity [Fintype ι] (W : Matrix κ ι ℝ) (x : Fin 4 → ι → ℝ) :
    (1 / 4 : ℝ) • (∑ j, W *ᵥ x j) = W *ᵥ ((1 / 4 : ℝ) • ∑ j, x j) ∧
    (2 * 128 * 2560 : ℕ) = 655360 ∧ 4 * 655360 = (2621440 : ℕ) ∧
    2621440 - 655360 = (1966080 : ℕ) := by
  simp [mulVec_smul, mulVec_sum]

/-- At a QSA readout each query attends to its cached causal prefix, including its own row.
The cache can carry index keys as well as K and V. The elementwise gate and output map are
local to the observed row. -/
def causalQsaRows {N : ℕ} {Q KV Y : Type*}
    (attend : (i : Fin N) → Q → (Fin (i.val + 1) → KV) → ι → ℝ)
    (cache : Fin N → KV) (query : Fin N → Q) (gate : Fin N → ι → ℝ)
    (output : Fin N → (ι → ℝ) → Y) (i : Fin N) : Y :=
  let prefixCache := fun j : Fin (i.val + 1) => cache ⟨j.val, by omega⟩
  output i (gate i * attend i (query i) prefixCache)

/-- With only the final row observed at layer 47, earlier Q, gate and output computations may
vary freely while their cache contributions are preserved. The exact projection-work fraction
uses the all-live QSA subtotal and rounds to 91.72 percent. -/
theorem final_layer_causal_noninterference {Q KV Y : Type*}
    (attend : (i : Fin (n + 1)) → Q → (Fin (i.val + 1) → KV) → ι → ℝ)
    (cache : Fin (n + 1) → KV) (q q' : Fin (n + 1) → Q) (g g' : Fin (n + 1) → ι → ℝ)
    (o o' : Fin (n + 1) → (ι → ℝ) → Y) (hq : q (Fin.last n) = q' (Fin.last n))
    (hg : g (Fin.last n) = g' (Fin.last n)) (ho : o (Fin.last n) = o' (Fin.last n)) :
    causalQsaRows attend cache q g o (Fin.last n) =
      causalQsaRows attend cache q' g' o' (Fin.last n) ∧
    (2 * 6144 * 2560 : ℕ) = 31457280 ∧ (3 * 31457280 : ℕ) = 94371840 ∧
    (3 * 31457280 + 3 * 2621440 + 655360 : ℕ) = 102891520 ∧
    (94371840 : ℝ) / 102891520 = 144 / 157 := by
  exact ⟨by simp only [causalQsaRows, hq, hg, ho], rfl, rfl, rfl, by norm_num⟩

/-- The four MTP predictor branches can share the product of the embedding half of the
concatenated matrix with the common embedding. -/
theorem mtp_shared_embedding_prefix [Fintype ι] (We Wh : Matrix κ ι ℝ) (e : ι → ℝ)
    (h : Fin 4 → ι → ℝ) :
    let W : Matrix κ (ι ⊕ ι) ℝ := of fun i => Sum.elim (We i) (Wh i)
    let shared := We *ᵥ e
    (∀ b, W *ᵥ Sum.elim e (h b) = shared + Wh *ᵥ h b) ∧
      (3 * 2 * 2560 ^ 2 : ℕ) = 39321600 := by
  refine ⟨?_, rfl⟩
  intro b
  ext i
  simp [mulVec, dotProduct, Fintype.sum_sum_type]

/-! ## Llaminar K32 block and rotary-table accounting -/

/-- A zero K32 code vector removes its whole linear contribution. A skipped QSA/GDN output
block can save one Q8_0 payload per output row. A skipped TwoTermQ8 residual still shares
the primary term's weight load. -/
theorem zero_k32_block_savings (W : Matrix (Fin 2560) (Fin 32) ℝ)
    (V : Matrix (Fin 10240) (Fin 32) ℝ) (primary : Fin 10240 → ℝ)
    (code : Fin 32 → ℝ) (hz : ∀ i, code i = 0) (s : ℝ) :
    s • (W *ᵥ code) = 0 ∧ primary + s • (V *ᵥ code) = primary ∧
    (2 * 32 * 2560 : ℕ) = 163840 ∧ (34 * 2560 : ℕ) = 87040 ∧
    (2 * 32 * 10240 : ℕ) = 655360 := by
  simp [show code = 0 from funext hz]

/-- At one position all heads share 32 sine/cosine pairs, with both halves of the 64
rotary coordinates using the same table. Counts assume at least one live head. -/
theorem shared_rope_trig_savings (h : ℕ) (hh : 0 < h) (angle : Fin 32 → ℝ) :
    (∃ table : Fin 32 → ℝ × ℝ, ∀ (_head : Fin h) (j : Fin 64),
      let k : Fin 32 := ⟨j.val % 32, Nat.mod_lt _ (by decide)⟩
      table k = (Real.sin (angle k), Real.cos (angle k))) ∧
    (64 * h - 32) + 32 = 64 * h ∧ (64 * 24 - 32 : ℕ) = 1504 := by
  exact ⟨⟨fun k => (Real.sin (angle k), Real.cos (angle k)), fun _ _ => rfl⟩, by omega, rfl⟩

/-- Nearest-even integer code, represented as a real on the unit-spaced rounding grid. -/
def roundEvenCode (x : ℝ) : ℝ := QSAExactDeadWorkAndSchedule.roundF32 23 x

private theorem round_even_zero {x : ℝ} (hx : |x| ≤ 1 / 2) : roundEvenCode x = 0 := by
  obtain ⟨hl, hu⟩ := abs_le.mp hx
  rcases hl.eq_or_lt with hl | hl
  · rw [← hl]
    norm_num [roundEvenCode, QSAExactDeadWorkAndSchedule.roundF32,
      QSAExactDeadWorkAndSchedule.f32Quantum]
  rcases hu.eq_or_lt with hu | hu
  · rw [hu]
    norm_num [roundEvenCode, QSAExactDeadWorkAndSchedule.roundF32,
      QSAExactDeadWorkAndSchedule.f32Quantum]
  have interior := QSAExactDeadWorkAndSchedule.roundF32_of_interior 23 0 x
  simpa [roundEvenCode, QSAExactDeadWorkAndSchedule.f32Quantum] using
    interior (by simpa [QSAExactDeadWorkAndSchedule.f32Quantum] using abs_lt.mpr ⟨hl, hu⟩)

/-- On bounded-scale K32 paths every scale at or above the binary16 floor maps such a block
to zero codes, including both midpoint ties. The floor itself gives the largest magnitude. -/
theorem bounded_scale_k32_zero_codes (x : Fin 32 → ℝ) (hx : ∀ i, |x i| ≤ (2 : ℝ) ^ (-25 : ℤ))
    {s : ℝ} (hs : (2 : ℝ) ^ (-24 : ℤ) ≤ s) :
    ∀ i, |x i / (2 : ℝ) ^ (-24 : ℤ)| ≤ 1 / 2 ∧
      |x i / s| ≤ 1 / 2 ∧ roundEvenCode (x i / s) = 0 := by
  intro i
  have floorPos : 0 < (2 : ℝ) ^ (-24 : ℤ) := by norm_num
  have hfloor : |x i| / (2 : ℝ) ^ (-24 : ℤ) ≤ 1 / 2 := by
    apply (div_le_iff₀ floorPos).mpr
    exact (hx i).trans_eq (by norm_num)
  have hcode : |x i / s| ≤ 1 / 2 := by
    rw [abs_div, abs_of_pos (floorPos.trans_le hs)]
    exact (div_le_div_of_nonneg_left (abs_nonneg _) floorPos hs).trans hfloor
  exact ⟨by rwa [abs_div, abs_of_pos floorPos], hcode, round_even_zero hcode⟩

end

end MLResearch.ProjectionAlgebraAndGauges
