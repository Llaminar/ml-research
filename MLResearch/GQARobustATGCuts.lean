/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GQAChebyshevRankAndDFT
import Mathlib.Analysis.Matrix.Normed

/-!
# Robust shared-label cuts and numerical retrieval

The ATG §8 correlation and spectral sum laws enter as hypotheses. The real
geometry, identity rank obstruction, one-hot metric and numerical softmax
estimates are independent of the existence of an ATG flat. Matrices use
the Frobenius norm throughout. Logits use natural logarithms.
-/

namespace MLResearch.GQARobustATGCuts

noncomputable section

open Finset
open scoped Matrix Matrix.Norms.Frobenius RealInnerProductSpace

/-- Base-two logarithm for spectral costs and channel capacities. -/
def bits (x : ℝ) : ℝ := Real.log x / Real.log 2

/-- Maximum loss in bits per unit diameter at relative norm error ε. -/
def bitLoss (ε : ℝ) : ℝ := bits (1 / (1 - ε ^ 2))

private theorem log_two_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)

private theorem retained_pos {ε : ℝ} (hε : 0 ≤ ε) (he : ε < 1) : 0 < 1 - ε ^ 2 := by
  nlinarith

section Correlation

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Squared absolute Frobenius cosine after vectorizing the tensor. -/
def cosSq (X Y : E) : ℝ := ⟪X, Y⟫ ^ 2 / (‖X‖ ^ 2 * ‖Y‖ ^ 2)

/-- Relative error below one forces nonzero overlap. Completing the square
removes the component of the residual parallel to the approximation. -/
theorem relative_frob_implies_cos_sq {X Y : E} {ε : ℝ} (hy : Y ≠ 0)
    (hε : 0 ≤ ε) (he : ε < 1) (herr : ‖X - Y‖ ≤ ε * ‖Y‖) :
    X ≠ 0 ∧ 1 - ε ^ 2 ≤ cosSq X Y := by
  have py := norm_pos_iff.mpr hy
  have hx : X ≠ 0 := by
    rintro rfl
    simp only [zero_sub, norm_neg] at herr
    exact (mul_lt_of_lt_one_left py he).not_ge herr
  have px := norm_pos_iff.mpr hx
  have hs := (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hε py.le)).mpr herr
  rw [norm_sub_sq_real, mul_pow] at hs
  refine ⟨hx, (le_div_iff₀ (by positivity : 0 < ‖X‖ ^ 2 * ‖Y‖ ^ 2)).mpr ?_⟩
  nlinarith only [mul_le_mul_of_nonneg_left hs (sq_nonneg ‖X‖),
    sq_nonneg (‖X‖ ^ 2 - ⟪X, Y⟫)]

/-- Equation (1) from ATG §8, invoked only at positive squared cosine. -/
theorem correlation_cost_robust {X Y : E} {ε Δ P w : ℝ} (hy : Y ≠ 0)
    (hε : 0 ≤ ε) (he : ε < 1) (herr : ‖X - Y‖ ≤ ε * ‖Y‖) (hΔ : 0 ≤ Δ)
    (hcorr : 0 < cosSq X Y → w ≤ P + Δ * bits (1 / cosSq X Y)) :
    w - Δ * bitLoss ε ≤ P := by
  have h := (relative_frob_implies_cos_sq hy hε he herr).2
  have hp := retained_pos hε he
  have hc := hp.trans_le h
  apply sub_le_iff_le_add.mpr
  refine (hcorr hc).trans (add_le_add_right (mul_le_mul_of_nonneg_left ?_ hΔ) _)
  exact div_le_div_of_nonneg_right (Real.log_le_log (by positivity)
    (one_div_le_one_div_of_le hp h)) log_two_pos.le

/-- A common label with d states retains at least the cost of (1 − ε²)d states. -/
theorem shared_label_cost_robust {X Y : E} {ε Δ P : ℝ} {d : ℕ} (hd : 0 < d)
    (hy : Y ≠ 0) (hε : 0 ≤ ε) (he : ε < 1) (herr : ‖X - Y‖ ≤ ε * ‖Y‖)
    (hΔ : 0 ≤ Δ) (hcorr : 0 < cosSq X Y → Δ * bits d ≤ P + Δ * bits (1 / cosSq X Y)) :
    Δ * bits ((1 - ε ^ 2) * d) ≤ P := by
  have h := correlation_cost_robust hy hε he herr hΔ hcorr
  have hp := retained_pos hε he
  refine le_trans (le_of_eq ?_) h
  unfold bitLoss bits
  rw [Real.log_mul hp.ne' (by positivity), Real.log_div one_ne_zero hp.ne', Real.log_one]
  ring

/-- Equation (2) for a nonempty sum. The sum law bounds P by the largest
branch value plus Δ log₂ m, and each branch fits the wire budget Cmax. -/
theorem sum_wire_cost_robust {X Y : E} {ε Δ P w Cmax : ℝ} {m : ℕ} (hm : 1 ≤ m)
    (cost : Fin m → ℝ) (hcost : ∀ i, cost i ≤ Cmax)
    (hsum : P ≤ univ.sup' ⟨⟨0, hm⟩, mem_univ _⟩ cost + Δ * bits m)
    (hy : Y ≠ 0) (hε : 0 ≤ ε) (he : ε < 1) (herr : ‖X - Y‖ ≤ ε * ‖Y‖)
    (hΔ : 0 ≤ Δ) (hcorr : 0 < cosSq X Y → w ≤ P + Δ * bits (1 / cosSq X Y)) :
    w - Δ * (bits m + bitLoss ε) ≤ Cmax := by
  have h := (correlation_cost_robust hy hε he herr hΔ hcorr).trans hsum
  have hmax := sup'_le (s := univ) (f := cost)
    ⟨⟨0, hm⟩, mem_univ _⟩ (fun i _ => hcost i)
  linarith only [h, hmax]

end Correlation

/-- The nonzero diagonal coordinates of a common label, with zero padding. -/
def diagonal {d : ℕ} (s : Finset (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  WithLp.toLp 2 fun i => if i ∈ s then (1 : ℝ) else 0

private theorem diagonal_inner {d : ℕ} (s t : Finset (Fin d)) (hst : s ⊆ t) :
    ⟪diagonal s, diagonal t⟫ = s.card := by
  rw [PiLp.inner_apply]
  calc
    _ = ∑ i, if i ∈ s then (1 : ℝ) else 0 := by
      refine sum_congr rfl fun i _ => ?_
      by_cases hi : i ∈ s
      · simp [diagonal, hi, hst hi]
      · simp [diagonal, hi]
    _ = _ := by simp

/-- Keeping exactly r coordinates gives squared error 1 − r/d and cosine squared r/d. -/
theorem diagonal_truncation_exact {d : ℕ} (s : Finset (Fin d)) (hs : 0 < s.card) :
    ‖diagonal s - diagonal univ‖ ^ 2 / ‖diagonal (d := d) univ‖ ^ 2 =
      1 - (s.card : ℝ) / d ∧ cosSq (diagonal s) (diagonal univ) = (s.card : ℝ) / d := by
  have hd : 0 < d := hs.trans_le (by simpa using card_le_univ s)
  rw [norm_sub_sq_real, cosSq, ← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq,
    diagonal_inner s s (Subset.refl _), diagonal_inner s univ (subset_univ _),
    diagonal_inner univ univ (Subset.refl _), card_univ, Fintype.card_fin]
  constructor <;> field_simp
  ring

/-- Embed the full r-state label into the retained coordinates. Normalization
and monotonicity under this padding give the upper bound, and §8 gives equality. -/
theorem diagonal_spectral_sharp {d : ℕ} (s : Finset (Fin d)) (hs : 0 < s.card)
    {Δ : ℝ} (P : ∀ {n : ℕ}, EuclideanSpace ℝ (Fin n) → ℝ)
    (hfull : ∀ n : ℕ, 0 < n → P (diagonal (d := n) univ) = Δ * bits n)
    (hpad : ∀ {m n : ℕ} (e : Fin m ↪ Fin n) (t : Finset (Fin m)),
      P (diagonal (t.map e)) ≤ P (diagonal t))
    (hcorr : 0 < cosSq (diagonal s) (diagonal univ) →
      Δ * bits d ≤ P (diagonal s) + Δ * bits (1 / cosSq (diagonal s) (diagonal univ))) :
    P (diagonal s) = Δ * bits s.card := by
  have hd : 0 < d := hs.trans_le (by simpa using card_le_univ s)
  have hrestrict := hpad (s.orderEmbOfFin rfl).toEmbedding univ
  rw [map_orderEmbOfFin_univ, hfull s.card hs] at hrestrict
  rw [(diagonal_truncation_exact s hs).2] at hcorr
  have h := hcorr (by positivity)
  unfold bits at h ⊢
  rw [one_div_div, Real.log_div (by positivity) (by positivity), sub_div, mul_sub] at h
  exact le_antisymm hrestrict (by linarith only [h])

/-- Ten percent relative error saves less than 1/60 of a normalized bit. -/
theorem bit_loss_tenth : bitLoss (1 / 10) < 1 / 60 := by
  apply (div_lt_iff₀ log_two_pos).mpr
  exact (Real.log_le_sub_one_of_pos (by norm_num)).trans_lt (by linarith [Real.log_two_gt_d9])

/-- Even half-norm error saves less than half a normalized bit. -/
theorem bit_loss_half : bitLoss (1 / 2) < 1 / 2 := by
  apply (div_lt_iff₀ log_two_pos).mpr
  exact (Real.log_le_sub_one_of_pos (by norm_num)).trans_lt (by linarith [Real.log_two_gt_d9])

/-! ## Identity cuts and channel capacity -/

/-- Real coefficient matrix for a fully visible square block. -/
abbrev Block (n : ℕ) := Matrix (Fin n) (Fin n) ℝ

private theorem frob_sq {ι κ : Type*} [Fintype ι] [Fintype κ] (A : Matrix ι κ ℝ) :
    ‖A‖ ^ 2 = ∑ i, ∑ j, A i j ^ 2 := by
  simp only [Matrix.frobenius_norm_def, Real.rpow_two, Real.norm_eq_abs, sq_abs,
    ← Real.sqrt_eq_rpow]
  exact Real.sq_sqrt (by positivity)

private theorem frob_trace {n : ℕ} (A : Block n) :
    ‖A‖ ^ 2 = (A * Aᵀ).trace := by
  rw [frob_sq]
  simp [Matrix.trace, Matrix.diag, Matrix.mul_apply, sq]

/-- Each missing rank costs one squared unit. Track 39's trace Cauchy–Schwarz
bound gives 2 tr B ≤ rank B + ‖B‖², with equality for orthogonal projections. -/
theorem identity_rank_residual {n : ℕ} (B : Block n) :
    (n : ℝ) - B.rank ≤ ‖B - 1‖ ^ 2 := by
  have ht := GQAChebyshevRankAndDFT.trace_frobenius n B
  change B.trace ^ 2 ≤ (B.rank : ℝ) * (∑ i, ∑ j, B i j ^ 2) at ht
  rw [← frob_sq] at ht
  have ham : 2 * B.trace ≤ (B.rank : ℝ) + ‖B‖ ^ 2 := by
    apply le_of_sq_le_sq _ (by positivity)
    nlinarith only [ht, sq_nonneg ((B.rank : ℝ) - ‖B‖ ^ 2)]
  rw [frob_trace] at ham ⊢
  simp only [Matrix.transpose_sub, Matrix.transpose_one, sub_mul, mul_sub, Matrix.one_mul,
    Matrix.mul_one, Matrix.trace_sub, Matrix.trace_one, Fintype.card_fin, Matrix.trace_transpose]
  linarith only [ham]

/-- Sharp flat-spectrum rank bound for the identity, without a factorization hypothesis. -/
theorem flat_singular_rank_lower {r : ℕ} (B : Block r) {ε : ℝ}
    (herr : ‖B - 1‖ ≤ ε * √r) : (1 - ε ^ 2) * r ≤ (B.rank : ℝ) := by
  have h := pow_le_pow_left₀ (norm_nonneg _) herr 2
  rw [mul_pow, Real.sq_sqrt (by positivity)] at h
  linarith only [h, identity_rank_residual B]

/-- Equation (3) with the integer ceiling, also valid for the empty cut. -/
theorem flat_singular_rank_ceil {r : ℕ} (B : Block r) {ε : ℝ}
    (herr : ‖B - 1‖ ≤ ε * √r) : ⌈(1 - ε ^ 2) * r⌉₊ ≤ B.rank :=
  Nat.ceil_le.mpr (flat_singular_rank_lower B herr)

/-- A cut with at most 2^C states has this minimum capacity in bits. -/
theorem channel_capacity_lower {r : ℕ} {C ε : ℝ} (hr : 0 < r)
    (hε : 0 ≤ ε) (he : ε < 1) (hcap : (1 - ε ^ 2) * r ≤ (2 : ℝ) ^ C) :
    bits r + bits (1 - ε ^ 2) ≤ C := by
  have hp := retained_pos hε he
  have h := Real.log_le_log (by positivity) hcap
  rw [Real.log_mul hp.ne' (by positivity), Real.log_rpow (by norm_num)] at h
  rw [bits, bits, ← add_div, add_comm]
  exact (div_le_iff₀ log_two_pos).mpr h

/-- With more than half the squared energy required, an integer channel
cannot drop even one bit of a full k-bit table. -/
theorem full_width_channel {k C : ℕ} {ε : ℝ} (he : ε ^ 2 < 1 / 2)
    (hcap : (1 - ε ^ 2) * (2 : ℝ) ^ k ≤ 2 ^ C) : k ≤ C := by
  by_contra! h
  have hpow : (2 : ℝ) ^ (C + 1) ≤ 2 ^ k := pow_le_pow_right₀ (by norm_num) h
  rw [pow_succ] at hpow
  nlinarith only [hpow, hcap, mul_lt_mul_of_pos_right he (by positivity : (0 : ℝ) < 2 ^ k)]

/-- Passing a record of 256 independent 16-bit symbols through 256 bytes
allows a retained energy fraction of at most 2⁻²⁰⁴⁸. -/
theorem fp16_to_int8_obstruction {ε : ℝ}
    (hcap : (1 - ε ^ 2) * (2 : ℝ) ^ (4096 : ℕ) ≤ 2 ^ (2048 : ℕ)) :
    1 - ε ^ 2 ≤ 1 / (2 : ℝ) ^ (2048 : ℕ) := by
  rw [le_div_iff₀ (by positivity)]
  apply le_of_mul_le_mul_right _ (by positivity : (0 : ℝ) < 2 ^ (2048 : ℕ))
  rw [mul_assoc, ← pow_add, one_mul]
  exact hcap

/-! ## The finite operator table -/

/-- Each input indexes a row, with a single unit entry at its output symbol. -/
def oneHot {X Y : Type*} [DecidableEq Y] (f : X → Y) : Matrix X Y ℝ :=
  Matrix.of fun x y => if f x = y then 1 else 0

private theorem mismatch_row {X Y : Type*} [Fintype Y] [DecidableEq Y]
    (f g : X → Y) (x : X) :
    ∑ y, ((oneHot f - oneHot g) x y) ^ 2 = 2 * (if f x ≠ g x then 1 else 0) := by
  by_cases h : f x = g x
  · simp [oneHot, h]
  have row (y : Y) : ((oneHot f - oneHot g) x y) ^ 2 =
      (if f x = y then 1 else 0) + (if g x = y then 1 else 0) := by
    by_cases hf : f x = y
    · simp [oneHot, ← hf, Ne.symm h]
    · by_cases hg : g x = y <;> simp [oneHot, hf, hg]
  simp_rw [row]
  simp [sum_add_distrib, h, one_add_one_eq_two]

/-- The squared relative table distance is twice the disagreement fraction,
independent of any metric on the output alphabet. -/
theorem table_mismatch_frobenius {X Y : Type*} [Fintype X] [Nonempty X] [Fintype Y]
    [DecidableEq Y] (f g : X → Y) :
    ‖oneHot f - oneHot g‖ ^ 2 / ‖oneHot f‖ ^ 2 =
      2 * ((univ.filter fun x => f x ≠ g x).card / (Fintype.card X : ℝ)) := by
  have hnorm : ‖oneHot f‖ ^ 2 = Fintype.card X := by
    simp [frob_sq, oneHot, ite_pow]
  rw [hnorm, frob_sq]
  simp_rw [mismatch_row]
  have hx : (Fintype.card X : ℝ) ≠ 0 := by positivity
  rw [← mul_sum, sum_boole, div_eq_iff hx, mul_assoc, div_mul_cancel₀ _ hx]

/-! ## Numerical retrieval on fully visible blocks -/

/-- Exact real softmax at one index of a finite row. -/
def softmax {N : ℕ} (t : Fin N → ℝ) (i : Fin N) : ℝ :=
  Real.exp (t i) / ∑ j, Real.exp (t j)

private theorem partition_pos {N : ℕ} (t : Fin N → ℝ) (i : Fin N) :
    0 < ∑ j, Real.exp (t j) :=
  sum_pos (fun _ _ => Real.exp_pos _) ⟨i, mem_univ _⟩

/-- Arbitrary competitors trailing by at least W have no more total
probability than competitors all tied at exactly that gap. -/
theorem retrieval_margin_mass {N : ℕ} (hN : 2 ≤ N) (t : Fin N → ℝ) (i : Fin N)
    {W : ℝ} (hgap : ∀ j, j ≠ i → t j ≤ t i - W) :
    1 - softmax t i ≤ ((N : ℝ) - 1) * Real.exp (-W) / (1 + (N - 1 : ℝ) * Real.exp (-W)) ∧
    ((N : ℝ) - 1) * Real.exp (-W) / (1 + (N - 1 : ℝ) * Real.exp (-W)) ≤
      ((N : ℝ) - 1) * Real.exp (-W) := by
  let u := ((N : ℝ) - 1) * Real.exp (-W)
  have hn : 1 ≤ N := by omega
  have hu : 0 ≤ u := mul_nonneg (sub_nonneg.mpr (by exact_mod_cast hn)) (Real.exp_pos _).le
  have hden : 0 < 1 + u := by positivity
  have hsum : ∑ j, Real.exp (t j) ≤ Real.exp (t i) * (1 + u) := by
    have h := sum_le_card_nsmul (univ.erase i) (fun j => Real.exp (t j))
      (Real.exp (t i - W)) (fun j hj => Real.exp_le_exp.mpr (hgap j (ne_of_mem_erase hj)))
    rw [sum_erase_eq_sub (mem_univ i), card_erase_of_mem (mem_univ i), card_univ,
      Fintype.card_fin, nsmul_eq_mul, Nat.cast_sub hn, Nat.cast_one, sub_eq_add_neg (t i),
      Real.exp_add] at h
    unfold u
    linarith only [h]
  change 1 - softmax t i ≤ u / (1 + u) ∧ u / (1 + u) ≤ u
  constructor
  · have h : 1 / (1 + u) ≤ softmax t i :=
      (div_le_div_iff₀ hden (partition_pos t i)).mpr (by simpa only [one_mul] using hsum)
    have hsum' : 1 / (1 + u) + u / (1 + u) = 1 := by
      rw [← add_div, div_self hden.ne']
    linarith only [h, hsum']
  · exact (div_le_iff₀ hden).mpr (by nlinarith only [sq_nonneg u])

private theorem retrieval_row {n : ℕ} (A : Block n) (i : Fin n) {η : ℝ}
    (hpos : ∀ j, 0 ≤ A i j) (hrow : ∑ j, A i j ≤ 1) (hdiag : 1 - A i i ≤ η) :
    ∑ j, ((A - 1) i j) ^ 2 ≤ 2 * η ^ 2 := by
  have hmass : ∑ j ∈ univ.erase i, A i j ≤ 1 - A i i := by
    rw [sum_erase_eq_sub (mem_univ i)]
    linarith only [hrow]
  have hnn : 0 ≤ ∑ j ∈ univ.erase i, A i j := sum_nonneg fun j _ => hpos j
  have hoff := (sum_sq_le_sq_sum_of_nonneg (s := univ.erase i) (f := A i)
    (fun j _ => hpos j)).trans (pow_le_pow_left₀ hnn (hmass.trans hdiag) 2)
  have hdiag' := pow_le_pow_left₀ (hnn.trans hmass) hdiag 2
  have heq : ∑ j ∈ univ.erase i, ((A - 1) i j) ^ 2 = ∑ j ∈ univ.erase i, A i j ^ 2 := by
    refine sum_congr rfl fun j hj => ?_
    simp [(ne_of_mem_erase hj).symm]
  rw [← sum_erase_add univ _ (mem_univ i), heq, Matrix.sub_apply, Matrix.one_apply_eq]
  linarith only [hoff, hdiag']

/-- Each row contributes at most η² on and η² off the diagonal. Row sums
may be below one when the preferred-key block omits other keys. -/
theorem retrieval_operator_frobenius {n : ℕ} (A : Block n) {η : ℝ}
    (hpos : ∀ i j, 0 ≤ A i j) (hrow : ∀ i, ∑ j, A i j ≤ 1) (hdiag : ∀ i, 1 - A i i ≤ η) :
    ‖A - 1‖ ^ 2 ≤ 2 * n * η ^ 2 := by
  rw [frob_sq]
  have h := sum_le_sum (s := univ) fun i _ => retrieval_row A i (hpos i) (hrow i) (hdiag i)
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at h
  exact h.trans_eq (by ring)

/-- Equation (4) by the Frobenius triangle inequality. When the combined
budget exceeds one the same inequality holds with a vacuous right-hand side. -/
theorem retrieval_approx_rank_lower {n : ℕ} (A B : Block n) {η δ : ℝ} (hη : 0 ≤ η)
    (hpos : ∀ i j, 0 ≤ A i j) (hrow : ∀ i, ∑ j, A i j ≤ 1) (hdiag : ∀ i, 1 - A i i ≤ η)
    (herr : ‖B - A‖ ≤ δ * √n) : n * (1 - (δ + √2 * η) ^ 2) ≤ (B.rank : ℝ) := by
  have h : ‖A - 1‖ ≤ √2 * η * √n := by
    apply le_of_sq_le_sq _ (by positivity)
    rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]
    exact (retrieval_operator_frobenius A hpos hrow hdiag).trans_eq (by ring)
  rw [mul_comm]
  apply flat_singular_rank_lower
  rw [add_mul]
  exact (norm_sub_le_norm_sub_add_norm_sub B A 1).trans (add_le_add herr h)

/-! ## QFN bounded-coordinate witness -/

/-- For ±2 keys a mismatch costs eight unscaled dot-product units.
At width 256 and scale 1/16, 64 mismatches cost 32 logits. -/
theorem hamming_margin_256 (u v : Fin 256 → ℝ)
    (hu : ∀ i, u i = -2 ∨ u i = 2) (hv : ∀ i, v i = -2 ∨ v i = 2)
    (hd : 64 ≤ (univ.filter fun i => u i ≠ v i).card) :
    32 ≤ ((∑ i, u i * u i) - ∑ i, u i * v i) / 16 := by
  have step (i : Fin 256) : u i * u i - u i * v i = 8 * (if u i ≠ v i then 1 else 0) := by
    rcases hu i with h | h <;> rcases hv i with k | k <;> norm_num [h, k]
  rw [← sum_sub_distrib]
  simp_rw [step]
  rw [← mul_sum, sum_boole]
  have hc : (64 : ℝ) ≤ (univ.filter fun i => u i ≠ v i).card := by exact_mod_cast hd
  linarith only [hc]

/-- A rational lower bound on e certifies the QFN tail below 3.32 × 10⁻⁹. -/
theorem qfn_tail_bound : 262143 * Real.exp (-32) < 0.00000000332 := by
  have he : (2.71828 : ℝ) < Real.exp 1 := lt_trans (by norm_num) Real.exp_one_gt_d9
  have h : (2.71828 : ℝ) ^ (32 : ℕ) ≤ Real.exp 32 := by
    have hp := pow_le_pow_left₀ (by norm_num) he.le 32
    rw [← Real.exp_nat_mul, mul_one, Nat.cast_ofNat] at hp
    exact hp
  rw [Real.exp_neg, ← div_eq_mul_inv, div_lt_iff₀ (Real.exp_pos _)]
  exact lt_of_lt_of_le (by norm_num) (mul_le_mul_of_nonneg_left h (by norm_num))

/-- For payloads in [−1,1] each unit of nonpreferred mass costs at most
two units of output error in any one coordinate. -/
theorem retrieval_value_error {N : ℕ} (t v : Fin N → ℝ) (i : Fin N)
    (hv : ∀ j, |v j| ≤ 1) :
    |(∑ j, softmax t j * v j) - v i| ≤ 2 * (1 - softmax t i) := by
  have hp : ∀ j, 0 ≤ softmax t j :=
    fun j => div_nonneg (Real.exp_pos _).le (partition_pos t i).le
  have hunit : ∑ j, softmax t j = 1 := by
    unfold softmax
    rw [← sum_div, div_self (partition_pos t i).ne']
  have heq : (∑ j, softmax t j * v j) - v i =
      ∑ j ∈ univ.erase i, softmax t j * (v j - v i) := by
    rw [sum_erase_eq_sub (mem_univ i), sub_self, mul_zero, sub_zero]
    simp_rw [mul_sub, sum_sub_distrib, ← sum_mul, hunit, one_mul]
  rw [heq]
  refine (abs_sum_le_sum_abs _ _).trans ?_
  calc
    _ ≤ ∑ j ∈ univ.erase i, 2 * softmax t j := by
      refine sum_le_sum fun j _ => ?_
      rw [abs_mul, abs_of_nonneg (hp j), mul_comm (2 : ℝ)]
      exact mul_le_mul_of_nonneg_left ((abs_sub _ _).trans
        (by linarith only [hv i, hv j])) (hp j)
    _ = _ := by rw [← mul_sum, sum_erase_eq_sub (mem_univ i), hunit]

/-- Uniform coordinate error of exact finite attention with a QFN-sized
row and logit margin 32. -/
theorem qfn_output_error (t v : Fin 262144 → ℝ) (i : Fin 262144)
    (hgap : ∀ j, j ≠ i → t j ≤ t i - 32) (hv : ∀ j, |v j| ≤ 1) :
    |(∑ j, softmax t j * v j) - v i| < 0.00000000664 := by
  obtain ⟨ha, hb⟩ := retrieval_margin_mass (by decide) t i hgap
  have h := ha.trans hb
  norm_num only [Nat.cast_ofNat, show (262144 : ℝ) - 1 = 262143 by norm_num] at h
  exact (retrieval_value_error t v i hv).trans_lt (by linarith only [h, qfn_tail_bound])

/-- Every nearest-symbol decoder is exact inside the open half-spacing ball,
in particular for the sup or Euclidean metric on a vector alphabet. -/
theorem grid_decode_exact {ι M : Type*} [MetricSpace M] (grid : ι → M)
    {h : ℝ} (hsep : ∀ i j, i ≠ j → h ≤ dist (grid i) (grid j))
    {x : M} {i decoded : ι} (herr : dist x (grid i) < h / 2)
    (hnear : ∀ j, dist x (grid decoded) ≤ dist x (grid j)) : decoded = i := by
  by_contra hne
  have h := (hsep decoded i hne).trans (dist_triangle _ x _)
  rw [dist_comm (grid decoded) x] at h
  linarith only [h, herr, hnear i]

/-- The uniform 16-bit alphabet including both endpoints of [−1,1]. -/
def level16 (i : Fin 65536) : ℝ := 2 * i.val / 65535 - 1

/-- Distinct symbols on this alphabet are at least 2/65535 apart. -/
theorem level16_separated (i j : Fin 65536) (h : i ≠ j) :
    2 / 65535 ≤ dist (level16 i) (level16 j) := by
  rw [Real.dist_eq, le_abs]
  unfold level16
  rcases lt_or_gt_of_ne h with hij | hji
  · have hval : (i.val : ℝ) + 1 ≤ j.val := by exact_mod_cast (show i.val + 1 ≤ j.val from hij)
    right
    linarith only [hval]
  · have hval : (j.val : ℝ) + 1 ≤ i.val := by exact_mod_cast (show j.val + 1 ≤ i.val from hji)
    left
    linarith only [hval]

/-- The finite-softmax bias and a further 1.525 × 10⁻⁵ of absolute
implementation error together leave the 16-bit nearest symbol unchanged. -/
theorem qfn_grid_decode (t : Fin 262144 → ℝ) (v : Fin 262144 → Fin 65536) (i : Fin 262144)
    (hgap : ∀ j, j ≠ i → t j ≤ t i - 32) {x : ℝ} {decoded : Fin 65536}
    (herr : |x - ∑ j, softmax t j * level16 (v j)| < 0.00001525)
    (hnear : ∀ j, dist x (level16 decoded) ≤ dist x (level16 j)) : decoded = v i := by
  have hv (j : Fin 262144) : |level16 (v j)| ≤ 1 := by
    have h : ((v j).val : ℝ) ≤ 65535 := by
      exact_mod_cast (show (v j).val ≤ 65535 by omega)
    unfold level16
    exact abs_le.mpr ⟨by linarith [Nat.cast_nonneg (α := ℝ) (v j).val], by linarith⟩
  have hout := qfn_output_error t (fun j => level16 (v j)) i hgap hv
  refine grid_decode_exact level16 level16_separated ?_ hnear
  refine (dist_triangle x (∑ j, softmax t j * level16 (v j)) _).trans_lt ?_
  rw [Real.dist_eq, Real.dist_eq]
  linarith only [herr, hout]

/-! ## Appendix B at co-located sites -/

/-- The rank-one maximum when every site sees the same perturbation,
after dropping the common mean-zero term. -/
def maxLogit {m : ℕ} (hm : 0 < m) (t : Fin m → ℝ) : ℝ :=
  univ.sup' ⟨⟨0, hm⟩, mem_univ _⟩ t

/-- Largest minus smallest finite logit. -/
def spread {m : ℕ} (hm : 0 < m) (t : Fin m → ℝ) : ℝ :=
  maxLogit hm t - univ.inf' ⟨⟨0, hm⟩, mem_univ _⟩ t

/-- Keeping a maximizer and any other term already gives this log-partition
gap. For two alternatives the estimate is exact. -/
theorem log_partition_gap {m : ℕ} (hm : 2 ≤ m) (t : Fin m → ℝ) :
    Real.log (1 + Real.exp (-spread (by omega) t)) ≤
      Real.log (∑ i, Real.exp (t i)) - maxLogit (by omega) t := by
  have hm' : 0 < m := by omega
  have hne : (univ : Finset (Fin m)).Nonempty := ⟨⟨0, hm'⟩, mem_univ _⟩
  obtain ⟨i, _, hi⟩ := exists_mem_eq_sup' hne t
  obtain ⟨j, _, hj⟩ := exists_mem_ne (s := (univ : Finset (Fin m))) (by simpa) i
  let a := univ.inf' hne t
  have hmin : a ≤ t j := inf'_le t (mem_univ j)
  have hsum : Real.exp (t i) + Real.exp a ≤ ∑ k, Real.exp (t k) := by
    refine (add_le_add_right (Real.exp_le_exp.mpr hmin) _).trans ?_
    rw [← sum_pair (f := fun k => Real.exp (t k)) hj.symm]
    exact sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => (Real.exp_pos _).le)
  have hmax : maxLogit hm' t = t i := hi
  unfold spread
  rw [hmax, neg_sub, Real.exp_sub, le_sub_iff_add_le]
  change Real.log (1 + Real.exp a / Real.exp (t i)) + t i ≤ _
  calc
    _ = Real.log ((1 + Real.exp a / Real.exp (t i)) * Real.exp (t i)) := by
      rw [Real.log_mul (by positivity) (Real.exp_pos _).ne', Real.log_exp]
    _ ≤ _ := by
      rw [add_mul, one_mul, div_mul_cancel₀ _ (Real.exp_pos _).ne']
      exact Real.log_le_log (by positivity) hsum

/-- The co-located rank-one value is strictly too small for every finite
softmax row of length at least two. -/
theorem max_lt_log_partition {m : ℕ} (hm : 2 ≤ m) (t : Fin m → ℝ) :
    maxLogit (by omega) t < Real.log (∑ i, Real.exp (t i)) := by
  apply sub_pos.mp
  exact lt_of_lt_of_le (Real.log_pos (lt_add_of_pos_right _ (Real.exp_pos _)))
    (log_partition_gap hm t)

/-- At equal logits the discrepancy is precisely ln m, independent of scale. -/
theorem equal_logit_gap {m : ℕ} (hm : 0 < m) (c : ℝ) :
    Real.log (∑ _ : Fin m, Real.exp c) - maxLogit hm (fun _ => c) = Real.log m := by
  have hmax : maxLogit hm (fun _ => c) = c :=
    sup'_const (s := (univ : Finset (Fin m))) ⟨⟨0, hm⟩, mem_univ _⟩ c
  rw [hmax, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul,
    Real.log_mul (by positivity) (Real.exp_pos _).ne', Real.log_exp, add_sub_cancel_right]

end

end MLResearch.GQARobustATGCuts
