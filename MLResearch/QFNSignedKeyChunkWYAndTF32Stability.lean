/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.QFNRegimeStratifiedGDNStateAndStationarity
import MLResearch.GDNTreeWYAndBlockInverse

/-! # Signed keys, triangular solves and WY precision

Time indices start at zero. Finite sections use the induced maximum absolute row sum.
A kernel supplies the entries below the diagonal. Its values elsewhere are ignored.
-/

namespace MLResearch.QFNSignedKeyChunkWYAndTF32Stability
noncomputable section
open Finset
open scoped Matrix Matrix.Norms.Operator NNReal

/-! ## A. Constant couplings of either sign -/

/-- Coefficients indexed by destination time and source time. -/
abbrev Kernel := ℕ → ℕ → ℝ

/-- Restriction to a square section of size C. -/
def sectionMat (C : ℕ) (f : Kernel) : Matrix (Fin C) (Fin C) ℝ := fun i j => f i j

/-- Strict lower part of a coefficient kernel. -/
def lower (f : Kernel) : Kernel := fun i j => if j < i then f i j else 0

/-- Forward substitution for all columns of the unit lower triangular inverse. -/
def entry (f : Kernel) (i j : ℕ) : ℝ :=
  (if i = j then 1 else 0) - ∑ k : Fin i, f i k * entry f k j
termination_by i
decreasing_by exact k.isLt

private lemma above (f : Kernel) {i j : ℕ} (h : i < j) : entry f i j = 0 := by
  induction i using Nat.strong_induction_on with
  | h i ih =>
    rw [entry]
    simp [h.ne, fun k : Fin i => ih k k.isLt (k.isLt.trans h)]

/-- Diagonal, upper triangle and inclusive lower-column recurrence. -/
theorem inverse_recurrence (f : Kernel) (i j : ℕ) :
    entry f i i = 1 ∧ (i < j → entry f i j = 0) ∧
    (j < i → entry f i j = -∑ k ∈ Ico j i, f i k * entry f k j) := by
  refine ⟨?_, above f, ?_⟩
  · rw [entry]
    simp [fun k : Fin i => above f k.isLt]
  · intro h
    rw [entry, Fin.sum_univ_eq_sum_range (fun k => f i k * entry f k j)]
    simp only [ite_eq_right h.ne', zero_sub, neg_inj]
    symm
    apply sum_subset (fun k hk => mem_range.mpr (mem_Ico.mp hk).2)
    intro k hk hki
    rw [above f (show k < j by
      have := mem_range.mp hk
      simp only [mem_Ico, not_and] at hki
      omega), mul_zero]

private lemma const_step (a : ℝ) (i j : ℕ) :
    entry (fun _ _ => a) (i+1) j = (if i+1 = j then 1 else 0) -
      (if i = j then 1 else 0) + (1-a) * entry (fun _ _ => a) i j := by
  have h := entry.eq_def (fun _ _ => a) i j
  rw [entry, Fin.sum_univ_castSucc]
  simp only [Fin.val_castSucc, Fin.val_last]
  linarith

/-- Closed form below the diagonal, valid simultaneously for both signs. -/
theorem constant_entry (a : ℝ) (j t : ℕ) :
    entry (fun _ _ => a) (j+1+t) j = -a * (1-a)^t := by
  induction t with
  | zero => simp [const_step, (inverse_recurrence (fun _ _ => a) j j).1]; ring
  | succ t ih =>
    rw [show j+1+(t+1) = (j+1+t)+1 by omega, const_step, ih, pow_succ]
    simp only [ite_eq_right (show j+1+t+1 ≠ j by omega), ite_eq_right (show j+1+t ≠ j by omega)]
    ring

private lemma row_le_norm {C : ℕ} (M : Matrix (Fin C) (Fin C) ℝ) (i : Fin C) :
    ∑ j, |M i j| ≤ ‖M‖ := by
  rw [Matrix.linfty_opNorm_def]
  simpa only [NNReal.coe_sum, coe_nnnorm, Real.norm_eq_abs] using
    (NNReal.coe_le_coe.mpr (le_sup (f := fun k : Fin C => ∑ j, ‖M k j‖₊) (mem_univ i)))

private lemma norm_le_rows {C : ℕ} (M : Matrix (Fin C) (Fin C) ℝ) {b : ℝ} (hb : 0 ≤ b)
    (h : ∀ i, ∑ j, |M i j| ≤ b) : ‖M‖ ≤ b := by
  rw [Matrix.linfty_opNorm_def]
  apply (NNReal.coe_le_coe (r₂ := ⟨b,hb⟩)).mpr (Finset.sup_le ?_)
  intro i _
  apply NNReal.coe_le_coe.mp
  change (↑(∑ j, ‖M i j‖₊) : ℝ) ≤ b
  simpa only [NNReal.coe_sum, coe_nnnorm, Real.norm_eq_abs] using h i

private lemma constant_row (a : ℝ) {C : ℕ} (i : Fin C) :
    ∑ j, |sectionMat C (entry (fun _ _ => a)) i j| =
      1 + |a| * ∑ t ∈ range i.val, |1-a|^t := by
  unfold sectionMat
  rw [Fin.sum_univ_eq_sum_range (fun j => |entry (fun _ _ => a) i j|)]
  rw [← sum_subset (range_mono (show i.val+1 ≤ C from i.isLt)) (fun j _ hj => by
    simp [above _ (show i.val < j by simp only [mem_range] at hj; omega)])]
  rw [sum_range_succ, (inverse_recurrence _ i i).1, abs_one, add_comm, mul_sum]
  rw [← sum_range_reflect (fun t => |a| * |1-a|^t)]
  apply congrArg (1 + ·)
  apply sum_congr rfl
  intro j hj
  have ht := mem_range.mp hj
  have he := constant_entry a j (i.val-1-j)
  rw [show j+1+(i.val-1-j) = i.val by omega] at he
  rw [he, abs_mul, abs_neg, abs_pow]

/-- Every nonnegative constant coupling up to one gives inverse norm at most two. -/
theorem nonnegative_inverse_cap (n : ℕ) {a : ℝ} (h0 : 0 ≤ a) (h1 : a ≤ 1) :
    ‖sectionMat (n+1) (entry (fun _ _ => a))‖ ≤ 2 := by
  apply norm_le_rows _ (by norm_num)
  intro i
  rw [constant_row, abs_of_nonneg h0, abs_of_nonneg (sub_nonneg.mpr h1)]
  have h := geom_sum_mul_neg (1-a) i.val
  have hp := pow_nonneg (sub_nonneg.mpr h1) i.val
  nlinarith

/-- A uniform negative triangle attains exponential growth in its final row. -/
theorem negative_inverse_norm (n : ℕ) {a : ℝ} (ha : 0 ≤ a) :
    ‖sectionMat (n+1) (entry (fun _ _ => -a))‖ = (1+a)^n := by
  have row (i : Fin (n+1)) : ∑ j, |sectionMat (n+1) (entry (fun _ _ => -a)) i j| =
      (1+a)^i.val := by
    rw [constant_row, abs_neg, abs_of_nonneg ha, sub_neg_eq_add, abs_of_nonneg (by linarith)]
    have h := geom_sum_mul (1+a) i.val
    nlinarith
  apply le_antisymm
  · apply norm_le_rows _ (by positivity)
    intro i
    rw [row]
    exact pow_le_pow_right₀ (by linarith) (Nat.le_of_lt_succ i.isLt)
  · simpa only [row, Fin.val_last] using row_le_norm
      (sectionMat (n+1) (entry (fun _ _ => -a))) (Fin.last n)

private lemma system_row (a : ℝ) {C : ℕ} (i : Fin C) :
    ∑ j, |(1 + sectionMat C (lower (fun _ _ => a))) i j| = 1 + i.val * |a| := by
  have point (j : Fin C) : |(1 + sectionMat C (lower (fun _ _ => a))) i j| =
      (if i.val = j.val then 1 else 0) + (if j.val < i.val then |a| else 0) := by
    by_cases e : i = j
    · subst j; simp [sectionMat, lower]
    · simp [sectionMat, lower, e, ← Fin.ext_iff, apply_ite abs]
  simp_rw [point]
  rw [sum_add_distrib]
  simp only [← Fin.ext_iff, sum_ite_eq, mem_univ, ite_true]
  rw [Fin.sum_univ_eq_sum_range (fun j => if j < i.val then |a| else 0),
    ← sum_subset (range_mono i.isLt.le) (fun k _ hk => ite_eq_right (fun h => hk (mem_range.mpr h)))]
  rw [sum_congr rfl (g := fun _ => |a|) (fun k hk => ite_eq_left (mem_range.mp hk))]
  simp

/-- The coefficient matrix has induced norm one plus the last absolute row sum of L. -/
theorem constant_system_norm (n : ℕ) (a : ℝ) :
    ‖1 + sectionMat (n+1) (lower (fun _ _ => a))‖ = 1 + n * |a| := by
  apply le_antisymm
  · apply norm_le_rows _ (by positivity)
    intro i
    rw [system_row]
    exact add_le_add_right (mul_le_mul_of_nonneg_right (by exact_mod_cast
      (Nat.le_of_lt_succ i.isLt)) (abs_nonneg a)) _
  · have h := row_le_norm
      (1 + sectionMat (n+1) (lower (fun _ _ => a))) (Fin.last n)
    rw [system_row] at h
    exact h

/-- Track 65's constant-model condition bound and its smallest unit negative counterexample. -/
theorem toeplitz_separation (n : ℕ) {a : ℝ} (h0 : 0 ≤ a) (h1 : a ≤ 1) :
    ‖1 + sectionMat (n+1) (lower (fun _ _ => a))‖ *
      ‖sectionMat (n+1) (entry (fun _ _ => a))‖ ≤ 2*(n+1) ∧
    ‖sectionMat 3 (entry (fun _ _ => -(1 : ℝ)))‖ = 4 := by
  constructor
  · rw [constant_system_norm, abs_of_nonneg h0]
    have h := mul_le_mul_of_nonneg_left (nonnegative_inverse_cap n h0 h1)
      (show 0 ≤ 1+(n : ℝ)*a by positivity)
    nlinarith [mul_le_mul_of_nonneg_left h1 (Nat.cast_nonneg (α := ℝ) n)]
  · norm_num [negative_inverse_norm 2 (a := 1) (by norm_num)]

/-- At ten percent coupling even the rounded maxima of the two captures are exceeded. -/
theorem signed_witness_64 :
    let N := sectionMat 64 (entry (fun _ _ => -(0.1 : ℝ)))
    9.06 < ‖N‖ ∧ 260.7 < ‖1 + sectionMat 64 (lower (fun _ _ => -(0.1 : ℝ)))‖ * ‖N‖ := by
  dsimp only
  rw [negative_inverse_norm 63 (by norm_num), constant_system_norm 63]
  norm_num

/-! ## B. Comparison, product envelopes and the block solve -/

private lemma lower_dot (f g : Kernel) {C : ℕ} (i j : Fin C) :
    (sectionMat C (lower f) * sectionMat C g) i j = ∑ k : Fin i.val, f i k * g k j := by
  rw [Matrix.mul_apply]
  unfold sectionMat lower
  rw [Fin.sum_univ_eq_sum_range (fun k => (if k < i.val then f i k else 0) * g k j),
    Fin.sum_univ_eq_sum_range (fun k => f i k * g k j),
    ← sum_subset (range_mono i.isLt.le) (fun k _ hk => by simp [mem_range.mpr.mt hk])]
  exact sum_congr rfl fun k hk => by simp [mem_range.mp hk]

private lemma section_right (C : ℕ) (f : Kernel) :
    (1 + sectionMat C (lower f)) * sectionMat C (entry f) = 1 := by
  rw [add_mul, one_mul]
  ext i j
  rw [Matrix.add_apply, lower_dot]
  change entry f i j + _ = _
  rw [entry, Matrix.one_apply]
  simp [Fin.ext_iff]

/-- Forward substitution computes the matrix inverse in every finite section. -/
theorem section_inverse (C : ℕ) (f : Kernel) :
    (1 + sectionMat C (lower f))⁻¹ = sectionMat C (entry f) :=
  Matrix.inv_eq_right_inv (section_right C f)

private lemma entry_compare (f : Kernel) (i j : ℕ) :
    |entry f i j| ≤ entry (fun m k => -|f m k|) i j := by
  induction i using Nat.strong_induction_on with
  | h i ih =>
    rw [entry, entry]
    simp only [neg_mul, sum_neg_distrib, sub_neg_eq_add]
    refine (abs_sub _ _).trans (add_le_add ?_ ((abs_sum_le_sum_abs _ _).trans ?_))
    · split <;> norm_num
    · apply sum_le_sum
      intro k _
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (ih k k.isLt) (abs_nonneg _)

/-- Entrywise comparison for every finite strictly lower real matrix. -/
theorem comparison {C : ℕ} (L : Matrix (Fin C) (Fin C) ℝ)
    (hl : ∀ i j, i ≤ j → L i j = 0) (i j : Fin C) :
    |(1+L)⁻¹ i j| ≤ (1-L.map abs)⁻¹ i j := by
  let f : Kernel := fun m k => if h : m < C ∧ k < C then L ⟨m,h.1⟩ ⟨k,h.2⟩ else 0
  have hL : L = sectionMat C (lower f) := by
    ext m k
    by_cases h : k < m <;> simp [sectionMat, lower, f, h, k.isLt, m.isLt]
    exact hl m k (le_of_not_gt h)
  have hM : -L.map abs = sectionMat C (lower (fun m k => -|f m k|)) := by
    ext m k
    by_cases h : k < m <;> simp [sectionMat, lower, f, h, k.isLt, m.isLt]
    exact hl m k (le_of_not_gt h)
  rw [sub_eq_add_neg, hM, hL, section_inverse, section_inverse]
  exact entry_compare f i j

private def mass (f : Kernel) (C i : ℕ) := ∑ j : Fin C, |entry f i j|

private lemma mass_step (f : Kernel) {C i : ℕ} (hi : i < C) :
    mass f C i ≤ 1 + ∑ k : Fin i, |f i k| * mass f C k := by
  have h (j : Fin C) : |entry f i j| ≤ (if i = j.val then (1:ℝ) else 0) +
      ∑ k : Fin i, |f i k| * |entry f k j| := by
    rw [entry]
    apply (abs_sub _ _).trans (add_le_add ?_ ?_)
    · split <;> norm_num
    · simpa only [abs_mul] using abs_sum_le_sum_abs (fun k : Fin i => f i k * entry f k j) univ
  unfold mass
  refine (sum_le_sum fun j _ => h j).trans_eq ?_
  rw [sum_add_distrib, sum_comm (f := fun (j : Fin C) (k : Fin i) => |f i k| * |entry f k j|)]
  simp_rw [← mul_sum]
  congr 1
  change (∑ j : Fin C, if (⟨i, hi⟩ : Fin C).val = j.val then (1:ℝ) else 0) = 1
  have he (j : Fin C) : (i = j.val) = ((⟨i,hi⟩ : Fin C) = j) :=
    propext ⟨fun e => Fin.ext e, fun e => congrArg Fin.val e⟩
  simp_rw [he]
  simp

private def growth (r : ℕ → ℝ) (n : ℕ) := ∏ k ∈ range n, (1+r k)

private lemma growth_mono {r : ℕ → ℝ} (hr : ∀ k, 0 ≤ r k) : Monotone (growth r) := by
  apply monotone_nat_of_le_succ
  intro k
  unfold growth
  rw [prod_range_succ]
  exact le_mul_of_one_le_right (prod_nonneg fun i _ => by linarith [hr i]) (by linarith [hr k])

private lemma growth_sum (r : ℕ → ℝ) (i : ℕ) :
    1 + ∑ k ∈ range i, r k * growth r k = growth r i := by
  induction i with
  | zero => simp [growth]
  | succ i ih =>
    rw [sum_range_succ, ← add_assoc, ih]
    simp only [growth, prod_range_succ]
    ring

private lemma column_bound (n : ℕ) (f : Kernel) (r : ℕ → ℝ) (hr : ∀ k, 0 ≤ r k)
    (hf : ∀ i < n+1, ∀ k < i, |f i k| ≤ r k) :
    ‖sectionMat (n+1) (entry f)‖ ≤ ∏ k ∈ range n, (1+r k) := by
  have h (i : ℕ) (hi : i < n+1) : mass f (n+1) i ≤ growth r i := by
    induction i using Nat.strong_induction_on with
    | h i ih =>
      refine (mass_step f hi).trans ?_
      rw [← growth_sum, ← Fin.sum_univ_eq_sum_range]
      apply add_le_add_right (sum_le_sum fun k _ => ?_)
      exact mul_le_mul (hf i hi k k.isLt) (ih k k.isLt (k.isLt.trans hi))
        (sum_nonneg fun _ _ => abs_nonneg _) (hr k)
  exact norm_le_rows _ (prod_nonneg fun k _ => by linarith [hr k]) fun i =>
    (h i i.isLt).trans (growth_mono hr (Nat.le_of_lt_succ i.isLt))

/-- The column product is attained for every envelope by taking all signs negative. -/
theorem column_product (n : ℕ) (f : Kernel) (r : ℕ → ℝ) (hr : ∀ k, 0 ≤ r k)
    (hf : ∀ i < n+1, ∀ k < i, |f i k| ≤ r k) :
    ‖sectionMat (n+1) (entry f)‖ ≤ ∏ k ∈ range n, (1+r k) ∧
    ‖sectionMat (n+1) (entry (fun _ k => -r k))‖ = ∏ k ∈ range n, (1+r k) := by
  refine ⟨column_bound n f r hr hf, le_antisymm
    (column_bound n _ r hr (fun _ _ k _ => by simp [abs_of_nonneg (hr k)])) ?_⟩
  let g : Kernel := fun _ k => -r k
  let A := 1 + sectionMat (n+1) (lower g)
  let N := sectionMat (n+1) (entry g)
  let x : Fin (n+1) → ℝ := fun i => growth r i
  have sol : A *ᵥ x = 1 := by
    ext i
    change ((1 + sectionMat (n+1) (lower g)) *ᵥ x) i = 1
    rw [Matrix.add_mulVec, Matrix.one_mulVec]
    change growth r i + (sectionMat (n+1) (lower g) *
      sectionMat (n+1) (fun k _ => growth r k)) i i = 1
    rw [lower_dot, Fin.sum_univ_eq_sum_range (fun k => g i k * growth r k)]
    simp only [g, neg_mul, sum_neg_distrib]
    linarith [growth_sum r i]
  have hx : N *ᵥ 1 = x := by
    rw [← sol, Matrix.mulVec_mulVec, show N*A = 1 from mul_eq_one_comm.mp (section_right _ _),
      Matrix.one_mulVec]
  have hxlast := congrFun hx (Fin.last n)
  change (∑ j, N (Fin.last n) j * 1) = growth r n at hxlast
  simp only [mul_one] at hxlast
  change growth r n ≤ ‖N‖
  rw [← hxlast]
  exact (sum_le_sum fun j _ => le_abs_self _).trans (row_le_norm N (Fin.last n))

/-- A row-sum step gives a second product certificate for a variable signed triangle. -/
theorem row_product (n : ℕ) (f : Kernel) (r : ℕ → ℝ) (hr : ∀ k, 0 ≤ r k)
    (hf : ∀ k < n, ∑ j : Fin (k+1), |f (k+1) j| ≤ r k) :
    ‖sectionMat (n+1) (entry f)‖ ≤ ∏ k ∈ range n, (1+r k) := by
  have h (i : ℕ) (hi : i < n+1) : mass f (n+1) i ≤ growth r i := by
    induction i using Nat.strong_induction_on with
    | h i ih =>
      refine (mass_step f hi).trans ?_
      cases i with
      | zero => simp [growth]
      | succ k =>
        have h1 : 1 ≤ growth r k := (growth_mono hr (Nat.zero_le k) : growth r 0 ≤ _)
        calc
          _ ≤ 1 + ∑ j : Fin (k+1), |f (k+1) j| * growth r k := by
            apply add_le_add_right (sum_le_sum fun j _ => ?_)
            exact mul_le_mul_of_nonneg_left ((ih j j.isLt (j.isLt.trans hi)).trans
              (growth_mono hr (Nat.le_of_lt_succ j.isLt))) (abs_nonneg _)
          _ ≤ 1 + r k * growth r k := by
            rw [← sum_mul]
            gcongr
            exact hf k (by omega)
          _ ≤ _ := by
            unfold growth at *
            rw [prod_range_succ]
            linarith
  exact norm_le_rows _ (prod_nonneg fun k _ => by linarith [hr k]) fun i =>
    (h i i.isLt).trans (growth_mono hr (Nat.le_of_lt_succ i.isLt))

/-- Join two diagonal tiles with a rectangular lower-left block. -/
def join {ι κ : Type*} (A : Matrix ι ι ℝ) (B : Matrix κ ι ℝ) (D : Matrix κ κ ℝ) :=
  Matrix.fromBlocks A 0 B D

/-- Merge two solved diagonal tiles in the multiplication order used by the block inverse. -/
def merge {ι κ : Type*} [Fintype ι] [Fintype κ]
    (X : Matrix ι ι ℝ) (B : Matrix κ ι ℝ) (Y : Matrix κ κ ℝ) := join X (-Y * B * X) Y

/-- The block merge gives a two-sided inverse at any tile size. -/
theorem block_exact {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq ι] [DecidableEq κ]
    {A X : Matrix ι ι ℝ} {D Y : Matrix κ κ ℝ} (B : Matrix κ ι ℝ)
    (hA : A * X = 1) (hD : D * Y = 1) :
    join A B D * merge X B Y = 1 ∧ merge X B Y * join A B D = 1 :=
  GDNTreeWYAndBlockInverse.block_lower_tri_inv A X D Y B hA (mul_eq_one_comm.mp hA)
    hD (mul_eq_one_comm.mp hD)

/-- Four solved 16-row leaves, two 32-row joins and the final 64-row join. -/
theorem three_level_exact (A X : Fin 4 → Matrix (Fin 16) (Fin 16) ℝ)
    (B E : Matrix (Fin 16) (Fin 16) ℝ)
    (F : Matrix (Fin 16 ⊕ Fin 16) (Fin 16 ⊕ Fin 16) ℝ) (h : ∀ i, A i * X i = 1) :
    let M := join (join (A 0) B (A 1)) F (join (A 2) E (A 3))
    let N := merge (merge (X 0) B (X 1)) F (merge (X 2) E (X 3))
    M * N = 1 ∧ N * M = 1 :=
  block_exact F (block_exact B (h 0) (h 1)).1 (block_exact E (h 2) (h 3)).1

/-- A computed block inverse has forward error bounded by its measured left residual. -/
theorem inverse_residual {ι : Type*} [Fintype ι] [DecidableEq ι] (M N X : Matrix ι ι ℝ)
    (h : N * M = 1) : ‖X-N‖ ≤ ‖N‖ * ‖M*X-1‖ := by
  calc
    _ = ‖N * (M*X-1)‖ := by rw [mul_sub, ← mul_assoc, h, one_mul, mul_one]
    _ ≤ _ := Matrix.linfty_opNorm_mul _ _

/-! ## C. Finite Neumann remainders and transient amplification -/

/-- The first k powers of the signed iteration matrix P = -L. -/
def partialSum {ι : Type*} [Fintype ι] [DecidableEq ι] (P : Matrix ι ι ℝ) (k : ℕ) :=
  ∑ m ∈ range k, P^m

/-- The exact tail identity also applies before imposing triangularity. -/
theorem neumann_remainder {ι : Type*} [Fintype ι] [DecidableEq ι]
    (P N : Matrix ι ι ℝ) (h : (1-P)*N = 1) (k : ℕ) :
    N - partialSum P k = P^k * N := by
  have hs : partialSum P k = (1-P^k)*N := by
    rw [← geom_sum_mul_neg P k, mul_assoc, h, mul_one, partialSum]
  rw [hs, sub_mul, one_mul]
  abel

private lemma strict_nilpotent (C : ℕ) (P : Matrix (Fin C) (Fin C) ℝ)
    (h : ∀ i j, i ≤ j → P i j = 0) : P^C = 0 := by
  have band (k : ℕ) (i j : Fin C) (hij : i.val < j.val+k) : (P^k) i j = 0 := by
    induction k generalizing i j with
    | zero =>
      have hne : i ≠ j := by intro he; subst j; omega
      simp [hne]
    | succ k ih =>
      rw [pow_succ, Matrix.mul_apply]
      apply sum_eq_zero
      intro t _
      by_cases ht : t ≤ j
      · rw [h t j ht, mul_zero]
      · rw [ih i t (by have := Fin.lt_def.mp (lt_of_not_ge ht); omega), zero_mul]
  exact Matrix.ext fun i j => band C i j (by have := i.isLt; omega)

/-- After C terms the tail vanishes for every strictly triangular C-row chunk. -/
theorem finite_termination {C k : ℕ} (P N : Matrix (Fin C) (Fin C) ℝ)
    (hl : ∀ i j, i ≤ j → P i j = 0) (h : (1-P)*N = 1) (hk : C ≤ k) :
    N = partialSum P k := by
  obtain ⟨t, rfl⟩ := Nat.exists_eq_add_of_le hk
  apply sub_eq_zero.mp
  rw [neumann_remainder P N h, pow_add, strict_nilpotent C P hl, zero_mul, zero_mul]

/-- Sustained negative couplings can amplify at least geometrically for k steps.
Each positive-depth row receives mass at least ρ from the preceding depth. -/
theorem sustained_burst {C k : ℕ} (P : Matrix (Fin C) (Fin C) ℝ)
    (hl : ∀ i j, i ≤ j → P i j = 0) (hp : ∀ i j, 0 ≤ P i j)
    (depth : Fin C → ℕ) {ρ : ℝ} (hr : 0 ≤ ρ)
    (burst : ∀ i, 0 < depth i → ρ ≤ ∑ j ∈ univ.filter (fun j => depth j + 1 = depth i), P i j)
    (i : Fin C) (hi : k ≤ depth i) (hk : k < C) :
    ρ^k ≤ ‖(1-P)⁻¹ - partialSum P k‖ := by
  have pos (t : ℕ) (j : Fin C) : 0 ≤ (P^t *ᵥ 1) j := by
    induction t generalizing j with
    | zero => simp
    | succ t ih =>
      rw [pow_succ', ← Matrix.mulVec_mulVec]
      change 0 ≤ ∑ l, P j l * (P^t *ᵥ 1) l
      exact sum_nonneg fun l _ => mul_nonneg (hp j l) (ih l)
  have paths (t : ℕ) (j : Fin C) (hj : t ≤ depth j) : ρ^t ≤ (P^t *ᵥ 1) j := by
    induction t generalizing j with
    | zero => simp
    | succ t ih =>
      rw [pow_succ, pow_succ', ← Matrix.mulVec_mulVec]
      let prev := univ.filter (fun l => depth l + 1 = depth j)
      calc
        _ ≤ ρ^t * ∑ l ∈ prev, P j l :=
          mul_le_mul_of_nonneg_left (burst j (by omega)) (pow_nonneg hr _)
        _ = ∑ l ∈ prev, P j l * ρ^t := by rw [mul_comm, sum_mul]
        _ ≤ ∑ l ∈ prev, P j l * (P^t *ᵥ 1) l := by
          apply sum_le_sum
          intro l h
          have he : depth l+1 = depth j := (mem_filter.mp h).2
          exact mul_le_mul_of_nonneg_left (ih l (by omega)) (hp j l)
        _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ prev)
          (fun l _ _ => mul_nonneg (hp j l) (pos t l))
  have full : (1-P)⁻¹ = partialSum P C := Matrix.inv_eq_right_inv (by
    simpa only [partialSum, strict_nilpotent C P hl, sub_zero] using mul_neg_geom_sum P C)
  obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le hk
  let E := (1-P)⁻¹ - partialSum P k
  have tail : E = ∑ t ∈ range (d+1), P^(k+t) := by
    dsimp only [E]
    rw [full, show partialSum P C = partialSum P (k+(d+1)) from congrArg (partialSum P) (by omega)]
    simp only [partialSum, sum_range_add, add_sub_cancel_left]
  have act := congrArg (fun M : Matrix (Fin C) (Fin C) ℝ => (M *ᵥ 1) i) tail
  simp only [Matrix.sum_mulVec, Finset.sum_apply] at act
  calc
    ρ^k ≤ (P^k *ᵥ 1) i := paths k i hi
    _ ≤ (E *ᵥ 1) i := by
      rw [act]
      simpa only [Nat.add_zero] using single_le_sum (f := fun t => (P^(k+t) *ᵥ 1) i)
        (fun t _ => pos (k+t) i) (show 0 ∈ range (d+1) by simp)
    _ ≤ ‖E‖ := by
      change ∑ j, E i j * 1 ≤ _
      simp only [mul_one]
      exact (sum_le_sum fun j _ => le_abs_self _).trans (row_le_norm E i)

/-- Constant strict lower triangle, used as the Neumann iteration matrix. -/
def triangle (C : ℕ) (a : ℝ) := sectionMat C (lower (fun _ _ => a))

private lemma triangle_norm (n : ℕ) (a : ℝ) : ‖triangle (n+1) a‖ = n * |a| := by
  have row (i : Fin (n+1)) : ∑ j, |triangle (n+1) a i j| = i.val * |a| := by
    unfold triangle sectionMat lower
    rw [Fin.sum_univ_eq_sum_range (fun j => |if j < i.val then a else 0|)]
    rw [← sum_subset (range_mono i.isLt.le) (fun k _ hk => by simp [mem_range.mpr.mt hk])]
    rw [sum_congr rfl (g := fun _ => |a|) (fun k hk => by rw [ite_eq_left (mem_range.mp hk)])]
    simp
  apply le_antisymm
  · apply norm_le_rows _ (by positivity)
    intro i
    rw [row]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast Nat.le_of_lt_succ i.isLt) (abs_nonneg _)
  · simpa only [row, Fin.val_last] using row_le_norm (triangle (n+1) a) (Fin.last n)

/-- A single negative edge of magnitude 3.76 has zero four-term error. -/
theorem isolated_burst :
    let P := triangle 2 3.76
    ‖-P‖ = 3.76 ∧ (1-P)⁻¹ = partialSum P 4 := by
  dsimp only
  constructor
  · rw [norm_neg, triangle_norm 1]; norm_num
  · have hp := strict_nilpotent 2 (triangle 2 3.76) (fun i j h => by
      simp [triangle, sectionMat, lower, show ¬ j.val < i.val from not_lt.mpr h])
    apply Matrix.inv_eq_right_inv
    have hp4 : (triangle 2 3.76)^4 = 0 := by rw [show 4 = 2+2 by decide, pow_add, hp, zero_mul]
    simpa only [partialSum, hp4, sub_zero] using mul_neg_geom_sum (triangle 2 3.76) 4

private lemma choose_prefix (i k : ℕ) : ∑ j ∈ range i, j.choose k = i.choose (k+1) := by
  induction i with
  | zero => simp
  | succ i ih => rw [sum_range_succ, ih, Nat.choose_succ_succ]; exact Nat.add_comm ..

/-- Applying a constant triangle k times to ones counts increasing paths of length k. -/
theorem constant_power_response (C : ℕ) (a : ℝ) (k : ℕ) :
    (triangle C a)^k *ᵥ 1 = fun i => (i.val.choose k : ℝ) * a^k := by
  induction k with
  | zero => simp; rfl
  | succ k ih =>
    rw [pow_succ', ← Matrix.mulVec_mulVec, ih]
    ext i
    change (∑ j : Fin C, (if j.val < i.val then a else 0) * ((j.val.choose k : ℝ) * a^k)) = _
    rw [Fin.sum_univ_eq_sum_range (fun j => (if j < i.val then a else 0) * ((j.choose k : ℝ)*a^k))]
    rw [← sum_subset (range_mono i.isLt.le) (fun j _ hj => by simp [mem_range.mpr.mt hj])]
    rw [sum_congr rfl (g := fun j => (j.choose k : ℝ)*a^(k+1)) (fun j hj => by
      rw [ite_eq_left (mem_range.mp hj), pow_succ]; ring), ← sum_mul, ← Nat.cast_sum, choose_prefix]

private lemma triangle_sign (C : ℕ) (a : ℝ) :
    1-triangle C a = 1+sectionMat C (lower (fun _ _ => -a)) := by
  rw [sub_eq_add_neg]
  congr 1
  ext i j
  by_cases h : j < i <;> simp [triangle, sectionMat, lower, h]

private lemma ones_response (n : ℕ) {a : ℝ} (ha : 0 ≤ a) (i : Fin (n+1)) :
    ((1-triangle (n+1) a)⁻¹ *ᵥ 1) i = (1+a)^i.val := by
  rw [triangle_sign, section_inverse]
  have pos (j : ℕ) : 0 ≤ entry (fun _ _ => -a) i j := by
    have hc := entry_compare (fun _ _ => -a) i j
    simp only [abs_neg, abs_of_nonneg ha] at hc
    exact (abs_nonneg _).trans hc
  change (∑ j : Fin (n+1), entry (fun _ _ => -a) i j * 1) = _
  simp only [mul_one]
  have row := constant_row (-a) i
  simp only [sectionMat, abs_of_nonneg (pos _), abs_neg, abs_of_nonneg ha, sub_neg_eq_add,
    abs_of_nonneg (show 0 ≤ 1+a by linarith)] at row
  rw [row]
  nlinarith [geom_sum_mul (1+a) i.val]

/-- Final-row action on ones gives a certified lower bound on the four-term error. -/
theorem four_term_lower (n : ℕ) {a : ℝ} (ha : 0 ≤ a) :
    let P := triangle (n+1) a
    (1+a)^n - ∑ k ∈ range 4, (n.choose k : ℝ)*a^k ≤ ‖(1-P)⁻¹ - partialSum P 4‖ := by
  intro P
  let E := (1-P)⁻¹ - partialSum P 4
  have h : (E *ᵥ 1) (Fin.last n) ≤ ‖E‖ := by
    change ∑ j, E (Fin.last n) j * 1 ≤ _
    simp only [mul_one]
    exact (sum_le_sum fun j _ => le_abs_self _).trans (row_le_norm E (Fin.last n))
  have response (k : ℕ) : (partialSum P k *ᵥ 1) (Fin.last n) =
      ∑ t ∈ range k, (n.choose t : ℝ)*a^t := by
    induction k with
    | zero => simp [partialSum]
    | succ k ih =>
      simp only [partialSum, sum_range_succ, Matrix.add_mulVec, Pi.add_apply] at ih ⊢
      rw [ih, show P^k *ᵥ 1 = _ from constant_power_response (n+1) a k]
      rfl
  simpa only [E, Matrix.sub_mulVec, Pi.sub_apply, response, P, ones_response n ha,
    Fin.val_last] using h

/-- A 64-row signed witness with entries smaller than 0.06 fits the fast-head norm scale. -/
theorem four_term_witness :
    let P := triangle 64 (3.76/63)
    ‖-P‖ = 3.76 ∧ 10.6 < ‖(1-P)⁻¹ - partialSum P 4‖ := by
  dsimp only
  constructor
  · rw [norm_neg, triangle_norm 63]; norm_num
  · apply lt_of_lt_of_le _ (four_term_lower 63 (a := 3.76/63) (by norm_num))
    norm_num [sum_range_succ, Nat.choose_eq_descFactorial_div_factorial, Nat.descFactorial]

/-! ## D. Relative solve sensitivity and conditional downstream budgets -/

/-- Subtracting the two systems isolates both sources of perturbation. -/
theorem solve_residual_identity {ι : Type*} [Fintype ι] [DecidableEq ι]
    {A N E : Matrix ι ι ℝ} {u v du dv : ι → ℝ} (hi : N*A = 1)
    (h : A *ᵥ u = v) (hp : (A+E) *ᵥ (u+du) = v+dv) :
    du = N *ᵥ (dv - E *ᵥ (u+du)) := by
  rw [Matrix.add_mulVec, Matrix.mulVec_add, h, add_assoc, add_right_inj] at hp
  rw [← hp, add_sub_cancel_right, Matrix.mulVec_mulVec, hi, Matrix.one_mulVec]

/-- Relative perturbation in the induced infinity norm for an exact and a perturbed solve. -/
theorem relative_perturbation {ι : Type*} [Fintype ι] [DecidableEq ι]
    {A N E : Matrix ι ι ℝ} {u v du dv : ι → ℝ} (hi : N*A = 1)
    (h : A *ᵥ u = v) (hp : (A+E) *ᵥ (u+du) = v+dv) (hu : 0 < ‖u‖)
    (hs : ‖N‖ * ‖E‖ < 1) :
    let κ := ‖A‖ * ‖N‖
    let eL := ‖E‖ / ‖A‖
    let ev := ‖dv‖ / ‖v‖
    ‖du‖ / ‖u‖ ≤ κ*(eL+ev)/(1-κ*eL) := by
  dsimp only
  have hv : 0 < ‖v‖ := by
    apply norm_pos_iff.mpr
    intro hz
    have hinv : N *ᵥ v = u := by rw [← h, Matrix.mulVec_mulVec, hi, Matrix.one_mulVec]
    rw [hz, Matrix.mulVec_zero] at hinv
    simp [← hinv] at hu
  have hav := Matrix.linfty_opNorm_mulVec A u
  rw [h] at hav
  have ha : 0 < ‖A‖ := by
    by_contra! hz
    linarith [mul_nonpos_of_nonpos_of_nonneg hz hu.le]
  let ev := ‖dv‖ / ‖v‖
  have hev : 0 ≤ ev := by dsimp [ev]; positivity
  have hdv : ‖dv‖ ≤ ev * (‖A‖ * ‖u‖) := by
    calc
      _ = ev * ‖v‖ := (div_mul_cancel₀ _ hv.ne').symm
      _ ≤ _ := mul_le_mul_of_nonneg_left hav hev
  have hd : ‖du‖ ≤ ‖N‖ * (ev * (‖A‖ * ‖u‖) + ‖E‖ * (‖u‖ + ‖du‖)) := by
    calc
      _ = ‖N *ᵥ (dv-E *ᵥ (u+du))‖ := congrArg norm (solve_residual_identity hi h hp)
      _ ≤ _ := (Matrix.linfty_opNorm_mulVec _ _).trans (mul_le_mul_of_nonneg_left
        ((norm_sub_le ..).trans (add_le_add hdv ((Matrix.linfty_opNorm_mulVec E _).trans
          (mul_le_mul_of_nonneg_left (norm_add_le ..) (norm_nonneg _)))) ) (norm_nonneg _))
  have cancel : ‖A‖ * ‖N‖ * (‖E‖ / ‖A‖) = ‖N‖ * ‖E‖ := by field_simp
  rw [mul_add, cancel, le_div_iff₀ (sub_pos.mpr hs), div_mul_eq_mul_div,
    div_le_iff₀ hu]
  change _ ≤ (‖N‖ * ‖E‖ + ‖A‖ * ‖N‖ * ev) * ‖u‖
  linarith only [hd]

/-- Input unit roundoffs for round-to-nearest with ten and twenty-three fraction bits. -/
theorem roundoff_ratio :
    (1 / (2:ℝ)^11) = 8192 * (1 / (2:ℝ)^24) ∧
    (260.7 : ℝ) / 2^11 < 1 := by norm_num

/-- Compose a solve error certificate with two gains in compatible relative metrics. -/
theorem compose_directional {solve gated router bound gamma c : ℝ} (hg : 0 ≤ gamma)
    (hc : 0 ≤ c) (hs : solve ≤ bound) (hn : gated ≤ gamma*solve) (hr : router ≤ c*gated) :
    router ≤ c*gamma*bound := by
  rw [mul_assoc]
  exact hr.trans (mul_le_mul_of_nonneg_left (hn.trans (mul_le_mul_of_nonneg_left hs hg)) hc)

/-- Linear router proxy for eL = u and ev = q*u, with a specified directional gain. -/
def routerProxy (κ u gamma c q : ℝ) := c*gamma*(1+q)*κ*u/(1-κ*u)

/-- Exact condition-number threshold for the composed upper-bound proxy. -/
theorem budget_threshold {κ u gamma c q b : ℝ} (hu : 0 < u)
    (hg : 0 ≤ gamma) (hc : 0 ≤ c) (hq : 0 ≤ q) (hb : 0 < b) (hs : κ*u < 1) :
    routerProxy κ u gamma c q ≤ b ↔ κ ≤ b / (u*(c*gamma*(1+q)+b)) := by
  rw [routerProxy, div_le_iff₀ (sub_pos.mpr hs), le_div_iff₀ (by positivity)]
  constructor <;> intro h <;> linarith only [h]

/-- With a coefficient-only one-roundoff budget, the formats straddle one percent. -/
theorem precision_separation {κ gamma : ℝ} (hk : 1.2 ≤ κ) (hK : κ ≤ 260.7)
    (hg : 1.09 ≤ gamma) (hG : gamma ≤ 2.04) :
    0.01 < routerProxy κ (1/2^11) gamma 203.7 0 ∧
    routerProxy κ (1/2^24) gamma 203.7 0 < 0.01 := by
  have hm : 1.09*1.2 ≤ gamma*κ := mul_le_mul hg hk (by norm_num) (by linarith)
  have hM : gamma*κ ≤ 2.04*260.7 := mul_le_mul hG hK (by linarith) (by norm_num)
  unfold routerProxy
  constructor
  · rw [lt_div_iff₀ (show 0 < 1-κ*(1/2^11) by norm_num; linarith)]
    norm_num at *
    linarith
  · rw [div_lt_iff₀ (show 0 < 1-κ*(1/2^24) by norm_num; linarith)]
    norm_num at *
    linarith

/-- At the upper rounded condition number the FP32 coefficient-only margin is under twofold.
Charging one roundoff to the right-hand side too takes the proxy above one percent. -/
theorem fp32_headroom :
    0.0064 < routerProxy 260.7 (1/2^24) 2.04 203.7 0 ∧
    routerProxy 260.7 (1/2^24) 2.04 203.7 0 < 0.0065 ∧
    0.01 < routerProxy 260.7 (1/2^24) 2.04 203.7 1 := by
  norm_num [routerProxy]

end
end MLResearch.QFNSignedKeyChunkWYAndTF32Stability
