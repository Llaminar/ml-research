/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.InnerProductSpace.ProdL2
import Mathlib.Analysis.Calculus.FDeriv.Prod
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

/-!
# Reversible shear stability for Chord v2

The state has two streams. We explicitly use their Euclidean direct sum for error
estimates. Transition i goes from boundary i to i+1. Rounding radii, derivative
bounds on the replay tube and the modular flat correlation inequality are inputs.
-/

noncomputable section

namespace MLResearch.ATGReversibleShearStability

open Finset Filter
open scoped RealInnerProductSpace

section Dynamics

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Left additive reversible shear updating the first stream from the second. -/
def shearL (α : ℝ) (F : E → E) (x : E × E) : E × E := (x.1 + α • F x.2, x.2)
/-- Right additive reversible shear updating the second stream from the first. -/
def shearR (α : ℝ) (G : E → E) (x : E × E) : E × E := (x.1, x.2 + α • G x.1)

/-- One forward two-stream reversible coupling layer `shearR α G ∘ shearL α F`. -/
def revLayer (α : ℝ) (F G : E → E) := shearR α G ∘ shearL α F
/-- Exact inverse of one two-stream reversible coupling layer. -/
def revLayerInv (α : ℝ) (F G : E → E) := shearL (-α) F ∘ shearR (-α) G

theorem shear_inverses (α : ℝ) (F : E → E) :
    shearL (-α) F ∘ shearL α F = id ∧ shearL α F ∘ shearL (-α) F = id ∧
    shearR (-α) F ∘ shearR α F = id ∧ shearR α F ∘ shearR (-α) F = id := by
  refine ⟨?_, ?_, ?_, ?_⟩
  all_goals funext x; simp [shearL, shearR, neg_smul, add_assoc]

theorem layer_inverses (α : ℝ) (F G : E → E) :
    revLayerInv α F G ∘ revLayer α F G = id ∧
    revLayer α F G ∘ revLayerInv α F G = id := by
  constructor
  · rw [revLayer, revLayerInv, Function.comp_assoc, ← Function.comp_assoc (shearR (-α) G),
      (shear_inverses α G).2.2.1, Function.id_comp, (shear_inverses α F).1]
  · rw [revLayer, revLayerInv, Function.comp_assoc, ← Function.comp_assoc (shearL α F),
      (shear_inverses α F).2.1, Function.id_comp, (shear_inverses α G).2.2.2]

/-- Forward composition of the first `n` layers `f 0, …, f (n - 1)`. -/
def stack {X : Type*} (f : ℕ → X → X) : ℕ → X → X
  | 0 => id
  | n + 1 => f n ∘ stack f n

/-- Reverse composition of the first `n` inverse layers `g (n - 1), …, g 0`. -/
def unstack {X : Type*} (g : ℕ → X → X) : ℕ → X → X
  | 0 => id
  | n + 1 => unstack g n ∘ g n

theorem stack_inversion (α : ℕ → ℝ) (F G : ℕ → E → E) (L : ℕ) :
    let f := fun i => revLayer (α i) (F i) (G i)
    let g := fun i => revLayerInv (α i) (F i) (G i)
    unstack g L ∘ stack f L = id ∧ stack f L ∘ unstack g L = id := by
  intro f g
  induction L with
  | zero => exact ⟨rfl, rfl⟩
  | succ n ih =>
    have h : g n ∘ f n = id ∧ f n ∘ g n = id := layer_inverses ..
    constructor
    · rw [stack, unstack, Function.comp_assoc, ← Function.comp_assoc (g n), h.1,
        Function.id_comp, ih.1]
    · rw [stack, unstack, Function.comp_assoc, ← Function.comp_assoc (stack f n),
        ih.2, Function.id_comp, h.2]

/-- The differential uses the post-left-shear point for the second branch. -/
theorem layer_differential (α : ℝ) (F G : E → E) (x : E × E) (A B : E →L[ℝ] E)
    (hF : HasFDerivAt F A x.2) (hG : HasFDerivAt G B (shearL α F x).1) (z : E × E) :
    fderiv ℝ (revLayer α F G) x z = revLayer α A B z := by
  have hl := (hasFDerivAt_fst.add ((hF.comp x hasFDerivAt_snd).const_smul α)).prodMk
    hasFDerivAt_snd
  have hr := hasFDerivAt_fst.prodMk (hasFDerivAt_snd.add
    ((hG.comp (shearL α F x) hasFDerivAt_fst).const_smul α))
  exact DFunLike.congr_fun (hr.comp x hl).fderiv z

end Dynamics

/-- The pairing on the direct sum, written out to avoid any choice of product norm. -/
theorem adjoint_coupling {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [CompleteSpace E] (α : ℝ) (A B : E →L[ℝ] E) (p' q' : E) (z : E × E) :
    let w := revLayer α A B z
    let p := p' + α • B.adjoint q'
    let q := q' + α • A.adjoint p
    ⟪p', w.1⟫ + ⟪q', w.2⟫ = ⟪p, z.1⟫ + ⟪q, z.2⟫ := by
  simp only [revLayer, Function.comp_apply, shearL, shearR, inner_add_left, inner_add_right,
    real_inner_smul_left, real_inner_smul_right, ContinuousLinearMap.adjoint_inner_left,
    map_add, map_smul]
  ring

section Jacobians

variable {ι : Type*} [DecidableEq ι]

/-- Upper block-unitriangular shear Jacobian matrix. -/
def upper (α : ℝ) (A : Matrix ι ι ℝ) := Matrix.fromBlocks (1 : Matrix ι ι ℝ) (α • A) 0
  (1 : Matrix ι ι ℝ)
/-- Lower block-unitriangular shear Jacobian matrix. -/
def lower (α : ℝ) (A : Matrix ι ι ℝ) := Matrix.fromBlocks (1 : Matrix ι ι ℝ) 0 (α • A)
  (1 : Matrix ι ι ℝ)

theorem volume_preservation [Fintype ι] (α : ℝ) (A B : Matrix ι ι ℝ) :
    (upper α A).det = 1 ∧ (lower α B).det = 1 ∧ (lower α B * upper α A).det = 1 := by
  simp [upper, lower, Matrix.det_mul]

theorem jacobian_inverses [Fintype ι] (α : ℝ) (A B : Matrix ι ι ℝ) :
    (upper α A)⁻¹ = upper (-α) A ∧ (lower α B)⁻¹ = lower (-α) B := by
  constructor
  · apply Matrix.inv_eq_left_inv
    simp [upper, Matrix.fromBlocks_multiply, Matrix.fromBlocks_one]
  · apply Matrix.inv_eq_left_inv
    simp [lower, Matrix.fromBlocks_multiply, Matrix.fromBlocks_one]

end Jacobians

section Growth

variable {E : Type*} [NormedAddCommGroup E]

/-- Joint `L2` product-stream discrepancy `‖(x - y)‖₂`. -/
def err (x y : E × E) : ℝ := ‖WithLp.toLp 2 (x - y)‖

private theorem err_swap (x y : E × E) : err x.swap y.swap = err x y := by
  simp [err, WithLp.prod_norm_eq_of_L2, add_comm]

variable [NormedSpace ℝ E]

/-- The same bound holds for the two signs of the step and either stream. -/
theorem shear_lipschitz (α K : ℝ) (F : E → E) (hK : 0 ≤ K)
    (hF : ∀ v w, ‖F v - F w‖ ≤ K * ‖v - w‖) (x y : E × E) :
    ∀ β : ℝ, |β| = |α| →
      err (shearL β F x) (shearL β F y) ≤ (1 + |α| * K) * err x y ∧
      err (shearR β F x) (shearR β F y) ≤ (1 + |α| * K) * err x y := by
  intro β hβ
  have left (u v : E × E) :
      err (shearL β F u) (shearL β F v) ≤ (1 + |α| * K) * err u v := by
    have he : shearL β F u - shearL β F v = u - v + (β • (F u.2 - F v.2), 0) := by
      ext <;> simp [shearL, smul_sub]
      abel
    have hv : ‖u.2 - v.2‖ ≤ err u v := WithLp.norm_snd_le E (WithLp.toLp 2 (u - v))
    rw [err, he, WithLp.toLp_add]
    apply (norm_add_le _ _).trans
    rw [WithLp.norm_toLp_fst, norm_smul, Real.norm_eq_abs, hβ, add_mul, one_mul, mul_assoc]
    exact add_le_add le_rfl (mul_le_mul_of_nonneg_left
      ((hF _ _).trans (mul_le_mul_of_nonneg_left hv hK)) (abs_nonneg _))
  refine ⟨left x y, ?_⟩
  rw [← err_swap (shearR ..), ← err_swap x y]
  exact left x.swap y.swap

end Growth

/-- Forward composition and replay in opposite orders with the same product. -/
theorem stack_lipschitz {X : Type*} (D : X → X → ℝ) (f g : ℕ → X → X)
    (a : ℕ → ℝ) (n : ℕ) (ha : ∀ i < n, 0 ≤ a i)
    (h : ∀ i < n, ∀ x y, D (f i x) (f i y) ≤ a i * D x y ∧
      D (g i x) (g i y) ≤ a i * D x y) (x y : X) :
    D (stack f n x) (stack f n y) ≤ (∏ i ∈ range n, a i) * D x y ∧
    D (unstack g n x) (unstack g n y) ≤ (∏ i ∈ range n, a i) * D x y := by
  induction n generalizing x y with
  | zero => simp [stack, unstack]
  | succ n ih =>
    specialize ih (fun i hi => ha i (by omega)) (fun i hi => h i (by omega))
    rw [prod_range_succ]
    constructor
    · refine ((h n (by omega) _ _).1.trans ?_)
      rw [mul_comm _ (a n), mul_assoc]
      exact mul_le_mul_of_nonneg_left (ih x y).1 (ha n (by omega))
    · refine ((ih (g n x) (g n y)).2.trans ?_)
      rw [mul_assoc]
      exact mul_le_mul_of_nonneg_left (h n (by omega) x y).2
        (prod_nonneg fun i hi => ha i (by simp at hi; omega))

theorem growth_exp (s : ℕ → ℝ) (n : ℕ) (hs : ∀ i < n, 0 ≤ s i) :
    ∏ i ∈ range n, (1 + s i) ≤ Real.exp (∑ i ∈ range n, s i) := by
  rw [Real.exp_sum]
  exact prod_le_prod₀ (fun i hi => by have := hs i (mem_range.mp hi); positivity)
    fun i _ => by simpa [add_comm] using Real.add_one_le_exp (s i)

private theorem growth_cap (s : ℕ → ℝ) (n : ℕ) (k : ℝ)
    (hs : ∀ i < n, 0 ≤ s i ∧ s i ≤ k) :
    ∏ i ∈ range n, (1 + s i) ≤ Real.exp (n * k) := by
  apply (growth_exp s n fun i hi => (hs i hi).1).trans
  apply Real.exp_le_exp.mpr
  simpa using sum_le_sum (s := range n) (fun i hi => (hs i (mem_range.mp hi)).2)

theorem depth_conditioning (L : ℕ) (hL : 0 < L) (η : ℝ) (s : ℕ → ℝ)
    (hs : ∀ i < 2 * L, 0 ≤ s i ∧ s i ≤ η / L) :
    let A := ∏ i ∈ range (2 * L), (1 + s i)
    A ≤ Real.exp (2 * η) ∧ A ^ 2 ≤ Real.exp (4 * η) := by
  intro A
  have h : A ≤ Real.exp (2 * η) := by
    convert growth_cap s _ _ hs using 2
    push_cast
    field_simp
  refine ⟨h, ?_⟩
  have hA : 0 ≤ A := prod_nonneg fun i hi => by have := (hs i (mem_range.mp hi)).1; positivity
  calc
    A ^ 2 ≤ Real.exp (2 * η) ^ 2 := pow_le_pow_left₀ hA h 2
    _ = Real.exp (4 * η) := by rw [sq, ← Real.exp_add]; ring_nf

/-- Bernoulli's lower bound already diverges at inverse square root scaling. -/
theorem sqrt_scaling_unbounded (c : ℝ) (hc : 0 < c) :
    Tendsto (fun L : ℕ => (1 + c / √(L : ℝ)) ^ (2 * L)) atTop atTop := by
  have ht : Tendsto (fun L : ℕ => (2 * c) * √(L : ℝ)) atTop atTop :=
    (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop).const_mul_atTop (by positivity)
  refine tendsto_atTop_mono' atTop ?_ ht
  filter_upwards [eventually_gt_atTop 0] with L hL
  apply le_trans _ (one_add_mul_le_pow (a := c / √(L : ℝ)) (by
    exact le_trans (by norm_num) (by positivity : 0 ≤ c / √(L : ℝ))) (2 * L))
  push_cast
  have he : 2 * (L : ℝ) * (c / √(L : ℝ)) = 2 * c * √(L : ℝ) := by
    field_simp
    rw [Real.sq_sqrt (by positivity)]
  rw [he]
  exact le_add_of_nonneg_left zero_le_one

section Rounding

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Updated stream first. Swap the streams before and after for a right shear. -/
def rounded (α : ℝ) (F : E → E) (d : E) (x : E × E) : E × E :=
  (x.1 + α • F x.2 + d, x.2)

/-- Forward residuals survive once, without a Lipschitz multiplier. -/
theorem reverse_step (α K : ℝ) (F : E → E) (hK : 0 ≤ K)
    (hF : ∀ v w, ‖F v - F w‖ ≤ K * ‖v - w‖) (x y : E × E) (dPlus dMinus : E)
    {rPlus rMinus : ℝ} (hPlus : ‖dPlus‖ ≤ rPlus) (hMinus : ‖dMinus‖ ≤ rMinus) :
    err (rounded (-α) F dMinus y) x ≤
      (1 + |α| * K) * err y (rounded α F dPlus x) + rPlus + rMinus := by
  have he : rounded (-α) F dMinus y - x =
      shearL (-α) F y - shearL (-α) F (rounded α F dPlus x) + (dPlus + dMinus, 0) := by
    ext <;> simp [rounded, shearL, neg_smul]
    abel
  rw [err, he, WithLp.toLp_add, add_assoc]
  apply (norm_add_le _ _).trans
  rw [WithLp.norm_toLp_fst]
  exact add_le_add (shear_lipschitz α K F hK hF y (rounded α F dPlus x) _ (abs_neg α)).1
    ((norm_add_le _ _).trans (add_le_add hPlus hMinus))

/-- Per-stream version with a common forward and reverse radius. -/
theorem updated_stream (L : ℕ) (K r : ℝ) (F : E → E)
    (hF : ∀ v w, ‖F v - F w‖ ≤ K * ‖v - w‖) (x y : E × E) (dPlus dMinus : E)
    (hPlus : ‖dPlus‖ ≤ r) (hMinus : ‖dMinus‖ ≤ r) :
    ‖(rounded (-(1 / L : ℝ)) F dMinus y).1 - x.1‖ ≤
      ‖y.1 - (rounded (1 / L) F dPlus x).1‖ + K / L * ‖y.2 - x.2‖ + 2 * r := by
  have he : (rounded (-(1 / L : ℝ)) F dMinus y).1 - x.1 =
      (y.1 - (rounded (1 / L) F dPlus x).1) + (1 / L : ℝ) • (F x.2 - F y.2) + (dPlus + dMinus) := by
    simp only [rounded, neg_smul, smul_sub]
    abel
  rw [he, two_mul]
  apply (norm_add_le ..).trans
  refine add_le_add ((norm_add_le ..).trans (add_le_add le_rfl ?_))
    ((norm_add_le ..).trans (add_le_add hPlus hMinus))
  rw [norm_smul, Real.norm_of_nonneg (by positivity), norm_sub_rev (F x.2)]
  apply (mul_le_mul_of_nonneg_left (hF y.2 x.2) (by positivity : (0 : ℝ) ≤ 1 / L)).trans_eq
  ring

/-- First undo G on the right, then use the recovered right stream to undo F. -/
def streamStep (L : ℕ) (kf kg rf rg : ℝ) (b : ℝ × ℝ) : ℝ × ℝ :=
  let v := b.2 + kg / L * b.1 + 2 * rg
  (b.1 + kf / L * v + 2 * rf, v)

omit [NormedSpace ℝ E] in
theorem component_envelope (L : ℕ) (x y : ℕ → E × E) (b : ℕ → ℝ × ℝ)
    (kf kg rf rg : ℕ → ℝ) (hend : y L = x L) (hb : b L = (0, 0))
    (hk : ∀ i < L, 0 ≤ kf i ∧ 0 ≤ kg i)
    (recB : ∀ i < L, b i = streamStep L (kf i) (kg i) (rf i) (rg i) (b (i+1)))
    (right : ∀ i < L, ‖(y i).2 - (x i).2‖ ≤ ‖(y (i+1)).2 - (x (i+1)).2‖ +
      kg i / L * ‖(y (i+1)).1 - (x (i+1)).1‖ + 2 * rg i)
    (left : ∀ i < L, ‖(y i).1 - (x i).1‖ ≤ ‖(y (i+1)).1 - (x (i+1)).1‖ +
      kf i / L * ‖(y i).2 - (x i).2‖ + 2 * rf i) (j : ℕ) (hj : j ≤ L) :
    err (y j) (x j) ≤ √((b j).1 ^ 2 + (b j).2 ^ 2) := by
  have aux (i : ℕ) (hi : i ≤ L) :
      ‖(y i).1 - (x i).1‖ ≤ (b i).1 ∧ ‖(y i).2 - (x i).2‖ ≤ (b i).2 := by
    induction hi using Nat.decreasingInduction with
    | self => simp [hend, hb]
    | of_succ i hi ih =>
      obtain ⟨hf, hg⟩ := hk i hi
      rw [recB i hi]
      have hv := (right i hi).trans (add_le_add_left
        (add_le_add ih.2 (mul_le_mul_of_nonneg_left ih.1
          (by positivity : 0 ≤ kg i / L))) _)
      exact ⟨(left i hi).trans (add_le_add_left
        (add_le_add ih.1 (mul_le_mul_of_nonneg_left hv (by positivity : 0 ≤ kf i / L))) _), hv⟩
  rw [err, WithLp.prod_norm_eq_of_L2]
  exact Real.sqrt_le_sqrt (add_le_add
    (pow_le_pow_left₀ (norm_nonneg _) (aux j hj).1 2)
    (pow_le_pow_left₀ (norm_nonneg _) (aux j hj).2 2))

end Rounding

/-- Equation (4), indexed from zero. The multiplier of r i excludes shear i. -/
theorem reverse_error_sum (a r e : ℕ → ℝ) (n : ℕ) (ha : ∀ i < n, 0 ≤ a i)
    (step : ∀ i < n, e i ≤ a i * e (i+1) + r i) :
    e 0 ≤ (∏ j ∈ range n, a j) * e n + ∑ i ∈ range n, r i * ∏ j ∈ range i, a j := by
  induction n generalizing a r e with
  | zero => simp
  | succ n ih =>
    have tail := ih (fun i => a (i+1)) (fun i => r (i+1)) (fun i => e (i+1))
      (fun i hi => ha _ (by omega)) (fun i hi => step _ (by omega))
    apply (step 0 (by omega)).trans
    apply (add_le_add_left (mul_le_mul_of_nonneg_left tail (ha 0 (by omega))) (r 0)).trans_eq
    rw [prod_range_succ', sum_range_succ', prod_range_zero, mul_add, mul_sum]
    simp_rw [prod_range_succ']
    simp only [mul_one]
    ring_nf

/-- A common additive radius on a segment whose endpoint has been restored. -/
theorem reverse_uniform (a e : ℕ → ℝ) (n : ℕ) (R : ℝ) (hR : 0 ≤ R)
    (ha : ∀ i < n, 1 ≤ a i) (hend : e n = 0)
    (step : ∀ i < n, e i ≤ a i * e (i+1) + R) :
    e 0 ≤ n * R * ∏ i ∈ range n, a i := by
  have hp (i : ℕ) (hi : i < n) : 0 ≤ a i := le_trans zero_le_one (ha i hi)
  apply (reverse_error_sum a (fun _ => R) e n hp step).trans
  rw [hend, mul_zero, zero_add, mul_assoc]
  have h (i : ℕ) (hi : i ∈ range n) :
      R * (∏ j ∈ range i, a j) ≤ R * ∏ j ∈ range n, a j := by
    have his := range_mono (mem_range.mp hi).le
    exact mul_le_mul_of_nonneg_left (prod_le_prod_of_subset_of_one_le₀ his
      (fun j hj => hp j (mem_range.mp (his hj))) (fun j hj _ => ha j (mem_range.mp hj))) hR
  simpa using sum_le_sum h

/-- At most K layers to the next anchor. The step scale still uses the full depth L. -/
theorem segment_error (L K n : ℕ) (hn : n ≤ 2 * K) (η r : ℝ) (hη : 0 ≤ η) (hr : 0 ≤ r)
    (s e : ℕ → ℝ) (hs : ∀ i < n, 0 ≤ s i ∧ s i ≤ η / L) (hend : e n = 0)
    (step : ∀ i < n, e i ≤ (1 + s i) * e (i+1) + r + r) :
    e 0 ≤ 4 * K * r * Real.exp (2 * η * K / L) := by
  have h := reverse_uniform (fun i => 1 + s i) e n (2 * r) (by positivity)
    (fun i hi => le_add_of_nonneg_right (hs i hi).1) hend
    (fun i hi => by rw [two_mul, ← add_assoc]; exact step i hi)
  have hn' : (n : ℝ) ≤ 2 * K := by exact_mod_cast hn
  apply h.trans
  have hg := (growth_cap s n (η / L) hs).trans (Real.exp_le_exp.mpr
    (mul_le_mul_of_nonneg_right hn' (by positivity : 0 ≤ η / L)))
  apply (mul_le_mul (mul_le_mul_of_nonneg_right hn' (by positivity : 0 ≤ 2 * r)) hg
    (prod_nonneg fun i hi => by have := (hs i (mem_range.mp hi)).1; positivity)
    (by positivity)).trans_eq
  ring_nf

theorem uniform_inversion (L : ℕ) (η r : ℝ) (hL : 0 < L) (hη : 0 ≤ η) (hr : 0 ≤ r)
    (s e : ℕ → ℝ) (hs : ∀ i < 2 * L, 0 ≤ s i ∧ s i ≤ η / L) (hend : e (2*L) = 0)
    (step : ∀ i < 2 * L, e i ≤ (1 + s i) * e (i+1) + r + r) :
    e 0 ≤ 4 * L * r * Real.exp (2 * η) := by
  simpa [mul_div_cancel_right₀ _ (by positivity : (L : ℝ) ≠ 0)] using
    segment_error L L (2*L) le_rfl η r hη hr s e hs hend step

/-- Endpoints include the input and the final buffer, with no duplicates. -/
def anchors (L K : ℕ) := insert L ((range (L / K + 1)).image (K * ·))

theorem anchor_storage (L K : ℕ) (hK : 0 < K) :
    (anchors L K).card = L / K + 1 + (if K ∣ L then 0 else 1) ∧
    (anchors (K * K) K).card = K + 1 := by
  have count (m : ℕ) :
      (anchors m K).card = m / K + 1 + (if K ∣ m then 0 else 1) := by
    have hi := card_image_of_injective (range (m / K + 1))
      (show Function.Injective (K * ·) from fun _ _ h => Nat.eq_of_mul_eq_mul_left hK h)
    rw [card_range] at hi
    unfold anchors
    split
    next h =>
      obtain ⟨q, rfl⟩ := h
      rw [insert_eq_of_mem (mem_image.mpr ⟨q, by simp [Nat.mul_div_cancel_left q hK], rfl⟩),
        hi, add_zero]
    next h =>
      rw [card_insert_of_notMem, hi]
      intro hm
      obtain ⟨q, _, he⟩ := mem_image.mp hm
      exact h ⟨q, he.symm⟩
  exact ⟨count L, by simp [count, Nat.mul_div_cancel_left K hK]⟩

/-- Replay y t starts at the stored state x (2*t). Only steps inside the
segment immediately preceding t need a local rounding bound. -/
theorem anchor_reset {E : Type*} [NormedAddCommGroup E] (L K : ℕ) (hK : 0 < K)
    (η r : ℝ) (hη : 0 ≤ η) (hr : 0 ≤ r) (s : ℕ → ℝ) (x : ℕ → E × E) (y : ℕ → ℕ → E × E)
    (hs : ∀ i < 2*L, 0 ≤ s i ∧ s i ≤ η / L)
    (load : ∀ t ∈ anchors L K, y t (2*t) = x (2*t))
    (step : ∀ t ∈ anchors L K, ∀ i < 2*t, (∀ u ∈ anchors L K, u < t → 2*u ≤ i) →
      err (y t i) (x i) ≤ (1 + s i) * err (y t (i+1)) (x (i+1)) + r + r) :
    (∀ t ∈ anchors L K, err (y t (2*t)) (x (2*t)) = 0) ∧
    ∀ b ≤ L, ∃ t ∈ anchors L K, b ≤ t ∧ t ≤ b + K ∧
      err (y t (2*b)) (x (2*b)) ≤ 4 * K * r * Real.exp (2 * η * K / L) := by
  have reset (t : ℕ) (ht : t ∈ anchors L K) : err (y t (2*t)) (x (2*t)) = 0 := by
    simp [err, load t ht]
  refine ⟨reset, ?_⟩
  intro b hb
  let t := min L (K * (b / K + 1))
  have ht : t ∈ anchors L K := by
    unfold t anchors
    rcases le_total L (K * (b / K + 1)) with h | h
    · rw [min_eq_left h]
      exact mem_insert_self ..
    · rw [min_eq_right h]
      exact mem_insert_of_mem (mem_image.mpr ⟨b / K + 1, mem_range.mpr
        (Nat.lt_succ_of_le ((Nat.le_div_iff_mul_le hK).mpr (by rwa [mul_comm]))), rfl⟩)
  have h₁ : b ≤ t := le_min hb (by
    rw [Nat.mul_add, Nat.mul_one]
    have := Nat.div_add_mod b K
    have := Nat.mod_lt b hK
    omega)
  have h₂ : t ≤ b + K := (min_le_right ..).trans (by
    rw [Nat.mul_add, Nat.mul_one]
    exact Nat.add_le_add_right (Nat.mul_div_le b K) K)
  have h₃ : t ≤ L := min_le_left ..
  refine ⟨t, ht, h₁, h₂, ?_⟩
  apply segment_error L K (2*t - 2*b) (by omega) η r hη hr (fun i => s (2*b+i))
    (fun i => err (y t (2*b+i)) (x (2*b+i))) (fun i hi => hs _ (by omega))
  · simpa [Nat.add_sub_of_le (show 2*b ≤ 2*t by omega)] using reset t ht
  · intro i hi
    apply step t ht (2*b+i) (by omega)
    intro u hu hut
    rcases mem_insert.mp hu with rfl | hu
    · omega
    obtain ⟨q, _, rfl⟩ := mem_image.mp hu
    have hq : q ≤ b / K := by
      by_contra! h
      exact hut.not_ge ((min_le_right ..).trans (Nat.mul_le_mul_left K h))
    have hqb := (Nat.mul_le_mul_left K hq).trans (Nat.mul_div_le b K)
    omega

section Scan

variable {n : ℕ}

/-- Causal index shift `t ↦ t - k` clamped in `Fin n`. -/
def lag (t : Fin n) (k : ℕ) : Fin n := ⟨t.val - k, lt_of_le_of_lt (Nat.sub_le ..) t.isLt⟩

/-- Causal `k`-step right-shift operator on `ℝ^n`. -/
def delay (k : ℕ) (v : EuclideanSpace ℝ (Fin n)) : EuclideanSpace ℝ (Fin n) :=
  WithLp.toLp 2 fun t => if k ≤ t.val then v (lag t k) else 0

theorem delay_contraction (k : ℕ) (v : EuclideanSpace ℝ (Fin n)) : ‖delay k v‖ ≤ ‖v‖ := by
  apply le_of_sq_le_sq _ (norm_nonneg _)
  rw [EuclideanSpace.real_norm_sq_eq, EuclideanSpace.real_norm_sq_eq]
  rw [← sum_filter_of_ne (p := fun t : Fin n => k ≤ t.val)
    (fun t _ ht => by by_contra h; simp [delay, h] at ht)]
  apply sum_le_sum_of_injOn (fun t => lag t k) _ (subset_univ _) _ (fun _ _ _ => sq_nonneg _)
  · intro i hi j hj he
    have hi' := (mem_filter.mp hi).2
    have hj' := (mem_filter.mp hj).2
    have he' : i.val - k = j.val - k := congrArg Fin.val he
    exact Fin.ext (by omega)
  · intro i hi
    simp [delay, (mem_filter.mp hi).2]

/-- First-order causal exponential scan with input gain `gain` and decay `ρ`. -/
def scan (gain ρ : ℝ) (v : EuclideanSpace ℝ (Fin n)) :=
  ∑ k ∈ range n, (gain * ρ ^ k) • delay k v

theorem scan_formula (gain ρ : ℝ) (v : EuclideanSpace ℝ (Fin n)) (t : Fin n) :
    scan gain ρ v t = ∑ k ∈ range (t.val + 1), gain * ρ ^ k * v (lag t k) := by
  unfold scan
  rw [WithLp.ofLp_sum, Finset.sum_apply]
  rw [← sum_subset (range_mono t.isLt) (fun k _ hk => by
    have h : ¬k ≤ t.val := by simp at hk; omega
    simp [delay, h])]
  exact sum_congr rfl fun k hk => by
    have h : k ≤ t.val := Nat.lt_succ_iff.mp (mem_range.mp hk)
    simp [delay, h]

theorem scan_norm (gain ρ : ℝ) (hρ : |ρ| < 1) (v : EuclideanSpace ℝ (Fin n)) :
    ‖scan gain ρ v‖ ≤ |gain| / (1 - |ρ|) * ‖v‖ := by
  have hg : ∑ k ∈ range n, |ρ| ^ k ≤ 1 / (1 - |ρ|) := by
    rw [le_div_iff₀ (sub_pos.mpr hρ), geom_sum_mul_of_le_one hρ.le]
    exact sub_le_self _ (by positivity)
  calc
    _ ≤ ∑ k ∈ range n, ‖(gain * ρ ^ k) • delay k v‖ := norm_sum_le ..
    _ ≤ ∑ k ∈ range n, |gain| * |ρ| ^ k * ‖v‖ := by
      apply sum_le_sum
      intro k _
      rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_pow]
      exact mul_le_mul_of_nonneg_left (delay_contraction k v) (by positivity)
    _ ≤ _ := by
      rw [← sum_mul, ← mul_sum]
      apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
      simpa [div_eq_mul_inv] using mul_le_mul_of_nonneg_left hg (abs_nonneg gain)

end Scan

section Gather

variable {T I : Type*}

/-- Sum of squared gather gate weights targeting source index `i`. -/
def routeWeight (hit : Finset T) (π : T → I) (g : T → ℝ) (i : I) : ℝ := by
  classical
  exact ∑ t ∈ hit with π t = i, g t ^ 2

/-- Number of routed hits targeting source index `i` (source fan-out). -/
def hitsAt (hit : Finset T) (π : T → I) (i : I) : ℕ := by
  classical
  exact (hit.filter fun t => π t = i).card

variable [Fintype I]

theorem gather_energy (hit : Finset T) (π : T → I) (g : T → ℝ) (v : I → ℝ) :
    ∑ t ∈ hit, (g t * v (π t)) ^ 2 = ∑ i, routeWeight hit π g i * v i ^ 2 := by
  classical
  rw [← sum_fiberwise hit π]
  apply sum_congr rfl
  intro i _
  rw [routeWeight, sum_mul]
  exact sum_congr rfl fun t ht => by rw [(mem_filter.mp ht).2, mul_pow]

variable [Nonempty I]

/-- The optimal squared norm and a unit input attaining it, including empty hit sets. -/
theorem gather_optimum (hit : Finset T) (π : T → I) (g : T → ℝ) :
    let W := univ.sup' univ_nonempty (routeWeight hit π g)
    (∀ v : I → ℝ, ∑ t ∈ hit, (g t * v (π t)) ^ 2 ≤ W * ∑ i, v i ^ 2) ∧
    ∃ j : I, ∃ v : I → ℝ, v j = 1 ∧ (∀ i, i ≠ j → v i = 0) ∧
      (∑ i, v i ^ 2) = 1 ∧ ∑ t ∈ hit, (g t * v (π t)) ^ 2 = W := by
  classical
  intro W
  constructor
  · intro v
    rw [gather_energy, mul_sum]
    exact sum_le_sum fun i hi => mul_le_mul_of_nonneg_right (le_sup' _ hi) (sq_nonneg _)
  · obtain ⟨j, _, hj⟩ := exists_mem_eq_sup' univ_nonempty (routeWeight hit π g)
    refine ⟨j, fun i => if i = j then 1 else 0, by simp, fun i hi => by simp [hi], ?_⟩
    rw [gather_energy hit π g (fun i => if i = j then (1 : ℝ) else 0)]
    simp [W, hj, ite_pow]

theorem gather_fanout (hit : Finset T) (π : T → I) (g : T → ℝ) (m : ℝ)
    (hg : ∀ t ∈ hit, 0 ≤ g t ∧ g t ≤ m) (v : I → ℝ) :
    let W := univ.sup' univ_nonempty (routeWeight hit π g)
    let f := univ.sup' univ_nonempty (hitsAt hit π)
    W * (∑ i, v i ^ 2) ≤ m ^ 2 * f * ∑ i, v i ^ 2 := by
  classical
  intro W f
  apply mul_le_mul_of_nonneg_right _ (sum_nonneg fun i _ => sq_nonneg (v i))
  apply sup'_le
  intro i hi
  let s := hit.filter fun t => π t = i
  have hs : s.card ≤ f := le_sup' (hitsAt hit π) hi
  calc
    _ ≤ ∑ _t ∈ s, m ^ 2 := sum_le_sum fun t ht => by
      obtain ⟨h₁, h₂⟩ := hg t (mem_filter.mp ht).1
      exact pow_le_pow_left₀ h₁ h₂ 2
    _ ≤ _ := by
      rw [sum_const, nsmul_eq_mul, mul_comm]
      exact mul_le_mul_of_nonneg_left (by exact_mod_cast hs) (sq_nonneg _)

end Gather

/-- Schur's test for a rectangular real matrix. R and C may be the exact maximum
absolute row and column sums, or any certified upper bounds. -/
theorem schur_bound {I J : Type*} [Fintype I] [Fintype J] (A : Matrix I J ℝ)
    (R C : ℝ) (hR : 0 ≤ R) (hC : 0 ≤ C) (rows : ∀ i, ∑ j, |A i j| ≤ R)
    (cols : ∀ j, ∑ i, |A i j| ≤ C) (v : EuclideanSpace ℝ J) :
    ‖(WithLp.toLp 2 (A.mulVec v) : EuclideanSpace ℝ I)‖ ≤ √(R * C) * ‖v‖ := by
  have row (i : I) : (∑ j, A i j * v j) ^ 2 ≤ R * ∑ j, |A i j| * v j ^ 2 := by
    apply le_trans _ (mul_le_mul_of_nonneg_right (rows i)
      (show 0 ≤ ∑ j, |A i j| * v j ^ 2 from sum_nonneg fun j _ => by positivity))
    apply sum_sq_le_sum_mul_sum_of_sq_le_mul _ (fun j _ => abs_nonneg _) (fun j _ => by positivity)
    intro j _
    rw [mul_pow, ← mul_assoc, ← sq, sq_abs]
  apply le_of_sq_le_sq _ (by positivity)
  rw [mul_pow, Real.sq_sqrt (by positivity), EuclideanSpace.real_norm_sq_eq,
    EuclideanSpace.real_norm_sq_eq]
  apply (sum_le_sum (s := univ) (fun i _ => row i)).trans
  rw [← mul_sum, sum_comm, mul_assoc]
  apply mul_le_mul_of_nonneg_left _ hR
  rw [mul_sum]
  apply sum_le_sum
  intro j _
  rw [← sum_mul]
  exact mul_le_mul_of_nonneg_right (cols j) (sq_nonneg _)

/-- Gain from boundary n back to boundary i. -/
def suffixGain (a : ℕ → ℝ) (n i : ℕ) := ∏ j ∈ range (n - i), a (i + j)

private theorem suffix_step (a : ℕ → ℝ) {n i : ℕ} (hi : i < n) :
    suffixGain a n i = a i * suffixGain a n (i+1) := by
  unfold suffixGain
  rw [show n - i = n - (i+1) + 1 by omega, prod_range_succ', mul_comm]
  simp only [Nat.add_zero, Nat.add_assoc, Nat.add_comm 1]

private theorem suffix_le (a : ℕ → ℝ) {n i : ℕ} (hi : i ≤ n)
    (ha : ∀ j < n, 1 ≤ a j) : suffixGain a n i ≤ ∏ j ∈ range n, a j := by
  have h : 1 ≤ ∏ j ∈ range i, a j := one_le_prod₀ fun j hj =>
    ha j ((mem_range.mp hj).trans_le hi)
  have hn : 0 ≤ suffixGain a n i := prod_nonneg fun j hj => by
    have := mem_range.mp hj
    exact zero_le_one.trans (ha _ (by omega))
  exact (le_mul_of_one_le_left hn h).trans_eq (by
    unfold suffixGain
    rw [← prod_range_add, Nat.add_sub_of_le hi])

section VJP

variable {E P : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup P] [NormedSpace ℝ P]

/-- One transposed Jacobian, evaluated on the cached and replayed paths. -/
structure Pullback (E P : Type*) [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup P] [NormedSpace ℝ P] where
  /-- Exact transposed Jacobian along the cached forward trajectory. -/
  cache : E →L[ℝ] P
  /-- Perturbed transposed Jacobian along the reconstructed trajectory. -/
  replay : E →L[ℝ] P
  /-- Additive local pullback rounding noise. -/
  noise : P

/-- Operator-norm, replay-drift, and additive-noise validity bounds on a `Pullback`. -/
structure Pullback.Valid (J : Pullback E P) (a h e r : ℝ) : Prop where
  cache_le : ‖J.cache‖ ≤ a
  replay_le : ‖J.replay‖ ≤ a
  drift_le : ‖J.replay - J.cache‖ ≤ h * e
  noise_le : ‖J.noise‖ ≤ r

theorem adjoint_perturbation (J : Pullback E P) (x y : E) {a h e r d U : ℝ}
    (hj : J.Valid a h e r) (hx : ‖x‖ ≤ U) (hd : ‖y - x‖ ≤ d) :
    ‖J.replay y + J.noise - J.cache x‖ ≤ a * d + h * e * U + r := by
  obtain ⟨_, hA, hD, hr⟩ := hj
  have he : J.replay y + J.noise - J.cache x =
      J.replay (y - x) + (J.replay - J.cache) x + J.noise := by
    rw [map_sub, sub_apply]
    abel
  rw [he]
  refine (norm_add_le ..).trans (add_le_add ((norm_add_le ..).trans (add_le_add ?_ ?_)) hr)
  · exact (J.replay.le_of_opNorm_le hA _).trans
      (mul_le_mul_of_nonneg_left hd ((norm_nonneg _).trans hA))
  · exact ((J.replay - J.cache).le_of_opNorm_le hD _).trans
      (mul_le_mul_of_nonneg_left hx ((norm_nonneg _).trans hD))

omit [NormedSpace ℝ E] in
theorem reference_adjoint (n : ℕ) (a : ℕ → ℝ) (x : ℕ → E) (U : ℝ)
    (terminal : ‖x n‖ ≤ U) (ha : ∀ i < n, 0 ≤ a i)
    (step : ∀ i < n, ‖x i‖ ≤ a i * ‖x (i+1)‖) (i : ℕ) (hi : i ≤ n) :
    ‖x i‖ ≤ U * suffixGain a n i := by
  induction hi using Nat.decreasingInduction with
  | self => simpa [suffixGain] using terminal
  | of_succ i hi ih =>
    apply (step i hi).trans
    rw [suffix_step a hi, mul_left_comm]
    exact mul_le_mul_of_nonneg_left ih (ha i hi)

/-- Solve an inhomogeneous backward recurrence from a shared terminal adjoint. -/
def reverseBudget (n : ℕ) (a r : ℕ → ℝ) (i : ℕ) : ℝ :=
  if i < n then a i * reverseBudget n a r (i+1) + r i else 0
termination_by n - i

/-- Equation (5) for disjoint blocks. Construct the budgets d and p from the
local data and compare the actual cached and replayed adjoints x and y. -/
theorem replay_vjp (n : ℕ) (J : ℕ → Pullback E E) (D : ℕ → Pullback E P)
    (x y : ℕ → E) (U : ℝ) (a b h t e rx rθ : ℕ → ℝ)
    (hx : ‖x n‖ ≤ U) (hy : y n = x n)
    (hj : ∀ i < n, (J i).Valid (a i) (h i) (e i) (rx i))
    (hp : ∀ i < n, (D i).Valid (b i) (t i) (e i) (rθ i))
    (cache : ∀ i < n, x i = (J i).cache (x (i+1)))
    (replay : ∀ i < n, y i = (J i).replay (y (i+1)) + (J i).noise) :
    let g : PiLp 2 (fun _ : Fin n => P) := WithLp.toLp 2 fun i => (D i).cache (x (i.val+1))
    let g' : PiLp 2 (fun _ : Fin n => P) :=
      WithLp.toLp 2 fun i => (D i).replay (y (i.val+1)) + (D i).noise
    ∃ d p : ℕ → ℝ, d n = 0 ∧
      (∀ i < n, d i = a i * d (i+1) + h i * e i * (U * suffixGain a n (i+1)) + rx i) ∧
      (∀ i < n, p i = b i * d (i+1) + t i * e i * (U * suffixGain a n (i+1)) + rθ i) ∧
      (∀ i ≤ n, ‖y i - x i‖ ≤ d i) ∧ ‖g' - g‖ ≤ √(∑ i ∈ range n, p i ^ 2) := by
  let d := reverseBudget n a (fun i => h i * e i * (U * suffixGain a n (i+1)) + rx i)
  let p := fun i => b i * d (i+1) + t i * e i * (U * suffixGain a n (i+1)) + rθ i
  have hd : d n = 0 := by unfold d; rw [reverseBudget]; simp
  have ds (i : ℕ) (hi : i < n) :
      d i = a i * d (i+1) + h i * e i * (U * suffixGain a n (i+1)) + rx i := by
    unfold d
    rw [reverseBudget]
    simp only [hi, ↓reduceIte, add_assoc]
  have hu := reference_adjoint n a x U hx
    (fun i hi => (norm_nonneg _).trans (hj i hi).cache_le)
    (fun i hi => by rw [cache i hi]; exact (J i).cache.le_of_opNorm_le (hj i hi).cache_le _)
  have bound (i : ℕ) (hi : i ≤ n) : ‖y i - x i‖ ≤ d i := by
    induction hi using Nat.decreasingInduction with
    | self => simp [hy, hd]
    | of_succ i hi ih =>
      rw [replay i hi, cache i hi, ds i hi]
      exact adjoint_perturbation _ _ _ (hj i hi) (hu _ hi) ih
  refine ⟨d, p, hd, ds, fun _ _ => rfl, bound, ?_⟩
  rw [PiLp.norm_eq_of_L2, ← Fin.sum_univ_eq_sum_range (fun i => p i ^ 2)]
  apply Real.sqrt_le_sqrt
  apply sum_le_sum
  intro i _
  exact pow_le_pow_left₀ (norm_nonneg _)
    (adjoint_perturbation _ _ _ (hp i i.isLt) (hu _ i.isLt) (bound _ i.isLt)) 2

end VJP

/-- Apply the reverse recurrence to every suffix, with a common source term. -/
theorem suffix_error (a d : ℕ → ℝ) (n : ℕ) (R : ℝ) (hR : 0 ≤ R)
    (ha : ∀ i < n, 1 ≤ a i) (hend : d n = 0)
    (step : ∀ i < n, d i ≤ a i * d (i+1) + R) (i : ℕ) (hi : i ≤ n) :
    d i ≤ n * R * ∏ j ∈ range n, a j := by
  have ht := reverse_uniform (fun j => a (i+j)) (fun j => d (i+j)) (n-i) R hR
    (fun j hj => ha _ (by omega)) (by simpa [Nat.add_sub_of_le hi] using hend)
    (fun j hj => step _ (by omega))
  have hn : 0 ≤ suffixGain a n i := prod_nonneg fun j hj => by
    have := mem_range.mp hj
    exact zero_le_one.trans (ha _ (by omega))
  exact ht.trans (mul_le_mul (mul_le_mul_of_nonneg_right
    (Nat.cast_le.mpr (Nat.sub_le n i)) hR) (suffix_le a hi ha) hn (by positivity))

/-- Exact VJP arithmetic, with all three branch derivative caps scaled by 1/L. -/
theorem scaled_vjp (L : ℕ) (hL : 0 < L) (C U E : ℝ) (hC : 0 ≤ C) (hU : 0 ≤ U)
    (hE : 0 ≤ E) (a b h t e d p : ℕ → ℝ)
    (ha : ∀ i < 2*L, 1 ≤ a i) (he : ∀ i < 2*L, 0 ≤ e i ∧ e i ≤ E)
    (caps : ∀ i < 2*L, (0 ≤ b i ∧ b i ≤ C/L) ∧ (0 ≤ h i ∧ h i ≤ C/L) ∧
      (0 ≤ t i ∧ t i ≤ C/L))
    (hd : d (2*L) = 0)
    (ds : ∀ i < 2*L, d i = a i * d (i+1) + h i * e i * (U * suffixGain a (2*L) (i+1)))
    (ps : ∀ i < 2*L, p i = b i * d (i+1) + t i * e i * (U * suffixGain a (2*L) (i+1))) :
    let A := ∏ i ∈ range (2*L), a i
    (∀ i ≤ 2*L, d i ≤ 2*C*U*A^2*E) ∧
      √(∑ i ∈ range (2*L), p i ^ 2) ≤ √(2 / (L : ℝ)) * C * U * (2*C*A^2 + A) * E := by
  intro A
  have hA : 0 ≤ A := zero_le_one.trans (one_le_prod₀ fun i hi => ha i (mem_range.mp hi))
  let R := C / L * E * (U * A)
  have hr : 0 ≤ R := by unfold R; positivity
  have source (i : ℕ) (hi : i < 2*L) (z : ℝ) (hz : 0 ≤ z ∧ z ≤ C / L) :
      0 ≤ z * e i * (U * suffixGain a (2*L) (i+1)) ∧
      z * e i * (U * suffixGain a (2*L) (i+1)) ≤ R := by
    have hg : 0 ≤ suffixGain a (2*L) (i+1) := prod_nonneg fun j hj => by
      have := mem_range.mp hj
      exact zero_le_one.trans (ha _ (by omega))
    have hh := (he i hi).1
    have hz' := hz.1
    exact ⟨by positivity, mul_le_mul (mul_le_mul hz.2 (he i hi).2 hh (by positivity))
      (mul_le_mul_of_nonneg_left (suffix_le a hi ha) hU) (by positivity) (by positivity)⟩
  have dn (i : ℕ) (hi : i ≤ 2*L) : 0 ≤ d i := by
    induction hi using Nat.decreasingInduction with
    | self => exact hd.ge
    | of_succ i hi ih =>
      rw [ds i hi]
      exact add_nonneg (mul_nonneg (zero_le_one.trans (ha i hi)) ih)
        (source i hi _ (caps i hi).2.1).1
  have db (i : ℕ) (hi : i ≤ 2*L) : d i ≤ 2*C*U*A^2*E := by
    have hstep (j : ℕ) (hj : j < 2*L) : d j ≤ a j * d (j+1) + R := by
      rw [ds j hj]
      exact add_le_add le_rfl (source j hj _ (caps j hj).2.1).2
    apply (suffix_error a d _ R hr ha hd hstep i hi).trans_eq
    change ((↑(2*L : ℕ) : ℝ) * R * A) = _
    unfold R
    push_cast
    field_simp
  refine ⟨db, Real.sqrt_le_iff.mpr ⟨by positivity, ?_⟩⟩
  let B := C/L * (2*C*U*A^2*E) + R
  have pb (i : ℕ) (hi : i ∈ range (2*L)) : p i ^ 2 ≤ B ^ 2 := by
    have hlt := mem_range.mp hi
    have hs := source i hlt _ (caps i hlt).2.2
    rw [ps i hlt]
    exact pow_le_pow_left₀ (add_nonneg (mul_nonneg (caps i hlt).1.1 (dn _ hlt)) hs.1)
      (add_le_add (mul_le_mul (caps i hlt).1.2 (db _ hlt) (dn _ hlt) (by positivity)) hs.2) 2
  apply (sum_le_sum pb).trans_eq
  rw [sum_const, card_range, nsmul_eq_mul]
  simp only [mul_pow, Real.sq_sqrt (by positivity : 0 ≤ 2 / (L : ℝ))]
  unfold B R
  push_cast
  field_simp

section Correlation

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- Absolute Frobenius cosine similarity `|⟪X, Y⟫| / (‖X‖ ‖Y‖)`. -/
def cosine (X Y : H) := |⟪X, Y⟫| / (‖X‖ * ‖Y‖)

/-- Completing the square gives the distance to the line through X. -/
theorem cosine_projection (X Y : H) (hy : Y ≠ 0) (δ : ℝ) (hδ : 0 ≤ δ) (hlt : δ < 1)
    (he : ‖X - Y‖ ≤ δ * ‖Y‖) :
    X ≠ 0 ∧ cosine X Y ^ 2 = ⟪X, Y⟫ ^ 2 / (‖X‖ ^ 2 * ‖Y‖ ^ 2) ∧
      0 < 1 - δ ^ 2 ∧ 1 - δ ^ 2 ≤ cosine X Y ^ 2 := by
  have hy' := norm_pos_iff.mpr hy
  have hx : X ≠ 0 := by
    rintro rfl
    simp only [zero_sub, norm_neg] at he
    exact (mul_lt_of_lt_one_left hy' hlt).not_ge he
  have eq : cosine X Y ^ 2 = ⟪X, Y⟫ ^ 2 / (‖X‖ ^ 2 * ‖Y‖ ^ 2) := by
    rw [cosine, div_pow, sq_abs, mul_pow]
  refine ⟨hx, eq, by nlinarith, ?_⟩
  have hx' := norm_pos_iff.mpr hx
  rw [eq, le_div_iff₀ (by positivity)]
  have hs := pow_le_pow_left₀ (norm_nonneg _) he 2
  rw [norm_sub_sq_real, mul_pow] at hs
  nlinarith only [mul_le_mul_of_nonneg_left hs (sq_nonneg ‖X‖),
    sq_nonneg (⟪X, Y⟫ - ‖X‖ ^ 2)]

end Correlation

/-- Coordinate (row, column) in a flattened Frobenius space. -/
abbrev Probe (r : ℕ) := EuclideanSpace ℝ (Fin r × Fin r)

/-- Stack the `r` recovered probe columns into a flattened `r × r` table. -/
def probeTable {r : ℕ} (out : Fin r → EuclideanSpace ℝ (Fin r)) : Probe r :=
  WithLp.toLp 2 fun ij => out ij.2 ij.1

/-- The `j`-th standard unit basis column in `ℝ^r`. -/
def basisColumn {r : ℕ} (j : Fin r) : EuclideanSpace ℝ (Fin r) :=
  WithLp.toLp 2 fun i => if i = j then 1 else 0

/-- The `r × r` identity table `I_r` in flattened Frobenius coordinates. -/
def diagonal (r : ℕ) : Probe r := probeTable basisColumn

theorem basis_probe_norm {r : ℕ} (out : Fin r → EuclideanSpace ℝ (Fin r)) :
    ‖diagonal r‖ = √(r : ℝ) ∧
    ‖probeTable out - diagonal r‖ ^ 2 = ∑ j, ‖out j - basisColumn j‖ ^ 2 := by
  constructor
  · rw [← Real.sqrt_sq (norm_nonneg (diagonal r)), EuclideanSpace.real_norm_sq_eq,
      Fintype.sum_prod_type]
    simp [diagonal, probeTable, basisColumn, ite_pow]
  · rw [EuclideanSpace.real_norm_sq_eq, Fintype.sum_prod_type, sum_comm]
    simp only [EuclideanSpace.real_norm_sq_eq]
    rfl

/-- A2381–2389 is a hypothesis for the fixed shared label Y = I_r. The only
observations tested here are the columns recovered from the r basis inputs. -/
theorem basis_probe_deficit {r : ℕ} (hr : 0 < r) (out : Fin r → EuclideanSpace ℝ (Fin r))
    (w P : Probe r → ℝ) (Δ δ : ℝ) (hΔ : 0 ≤ Δ) (hδ : 0 ≤ δ) (hlt : δ < 1)
    (he : (∑ j, ‖out j - basisColumn j‖ ^ 2) ≤ δ ^ 2 * r)
    (correlation_lower : ∀ X : Probe r, X ≠ 0 → 0 < cosine X (diagonal r) →
      w (diagonal r) ≤ P X + Δ * (Real.log (1 / cosine X (diagonal r) ^ 2) / Real.log 2)) :
    w (diagonal r) - P (probeTable out) ≤ Δ * (Real.log (1 / (1 - δ ^ 2)) / Real.log 2) := by
  obtain ⟨hn, hs⟩ := basis_probe_norm out
  have hy : diagonal r ≠ 0 := norm_pos_iff.mp (hn.symm ▸ (by positivity : 0 < √(r : ℝ)))
  have herr : ‖probeTable out - diagonal r‖ ≤ δ * ‖diagonal r‖ := by
    apply le_of_sq_le_sq _ (by positivity)
    rw [hs, mul_pow, hn, Real.sq_sqrt (by positivity)]
    exact he
  obtain ⟨hx, _, hpos, hcos⟩ := cosine_projection _ _ hy δ hδ hlt herr
  have hc : 0 < cosine (probeTable out) (diagonal r) :=
    lt_of_le_of_ne (by unfold cosine; positivity) (by
      intro h
      rw [← h, zero_pow (by decide : 2 ≠ 0)] at hcos
      exact hpos.not_ge hcos)
  apply (sub_le_iff_le_add'.mpr (correlation_lower _ hx hc)).trans
  apply mul_le_mul_of_nonneg_left _ hΔ
  apply div_le_div_of_nonneg_right _ (Real.log_pos (by norm_num : (1 : ℝ) < 2)).le
  exact Real.log_le_log (by positivity) (one_div_le_one_div_of_le hpos hcos)

end MLResearch.ATGReversibleShearStability

end

