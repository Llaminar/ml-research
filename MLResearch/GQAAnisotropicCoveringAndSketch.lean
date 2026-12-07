/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GQACertifiedSecantMultipole
import MLResearch.GQALandmarkNystromAndSharedProposal
import Mathlib.LinearAlgebra.Dimension.Constructions

/-!
# Deterministic anisotropic logit bounds for causal GQA

An orthonormal row sketch splits a centered key into projected and residual coordinates.
Taking the minimum of the resulting bound and the ambient ball bound certifies every
query. Track 7 uses this radius in its `N2-Fast` secant mass interval for prefill
certification. A separate interval accounts for uncertainty in the block's center logit.

OpenAI's `openai/math` Results 092 and 100 concern convex-body and cylinder coverings.
Here a finite grid covers the projected keys, and a residual budget lifts this cover to
logits. Result 125 studies metric clustering, whereas the lifting hypothesis bounds every
assigned key. Results 094 and 098 concern metric embeddings. The softmax estimate here
takes a signed logit error as its input, and a basis energy identity quantifies the residual
of a linear sketch. Result 329 motivates the polar example in which a single primal
covering cube corresponds to exactly `2^d` polar covering cubes.
-/

namespace MLResearch.GQAAnisotropicCoveringAndSketch

noncomputable section

open Finset Matrix GQACertifiedSecantMultipole GQALandmarkNystromAndSharedProposal
open scoped Matrix

/-- Real coordinate vectors of dimension `d`. -/
abbrev V (d : ℕ) := Fin d → ℝ
/-- Real matrices with `k` rows and `d` columns. -/
abbrev M (k d : ℕ) := Matrix (Fin k) (Fin d) ℝ

variable {d k n : ℕ}

/-- The Euclidean length of a coordinate vector. -/
def len (x : V d) := Real.sqrt (normSq x)
/-- The sum of absolute query coordinates weighted by the box half-widths `b`. -/
def box (u b : V d) := ∑ i, |u i| * b i
/-- The residual after reconstructing `x` from its sketch with the transpose of `Q`. -/
def remV (Q : M k d) (x : V d) : V d := x - Qᵀ *ᵥ (Q *ᵥ x)
/-- The smaller of the projected ball and box bounds plus the residual norm bound. -/
def raw (Q : M k d) (u : V d) (r s : ℝ) (b : V k) :=
  min (len (Q *ᵥ u) * r) (box (Q *ᵥ u) b) + len (remV Q u) * s

/-- The midpoint of grid cell `i` in a grid starting at zero with cell width `2 * e`. -/
def gridPt (e : ℝ) {m : ℕ} (i : Fin m) : ℝ := (2 * (i.val : ℝ) + 1) * e
/-- The ℓ¹ norm of `x`, the sum of its absolute coordinates. -/
def lOne (x : V d) := ∑ i, |x i|
/-- Membership in the closed ℓ¹ ball of radius one half centered at the origin. -/
def smallBody (x : V d) : Prop := lOne x ≤ 1/2
/-- Membership in the polar of `smallBody` under the coordinate dot product. -/
def polarSmall (u : V d) : Prop := ∀ x, smallBody x → |dotProduct u x| ≤ 1
/-- The corner of the radius-two coordinate cube with signs selected by `s`. -/
def corner (s : Fin d → Bool) (i : Fin d) : ℝ := if s i then 2 else -2

/-! ## Projected geometry and the secant certificate -/

/-- Cauchy–Schwarz for the absolute logit. -/
theorem dot_cs (u x : V d) :
    |dotProduct u x| ≤ len u * len x := by
  calc
    _ ≤ ∑ i, |u i * x i| := abs_sum_le_sum_abs ..
    _ = ∑ i, |u i| * |x i| := sum_congr rfl fun _ _ => abs_mul ..
    _ ≤ _ := by
      simpa [len, normSq] using
        Real.sum_mul_le_sqrt_mul_sqrt univ (fun i => |u i|) (fun i => |x i|)

/-- Coordinate half-widths bound each logit by the support function of the box. -/
theorem dot_box (u x b : V d) (h : ∀ i, |x i| ≤ b i) :
    |dotProduct u x| ≤ box u b := by
  refine (abs_sum_le_sum_abs ..).trans (sum_le_sum fun i _ => ?_)
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (h i) (abs_nonneg _)

/-- A corner with signs chosen by the query attains the box bound. -/
theorem box_attained (u b : V d) (h : ∀ i, 0 ≤ b i) :
    ∃ x : V d, (∀ i, |x i| ≤ b i) ∧ dotProduct u x = box u b := by
  refine ⟨fun i => if 0 ≤ u i then b i else -b i, ?_, ?_⟩
  · intro i
    by_cases hi : 0 ≤ u i <;> simp [hi, abs_of_nonneg (h i)]
  · apply sum_congr rfl
    intro i _
    by_cases hi : 0 ≤ u i
    · simp [hi, abs_of_nonneg hi]
    · simp [hi, abs_of_neg (lt_of_not_ge hi)]

/-- The projected dot and the residual dot reconstruct the ambient dot. -/
theorem ortho_split (Q : M k d) (h : Q * Qᵀ = 1) (u x : V d) :
    dotProduct u x =
      dotProduct (Q *ᵥ u) (Q *ᵥ x) + dotProduct (remV Q u) (remV Q x) := by
  have hk : Q *ᵥ remV Q x = 0 := by
    rw [remV, mulVec_sub, mulVec_mulVec, h, one_mulVec, sub_self]
  have residual : dotProduct (remV Q u) (remV Q x) = dotProduct u (remV Q x) := by
    change dotProduct (u - Qᵀ *ᵥ (Q *ᵥ u)) (remV Q x) = _
    rw [sub_dotProduct, dotProduct_comm (Qᵀ *ᵥ (Q *ᵥ u)), dotProduct_transpose_mulVec,
      hk, dotProduct_zero, sub_zero]
  calc
    _ = dotProduct u (Qᵀ *ᵥ (Q *ᵥ x)) + dotProduct u (remV Q x) := by
      rw [remV, dotProduct_sub]
      abel
    _ = _ := by
      rw [dotProduct_transpose_mulVec, dotProduct_comm (Q *ᵥ x), residual]

/-- Pythagoras in the sketch and residual coordinates. -/
theorem energy_split (Q : M k d) (h : Q * Qᵀ = 1) (x : V d) :
    normSq x = normSq (Q *ᵥ x) + normSq (remV Q x) := by
  simpa only [dotProduct, ← sq, normSq] using ortho_split Q h x x

/-- The projected ball and box share the same residual allowance. -/
theorem split_encloses (Q : M k d) (h : Q * Qᵀ = 1) (u x : V d)
    (b : V k) {r s : ℝ} (hr : len (Q *ᵥ x) ≤ r)
    (hs : len (remV Q x) ≤ s) (hb : ∀ i, |(Q *ᵥ x) i| ≤ b i) :
    |dotProduct u x| ≤ raw Q u r s b := by
  rw [ortho_split Q h, raw]
  refine (abs_add_le ..).trans (add_le_add (le_min ?_ (dot_box _ _ b hb)) ?_)
  · exact (dot_cs ..).trans (mul_le_mul_of_nonneg_left hr (Real.sqrt_nonneg _))
  · exact (dot_cs ..).trans (mul_le_mul_of_nonneg_left hs (Real.sqrt_nonneg _))

/-- Retaining the ambient ball guarantees a radius at most as large as the ball's. -/
theorem guarded_encloses (u x : V d) (s R : ℝ)
    (hs : |dotProduct u x| ≤ s) (hR : len x ≤ R) :
    |dotProduct u x| ≤ min (len u * R) s ∧ min (len u * R) s ≤ len u * R :=
  ⟨le_min ((dot_cs u x).trans (mul_le_mul_of_nonneg_left hR (Real.sqrt_nonneg _))) hs,
    min_le_left ..⟩

/-- Distinct coordinate keys can attain the two maxima, giving a split of two. -/
theorem separate_maxima_gap :
    let Q : M 1 2 := !![1,0]
    let u : V 2 := ![1,1]
    let b : V 1 := ![1]
    let x : V 2 := ![1,0]
    let y : V 2 := ![0,1]
    Q * Qᵀ = 1 ∧ len x = 1 ∧ len y = 1 ∧
      len (Q *ᵥ x) = 1 ∧ len (remV Q y) = 1 ∧
      len u * 1 < raw Q u 1 1 b := by
  intro Q u b x y
  constructor
  · ext i j
    fin_cases i
    fin_cases j
    norm_num [Q, mul_apply, Fin.sum_univ_two]
  · norm_num [Q, u, b, x, y, raw, remV, len, box, normSq, mulVec, dotProduct, Fin.sum_univ_two,
      Real.sqrt_lt' (by norm_num : (0 : ℝ) < 2)]

/-- Reducing a positive radius fourfold reduces the secant width more than sixteenfold. -/
theorem fourfold_secant_gain {r : ℝ} (hr : 0 < r) :
    16 * (coshR r - 1) < coshR (4*r) - 1 := by
  have double (t : ℝ) (ht : 0 < t) : 4 * (coshR t - 1) < coshR (2*t) - 1 := by
    have prod : Real.exp t * Real.exp (-t) = 1 := by simp [← Real.exp_add]
    have gap : 0 < Real.exp t * (Real.exp t + Real.exp (-t) - 2) := by
      nlinarith only [prod, sq_pos_of_pos (sub_pos.mpr (Real.one_lt_exp_iff.mpr ht))]
    have hs := pos_of_mul_pos_right gap (Real.exp_pos _).le
    unfold coshR
    rw [two_mul, neg_add, Real.exp_add, Real.exp_add]
    nlinarith only [prod, sq_pos_of_pos hs]
  rw [show 4*r = 2*(2*r) by ring]
  linarith [double r hr, double (2*r) (by positivity)]

/-- A centered block with a certified logit radius satisfies the Track 7 mass sandwich. -/
theorem split_secant (B : Finset (Fin n)) (x : Fin n → V d) (u : V d)
    {ρ a : ℝ} (ha : 0 < a) (hp : 0 ≤ ρ)
    (hc : ∑ j ∈ B, dotProduct u (x j) = 0)
    (he : ∀ j ∈ B, |dotProduct u (x j)| ≤ ρ) :
    (B.card : ℝ) * a ≤ ∑ j ∈ B, a * Real.exp (dotProduct u (x j)) ∧
    ∑ j ∈ B, a * Real.exp (dotProduct u (x j)) ≤
      (B.card : ℝ) * a * coshR ρ :=
  monopole_mass_sandwich B (fun j => dotProduct u (x j)) ha hp hc he

/-! ## Dual scaling, projected covers, and logit distortion -/

/-- Dual query and key transforms preserve the pairing before Cauchy–Schwarz. -/
theorem dual_transform (A T : M d d) (h : Aᵀ * T = 1) (u x : V d) :
    |dotProduct u x| ≤ len (A *ᵥ u) * len (T *ᵥ x) := by
  have eq := dotProduct_transpose_mulVec A u (T *ᵥ x)
  rw [mulVec_mulVec, h, one_mulVec, dotProduct_comm (T *ᵥ x)] at eq
  rw [eq]
  exact dot_cs ..

/-- Balancing each coordinate attains the box support value in the scaled norm product. -/
theorem diagonal_opt (a b w : V d) (hw : ∀ i, 0 < w i)
    (h : ∀ i, w i ^ 2 * a i = b i) :
    len (fun i => w i * a i) * len (fun i => b i / w i) = ∑ i, a i * b i := by
  have eq (i) : b i / w i = w i * a i := by
    apply (div_eq_iff (hw i).ne').mpr
    rw [← h i]
    ring
  simp only [eq, len, Real.mul_self_sqrt (show 0 ≤ normSq (fun i => w i * a i) from
    sum_nonneg fun i _ => sq_nonneg _)]
  apply sum_congr rfl
  intro i _
  rw [← h i]
  ring

/-- Scaling the first coordinate can enlarge the bound on a nonuniform key block. -/
theorem scaled_bound_can_grow :
    (2 : ℝ) * Real.sqrt (1/4 + 4) > Real.sqrt 5 := by
  apply (Real.sqrt_lt' (by positivity)).mpr
  rw [mul_pow, Real.sq_sqrt (by norm_num)]
  norm_num

/-- Half of the logit budget covers projected displacement and half covers the residual. -/
theorem lift_cover {m : ℕ} (Q : M k d) (h : Q * Qᵀ = 1) (u : V d)
    (x : Fin n → V d) (c : Fin m → V k) (f : Fin n → Fin m) (e τ : ℝ)
    (hp : ∀ j, len (Q *ᵥ x j - c (f j)) ≤ e)
    (ha : len (Q *ᵥ u) * e ≤ τ/2)
    (he : ∀ j, len (remV Q u) * len (remV Q (x j)) ≤ τ/2) :
    ∀ j, |dotProduct u (x j) - dotProduct (Q *ᵥ u) (c (f j))| ≤ τ := by
  intro j
  have proj := (dot_cs (Q *ᵥ u) (Q *ᵥ x j - c (f j))).trans
    ((mul_le_mul_of_nonneg_left (hp j) (Real.sqrt_nonneg _)).trans ha)
  have residual := (dot_cs (remV Q u) (remV Q (x j))).trans (he j)
  rw [ortho_split Q h, add_sub_right_comm, ← dotProduct_sub]
  exact (abs_add_le ..).trans (by linarith)

/-- Every point of the interval lies in a cell of width `2 * e`, including the right endpoint. -/
private theorem grid_cell (m : ℕ) (e x : ℝ) (hx : 0 ≤ x)
    (hmax : x ≤ 2 * ((m : ℝ) + 1) * e) :
    ∃ i : Fin (m+1), |x - gridPt e i| ≤ e := by
  induction m with
  | zero =>
    refine ⟨0, abs_le.mpr ⟨?_, ?_⟩⟩ <;> norm_num [gridPt] at hmax ⊢ <;> linarith
  | succ m ih =>
    by_cases left : x ≤ 2 * ((m : ℝ) + 1) * e
    · obtain ⟨i, hi⟩ := ih left
      exact ⟨i.castSucc, hi⟩
    · refine ⟨Fin.last (m+1), abs_le.mpr ⟨?_, ?_⟩⟩ <;>
        simp only [gridPt, Fin.val_last, Nat.cast_add_one] at hmax ⊢ <;> linarith

/-- Independent choices of interval cells give a product grid with the stated cardinality. -/
theorem cube_grid (m : ℕ) (e : ℝ) (_he : 0 ≤ e) (x : V k)
    (hx : ∀ i, 0 ≤ x i ∧ x i ≤ 2 * ((m : ℝ) + 1) * e) :
    (∃ s : Fin k → Fin (m+1), ∀ i, |x i - gridPt e (s i)| ≤ e) ∧
      Fintype.card (Fin k → Fin (m+1)) = (m+1)^k := by
  choose s hs using fun i => grid_cell m e (x i) (hx i).1 (hx i).2
  exact ⟨⟨s, hs⟩, by simp⟩

/-- Amortized build and visit costs expressed in units of one token score. -/
theorem prefill_crossover (B V C X T P : ℝ) (hT : 0 < T) :
    B + V*C + X*T < P*T ↔ X + (B + V*C)/T < P := by
  conv_rhs => rw [← lt_sub_iff_add_lt', div_lt_iff₀ hT]
  constructor <;> intro h <;> linarith

/-- Pooling per-block budgets preserves their relative error bound. -/
theorem pooled_budget (B : Finset (Fin n)) (lo err : Fin n → ℝ) {ε : ℝ}
    (h : ∀ i ∈ B, err i ≤ ε * lo i) (hp : 0 < ∑ i ∈ B, lo i) :
    (∑ i ∈ B, err i) / (∑ i ∈ B, lo i) ≤ ε := by
  rw [div_le_iff₀ hp, mul_sum]
  exact sum_le_sum h

/-- An exact linear encoding with trivial kernel needs at least the input dimension. -/
theorem linear_dim (f : V d →ₗ[ℝ] V k) (h : ∀ x, f x = 0 → x = 0) :
    d ≤ k := by
  have inj : Function.Injective f := by
    intro x y hxy
    apply sub_eq_zero.mp (h (x - y) ?_)
    rw [map_sub, hxy, sub_self]
  simpa [V, Module.finrank_pi] using LinearMap.finrank_le_finrank_of_injective inj

/-- A uniform additive logit error gives multiplicative bounds on its exponential weight. -/
theorem weight_interval {z z' δ : ℝ} (h : |z' - z| ≤ δ) :
    Real.exp (-δ) * Real.exp z ≤ Real.exp z' ∧
    Real.exp z' ≤ Real.exp δ * Real.exp z := by
  obtain ⟨hl, hu⟩ := abs_le.mp h
  simp only [← Real.exp_add, Real.exp_le_exp]
  constructor <;> linarith

/-- A certified signed-logit distortion transfers to the sharp softmax mean bound. -/
theorem embedding_softmax (B : Finset (Fin n)) (hB : B.Nonempty)
    (z z' v : V n) (a L E γ : ℝ) (hL : 0 ≤ L) (hE : 1 ≤ E)
    (hγ : 0 ≤ γ) (h : ∀ i ∈ B, |z' i - z i| ≤ (E-1)*γ)
    (hv : ∀ i ∈ B, a ≤ v i ∧ v i ≤ a+L) :
    |softmaxMean B z' v - softmaxMean B z v| ≤ L * tanhR ((E-1)*γ/2) :=
  softmax_log_perturbation_tanh B hB z z' v a L _ hL (mul_nonneg (sub_nonneg.mpr hE) hγ) h hv

/-! ## Polar covering numbers and discarded energy -/

/-- The polar of the half-unit ℓ¹ ball is the coordinate cube of radius two. -/
theorem polar_small (u : V d) :
    polarSmall u ↔ ∀ i, |u i| ≤ 2 := by
  constructor
  · intro h i
    have hx : smallBody (Pi.single i (1/2) : V d) := by
      simp [smallBody, lOne, Pi.single_apply, abs_ite]
    have hi := h _ hx
    rw [dotProduct_single, abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 1/2)] at hi
    linarith
  · intro hu x hx
    rw [dotProduct_comm]
    calc
      _ ≤ box x (fun _ => 2) := dot_box x u _ hu
      _ = lOne x * 2 := (sum_mul ..).symm
      _ ≤ 1 := by unfold smallBody at hx; linarith

/-- The origin's unit cube covers the primal body. -/
theorem primal_one_cover (x : V d) (hx : smallBody x) :
    ∀ i, |x i| ≤ 1 := by
  intro i
  have hi : |x i| ≤ lOne x := single_le_sum (fun j _ => abs_nonneg (x j)) (mem_univ i)
  unfold smallBody at hx
  linarith

/-- Opposite signs in any coordinate force the corresponding corners into distinct cells. -/
theorem polar_cover_lower {m : ℕ} (a : Fin m → V d)
    (f : (Fin d → Bool) → Fin m)
    (h : ∀ s i, |corner s i - a (f s) i| ≤ 1) :
    2^d ≤ m := by
  have inj : Function.Injective f := by
    intro s t hst
    funext i
    have hs := abs_le.mp (h s i)
    have ht := abs_le.mp (h t i)
    rw [hst] at hs
    cases hsi : s i <;> cases hti : t i <;>
      first | rfl | (simp [corner, hsi] at hs; simp [corner, hti] at ht; linarith)
  simpa using Fintype.card_le_of_injective f inj

/-- Centers with coordinates ±1 cover the polar cube at unit radius. -/
theorem polar_cover_upper (u : V d) (hu : polarSmall u) :
    ∃ s : Fin d → Bool, ∀ i, |u i - corner s i/2| ≤ 1 := by
  refine ⟨fun i => decide (0 ≤ u i), fun i => ?_⟩
  obtain ⟨hl, hh⟩ := abs_le.mp ((polar_small u).mp hu i)
  by_cases hi : 0 ≤ u i
  · simp [corner, hi, abs_le]
    linarith
  · simp [corner, hi, abs_le]
    constructor <;> linarith

private theorem basis_normSq (i : Fin d) : normSq (Pi.single i 1 : V d) = 1 := by
  simpa only [dotProduct, ← sq, normSq, Pi.single_eq_same] using
    dotProduct_single_one (Pi.single i (1 : ℝ)) i

/-- Summing the discarded squared lengths of a coordinate basis gives the codimension. -/
theorem basis_residual_energy (Q : M k d) (h : Q * Qᵀ = 1) :
    ∑ i : Fin d, normSq (remV Q (Pi.single i 1)) = (d : ℝ) - k := by
  have row_unit (t : Fin k) : ∑ i, Q t i ^ 2 = 1 := by
    simpa [mul_apply, ← sq] using congrFun (congrFun h t) t
  have proj : ∑ i : Fin d, normSq (Q *ᵥ Pi.single i 1) = (k : ℝ) := by
    simp only [mulVec_single_one, normSq, col_apply]
    rw [sum_comm]
    simp [row_unit]
  calc
    _ = ∑ i : Fin d, (1 - normSq (Q *ᵥ Pi.single i 1)) := by
      apply sum_congr rfl
      intro i _
      linarith [energy_split Q h (Pi.single i 1), basis_normSq i]
    _ = _ := by rw [sum_sub_distrib, proj]; simp

/-- Some basis direction loses at least the average discarded energy. -/
theorem basis_residual_max (Q : M k d) (h : Q * Qᵀ = 1) (hd : 0 < d) :
    ∃ i : Fin d, 1 - (k : ℝ)/d ≤ normSq (remV Q (Pi.single i 1)) := by
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  have : NeZero d := ⟨hd.ne'⟩
  by_contra! hlt
  have hs := sum_lt_sum_of_nonempty (s := univ) univ_nonempty (fun i _ => hlt i)
  rw [basis_residual_energy Q h] at hs
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at hs
  field_simp at hs
  nlinarith

/-- Unit basis residuals bound their own squares, and their mean may be below the RMS. -/
theorem mean_norm_obstruction (Q : M k d) (h : Q * Qᵀ = 1) :
    (d : ℝ) - k ≤ ∑ i : Fin d, len (remV Q (Pi.single i 1)) ∧
    ((0+1)/2 : ℝ) < Real.sqrt (1-(1 : ℝ)/2) := by
  constructor
  · rw [← basis_residual_energy Q h]
    apply sum_le_sum
    intro i _
    apply Real.le_sqrt_self_iff.mpr
    have hp : 0 ≤ normSq (Q *ᵥ Pi.single i 1) := sum_nonneg fun _ _ => sq_nonneg _
    linarith [energy_split Q h (Pi.single i 1), basis_normSq i]
  · exact (Real.lt_sqrt (by norm_num)).mpr (by norm_num)

/-- Uncertainty in the center expands both endpoints of the block mass interval. -/
theorem uncertain_center_mass {z z₀ η Z n F : ℝ} (hz : |z-z₀| ≤ η)
    (hn : 0 ≤ n) (hF : 0 ≤ F) (hl : n * Real.exp z ≤ Z)
    (hh : Z ≤ n * Real.exp z * F) :
    n * Real.exp (z₀-η) ≤ Z ∧ Z ≤ n * Real.exp (z₀+η) * F := by
  obtain ⟨hlo, hhi⟩ := abs_le.mp hz
  constructor
  · exact (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (by linarith)) hn).trans hl
  · exact hh.trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (by linarith)) hn) hF)

end

end MLResearch.GQAAnisotropicCoveringAndSketch
