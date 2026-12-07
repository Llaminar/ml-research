/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GQANearLinearBarriersAndLattice
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.LinearAlgebra.Matrix.Rank

/-!
# Tropical screening, shared reads, and tensor cuts for grouped-query attention

In QFN's 12:1 GQA geometry, each of two KV owners serves twelve query heads.
Each head has 256 Q/K coordinates, of which 64 are rotary and 192 are nonrotary.
On a finite visible prefix we bound the error of omitting light keys or replacing
their weights by a shifted Taylor polynomial. Each sibling uses its own row maximum.
The union of the resulting heavy sets determines the number of distinct KV reads.

Anthropic's `anthropics/formal-math` provides two points of comparison.
The `3sum-apsp/` min-plus work bound motivates the real-power crossover calculations.
The `eth/` tensor contraction uses the singlet expansion of SWAP. For an open
future-query by past-key block, a scaled Vandermonde matrix gives a lower bound
on the dimension of any intermediate linear factorization.
-/

namespace MLResearch.GQATropicalLopsidedAndTensorCuts

open Finset
open scoped InnerProductSpace

noncomputable section

variable {ι : Type*}

/-- Heavy keys include keys exactly at the threshold. -/
def H (A : Finset ι) (s : ι → ℝ) (m τ : ℝ) := A.filter fun j => m - τ ≤ s j

/-- Tail keys lie strictly below the threshold. -/
def T (A : Finset ι) (s : ι → ℝ) (m τ : ℝ) := A.filter fun j => s j < m - τ

/-- Exponential weight after subtracting the row maximum. -/
def w (s : ι → ℝ) (m : ℝ) (j : ι) := Real.exp (s j - m)

/-- Total of a scalar function over the selected keys. -/
def mass (A : Finset ι) (v : ι → ℝ) := ∑ j ∈ A, v j

/-- Set of KV records requested by at least one sibling. -/
def U [DecidableEq ι] (S : Fin 12 → Finset ι) := univ.biUnion S

/-- Mixture of two conditional means with respective masses `a` and `b`. -/
def mix (a b x y : ℝ) := (a * x + b * y) / (a + b)

/-- Log-sum-exp score at inverse temperature `β`. -/
def F (A : Finset ι) (s : ι → ℝ) (β : ℝ) :=
  Real.log (∑ j ∈ A, Real.exp (β * s j)) / β

/-- First `n` terms of the exponential series. -/
def series (n : ℕ) (x : ℝ) := ∑ k ∈ range n, x ^ k / k.factorial

/-- The two-qubit singlet coordinates before dividing by `√2`. -/
def sg (i : Bool × Bool) : ℝ :=
  if i = (false, true) then 1 else if i = (true, false) then -1 else 0

/-! ## Heavy and tail masses -/

theorem split_sum (A : Finset ι) (s f : ι → ℝ) (m τ : ℝ) :
    mass (H A s m τ) f + mass (T A s m τ) f = mass A f := by
  simpa only [H, T, mass, not_le] using
    sum_filter_add_sum_filter_not A (fun j => m - τ ≤ s j) f

theorem anchor_mass (A : Finset ι) (s : ι → ℝ) {m τ : ℝ} {k : ι}
    (hk : k ∈ A) (he : s k = m) (ht : 0 ≤ τ) :
    1 ≤ mass (H A s m τ) (w s m) := by
  have hmem : k ∈ H A s m τ := mem_filter.mpr ⟨hk, by rw [he]; linarith⟩
  simpa only [mass, w, he, sub_self, Real.exp_zero] using
    single_le_sum (f := w s m) (fun j _ => (Real.exp_pos _).le) hmem

theorem tail_cap (A : Finset ι) (s : ι → ℝ) (m τ : ℝ) :
    mass (T A s m τ) (w s m) ≤ ((T A s m τ).card : ℝ) * Real.exp (-τ) := by
  calc
    _ ≤ ∑ _j ∈ T A s m τ, Real.exp (-τ) := by
      apply sum_le_sum
      intro j hj
      have h := (mem_filter.mp hj).2
      exact Real.exp_le_exp.mpr (by linarith)
    _ = _ := by simp

theorem denominator_sandwich (A : Finset ι) (s : ι → ℝ) (m τ : ℝ) :
    mass (H A s m τ) (w s m) ≤ mass A (w s m) ∧
    mass A (w s m) ≤ mass (H A s m τ) (w s m) +
      ((T A s m τ).card : ℝ) * Real.exp (-τ) := by
  rw [← split_sum A s (w s m) m τ]
  exact ⟨le_add_of_nonneg_right (sum_nonneg fun _ _ => (Real.exp_pos _).le),
    add_le_add_right (tail_cap A s m τ) _⟩

theorem mixture_error {a b : ℝ} (x y : ℝ) (ha : 0 < a) (hb : 0 ≤ b) :
    |mix a b x y - x| = b / (a + b) * |y - x| := by
  have hab := add_pos_of_pos_of_nonneg ha hb
  have h : mix a b x y - x = b / (a + b) * (y - x) := by
    unfold mix
    field_simp [hab.ne']
    ring
  rw [h, abs_mul, abs_of_nonneg (div_nonneg hb hab.le)]

theorem drop_budget {a b B D : ℝ}
    (ha : 1 ≤ a) (hb : 0 ≤ b) (hc : b ≤ B) (hd : 0 ≤ D) :
    D * (b / (a + b)) ≤ D * (B / (1 + B)) := by
  apply mul_le_mul_of_nonneg_left _ hd
  apply (div_le_div_iff₀ (by linarith) (by linarith)).mpr
  nlinarith only [hc, mul_nonneg (sub_nonneg.mpr ha) (hb.trans hc)]

/-! ## Lower proxies for tail weights -/

theorem proxy_residual (A : Finset ι) (z p v : ι → ℝ) (x D : ℝ)
    (hz : 0 < mass A z)
    (hmean : mass A (fun j => p j * v j) = x * mass A p)
    (hp : ∀ j ∈ A, p j ≤ z j) (hv : ∀ j ∈ A, |v j - x| ≤ D) :
    |mass A (fun j => z j * v j) / mass A z - x| ≤
      D * mass A (fun j => z j - p j) / mass A z := by
  have hres : (∑ j ∈ A, (z j - p j) * (v j - x)) =
      mass A (fun j => z j * v j) - x * mass A z := by
    simp only [sub_mul, mul_sub, sum_sub_distrib, ← sum_mul]
    unfold mass at hmean ⊢
    linarith only [hmean]
  rw [div_sub' hz.ne', mul_comm (mass A z) x, ← hres, abs_div, abs_of_pos hz]
  apply div_le_div_of_nonneg_right _ hz.le
  calc
    _ ≤ ∑ j ∈ A, |(z j - p j) * (v j - x)| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ j ∈ A, D * (z j - p j) := by
      apply sum_le_sum
      intro j hj
      rw [abs_mul, abs_of_nonneg (sub_nonneg.mpr (hp j hj)), mul_comm D]
      exact mul_le_mul_of_nonneg_left (hv j hj) (sub_nonneg.mpr (hp j hj))
    _ = _ := by rw [mass, mul_sum]

theorem proxy_mass_budget (A : Finset ι) (z p : ι → ℝ) (ρ : ℝ)
    (h : ∀ j ∈ A, z j - p j ≤ ρ * z j) :
    mass A (fun j => z j - p j) ≤ ρ * mass A z := by
  simpa only [mass, mul_sum] using sum_le_sum h

private theorem series_succ (n : ℕ) (x : ℝ) :
    series (n + 1) x = series n x + x ^ n / n.factorial := sum_range_succ _ _

private theorem series_deriv (p : ℕ) (x : ℝ) :
    HasDerivAt (series (p + 1)) (series p x) x := by
  induction p with
  | zero =>
    change HasDerivAt (fun y => series 1 y) (series 0 x) x
    simpa [series] using hasDerivAt_const x (1 : ℝ)
  | succ p ih =>
    have hterm := (hasDerivAt_pow (p + 1) x).div_const ((p + 1).factorial : ℝ)
    rw [show series (p + 1 + 1) =
      (fun y => series (p + 1) y + y ^ (p + 1) / (p + 1).factorial) from
        funext (series_succ (p + 1))]
    apply (ih.fun_add hterm).congr_deriv
    rw [series_succ, Nat.factorial_succ]
    push_cast
    field_simp

/-- The fraction of exponential weight retained by the polynomial decreases with the shift. -/
private theorem retained_antitone (p : ℕ) :
    AntitoneOn (fun x => Real.exp (-x) * series (p + 1) x) (Set.Ici 0) := by
  have deriv (x : ℝ) : HasDerivAt (fun y => Real.exp (-y) * series (p + 1) y)
      (-(Real.exp (-x) * (x ^ p / p.factorial))) x := by
    apply (((hasDerivAt_id x).fun_neg.exp).fun_mul (series_deriv p x)).congr_deriv
    rw [series_succ]
    simp only [id_eq]
    ring
  apply antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici 0)
    (fun x _ => (deriv x).continuousAt.continuousWithinAt)
    (fun x _ => (deriv x).hasDerivWithinAt)
  intro x hx
  have hx' : 0 ≤ x := interior_subset hx
  exact neg_nonpos.mpr (mul_nonneg (Real.exp_pos _).le (by positivity))

theorem shifted_taylor_lower {x W τ : ℝ}
    (hx : -W ≤ x) (ht : x ≤ -τ) (p : ℕ) :
    let P := Real.exp (-W) * series (p + 1) (x + W)
    let η := 1 - Real.exp (-(W - τ)) * series (p + 1) (W - τ)
    0 ≤ Real.exp x - P ∧ Real.exp x - P ≤ η * Real.exp x := by
  dsimp only
  have hzero : 0 ≤ x + W := by linarith
  have hle : x + W ≤ W - τ := by linarith
  have scale : Real.exp x * Real.exp (-(x + W)) = Real.exp (-W) := by
    rw [← Real.exp_add]
    congr 1
    ring
  constructor
  · have h := mul_le_mul_of_nonneg_left (Real.sum_le_exp_of_nonneg hzero (p + 1))
      (Real.exp_pos (-W)).le
    rw [← Real.exp_add, show -W + (x + W) = x by ring] at h
    exact sub_nonneg.mpr h
  · have h := mul_le_mul_of_nonneg_left
      (retained_antitone p hzero (hzero.trans hle) hle) (Real.exp_pos x).le
    dsimp only at h
    rw [← mul_assoc (Real.exp x) (Real.exp (-(x + W))), scale] at h
    linarith only [h]

theorem constant_proxy_certificate {x W τ : ℝ} (hx : -W ≤ x) (ht : x ≤ -τ) :
    0 ≤ x + W ∧ x + W ≤ W - τ ∧ 0 ≤ Real.exp x - Real.exp (-W) ∧
    Real.exp x - Real.exp (-W) ≤ (1 - Real.exp (-(W - τ))) * Real.exp x := by
  refine ⟨by linarith, by linarith, ?_⟩
  simpa [series] using shifted_taylor_lower hx ht 0

/-! ## Temperature and recovery of heavy keys -/

theorem lse_sandwich (A : Finset ι) (s : ι → ℝ) {m β : ℝ} {k : ι}
    (hk : k ∈ A) (he : s k = m) (ha : ∀ j ∈ A, s j ≤ m) (hb : 0 < β) :
    m ≤ F A s β ∧ F A s β ≤ m + Real.log A.card / β := by
  have lower : Real.exp (β * m) ≤ ∑ j ∈ A, Real.exp (β * s j) := by
    simpa only [he] using single_le_sum (f := fun j => Real.exp (β * s j))
      (fun _ _ => (Real.exp_pos _).le) hk
  have upper : (∑ j ∈ A, Real.exp (β * s j)) ≤ A.card * Real.exp (β * m) := by
    simpa using sum_le_sum (s := A) (g := fun _ => Real.exp (β * m))
      (fun j hj => Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (ha j hj) hb.le))
  have hcard : (0 : ℝ) < A.card := by exact_mod_cast card_pos.mpr ⟨k, hk⟩
  have lo := Real.log_le_log (Real.exp_pos _) lower
  have hi := Real.log_le_log ((Real.exp_pos _).trans_le lower) upper
  rw [Real.log_exp] at lo
  rw [Real.log_mul hcard.ne' (Real.exp_ne_zero _), Real.log_exp] at hi
  unfold F
  constructor
  · exact (le_div_iff₀ hb).mpr (by linarith)
  · calc
      _ ≤ (Real.log A.card + β * m) / β := div_le_div_of_nonneg_right hi hb.le
      _ = _ := by rw [add_div, mul_div_cancel_left₀ _ hb.ne', add_comm]

theorem temperature_screen {m f l δ β τ x : ℝ} (hd : 0 < δ) (hb : 0 < β)
    (ht : l / δ ≤ β) (hf : m ≤ f) (hu : f ≤ m + l / β) :
    f ≤ m + δ ∧ (m - τ ≤ x → f - τ - δ ≤ x) ∧ (f - τ ≤ x → m - τ ≤ x) := by
  have h : l / β ≤ δ := (div_le_iff₀ hb).mpr (by linarith [(div_le_iff₀ hd).mp ht])
  exact ⟨by linarith, fun _ => by linarith, fun _ => by linarith⟩

theorem lse_permutation (β : ℝ) {τ : ℝ} (ht : 0 < τ) :
    F univ (![0, -(2 * τ)] : Fin 2 → ℝ) β =
      F univ (![-(2 * τ), 0] : Fin 2 → ℝ) β ∧
    (0 : Fin 2) ∈ H univ (![0, -(2 * τ)] : Fin 2 → ℝ) 0 τ ∧
    (0 : Fin 2) ∉ H univ (![-(2 * τ), 0] : Fin 2 → ℝ) 0 τ := by
  constructor
  · simp [F, Fin.sum_univ_two, add_comm]
  · simp [H, ht.le]
    linarith

/-! ## Sharing and screening within one KV owner -/

private theorem sibling_subset [DecidableEq ι] (S : Fin 12 → Finset ι) (h : Fin 12) :
    S h ⊆ U S := subset_biUnion_of_mem S (mem_univ h)

theorem union_reads [DecidableEq ι] (S : Fin 12 → Finset ι) :
    (U S).card ≤ ∑ h, (S h).card ∧
    (∑ h, (S h).card) ≤ 12 * (U S).card := by
  refine ⟨card_biUnion_le, ?_⟩
  simpa using sum_le_sum (s := univ) fun h _ => card_le_card (sibling_subset S h)

theorem full_reuse_iff [DecidableEq ι] (S : Fin 12 → Finset ι) :
    (∑ h, (S h).card) = 12 * (U S).card ↔ ∀ h, S h = U S := by
  have bound (h : Fin 12) (_ : h ∈ univ) := card_le_card (sibling_subset S h)
  have count : (∑ _h : Fin 12, (U S).card) = 12 * (U S).card := by simp
  rw [← count, sum_eq_sum_iff_of_le bound]
  exact ⟨fun he h => eq_of_subset_of_card_le (sibling_subset S h) (he h (mem_univ h)).ge,
    fun he h _ => congrArg card (he h)⟩

theorem scan_crossover (b f a u e : ℝ) :
    b * u + f * (12 * u) + a < b * e + f * e ↔ a + f * (12 * u - e) < b * (e - u) := by
  constructor <;> intro h <;> linarith only [h]

theorem union_screen [DecidableEq ι] (A : Finset ι) (s : Fin 12 → ι → ℝ)
    (m : Fin 12 → ℝ) (τ : ℝ) (j : ι) :
    j ∈ U (fun h => H A (s h) (m h) τ) ↔
    j ∈ A ∧ ∃ h, -τ ≤ s h j - m h := by
  simp only [U, mem_biUnion, mem_univ, true_and, H, mem_filter]
  constructor
  · rintro ⟨h, hj, hs⟩
    exact ⟨hj, h, by linarith⟩
  · rintro ⟨hj, h, hs⟩
    exact ⟨h, hj, by linarith⟩

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem group_norm_bound (u : Fin 12 → E) (k : E) :
    univ.sup' univ_nonempty (fun h => ⟪u h, k⟫_ℝ) ≤
    univ.sup' univ_nonempty (fun h => ‖u h‖ * ‖k‖) :=
  sup'_mono_fun fun h _ => real_inner_le_norm (u h) k

theorem projected_envelope (u r : Fin 12 → E) (k kperp : E)
    (t σ : Fin 12 → ℝ)
    (hs : ∀ h, ⟪u h, k⟫_ℝ = t h + ⟪r h, kperp⟫_ℝ)
    (hr : ∀ h, ‖r h‖ ≤ σ h) :
    ∀ h, ⟪u h, k⟫_ℝ ≤ min (‖u h‖ * ‖k‖) (t h + σ h * ‖kperp‖) := by
  intro h
  refine le_min (real_inner_le_norm _ _) ?_
  rw [hs h]
  gcongr
  exact (real_inner_le_norm _ _).trans
    (mul_le_mul_of_nonneg_right (hr h) (norm_nonneg _))

/-! ## Hybrid sampling and work crossovers -/

theorem hybrid_acceptance {a b c L : ℝ} (ha : 0 < a) (hc : 0 ≤ c)
    (hL : 0 ≤ L) (hl : Real.exp (-L) * c ≤ b) (hu : b ≤ c) :
    Real.exp (-L) ≤ (a + b) / (a + c) ∧ (a + b) / (a + c) ≤ 1 := by
  have den := add_pos_of_pos_of_nonneg ha hc
  have hexp : Real.exp (-L) ≤ 1 := Real.exp_le_one_iff.mpr (neg_nonpos.mpr hL)
  constructor
  · apply (le_div_iff₀ den).mpr
    linarith only [mul_le_mul_of_nonneg_right hexp ha.le, hl]
  · exact (div_le_one den).mpr (by linarith)

theorem spread_work {n : ℝ} (hn : 1 < n) (L : ℝ) :
    n ^ (1 + min (L / Real.log n) 1 : ℝ) = n * min (Real.exp L) n := by
  have hn₀ := zero_lt_one.trans hn
  have mono : Monotone (fun x : ℝ => n ^ x) := fun _ _ => Real.rpow_le_rpow_of_exponent_le hn.le
  have hpow : n ^ (L / Real.log n) = Real.exp L := by
    rw [Real.rpow_def_of_pos hn₀]
    congr 1
    field_simp [(Real.log_pos hn).ne']
  rw [Real.rpow_add hn₀, mono.map_min, Real.rpow_one, hpow]

theorem dense_crossover {n d : ℝ} (hn : 0 < n) :
    n ^ (2.99942 : ℝ) < n ^ 2 * d ↔ n ^ (0.99942 : ℝ) < d := by
  rw [show (2.99942 : ℝ) = 2 + 0.99942 by norm_num, Real.rpow_add hn, Real.rpow_two]
  exact mul_lt_mul_iff_right₀ (sq_pos_of_pos hn)

theorem saving_threshold {n c : ℝ} (hn : 0 < n) (hc : 0 < c) :
    c < n ^ (29 / 50000 : ℝ) ↔ c ^ (50000 / 29 : ℝ) < n := by
  rw [show (29 / 50000 : ℝ) = (50000 / 29 : ℝ)⁻¹ by norm_num]
  exact Real.lt_rpow_inv_iff_of_pos hc.le hn.le (by norm_num)

/-! ## Open temporal cuts -/

theorem swap_singlet (i j : Bool × Bool) :
    (if i = j.swap then (1 : ℝ) else 0) =
    (if i = j then 1 else 0) - 2 * (sg i * sg j / 2) := by
  rcases i with ⟨i₁, i₂⟩
  rcases j with ⟨j₁, j₂⟩
  cases i₁ <;> cases i₂ <;> cases j₁ <;> cases j₂ <;> norm_num [sg, Prod.swap]

theorem identity_middle_zero {n : ℕ} :
    (1 : Matrix (Fin n ⊕ Fin n) (Fin n ⊕ Fin n) ℝ).submatrix
      Sum.inr Sum.inl = (0 : Matrix (Fin n) (Fin n) ℝ) := by
  ext i j
  simp [Matrix.submatrix_apply]

theorem vandermonde_cut_rank {n : ℕ} (a b x : Fin n → ℝ)
    (ha : ∀ i, a i ≠ 0) (hb : ∀ j, b j ≠ 0) (hx : Function.Injective x) :
    (Matrix.of fun i j => a i * (b j * Matrix.vandermonde x i j)).rank = n := by
  refine (Matrix.rank_of_det_ne_zero ?_).trans (Fintype.card_fin n)
  change (Matrix.of fun i j =>
    a i * (Matrix.of fun k l => b l * Matrix.vandermonde x k l) i j).det ≠ 0
  rw [Matrix.det_mul_column, Matrix.det_mul_row]
  exact mul_ne_zero (prod_ne_zero_iff.mpr fun i _ => ha i)
    (mul_ne_zero (prod_ne_zero_iff.mpr fun j _ => hb j) (Matrix.det_vandermonde_ne_zero_iff.mpr hx))

theorem cut_bond_lower {n r : ℕ} (C : Matrix (Fin n) (Fin n) ℝ)
    (P : Matrix (Fin n) (Fin r) ℝ) (Q : Matrix (Fin r) (Fin n) ℝ)
    (hf : C = P * Q) (hr : C.rank = n) : n ≤ r := by
  rw [← hr, hf]
  exact (Matrix.rank_mul_le_left P Q).trans (Matrix.rank_le_width P)

theorem cut_margin {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ)
    (x : Fin n → ℝ) (k : Fin n) (hk : |x k| = 1)
    (hs : ∀ j, |x j| ≤ 1) :
    |A k k| - (∑ j ∈ univ.erase k, |A k j|) ≤ |∑ j, A k j * x j| := by
  let off := ∑ j ∈ univ.erase k, A k j * x j
  have bound : |off| ≤ ∑ j ∈ univ.erase k, |A k j| := by
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_)
    rw [abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) (hs j)
  have diag : |A k k * x k| = |A k k| := by rw [abs_mul, hk, mul_one]
  have triangle := abs_sub_abs_le_abs_sub (A k k * x k) (-off)
  rw [abs_neg, sub_neg_eq_add, add_comm, diag] at triangle
  rw [← univ.sum_erase_add (fun j => A k j * x j) (mem_univ k)]
  linarith only [triangle, bound]

end

end MLResearch.GQATropicalLopsidedAndTensorCuts
