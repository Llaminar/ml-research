/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-!
# Two-sided exact selection and finite-depth index-score enclosures
-/

namespace MLResearch.QSACertifiedQuantizedIndex

open Finset

/-- Bounds on one distinct packed score/ID priority for each visible ID. -/
structure Bands where
  /-- Form priority bands from their lower and upper bounds. -/
  mk ::
  /-- Lower bound in the comparison order. -/
  lo : ℕ → ℕ
  /-- Upper bound in the comparison order. -/
  hi : ℕ → ℕ

/-- Count distinct other IDs whose comparison priority can exceed the candidate's. -/
def ahead (U : Finset ℕ) (left right : ℕ → ℕ) (i : ℕ) : ℕ :=
  (U.filter fun j => j ≠ i ∧ right i < left j).card

/-- Candidate membership forced by the upper rank bound. -/
def DefIn (U : Finset ℕ) (B : Bands) (k : ℕ) : Finset ℕ :=
  U.filter fun i => ahead U B.hi B.lo i < k

/-- Candidate exclusion forced by the lower rank bound. -/
def DefOut (U : Finset ℕ) (B : Bands) (k : ℕ) : Finset ℕ :=
  U.filter fun i => k ≤ ahead U B.lo B.hi i

/-- IDs requiring more planes or the native scorer. -/
def Ambig (U : Finset ℕ) (B : Bands) (k : ℕ) : Finset ℕ :=
  U \ (DefIn U B k ∪ DefOut U B k)

/-- Reference membership in a unique priority order, including short rows. -/
def winners (U : Finset ℕ) (s : ℕ → ℕ) (k : ℕ) : Finset ℕ :=
  U.filter fun i => ahead U s s i < k

private theorem ahead_mono (U : Finset ℕ) (a b c d : ℕ → ℕ) (i : ℕ)
    (h : ∀ j ∈ U, a j ≤ c j) (hi : d i ≤ b i) : ahead U a b i ≤ ahead U c d i := by
  apply card_le_card
  intro j hj
  obtain ⟨hu, hn, ht⟩ := mem_filter.mp hj
  exact mem_filter.mpr ⟨hu, hn, lt_of_le_of_lt hi (lt_of_lt_of_le ht (h j hu))⟩

/-- Every definite decision is correct for every native realization inside the bands. -/
theorem definite_sound (U : Finset ℕ) (B : Bands) (s : ℕ → ℕ) (k : ℕ)
    (hl : ∀ i ∈ U, B.lo i ≤ s i) (hh : ∀ i ∈ U, s i ≤ B.hi i) :
    DefIn U B k ⊆ winners U s k ∧ Disjoint (DefOut U B k) (winners U s k) := by
  constructor
  · intro i hi
    obtain ⟨hu, hm⟩ := mem_filter.mp hi
    exact mem_filter.mpr ⟨hu, lt_of_le_of_lt (ahead_mono U _ _ _ _ i hh (hl i hu)) hm⟩
  · apply disjoint_left.mpr
    intro i ho hw
    obtain ⟨hu, hm⟩ := mem_filter.mp ho
    exact (Nat.not_lt_of_ge (hm.trans (ahead_mono U _ _ _ _ i hl (hh i hu)))) (mem_filter.mp hw).2

/-- If only ambiguous IDs compete for the remaining slots, the reconstructed set is exact. -/
theorem recover_partition (U I O A W T : Finset ℕ) (s : ℕ → ℕ)
    (ha : A = U \ (I ∪ O)) (hw : W ⊆ U) (ht : T ⊆ U)
    (iw : I ⊆ W) (it : I ⊆ T) (ow : Disjoint O W) (ot : Disjoint O T)
    (size : T.card = W.card)
    (refCut : ∀ x ∈ W, ∀ y ∈ U, y ∉ W → s y < s x)
    (ambCut : ∀ x ∈ T, x ∈ A → ∀ y ∈ A, y ∉ T → s y < s x) : T = W := by
  apply eq_of_subset_of_card_le _ size.ge
  intro x hx
  by_contra hxw
  have hn : ¬ W ⊆ T := fun h => hxw ((eq_of_subset_of_card_le h size.le) ▸ hx)
  obtain ⟨y, hy, hyt⟩ := not_subset.mp hn
  have ax : x ∈ A := by
    rw [ha, mem_sdiff, mem_union]
    exact ⟨ht hx, fun h => h.elim (fun h => hxw (iw h)) (fun h => disjoint_left.mp ot h hx)⟩
  have ay : y ∈ A := by
    rw [ha, mem_sdiff, mem_union]
    exact ⟨hw hy, fun h => h.elim (fun h => hyt (it h)) (fun h => disjoint_left.mp ow h hy)⟩
  exact lt_asymm (refCut y hy x (ht hx) hxw) (ambCut x hx ax y ay hyt)

/-- Refinement by interval intersection can only shrink the unresolved set. -/
theorem refinement_dominates (U : Finset ℕ) (B C : Bands) (k : ℕ)
    (hl : ∀ i ∈ U, B.lo i ≤ C.lo i) (hh : ∀ i ∈ U, C.hi i ≤ B.hi i) :
    Ambig U C k ⊆ Ambig U B k := by
  intro i hi
  obtain ⟨hu, hc⟩ := mem_sdiff.mp hi
  apply mem_sdiff.mpr
  refine ⟨hu, fun hb => hc ?_⟩
  rcases mem_union.mp hb with h | h
  · exact mem_union_left _ (mem_filter.mpr ⟨hu,
      lt_of_le_of_lt (ahead_mono U _ _ _ _ i hh (hl i hu)) (mem_filter.mp h).2⟩)
  · exact mem_union_right _ (mem_filter.mpr ⟨hu,
      (mem_filter.mp h).2.trans (ahead_mono U _ _ _ _ i hl (hh i hu))⟩)

/-- Sum of ReLUs for one four-head query. -/
noncomputable def reluSum (x : Fin 4 → ℝ) : ℝ := ∑ i, max 0 (x i)

/-- Sum of the chosen head dots. -/
noncomputable def subsetDot (A : Finset (Fin 4)) (x : Fin 4 → ℝ) : ℝ :=
  ∑ i, if i ∈ A then x i else 0

/-- Masks allowed by strictly positive lower and nonpositive upper head bounds. -/
def allowed (l h : Fin 4 → ℝ) (A : Finset (Fin 4)) : Prop :=
  (∀ i, 0 < l i → i ∈ A) ∧ (∀ i, h i ≤ 0 → i ∉ A)

/-- An attaining mask survives sign filtering and dominates every subset dot. -/
theorem sign_filtered_max (x l h : Fin 4 → ℝ)
    (hl : ∀ i, l i ≤ x i) (hh : ∀ i, x i ≤ h i) :
    ∃ A, allowed l h A ∧ subsetDot A x = reluSum x ∧
      ∀ B, subsetDot B x ≤ reluSum x := by
  classical
  let A := univ.filter fun i => 0 < x i
  refine ⟨A, ⟨fun i hi => by simpa [A] using hi.trans_le (hl i),
    fun i hi => by simpa [A] using (hh i).trans hi⟩, ?_, ?_⟩
  · apply sum_congr rfl
    intro i _
    by_cases hp : 0 < x i
    · simp [A, hp, max_eq_right hp.le]
    · simp [A, hp, max_eq_left (le_of_not_gt hp)]
  · intro B
    apply sum_le_sum
    intro i _
    split <;> simp

/-- Lower and upper subset supports enclose the score using only feasible masks. -/
theorem subset_enclosure (x l h : Fin 4 → ℝ) (L H : ℝ)
    (hl : ∀ i, l i ≤ x i) (hh : ∀ i, x i ≤ h i)
    (upper : ∀ A, allowed l h A → subsetDot A x ≤ H)
    (lower : ∃ A, L ≤ subsetDot A x) : L ≤ reluSum x ∧ reluSum x ≤ H := by
  obtain ⟨A, ha, he, allLe⟩ := sign_filtered_max x l h hl hh
  obtain ⟨B, hb⟩ := lower
  exact ⟨hb.trans (allLe B), he ▸ upper A ha⟩

/-- Signed coordinate residuals enclose each subset's dot around its proxy. -/
theorem residual_enclosure {d : ℕ} (v k p rad : Fin d → ℝ)
    (hr : ∀ j, |k j-p j| ≤ rad j) :
    |(∑ j, v j*k j) - ∑ j, v j*p j| ≤ ∑ j, |v j| * rad j := by
  rw [← sum_sub_distrib]
  apply (abs_sum_le_sum_abs ..).trans
  apply sum_le_sum
  intro j _
  rw [← mul_sub, abs_mul]
  exact mul_le_mul_of_nonneg_left (hr j) (abs_nonneg _)

/-- For a positive dimension, a per-key peak capped by the crest factor gives a
dimension-free squared ℓ₂ residual bound. Summing the squared half-step error over the
coordinates contributes a factor of `d`, which the crest bound absorbs. -/
theorem quant_residual_l2_bound {d : ℕ} (_hd : 0 < d) (k e : Fin d → ℝ)
    (crest peak M : ℝ) (_hcrest : 0 ≤ crest) (hpeak : 0 ≤ peak) (hM : 0 < M)
    (_hkey : ∀ j, |k j| ≤ peak)
    (hcrestPeak : (d : ℝ) * peak ^ 2 ≤ crest ^ 2 * ∑ i, (k i) ^ 2)
    (herr : ∀ j, |e j| ≤ peak / (2 * M)) :
    (∑ j, (e j) ^ 2) ≤ (crest / (2 * M)) ^ 2 * ∑ i, (k i) ^ 2 := by
  have hstep : 0 ≤ peak / (2 * M) := div_nonneg hpeak (by positivity)
  calc
    (∑ j, (e j) ^ 2) ≤ ∑ _j : Fin d, (peak / (2 * M)) ^ 2 := by
      apply sum_le_sum
      intro j _
      simpa only [sq_abs] using (sq_le_sq₀ (abs_nonneg _) hstep).2 (herr j)
    _ = (d : ℝ) * (peak / (2 * M)) ^ 2 := by simp
    _ = ((d : ℝ) * peak ^ 2) / (2 * M) ^ 2 := by rw [div_pow, mul_div_assoc]
    _ ≤ (crest ^ 2 * ∑ i, (k i) ^ 2) / (2 * M) ^ 2 :=
      div_le_div_of_nonneg_right hcrestPeak (sq_nonneg _)
    _ = (crest / (2 * M)) ^ 2 * ∑ i, (k i) ^ 2 := by rw [div_pow]; ring

/-- At the crest cap of four, the INT8 relative ℓ₂ radius is below 0.016.
The 0.68 radius of the contiguous 16-block page ball exceeds 42 times the INT8
radius bound and twice the INT4 radius bound. -/
theorem quant_beats_page_ball :
    (4 / (2 * 127 : ℝ)) < (16 : ℝ) / 1000 ∧
    (4 / (2 * 127 : ℝ)) * 42 < (68 : ℝ) / 100 ∧
    (4 / (2 * 7 : ℝ)) * 2 < (68 : ℝ) / 100 := by
  norm_num

/-- Depth invariant for a rounded expression with absolute product mass m. -/
def Close (u : ℝ) (n : ℕ) (x y m : ℝ) : Prop :=
  |x| ≤ m ∧ |y-x| ≤ ((1+u)^n-1)*m

/-- An exact product leaf starts at depth zero, including a fused multiply input. -/
theorem exact_leaf (u x : ℝ) : Close u 0 x x |x| := by simp [Close]

/-- One rounded sum after two children of common depth, including an FMA addend. -/
theorem rounded_add {u x y m a b t z : ℝ} {n : ℕ} (hu : 0 ≤ u)
    (h₁ : Close u n x y m) (h₂ : Close u n a b t)
    (hr : |z-(y+b)| ≤ u*|y+b|) : Close u (n+1) (x+a) z (m+t) := by
  obtain ⟨hx, hxy⟩ := h₁
  obtain ⟨ha, hab⟩ := h₂
  have hs : |(y+b)-(x+a)| ≤ ((1+u)^n-1)*(m+t) := by
    rw [show y+b-(x+a) = (y-x)+(b-a) by ring]
    exact (abs_add_le ..).trans (by nlinarith)
  have hbase := (abs_add_le x a).trans (add_le_add hx ha)
  have hm : |y+b| ≤ (1+u)^n*(m+t) := by
    calc
      _ = |((y+b)-(x+a))+(x+a)| := by ring_nf
      _ ≤ _ := (abs_add_le ..).trans (by nlinarith)
  refine ⟨hbase, ?_⟩
  calc
    |z-(x+a)| = |(z-(y+b))+((y+b)-(x+a))| := by ring_nf
    _ ≤ _ := (abs_add_le ..).trans (by rw [pow_succ]; nlinarith [mul_le_mul_of_nonneg_left hm hu])

/-- Padding a shorter path to the depth of the reduction level is sound. -/
theorem close_pad {u x y m : ℝ} {n : ℕ} (hu : 0 ≤ u) (h : Close u n x y m) :
    Close u (n+1) x y m := by
  refine ⟨h.1, h.2.trans ?_⟩
  have hm := (abs_nonneg x).trans h.1
  have hp : 0 ≤ (1+u)^n := by positivity
  rw [pow_succ]
  nlinarith [mul_nonneg (mul_nonneg hp hu) hm]

/-- ReLU leaves the depth unchanged and preserves the absolute mass budget. -/
theorem close_relu {u x y m : ℝ} {n : ℕ} (h : Close u n x y m) :
    Close u n (max x 0) (max y 0) m := by
  refine ⟨?_, (abs_max_sub_max_le_abs y x 0).trans h.2⟩
  rcases le_total x 0 with hp | hp
  · simpa [max_eq_right hp] using (abs_nonneg x).trans h.1
  · simpa [max_eq_left hp] using h.1

/-- Exact multiplication by the stored positive scale preserves the invariant. -/
theorem close_scale {u c x y m : ℝ} {n : ℕ} (hc : 0 ≤ c) (h : Close u n x y m) :
    Close u n (c*x) (c*y) (c*m) := by
  constructor
  · simpa [abs_mul, abs_of_nonneg hc] using mul_le_mul_of_nonneg_left h.1 hc
  · rw [← mul_sub, abs_mul, abs_of_nonneg hc, mul_left_comm]
    exact mul_le_mul_of_nonneg_left h.2 hc

/-- The GPU 4+5+4+1 depth envelope in the normal relative-error regime. -/
theorem gpu_gamma14 {x y m : ℝ} (h : Close ((2:ℝ)⁻¹^24) 14 x y m) :
    |y-x| ≤ (14*((2:ℝ)⁻¹^24)/(1-14*((2:ℝ)⁻¹^24)))*m := by
  apply h.2.trans
  apply mul_le_mul_of_nonneg_right _ ((abs_nonneg x).trans h.1)
  norm_num

/-- Ideal value, native value and absolute product mass at one arithmetic node. -/
structure Node where
  /-- Record an arithmetic node with its ideal value, native value and absolute product mass. -/
  mk ::
  /-- Result with exact real operations on prepared operands. -/
  ideal : ℝ
  /-- Result with the declared rounding schedule. -/
  native : ℝ
  /-- Sum of absolute product inputs, including any final positive scale. -/
  mass : ℝ

private noncomputable def leaf (x : ℝ) : Node := ⟨x,x,|x|⟩

private noncomputable def plus (R : ℝ → ℝ) (a b : Node) : Node :=
  ⟨a.ideal+b.ideal, R (a.native+b.native), a.mass+b.mass⟩

private noncomputable def posPart (a : Node) : Node := ⟨max a.ideal 0, max a.native 0, a.mass⟩

private noncomputable def chain (R : ℝ → ℝ) (f : ℕ → Node) : ℕ → Node
  | 0 => leaf 0
  | n+1 => plus R (chain R f n) (f n)

private noncomputable def shuffle (R : ℝ → ℝ) (f : ℕ → Node) : ℕ → ℕ → Node
  | 0, i => f i
  | n+1, i => plus R (shuffle R f n i) (shuffle R f n (i+16/2^n))

private noncomputable def head (R : ℝ → ℝ) (p : ℕ → ℝ) : Node :=
  posPart (shuffle R (fun i => chain R (fun j => leaf (p (i+32*j))) 4) 5 0)

/-- Four FMAs per lane, five shuffle adds, four head adds and the final rounded scale. -/
noncomputable def gpuProgram (R : ℝ → ℝ) (p : ℕ → ℕ → ℝ) (c : ℝ) : Node :=
  let a := chain R (fun h => head R (p h)) 4
  ⟨c*a.ideal, R (c*a.native), c*a.mass⟩

private theorem padded {u : ℝ} {x : Node} (hu : 0 ≤ u) {n : ℕ}
    (h : Close u n x.ideal x.native x.mass) (m : ℕ) :
    Close u (n+m) x.ideal x.native x.mass := by
  induction m with
  | zero => exact h
  | succ m ih => exact close_pad hu ih

private theorem chain_ok {u : ℝ} (hu : 0 ≤ u) (R : ℝ → ℝ) (hr : ∀ z, |R z-z| ≤ u * |z|)
    (f : ℕ → Node) (depth : ℕ) (hf : ∀ j, Close u depth (f j).ideal (f j).native (f j).mass)
    (n : ℕ) : let x := chain R f n; Close u (depth+n) x.ideal x.native x.mass := by
  induction n with
  | zero => simp [chain, leaf, Close]
  | succ n ih => exact rounded_add hu ih (padded hu (hf n) n) (hr _)

private theorem shuffle_ok {u : ℝ} (hu : 0 ≤ u) (R : ℝ → ℝ) (hr : ∀ z, |R z-z| ≤ u * |z|)
    (f : ℕ → Node) (d : ℕ) (hf : ∀ j, Close u d (f j).ideal (f j).native (f j).mass)
    (n i : ℕ) : let x := shuffle R f n i; Close u (d+n) x.ideal x.native x.mass := by
  induction n generalizing i with
  | zero => exact hf i
  | succ n ih => exact rounded_add hu (ih i) (ih _) (hr _)

/-- Kernel-schedule specialization. R can be extended by the identity off the admitted operands. -/
theorem gpu_program_enclosure (R : ℝ → ℝ) (p : ℕ → ℕ → ℝ) (c : ℝ) (hc : 0 ≤ c)
    (hr : ∀ z, |R z-z| ≤ ((2:ℝ)⁻¹^24) * |z|) :
    let a := gpuProgram R p c
    |a.native-a.ideal| ≤ (14*((2:ℝ)⁻¹^24)/(1-14*((2:ℝ)⁻¹^24)))*a.mass := by
  let u := (2:ℝ)⁻¹^24
  have hu : 0 ≤ u := by positivity
  have hh (h : ℕ) : let a := head R (p h); Close u 9 a.ideal a.native a.mass :=
    close_relu (shuffle_ok hu R hr _ 4 (fun _ =>
      chain_ok hu R hr _ 0 (fun _ => exact_leaf u _) 4) 5 0)
  let a := chain R (fun h => head R (p h)) 4
  have hs : Close u 13 a.ideal a.native a.mass := chain_ok hu R hr _ 9 hh 4
  have hz : Close u 13 0 0 0 := by simp [Close]
  have h := rounded_add hu (close_scale hc hs) hz (z := R (c*a.native)) (by simpa [u] using hr (c*a.native))
  apply gpu_gamma14
  simpa [gpuProgram, a, u] using h

/-- Two progressive payload stages save bytes precisely when they pay for all refining reads. -/
theorem progressive_bytes (n a b overhead : ℕ) :
    64*n + 64*a + 512*b + overhead < 512*n ↔ 64*a + 512*b + overhead < 448*n := by
  omega

/-- Native dot work avoided per row at the final ambiguity count. -/
theorem native_work (n b : ℕ) (hb : b ≤ n) : 512*n - 512*b = 512*(n-b) := by omega

/-- A signed high digit and an unsigned residual digit give an exact grouped integer dot. -/
theorem integer_planes {d : ℕ} (a high low : Fin d → ℤ) (base : ℤ) :
    (∑ i, a i*(base*high i+low i)) =
      base*(∑ i, a i*high i) + ∑ i, a i*low i := by
  rw [mul_sum, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  ring

/-- Quantizing both sides of a proxy dot incurs two residual terms at a common scale. -/
theorem two_operand_error (q k a b eqr ekr : ℝ) (hq : |q-a| ≤ eqr) (hk : |k-b| ≤ ekr) :
    |q*k-a*b| ≤ eqr*|k| + |a| * ekr := by
  rw [show q*k-a*b = (q-a)*k+a*(k-b) by ring]
  apply (abs_add_le ..).trans
  rw [abs_mul, abs_mul]
  exact add_le_add (mul_le_mul_of_nonneg_right hq (abs_nonneg _))
    (mul_le_mul_of_nonneg_left hk (abs_nonneg _))

/-- Each fixed positive or nonpositive sign removes an independent binary mask choice. -/
theorem sign_mask_count (F : Finset (Fin 4)) :
    F.powerset.card = 2^F.card ∧ (F.card < 4 → F.powerset.card < 16) := by
  rw [card_powerset]
  exact ⟨rfl, fun h => by interval_cases m : F.card <;> decide⟩

/-- Two order-statistic cutoffs implement conservative definite decisions in streamed batches. -/
theorem streamed_cutoffs (U : Finset ℕ) (B : Bands) (k tLo tHi : ℕ) (i : ℕ)
    (hi : i ∈ U) (hvalid : B.lo i ≤ B.hi i)
    (hlo : k ≤ (U.filter fun j => tLo ≤ B.lo j).card)
    (hhi : (U.filter fun j => tHi < B.hi j).card < k) :
    (tHi ≤ B.lo i → i ∈ DefIn U B k) ∧ (B.hi i < tLo → i ∈ DefOut U B k) := by
  constructor
  · intro h
    apply mem_filter.mpr
    refine ⟨hi, lt_of_le_of_lt (card_le_card ?_) hhi⟩
    intro j hj
    obtain ⟨hu, _, ht⟩ := mem_filter.mp hj
    exact mem_filter.mpr ⟨hu, h.trans_lt ht⟩
  · intro h
    apply mem_filter.mpr
    refine ⟨hi, hlo.trans (card_le_card ?_)⟩
    intro j hj
    obtain ⟨hu, ht⟩ := mem_filter.mp hj
    exact mem_filter.mpr ⟨hu, fun he => by subst j; omega, h.trans_le ht⟩

end MLResearch.QSACertifiedQuantizedIndex
