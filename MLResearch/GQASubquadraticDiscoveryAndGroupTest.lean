/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GQAHybridNearLinearAndLlaminar

/-!
# Certified subquadratic GQA discovery and group testing

A shared cone bounds sibling logits on a block of keys. A disjoint frontier then
bounds omitted softmax mass, while score and token-ID cutoffs certify heavy-token
and top-K exclusions. The descriptor count depends on the number of competitive
nodes at each level.

For nonnegative scores, disjunct tests recover the spikes when the total background
is below the test threshold. Column overlaps certify disjunctness, while column
collisions and cancellation before rectification explain two limits of pooling.
The final identities account for the pool payload and the cost of visiting a tree.
-/

namespace MLResearch.GQASubquadraticDiscoveryAndGroupTest

open Finset

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι β : Type*}

/-- Directional support at the cone center and the query radius bound a sibling logit. -/
theorem cone_guard (u v k μ : E) (ρ δ R : ℝ)
    (hs : inner ℝ v (k - μ) ≤ ρ) (hq : ‖u - v‖ ≤ δ) (hk : ‖k‖ ≤ R) :
    inner ℝ u k ≤ inner ℝ v μ + ρ + δ * R := by
  have h := (real_inner_le_norm (u - v) k).trans
    (mul_le_mul hq hk (norm_nonneg _) ((norm_nonneg _).trans hq))
  rw [inner_sub_left] at h
  rw [inner_sub_right] at hs
  linarith

/-- A query assigned to one of the cones uses that center's support and radius. -/
theorem subcone_guard {C : ℕ} (center : Fin C → E) (ρ δ : Fin C → ℝ)
    (c : Fin C) (u k μ : E) (R : ℝ) (hs : inner ℝ (center c) (k - μ) ≤ ρ c)
    (hq : ‖u - center c‖ ≤ δ c) (hk : ‖k‖ ≤ R) :
    inner ℝ u k ≤ inner ℝ (center c) μ + ρ c + δ c * R :=
  cone_guard u (center c) k μ (ρ c) (δ c) R hs hq hk

/-- A logit satisfying two upper bounds also satisfies their minimum. -/
theorem guarded_min {s U V : ℝ} (hu : s ≤ U) (hv : s ≤ V) : s ≤ min U V :=
  le_min hu hv

/-- A uniform logit cap bounds the block's exponential mass by its size times the cap weight. -/
theorem block_mass (B : Finset ι) (s : ι → ℝ) (U : ℝ)
    (h : ∀ j ∈ B, s j ≤ U) :
    ∑ j ∈ B, Real.exp (s j) ≤ (B.card : ℝ) * Real.exp U := by
  calc
    _ ≤ ∑ _j ∈ B, Real.exp U := sum_le_sum fun j hj => Real.exp_le_exp.mpr (h j hj)
    _ = _ := by simp

/-- The mass of a disjoint union is bounded by the sum of the individual block caps. -/
theorem forest_mass [DecidableEq ι] (F : Finset β) (B : β → Finset ι)
    (s : ι → ℝ) (U : β → ℝ) (hd : (F : Set β).PairwiseDisjoint B)
    (h : ∀ b ∈ F, ∀ j ∈ B b, s j ≤ U b) :
    ∑ j ∈ F.biUnion B, Real.exp (s j) ≤ ∑ b ∈ F, ((B b).card : ℝ) * Real.exp (U b) := by
  rw [sum_biUnion hd]
  exact sum_le_sum fun b hb => block_mass (B b) s (U b) (h b hb)

/-- Removing mass `t` shifts the mean by its original mass fraction times the mean difference. -/
theorem removal {z t : ℝ} (r q : ℝ) (h : z + t ≠ 0) :
    (z * r + t * q) / (z + t) - r = t / (z + t) * (q - r) := by
  field_simp
  ring

/-- A retained mass floor and an omitted mass cap bound the omitted fraction. -/
theorem fraction_cap {z t ℓ m : ℝ} (hℓ : 0 < ℓ) (hz : ℓ ≤ z)
    (ht : 0 ≤ t) (hm : t ≤ m) : t / (z + t) ≤ m / (ℓ + m) := by
  apply (div_le_div_iff₀ (add_pos_of_pos_of_nonneg (hℓ.trans_le hz) ht)
    (add_pos_of_pos_of_nonneg hℓ (ht.trans hm))).2
  nlinarith [mul_le_mul hm hz hℓ.le (ht.trans hm)]

/-- The value diameter and the two mass bounds certify the error after omission. -/
theorem omission {z t ℓ m r q D : ℝ} (hℓ : 0 < ℓ) (hz : ℓ ≤ z)
    (ht : 0 ≤ t) (hm : t ≤ m) (hd : |q - r| ≤ D) :
    |(z * r + t * q) / (z + t) - r| ≤ D * (m / (ℓ + m)) := by
  have hzt := add_pos_of_pos_of_nonneg (hℓ.trans_le hz) ht
  rw [removal r q hzt.ne', abs_mul, abs_of_nonneg (div_nonneg ht hzt.le), mul_comm D]
  exact mul_le_mul (fraction_cap hℓ hz ht hm) hd (abs_nonneg _)
    (div_nonneg (ht.trans hm) (add_nonneg hℓ.le (ht.trans hm)))

/-- Endpoint means zero and `D` attain the error bound when both mass bounds are tight. -/
theorem sharp {ℓ m D : ℝ} (hℓ : 0 < ℓ) (hm : 0 ≤ m) (hD : 0 ≤ D) :
    |(ℓ * 0 + m * D) / (ℓ + m) - 0| = D * (m / (ℓ + m)) := by
  rw [removal 0 D (add_pos_of_pos_of_nonneg hℓ hm).ne', sub_zero,
    abs_of_nonneg (by positivity), mul_comm]

/-- A score below the observed cutoff lies strictly below the true heavy-token threshold. -/
theorem threshold {s U a m τ : ℝ} (hs : s ≤ U) (hU : U < a - τ) (ha : a ≤ m) :
    s < m - τ := (hs.trans_lt hU).trans_le (sub_le_sub_right ha τ)

/-- A covering frontier below each head's cutoff excludes every remaining token for every head. -/
theorem frontier_stop {α : Type*} [DecidableEq ι] (F : Finset β) (B : β → Finset ι)
    (remaining : Finset ι) (s : α → ι → ℝ) (U : β → α → ℝ) (a m : α → ℝ) (τ : ℝ)
    (hcover : remaining ⊆ F.biUnion B) (hbound : ∀ b ∈ F, ∀ j ∈ B b, ∀ h, s h j ≤ U b h)
    (hcut : ∀ b ∈ F, ∀ h, U b h < a h - τ) (hbest : ∀ h, a h ≤ m h) :
    ∀ j ∈ remaining, ∀ h, s h j < m h - τ := by
  intro j hj h
  obtain ⟨b, hb, hjb⟩ := mem_biUnion.mp (hcover hj)
  exact threshold (hbound b hb j hjb h) (hcut b hb h) (hbest h)

/-- At least `K` visible witnesses at the boundary or higher outrank a strictly pruned score. -/
theorem kth_witness (visible kept : Finset ι) (s : ι → ℝ) {K : ℕ} {j : ι} {U t : ℝ}
    (hsub : kept ⊆ visible) (hK : K ≤ kept.card) (hw : ∀ i ∈ kept, t ≤ s i)
    (hs : s j ≤ U) (hcut : U < t) : K ≤ (visible.filter fun i => s j < s i).card := by
  apply hK.trans (card_le_card ?_)
  exact fun i hi => mem_filter.mpr ⟨hsub hi, (hs.trans_lt hcut).trans_le (hw i hi)⟩

/-- At an equal score cap, a smaller boundary ID wins against every possible descendant ID. -/
theorem tie_guard {s U t : ℝ} {idMin id boundary : ℕ} (hs : s ≤ U) (hid : idMin ≤ id)
    (hcut : U < t ∨ (U = t ∧ boundary < idMin)) :
    s < t ∨ (s = t ∧ boundary < id) := by
  rcases hcut with h | ⟨rfl, h⟩
  · exact Or.inl (hs.trans_lt h)
  · exact hs.lt_or_eq.imp_right fun he => ⟨he, h.trans_le hid⟩

/-- One root read plus the children tested at expanded nodes costs at most `1 + B * H * W`. -/
theorem width_charge (expanded : Finset β) (children : β → ℕ) {B H W : ℕ}
    (hcount : expanded.card ≤ H * W) (hfan : ∀ b ∈ expanded, children b ≤ B) :
    1 + ∑ b ∈ expanded, children b ≤ 1 + B * H * W := by
  apply Nat.add_le_add_left
  calc
    _ ≤ ∑ _b ∈ expanded, B := sum_le_sum hfan
    _ = B * expanded.card := by simp [Nat.mul_comm]
    _ ≤ B * (H * W) := Nat.mul_le_mul_left B hcount
    _ = _ := by rw [Nat.mul_assoc]

/-- A private row avoiding the spikes supplies a negative test for each outsider. -/
theorem private_neg (row : β → Finset ι) (P : Finset ι) (y : β → ℝ) (H : ℝ)
    (hpriv : ∀ i ∉ P, ∃ r, i ∈ row r ∧ Disjoint (row r) P)
    (hclean : ∀ r, Disjoint (row r) P → y r < H) :
    ∀ i ∉ P, ∃ r, i ∈ row r ∧ y r < H := by
  intro i hi
  obtain ⟨r, hir, hr⟩ := hpriv i hi
  exact ⟨r, hir, hclean r hr⟩

/-- A row of nonnegative scores tests positive whenever it contains a spike of height at least `H`. -/
theorem spike_row (R : Finset ι) (x : ι → ℝ) {i : ι} {H : ℝ}
    (hx : ∀ j ∈ R, 0 ≤ x j) (hi : i ∈ R) (hspike : H ≤ x i) :
    H ≤ ∑ j ∈ R, x j := hspike.trans (single_le_sum hx hi)

/-- A row contained in the background tests negative when total background mass is below threshold. -/
theorem clean_row (R background : Finset ι) (x : ι → ℝ) {η H : ℝ}
    (hsub : R ⊆ background) (hx : ∀ j ∈ background, 0 ≤ x j)
    (hbg : ∑ j ∈ background, x j ≤ η) (hgap : η < H) : ∑ j ∈ R, x j < H := by
  exact (sum_le_sum_of_subset_of_nonneg hsub fun j hj _ => hx j hj).trans_lt (hbg.trans_lt hgap)

/-- Under a strict total-background gap, all incident disjunct tests are positive exactly at spikes. -/
theorem disjunct_decode [Fintype ι] [DecidableEq ι] (row : β → Finset ι) (P : Finset ι)
    (x : ι → ℝ) {H η : ℝ} (hx : ∀ j, 0 ≤ x j) (hspike : ∀ i ∈ P, H ≤ x i)
    (hbg : ∑ j ∈ univ \ P, x j ≤ η) (hgap : η < H)
    (hpriv : ∀ i ∉ P, ∃ r, i ∈ row r ∧ Disjoint (row r) P) (i : ι) :
    i ∈ P ↔ ∀ r, i ∈ row r → H ≤ ∑ j ∈ row r, x j := by
  constructor
  · exact fun hi r hir => spike_row (row r) x (fun j _ => hx j) hir (hspike i hi)
  · intro hpos
    by_contra hi
    have hclean (r : β) (hr : Disjoint (row r) P) : ∑ j ∈ row r, x j < H := by
      apply clean_row (row r) (univ \ P) x _ (fun j _ => hx j) hbg hgap
      exact fun j hj => mem_sdiff.mpr ⟨mem_univ j, disjoint_left.mp hr hj⟩
    obtain ⟨r, hir, hneg⟩ := private_neg row P _ H hpriv hclean i hi
    exact (hpos r hir).not_gt hneg

/-- If the competitor overlaps cannot cover the target column, it has a private row. -/
theorem pairwise_private [DecidableEq β] (col : ι → Finset β) (P : Finset ι) (i : ι) (d : ℕ)
    (hover : ∀ j ∈ P, ((col i) ∩ (col j)).card ≤ d) (hweight : P.card * d < (col i).card) :
    ∃ r ∈ col i, ∀ j ∈ P, r ∉ col j := by
  classical
  by_contra! hcover
  have hsub : col i ⊆ P.biUnion (fun j => col i ∩ col j) := by
    intro r hr
    obtain ⟨j, hj, hrj⟩ := hcover r hr
    exact mem_biUnion.mpr ⟨j, hj, mem_inter.mpr ⟨hr, hrj⟩⟩
  exact hweight.not_ge ((card_le_card hsub).trans (card_biUnion_le_card_mul _ _ d hover))

/-- Pooling integer scores one and minus one before rectification loses one unit of mass. -/
theorem relu_cancel :
    max 0 ((1 : ℤ) + (-1)) = 0 ∧ max 0 (1 : ℤ) + max 0 (-1 : ℤ) = 1 := by decide

/-- Swapping keys at identical measurement columns preserves every vector-valued row sum. -/
theorem collision {V : Type*} [AddCommMonoid V] [Module ℝ V] [Fintype ι]
    (M : β → ι → ℝ) (key : ι → V) (i j : ι) (heq : ∀ r, M r i = M r j) (r : β) :
    open scoped Classical in
    (∑ k, M r k • key (Equiv.swap i j k)) = ∑ k, M r k • key k := by
  classical
  have hcol (k : ι) : M r k = M r (Equiv.swap i j k) := by
    by_cases hi : k = i
    · simpa [hi] using heq r
    by_cases hj : k = j
    · simpa [hj] using (heq r).symm
    · rw [Equiv.swap_apply_of_ne_of_ne hi hj]
  calc
    _ = ∑ k, M r (Equiv.swap i j k) • key (Equiv.swap i j k) :=
      sum_congr rfl fun k _ => congrArg (· • key (Equiv.swap i j k)) (hcol k)
    _ = _ := Equiv.sum_comp (Equiv.swap i j) (fun k => M r k • key k)

/-- The spike-bucket lower endpoint reaches the empty-bucket upper endpoint at the stated gap. -/
theorem interval_overlap (Δ b a : ℝ) :
    Δ - (b - 1) * a ≤ b * a ↔ Δ ≤ (2 * b - 1) * a := by constructor <;> intro h <;> linarith

/-- Averaging the two possible sign updates gives the second- and fourth-moment recurrences. -/
theorem sign_moment_step (w a : ℝ) :
    ((w + a) ^ 2 + (w - a) ^ 2) / 2 = w ^ 2 + a ^ 2 ∧
    ((w + a) ^ 4 + (w - a) ^ 4) / 2 = w ^ 4 + 6 * w ^ 2 * a ^ 2 + a ^ 4 := by
  constructor <;> ring

/-- Equal differences to a common anchor preserve every strict pairwise ranking. -/
theorem contrasts (s t : ι → ℝ) (anchor : ι) (h : ∀ k, s k - s anchor = t k - t anchor)
    (i j : ι) : s i < s j ↔ t i < t j := by
  have hi := h i
  have hj := h j
  constructor <;> intro hlt <;> linarith

/-- A 128-wide FP32 pool uses 512 bytes, and two owners' FP16 keys and values use 2048 per token. -/
theorem payload : 128 * 4 = (512 : ℕ) ∧ 2 * 2 * 256 * 2 = (2048 : ℕ) := by decide

/-- Counting the root and each internal node's children determines the number of leaves. -/
theorem edge_count {B J I : ℕ} (hB : 0 < B) (hedges : B * J + 1 = I + J) :
    (B - 1) * J + 1 = I := by
  rw [Nat.sub_mul, Nat.one_mul]
  have := Nat.le_mul_of_pos_left J hB
  omega

/-- Tree evaluation saves work exactly when descriptor cost fits below the skipped leaf cost. -/
theorem crossover (f c L A I : ℝ) : f * L + c * A < f * I ↔ c * A < f * (I - L) := by
  rw [mul_sub]
  constructor <;> intro h <;> linarith

/-- With equal prices, exhaustive tree evaluation adds the internal-to-leaf count ratio. -/
theorem flat_cost {f I : ℝ} (J : ℝ) (hf : 0 < f) (hI : 0 < I) :
    (f * I + f * J) / (f * I) = 1 + J / I := by
  field_simp

end MLResearch.GQASubquadraticDiscoveryAndGroupTest
