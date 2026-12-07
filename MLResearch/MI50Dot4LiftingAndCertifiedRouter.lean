/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.CarryCoalescingAndCertifiedHead
import MLResearch.CanonicalDecodeDAGAndExactMoE
import Mathlib.Analysis.Matrix.Normed

/-!
# Exact lifting and certified routing on MI50

The coarse integer centers enclose native split-K logits after charging the errors of both
graphs. Raw records retain their binary32 payload. Probability publication has its own wave64
graph and elementary-operation contracts. All timing statements use an equal-issue cost model.
-/

namespace MLResearch.MI50Dot4LiftingAndCertifiedRouter

open Finset
open scoped RealInnerProductSpace
open MoEPrefetchAndExactSuperaccumulators (integer_partial_sum_bound roundBinary32)
open CarryCoalescingAndCertifiedHead (orderedKeys record finiteValue packFinite rankedIDs)
open DistributedSamplingAndVocabBounds (tokenKey winnerKey)

/-- A real row with the Euclidean norm on its coordinates. -/
abbrev Row (n : ℕ) := EuclideanSpace ℝ (Fin n)

/-- Multiply signed integer codes by their shared real scale. -/
noncomputable def dequant {n : ℕ} (s : ℝ) (q : Fin n → ℤ) : Row n :=
  WithLp.toLp 2 fun i => s * (q i : ℝ)

/-- Both bilinear residual identities and the two-norm enclosure for arbitrary codes. -/
theorem router_bilinear_residual_enclosure {n : ℕ} (w h : Row n) (sw sh : ℝ)
    (qw qh : Fin n → ℤ) (δ ρ : ℝ) :
    let a := dequant sw qw
    let b := dequant sh qh
    let r := w - a
    let v := h - b
    ‖v‖ ≤ δ → ‖r‖ ≤ ρ →
    ⟪w, h⟫ - ⟪a, b⟫ = ⟪a, v⟫ + ⟪r, b⟫ + ⟪r, v⟫ ∧
    ⟪w, h⟫ - ⟪a, b⟫ = ⟪a, v⟫ + ⟪r, h⟫ ∧
    |⟪w, h⟫ - ⟪a, b⟫| ≤ ‖a‖ * δ + ρ * ‖h‖ := by
  intro a b r v hv hr
  have two : ⟪w, h⟫ - ⟪a, b⟫ = ⟪a, v⟫ + ⟪r, h⟫ := by
    simp only [r, v, inner_sub_left, inner_sub_right]; ring
  refine ⟨by simp only [r, v, inner_sub_left, inner_sub_right]; ring, two, ?_⟩
  rw [two]
  exact (abs_add_le ..).trans (add_le_add
    ((abs_real_inner_le_norm ..).trans (mul_le_mul_of_nonneg_left hv (norm_nonneg _)))
    ((abs_real_inner_le_norm ..).trans (mul_le_mul_of_nonneg_right hr (norm_nonneg _))))

/-- Block and lane addresses for a width-2560 row. -/
abbrev K32 := Fin 80 × Fin 32

/-- Concatenate 80 Euclidean blocks of width 32. -/
noncomputable def joinBlocks (x : Fin 80 → Row 32) : EuclideanSpace ℝ K32 :=
  WithLp.toLp 2 fun p => x p.1 p.2

private theorem acrossBlocks (x y : Fin 80 → Row 32) :
    ∑ g, ‖x g‖ * ‖y g‖ ≤ ‖joinBlocks x‖ * ‖joinBlocks y‖ := by
  have normJoin (f : Fin 80 → Row 32) : ‖joinBlocks f‖ = √(∑ g, ‖f g‖ ^ 2) := by
    rw [EuclideanSpace.norm_eq, Fintype.sum_prod_type]
    congr 1
    apply sum_congr rfl
    intro g _
    rw [EuclideanSpace.norm_eq, Real.sq_sqrt (sum_nonneg fun i _ => sq_nonneg _)]
    rfl
  rw [normJoin, normJoin]
  exact Real.sum_mul_le_sqrt_mul_sqrt ..

private theorem center_dot {n : ℕ} (s t : ℝ) (x y : Fin n → ℤ) :
    ⟪dequant s x, dequant t y⟫ = s * t * ((∑ i, x i * y i : ℤ) : ℝ) := by
  rw [PiLp.inner_apply]
  push_cast
  rw [mul_sum]
  exact sum_congr rfl fun i _ => by change (t * _) * (s * _) = _; ring

/-- Blockwise centers use exact integer dots. Cauchy–Schwarz on the 80 block norms compares
the resulting radius with the row radius for exactly the same approximants. -/
theorem router_k32_enclosure_le_row (w h : Fin 80 → Row 32) (sw sh : Fin 80 → ℝ)
    (qw qh : K32 → ℤ) :
    let a := fun g => dequant (sw g) (fun i => qw (g, i))
    let b := fun g => dequant (sh g) (fun i => qh (g, i))
    let r := w - a
    let v := h - b
    let C := ∑ g, sw g * sh g * ((∑ i, qw (g, i) * qh (g, i) : ℤ) : ℝ)
    let B := ∑ g, (‖a g‖ * ‖v g‖ + ‖r g‖ * ‖h g‖)
    |⟪joinBlocks w, joinBlocks h⟫ - C| ≤ B ∧
      B ≤ ‖joinBlocks a‖ * ‖joinBlocks v‖ + ‖joinBlocks r‖ * ‖joinBlocks h‖ ∧
      512 * 4 = (2048 : ℕ) ∧ 512 * 80 * 4 = (163840 : ℕ) := by
  intro a b r v C B
  have joinDot : ⟪joinBlocks w, joinBlocks h⟫ = ∑ g, ⟪w g, h g⟫ := by
    simp only [PiLp.inner_apply, Fintype.sum_prod_type]; rfl
  refine ⟨?_, ?_, rfl, rfl⟩
  · rw [joinDot]
    dsimp only [C]
    simp_rw [← center_dot, ← sum_sub_distrib]
    exact (abs_sum_le_sum_abs ..).trans (sum_le_sum fun g _ =>
      (router_bilinear_residual_enclosure (w g) (h g) (sw g) (sh g) _ _ _ _ le_rfl le_rfl).2.2)
  · exact (sum_add_distrib ..).le.trans (add_le_add (acrossBlocks a v) (acrossBlocks r h))

/-- A wrapping i32 accumulator, with one four-product integer increment per instruction. -/
def dot4Acc (p : ℕ → ℤ) : ℕ → BitVec 32
  | 0 => 0
  | n + 1 => dot4Acc p n + BitVec.ofInt 32 (p n)

private theorem acc_mod (p : ℕ → ℤ) (n : ℕ) :
    dot4Acc p n = BitVec.ofInt 32 (∑ j ∈ range n, p j) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [dot4Acc, ih, sum_range_succ, BitVec.ofInt_add]

/-- All subsets fit signed i32. Each instruction prefix sign-decodes to its integer sum,
including the complete 640-instruction fold. The K32 bound is inside the exact FP32 range. -/
theorem dot4_k2560_exact_i32 (x y : ℕ × Fin 4 → ℤ)
    (lanes : ∀ i, |x i| ≤ 128 ∧ |y i| ≤ 128) :
    let dot := fun I : Finset (ℕ × Fin 4) => ∑ i ∈ I, x i * y i
    let p := fun j => ∑ l, x (j, l) * y (j, l)
    (∀ I, I.card ≤ 2560 → |dot I| ≤ 41943040) ∧ (41943040 : ℤ) < 2^31-1 ∧
    (∀ I, I.card ≤ 2560 → (∀ i ∈ I, |x i| ≤ 127 ∧ |y i| ≤ 127) → |dot I| ≤ 41290240) ∧
    (∀ I, I.card ≤ 32 → |dot I| ≤ 524288) ∧ (524288 : ℤ) < 2^24 ∧
    (∀ I, I.card ≤ 32 → roundBinary32 (dot I) = dot I) ∧
    roundBinary32 (1041 * 127^2) = 16790288 ∧ (1041 * 127^2 : ℤ) = 16790289 ∧
    ∀ n ≤ 640, (dot4Acc p n).toInt = ∑ j ∈ range n, p j := by
  intro dot p
  have bound (I : Finset (ℕ × Fin 4)) := integer_partial_sum_bound I x y 128 128 (fun i _ => lanes i)
  refine ⟨fun I h => by dsimp [dot]; have := bound I; omega, by decide, ?_, ?_, by decide, ?_, by decide +kernel, by decide, ?_⟩
  · intro I h hs
    have := integer_partial_sum_bound I x y 127 127 hs
    dsimp [dot]; omega
  · intro I h
    have := bound I
    dsimp [dot]; omega
  · intro I hi
    apply CanonicalDecodeDAGAndExactMoE.signed_int8_dot_widths.2.2.2.2.2.2.2
    have h := bound I
    rw [← Int.natCast_natAbs] at h
    dsimp only [dot]
    omega
  · intro n hn
    have h := bound (range n ×ˢ univ)
    simp only [sum_product, card_product, card_range, card_univ, Fintype.card_fin] at h
    rw [abs_le] at h
    rw [acc_mod]
    apply BitVec.toInt_ofInt_eq_self (by decide) <;> norm_num <;>
      dsimp only [p] <;> omega

/-- The path expansion of a finite, normal split-K dot. Paths shorter than the maximum
depth have unit padding factors. The product leaves of an FMA enter before its single round. -/
def NormalDotAllowance (z exact F : ℝ) : Prop :=
  let u : ℝ := 2^(-24 : ℤ)
  ∃ (n d : ℕ) (w h : Row n) (path : Fin n → Fin d → ℝ),
    (d : ℝ)*u < 1 ∧ (∀ i j, path i j ∈ Set.Icc (1-u) (1+u)) ∧
    exact = ⟪w,h⟫ ∧ z = MoERouterTilingAndSubspace.roundedSum univ (fun i => w i*h i) path ∧
    (d*u/(1-d*u)) * ‖w‖ * ‖h‖ ≤ F

private theorem path_gamma {d : ℕ} {u : ℝ} (hu : u ∈ Set.Icc 0 1) (hd : (d : ℝ)*u < 1)
    (f : Fin d → ℝ) (hf : ∀ j, f j ∈ Set.Icc (1-u) (1+u)) :
    |(∏ j, f j) - 1| ≤ d*u/(1-d*u) := by
  have lp : 0 ≤ 1-u := sub_nonneg.mpr hu.2
  have hp : 0 ≤ 1+u := by linarith [hu.1]
  have den := sub_pos.mpr hd
  have lower : (1-u)^d ≤ ∏ j, f j := by
    simpa using prod_le_prod₀ (s := (univ : Finset (Fin d))) (fun _ _ => lp) (fun j _ => (hf j).1)
  have upper : (∏ j, f j) ≤ (1+u)^d := by
    simpa using prod_le_prod₀ (s := (univ : Finset (Fin d))) (fun j _ => lp.trans (hf j).1)
      (fun j _ => (hf j).2)
  have bern : 1-d*u ≤ (1-u)^d := by
    simpa [sub_eq_add_neg] using one_add_mul_le_pow (a := -u) (by linarith [hu.2]) d
  have cap : (1+u)^d * (1-d*u) ≤ 1 := calc
    _ ≤ (1+u)^d * (1-u)^d := mul_le_mul_of_nonneg_left bern (pow_nonneg hp _)
    _ = ((1+u)*(1-u))^d := (mul_pow ..).symm
    _ ≤ 1 := pow_le_one₀ (mul_nonneg hp lp) (by nlinarith [sq_nonneg u])
  rw [abs_sub_le_iff]
  constructor
  · apply (le_div_iff₀ den).mpr
    nlinarith only [cap, mul_le_mul_of_nonneg_right upper den.le]
  · apply (bern.trans lower |> fun h => show 1 - (∏ j, f j) ≤ d*u by linarith).trans
    rw [le_div_iff₀ den]
    nlinarith [sq_nonneg ((d : ℝ)*u)]

private theorem normal_dot_bound {z exact F : ℝ} (hn : NormalDotAllowance z exact F) :
    |z-exact| ≤ F := by
  obtain ⟨n, d, w, h, path, hd, steps, rfl, rfl, budget⟩ := hn
  let u : ℝ := 2^(-24 : ℤ)
  let γ := (d : ℝ)*u/(1-d*u)
  have hu : u ∈ Set.Icc 0 1 := by norm_num [u]
  have hg : 0 ≤ γ := div_nonneg (mul_nonneg (Nat.cast_nonneg _) hu.1) (sub_pos.mpr hd).le
  have difference : MoERouterTilingAndSubspace.roundedSum univ (fun i => w i*h i) path - ⟪w,h⟫ =
      ∑ i, w i * h i * ((∏ j, path i j) - 1) := by
    rw [MoERouterTilingAndSubspace.roundedSum, PiLp.inner_apply, ← sum_sub_distrib]
    apply sum_congr rfl
    intro i _
    rw [Real.inner_apply]; ring
  have cs : (∑ i, |w i| * |h i|) ≤ ‖w‖ * ‖h‖ := by
    simpa only [EuclideanSpace.norm_eq, Real.norm_eq_abs] using
      Real.sum_mul_le_sqrt_mul_sqrt univ (fun i => |w i|) (fun i => |h i|)
  rw [difference]
  apply le_trans _ budget
  calc
    _ ≤ ∑ i, |w i * h i * ((∏ j, path i j) - 1)| := abs_sum_le_sum_abs ..
    _ ≤ ∑ i, (|w i| * |h i|) * γ := sum_le_sum fun i _ => by
      simp only [abs_mul]
      exact mul_le_mul_of_nonneg_left (path_gamma hu hd _ (steps i)) (by positivity)
    _ ≤ ‖w‖ * ‖h‖ * γ := by rw [← sum_mul]; exact mul_le_mul_of_nonneg_right cs hg
    _ = _ := by ring

/-- Outward endpoints include the native graph and implemented center errors. -/
theorem native_router_logit_enclosure (z exact center stored B radius F G : ℝ)
    (down up : ℝ → ℝ) (hd : ∀ x, down x ≤ x) (hu : ∀ x, x ≤ up x)
    (native : |z - exact| ≤ F ∨ NormalDotAllowance z exact F) (coarse : |exact - center| ≤ B)
    (evaluation : |stored - center| ≤ G) (upward : B ≤ radius) :
    z ∈ Set.Icc (down (stored - radius - F - G)) (up (stored + radius + F + G)) := by
  have bound := native.elim id normal_dot_bound
  rw [abs_le] at bound coarse evaluation
  exact ⟨(hd _).trans (by linarith), (by linarith : z ≤ stored + radius + F + G).trans (hu _)⟩


/-- The first k distinct IDs sorted by descending lower score. Ties may occur anywhere
within their equal-score group without changing its minimum. -/
noncomputable def lowerSeeds (V : Finset ℕ) (L : ℕ → ℝ) (k : ℕ) : Finset ℕ :=
  ((V.toList.mergeSort fun i j => decide (L j ≤ L i)).take k).toFinset

/-- Least lower score among the first k lower-bound IDs, with zero for an empty prefix. -/
noncomputable def kthLower (V : Finset ℕ) (L : ℕ → ℝ) (k : ℕ) : ℝ :=
  let scores := (lowerSeeds V L k).image L
  if h : scores.Nonempty then scores.min' h else 0

private theorem seed_facts (V : Finset ℕ) (L : ℕ → ℝ) (k : ℕ) (hk : k ≤ V.card) :
    (lowerSeeds V L k).card = k ∧ lowerSeeds V L k ⊆ V ∧
    ∀ i ∈ lowerSeeds V L k, kthLower V L k ≤ L i := by
  have nodup := (List.mergeSort_perm V.toList (fun i j => decide (L j ≤ L i))).nodup_iff.mpr
    V.nodup_toList
  refine ⟨?_, ?_, ?_⟩
  · simp [lowerSeeds, List.toFinset_card_of_nodup (nodup.take (i := k)), min_eq_left hk]
  · intro i hi
    exact mem_toList.mp (List.mem_mergeSort.mp (List.mem_of_mem_take (List.mem_toFinset.mp hi)))
  · intro i hi
    have hm := mem_image_of_mem L hi
    simp only [kthLower, dite_eq_left (show ((lowerSeeds V L k).image L).Nonempty from ⟨_, hm⟩)]
    exact min'_le _ _ hm

/-- Strict exclusion holds for every tie resolution in a size-k top set. -/
theorem kth_lower_excludes (V : Finset ℕ) (k : ℕ) (hk : k ≤ V.card)
    (L z U : ℕ → ℝ) (box : ∀ i ∈ V, z i ∈ Set.Icc (L i) (U i))
    (T : Finset ℕ) (size : T.card = k)
    (top : ∀ j ∈ T, ∀ i ∈ V, i ∉ T → z i ≤ z j)
    (j : ℕ) (hj : j ∈ V) (cut : U j < kthLower V L k) : j ∉ T := by
  obtain ⟨card, sub, lower⟩ := seed_facts V L k hk
  have beats := MoERouterTilingAndSubspace.strict_topk_exclusion _ z L U j _ (box j hj).2
    cut lower (fun i hi => (box i (sub hi)).1)
  intro h
  have incl : lowerSeeds V L k ⊆ T := fun i hi => by
    by_contra hn
    exact (beats i hi).not_ge (top j h i (sub hi) hn)
  have eqn := eq_of_subset_of_card_le incl (size.trans card.symm).le
  exact (beats j (eqn ▸ h)).false

private theorem raw_cut (D V : Finset ℕ) (sub : D ⊆ V) (z : ℕ → ℝ) (word : ℕ → BitVec 32)
    (k : ℕ) (pos : 0 < k) (size : k ≤ D.card) (τ : ℝ) (inside : ∀ i ∈ D, τ ≤ z i)
    (outside : ∀ i ∈ V, i ∉ D → z i < τ) :
    ((orderedKeys V z).take k).map (record word) = ((orderedKeys D z).take k).map (record word) := by
  classical
  let key := fun i => tokenKey (z i) i
  have inj : Function.Injective key := fun _ _ h =>
    congrArg (fun x : winnerKey => OrderDual.ofDual (ofLex x).2) h
  let front := (orderedKeys D z).take k
  have len : front.length = k := by
    simp [front, orderedKeys, card_image_of_injective _ inj, min_eq_left size, key] at *
  have ne : front ≠ [] := List.length_pos_iff.mp (len ▸ pos)
  have mem := List.mem_of_mem_take (front.getLast_mem ne)
  obtain ⟨i, hi, eqn⟩ := mem_image.mp ((mem_sort _).mp mem)
  let tile := fun j : {v // v ∈ V ∧ v ∉ D} => ({j.val} : Finset ℕ)
  apply CarryCoalescingAndCertifiedHead.ordered_topk_of_directory_cut D V z word tile
    (fun j => z j.val) sub k size (front.getLast ne) (List.getLast?_eq_some_getLast ne)
  · intro v hv hn
    exact ⟨⟨v, hv, hn⟩, mem_singleton_self _⟩
  · intro j v hv
    rw [mem_singleton.mp hv]
  · intro j _
    rw [← eqn]
    exact Prod.Lex.toLex_lt_toLex.mpr (Or.inl ((outside _ j.2.1 j.2.2).trans_le (inside i hi)))

/-- Replaying the original word on every survivor preserves the ordered ID and bit payload,
including either sign of zero. The decode is used only for ranking. -/
theorem survivor_replay_exact_ordered_raw_words (V : Finset ℕ) (k : ℕ)
    (pos : 0 < k) (hk : k ≤ V.card) (L U : ℕ → ℝ) (decode : BitVec 32 → ℝ)
    (native replay : ℕ → BitVec 32) (box : ∀ i ∈ V, decode (native i) ∈ Set.Icc (L i) (U i)) :
    let τ := kthLower V L k
    let S := V.filter fun i => τ ≤ U i
    (∀ i ∈ S, replay i = native i) →
    ((orderedKeys S (decode ∘ replay)).take k).map (record replay) =
      ((orderedKeys V (decode ∘ native)).take k).map (record native) := by
  classical
  intro τ S same
  let z := decode ∘ native
  let D := V.filter fun i => τ ≤ z i
  obtain ⟨card, sub, lower⟩ := seed_facts V L k hk
  have size : k ≤ D.card := card ▸ card_le_card (fun i hi =>
    mem_filter.mpr ⟨sub hi, (lower i hi).trans (box i (sub hi)).1⟩)
  have ds : D ⊆ S := fun i hi => by
    obtain ⟨hv, hb⟩ := mem_filter.mp hi
    exact mem_filter.mpr ⟨hv, hb.trans (box i hv).2⟩
  have inside : ∀ i ∈ D, τ ≤ z i := fun _ h => (mem_filter.mp h).2
  have outside : ∀ i ∈ V, i ∉ D → z i < τ := fun _ h hn =>
    lt_of_not_ge fun h' => hn (mem_filter.mpr ⟨h, h'⟩)
  have eqn : orderedKeys S (decode ∘ replay) = orderedKeys S z := by
    unfold orderedKeys
    rw [image_congr (g := fun v => tokenKey (z v) v) (fun i hi => by simp [z, same i hi])]
  rw [eqn]
  calc
    _ = ((orderedKeys S z).take k).map (record native) := by
      apply List.map_congr_left
      intro key h
      obtain ⟨i, hi, rfl⟩ := mem_image.mp ((mem_sort _).mp (List.mem_of_mem_take h))
      exact congrArg (Prod.mk i) (same i hi)
    _ = _ := (raw_cut D S ds z native k pos size τ inside
      (fun i h => outside i (mem_filter.mp h).1)).trans
        (raw_cut D V (filter_subset ..) z native k pos size τ inside outside).symm

/-- Full-row exponential sum at a common fixed shift. -/
noncomputable def partition {n : ℕ} (m : ℝ) (z : Fin n → ℝ) := ∑ i, Real.exp (z i - m)

/-- A fixed shift makes both extremal partition functions attainable at box corners. -/
theorem partition_box_exact {n : ℕ} [Nonempty (Fin n)] (m : ℝ) (L U : Fin n → ℝ) (h : L ≤ U) :
    let box := Set.Icc L U
    IsLeast (partition m '' box) (partition m L) ∧ IsGreatest (partition m '' box) (partition m U) ∧
    0 < partition m L := by
  have mono : Monotone (partition (n := n) m) := fun _ _ hz => sum_le_sum fun i _ =>
    Real.exp_le_exp.mpr (sub_le_sub_right (hz i) _)
  exact ⟨⟨⟨L, ⟨le_rfl, h⟩, rfl⟩, fun _ ⟨_, hx, he⟩ => he ▸ mono hx.1⟩,
    ⟨⟨U, ⟨h, le_rfl⟩, rfl⟩, fun _ ⟨_, hx, he⟩ => he ▸ mono hx.2⟩,
    sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty⟩

/-- Midpoints between consecutive nonnegative finite binary32 words, in numerical units.
The upper cell owns the boundary precisely when its significand is even. -/
noncomputable def crossed (x : ℝ) (w : ℕ) : Prop :=
  let units := MoERouterTilingAndSubspace.binary32Units
  let mid := ((units w : ℝ) + units (w + 1)) / (2 * 2 ^ 149)
  mid < x ∨ mid = x ∧ (w + 1) % 2 = 0

/-- Unsigned rank of the nearest-even word, counting crossed adjacent-word midpoints.
The grid includes positive zero and gradual underflow. -/
noncomputable def rankBelow (count : ℕ) (x : ℝ) : ℕ := by
  classical
  exact ((range count).filter (crossed x)).card

/-- Unsigned encoding of the greatest finite positive binary32 value. -/
@[irreducible] def lastFiniteWord : ℕ := 0x7f7fffff

/-- Unsigned binary32 rank after nearest-even rounding on the nonnegative finite grid. -/
noncomputable def RNrank := rankBelow lastFiniteWord

/-- Pack the nearest-even rank as a binary32 word. -/
noncomputable def RNword (x : ℝ) : BitVec 32 := BitVec.ofNat 32 (RNrank x)

private theorem rankBelow_mono (count : ℕ) : Monotone (rankBelow count) := by
  classical
  intro x y h
  apply card_le_card
  intro i hm
  obtain ⟨mem, hi⟩ := mem_filter.mp hm
  refine mem_filter.mpr ⟨mem, ?_⟩
  rcases hi with ha | ⟨ha, even⟩
  · exact Or.inl (ha.trans_le h)
  · rcases h.lt_or_eq with lt | rfl
    · exact Or.inl (ha ▸ lt)
    · exact Or.inr ⟨ha, even⟩

private theorem rank_mono : Monotone RNrank := rankBelow_mono _

private theorem word_rank (x : ℝ) : (RNword x).toNat = RNrank x := by
  classical
  have le (n : ℕ) : rankBelow n x ≤ n :=
    (card_le_card (filter_subset (crossed x) (range n))).trans_eq (card_range n)
  rw [RNword, BitVec.toNat_ofNat]
  exact Nat.mod_eq_of_lt ((le lastFiniteWord).trans_lt (by rw [lastFiniteWord]; decide))

/-- Selected numerator and all other masses as independent coordinates of a positive box. -/
noncomputable def massShare {m : ℕ} (p : ℝ × (Fin m → ℝ)) := p.1 / (p.1 + ∑ j, p.2 j)

/-- The extremal selected probabilities on every independent positive mass box. -/
def SharpMassBox : Prop :=
  ∀ (m : ℕ) (a b : ℝ) (l u : Fin m → ℝ), 0 < a → a ≤ b → (∀ j, 0 ≤ l j) → l ≤ u →
    let values := massShare '' (Set.Icc a b ×ˢ Set.Icc l u)
    IsLeast values (a / (a + ∑ j, u j)) ∧ IsGreatest values (b / (b + ∑ j, l j))

private theorem mass_box_extrema : SharpMassBox := by
  intro m a b l u ha hab hl hlu values
  have order (x y s t : ℝ) (hx : 0 < x) (hxy : x ≤ y) (hs : 0 ≤ s) (hst : s ≤ t) :
      x/(x+t) ≤ y/(y+s) := by
    rw [div_le_div_iff₀ (by linarith) (by linarith)]
    nlinarith only [mul_le_mul hxy hst hs (hx.le.trans hxy)]
  have lower := sum_nonneg (s := univ) (fun j _ => hl j)
  refine ⟨⟨⟨(a,u), ⟨⟨le_rfl,hab⟩, ⟨hlu,le_rfl⟩⟩, rfl⟩, ?_⟩,
    ⟨⟨(b,l), ⟨⟨hab,le_rfl⟩, ⟨le_rfl,hlu⟩⟩, rfl⟩, ?_⟩⟩
  · rintro _ ⟨⟨x,v⟩, ⟨hx,hv⟩, rfl⟩
    exact order _ _ _ _ ha hx.1 (lower.trans (sum_le_sum fun j _ => hv.1 j))
      (sum_le_sum fun j _ => hv.2 j)
  · rintro _ ⟨⟨x,v⟩, ⟨hx,hv⟩, rfl⟩
    exact order _ _ _ _ (ha.trans_le hx.1) hx.2 lower (sum_le_sum fun j _ => hv.1 j)

/-- Sharp relative width and maximum rounded ULP distance, attained by the two endpoints. -/
theorem selected_probability_relative_and_ulp_enclosure (n lo hi Z : ℝ)
    (hn : 0 < n) (hl : 0 < lo) (hZ : Z ∈ Set.Icc lo hi) :
    let a := n / hi
    let b := n / lo
    n / Z ∈ Set.Icc a b ∧ b - a = n * (hi - lo) / (lo * hi) ∧
    b / a - 1 = (hi - lo) / lo ∧
    IsGreatest {d : ℕ | ∃ x ∈ Set.Icc a b, ∃ y ∈ Set.Icc a b,
      d = (RNword y).toNat - (RNword x).toNat} ((RNword b).toNat - (RNword a).toNat) ∧
    SharpMassBox := by
  intro a b
  have hz := hl.trans_le hZ.1
  have hh := hz.trans_le hZ.2
  have x : a ≤ n / Z := div_le_div_of_nonneg_left hn.le hz hZ.2
  have y : n / Z ≤ b := div_le_div_of_nonneg_left hn.le hl hZ.1
  refine ⟨⟨x, y⟩, ?_, ?_, ⟨⟨a, ⟨le_rfl, x.trans y⟩, b, ⟨x.trans y, le_rfl⟩, rfl⟩, ?_⟩, mass_box_extrema⟩
  · dsimp [a, b]; field_simp
  · dsimp [a, b]; field_simp
  · rintro _ ⟨u, hu, v, hv, rfl⟩
    simp only [word_rank]
    have := rank_mono hv.2
    have := rank_mono hu.1
    omega

private theorem units_increasing : StrictMono MoERouterTilingAndSubspace.binary32Units := by
  apply strictMono_nat_of_lt_succ
  intro n
  norm_num [MoERouterTilingAndSubspace.binary32Units]
  by_cases h : n < 8388608
  · by_cases h' : n+1 < 8388608
    · simp [h, h']
    · have eqn : n = 8388607 := by omega
      subst n; decide
  · have h' : ¬ n+1 < 8388608 := by omega
    simp only [ite_eq_right h, ite_eq_right h']
    by_cases rem : n%8388608 + 1 < 8388608
    · rw [show (n+1)/8388608 = n/8388608 by omega,
        show (n+1)%8388608 = n%8388608 + 1 by omega]
      exact Nat.mul_lt_mul_of_pos_right (by omega) (by positivity)
    · rw [show (n+1)/8388608 = n/8388608+1 by omega,
        show (n+1)%8388608 = 0 by omega, show n%8388608 = 8388607 by omega]
      simp only [Nat.add_sub_cancel, Nat.add_zero]
      conv_rhs => rw [show n/8388608 = n/8388608-1+1 by omega, pow_succ]
      have := Nat.two_pow_pos (n/8388608-1)
      omega

private theorem crossed_down {x : ℝ} {i j : ℕ} (hij : j ≤ i) (hi : crossed x i) : crossed x j := by
  rcases hij.lt_or_eq with lt | rfl
  · have a : (MoERouterTilingAndSubspace.binary32Units j : ℝ) <
        MoERouterTilingAndSubspace.binary32Units i := by exact_mod_cast units_increasing lt
    have b : (MoERouterTilingAndSubspace.binary32Units (j+1) : ℝ) <
        MoERouterTilingAndSubspace.binary32Units (i+1) := by
      exact_mod_cast units_increasing (Nat.succ_lt_succ lt)
    exact Or.inl ((div_lt_div_of_pos_right (add_lt_add a b) (by positivity)).trans_le
      (hi.elim LT.lt.le fun h => h.1.le))
  · exact hi

private theorem crossed_iff {count i : ℕ} (hi : i < count) (x : ℝ) :
    crossed x i ↔ i < rankBelow count x := by
  classical
  let F := (range count).filter (crossed x)
  change _ ↔ i < F.card
  constructor
  · intro h
    have sub : range (i+1) ⊆ F := fun j hj => by
      have lt := mem_range.mp hj
      exact mem_filter.mpr ⟨mem_range.mpr (by omega), crossed_down (by omega) h⟩
    have := card_le_card sub
    rw [card_range] at this
    omega
  · intro h
    by_contra hn
    have sub : F ⊆ range i := fun j hj => mem_range.mpr
      (lt_of_not_ge fun ge => hn (crossed_down ge (mem_filter.mp hj).2))
    have := card_le_card sub
    simp only [card_range] at this
    omega

/-- The predecessor and successor midpoints are tested separately, including at zero,
the last finite word and changes of binade. -/
def InRoundCell (w : ℕ) (x : ℝ) : Prop :=
  w ≤ lastFiniteWord ∧ (∀ j, j+1 = w → crossed x j) ∧ (w < lastFiniteWord → ¬ crossed x w)

private theorem cell_iff (w : ℕ) (x : ℝ) : InRoundCell w x ↔ RNrank x = w := by
  classical
  have le : RNrank x ≤ lastFiniteWord :=
    (card_le_card (filter_subset (crossed x) (range lastFiniteWord))).trans_eq (card_range _)
  constructor
  · rintro ⟨bound, lower, upper⟩
    have h₁ : w ≤ RNrank x := by
      cases w with
      | zero => exact Nat.zero_le _
      | succ j => exact (crossed_iff (by omega : j < lastFiniteWord) x).mp (lower j rfl)
    apply le_antisymm _ h₁
    by_contra! lt
    exact upper (lt.trans_le le) ((crossed_iff (lt.trans_le le) x).mpr lt)
  · rintro rfl
    refine ⟨le, fun j h => (crossed_iff (by omega : j < lastFiniteWord) x).mpr
      (show j < RNrank x by omega),
      fun h hy => (Nat.lt_irrefl _) ((crossed_iff h x).mp hy)⟩

/-- The closed denominator interval determines a unique rounded probability iff both
endpoint quotients lie in the same nearest-even cell. -/
theorem rounded_weight_certified_iff_one_cell (n lo Δ : ℝ) (hn : 0 < n) (hl : 0 < lo)
    (hΔ : 0 ≤ Δ) :
    let low := n / (lo + Δ)
    let high := n / lo
    ((∃ w, ∀ Z ∈ Set.Icc lo (lo + Δ), RNword (n / Z) = w) ↔ RNword low = RNword high) ∧
    (RNword low = RNword high ↔ ∃ w, InRoundCell w low ∧ InRoundCell w high) := by
  dsimp only
  constructor
  rotate_left
  · constructor
    · intro h
      have eqn := congrArg BitVec.toNat h
      simp only [word_rank] at eqn
      exact ⟨_, (cell_iff _ _).mpr eqn, (cell_iff _ _).mpr rfl⟩
    · rintro ⟨w, a, b⟩
      exact congrArg (BitVec.ofNat 32) (((cell_iff w _).mp a).trans ((cell_iff w _).mp b).symm)
  have le : lo ≤ lo + Δ := by linarith
  constructor
  · rintro ⟨w, hw⟩
    exact (hw _ ⟨le, le_rfl⟩).trans (hw _ ⟨le_rfl, le⟩).symm
  · intro he
    have eqn := congrArg BitVec.toNat he
    simp only [word_rank] at eqn
    refine ⟨_, fun Z hZ => congrArg (BitVec.ofNat 32) (le_antisymm
      (rank_mono (div_le_div_of_nonneg_left hn.le hl hZ.1)) ?_)⟩
    rw [← eqn]
    exact rank_mono (div_le_div_of_nonneg_left hn.le (hl.trans_le hZ.1) hZ.2)


/-! ## Retained wave64 publication -/

/-- Finite device word, with both zero encodings available. -/
abbrev FWord := {w : BitVec 32 // w.toNat % 2^31 < 0x7f800000}

/-- Decode the signed finite word to its exact dyadic rational. -/
def wordValue (w : FWord) := finiteValue w.val.toNat

/-- Total order for interval endpoints. The secondary field distinguishes the zero words. -/
def wordKey (w : FWord) : Lex (ℚ × ℕ) := toLex (wordValue w, w.val.toNat)

/-- Closed interval in numerical order with a secondary raw-word order for signed zero. -/
structure WordInterval where
  /-- Inclusive lower word. -/
  lo : FWord
  /-- Inclusive upper word. -/
  hi : FWord

/-- Membership retains the endpoint word distinctions. -/
def WordInterval.contains (I : WordInterval) (x : FWord) : Prop :=
  wordKey x ∈ Set.Icc (wordKey I.lo) (wordKey I.hi)

/-- Elementary exponential and guarded reciprocal operations in the retained graph. -/
inductive UnaryOp | expf | invOrZero | invOrOne
/-- Two-word operations in the wave64 graph. -/
inductive BinaryOp | max | sub | add | mul

/-- Operations are the device's finite-word instructions. The reciprocal opcodes include
the positive-sum guard and their respective defaults. This parameter permits a device-specific
expf or reciprocal implementation with its own enclosure contract. -/
structure WordOps (α : Type) where
  /-- Initial sum or inactive lane. -/
  zero : α
  /-- Identity normalization factor. -/
  one : α
  /-- Interpret a unary opcode. -/
  unary : UnaryOp → α → α
  /-- Interpret a binary opcode. -/
  binary : BinaryOp → α → α → α

/-- Word implementations for the finite traces covered by the device contract. Keeping
expf and the division instruction explicit allows different reciprocal modes to be certified. -/
structure RetainedArithmetic where
  /-- Device exponential on a shifted logit. -/
  expf : FWord → FWord
  /-- Device division in the replayed arithmetic mode. -/
  divide : FWord → FWord → FWord
  /-- Rounded subtraction used to shift by the row maximum. -/
  subtract : FWord → FWord → FWord
  /-- Rounded addition at lane and butterfly nodes. -/
  add : FWord → FWord → FWord
  /-- Rounded probability or publication product. -/
  multiply : FWord → FWord → FWord

/-- Full-row reciprocal defaults to zero. Selected reciprocal defaults to one.
A numerical max tie at signed zero chooses positive zero when present. -/
def RetainedArithmetic.ops (mode : RetainedArithmetic) : WordOps FWord :=
  let zero : FWord := ⟨0, by decide⟩
  let one : FWord := ⟨0x3f800000, by decide⟩
  { zero, one
    unary := fun op x => match op with
      | .expf => mode.expf x
      | .invOrZero => if 0 < wordValue x then mode.divide one x else zero
      | .invOrOne => if 0 < wordValue x then mode.divide one x else one
    binary := fun op x y => match op with
      | .max => if wordValue x < wordValue y ∨ wordValue x = wordValue y ∧ y.val.toNat = 0 then y else x
      | .sub => mode.subtract x y
      | .add => mode.add x y
      | .mul => mode.multiply x y }

/-- Expression built from row inputs, constants and rounded word operations. -/
inductive WaveExpr
  | input (i : ℕ)
  | zero | one
  | unary (op : UnaryOp) (a : WaveExpr)
  | binary (op : BinaryOp) (a b : WaveExpr)

/-- Interpret the same expression with device instructions or interval operations. -/
def WaveExpr.eval {α : Type} (ops : WordOps α) (row : ℕ → α) : WaveExpr → α
  | .input i => row i
  | .zero => ops.zero
  | .one => ops.one
  | .unary op a => ops.unary op (a.eval ops row)
  | .binary op a b => ops.binary op (a.eval ops row) (b.eval ops row)

/-- The range evaluator must cover every operand word in its input intervals. -/
structure RangeContract (d : WordOps FWord) (b : WordOps WordInterval) : Prop where
  /-- The zero interval covers the device zero. -/
  zero : b.zero.contains d.zero
  /-- The one interval covers the device one. -/
  one : b.one.contains d.one
  /-- A unary range covers the image of every possible input word. -/
  unary : ∀ op I x, I.contains x → (b.unary op I).contains (d.unary op x)
  /-- A binary range covers all pairs of input words. -/
  binary : ∀ op I J x y, I.contains x → J.contains y → (b.binary op I J).contains (d.binary op x y)

private theorem eval_sound {d b} (h : RangeContract d b) {row : ℕ → FWord} {box : ℕ → WordInterval}
    (input : ∀ i, (box i).contains (row i)) (e : WaveExpr) :
    (e.eval b box).contains (e.eval d row) := by
  induction e with
  | input i => exact input i
  | zero => exact h.zero
  | one => exact h.one
  | unary op a ih => exact h.unary _ _ _ ih
  | binary op a b ia ib => exact h.binary _ _ _ _ _ ia ib

/-- At each stride every lane reads its XOR partner from the previous stage. -/
def butterfly {α : Type} (op : α → α → α) (strides : List ℕ) (lane : ℕ → α) : ℕ → α :=
  strides.foldl (fun f s i => op (f i) (f (i ^^^ s))) lane

/-- XOR offsets for a full 64-lane reduction. -/
def fullStrides := [32, 16, 8, 4, 2, 1]
/-- XOR offsets used to normalize the ten selected probabilities. -/
def selectedStrides := [16, 8, 4, 2, 1]

/-- Serial accumulation of the eight masses assigned to a lane. -/
def laneSum {α : Type} (add : α → α → α) (zero : α) (mass : ℕ → α) (l : ℕ) :=
  (List.range 8).foldl (fun a c => add a (mass (64 * c + l))) zero

/-- Compute one stored probability, including the lane-local max and both full-wave reductions. -/
def waveProbability (e : ℕ) : WaveExpr :=
  let mx := WaveExpr.binary .max
  let add := WaveExpr.binary .add
  let localMax := fun l => (List.range 7).foldl
    (fun a c => mx a (.input (64 * (c+1) + l))) (.input l)
  let m := butterfly mx fullStrides localMax
  let mass := fun i => WaveExpr.unary .expf (.binary .sub (.input i) (m (i % 64)))
  let total := butterfly add fullStrides (laneSum add .zero mass)
  .binary .mul (mass e) (.unary .invOrZero (total (e % 64)))

/-- Multiply the selected probability by the normalization factor for its output lane. -/
def publishedExpr (norm : Bool) (ids : List ℕ) (j : ℕ) : WaveExpr :=
  let lane := fun i => ((ids[i]?).map waveProbability).getD .zero
  let total := butterfly (WaveExpr.binary .add) selectedStrides lane
  .binary .mul (lane j) (if norm then .unary .invOrOne (total j) else .one)

/-- Repeatedly choose and remove the largest total ranking key. -/
noncomputable def selectIDs (key : ℕ → winnerKey) : ℕ → Finset ℕ → List ℕ
  | 0, _ => []
  | k + 1, V =>
    match V.toList.argmax key with
    | none => []
    | some i => i :: selectIDs key k (V.erase i)

/-- Each proposed choice must dominate every other remaining upper key. -/
def choicesCertify (lower upper : ℕ → winnerKey) : List ℕ → Finset ℕ → Prop
  | [], _ => True
  | i :: rest, V => i ∈ V ∧ (∀ j ∈ V, j ≠ i → upper j < lower i) ∧
      choicesCertify lower upper rest (V.erase i)

private theorem selection_sound {key lo hi : ℕ → winnerKey} (box : ∀ i, key i ∈ Set.Icc (lo i) (hi i))
    (ids : List ℕ) (V : Finset ℕ) (cert : choicesCertify lo hi ids V) :
    selectIDs key ids.length V = ids := by
  induction ids generalizing V with
  | nil => rfl
  | cons i rest ih =>
    obtain ⟨mem, beat, tail⟩ := cert
    have strict (j) (hj : j ∈ V) (ne : j ≠ i) := ((box j).2.trans_lt (beat j hj ne)).trans_le (box i).1
    have win : V.toList.argmax key = some i := by
      apply List.argmax_eq_some_iff.mpr
      refine ⟨mem_toList.mpr mem, ?_, ?_⟩
      · intro j h
        rcases eq_or_ne j i with rfl | ne
        · rfl
        · exact (strict j (mem_toList.mp h) ne).le
      · intro j h ge
        have eqn : j = i := by_contra fun ne => (strict j (mem_toList.mp h) ne).not_ge ge
        rw [eqn]
    simp only [List.length_cons, selectIDs, win, ih _ tail]

/-- Rank a decoded probability with the retained lower-ID tie rule. -/
noncomputable def probabilityKey (w : FWord) (i : ℕ) := tokenKey (wordValue w : ℝ) i

private theorem prob_key_le {a b : FWord} (h : wordKey a ≤ wordKey b) (i : ℕ) :
    probabilityKey a i ≤ probabilityKey b i := by
  apply Prod.Lex.toLex_le_toLex.mpr
  rcases Prod.Lex.toLex_le_toLex.mp h with lt | ⟨eqn, _⟩
  · exact Or.inl (Rat.cast_lt.mpr lt)
  · exact Or.inr ⟨congrArg Rat.cast eqn, le_rfl⟩

/-- Per-op range contracts, ten strict lower-ID key comparisons and singleton output intervals
certify the full retained publication for either setting of selected normalization. -/
theorem gfx906_wave64_publication_certificate (mode : RetainedArithmetic) (b : WordOps WordInterval)
    (ops : RangeContract mode.ops b) (row : ℕ → FWord) (box : ℕ → WordInterval)
    (input : ∀ i, (box i).contains (row i)) (ids : List ℕ) (ten : ids.length = 10) (norm : Bool) :
    let P := fun i => (waveProbability i).eval b box
    let bounds := fun j => (publishedExpr norm ids j).eval b box
    let native := selectIDs (fun i => probabilityKey ((waveProbability i).eval mode.ops row) i) 10 (range 512)
    choicesCertify (fun i => probabilityKey (P i).lo i) (fun i => probabilityKey (P i).hi i)
      ids (range 512) →
    (∀ j < 10, (bounds j).lo = (bounds j).hi) →
    native = ids ∧ ∀ j < 10, ((publishedExpr norm native j).eval mode.ops row).val = (bounds j).lo.val := by
  intro P bounds native choices single
  have equal : native = ids := by
    apply ten ▸ selection_sound _ ids _ choices
    intro i
    have h := eval_sound ops input (waveProbability i)
    exact ⟨prob_key_le h.1 i, prob_key_le h.2 i⟩
  refine ⟨equal, fun j hj => ?_⟩
  rw [equal]
  have h := eval_sound ops input (publishedExpr norm ids j)
  change wordKey _ ∈ Set.Icc (wordKey (bounds j).lo) (wordKey (bounds j).hi) at h
  rw [← single j hj] at h
  exact BitVec.toNat_inj.mp (congrArg (fun x : Lex (ℚ × ℕ) => (ofLex x).2) (le_antisymm h.2 h.1))


/-! ## Exact operand embeddings -/

/-- Dyadic sign multiplier for a stored sign bit. -/
def signFactor (s : Bool) : ℚ := if s then -1 else 1

/-- BF16 value from a sign, a normalized eight-bit significand and an unbiased exponent. -/
def bfValue (s : Bool) (m : ℕ) (e : ℤ) := signFactor s * m * (2 : ℚ) ^ (e - 7)

/-- Decode a normal binary16 exponent field and ten-bit fraction. -/
def normalHalf (s : Bool) (field frac : ℕ) :=
  signFactor s * (1024 + frac) * (2 : ℚ) ^ ((field : ℤ) - 15 - 10)

/-- Binary16 word for zero with the supplied sign bit. -/
def halfZero (s : Bool) : BitVec 16 := if s then 0x8000 else 0

/-- Encoding an eight-bit normalized significand leaves three trailing fraction zeros. -/
theorem bf16_normal_to_f16_exact (s : Bool) (m : ℕ) (e : ℤ)
    (hm : m ∈ Set.Icc 128 255) (he : e ∈ Set.Icc (-14) 15) :
    let field := (e + 15).toNat
    let frac := 8 * (m - 128)
    field ∈ Set.Icc 1 30 ∧ frac < 1024 ∧ normalHalf s field frac = bfValue s m e ∧
    (halfZero s).getLsbD 15 = s := by
  obtain ⟨ml, mh⟩ := hm
  obtain ⟨el, eh⟩ := he
  intro field frac
  refine ⟨⟨by dsimp [field]; omega, by dsimp [field]; omega⟩, by dsimp [frac]; omega, ?_, ?_⟩
  · unfold normalHalf bfValue
    have sig : (1024 : ℚ) + frac = 8 * m := by
      exact_mod_cast (show 1024 + frac = 8 * m by dsimp [frac]; omega)
    have ex : (field : ℤ) - 15 - 10 = (e - 7) - 3 := by dsimp [field]; omega
    rw [sig, ex, zpow_sub₀ (by norm_num)]
    ring
  · cases s <;> decide

/-- The nonzero exponents of a K32 block determine the full interval of common normal shifts. -/
theorem k32_common_half_normal_shift_iff (support : Finset (Fin 32)) (e : Fin 32 → ℤ)
    (nonzero : support.Nonempty) :
    let exps := support.image e
    let lo := exps.min' (nonzero.image e)
    let hi := exps.max' (nonzero.image e)
    let fits := fun E : ℤ => ∀ i ∈ support, e i - E ∈ Set.Icc (-14) 15
    (∀ E, fits E ↔ hi - 15 ≤ E ∧ E ≤ lo + 14) ∧
    ((∃ E, fits E) ↔ hi - lo ≤ 29) ∧
    ∀ E, fits E → ∀ i ∈ support, ∀ s m, m ∈ Set.Icc 128 255 →
      normalHalf s (e i - E + 15).toNat (8 * (m-128)) = 2^(-E) * bfValue s m (e i) := by
  intro exps lo hi fits
  have shifts (E : ℤ) : fits E ↔ hi - 15 ≤ E ∧ E ≤ lo + 14 := by
    constructor
    · intro h
      obtain ⟨a, ha, ea⟩ := mem_image.mp (exps.min'_mem (nonzero.image e))
      obtain ⟨b, hb, eb⟩ := mem_image.mp (exps.max'_mem (nonzero.image e))
      change e a = lo at ea
      change e b = hi at eb
      have := (h a ha).1
      have := (h b hb).2
      omega
    · rintro ⟨h₁, h₂⟩ i h
      have m : lo ≤ e i := min'_le _ _ (mem_image_of_mem e h)
      have M : e i ≤ hi := le_max' _ _ (mem_image_of_mem e h)
      constructor <;> omega
  refine ⟨shifts, ⟨fun ⟨E, h⟩ => by have := (shifts E).mp h; omega,
    fun h => ⟨hi - 15, (shifts _).mpr ⟨le_rfl, by omega⟩⟩⟩, ?_⟩
  intro E good i hi s m hm
  rw [(bf16_normal_to_f16_exact s m _ hm (good i hi)).2.2.1]
  unfold bfValue
  rw [show e i - E - 7 = -E + (e i - 7) by ring, zpow_add₀ (by norm_num)]
  ring

/-- Exact operand conversions give a real paired dot with a separate rescaling per block. -/
theorem scaled_half_pair_dot_reconstructs (A B α β : K32 → ℝ) (u v : Fin 80 → ℤ)
    (ha : ∀ p, A p = 2 ^ u p.1 * α p) (hb : ∀ p, B p = 2 ^ v p.1 * β p) :
    let pair := fun (g : Fin 80) (j : Fin 16) (l : Fin 2) =>
      let i := finProdFinEquiv (j, l)
      α (g, i) * β (g, i)
    ∑ p, A p * B p = ∑ g, 2 ^ (u g + v g) * ∑ j, (pair g j 0 + pair g j 1) := by
  intro pair
  rw [Fintype.sum_prod_type]
  apply sum_congr rfl
  intro g _
  rw [zpow_add₀ (by norm_num), ← Equiv.sum_comp (finProdFinEquiv (m := 16) (n := 2)),
    Fintype.sum_prod_type, mul_sum]
  apply sum_congr rfl
  intro j _
  simp only [Fin.sum_univ_two, ha, hb, pair]
  ring

/-- Maximum common power of two dividing the aligned integer significands. -/
def commonTwos {n : ℕ} (digits : Fin n → ℤ) (nz : ∃ i, digits i ≠ 0) : ℕ :=
  let support := univ.filter (fun i => digits i ≠ 0)
  let vals := support.image fun i => padicValNat 2 (digits i).natAbs
  vals.min' (by obtain ⟨i, hi⟩ := nz; exact ⟨_, mem_image_of_mem _ (mem_filter.mpr ⟨mem_univ i, hi⟩)⟩)

private theorem common_divisor {n : ℕ} (d : Fin n → ℤ) (nz : ∃ i, d i ≠ 0) (t : ℕ) :
    (∀ i, (2 : ℤ)^t ∣ d i) ↔ t ≤ commonTwos d nz := by
  let supp := univ.filter fun i => d i ≠ 0
  let f := fun i => padicValNat 2 (d i).natAbs
  have ne : (supp.image f).Nonempty := by
    obtain ⟨i, hi⟩ := nz
    exact ⟨_, mem_image_of_mem f (mem_filter.mpr ⟨mem_univ i, hi⟩)⟩
  have entry (i) (hi : d i ≠ 0) : (2 : ℤ)^t ∣ d i ↔ t ≤ f i := by
    rw [show (2 : ℤ)^t = ((2^t : ℕ) : ℤ) by push_cast; rfl, Int.natCast_dvd]
    exact padicValNat_dvd_iff_le (by simpa using hi)
  change _ ↔ t ≤ (supp.image f).min' ne
  constructor
  · intro h
    apply le_min'
    rintro v hv
    obtain ⟨i, hi, rfl⟩ := mem_image.mp hv
    exact (entry i (mem_filter.mp hi).2).mp (h i)
  · intro h i
    by_cases hi : d i = 0
    · simp [hi]
    · exact (entry i hi).mpr (h.trans (min'_le _ _ (mem_image_of_mem f (mem_filter.mpr ⟨mem_univ i, hi⟩))))

/-- Dyadic scale relative to the block quantum, including fractional quanta. -/
def fitsSlice {n : ℕ} (d : Fin n → ℤ) (cap : ℤ) : Prop :=
  ∃ t : ℤ, ∃ q : Fin n → ℤ, ∀ i, (d i : ℚ) = 2 ^ t * (q i : ℚ) ∧ |q i| ≤ cap

private theorem slice_criterion {n : ℕ} (d : Fin n → ℤ) (nz : ∃ i, d i ≠ 0)
    (cap : ℤ) (hc : 0 ≤ cap) :
    fitsSlice d cap ↔ ∀ i, |d i| ≤ 2 ^ commonTwos d nz * cap := by
  let v := commonTwos d nz
  constructor
  · rintro ⟨t, q, h⟩
    cases t with
    | ofNat t =>
      have eqn (i) : d i = (2 : ℤ)^t * q i := by
        have he := (h i).1
        rw [Int.ofNat_eq_natCast, zpow_natCast] at he
        exact_mod_cast he
      have le := (common_divisor d nz t).mp (fun i => ⟨q i, eqn i⟩)
      intro i
      rw [eqn, abs_mul, abs_of_nonneg (by positivity : (0 : ℤ) ≤ 2^t)]
      exact mul_le_mul (pow_le_pow_right₀ (by decide) le) (h i).2 (abs_nonneg _) (by positivity)
    | negSucc t =>
      intro i
      have ht : (2 : ℚ) ^ (Int.negSucc t) ≤ 1 := zpow_le_one_of_nonpos₀ (by decide) (by omega)
      have hab := congrArg abs (h i).1
      rw [abs_mul, abs_of_pos (by positivity : (0 : ℚ) < 2 ^ (Int.negSucc t))] at hab
      have small : |(d i : ℚ)| ≤ |(q i : ℚ)| := hab.trans_le (mul_le_of_le_one_left (abs_nonneg _) ht)
      have one : (1 : ℤ) ≤ 2 ^ v := one_le_pow₀ (by decide)
      exact (show |d i| ≤ |q i| by exact_mod_cast small).trans
        ((h i).2.trans (le_mul_of_one_le_left hc one))
  · intro h
    have dvd := (common_divisor d nz v).mpr le_rfl
    choose q eqn using dvd
    refine ⟨v, q, fun i => ⟨by exact_mod_cast eqn i, ?_⟩⟩
    have hi := h i
    rw [eqn i, abs_mul, abs_of_nonneg (by positivity : (0 : ℤ) ≤ 2^v)] at hi
    exact le_of_mul_le_mul_left hi (by positivity : (0 : ℤ) < 2^v)

/-- With an arbitrary positive real quantum, Bézout bounds that quantum by the integer gcd. -/
private theorem gcd_scale_criterion {n : ℕ} (d : Fin n → ℤ) (nz : ∃ i, d i ≠ 0) :
    (∃ s : ℝ, 0 < s ∧ ∃ q : Fin n → ℤ, ∀ i, (d i : ℝ) = s * q i ∧ |q i| ≤ 127) ↔
    ∀ i, |d i| ≤ |univ.gcd d| * 127 := by
  let G := univ.gcd d
  have gn : G ≠ 0 := fun h => nz.elim fun i hi => hi (gcd_eq_zero_iff.mp h i (mem_univ i))
  have pos := abs_pos.mpr gn
  constructor
  · rintro ⟨s, hs, q, h⟩
    obtain ⟨c, hc⟩ := univ.gcd_eq_sum_mul d
    let k := ∑ i, q i * c i
    have eqn : (G : ℝ) = s * (k : ℝ) := by
      change ((univ.gcd d : ℤ) : ℝ) = _
      rw [hc]
      dsimp only [k]
      push_cast
      rw [mul_sum]
      exact sum_congr rfl fun i _ => by rw [(h i).1, mul_assoc]
    have kn : k ≠ 0 := fun hz => gn (by exact_mod_cast (show (G : ℝ) = 0 by simp [eqn,hz]))
    have unit : (1 : ℤ) ≤ |k| := abs_pos.mpr kn
    have ge : s ≤ |(G : ℝ)| := by
      rw [eqn, abs_mul, abs_of_pos hs]
      exact le_mul_of_one_le_right hs.le (by exact_mod_cast unit)
    intro i
    have mag : |(d i : ℝ)| ≤ |(G : ℝ)| * 127 := by
      rw [(h i).1, abs_mul, abs_of_pos hs]
      exact mul_le_mul ge (by exact_mod_cast (h i).2) (abs_nonneg _) (abs_nonneg _)
    exact_mod_cast mag
  · intro h
    have dvd (i) : |G| ∣ d i := by simpa [G] using (gcd_dvd (f := d) (mem_univ i))
    choose q eqn using dvd
    refine ⟨|G|, by exact_mod_cast pos, q, fun i => ⟨by exact_mod_cast eqn i, ?_⟩⟩
    have bound := h i
    rw [eqn i, abs_mul, abs_abs] at bound
    exact le_of_mul_le_mul_left bound pos

/-- A symmetric byte is lossless exactly on the common power-of-two lattice at this capacity. -/
theorem one_i8_slice_iff_common_lattice (d : Fin 32 → ℤ) (nz : ∃ i, d i ≠ 0) :
    (fitsSlice d 127 ↔ ∀ i, |d i| ≤ 2 ^ commonTwos d nz * 127) ∧
    (∀ t : ℕ, (∀ i, (2 : ℤ)^t ∣ d i) ↔ t ≤ commonTwos d nz) ∧
    ((∃ s : ℝ, 0 < s ∧ ∃ q : Fin 32 → ℤ, ∀ i, (d i : ℝ) = s * q i ∧ |q i| ≤ 127) ↔
      ∀ i, |d i| ≤ |univ.gcd d| * 127) ∧
    (∀ m : ℤ, m = 2 * (m / 2) + m % 2) ∧
    fitsSlice (![1, 2] : Fin 2 → ℤ) 127 ∧ ¬ fitsSlice (![129, 131] : Fin 2 → ℤ) 127 := by
  refine ⟨slice_criterion _ _ _ (by decide), common_divisor d nz, gcd_scale_criterion d nz,
    fun m => by omega, ⟨0, ![1,2], by decide +kernel⟩, ?_⟩
  let odd : Fin 2 → ℤ := ![129,131]
  have nonzero : ∃ i, odd i ≠ 0 := ⟨0, by decide⟩
  have v : commonTwos odd nonzero = 0 := by
    by_contra h
    exact (by decide : ¬ (2 : ℤ)^1 ∣ odd 0) ((common_divisor odd nonzero 1).mpr (by omega) 0)
  intro h
  have bound := (slice_criterion odd nonzero 127 (by decide)).mp h 0
  rw [v] at bound
  exact (by decide : ¬ |odd 0| ≤ (2 : ℤ)^0 * 127) bound

private theorem radix128 (N : ℤ) : (∃ h l : ℤ, |h| ≤ 127 ∧ |l| ≤ 127 ∧ N = 128*h+l) ↔
    |N| ≤ 16383 := by
  constructor
  · rintro ⟨h, l, hh, hl, rfl⟩
    rw [abs_le] at *
    omega
  · intro h
    rw [abs_le] at h
    by_cases hn : 0 ≤ N
    · exact ⟨N / 128, N % 128, abs_le.mpr (by omega), abs_le.mpr (by omega), by omega⟩
    · exact ⟨-((-N) / 128), -((-N) % 128), abs_le.mpr (by omega), abs_le.mpr (by omega), by omega⟩

/-- Lossless shared-scale expansion in two symmetric base-128 digits. -/
def fitsTwoSlices {n : ℕ} (d : Fin n → ℤ) : Prop :=
  ∃ t : ℤ, ∃ h l : Fin n → ℤ, ∀ i,
    (d i : ℚ) = 2^t * ((128 * h i + l i : ℤ) : ℚ) ∧ |h i| ≤ 127 ∧ |l i| ≤ 127

private theorem two_slice_equiv {n : ℕ} (d : Fin n → ℤ) : fitsTwoSlices d ↔ fitsSlice d 16383 := by
  constructor
  · rintro ⟨t,h,l,ok⟩
    exact ⟨t, fun i => 128*h i+l i, fun i => ⟨(ok i).1,
      (radix128 _).mp ⟨h i, l i, (ok i).2.1, (ok i).2.2, rfl⟩⟩⟩
  · rintro ⟨t,q,ok⟩
    choose h l hh hl eqn using fun i => (radix128 _).mpr (ok i).2
    exact ⟨t,h,l,fun i => ⟨eqn i ▸ (ok i).1, hh i, hl i⟩⟩

/-- The two signed radix-128 digits cover the full interval. Spread six fits uniformly,
whereas the aligned odd and large magnitudes at spread seven have no common encoding. -/
theorem two_i8_slices_cover_spread_six_sharply :
    (∀ N : ℤ, (∃ h l : ℤ, |h| ≤ 127 ∧ |l| ≤ 127 ∧ N = 128*h+l) ↔ |N| ≤ 16383) ∧
    (∀ (m s : ℕ), m ≤ 255 → s ≤ 6 → m * 2^s ≤ 16383) ∧
    (∀ (d : Fin 32 → ℤ) (nz : ∃ i, d i ≠ 0), fitsTwoSlices d ↔
      ∀ i, |d i| ≤ 2 ^ commonTwos d nz * 16383) ∧
    ¬ fitsTwoSlices (![131, 255 * 2^7] : Fin 2 → ℤ) := by
  refine ⟨radix128, fun m s hm hs => (Nat.mul_le_mul hm (Nat.pow_le_pow_right (by decide) hs)).trans
    (by decide), fun d nz => (two_slice_equiv d).trans (slice_criterion d nz _ (by decide)), ?_⟩
  let d : Fin 2 → ℤ := ![131, 255 * 2^7]
  have nz : ∃ i, d i ≠ 0 := ⟨0, by decide⟩
  have v : commonTwos d nz = 0 := by
    by_contra h
    have dvd := (common_divisor d nz 1).mpr (by omega) 0
    exact (by decide : ¬ (2 : ℤ)^1 ∣ d 0) dvd
  intro h
  have large := (slice_criterion d nz _ (by decide : (0 : ℤ) ≤ 16383)).mp ((two_slice_equiv d).mp h) 1
  rw [v] at large
  exact (by decide : ¬ |d 1| ≤ (2 : ℤ)^0 * 16383) large


/-! ## Equal-issue schedules -/

/-- Packing equivalences and instruction counts for a width divisible by four. -/
theorem gfx906_packed_issue_ratio (K : ℕ) (hK : 4 ∣ K) :
    Nonempty (Fin (K/2) × Fin 2 ≃ Fin K) ∧ Nonempty (Fin (K/4) × Fin 4 ≃ Fin K) ∧
    2 * (K/2) = K ∧ 4 * (K/4) = K ∧ ((2560 : ℕ) / 2, (2560 : ℕ) / 4) = (1280, 640) := by
  obtain ⟨n, hn⟩ := hK
  exact ⟨⟨finProdFinEquiv.trans (finCongr (by omega))⟩,
    ⟨finProdFinEquiv.trans (finCongr (by omega))⟩, by omega, by omega, rfl⟩

/-- Coarse scan, row-linear exact replay and overhead, in units of a native pass. -/
theorem router_time_and_strict_crossover (T φ c : ℝ) (hT : 0 < T) :
    T / 4 + φ * T + c * T = T * (1/4 + φ + c) ∧
    (T * (1/4 + φ + c) < T ↔ φ + c < 3/4) := by
  refine ⟨by ring, ?_⟩
  nth_rw 2 [← mul_one T]
  rw [mul_lt_mul_iff_right₀ hT]
  constructor <;> intro h <;> linarith

/-- Exact rational roof and measured-baseline projections at fifteen survivors. -/
theorem router_fifteen_of_512_roof (c : ℚ) :
    let f : ℚ := 1/4 + 15/512
    f = 143/512 ∧ 1/f = 512/143 ∧ 7.23*f = 103389/51200 ∧
    7.23*f = 2.01931640625 ∧ 7.77*f = 2.17013671875 ∧ (f+c < 1 ↔ c < 369/512) := by
  dsimp only
  norm_num
  constructor <;> intro h <;> linarith

/-- Full rectangular slice expansion, ordered-pair count, speedup and strict crossover. -/
theorem rectangular_slice_time {K A B : ℕ} (a : Fin A → Fin K → ℤ) (b : Fin B → Fin K → ℤ)
    (hA : 0 < A) (hB : 0 < B) (T R c : ℝ) (hT : 0 < T) (hR : 0 < R) (hc : 0 ≤ c) :
    let P : ℝ := (A : ℝ) * B
    let time := (P+c) * (T/R)
    Fintype.card (Fin A × Fin B) = A * B ∧
    (∑ k, (∑ i, a i k) * (∑ j, b j k)) = ∑ i, ∑ j, ∑ k, a i k * b j k ∧
    T/time = R/(P+c) ∧ (time < T ↔ P+c < R) := by
  intro P time
  have hp : 0 < P+c := add_pos_of_pos_of_nonneg (by dsimp [P]; positivity) hc
  refine ⟨by simp, MoEPrefetchAndExactSuperaccumulators.ozaki_slice_identity .., ?_, ?_⟩
  · dsimp only [time]; field_simp
  · change (P+c) * (T/R) < T ↔ _
    rw [← mul_div_assoc, div_lt_iff₀ hR, mul_comm T R, mul_lt_mul_iff_left₀ hT]

/-- Slice pairs inside the rectangle and on or below diagonal t. -/
def sliceTriangle (A B t : ℕ) := (range A ×ˢ range B).filter fun p => p.1 + p.2 ≤ t

/-- Rowwise clipping counts a rectangular triangle of passes. The binomial count applies
inside both dimensions, giving three passes and a one-pass overhead budget at depth one. -/
theorem triangular_pass_count_and_crossover (A B t : ℕ) (c : ℚ) :
    (sliceTriangle A B t).card = ∑ i ∈ range (min A (t+1)), min B (t+1-i) ∧
    (t < min A B → (sliceTriangle A B t).card = (t+2).choose 2) ∧
    (2 ≤ A → 2 ≤ B → (sliceTriangle A B 1).card = 3 ∧
      (4 : ℚ)/(sliceTriangle A B 1).card = 4/3 ∧
      (0 ≤ c → (1 < 4/((sliceTriangle A B 1).card+c) ↔ c < 1))) := by
  have clipped (d : ℕ) : (sliceTriangle A B d).card =
      ∑ i ∈ range (min A (d+1)), min B (d+1-i) := by
    let rows := range (min A (d+1))
    let cols := fun i => range (min B (d+1-i))
    have eqn : (sliceTriangle A B d).card = (rows.sigma cols).card := by
      apply card_bij (fun p _ => (⟨p.1, p.2⟩ : Σ _ : ℕ, ℕ))
      · rintro ⟨i,j⟩ h
        simp [sliceTriangle] at h
        simp [rows, cols]; omega
      · rintro ⟨i,j⟩ _ ⟨a,b⟩ _ eqn
        cases eqn; rfl
      · rintro ⟨i,j⟩ h
        simp [rows, cols] at h
        exact ⟨(i,j), by simp [sliceTriangle]; omega, rfl⟩
    simpa [rows, cols] using eqn
  have square (d : ℕ) (hd : d < min A B) :
      (sliceTriangle A B d).card = (d+2).choose 2 := by
    have eqn : sliceTriangle A B d =
        (MoEPrefetchAndExactSuperaccumulators.sliceSquare (d+1)).filter (fun p => p.1+p.2 < d+1) := by
      ext ⟨i,j⟩
      simp [sliceTriangle, MoEPrefetchAndExactSuperaccumulators.sliceSquare]
      omega
    rw [eqn, (MoEPrefetchAndExactSuperaccumulators.triangular_slice_counts _).2, Nat.choose_two_right]
    simp [Nat.mul_comm]
  refine ⟨clipped _, square _, fun ha hb => ?_⟩
  have three := (square 1 (by omega)).trans (by decide : (1+2).choose 2 = 3)
  rw [three]
  refine ⟨rfl, rfl, fun hc => ?_⟩
  push_cast
  rw [lt_div_iff₀ (by linarith), one_mul]
  constructor <;> intro h <;> linarith

open scoped Matrix.Norms.Frobenius in
/-- The missed low-low product is bounded in Frobenius norm, including for rectangular GEMMs. -/
theorem three_pass_frobenius_residual {m k n : ℕ} (A H L : Matrix (Fin m) (Fin k) ℝ)
    (B J M : Matrix (Fin k) (Fin n) ℝ) (ha : A = H + L) (hb : B = J + M) :
    let C := H*J + H*M + L*J
    A*B-C = L*M ∧ ‖A*B-C‖ ≤ ‖L‖*‖M‖ ∧
    (‖L‖ ≤ ‖A‖ / 2^7 → ‖M‖ ≤ ‖B‖ / 2^7 → ‖A*B-C‖ ≤ ‖A‖*‖B‖ / 2^14) := by
  intro C
  have eqn : A*B-C = L*M := by rw [ha, hb]; simp only [C, Matrix.add_mul, Matrix.mul_add]; abel
  rw [eqn]
  refine ⟨rfl, Matrix.frobenius_norm_mul .., fun h₁ h₂ => (Matrix.frobenius_norm_mul ..).trans ?_⟩
  calc
    _ ≤ _ := mul_le_mul h₁ h₂ (norm_nonneg _) (by positivity)
    _ = _ := by ring

/-- Recover the signed value after packing a digit into eight bits. -/
def i8Decode (x : ℤ) := (BitVec.ofInt 8 x).toInt

/-- Byte-decoded matrix product with a wrapping signed 32-bit accumulator. -/
def integerPass {m k n : ℕ} (A : Matrix (Fin m) (Fin k) ℤ) (B : Matrix (Fin k) (Fin n) ℤ) :
    Matrix (Fin m) (Fin n) ℤ :=
  fun i j => (BitVec.ofInt 32 (∑ l, i8Decode (A i l) * i8Decode (B l j))).toInt

/-- Every entry of an integer operand fits the signed byte range. -/
def byteRange {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℤ) := ∀ i j, A i j ∈ Set.Icc (-128) 127

private theorem pass_exact {m k n : ℕ} (A : Matrix (Fin m) (Fin k) ℤ) (B : Matrix (Fin k) (Fin n) ℤ)
    (ha : byteRange A) (hb : byteRange B) (acc : ∀ i j, (A*B) i j ∈ Set.Ico (-(2^31)) (2^31)) :
    integerPass A B = A*B := by
  have decode (x : ℤ) (h : x ∈ Set.Icc (-128) 127) : i8Decode x = x :=
    BitVec.toInt_ofInt_eq_self (by decide) h.1 (by have := h.2; omega)
  ext i j
  simp only [integerPass, decode _ (ha _ _), decode _ (hb _ _)]
  exact BitVec.toInt_ofInt_eq_self (by decide) (acc i j).1 (acc i j).2

/-- Three actual byte passes suffice when all six operand planes and all i32 accumulators fit.
Reconstruction uses unbounded signed integers and the shared coefficient of the cross terms. -/
theorem karatsuba_three_admitted_integer_passes {m k n : ℕ} (b : ℤ) (H L : Matrix (Fin m) (Fin k) ℤ)
    (J M : Matrix (Fin k) (Fin n) ℤ) (hH : byteRange H) (hL : byteRange L) (hHL : byteRange (H+L))
    (hJ : byteRange J) (hM : byteRange M) (hJM : byteRange (J+M))
    (fits : ∀ i j, ∀ v ∈ [(H*J) i j, (L*M) i j, ((H+L)*(J+M)) i j], v ∈ Set.Ico (-(2^31)) (2^31)) :
    let P := integerPass H J
    let Q := integerPass L M
    let cross := integerPass (H+L) (J+M)
    (b • H + L) * (b • J + M) = b^2 • P + b • (cross - P - Q) + Q := by
  dsimp only
  rw [pass_exact H J hH hJ (fun i j => fits i j _ (by simp)),
    pass_exact L M hL hM (fun i j => fits i j _ (by simp)),
    pass_exact (H+L) (J+M) hHL hJM (fun i j => fits i j _ (by simp))]
  simp only [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul, smul_add,
    smul_sub, smul_smul, sq]
  abel

/-! ## Counterexamples -/

/-- Four full passes saturate the ideal dot4 budget even before packing overhead. -/
theorem full_two_by_two_dot4_loses (c : ℝ) (hc : 0 < c) :
    4/(4+c) < 1 ∧ (4/(4+0) : ℝ) = 1 := by
  exact ⟨(div_lt_one (by linarith)).mpr (by linarith), by norm_num⟩

/-- The third Karatsuba operand can overflow. The unconditional bound is six magnitude bits. -/
theorem karatsuba_i8_overflow_and_six_bit_budget :
    (127 : ℤ) + 127 = 254 ∧ 127 < (254 : ℤ) ∧
    (∀ x y : ℤ, |x| ≤ 63 → |y| ≤ 63 → |x+y| ≤ 126) ∧
    (∀ d : ℕ, 2*d ≤ 127 ↔ d ≤ 63) ∧
    63*64+63 = (4095 : ℕ) ∧ 127*128+127 = (16383 : ℕ) ∧ 4*4096 = (16384 : ℕ) := by
  exact ⟨rfl, by decide, fun x y hx hy => (abs_add_le ..).trans (by omega), fun _ => by omega,
    rfl, rfl, rfl⟩

/-- Two BF16 powers with spread forty defeat a common half shift, even with subnormals. -/
theorem bf16_spread_forty_half_failure :
    bfValue false 128 20 = 2^20 ∧ bfValue false 128 (-20) = 2^(-20 : ℤ) ∧
    (¬ ∃ E : ℤ, 20-E ≤ 15 ∧ -14 ≤ -20-E) ∧ (¬ ∃ E : ℤ, 20-E ≤ 15 ∧ -24 ≤ -20-E) := by
  exact ⟨by decide +kernel, by decide +kernel, by omega, by omega⟩


private theorem ranked_prefix (k n : ℕ) (h : k ≤ n) (s : ℕ → ℚ) (mono : Antitone s) :
    rankedIDs k (List.range n) s = List.range k := by
  unfold rankedIDs
  rw [List.mergeSort_of_pairwise, List.take_range, Nat.min_eq_left h]
  apply List.pairwise_lt_range.imp
  intro i j lt
  apply decide_eq_true
  exact (mono lt.le).lt_or_eq.elim Or.inl fun he => Or.inr ⟨he.symm, lt.le⟩

/-- A singleton zero box keeps all 512 rows, with the native lower-ID tie order. -/
theorem flat_router_all_survive (T : ℚ) (hT : 0 < T) :
    let V := range 512
    let τ := kthLower V (fun _ => 0) 10
    let S := V.filter (fun _ => τ ≤ 0)
    τ = 0 ∧ S = V ∧ (S.card : ℚ)/512 = 1 ∧
    rankedIDs 10 (List.range 512) (fun _ => (0 : ℚ)) = List.range 10 ∧
    T/4 + T = 5*T/4 ∧ T < 5*T/4 := by
  classical
  intro V τ S
  have zero : τ = 0 := by
    dsimp only [τ, kthLower]
    split
    · rename_i h
      obtain ⟨_, _, eqn⟩ := mem_image.mp (min'_mem _ h)
      exact eqn.symm
    · rfl
  have full : S = V := by simp [S, zero]
  refine ⟨zero, full, ?_, ranked_prefix _ _ (by decide) _ (fun _ _ _ => le_rfl), by ring, by linarith⟩
  rw [full]; norm_num [V]

/-- Binary32 nearest-even addition on finite dyadic replay values. -/
def rnAdd (a b : ℚ) := roundBinary32 (a+b)

/-- Per-lane full-row exponential sum for the 512-expert wave. -/
def waveTotal (mass : ℕ → ℚ) := butterfly rnAdd fullStrides (laneSum rnAdd 0 mass)

/-- Rounded mass times the rounded reciprocal of its lane’s full sum. -/
def rnProb (mass : ℕ → ℚ) (i : ℕ) :=
  let s := waveTotal mass (i % 64)
  roundBinary32 (mass i * (if 0 < s then roundBinary32 (1/s) else 0))

/-- Ten IDs ranked by stored probability with lower-ID ties. -/
def waveIDs (mass : ℕ → ℚ) := rankedIDs 10 (List.range 512) (rnProb mass)

/-- Shifted mass for each expert in a row with two leading constant runs. -/
def massRuns (a b : ℚ) (first second i : ℕ) :=
  if i < first then a else if i < second then b else 0

private theorem sparse_lane (a b : ℚ) (n m : ℕ) (hn : n ≤ 64) (hm : m ≤ 64)
    (ha : rnAdd 0 a = a ∧ rnAdd a 0 = a) (hb : rnAdd 0 b = b ∧ rnAdd b 0 = b) :
    laneSum rnAdd 0 (massRuns a b n m) = massRuns a b n m := by
  funext l
  have tail (c : ℕ) (hc : 0 < c) : massRuns a b n m (64*c+l) = 0 := by
    simp [massRuns, show ¬ 64*c+l < n by omega, show ¬ 64*c+l < m by omega]
  have fixed : rnAdd 0 (massRuns a b n m l) = massRuns a b n m l ∧
      rnAdd (massRuns a b n m l) 0 = massRuns a b n m l := by
    unfold massRuns
    split_ifs <;> first | exact ha | exact hb | decide +kernel
  simp only [laneSum, show List.range 8 = [0,1,2,3,4,5,6,7] by decide,
    List.foldl_cons, List.foldl_nil, Nat.mul_zero, Nat.zero_add, tail _ (by decide : 0 < 1),
    tail _ (by decide : 0 < 2), tail _ (by decide : 0 < 3), tail _ (by decide : 0 < 4),
    tail _ (by decide : 0 < 5), tail _ (by decide : 0 < 6), tail _ (by decide : 0 < 7),
    fixed.1, fixed.2]

private theorem runs_total (a b : ℚ) (n m : ℕ) (total : ℚ) (hn : n ≤ 64) (hm : m ≤ 64)
    (ha : rnAdd 0 a = a ∧ rnAdd a 0 = a) (hb : rnAdd 0 b = b ∧ rnAdd b 0 = b)
    (check : ∀ l : Fin 64, butterfly rnAdd fullStrides (massRuns a b n m) l = total) (i : ℕ) :
    waveTotal (massRuns a b n m) (i%64) = total := by
  unfold waveTotal
  rw [sparse_lane _ _ _ _ hn hm ha hb]
  exact check ⟨i%64, Nat.mod_lt _ (by decide)⟩

/-- The raw-logit fixture in which the first two distinct scores share an exponential word. -/
def tinyLogit (i : ℕ) : ℚ := if i = 0 then -(2^(-26 : ℤ)) else if i < 11 then 0 else -256

private theorem tiny_raw_order : rankedIDs 10 (List.range 512) tinyLogit = (List.range 10).map (·+1) := by
  let r := fun i j : ℕ => tinyLogit j < tinyLogit i ∨ tinyLogit i = tinyLogit j ∧ i ≤ j
  let : Std.Total r := ⟨fun i j => by
    dsimp [r]
    rcases lt_trichotomy (tinyLogit i) (tinyLogit j) with lt | eqn | gt
    · exact Or.inr (Or.inl lt)
    · rcases le_total i j with h | h
      · exact Or.inl (Or.inr ⟨eqn, h⟩)
      · exact Or.inr (Or.inr ⟨eqn.symm, h⟩)
    · exact Or.inl (Or.inl gt)⟩
  let : IsTrans ℕ r := ⟨fun i j k => by dsimp [r]; grind⟩
  let : Std.Antisymm r := ⟨fun i j => by dsimp [r]; grind⟩
  unfold rankedIDs
  rw [List.mergeSort_eq_insertionSort r]
  decide +kernel

private theorem tiny_exp_word : RNword (Real.exp (-(2^(-26 : ℤ)))) = 0x3f800000 := by
  let x : ℝ := -(2^(-26 : ℤ))
  have lower := Real.add_one_le_exp x
  have upper : Real.exp x ≤ 1 := Real.exp_le_one_iff.mpr (by dsimp [x]; norm_num)
  have cell : InRoundCell 0x3f800000 (Real.exp x) := by
    refine ⟨by rw [lastFiniteWord]; decide, ?_, ?_⟩
    · intro j hj
      have eqn : j = 0x3f7fffff := by omega
      subst j
      apply Or.inl
      apply lt_of_lt_of_le _ lower
      norm_num [MoERouterTilingAndSubspace.binary32Units, x]
    · intro _ h
      have mid := h.elim LT.lt.le (fun t => t.1.le)
      have := mid.trans upper
      norm_num [MoERouterTilingAndSubspace.binary32Units] at this
  rw [RNword, (cell_iff _ _).mp cell]
  rfl

/-- An elementary-function collision promotes lower ID zero over raw winner ten. -/
theorem raw_logit_cut_can_change_published_ids (expf : ℚ → ℚ)
    (tiny : expf (-(2^(-26 : ℤ))) = 1) (one : expf 0 = 1) (zero : expf (-256) = 0) :
    rankedIDs 10 (List.range 512) tinyLogit = (List.range 10).map (·+1) ∧
    waveIDs (expf ∘ tinyLogit) = List.range 10 ∧ RNword (Real.exp (-(2^(-26 : ℤ)))) = 0x3f800000 := by
  have mass : expf ∘ tinyLogit = massRuns 1 0 11 11 := by
    funext i
    simp only [Function.comp_apply, tinyLogit, apply_ite expf, one, zero, tiny, massRuns]
    split_ifs <;> first | rfl | omega
  have sums := runs_total 1 0 11 11 11 (by decide) (by decide) (by decide +kernel)
    (by decide +kernel) (by decide +kernel)
  refine ⟨tiny_raw_order, ?_, tiny_exp_word⟩
  rw [mass]
  apply ranked_prefix _ _ (by decide)
  intro i j hij
  simp only [rnProb, sums, show (0 : ℚ) < 11 by decide, ite_true, massRuns, ite_self]
  split_ifs <;> first | rfl | decide +kernel | omega

/-- Ten zero logits and four variable tail logits, followed by the fixed cold tail. -/
def tailRow (x : ℚ) (i : ℕ) : ℚ := if i < 10 then 0 else if i < 14 then x else -256

/-- Selected probability at its publication lane, with zero in the other lanes. -/
def selectedLane (mass : ℕ → ℚ) (ids : List ℕ) (i : ℕ) :=
  ((ids[i]?).map (rnProb mass)).getD 0

/-- Per-lane rounded butterfly sum of the selected probabilities. -/
def selectedTotal (p : ℕ → ℚ) := butterfly rnAdd selectedStrides p

/-- Pack the final rounded product after selected-probability normalization. -/
def normalizedWord (p : ℕ → ℚ) (i : ℕ) : BitVec 32 :=
  let s := selectedTotal p i
  BitVec.ofNat 32 (packFinite (roundBinary32 (p i * (if 0 < s then roundBinary32 (1/s) else 1))))

private theorem tier_order (f : ℚ → ℚ) (b : ℚ) (h : f b ≤ f 1) (t : f 0 ≤ f b) :
    Antitone (fun i => f (massRuns 1 b 10 14 i)) := by
  intro i j hij
  simp only [massRuns]
  split_ifs <;> first | omega | rfl | exact h | exact t | exact t.trans h

private theorem fixture_trace (b total : ℚ) (pw sw out : BitVec 32) (ht : 0 < total)
    (hb : rnAdd 0 b = b ∧ rnAdd b 0 = b)
    (full : ∀ l : Fin 64, butterfly rnAdd fullStrides (massRuns 1 b 10 14) l = total)
    (gap : roundBinary32 (b * roundBinary32 (1/total)) < roundBinary32 (1 * roundBinary32 (1/total)))
    (tail : roundBinary32 (0 * roundBinary32 (1/total)) ≤ roundBinary32 (b * roundBinary32 (1/total)))
    (packed : BitVec.ofNat 32 (packFinite (roundBinary32 (1 * roundBinary32 (1/total)))) = pw)
    (last : let p := fun i : ℕ => if i < 10 then roundBinary32 (1 * roundBinary32 (1/total)) else 0
      ∀ j : Fin 10, BitVec.ofNat 32 (packFinite (selectedTotal p j)) = sw ∧ normalizedWord p j = out) :
    let mass := massRuns 1 b 10 14
    let ids := waveIDs mass
    let lane := selectedLane mass ids
    ids = List.range 10 ∧ (∀ l : Fin 64, waveTotal mass l = total) ∧
    (∀ j : Fin 10, BitVec.ofNat 32 (packFinite (rnProb mass j)) = pw ∧
      BitVec.ofNat 32 (packFinite (selectedTotal lane j)) = sw ∧ normalizedWord lane j = out) ∧
    ∀ i < 10, ∀ j ≥ 10, rnProb mass j < rnProb mass i := by
  intro mass ids lane
  have sums := runs_total 1 b 10 14 total (by decide) (by decide) (by decide +kernel) hb full
  have prob (i : ℕ) : rnProb mass i = roundBinary32 (mass i * roundBinary32 (1/total)) := by
    simp only [rnProb, mass, sums, ite_eq_left ht]
  have winners : ids = List.range 10 := by
    apply ranked_prefix _ _ (by decide)
    intro i j hij
    rw [prob, prob]
    exact tier_order (fun v => roundBinary32 (v * roundBinary32 (1/total))) b gap.le tail hij
  have lanes : lane = fun i => if i < 10 then roundBinary32 (1 * roundBinary32 (1/total)) else 0 := by
    funext i
    dsimp only [lane, selectedLane]
    rw [winners]
    by_cases h : i < 10
    · simp [h, prob, mass, massRuns]
    · simp [h]
  refine ⟨winners, fun l => ?_, fun j => ⟨?_, ?_⟩, ?_⟩
  · simpa only [Nat.mod_eq_of_lt l.isLt] using sums l
  · rw [prob]
    change BitVec.ofNat 32 (packFinite (roundBinary32 (massRuns 1 b 10 14 j * _))) = pw
    simpa only [massRuns, ite_eq_left j.isLt] using! packed
  · rw [lanes]
    exact last j
  · intro i hi j hj
    simp only [prob, mass, massRuns, ite_eq_left hi, ite_eq_right (Nat.not_lt.mpr hj)]
    split <;> first | exact gap | exact tail.trans_lt gap

/-- Four strictly excluded tail experts change every one of the ten final binary32 words
by one ULP under nearest-even reciprocal, add and multiply and the stated device expf words. -/
theorem wave64_excluded_tail_changes_all_ten_words (expf : ℚ → ℚ)
    (one : expf 0 = 1) (zero : expf (-256) = 0) (half : expf (finiteValue 0xbf317218) = 1/2) :
    let x := finiteValue 0xbf317218
    let A := expf ∘ tailRow (-256)
    let B := expf ∘ tailRow x
    let a := selectedLane A (waveIDs A)
    let b := selectedLane B (waveIDs B)
    x < 0 ∧ rankedIDs 10 (List.range 512) (tailRow (-256)) = List.range 10 ∧
    rankedIDs 10 (List.range 512) (tailRow x) = List.range 10 ∧
    (∀ j : Fin 10, packFinite (tailRow (-256) j) = 0 ∧ packFinite (tailRow x j) = 0) ∧
    waveIDs A = List.range 10 ∧ waveIDs B = List.range 10 ∧
    (∀ l : Fin 64, waveTotal A l = 10 ∧ waveTotal B l = 12) ∧
    (∀ i < 10, ∀ j ≥ 10, rnProb A j < rnProb A i ∧ rnProb B j < rnProb B i) ∧
    ∀ j : Fin 10, BitVec.ofNat 32 (packFinite (rnProb A j)) = 0x3dcccccd ∧
      BitVec.ofNat 32 (packFinite (rnProb B j)) = 0x3daaaaab ∧
      BitVec.ofNat 32 (packFinite (selectedTotal a j)) = 0x3f800000 ∧
      BitVec.ofNat 32 (packFinite (selectedTotal b j)) = 0x3f555556 ∧
      normalizedWord a j = 0x3dcccccd ∧ normalizedWord b j = 0x3dcccccc := by
  intro x A B a b
  have ma : A = massRuns 1 0 10 14 := by funext i; simp [A, tailRow, massRuns, apply_ite expf, one, zero]
  have mb : B = massRuns 1 (1/2) 10 14 := by
    funext i
    simp [B, tailRow, massRuns, apply_ite expf, one, zero, x, half]
  have ta := fixture_trace 0 10 0x3dcccccd 0x3f800000 0x3dcccccd (by decide)
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (by decide +kernel)
  have tb := fixture_trace (1/2) 12 0x3daaaaab 0x3f555556 0x3dcccccc (by decide)
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (by decide +kernel)
  have raw (v : ℚ) (lo : -256 ≤ v) (hi : v ≤ 0) :
      rankedIDs 10 (List.range 512) (tailRow v) = List.range 10 := by
    apply ranked_prefix _ _ (by decide)
    intro i j hij
    unfold tailRow
    split_ifs <;> first | omega | rfl
  dsimp only [a, b]
  rw [ma, mb]
  exact ⟨by decide +kernel, raw _ le_rfl (by decide), raw x (by decide +kernel) (by decide +kernel),
    fun j => by simp [tailRow, j.isLt, packFinite], ta.1, tb.1,
    fun l => ⟨ta.2.1 l, tb.2.1 l⟩, fun i hi j hj => ⟨ta.2.2.2 i hi j hj, tb.2.2.2 i hi j hj⟩,
    fun j => ⟨(ta.2.2.1 j).1, (tb.2.2.1 j).1, (ta.2.2.1 j).2.1, (tb.2.2.1 j).2.1,
      (ta.2.2.1 j).2.2, (tb.2.2.1 j).2.2⟩⟩

end MLResearch.MI50Dot4LiftingAndCertifiedRouter

