/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.MeanInequalitiesPow
import Mathlib.MeasureTheory.Measure.Lebesgue.EqHaar
import Mathlib.Tactic
import MLResearch.GQAAdjacentFieldTransfers
import MLResearch.GQAAnisotropicCoveringAndSketch
import MLResearch.VLMTokenMergingAndMRoPE

/-!
# Entropy, causal wavelets, and temporal reuse in grouped-query attention

Uniform prefixes describe ordered attention rows. Their tails determine the entropy
cost of retaining a fixed head. Dyadic sibling blocks give localized Haar and
piecewise-linear details. A frozen block can be rescored by transporting its centered
logit enclosure to the new query, including its rotary position.
-/

namespace MLResearch.GQAEntropyPhaseWaveletAndReuse

noncomputable section

open Finset Matrix MeasureTheory
open scoped Matrix RealInnerProductSpace MeasureTheory
open GQAAdjacentFieldTransfers (leftI rightI halfN Tile)
open GQAAnisotropicCoveringAndSketch (len dot_cs)
open VLMTokenMergingAndMRoPE (attentionMean attention_perturbation_bound)

variable {ι E : Type*} {n d : ℕ}

/-! ## Ordered rows and prefix slices -/

/-- The uniform row ending at index `m` (prefix length `m+1`). -/
def uniformPrefix (m i : Fin n) : ℝ := if i ≤ m then ((m.val : ℝ)+1)⁻¹ else 0

/-- The row represented by barycentric coordinates on the uniform prefixes. -/
def prefixRow (w : Fin n → ℝ) (i : Fin n) := ∑ m, w m * uniformPrefix m i

/-- Mass in coordinates at or beyond zero-based index `k`. -/
def tail (k : ℕ) (p : Fin n → ℝ) := ∑ i ∈ univ.filter (fun i : Fin n => k ≤ i.val), p i

private theorem prefix_nonneg (m i : Fin n) : 0 ≤ uniformPrefix m i := by
  unfold uniformPrefix
  split <;> positivity

private theorem prefix_mass (m : Fin n) : ∑ i, uniformPrefix m i = 1 := by
  have h : (univ.filter fun i : Fin n => i ≤ m) = Iic m := by ext; simp
  simp [uniformPrefix, ← sum_filter, h, Fin.card_Iic, show (m.val : ℝ)+1 ≠ 0 by positivity]

/-- The closed finite probability simplex in coordinate space. -/
def simplex (N : ℕ) : Set (Fin N → ℝ) := {p | (∀ i, 0 ≤ p i) ∧ ∑ i, p i = 1}

private theorem simplex_compact : IsCompact (simplex n) := by
  apply IsCompact.of_isClosed_subset (isCompact_Icc (a := (0 : Fin n → ℝ)) (b := 1))
  · have h : {p : Fin n → ℝ | ∀ i, 0 ≤ p i} = ⋂ i : Fin n, {p | 0 ≤ p i} := by ext; simp
    change IsClosed ({p : Fin n → ℝ | ∀ i, 0 ≤ p i} ∩ {p | ∑ i, p i = 1})
    rw [h]
    exact (isClosed_iInter (fun i => isClosed_le continuous_const (continuous_apply i))).inter
      (isClosed_eq (by fun_prop) continuous_const)
  · intro w hw
    exact ⟨hw.1, fun i => (single_le_sum (fun j _ => hw.1 j) (mem_univ i)).trans_eq hw.2⟩

private theorem prefix_decomposition (p : Fin n → ℝ) (hp : ∀ i, 0 ≤ p i)
    (hs : ∑ i, p i = 1) (ho : Antitone p) :
    ∃ w ∈ simplex n, prefixRow w = p := by
  let x (j : ℕ) := if h : j < n then p ⟨j,h⟩ else 0
  let w (m : Fin n) := ((m.val : ℝ)+1)*(x m-x (m.val+1))
  have hd (m : Fin n) : 0 ≤ x m - x (m.val+1) := by
    simp only [x, dite_eq_left m.isLt]
    split_ifs <;> first | exact sub_nonneg.mpr (ho (by exact Nat.le_succ _)) | simp [hp]
  have he (i : Fin n) : prefixRow w i = p i := by
    have ht : (∑ j ∈ range n, if i.val ≤ j then x j - x (j+1) else 0) =
        ∑ j ∈ Ico i.val n, (x j - x (j+1)) := by
      rw [← sum_filter]
      congr 1
      ext; simp [and_comm]
    have hterm (m : Fin n) : w m * uniformPrefix m i =
        if i.val ≤ m.val then x m - x (m.val+1) else 0 := by
      dsimp [uniformPrefix,w]
      by_cases hl : i ≤ m
      · simp only [ite_eq_left hl, ite_eq_left (show i.val ≤ m.val from hl)]
        field_simp
      · simp [hl, show ¬i.val ≤ m.val from hl]
    simp only [prefixRow, hterm]
    rw [Fin.sum_univ_eq_sum_range (fun j => if i.val ≤ j then x j-x (j+1) else 0), ht, sum_Ico_eq_sub _ i.isLt.le]
    simp only [← neg_sub (x (_+1)) (x _), sum_neg_distrib, sum_range_sub]
    simp [x, i.isLt]
  refine ⟨w, ⟨fun m => mul_nonneg (by positivity) (hd m), ?_⟩, funext he⟩
  calc
    ∑ m, w m = ∑ m, ∑ i, w m * uniformPrefix m i := by simp [← mul_sum, prefix_mass]
    _ = ∑ i, prefixRow w i := sum_comm
    _ = 1 := by simpa only [he] using hs

private theorem tail_mix (k : ℕ) (w : Fin n → ℝ) :
    tail k (prefixRow w) = ∑ m, w m * tail k (uniformPrefix m) := by
  simp only [tail, prefixRow, mul_sum]
  exact sum_comm

/-- The sharp homogeneous Rényi coefficient is the largest tail power sum of a
uniform prefix. The maximizer on the right is itself an ordered row. -/
theorem renyi_tail_sharp (p : Fin n → ℝ) (k : ℕ) (hk : k < n) (α : ℝ)
    (hα : 0 < α) (h1 : α < 1) (hp : ∀ i, 0 ≤ p i) (ho : Antitone p) (hs : ∑ i, p i = 1) :
    let A := ∑ i, p i ^ α
    ∃ m : Fin n, k ≤ m.val ∧
      tail k (uniformPrefix m) / (∑ i, uniformPrefix m i ^ α)^(1/α) =
        ((m.val+1-k : ℕ) : ℝ) / ((m.val : ℝ)+1)^(1/α) ∧
      tail k p / A^(1/α) ≤ ((m.val+1-k : ℕ) : ℝ) / ((m.val : ℝ)+1)^(1/α) ∧
      ∀ l : Fin n, ((l.val+1-k : ℕ) : ℝ) / ((l.val : ℝ)+1)^(1/α) ≤
        ((m.val+1-k : ℕ) : ℝ) / ((m.val : ℝ)+1)^(1/α) := by
  let A := ∑ i, p i ^ α
  have hA : 0 < A := by
    apply sum_pos' (fun i _ => Real.rpow_nonneg (hp i) _)
    by_contra! h
    have hz (i) := le_antisymm (h i (mem_univ _)) (Real.rpow_nonneg (hp i) α)
    have hzero (i) : p i = 0 := by
      by_contra hne
      exact (Real.rpow_pos_of_pos ((hp i).lt_of_ne' hne) α).ne' (hz i)
    simp [hzero] at hs
  let z (i : Fin n) := p i ^ α / A
  obtain ⟨w, hw, he⟩ := prefix_decomposition z (fun i => div_nonneg (Real.rpow_nonneg (hp i) _) hA.le)
    (by simp [z, ← sum_div, A, hA.ne']) (fun _ _ hij =>
      div_le_div_of_nonneg_right (Real.rpow_le_rpow (hp _) (ho hij) hα.le) hA.le)
  let S := univ.filter (fun i : Fin n => k ≤ i.val)
  let C (m : Fin n) := ((m.val+1-k : ℕ) : ℝ) / ((m.val : ℝ)+1)^(1/α)
  have hC (m : Fin n) : (∑ i ∈ S, (uniformPrefix m i)^(1/α)) = C m := by
    let lo : Fin n := ⟨k,hk⟩
    have hset : S.filter (fun i => i ≤ m) = Icc lo m := by ext; simp only [S,mem_filter,mem_univ,true_and,mem_Icc]; rfl
    have term (i : Fin n) : uniformPrefix m i ^ (1/α) =
        if i ≤ m then (((m.val : ℝ)+1)^(1/α))⁻¹ else 0 := by
      by_cases h : i ≤ m <;> simp [uniformPrefix,h, Real.zero_rpow (inv_ne_zero hα.ne'),
        Real.inv_rpow (by positivity : 0 ≤ (m.val : ℝ)+1)]
    simp only [term, ← sum_filter, hset, sum_const, Fin.card_Icc, nsmul_eq_mul]
    rfl
  obtain ⟨m, hm, hmax⟩ := S.exists_max_image C ⟨⟨k,hk⟩, by simp [S]⟩
  have hall (l) : C l ≤ C m := by
    by_cases hl : l ∈ S
    · exact hmax l hl
    · have hz : l.val+1-k = 0 := by simp [S] at hl; omega
      dsimp [C]; rw [hz]; simp only [Nat.cast_zero,zero_div]; positivity
  have hj (i : Fin n) : (z i)^(1/α) ≤ ∑ m, w m * (uniformPrefix m i)^(1/α) := by
    rw [← he]
    exact Real.rpow_arith_mean_le_arith_mean_rpow univ w _ (fun m _ => hw.1 m) hw.2
      (fun m _ => prefix_nonneg m i) ((le_div_iff₀ hα).mpr (by linarith))
  have pure : tail k (uniformPrefix m)/(∑ i, uniformPrefix m i^α)^(1/α) = C m := by
    let v : ℝ := (m.val:ℝ)+1
    have hv : 0 < v := by dsimp [v]; positivity
    have pow_entry (i : Fin n) : uniformPrefix m i^α =
        if i ≤ m then v⁻¹^α else 0 := by
      by_cases h : i ≤ m <;> simp [uniformPrefix,h,v,Real.zero_rpow hα.ne']
    have count : (univ.filter fun i : Fin n => i ≤ m) = Iic m := by ext; simp
    have mass : (∑ i, uniformPrefix m i^α)^(1/α) = v^(1/α)*v⁻¹ := by
      simp only [pow_entry,← sum_filter,count,sum_const,Fin.card_Iic,Nat.cast_add,Nat.cast_one,nsmul_eq_mul]
      change (v*(v⁻¹^α))^(1/α) = _
      rw [Real.mul_rpow hv.le (Real.rpow_nonneg (inv_nonneg.mpr hv.le) _),
        ← Real.rpow_mul (inv_nonneg.mpr hv.le), mul_one_div_cancel hα.ne', Real.rpow_one]
    rw [mass,← hC]
    change (∑ i ∈ S, uniformPrefix m i)/_ = _
    rw [sum_div]
    apply sum_congr rfl
    intro i _
    by_cases h : i ≤ m
    · simp only [uniformPrefix,ite_eq_left h]
      change v⁻¹ / (v^(1/α)*v⁻¹) = v⁻¹^(1/α)
      rw [Real.inv_rpow hv.le]
      field_simp
    · simp [uniformPrefix,h,Real.zero_rpow (inv_ne_zero hα.ne')]
  refine ⟨m, (mem_filter.mp hm).2, pure, ?_, hall⟩
  change (∑ i ∈ S, p i)/A^(1/α) ≤ C m
  calc
    _ = ∑ i ∈ S, (z i)^(1/α) := by
      rw [sum_div]
      apply sum_congr rfl
      intro i _
      dsimp only [z]
      rw [Real.div_rpow (Real.rpow_nonneg (hp i) _) hA.le, ← Real.rpow_mul (hp i),
        mul_one_div_cancel hα.ne', Real.rpow_one]
    _ ≤ _ := sum_le_sum fun i _ => hj i
    _ = ∑ m, w m * C m := by rw [sum_comm]; simp only [← mul_sum, hC]
    _ ≤ ∑ l, w l * C m := by
      apply sum_le_sum
      intro l _
      exact mul_le_mul_of_nonneg_left (hall l) (hw.1 l)
    _ = _ := by rw [← sum_mul, hw.2, one_mul]

/-- Tail-slice constraints in the barycentric coordinates of the prefix simplex. -/
def slice (t : Fin n → ℝ) (T : ℝ) :=
  {w ∈ simplex n | ∑ i, w i*t i = T}

private theorem direction {a b c : Fin n} (hab : a ≠ b) (hac : a ≠ c) (hbc : b ≠ c)
    (t : Fin n → ℝ) : ∃ q : Fin n → ℝ, (∑ i, q i) = 0 ∧ (∑ i, q i*t i) = 0 ∧
      (∃ i, q i ≠ 0) ∧ ∀ i, i ≠ a → i ≠ b → i ≠ c → q i = 0 := by
  let pick (j : Fin n) (v : ℝ) (i : Fin n) := if i = j then v else 0
  have step (x y z : ℝ) (h : x+y+z=0) (ht : x*t a+y*t b+z*t c=0) (hn : x ≠ 0 ∨ z ≠ 0) :
      ∃ q : Fin n → ℝ, (∑ i, q i) = 0 ∧ (∑ i, q i*t i) = 0 ∧
        (∃ i, q i ≠ 0) ∧ ∀ i, i ≠ a → i ≠ b → i ≠ c → q i = 0 := by
    refine ⟨fun i => pick a x i + pick b y i + pick c z i, ?_, ?_, ?_, ?_⟩
    · simpa [pick, sum_add_distrib] using h
    · simpa [pick, add_mul, ite_mul, sum_add_distrib] using ht
    · rcases hn with hn | hn
      · exact ⟨a, by simpa [pick,hab,hac] using hn⟩
      · exact ⟨c, by simpa [pick,hac.symm,hbc.symm] using hn⟩
    · intro i ha hb hc; simp [pick,ha,hb,hc]
  by_cases he : t a = t b
  · exact step 1 (-1) 0 (by norm_num) (by rw [he]; ring) (by norm_num)
  · exact step (t b-t c) (t c-t a) (t a-t b) (by ring) (by ring) (Or.inr (sub_ne_zero.mpr he))

/-- On a feasible tail slice a continuous concave functional attains its minimum
at a mixture of at most two prefixes. The functional acts on prefix coordinates. -/
theorem tail_slice_two_prefixes (t : Fin n → ℝ) (T : ℝ) (F : (Fin n → ℝ) → ℝ)
    (hF : ContinuousOn F (simplex n)) (hc : ConcaveOn ℝ (simplex n) F)
    (hne : (slice t T).Nonempty) :
    ∃ w ∈ slice t T, IsMinOn F (slice t T) w ∧ (univ.filter fun i => 0 < w i).card ≤ 2 := by
  classical
  let K := slice t T
  have hK : IsCompact K := simplex_compact.inter_right
    (isClosed_eq (by fun_prop : Continuous fun w : Fin n → ℝ => ∑ i, w i*t i) continuous_const)
  have hFK : ContinuousOn F K := hF.mono (fun _ hw => hw.1)
  obtain ⟨u,hu,hmin⟩ := hK.exists_isMinOn hne hFK
  let Q (w : Fin n → ℝ) := ∑ i, w i^2
  have hQ : Continuous Q := by dsimp [Q]; fun_prop
  have hlevel : IsClosed (K ∩ {x | F x = F u}) :=
    hFK.preimage_isClosed_of_isClosed hK.isClosed (isClosed_singleton (x := F u))
  have hcompact := hK.of_isClosed_subset hlevel Set.inter_subset_left
  obtain ⟨w,⟨hw,hval⟩,hmax⟩ := hcompact.exists_isMaxOn ⟨u,hu,rfl⟩ hQ.continuousOn
  have hv : F w = F u := hval
  refine ⟨w,hw,fun y hy => hv ▸ hmin hy, ?_⟩
  by_contra! h
  obtain ⟨a,b,c,ha,hb,hc',hab,hac,hbc⟩ := two_lt_card_iff.mp h
  obtain ⟨q,hq,ht,⟨j,hj⟩,hsupp⟩ := direction hab hac hbc t
  have hsmall (i) : ∀ᶠ s : ℝ in nhds 0, 0 ≤ w i + s*q i := by
    by_cases hp : 0 < w i
    · exact Filter.Eventually.mono ((isOpen_lt continuous_const
          (show Continuous (fun s : ℝ => w i+s*q i) by fun_prop)).mem_nhds
          (show 0 < w i+0*q i by simpa)) (fun _ h => h.le)
    · have hzero := hsupp i (fun e => hp (e ▸ (mem_filter.mp ha).2))
          (fun e => hp (e ▸ (mem_filter.mp hb).2)) (fun e => hp (e ▸ (mem_filter.mp hc').2))
      simp [hzero, hw.1.1 i]
  obtain ⟨ε,hε,he⟩ := Metric.eventually_nhds_iff.mp (Filter.eventually_all.mpr hsmall)
  let δ := ε/2
  let v (s : ℝ) (i : Fin n) := w i+s*q i
  have mem (s : ℝ) (hh : |s| < ε) : v s ∈ K := by
    refine ⟨⟨he (by simpa [Real.dist_eq] using hh), ?_⟩, ?_⟩
    · simp [v, sum_add_distrib, ← mul_sum, hq, hw.1.2]
    · simp [v, add_mul, mul_assoc, sum_add_distrib, ← mul_sum, ht, hw.2]
  have hδ : 0 < δ := by dsimp [δ]; positivity
  have hp := mem δ (by rw [abs_of_pos hδ]; dsimp [δ]; linarith)
  have hm := mem (-δ) (by rw [abs_neg,abs_of_pos hδ]; dsimp [δ]; linarith)
  have hav := hc.2 hp.1 hm.1 (show (0:ℝ) ≤ 1/2 by norm_num) (show (0:ℝ) ≤ 1/2 by norm_num) (by norm_num)
  have mid : (1/2 : ℝ) • v δ + (1/2 : ℝ) • v (-δ) = w := by ext i; simp [v]; ring
  rw [mid] at hav
  simp only [smul_eq_mul] at hav
  have hpmin : F u ≤ F (v δ) := hmin hp
  have hmmin : F u ≤ F (v (-δ)) := hmin hm
  have hp' : F (v δ) = F u := by linarith [hmin hp,hmin hm]
  have hm' : F (v (-δ)) = F u := by linarith [hmin hp,hmin hm]
  have hh : Q (v δ)+Q (v (-δ)) = 2*Q w+2*δ^2*∑ i, q i^2 := by
    simp only [Q, ← sum_add_distrib, mul_sum, v]
    exact sum_congr rfl (fun _ _ => by ring)
  have hpos := sum_pos' (s := univ) (fun i _ => sq_nonneg (q i)) ⟨j,mem_univ _,sq_pos_of_ne_zero hj⟩
  have mp : Q (v δ) ≤ Q w := hmax ⟨hp,hp'⟩
  have mm : Q (v (-δ)) ≤ Q w := hmax ⟨hm,hm'⟩
  linarith [mul_pos (sq_pos_of_pos hδ) hpos]

/-- For a separating root threshold the tail squares are bounded by the squared
total root sum divided by four times the head size. -/
theorem half_tail_fin (H T : Finset ι) (r : ι → ℝ) (x : ℝ) (hh : H.Nonempty)
    (hH : ∀ i ∈ H, x ≤ r i) (hT : ∀ i ∈ T, 0 ≤ r i ∧ r i ≤ x) :
    (∑ i ∈ T, r i^2) ≤ ((∑ i ∈ H, r i)+(∑ i ∈ T, r i))^2 / (4*H.card) := by
  have hp : (0 : ℝ) < H.card := by exact_mod_cast hh.card_pos
  have a := sum_le_sum hH
  simp only [sum_const,nsmul_eq_mul] at a
  have b : (∑ i ∈ T, r i^2) ≤ x*∑ i ∈ T, r i := by
    rw [mul_sum]
    exact sum_le_sum fun i hi => by rw [sq]; exact mul_le_mul_of_nonneg_right (hT i hi).2 (hT i hi).1
  apply (le_div_iff₀ (by positivity)).mpr
  have hn := sum_nonneg (s := T) (fun i hi => (hT i hi).1)
  nlinarith [sq_nonneg ((∑ i ∈ H, r i)-(∑ i ∈ T, r i)),
    mul_nonneg (sub_nonneg.mpr a) hn, mul_nonneg (sub_nonneg.mpr b) hp.le]

/-! ## Exact square-root envelopes -/

/-- A two-level row on nested prefixes of lengths `a` and `b`. -/
def levels (a b : ℕ) (X Y : ℝ) (i : Fin n) : ℝ :=
  if i.val < a then X else if i.val < b then Y else 0

/-- Sum of the coordinate square roots. -/
def rootSum (p : Fin n → ℝ) := ∑ i, Real.sqrt (p i)

private theorem tail_levels (a b k : ℕ) (hab : a ≤ b) (hbn : b ≤ n) (X Y : ℝ) :
    tail k (levels (n := n) a b X Y) =
      (a-k : ℕ)*(X-Y)+(b-k : ℕ)*Y := by
  have count (m : ℕ) (hm : m ≤ n) (z : ℝ) :
      (∑ i : Fin n, if k ≤ i.val ∧ i.val < m then z else 0) = (m-k : ℕ)*z := by
    rw [Fin.sum_univ_eq_sum_range (fun j => if k ≤ j ∧ j < m then z else 0), ← sum_filter]
    have hs : (range n).filter (fun j => k ≤ j ∧ j < m) = Ico k m := by
      ext j
      simp only [mem_filter,mem_range,mem_Ico]
      omega
    simp [hs]
  rw [← count a (hab.trans hbn), ← count b hbn, ← sum_add_distrib]
  unfold tail
  rw [sum_filter]
  exact sum_congr rfl fun i _ => by dsimp [levels]; split_ifs <;> first | omega | ring

private theorem sum_levels (a b : ℕ) (hab : a ≤ b) (hbn : b ≤ n) (X Y : ℝ) :
    (∑ i : Fin n, levels a b X Y i) = a*X+(b-a : ℕ)*Y := by
  have h := tail_levels a b 0 hab hbn X Y
  simp [tail,Nat.cast_sub hab] at h ⊢
  linarith

private theorem sqrt_levels (a b : ℕ) (X Y : ℝ) :
    (fun i : Fin n => Real.sqrt (levels a b X Y i)) = levels a b (Real.sqrt X) (Real.sqrt Y) := by
  ext i; simp only [levels]; split_ifs <;> simp

private theorem levels_sorted (a b : ℕ) {X Y : ℝ} (hy : 0 ≤ Y) (hxy : Y ≤ X) :
    Antitone (levels (n := n) a b X Y) := by
  intro i j hij
  have hl : i.val ≤ j.val := hij
  dsimp [levels]
  split_ifs <;> first | assumption | rfl | omega | linarith

private theorem levels_nonneg (a b : ℕ) {X Y : ℝ} (hx : 0 ≤ X) (hy : 0 ≤ Y) :
    ∀ i : Fin n, 0 ≤ levels a b X Y i := by intro i; unfold levels; split_ifs <;> positivity

/-- Difference of the two root levels, at square-root sum `s` and multiplicities `a,d`. -/
def rootGap (a d s : ℝ) := Real.sqrt ((a+d-s^2)/(a*d))

/-- Larger square root of a probability on a two-prefix edge. -/
def headRoot (a d s : ℝ) := (s+d*rootGap a d s)/(a+d)

/-- Smaller square root of a probability on a two-prefix edge. -/
def tailRoot (a d s : ℝ) := (s-a*rootGap a d s)/(a+d)

private theorem roots_spec {a d s : ℝ} (ha : 0 < a) (hd : 0 < d)
    (hs : Real.sqrt a ≤ s) (hb : s ≤ Real.sqrt (a+d)) :
    0 ≤ tailRoot a d s ∧ tailRoot a d s ≤ headRoot a d s ∧
    a*headRoot a d s+d*tailRoot a d s = s ∧
    a*headRoot a d s^2+d*tailRoot a d s^2 = 1 := by
  have h0 := (Real.sqrt_nonneg a).trans hs
  have hA := (Real.sqrt_le_iff.mp hs).2
  have hB := (Real.le_sqrt h0 (by positivity)).mp hb
  have hg : (rootGap a d s)^2 = (a+d-s^2)/(a*d) :=
    Real.sq_sqrt (div_nonneg (by linarith) (mul_pos ha hd).le)
  have he := (eq_div_iff (mul_pos ha hd).ne').mp hg
  have hn : 0 ≤ rootGap a d s := Real.sqrt_nonneg _
  have hh : a*rootGap a d s ≤ s := by
    apply le_of_sq_le_sq _ h0
    rw [mul_pow]
    apply le_of_mul_le_mul_left (a := d) _ hd
    nlinarith [mul_nonneg (add_pos ha hd).le (sub_nonneg.mpr hA), congrArg (a*·) he]
  dsimp [tailRoot,headRoot]
  refine ⟨div_nonneg (by linarith) (by positivity), div_le_div_of_nonneg_right
    (by nlinarith [mul_nonneg hd.le hn, mul_nonneg ha.le hn]) (by positivity), ?_, ?_⟩
  · field_simp; ring
  · field_simp
    linear_combination (a+d)*he

private theorem root_inverse {a d X Y : ℝ} (ha : 0 < a) (hd : 0 < d)
    (hy : 0 ≤ Y) (hxy : Y ≤ X) (hm : a*X^2+d*Y^2=1) :
    let s := a*X+d*Y
    Real.sqrt a ≤ s ∧ s ≤ Real.sqrt (a+d) ∧ tailRoot a d s = Y := by
  let s := a*X+d*Y
  have hx := hy.trans hxy
  have h0 : 0 ≤ s := by dsimp [s]; positivity
  have he : a+d-s^2 = a*d*(X-Y)^2 := by
    dsimp [s]
    linear_combination -(a+d)*hm
  have hg : rootGap a d s = X-Y := by
    simp only [rootGap,he,mul_div_cancel_left₀ _ (mul_pos ha hd).ne',
      Real.sqrt_sq (sub_nonneg.mpr hxy)]
  refine ⟨Real.sqrt_le_iff.mpr ⟨h0, ?_⟩, Real.le_sqrt_of_sq_le (by
    nlinarith [mul_nonneg (mul_pos ha hd).le (sq_nonneg (X-Y))]), ?_⟩
  · change a ≤ s^2
    dsimp [s]
    have h : 0 ≤ a*d*Y*(2*X-Y)+d^2*Y^2 := by
      have : 0 ≤ 2*X-Y := by linarith
      positivity
    nlinarith [congrArg (a*·) hm]
  · change (s-a*rootGap a d s)/(a+d) = Y
    rw [hg,div_eq_iff (add_pos ha hd).ne']
    dsimp [s]; ring

private theorem tailRoot_mono {a d s t : ℝ} (ha : 0 < a) (hd : 0 < d) (hs : 0 ≤ s) (hst : s ≤ t) :
    tailRoot a d s ≤ tailRoot a d t := by
  have hg : rootGap a d t ≤ rootGap a d s := Real.sqrt_le_sqrt
    (div_le_div_of_nonneg_right (sub_le_sub_left (pow_le_pow_left₀ hs hst 2) _) (mul_pos ha hd).le)
  apply div_le_div_of_nonneg_right _ (add_pos ha hd).le
  linarith [mul_le_mul_of_nonneg_left hg ha.le]

/-- The extremal row on the edge with prefix lengths `a ≤ b`, including the
pure-prefix case and saturation of the square-root budget at `√b`. -/
def capRow (N a b : ℕ) (S : ℝ) : Fin N → ℝ :=
  if a = b then levels a b ((a : ℝ)⁻¹) 0 else
    let s := min S (Real.sqrt b)
    levels a b (headRoot a (b-a : ℕ) s ^ 2) (tailRoot a (b-a : ℕ) s ^ 2)

/-- Feasible nonempty prefix pairs for a square-root budget. -/
def prefixPairs (N : ℕ) (S : ℝ) :=
  ((range (N+1)) ×ˢ (range (N+1))).filter (fun ab =>
    0 < ab.1 ∧ ab.1 ≤ ab.2 ∧ Real.sqrt ab.1 ≤ S)

/-- Ordered probability rows below a square-root budget. -/
def budgetRows (N : ℕ) (S : ℝ) := {p ∈ simplex N | Antitone p ∧ rootSum p ≤ S}

private theorem cap_feasible {a b : ℕ} {S : ℝ} (ha : 0 < a) (hab : a ≤ b) (hbn : b ≤ n)
    (hS : Real.sqrt a ≤ S) : capRow n a b S ∈ budgetRows n S := by
  have ha' : 0 < (a:ℝ) := by exact_mod_cast ha
  by_cases eq : a = b
  · subst b
    simp only [capRow,ite_true]
    refine ⟨⟨levels_nonneg _ _ (inv_nonneg.mpr ha'.le) le_rfl, ?_⟩,
      levels_sorted _ _ le_rfl (inv_nonneg.mpr ha'.le), ?_⟩
    · simp [sum_levels _ _ le_rfl hbn, ha'.ne']
    · rw [rootSum,sqrt_levels,sum_levels _ _ le_rfl hbn,Real.sqrt_inv]
      have h := Real.sq_sqrt ha'.le
      have hp := Real.sqrt_pos.mpr ha'
      simp only [Nat.sub_self,Nat.cast_zero,zero_mul,add_zero]
      rw [← div_eq_mul_inv,div_le_iff₀ hp]
      nlinarith [mul_le_mul_of_nonneg_right hS hp.le]
  · let d : ℝ := (b-a : ℕ)
    have hd : 0 < d := by dsimp [d]; exact_mod_cast (show 0 < b-a by omega)
    have he : (a:ℝ)+d = b := by dsimp [d]; rw [Nat.cast_sub hab]; ring
    let s := min S (Real.sqrt b)
    have hs := roots_spec ha' hd (le_min hS (Real.sqrt_le_sqrt (by exact_mod_cast hab)))
      (show s ≤ Real.sqrt ((a:ℝ)+d) by rw [he]; exact min_le_right ..)
    change (if a=b then _ else levels a b (headRoot a d s ^ 2) (tailRoot a d s ^ 2)) ∈ _
    rw [ite_eq_right eq]
    refine ⟨⟨levels_nonneg _ _ (sq_nonneg _) (sq_nonneg _), ?_⟩,
      levels_sorted _ _ (sq_nonneg _) (pow_le_pow_left₀ hs.1 hs.2.1 2), ?_⟩
    · rw [sum_levels _ _ hab hbn]; exact hs.2.2.2
    · rw [rootSum,sqrt_levels,sum_levels _ _ hab hbn,Real.sqrt_sq (hs.1.trans hs.2.1),
        Real.sqrt_sq hs.1]
      exact hs.2.2.1.trans_le (min_le_left ..)


private theorem mix_mass (w : Fin n → ℝ) (hw : w ∈ simplex n) : prefixRow w ∈ simplex n := by
  refine ⟨fun i => sum_nonneg fun j _ => mul_nonneg (hw.1 j) (prefix_nonneg j i), ?_⟩
  unfold prefixRow
  rw [sum_comm]
  simpa only [← mul_sum, prefix_mass, mul_one] using hw.2

private theorem root_concave : ConcaveOn ℝ (simplex n) (fun w => rootSum (prefixRow w)) := by
  have lin (p q : Fin n → ℝ) (a b : ℝ) (i : Fin n) :
      prefixRow (a • p + b • q) i = a*prefixRow p i+b*prefixRow q i := by
    simp [prefixRow,add_mul,mul_assoc,sum_add_distrib,mul_sum]
  constructor
  · intro p hp q hq a b ha hb hab
    exact ⟨fun i => add_nonneg (mul_nonneg ha (hp.1 i)) (mul_nonneg hb (hq.1 i)), by
      simp [sum_add_distrib,← mul_sum,hp.2,hq.2,hab]⟩
  · intro p hp q hq a b ha hb hab
    simp only [smul_eq_mul,rootSum,mul_sum,← sum_add_distrib,lin]
    apply sum_le_sum
    intro i _
    let x := Real.sqrt (prefixRow p i)
    let y := Real.sqrt (prefixRow q i)
    have hx : x^2 = prefixRow p i := Real.sq_sqrt ((mix_mass p hp).1 i)
    have hy : y^2 = prefixRow q i := Real.sq_sqrt ((mix_mass q hq).1 i)
    apply Real.le_sqrt_of_sq_le
    change (a*x+b*y)^2 ≤ _
    rw [← hx,← hy]
    have he : a*x^2+b*y^2-(a*x+b*y)^2 = a*b*(x-y)^2 := by
      linear_combination -(a*x^2+b*y^2)*hab
    linarith [mul_nonneg (mul_nonneg ha hb) (sq_nonneg (x-y))]

private theorem sparse_levels (w : Fin n → ℝ) (hw : w ∈ simplex n)
    (hc : (univ.filter fun i => 0 < w i).card ≤ 2) :
    ∃ a b : ℕ, ∃ X Y : ℝ, 0 < a ∧ a ≤ b ∧ b ≤ n ∧ 0 ≤ Y ∧ Y ≤ X ∧
      prefixRow w = levels a b X Y := by
  let s := univ.filter (fun i => 0 < w i)
  obtain ⟨i,_,hi⟩ := (sum_pos_iff_of_nonneg (fun j _ => hw.1 j)).mp
    (show 0 < ∑ j, w j by rw [hw.2]; norm_num)
  have hs : s.Nonempty := ⟨i,mem_filter.mpr ⟨mem_univ _,hi⟩⟩
  let a := s.min' hs
  let b := s.max' hs
  have hab : a ≤ b := s.le_max' _ (s.min'_mem hs)
  let v := if a = b then 0 else w b
  have hv : 0 ≤ v := by dsimp [v]; split <;> first | rfl | exact hw.1 _
  have pair (j) : w j = (if j=a then w a else 0)+(if j=b then v else 0) := by
    by_cases ha : j = a
    · subst j; by_cases hh : a = b <;> simp [v,hh]
    by_cases hb : j = b
    · subst j; simp [ha,v,Ne.symm ha]
    have hn : ¬0 < w j := by
      intro hj
      have hm : j ∈ s := mem_filter.mpr ⟨mem_univ _,hj⟩
      have hlt := (s.min'_le _ hm).lt_of_ne (Ne.symm ha)
      have hgt := (s.le_max' _ hm).lt_of_ne hb
      exact (not_lt.mpr hc) (two_lt_card_iff.mpr
        ⟨a,j,b,s.min'_mem hs,hm,s.max'_mem hs,Ne.symm ha,(hlt.trans hgt).ne,hb⟩)
    simp [ha,hb,le_antisymm (le_of_not_gt hn) (hw.1 j)]
  refine ⟨a.val+1,b.val+1,w a*((a.val:ℝ)+1)⁻¹+v*((b.val:ℝ)+1)⁻¹,v*((b.val:ℝ)+1)⁻¹,
    by omega, Nat.succ_le_succ hab,b.isLt, by positivity, le_add_of_nonneg_left
      (mul_nonneg (hw.1 a) (by positivity)), ?_⟩
  ext j
  unfold prefixRow
  calc
    _ = ∑ l, ((if l=a then w a else 0)+(if l=b then v else 0))*uniformPrefix l j :=
      sum_congr rfl fun l _ => congrArg (· * uniformPrefix l j) (pair l)
    _ = _ := by
      simp only [add_mul,ite_mul,zero_mul,sum_add_distrib,sum_ite_eq',mem_univ,ite_true]
      simp only [uniformPrefix,levels, Nat.lt_succ_iff, ← Fin.le_def]
      split_ifs <;> first | omega | ring

private theorem edge_bound (a b k : ℕ) {S X Y : ℝ} (ha : 0 < a) (hab : a ≤ b) (hbn : b ≤ n)
    (hy : 0 ≤ Y) (hxy : Y ≤ X) (hm : (∑ i : Fin n, levels a b X Y i) = 1)
    (hs : rootSum (levels (n := n) a b X Y) ≤ S) :
    Real.sqrt a ≤ S ∧ tail k (levels (n := n) a b X Y) ≤ tail k (capRow n a b S) := by
  rw [sum_levels _ _ hab hbn] at hm
  rw [rootSum,sqrt_levels,sum_levels _ _ hab hbn] at hs
  have ha' : 0 < (a:ℝ) := by exact_mod_cast ha
  by_cases he : a=b
  · subst b
    simp only [Nat.sub_self,Nat.cast_zero,zero_mul,add_zero] at hm hs
    have hX : X = (a:ℝ)⁻¹ := by field_simp; linarith
    rw [hX, Real.sqrt_inv] at hs
    have hh : (a:ℝ)*(Real.sqrt a)⁻¹ = Real.sqrt a := by
      rw [← div_eq_mul_inv,div_eq_iff (Real.sqrt_pos.mpr ha').ne',← sq,Real.sq_sqrt ha'.le]
    refine ⟨hh ▸ hs, ?_⟩
    simp only [capRow,ite_true,hX,tail_levels _ _ _ le_rfl hbn]
    linarith
  let d : ℝ := (b-a : ℕ)
  have hd : 0 < d := by dsimp [d]; exact_mod_cast (show 0 < b-a by omega)
  have heq : (a:ℝ)+d = b := by dsimp [d]; rw [Nat.cast_sub hab]; ring
  let x := Real.sqrt X
  let y := Real.sqrt Y
  let s := (a:ℝ)*x+d*y
  let t := min S (Real.sqrt b)
  have hx : x^2 = X := Real.sq_sqrt (hy.trans hxy)
  have hy' : y^2 = Y := Real.sq_sqrt hy
  have hr := root_inverse ha' hd (Real.sqrt_nonneg Y) (Real.sqrt_le_sqrt hxy)
    (by rw [hx,hy']; exact hm)
  have hst : s ≤ t := le_min hs (heq ▸ hr.2.1)
  have hS := hr.1.trans hs
  have hu := roots_spec ha' hd (hr.1.trans hst) (show t ≤ Real.sqrt ((a:ℝ)+d) by
    rw [heq]; exact min_le_right ..)
  have hY : Y ≤ tailRoot a d t^2 := by
    rw [← hy', show y = tailRoot a d s from hr.2.2.symm]
    exact pow_le_pow_left₀ (show 0 ≤ tailRoot a d s from (Real.sqrt_nonneg Y).trans_eq hr.2.2.symm) (tailRoot_mono ha' hd
      ((Real.sqrt_nonneg _).trans hr.1) hst) 2
  refine ⟨hS, ?_⟩
  simp only [capRow,ite_eq_right he,tail_levels _ _ _ hab hbn]
  change (a-k : ℕ)*(X-Y)+(b-k : ℕ)*Y ≤
    (a-k : ℕ)*(headRoot a d t^2-tailRoot a d t^2)+(b-k : ℕ)*tailRoot a d t^2
  by_cases hka : k ≤ a
  · rw [Nat.cast_sub hka,Nat.cast_sub (hka.trans hab)]
    have mass : (a:ℝ)*(headRoot a d t^2)+d*(tailRoot a d t^2)=1 := hu.2.2.2
    have hX : headRoot a d t^2 ≤ X := by
      apply le_of_mul_le_mul_left (a := (a:ℝ)) _ ha'
      change (a:ℝ)*X+d*Y=1 at hm
      linarith [mul_le_mul_of_nonneg_left hY hd.le]
    change (a:ℝ)*X+d*Y=1 at hm
    rw [← heq]
    nlinarith [mul_le_mul_of_nonneg_left hX (Nat.cast_nonneg k)]
  · rw [Nat.sub_eq_zero_of_le (by omega : a ≤ k)]
    simpa using mul_le_mul_of_nonneg_left hY (Nat.cast_nonneg (b-k))

/-- The exact largest tail under the root budget is the finite maximum over feasible
prefix pairs of the tails of their explicit two-level rows. -/
theorem half_tail_cap_exact (k : ℕ) {S : ℝ} (hn : 0 < n) (hS : 1 ≤ S) :
    ∃ h : (prefixPairs n S).Nonempty, IsGreatest (tail k '' budgetRows n S)
      ((prefixPairs n S).sup' h (fun ab => tail k (capRow n ab.1 ab.2 S))) := by
  have h : (prefixPairs n S).Nonempty := ⟨(1,1), by simp [prefixPairs, hn, hS]⟩
  refine ⟨h, ?_, ?_⟩
  · obtain ⟨ab,hab,hm⟩ := (prefixPairs n S).exists_mem_eq_sup' h (fun ab => tail k (capRow n ab.1 ab.2 S))
    rw [hm]
    simp only [prefixPairs,mem_filter,mem_product,mem_range] at hab
    exact ⟨_,cap_feasible hab.2.1 hab.2.2.1 (by omega) hab.2.2.2,rfl⟩
  · rintro _ ⟨p,hp,rfl⟩
    obtain ⟨w,hw,hrow⟩ := prefix_decomposition p hp.1.1 hp.1.2 hp.2.1
    let t (i : Fin n) := tail k (uniformPrefix i)
    have hw' : w ∈ slice t (tail k p) := ⟨hw,(tail_mix k w).symm.trans (congrArg (tail k) hrow)⟩
    obtain ⟨v,hv,hmin,hcard⟩ := tail_slice_two_prefixes t _ (fun v => rootSum (prefixRow v))
      (by unfold rootSum prefixRow; fun_prop) root_concave ⟨w,hw'⟩
    obtain ⟨a,b,X,Y,ha,hab,hbn,hy,hxy,he⟩ := sparse_levels v hv.1 hcard
    have hs : rootSum (prefixRow v) ≤ rootSum (prefixRow w) := hmin hw'
    rw [hrow] at hs
    have hm := (mix_mass v hv.1).2
    rw [he] at hs hm
    obtain ⟨hs',hle⟩ := edge_bound a b k ha hab hbn hy hxy hm (hs.trans hp.2.2)
    have hmem : (a,b) ∈ prefixPairs n S := by simp [prefixPairs,ha,hab,hbn,hs',hab.trans hbn]
    have heq : tail k (prefixRow v) = tail k p := (tail_mix k v).trans hv.2
    rw [← heq,he]
    exact hle.trans (le_sup' (fun ab => tail k (capRow n ab.1 ab.2 S)) hmem)


private theorem cap_root_sum {a b : ℕ} {S : ℝ} (ha : 0 < a) (hab : a ≤ b) (hbn : b ≤ n)
    (hl : Real.sqrt a ≤ S) (hu : S ≤ Real.sqrt b) : rootSum (capRow n a b S) = S := by
  have ha' : 0 < (a:ℝ) := by exact_mod_cast ha
  by_cases he : a=b
  · subst b
    rw [le_antisymm hu hl]
    simp only [capRow,ite_true,rootSum,sqrt_levels,sum_levels _ _ le_rfl hbn, Real.sqrt_inv,
      Nat.sub_self,Nat.cast_zero,zero_mul,add_zero,← div_eq_mul_inv]
    rw [div_eq_iff (Real.sqrt_pos.mpr ha').ne',← sq,Real.sq_sqrt ha'.le]
  · have hd : 0 < ((b-a:ℕ):ℝ) := by exact_mod_cast (show 0 < b-a by omega)
    have hh : (a:ℝ)+(b-a:ℕ) = b := by rw [Nat.cast_sub hab]; ring
    have hs := roots_spec ha' hd hl (hh ▸ hu)
    simp only [capRow,ite_eq_right he,min_eq_left hu,rootSum,sqrt_levels,sum_levels _ _ hab hbn,
      Real.sqrt_sq hs.1, Real.sqrt_sq (hs.1.trans hs.2.1)]
    exact hs.2.2.1

private theorem cut_floor {a d S : ℝ} (ha : 0 < a) (hd : 0 < d) (hS : 0 ≤ S)
    (hu : S ≤ Real.sqrt (a+d)) :
    d*tailRoot a d S^2 =
      ((Real.sqrt d*S-Real.sqrt a*Real.sqrt (a+d-S^2))/(a+d))^2 := by
  have hb := (Real.le_sqrt hS (by positivity)).mp hu
  have hg := Real.sq_sqrt (div_nonneg (show 0 ≤ a+d-S^2 by linarith) (mul_pos ha hd).le)
  change (rootGap a d S)^2 = _ at hg
  have he := (eq_div_iff (mul_pos ha hd).ne').mp hg
  have hgap : Real.sqrt d*(a*rootGap a d S) = Real.sqrt a*Real.sqrt (a+d-S^2) := by
    apply (sq_eq_sq₀ (mul_nonneg (Real.sqrt_nonneg _) (mul_nonneg ha.le (Real.sqrt_nonneg _)))
      (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))).mp
    simp only [mul_pow,Real.sq_sqrt ha.le,Real.sq_sqrt hd.le,Real.sq_sqrt (sub_nonneg.mpr hb)]
    unfold rootGap at he
    linear_combination a*he
  rw [← hgap,← mul_sub, mul_div_assoc, mul_pow,Real.sq_sqrt hd.le]
  rfl

private theorem floor_bound {k : ℕ} (hk : k < n) (p : Fin n → ℝ) (hp : p ∈ simplex n)
    {S : ℝ} (hs : rootSum p = S) (hl : Real.sqrt k < S) (hu : S ≤ Real.sqrt n) :
    ((S*Real.sqrt (n-k : ℕ)-Real.sqrt k*Real.sqrt (n-S^2))/(n:ℝ))^2 ≤ tail k p := by
  let j : Fin n := ⟨k,hk⟩
  let H := Iio j
  let T := Ici j
  have splitSum (v : Fin n → ℝ) : (∑ i ∈ H, v i)+(∑ i ∈ T, v i) = ∑ i, v i := by
    rw [← sum_union (show Disjoint H T by
      apply disjoint_left.mpr; intro i hi ht; exact (not_le_of_gt (mem_Iio.mp hi)) (mem_Ici.mp ht))]
    congr 1
    ext i
    simp [H,T,lt_or_ge]
  let A := Real.sqrt k
  let B := Real.sqrt (n-k : ℕ)
  let u := Real.sqrt (∑ i ∈ H, p i)
  let v := Real.sqrt (∑ i ∈ T, p i)
  let R := Real.sqrt (n-S^2)
  have hS := (Real.sqrt_nonneg k).trans hl.le
  have hN : 0 < (n:ℝ) := by exact_mod_cast (show 0 < n by omega)
  have hab : A^2+B^2=n := by
    dsimp only [A,B]
    rw [Real.sq_sqrt (Nat.cast_nonneg k),Real.sq_sqrt (Nat.cast_nonneg (n-k)),Nat.cast_sub hk.le]; ring
  have hv := Real.sq_sqrt (sum_nonneg (s := T) (fun i _ => hp.1 i))
  have huv : u^2+v^2=1 := by
    dsimp only [u,v]
    rw [Real.sq_sqrt (sum_nonneg (fun i _ => hp.1 i)),hv,splitSum,hp.2]
  have hcs (U : Finset (Fin n)) : (∑ i ∈ U, Real.sqrt (p i)) ≤
      Real.sqrt U.card * Real.sqrt (∑ i ∈ U, p i) := by
    simpa [Real.sq_sqrt (hp.1 _)] using Real.sum_mul_le_sqrt_mul_sqrt U
      (fun _ => (1:ℝ)) (fun i => Real.sqrt (p i))
  have hh : S ≤ A*u+B*v := by
    rw [← hs,rootSum,← splitSum]
    simpa [A,B,u,v,H,T,j,Fin.card_Ici,Fin.card_Iio] using add_le_add (hcs H) (hcs T)
  have hR := Real.sq_sqrt (sub_nonneg.mpr ((Real.le_sqrt hS hN.le).mp hu))
  have circle : (A*u+B*v)^2+(B*u-A*v)^2=n := by
    linear_combination (A^2+B^2)*huv + hab
  have hdiff : B*u-A*v ≤ R := Real.le_sqrt_of_sq_le (by
    nlinarith [pow_le_pow_left₀ hS hh 2])
  have hnum : S*B-A*R ≤ n*v := by
    nlinarith [mul_le_mul_of_nonneg_left hh (Real.sqrt_nonneg (n-k : ℕ)),
      mul_le_mul_of_nonneg_left hdiff (Real.sqrt_nonneg k),congrArg (· * v) hab]
  have hpos : 0 ≤ S*B-A*R := by
    have hsA := (Real.sqrt_le_iff.mp hl.le).2
    have he : A^2 = k := Real.sq_sqrt (Nat.cast_nonneg _)
    have hR' : R^2 = (n:ℝ)-S^2 := hR
    apply sub_nonneg.mpr
    apply le_of_sq_le_sq _ (mul_nonneg hS (Real.sqrt_nonneg _))
    rw [mul_pow,mul_pow,hR',he]
    nlinarith [mul_le_mul_of_nonneg_left hsA hN.le,congrArg (S^2*·) hab,
      congrArg (S^2*·) he]
  have hsq := pow_le_pow_left₀ (div_nonneg hpos hN.le) ((div_le_iff₀ hN).mpr
    (by linarith : S*B-A*R ≤ v*n)) 2
  have ht : (univ.filter (fun i : Fin n => k ≤ i.val)) = T := by ext; simp [T,j]; rfl
  change ((S*B-A*R)/n)^2 ≤ _
  exact hsq.trans_eq (by simpa only [v,tail,ht] using hv)

/-- At a measured root sum the least tail is zero up to `√k`. Above that threshold
a uniform head and uniform tail attain the inverse two-group Cauchy–Schwarz bound. -/
theorem half_tail_floor_exact (k : ℕ) (hk : 0 < k) (hkn : k < n) {S : ℝ}
    (hl : 1 ≤ S) (hu : S ≤ Real.sqrt n) :
    IsLeast (tail k '' {p ∈ simplex n | Antitone p ∧ rootSum p = S})
      (if S ≤ Real.sqrt k then 0 else
        ((S*Real.sqrt (n-k : ℕ)-Real.sqrt k*Real.sqrt (n-S^2))/(n:ℝ))^2) := by
  by_cases h : S ≤ Real.sqrt k
  · rw [ite_eq_left h]
    have hs : Real.sqrt (1:ℕ) ≤ S := by simpa using hl
    have hp := cap_feasible (n := n) (a := 1) (b := k) (by decide) hk hkn.le hs
    refine ⟨⟨capRow n 1 k S, ⟨hp.1,hp.2.1,cap_root_sum (by decide) hk hkn.le hs h⟩, ?_⟩, ?_⟩
    · unfold capRow
      split <;> rw [tail_levels _ _ _ hk hkn.le] <;>
        simp [Nat.sub_eq_zero_of_le hk]
    · rintro _ ⟨p,hp,rfl⟩
      exact sum_nonneg fun i _ => hp.1.1 i
  · rw [ite_eq_right h]
    have h' := lt_of_not_ge h
    have hcut : (k:ℝ)+(n-k:ℕ)=n := by rw [Nat.cast_sub hkn.le]; ring
    have hp := cap_feasible (n := n) hk hkn.le le_rfl h'.le
    refine ⟨⟨capRow n k n S, ⟨hp.1,hp.2.1,cap_root_sum hk hkn.le le_rfl h'.le hu⟩, ?_⟩, ?_⟩
    · simp only [capRow,ite_eq_right hkn.ne,min_eq_left hu,tail_levels _ _ _ hkn.le le_rfl,
        Nat.sub_self,Nat.cast_zero,zero_mul,zero_add]
      have hh := cut_floor (a := (k:ℝ)) (d := ((n-k:ℕ):ℝ)) (by exact_mod_cast hk)
        (by exact_mod_cast (show 0 < n-k by omega)) (by linarith : 0 ≤ S) (hcut ▸ hu)
      rwa [hcut,mul_comm (Real.sqrt (n-k : ℕ)) S] at hh
    · rintro _ ⟨p,hp,rfl⟩
      exact floor_bound hkn p hp.1 hp.2.2 h' hu

/-! ## Shannon entropy and dust tails -/

/-- Shannon entropy with the continuous value zero for a zero-probability term. -/
def shannon (p : Fin n → ℝ) := ∑ i, -(p i * Real.log (p i))

/-- The log of the first omitted rank converts tail mass into a lower entropy bound. -/
theorem shannon_tail_log (k : ℕ) (p : Fin n → ℝ) (hp : p ∈ simplex n) (ho : Antitone p) :
    tail k p * Real.log ((k : ℝ)+1) ≤ shannon p := by
  have mass (i : Fin n) : ((i.val : ℝ)+1)*p i ≤ 1 := by
    have h := sum_le_sum (s := Iic i) (f := fun _ => p i) (g := p)
      (fun j hj => ho (mem_Iic.mp hj))
    simp only [sum_const, Fin.card_Iic, nsmul_eq_mul, Nat.cast_add, Nat.cast_one] at h
    exact (h.trans (sum_le_univ_sum_of_nonneg (fun j => hp.1 j))).trans_eq hp.2
  simp only [tail, sum_mul, shannon, sum_filter]
  apply sum_le_sum
  intro i _
  rcases (hp.1 i).eq_or_lt with he | hi
  · simp [← he]
  have hle : p i ≤ 1 := (single_le_sum (fun j _ => hp.1 j) (mem_univ i)).trans_eq hp.2
  split_ifs with hk
  · have hkn : (k : ℝ) ≤ i.val := by exact_mod_cast hk
    have hprod : ((k : ℝ)+1)*p i ≤ 1 :=
      (mul_le_mul_of_nonneg_right (by linarith) hi.le).trans (mass i)
    have hlog := Real.log_nonpos (mul_nonneg (by positivity : 0 ≤ (k : ℝ)+1) hi.le) hprod
    rw [Real.log_mul (by positivity) hi.ne'] at hlog
    nlinarith [mul_nonpos_of_nonneg_of_nonpos hi.le hlog]
  · rw [zero_mul]
    exact neg_nonneg.mpr (mul_nonpos_of_nonneg_of_nonpos hi.le (Real.log_nonpos hi.le hle))

/-- With one peak and `n` equal dust entries the entropy splits into its binary
and within-dust terms. Halving the dust requires retaining half the row plus a half. -/
theorem needle_dust_tail (n k : ℕ) (hn : 0 < n) (hk : 0 < k) (hkn : k ≤ n+1)
    (ε : ℝ) (he : 0 < ε) :
    let p (i : Fin (n+1)) := if i = 0 then 1-ε else ε/n
    shannon p = -((1-ε)*Real.log (1-ε)) - ε*Real.log ε + ε*Real.log n ∧
    tail k p = ε*(n+1-k)/n ∧ (tail k p ≤ ε/2 ↔ n+2 ≤ 2*k) := by
  let p (i : Fin (n+1)) := if i = 0 then 1-ε else ε/n
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have ht : tail k p = ε*(n+1-k)/n := by
    have hcard : (univ.filter fun i : Fin (n+1) => k ≤ i.val).card = n+1-k := by
      rw [card_filter]
      rw [Fin.sum_univ_eq_sum_range (fun j => if k ≤ j then 1 else 0)]
      rw [← sum_filter, show ((range (n+1)).filter fun i => k ≤ i) = Ico k (n+1) by ext; simp [and_comm]]
      simp
    unfold tail
    rw [sum_congr rfl (g := fun _ => ε/n) (fun i hi => by
      have h := (mem_filter.mp hi).2
      have hnz : i ≠ 0 := by intro heq; simp [heq] at h; omega
      simp [p,hnz]), sum_const, nsmul_eq_mul, hcard, Nat.cast_sub hkn, Nat.cast_add, Nat.cast_one]
    ring
  refine ⟨?_, ht, ?_⟩
  · simp [shannon,Fin.sum_univ_succ, Real.log_div he.ne' hn'.ne']
    field_simp
    ring
  · change tail k p ≤ _ ↔ _
    rw [ht,div_le_iff₀ hn']
    constructor
    · intro h
      have hh : ε*(n+2-2*(k:ℝ)) ≤ 0 := by linarith
      have hh' := nonpos_of_mul_nonpos_right hh he
      exact_mod_cast (show (n:ℝ)+2 ≤ 2*k by linarith)
    · intro h
      have hh : (n:ℝ)+2 ≤ 2*k := by exact_mod_cast h
      nlinarith [mul_nonneg he.le (sub_nonneg.mpr hh)]

/-! ## Relative entropy of a bounded tilt -/

private theorem kl_quadratic (b z : Fin n → ℝ) (hb : b ∈ simplex n)
    (ρ : ℝ) (hz : ∀ i, 0 ≤ z i ∧ z i ≤ 2*ρ) :
    (∑ i, b i * Real.exp (z i) * z i)/(∑ i, b i * Real.exp (z i)) -
      Real.log (∑ i, b i * Real.exp (z i)) ≤ ρ^2/2 := by
  let Z (t : ℝ) := ∑ i, b i * Real.exp (t*z i)
  let H (t : ℝ) := ∑ i, b i * Real.exp (t*z i)*z i
  let J (t : ℝ) := ∑ i, b i * Real.exp (t*z i)*z i*z i
  have hpos (t) : 0 < Z t := by
    obtain ⟨i,_,hi⟩ := (sum_pos_iff_of_nonneg (fun j _ => hb.1 j)).mp (show 0 < ∑ i, b i by rw [hb.2]; norm_num)
    exact sum_pos' (fun j _ => mul_nonneg (hb.1 j) (Real.exp_pos _).le)
      ⟨i,mem_univ _,mul_pos hi (Real.exp_pos _)⟩
  have hdZ (t) : HasDerivAt Z (H t) t := by
    apply HasDerivAt.fun_sum
    intro i _
    convert (((hasDerivAt_id t).mul_const (z i)).exp.const_mul (b i)) using 1 <;> simp [mul_assoc]
  have hdH (t) : HasDerivAt H (J t) t := by
    apply HasDerivAt.fun_sum
    intro i _
    convert ((((hasDerivAt_id t).mul_const (z i)).exp.const_mul (b i)).mul_const (z i)) using 1 <;>
      simp [mul_assoc]
  let F (t : ℝ) := t*(H t/Z t)-Real.log (Z t)-ρ^2*t^2/2
  let G (t : ℝ) := t*((J t*Z t-H t*H t)/(Z t)^2-ρ^2)
  have hd (t) : HasDerivAt F (G t) t := by
    convert (((hasDerivAt_id t).mul ((hdH t).div (hdZ t) (hpos t).ne')).sub
      ((hdZ t).log (hpos t).ne')).sub ((((hasDerivAt_id t).pow 2).const_mul (ρ^2)).div_const 2) using 1
    · ext s; simp [F,div_eq_mul_inv]
    · dsimp [G]; ring
  have hanti : AntitoneOn F (Set.Icc 0 1) := by
    apply antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc ..)
      (fun t _ => (hd t).continuousAt.continuousWithinAt) (fun t _ => (hd t).hasDerivWithinAt)
    intro t ht
    apply mul_nonpos_of_nonneg_of_nonpos (interior_subset ht).1
    apply sub_nonpos.mpr
    apply (div_le_iff₀ (sq_pos_of_pos (hpos t))).mpr
    have hj : J t ≤ 2*ρ*H t := by
      dsimp [H,J]
      rw [mul_sum]
      apply sum_le_sum
      intro i _
      have hw := mul_nonneg (hb.1 i) (Real.exp_pos (t*z i)).le
      nlinarith [mul_nonneg hw (mul_nonneg (hz i).1 (sub_nonneg.mpr (hz i).2))]
    nlinarith [sq_nonneg (H t-ρ*Z t), mul_le_mul_of_nonneg_right hj (hpos t).le]
  have h := hanti (show (0:ℝ) ∈ Set.Icc 0 1 by constructor <;> norm_num)
    (show (1:ℝ) ∈ Set.Icc 0 1 by constructor <;> norm_num) zero_le_one
  simp [F,H,Z,hb.2] at h
  linarith

private theorem chord_log (x c : ℝ) (hx : 1 ≤ x) (hxc : x ≤ c) (hc : 1 < c) :
    x*Real.log x ≤ (c*Real.log c/(c-1))*(x-1) := by
  have hx' : 0 < x := by linarith
  have hc' : 0 < c := by linarith
  have h := Real.log_le_sub_one_of_pos (div_pos hx' hc')
  rw [Real.log_div hx'.ne' hc'.ne'] at h
  have h₂ := mul_le_mul_of_nonneg_right h hc'.le
  simp only [sub_mul,div_mul_cancel₀ _ hc'.ne',one_mul] at h₂
  have h₁ := Real.log_le_sub_one_of_pos hx'
  rw [div_mul_eq_mul_div,le_div_iff₀ (by linarith)]
  nlinarith [mul_le_mul_of_nonneg_left h₁ (sub_nonneg.mpr hxc),
    mul_le_mul_of_nonneg_left h₂ (sub_nonneg.mpr hx)]

/-- For logits translated into `[0,2ρ]`, the KL divergence of the tilted row from
its base law obeys both the quadratic and the endpoint-chord bounds. -/
theorem spread_kl (b z : Fin n → ℝ) (hb : b ∈ simplex n) (ρ : ℝ)
    (hz : ∀ i, 0 ≤ z i ∧ z i ≤ 2*ρ) :
    let c := Real.exp (2*ρ)
    let A := if c = 1 then 1 else c*Real.log c/(c-1)
    let m := ∑ i, b i*Real.exp (z i)
    let K := (∑ i, b i*Real.exp (z i)*z i)/m - Real.log m
    let p i := b i*Real.exp (z i)/m
    (∑ i, p i*Real.log (p i/b i)) = K ∧ K ≤ min (ρ^2/2) (A-1-Real.log A) := by
  let c := Real.exp (2*ρ)
  let m := ∑ i, b i*Real.exp (z i)
  let H := ∑ i, b i*Real.exp (z i)*z i
  have hw (i) : 1 ≤ Real.exp (z i) ∧ Real.exp (z i) ≤ c :=
    ⟨Real.one_le_exp (hz i).1, Real.exp_le_exp.mpr (hz i).2⟩
  have hm : 1 ≤ m := by
    rw [← hb.2]
    exact sum_le_sum fun i _ => le_mul_of_one_le_right (hb.1 i) (hw i).1
  have hm' : 0 < m := by linarith
  refine ⟨?_, le_min (kl_quadratic b z hb ρ hz) ?_⟩
  · let p i := b i*Real.exp (z i)/m
    have mass : ∑ i, p i = 1 := by simp only [p,← sum_div]; exact div_self hm'.ne'
    have term i : p i*Real.log (p i/b i) = p i*(z i-Real.log m) := by
      by_cases hi : b i = 0
      · simp [p,hi]
      · have hrat : p i/b i = Real.exp (z i)/m := by dsimp [p]; field_simp
        rw [hrat,Real.log_div (Real.exp_pos _).ne' hm'.ne',Real.log_exp]
    change (∑ i, p i*Real.log (p i/b i)) = H/m-Real.log m
    simp only [term,mul_sub,sum_sub_distrib,← sum_mul,mass,one_mul]
    congr 1
    dsimp [p,H]
    rw [sum_div]
    exact sum_congr rfl (fun _ _ => by ring)
  by_cases he : c = 1
  · have he' : ρ = 0 := by
      have hh := Real.exp_injective (he.trans Real.exp_zero.symm)
      linarith
    simpa only [he',mul_zero,Real.exp_zero,ite_true,Real.log_one,sub_self,sub_zero,zero_pow (by decide : 2 ≠ 0),zero_div]
      using (kl_quadratic b z hb ρ hz)
  · obtain ⟨i,_,_⟩ := (sum_pos_iff_of_nonneg (fun j _ => hb.1 j)).mp (show 0 < ∑ i, b i by rw [hb.2]; norm_num)
    have hc := ((hw i).1.trans (hw i).2).lt_of_ne' he
    let A := c*Real.log c/(c-1)
    have ha : 0 < A := div_pos (mul_pos (by dsimp [c]; positivity) (Real.log_pos hc)) (sub_pos.mpr hc)
    have hh : H ≤ A*(m-1) := by
      calc
        _ ≤ ∑ i, b i*(A*(Real.exp (z i)-1)) := sum_le_sum fun j _ => by
          rw [mul_assoc]
          apply mul_le_mul_of_nonneg_left _ (hb.1 j)
          simpa [A] using chord_log _ _ (hw j).1 (hw j).2 hc
        _ = _ := by
          simp [m, mul_sub, sum_sub_distrib, ← sum_mul, hb.2]
          rw [mul_sum]
          exact sum_congr rfl (fun _ _ => by ring)
    have hg := Real.log_le_sub_one_of_pos (div_pos ha hm')
    rw [Real.log_div ha.ne' hm'.ne'] at hg
    have hmul := mul_le_mul_of_nonneg_right hg hm'.le
    simp only [sub_mul,div_mul_cancel₀ _ hm'.ne',one_mul] at hmul
    change H/m - Real.log m ≤ (if c = 1 then 1 else A)-1-Real.log (if c = 1 then 1 else A)
    simp only [ite_eq_right he]
    rw [sub_le_iff_le_add,div_le_iff₀ hm']
    linarith


/-- Six weights consisting of one `exp 2` and five ones exceed the log-cosh envelope. -/
example : Real.log (Real.cosh 1) <
    2*Real.exp 2/(Real.exp 2+5) - Real.log ((Real.exp 2+5)/6) := by
  have he := Real.exp_one_gt_d9
  have he' := Real.exp_one_lt_d9
  have h2 : Real.exp 2 = Real.exp 1 * Real.exp 1 := by rw [← Real.exp_add]; norm_num
  have hlo : 7.38 < Real.exp 2 := by rw [h2]; nlinarith
  have hhi : Real.exp 2 < 7.40 := by rw [h2]; nlinarith [mul_self_lt_mul_self (Real.exp_pos 1).le he']
  have hc : Real.cosh 1 < 1.55 := by
    rw [Real.cosh_eq, Real.exp_neg]
    have hinv : (Real.exp 1)⁻¹ < 0.37 := (inv_lt_iff_one_lt_mul₀ (Real.exp_pos 1)).2 (by linarith)
    linarith
  have hp : 0 < (Real.exp 2+5)/6 := by positivity
  rw [lt_sub_iff_add_lt, ← Real.log_mul (Real.cosh_pos _).ne' hp.ne', Real.log_lt_iff_lt_exp
    (mul_pos (Real.cosh_pos _) hp)]
  have hrat : (1.19:ℝ) < 2*Real.exp 2/(Real.exp 2+5) := (lt_div_iff₀ (by positivity)).2 (by linarith)
  have hpoly := Real.sum_le_exp_of_nonneg (by norm_num : (0:ℝ) ≤ 1.19) 5
  norm_num [sum_range_succ, Nat.factorial] at hpoly
  exact (mul_lt_mul_of_pos_right hc hp).trans (by linarith [Real.exp_lt_exp.mpr hrat])

/-- The softmax probability of one visible token. -/
def probability (U : Finset ι) (z : ι → ℝ) (i : ι) :=
  (∑ j ∈ U, Real.exp (z j))⁻¹ * Real.exp (z i)

private theorem scalarMean (U : Finset ι) (z v : ι → ℝ) :
    attentionMean U (Real.exp ∘ z) v = ∑ i ∈ U, probability U z i * v i := by
  simp [attentionMean, probability, mul_sum, mul_assoc]

/-- A centered log-likelihood tilt of radius `ρ` controls total variation and the
change in the mean of vector values of diameter `D`, for any base logits. -/
private theorem centered_mean_error [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U : Finset ι) (hU : U.Nonempty) (z t : ι → ℝ) (v : ι → E) {D ρ : ℝ}
    (hD : 0 ≤ D) (hρ : 0 ≤ ρ) (hz : ∀ i ∈ U, |z i - t i| ≤ ρ)
    (hv : ∀ i ∈ U, ∀ j ∈ U, ‖v i - v j‖ ≤ D) :
    (∑ i ∈ U, |probability U z i - probability U t i|) / 2 ≤ Real.tanh (ρ/2) ∧
    ‖attentionMean U (Real.exp ∘ z) v - attentionMean U (Real.exp ∘ t) v‖ ≤
      D * Real.tanh (ρ/2) := by
  let f (i : ι) : ℝ := if probability U t i ≤ probability U z i then 1 else -1
  have h := attention_perturbation_bound U hU z t f f (D := 2) (R := 0)
    (by norm_num) hρ hz (by intro i _ j _; dsimp [f]; split_ifs <;> norm_num)
    (by simp)
  simp only [scalarMean, ← sum_sub_distrib, ← sub_mul, add_zero, Real.norm_eq_abs] at h
  have hf (i) : (probability U z i - probability U t i) * f i =
      |probability U z i - probability U t i| := by
    dsimp [f]; split_ifs with hi
    · simp [abs_of_nonneg (sub_nonneg.mpr hi)]
    · simp [abs_of_neg (sub_neg.mpr (lt_of_not_ge hi))]
  simp_rw [hf] at h
  rw [abs_of_nonneg (sum_nonneg (fun _ _ => abs_nonneg _))] at h
  refine ⟨by linarith, ?_⟩
  simpa using attention_perturbation_bound U hU z t v v (R := 0) hD hρ hz hv (by simp)

private theorem shift_probability (U : Finset ι) (z : ι → ℝ) (c : ℝ) (i : ι) :
    probability U (fun j => z j-c) i = probability U z i := by
  simp only [probability,Real.exp_sub,← sum_div,inv_div]
  field_simp

private theorem shift_output [NormedAddCommGroup E] [NormedSpace ℝ E] (U : Finset ι)
    (z : ι → ℝ) (c : ℝ) (v : ι → E) :
    attentionMean U (fun i => Real.exp (z i-c)) v = attentionMean U (Real.exp ∘ z) v := by
  let g := Real.exp (-c)
  have he (i) : Real.exp (z i-c) = g*Real.exp (z i) := by rw [sub_eq_add_neg,Real.exp_add,mul_comm]
  have hs : (∑ i ∈ U, (g*Real.exp (z i)) • v i) = g • ∑ i ∈ U, Real.exp (z i) • v i := by
    rw [smul_sum]
    exact sum_congr rfl fun _ _ => mul_smul ..
  simp only [attentionMean,he,← mul_sum,hs,smul_smul,Function.comp_apply]
  rw [_root_.mul_inv_rev,mul_assoc,inv_mul_cancel₀ (Real.exp_pos (-c)).ne',mul_one]

/-- A likelihood-ratio spread of at most `exp (2ρ)` controls total variation and
vector mean error. The arbitrary common log offset cancels on normalization. -/
theorem spread_mean_error [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U : Finset ι) (hU : U.Nonempty) (z t : ι → ℝ) (v : ι → E) {D ρ : ℝ}
    (hD : 0 ≤ D) (hρ : 0 ≤ ρ) (hz : ∃ c : ℝ, ∀ i ∈ U, |z i - t i - c| ≤ ρ)
    (hv : ∀ i ∈ U, ∀ j ∈ U, ‖v i - v j‖ ≤ D) :
    (∑ i ∈ U, |probability U z i - probability U t i|) / 2 ≤ Real.tanh (ρ/2) ∧
    ‖attentionMean U (Real.exp ∘ z) v - attentionMean U (Real.exp ∘ t) v‖ ≤
      D * Real.tanh (ρ/2) := by
  obtain ⟨c,hc⟩ := hz
  have h := centered_mean_error U hU (fun i => z i-c) t v hD hρ
    (fun i hi => by simpa only [sub_right_comm (z i) c (t i)] using hc i hi) hv
  simpa only [shift_probability,Function.comp_def,shift_output] using h

/-! ## Sparse and low-rank approximations -/

/-- Each group has `k` peak columns. Unassigned columns receive only the uniform dust.
A width below the group count loses a bounded group-constant value vector. -/
theorem block_peaks_sparse_rank {g k : ℕ} (hn : 0 < n) (hk : 0 < k)
    (group : Fin n → Option (Fin g))
    (hcard : ∀ i, (univ.filter (fun j => group j = some i)).card = k)
    (γ : ℝ) (hγ : 0 < γ) (h1 : γ < 1) (B : Matrix (Fin g) (Fin n) ℝ) (hr : B.rank < g) :
    let P (i : Fin g) (j : Fin n) := (if group j = some i then (1-γ)/k else 0) + γ/n
    (∀ i j, 0 < P i j) ∧ (∀ i, ∑ j, P i j = 1) ∧
    (∀ i (S : Finset (Fin n)), 1-S.card*((1-γ)/k+γ/n) ≤ 1-∑ j ∈ S, P i j) ∧
    (∀ i (S : Finset (Fin n)), (∀ j ∈ S, group j = some i) →
      1-∑ j ∈ S, P i j = 1-S.card*((1-γ)/k+γ/n)) ∧
    ∃ (v : Fin n → ℝ) (i : Fin g), (∀ j, |v j| ≤ 1) ∧ B *ᵥ v = 0 ∧
      1-2*γ ≤ |∑ j, P i j * v j| := by
  let D : Matrix (Fin n) (Fin g) ℝ := fun j i => if group j = some i then 1 else 0
  have hn' : (0:ℝ) < n := by exact_mod_cast hn
  have hk' : (0:ℝ) < k := by exact_mod_cast hk
  have ha : 0 ≤ (1-γ)/(k:ℝ) := div_nonneg (by linarith) hk'.le
  refine ⟨fun i j => add_pos_of_nonneg_of_pos (by split <;> positivity) (div_pos hγ hn'), ?_, ?_, ?_, ?_⟩
  · intro i
    simp [sum_add_distrib, ← sum_filter, hcard]
    field_simp
    ring
  · intro i S
    apply sub_le_sub_left
    convert sum_le_sum (s := S) (g := fun _ => (1-γ)/k+γ/n)
      (fun j _ => add_le_add_left (show (if group j = some i then (1-γ)/k else 0) ≤ _ by
        split <;> first | rfl | exact ha) (γ/n)) using 1
    simp [mul_add]
  · intro i S hS
    rw [sum_congr rfl (g := fun _ => (1-γ)/k+γ/n) (fun j hj => by simp [hS j hj])]
    simp [mul_add]
  · have hdet : (B*D).det = 0 := by
      by_contra h
      have hle := Matrix.rank_mul_le_left B D
      rw [Matrix.rank_of_det_ne_zero h] at hle
      simp only [Fintype.card_fin] at hle
      omega
    obtain ⟨x,hx,hzero⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hdet
    obtain ⟨j,hj⟩ := Function.ne_iff.mp hx
    obtain ⟨i,_,hmax⟩ := univ.exists_max_image (fun i => |x i|) ⟨j,mem_univ _⟩
    let m := |x i|
    have hm : 0 < m := (abs_pos.mpr hj).trans_le (hmax _ (mem_univ _))
    let v := D *ᵥ x
    have hv (l) : v l = (group l).elim 0 x := by
      cases he : group l with
      | none => simp [v,mulVec,dotProduct,D,he]
      | some t => simp [v,mulVec,dotProduct,D,he,ite_mul]
    have hb (l) : |v l| ≤ m := by
      rw [hv]
      cases group l with
      | none => simpa using hm.le
      | some t => exact hmax _ (mem_univ _)
    have hg : (∑ j ∈ univ.filter (fun j => group j = some i), v j) = k*x i := by
      rw [sum_congr rfl (g := fun _ => x i) (fun l hl => by simp [hv,(mem_filter.mp hl).2])]
      simp [hcard]
    have out : (∑ j, ((if group j = some i then (1-γ)/k else 0)+γ/n)*v j) =
        (1-γ)*x i + γ/n*∑ j, v j := by
      simp only [add_mul,ite_mul,zero_mul,sum_add_distrib,← sum_filter,← mul_sum,hg]
      field_simp
    have dust : |γ/n*∑ j, v j| ≤ γ*m := by
      rw [abs_mul, abs_of_nonneg (div_nonneg hγ.le hn'.le)]
      have hs := (abs_sum_le_sum_abs v univ).trans (sum_le_sum (s := univ) (fun j _ => hb j))
      simp only [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at hs
      convert mul_le_mul_of_nonneg_left hs (div_nonneg hγ.le hn'.le) using 1
      field_simp
    refine ⟨fun l => v l/m, i, fun l => by rw [abs_div,abs_of_pos hm,div_le_one hm]; exact hb l, ?_, ?_⟩
    · ext l
      change (∑ j, B l j*(v j/m)) = 0
      simp only [← mul_div_assoc,← sum_div]
      have hz := congrFun hzero l
      rw [← mulVec_mulVec] at hz
      change (∑ j, B l j*v j) = 0 at hz
      simp [hz]
    · simp only [← mul_div_assoc,← sum_div, out, abs_div,abs_of_pos hm,le_div_iff₀ hm]
      have h := abs_add_le ((1-γ)*x i+γ/n*∑ j, v j) (-(γ/n*∑ j, v j))
      rw [add_neg_cancel_right,abs_neg,abs_mul,abs_of_nonneg (by linarith : 0 ≤ 1-γ)] at h
      change (1-γ)*m ≤ _ at h
      linarith

/-! ## Causal dyadic details -/

/-- The normalized Haar test on a sibling pair, with positive sign on its left child. -/
def haarTest (s b j : ℕ) : ℝ :=
  (if j ∈ leftI s b then 1 else if j ∈ rightI s b then -1 else 0) /
    Real.sqrt (2 ^ (s + 1))

/-- The support closes at the right endpoint of the Whitney sibling rectangle. -/
theorem haar_whitney_support (s b L t : ℕ) (hs : s < L) (hb : b < halfN L s) :
    (∀ j, haarTest s b j ≠ 0 ↔ j ∈ leftI s b ∪ rightI s b) ∧
    (∀ i j, Tile L i j (s,b) ↔ i ∈ rightI s b ∧ j ∈ leftI s b) ∧
    ((∀ j ∈ leftI s b ∪ rightI s b, j < t) ↔ (2*b+2)*2^s ≤ t) := by
  refine ⟨fun j => ?_, by simp [Tile, hs, hb], ?_⟩
  · by_cases hl : j ∈ leftI s b <;> by_cases hr : j ∈ rightI s b <;>
      simp [haarTest, hl, hr]
  · have hp : 0 < 2^s := by positivity
    simp only [mem_union, leftI, rightI, mem_Ico, Nat.add_mul, one_mul, Nat.two_mul]
    constructor
    · intro h
      specialize h (b*2^s+b*2^s+2^s+2^s-1)
      omega
    · omega

/-- Sum of a scalar channel over a dyadic block beginning at sample `o`. -/
def blockSum (v : ℕ → ℝ) (l o : ℕ) := ∑ i ∈ range (2^l), v (o+i)

/-- The Haar detail at a merge of two length-`2^l` children. -/
def haarDetail (v : ℕ → ℝ) (l o : ℕ) :=
  (blockSum v l o - blockSum v l (o+2^l)) / Real.sqrt (2^(l+1))

/-- The sum of squared detail coefficients below a dyadic root. -/
def detailEnergy (v : ℕ → ℝ) : ℕ → ℕ → ℝ
  | 0, _ => 0
  | l+1, o => detailEnergy v l o + detailEnergy v l (o+2^l) + haarDetail v l o ^ 2

private theorem sum_children (v : ℕ → ℝ) (l o : ℕ) :
    blockSum v (l+1) o = blockSum v l o + blockSum v l (o+2^l) := by
  simp [blockSum, pow_succ, Nat.mul_two, sum_range_add, Nat.add_assoc]

private theorem energy_one (v : ℕ → ℝ) (l o : ℕ) :
    blockSum (fun i => v i ^ 2) l o = blockSum v l o ^ 2 / 2^l + detailEnergy v l o := by
  induction l generalizing o with
  | zero => simp [blockSum, detailEnergy]
  | succ l ih =>
    rw [sum_children, sum_children, ih o, ih (o+2^l), detailEnergy, haarDetail, div_pow,
      Real.sq_sqrt (by positivity), pow_succ (2 : ℝ)]
    ring

/-- Parseval's identity summed over channels, including the squared normalized root sum. -/
theorem haar_parseval (v : Fin d → ℕ → ℝ) (l o : ℕ) :
    (∑ c, blockSum (fun i => v c i ^ 2) l o) =
      (∑ c, blockSum (v c) l o ^ 2 / 2^l) + ∑ c, detailEnergy (v c) l o := by
  simp only [energy_one, sum_add_distrib]

/-- A common orthogonal transform preserves the pairing of weights with a value channel. -/
theorem wave_pair (W : Matrix (Fin n) (Fin n) ℝ) (hW : Wᵀ * W = 1) (x y : Fin n → ℝ) :
    (W *ᵥ x) ⬝ᵥ (W *ᵥ y) = x ⬝ᵥ y := by
  rw [← dotProduct_transpose_mulVec, mulVec_mulVec, hW, one_mulVec]
  exact dotProduct_comm ..

/-- Dropped vector details satisfy both the energy bound and the maximum-detail bound. -/
theorem drop_detail_bounds [NormedAddCommGroup E] [NormedSpace ℝ E]
    (D : Finset ι) (a : ι → ℝ) (v : ι → E) (M : ℝ) (hM : ∀ i ∈ D, ‖v i‖ ≤ M) :
    ‖∑ i ∈ D, a i • v i‖ ≤ min
      (Real.sqrt (∑ i ∈ D, a i ^ 2) * Real.sqrt (∑ i ∈ D, ‖v i‖ ^ 2))
      ((∑ i ∈ D, |a i|) * M) := by
  have h := norm_sum_le D (fun i => a i • v i)
  simp only [norm_smul, Real.norm_eq_abs] at h
  apply le_min
  · exact h.trans (by simpa using Real.sum_mul_le_sqrt_mul_sqrt D (fun i => |a i|) (fun i => ‖v i‖))
  · rw [sum_mul]
    exact h.trans (sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (hM i hi) (abs_nonneg _))

private theorem blocks_hit (J : Finset ℕ) (w m : ℕ) (f : ℕ → ℝ)
    (hit : ∀ b < m, f b ≠ 0 → ∃ j ∈ J, j / w = b) :
    ((range m).filter fun b => f b ≠ 0).card ≤ min J.card m := by
  apply le_min
  · apply (card_le_card (t := J.image (· / w)) ?_).trans card_image_le
    intro b hb
    obtain ⟨hl, hn⟩ := mem_filter.mp hb
    exact mem_image.mpr (hit b (mem_range.mp hl) hn)
  · simpa using card_le_card (filter_subset (fun b => f b ≠ 0) (range m))

private theorem segment_const {α : Type*} (v : ℕ → α) (o w : ℕ)
    (h : ∀ i, 0 < i → i < w → v (o+i) = v (o+(i-1))) :
    ∀ i < w, v (o+i) = v o := by
  intro i
  induction i with
  | zero => simp
  | succ i ih => intro hi; exact (h (i+1) (by omega) hi).trans (ih (by omega))

private theorem block_of_offset (b w i : ℕ) (hi : i < w) : (b*w+i)/w = b := by
  rw [Nat.mul_comm b w, Nat.mul_add_div (by omega : 0 < w), Nat.div_eq_of_lt hi, Nat.add_zero]

/-- Each nonzero Haar block contains an internal jump. Counting at each scale gives the
sum of the smaller of the jump count and the available block count. -/
theorem jump_detail_count (v : ℕ → ℝ) (J : Finset ℕ) (L : ℕ)
    (hj : ∀ j, v j ≠ v (j-1) → j ∈ J) :
    (∑ l ∈ range L, ((range (halfN L l)).filter
      (fun b => haarDetail v l (b*2^(l+1)) ≠ 0)).card) ≤
      ∑ l ∈ range L, min J.card (halfN L l) := by
  apply sum_le_sum
  intro l _
  apply blocks_hit J (2^(l+1))
  intro b _ hn
  by_contra! h
  let o := b*2^(l+1)
  have hc := segment_const v o (2^(l+1)) (by
    intro i hi hiw
    by_contra hd
    have hm := hj (o+i) (by rwa [show o+i-1 = o+(i-1) by omega])
    exact h (o+i) hm (block_of_offset b _ i hiw))
  have hp : 0 < 2^l := by positivity
  have left (i) (hi : i ∈ range (2^l)) : v (o+i) = v o :=
    hc i (by rw [pow_succ]; have := mem_range.mp hi; omega)
  have right (i) (hi : i ∈ range (2^l)) : v (o+2^l+i) = v o := by
    rw [Nat.add_assoc]
    exact hc _ (by rw [pow_succ]; have := mem_range.mp hi; omega)
  apply hn
  change (blockSum v l o - blockSum v l (o+2^l)) / _ = 0
  simp only [blockSum, sum_congr rfl left, sum_congr rfl right, sub_self, zero_div]

/-- An affine stream has child-sum difference `-a h²`, hence a nonzero Haar detail at
every merge when its slope is nonzero. -/
private theorem affine_sums (a c : ℝ) (o h : ℕ) :
    (∑ i ∈ range h, (a * ((o+i : ℕ) : ℝ) + c)) -
      (∑ i ∈ range h, (a * ((o+h+i : ℕ) : ℝ) + c)) = -a * h^2 := by
  rw [← sum_sub_distrib]
  trans ∑ _i ∈ range h, -a * h
  · apply sum_congr rfl
    intro i _
    push_cast
    ring
  · simp; ring

/-- An affine channel has child-sum difference `-a h²`. Dividing by the parent
normalization gives a nonzero detail on every dyadic block for a nonzero slope. -/
theorem haar_affine_block (a c : ℝ) (o h : ℕ) :
    (∑ i ∈ range h, (a * ((o+i : ℕ) : ℝ) + c)) -
      (∑ i ∈ range h, (a * ((o+h+i : ℕ) : ℝ) + c)) = -a*h^2 ∧
    ∀ l, haarDetail (fun i => a*i+c) l o = -a*((2:ℝ)^l)^2 / Real.sqrt (2^(l+1)) ∧
      (a ≠ 0 → haarDetail (fun i => a*i+c) l o ≠ 0) := by
  refine ⟨affine_sums .., fun l => ?_⟩
  have hval : haarDetail (fun i => a*i+c) l o =
      -a*((2:ℝ)^l)^2 / Real.sqrt (2^(l+1)) := by
    unfold haarDetail blockSum
    simp only [affine_sums, Nat.cast_pow, Nat.cast_ofNat]
  exact ⟨hval, fun ha => hval ▸ div_ne_zero (mul_ne_zero (neg_ne_zero.mpr ha) (by positivity))
    (by positivity)⟩

private def childProbe (h : ℕ) (q : Bool × Bool) : EuclideanSpace ℝ (Fin (2*h)) :=
  WithLp.toLp 2 fun i => if decide (i.val < h) = q.1 then
    if q.2 then 2*((i.val : ℝ) - (if q.1 then 0 else h)) - h + 1 else 1
    else 0

/-- Inner product with a child constant or centered-linear mode. The first flag
selects the left child, the second its centered first moment. -/
def childMoment (h : ℕ) (v : EuclideanSpace ℝ (Fin (2*h))) (left linear : Bool) : ℝ :=
  ⟪childProbe h (left,linear), v⟫

/-- Orthogonal detail space between piecewise-affine child fits and a single parent fit. -/
def alpertSpace (h : ℕ) : Submodule ℝ (EuclideanSpace ℝ (Fin (2*h))) :=
  let mode (f : Fin (2*h) → ℝ) := WithLp.toLp 2 f
  let parent := Submodule.span ℝ {mode (fun _ => 1), mode (fun i => (i.val : ℝ))}
  let children := Submodule.span ℝ (Set.range (childProbe h))
  children ⊓ parentᗮ

private def affineSamples (h : ℕ) (A B : ℝ) : EuclideanSpace ℝ (Fin (2*h)) :=
  WithLp.toLp 2 fun i => A+B*i.val

private theorem detail_zero_fit (h : ℕ) (v : EuclideanSpace ℝ (Fin (2*h))) :
    (alpertSpace h).starProjection v = 0 ↔ ∃ A B : ℝ, ∀ l t,
      childMoment h v l t = childMoment h (affineSamples h A B) l t := by
  let e : EuclideanSpace ℝ (Fin (2*h)) := WithLp.toLp 2 fun _ => 1
  let x : EuclideanSpace ℝ (Fin (2*h)) := WithLp.toLp 2 fun i => (i.val : ℝ)
  let P := Submodule.span ℝ ({e,x} : Set _)
  let K := Submodule.span ℝ (Set.range (childProbe h))
  have fit (A B : ℝ) : A • e+B • x = affineSamples h A B := by ext i; simp [e,x,affineSamples]
  have hc : K ⊓ Pᗮ = (P ⊔ Kᗮ)ᗮ := by rw [← Submodule.inf_orthogonal,Submodule.orthogonal_orthogonal,inf_comm]
  change (K ⊓ Pᗮ).starProjection v = 0 ↔ _
  simp only [Submodule.starProjection_apply,Submodule.coe_eq_zero,Submodule.orthogonalProjectionOnto_eq_zero_iff]
  rw [hc,Submodule.orthogonal_orthogonal,Submodule.mem_sup]
  constructor
  · rintro ⟨p,hp,r,hr,rfl⟩
    obtain ⟨A,B,rfl⟩ := Submodule.mem_span_pair.mp hp
    refine ⟨A,B,fun l t => ?_⟩
    rw [fit]
    exact (inner_add_right ..).trans (add_eq_left.mpr (Submodule.inner_right_of_mem_orthogonal
      (Submodule.subset_span (Set.mem_range_self (l,t))) hr))
  · rintro ⟨A,B,hab⟩
    let p := affineSamples h A B
    refine ⟨p,Submodule.mem_span_pair.mpr ⟨A,B,fit A B⟩,v-p,?_,by abel⟩
    intro u hu
    induction hu using Submodule.span_induction with
    | mem u hu =>
      obtain ⟨⟨l,t⟩,rfl⟩ := hu
      exact (inner_sub_right ..).trans (sub_eq_zero.mpr (hab l t))
    | zero => simp
    | add u w _ _ hu hw => simp [inner_add_left,hu,hw]
    | smul a u _ hu => simp [inner_smul_left,hu]

private theorem index_moments (h : ℕ) :
    (∑ i ∈ range h, (i:ℝ)) = h*(h-1)/2 ∧
    (∑ i ∈ range h, (i:ℝ)^2) = h*(h-1)*(2*h-1)/6 := by
  induction h with
  | zero => simp
  | succ h ih => rw [sum_range_succ,sum_range_succ,ih.1,ih.2,Nat.cast_succ]; constructor <;> ring

private theorem affine_child_moment (h : ℕ) (A B : ℝ) (l t : Bool) :
    childMoment h (affineSamples h A B) l t =
      if t then B*h*((h:ℝ)^2-1)/6 else
        h*(A+B*(if l then 0 else (h:ℝ))) + B*h*(h-1)/2 := by
  let w (j : ℕ) : ℝ := (A+B*j)*(if decide (j < h) = l then
    if t then 2*((j:ℝ)-(if l then 0 else h))-h+1 else 1 else 0)
  have he : childMoment h (affineSamples h A B) l t = ∑ j ∈ range (2*h), w j := by
    rw [← Fin.sum_univ_eq_sum_range]
    simp [childMoment,affineSamples,childProbe,PiLp.inner_apply,w]
  have leaf (o : ℝ) : (∑ i ∈ range h, (A+B*(o+i))*(if t then 2*(i:ℝ)-h+1 else 1)) =
      if t then B*h*((h:ℝ)^2-1)/6 else h*(A+B*o)+B*h*(h-1)/2 := by
    have factor (j : ℕ) : (A+B*(o+j))*(2*(j:ℝ)-h+1) =
        (A+B*o)*(1-h) + (2*(A+B*o)+B*(1-h))*j + 2*B*(j:ℝ)^2 := by ring
    cases t with
    | false =>
      simp only [Bool.false_eq_true,ite_false,mul_one,mul_add,sum_add_distrib,← mul_sum,
        index_moments,sum_const,card_range,nsmul_eq_mul]
      ring
    | true =>
      simp only [ite_true,factor,sum_add_distrib,← mul_sum,index_moments,sum_const,card_range,nsmul_eq_mul]
      ring
  rw [he,two_mul,sum_range_add]
  have left (i) (hi : i ∈ range h) : w i =
      if l then (A+B*(0+(i:ℝ)))*(if t then 2*(i:ℝ)-h+1 else 1) else 0 := by
    cases l <;> simp [w,mem_range.mp hi]
  have right (i) (_hi : i ∈ range h) : w (h+i) =
      if l then 0 else (A+B*((h:ℝ)+i))*(if t then 2*(i:ℝ)-h+1 else 1) := by
    cases l <;> simp [w]
  rw [sum_congr rfl left,sum_congr rfl right]
  cases l <;> simp only [Bool.false_eq_true,ite_true,ite_false,sum_const_zero,zero_add,add_zero]
  · exact leaf h
  · simpa only [zero_add] using leaf 0

private theorem alpert_zero (h : ℕ) (hh : 2 ≤ h) (v : EuclideanSpace ℝ (Fin (2*h))) :
    (alpertSpace h).starProjection v = 0 ↔
      childMoment h v true true = childMoment h v false true ∧
      ((h:ℝ)^2-1)*(childMoment h v false false-childMoment h v true false) =
        6*h*childMoment h v true true := by
  rw [detail_zero_fit]
  simp only [affine_child_moment]
  let SL := childMoment h v true false
  let SR := childMoment h v false false
  let DL := childMoment h v true true
  have hh' : (h:ℝ) ≠ 0 := by exact_mod_cast (show h ≠ 0 by omega)
  constructor
  · rintro ⟨A,B,hfit⟩
    constructor
    · exact (hfit true true).trans (hfit false true).symm
    · rw [hfit false false,hfit true false,hfit true true]; simp; ring
  · rintro ⟨hD,hS⟩
    let B := (SR-SL)/(h:ℝ)^2
    let A := (SL-B*h*(h-1)/2)/h
    have hL : (h:ℝ)*A+B*h*(h-1)/2 = SL := by dsimp [A]; field_simp; ring
    have hB : B*(h:ℝ)^2=SR-SL := div_mul_cancel₀ _ (pow_ne_zero _ hh')
    have hlin : B*h*((h:ℝ)^2-1)/6=DL := by
      dsimp [B]
      field_simp
      change ((h:ℝ)^2-1)*(SR-SL)=6*h*DL at hS
      linear_combination hS
    refine ⟨A,B,fun l t => ?_⟩
    cases l <;> cases t <;> simp only [Bool.false_eq_true,ite_false,ite_true,mul_zero,add_zero]
    · change SR = _; linarith
    · rw [← hD]; exact hlin.symm
    · exact hL.symm
    · exact hlin.symm

/-- The two-mode Alpert projection counts only blocks crossing a change of affine piece.
Each sample carries its local intercept and slope. On arbitrary data the two child
moments give an exact zero test for the projection. -/
theorem alpert_jump_count (coeff : ℕ → ℝ × ℝ) (J : Finset ℕ) (L : ℕ)
    (hj : ∀ j, coeff j ≠ coeff (j-1) → j ∈ J) :
    (let detail := fun (s b : ℕ) =>
      let h := 2^(s+1)
      let o := b*(2*h)
      (alpertSpace h).starProjection (WithLp.toLp 2 fun i : Fin (2*h) =>
        (coeff (o+i)).1 + (coeff (o+i)).2 * (o+i : ℕ))
    (∑ s ∈ range (L-1), ((range (halfN L (s+1))).filter (fun b => detail s b ≠ 0)).card) ≤
      ∑ s ∈ range (L-1), min J.card (halfN L (s+1))) ∧
    ∀ h, 2 ≤ h → ∀ v : EuclideanSpace ℝ (Fin (2*h)), (alpertSpace h).starProjection v = 0 ↔
      childMoment h v true true = childMoment h v false true ∧
      ((h:ℝ)^2-1)*(childMoment h v false false-childMoment h v true false) =
        6*h*childMoment h v true true := by
  classical
  refine ⟨?_, alpert_zero⟩
  dsimp only
  apply sum_le_sum
  intro s _
  let h := 2^(s+1)
  apply le_trans (b := ((range (halfN L (s+1))).filter (fun b =>
    ∃ j ∈ J, j / (2*h) = b)).card)
  · apply card_le_card
    intro b hb
    obtain ⟨hb, hd⟩ := mem_filter.mp hb
    refine mem_filter.mpr ⟨hb, ?_⟩
    by_contra! hn
    let o := b*(2*h)
    have hc := segment_const coeff o (2*h) (by
      intro i hi hiw
      by_contra he
      exact hn (o+i) (hj _ (by rwa [show o+i-1 = o+(i-1) by omega])) (block_of_offset b _ i hiw))
    let e : EuclideanSpace ℝ (Fin (2*h)) := WithLp.toLp 2 fun _ => 1
    let x : EuclideanSpace ℝ (Fin (2*h)) := WithLp.toLp 2 fun i => (i.val : ℝ)
    let P := Submodule.span ℝ ({e,x} : Set _)
    have hm : ((coeff o).1 + (coeff o).2 * o) • e + (coeff o).2 • x ∈ P :=
      P.add_mem (P.smul_mem _ (Submodule.subset_span (by simp)))
        (P.smul_mem _ (Submodule.subset_span (by simp)))
    have eqv : (WithLp.toLp 2 fun i : Fin (2*h) =>
        (coeff (o+i)).1 + (coeff (o+i)).2 * (o+i : ℕ)) =
        ((coeff o).1 + (coeff o).2 * o) • e + (coeff o).2 • x := by
      ext i
      simp [e, x, hc i i.isLt]
      ring
    apply hd
    change (alpertSpace h).starProjection _ = 0
    rw [eqv, Submodule.starProjection_apply, Submodule.orthogonalProjectionOnto_apply_of_mem_orthogonal]
    · rfl
    · exact Submodule.orthogonal_le (show alpertSpace h ≤ Pᗮ from inf_le_right)
        (P.le_orthogonal_orthogonal hm)
  · apply le_min
    · apply (card_le_card (t := J.image (· / (2*h))) ?_).trans card_image_le
      exact fun b hb => mem_image.mpr (mem_filter.mp hb).2
    · simpa using card_le_card (filter_subset _ (range (halfN L (s+1))))

/-- Orthogonal coordinates preserve white covariance, so a scale carries one variance
unit per coefficient. Under any joint law with a Lebesgue density, including
nondegenerate Gaussian white noise, all coefficients are almost surely nonzero. -/
theorem white_noise_coeff_cov (W C : Matrix (Fin n) (Fin n) ℝ) (σ : ℝ)
    (hw : W * Wᵀ = 1) (hc : C = σ^2 • 1) (S : Finset (Fin n)) :
    W * C * Wᵀ = σ^2 • 1 ∧ (∑ i ∈ S, (W * C * Wᵀ) i i) = S.card * σ^2 ∧
    ∀ μ : Measure (Fin n → ℝ), μ ≪ volume → ∀ᵐ x ∂μ, ∀ i, (W *ᵥ x) i ≠ 0 := by
  have h : W * C * Wᵀ = σ^2 • 1 := by rw [hc, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, hw]
  refine ⟨h, by simp [h], ?_⟩
  intro μ hμ
  apply ae_all_iff.mpr
  intro i
  let f := (LinearMap.proj i : (Fin n → ℝ) →ₗ[ℝ] ℝ).comp W.mulVecLin
  have hp : LinearMap.ker f ≠ ⊤ := by
    intro he
    have hx : Wᵀ *ᵥ (Pi.single i 1) ∈ LinearMap.ker f := he ▸ Submodule.mem_top
    change (W *ᵥ (Wᵀ *ᵥ Pi.single i 1)) i = 0 at hx
    rw [mulVec_mulVec,hw,one_mulVec,Pi.single_eq_same] at hx
    exact one_ne_zero hx
  rw [ae_iff]
  simp only [not_not]
  exact hμ (Measure.addHaar_submodule volume (LinearMap.ker f) hp)

/-! ## Key and value reconstruction and affine run contraction -/

/-- Uniform key and value reconstruction errors control the normalized attention output. -/
theorem kv_reconstruction_error [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U : Finset ι) (hU : U.Nonempty) (u : Fin d → ℝ) (k k' : ι → Fin d → ℝ)
    (v v' : ι → E) {D eK eV : ℝ} (hD : 0 ≤ D) (he : 0 ≤ eK)
    (hk : ∀ i ∈ U, len (k i - k' i) ≤ eK)
    (hd : ∀ i ∈ U, ∀ j ∈ U, ‖v i - v j‖ ≤ D) (hv : ∀ i ∈ U, ‖v i - v' i‖ ≤ eV) :
    ‖attentionMean U (fun i => Real.exp (u ⬝ᵥ k i)) v -
      attentionMean U (fun i => Real.exp (u ⬝ᵥ k' i)) v'‖ ≤
        eV + D * Real.tanh (len u * eK / 2) := by
  rw [add_comm]
  apply attention_perturbation_bound U hU (fun i => u ⬝ᵥ k i) (fun i => u ⬝ᵥ k' i)
    v v' hD (mul_nonneg (Real.sqrt_nonneg _) he) _ hd hv
  intro i hi
  rw [← dotProduct_sub]
  exact (dot_cs ..).trans (mul_le_mul_of_nonneg_left (hk i hi) (Real.sqrt_nonneg _))

private theorem moments (r : ℝ) (h : ℕ) :
    ((∑ i ∈ range h, (i : ℝ)*r^i) * (r-1)) =
      h*r^h - r*(∑ i ∈ range h, r^i) := by
  induction h with
  | zero => simp
  | succ h ih => rw [sum_range_succ, sum_range_succ, add_mul, ih, pow_succ, Nat.cast_succ]; ring

/-- Geometric mass and its first moment contract an affine run. The polynomial
identities give constant-size formulas off one and both limit values at one. -/
private theorem one_run (c δ b a : ℝ) (h : ℕ) :
    let r := Real.exp δ
    let G := ∑ i ∈ range h, r^i
    let M := ∑ i ∈ range h, (i : ℝ)*r^i
    (∑ i ∈ range h, Real.exp (c+i*δ)) = Real.exp c * G ∧
    (∑ i ∈ range h, Real.exp (c+i*δ)*(b+i*a)) = Real.exp c * (b*G+a*M) ∧
    G*(r-1) = r^h-1 ∧ M*(r-1) = h*r^h-r*G ∧
    (r = 1 → G = h ∧ M = (h : ℝ)*(h-1)/2) := by
  dsimp only
  simp only [Real.exp_add, Real.exp_nat_mul, ← mul_sum]
  refine ⟨trivial, ?_, geom_sum_mul .., moments .., ?_⟩
  · simp only [mul_sum, mul_add, ← mul_assoc, sum_add_distrib]
    ring_nf
    simp [mul_comm, mul_left_comm]
  · intro hr
    rw [hr]
    simp only [one_pow, mul_one, sum_const, card_range, nsmul_eq_mul, mul_one, true_and]
    induction h with
    | zero => simp
    | succ h ih => rw [sum_range_succ, ih, Nat.cast_succ]; ring

/-- Each visible affine run contributes one geometric mass and first moment to its
numerator. Summing both contributions contracts the full visible run family. -/
theorem affine_run_contract (c δ b a : ℝ) (h : ℕ) :
    (let r := Real.exp δ
     let G := ∑ i ∈ range h, r^i
     let M := ∑ i ∈ range h, (i:ℝ)*r^i
     (∑ i ∈ range h, Real.exp (c+i*δ)) = Real.exp c*G ∧
     (∑ i ∈ range h, Real.exp (c+i*δ)*(b+i*a)) = Real.exp c*(b*G+a*M) ∧
     G*(r-1) = r^h-1 ∧ M*(r-1) = h*r^h-r*G ∧
     (r=1 → G=h ∧ M=(h:ℝ)*(h-1)/2)) ∧
    ∀ (ι : Type*) (runs : Finset ι) (base slope value step : ι → ℝ) (length : ι → ℕ),
      let G j := ∑ i ∈ range (length j), (Real.exp (slope j))^i
      let M j := ∑ i ∈ range (length j), (i:ℝ)*(Real.exp (slope j))^i
      (∑ j ∈ runs, ∑ i ∈ range (length j), Real.exp (base j+i*slope j)) =
          ∑ j ∈ runs, Real.exp (base j)*G j ∧
      (∑ j ∈ runs, ∑ i ∈ range (length j), Real.exp (base j+i*slope j)*(value j+i*step j)) =
          ∑ j ∈ runs, Real.exp (base j)*(value j*G j+step j*M j) := by
  refine ⟨one_run .., ?_⟩
  intro ι runs base slope value step length
  have hr j := one_run (base j) (slope j) (value j) (step j) (length j)
  exact ⟨sum_congr rfl (fun j _ => (hr j).1), sum_congr rfl (fun j _ => (hr j).2.1)⟩

/-! ## Frozen frontiers and rotary positions -/

/-- Centering a key makes the logit change linear in the query drift. -/
theorem centered_drift (u u' k μ : Fin d → ℝ) :
    u' ⬝ᵥ (k-μ) - u ⬝ᵥ (k-μ) = (u'-u) ⬝ᵥ (k-μ) ∧
    |u' ⬝ᵥ (k-μ) - u ⬝ᵥ (k-μ)| ≤ len (u'-u) * len (k-μ) := by
  rw [← sub_dotProduct]
  exact ⟨rfl, dot_cs ..⟩

/-- The largest absolute centered logit on a block, with radius zero on an empty block. -/
def radius (B : Finset ι) (x : ι → Fin d → ℝ) (u : Fin d → ℝ) : ℝ :=
  if h : B.Nonempty then B.sup' h (fun j => |u ⬝ᵥ x j|) else 0

/-- The true block radius is subadditive even when a block is empty. -/
theorem true_radius_subadditive (B : Finset ι) (x : ι → Fin d → ℝ) (u v : Fin d → ℝ) :
    radius B x (u+v) ≤ radius B x u + radius B x v := by
  by_cases h : B.Nonempty
  · simp only [radius, dite_eq_left h, sup'_le_iff]
    intro j hj
    rw [add_dotProduct]
    exact (abs_add_le ..).trans (add_le_add (le_sup' (fun i => |u ⬝ᵥ x i|) hj)
      (le_sup' (fun i => |v ⬝ᵥ x i|) hj))
  · simp [radius, h]

/-- The ball and box guards enclose the centered axial keys. Their minimum can
still grow superadditively. -/
theorem guard_failure :
    let G (x y : ℝ) := min (Real.sqrt (x^2+y^2)) (|x|+|y|/2)
    G 3 1 + G 0 3 < G 3 4 ∧ ∀ x y, max |x| (|y|/2) ≤ G x y := by
  constructor
  · norm_num
    have h := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 10)
    have hl := min_le_left (Real.sqrt 10) (3 + 1 / 2)
    nlinarith
  · intro x y
    refine le_min (max_le ?_ ?_) (max_le ?_ ?_)
    · exact Real.le_sqrt_of_sq_le (by rw [sq_abs]; linarith [sq_nonneg y])
    · apply Real.le_sqrt_of_sq_le
      rw [div_pow,sq_abs]
      nlinarith [sq_nonneg x,sq_nonneg y]
    · linarith [abs_nonneg y]
    · linarith [abs_nonneg x]

/-- Cached pointwise enclosures and a new drift enclosure transport the whole frontier. -/
theorem frozen_frontier (B : Finset ι) (x : ι → Fin d → ℝ) (u u' : Fin d → ℝ)
    {r g : ℝ} (hr : ∀ j ∈ B, |u ⬝ᵥ x j| ≤ r) (hg : ∀ j ∈ B, |(u'-u) ⬝ᵥ x j| ≤ g) :
    ∀ j ∈ B, |u' ⬝ᵥ x j| ≤ r+g := by
  intro j hj
  calc
    _ = |u ⬝ᵥ x j + (u'-u) ⬝ᵥ x j| := by rw [sub_dotProduct]; abel_nf
    _ ≤ _ := (abs_add_le ..).trans (add_le_add (hr j hj) (hg j hj))

/-- Rescored explicit mass and tokenwise frozen-block surrogates give a positive
denominator floor and a normalized vector residual certificate. The block map assigns
each tail token its own cached center and transported radius. -/
private theorem transported_gate [NormedAddCommGroup E] [NormedSpace ℝ E] {β : Type*}
    (T : Finset ι) (block : ι → β) (c R : β → ℝ) (z : ι → ℝ) (v : ι → E)
    (Z : ℝ) (A : E) (y : E) (hZ : 0 ≤ Z) (hne : 0 < Z ∨ T.Nonempty)
    (hz : ∀ j ∈ T, |z j - c (block j)| ≤ R (block j))
    (hy : A + ∑ j ∈ T, Real.exp (c (block j)) • v j =
      (Z + ∑ j ∈ T, Real.exp (c (block j))) • y) :
    let L := Z + ∑ j ∈ T, Real.exp (c (block j)-R (block j))
    let M := Z + ∑ j ∈ T, Real.exp (z j)
    0 < L ∧ ‖M⁻¹ • (A + ∑ j ∈ T, Real.exp (z j) • v j) - y‖ ≤
      (∑ j ∈ T, Real.exp (c (block j)) * (Real.exp (R (block j))-1) * ‖v j-y‖) / L := by
  let w j := Real.exp (z j)
  let p j := Real.exp (c (block j))
  let L := Z + ∑ j ∈ T, Real.exp (c (block j)-R (block j))
  let M := Z + ∑ j ∈ T, w j
  have hl : 0 < L := hne.elim
    (fun h => add_pos_of_pos_of_nonneg h (sum_nonneg fun _ _ => (Real.exp_pos _).le))
    (fun h => add_pos_of_nonneg_of_pos hZ (sum_pos (fun _ _ => Real.exp_pos _) h))
  have hm : L ≤ M := add_le_add_right (sum_le_sum (fun j hj => Real.exp_le_exp.mpr
    (by linarith [(abs_le.mp (hz j hj)).1]))) _
  have hp := hl.trans_le hm
  have hdiff j (hj : j ∈ T) : |w j - p j| ≤ p j * (Real.exp (R (block j))-1) := by
    obtain ⟨lo,hi⟩ := GQAAnisotropicCoveringAndSketch.weight_interval (hz j hj)
    have he := Real.add_one_le_exp (R (block j))
    have he' := Real.add_one_le_exp (-R (block j))
    dsimp [w,p]
    apply abs_le.mpr
    constructor
    · nlinarith [mul_nonneg (Real.exp_pos (c (block j))).le
          (show 0 ≤ Real.exp (R (block j)) + Real.exp (-R (block j)) - 2 by linarith)]
    · linarith
  have eqv : A + ∑ j ∈ T, w j • v j - M • y =
      ∑ j ∈ T, (w j-p j) • (v j-y) := by
    change A + ∑ j ∈ T, p j • v j = (Z+∑ j ∈ T, p j) • y at hy
    simp only [M, add_smul, sum_smul, sub_smul, smul_sub, sum_sub_distrib] at hy ⊢
    abel_nf at *
    grind
  refine ⟨hl, ?_⟩
  change ‖M⁻¹ • (A + ∑ j ∈ T, w j • v j) - y‖ ≤ _ / L
  nth_rw 1 [← inv_smul_smul₀ hp.ne' y]
  rw [← smul_sub, eqv, norm_smul, Real.norm_eq_abs,
    abs_of_pos (inv_pos.mpr hp), ← div_eq_inv_mul]
  apply (div_le_div_of_nonneg_left (norm_nonneg _) hl hm).trans
  apply div_le_div_of_nonneg_right _ hl.le
  exact (norm_sum_le ..).trans (sum_le_sum fun j hj => by
    rw [norm_smul, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_right (hdiff j hj) (norm_nonneg (v j-y)))

/-- Rescore the explicit tokens and block centers at the new query. On the disjoint
tail, transport the old radius by the certified drift, then normalize the residual
using the resulting positive mass floor. -/
private theorem token_gate [DecidableEq ι] [NormedAddCommGroup E] [NormedSpace ℝ E] {β : Type*}
    (explicit T : Finset ι) (disj : Disjoint explicit T) (hne : (explicit ∪ T).Nonempty)
    (block : ι → β) (u u' : Fin d → ℝ) (key : ι → Fin d → ℝ) (μ : β → Fin d → ℝ)
    (r g : β → ℝ) (v : ι → E)
    (hr : ∀ j ∈ T, |u ⬝ᵥ (key j-μ (block j))| ≤ r (block j))
    (hg : ∀ j ∈ T, |(u'-u) ⬝ᵥ (key j-μ (block j))| ≤ g (block j)) :
    let z j := u' ⬝ᵥ key j
    let c b := u' ⬝ᵥ μ b
    let R b := r b+g b
    let Z := ∑ j ∈ explicit, Real.exp (z j)
    let A := ∑ j ∈ explicit, Real.exp (z j) • v j
    let y := (Z+∑ j ∈ T, Real.exp (c (block j)))⁻¹ •
      (A+∑ j ∈ T, Real.exp (c (block j)) • v j)
    let L := Z+∑ j ∈ T, Real.exp (c (block j)-R (block j))
    0 < L ∧ ‖attentionMean (explicit ∪ T) (Real.exp ∘ z) v - y‖ ≤
      (∑ j ∈ T, Real.exp (c (block j))*(Real.exp (R (block j))-1)*‖v j-y‖)/L := by
  dsimp only
  let Z := ∑ j ∈ explicit, Real.exp (u' ⬝ᵥ key j)
  have hz : 0 ≤ Z := sum_nonneg fun _ _ => (Real.exp_pos _).le
  have hn : 0 < Z ∨ T.Nonempty := (union_nonempty.mp hne).imp
    (sum_pos (fun _ _ => Real.exp_pos _)) id
  have hm : 0 < Z+∑ j ∈ T, Real.exp (u' ⬝ᵥ μ (block j)) := hn.elim
    (fun h => add_pos_of_pos_of_nonneg h (sum_nonneg fun _ _ => (Real.exp_pos _).le))
    (fun h => add_pos_of_nonneg_of_pos hz (sum_pos (fun _ _ => Real.exp_pos _) h))
  simp only [attentionMean,sum_union disj,Function.comp_apply]
  apply transported_gate T block (fun b => u' ⬝ᵥ μ b) (fun b => r b+g b) (fun j => u' ⬝ᵥ key j)
    v Z _ _ hz hn
  · intro j hj
    rw [← dotProduct_sub]
    exact frozen_frontier {j} (fun l => key l-μ (block l)) u u'
      (fun l hl => by rw [mem_singleton.mp hl]; exact hr j hj)
      (fun l hl => by rw [mem_singleton.mp hl]; exact hg j hj) j (mem_singleton_self j)
  · rw [smul_inv_smul₀ hm.ne']

/-- A disjoint frozen frontier needs one count, value sum, center score and transported
radius per tail block. Rescored explicit tokens and these summaries give a positive
denominator floor and a blockwise certificate for the new normalized output. -/
theorem reuse_output_gate [DecidableEq ι] [NormedAddCommGroup E] [NormedSpace ℝ E]
    {β : Type*} (explicit T : Finset ι) (disj : Disjoint explicit T)
    (hne : (explicit ∪ T).Nonempty) (block : ι → β) (u u' : Fin d → ℝ)
    (key : ι → Fin d → ℝ) (μ : β → Fin d → ℝ) (r g : β → ℝ) (v : ι → E)
    (hr : ∀ j ∈ T, |u ⬝ᵥ (key j-μ (block j))| ≤ r (block j))
    (hg : ∀ j ∈ T, |(u'-u) ⬝ᵥ (key j-μ (block j))| ≤ g (block j)) :
    open scoped Classical in
    let F := T.image block
    let B b := T.filter (block · = b)
    let z j := u' ⬝ᵥ key j
    let c b := u' ⬝ᵥ μ b
    let R b := r b+g b
    let Z := ∑ j ∈ explicit, Real.exp (z j)
    let A := ∑ j ∈ explicit, Real.exp (z j) • v j
    let w b := (B b).card * Real.exp (c b)
    let y := (Z+∑ b ∈ F, w b)⁻¹ • (A+∑ b ∈ F, Real.exp (c b) • ∑ j ∈ B b, v j)
    let L := Z+∑ b ∈ F, w b*Real.exp (-R b)
    0 < L ∧ ∀ D : β → ℝ, (∀ j ∈ T, ‖v j-y‖ ≤ D (block j)) →
      ‖attentionMean (explicit ∪ T) (Real.exp ∘ z) v - y‖ ≤
        (∑ b ∈ F, w b*(Real.exp (R b)-1)*D b)/L := by
  classical
  let F := T.image block
  let B b := T.filter (block · = b)
  let c b := u' ⬝ᵥ μ b
  let R b := r b+g b
  have maps (j) (hj : j ∈ T) : block j ∈ F := mem_image_of_mem _ hj
  have group (f : β → ℝ) : (∑ b ∈ F, (B b).card*f b) = ∑ j ∈ T, f (block j) := by
    simpa only [B,sum_const,nsmul_eq_mul] using sum_fiberwise_of_maps_to' maps f
  have num : (∑ b ∈ F, Real.exp (c b) • ∑ j ∈ B b, v j) =
      ∑ j ∈ T, Real.exp (c (block j)) • v j := by
    rw [← sum_fiberwise_of_maps_to maps (fun j => Real.exp (c (block j)) • v j)]
    exact sum_congr rfl fun b _ => by
      rw [smul_sum]
      exact sum_congr rfl fun j hj => by rw [(mem_filter.mp hj).2]
  have floorSum : (∑ b ∈ F, (B b).card*Real.exp (c b)*Real.exp (-R b)) =
      ∑ j ∈ T, Real.exp (c (block j)-R (block j)) := by
    simpa only [mul_assoc,← Real.exp_add,sub_eq_add_neg] using group (fun b => Real.exp (c b-R b))
  dsimp only
  rw [group (fun b => Real.exp (c b)),num,floorSum]
  have gate := token_gate explicit T disj hne block u u' key μ r g v hr hg
  refine ⟨gate.1, fun D hD => gate.2.trans (div_le_div_of_nonneg_right ?_ gate.1.le)⟩
  have hR j (hj : j ∈ T) : 0 ≤ R (block j) :=
    add_nonneg ((abs_nonneg _).trans (hr j hj)) ((abs_nonneg _).trans (hg j hj))
  calc
    _ ≤ ∑ j ∈ T, Real.exp (c (block j))*(Real.exp (R (block j))-1)*D (block j) :=
      sum_le_sum fun j hj => mul_le_mul_of_nonneg_left (hD j hj)
        (mul_nonneg (Real.exp_pos _).le (sub_nonneg.mpr (Real.one_le_exp (hR j hj))))
    _ = _ := by simpa only [mul_assoc] using
                  (group (fun b => Real.exp (c b)*(Real.exp (R b)-1)*D b)).symm

/-- Coordinates of a rotary pair after an angular displacement. -/
def rotate (θ : ℝ) (p : ℝ × ℝ) : ℝ × ℝ :=
  (Real.cos θ*p.1-Real.sin θ*p.2, Real.sin θ*p.1+Real.cos θ*p.2)

/-- The unit-circle identity for squared displacement specializes to the sine
half-angle chord for a rotary pair. -/
theorem rope_chord (θ : ℝ) (p : ℝ × ℝ) :
    (((rotate θ p).1-p.1)^2 + ((rotate θ p).2-p.2)^2 =
      (2*Real.sin (θ/2))^2 * (p.1^2+p.2^2)) ∧
    ∀ c s : ℝ, c^2+s^2=1 →
      (c*p.1-s*p.2-p.1)^2+(s*p.1+c*p.2-p.2)^2 = 2*(1-c)*(p.1^2+p.2^2) := by
  have unit (c s : ℝ) (h : c^2+s^2=1) :
      (c*p.1-s*p.2-p.1)^2+(s*p.1+c*p.2-p.2)^2 = 2*(1-c)*(p.1^2+p.2^2) := by
    linear_combination (p.1^2+p.2^2)*h
  refine ⟨?_, unit⟩
  have hc := Real.cos_two_mul (θ/2)
  rw [show 2*(θ/2) = θ by ring] at hc
  dsimp [rotate]
  rw [unit _ _ (Real.cos_sq_add_sin_sq θ)]
  linear_combination (p.1^2+p.2^2)*(-2*hc - 4*Real.sin_sq_add_cos_sq (θ/2))

/-- Energy in bands whose chord is at least `c` forces a global drift of at least
`c √f` times the rotary content norm. -/
theorem fast_band_lower (S : Finset (Fin n)) (q : Fin n → ℝ × ℝ) (θ : Fin n → ℝ)
    (c f : ℝ) (hc : 0 ≤ c) (hf : 0 ≤ f)
    (hs : ∀ i ∈ S, c ≤ |2*Real.sin (θ i/2)|)
    (he : f*(∑ i, ((q i).1^2+(q i).2^2)) ≤ ∑ i ∈ S, ((q i).1^2+(q i).2^2)) :
    c*Real.sqrt f*Real.sqrt (∑ i, ((q i).1^2+(q i).2^2)) ≤
      Real.sqrt (∑ i, (((rotate (θ i) (q i)).1-(q i).1)^2 +
        ((rotate (θ i) (q i)).2-(q i).2)^2)) := by
  apply Real.le_sqrt_of_sq_le
  rw [mul_pow, mul_pow, Real.sq_sqrt hf, Real.sq_sqrt (sum_nonneg fun _ _ => by positivity), mul_assoc]
  simp_rw [fun i => (rope_chord (θ i) (q i)).1]
  apply (mul_le_mul_of_nonneg_left he (sq_nonneg c)).trans
  rw [mul_sum]
  apply (sum_le_sum (g := fun i => (2*Real.sin (θ i/2))^2*((q i).1^2+(q i).2^2)) ?_).trans
    (sum_le_univ_sum_of_nonneg (fun _ => by positivity))
  intro i hi
  apply mul_le_mul_of_nonneg_right _ (by positivity)
  simpa only [sq_abs] using pow_le_pow_left₀ hc (hs i hi) 2

/-- Same-position siblings share a rotation on each pair. The rotary and unrotated
parts together preserve squared content distance. -/
theorem sibling_isometry (θ : Fin n → ℝ) (p q : Fin n → ℝ × ℝ) (x y : Fin d → ℝ) :
    (∑ i, (((rotate (θ i) (p i)).1-(rotate (θ i) (q i)).1)^2+
      ((rotate (θ i) (p i)).2-(rotate (θ i) (q i)).2)^2)) + (∑ j, (x j-y j)^2) =
    (∑ i, (((p i).1-(q i).1)^2+((p i).2-(q i).2)^2)) + ∑ j, (x j-y j)^2 := by
  congr 1
  apply sum_congr rfl
  intro i _
  dsimp [rotate]
  linear_combination (((p i).1-(q i).1)^2+((p i).2-(q i).2)^2)*
    Real.sin_sq_add_cos_sq (θ i)

end

end MLResearch.GQAEntropyPhaseWaveletAndReuse
