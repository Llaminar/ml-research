/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.QFNPerPoolExactScreenAndJointReLU
import MLResearch.QSAExactDeadWorkAndSchedule
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Algebra.Order.Floor.Div
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-! # Track 58. Online QSA selection and cache budgets

Scores are finite native values. All screen endpoints already include their arithmetic
error allowance. Capacities and traffic count bytes of specified streams.
-/

namespace MLResearch.QFNIndexerDynamicRefineAndL2Cache

open Finset QFNPerPoolExactScreenAndJointReLU
open scoped InnerProductSpace

/-- The Kth largest value, specified by two counts so ties retain their multiplicity. -/
def IsCut (u : Finset ℕ) (f : ℕ → ℝ) (k : ℕ) (t : ℝ) : Prop := open Classical in
  k ≤ (u.filter fun i => t ≤ f i).card ∧ (u.filter fun i => t < f i).card < k

private lemma filter_count_mono {u : Finset ℕ} {p q : ℕ → Prop} [DecidablePred p] [DecidablePred q]
    (h : ∀ i ∈ u, p i → q i) : (u.filter p).card ≤ (u.filter q).card :=
  card_le_card fun i hi => mem_filter.mpr ⟨(mem_filter.mp hi).1,
    h i (mem_filter.mp hi).1 (mem_filter.mp hi).2⟩

private lemma cut_mono {u : Finset ℕ} {f g : ℕ → ℝ} {k : ℕ} {a b : ℝ}
    (ha : IsCut u f k a) (hb : IsCut u g k b) (h : ∀ i ∈ u, f i ≤ g i) : a ≤ b := by
  classical
  by_contra! ba
  exact (Nat.not_le_of_lt hb.2) (ha.1.trans (filter_count_mono fun i hi ha' =>
    (ba.trans_le ha').trans_le (h i hi)))

/-- Every nonempty legal K-cut exists and its score is unique. -/
theorem kth_exists_unique (u : Finset ℕ) (f : ℕ → ℝ) {k : ℕ} (hk : 0 < k) (hu : k ≤ u.card) :
    ∃! t, IsCut u f k t := by
  classical
  let viable := u.filter fun j => k ≤ (u.filter fun i => f j ≤ f i).card
  obtain ⟨j, hj, low⟩ := u.exists_min_image f (card_pos.mp (hk.trans_le hu))
  have hv : j ∈ viable := mem_filter.mpr ⟨hj, by simpa [filter_eq_self.mpr low] using hu⟩
  obtain ⟨w, hw, highest⟩ := viable.exists_max_image f ⟨j, hv⟩
  have enough := (mem_filter.mp hw).2
  have cut : IsCut u f k (f w) := by
    refine ⟨enough, ?_⟩
    by_contra! many
    let above := u.filter fun i => f w < f i
    obtain ⟨v, hv', hmin⟩ := above.exists_min_image f (card_pos.mp (hk.trans_le many))
    have count := many.trans (filter_count_mono fun i hi h => hmin i (mem_filter.mpr ⟨hi,h⟩))
    exact ((mem_filter.mp hv').2).not_ge (highest v (mem_filter.mpr ⟨(mem_filter.mp hv').1, count⟩))
  exact ⟨_, cut, fun _ other => le_antisymm (cut_mono other cut fun _ _ => le_rfl)
    (cut_mono cut other fun _ _ => le_rfl)⟩

/-- Refined IDs contribute exact native scores. Other IDs retain certified lower bounds. -/
noncomputable def liveLower (done : Finset ℕ) (lo score : ℕ → ℝ) (i : ℕ) : ℝ :=
  if i ∈ done then score i else lo i

/-- Growing the refined set can only raise the live Kth lower bound. -/
theorem live_cutoff_mono {u a b : Finset ℕ} {lo score : ℕ → ℝ} {k : ℕ} {x y : ℝ}
    (hab : a ⊆ b) (hl : ∀ i ∈ u, lo i ≤ score i)
    (hx : IsCut u (liveLower a lo score) k x) (hy : IsCut u (liveLower b lo score) k y) :
    x ≤ y := by
  apply cut_mono hx hy
  intro i hi
  by_cases ha : i ∈ a
  · simp [liveLower, ha, hab ha]
  · by_cases hb : i ∈ b <;> simp [liveLower, ha, hb, hl i hi]

/-- K strictly better scores exclude an ID under the native smallest-ID tie rule. -/
theorem live_defout {u : Finset ℕ} {lo score : ℕ → ℝ} {i k : ℕ} {hi t : ℝ}
    (lower : ∀ j ∈ u, lo j ≤ score j) (cut : IsCut u lo k t)
    (upper : score i ≤ hi) (stop : hi < t) : k ≤ rank u score i :=
  definite_out u score lo hi 0 t i k lower (by simpa using upper) (by simpa using stop) cut.1

/-- Reference top-K IDs with native score ordering and ascending ID at equal scores. -/
noncomputable def selected (u : Finset ℕ) (s : ℕ → ℝ) (k : ℕ) : Finset ℕ := open Classical in
  u.filter fun i => rank u s i < k

private lemma drop_below_cut {u v : Finset ℕ} {lo s : ℕ → ℝ} {k : ℕ} {t : ℝ}
    (sub : v ⊆ u) (retain : ∀ i ∈ u, t ≤ s i → i ∈ v) (lower : ∀ i ∈ u, lo i ≤ s i)
    (cut : IsCut u lo k t) : selected v s k = selected u s k := by
  classical
  have enough : k ≤ (v.filter fun j => t ≤ s j).card := by
    apply cut.1.trans (card_le_card ?_)
    intro j hj
    obtain ⟨hu, reach⟩ := mem_filter.mp hj
    have hs := reach.trans (lower j hu)
    exact mem_filter.mpr ⟨retain j hu hs, hs⟩
  ext i
  by_cases below : s i < t
  · have a := live_defout lower cut (le_refl (s i)) below
    have b := definite_out v s s (s i) 0 t i k (fun _ _ => le_rfl)
      (by simp) (by simpa using below) enough
    simp [selected, Nat.not_lt_of_ge a, Nat.not_lt_of_ge b]
  · have eqn : rank v s i = rank u s i := by
      unfold rank
      congr 1
      ext j
      simp only [mem_filter]
      constructor
      · exact fun h => ⟨sub h.1, h.2⟩
      · intro h
        have above : s i ≤ s j := h.2.elim LT.lt.le fun eq => eq.1.le
        exact ⟨retain j h.1 ((le_of_not_gt below).trans above), h.2⟩
    simp only [selected, mem_filter, eqn]
    exact and_congr_left fun _ => ⟨fun h => sub h, fun h => retain i h (le_of_not_gt below)⟩

/-- A descending upper bound makes the whole suffix definite-out. Removing it before
the final selection preserves exactly the reference set, including all boundary ties. -/
theorem descending_suffix {u : Finset ℕ} {lo score hi : ℕ → ℝ} {k : ℕ} {t : ℝ}
    (lower : ∀ j ∈ u, lo j ≤ score j) (upper : ∀ j, score j ≤ hi j) (cut : IsCut u lo k t)
    {first : ℕ} {rest : List ℕ} (order : (first :: rest).Pairwise (fun a b => hi b ≤ hi a))
    (stop : hi first < t) :
    (∀ i ∈ first :: rest, k ≤ rank u score i) ∧
    selected (u \ (first :: rest).toFinset) score k = selected u score k := by
  have pruned (i) (h : i ∈ first :: rest) : hi i < t := by
    rcases List.mem_cons.mp h with rfl | hr
    · exact stop
    · exact ((List.pairwise_cons.mp order).1 i hr).trans_lt stop
  refine ⟨fun i h => live_defout lower cut (upper i) (pruned i h),
    drop_below_cut sdiff_subset (fun i hu hs => mem_sdiff.mpr ⟨hu, ?_⟩) lower cut⟩
  exact fun h => hs.not_gt ((upper i).trans_lt (pruned i (List.mem_toFinset.mp h)))

/-- A common high or a nondecreasing order never dynamically skips an initially
ambiguous pool, even in the presence of initially definite winners above it. -/
theorem nondescending_obstruction {u done : Finset ℕ} {lo score hi : ℕ → ℝ} {k i : ℕ} {t₀ t : ℝ}
    (initial : IsCut u lo k t₀) (cut : IsCut u (liveLower done lo score) k t)
    (ambiguous : t₀ ≤ hi i) (earlier : ∀ j ∈ done, hi j ≤ hi i)
    (valid : ∀ j ∈ done, score j ≤ hi j) : ¬ hi i < t := by
  classical
  intro skip
  apply (Nat.not_le_of_lt initial.2) (cut.1.trans (filter_count_mono ?_))
  intro j _ reaches
  by_cases hj : j ∈ done
  · simp [liveLower, hj] at reaches
    exact False.elim (skip.not_ge (reaches.trans ((valid j hj).trans (earlier j hj))))
  · simpa [liveLower, hj] using ((ambiguous.trans_lt skip).trans_le reaches)

/-- Left edge for the lower histogram, in coordinates relative to a common origin. -/
noncomputable def down (d x : ℝ) : ℝ := (⌊x / d⌋ : ℤ) * d

/-- Right edge for the upper histogram in the same coordinates. -/
noncomputable def up (d x : ℝ) : ℝ := (⌈x / d⌉ : ℤ) * d

/-- Both edge maps are monotone and enclose the input to within one cell per side. -/
theorem grid_enclosure {d : ℝ} (hd : 0 < d) (x : ℝ) :
    Monotone (down d) ∧ Monotone (up d) ∧
    x - d < down d x ∧ down d x ≤ x ∧ x ≤ up d x ∧ up d x < x + d := by
  have e : x / d * d = x := div_mul_cancel₀ _ hd.ne'
  refine ⟨?_, ?_, ?_⟩
  · intro a b h
    apply mul_le_mul_of_nonneg_right _ hd.le
    exact_mod_cast Int.floor_mono (div_le_div_of_nonneg_right h hd.le)
  · intro a b h
    apply mul_le_mul_of_nonneg_right _ hd.le
    exact_mod_cast Int.ceil_mono (div_le_div_of_nonneg_right h hd.le)
  unfold down up
  have a := mul_lt_mul_of_pos_right (Int.lt_floor_add_one (x / d)) hd
  have b := mul_le_mul_of_nonneg_right (Int.floor_le (x / d)) hd.le
  have c := mul_le_mul_of_nonneg_right (Int.le_ceil (x / d)) hd.le
  have f := mul_lt_mul_of_pos_right (Int.ceil_lt_add_one (x / d)) hd
  constructor <;> [linarith; exact ⟨by linarith, by linarith, by linarith⟩]

private lemma cut_map {u : Finset ℕ} {f : ℕ → ℝ} {k : ℕ} {t : ℝ} {g : ℝ → ℝ}
    (hg : Monotone g) (h : IsCut u f k t) : IsCut u (g ∘ f) k (g t) := by
  classical
  exact ⟨h.1.trans (filter_count_mono fun _ _ hle => hg hle),
   (filter_count_mono fun _ _ hlt => lt_of_not_ge fun hge => hlt.not_ge (hg hge)).trans_lt h.2⟩

/-- Kth histogram edges are exactly the rounded Kth endpoints, even in occupied tie bins. -/
theorem histogram_cutoffs {u : Finset ℕ} {lo hi : ℕ → ℝ} {k : ℕ} {l h d : ℝ}
    (hd : 0 < d) (hl : IsCut u lo k l) (hh : IsCut u hi k h) :
    IsCut u (down d ∘ lo) k (down d l) ∧ IsCut u (up d ∘ hi) k (up d h) :=
  ⟨cut_map (grid_enclosure hd l).1 hl, cut_map (grid_enclosure hd h).2.1 hh⟩

/-- Both strict decisions from the dual histogram preserve reference membership. -/
theorem histogram_sound {u : Finset ℕ} {lo s hi : ℕ → ℝ} {k i : ℕ} {l h d : ℝ}
    (hd : 0 < d) (lower : ∀ j, lo j ≤ s j) (upper : ∀ j, s j ≤ hi j)
    (hl : IsCut u lo k l) (hh : IsCut u hi k h) :
    (up d (hi i) < down d l → k ≤ rank u s i) ∧
    (up d h < down d (lo i) → rank u s i < k) := by
  obtain ⟨a,b⟩ := histogram_cutoffs hd hl hh
  have low (j) := (grid_enclosure hd (lo j)).2.2.2.1.trans (lower j)
  have high (j) := (upper j).trans (grid_enclosure hd (hi j)).2.2.2.2.1
  exact ⟨live_defout (fun j _ => low j) a (high i), fun hc =>
    definite_in u s (up d ∘ hi) (down d (lo i)) 0 (up d h) i k
      (fun j _ => high j) (by simpa using low i) (by simpa using hc) b.2⟩

/-- Each cutoff moves out by less than one bin, giving a two-bin excess-width bound. -/
theorem cutoff_width {d : ℝ} (hd : 0 < d) (l h : ℝ) :
    h - l ≤ up d h - down d l ∧ up d h - down d l < h - l + 2*d := by
  obtain ⟨_,_,a,b,_,_⟩ := grid_enclosure hd l
  obtain ⟨_,_,_,_,c,e⟩ := grid_enclosure hd h
  constructor <;> linarith

/-- On a fixed score window the width budget halves per bit and two UInt32 arrays double. -/
theorem histogram_bit_budget (width : ℝ) (b : ℕ) :
    2 * (width / (2:ℝ)^(b+1)) = (2 * (width / (2:ℝ)^b))/2 ∧
    (2^(9+1)*4, 2^(10+1)*4, 2^(11+1)*4) = (4096,8192,(16384 : ℕ)) ∧
    (∀ x d : ℝ, 0 < x → 0 < d → x < 2^b*d →
      0 ≤ ⌊x/d⌋ ∧ ⌊x/d⌋ < (2:ℤ)^b ∧ 0 < ⌈x/d⌉ ∧ ⌈x/d⌉ ≤ (2:ℤ)^b) := by
  refine ⟨by rw [pow_succ]; ring, by decide, ?_⟩
  intro x d hx hd h
  have low := div_pos hx hd
  have high := (div_lt_iff₀ hd).mpr h
  exact ⟨Int.floor_nonneg.mpr low.le, Int.floor_lt.mpr (by exact_mod_cast high),
    Int.lt_ceil.mpr (by simpa using low), Int.ceil_le.mpr (by exact_mod_cast high.le)⟩

/-- Two distinct exact scores on opposite sides of an edge become equal cutoff tests. -/
theorem boundary_spill : (3/4 : ℝ) < 5/4 ∧ up 1 (3/4) = 1 ∧ down 1 (5/4) = 1 ∧
    precedes (fun _ => (1:ℝ)) 0 1 := by
  norm_num [up, down, precedes]

/-- The Euclidean box radius is attained precisely when every coordinate is a corner. -/
theorem residual_box_corner (e : Vec) {a : ℝ} (ha : 0 ≤ a) (box : ∀ i, |e i| ≤ a) :
    ‖e‖ ≤ Real.sqrt 128 * a ∧ (‖e‖ = Real.sqrt 128 * a ↔ ∀ i, |e i| = a) := by
  have each (i : Fin 128) : (e i)^2 ≤ a^2 := by simpa using pow_le_pow_left₀ (abs_nonneg _) (box i) 2
  have sumle := sum_le_sum (s := (univ : Finset (Fin 128))) (fun i _ => each i)
  have sized : (∑ _ : Fin 128, a^2) = 128*a^2 := by simp
  have sq : (Real.sqrt 128 * a)^2 = 128*a^2 := by rw [mul_pow, Real.sq_sqrt (by norm_num)]
  have nonneg : 0 ≤ Real.sqrt 128 * a := by positivity
  refine ⟨(sq_le_sq₀ (norm_nonneg _) nonneg).mp (by rwa [EuclideanSpace.real_norm_sq_eq, sq, ← sized]), ?_⟩
  rw [← sq_eq_sq₀ (norm_nonneg _) nonneg, EuclideanSpace.real_norm_sq_eq, sq, ← sized,
    sum_eq_sum_iff_of_le (fun i _ => each i)]
  simp only [mem_univ, forall_const]
  exact forall_congr' fun i => by rw [← sq_abs (e i), sq_eq_sq₀ (abs_nonneg _) ha]

open MeasureTheory

/-- Any joint residual law with uniform marginals on [-a,a] has this second moment.
The proof integrates the marginal square and requires no independence. -/
theorem uniform_residual_energy [MeasurableSpace Vec] [BorelSpace Vec] {a : ℝ} (ha : 0 < a) (μ : Measure Vec)
    (uniform : ∀ i : Fin 128, μ.map (fun e : Vec => e i) =
      ENNReal.ofReal ((2*a)⁻¹) • volume.restrict (Set.Ioc (-a) a)) :
    (∫ e, ‖e‖^2 ∂μ) = 128*a^2/3 ∧
    Real.sqrt 3 * Real.sqrt (128*a^2/3) = Real.sqrt 128 * a := by
  have deriv (x : ℝ) : HasDerivAt (fun y : ℝ => y^3/3) (x^2) x := by
    convert ((hasDerivAt_pow 3 x).div_const 3) using 1
    ring
  have integral := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := -a) (b := a)
    (fun x _ => deriv x) ((continuous_id.pow 2).intervalIntegrable ..)
  have proj (i : Fin 128) : Continuous (fun e : Vec => e i) := by fun_prop
  have sqcont : Continuous (fun x : ℝ => x^2) := continuous_id.pow 2
  have int (i : Fin 128) : Integrable (fun e : Vec => (e i)^2) μ := by
    apply (integrable_map_measure sqcont.aestronglyMeasurable (proj i).aemeasurable).mp
    rw [uniform]
    exact sqcont.integrableOn_Ioc.smul_measure ENNReal.ofReal_ne_top
  have moment (i : Fin 128) : (∫ e : Vec, (e i)^2 ∂μ) = a^2/3 := by
    rw [← integral_map (proj i).aemeasurable sqcont.aestronglyMeasurable, uniform,
      integral_smul_measure, ENNReal.toReal_ofReal (by positivity), smul_eq_mul,
      ← intervalIntegral.integral_of_le (show -a ≤ a by linarith), integral]
    field_simp
    ring
  constructor
  · simp_rw [EuclideanSpace.real_norm_sq_eq]
    rw [integral_finsetSum _ (fun i _ => int i)]
    simp [moment]
    ring
  · rw [← Real.sqrt_mul (by norm_num), show 3*(128*a^2/3) = 128*a^2 by ring,
      Real.sqrt_mul (by norm_num), Real.sqrt_sq ha.le]

/-- An upward encoded residual (intersected with the box) safely bounds the dot error
inside the aligned record. The residual is computed before discarding the source key. -/
theorem residual_record (q e : Vec) {a stored : ℝ} (ha : 0 ≤ a) (box : ∀ i, |e i| ≤ a)
    (enc : ‖e‖ ≤ stored) :
    |⟪q,e⟫_ℝ| ≤ ‖q‖ * min stored (Real.sqrt 128 * a) ∧
    (∀ q8 k8 : Vec, |⟪q,k8+e⟫_ℝ - ⟪q8,k8⟫_ℝ| ≤
      ‖q‖ * min stored (Real.sqrt 128 * a) + ‖q-q8‖ * ‖k8‖) ∧ 128+4+2+2 = (136 : ℕ) := by
  have bounded := mul_le_mul_of_nonneg_left (le_min enc (residual_box_corner e ha box).1) (norm_nonneg q)
  refine ⟨(abs_real_inner_le_norm ..).trans bounded, ?_, rfl⟩
  intro q8 k8
  exact (bilinear_true_query q (k8+e) q8 k8).trans (by simpa using add_le_add_left bounded (‖q-q8‖ * ‖k8‖))

/-- Scaled exact positive-part prefix plus certified positive-part suffix and absolute guard. -/
noncomputable def hybrid (m : ℕ) (s hi : Fin 4 → ℝ) (scale margin : ℝ) : ℝ :=
  scale * (∑ h, if h.val < m then max 0 (s h) else hi h) + margin

open QSACertifiedQuantizedIndex (Close exact_leaf close_pad rounded_add close_scale gpu_gamma14)

/-- Rounded head accumulation in reverse-list order so the first head is evaluated first. -/
noncomputable def headSum (round : ℝ → ℝ) (xs : List ℝ) : ℝ :=
  xs.foldr (fun x acc => round (acc+x)) 0

private lemma head_sum_close (R : ℝ → ℝ) {u : ℝ} (hu : 0 ≤ u)
    (hr : ∀ z, |R z-z| ≤ u*|z|) (xs : List ℝ) (pos : ∀ x ∈ xs, 0 ≤ x) :
    Close u xs.length xs.sum (headSum R xs) xs.sum := by
  induction xs with
  | nil => simp [Close, headSum]
  | cons x xs ih =>
    have hx (n : ℕ) : Close u n x x x := by
      induction n with
      | zero => simpa [abs_of_nonneg (pos x (by simp))] using exact_leaf u x
      | succ n prev => exact close_pad hu prev
    have h := rounded_add hu (ih (fun y hy => pos y (by simp [hy]))) (hx xs.length)
      (hr (headSum R xs + x))
    simpa only [List.length_cons, List.sum_cons, headSum, List.foldr_cons, add_comm x xs.sum] using h

/-- Each prefix test discards only a native loser, including all four rounded head adds
and the rounded final scale. Suffix caps enclose native positive parts. -/
theorem hybrid_defout {u : Finset ℕ} {lo score : ℕ → ℝ} {k i m : ℕ} {t c g : ℝ}
    (s hi : Fin 4 → ℝ) (R : ℝ → ℝ) (hc : 0 ≤ c)
    (hr : ∀ z, |R z-z| ≤ ((2:ℝ)⁻¹^24)*|z|) (caps : ∀ h, m ≤ h.val → max 0 (s h) ≤ hi h)
    (native : score i = R (c * headSum R (List.ofFn (fun h => max 0 (s h))).reverse))
    (guard : (14*((2:ℝ)⁻¹^24)/(1-14*((2:ℝ)⁻¹^24))) * (c * ∑ h, max 0 (s h)) ≤ g)
    (lower : ∀ j ∈ u, lo j ≤ score j) (cut : IsCut u lo k t)
    (stop : hybrid m s hi c g < t) : k ≤ rank u score i := by
  let xs := (List.ofFn (fun h => max 0 (s h))).reverse
  have pos : ∀ x ∈ xs, 0 ≤ x := by
    intro x hx
    obtain ⟨h,rfl⟩ := List.mem_ofFn.mp (List.mem_reverse.mp hx)
    exact le_max_left ..
  have sum_eq : xs.sum = ∑ h, max 0 (s h) := by
    simp only [xs, List.sum_reverse, List.sum_ofFn]
  have hu : 0 ≤ ((2:ℝ)⁻¹^24) := by positivity
  have h4 : Close ((2:ℝ)⁻¹^24) 4 (c*xs.sum) (c*headSum R xs) (c*xs.sum) := by
    simpa only [xs, List.length_reverse, List.length_ofFn] using
      close_scale hc (head_sum_close R hu hr xs pos)
  have zero : Close ((2:ℝ)⁻¹^24) 4 0 0 0 := by simp [Close]
  have h5 : Close ((2:ℝ)⁻¹^24) 5 (c*xs.sum) (score i) (c*xs.sum) := by
    rw [native]
    change Close _ 5 _ (R (c*headSum R xs)) _
    simpa only [add_zero] using rounded_add hu h4 zero (z := R (c*headSum R xs)) (by simpa using hr (c*headSum R xs))
  have pad (n : ℕ) : Close ((2:ℝ)⁻¹^24) (5+n) (c*xs.sum) (score i) (c*xs.sum) := by
    induction n with
    | zero => exact h5
    | succ n ih => exact close_pad hu ih
  have err := (abs_le.mp (gpu_gamma14 (pad 9))).2
  rw [sum_eq] at err
  have ranking : score i ≤ c * (∑ h, max 0 (s h)) + g := by linarith
  apply live_defout lower cut (ranking.trans ?_) stop
  apply add_le_add_left (mul_le_mul_of_nonneg_left (sum_le_sum ?_) hc)
  intro h _
  split_ifs with hh
  · exact le_rfl
  · exact caps h (by omega)

/-- All tight heads leave the initial upper score unchanged at every prefix. -/
theorem tight_heads_obstruction (s : Fin 4 → ℝ) (m : ℕ) {c g t : ℝ}
    (reach : t ≤ c * (∑ h, max 0 (s h)) + g) :
    ¬ hybrid m s (fun h => max 0 (s h)) c g < t := by
  simpa [hybrid] using not_lt_of_ge reach

/-- Broadcasting one reduced prefix test to a 16-lane pool gives unanimous control flow. -/
theorem pool_lane_consensus (m : ℕ) (s hi : Fin 4 → ℝ) (c g t : ℝ) [Decidable (hybrid m s hi c g < t)]
    (vote : Fin 16 → Bool) (broadcast : ∀ lane, vote lane = decide (hybrid m s hi c g < t)) :
    ∀ a b, vote a = vote b := fun a b => (broadcast a).trans (broadcast b).symm

/-- One register load fixes the memory floor. The overlapped roofline improves exactly
when four dots exceed that floor and the omitted dots pay for the prefix checks. -/
theorem register_break_even (load dot checks : ℝ) (m : ℕ) :
    max load (m*dot + checks) < max load (4*dot) ↔
    load < 4*dot ∧ checks < (4-(m:ℝ))*dot := by
  rw [max_lt_iff]
  constructor
  · rintro ⟨a,b⟩
    have h := (lt_max_iff.mp a).resolve_left (lt_irrefl _)
    rw [max_eq_right h.le] at b
    exact ⟨h, by linarith⟩
  · rintro ⟨a,b⟩
    rw [max_eq_right a.le]
    exact ⟨a, by linarith⟩

/-- FP32 query bytes for a tile of rows. The complete row has heads times headDim scalars. -/
def queryBytes (rows heads headDim : ℕ) : ℕ := rows * (heads * headDim) * 4

/-- Whole-tile capacity and the ideal single-fill saving on repeated complete scans. -/
theorem query_residency (rows heads d cap repeats : ℕ) :
    (queryBytes rows heads d ≤ cap ↔ rows*(heads*d)*4 ≤ cap) ∧
    queryBytes 32 1 128 = 16384 ∧ queryBytes 32 4 128 = 65536 ∧
    16384 < queryBytes 32 4 128 ∧ 32768 < queryBytes 32 4 128 ∧
    queryBytes 32 4 128 ≤ 131072 ∧
    (repeats+1)*queryBytes rows heads d = queryBytes rows heads d + repeats*queryBytes rows heads d := by
  refine ⟨Iff.rfl, rfl, rfl, by decide, by decide, by decide, ?_⟩
  ring

/-- Logical three-pass score bytes, counting both sides of each four-byte RMW. -/
def scoreTax (rows pools hits : ℕ) : ℕ := 2*rows*pools*4 + 8*hits

/-- Score materialization, including H scattered read/modify/writes, scales per tile. -/
theorem score_materialization (rows pools hits : ℕ) :
    scoreTax rows pools hits = rows*pools*4 + rows*pools*4 + hits*(4+4) ∧
    2*32*16384*4 = (4194304 : ℕ) := by
  exact ⟨by unfold scoreTax; ring, rfl⟩

/-- Additive time ledger for the two cache gates. The sparse schedule pays for a
score round trip, scattered updates and a separate select. Key savings in the hot
regime may still be positive. All cost coefficients use a common time unit. -/
theorem schedule_dominance (rows heads d l1 keybytes l2 pools hits : ℕ)
    (base extraQ byteTime scatter selectTime savedCompute hotSaving coldSaving : ℝ)
    (miss : l1 < queryBytes rows heads d) (hot : keybytes ≤ l2) :
    let tax := scoreTax rows pools hits * byteTime + hits*scatter + selectTime
    let sparse := base + (if queryBytes rows heads d ≤ l1 then 0 else extraQ) + tax -
      savedCompute - (if keybytes ≤ l2 then hotSaving else coldSaving)
    (base < sparse ↔ savedCompute + hotSaving < extraQ + tax) ∧
    (0 < tax → savedCompute + hotSaving ≤ extraQ → base < sparse) := by
  dsimp only
  simp only [miss.not_ge, hot, ↓reduceIte]
  exact ⟨⟨fun h => by linarith, fun h => by linarith⟩, fun ht hs => by linarith⟩

/-- Integer capacity includes the last exactly fitting pool. -/
theorem pool_capacity (cap bytes pools : ℕ) (hb : 0 < bytes) :
    pools*bytes ≤ cap ↔ pools ≤ cap/bytes := (Nat.le_div_iff_mul_le hb).symm

/-- Packed Q8, FP32 and joint capacities at the audited and last-level budgets. -/
theorem hardware_capacities :
    (8388608/136, 8388608/512, 8388608/648) = (61680,16384,(12945 : ℕ)) ∧
    (6291456/136, 6291456/512, 6291456/648) = (46260,12288,(9709 : ℕ)) ∧
    (100663296/136, 100663296/512, 100663296/648) = (740171,196608,(155344 : ℕ)) := by
  norm_num

/-- At 131072 tokens Q8 still fits both GPUs. At 262144 tokens both arrays spill on both. -/
theorem context_cliffs :
    16384*512 = (8388608 : ℕ) ∧ 6291456 < 16384*512 ∧
    32768*136 ≤ 6291456 ∧ 6291456 ≤ 8388608 ∧ 8388608 < 32768*512 ∧
    8388608 < 65536*136 ∧ 8388608 < 65536*512 := by decide

/-- A stripe is the intersection of a fixed-width range with the remaining pool IDs. -/
def stripeLength (pools width stripe : ℕ) : ℕ := min width (pools - stripe*width)

/-- Ceiling division gives the minimum covering count. Every pool belongs to its
quotient stripe at its remainder offset, and even the final short stripe fits. -/
theorem stripe_partition (pools width bytes cap : ℕ) (hw : 0 < width) (fit : width*bytes ≤ cap) :
    (∀ n, (pools+width-1)/width ≤ n ↔ pools ≤ width*n) ∧
    (∀ j, stripeLength pools width j * bytes ≤ cap) ∧
    (∀ j off, off < stripeLength pools width j → j*width+off < pools ∧ (j*width+off)/width = j) ∧
    (∀ i < pools, i/width < (pools+width-1)/width ∧
      i%width < stripeLength pools width (i/width) ∧ i/width*width + i%width = i) := by
  have ceil (n : ℕ) : (pools+width-1)/width ≤ n ↔ pools ≤ width*n := ceilDiv_le_iff_le_mul hw
  refine ⟨ceil, fun j => (Nat.mul_le_mul_right bytes (min_le_left _ _)).trans fit, ?_, ?_⟩
  · intro j off hoff
    obtain ⟨hw',hp'⟩ := lt_min_iff.mp hoff
    exact ⟨by omega, by rw [Nat.mul_comm j, Nat.mul_add_div hw, Nat.div_eq_of_lt hw', Nat.add_zero]⟩
  intro i hi
  have eqn := Nat.div_add_mod i width
  rw [Nat.mul_comm width] at eqn
  refine ⟨?_, lt_min (Nat.mod_lt _ hw) (by omega), eqn⟩
  by_contra! h
  have := (ceil _).mp h
  rw [Nat.mul_comm width] at this
  omega

open QSAExactDeadWorkAndSchedule

/-- Merging canonical summaries is associative on arbitrary ranked stripe top-Ks. -/
theorem stripe_merge_assoc {α : Type*} [LinearOrder α] (k : ℕ) (a b c : List (Pool α)) :
    mergeTopK k (mergeTopK k (topPools k a) (topPools k b)) (topPools k c) =
      mergeTopK k (topPools k a) (mergeTopK k (topPools k b) (topPools k c)) := by
  simp only [← topPools_append, List.append_assoc]

/-- Folding bounded summaries returns the same ordered score/ID list as a global sort. -/
theorem stripe_stream_exact {α : Type*} [LinearOrder α] (k : ℕ) (stripes : List (List (Pool α)))
    (seen : List (Pool α)) :
    stripes.foldl (fun acc run => mergeTopK k acc (topPools k run)) (topPools k seen) =
      topPools k (seen ++ stripes.flatten) := by
  induction stripes generalizing seen with
  | nil => simp
  | cons r rs ih => simp only [List.foldl_cons, ← topPools_append, ih, List.flatten_cons,
      List.append_assoc]

/-- Unpadded summaries send exactly one score/ID pair per retained entry. With
fixed K slots per stripe the input traffic is exactly 8 S K bytes per row. -/
theorem stripe_merge_bytes (sizes : List ℕ) (k : ℕ) :
    (sizes.map (fun n => 8 * min k n)).sum ≤ 8*sizes.length*k ∧
    ((∀ n ∈ sizes, k ≤ n) → (sizes.map (fun n => 8 * min k n)).sum = 8*sizes.length*k) := by
  induction sizes with
  | nil => simp
  | cons n ns ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    constructor
    · nlinarith [ih.1, min_le_left k n]
    · intro h
      rw [min_eq_left (h n (by simp)), ih.2 (fun i hi => h i (by simp [hi]))]
      ring

end MLResearch.QFNIndexerDynamicRefineAndL2Cache
