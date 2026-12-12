/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.PlannerSkewedOverlayAndMTPCost
import Mathlib.Data.Fintype.Pigeonhole

/-!
# Parallel service and closed migration waves in TieredOverlay

A fixed expert count constrains the feasible routed masses. Parallel service
balances tier times, while additive placement orders expert cost differences.
At a participant tie, gains depend on which other sources a cohort covers.
Moving experts form a balanced directed multigraph with distinct edge IDs.
The wave price assumes independent lanes and simultaneous starts.
-/

namespace MLResearch.OverlayMakespanEquilibriumAndMultiStragglerCycles

noncomputable section

open Finset

section Tiers

variable {a b t x y : ℝ}

/-- Additive service in the constant per-slot specialization, including fixed staging. -/
def additive (a b t x : ℝ) : ℝ := a * x + b * (1 - x) + t

/-- Completion time when tier zero and the staged tier one run in parallel. -/
def makespan (a b t x : ℝ) : ℝ := max (a * x) (b * (1 - x) + t)

/-- Crossing of the two service lines, clipped at full residency. -/
def equilibrium (a b t : ℝ) : ℝ := min 1 ((b + t) / (a + b))

/-- A cheaper first tier makes every strict increase in hit mass attractive. -/
theorem additive_strict_saturation (hab : a < b) (h : x < y) :
    additive a b t y < additive a b t x := by
  unfold additive
  nlinarith [mul_pos (sub_pos.mpr hab) (sub_pos.mpr h)]

open PlannerSkewedOverlayAndMTPCost in
/-- Under an exact slot quota the sorted prefix minimizes additive service.
Any other minimizer must realize the same mass. -/
theorem quota_additive_optimum {E C₀ : ℕ} {p : Fin E → ℝ} (hp : Popularity p)
    (s : Finset (Fin E)) (hs : s.card = C₀) (hab : a < b) :
    additive a b t (hit p C₀) ≤ additive a b t (∑ i ∈ s, p i) ∧
    (additive a b t (hit p C₀) = additive a b t (∑ i ∈ s, p i) ↔
      hit p C₀ = ∑ i ∈ s, p i) := by
  rcases (topC_optimal hp s hs).eq_or_lt with h | h
  · rw [h]
    simp
  · have hlt := additive_strict_saturation (t := t) hab h
    exact ⟨hlt.le, iff_of_false hlt.ne h.ne'⟩

/-- Both services agree at the untruncated crossing. -/
theorem tier_service_balance (ha : 0 < a) (hb : 0 < b) (ht : t ≤ a) :
    a * equilibrium a b t = b * (1 - equilibrium a b t) + t := by
  have hd : 0 < a + b := by positivity
  rw [equilibrium, min_eq_right ((div_le_iff₀ hd).mpr (by linarith))]
  field_simp
  ring

/-- The staged tier determines completion everywhere left of the clipped crossing. -/
theorem makespan_left (ha : 0 < a) (hb : 0 < b) (hx : x ≤ equilibrium a b t) :
    makespan a b t x = b * (1 - x) + t := by
  have h := (le_div_iff₀ (add_pos ha hb)).mp (le_min_iff.mp hx).2
  exact max_eq_right (by linarith)

/-- Beyond the crossing, every extra slot of mass costs the full first-tier slope. -/
theorem makespan_right (ha : 0 < a) (hb : 0 < b) (ht : t ≤ a)
    (hx : equilibrium a b t ≤ x) : makespan a b t x = a * x := by
  apply max_eq_left
  nlinarith [tier_service_balance ha hb ht, mul_le_mul_of_nonneg_left hx (add_pos ha hb).le]

/-- The clipped crossing is feasible and uniquely optimal. When staging alone exceeds
the first tier's full load, its cost is the exact optimum. -/
theorem makespan_equilibrium_exact (ha : 0 < a) (hb : 0 < b) (ht : 0 ≤ t) :
    equilibrium a b t ∈ Set.Ioc (0 : ℝ) 1 ∧
    makespan a b t (equilibrium a b t) =
      (if t ≤ a then a * (b + t) / (a + b) else t) ∧
    ∀ z ∈ Set.Icc (0 : ℝ) 1, z ≠ equilibrium a b t →
      makespan a b t (equilibrium a b t) < makespan a b t z := by
  have hd := add_pos ha hb
  have clamp (h : a ≤ t) : equilibrium a b t = 1 :=
    min_eq_left ((le_div_iff₀ hd).mpr (by linarith))
  refine ⟨⟨lt_min zero_lt_one (by positivity), min_le_left _ _⟩, ?_, ?_⟩
  · split
    next h =>
      rw [makespan_right ha hb h le_rfl, equilibrium,
        min_eq_right ((div_le_iff₀ hd).mpr (by linarith)), mul_div_assoc]
    next h => rw [makespan_left ha hb le_rfl, clamp (le_of_not_ge h)]; ring
  · intro z hz hne
    rcases hne.lt_or_gt with h | h
    · rw [makespan_left ha hb le_rfl, makespan_left ha hb h.le]
      exact add_lt_add_left (mul_lt_mul_of_pos_left (sub_lt_sub_left h 1) hb) _
    · have hta : t ≤ a := by
        by_contra! hta
        rw [clamp hta.le] at h
        exact h.not_ge hz.2
      rw [makespan_right ha hb hta le_rfl, makespan_right ha hb hta h.le]
      exact mul_lt_mul_of_pos_left h ha

/-- With a binding hit ceiling below equilibrium, saturation also minimizes the peak. -/
theorem binding_quota_optimum (ha : 0 < a) (hb : 0 < b)
    (hy : y ≤ equilibrium a b t) (h : x < y) :
    makespan a b t y < makespan a b t x := by
  rw [makespan_left ha hb hy, makespan_left ha hb (h.le.trans hy)]
  nlinarith

private theorem staging_below_capacity (ha : 0 < a) (hb : 0 < b)
    (hx : equilibrium a b t < x) (hcap : x ≤ 1) : t ≤ a := by
  by_contra! h
  rw [equilibrium, min_eq_left ((le_div_iff₀ (add_pos ha hb)).mpr (by linarith))] at hx
  exact hx.not_ge hcap

/-- Saturating beyond the optimum loses exactly the ratio of the two masses. -/
theorem additive_saturation_suboptimal (ha : 0 < a) (hb : 0 < b) (ht : 0 ≤ t)
    (hx : equilibrium a b t < x) (hcap : x ≤ 1) :
    makespan a b t (equilibrium a b t) < makespan a b t x ∧
    makespan a b t x / makespan a b t (equilibrium a b t) = x / equilibrium a b t := by
  have hta := staging_below_capacity ha hb hx hcap
  have opt := makespan_equilibrium_exact ha hb ht
  refine ⟨opt.2.2 x ⟨opt.1.1.le.trans hx.le, hcap⟩ hx.ne', ?_⟩
  rw [makespan_right ha hb hta hx.le, makespan_right ha hb hta le_rfl,
    mul_div_mul_left _ _ ha.ne']

/-- Demoting to equilibrium reduces the peak by exactly the first-tier time
freed, even though the additive planner strictly prefers saturation. -/
theorem exact_demotion_improves_makespan (ha : 0 < a) (hab : a < b) (ht : 0 ≤ t)
    (hx : equilibrium a b t < x) (hcap : x ≤ 1) :
    additive a b t x < additive a b t (equilibrium a b t) ∧
    makespan a b t (equilibrium a b t) < makespan a b t x ∧
    makespan a b t x - makespan a b t (equilibrium a b t) =
      a * (x - equilibrium a b t) := by
  have hb := ha.trans hab
  have hlt := (additive_saturation_suboptimal ha hb ht hx hcap).1
  have hta := staging_below_capacity ha hb hx hcap
  exact ⟨additive_strict_saturation hab hx, hlt, by
    rw [makespan_right ha hb hta hx.le, makespan_right ha hb hta le_rfl, mul_sub]⟩

/-- A strict additive preference still permits loss arbitrarily close to a factor two. -/
theorem near_double_saturation_loss {ε : ℝ} (hε : 0 < ε) :
    ∃ b : ℝ, 1 < b ∧ 2 - ε < makespan 1 b 0 1 / makespan 1 b 0 (equilibrium 1 b 0) ∧
      makespan 1 b 0 1 / makespan 1 b 0 (equilibrium 1 b 0) < 2 := by
  let b := 1 + ε
  have hb : 1 < b := by dsimp [b]; linarith
  have hb' : 0 < b := by linarith
  have h : (b + 0) / (1 + b) < 1 := (div_lt_iff₀ (by positivity)).mpr (by linarith)
  have hx : equilibrium 1 b 0 < 1 := lt_of_le_of_lt (min_le_right _ _) h
  refine ⟨b, hb, ?_⟩
  rw [(additive_saturation_suboptimal zero_lt_one hb' le_rfl hx le_rfl).2,
    equilibrium, min_eq_right h.le, add_zero, one_div, inv_div]
  rw [lt_div_iff₀ hb', div_lt_iff₀ hb']
  dsimp [b]
  constructor <;> nlinarith [sq_pos_of_pos hε]

end Tiers

section Participants

variable {P : ℕ} [NeZero P] {L : Fin P → ℝ} {s d : Fin P} {δ η : ℝ}

/-- Completion of a nonempty set of parallel participants. -/
def peak (L : Fin P → ℝ) : ℝ := univ.sup' univ_nonempty L

/-- Every participant attaining the current maximum. -/
def bottlenecks (L : Fin P → ℝ) : Finset (Fin P) := univ.filter fun p => L p = peak L

/-- A closed exchange can remove and add different times on unlike endpoints. -/
def transfer (L : Fin P → ℝ) (s d : Fin P) (δ η : ℝ) (p : Fin P) : ℝ :=
  if p = s then L p - δ else if p = d then L p + η else L p

private theorem le_peak (L : Fin P → ℝ) (p : Fin P) : L p ≤ peak L :=
  le_sup' L (mem_univ p)

private theorem at_peak {p : Fin P} : p ∈ bottlenecks L ↔ L p = peak L := by
  simp [bottlenecks]

/-- Strict descent requires lowering every old maximizer and keeping all
other participants below the old peak. -/
theorem peak_descent_iff (L R : Fin P → ℝ) :
    peak R < peak L ↔
      (∀ p ∈ bottlenecks L, R p < L p) ∧ (∀ p ∉ bottlenecks L, R p < peak L) := by
  constructor
  · intro h
    exact ⟨fun p hp => (le_peak R p).trans_lt (h.trans_eq (at_peak.mp hp).symm),
      fun p _ => (le_peak R p).trans_lt h⟩
  · rintro ⟨h, g⟩
    apply (sup'_lt_iff _).mpr
    intro p _
    by_cases hp : p ∈ bottlenecks L
    · exact (h p hp).trans_le (le_peak L p)
    · exact g p hp

/-- A single source reduction leaves another tied source untouched.
Even filling the receiver exactly to the old maximum cannot change this gain. -/
theorem tied_straggler_isolated_gain_zero (htie : 1 < (bottlenecks L).card)
    (hδ : 0 < δ) (hd : L d < peak L) (hroom : L d + η ≤ peak L) :
    peak L - peak (transfer L s d δ η) = 0 := by
  obtain ⟨p, hp, hps⟩ := exists_mem_ne htie s
  have hmax := at_peak.mp hp
  have hpd : p ≠ d := fun h => hd.ne (h ▸ hmax)
  apply sub_eq_zero.mpr
  apply le_antisymm
  · have h := le_peak (transfer L s d δ η) p
    simpa [transfer, hps, hpd, hmax] using h
  · apply sup'_le
    intro q _
    by_cases hq : q = s
    · simpa only [transfer, ite_eq_left hq] using (sub_le_self (L q) hδ.le).trans (le_peak L q)
    · by_cases hdq : q = d
      · subst q
        simpa [transfer, hq] using hroom
      · simpa [transfer, hq, hdq] using le_peak L q

/-- A gate requiring positive projected service net of cost has no seed,
even before checking phase safety, residency or a minimum benefit. -/
theorem tied_candidates_have_no_seed {m : ℕ} (htie : 1 < (bottlenecks L).card)
    (src dst : Fin m → Fin P) (cut add scale cost : Fin m → ℝ)
    (hcut : ∀ i, 0 < cut i) (hd : ∀ i, L (dst i) < peak L)
    (hroom : ∀ i, L (dst i) + add i ≤ peak L) (hc : ∀ i, 0 ≤ cost i) :
    ¬ ∃ i, cost i < scale i *
      (peak L - peak (transfer L (src i) (dst i) (cut i) (add i))) := by
  rintro ⟨i, h⟩
  rw [tied_straggler_isolated_gain_zero htie (hcut i) (hd i) (hroom i), mul_zero] at h
  exact (hc i).not_gt h

/-- Two disjoint cycles covering exactly the tied pair have strictly complementary gains. -/
theorem makespan_reduction_supermodular_at_tie {a b x y : Fin P} {u v r w : ℝ}
    (hB : bottlenecks L = {a, b}) (hab : a ≠ b) (hxy : x ≠ y)
    (hu : 0 < u) (hv : 0 < v) (hx : L x < peak L) (hy : L y < peak L)
    (hr : L x + r < peak L) (hw : L y + w < peak L) :
    let A := transfer L a x u r
    let B := transfer L b y v w
    (peak L - peak A) + (peak L - peak B) = 0 ∧
      (peak L - peak A) + (peak L - peak B) < peak L - peak (transfer A b y v w) := by
  have htie : 1 < (bottlenecks L).card := by simp [hB, hab]
  have hn {p : Fin P} (hp : L p < peak L) : p ≠ a ∧ p ≠ b := by
    have h : p ∉ bottlenecks L := fun h => hp.ne (at_peak.mp h)
    simpa [hB] using h
  dsimp only
  rw [tied_straggler_isolated_gain_zero htie hu hx hr.le,
    tied_straggler_isolated_gain_zero htie hv hy hw.le, add_zero]
  refine ⟨rfl, sub_pos.mpr ((sup'_lt_iff _).mpr ?_)⟩
  intro p _
  by_cases pb : p = b
  · subst p
    simp only [transfer, ite_true, ite_eq_right hab.symm, ite_eq_right (hn hx).2.symm]
    exact (sub_lt_self _ hv).trans_le (le_peak L b)
  by_cases py : p = y
  · subst p
    simpa [transfer, pb, (hn hy).1, hxy.symm] using hw
  simp only [transfer, ite_eq_right pb, ite_eq_right py]
  by_cases pa : p = a
  · rw [ite_eq_left pa]
    exact (sub_lt_self _ hu).trans_le (le_peak L p)
  by_cases px : p = x
  · subst p
    simpa [pa] using hr
  rw [ite_eq_right pa, ite_eq_right px]
  exact (le_peak L p).lt_of_ne fun h => by simpa [hB, pa, pb] using at_peak.mpr h

/-- Total receiver charge from one cycle per selected source, allowing shared receivers. -/
def incoming (S : Finset (Fin P)) (dst : Fin P → Fin P) (add : Fin P → ℝ) (q : Fin P) : ℝ :=
  ∑ p ∈ S, if dst p = q then add p else 0

/-- Net loads after simultaneously applying the selected source cycles. -/
def cohort (L : Fin P → ℝ) (S : Finset (Fin P)) (dst : Fin P → Fin P)
    (cut add : Fin P → ℝ) (q : Fin P) : ℝ :=
  L q - (if q ∈ S then cut q else 0) + incoming S dst add q

/-- One reducing cycle per bottleneck suffices when destinations have joint
headroom. At least one receiver lies outside the cover. -/
theorem bottleneck_cover_cohort_strict_descent (L : Fin P → ℝ) (dst : Fin P → Fin P)
    (cut add : Fin P → ℝ) (hcut : ∀ p ∈ bottlenecks L, 0 < cut p)
    (hd : ∀ p ∈ bottlenecks L, dst p ∉ bottlenecks L)
    (hroom : ∀ q ∉ bottlenecks L, L q + incoming (bottlenecks L) dst add q < peak L) :
    peak (cohort L (bottlenecks L) dst cut add) < peak L ∧
    (bottlenecks L).card ≤ P - 1 := by
  constructor
  · apply (peak_descent_iff _ _).mpr
    constructor
    · intro q hq
      have hz : incoming (bottlenecks L) dst add q = 0 := by
        apply sum_eq_zero
        intro p hp
        exact ite_eq_right (show dst p ≠ q from fun h => hd p hp (h.symm ▸ hq))
      simpa [cohort, hq, hz] using sub_lt_self (L q) (hcut q hq)
    · intro q hq
      simpa [cohort, hq] using hroom q hq
  · obtain ⟨p, _, hp⟩ := exists_mem_eq_sup' univ_nonempty L
    have h := card_lt_card ((ssubset_iff_of_subset (subset_univ _)).mpr
      ⟨dst p, mem_univ _, hd p (at_peak.mpr hp.symm)⟩)
    rw [card_univ, Fintype.card_fin] at h
    omega

/-- Quadratic load potential used for local search inside a flat peak. -/
def sumSquares (L : Fin P → ℝ) : ℝ := ∑ p, L p ^ 2

/-- A time-conserving transfer into strict headroom pays a positive, exact
quadratic dividend even when another source still gates completion. -/
theorem lexicographic_or_sum_sq_escape (hs : L s = peak L)
    (hδ : 0 < δ) (hd : L d < peak L - δ) :
    sumSquares L - sumSquares (transfer L s d δ δ) = 2 * δ * (peak L - L d - δ) ∧
    sumSquares (transfer L s d δ δ) < sumSquares L := by
  have hsd : s ≠ d := by
    intro h
    subst d
    linarith
  have heq : sumSquares L - sumSquares (transfer L s d δ δ) =
      2 * δ * (peak L - L d - δ) := by
    unfold sumSquares
    rw [← sum_sub_distrib, ← sum_erase_add _ _ (mem_univ s),
      sum_eq_single_of_mem d (mem_erase.mpr ⟨hsd.symm, mem_univ d⟩)]
    · simp only [transfer, ite_true, ite_eq_right hsd.symm, hs]
      ring
    · intro p hp hpd
      simp [transfer, (mem_erase.mp hp).1, hpd]
  refine ⟨heq, sub_pos.mp ?_⟩
  rw [heq]
  exact mul_pos (by positivity) (by linarith)

end Participants

section Cycles

variable {P E : ℕ} {src dst : Fin E → Fin P} {S C : Finset (Fin E)}

/-- Exact quota conservation on the remaining expert IDs, including parallel edges. -/
def balanced (src dst : Fin E → Fin P) (S : Finset (Fin E)) : Prop :=
  ∀ p, (S.filter fun e => src e = p).card = (S.filter fun e => dst e = p).card

/-- A closed directed walk of two to P edges visiting each source exactly once.
The last destination equals the first source. -/
def simpleCycle (src dst : Fin E → Fin P) (C : Finset (Fin E)) : Prop :=
  2 ≤ C.card ∧ C.card ≤ P ∧ ∃ e : ℕ → Fin E,
    C = (range C.card).image e ∧
    Set.InjOn (fun i => src (e i)) ↑(range C.card) ∧
    (∀ i < C.card, dst (e i) = src (e (i + 1))) ∧ src (e C.card) = src (e 0)

/-- An incoming moving edge always has a successor among the remaining IDs. -/
theorem balanced_has_successor (h : balanced src dst S) (e : S) :
    ∃ f : S, src f = dst e := by
  have hpos : 0 < (S.filter fun i => dst i = dst e).card :=
    card_pos.mpr ⟨e, mem_filter.mpr ⟨e.property, rfl⟩⟩
  rw [← h (dst e)] at hpos
  obtain ⟨f, hf⟩ := card_pos.mp hpos
  exact ⟨⟨f, (mem_filter.mp hf).1⟩, (mem_filter.mp hf).2⟩

private theorem first_repeat (v : ℕ → Fin P) :
    ∃ i j : ℕ, i < j ∧ j ≤ P ∧ v j = v i ∧ Set.InjOn v ↑(range j) := by
  obtain ⟨x, y, hne, heq⟩ := Fintype.exists_ne_map_eq_of_card_lt
    (fun n : Fin (P + 1) => v n) (by simp)
  let repeated (j : ℕ) := ∃ i ∈ range j, v j = v i
  have witness : ∃ j, repeated j ∧ j ≤ P := by
    rcases lt_or_gt_of_ne hne with h | h
    · exact ⟨y, ⟨x, mem_range.mpr h, heq.symm⟩, Nat.le_of_lt_succ y.isLt⟩
    · exact ⟨x, ⟨y, mem_range.mpr h, heq⟩, Nat.le_of_lt_succ x.isLt⟩
  obtain ⟨⟨i, hi, hvi⟩, hj⟩ := Nat.find_spec witness
  refine ⟨i, Nat.find witness, mem_range.mp hi, hj, hvi, ?_⟩
  intro a ha b hb hab
  have ha' := mem_range.mp ha
  have hb' := mem_range.mp hb
  rcases lt_trichotomy a b with h | h | h
  · exact (Nat.find_min witness hb' ⟨⟨a, mem_range.mpr h, hab.symm⟩, hb'.le.trans hj⟩).elim
  · exact h
  · exact (Nat.find_min witness ha' ⟨⟨b, mem_range.mpr h, hab⟩, ha'.le.trans hj⟩).elim

/-- Follow successors until the first repeated participant. The intervening
segment is a simple cycle, and a moving edge rules out length one. -/
theorem balanced_delta_cycle_exists (h : balanced src dst S)
    (hm : ∀ e ∈ S, src e ≠ dst e) (hne : S.Nonempty) :
    ∃ C ⊆ S, simpleCycle src dst C := by
  obtain ⟨z, hz⟩ := hne
  choose next hn using balanced_has_successor h
  let walk (i : ℕ) := next^[i] (⟨z, hz⟩ : S)
  obtain ⟨i, j, hij, hj, hv, hinj⟩ := first_repeat fun k => src (walk k)
  let e (k : ℕ) : Fin E := walk (i + k)
  have step (k : ℕ) : dst (e k) = src (e (k + 1)) := by
    dsimp [e, walk]
    rw [← Nat.add_assoc, Function.iterate_succ_apply']
    exact (hn _).symm
  have close : src (e (j - i)) = src (e 0) := by
    simpa only [e, Nat.add_sub_of_le hij.le, Nat.add_zero] using hv
  have len : 2 ≤ j - i := by
    by_contra! hl
    rw [show j - i = 1 by omega] at close
    exact hm (e 0) (walk _).property ((step 0).trans close).symm
  have inj : Set.InjOn (fun k => src (e k)) ↑(range (j - i)) := by
    intro a ha b hb hab
    have ha' := mem_range.mp ha
    have hb' := mem_range.mp hb
    exact Nat.add_left_cancel (hinj (x₁ := i + a) (mem_range.mpr (by omega : i + a < j))
      (mem_range.mpr (by omega : i + b < j)) hab)
  have edgeInj : Set.InjOn e ↑(range (j - i)) :=
    fun _ ha _ hb he => inj ha hb (congrArg src he)
  refine ⟨(range (j - i)).image e, image_subset_iff.mpr fun k _ => (walk _).property, ?_⟩
  unfold simpleCycle
  rw [card_image_of_injOn edgeInj, card_range]
  exact ⟨len, by omega, e, rfl, inj, fun k _ => step k, close⟩

/-- Each simple cycle preserves every participant's expert count. -/
theorem cycle_preserves_quota (hc : simpleCycle src dst C) : balanced src dst C := by
  obtain ⟨_, _, e, he, hinj, hstep, hclose⟩ := hc
  have hi : Set.InjOn e ↑(range C.card) :=
    fun _ ha _ hb h => hinj ha hb (congrArg src h)
  intro p
  rw [card_filter, card_filter, he, sum_image hi, sum_image hi]
  let f (i : ℕ) := if src (e i) = p then 1 else 0
  have hf : f C.card = f 0 := by simp only [f, hclose]
  calc
    _ = ∑ i ∈ range C.card, f (i + 1) := by
      have eq := (sum_range_succ f C.card).symm.trans (sum_range_succ' f C.card)
      rw [hf] at eq
      exact Nat.add_right_cancel eq
    _ = _ := sum_congr rfl fun i hi' => by rw [hstep i (mem_range.mp hi')]

/-- Removing a balanced subset leaves another balanced delta. -/
theorem balanced_remainder (h : balanced src dst S) (hsub : C ⊆ S)
    (hc : balanced src dst C) : balanced src dst (S \ C) := by
  intro p
  have hs := h p
  have ht := hc p
  simp only [card_filter] at hs ht ⊢
  apply Nat.add_right_cancel (m := (C.filter fun e => src e = p).card)
  rw [card_filter, sum_sdiff hsub, ht, sum_sdiff hsub, hs]

/-- Every moving ID belongs to exactly one simple cycle of a balanced delta. -/
theorem balanced_delta_decomposition (h : balanced src dst S)
    (hm : ∀ e ∈ S, src e ≠ dst e) :
    ∃ blocks : Finset (Finset (Fin E)), blocks.biUnion id = S ∧
      (↑blocks : Set (Finset (Fin E))).PairwiseDisjoint id ∧
      ∀ C ∈ blocks, simpleCycle src dst C := by
  induction S using Finset.strongInductionOn with
  | _ S ih =>
    rcases S.eq_empty_or_nonempty with rfl | hn
    · exact ⟨∅, by simp⟩
    obtain ⟨C, sub, cycle⟩ := balanced_delta_cycle_exists h hm hn
    have pos := card_pos.mp (lt_of_lt_of_le (by decide : 0 < 2) cycle.1)
    obtain ⟨blocks, hu, hd, hc⟩ := ih (S \ C) (sdiff_ssubset sub pos)
      (balanced_remainder h sub (cycle_preserves_quota cycle))
      (fun e he => hm e (sdiff_subset he))
    refine ⟨insert C blocks, ?_, ?_, ?_⟩
    · rw [biUnion_insert, hu, id_eq, union_sdiff_of_subset sub]
    · rw [coe_insert, Set.pairwiseDisjoint_insert]
      refine ⟨hd, fun B hB _ => disjoint_left.mpr ?_⟩
      intro e he heB
      have hmem : e ∈ S \ C := hu ▸ mem_biUnion.mpr ⟨B, hB, heB⟩
      exact (mem_sdiff.mp hmem).2 he
    · intro B hB
      rcases mem_insert.mp hB with rfl | hb
      · exact cycle
      · exact hc B hb

/-- Per root the start vertex never gets a scan frame. A cursor strictly
increases on every return to the same source because exhausted frames stay
visited. The trace includes every skipped edge inside the inner loop. -/
theorem cycle_search_visit_bound (root : Fin P) (trace : List (Fin P × Fin E))
    (hroot : ∀ a ∈ trace, a.1 ≠ root)
    (hcursor : trace.Pairwise fun a b => a.1 = b.1 → a.2 < b.2) :
    trace.length ≤ (P - 1) * E := by
  have hn : trace.Nodup := hcursor.imp fun {a b} h he => by
    subst b
    exact (lt_irrefl _) (h rfl)
  have sub : trace.toFinset ⊆ (univ.erase root) ×ˢ univ := by
    intro a ha
    exact mem_product.mpr ⟨mem_erase.mpr ⟨hroot a (List.mem_toFinset.mp ha), mem_univ _⟩,
      mem_univ _⟩
  simpa [List.toFinset_card_of_nodup hn, card_erase_of_mem] using card_le_card sub

end Cycles

section Waves

variable {k n : ℕ} [NeZero k]

/-- Time occupied on a physical participant or link by the wave. -/
def laneTime (lanes : Fin k → Finset (Fin n)) (cost : Fin k → ℝ) (p : Fin n) : ℝ :=
  ∑ i, if p ∈ lanes i then cost i else 0

/-- Conflict-free cycles use disjoint physical resources. With a simultaneous
start and dedicated lanes, the busiest resource runs for the longest cycle. -/
theorem independent_lane_completion [NeZero n] (lanes : Fin k → Finset (Fin n))
    (cost : Fin k → ℝ) (hc : ∀ i, 0 ≤ cost i) (hn : ∀ i, (lanes i).Nonempty)
    (hd : ∀ i j, i ≠ j → Disjoint (lanes i) (lanes j)) :
    peak (laneTime lanes cost) = peak cost := by
  have single (p : Fin n) (i : Fin k) (hp : p ∈ lanes i) : laneTime lanes cost p = cost i := by
    unfold laneTime
    rw [sum_eq_single_of_mem i (mem_univ _), ite_eq_left hp]
    intro j _ hji
    exact ite_eq_right fun h => disjoint_left.mp (hd j i hji) h hp
  apply le_antisymm
  · apply sup'_le
    intro p _
    by_cases h : ∃ i, p ∈ lanes i
    · obtain ⟨i, hi⟩ := h
      rw [single p i hi]
      exact le_peak _ _
    · push Not at h
      have hz : laneTime lanes cost p = 0 := sum_eq_zero fun i _ => ite_eq_right (h i)
      rw [hz]
      exact (hc 0).trans (le_peak _ _)
  · apply sup'_le
    intro i _
    obtain ⟨p, hp⟩ := hn i
    rw [← single p i hp]
    exact le_peak _ _

/-- Serial transfer pricing lies between the independent wave duration and
k times that duration, including zero-cost cycles. -/
theorem parallel_wave_transfer_vs_serial_sum (cost : Fin k → ℝ) (hc : ∀ i, 0 ≤ cost i) :
    peak cost ≤ ∑ i, cost i ∧ (∑ i, cost i) ≤ k * peak cost := by
  constructor
  · exact sup'_le _ _ fun i hi => single_le_sum (fun j _ => hc j) hi
  · calc
      _ ≤ ∑ _ : Fin k, peak cost := sum_le_sum fun i _ => le_peak _ i
      _ = _ := by simp

/-- Equal positive cycle prices attain the full factor k. -/
theorem equal_wave_overpricing {c : ℝ} (hc : 0 < c) :
    (∑ _ : Fin k, c) / peak (fun _ : Fin k => c) = k := by
  have h : peak (fun _ : Fin k => c) = c :=
    le_antisymm (sup'_le _ _ fun _ _ => le_rfl) (le_peak (fun _ : Fin k => c) 0)
  rw [h]
  simp [hc.ne']

/-- If a second cycle costs time, some projected gain clears a parallel
price plus interference but fails the serial gate with the same interference. -/
theorem serial_false_rejection (cost : Fin k → ℝ) (hc : ∀ i, 0 < cost i)
    (hk : 1 < k) (interference : ℝ) :
    ∃ gain : ℝ, peak cost + interference < gain ∧ ¬ (∑ i, cost i) + interference < gain := by
  obtain ⟨i, _, hi⟩ := exists_mem_eq_sup' univ_nonempty cost
  have hn : (univ.erase i).Nonempty := by
    rw [← card_pos, card_erase_of_mem (mem_univ _), card_univ, Fintype.card_fin]
    omega
  have hpos := sum_pos (s := univ.erase i) (fun j _ => hc j) hn
  refine ⟨(∑ j, cost j) + interference, ?_, lt_irrefl _⟩
  rw [peak, hi, ← sum_erase_add univ cost (mem_univ i)]
  linarith

end Waves

section Phases

/-- Weighted decode, prefill and grouped-verifier service for one request. -/
def requestTime (w T : Fin 3 → ℝ) : ℝ := ∑ i, w i * T i

/-- The phase gate compares every phase independently. -/
def phasesDoNotRegress (before after : Fin 3 → ℝ) : Prop := ∀ i, after i ≤ before i

/-- For any positive weights and any proposed ratio, a one-unit prefill
regression can veto an even larger weighted speedup with unchanged verifier. -/
theorem pareto_blocks_arbitrary_gain (w : Fin 3 → ℝ) (hw : ∀ i, 0 < w i)
    (R : ℝ) (hR : 0 < R) :
    ∃ before after : Fin 3 → ℝ, (∀ i, 0 < before i ∧ 0 < after i) ∧
      after 1 = before 1 + 1 ∧ after 2 = before 2 ∧ after 0 < before 0 ∧
      ¬ phasesDoNotRegress before after ∧ R * requestTime w after < requestTime w before := by
  let T : Fin 3 → ℝ := ![1, 2, 1]
  have hT (i : Fin 3) : 0 < T i := by fin_cases i <;> norm_num [T]
  have ht : 0 < requestTime w T :=
    sum_pos (fun i _ => mul_pos (hw i) (hT i)) univ_nonempty
  let x := R * requestTime w T / w 0
  have hx : 0 < x := div_pos (mul_pos hR ht) (hw 0)
  refine ⟨![1 + x, 1, 1], T, ?_, by norm_num [T], rfl, ?_, ?_, ?_⟩
  · intro i
    refine ⟨?_, hT i⟩
    fin_cases i <;> simp
    positivity
  · simpa [T] using hx
  · intro h
    have bad := h 1
    norm_num [T] at bad
  · have he : w 0 * x = R * requestTime w T := mul_div_cancel₀ _ (hw 0).ne'
    rw [← he]
    simp [requestTime, Fin.sum_univ_succ]
    linarith [hw 0, hw 1, hw 2]

/-- Paying for the move still leaves strict savings. The component caps
also bound the worst positive drift and the new peak over phases. -/
theorem bounded_regression_admission_sound (w before after ε : Fin 3 → ℝ) (move : ℝ)
    (hgain : move < requestTime w before - requestTime w after)
    (hcap : ∀ i, after i - before i ≤ ε i) (he : ∀ i, 0 ≤ ε i) :
    requestTime w after + move < requestTime w before ∧
    peak (fun i => max 0 (after i - before i)) ≤ peak ε ∧
    peak after ≤ peak before + peak ε := by
  refine ⟨by linarith, sup'_le _ _ (fun i _ => (max_le (he i) (hcap i)).trans
    (le_peak ε i)), ?_⟩
  apply sup'_le
  intro i _
  linarith [hcap i, le_peak before i, le_peak ε i]

end Phases

end

end MLResearch.OverlayMakespanEquilibriumAndMultiStragglerCycles
