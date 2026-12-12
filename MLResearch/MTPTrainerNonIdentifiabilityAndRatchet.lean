/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import MLResearch.MTPSurvivalInterval

/-!
# Censoring, survival proposals and moving verifier frontiers

One exposure distribution, one verified window and a whole orbit answer different
questions. All costs below are integer microseconds from the original TP4 profile.
The exceptional pair 7 and 8 matters both for identification and for proposal order.
-/

namespace MLResearch.MTPTrainerNonIdentifiabilityAndRatchet

open Finset MTPSurvivalInterval

/-- Original greedy TP4 costs, with zero for an unavailable depth. -/
def rocmGreedyCost (d : ℕ) : ℕ :=
  [0, 33853, 38657, 44485, 50678, 54652, 59379, 64089, 72849, 76018,
    81652, 85536, 90843, 95966, 101074, 104359][d]?.getD 0

/-- Original stochastic TP4 costs, with zero for an unavailable depth. -/
def rocmStochasticCost (d : ℕ) : ℕ :=
  [0, 34022, 38758, 44734, 50902, 54971, 59622, 64427, 73224, 76427,
    82064, 86158, 91538, 96474, 101630, 104715][d]?.getD 0

/-- Either frozen cost law in MTPDepthCostProfile.h at ff587b6073. -/
def Profile (C : ℕ → ℕ) : Prop := C = rocmGreedyCost ∨ C = rocmStochasticCost

variable {C : ℕ → ℕ} {d k D t : ℕ}

private theorem prices (h : Profile C) :
    ∀ i j : Fin 16, 0 < i.val → i.val < j.val →
      0 < C i ∧ C i < C j ∧
      (j.val ≠ 8 → (3 + i.val) * C j < (3 + j.val) * C i) ∧
      (if i.val = 7 ∧ j.val = 8 then (j.val+1) * C i < (i.val+1) * C j
       else (i.val+1) * C j < (j.val+1) * C i) := by
  rcases h with rfl | rfl <;> decide +kernel

/-- Both measured laws are positive and strictly increasing on the entire action set. -/
theorem rocm_costs_strict (h : Profile C) (hd : 0 < d) (hdk : d < k) (hk : k ≤ 15) :
    0 < C d ∧ C d < C k :=
  let hp := prices h ⟨d, by omega⟩ ⟨k, by omega⟩ hd hdk
  ⟨hp.1, hp.2.1⟩

private theorem price_pos (h : Profile C) (hd : 0 < d) (hu : d ≤ 15) : 0 < C d := by
  by_cases ht : d = 15
  · subst d
    rcases h with rfl | rfl <;> decide
  exact (rocm_costs_strict h hd (show d < 15 by omega) le_rfl).1

private theorem third_order (h : Profile C) (hd : 0 < d) (hdk : d < k) (hk : k ≤ 15)
    (hne : k ≠ 8) :
    (3 + d) * C k < (3 + k) * C d := by
  exact (prices h ⟨d, by omega⟩ ⟨k, by omega⟩ hd hdk).2.2.1 hne

/-- Full acceptance reverses the ordinary increasing rate order at exactly one pair. -/
theorem full_rate_order (h : Profile C) (hd : 0 < d) (hdk : d < k) (hk : k ≤ 15) :
    if d = 7 ∧ k = 8 then (k+1) * C d < (d+1) * C k
    else (d+1) * C k < (k+1) * C d := by
  exact (prices h ⟨d, by omega⟩ ⟨k, by omega⟩ hd hdk).2.2.2

noncomputable section

/-- Tail probabilities on lengths zero through D. -/
def Survival (S : Fin (D+1) → ℝ) : Prop :=
  S 0 = 1 ∧ Antitone S ∧ ∀ i, 0 ≤ S i

/-- Expected verified progress, with the tail extended by zero past D. -/
def E (S : Fin (D+1) → ℝ) (d : ℕ) : ℝ :=
  1 + ∑ i ∈ range d, if hi : i < D then S ⟨i+1, by omega⟩ else 0

/-- Verified progress per microsecond at a fixed positive depth. -/
def rate (S : Fin (D+1) → ℝ) (C : ℕ → ℕ) (d : ℕ) : ℝ := E S d / C d

/-- Observable expected accepted fraction of the attempted drafts. -/
def alphaBar (S : Fin (D+1) → ℝ) (d : ℕ) : ℝ := (E S d - 1) / d

/-- Mass p at t and the rest at zero, for t in the depth range. -/
def cliff (D t : ℕ) (p : ℝ) (i : Fin (D+1)) : ℝ :=
  if i.val = 0 then 1 else if i.val ≤ t then p else 0

/-- The specified depth beats every other positive depth up to D. -/
def UniqueBest (S : Fin (D+1) → ℝ) (C : ℕ → ℕ) (t : ℕ) : Prop :=
  t ∈ Icc 1 D ∧ ∀ j ∈ Icc 1 D, j ≠ t → rate S C j < rate S C t

variable {p : ℝ}

/-- The two-atom construction has nonnegative decreasing survival probabilities. -/
theorem cliff_survival (D t : ℕ) (hp : 0 ≤ p) (hu : p ≤ 1) :
    Survival (cliff D t p) := by
  refine ⟨by simp [cliff], ?_, ?_⟩
  · intro i j hij
    change i.val ≤ j.val at hij
    unfold cliff
    split_ifs <;> first | omega | linarith
  · intro i
    unfold cliff
    split_ifs <;> linarith

/-- Each surviving run contributes the smaller of the cliff and the observation depth. -/
theorem cliff_progress (p : ℝ) (t : ℕ) (hd : d ≤ D) :
    E (cliff D t p) d = 1 + (min d t : ℕ) * p := by
  unfold E
  induction d with
  | zero => simp
  | succ d ih =>
    rw [sum_range_succ, ← add_assoc, ih (by omega), dite_eq_left (by omega)]
    by_cases ht : d < t
    · simp [cliff, Nat.succ_le_iff.mpr ht, min_eq_left ht.le]
      ring
    · simp [cliff, ht,
        min_eq_right (show t ≤ d by omega), min_eq_right (show t ≤ d+1 by omega)]

/-- A sufficient price condition for a cliff to peak at t for every p at least one third. -/
def Economical (C : ℕ → ℕ) (D t : ℕ) : Prop :=
  (∀ j ∈ Icc 1 D, 0 < C j) ∧ StrictMonoOn C (Icc 1 D) ∧
    ∀ j, 0 < j → j < t → (3 + j) * C t < (3 + t) * C j

private theorem economical_rocm (h : Profile C) (ht : t ≤ 15) (hne : t ≠ 8) :
    Economical C 15 t := by
  refine ⟨fun j hj => price_pos h (mem_Icc.mp hj).1 (mem_Icc.mp hj).2, ?_, ?_⟩
  · intro i hi j hj hij
    exact (rocm_costs_strict h (mem_Icc.mp hi).1 hij (mem_Icc.mp hj).2).2
  · intro i hi hit
    exact third_order h hi hit ht hne

/-- A sharp cutoff wins uniquely under the explicit price condition. -/
theorem cliff_unique (hc : Economical C D t) (ht : t ∈ Icc 1 D) (hp : 1/3 ≤ p) :
    UniqueBest (cliff D t p) C t := by
  refine ⟨ht, ?_⟩
  intro j hj hne
  have hct : (0 : ℝ) < C t := by exact_mod_cast hc.1 t ht
  have hcj : (0 : ℝ) < C j := by exact_mod_cast hc.1 j hj
  rw [rate, rate, cliff_progress p t (mem_Icc.mp hj).2, cliff_progress p t (mem_Icc.mp ht).2,
    min_self, div_lt_div_iff₀ hcj hct]
  rcases lt_or_gt_of_ne hne with h | h
  · rw [min_eq_left h.le]
    have u : (3 + (j : ℝ)) * C t < (3 + (t : ℝ)) * C j := by
      exact_mod_cast hc.2.2 j (mem_Icc.mp hj).1 h
    have v : (C j : ℝ) < C t := by exact_mod_cast hc.2.1 hj ht h
    have w : 0 < (t : ℝ) * C j - j * C t := by linarith
    linarith [mul_nonneg (sub_nonneg.mpr hp) w.le]
  · rw [min_eq_right h.le]
    have v : (C t : ℝ) < C j := by exact_mod_cast hc.2.1 ht hj h
    have : 0 < p := by linarith
    exact mul_lt_mul_of_pos_left v (by positivity)

/-- For a linear price with fixed overhead four, any desired optimum can hide
behind exactly the same first survival, for arbitrary finite depth caps. -/
theorem depth_one_total (ht : t ∈ Icc 1 D) (hp : 1/3 ≤ p) (hu : p ≤ 1) :
    Survival (cliff D t p) ∧ alphaBar (cliff D t p) 1 = p ∧
    UniqueBest (cliff D t p) (fun j => 4 + j) t := by
  obtain ⟨hl, hr⟩ := mem_Icc.mp ht
  refine ⟨cliff_survival _ _ (by linarith) hu, ?_, cliff_unique ?_ ht hp⟩
  · rw [alphaBar, cliff_progress _ _ (by omega), min_eq_left hl]
    simp
  · refine ⟨fun j _ => Nat.add_pos_left (by decide : 0 < 4) j, fun _ _ _ _ h => by simpa using h, ?_⟩
    intro j _ hj
    nlinarith

/-- At a common first survival p, every economically priced cutoff is possible. -/
theorem depth_one_ambiguity (h : Profile C) (ht : t ∈ Icc 1 15) (hne : t ≠ 8)
    (hp : 1/3 ≤ p) (hu : p ≤ 1) :
    Survival (cliff 15 t p) ∧ cliff 15 t p 1 = p ∧ alphaBar (cliff 15 t p) 1 = p ∧
    UniqueBest (cliff 15 t p) C t := by
  obtain ⟨hl, hr⟩ := mem_Icc.mp ht
  refine ⟨cliff_survival _ _ (by linarith) hu, ?_, ?_,
    cliff_unique (economical_rocm h hr hne) ht hp⟩
  · change (if 1 = 0 then (1 : ℝ) else if 1 ≤ t then p else 0) = p
    simp [hl]
  · rw [alphaBar, cliff_progress _ _ (by decide), min_eq_left hl]
    simp

/-- Even the maximal eighth tail probability cannot pay for the 7 to 8 cost jump. -/
theorem depth_eight_dominated (h : Profile C) {S : Fin 16 → ℝ} (hs : Survival S) :
    rate S C 8 < rate S C 7 := by
  have h₇ : (0 : ℝ) < C 7 := by exact_mod_cast price_pos h (by decide) (by decide)
  have h₈ : (0 : ℝ) < C 8 := by exact_mod_cast price_pos h (by decide) (by decide)
  have hx : (9 : ℝ) * C 7 < 8 * C 8 := by
    have hx' : 9 * C 7 < 8 * C 8 := by rcases h with rfl | rfl <;> decide
    exact_mod_cast hx'
  have hsum : 7 * S 8 ≤ E S 7 - 1 := by
    rw [E, add_sub_cancel_left]
    have he : 7 * S 8 = ∑ _i ∈ range 7, S 8 := by simp
    rw [he]
    apply sum_le_sum
    intro i hi
    have hi' := mem_range.mp hi
    rw [dite_eq_left (by omega)]
    exact hs.2.1 (show (⟨i+1, by omega⟩ : Fin 16) ≤ 8 from
      Fin.mk_le_mk.mpr (show i+1 ≤ 8 by omega))
  have hu : S 8 ≤ 1 := hs.1 ▸ hs.2.1 (show (0 : Fin 16) ≤ 8 by decide)
  have hpos : 0 < E S 7 := by linarith [hs.2.2 8]
  have hstep : E S 8 = E S 7 + S 8 := by
    unfold E
    rw [sum_range_succ, ← add_assoc]
    rfl
  rw [rate, rate, div_lt_div_iff₀ h₈ h₇, hstep]
  linarith [mul_lt_mul_of_pos_left hx hpos,
    mul_le_mul_of_nonneg_right (show 8 * S 8 ≤ E S 7 by linarith) h₇.le]

/-- Compare the all-or-zero law with a deterministic stop at floor(d/2). This
construction works at arbitrary observation depths under the two price tests. -/
theorem scalar_collision (hd : 2 ≤ d) (hu : d ≤ D)
    (hc : Economical C D D) (hm : Economical C D (d / 2)) :
    let B := cliff D D ((↑(d / 2 : ℕ) : ℝ) / d)
    let T := cliff D (d / 2) 1
    Survival B ∧ Survival T ∧ alphaBar B d = alphaBar T d ∧
      UniqueBest B C D ∧ UniqueBest T C (d / 2) ∧ d / 2 ≠ D := by
  have hd' : (0 : ℝ) < d := by exact_mod_cast (show 0 < d by omega)
  have h₁ : (1 : ℝ)/3 ≤ (↑(d / 2 : ℕ) : ℝ) / d := by
    rw [div_le_div_iff₀ (by norm_num) hd', one_mul]
    exact_mod_cast (show d ≤ d / 2 * 3 by omega)
  have h₂ : (↑(d / 2 : ℕ) : ℝ) / d ≤ 1 := by
    rw [div_le_iff₀ hd', one_mul]
    exact_mod_cast Nat.div_le_self d 2
  refine ⟨cliff_survival _ _ (by linarith) h₂, cliff_survival _ _ zero_le_one le_rfl, ?_,
    cliff_unique hc (mem_Icc.mpr (by omega)) h₁,
    cliff_unique hm (mem_Icc.mpr (by omega)) (by norm_num), by omega⟩
  rw [alphaBar, alphaBar, cliff_progress _ _ hu, cliff_progress _ _ hu,
    min_eq_left hu, min_eq_right (Nat.div_le_self d 2), mul_div_cancel₀ _ hd'.ne', mul_one]

/-- At each measured observation depth from 2 to 15 the exact optima are disjoint. -/
theorem rocm_collision (h : Profile C) (hd : 2 ≤ d) (hu : d ≤ 15) :
    let B := cliff 15 15 ((↑(d / 2 : ℕ) : ℝ) / d)
    let T := cliff 15 (d / 2) 1
    Survival B ∧ Survival T ∧ alphaBar B d = alphaBar T d ∧
      UniqueBest B C 15 ∧ UniqueBest T C (d / 2) ∧ d / 2 ≠ 15 :=
  scalar_collision hd hu (economical_rocm h le_rfl (by decide))
    (economical_rocm h (by omega) (by omega))

/-- Gap from the winning action to each competing action. -/
def Margin (f : ℕ → ℝ) (D a : ℕ) (δ : ℝ) : Prop :=
  0 < δ ∧ ∀ j ∈ Icc 1 D, j ≠ a → δ ≤ f a - f j

/-- A unique optimum on finite positive depths has a strictly positive margin. -/
theorem best_has_margin {S : Fin (D+1) → ℝ} (h : UniqueBest S C t) :
    ∃ δ, Margin (rate S C) D t δ := by
  by_cases hn : ((Icc 1 D).erase t).Nonempty
  · obtain ⟨j, hj, hmin⟩ := exists_min_image _ (fun i => rate S C t - rate S C i) hn
    obtain ⟨hne, hm⟩ := mem_erase.mp hj
    exact ⟨_, sub_pos.mpr (h.2 j hm hne), fun i hi he => hmin i (mem_erase.mpr ⟨he, hi⟩)⟩
  exact ⟨1, zero_lt_one, fun i hi he => (hn ⟨i, mem_erase.mpr ⟨he, hi⟩⟩).elim⟩

/-- Single-prompt throughput regret of a randomized scalar-only decision rule. -/
def regret (π : ℝ → ℕ → ℝ) (S : Fin (D+1) → ℝ) (C : ℕ → ℕ) (d a : ℕ) : ℝ :=
  ∑ j ∈ Icc 1 D, π (alphaBar S d) j * (rate S C a - rate S C j)

/-- Any common action distribution, including a point mass, pays half the
smaller margin or more on an equal mixture of the two indistinguishable laws. -/
theorem bayes_regret_floor {S T : Fin (D+1) → ℝ} {a b : ℕ} {δ ε : ℝ}
    (π : ℝ → ℕ → ℝ) (hn : ∀ x j, 0 ≤ π x j) (hu : ∀ x, ∑ j ∈ Icc 1 D, π x j = 1)
    (he : alphaBar S d = alphaBar T d) (hab : a ≠ b)
    (hs : Margin (rate S C) D a δ) (ht : Margin (rate T C) D b ε) :
    0 < min δ ε / 2 ∧ min δ ε / 2 ≤ (regret π S C d a + regret π T C d b) / 2 := by
  refine ⟨half_pos (lt_min hs.1 ht.1), div_le_div_of_nonneg_right ?_ (by norm_num)⟩
  rw [regret, regret, he, ← sum_add_distrib]
  calc
    min δ ε = ∑ j ∈ Icc 1 D, π (alphaBar T d) j * min δ ε := by
      rw [← sum_mul, hu, one_mul]
    _ ≤ _ := by
      apply sum_le_sum
      intro j hj
      rw [← mul_add]
      apply mul_le_mul_of_nonneg_left _ (hn _ _)
      by_cases ha : j = a
      · subst j
        rw [sub_self, zero_add]
        exact (min_le_right _ _).trans (ht.2 _ hj hab)
      have he' : 0 ≤ rate T C b - rate T C j := by
        by_cases hb : j = b
        · rw [hb, sub_self]
        exact ht.1.le.trans (ht.2 _ hj hb)
      exact (min_le_left _ _).trans ((hs.2 j hj ha).trans (le_add_of_nonneg_right he'))

/-- Every measured observation depth has a positive floor independent of
the policy, even when the policy can randomize over all fifteen targets. -/
theorem rocm_regret (hc : Profile C) (hd : d ∈ Icc 1 15) :
    ∃ (S T : Fin 16 → ℝ) (a b : ℕ) (γ : ℝ), Survival S ∧ Survival T ∧
      alphaBar S d = alphaBar T d ∧ UniqueBest S C a ∧ UniqueBest T C b ∧
      a ≠ b ∧ 0 < γ ∧ ∀ π : ℝ → ℕ → ℝ, (∀ x j, 0 ≤ π x j) →
        (∀ x, ∑ j ∈ Icc 1 15, π x j = 1) →
        γ ≤ (regret π S C d a + regret π T C d b) / 2 := by
  have ex : ∃ (S T : Fin 16 → ℝ) (a b : ℕ), Survival S ∧ Survival T ∧
      alphaBar S d = alphaBar T d ∧ UniqueBest S C a ∧ UniqueBest T C b ∧ a ≠ b := by
    obtain ⟨hl, hu⟩ := mem_Icc.mp hd
    by_cases he : d = 1
    · subst d
      obtain ⟨hs, _, ha, h₁⟩ := depth_one_ambiguity (p := 123/133) hc
        (show 15 ∈ Icc 1 15 by decide) (by decide) (by norm_num) (by norm_num)
      obtain ⟨ht, _, hb, h₂⟩ := depth_one_ambiguity (p := 123/133) hc
        (show 1 ∈ Icc 1 15 by decide) (by decide) (by norm_num) (by norm_num)
      exact ⟨_, _, _, _, hs, ht, ha.trans hb.symm, h₁, h₂, by decide⟩
    obtain ⟨hs, ht, heq, h₁, h₂, hne⟩ := rocm_collision hc (by omega : 2 ≤ d) hu
    exact ⟨_, _, _, _, hs, ht, heq, h₁, h₂, Ne.symm hne⟩
  obtain ⟨S, T, a, b, hs, ht, he, ha, hb, hn⟩ := ex
  obtain ⟨δ, hδ⟩ := best_has_margin ha
  obtain ⟨ε, hε⟩ := best_has_margin hb
  exact ⟨S, T, a, b, min δ ε / 2, hs, ht, he, ha, hb, hn,
    half_pos (lt_min hδ.1 hε.1), fun π h hu => (bayes_regret_floor π h hu he hn hδ hε).2⟩

/-- Ordered inclusive ppm predicates for stochastic depth one with promotion support. -/
def generatedTarget (a : ℕ) : ℕ :=
  if a < 783216 ∨ 1000000 < a then 0
  else if a ≤ 928315 then 5 else if a ≤ 943008 then 4 else if a ≤ 977099 then 7 else 5

/-- The first match owns shared endpoints. The resulting targets reverse direction twice. -/
theorem generated_reversals :
    [783216, 928315, 928316, 943008, 943009, 977099, 977100, 1000000].map generatedTarget =
      [5, 5, 4, 4, 7, 7, 5, 5] ∧ ¬ Monotone generatedTarget ∧ ¬ Antitone generatedTarget := by
  refine ⟨by decide, ?_, ?_⟩
  · intro h
    exact (by decide : ¬ generatedTarget 928315 ≤ generatedTarget 928316) (h (by decide))
  · intro h
    exact (by decide : ¬ generatedTarget 943009 ≤ generatedTarget 943008) (h (by decide))

end


section Selector

/-- Minimum compatible accepted sum, including the packed interior remainder. -/
def lowerBound (e : Evidence) (k : ℕ) : ℕ := (acceptedInterval e k).1

/-- Maximum compatible accepted sum, including the censored full runs. -/
def upperBound (e : Evidence) (k : ℕ) : ℕ := (acceptedInterval e k).2

/-- Same-exposure integer comparison after validation. Upper ties are dominated. -/
def classifyScore (e : Evidence) (k : ℕ) (C : ℕ → ℕ) : ScoreClass :=
  scoreClass e k (C e.d) (C k)

/-- Lexicographic order by distance, borrowed cost, then smaller depth. -/
def preferTie (d k ck j cj : ℕ) : Bool :=
  decide ((k-d+(d-k)) < (j-d+(d-j)) ∨
    ((k-d+(d-k)) = (j-d+(d-j)) ∧ (ck < cj ∨ (ck = cj ∧ k < j))))

/-- Both integer bounds enclose the actual clipped sum for every latent list,
including all possible continuations of observations censored at d. -/
theorem interval_sound {e : Evidence} (hd : 0 < e.d) (hk : 0 < k) (xs : List ℕ)
    (hs : Summarizes e (xs.map (min e.d))) :
    lowerBound e k ≤ (xs.map (min k)).sum ∧ (xs.map (min k)).sum ≤ upperBound e k ∧
    (e.d < k → lowerBound e k = e.A ∧ upperBound e k = e.A + (k - e.d) * e.F) := by
  have hv := (counts_iff_realizable e hd).mpr ⟨_, hs⟩
  have ha : Attainable e k (xs.map (min k)).sum := ⟨_, ⟨xs, hs, rfl⟩, rfl⟩
  have h := acceptedInterval_exact hd hv hk
  exact ⟨h.1.2 ha, h.2.2 ha, fun he => by simp [lowerBound, upperBound, acceptedInterval, he]⟩

/-- With increasing costs the optimistic branch is the only possible upward win. -/
theorem upward_support_impossible {e : Evidence} (hr : 0 < e.R) (hk : e.d < k)
    (hc : C e.d < C k) :
    lowerBound e k = e.A ∧ (e.R + lowerBound e k) * C e.d < (e.R + e.A) * C k ∧
    classifyScore e k C ≠ .Supported := by
  have hl : lowerBound e k = e.A := by simp [lowerBound, acceptedInterval, hk]
  have hw := Nat.mul_lt_mul_of_pos_left hc (show 0 < e.R + e.A by omega)
  refine ⟨hl, by rwa [hl], ?_⟩
  unfold classifyScore scoreClass
  rw [ite_eq_right (by omega : k ≠ e.d)]
  have hp : (progressInterval e k).1 = e.R + e.A := congrArg (e.R + ·) hl
  rw [hp, ite_eq_right (not_lt.mpr hw.le)]
  split <;> decide

/-- The cheaper lower candidate wins every symmetric distance tie, including distance one. -/
theorem downward_tie {m lo hi : ℕ} (hm : 0 < m) (hd : m < d) (hc : lo < hi) :
    preferTie d (d-m) lo (d+m) hi = true ∧ preferTie d (d+m) hi (d-m) lo = false := by
  simp only [preferTie, decide_eq_true_eq, decide_eq_false_iff_not]
  omega

/-- The putative adjacent unresolved tie cannot occur. Dropping one draft
loses exactly one per full run, hence only support or domination is possible. -/
theorem adjacent_decided {e : Evidence} (hd : 1 < e.d) (hv : ValidCounts e) (C : ℕ → ℕ) :
    lowerBound e (e.d-1) = e.A-e.F ∧ upperBound e (e.d-1) = e.A-e.F ∧
      classifyScore e (e.d-1) C ≠ .Unresolved := by
  have ha := acceptedInterval_exact (show 0 < e.d by omega) hv (show 0 < e.d-1 by omega)
  have hb := adjacent_endpoints (show 0 < e.d by omega) hv
  have hl := ha.1.unique hb.1
  have hu := ha.2.unique hb.2
  refine ⟨hl, hu, ?_⟩
  simp only [classifyScore, scoreClass, progressInterval, hu, hl]
  split_ifs <;> first | decide | omega

/-- Sufficient and exact ranking certificate for the unresolved branch without a veto. -/
def UnresolvedWinner (e : Evidence) (C : ℕ → ℕ) (D t : ℕ) : Prop :=
  0 < t ∧ t ≤ D ∧ classifyScore e t C = .Unresolved ∧
  ∀ j, 0 < j → j ≤ D → classifyScore e j C ≠ .Supported ∧
    (j ≠ t → classifyScore e j C = .Unresolved → preferTie e.d t (C t) j (C j) = true)

/-- At distance two a real tie can sacrifice the strictly higher optimistic
score. The five-run example works under either measured price law. -/
theorem actual_downward_tie (h : Profile C) :
    let e : Evidence := ⟨9, 5, 36, 0, 3⟩
    Summarizes e [1, 8, 9, 9, 9] ∧ classifyScore e 11 C = .Unresolved ∧
      (e.R + upperBound e 7) * C 11 < (e.R + upperBound e 11) * C 7 ∧
      UnresolvedWinner e C 15 7 := by
  let e : Evidence := ⟨9, 5, 36, 0, 3⟩
  have cert : ∀ i : Fin 16, 0 < i.val → classifyScore e i C ≠ .Supported ∧
      (i.val ≠ 7 → classifyScore e i C = .Unresolved →
        preferTie 9 7 (C 7) i (C i) = true) := by
    unfold e
    rcases h with rfl | rfl <;> decide +kernel
  refine ⟨by simp [Summarizes], ?_, ?_, by decide, by decide, ?_,
    fun i hi hu => cert ⟨i, by omega⟩ hi⟩
  all_goals rcases h with rfl | rfl <;> decide

/-- Evidence for a nonempty all-full bank when both depth and exposure are positive. -/
def fullWindow (d r : ℕ) : Evidence := ⟨d, r, d*r, 0, r⟩

private theorem full_progress (d k r : ℕ) (hk : 0 < k) :
    progressInterval (fullWindow d r) k =
      ((min d k + 1)*r, (k+1)*r) := by
  rcases lt_trichotomy d k with h | he | h
  · have heq : d*r + (k-d)*r = k*r := by
      rw [← Nat.add_mul, Nat.add_sub_of_le h.le]
    simp [progressInterval, acceptedInterval, fullWindow, h, min_eq_left h.le, heq,
      Nat.succ_mul, add_comm r]
  · subst k
    simp [progressInterval, acceptedInterval, fullWindow, Nat.succ_mul, add_comm r]
  · by_cases he : d = 2
    · have hk' : k = 1 := by omega
      subst d k
      simp [progressInterval, acceptedInterval, fullWindow, Evidence.n, two_mul]
    · simp [progressInterval, acceptedInterval, fullWindow, h, h.not_gt, he, Evidence.n,
        Evidence.S, packedClip, min_eq_right h.le, Nat.succ_mul, add_comm r]

/-- Complete all-full classification at distinct depths for both cost profiles. -/
theorem full_window_classes (h : Profile C) {r : ℕ} (hr : 0 < r)
    (hd : d ∈ Icc 1 15) (hk : k ∈ Icc 1 15) (hne : k ≠ d) :
    classifyScore (fullWindow d r) k C =
      if d < k then (if d = 7 ∧ k = 8 then .Dominated else .Unresolved)
      else (if d = 8 ∧ k = 7 then .Supported else .Dominated) := by
  obtain ⟨hd₁, hd₂⟩ := mem_Icc.mp hd
  obtain ⟨hk₁, hk₂⟩ := mem_Icc.mp hk
  unfold classifyScore scoreClass
  rw [full_progress _ _ r hk₁]
  simp only [fullWindow, hne, ↓reduceIte, show r + d*r = (d+1)*r by ring,
    Nat.mul_right_comm _ r,
    Nat.mul_le_mul_right_iff hr, Nat.mul_lt_mul_right hr]
  rcases lt_or_gt_of_ne hne with hlt | hlt
  · have hcmp := full_rate_order h hk₁ hlt hd₂
    rw [min_eq_right hlt.le, ite_eq_right hlt.not_gt]
    split at hcmp
    next he => rw [ite_eq_left (show d = 8 ∧ k = 7 by tauto)]
               simp [hcmp, hcmp.not_ge]
    next he => simp [hcmp.le, show ¬(d = 8 ∧ k = 7) by tauto]
  · have hcmp := full_rate_order h hd₁ hlt hk₂
    have hc := (rocm_costs_strict h hd₁ hlt hk₂).2
    rw [min_eq_left hlt.le, ite_eq_left hlt]
    split at hcmp
    next he => rw [ite_eq_left he, ite_eq_left hcmp.le]
    next he => simp [he, hcmp.not_ge, (Nat.mul_le_mul_left (d+1) hc.le).not_gt]

/-- The full-bank proposal at depths below the cap is a single step except
at 7 (jump to 9) and 8 (the only supported target is 7). No failed target is blocked. -/
theorem full_window_proposal (h : Profile C) {r : ℕ} (hr : 0 < r) (hd : 0 < d) (hu : d < 15) :
    if d = 8 then
      ∀ j ∈ Icc 1 15, classifyScore (fullWindow d r) j C = .Supported ↔ j = 7
    else UnresolvedWinner (fullWindow d r) C 15 (if d = 7 then 9 else d+1) := by
  have hm : d ∈ Icc 1 15 := mem_Icc.mpr (by omega)
  have self : classifyScore (fullWindow d r) d C = .Incumbent := by
    simp [classifyScore, scoreClass, fullWindow]
  split
  next he =>
    intro j hj
    by_cases hjd : j = d
    · simp [hjd, self, show d ≠ 7 by omega]
    rw [full_window_classes h hr hm hj hjd]
    split_ifs <;> simp_all
    omega
  next he =>
    let u := if d = 7 then 9 else d+1
    have hud : d < u := by unfold u; split <;> omega
    have hlu : u ≤ 15 := by unfold u; split <;> omega
    have hn : ¬(d = 7 ∧ u = 8) := by unfold u; split <;> omega
    refine ⟨by omega, hlu, ?_, ?_⟩
    · rw [full_window_classes h hr hm (mem_Icc.mpr ⟨by omega, hlu⟩) hud.ne',
        ite_eq_left hud, ite_eq_right hn]
    · intro j hj hj'
      by_cases hjd : j = d
      · simp [hjd, self]
      rw [full_window_classes h hr hm (mem_Icc.mpr ⟨hj, hj'⟩) hjd]
      change _ ∧ (j ≠ u → _ → preferTie d u (C u) j (C j) = true)
      split_ifs <;> simp [preferTie] <;> first | omega | unfold u; split <;> omega

end Selector

section Gate

/-- Runs consumed from a fresh request or from a completed keep through the next keep.
The head is the first confirming bank. The list contains the other confirmations.
The trial starts after the last confirmation and contributes another r runs. -/
def cycleRuns (r : ℕ) (b : ℕ × List ℕ) : ℕ := b.1 + b.2.sum + r

/-- The disjoint consumption and cooldown conditions on an uninterrupted climb.
K is the number of confirmations after the first. Credit counts pending runs already spent. -/
def Cadence (K r w credit : ℕ) (b : ℕ × List ℕ) : Prop :=
  r ≤ b.1 ∧ w ≤ credit + b.1 ∧ b.2.length = K ∧ ∀ n ∈ b.2, r ≤ n

private theorem cycle_bound {K r w c : ℕ} {b : ℕ × List ℕ} (h : Cadence K r w c b) :
    max r (w-c) + K*r + r ≤ cycleRuns r b := by
  have hl : max r (w-c) ≤ b.1 := max_le h.1 (by have := h.2.1; omega)
  have hs : ∀ l : List ℕ, (∀ n ∈ l, r ≤ n) → l.length * r ≤ l.sum := by
    intro l
    induction l with
    | nil => simp
    | cons a l ih =>
      intro ha
      simp only [List.length_cons, List.sum_cons, Nat.succ_mul]
      have := ih (fun n hn => ha n (by simp [hn]))
      have := ha a (by simp)
      omega
  have hb := hs _ h.2.2.2
  rw [h.2.2.1] at hb
  unfold cycleRuns
  omega

/-- Fresh cooldown is already satisfied. Later keeps credit the preceding trial
toward cooldown. Extra holds or resets can only delay this uninterrupted schedule. -/
theorem confirmation_tax {K r w : ℕ} {first : ℕ × List ℕ} {rest : List (ℕ × List ℕ)}
    (hf : Cadence K r w w first) (hr : ∀ b ∈ rest, Cadence K r w r b) :
    r + K*r + r + rest.length * (max r (w-r) + K*r + r) ≤
      cycleRuns r first + (rest.map (cycleRuns r)).sum := by
  apply Nat.add_le_add
  · simpa using cycle_bound hf
  induction rest with
  | nil => simp
  | cons b bs ih =>
    have hb := cycle_bound (hr b (by simp))
    have hi := ih (fun x hx => hr x (by simp [hx]))
    simp only [List.length_cons, Nat.succ_mul, List.map_cons, List.sum_cons]
    omega

noncomputable section

/-- Variance of a linear statistic of window means with covariance matrix M. -/
def noiseVariance {K : ℕ} (M : Fin K → Fin K → ℝ) (weights : Fin K → ℝ) : ℝ :=
  ∑ i, ∑ j, weights i * weights j * M i j

/-- For uncorrelated equal-variance windows and an uncorrelated trial of the
same variance, the reference ratio is K and the comparison ratio is 2K/(K+1). -/
theorem discarded_window_variance (K : ℕ) (hk : 1 < K) (v : ℝ) (hv : 0 < v)
    (M : Fin K → Fin K → ℝ) (hm : ∀ i j, M i j = if i = j then v else 0) :
    let pooled := noiseVariance M (fun _ => 1 / (K : ℝ))
    v = K * pooled ∧ v + v = (2 * K / ((K : ℝ) + 1)) * (v + pooled) ∧
      v + pooled < v + v := by
  have hk' : (1 : ℝ) < K := by exact_mod_cast hk
  have hp : (0 : ℝ) < K := by linarith
  have he : noiseVariance M (fun _ => 1 / (K : ℝ)) = v / K := by
    simp [noiseVariance, hm, mul_ite]
    field_simp
  dsimp only
  rw [he]
  refine ⟨by field_simp, ?_, ?_⟩
  · field_simp
    ring
  · exact add_lt_add_right (div_lt_self hv hk') _

/-- Strict sequential keep with additive rate drift. Equality returns even
when the trial ties the reference exactly. -/
theorem drift_threshold {base trial : ℝ} (hw : trial < base) (δ : ℝ) :
    0 < base - trial ∧ (base < trial + δ ↔ base - trial < δ) ∧
    (trial + δ ≤ base ↔ δ ≤ base - trial) := by
  exact ⟨sub_pos.mpr hw, by constructor <;> intro h <;> linarith,
    by constructor <;> intro h <;> linarith⟩

end

end Gate

section Frontier

variable {P n : ℕ} [NeZero P] [NeZero n]

/-- Deterministic transition at a verifier frontier on a periodic stream. -/
def step (L : Fin P → ℕ) (d : ℕ) (r : Fin P) : Fin P :=
  ⟨(r.val + min (L r) d + 1) % P, Nat.mod_lt _ (NeZero.pos P)⟩

/-- Ordered phases on a closed orbit, with a wrap at the last phase. -/
def Cycle (L : Fin P → ℕ) (d : ℕ) (x : Fin n → Fin P) : Prop :=
  ∀ i, step L d (x i) = x (i + 1)

/-- Accepted prefix total evaluated on the supplied exposure orbit. -/
def acceptedOn (L : Fin P → ℕ) (d : ℕ) (x : Fin n → Fin P) : ℕ :=
  ∑ i, min (L (x i)) d

/-- Uniform stationary mean of accepted drafts on a cycle. -/
noncomputable def meanAccepted (L : Fin P → ℕ) (d : ℕ) (x : Fin n → Fin P) : ℝ :=
  (acceptedOn L d x : ℝ) / n

/-- Rate on the supplied phases. A counterfactual may reuse a different depth's orbit. -/
noncomputable def orbitRate (L : Fin P → ℕ) (C : ℕ → ℕ) (d : ℕ) (x : Fin n → Fin P) : ℝ :=
  (1 + meanAccepted L d x) / C d

omit [NeZero P] [NeZero n] in
/-- Fixed exposures have monotone individual and total accepted prefixes. -/
theorem same_input_monotone (L : Fin P → ℕ) (d : ℕ) (x : Fin n → Fin P) :
    (∀ r, min (L r) d ≤ min (L r) (d+1)) ∧
    acceptedOn L d x ≤ acceptedOn L (d+1) x := by
  have h (r : Fin P) : min (L r) d ≤ min (L r) (d+1) := by omega
  exact ⟨h, sum_le_sum (fun i _ => h (x i))⟩

open Fin.NatCast in
/-- The closed list describes all future visits starting at its zeroth phase. -/
theorem trajectory_on_cycle {L : Fin P → ℕ} {x : Fin n → Fin P} (h : Cycle L d x) (m : ℕ) :
    (step L d)^[m] (x 0) = x (m : Fin n) := by
  induction m with
  | zero => simp
  | succ m ih => rw [Function.iterate_succ_apply', ih, h, Nat.cast_succ]

/-- Uniform cycle occupation is stationary for the induced deterministic Markov kernel.
The identity holds for every real test function, including phase indicators. -/
theorem stationary_cycle {L : Fin P → ℕ} {x : Fin n → Fin P} (h : Cycle L d x)
    (f : Fin P → ℝ) :
    (∑ i, f (step L d (x i))) / (n : ℝ) = (∑ i, f (x i)) / (n : ℝ) := by
  unfold Cycle at h
  simp only [h]
  exact congrArg (· / (n : ℝ)) (Equiv.sum_comp (Equiv.addRight (1 : Fin n)) (fun i => f (x i)))

/-- A period-six horizon with two hard phases after the initial full run. -/
def repetition : Fin 6 → ℕ := ![6, 0, 0, 6, 6, 6]

/-- From phase zero, five stays locked while six visits all six phases in turn. -/
theorem repetition_cycles :
    Cycle repetition 5 (fun _ : Fin 1 => 0) ∧ Cycle repetition 6 id := by
  unfold Cycle
  decide +kernel

/-- The deeper orbit accepts four rather than five per transaction even before pricing. -/
theorem repetition_means :
    meanAccepted repetition 5 (fun _ : Fin 1 => 0) = 5 ∧
    meanAccepted repetition 6 id = 4 ∧
    meanAccepted repetition 6 (fun _ : Fin 1 => 0) = 6 := by
  have h₅ : acceptedOn repetition 5 (fun _ : Fin 1 => 0) = 5 := by decide +kernel
  have h₆ : acceptedOn repetition 6 id = 24 := by decide +kernel
  have hx : acceptedOn repetition 6 (fun _ : Fin 1 => 0) = 6 := by decide +kernel
  norm_num [meanAccepted, h₅, h₆, hx]

/-- Precession lowers throughput even at equal positive transaction costs. -/
theorem precession_collapse (hc : 0 < C 5) (hm : C 5 ≤ C 6) :
    orbitRate repetition C 6 id < orbitRate repetition C 5 (fun _ : Fin 1 => 0) := by
  have hp : (0 : ℝ) < C 5 := by exact_mod_cast hc
  have hq : (C 5 : ℝ) ≤ C 6 := by exact_mod_cast hm
  rw [orbitRate, orbitRate, repetition_means.1, repetition_means.2.1,
    div_lt_div_iff₀ (hp.trans_le hq) hp]
  linarith

/-- A different period-six horizon for the exact truncation experiment. -/
def branching : Fin 6 → ℕ := ![0, 0, 2, 2, 4, 4]

/-- Actual phases at depth four, starting at zero. -/
def fourOrbit : Fin 6 → Fin 6 := ![0, 1, 2, 5, 4, 3]

/-- Actual phases at depth three on the same stream. -/
def threeOrbit : Fin 5 → Fin 6 := ![0, 1, 2, 5, 3]

/-- Each orbit is closed from phase zero and the shallower orbit skips phase four. -/
theorem truncation_cycles :
    Cycle branching 4 fourOrbit ∧ Cycle branching 3 threeOrbit ∧
    fourOrbit 0 = threeOrbit 0 ∧ (∀ i, threeOrbit i ≠ 4) ∧ fourOrbit 4 = 4 := by
  unfold Cycle
  decide +kernel

/-- Under either TP4 price law, exact same-input truncation gains throughput
and actual retraversal at the proposed depth loses throughput. -/
theorem truncation_paradox (hc : Profile C) :
    orbitRate branching C 4 fourOrbit < orbitRate branching C 3 fourOrbit ∧
      orbitRate branching C 3 threeOrbit < orbitRate branching C 4 fourOrbit := by
  have ho : acceptedOn branching 4 fourOrbit = 12 := by decide +kernel
  have hf : acceptedOn branching 3 fourOrbit = 10 := by decide +kernel
  have ha : acceptedOn branching 3 threeOrbit = 7 := by decide +kernel
  rcases hc with rfl | rfl <;>
    norm_num [orbitRate, meanAccepted, ho, hf, ha, rocmGreedyCost, rocmStochasticCost]

end Frontier

end MLResearch.MTPTrainerNonIdentifiabilityAndRatchet
