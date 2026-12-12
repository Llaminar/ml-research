/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Algebra.Order.Archimedean.Real.Basic

/-!
# Asynchronous TieredOverlay pricing and stream order

A token starting before publication uses the old epoch. The interference charge
includes any exposed fence. A scheduling job is one independently publishable
unit, which can itself contain a whole dependent transaction.
-/

namespace MLResearch.RebalancerAsyncWallTimePricingAndLag

noncomputable section

section Pricing

variable {g H T P I : ℝ}

/-- Tokens elapsed at cadence P nanoseconds per token. -/
def continuousLag (T P : ℝ) : ℝ := T / P

/-- Number of token starts strictly before publication, counting from time zero. -/
def lagTokens (T P : ℝ) : ℕ := ⌈continuousLag T P⌉₊

/-- Signed inference savings with indivisible token starts. -/
def trueAsyncValue (g H T P I : ℝ) : ℝ := g * max 0 (H - lagTokens T P) - I

/-- Signed savings under continuous accrual. -/
def trueAsyncValueCont (g H T P I : ℝ) : ℝ := g * max 0 (H - continuousLag T P) - I

/-- Old score before flooring the service projection and clamping negative net gains. -/
def legacyAdditiveValue (g H T I : ℝ) : ℝ := g * H - (T + I)

/-- A token budget covers the copy exactly when its wall budget does. -/
theorem lagTokens_le_iff (hP : 0 < P) (n : ℕ) :
    lagTokens T P ≤ n ↔ T ≤ n * P := by
  rw [lagTokens, Nat.ceil_le, continuousLag, div_le_iff₀ hP]

/-- Below expiry, the difference is the unexposed fraction of transfer time. -/
theorem continuous_distortion (hP : 0 < P) (h : T ≤ H * P) :
    trueAsyncValueCont g H T P I - legacyAdditiveValue g H T I = T * (1 - g / P) := by
  rw [trueAsyncValueCont, continuousLag, legacyAdditiveValue,
    max_eq_right (sub_nonneg.mpr ((div_le_iff₀ hP).mpr h))]
  ring

/-- The exact discrete distortion clips the lost tokens at the payoff horizon. -/
theorem discrete_distortion (g H T P I : ℝ) :
    trueAsyncValue g H T P I - legacyAdditiveValue g H T I =
      T - g * min H (lagTokens T P : ℝ) := by
  unfold trueAsyncValue legacyAdditiveValue
  rcases le_total H (lagTokens T P : ℝ) with h | h
  · rw [min_eq_left h, max_eq_left (sub_nonpos.mpr h)]
    ring
  · rw [min_eq_right h, max_eq_right (sub_nonneg.mpr h)]
    ring

/-- Rounding can remove at most one more token of savings before continuous expiry. -/
theorem discrete_bracket (hg : 0 ≤ g) (hT : 0 ≤ T) (hP : 0 < P) (h : T ≤ H * P) :
    T - g * (T / P + 1) ≤ trueAsyncValue g H T P I - legacyAdditiveValue g H T I ∧
    trueAsyncValue g H T P I - legacyAdditiveValue g H T I ≤ T - g * (T / P) := by
  rw [discrete_distortion]
  have hu : (lagTokens T P : ℝ) < T / P + 1 := Nat.ceil_lt_add_one (div_nonneg hT hP.le)
  exact ⟨sub_le_sub_left (mul_le_mul_of_nonneg_left
    ((min_le_right _ _).trans hu.le) hg) _, sub_le_sub_left (mul_le_mul_of_nonneg_left
      (le_min ((div_le_iff₀ hP).mpr h) (Nat.le_ceil _)) hg) _⟩

/-- Both strict regimes of the continuous comparison, with equality at unit rate. -/
theorem continuous_threshold (hT : 0 < T) (hP : 0 < P) (h : T ≤ H * P) :
    (legacyAdditiveValue g H T I < trueAsyncValueCont g H T P I ↔ g < P) ∧
    (trueAsyncValueCont g H T P I < legacyAdditiveValue g H T I ↔ P < g) := by
  constructor
  · rw [← sub_pos, continuous_distortion hP h, mul_pos_iff_of_pos_left hT,
      sub_pos, div_lt_iff₀ hP, one_mul]
  · rw [← sub_neg, continuous_distortion hP h, ← mul_zero T,
      mul_lt_mul_iff_right₀ hT,
      sub_neg, lt_div_iff₀ hP, one_mul]

private theorem lag_one (h : 0 < T) (h' : T ≤ P) : lagTokens T P = 1 := by
  have hp := h.trans_le h'
  rw [lagTokens, Nat.ceil_eq_iff (by decide : 1 ≠ 0), continuousLag]
  simp [div_pos h hp, div_le_iff₀ hp, h']

/-- Even below unit rate, a short copy can lose a full token and reverse the sign. -/
theorem rounding_counterexample :
    legacyAdditiveValue 2 4 1 6 = 1 ∧ trueAsyncValue 2 4 1 10 6 = 0 ∧
    lagTokens 1 10 = lagTokens 2 10 := by
  norm_num [trueAsyncValue, legacyAdditiveValue,
    lag_one (by norm_num : (0 : ℝ) < 1) (by norm_num : (1 : ℝ) ≤ 10),
    lag_one (by norm_num : (0 : ℝ) < 2) (by norm_num : (2 : ℝ) ≤ 10)]

/-- Exact open interval of strict false rejections for nonnegative exposed cost. -/
theorem false_rejection (hg : 0 < g) (hI : 0 ≤ I) :
    0 < trueAsyncValue g H T P I ∧ legacyAdditiveValue g H T I < 0 ↔
      g * lagTokens T P < g * H - I ∧ g * H < T + I := by
  rw [legacyAdditiveValue, sub_neg, trueAsyncValue, sub_pos, ← div_lt_iff₀' hg,
    lt_max_iff, or_iff_right (not_lt.mpr (div_nonneg hI hg.le)), div_lt_iff₀ hg]
  constructor <;> rintro ⟨h, h'⟩ <;> exact ⟨by linarith, h'⟩

/-- The QFN example loses one token and recovers 517.5 microseconds net. -/
theorem decode_witness :
    lagTokens 800000 25000000 = 1 ∧
    legacyAdditiveValue 2500 256 800000 120000 = -280000 ∧
    trueAsyncValue 2500 256 800000 25000000 120000 = 517500 := by
  norm_num [trueAsyncValue, legacyAdditiveValue,
    lag_one (by norm_num : (0 : ℝ) < 800000) (by norm_num : (800000 : ℝ) ≤ 25000000)]

/-- A legacy win expiring before the first useful token pays only interference. -/
theorem false_admission (hI : 0 ≤ I) (hexp : H ≤ lagTokens T P) (hwin : T + I < g * H) :
    0 < legacyAdditiveValue g H T I ∧ trueAsyncValue g H T P I = -I ∧ -I ≤ 0 := by
  rw [trueAsyncValue, max_eq_left (sub_nonpos.mpr hexp), mul_zero, zero_sub]
  exact ⟨sub_pos.mpr hwin, rfl, neg_nonpos.mpr hI⟩

/-- A four millisecond copy spans 400 token starts at ten microseconds per token. -/
theorem expiry_witness :
    lagTokens 4000000 10000 = 400 ∧
    legacyAdditiveValue 18000 256 4000000 200000 = 408000 ∧
    trueAsyncValue 18000 256 4000000 10000 200000 = -200000 := by
  norm_num [trueAsyncValue, legacyAdditiveValue, lagTokens, continuousLag]

/-- Exact strict break-even boundaries, including zero interference. -/
theorem break_even (hg : 0 < g) (hI : 0 ≤ I) :
    (0 < trueAsyncValue g H T P I ↔ (lagTokens T P : ℝ) + I / g < H) ∧
    (0 < legacyAdditiveValue g H T I ↔ (T + I) / g < H) := by
  rw [trueAsyncValue, sub_pos, ← div_lt_iff₀' hg, lt_max_iff,
    or_iff_right (not_lt.mpr (div_nonneg hI hg.le)), legacyAdditiveValue, sub_pos,
    div_lt_iff₀' (a := H) hg, iff_self, and_true]
  constructor <;> intro h <;> linarith

/-- Simultaneously improve gain, lifetime, wall time, cadence and exposed cost. -/
theorem value_monotone {g' H' T' P' I' : ℝ} (hg : 0 ≤ g) (ht : 0 ≤ T') (hp : 0 < P)
    (h1 : g ≤ g') (h2 : H ≤ H') (h3 : T' ≤ T) (h4 : P ≤ P') (h5 : I' ≤ I) :
    trueAsyncValue g H T P I ≤ trueAsyncValue g' H' T' P' I' ∧
    trueAsyncValueCont g H T P I ≤ trueAsyncValueCont g' H' T' P' I' := by
  have hd : continuousLag T' P' ≤ continuousLag T P :=
    (div_le_div_of_nonneg_left ht hp h4).trans (div_le_div_of_nonneg_right h3 hp.le)
  have step {u v : ℝ} (h : v ≤ u) :
      g * max 0 (H - u) - I ≤ g' * max 0 (H' - v) - I' :=
    sub_le_sub (mul_le_mul h1 (max_le_max le_rfl (sub_le_sub h2 h))
      (le_max_left _ _) (hg.trans h1)) h5
  exact ⟨step (Nat.cast_le.mpr (Nat.ceil_mono hd)), step hd⟩

/-- Exact integer test and a division-free certificate with a lag budget n. -/
theorem integer_pricing (g H T P I : ℕ) (hp : 0 < P) :
    (0 < trueAsyncValue g H T P I ↔ I < g * (H - lagTokens T P)) ∧
    (I < g * (H - lagTokens T P) ↔
      ∃ n : ℕ, n ≤ H ∧ T ≤ n * P ∧ I + g * n < g * H) := by
  have covers (n : ℕ) : lagTokens T P ≤ n ↔ T ≤ n * P := by
    rw [lagTokens_le_iff (by exact_mod_cast hp : (0 : ℝ) < P)]
    norm_cast
  constructor
  · rw [trueAsyncValue, sub_pos]
    by_cases h : lagTokens T P ≤ H
    · rw [max_eq_right (sub_nonneg.mpr (Nat.cast_le.mpr h))]
      exact_mod_cast (show (I : ℝ) < g * ((H : ℝ) - lagTokens T P) ↔
        (I : ℝ) < g * ((H - lagTokens T P : ℕ) : ℝ) by rw [Nat.cast_sub h])
    · rw [max_eq_left (sub_nonpos.mpr (Nat.cast_le.mpr (le_of_not_ge h))),
        Nat.sub_eq_zero_of_le (le_of_not_ge h)]
      simp
  · constructor
    · intro h
      have hn : lagTokens T P ≤ H := by
        by_contra! h'
        rw [Nat.sub_eq_zero_of_le h'.le, mul_zero] at h
        omega
      refine ⟨_, hn, (covers _).mp le_rfl, ?_⟩
      rw [Nat.mul_sub] at h
      omega
    · rintro ⟨n, _, ht, hw⟩
      have := Nat.mul_le_mul_left g ((covers n).mpr ht)
      rw [Nat.mul_sub]
      omega

/-- Whole-nanosecond projection requires one full extra unit above the threshold. -/
theorem window_test (G H n N I M : ℕ) (hN : 0 < N) :
    M < G * (H - n) / N - I ↔ (I + M + 1) * N ≤ G * (H - n) := by
  rw [← Nat.le_div_iff_mul_le hN]
  omega

/-- Opportunity cost plus a shadow price per occupied lane nanosecond. -/
def effectiveCost (g T P I μ : ℝ) : ℝ := I + (g / P + μ) * T

/-- A free lane recovers continuous value. The old price uniquely fixes the multiplier. -/
theorem shadow_price (g I μ : ℝ) (hT : 0 < T) (hP : 0 < P) (h : T ≤ H * P) :
    g * H - effectiveCost g T P I 0 = trueAsyncValueCont g H T P I ∧
    (effectiveCost g T P I μ = I + T ↔ μ = 1 - g / P) := by
  constructor
  · rw [effectiveCost, trueAsyncValueCont, continuousLag,
      max_eq_right (sub_nonneg.mpr ((div_le_iff₀ hP).mpr h))]
    ring
  · rw [effectiveCost, add_right_inj]
    constructor
    · intro he
      have := mul_right_cancel₀ hT.ne' (he.trans (one_mul T).symm)
      linarith
    · intro he
      rw [he]
      ring

end Pricing

section Scheduling

/-- One publication with a fixed positive duration and a nonnegative savings rate. -/
structure Job where
  /-- Stable model layer identifier. -/
  layer : ℕ
  /-- Maintenance time in nanoseconds. -/
  time : ℝ
  /-- Inference nanoseconds saved per elapsed nanosecond. -/
  rate : ℝ
  /-- Order-independent interference and fence cost. -/
  exposed : ℝ
  /-- A job occupies its lane for positive time. -/
  positive : 0 < time
  /-- Delaying a job cannot improve its payoff. -/
  nonnegative : 0 ≤ rate

/-- Each completion includes all processing up to and including that job. -/
def completions (t : ℝ) : List Job → List (Job × ℝ)
  | [] => []
  | a :: xs => (a, t + a.time) :: completions (t + a.time) xs

/-- Weighted sum of completion times, with t nanoseconds already queued. -/
def lossFrom (t : ℝ) (xs : List Job) : ℝ :=
  ((completions t xs).map fun e => e.1.rate * e.2).sum

/-- Delay cost on a lane initially free. -/
def loss := lossFrom 0

/-- Total processing time of a lane. -/
def duration (xs : List Job) : ℝ := (xs.map Job.time).sum

/-- Linear wave payoff for a common horizon H in nanoseconds. -/
def waveValue (H : ℝ) (xs : List Job) : ℝ :=
  (xs.map fun a => a.rate * H - a.exposed).sum - loss xs

private theorem loss_cons (t : ℝ) (a : Job) (xs : List Job) :
    lossFrom t (a :: xs) = a.rate * (t + a.time) + lossFrom (t + a.time) xs := by
  simp [lossFrom, completions]

private theorem duration_nonneg (xs : List Job) : 0 ≤ duration xs := by
  apply List.sum_nonneg
  intro x hx
  obtain ⟨a, _, rfl⟩ := List.mem_map.mp hx
  exact a.positive.le

/-- The linear objective equals the clipped payoff when all jobs finish in time. -/
theorem wave_before_expiry (xs : List Job) (H : ℝ) (h : duration xs ≤ H) :
    waveValue H xs =
      ((completions 0 xs).map fun e => e.1.rate * max 0 (H - e.2) - e.1.exposed).sum := by
  suffices ∀ t : ℝ, t + duration xs ≤ H →
      (xs.map fun a => a.rate * H - a.exposed).sum - lossFrom t xs =
        ((completions t xs).map fun e => e.1.rate * max 0 (H - e.2) - e.1.exposed).sum from
    this 0 (by simpa using h)
  clear h
  induction xs with
  | nil => simp [completions, lossFrom]
  | cons a xs ih =>
    intro t ht
    have hd : duration (a :: xs) = a.time + duration xs := by simp [duration]
    rw [hd, ← add_assoc] at ht
    have ha : t + a.time ≤ H := (le_add_of_nonneg_right (duration_nonneg xs)).trans ht
    rw [List.map_cons, List.sum_cons, loss_cons, completions, List.map_cons, List.sum_cons,
      ← ih _ ht]
    dsimp only
    rw [max_eq_right (sub_nonneg.mpr ha)]
    ring

/-- Cross multiplication implements non-increasing Smith ratios without division. -/
def precedes (a b : Job) : Prop := b.rate * a.time ≤ a.rate * b.time

/-- Positive durations make the cross product comparison exact, including ties. -/
theorem smith_ratio (a b : Job) :
    precedes a b ↔ b.rate / b.time ≤ a.rate / a.time :=
  (div_le_div_iff₀ b.positive a.positive).symm

/-- The signed loss after swapping a,b, less the loss before, at any position. -/
theorem adjacent_swap (pre post : List Job) (a b : Job) :
    loss (pre ++ b :: a :: post) - loss (pre ++ a :: b :: post) =
      a.rate * b.time - b.rate * a.time := by
  unfold loss
  generalize (0 : ℝ) = t
  induction pre generalizing t with
  | nil =>
    simp only [List.nil_append, loss_cons]
    rw [show t + b.time + a.time = t + a.time + b.time by ring]
    ring
  | cons x pre ih =>
    simp only [List.cons_append, loss_cons, add_sub_add_left_eq_sub]
    exact ih _

/-- An inverted adjacent pair strictly hurts both objectives. -/
theorem inversion_strict (pre post : List Job) (a b : Job) (H : ℝ)
    (h : a.rate / a.time < b.rate / b.time) :
    loss (pre ++ b :: a :: post) < loss (pre ++ a :: b :: post) ∧
    waveValue H (pre ++ a :: b :: post) < waveValue H (pre ++ b :: a :: post) := by
  have hi := (div_lt_div_iff₀ a.positive b.positive).mp h
  have hp := (List.Perm.swap a b post).append_left pre
  have hL : loss (pre ++ b :: a :: post) < loss (pre ++ a :: b :: post) := by
    linarith [adjacent_swap pre post a b]
  refine ⟨hL, ?_⟩
  rw [waveValue, waveValue, (hp.map (fun j => j.rate * H - j.exposed)).sum_eq]
  exact sub_lt_sub_left hL _

/-- Sum of a kernel over all pairs of distinct positions in list order. -/
def pairSum (f : Job → Job → ℝ) : List Job → ℝ
  | [] => 0
  | a :: xs => (xs.map (f a)).sum + pairSum f xs

/-- Unavoidable cost of each job's own processing. -/
def selfCost (xs : List Job) : ℝ := (xs.map fun a => a.rate * a.time).sum

/-- Each earlier job delays each later job by its entire duration. -/
theorem pairwise_decomposition (xs : List Job) :
    loss xs = selfCost xs + pairSum (fun a b => b.rate * a.time) xs := by
  suffices ∀ t, lossFrom t xs = (xs.map Job.rate).sum * t +
      selfCost xs + pairSum (fun a b => b.rate * a.time) xs by
    simpa [loss] using this 0
  induction xs with
  | nil => simp [lossFrom, completions, selfCost, pairSum]
  | cons a xs ih =>
    intro t
    rw [loss_cons, ih, pairSum, List.sum_map_mul_right]
    simp only [selfCost, List.map_cons, List.sum_cons]
    ring

private theorem pair_perm {f : Job → Job → ℝ} (hs : ∀ a b, f a b = f b a)
    {xs ys : List Job} (h : xs.Perm ys) : pairSum f xs = pairSum f ys := by
  induction h with
  | nil => rfl
  | cons a h ih => rw [pairSum, pairSum, (h.map (f a)).sum_eq, ih]
  | swap a b xs =>
    simp only [pairSum, List.map_cons, List.sum_cons, hs a b]
    ring
  | trans _ _ h1 h2 => exact h1.trans h2

private def pairFloor (a b : Job) := min (b.rate * a.time) (a.rate * b.time)

private theorem floor_bound (xs : List Job) :
    pairSum pairFloor xs ≤ pairSum (fun a b => b.rate * a.time) xs := by
  induction xs with
  | nil => exact le_rfl
  | cons a xs ih =>
    rw [pairSum, pairSum]
    exact add_le_add (List.sum_le_sum fun _ _ => min_le_left _ _) ih

private theorem floor_tight {xs : List Job} (hs : xs.Pairwise precedes) :
    pairSum pairFloor xs = pairSum (fun a b => b.rate * a.time) xs := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    obtain ⟨ha, ht⟩ := List.pairwise_cons.mp hs
    rw [pairSum, pairSum, ih ht]
    have he : xs.map (pairFloor a) = xs.map (fun b => b.rate * a.time) :=
      List.map_congr_left fun b hb => min_eq_left (ha b hb)
    rw [he]

/-- Every Smith order realizes all unordered pair minima simultaneously.
The comparison quantifies over every permutation, including repeated jobs. -/
theorem smith_optimal {xs ys : List Job} (H : ℝ) (hs : xs.Pairwise precedes)
    (hp : xs.Perm ys) : loss xs ≤ loss ys ∧ waveValue H ys ≤ waveValue H xs := by
  have h : loss xs ≤ loss ys := by
    rw [pairwise_decomposition, pairwise_decomposition, ← floor_tight hs,
      pair_perm (f := pairFloor) (fun _ _ => min_comm _ _) hp, selfCost, selfCost,
      (hp.map (fun a => a.rate * a.time)).sum_eq]
    exact add_le_add le_rfl (floor_bound ys)
  refine ⟨h, ?_⟩
  rw [waveValue, waveValue, (hp.map (fun j => j.rate * H - j.exposed)).sum_eq]
  exact sub_le_sub_left h _

/-- Discrete opportunity loss with per-token gains equal to rate times cadence. -/
def tokenLoss (P : ℝ) (xs : List Job) : ℝ :=
  ((completions 0 xs).map fun e => e.1.rate * P * lagTokens e.2 P).sum

/-- Layer order and descending raw gain both lose 17 continuous time units for
any prefix and suffix. On the isolated pair, token rounding can reverse the order. -/
theorem naive_order_regret (pre post : List Job) :
    let a : Job := ⟨0, 10, 3, 0, by norm_num, by norm_num⟩
    let b : Job := ⟨47, 1, 2, 0, by norm_num, by norm_num⟩
    a.layer < b.layer ∧ b.rate < a.rate ∧ a.rate / a.time < b.rate / b.time ∧
    loss (pre ++ a :: b :: post) - loss (pre ++ b :: a :: post) = 17 ∧
    tokenLoss 10 [a, b] = 70 ∧ tokenLoss 10 [b, a] = 80 := by
  have h : lagTokens 11 10 = 2 := by
    rw [lagTokens, Nat.ceil_eq_iff (by decide : 2 ≠ 0), continuousLag]
    norm_num
  dsimp only
  rw [adjacent_swap]
  norm_num [tokenLoss, completions, h, lag_one (by norm_num : (0 : ℝ) < 10) le_rfl,
    lag_one (by norm_num : (0 : ℝ) < 1) (by norm_num : (1 : ℝ) ≤ 10)]

end Scheduling

section Streams

open Finset

variable {K : ℕ}

/-- Sum across K independent lanes, with a fresh clock on each. -/
def parallelLoss (lanes : Fin K → List Job) : ℝ := ∑ i, loss (lanes i)

/-- Any fixed partition is optimized by Smith ordering within each lane. -/
theorem smith_per_lane {xs ys : Fin K → List Job} (H : ℝ)
    (hs : ∀ i, (xs i).Pairwise precedes) (hp : ∀ i, (xs i).Perm (ys i)) :
    parallelLoss xs ≤ parallelLoss ys ∧
    (∑ i, waveValue H (ys i)) ≤ ∑ i, waveValue H (xs i) :=
  ⟨sum_le_sum fun i _ => (smith_optimal H (hs i) (hp i)).1,
   sum_le_sum fun i _ => (smith_optimal H (hs i) (hp i)).2⟩

private def finished (d : ℝ) (es : List (Job × ℝ)) :=
  (es.map fun e => if e.2 ≤ d then e.1.time else 0).sum

private theorem finished_nonneg (d : ℝ) (es : List (Job × ℝ)) : 0 ≤ finished d es := by
  apply List.sum_nonneg
  intro x hx
  obtain ⟨e, _, rfl⟩ := List.mem_map.mp hx
  exact ite_nonneg e.1.positive.le le_rfl

private theorem lane_capacity (t d : ℝ) (xs : List Job) :
    finished d (completions t xs) ≤ max 0 (d - t) := by
  induction xs generalizing t with
  | nil => simp [completions, finished]
  | cons a xs ih =>
    have h := ih (t + a.time)
    simp only [completions, finished, List.map_cons, List.sum_cons] at h ⊢
    split_ifs with he
    · rw [max_eq_right (sub_nonneg.mpr he)] at h
      exact le_trans (by linarith : _ ≤ d - t) (le_max_right _ _)
    · rw [zero_add]
      exact h.trans (max_le_max le_rfl (by linarith [a.positive]))

private theorem completion_nonneg {e : Job × ℝ} {xs : List Job} {t : ℝ}
    (ht : 0 ≤ t) (he : e ∈ completions t xs) : 0 ≤ e.2 := by
  induction xs generalizing t with
  | nil => simp [completions] at he
  | cons a xs ih =>
    have h := add_nonneg ht a.positive.le
    rw [completions, List.mem_cons] at he
    rcases he with rfl | he
    · exact h
    · exact ih h he

private theorem serialize (es : List (Job × ℝ)) (t k : ℝ)
    (hs : es.Pairwise (fun x y => x.2 ≤ y.2))
    (hc : ∀ e ∈ es, t + finished e.2 es ≤ k * e.2) :
    lossFrom t (es.map Prod.fst) ≤ k * (es.map fun e => e.1.rate * e.2).sum := by
  induction es generalizing t with
  | nil => simp [lossFrom, completions]
  | cons e es ih =>
    obtain ⟨hh, ht⟩ := List.pairwise_cons.mp hs
    have cap (x : Job × ℝ) (hx : x ∈ e :: es) (he : e.2 ≤ x.2) :
        t + e.1.time + finished x.2 es ≤ k * x.2 := by
      simpa only [finished, List.map_cons, List.sum_cons, he, ite_true, add_assoc] using hc x hx
    have h := cap e (by simp) le_rfl
    have he := (le_add_of_nonneg_right (finished_nonneg e.2 es)).trans h
    rw [List.map_cons, loss_cons, List.map_cons, List.sum_cons, mul_add k]
    refine add_le_add ?_ (ih _ ht fun x hx => cap x (List.mem_cons_of_mem _ hx) (hh x hx))
    rw [mul_left_comm k]
    exact mul_le_mul_of_nonneg_left he e.1.nonnegative

/-- Serialize by completion time. At each deadline the aggregate completed work
is at most K times that deadline, so no partition beats the Smith optimum by over K. -/
theorem parallel_lower_bound (lanes : Fin K → List Job) {xs : List Job}
    (hs : xs.Pairwise precedes) (hp : xs.Perm (List.ofFn lanes).flatten) :
    loss xs ≤ K * parallelLoss lanes := by
  let events := (List.ofFn fun i => completions 0 (lanes i)).flatten
  let cmp := fun x y : Job × ℝ => decide (x.2 ≤ y.2)
  let ordered := events.mergeSort cmp
  have perm : ordered.Perm events := List.mergeSort_perm _ _
  have sorted : ordered.Pairwise (fun x y => x.2 ≤ y.2) := by
    have h := List.pairwise_mergeSort (le := cmp)
      (by simp only [cmp, decide_eq_true_eq]; exact fun _ _ _ => le_trans)
      (by simp only [cmp, Bool.or_eq_true, decide_eq_true_eq]; exact fun _ _ => le_total _ _)
      events
    simpa only [cmp, decide_eq_true_eq] using h
  have cap (e : Job × ℝ) (he : e ∈ ordered) :
      0 + finished e.2 ordered ≤ K * e.2 := by
    obtain ⟨l, hl, he'⟩ := List.mem_flatten.mp (perm.mem_iff.mp he)
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hl
    have hd := completion_nonneg (by exact le_rfl) he'
    rw [zero_add, finished, (perm.map _).sum_eq]
    simp only [events, List.map_flatten, List.map_ofFn, List.sum_flatten, List.sum_ofFn,
      Function.comp_apply]
    have h := sum_le_card_nsmul (univ : Finset (Fin K))
      (fun j => finished e.2 (completions 0 (lanes j))) e.2
      (fun j _ => by simpa [max_eq_right hd] using lane_capacity 0 e.2 (lanes j))
    simpa only [card_univ, Fintype.card_fin, nsmul_eq_mul, finished] using h
  have forget (l : List Job) (t : ℝ) : (completions t l).map Prod.fst = l := by
    induction l generalizing t with
    | nil => rfl
    | cons a l ih => simp [completions, ih]
  have hf : events.map Prod.fst = (List.ofFn lanes).flatten := by
    simp only [events, List.map_flatten, List.map_ofFn, Function.comp_def, forget]
  rw [← hf] at hp
  have hperm := hp.trans (perm.map Prod.fst).symm
  refine (smith_optimal 0 hs hperm).1.trans ?_
  have h := serialize ordered 0 K sorted cap
  rw [(perm.map _).sum_eq] at h
  simpa only [loss, parallelLoss, lossFrom, events, List.map_flatten, List.map_ofFn,
    List.sum_flatten, List.sum_ofFn, Function.comp_apply] using h

end Streams

section ListScheduling

open Finset

variable {K : ℕ} [NeZero K]

private theorem has_min_lane (q : Fin K → List Job) :
    ∃ i, ∀ j, duration (q i) ≤ duration (q j) := by
  obtain ⟨i, _, hi⟩ := exists_min_image univ (fun i => duration (q i)) univ_nonempty
  exact ⟨i, fun j => hi j (mem_univ _)⟩

/-- Choose any currently least-loaded stream. -/
def nextLane (q : Fin K → List Job) : Fin K := (has_min_lane q).choose

/-- Assign a list in order to the next available stream, preserving each local order. -/
def dispatch (q : Fin K → List Job) : List Job → Fin K → List Job
  | [] => q
  | a :: xs =>
    let i := nextLane q
    dispatch (Function.update q i (q i ++ [a])) xs

private theorem loss_snoc (xs : List Job) (a : Job) :
    loss (xs ++ [a]) = loss xs + a.rate * (duration xs + a.time) := by
  suffices ∀ t, lossFrom t (xs ++ [a]) =
      lossFrom t xs + a.rate * (t + duration xs + a.time) by simpa [loss] using this 0
  induction xs with
  | nil => simp [lossFrom, duration, completions]
  | cons b xs ih =>
    intro t
    simp only [List.cons_append, loss_cons, ih, duration, List.map_cons, List.sum_cons]
    ring

omit [NeZero K] in
private theorem update_total (q : Fin K → List Job) (i : Fin K) (l : List Job)
    (f : List Job → ℝ) (d : ℝ) (h : f l = f (q i) + d) :
    (∑ j, f (Function.update q i l j)) = (∑ j, f (q j)) + d := by
  have step (j : Fin K) : f (Function.update q i l j) = f (q j) + if j = i then d else 0 := by
    by_cases he : j = i
    · simp [he, h]
    · simp [he]
  simp only [step, sum_add_distrib, sum_ite_eq', mem_univ, ite_true]

private theorem dispatch_bound (q : Fin K → List Job) (xs : List Job) :
    K * (parallelLoss (dispatch q xs) - parallelLoss q) ≤
      lossFrom (∑ i, duration (q i)) xs + ((K : ℝ) - 1) * selfCost xs := by
  induction xs generalizing q with
  | nil => simp [dispatch, lossFrom, completions, selfCost]
  | cons a xs ih =>
    let i := nextLane q
    let q' := Function.update q i (q i ++ [a])
    have ha : K * duration (q i) ≤ ∑ j, duration (q j) := by
      have h := sum_le_sum (s := univ) (f := fun _ => duration (q i))
        (g := fun j => duration (q j)) fun j _ => (has_min_lane q).choose_spec j
      simpa only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] using h
    have hl : parallelLoss q' = parallelLoss q + a.rate * (duration (q i) + a.time) :=
      update_total q i _ loss _ (loss_snoc _ _)
    have hd : (∑ j, duration (q' j)) = (∑ j, duration (q j)) + a.time :=
      update_total q i _ duration _ (by simp [duration])
    have bound := ih q'
    rw [hl, hd] at bound
    rw [dispatch, loss_cons]
    change K * (parallelLoss (dispatch q' xs) - parallelLoss q) ≤ _
    simp only [selfCost, List.map_cons, List.sum_cons] at bound ⊢
    linarith only [bound, mul_le_mul_of_nonneg_left ha a.nonnegative]

/-- List scheduling pays at most one K-th of the serial waiting cost in addition
to each job's own processing. The statement holds for any input order. -/
theorem list_schedule_bound (K : ℕ) [NeZero K] (xs : List Job) :
    K * parallelLoss (dispatch (fun _ : Fin K => []) xs) ≤
      loss xs + ((K : ℝ) - 1) * selfCost xs := by
  have h := dispatch_bound (fun _ : Fin K => []) xs
  have hz : parallelLoss (fun _ : Fin K => []) = 0 := by
    simp [parallelLoss, loss, lossFrom, completions]
  simpa [hz, duration, loss] using h

/-- With at least two lanes any positive serial waiting loss gives a strict win. -/
theorem list_schedule_strict (K : ℕ) [NeZero K] (xs : List Job) (hk : 1 < K)
    (hw : selfCost xs < loss xs) :
    parallelLoss (dispatch (fun _ : Fin K => []) xs) < loss xs := by
  have hk' : (1 : ℝ) < K := by exact_mod_cast hk
  apply lt_of_mul_lt_mul_left _ (by positivity : (0 : ℝ) ≤ K)
  linarith [list_schedule_bound K xs, mul_pos (sub_pos.mpr hk') (sub_pos.mpr hw)]

end ListScheduling

section Telemetry

open Finset

/-- Longest component of a transfer in nanoseconds. -/
def max3 (d h tr : ℕ) := max (max d h) tr

/-- When the components cover the wall interval, count occupied ticks once.
There can be arbitrary overlap between different components. -/
theorem wall_bounds (d h tr : Finset ℕ) :
    max3 d.card h.card tr.card ≤ (d ∪ h ∪ tr).card ∧
    (d ∪ h ∪ tr).card ≤ d.card + h.card + tr.card := by
  constructor
  · simp only [max3, max_le_iff]
    exact ⟨⟨card_le_card (by grind), card_le_card (by grind)⟩, card_le_card (by grind)⟩
  · exact (card_union_le _ _).trans (Nat.add_le_add_right (card_union_le d h) _)

/-- Starting all three intervals at zero attains the lower bound for every triple. -/
theorem full_overlap (d h tr : ℕ) :
    (range d ∪ range h ∪ range tr).card = max3 d h tr := by
  rw [range_union_range, range_union_range, card_range, max3]

variable {W S g H P : ℝ}

/-- A larger proxy always inflates continuous lag. It destroys value strictly
while the measured wall still leaves positive earning time. -/
theorem overlap_continuous (I : ℝ) (hp : 0 < P) (hg : 0 < g) (hw : W < S) (hh : W < H * P) :
    continuousLag W P < continuousLag S P ∧
    trueAsyncValueCont g H S P I < trueAsyncValueCont g H W P I := by
  have h : continuousLag W P < continuousLag S P := div_lt_div_of_pos_right hw hp
  have h' : continuousLag W P < H := (div_lt_iff₀ hp).mpr hh
  refine ⟨h, (sub_lt_sub_iff_right I).mpr ?_⟩
  exact mul_lt_mul_of_pos_left (max_lt_iff.mpr
    ⟨lt_max_of_lt_right (sub_pos.mpr h'), lt_max_of_lt_right (sub_lt_sub_left h _)⟩) hg

/-- A discrete penalty needs a crossed token boundary and remaining payoff. -/
theorem overlap_discrete (I : ℝ) (hp : 0 < P) (hg : 0 < g) (H : ℝ) :
    (lagTokens W P < lagTokens S P ↔ (lagTokens W P : ℝ) * P < S) ∧
    (trueAsyncValue g H S P I < trueAsyncValue g H W P I ↔
      (lagTokens W P : ℝ) < H ∧ (lagTokens W P : ℝ) * P < S) := by
  have h : lagTokens W P < lagTokens S P ↔ (lagTokens W P : ℝ) * P < S := by
    rw [← not_le, lagTokens_le_iff hp, not_le]
  refine ⟨h, ?_⟩
  rw [trueAsyncValue, trueAsyncValue, sub_lt_sub_iff_right, mul_lt_mul_iff_right₀ hg,
    ← h, ← Nat.cast_lt (α := ℝ), lt_max_iff, or_iff_right (not_lt.mpr (le_max_left _ _)),
    max_lt_iff, sub_pos, sub_lt_sub_iff_left]

/-- Maximum representable telemetry counter. -/
def cap64 : ℕ := 2 ^ 64 - 1

/-- Mathematical model of the bounded unsigned accumulator. -/
def saturatingExpertTierMeasurementAdd (a b : ℕ) := min cap64 (a + b)

/-- The subtraction guard implements the clamp and preserves every in-range sum. -/
theorem saturation_exact (a b : ℕ) (ha : a ≤ cap64) :
    saturatingExpertTierMeasurementAdd a b = (if cap64 - a < b then cap64 else a + b) ∧
    (saturatingExpertTierMeasurementAdd a b = a + b ↔ a + b ≤ cap64) := by
  unfold saturatingExpertTierMeasurementAdd
  split_ifs <;> omega

/-- Increasing either addend never decreases the counter, and early saturation
preserves the result of a single clamp after all increments. -/
theorem saturation_monotone {a b a' b' : ℕ} (c : ℕ) (ha : a ≤ a') (hb : b ≤ b') :
    saturatingExpertTierMeasurementAdd a b ≤ saturatingExpertTierMeasurementAdd a' b' ∧
    saturatingExpertTierMeasurementAdd (saturatingExpertTierMeasurementAdd a b) c =
      saturatingExpertTierMeasurementAdd a (b + c) := by
  unfold saturatingExpertTierMeasurementAdd
  omega

end Telemetry

end

end MLResearch.RebalancerAsyncWallTimePricingAndLag
