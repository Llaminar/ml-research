/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.MTPKaplanMeierAndFeedbackGraphBandit
import MLResearch.MTPTileAndThroughput
import Mathlib.Analysis.Real.Sqrt

/-!
# Batch 33, Track 112. Continuous-batched dynamic MTP

A decision is predictable, before verifier outcomes. Prices cover the decode
portion of the captured step. Progress counts verified rows before terminal
clipping. Seat indices are zero based, as are conditional hop indices.
-/

namespace MLResearch.MTPContinuousBatchingOptimality

open Finset MTPKaplanMeierAndFeedbackGraphBandit

variable {N B D k : ℕ}

/-- Number of forwards to drain a turn, including a possibly partial last body. -/
def bodies := MTPTileAndThroughput.passes

theorem bodies_spec (n w t : ℕ) (hw : 0 < w) : bodies n w ≤ t ↔ n ≤ t * w :=
  MTPTileAndThroughput.passes_le_iff n w t hw

private theorem live_body {n w : ℕ} (hn : 0 < n) (hw : 0 < w) : 0 < bodies n w := by
  rw [← not_le, bodies_spec _ _ _ hw]
  simp [hn.ne']

/-- The additional physical seat limit in mostRequests never changes the count. -/
theorem seat_limit {n seats w : ℕ} (hs : n ≤ seats) (hp : 0 < seats) (hw : 0 < w) :
    bodies n (min seats w) = bodies n w := by
  by_cases h : w ≤ seats
  · rw [min_eq_right h]
  rw [min_eq_left (by omega)]
  have h₁ := (bodies_spec n seats 1 hp).mpr (by simpa)
  have h₂ := (bodies_spec n w 1 hw).mpr (by simpa using hs.trans (le_of_not_ge h))
  by_cases hz : n = 0
  · subst n
    simp [bodies, MTPTileAndThroughput.passes_zero _ hp, MTPTileAndThroughput.passes_zero _ hw]
  have := live_body (Nat.pos_of_ne_zero hz) hp
  have := live_body (Nat.pos_of_ne_zero hz) hw
  omega

/-- Seats in one equal-width target turn. -/
def seatsAt (d : Fin N → ℕ) (k : ℕ) := #{i | d i = k}

/-- Seats still drafting at zero-based hop t. -/
def active (d : Fin N → ℕ) (t : ℕ) := #{i | t < d i}

/-- Total target forwards over all verification turns. -/
def groups (B D : ℕ) (d : Fin N → ℕ) : ℕ :=
  ∑ j ∈ range (D + 1), bodies (seatsAt d j) (B / (j + 1))

/-- Common executed depth, including the zero action. -/
def flat (N k : ℕ) : Fin N → ℕ := fun _ => k

private theorem width_pos (h : D < B) (hk : k ≤ D) : 0 < B / (k + 1) :=
  Nat.div_pos (by omega) (by omega)

private theorem occupied {d : Fin N → ℕ} (h : D < B) (hd : ∀ i, d i ≤ D) (i : Fin N) :
    0 < bodies (seatsAt d (d i)) (B / (d i + 1)) :=
  live_body (card_pos.mpr ⟨i, by simp⟩) (width_pos h (hd i))

theorem groups_pos (h : D < B) (hn : 0 < N) {d : Fin N → ℕ} (hd : ∀ i, d i ≤ D) :
    0 < groups B D d := by
  let i : Fin N := ⟨0, hn⟩
  exact sum_pos' (fun _ _ => Nat.zero_le _) ⟨d i, mem_range.mpr (Nat.lt_succ_of_le (hd i)),
    occupied h hd i⟩

/-- Even spare rows cannot merge different verifier widths. -/
theorem fragmentation (h : D < B) {d : Fin N → ℕ} (hd : ∀ i, d i ≤ D)
    (i j : Fin N) (hne : d i ≠ d j) : 2 ≤ groups B D d := by
  have sub : {d i, d j} ⊆ range (D + 1) := by
    intro x hx
    simp only [mem_insert, mem_singleton] at hx
    rcases hx with rfl | rfl <;> exact mem_range.mpr (Nat.lt_succ_of_le (hd _))
  unfold groups
  refine le_trans ?_ (sum_le_sum_of_subset sub)
  rw [sum_pair hne]
  exact Nat.add_le_add (occupied h hd i) (occupied h hd j)

theorem homogeneous_groups (h : D < B) (hk : k ≤ D) :
    groups B D (flat N k) = bodies N (B / (k + 1)) := by
  unfold groups
  rw [sum_eq_single_of_mem k (mem_range.mpr (Nat.lt_succ_of_le hk))]
  · simp [seatsAt, flat]
  · intro j hj he
    have hw := width_pos h (Nat.le_of_lt_succ (mem_range.mp hj))
    simp [seatsAt, flat, Ne.symm he, bodies, MTPTileAndThroughput.passes_zero _ hw]

theorem overflow_iff (h : D < B) (hk : k ≤ D) :
    2 ≤ groups B D (flat N k) ↔ B < N * (k + 1) := by
  rw [homogeneous_groups h hk, show 2 = 1 + 1 from rfl, Nat.succ_le_iff, ← not_le,
    bodies_spec _ _ _ (width_pos h hk), one_mul, Nat.le_div_iff_mul_le (by omega), not_le]

/-- A cap of zero by truncated subtraction does not certify feasibility. -/
theorem one_body_iff (h : D < B) (hk : k ≤ D) (hn : 0 < N) :
    groups B D (flat N k) = 1 ↔ N ≤ B ∧ k ≤ B / N - 1 := by
  have pos := groups_pos h hn (d := flat N k) (fun _ => hk)
  have e := overflow_iff (N := N) h hk
  rw [mul_comm, ← not_le, ← Nat.le_div_iff_mul_le hn] at e
  have : 1 ≤ B / N ↔ N ≤ B := by rw [Nat.le_div_iff_mul_le hn, one_mul]
  omega

theorem high_load (h : D < B) (hk : k ≤ D) (busy : B / 2 < N) :
    groups B D (flat N k) = 1 ↔ N ≤ B ∧ k = 0 := by
  have hn : 0 < N := by omega
  have small : B / N < 2 := (Nat.div_lt_iff_lt_mul hn).mpr (by omega)
  rw [one_body_iff h hk hn]
  omega

/-- Inline serial or a block predictor with optional batching. -/
inductive Predictor where
  | serial
  | block (batched : Bool)

/-- Drafting capacity before the redundant physical seat clamp. -/
def capacity (B : ℕ) : Predictor → ℕ
  | .serial => B
  | .block true => min B 8
  | .block false => 1

/-- Effective base and row prices fold in any matching KV follow. -/
structure Prices where
  /-- Fixed verifier cost per body. -/
  base : ℝ
  /-- Cost per verified row, including rejected rows. -/
  row : ℝ
  /-- Fixed predictor cost per forward. -/
  start : ℝ
  /-- Predictor cost per drafting request per forward. -/
  marginal : ℝ
  base_pos : 0 < base
  row_nn : 0 ≤ row
  start_nn : 0 ≤ start
  marginal_nn : 0 ≤ marginal

noncomputable section

/-- Price of draining one drafting turn. -/
def fee (p : Prices) (w n : ℕ) : ℝ := p.start * bodies n w + p.marginal * n

/-- Serial hops or one block turn. -/
def drafting (p : Prices) (B D : ℕ) (d : Fin N → ℕ) : Predictor → ℝ
  | .serial => ∑ t ∈ range D, fee p B (active d t)
  | .block b => fee p (capacity B (.block b)) (active d 0)

/-- All costs except the verifier launch charges. -/
def extra (p : Prices) (a : Predictor) (B D : ℕ) (d : Fin N → ℕ) : ℝ :=
  p.row * (∑ i, (d i + 1) : ℕ) + drafting p B D d a

/-- Total decode time under the affine body ledger. -/
def stepTime (p : Prices) (a : Predictor) (B D : ℕ) (d : Fin N → ℕ) : ℝ :=
  p.base * groups B D d + extra p a B D d

/-- Expected progress for arbitrary seat-specific survival curves. -/
def progress (S : Fin N → ℕ → ℝ) (d : Fin N → ℕ) : ℝ := ∑ i, yieldAt (S i) (d i)

theorem pooled_progress (S : Fin N → ℕ → ℝ) (k : ℕ) :
    progress S (flat N k) = N + ∑ t ∈ range k, ∑ i, S i (t + 1) := by
  simp only [progress, flat, yieldAt, sum_add_distrib, sum_const, card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one]
  rw [sum_comm]

theorem step_positive (p : Prices) (a : Predictor) (h : D < B)
    (hn : 0 < N) {d : Fin N → ℕ} (hd : ∀ i, d i ≤ D) : 0 < stepTime p a B D d := by
  have hf (w n) : 0 ≤ fee p w n :=
    add_nonneg (mul_nonneg p.start_nn (by positivity)) (mul_nonneg p.marginal_nn (by positivity))
  refine add_pos_of_pos_of_nonneg (mul_pos p.base_pos (by exact_mod_cast groups_pos h hn hd))
    (add_nonneg (mul_nonneg p.row_nn (by positivity)) ?_)
  cases a with
  | serial => exact sum_nonneg fun _ _ => hf _ _
  | block => exact hf _ _

private theorem flat_active (N k t : ℕ) :
    active (flat N k) t = if t < k then N else 0 := by
  by_cases h : t < k <;> simp [active, flat, h]

theorem homogeneous_time (p : Prices) (a : Predictor) (h : D < B) (hk : k ≤ D) :
    stepTime p a B D (flat N k) = p.base * bodies N (B / (k + 1)) +
      (p.row * (N * (k + 1) : ℕ) + match a with
        | .serial => k * fee p B N
        | .block b => fee p (capacity B (.block b)) (if 0 < k then N else 0)) := by
  have hr : (∑ i, (flat N k i + 1)) = N * (k + 1) := by simp [flat]
  rw [stepTime, homogeneous_groups h hk, extra, hr]
  cases a with
  | block => simp only [drafting, flat_active]
  | serial =>
    have zero : fee p B 0 = 0 := by
      simp [fee, bodies, MTPTileAndThroughput.passes_zero _ (show 0 < B by omega)]
    have eq : ∑ t ∈ range D, fee p B (active (flat N k) t) =
        ∑ t ∈ range k, fee p B (active (flat N k) t) := by
      symm
      apply sum_subset (range_mono hk)
      intro t _ ht
      rw [flat_active, ite_eq_right (mt mem_range.mpr ht), zero]
    simp only [drafting, eq]
    rw [sum_congr rfl (g := fun _ => fee p B N)
      (fun t ht => by rw [flat_active, ite_eq_left (mem_range.mp ht)])]
    simp

section Dominance

variable (p : Prices) (a : Predictor) (B D : ℕ) (S : Fin N → ℕ → ℝ)

/-- Ratio of expected verified progress to step time. -/
def rate (d : Fin N → ℕ) : ℝ := progress S d / stepTime p a B D d

/-- Signed excess non-launch cost and launch advantage of switching from d to u,
both weighted by the opposing progress. -/
def spread (d u : Fin N → ℕ) : ℝ :=
  progress S d * extra p a B D u - progress S u * extra p a B D d

/-- Progress-weighted reduction in launches. -/
def advantage (d u : Fin N → ℕ) : ℝ :=
  progress S u * groups B D d - progress S d * groups B D u

/-- Exact even if the replacement still has multiple bodies, or the slope is negative. -/
theorem dominance_iff (h : D < B) (hn : 0 < N) {d u : Fin N → ℕ}
    (hd : ∀ i, d i ≤ D) (hu : ∀ i, u i ≤ D) :
    rate p a B D S d < rate p a B D S u ↔
      spread p a B D S d u < p.base * advantage B D S d u := by
  rw [rate, rate, div_lt_div_iff₀ (step_positive p a h hn hd) (step_positive p a h hn hu)]
  unfold spread advantage stepTime
  constructor <;> intro e <;> linarith

/-- The tight overhead threshold for either fragmentation or overflow. -/
theorem single_body_threshold (h : D < B) (hn : 0 < N) {d : Fin N → ℕ}
    (hd : ∀ i, d i ≤ D) (hk : k ≤ D) (fits : groups B D (flat N k) = 1)
    (gain : progress S d < progress S (flat N k) * groups B D d) :
    rate p a B D S d < rate p a B D S (flat N k) ↔
      spread p a B D S d (flat N k) /
        (progress S (flat N k) * groups B D d - progress S d) < p.base := by
  rw [dominance_iff p a B D S h hn hd (u := flat N k) (fun _ => hk), advantage, fits, Nat.cast_one, mul_one,
    div_lt_iff₀ (sub_pos.mpr gain)]

/-- A locked cohort retains its physical depths. Zero is a legal execution
depth even when the positive policy selector cannot take that value. -/
def assign (dynamic : Fin N → Bool) (locked : Fin N → ℕ) (j : ℕ) (i : Fin N) : ℕ :=
  if dynamic i then j else locked i

theorem pinned_fragmentation (h : D < B) {dynamic : Fin N → Bool} {locked : Fin N → ℕ}
    (hl : ∀ i, locked i ≤ D) (hk : k ≤ D) {i j : Fin N}
    (hi : dynamic i = true) (hj : dynamic j = false) (diff : k ≠ locked j) :
    2 ≤ groups B D (assign dynamic locked k) := by
  apply fragmentation h _ i j
  · simp [assign, hi, hj, diff]
  · intro x
    unfold assign
    split
    · exact hk
    · exact hl x

/-- Two seats, a zero-survival straggler and a perfect predictor. B = 8,
row = 10, serial marginal = 1, start = 0. Even the deepest common width fits.
The split and common depth three cross at base 33. -/
theorem split_boundary (b : ℝ) (hb : 24 ≤ b) :
    let common := fun j : ℕ => (2 + (j : ℝ)) / (b + 20 + 22 * j)
    let splitRate := 5 / (2 * b + 53)
    (∀ j ≤ 3, common j ≤ common 3) ∧
      (common 3 < splitRate ↔ b < 33) ∧
      (common 3 = splitRate ↔ b = 33) ∧
      (splitRate < common 3 ↔ 33 < b) := by
  dsimp
  have e : 0 < 2 * b + 53 := by linarith
  have f : 0 < b + 20 + 22 * 3 := by linarith
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro j hj
    have pos : 0 < b + 20 + 22 * (j : ℝ) := by have := Nat.cast_nonneg (α := ℝ) j; linarith
    rw [div_le_div_iff₀ pos f]
    norm_num
    nlinarith [show (j : ℝ) ≤ 3 by exact_mod_cast hj]
  · rw [div_lt_div_iff₀ f e]
    norm_num
    constructor <;> intro <;> linarith
  · rw [div_eq_div_iff f.ne' e.ne']
    norm_num
    constructor <;> intro <;> linarith
  · rw [div_lt_div_iff₀ e f]
    norm_num
    constructor <;> intro <;> linarith

/-- At B = 7, four perfect seats prefer two bodies to every single-body
option with base 22, row 10, marginal 1. The only feasible cap is zero. -/
theorem overflow_can_win :
    groups 7 2 (flat 4 0) = 1 ∧ groups 7 2 (flat 4 1) = 2 ∧ groups 7 2 (flat 4 2) = 2 ∧
      (4 : ℝ) / (22 + 40) < 12 / (2 * 22 + 120 + 8) := by
  norm_num [homogeneous_groups (B := 7) (D := 2) (by decide) (k := 0) (by decide),
    homogeneous_groups (B := 7) (D := 2) (by decide) (k := 1) (by decide),
    homogeneous_groups (B := 7) (D := 2) (by decide) (k := 2) (by decide),
    bodies, MTPTileAndThroughput.passes]

end Dominance

section Selection

/-- The ascending scan updates only on a strict increase. -/
def select (r : ℕ → ℝ) : ℕ → ℕ
  | 0 => 0
  | j + 1 =>
    let w := select r j
    if r w < r (j + 1) then j + 1 else w

theorem select_spec (r : ℕ → ℝ) (D : ℕ) :
    let w := select r D
    w ≤ D ∧ (∀ j ≤ D, r j ≤ r w) ∧ ∀ j < w, r j < r w := by
  induction D with
  | zero => simp [select]
  | succ D ih =>
    obtain ⟨hw, hm, ht⟩ := ih
    rw [select]
    dsimp only
    split
    · rename_i h
      refine ⟨le_rfl, ?_, fun j hj => (hm j (by omega)).trans_lt h⟩
      intro j hj
      rcases Nat.eq_or_lt_of_le hj with rfl | lt
      · exact le_rfl
      · exact (hm j (by omega)).trans h.le
    · rename_i h
      refine ⟨by omega, ?_, ht⟩
      intro j hj
      rcases Nat.eq_or_lt_of_le hj with rfl | lt
      · exact le_of_not_gt h
      · exact hm _ (by omega)

theorem dinkelbach (e t : ℕ → ℝ) (ht : ∀ j ≤ D, 0 < t j) (w : ℕ) :
    (∀ j ≤ D, e j / t j ≤ e w / t w) ↔
      ∀ j ≤ D, e j - e w / t w * t j ≤ 0 := by
  simp only [sub_nonpos]
  exact forall_congr' fun j => forall_congr' fun hj => div_le_iff₀ (ht j hj)

/-- The load cap is lossless exactly when the omitted depths cannot improve it. -/
theorem capped_exact (r : ℕ → ℝ) (c : ℕ) (hc : c ≤ D) :
    select r D = select r c ↔ ∀ j, c < j → j ≤ D → r j ≤ r (select r c) := by
  obtain ⟨hw, hm, ht⟩ := select_spec r D
  obtain ⟨hw', hm', ht'⟩ := select_spec r c
  constructor
  · intro h j _ hj
    rw [← h]
    exact hm j hj
  · intro h
    by_contra ne
    rcases lt_or_gt_of_ne ne with lt | gt
    · exact (ht' _ lt).not_ge (hm _ (hw'.trans hc))
    · apply (ht _ gt).not_ge
      by_cases l : select r D ≤ c
      · exact hm' _ l
      · exact h _ (by omega) hw

/-- If every vector with multiple bodies loses strictly to one feasible
common depth, the capped scan optimizes over *all* vectors. -/
theorem single_body_optimal (p : Prices) (a : Predictor) (S : Fin N → ℕ → ℝ)
    (h : D < B) (hn : 0 < N) (fits : N ≤ B)
    (cert : ∀ d : Fin N → ℕ, (∀ i, d i ≤ D) → 2 ≤ groups B D d →
      ∃ j ≤ min D (B / N - 1), spread p a B D S d (flat N j) <
        p.base * advantage B D S d (flat N j)) :
    let r := fun j => rate p a B D S (flat N j)
    let w := select r (min D (B / N - 1))
    groups B D (flat N w) = 1 ∧
      ∀ d : Fin N → ℕ, (∀ i, d i ≤ D) → rate p a B D S d ≤ r w := by
  intro r w
  obtain ⟨hw, hm, _⟩ := select_spec r (min D (B / N - 1))
  obtain ⟨hd, hc⟩ := le_min_iff.mp hw
  refine ⟨(one_body_iff h hd hn).mpr ⟨fits, hc⟩, ?_⟩
  intro d valid
  by_cases many : 2 ≤ groups B D d
  · obtain ⟨j, hj, better⟩ := cert d valid many
    exact ((dominance_iff p a B D S h hn valid
      (u := flat N j) (fun _ => (le_min_iff.mp hj).1)).mpr better).le.trans (hm j hj)
  let i : Fin N := ⟨0, hn⟩
  have eq : d = flat N (d i) := by
    funext j
    exact of_not_not fun ne => many (fragmentation h valid j i ne)
  have pos := groups_pos h hn valid
  have one : groups B D (flat N (d i)) = 1 := by rw [← eq]; omega
  exact (congrArg (rate p a B D S) eq).le.trans
    (hm _ (le_min (valid i) ((one_body_iff h (valid i) hn).mp one).2))

/-- A higher load with a smaller feasible interval and decreasing differences
can only move the smallest maximizer down. -/
theorem load_scaling (lo hi : ℕ → ℝ) {c : ℕ} (hc : c ≤ D)
    (sub : ∀ i j, i < j → j ≤ c → hi j - hi i ≤ lo j - lo i) :
    select hi c ≤ select lo D := by
  obtain ⟨hw, _, ht⟩ := select_spec hi c
  by_contra! h
  linarith [ht _ h, (select_spec lo D).2.1 _ (hw.trans hc), sub _ _ h hw]

/-- Adjacent comparisons retain all body and predictor cliffs in the prices.
Here p is first-hop survival and q is conditional second-hop survival. -/
theorem crossovers {t₀ t₁ t₂ p q : ℝ} (a : 0 < t₀) (b : 0 < t₁) (c : 0 < t₂)
    (hp : 0 < p) :
    ((1 + p) / t₁ < 1 / t₀ ↔ p < (t₁ - t₀) / t₀) ∧
    ((1 + p + p * q) / t₂ < (1 + p) / t₁ ↔
      q < (1 + p) * (t₂ - t₁) / (p * t₁)) := by
  rw [div_lt_div_iff₀ b a, lt_div_iff₀ a, div_lt_div_iff₀ c b, lt_div_iff₀ (mul_pos hp b)]
  constructor <;> constructor <;> intro <;> linarith

theorem geometric_threshold {p δ : ℝ} (hp : 0 ≤ p) (hδ : 0 ≤ δ) :
    p ^ 2 < (1 + p) * δ ↔ p < (δ + Real.sqrt (δ ^ 2 + 4 * δ)) / 2 := by
  have h := Real.sqrt_nonneg (δ ^ 2 + 4 * δ)
  have e := Real.sq_sqrt (show 0 ≤ δ ^ 2 + 4 * δ by positivity)
  constructor
  · intro lt
    by_contra! ge
    nlinarith [mul_self_le_mul_self h (show Real.sqrt (δ ^ 2 + 4 * δ) ≤ 2 * p - δ by linarith)]
  · intro lt
    have low : δ ≤ Real.sqrt (δ ^ 2 + 4 * δ) := by nlinarith
    have pos : 0 < 2 * p - δ + Real.sqrt (δ ^ 2 + 4 * δ) := by
      by_contra! ge
      have he : δ = Real.sqrt (δ ^ 2 + 4 * δ) := by linarith
      nlinarith
    nlinarith [mul_pos pos (show 0 < δ + Real.sqrt (δ ^ 2 + 4 * δ) - 2 * p by linarith)]

end Selection

section Renewal

variable {H L : ℕ}

/-- A finite expansion into decision histories (including time and any
randomization), then outcomes. Weights may include a predictable stopping
indicator. The bound is for total expected progress per expected time. -/
theorem predictable_renewal (e t : ℕ → ℝ) (ht : ∀ j ≤ D, 0 < t j)
    (mass : Fin H → ℝ) (hm : ∀ h, 0 ≤ mass h) (choice : Fin H → ℕ)
    (feasible : ∀ h, choice h ≤ D) (law reward : Fin H → Fin L → ℝ)
    (stationary : ∀ h, ∑ x, law h x * reward h x = e (choice h)) :
    let r := fun j => e j / t j
    let best := r (select r D)
    (∑ h, mass h * ∑ x, law h x * reward h x) ≤ best * ∑ h, mass h * t (choice h) := by
  intro r best
  rw [mul_sum]
  apply sum_le_sum
  intro h _
  rw [stationary, mul_left_comm best]
  exact mul_le_mul_of_nonneg_left
    ((div_le_iff₀ (ht _ (feasible h))).mp ((select_spec r D).2.1 _ (feasible h))) (hm h)

/-- Conditional survival calibration suffices. No independence across seats is needed. -/
theorem conditional_progress (S : Fin N → ℕ → ℝ) (w : Fin L → ℝ) (hw : ∑ x, w x = 1)
    (X : Fin L → Fin N → ℕ) (d : Fin N → ℕ)
    (cal : ∀ i t, t < d i → ∑ x, (if t < X x i then w x else 0) = S i (t + 1)) :
    (∑ x, w x * ∑ i, (1 + (min (X x i) (d i) : ℕ) : ℝ)) = progress S d := by
  simp only [mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  have tail (y j : ℕ) (v : ℝ) :
      v * (min y j : ℕ) = ∑ t ∈ range j, if t < y then v else 0 := by
    induction j with
    | zero => simp
    | succ j ih =>
      rw [sum_range_succ, ← ih]
      split
      · rename_i h
        rw [min_eq_right h, min_eq_right (by omega), Nat.cast_add, Nat.cast_one, mul_add, mul_one]
      · rename_i h
        rw [min_eq_left (by omega), min_eq_left (by omega), add_zero]
  simp only [mul_add, mul_one, tail, sum_add_distrib, hw, yieldAt]
  rw [sum_comm (s := univ) (t := range (d i))]
  exact congrArg (1 + ·) (sum_congr rfl fun t ht => cal i t (mem_range.mp ht))

theorem attained (e t : ℕ → ℝ) (ht : ∀ j ≤ D, 0 < t j) :
    let r := fun j => e j / t j
    let w := select r D
    (∀ j ≤ D, e j - r w * t j ≤ 0) ∧ e w - r w * t w = 0 := by
  intro r w
  have spec := select_spec r D
  exact ⟨(dinkelbach e t ht w).mp spec.2.1, sub_eq_zero.mpr (div_mul_cancel₀ _ (ht _ spec.1).ne').symm⟩

end Renewal

section Feedback

/-- Both the value and the rollback bit belong to the virtual c-round. -/
theorem censoring_trichotomy (X c d : ℕ) :
    let A := min X d
    min A c ≤ c ∧
    (c ≤ d → min A c = min X c) ∧
    (d < c → A < d → A = X ∧ X < c) ∧
    (d < c → A = d → d ≤ X ∧
      min d d = A ∧ min c d = A ∧ min d c ≠ min c c) ∧
    ((∀ y, min y d = A → min y c = min X c) ↔ ¬ (d < c ∧ A = d)) := by
  intro A
  dsimp [A]
  refine ⟨by omega, by intros; omega, by intros; omega, by intros; omega, ?_⟩
  constructor
  · intro all
    have := all d
    have := all c
    omega
  · intro h y eq
    omega

theorem virtual_window (X c d : ℕ) :
    let A := min X d
    let v := min A c
    v ≤ c ∧ (v < c ↔ A < c) ∧ (¬ (d < c ∧ A = d) → v = min X c) := by
  dsimp
  omega

/-- Observed passes and risks agree exactly with the latent trials exposed
by the chosen depths, even when those depths vary across every record. -/
theorem risk_pass_exact {ι : Type} [Fintype ι] (w d X : ι → ℕ) (j : ℕ) :
    let A := fun i => min (X i) (d i)
    atRisk w d A j = atRisk w d X j ∧ passes w d A j = passes w d X j := by
  dsimp only [atRisk, passes]
  constructor <;> apply sum_congr rfl <;> intro i _ <;> split_ifs <;> omega

theorem zero_feedback {ι : Type} [Fintype ι] (w X : ι → ℕ) (j : ℕ) :
    atRisk w (fun _ => 0) X j = 0 ∧ passes w (fun _ => 0) X j = 0 := by
  simp [atRisk, passes]

/-- The fifth pass counter can be recovered from cumulative accepted drafts. -/
theorem pass_compression {ι : Type} [Fintype ι] (d A : ι → ℕ)
    (ha : ∀ x, A x ≤ d x) (hd : ∀ x, d x ≤ 5) :
    (∑ x, A x) = (∑ j ∈ range 4, passes (fun _ => 1) d A j) +
      passes (fun _ => 1) d A 4 := by
  rw [← sum_range_succ]
  unfold passes
  rw [sum_comm]
  apply sum_congr rfl
  intro x _
  have := ha x
  have := hd x
  simp only [sum_range_succ, sum_range_zero]
  split_ifs <;> omega

/-- Predictable exposure and a common conditional continuation probability
give an unbiased estimating equation across histories. -/
theorem unbiased_score {H L : ℕ} (mass : Fin H → ℝ) (law : Fin H → Fin L → ℝ)
    (d : Fin H → ℕ) (X : Fin H → Fin L → ℕ) (j : ℕ) (p : ℝ)
    (cal : ∀ h, j < d h →
      (∑ x, if j < X h x then law h x else 0) =
        p * ∑ x, if j ≤ X h x then law h x else 0) :
    (∑ h, mass h * ∑ x, if j < d h ∧ j < min (X h x) (d h) then law h x else 0) =
      p * ∑ h, mass h * ∑ x, if j < d h ∧ j ≤ min (X h x) (d h) then law h x else 0 := by
  rw [mul_sum]
  apply sum_congr rfl
  intro h _
  by_cases e : j < d h
  · simp only [e, lt_min_iff, le_min_iff, e.le, and_true, true_and, cal h e, mul_left_comm p]
  · simp [e]

/-- Stop exposing after the first success, else try a second fair coin.
Expected successes / expected risk is 1/2. The expected fitted ratio is 5/8. -/
theorem adaptive_bias :
    ((1 / 2 : ℝ) * 1 + 1 / 4 * 1 + 1 / 4 * 0) =
      1 / 2 * (1 / 2 * 1 + 1 / 4 * 2 + 1 / 4 * 2) ∧
    ((1 / 2 : ℝ) * 1 + 1 / 4 * (1 / 2) + 1 / 4 * 0) = 5 / 8 ∧
    (1 / 2 : ℝ) < 5 / 8 := by norm_num

theorem naive_bias {p : ℝ} (hp : 0 < p) (hu : p < 1) :
    (p + p ^ 2) / 2 < p := by nlinarith

/-- Valid for arbitrary seat-specific histograms of a common exposure depth. -/
theorem batched_histogram (h : Fin N → Fin (D + 1) → ℕ)
    (count : ∀ i, 0 < ∑ j, h i j) (hk : k ≤ D) :
    let S := fun i => kaplanMeier (atRisk (h i) (fun _ => D) Fin.val)
      (passes (h i) (fun _ => D) Fin.val)
    progress S (flat N k) = ∑ i, (histExpectedProgress (h i) k : ℝ) / ↑(∑ j, h i j) := by
  intro S
  apply sum_congr rfl
  intro i _
  rw [flat, yieldAt, hist_double_sum, Nat.cast_add, add_div,
    div_self (show (↑(∑ j, h i j) : ℝ) ≠ 0 by exact_mod_cast (count i).ne'),
    Nat.cast_sum (f := fun t => histSurvival (h i) (t + 1)), sum_div]
  exact congrArg (1 + ·) (sum_congr rfl fun t ht =>
    km_single_depth (h i) (count i) ((mem_range.mp ht).trans_le hk))

/-- A continuation can be a smoothed fitted tail or the sharp IFR envelope.
Unexposed factors cannot influence the supported part. -/
def extend (p : ℕ → ℝ) (d : ℕ) (q : ℝ) (j : ℕ) : ℝ := if j < d then p j else q

theorem continuation (p : ℕ → ℝ) (d k : ℕ) (q : ℝ) :
    survival (extend p d q) k = survival p (min d k) * q ^ (k - d) := by
  by_cases h : k ≤ d
  · rw [min_eq_right h, Nat.sub_eq_zero_of_le h, pow_zero, mul_one]
    exact prod_congr rfl fun j hj => ite_eq_left ((mem_range.mp hj).trans_le h)
  have e : d ≤ k := by omega
  rw [min_eq_left e]
  unfold survival
  conv_lhs => rw [← Nat.add_sub_of_le e, prod_range_add]
  congr 1
  · exact prod_congr rfl fun j hj => ite_eq_left (mem_range.mp hj)
  · simp [extend]

theorem batch_ifr (p : Fin N → ℕ → ℝ) (d : Fin N → ℕ) (hd : ∀ i, 0 < d i)
    (hp : ∀ i j, 0 ≤ p i j) (hi : ∀ i, Antitone (p i)) (k : ℕ) :
    progress (fun i => survival (p i)) (flat N k) ≤
      progress (fun i => survival (extend (p i) (d i) (p i (d i - 1)))) (flat N k) := by
  apply sum_le_sum
  intro i _
  apply add_le_add le_rfl
  apply sum_le_sum
  intro t _
  dsimp only
  rw [continuation]
  by_cases h : d i ≤ t + 1
  · rw [min_eq_left h]
    exact ifr_envelope (hp i) (hi i) (hd i) h
  · simp [min_eq_right (le_of_not_ge h), Nat.sub_eq_zero_of_le (le_of_not_ge h)]

end Feedback

section Likelihood

/-- Bernoulli likelihood, including endpoints and unobserved coordinates. -/
def likelihood (n s : ℕ) (q : ℝ) := q ^ s * (1 - q) ^ (n - s)

private theorem log_likelihood {n s : ℕ} (h : s ≤ n) {q : ℝ} (a : 0 < q) (b : q < 1) :
    Real.log (likelihood n s q) = blockLL n s q := by
  rw [likelihood, Real.log_mul (pow_ne_zero _ a.ne') (pow_ne_zero _ (sub_pos.mpr b).ne'),
    Real.log_pow, Real.log_pow, Nat.cast_sub h, blockLL]

theorem bernoulli_fit {n s : ℕ} (h : s ≤ n) {q : ℝ} (a : 0 ≤ q) (b : q ≤ 1) :
    likelihood n s q ≤ likelihood n s (s / (n : ℝ)) := by
  by_cases z : s = 0
  · simpa [z, likelihood] using pow_le_one₀ (sub_nonneg.mpr b) (sub_le_self (1 : ℝ) a) (n := n)
  have hs := Nat.pos_of_ne_zero z
  have hn := hs.trans_le h
  have hn' : (0 : ℝ) < n := by positivity
  by_cases full : s = n
  · simpa [full, likelihood, div_self hn'.ne'] using pow_le_one₀ a b (n := n)
  have lt : s < n := by omega
  have pos : 0 < s / (n : ℝ) := by positivity
  have less : s / (n : ℝ) < 1 := (div_lt_one hn').mpr (by exact_mod_cast lt)
  have rem := sub_pos.mpr less
  have good : 0 < likelihood n s (s / (n : ℝ)) := by unfold likelihood; positivity
  rcases a.eq_or_lt with eq | a
  · simpa [← eq, likelihood, zero_pow z] using good.le
  rcases b.eq_or_lt with eq | b
  · simpa [eq, likelihood, zero_pow (show n - s ≠ 0 by omega)] using good.le
  have positive : 0 < likelihood n s q := mul_pos (by positivity) (pow_pos (sub_pos.mpr b) _)
  rw [← Real.log_le_log_iff positive good, log_likelihood h a b, log_likelihood h pos less]
  have fit := (npmle_unique (D := 1) (fun _ => n) (fun _ => s) (fun _ => q)
    (fun _ _ => ⟨hs, lt⟩) (fun _ _ => ⟨a, b⟩)).1
  simpa [logLikelihood] using fit

/-- Conditional likelihood for one prefix, grouped by hop. A final success
at the cap contributes no failure factor. -/
def factor (d A j : ℕ) (q : ℝ) : ℝ :=
  (if j < d ∧ j < A then q else 1) * (if A = j ∧ j < d then 1 - q else 1)

variable {ι : Type} [Fintype ι]

theorem likelihood_factorization (d A : ι → ℕ) (D : ℕ) (q : ℕ → ℝ) :
    (∏ i, ∏ j ∈ range D, factor (d i) (A i) j (q j)) =
      ∏ j ∈ range D, likelihood (atRisk (fun _ => 1) d A j) (passes (fun _ => 1) d A j) (q j) := by
  rw [prod_comm]
  apply prod_congr rfl
  intro j _
  rw [likelihood, risk_decomposition, Nat.add_sub_cancel_left, passes, ← prod_pow_eq_pow_sum,
    ← prod_pow_eq_pow_sum, ← prod_mul_distrib]
  apply prod_congr rfl
  intro i _
  unfold factor
  split_ifs <;> simp

/-- Exact unconstrained product-limit NPMLE over the closed cube. Zero over
zero is one choice on unidentified coordinates. -/
theorem mixed_npmle (d A : ι → ℕ) (D : ℕ) (q : ℕ → ℝ)
    (hq : ∀ j < D, 0 ≤ q j ∧ q j ≤ 1) :
    let n := atRisk (fun _ => 1) d A
    let s := passes (fun _ => 1) d A
    let p := fun j => s j / (n j : ℝ)
    (∀ j, 0 ≤ p j ∧ p j ≤ 1) ∧
    (∀ m, survival p m = kaplanMeier n s m) ∧
    (∏ i, ∏ j ∈ range D, factor (d i) (A i) j (q j)) ≤
      ∏ i, ∏ j ∈ range D, factor (d i) (A i) j (p j) := by
  intro n s p
  have h (j : ℕ) : s j ≤ n j := by
    unfold n s
    rw [risk_decomposition]
    omega
  refine ⟨?_, fun _ => rfl, ?_⟩
  · intro j
    exact ⟨by unfold p; positivity, div_le_one_of_le₀ (by exact_mod_cast h j) (by positivity)⟩
  rw [likelihood_factorization, likelihood_factorization]
  apply prod_le_prod₀
  · intro j hj
    obtain ⟨a, b⟩ := hq j (mem_range.mp hj)
    exact mul_nonneg (pow_nonneg a _) (pow_nonneg (sub_nonneg.mpr b) _)
  · intro j hj
    obtain ⟨a, b⟩ := hq j (mem_range.mp hj)
    exact bernoulli_fit (h j) a b

end Likelihood

section Exploration

/-- Zero is known exactly. A valid optimistic upper bound on a strictly
profitable positive arm excludes zero at this decision. -/
theorem optimistic_nonzero (r u : ℕ → ℝ) (zero : u 0 = r 0) (hk : k ≤ D)
    (cover : r k ≤ u k) (gain : r 0 < r k) : 0 < select u D := by
  by_contra! h
  have := (select_spec u D).2.1 k hk
  rw [Nat.eq_zero_of_le_zero h, zero] at this
  exact gain.not_ge (cover.trans this)

/-- Direct observations of depth j strictly before decision t. -/
def plays (a : ℕ → ℕ) (t j : ℕ) := #{i ∈ range t | a i = j}

private theorem plays_succ (a : ℕ → ℕ) (t j : ℕ) :
    plays a (t + 1) j = plays a t j + if a t = j then 1 else 0 := by
  by_cases e : a t = j <;> simp [plays, range_add_one, filter_insert, e]

/-- On simultaneous coverage, a suboptimal depth is played at most M times
if its upper error drops strictly below the gap after M direct observations.
M can depend on the horizon for an anytime confidence bound. -/
theorem ucb_visits (r : ℕ → ℝ) (U : ℕ → ℕ → ℝ) (M H : ℕ) (j : ℕ)
    (cover : ∀ t < H, r (select r D) ≤ U t (select r D))
    (tight : ∀ t < H, M ≤ plays (fun i => select (U i) D) t j →
      U t j - r j < r (select r D) - r j) :
    plays (fun i => select (U i) D) H j ≤ M := by
  let a := fun i => select (U i) D
  have bound (t : ℕ) (ht : t ≤ H) : plays a t j ≤ M := by
    induction t with
    | zero => simp [plays]
    | succ t ih =>
      have h := ih (by omega)
      rw [plays_succ]
      split
      · rename_i e
        by_contra! bad
        have small := tight t ht (by change M ≤ plays a t j; omega)
        have best := (select_spec (U t) D).2.1 _ (select_spec r D).1
        change U t (select r D) ≤ U t (a t) at best
        rw [e] at best
        linarith [cover t ht]
      · omega
  exact bound H le_rfl

/-- Total renewal surplus loss, bounded by the finite sum of per-depth
sample budgets times the corresponding surplus gaps. -/
theorem finite_regret (r time : ℕ → ℝ) (U : ℕ → ℕ → ℝ) (M : ℕ → ℕ) (H : ℕ)
    (ht : ∀ j ≤ D, 0 ≤ time j)
    (cover : ∀ t < H, r (select r D) ≤ U t (select r D))
    (tight : ∀ j ≤ D, r j < r (select r D) → ∀ t < H,
      M j ≤ plays (fun i => select (U i) D) t j →
      U t j - r j < r (select r D) - r j) :
    let a := fun t => select (U t) D
    let loss := fun j => (r (select r D) - r j) * time j
    ∑ t ∈ range H, loss (a t) ≤ ∑ j ∈ range (D + 1), (M j : ℝ) * loss j := by
  intro a loss
  have count (j : ℕ) : (plays a H j : ℝ) * loss j =
      ∑ t ∈ range H, if a t = j then loss j else 0 := by
    rw [← sum_filter]
    simp [plays]
  calc
    _ = ∑ j ∈ range (D + 1), (plays a H j : ℝ) * loss j := by
      simp_rw [count]
      rw [sum_comm]
      apply sum_congr rfl
      intro t _
      have ha : a t < D + 1 := Nat.lt_succ_of_le (select_spec (U t) D).1
      simp [ha]
    _ ≤ _ := by
      apply sum_le_sum
      intro j hj
      have h := Nat.le_of_lt_succ (mem_range.mp hj)
      rcases ((select_spec r D).2.1 j h).eq_or_lt with eq | lt
      · simp [loss, eq]
      exact mul_le_mul_of_nonneg_right
        (by exact_mod_cast ucb_visits r U (M j) H j cover (tight j h lt))
        (mul_nonneg (sub_nonneg.mpr lt.le) (ht j h))

/-- A fallback probe clock on committed eligible steps. Probes occur at
4, 16, 36, ... independently of draft feedback. -/
def probes (H : ℕ) := ((range H).image fun i => 4 * (i + 1) ^ 2).filter (· ≤ H)

theorem probe_after (a : ℕ → ℕ) (h : ∀ i, 0 < a (4 * (i + 1) ^ 2)) (t : ℕ) :
    ∃ u > t, 0 < a u :=
  ⟨4 * (t + 1) ^ 2, by nlinarith, h t⟩

theorem probe_budget (H m : ℕ) (bound : H < 4 * (m + 1) ^ 2) :
    (probes H).card ≤ m := by
  have sub : probes H ⊆ (range m).image (fun i => 4 * (i + 1) ^ 2) := by
    intro x hx
    obtain ⟨hx, le⟩ := mem_filter.mp hx
    obtain ⟨i, _, rfl⟩ := mem_image.mp hx
    refine mem_image.mpr ⟨i, mem_range.mpr ?_, rfl⟩
    by_contra! h
    nlinarith [Nat.pow_le_pow_left (Nat.succ_le_succ h) 2]
  exact (card_le_card sub).trans (card_image_le.trans (card_range m).le)

end Exploration

section Application

/-- A larger batch can also satisfy multiplicative decreasing differences
(equivalently, submodularity of log rate for positive rates). -/
theorem multiplicative_scaling (lo hi : ℕ → ℝ) {c : ℕ} (hc : c ≤ D)
    (hp : ∀ j ≤ D, 0 < lo j) (hq : ∀ j ≤ c, 0 ≤ hi j)
    (sub : ∀ i j, i < j → j ≤ c → hi j * lo i ≤ lo j * hi i) :
    select hi c ≤ select lo D := by
  obtain ⟨hw, _, ht⟩ := select_spec hi c
  obtain ⟨hw', hm, _⟩ := select_spec lo D
  by_contra! h
  have bad := mul_lt_mul_of_pos_right (ht _ h) (hp _ hw')
  exact bad.not_ge ((sub _ _ h hw).trans (by
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_left (hm _ (hw.trans hc)) (hq _ (h.le.trans hw))))

/-- A fixed common survivor law is not required for the scan. All locked
seats enter both the reward and the body ledger at their actual depths. -/
theorem dynamic_optimum (p : Prices) (a : Predictor) (S : Fin N → ℕ → ℝ)
    (move : Fin N → Bool) (fixed : Fin N → ℕ) (C : ℕ)
    (h : D < B) (hn : 0 < N) (hc : C ≤ D) (hf : ∀ i, fixed i ≤ D) :
    let f := assign move fixed
    let r := fun j => rate p a B D S (f j)
    let w := select r C
    w ≤ C ∧ (∀ j ≤ C, r j ≤ r w) ∧
      (∀ j ≤ C, progress S (f j) - r w * stepTime p a B D (f j) ≤ 0) := by
  intro f r w
  have spec := select_spec r C
  refine ⟨spec.1, spec.2.1, ?_⟩
  apply (dinkelbach (fun j => progress S (f j)) (fun j => stepTime p a B D (f j)) ?_ w).mp spec.2.1
  intro j hj
  refine step_positive p a h hn (fun i => ?_)
  dsimp only [f, assign]
  split
  · exact hj.trans hc
  · exact hf i

/-- Replace just the affected target group in the locked ledger. -/
theorem group_update (n : ℕ → ℕ) (m : ℕ) (hk : k ≤ D) (B : ℕ) :
    (∑ j ∈ range (D + 1), bodies (n j + if j = k then m else 0) (B / (j + 1))) +
      bodies (n k) (B / (k + 1)) =
    (∑ j ∈ range (D + 1), bodies (n j) (B / (j + 1))) +
      bodies (n k + m) (B / (k + 1)) := by
  have h := mem_range.mpr (Nat.lt_succ_of_le hk)
  rw [← add_sum_erase _ _ h, ← add_sum_erase _ (fun j => bodies (n j) (B / (j + 1))) h]
  have eq : (∑ j ∈ (range (D + 1)).erase k,
      bodies (n j + if j = k then m else 0) (B / (j + 1))) =
      ∑ j ∈ (range (D + 1)).erase k, bodies (n j) (B / (j + 1)) :=
    sum_congr rfl fun j hj => by simp [(mem_erase.mp hj).1]
  rw [eq, ite_eq_left rfl]
  ac_rfl

/-- One prefix scan also suffices to price the predictor. -/
theorem hop_update (p : Prices) (w : ℕ) (m : ℕ → ℕ) (n k : ℕ) :
    (∑ t ∈ range (k + 1), (fee p w (m t + n) - fee p w (m t))) =
    (∑ t ∈ range k, (fee p w (m t + n) - fee p w (m t))) +
      (fee p w (m k + n) - fee p w (m k)) := sum_range_succ _ _

/-- Strict cross products preserve the selected ratio and its tie order.
The Q20 scale cancels. -/
theorem device_compare (x y u v : ℕ) (hu : 0 < u) (hv : 0 < v) :
    ((x : ℝ) / 2 ^ 20 / u < (y : ℝ) / 2 ^ 20 / v ↔ x * v < y * u) := by
  rw [div_lt_div_iff₀ (by positivity) (by positivity), div_mul_eq_mul_div, div_mul_eq_mul_div,
    div_lt_div_iff_of_pos_right (by positivity)]
  norm_cast

/-- A conservative bound using at most 64 target forwards and 320 drafting
requests, each of which may need an entire predictor forward. -/
theorem device_limits {e t : ℕ} (he : e ≤ 64 * 6 * 2 ^ 20)
    (ht : t ≤ 64 * 14026 + 384 * 3053 + 320 * (1200 + 1608)) :
    e < 2 ^ 32 ∧ t < 2 ^ 32 ∧ e * t < 2 ^ 64 := by
  exact ⟨by omega, by omega, lt_of_le_of_lt (Nat.mul_le_mul he ht) (by decide)⟩

/-- A sufficient certificate requiring only an upper bound on the competing
progress and a lower bound on its non-launch cost. -/
theorem two_body_bound {b e u x y upper lower g : ℝ}
    (hb : 0 < b) (he : 0 < e) (hu : u ≤ upper) (hg : 2 ≤ g)
    (hx : 0 ≤ x) (hy : lower ≤ y) (pos : 0 < b * g + y)
    (test : upper * (b + x) < e * (2 * b + lower)) :
    u / (b * g + y) < e / (b + x) := by
  rw [div_lt_div_iff₀ pos (by positivity)]
  exact (mul_le_mul_of_nonneg_right hu (by positivity)).trans_lt
    (test.trans_le (mul_le_mul_of_nonneg_left (by nlinarith) he.le))

/-- No single-body representative exists beyond B. Even a busy system
may prefer positive depth when two zero-depth bodies are already necessary. -/
theorem overload_example :
    groups 8 1 (flat 9 0) = 2 ∧ groups 8 1 (flat 9 1) = 3 ∧
      (9 : ℝ) / (2 * 22 + 90) < 18 / (3 * 22 + 180 + 9) := by
  rw [homogeneous_groups (by decide) (by decide), homogeneous_groups (by decide) (by decide)]
  norm_num [bodies, MTPTileAndThroughput.passes]

/-- Extra regret for the square probe clock, added to any exploitation
bound. The budget is per clock. -/
theorem probe_regret (loss : ℕ → ℝ) (H m : ℕ) (bound : H < 4 * (m + 1) ^ 2)
    {L : ℝ} (hl : 0 ≤ L) (cap : ∀ i ∈ probes H, loss i ≤ L) :
    ∑ i ∈ probes H, loss i ≤ m * L := by
  apply (sum_le_sum cap).trans
  rw [sum_const, nsmul_eq_mul]
  exact mul_le_mul_of_nonneg_right (by exact_mod_cast probe_budget H m bound) hl

end Application

end

/-- Executable scan for the integer progress and time ledgers. -/
def integerScan (e t : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | j + 1 =>
    let w := integerScan e t j
    if e w * t (j + 1) < e (j + 1) * t w then j + 1 else w

section Driver

/-- Exact refinement of the real optimizer for the scores actually stored. -/
theorem integer_scan_exact (e t : ℕ → ℕ) (ht : ∀ j ≤ D, 0 < t j) :
    integerScan e t D = select (fun j => (e j : ℝ) / 2 ^ 20 / t j) D := by
  induction D with
  | zero => rfl
  | succ D ih =>
    have small (j : ℕ) (hj : j ≤ D) := ht j (by omega)
    have le := (select_spec (fun j => (e j : ℝ) / 2 ^ 20 / t j) D).1
    rw [integerScan, select, ih small]
    simp only [device_compare _ _ _ _ (small _ le) (ht _ le_rfl)]

/-- Load reduces the feasible interval when a single body is required. -/
theorem cap_antitone (B D : ℕ) {n m : ℕ} (hn : 0 < n) (hm : n ≤ m) :
    min D (B / m - 1) ≤ min D (B / n - 1) := by
  apply min_le_min le_rfl
  exact Nat.sub_le_sub_right (Nat.div_le_div_left hm hn) _

/-- Sharp test against *any* overflowing homogeneous depth. This still
applies when zero is the only possible one-body replacement. -/
theorem load_cap_strict (p : Prices) (a : Predictor) (S : Fin N → ℕ → ℝ)
    (h : D < B) (hn : 0 < N) (fits : N ≤ B) {j : ℕ} (hj : j ≤ min D (B / N - 1))
    (hk : k ≤ D) (overflow : B < N * (k + 1)) :
    let u := flat N j
    let d := flat N k
    let g := bodies N (B / (k + 1))
    2 ≤ g ∧ (rate p a B D S d < rate p a B D S u ↔
      spread p a B D S d u < p.base * (progress S u * g - progress S d)) := by
  intro u d g
  obtain ⟨valid, cap⟩ := le_min_iff.mp hj
  have one : groups B D u = 1 := (one_body_iff h valid hn).mpr ⟨fits, cap⟩
  have many : groups B D d = g := homogeneous_groups h hk
  refine ⟨many ▸ (overflow_iff h hk).mpr overflow, ?_⟩
  rw [dominance_iff p a B D S h hn (d := d) (u := u) (fun _ => hk) (fun _ => valid),
    advantage, one, many, Nat.cast_one, mul_one]

/-- Physical rows after publishing the individual prefix, then the rest,
then truncating, agree with the unsplit commit. -/
theorem publication_prefix (rows d c a : ℕ) (ha : a ≤ d) :
    let first := min a c + 1
    let rest := d + 1 - first
    first ≤ c + 1 ∧ rows + first + rest = rows + (d + 1) ∧
      min (rows + first + rest) (rows + a + 1) = rows + a + 1 := by
  dsimp
  omega

/-- The first risk count is exactly the existing number of nonzero rounds. -/
theorem first_risk (d A : Fin N → ℕ) :
    atRisk (fun _ => 1) d A 0 = #{i | 0 < d i} := by
  simp [atRisk]

/-- The smoothed factor is the likelihood fit after adding four passes and
one (inline) or two (block) failures. It is a prior-dependent estimate. -/
theorem beta_tail {n s f : ℕ} (h : s ≤ n) {q : ℝ} (a : 0 ≤ q) (b : q ≤ 1) :
    likelihood (n + 4 + f) (s + 4) q ≤
      likelihood (n + 4 + f) (s + 4) (((s : ℝ) + 4) / (n + 4 + f : ℝ)) := by
  simpa using bernoulli_fit (n := n + 4 + f) (s := s + 4) (by omega) a b

end Driver

end MLResearch.MTPContinuousBatchingOptimality
