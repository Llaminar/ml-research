/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.MTPGdnEpochTree
import MLResearch.Common
import Mathlib.Analysis.Real.Sqrt

/-! # Batched draft levels, optimal stopping and channel-striped collectives -/

namespace MLResearch.QFNZeroULPBatchTreeBellmanAndStripeOverlap

open Finset

/-! ## A. Draft levels and prefix verification -/

/-- Serial minus batched weight traffic for a list of nonempty level widths. -/
theorem level_byte_saving (widths : List ℕ) (live : ∀ w ∈ widths, 1 ≤ w) (bytes : ℕ) :
    widths.length ≤ widths.sum ∧
    widths.sum * bytes - widths.length * bytes = (widths.sum - widths.length) * bytes := by
  constructor
  · induction widths with
    | nil => simp
    | cons w ws ih =>
      have hw := live w (by simp)
      have ht := ih (fun x hx => live x (by simp [hx]))
      simp only [List.length_cons, List.sum_cons]
      omega
  · exact (Nat.sub_mul ..).symm

/-- The ratio of weight reads is exactly nodes per level for a positive sweep size. -/
theorem sweep_ratio (widths : List ℕ) (b : ℝ) (hb : 0 < b) :
    ((widths.sum : ℝ) * b) / (widths.length * b) = widths.sum / (widths.length : ℝ) := by
  exact mul_div_mul_right _ _ hb.ne'

/-- Four binary levels use fifteen candidate rows plus the condition row. -/
theorem fifteen_node_bucket :
    ([1, 2, 4, 8] : List ℕ).sum + 1 = 16 ∧
    ([1, 2, 4, 8] : List ℕ).length = 4 ∧ (15 : ℚ) / 4 = 3.75 ∧
    (5.39 : ℚ) * 4 / 15 = 539 / 375 := by norm_num

/-- Bonus-inclusive expected progress for a full tree with the same offered masses at each parent. -/
def uniformReward {w : ℕ} (q : Fin w → ℝ) : ℕ → ℝ
  | 0 => 1
  | h + 1 => 1 + ∑ i, q i * uniformReward q h

/-- Summing over all offered children at every parent gives the truncated geometric law. -/
theorem uniform_tree_length {w : ℕ} (q : Fin w → ℝ) (h : ℕ) (hlt : ∑ i, q i < 1) :
    uniformReward q h = (1 - (∑ i, q i) ^ (h + 1)) / (1 - ∑ i, q i) := by
  apply (eq_div_iff (sub_ne_zero.mpr (ne_of_gt hlt))).2
  induction h with
  | zero => simp [uniformReward]
  | succ h ih =>
    rw [uniformReward, ← Finset.sum_mul, add_mul, one_mul, mul_assoc, ih, pow_succ]
    ring

/-- Exact cost margin for beating a serial chain sharing the verifier bucket. -/
theorem tree_rate_crossover (et ec cb cs v g : ℝ) (h d : ℕ)
    (hc : 0 < d * cs + v) (ht : 0 < h * cb + v + g) :
    ec / (d * cs + v) < et / (h * cb + v + g) ↔
      ec * g < et * (d * cs + v) - ec * (h * cb + v) := by
  rw [div_lt_div_iff₀ hc ht]
  constructor <;> intro H <;> linarith

/-- IQ1_S microsecond witness with a top-one first level, then three binary forks. -/
theorem four_level_rate_witness :
    ((1 - (3 / 4 : ℚ) ^ 16) / (1 - 3 / 4)) / (15 * 540.4 + 16114) <
    (1 + (3 / 4) * (1 + 0.95 + 0.95 ^ 2 + 0.95 ^ 3)) /
      (4 * 540.4 + 16114 + 7 * 100) := by norm_num

/-- A prefix-closed tree computes the serial state at each node if every edge executes
the canonical transition on its own parent. Paths are stored newest token first. -/
theorem tree_verifier_exact {Token State : Type*} (tree : Set (List Token))
    (step : Token → State → State) (root : State) (row : List Token → State)
    (base : row [] = root)
    (parent : ∀ t p, t :: p ∈ tree → p ∈ tree)
    (edge : ∀ t p, t :: p ∈ tree → row (t :: p) = step t (row p))
    (path : List Token) (mem : path ∈ tree) : row path = path.foldr step root := by
  induction path with
  | nil => exact base
  | cons t p ih => rw [edge t p mem, ih (parent t p mem), List.foldr_cons]

/-! ## B. Fractional objective and finite-horizon stopping -/

/-- Joint probability of surviving the first d edges, with p indexed from zero. -/
def survival (p : ℕ → ℝ) (d : ℕ) : ℝ := ∏ i ∈ range d, p i

/-- Expected progress includes the guaranteed row at depth zero. -/
def reward (p : ℕ → ℝ) (d : ℕ) : ℝ := ∑ i ∈ range (d + 1), survival p i

/-- Stop payoff at a candidate depth, charging every issued draft hop. -/
def surplus (p v : ℕ → ℝ) (c rate : ℝ) (d : ℕ) : ℝ :=
  reward p d - rate * (d * c + v d)

/-- Both weak and strict rate comparisons transport to surplus comparisons. -/
theorem rate_surplus_sign (e t r : ℝ) (ht : 0 < t) :
    (r ≤ e / t ↔ 0 ≤ e - r * t) ∧ (r < e / t ↔ 0 < e - r * t) := by
  simp [le_div_iff₀ ht, lt_div_iff₀ ht]

/-- A policy attains the best throughput exactly when maximum surplus at that rate is zero. -/
theorem optimal_rate_zero {ι : Type*} (e t : ι → ℝ) (ht : ∀ i, 0 < t i) (r : ℝ) :
    IsGreatest (Set.range fun i => e i / t i) r ↔
      IsGreatest (Set.range fun i => e i - r * t i) 0 := by
  constructor
  · rintro ⟨⟨j, hj⟩, upper⟩
    refine ⟨⟨j, sub_eq_zero.mpr ((div_eq_iff (ht j).ne').mp hj)⟩, ?_⟩
    rintro _ ⟨i, rfl⟩
    exact sub_nonpos.mpr ((div_le_iff₀ (ht i)).mp (upper ⟨i, rfl⟩))
  · rintro ⟨⟨j, hj⟩, upper⟩
    refine ⟨⟨j, (div_eq_iff (ht j).ne').mpr (sub_eq_zero.mp hj)⟩, ?_⟩
    rintro _ ⟨i, rfl⟩
    exact (div_le_iff₀ (ht i)).mpr (sub_nonpos.mp (upper ⟨i, rfl⟩))

/-- The difference of neighboring stop payoffs includes the full verifier price jump. -/
theorem marginal_surplus (p v : ℕ → ℝ) (c r : ℝ) (d : ℕ) :
    surplus p v c r (d+1) - surplus p v c r d =
      survival p d * p d - r * (c + (v (d+1) - v d)) := by
  unfold surplus reward
  rw [sum_range_succ, survival, prod_range_succ]
  simp only [survival, Nat.cast_add, Nat.cast_one]
  ring

/-- Bellman value with the option to stop now or inspect the remaining suffix. -/
def bellman (stop : ℕ → ℝ) (d : ℕ) : ℕ → ℝ
  | 0 => stop d
  | n + 1 => max (stop d) (bellman stop (d + 1) n)

/-- Backward induction attains the greatest stop payoff in the closed horizon. -/
theorem bellman_exact (stop : ℕ → ℝ) (d n : ℕ) :
    IsGreatest (stop '' Set.Icc d (d+n)) (bellman stop d n) := by
  induction n generalizing d with
  | zero => simp [bellman]
  | succ n ih =>
    obtain ⟨⟨j, ⟨lo, hi⟩, hj⟩, bound⟩ := ih (d+1)
    constructor
    · by_cases h : bellman stop (d+1) n ≤ stop d
      · exact ⟨d, ⟨le_rfl, by omega⟩, (max_eq_left h).symm⟩
      · exact ⟨j, ⟨by omega, by omega⟩, hj.trans (max_eq_right (le_of_not_ge h)).symm⟩
    · rintro _ ⟨i, ⟨a, b⟩, rfl⟩
      by_cases he : i = d
      · subst i
        exact le_max_left ..
      · exact le_trans (bound ⟨i, ⟨by omega, by omega⟩, rfl⟩) (le_max_right ..)

/-- Joint survival decreases even when the conditional confidences increase. -/
theorem survival_antitone (p : ℕ → ℝ) (hp : ∀ i, p i ∈ Set.Icc 0 1) :
    Antitone (survival p) := by
  apply antitone_nat_of_succ_le
  intro n
  unfold survival
  rw [prod_range_succ]
  exact mul_le_of_le_one_right (prod_nonneg fun i _ => (hp i).1) (hp n).2

/-- Under convex verifier prices, one nonpositive marginal rules out all longer depths. -/
theorem first_stop_optimal (p v : ℕ → ℝ) (hp : ∀ i, p i ∈ Set.Icc 0 1)
    (convex : Monotone fun i => v (i+1) - v i) (c r : ℝ) (hr : 0 ≤ r) (d : ℕ)
    (halt : survival p d * p d ≤ r * (c + (v (d+1) - v d))) (j : ℕ) (hdj : d ≤ j) :
    surplus p v c r j ≤ surplus p v c r d := by
  induction j, hdj using Nat.le_induction with
  | base => exact le_rfl
  | succ i hi ih =>
    have hs := survival_antitone p hp (Nat.succ_le_succ hi)
    simp only [survival, prod_range_succ] at hs
    have hc := mul_le_mul_of_nonneg_left (add_le_add_right (convex hi) c) hr
    have hm := marginal_surplus p v c r i
    unfold survival at halt hm
    linarith

/-- With positive survival, crossing a positive bucket jump raises the one-step threshold. -/
theorem bucket_cliff (s c jump r p : ℝ) (hs : 0 < s) (hj : 0 < jump) (hr : 0 < r) :
    (s * p ≥ r * (c + jump) ↔ r * (c + jump) / s ≤ p) ∧
    r * c / s < r * (c + jump) / s := by
  rw [div_le_iff₀ hs, div_lt_div_iff_of_pos_right hs]
  constructor
  · rw [mul_comm p s]
  · exact mul_lt_mul_of_pos_left (lt_add_of_pos_right _ hj) hr

/-! ## C. Word layout, producer/peer pipeline and startup accounting -/

/-- Evaluate one channel with an ordered inner reduction per slot, a ten-slot fold
and a logical-peer fold seeded by rank zero. Arithmetic operations act on words. -/
def channelWord {ι : Type*} (term : ι → ℕ → ℕ → ℕ → BitVec 32) (ch : ι)
    (weight : ℕ → ℕ → BitVec 32) (add mul : BitVec 32 → BitVec 32 → BitVec 32)
    (inner extraPeers : ℕ) : BitVec 32 :=
  let rankWord := fun rank => (List.range 10).foldl (fun acc slot =>
    let dot := (List.range inner).foldl (fun a j => add a (term ch rank slot j)) 0
    add acc (mul (weight rank slot) dot)) 0
  (List.range extraPeers).foldl (fun a i => add a (rankWord (i+1))) (rankWord 0)

/-- Reassembling a bijective stripe layout preserves every output word for any word operators. -/
theorem striped_channel_exact {d k : ℕ} {width : Fin k → ℕ}
    (layout : Fin d ≃ (s : Fin k) × Fin (width s))
    (term : Fin d → ℕ → ℕ → ℕ → BitVec 32) (weight : ℕ → ℕ → BitVec 32)
    (add mul : BitVec 32 → BitVec 32 → BitVec 32) (inner peers : ℕ) :
    (fun ch => channelWord (fun ij => term (layout.symm ij)) (layout ch) weight add mul inner peers)
      = (fun ch => channelWord term ch weight add mul inner peers) := by
  funext ch
  simp [channelWord]

/-- Completion of n stripes on one compute engine and one in-order peer engine. -/
def finish (compute peer : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => max (((n+1 : ℕ) : ℝ) * compute) (finish compute peer n) + peer

/-- If compute covers service, the peer engine has no backlog at any producer completion. -/
theorem pipeline_no_backlog (a b : ℝ) (ha : 0 ≤ a) (ready : b ≤ a) (n : ℕ) :
    finish a b (n+1) = (n+1 : ℕ) * a + b := by
  induction n with
  | zero => simp [finish, ha]
  | succ n ih =>
    rw [finish, ih, max_eq_left]
    push_cast
    linarith

/-- Pipeline wall time for positive k with equal stripes. -/
noncomputable def stripeTime (t l s w : ℝ) (k : ℕ) : ℝ := finish (t/k) (l+s+w/k) k

/-- Normalized compute-bound roofline including the final stripe's setup and wire time. -/
theorem covered_roofline (t l s w : ℝ) (k : ℕ) (hk : 0 < k) (ht : 0 ≤ t)
    (ready : l+s+w/k ≤ t/k) : stripeTime t l s w k = t+l+s+w/k := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hk.ne'
  unfold stripeTime
  rw [pipeline_no_backlog _ _ (by positivity) ready]
  field_simp
  ring

/-- Under coverage, the wire saving before incremental setup is (k-1)/k of the wire. -/
theorem hidden_wire_fraction (t l s w : ℝ) (k : ℕ) (hk : 0 < k) (ht : 0 ≤ t)
    (ready : l+s+w/k ≤ t/k) :
    t+l+w - stripeTime t l s w k = ((k:ℝ)-1)/k*w - s := by
  rw [covered_roofline t l s w k hk ht ready]
  field_simp
  ring

/-- Two covered stripes improve on the unstriped projection exactly above the setup price. -/
theorem two_stripe_break_even (t l s w : ℝ) (ht : 0 ≤ t) (ready : l+s+w/2 ≤ t/2) :
    stripeTime t l s w 2 < t+l+w ↔ s < w/2 := by
  rw [covered_roofline t l s w 2 (by decide) ht (by simpa using ready)]
  norm_num
  constructor <;> intro H <;> linarith

/-- Exposed setup-plus-tail budget, for a separate scheduler charging every submission. -/
noncomputable def exposed (s w x : ℝ) : ℝ := x*s + w/x

/-- The continuous budget has a unique positive minimizer at the square-root ratio. -/
theorem continuous_stripe_optimum (s w x : ℝ) (hs : 0 < s) (hw : 0 < w) (hx : 0 < x) :
    let z := Real.sqrt (w/s)
    exposed s w z ≤ exposed s w x ∧ (exposed s w z = exposed s w x ↔ x = z) := by
  let z := Real.sqrt (w/s)
  change exposed s w z ≤ _ ∧ (_ ↔ x = z)
  have hz : 0 < z := Real.sqrt_pos.2 (div_pos hw hs)
  have hz2 : z^2 * s = w := (eq_div_iff hs.ne').mp (Real.sq_sqrt (div_pos hw hs).le)
  have gap : exposed s w x - exposed s w z = s * (x-z)^2 / x := by
    unfold exposed
    rw [← hz2]
    field_simp
    ring
  have nonneg : 0 ≤ s * (x-z)^2 / x := by positivity
  refine ⟨by linarith, ⟨fun eq => ?_, fun eq => eq ▸ rfl⟩⟩
  have zero : s * (x-z)^2 / x = 0 := by linarith
  exact sub_eq_zero.mp (sq_eq_zero_iff.mp ((mul_eq_zero.mp
    ((div_eq_zero_iff.mp zero).resolve_right hx.ne')).resolve_left hs.ne'))

private lemma compare_exposed (s w x y : ℝ) (hx : 0 < x) (hy : 0 < y) :
    exposed s w x ≤ exposed s w y ↔ 0 ≤ (y-x)*(s*x*y-w) := by
  unfold exposed
  constructor <;> intro H <;> field_simp at * <;> nlinarith

/-- An integer stripe count minimizes the exposed budget exactly between its adjacent thresholds. -/
theorem integer_stripe_optimum (s w : ℝ) (hs : 0 < s) (hw : 0 < w) (k : ℕ) (hk : 0 < k) :
    (∀ j : ℕ, 0 < j → exposed s w k ≤ exposed s w j) ↔
      s*k*((k:ℝ)-1) ≤ w ∧ w ≤ s*k*((k:ℝ)+1) := by
  have h : (0:ℝ) < k := by exact_mod_cast hk
  constructor
  · intro optimal
    have hi := (compare_exposed s w k (k+1) h (by positivity)).mp
      (by simpa using optimal (k+1) (by omega))
    refine ⟨?_, by linarith⟩
    by_cases one : k = 1
    · simpa [one] using hw.le
    · have hj : 0 < k-1 := by omega
      have hc : ((k-1:ℕ):ℝ) = (k:ℝ)-1 := by rw [Nat.cast_sub (by omega : 1 ≤ k), Nat.cast_one]
      have lo := optimal (k-1) hj
      rw [hc] at lo
      have hp : 0 < (k:ℝ)-1 := by rw [← hc]; exact_mod_cast hj
      have := (compare_exposed s w k (k-1) h hp).mp lo
      linarith
  · rintro ⟨lo, hi⟩ j hj
    apply (compare_exposed s w k j h (by exact_mod_cast hj)).mpr
    have sk := (mul_pos hs h).le
    rcases lt_trichotomy j k with lt | eq | gt
    · have gap : (j:ℝ)+1 ≤ k := by exact_mod_cast lt
      exact mul_nonneg_of_nonpos_of_nonpos (by linarith)
        (sub_nonpos.mpr ((mul_le_mul_of_nonneg_left (by linarith : (j:ℝ) ≤ k-1) sk).trans lo))
    · simp [eq]
    · have gap : (k:ℝ)+1 ≤ j := by exact_mod_cast gt
      exact mul_nonneg (by linarith)
        (sub_nonneg.mpr (hi.trans (mul_le_mul_of_nonneg_left gap sk)))

/-! ## D. Boundaries of the models -/

/-- Every schedule pays at least the final producer completion plus one peer latency. -/
theorem tail_latency_barrier (t l s w : ℝ) (k : ℕ) (hk : 0 < k) (hs : 0 ≤ s) (hw : 0 ≤ w) :
    t+l ≤ stripeTime t l s w k := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hk.ne'
  unfold stripeTime
  rw [finish]
  have hcancel : ((n+1 : ℕ):ℝ) * (t/(n+1 : ℕ)) = t := by field_simp
  rw [hcancel]
  have hn : 0 ≤ w / (n+1 : ℕ) := by positivity
  linarith [le_max_left t (finish (t/(n+1 : ℕ)) (l+s+w/(n+1 : ℕ)) n)]

/-- A latency-only covered M1 service achieves the lower bound exactly. -/
theorem latency_only_exact (t l : ℝ) (k : ℕ) (hk : 0 < k) (ht : 0 ≤ t) (h : l ≤ t/k) :
    stripeTime t l 0 0 k = t+l := by
  simpa using covered_roofline t l 0 0 k hk ht (by simpa using h)

/-- At the optimal three-hop rate, the first bucket jump rejects one step while
two steps recover the loss. The third depth attains zero surplus. -/
theorem confidence_dip_cliff :
    let p := fun i : ℕ => if i = 0 then (2/5 : ℝ) else 99/100
    let v := fun i : ℕ => if i = 0 then (2 : ℝ) else 5/2
    let f := surplus p v (1/4) (54701/81250)
    f 1 < f 0 ∧ f 0 < f 2 ∧ f 2 < f 3 ∧ f 3 = 0 := by
  norm_num [surplus, reward, survival, sum_range_succ, prod_range_succ]

/-- A confidence rebound alone cannot reverse a myopic stop on a flat price table. -/
theorem flat_price_no_recovery (p : ℕ → ℝ) (hp : ∀ i, p i ∈ Set.Icc 0 1)
    (v c r : ℝ) (hr : 0 ≤ r) (d j : ℕ) (hdj : d ≤ j) (halt : survival p d * p d ≤ r*c) :
    surplus p (fun _ => v) c r j ≤ surplus p (fun _ => v) c r d := by
  apply first_stop_optimal p _ hp (fun _ _ _ => le_rfl) c r hr d _ j hdj
  simpa using halt

open MTPGdnEpochTree

/-- Track 1's eager fork count erases the sweep-time advantage exactly at the saved-sweep budget. -/
theorem leaf_copy_time_crossover (f : Forest) (live : f ≠ .nil) (d h : ℕ) (copy sweep v : ℝ) :
    d*sweep+v ≤ h*sweep+v+copies f*copy ↔
    ((d:ℝ)-h)*sweep ≤ (leaves f-1:ℕ)*copy := by
  rw [copies_eq_leaves_sub_one f live]
  constructor <;> intro H <;> linarith

/-- If the tree also yields at most the chain's progress, exhausting the time margin loses rate. -/
theorem leaf_copy_rate_bound (f : Forest) (live : f ≠ .nil) (et ec copy sweep v : ℝ) (d h : ℕ)
    (he : 0 ≤ et) (hy : et ≤ ec) (hc : 0 < d*sweep+v)
    (tax : ((d:ℝ)-h)*sweep ≤ (leaves f-1:ℕ)*copy) :
    et / (h*sweep+v+copies f*copy) ≤ ec / (d*sweep+v) := by
  have ht := (leaf_copy_time_crossover f live d h copy sweep v).2 tax
  exact (div_le_div_of_nonneg_left he hc ht).trans (div_le_div_of_nonneg_right hy hc.le)

/-- In the exposed-budget model, two beats both one and sixteen exactly in this interval. -/
theorem two_beats_extremes (s w : ℝ) :
    (exposed s w 2 < exposed s w 1 ∧ exposed s w 2 < exposed s w 16) ↔
      2*s < w ∧ w < 32*s := by
  unfold exposed
  norm_num
  constructor <;> rintro ⟨a,b⟩ <;> constructor <;> linarith

end MLResearch.QFNZeroULPBatchTreeBellmanAndStripeOverlap
