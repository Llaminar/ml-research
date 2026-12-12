/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.QFNZeroULPBatchTreeBellmanAndStripeOverlap

/-! # Track 106. Adapted draft stopping within one verifier transaction

The next signal has a prescribed depth-dependent law, independent of the observed
history. Acceptance is calibrated conditional on the signals and prefix survival.
The horizon argument counts *remaining* drafts. Time increments include bucket jumps.
-/

namespace MLResearch.MTPPerHopConfidenceOptimalStopping

open Finset QFNZeroULPBatchTreeBellmanAndStripeOverlap

noncomputable section

/-- Finite conditional confidence law and incremental price at each draft count. -/
structure Model (m : ℕ) where
  /-- Signal mass. -/
  w : ℕ → Fin m → ℝ
  /-- Acceptance conditional on the signal and a surviving prefix. -/
  p : ℕ → Fin m → ℝ
  /-- Difference of adjacent transaction times. -/
  cost : ℕ → ℝ
  /-- Every atom has nonnegative weight. -/
  weight : ∀ d i, 0 ≤ w d i
  /-- Each row is a probability law. -/
  total : ∀ d, ∑ i, w d i = 1
  /-- Calibrated probabilities lie in the unit interval. -/
  prob : ∀ d i, p d i ∈ Set.Icc 0 1
  /-- Transaction time is nondecreasing. -/
  price : ∀ d, 0 ≤ cost d

variable {m : ℕ} (M : Model m)

/-- A causal policy tree. Only a paid draft exposes the branch index. -/
abbrev Plan (m : ℕ) : ℕ → Type
  | 0 => Unit
  | n + 1 => Option (Fin m → Plan m n)

/-- Expected additional tokens, conditional on a live prefix. -/
def gain (d : ℕ) : (n : ℕ) → Plan m n → ℝ
  | 0, _ => 0
  | n+1, a => Option.elim a 0 fun f =>
      ∑ i, M.w d i * (M.p d i * (1 + gain (d+1) n (f i)))

/-- Expected future cost, charged on every issued path even after a latent rejection. -/
def spend (d : ℕ) : (n : ℕ) → Plan m n → ℝ
  | 0, _ => 0
  | n+1, a => Option.elim a 0 fun f =>
      M.cost d + ∑ i, M.w d i * spend (d+1) n (f i)

/-- Future surplus of a particular policy at survival s and price r. -/
def net (d : ℕ) (s r : ℝ) (n : ℕ) (a : Plan m n) : ℝ :=
  s * gain M d n a - r * spend M d n a

/-- Bellman recursion at depth d with n remaining decisions and rate lam. -/
def bellmanV (d : ℕ) (s lam : ℝ) : ℕ → ℝ
  | 0 => 0
  | n+1 => max 0 ((∑ i, M.w d i *
      (s * M.p d i + bellmanV (d+1) (s * M.p d i) lam n)) - lam * M.cost d)

/-- Backward-induction policy, with immediate verification on ties. -/
def optimal (d : ℕ) (s r : ℝ) : (n : ℕ) → Plan m n
  | 0 => ()
  | n+1 => if 0 < bellmanV M d s r (n+1) then
      some (fun i => optimal (d+1) (s * M.p d i) r n) else none

private lemma limits (d n : ℕ) (a : Plan m n) :
    0 ≤ gain M d n a ∧ gain M d n a ≤ n ∧ 0 ≤ spend M d n a := by
  induction n generalizing d with
  | zero => simp [gain, spend]
  | succ n ih =>
    change Option (Fin m → Plan m n) at a
    cases a with
    | none => simp [gain, spend]; positivity
    | some f =>
      simp only [gain, spend, Option.elim_some]
      refine ⟨sum_nonneg fun i _ => mul_nonneg (M.weight d i)
        (mul_nonneg (M.prob d i).1 (add_nonneg zero_le_one (ih _ (f i)).1)), ?_,
        add_nonneg (M.price d) (sum_nonneg fun i _ =>
          mul_nonneg (M.weight d i) (ih _ (f i)).2.2)⟩
      calc
        _ ≤ ∑ i, M.w d i * (1 + (n : ℝ)) := by
          apply sum_le_sum
          intro i _
          apply mul_le_mul_of_nonneg_left _ (M.weight d i)
          exact (mul_le_of_le_one_left (add_nonneg zero_le_one (ih _ (f i)).1)
            (M.prob d i).2).trans (by gcongr; exact (ih _ (f i)).2.1)
        _ = _ := by rw [← sum_mul, M.total, one_mul, Nat.cast_succ, add_comm]

private lemma net_step (d n : ℕ) (s r : ℝ) (f : Fin m → Plan m n) :
    net M d s r (n+1) (some f) =
      (∑ i, M.w d i * (s * M.p d i + net M (d+1) (s * M.p d i) r n (f i))) -
        r * M.cost d := by
  rw [net, gain, spend, Option.elim_some, Option.elim_some, mul_add r,
    mul_sum, mul_sum, ← sub_sub, sub_right_comm, ← sum_sub_distrib]
  congr 1
  apply sum_congr rfl
  intro i _
  unfold net
  ring

/-- Stopping immediately is feasible at every survival. -/
theorem bellmanV_nonneg (d n : ℕ) (s r : ℝ) : 0 ≤ bellmanV M d s r n := by
  cases n with
  | zero => exact le_rfl
  | succ => exact le_max_left ..

/-- The policy tree attains the exact optimum over all history-dependent decisions. -/
theorem bellman_exact_adapted (d n : ℕ) (s r : ℝ) :
    net M d s r n (optimal M d s r n) = bellmanV M d s r n ∧
    ∀ a, net M d s r n a ≤ bellmanV M d s r n := by
  induction n generalizing d s with
  | zero => simp [net, gain, spend, bellmanV]
  | succ n ih =>
    constructor
    · rw [optimal]
      by_cases h : 0 < bellmanV M d s r (n+1)
      · rw [ite_eq_left h, net_step, bellmanV]
        simp_rw [fun i => (ih (d+1) (s * M.p d i)).1]
        rw [bellmanV, lt_max_iff] at h
        exact (max_eq_right (h.resolve_left (lt_irrefl _)).le).symm
      · rw [ite_eq_right h, le_antisymm (le_of_not_gt h) (bellmanV_nonneg M d _ s r)]
        simp [net, gain, spend]
    · intro a
      change Option (Fin m → Plan m n) at a
      cases a with
      | none =>
        simpa [net, gain, spend] using bellmanV_nonneg M d (n+1) s r
      | some f =>
        rw [net_step, bellmanV]
        refine le_max_of_le_right (sub_le_sub ?_ le_rfl)
        exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
          (add_le_add le_rfl ((ih _ _).2 (f i))) (M.weight d i)


/-- No remaining live mass gives zero option value at nonnegative prices. -/
theorem bellmanV_zero (d n : ℕ) {r : ℝ} (hr : 0 ≤ r) : bellmanV M d 0 r n = 0 := by
  refine le_antisymm ?_ (bellmanV_nonneg M ..)
  rw [← (bellman_exact_adapted M d n 0 r).1, net, zero_mul]
  exact sub_nonpos.mpr (mul_nonneg hr (limits M d n _).2.2)

/-- The optimal value increases weakly with the surviving mass. -/
theorem bellmanV_mono (d n : ℕ) (r : ℝ) :
    Monotone fun s => bellmanV M d s r n := by
  intro x y h
  dsimp only
  rw [← (bellman_exact_adapted M d n x r).1]
  refine le_trans ?_ ((bellman_exact_adapted M d n y r).2 (optimal M d x r n))
  exact sub_le_sub (mul_le_mul_of_nonneg_right h (limits M d n _).1) le_rfl

/-- The price of time enters every policy with nonpositive slope. -/
theorem bellmanV_antitone_lam (d n : ℕ) (s : ℝ) :
    Antitone fun r => bellmanV M d s r n := by
  intro x y h
  dsimp only
  rw [← (bellman_exact_adapted M d n s y).1]
  refine le_trans ?_ ((bellman_exact_adapted M d n s x).2 (optimal M d s y n))
  exact sub_le_sub le_rfl (mul_le_mul_of_nonneg_right h (limits M d n _).2.2)

/-- Convexity on the whole real line, by evaluating the maximizing tree at both endpoints. -/
theorem bellmanV_convex (d n : ℕ) (r : ℝ) :
    ConvexOn ℝ Set.univ fun s => bellmanV M d s r n := by
  refine ⟨convex_univ, ?_⟩
  intro x _ y _ a b ha hb hab
  simp only [smul_eq_mul]
  let f := optimal M d (a*x+b*y) r n
  rw [← (bellman_exact_adapted M d n (a*x+b*y) r).1]
  refine le_trans ?_ (add_le_add
    (mul_le_mul_of_nonneg_left ((bellman_exact_adapted M d n x r).2 f) ha)
    (mul_le_mul_of_nonneg_left ((bellman_exact_adapted M d n y r).2 f) hb))
  change net M d (a*x+b*y) r n f ≤ _
  unfold net
  nlinarith only [congrArg (fun t => t * (r * spend M d n f)) hab]

/-- A two-sided slope bound, including at stopping boundaries. -/
theorem bellmanV_lipschitz (d n : ℕ) (r : ℝ) :
    LipschitzWith n fun s => bellmanV M d s r n := by
  have bound (x y : ℝ) : bellmanV M d x r n - bellmanV M d y r n ≤ n * |x-y| := by
    let a := optimal M d x r n
    have h := (bellman_exact_adapted M d n y r).2 a
    rw [← (bellman_exact_adapted M d n x r).1]
    refine (sub_le_sub le_rfl h).trans ?_
    change net M d x r n a - net M d y r n a ≤ _
    unfold net
    rw [sub_sub_sub_cancel_right, ← sub_mul, mul_comm (n : ℝ)]
    exact mul_le_mul (le_abs_self _) (limits M d n a).2.1 (limits M d n a).1 (abs_nonneg _)
  apply LipschitzWith.of_dist_le_mul
  intro x y
  rw [Real.dist_eq, Real.dist_eq, NNReal.coe_natCast, abs_sub_le_iff]
  exact ⟨bound x y, by rw [abs_sub_comm]; exact bound y x⟩

/-- With n = D - d remaining draws, even perfect drafts contribute at most n times s. -/
theorem bellmanV_upper_bound (d n : ℕ) {s r : ℝ} (hs : 0 ≤ s) (hr : 0 ≤ r) :
    bellmanV M d s r n ≤ n * s := by
  have h := (bellmanV_lipschitz M d n r).dist_le_mul s 0
  simpa [Real.dist_eq, bellmanV_zero M d n hr, abs_of_nonneg hs,
    abs_of_nonneg (bellmanV_nonneg M d n s r)] using h

/-- The largest zero exists even when continuation is never profitable. -/
theorem single_threshold (d n : ℕ) {r : ℝ} (hr : 0 ≤ r) :
    ∃ τ ∈ Set.Icc (0 : ℝ) 1, ∀ s ∈ Set.Icc (0 : ℝ) 1,
      0 < bellmanV M d s r n ↔ τ < s := by
  have hc := (isCompact_Icc (a := (0 : ℝ)) (b := 1)).inter_right
    (isClosed_eq (bellmanV_lipschitz M d n r).continuous (continuous_const (y := (0 : ℝ))))
  obtain ⟨τ, ⟨ht, hz⟩, high⟩ := hc.exists_isGreatest
    ⟨0, ⟨le_rfl, zero_le_one⟩, bellmanV_zero M d n hr⟩
  refine ⟨τ, ht, fun s hs => ⟨fun h => ?_, fun h => ?_⟩⟩
  · exact lt_of_not_ge fun le => (not_le.mpr h) ((bellmanV_mono M d n r le).trans hz.le)
  · exact lt_of_le_of_ne (bellmanV_nonneg M d n s r)
      fun eq => h.not_ge (high ⟨hs, eq.symm⟩)

/-- Total throughput with one guaranteed token and positive base time t. -/
def rate (t : ℝ) (n : ℕ) (a : Plan m n) : ℝ :=
  (1 + gain M 0 n a) / (t + spend M 0 n a)

private lemma root_max (n : ℕ) (t r : ℝ) :
    IsGreatest (Set.range fun a : Plan m n =>
      1 + gain M 0 n a - r * (t + spend M 0 n a)) (1 - r*t + bellmanV M 0 1 r n) := by
  have h := bellman_exact_adapted M 0 n 1 r
  constructor
  · refine ⟨optimal M 0 1 r n, ?_⟩
    rw [← h.1, net]
    ring
  · rintro _ ⟨a, rfl⟩
    have ha := h.2 a
    unfold net at ha
    linarith

/-- A candidate is an upper bound on every renewal rate exactly at nonpositive root surplus. -/
theorem dinkelbach_bound (n : ℕ) {t : ℝ} (ht : 0 < t) (r : ℝ) :
    (∀ a, rate M t n a ≤ r) ↔ 1 - r*t + bellmanV M 0 1 r n ≤ 0 := by
  have h := root_max M n t r
  have pos (a) := add_pos_of_pos_of_nonneg ht (limits M 0 n a).2.2
  constructor
  · intro hle
    obtain ⟨a, ha⟩ := h.1
    rw [← ha]
    exact sub_nonpos.mpr ((div_le_iff₀ (pos a)).mp (hle a))
  · intro hle a
    exact (div_le_iff₀ (pos a)).mpr (sub_nonpos.mp ((h.2 ⟨a, rfl⟩).trans hle))

/-- Track 79B's ratio theorem applied to causal trees. At a root the selected tree attains r. -/
theorem dinkelbach_exact (n : ℕ) {t : ℝ} (ht : 0 < t) (r : ℝ) :
    (IsGreatest (Set.range (rate M t n)) r ↔ 1 - r*t + bellmanV M 0 1 r n = 0) ∧
    (1 - r*t + bellmanV M 0 1 r n = 0 → rate M t n (optimal M 0 1 r n) = r) := by
  have pos (a) := add_pos_of_pos_of_nonneg ht (limits M 0 n a).2.2
  constructor
  · unfold rate
    rw [optimal_rate_zero _ _ pos]
    exact ⟨fun h => (root_max M n t r).unique h, fun h => h ▸ root_max M n t r⟩
  · intro h
    apply (div_eq_iff (pos _).ne').mpr
    rw [← (bellman_exact_adapted M 0 n 1 r).1, net] at h
    linarith

/-- A maximizing rate exists at every finite horizon. -/
theorem renewal_exists (n : ℕ) {t : ℝ} (ht : 0 < t) :
    ∃ r, 1 - r*t + bellmanV M 0 1 r n = 0 := by
  have fin (k : ℕ) : Finite (Plan m k) := by
    induction k with
    | zero => exact inferInstanceAs (Finite Unit)
    | succ k ih =>
      let : Finite (Plan m k) := ih
      exact inferInstanceAs (Finite (Option (Fin m → Plan m k)))
  let := fin n
  obtain ⟨r, hr⟩ := (Set.finite_range (rate M t n)).isCompact.exists_isGreatest
    ⟨_, optimal M 0 1 0 n, rfl⟩
  exact ⟨r, (dinkelbach_exact M n ht r).1.mp hr⟩


/-- Mean acceptance of the next draft. -/
def mean (d : ℕ) : ℝ := ∑ i, M.w d i * M.p d i

/-- Value of the subsequent opportunities after issuing one draft. -/
def future (d n : ℕ) (s r : ℝ) : ℝ :=
  ∑ i, M.w d i * bellmanV M (d+1) (s * M.p d i) r n

private lemma profitable (d n : ℕ) (s r : ℝ) :
    0 < bellmanV M d s r (n+1) ↔ r * M.cost d < s * mean M d + future M d n s r := by
  rw [bellmanV, lt_max_iff, sub_pos, mean, future, mul_sum]
  simp only [lt_self_iff_false, false_or, mul_add, sum_add_distrib, mul_left_comm s]

/-- In a flat bucket with common mean and no cheaper later steps, lookahead is myopic.
The hypotheses also allow declining means and later positive jumps. -/
theorem flat_threshold (d n : ℕ) {s r : ℝ} (hs : 0 ≤ s) (hr : 0 ≤ r)
    (hm : 0 < mean M d)
    (law : ∀ k ≥ d, mean M k ≤ mean M d ∧ M.cost d ≤ M.cost k) :
    0 < bellmanV M d s r (n+1) ↔ r * M.cost d / mean M d < s := by
  rw [div_lt_iff₀ hm]
  constructor
  · intro pos
    by_contra! h
    have halt (j k : ℕ) (hk : d ≤ k) (x : ℝ) (hx : x ∈ Set.Icc 0 s) :
        bellmanV M k x r j = 0 := by
      induction j generalizing k x with
      | zero => rfl
      | succ j ih =>
        apply le_antisymm _ (bellmanV_nonneg M ..)
        rw [← not_lt, profitable, not_lt]
        have hz : future M k j x r = 0 := by
          apply sum_eq_zero
          intro i _
          rw [ih _ (by omega) _ ⟨mul_nonneg hx.1 (M.prob k i).1,
            (mul_le_of_le_one_right hx.1 (M.prob k i).2).trans hx.2⟩, mul_zero]
        rw [hz, add_zero]
        exact (mul_le_mul_of_nonneg_left (law k hk).1 hx.1).trans
          ((mul_le_mul_of_nonneg_right hx.2 hm.le).trans
            (h.trans (mul_le_mul_of_nonneg_left (law k hk).2 hr)))
    exact pos.ne' (halt _ _ le_rfl _ ⟨hs, le_rfl⟩)
  · intro h
    exact (profitable M d n s r).mpr (h.trans_le (le_add_of_nonneg_right
      (sum_nonneg fun i _ => mul_nonneg (M.weight d i) (bellmanV_nonneg M ..))))

/-- Positive option value at the feasible myopic cutoff strictly reduces the threshold.
The incremental price can include the entire jump into the next bucket. -/
theorem cliff_lookahead (d n : ℕ) {r : ℝ} (hr : 0 ≤ r) (hm : 0 < mean M d)
    (optionValue : 0 < future M d n (min 1 (r * M.cost d / mean M d)) r) :
    ∃ τ ∈ Set.Icc (0 : ℝ) 1, τ < r * M.cost d / mean M d ∧
      ∀ s ∈ Set.Icc (0 : ℝ) 1, 0 < bellmanV M d s r (n+1) ↔ τ < s := by
  obtain ⟨τ, ht, rule⟩ := single_threshold M d (n+1) hr
  refine ⟨τ, ht, ?_, rule⟩
  by_cases h : r * M.cost d / mean M d ≤ 1
  · rw [min_eq_right h] at optionValue
    apply (rule _ ⟨div_nonneg (mul_nonneg hr (M.price d)) hm.le, h⟩).mp
    rw [profitable, div_mul_cancel₀ _ hm.ne']
    exact lt_add_of_pos_right _ optionValue
  · exact ht.2.trans_lt (lt_of_not_ge h)

/-- Post-observation inclusion value. Probing costs c even on discard. Only the
remaining verifier charge is avoidable after observing the candidate. -/
theorem post_observation (d n : ℕ) (s r c : ℝ) :
    let u := fun i => s * M.p d i + bellmanV M (d+1) (s * M.p d i) r n -
      r * (M.cost d - c)
    IsGreatest (Set.range fun keep : Fin m → Bool =>
      (∑ i, M.w d i * (if keep i then u i else 0)) - r*c)
      ((∑ i, M.w d i * max 0 (u i)) - r*c) := by
  intro u
  constructor
  · refine ⟨fun i => decide (0 < u i), ?_⟩
    dsimp only
    congr 1
    apply sum_congr rfl
    intro i _
    by_cases h : 0 < u i
    · simp [h, max_eq_right h.le]
    · simp [h, max_eq_left (le_of_not_gt h)]
  · rintro _ ⟨keep, rfl⟩
    refine sub_le_sub (sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_
      (M.weight d i)) le_rfl
    split
    · exact le_max_right ..
    · exact le_max_left ..

/-- Ignore observations and issue up to k drafts. -/
def fixed (m : ℕ) : (n k : ℕ) → Plan m n
  | 0, _ => ()
  | _+1, 0 => none
  | n+1, k+1 => some (fun _ => fixed m n k)

/-- One optimum dominates the whole fixed family including immediate verification. -/
theorem dominates_fixed (n : ℕ) {t r : ℝ} (ht : 0 < t)
    (root : 1 - r*t + bellmanV M 0 1 r n = 0) (k : ℕ) :
    rate M t n (fixed m n k) ≤ rate M t n (optimal M 0 1 r n) := by
  rw [(dinkelbach_exact M n ht r).2 root]
  exact (dinkelbach_bound M n ht r).mpr root.le _

/-- Blackwell simulation. A coarse observation can be reproduced by a lottery
of fine policies with the same two expectations. The fine optimum dominates it. -/
theorem refinement {A B : Type*} {e t : A → ℝ} {l u : B → ℝ} {r : ℝ}
    (ht : ∀ a, 0 < t a) (hu : ∀ b, 0 < u b) (best : ∀ b, l b / u b ≤ r)
    (simulate : ∀ a, ∃ (w : Fin m → ℝ) (f : Fin m → B), (∀ i, 0 ≤ w i) ∧
      (∑ i, w i) = 1 ∧ e a = ∑ i, w i * l (f i) ∧ t a = ∑ i, w i * u (f i)) :
    ∀ a, e a / t a ≤ r := by
  intro a
  obtain ⟨w, f, hw, _, he, htime⟩ := simulate a
  rw [div_le_iff₀ (ht a), he, htime, mul_sum]
  apply sum_le_sum
  intro i _
  rw [mul_left_comm r]
  exact mul_le_mul_of_nonneg_left ((div_le_iff₀ (hu _)).mp (best _)) (hw i)


/-- Strict Jensen gain at the *pooled* fixed optimum r. The optimal observed
actions have no common maximizer on the positive support. The exact rate gain
dominates each individual weighted surplus improvement divided by total time. -/
theorem strict_jensen {A : Type*} (w : Fin m → ℝ) (e t : Fin m → A → ℝ)
    (f : Fin m → A) (a : A) (r : ℝ)
    (hw : ∀ i, 0 ≤ w i) (ht : 0 < ∑ i, w i * t i (f i))
    (pooled : (∑ i, w i * e i a) - r * (∑ i, w i * t i a) = 0)
    (upper : ∀ b, (∑ i, w i * e i b) / (∑ i, w i * t i b) ≤ r)
    (best : ∀ i b, e i b - r*t i b ≤ e i (f i) - r*t i (f i))
    (separate : ∀ b, ∃ i, 0 < w i ∧ e i b - r*t i b < e i (f i) - r*t i (f i)) :
    let gap := fun i => (e i (f i) - r*t i (f i)) - (e i a - r*t i a)
    let time := ∑ i, w i * t i (f i)
    let improvement := (∑ i, w i * e i (f i)) / time - r
    improvement = (∑ i, w i * gap i) / time ∧
      0 < improvement ∧ (∀ j, w j * gap j / time ≤ improvement) ∧
      ∀ b, (∑ i, w i * e i b) / (∑ i, w i * t i b) < (∑ i, w i * e i (f i)) / time := by
  intro gap time improvement
  have id : improvement = (∑ i, w i * gap i) / time := by
    unfold improvement
    rw [div_sub' ht.ne', mul_comm time r]
    congr 1
    unfold gap time
    simp only [mul_sub, sum_sub_distrib, mul_sum, mul_left_comm r] at pooled ⊢
    linarith
  have nn (i) (_ : i ∈ univ) : 0 ≤ w i * gap i :=
    mul_nonneg (hw i) (sub_nonneg.mpr (best i a))
  have positive : 0 < improvement := by
    obtain ⟨i, wi, gi⟩ := separate a
    rw [id]
    exact div_pos (lt_of_lt_of_le (mul_pos wi (sub_pos.mpr gi))
      (single_le_sum nn (mem_univ i))) ht
  refine ⟨id, positive, ?_, fun b => (upper b).trans_lt (sub_pos.mp positive)⟩
  intro j
  rw [id]
  exact div_le_div_of_nonneg_right (single_le_sum nn (mem_univ j)) ht.le

/-- ROCm TP4 greedy microseconds. Entry zero marks an unavailable price. -/
def rocmUs (d : ℕ) : ℕ :=
  [0, 33853, 38657, 44485, 50678, 54652, 59379, 64089, 72849, 76018,
    81652, 85536, 90843, 95966, 101074, 104359].getD d 0

/-- Track 79B CUDA TP2 in tenths of a microsecond. -/
def cudaTenths (d : ℕ) : ℕ :=
  5404*d + if d = 0 then 71970 else if d ≤ 3 then 96396 else
    if d ≤ 7 then 120822 else 161140

/-- Equiprobable first-hop survival 0 or 1, then perfect drafts. Stop at 1 or 15.
The two outcomes yield 17 tokens combined versus d+2 at fixed d. -/
theorem rocm_confidence_witness (d : ℕ) (lo : 1 ≤ d) (hi : d ≤ 15) :
    ((d : ℝ) + 2) / (2 * rocmUs d) < 17 / ((rocmUs 1 : ℝ) + rocmUs 15) := by
  have cert : ∀ j : Fin 15, 0 < rocmUs (j.val+1) ∧
      (j.val+1+2) * (rocmUs 1 + rocmUs 15) < 17 * (2 * rocmUs (j.val+1)) := by decide
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : d ≠ 0)
  have h := cert ⟨k, by omega⟩
  rw [div_lt_div_iff₀ (mul_pos (by norm_num) (by exact_mod_cast h.1 : (0 : ℝ) < rocmUs (k+1)))
    (by norm_num [rocmUs])]
  exact_mod_cast h.2

/-- The same causal tree wins on CUDA, even against the serial control. -/
theorem cuda_confidence_witness (d : ℕ) (hi : d ≤ 15) :
    ((d : ℝ) + 2) / (2 * cudaTenths d) < 17 / ((cudaTenths 1 : ℝ) + cudaTenths 15) := by
  have cert : ∀ j : Fin 16, 0 < cudaTenths j ∧
      (j.val+2) * (cudaTenths 1 + cudaTenths 15) < 17 * (2 * cudaTenths j) := by decide
  have h := cert ⟨d, by omega⟩
  rw [div_lt_div_iff₀ (mul_pos (by norm_num) (by exact_mod_cast h.1 : (0 : ℝ) < cudaTenths d))
    (by norm_num [cudaTenths])]
  exact_mod_cast h.2


/-! ## Phrase streams

L counts predictable tokens before one hard token. A free cue is available
*before* each draft. The guaranteed verifier row advances over the hard token.
-/

/-- Number of drafts issued by a lookahead cue with cap n, starting at phase x. -/
def scan (q τ : ℕ → ℝ) (x d : ℕ) : ℕ → ℕ
  | 0 => 0
  | n+1 => if τ d < q x then 1 + scan q τ (x+1) (d+1) n else 0

/-- The cue separates every interior position from the final branch at all live depths. -/
def Separates (q τ : ℕ → ℝ) (L : ℕ) : Prop :=
  ∀ x ≤ L, ∀ d, τ d < q x ↔ x < L

/-- Under separation the issued drafts equal the remaining good tokens.
Thus every issued draft is used, even when entering mid-phrase. -/
theorem boundary_stop {q τ : ℕ → ℝ} {L : ℕ} (sep : Separates q τ L)
    (x d n : ℕ) (hx : x ≤ L) (cap : L - x ≤ n) :
    scan q τ x d n = L - x := by
  induction n generalizing x d with
  | zero => rw [scan]; omega
  | succ n ih =>
    simp only [scan, sep x hx d]
    split
    · rw [ih _ _ (by omega) (by omega)]
      omega
    · omega

/-- Phase transition with deterministic rejection at the first hard position. -/
def advance (L : ℕ → ℕ) (i x k : ℕ) : ℕ × ℕ :=
  if L i ≤ x+k then (i+1, 0) else (i, x+k+1)

/-- State after t transactions on arbitrary phrases. In the paid case the first
failing probe is issued too, unless the draft cap is already reached. -/
def trajectory (L : ℕ → ℕ) (q : ℕ → ℕ → ℝ) (τ : ℕ → ℝ) (paid : Bool) (n start : ℕ) :
    ℕ → ℕ × ℕ
  | 0 => (0, start)
  | t+1 =>
    let (i, x) := trajectory L q τ paid n start t
    advance L i x (min n (scan (q i) τ x 0 n + paid.toNat))

/-- One transient suffices for permanent alignment, without a periodicity assumption. -/
theorem phase_lock (L : ℕ → ℕ) (q : ℕ → ℕ → ℝ) (τ : ℕ → ℝ)
    (paid : Bool) (n start : ℕ)
    (sep : ∀ i, Separates (q i) τ (L i)) (cap : ∀ i, L i ≤ n)
    (entry : start ≤ L 0) (t : ℕ) :
    trajectory L q τ paid n start (t+1) = (t+1, 0) := by
  have step (i x : ℕ) (hx : x ≤ L i) :
      advance L i x (min n (scan (q i) τ x 0 n + paid.toNat)) = (i+1, 0) := by
    have h := cap i
    rw [boundary_stop (sep i) x 0 n hx ((Nat.sub_le ..).trans h), advance,
      ite_eq_left (by omega)]
  induction t with
  | zero => exact step 0 start entry
  | succ t ih =>
    rw [trajectory, ih]
    exact step (t+1) 0 (Nat.zero_le _)

/-- In the deterministic six-token model both depths reset. Only depth six
issues an extra draft from the aligned phase. -/
theorem periodic_reset (x : ℕ) (hx : x ≤ 5) (i : ℕ) :
    advance (fun _ => 5) i x 5 = (i+1, 0) ∧
    advance (fun _ => 5) i x 6 = (i+1, 0) ∧
    min (5-x) 6 = min (5-x) 5 := by
  rw [advance, advance, ite_eq_left (by omega), ite_eq_left (by omega)]
  exact ⟨rfl, rfl, by omega⟩

/-- Number of fixed-depth transactions to cover L+1 tokens including the hard row. -/
def calls (L d : ℕ) : ℕ := L / (d+1) + 1

/-- Exact cover by full d+1 strides and one final transaction, possibly short. -/
theorem calls_exact (L d k : ℕ) : calls L d ≤ k ↔ L+1 ≤ k*(d+1) :=
  Nat.div_lt_iff_lt_mul (Nat.succ_pos d)

/-- Alternating phrase lengths 4 and 7. The aligned policy uses depths 3 and 6.
For equal progress of eleven tokens every positive fixed depth costs more. -/
theorem alternating_dominance (d : ℕ) (lo : 1 ≤ d) (hi : d ≤ 15) :
    rocmUs 3 + rocmUs 6 < (calls 3 d + calls 6 d) * rocmUs d := by
  have cert : ∀ j : Fin 15, rocmUs 3 + rocmUs 6 <
      (calls 3 (j.val+1) + calls 6 (j.val+1)) * rocmUs (j.val+1) := by decide
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : d ≠ 0)
  exact cert ⟨k, by omega⟩


/-! ## Calibration stability -/

/-- Product telescoping on the unit cube, retaining the individual errors. -/
theorem survival_error (p q : ℕ → ℝ) (d : ℕ) {ε : ℝ}
    (hp : ∀ i, p i ∈ Set.Icc 0 1) (hq : ∀ i, q i ∈ Set.Icc 0 1)
    (err : ∀ i, |p i - q i| ≤ ε) :
    |survival p d - survival q d| ≤ ∑ i ∈ range d, |p i - q i| ∧
      (∑ i ∈ range d, |p i - q i|) ≤ d * ε := by
  constructor
  · induction d with
    | zero => simp [survival]
    | succ d ih =>
      have hq0 : 0 ≤ survival q d := prod_nonneg fun i _ => (hq i).1
      have hq1 : survival q d ≤ 1 := by
        simpa [survival] using survival_antitone q hq (Nat.zero_le d)
      rw [survival, survival, prod_range_succ, prod_range_succ, sum_range_succ]
      change |survival p d * p d - survival q d * q d| ≤ _
      rw [show survival p d * p d - survival q d * q d =
        (survival p d - survival q d) * p d + survival q d * (p d - q d) by ring]
      apply (abs_add_le ..).trans
      rw [abs_mul, abs_mul, abs_of_nonneg hq0, abs_of_nonneg (hp d).1]
      exact add_le_add ((mul_le_of_le_one_right (abs_nonneg _) (hp d).2).trans ih)
        (mul_le_of_le_one_left (abs_nonneg _) hq1)
  · simpa using sum_le_sum (s := range d) (fun i _ => err i)

/-- Triangular bound for bonus-inclusive progress at a fixed depth. -/
theorem reward_error (p q : ℕ → ℝ) (d : ℕ) {ε : ℝ}
    (hp : ∀ i, p i ∈ Set.Icc 0 1) (hq : ∀ i, q i ∈ Set.Icc 0 1)
    (err : ∀ i, |p i - q i| ≤ ε) :
    |reward p d - reward q d| ≤ d * ((d : ℝ)+1) / 2 * ε := by
  induction d with
  | zero => simp [reward, survival]
  | succ d ih =>
    have h := survival_error p q (d+1) hp hq err
    unfold reward at ih ⊢
    rw [sum_range_succ, sum_range_succ (survival q), add_sub_add_comm]
    apply (abs_add_le ..).trans
    refine (add_le_add ih (h.1.trans h.2)).trans ?_
    push_cast
    exact le_of_eq (by ring)

/-- Changing only the conditional acceptance map preserves each tree's time
and perturbs its expected progress by at most the same triangular bound. -/
theorem adapted_error (N : Model m) (w : M.w = N.w) (c : M.cost = N.cost)
    {ε : ℝ} (he : 0 ≤ ε) (err : ∀ d i, |M.p d i - N.p d i| ≤ ε)
    (d n : ℕ) (a : Plan m n) :
    spend M d n a = spend N d n a ∧
    |gain M d n a - gain N d n a| ≤ n * ((n : ℝ)+1) / 2 * ε := by
  induction n generalizing d with
  | zero => simp [gain, spend]
  | succ n ih =>
    change Option (Fin m → Plan m n) at a
    cases a with
    | none =>
      simp only [gain, spend, Option.elim_none, sub_self, abs_zero, true_and]
      positivity
    | some f =>
      simp only [gain, spend, Option.elim_some, w, c]
      constructor
      · simp_rw [fun i => (ih (d+1) (f i)).1]
      · rw [← sum_sub_distrib]
        apply (abs_sum_le_sum_abs ..).trans
        let B := (n : ℝ) * (n+1 : ℝ) / 2 * ε + ε * (1+n)
        calc
          _ ≤ ∑ i, N.w d i * B := by
            apply sum_le_sum
            intro i _
            rw [← mul_sub, abs_mul, abs_of_nonneg (N.weight d i)]
            apply mul_le_mul_of_nonneg_left _ (N.weight d i)
            let x := gain M (d+1) n (f i)
            let y := gain N (d+1) n (f i)
            change |M.p d i * (1+x) - N.p d i * (1+y)| ≤ B
            rw [show M.p d i * (1+x) - N.p d i * (1+y) =
              M.p d i * (x-y) + (M.p d i - N.p d i) * (1+y) by ring]
            apply (abs_add_le ..).trans
            have hy := limits N (d+1) n (f i)
            rw [abs_mul, abs_mul, abs_of_nonneg (M.prob d i).1,
              abs_of_nonneg (add_nonneg zero_le_one hy.1)]
            exact add_le_add
              ((mul_le_of_le_one_left (abs_nonneg _) (M.prob d i).2).trans (ih _ (f i)).2)
              (mul_le_mul (err d i) (add_le_add le_rfl hy.2.1)
                (add_nonneg zero_le_one hy.1) he)
          _ = _ := by rw [← sum_mul, N.total, one_mul]; unfold B; push_cast; ring


/-- Uniform error Δ in each policy's expected tokens costs at most 2Δ / Tmin
when optimizing the perturbed objective. -/
theorem renewal_regret {A : Type*} (e est t : A → ℝ) (a b : A) {Δ base : ℝ}
    (hb : 0 < base) (ht : ∀ i, base ≤ t i) (hΔ : 0 ≤ Δ)
    (err : ∀ i, |e i - est i| ≤ Δ) (pick : est a / t a ≤ est b / t b) :
    e a / t a - e b / t b ≤ 2 * Δ / base := by
  have h (i) : |e i / t i - est i / t i| ≤ Δ / base := by
    have hi := hb.trans_le (ht i)
    rw [← sub_div, abs_div, abs_of_pos hi]
    exact (div_le_div_of_nonneg_right (err i) hi.le).trans
      (div_le_div_of_nonneg_left hΔ hb (ht i))
  rw [mul_div_assoc]
  linarith [(abs_le.mp (h a)).2, (abs_le.mp (h b)).1]

/-- True loss of deploying the estimated model's own Bellman tree at its own root. -/
theorem bellman_regret (N : Model m) (w : M.w = N.w) (c : M.cost = N.cost)
    {ε t r : ℝ} (he : 0 ≤ ε) (ht : 0 < t) (err : ∀ d i, |M.p d i - N.p d i| ≤ ε)
    (n : ℕ) (root : 1 - r*t + bellmanV N 0 1 r n = 0) (a : Plan m n) :
    rate M t n a - rate M t n (optimal N 0 1 r n) ≤ n * ((n : ℝ)+1) * ε / t := by
  have h := adapted_error M N w c he err 0 n
  have best := (dinkelbach_bound N n ht r).mpr root.le a
  have eq := (dinkelbach_exact N n ht r).2 root
  unfold rate at best eq ⊢
  simp_rw [← fun i => (h i).1] at best eq
  rw [show (n : ℝ) * (n+1 : ℝ) * ε = 2 * (n * ((n : ℝ)+1) / 2 * ε) by ring]
  exact renewal_regret (fun i => 1 + gain M 0 n i) (fun i => 1 + gain N 0 n i)
    (fun i => t + spend M 0 n i) a (optimal N 0 1 r n) ht
    (fun i => le_add_of_nonneg_right (limits M 0 n i).2.2) (by positivity)
    (fun i => by simpa only [add_sub_add_left_eq_sub] using (h i).2)
    (best.trans_eq eq.symm)

/-- Scalar exponential moving average of a sequence of observations. -/
def ewma (η start : ℝ) (obs : ℕ → ℝ) : ℕ → ℝ
  | 0 => start
  | k+1 => (1-η) * ewma η start obs k + η * obs k

/-- Exact contraction of the absolute bias under mean-unbiased observations.
The atoms here index complete noise trajectories. Independence is unnecessary. -/
theorem ewma_bias (w : Fin m → ℝ) (obs : Fin m → ℕ → ℝ) (η start target : ℝ)
    (hw : ∑ i, w i = 1) (hη : η ≤ 1) (meanObs : ∀ k, ∑ i, w i * obs i k = target)
    (k : ℕ) :
    |(∑ i, w i * ewma η start (obs i) k) - target| = (1-η)^k * |start-target| := by
  induction k with
  | zero => simp [ewma, ← sum_mul, hw]
  | succ k ih =>
    have step : (∑ i, w i * ewma η start (obs i) (k+1)) - target =
        (1-η) * ((∑ i, w i * ewma η start (obs i) k) - target) := by
      simp only [ewma, mul_add, sum_add_distrib, mul_left_comm _ η,
        mul_left_comm _ (1-η), ← mul_sum, meanObs]
      ring
    rw [step, abs_mul, abs_of_nonneg (sub_nonneg.mpr hη), ih, pow_succ]
    ring

/-- A bounded observation error leaves a geometric noise floor on each trajectory. -/
theorem ewma_tracking (obs : ℕ → ℝ) (η start target B : ℝ)
    (hη : η ∈ Set.Icc 0 1) (noise : ∀ k, |obs k - target| ≤ B) (k : ℕ) :
    |ewma η start obs k - target| ≤
      (1-η)^k * |start-target| + (1-(1-η)^k)*B := by
  induction k with
  | zero => simp [ewma]
  | succ k ih =>
    have step : ewma η start obs (k+1) - target =
        (1-η) * (ewma η start obs k - target) + η * (obs k - target) := by
      rw [ewma]
      ring
    rw [step, pow_succ]
    apply (abs_add_le ..).trans
    rw [abs_mul, abs_mul, abs_of_nonneg (sub_nonneg.mpr hη.2), abs_of_nonneg hη.1]
    refine (add_le_add (mul_le_mul_of_nonneg_left ih (sub_nonneg.mpr hη.2))
      (mul_le_mul_of_nonneg_left (noise k) hη.1)).trans ?_
    exact le_of_eq (by ring)

end

end MLResearch.MTPPerHopConfidenceOptimalStopping
